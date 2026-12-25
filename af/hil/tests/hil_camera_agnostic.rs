#![forbid(unsafe_code)]

//! Comprehensive behavioral test suite for camera-agnostic `gr-af-hil` (`af/hil`).
//!
//! Covers all 7 built-in camera profiles (`ricoh_gr4`, `ricoh_gr3`, `ricoh_gr3x`,
//! `ref_ff_dualpixel`, `ref_compact_cdaf`, `fuji_x100vi`, `fuji_xt30iii`),
//! adversarial `GuardedTransport` interlocks, `af-hil-rpc` v1 CRC-32 corruption &
//! disconnect handling, `Tier 0/1/2` gating, `< 0.35`-step focus-bracket RMSE +
//! moving-scene rejection + `af/data` shard output, `< 30`-sweep per-body system
//! identification, interchangeable-lens swap invalidation, `<= 60`-trial safe
//! interleaved A/B Pareto hill-climbing (`>= 65%` DR-to-nominal gap closure),
//! and zero-firmware/zero-GPL crate purity.

use std::fs;
use std::path::{Path, PathBuf};
use std::thread;

use gr_af_hil::{
    build_trial_suite, duplex_pair, encode_frame, evaluate_tune_on_suite, identify_body,
    read_frame, run_focus_bracket, run_hillclimb, write_dataset_shard, BenchRequest, BodyTolerance,
    BracketConfig, CameraHilProfile, ColorFilterKind, ControllerSlot, FrameKind, GuardedTransport,
    HillClimbConfig, HotSwapPayload, HotSwapSlot, PhaseCalStatus, RpcClient, RpcFrame, RpcOp,
    RpcServer, SafetyLimits, SafetyViolationKind, SelfLabeledRecord, SimFaults, SimScene,
    SimTransport, SysIdConfig, TetherError, TetherTier, TetherTransport, TrialOutcome,
    TrialRequest, TuneVector, MAX_RPC_PAYLOAD_BYTES, MAX_SYSID_SWEEPS, VALID_AF_TRACE,
    VALID_GT_BACKLASH, VALID_GT_PEAK_STEP, VALID_IMU_GYRO, VALID_LV_LUMA_PATCH, VALID_LV_SHARPNESS,
    VALID_PHASE_DISPARITY, VALID_PHASE_STRIP, VALID_RAW_ANCHOR,
};
use sha2::{Digest, Sha256};

fn expect_safety_violation<T: std::fmt::Debug>(
    res: Result<T, TetherError>,
    expected: SafetyViolationKind,
) {
    match res {
        Err(TetherError::SafetyViolation { kind, .. }) => {
            assert_eq!(kind, expected, "unexpected safety violation variant");
        }
        other => panic!("expected SafetyViolation({expected:?}), got {other:?}"),
    }
}

fn toml_val<'a>(toml: &'a str, key: &str) -> &'a str {
    toml.lines()
        .find_map(|l| l.trim().strip_prefix(&format!("{key} = ")))
        .unwrap()
}

fn prof_gr4_bat(toml: &str) -> &str {
    toml_val(toml, "min_battery_soc_pct")
}

fn prof_gr4_hb(toml: &str) -> &str {
    toml_val(toml, "heartbeat_timeout_ms")
}

#[test]
fn t01_safety_limits_toml_strict_parsing_and_interchangeable_lenses() {
    for id in [
        "ricoh_gr4",
        "ricoh_gr3",
        "ricoh_gr3x",
        "ref_ff_dualpixel",
        "ref_compact_cdaf",
        "fuji_x100vi",
        "fuji_xt30iii",
    ] {
        let prof = CameraHilProfile::builtin(id).expect("builtin profile");
        prof.safety.validate().expect("valid builtin safety");
        let toml = prof.safety.to_toml_string();
        let reparsed = SafetyLimits::from_toml_str(&toml).expect("round-trip TOML");
        assert_eq!(reparsed, prof.safety, "exact TOML round-trip for {id}");
    }

    // Strict schema rejections: missing keys, unknown keys, duplicates, invalid ranges.
    let base_toml = CameraHilProfile::builtin("ricoh_gr4")
        .unwrap()
        .safety
        .to_toml_string();
    assert!(SafetyLimits::from_toml_str("").is_err());
    assert!(SafetyLimits::from_toml_str(&format!("{base_toml}bogus_extra_key = 1\n")).is_err());
    assert!(SafetyLimits::from_toml_str(&format!("{base_toml}pos_max_steps = 400\n")).is_err());
    assert!(SafetyLimits::from_toml_str(
        &base_toml.replace("pos_max_steps = 400", "pos_max_steps = -160")
    )
    .is_err());
    assert!(SafetyLimits::from_toml_str(
        &base_toml.replace("max_single_step_delta = 64", "max_single_step_delta = 0")
    )
    .is_err());
    assert!(SafetyLimits::from_toml_str(&base_toml.replace(
        "cold_max_velocity_sps = 1500",
        "cold_max_velocity_sps = 3000"
    ))
    .is_err());
    assert!(SafetyLimits::from_toml_str(
        &base_toml.replace("max_duty_ms = 2000", "max_duty_ms = 20000")
    )
    .is_err());
    assert!(SafetyLimits::from_toml_str(&base_toml.replace(
        "max_hotswap_bytes = 16777216",
        "max_hotswap_bytes = 20971521"
    ))
    .is_err());
    // Reject specifying both top-level `[[lens]]` and `[[safety.lens]]` simultaneously.
    let dual_lens_toml =
        format!("{base_toml}\n[[lens]]\nlens_id = \"a\"\n[[safety.lens]]\nlens_id = \"b\"\n");
    let dual_err = SafetyLimits::from_toml_str(&dual_lens_toml)
        .expect_err("must reject dual [[lens]] + [[safety.lens]]")
        .to_string();
    assert!(
        dual_err.contains("not both"),
        "expected `not both` error, got: {dual_err}"
    );

    // Direct regression gate on `af/skills/tether-and-calibrate/SKILL.md`: extract every
    // fenced ```toml block, parse strictly via `SafetyLimits::from_toml_str`, connect a
    // `GuardedTransport`, and run the documented `-80..=240` stride-4 bracket (proving
    // monotonic `step_to_chunked` never trips `max_single_step_delta = 64`)!
    let skill_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../skills/tether-and-calibrate/SKILL.md");
    let skill_md = fs::read_to_string(&skill_path).expect("read SKILL.md");
    let mut parsed_skill_blocks = 0usize;
    let mut rest = skill_md.as_str();
    while let Some(open) = rest.find("```toml\n") {
        let after = &rest[open + "```toml\n".len()..];
        let close = after
            .find("\n```")
            .expect("closed ```toml fence in SKILL.md");
        let block = &after[..close];
        let lim = SafetyLimits::from_toml_str(block)
            .unwrap_or_else(|e| panic!("SKILL.md ```toml failed SafetyLimits::from_toml_str: {e}"));
        assert_eq!(lim.max_single_step_delta, 64);
        assert_eq!(lim.max_temp_deci_c, 420);
        assert_eq!(lim.max_duty_ms, 2000);
        assert!(!lim.allow_flash_writes);
        let gr4 = CameraHilProfile::builtin("ricoh_gr4").unwrap();
        let sim = SimTransport::new(gr4.clone(), BodyTolerance::nominal_for(&gr4), 42);
        let mut g = GuardedTransport::connect(sim, lim).expect("connect with SKILL.md TOML");
        // Raw unchunked 156-step jump MUST fail closed under `max_single_step_delta = 64`,
        // while `run_focus_bracket(-80..=240, stride=4)` MUST succeed cleanly via chunking!
        expect_safety_violation(g.step_to(-96, 2500), SafetyViolationKind::StepDeltaExceeded);
        let bres = run_focus_bracket(
            &mut g,
            &BracketConfig::zero_wear("skill_doc", -80, 240, 4, 16, 2_500),
        )
        .expect("SKILL.md -80..=240 bracket succeeds under 64-step slew cap");
        assert!(bres.records.len() >= 160);
        parsed_skill_blocks += 1;
        rest = &after[close + 4..];
    }
    assert!(
        parsed_skill_blocks >= 1,
        "SKILL.md must have >= 1 ```toml block"
    );
    assert!(SafetyLimits::from_toml_str(&base_toml.replace(
        "max_hotswap_latency_us = 50000",
        "max_hotswap_latency_us = 50001"
    ))
    .is_err());
    assert!(SafetyLimits::from_toml_str(&base_toml.replace(
        &format!("min_battery_soc_pct = {}", prof_gr4_bat(&base_toml)),
        "min_battery_soc_pct = 101"
    ))
    .is_err());
    assert!(SafetyLimits::from_toml_str(&base_toml.replace(
        &format!("heartbeat_timeout_ms = {}", prof_gr4_hb(&base_toml)),
        "heartbeat_timeout_ms = 0"
    ))
    .is_err());

    // Interchangeable-lens Fujifilm X-T30 III profile switches per-lens limits strictly.
    let xt30 = CameraHilProfile::builtin("fuji_xt30iii").unwrap();
    assert!(xt30.caps.flags.interchangeable_lens);
    assert_eq!(xt30.caps.cfa_kind, ColorFilterKind::XTrans6x6);
    assert_eq!(xt30.safety.lens_table.len(), 3);

    let xt30_35 = xt30.clone().with_lens("xf_35mm_f1_4_r").unwrap();
    assert_eq!(xt30_35.safety.expected_lens_id, "xf_35mm_f1_4_r");
    assert_eq!(xt30_35.safety.pos_min_steps, -90);
    assert_eq!(xt30_35.safety.pos_max_steps, 340);
    assert_eq!(xt30_35.safety.max_velocity_sps, 1_800);
    assert_eq!(xt30_35.safety.reversal_settle_ms, 8);
    let xt30_90 = xt30.clone().with_lens("xf_90mm_f2_r_lm_wr").unwrap();
    assert_eq!(xt30_90.safety.expected_lens_id, "xf_90mm_f2_r_lm_wr");
    assert_eq!(xt30_90.safety.pos_max_steps, 900);
    assert!(xt30.with_lens("nonexistent_lens").is_err());
}

#[test]
fn t02_guarded_transport_adversarial_interlocks_and_custom_toml_limits() {
    let prof = CameraHilProfile::builtin("ricoh_gr4").unwrap();
    let tol = BodyTolerance::nominal_for(&prof);
    let sim = SimTransport::new(prof.clone(), tol, 42);
    // Tighten max_single_step_delta to 32 via declarative safety limits to exercise slew guard too.
    let mut strict_lim = prof.safety.clone();
    strict_lim.max_single_step_delta = 32;
    strict_lim.clamp_velocity = false;
    let mut g = GuardedTransport::connect(sim, strict_lim).unwrap();

    // Start at pos = (-160 + 400) / 4 = 60.
    let h0 = g.health().unwrap();
    assert_eq!(h0.position_steps, 60);
    assert_eq!(g.limits().max_shutter_actuations, 0);

    // 1. Soft-stop bounds [-160, 400].
    expect_safety_violation(
        g.step_to(-161, 600),
        SafetyViolationKind::SoftStopOutOfRange,
    );
    expect_safety_violation(
        g.step_to(i32::MIN, 600),
        SafetyViolationKind::SoftStopOutOfRange,
    );
    expect_safety_violation(g.step_to(401, 600), SafetyViolationKind::SoftStopOutOfRange);
    expect_safety_violation(
        g.step_to(i32::MAX, 600),
        SafetyViolationKind::SoftStopOutOfRange,
    );

    // 2. Single-command slew bound (<= 32 steps).
    expect_safety_violation(g.step_to(93, 600), SafetyViolationKind::StepDeltaExceeded);
    let ok_step = g.step_to(90, 800).unwrap();
    assert_eq!(ok_step.final_pos_steps, 90);

    // 3. Velocity bounds [60, 2500] warm and [60, 1500] cold (<= 5.0 C, 40% derating).
    expect_safety_violation(g.step_to(95, 59), SafetyViolationKind::VelocityOutOfRange);
    expect_safety_violation(
        g.step_to(95, 2_501),
        SafetyViolationKind::VelocityOutOfRange,
    );
    g.sim_set_temperature_deci_c(45); // 4.5 C
    expect_safety_violation(
        g.step_to(95, 1_501),
        SafetyViolationKind::ColdVelocityExceeded,
    );
    assert!(g.step_to(95, 1_500).is_ok());
    g.sim_set_temperature_deci_c(240);

    // 4. Rapid reversal / inter-command cooldown rejection.
    g.sim_set_faults(SimFaults {
        zero_inter_move_gap: true,
        ..SimFaults::default()
    });
    let _ = g.step_to(110, 800).unwrap();
    expect_safety_violation(g.step_to(100, 800), SafetyViolationKind::CooldownNotElapsed);
    g.sim_advance_clock_ms(12);
    assert!(g.step_to(100, 800).is_ok());
    g.sim_set_faults(SimFaults::default());

    // 5. Rolling coil duty-cycle cap (force tight 25 ms/10 s cap via custom TOML!).
    let tight_toml = prof
        .safety
        .to_toml_string()
        .replace("max_duty_ms = 2000", "max_duty_ms = 25");
    let tight_lim = SafetyLimits::from_toml_str(&tight_toml).unwrap();
    let mut g_duty =
        GuardedTransport::connect(SimTransport::new(prof.clone(), tol, 7), tight_lim).unwrap();
    expect_safety_violation(
        g_duty.step_to(112, 400), // 130 ms move + 5 ms settle > 25 ms window cap
        SafetyViolationKind::CoilDutyExceeded,
    );

    // 6. Shutter wear default = 0 blocks both direct RAW and trial RAW capture.
    expect_safety_violation(
        g.capture_raw_still(),
        SafetyViolationKind::ShutterBudgetExceeded,
    );
    expect_safety_violation(
        g.run_af_trial(&TrialRequest {
            scene_index: 0,
            initial_pos_steps: 100,
            roi_x_norm: 0.5,
            roi_y_norm: 0.5,
            f_number: 2.8,
            capture_raw_still: true,
            trial_seed: 1,
        }),
        SafetyViolationKind::ShutterBudgetExceeded,
    );
    assert_eq!(g.audit().shutter_actuations, 0);

    // 7. Thermal cutout (>= max_temp_deci_c) aborts and auto-reverts Candidate -> Stock!
    g.sim_advance_clock_ms(20);
    let _ = g.set_controller_slot(ControllerSlot::Candidate).unwrap();
    let cutout = g.limits().max_temp_deci_c;
    g.sim_set_temperature_deci_c(cutout + 1);
    expect_safety_violation(g.step_to(104, 500), SafetyViolationKind::ThermalAbort);
    assert_eq!(g.sim_active_slot(), ControllerSlot::Stock);
    assert!(g.audit().auto_reverts >= 1);
    g.sim_set_temperature_deci_c(240);

    // 8. Low-battery cutout (< min_battery_soc_pct) aborts and auto-reverts!
    let _ = g.set_controller_slot(ControllerSlot::Candidate).unwrap();
    let min_bat = g.limits().min_battery_soc_pct;
    g.sim_set_battery_soc_pct(min_bat - 1);
    expect_safety_violation(g.step_to(104, 500), SafetyViolationKind::BatteryTooLow);
    assert_eq!(g.sim_active_slot(), ControllerSlot::Stock);
    g.sim_set_battery_soc_pct(85);

    // 9. Zero-flash violation aborts and auto-reverts immediately!
    g.sim_set_faults(SimFaults {
        inject_flash_writes: 1,
        ..SimFaults::default()
    });
    expect_safety_violation(
        g.step_to(104, 500),
        SafetyViolationKind::FlashWriteForbidden,
    );
    g.sim_set_faults(SimFaults::default());

    // 10. Hot-swap > 50 ms budget fails closed!
    let tune_payload = TuneVector::nominal(10.0, 2.5).to_hotswap_payload().unwrap();
    g.sim_set_faults(SimFaults {
        inject_hotswap_latency_us: Some(55_000),
        ..SimFaults::default()
    });
    expect_safety_violation(
        g.hot_swap(&tune_payload),
        SafetyViolationKind::HotSwapLatencyExceeded,
    );
    g.sim_set_faults(SimFaults::default());

    // 11. Heartbeat loss (> heartbeat_timeout_ms) reverts device to Stock & rejects step fail-closed!
    let _ = g.heartbeat().unwrap();
    let _ = g.set_controller_slot(ControllerSlot::Candidate).unwrap();
    let hb = g.limits().heartbeat_timeout_ms;
    g.sim_advance_clock_ms(u64::from(hb) + 150);
    assert_eq!(
        g.sim_active_slot(),
        ControllerSlot::Stock,
        "device hardware watchdog must revert to Stock before host next acts"
    );
    assert!(matches!(
        g.step_to(104, 500),
        Err(TetherError::HeartbeatExpired { elapsed_ms, limit_ms })
            if elapsed_ms >= u64::from(hb) + 150 && limit_ms == u64::from(hb)
    ));
    let _ = g.heartbeat().unwrap();

    // 12. Mid-session cable disconnect triggers emergency revert_to_stock!
    let reverts_before = g.audit().auto_reverts;
    g.sim_set_faults(SimFaults {
        disconnect_next: true,
        ..SimFaults::default()
    });
    assert!(matches!(
        g.step_to(104, 500),
        Err(TetherError::Disconnected(_))
    ));
    assert_eq!(g.audit().auto_reverts, reverts_before + 1);

    // 13. Non-GR profiles enforce their distinct custom TOML limits with zero code edits.
    for (cam, ok_pos, ok_sps) in [
        ("ref_ff_dualpixel", 560, 4_000),
        ("ref_compact_cdaf", 130, 1_500),
        ("fuji_x100vi", 150, 1_600),
    ] {
        let p = CameraHilProfile::builtin(cam).unwrap();
        let bad_hi = p.safety.pos_max_steps + 1;
        let lim = SafetyLimits::from_toml_str(&p.safety.to_toml_string()).unwrap();
        let mut gc = GuardedTransport::connect(
            SimTransport::new(p.clone(), BodyTolerance::nominal_for(&p), 99),
            lim,
        )
        .unwrap();
        expect_safety_violation(
            gc.step_to(bad_hi, ok_sps),
            SafetyViolationKind::SoftStopOutOfRange,
        );
        assert!(gc.step_to(ok_pos, ok_sps).is_ok(), "{cam} valid move");
    }
}

#[test]
fn t03_rpc_v1_crc32_corruption_disconnect_revert_and_tier_gating() {
    // Wire-level corruption tests.
    let frame = RpcFrame {
        kind: FrameKind::Request,
        op: RpcOp::Probe,
        flags: 0,
        seq: 7,
        payload: b"{\"hello\":\"world\"}".to_vec(),
    };
    let wire = encode_frame(&frame).unwrap();
    let decoded = read_frame(&mut wire.as_slice()).unwrap().unwrap();
    assert_eq!(decoded, frame);

    // Clean EOF -> Ok(None).
    assert!(read_frame(&mut [].as_slice()).unwrap().is_none());

    // Header flip, payload flip, and CRC trailer flip all fail closed!
    for flip_idx in [5usize, 10, 18, wire.len() - 1] {
        let mut bad = wire.clone();
        bad[flip_idx] ^= 0x04;
        assert!(
            matches!(
                read_frame(&mut bad.as_slice()),
                Err(TetherError::CrcMismatch { .. } | TetherError::Protocol(_))
            ),
            "byte flip at {flip_idx} must be rejected"
        );
    }

    // Bad magic, bad version, oversized payload, truncated mid-frame.
    let mut bad_magic = wire.clone();
    bad_magic[0] = b'X';
    assert!(matches!(
        read_frame(&mut bad_magic.as_slice()),
        Err(TetherError::Protocol(_))
    ));
    let mut bad_ver = wire.clone();
    bad_ver[4] = 99;
    assert!(matches!(
        read_frame(&mut bad_ver.as_slice()),
        Err(TetherError::Protocol(_))
    ));
    let mut oversize = wire.clone();
    let too_big = (MAX_RPC_PAYLOAD_BYTES as u32) + 1;
    oversize[12..16].copy_from_slice(&too_big.to_le_bytes());
    assert!(matches!(
        read_frame(&mut oversize.as_slice()),
        Err(TetherError::Protocol(_))
    ));
    assert!(matches!(
        read_frame(&mut &wire[..wire.len() - 3]),
        Err(TetherError::Disconnected(_))
    ));

    // Full client <-> server duplex session + corrupt hot-swap rejection + EOF auto-revert!
    let ((c_rx, c_tx), (mut s_rx, mut s_tx)) = duplex_pair();
    let prof = CameraHilProfile::builtin("ref_ff_dualpixel").unwrap();
    let lim = prof.safety.clone();
    let server_handle = thread::spawn(move || {
        let sim = SimTransport::new(prof.clone(), BodyTolerance::nominal_for(&prof), 123);
        let mut srv = RpcServer::new(sim);
        let served = srv.serve_until_eof(&mut s_rx, &mut s_tx).unwrap();
        let inner = srv.into_handler();
        (served, inner.active_slot(), inner.revert_calls())
    });

    {
        let client = RpcClient::new(c_rx, c_tx);
        let mut g = GuardedTransport::connect(client, lim).unwrap();
        assert_eq!(g.caps().camera_id, "ref_ff_dualpixel");
        let _ = g.step_to(540, 4_000).unwrap();
        let snap = g.capture_snapshot().unwrap();
        assert!(snap.phase.is_some());
        let mut bad_swap = HotSwapPayload::new(HotSwapSlot::Model, "m_v1", vec![1, 2, 3, 4]);
        bad_swap.crc32 ^= 0xDEAD_BEEF;
        expect_safety_violation(g.hot_swap(&bad_swap), SafetyViolationKind::BadPayloadCrc);
        let ok_swap = HotSwapPayload::new(HotSwapSlot::Model, "m_v1", vec![9; 128]);
        let rcpt = g.hot_swap(&ok_swap).unwrap();
        assert!(rcpt.swap_latency_us < 50_000);
        let bench = g
            .bench_model(&BenchRequest {
                warmup_iters: 1,
                measure_iters: 4,
                input_seed: 7,
            })
            .unwrap();
        assert_eq!(bench.model_generation, 1);
        let _ = g.set_controller_slot(ControllerSlot::Candidate).unwrap();
        // Drop client without calling revert -> server MUST auto-revert on EOF!
    }
    let (served, final_slot, revert_calls) = server_handle.join().unwrap();
    assert!(served >= 6);
    assert_eq!(final_slot, ControllerSlot::Stock);
    assert!(
        revert_calls >= 1,
        "EOF disconnect must auto-revert to Stock"
    );

    // Tier 0 (stock PTP/HTTP) and Tier 1 (RAM agent only) graceful capability gating.
    for tier in [TetherTier::Tier0Stock, TetherTier::Tier1RamAgent] {
        let mut p = CameraHilProfile::builtin("fuji_x100vi").unwrap();
        p.caps.tier = tier;
        p.caps.flags.exact_step_control = false;
        p.caps.flags.raw_phase_stream = false;
        p.caps.flags.ab_controller_switch = false;
        if tier == TetherTier::Tier0Stock {
            p.caps.flags.ram_hot_swap = false;
            p.caps.flags.on_silicon_bench = false;
        }
        let mut gt = GuardedTransport::connect(
            SimTransport::new(p.clone(), BodyTolerance::nominal_for(&p), 5),
            p.safety,
        )
        .unwrap();
        // Live-view capture works on all tiers including Tier 0 stock!
        assert!(gt.capture_snapshot().is_ok());
        // Tier 2 step_to & A/B switch cleanly report UnsupportedCapability.
        assert!(matches!(
            gt.step_to(130, 1_000),
            Err(TetherError::UnsupportedCapability { .. })
        ));
        assert!(matches!(
            gt.set_controller_slot(ControllerSlot::Candidate),
            Err(TetherError::UnsupportedCapability { .. })
        ));
        let model = HotSwapPayload::new(HotSwapSlot::Model, "m_v1", vec![7; 64]);
        if tier == TetherTier::Tier0Stock {
            assert!(matches!(
                gt.hot_swap(&model),
                Err(TetherError::UnsupportedCapability { .. })
            ));
        } else {
            assert!(gt.hot_swap(&model).is_ok());
            assert!(gt
                .bench_model(&BenchRequest {
                    warmup_iters: 1,
                    measure_iters: 4,
                    input_seed: 1,
                })
                .is_ok());
        }
    }

    // 4. Remote `af-hil-rpc` errors preserve typed `TetherError` variants (`HeartbeatExpired`,
    //    `CrcMismatch`, `SafetyViolation`, `Protocol`, `LensChanged`) so `GuardedTransport`
    //    ALWAYS invokes `force_revert()` (never flattened into passive `DeviceRejected`)!
    use gr_af_hil::{
        BenchReceipt, DeviceCaps, DeviceHealth, HotSwapReceipt, LiveSnapshot, RawStillAnchor,
        StepReceipt,
    };
    struct FaultServer {
        inner: SimTransport,
        next_err: std::sync::Arc<std::sync::Mutex<Option<TetherError>>>,
        reverts: std::sync::Arc<std::sync::atomic::AtomicU32>,
    }
    impl TetherTransport for FaultServer {
        fn probe(&mut self) -> Result<DeviceCaps, TetherError> {
            self.inner.probe()
        }
        fn health(&mut self) -> Result<DeviceHealth, TetherError> {
            self.inner.health()
        }
        fn heartbeat(&mut self, ttl: u32) -> Result<DeviceHealth, TetherError> {
            self.inner.heartbeat(ttl)
        }
        fn step_to(&mut self, t: i32, v: u32) -> Result<StepReceipt, TetherError> {
            if let Some(e) = self.next_err.lock().unwrap().take() {
                return Err(e);
            }
            self.inner.step_to(t, v)
        }
        fn set_aperture(&mut self, f: f64) -> Result<f64, TetherError> {
            self.inner.set_aperture(f)
        }
        fn capture_snapshot(&mut self) -> Result<LiveSnapshot, TetherError> {
            self.inner.capture_snapshot()
        }
        fn capture_raw_still(&mut self) -> Result<RawStillAnchor, TetherError> {
            self.inner.capture_raw_still()
        }
        fn hot_swap(&mut self, p: &HotSwapPayload) -> Result<HotSwapReceipt, TetherError> {
            let mut r = self.inner.hot_swap(p)?;
            if let Some(TetherError::SafetyViolation {
                kind: SafetyViolationKind::FlashWriteForbidden,
                ..
            }) = self.next_err.lock().unwrap().take()
            {
                r.flash_writes = 2;
            }
            Ok(r)
        }
        fn bench_model(&mut self, r: &BenchRequest) -> Result<BenchReceipt, TetherError> {
            self.inner.bench_model(r)
        }
        fn set_controller_slot(
            &mut self,
            s: ControllerSlot,
        ) -> Result<ControllerSlot, TetherError> {
            self.inner.set_controller_slot(s)
        }
        fn run_af_trial(&mut self, r: &TrialRequest) -> Result<TrialOutcome, TetherError> {
            self.inner.run_af_trial(r)
        }
        fn revert_to_stock(&mut self) -> Result<DeviceHealth, TetherError> {
            self.reverts
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner.revert_to_stock()
        }
    }

    let prof = CameraHilProfile::builtin("ricoh_gr4").unwrap();
    let next_err = std::sync::Arc::new(std::sync::Mutex::new(None));
    let reverts = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
    let ((cli_rx, cli_tx), (mut srv_rx, mut srv_tx)) = gr_af_hil::duplex_pair();
    let fsrv = FaultServer {
        inner: SimTransport::new(prof.clone(), BodyTolerance::nominal_for(&prof), 99),
        next_err: std::sync::Arc::clone(&next_err),
        reverts: std::sync::Arc::clone(&reverts),
    };
    let th = std::thread::spawn(move || {
        let mut srv = RpcServer::new(fsrv);
        let _ = srv.serve_until_eof(&mut srv_rx, &mut srv_tx);
    });
    let mut g_rpc =
        GuardedTransport::connect(RpcClient::new(cli_rx, cli_tx), prof.safety.clone()).unwrap();
    for (idx, injected) in [
        TetherError::HeartbeatExpired {
            elapsed_ms: 620,
            limit_ms: 500,
        },
        TetherError::CrcMismatch {
            expected: 0xAAAA,
            actual: 0xBBBB,
        },
        TetherError::SafetyViolation {
            kind: SafetyViolationKind::StepDeltaExceeded,
            detail: "rtos slew".to_string(),
        },
        TetherError::Protocol("rtos mbox bad magic".to_string()),
        TetherError::LensChanged {
            expected: "gr_18_3mm_f2_8_iv".to_string(),
            actual: "other".to_string(),
        },
    ]
    .into_iter()
    .enumerate()
    {
        let _ = g_rpc
            .set_controller_slot(ControllerSlot::Candidate)
            .unwrap();
        let prev_rev = g_rpc.audit().auto_reverts;
        let prev_srv = reverts.load(std::sync::atomic::Ordering::SeqCst);
        *next_err.lock().unwrap() = Some(injected);
        let err = g_rpc.step_to(110, 1_200).expect_err("must reject");
        assert!(
            !matches!(err, TetherError::DeviceRejected { .. }),
            "case {idx}: flattened to DeviceRejected: {err:?}"
        );
        assert_eq!(g_rpc.audit().auto_reverts, prev_rev + 1, "case {idx}");
        assert_eq!(
            reverts.load(std::sync::atomic::Ordering::SeqCst),
            prev_srv + 1,
            "case {idx}"
        );
        assert_eq!(g_rpc.audit().active_slot, ControllerSlot::Stock);
    }
    // Non-zero `receipt.flash_writes` over RPC updates `flash_writes_observed` AND auto-reverts!
    *next_err.lock().unwrap() = Some(TetherError::SafetyViolation {
        kind: SafetyViolationKind::FlashWriteForbidden,
        detail: "inject".to_string(),
    });
    let m = HotSwapPayload::new(HotSwapSlot::Model, "m_v1", vec![1; 32]);
    expect_safety_violation(g_rpc.hot_swap(&m), SafetyViolationKind::FlashWriteForbidden);
    assert_eq!(g_rpc.audit().flash_writes_observed, 2);
    drop(g_rpc);
    th.join().unwrap();

    // 5. Boundary thermal `>=` abort (exact equality `temp == max_temp_deci_c` aborts) AND
    //    same-lens `acknowledge_lens_swap` does NOT reset rolling coil duty!
    let mut g_eq = GuardedTransport::connect(
        SimTransport::new(prof.clone(), BodyTolerance::nominal_for(&prof), 17),
        prof.safety,
    )
    .unwrap();
    g_eq.sim_set_temperature_deci_c(420);
    expect_safety_violation(g_eq.health(), SafetyViolationKind::ThermalAbort);

    let xt30 = CameraHilProfile::builtin("fuji_xt30iii").unwrap();
    let mut g_xt = GuardedTransport::connect(
        SimTransport::new(xt30.clone(), BodyTolerance::nominal_for(&xt30), 23),
        xt30.safety,
    )
    .unwrap();
    let _ = g_xt.step_to(140, 1_500).unwrap();
    let coil_before = g_xt.audit().rolling_coil_ms;
    let gen_before = g_xt.calibration_generation();
    assert!(coil_before > 0.0);
    let _ = g_xt.acknowledge_lens_swap().unwrap();
    assert!(
        (g_xt.audit().rolling_coil_ms - coil_before).abs() < 1e-6,
        "same-lens acknowledge_lens_swap must not clear rolling coil duty"
    );
    assert_eq!(g_xt.calibration_generation(), gen_before);
}

#[test]
fn t04_focus_bracket_oracle_substep_rmse_motion_rejection_and_shards() {
    // Sub-step ground-truth oracle accuracy (<= 0.35 step RMSE!) across diverse cameras.
    for cam in [
        "ricoh_gr4",
        "ref_ff_dualpixel",
        "ref_compact_cdaf",
        "fuji_x100vi",
        "fuji_xt30iii",
    ] {
        let prof = CameraHilProfile::builtin(cam).unwrap();
        let tol = BodyTolerance::sample_dr(&prof, 0xB4AC_0001);
        let sim = SimTransport::new(prof.clone(), tol, 0x1234);
        let mut g = GuardedTransport::connect(sim, prof.safety.clone()).unwrap();

        let stroke = prof.safety.pos_max_steps - prof.safety.pos_min_steps;
        let half = (stroke / 5).clamp(48, 120);
        let stride = (half / 14).max(2);
        let mut sq_peak_err = 0.0;
        let mut sq_lash_err = 0.0;
        let n_scenes = 10usize;

        for i in 0..n_scenes {
            let center = prof.safety.pos_min_steps
                + ((stroke as f64) * (0.30 + 0.04 * (i as f64))).round() as i32;
            let true_peak = f64::from(center) + 0.37 * ((i as f64) - 4.5);
            g.sim_set_scene(SimScene {
                true_focus_steps: true_peak,
                ev: 8.5,
                contrast: 0.78,
                drift_steps_per_sample: 0.0,
                shake_gyro_rad_s: 0.002,
            });
            let cfg = BracketConfig::zero_wear(
                format!("{cam}_s{i}"),
                center - half,
                center + half,
                stride,
                16,
                prof.safety.max_velocity_sps,
            );
            let res = run_focus_bracket(&mut g, &cfg).expect("clean stationary bracket");
            // Reverse peak lands at `true_peak`, forward peak at `true_peak + backlash`.
            let err_rev = res.reverse_fit.peak_steps - true_peak;
            let err_fwd = (res.forward_fit.peak_steps - tol.backlash_steps) - true_peak;
            let err_true = 0.5 * (err_rev + err_fwd);
            let err_lash = res.signed_backlash_steps - tol.backlash_steps;
            sq_peak_err += err_true * err_true;
            sq_lash_err += err_lash * err_lash;
        }

        let peak_rmse = (sq_peak_err / (n_scenes as f64)).sqrt();
        let lash_rmse = (sq_lash_err / (n_scenes as f64)).sqrt();
        assert!(
            peak_rmse <= 0.35,
            "{cam}: bracket peak RMSE {peak_rmse:.3} steps > 0.35 budget"
        );
        assert!(
            lash_rmse <= 0.40,
            "{cam}: bracket backlash RMSE {lash_rmse:.3} steps > 0.40 budget"
        );
        assert_eq!(g.audit().shutter_actuations, 0, "{cam}: 0 shutter wear");
    }

    // Moving-scene rejection (both target drift and IMU camera shake) vs rigid backlash.
    let prof = CameraHilProfile::builtin("ricoh_gr4").unwrap();
    let mut high_lash = BodyTolerance::nominal_for(&prof);
    high_lash.backlash_steps = 13.5;
    let mut g = GuardedTransport::connect(
        SimTransport::new(prof.clone(), high_lash, 88),
        prof.safety.clone(),
    )
    .unwrap();
    let bcfg = BracketConfig::zero_wear("motion_test", 90, 230, 4, 16, 1_000);

    // Rigid 13.5-step backlash with stationary target passes cleanly!
    g.sim_set_scene(SimScene {
        true_focus_steps: 155.0,
        ev: 8.0,
        contrast: 0.75,
        drift_steps_per_sample: 0.0,
        shake_gyro_rad_s: 0.003,
    });
    let clean = run_focus_bracket(&mut g, &bcfg).unwrap();
    assert!((clean.signed_backlash_steps - 13.5).abs() < 0.35);

    // Moving subject mid-bracket is rejected by peak shape/asymmetry or negative-lash gate!
    g.sim_set_scene(SimScene {
        true_focus_steps: 140.0,
        ev: 8.0,
        contrast: 0.75,
        drift_steps_per_sample: 0.45,
        shake_gyro_rad_s: 0.003,
    });
    assert!(matches!(
        run_focus_bracket(&mut g, &bcfg),
        Err(TetherError::SceneMotionRejected { .. })
    ));

    // Handheld camera shake exceeding IMU gyro threshold is rejected!
    g.sim_set_scene(SimScene {
        true_focus_steps: 155.0,
        ev: 8.0,
        contrast: 0.75,
        drift_steps_per_sample: 0.0,
        shake_gyro_rad_s: 0.09,
    });
    assert!(matches!(
        run_focus_bracket(&mut g, &bcfg),
        Err(TetherError::SceneMotionRejected { .. })
    ));

    // Self-labeled `af/data`-compatible shard emission + `valid_mask` verification.
    let tmp = tempfile::tempdir().unwrap();
    let manifest = write_dataset_shard(
        tmp.path(),
        "gr4_hil_0000",
        &clean.records,
        1,
        2,
        g.audit().shutter_actuations,
    )
    .unwrap();
    assert_eq!(manifest.record_count, clean.records.len());
    assert_eq!(manifest.shutter_actuations, 0);
    let expected_mask = VALID_LV_SHARPNESS
        | VALID_LV_LUMA_PATCH
        | VALID_PHASE_STRIP
        | VALID_PHASE_DISPARITY
        | VALID_AF_TRACE
        | VALID_IMU_GYRO
        | VALID_GT_PEAK_STEP
        | VALID_GT_BACKLASH;
    assert_eq!(manifest.valid_mask_intersection, expected_mask);
    let shard_bytes = fs::read(tmp.path().join(&manifest.shard_file)).unwrap();
    let mut h = Sha256::new();
    h.update(&shard_bytes);
    assert_eq!(hex::encode(h.finalize()), manifest.shard_sha256);
    let first_line = std::str::from_utf8(&shard_bytes)
        .unwrap()
        .lines()
        .next()
        .unwrap();
    let rec: SelfLabeledRecord = serde_json::from_str(first_line).unwrap();
    assert_eq!(rec.valid_mask, expected_mask);

    // CDAF-only camera emits valid shard with phase & IMU bits cleanly 0 (no NaNs!).
    let p_cdaf = CameraHilProfile::builtin("ref_compact_cdaf").unwrap();
    let mut g_cdaf = GuardedTransport::connect(
        SimTransport::new(p_cdaf.clone(), BodyTolerance::nominal_for(&p_cdaf), 33),
        p_cdaf.safety,
    )
    .unwrap();
    g_cdaf.sim_set_scene(SimScene {
        true_focus_steps: 200.0,
        ev: 9.0,
        contrast: 0.80,
        drift_steps_per_sample: 0.0,
        shake_gyro_rad_s: 0.0,
    });
    let cdaf_res = run_focus_bracket(
        &mut g_cdaf,
        &BracketConfig::zero_wear("cdaf_s0", 120, 280, 5, 16, 1_800),
    )
    .unwrap();
    for r in &cdaf_res.records {
        assert_eq!(
            r.valid_mask & (VALID_PHASE_STRIP | VALID_PHASE_DISPARITY | VALID_IMU_GYRO),
            0
        );
        assert_ne!(r.valid_mask & (VALID_LV_SHARPNESS | VALID_GT_PEAK_STEP), 0);
    }

    // Opt-in single RAW still anchor works on X-Trans 6x6 Fujifilm X100VI when budgeted.
    let mut p_fuji = CameraHilProfile::builtin("fuji_x100vi").unwrap();
    p_fuji.safety.max_shutter_actuations = 1;
    let mut g_fuji = GuardedTransport::connect(
        SimTransport::new(p_fuji.clone(), BodyTolerance::nominal_for(&p_fuji), 55),
        p_fuji.safety,
    )
    .unwrap();
    g_fuji.sim_set_scene(SimScene {
        true_focus_steps: 240.0,
        ev: 9.0,
        contrast: 0.82,
        drift_steps_per_sample: 0.0,
        shake_gyro_rad_s: 0.002,
    });
    let mut raw_cfg = BracketConfig::zero_wear("fuji_raw", 170, 310, 5, 16, 1_600);
    raw_cfg.capture_peak_raw_anchor = true;
    let fuji_res = run_focus_bracket(&mut g_fuji, &raw_cfg).unwrap();
    assert_eq!(g_fuji.audit().shutter_actuations, 1);
    let raw = fuji_res.raw_anchor.unwrap();
    assert_eq!(raw.cfa_kind, ColorFilterKind::XTrans6x6);
    assert_ne!(fuji_res.records[0].valid_mask & VALID_RAW_ANCHOR, 0);
}

#[test]
fn t05_sysid_recovers_all_5_tolerances_under_30_sweeps_across_camera_matrix() {
    let mut max_lash_err = 0.0_f64;
    let mut max_gain_rel = 0.0_f64;
    let mut max_zp_err = 0.0_f64;
    let mut max_fs_err = 0.0_f64;
    let mut max_rn_rel = 0.0_f64;
    let mut max_sweeps = 0usize;

    for cam in [
        "ricoh_gr4",
        "ricoh_gr3",
        "ricoh_gr3x",
        "ref_ff_dualpixel",
        "ref_compact_cdaf",
        "fuji_x100vi",
        "fuji_xt30iii",
    ] {
        let prof = CameraHilProfile::builtin(cam).unwrap();
        let stroke = prof.safety.pos_max_steps - prof.safety.pos_min_steps;
        let half = (stroke / 5).clamp(52, 130);
        let stride = (half / 14).max(2);

        for unit in 0..4u64 {
            let seed = 0x5151_D000 + unit * 97;
            let tol = BodyTolerance::sample_dr(&prof, seed);
            let mut g = GuardedTransport::connect(
                SimTransport::new(prof.clone(), tol, seed ^ 0xCAFE),
                prof.safety.clone(),
            )
            .unwrap();

            let cfg = SysIdConfig {
                max_sweeps: 24,
                half_span_steps: half,
                stride_steps: stride,
                ..SysIdConfig::default()
            };
            let cal = identify_body(&mut g, &cfg, |tr, idx, _stopped| {
                let s = tr.sim_select_scene(idx * 2);
                Ok(s.true_focus_steps.round() as i32)
            })
            .expect("sys-ID converges");

            assert!(
                cal.sweeps_used < MAX_SYSID_SWEEPS,
                "{cam} unit {unit}: used {} sweeps >= 30",
                cal.sweeps_used
            );
            assert_eq!(cal.shutter_actuations, 0);
            max_sweeps = max_sweeps.max(cal.sweeps_used);

            // 1. Exact AC1(c) gate: backlash within <= 0.40 steps across all 7 profiles.
            let lash_err = (cal.backlash_steps - tol.backlash_steps).abs();
            max_lash_err = max_lash_err.max(lash_err);
            assert!(
                lash_err <= 0.40,
                "{cam} unit {unit}: backlash err {lash_err:.3} > 0.40 (est={:.3}, true={:.3})",
                cal.backlash_steps,
                tol.backlash_steps
            );
            if tol.backlash_steps < 0.80 {
                assert!(
                    cal.low_lash_skip_reversal,
                    "{cam} unit {unit}: low-lash VCM/linear should flag skip_reversal"
                );
            }

            // 2 & 3. Exact AC1(c) gate: phase slope <= 1.5% rel & zero-point <= 0.30 step
            // on all 6 phase cameras; clean NotApplicableCdafOnly degradation on CDAF-only!
            if prof.caps.phase_kind.has_phase() {
                assert_eq!(cal.phase_status, PhaseCalStatus::Calibrated);
                let gain_est = cal.phase_gain_scale.unwrap();
                let gain_rel = (gain_est - tol.phase_gain_scale).abs() / tol.phase_gain_scale;
                max_gain_rel = max_gain_rel.max(gain_rel);
                assert!(
                    gain_rel <= 0.015,
                    "{cam} unit {unit}: phase slope rel err {gain_rel:.4} > 0.015"
                );
                let zp_est = cal.zero_point_steps.unwrap();
                let zp_err = (zp_est - tol.zero_point_steps).abs();
                max_zp_err = max_zp_err.max(zp_err);
                assert!(
                    zp_err <= 0.30,
                    "{cam} unit {unit}: zero-point err {zp_err:.3} > 0.30 (est={zp_est:.3}, true={:.3})",
                    tol.zero_point_steps
                );
            } else {
                assert_eq!(cal.phase_status, PhaseCalStatus::NotApplicableCdafOnly);
                assert!(cal.phase_slope_px_per_step.is_none());
                assert!(cal.phase_gain_scale.is_none());
                assert!(cal.zero_point_steps.is_none());
            }

            // 4. Aperture focus shift (per photographic stop = 2*log2(f/f_open)) <= 0.40 steps/stop.
            let fs_err = (cal.focus_shift_steps_per_stop - tol.focus_shift_steps_per_stop).abs();
            max_fs_err = max_fs_err.max(fs_err);
            assert!(
                fs_err <= 0.40,
                "{cam} unit {unit}: focus-shift err {fs_err:.3} (est={:.3}, true={:.3})",
                cal.focus_shift_steps_per_stop,
                tol.focus_shift_steps_per_stop
            );

            // 5. Input-referred read-noise scale within 15% relative.
            let rn_rel = (cal.read_noise_scale - tol.read_noise_scale).abs() / tol.read_noise_scale;
            max_rn_rel = max_rn_rel.max(rn_rel);
            assert!(
                rn_rel <= 0.15,
                "{cam} unit {unit}: read-noise rel err {rn_rel:.3} (est={:.3}, true={:.3})",
                cal.read_noise_scale,
                tol.read_noise_scale
            );
        }
    }
    eprintln!(
        "[t05-7profiles-28units] sweeps<={max_sweeps} max_lash={max_lash_err:.3} max_kpd_rel={:.3}% max_zp={max_zp_err:.3} max_fs={max_fs_err:.3} max_rn_rel={:.2}%",
        max_gain_rel * 100.0,
        max_rn_rel * 100.0
    );

    // Mid-calibration moving-scene retry stays cleanly < 30 sweeps!
    let prof = CameraHilProfile::builtin("ricoh_gr4").unwrap();
    let tol = BodyTolerance::sample_dr(&prof, 777);
    let mut g = GuardedTransport::connect(
        SimTransport::new(prof.clone(), tol, 777),
        prof.safety.clone(),
    )
    .unwrap();
    let mut injected_once = false;
    let cal = identify_body(
        &mut g,
        &SysIdConfig {
            half_span_steps: 56,
            stride_steps: 4,
            ..SysIdConfig::default()
        },
        |tr, idx, _stopped| {
            let mut s = tr.sim_select_scene(idx);
            if idx == 1 && !injected_once {
                injected_once = true;
                s.shake_gyro_rad_s = 0.12; // transient bump -> rejected & retried!
                tr.sim_set_scene(s);
            }
            Ok(s.true_focus_steps.round() as i32)
        },
    )
    .unwrap();
    assert_eq!(cal.rejected_motion_brackets, 1);
    assert!(cal.sweeps_used < MAX_SYSID_SWEEPS);
}

#[test]
fn t06_interchangeable_lens_swap_invalidation_on_fuji_xt30iii() {
    let xt30_zoom = CameraHilProfile::builtin("fuji_xt30iii").unwrap();
    let tol_zoom = BodyTolerance::sample_dr(&xt30_zoom, 101);
    let mut g = GuardedTransport::connect(
        SimTransport::new(xt30_zoom.clone(), tol_zoom, 101),
        xt30_zoom.safety.clone(),
    )
    .unwrap();

    let cal_zoom = identify_body(
        &mut g,
        &SysIdConfig {
            half_span_steps: 90,
            stride_steps: 6,
            ..SysIdConfig::default()
        },
        |tr, idx, _| Ok(tr.sim_select_scene(idx).true_focus_steps as i32),
    )
    .unwrap();
    assert_eq!(cal_zoom.stamp.lens_id, "xf_23mm_f2_r_wr");

    // Physically swap lens to high-backlash XF 35mm f/1.4 R mid-session!
    let xt30_prime = CameraHilProfile::builtin("fuji_xt30iii")
        .unwrap()
        .with_lens("xf_35mm_f1_4_r")
        .unwrap();
    let tol_prime = BodyTolerance::sample_dr(&xt30_prime, 202);
    let _ = g.set_controller_slot(ControllerSlot::Candidate).unwrap();
    g.sim_mount_lens(xt30_prime.caps.lens.clone(), tol_prime);

    // 1. Live GuardedTransport immediately blocks stepping with LensChanged & reverts to Stock!
    assert!(matches!(
        g.step_to(210, 1_000),
        Err(TetherError::LensChanged { ref expected, ref actual })
            if expected == "xf_23mm_f2_r_wr" && actual == "xf_35mm_f1_4_r"
    ));
    assert_eq!(g.sim_active_slot(), ControllerSlot::Stock);

    // 2. Acknowledge lens swap (loads XF 35mm safety profile & bumps calibration_generation),
    //    then verify stale XF 23mm calibration is rejected before running a single trial!
    let new_caps = g.acknowledge_lens_swap().unwrap();
    assert_eq!(new_caps.lens.lens_id, "xf_35mm_f1_4_r");
    assert!(matches!(
        run_hillclimb(&mut g, &HillClimbConfig::default(), Some(&cal_zoom)),
        Err(TetherError::LensChanged { .. })
    ));

    // 3. Re-calibrating on XF 35mm f/1.4 R recovers its stepper backlash in < 30 sweeps.
    let cal_prime = identify_body(
        &mut g,
        &SysIdConfig {
            half_span_steps: 72,
            stride_steps: 5,
            ..SysIdConfig::default()
        },
        |tr, idx, _| Ok(tr.sim_select_scene(idx).true_focus_steps as i32),
    )
    .unwrap();
    assert_eq!(cal_prime.stamp.lens_id, "xf_35mm_f1_4_r");
    assert!((cal_prime.backlash_steps - tol_prime.backlash_steps).abs() <= 0.40);
}

#[test]
fn t07_safe_interleaved_ab_hillclimb_closes_dr_gap_and_rolls_back_false_locks() {
    // 1. Reject `holdout` split unconditionally.
    let p0 = CameraHilProfile::builtin("ricoh_gr4").unwrap();
    let mut g0 = GuardedTransport::connect(
        SimTransport::new(p0.clone(), BodyTolerance::nominal_for(&p0), 1),
        p0.safety.clone(),
    )
    .unwrap();
    assert!(matches!(
        run_hillclimb(
            &mut g0,
            &HillClimbConfig {
                split_label: "holdout".to_string(),
                ..HillClimbConfig::default()
            },
            None,
        ),
        Err(TetherError::InvalidArgument(_))
    ));

    // 2. Across masked-1D PDAF + stepper (`ricoh_gr4`), X-Trans + PDAF (`fuji_x100vi`),
    //    X-Trans + interchangeable prime (`fuji_xt30iii` + `xf_35mm_f1_4_r`),
    //    Dual-Pixel + VCM (`ref_ff_dualpixel`), and CDAF-only (`ref_compact_cdaf`),
    //    shrink the unknown-tolerance DR-to-nominal utility gap by >= 65% in <= 60
    //    tethered trials with 0 shutter actuations and 0 safety violations!
    let cases: &[(&str, Option<&str>, u64)] = &[
        ("ricoh_gr4", None, 20261225),
        ("fuji_x100vi", None, 20261226),
        ("fuji_xt30iii", Some("xf_35mm_f1_4_r"), 20261227),
        ("ref_ff_dualpixel", None, 20261228),
        ("ref_compact_cdaf", None, 20261229),
    ];

    for &(cam, lens_opt, seed) in cases {
        let mut prof = CameraHilProfile::builtin(cam).unwrap();
        if let Some(lid) = lens_opt {
            prof = prof.with_lens(lid).unwrap();
        }
        let nom_tol = BodyTolerance::nominal_for(&prof);
        let mut dr_tol = BodyTolerance::sample_dr(&prof, seed);
        // Ensure strong out-of-tolerance perturbation on every archetype (incl. low-lash VCM)
        // so the DR-to-nominal gap is substantial and statistically decisive.
        if dr_tol.zero_point_steps.abs() < 2.4 {
            dr_tol.zero_point_steps = 3.2;
        }
        if dr_tol.focus_shift_steps_per_stop.abs() < 1.2 {
            dr_tol.focus_shift_steps_per_stop = 1.8;
        }

        let default_fine = if prof.caps.phase_kind.has_phase() {
            2.5
        } else {
            4.5
        };
        let nom_tune = TuneVector::nominal(prof.caps.lens.nominal_backlash_steps, default_fine);
        let eval_suite = build_trial_suite(
            prof.safety.pos_min_steps,
            prof.safety.pos_max_steps,
            prof.caps.lens.min_f_number,
            prof.caps.lens.max_f_number,
            12,
            24,
            seed ^ 0xEEAA_1122,
        );

        // (a) Nominal oracle ceiling on zero-tolerance body.
        let mut g_nom = GuardedTransport::connect(
            SimTransport::new(prof.clone(), nom_tol, seed),
            prof.safety.clone(),
        )
        .unwrap();
        let m_nom =
            evaluate_tune_on_suite(&mut g_nom, &nom_tune, &eval_suite, 400.0, 250.0).unwrap();

        // (b) Uncalibrated stock tune on severe DR body.
        let mut g_dr = GuardedTransport::connect(
            SimTransport::new(prof.clone(), dr_tol, seed),
            prof.safety.clone(),
        )
        .unwrap();
        let m_before =
            evaluate_tune_on_suite(&mut g_dr, &nom_tune, &eval_suite, 400.0, 250.0).unwrap();

        // (c) < 30-sweep sys-ID + <= 60-trial interleaved A/B Pareto hill-climb on DR body.
        let stroke = prof.safety.pos_max_steps - prof.safety.pos_min_steps;
        let half = (stroke / 5).clamp(52, 130);
        let cal = identify_body(
            &mut g_dr,
            &SysIdConfig {
                max_sweeps: 22,
                half_span_steps: half,
                stride_steps: (half / 14).max(2),
                ..SysIdConfig::default()
            },
            |tr, idx, _| Ok(tr.sim_select_scene(idx * 2).true_focus_steps as i32),
        )
        .unwrap();
        assert!(cal.sweeps_used < MAX_SYSID_SWEEPS);

        let hcfg = HillClimbConfig {
            max_trials: 60,
            seed,
            ..HillClimbConfig::default()
        };
        let report = run_hillclimb(&mut g_dr, &hcfg, Some(&cal)).unwrap();
        assert!(report.total_trials <= 60, "{cam}: exceeded 60-trial budget");
        assert!(
            report.stock_trials >= 4,
            "{cam}: must interleave paired Stock controls"
        );
        assert_eq!(report.shutter_actuations, 0, "{cam}: 0 shutter wear");
        assert_eq!(report.safety_violations, 0, "{cam}: 0 safety violations");
        assert!(
            report.max_hotswap_latency_us < 50_000,
            "{cam}: hot-swap < 50 ms"
        );
        assert!(report.reverted_to_stock, "{cam}: clean revert to Stock");
        assert!(
            report.best_candidate_metrics.false_lock_rate
                <= report.initial_candidate_metrics.false_lock_rate + 1e-9,
            "{cam}: false-lock rate must not regress"
        );

        let m_after =
            evaluate_tune_on_suite(&mut g_dr, &report.best_tune, &eval_suite, 400.0, 250.0)
                .unwrap();
        let gap_before = (m_nom.utility - m_before.utility).max(1e-6);
        let gap_after = (m_nom.utility - m_after.utility).max(0.0);
        let closure = 1.0 - (gap_after / gap_before);
        assert!(
            closure >= 0.65,
            "{cam}: DR-to-nominal gap closure {:.1}% < 65% (nom={:.4}, before={:.4}, after={:.4})",
            closure * 100.0,
            m_nom.utility,
            m_before.utility,
            m_after.utility
        );
    }

    // 3. Also prove pure cold-start (ZERO prior sys-ID calibration!) <= 60-trial interleaved
    //    hill-climb closes >= 65% of the DR-to-nominal gap on `ricoh_gr4` AND rolls back
    //    false-lock regressions!
    let p_cold = CameraHilProfile::builtin("ricoh_gr4").unwrap();
    let nom_t = TuneVector::nominal(10.0, 2.5);
    let dr_cold = BodyTolerance {
        phase_gain_scale: 1.15,
        backlash_steps: 5.5,
        zero_point_steps: 2.8,
        focus_shift_steps_per_stop: 1.6,
        read_noise_scale: 1.25,
    };
    let suite = build_trial_suite(-160, 400, 2.8, 16.0, 12, 24, 0xC01D_6899);
    let mut gn = GuardedTransport::connect(
        SimTransport::new(p_cold.clone(), BodyTolerance::nominal_for(&p_cold), 9),
        p_cold.safety.clone(),
    )
    .unwrap();
    let mn = evaluate_tune_on_suite(&mut gn, &nom_t, &suite, 400.0, 250.0).unwrap();
    let mut gd = GuardedTransport::connect(
        SimTransport::new(p_cold.clone(), dr_cold, 9),
        p_cold.safety.clone(),
    )
    .unwrap();
    let mb = evaluate_tune_on_suite(&mut gd, &nom_t, &suite, 400.0, 250.0).unwrap();
    let cold_rep = run_hillclimb(
        &mut gd,
        &HillClimbConfig {
            max_trials: 60,
            seed: 9,
            ..HillClimbConfig::default()
        },
        None,
    )
    .unwrap();
    assert!(cold_rep.total_trials <= 60);
    assert_eq!(cold_rep.safety_violations, 0);
    assert_eq!(cold_rep.shutter_actuations, 0);
    assert!(
        cold_rep.rolled_back_steps >= 1,
        "rejected probes must roll back"
    );
    let ma = evaluate_tune_on_suite(&mut gd, &cold_rep.best_tune, &suite, 400.0, 250.0).unwrap();
    let cold_closure = 1.0 - ((mn.utility - ma.utility).max(0.0) / (mn.utility - mb.utility));
    assert!(
        cold_closure >= 0.65,
        "cold-start GR4 gap closure {:.1}% < 65% (nom={:.4}, before={:.4}, after={:.4})",
        cold_closure * 100.0,
        mn.utility,
        mb.utility,
        ma.utility
    );

    // Invalid split labels and out-of-range `min_radius` reject cleanly without panicking.
    for bad_split in ["holdout", "HOLDOUT", "test", "eval", ""] {
        assert!(run_hillclimb(
            &mut gd,
            &HillClimbConfig {
                split_label: bad_split.to_string(),
                ..HillClimbConfig::default()
            },
            None,
        )
        .is_err());
    }
    for bad_min_r in [0.0, -0.1, 0.51, f64::NAN, f64::INFINITY] {
        assert!(run_hillclimb(
            &mut gd,
            &HillClimbConfig {
                min_radius: bad_min_r,
                ..HillClimbConfig::default()
            },
            None,
        )
        .is_err());
    }

    // 4. Explicit false-lock injection rollback test: any candidate with `zero_point_steps > 0.2`
    //    triggers catastrophic false locks and MUST be immediately rejected & rolled back!
    struct FalseLockTrap {
        inner: SimTransport,
        sabotage_active: bool,
    }
    impl TetherTransport for FalseLockTrap {
        fn probe(&mut self) -> Result<gr_af_hil::DeviceCaps, TetherError> {
            self.inner.probe()
        }
        fn health(&mut self) -> Result<gr_af_hil::DeviceHealth, TetherError> {
            self.inner.health()
        }
        fn heartbeat(&mut self, ttl_ms: u32) -> Result<gr_af_hil::DeviceHealth, TetherError> {
            self.inner.heartbeat(ttl_ms)
        }
        fn step_to(&mut self, t: i32, v: u32) -> Result<gr_af_hil::StepReceipt, TetherError> {
            self.inner.step_to(t, v)
        }
        fn set_aperture(&mut self, f: f64) -> Result<f64, TetherError> {
            self.inner.set_aperture(f)
        }
        fn capture_snapshot(&mut self) -> Result<gr_af_hil::LiveSnapshot, TetherError> {
            self.inner.capture_snapshot()
        }
        fn capture_raw_still(&mut self) -> Result<gr_af_hil::RawStillAnchor, TetherError> {
            self.inner.capture_raw_still()
        }
        fn hot_swap(
            &mut self,
            p: &HotSwapPayload,
        ) -> Result<gr_af_hil::HotSwapReceipt, TetherError> {
            if p.slot == HotSwapSlot::Tune {
                let tv = TuneVector::from_json_bytes(&p.data)?;
                self.sabotage_active = tv.zero_point_steps > 0.2;
            }
            self.inner.hot_swap(p)
        }
        fn bench_model(
            &mut self,
            r: &BenchRequest,
        ) -> Result<gr_af_hil::BenchReceipt, TetherError> {
            self.inner.bench_model(r)
        }
        fn set_controller_slot(
            &mut self,
            s: ControllerSlot,
        ) -> Result<ControllerSlot, TetherError> {
            self.inner.set_controller_slot(s)
        }
        fn run_af_trial(&mut self, r: &TrialRequest) -> Result<TrialOutcome, TetherError> {
            let mut out = self.inner.run_af_trial(r)?;
            if out.slot == ControllerSlot::Candidate && self.sabotage_active {
                // Deliberately claim converged at terrible sharpness (classic false lock!).
                out.converged = true;
                out.lock_mtf50_cpp = out.reference_peak_mtf50_cpp * 0.25;
                out.lock_latency_ms = 20.0; // Temptingly fast, MUST still be rejected!
            }
            Ok(out)
        }
        fn revert_to_stock(&mut self) -> Result<gr_af_hil::DeviceHealth, TetherError> {
            self.sabotage_active = false;
            self.inner.revert_to_stock()
        }
    }
    let mut g_trap = GuardedTransport::connect(
        FalseLockTrap {
            inner: SimTransport::new(p_cold.clone(), BodyTolerance::nominal_for(&p_cold), 17),
            sabotage_active: false,
        },
        p_cold.safety,
    )
    .unwrap();
    let trap_rep = run_hillclimb(
        &mut g_trap,
        &HillClimbConfig {
            max_trials: 24,
            seed: 17,
            ..HillClimbConfig::default()
        },
        None,
    )
    .unwrap();
    assert_eq!(trap_rep.best_candidate_metrics.false_lock_rate, 0.0);
    assert!(
        trap_rep.best_tune.zero_point_steps <= 0.2,
        "sabotaged candidate must never be promoted"
    );
    assert!(
        trap_rep.history.iter().any(|st| {
            !st.accepted
                && st
                    .rollback_reason
                    .as_deref()
                    .is_some_and(|msg| msg.contains("false-lock rate"))
        }),
        "false-lock rollback gate must fire explicitly"
    );
    assert!(trap_rep.reverted_to_stock);
}

#[test]
fn t08_af_hil_crate_is_pure_camera_general_zero_fw_or_gpl() {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let cargo_toml = fs::read_to_string(crate_dir.join("Cargo.toml")).unwrap();
    for forbidden_dep in ["unicorn", "gr-fw", "gr-af-hooks", "qemu", "libc"] {
        assert!(
            !cargo_toml.to_ascii_lowercase().contains(forbidden_dep),
            "af/hil/Cargo.toml must not depend on `{forbidden_dep}`"
        );
    }

    let mut rs_files = Vec::new();
    collect_rs(&crate_dir.join("src"), &mut rs_files);
    assert!(!rs_files.is_empty());
    let banned = [
        "0x000a",
        "0x0004",
        "0x37f0",
        "0x05ca",
        "0x0383",
        "a7rtos",
        "gr4_full",
        "gr4_fw",
        "fwdc2",
        "part 18",
        "/dev/mtd",
        "/dev/mmcblk0",
        "ttygs0",
        "unicorn",
        concat!("tcp", "stream"),
        concat!("tcp", "listener"),
        concat!("allow(dead", "_code)"),
        concat!("too_many", "_arguments"),
        concat!("gr4", "n"),
    ];
    for file in rs_files {
        let low = fs::read_to_string(&file).unwrap().to_ascii_lowercase();
        for pat in banned {
            assert!(
                !low.contains(pat),
                "af/hil purity violation in `{}`: contains `{pat}`",
                file.display()
            );
        }
    }
}

fn collect_rs(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            collect_rs(&path, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}
