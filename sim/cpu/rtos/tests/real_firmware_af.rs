//! Real stock firmware execution & stock-vs-patched C++17 NEON code-cave A/B
//! tests across Ricoh GR III `v2.21` (`gr3_full.bin`), GR IIIx `v1.71`
//! (`gr3x_full.bin`), and GR IV `v1.21` (`gr4_full.bin`).
//!
//! Gracefully skips with exit 0 when `GR_FW_DIR` is unset so hermetic builds
//! never depend on proprietary firmware images.

use std::fs;
use std::path::PathBuf;

use gr_fw_hooks::{
    build_gr3_zaf_conf_neon_cave, CaveIsa, CaveToolchain, ZafConfConfig,
    GR3_SW_FOCUS_LIMITER_HOOK_VA, GR3_ZAF_CONF_HOOK_SHA256, GR3_ZAF_CONF_HOOK_VA,
};
use gr_sim_cpu_rtos::af_functions::{
    exec_gr3_caf_refine_peak_index, exec_gr3_caf_update_focus_limit, exec_gr3_runtime_model_probe,
    exec_gr3_zaf_scale_contrast_threshold, exec_gr3_zaf_shifted_lr_contrast,
    exec_gr4_zaf_contrast_gate, exec_gr4_zaf_phase_to_defocus_um, exec_zaf_calc_sad_and_ssd,
    exec_zaf_select_better_candidate, reference_first_diff, reference_sad_and_ssd,
    CafFocusLimitInput, ZafCandidateInput, GR3_ZAF_CALC_SAD_AND_SSD_VA,
};
use gr_sim_cpu_rtos::sim_bridge::{
    synth_periodic_blinds_waveforms, synth_shot_noise_waveforms, synth_step_edge_waveforms,
};
use gr_sim_cpu_rtos::{
    firmware_dir_from_env, run_differential_suites, sha256_hex, A7RtosImage, DiffSuiteFilter,
    DifferentialReport, FirmwareError, FirmwareModel, PatchError, PatchOverlay, ProjectId,
    RtosAfStep, RtosHarness, ZafContrastAfStep, ZafStepInput, GR_FW_DIR_ENV,
};

fn maybe_fw_dir() -> Option<PathBuf> {
    match firmware_dir_from_env() {
        Some(dir) => Some(dir),
        None => {
            eprintln!("skipping real-firmware test ({GR_FW_DIR_ENV} is unset)");
            None
        }
    }
}

#[test]
fn stock_zaf_neon_sad_ssd_and_contrast_exact_across_gr3_gr3x_and_gr4() {
    let Some(dir) = maybe_fw_dir() else { return };

    let gr3 = A7RtosImage::load_from_dir(FirmwareModel::Gr3V221, &dir).unwrap();
    let gr3x = A7RtosImage::load_from_dir(FirmwareModel::Gr3xV171, &dir).unwrap();
    let gr4 = A7RtosImage::load_from_dir(FirmwareModel::Gr4V121, &dir).unwrap();

    // Verify GR III v2.21 vs GR IIIx v1.71 parity: 26 non-AF bytes differ out
    // of 17,557,824 B; 100% of AF `.text` [0x533e0000, 0x53440000) is identical.
    let parity = A7RtosImage::verify_gr3_gr3x_parity(&gr3, &gr3x).unwrap();
    assert_eq!(parity.total_differing_bytes, 26);

    // Fail-closed SHA-256 verification rejects a single flipped bit in A7RTOS.
    let mut tampered = gr3.bytes().to_vec();
    tampered[0x3e_ac00] ^= 0x01;
    assert!(matches!(
        A7RtosImage::from_rtos_bytes(FirmwareModel::Gr3V221, &tampered),
        Err(FirmwareError::Sha256Mismatch { .. })
    ));

    let mut h3 = RtosHarness::new(gr3).unwrap();
    let mut h3x = RtosHarness::new(gr3x).unwrap();
    let mut h4 = RtosHarness::new(gr4).unwrap();

    // Sweep vector-aligned and unaligned lengths exercising 8-wide NEON + scalar tails.
    for len in [1usize, 7, 8, 9, 15, 16, 23, 64, 69, 128] {
        let left: Vec<u16> = (0..len)
            .map(|i| ((317 + i * 73 + (i * i) % 97) & 0x3fff) as u16)
            .collect();
        let right: Vec<u16> = (0..len)
            .map(|i| ((289 + i * 71 + (i * 19) % 113) & 0x3fff) as u16)
            .collect();
        let (exp_sad, exp_ssd) = reference_sad_and_ssd(&left, &right);

        let o3 = exec_zaf_calc_sad_and_ssd(&mut h3, &left, &right).unwrap();
        let o3_repeat = exec_zaf_calc_sad_and_ssd(&mut h3, &left, &right).unwrap();
        let o3x = exec_zaf_calc_sad_and_ssd(&mut h3x, &left, &right).unwrap();
        let o4 = exec_zaf_calc_sad_and_ssd(&mut h4, &left, &right).unwrap();

        assert_eq!((o3.sad, o3.ssd), (exp_sad, exp_ssd), "GR3 len={len}");
        assert_eq!(o3, o3_repeat, "GR3 determinism len={len}");
        assert_eq!(o3, o3x, "GR3 vs GR3x byte/insn parity len={len}");
        assert_eq!((o4.sad, o4.ssd), (exp_sad, exp_ssd), "GR4 len={len}");
    }

    // GR IV added an explicit `count == 0` guard yielding (0, 0).
    let zero4 = exec_zaf_calc_sad_and_ssd(&mut h4, &[], &[]).unwrap();
    assert_eq!((zero4.sad, zero4.ssd), (0, 0));

    // GR III/IIIx `ZafContrast::CalcShiftedLrContrast` (0x5341bba4 -> NEON 0x533eaa54)
    // across negative, zero, and positive phase shifts.
    let (wl, wr) = synth_step_edge_waveforms(69, 300, 1900, 4);
    for shift in [-5i16, 0, 4] {
        let out = exec_gr3_zaf_shifted_lr_contrast(&mut h3, &wl, &wr, shift, false).unwrap();
        let out_3x = exec_gr3_zaf_shifted_lr_contrast(&mut h3x, &wl, &wr, shift, false).unwrap();
        assert_eq!(out, out_3x);

        let n = wl.len();
        let s = shift.unsigned_abs() as usize;
        let (exp_l, exp_r) = if shift >= 0 {
            (
                reference_first_diff(&wl[..n - s]),
                reference_first_diff(&wr[s..n]),
            )
        } else {
            (
                reference_first_diff(&wl[s..n]),
                reference_first_diff(&wr[..n - s]),
            )
        };
        assert_eq!(out.left_contrast, exp_l, "shift={shift}");
        assert_eq!(out.right_contrast, exp_r, "shift={shift}");
        assert_eq!(out.mean_contrast, (exp_l + exp_r) >> 1, "shift={shift}");
    }

    // GR IV `ZafContrast::EvaluateContrastGate` (0x53634228): confirms exact
    // stock `.rodata` threshold of 480 at count=69 (lowered 20% from GR3's 600).
    let (mod_l, mod_r) = synth_step_edge_waveforms(69, 500, 1020, 1); // contrast = 520 (passes 480, < 600)
    let g4_pass = exec_gr4_zaf_contrast_gate(&mut h4, 0, &mod_l, &mod_r, false).unwrap();
    assert_eq!(g4_pass.threshold, 480);
    assert_eq!(g4_pass.left_contrast, 520);
    assert_eq!(g4_pass.right_contrast, 520);
    assert!(g4_pass.gate_passed && g4_pass.left_flag && g4_pass.right_flag && g4_pass.latched_gate);

    let (low_l, low_r) = synth_step_edge_waveforms(69, 500, 980, 0); // contrast = 480 (strict `>` fails)
    let g4_boundary = exec_gr4_zaf_contrast_gate(&mut h4, 0, &low_l, &low_r, false).unwrap();
    assert_eq!(g4_boundary.threshold, 480);
    assert_eq!(g4_boundary.left_contrast, 480);
    assert!(!g4_boundary.gate_passed);

    // Asymmetric channel failure: L passes (520 > 480), R fails (480 <= 480).
    let g4_asym = exec_gr4_zaf_contrast_gate(&mut h4, 0, &mod_l, &low_r, false).unwrap();
    assert!(g4_asym.left_flag && !g4_asym.right_flag && !g4_asym.gate_passed);
}

#[test]
fn stock_zaf_candidate_threshold_defocus_caf_and_limiter_functions() {
    let Some(dir) = maybe_fw_dir() else { return };
    let mut h3 =
        RtosHarness::new(A7RtosImage::load_from_dir(FirmwareModel::Gr3V221, &dir).unwrap())
            .unwrap();
    let mut h4 =
        RtosHarness::new(A7RtosImage::load_from_dir(FirmwareModel::Gr4V121, &dir).unwrap())
            .unwrap();

    // 1. ZafCorrelation::SelectBetterCandidate on both GR3 (0x5341d7b8) and GR4 (0x53634c3c).
    for (name, h) in [("GR3", &mut h3), ("GR4", &mut h4)] {
        // First candidate always bootstraps best.
        let init = exec_zaf_select_better_candidate(
            h,
            ZafCandidateInput {
                has_existing_best: false,
                best_sad: 0,
                best_contrast: 0,
                best_tag: 0,
                cand_sad: 800,
                cand_contrast: 1600,
                cand_tag: 0x11,
            },
        )
        .unwrap();
        assert!(
            init.replaced && init.has_best && init.selected_tag == 0x11,
            "{name}"
        );

        // Higher raw SAD (900 > 800) but better normalized SAD/contrast (900/2400 = 0.375 < 0.5) wins.
        let better = exec_zaf_select_better_candidate(
            h,
            ZafCandidateInput {
                has_existing_best: true,
                best_sad: 800,
                best_contrast: 1600,
                best_tag: 0x11,
                cand_sad: 900,
                cand_contrast: 2400,
                cand_tag: 0x22,
            },
        )
        .unwrap();
        assert!(better.replaced && better.selected_tag == 0x22, "{name}");

        // Exact tie (1200/2400 == 800/1600) keeps incumbent with zero memory writes.
        let tie = exec_zaf_select_better_candidate(
            h,
            ZafCandidateInput {
                has_existing_best: true,
                best_sad: 800,
                best_contrast: 1600,
                best_tag: 0x11,
                cand_sad: 1200,
                cand_contrast: 2400,
                cand_tag: 0x33,
            },
        )
        .unwrap();
        assert!(
            !tie.replaced && tie.write_count == 0 && tie.selected_tag == 0x11,
            "{name}"
        );
    }

    // 2. GR3 ZafCorrelation::ScaleContrastThreshold (0x5341ccc4): base=960 -> 0.6x/1x/1x/2x/3x.
    let expected_scaled = [(0u8, 576u16), (1, 960), (2, 960), (3, 1920), (4, 2880)];
    for (mode, exp) in expected_scaled {
        let (got, insns) = exec_gr3_zaf_scale_contrast_threshold(&mut h3, mode, 0).unwrap();
        assert_eq!(got, exp, "mode={mode}");
        assert!(insns > 0 && insns <= 32);
    }

    // 3. GR4 VFPv4 ZafDefocus::PhaseToDefocusUm (0x53636690): verifies exact
    //    cubic polynomial `round_half_away(c0*x + c1*x^2 + c2*x^3)` against
    //    `.rodata` 0x53ee2258 (including the non-zero quadratic `c1*x^2`
    //    front/back optical asymmetry), strict monotonicity, and +-65535 clamp.
    let c0 = f32::from_bits(h4.read_u32(0x53ee_2258).unwrap());
    let c1 = f32::from_bits(h4.read_u32(0x53ee_225c).unwrap());
    let c2 = f32::from_bits(h4.read_u32(0x53ee_2260).unwrap());
    let cubic_oracle = |phase: i32, pitch: f32| -> i32 {
        let x = (phase as f32) * pitch;
        let y = f64::from(c0 * x + c1 * (x * x) + c2 * (x * x * x));
        let r = if y >= 0.0 {
            (y + 0.5) as i32
        } else {
            (y - 0.5) as i32
        };
        r.clamp(-65_535, 65_535)
    };
    let (d0, _) = exec_gr4_zaf_phase_to_defocus_um(&mut h4, 0, 2.0, 0, 0).unwrap();
    assert_eq!(d0, 0);
    let mut prev_pos = 0i32;
    let mut prev_neg = 0i32;
    for phase in [25, 100, 400, 1200] {
        let (pos, _) = exec_gr4_zaf_phase_to_defocus_um(&mut h4, phase, 2.0, 0, 0).unwrap();
        let (neg, _) = exec_gr4_zaf_phase_to_defocus_um(&mut h4, -phase, 2.0, 0, 0).unwrap();
        assert_eq!(pos, cubic_oracle(phase, 2.0), "exact VFPv4 oracle +{phase}");
        assert_eq!(
            neg,
            cubic_oracle(-phase, 2.0),
            "exact VFPv4 oracle -{phase}"
        );
        assert!(
            pos > prev_pos,
            "monotonic +phase={phase}: {pos} <= {prev_pos}"
        );
        assert!(
            neg < prev_neg,
            "monotonic -phase={phase}: {neg} >= {prev_neg}"
        );
        prev_pos = pos;
        prev_neg = neg;
    }
    let (sat_pos, _) = exec_gr4_zaf_phase_to_defocus_um(&mut h4, 50_000, 4.0, 0, 0).unwrap();
    let (sat_neg, _) = exec_gr4_zaf_phase_to_defocus_um(&mut h4, -50_000, 4.0, 0, 0).unwrap();
    assert_eq!((sat_pos, sat_neg), (65_535, -65_535));

    // 4. GR3 VFPv4 CafDetection::RefinePeakIndex (0x5340e4ac).
    let curve = [12.0_f32, 55.25, 51.0, 51.0, 18.5];
    assert_eq!(
        exec_gr3_caf_refine_peak_index(&mut h3, &curve, 0)
            .unwrap()
            .0,
        0
    );
    assert_eq!(
        exec_gr3_caf_refine_peak_index(&mut h3, &curve, 2)
            .unwrap()
            .0,
        1
    );
    assert_eq!(
        exec_gr3_caf_refine_peak_index(&mut h3, &curve, 3)
            .unwrap()
            .0,
        3
    );
    assert_eq!(
        exec_gr3_caf_refine_peak_index(&mut h3, &curve, 1)
            .unwrap()
            .0,
        1
    );

    // 5. GR3 CafProcess::UpdateFocusLimitState (0x533f4a50) + stock SwFocusLimiter modes 0..=3.
    let base = CafFocusLimitInput {
        stock_prop_mode: 0,
        af_area_state: 1,
        range_substate: 2,
        far_side_flag: false,
        prev_scan_state: 1,
    };
    let m0 = exec_gr3_caf_update_focus_limit(&mut h3, base, false).unwrap();
    assert!(!m0.macro_limit_active && !m0.range_limit_notified);
    let m1 = exec_gr3_caf_update_focus_limit(
        &mut h3,
        CafFocusLimitInput {
            stock_prop_mode: 1,
            ..base
        },
        false,
    )
    .unwrap();
    assert!(m1.macro_limit_active && !m1.range_limit_notified);
    for mode in [2u8, 3u8] {
        let mr = exec_gr3_caf_update_focus_limit(
            &mut h3,
            CafFocusLimitInput {
                stock_prop_mode: mode,
                ..base
            },
            false,
        )
        .unwrap();
        assert!(
            !mr.macro_limit_active && mr.range_limit_notified,
            "mode={mode}"
        );
    }
}

#[test]
fn runtime_kb588_vs_kb609_model_id_branching_verified_on_gr3_and_gr3x() {
    let Some(dir) = maybe_fw_dir() else { return };
    let mut h3 =
        RtosHarness::new(A7RtosImage::load_from_dir(FirmwareModel::Gr3V221, &dir).unwrap())
            .unwrap();
    let mut h3x =
        RtosHarness::new(A7RtosImage::load_from_dir(FirmwareModel::Gr3xV171, &dir).unwrap())
            .unwrap();

    // Toggling stubbed ProjectId (588 vs 609) executes the full unstubbed
    // SystemConfig -> CommonPropertyManager -> CafProjectDependData -> FocusControl
    // chain and yields identical results across both unified images.
    let kb588_on_gr3 = exec_gr3_runtime_model_probe(&mut h3, ProjectId::Kb588Gr3).unwrap();
    let kb588_on_gr3x = exec_gr3_runtime_model_probe(&mut h3x, ProjectId::Kb588Gr3).unwrap();
    assert_eq!(kb588_on_gr3, kb588_on_gr3x);
    assert_eq!(kb588_on_gr3.project_type_enum, 1);
    assert!((kb588_on_gr3.focal_length_mm - 18.3).abs() < 1e-5);
    assert!(!kb588_on_gr3.is_gr3x_focal);
    assert_eq!(
        kb588_on_gr3
            .caf_params_by_mode
            .map(|p| (p.detect_param, p.scan_param)),
        [(100, 120), (75, 85), (100, 120)]
    );
    assert_eq!(kb588_on_gr3.focus_stepper_hp.coarse_speed_pps, 1500);
    assert_eq!(kb588_on_gr3.focus_stepper_hp.fine_speed_pps, 500);
    assert_eq!(kb588_on_gr3.focus_stepper_hp.backoff_pulses, 87);
    assert_eq!(kb588_on_gr3.focus_stepper_hp.drive_table_va, 0x53f0_7ba4);

    let kb609_on_gr3 = exec_gr3_runtime_model_probe(&mut h3, ProjectId::Kb609Gr3x).unwrap();
    let kb609_on_gr3x = exec_gr3_runtime_model_probe(&mut h3x, ProjectId::Kb609Gr3x).unwrap();
    assert_eq!(kb609_on_gr3, kb609_on_gr3x);
    assert_eq!(kb609_on_gr3.project_type_enum, 0);
    assert!((kb609_on_gr3.focal_length_mm - 26.1).abs() < 1e-5);
    assert!(kb609_on_gr3.is_gr3x_focal);
    assert_eq!(
        kb609_on_gr3
            .caf_params_by_mode
            .map(|p| (p.detect_param, p.scan_param)),
        [(200, 240), (90, 110), (400, 500)]
    );
    assert_eq!(kb609_on_gr3.focus_stepper_hp.coarse_speed_pps, 2000);
    assert_eq!(kb609_on_gr3.focus_stepper_hp.fine_speed_pps, 1000);
    assert_eq!(kb609_on_gr3.focus_stepper_hp.backoff_pulses, 66);
    assert_eq!(kb609_on_gr3.focus_stepper_hp.drive_table_va, 0x53f0_7400);
}

#[test]
fn differential_cpp17_neon_caves_and_rtos_af_step_loop_preserve_disk_firmware() {
    let Some(dir) = maybe_fw_dir() else { return };

    // Snapshot on-disk firmware digests before running any overlay tests.
    let disk_before: Vec<(FirmwareModel, String)> = [
        FirmwareModel::Gr3V221,
        FirmwareModel::Gr3xV171,
        FirmwareModel::Gr4V121,
    ]
    .into_iter()
    .map(|m| {
        let p = dir.join(m.spec().unpacked_filename);
        (m, sha256_hex(&fs::read(p).unwrap()))
    })
    .collect();

    // Real-firmware overlay safety-fence checks: reject patching active AF code as cave,
    // reject A7RTOS vector table, reject `.rodata`, and reject mismatched stock BL hash.
    let gr3 = A7RtosImage::load_from_dir(FirmwareModel::Gr3V221, &dir).unwrap();
    let mut bad_cave = PatchOverlay::new();
    bad_cave.add_cave_bytes("active_code", GR3_ZAF_CALC_SAD_AND_SSD_VA, vec![0; 16]);
    assert!(matches!(
        bad_cave.apply(&gr3),
        Err(PatchError::OutsideCaveWindow { .. })
    ));
    let mut bad_vec = PatchOverlay::new();
    bad_vec.add_bl_hook(
        "vectors",
        0x5300_0000,
        CaveIsa::Arm,
        0x5300_2200,
        GR3_ZAF_CONF_HOOK_SHA256,
    );
    assert!(matches!(
        bad_vec.apply(&gr3),
        Err(PatchError::ForbiddenZone { .. } | PatchError::OutsideAllowedRegion { .. })
    ));
    let mut bad_digest = PatchOverlay::new();
    bad_digest.add_bl_hook(
        "wrong_hook_sha",
        GR3_SW_FOCUS_LIMITER_HOOK_VA,
        CaveIsa::Arm,
        0x5300_2200,
        GR3_ZAF_CONF_HOOK_SHA256,
    );
    assert!(matches!(
        bad_digest.apply(&gr3),
        Err(PatchError::StockDigestMismatch { .. })
    ));

    // Full stock-vs-patched differential report across GR3 + GR4 C++17 caves + JSON round-trip.
    let report = run_differential_suites(&dir, DiffSuiteFilter::All).unwrap();
    assert!(report.all_passed);
    assert!(!report.disk_firmware_modified);
    assert_eq!(report.suites.len(), 3);
    let json = serde_json::to_string_pretty(&report).unwrap();
    let decoded: DifferentialReport = serde_json::from_str(&json).unwrap();
    assert!(decoded.all_passed);
    for suite in &decoded.suites {
        assert!(suite.all_passed, "suite `{}` failed", suite.suite_id);
        assert_ne!(suite.base_rtos_sha256, suite.patched_rtos_sha256);
        assert!(suite.observed_max_extra_instructions <= suite.max_extra_instructions_budget);
        assert!(
            suite.observed_max_extra_us < 10.0,
            "10 us ZAF budget ceiling"
        );
    }

    // Closed-loop 12-frame `RtosAfStep` scan on GR III v2.21 proving zero false
    // locks on shot-noise/alias frames and 100% lock retention on true edges.
    let tc = CaveToolchain::discover().unwrap();
    let zaf_cave = build_gr3_zaf_conf_neon_cave(&tc).unwrap();
    let mut ov = PatchOverlay::new();
    ov.add_compiled_cave(&zaf_cave).add_bl_hook(
        "gr3_zaf_conf",
        GR3_ZAF_CONF_HOOK_VA,
        CaveIsa::Arm,
        zaf_cave.entry_va,
        GR3_ZAF_CONF_HOOK_SHA256,
    );
    let patched_gr3 = ov.apply(&gr3).unwrap().image;
    let mut stock_step = ZafContrastAfStep::new_stock(gr3).unwrap();
    let mut patch_step = ZafContrastAfStep::new_patched(patched_gr3).unwrap();

    let mut stock_false_locks = 0usize;
    let mut patch_false_locks = 0usize;
    let mut stock_true_locks = 0usize;
    let mut patch_true_locks = 0usize;

    for frame in 0..12u64 {
        let (is_true_target, (l, r), cfg) = match frame % 3 {
            0 => (
                false,
                synth_shot_noise_waveforms(69, 900, 34, 0x9e37_79b9 + frame * 97),
                ZafConfConfig {
                    noise_floor_per_px: 28,
                    second_best_ratio_q7: 112,
                    ..ZafConfConfig::default_active(28)
                },
            ),
            1 => (
                false,
                synth_periodic_blinds_waveforms(69, 820, 240, 3 + (frame as usize % 2)),
                ZafConfConfig {
                    second_best_ratio_q7: 118,
                    ..ZafConfConfig::default_active(14)
                },
            ),
            _ => (
                true,
                synth_step_edge_waveforms(
                    69,
                    380,
                    1750 + (frame as u16) * 40,
                    (frame as isize % 5) - 2,
                ),
                ZafConfConfig::default_active(14),
            ),
        };
        let input = ZafStepInput {
            left_waveform: l,
            right_waveform: r,
            shift_px: 0,
            mode_index: 0,
            fixed_config: cfg,
        };
        let s = stock_step.step(&input).unwrap();
        let p = patch_step.step(&input).unwrap();
        if is_true_target {
            stock_true_locks += usize::from(s.output.gate_passed);
            patch_true_locks += usize::from(p.output.gate_passed);
        } else {
            stock_false_locks += usize::from(s.output.gate_passed);
            patch_false_locks += usize::from(p.output.gate_passed);
        }
    }
    assert_eq!(stock_true_locks, 4);
    assert_eq!(
        patch_true_locks, 4,
        "patched retained 100% of true-edge locks"
    );
    assert_eq!(
        stock_false_locks, 8,
        "stock falsely passed all 8 noise/alias frames"
    );
    assert_eq!(
        patch_false_locks, 0,
        "patched eliminated all 8/8 false locks"
    );

    // Also prove end-to-end ARM <-> Thumb-2 interworking on real `gr3_full.bin`:
    // compile `cpp/sw_focus_limiter.cpp` as `CaveIsa::Thumb2` against
    // `ld/gr3_v221_syms.ld` (ARM `BLX (A2)` @ `0x533f4a6c` -> Thumb-2 cave @
    // `0x53002201` -> Thumb-2 `BLX (T2)` into stock ARM `0x533f136c` -> `BX LR`).
    {
        use gr_fw_hooks::{
            gr3_v221_syms_path, hooks_root_dir, CaveBuildSpec, CaveIsa, CaveToolchain,
            CompiledCave, FocusLimitMode, SwFocusLimiterConfig, GR3_SW_FOCUS_LIMITER_CAVE_MAX,
            GR3_SW_FOCUS_LIMITER_CAVE_VA, GR3_SW_FOCUS_LIMITER_HOOK_SHA256,
            GR3_SW_FOCUS_LIMITER_HOOK_VA,
        };
        use gr_sim_cpu_rtos::af_functions::{
            read_sw_focus_limiter_telemetry, set_sw_focus_limiter_config,
        };
        use gr_sim_cpu_rtos::patch::PatchOverlay;
        use std::collections::BTreeMap;

        let tc = CaveToolchain::discover().unwrap();
        let thumb_cave = CompiledCave::build(
            &tc,
            &CaveBuildSpec {
                sources: vec![hooks_root_dir().join("cpp/sw_focus_limiter.cpp")],
                include_dirs: vec![hooks_root_dir().join("cpp")],
                symbol_scripts: vec![gr3_v221_syms_path()],
                entry_symbol: "gr_cave_sw_focus_limiter".into(),
                cave_va: GR3_SW_FOCUS_LIMITER_CAVE_VA,
                max_size: GR3_SW_FOCUS_LIMITER_CAVE_MAX,
                isa: CaveIsa::Thumb2,
                defines: Vec::new(),
                extra_symbols: BTreeMap::new(),
            },
        )
        .unwrap();
        let gr3_stock = A7RtosImage::load_from_dir(FirmwareModel::Gr3V221, &dir).unwrap();
        let mut ov = PatchOverlay::new();
        ov.add_compiled_cave(&thumb_cave).add_bl_hook(
            "hook_thumb2_sw_focus_limiter",
            GR3_SW_FOCUS_LIMITER_HOOK_VA,
            CaveIsa::Arm,
            thumb_cave.entry_va,
            GR3_SW_FOCUS_LIMITER_HOOK_SHA256,
        );
        let mut ht = RtosHarness::new(ov.apply(&gr3_stock).unwrap().image).unwrap();
        set_sw_focus_limiter_config(
            &mut ht,
            SwFocusLimiterConfig {
                enabled: true,
                override_mode: FocusLimitMode::MacroWindow,
                backlash_pulses: 10,
                last_move_dir: -1,
                min_pulse: 120,
                max_pulse: 420,
                hw_min_pulse: 0,
                hw_max_pulse: 1022,
                candidate_pulse: 80,
            },
        )
        .unwrap();
        let base_caf = CafFocusLimitInput {
            stock_prop_mode: 0,
            af_area_state: 1,
            range_substate: 2,
            far_side_flag: false,
            prev_scan_state: 1,
        };
        let lim_out = exec_gr3_caf_update_focus_limit(&mut ht, base_caf, true).unwrap();
        let ltel = read_sw_focus_limiter_telemetry(&ht).unwrap();
        assert!(lim_out.macro_limit_active);
        assert_eq!(ltel.stock_mode, 0);
        assert_eq!(ltel.effective_mode, 1);
        assert_eq!(ltel.clamped_pulse, 120);
        assert_eq!(ltel.compensated_pulse, 130);
        assert!(ltel.backlash_applied);

        // Verify scoped stubs are cleaned up even when a wrapped call fails:
        // calling with `allow_limiter_telemetry_write = false` triggers
        // `UnexpectedMemoryWrite` inside the cave, leaving zero lingering stub.
        assert!(matches!(
            exec_gr3_caf_update_focus_limit(
                &mut ht,
                CafFocusLimitInput {
                    stock_prop_mode: 1,
                    af_area_state: 0,
                    range_substate: 0,
                    far_side_flag: false,
                    prev_scan_state: 0,
                },
                false,
            ),
            Err(gr_sim_cpu_rtos::error::EmuError::UnexpectedMemoryWrite { .. })
        ));
        // Direct 1-instruction probe at `0x5354c254` trips the watchdog instead of
        // returning via a leaked `ReturnConst(1)` stub.
        assert!(matches!(
            ht.call(
                &gr_sim_cpu_rtos::harness::CallSpec::new(0x5354_c254, [0; 4])
                    .with_max_instructions(1)
            ),
            Err(gr_sim_cpu_rtos::error::EmuError::InstructionBudgetExceeded { .. })
        ));
        set_sw_focus_limiter_config(&mut ht, SwFocusLimiterConfig::disabled()).unwrap();
        let after_err = exec_gr3_caf_update_focus_limit(&mut ht, base_caf, false).unwrap();
        assert!(!after_err.macro_limit_active);

        // Also run real GR3 `gr_cave_zaf_conf_neon` -> stock `0x533eaa54` with `lag = 2`
        // and `pairs = 24` (multiple of 8 so stock masked NEON tail fits exactly) placed
        // flush against unmapped `0x5f14_0000`.
        let zaf3_cave = gr_fw_hooks::build_gr3_zaf_conf_neon_cave(&tc).unwrap();
        let mut zov = PatchOverlay::new();
        zov.add_compiled_cave(&zaf3_cave);
        let mut hz = RtosHarness::new(zov.apply(&gr3_stock).unwrap().image).unwrap();
        let pairs = 24u32;
        let lag = 2u32;
        let samples: Vec<u16> = (0..(pairs + lag))
            .map(|idx| if idx < 13 { 220 } else { 920 })
            .collect();
        let expected_raw: u32 = (0..pairs as usize)
            .map(|i| u32::from(samples[i].abs_diff(samples[i + lag as usize])))
            .sum();
        let buf_va = 0x5f14_0000_u32 - ((samples.len() as u32) * 2);
        for (i, &s) in samples.iter().enumerate() {
            hz.write_u16(buf_va + (i as u32) * 2, s).unwrap();
        }
        gr_sim_cpu_rtos::af_functions::set_zaf_conf_config(
            &mut hz,
            ZafConfConfig::default_active(14),
        )
        .unwrap();
        let zout = hz
            .call(
                &gr_sim_cpu_rtos::harness::CallSpec::new(
                    zaf3_cave.entry_va,
                    [0, buf_va, pairs, lag],
                )
                .with_allowed_writes(vec![gr_sim_cpu_rtos::af_functions::zaf_conf_tel_range()]),
            )
            .unwrap();
        let ztel = gr_sim_cpu_rtos::af_functions::read_zaf_conf_telemetry(&hz).unwrap();
        assert_eq!(zout.r0, expected_raw);
        assert_eq!(ztel.raw_contrast, expected_raw);
        assert_eq!(ztel.max_adj_diff, 700);
        assert!(ztel.gate_passed);
    }

    // Verify zero modification to on-disk firmware files.
    for (m, before_sha) in disk_before {
        let p = dir.join(m.spec().unpacked_filename);
        assert_eq!(
            sha256_hex(&fs::read(p).unwrap()),
            before_sha,
            "{m:?} disk intact"
        );
    }
}

#[test]
fn real_firmware_coupled_2d_rgbd_fixture_and_subpixel_phase_scaling() {
    let Some(dir) = maybe_fw_dir() else {
        eprintln!("SKIP: GR_FW_DIR unset");
        return;
    };

    // 1. Verify 12-bit [0, 4095] (+256 ADU pedestal) split-pupil waveform scaling on a
    //    clean daylight vertical step edge shifted by an exact fractional phase (+3.25 px):
    //    literal stock GR III v2.21, GR IIIx v1.71, and GR IV v1.21 `ZafContrast` accepts
    //    and `ZafCorrelationBase::CalcSadAndSsd` + parabolic refinement recovers 3.25 px
    //    within 0.15 px, with zero dynamic-range mismatch.
    let true_shift_px = 3.25_f64;
    let edge_x = 42.0_f64;
    let sigma_px = 1.15_f64;
    let sample_edge = |x: f64| -> u16 {
        let t = 0.5 * (1.0 + libm_erf_approx((x - edge_x) / (sigma_px * std::f64::consts::SQRT_2)));
        let sig = (0.04 + 0.62 * t).clamp(0.0, 1.0);
        (256.0 + sig * 3839.0).round().clamp(0.0, 4095.0) as u16
    };
    let n = 86usize;
    let max_lag = 8i32;
    let wlen = n - 2 * (max_lag as usize);
    let left: Vec<u16> = (0..n).map(|i| sample_edge(i as f64)).collect();
    let right: Vec<u16> = (0..n)
        .map(|i| sample_edge(i as f64 - true_shift_px))
        .collect();

    for m in [
        FirmwareModel::Gr3V221,
        FirmwareModel::Gr3xV171,
        FirmwareModel::Gr4V121,
    ] {
        let img = A7RtosImage::load_from_dir(m, &dir).unwrap();
        let mut h = RtosHarness::new(img).unwrap();
        let base = max_lag as usize;
        let gate_ok = match m {
            FirmwareModel::Gr3V221 | FirmwareModel::Gr3xV171 => {
                let c = exec_gr3_zaf_shifted_lr_contrast(
                    &mut h,
                    &left[base..base + wlen],
                    &right[base..base + wlen],
                    0,
                    false,
                )
                .unwrap();
                let thr = (600 * (wlen as u32)) / 69;
                c.left_contrast > thr && c.right_contrast > thr
            }
            FirmwareModel::Gr4V121 => {
                exec_gr4_zaf_contrast_gate(
                    &mut h,
                    0,
                    &left[base..base + wlen],
                    &right[base..base + wlen],
                    false,
                )
                .unwrap()
                .gate_passed
            }
        };
        assert!(
            gate_ok,
            "{m:?}: stock ZafContrast must accept clean daylight edge"
        );

        let sweep = gr_sim_cpu_rtos::af_functions::exec_zaf_calc_sad_and_ssd_sweep(
            &mut h,
            &left,
            &right,
            wlen,
            max_lag as usize,
        )
        .unwrap();
        let summary = gr_sim_cpu_rtos::rgbd_bench::analyze_sad_curve(
            &sweep.sad_curve,
            max_lag as usize,
            wlen,
            4,
        );
        assert!(!summary.at_boundary);
        let est_px = summary.subpixel_disparity_px;
        assert!(
            (est_px - true_shift_px).abs() <= 0.15,
            "{m:?}: estimated shift {est_px:.3} vs true {true_shift_px:.3}"
        );
        assert!(
            summary.second_best_ratio_q7 < 32,
            "{m:?}: clean unimodal step edge must have low ambiguity ratio, got {}",
            summary.second_best_ratio_q7
        );
    }

    // 2. Run end-to-end coupled 2D forward-optics Unicorn benchmark on the runtime-
    //    generated 64x64 CI fixture across all 3 bodies twice and assert byte-identical
    //    determinism, 100% pass-through bit-identity, 0 ABI/motor violations, unstubbed
    //    KB588 vs KB609 runtime dispatch, and 0 disk firmware modifications.
    let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../data");
    let rep1 = gr_sim_cpu_rtos::run_unicorn_fixture_smoke(&dir, &data_dir).unwrap();
    let rep2 = gr_sim_cpu_rtos::run_unicorn_fixture_smoke(&dir, &data_dir).unwrap();
    assert_eq!(
        serde_json::to_vec(&rep1).unwrap(),
        serde_json::to_vec(&rep2).unwrap(),
        "coupled Unicorn 2D benchmark must be 100% deterministic"
    );
    assert_eq!(rep1.bodies.len(), 3);
    assert_eq!(rep1.total_abi_safety_violations, 0);
    assert_eq!(rep1.total_motor_safety_violations, 0);
    assert_eq!(rep1.all_passthrough_bit_identical, Some(true));
    assert!(rep1.disk_firmware_untouched);
    assert_eq!(rep1.weights_holdout_scenes_used, 0);

    let kb588 = &rep1.bodies[0];
    let kb609 = &rep1.bodies[1];
    let kb636 = &rep1.bodies[2];
    assert!(!kb588.gr3_runtime_dispatch.as_ref().unwrap().is_gr3x_focal);
    assert!(kb609.gr3_runtime_dispatch.as_ref().unwrap().is_gr3x_focal);
    assert!(kb636.gr3_runtime_dispatch.is_none());
    for b in &rep1.bodies {
        assert_eq!(b.passthrough_verified_trials, 6);
        assert_eq!(b.passthrough_bit_identical, Some(true));
        assert!(b.zaf_cave_max_extra_us < 5.0);
        assert_eq!(b.stock_unicorn.closed_loop.overall.trials, 6);
        assert_eq!(b.patched_unicorn.closed_loop.overall.trials, 6);
    }
}

fn libm_erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}
