#![forbid(unsafe_code)]

//! Clean-room Ricoh GR IV v1.21 Stage A (`af-camd` Core 3 Linux zero-flash RAM daemon)
//! and Stage B (Unicorn 2.1.5 ARM32 Cortex-A7 Thumb-2 A7RTOS code-cave hook + 3,584 B
//! shared-RAM IPC mailbox) end-to-end verification suite.
//!
//! Embeds zero proprietary firmware bytes and passes cleanly in hermetic CI.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;

use gr_af_hil::{
    duplex_pair, identify_body, run_focus_bracket, run_hillclimb, BenchRequest, BracketConfig,
    CameraHilProfile, ControllerSlot, GuardedTransport, HillClimbConfig, HotSwapPayload,
    HotSwapSlot, RpcClient, RpcServer, SafetyViolationKind, SysIdConfig, TetherError, TetherTier,
    TetherTransport, MAX_SYSID_SWEEPS,
};
use gr_fw_hil_ricoh_gr4::{
    assert_not_fenced_partition, assert_zero_flash_path, audit_sd_bundle,
    build_reference_split_pupil_gr4n, stage_sd_bundle, AfCamdService, Gr4TargetManifest,
    GR4_V121_A7RTOS_FULL_BIN_OFF, GR4_V121_A7RTOS_LOAD_VA, GR4_V121_ALC_MOVE_FOCUS_VA,
    GR4_V121_CAPTURE_CMD_PROC_VA, GR4_V121_CAVE_A_MAX_BYTES, GR4_V121_CAVE_A_VA,
    GR4_V121_CAVE_B_END, GR4_V121_CAVE_B_MAX_BYTES, GR4_V121_CAVE_B_VA, GR4_V121_DNG_PRIVDATA_VA,
    SAFETY_FENCED_PARTITIONS,
};

#[test]
fn s01_stage_a_zero_flash_guard_and_sd_bundle_audit() {
    let m = Gr4TargetManifest::v121();
    assert_eq!(m.camera_id, "ricoh_gr4");
    assert_eq!(m.usb_vid_hex, "0x25FB");
    assert_eq!(
        m.usb_pids_mtp_hex,
        vec!["0x2121", "0x2123", "0x2125", "0x2127", "0x2129"]
    );
    assert_eq!(m.usb_udc, "19c00000.dwc3");
    assert_eq!(m.cdc_acm_device, "/dev/ttyGS0");
    assert_eq!(m.arch_timer_hz, 40_000_000);
    assert_eq!(m.tier0_bridge.mtpd_advertised_ptp_ops.len(), 14);
    assert_eq!(m.tier0_bridge.webapid_http_route_count, 25);
    assert_eq!(m.tier0_bridge.webapid_cgi_route_count, 0);
    assert_eq!(m.tier0_bridge.camctld_unix_socket, "/tmp/server.sock");
    assert_eq!(m.tier0_bridge.dng_makernote_tag_hex, "0xC634");
    assert_eq!(m.stage_b_cave_va_hex, "0x53000D50");
    assert_eq!(m.stage_b_cave_max_bytes, 4_784);
    assert_eq!(m.stage_b_mailbox_va_hex, "0x50AC0200");
    assert_eq!(m.stage_b_mailbox_bytes, 3_584);
    assert_eq!(m.persistent_flash_writes, 0);

    // Every one of the 8 safety-fenced partitions MUST be hard-rejected!
    assert_eq!(SAFETY_FENCED_PARTITIONS.len(), 8);
    for part in SAFETY_FENCED_PARTITIONS {
        assert!(matches!(
            assert_not_fenced_partition(part),
            Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::FlashWriteForbidden,
                ..
            })
        ));
        assert!(matches!(
            assert_zero_flash_path(Path::new(&format!("/mnt/sd/{part}.bin"))),
            Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::FlashWriteForbidden,
                ..
            })
        ));
    }

    // Every non-volatile flash device & updater filename must fail closed!
    for bad in [
        "/dev/mtd0",
        "//dev/mtd0",
        "../dev/mtd0",
        "/dev/mtdblock3",
        "/dev/nand0",
        "/dev/./mtd0",
        "/dev/../dev/mtd0",
        "/tmp/../dev/./mtd3",
        "/dev/mmcblk0",
        "/dev/./mmcblk0p2",
        "/run/af-camd/../../dev/ubi0_0",
        "/dev/ubi0_0",
        "/sys/./class/mtd/mtd0",
        "/proc/./mtd",
        "/mnt/sd/gr4_fw.bin",
        "/mnt/sd/GR4_FW.BIN",
        "/mnt/sd/fwdc253b.bin",
        "/mnt/sd/fwdc999z.bin",
        "/run/af-camd/nandwrite",
        "/run/af-camd/flashcp",
        "/run/af-camd/fw_setenv",
    ] {
        assert!(
            matches!(
                assert_zero_flash_path(Path::new(bad)),
                Err(TetherError::SafetyViolation {
                    kind: SafetyViolationKind::FlashWriteForbidden,
                    ..
                })
            ),
            "must block flash path `{bad}`"
        );
    }

    // Symlink-based zero-flash escapes (direct dangling symlink to `/dev/mtd0`, symlinked dir
    // before `..` like `sub -> /dev/shm; sub/../mtd0`, nested symlink-before-`..`, and
    // symlink-through-flash `flash -> /dev/mtd0; flash/../null`) MUST all return FlashWriteForbidden!
    #[cfg(unix)]
    {
        let sym_dir = tempfile::tempdir().unwrap();
        let direct = sym_dir.path().join("mtd_link");
        std::os::unix::fs::symlink("/dev/mtd0", &direct).unwrap();
        let sub = sym_dir.path().join("sub");
        std::os::unix::fs::symlink("/dev/shm", &sub).unwrap();
        let a = sym_dir.path().join("a");
        std::os::unix::fs::symlink("/dev", &a).unwrap();
        let b = sym_dir.path().join("b");
        std::os::unix::fs::symlink("a/shm", &b).unwrap();
        for esc in [
            direct.clone(),
            sub.join("../mtd0"),
            sub.join(".././mtdblock0"),
            b.join("../mtd0"),
            direct.join("../null"),
        ] {
            assert!(
                matches!(
                    assert_zero_flash_path(&esc),
                    Err(TetherError::SafetyViolation {
                        kind: SafetyViolationKind::FlashWriteForbidden,
                        ..
                    })
                ),
                "must block symlink escape `{}`",
                esc.display()
            );
        }
    }

    // Valid RAM / CDC-ACM / SD paths pass cleanly.
    for ok in [
        "/dev/ttyGS0",
        "/dev/ttyACM0",
        "/run/af-camd/rpc.sock",
        "/run/af-camd/model.gr4n",
        "/mnt/sd/af-hil/af-camd",
    ] {
        assert_zero_flash_path(Path::new(ok)).unwrap();
    }

    // Deterministic Stage A SD RAM bundle staging + ELF32 EM_ARM guard + tamper rejection.
    let sd = tempfile::tempdir().unwrap();
    let safety_toml = CameraHilProfile::builtin("ricoh_gr4")
        .unwrap()
        .safety
        .to_toml_string();
    // Non-ARM / ASCII / x86_64 binaries MUST be rejected before staging onto the SD card!
    assert!(matches!(
        stage_sd_bundle(sd.path(), b"\x7fELF-not-arm", &safety_toml),
        Err(TetherError::InvalidArgument(_))
    ));
    let mut x86_elf = minimal_elf32_arm();
    x86_elf[4] = 2; // ELFCLASS64
    x86_elf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    assert!(matches!(
        stage_sd_bundle(sd.path(), &x86_elf, &safety_toml),
        Err(TetherError::InvalidArgument(_))
    ));

    let arm_elf = minimal_elf32_arm();
    let audit1 = stage_sd_bundle(sd.path(), &arm_elf, &safety_toml).unwrap();
    let audit2 = stage_sd_bundle(sd.path(), &arm_elf, &safety_toml).unwrap();
    assert_eq!(
        audit1, audit2,
        "SD staging must be idempotent & deterministic"
    );
    assert!(audit1.zero_flash_verified);
    assert_eq!(audit1.flash_files_found, 0);
    assert_eq!(audit1.fenced_partitions_touched, 0);
    assert!(
        !sd.path().join("extend.txt").exists(),
        "zero secret trigger files staged"
    );
    // Generated `launch_ram.sh` must configure stock `usb_f_acm.ko` on `/dev/ttyGS0` and invoke
    // native `--serial "$DEV"` (never `socat`, never `--sim-backend`, never `--dr`), and pass
    // POSIX `sh -n` syntax validation!
    let launch = fs::read_to_string(sd.path().join("af-hil/launch_ram.sh")).unwrap();
    assert!(launch.contains("/dev/ttyGS0"));
    assert!(launch.contains("--serial \"$DEV\""));
    assert!(launch.contains("usb_f_acm"));
    assert!(launch.contains("stty"));
    assert!(!launch.contains("socat"));
    assert!(!launch.contains("--sim-backend"));
    assert!(!launch.contains("--dr"));
    let sh_ok = Command::new("sh")
        .arg("-n")
        .arg(sd.path().join("af-hil/launch_ram.sh"))
        .status()
        .unwrap();
    assert!(sh_ok.success(), "launch_ram.sh must pass POSIX `sh -n`");

    // Symlink inside SD bundle MUST fail closed (prevents flash-device escape & dir cycles)!
    #[cfg(unix)]
    {
        let link = sd.path().join("af-hil/escape_link");
        std::os::unix::fs::symlink("/dev/null", &link).unwrap();
        assert!(matches!(
            audit_sd_bundle(sd.path()),
            Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::FlashWriteForbidden,
                ..
            })
        ));
        fs::remove_file(&link).unwrap();
        assert!(audit_sd_bundle(sd.path()).unwrap().zero_flash_verified);

        // Pre-existing symlink target (even pointing to a non-flash temp file) MUST be rejected
        // by `stage_sd_bundle` BEFORE `fs::write` without clobbering the symlink referent!
        let victim = sd.path().join("innocent.txt");
        fs::write(&victim, b"keep-me").unwrap();
        let camd_path = sd.path().join("af-hil/af-camd");
        let saved_camd = fs::read(&camd_path).unwrap();
        fs::remove_file(&camd_path).unwrap();
        std::os::unix::fs::symlink(&victim, &camd_path).unwrap();
        assert!(matches!(
            stage_sd_bundle(sd.path(), &minimal_elf32_arm(), &safety_toml),
            Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::FlashWriteForbidden,
                ..
            })
        ));
        assert_eq!(fs::read(&victim).unwrap(), b"keep-me");
        fs::remove_file(&camd_path).unwrap();
        fs::remove_file(&victim).unwrap();
        fs::write(&camd_path, saved_camd).unwrap();
        assert!(audit_sd_bundle(sd.path()).unwrap().zero_flash_verified);
    }

    // Dropping a `gr4_fw.bin` firmware updater onto the SD card fails the zero-flash audit!
    let fw_file = sd.path().join("gr4_fw.bin");
    fs::write(&fw_file, b"forbidden").unwrap();
    assert!(matches!(
        audit_sd_bundle(sd.path()),
        Err(TetherError::SafetyViolation {
            kind: SafetyViolationKind::FlashWriteForbidden,
            ..
        })
    ));
    fs::remove_file(&fw_file).unwrap();
    assert!(audit_sd_bundle(sd.path()).unwrap().zero_flash_verified);

    // Injecting `/dev/mtd0` into launch_ram.sh also fails the zero-flash audit!
    let script = sd.path().join("af-hil/launch_ram.sh");
    let orig = fs::read_to_string(&script).unwrap();
    fs::write(&script, format!("{orig}dd if=x of=/dev/mtd0\n")).unwrap();
    assert!(matches!(
        audit_sd_bundle(sd.path()),
        Err(TetherError::SafetyViolation {
            kind: SafetyViolationKind::FlashWriteForbidden,
            ..
        })
    ));
}

#[test]
fn s02_stage_a_double_buffered_gr4n_hotswap_and_corrupt_rejection() {
    let m1 = build_reference_split_pupil_gr4n(111).unwrap();
    let m2 = build_reference_split_pupil_gr4n(222).unwrap();

    let ((c_rx, c_tx), (mut s_rx, mut s_tx)) = duplex_pair();
    let mut lim = CameraHilProfile::builtin("ricoh_gr4").unwrap().safety;
    lim.heartbeat_timeout_ms = 100; // fast 100 ms lease to verify Stage A wall-clock watchdog!
    let srv_thread = thread::spawn(move || {
        // Explicit `new_sim` provides health telemetry for `GuardedTransport`; fail-closed
        // production `new_live` (zero `SimTransport`) is verified in `s03` & `s07` below!
        let svc = AfCamdService::new_sim(TetherTier::Tier1RamAgent, false, 2026).unwrap();
        let mut srv = RpcServer::new(svc);
        let count = srv.serve_until_eof(&mut s_rx, &mut s_tx).unwrap();
        let svc = srv.into_handler();
        (count, svc.active_model_generation())
    });

    {
        let mut g = GuardedTransport::connect(RpcClient::new(c_rx, c_tx), lim).unwrap();
        assert_eq!(g.caps().tier, TetherTier::Tier1RamAgent);

        // Hot-swap GR4N model #1 (< 50 ms, 0 flash writes) and benchmark.
        let p1 = HotSwapPayload::new(HotSwapSlot::Model, "gr4n_v1", m1.as_slice().to_vec());
        let r1 = g.hot_swap(&p1).unwrap();
        assert_eq!(r1.generation, 1);
        assert_eq!(r1.flash_writes, 0);
        assert!(
            r1.swap_latency_us < 50_000,
            "swap {} us >= 50 ms",
            r1.swap_latency_us
        );
        let b1 = g
            .bench_model(&BenchRequest {
                warmup_iters: 1,
                measure_iters: 8,
                input_seed: 99,
            })
            .unwrap();
        assert_eq!(b1.model_generation, 1);
        assert_eq!(b1.timer_hz, 40_000_000);

        // Hot-swap GR4N model #2 into standby double-buffer slot and flip atomically.
        let p2 = HotSwapPayload::new(HotSwapSlot::Model, "gr4n_v1", m2.as_slice().to_vec());
        let r2 = g.hot_swap(&p2).unwrap();
        assert_eq!(r2.generation, 2);
        assert!(r2.swap_latency_us < 50_000);
        let b2 = g
            .bench_model(&BenchRequest {
                warmup_iters: 1,
                measure_iters: 8,
                input_seed: 99,
            })
            .unwrap();
        assert_eq!(b2.model_generation, 2);
        assert_ne!(b1.output_crc32, b2.output_crc32);

        // Malformed GR4N blob (valid outer wire CRC32, corrupted internal GR4N magic/CRC)
        // MUST be rejected while keeping generation #2 completely live & bit-exact!
        let mut corrupt_gr4n = m2.as_slice().to_vec();
        let last = corrupt_gr4n.len() - 1;
        corrupt_gr4n[last] ^= 0x55;
        let bad_payload = HotSwapPayload::new(HotSwapSlot::Model, "gr4n_v1", corrupt_gr4n);
        assert!(matches!(
            g.hot_swap(&bad_payload),
            Err(TetherError::DeviceRejected { code: 4100, .. })
        ));
        let b2_after = g
            .bench_model(&BenchRequest {
                warmup_iters: 0,
                measure_iters: 4,
                input_seed: 99,
            })
            .unwrap();
        assert_eq!(
            b2_after.model_generation, 2,
            "live model preserved across failed swap"
        );
        assert_eq!(
            b2_after.output_crc32, b2.output_crc32,
            "live model bit-exact"
        );

        // Stage A (Tier 1) cleanly rejects Stage B actuator step_to.
        assert!(matches!(
            g.step_to(90, 500),
            Err(TetherError::UnsupportedCapability { .. })
        ));

        // Stage A wall-clock dead-man watchdog: arm the 100 ms lease, stay silent for 130 ms,
        // and verify `af-camd` automatically unloads the RAM model + bumps `watchdog_reverts`
        // with 0 flash writes (even without any explicit `revert_to_stock` call)!
        let _ = g.heartbeat().unwrap();
        thread::sleep(std::time::Duration::from_millis(130));
        let h_wd = g.health().unwrap();
        assert!(
            h_wd.watchdog_reverts >= 1,
            "Stage A wall-clock watchdog must auto-revert after lease expiry"
        );
        assert_eq!(h_wd.model_generation, 0, "RAM model unloaded on watchdog");
        assert_eq!(h_wd.active_slot, ControllerSlot::Stock);
        assert_eq!(h_wd.flash_write_count, 0);

        // Explicit revert remains idempotent with 0 flash writes.
        let h = g.revert_to_stock().unwrap();
        assert_eq!(h.model_generation, 0);
        assert_eq!(h.flash_write_count, 0);
        assert_eq!(h.active_slot, ControllerSlot::Stock);
    }

    let (served, final_gen) = srv_thread.join().unwrap();
    assert!(served >= 7);
    assert_eq!(final_gen, 0);
}

#[test]
fn s03_live_armv7_cortex_a7_qemu_af_camd_bitexact_neon_and_full_loop() {
    let Some((qemu, arm_camd)) = find_qemu_and_armv7_af_camd() else {
        // Only skipped if caller ran `cargo test` without building armv7 af-camd;
        // pass `AF_HIL_REQUIRE_ARMV7_QEMU=1` after cross-building to hard-require it!
        if std::env::var_os("AF_HIL_REQUIRE_ARMV7_QEMU").is_some() {
            panic!("AF_HIL_REQUIRE_ARMV7_QEMU=1 but qemu-arm or armv7 af-camd not found");
        }
        return;
    };

    let seed = 20261225_u64;
    let model = build_reference_split_pupil_gr4n(seed).unwrap();
    let payload = HotSwapPayload::new(HotSwapSlot::Model, "gr4n_v1", model.as_slice().to_vec());
    let breq = BenchRequest {
        warmup_iters: 2,
        measure_iters: 12,
        input_seed: seed,
    };

    // Host x86_64 bit-exact reference output CRC32 via pure `new_live` (zero `SimTransport`!).
    let mut host_svc = AfCamdService::new_live(TetherTier::Tier1RamAgent).unwrap();
    // Verify fail-closed production default: unattached camera ops NEVER fall back to sim!
    assert!(host_svc.health().is_err());
    assert!(host_svc.capture_snapshot().is_err());
    assert!(host_svc.capture_raw_still().is_err());
    let _ = host_svc.hot_swap(&payload).unwrap();
    let host_bench = host_svc.bench_model(&breq).unwrap();

    // Real compiled ARMv7 static `af-camd` binary MUST pass `stage_sd_bundle` ELF32 EM_ARM audit!
    let arm_bytes = fs::read(&arm_camd).unwrap();
    let real_sd = tempfile::tempdir().unwrap();
    let real_safety = CameraHilProfile::builtin("ricoh_gr4")
        .unwrap()
        .safety
        .to_toml_string();
    let real_audit = stage_sd_bundle(real_sd.path(), &arm_bytes, &real_safety).unwrap();
    assert!(real_audit.zero_flash_verified);

    // Verify `af-camd --stdio --dr` WITHOUT `--sim-backend` fails closed (exit != 0)!
    let bad_dr = Command::new(&qemu)
        .args(["-cpu", "cortex-a7"])
        .arg(&arm_camd)
        .args(["--stdio", "--tier", "tier2", "--dr"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .status()
        .expect("spawn qemu-arm af-camd bad --dr");
    assert!(
        !bad_dr.success(),
        "`--dr` without `--sim-backend` must fail closed!"
    );

    // Verify live production `af-camd --stdio --tier tier1` (NO `--sim-backend`!) runs real
    // `< 50 ms` `GR4N` hot-swap + Cortex-A7 NEON `bench_model` (bit-exact == x86_64) while
    // failing closed on unattached `health()` and `capture_snapshot()`!
    {
        let mut live_child = Command::new(&qemu)
            .args(["-cpu", "cortex-a7"])
            .arg(&arm_camd)
            .args(["--stdio", "--tier", "tier1"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn live qemu-arm af-camd");
        let mut live_rpc = RpcClient::new(
            live_child.stdout.take().unwrap(),
            live_child.stdin.take().unwrap(),
        );
        assert!(
            live_rpc.health().is_err(),
            "live unattached health must fail closed"
        );
        assert!(
            live_rpc.capture_snapshot().is_err(),
            "live unattached snapshot must fail closed"
        );
        let sw = live_rpc.hot_swap(&payload).unwrap();
        assert!(sw.swap_latency_us < 50_000);
        assert_eq!(sw.flash_writes, 0);
        let lb = live_rpc.bench_model(&breq).unwrap();
        assert_eq!(lb.backend, "gr4n-armv7-cortex-a7-neon");
        assert_eq!(lb.output_crc32, host_bench.output_crc32);
        drop(live_rpc);
        assert!(live_child.wait().unwrap().success());
    }

    // Spawn real static ARMv7 Cortex-A7 NEON `af-camd` with explicit `--sim-backend --dr`
    // under `qemu-arm -cpu cortex-a7` for full closed-loop bracket + sys-ID + hill-climb!
    let mut child = Command::new(&qemu)
        .args(["-cpu", "cortex-a7"])
        .arg(&arm_camd)
        .args([
            "--stdio",
            "--tier",
            "tier2",
            "--sim-backend",
            "--dr",
            "--seed",
            &seed.to_string(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn qemu-arm af-camd");

    let stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let lim = CameraHilProfile::builtin("ricoh_gr4").unwrap().safety;
    {
        let mut g = GuardedTransport::connect(RpcClient::new(stdout, stdin), lim).unwrap();
        assert_eq!(g.caps().camera_id, "ricoh_gr4");
        assert_eq!(g.caps().tier, TetherTier::Tier2LiveLoop);

        // 1. Stage A < 50 ms GR4N hot-swap + real Cortex-A7 NEON bit-exact benchmark!
        let swap = g.hot_swap(&payload).unwrap();
        assert!(
            swap.swap_latency_us < 50_000,
            "ARMv7 QEMU swap {} us >= 50 ms",
            swap.swap_latency_us
        );
        assert_eq!(swap.flash_writes, 0);
        let arm_bench = g.bench_model(&breq).unwrap();
        assert_eq!(arm_bench.backend, "gr4n-armv7-cortex-a7-neon");
        assert_eq!(
            arm_bench.output_crc32, host_bench.output_crc32,
            "ARMv7 Cortex-A7 NEON GR4N output CRC32 must match x86_64 bit-exact!"
        );

        // 2. Stage B focus bracket over live af-hil-rpc v1 (0 shutter wear!).
        let br = run_focus_bracket(
            &mut g,
            &BracketConfig::zero_wear("qemu_br", -100, 180, 6, 16, 1_200),
        )
        .unwrap();
        assert!(br.signed_backlash_steps > 2.0);

        let center = br.consensus_midpoint_steps.round() as i32;

        // 3. Stage B < 30-sweep system ID + <= 60-trial interleaved A/B hill-climb!
        let cal = identify_body(
            &mut g,
            &SysIdConfig {
                max_sweeps: 20,
                half_span_steps: 70,
                stride_steps: 6,
                ..SysIdConfig::default()
            },
            |_, _, _| Ok(center),
        )
        .unwrap();
        assert!(cal.sweeps_used < MAX_SYSID_SWEEPS);

        let hc = run_hillclimb(
            &mut g,
            &HillClimbConfig {
                max_trials: 40,
                seed,
                ..HillClimbConfig::default()
            },
            Some(&cal),
        )
        .unwrap();
        assert!(hc.total_trials <= 40);
        assert_eq!(hc.shutter_actuations, 0);
        assert_eq!(hc.safety_violations, 0);
        assert!(hc.reverted_to_stock);
        assert!(hc.best_candidate_metrics.mean_quality > 0.96);
        assert_eq!(g.audit().flash_writes_observed, 0);
    }

    let status = child.wait().expect("qemu-arm af-camd exit");
    assert!(status.success(), "af-camd exited cleanly on EOF: {status}");
}

#[test]
fn s05_optional_local_v121_a7rtos_cave_and_transport_verification() {
    // Follows `fw/tests/fw_binary.rs` & `scripts/verify.sh` `GR_FW_DIR` convention:
    // skip cleanly in hermetic runs (`env -u GR_FW_DIR`), fail loudly if `GR_FW_DIR`
    // is set to a missing or incomplete directory, and never embed proprietary bytes.
    let Some(fw_dir) = std::env::var_os("GR_FW_DIR").filter(|s| !s.is_empty()) else {
        return;
    };
    let fw_path = PathBuf::from(&fw_dir).join("gr4_full.bin");
    assert!(
        fw_path.is_file(),
        "GR_FW_DIR={} is set but `{}` does not exist",
        PathBuf::from(&fw_dir).display(),
        fw_path.display()
    );
    let data = fs::read(fw_path).unwrap();
    let base = GR4_V121_A7RTOS_FULL_BIN_OFF;
    let va_to_off = |va: u32| -> usize { base + ((va - GR4_V121_A7RTOS_LOAD_VA) as usize) };

    // 1. CAVE_B (0x53000D50..0x53002000, 4,784 B) & CAVE_A (0x53002200..0x53004000, 7,680 B) 100% zero!
    let cb = &data[va_to_off(GR4_V121_CAVE_B_VA)..va_to_off(GR4_V121_CAVE_B_END)];
    assert_eq!(cb.len(), GR4_V121_CAVE_B_MAX_BYTES as usize);
    assert!(
        cb.iter().all(|&b| b == 0),
        "CAVE_B must be 100% zero-filled"
    );
    let ca = &data
        [va_to_off(GR4_V121_CAVE_A_VA)..va_to_off(GR4_V121_CAVE_A_VA + GR4_V121_CAVE_A_MAX_BYTES)];
    assert!(
        ca.iter().all(|&b| b == 0),
        "CAVE_A must be 100% zero-filled"
    );

    // 2. CaptureCommandProcessor @ 0x535B9528 enforces `cmp r0, #4` (0xE350_0004), dropping FocusControl (5)!
    let ccp_o = va_to_off(GR4_V121_CAPTURE_CMD_PROC_VA);
    assert_eq!(
        u32::from_le_bytes(data[ccp_o..ccp_o + 4].try_into().unwrap()),
        0xE350_0004
    );
    // 3. AfLensControl_MoveFocus @ 0x5360E2E8 has ARM32 `mov ip, sp` prologue (0xE1A0_C00D).
    let mf_o = va_to_off(GR4_V121_ALC_MOVE_FOCUS_VA);
    assert_eq!(
        u32::from_le_bytes(data[mf_o..mf_o + 4].try_into().unwrap()),
        0xE1A0_C00D
    );
    // 4. DNGPrivateData @ 0x53811FC8 loads TIFF tag `0xC634` (`movw r0, #0xc634` = 0xE30C_0634).
    let dng_o = va_to_off(GR4_V121_DNG_PRIVDATA_VA);
    assert_eq!(
        u32::from_le_bytes(data[dng_o..dng_o + 4].try_into().unwrap()),
        0xE30C_0634
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn s07_tier0_stock_webapid_camctld_mjpeg_dng_0xc634_and_live_stage_a() {
    use gr_af_hil::TrialRequest;
    use gr_fw_hil_ricoh_gr4::mailbox::OFF_SHUTTER_COUNT;
    use gr_fw_hil_ricoh_gr4::tier0::{
        encode_minimal_mjpeg_y8, encode_minimal_ricoh_dng, extract_first_mjpeg_frame,
        parse_dng_ricoh_makernote, CamctldClient, Gr4Tier0StockBridge, UnixCamctldClient,
        WebApiHttpClient, WebApiResponse, GR4_CORE3_CAMCTLD_SOCK, RICOH_MN_HYBRID_AF_023C_LEN,
        RICOH_MN_HYBRID_AF_040A_LEN, RICOH_MN_TAG_000D, RICOH_MN_TAG_0047, RICOH_MN_TAG_005D,
        RICOH_MN_TAG_HYBRID_AF_023C, RICOH_MN_TAG_HYBRID_AF_040A, WEBAPI_FOCUS_ROUTE,
        WEBAPI_LENS_PARAMS_ROUTE, WEBAPI_LIVEVIEW_ROUTE, WEBAPI_PARAMS_ROUTE, WEBAPI_PROPS_ROUTE,
        WEBAPI_SHOOT_ROUTE,
    };
    assert_eq!(WEBAPI_FOCUS_ROUTE, "/v1/lens/focus");
    assert_eq!(WEBAPI_LENS_PARAMS_ROUTE, "/v1/params/lens");
    assert_eq!(GR4_CORE3_CAMCTLD_SOCK, "/tmp/server.sock");

    struct FakeWebApid {
        av: f64,
        focus_step: i32,
        shots: u32,
        hot: bool,
        next_captured_file: &'static str,
    }

    impl WebApiHttpClient for FakeWebApid {
        fn get(&mut self, route: &str) -> Result<WebApiResponse, TetherError> {
            match route {
                WEBAPI_PROPS_ROUTE => Ok(WebApiResponse {
                    status: 200,
                    body: format!(
                        "{{\"errCode\":200,\"model\":\"RICOH GR IV\",\"firmwareVersion\":\"1.21\",\"serialNo\":\"GR4001234\",\"battery\":82,\"hot\":{},\"tempDeciC\":265,\"av\":{:.1},\"focusStep\":{}}}",
                        self.hot, self.av, self.focus_step
                    )
                    .into_bytes(),
                }),
                WEBAPI_LIVEVIEW_ROUTE => {
                    // Checkerboard high-contrast 32x24 grayscale MJPEG frame wrapped in multipart boundary.
                    let mut luma = vec![0u8; 32 * 24];
                    for y in 0..24usize {
                        for x in 0..32usize {
                            luma[y * 32 + x] = if ((x / 2) + (y / 2)) % 2 == 0 { 220 } else { 36 };
                        }
                    }
                    // Inject adjacent `(0xFF, 0xD9)` pixels inside APP15 `Y8\0\0` AND an APP1
                    // segment containing an embedded `0xFFD9` thumbnail EOI before APP15 to prove
                    // `extract_first_mjpeg_frame` walks marker lengths instead of stopping early!
                    luma[10] = 0xFF;
                    luma[11] = 0xD9;
                    let jpg_raw = encode_minimal_mjpeg_y8(32, 24, &luma).unwrap();
                    let app1_thumb = [0xFFu8, 0xE1, 0x00, 0x08, b'E', b'x', 0xFF, 0xD8, 0xFF, 0xD9];
                    let mut jpg = Vec::with_capacity(jpg_raw.len() + app1_thumb.len());
                    jpg.extend_from_slice(&jpg_raw[..2]); // SOI
                    jpg.extend_from_slice(&app1_thumb);
                    jpg.extend_from_slice(&jpg_raw[2..]);
                    assert_eq!(extract_first_mjpeg_frame(&jpg).unwrap().len(), jpg.len());
                    let mut mp = b"--boundary\r\nContent-Type: image/jpeg\r\n\r\n".to_vec();
                    mp.extend_from_slice(&jpg);
                    mp.extend_from_slice(b"\r\n--boundary--\r\n");
                    Ok(WebApiResponse {
                        status: 200,
                        body: mp,
                    })
                }
                "/v1/photos/100RICOH/R0000001.DNG" => Ok(WebApiResponse {
                    status: 200,
                    body: encode_minimal_ricoh_dng(7, -3, 0xA5, 0x5A),
                }),
                other => Ok(WebApiResponse {
                    status: 404,
                    body: format!("unknown {other}").into_bytes(),
                }),
            }
        }

        fn put_json(
            &mut self,
            route: &str,
            json_body: &str,
        ) -> Result<WebApiResponse, TetherError> {
            assert_eq!(route, WEBAPI_PARAMS_ROUTE);
            let v: serde_json::Value = serde_json::from_str(json_body).unwrap();
            self.av = v["av"].as_f64().unwrap();
            Ok(WebApiResponse {
                status: 200,
                body: b"{\"errCode\":200}".to_vec(),
            })
        }

        fn post_json(
            &mut self,
            route: &str,
            json_body: &str,
        ) -> Result<WebApiResponse, TetherError> {
            match route {
                WEBAPI_FOCUS_ROUTE => {
                    let v: serde_json::Value = serde_json::from_str(json_body).unwrap();
                    assert_eq!(v["pos"].as_str(), Some("50,50"));
                    self.focus_step = -37; // verify signed negative focus step in [-160, +400]!
                    Ok(WebApiResponse {
                        status: 200,
                        body: b"{\"errCode\":200,\"focused\":true,\"focusStep\":-37}".to_vec(),
                    })
                }
                WEBAPI_SHOOT_ROUTE => {
                    self.shots += 1;
                    Ok(WebApiResponse {
                        status: 200,
                        body: serde_json::json!({
                            "errCode": 200,
                            "capturedFile": self.next_captured_file,
                        })
                        .to_string()
                        .into_bytes(),
                    })
                }
                other => Ok(WebApiResponse {
                    status: 404,
                    body: format!("unknown {other}").into_bytes(),
                }),
            }
        }
    }

    // 1. Real UNIX domain `UnixCamctldClient` length-prefixed transaction + oversized rejection.
    #[cfg(unix)]
    let camctld_opt: Option<Box<dyn CamctldClient>> = {
        use std::io::{Read, Write};
        use std::os::unix::net::UnixListener;
        let td = tempfile::tempdir().unwrap();
        let sock = td.path().join("server.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        let echo = thread::spawn(move || {
            let (mut st, _) = listener.accept().unwrap();
            let mut len_b = [0u8; 4];
            st.read_exact(&mut len_b).unwrap();
            let n = u32::from_le_bytes(len_b) as usize;
            let mut req = vec![0u8; n];
            st.read_exact(&mut req).unwrap();
            assert_eq!(&req, b"PING");
            st.write_all(&4u32.to_le_bytes()).unwrap();
            st.write_all(b"PONG").unwrap();
        });
        let mut cli = UnixCamctldClient::connect(&sock, std::time::Duration::from_secs(2)).unwrap();
        assert_eq!(cli.transact(b"PING").unwrap(), b"PONG");
        echo.join().unwrap();
        None
    };
    #[cfg(not(unix))]
    let camctld_opt: Option<Box<dyn CamctldClient>> = None;

    // 2. Attach real `Gr4Tier0StockBridge` to production `AfCamdService::new_live(Tier1RamAgent)`
    //    (ZERO `SimTransport`!) and run Stage A hot-swap + bench + S1 AF + MJPEG LV + DNG 0xC634!
    let bridge = Gr4Tier0StockBridge::new(
        FakeWebApid {
            av: 2.8,
            focus_step: 42,
            shots: 0,
            hot: false,
            next_captured_file: "100RICOH/R0000001.DNG",
        },
        camctld_opt,
    )
    .unwrap();
    let ((c_rx, c_tx), (mut s_rx, mut s_tx)) = duplex_pair();
    let srv = thread::spawn(move || {
        let mut svc = AfCamdService::new_live(TetherTier::Tier1RamAgent).unwrap();
        svc.attach_tier0_bridge(Box::new(bridge));
        let mut rpc = RpcServer::new(svc);
        rpc.serve_until_eof(&mut s_rx, &mut s_tx).unwrap()
    });

    let mut lim = CameraHilProfile::builtin("ricoh_gr4").unwrap().safety;
    lim.max_shutter_actuations = 1; // allow exactly 1 S2 DNG anchor, reject the 2nd!
    {
        let mut g = GuardedTransport::connect(RpcClient::new(c_rx, c_tx), lim).unwrap();
        assert_eq!(g.set_aperture(5.6).unwrap(), 5.6);

        // Zero-wear live-view MJPEG snapshot (0 shutter actuations, real sharpness > 0, no PDAF).
        let snap = g.capture_snapshot().unwrap();
        assert!(snap.phase.is_none());
        assert_eq!(
            (snap.live_view.width_px, snap.live_view.height_px),
            (32, 24)
        );
        assert!(snap.live_view.tenengrad > 0.0);
        assert_eq!(snap.live_view.luma_patch.len(), 64);

        // Stock S1 half-press AF trial (zero shutter wear!).
        let trial = g
            .run_af_trial(&TrialRequest {
                scene_index: 0,
                initial_pos_steps: 42,
                roi_x_norm: 0.5,
                roi_y_norm: 0.5,
                f_number: 5.6,
                capture_raw_still: false,
                trial_seed: 1,
            })
            .unwrap();
        assert!(trial.converged);
        assert_eq!(trial.final_pos_steps, -37);
        assert_eq!(g.health().unwrap().shutter_actuations, 0);

        // S2 DNG capture + binary-verified `0xC634` Ricoh MakerNote active tags (`0x000D`,
        // `0x0047`, `0x005D`, `0x023C UNDEF[2644]`, `0x040A UNDEF[1904]`), followed by strict
        // shutter-budget interlock on a 2nd attempt!
        let dng = g.capture_raw_still().unwrap();
        assert_eq!(dng.position_steps, -37);
        assert!(dng.exif_af_tags.contains(&(RICOH_MN_TAG_000D, 7)));
        assert!(dng
            .exif_af_tags
            .contains(&(RICOH_MN_TAG_0047, (-3i32) as u32)));
        assert!(dng.exif_af_tags.contains(&(RICOH_MN_TAG_005D, 4)));
        assert!(dng.exif_af_tags.contains(&(
            RICOH_MN_TAG_HYBRID_AF_023C,
            RICOH_MN_HYBRID_AF_023C_LEN as u32
        )));
        assert!(dng.exif_af_tags.contains(&(
            RICOH_MN_TAG_HYBRID_AF_040A,
            RICOH_MN_HYBRID_AF_040A_LEN as u32
        )));
        assert!(matches!(
            g.capture_raw_still(),
            Err(TetherError::SafetyViolation {
                kind: SafetyViolationKind::ShutterBudgetExceeded,
                ..
            })
        ));
    }
    assert!(srv.join().unwrap() >= 6);

    // 2b. Pure Tier0Stock bridge rejects `hot_swap` & `bench_model` with `UnsupportedCapability`,
    //     rejects `%`/`\`/`?`/`#` in `capturedFile`, and still counts the physical shutter actuation
    //     when `shoot` returned `errCode == 200` before failing `capturedFile` sanitization!
    for bad_cf in [
        "100RICOH%2f..%2fetc",
        "100RICOH\\R01.DNG",
        "100RICOH/R01.DNG?x=1",
        "100RICOH/R01.DNG#frag",
    ] {
        let mut t0 = Gr4Tier0StockBridge::new(
            FakeWebApid {
                av: 2.8,
                focus_step: 0,
                shots: 0,
                hot: false,
                next_captured_file: bad_cf,
            },
            None,
        )
        .unwrap();
        assert!(matches!(
            t0.hot_swap(&HotSwapPayload::new(
                HotSwapSlot::Tune,
                "af_tune_v1",
                b"x".to_vec()
            )),
            Err(TetherError::UnsupportedCapability {
                required: TetherTier::Tier1RamAgent,
                actual: TetherTier::Tier0Stock,
                ..
            })
        ));
        assert!(matches!(
            t0.bench_model(&BenchRequest {
                warmup_iters: 0,
                measure_iters: 1,
                input_seed: 0,
            }),
            Err(TetherError::UnsupportedCapability {
                required: TetherTier::Tier1RamAgent,
                actual: TetherTier::Tier0Stock,
                ..
            })
        ));
        assert!(t0.capture_raw_still().is_err(), "must reject {bad_cf}");
        assert_eq!(
            t0.health().unwrap().shutter_actuations,
            1,
            "shutter fired before capturedFile rejection for {bad_cf}"
        );
    }

    // 2c. Stage B `merge_health` propagates `af_hil_mbox_v1` `OFF_SHUTTER_COUNT` (taking max
    //     with Tier-0 shutter count so neither RTOS nor Tier-0 shutter actuations can be lost!).
    {
        struct NoopMboxDrv;
        impl gr_fw_hil_ricoh_gr4::StageBMailboxDriver for NoopMboxDrv {
            fn tick_mailbox(
                &mut self,
                _mb: &mut gr_fw_hil_ricoh_gr4::Gr4Mailbox,
            ) -> Result<u32, TetherError> {
                Ok(0)
            }
        }
        let mb = gr_fw_hil_ricoh_gr4::Gr4Mailbox::new(100, 0);
        let mut raw = mb.as_bytes().to_vec();
        raw[OFF_SHUTTER_COUNT..OFF_SHUTTER_COUNT + 4].copy_from_slice(&3u32.to_le_bytes());
        let mut mb = gr_fw_hil_ricoh_gr4::Gr4Mailbox::from_bytes(raw).unwrap();
        mb.stamp_header_crc();
        let mut svc = AfCamdService::new_live(TetherTier::Tier2LiveLoop).unwrap();
        svc.attach_tier0_bridge(Box::new(
            Gr4Tier0StockBridge::new(
                FakeWebApid {
                    av: 2.8,
                    focus_step: 0,
                    shots: 0,
                    hot: false,
                    next_captured_file: "100RICOH/R0000001.DNG",
                },
                None,
            )
            .unwrap(),
        ));
        svc.attach_mailbox_driver(mb, Box::new(NoopMboxDrv));
        use gr_af_hil::TetherTransport as _;
        assert_eq!(svc.health().unwrap().shutter_actuations, 3);
    }

    // 3. Verified `0xC634` decode + adversarial malformed DNG (incl. 32-bit `ifd0_off = 0xFFFF_FFFF`
    //    and `RATIONAL` count=1 out-of-line offset) reject/decode cleanly without overflow or panic!
    let ok_dng = encode_minimal_ricoh_dng(9, -5, 0x33, 0xCC);
    let parsed_mn = parse_dng_ricoh_makernote(&ok_dng).unwrap();
    assert_eq!(parsed_mn.tag_000d_u16, Some(9));
    assert_eq!(parsed_mn.tag_0047_i8, Some(-5));
    assert_eq!(parsed_mn.tag_005d, Some([1, 21, 0, 0]));
    assert_eq!(
        parsed_mn.hybrid_af_023c.as_deref().map(<[u8]>::len),
        Some(RICOH_MN_HYBRID_AF_023C_LEN)
    );
    assert_eq!(
        parsed_mn.hybrid_af_040a.as_deref().map(<[u8]>::len),
        Some(RICOH_MN_HYBRID_AF_040A_LEN)
    );
    assert!(parsed_mn.hybrid_af_023c.unwrap().iter().all(|&b| b == 0x33));
    assert!(parsed_mn.hybrid_af_040a.unwrap().iter().all(|&b| b == 0xCC));

    assert!(parse_dng_ricoh_makernote(b"").is_err());
    // 16-byte headers with `ifd0_off = 0xFFFF_FFFF` and `0xFFFF_FFFE` (catches 32-bit `off + 2/4`!).
    assert!(parse_dng_ricoh_makernote(
        b"II\x2a\x00\xff\xff\xff\xff\x00\x00\x00\x00\x00\x00\x00\x00"
    )
    .is_err());
    assert!(parse_dng_ricoh_makernote(
        b"II\x2a\x00\xfe\xff\xff\xff\x00\x00\x00\x00\x00\x00\x00\x00"
    )
    .is_err());
    // RATIONAL (type=5) count=1 entry must NOT be misdecoded as an inline scalar tag!
    let mut rat_mn = Vec::new();
    rat_mn.extend_from_slice(b"RICOH\0\0\0");
    rat_mn.extend_from_slice(&1u16.to_le_bytes());
    rat_mn.extend_from_slice(&0x0010u16.to_le_bytes());
    rat_mn.extend_from_slice(&5u16.to_le_bytes()); // RATIONAL
    rat_mn.extend_from_slice(&1u32.to_le_bytes());
    rat_mn.extend_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    rat_mn.extend_from_slice(&0u32.to_le_bytes());
    let mut rat_dng = Vec::new();
    rat_dng.extend_from_slice(b"II\x2a\x00");
    rat_dng.extend_from_slice(&8u32.to_le_bytes());
    rat_dng.extend_from_slice(&1u16.to_le_bytes());
    rat_dng.extend_from_slice(&0xC634u16.to_le_bytes());
    rat_dng.extend_from_slice(&1u16.to_le_bytes());
    rat_dng.extend_from_slice(&(rat_mn.len() as u32).to_le_bytes());
    rat_dng.extend_from_slice(&26u32.to_le_bytes());
    rat_dng.extend_from_slice(&0u32.to_le_bytes());
    rat_dng.extend_from_slice(&rat_mn);
    assert!(parse_dng_ricoh_makernote(&rat_dng)
        .unwrap()
        .raw_tags
        .is_empty());

    let mut bad_dng = encode_minimal_ricoh_dng(1, 0, 0x11, 0x22);
    let mid = bad_dng.len() / 2;
    bad_dng.truncate(mid);
    assert!(parse_dng_ricoh_makernote(&bad_dng).is_err());
    assert!(encode_minimal_mjpeg_y8(256, 256, &vec![0u8; 65_536]).is_err());
}

fn minimal_elf32_arm() -> Vec<u8> {
    let mut b = vec![0u8; 64];
    b[0..4].copy_from_slice(b"\x7fELF");
    b[4] = 1; // ELFCLASS32
    b[5] = 1; // ELFDATA2LSB
    b[6] = 1; // EV_CURRENT
    b[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    b[18..20].copy_from_slice(&40u16.to_le_bytes()); // EM_ARM
    b[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
    b[40..42].copy_from_slice(&52u16.to_le_bytes()); // e_ehsize
    b
}

fn find_qemu_and_armv7_af_camd() -> Option<(PathBuf, PathBuf)> {
    let qemu = which_qemu()?;
    let cur_exe = std::env::current_exe().ok()?;
    let target_root = cur_exe.parent()?.parent()?.parent()?;
    for profile in ["release", "debug"] {
        let cand = target_root
            .join("armv7-unknown-linux-musleabihf")
            .join(profile)
            .join("af-camd");
        if cand.is_file() {
            return Some((qemu, cand));
        }
    }
    None
}

fn which_qemu() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("QEMU_ARM") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let c = dir.join("qemu-arm");
            if c.is_file() {
                return Some(c);
            }
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        let c = PathBuf::from(home).join(".local/bin/qemu-arm");
        if c.is_file() {
            return Some(c);
        }
    }
    None
}
