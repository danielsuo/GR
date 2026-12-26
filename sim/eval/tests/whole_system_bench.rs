//! Hermetic integration tests for `gr_sim_eval::whole_system` and `gr-sim whole-system`.

use gr_af_core::profiles::{self, REF_COMPACT_CDAF, REF_FF_DUALPIXEL, RICOH_GR4};
use gr_af_core::{AfStatus, ProfileStr};
use gr_sim_camera::whole_system::{CausalFrameObs, IdleGateTick, MaskGranularity, PowerMode};
use gr_sim_eval::whole_system::{
    build_whole_system_suite, format_whole_system_markdown, load_whole_system_scenes,
    run_whole_system_benchmark, ActionKind, ControllerAction, OracleMaskUpperBoundController,
    ScenarioFamily, SceneSource, ShootingMode, StockStyleAfController, WholeSystemConfig,
    WholeSystemContext, WholeSystemController, WholeSystemError, WholeSystemReport,
    WholeSystemRunner, ARM_KINEMATIC_ORACLE, ARM_ORACLE_MASK_16X16, ARM_ORACLE_MASK_4X4,
    ARM_ORACLE_MASK_8X8, ARM_STOCK_STYLE, ARM_UPGRADED_DA1BBD41,
};
use gr_sim_world::DatasetSplit;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

fn workspace_data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .join("data")
}

fn manifest_source() -> SceneSource {
    SceneSource::ManifestMetadata {
        manifest_path: workspace_data_dir().join("manifest.json"),
    }
}

#[test]
fn holdout_fails_closed_at_library_and_cli_with_zero_disk_reads() {
    let bad_dir = PathBuf::from("/nonexistent/must_not_touch_holdout_dir");
    let bad_manifest = bad_dir.join("manifest.json");

    assert!(matches!(
        load_whole_system_scenes(
            &SceneSource::RealRgbdCache {
                data_dir: bad_dir.clone()
            },
            DatasetSplit::LockedHoldout
        ),
        Err(WholeSystemError::HoldoutForbidden)
    ));
    assert!(matches!(
        load_whole_system_scenes(
            &SceneSource::ManifestMetadata {
                manifest_path: bad_manifest
            },
            DatasetSplit::LockedHoldout
        ),
        Err(WholeSystemError::HoldoutForbidden)
    ));

    let cfg = WholeSystemConfig {
        split: DatasetSplit::LockedHoldout,
        scene_source: SceneSource::RealRgbdCache {
            data_dir: bad_dir.clone(),
        },
        ..WholeSystemConfig::default()
    };
    assert!(matches!(
        cfg.validate(),
        Err(WholeSystemError::HoldoutForbidden)
    ));
    assert!(matches!(
        run_whole_system_benchmark(&cfg),
        Err(WholeSystemError::HoldoutForbidden)
    ));

    // Also verify runner and suite builder refuse forged holdout tags.
    let mut bank = load_whole_system_scenes(&manifest_source(), DatasetSplit::Val).expect("val");
    let mut specs =
        build_whole_system_suite(&RICOH_GR4, &bank, PowerMode::ZeroIdleReturnHome, 1, 1)
            .expect("suite");
    bank.split = DatasetSplit::LockedHoldout;
    assert!(matches!(
        build_whole_system_suite(&RICOH_GR4, &bank, PowerMode::ZeroIdleReturnHome, 1, 1),
        Err(WholeSystemError::HoldoutForbidden)
    ));
    specs[0].split = DatasetSplit::LockedHoldout;
    let runner = WholeSystemRunner::default();
    let mut stock = StockStyleAfController::new();
    let mut oracle = OracleMaskUpperBoundController::new(MaskGranularity::Fine16x16);
    assert!(matches!(
        runner.run_causal_trial(
            &RICOH_GR4,
            &specs[0],
            MaskGranularity::Fine16x16,
            &mut stock
        ),
        Err(WholeSystemError::HoldoutForbidden)
    ));
    assert!(matches!(
        runner.run_causal_suite(&RICOH_GR4, &specs, MaskGranularity::Fine16x16, &mut stock),
        Err(WholeSystemError::HoldoutForbidden)
    ));
    assert!(matches!(
        runner.run_oracle_trial(
            &RICOH_GR4,
            &specs[0],
            MaskGranularity::Fine16x16,
            &mut oracle
        ),
        Err(WholeSystemError::HoldoutForbidden)
    ));
    assert!(matches!(
        runner.run_kinematic_oracle_trial(&RICOH_GR4, &specs[0]),
        Err(WholeSystemError::HoldoutForbidden)
    ));

    // CLI boundary: must return `Error: HoldoutForbidden` before reading camera TOML or data_dir.
    let out = Command::new(env!("CARGO_BIN_EXE_gr-sim"))
        .args([
            "whole-system",
            "--split",
            "holdout",
            "--data-dir",
            "/nonexistent/must_not_touch_holdout_dir",
            "--camera",
            "/nonexistent/must_not_touch_camera.toml",
        ])
        .output()
        .expect("spawn gr-sim");
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("Error: HoldoutForbidden"),
        "unexpected stderr: {stderr}"
    );
}

#[test]
fn missing_cache_fails_closed_without_silent_fallback() {
    let tmp = std::env::temp_dir().join(format!("gr_ws_nocache_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("mkdir");
    std::fs::copy(
        workspace_data_dir().join("manifest.json"),
        tmp.join("manifest.json"),
    )
    .expect("copy manifest");
    let res = load_whole_system_scenes(
        &SceneSource::RealRgbdCache {
            data_dir: tmp.clone(),
        },
        DatasetSplit::Val,
    );
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(
        matches!(
            res,
            Err(WholeSystemError::Rgbd(
                gr_sim_world::RgbdError::MissingCacheFile { .. }
            ))
        ),
        "expected MissingCacheFile, got {res:?}"
    );
}

#[test]
fn train_and_val_zero_cross_split_leakage_and_full_coverage() {
    let train = load_whole_system_scenes(&manifest_source(), DatasetSplit::Train).expect("train");
    let val = load_whole_system_scenes(&manifest_source(), DatasetSplit::Val).expect("val");
    assert_eq!(train.scenes.len(), 45);
    assert_eq!(val.scenes.len(), 30);
    assert_eq!(train.holdout_files_touched, 0);
    assert_eq!(val.holdout_files_touched, 0);
    assert_eq!(train.split_lock_sha256, val.split_lock_sha256);

    let t_ids: BTreeSet<&str> = train.scenes.iter().map(|s| s.id.as_str()).collect();
    let v_ids: BTreeSet<&str> = val.scenes.iter().map(|s| s.id.as_str()).collect();
    assert!(t_ids.is_disjoint(&v_ids));

    let t_phys: BTreeSet<&str> = train
        .scenes
        .iter()
        .map(|s| s.physical_scene_id.as_str())
        .collect();
    let v_phys: BTreeSet<&str> = val
        .scenes
        .iter()
        .map(|s| s.physical_scene_id.as_str())
        .collect();
    assert!(t_phys.is_disjoint(&v_phys));

    let suite = build_whole_system_suite(&RICOH_GR4, &val, PowerMode::ZeroIdleReturnHome, 8, 42)
        .expect("suite");
    let scens: BTreeSet<_> = suite.iter().map(|s| s.scenario).collect();
    let modes: BTreeSet<_> = suite.iter().map(|s| s.shooting_mode).collect();
    let subs: BTreeSet<_> = suite.iter().map(|s| s.subcase).collect();
    assert_eq!(scens.len(), ScenarioFamily::ALL.len());
    assert_eq!(modes.len(), ShootingMode::ALL.len());
    assert_eq!(
        subs.len(),
        24,
        "all 24 scenario sub-cases must be exercised"
    );
}

#[test]
fn all_eight_cameras_eight_scenarios_three_modes_zero_violations_and_oracle_flags() {
    let cfg = WholeSystemConfig {
        split: DatasetSplit::Val,
        scene_source: manifest_source(),
        cameras: profiles::ALL.iter().map(|p| **p).collect(),
        trials_per_scenario: 4,
        seed: 20_261_226,
        domain_randomization: true,
        ambient_temp_c: 22.0,
        primary_power_mode: PowerMode::ZeroIdleReturnHome,
        power_modes: vec![PowerMode::ZeroIdleReturnHome],
        oracle_mask_granularities: MaskGranularity::ALL.to_vec(),
        threads: 4,
    };
    let report = run_whole_system_benchmark(&cfg).expect("benchmark");
    assert_eq!(report.cameras.len(), 8);
    assert_eq!(report.holdout_files_touched, 0);
    assert_eq!(report.total_safety_violations, 0);
    assert_eq!(report.total_slew_violations, 0);
    assert_eq!(report.total_preview_duty_violations, 0);
    assert_eq!(report.total_kinematic_oracle_undercuts, 0);

    for row in &report.overall_by_arm {
        let expect_oracle = match row.arm_id.as_str() {
            ARM_STOCK_STYLE | ARM_UPGRADED_DA1BBD41 => false,
            ARM_ORACLE_MASK_16X16
            | ARM_ORACLE_MASK_8X8
            | ARM_ORACLE_MASK_4X4
            | ARM_KINEMATIC_ORACLE => true,
            other => panic!("unexpected arm {other}"),
        };
        assert_eq!(row.is_oracle, expect_oracle, "{}", row.arm_id);
        assert!(row.scorecard.sharp_per_100.is_finite());
        assert!(row.scorecard.total_energy_mj_per_photo.is_finite());
        assert!(row.scorecard.est_shots_per_charge > 0.0);
    }

    // Plain-English Markdown check: no jargon acronym soup.
    let md = format_whole_system_markdown(&report);
    for forbidden in ["PDAF", "CDAF", "CoC", "DoF", "PKR", "POMDP", "ZNCC"] {
        // Note: camera display name "Reference 23mm f/2.0 Compact CDAF" comes from CameraProfile.
        if forbidden == "CDAF" {
            let stripped = md.replace("Compact CDAF", "");
            assert!(
                !stripped.contains(forbidden),
                "Markdown contains {forbidden}"
            );
        } else {
            assert!(!md.contains(forbidden), "Markdown contains {forbidden}");
        }
    }
    assert!(md.contains("is_oracle: true"));
    assert!(md.contains("Sharp / 100"));

    // Anti-wobble regression: oracle mask AF-C must not latch into noisy stationary wobble.
    let stock_wob = report
        .overall_by_arm
        .iter()
        .find(|a| a.arm_id == "stock_style")
        .and_then(|a| a.scorecard.afc_still_wobble_reversals_per_s)
        .expect("stock wobble measured");
    let oracle_wob = report
        .overall_by_arm
        .iter()
        .find(|a| a.arm_id == "oracle_mask_16x16")
        .and_then(|a| a.scorecard.afc_still_wobble_reversals_per_s)
        .expect("oracle wobble measured");
    assert!(
        oracle_wob < stock_wob,
        "oracle AF-C still-subject wobble ({oracle_wob:.2} rev/s) must beat stock ({stock_wob:.2})"
    );
}

#[test]
fn battery_power_modes_naive_drains_while_pan_gated_sleeps_at_zero_mw() {
    let cfg = WholeSystemConfig {
        split: DatasetSplit::Val,
        scene_source: manifest_source(),
        cameras: vec![RICOH_GR4, REF_COMPACT_CDAF],
        trials_per_scenario: 2, // includes trial_index=1 (WalkWhipPanCarry5s)
        seed: 77,
        domain_randomization: true,
        ambient_temp_c: 22.0,
        primary_power_mode: PowerMode::ZeroIdleReturnHome,
        power_modes: PowerMode::ALL.to_vec(),
        oracle_mask_granularities: vec![MaskGranularity::Fine16x16],
        threads: 4,
    };
    let report = run_whole_system_benchmark(&cfg).expect("battery bench");
    assert_eq!(report.total_safety_violations, 0);
    assert_eq!(report.total_slew_violations, 0);
    assert_eq!(report.total_preview_duty_violations, 0);
    assert_eq!(report.total_kinematic_oracle_undercuts, 0);

    let find = |cam: &str, pm: PowerMode| {
        &report
            .by_camera_and_power_mode
            .iter()
            .find(|r| r.camera_id == cam && r.power_mode == pm && r.arm_id == ARM_UPGRADED_DA1BBD41)
            .expect("row")
            .scorecard
    };

    let gr4_zero = find("ricoh_gr4", PowerMode::ZeroIdleReturnHome);
    let gr4_raise = find("ricoh_gr4", PowerMode::RaiseToShoot);
    let gr4_cont = find("ricoh_gr4", PowerMode::ContinuousTrack);
    let gr4_naive = find("ricoh_gr4", PowerMode::NaiveAlwaysOnPreview);

    assert_eq!(gr4_zero.walk_whip_pan_5s_mw, Some(0.0));
    assert_eq!(gr4_raise.walk_whip_pan_5s_mw, Some(0.0));
    assert_eq!(gr4_cont.walk_whip_pan_5s_mw, Some(0.0));
    assert!(
        gr4_naive.walk_whip_pan_5s_mw.unwrap_or(0.0) > 250.0,
        "naive walk/pan power too low: {:?}",
        gr4_naive.walk_whip_pan_5s_mw
    );
    assert!(
        gr4_zero.shots_lost_vs_cipa < 1.0,
        "zero-idle lost {} shots",
        gr4_zero.shots_lost_vs_cipa
    );
    assert!(
        gr4_raise.shots_lost_vs_cipa < 1.0,
        "raise-to-shoot lost {} shots",
        gr4_raise.shots_lost_vs_cipa
    );
    assert!(
        (22.0..=38.0).contains(&gr4_naive.shots_lost_vs_cipa),
        "naive always-on lost {} shots (expected ~25-35)",
        gr4_naive.shots_lost_vs_cipa
    );
    assert!(gr4_cont.max_preview_duty_pct <= 2.5 + 1e-4);
}

#[test]
fn deterministic_bit_exact_replay_single_vs_multi_thread() {
    let base = WholeSystemConfig {
        split: DatasetSplit::Val,
        scene_source: manifest_source(),
        cameras: vec![RICOH_GR4, REF_FF_DUALPIXEL],
        trials_per_scenario: 1,
        seed: 314_159,
        domain_randomization: true,
        ambient_temp_c: 22.0,
        primary_power_mode: PowerMode::ZeroIdleReturnHome,
        power_modes: vec![PowerMode::ZeroIdleReturnHome, PowerMode::RaiseToShoot],
        oracle_mask_granularities: vec![MaskGranularity::Fine16x16, MaskGranularity::Tile4x4],
        threads: 1,
    };
    let r1 = run_whole_system_benchmark(&base).expect("r1");
    let mut c4 = base;
    c4.threads = 4;
    let r4 = run_whole_system_benchmark(&c4).expect("r4");
    assert_eq!(
        serde_json::to_string_pretty(&r1).expect("j1"),
        serde_json::to_string_pretty(&r4).expect("j4")
    );
    assert_eq!(
        format_whole_system_markdown(&r1),
        format_whole_system_markdown(&r4)
    );
}

struct InstantSnapStub {
    roi: [f64; 4],
    snap_p: i32,
    max_pps: u16,
}

impl WholeSystemController for InstantSnapStub {
    fn id(&self) -> &str {
        "custom_snap_stub"
    }
    fn display_name(&self) -> &str {
        "Custom snap stub"
    }
    fn reset(&mut self, ctx: &WholeSystemContext) {
        self.roi = ctx.initial_roi_xyxy_norm;
        self.snap_p = ctx.snap_pulse();
        self.max_pps = ctx.profile.actuator().max_velocity_sps;
    }
    fn wants_preview_frame(&mut self, _gate: &IdleGateTick) -> bool {
        false
    }
    fn step(&mut self, _obs: &CausalFrameObs) -> ControllerAction {
        ControllerAction::simple(
            ActionKind::MoveAndFinish {
                via_pulse: None,
                target_pulse: self.snap_p,
                max_pps: self.max_pps,
                status: AfStatus::SnapFallback,
            },
            self.roi,
            0.0, // Runner must still enforce MIN_ACTIVE_CPU_MS floor.
        )
    }
}

#[test]
fn pluggable_custom_controller_and_long_mfd_no_imu_profile() {
    let mut tele = REF_FF_DUALPIXEL.without_imu();
    tele.id = ProfileStr::new("custom_tele_2m");
    tele.lens.min_focus_distance_mm = 2_000.0;
    tele.lens.macro_min_focus_distance_mm = 2_000.0;
    tele.validate().expect("valid custom tele");

    let bank = load_whole_system_scenes(&manifest_source(), DatasetSplit::Train).expect("train");
    let specs = build_whole_system_suite(&tele, &bank, PowerMode::ZeroIdleReturnHome, 1, 55)
        .expect("specs");
    let mut stub = InstantSnapStub {
        roi: [0.4, 0.4, 0.6, 0.6],
        snap_p: 0,
        max_pps: 1000,
    };
    let runner = WholeSystemRunner {
        domain_randomization: true,
        ambient_temp_c: -5.0, // exercises cold-temperature velocity derating
        noise_scale: 1.0,
    };
    let outs = runner
        .run_causal_suite(&tele, &specs, MaskGranularity::Tile4x4, &mut stub)
        .expect("run");
    assert_eq!(outs.len(), 24);
    for o in &outs {
        assert!(!o.is_oracle);
        assert!(!o.kinematic_oracle_undercut);
        assert_eq!(o.safety_violations, 0);
        assert_eq!(o.slew_violations, 0);
        assert!(o.energy.active_cpu_mj > 0.0, "CPU floor must be billed");
        assert_eq!(o.energy.idle_preview_total_mj, 0.0);
        assert!(o.coc_um.is_finite());
    }
}

#[test]
fn cli_whole_system_manifest_only_smoke_and_json_roundtrip() {
    let tmp = std::env::temp_dir().join(format!("gr_ws_cli_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("mkdir");
    let jpath = tmp.join("report.json");
    let mpath = tmp.join("report.md");
    let out = Command::new(env!("CARGO_BIN_EXE_gr-sim"))
        .args([
            "whole-system",
            "--camera",
            "ricoh_gr4",
            "--split",
            "val",
            "--data-dir",
            workspace_data_dir().to_str().expect("utf8"),
            "--manifest-only",
            "--trials-per-scenario",
            "1",
            "--primary-power-only",
            "--threads",
            "1",
            "--out-json",
            jpath.to_str().expect("utf8"),
            "--out-md",
            mpath.to_str().expect("utf8"),
        ])
        .output()
        .expect("run gr-sim");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed: WholeSystemReport =
        serde_json::from_str(&std::fs::read_to_string(&jpath).expect("read json")).expect("parse");
    assert_eq!(parsed.split, "val");
    assert_eq!(parsed.scene_source, "manifest_metadata");
    assert_eq!(parsed.holdout_files_touched, 0);
    assert!(std::fs::read_to_string(&mpath)
        .expect("read md")
        .contains("Whole-System Autofocus & Battery Scorecard"));
    let _ = std::fs::remove_dir_all(&tmp);
}
