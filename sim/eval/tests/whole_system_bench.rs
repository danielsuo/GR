//! Hermetic integration tests for `gr_sim_eval::whole_system` and `gr-sim whole-system`.

use gr_af_core::profiles::{self, REF_COMPACT_CDAF, REF_FF_DUALPIXEL, RICOH_GR4};
use gr_af_core::{AfStatus, MotorDir, ProfileStr};
use gr_sim_camera::whole_system::{
    CausalFrameObs, EnergyLedger, EnergyPhase, EpisodePhase, FrameRequest, IdleGateTick,
    MaskGranularity, ObstacleSpec, PowerMode, RoiMask, VideoSceneSpec, WholeSystemPlant,
    WholeSystemPlantConfig, ROI_CROP_SIDE,
};
use gr_sim_eval::whole_system::{
    build_whole_system_suite, format_whole_system_markdown, load_whole_system_scenes,
    run_whole_system_benchmark, ActionKind, ControllerAction, CooperativeWholeSystemController,
    GrmkTier, LoadedGrmkWeights, LoadedStop18kWeights, OracleMaskUpperBoundController,
    ScenarioFamily, SceneSource, ShootingMode, StockStyleAfController, WholeSystemConfig,
    WholeSystemContext, WholeSystemController, WholeSystemError, WholeSystemReport,
    WholeSystemRunner, ARM_COOP_GRMK_MED_16X16, ARM_COOP_GRMK_MED_4X4, ARM_COOP_GRMK_MED_8X8,
    ARM_COOP_GRMK_NANO_16X16, ARM_COOP_GRMK_SMALL_16X16, ARM_COOP_GRMK_SMALL_4X4,
    ARM_COOP_GRMK_SMALL_8X8, ARM_COOP_ZERO_WEIGHT_16X16, ARM_COOP_ZERO_WEIGHT_4X4,
    ARM_COOP_ZERO_WEIGHT_8X8, ARM_KINEMATIC_ORACLE, ARM_ORACLE_MASK_16X16, ARM_ORACLE_MASK_4X4,
    ARM_ORACLE_MASK_8X8, ARM_SERVO_134_ONLY, ARM_STOCK_PLUS_STAGE2, ARM_STOCK_PLUS_STAGE2_GRMK,
    ARM_STOCK_STYLE, ARM_UPGRADED_DA1BBD41,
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
        include_ablations: true,
        grmk_weights: Vec::new(),
        stop18k_weights: None,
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
            ARM_STOCK_STYLE
            | ARM_UPGRADED_DA1BBD41
            | ARM_SERVO_134_ONLY
            | ARM_STOCK_PLUS_STAGE2
            | ARM_COOP_ZERO_WEIGHT_16X16
            | ARM_COOP_ZERO_WEIGHT_8X8
            | ARM_COOP_ZERO_WEIGHT_4X4 => false,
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
        include_ablations: false,
        grmk_weights: Vec::new(),
        stop18k_weights: None,
        threads: 4,
    };
    let report = run_whole_system_benchmark(&cfg).expect("battery bench");
    assert_eq!(report.total_safety_violations, 0);
    assert_eq!(report.total_slew_violations, 0);
    assert_eq!(report.total_preview_duty_violations, 0);
    assert_eq!(report.total_kinematic_oracle_undercuts, 0);

    for arm in [ARM_UPGRADED_DA1BBD41, ARM_COOP_ZERO_WEIGHT_16X16] {
        let find = |cam: &str, pm: PowerMode| {
            &report
                .by_camera_and_power_mode
                .iter()
                .find(|r| r.camera_id == cam && r.power_mode == pm && r.arm_id == arm)
                .expect("row")
                .scorecard
        };

        let gr4_zero = find("ricoh_gr4", PowerMode::ZeroIdleReturnHome);
        let gr4_raise = find("ricoh_gr4", PowerMode::RaiseToShoot);
        let gr4_cont = find("ricoh_gr4", PowerMode::ContinuousTrack);
        let gr4_naive = find("ricoh_gr4", PowerMode::NaiveAlwaysOnPreview);

        assert_eq!(gr4_zero.walk_whip_pan_5s_mw, Some(0.0), "{arm}");
        assert_eq!(gr4_raise.walk_whip_pan_5s_mw, Some(0.0), "{arm}");
        assert_eq!(gr4_cont.walk_whip_pan_5s_mw, Some(0.0), "{arm}");
        assert!(
            gr4_naive.walk_whip_pan_5s_mw.unwrap_or(0.0) > 250.0,
            "{arm} naive walk/pan power too low: {:?}",
            gr4_naive.walk_whip_pan_5s_mw
        );
        assert!(
            gr4_zero.shots_lost_vs_cipa < 1.0,
            "{arm} zero-idle lost {} shots",
            gr4_zero.shots_lost_vs_cipa
        );
        assert!(
            gr4_raise.shots_lost_vs_cipa < 1.0,
            "{arm} raise-to-shoot lost {} shots",
            gr4_raise.shots_lost_vs_cipa
        );
        assert!(
            (22.0..=38.0).contains(&gr4_naive.shots_lost_vs_cipa),
            "{arm} naive always-on lost {} shots (expected ~25-35)",
            gr4_naive.shots_lost_vs_cipa
        );
        assert!(gr4_cont.max_preview_duty_pct <= 2.5 + 1e-4, "{arm}");
        assert!(
            gr4_cont.idle_preview_mj_per_photo < 0.30 * gr4_naive.idle_preview_mj_per_photo,
            "{arm} pan-gated continuous ({:.1} mJ) must stay far below naive ({:.1} mJ)",
            gr4_cont.idle_preview_mj_per_photo,
            gr4_naive.idle_preview_mj_per_photo
        );
    }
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
        include_ablations: true,
        grmk_weights: Vec::new(),
        stop18k_weights: None,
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

/// Regression: waking `wants_preview_frame(&gate) == true` and then returning `ActionKind::Sleep`
/// MUST still bill preview CPU time/energy (zero free preview tracking).
struct FreePreviewAttemptStub {
    roi: [f64; 4],
}

impl WholeSystemController for FreePreviewAttemptStub {
    fn id(&self) -> &str {
        "free_preview_attempt_stub"
    }
    fn display_name(&self) -> &str {
        "Free-preview attempt stub"
    }
    fn reset(&mut self, ctx: &WholeSystemContext) {
        self.roi = ctx.initial_roi_xyxy_norm;
    }
    fn wants_preview_frame(&mut self, _gate: &IdleGateTick) -> bool {
        true
    }
    fn step(&mut self, obs: &CausalFrameObs) -> ControllerAction {
        if obs.phase.is_preview() {
            // Shift ROI using preview frame while returning `Sleep` with `cpu_time_ms: 0.0`!
            let mut act = ControllerAction::sleep([0.40, 0.40, 0.60, 0.60]);
            act.cpu_time_ms = 0.0;
            act
        } else {
            ControllerAction::simple(ActionKind::Finish(AfStatus::Locked), self.roi, 0.2)
        }
    }
}

#[test]
fn preview_wake_returning_sleep_still_bills_unconditional_cpu_and_straddling_duty() {
    // 1. Unconditional preview CPU billing when `wants_preview_frame` returns true.
    let bank = load_whole_system_scenes(&manifest_source(), DatasetSplit::Train).expect("train");
    let specs =
        build_whole_system_suite(&RICOH_GR4, &bank, PowerMode::ContinuousTrack, 1, 20_261_226)
            .expect("suite");
    let spec = specs
        .iter()
        .find(|s| {
            s.scenario == ScenarioFamily::DaylightCenter
                && s.shooting_mode == ShootingMode::AfSingle
        })
        .expect("daylight afs");
    let runner = WholeSystemRunner {
        domain_randomization: false,
        ambient_temp_c: 22.0,
        noise_scale: 1.0,
    };
    let mut stub = FreePreviewAttemptStub {
        roi: [0.4, 0.4, 0.6, 0.6],
    };
    let out = runner
        .run_causal_trial(&RICOH_GR4, spec, MaskGranularity::Fine16x16, &mut stub)
        .expect("run");
    let prev_mj = out.energy.idle_preview_event_mj + out.energy.idle_preview_carry_mj;
    assert!(
        prev_mj > 1.0,
        "preview frame delivery must bill CPU energy even when returning Sleep (got {prev_mj:.6} mJ)"
    );

    // 2. Exact straddling-window `preview_duty_at`.
    let mut bt = EnergyLedger::default();
    // 200 ms move straddling `cutoff = 100.0` (interval `[0.0, 200.0]` at `now = 10_100.0`):
    // exact overlap inside `[100.0, 10_100.0]` is `100.0 ms` (`1.0%`), not `200.0 ms` or `0.0 ms`.
    bt.record_motor(EnergyPhase::PreviewEvent, 200.0, 200.0, 500.0);
    let duty = bt.preview_duty_at(10_100.0);
    assert!(
        (duty - 0.01).abs() < 1e-9,
        "expected exact 1.0% straddling duty, got {:.6}%",
        duty * 100.0
    );
    assert!(
        (bt.remaining_preview_motor_ms(10_100.0, 0.025) - 150.0).abs() < 1e-6,
        "expected 150.0 ms remaining in 2.5% window"
    );
}

#[test]
fn causal_roi_patch32_zero_semantic_layer_label_leakage() {
    // Two distinct semantic layers (`Subject` vs `Obstacle::GlassesRim`) given identical linear
    // RGB, identical gradient contrast, identical orientation (`hv_ratio = 0.90`), and identical
    // optical depth MUST produce byte-for-byte identical `roi_patch32_rgb8` (proving zero hidden
    // ground-truth layer tags enter `CausalFrameObs`).
    let bank = load_whole_system_scenes(&manifest_source(), DatasetSplit::Train).expect("train");
    let specs =
        build_whole_system_suite(&RICOH_GR4, &bank, PowerMode::ZeroIdleReturnHome, 1, 12_345)
            .expect("suite");
    let mut base_scene: VideoSceneSpec = specs[0].scene.clone();
    let shared_rgb = [0.34_f32, 0.29, 0.25];
    let shared_contrast = 0.75_f32;
    for i in 0..base_scene.subject_patch.rgb_linear.len() {
        base_scene.subject_patch.rgb_linear[i] = shared_rgb;
        base_scene.subject_patch.contrast[i] = shared_contrast;
        base_scene.subject_patch.hv_ratio[i] = 0.90;
        base_scene.subject_patch.clipped_frac[i] = 0.0;
    }
    base_scene.subject_contrast_mult = 1.0;
    base_scene.obstacle = ObstacleSpec::None;

    let mut with_same_depth_obs = base_scene.clone();
    with_same_depth_obs.obstacle = ObstacleSpec::GlassesRim {
        depth_m: base_scene.subject_dist_0_m,
        contrast_mult: 1.0,
        rgb_linear: shared_rgb,
    };

    let req = FrameRequest {
        phase: EpisodePhase::ActiveAf,
        roi_xyxy_norm: base_scene.subject_roi_0_norm,
        mask: RoiMask::full_box(),
        anchor_points: Vec::new(),
        coadd_frames: 1,
        advance_clock: true,
        s1_pressed: true,
        just_finished_closeup_shot: false,
        ms_since_last_shot: None,
        s2_pressed: false,
    };
    let mk_plant = || {
        WholeSystemPlant::new(WholeSystemPlantConfig {
            profile: RICOH_GR4,
            battery: None,
            granularity: MaskGranularity::Fine16x16,
            power_mode: PowerMode::ZeroIdleReturnHome,
            aperture_f: Some(2.8),
            ambient_temp_c: 22.0,
            domain_randomization: false,
            initial_optical_pulse: 80,
            initial_dir: MotorDir::Near,
            start_time_ms: 0.0,
            seed: 42,
            noise_scale: 0.0,
        })
    };
    let mut p_a = mk_plant();
    let mut p_b = mk_plant();
    let (obs_a, side_a) = p_a.capture_frame(&base_scene, &req);
    let (obs_b, side_b) = p_b.capture_frame(&with_same_depth_obs, &req);

    // Ground truth differs (`side_b` has obstacle cells excluded from `oracle_mask`), yet causal
    // `roi_patch32_rgb8` is byte-for-byte identical because physical properties & depth match!
    assert_ne!(side_a.subject_mask, side_b.subject_mask);
    assert_eq!(
        obs_a.roi_patch32_rgb8.len(),
        ROI_CROP_SIDE * ROI_CROP_SIDE * 3
    );
    assert_eq!(obs_a.roi_patch32_rgb8, obs_b.roi_patch32_rgb8);
}

/// Deterministic valid `GRMK v1` container builder using `gr_af_vision::tracker::write_grmk_header_and_crc`
/// (zero committed binary blobs; exercises the real `MaskEmbedHead::from_bytes` + NEON/scalar path).
fn build_hermetic_grmk_v1(spec: gr_af_vision::tracker::MaskEmbedSpec) -> Vec<u8> {
    let total = spec.container_bytes().expect("valid spec");
    let mut buf = vec![0u8; total];
    gr_af_vision::tracker::write_grmk_header_and_crc(&mut buf, spec).expect("header + crc32");
    buf
}

#[test]
fn four_stage_cooperative_ablation_and_grmk_tiers_end_to_end_and_fail_closed() {
    use gr_af_vision::tracker::MaskEmbedSpec;
    let tmp = std::env::temp_dir().join(format!("gr_ws_grmk_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("mkdir");

    let nano_bytes = build_hermetic_grmk_v1(MaskEmbedSpec {
        channels: 16,
        num_blocks: 2,
        num_experts: 1,
        residual: true,
        eye_score_thr_q16: 39_321,
    });
    let small_bytes = build_hermetic_grmk_v1(MaskEmbedSpec {
        channels: 32,
        num_blocks: 3,
        num_experts: 4,
        residual: true,
        eye_score_thr_q16: 39_321,
    });
    let med_bytes = build_hermetic_grmk_v1(MaskEmbedSpec {
        channels: 48,
        num_blocks: 4,
        num_experts: 4,
        residual: true,
        eye_score_thr_q16: 39_321,
    });
    // Also verify full production `SMALL_250K` and `MED_1_5M` containers load & stay <= 5 MiB SRAM.
    let full_small = LoadedGrmkWeights::from_bytes(
        GrmkTier::Small,
        build_hermetic_grmk_v1(MaskEmbedSpec::SMALL_250K),
    )
    .expect("SMALL_250K");
    let full_med = LoadedGrmkWeights::from_bytes(
        GrmkTier::Med,
        build_hermetic_grmk_v1(MaskEmbedSpec::MED_1_5M),
    )
    .expect("MED_1_5M");
    assert!(full_small.receipt.sram_bytes < full_med.receipt.sram_bytes);
    assert!(full_med.receipt.sram_bytes <= 5 * 1024 * 1024);

    // 1. Fail-closed validation on missing path, bad CRC-32, bad magic, and bad AFQW v1 blob.
    assert!(LoadedGrmkWeights::load_file(GrmkTier::Nano, &tmp.join("missing.grmk")).is_err());
    let mut corrupt = nano_bytes.clone();
    *corrupt.last_mut().expect("non-empty") ^= 0x5A;
    assert!(LoadedGrmkWeights::from_bytes(GrmkTier::Nano, corrupt).is_err());
    let mut bad_magic = nano_bytes.clone();
    bad_magic[0] = b'X';
    assert!(LoadedGrmkWeights::from_bytes(GrmkTier::Nano, bad_magic).is_err());
    assert!(LoadedStop18kWeights::from_bytes(vec![0u8; 128]).is_err());

    // 2. Valid 3-tier `GRMK v1` load + SRAM <= 5 MiB + zero-weight `CooperativeWholeSystemController`.
    let nano = LoadedGrmkWeights::from_bytes(GrmkTier::Nano, nano_bytes.clone()).expect("nano");
    let small = LoadedGrmkWeights::from_bytes(GrmkTier::Small, small_bytes).expect("small");
    let med = LoadedGrmkWeights::from_bytes(GrmkTier::Med, med_bytes).expect("med");
    assert!(nano.receipt.sram_bytes < small.receipt.sram_bytes);
    assert!(small.receipt.sram_bytes <= 5 * 1024 * 1024);
    assert!(med.receipt.sram_bytes <= 5 * 1024 * 1024);

    // 3. `--split holdout` still fails closed BEFORE touching anything even with `grmk_weights` set!
    let holdout_cfg = WholeSystemConfig {
        split: DatasetSplit::LockedHoldout,
        scene_source: SceneSource::RealRgbdCache {
            data_dir: PathBuf::from("/nonexistent/sealed_holdout"),
        },
        grmk_weights: vec![nano.clone()],
        ..WholeSystemConfig::default()
    };
    assert!(matches!(
        run_whole_system_benchmark(&holdout_cfg),
        Err(WholeSystemError::HoldoutForbidden)
    ));
    let nano_path = tmp.join("nano.grmk");
    std::fs::write(&nano_path, &nano_bytes).expect("write nano");
    let cli_holdout = Command::new(env!("CARGO_BIN_EXE_gr-sim"))
        .args([
            "whole-system",
            "--split",
            "holdout",
            "--data-dir",
            "/nonexistent/sealed_holdout",
            "--grmk-nano",
            nano_path.to_str().expect("utf8"),
        ])
        .output()
        .expect("run gr-sim holdout");
    assert!(!cli_holdout.status.success());
    assert!(String::from_utf8_lossy(&cli_holdout.stderr).contains("HoldoutForbidden"));

    // 4. Full 2x2 causal ablation + all 3 GRMK v1 tiers + 16x16/8x8/4x4 granularity sweep on Train:
    //    zero violations, strict `is_oracle == false` on all 15 causal arms, positive CPU billing,
    //    100% EV -6 honest abstain, and 4-stage AF decisively outperforms Stock-Style AF!
    let cfg = WholeSystemConfig {
        split: DatasetSplit::Train,
        scene_source: manifest_source(),
        cameras: vec![RICOH_GR4, REF_COMPACT_CDAF],
        trials_per_scenario: 4,
        seed: 20_261_226,
        domain_randomization: true,
        ambient_temp_c: 22.0,
        primary_power_mode: PowerMode::ZeroIdleReturnHome,
        power_modes: vec![PowerMode::ZeroIdleReturnHome],
        oracle_mask_granularities: MaskGranularity::ALL.to_vec(),
        include_ablations: true,
        grmk_weights: vec![nano, small, med],
        stop18k_weights: None,
        threads: 4,
    };
    let rep = run_whole_system_benchmark(&cfg).expect("4-stage train bench");
    assert_eq!(rep.holdout_files_touched, 0);
    assert_eq!(rep.total_safety_violations, 0);
    assert_eq!(rep.total_slew_violations, 0);
    assert_eq!(rep.total_preview_duty_violations, 0);
    assert_eq!(rep.total_kinematic_oracle_undercuts, 0);
    assert_eq!(rep.grmk_weight_receipts.len(), 3);

    for causal_id in [
        ARM_STOCK_STYLE,
        ARM_UPGRADED_DA1BBD41,
        ARM_SERVO_134_ONLY,
        ARM_STOCK_PLUS_STAGE2,
        ARM_STOCK_PLUS_STAGE2_GRMK,
        ARM_COOP_ZERO_WEIGHT_16X16,
        ARM_COOP_ZERO_WEIGHT_8X8,
        ARM_COOP_ZERO_WEIGHT_4X4,
        ARM_COOP_GRMK_NANO_16X16,
        ARM_COOP_GRMK_SMALL_16X16,
        ARM_COOP_GRMK_SMALL_8X8,
        ARM_COOP_GRMK_SMALL_4X4,
        ARM_COOP_GRMK_MED_16X16,
        ARM_COOP_GRMK_MED_8X8,
        ARM_COOP_GRMK_MED_4X4,
    ] {
        let row = rep
            .overall_by_arm
            .iter()
            .find(|r| r.arm_id == causal_id)
            .unwrap_or_else(|| panic!("missing arm {causal_id}"));
        assert!(!row.is_oracle, "{causal_id} must be strictly causal");
        assert!(
            row.scorecard.active_cpu_mj_per_photo > 0.0,
            "{causal_id} must bill active CPU energy"
        );
    }

    let get_sc = |id: &str| {
        &rep.overall_by_arm
            .iter()
            .find(|r| r.arm_id == id)
            .expect(id)
            .scorecard
    };
    let stock = get_sc(ARM_STOCK_STYLE);
    let coop0 = get_sc(ARM_COOP_ZERO_WEIGHT_16X16);
    let nano_sc = get_sc(ARM_COOP_GRMK_NANO_16X16);
    let small_sc = get_sc(ARM_COOP_GRMK_SMALL_16X16);
    let med_sc = get_sc(ARM_COOP_GRMK_MED_16X16);
    let kin = get_sc(ARM_KINEMATIC_ORACLE);

    assert!(
        coop0.sharp_per_100 > stock.sharp_per_100 + 8.0,
        "4-stage 0 KB ({:.1}) must decisively beat stock ({:.1})",
        coop0.sharp_per_100,
        stock.sharp_per_100
    );
    assert!(
        coop0.false_green_beeps_per_100 < stock.false_green_beeps_per_100,
        "4-stage 0 KB false beeps ({:.1}) must beat stock ({:.1})",
        coop0.false_green_beeps_per_100,
        stock.false_green_beeps_per_100
    );
    assert_eq!(coop0.honest_abstain_per_100, Some(100.0));
    assert_eq!(coop0.failed_per_100, 0.0);
    assert!(coop0.sharp_per_100 <= kin.sharp_per_100 + 1e-9);
    // Larger GRMK v1 models perform more MACs -> higher active CPU energy billed causally.
    assert!(
        nano_sc.active_cpu_mj_per_photo < small_sc.active_cpu_mj_per_photo
            && small_sc.active_cpu_mj_per_photo < med_sc.active_cpu_mj_per_photo,
        "GRMK CPU billing must scale with active MACs: nano={:.3} small={:.3} med={:.3} mJ",
        nano_sc.active_cpu_mj_per_photo,
        small_sc.active_cpu_mj_per_photo,
        med_sc.active_cpu_mj_per_photo
    );

    // Direct public constructor sanity check.
    let ctrl = CooperativeWholeSystemController::new(
        gr_sim_eval::whole_system::CooperativeVariant::ZeroWeightClassicalPersonHead(
            MaskGranularity::Fine16x16,
        ),
    );
    assert_eq!(ctrl.id(), ARM_COOP_ZERO_WEIGHT_16X16);

    // Plain-English Markdown remains 100% acronym-soup-free even with GRMK tiers active.
    let md = format_whole_system_markdown(&rep);
    for forbidden in ["PDAF", "CoC", "DoF", "PKR", "POMDP", "ZNCC"] {
        assert!(!md.contains(forbidden), "Markdown contains {forbidden}");
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

/// Heavy-compute preview controller (`cpu_time_ms = 40.0 ms > frame_dt_ms = 16.67 ms`) firing once
/// in preview, verifying that preview CPU spill beyond one live-view frame is billed in full
/// without truncating at `frame_dt_ms` and without perturbing `t_s1 = 0.0`.
struct HeavyPreviewTickStub {
    roi: [f64; 4],
    woke_once: bool,
    cpu_ms: f64,
    first_active_ms: Option<f64>,
}

impl WholeSystemController for HeavyPreviewTickStub {
    fn id(&self) -> &str {
        "heavy_preview_tick_stub"
    }
    fn display_name(&self) -> &str {
        "Heavy preview tick stub"
    }
    fn reset(&mut self, ctx: &WholeSystemContext) {
        self.roi = ctx.initial_roi_xyxy_norm;
        self.woke_once = false;
        self.first_active_ms = None;
    }
    fn wants_preview_frame(&mut self, gate: &IdleGateTick) -> bool {
        if !self.woke_once && gate.phase == gr_sim_camera::whole_system::EpisodePhase::PreviewEvent
        {
            self.woke_once = true;
            true
        } else {
            false
        }
    }
    fn step(&mut self, obs: &CausalFrameObs) -> ControllerAction {
        if obs.phase.is_preview() {
            let ms = self.cpu_ms;
            self.cpu_ms = 0.0;
            ControllerAction::simple(ActionKind::Sleep, self.roi, ms)
        } else {
            if self.first_active_ms.is_none() {
                self.first_active_ms = Some(obs.delivery_ms);
            }
            ControllerAction::simple(ActionKind::Finish(AfStatus::Locked), self.roi, 0.2)
        }
    }
}

#[test]
fn preview_cpu_overrun_bills_full_energy_and_stopped_down_short_stroke_never_panics() {
    let bank = load_whole_system_scenes(&manifest_source(), DatasetSplit::Train).expect("train");
    let runner = WholeSystemRunner {
        domain_randomization: false,
        ambient_temp_c: 22.0,
        noise_scale: 1.0,
    };

    // 1. Preview `cpu_time_ms > frame_dt_ms` MUST bill 100% of `(40.0 - 10.0) = 30.0 ms` extra
    //    compute energy (`30 ms * 380 mW * 1e-3 = 11.40 mJ` on GR IV), not clamp at `frame_dt_ms`.
    //    Also verify preview average power stays finite & bounded (`<= sensor+isp+active_power_mw`).
    let specs = build_whole_system_suite(&RICOH_GR4, &bank, PowerMode::RaiseToShoot, 1, 20_261_226)
        .expect("suite");
    let pv_spec = specs
        .iter()
        .find(|s| {
            s.scenario == ScenarioFamily::DaylightCenter
                && s.shooting_mode == ShootingMode::AfSingle
        })
        .expect("daylight afs");
    let mut light = HeavyPreviewTickStub {
        roi: [0.4, 0.4, 0.6, 0.6],
        woke_once: false,
        cpu_ms: 10.0,
        first_active_ms: None,
    };
    let mut heavy = HeavyPreviewTickStub {
        roi: [0.4, 0.4, 0.6, 0.6],
        woke_once: false,
        cpu_ms: 40.0,
        first_active_ms: None,
    };
    let out_light = runner
        .run_causal_trial(&RICOH_GR4, pv_spec, MaskGranularity::Fine16x16, &mut light)
        .expect("light");
    let out_heavy = runner
        .run_causal_trial(&RICOH_GR4, pv_spec, MaskGranularity::Fine16x16, &mut heavy)
        .expect("heavy");
    let expected_extra_cpu_mj = 30.0 * RICOH_GR4.compute().active_power_mw * 1e-3;
    let actual_delta_mj =
        out_heavy.energy.idle_preview_event_mj - out_light.energy.idle_preview_event_mj;
    assert!(
        (actual_delta_mj - expected_extra_cpu_mj).abs() < 1e-6,
        "preview CPU overrun must bill exact {expected_extra_cpu_mj:.4} mJ extra, got {actual_delta_mj:.4} mJ"
    );
    // And total real-shot energy increases by the exact same `11.4000 mJ`.
    assert!(
        ((out_heavy.energy.total_af_energy_mj - out_light.energy.total_af_energy_mj)
            - expected_extra_cpu_mj)
            .abs()
            < 1e-6
    );
    // Active AF starts at exact `t_s1 = 0.0` (first frame delivered after one active readout).
    assert_eq!(light.first_active_ms, heavy.first_active_ms);

    // 2. Also test boundary overrun (`cpu_time_ms = 2_500.0 ms`, exceeding remaining `seg_end_ms`):
    //    bills exact `(2_500.0 - 10.0) = 2_490.0 ms` extra compute AND preserves exact `t_s1 = 0.0`.
    let mut boundary = HeavyPreviewTickStub {
        roi: [0.4, 0.4, 0.6, 0.6],
        woke_once: false,
        cpu_ms: 2_500.0,
        first_active_ms: None,
    };
    let out_bnd = runner
        .run_causal_trial(
            &RICOH_GR4,
            pv_spec,
            MaskGranularity::Fine16x16,
            &mut boundary,
        )
        .expect("boundary");
    let bnd_delta = out_bnd.energy.idle_preview_event_mj - out_light.energy.idle_preview_event_mj;
    let exp_bnd = 2_490.0 * RICOH_GR4.compute().active_power_mw * 1e-3;
    assert!(
        (bnd_delta - exp_bnd).abs() < 1e-6,
        "boundary spill must bill exact {exp_bnd:.4} mJ extra, got {bnd_delta:.4} mJ"
    );
    assert_eq!(light.first_active_ms, boundary.first_active_ms);

    // 3. Stopped-down short-stroke cameras (`FUJI_XT30III_XC15_45` stopped to `f/16`,
    //    `FUJI_XT30III` stopped to `f/16`, and an ultra-short-stroke `< 100 um` profile where
    //    `0.075 * stroke < 10.0` and `1.6 * hdof_std > 0.14 * stroke`) must run all 8 scenario
    //    families (including dim/night and CDAF-only) cleanly with zero `f64::clamp` panics.
    let mut xc_f16 = gr_af_core::profiles::FUJI_XT30III_XC15_45;
    xc_f16.lens.min_f_number = 16.0;
    let mut xt_f16 = gr_af_core::profiles::FUJI_XT30III;
    xt_f16.lens.min_f_number = 16.0;
    let mut ultra_short = gr_af_core::profiles::REF_COMPACT_CDAF;
    ultra_short.lens.focal_length_mm = 6.0; // `normal_stroke_um` ~ 90 um (< 140 um)
    ultra_short.lens.min_f_number = 11.0;

    let mut ctrl = CooperativeWholeSystemController::new(
        gr_sim_eval::whole_system::CooperativeVariant::ZeroWeightClassicalPersonHead(
            MaskGranularity::Fine16x16,
        ),
    );
    for prof in [xc_f16, xt_f16, ultra_short] {
        let p_specs =
            build_whole_system_suite(&prof, &bank, PowerMode::ZeroIdleReturnHome, 1, 20_261_226)
                .expect("stopped-down suite");
        let outs = runner
            .run_causal_suite(&prof, &p_specs, MaskGranularity::Fine16x16, &mut ctrl)
            .expect("stopped-down run");
        assert_eq!(outs.len(), 24);
        for o in &outs {
            assert_eq!(o.safety_violations, 0);
            assert_eq!(o.slew_violations, 0);
        }
    }
}
