//! Deterministic unit and integration tests for `gr-sim tracking-bench`:
//! - Closed-form ground-truth `id_ms <= settle_ms`, `held_pct`, `visible_held_pct`,
//!   `occluded_held_pct` (behind solid pillar AND behind closer crossing person),
//!   `sharp_pct`, `drops`, `swaps`, `re_id_ms <= re_settle_ms == relock_ms`,
//!   `unresolved_losses`, `stop_overshoot_um`, `tap_drift_px_p95`, and
//!   `flat_false_lock` / `flat_honest_refusal` / `visible_hunt`.
//! - Bit-exact determinism across repeated runs and thread counts, strict
//!   `train`/`val`/`holdout` seed and asset disjointness, and fail-closed
//!   `--split holdout` refusal without `--unlock-holdout` (`holdout_files_touched == 0`).
//! - All 11 cameras x all 12 scenarios (`0` safety/invariant violations,
//!   `whole_system > stock_baseline`, honest headroom to `oracle_ceiling`),
//!   live `GRMK v1` Stage-2 execution, and `--compare` `KEEP`/`DISCARD` gating.

use gr_af_core::stock_repro::{
    FujiAfcCustomSet, StockProvenance, PANASONIC_NOTCH_HI_PPS, PANASONIC_NOTCH_LO_PPS,
};
use gr_af_core::{
    profiles, AfCommand, AfStatus, CdafSample, ContrastCellObs, MotorDir, PdafZoneSample,
    PhaseCellObs, MAX_CROSS_ZONE_ANCHORS,
};
use gr_af_vision::tracker::{write_grmk_header_and_crc, MaskEmbedSpec, TapRegime};
use gr_sim_camera::whole_system::VideoSceneSpec;
use gr_sim_eval::tracking_bench::{
    build_episode_specs, compare_reports, compute_composite, compute_z_buffered_visible_frac,
    derive_trial_seed, dynamic_frame_count, ext_um_to_dist_m, format_comparison_table,
    format_tracking_markdown, format_tracking_summary_table, fuji_afc_set_from_index,
    load_report_json, load_tracking_scene_bank, native_af_readout_hz, quantile_imputed_capped,
    resolve_tracking_cameras, resolve_tracking_cameras_with_profiles, run_tracking_benchmark,
    run_tracking_benchmark_with_custom, save_report_json, score_episode_trace,
    stock_descriptor_for_profile, AxialShiftPolicy, CausalRoiRequest, CausalTrackingObs,
    CausalVisionObs, CompositeWeights, CrossoverSelectMode, CustomArmFactory, DistractorKind,
    EpisodeMeta, FlatTrapKind, FrameTraceRecord, GateVerdict, GtDistractor, GtFrame, GtStopEvent,
    HillclimbGatePolicy, ObsFrame, StockAfFamily, StockObsAudit, StockReproTrackingController,
    TrackingAction, TrackingArmInfo, TrackingBenchConfig, TrackingBenchError, TrackingBenchReport,
    TrackingController, TrackingEpisodeCtx, TrackingScenario, TrackingSceneSource, TrackingSuite,
    ARM_MODULAR_SERVO_ONLY, ARM_MODULAR_TRACKER_ONLY, ARM_ORACLE_CEILING, ARM_STOCK_BASELINE,
    ARM_STOCK_REPRO, ARM_WHOLE_SYSTEM, ARM_WHOLE_SYSTEM_GRMK_NANO, EVAL_REF_WIDTH_PX,
    ID_P50_CAP_MS, LV_HEIGHT, LV_RGB_BYTES, LV_WIDTH, MAX_THERMAL_DUTY_PCT, RELOCK_P50_CAP_MS,
    SETTLE_P50_CAP_MS, SETTLE_P95_CAP_MS, TAP_SHOOTING_MODES, VIS_OCCLUDED_THRESH,
};
use gr_sim_eval::whole_system::{GrmkTier, LoadedGrmkWeights, ShootingMode};
use gr_sim_world::DatasetSplit;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn manifest_offline_source() -> TrackingSceneSource {
    TrackingSceneSource::ManifestOffline {
        manifest_path: workspace_root().join("data/manifest.json"),
    }
}

fn base_meta(scenario: TrackingScenario, mode: ShootingMode, duration_s: f64) -> EpisodeMeta {
    EpisodeMeta {
        arm_id: "test_arm".to_string(),
        is_oracle: false,
        camera_id: "ricoh_gr4".to_string(),
        scenario,
        shooting_mode: mode,
        crossover_mode: None,
        flat_trap: None,
        scene_asset_id: "synthetic_closed_form".to_string(),
        trial_index: 0,
        seed: 42,
        std_half_dof_um: 30.0,
        crit_half_dof_um: 14.0,
        stroke_um: 1_200.0,
        native_readout_hz: 60.0,
        episode_duration_s: duration_s,
        active_cpu_mj: 4.0,
        active_motor_mj: 8.0,
        axial_coil_mj: 0.0,
        preview_mj: 0.5,
        max_preview_duty_pct: 1.2,
        max_thermal_duty_pct: 18.0,
        safety_violations: 0,
        slew_violations: 0,
        duty_violations: 0,
        thermal_violations: 0,
    }
}

fn base_gt(target_box: [f64; 4], z_m: f64, z_ext_um: f64, visible_frac: f64) -> GtFrame {
    GtFrame {
        segment_id: 0,
        in_frame: true,
        focusable: true,
        target_box,
        target_eye_box: None,
        target_body_box: None,
        z_gt_m: z_m,
        z_gt_ext_um: z_ext_um,
        visible_frac,
        distractors: [None, None, None],
        tap_anchor_xy: None,
        stop_event: None,
    }
}

fn base_obs(
    t_delivery_ms: f64,
    roi_box: [f64; 4],
    z_lens_opt_um: f64,
    z_actual_m: f64,
    settled: bool,
) -> ObsFrame {
    ObsFrame {
        t_delivery_ms,
        vision_id_cpu_ms: 2.5,
        dt_ms: 20.0,
        t_phys_arrival_ms: t_delivery_ms + 8.0,
        has_active_roi: true,
        target_identified: true,
        roi_box,
        z_lens_opt_um,
        z_axial_shift_um: 0.0,
        z_actual_m,
        physically_settled: settled,
        reported_status: if settled {
            Some(AfStatus::Locked)
        } else {
            None
        },
    }
}

#[test]
fn closed_form_split_id_settle_and_zero_drop_coherence() {
    let tbox = [0.40, 0.30, 0.56, 0.50];
    let mut trace = Vec::new();
    for k in 0..10usize {
        let t_del = (k as f64 + 1.0) * 20.0;
        let gt = base_gt(tbox, 2.0, 400.0, 1.0);
        // Frame 0: searching; Frame 1: valid target ID (t_id = 42.5 ms), lens still slewing;
        // Frame 2: motor in-dof but not physically settled yet; Frame 3..=9: physically settled
        // (t_settle = 80.0 + 11.5 = 91.5 ms, with axial sensor shift closing residual error).
        let obs = match k {
            0 => ObsFrame {
                has_active_roi: false,
                target_identified: false,
                roi_box: [0.05, 0.05, 0.15, 0.15],
                ..base_obs(t_del, tbox, 100.0, 6.0, false)
            },
            1 => base_obs(t_del, tbox, 210.0, 3.8, false),
            2 => base_obs(t_del, tbox, 392.0, 2.04, false),
            3 => ObsFrame {
                t_phys_arrival_ms: t_del + 11.5,
                z_lens_opt_um: 365.0,
                z_axial_shift_um: 35.0,
                ..base_obs(t_del, tbox, 365.0, 2.0, true)
            },
            _ => base_obs(t_del, tbox, 400.0, 2.0, true),
        };
        trace.push(FrameTraceRecord { gt, obs });
    }

    let score = score_episode_trace(
        base_meta(
            TrackingScenario::ErraticSprintAndStop,
            ShootingMode::AfContinuous,
            0.20,
        ),
        &trace,
    );
    score.check_invariants().expect("coherent invariants");

    let id = score.id_ms.expect("target identified on frame 1");
    let settle = score.settle_ms.expect("physically settled on frame 3");
    assert!((id - 42.5).abs() < 1e-9, "expected id_ms=42.5, got {id}");
    assert!(
        (settle - 91.5).abs() < 1e-9,
        "expected settle_ms=91.5 (waiting for physical+axial settle), got {settle}"
    );
    assert!(id > 0.0 && id <= settle);

    // Post-acquisition frames: k = 1..=9 (9 visible frames, 0 occluded; all 9 held;
    // frames 2..=9 are inside ±30 um std DoF => 8/9 sharp).
    assert_eq!(score.eval_frames, 9);
    assert_eq!(score.visible_frames, 9);
    assert_eq!(score.occluded_frames, 0);
    assert!((score.held_pct - 100.0).abs() < 1e-9);
    assert_eq!(score.visible_held_pct, Some(100.0));
    assert_eq!(score.occluded_held_pct, None);
    assert!((score.sharp_pct - (800.0 / 9.0)).abs() < 1e-9);

    // Strict coherence: zero drops and zero swaps implies zero relock events and zero unresolved.
    assert_eq!(score.drops, 0);
    assert_eq!(score.swaps, 0);
    assert_eq!(score.unresolved_losses, 0);
    assert!(score.relock_events.is_empty());
}

#[test]
fn closed_form_pillar_and_crossing_person_occlusion_relock_swaps_and_unresolved() {
    let tbox = [0.44, 0.32, 0.56, 0.52];
    let pillar = GtDistractor {
        kind: DistractorKind::ForegroundObstacle,
        box_xyxy: [0.42, 0.0, 0.58, 1.0],
        body_box: None,
        z_m: 1.0,
        z_ext_um: 820.0,
        opacity: 1.0,
    };
    let closer_person = GtDistractor {
        kind: DistractorKind::OtherPerson,
        box_xyxy: [0.43, 0.31, 0.57, 0.53],
        body_box: Some([0.40, 0.31, 0.60, 0.86]),
        z_m: 1.4,
        z_ext_um: 610.0,
        opacity: 1.0,
    };
    let farther_person = GtDistractor {
        z_m: 4.2,
        z_ext_um: 200.0,
        ..closer_person
    };

    // Exact z-buffered visibility: occluded by both solid pillar (z=1.0 < 2.4) and closer
    // crossing person (z=1.4 < 2.4), NOT occluded by farther crossing person (z=4.2 > 2.4).
    let vis_pillar = compute_z_buffered_visible_frac(tbox, 2.4, &[Some(pillar), None, None]);
    let vis_closer = compute_z_buffered_visible_frac(tbox, 2.4, &[Some(closer_person), None, None]);
    let vis_farther =
        compute_z_buffered_visible_frac(tbox, 2.4, &[Some(farther_person), None, None]);
    assert!(vis_pillar < 1e-6);
    assert!(vis_closer < 1e-6);
    assert!(vis_farther > VIS_OCCLUDED_THRESH && (vis_farther - 1.0).abs() < 1e-9);

    // Build a 16-frame episode with TWO distinct occlusion events:
    //   k=0..=2:   visible (3 frames)
    //   k=3..=5:   behind solid pillar (3 occluded frames)
    //   k=6..=8:   visible (3 frames)
    //   k=9..=11:  behind closer crossing person (3 occluded frames)
    //   k=12..=15: visible (4 frames)
    let make_gt_seq = || -> Vec<GtFrame> {
        (0..16usize)
            .map(|k| {
                if (3..=5).contains(&k) {
                    let mut g = base_gt(tbox, 2.4, 340.0, vis_pillar);
                    g.distractors[0] = Some(pillar);
                    g
                } else if (9..=11).contains(&k) {
                    let mut g = base_gt(tbox, 2.4, 340.0, vis_closer);
                    g.distractors[0] = Some(closer_person);
                    g
                } else if k == 12 {
                    // Crossing person has moved off the target (`visible_frac = 1.0`) but remains in frame.
                    let mut g = base_gt(tbox, 2.4, 340.0, 1.0);
                    g.distractors[0] = Some(GtDistractor {
                        box_xyxy: [0.64, 0.31, 0.78, 0.53],
                        body_box: Some([0.61, 0.31, 0.81, 0.86]),
                        ..closer_person
                    });
                    g
                } else {
                    base_gt(tbox, 2.4, 340.0, 1.0)
                }
            })
            .collect()
    };
    let gts = make_gt_seq();

    // Case A: Perfect coast through BOTH the pillar AND the closer crossing person -> 100% occluded held.
    let coast_trace: Vec<FrameTraceRecord> = gts
        .iter()
        .enumerate()
        .map(|(k, &gt)| {
            let t = (k as f64 + 1.0) * 25.0;
            FrameTraceRecord {
                gt,
                obs: base_obs(t, tbox, 340.0, 2.4, true),
            }
        })
        .collect();
    let s_coast = score_episode_trace(
        base_meta(
            TrackingScenario::PillarAndCrowdCrossover,
            ShootingMode::AfContinuous,
            0.40,
        ),
        &coast_trace,
    );
    s_coast.check_invariants().expect("coast invariants");
    assert_eq!(s_coast.visible_frames, 10);
    assert_eq!(s_coast.occluded_frames, 6);
    assert_eq!(s_coast.visible_held_pct, Some(100.0));
    assert_eq!(s_coast.occluded_held_pct, Some(100.0));
    assert!((s_coast.held_pct - 100.0).abs() < 1e-9);
    assert!((s_coast.sharp_pct - 100.0).abs() < 1e-9);
    assert_eq!(s_coast.drops, 0);
    assert_eq!(s_coast.swaps, 0);
    assert!(s_coast.relock_events.is_empty());

    // Case B: Drops behind opaque pillar (k=3..=5, stays lost on re-emergence k=6 at t=175 ms,
    // spatially re-IDs on k=7 at t_id=202.5 ms -> re_id_ms=27.5 ms, physically settles on k=8
    // at t_phys=234.0 ms -> re_settle_ms=relock_ms=59.0 ms), THEN hijacks onto the closer
    // crossing person's depth (z=610 um, 1.4 m) on k=9..=12 and recovers on k=13 (t_reemerge=325 ms).
    let loss_trace: Vec<FrameTraceRecord> = gts
        .iter()
        .enumerate()
        .map(|(k, &gt)| {
            let t = (k as f64 + 1.0) * 25.0;
            let obs = match k {
                3..=6 => ObsFrame {
                    has_active_roi: false,
                    target_identified: false,
                    roi_box: [0.05, 0.05, 0.17, 0.17],
                    ..base_obs(t, tbox, 340.0, 2.4, true)
                },
                7 => base_obs(t, tbox, 260.0, 3.1, false),
                8 => ObsFrame {
                    t_phys_arrival_ms: t + 9.0,
                    ..base_obs(t, tbox, 340.0, 2.4, true)
                },
                9..=11 => base_obs(t, closer_person.box_xyxy, 610.0, 1.4, true),
                12 => base_obs(t, [0.64, 0.31, 0.78, 0.53], 610.0, 1.4, true),
                13 => ObsFrame {
                    t_phys_arrival_ms: t + 10.0,
                    ..base_obs(t, tbox, 340.0, 2.4, true)
                },
                _ => base_obs(t, tbox, 340.0, 2.4, true),
            };
            FrameTraceRecord { gt, obs }
        })
        .collect();
    let s_loss = score_episode_trace(
        base_meta(
            TrackingScenario::PillarAndCrowdCrossover,
            ShootingMode::AfContinuous,
            0.40,
        ),
        &loss_trace,
    );
    s_loss.check_invariants().expect("loss+swap invariants");
    assert_eq!(s_loss.occluded_held_pct, Some(0.0));
    assert_eq!(s_loss.visible_held_pct, Some(80.0));
    assert!((s_loss.held_pct - 50.0).abs() < 1e-9);
    assert_eq!(s_loss.drops, 2);
    assert_eq!(
        s_loss.swaps, 1,
        "second loss hijacked crossing person depth"
    );
    assert_eq!(s_loss.unresolved_losses, 0);
    assert_eq!(s_loss.relock_events.len(), 2);

    let r0 = s_loss.relock_events[0];
    assert!(r0.lost_while_occluded && !r0.was_swap);
    assert!(
        (r0.t_clock_start_ms - 175.0).abs() < 1e-9,
        "clock starts at re-emergence t=175 ms"
    );
    assert!((r0.re_id_ms - 27.5).abs() < 1e-9);
    assert!((r0.re_settle_ms - 59.0).abs() < 1e-9);
    assert!((r0.relock_ms - r0.re_settle_ms).abs() < 1e-9);
    assert!(r0.re_id_ms <= r0.re_settle_ms);

    let r1 = s_loss.relock_events[1];
    assert!(r1.lost_while_occluded && r1.was_swap);
    assert!((r1.t_clock_start_ms - 325.0).abs() < 1e-9);
    assert!((r1.re_id_ms - 27.5).abs() < 1e-9);
    assert!((r1.re_settle_ms - 35.0).abs() < 1e-9);

    // Case C (Anti-gaming): Dropping on k=3 and NEVER recovering records `unresolved_losses == 1`
    // and scores strictly worse on composite than recovering in Case B.
    let unres_trace: Vec<FrameTraceRecord> = gts
        .iter()
        .enumerate()
        .map(|(k, &gt)| {
            let t = (k as f64 + 1.0) * 25.0;
            let obs = if k < 3 {
                base_obs(t, tbox, 340.0, 2.4, true)
            } else {
                ObsFrame {
                    has_active_roi: false,
                    target_identified: false,
                    roi_box: [0.02, 0.02, 0.14, 0.14],
                    ..base_obs(t, tbox, 340.0, 2.4, true)
                }
            };
            FrameTraceRecord { gt, obs }
        })
        .collect();
    let s_unres = score_episode_trace(
        base_meta(
            TrackingScenario::PillarAndCrowdCrossover,
            ShootingMode::AfContinuous,
            0.40,
        ),
        &unres_trace,
    );
    s_unres.check_invariants().expect("unresolved invariants");
    assert_eq!(s_unres.drops, 1);
    assert_eq!(s_unres.unresolved_losses, 1);
    assert!(s_unres.relock_events.is_empty());

    // Build minimal scorecard comparison proving unresolved permanent drop is penalized below recovery.
    let cfg = TrackingBenchConfig {
        cameras: vec![profiles::RICOH_GR4],
        scene_source: TrackingSceneSource::PureOffline,
        scenarios: vec![TrackingScenario::TapMidground],
        trials_per_scenario: 1,
        include_oracle: false,
        threads: 1,
        ..TrackingBenchConfig::default()
    };
    let rep = run_tracking_benchmark(&cfg).expect("single episode");
    let mut sc_recovered = rep.arms[0].overall.clone();
    sc_recovered.sharp_pct = s_loss.sharp_pct;
    sc_recovered.held_pct = s_loss.held_pct;
    sc_recovered.occluded_held_pct = s_loss.occluded_held_pct;
    sc_recovered.relock_ms_p50 = Some(59.0);
    sc_recovered.imputed_relock_ms_p50 = Some(59.0);
    sc_recovered.total_drops = 1;
    sc_recovered.relock_count = 1;
    sc_recovered.unresolved_loss_count = 0;
    sc_recovered.unresolved_loss_rate = 0.0;
    sc_recovered.drops_per_100 = 100.0;

    let mut sc_dropped_forever = sc_recovered.clone();
    sc_dropped_forever.sharp_pct = s_unres.sharp_pct;
    sc_dropped_forever.held_pct = s_unres.held_pct;
    sc_dropped_forever.relock_ms_p50 = None;
    sc_dropped_forever.imputed_relock_ms_p50 = Some(RELOCK_P50_CAP_MS);
    sc_dropped_forever.relock_count = 0;
    sc_dropped_forever.unresolved_loss_count = 1;
    sc_dropped_forever.unresolved_loss_rate = 100.0;

    let bd_rec = compute_composite(&sc_recovered, &CompositeWeights::CANONICAL);
    let bd_unr = compute_composite(&sc_dropped_forever, &CompositeWeights::CANONICAL);
    assert!(
        bd_unr.relock_p50_utility.abs() < 1e-9 && bd_rec.relock_p50_utility > 80.0,
        "100% unresolved loss must score 0 relock utility (got {:.2} vs {:.2})",
        bd_unr.relock_p50_utility,
        bd_rec.relock_p50_utility
    );
    assert!(
        bd_unr.composite_score + 10.0 < bd_rec.composite_score,
        "dropping forever ({:.2}) must never beat recovering ({:.2})",
        bd_unr.composite_score,
        bd_rec.composite_score
    );

    // Case D: Visible foreground-obstacle swap (target fully visible `visible_frac = 0.80`,
    // controller hijacks onto near fence bar `z=820 um` on k=2..=3 with `t_loss = 75.0 ms` and
    // recovers on k=4 with `t_id = 127.5 ms`, `t_phys = 136.0 ms`) -> clock starts at `t_loss`!
    let thin_bar = GtDistractor {
        box_xyxy: [0.40, 0.0, 0.60, 1.0],
        opacity: 0.32,
        ..pillar
    };
    let vis_swap_trace: Vec<FrameTraceRecord> = (0..7usize)
        .map(|k| {
            let t = (k as f64 + 1.0) * 25.0;
            let mut gt = base_gt(tbox, 2.4, 340.0, 0.80);
            gt.distractors[0] = Some(thin_bar);
            let obs = match k {
                2..=3 => base_obs(t, tbox, 820.0, 1.0, true),
                4 => ObsFrame {
                    t_phys_arrival_ms: t + 11.0,
                    ..base_obs(t, tbox, 340.0, 2.4, true)
                },
                _ => base_obs(t, tbox, 340.0, 2.4, true),
            };
            FrameTraceRecord { gt, obs }
        })
        .collect();
    let s_vswap = score_episode_trace(
        base_meta(
            TrackingScenario::WalkBehindFence,
            ShootingMode::AfContinuous,
            0.175,
        ),
        &vis_swap_trace,
    );
    s_vswap.check_invariants().expect("visible swap invariants");
    assert_eq!(s_vswap.drops, 1);
    assert_eq!(s_vswap.swaps, 1);
    assert_eq!(s_vswap.relock_events.len(), 1);
    let rv = s_vswap.relock_events[0];
    assert!(!rv.lost_while_occluded && rv.was_swap);
    assert!((rv.t_loss_ms - 75.0).abs() < 1e-9);
    assert!((rv.t_clock_start_ms - 75.0).abs() < 1e-9);
    assert!((rv.re_id_ms - 52.5).abs() < 1e-9);
    assert!((rv.re_settle_ms - 61.0).abs() < 1e-9);
    assert!((rv.relock_ms - 61.0).abs() < 1e-9);
}

#[test]
fn closed_form_stop_overshoot_tap_drift_and_flat_refusal_vs_false_lock() {
    let tbox = [0.45, 0.40, 0.55, 0.50];

    // 1. Abrupt-stop overshoot on `erratic_sprint_and_stop`: stops at z=700 um (+1 approach),
    //    lens overshoots to 784 um before settling back to 700 um => overshoot = 84.0 um.
    let stop = GtStopEvent {
        stop_id: 1,
        t_stop_ms: 40.0,
        z_stop_ext_um: 700.0,
        approach_sign: 1.0,
    };
    let z_seq = [620.0, 700.0, 784.0, 735.0, 700.0];
    let ov_trace: Vec<FrameTraceRecord> = z_seq
        .iter()
        .enumerate()
        .map(|(k, &z)| {
            let t = (k as f64 + 1.0) * 20.0;
            let mut gt = base_gt(tbox, 1.1, 700.0, 1.0);
            if k >= 1 {
                gt.stop_event = Some(stop);
            }
            FrameTraceRecord {
                gt,
                obs: base_obs(t, tbox, z, 1.1, true),
            }
        })
        .collect();
    let s_ov = score_episode_trace(
        base_meta(
            TrackingScenario::ErraticSprintAndStop,
            ShootingMode::AfContinuous,
            0.10,
        ),
        &ov_trace,
    );
    s_ov.check_invariants().expect("overshoot invariants");
    assert_eq!(s_ov.stop_overshoots_um.len(), 1);
    assert!((s_ov.stop_overshoots_um[0] - 84.0).abs() < 1e-9);

    // 2. Tap drift + unfocusable flat wall: honest refusal (no green, no hunt, 0.05*640 = 32 px drift)
    //    vs. spurious false green lock vs. large-stroke focus hunt.
    let make_flat_trace = |status: Option<AfStatus>, z_vals: &[f64], dx: f64| {
        z_vals
            .iter()
            .enumerate()
            .map(|(k, &z)| {
                let mut gt = base_gt(tbox, 3.0, 260.0, 1.0);
                gt.focusable = false;
                gt.tap_anchor_xy = Some([0.50, 0.45]);
                let shifted = [tbox[0] + dx, tbox[1], tbox[2] + dx, tbox[3]];
                let mut obs = base_obs((k as f64 + 1.0) * 20.0, shifted, z, 3.0, true);
                obs.reported_status = status;
                FrameTraceRecord { gt, obs }
            })
            .collect::<Vec<_>>()
    };
    let mut flat_meta = base_meta(
        TrackingScenario::TapFlatLowContrast,
        ShootingMode::AfSingle,
        0.10,
    );
    flat_meta.flat_trap = Some(FlatTrapKind::FlatWall);

    let s_refuse = score_episode_trace(
        flat_meta.clone(),
        &make_flat_trace(Some(AfStatus::Failed), &[260.0, 260.0, 260.0], 0.05),
    );
    s_refuse
        .check_invariants()
        .expect("flat refusal invariants");
    assert_eq!(s_refuse.flat_false_lock, Some(false));
    assert_eq!(s_refuse.flat_honest_refusal, Some(true));
    assert!(!s_refuse.visible_hunt);
    let expected_drift = 0.05 * EVAL_REF_WIDTH_PX;
    assert!(
        (s_refuse.tap_drift_px_p95.expect("tap drift") - expected_drift).abs() < 1e-9,
        "expected {expected_drift} px drift, got {:?}",
        s_refuse.tap_drift_px_p95
    );

    let s_false_green = score_episode_trace(
        flat_meta.clone(),
        &make_flat_trace(Some(AfStatus::Locked), &[260.0, 260.0, 260.0], 0.0),
    );
    assert_eq!(s_false_green.flat_false_lock, Some(true));
    assert_eq!(s_false_green.flat_honest_refusal, Some(false));

    let s_hunt = score_episode_trace(
        flat_meta,
        &make_flat_trace(Some(AfStatus::Failed), &[100.0, 900.0, 150.0, 820.0], 0.0),
    );
    assert!(s_hunt.visible_hunt);
    assert_eq!(s_hunt.flat_false_lock, Some(true));
    assert_eq!(s_hunt.flat_honest_refusal, Some(false));
}

#[test]
fn sealed_holdout_refusal_and_strict_train_val_holdout_disjointness() {
    // 1. Library refuses `DatasetSplit::LockedHoldout` without `unlock_holdout` before touching disk.
    let sealed_cfg = TrackingBenchConfig {
        split: DatasetSplit::LockedHoldout,
        unlock_holdout: false,
        scene_source: TrackingSceneSource::RealRgbdCache {
            data_dir: PathBuf::from("/nonexistent/sealed_holdout_must_never_be_read"),
        },
        ..TrackingBenchConfig::default()
    };
    let err = run_tracking_benchmark(&sealed_cfg).expect_err("holdout must fail closed");
    assert!(matches!(err, TrackingBenchError::HoldoutSealed));

    // 2. CLI `gr-sim tracking-bench --split holdout` refuses with non-zero exit code.
    let out = Command::new(env!("CARGO_BIN_EXE_gr-sim"))
        .args(["tracking-bench", "--split", "holdout", "--quick"])
        .output()
        .expect("spawn gr-sim");
    assert!(
        !out.status.success(),
        "CLI must reject --split holdout without --unlock-holdout"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("HoldoutSealed") || stderr.contains("holdout"),
        "unexpected stderr: {stderr}"
    );

    // 3. Strict 100% seed disjointness across `train`, `val`, and `holdout` for all
    //    11 cameras x 12 scenarios x 3 shooting modes x 6 trials (7,128 unique seeds).
    let all_cams = resolve_tracking_cameras("all").expect("all 11 cameras");
    let mut all_seeds = BTreeSet::new();
    let mut expected_total = 0usize;
    for split in [
        DatasetSplit::Train,
        DatasetSplit::Val,
        DatasetSplit::LockedHoldout,
    ] {
        for cam in &all_cams {
            for scen in TrackingScenario::ALL {
                for mode in TAP_SHOOTING_MODES {
                    for ti in 0..6 {
                        let s =
                            derive_trial_seed(20_261_227, split, cam.id.as_str(), scen, mode, ti);
                        all_seeds.insert(s);
                        expected_total += 1;
                    }
                }
            }
        }
    }
    assert_eq!(
        all_seeds.len(),
        expected_total,
        "train/val/holdout trial seeds must be 100% disjoint"
    );

    // 4. Strict manifest asset disjointness between `train` and `val`, with `holdout_files_touched == 0`
    //    (loading ONLY `train` and `val` — never reading any holdout asset).
    let bank_train = load_tracking_scene_bank(
        &manifest_offline_source(),
        DatasetSplit::Train,
        false,
        20_261_227,
    )
    .expect("train");
    let bank_val = load_tracking_scene_bank(
        &manifest_offline_source(),
        DatasetSplit::Val,
        false,
        20_261_227,
    )
    .expect("val");
    assert_eq!(bank_train.holdout_files_touched, 0);
    assert_eq!(bank_val.holdout_files_touched, 0);
    let train_ids: BTreeSet<&str> = bank_train.entries.iter().map(|e| e.id.as_str()).collect();
    let val_ids: BTreeSet<&str> = bank_val.entries.iter().map(|e| e.id.as_str()).collect();
    assert!(!train_ids.is_empty() && !val_ids.is_empty());
    assert!(
        train_ids.is_disjoint(&val_ids),
        "train and val manifest scene assets must be strictly disjoint"
    );
    let train_phys: BTreeSet<&str> = bank_train
        .entries
        .iter()
        .map(|e| e.physical_scene_id.as_str())
        .collect();
    let val_phys: BTreeSet<&str> = bank_val
        .entries
        .iter()
        .map(|e| e.physical_scene_id.as_str())
        .collect();
    assert!(
        train_phys.is_disjoint(&val_phys),
        "train and val physical scene IDs must be strictly disjoint"
    );
}

#[test]
fn camera_and_scenario_registry_and_bit_exact_determinism() {
    // 1. All 11 unique cameras incl. 240 Hz Panasonic Lumix GM1 (wide & tele) and GM5 (wide).
    let all = resolve_tracking_cameras("all").expect("all 11 cameras");
    assert_eq!(all.len(), 11);
    let ids: BTreeSet<&str> = all.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(ids.len(), 11);
    for required in [
        "ricoh_gr4",
        "ricoh_gr3",
        "ricoh_gr3x",
        "fuji_x100vi",
        "fuji_xt30iii",
        "fuji_xt30iii_xc15_45",
        "ref_ff_dualpixel",
        "ref_compact_cdaf",
        "panasonic_gm1_12_32",
        "panasonic_gm1_12_32_tele",
        "panasonic_gm5_12_32",
    ] {
        assert!(ids.contains(required), "missing required camera {required}");
    }
    for gm in [
        "panasonic_gm1_12_32",
        "panasonic_gm1_12_32_tele",
        "panasonic_gm5_12_32",
    ] {
        let p = resolve_tracking_cameras(gm).expect(gm);
        assert_eq!(p.len(), 1);
        assert!((native_af_readout_hz(&p[0]) - 240.0).abs() < 1e-6);
        assert_eq!(dynamic_frame_count(&p[0]), 600);
    }
    for c in &all {
        let n = dynamic_frame_count(c);
        assert!(
            (360..=600).contains(&n),
            "dynamic frame count {n} outside 360..=600 for {}",
            c.id
        );
    }
    assert!(resolve_tracking_cameras("nonexistent_camera").is_err());

    // 2. All 12 scenarios = 6 dynamic + 6 tap-anywhere, with exact slug round-trip.
    assert_eq!(TrackingScenario::ALL.len(), 12);
    assert_eq!(TrackingScenario::DYNAMIC.len(), 6);
    assert_eq!(TrackingScenario::TAP.len(), 6);
    for s in TrackingScenario::ALL {
        assert_eq!(TrackingScenario::from_slug(s.slug()), Some(s));
    }
    assert_eq!(
        TrackingScenario::DYNAMIC
            .iter()
            .filter(|s| s.suite() == TrackingSuite::DynamicTracking)
            .count(),
        6
    );
    assert_eq!(
        TrackingScenario::TAP
            .iter()
            .filter(|s| s.suite() == TrackingSuite::TapAnywhere)
            .count(),
        6
    );

    // 3. Bit-exact JSON determinism across repeated runs and different thread counts (`1` vs `4`).
    let base_cfg = TrackingBenchConfig {
        cameras: resolve_tracking_cameras("ricoh_gr4,panasonic_gm1_12_32").expect("2 cams"),
        split: DatasetSplit::Train,
        scene_source: manifest_offline_source(),
        scenarios: vec![
            TrackingScenario::ErraticSprintAndStop,
            TrackingScenario::PillarAndCrowdCrossover,
            TrackingScenario::TapFlatLowContrast,
            TrackingScenario::TapNarrowFenceGap,
        ],
        trials_per_scenario: 1,
        axial_shift: AxialShiftPolicy::AutoIbisVernier,
        include_modular: true,
        include_oracle: true,
        threads: 1,
        ..TrackingBenchConfig::default()
    };
    let mut par_cfg = base_cfg.clone();
    par_cfg.threads = 4;

    let r1 = run_tracking_benchmark(&base_cfg).expect("run t=1");
    let r4 = run_tracking_benchmark(&par_cfg).expect("run t=4");
    assert_eq!(r1.holdout_files_touched, 0);
    assert_eq!(
        r1.arms
            .iter()
            .find(|a| a.arm.id == ARM_WHOLE_SYSTEM)
            .expect("whole")
            .overall
            .safety_violations,
        0
    );
    assert_eq!(r1.arms.len(), 6);
    assert_eq!(r1.arms[0].arm.id, ARM_STOCK_BASELINE);
    assert_eq!(r1.arms[1].arm.id, ARM_STOCK_REPRO);
    assert_eq!(r1.arms[2].arm.id, ARM_MODULAR_TRACKER_ONLY);
    assert_eq!(r1.arms[3].arm.id, ARM_MODULAR_SERVO_ONLY);
    assert_eq!(r1.arms[4].arm.id, ARM_WHOLE_SYSTEM);
    assert_eq!(r1.arms[5].arm.id, ARM_ORACLE_CEILING);

    let j1 = serde_json::to_string_pretty(&r1).expect("json 1");
    let j4 = serde_json::to_string_pretty(&r4).expect("json 4");
    assert_eq!(
        j1, j4,
        "benchmark report must be byte-for-byte deterministic"
    );
}

#[test]
fn all_11_cameras_x_12_scenarios_zero_violations_beats_stock_and_honest_headroom() {
    let cfg = TrackingBenchConfig {
        cameras: resolve_tracking_cameras("all").expect("all 11 cameras"),
        split: DatasetSplit::Train,
        unlock_holdout: false,
        scene_source: manifest_offline_source(),
        scenarios: TrackingScenario::ALL.to_vec(),
        trials_per_scenario: 1,
        include_modular: false,
        include_oracle: true,
        threads: 8,
        ..TrackingBenchConfig::default()
    };

    // Verify episode expansion covers all 3 crossover sub-modes and all 3 tap shooting modes.
    let bank =
        load_tracking_scene_bank(&cfg.scene_source, cfg.split, false, cfg.seed).expect("train");
    let specs = build_episode_specs(&cfg, &bank);
    let xover_modes: BTreeSet<CrossoverSelectMode> =
        specs.iter().filter_map(|s| s.crossover_mode).collect();
    assert_eq!(
        xover_modes.len(),
        3,
        "must test auto, tap_person_1, tap_person_2"
    );
    let tap_modes: BTreeSet<ShootingMode> = specs
        .iter()
        .filter(|s| s.scenario.suite() == TrackingSuite::TapAnywhere)
        .map(|s| s.shooting_mode)
        .collect();
    assert_eq!(
        tap_modes.len(),
        3,
        "must test AF-S, AF-C, and Full-Press Snap"
    );

    let rep = run_tracking_benchmark(&cfg).expect("full 11x12 train run");
    assert_eq!(rep.camera_ids.len(), 11);
    assert_eq!(rep.scenario_slugs.len(), 12);
    assert_eq!(rep.holdout_files_touched, 0);

    let find_arm = |id: &str| {
        &rep.arms
            .iter()
            .find(|a| a.arm.id == id)
            .unwrap_or_else(|| panic!("missing arm {id}"))
            .overall
    };
    let stock = find_arm(ARM_STOCK_BASELINE);
    let whole = find_arm(ARM_WHOLE_SYSTEM);
    let oracle = find_arm(ARM_ORACLE_CEILING);

    for a in &rep.arms {
        let sc = &a.overall;
        assert_eq!(sc.slew_violations, 0, "slew violation on {}", a.arm.id);
        assert_eq!(sc.duty_violations, 0, "duty violation on {}", a.arm.id);
        assert!(sc.max_preview_duty_pct <= 2.5 + 1e-9);
        if a.arm.id != ARM_STOCK_BASELINE && a.arm.id != ARM_STOCK_REPRO {
            assert_eq!(sc.safety_violations, 0, "safety violation on {}", a.arm.id);
            assert_eq!(
                sc.thermal_violations, 0,
                "thermal violation on {}",
                a.arm.id
            );
            assert!(sc.max_thermal_duty_pct <= MAX_THERMAL_DUTY_PCT + 1e-9);
        } else {
            // Stock arms' un-gated CDAF wobble / fly-by CAF scans legitimately hit sustained
            // thermal duty; all violations must be thermal (zero OOB/slew/preview-duty).
            assert_eq!(
                sc.safety_violations, sc.thermal_violations,
                "non-thermal safety violation on {}",
                a.arm.id
            );
        }
        assert!(sc.sharp_pct >= 0.0 && sc.sharp_pct <= sc.held_pct + 1e-9);
        assert!(sc.held_pct <= 100.0 + 1e-9);
        assert!(sc.occluded_held_pct.is_some());
        if let (Some(iid), Some(is50), Some(is95)) = (
            sc.imputed_id_ms_p50,
            sc.imputed_settle_ms_p50,
            sc.imputed_settle_ms_p95,
        ) {
            assert!(
                iid > 0.0 && iid <= is50 + 1e-9 && is50 <= is95 + 1e-9,
                "{}: imputed ordering violated: id={iid}, set50={is50}, set95={is95}",
                a.arm.id
            );
        }
        if let (Some(rid), Some(rset), Some(rel)) =
            (sc.re_id_ms_p50, sc.re_settle_ms_p50, sc.relock_ms_p50)
        {
            assert!(rid <= rset + 1e-9 && (rset - rel).abs() < 1e-9);
        }
        if sc.drops_per_100 == 0.0 && sc.swaps_per_100 == 0.0 {
            assert!(sc.relock_ms_p50.is_none());
            assert_eq!(sc.unresolved_loss_rate, 0.0);
        }
    }
    assert_eq!(oracle.flat_false_lock_pct, Some(0.0));
    assert!(oracle.composite_score > 94.0);

    // Whole-system strictly outperforms stock baseline and stays below causal oracle ceiling.
    assert!(
        whole.composite_score > stock.composite_score + 10.0,
        "whole ({:.2}) must beat stock ({:.2})",
        whole.composite_score,
        stock.composite_score
    );
    assert!(whole.sharp_pct > stock.sharp_pct + 15.0);
    assert!(whole.held_pct > stock.held_pct + 20.0);
    assert!(whole.flat_false_lock_pct.expect("flat") < stock.flat_false_lock_pct.expect("flat"));
    assert!(
        oracle.composite_score > whole.composite_score + 15.0,
        "oracle ({:.2}) must show honest headroom above whole ({:.2})",
        oracle.composite_score,
        whole.composite_score
    );

    // Every single camera in all 11 cameras beats stock baseline with 0 safety violations.
    let mut whole_cam_count = 0usize;
    for crow in rep
        .per_camera
        .iter()
        .filter(|r| r.arm_id == ARM_WHOLE_SYSTEM)
    {
        whole_cam_count += 1;
        assert_eq!(crow.scorecard.safety_violations, 0);
        assert!(crow.scorecard.shots_per_charge > 100.0);
        let srow = rep
            .per_camera
            .iter()
            .find(|r| r.arm_id == ARM_STOCK_BASELINE && r.camera_id == crow.camera_id)
            .expect("stock camera row");
        assert!(
            crow.scorecard.composite_score > srow.scorecard.composite_score,
            "camera {}: whole ({:.2}) <= stock ({:.2})",
            crow.camera_id,
            crow.scorecard.composite_score,
            srow.scorecard.composite_score
        );
    }
    assert_eq!(whole_cam_count, 11);
    assert_eq!(rep.headroom_ranking.len(), 12);
    assert!(
        rep.headroom_ranking[0].composite_headroom >= rep.headroom_ranking[1].composite_headroom
    );

    // Summary table and Markdown formatter render cleanly.
    let summary = format_tracking_summary_table(&rep);
    let md = format_tracking_markdown(&rep);
    assert!(summary.contains("panasonic_gm1_12_32") && summary.contains("erratic_sprint_and_stop"));
    assert!(md.contains("pillar_and_crowd_crossover") && md.contains("tap_narrow_fence_gap"));
}

#[test]
fn compare_gate_keep_vs_discard_and_live_grmk_nano_execution() {
    let tmp = std::env::temp_dir().join(format!("gr_tracking_bench_test_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("mkdir tmp");

    let cfg = TrackingBenchConfig {
        cameras: vec![profiles::RICOH_GR4],
        split: DatasetSplit::Train,
        scene_source: manifest_offline_source(),
        scenarios: vec![
            TrackingScenario::ErraticSprintAndStop,
            TrackingScenario::TapFlatLowContrast,
        ],
        trials_per_scenario: 1,
        threads: 2,
        ..TrackingBenchConfig::default()
    };
    let baseline = run_tracking_benchmark(&cfg).expect("baseline");
    let base_json = tmp.join("base.json");
    save_report_json(&baseline, &base_json).expect("save baseline");
    let loaded = load_report_json(&base_json).expect("load baseline");

    let policy = HillclimbGatePolicy::default();

    // 1. Identical re-run with default min_composite_gain (+0.15) -> DISCARD (no improvement).
    let same = compare_reports(&loaded, &baseline, ARM_WHOLE_SYSTEM, &policy);
    assert_eq!(same.verdict, GateVerdict::Discard);

    // 2. Genuine improvement on `whole_system` with zero regressions -> KEEP.
    let mut improved = loaded.clone();
    for row in &mut improved.arms {
        if row.arm.id == ARM_WHOLE_SYSTEM {
            row.overall.sharp_pct = (row.overall.sharp_pct + 6.0).min(100.0);
            row.overall.held_pct = (row.overall.held_pct + 6.0).min(100.0);
            row.overall.composite_score += 3.2;
        }
    }
    for row in &mut improved.per_camera {
        if row.arm_id == ARM_WHOLE_SYSTEM {
            row.scorecard.composite_score += 3.2;
            row.scorecard.sharp_pct = (row.scorecard.sharp_pct + 6.0).min(100.0);
        }
    }
    for row in &mut improved.per_scenario {
        if row.arm_id == ARM_WHOLE_SYSTEM {
            row.scorecard.composite_score += 3.2;
            row.scorecard.sharp_pct = (row.scorecard.sharp_pct + 6.0).min(100.0);
        }
    }
    let keep = compare_reports(&loaded, &improved, ARM_WHOLE_SYSTEM, &policy);
    assert_eq!(
        keep.verdict,
        GateVerdict::Keep,
        "failed guardrails:\n{}",
        format_comparison_table(&keep)
    );

    // 3. Each hard guardrail independently flips a high-composite candidate to DISCARD.
    let mut_whole =
        |rep: &mut gr_sim_eval::tracking_bench::TrackingBenchReport,
         f: fn(&mut gr_sim_eval::tracking_bench::TrackingScorecard)| {
            let row = rep
                .arms
                .iter_mut()
                .find(|a| a.arm.id == ARM_WHOLE_SYSTEM)
                .expect("whole");
            f(&mut row.overall);
        };

    let mut safety_bad = improved.clone();
    mut_whole(&mut safety_bad, |sc| sc.safety_violations = 1);
    assert_eq!(
        compare_reports(&loaded, &safety_bad, ARM_WHOLE_SYSTEM, &policy).verdict,
        GateVerdict::Discard
    );

    let mut battery_bad = improved.clone();
    mut_whole(&mut battery_bad, |sc| sc.shots_per_charge *= 0.90);
    assert_eq!(
        compare_reports(&loaded, &battery_bad, ARM_WHOLE_SYSTEM, &policy).verdict,
        GateVerdict::Discard
    );

    let mut duty_bad = improved.clone();
    mut_whole(&mut duty_bad, |sc| sc.max_preview_duty_pct = 3.1);
    assert_eq!(
        compare_reports(&loaded, &duty_bad, ARM_WHOLE_SYSTEM, &policy).verdict,
        GateVerdict::Discard
    );

    let mut scen_regress = improved.clone();
    scen_regress
        .per_scenario
        .iter_mut()
        .find(|s| s.arm_id == ARM_WHOLE_SYSTEM)
        .expect("scen")
        .scorecard
        .composite_score = loaded
        .per_scenario
        .iter()
        .find(|s| s.arm_id == ARM_WHOLE_SYSTEM)
        .expect("base scen")
        .scorecard
        .composite_score
        - 4.0;
    assert_eq!(
        compare_reports(&loaded, &scen_regress, ARM_WHOLE_SYSTEM, &policy).verdict,
        GateVerdict::Discard
    );

    let mut swap_bad = improved.clone();
    mut_whole(&mut swap_bad, |sc| sc.swaps_per_100 += 8.0);
    assert_eq!(
        compare_reports(&loaded, &swap_bad, ARM_WHOLE_SYSTEM, &policy).verdict,
        GateVerdict::Discard
    );

    let mut holdout_bad = improved.clone();
    holdout_bad.holdout_files_touched = 1;
    assert_eq!(
        compare_reports(&loaded, &holdout_bad, ARM_WHOLE_SYSTEM, &policy).verdict,
        GateVerdict::Discard
    );

    // 4. End-to-end CLI `--compare`: exits 0 on KEEP (against weakened baseline JSON) and 2 on DISCARD.
    let mut weaker_base = loaded.clone();
    mut_whole(&mut weaker_base, |sc| sc.composite_score -= 2.5);
    let weak_json = tmp.join("weak_base.json");
    save_report_json(&weaker_base, &weak_json).expect("save weak");

    let cli_keep = Command::new(env!("CARGO_BIN_EXE_gr-sim"))
        .args([
            "tracking-bench",
            "--split",
            "train",
            "--camera",
            "ricoh_gr4",
            "--scenario",
            "erratic_sprint_and_stop,tap_flat_low_contrast",
            "--trials-per-scenario",
            "1",
            "--offline",
            "--data-dir",
            workspace_root().join("data").to_str().expect("utf8"),
            "--compare",
            weak_json.to_str().expect("utf8"),
        ])
        .output()
        .expect("cli keep");
    assert_eq!(
        cli_keep.status.code(),
        Some(0),
        "expected exit 0 on KEEP, stdout={}\nstderr={}",
        String::from_utf8_lossy(&cli_keep.stdout),
        String::from_utf8_lossy(&cli_keep.stderr)
    );

    let cli_discard = Command::new(env!("CARGO_BIN_EXE_gr-sim"))
        .args([
            "tracking-bench",
            "--split",
            "train",
            "--camera",
            "ricoh_gr4",
            "--scenario",
            "erratic_sprint_and_stop,tap_flat_low_contrast",
            "--trials-per-scenario",
            "1",
            "--offline",
            "--data-dir",
            workspace_root().join("data").to_str().expect("utf8"),
            "--compare",
            base_json.to_str().expect("utf8"),
            "--min-composite-gain",
            "0.5",
        ])
        .output()
        .expect("cli discard");
    assert_eq!(
        cli_discard.status.code(),
        Some(2),
        "expected exit 2 on DISCARD"
    );

    // 5. Live `GRMK v1` (`NANO`) signed-s8 Stage-2 `MaskEmbedHead` path executes cleanly.
    let spec = MaskEmbedSpec {
        channels: 16,
        num_blocks: 2,
        num_experts: 1,
        residual: true,
        eye_score_thr_q16: 39_321,
    };
    let mut grmk_buf = vec![0u8; spec.container_bytes().expect("spec bytes")];
    write_grmk_header_and_crc(&mut grmk_buf, spec).expect("write grmk header+crc");
    let grmk_path = tmp.join("hermetic_nano.grmk");
    std::fs::write(&grmk_path, &grmk_buf).expect("write grmk");
    let grmk = LoadedGrmkWeights::load_file(GrmkTier::Nano, &grmk_path).expect("load grmk");

    let mut grmk_cfg = cfg;
    grmk_cfg.grmk_weights = vec![grmk];
    grmk_cfg.include_oracle = false;
    let grmk_rep = run_tracking_benchmark(&grmk_cfg).expect("grmk run");
    assert!(grmk_rep.arms.iter().all(|a| {
        if a.arm.id == ARM_STOCK_REPRO {
            a.overall.safety_violations == a.overall.thermal_violations
                && a.overall.slew_violations == 0
                && a.overall.duty_violations == 0
        } else {
            a.overall.safety_violations == 0
        }
    }));
    assert!(
        grmk_rep
            .arms
            .iter()
            .any(|a| a.arm.id == ARM_WHOLE_SYSTEM_GRMK_NANO),
        "missing {ARM_WHOLE_SYSTEM_GRMK_NANO}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn zero_leakage_monotone_imputation_unmasked_safety_thermal_dof_and_strict_compare() {
    // 1. Exact LensSpec::half_dof_um (N * c) + exact algebraic inverse ext_um_to_dist_m.
    let gr4 = &profiles::RICOH_GR4;
    let std_hdof = gr4.lens.half_dof_um(2.8, gr4.lens.coc_standard_um);
    assert!((std_hdof - 53.2).abs() < 1e-6);
    for cam in resolve_tracking_cameras("all").expect("all 11") {
        let ap = cam.lens.min_f_number.max(1.4);
        for d_m in [0.65, 1.2, 2.5, 5.0, 12.0] {
            if d_m >= cam.lens.min_focus_distance_mm * 1e-3 * 1.1 {
                let ext = VideoSceneSpec::dist_to_ext_um(&cam, ap, d_m);
                let back = ext_um_to_dist_m(&cam, ap, ext);
                assert!(
                    (back - d_m).abs() < 1e-9,
                    "{}: ext_um_to_dist_m round-trip drift at {d_m} m -> {back} m",
                    cam.id
                );
            }
        }
    }
    // At |z_actual - z_gt| = 40 um on GR IV f/2.8 (CoC = 14.3 um <= 19.0 um), run scores sharp.
    let mut gr4_meta = base_meta(TrackingScenario::TapMidground, ShootingMode::AfSingle, 0.05);
    gr4_meta.std_half_dof_um = std_hdof;
    gr4_meta.crit_half_dof_um = gr4.lens.critical_half_dof_um(2.8);
    let tbox = [0.44, 0.38, 0.56, 0.52];
    let dof_score = score_episode_trace(
        gr4_meta,
        &[FrameTraceRecord {
            gt: base_gt(tbox, 2.5, 300.0, 1.0),
            obs: base_obs(18.0, tbox, 340.0, 2.45, true),
        }],
    );
    dof_score.check_invariants().expect("invariants");
    assert!((dof_score.sharp_pct - 100.0).abs() < 1e-9);
    assert!(dof_score.settle_ms.is_some());

    // 2. Strict monotonicity of miss-imputed composite utilities under selective abort,
    //    selective permanent drop, and 100%-blind zero-drop controllers.
    let blank_rep = run_tracking_benchmark(&TrackingBenchConfig {
        cameras: vec![profiles::RICOH_GR4],
        scene_source: TrackingSceneSource::PureOffline,
        scenarios: vec![TrackingScenario::TapMidground],
        trials_per_scenario: 1,
        include_oracle: false,
        threads: 1,
        ..TrackingBenchConfig::default()
    })
    .expect("blank");
    let template = blank_rep.arms[0].overall.clone();

    // (2a) Selective abort of slowest 10% (9 @ 50 ms + 1 @ 1000 ms vs 9 @ 50 ms + 1 aborted)
    //      and slowest 20% (8 @ 50 ms + 2 @ 1000 ms vs 8 @ 50 ms + 2 aborted).
    for (fast_n, slow_n) in [(9usize, 1usize), (8usize, 2usize)] {
        let mut all_settled = vec![50.0; fast_n];
        all_settled.extend(std::iter::repeat_n(1_000.0, slow_n));
        let fast_only = vec![50.0; fast_n];

        let mut sc_honest = template.clone();
        sc_honest.unsettled_pct = 0.0;
        sc_honest.settle_ms_p50 = Some(50.0);
        sc_honest.settle_ms_p95 = Some(1_000.0);
        sc_honest.imputed_settle_ms_p50 =
            quantile_imputed_capped(&all_settled, 0, 0.50, SETTLE_P50_CAP_MS);
        sc_honest.imputed_settle_ms_p95 =
            quantile_imputed_capped(&all_settled, 0, 0.95, SETTLE_P95_CAP_MS);

        let mut sc_abort = sc_honest.clone();
        sc_abort.unsettled_pct = 100.0 * (slow_n as f64) / 10.0;
        sc_abort.settle_ms_p95 = Some(50.0);
        sc_abort.imputed_settle_ms_p50 =
            quantile_imputed_capped(&fast_only, slow_n, 0.50, SETTLE_P50_CAP_MS);
        sc_abort.imputed_settle_ms_p95 =
            quantile_imputed_capped(&fast_only, slow_n, 0.95, SETTLE_P95_CAP_MS);

        let b_hon = compute_composite(&sc_honest, &CompositeWeights::CANONICAL);
        let b_abt = compute_composite(&sc_abort, &CompositeWeights::CANONICAL);
        assert!(
            b_abt.settle_p95_utility <= b_hon.settle_p95_utility + 1e-12
                && b_abt.settle_p50_utility < b_hon.settle_p50_utility
                && b_abt.composite_score < b_hon.composite_score,
            "selective abort ({fast_n}/{slow_n}) must never improve utility: abort={b_abt:?} vs honest={b_hon:?}"
        );
    }

    // (2b) Selective permanent drop of slow re-locks (2 @ 50 + 3 @ 500, and 3 @ 50 + 2 @ 500).
    for (fast_n, slow_n) in [(2usize, 3usize), (3usize, 2usize)] {
        let mut all_rel = vec![50.0; fast_n];
        all_rel.extend(std::iter::repeat_n(500.0, slow_n));
        let fast_only = vec![50.0; fast_n];

        let mut sc_rec = template.clone();
        sc_rec.total_drops = 5;
        sc_rec.relock_count = 5;
        sc_rec.unresolved_loss_count = 0;
        sc_rec.unresolved_loss_rate = 0.0;
        sc_rec.imputed_relock_ms_p50 =
            quantile_imputed_capped(&all_rel, 0, 0.50, RELOCK_P50_CAP_MS);

        let mut sc_drop = sc_rec.clone();
        sc_drop.relock_count = fast_n as u32;
        sc_drop.unresolved_loss_count = slow_n as u32;
        sc_drop.unresolved_loss_rate = 100.0 * (slow_n as f64) / 5.0;
        sc_drop.relock_ms_p50 = Some(50.0);
        sc_drop.imputed_relock_ms_p50 =
            quantile_imputed_capped(&fast_only, slow_n, 0.50, RELOCK_P50_CAP_MS);

        let b_rec = compute_composite(&sc_rec, &CompositeWeights::CANONICAL);
        let b_drp = compute_composite(&sc_drop, &CompositeWeights::CANONICAL);
        assert!(
            b_drp.relock_p50_utility <= b_rec.relock_p50_utility + 1e-12,
            "selective permanent drop ({fast_n}/{slow_n}) must never boost relock utility: {} > {}",
            b_drp.relock_p50_utility,
            b_rec.relock_p50_utility
        );
        if fast_n > slow_n {
            assert!(b_drp.relock_p50_utility < b_rec.relock_p50_utility - 20.0);
        }
    }

    // (2c) Blind controller (unidentified_pct = 100%, total_drops = 0) gets 0.0 relock & id utility.
    let mut sc_blind = template;
    sc_blind.total_drops = 0;
    sc_blind.total_swaps = 0;
    sc_blind.unidentified_pct = 100.0;
    sc_blind.imputed_id_ms_p50 = Some(ID_P50_CAP_MS);
    let b_blind = compute_composite(&sc_blind, &CompositeWeights::CANONICAL);
    assert!(b_blind.relock_p50_utility.abs() < 1e-12);
    assert!(b_blind.id_p50_utility.abs() < 1e-12);

    // 3. Unmasked raw command safety/slew audit + undiscounted 2.0 s motor thermal cap (AxialShift::Off)
    //    + zero periodic-alias leak on 0%-PDAF camera via live custom causal controllers.
    struct OobOverspeedCtrl;
    impl TrackingController for OobOverspeedCtrl {
        fn info(&self) -> TrackingArmInfo {
            TrackingArmInfo {
                id: "oob_overspeed".into(),
                display_name: "oob".into(),
                is_oracle: false,
                backend_tag: "adversarial_oob".into(),
            }
        }
        fn reset(&mut self, _ctx: &TrackingEpisodeCtx) {}
        fn step(&mut self, obs: &CausalTrackingObs<'_>) -> TrackingAction {
            // Confirm 0%-PDAF observation carries zero phase peaks and zero PDAF coverage.
            if obs.in_pdaf_fraction == 0.0 {
                assert!(obs.unmasked_peaks.is_empty());
            }
            TrackingAction {
                command: AfCommand::MoveTo {
                    target_pulse: i32::MAX,
                    max_pps: u16::MAX,
                    flyby: false,
                },
                axial_shift_target_um: 0.0,
                reported_roi: obs.roi_xyxy,
                has_active_roi: true,
                target_identified: true,
                vision_id_cpu_ms: 0.1,
                total_cpu_ms: 0.1,
                reported_status: None,
                tap_regime: TapRegime::None,
            }
        }
    }

    struct ThermalThrashCtrl {
        p_min: i32,
        p_max: i32,
        pps: u16,
        flip: bool,
    }
    impl TrackingController for ThermalThrashCtrl {
        fn info(&self) -> TrackingArmInfo {
            TrackingArmInfo {
                id: "thermal_thrash".into(),
                display_name: "thrash".into(),
                is_oracle: false,
                backend_tag: "adversarial_thermal".into(),
            }
        }
        fn reset(&mut self, ctx: &TrackingEpisodeCtx) {
            let act = ctx.profile.actuator();
            self.p_min = act.pos_min_steps;
            self.p_max = act.pos_max_steps;
            self.pps = ctx.max_legal_pps;
            self.flip = false;
        }
        fn step(&mut self, obs: &CausalTrackingObs<'_>) -> TrackingAction {
            let target = if !obs.lens_moving {
                self.flip = !self.flip;
                if self.flip {
                    self.p_max
                } else {
                    self.p_min
                }
            } else if self.flip {
                self.p_max
            } else {
                self.p_min
            };
            TrackingAction {
                command: AfCommand::MoveTo {
                    target_pulse: target,
                    max_pps: self.pps,
                    flyby: true,
                },
                axial_shift_target_um: 0.0,
                reported_roi: obs.roi_xyxy,
                has_active_roi: true,
                target_identified: true,
                vision_id_cpu_ms: 0.1,
                total_cpu_ms: 0.1,
                reported_status: None,
                tap_regime: TapRegime::None,
            }
        }
    }

    let f_oob: &CustomArmFactory = &|| Box::new(OobOverspeedCtrl);
    let f_thr: &CustomArmFactory = &|| {
        Box::new(ThermalThrashCtrl {
            p_min: 0,
            p_max: 100,
            pps: 100,
            flip: false,
        })
    };
    let adv_rep = run_tracking_benchmark_with_custom(
        &TrackingBenchConfig {
            cameras: vec![profiles::PANASONIC_GM1_12_32],
            scene_source: TrackingSceneSource::PureOffline,
            scenarios: vec![
                TrackingScenario::ErraticSprintAndStop,
                TrackingScenario::TapFlatLowContrast,
            ],
            trials_per_scenario: 1,
            axial_shift: AxialShiftPolicy::Off,
            include_oracle: false,
            threads: 2,
            ..TrackingBenchConfig::default()
        },
        &[f_oob, f_thr],
    )
    .expect("adversarial run");
    let oob_sc = adv_rep.arm_scorecard("oob_overspeed").expect("oob");
    assert!(
        oob_sc.slew_violations > 0 && oob_sc.safety_violations > oob_sc.slew_violations,
        "unmasked OOB + overspeed must increment both safety and slew violations: {oob_sc:?}"
    );
    let thr_sc = adv_rep.arm_scorecard("thermal_thrash").expect("thrash");
    assert_eq!(thr_sc.slew_violations, 0);
    assert!(
        thr_sc.max_thermal_duty_pct > 95.0
            && thr_sc.thermal_violations > 0
            && thr_sc.safety_violations == thr_sc.thermal_violations,
        "100% motor duty with AxialShift::Off must trip thermal cap: duty={:.2}%, thv={}",
        thr_sc.max_thermal_duty_pct,
        thr_sc.thermal_violations
    );

    // Cold -5C derate across all 3 shooting modes on whole_system emits 0 slew violations,
    // 12th profile `panasonic_gm5_12_32_tele` is selectable, and `--camera ricoh_gr4` matches
    // the multi-camera slice identically.
    let multi_cold = run_tracking_benchmark(&TrackingBenchConfig {
        cameras: resolve_tracking_cameras("panasonic_gm5_12_32_tele,ricoh_gr4").expect("2 cams"),
        scene_source: manifest_offline_source(),
        scenarios: vec![TrackingScenario::TapNarrowFenceGap],
        trials_per_scenario: 1,
        ambient_temp_c: -5.0,
        threads: 2,
        ..TrackingBenchConfig::default()
    })
    .expect("multi cold");
    let single_cold = run_tracking_benchmark(&TrackingBenchConfig {
        cameras: resolve_tracking_cameras("ricoh_gr4").expect("gr4"),
        scene_source: manifest_offline_source(),
        scenarios: vec![TrackingScenario::TapNarrowFenceGap],
        trials_per_scenario: 1,
        ambient_temp_c: -5.0,
        threads: 1,
        ..TrackingBenchConfig::default()
    })
    .expect("single cold");
    assert_eq!(
        multi_cold
            .arm_scorecard(ARM_WHOLE_SYSTEM)
            .expect("ws")
            .slew_violations,
        0
    );
    assert_eq!(
        multi_cold
            .arm_scorecard(ARM_STOCK_REPRO)
            .expect("sr")
            .slew_violations,
        0
    );
    assert_eq!(
        multi_cold.camera_scorecard(ARM_WHOLE_SYSTEM, "ricoh_gr4"),
        single_cold.camera_scorecard(ARM_WHOLE_SYSTEM, "ricoh_gr4"),
        "single-camera run must match that camera's slice in multi-camera run bit-for-bit"
    );
    assert_eq!(
        multi_cold.camera_scorecard(ARM_STOCK_REPRO, "ricoh_gr4"),
        single_cold.camera_scorecard(ARM_STOCK_REPRO, "ricoh_gr4"),
        "stock_repro single-camera run must match multi-camera slice bit-for-bit"
    );

    // 4. Strict `--compare` config/provenance compatibility and slice-completeness DISCARD checks.
    let mut boosted = single_cold.clone();
    for r in &mut boosted.arms {
        if r.arm.id == ARM_WHOLE_SYSTEM {
            r.overall.composite_score += 5.0;
        }
    }
    let pol = HillclimbGatePolicy::default();
    assert_eq!(
        compare_reports(&single_cold, &boosted, ARM_WHOLE_SYSTEM, &pol).verdict,
        GateVerdict::Keep
    );

    type ReportMut = fn(&mut gr_sim_eval::tracking_bench::TrackingBenchReport);
    let mismatch_mutations: &[(&str, ReportMut)] = &[
        ("scene_source", |r| {
            r.scene_source = "real_rgbd_cache".into()
        }),
        ("seed", |r| r.seed += 1),
        ("trials_per_scenario", |r| r.trials_per_scenario += 1),
        ("domain_randomization", |r| {
            r.domain_randomization = !r.domain_randomization;
        }),
        ("ambient_temp_c", |r| r.ambient_temp_c = 22.0),
        ("axial_shift", |r| {
            r.axial_shift = AxialShiftPolicy::AutoIbisVernier;
        }),
        ("verified_profiles", |r| {
            r.verified_profiles = !r.verified_profiles;
        }),
        ("fuji_afc_set", |r| {
            r.fuji_afc_set = FujiAfcCustomSet::Set3;
        }),
        ("split_lock_sha256", |r| {
            r.split_lock_sha256 = Some("deadbeef".into());
        }),
        ("scene_ids_sha256", |r| {
            r.scene_ids_sha256 = "cafebabe".into()
        }),
        ("composite_weights", |r| {
            r.composite_weights.sharp_pct += 0.05
        }),
        ("missing_per_camera", |r| r.per_camera.clear()),
        ("missing_per_scenario", |r| r.per_scenario.clear()),
    ];
    for &(label, mutate) in mismatch_mutations {
        let mut bad = boosted.clone();
        mutate(&mut bad);
        let cmp = compare_reports(&single_cold, &bad, ARM_WHOLE_SYSTEM, &pol);
        assert_eq!(
            cmp.verdict,
            GateVerdict::Discard,
            "expected DISCARD on {label} mismatch, got KEEP:\n{}",
            format_comparison_table(&cmp)
        );
    }
}

#[derive(Default)]
struct CameraAuditAccum {
    audit: StockObsAudit,
    oob_commands: u32,
    slew_over: u32,
    notch_hits: u32,
    bad_roi: u32,
    nonzero_axial_action: u32,
}

impl CameraAuditAccum {
    fn merge_audit(&mut self, a: StockObsAudit) {
        self.audit.steps += a.steps;
        self.audit.face_detections_fed += a.face_detections_fed;
        self.audit.eye_detections_fed += a.eye_detections_fed;
        self.audit.body_detections_fed += a.body_detections_fed;
        self.audit.pdaf_zones_fed += a.pdaf_zones_fed;
        self.audit.pdaf_active_steps += a.pdaf_active_steps;
        self.audit.luma_grids_fed += a.luma_grids_fed;
        self.audit.fv_mid_fed += a.fv_mid_fed;
        self.audit.patch_tracks_fed += a.patch_tracks_fed;
        self.audit.area_23_fed += a.area_23_fed;
        self.audit.nonzero_axial_steps += a.nonzero_axial_steps;
        self.audit.obstacle_mask_steps += a.obstacle_mask_steps;
    }
}

struct AuditingStockRepro {
    inner: StockReproTrackingController,
    ctx: Option<TrackingEpisodeCtx>,
    sink: Arc<Mutex<BTreeMap<String, CameraAuditAccum>>>,
}

impl AuditingStockRepro {
    fn flush(&mut self) {
        if let Some(ctx) = self.ctx {
            let mut map = self.sink.lock().expect("audit lock");
            let entry = map.entry(ctx.profile.id.as_str().to_owned()).or_default();
            entry.merge_audit(self.inner.obs_audit());
        }
    }
}

impl Drop for AuditingStockRepro {
    fn drop(&mut self) {
        self.flush();
    }
}

impl TrackingController for AuditingStockRepro {
    fn info(&self) -> TrackingArmInfo {
        TrackingArmInfo {
            id: "stock_repro_audit".to_owned(),
            display_name: "Audited stock_repro probe".to_owned(),
            is_oracle: false,
            backend_tag: "audit".to_owned(),
        }
    }

    fn reset(&mut self, ctx: &TrackingEpisodeCtx) {
        self.flush();
        self.ctx = Some(*ctx);
        self.inner.reset(ctx);
    }

    fn run_preview(&mut self, ctx: &TrackingEpisodeCtx, ev: f64) -> (f64, f64) {
        self.inner.run_preview(ctx, ev)
    }

    fn prepare_roi(&mut self, vobs: &CausalVisionObs<'_>) -> CausalRoiRequest {
        self.inner.prepare_roi(vobs)
    }

    fn requested_substep_hz(&self) -> Option<f64> {
        self.inner.requested_substep_hz()
    }

    fn step(&mut self, obs: &CausalTrackingObs<'_>) -> TrackingAction {
        let act_out = self.inner.step(obs);
        if let Some(ctx) = self.ctx {
            let a = ctx.profile.actuator();
            let mut oob = 0u32;
            let mut slew = 0u32;
            let mut notch = 0u32;
            let check_pos = |p: i32| u32::from(p < a.pos_min_steps || p > a.pos_max_steps);
            let check_pps = |pps: u16| -> (u32, u32) {
                let s = u32::from(pps > ctx.max_legal_pps);
                let n = u32::from(
                    self.inner.family() == StockAfFamily::PanasonicVenus
                        && (PANASONIC_NOTCH_LO_PPS..=PANASONIC_NOTCH_HI_PPS).contains(&pps),
                );
                (s, n)
            };
            match act_out.command {
                AfCommand::MoveTo {
                    target_pulse,
                    max_pps,
                    ..
                } => {
                    oob += check_pos(target_pulse);
                    let (s, n) = check_pps(max_pps);
                    slew += s;
                    notch += n;
                }
                AfCommand::MoveVia {
                    via_pulse,
                    target_pulse,
                    max_pps,
                } => {
                    oob += check_pos(via_pulse) + check_pos(target_pulse);
                    let (s, n) = check_pps(max_pps);
                    slew += s;
                    notch += n;
                }
                AfCommand::MoveAndFinish {
                    via_pulse,
                    target_pulse,
                    max_pps,
                    ..
                } => {
                    oob += check_pos(target_pulse) + via_pulse.map_or(0, check_pos);
                    let (s, n) = check_pps(max_pps);
                    slew += s;
                    notch += n;
                }
                AfCommand::Capture { .. } | AfCommand::Finish(_) => {}
            }
            let r = act_out.reported_roi;
            let bad_roi = u32::from(
                r.iter().any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
                    || r[0] >= r[2]
                    || r[1] >= r[3],
            );
            let nz_ax = u32::from(act_out.axial_shift_target_um != 0.0);
            if oob + slew + notch + bad_roi + nz_ax > 0 {
                let mut map = self.sink.lock().expect("audit lock");
                let entry = map.entry(ctx.profile.id.as_str().to_owned()).or_default();
                entry.oob_commands += oob;
                entry.slew_over += slew;
                entry.notch_hits += notch;
                entry.bad_roi += bad_roi;
                entry.nonzero_axial_action += nz_ax;
            }
        }
        act_out
    }
}

fn assert_scorecard_finite(sc: &gr_sim_eval::tracking_bench::TrackingScorecard, label: &str) {
    for (k, v) in [
        ("composite_score", sc.composite_score),
        ("sharp_pct", sc.sharp_pct),
        ("held_pct", sc.held_pct),
        ("unidentified_pct", sc.unidentified_pct),
        ("unsettled_pct", sc.unsettled_pct),
        ("drops_per_100", sc.drops_per_100),
        ("swaps_per_100", sc.swaps_per_100),
        ("unresolved_loss_rate", sc.unresolved_loss_rate),
        ("visible_hunt_pct", sc.visible_hunt_pct),
        ("energy_mj_per_sec", sc.energy_mj_per_sec),
        ("shots_per_charge", sc.shots_per_charge),
        ("max_preview_duty_pct", sc.max_preview_duty_pct),
        ("max_thermal_duty_pct", sc.max_thermal_duty_pct),
    ] {
        assert!(v.is_finite(), "{label}: non-finite {k}={v}");
    }
    for (k, opt) in [
        ("id_ms_p50", sc.id_ms_p50),
        ("settle_ms_p50", sc.settle_ms_p50),
        ("settle_ms_p95", sc.settle_ms_p95),
        ("relock_ms_p50", sc.relock_ms_p50),
        ("rms_depth_err_cm", sc.rms_depth_err_cm),
        ("stop_overshoot_um_p95", sc.stop_overshoot_um_p95),
        ("tap_drift_px_p95", sc.tap_drift_px_p95),
        ("flat_false_lock_pct", sc.flat_false_lock_pct),
    ] {
        if let Some(v) = opt {
            assert!(v.is_finite(), "{label}: non-finite {k}={v}");
        }
    }
}

#[test]
fn stock_repro_all_11_families_provenance_verified_profiles_and_capability_gating() {
    // 1. Exact family, provenance, and descriptor mapping for all 11 benchmark cameras + 12th alias.
    let expected = [
        (
            "ricoh_gr4",
            StockAfFamily::RicohGr,
            StockProvenance::FirmwareVerified,
            true,
            false,
        ),
        (
            "ricoh_gr3",
            StockAfFamily::RicohGr,
            StockProvenance::FirmwareVerified,
            true,
            false,
        ),
        (
            "ricoh_gr3x",
            StockAfFamily::RicohGr,
            StockProvenance::FirmwareVerified,
            true,
            false,
        ),
        (
            "fuji_x100vi",
            StockAfFamily::FujiXProc5,
            StockProvenance::FirmwarePlusSpec,
            true,
            true,
        ),
        (
            "fuji_xt30iii",
            StockAfFamily::FujiXProc5,
            StockProvenance::FirmwarePlusSpec,
            true,
            true,
        ),
        (
            "fuji_xt30iii_xc15_45",
            StockAfFamily::FujiXProc5,
            StockProvenance::FirmwarePlusSpec,
            true,
            true,
        ),
        (
            "ref_ff_dualpixel",
            StockAfFamily::RefDualPixel,
            StockProvenance::ReferenceLiterature,
            true,
            true,
        ),
        (
            "ref_compact_cdaf",
            StockAfFamily::RefCompactCdaf,
            StockProvenance::ReferenceLiterature,
            false,
            false,
        ),
        (
            "panasonic_gm1_12_32",
            StockAfFamily::PanasonicVenus,
            StockProvenance::FirmwareVerified,
            false,
            false,
        ),
        (
            "panasonic_gm1_12_32_tele",
            StockAfFamily::PanasonicVenus,
            StockProvenance::FirmwareVerified,
            false,
            false,
        ),
        (
            "panasonic_gm5_12_32",
            StockAfFamily::PanasonicVenus,
            StockProvenance::FirmwareVerified,
            true,
            false,
        ),
        (
            "panasonic_gm5_12_32_tele",
            StockAfFamily::PanasonicVenus,
            StockProvenance::FirmwareVerified,
            true,
            false,
        ),
    ];

    for verified in [false, true] {
        for &(id, fam, prov, eye, dnn) in &expected {
            let cams = resolve_tracking_cameras_with_profiles(id, verified).expect(id);
            let cam = cams[0];
            if verified {
                assert_eq!(
                    &cam,
                    profiles::verified::verified_profile_by_id(id).expect("verified preset")
                );
            }
            let (dfam, desc) = stock_descriptor_for_profile(&cam, verified);
            assert_eq!(dfam, fam, "{id} family");
            assert_eq!(desc.profile_id, id);
            assert_eq!(desc.provenance, prov, "{id} provenance");
            assert_eq!(desc.has_eye_af, eye, "{id} eye");
            assert_eq!(desc.has_subject_dnn, dnn, "{id} dnn");
            assert!(!desc.uses_obstacle_mask);
            assert!(!desc.uses_axial_ibis);

            let mut ctrl = StockReproTrackingController::new(verified, FujiAfcCustomSet::Set1);
            assert!(!ctrl.info().is_oracle);
            ctrl.reset(&TrackingEpisodeCtx {
                profile: cam,
                aperture_f: cam.lens.min_f_number,
                um_per_pulse: cam.lens.image_plane_um_per_step,
                ambient_temp_c: 22.0,
                max_legal_pps: cam.actuator().max_velocity_sps,
                shooting_mode: ShootingMode::AfContinuous,
                native_hz: native_af_readout_hz(&cam),
                initial_tap_xy: None,
                preview_lead_ms: 100.0,
                axial_enabled: true,
            });
            let af = ctrl.stock_camera_af().expect("instantiated StockCameraAf");
            match fam {
                StockAfFamily::RicohGr => assert!(af.as_ricoh().is_some()),
                StockAfFamily::PanasonicVenus => assert!(af.as_panasonic().is_some()),
                StockAfFamily::FujiXProc5 => assert!(af.as_fuji().is_some()),
                StockAfFamily::RefDualPixel => assert!(af.as_ref_dual_pixel().is_some()),
                StockAfFamily::RefCompactCdaf => assert!(af.as_ref_compact_cdaf().is_some()),
            }
            assert_eq!(af.descriptor().provenance, prov);
            assert_eq!(
                serde_json::to_value(fam).expect("serialize family"),
                serde_json::Value::String(fam.slug().to_owned()),
                "{id}: StockAfFamily serde name must match slug()"
            );
        }
    }

    // 2. Exact verified physical constants & Fuji AF-C Custom Set boundary parser.
    let ver_all = resolve_tracking_cameras_with_profiles("all", true).expect("verified all");
    assert_eq!(ver_all.len(), 11);
    let by_id = |id: &str| {
        ver_all
            .iter()
            .find(|c| c.id.as_str() == id)
            .unwrap_or_else(|| panic!("missing {id}"))
    };
    assert_eq!(by_id("ricoh_gr3").actuator().max_velocity_sps, 1_500);
    assert_eq!(by_id("ricoh_gr3x").actuator().max_velocity_sps, 2_000);
    assert_eq!(by_id("ricoh_gr4").actuator().max_velocity_sps, 2_500);
    assert_eq!(by_id("ricoh_gr3").actuator().backlash_steps, 5.0);
    assert_eq!(by_id("ricoh_gr3x").actuator().backlash_steps, 5.0);
    assert_eq!(by_id("ricoh_gr4").actuator().backlash_steps, 5.0);
    assert_eq!(
        by_id("panasonic_gm1_12_32").actuator().max_velocity_sps,
        28_800
    );
    assert!((by_id("panasonic_gm1_12_32").lens.image_plane_um_per_step - 1.261).abs() < 1e-6);
    assert!(
        (by_id("panasonic_gm1_12_32_tele")
            .lens
            .image_plane_um_per_step
            - 1.408)
            .abs()
            < 1e-6
    );
    let x100_mm_s = f64::from(by_id("fuji_x100vi").actuator().max_velocity_sps)
        * by_id("fuji_x100vi").lens.image_plane_um_per_step
        * 1e-3;
    let xt30_mm_s = f64::from(by_id("fuji_xt30iii").actuator().max_velocity_sps)
        * by_id("fuji_xt30iii").lens.image_plane_um_per_step
        * 1e-3;
    assert!((x100_mm_s - 16.884).abs() < 0.05);
    assert!((xt30_mm_s - 43.4).abs() < 0.05);

    assert_eq!(
        fuji_afc_set_from_index(1).expect("1"),
        FujiAfcCustomSet::Set1
    );
    assert_eq!(
        fuji_afc_set_from_index(5).expect("5"),
        FujiAfcCustomSet::Set5
    );
    assert!(fuji_afc_set_from_index(0).is_err());
    assert!(fuji_afc_set_from_index(6).is_err());

    // 3. Zero-leakage & strict 0%-PDAF rejection: bogus PDAF injected into GM1 is dropped and
    //    produces the exact same command/ROI as empty PDAF.
    let gm1 = profiles::verified::PANASONIC_GM1_12_32;
    let rgb = [128u8; LV_RGB_BYTES];
    let pcells = [PhaseCellObs::INVALID; 256];
    let ccells = [ContrastCellObs::isotropic(0.1, 0.1, 0.5, 0.005); 256];
    let cdaf = CdafSample {
        fv_hi: 0.1,
        fv_lo: 0.12,
        luma: 0.5,
        noise_floor_est: 0.005,
        detail: None,
    };
    let bogus_pd = [PdafZoneSample {
        zone_id: 0,
        in_pdaf_region: true,
        phase_defocus_um: 900.0,
        confidence: 0.99,
        contrast_l: 40.0,
        contrast_r: 40.0,
        sigma_um: 3.0,
        pkr: 5.0,
        hv_ratio: 0.9,
        clipped_fraction: 0.0,
        roi_weight: 1.0,
    }];
    let step_gm1 = |zones: &[PdafZoneSample]| -> (TrackingAction, StockObsAudit) {
        let mut c = StockReproTrackingController::new(true, FujiAfcCustomSet::Set1);
        c.reset(&TrackingEpisodeCtx {
            profile: gm1,
            aperture_f: gm1.lens.min_f_number,
            um_per_pulse: gm1.lens.image_plane_um_per_step,
            ambient_temp_c: 22.0,
            max_legal_pps: gm1.actuator().max_velocity_sps,
            shooting_mode: ShootingMode::AfContinuous,
            native_hz: 240.0,
            initial_tap_xy: None,
            preview_lead_ms: 0.0,
            axial_enabled: true,
        });
        let roi = [0.42, 0.36, 0.58, 0.54];
        let _ = c.prepare_roi(&CausalVisionObs {
            frame_index: 0,
            t_delivery_ms: 5.0,
            frame_dt_ms: 4.167,
            gyro_rad_s: [0.0, 0.0],
            tap_request_xy: None,
            prev_roi_xyxy: roi,
            rgb_128x96: &rgb,
        });
        let act = c.step(&CausalTrackingObs {
            frame_index: 0,
            t_delivery_ms: 5.0,
            frame_dt_ms: 4.167,
            commanded_pulse: 100,
            motor_dir: MotorDir::Near,
            lens_moving: false,
            z_axial_shift_um: 0.0,
            ev: 8.0,
            aperture_f: gm1.lens.min_f_number,
            gyro_rad_s: [0.0, 0.0],
            tap_request_xy: None,
            roi_xyxy: roi,
            rgb_128x96: &rgb,
            phase_cells: &pcells,
            contrast_cells: &ccells,
            unmasked_peaks: &[],
            unmasked_peak_width_px: 1.5,
            unmasked_saturated: false,
            unmasked_cdaf: cdaf,
            unmasked_fv_mid: 0.11,
            unmasked_pdaf_zones: zones,
            in_pdaf_fraction: 0.0,
            cross_zone_reads: [None; MAX_CROSS_ZONE_ANCHORS],
        });
        (act, c.obs_audit())
    };
    let (a_empty, aud_empty) = step_gm1(&[]);
    let (a_bogus, aud_bogus) = step_gm1(&bogus_pd);
    assert_eq!(a_empty.command, a_bogus.command);
    assert_eq!(a_empty.reported_roi, a_bogus.reported_roi);
    assert_eq!(aud_empty, aud_bogus);
    assert_eq!(aud_bogus.pdaf_zones_fed, 0);

    // 3b. Instantaneous readout alignment: verified GM1 240 Hz AF-S fly-by over a symmetric
    //     contrast peak (100-pulse stride, matching 24,000 pps / 240 Hz) must lock on `p_star`
    //     with zero half-stride (`50`-pulse) mid-exposure lag bias.
    {
        let mut c = StockReproTrackingController::new(true, FujiAfcCustomSet::Set1);
        c.reset(&TrackingEpisodeCtx {
            profile: gm1,
            aperture_f: gm1.lens.min_f_number,
            um_per_pulse: gm1.lens.image_plane_um_per_step,
            ambient_temp_c: 22.0,
            max_legal_pps: gm1.actuator().max_velocity_sps,
            shooting_mode: ShootingMode::AfSingle,
            native_hz: 240.0,
            initial_tap_xy: Some([0.5, 0.5]),
            preview_lead_ms: 0.0,
            axial_enabled: false,
        });
        let dt_ms = 1000.0 / 240.0;
        let roi = [0.42, 0.36, 0.58, 0.54];
        let lash = gm1.actuator().backlash_steps.round() as i32;
        let p_star = 500_i32;
        let mut p_mot = 100_i32;
        let mut p_opt = 100_i32;
        let mut dir = MotorDir::Near;
        let mut locked_opt = None;
        for fi in 0..40_usize {
            let t_ms = ((fi + 1) as f64) * dt_ms;
            let tap = if fi == 0 { Some([0.5, 0.5]) } else { None };
            let _ = c.prepare_roi(&CausalVisionObs {
                frame_index: fi,
                t_delivery_ms: t_ms,
                frame_dt_ms: dt_ms,
                gyro_rad_s: [0.0, 0.0],
                tap_request_xy: tap,
                prev_roi_xyxy: roi,
                rgb_128x96: &rgb,
            });
            let d = f64::from(p_opt - p_star);
            let fv = 0.02 + 0.80 / (1.0 + (d / 140.0).powi(2));
            let fv_cells = [ContrastCellObs::isotropic(fv, fv, 0.5, 0.005); 256];
            let act = c.step(&CausalTrackingObs {
                frame_index: fi,
                t_delivery_ms: t_ms,
                frame_dt_ms: dt_ms,
                commanded_pulse: p_mot,
                motor_dir: dir,
                lens_moving: false,
                z_axial_shift_um: 0.0,
                ev: 10.0,
                aperture_f: gm1.lens.min_f_number,
                gyro_rad_s: [0.0, 0.0],
                tap_request_xy: tap,
                roi_xyxy: roi,
                rgb_128x96: &rgb,
                phase_cells: &pcells,
                contrast_cells: &fv_cells,
                unmasked_peaks: &[],
                unmasked_peak_width_px: 1.5,
                unmasked_saturated: false,
                unmasked_cdaf: CdafSample {
                    fv_hi: fv,
                    fv_lo: fv,
                    luma: 0.5,
                    noise_floor_est: 0.005,
                    detail: None,
                },
                unmasked_fv_mid: fv,
                unmasked_pdaf_zones: &[],
                in_pdaf_fraction: 0.0,
                cross_zone_reads: [None; MAX_CROSS_ZONE_ANCHORS],
            });
            match act.command {
                AfCommand::MoveTo { target_pulse, .. } => {
                    let step = (target_pulse - p_mot).signum() * 100;
                    let next = (p_mot + step)
                        .clamp(gm1.actuator().pos_min_steps, gm1.actuator().pos_max_steps);
                    if next > p_mot {
                        p_opt = p_opt.max(next);
                        dir = MotorDir::Near;
                    } else if next < p_mot {
                        p_opt = p_opt.min(next + lash);
                        dir = MotorDir::Far;
                    }
                    p_mot = next;
                }
                AfCommand::MoveAndFinish {
                    target_pulse,
                    status: AfStatus::Locked,
                    ..
                } => {
                    let final_opt = if target_pulse > p_mot {
                        p_opt.max(target_pulse)
                    } else if target_pulse < p_mot {
                        p_opt.min(target_pulse + lash)
                    } else {
                        p_opt
                    };
                    locked_opt = Some(final_opt);
                    break;
                }
                _ => {}
            }
        }
        let got = locked_opt.expect("verified GM1 AF-S should lock on symmetric 240 Hz peak");
        assert!(
            (got - p_star).abs() <= 2,
            "verified GM1 240 Hz fly-by peak biased: got {got}, expected {p_star} (100-pulse stride)"
        );
    }

    // 4. Live capability-gating, resonance-notch, bounds, and zero-axial/zero-mask audit
    //    across all 5 families (including GM1 vs GM5) with `AutoIbisVernier` enabled.
    let sink: Arc<Mutex<BTreeMap<String, CameraAuditAccum>>> =
        Arc::new(Mutex::new(BTreeMap::new()));
    let sink_f = Arc::clone(&sink);
    let factory = move || -> Box<dyn TrackingController> {
        Box::new(AuditingStockRepro {
            inner: StockReproTrackingController::new(true, FujiAfcCustomSet::Set1),
            ctx: None,
            sink: Arc::clone(&sink_f),
        })
    };
    let probe_cams = resolve_tracking_cameras_with_profiles(
        "ricoh_gr4,panasonic_gm1_12_32,panasonic_gm5_12_32,fuji_xt30iii,ref_ff_dualpixel,ref_compact_cdaf",
        true,
    )
    .expect("probe cams");
    let rep = run_tracking_benchmark_with_custom(
        &TrackingBenchConfig {
            cameras: probe_cams,
            scene_source: manifest_offline_source(),
            scenarios: vec![
                TrackingScenario::ErraticSprintAndStop,
                TrackingScenario::TapMidground,
            ],
            trials_per_scenario: 1,
            verified_profiles: true,
            axial_shift: AxialShiftPolicy::AutoIbisVernier,
            include_oracle: false,
            threads: 4,
            ..TrackingBenchConfig::default()
        },
        &[&factory as &CustomArmFactory],
    )
    .expect("audit run");
    assert_eq!(rep.holdout_files_touched, 0);
    // Audited wrapper must match the built-in `stock_repro` arm bit-for-bit.
    assert_eq!(
        rep.arm_scorecard(ARM_STOCK_REPRO),
        rep.arm_scorecard("stock_repro_audit")
    );

    let map = sink.lock().expect("audit lock");
    for (cid, acc) in map.iter() {
        assert_eq!(acc.oob_commands, 0, "{cid} OOB command");
        assert_eq!(acc.slew_over, 0, "{cid} slew over cap");
        assert_eq!(acc.notch_hits, 0, "{cid} Panasonic resonance notch hit");
        assert_eq!(acc.bad_roi, 0, "{cid} invalid ROI");
        assert_eq!(acc.nonzero_axial_action, 0, "{cid} axial IBIS commanded");
        assert_eq!(acc.audit.nonzero_axial_steps, 0, "{cid} axial step");
        assert_eq!(acc.audit.obstacle_mask_steps, 0, "{cid} obstacle mask");
        assert!(acc.audit.fv_mid_fed > 0, "{cid} missing 3-band fv_mid");
        assert!(acc.audit.face_detections_fed > 0, "{cid} missing faces");
    }
    for cid in [
        "panasonic_gm1_12_32",
        "panasonic_gm5_12_32",
        "ref_compact_cdaf",
    ] {
        assert_eq!(map[cid].audit.pdaf_zones_fed, 0, "{cid} got PDAF");
        assert_eq!(map[cid].audit.pdaf_active_steps, 0, "{cid} PDAF active");
    }
    for cid in ["ricoh_gr4", "fuji_xt30iii", "ref_ff_dualpixel"] {
        assert!(map[cid].audit.pdaf_zones_fed > 0, "{cid} missing PDAF");
        assert!(
            map[cid].audit.pdaf_active_steps > 0,
            "{cid} never activated PDAF"
        );
    }
    for cid in ["panasonic_gm1_12_32", "ref_compact_cdaf"] {
        assert_eq!(map[cid].audit.eye_detections_fed, 0, "{cid} got eye boxes");
    }
    // `PersonActor` faces on the 128x96 live-view are clamped to `scale <= 1.85` (~23x19 px skin
    // below the hair cap), just under `ClassicalMaskBackend`'s 24x20 px ocular Nyquist gate.
    // Probe `has_eye_af` gating across all 6 probe cameras on an identical resolved 36x36 px
    // portrait (with bilateral dark pupils and attached torso) so both positive and negative
    // capability gates are exercised on the same frame.
    let mut closeup = [0u8; LV_RGB_BYTES];
    for y in 0..LV_HEIGHT {
        for x in 0..LV_WIDTH {
            let px = if (46..82).contains(&x) && (18..54).contains(&y) {
                let in_eye =
                    ((56..59).contains(&x) || (69..72).contains(&x)) && (32..35).contains(&y);
                if in_eye {
                    [22, 20, 20]
                } else {
                    [214, 164, 132]
                }
            } else if (34..94).contains(&x) && (54..90).contains(&y) {
                [38, 56, 108]
            } else {
                [88, 104, 118]
            };
            let o = (y * LV_WIDTH + x) * 3;
            closeup[o..o + 3].copy_from_slice(&px);
        }
    }
    for (cid, expect_eyes) in [
        ("ricoh_gr4", true),
        ("panasonic_gm5_12_32", true),
        ("fuji_xt30iii", true),
        ("ref_ff_dualpixel", true),
        ("panasonic_gm1_12_32", false),
        ("ref_compact_cdaf", false),
    ] {
        let cam = resolve_tracking_cameras_with_profiles(cid, true).expect("cam")[0];
        let mut c = StockReproTrackingController::new(true, FujiAfcCustomSet::Set1);
        c.reset(&TrackingEpisodeCtx {
            profile: cam,
            aperture_f: cam.lens.min_f_number,
            um_per_pulse: cam.lens.image_plane_um_per_step,
            ambient_temp_c: 22.0,
            max_legal_pps: cam.actuator().max_velocity_sps,
            shooting_mode: ShootingMode::AfContinuous,
            native_hz: 60.0,
            initial_tap_xy: None,
            preview_lead_ms: 0.0,
            axial_enabled: true,
        });
        let roi = [0.36, 0.19, 0.64, 0.56];
        let _ = c.prepare_roi(&CausalVisionObs {
            frame_index: 0,
            t_delivery_ms: 16.7,
            frame_dt_ms: 16.7,
            gyro_rad_s: [0.0, 0.0],
            tap_request_xy: None,
            prev_roi_xyxy: roi,
            rgb_128x96: &closeup,
        });
        let _ = c.step(&CausalTrackingObs {
            frame_index: 0,
            t_delivery_ms: 16.7,
            frame_dt_ms: 16.7,
            commanded_pulse: 100,
            motor_dir: MotorDir::Near,
            lens_moving: false,
            z_axial_shift_um: 0.0,
            ev: 8.0,
            aperture_f: cam.lens.min_f_number,
            gyro_rad_s: [0.0, 0.0],
            tap_request_xy: None,
            roi_xyxy: roi,
            rgb_128x96: &closeup,
            phase_cells: &pcells,
            contrast_cells: &ccells,
            unmasked_peaks: &[],
            unmasked_peak_width_px: 1.5,
            unmasked_saturated: false,
            unmasked_cdaf: cdaf,
            unmasked_fv_mid: 0.11,
            unmasked_pdaf_zones: &[],
            in_pdaf_fraction: 0.0,
            cross_zone_reads: [None; MAX_CROSS_ZONE_ANCHORS],
        });
        let aud = c.obs_audit();
        assert!(aud.face_detections_fed > 0, "{cid} missing close-up face");
        if expect_eyes {
            assert!(
                aud.eye_detections_fed >= 2,
                "{cid} missing close-up bilateral eye boxes (got {})",
                aud.eye_detections_fed
            );
        } else {
            assert_eq!(aud.eye_detections_fed, 0, "{cid} got close-up eye boxes");
        }
    }
    for cid in [
        "ricoh_gr4",
        "panasonic_gm1_12_32",
        "panasonic_gm5_12_32",
        "ref_compact_cdaf",
    ] {
        assert_eq!(map[cid].audit.body_detections_fed, 0, "{cid} got body DNN");
    }
    assert!(map["ricoh_gr4"].audit.luma_grids_fed > 0);
    assert_eq!(map["ricoh_gr4"].audit.patch_tracks_fed, 0);
    assert_eq!(map["fuji_xt30iii"].audit.luma_grids_fed, 0);
    assert!(map["panasonic_gm1_12_32"].audit.patch_tracks_fed > 0);
    assert!(map["fuji_xt30iii"].audit.patch_tracks_fed > 0);
    assert!(map["ref_compact_cdaf"].audit.patch_tracks_fed > 0);
}

#[test]
fn stock_repro_verified_22c_and_cold_bounds_ordering_schema_and_determinism() {
    // 1. All 11 cameras x 12 scenarios under `verified_profiles: true` at 22 C and -5 C:
    //    zero OOB/slew/duty/NaN, honest thermal accounting, provenance in JSON/text/MD.
    let run_ver = |temp_c: f64| {
        run_tracking_benchmark(&TrackingBenchConfig {
            // Pass standard roster with `verified_profiles: true` to confirm runner auto-resolves.
            cameras: resolve_tracking_cameras("all").expect("all 11"),
            scene_source: manifest_offline_source(),
            scenarios: TrackingScenario::ALL.to_vec(),
            trials_per_scenario: 1,
            ambient_temp_c: temp_c,
            verified_profiles: true,
            include_oracle: true,
            threads: 8,
            ..TrackingBenchConfig::default()
        })
        .expect("verified 11x12")
    };
    let ver_22 = run_ver(22.0);
    let ver_cold = run_ver(-5.0);
    for (tag, rep) in [("22C", &ver_22), ("-5C", &ver_cold)] {
        assert_eq!(rep.holdout_files_touched, 0);
        assert!(rep.verified_profiles);
        assert_eq!(rep.fuji_afc_set, FujiAfcCustomSet::Set1);
        assert_eq!(rep.stock_repro_descriptors.len(), 11);
        assert_eq!(rep.stock_repro_deltas.len(), 11);
        assert_eq!(rep.per_camera_scenario.len(), rep.arms.len() * 11 * 12);
        for row in rep
            .per_camera
            .iter()
            .filter(|r| r.arm_id == ARM_STOCK_REPRO)
        {
            assert!(row.stock_family.is_some());
            assert!(row.stock_provenance.is_some());
            assert!(row.stock_short_label.is_some());
            let sc = &row.scorecard;
            assert_eq!(sc.slew_violations, 0, "{tag} {} slew", row.camera_id);
            assert_eq!(sc.duty_violations, 0, "{tag} {} duty", row.camera_id);
            assert_eq!(
                sc.safety_violations, sc.thermal_violations,
                "{tag} {} non-thermal safety violation",
                row.camera_id
            );
            assert_scorecard_finite(sc, &format!("{tag}/{}", row.camera_id));
        }
    }
    let summary = format_tracking_summary_table(&ver_22);
    let md = format_tracking_markdown(&ver_22);
    for needle in [
        "stock_repro",
        "firmware_verified",
        "firmware_plus_spec",
        "reference_literature",
    ] {
        assert!(summary.contains(needle), "summary missing {needle}");
        assert!(md.contains(needle), "markdown missing {needle}");
    }
    assert!(summary.contains("profiles=verified"));

    // 2. Single-camera `--camera fuji_xt30iii` matches `--camera all` slice bit-for-bit,
    //    and repeat run (`threads=1` vs `threads=4`) is byte-identical JSON.
    let single_all = run_tracking_benchmark(&TrackingBenchConfig {
        cameras: resolve_tracking_cameras_with_profiles("fuji_xt30iii", true).expect("xt30"),
        scene_source: manifest_offline_source(),
        scenarios: TrackingScenario::ALL.to_vec(),
        trials_per_scenario: 1,
        verified_profiles: true,
        include_oracle: true,
        threads: 4,
        ..TrackingBenchConfig::default()
    })
    .expect("single all");
    assert_eq!(
        ver_22.camera_scorecard(ARM_STOCK_REPRO, "fuji_xt30iii"),
        single_all.camera_scorecard(ARM_STOCK_REPRO, "fuji_xt30iii")
    );
    for scen in TrackingScenario::ALL {
        assert_eq!(
            ver_22.camera_scenario_row(ARM_STOCK_REPRO, "fuji_xt30iii", scen),
            single_all.camera_scenario_row(ARM_STOCK_REPRO, "fuji_xt30iii", scen)
        );
    }
    let det_cfg = TrackingBenchConfig {
        cameras: resolve_tracking_cameras_with_profiles("fuji_xt30iii", true).expect("xt30"),
        scene_source: manifest_offline_source(),
        scenarios: vec![
            TrackingScenario::ErraticSprintAndStop,
            TrackingScenario::TapMidground,
        ],
        trials_per_scenario: 1,
        verified_profiles: true,
        include_oracle: true,
        threads: 1,
        ..TrackingBenchConfig::default()
    };
    let mut det_par = det_cfg.clone();
    det_par.threads = 4;
    let s1 = run_tracking_benchmark(&det_cfg).expect("single t1");
    let s4 = run_tracking_benchmark(&det_par).expect("single t4");
    assert_eq!(
        serde_json::to_string_pretty(&s1).expect("j1"),
        serde_json::to_string_pretty(&s4).expect("j4")
    );

    // 3. Backward-compatible 1.0.0 JSON load (new fields omitted) & fail-closed `--compare`
    //    against `verified_profiles: true`.
    let std_xt30 = run_tracking_benchmark(&TrackingBenchConfig {
        cameras: resolve_tracking_cameras("fuji_xt30iii").expect("xt30 std"),
        scene_source: manifest_offline_source(),
        scenarios: vec![TrackingScenario::TapMidground],
        trials_per_scenario: 1,
        verified_profiles: false,
        threads: 1,
        ..TrackingBenchConfig::default()
    })
    .expect("std xt30");
    let mut raw_val = serde_json::to_value(&std_xt30).expect("to_value");
    let obj = raw_val.as_object_mut().expect("object");
    for key in [
        "verified_profiles",
        "fuji_afc_set",
        "stock_repro_descriptors",
        "per_camera_scenario",
        "stock_repro_deltas",
    ] {
        obj.remove(key);
    }
    if let Some(arms) = obj.get_mut("arms").and_then(|v| v.as_array_mut()) {
        arms.retain(|row| row["arm"]["id"].as_str() != Some(ARM_STOCK_REPRO));
    }
    for key in ["per_camera", "per_scenario"] {
        if let Some(rows) = obj.get_mut(key).and_then(|v| v.as_array_mut()) {
            rows.retain(|row| row["arm_id"].as_str() != Some(ARM_STOCK_REPRO));
        }
    }
    let legacy: TrackingBenchReport = serde_json::from_value(raw_val).expect("legacy 1.0.0 load");
    assert!(!legacy.verified_profiles);
    assert_eq!(legacy.fuji_afc_set, FujiAfcCustomSet::Set1);
    assert!(legacy.arm_scorecard(ARM_STOCK_REPRO).is_none());
    let mut std_boost = std_xt30.clone();
    for a in &mut std_boost.arms {
        if a.arm.id == ARM_WHOLE_SYSTEM {
            a.overall.composite_score += 2.0;
        }
    }
    let pol = HillclimbGatePolicy::default();
    let cmp_ok = compare_reports(&legacy, &std_boost, ARM_WHOLE_SYSTEM, &pol);
    assert_eq!(cmp_ok.verdict, GateVerdict::Keep);
    let repro_row = cmp_ok
        .arm_rows
        .iter()
        .find(|r| r.arm_id == ARM_STOCK_REPRO)
        .expect("candidate stock_repro arm row");
    assert!(repro_row.baseline_composite.is_none());
    assert!(repro_row.delta_composite.is_none());
    assert!(cmp_ok.beats_faithful_stock.is_some());
    assert!(format_comparison_table(&cmp_ok).contains("beats_faithful_stock="));

    let ver_xt30 = run_tracking_benchmark(&TrackingBenchConfig {
        cameras: resolve_tracking_cameras_with_profiles("fuji_xt30iii", true).expect("xt30 ver"),
        scene_source: manifest_offline_source(),
        scenarios: vec![TrackingScenario::TapMidground],
        trials_per_scenario: 1,
        verified_profiles: true,
        threads: 1,
        ..TrackingBenchConfig::default()
    })
    .expect("ver xt30");
    let cmp_mis = compare_reports(&std_xt30, &ver_xt30, ARM_WHOLE_SYSTEM, &pol);
    assert_eq!(cmp_mis.verdict, GateVerdict::Discard);
    assert!(cmp_mis
        .failure_reasons
        .iter()
        .any(|r| r.contains("verified_profiles")));

    // 4. Distinctive cross-camera behavioral ordering:
    //    (a) GR4 > GR3 on corner/hybrid `whip_pan_and_corner_reframe`.
    let gr_corner = run_tracking_benchmark(&TrackingBenchConfig {
        cameras: resolve_tracking_cameras("ricoh_gr4,ricoh_gr3").expect("gr pair"),
        scene_source: manifest_offline_source(),
        scenarios: vec![TrackingScenario::WhipPanAndCornerReframe],
        trials_per_scenario: 2,
        include_oracle: false,
        threads: 4,
        ..TrackingBenchConfig::default()
    })
    .expect("gr corner");
    let gr4_sc = gr_corner
        .camera_scorecard(ARM_STOCK_REPRO, "ricoh_gr4")
        .expect("gr4");
    let gr3_sc = gr_corner
        .camera_scorecard(ARM_STOCK_REPRO, "ricoh_gr3")
        .expect("gr3");
    assert!(
        gr4_sc.sharp_pct > gr3_sc.sharp_pct && gr4_sc.composite_score > gr3_sc.composite_score,
        "expected GR4 > GR3 on corner/hybrid: gr4=({:.2}, {:.1}%) gr3=({:.2}, {:.1}%)",
        gr4_sc.composite_score,
        gr4_sc.sharp_pct,
        gr3_sc.composite_score,
        gr3_sc.sharp_pct
    );

    //    (b) Ref Dual-Pixel fast settle vs Ref Compact CDAF.
    let dp_set = ver_22
        .camera_scorecard(ARM_STOCK_REPRO, "ref_ff_dualpixel")
        .and_then(|s| s.settle_ms_p50)
        .expect("dp settle");
    let cdaf_set = ver_22
        .camera_scorecard(ARM_STOCK_REPRO, "ref_compact_cdaf")
        .and_then(|s| s.settle_ms_p50)
        .expect("cdaf settle");
    assert!(
        dp_set < 80.0 && dp_set < cdaf_set,
        "expected fast Ref DP settle < Ref Compact CDAF: dp={dp_set:.1} cdaf={cdaf_set:.1}"
    );

    //    (c) Fuji X-T30 III (43.4 mm/s) faster settle than X100VI (16.88 mm/s) under verified profiles.
    let xt30_set = ver_22
        .camera_scorecard(ARM_STOCK_REPRO, "fuji_xt30iii")
        .and_then(|s| s.settle_ms_p50)
        .expect("xt30 settle");
    let x100_set = ver_22
        .camera_scorecard(ARM_STOCK_REPRO, "fuji_x100vi")
        .and_then(|s| s.settle_ms_p50)
        .expect("x100 settle");
    assert!(
        xt30_set < x100_set,
        "expected X-T30 III faster settle than X100VI: xt30={xt30_set:.1} x100={x100_set:.1}"
    );

    //    (d) Fuji AF-C Set 2 (TS=3, STS=0) vs Set 3 (TS=2, STS=2) distinct behavior.
    let run_fuji_set = |set: FujiAfcCustomSet| {
        run_tracking_benchmark(&TrackingBenchConfig {
            cameras: resolve_tracking_cameras_with_profiles("fuji_xt30iii", true).expect("xt30"),
            scene_source: manifest_offline_source(),
            scenarios: vec![
                TrackingScenario::ErraticSprintAndStop,
                TrackingScenario::PillarAndCrowdCrossover,
            ],
            trials_per_scenario: 2,
            verified_profiles: true,
            fuji_afc_set: set,
            include_oracle: false,
            threads: 4,
            ..TrackingBenchConfig::default()
        })
        .expect("fuji set")
    };
    let f_s2 = run_fuji_set(FujiAfcCustomSet::Set2);
    let f_s3 = run_fuji_set(FujiAfcCustomSet::Set3);
    let sc_s2 = f_s2.arm_scorecard(ARM_STOCK_REPRO).expect("s2");
    let sc_s3 = f_s3.arm_scorecard(ARM_STOCK_REPRO).expect("s3");
    assert_ne!(sc_s2, sc_s3, "Fuji AF-C Set 2 and Set 3 must differ");
    assert_eq!(
        compare_reports(&f_s2, &f_s3, ARM_WHOLE_SYSTEM, &pol).verdict,
        GateVerdict::Discard
    );

    //    (e) GM5 (face+eye, 1 ms clamped AFC) vs GM1 (face-only, 10 ms unclamped AFC) distinct.
    let gm1_sc = ver_22
        .camera_scorecard(ARM_STOCK_REPRO, "panasonic_gm1_12_32")
        .expect("gm1");
    let gm5_sc = ver_22
        .camera_scorecard(ARM_STOCK_REPRO, "panasonic_gm5_12_32")
        .expect("gm5");
    assert_ne!(gm1_sc.sharp_pct, gm5_sc.sharp_pct, "GM1 vs GM5 must differ");
    assert_ne!(gm1_sc.composite_score, gm5_sc.composite_score);
}
