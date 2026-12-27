//! Deterministic multi-threaded episode runner with strict causal-vs-oracle
//! dispatch, fail-closed holdout enforcement, and invariant verification.

use crate::whole_system::ShootingMode;
use gr_af_core::stock_repro::FujiAfcCustomSet;
use gr_af_core::{AfCommand, CameraProfile, MAX_CROSS_ZONE_ANCHORS};
use gr_sim_world::DatasetSplit;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use super::controllers::{
    CausalOracleCeilingController, CausalRoiRequest, CausalTrackingObs, CausalVisionObs,
    CooperativeMode, CooperativeTrackingController, OracleTrackingController, OracleTrackingHint,
    Stage2Backend, StockTrackingController, TrackingArmInfo, TrackingController,
    TrackingEpisodeCtx,
};
use super::report::{build_tracking_report, TrackingBenchReport};
use super::scorer::{score_episode_trace, EpisodeMeta, EpisodeScore, FrameTraceRecord, ObsFrame};
use super::stock_repro_arm::StockReproTrackingController;
use super::world::{
    build_episode_specs, build_gt_frame, ext_um_to_dist_m, load_tracking_scene_bank,
    observe_cross_zone_point, observe_roi_optics, render_live_view_rgb8, sample_world_frame,
    EpisodeSpec, RoiReadParams, TrackingPlant, TrackingSceneEntry, LV_RGB_BYTES,
};
use super::{apply_verified_profiles, AxialShiftPolicy, TrackingBenchConfig, TrackingBenchError};

/// Thread-safe factory constructing a fresh causal [`TrackingController`] per worker.
pub type CustomArmFactory = dyn Fn() -> Box<dyn TrackingController> + Send + Sync;

#[derive(Clone, Copy)]
enum ArmSpec<'a> {
    Stock,
    StockRepro {
        verified_profiles: bool,
        fuji_afc_set: FujiAfcCustomSet,
    },
    Cooperative(&'a CooperativeMode),
    Custom(&'a CustomArmFactory),
    OracleCeiling,
}

impl ArmSpec<'_> {
    fn instantiate(&self) -> ArmInstance {
        match self {
            Self::Stock => ArmInstance::Causal(Box::new(StockTrackingController::new())),
            Self::StockRepro {
                verified_profiles,
                fuji_afc_set,
            } => ArmInstance::Causal(Box::new(StockReproTrackingController::new(
                *verified_profiles,
                *fuji_afc_set,
            ))),
            Self::Cooperative(m) => {
                ArmInstance::Causal(Box::new(CooperativeTrackingController::new((*m).clone())))
            }
            Self::Custom(f) => ArmInstance::Causal(f()),
            Self::OracleCeiling => {
                ArmInstance::Oracle(Box::new(CausalOracleCeilingController::new()))
            }
        }
    }
}

enum ArmInstance {
    Causal(Box<dyn TrackingController>),
    Oracle(Box<dyn OracleTrackingController>),
}

impl ArmInstance {
    fn info(&self) -> TrackingArmInfo {
        match self {
            Self::Causal(c) => c.info(),
            Self::Oracle(o) => o.info(),
        }
    }

    fn reset(&mut self, ctx: &TrackingEpisodeCtx) {
        match self {
            Self::Causal(c) => c.reset(ctx),
            Self::Oracle(o) => o.reset(ctx),
        }
    }

    fn run_preview(&mut self, ctx: &TrackingEpisodeCtx, ev: f64) -> (f64, f64) {
        match self {
            Self::Causal(c) => c.run_preview(ctx, ev),
            Self::Oracle(_) => (0.0, 0.0),
        }
    }

    fn prepare_roi(
        &mut self,
        vobs: &CausalVisionObs<'_>,
        oracle_roi: Option<[f64; 4]>,
    ) -> CausalRoiRequest {
        match self {
            // Strict zero-leakage boundary: `oracle_roi` is NEVER passed to causal controllers!
            Self::Causal(c) => c.prepare_roi(vobs),
            Self::Oracle(_) => CausalRoiRequest {
                roi_xyxy: oracle_roi.unwrap_or(vobs.prev_roi_xyxy),
                cross_zone_xy: [None; MAX_CROSS_ZONE_ANCHORS],
            },
        }
    }

    fn requested_substep_hz(&self) -> Option<f64> {
        match self {
            Self::Causal(c) => c.requested_substep_hz(),
            Self::Oracle(_) => None,
        }
    }

    fn step(
        &mut self,
        obs: &CausalTrackingObs<'_>,
        hint: &OracleTrackingHint<'_>,
    ) -> super::controllers::TrackingAction {
        match self {
            // Strict zero-leakage boundary: `hint` is NEVER passed to causal controllers!
            Self::Causal(c) => c.step(obs),
            Self::Oracle(o) => o.step(obs, hint),
        }
    }
}

fn build_coop_modes(cfg: &TrackingBenchConfig) -> Vec<CooperativeMode> {
    let mut modes = Vec::new();
    if cfg.include_modular {
        modes.push(CooperativeMode::ModularTrackerOnly);
        modes.push(CooperativeMode::ModularServoOnly);
    }
    modes.push(CooperativeMode::FullWholeSystem(
        Stage2Backend::ZeroWeightClassical,
    ));
    // Sort optional GRMK tiers canonically (nano, small, med) for order-independent reports.
    let mut grmk = cfg.grmk_weights.clone();
    grmk.sort_by_key(|w| w.receipt.tier);
    for w in grmk {
        modes.push(CooperativeMode::FullWholeSystem(Stage2Backend::Grmk(w)));
    }
    modes
}

/// Runs the complete `tracking-bench` suite in deterministic episode order and
/// builds a self-contained, bit-exact reproducible [`TrackingBenchReport`].
pub fn run_tracking_benchmark(
    config: &TrackingBenchConfig,
) -> Result<TrackingBenchReport, TrackingBenchError> {
    run_tracking_benchmark_with_custom(config, &[])
}

/// Runs `tracking-bench` with additional pluggable causal [`TrackingController`]
/// arms evaluated alongside the standard arms under identical physics, unmasked
/// command safety/slew/thermal enforcement, and post-hoc 3D ground-truth scoring.
pub fn run_tracking_benchmark_with_custom(
    config: &TrackingBenchConfig,
    custom_arms: &[&CustomArmFactory],
) -> Result<TrackingBenchReport, TrackingBenchError> {
    // 1. Validate boundary & enforce `--unlock-holdout` BEFORE touching disk.
    let mut resolved_cfg;
    let config = if config.verified_profiles {
        resolved_cfg = config.clone();
        resolved_cfg.cameras = apply_verified_profiles(&config.cameras);
        &resolved_cfg
    } else {
        config
    };
    config.validate()?;
    if config.split == DatasetSplit::LockedHoldout && !config.unlock_holdout {
        return Err(TrackingBenchError::HoldoutSealed);
    }

    // 2. Load split-locked scene/asset bank (zero holdout touches on train/val).
    let bank = load_tracking_scene_bank(
        &config.scene_source,
        config.split,
        config.unlock_holdout,
        config.seed,
    )?;
    if config.split != DatasetSplit::LockedHoldout && bank.holdout_files_touched != 0 {
        return Err(TrackingBenchError::HoldoutSealed);
    }

    // 3. Build deterministic episode schedule and arms.
    let episodes = build_episode_specs(config, &bank);
    let coop_modes = build_coop_modes(config);
    let mut arm_specs: Vec<ArmSpec<'_>> =
        Vec::with_capacity(3 + coop_modes.len() + custom_arms.len());
    arm_specs.push(ArmSpec::Stock);
    arm_specs.push(ArmSpec::StockRepro {
        verified_profiles: config.verified_profiles,
        fuji_afc_set: config.fuji_afc_set,
    });
    for m in &coop_modes {
        arm_specs.push(ArmSpec::Cooperative(m));
    }
    for &f in custom_arms {
        let info = f().info();
        if info.is_oracle {
            return Err(TrackingBenchError::InvalidConfig(format!(
                "custom causal arm '{}' must declare is_oracle == false",
                info.id
            )));
        }
        arm_specs.push(ArmSpec::Custom(f));
    }
    if config.include_oracle {
        arm_specs.push(ArmSpec::OracleCeiling);
    }
    let arm_infos: Vec<TrackingArmInfo> =
        arm_specs.iter().map(|a| a.instantiate().info()).collect();

    // 4. Execute all episodes in parallel; each episode runs all arms against the
    //    exact same per-frame world & sensor noise and writes into a fixed index
    //    so multi-threaded output is bit-exact identical to `--threads 1`.
    let n_ep = episodes.len();
    let n_arms = arm_specs.len();
    let worker_count = config.threads.min(n_ep.max(1)).clamp(1, 64);
    let next_idx = AtomicUsize::new(0);

    let per_ep_scores: Vec<Vec<EpisodeScore>> = if worker_count == 1 {
        let mut ctrls: Vec<ArmInstance> = arm_specs.iter().map(ArmSpec::instantiate).collect();
        let mut rgb_buf = Box::new([0u8; LV_RGB_BYTES]);
        episodes
            .iter()
            .map(|ep| {
                let env = EpisodeRunEnv {
                    profile: &config.cameras[ep.camera_idx],
                    spec: ep,
                    scene: &bank.entries[ep.scene_entry_idx],
                    domain_randomization: config.domain_randomization,
                    ambient_temp_c: config.ambient_temp_c,
                    axial_shift: config.axial_shift,
                };
                run_episode_all_arms(&env, &mut ctrls, &mut rgb_buf)
            })
            .collect()
    } else {
        let mut slots: Vec<Option<Vec<EpisodeScore>>> = vec![None; n_ep];
        let chunk_results: Vec<Vec<(usize, Vec<EpisodeScore>)>> = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(worker_count);
            for _ in 0..worker_count {
                let next_ref = &next_idx;
                let eps_ref = &episodes;
                let cams_ref = &config.cameras;
                let bank_ref = &bank;
                let arms_ref = &arm_specs;
                let dr = config.domain_randomization;
                let temp = config.ambient_temp_c;
                let ax = config.axial_shift;
                handles.push(scope.spawn(move || {
                    let mut ctrls: Vec<ArmInstance> =
                        arms_ref.iter().map(ArmSpec::instantiate).collect();
                    let mut rgb_buf = Box::new([0u8; LV_RGB_BYTES]);
                    let mut local = Vec::new();
                    loop {
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= eps_ref.len() {
                            break;
                        }
                        let ep = &eps_ref[idx];
                        let env = EpisodeRunEnv {
                            profile: &cams_ref[ep.camera_idx],
                            spec: ep,
                            scene: &bank_ref.entries[ep.scene_entry_idx],
                            domain_randomization: dr,
                            ambient_temp_c: temp,
                            axial_shift: ax,
                        };
                        let scored = run_episode_all_arms(&env, &mut ctrls, &mut rgb_buf);
                        local.push((idx, scored));
                    }
                    local
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("tracking-bench worker panicked"))
                .collect()
        });
        for batch in chunk_results {
            for (idx, sc) in batch {
                slots[idx] = Some(sc);
            }
        }
        slots
            .into_iter()
            .map(|s| s.expect("every episode slot populated"))
            .collect()
    };

    // Flatten in deterministic `(arm, episode)` order and assert coherence invariants.
    let mut all_scores = Vec::with_capacity(n_ep * n_arms);
    for arm_i in 0..n_arms {
        for ep_scores in &per_ep_scores {
            let sc = &ep_scores[arm_i];
            if let Err(msg) = sc.check_invariants() {
                return Err(TrackingBenchError::InvalidConfig(format!(
                    "scorer invariant violated on arm='{}' cam='{}' scen='{}' trial={}: {msg}",
                    sc.meta.arm_id,
                    sc.meta.camera_id,
                    sc.meta.scenario.slug(),
                    sc.meta.trial_index
                )));
            }
            all_scores.push(sc.clone());
        }
    }

    Ok(build_tracking_report(
        config,
        &bank,
        &arm_infos,
        &all_scores,
    ))
}

struct EpisodeRunEnv<'a> {
    profile: &'a CameraProfile,
    spec: &'a EpisodeSpec,
    scene: &'a TrackingSceneEntry,
    domain_randomization: bool,
    ambient_temp_c: f64,
    axial_shift: AxialShiftPolicy,
}

fn run_episode_all_arms(
    env: &EpisodeRunEnv<'_>,
    ctrls: &mut [ArmInstance],
    rgb_buf: &mut [u8; LV_RGB_BYTES],
) -> Vec<EpisodeScore> {
    let profile = env.profile;
    let spec = env.spec;
    let scene = env.scene;
    let n_arms = ctrls.len();
    let frame_dt_ms = 1_000.0 / spec.active_hz.max(7.5);
    let total_dur_ms = (spec.frame_count as f64) * frame_dt_ms;

    // Initialize one independent physical plant + trace per arm.
    let mut plants: Vec<TrackingPlant> = Vec::with_capacity(n_arms);
    let mut rois: Vec<[f64; 4]> = Vec::with_capacity(n_arms);
    let mut cz_reqs: Vec<[Option<[f64; 2]>; MAX_CROSS_ZONE_ANCHORS]> = Vec::with_capacity(n_arms);
    let mut finished: Vec<bool> = vec![false; n_arms];
    let mut traces: Vec<Vec<FrameTraceRecord>> = (0..n_arms)
        .map(|_| Vec::with_capacity(spec.frame_count))
        .collect();

    for ctrl in ctrls.iter_mut() {
        let mut plant = TrackingPlant::new(
            env.profile,
            env.spec,
            env.domain_randomization,
            env.ambient_temp_c,
            env.axial_shift,
        );
        let axial_enabled = matches!(env.axial_shift, AxialShiftPolicy::AutoIbisVernier)
            && matches!(
                env.profile.body.stabilization,
                gr_af_core::Stabilization::Ibis | gr_af_core::Stabilization::CoordinatedIbisOis
            )
            && env.profile.body.ibis_max_shift_um > 0.0;
        let ectx = TrackingEpisodeCtx {
            profile: *env.profile,
            aperture_f: plant.aperture_f,
            um_per_pulse: plant.um_per_pulse,
            ambient_temp_c: env.ambient_temp_c,
            max_legal_pps: plant.max_legal_pps,
            shooting_mode: env.spec.shooting_mode,
            native_hz: env.spec.native_hz,
            initial_tap_xy: env.spec.initial_tap_xy,
            preview_lead_ms: env.spec.preview_lead_ms,
            axial_enabled,
        };
        ctrl.reset(&ectx);
        let (prev_mj, prev_duty) = ctrl.run_preview(&ectx, env.spec.ev);
        plant.record_preview(prev_mj, prev_duty);

        let init_roi = env
            .spec
            .initial_tap_xy
            .map_or([0.42, 0.36, 0.58, 0.54], |p| {
                [
                    (p[0] - 0.06).clamp(0.0, 0.88),
                    (p[1] - 0.065).clamp(0.0, 0.87),
                    (p[0] + 0.06).clamp(0.12, 1.0),
                    (p[1] + 0.065).clamp(0.13, 1.0),
                ]
            });
        plants.push(plant);
        rois.push(init_roi);
        cz_reqs.push([None; MAX_CROSS_ZONE_ANCHORS]);
    }

    let aperture_f = plants[0].aperture_f;

    // Step every frame, rendering the shared `128×96` RGB8 live-view stimulus
    // ONCE per frame so all arms see bit-identical photons AND benchmark speed flies!
    for fi in 0..spec.frame_count {
        if finished.iter().all(|&d| d) {
            break;
        }
        let t_frame_start_ms = (fi as f64) * frame_dt_ms;
        let t_exp_mid_ms = t_frame_start_ms + 0.5 * frame_dt_ms;
        let frame_seed = spec
            .seed
            .wrapping_add((fi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let wf = sample_world_frame(
            profile,
            aperture_f,
            spec,
            scene,
            fi,
            t_exp_mid_ms,
            total_dur_ms,
        );
        let gt = build_gt_frame(profile, aperture_f, &wf);
        render_live_view_rgb8(profile, &wf, scene, frame_seed, rgb_buf);

        let causal_gyro = if profile.imu().present {
            wf.gyro_rad_s
        } else {
            [0.0, 0.0]
        };
        let tap_req = if fi == 0 { spec.initial_tap_xy } else { None };

        for ai in 0..n_arms {
            if finished[ai] {
                continue;
            }
            let t_delivery_ms = t_frame_start_ms + frame_dt_ms + plants[ai].readout_delay_ms;
            let vobs = CausalVisionObs {
                frame_index: fi,
                t_delivery_ms,
                frame_dt_ms,
                gyro_rad_s: causal_gyro,
                tap_request_xy: tap_req,
                prev_roi_xyxy: rois[ai],
                rgb_128x96: rgb_buf,
            };
            let oracle_box = if gt.in_frame {
                Some(gt.target_box)
            } else {
                None
            };
            let roi_req = ctrls[ai].prepare_roi(&vobs, oracle_box);
            rois[ai] = roi_req.roi_xyxy;
            cz_reqs[ai] = roi_req.cross_zone_xy;

            let plant = &mut plants[ai];
            let n_sub = match ctrls[ai].requested_substep_hz() {
                Some(req_hz) if req_hz.is_finite() && req_hz > spec.active_hz * 1.25 => {
                    let max_hz = profile.sensor().max_contrast_rate_hz.max(spec.active_hz);
                    let eff_hz = req_hz.min(max_hz);
                    ((frame_dt_ms * eff_hz * 1e-3).round() as usize).clamp(1, 8)
                }
                _ => 1,
            };
            let sub_dt_ms = if n_sub == 1 {
                frame_dt_ms
            } else {
                frame_dt_ms / (n_sub as f64)
            };

            let mut frame_cpu_ms = 0.0_f64;
            let mut frame_vid_ms = 0.0_f64;
            let mut move_elapsed_ms = 0.0_f64;
            let mut last_action = None;

            for si in 0..n_sub {
                let sub_seed = if si == 0 {
                    frame_seed
                } else {
                    frame_seed ^ (si as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)
                };
                let sub_delivery_ms = if si == 0 {
                    t_delivery_ms
                } else {
                    t_delivery_ms + (si as f64) * sub_dt_ms
                };
                let sub_tap = if si == 0 { tap_req } else { None };
                let rparams = RoiReadParams {
                    profile,
                    aperture_f: plant.aperture_f,
                    z_actual_um: plant.z_actual_um(),
                    frame_dt_ms: sub_dt_ms,
                    phase_gain: plant.phase_gain,
                    phase_bias_um: plant.phase_bias_um,
                    roi: rois[ai],
                    frame_seed: sub_seed,
                };
                let opt = observe_roi_optics(&rparams, &wf, scene);
                let mut cz_reads = [None; MAX_CROSS_ZONE_ANCHORS];
                for (ci, req) in cz_reqs[ai].iter().enumerate() {
                    if let Some(xy) = *req {
                        cz_reads[ci] =
                            observe_cross_zone_point(&rparams, xy, &wf, scene, (ci as u64) + 1);
                    }
                }

                let cobs = CausalTrackingObs {
                    frame_index: fi,
                    t_delivery_ms: sub_delivery_ms,
                    frame_dt_ms: sub_dt_ms,
                    commanded_pulse: plant.commanded_pulse(),
                    motor_dir: plant.motor_dir(),
                    lens_moving: plant.is_moving(),
                    z_axial_shift_um: plant.z_axial_shift_um,
                    ev: wf.ev,
                    aperture_f: plant.aperture_f,
                    gyro_rad_s: causal_gyro,
                    tap_request_xy: sub_tap,
                    roi_xyxy: rois[ai],
                    rgb_128x96: rgb_buf,
                    phase_cells: &opt.phase_cells,
                    contrast_cells: &opt.contrast_cells,
                    unmasked_peaks: &opt.unmasked_peaks,
                    unmasked_peak_width_px: opt.unmasked_peak_width_px,
                    unmasked_saturated: opt.unmasked_saturated,
                    unmasked_cdaf: opt.unmasked_cdaf,
                    unmasked_fv_mid: opt.unmasked_fv_mid,
                    unmasked_pdaf_zones: &opt.unmasked_pdaf_zones[..opt.unmasked_pdaf_count],
                    in_pdaf_fraction: opt.in_pdaf_fraction,
                    cross_zone_reads: cz_reads,
                };
                let ohint = OracleTrackingHint {
                    in_frame: gt.in_frame,
                    focusable: gt.focusable,
                    target_box: gt.target_box,
                    z_gt_ext_um: gt.z_gt_ext_um,
                    occluded: gt.visible_frac < super::scorer::VIS_OCCLUDED_THRESH,
                    optical_pulse: plant.optical_pulse(),
                    true_backlash_pulses: plant.true_backlash_pulses,
                    oracle_subject_q8: &opt.oracle_subject_q8,
                    oracle_obstacle_q8: &opt.oracle_obstacle_q8,
                };

                let action = ctrls[ai].step(&cobs, &ohint);
                let cpu_ms = action.total_cpu_ms.max(0.0);
                let vid_ms = action.vision_id_cpu_ms.clamp(0.0, cpu_ms.max(0.01));
                plant.bill_cpu_ms(cpu_ms);
                plant.command_axial_shift(action.axial_shift_target_um);
                if si == 0 {
                    frame_cpu_ms = cpu_ms;
                    frame_vid_ms = vid_ms;
                } else {
                    frame_cpu_ms += cpu_ms;
                }

                let mut is_terminal = false;
                match action.command {
                    AfCommand::Capture { .. } => {}
                    AfCommand::MoveTo {
                        target_pulse,
                        max_pps,
                        flyby,
                    } => {
                        plant.schedule_move(None, target_pulse, max_pps, flyby);
                    }
                    AfCommand::MoveVia {
                        via_pulse,
                        target_pulse,
                        max_pps,
                    } => {
                        plant.schedule_move(Some(via_pulse), target_pulse, max_pps, false);
                    }
                    AfCommand::Finish(_) => {
                        is_terminal = !matches!(spec.shooting_mode, ShootingMode::AfContinuous);
                    }
                    AfCommand::MoveAndFinish {
                        via_pulse,
                        target_pulse,
                        max_pps,
                        ..
                    } => {
                        plant.schedule_move(via_pulse, target_pulse, max_pps, false);
                        is_terminal = !matches!(spec.shooting_mode, ShootingMode::AfContinuous);
                    }
                }

                // Advance physical actuator + backlash + axial shift across this (sub-)frame
                // (and drain to full mechanical + axial settle on terminal AF-S / Snap completion).
                let mut sub_elapsed = plant.advance_physics(sub_dt_ms);
                if is_terminal {
                    sub_elapsed += plant.drain_to_settle();
                    finished[ai] = true;
                }
                if n_sub == 1 {
                    move_elapsed_ms = sub_elapsed;
                } else if sub_elapsed > 0.0 || is_terminal {
                    move_elapsed_ms = (si as f64) * sub_dt_ms + sub_elapsed;
                }
                rois[ai] = action.reported_roi;
                last_action = Some(action);
                if is_terminal {
                    break;
                }
            }

            let Some(action) = last_action else {
                continue;
            };
            let vid_ms = frame_vid_ms;
            let t_decision_ms = t_delivery_ms + frame_cpu_ms.max(vid_ms);
            let t_phys_arrival_ms = t_decision_ms + move_elapsed_ms;
            let z_lens_opt_um = plant.z_lens_opt_um();
            let z_axial_shift_um = plant.z_axial_shift_um;
            let z_actual_m =
                ext_um_to_dist_m(profile, plant.aperture_f, z_lens_opt_um + z_axial_shift_um);
            // In continuous pursuit, a flyby micro-step that finished inside this frame (`is_settled`)
            // counts as physically arrived; a multi-frame slew still in flight (`!is_settled`) waits
            // until the motor + backlash + axial stage genuinely reaches the target!
            let physically_settled = plant.is_settled();

            traces[ai].push(FrameTraceRecord {
                gt,
                obs: ObsFrame {
                    t_delivery_ms,
                    vision_id_cpu_ms: vid_ms,
                    dt_ms: frame_dt_ms,
                    t_phys_arrival_ms,
                    has_active_roi: action.has_active_roi,
                    target_identified: action.target_identified,
                    roi_box: action.reported_roi,
                    z_lens_opt_um,
                    z_axial_shift_um,
                    z_actual_m,
                    physically_settled,
                    reported_status: action.reported_status,
                },
            });
        }
    }

    // Score each arm with the identical post-hoc 3D ground-truth scorer.
    let std_half_dof_um = profile
        .lens
        .half_dof_um(aperture_f, profile.lens.coc_standard_um)
        .max(1.0);
    let crit_half_dof_um = profile.lens.critical_half_dof_um(aperture_f).max(0.5);
    let stroke_um = profile.lens.normal_stroke_um().max(50.0);

    let mut out = Vec::with_capacity(n_arms);
    for ai in 0..n_arms {
        let info = ctrls[ai].info();
        let plant = &plants[ai];
        let ep_dur_s = traces[ai].last().map_or(frame_dt_ms * 1e-3, |r| {
            (r.obs.t_phys_arrival_ms * 1e-3).max(1e-3)
        });
        let meta = EpisodeMeta {
            arm_id: info.id,
            is_oracle: info.is_oracle,
            camera_id: profile.id.as_str().to_owned(),
            scenario: spec.scenario,
            shooting_mode: spec.shooting_mode,
            crossover_mode: spec.crossover_mode,
            flat_trap: spec.flat_trap,
            scene_asset_id: scene.id.clone(),
            trial_index: spec.trial_index,
            seed: spec.seed,
            std_half_dof_um,
            crit_half_dof_um,
            stroke_um,
            native_readout_hz: spec.native_hz,
            episode_duration_s: ep_dur_s,
            active_cpu_mj: plant.active_cpu_mj,
            active_motor_mj: plant.active_motor_mj,
            axial_coil_mj: plant.axial_coil_mj,
            preview_mj: plant.preview_mj,
            max_preview_duty_pct: plant.max_preview_duty_pct,
            max_thermal_duty_pct: plant.max_thermal_duty_pct,
            safety_violations: plant.safety_violations,
            slew_violations: plant.slew_violations,
            duty_violations: plant.duty_violations,
            thermal_violations: plant.thermal_violations,
        };
        out.push(score_episode_trace(meta, &traces[ai]));
    }
    out
}
