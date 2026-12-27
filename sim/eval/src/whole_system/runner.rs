//! Pluggable [`WholeSystemRunner`], exact [`KinematicMotorOracle`] evaluation,
//! per-trial kinematic-oracle undercut verification, and deterministic parallel
//! suite orchestration ([`run_whole_system_benchmark`]).

use super::controllers::{
    ActionKind, ControllerAction, OracleWholeSystemController, StockStyleAfController,
    UpgradedFocusLoopController, WholeSystemContext, WholeSystemController, MIN_ACTIVE_CPU_MS,
};
use super::cooperative::{
    CooperativeVariant, CooperativeWholeSystemController, GrmkTier, OracleStage134Controller,
    StockPlusStage2Controller,
};
use super::scenes::{
    build_whole_system_suite, load_whole_system_scenes, LoadedSceneBank, TrialSpec,
};
use super::scorecard::{build_report, WholeSystemReport};
use super::{
    ScenarioFamily, ScenarioSubcase, ShootingMode, WholeSystemConfig, WholeSystemError,
    ARM_COOP_GRMK_SMALL_STOP18K_16X16, ARM_COOP_ZERO_WEIGHT_16X16, ARM_COOP_ZERO_WEIGHT_4X4,
    ARM_COOP_ZERO_WEIGHT_8X8, ARM_KINEMATIC_ORACLE, ARM_ORACLE_MASK_16X16, ARM_ORACLE_MASK_4X4,
    ARM_ORACLE_MASK_8X8, ARM_SERVO_134_ONLY, ARM_STOCK_PLUS_STAGE2, ARM_STOCK_PLUS_STAGE2_GRMK,
    ARM_STOCK_STYLE, ARM_UPGRADED_DA1BBD41,
};
use gr_af_core::{AfStatus, CameraProfile};
use gr_sim_camera::whole_system::{
    clamp_roi_xyxy, default_inner_anchor_points, roi_iou, BatterySpec, EnergyPhase, EpisodePhase,
    FrameRequest, MaskGranularity, MotionSample, PowerMode, RoiMask, ShotEnergyEstimate,
    WholeSystemPlant, WholeSystemPlantConfig, MIN_S1_DECISION_MS,
};
use gr_sim_camera::{
    fw_optics_from_profile, AnalyticDefocusOptics, ForwardOpticsEvaluator, LeadscrewPlant,
};
use gr_sim_world::DatasetSplit;
use serde::{Deserialize, Serialize};

/// Maximum active-phase frame iterations (defensive loop cap).
const MAX_ACTIVE_FRAMES: usize = 240;
/// Maximum preview-phase iterations per segment (defensive loop cap).
const MAX_PREVIEW_TICKS: usize = 1_200;
/// Minimum IoU between reported tracked ROI and true subject ROI to avoid a tracking drop.
const TRACK_DROP_IOU_THRESH: f64 = 0.25;
/// Catastrophic/severe false-lock CoC multiplier matching `gr4_plant.rs` (`30 / 19`).
const SEVERE_FALSE_LOCK_RATIO: f64 = 30.0 / 19.0;
/// Excess optical sweep fraction of stroke defining a visible focus hunt (`35%`).
const HUNT_SWEEP_FRAC: f64 = 0.35;

/// Metadata describing one evaluated benchmark arm.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArmDescriptor {
    pub id: String,
    pub display_name: String,
    pub is_oracle: bool,
    pub granularity: MaskGranularity,
}

/// Complete scored outcome of one `(arm, camera, scenario, mode, power_mode, trial)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WholeSystemTrialOutcome {
    pub arm_id: String,
    pub is_oracle: bool,
    pub granularity: MaskGranularity,
    pub camera_id: String,
    pub scene_id: String,
    pub scenario: ScenarioFamily,
    pub subcase: ScenarioSubcase,
    pub shooting_mode: ShootingMode,
    pub power_mode: PowerMode,
    pub trial_index: usize,
    pub seed: u64,
    pub status: AfStatus,
    pub is_unfocusable: bool,
    pub is_stationary_wobble_check: bool,
    pub is_walk_whip_pan_5s: bool,
    pub has_occluder: bool,
    pub has_distractor: bool,
    /// Time from S1 (`0.0`) to AF lock/finish (AF-S), first lock (AF-C), or snap settle (`ms`).
    pub lock_time_ms: f64,
    /// Exact shutter-release timestamp (`ms` after S1).
    pub release_time_ms: f64,
    /// Exact exposure midpoint timestamp (`release_time_ms + shutter_lag_ms`).
    pub capture_time_ms: f64,
    pub abs_defocus_um: f64,
    pub coc_um: f64,
    pub mtf50_ratio: f64,
    /// Sharp within standard depth of field (`coc_um <= coc_standard_um`).
    pub sharp: bool,
    /// Sharp within pixel-critical depth of field (`coc_um <= coc_limit_um`).
    pub pixel_sharp: bool,
    /// Green confirmation (`AfStatus::Locked`) while outside standard depth of field.
    pub false_green_beep: bool,
    /// Green confirmation while `coc_um > (30/19) * coc_standard_um`.
    pub severe_false_beep: bool,
    /// Honest non-green abstention (`status != Locked`) on an unfocusable trial.
    pub honest_abstain: bool,
    /// `>= 2` large optical direction reversals OR excess optical sweep `> 35%` of stroke.
    pub visible_hunt: bool,
    /// Raw optical travel span `> 35%` of stroke (includes direct macro-to-street slews).
    pub raw_sweep_over_35: bool,
    /// Locked/fired onto a distinct background or obstacle depth plane instead of subject.
    pub wrong_target_grab: bool,
    /// During an active foreground occlusion window, lens pulled closer to the occluder.
    pub snapped_to_occluder: bool,
    /// Tracked ROI lost the subject at capture (`IoU < 0.25` or `track_lost`).
    pub tracking_drop: bool,
    pub tracking_iou: f64,
    pub roi_pdaf_fraction: f64,
    pub total_motor_steps: u32,
    pub total_optical_travel_steps: u32,
    pub large_optical_reversals: u32,
    /// Post-lock stationary AF-C optical-position RMS (`steps`), when applicable.
    pub afc_wobble_rms_steps: Option<f64>,
    /// Post-lock stationary AF-C optical reversals per second, when applicable.
    pub afc_wobble_reversals_per_s: Option<f64>,
    /// Exact post-S1 kinematic minimum latency (`ms`) to enter the sharp band at lock.
    pub min_kinematic_sharp_ms: f64,
    /// Exact post-S1 kinematic minimum latency (`ms`) to enter the pixel-critical band at lock.
    pub min_kinematic_crit_ms: f64,
    pub kinematic_oracle_undercut: bool,
    pub safety_violations: u32,
    pub slew_violations: u32,
    pub preview_duty_violations: u32,
    pub max_preview_duty_pct: f64,
    pub energy: ShotEnergyEstimate,
}

enum ControllerDispatch<'a> {
    Causal(&'a mut dyn WholeSystemController),
    Oracle(&'a mut dyn OracleWholeSystemController),
}

impl ControllerDispatch<'_> {
    fn id(&self) -> &str {
        match self {
            Self::Causal(c) => c.id(),
            Self::Oracle(c) => c.id(),
        }
    }

    fn is_oracle(&self) -> bool {
        matches!(self, Self::Oracle(_))
    }

    fn reset(&mut self, ctx: &WholeSystemContext) {
        match self {
            Self::Causal(c) => c.reset(ctx),
            Self::Oracle(c) => c.reset(ctx),
        }
    }

    fn wants_preview_frame(&mut self, gate: &gr_sim_camera::whole_system::IdleGateTick) -> bool {
        match self {
            Self::Causal(c) => c.wants_preview_frame(gate),
            Self::Oracle(c) => c.wants_preview_frame(gate),
        }
    }

    fn step(
        &mut self,
        obs: &gr_sim_camera::whole_system::CausalFrameObs,
        side: &gr_sim_camera::whole_system::OracleSideInfo,
    ) -> ControllerAction {
        match self {
            // Strict zero-leakage boundary: `side` is NEVER passed to causal controllers!
            Self::Causal(c) => c.step(obs),
            Self::Oracle(c) => c.step_oracle(obs, side),
        }
    }
}

/// Pluggable episode runner for any causal [`WholeSystemController`], eval-side
/// [`OracleWholeSystemController`], or the built-in kinematic motor-only oracle.
#[derive(Debug, Clone, Copy)]
pub struct WholeSystemRunner {
    pub domain_randomization: bool,
    pub ambient_temp_c: f64,
    pub noise_scale: f64,
}

impl Default for WholeSystemRunner {
    fn default() -> Self {
        Self {
            domain_randomization: true,
            ambient_temp_c: 22.0,
            noise_scale: 1.0,
        }
    }
}

impl WholeSystemRunner {
    /// Runs one trial with a strictly causal (deployable, `is_oracle: false`) controller.
    pub fn run_causal_trial(
        &self,
        profile: &CameraProfile,
        spec: &TrialSpec,
        granularity: MaskGranularity,
        controller: &mut dyn WholeSystemController,
    ) -> Result<WholeSystemTrialOutcome, WholeSystemError> {
        if spec.split == DatasetSplit::LockedHoldout {
            return Err(WholeSystemError::HoldoutForbidden);
        }
        Ok(self.run_dispatched(
            profile,
            spec,
            granularity,
            ControllerDispatch::Causal(controller),
        ))
    }

    /// Runs one trial with an eval-side `is_oracle: true` diagnostic controller.
    pub fn run_oracle_trial(
        &self,
        profile: &CameraProfile,
        spec: &TrialSpec,
        granularity: MaskGranularity,
        controller: &mut dyn OracleWholeSystemController,
    ) -> Result<WholeSystemTrialOutcome, WholeSystemError> {
        if spec.split == DatasetSplit::LockedHoldout {
            return Err(WholeSystemError::HoldoutForbidden);
        }
        Ok(self.run_dispatched(
            profile,
            spec,
            granularity,
            ControllerDispatch::Oracle(controller),
        ))
    }

    /// Runs a custom causal controller across a pre-built slice of [`TrialSpec`]s
    /// (failing closed with [`WholeSystemError::HoldoutForbidden`] on any holdout spec).
    pub fn run_causal_suite(
        &self,
        profile: &CameraProfile,
        specs: &[TrialSpec],
        granularity: MaskGranularity,
        controller: &mut dyn WholeSystemController,
    ) -> Result<Vec<WholeSystemTrialOutcome>, WholeSystemError> {
        if specs.iter().any(|s| s.split == DatasetSplit::LockedHoldout) {
            return Err(WholeSystemError::HoldoutForbidden);
        }
        let mut out = Vec::with_capacity(specs.len());
        for spec in specs {
            out.push(self.run_causal_trial(profile, spec, granularity, controller)?);
        }
        Ok(out)
    }

    fn make_plant(
        &self,
        profile: &CameraProfile,
        spec: &TrialSpec,
        granularity: MaskGranularity,
    ) -> WholeSystemPlant {
        WholeSystemPlant::new(WholeSystemPlantConfig {
            profile: *profile,
            battery: Some(BatterySpec::for_profile(profile)),
            granularity,
            power_mode: spec.power_mode,
            aperture_f: None,
            ambient_temp_c: self.ambient_temp_c,
            domain_randomization: self.domain_randomization,
            initial_optical_pulse: spec.initial_optical_pulse,
            initial_dir: spec.initial_dir,
            start_time_ms: spec.preview.start_ms(),
            seed: spec.seed,
            noise_scale: self.noise_scale,
        })
    }

    fn run_dispatched(
        &self,
        profile: &CameraProfile,
        spec: &TrialSpec,
        granularity: MaskGranularity,
        mut ctrl: ControllerDispatch<'_>,
    ) -> WholeSystemTrialOutcome {
        let mut plant = self.make_plant(profile, spec, granularity);
        let ap = plant.aperture_f();
        let ctx = WholeSystemContext {
            profile: *profile,
            um_per_pulse: plant.um_per_pulse(),
            aperture_f: ap,
            ambient_temp_c: self.ambient_temp_c,
            snap_distance_m: profile.body.default_snap_distance_m(),
            shutter_lag_ms: profile.body.shutter_lag_ms(),
            shooting_mode: spec.shooting_mode,
            power_mode: spec.power_mode,
            granularity,
            initial_roi_xyxy_norm: spec.scene.initial_af_roi_norm,
        };
        ctrl.reset(&ctx);

        let mut cur_roi = spec.scene.initial_af_roi_norm;
        let mut cur_mask = RoiMask::full_box();
        let mut cur_anchors = default_inner_anchor_points(profile, cur_roi);

        // Phase 1: pre-S1 preview segments (post-macro dwell -> carry -> raise-and-settle).
        let pv = spec.preview;
        let pv_start = pv.start_ms();
        let segments = [
            (
                EpisodePhase::PreviewEvent,
                pv.carry_start_ms(),
                pv.just_finished_closeup_shot,
            ),
            (EpisodePhase::PreviewCarry, pv.raise_start_ms(), false),
            (EpisodePhase::PreviewEvent, 0.0, false),
        ];
        let pv_dt_ms = 1_000.0 / plant.preview_rate_hz();
        for (phase, seg_end_ms, is_post_macro) in segments {
            let mut ticks = 0usize;
            while plant.time_ms() + 1e-6 < seg_end_ms && ticks < MAX_PREVIEW_TICKS {
                ticks += 1;
                let rem_seg = (seg_end_ms - plant.time_ms()).max(0.0);
                let dt = pv_dt_ms.min(rem_seg);
                let ms_since_shot = is_post_macro.then(|| (plant.time_ms() - pv_start).max(0.0));
                let gate =
                    plant.sample_idle_gate(&spec.scene, phase, dt, is_post_macro, ms_since_shot);
                if !ctrl.wants_preview_frame(&gate) {
                    // Exact 0.0 mW sleep (no CPU, no motor, no extra hold).
                    plant.advance_time(phase.energy_phase(), dt, false);
                    continue;
                }
                let (obs, side) = plant.capture_frame(
                    &spec.scene,
                    &FrameRequest {
                        phase,
                        s1_pressed: false,
                        s2_pressed: false,
                        just_finished_closeup_shot: is_post_macro,
                        ms_since_last_shot: ms_since_shot,
                        roi_xyxy_norm: cur_roi,
                        mask: cur_mask,
                        coadd_frames: 1,
                        anchor_points: cur_anchors.clone(),
                        advance_clock: true,
                    },
                );
                let action = ctrl.step(&obs, &side);
                cur_roi = clamp_roi_xyxy(action.next_roi_xyxy_norm, 0.02);
                if let Some(m) = action.next_mask {
                    cur_mask = m;
                }
                if !action.next_anchor_points.is_empty() {
                    cur_anchors = action.next_anchor_points;
                }
                // Unconditionally bill full preview CPU whenever `wants_preview_frame(&gate)`
                // woke the controller to inspect `obs` (even if it returns `ActionKind::Sleep`),
                // closing any free-preview-tracking loophole and never dropping compute energy
                // when a heavy tracker/mask head (`cpu_time_ms > frame_dt_ms`) overruns one
                // live-view frame: `in_frame` overlaps the pipelined frame interval without double
                // clock advance, while `spill` advances the preview clock up to `seg_end_ms` (so
                // average power stays <= `active_power_mw` and `t_s1 = 0.0` remains exact) and
                // bills any boundary remainder cleanly before `begin_active_af()`.
                let raw_cpu = if action.cpu_time_ms.is_finite() {
                    action.cpu_time_ms.max(MIN_ACTIVE_CPU_MS)
                } else {
                    MIN_ACTIVE_CPU_MS
                };
                let frame_dt = obs.frame_dt_ms.max(MIN_ACTIVE_CPU_MS);
                let in_frame = raw_cpu.min(frame_dt);
                plant.bill_cpu(phase.energy_phase(), in_frame, false);
                let spill = (raw_cpu - in_frame).max(0.0);
                if spill > 0.0 {
                    let adv = (seg_end_ms - plant.time_ms()).max(0.0).min(spill);
                    if adv > 0.0 {
                        plant.bill_cpu(phase.energy_phase(), adv, true);
                    }
                    let rem = (spill - adv).max(0.0);
                    if rem > 0.0 {
                        plant.bill_cpu(phase.energy_phase(), rem, false);
                    }
                }
                if action.kind != ActionKind::Sleep {
                    execute_move_only(&mut plant, phase, action.kind);
                }
            }
        }

        // Phase 2: active AF / Snap starting at exact `t_s1 = 0.0`.
        plant.begin_active_af();
        let s1_snap = plant
            .s1_actuator_snapshot()
            .expect("s1 snapshot captured")
            .clone();

        let mut final_status = AfStatus::Failed;
        let mut lock_time_ms: Option<f64> = None;
        let mut afc_first_lock_opt: Option<(f64, i32)> = None;
        let mut track_lost = false;
        let mut first_roi_pdaf_frac: Option<f64> = None;
        let mut snapped_to_occluder = false;
        let mut next_coadd = 1u8;

        match spec.shooting_mode {
            ShootingMode::FullPressSnap => {
                // Pay minimum S1/S2 firmware decision floor, inspect most recent causal
                // live-view frame (no multi-frame search!), execute at most 1 move.
                plant.advance_time(EnergyPhase::ActiveAf, MIN_S1_DECISION_MS, true);
                let (obs, side) = plant.capture_frame(
                    &spec.scene,
                    &FrameRequest {
                        phase: EpisodePhase::SnapTrigger,
                        s1_pressed: true,
                        s2_pressed: true,
                        just_finished_closeup_shot: false,
                        ms_since_last_shot: None,
                        roi_xyxy_norm: cur_roi,
                        mask: cur_mask,
                        coadd_frames: 1,
                        anchor_points: cur_anchors.clone(),
                        advance_clock: false,
                    },
                );
                first_roi_pdaf_frac = Some(obs.unmasked_phase.in_pdaf_fraction);
                let action = ctrl.step(&obs, &side);
                cur_roi = clamp_roi_xyxy(action.next_roi_xyxy_norm, 0.02);
                track_lost = action.track_lost;
                let cpu_ms = action.cpu_time_ms.max(MIN_ACTIVE_CPU_MS);
                plant.bill_cpu(EnergyPhase::ActiveAf, cpu_ms, true);
                execute_move_only(&mut plant, EpisodePhase::SnapTrigger, action.kind);
                plant.settle_for_finish(EnergyPhase::ActiveAf);
                final_status = match action.kind {
                    ActionKind::Finish(s) | ActionKind::MoveAndFinish { status: s, .. } => s,
                    _ => AfStatus::SnapFallback,
                };
                lock_time_ms = Some(plant.time_ms());
            }
            ShootingMode::AfSingle => {
                for _ in 0..MAX_ACTIVE_FRAMES {
                    if plant.time_ms() >= spec.max_afs_ms {
                        final_status = AfStatus::Failed;
                        break;
                    }
                    let (obs, side) = plant.capture_frame(
                        &spec.scene,
                        &FrameRequest {
                            phase: EpisodePhase::ActiveAf,
                            s1_pressed: true,
                            s2_pressed: false,
                            just_finished_closeup_shot: false,
                            ms_since_last_shot: None,
                            roi_xyxy_norm: cur_roi,
                            mask: cur_mask,
                            coadd_frames: next_coadd,
                            anchor_points: cur_anchors.clone(),
                            advance_clock: true,
                        },
                    );
                    next_coadd = 1;
                    if first_roi_pdaf_frac.is_none() {
                        first_roi_pdaf_frac = Some(obs.unmasked_phase.in_pdaf_fraction);
                    }
                    let action = ctrl.step(&obs, &side);
                    cur_roi = clamp_roi_xyxy(action.next_roi_xyxy_norm, 0.02);
                    if let Some(m) = action.next_mask {
                        cur_mask = m;
                    }
                    if !action.next_anchor_points.is_empty() {
                        cur_anchors = action.next_anchor_points;
                    }
                    track_lost = action.track_lost;
                    let cpu_ms = action.cpu_time_ms.max(MIN_ACTIVE_CPU_MS);
                    plant.bill_cpu(EnergyPhase::ActiveAf, cpu_ms, true);

                    match action.kind {
                        ActionKind::Sleep => plant.record_pose_sample(),
                        ActionKind::Hold { coadd_frames } => {
                            next_coadd = coadd_frames.clamp(1, 8);
                            plant.record_pose_sample();
                        }
                        ActionKind::MoveTo { .. } | ActionKind::MoveVia { .. } => {
                            execute_move_only(&mut plant, EpisodePhase::ActiveAf, action.kind);
                        }
                        ActionKind::Finish(s) => {
                            plant.settle_for_finish(EnergyPhase::ActiveAf);
                            final_status = s;
                            lock_time_ms = Some(plant.time_ms());
                            break;
                        }
                        ActionKind::MoveAndFinish { status, .. } => {
                            execute_move_only(&mut plant, EpisodePhase::ActiveAf, action.kind);
                            plant.settle_for_finish(EnergyPhase::ActiveAf);
                            final_status = status;
                            lock_time_ms = Some(plant.time_ms());
                            break;
                        }
                    }
                    if check_occluder_snap(profile, ap, spec, &plant) {
                        snapped_to_occluder = true;
                    }
                }
                plant.settle_for_finish(EnergyPhase::ActiveAf);
            }
            ShootingMode::AfContinuous => {
                for _ in 0..MAX_ACTIVE_FRAMES {
                    if plant.time_ms() >= spec.afc_s2_ms {
                        break;
                    }
                    let (obs, side) = plant.capture_frame(
                        &spec.scene,
                        &FrameRequest {
                            phase: EpisodePhase::ActiveAf,
                            s1_pressed: true,
                            s2_pressed: plant.time_ms() + 20.0 >= spec.afc_s2_ms,
                            just_finished_closeup_shot: false,
                            ms_since_last_shot: None,
                            roi_xyxy_norm: cur_roi,
                            mask: cur_mask,
                            coadd_frames: next_coadd,
                            anchor_points: cur_anchors.clone(),
                            advance_clock: true,
                        },
                    );
                    next_coadd = 1;
                    if first_roi_pdaf_frac.is_none() {
                        first_roi_pdaf_frac = Some(obs.unmasked_phase.in_pdaf_fraction);
                    }
                    let action = ctrl.step(&obs, &side);
                    cur_roi = clamp_roi_xyxy(action.next_roi_xyxy_norm, 0.02);
                    if let Some(m) = action.next_mask {
                        cur_mask = m;
                    }
                    if !action.next_anchor_points.is_empty() {
                        cur_anchors = action.next_anchor_points;
                    }
                    track_lost = action.track_lost;
                    let cpu_ms = action.cpu_time_ms.max(MIN_ACTIVE_CPU_MS);
                    plant.bill_cpu(EnergyPhase::ActiveAf, cpu_ms, true);

                    match action.kind {
                        ActionKind::Sleep => plant.record_pose_sample(),
                        ActionKind::Hold { coadd_frames } => {
                            next_coadd = coadd_frames.clamp(1, 8);
                            plant.record_pose_sample();
                        }
                        ActionKind::MoveTo { .. } | ActionKind::MoveVia { .. } => {
                            execute_move_only(&mut plant, EpisodePhase::ActiveAf, action.kind);
                        }
                        ActionKind::Finish(s) => {
                            plant.settle_for_finish(EnergyPhase::ActiveAf);
                            final_status = s;
                            plant.record_pose_sample();
                        }
                        ActionKind::MoveAndFinish { status, .. } => {
                            execute_move_only(&mut plant, EpisodePhase::ActiveAf, action.kind);
                            plant.settle_for_finish(EnergyPhase::ActiveAf);
                            final_status = status;
                        }
                    }
                    if action.tracking_locked {
                        final_status = AfStatus::Locked;
                        if lock_time_ms.is_none() {
                            plant.settle_for_finish(EnergyPhase::ActiveAf);
                            let tl = plant.time_ms();
                            lock_time_ms = Some(tl);
                            afc_first_lock_opt = Some((tl, plant.optical_pulse()));
                        }
                    } else if matches!(
                        action.kind,
                        ActionKind::Finish(_) | ActionKind::MoveAndFinish { .. }
                    ) {
                        final_status = action.status_hint;
                    }
                    if check_occluder_snap(profile, ap, spec, &plant) {
                        snapped_to_occluder = true;
                    }
                }
                plant.settle_for_finish(EnergyPhase::ActiveAf);
            }
        }

        let release_ms = plant.time_ms();
        let lock_ms = lock_time_ms.unwrap_or(release_ms);
        score_trial(ScoreInput {
            arm_id: ctrl.id().to_owned(),
            is_oracle: ctrl.is_oracle(),
            granularity,
            profile,
            spec,
            plant: &plant,
            s1_snap: &s1_snap,
            final_status,
            lock_ms,
            release_ms,
            afc_first_lock_opt,
            tracked_roi: cur_roi,
            track_lost,
            roi_pdaf_fraction: first_roi_pdaf_frac.unwrap_or(0.0),
            snapped_to_occluder,
        })
    }

    /// Runs the exact **Kinematic Motor-Only Oracle** (`is_oracle: true`) on the
    /// identical [`WholeSystemPlant`] actuator law, backlash, and DR tolerances.
    pub fn run_kinematic_oracle_trial(
        &self,
        profile: &CameraProfile,
        spec: &TrialSpec,
    ) -> Result<WholeSystemTrialOutcome, WholeSystemError> {
        if spec.split == DatasetSplit::LockedHoldout {
            return Err(WholeSystemError::HoldoutForbidden);
        }
        let mut plant = self.make_plant(profile, spec, MaskGranularity::Fine16x16);
        let ap = plant.aperture_f();
        let u_p = plant.um_per_pulse().max(0.05);
        let max_pps = plant.eff_max_sps();
        let max_pos = profile.actuator().pos_max_steps;
        let lag_ms = profile.body.shutter_lag_ms();
        let pv = spec.preview;

        // Mirror the exact preview duration & power-mode pre-S1 actuation allowance.
        let allow_pre_s1 = match spec.power_mode {
            PowerMode::ZeroIdleReturnHome => pv.just_finished_closeup_shot,
            PowerMode::RaiseToShoot
            | PowerMode::ContinuousTrack
            | PowerMode::NaiveAlwaysOnPreview => true,
        };
        if pv.post_macro_dwell_ms > 0.0 {
            plant.advance_time(EnergyPhase::PreviewEvent, pv.post_macro_dwell_ms, false);
        }
        if pv.carry_ms > 0.0 {
            plant.advance_time(EnergyPhase::PreviewCarry, pv.carry_ms, false);
        }
        if allow_pre_s1 {
            let z0 = spec
                .scene
                .snapshot_at(profile, ap, MIN_S1_DECISION_MS + lag_ms)
                .subject_ext_um;
            let tgt_opt = ((z0 / u_p).round() as i32).clamp(0, max_pos);
            let (cmd, _, _) =
                WholeSystemPlant::exact_single_leg_to(&plant.clone_actuator(), tgt_opt, max_pps);
            let r = plant.move_to(EpisodePhase::PreviewEvent, cmd, max_pps, false);
            let rem = (pv.raise_event_ms - r.elapsed_ms).max(0.0);
            plant.advance_time(EnergyPhase::PreviewEvent, rem, false);
        } else if pv.raise_event_ms > 0.0 {
            plant.advance_time(EnergyPhase::PreviewEvent, pv.raise_event_ms, false);
        }

        plant.begin_active_af();
        let s1_snap = plant
            .s1_actuator_snapshot()
            .expect("s1 snapshot captured")
            .clone();

        // Fixed-point 1-leg intercept of `z*(t_lock + shutter_lag_ms)`.
        plant.advance_time(EnergyPhase::ActiveAf, MIN_S1_DECISION_MS, true);
        let mut t_est = MIN_S1_DECISION_MS;
        let mut best_cmd = plant.motor_pulse();
        for _ in 0..6 {
            let z_t = spec
                .scene
                .snapshot_at(profile, ap, t_est + lag_ms)
                .subject_ext_um;
            let tgt_opt = ((z_t / u_p).round() as i32).clamp(0, max_pos);
            let (cmd, mv_ms, _) = WholeSystemPlant::exact_single_leg_to(&s1_snap, tgt_opt, max_pps);
            best_cmd = cmd;
            t_est = MIN_S1_DECISION_MS + mv_ms;
        }
        plant.move_to(EpisodePhase::ActiveAf, best_cmd, max_pps, false);
        let lock_ms = plant.time_ms();
        let afc_first_lock_opt = (spec.shooting_mode == ShootingMode::AfContinuous)
            .then_some((lock_ms, plant.optical_pulse()));

        if spec.shooting_mode == ShootingMode::AfContinuous {
            // Hold perfectly still on stationary subjects; track smoothly to exact S2 + lag.
            let step_ms = 1_000.0 / plant.nominal_loop_hz();
            while plant.time_ms() + 1e-6 < spec.afc_s2_ms {
                let rem = (spec.afc_s2_ms - plant.time_ms()).min(step_ms);
                plant.advance_time(EnergyPhase::ActiveAf, rem, true);
                let z_t = spec
                    .scene
                    .snapshot_at(profile, ap, plant.time_ms() + lag_ms)
                    .subject_ext_um;
                let tgt_opt = ((z_t / u_p).round() as i32).clamp(0, max_pos);
                if tgt_opt != plant.optical_pulse() {
                    let (cmd, _, _) = WholeSystemPlant::exact_single_leg_to(
                        &plant.clone_actuator(),
                        tgt_opt,
                        max_pps,
                    );
                    plant.move_to(EpisodePhase::ActiveAf, cmd, max_pps, false);
                } else {
                    plant.record_pose_sample();
                }
            }
            // Final exact intercept for `t_release + lag_ms`.
            let z_fin = spec
                .scene
                .snapshot_at(profile, ap, plant.time_ms() + lag_ms)
                .subject_ext_um;
            let tgt_fin = ((z_fin / u_p).round() as i32).clamp(0, max_pos);
            if tgt_fin != plant.optical_pulse() {
                let (cmd, _, _) = WholeSystemPlant::exact_single_leg_to(
                    &plant.clone_actuator(),
                    tgt_fin,
                    max_pps,
                );
                plant.move_to(EpisodePhase::ActiveAf, cmd, max_pps, false);
            }
        }

        let release_ms = plant.time_ms();
        let cap_snap = spec.scene.snapshot_at(profile, ap, release_ms + lag_ms);
        let roi_pdaf_fraction = compute_roi_pdaf_fraction(profile, spec.scene.initial_af_roi_norm);

        Ok(score_trial(ScoreInput {
            arm_id: ARM_KINEMATIC_ORACLE.to_owned(),
            is_oracle: true,
            granularity: MaskGranularity::Fine16x16,
            profile,
            spec,
            plant: &plant,
            s1_snap: &s1_snap,
            final_status: AfStatus::Locked,
            lock_ms,
            release_ms,
            afc_first_lock_opt,
            tracked_roi: cap_snap.subject_roi_norm,
            track_lost: false,
            roi_pdaf_fraction,
            snapped_to_occluder: false,
        }))
    }
}

fn execute_move_only(plant: &mut WholeSystemPlant, phase: EpisodePhase, kind: ActionKind) {
    match kind {
        ActionKind::MoveTo {
            target_pulse,
            max_pps,
            flyby,
        } => {
            plant.move_to(phase, target_pulse, max_pps, flyby);
        }
        ActionKind::MoveVia {
            via_pulse,
            target_pulse,
            max_pps,
        } => {
            plant.move_to(phase, via_pulse, max_pps, true);
            plant.move_to(phase, target_pulse, max_pps, false);
        }
        ActionKind::MoveAndFinish {
            via_pulse,
            target_pulse,
            max_pps,
            ..
        } => {
            if let Some(via) = via_pulse {
                plant.move_to(phase, via, max_pps, true);
            }
            plant.move_to(phase, target_pulse, max_pps, false);
        }
        ActionKind::Sleep | ActionKind::Hold { .. } | ActionKind::Finish(_) => {}
    }
}

fn check_occluder_snap(
    profile: &CameraProfile,
    ap: f64,
    spec: &TrialSpec,
    plant: &WholeSystemPlant,
) -> bool {
    let snap = spec.scene.snapshot_at(profile, ap, plant.time_ms());
    let Some(z_occ) = snap.occluder_ext_um else {
        return false;
    };
    let z_s = snap.subject_ext_um;
    let z_l = plant.optical_um();
    let hdof = profile.lens.half_dof_um(ap, profile.lens.coc_standard_um);
    (z_occ - z_s).abs() > 1.5 * hdof
        && (z_l - z_s).abs() > hdof
        && (z_l - z_occ).abs() < (z_l - z_s).abs()
}

fn compute_roi_pdaf_fraction(profile: &CameraProfile, roi: [f64; 4]) -> f64 {
    let Some(arr) = profile.phase_detect().array() else {
        return 0.0;
    };
    let mut hits = 0usize;
    for r in 0..16 {
        let ny = roi[1] + ((r as f64 + 0.5) / 16.0) * (roi[3] - roi[1]);
        for c in 0..16 {
            let nx = roi[0] + ((c as f64 + 0.5) / 16.0) * (roi[2] - roi[0]);
            if arr.contains_normalized(nx, ny) {
                hits += 1;
            }
        }
    }
    (hits as f64) / 256.0
}

/// Exact physical minimum post-S1 latency (`ms`) from `s1_snap` to land inside
/// `|z_opt - z_target_um| <= radius_um` under the exact `LeadscrewPlant` law.
fn min_post_s1_band_ms_at(
    s1_snap: &LeadscrewPlant,
    max_pps: u16,
    z_target_um: f64,
    radius_um: f64,
) -> f64 {
    let u_p = s1_snap.config().um_per_pulse.max(0.05);
    let cur_opt = s1_snap.optical_pulse();
    if (f64::from(cur_opt) * u_p - z_target_um).abs() <= radius_um + 1e-9 {
        return MIN_S1_DECISION_MS;
    }
    let soft_min = i32::from(s1_snap.config().lens.soft_min_pulse);
    let soft_max = i32::from(s1_snap.config().lens.soft_max_pulse);
    let lo = (((z_target_um - radius_um - 1e-9) / u_p).ceil() as i32).clamp(soft_min, soft_max);
    let hi = (((z_target_um + radius_um + 1e-9) / u_p).floor() as i32).clamp(soft_min, soft_max);
    let nearest = if lo <= hi {
        cur_opt.clamp(lo, hi)
    } else {
        ((z_target_um / u_p).round() as i32).clamp(soft_min, soft_max)
    };
    let (_, mv_ms, _) = WholeSystemPlant::exact_single_leg_to(s1_snap, nearest, max_pps);
    MIN_S1_DECISION_MS + mv_ms
}

fn compute_wobble(samples: &[MotionSample], start_ms: f64, end_ms: f64) -> Option<(f64, f64)> {
    let win: Vec<&MotionSample> = samples
        .iter()
        .filter(|s| s.t_ms >= start_ms - 1e-6 && s.t_ms <= end_ms + 1e-6)
        .collect();
    let dur_s = (end_ms - start_ms) * 1e-3;
    if win.len() < 2 || dur_s < 0.15 {
        return None;
    }
    let mean = win.iter().map(|s| f64::from(s.optical_pulse)).sum::<f64>() / (win.len() as f64);
    let var = win
        .iter()
        .map(|s| {
            let d = f64::from(s.optical_pulse) - mean;
            d * d
        })
        .sum::<f64>()
        / (win.len() as f64);
    let mut revs = 0u32;
    let mut last_dir = 0i32;
    for pair in win.windows(2) {
        let dp = pair[1].optical_pulse - pair[0].optical_pulse;
        if dp != 0 {
            let d = if dp > 0 { 1 } else { -1 };
            if last_dir != 0 && d != last_dir {
                revs += 1;
            }
            last_dir = d;
        }
    }
    Some((var.sqrt(), f64::from(revs) / dur_s))
}

struct ScoreInput<'a> {
    arm_id: String,
    is_oracle: bool,
    granularity: MaskGranularity,
    profile: &'a CameraProfile,
    spec: &'a TrialSpec,
    plant: &'a WholeSystemPlant,
    s1_snap: &'a LeadscrewPlant,
    final_status: AfStatus,
    lock_ms: f64,
    release_ms: f64,
    afc_first_lock_opt: Option<(f64, i32)>,
    tracked_roi: [f64; 4],
    track_lost: bool,
    roi_pdaf_fraction: f64,
    snapped_to_occluder: bool,
}

fn score_trial(inp: ScoreInput<'_>) -> WholeSystemTrialOutcome {
    let ScoreInput {
        arm_id,
        is_oracle,
        granularity,
        profile,
        spec,
        plant,
        s1_snap,
        final_status,
        lock_ms,
        release_ms,
        afc_first_lock_opt,
        tracked_roi,
        track_lost,
        roi_pdaf_fraction,
        snapped_to_occluder,
    } = inp;

    let ap = plant.aperture_f();
    let lag_ms = profile.body.shutter_lag_ms();
    let capture_ms = release_ms + lag_ms;
    let cap_snap = spec.scene.snapshot_at(profile, ap, capture_ms);
    let z_subj = cap_snap.subject_ext_um;
    let z_lens = plant.optical_um();
    let abs_defocus_um = (z_subj - z_lens).abs();
    let coc_um = profile.lens.coc_diameter_um(abs_defocus_um, ap);
    let coc_crit = profile.lens.coc_limit_um;
    let coc_std = profile.lens.coc_standard_um;
    let coc_severe = SEVERE_FALSE_LOCK_RATIO * coc_std;
    let hdof_std = profile.lens.half_dof_um(ap, coc_std);
    let hdof_crit = profile.lens.half_dof_um(ap, coc_crit);

    let optics = AnalyticDefocusOptics::default();
    let fw_opt = fw_optics_from_profile(profile);
    let mtf50_ratio = optics
        .evaluate_sharpness(&fw_opt, ap, z_subj - z_lens)
        .mtf50_ratio;

    let is_locked = final_status == AfStatus::Locked;
    let fired = if spec.shooting_mode == ShootingMode::FullPressSnap {
        matches!(final_status, AfStatus::Locked | AfStatus::SnapFallback)
    } else {
        is_locked
    };
    let sharp = fired && coc_um <= coc_std;
    let pixel_sharp = fired && coc_um <= coc_crit;
    let false_green_beep = is_locked && coc_um > coc_std;
    let severe_false_beep = is_locked && coc_um > coc_severe;
    let honest_abstain = spec.scene.is_unfocusable && !is_locked;

    // Wrong-target background / obstacle / occluder grab.
    let mut distractors = Vec::with_capacity(3);
    if (cap_snap.bg_ext_um - z_subj).abs() > 1.5 * hdof_std {
        distractors.push(cap_snap.bg_ext_um);
    }
    if let Some(zo) = cap_snap.obstacle_ext_um {
        if (zo - z_subj).abs() > 1.5 * hdof_std {
            distractors.push(zo);
        }
    }
    if let Some(occ) = spec.scene.occluder {
        let zo =
            gr_sim_camera::whole_system::VideoSceneSpec::dist_to_ext_um(profile, ap, occ.depth_m);
        if (zo - z_subj).abs() > 1.5 * hdof_std {
            distractors.push(zo);
        }
    }
    let has_distractor = !distractors.is_empty();
    let wrong_target_grab = fired
        && coc_um > coc_std
        && distractors.iter().any(|&zd| {
            let err_d = (z_lens - zd).abs();
            let sep = (zd - z_subj).abs();
            err_d < abs_defocus_um && err_d <= (2.0 * hdof_std).max(0.35 * sep)
        });

    // Visible focus hunt: >= 2 large optical reversals OR excess optical sweep > 35% stroke.
    let ms = plant.motion_summary();
    let u_p = plant.um_per_pulse().max(0.05);
    let stroke = f64::from(profile.actuator().pos_max_steps.max(1));
    let target_opt = ((z_subj / u_p).round() as i32).clamp(0, profile.actuator().pos_max_steps);
    let direct_req = (target_opt - ms.s1_optical_pulse).unsigned_abs();
    let excess_travel = ms.total_optical_travel_steps.saturating_sub(direct_req);
    let raw_span = (ms.max_optical_pulse - ms.min_optical_pulse).unsigned_abs();
    let raw_sweep_over_35 = f64::from(raw_span) > HUNT_SWEEP_FRAC * stroke;
    let visible_hunt =
        ms.large_optical_reversals >= 2 || f64::from(excess_travel) > HUNT_SWEEP_FRAC * stroke;

    // Tracking drop evaluated against true subject ROI at release/capture.
    let tracking_iou = roi_iou(tracked_roi, cap_snap.subject_roi_norm);
    let tracking_drop = track_lost || tracking_iou < TRACK_DROP_IOU_THRESH;

    // Stationary AF-C anti-wobble (post-lock window).
    let (afc_wobble_rms_steps, afc_wobble_reversals_per_s) = if spec.shooting_mode
        == ShootingMode::AfContinuous
        && spec.scene.is_stationary_wobble_check
    {
        let w_start = afc_first_lock_opt.map_or(release_ms, |(tl, _)| tl);
        match compute_wobble(plant.motion_samples(), w_start, release_ms) {
            Some((rms, rps)) => (Some(rms), Some(rps)),
            None => (None, None),
        }
    } else {
        (None, None)
    };

    // Exact per-trial post-S1 kinematic-oracle undercut check!
    let max_pps = plant.eff_max_sps();
    let (min_kin_sharp, min_kin_crit, undercut) = match spec.shooting_mode {
        ShootingMode::AfSingle | ShootingMode::FullPressSnap => {
            let mk_s = min_post_s1_band_ms_at(s1_snap, max_pps, z_subj, hdof_std);
            let mk_c = min_post_s1_band_ms_at(s1_snap, max_pps, z_subj, hdof_crit);
            let bad_s = sharp && release_ms + 1e-6 < mk_s;
            let bad_c = pixel_sharp && release_ms + 1e-6 < mk_c;
            (mk_s, mk_c, bad_s || bad_c)
        }
        ShootingMode::AfContinuous => {
            // Check BOTH initial lock instant (if sharp there) AND final S2 release instant.
            let mk_rel_s = min_post_s1_band_ms_at(s1_snap, max_pps, z_subj, hdof_std);
            let mk_rel_c = min_post_s1_band_ms_at(s1_snap, max_pps, z_subj, hdof_crit);
            let mut bad = (sharp && release_ms + 1e-6 < mk_rel_s)
                || (pixel_sharp && release_ms + 1e-6 < mk_rel_c);
            let (mk_s, mk_c) = if let Some((tl, opt_l)) = afc_first_lock_opt {
                let z_l = spec
                    .scene
                    .snapshot_at(profile, ap, tl + lag_ms)
                    .subject_ext_um;
                let err_l = (f64::from(opt_l) * u_p - z_l).abs();
                let ms_l = min_post_s1_band_ms_at(s1_snap, max_pps, z_l, hdof_std);
                let mc_l = min_post_s1_band_ms_at(s1_snap, max_pps, z_l, hdof_crit);
                if err_l <= hdof_std && tl + 1e-6 < ms_l {
                    bad = true;
                }
                if err_l <= hdof_crit && tl + 1e-6 < mc_l {
                    bad = true;
                }
                (ms_l, mc_l)
            } else {
                (mk_rel_s, mk_rel_c)
            };
            (mk_s, mk_c, bad)
        }
    };

    let audit = plant.safety_audit();
    let energy = plant.energy().estimate_shot(plant.battery());

    WholeSystemTrialOutcome {
        arm_id,
        is_oracle,
        granularity,
        camera_id: spec.camera_id.clone(),
        scene_id: spec.scene_id.clone(),
        scenario: spec.scenario,
        subcase: spec.subcase,
        shooting_mode: spec.shooting_mode,
        power_mode: spec.power_mode,
        trial_index: spec.trial_index,
        seed: spec.seed,
        status: final_status,
        is_unfocusable: spec.scene.is_unfocusable,
        is_stationary_wobble_check: spec.scene.is_stationary_wobble_check,
        is_walk_whip_pan_5s: spec.is_walk_whip_pan_5s,
        has_occluder: spec.scene.occluder.is_some(),
        has_distractor,
        lock_time_ms: lock_ms,
        release_time_ms: release_ms,
        capture_time_ms: capture_ms,
        abs_defocus_um,
        coc_um,
        mtf50_ratio,
        sharp,
        pixel_sharp,
        false_green_beep,
        severe_false_beep,
        honest_abstain,
        visible_hunt,
        raw_sweep_over_35,
        wrong_target_grab,
        snapped_to_occluder,
        tracking_drop,
        tracking_iou,
        roi_pdaf_fraction,
        total_motor_steps: ms.total_motor_steps,
        total_optical_travel_steps: ms.total_optical_travel_steps,
        large_optical_reversals: ms.large_optical_reversals,
        afc_wobble_rms_steps,
        afc_wobble_reversals_per_s,
        min_kinematic_sharp_ms: min_kin_sharp,
        min_kinematic_crit_ms: min_kin_crit,
        kinematic_oracle_undercut: undercut,
        safety_violations: audit.safety_violations,
        slew_violations: audit.slew_violations,
        preview_duty_violations: audit.preview_duty_violations,
        max_preview_duty_pct: 100.0 * audit.max_preview_duty_10s,
        energy,
    }
}

fn oracle_mask_desc(gran: MaskGranularity) -> ArmDescriptor {
    let (id, name) = match gran {
        MaskGranularity::Fine16x16 => (
            ARM_ORACLE_MASK_16X16,
            "Oracle mask + new Stages 1+3+4 (16×16) [ceiling]",
        ),
        MaskGranularity::Tile8x8 => (
            ARM_ORACLE_MASK_8X8,
            "Oracle mask + new Stages 1+3+4 (8×8 tiles) [ceiling]",
        ),
        MaskGranularity::Tile4x4 => (
            ARM_ORACLE_MASK_4X4,
            "Oracle mask + new Stages 1+3+4 (4×4 tiles) [ceiling]",
        ),
    };
    ArmDescriptor {
        id: id.to_owned(),
        display_name: name.to_owned(),
        is_oracle: true,
        granularity: gran,
    }
}

/// Runs the complete whole-system multi-frame benchmark and builds a
/// deterministic [`WholeSystemReport`].
///
/// Fails closed with [`WholeSystemError::HoldoutForbidden`] (`0` disk reads)
/// when `cfg.split == DatasetSplit::LockedHoldout`.
pub fn run_whole_system_benchmark(
    cfg: &WholeSystemConfig,
) -> Result<WholeSystemReport, WholeSystemError> {
    // Line 1: validate (checks `LockedHoldout` BEFORE any filesystem access).
    cfg.validate()?;
    if cfg.stop18k_weights.is_some()
        && !cfg
            .grmk_weights
            .iter()
            .any(|w| w.receipt.tier == GrmkTier::Small)
    {
        return Err(WholeSystemError::InvalidConfig(
            "stop18k_weights (--afqw-stop18k) requires GrmkTier::Small (--grmk-small) to be loaded"
                .to_owned(),
        ));
    }
    let bank = load_whole_system_scenes(&cfg.scene_source, cfg.split)?;
    let runner = WholeSystemRunner {
        domain_randomization: cfg.domain_randomization,
        ambient_temp_c: cfg.ambient_temp_c,
        noise_scale: 1.0,
    };

    let mut grans = cfg.oracle_mask_granularities.clone();
    if !grans.contains(&MaskGranularity::Fine16x16) {
        grans.insert(0, MaskGranularity::Fine16x16);
    }

    let mut arms = vec![
        ArmDescriptor {
            id: ARM_STOCK_STYLE.to_owned(),
            display_name: "Stock-style AF".to_owned(),
            is_oracle: false,
            granularity: MaskGranularity::Fine16x16,
        },
        ArmDescriptor {
            id: ARM_UPGRADED_DA1BBD41.to_owned(),
            display_name: "Upgraded focus loop (da1bbd41, loose box)".to_owned(),
            is_oracle: false,
            granularity: MaskGranularity::Fine16x16,
        },
    ];
    if cfg.include_ablations {
        arms.push(ArmDescriptor {
            id: ARM_SERVO_134_ONLY.to_owned(),
            display_name: "New focus loop only (Stages 1+3+4, loose box, no tracker)".to_owned(),
            is_oracle: false,
            granularity: MaskGranularity::Fine16x16,
        });
        arms.push(ArmDescriptor {
            id: ARM_STOCK_PLUS_STAGE2.to_owned(),
            display_name: "Stock focus + new Stage-2 tracker & mask only (zero extra weights)"
                .to_owned(),
            is_oracle: false,
            granularity: MaskGranularity::Fine16x16,
        });
        if cfg
            .grmk_weights
            .iter()
            .any(|w| w.receipt.tier == GrmkTier::Small)
        {
            arms.push(ArmDescriptor {
                id: ARM_STOCK_PLUS_STAGE2_GRMK.to_owned(),
                display_name: "Stock focus + new Stage-2 tracker & mask only (SMALL 250 KB)"
                    .to_owned(),
                is_oracle: false,
                granularity: MaskGranularity::Fine16x16,
            });
        }
    }
    // Always register the zero-extra-blob 4-stage end-to-end cooperative controller (`is_oracle: false`).
    arms.push(ArmDescriptor {
        id: ARM_COOP_ZERO_WEIGHT_16X16.to_owned(),
        display_name: "Full 4-stage AF (zero extra weights, 16×16)".to_owned(),
        is_oracle: false,
        granularity: MaskGranularity::Fine16x16,
    });
    if cfg.include_ablations {
        for &g in &grans {
            match g {
                MaskGranularity::Fine16x16 => {}
                MaskGranularity::Tile8x8 => arms.push(ArmDescriptor {
                    id: ARM_COOP_ZERO_WEIGHT_8X8.to_owned(),
                    display_name: "Full 4-stage AF (zero extra weights, 8×8 tiles)".to_owned(),
                    is_oracle: false,
                    granularity: g,
                }),
                MaskGranularity::Tile4x4 => arms.push(ArmDescriptor {
                    id: ARM_COOP_ZERO_WEIGHT_4X4.to_owned(),
                    display_name: "Full 4-stage AF (zero extra weights, 4×4 tiles)".to_owned(),
                    is_oracle: false,
                    granularity: g,
                }),
            }
        }
    }
    // Register any supplied fail-closed validated `GRMK v1` capacity tiers (`NANO`, `SMALL`, `MED`).
    let mut sorted_grmk = cfg.grmk_weights.clone();
    sorted_grmk.sort_by_key(|w| w.receipt.tier);
    sorted_grmk.dedup_by_key(|w| w.receipt.tier);
    for gw in &sorted_grmk {
        let tier = gw.receipt.tier;
        arms.push(ArmDescriptor {
            id: tier.arm_id(MaskGranularity::Fine16x16).to_owned(),
            display_name: tier.display_name(MaskGranularity::Fine16x16).to_owned(),
            is_oracle: false,
            granularity: MaskGranularity::Fine16x16,
        });
        if cfg.include_ablations && matches!(tier, GrmkTier::Small | GrmkTier::Med) {
            for &g in &grans {
                if g != MaskGranularity::Fine16x16 {
                    arms.push(ArmDescriptor {
                        id: tier.arm_id(g).to_owned(),
                        display_name: tier.display_name(g).to_owned(),
                        is_oracle: false,
                        granularity: g,
                    });
                }
            }
        }
    }
    if cfg.stop18k_weights.is_some()
        && sorted_grmk
            .iter()
            .any(|w| w.receipt.tier == GrmkTier::Small)
    {
        arms.push(ArmDescriptor {
            id: ARM_COOP_GRMK_SMALL_STOP18K_16X16.to_owned(),
            display_name: "Full 4-stage AF + mask net (SMALL 250 KB) + 18 KB stop check".to_owned(),
            is_oracle: false,
            granularity: MaskGranularity::Fine16x16,
        });
    }
    // Diagnostic-only upper bounds (`is_oracle: true`), strictly separated from all causal arms.
    for &g in &grans {
        arms.push(oracle_mask_desc(g));
    }
    arms.push(ArmDescriptor {
        id: ARM_KINEMATIC_ORACLE.to_owned(),
        display_name: "Kinematic motor-only oracle [ceiling]".to_owned(),
        is_oracle: true,
        granularity: MaskGranularity::Fine16x16,
    });

    // Partition work deterministically into `(camera_idx, power_mode)` jobs.
    let mut jobs: Vec<(usize, PowerMode)> = Vec::new();
    for ci in 0..cfg.cameras.len() {
        for &pm in &cfg.power_modes {
            jobs.push((ci, pm));
        }
    }

    let n_workers = cfg.threads.clamp(1, jobs.len().max(1));
    let mut job_results: Vec<Result<Vec<WholeSystemTrialOutcome>, WholeSystemError>> =
        Vec::with_capacity(jobs.len());

    if n_workers == 1 {
        for &(ci, pm) in &jobs {
            job_results.push(run_camera_power_job(cfg, &bank, &runner, &grans, ci, pm));
        }
    } else {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Mutex;
        let next_idx = AtomicUsize::new(0);
        type JobSlot = Mutex<Option<Result<Vec<WholeSystemTrialOutcome>, WholeSystemError>>>;
        let slots: Vec<JobSlot> = (0..jobs.len()).map(|_| Mutex::new(None)).collect();
        std::thread::scope(|scope| {
            for _ in 0..n_workers {
                scope.spawn(|| loop {
                    let ji = next_idx.fetch_add(1, Ordering::Relaxed);
                    if ji >= jobs.len() {
                        break;
                    }
                    let (ci, pm) = jobs[ji];
                    let res = run_camera_power_job(cfg, &bank, &runner, &grans, ci, pm);
                    *slots[ji].lock().expect("job slot lock") = Some(res);
                });
            }
        });
        for slot in slots {
            let item = slot
                .into_inner()
                .expect("job slot lock")
                .expect("job completed");
            job_results.push(item);
        }
    }

    let mut all_outcomes = Vec::new();
    for res in job_results {
        all_outcomes.extend(res?);
    }

    Ok(build_report(cfg, &bank, &arms, &all_outcomes))
}

fn run_camera_power_job(
    cfg: &WholeSystemConfig,
    bank: &LoadedSceneBank,
    runner: &WholeSystemRunner,
    grans: &[MaskGranularity],
    camera_idx: usize,
    power_mode: PowerMode,
) -> Result<Vec<WholeSystemTrialOutcome>, WholeSystemError> {
    let profile = &cfg.cameras[camera_idx];
    let specs =
        build_whole_system_suite(profile, bank, power_mode, cfg.trials_per_scenario, cfg.seed)?;
    let is_primary = power_mode == cfg.primary_power_mode;
    let run_abl = is_primary && cfg.include_ablations;
    let active_grans: Vec<MaskGranularity> = if is_primary {
        grans.to_vec()
    } else {
        vec![MaskGranularity::Fine16x16]
    };

    let mut sorted_grmk = cfg.grmk_weights.clone();
    sorted_grmk.sort_by_key(|w| w.receipt.tier);
    sorted_grmk.dedup_by_key(|w| w.receipt.tier);
    let small_w = sorted_grmk
        .iter()
        .find(|w| w.receipt.tier == GrmkTier::Small)
        .cloned();

    let mut stock = StockStyleAfController::new();
    let mut upgraded = UpgradedFocusLoopController::new();
    let mut servo_only =
        run_abl.then(|| CooperativeWholeSystemController::new(CooperativeVariant::Servo134Only));
    let mut stock_s2 = run_abl.then(StockPlusStage2Controller::new_zero_weight);
    let mut stock_s2_grmk = if run_abl {
        small_w
            .clone()
            .map(StockPlusStage2Controller::new_with_grmk)
    } else {
        None
    };

    let zero_grans: Vec<MaskGranularity> = if run_abl {
        active_grans.clone()
    } else {
        vec![MaskGranularity::Fine16x16]
    };
    let mut coop_zero: Vec<(MaskGranularity, CooperativeWholeSystemController)> = zero_grans
        .iter()
        .map(|&g| {
            (
                g,
                CooperativeWholeSystemController::new(
                    CooperativeVariant::ZeroWeightClassicalPersonHead(g),
                ),
            )
        })
        .collect();

    let mut coop_grmk: Vec<(MaskGranularity, CooperativeWholeSystemController)> = Vec::new();
    for gw in &sorted_grmk {
        let tier = gw.receipt.tier;
        let t_grans: Vec<MaskGranularity> =
            if run_abl && matches!(tier, GrmkTier::Small | GrmkTier::Med) {
                active_grans.clone()
            } else {
                vec![MaskGranularity::Fine16x16]
            };
        for g in t_grans {
            coop_grmk.push((
                g,
                CooperativeWholeSystemController::new(CooperativeVariant::TrainedGrmk {
                    weights: gw.clone(),
                    granularity: g,
                }),
            ));
        }
    }

    let mut coop_stop18k = match (small_w, cfg.stop18k_weights.clone()) {
        (Some(weights), Some(stop18k)) => Some(CooperativeWholeSystemController::new(
            CooperativeVariant::TrainedGrmkWithStop18k { weights, stop18k },
        )),
        _ => None,
    };

    let mut oracles: Vec<(MaskGranularity, OracleStage134Controller)> = active_grans
        .iter()
        .map(|&g| (g, OracleStage134Controller::new(g)))
        .collect();

    let per_spec = 4 + coop_zero.len() + coop_grmk.len() + oracles.len();
    let mut out = Vec::with_capacity(specs.len() * per_spec);
    for spec in &specs {
        // Every causal arm runs strictly via `run_causal_trial` (`is_oracle: false`, zero access
        // to `OracleSideInfo`).
        out.push(runner.run_causal_trial(profile, spec, MaskGranularity::Fine16x16, &mut stock)?);
        out.push(runner.run_causal_trial(
            profile,
            spec,
            MaskGranularity::Fine16x16,
            &mut upgraded,
        )?);
        if let Some(ref mut c) = servo_only {
            out.push(runner.run_causal_trial(profile, spec, MaskGranularity::Fine16x16, c)?);
        }
        if let Some(ref mut c) = stock_s2 {
            out.push(runner.run_causal_trial(profile, spec, MaskGranularity::Fine16x16, c)?);
        }
        if let Some(ref mut c) = stock_s2_grmk {
            out.push(runner.run_causal_trial(profile, spec, MaskGranularity::Fine16x16, c)?);
        }
        for (g, c) in &mut coop_zero {
            out.push(runner.run_causal_trial(profile, spec, *g, c)?);
        }
        for (g, c) in &mut coop_grmk {
            out.push(runner.run_causal_trial(profile, spec, *g, c)?);
        }
        if let Some(ref mut c) = coop_stop18k {
            out.push(runner.run_causal_trial(profile, spec, MaskGranularity::Fine16x16, c)?);
        }
        // Strictly separate `is_oracle: true` diagnostic upper bounds.
        for (g, oc) in &mut oracles {
            out.push(runner.run_oracle_trial(profile, spec, *g, oc)?);
        }
        out.push(runner.run_kinematic_oracle_trial(profile, spec)?);
    }
    Ok(out)
}
