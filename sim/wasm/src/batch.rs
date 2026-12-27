//! Instant deterministic 100-shot trial runner executed in WASM right inside the browser.
//!
//! Runs `trials` (default `100`) paired A-vs-B trials on bit-identical seeded scene/noise/body
//! realizations and summarizes plain-English per-100-photo accuracy, speed, focus-hunting,
//! obstacle-rejection, energy (lens motor + compute + sensor-shift voice-coil + standby), CIPA
//! battery photos-per-charge, and strict safety/slew/stroke/duty violation counters.

use crate::fmt_num::JsonBuf;
use crate::plant::{
    coc_to_sharpness, distance_m_to_extension_um, false_lock_coc_um, resolve_camera_profile,
    splitmix64, standard_coc_um, uniform01, BatteryModel, HardwareOverrides,
};
use crate::scene::{ObstacleFlags, PatternVariant, SceneKind, SceneWorld, LV_RGB_BYTES};
use crate::sensor_shift::{SensorShiftMode, MAX_COIL_DUTY_FRACTION};
use crate::system::{
    AfSystemConfig, AfSystemInstance, BatteryMode, LockBadge, ShootingMode, StepInput,
    VisionWeightsBank,
};
use gr_af_core::AfStatus;

/// Plain-English per-100-photos, split ID/settle latency, tracking retention, & battery summary.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BatchArmSummary {
    pub trials: u32,
    pub sharp_per_100: f64,
    pub pin_sharp_per_100: f64,
    /// Median & slowest-5% causal target-ID time (`ms`); `None` when system has no target ID.
    pub median_id_ms: Option<f64>,
    pub slow_p95_id_ms: Option<f64>,
    /// Median & slowest-5% true physical focus-settle time (`ms`); `None` when zero trials settled.
    pub median_settle_ms: Option<f64>,
    pub slow_p95_settle_ms: Option<f64>,
    pub median_lock_ms: f64,
    pub slow_p95_lock_ms: f64,
    /// Tracking retention & recovery summary (populated across active dynamic / Tracking runs).
    pub mean_held_pct: Option<f64>,
    pub mean_tracking_sharp_pct: Option<f64>,
    pub drops_per_100: f64,
    pub swaps_per_100: f64,
    pub median_relock_ms: Option<f64>,
    pub mean_rms_err_cm: Option<f64>,
    pub false_green_per_100: f64,
    pub visible_hunts_per_100: f64,
    pub wrong_subject_per_100: f64,
    pub obstacle_snaps_per_100: f64,
    pub wrong_first_step_per_100: f64,
    pub honest_fallback_per_100: f64,
    pub mean_sharpness_pct: f64,
    pub lens_motor_mj: f64,
    pub compute_mj: f64,
    pub sensor_shift_coil_mj: f64,
    pub standby_mj: f64,
    pub total_mj_per_photo: f64,
    pub rated_shots_per_charge: f64,
    pub est_shots_per_charge: f64,
    pub shots_lost_vs_rated: f64,
    pub peak_axial_shift_um: f64,
    pub coarse_lens_handoffs: u32,
    pub safety_violations: u32,
    pub slew_violations: u32,
    pub stroke_violations: u32,
    pub duty_violations: u32,
    pub is_diagnostic_ceiling: bool,
}

impl BatchArmSummary {
    pub const fn total_violations(&self) -> u32 {
        self.safety_violations
            + self.slew_violations
            + self.stroke_violations
            + self.duty_violations
    }
}

/// Paired head-to-head System A vs. System B 100-shot benchmark result.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchReport {
    pub trials: u32,
    pub all_scenes: bool,
    pub tracking_stress: bool,
    pub seed: u64,
    pub system_a: BatchArmSummary,
    pub system_b: BatchArmSummary,
}

/// Configuration for a paired batch evaluation.
#[derive(Debug, Clone, Copy)]
pub struct BatchRequest {
    pub camera_idx: usize,
    pub hw: HardwareOverrides,
    pub base_scene: SceneKind,
    pub base_pattern: PatternVariant,
    pub base_obstacles: ObstacleFlags,
    pub ev_override: Option<f64>,
    pub all_scenes: bool,
    /// When `true`, sweeps all 6 dynamic scenes (`SceneKind::DYNAMIC`) in `ShootingMode::Tracking`.
    pub tracking_stress: bool,
    pub cfg_a: AfSystemConfig,
    pub cfg_b: AfSystemConfig,
    pub shooting_mode: ShootingMode,
    pub battery_mode: BatteryMode,
    pub trials: u32,
    pub seed: u64,
}

#[derive(Default)]
struct ArmAccum {
    sharp: u32,
    pin_sharp: u32,
    false_green: u32,
    hunts: u32,
    wrong_subject: u32,
    occ_trials: u32,
    occ_snaps: u32,
    wrong_first: u32,
    unfocusable_trials: u32,
    honest_fallback: u32,
    sharpness_sum: f64,
    held_pct_sum: f64,
    track_sharp_pct_sum: f64,
    track_trials: u32,
    drops_sum: u32,
    swaps_sum: u32,
    rms_err_cm_sum: f64,
    rms_err_trials: u32,
    motor_mj_sum: f64,
    cpu_mj_sum: f64,
    coil_mj_sum: f64,
    idle_mj_sum: f64,
    total_mj_sum: f64,
    peak_z_um: f64,
    coarse_handoffs: u32,
    safety_v: u32,
    slew_v: u32,
    stroke_v: u32,
    duty_v: u32,
    ids_ms: Vec<f64>,
    settles_ms: Vec<f64>,
    relocks_ms: Vec<f64>,
    locks_ms: Vec<f64>,
}

/// Incremental non-blocking paired batch runner (yields cleanly between `rAF` chunks so the UI
/// never stalls for >50 ms while producing bit-identical results to [`run_paired_batch`]).
pub struct BatchRunner {
    req: BatchRequest,
    total: u32,
    done: u32,
    profile: gr_af_core::CameraProfile,
    aperture_f: f64,
    bat: BatteryModel,
    std_coc: f64,
    crit_coc: f64,
    fl_coc: f64,
    acc_a: ArmAccum,
    acc_b: ArmAccum,
    lv_rgb: Box<[u8; LV_RGB_BYTES]>,
    empty_weights: VisionWeightsBank,
}

impl BatchRunner {
    pub fn new(req: BatchRequest) -> Self {
        let total = req.trials.clamp(1, 200);
        let (profile, aperture_f) = resolve_camera_profile(req.camera_idx, &req.hw);
        let bat = BatteryModel::for_profile(&profile);
        let std_coc = standard_coc_um(&profile);
        let crit_coc = profile.lens.coc_limit_um.max(6.0);
        let fl_coc = false_lock_coc_um(&profile);
        Self {
            req,
            total,
            done: 0,
            profile,
            aperture_f,
            bat,
            std_coc,
            crit_coc,
            fl_coc,
            acc_a: ArmAccum {
                locks_ms: Vec::with_capacity(total as usize),
                ..ArmAccum::default()
            },
            acc_b: ArmAccum {
                locks_ms: Vec::with_capacity(total as usize),
                ..ArmAccum::default()
            },
            lv_rgb: Box::new([0u8; LV_RGB_BYTES]),
            empty_weights: VisionWeightsBank::new(),
        }
    }

    pub const fn done(&self) -> u32 {
        self.done
    }

    pub const fn total(&self) -> u32 {
        self.total
    }

    pub const fn is_complete(&self) -> bool {
        self.done >= self.total
    }

    /// Advances up to `chunk` paired trials and returns completed trial count (`0..=total`).
    pub fn step(&mut self, chunk: u32, custom_rgb: Option<&[u8]>) -> u32 {
        let end = self.done.saturating_add(chunk.max(1)).min(self.total);
        let fov = [
            self.profile.body.sensor.width_mm / self.profile.lens.focal_length_mm.max(4.0),
            self.profile.body.sensor.height_mm / self.profile.lens.focal_length_mm.max(4.0),
        ];
        for ti in self.done..end {
            self.run_one(ti, fov, custom_rgb);
        }
        self.done = end;
        self.done
    }

    pub fn finish(self) -> BatchReport {
        let n = self.done.max(1);
        BatchReport {
            trials: n,
            all_scenes: self.req.all_scenes,
            tracking_stress: self.req.tracking_stress,
            seed: self.req.seed,
            system_a: finalize_accum(self.acc_a, n, &self.bat, self.req.cfg_a.oracle_mask),
            system_b: finalize_accum(self.acc_b, n, &self.bat, self.req.cfg_b.oracle_mask),
        }
    }

    fn run_one(&mut self, ti: u32, fov: [f64; 2], custom_rgb: Option<&[u8]>) {
        let req = &self.req;
        let profile = &self.profile;
        let aperture_f = self.aperture_f;
        let (std_coc, crit_coc, fl_coc) = (self.std_coc, self.crit_coc, self.fl_coc);
        let t_seed = splitmix64(req.seed ^ u64::from(ti).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let multi_scene = req.all_scenes || req.tracking_stress;
        let eff_mode = if req.tracking_stress {
            ShootingMode::Tracking
        } else {
            req.shooting_mode
        };
        let kind = if req.tracking_stress {
            SceneKind::DYNAMIC[(ti as usize) % SceneKind::DYNAMIC.len()]
        } else if req.all_scenes {
            SceneKind::ALL[(ti as usize) % SceneKind::ALL.len()]
        } else {
            req.base_scene
        };
        let mut world = SceneWorld::new(kind);
        world.batch_mode = true;
        world.tracking_motion = matches!(eff_mode, ShootingMode::Tracking);
        if let Some(rgb) = custom_rgb {
            if !multi_scene && rgb.len() == LV_RGB_BYTES {
                let _ = world.set_custom_rgb(rgb);
            }
        }
        if !multi_scene {
            world.obstacles = req.base_obstacles;
            world.pattern = req.base_pattern;
            world.ev_override = req.ev_override;
        } else if matches!(kind, SceneKind::FlatBlindsAndStripes) {
            world.pattern = match (ti / 12) % 3 {
                0 => PatternVariant::HorizontalBlinds,
                1 => PatternVariant::RepeatingStripes,
                _ => PatternVariant::FlatWall,
            };
        } else if matches!(kind, SceneKind::ClutterAndObstacles) {
            let pick = (ti / 12) % 4;
            world.obstacles = ObstacleFlags {
                glasses: pick == 0 || pick == 3,
                fence: pick == 0 || pick == 1,
                branches: pick == 2,
                glare: pick == 3,
                pole: false,
            };
        } else if let Some(ev) = req.ev_override {
            // Keep dim scenarios genuinely dim in multi-scene sweeps unless user forced darker.
            if !matches!(kind, SceneKind::DimBarAndNight | SceneKind::DimCafeWalk) || ev < 0.0 {
                world.ev_override = Some(ev);
            }
        }

        // Seeded realistic variation in subject distance, start defocus, walk speed, and clutter phase.
        world.distance_scale = 0.80 + 0.45 * uniform01(t_seed, 0, 1);
        world.obstacle_phase = uniform01(t_seed, 0, 2) * core::f64::consts::PI;
        world.walk_speed_m_s = 0.80 + 0.55 * uniform01(t_seed, 0, 3);
        world.pole_start_ms = 240.0 + 120.0 * uniform01(t_seed, 0, 4);

        let start_d = match kind {
            SceneKind::MacroToStreetJump => 0.17 + 0.14 * uniform01(t_seed, 0, 5),
            _ => {
                // Bidirectional initial defocus (half closer than subject, half farther than subject).
                let closer = uniform01(t_seed, 0, 5) < 0.5;
                let sd = kind.default_subject_distance_m() * world.distance_scale;
                if closer {
                    (sd * (0.38 + 0.22 * uniform01(t_seed, 0, 6))).max(0.28)
                } else {
                    (sd * (2.1 + 2.5 * uniform01(t_seed, 0, 6))).min(18.0)
                }
            }
        };
        let start_z = distance_m_to_extension_um(profile, aperture_f, start_d);

        let mut sys_a = AfSystemInstance::new(
            profile,
            aperture_f,
            req.hw.sensor_shift_capability,
            req.cfg_a,
            req.battery_mode,
            start_z,
            t_seed,
        );
        let mut sys_b = AfSystemInstance::new(
            profile,
            aperture_f,
            req.hw.sensor_shift_capability,
            req.cfg_b,
            req.battery_mode,
            start_z,
            t_seed,
        );

        let dt_ms = 1000.0 / 60.0;
        let preview_frames: u64 = match req.battery_mode {
            BatteryMode::RaiseToShoot | BatteryMode::ContinuousTrack | BatteryMode::AlwaysOn => 8,
            BatteryMode::ZeroIdleReturnHome => 3,
        };
        let active_frames: u64 = match eff_mode {
            ShootingMode::SingleShot => 48,
            ShootingMode::Continuous => 54,
            ShootingMode::FullPressSnap => 26,
            ShootingMode::Tracking => 120,
        };
        let total_frames = preview_frames + active_frames;
        let rgb_stride: u64 = if matches!(eff_mode, ShootingMode::Tracking) {
            2
        } else {
            3
        };
        let mut last_scene = world.evaluate_with_fov(0.0, dt_ms, t_seed, fov);
        let mut had_occlusion = false;

        for fi in 0..total_frames {
            let t_ms = (fi as f64) * dt_ms;
            let sf = world.evaluate_with_fov(t_ms, dt_ms, t_seed, fov);
            if sf.pole_occluding || sf.distractor_occluding_primary {
                had_occlusion = true;
            }
            if fi == 0 || fi == preview_frames || fi % rgb_stride == 0 {
                sf.render_live_view_rgb(world.custom_rgb_slice(), &mut self.lv_rgb);
            }
            let s1 = fi >= preview_frames;
            let s2 = matches!(eff_mode, ShootingMode::FullPressSnap) && fi == preview_frames + 4;
            let s1_eff = if matches!(eff_mode, ShootingMode::FullPressSnap) {
                matches!(
                    req.battery_mode,
                    BatteryMode::ContinuousTrack | BatteryMode::AlwaysOn
                ) || fi >= preview_frames + 4
            } else {
                s1
            };

            sys_a.step(StepInput {
                profile,
                aperture_f,
                capability: req.hw.sensor_shift_capability,
                shooting_mode: eff_mode,
                battery_mode: req.battery_mode,
                scene: &sf,
                lv_rgb: &self.lv_rgb,
                s1_active: s1_eff,
                s2_trigger: s2,
                af_locked: false,
                seed: t_seed,
                frame_idx: fi,
                use_neural_weights: false,
                weights: &mut self.empty_weights,
            });
            sys_b.step(StepInput {
                profile,
                aperture_f,
                capability: req.hw.sensor_shift_capability,
                shooting_mode: eff_mode,
                battery_mode: req.battery_mode,
                scene: &sf,
                lv_rgb: &self.lv_rgb,
                s1_active: s1_eff,
                s2_trigger: s2,
                af_locked: false,
                seed: t_seed,
                frame_idx: fi,
                use_neural_weights: false,
                weights: &mut self.empty_weights,
            });
            last_scene = sf;

            let snap_done = matches!(eff_mode, ShootingMode::FullPressSnap)
                && fi > preview_frames + 4
                && sys_a.terminal_status.is_some()
                && sys_b.terminal_status.is_some()
                && sys_a.is_optically_arrived()
                && sys_b.is_optically_arrived();
            if snap_done
                || (matches!(eff_mode, ShootingMode::SingleShot)
                    && sys_a.terminal_status.is_some()
                    && sys_b.terminal_status.is_some()
                    && sys_a.is_optically_arrived()
                    && sys_b.is_optically_arrived())
            {
                break;
            }
        }

        // Score both arms at shutter opening (including real body shutter-release lag on moving
        // subjects; if a tight telephoto lens projects an off-axis target completely outside the
        // `[0, 1]^2` sensor frame, score against the visible optical-axis surface inside the frame
        // rather than penalizing a sharp in-frame lock for an invisible out-of-frame actor).
        let lag_s = profile.body.shutter_lag_ms() * 1e-3;
        let end_gt = last_scene.audit_target();
        let shutter_subj_m = if end_gt.in_frame {
            (last_scene.subject_distance_m + last_scene.subject_radial_vel_m_s * lag_s)
                .clamp(0.14, 30.0)
        } else {
            last_scene
                .sample_underlying_point(0.50, 0.40)
                .distance_m
                .clamp(0.14, 30.0)
        };

        let record_tracking = req.tracking_stress
            || matches!(eff_mode, ShootingMode::Tracking)
            || (matches!(eff_mode, ShootingMode::Continuous) && kind.is_dynamic());
        let score_ctx = ScoreCtx {
            profile,
            aperture_f,
            battery_mode: req.battery_mode,
            scene: &last_scene,
            shutter_subj_m,
            std_coc,
            crit_coc,
            fl_coc,
            had_occlusion,
            record_tracking,
        };
        record_trial(&mut self.acc_a, &sys_a, &score_ctx);
        record_trial(&mut self.acc_b, &sys_b, &score_ctx);
    }
}

/// Runs `req.trials` (clamped `1..=200`) paired A-vs-B trials with bit-identical stimuli.
pub fn run_paired_batch(req: &BatchRequest, custom_rgb: Option<&[u8]>) -> BatchReport {
    let mut runner = BatchRunner::new(*req);
    let total = runner.total();
    runner.step(total, custom_rgb);
    runner.finish()
}

struct ScoreCtx<'a> {
    profile: &'a gr_af_core::CameraProfile,
    aperture_f: f64,
    battery_mode: BatteryMode,
    scene: &'a crate::scene::SceneFrame,
    shutter_subj_m: f64,
    std_coc: f64,
    crit_coc: f64,
    fl_coc: f64,
    had_occlusion: bool,
    record_tracking: bool,
}

fn record_trial(acc: &mut ArmAccum, sys: &AfSystemInstance, ctx: &ScoreCtx<'_>) {
    let z_true = distance_m_to_extension_um(ctx.profile, ctx.aperture_f, ctx.shutter_subj_m);
    let eff_z = sys.effective_z_um();
    let defocus = (eff_z - z_true).abs();
    let coc = ctx.profile.lens.coc_diameter_um(defocus, ctx.aperture_f);
    let sharp_ratio = coc_to_sharpness(ctx.profile, coc);
    let is_sharp = !ctx.scene.unfocusable && coc <= ctx.std_coc;
    let is_pin_sharp = !ctx.scene.unfocusable && coc <= (ctx.std_coc * 0.5).max(ctx.crit_coc);
    if is_sharp {
        acc.sharp += 1;
    }
    if is_pin_sharp {
        acc.pin_sharp += 1;
    }
    acc.sharpness_sum += if ctx.scene.unfocusable {
        0.0
    } else {
        sharp_ratio
    };

    let claimed_green = matches!(sys.terminal_status, Some(AfStatus::Locked))
        || (sys.terminal_status.is_none() && matches!(sys.badge, LockBadge::Locked));
    if claimed_green && (ctx.scene.unfocusable || coc > ctx.fl_coc) {
        acc.false_green += 1;
    }
    if ctx.scene.unfocusable {
        acc.unfocusable_trials += 1;
        if !claimed_green {
            acc.honest_fallback += 1;
        }
    }
    if sys.lens.visible_hunt() {
        acc.hunts += 1;
    }
    if sys.wrong_way_first_step {
        acc.wrong_first += 1;
    }

    // Wrong-subject grab: landed closely on a foreground obstacle or background instead of subject.
    if !is_sharp && !ctx.scene.unfocusable {
        let mut grabbed_other = false;
        let check_plane = |d_m: f64| -> bool {
            let zp = distance_m_to_extension_um(ctx.profile, ctx.aperture_f, d_m);
            (eff_z - zp).abs() < defocus * 0.50
        };
        if (ctx.scene.obstacles.fence && check_plane(ctx.scene.fence_distance_m))
            || (ctx.scene.obstacles.branches && check_plane(ctx.scene.branch_distance_m))
            || (ctx.scene.obstacles.glasses && check_plane(ctx.scene.glasses_distance_m))
            || (ctx.scene.obstacles.glare && check_plane(ctx.scene.glare_distance_m))
            || (ctx.scene.obstacles.pole && check_plane(ctx.scene.pole_distance_m))
            || check_plane(ctx.scene.bg_distance_m)
        {
            grabbed_other = true;
        }
        if grabbed_other {
            acc.wrong_subject += 1;
        }
    }
    if ctx.had_occlusion {
        acc.occ_trials += 1;
        if sys.occluded_pole_grab {
            acc.occ_snaps += 1;
        }
    }

    if let Some(id_ms) = sys.id_ms.filter(|v| v.is_finite() && *v > 0.0) {
        acc.ids_ms.push(id_ms.clamp(0.2, 2_500.0));
    }
    if let Some(settle_ms) = sys.settle_ms.filter(|v| v.is_finite() && *v > 0.0) {
        let clamped = settle_ms.clamp(0.5, 2_500.0);
        acc.settles_ms.push(clamped);
        acc.locks_ms.push(clamped);
    } else if !ctx.scene.unfocusable {
        acc.locks_ms.push(680.0);
    }

    if ctx.record_tracking {
        if let (Some(held), Some(tsharp)) = (sys.audit.held_pct(), sys.audit.sharp_pct()) {
            acc.held_pct_sum += held;
            acc.track_sharp_pct_sum += tsharp;
            acc.track_trials += 1;
        }
        acc.drops_sum = acc.drops_sum.saturating_add(sys.audit.drops);
        acc.swaps_sum = acc.swaps_sum.saturating_add(sys.audit.swaps);
        if let Some(rl) = sys
            .audit
            .mean_relock_ms()
            .filter(|v| v.is_finite() && *v >= 0.0)
        {
            acc.relocks_ms.push(rl.clamp(0.0, 10_000.0));
        }
        if let Some(err_cm) = sys.audit.rms_err_cm().filter(|v| v.is_finite()) {
            acc.rms_err_cm_sum += err_cm;
            acc.rms_err_trials += 1;
        }
    }

    let (total_mj, idle_mj, _) = sys.energy_and_battery(ctx.profile, ctx.battery_mode);
    acc.motor_mj_sum += sys.lens.motor_energy_mj;
    acc.cpu_mj_sum += sys.active_cpu_mj;
    acc.coil_mj_sum += sys.shift.coil_energy_mj;
    acc.idle_mj_sum += idle_mj;
    acc.total_mj_sum += total_mj;
    acc.peak_z_um = acc.peak_z_um.max(sys.shift.peak_abs_z_um);
    acc.coarse_handoffs = acc
        .coarse_handoffs
        .saturating_add(sys.shift.coarse_handoffs);
    acc.safety_v = acc.safety_v.saturating_add(sys.lens.safety_violations);
    acc.slew_v = acc
        .slew_v
        .saturating_add(sys.lens.slew_violations + sys.shift.slew_violations);
    acc.stroke_v = acc.stroke_v.saturating_add(sys.shift.stroke_violations);
    let extra_duty = u32::from(
        !matches!(sys.shift.active_mode, SensorShiftMode::Off)
            && sys.shift.duty_fraction() > MAX_COIL_DUTY_FRACTION + 1e-6,
    );
    acc.duty_v = acc
        .duty_v
        .saturating_add(sys.shift.duty_violations + extra_duty);
}

fn finalize_accum(mut acc: ArmAccum, n: u32, bat: &BatteryModel, oracle: bool) -> BatchArmSummary {
    let nf = f64::from(n.max(1));
    let per100 = |c: u32| 100.0 * f64::from(c) / nf;
    acc.ids_ms.sort_by(f64::total_cmp);
    acc.settles_ms.sort_by(f64::total_cmp);
    acc.relocks_ms.sort_by(f64::total_cmp);
    acc.locks_ms.sort_by(f64::total_cmp);
    let median_id_ms = (!acc.ids_ms.is_empty()).then(|| percentile(&acc.ids_ms, 0.50));
    let slow_p95_id_ms = (!acc.ids_ms.is_empty()).then(|| percentile(&acc.ids_ms, 0.95));
    let median_settle_ms = (!acc.settles_ms.is_empty()).then(|| percentile(&acc.settles_ms, 0.50));
    let slow_p95_settle_ms =
        (!acc.settles_ms.is_empty()).then(|| percentile(&acc.settles_ms, 0.95));
    let median_relock_ms = (!acc.relocks_ms.is_empty()).then(|| percentile(&acc.relocks_ms, 0.50));
    let median = median_settle_ms.unwrap_or_else(|| percentile(&acc.locks_ms, 0.50));
    let p95 = slow_p95_settle_ms.unwrap_or_else(|| percentile(&acc.locks_ms, 0.95));
    let mean_held_pct =
        (acc.track_trials > 0).then(|| acc.held_pct_sum / f64::from(acc.track_trials));
    let mean_tracking_sharp_pct =
        (acc.track_trials > 0).then(|| acc.track_sharp_pct_sum / f64::from(acc.track_trials));
    let mean_rms_err_cm =
        (acc.rms_err_trials > 0).then(|| acc.rms_err_cm_sum / f64::from(acc.rms_err_trials));
    let mean_total_mj = acc.total_mj_sum / nf;
    let est_shots = bat.estimate_shots_per_charge(mean_total_mj);
    let occ_rate = if acc.occ_trials > 0 {
        100.0 * f64::from(acc.occ_snaps) / f64::from(acc.occ_trials)
    } else {
        -1.0
    };
    let honest_rate = if acc.unfocusable_trials > 0 {
        100.0 * f64::from(acc.honest_fallback) / f64::from(acc.unfocusable_trials)
    } else {
        -1.0
    };
    let focusable = n.saturating_sub(acc.unfocusable_trials).max(1);
    BatchArmSummary {
        trials: n,
        sharp_per_100: (100.0 * f64::from(acc.sharp) / f64::from(focusable)).min(100.0),
        pin_sharp_per_100: (100.0 * f64::from(acc.pin_sharp) / f64::from(focusable)).min(100.0),
        median_id_ms,
        slow_p95_id_ms,
        median_settle_ms,
        slow_p95_settle_ms,
        median_lock_ms: median,
        slow_p95_lock_ms: p95,
        mean_held_pct,
        mean_tracking_sharp_pct,
        drops_per_100: per100(acc.drops_sum),
        swaps_per_100: per100(acc.swaps_sum),
        median_relock_ms,
        mean_rms_err_cm,
        false_green_per_100: per100(acc.false_green),
        visible_hunts_per_100: per100(acc.hunts),
        wrong_subject_per_100: per100(acc.wrong_subject),
        obstacle_snaps_per_100: occ_rate,
        wrong_first_step_per_100: per100(acc.wrong_first),
        honest_fallback_per_100: honest_rate,
        mean_sharpness_pct: (100.0 * acc.sharpness_sum / f64::from(focusable)).clamp(0.0, 100.0),
        lens_motor_mj: acc.motor_mj_sum / nf,
        compute_mj: acc.cpu_mj_sum / nf,
        sensor_shift_coil_mj: acc.coil_mj_sum / nf,
        standby_mj: acc.idle_mj_sum / nf,
        total_mj_per_photo: mean_total_mj,
        rated_shots_per_charge: bat.cipa_baseline_shots,
        est_shots_per_charge: est_shots,
        shots_lost_vs_rated: (bat.cipa_baseline_shots - est_shots).max(0.0),
        peak_axial_shift_um: acc.peak_z_um,
        coarse_lens_handoffs: acc.coarse_handoffs,
        safety_violations: acc.safety_v,
        slew_violations: acc.slew_v,
        stroke_violations: acc.stroke_v,
        duty_violations: acc.duty_v,
        is_diagnostic_ceiling: oracle,
    }
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

impl BatchReport {
    /// Serializes to compact UTF-8 JSON without pulling `serde_json` or `core::fmt::float` into WASM.
    pub fn to_json(&self) -> String {
        let mut jb = JsonBuf::with_capacity(2_048);
        jb.raw("{\"trials\":");
        jb.u64(u64::from(self.trials));
        jb.raw(",\"allScenes\":");
        jb.boolean(self.all_scenes);
        jb.raw(",\"trackingStress\":");
        jb.boolean(self.tracking_stress);
        jb.raw(",\"seed\":");
        jb.u64(self.seed);
        jb.raw(",\"a\":");
        write_arm_json(&mut jb, &self.system_a);
        jb.raw(",\"b\":");
        write_arm_json(&mut jb, &self.system_b);
        jb.raw("}");
        jb.finish()
    }
}

fn write_arm_json(jb: &mut JsonBuf, a: &BatchArmSummary) {
    jb.raw("{");
    jb.kv_u64("trials", u64::from(a.trials), true);
    for (k, v, dec) in [
        ("sharpPer100", a.sharp_per_100, 1u8),
        ("pinSharpPer100", a.pin_sharp_per_100, 1),
        ("medianLockMs", a.median_lock_ms, 1),
        ("slowLockMs", a.slow_p95_lock_ms, 1),
        ("falseGreenPer100", a.false_green_per_100, 1),
        ("huntsPer100", a.visible_hunts_per_100, 1),
        ("wrongSubjectPer100", a.wrong_subject_per_100, 1),
        ("wrongFirstStepPer100", a.wrong_first_step_per_100, 1),
        ("sharpnessPct", a.mean_sharpness_pct, 1),
        ("lensMotorMj", a.lens_motor_mj, 2),
        ("computeMj", a.compute_mj, 2),
        ("coilMj", a.sensor_shift_coil_mj, 2),
        ("standbyMj", a.standby_mj, 2),
        ("totalMj", a.total_mj_per_photo, 2),
        ("ratedShots", a.rated_shots_per_charge, 0),
        ("estShots", a.est_shots_per_charge, 1),
        ("shotsLost", a.shots_lost_vs_rated, 1),
        ("peakAxialUm", a.peak_axial_shift_um, 1),
        ("dropsPer100", a.drops_per_100, 1),
        ("swapsPer100", a.swaps_per_100, 1),
    ] {
        jb.kv_fixed(k, v, dec);
    }
    // Emit JSON `null` (never `-1.0` or fake `0 ms`) for split latency & tracking subsets when N/A.
    for (k, opt) in [
        ("medianIdMs", a.median_id_ms),
        ("slowIdMs", a.slow_p95_id_ms),
        ("medianSettleMs", a.median_settle_ms),
        ("slowSettleMs", a.slow_p95_settle_ms),
        ("heldPct", a.mean_held_pct),
        ("trackingSharpPct", a.mean_tracking_sharp_pct),
        ("medianRelockMs", a.median_relock_ms),
        ("rmsErrCm", a.mean_rms_err_cm),
    ] {
        if let Some(v) = opt.filter(|v| v.is_finite() && *v >= 0.0) {
            jb.kv_fixed(k, v, 1);
        } else {
            jb.raw(",\"");
            jb.raw(k);
            jb.raw("\":null");
        }
    }
    // Emit JSON `null` (never `-1.0` sentinel numbers) when an occlusion/unfocusable subset is N/A.
    for (k, v) in [
        ("obstacleSnapsPer100", a.obstacle_snaps_per_100),
        ("honestFallbackPer100", a.honest_fallback_per_100),
    ] {
        if v.is_finite() && v >= 0.0 {
            jb.kv_fixed(k, v, 1);
        } else {
            jb.raw(",\"");
            jb.raw(k);
            jb.raw("\":null");
        }
    }
    for (k, v) in [
        ("coarseHandoffs", a.coarse_lens_handoffs),
        ("safetyViolations", a.safety_violations),
        ("slewViolations", a.slew_violations),
        ("strokeViolations", a.stroke_violations),
        ("dutyViolations", a.duty_violations),
    ] {
        jb.kv_u64(k, u64::from(v), false);
    }
    jb.raw(",\"diagnosticCeiling\":");
    jb.boolean(a.is_diagnostic_ceiling);
    jb.raw("}");
}
