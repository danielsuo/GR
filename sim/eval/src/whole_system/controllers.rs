//! Pluggable [`WholeSystemController`] (strictly causal) and
//! [`OracleWholeSystemController`] (eval-only `is_oracle: true`) traits, plus
//! the built-in baseline and diagnostic-ceiling adapters:
//! - [`StockStyleAfController`] (`stock_style`, deployable baseline)
//! - [`UpgradedFocusLoopController`] (`upgraded_da1bbd41`, landed `da1bbd41`
//!   `BayesAfController` with loose rectangular box, no mask/ID tracker)
//! - [`OracleMaskUpperBoundController`] (`oracle_mask_{16x16,8x8,4x4}`,
//!   `is_oracle: true` diagnostic ceiling using real noisy masked optics)

use super::{
    ShootingMode, ARM_ORACLE_MASK_16X16, ARM_ORACLE_MASK_4X4, ARM_ORACLE_MASK_8X8, ARM_STOCK_STYLE,
    ARM_UPGRADED_DA1BBD41,
};
use gr_af_core::{
    plan_canonical_near_via, AfCommand, AfController, AfStatus, BaselineAfController,
    BayesAfConfig, BayesAfController, CameraProfile, ConjBracketMode, ConjScheduleConfig,
    ControllerContext, MotorDir, PdafZoneSample, PreS1ParkMode,
};
use gr_sim_camera::whole_system::{
    clamp_roi_xyxy, curve_to_pdaf_zone, default_inner_anchor_points, CausalFrameObs, EpisodePhase,
    IdleGateTick, MaskGranularity, OracleSideInfo, PhaseCorrCurve33, PowerMode, RoiMask,
    VideoSceneSpec,
};

/// Minimum quiet dwell after a close-up shot before `ZeroIdleReturnHome` parks once (`ms`).
const POST_MACRO_RETURN_DWELL_MS: f64 = 2_000.0;
/// Minimum steady settle after raising the camera before `RaiseToShoot` fires once (`ms`).
const RAISE_SETTLE_MS: f64 = 150.0;
/// Cadence of pan-gated `ContinuousTrack` preview updates (`~12 Hz`).
const CONTINUOUS_TRACK_PERIOD_MS: f64 = 83.3;
/// Maximum occlusion-coast duration before releasing a stale track (`ms`).
const MAX_OCCLUSION_COAST_MS: f64 = 550.0;
/// Minimum non-zero CPU compute floor billed on any non-`Sleep` action (`ms`).
pub const MIN_ACTIVE_CPU_MS: f64 = 0.05;

/// Public, zero-leakage per-episode context given to controllers on `reset`.
#[derive(Debug, Clone, Copy)]
pub struct WholeSystemContext {
    pub profile: CameraProfile,
    pub um_per_pulse: f64,
    pub aperture_f: f64,
    pub ambient_temp_c: f64,
    pub snap_distance_m: f64,
    pub shutter_lag_ms: f64,
    pub shooting_mode: ShootingMode,
    pub power_mode: PowerMode,
    pub granularity: MaskGranularity,
    pub initial_roi_xyxy_norm: [f64; 4],
}

impl WholeSystemContext {
    pub fn to_controller_context(&self) -> ControllerContext {
        let mut ctx = ControllerContext::new(&self.profile).with_aperture(self.aperture_f);
        ctx.um_per_pulse = self.um_per_pulse;
        ctx.snap_distance_m = self.snap_distance_m;
        ctx.shutter_lag_ms = self.shutter_lag_ms;
        ctx
    }

    #[inline]
    pub fn snap_pulse(&self) -> i32 {
        let z =
            VideoSceneSpec::dist_to_ext_um(&self.profile, self.aperture_f, self.snap_distance_m);
        ((z / self.um_per_pulse.max(0.05)).round() as i32)
            .clamp(0, self.profile.actuator().pos_max_steps)
    }

    #[inline]
    pub fn optics_home_pulse(&self) -> i32 {
        let stroke = self.profile.lens.normal_stroke_um().max(20.0);
        let z_home = PreS1ParkMode::ExpectedTravel
            .prior_for_lens(&self.profile.lens, self.aperture_f, stroke)
            .map_or_else(
                || VideoSceneSpec::dist_to_ext_um(&self.profile, self.aperture_f, 2.5),
                |p| p.z_park_um,
            );
        ((z_home / self.um_per_pulse.max(0.05)).round() as i32)
            .clamp(0, self.profile.actuator().pos_max_steps)
    }

    /// Scales a reference `800 MHz` Cortex-A7 compute cost to this camera's clock.
    #[inline]
    pub fn scaled_cpu_ms(&self, ref_ms_at_800mhz: f64) -> f64 {
        let mhz = f64::from(self.profile.compute().clock_mhz.max(100));
        (ref_ms_at_800mhz * (800.0 / mhz)).max(MIN_ACTIVE_CPU_MS)
    }

    /// Full-rate un-gated preview compute budget per frame for `NaiveAlwaysOnPreview`.
    #[inline]
    pub fn naive_preview_cpu_ms(&self, frame_dt_ms: f64) -> f64 {
        let budget_ms = f64::from(self.profile.compute().active_latency_budget_us) * 1e-3;
        budget_ms.clamp(MIN_ACTIVE_CPU_MS, frame_dt_ms.max(MIN_ACTIVE_CPU_MS))
    }
}

/// Motor/control directive returned by a whole-system controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionKind {
    /// Stage-1 sleep: `0.0 mW` CPU, `0.0 mW` motor, `0.0 mW` extra hold (preview only).
    Sleep,
    /// Hold lens stationary and capture/co-add `frames` (`1..=8`).
    Hold { coadd_frames: u8 },
    /// Single-leg lens move.
    MoveTo {
        target_pulse: i32,
        max_pps: u16,
        flyby: bool,
    },
    /// Two-leg lens move (e.g. canonical anti-backlash seating).
    MoveVia {
        via_pulse: i32,
        target_pulse: i32,
        max_pps: u16,
    },
    /// Terminate AF-S / Snap immediately (in AF-C, holds and reports `status`).
    Finish(AfStatus),
    /// Execute final 1- or 2-leg settled move and terminate (or report `status` in AF-C).
    MoveAndFinish {
        via_pulse: Option<i32>,
        target_pulse: i32,
        max_pps: u16,
        status: AfStatus,
    },
}

impl From<AfCommand> for ActionKind {
    fn from(cmd: AfCommand) -> Self {
        match cmd {
            AfCommand::MoveTo {
                target_pulse,
                max_pps,
                flyby,
            } => Self::MoveTo {
                target_pulse,
                max_pps,
                flyby,
            },
            AfCommand::MoveVia {
                via_pulse,
                target_pulse,
                max_pps,
            } => Self::MoveVia {
                via_pulse,
                target_pulse,
                max_pps,
            },
            AfCommand::Capture { frames } => Self::Hold {
                coadd_frames: frames.clamp(1, 8),
            },
            AfCommand::Finish(s) => Self::Finish(s),
            AfCommand::MoveAndFinish {
                via_pulse,
                target_pulse,
                max_pps,
                status,
            } => Self::MoveAndFinish {
                via_pulse,
                target_pulse,
                max_pps,
                status,
            },
        }
    }
}

/// Complete per-frame controller output (motor command + tracking ROI + mask + CPU cost).
#[derive(Debug, Clone)]
pub struct ControllerAction {
    pub kind: ActionKind,
    pub next_roi_xyxy_norm: [f64; 4],
    pub next_mask: Option<RoiMask>,
    pub next_anchor_points: Vec<[f64; 2]>,
    /// True when the controller reports an active green tracking lock (used in AF-C).
    pub tracking_locked: bool,
    /// True when the controller explicitly declares the tracked subject lost.
    pub track_lost: bool,
    /// Status indicator used when AF-C shutter fires.
    pub status_hint: AfStatus,
    /// CPU time spent on this tick (`ms`, billed at `profile.compute().active_power_mw`).
    pub cpu_time_ms: f64,
}

impl ControllerAction {
    pub fn sleep(roi: [f64; 4]) -> Self {
        Self {
            kind: ActionKind::Sleep,
            next_roi_xyxy_norm: roi,
            next_mask: None,
            next_anchor_points: Vec::new(),
            tracking_locked: false,
            track_lost: false,
            status_hint: AfStatus::Failed,
            cpu_time_ms: 0.0,
        }
    }

    pub fn simple(kind: ActionKind, roi: [f64; 4], cpu_time_ms: f64) -> Self {
        Self {
            kind,
            next_roi_xyxy_norm: roi,
            next_mask: None,
            next_anchor_points: Vec::new(),
            tracking_locked: false,
            track_lost: false,
            status_hint: AfStatus::Failed,
            cpu_time_ms,
        }
    }
}

/// Pluggable, strictly causal whole-system autofocus controller adapter.
///
/// Implementations receive ONLY [`IdleGateTick`], [`CausalFrameObs`], and
/// [`WholeSystemContext`] — never ground-truth depth, velocity, obstacle
/// labels, or per-unit tolerances.
pub trait WholeSystemController {
    fn id(&self) -> &str;
    fn display_name(&self) -> &str;
    fn reset(&mut self, ctx: &WholeSystemContext);

    /// Lightweight Stage-1 preview wake check (`0.0 mW` when returning `false`).
    fn wants_preview_frame(&mut self, _gate: &IdleGateTick) -> bool {
        true
    }

    /// Consumes one causal frame and returns the next action.
    fn step(&mut self, obs: &CausalFrameObs) -> ControllerAction;
}

/// Strictly separate eval-side trait for `is_oracle: true` diagnostic upper bounds.
pub trait OracleWholeSystemController {
    fn id(&self) -> &str;
    fn display_name(&self) -> &str;
    fn reset(&mut self, ctx: &WholeSystemContext);
    fn wants_preview_frame(&mut self, _gate: &IdleGateTick) -> bool {
        true
    }
    fn step_oracle(&mut self, obs: &CausalFrameObs, side: &OracleSideInfo) -> ControllerAction;
}

// =============================================================================
// Shared causal helpers (open-loop nominal backlash & preview wake gate)
// =============================================================================

#[inline]
pub(super) fn nominal_opt_pulse(profile: &CameraProfile, cmd_pulse: i32, dir: MotorDir) -> i32 {
    let lash = profile.actuator().nominal_backlash_steps_i32().max(0);
    match dir {
        MotorDir::Near => cmd_pulse,
        MotorDir::Far => cmd_pulse + lash,
    }
}

#[inline]
pub(super) fn one_leg_target(
    profile: &CameraProfile,
    cmd_pulse: i32,
    dir: MotorDir,
    desired_opt: i32,
) -> i32 {
    let act = profile.actuator();
    let lash = act.nominal_backlash_steps_i32().max(0);
    let cur_opt = nominal_opt_pulse(profile, cmd_pulse, dir);
    let raw = if desired_opt > cur_opt {
        desired_opt
    } else if desired_opt < cur_opt {
        desired_opt - lash
    } else {
        cmd_pulse
    };
    act.clamp_pos(raw)
}

pub(super) fn seated_move_kind(
    profile: &CameraProfile,
    cmd_pulse: i32,
    dir: MotorDir,
    desired_opt: i32,
    max_pps: u16,
    finish: Option<AfStatus>,
) -> ActionKind {
    let act = profile.actuator();
    let tgt = desired_opt.clamp(0, act.pos_max_steps);
    let margin = (act.nominal_backlash_steps_i32() / 4).clamp(1, 8);
    let via = plan_canonical_near_via(act, cmd_pulse, dir, tgt, margin);
    let pps = max_pps.clamp(1, act.max_velocity_sps);
    match finish {
        Some(status) => ActionKind::MoveAndFinish {
            via_pulse: via,
            target_pulse: tgt,
            max_pps: pps,
            status,
        },
        None => match via {
            Some(v) => ActionKind::MoveVia {
                via_pulse: v,
                target_pulse: tgt,
                max_pps: pps,
            },
            None => ActionKind::MoveTo {
                target_pulse: tgt,
                max_pps: pps,
                flyby: false,
            },
        },
    }
}

/// Causal Stage-1 preview gate shared by baseline/oracle adapters (mirrors the
/// 3 battery modes + naive always-on control strictly from IMU & shot timer).
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct PreviewGateState {
    returned_home: bool,
    return_cancelled: bool,
    saw_carried_down: bool,
    level_steady_ms: f64,
    pub(super) raise_fired: bool,
    last_cont_t_ms: f64,
    cont_initialized: bool,
    naive_tick: u32,
}

impl PreviewGateState {
    pub(super) fn wants_frame(
        &mut self,
        ctx: &WholeSystemContext,
        gate: &IdleGateTick,
        allow_return_home: bool,
    ) -> bool {
        let omega = gate.gyro_rad_s[0].hypot(gate.gyro_rad_s[1]);
        let pan_thr = ctx.profile.imu().pan_veto_rad_s.min(0.45);
        match ctx.power_mode {
            PowerMode::ZeroIdleReturnHome => {
                if !allow_return_home
                    || self.returned_home
                    || self.return_cancelled
                    || !gate.just_finished_closeup_shot
                {
                    return false;
                }
                if omega > pan_thr {
                    self.return_cancelled = true;
                    return false;
                }
                gate.ms_since_last_shot
                    .is_some_and(|ms| ms >= POST_MACRO_RETURN_DWELL_MS)
            }
            PowerMode::RaiseToShoot => {
                if self.raise_fired {
                    return false;
                }
                // Detect downward carry -> lifted level -> steady hold.
                if gate.body_pitch_rad < -0.25 {
                    self.saw_carried_down = true;
                    self.level_steady_ms = 0.0;
                    return false;
                }
                if self.saw_carried_down && gate.body_pitch_rad.abs() < 0.15 && omega < 0.18 {
                    self.level_steady_ms += gate.dt_ms;
                    if self.level_steady_ms >= RAISE_SETTLE_MS {
                        return true;
                    }
                } else {
                    self.level_steady_ms = 0.0;
                }
                false
            }
            PowerMode::ContinuousTrack => {
                // Instant sleep on pan/walk; tracks at ~12 Hz when steady (duty-capped <= 2.5%).
                if omega > pan_thr {
                    return false;
                }
                if !self.cont_initialized
                    || gate.t_ms - self.last_cont_t_ms >= CONTINUOUS_TRACK_PERIOD_MS
                {
                    self.cont_initialized = true;
                    self.last_cont_t_ms = gate.t_ms;
                    true
                } else {
                    false
                }
            }
            PowerMode::NaiveAlwaysOnPreview => true,
        }
    }

    /// Un-gated naive always-on preview step: burns full-rate `active_latency_budget_us`
    /// CPU every live-view frame and chases focus without pan veto or deadband.
    pub(super) fn naive_preview_action(
        &mut self,
        ctx: &WholeSystemContext,
        obs: &CausalFrameObs,
        roi: [f64; 4],
    ) -> ControllerAction {
        self.naive_tick = self.naive_tick.saturating_add(1);
        let cpu_ms = ctx.naive_preview_cpu_ms(obs.frame_dt_ms);
        let act = ctx.profile.actuator();
        let cur_opt = nominal_opt_pulse(&ctx.profile, obs.commanded_pulse, obs.motor_dir);
        let max_pps = act.max_velocity_sps;
        // Every ~12 frames (~5 Hz at 60 Hz), blindly chase the current phase peak or
        // wobble-probe the lens even while walking/panning (~10% un-gated motor duty).
        let stride = if obs.frame_rate_hz >= 100.0 { 24 } else { 12 };
        let kind = if self.naive_tick.is_multiple_of(stride) {
            let desired = if let Some(pk) = obs.unmasked_phase.primary_peak() {
                let dp = (pk.defocus_um / ctx.um_per_pulse.max(0.05)).round() as i32;
                let step = dp.clamp(-24, 24);
                if step.abs() >= 2 {
                    cur_opt + step
                } else {
                    cur_opt
                }
            } else {
                // Blind small preview hunt probe when phase is missing/smeared during walk.
                let dir = if (self.naive_tick / stride).is_multiple_of(2) {
                    1
                } else {
                    -1
                };
                cur_opt + dir * 10
            }
            .clamp(0, act.pos_max_steps);
            if desired != cur_opt {
                ActionKind::MoveTo {
                    target_pulse: one_leg_target(
                        &ctx.profile,
                        obs.commanded_pulse,
                        obs.motor_dir,
                        desired,
                    ),
                    max_pps,
                    flyby: false,
                }
            } else {
                ActionKind::Hold { coadd_frames: 1 }
            }
        } else {
            ActionKind::Hold { coadd_frames: 1 }
        };
        ControllerAction::simple(kind, roi, cpu_ms)
    }
}

/// Simple stock-style greedy RGB mean-color patch tracker over the causal
/// `32×24` thumbnail. Small local search window + aggressive template drift
/// causes it to slide onto a passing occluder and drop on fast gyro reframes.
#[derive(Debug, Clone, Copy, Default)]
struct NaiveColorTracker {
    template: Option<[f64; 3]>,
    roi: [f64; 4],
    lost: bool,
}

impl NaiveColorTracker {
    fn reset(&mut self, roi: [f64; 4]) {
        self.template = None;
        self.roi = roi;
        self.lost = false;
    }

    fn mean_rgb(obs: &CausalFrameObs, roi: [f64; 4]) -> [f64; 3] {
        let w = usize::from(obs.thumb_w).max(1);
        let h = usize::from(obs.thumb_h).max(1);
        let x0 = ((roi[0] * w as f64).floor() as usize).min(w - 1);
        let y0 = ((roi[1] * h as f64).floor() as usize).min(h - 1);
        let x1 = ((roi[2] * w as f64).ceil() as usize).clamp(x0 + 1, w);
        let y1 = ((roi[3] * h as f64).ceil() as usize).clamp(y0 + 1, h);
        let mut acc = [0.0_f64; 3];
        let mut n = 0u32;
        for y in y0..y1 {
            for x in x0..x1 {
                let i = (y * w + x) * 3;
                acc[0] += f64::from(obs.thumb_rgb8[i]);
                acc[1] += f64::from(obs.thumb_rgb8[i + 1]);
                acc[2] += f64::from(obs.thumb_rgb8[i + 2]);
                n += 1;
            }
        }
        let inv = 1.0 / f64::from(n.max(1));
        [acc[0] * inv, acc[1] * inv, acc[2] * inv]
    }

    fn update(&mut self, obs: &CausalFrameObs) -> [f64; 4] {
        let Some(tpl) = self.template else {
            self.template = Some(Self::mean_rgb(obs, self.roi));
            return self.roi;
        };
        let rw = self.roi[2] - self.roi[0];
        let rh = self.roi[3] - self.roi[1];
        let step_x = 1.0 / f64::from(obs.thumb_w.max(1));
        let step_y = 1.0 / f64::from(obs.thumb_h.max(1));
        let mut best_roi = self.roi;
        let mut best_rgb = Self::mean_rgb(obs, self.roi);
        let mut best_cost = rgb_l1(best_rgb, tpl);

        // Narrow ±2-cell local search (no gyro compensation, no sticky re-ID).
        for dy in -2..=2i32 {
            for dx in -2..=2i32 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let cand = clamp_roi_xyxy(
                    [
                        self.roi[0] + f64::from(dx) * step_x,
                        self.roi[1] + f64::from(dy) * step_y,
                        self.roi[0] + f64::from(dx) * step_x + rw,
                        self.roi[1] + f64::from(dy) * step_y + rh,
                    ],
                    0.02,
                );
                let c_rgb = Self::mean_rgb(obs, cand);
                let dist_pen = 3.0 * f64::from(dx.abs() + dy.abs());
                let cost = rgb_l1(c_rgb, tpl) + dist_pen;
                if cost + 4.0 < best_cost {
                    best_cost = cost;
                    best_roi = cand;
                    best_rgb = c_rgb;
                }
            }
        }
        // Greedy EMA template update (drifts onto occluder/background when blocked).
        let alpha = 0.25;
        self.template = Some([
            tpl[0] * (1.0 - alpha) + best_rgb[0] * alpha,
            tpl[1] * (1.0 - alpha) + best_rgb[1] * alpha,
            tpl[2] * (1.0 - alpha) + best_rgb[2] * alpha,
        ]);
        self.roi = best_roi;
        self.lost = best_cost > 120.0;
        self.roi
    }
}

#[inline]
fn rgb_l1(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()
}

// =============================================================================
// (a) Stock-Style AF baseline (`is_oracle: false`)
// =============================================================================

/// Faithful stock-style AF baseline:
/// - Loose rectangular ROI (no pixel/tile mask).
/// - `BaselineAfController` (hard contrast/confidence cliff -> full-range sweep,
///   raw contrast-argmax zone selection, mandatory fine-confirm wobble).
/// - Greedy RGB color/patch tracker (drifts on occlusion & fast reframe).
/// - Pulsing, un-led AF-C (no shutter-lag velocity lead, no occlusion coasting).
/// - Stranded post-macro position in `ZeroIdleReturnHome`.
/// - Fixed-distance Full-Press Snap.
#[derive(Debug, Clone)]
pub struct StockStyleAfController {
    ctx: WholeSystemContext,
    inner: BaselineAfController,
    gate: PreviewGateState,
    tracker: NaiveColorTracker,
    afc_acquired: bool,
    afc_status: AfStatus,
    afc_tick: u32,
    afc_wobble_dir: i32,
}

impl Default for StockStyleAfController {
    fn default() -> Self {
        let profile = gr_af_core::profiles::RICOH_GR4;
        Self {
            ctx: WholeSystemContext {
                profile,
                um_per_pulse: profile.nominal_um_per_step(),
                aperture_f: profile.lens.min_f_number,
                ambient_temp_c: 22.0,
                snap_distance_m: profile.body.default_snap_distance_m(),
                shutter_lag_ms: profile.body.shutter_lag_ms(),
                shooting_mode: ShootingMode::AfSingle,
                power_mode: PowerMode::ZeroIdleReturnHome,
                granularity: MaskGranularity::Fine16x16,
                initial_roi_xyxy_norm: [0.42, 0.42, 0.58, 0.58],
            },
            inner: BaselineAfController::new(),
            gate: PreviewGateState::default(),
            tracker: NaiveColorTracker::default(),
            afc_acquired: false,
            afc_status: AfStatus::Failed,
            afc_tick: 0,
            afc_wobble_dir: 1,
        }
    }
}

impl StockStyleAfController {
    pub fn new() -> Self {
        Self::default()
    }

    fn step_preview(&mut self, obs: &CausalFrameObs) -> ControllerAction {
        let roi = self.tracker.roi;
        match self.ctx.power_mode {
            // Stock stays stranded post-macro (0 mW idle, no return-to-home).
            PowerMode::ZeroIdleReturnHome => ControllerAction::sleep(roi),
            PowerMode::RaiseToShoot => {
                self.gate.raise_fired = true;
                self.stock_preview_nudge(obs, roi)
            }
            PowerMode::ContinuousTrack => {
                let next_roi = self.tracker.update(obs);
                self.stock_preview_nudge(obs, next_roi)
            }
            PowerMode::NaiveAlwaysOnPreview => self.gate.naive_preview_action(&self.ctx, obs, roi),
        }
    }

    fn stock_preview_nudge(&self, obs: &CausalFrameObs, roi: [f64; 4]) -> ControllerAction {
        let cpu_ms = self.ctx.scaled_cpu_ms(0.6);
        let act = *self.ctx.profile.actuator();
        let cur_opt = nominal_opt_pulse(&self.ctx.profile, obs.commanded_pulse, obs.motor_dir);
        if let Some(pk) = obs.unmasked_phase.primary_peak() {
            if obs.unmasked_phase.confidence >= 0.45 && pk.sigma_um <= 32.0 {
                let dp = (pk.defocus_um / self.ctx.um_per_pulse.max(0.05)).round() as i32;
                if dp.abs() >= 3 {
                    let tgt = (cur_opt + dp).clamp(0, act.pos_max_steps);
                    return ControllerAction::simple(
                        ActionKind::MoveTo {
                            target_pulse: one_leg_target(
                                &self.ctx.profile,
                                obs.commanded_pulse,
                                obs.motor_dir,
                                tgt,
                            ),
                            max_pps: act.max_velocity_sps,
                            flyby: false,
                        },
                        roi,
                        cpu_ms,
                    );
                }
            }
        }
        ControllerAction::simple(ActionKind::Hold { coadd_frames: 1 }, roi, cpu_ms)
    }
}

impl WholeSystemController for StockStyleAfController {
    fn id(&self) -> &str {
        ARM_STOCK_STYLE
    }

    fn display_name(&self) -> &str {
        "Stock-style AF"
    }

    fn reset(&mut self, ctx: &WholeSystemContext) {
        self.ctx = *ctx;
        self.inner = BaselineAfController::new();
        self.inner.reset(&ctx.to_controller_context());
        self.gate = PreviewGateState::default();
        self.tracker.reset(ctx.initial_roi_xyxy_norm);
        self.afc_acquired = false;
        self.afc_status = AfStatus::Failed;
        self.afc_tick = 0;
        self.afc_wobble_dir = 1;
    }

    fn wants_preview_frame(&mut self, gate: &IdleGateTick) -> bool {
        // `allow_return_home = false`: stock leaves lens stranded after macro shots.
        self.gate.wants_frame(&self.ctx, gate, false)
    }

    fn step(&mut self, obs: &CausalFrameObs) -> ControllerAction {
        if obs.phase.is_preview() {
            return self.step_preview(obs);
        }
        let cpu_ms = self.ctx.scaled_cpu_ms(0.45);
        let act = *self.ctx.profile.actuator();

        if self.ctx.shooting_mode == ShootingMode::FullPressSnap
            || obs.phase == EpisodePhase::SnapTrigger
        {
            let tgt = self.ctx.snap_pulse();
            let cmd = one_leg_target(&self.ctx.profile, obs.commanded_pulse, obs.motor_dir, tgt);
            let mut a = ControllerAction::simple(
                ActionKind::MoveAndFinish {
                    via_pulse: None,
                    target_pulse: cmd,
                    max_pps: act.max_velocity_sps,
                    status: AfStatus::SnapFallback,
                },
                self.tracker.roi,
                cpu_ms,
            );
            a.status_hint = AfStatus::SnapFallback;
            return a;
        }

        let next_roi = if self.ctx.shooting_mode == ShootingMode::AfContinuous {
            self.tracker.update(obs)
        } else {
            self.tracker.roi
        };
        let af_obs = obs.to_af_observation(None);

        if self.ctx.shooting_mode == ShootingMode::AfSingle {
            let cmd = self.inner.step(&af_obs);
            let mut a = ControllerAction::simple(ActionKind::from(cmd), next_roi, cpu_ms);
            a.track_lost = self.tracker.lost;
            return a;
        }

        // AF-C: initial acquisition via `BaselineAfController`, then pulsing un-led tracking.
        if !self.afc_acquired {
            let cmd = self.inner.step(&af_obs);
            let mut a = ControllerAction::simple(ActionKind::from(cmd), next_roi, cpu_ms);
            match cmd {
                AfCommand::Finish(s) | AfCommand::MoveAndFinish { status: s, .. } => {
                    self.afc_acquired = true;
                    self.afc_status = s;
                    a.tracking_locked = s == AfStatus::Locked;
                    a.status_hint = s;
                }
                _ => {}
            }
            a.track_lost = self.tracker.lost;
            return a;
        }

        self.afc_tick = self.afc_tick.saturating_add(1);
        let cur_opt = nominal_opt_pulse(&self.ctx.profile, obs.commanded_pulse, obs.motor_dir);
        let wobble = i32::from(act.wobble_steps.max(2)).clamp(2, 4);
        let kind = if let Some(pk) = obs.unmasked_phase.primary_peak() {
            let dp = (pk.defocus_um / self.ctx.um_per_pulse.max(0.05)).round() as i32;
            // Un-led, no occlusion coast, tiny 1-step deadband + periodic contrast pulse!
            if obs.unmasked_phase.confidence >= 0.40 && dp.abs() >= 1 {
                let tgt = (cur_opt + dp).clamp(0, act.pos_max_steps);
                ActionKind::MoveTo {
                    target_pulse: one_leg_target(
                        &self.ctx.profile,
                        obs.commanded_pulse,
                        obs.motor_dir,
                        tgt,
                    ),
                    max_pps: act.max_velocity_sps,
                    flyby: false,
                }
            } else if self.afc_tick.is_multiple_of(8) {
                self.afc_wobble_dir = -self.afc_wobble_dir;
                let tgt = (cur_opt + self.afc_wobble_dir * wobble).clamp(0, act.pos_max_steps);
                ActionKind::MoveTo {
                    target_pulse: one_leg_target(
                        &self.ctx.profile,
                        obs.commanded_pulse,
                        obs.motor_dir,
                        tgt,
                    ),
                    max_pps: act.scan_velocity_sps,
                    flyby: false,
                }
            } else {
                ActionKind::Hold { coadd_frames: 1 }
            }
        } else if self.afc_tick.is_multiple_of(6) {
            self.afc_wobble_dir = -self.afc_wobble_dir;
            let tgt = (cur_opt + self.afc_wobble_dir * wobble).clamp(0, act.pos_max_steps);
            ActionKind::MoveTo {
                target_pulse: one_leg_target(
                    &self.ctx.profile,
                    obs.commanded_pulse,
                    obs.motor_dir,
                    tgt,
                ),
                max_pps: act.scan_velocity_sps,
                flyby: false,
            }
        } else {
            ActionKind::Hold { coadd_frames: 1 }
        };

        let mut a = ControllerAction::simple(kind, next_roi, cpu_ms);
        a.tracking_locked = self.afc_status == AfStatus::Locked;
        a.status_hint = self.afc_status;
        a.track_lost = self.tracker.lost;
        a
    }
}

// =============================================================================
// (b) Landed `da1bbd41` Upgraded Focus Loop (loose box, no mask/ID tracker)
// =============================================================================

pub(super) fn make_da1bbd41_bayes(ctx: &WholeSystemContext) -> BayesAfController {
    let cfg = BayesAfConfig::s1_only(0.55);
    let mut ctrl =
        BayesAfController::new(&ctx.profile, cfg).with_ambient_temp_c(ctx.ambient_temp_c);
    ctrl.set_online_dr_cal(true);
    ctrl.set_pre_s1_park(PreS1ParkMode::ExpectedTravel);
    ctrl.set_conj_bracket_with_schedule(
        ConjBracketMode::Endgame,
        ConjScheduleConfig {
            no_pdaf_guard: true,
            sp_1step_guard: true,
            ..ConjScheduleConfig::default()
        },
    );
    AfController::reset(&mut ctrl, &ctx.to_controller_context());
    ctrl
}

/// Landed `da1bbd41` upgraded focus loop (`BayesAfController` + `OnlineDrCal` +
/// zero-ML `ConjBracketMode::Endgame` with `no_pdaf_guard` & `sp_1step_guard` +
/// `PreS1ParkMode::ExpectedTravel`), operating on a **loose rectangular box**
/// with **no** Stage-2 subject/obstacle mask and **no** sticky ID tracker.
pub struct UpgradedFocusLoopController {
    ctx: WholeSystemContext,
    inner: BayesAfController,
    gate: PreviewGateState,
    roi: [f64; 4],
    afc_acquired: bool,
    afc_status: AfStatus,
    afc_z_est_um: Option<f64>,
    afc_vz_um_s: f64,
    afc_last_t_ms: f64,
}

impl Default for UpgradedFocusLoopController {
    fn default() -> Self {
        let profile = gr_af_core::profiles::RICOH_GR4;
        let ctx = WholeSystemContext {
            profile,
            um_per_pulse: profile.nominal_um_per_step(),
            aperture_f: profile.lens.min_f_number,
            ambient_temp_c: 22.0,
            snap_distance_m: profile.body.default_snap_distance_m(),
            shutter_lag_ms: profile.body.shutter_lag_ms(),
            shooting_mode: ShootingMode::AfSingle,
            power_mode: PowerMode::ZeroIdleReturnHome,
            granularity: MaskGranularity::Fine16x16,
            initial_roi_xyxy_norm: [0.42, 0.42, 0.58, 0.58],
        };
        let inner = make_da1bbd41_bayes(&ctx);
        Self {
            ctx,
            inner,
            gate: PreviewGateState::default(),
            roi: ctx.initial_roi_xyxy_norm,
            afc_acquired: false,
            afc_status: AfStatus::Failed,
            afc_z_est_um: None,
            afc_vz_um_s: 0.0,
            afc_last_t_ms: 0.0,
        }
    }
}

impl UpgradedFocusLoopController {
    pub fn new() -> Self {
        Self::default()
    }

    fn step_preview(&mut self, obs: &CausalFrameObs) -> ControllerAction {
        let act = *self.ctx.profile.actuator();
        let cur_opt = nominal_opt_pulse(&self.ctx.profile, obs.commanded_pulse, obs.motor_dir);
        let cpu_ms = self.ctx.scaled_cpu_ms(0.5);
        match self.ctx.power_mode {
            PowerMode::ZeroIdleReturnHome => {
                self.gate.returned_home = true;
                let home = self.ctx.optics_home_pulse();
                if (home - cur_opt).abs() >= 12 {
                    ControllerAction::simple(
                        ActionKind::MoveTo {
                            target_pulse: one_leg_target(
                                &self.ctx.profile,
                                obs.commanded_pulse,
                                obs.motor_dir,
                                home,
                            ),
                            max_pps: act.max_velocity_sps,
                            flyby: false,
                        },
                        self.roi,
                        cpu_ms,
                    )
                } else {
                    ControllerAction::sleep(self.roi)
                }
            }
            PowerMode::RaiseToShoot => {
                self.gate.raise_fired = true;
                self.preview_park_or_phase(obs, cpu_ms)
            }
            PowerMode::ContinuousTrack => self.preview_park_or_phase(obs, cpu_ms),
            PowerMode::NaiveAlwaysOnPreview => {
                self.gate.naive_preview_action(&self.ctx, obs, self.roi)
            }
        }
    }

    fn preview_park_or_phase(&self, obs: &CausalFrameObs, cpu_ms: f64) -> ControllerAction {
        let act = *self.ctx.profile.actuator();
        let cur_opt = nominal_opt_pulse(&self.ctx.profile, obs.commanded_pulse, obs.motor_dir);
        let desired = if let Some(pk) = obs.unmasked_phase.primary_peak() {
            if obs.unmasked_phase.confidence >= 0.30 && obs.unmasked_phase.pkr >= 1.25 {
                let damp = if pk.saturated { 0.85 } else { 0.95 };
                let dp = (damp * pk.defocus_um / self.ctx.um_per_pulse.max(0.05)).round() as i32;
                (cur_opt + dp).clamp(0, act.pos_max_steps)
            } else {
                self.ctx.optics_home_pulse()
            }
        } else {
            self.ctx.optics_home_pulse()
        };
        if (desired - cur_opt).abs() >= 6 {
            ControllerAction::simple(
                ActionKind::MoveTo {
                    target_pulse: one_leg_target(
                        &self.ctx.profile,
                        obs.commanded_pulse,
                        obs.motor_dir,
                        desired,
                    ),
                    max_pps: act.max_velocity_sps,
                    flyby: false,
                },
                self.roi,
                cpu_ms,
            )
        } else {
            ControllerAction::simple(ActionKind::Hold { coadd_frames: 1 }, self.roi, cpu_ms)
        }
    }
}

impl WholeSystemController for UpgradedFocusLoopController {
    fn id(&self) -> &str {
        ARM_UPGRADED_DA1BBD41
    }

    fn display_name(&self) -> &str {
        "Upgraded focus loop (da1bbd41, loose box)"
    }

    fn reset(&mut self, ctx: &WholeSystemContext) {
        self.ctx = *ctx;
        self.inner = make_da1bbd41_bayes(ctx);
        self.gate = PreviewGateState::default();
        self.roi = ctx.initial_roi_xyxy_norm;
        self.afc_acquired = false;
        self.afc_status = AfStatus::Failed;
        self.afc_z_est_um = None;
        self.afc_vz_um_s = 0.0;
        self.afc_last_t_ms = 0.0;
    }

    fn wants_preview_frame(&mut self, gate: &IdleGateTick) -> bool {
        self.gate.wants_frame(&self.ctx, gate, true)
    }

    fn step(&mut self, obs: &CausalFrameObs) -> ControllerAction {
        if obs.phase.is_preview() {
            return self.step_preview(obs);
        }
        let cpu_ms = self.ctx.scaled_cpu_ms(0.55);
        let act = *self.ctx.profile.actuator();

        // `da1bbd41` has no tracked-distance Full-Press Snap resolver yet -> preset snap
        // with canonical backlash seating.
        if self.ctx.shooting_mode == ShootingMode::FullPressSnap
            || obs.phase == EpisodePhase::SnapTrigger
        {
            let tgt = self.ctx.snap_pulse();
            let kind = seated_move_kind(
                &self.ctx.profile,
                obs.commanded_pulse,
                obs.motor_dir,
                tgt,
                act.max_velocity_sps,
                Some(AfStatus::SnapFallback),
            );
            let mut a = ControllerAction::simple(kind, self.roi, cpu_ms);
            a.status_hint = AfStatus::SnapFallback;
            return a;
        }

        let af_obs = obs.to_af_observation(None);
        if self.ctx.shooting_mode == ShootingMode::AfSingle {
            let cmd = self.inner.step(&af_obs);
            return ControllerAction::simple(ActionKind::from(cmd), self.roi, cpu_ms);
        }

        // AF-C: acquire with `BayesAfController`, then follow unmasked phase with a modest
        // DoF deadband (no mask, no sticky ID tracker, no occlusion coasting).
        if !self.afc_acquired {
            let cmd = self.inner.step(&af_obs);
            let mut a = ControllerAction::simple(ActionKind::from(cmd), self.roi, cpu_ms);
            if let AfCommand::Finish(s) | AfCommand::MoveAndFinish { status: s, .. } = cmd {
                self.afc_acquired = true;
                self.afc_status = s;
                a.tracking_locked = s == AfStatus::Locked;
                a.status_hint = s;
                self.afc_last_t_ms = obs.exposure_mid_ms;
            }
            return a;
        }

        let cur_opt = nominal_opt_pulse(&self.ctx.profile, obs.commanded_pulse, obs.motor_dir);
        let cur_z = f64::from(cur_opt) * self.ctx.um_per_pulse;
        let hdof_std = self
            .ctx
            .profile
            .lens
            .half_dof_um(self.ctx.aperture_f, self.ctx.profile.lens.coc_standard_um);
        let mut kind = ActionKind::Hold { coadd_frames: 1 };
        if let Some(pk) = obs.unmasked_phase.primary_peak() {
            if obs.unmasked_phase.confidence >= 0.30 && !pk.saturated {
                let z_meas = cur_z + pk.defocus_um;
                let dt_s = ((obs.exposure_mid_ms - self.afc_last_t_ms) * 1e-3).clamp(0.004, 0.25);
                let z_new = match self.afc_z_est_um {
                    Some(zp) => {
                        let pred = zp + self.afc_vz_um_s * dt_s;
                        let r = z_meas - pred;
                        let zn = pred + 0.45 * r;
                        self.afc_vz_um_s =
                            (self.afc_vz_um_s + 0.12 * r / dt_s).clamp(-2_500.0, 2_500.0);
                        zn
                    }
                    None => z_meas,
                };
                self.afc_z_est_um = Some(z_new);
                self.afc_last_t_ms = obs.exposure_mid_ms;
                // Modest deadband (no shutter-lag lead yet in pre-AF-SERVO-1 loop).
                let deadband = (0.45 * hdof_std).max(1.5 * self.ctx.um_per_pulse);
                if (z_new - cur_z).abs() > deadband {
                    let tgt = ((z_new / self.ctx.um_per_pulse.max(0.05)).round() as i32)
                        .clamp(0, act.pos_max_steps);
                    kind = ActionKind::MoveTo {
                        target_pulse: one_leg_target(
                            &self.ctx.profile,
                            obs.commanded_pulse,
                            obs.motor_dir,
                            tgt,
                        ),
                        max_pps: act.max_velocity_sps,
                        flyby: false,
                    };
                }
            }
        }
        let mut a = ControllerAction::simple(kind, self.roi, cpu_ms);
        a.tracking_locked = self.afc_status == AfStatus::Locked;
        a.status_hint = self.afc_status;
        a
    }
}

// =============================================================================
// (c) Oracle Subject-Mask Upper Bound (`is_oracle: true`, eval-only ceiling)
// =============================================================================

/// Eval-only diagnostic ceiling quantifying the headroom from ideal Stage-2
/// subject/obstacle masking, sticky ID tracking, occlusion flagging, same-object
/// cross-zone inner-phase borrowing, reframe cosine carry, coarse size prior,
/// and velocity-led wobble-free AF-C — still driving strictly on **real noisy
/// masked optical observations** (never exact `z_subj`, `vz_subj`, or DR `tol`).
pub struct OracleMaskUpperBoundController {
    granularity: MaskGranularity,
    ctx: WholeSystemContext,
    inner: BayesAfController,
    gate: PreviewGateState,
    roi: [f64; 4],
    last_cos_ratio: f64,
    used_size_jump: bool,
    // 1D alpha-beta filter in optical extension `µm` for AF-C & smart Snap.
    z_est_um: Option<f64>,
    vz_um_s: f64,
    z_sigma_um: f64,
    last_obs_t_ms: f64,
    /// Signed count of consecutive same-direction innovations exceeding the motion gate.
    motion_streak: i32,
    /// Consecutive quiet/small-velocity frames used to exit moving mode cleanly.
    quiet_frames: u32,
    in_motion: bool,
    dark_stacks_used: u8,
    coast_ms: f64,
    afc_acquired: bool,
    afc_status: AfStatus,
    // Simple 2-peak stripe contrast disambiguation state.
    stripe_probe: Option<StripeProbe>,
    tracker_tick: u32,
}

#[derive(Debug, Clone, Copy)]
struct StripeProbe {
    cand_a_opt: i32,
    cand_b_opt: i32,
    fv_a: Option<f64>,
    stage: u8,
}

impl OracleMaskUpperBoundController {
    pub fn new(granularity: MaskGranularity) -> Self {
        let profile = gr_af_core::profiles::RICOH_GR4;
        let ctx = WholeSystemContext {
            profile,
            um_per_pulse: profile.nominal_um_per_step(),
            aperture_f: profile.lens.min_f_number,
            ambient_temp_c: 22.0,
            snap_distance_m: profile.body.default_snap_distance_m(),
            shutter_lag_ms: profile.body.shutter_lag_ms(),
            shooting_mode: ShootingMode::AfSingle,
            power_mode: PowerMode::ZeroIdleReturnHome,
            granularity,
            initial_roi_xyxy_norm: [0.42, 0.42, 0.58, 0.58],
        };
        let inner = make_da1bbd41_bayes(&ctx);
        Self {
            granularity,
            ctx,
            inner,
            gate: PreviewGateState::default(),
            roi: ctx.initial_roi_xyxy_norm,
            last_cos_ratio: 1.0,
            used_size_jump: false,
            z_est_um: None,
            vz_um_s: 0.0,
            z_sigma_um: 1_000.0,
            last_obs_t_ms: 0.0,
            motion_streak: 0,
            quiet_frames: 0,
            in_motion: false,
            dark_stacks_used: 0,
            coast_ms: 0.0,
            afc_acquired: false,
            afc_status: AfStatus::Failed,
            stripe_probe: None,
            tracker_tick: 0,
        }
    }

    fn apply_reframe_cosine(&mut self, cos_ratio: f64) {
        if (cos_ratio - self.last_cos_ratio).abs() > 1e-4 && self.last_cos_ratio > 0.2 {
            if let Some(z) = self.z_est_um {
                // `d_new = d_old * (cos_new / cos_old)` -> `z_new ≈ z_old * (cos_old / cos_new)`.
                let f_m = self.ctx.profile.lens.focal_length_mm * 1e-3;
                let z_m = (z * 1e-6).max(1e-6);
                let d_old = f_m + (f_m * f_m) / z_m;
                let d_new = d_old * (cos_ratio / self.last_cos_ratio);
                self.z_est_um = Some(VideoSceneSpec::dist_to_ext_um(
                    &self.ctx.profile,
                    self.ctx.aperture_f,
                    d_new,
                ));
            }
        }
        self.last_cos_ratio = cos_ratio.max(0.2);
    }

    fn best_phase_curve<'a>(
        masked: &'a PhaseCorrCurve33,
        obs: &'a CausalFrameObs,
        side: &OracleSideInfo,
    ) -> Option<&'a PhaseCorrCurve33> {
        if masked.in_pdaf_fraction > 0.05 && masked.primary_peak().is_some() {
            return Some(masked);
        }
        // Borrow ONLY from inner-zone anchors confirmed on the same subject/surface.
        obs.cross_zone_anchors
            .iter()
            .enumerate()
            .filter(|(i, a)| {
                side.same_object_anchor_mask
                    .get(*i)
                    .copied()
                    .unwrap_or(false)
                    && a.in_pdaf
                    && a.phase.primary_peak().is_some()
            })
            .max_by(|(_, a), (_, b)| a.phase.confidence.total_cmp(&b.phase.confidence))
            .map(|(_, a)| &a.phase)
    }

    fn update_filter(&mut self, z_meas: f64, sigma_um: f64, t_ms: f64, hdof_std: f64) {
        let stroke = self.ctx.profile.lens.normal_stroke_um().max(20.0);
        match self.z_est_um {
            None => {
                self.z_est_um = Some(z_meas.clamp(0.0, stroke));
                self.vz_um_s = 0.0;
                self.z_sigma_um = sigma_um;
                self.last_obs_t_ms = t_ms;
                self.motion_streak = 0;
                self.quiet_frames = 0;
                self.in_motion = false;
            }
            Some(zp) => {
                let dt_s = ((t_ms - self.last_obs_t_ms) * 1e-3).clamp(0.004, 0.5);
                let pred = if self.in_motion {
                    zp + self.vz_um_s * dt_s
                } else {
                    zp
                };
                let r = z_meas - pred;
                // Require 3 consecutive same-sign innovations above the noise gate before
                // unlocking velocity tracking, so a single shot-noise or backlash spike can
                // never latch into oscillatory wobble on a stationary subject.
                let step_gate = (1.6 * sigma_um).max(0.18 * hdof_std);
                if !self.in_motion && self.afc_acquired {
                    if r > step_gate {
                        self.motion_streak = if self.motion_streak > 0 {
                            self.motion_streak + 1
                        } else {
                            1
                        };
                    } else if r < -step_gate {
                        self.motion_streak = if self.motion_streak < 0 {
                            self.motion_streak - 1
                        } else {
                            -1
                        };
                    } else {
                        self.motion_streak = 0;
                    }
                    if self.motion_streak.abs() >= 3 {
                        self.in_motion = true;
                        self.quiet_frames = 0;
                        // Seed velocity gently from the accumulated residual over ~3 frames.
                        self.vz_um_s = (r / (3.0 * dt_s).max(0.04)).clamp(-3_500.0, 3_500.0);
                    }
                }
                let (zn, vn) = if self.in_motion {
                    let alpha = 0.42;
                    let beta = 0.09;
                    let zn = (pred + alpha * r).clamp(0.0, stroke);
                    let vn = (self.vz_um_s + beta * r / dt_s).clamp(-4_000.0, 4_000.0);
                    // Exit moving mode if velocity drops small or opposes consecutive residuals.
                    if (vn.abs() < 30.0 && r.abs() <= step_gate)
                        || (vn * r < 0.0 && r.abs() > step_gate)
                    {
                        self.quiet_frames += 1;
                    } else {
                        self.quiet_frames = 0;
                    }
                    if self.quiet_frames >= 4 {
                        self.in_motion = false;
                        self.motion_streak = 0;
                        self.quiet_frames = 0;
                        (zn, 0.0)
                    } else {
                        (zn, vn)
                    }
                } else {
                    // Before acquisition completes, snap position faster to settle DR offset
                    // without exciting velocity; once acquired, heavily damp stationary noise.
                    let alpha = if self.afc_acquired { 0.14 } else { 0.55 };
                    ((zp + alpha * r).clamp(0.0, stroke), 0.0)
                };
                self.z_est_um = Some(zn);
                self.vz_um_s = vn;
                self.z_sigma_um = (0.7 * self.z_sigma_um + 0.3 * sigma_um).min(sigma_um.max(4.0));
                self.last_obs_t_ms = t_ms;
            }
        }
    }

    fn size_prior_pulse(&self, side: &OracleSideInfo) -> Option<i32> {
        let (d_est, _) = side.coarse_size_prior_m?;
        let z = VideoSceneSpec::dist_to_ext_um(&self.ctx.profile, self.ctx.aperture_f, d_est);
        Some(
            ((z / self.ctx.um_per_pulse.max(0.05)).round() as i32)
                .clamp(0, self.ctx.profile.actuator().pos_max_steps),
        )
    }

    fn step_cpu_ms(&self, run_tracker: bool) -> f64 {
        // Matches measured ~1.15 ms Cortex-A7 Stage-2 tracker @ 12 Hz + ~0.25 ms servo.
        let base = if run_tracker { 1.40 } else { 0.25 };
        self.ctx.scaled_cpu_ms(base)
    }

    fn step_preview(&mut self, obs: &CausalFrameObs, side: &OracleSideInfo) -> ControllerAction {
        let next_roi = side.subject_roi_xyxy_norm;
        self.roi = next_roi;
        self.apply_reframe_cosine(side.reframe_cosine_ratio);
        let proj_mask = side
            .subject_mask
            .conservative_tile_projection(obs.granularity);
        let act = *self.ctx.profile.actuator();
        let cur_opt = nominal_opt_pulse(&self.ctx.profile, obs.commanded_pulse, obs.motor_dir);
        let cur_z = f64::from(cur_opt) * self.ctx.um_per_pulse;
        let hdof_std = self
            .ctx
            .profile
            .lens
            .half_dof_um(self.ctx.aperture_f, self.ctx.profile.lens.coc_standard_um);

        match self.ctx.power_mode {
            PowerMode::ZeroIdleReturnHome => {
                self.gate.returned_home = true;
                let home = self.ctx.optics_home_pulse();
                if (home - cur_opt).abs() >= 12 {
                    ControllerAction::simple(
                        ActionKind::MoveTo {
                            target_pulse: one_leg_target(
                                &self.ctx.profile,
                                obs.commanded_pulse,
                                obs.motor_dir,
                                home,
                            ),
                            max_pps: act.max_velocity_sps,
                            flyby: false,
                        },
                        next_roi,
                        self.ctx.scaled_cpu_ms(0.25),
                    )
                } else {
                    ControllerAction::sleep(next_roi)
                }
            }
            PowerMode::RaiseToShoot | PowerMode::ContinuousTrack => {
                if self.ctx.power_mode == PowerMode::RaiseToShoot {
                    self.gate.raise_fired = true;
                }
                let cpu_ms = self.step_cpu_ms(true);
                let reduced = obs.reduce_with_mask(&proj_mask);
                let desired = if !side.is_occluded {
                    if let Some(curve) = Self::best_phase_curve(&reduced.phase, obs, side) {
                        if let Some(pk) = curve.primary_peak() {
                            if !pk.saturated && curve.pkr >= 1.25 {
                                self.update_filter(
                                    cur_z + pk.defocus_um,
                                    pk.sigma_um,
                                    obs.exposure_mid_ms,
                                    hdof_std,
                                );
                            }
                            let damp = if pk.saturated { 0.88 } else { 0.96 };
                            let dp = (damp * pk.defocus_um / self.ctx.um_per_pulse.max(0.05))
                                .round() as i32;
                            (cur_opt + dp).clamp(0, act.pos_max_steps)
                        } else {
                            self.size_prior_pulse(side)
                                .unwrap_or_else(|| self.ctx.optics_home_pulse())
                        }
                    } else {
                        self.size_prior_pulse(side)
                            .unwrap_or_else(|| self.ctx.optics_home_pulse())
                    }
                } else {
                    cur_opt
                };
                let kind = if (desired - cur_opt).abs() >= 4 {
                    ActionKind::MoveTo {
                        target_pulse: one_leg_target(
                            &self.ctx.profile,
                            obs.commanded_pulse,
                            obs.motor_dir,
                            desired,
                        ),
                        max_pps: act.max_velocity_sps,
                        flyby: false,
                    }
                } else {
                    ActionKind::Hold { coadd_frames: 1 }
                };
                let mut a = ControllerAction::simple(kind, next_roi, cpu_ms);
                a.next_mask = Some(proj_mask);
                a.next_anchor_points = default_inner_anchor_points(&self.ctx.profile, next_roi);
                a
            }
            PowerMode::NaiveAlwaysOnPreview => {
                self.gate.naive_preview_action(&self.ctx, obs, next_roi)
            }
        }
    }
}

impl OracleWholeSystemController for OracleMaskUpperBoundController {
    fn id(&self) -> &str {
        match self.granularity {
            MaskGranularity::Fine16x16 => ARM_ORACLE_MASK_16X16,
            MaskGranularity::Tile8x8 => ARM_ORACLE_MASK_8X8,
            MaskGranularity::Tile4x4 => ARM_ORACLE_MASK_4X4,
        }
    }

    fn display_name(&self) -> &str {
        match self.granularity {
            MaskGranularity::Fine16x16 => "Oracle mask + tracking (16×16) [ceiling]",
            MaskGranularity::Tile8x8 => "Oracle mask + tracking (8×8 tiles) [ceiling]",
            MaskGranularity::Tile4x4 => "Oracle mask + tracking (4×4 tiles) [ceiling]",
        }
    }

    fn reset(&mut self, ctx: &WholeSystemContext) {
        self.ctx = *ctx;
        self.granularity = ctx.granularity;
        self.inner = make_da1bbd41_bayes(ctx);
        self.gate = PreviewGateState::default();
        self.roi = ctx.initial_roi_xyxy_norm;
        self.last_cos_ratio = 1.0;
        self.used_size_jump = false;
        self.z_est_um = None;
        self.vz_um_s = 0.0;
        self.z_sigma_um = 1_000.0;
        self.last_obs_t_ms = 0.0;
        self.motion_streak = 0;
        self.quiet_frames = 0;
        self.in_motion = false;
        self.dark_stacks_used = 0;
        self.coast_ms = 0.0;
        self.afc_acquired = false;
        self.afc_status = AfStatus::Failed;
        self.stripe_probe = None;
        self.tracker_tick = 0;
    }

    fn wants_preview_frame(&mut self, gate: &IdleGateTick) -> bool {
        self.gate.wants_frame(&self.ctx, gate, true)
    }

    fn step_oracle(&mut self, obs: &CausalFrameObs, side: &OracleSideInfo) -> ControllerAction {
        if obs.phase.is_preview() {
            return self.step_preview(obs, side);
        }

        self.tracker_tick = self.tracker_tick.saturating_add(1);
        let run_tracker = self.tracker_tick == 1 || self.tracker_tick.is_multiple_of(5);
        let cpu_ms = self.step_cpu_ms(run_tracker);
        let next_roi = side.subject_roi_xyxy_norm;
        self.roi = next_roi;
        self.apply_reframe_cosine(side.reframe_cosine_ratio);

        let proj_mask = side
            .subject_mask
            .conservative_tile_projection(obs.granularity);
        let reduced = obs.reduce_with_mask(&proj_mask);
        let act = *self.ctx.profile.actuator();
        let u_p = self.ctx.um_per_pulse.max(0.05);
        let cur_opt = nominal_opt_pulse(&self.ctx.profile, obs.commanded_pulse, obs.motor_dir);
        let cur_z = f64::from(cur_opt) * u_p;
        let hdof_std = self
            .ctx
            .profile
            .lens
            .half_dof_um(self.ctx.aperture_f, self.ctx.profile.lens.coc_standard_um);
        let anchors = default_inner_anchor_points(&self.ctx.profile, next_roi);

        let finish_action =
            |kind: ActionKind, locked: bool, status: AfStatus| -> ControllerAction {
                ControllerAction {
                    kind,
                    next_roi_xyxy_norm: next_roi,
                    next_mask: Some(proj_mask),
                    next_anchor_points: anchors.clone(),
                    tracking_locked: locked,
                    track_lost: false,
                    status_hint: status,
                    cpu_time_ms: cpu_ms,
                }
            };

        // Smart Full-Press Snap: use live confident masked phase or fresh tracked+led estimate,
        // else fall back to coarse size prior / preset snap distance (honest `SnapFallback`!).
        if self.ctx.shooting_mode == ShootingMode::FullPressSnap
            || obs.phase == EpisodePhase::SnapTrigger
        {
            if !side.is_occluded {
                if let Some(curve) = Self::best_phase_curve(&reduced.phase, obs, side) {
                    if let Some(pk) = curve.primary_peak() {
                        if !pk.saturated && curve.pkr >= 1.25 && pk.sigma_um <= 1.2 * hdof_std {
                            self.update_filter(
                                cur_z + pk.defocus_um,
                                pk.sigma_um,
                                obs.exposure_mid_ms,
                                hdof_std,
                            );
                        }
                    }
                }
            }
            let (tgt, status) = if let Some(z) = self.z_est_um {
                let age_ms = (obs.delivery_ms - self.last_obs_t_ms).max(0.0);
                if age_ms <= 600.0 && self.z_sigma_um <= 0.85 * hdof_std {
                    let lead_s = (age_ms + self.ctx.shutter_lag_ms) * 1e-3;
                    let z_pred = z + self.vz_um_s * lead_s;
                    let p = ((z_pred / u_p).round() as i32).clamp(0, act.pos_max_steps);
                    // Account for nominal uncalibrated phase-slope/offset uncertainty before
                    // emitting a green lock beep on a single-frame instant snap.
                    let slope_unc = 0.05 * (z_pred - cur_z).abs();
                    let total_unc = self.z_sigma_um.hypot(slope_unc).hypot(0.5 * u_p);
                    let st = if total_unc <= 0.45 * hdof_std {
                        AfStatus::Locked
                    } else {
                        AfStatus::SnapFallback
                    };
                    (p, st)
                } else {
                    (self.ctx.snap_pulse(), AfStatus::SnapFallback)
                }
            } else {
                (self.ctx.snap_pulse(), AfStatus::SnapFallback)
            };
            let kind = seated_move_kind(
                &self.ctx.profile,
                obs.commanded_pulse,
                obs.motor_dir,
                tgt,
                act.max_velocity_sps,
                Some(status),
            );
            return finish_action(kind, status == AfStatus::Locked, status);
        }

        // Honest abstain on truly pitch-black / unfocusable frames (no phase, zero contrast SNR).
        let net_hi = reduced.cdaf.fv_hi - reduced.cdaf.noise_floor_est;
        let net_lo = reduced.cdaf.fv_lo - reduced.cdaf.noise_floor_est;
        if obs.ev <= -5.5
            && (reduced.phase.primary_peak().is_none() || reduced.phase.confidence < 0.60)
            && net_hi < 1.2
            && net_lo < 1.2
        {
            self.afc_acquired = true;
            self.afc_status = AfStatus::SnapFallback;
            return finish_action(
                ActionKind::Finish(AfStatus::SnapFallback),
                false,
                AfStatus::SnapFallback,
            );
        }

        // If the initial ROI missed the subject (e.g. reframed during preview), recenter once!
        if !side.is_occluded && reduced.effective_area_frac < 0.02 {
            return finish_action(
                ActionKind::Hold { coadd_frames: 1 },
                self.afc_status == AfStatus::Locked,
                self.afc_status,
            );
        }

        // Explicit occlusion coasting: reject intruding foreground pole/passerby!
        if side.is_occluded {
            self.coast_ms += obs.frame_dt_ms;
            if self.coast_ms <= MAX_OCCLUSION_COAST_MS {
                if let Some(z) = self.z_est_um {
                    let lead_s = ((obs.delivery_ms - self.last_obs_t_ms).max(0.0)
                        + self.ctx.shutter_lag_ms)
                        * 1e-3;
                    let z_coast = z + self.vz_um_s * lead_s;
                    if self.ctx.shooting_mode == ShootingMode::AfContinuous
                        && (z_coast - cur_z).abs() > 0.65 * hdof_std
                        && self.vz_um_s.abs() > 40.0
                    {
                        let tgt = ((z_coast / u_p).round() as i32).clamp(0, act.pos_max_steps);
                        return finish_action(
                            ActionKind::MoveTo {
                                target_pulse: one_leg_target(
                                    &self.ctx.profile,
                                    obs.commanded_pulse,
                                    obs.motor_dir,
                                    tgt,
                                ),
                                max_pps: act.max_velocity_sps,
                                flyby: false,
                            },
                            self.afc_status == AfStatus::Locked,
                            self.afc_status,
                        );
                    }
                }
                return finish_action(
                    ActionKind::Hold { coadd_frames: 1 },
                    self.afc_status == AfStatus::Locked,
                    self.afc_status,
                );
            }
        } else {
            self.coast_ms = 0.0;
        }

        // Active 2-peak stripe contrast disambiguation (never blindly average two peaks!).
        if let Some(mut sp) = self.stripe_probe {
            if sp.stage == 1 {
                sp.fv_a = Some(reduced.cdaf.fv_hi);
                sp.stage = 2;
                self.stripe_probe = Some(sp);
                let kind = seated_move_kind(
                    &self.ctx.profile,
                    obs.commanded_pulse,
                    obs.motor_dir,
                    sp.cand_b_opt,
                    act.max_velocity_sps,
                    None,
                );
                return finish_action(kind, false, AfStatus::Failed);
            } else {
                let fv_a = sp.fv_a.unwrap_or(0.0);
                let fv_b = reduced.cdaf.fv_hi;
                let best = if fv_a >= fv_b {
                    sp.cand_a_opt
                } else {
                    sp.cand_b_opt
                };
                self.stripe_probe = None;
                self.z_est_um = Some(f64::from(best) * u_p);
                self.vz_um_s = 0.0;
                self.z_sigma_um = 0.4 * hdof_std;
                self.last_obs_t_ms = obs.exposure_mid_ms;
                self.afc_acquired = true;
                self.afc_status = AfStatus::Locked;
                let kind = seated_move_kind(
                    &self.ctx.profile,
                    obs.commanded_pulse,
                    obs.motor_dir,
                    best,
                    act.max_velocity_sps,
                    Some(AfStatus::Locked),
                );
                return finish_action(kind, true, AfStatus::Locked);
            }
        }

        let best_curve = Self::best_phase_curve(&reduced.phase, obs, side);

        // Trigger 2-peak contrast probe when two nearly equal, well-separated peaks appear.
        if !self.afc_acquired {
            if let Some(curve) = best_curve {
                if let (Some(p0), Some(p1)) = (curve.peaks[0], curve.peaks[1]) {
                    if !p0.saturated
                        && !p1.saturated
                        && curve.pkr <= 1.25
                        && (p0.defocus_um - p1.defocus_um).abs() > 1.5 * hdof_std
                    {
                        let ca = (cur_opt + (p0.defocus_um / u_p).round() as i32)
                            .clamp(0, act.pos_max_steps);
                        let cb = (cur_opt + (p1.defocus_um / u_p).round() as i32)
                            .clamp(0, act.pos_max_steps);
                        if (ca - cb).abs() >= 3 {
                            self.stripe_probe = Some(StripeProbe {
                                cand_a_opt: ca,
                                cand_b_opt: cb,
                                fv_a: None,
                                stage: 1,
                            });
                            let kind = seated_move_kind(
                                &self.ctx.profile,
                                obs.commanded_pulse,
                                obs.motor_dir,
                                ca,
                                act.max_velocity_sps,
                                None,
                            );
                            return finish_action(kind, false, AfStatus::Failed);
                        }
                    }
                }
            }
        }

        // One-time damped first jump to coarse size prior when phase is completely
        // vanished/saturated (e.g. cold macro-to-street 12 cm -> 3 m) or phase-blind outer zone!
        if !self.used_size_jump && !self.afc_acquired {
            let need_jump = match best_curve.and_then(PhaseCorrCurve33::primary_peak) {
                None => net_lo < 4.0,
                Some(pk) => pk.saturated,
            };
            if need_jump {
                if let Some(p_hint) = self.size_prior_pulse(side) {
                    self.used_size_jump = true;
                    let delta = p_hint - cur_opt;
                    if delta.abs() >= 10 {
                        let damped = (cur_opt + (0.88 * f64::from(delta)).round() as i32)
                            .clamp(0, act.pos_max_steps);
                        return finish_action(
                            ActionKind::MoveTo {
                                target_pulse: one_leg_target(
                                    &self.ctx.profile,
                                    obs.commanded_pulse,
                                    obs.motor_dir,
                                    damped,
                                ),
                                max_pps: act.max_velocity_sps,
                                flyby: false,
                            },
                            false,
                            AfStatus::Failed,
                        );
                    }
                }
            }
        }

        // In dim light (`EV -0.5..-5.5`) with a steady camera, stack 4 dark frames once when
        // single-frame masked phase is buried in photon shot noise before sweeping blindly.
        if !self.afc_acquired
            && self.dark_stacks_used < 2
            && obs.ev <= -0.5
            && obs.ev > -5.5
            && obs.coadded_frames < 4
            && best_curve.is_none()
            && obs.gyro_rad_s[0].hypot(obs.gyro_rad_s[1]) < 0.15
            && (reduced.phase.in_pdaf_fraction > 0.1 || net_lo < 2.5)
        {
            self.dark_stacks_used += 1;
            return finish_action(
                ActionKind::Hold { coadd_frames: 4 },
                false,
                AfStatus::Failed,
            );
        }

        // Build masked `AfObservation`, injecting same-object borrowed inner phase if outer ROI.
        let mut af_obs = obs.to_af_observation(Some(&proj_mask));
        if af_obs.pdaf_zones.is_empty() {
            if let Some(curve) = best_curve {
                if let Some(mut z) = curve_to_pdaf_zone(0, curve, 0.9) {
                    // Slight uncertainty inflation for borrowed torso/surface offset.
                    z.sigma_um = (z.sigma_um * 1.15 + 4.0).min(950.0);
                    af_obs.pdaf_zones.push(PdafZoneSample { ..z });
                }
            }
        }

        if let Some(curve) = best_curve {
            if let Some(pk) = curve.primary_peak() {
                if !pk.saturated && curve.pkr >= 1.25 && curve.confidence >= 0.25 {
                    self.update_filter(
                        cur_z + pk.defocus_um,
                        pk.sigma_um,
                        obs.exposure_mid_ms,
                        hdof_std,
                    );
                }
            }
        }

        // AF-S (or initial AF-C acquisition): delegate to `BayesAfController` on masked reads.
        if self.ctx.shooting_mode == ShootingMode::AfSingle || !self.afc_acquired {
            let cmd = self.inner.step(&af_obs);
            let mut locked = false;
            let mut status = AfStatus::Failed;
            if let AfCommand::Finish(s) | AfCommand::MoveAndFinish { status: s, .. } = cmd {
                status = s;
                locked = s == AfStatus::Locked;
                if self.ctx.shooting_mode == ShootingMode::AfContinuous {
                    self.afc_acquired = true;
                    self.afc_status = s;
                    if self.z_est_um.is_none() && locked {
                        let p = match cmd {
                            AfCommand::MoveAndFinish { target_pulse, .. } => target_pulse,
                            _ => cur_opt,
                        };
                        self.z_est_um = Some(f64::from(p) * u_p);
                        self.last_obs_t_ms = obs.exposure_mid_ms;
                    }
                }
            }
            return finish_action(ActionKind::from(cmd), locked, status);
        }

        // Wobble-free, velocity-led AF-C tracking with shutter-lag prediction!
        let mut kind = ActionKind::Hold { coadd_frames: 1 };
        if let Some(z) = self.z_est_um {
            let age_ms = (obs.delivery_ms - self.last_obs_t_ms).clamp(0.0, 250.0);
            let is_moving = self.in_motion && self.vz_um_s.abs() > 30.0;
            let lead_s = if is_moving {
                (age_ms + self.ctx.shutter_lag_ms + obs.frame_dt_ms * 0.5) * 1e-3
            } else {
                0.0
            };
            let z_target =
                (z + self.vz_um_s * lead_s).clamp(0.0, self.ctx.profile.lens.normal_stroke_um());
            // Wide hysteresis deadband when stationary (0 wobble under noise!),
            // tight tracking deadband when actively walking/approaching.
            let deadband = if is_moving {
                (0.25 * hdof_std).max(u_p)
            } else {
                (0.60 * hdof_std).max(2.0 * u_p)
            };
            if (z_target - cur_z).abs() > deadband {
                let tgt = ((z_target / u_p).round() as i32).clamp(0, act.pos_max_steps);
                kind = ActionKind::MoveTo {
                    target_pulse: one_leg_target(
                        &self.ctx.profile,
                        obs.commanded_pulse,
                        obs.motor_dir,
                        tgt,
                    ),
                    max_pps: act.max_velocity_sps,
                    flyby: false,
                };
            }
        }
        finish_action(kind, self.afc_status == AfStatus::Locked, self.afc_status)
    }
}
