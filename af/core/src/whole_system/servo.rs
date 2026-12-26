//! Stage 4 — Camera-agnostic `#![no_std]` zero-heap wobble-free Continuous AF
//! ([`ContinuousAfServo`]) and zero-search-lag [`FullPressSnapResolver`], sharing the exact same
//! [`KpActuatorPose`] travel-bound, cold-derated slew, one-way backlash, and SI-mJ actuation
//! primitives as [`crate::BayesAfController`].

#![forbid(unsafe_code)]

use crate::bayes::{gauss_central_prob, student_t4_central_prob, KpActuatorPose, PreS1ParkMode};
use crate::math::exp_f64;
#[cfg(not(feature = "std"))]
use crate::math::FloatExt;
use crate::profile::{CameraProfile, LensSpec};
use crate::types::{AfCommand, AfStatus, FocusLimiter, MotorDir};
use serde::{Deserialize, Serialize};

use super::fusion::CooperativeFusionOutput;
use super::{
    clamp_ordered, safe_critical_half_dof_um, safe_extension_um, safe_f_number,
    safe_macro_stroke_um, safe_normal_stroke_um, safe_standard_half_dof_um, TrackStatus,
};

/// Configuration for Stage-4 wobble-free [`ContinuousAfServo`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ContinuousAfConfig {
    /// Maximum occlusion coast duration before expiring into stationary hold (`ms`, default `500`).
    pub max_coast_ms: f64,
    /// Exponential velocity decay time constant during occlusion coasting (`ms`).
    pub coast_vel_tau_ms: f64,
    /// Maximum position uncertainty cap during occlusion coasting (multiples of `r_std_um`).
    pub coast_max_sigma_std_dof: f64,
    /// Minimum absolute position uncertainty cap during occlusion coasting (`µm`).
    pub coast_max_sigma_floor_um: f64,
    /// Stationary hysteresis deadband in multiples of standard half-DoF `r_std_um`.
    pub stationary_deadband_std_dof: f64,
    /// Stationary hysteresis deadband in multiples of critical half-DoF `r_crit_um`.
    pub stationary_deadband_crit_dof: f64,
    /// Stationary hysteresis deadband in multiples of smoothed measurement 1-sigma.
    pub stationary_deadband_sigma: f64,
    /// Consecutive unidirectional out-of-deadband frames required to break stationary hold.
    pub stationary_break_frames: u8,
    /// Active motion-tracking deadband in multiples of critical half-DoF `r_crit_um`.
    pub tracking_deadband_crit_dof: f64,
    /// Velocity z-score `|vz| / σ_vz` required to enter `TrackingMotion` from `StationaryHold`.
    pub motion_enter_z: f64,
    /// Velocity z-score `|vz| / σ_vz` below which `TrackingMotion` settles back to `StationaryHold`.
    pub motion_exit_z: f64,
    /// Maximum physical radial subject speed modeled camera-agnostically (`m/s`, covers `0.5–2.0+`).
    pub max_radial_speed_m_s: f64,
    /// Maximum adaptive acceleration process-noise boost factor for brisk/accelerating walkers.
    pub max_accel_boost: f64,
    /// Normalized innovation-squared EMA threshold activating adaptive acceleration boost.
    pub accel_boost_nis: f64,
    /// Maximum secondary-peak mass accepted into the AF-C filter (blocks periodic-stripe jumps).
    pub max_secondary_peak_mass: f64,
    /// Gyro whip-pan rate (`rad/s`) freezing motor & flushing stale velocity.
    pub whip_pan_rad_s: f64,
    /// Default shutter release lag (`ms`) when per-frame override is absent (falls back to profile).
    pub default_shutter_lag_ms: Option<f64>,
    /// Active software focus-range limiter (overridden when `macro_mode == true`).
    pub focus_limiter: FocusLimiter,
    /// Optional ambient temperature (`°C`) for cold-temperature velocity derating.
    pub ambient_temp_c: Option<f64>,
}

impl Default for ContinuousAfConfig {
    fn default() -> Self {
        Self::balanced()
    }
}

impl ContinuousAfConfig {
    pub const fn balanced() -> Self {
        Self {
            max_coast_ms: 500.0,
            coast_vel_tau_ms: 2_400.0,
            coast_max_sigma_std_dof: 3.2,
            coast_max_sigma_floor_um: 95.0,
            stationary_deadband_std_dof: 0.72,
            stationary_deadband_crit_dof: 1.45,
            stationary_deadband_sigma: 2.60,
            stationary_break_frames: 3,
            tracking_deadband_crit_dof: 0.32,
            motion_enter_z: 2.75,
            motion_exit_z: 1.20,
            max_radial_speed_m_s: 3.2,
            max_accel_boost: 18.0,
            accel_boost_nis: 2.2,
            max_secondary_peak_mass: 0.12,
            whip_pan_rad_s: 1.35,
            default_shutter_lag_ms: None,
            focus_limiter: FocusLimiter::Full,
            ambient_temp_c: None,
        }
    }

    pub fn sanitized(mut self) -> Self {
        let fin = |v: f64, d: f64, lo: f64, hi: f64| -> f64 {
            if v.is_finite() {
                clamp_ordered(v, lo, hi)
            } else {
                clamp_ordered(d, lo, hi)
            }
        };
        self.max_coast_ms = fin(self.max_coast_ms, 500.0, 50.0, 5_000.0);
        self.coast_vel_tau_ms = fin(self.coast_vel_tau_ms, 2_400.0, 150.0, 30_000.0);
        self.coast_max_sigma_std_dof = fin(self.coast_max_sigma_std_dof, 3.2, 1.0, 20.0);
        self.coast_max_sigma_floor_um = fin(self.coast_max_sigma_floor_um, 95.0, 15.0, 5_000.0);
        self.stationary_deadband_std_dof = fin(self.stationary_deadband_std_dof, 0.72, 0.25, 5.0);
        self.stationary_deadband_crit_dof =
            fin(self.stationary_deadband_crit_dof, 1.45, 0.50, 10.0);
        self.stationary_deadband_sigma = fin(self.stationary_deadband_sigma, 2.60, 1.0, 8.0);
        self.stationary_break_frames = self.stationary_break_frames.clamp(1, 16);
        self.tracking_deadband_crit_dof = fin(self.tracking_deadband_crit_dof, 0.32, 0.10, 3.0);
        self.motion_enter_z = fin(self.motion_enter_z, 2.75, 1.5, 8.0);
        self.motion_exit_z = fin(self.motion_exit_z, 1.20, 0.3, self.motion_enter_z - 0.2);
        self.max_radial_speed_m_s = fin(self.max_radial_speed_m_s, 3.2, 0.3, 25.0);
        self.max_accel_boost = fin(self.max_accel_boost, 18.0, 1.0, 100.0);
        self.accel_boost_nis = fin(self.accel_boost_nis, 2.2, 1.0, 15.0);
        self.max_secondary_peak_mass = fin(self.max_secondary_peak_mass, 0.12, 0.02, 0.40);
        self.whip_pan_rad_s = fin(self.whip_pan_rad_s, 1.35, 0.25, 20.0);
        if self
            .default_shutter_lag_ms
            .is_some_and(|v| !v.is_finite() || v < 0.0)
        {
            self.default_shutter_lag_ms = None;
        }
        if let FocusLimiter::CustomNearM(m) = self.focus_limiter {
            if !m.is_finite() || m <= 0.0 {
                self.focus_limiter = FocusLimiter::Full;
            }
        }
        if self.ambient_temp_c.is_some_and(|t| !t.is_finite()) {
            self.ambient_temp_c = None;
        }
        self
    }
}

/// Explicit lifecycle state of [`ContinuousAfServo`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AfcState {
    /// Waiting for first valid optical target observation.
    Uninitialized,
    /// Slewing toward initial target focus before entering stationary hold or velocity tracking.
    Acquiring,
    /// Locked on a stationary subject inside the DoF-scaled hysteresis deadband (`0` wobble moves).
    StationaryHold,
    /// Actively leading a moving subject to `t + shutter_release_lag_ms`.
    TrackingMotion,
    /// Coasting smoothly on pre-occlusion `(z_um, vz_um_s)` during `TrackStatus::CoastingOccluded`
    /// (`<= max_coast_ms`), rejecting intruding foreground optical jumps.
    CoastingOccluded,
    /// Occlusion exceeded `max_coast_ms`: motor held steady without false snap, awaiting target
    /// re-appearance or new confirmed lock.
    OcclusionExpired,
    /// Camera whip-pan detected: stale velocity flushed and motor held stationary.
    PanHold,
}

/// Optical focus measurement fed into [`ContinuousAfServo::step`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AfcOpticalObs {
    /// Measured target focus extension from infinity (`µm`; e.g. `cur_z_um + phase_defocus_um` or
    /// `CooperativeFusionOutput::target_z_um`).
    pub z_meas_um: f64,
    /// Calibrated 1-sigma uncertainty (`µm`, strictly positive).
    pub sigma_um: f64,
    /// Secondary phase-peak posterior mass (`[0.0, 1.0]`; `0.0` for unambiguous reads).
    pub secondary_peak_mass: f64,
    /// `true` when backed by real optical evidence (`false` for coarse size-only prior).
    pub has_optical_support: bool,
    /// `true` when observation came from a wide-bump extreme-defocus read requiring damped first step.
    pub wide_bump: bool,
}

impl AfcOpticalObs {
    /// Clean unambiguous optical focus measurement `(z_meas_um, sigma_um)`.
    pub const fn sharp(z_meas_um: f64, sigma_um: f64) -> Self {
        Self {
            z_meas_um,
            sigma_um,
            secondary_peak_mass: 0.0,
            has_optical_support: true,
            wide_bump: false,
        }
    }

    /// Builds an AF-C optical observation directly from a Stage-3 [`CooperativeFusionOutput`].
    pub fn from_fusion(out: &CooperativeFusionOutput) -> Option<Self> {
        if !out.has_estimate
            || !out.target_z_um.is_finite()
            || !out.sigma_um.is_finite()
            || out.sigma_um <= 0.0
        {
            return None;
        }
        Some(Self {
            z_meas_um: out.target_z_um,
            sigma_um: out.sigma_um,
            secondary_peak_mass: out.secondary_peak_mass,
            has_optical_support: out.has_optical_support,
            wide_bump: out.damped_huge_defocus,
        })
    }
}

/// Per-frame causal input to [`ContinuousAfServo::step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AfcFrameInput {
    /// Monotonic frame timestamp (`ms`).
    pub timestamp_ms: f64,
    /// Open-loop commanded motor pulse.
    pub commanded_pulse: i32,
    /// Most recent motor direction.
    pub motor_dir: MotorDir,
    /// Active shooting aperture f-number.
    pub aperture_f: f64,
    /// Shutter release lag to predict ahead for exposure opening (`ms`, e.g. `45–65 ms`).
    pub shutter_release_lag_ms: f64,
    /// Macro mode flag (unlocks full macro extension stroke).
    pub macro_mode: bool,
    /// Stage-2 tracker status (`CoastingOccluded` activates occluder-rejecting coast).
    pub track_status: TrackStatus,
    /// Persistent Stage-2 track ID (`0` when untracked).
    pub track_id: u32,
    /// Gyro angular rates `[yaw, pitch]` (`rad/s`).
    pub gyro_rad_s: [f64; 2],
    /// Explicit Stage-2 whip-pan reset flag.
    pub whip_pan: bool,
    /// Optional mask-filtered optical measurement for this frame (rejected automatically while
    /// `track_status == TrackStatus::CoastingOccluded`).
    pub optical: Option<AfcOpticalObs>,
}

/// Per-frame output of [`ContinuousAfServo::step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AfcStepOutput {
    /// Legal profile-clamped, slew-clamped, backlash-disciplined motor or capture command.
    pub command: AfCommand,
    /// Active AF-C state after this frame.
    pub state: AfcState,
    /// Filtered current target focus extension `z(t)` (`µm`).
    pub z_est_um: f64,
    /// Filtered optical-extension velocity `dz/dt` (`µm / s`, positive = approaching).
    pub vz_est_um_s: f64,
    /// Predicted target focus extension at shutter opening `t + shutter_release_lag_ms` (`µm`).
    pub predicted_shutter_z_um: f64,
    /// Posterior 1-sigma uncertainty of `z_est_um` (`µm`).
    pub sigma_z_um: f64,
    /// Posterior 1-sigma uncertainty of `predicted_shutter_z_um` (`µm`).
    pub predicted_sigma_um: f64,
    /// Calibrated probability that shutter-opening focus lies within standard DoF (`[0.0, 1.0]`).
    pub in_dof_confidence: f64,
    /// Calibrated probability that shutter-opening focus lies within critical DoF (`[0.0, 1.0]`).
    pub in_crit_dof_confidence: f64,
    /// `true` iff green AF-C focus indicator may be asserted honestly.
    pub is_in_focus: bool,
    /// Active locked/coasted `track_id` (`0` when uninitialized).
    pub active_track_id: u32,
    /// Elapsed occlusion coast duration (`ms`, `0.0` unless coasting/expired).
    pub coasted_ms: f64,
    /// `true` when an intruding optical observation was rejected by occlusion gating.
    pub rejected_occluder: bool,
    /// `true` when the servo seamlessly re-locked the same `track_id` upon occlusion exit.
    pub relocked_after_occlusion: bool,
    /// Active motor drive duration for `command` (`ms`, `0.0` on `Capture`).
    pub move_active_ms: f64,
    /// Active motor electrical energy for `command` (`mJ`, SI).
    pub move_energy_mj: f64,
}

/// Cumulative AF-C telemetry counters (wobble, reversals, occlusion coasting, SI-mJ energy).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ContinuousAfStats {
    pub frames: u32,
    pub motor_moves: u32,
    pub stationary_suppressed: u32,
    pub direction_reversals: u32,
    pub occluder_obs_rejected: u32,
    pub occlusion_relocks: u32,
    pub occlusion_timeouts: u32,
    pub whip_pan_flushes: u32,
    pub accel_boost_frames: u32,
    pub motor_active_ms: f64,
    pub motor_energy_mj: f64,
}

/// Exact constant-radial-speed shutter-lag projection in image-plane extension `z_um`:
///
/// For `d(t) = d_0 + v_d Δt` and `z(t) = f^2 / (d(t) - f)`, `1/z(t)` is strictly linear in `t`,
/// yielding `z(t + Δt) = z / (1 - vz * Δt / z) = z + vz * Δt + (vz^2 * Δt^2 / z) / (1 - r)` with
/// nonlinear acceleration bounded cleanly at close range so `1.0–1.5 m` approaches stay sub-DoF
/// without divergence. Returns `(z_pred_um, dz_pred_dvz_s, a_radial_clamped_um_s2)`.
pub(crate) fn predict_extension_with_lead(
    lens: &LensSpec,
    z_um: f64,
    vz_um_s: f64,
    dt_s: f64,
    max_radial_speed_m_s: f64,
    (z_lo, z_hi): (f64, f64),
) -> (f64, f64, f64) {
    if !z_um.is_finite() || !vz_um_s.is_finite() || !dt_s.is_finite() || dt_s <= 0.0 {
        let zc = if z_um.is_finite() {
            clamp_ordered(z_um, z_lo, z_hi)
        } else {
            z_lo
        };
        return (zc, 0.0, 0.0);
    }
    let dt = dt_s.min(2.0);
    let (_, a_max) = lens_kinematic_caps(lens, z_um, max_radial_speed_m_s);
    let lin = vz_um_s * dt;
    // Near infinity (`z < 20 µm`), `vz` itself is tiny and linear projection is exact.
    if z_um <= 20.0 {
        return (clamp_ordered(z_um + lin, z_lo, z_hi), dt, 0.0);
    }
    // Exact constant-radial-velocity fractional shift `r = vz * dt / z`, clamped well away from 1.
    let r = clamp_ordered(lin / z_um, -0.35, 0.35);
    let denom = (1.0 - r).max(0.65);
    let raw_quad = lin * r / denom;
    let max_quad = 0.5 * a_max * dt * dt;
    let quad = clamp_ordered(raw_quad, -max_quad, max_quad);
    let z_pred = clamp_ordered(z_um + lin + quad, z_lo, z_hi);
    let jac_v = (dt / (denom * denom)).clamp(dt * 0.5, dt * 2.4);
    let a_rad = clamp_ordered(2.0 * vz_um_s * vz_um_s / z_um, 0.0, a_max);
    (z_pred, jac_v, a_rad)
}

/// Computes camera-agnostic physical caps `(max_vz_um_s, max_accel_um_s2)` at focus extension
/// `z_um` from thin-lens optics `|dz/dt| = z^2 |v_d| / f^2` and `|d^2z/dt^2| = 2 z^3 v_d^2 / f^4`.
fn lens_kinematic_caps(lens: &LensSpec, z_um: f64, max_speed_m_s: f64) -> (f64, f64) {
    let f_mm = if lens.focal_length_mm.is_finite() && lens.focal_length_mm > 0.5 {
        lens.focal_length_mm.min(10_000.0)
    } else {
        23.0
    };
    let f_um = f_mm * 1_000.0;
    let f2 = f_um * f_um;
    let v_um_s = max_speed_m_s.clamp(0.3, 25.0) * 1e6;
    // Floor `z_eff` at a ~3.5 m equivalent so rapid acquisition from far range is never starved.
    let z_floor = (f2 / 3.5e6).max(40.0);
    let z_cap = safe_macro_stroke_um(lens).max(z_floor);
    let z_eff = if z_um.is_finite() {
        clamp_ordered(z_um.max(z_floor), z_floor, z_cap)
    } else {
        z_floor
    };
    // Allow close-range speed up to `v_max` bounded at `35,000 µm/s`.
    let vz_opt = ((z_eff * z_eff / f2) * v_um_s).clamp(180.0, 35_000.0);
    // Physical radial approach acceleration `2 v_z^2 / z_eff` + human gait acceleration `3.5 m/s^2`.
    let a_geom = 2.0 * vz_opt * vz_opt / z_eff.max(20.0);
    let a_gait = (z_eff * z_eff / f2) * 3.5e6;
    let a_max = (a_geom + a_gait).clamp(600.0, 120_000.0);
    (vz_opt, a_max)
}

/// Stage-4 `#![no_std]` zero-heap wobble-free Continuous AF servo (`(z_um, vz_um_s)` Student-t
/// Kalman tracker + constant-radial-speed shutter-lag lead + DoF hysteresis + occlusion coasting).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContinuousAfServo {
    profile: CameraProfile,
    cfg: ContinuousAfConfig,
    pose: KpActuatorPose,
    state: AfcState,
    /// Filtered target focus extension `z(t)` (`µm`).
    z_um: f64,
    /// Filtered target optical-extension velocity `dz/dt` (`µm / s`, positive = approaching).
    vz_um_s: f64,
    /// Symmetric PSD `2×2` state covariance entries `(p_zz [µm^2], p_zv [µm^2/s], p_vv [(µm/s)^2])`.
    p_zz: f64,
    p_zv: f64,
    p_vv: f64,
    last_t_ms: Option<f64>,
    last_optical_t_ms: Option<f64>,
    last_aperture_f: f64,
    last_macro_mode: bool,
    last_sec_peak_mass: f64,
    has_optical_lock: bool,
    /// Active tracked subject ID (`0` when untracked).
    active_track_id: u32,
    /// Stationary-hold optical-plane anchor (`µm`) and consecutive out-of-band streak.
    hold_anchor_z_um: f64,
    break_streak: u8,
    break_sign: i8,
    /// Smoothed measurement 1-sigma (`µm`) and normalized innovation-squared EMA.
    meas_sigma_ema: f64,
    nis_ema: f64,
    innov_streak: u8,
    innov_sign: i8,
    quiet_vel_streak: u8,
    /// Count of assimilated optical updates since initialization/reset.
    obs_count: u32,
    /// Active occlusion coast duration (`ms`) and pre-occlusion motion flag.
    coasted_ms: f64,
    was_moving_pre_coast: bool,
    post_coast_guard: u8,
    /// Last emitted servo move direction (for exact wobble/reversal accounting & hysteresis).
    last_move_sign: i8,
    stats: ContinuousAfStats,
}

impl ContinuousAfServo {
    /// Creates a new [`ContinuousAfServo`] for `profile` and sanitized `cfg`.
    pub fn new(profile: &CameraProfile, cfg: ContinuousAfConfig) -> Self {
        let n = safe_f_number(&profile.lens, profile.lens.min_f_number);
        Self {
            profile: *profile,
            cfg: cfg.sanitized(),
            pose: KpActuatorPose::from_profile(profile),
            state: AfcState::Uninitialized,
            z_um: 0.0,
            vz_um_s: 0.0,
            p_zz: 1e6,
            p_zv: 0.0,
            p_vv: 1e4,
            last_t_ms: None,
            last_optical_t_ms: None,
            last_aperture_f: n,
            last_macro_mode: false,
            last_sec_peak_mass: 0.0,
            has_optical_lock: false,
            active_track_id: 0,
            hold_anchor_z_um: 0.0,
            break_streak: 0,
            break_sign: 0,
            meas_sigma_ema: 10.0,
            nis_ema: 1.0,
            innov_streak: 0,
            innov_sign: 0,
            quiet_vel_streak: 0,
            obs_count: 0,
            coasted_ms: 0.0,
            was_moving_pre_coast: false,
            post_coast_guard: 0,
            last_move_sign: 0,
            stats: ContinuousAfStats::default(),
        }
    }

    /// Resets the servo for a new AF-C session.
    pub fn reset(&mut self) {
        *self = Self::new(&self.profile, self.cfg);
    }

    #[inline]
    pub const fn state(&self) -> AfcState {
        self.state
    }

    #[inline]
    pub const fn stats(&self) -> &ContinuousAfStats {
        &self.stats
    }

    #[inline]
    pub const fn config(&self) -> &ContinuousAfConfig {
        &self.cfg
    }

    #[inline]
    pub const fn z_est_um(&self) -> f64 {
        self.z_um
    }

    #[inline]
    pub const fn vz_est_um_s(&self) -> f64 {
        self.vz_um_s
    }

    #[inline]
    pub fn sigma_z_um(&self) -> f64 {
        self.p_zz.max(0.0).sqrt()
    }

    #[inline]
    pub fn sigma_vz_um_s(&self) -> f64 {
        self.p_vv.max(0.0).sqrt()
    }

    #[inline]
    pub const fn active_track_id(&self) -> u32 {
        self.active_track_id
    }

    /// Synchronizes internal actuator geometry with a [`crate::BayesAfController`].
    #[cfg(feature = "alloc")]
    pub(crate) fn sync_geometry(&mut self, inf_pulse: i32, um_per_step: f64) {
        let act = self.profile.actuator();
        self.pose.inf_pulse = KpActuatorPose::clamp_pos(act, inf_pulse);
        if um_per_step.is_finite() && um_per_step > 0.0 {
            self.pose.um_per_step = um_per_step.max(0.05);
        }
    }

    /// Predicts `(z_shutter_um, sigma_shutter_um)` at `lead_ms` ahead of the current filter state.
    pub fn predict_at_lead_ms(&self, lead_ms: f64) -> (f64, f64) {
        let bounds = self.extension_bounds(self.last_macro_mode);
        if self.state == AfcState::Uninitialized {
            return (self.pose.opt_z_um(0.0), 1e3);
        }
        let dt_s = if lead_ms.is_finite() && lead_ms > 0.0 {
            (lead_ms * 1e-3).min(2.0)
        } else {
            0.0
        };
        let vz_use = self.gated_lead_velocity();
        let (zp, jv, _) = predict_extension_with_lead(
            &self.profile.lens,
            self.z_um,
            vz_use,
            dt_s,
            self.cfg.max_radial_speed_m_s,
            bounds,
        );
        let var = if vz_use.abs() > 0.0 {
            (self.p_zz + 2.0 * jv * self.p_zv + jv * jv * self.p_vv).max(self.p_zz * 0.5)
        } else {
            self.p_zz
        };
        (zp, var.max(1.0).sqrt())
    }

    /// Exports the live tracked + velocity-aware state for zero-lag [`FullPressSnapResolver`].
    pub fn snap_estimate(&self) -> Option<TrackedSnapEstimate> {
        let last_opt_t = self.last_optical_t_ms?;
        let state_t = match self.last_t_ms {
            Some(t) if t.is_finite() && t >= last_opt_t => t,
            _ => last_opt_t,
        };
        if self.state == AfcState::Uninitialized || !self.has_optical_lock {
            return None;
        }
        let status = match self.state {
            AfcState::StationaryHold | AfcState::TrackingMotion | AfcState::Acquiring => {
                TrackStatus::Locked
            }
            AfcState::CoastingOccluded => TrackStatus::CoastingOccluded,
            AfcState::OcclusionExpired | AfcState::PanHold | AfcState::Uninitialized => {
                TrackStatus::Lost
            }
        };
        let r_std = safe_standard_half_dof_um(&self.profile.lens, self.last_aperture_f);
        let sig = self.sigma_z_um().max(1.0);
        let p_dof = student_t4_central_prob(r_std / sig) * (1.0 - self.last_sec_peak_mass);
        Some(TrackedSnapEstimate {
            z_um: self.z_um,
            vz_um_s: self.gated_lead_velocity(),
            sigma_z_um: sig,
            sigma_vz_um_s: self.sigma_vz_um_s(),
            in_dof_prob: p_dof.clamp(0.0, 1.0),
            secondary_peak_mass: self.last_sec_peak_mass,
            state_t_ms: state_t,
            last_optical_t_ms: last_opt_t,
            track_status: status,
            track_id: self.active_track_id,
            has_optical_support: self.has_optical_lock,
        })
    }

    /// Processes one causal AF-C frame and returns the next wobble-free, shutter-lag-led command.
    pub fn step(&mut self, inp: &AfcFrameInput) -> AfcStepOutput {
        self.stats.frames = self.stats.frames.saturating_add(1);
        let act = *self.profile.actuator();
        self.pose.sync(&act, inp.commanded_pulse, inp.motor_dir);
        let cur_lens_z = self.pose.opt_z_um(0.0);

        if !inp.timestamp_ms.is_finite() {
            return self.hold_output(cur_lens_z, 0.0, false, false);
        }

        let n = safe_f_number(&self.profile.lens, inp.aperture_f);
        self.last_aperture_f = n;
        self.last_macro_mode = inp.macro_mode;
        let r_crit = safe_critical_half_dof_um(&self.profile.lens, n);
        let r_std = safe_standard_half_dof_um(&self.profile.lens, n);
        let bounds = self.extension_bounds(inp.macro_mode);
        let lag_ms = self.resolve_shutter_lag_ms(inp.shutter_release_lag_ms);

        let dt_ms = match self.last_t_ms {
            Some(prev) if inp.timestamp_ms >= prev => (inp.timestamp_ms - prev).min(1_000.0),
            Some(_) => return self.hold_output(cur_lens_z, lag_ms, false, false),
            None => 0.0,
        };
        self.last_t_ms = Some(inp.timestamp_ms);

        // 1. Gyro whip-pan check: flush stale velocity, hold lens stationary (zero motor energy).
        let omega = self.sanitized_omega(inp.gyro_rad_s);
        if inp.whip_pan || omega > self.cfg.whip_pan_rad_s {
            self.stats.whip_pan_flushes = self.stats.whip_pan_flushes.saturating_add(1);
            self.state = AfcState::PanHold;
            self.vz_um_s = 0.0;
            self.p_zv = 0.0;
            self.p_zz = (self.p_zz + (2.5 * r_std).powi(2)).min((8.0 * r_std.max(50.0)).powi(2));
            self.has_optical_lock = false;
            self.coasted_ms = 0.0;
            self.break_streak = 0;
            self.innov_streak = 0;
            return self.hold_output(cur_lens_z, lag_ms, false, false);
        }

        // 2. Explicit occlusion coasting (`TrackStatus::CoastingOccluded`): reject intruding
        //    foreground phase/contrast, coast smoothly on pre-occlusion `(z, vz)` with bounded
        //    variance inflation up to `max_coast_ms`, then transition cleanly to `OcclusionExpired`.
        //    When still `Uninitialized` or in `PanHold`, reject any intruding occluder without
        //    seeding track state from it.
        if inp.track_status == TrackStatus::CoastingOccluded {
            let had_obs = inp.optical.is_some();
            if matches!(self.state, AfcState::Uninitialized | AfcState::PanHold) {
                if had_obs {
                    self.stats.occluder_obs_rejected =
                        self.stats.occluder_obs_rejected.saturating_add(1);
                }
                return self.hold_output(cur_lens_z, lag_ms, had_obs, false);
            }
            return self.step_occlusion_coast(
                dt_ms,
                cur_lens_z,
                (r_crit, r_std),
                lag_ms,
                bounds,
                had_obs,
            );
        }

        // 3. Handle explicit `Lost` track cleanly (hold lens, drop velocity, no wild sweep).
        if inp.track_status == TrackStatus::Lost
            && inp.optical.is_none()
            && self.state != AfcState::Uninitialized
        {
            self.vz_um_s = 0.0;
            self.p_zv = 0.0;
            let cap_sig =
                (self.cfg.coast_max_sigma_std_dof * r_std).max(self.cfg.coast_max_sigma_floor_um);
            self.p_zz = (self.p_zz + (0.6 * r_std).powi(2)).min(cap_sig * cap_sig);
            if self.state == AfcState::CoastingOccluded {
                self.state = AfcState::OcclusionExpired;
            }
            return self.hold_output(cur_lens_z, lag_ms, false, false);
        }

        // 4. Detect occlusion exit vs. genuine track-ID switch.
        let was_coasting = self.state == AfcState::CoastingOccluded;
        let was_expired = self.state == AfcState::OcclusionExpired;
        let same_track_exit = was_coasting
            && self.active_track_id != 0
            && inp.track_id == self.active_track_id
            && matches!(
                inp.track_status,
                TrackStatus::Locked | TrackStatus::Reframed
            );
        if !same_track_exit {
            self.post_coast_guard = 0;
        }
        let switched_track = self.state != AfcState::Uninitialized
            && self.active_track_id != 0
            && inp.track_id != 0
            && inp.track_id != self.active_track_id
            && matches!(
                inp.track_status,
                TrackStatus::Locked | TrackStatus::Reframed
            );

        // Sanitize incoming optical measurement (block ambiguous multi-peak jumps).
        let clean_opt = inp.optical.and_then(|o| self.sanitize_optical(o, bounds));

        if switched_track {
            if let Some(o) = clean_opt {
                self.init_from_obs(o, inp.timestamp_ms, inp.track_id, cur_lens_z, r_crit, r_std);
                return self.plan_servo_command(
                    cur_lens_z,
                    (r_crit, r_std),
                    lag_ms,
                    bounds,
                    (o.wide_bump, false, false),
                );
            }
            // Switched track ID without valid optics yet: drop the old track's `(z, P)` state so
            // the new subject initializes cleanly on its first optical read without prior bleed.
            self.active_track_id = inp.track_id;
            self.vz_um_s = 0.0;
            self.p_zv = 0.0;
            self.coasted_ms = 0.0;
            self.post_coast_guard = 0;
            self.has_optical_lock = false;
            self.last_optical_t_ms = None;
            self.state = AfcState::Uninitialized;
            return self.hold_output(cur_lens_z, lag_ms, false, false);
        }

        // 5. First-frame (or post-switch / post-pan) initialization.
        if matches!(self.state, AfcState::Uninitialized | AfcState::PanHold)
            || !self.has_optical_lock
        {
            let Some(o) = clean_opt else {
                return self.hold_output(cur_lens_z, lag_ms, false, false);
            };
            self.init_from_obs(o, inp.timestamp_ms, inp.track_id, cur_lens_z, r_crit, r_std);
            return self.plan_servo_command(
                cur_lens_z,
                (r_crit, r_std),
                lag_ms,
                bounds,
                (o.wide_bump, false, false),
            );
        }

        // 6. Kalman time-update (with physical close-range acceleration + adaptive maneuver boost).
        if dt_ms > 0.0 {
            self.kalman_predict(dt_ms * 1e-3, r_crit, r_std, bounds);
        }

        // 7. Heavy-tailed Student-t Kalman measurement update.
        let mut relocked = false;
        let mut rejected_residual = false;
        let mut wide_bump = false;
        if let Some(o) = clean_opt {
            wide_bump = o.wide_bump;
            // 1-frame post-occlusion exit guard: if the very first frame after `CoastingOccluded`
            // still carries an extreme foreground occluder bleed (> 6 sigma nearer than coasted
            // track), reject that single residual sample instead of snapping to the exiting pole.
            let s_pred = (self.p_zz + o.sigma_um * o.sigma_um).max(1.0).sqrt();
            let innov = o.z_meas_um - self.z_um;
            if self.post_coast_guard > 0 && innov > 6.0 * s_pred.max(r_std) && o.has_optical_support
            {
                self.post_coast_guard = 0;
                self.stats.occluder_obs_rejected =
                    self.stats.occluder_obs_rejected.saturating_add(1);
                rejected_residual = true;
                self.coasted_ms += dt_ms;
                if self.coasted_ms > self.cfg.max_coast_ms + 1e-9 {
                    self.stats.occlusion_timeouts = self.stats.occlusion_timeouts.saturating_add(1);
                    self.state = AfcState::OcclusionExpired;
                    self.vz_um_s = 0.0;
                    self.p_zv = 0.0;
                }
            } else {
                self.post_coast_guard = 0;
                self.kalman_update(
                    o,
                    inp.timestamp_ms,
                    r_crit,
                    r_std,
                    bounds,
                    was_coasting || was_expired,
                );
                if inp.track_id != 0 {
                    self.active_track_id = inp.track_id;
                }
                if same_track_exit {
                    self.coasted_ms = 0.0;
                    self.stats.occlusion_relocks = self.stats.occlusion_relocks.saturating_add(1);
                    relocked = true;
                    self.state = if self.was_moving_pre_coast {
                        AfcState::TrackingMotion
                    } else {
                        AfcState::StationaryHold
                    };
                } else if was_coasting || was_expired {
                    self.coasted_ms = 0.0;
                    self.state = AfcState::Acquiring;
                }
            }
        } else if same_track_exit {
            self.coasted_ms = 0.0;
            self.post_coast_guard = 0;
            self.stats.occlusion_relocks = self.stats.occlusion_relocks.saturating_add(1);
            relocked = true;
            self.state = if self.was_moving_pre_coast {
                AfcState::TrackingMotion
            } else {
                AfcState::StationaryHold
            };
        }

        // 8. Stationary <-> TrackingMotion state transition & backlash-safe command emission.
        self.update_motion_regime(cur_lens_z, r_crit, r_std, lag_ms);
        self.plan_servo_command(
            cur_lens_z,
            (r_crit, r_std),
            lag_ms,
            bounds,
            (wide_bump, rejected_residual, relocked),
        )
    }

    fn step_occlusion_coast(
        &mut self,
        dt_ms: f64,
        cur_lens_z: f64,
        (r_crit, r_std): (f64, f64),
        lag_ms: f64,
        bounds: (f64, f64),
        had_intruding_obs: bool,
    ) -> AfcStepOutput {
        if had_intruding_obs {
            self.stats.occluder_obs_rejected = self.stats.occluder_obs_rejected.saturating_add(1);
        }
        if !matches!(
            self.state,
            AfcState::CoastingOccluded | AfcState::OcclusionExpired
        ) {
            self.was_moving_pre_coast = self.state == AfcState::TrackingMotion;
            self.coasted_ms = 0.0;
        }
        self.coasted_ms += dt_ms;

        let max_sig =
            (self.cfg.coast_max_sigma_std_dof * r_std).max(self.cfg.coast_max_sigma_floor_um);
        let max_var = max_sig * max_sig;
        let (vz_cap, _) =
            lens_kinematic_caps(&self.profile.lens, self.z_um, self.cfg.max_radial_speed_m_s);
        let max_v_var = (0.45 * vz_cap).powi(2);

        if self.coasted_ms > self.cfg.max_coast_ms + 1e-9 {
            if self.state != AfcState::OcclusionExpired {
                self.stats.occlusion_timeouts = self.stats.occlusion_timeouts.saturating_add(1);
            }
            self.post_coast_guard = 0;
            self.state = AfcState::OcclusionExpired;
            self.vz_um_s = 0.0;
            self.p_zv = 0.0;
            self.p_zz = max_var;
            self.p_vv = self.p_vv.min(max_v_var);
            return self.hold_output(cur_lens_z, lag_ms, had_intruding_obs, false);
        }

        self.state = AfcState::CoastingOccluded;
        // Arm a strictly one-shot post-exit residual foreground bleed guard (`post_coast_guard` is
        // consumed on the very first post-coast optical sample and never re-armed without a new
        // `CoastingOccluded` frame).
        self.post_coast_guard = 1;
        let dt_s = dt_ms * 1e-3;
        if dt_s > 0.0 {
            if self.was_moving_pre_coast {
                let decay = exp_f64(-dt_ms / self.cfg.coast_vel_tau_ms.max(50.0));
                let (z_next, jv, a_rad) = predict_extension_with_lead(
                    &self.profile.lens,
                    self.z_um,
                    self.vz_um_s,
                    dt_s,
                    self.cfg.max_radial_speed_m_s,
                    bounds,
                );
                // Constant radial speed `d(t) = d0 + v_d t` yields `d²z/dt² = +2 vz² / z >= 0` for
                // BOTH approaching (`vz > 0`, accelerates in extension) and receding (`vz < 0`,
                // decelerates toward `0` as `d` grows — clamped at `<= 0` so it never flips sign).
                let vz_kin = if self.vz_um_s >= 0.0 {
                    self.vz_um_s + 0.65 * a_rad * dt_s
                } else {
                    (self.vz_um_s + a_rad * dt_s).min(0.0)
                };
                self.z_um = z_next;
                self.vz_um_s = clamp_ordered(vz_kin * decay, -vz_cap, vz_cap);
                let q_coast = (0.85 * r_std).powi(2) * dt_s;
                let q_v_coast = (0.18 * vz_cap).powi(2) * dt_s;
                let next_pzz = self.p_zz + 2.0 * jv * self.p_zv + jv * jv * self.p_vv + q_coast;
                let next_pvv = (self.p_vv + q_v_coast).min(max_v_var);
                self.p_zz = next_pzz.clamp(1.0, max_var);
                self.p_vv = next_pvv.max(1.0);
                let max_cov = 0.85 * (self.p_zz * self.p_vv).sqrt();
                self.p_zv = clamp_ordered((self.p_zv + jv * self.p_vv) * decay, -max_cov, max_cov);
            } else {
                // Stationary pre-occlusion: hold `z_um` constant, zero motor motion, bounded
                // variance growth.
                self.vz_um_s = 0.0;
                self.p_zv = 0.0;
                let q_coast = (0.75 * r_std).powi(2) * dt_s;
                self.p_zz = (self.p_zz + q_coast).clamp(1.0, max_var);
            }
        }

        // If the subject was actively walking before occlusion, continue smooth one-way coasting
        // lead; if stationary, hold the lens completely still (zero moves).
        if !self.was_moving_pre_coast {
            return self.hold_output(cur_lens_z, lag_ms, had_intruding_obs, false);
        }
        let (z_shutter, _) = self.predict_at_lead_ms(lag_ms);
        let dz = z_shutter - cur_lens_z;
        let same_way = (self.vz_um_s > 0.0 && dz > 0.0) || (self.vz_um_s < 0.0 && dz < 0.0);
        let coast_db = (0.55 * r_crit).max(1.2 * self.pose.um_per_step);
        if same_way && dz.abs() >= coast_db {
            self.emit_move_output(z_shutter, false, lag_ms, had_intruding_obs, false)
        } else {
            self.hold_output(cur_lens_z, lag_ms, had_intruding_obs, false)
        }
    }

    fn init_from_obs(
        &mut self,
        obs: AfcOpticalObs,
        t_ms: f64,
        track_id: u32,
        cur_lens_z: f64,
        r_crit: f64,
        r_std: f64,
    ) {
        self.z_um = obs.z_meas_um;
        self.vz_um_s = 0.0;
        self.p_zz = (obs.sigma_um * obs.sigma_um).max(1.0);
        self.p_zv = 0.0;
        // Moderate initial velocity prior so frame 2–3 can pick up a walker without causing frame-1
        // noise jitter (gated by `motion_enter_z`).
        let v0_sd = (3.2 * r_std).max(120.0);
        self.p_vv = v0_sd * v0_sd;
        self.meas_sigma_ema = obs.sigma_um;
        self.nis_ema = 1.0;
        self.innov_streak = 0;
        self.innov_sign = 0;
        self.quiet_vel_streak = 0;
        self.break_streak = 0;
        self.break_sign = 0;
        self.coasted_ms = 0.0;
        self.post_coast_guard = 0;
        self.obs_count = 1;
        self.active_track_id = track_id;
        self.last_sec_peak_mass = obs.secondary_peak_mass;
        self.has_optical_lock = obs.has_optical_support;
        if obs.has_optical_support {
            self.last_optical_t_ms = Some(t_ms);
        }
        let close_enough = (obs.z_meas_um - cur_lens_z).abs()
            <= self.stationary_deadband_um(r_crit, r_std)
            && !obs.wide_bump
            && obs.has_optical_support;
        if close_enough {
            self.state = AfcState::StationaryHold;
            self.hold_anchor_z_um = cur_lens_z;
        } else {
            self.state = AfcState::Acquiring;
            self.hold_anchor_z_um = obs.z_meas_um;
        }
    }

    fn kalman_predict(&mut self, dt_s: f64, r_crit: f64, r_std: f64, bounds: (f64, f64)) {
        let dt = dt_s.clamp(1e-4, 1.0);
        let (vz_cap, a_cap) =
            lens_kinematic_caps(&self.profile.lens, self.z_um, self.cfg.max_radial_speed_m_s);
        let is_tracking = self.state == AfcState::TrackingMotion;
        let (z_next, jv, a_rad) = if is_tracking || self.obs_count >= 2 {
            predict_extension_with_lead(
                &self.profile.lens,
                self.z_um,
                self.vz_um_s,
                dt,
                self.cfg.max_radial_speed_m_s,
                bounds,
            )
        } else {
            (
                clamp_ordered(self.z_um + self.vz_um_s * dt, bounds.0, bounds.1),
                dt,
                0.0,
            )
        };
        self.z_um = z_next;
        // Exact radial constant-speed velocity curvature: for `d(t) = d0 + v_d t` and
        // `z(t) = f² / (d(t) - f)`, `dvz/dt = +2 f² v_d² / (d - f)³ = +2 vz² / z >= 0` for BOTH
        // approaching (`vz > 0`, speeding up in extension) and receding (`vz < 0`, decelerating
        // smoothly toward `0` as `d -> ∞`, clamped at `<= 0` so discrete steps never flip sign).
        if is_tracking && self.z_um > 25.0 {
            let next_vz = if self.vz_um_s >= 0.0 {
                self.vz_um_s + a_rad * dt
            } else {
                (self.vz_um_s + a_rad * dt).min(0.0)
            };
            self.vz_um_s = clamp_ordered(next_vz, -vz_cap, vz_cap);
        }

        // Adaptive continuous-time white-acceleration process noise `Q(dt)`:
        // stays ultra-calm on stationary subjects and boosts smoothly on persistent directional
        // innovations (walker onset, brisk 0.5–2.0 m/s stride, or close-range 1.0–1.5 m curve).
        let base_sa = (2.6 * r_std).max(4.5 * r_crit).max(95.0);
        let boost = if self.innov_streak >= 2 && self.nis_ema > self.cfg.accel_boost_nis {
            self.stats.accel_boost_frames = self.stats.accel_boost_frames.saturating_add(1);
            let raw = 1.0 + 1.8 * (self.nis_ema - self.cfg.accel_boost_nis);
            raw.clamp(1.0, self.cfg.max_accel_boost)
        } else if is_tracking {
            // Keep healthy tracking responsiveness during close-range nonlinear acceleration.
            let close_boost = (a_rad / base_sa.max(1.0)).clamp(0.0, 0.5 * self.cfg.max_accel_boost);
            (2.2 + close_boost).min(self.cfg.max_accel_boost)
        } else {
            1.0
        };
        let sa = (base_sa * boost.sqrt()).min(a_cap);
        // Frame-rate-invariant continuous-time white-acceleration `Q(dt)` (`S_a` in `µm^2/s^3`,
        // strictly positive definite across 7.5..240 Hz).
        let s_a = sa * sa * 0.12;
        let dt2 = jv * jv;
        let dt3 = dt2 * jv;
        let q_zz = (dt3 / 3.0) * s_a;
        let q_zv = 0.50 * dt2 * s_a;
        let q_vv = jv * s_a;

        let p00 = self.p_zz + 2.0 * jv * self.p_zv + dt2 * self.p_vv + q_zz;
        let p01 = self.p_zv + jv * self.p_vv + q_zv;
        let p11 = (self.p_vv + q_vv).min(vz_cap * vz_cap);

        let max_pzz = (2.0 * (bounds.1 - bounds.0).clamp(500.0, 1e7)).powi(2);
        self.p_zz = p00.clamp(0.25, max_pzz);
        self.p_vv = p11.max(1.0);
        let max_cov = 0.98 * (self.p_zz * self.p_vv).sqrt();
        self.p_zv = clamp_ordered(p01, -max_cov, max_cov);
    }

    fn kalman_update(
        &mut self,
        obs: AfcOpticalObs,
        t_ms: f64,
        r_crit: f64,
        r_std: f64,
        bounds: (f64, f64),
        after_occlusion: bool,
    ) {
        let sig = obs.sigma_um.max(1.0);
        self.meas_sigma_ema = 0.80 * self.meas_sigma_ema + 0.20 * sig;
        let r_base = sig * sig;
        let innov = obs.z_meas_um - self.z_um;
        let s_base = (self.p_zz + r_base).max(1e-6);
        let nis = (innov * innov) / s_base;

        // Track unidirectional innovation streak to distinguish real walker motion / maneuver
        // from zero-mean alternating sensor shot noise.
        let sgn = if innov > 0.65 * sig {
            1
        } else if innov < -0.65 * sig {
            -1
        } else {
            0
        };
        if sgn != 0 && sgn == self.innov_sign {
            self.innov_streak = self.innov_streak.saturating_add(1).min(32);
        } else if sgn != 0 {
            self.innov_sign = sgn;
            self.innov_streak = 1;
        } else {
            self.innov_streak = self.innov_streak.saturating_sub(1);
        }
        self.nis_ema = (0.62 * self.nis_ema + 0.38 * nis.min(36.0)).clamp(0.1, 36.0);

        // Adaptive maneuver covariance boost BEFORE computing Kalman gain when `>= 2` same-sign
        // large innovations confirm genuine target acceleration (eliminates lag on sudden walk
        // onset and close-range 1.0–1.5 m approach without amplifying isolated 1-frame noise spikes).
        if self.innov_streak >= 2 && nis > 3.2 && !after_occlusion {
            let inflate = (1.0 + 0.35 * (nis - 3.2)).clamp(1.0, 6.0);
            let (vz_cap, _) =
                lens_kinematic_caps(&self.profile.lens, self.z_um, self.cfg.max_radial_speed_m_s);
            self.p_zz *= inflate;
            self.p_vv = (self.p_vv * inflate).min(vz_cap * vz_cap);
            self.p_zv *= inflate;
            let max_cov = 0.98 * (self.p_zz * self.p_vv).sqrt();
            self.p_zv = clamp_ordered(self.p_zv, -max_cov, max_cov);
        }

        // Heavy-tailed Student-t (df = 4) measurement variance tempering on isolated single-frame
        // outlier spikes (`innov_streak <= 1`): protects stationary hold & velocity from shot-noise
        // tails while passing coherent motion (`innov_streak >= 2`) at full precision!
        let r_eff = if self.innov_streak <= 1 && !after_occlusion && nis > 4.0 {
            let nu = 4.0_f64;
            r_base * ((nu + nis.min(64.0)) / (nu + 1.0))
        } else {
            r_base
        };

        let s = (self.p_zz + r_eff).max(1e-6);
        let k_z = (self.p_zz / s).clamp(0.0, 1.0);
        let k_v = self.p_zv / s;

        let (vz_cap, _) = lens_kinematic_caps(
            &self.profile.lens,
            obs.z_meas_um.max(self.z_um),
            self.cfg.max_radial_speed_m_s,
        );
        self.z_um = clamp_ordered(self.z_um + k_z * innov, bounds.0, bounds.1);
        self.vz_um_s = clamp_ordered(self.vz_um_s + k_v * innov, -vz_cap, vz_cap);

        // Joseph-form PSD-preserving covariance update for `H = [1, 0]`.
        let omk = 1.0 - k_z;
        let new_pzz = omk * omk * self.p_zz + k_z * k_z * r_eff;
        let new_pzv = omk * self.p_zv;
        let new_pvv = self.p_vv - k_v * self.p_zv;
        let min_v_var = (0.15 * r_crit.min(r_std)).max(2.0).powi(2);
        let max_v_var = (vz_cap * vz_cap).max(min_v_var);
        self.p_zz = new_pzz.max(0.25);
        self.p_vv = clamp_ordered(new_pvv, min_v_var, max_v_var);
        let max_cov = 0.98 * (self.p_zz * self.p_vv).sqrt();
        self.p_zv = clamp_ordered(new_pzv, -max_cov, max_cov);

        self.obs_count = self.obs_count.saturating_add(1);
        self.last_sec_peak_mass = obs.secondary_peak_mass;
        if obs.has_optical_support {
            self.has_optical_lock = true;
            self.last_optical_t_ms = Some(t_ms);
        }
    }

    fn update_motion_regime(&mut self, cur_lens_z: f64, r_crit: f64, r_std: f64, lag_ms: f64) {
        let sig_v = self.sigma_vz_um_s().max(1.0);
        let z_vel = self.vz_um_s.abs() / sig_v;
        let ref_lead_s = (lag_ms.max(45.0) * 1e-3).min(0.25);
        let lead_shift = self.vz_um_s.abs() * ref_lead_s;
        let hold_db = self.stationary_deadband_um(r_crit, r_std);

        let enter_motion = self.obs_count >= 3
            && z_vel >= self.cfg.motion_enter_z
            && (lead_shift >= 0.22 * r_crit
                || (self.z_um - self.hold_anchor_z_um).abs() >= 0.65 * hold_db);

        match self.state {
            AfcState::Acquiring => {
                if enter_motion {
                    self.state = AfcState::TrackingMotion;
                    self.quiet_vel_streak = 0;
                    self.break_streak = 0;
                } else if self.has_optical_lock
                    && (self.z_um - cur_lens_z).abs()
                        <= (0.85 * r_crit).max(1.1 * self.pose.um_per_step)
                {
                    self.state = AfcState::StationaryHold;
                    self.hold_anchor_z_um = cur_lens_z;
                    self.break_streak = 0;
                }
            }
            AfcState::StationaryHold => {
                // Require genuine velocity significance plus coherent drift out of anchor center.
                let drift = self.z_um - self.hold_anchor_z_um;
                let coherent_dir =
                    (self.vz_um_s > 0.0 && drift > 0.0) || (self.vz_um_s < 0.0 && drift < 0.0);
                if enter_motion && coherent_dir && drift.abs() >= (0.55 * hold_db).min(1.5 * r_crit)
                {
                    self.state = AfcState::TrackingMotion;
                    self.quiet_vel_streak = 0;
                    self.break_streak = 0;
                }
            }
            AfcState::TrackingMotion => {
                if z_vel < self.cfg.motion_exit_z && lead_shift < 0.20 * r_crit {
                    self.quiet_vel_streak = self.quiet_vel_streak.saturating_add(1);
                    if self.quiet_vel_streak >= 4 {
                        self.state = AfcState::StationaryHold;
                        self.hold_anchor_z_um = cur_lens_z;
                        self.break_streak = 0;
                        self.quiet_vel_streak = 0;
                    }
                } else {
                    self.quiet_vel_streak = 0;
                }
            }
            AfcState::Uninitialized
            | AfcState::CoastingOccluded
            | AfcState::OcclusionExpired
            | AfcState::PanHold => {}
        }
    }

    fn plan_servo_command(
        &mut self,
        cur_lens_z: f64,
        (r_crit, r_std): (f64, f64),
        lag_ms: f64,
        bounds: (f64, f64),
        (wide_bump, rejected_occluder, relocked): (bool, bool, bool),
    ) -> AfcStepOutput {
        // Note: handled via clean per-state dispatch below.
        match self.state {
            AfcState::StationaryHold => {
                let hold_db = self.stationary_deadband_um(r_crit, r_std);
                let err = self.z_um - cur_lens_z;
                if err.abs() <= hold_db {
                    self.break_streak = 0;
                    self.break_sign = 0;
                    self.stats.stationary_suppressed =
                        self.stats.stationary_suppressed.saturating_add(1);
                    return self.hold_output(cur_lens_z, lag_ms, rejected_occluder, relocked);
                }
                let sgn = if err > 0.0 { 1 } else { -1 };
                if sgn == self.break_sign {
                    self.break_streak = self.break_streak.saturating_add(1);
                } else {
                    self.break_sign = sgn;
                    self.break_streak = 1;
                }
                if self.break_streak < self.cfg.stationary_break_frames {
                    self.stats.stationary_suppressed =
                        self.stats.stationary_suppressed.saturating_add(1);
                    return self.hold_output(cur_lens_z, lag_ms, rejected_occluder, relocked);
                }
                // Confirmed stationary step change -> single clean seated move & re-anchor.
                self.break_streak = 0;
                let tgt = self.maybe_damp_wide(cur_lens_z, self.z_um, r_crit, wide_bump, bounds);
                let seat = !wide_bump && tgt < cur_lens_z;
                let out = self.emit_move_output(tgt, seat, lag_ms, rejected_occluder, relocked);
                self.hold_anchor_z_um = self.pose.opt_z_um(0.0);
                out
            }
            AfcState::Acquiring => {
                let tgt = self.maybe_damp_wide(cur_lens_z, self.z_um, r_crit, wide_bump, bounds);
                let err = (tgt - cur_lens_z).abs();
                let acq_db = (0.55 * r_crit).max(0.85 * self.pose.um_per_step);
                if err < acq_db {
                    if self.has_optical_lock && !wide_bump {
                        self.state = AfcState::StationaryHold;
                        self.hold_anchor_z_um = cur_lens_z;
                    }
                    return self.hold_output(cur_lens_z, lag_ms, rejected_occluder, relocked);
                }
                let seat = !wide_bump && tgt < cur_lens_z;
                let out = self.emit_move_output(tgt, seat, lag_ms, rejected_occluder, relocked);
                let new_lens_z = self.pose.opt_z_um(0.0);
                if self.has_optical_lock
                    && !wide_bump
                    && (self.z_um - new_lens_z).abs()
                        <= (0.85 * r_crit).max(1.1 * self.pose.um_per_step)
                {
                    self.state = AfcState::StationaryHold;
                    self.hold_anchor_z_um = new_lens_z;
                }
                out
            }
            AfcState::TrackingMotion => {
                let (z_shutter, _) = self.predict_at_lead_ms(lag_ms);
                let tgt = clamp_ordered(z_shutter, bounds.0, bounds.1);
                let dz = tgt - cur_lens_z;
                let base_db = (self.cfg.tracking_deadband_crit_dof * r_crit)
                    .max(0.85 * self.pose.um_per_step);
                // Anti-reversal hysteresis: suppress tiny backward ticks against active velocity
                // so monotonic walker tracking stays 100% unidirectional and backlash-free.
                let opposes_vel =
                    (self.vz_um_s > 0.0 && dz < 0.0) || (self.vz_um_s < 0.0 && dz > 0.0);
                let eff_db = if opposes_vel {
                    (2.4 * base_db).max(1.4 * r_crit)
                } else {
                    base_db
                };
                if dz.abs() < eff_db {
                    return self.hold_output(cur_lens_z, lag_ms, rejected_occluder, relocked);
                }
                // During active monotonic receding tracking (`dz < 0`), use smooth one-way Far
                // continuation (no repeated pullback pumping every frame).
                self.emit_move_output(tgt, false, lag_ms, rejected_occluder, relocked)
            }
            AfcState::Uninitialized
            | AfcState::CoastingOccluded
            | AfcState::OcclusionExpired
            | AfcState::PanHold => {
                self.hold_output(cur_lens_z, lag_ms, rejected_occluder, relocked)
            }
        }
    }

    fn stationary_deadband_um(&self, r_crit: f64, r_std: f64) -> f64 {
        (self.cfg.stationary_deadband_std_dof * r_std)
            .max(self.cfg.stationary_deadband_crit_dof * r_crit)
            .max(self.cfg.stationary_deadband_sigma * self.meas_sigma_ema)
            .max(2.0 * self.pose.um_per_step)
    }

    fn maybe_damp_wide(
        &self,
        cur_z: f64,
        tgt_z: f64,
        r_crit: f64,
        wide_bump: bool,
        bounds: (f64, f64),
    ) -> f64 {
        let dz = tgt_z - cur_z;
        if wide_bump && dz.abs() > 2.5 * r_crit {
            let damp = if self.profile.actuator().requires_anti_backlash() {
                0.87
            } else {
                0.88
            };
            clamp_ordered(cur_z + damp * dz, bounds.0, bounds.1)
        } else {
            clamp_ordered(tgt_z, bounds.0, bounds.1)
        }
    }

    fn gated_lead_velocity(&self) -> f64 {
        match self.state {
            AfcState::TrackingMotion => self.vz_um_s,
            AfcState::CoastingOccluded if self.was_moving_pre_coast => self.vz_um_s,
            _ => 0.0,
        }
    }

    fn emit_move_output(
        &mut self,
        target_z_um: f64,
        seat_near: bool,
        lag_ms: f64,
        rejected_occluder: bool,
        relocked: bool,
    ) -> AfcStepOutput {
        let act = *self.profile.actuator();
        let max_pps = KpActuatorPose::max_slew_sps(&act, self.cfg.ambient_temp_c);
        let prev_cmd = self.pose.last_cmd_pulse;
        let (via, tgt) = self.pose.plan_move_to_z(&act, target_z_um, seat_near, 0.0);
        if tgt == prev_cmd && via.is_none_or(|v| v == prev_cmd || v == tgt) {
            return self.hold_output(self.pose.opt_z_um(0.0), lag_ms, rejected_occluder, relocked);
        }
        let (active_ms, energy_mj) = self.pose.move_time_and_energy_mj(&act, via, tgt, max_pps);
        let prev_opt = self.pose.opt_nom_pulse;
        self.pose.commit_move(&act, via, tgt);
        let new_opt = self.pose.opt_nom_pulse;
        let move_sign = if new_opt > prev_opt {
            1
        } else if new_opt < prev_opt {
            -1
        } else {
            0
        };
        if move_sign != 0 && self.last_move_sign != 0 && move_sign != self.last_move_sign {
            self.stats.direction_reversals = self.stats.direction_reversals.saturating_add(1);
        }
        if move_sign != 0 {
            self.last_move_sign = move_sign;
        }
        self.stats.motor_moves = self.stats.motor_moves.saturating_add(1);
        self.stats.motor_active_ms += active_ms;
        self.stats.motor_energy_mj += energy_mj;

        let command = match via.filter(|&v| v != prev_cmd && v != tgt) {
            Some(via_pulse) => AfCommand::MoveVia {
                via_pulse,
                target_pulse: tgt,
                max_pps,
            },
            None => AfCommand::MoveTo {
                target_pulse: tgt,
                max_pps,
                flyby: self.state == AfcState::TrackingMotion
                    || self.state == AfcState::CoastingOccluded,
            },
        };
        self.build_output(
            command,
            self.pose.opt_z_um(0.0),
            lag_ms,
            rejected_occluder,
            relocked,
            (active_ms, energy_mj),
        )
    }

    fn hold_output(
        &self,
        lens_z_um: f64,
        lag_ms: f64,
        rejected_occluder: bool,
        relocked: bool,
    ) -> AfcStepOutput {
        self.build_output(
            AfCommand::Capture { frames: 1 },
            lens_z_um,
            lag_ms,
            rejected_occluder,
            relocked,
            (0.0, 0.0),
        )
    }

    fn build_output(
        &self,
        command: AfCommand,
        landing_lens_z_um: f64,
        lag_ms: f64,
        rejected_occluder: bool,
        relocked: bool,
        (move_active_ms, move_energy_mj): (f64, f64),
    ) -> AfcStepOutput {
        let r_crit = safe_critical_half_dof_um(&self.profile.lens, self.last_aperture_f);
        let r_std = safe_standard_half_dof_um(&self.profile.lens, self.last_aperture_f);
        if self.state == AfcState::Uninitialized {
            return AfcStepOutput {
                command,
                state: self.state,
                z_est_um: landing_lens_z_um,
                vz_est_um_s: 0.0,
                predicted_shutter_z_um: landing_lens_z_um,
                sigma_z_um: 0.0,
                predicted_sigma_um: 0.0,
                in_dof_confidence: 0.0,
                in_crit_dof_confidence: 0.0,
                is_in_focus: false,
                active_track_id: 0,
                coasted_ms: 0.0,
                rejected_occluder,
                relocked_after_occlusion: relocked,
                move_active_ms,
                move_energy_mj,
            };
        }
        let (pred_z, pred_sig) = self.predict_at_lead_ms(lag_ms);
        let err = (pred_z - landing_lens_z_um).abs();
        let lash_sd = self.pose.pose_lash_sigma_um(self.profile.actuator());
        let quant_sd = 0.29 * self.pose.um_per_step;
        let tot_sd = pred_sig.hypot(lash_sd).hypot(quant_sd).max(1.0);
        let keep = (1.0 - self.last_sec_peak_mass).clamp(0.0, 1.0);
        let p_std = if self.has_optical_lock {
            crate::bayes::gauss_band_prob(err, r_std, tot_sd) * keep
        } else {
            0.0
        };
        let p_crit = if self.has_optical_lock {
            crate::bayes::gauss_band_prob(err, r_crit, tot_sd) * keep
        } else {
            0.0
        };
        let in_focus = self.has_optical_lock
            && !matches!(
                self.state,
                AfcState::Uninitialized | AfcState::OcclusionExpired | AfcState::PanHold
            )
            && p_std >= 0.65;
        AfcStepOutput {
            command,
            state: self.state,
            z_est_um: self.z_um,
            vz_est_um_s: self.gated_lead_velocity(),
            predicted_shutter_z_um: pred_z,
            sigma_z_um: self.sigma_z_um(),
            predicted_sigma_um: pred_sig,
            in_dof_confidence: p_std.clamp(0.0, 1.0),
            in_crit_dof_confidence: p_crit.clamp(0.0, 1.0),
            is_in_focus: in_focus,
            active_track_id: self.active_track_id,
            coasted_ms: self.coasted_ms,
            rejected_occluder,
            relocked_after_occlusion: relocked,
            move_active_ms,
            move_energy_mj,
        }
    }

    fn sanitize_optical(&self, obs: AfcOpticalObs, bounds: (f64, f64)) -> Option<AfcOpticalObs> {
        if !obs.z_meas_um.is_finite()
            || !obs.sigma_um.is_finite()
            || obs.sigma_um <= 0.0
            || !obs.secondary_peak_mass.is_finite()
        {
            return None;
        }
        let sec = obs.secondary_peak_mass.clamp(0.0, 1.0);
        if sec > self.cfg.max_secondary_peak_mass {
            return None;
        }
        // Coarse size-only prior may only seed an uninitialized blind start; never perturbs an
        // active optical AF-C track.
        if !obs.has_optical_support && self.has_optical_lock {
            return None;
        }
        Some(AfcOpticalObs {
            z_meas_um: clamp_ordered(obs.z_meas_um, bounds.0, bounds.1),
            sigma_um: obs.sigma_um.clamp(1.0, 50_000.0),
            secondary_peak_mass: sec,
            has_optical_support: obs.has_optical_support,
            wide_bump: obs.wide_bump,
        })
    }

    #[inline]
    fn extension_bounds(&self, macro_mode: bool) -> (f64, f64) {
        snap_bounds(
            &self.profile,
            &self.pose,
            macro_mode,
            self.cfg.focus_limiter,
        )
    }

    fn resolve_shutter_lag_ms(&self, input_lag_ms: f64) -> f64 {
        if input_lag_ms.is_finite() && input_lag_ms >= 0.0 {
            return input_lag_ms.min(500.0);
        }
        if let Some(d) = self.cfg.default_shutter_lag_ms {
            return d.min(500.0);
        }
        let body_lag = self.profile.body.shutter_lag_ms();
        if body_lag.is_finite() && body_lag >= 0.0 {
            body_lag.min(500.0)
        } else {
            45.0
        }
    }

    fn sanitized_omega(&self, gyro_rad_s: [f64; 2]) -> f64 {
        if !self.profile.imu().present {
            return 0.0;
        }
        if !gyro_rad_s[0].is_finite() || !gyro_rad_s[1].is_finite() {
            return self.cfg.whip_pan_rad_s + 1.0;
        }
        clamp_ordered(gyro_rad_s[0], -100.0, 100.0).hypot(clamp_ordered(
            gyro_rad_s[1],
            -100.0,
            100.0,
        ))
    }
}

// =============================================================================
// Stage 4(b): Zero-Search-Lag Smart `FullPressSnapResolver`
// =============================================================================

/// Live tracked-subject snapshot evaluated by [`FullPressSnapResolver`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TrackedSnapEstimate {
    /// Tracked subject focus extension `z(t_obs)` (`µm`).
    pub z_um: f64,
    /// Tracked optical-extension velocity `dz/dt` (`µm / s`, `0.0` when stationary).
    pub vz_um_s: f64,
    /// Calibrated 1-sigma uncertainty of `z_um` (`µm`).
    pub sigma_z_um: f64,
    /// Calibrated 1-sigma uncertainty of `vz_um_s` (`µm / s`).
    pub sigma_vz_um_s: f64,
    /// Calibrated in-DoF confidence at `t_obs` (`[0.0, 1.0]`).
    pub in_dof_prob: f64,
    /// Unresolved secondary-peak posterior mass (`[0.0, 1.0]`).
    pub secondary_peak_mass: f64,
    /// Timestamp (`ms`) at which `(z_um, vz_um_s, sigma_z_um)` are already propagated (equals
    /// `last_optical_t_ms` on fresh single-frame reads, or the servo's latest predicted frame
    /// timestamp during brief optical dropout / occlusion coast so velocity lead is never applied
    /// twice).
    pub state_t_ms: f64,
    /// Timestamp (`ms`) of the most recent valid optical observation backing this track (used for
    /// staleness gating against `max_track_age_ms` / `max_occluded_snap_ms`).
    pub last_optical_t_ms: f64,
    /// Active Stage-2 tracker status.
    pub track_status: TrackStatus,
    /// Persistent Stage-2 track ID.
    pub track_id: u32,
    /// `true` iff backed by real optical measurements (`false` for size-only guess).
    pub has_optical_support: bool,
}

impl TrackedSnapEstimate {
    /// Constructs a [`TrackedSnapEstimate`] from a Stage-3 [`CooperativeFusionOutput`].
    pub const fn from_stage3_fusion(
        out: &CooperativeFusionOutput,
        timestamp_ms: f64,
        track_status: TrackStatus,
        track_id: u32,
    ) -> Self {
        Self {
            z_um: out.target_z_um,
            vz_um_s: 0.0,
            sigma_z_um: out.sigma_um,
            sigma_vz_um_s: 0.0,
            in_dof_prob: out.in_std_dof_prob,
            secondary_peak_mass: out.secondary_peak_mass,
            state_t_ms: timestamp_ms,
            last_optical_t_ms: timestamp_ms,
            track_status,
            track_id,
            has_optical_support: out.has_optical_support && out.has_estimate,
        }
    }
}

/// Configuration for [`FullPressSnapResolver`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FullPressSnapConfig {
    /// Minimum calibrated in-DoF probability at shutter opening to snap onto the live tracked
    /// subject (and confirm green `AfStatus::Locked`).
    pub min_in_dof_confidence: f64,
    /// Maximum staleness (`now_ms - last_optical_t_ms`, `ms`) of a tracked target before falling
    /// back to preset snap / hyperfocal.
    pub max_track_age_ms: f64,
    /// Maximum occlusion coast age (`ms`) still eligible for tracked snap if confidence holds.
    pub max_occluded_snap_ms: f64,
    /// Maximum secondary-peak posterior mass eligible for tracked snap.
    pub max_secondary_peak_mass: f64,
    /// Gyro whip-pan threshold (`rad/s`) forcing instant preset/hyperfocal snap fallback.
    pub whip_pan_rad_s: f64,
    /// Pitch-black EV ceiling below which an untracked/unverified scene reports explicit
    /// `UnfocusableSnapFallback` (`AfStatus::SnapFallback`, zero false green locks).
    pub unfocusable_ev_threshold: f64,
    /// Maximum modeled radial subject speed (`m/s`) for shutter-lag + slew lead projection.
    pub max_radial_speed_m_s: f64,
    /// Optional ambient temperature (`°C`) for cold-temperature velocity derating.
    pub ambient_temp_c: Option<f64>,
}

impl Default for FullPressSnapConfig {
    fn default() -> Self {
        Self::balanced()
    }
}

impl FullPressSnapConfig {
    pub const fn balanced() -> Self {
        Self {
            min_in_dof_confidence: 0.72,
            max_track_age_ms: 350.0,
            max_occluded_snap_ms: 180.0,
            max_secondary_peak_mass: 0.12,
            whip_pan_rad_s: 1.10,
            unfocusable_ev_threshold: -5.0,
            max_radial_speed_m_s: 3.2,
            ambient_temp_c: None,
        }
    }

    pub fn sanitized(mut self) -> Self {
        let fin = |v: f64, d: f64, lo: f64, hi: f64| -> f64 {
            if v.is_finite() {
                clamp_ordered(v, lo, hi)
            } else {
                clamp_ordered(d, lo, hi)
            }
        };
        self.min_in_dof_confidence = fin(self.min_in_dof_confidence, 0.72, 0.40, 0.999);
        self.max_track_age_ms = fin(self.max_track_age_ms, 350.0, 16.0, 5_000.0);
        self.max_occluded_snap_ms =
            fin(self.max_occluded_snap_ms, 180.0, 0.0, self.max_track_age_ms);
        self.max_secondary_peak_mass = fin(self.max_secondary_peak_mass, 0.12, 0.01, 0.40);
        self.whip_pan_rad_s = fin(self.whip_pan_rad_s, 1.10, 0.15, 20.0);
        self.unfocusable_ev_threshold = fin(self.unfocusable_ev_threshold, -5.0, -12.0, 2.0);
        self.max_radial_speed_m_s = fin(self.max_radial_speed_m_s, 3.2, 0.3, 25.0);
        if self.ambient_temp_c.is_some_and(|t| !t.is_finite()) {
            self.ambient_temp_c = None;
        }
        self
    }
}

/// Full-press smash request passed to [`FullPressSnapResolver::resolve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FullPressSnapInput {
    /// Full-press timestamp (`ms`).
    pub timestamp_ms: f64,
    /// Current open-loop commanded motor pulse.
    pub commanded_pulse: i32,
    /// Most recent motor drive direction.
    pub motor_dir: MotorDir,
    /// Shooting aperture f-number.
    pub aperture_f: f64,
    /// Shutter release lag (`ms`) between focus completion and exposure opening.
    pub shutter_release_lag_ms: f64,
    /// Photographer's preset snap distance in meters (`Some(d)` e.g. `1.5 / 2.0 / 2.5 / 5.0 m`),
    /// or `None` to use the profile's exact thin-lens hyperfocal distance.
    pub preset_snap_distance_m: Option<f64>,
    /// Optional live tracked + velocity-estimated subject.
    pub tracked: Option<TrackedSnapEstimate>,
    /// Scene exposure value (`EV100`).
    pub ev: f64,
    /// Explicit unfocusable-scene flag (e.g. pitch-black zero-SNR / lens cap / featureless wall).
    pub scene_unfocusable: bool,
    /// Gyro angular rates `[yaw, pitch]` (`rad/s`).
    pub gyro_rad_s: [f64; 2],
    /// Explicit whip-pan flag.
    pub whip_pan: bool,
    /// Macro mode flag.
    pub macro_mode: bool,
    /// Active software focus-range limiter.
    pub focus_limiter: FocusLimiter,
}

/// Selected target source for [`SnapResolution`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SnapDecisionKind {
    /// Confident fresh live track + velocity lead (`AfStatus::Locked`).
    TrackedSubject,
    /// Photographer's preset snap distance (`AfStatus::SnapFallback`).
    PresetSnap,
    /// Camera profile's optical hyperfocal distance (`AfStatus::SnapFallback`).
    HyperfocalSnap,
    /// Pitch-black / unfocusable honest snap fallback to preset or hyperfocal (`AfStatus::SnapFallback`,
    /// never false green confirmation).
    UnfocusableSnapFallback,
}

/// Reason a [`FullPressSnapResolver`] fell back instead of confirming a tracked subject.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SnapFallbackReason {
    /// No active optically-backed track available.
    NoActiveTrack,
    /// Calibrated shutter-opening in-DoF confidence fell below `min_in_dof_confidence`.
    LowConfidence,
    /// Track optical observation was older than `max_track_age_ms` (or occluded past cap).
    StaleTrack,
    /// Active gyro whip-pan invalidated tracked distance.
    WhipPan,
    /// Unresolved multi-peak phase ambiguity exceeded `max_secondary_peak_mass`.
    AmbiguousPeaks,
    /// Pitch-black or unfocusable scene triggered honest `SnapFallback`.
    UnfocusableScene,
}

/// Zero-search-lag single-move resolution returned by [`FullPressSnapResolver::resolve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnapResolution {
    /// Single-step terminal command (`AfCommand::MoveAndFinish` or `AfCommand::Finish` — zero
    /// intermediate search/capture frames).
    pub command: AfCommand,
    /// Terminal AF indicator status (`Locked` only on confident `TrackedSubject`; honest
    /// `SnapFallback` on all preset/hyperfocal/unfocusable fallbacks).
    pub status: AfStatus,
    /// Which target branch was chosen.
    pub kind: SnapDecisionKind,
    /// Diagnostic fallback reason (`None` when `kind == TrackedSubject`).
    pub fallback_reason: Option<SnapFallbackReason>,
    /// Chosen focus extension (`µm`).
    pub target_z_um: f64,
    /// Predicted nominal landing optical extension after quantization & backlash (`µm`).
    pub landing_z_um: f64,
    /// Calibrated in-DoF confidence at shutter opening (`[0.0, 1.0]`).
    pub in_dof_confidence: f64,
    /// Predicted actuator drive time (`ms`, `0.0` when already parked at target).
    pub drive_time_ms: f64,
    /// Predicted actuator electrical energy (`mJ`, SI).
    pub motor_energy_mj: f64,
}

/// Stage-4 `#![no_std]` zero-heap zero-search-lag Full-Press Snap resolver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FullPressSnapResolver {
    cfg: FullPressSnapConfig,
}

impl Default for FullPressSnapResolver {
    fn default() -> Self {
        Self::new(FullPressSnapConfig::balanced())
    }
}

impl FullPressSnapResolver {
    pub fn new(cfg: FullPressSnapConfig) -> Self {
        Self {
            cfg: cfg.sanitized(),
        }
    }

    #[inline]
    pub const fn config(&self) -> &FullPressSnapConfig {
        &self.cfg
    }

    /// Resolves a Full-Press Snap immediately (zero search frames) for `profile` and `inp`.
    pub fn resolve(&self, profile: &CameraProfile, inp: &FullPressSnapInput) -> SnapResolution {
        let mut pose = KpActuatorPose::from_profile(profile);
        self.resolve_with_pose(profile, &mut pose, inp)
    }

    pub(crate) fn resolve_with_pose(
        &self,
        profile: &CameraProfile,
        pose: &mut KpActuatorPose,
        inp: &FullPressSnapInput,
    ) -> SnapResolution {
        let act = *profile.actuator();
        pose.sync(&act, inp.commanded_pulse, inp.motor_dir);

        let n = safe_f_number(&profile.lens, inp.aperture_f);
        let r_std = safe_standard_half_dof_um(&profile.lens, n);
        let bounds = snap_bounds(profile, pose, inp.macro_mode, inp.focus_limiter);
        let max_pps = KpActuatorPose::max_slew_sps(&act, self.cfg.ambient_temp_c);
        let lag_ms = if inp.shutter_release_lag_ms.is_finite() && inp.shutter_release_lag_ms >= 0.0
        {
            inp.shutter_release_lag_ms.min(500.0)
        } else if profile.body.shutter_lag_ms().is_finite() && profile.body.shutter_lag_ms() >= 0.0
        {
            profile.body.shutter_lag_ms().min(500.0)
        } else {
            45.0
        };

        let pitch_black = inp.scene_unfocusable
            || (inp.ev.is_finite() && inp.ev <= self.cfg.unfocusable_ev_threshold);
        let whip = inp.whip_pan || self.is_gyro_whip(profile, inp.gyro_rad_s);

        match self.eval_tracked(
            profile,
            pose,
            inp,
            (r_std, lag_ms, max_pps),
            bounds,
            (whip, pitch_black),
        ) {
            Ok((z_lead, p_dof)) => self.emit_terminal(
                &act,
                pose,
                max_pps,
                z_lead,
                (AfStatus::Locked, SnapDecisionKind::TrackedSubject, None),
                p_dof,
            ),
            Err((reason, p_dof)) => {
                let (z_fb, fb_kind) = fallback_snap_target(
                    profile,
                    n,
                    inp.preset_snap_distance_m,
                    bounds,
                    pitch_black,
                );
                let final_reason = if pitch_black && reason == SnapFallbackReason::NoActiveTrack {
                    SnapFallbackReason::UnfocusableScene
                } else {
                    reason
                };
                self.emit_terminal(
                    &act,
                    pose,
                    max_pps,
                    z_fb,
                    (AfStatus::SnapFallback, fb_kind, Some(final_reason)),
                    p_dof,
                )
            }
        }
    }

    fn eval_tracked(
        &self,
        profile: &CameraProfile,
        pose: &KpActuatorPose,
        inp: &FullPressSnapInput,
        (r_std, lag_ms, max_pps): (f64, f64, u16),
        bounds: (f64, f64),
        (whip, pitch_black): (bool, bool),
    ) -> Result<(f64, f64), (SnapFallbackReason, f64)> {
        if pitch_black && inp.scene_unfocusable {
            return Err((SnapFallbackReason::UnfocusableScene, 0.0));
        }
        if whip {
            return Err((SnapFallbackReason::WhipPan, 0.0));
        }
        let Some(tr) = inp.tracked else {
            let r = if pitch_black {
                SnapFallbackReason::UnfocusableScene
            } else {
                SnapFallbackReason::NoActiveTrack
            };
            return Err((r, 0.0));
        };
        if pitch_black {
            return Err((SnapFallbackReason::UnfocusableScene, 0.0));
        }
        if !tr.has_optical_support
            || matches!(tr.track_status, TrackStatus::Searching | TrackStatus::Lost)
            || !tr.z_um.is_finite()
            || !tr.vz_um_s.is_finite()
            || !tr.sigma_z_um.is_finite()
            || tr.sigma_z_um <= 0.0
            || !tr.sigma_vz_um_s.is_finite()
            || tr.sigma_vz_um_s < 0.0
            || !tr.in_dof_prob.is_finite()
            || !tr.secondary_peak_mass.is_finite()
            || !tr.state_t_ms.is_finite()
            || !tr.last_optical_t_ms.is_finite()
            || !inp.timestamp_ms.is_finite()
        {
            return Err((SnapFallbackReason::NoActiveTrack, 0.0));
        }
        let sec = tr.secondary_peak_mass.clamp(0.0, 1.0);
        if sec > self.cfg.max_secondary_peak_mass {
            return Err((SnapFallbackReason::AmbiguousPeaks, 0.0));
        }
        let age_ms = inp.timestamp_ms - tr.last_optical_t_ms;
        let state_age_ms = inp.timestamp_ms - tr.state_t_ms;
        let state_vs_opt_ms = tr.state_t_ms - tr.last_optical_t_ms;
        let age_cap = if tr.track_status == TrackStatus::CoastingOccluded {
            self.cfg.max_occluded_snap_ms
        } else {
            self.cfg.max_track_age_ms
        };
        if !age_ms.is_finite()
            || age_ms < -1e-6
            || age_ms > age_cap
            || !state_age_ms.is_finite()
            || state_age_ms < -1e-6
            || !state_vs_opt_ms.is_finite()
            || state_vs_opt_ms < -1e-6
        {
            return Err((SnapFallbackReason::StaleTrack, 0.0));
        }
        // `(z_um, sigma_z_um)` are already propagated to `state_t_ms`; advance only across the
        // remaining `state_age_clean + drive_ms + shutter_release_lag_ms` (never double-leading!).
        let state_age_clean = state_age_ms.max(0.0);

        // One-step coupled lead: predict across `state_age_ms + drive_ms + shutter_release_lag_ms`
        // so a moving subject is sharp at the exact instant the shutter opens after the snap slew!
        let act = profile.actuator();
        let (z0, _, _) = predict_extension_with_lead(
            &profile.lens,
            tr.z_um,
            tr.vz_um_s,
            (state_age_clean + lag_ms) * 1e-3,
            self.cfg.max_radial_speed_m_s,
            bounds,
        );
        let (via0, tgt0) = pose.plan_move_to_z(act, z0, true, 0.0);
        let (drive0_ms, _) = pose.move_time_and_energy_mj(act, via0, tgt0, max_pps);
        let total_lead_s = ((state_age_clean + lag_ms + drive0_ms) * 1e-3).min(2.0);
        let (z_lead, jv, _) = predict_extension_with_lead(
            &profile.lens,
            tr.z_um,
            tr.vz_um_s,
            total_lead_s,
            self.cfg.max_radial_speed_m_s,
            bounds,
        );

        let quant_sd = 0.29 * pose.um_per_step;
        let vel_sd = tr.sigma_vz_um_s * jv;
        // Modest diffusive staleness growth across unpropagated `state_age_clean` only.
        let stale_sd = 0.12 * r_std * (state_age_clean * 1e-3).sqrt();
        let tot_sd = tr
            .sigma_z_um
            .hypot(vel_sd)
            .hypot(quant_sd)
            .hypot(stale_sd)
            .max(1.0);
        let geom_prob = gauss_central_prob(r_std / tot_sd) * (1.0 - sec);
        let cal_prob = geom_prob.min(tr.in_dof_prob.clamp(0.0, 1.0) * (1.0 - 0.5 * sec));
        let p_dof = cal_prob.clamp(0.0, 1.0);
        if p_dof >= self.cfg.min_in_dof_confidence {
            Ok((z_lead, p_dof))
        } else {
            Err((SnapFallbackReason::LowConfidence, p_dof))
        }
    }

    fn emit_terminal(
        &self,
        act: &crate::profile::ActuatorSpec,
        pose: &mut KpActuatorPose,
        max_pps: u16,
        target_z_um: f64,
        (status, kind, fallback_reason): (AfStatus, SnapDecisionKind, Option<SnapFallbackReason>),
        in_dof_confidence: f64,
    ) -> SnapResolution {
        let prev_cmd = pose.last_cmd_pulse;
        let (via, tgt) = pose.plan_move_to_z(act, target_z_um, true, 0.0);
        let clean_via = via.filter(|&v| v != prev_cmd && v != tgt);
        let no_move = tgt == prev_cmd && clean_via.is_none();
        let (drive_ms, energy_mj, command) = if no_move {
            (0.0, 0.0, AfCommand::Finish(status))
        } else {
            let (ms, mj) = pose.move_time_and_energy_mj(act, clean_via, tgt, max_pps);
            pose.commit_move(act, clean_via, tgt);
            (
                ms,
                mj,
                AfCommand::MoveAndFinish {
                    via_pulse: clean_via,
                    target_pulse: tgt,
                    max_pps,
                    status,
                },
            )
        };
        SnapResolution {
            command,
            status,
            kind,
            fallback_reason,
            target_z_um,
            landing_z_um: pose.opt_z_um(0.0),
            in_dof_confidence,
            drive_time_ms: drive_ms,
            motor_energy_mj: energy_mj,
        }
    }

    fn is_gyro_whip(&self, profile: &CameraProfile, gyro_rad_s: [f64; 2]) -> bool {
        if !profile.imu().present {
            return false;
        }
        if !gyro_rad_s[0].is_finite() || !gyro_rad_s[1].is_finite() {
            return true;
        }
        let om = clamp_ordered(gyro_rad_s[0], -100.0, 100.0).hypot(clamp_ordered(
            gyro_rad_s[1],
            -100.0,
            100.0,
        ));
        om > self.cfg.whip_pan_rad_s
    }
}

fn fallback_snap_target(
    profile: &CameraProfile,
    f_number: f64,
    preset_snap_m: Option<f64>,
    bounds: (f64, f64),
    pitch_black: bool,
) -> (f64, SnapDecisionKind) {
    if let Some(d_m) = preset_snap_m.filter(|d| d.is_finite() && *d > 0.0) {
        let min_d = if profile.lens.min_focus_distance_mm.is_finite()
            && profile.lens.min_focus_distance_mm > 0.0
        {
            profile.lens.min_focus_distance_m()
        } else {
            0.1
        };
        let z = clamp_ordered(
            safe_extension_um(&profile.lens, d_m.max(min_d)),
            bounds.0,
            bounds.1,
        );
        let kind = if pitch_black {
            SnapDecisionKind::UnfocusableSnapFallback
        } else {
            SnapDecisionKind::PresetSnap
        };
        return (z, kind);
    }
    // Reuse `PreS1ParkMode::Hyperfocal` directly (zero duplicate hyperfocal math).
    let stroke = (bounds.1 - bounds.0).max(1.0);
    let z_hyp = PreS1ParkMode::Hyperfocal
        .prior_for_lens(&profile.lens, f_number, bounds.1.max(stroke))
        .map_or(bounds.0, |p| p.z_hyperfocal_um);
    let kind = if pitch_black {
        SnapDecisionKind::UnfocusableSnapFallback
    } else {
        SnapDecisionKind::HyperfocalSnap
    };
    (clamp_ordered(z_hyp, bounds.0, bounds.1), kind)
}

fn snap_bounds(
    profile: &CameraProfile,
    pose: &KpActuatorPose,
    macro_mode: bool,
    limiter: FocusLimiter,
) -> (f64, f64) {
    let (_, p_max) = crate::bayes::ordered_pos_bounds(profile.actuator());
    let max_act_z = ((f64::from(p_max) - f64::from(pose.inf_pulse)) * pose.um_per_step).max(1.0);
    if macro_mode {
        return (
            0.0,
            safe_macro_stroke_um(&profile.lens).min(max_act_z).max(1.0),
        );
    }
    let safe_lim = match limiter {
        FocusLimiter::CustomNearM(m) if !m.is_finite() || m <= 0.0 => FocusLimiter::Full,
        other => other,
    };
    if profile.lens.min_focus_distance_mm.is_finite()
        && profile.lens.focal_length_mm.is_finite()
        && profile.lens.min_focus_distance_mm > profile.lens.focal_length_mm
    {
        let (lo, hi) = safe_lim.bounds_um(profile, false);
        if lo.is_finite() && hi.is_finite() && hi >= lo {
            return (lo.max(0.0), hi.min(max_act_z).max(lo.max(0.0) + 1.0));
        }
    }
    (
        0.0,
        safe_normal_stroke_um(&profile.lens).min(max_act_z).max(1.0),
    )
}
