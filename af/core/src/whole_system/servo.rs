//! Stage 4 — Camera-agnostic `#![no_std]` zero-heap wobble-free Continuous AF
//! ([`ContinuousAfServo`]) and zero-search-lag [`FullPressSnapResolver`], sharing the exact same
//! [`KpActuatorPose`] travel-bound, cold-derated slew, one-way backlash, and SI-mJ actuation
//! primitives as [`crate::BayesAfController`].

#![forbid(unsafe_code)]

use crate::bayes::{
    gauss_central_prob, lorentz_peak_um, student_t4_central_prob, KpActuatorPose, PreS1ParkMode,
};
#[cfg(not(feature = "std"))]
use crate::math::FloatExt;
use crate::math::{exp_f64, ln_f64};
use crate::profile::{CameraProfile, LensSpec};
use crate::types::{
    AfCommand, AfStatus, CdafSample, FocusLimiter, MotorDir, NOMINAL_CDAF_SIGMA_HI_UM,
    NOMINAL_CDAF_SIGMA_LO_UM,
};
use serde::{Deserialize, Serialize};

use super::fusion::{
    CooperativeFusionOutput, FusionSource, MaskedCdafNode, MaskedContrastReduction,
};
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
    ///
    /// Rejects uncorroborated noise-floor [`FusionSource::MaskedDfd`] cues, and marks unverified
    /// [`FusionSource::BorrowedInnerPhase`] and slope-only [`FusionSource::MaskedDfd`] estimates
    /// with `has_optical_support = false` so they can guide an initial blind slew without ever
    /// asserting false green `is_in_focus` before local contrast or direct phase confirms lock.
    pub fn from_fusion(out: &CooperativeFusionOutput) -> Option<Self> {
        if !out.has_estimate
            || out.needs_disambig_probe
            || !out.target_z_um.is_finite()
            || !out.sigma_um.is_finite()
            || out.sigma_um <= 0.0
        {
            return None;
        }
        if out.source == FusionSource::MaskedDfd && !out.has_optical_support {
            return None;
        }
        let verified_support = match out.source {
            FusionSource::MaskedDfd => false,
            FusionSource::BorrowedInnerPhase => out.has_optical_support && out.lock_permitted,
            _ => out.has_optical_support,
        };
        Some(Self {
            z_meas_um: out.target_z_um,
            sigma_um: out.sigma_um,
            secondary_peak_mass: out.secondary_peak_mass,
            has_optical_support: verified_support,
            wide_bump: out.damped_huge_defocus,
        })
    }
}

/// Per-frame contrast and multi-peak disambiguation cue for phase-blind [`ContinuousAfServo`]
/// acquisition and hold (0% phase-detect bodies, phase-blind outer corners, 1D horizontal blinds,
/// and periodic-stripe multi-peak probes; `#![no_std]`, zero heap).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AfcContrastObs {
    /// High-band focus value (`>= 0`).
    pub fv_hi: f64,
    /// Low-band (wider capture basin) focus value (`>= 0`).
    pub fv_lo: f64,
    /// Estimated high-band baseline noise floor (`>= 0`).
    pub noise_floor_hi: f64,
    /// Estimated low-band baseline noise floor (`>= 0`).
    pub noise_floor_lo: f64,
    /// Kish effective number of averaged spatial cells (`>= 1.0`).
    pub effective_cells: f64,
    /// Optional 1-step multi-peak disambiguation probe extension (`µm`, from
    /// [`CooperativeFusionOutput::command_z_um`] when `needs_disambig_probe` is `true`).
    pub disambig_probe_z_um: Option<f64>,
}

impl AfcContrastObs {
    /// Constructs a single-band contrast observation `(fv, noise_floor)`.
    #[inline]
    #[must_use]
    pub const fn single_band(fv: f64, noise_floor: f64) -> Self {
        Self {
            fv_hi: fv,
            fv_lo: fv,
            noise_floor_hi: noise_floor,
            noise_floor_lo: noise_floor,
            effective_cells: 1.0,
            disambig_probe_z_um: None,
        }
    }

    /// Constructs a dual-band contrast observation `(fv_hi, fv_lo, noise_floor_hi, noise_floor_lo)`.
    #[inline]
    #[must_use]
    pub const fn dual_band(
        fv_hi: f64,
        fv_lo: f64,
        noise_floor_hi: f64,
        noise_floor_lo: f64,
    ) -> Self {
        Self {
            fv_hi,
            fv_lo,
            noise_floor_hi,
            noise_floor_lo,
            effective_cells: 1.0,
            disambig_probe_z_um: None,
        }
    }

    /// Builds an AF-C contrast observation from a standard ROI [`CdafSample`].
    #[inline]
    #[must_use]
    pub const fn from_cdaf(sample: &CdafSample) -> Self {
        let nf_lo = match sample.detail {
            Some(ref d) => d.noise_floor_lo_est,
            None => sample.noise_floor_est,
        };
        Self::dual_band(sample.fv_hi, sample.fv_lo, sample.noise_floor_est, nf_lo)
    }

    /// Builds an AF-C contrast observation from a Stage-3 [`MaskedContrastReduction`].
    #[inline]
    #[must_use]
    pub fn from_masked(red: &MaskedContrastReduction) -> Option<Self> {
        if !red.valid {
            return None;
        }
        Some(Self {
            fv_hi: red.fv_hi,
            fv_lo: red.fv_lo,
            noise_floor_hi: red.noise_floor_hi,
            noise_floor_lo: red.noise_floor_lo,
            effective_cells: if red.effective_cells.is_finite() {
                red.effective_cells.max(1.0)
            } else {
                1.0
            },
            disambig_probe_z_um: None,
        })
    }

    /// Extracts the contrast and/or multi-peak disambiguation probe channel from a Stage-3
    /// [`CooperativeFusionOutput`].
    #[must_use]
    pub fn from_fusion(out: &CooperativeFusionOutput) -> Option<Self> {
        let probe = (out.needs_disambig_probe && out.has_estimate && out.command_z_um.is_finite())
            .then_some(out.command_z_um);
        match (Self::from_masked(&out.contrast), probe) {
            (Some(mut c), Some(pz)) => {
                c.disambig_probe_z_um = Some(pz);
                Some(c)
            }
            (Some(c), None) => Some(c),
            (None, Some(pz)) => Some(Self {
                fv_hi: 0.0,
                fv_lo: 0.0,
                noise_floor_hi: 0.0,
                noise_floor_lo: 0.0,
                effective_cells: 0.0,
                disambig_probe_z_um: Some(pz),
            }),
            (None, None) => None,
        }
    }
}

const MAX_AFC_CDAF_NODES: usize = 12;

/// Number of `100 ms` buckets covering `[t - 2100 ms, t]` so the partial head bucket plus the 20
/// preceding full buckets strictly upper-bound any trailing `2,000 ms` winding thermal window.
const THERMAL_BUCKETS: usize = 21;
const THERMAL_BUCKET_MS: f64 = 100.0;
/// Active motor-drive budget (`75%` of a `2,000 ms` winding thermal window), keeping sustained
/// 240 Hz CDAF and cold-derated `-5 °C` slews comfortably below the `80–85%` thermal ceiling.
const THERMAL_BUDGET_MS: f64 = 1_500.0;
/// Maximum uninterrupted single-command drive duration (`ms`) before chunking a very long
/// cold-derated slew so the rolling thermal governor can insert a cooling pause mid-stroke.
const MAX_SINGLE_SLEW_MS: f64 = 1_100.0;

#[derive(Debug, Clone, Copy, PartialEq)]
struct ThermalDutyRing {
    buckets: [f32; THERMAL_BUCKETS],
    cur_dt_ms: f32,
    pending_ms: f32,
    prev_pulse: i32,
    prev_dir: MotorDir,
    head: u8,
    has_prev: bool,
}

impl ThermalDutyRing {
    const fn new() -> Self {
        Self {
            buckets: [0.0; THERMAL_BUCKETS],
            cur_dt_ms: 0.0,
            pending_ms: 0.0,
            prev_pulse: 0,
            prev_dir: MotorDir::Near,
            head: 0,
            has_prev: false,
        }
    }

    fn observe_frame(
        &mut self,
        raw_dt_ms: f64,
        pulse: i32,
        dir: MotorDir,
        max_pps: u16,
        rev_overhead_ms: f64,
    ) {
        if !self.has_prev {
            self.prev_pulse = pulse;
            self.prev_dir = dir;
            self.has_prev = true;
            return;
        }
        let dp = pulse.abs_diff(self.prev_pulse);
        let dir_changed = dir != self.prev_dir;
        self.prev_pulse = pulse;
        self.prev_dir = dir;

        if !raw_dt_ms.is_finite() || raw_dt_ms <= 0.0 {
            return;
        }
        let window_ms = (THERMAL_BUCKETS as f64) * THERMAL_BUCKET_MS;
        let active_ms = if dp > 0 || dir_changed {
            let rate_per_ms = f64::from(max_pps.max(1)) * 1e-3;
            let rev = if dir_changed && rev_overhead_ms.is_finite() {
                rev_overhead_ms.max(0.0)
            } else {
                0.0
            };
            let obs_ms = (f64::from(dp) / rate_per_ms + rev).min(raw_dt_ms);
            let pend = f64::from(self.pending_ms).min(raw_dt_ms);
            self.pending_ms = (f64::from(self.pending_ms) - raw_dt_ms).max(0.0) as f32;
            obs_ms.max(pend)
        } else {
            self.pending_ms = 0.0;
            0.0
        };

        if raw_dt_ms >= window_ms {
            self.buckets = [0.0; THERMAL_BUCKETS];
            self.cur_dt_ms = 0.0;
            self.head = 0;
            let tail = active_ms.min(window_ms);
            if tail > 0.0 {
                self.advance_span(tail, 1.0);
            }
            return;
        }
        let rate = (active_ms / raw_dt_ms).clamp(0.0, 1.0);
        self.advance_span(raw_dt_ms, rate);
    }

    fn advance_span(&mut self, dt_ms: f64, rate: f64) {
        let mut rem = dt_ms;
        while rem > 1e-6 {
            let room = THERMAL_BUCKET_MS - f64::from(self.cur_dt_ms);
            if room <= 1e-4 {
                self.head = (self.head + 1) % (THERMAL_BUCKETS as u8);
                self.buckets[usize::from(self.head)] = 0.0;
                self.cur_dt_ms = 0.0;
                continue;
            }
            let take = rem.min(room);
            self.buckets[usize::from(self.head)] += (take * rate) as f32;
            self.cur_dt_ms += take as f32;
            rem -= take;
        }
    }

    fn record_scheduled(&mut self, est_travel_ms: f64) {
        if est_travel_ms.is_finite() && est_travel_ms > 0.0 {
            self.pending_ms = est_travel_ms.min(10_000.0) as f32;
        } else {
            self.pending_ms = 0.0;
        }
    }

    fn total_ms(&self) -> f64 {
        let mut s = 0.0_f64;
        for &b in &self.buckets {
            s += f64::from(b);
        }
        s
    }

    fn would_exceed(&self, est_travel_ms: f64) -> bool {
        if !est_travel_ms.is_finite() || est_travel_ms <= 0.0 {
            return false;
        }
        let mut rem = est_travel_ms.min(THERMAL_BUDGET_MS - 50.0);
        let mut sum = self.total_ms();
        if sum + rem <= THERMAL_BUDGET_MS {
            return false;
        }
        let mut room = (THERMAL_BUCKET_MS - f64::from(self.cur_dt_ms)).max(0.0);
        let mut oldest = (usize::from(self.head) + 1) % THERMAL_BUCKETS;
        while rem > 1e-6 {
            if room <= 1e-6 {
                sum = (sum - f64::from(self.buckets[oldest])).max(0.0);
                oldest = (oldest + 1) % THERMAL_BUCKETS;
                room = THERMAL_BUCKET_MS;
                continue;
            }
            let take = rem.min(room);
            sum += take;
            if sum > THERMAL_BUDGET_MS {
                return true;
            }
            room -= take;
            rem -= take;
        }
        false
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum CdafServoMode {
    #[default]
    Idle,
    /// Executing a bounded contrast-bracket / 2-frame DfD acquisition or slow-motion re-probe.
    Acquiring,
    /// Dead-still contrast hold on a verified 3-point peak (zero stationary dither/wobble).
    LockedHold,
    /// Dead-still honest hold on a verified flat zero-texture region (`is_in_focus == false`).
    FlatHold,
    /// Dead-still honest hold after exhausting the bounded probe budget on an above-floor but
    /// flat/non-unimodal contrast field (`is_in_focus == false`; wakes only on a genuine scene
    /// contrast shift, valid phase support, `track_id` switch, or `reset()`).
    ExhaustedHold,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct CdafServoTracker {
    mode: CdafServoMode,
    nodes: [MaskedCdafNode; MAX_AFC_CDAF_NODES],
    len: usize,
    prev_sample: Option<MaskedCdafNode>,
    scan_dir: i8,
    last_track_dir: i8,
    start_z_um: f64,
    flat_probes: u8,
    acq_probes: u8,
    reprobing: bool,
    settled_adopted: bool,
    lock_z_um: f64,
    lock_sig_hi: f64,
    lock_eff_sd_hi: f64,
    drop_streak: u8,
    wake_streak: u8,
}

impl CdafServoTracker {
    const fn new() -> Self {
        Self {
            mode: CdafServoMode::Idle,
            nodes: [MaskedCdafNode {
                z_um: 0.0,
                sig_hi: 0.0,
                sd_hi: 0.0,
                nf_hi: 0.0,
                sig_lo: 0.0,
                sd_lo: 0.0,
                nf_lo: 0.0,
            }; MAX_AFC_CDAF_NODES],
            len: 0,
            prev_sample: None,
            scan_dir: 0,
            last_track_dir: 1,
            start_z_um: 0.0,
            flat_probes: 0,
            acq_probes: 0,
            reprobing: false,
            settled_adopted: false,
            lock_z_um: 0.0,
            lock_sig_hi: 0.0,
            lock_eff_sd_hi: 1.0,
            drop_streak: 0,
            wake_streak: 0,
        }
    }

    fn clear(&mut self) {
        let keep_dir = if self.last_track_dir != 0 {
            self.last_track_dir
        } else {
            1
        };
        *self = Self::new();
        self.last_track_dir = keep_dir;
    }

    fn sanitize_node(z_um: f64, obs: AfcContrastObs) -> Option<MaskedCdafNode> {
        if !z_um.is_finite()
            || !obs.effective_cells.is_finite()
            || obs.effective_cells <= 0.0
            || !obs.fv_hi.is_finite()
            || !obs.fv_lo.is_finite()
            || !obs.noise_floor_hi.is_finite()
            || !obs.noise_floor_lo.is_finite()
            || obs.fv_hi > 1e12
            || obs.fv_lo > 1e12
        {
            return None;
        }
        let fh = obs.fv_hi.max(0.0);
        let fl = obs.fv_lo.max(0.0);
        let nf_hi = obs.noise_floor_hi.clamp(0.0, 1e12);
        let nf_lo = obs.noise_floor_lo.clamp(0.0, 1e12);
        let sig_hi = (fh - nf_hi).max(0.0);
        let sig_lo = (fl - nf_lo).max(0.0);
        let inv_n = 1.0 / obs.effective_cells.clamp(1.0, 1024.0).sqrt();
        let sd_hi = ((0.35 * nf_hi + 0.035 * sig_hi) * inv_n).max(1e-6);
        let sd_lo = ((0.35 * nf_lo + 0.030 * sig_lo) * inv_n).max(1e-6);
        Some(MaskedCdafNode {
            z_um,
            sig_hi,
            sd_hi,
            nf_hi,
            sig_lo,
            sd_lo,
            nf_lo,
        })
    }

    fn record(&mut self, nd: MaskedCdafNode, merge_um: f64) {
        for slot in &mut self.nodes[..self.len] {
            if (slot.z_um - nd.z_um).abs() <= merge_um {
                slot.z_um = 0.5 * (slot.z_um + nd.z_um);
                slot.sig_hi = 0.5 * (slot.sig_hi + nd.sig_hi);
                slot.sd_hi = 0.5 * slot.sd_hi.hypot(nd.sd_hi);
                slot.nf_hi = 0.5 * (slot.nf_hi + nd.nf_hi);
                slot.sig_lo = 0.5 * (slot.sig_lo + nd.sig_lo);
                slot.sd_lo = 0.5 * slot.sd_lo.hypot(nd.sd_lo);
                slot.nf_lo = 0.5 * (slot.nf_lo + nd.nf_lo);
                return;
            }
        }
        if self.len < MAX_AFC_CDAF_NODES {
            self.nodes[self.len] = nd;
            self.len += 1;
        } else {
            // Keep the two outermost explored endpoints (`0` and `len - 1`) pinned so the
            // sampled span `[nodes[0], nodes[len - 1]]` never shrinks inward and re-probes
            // already-visited stops in a ping-pong loop.
            let mut worst = 1usize;
            for i in 2..(self.len - 1) {
                if self.nodes[i].sig_hi < self.nodes[worst].sig_hi {
                    worst = i;
                }
            }
            self.nodes[worst] = nd;
        }
        let mut i = 1usize;
        while i < self.len {
            let key = self.nodes[i];
            let mut j = i;
            while j > 0 && self.nodes[j - 1].z_um > key.z_um {
                self.nodes[j] = self.nodes[j - 1];
                j -= 1;
            }
            self.nodes[j] = key;
            i += 1;
        }
    }

    fn any_real_signal(&self) -> bool {
        self.nodes[..self.len].iter().any(|nd| nd.has_real_signal())
    }

    /// Returns either `Ok((z_pk, sigma_pk, peak_sig_hi, peak_eff_sd_hi))` when a tight bracketed
    /// (or optical-stop monotone) peak is verified, or `Err(Some(z_refine))` when an interior
    /// peak has a wide shoulder that needs one tighter probe before locking.
    fn evaluate_peak(
        &self,
        r_crit: f64,
        ups: f64,
        bounds: (f64, f64),
    ) -> Result<(f64, f64, f64, f64), Option<f64>> {
        if self.len < 3 {
            return Err(None);
        }
        let mut best_i = 0usize;
        for i in 1..self.len {
            if self.nodes[i].sig_hi > self.nodes[best_i].sig_hi {
                best_i = i;
            }
        }
        let mid = self.nodes[best_i];
        let mid_eff = mid.eff_sd_hi();
        if mid.sig_hi < 4.8 * mid_eff || (mid.nf_hi > 0.0 && mid.sig_hi < 4.8 * mid.nf_hi) {
            return Err(None);
        }
        let stride = (1.85 * r_crit).max(2.2 * ups);
        let max_shoulder = (3.4 * r_crit).max(5.0 * ups);

        // Boundary monotone peak pinned against `z_min` or `z_max` (e.g. infinity / close stop).
        if best_i == 0 && (mid.z_um - bounds.0) <= 0.9 * ups {
            let r1 = self.nodes[1];
            let r2 = self.nodes[2];
            let d1 = (mid.sig_hi - r1.sig_hi) / mid_eff.hypot(r1.eff_sd_hi());
            let d02 = (mid.sig_hi - r2.sig_hi) / mid_eff.hypot(r2.eff_sd_hi());
            let d2 = (r1.sig_hi - r2.sig_hi) / r1.eff_sd_hi().hypot(r2.eff_sd_hi());
            if (r1.z_um - mid.z_um) > max_shoulder && d1 >= 2.0 {
                return Err(Some(clamp_ordered(mid.z_um + stride, bounds.0, bounds.1)));
            }
            if d1 >= 2.1 && d02 >= 2.1 && d2 >= -1.0 {
                let sig = (0.45 * r_crit).max(0.8 * ups).max(1.5);
                return Ok((mid.z_um, sig, mid.sig_hi, mid_eff));
            }
            return Err(None);
        }
        if best_i + 1 == self.len && (bounds.1 - mid.z_um) <= 0.9 * ups {
            let l1 = self.nodes[best_i - 1];
            let l2 = self.nodes[best_i - 2];
            let d1 = (mid.sig_hi - l1.sig_hi) / mid_eff.hypot(l1.eff_sd_hi());
            let d02 = (mid.sig_hi - l2.sig_hi) / mid_eff.hypot(l2.eff_sd_hi());
            let d2 = (l1.sig_hi - l2.sig_hi) / l1.eff_sd_hi().hypot(l2.eff_sd_hi());
            if (mid.z_um - l1.z_um) > max_shoulder && d1 >= 2.0 {
                return Err(Some(clamp_ordered(mid.z_um - stride, bounds.0, bounds.1)));
            }
            if d1 >= 2.1 && d02 >= 2.1 && d2 >= -1.0 {
                let sig = (0.45 * r_crit).max(0.8 * ups).max(1.5);
                return Ok((mid.z_um, sig, mid.sig_hi, mid_eff));
            }
            return Err(None);
        }
        if best_i == 0 || best_i + 1 >= self.len {
            return Err(None);
        }

        let drop_snr = |other: MaskedCdafNode| -> f64 {
            (mid.sig_hi - other.sig_hi) / mid_eff.hypot(other.eff_sd_hi())
        };
        let pair_ok =
            |dl: f64, dr: f64| (dl >= 1.9 && dr >= 1.9) || (dl.min(dr) >= 1.1 && dl.max(dr) >= 3.2);

        let adj_left = self.nodes[best_i - 1];
        let adj_right = self.nodes[best_i + 1];
        let adj_dl = drop_snr(adj_left);
        let adj_dr = drop_snr(adj_right);

        // Two adjacent samples can straddle a true crest symmetrically (`adj_dl` or `adj_dr` small)
        // even after the next sample outward has dropped steeply. Search outward within a bounded
        // local window for the nearest confirmed shoulder on each side.
        let (left, right, fit_left, fit_right) = if pair_ok(adj_dl, adj_dr) {
            (adj_left, adj_right, adj_left, adj_right)
        } else if mid.sig_lo > 0.0 && mid.sig_hi < 0.35 * mid.sig_lo {
            // Still riding a blurred outer tail (`sig_hi << sig_lo`): keep probing instead of
            // widening shoulders across a shallow background/noise ripple.
            return Err(None);
        } else {
            let max_outer = (3.0 * max_shoulder).max(4.0 * stride);
            let mut li = best_i - 1;
            let mut best_dl = adj_dl;
            if best_dl < 1.9 {
                for i in (0..(best_i - 1)).rev() {
                    let cand = self.nodes[i];
                    if (mid.z_um - cand.z_um).abs() > max_outer {
                        break;
                    }
                    let d = drop_snr(cand);
                    if d > best_dl {
                        best_dl = d;
                        li = i;
                    }
                    if d >= 1.9 {
                        break;
                    }
                }
            }
            let mut ri = best_i + 1;
            let mut best_dr = adj_dr;
            if best_dr < 1.9 {
                for (i, &cand) in self
                    .nodes
                    .iter()
                    .enumerate()
                    .take(self.len)
                    .skip(best_i + 2)
                {
                    if (cand.z_um - mid.z_um).abs() > max_outer {
                        break;
                    }
                    let d = drop_snr(cand);
                    if d > best_dr {
                        best_dr = d;
                        ri = i;
                    }
                    if d >= 1.9 {
                        break;
                    }
                }
            }
            // Require strict bilateral prominence (>= 1.9 sigma on BOTH sides) when widening past
            // the immediate neighbors so a minor 1.1-sigma noise dip on a long rising slope paired
            // with a distant low tail never triggers a premature lock.
            if best_dl < 1.9 || best_dr < 1.9 {
                return Err(None);
            }
            let l_nd = self.nodes[li];
            let r_nd = self.nodes[ri];
            // Fit on the closest crest triplet when at least one adjacent arm gives strong
            // curvature SNR (exact midpoint on symmetric straddles); else use confirmed shoulders.
            if adj_dl.max(adj_dr) >= 1.9 {
                (l_nd, r_nd, adj_left, adj_right)
            } else {
                (l_nd, r_nd, l_nd, r_nd)
            }
        };

        // Refine only when an *adjacent* unsampled gap exceeds `max_shoulder` so we never
        // re-probe an already-sampled intermediate crest node.
        let span_l = (mid.z_um - adj_left.z_um).abs();
        let span_r = (adj_right.z_um - mid.z_um).abs();
        if span_l > max_shoulder && span_l >= span_r {
            return Err(Some(clamp_ordered(
                mid.z_um - stride.min(0.5 * span_l),
                bounds.0,
                bounds.1,
            )));
        }
        if span_r > max_shoulder {
            return Err(Some(clamp_ordered(
                mid.z_um + stride.min(0.5 * span_r),
                bounds.0,
                bounds.1,
            )));
        }
        let floor = mid.sd_hi.max(1e-6);
        let z_pk_raw = lorentz_peak_um(
            fit_left.z_um,
            fit_left.sig_hi + floor,
            mid.z_um,
            mid.sig_hi + floor,
            fit_right.z_um,
            fit_right.sig_hi + floor,
            0.0,
        );
        let z_pk = clamp_ordered(
            clamp_ordered(z_pk_raw, left.z_um, right.z_um),
            bounds.0,
            bounds.1,
        );
        let half_span = 0.5 * (fit_right.z_um - fit_left.z_um).abs();
        let stat_prom = ((mid.sig_hi - left.sig_hi) / mid.sd_hi.hypot(left.sd_hi).max(1e-6))
            .min((mid.sig_hi - right.sig_hi) / mid.sd_hi.hypot(right.sd_hi).max(1e-6))
            .clamp(1.5, 30.0);
        let sig_pk = (half_span / (1.5 * stat_prom))
            .hypot(0.14 * half_span)
            .max(0.22 * r_crit)
            .max(1.5);
        Ok((z_pk, sig_pk, mid.sig_hi, mid_eff))
    }

    /// Two-frame Gaussian DfD estimate from `(a, b)` when real above-floor contrast slope exists.
    fn two_frame_dfd(
        a: MaskedCdafNode,
        b: MaskedCdafNode,
        aperture_f: f64,
        bounds: (f64, f64),
    ) -> Option<(f64, i8)> {
        let step = b.z_um - a.z_um;
        if step.abs() < 4.0 {
            return None;
        }
        let ap_scale = (aperture_f / 2.8).clamp(0.4, 8.0);
        let w_hi = (1.35 * NOMINAL_CDAF_SIGMA_HI_UM * ap_scale).max(18.0);
        let w_lo = (NOMINAL_CDAF_SIGMA_LO_UM * ap_scale).max(48.0);
        let mid = 0.5 * (a.z_um + b.z_um);
        let try_band =
            |s1: f64, f1: f64, nf1: f64, s2: f64, f2: f64, nf2: f64, w: f64| -> Option<(f64, i8)> {
                if s1 <= 0.0 || s2 <= 0.0 {
                    return None;
                }
                let s_max = s1.max(s2);
                let f_max = if s2 >= s1 { f2 } else { f1 };
                let nf_max = nf1.max(nf2);
                if s_max < 4.6 * f_max || (nf_max > 0.0 && s_max < 4.6 * nf_max) {
                    return None;
                }
                let d_snr = (s2 - s1) / f1.hypot(f2).max(1e-6);
                if d_snr.abs() < 2.2 {
                    return None;
                }
                let lr = ln_f64((s2 / s1).clamp(1e-4, 1e4));
                let cap = (4.0 * w).min(bounds.1 - bounds.0).max(40.0);
                let off = clamp_ordered(lr * (w * w) / step, -cap, cap);
                let dir = if (d_snr > 0.0 && step > 0.0) || (d_snr < 0.0 && step < 0.0) {
                    1
                } else {
                    -1
                };
                Some((clamp_ordered(mid + off, bounds.0, bounds.1), dir))
            };
        try_band(
            a.sig_hi,
            a.eff_sd_hi(),
            a.nf_hi,
            b.sig_hi,
            b.eff_sd_hi(),
            b.nf_hi,
            w_hi,
        )
        .or_else(|| {
            try_band(
                a.sig_lo,
                a.eff_sd_lo(),
                a.nf_lo,
                b.sig_lo,
                b.eff_sd_lo(),
                b.nf_lo,
                w_lo,
            )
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
    /// Consecutive `TrackingMotion` frames requesting a reversal across a backlash deadzone.
    rev_streak: u8,
    /// Timestamp (`ms`) of the most recent servo direction reversal (breaks backlash limit cycles).
    last_rev_t_ms: Option<f64>,
    /// Final target pulse of an in-flight canonical `MoveVia` pullback-and-seat move.
    pending_via_target: Option<i32>,
    /// Phase-blind contrast-bracket / 2-frame DfD / multi-peak-probe state (zero heap; idle when
    /// `optical` is `Some` or no `AfcContrastObs` is supplied).
    cdaf: CdafServoTracker,
    /// Fixed-size rolling `2.0 s` actuator winding thermal-duty governor (zero heap).
    thermal: ThermalDutyRing,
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
            rev_streak: 0,
            last_rev_t_ms: None,
            pending_via_target: None,
            cdaf: CdafServoTracker::new(),
            thermal: ThermalDutyRing::new(),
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
        self.step_with_contrast(inp, None)
    }

    /// Processes one causal AF-C frame paired with a Stage-3 [`CooperativeFusionOutput`],
    /// seamlessly using direct/verified optical estimates when available and falling back to
    /// bounded multi-peak disambiguation probe, 2-frame DfD, or 3-point contrast bracketing (and
    /// dead-still flat-wall hold) when direct phase is absent or ambiguous.
    pub fn step_with_fusion(
        &mut self,
        inp: &AfcFrameInput,
        fusion: &CooperativeFusionOutput,
    ) -> AfcStepOutput {
        let mut merged = *inp;
        if merged.optical.is_none() {
            merged.optical = AfcOpticalObs::from_fusion(fusion);
        }
        self.step_with_contrast(&merged, AfcContrastObs::from_fusion(fusion))
    }

    /// Processes one causal AF-C frame with an optional phase-blind [`AfcContrastObs`] channel.
    ///
    /// When `inp.optical` supplies a valid phase/optical observation, runs the exact Student-t
    /// Kalman phase servo. When `inp.optical` is `None` (0% phase-detect bodies, phase-blind outer
    /// corners, 1D horizontal blinds, or ambiguous multi-peak stripes) and `contrast` is `Some`,
    /// acquires cleanly via 2-frame DfD + 3-point Lorentzian contrast bracketing (or 1-step
    /// multi-peak probe), holds dead-still with zero wobble once locked or on flat zero-texture
    /// regions, and re-acquires smoothly when a sustained contrast drop signals target motion.
    pub fn step_with_contrast(
        &mut self,
        inp: &AfcFrameInput,
        contrast: Option<AfcContrastObs>,
    ) -> AfcStepOutput {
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

        let (raw_dt_ms, dt_ms) = match self.last_t_ms {
            Some(prev) if inp.timestamp_ms >= prev => {
                let raw = inp.timestamp_ms - prev;
                (raw, raw.min(1_000.0))
            }
            Some(_) => return self.hold_output(cur_lens_z, lag_ms, false, false),
            None => (0.0, 0.0),
        };
        self.last_t_ms = Some(inp.timestamp_ms);
        let max_pps_now = KpActuatorPose::max_slew_sps(&act, self.cfg.ambient_temp_c);
        let rev_ms_now = if act.requires_anti_backlash() {
            act.ramp_ms() * 0.5
        } else {
            0.0
        };
        let had_prev_obs = self.thermal.has_prev;
        let prev_obs_pulse = self.thermal.prev_pulse;
        let prev_obs_dir = self.thermal.prev_dir;
        let moved_since_prev = had_prev_obs
            && (inp.commanded_pulse != prev_obs_pulse || inp.motor_dir != prev_obs_dir);
        let flank_flipped =
            had_prev_obs && act.requires_anti_backlash() && inp.motor_dir != prev_obs_dir;
        if let Some(vt) = self.pending_via_target {
            if (inp.commanded_pulse == vt && inp.motor_dir == MotorDir::Near) || !moved_since_prev {
                self.pending_via_target = None;
            }
        }
        self.thermal.observe_frame(
            raw_dt_ms,
            inp.commanded_pulse,
            inp.motor_dir,
            max_pps_now,
            rev_ms_now,
        );
        // Crossing a backlash deadzone shifts nominal-vs-actual optical pose by per-unit backlash
        // drift; absorb that step into position variance instead of spawning a spurious velocity.
        if flank_flipped && self.state != AfcState::Uninitialized {
            let lash_sd =
                0.26 * f64::from(act.nominal_backlash_steps_i32().max(0)) * self.pose.um_per_step;
            let max_pzz = (2.0 * (bounds.1 - bounds.0).clamp(500.0, 1e7)).powi(2);
            self.p_zz = (self.p_zz + lash_sd * lash_sd).min(max_pzz);
            self.p_zv *= 0.20;
            self.innov_streak = 0;
            self.innov_sign = 0;
            self.rev_streak = 0;
        }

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
            self.rev_streak = 0;
            self.pending_via_target = None;
            self.cdaf.clear();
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
        let switched_track = (self.state != AfcState::Uninitialized
            || self.cdaf.mode != CdafServoMode::Idle)
            && inp.track_id != 0
            && inp.track_id != self.active_track_id
            && matches!(
                inp.track_status,
                TrackStatus::Locked | TrackStatus::Reframed
            );

        // Sanitize incoming optical measurement (block ambiguous multi-peak jumps).
        let clean_opt = inp.optical.and_then(|o| self.sanitize_optical(o, bounds));

        if switched_track {
            self.cdaf.clear();
            self.pending_via_target = None;
            self.rev_streak = 0;
            self.last_rev_t_ms = None;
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
            // Switched track ID without valid phase optics yet: drop the old track's `(z, P)` state
            // and acquire via contrast/probe if supplied (else wait cleanly in `Uninitialized`).
            self.active_track_id = inp.track_id;
            self.vz_um_s = 0.0;
            self.p_zv = 0.0;
            self.coasted_ms = 0.0;
            self.post_coast_guard = 0;
            self.has_optical_lock = false;
            self.last_optical_t_ms = None;
            self.state = AfcState::Uninitialized;
            if let Some(cobs) = contrast.filter(|_| inp.track_status != TrackStatus::Lost) {
                return self.step_cdaf_channel(
                    cobs,
                    (inp.timestamp_ms, inp.track_id, cur_lens_z),
                    (n, r_crit, r_std, lag_ms),
                    bounds,
                    false,
                );
            }
            return self.hold_output(cur_lens_z, lag_ms, false, false);
        }

        // 5. Phase-blind contrast / 2-frame DfD / multi-peak disambiguation probe path when direct
        //    phase `clean_opt` is `None` (or unverified while CDAF is already active) and
        //    `contrast` is supplied (A7). During active `TrackingMotion` with a fresh phase lock,
        //    allow a brief 1–2 frame (`<= 60 ms`) velocity-preserving Kalman coast before dropping
        //    into stationary contrast hold.
        let has_verified_opt = clean_opt.is_some_and(|o| o.has_optical_support);
        if clean_opt.is_none() || (!has_verified_opt && self.cdaf.mode != CdafServoMode::Idle) {
            let brief_motion_dropout = self.cdaf.mode == CdafServoMode::Idle
                && self.has_optical_lock
                && self.state == AfcState::TrackingMotion
                && !same_track_exit
                && self
                    .last_optical_t_ms
                    .is_some_and(|lt| (inp.timestamp_ms - lt) <= 60.0);
            if let Some(cobs) =
                contrast.filter(|_| inp.track_status != TrackStatus::Lost && !brief_motion_dropout)
            {
                if same_track_exit {
                    self.coasted_ms = 0.0;
                    self.post_coast_guard = 0;
                    self.stats.occlusion_relocks = self.stats.occlusion_relocks.saturating_add(1);
                    self.state = if self.was_moving_pre_coast {
                        AfcState::TrackingMotion
                    } else {
                        AfcState::StationaryHold
                    };
                }
                return self.step_cdaf_channel(
                    cobs,
                    (inp.timestamp_ms, inp.track_id, cur_lens_z),
                    (n, r_crit, r_std, lag_ms),
                    bounds,
                    same_track_exit,
                );
            }
        }

        // 6. First-frame (or post-switch / post-pan) phase/optical initialization.
        if matches!(self.state, AfcState::Uninitialized | AfcState::PanHold)
            || !self.has_optical_lock
        {
            let Some(o) = clean_opt else {
                return self.hold_output(cur_lens_z, lag_ms, false, false);
            };
            if o.has_optical_support {
                self.cdaf.clear();
            } else if let Some(cobs) = contrast.filter(|_| inp.track_status != TrackStatus::Lost) {
                // Once local contrast acquisition/hold has started (or the blind first jump has
                // already landed near `o.z_meas_um`), stay on the contrast channel so a persistent
                // unverified prior (e.g. `SizeBackup` or uncorroborated `BorrowedInnerPhase`)
                // never yanks the lens back to `o.z_meas_um` between probes or breaks flat hold.
                let landed_at_prior = self.state == AfcState::Acquiring
                    && (o.z_meas_um - cur_lens_z).abs()
                        <= (1.2 * r_crit).max(1.8 * self.pose.um_per_step);
                if self.cdaf.mode != CdafServoMode::Idle || landed_at_prior {
                    return self.step_cdaf_channel(
                        cobs,
                        (inp.timestamp_ms, inp.track_id, cur_lens_z),
                        (n, r_crit, r_std, lag_ms),
                        bounds,
                        false,
                    );
                }
                // Record the pre-jump pose once so post-arrival `two_frame_dfd` and 3-point
                // bracketing keep an uncorrupted baseline without double-recording on arrival.
                if let Some(nd) = CdafServoTracker::sanitize_node(cur_lens_z, cobs) {
                    let merge = (0.45 * r_crit).max(1.2 * self.pose.um_per_step);
                    self.cdaf.record(nd, merge);
                    self.cdaf.prev_sample = Some(nd);
                }
            }
            self.init_from_obs(o, inp.timestamp_ms, inp.track_id, cur_lens_z, r_crit, r_std);
            return self.plan_servo_command(
                cur_lens_z,
                (r_crit, r_std),
                lag_ms,
                bounds,
                (o.wide_bump, false, false),
            );
        }

        if clean_opt.is_some_and(|o| o.has_optical_support) {
            self.cdaf.clear();
        }

        // 7. Kalman time-update (with physical close-range acceleration + adaptive maneuver boost).
        //    While a canonical `MoveVia` pullback is still executing its `Far` leg (or finishing its
        //    `Near` seat), hold off on re-issuing moves and avoid assimilating transient `Far`-leg
        //    backlash-drift offsets unless the target moved far away.
        let via_in_flight = self.pending_via_target.is_some();
        if via_in_flight && inp.motor_dir == MotorDir::Far && !was_coasting && !was_expired {
            let big_jump = clean_opt.is_some_and(|o| {
                let lash_um =
                    f64::from(act.nominal_backlash_steps_i32().max(0)) * self.pose.um_per_step;
                (o.z_meas_um - self.hold_anchor_z_um).abs() > (2.5 * r_std).max(0.6 * lash_um)
            });
            if !big_jump {
                self.break_streak = 0;
                return self.hold_output(cur_lens_z, lag_ms, false, false);
            }
            self.pending_via_target = None;
        }
        if dt_ms > 0.0 {
            self.kalman_predict(dt_ms * 1e-3, r_crit, r_std, bounds);
        }

        // 8. Heavy-tailed Student-t Kalman measurement update.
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
        if self.pending_via_target.is_some()
            && (self.z_um - self.hold_anchor_z_um).abs() <= 2.0 * r_std
        {
            self.break_streak = 0;
            return self.hold_output(cur_lens_z, lag_ms, rejected_residual, relocked);
        }
        self.update_motion_regime(cur_lens_z, r_crit, r_std, lag_ms);
        self.plan_servo_command(
            cur_lens_z,
            (r_crit, r_std),
            lag_ms,
            bounds,
            (wide_bump, rejected_residual, relocked),
        )
    }

    /// Phase-blind contrast-bracket / 2-frame DfD / multi-peak disambiguation servo step (A7).
    fn step_cdaf_channel(
        &mut self,
        cobs: AfcContrastObs,
        (t_ms, track_id, cur_z): (f64, u32, f64),
        (aperture_f, r_crit, r_std, lag_ms): (f64, f64, f64, f64),
        bounds: (f64, f64),
        relocked: bool,
    ) -> AfcStepOutput {
        let ups = self.pose.um_per_step.max(0.1);
        let merge_um = (0.45 * r_crit).max(1.2 * ups);
        let node_opt = CdafServoTracker::sanitize_node(cur_z, cobs);

        // 1. Explicit 1-step multi-peak disambiguation probe (periodic stripes / 2-peak phase).
        if let Some(pz) = cobs.disambig_probe_z_um.filter(|v| v.is_finite()) {
            let tgt = clamp_ordered(pz, bounds.0, bounds.1);
            if let Some(nd) = node_opt {
                self.cdaf.record(nd, merge_um);
                self.cdaf.prev_sample = Some(nd);
            }
            if track_id != 0 {
                self.active_track_id = track_id;
            }
            self.cdaf.mode = CdafServoMode::Acquiring;
            self.state = AfcState::Acquiring;
            self.z_um = tgt;
            self.vz_um_s = 0.0;
            self.p_zv = 0.0;
            self.p_zz = (3.0 * r_std.max(25.0)).powi(2);
            self.has_optical_lock = false;
            let acq_db = (0.55 * r_crit).max(0.85 * ups);
            if (tgt - cur_z).abs() >= acq_db {
                return self.emit_move_output(tgt, false, lag_ms, false, relocked);
            }
            if node_opt.is_none() {
                return self.hold_output(cur_z, lag_ms, false, relocked);
            }
        }

        let Some(nd) = node_opt else {
            return self.hold_output(cur_z, lag_ms, false, relocked);
        };

        // If transitioning from a prior phase lock (`cdaf.mode == Idle && self.has_optical_lock`)
        // into a phase-blind region (e.g. reframe into outer 37%), seed `LockedHold` at the current
        // locked plane when texture is sharp so a stationary reframe makes 0 unnecessary probes!
        if self.cdaf.mode == CdafServoMode::Idle && self.has_optical_lock && nd.has_real_signal() {
            self.cdaf.mode = CdafServoMode::LockedHold;
            self.cdaf.settled_adopted = true;
            self.cdaf.lock_z_um = cur_z;
            self.cdaf.lock_sig_hi = nd.sig_hi;
            self.cdaf.lock_eff_sd_hi = nd.eff_sd_hi();
            self.cdaf.drop_streak = 0;
            self.state = AfcState::StationaryHold;
            self.hold_anchor_z_um = cur_z;
            self.vz_um_s = 0.0;
            self.p_zv = 0.0;
            self.last_optical_t_ms = Some(t_ms);
            self.stats.stationary_suppressed = self.stats.stationary_suppressed.saturating_add(1);
            return self.hold_output(cur_z, lag_ms, false, relocked);
        }

        // 2. Flat zero-texture hold: stay 100% dead-still (`is_in_focus == false`) until genuine
        //    above-noise-floor scene texture enters the ROI for 2 consecutive frames.
        if self.cdaf.mode == CdafServoMode::FlatHold {
            if nd.has_real_signal() {
                self.cdaf.wake_streak = self.cdaf.wake_streak.saturating_add(1);
                if self.cdaf.wake_streak >= 2 {
                    self.cdaf.clear();
                } else {
                    return self.hold_output(cur_z, lag_ms, false, relocked);
                }
            } else {
                self.cdaf.wake_streak = 0;
                return self.hold_output(cur_z, lag_ms, false, relocked);
            }
        }

        // 2b. Exhausted above-floor hold (z-invariant / non-unimodal contrast): stay dead-still
        //     (`is_in_focus == false`, zero re-wake hunting) unless stationary scene contrast
        //     shifts substantially for 3 consecutive frames (or on track switch / phase / reset).
        if self.cdaf.mode == CdafServoMode::ExhaustedHold {
            let comb_sd = self.cdaf.lock_eff_sd_hi.hypot(nd.eff_sd_hi());
            let delta = (nd.sig_hi - self.cdaf.lock_sig_hi).abs();
            let scene_shifted =
                delta >= (0.35 * self.cdaf.lock_sig_hi.max(1e-6)).max(4.5 * comb_sd);
            if scene_shifted && nd.has_real_signal() {
                self.cdaf.wake_streak = self.cdaf.wake_streak.saturating_add(1);
                if self.cdaf.wake_streak >= 3 {
                    self.cdaf.clear();
                } else {
                    return self.hold_output(cur_z, lag_ms, false, relocked);
                }
            } else {
                self.cdaf.wake_streak = 0;
                return self.hold_output(cur_z, lag_ms, false, relocked);
            }
        }

        // 3. Stationary contrast-locked hold: 0 dither / 0 wobble moves while contrast stays
        //    stable; initiate a calm directional re-probe only on sustained contrast loss (target
        //    drifted out of DoF).
        if self.cdaf.mode == CdafServoMode::LockedHold {
            let cur_eff = nd.eff_sd_hi();
            // Adopt post-move interpolated crest at most once on first settled arrival so
            // subsequent shot-noise highs cannot ratchet `lock_sig_hi` upward.
            if !self.cdaf.settled_adopted && (cur_z - self.cdaf.lock_z_um).abs() <= 1.2 * ups {
                self.cdaf.settled_adopted = true;
                if nd.sig_hi > self.cdaf.lock_sig_hi && nd.sig_hi <= 1.12 * self.cdaf.lock_sig_hi {
                    self.cdaf.lock_sig_hi = 0.5 * (self.cdaf.lock_sig_hi + nd.sig_hi);
                    self.cdaf.lock_eff_sd_hi = cur_eff;
                }
            }
            let comb_sd = self.cdaf.lock_eff_sd_hi.hypot(cur_eff);
            let dropped = nd.sig_hi < 0.74 * self.cdaf.lock_sig_hi
                && (self.cdaf.lock_sig_hi - nd.sig_hi) >= 3.0 * comb_sd;
            if !dropped {
                self.cdaf.drop_streak = 0;
                self.vz_um_s = 0.0;
                self.p_zv = 0.0;
                self.state = AfcState::StationaryHold;
                self.last_optical_t_ms = Some(t_ms);
                self.stats.stationary_suppressed =
                    self.stats.stationary_suppressed.saturating_add(1);
                return self.hold_output(cur_z, lag_ms, false, relocked);
            }
            self.cdaf.drop_streak = self.cdaf.drop_streak.saturating_add(1);
            let req_drop = self.cfg.stationary_break_frames.max(3);
            if self.cdaf.drop_streak < req_drop {
                self.stats.stationary_suppressed =
                    self.stats.stationary_suppressed.saturating_add(1);
                return self.hold_output(cur_z, lag_ms, false, relocked);
            }
            // Sustained contrast drop confirmed -> drop stale lock confidence and begin calm
            // directional re-probe from `cur_z` (preserving `prev_lock_z` for direction memory).
            let prev_lock_z = self.cdaf.lock_z_um;
            let probe_dir = if self.cdaf.last_track_dir != 0 {
                self.cdaf.last_track_dir
            } else {
                1
            };
            self.cdaf.clear();
            self.cdaf.mode = CdafServoMode::Acquiring;
            self.cdaf.reprobing = true;
            self.cdaf.lock_z_um = prev_lock_z;
            self.cdaf.scan_dir = probe_dir;
            self.cdaf.start_z_um = cur_z;
            self.has_optical_lock = false;
            self.vz_um_s = 0.0;
            self.p_zv = 0.0;
            self.p_zz = (3.0 * r_std.max(25.0)).powi(2);
        }

        // 4. Active phase-blind acquisition (or slow-motion re-probe): ingest node, test 3-point
        //    Lorentzian peak lock, else advance via 2-frame DfD / monotonic bracket / flat-check.
        if self.cdaf.mode == CdafServoMode::Idle {
            self.cdaf.mode = CdafServoMode::Acquiring;
            self.cdaf.start_z_um = cur_z;
            self.cdaf.flat_probes = 0;
            // Choose monotonic initial direction: toward infinity/street when starting past
            // near-street (`> 140 µm`), else Near, avoiding initial boundary reversal.
            let near_room = bounds.1 - cur_z;
            let far_room = cur_z - bounds.0;
            self.cdaf.scan_dir = if cur_z > bounds.0 + 140.0 && far_room >= 2.5 * r_crit {
                -1
            } else if near_room >= 2.5 * r_crit {
                1
            } else {
                -1
            };
        }
        if track_id != 0 {
            self.active_track_id = track_id;
        }

        let prev_opt = self.cdaf.prev_sample;
        self.cdaf.record(nd, merge_um);
        if prev_opt.is_none_or(|p| (nd.z_um - p.z_um).abs() >= merge_um) {
            self.cdaf.prev_sample = Some(nd);
        }

        // 4a. Check whether a strict 3-point (or optical-stop monotone) peak is now verified.
        match self.cdaf.evaluate_peak(r_crit, ups, bounds) {
            Ok((z_pk, sig_pk, pk_sig, pk_eff)) => {
                let seat = z_pk < cur_z;
                let act = *self.profile.actuator();
                let (_, full_tgt) = self.pose.plan_move_to_z(&act, z_pk, seat, 0.0);
                let (clean_via, planned_tgt, _, est_ms) = self.plan_thermal_move(z_pk, seat);
                if (planned_tgt != self.pose.last_cmd_pulse || clean_via.is_some())
                    && self.thermal.would_exceed(est_ms)
                {
                    return self.hold_output(cur_z, lag_ms, false, relocked);
                }
                if planned_tgt != full_tgt {
                    // Stay in `Acquiring` when a very long cold-derated return slew is chunked
                    // so `LockedHold` only latches once the final leg reaches `z_pk`.
                    self.state = AfcState::Acquiring;
                    self.z_um = z_pk;
                    self.has_optical_lock = false;
                    return self.emit_move_output(z_pk, seat, lag_ms, false, relocked);
                }
                let prev_lock_z = self.cdaf.lock_z_um;
                let was_reprobe = self.cdaf.reprobing;
                if was_reprobe && (z_pk - prev_lock_z).abs() > 0.5 * r_crit {
                    self.cdaf.last_track_dir = if z_pk >= prev_lock_z { 1 } else { -1 };
                } else if (z_pk - self.cdaf.start_z_um).abs() > 0.5 * r_crit {
                    self.cdaf.last_track_dir = if z_pk >= self.cdaf.start_z_um { 1 } else { -1 };
                }
                self.cdaf.mode = CdafServoMode::LockedHold;
                self.cdaf.reprobing = false;
                self.cdaf.acq_probes = 0;
                self.cdaf.settled_adopted = (z_pk - cur_z).abs() < 0.85 * ups;
                self.cdaf.lock_z_um = z_pk;
                self.cdaf.lock_sig_hi = pk_sig;
                self.cdaf.lock_eff_sd_hi = pk_eff;
                self.cdaf.drop_streak = 0;

                // Commit crisp verified contrast lock directly into `StationaryHold` (0 wobble).
                self.z_um = z_pk;
                self.vz_um_s = 0.0;
                self.p_zz = (sig_pk * sig_pk).max(1.0);
                self.p_zv = 0.0;
                let v0_sd = (2.4 * r_std).max(90.0);
                self.p_vv = v0_sd * v0_sd;
                self.meas_sigma_ema = sig_pk;
                self.last_sec_peak_mass = 0.0;
                self.last_optical_t_ms = Some(t_ms);
                self.has_optical_lock = true;
                self.obs_count = self.obs_count.saturating_add(1);
                self.break_streak = 0;
                self.break_sign = 0;
                self.state = AfcState::StationaryHold;

                let out = self.emit_move_output(z_pk, seat, lag_ms, false, relocked);
                self.hold_anchor_z_um = self.pose.opt_z_um(0.0);
                return out;
            }
            Err(Some(z_refine))
                if (z_refine - cur_z).abs() >= 0.85 * ups && self.cdaf.acq_probes < 28 =>
            {
                if !self.thermal_allows_move(z_refine, false) {
                    return self.hold_output(cur_z, lag_ms, false, relocked);
                }
                self.cdaf.acq_probes = self.cdaf.acq_probes.saturating_add(1);
                self.state = AfcState::Acquiring;
                self.z_um = z_refine;
                self.has_optical_lock = false;
                self.p_zz = self.p_zz.max((3.0 * r_std.max(25.0)).powi(2));
                return self.emit_move_output(z_refine, false, lag_ms, false, relocked);
            }
            Err(_) => {}
        }

        // 4b. No real above-floor contrast seen yet: distinguish a genuinely flat wall/sky from an
        //     out-of-basin target via a minimal monotonic probe, then latch `FlatHold` dead-still.
        let stride = if self.cdaf.reprobing {
            (1.75 * r_crit).max(2.2 * ups)
        } else {
            (2.05 * r_crit).max(2.5 * ups)
        };
        if !self.cdaf.any_real_signal() {
            self.cdaf.flat_probes = self.cdaf.flat_probes.saturating_add(1);
            let deep_macro_start = self.cdaf.start_z_um > bounds.0 + 520.0;
            let max_flat_probes: u8 = if deep_macro_start { 5 } else { 3 };
            if self.cdaf.flat_probes >= max_flat_probes {
                self.cdaf.mode = CdafServoMode::FlatHold;
                self.cdaf.reprobing = false;
                self.cdaf.wake_streak = 0;
                self.has_optical_lock = false;
                self.vz_um_s = 0.0;
                self.p_zv = 0.0;
                self.state = AfcState::Uninitialized;
                return self.hold_output(cur_z, lag_ms, false, relocked);
            }
            let dir_f = f64::from(if self.cdaf.scan_dir >= 0 { 1 } else { -1 });
            let next_z = if self.cdaf.flat_probes == 1 {
                clamp_ordered(cur_z + dir_f * stride, bounds.0, bounds.1)
            } else if deep_macro_start && dir_f < 0.0 {
                // Fast monotonic Far sentinel hops from deep macro (`1800 -> 820 -> 340 -> 110 µm`)
                // capture street-to-infinity targets in 3 frames with 0 reversals.
                let hop = (bounds.0 + 0.44 * (cur_z - bounds.0))
                    .min(cur_z - 2.5 * stride)
                    .max(bounds.0 + 60.0_f64.min(0.25 * (bounds.1 - bounds.0)));
                clamp_ordered(hop, bounds.0, bounds.1)
            } else {
                // Single bounded medium probe (`~3.8 * r_crit`) in the same direction (0 reversal).
                clamp_ordered(
                    cur_z + dir_f * (3.8 * r_crit).max(3.5 * ups),
                    bounds.0,
                    bounds.1,
                )
            };
            if (next_z - cur_z).abs() < 0.85 * ups {
                self.cdaf.mode = CdafServoMode::FlatHold;
                self.cdaf.reprobing = false;
                self.cdaf.wake_streak = 0;
                self.has_optical_lock = false;
                self.vz_um_s = 0.0;
                self.p_zv = 0.0;
                self.state = AfcState::Uninitialized;
                return self.hold_output(cur_z, lag_ms, false, relocked);
            }
            self.state = AfcState::Acquiring;
            self.z_um = next_z;
            self.has_optical_lock = false;
            self.p_zz = self.p_zz.max((3.0 * r_std.max(25.0)).powi(2));
            return self.emit_move_output(next_z, false, lag_ms, false, relocked);
        }

        // 4c. Real optical contrast present: use 2-frame DfD direction & distance inside basin,
        //     closing a clean 3-point bracket around the highest-contrast pose (bounded to `<= 28`
        //     probes so pathological/non-unimodal contrast fields always halt cleanly).
        self.cdaf.flat_probes = 0;
        let next_z = if self.cdaf.acq_probes >= 28 {
            cur_z
        } else {
            self.next_cdaf_acq_target(nd, prev_opt, aperture_f, stride, ups, bounds)
        };
        if (next_z - cur_z).abs() < 0.85 * ups {
            // Exhausted probe budget on an above-floor contrast field without a valid peak ->
            // latch `ExhaustedHold` dead-still (never re-waking into an infinite sweep).
            self.cdaf.mode = CdafServoMode::ExhaustedHold;
            self.cdaf.reprobing = false;
            self.cdaf.wake_streak = 0;
            self.cdaf.lock_sig_hi = nd.sig_hi;
            self.cdaf.lock_eff_sd_hi = nd.eff_sd_hi();
            self.has_optical_lock = false;
            self.vz_um_s = 0.0;
            self.p_zv = 0.0;
            self.state = AfcState::Uninitialized;
            return self.hold_output(cur_z, lag_ms, false, relocked);
        }
        if !self.thermal_allows_move(next_z, false) {
            return self.hold_output(cur_z, lag_ms, false, relocked);
        }
        self.cdaf.acq_probes = self.cdaf.acq_probes.saturating_add(1);
        self.state = AfcState::Acquiring;
        self.z_um = next_z;
        self.has_optical_lock = false;
        self.p_zz = self.p_zz.max((3.0 * r_std.max(25.0)).powi(2));
        self.emit_move_output(next_z, false, lag_ms, false, relocked)
    }

    fn next_cdaf_acq_target(
        &mut self,
        cur: MaskedCdafNode,
        prev_opt: Option<MaskedCdafNode>,
        aperture_f: f64,
        stride: f64,
        ups: f64,
        bounds: (f64, f64),
    ) -> f64 {
        let cur_z = cur.z_um;
        let len = self.cdaf.len;
        let dir_f = f64::from(if self.cdaf.scan_dir >= 0 { 1 } else { -1 });
        if len <= 1 {
            let fwd = cur_z + dir_f * stride;
            if fwd >= bounds.0 && fwd <= bounds.1 {
                return fwd;
            }
            self.cdaf.scan_dir = -self.cdaf.scan_dir;
            return clamp_ordered(cur_z - dir_f * stride, bounds.0, bounds.1);
        }

        // Locate highest high-band pose (with low-band fallback while riding the wide outer tail).
        let (mut best_hi, mut best_lo) = (0usize, 0usize);
        for i in 1..len {
            if self.cdaf.nodes[i].sig_hi > self.cdaf.nodes[best_hi].sig_hi {
                best_hi = i;
            }
            if self.cdaf.nodes[i].sig_lo > self.cdaf.nodes[best_lo].sig_lo {
                best_lo = i;
            }
        }
        let hi_node = self.cdaf.nodes[best_hi];
        // Stay on the wide, smooth low-band capture basin while riding the far `1/dz^2` Lorentzian
        // tail (`sig_hi << sig_lo`), switching to tight high-band bracketing once inside the crest.
        let hi_active = hi_node.sig_hi >= 4.6 * hi_node.eff_sd_hi()
            && (hi_node.nf_hi <= 0.0 || hi_node.sig_hi >= 4.5 * hi_node.nf_hi)
            && (hi_node.sig_lo <= 0.0
                || hi_node.sig_hi >= 0.35 * hi_node.sig_lo
                || (hi_node.nf_hi > 0.0 && hi_node.sig_hi >= 14.0 * hi_node.nf_hi));
        let best_i = if hi_active { best_hi } else { best_lo };
        let best = self.cdaf.nodes[best_i];

        // When the highest node sits on the boundary, let 2-frame DfD accelerate long basin climbs
        // (e.g. `160 -> 26.8 µm` or `297 -> 150 µm`) in 1 damped move instead of many tiny ticks.
        let dfd_hint = prev_opt
            .filter(|p| (cur.z_um - p.z_um).abs() >= 0.5 * stride)
            .and_then(|p| CdafServoTracker::two_frame_dfd(p, cur, aperture_f, bounds));

        if best_i == 0 && best.z_um > bounds.0 + 0.85 * ups {
            self.cdaf.scan_dir = -1;
            if let Some((z_dfd, -1)) = dfd_hint {
                let jump = best.z_um - (0.85 * (best.z_um - z_dfd)).max(stride);
                if best.z_um - z_dfd > 1.6 * stride && !self.cdaf.reprobing {
                    return clamp_ordered(jump, bounds.0, bounds.1);
                }
            }
            let step = if hi_active { stride } else { 2.2 * stride };
            return clamp_ordered(best.z_um - step, bounds.0, bounds.1);
        }
        if best_i + 1 == len && best.z_um < bounds.1 - 0.85 * ups {
            self.cdaf.scan_dir = 1;
            if let Some((z_dfd, 1)) = dfd_hint {
                let jump = best.z_um + (0.85 * (z_dfd - best.z_um)).max(stride);
                if z_dfd - best.z_um > 1.6 * stride && !self.cdaf.reprobing {
                    return clamp_ordered(jump, bounds.0, bounds.1);
                }
            }
            let step = if hi_active { stride } else { 2.2 * stride };
            return clamp_ordered(best.z_um + step, bounds.0, bounds.1);
        }

        // Highest is pinned at a bound (`best_i == 0` at `z_min` or `best_i == len - 1` at `z_max`)
        // or interior with shallow shoulders: widen once or insert the needed neighbor.
        if best_i == 0 {
            let next_right = self.cdaf.nodes[len - 1].z_um + stride;
            return if len < 5 && next_right <= bounds.1 {
                next_right
            } else {
                cur_z
            };
        }
        if best_i + 1 == len {
            let next_left = self.cdaf.nodes[0].z_um - stride;
            return if len < 5 && next_left >= bounds.0 {
                next_left
            } else {
                cur_z
            };
        }
        let band_val = |nd: MaskedCdafNode| if hi_active { nd.sig_hi } else { nd.sig_lo };
        let band_sd = |nd: MaskedCdafNode| {
            if hi_active {
                nd.eff_sd_hi()
            } else {
                nd.eff_sd_lo()
            }
        };
        let best_v = band_val(best);
        let best_sd = band_sd(best);
        let mut dl_snr = 0.0_f64;
        for &nd in &self.cdaf.nodes[..best_i] {
            dl_snr = dl_snr.max((best_v - band_val(nd)) / best_sd.hypot(band_sd(nd)));
        }
        let mut dr_snr = 0.0_f64;
        for &nd in &self.cdaf.nodes[(best_i + 1)..len] {
            dr_snr = dr_snr.max((best_v - band_val(nd)) / best_sd.hypot(band_sd(nd)));
        }
        // Compare adjacent shoulders so a single noisy mid-slew low-band sample never flips
        // direction back and forth across the entire explored span; once a sharp high-band side
        // has already dropped decisively, switch to the unconfirmed side instead of marching
        // blindly into the empty tail.
        let dl = best_v - band_val(self.cdaf.nodes[best_i - 1]);
        let dr = best_v - band_val(self.cdaf.nodes[best_i + 1]);
        let step = if hi_active { stride } else { 1.8 * stride };
        let hi_crest = hi_active && (best.sig_lo <= 0.0 || best.sig_hi >= 0.35 * best.sig_lo);
        let right_span = self.cdaf.nodes[len - 1].z_um - best.z_um;
        let left_span = best.z_um - self.cdaf.nodes[0].z_um;
        let right_tail_done = (hi_crest && dr_snr >= 2.5 && right_span >= 2.0 * stride)
            || (!hi_crest
                && dr_snr >= 2.5
                && right_span >= 4.0 * step
                && band_val(self.cdaf.nodes[len - 1]) <= 0.55 * best_v);
        let left_tail_done = (hi_crest && dl_snr >= 2.5 && left_span >= 2.0 * stride)
            || (!hi_crest
                && dl_snr >= 2.5
                && left_span >= 4.0 * step
                && band_val(self.cdaf.nodes[0]) <= 0.55 * best_v);
        let can_right = self.cdaf.nodes[len - 1].z_um + 0.85 * ups < bounds.1 && !right_tail_done;
        let can_left = self.cdaf.nodes[0].z_um - 0.85 * ups > bounds.0 && !left_tail_done;
        // When a coarse low-band stride straddles a narrow high-band crest (e.g. dim tele f/5.6),
        // bisect a wide adjacent gap around `best_hi` instead of marching past it into the tail.
        let bisect_gap = |idx: usize| -> Option<f64> {
            let min_gap = (0.65 * stride).max(2.5 * ups);
            let gl = if idx > 0 {
                self.cdaf.nodes[idx].z_um - self.cdaf.nodes[idx - 1].z_um
            } else {
                0.0
            };
            let gr = if idx + 1 < len {
                self.cdaf.nodes[idx + 1].z_um - self.cdaf.nodes[idx].z_um
            } else {
                0.0
            };
            if gl >= gr && gl > min_gap {
                Some(0.5 * (self.cdaf.nodes[idx - 1].z_um + self.cdaf.nodes[idx].z_um))
            } else if gr > min_gap {
                Some(0.5 * (self.cdaf.nodes[idx].z_um + self.cdaf.nodes[idx + 1].z_um))
            } else {
                None
            }
        };
        if !hi_active
            && hi_node.sig_hi >= 3.0 * hi_node.eff_sd_hi()
            && (hi_node.sig_lo <= 0.0 || hi_node.sig_hi >= 0.35 * hi_node.sig_lo)
        {
            if let Some(mid_z) = bisect_gap(best_hi) {
                return clamp_ordered(mid_z, bounds.0, bounds.1);
            }
        }
        if dr <= dl && can_right {
            clamp_ordered(self.cdaf.nodes[len - 1].z_um + step, bounds.0, bounds.1)
        } else if can_left {
            clamp_ordered(self.cdaf.nodes[0].z_um - step, bounds.0, bounds.1)
        } else if can_right {
            clamp_ordered(self.cdaf.nodes[len - 1].z_um + step, bounds.0, bounds.1)
        } else if let Some(mid_z) = bisect_gap(best_i) {
            clamp_ordered(mid_z, bounds.0, bounds.1)
        } else if hi_node.sig_hi >= 3.0 * hi_node.eff_sd_hi()
            && (hi_node.sig_hi - cur.sig_hi) >= 2.0 * hi_node.eff_sd_hi()
            && (hi_node.z_um - cur_z).abs() >= 0.85 * ups
        {
            // Both tails are exhausted without crossing the strict `4.8 * nf_hi` lock gate: return
            // to the strongest observed high-band crest rather than parking out in the blurred tail.
            clamp_ordered(hi_node.z_um, bounds.0, bounds.1)
        } else {
            cur_z
        }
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
                let has_lash = self.profile.actuator().requires_anti_backlash();
                let opposes_last = has_lash
                    && ((self.last_move_sign > 0 && dz < 0.0)
                        || (self.last_move_sign < 0 && dz > 0.0));
                let recent_rev = has_lash
                    && matches!((self.last_t_ms, self.last_rev_t_ms), (Some(t), Some(tr)) if t >= tr && (t - tr) < 500.0);
                let eff_db = if opposes_last && recent_rev {
                    (1.6 * r_crit).max(0.85 * r_std)
                } else if opposes_vel || opposes_last {
                    (2.4 * base_db).max(1.4 * r_crit)
                } else {
                    base_db
                };
                if dz.abs() < eff_db {
                    self.rev_streak = 0;
                    return self.hold_output(cur_lens_z, lag_ms, rejected_occluder, relocked);
                }
                if opposes_last {
                    self.rev_streak = self.rev_streak.saturating_add(1);
                    let req_rev = if recent_rev { 3 } else { 2 };
                    if self.rev_streak < req_rev {
                        return self.hold_output(cur_lens_z, lag_ms, rejected_occluder, relocked);
                    }
                    self.rev_streak = 0;
                    // Break a rapid `Near <-> Far` backlash-drift limit cycle by seating once onto
                    // the canonical zero-drift `Near` flank and resetting to `StationaryHold`.
                    if recent_rev && dz < 0.0 {
                        let seat_tgt = clamp_ordered(self.z_um, bounds.0, bounds.1);
                        self.vz_um_s = 0.0;
                        self.p_zv = 0.0;
                        self.state = AfcState::StationaryHold;
                        self.break_streak = 0;
                        let out = self.emit_move_output(
                            seat_tgt,
                            true,
                            lag_ms,
                            rejected_occluder,
                            relocked,
                        );
                        self.hold_anchor_z_um = self.pose.opt_z_um(0.0);
                        return out;
                    }
                } else {
                    self.rev_streak = 0;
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

    fn estimate_drive_ms(
        act: &crate::profile::ActuatorSpec,
        prev_cmd: i32,
        prev_dir: MotorDir,
        via: Option<i32>,
        tgt: i32,
        max_pps: u16,
    ) -> f64 {
        let rate_per_ms = f64::from(max_pps.max(1)) * 1e-3;
        let rev_ms = if act.requires_anti_backlash() && act.ramp_ms().is_finite() {
            (act.ramp_ms() * 0.5).max(0.0)
        } else {
            0.0
        };
        let mut cur = prev_cmd;
        let mut dir = prev_dir;
        let mut total = 0.0_f64;
        for stop in [via, Some(tgt)].into_iter().flatten() {
            if stop == cur {
                continue;
            }
            let next_dir = if stop > cur {
                MotorDir::Near
            } else {
                MotorDir::Far
            };
            if next_dir != dir {
                total += rev_ms;
            }
            total += f64::from(stop.abs_diff(cur)) / rate_per_ms;
            cur = stop;
            dir = next_dir;
        }
        total
    }

    fn plan_thermal_move(&self, target_z_um: f64, seat_near: bool) -> (Option<i32>, i32, u16, f64) {
        let act = *self.profile.actuator();
        let max_pps = KpActuatorPose::max_slew_sps(&act, self.cfg.ambient_temp_c);
        let prev_cmd = self.pose.last_cmd_pulse;
        let (via, mut tgt) = self.pose.plan_move_to_z(&act, target_z_um, seat_near, 0.0);
        let mut clean_via = via.filter(|&v| v != prev_cmd && v != tgt);
        if tgt == prev_cmd && clean_via.is_none() {
            return (None, tgt, max_pps, 0.0);
        }
        let mut est_ms =
            Self::estimate_drive_ms(&act, prev_cmd, self.pose.last_dir, clean_via, tgt, max_pps);
        if est_ms > MAX_SINGLE_SLEW_MS {
            // Chunk extreme multi-second slews (e.g. cold-derated `-5 °C` full-stroke tele hops)
            // toward the first leg so the governor can re-check winding duty before continuing.
            let first = clean_via.unwrap_or(tgt);
            let max_steps = ((MAX_SINGLE_SLEW_MS * f64::from(max_pps.max(1)) * 1e-3) as i64)
                .clamp(1, i64::from(i32::MAX)) as u32;
            let diff = first.abs_diff(prev_cmd);
            let step = diff.min(max_steps) as i32;
            let next = if first >= prev_cmd {
                prev_cmd.saturating_add(step)
            } else {
                prev_cmd.saturating_sub(step)
            };
            tgt = KpActuatorPose::clamp_pos(&act, next);
            clean_via = None;
            est_ms =
                Self::estimate_drive_ms(&act, prev_cmd, self.pose.last_dir, None, tgt, max_pps);
        }
        (clean_via, tgt, max_pps, est_ms)
    }

    fn thermal_allows_move(&self, target_z_um: f64, seat_near: bool) -> bool {
        let prev_cmd = self.pose.last_cmd_pulse;
        let (clean_via, tgt, _, est_ms) = self.plan_thermal_move(target_z_um, seat_near);
        if tgt == prev_cmd && clean_via.is_none() {
            return true;
        }
        !self.thermal.would_exceed(est_ms)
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
        let prev_cmd = self.pose.last_cmd_pulse;
        let (clean_via, tgt, max_pps, est_drive_ms) =
            self.plan_thermal_move(target_z_um, seat_near);
        if tgt == prev_cmd && clean_via.is_none() {
            return self.hold_output(self.pose.opt_z_um(0.0), lag_ms, rejected_occluder, relocked);
        }
        if self.thermal.would_exceed(est_drive_ms) {
            return self.hold_output(self.pose.opt_z_um(0.0), lag_ms, rejected_occluder, relocked);
        }
        let (active_ms, energy_mj) = self
            .pose
            .move_time_and_energy_mj(&act, clean_via, tgt, max_pps);
        let prev_opt = self.pose.opt_nom_pulse;
        self.pose.commit_move(&act, clean_via, tgt);
        self.thermal.record_scheduled(est_drive_ms);
        self.pending_via_target = clean_via.map(|_| tgt);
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
            self.last_rev_t_ms = self.last_t_ms;
        }
        if move_sign != 0 {
            self.last_move_sign = move_sign;
        }
        self.stats.motor_moves = self.stats.motor_moves.saturating_add(1);
        self.stats.motor_active_ms += active_ms;
        self.stats.motor_energy_mj += energy_mj;

        let command = match clean_via {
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
