//! Camera-agnostic `#![no_std]` zero-ML Bayesian posterior, Expected Information Gain (EIG)
//! trajectory/readout, and calibrated posterior-mass-in-CoC / Wald SPRT autofocus controller.
//!
//! Zero learned weights, zero heap allocation, zero dependency on `fw/*` or `sim/*`, and strictly
//! causal observability (consumes only noisy phase correlation/zones, dual-band/directional/tiled
//! contrast, luma, AE, IMU gyro, and open-loop actuator state — never ground-truth focus, depth,
//! or hidden per-unit mechanical/optical tolerances).
//!
//! Implements both [`crate::FrameAfController`] (multi-rate sensor scheduling + raw split-pupil
//! strip coadding + strictly separated opt-in duty-capped pre-S1 tracking) and
//! [`crate::AfController`] (arbitrary [`CameraProfile`] across `PhaseDetectSpec::None` CDAF-only,
//! `MaskedPixel1D`, `DualPixel`, and `QuadPd` with `Stepper | Vcm | Linear | Piezo` actuators).

#[cfg(not(feature = "std"))]
use crate::math::FloatExt;
use crate::profile::OperatingKnob;
#[cfg(feature = "alloc")]
use crate::profile::{CameraProfile, OperatingMode};
#[cfg(feature = "alloc")]
use crate::profiles::RICOH_GR4;
use crate::readout::PHASE_CORR_TAPS;
#[cfg(feature = "alloc")]
use crate::readout::{
    actuator_drive_ms, pre_trigger_move_energy, SensorModeRequest, SensorReadoutMode,
    PRE_TRIGGER_DUTY_WINDOW_MS, PRE_TRIGGER_MAX_DUTY, PRE_TRIGGER_MIN_PERIOD_MS,
    PRE_TRIGGER_MIN_STABLE_MS,
};
#[cfg(feature = "alloc")]
use crate::types::MotorDir;
#[cfg(feature = "alloc")]
use crate::types::{
    AfStatus, CdafSample, ControllerContext, PdafZoneSample, NOMINAL_CDAF_SIGMA_HI_UM,
    NOMINAL_CDAF_SIGMA_LO_UM,
};
#[cfg(feature = "alloc")]
use crate::{
    correlate_raw_phase_strips, AfCommand, AfController, AfFrameObs, AfObservation, FrameAfCommand,
    FrameAfController, FrameControllerContext, PreTriggerMotorCmd, RAW_PYR_FULL,
    RAW_PYR_MULTISCALE,
};
use serde::{Deserialize, Serialize};

/// Discretized 1D optical-extension posterior grid resolution (`2 KiB` fixed stack array).
pub const BAYES_GRID_BINS: usize = 256;
/// Maximum through-focus dual-band contrast samples retained per episode (`#![no_std]`).
#[cfg(feature = "alloc")]
const MAX_CDAF_HISTORY: usize = 36;
/// Maximum 3x3 sub-zone tile count tracked for multi-zone foreground-layer disambiguation.
#[cfg(feature = "alloc")]
const MAX_ZONE_TILES: usize = 9;
/// Symmetric 3x3 ROI centrality weights (center tile 4 highest, cardinals next, corners lowest).
#[cfg(feature = "alloc")]
const ZONE_CENTRALITY: [f64; MAX_ZONE_TILES] =
    [0.62, 0.88, 0.62, 0.90, 1.00, 0.90, 0.62, 0.88, 0.62];
/// Gyro angular speed threshold (rad/s) invalidating pre-S1 cached frames and pre-S1 motion.
pub(crate) const GYRO_PAN_GATE_RAD_S: f64 = 0.135;
/// Tile clipped-sample fraction above which specular bokeh distortion is excluded when clean tiles exist.
#[cfg(feature = "alloc")]
const SPECULAR_TILE_CLIP_GATE: f64 = 0.035;
/// Minimum log-likelihood clamping bound avoiding denormals/underflow on `no_std`.
const LOG_POST_FLOOR: f64 = -60.0;

/// Cumulative zero-ML classical lever configuration (`#![no_std]`, zero learned parameters).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BayesLevers {
    /// Heavy-tailed multimodal 49-tap / multi-scale raw-strip phase likelihood with periodic
    /// secondary-peak multimodality, specular clip exclusion, and tolerance-calibrated variance.
    pub heavy_tail_phase: bool,
    /// Physical Lorentzian/Gaussian dual-band through-focus CDAF profile likelihood + analytic
    /// 2/3-frame DfD + orientation-adaptive H/V & specular-clean contrast + 3-point peak fit.
    pub lorentz_dfd_cdaf: bool,
    /// Multi-zone foreground-aware depth-layer clustering across phase & tiled through-focus CDAF.
    pub multizone_foreground: bool,
    /// Expected Information Gain / min-time-to-CoC active probe sizing, multi-rate readout/coadd
    /// scheduling, and backlash-free asymmetric unidirectional approach.
    pub eig_flyby_schedule: bool,
    /// Constant-velocity target motion filter + IMU gyro pan invalidation & smear inflation.
    pub motion_imu_update: bool,
    /// Calibrated posterior-mass-in-CoC (`P(|z - z*| <= CoC(f)) >= p_lock(alpha)`) & two-sided
    /// Wald SPRT false-lock/early-abort decision rule.
    pub calibrated_sprt: bool,
}

impl BayesLevers {
    /// Minimal 1D Gaussian-phase + fixed-step hill-climb CDAF baseline (`B0`).
    pub const BASELINE: Self = Self {
        heavy_tail_phase: false,
        lorentz_dfd_cdaf: false,
        multizone_foreground: false,
        eig_flyby_schedule: false,
        motion_imu_update: false,
        calibrated_sprt: false,
    };

    /// Full saturated zero-ML classical lever stack (`B1..=B6`).
    pub const SATURATED: Self = Self {
        heavy_tail_phase: true,
        lorentz_dfd_cdaf: true,
        multizone_foreground: true,
        eig_flyby_schedule: true,
        motion_imu_update: true,
        calibrated_sprt: true,
    };

    /// Cumulative ablation rung `0..=6` adding one orthogonal classical lever per step.
    pub const fn cumulative(rung: u8) -> Self {
        Self {
            heavy_tail_phase: rung >= 1,
            lorentz_dfd_cdaf: rung >= 2,
            multizone_foreground: rung >= 3,
            eig_flyby_schedule: rung >= 4,
            motion_imu_update: rung >= 5,
            calibrated_sprt: rung >= 6,
        }
    }
}

/// Configuration for [`BayesAfController`], parameterized by a continuous speed-vs-quality Pareto
/// parameter `alpha` in `[0.0, 1.0]` (`0.0` = fastest / most permissive lock, `1.0` = strictest
/// posterior-mass-in-CoC & ultra-low false-lock cap) and explicit S1-only vs pre-S1 mode.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BayesAfConfig {
    /// Continuous Pareto trade-off parameter in `[0.0, 1.0]`.
    pub alpha: f64,
    /// Enabled zero-ML classical mechanisms.
    pub levers: BayesLevers,
    /// Opt-in duty-capped (`<= 2.5%`) pre-S1 continuous tracking (`false` = strict S1-only
    /// `0` pre-S1 motor moves; automatically forced `false` in `OperatingMode::LowPower`).
    pub pre_s1_tracking: bool,
    /// Energy-aware low-power mode (suppresses pre-S1 moves and caps sweep excursion).
    pub low_power: bool,
    /// Optional ambient temperature (`°C`) for cold-temperature actuator velocity derating.
    pub ambient_temp_c: Option<f64>,
    /// Coherent stationary phase-strip stacking cap (`1..=8`).
    pub phase_stack_cap: u8,
}

impl Default for BayesAfConfig {
    fn default() -> Self {
        Self::s1_only(0.55)
    }
}

impl BayesAfConfig {
    /// Canonical S1-only (`0` pre-S1 motor moves, `0.0 mWh` pre-S1) zero-ML classical configuration.
    pub fn s1_only(alpha: f64) -> Self {
        Self {
            alpha: alpha.clamp(0.0, 1.0),
            levers: BayesLevers::SATURATED,
            pre_s1_tracking: false,
            low_power: false,
            ambient_temp_c: None,
            phase_stack_cap: 8,
        }
    }

    /// Strictly separated opt-in duty-capped (`<= 2.5%`) pre-S1 tracking configuration.
    pub fn with_pre_s1(alpha: f64) -> Self {
        Self {
            pre_s1_tracking: true,
            ..Self::s1_only(alpha)
        }
    }

    /// Cumulative ablation configuration for rung `0..=6` (S1-only).
    pub fn ablation_s1(rung: u8, alpha: f64) -> Self {
        let levers = BayesLevers::cumulative(rung);
        Self {
            alpha: alpha.clamp(0.0, 1.0),
            levers,
            pre_s1_tracking: false,
            low_power: false,
            ambient_temp_c: None,
            phase_stack_cap: if levers.heavy_tail_phase { 8 } else { 1 },
        }
    }

    /// Builds a configuration from a [`CameraProfile`] [`OperatingKnob`], strictly enforcing
    /// `LowPower => pre_s1_tracking == false`.
    pub fn from_knob(knob: OperatingKnob) -> Self {
        let q = knob.quality_weight.clamp(0.0, 1.0);
        Self {
            alpha: q,
            levers: BayesLevers::SATURATED,
            pre_s1_tracking: false,
            low_power: knob.low_power,
            ambient_temp_c: None,
            phase_stack_cap: if knob.low_power { 4 } else { 8 },
        }
    }

    /// Effective pre-S1 motor enable flag (`false` whenever `low_power` is active).
    #[inline]
    pub const fn pre_s1_enabled(&self) -> bool {
        self.pre_s1_tracking && !self.low_power
    }
}

/// Posterior summary extracted in `O(BAYES_GRID_BINS)` from [`BayesPosterior1D`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PosteriorSummary {
    /// Sub-bin continuous MAP focus extension (`µm` from infinity).
    pub map_um: f64,
    /// Local-basin posterior mean around `map_um` (`µm`).
    pub local_mean_um: f64,
    /// Local-basin posterior standard deviation (`µm`).
    pub local_sigma_um: f64,
    /// Global posterior standard deviation (`µm`, large when multimodal or broad).
    pub global_sigma_um: f64,
    /// Calibrated posterior probability mass inside critical CoC `P(|z* - z_hat| <= r_crit_um)`.
    pub mass_in_crit: f64,
    /// Calibrated posterior probability mass inside standard DoF `P(|z* - z_hat| <= r_std_um)`.
    pub mass_in_std: f64,
    /// Calibrated catastrophic false-lock tail probability `P(|z* - z_hat| > r_fl_um)`.
    pub mass_outside_fl: f64,
    /// Shannon entropy of the discretized posterior (nats).
    pub entropy_nats: f64,
    /// Secondary well-separated local mode extension (`µm`, `|z_2 - z_map| > 1.8 * r_crit_um`), if any.
    pub second_mode_um: Option<f64>,
    /// Posterior probability ratio `P(mode_2) / P(mode_1)` in `[0.0, 1.0]`.
    pub second_mode_ratio: f64,
    /// Cumulative signal-vs-flat-noise log-likelihood ratio at `map_um` (nats, for Wald SPRT).
    pub peak_llr_nats: f64,
}

/// Single stored noise-subtracted, luma-normalized dual-band contrast observation.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy)]
struct CdafRecord {
    /// Estimated optical extension at measurement (`µm`).
    z_um: f64,
    /// Excess high-band contrast signal `fv_hi - nf` (orientation- & specular-cleaned).
    sig_hi: f64,
    /// 1-sigma uncertainty of `sig_hi` (`> 0`).
    sd_hi: f64,
    /// Excess low-band contrast signal `fv_lo - nf`.
    sig_lo: f64,
    /// 1-sigma uncertainty of `sig_lo` (`> 0`).
    sd_lo: f64,
    /// Effective high-band Lorentzian half-width `w_hi` (`µm`, including axial/gyro blur).
    w_hi_um: f64,
    /// Effective low-band Lorentzian half-width `w_lo` (`µm`).
    w_lo_um: f64,
    /// Seated flank tag (`+1` Near, `-1` Far, `0` uncertain) for backlash-free local peak fits.
    flank: i8,
    /// Whether individual 3x3 tile excess contrast values were populated.
    has_tiles: bool,
    /// Per-tile exposure-normalized excess high-band contrast `(tile_fv_hi - tile_nf) * luma_sq`.
    tile_sig_hi: [f32; MAX_ZONE_TILES],
    /// Per-tile exposure-normalized 1-sigma noise `tile_sd * luma_sq`.
    tile_sd_hi: [f32; MAX_ZONE_TILES],
    /// Per-tile clipped fraction in `[0, 1]`.
    tile_clip: [f32; MAX_ZONE_TILES],
}

#[cfg(feature = "alloc")]
impl CdafRecord {
    const ZERO: Self = Self {
        z_um: 0.0,
        sig_hi: 0.0,
        sd_hi: 1.0,
        sig_lo: 0.0,
        sd_lo: 1.0,
        w_hi_um: 45.0,
        w_lo_um: 130.0,
        flank: 0,
        has_tiles: false,
        tile_sig_hi: [0.0; MAX_ZONE_TILES],
        tile_sd_hi: [1.0; MAX_ZONE_TILES],
        tile_clip: [0.0; MAX_ZONE_TILES],
    };
}

/// Fixed-capacity `#![no_std]` discretized 1D Bayesian posterior over optical focus extension.
#[derive(Debug, Clone)]
pub struct BayesPosterior1D {
    /// Minimum optical extension (`µm`, `0.0` at infinity).
    z_min_um: f64,
    /// Maximum optical extension (`µm`, full active lens stroke).
    z_max_um: f64,
    /// Grid spacing `(z_max_um - z_min_um) / (BAYES_GRID_BINS - 1)` (`µm`).
    dz_um: f64,
    /// Accumulated phase + motion log-posterior per grid bin (max-normalized to `<= 0`).
    log_phase: [f64; BAYES_GRID_BINS],
    /// Recomputed joint profile CDAF/DfD log-likelihood per grid bin (max-normalized to `<= 0`).
    log_cdaf: [f64; BAYES_GRID_BINS],
    /// Cumulative phase peak log-likelihood ratio over uniform/noise baseline (nats).
    phase_llr_nats: f64,
    /// Joint CDAF profile peak log-likelihood ratio over constant-contrast flat hypothesis (nats).
    cdaf_llr_nats: f64,
    /// Exact continuous sub-bin Gaussian precision (`1 / µm^2`) & precision-weighted mean
    /// (`µm / µm^2`) of the active unimodal phase basin (eliminates grid discretization error on
    /// narrow-DoF lenses such as 50 mm f/1.4 full-frame while preserving full multimodal grid).
    exact_prec: f64,
    exact_prec_z: f64,
}

/// Full-curve 49-tap correlation observation passed to [`BayesPosterior1D::update_phase_taps`].
#[derive(Debug, Clone, Copy)]
pub struct PhaseTapUpdate<'a> {
    /// Open-loop nominal lens optical extension (`µm`).
    pub z_lens_um: f64,
    /// Coadded zero-mean normalized correlation taps across `-24..=+24`.
    pub taps: &'a [f32; PHASE_CORR_TAPS],
    /// Bitmask of evaluated lags (`(valid_mask >> j) & 1 != 0`).
    pub valid_mask: u64,
    /// Nominal optical defocus per tap (`µm`).
    pub lag_step_um: f64,
    /// Empirical 1-sigma tap noise floor.
    pub tap_noise_sigma: f64,
    /// Secondary local-peak ratio in `[0, 1]` (high on periodic gratings/blinds).
    pub sec_peak_ratio: f64,
    /// Fraction of clipped/saturated split-pupil samples in `[0, 1]`.
    pub sat_fraction: f64,
    /// 1-sigma lens pose uncertainty (`µm`, backlash + calibration + smear).
    pub pos_sigma_um: f64,
    /// Relative unit-to-unit phase-slope 1-sigma tolerance (e.g. `0.095`).
    pub slope_tol: f64,
    /// Online relative phase-slope estimate (`1.0` nominal).
    pub gain_est: f64,
}

impl BayesPosterior1D {
    /// Initializes a uniform flat prior across `[z_min_um, z_max_um]`.
    pub fn new(z_min_um: f64, z_max_um: f64) -> Self {
        let lo = if z_min_um.is_finite() {
            z_min_um.max(0.0)
        } else {
            0.0
        };
        let hi = if z_max_um.is_finite() && z_max_um > lo + 1.0 {
            z_max_um
        } else {
            lo + 100.0
        };
        let dz = (hi - lo) / ((BAYES_GRID_BINS - 1) as f64);
        Self {
            z_min_um: lo,
            z_max_um: hi,
            dz_um: dz,
            log_phase: [0.0; BAYES_GRID_BINS],
            log_cdaf: [0.0; BAYES_GRID_BINS],
            phase_llr_nats: 0.0,
            cdaf_llr_nats: 0.0,
            exact_prec: 0.0,
            exact_prec_z: 0.0,
        }
    }

    /// Resets the posterior to uniform across `[z_min_um, z_max_um]`.
    pub fn reset(&mut self, z_min_um: f64, z_max_um: f64) {
        *self = Self::new(z_min_um, z_max_um);
    }

    #[inline]
    pub fn bin_z(&self, idx: usize) -> f64 {
        self.z_min_um + (idx as f64) * self.dz_um
    }

    #[inline]
    pub const fn z_min_um(&self) -> f64 {
        self.z_min_um
    }

    #[inline]
    pub const fn z_max_um(&self) -> f64 {
        self.z_max_um
    }

    #[inline]
    pub const fn bin_step_um(&self) -> f64 {
        self.dz_um
    }

    fn normalize_phase(&mut self) {
        let mut mx = f64::NEG_INFINITY;
        for &v in &self.log_phase {
            if v > mx {
                mx = v;
            }
        }
        if !mx.is_finite() {
            self.log_phase = [0.0; BAYES_GRID_BINS];
            return;
        }
        for v in &mut self.log_phase {
            *v = (*v - mx).max(LOG_POST_FLOOR);
        }
    }

    /// Applies heavy-tailed Student-t (`nu = 3`) or Gaussian unimodal phase measurement update
    /// centered at `z_meas_um` with total 1-sigma uncertainty `sigma_um` and outlier floor `eps`.
    pub fn update_phase_point(
        &mut self,
        z_meas_um: f64,
        sigma_um: f64,
        outlier_floor: f64,
        heavy_tail: bool,
        info_weight: f64,
    ) {
        if !z_meas_um.is_finite() || !sigma_um.is_finite() || sigma_um <= 0.0 || info_weight <= 0.0
        {
            return;
        }
        let sig = sigma_um.max(1.5);
        let eff_sig = sig.max(0.58 * self.dz_um);
        let inv_sig = 1.0 / eff_sig;
        let grid_span = (self.z_max_um - self.z_min_um).max(self.dz_um);
        // Proper Lebesgue density Jacobian `R / (pi*sqrt(3)/2 * eff_sig)` so the Student-t(df=3)
        // inlier PDF and the `1 / R` uniform Barankin outlier PDF both integrate to `1.0` across
        // `[z_min_um, z_max_um]` (eliminating the ~80x tail-mass inflation when `sig` is tight!).
        let inlier_log_norm = (grid_span / (2.720_699 * eff_sig)).max(1.0).ln();
        let eps = outlier_floor.clamp(1e-5, 0.45);
        let log_eps = eps.ln();
        let w = info_weight.clamp(0.05, 1.5);
        let mut peak_add = 0.0f64;
        for i in 0..BAYES_GRID_BINS {
            let u = (self.bin_z(i) - z_meas_um) * inv_sig;
            let u2 = u * u;
            let ll = if heavy_tail {
                // Normalized Student-t (df = 3) PDF mixed with uniform Barankin outlier floor.
                let student = inlier_log_norm - 2.0 * (1.0 + u2 / 3.0).ln();
                log_mix(1.0 - eps, student, log_eps) - log_eps
            } else {
                (-0.5 * u2).max(-18.0)
            };
            let add = w * ll;
            if add > peak_add {
                peak_add = add;
            }
            self.log_phase[i] += add;
        }
        self.phase_llr_nats = (self.phase_llr_nats + peak_add.max(0.0)).min(80.0);
        // Update continuous sub-bin precision tracker with Student-t residual tempering so a fresh
        // close-range verify frame after unit phase-slope error cleanly overrides a noisy far frame.
        let prec_add = w / (sig * sig);
        if self.exact_prec > 1e-12 {
            let mu_prev = self.exact_prec_z / self.exact_prec;
            let var_prev = 1.0 / self.exact_prec;
            let innov2 = (z_meas_um - mu_prev).powi(2) / (var_prev + sig * sig / w);
            if heavy_tail && innov2 > 6.25 {
                let keep = (3.0 / (3.0 + innov2)).clamp(0.08, 1.0);
                self.exact_prec *= keep;
                self.exact_prec_z = self.exact_prec * mu_prev;
            }
        }
        self.exact_prec += prec_add;
        self.exact_prec_z += prec_add * z_meas_um;
        self.normalize_phase();
    }

    /// Applies a bimodal foreground/background heavy-tailed phase mixture likelihood (preserving
    /// both modes when periodic or depth-layer ambiguity is unresolved, while weighting the
    /// foreground layer by `w_primary` in `(0.5, 0.98)`).
    pub fn update_phase_bimodal(
        &mut self,
        z1_um: f64,
        sig1_um: f64,
        z2_um: f64,
        sig2_um: f64,
        w_primary: f64,
        outlier_floor: f64,
    ) {
        let s1 = sig1_um.max(2.0);
        let s2 = sig2_um.max(2.0);
        let es1 = s1.max(0.58 * self.dz_um);
        let es2 = s2.max(0.58 * self.dz_um);
        let grid_span = (self.z_max_um - self.z_min_um).max(self.dz_um);
        let norm1 = (grid_span / (2.720_699 * es1)).max(1.0).ln();
        let norm2 = (grid_span / (2.720_699 * es2)).max(1.0).ln();
        let w1 = w_primary.clamp(0.50, 0.98);
        let w2 = (1.0 - w1).max(0.02);
        let eps = outlier_floor.clamp(1e-4, 0.45);
        let log_eps = eps.ln();
        let mut peak_add = 0.0f64;
        for i in 0..BAYES_GRID_BINS {
            let z = self.bin_z(i);
            let u1 = (z - z1_um) / es1;
            let u2 = (z - z2_um) / es2;
            let l1 = w1.ln() + norm1 - 2.0 * (1.0 + u1 * u1 / 3.0).ln();
            let l2 = w2.ln() + norm2 - 2.0 * (1.0 + u2 * u2 / 3.0).ln();
            let mix12 = log_sum_exp(l1, l2);
            let ll = log_mix(1.0 - eps, mix12, log_eps) - log_eps;
            if ll > peak_add {
                peak_add = ll;
            }
            self.log_phase[i] += ll;
        }
        if w1 >= 0.78 {
            let prec = w1 / (s1 * s1);
            self.exact_prec = 0.35 * self.exact_prec + prec;
            self.exact_prec_z = 0.35 * self.exact_prec_z + prec * z1_um;
        } else {
            self.exact_prec = 0.0;
            self.exact_prec_z = 0.0;
        }
        self.phase_llr_nats = (self.phase_llr_nats + peak_add.max(0.0)).min(80.0);
        self.normalize_phase();
    }

    /// Applies a full-curve 49-tap correlation profile likelihood over observed lags
    /// `[z_lens - D_max, z_lens + D_max]` with:
    /// - multimodal preservation across all secondary periodic-autocorrelation lobes,
    /// - heavy-tailed Barankin outlier floor (`eps`),
    /// - tolerance-calibrated radial blur (`sigma_slope * |dz| + sigma_pos`) so large-defocus
    ///   peaks are never over-confident under `±12%` slope or `±4p` backlash DR, and
    /// - strictly censored neutral likelihood outside the observed lag coverage window
    ///   (so macro/infinity targets beyond `max_lag * K_pd` remain viable when in-window is weak!).
    pub fn update_phase_taps(&mut self, upd: PhaseTapUpdate<'_>) {
        let PhaseTapUpdate {
            z_lens_um,
            taps,
            valid_mask,
            lag_step_um,
            tap_noise_sigma,
            sec_peak_ratio,
            sat_fraction,
            pos_sigma_um,
            slope_tol,
            gain_est,
        } = upd;
        if valid_mask == 0 || !lag_step_um.is_finite() || lag_step_um <= 0.5 {
            return;
        }
        let center = (PHASE_CORR_TAPS / 2) as isize;
        // Compute robust baseline (median-like trimmed mean) and primary peak across valid taps.
        let mut peak = f64::NEG_INFINITY;
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        let mut min_j = PHASE_CORR_TAPS;
        let mut max_j = 0usize;
        for (j, &tv) in taps.iter().enumerate() {
            if ((valid_mask >> j) & 1) != 0 && tv.is_finite() {
                let v = f64::from(tv);
                if v > peak {
                    peak = v;
                }
                sum += v;
                cnt += 1;
                if j < min_j {
                    min_j = j;
                }
                if j > max_j {
                    max_j = j;
                }
            }
        }
        if cnt < 5 || !peak.is_finite() {
            return;
        }
        let mean_tap = sum / (cnt as f64);
        let noise_sd = tap_noise_sigma.clamp(0.02, 0.80);
        let prom = (peak - mean_tap).max(0.0);
        let peak_z = prom / noise_sd;
        let sat = sat_fraction.clamp(0.0, 0.98);
        let sat_atten = ((1.0 - sat) * (1.0 - 0.5 * sat)).clamp(0.04, 1.0);

        // If the observed correlation window has very weak peak prominence (`peak_z < 2.2`), do not
        // inject spurious noise peaks; if signal is genuinely absent at high exposure/contrast we
        // leave the prior gentle for CDAF / out-of-window exploration.
        if peak_z < 2.15 {
            return;
        }

        // Periodic autocorrelation detector: when `sec_peak_ratio` approaches 1.0, preserve ALL
        // competitive harmonic peaks in the posterior (multimodal) and soften inverse temperature
        // so the posterior never collapses onto an aliased harmonic without CDAF disambiguation.
        let sec = sec_peak_ratio.clamp(0.0, 1.0);
        let periodic_soften = if sec > 0.62 {
            (1.0 - 0.68 * ((sec - 0.62) / 0.38).clamp(0.0, 1.0)).clamp(0.32, 1.0)
        } else {
            1.0
        };
        // Inverse temperature mapping normalized tap response `[mean_tap, peak]` into log-likelihood
        // nats, bounded so tolerance uncertainty (`pos_sigma_um`, `slope_tol`) is always respected.
        let max_llr =
            (0.55 * (peak_z - 1.6) * (peak_z - 1.6)).clamp(0.4, 9.5) * sat_atten * periodic_soften;
        let inv_prom = 1.0 / prom.max(1e-4);
        let eps = (0.015 + 0.22 * (-(0.25 * peak_z * peak_z)).exp() + 0.20 * sat).clamp(0.01, 0.55);
        let log_eps = eps.ln();
        // Unobserved out-of-window survival likelihood: moderate so out-of-range targets survive if
        // the in-window peak was marginal or a weak background lobe, yet clearly below a strong peak.
        let out_win_ll = (0.22 * max_llr).min(1.6) - max_llr;
        let g = gain_est.clamp(0.80, 1.25);
        let min_lag = (min_j as isize - center) as f64;
        let max_lag = (max_j as isize - center) as f64;

        for i in 0..BAYES_GRID_BINS {
            let dz_true = self.bin_z(i) - z_lens_um;
            let meas_lag = (dz_true * g) / lag_step_um;
            if meas_lag < min_lag - 0.35 || meas_lag > max_lag + 0.35 {
                self.log_phase[i] += out_win_ll;
                continue;
            }
            // Marginalize over unit phase-slope + backlash/calibration uncertainty by taking the
            // soft-max tap response across `±1.15 * sigma_tol_lags` around `meas_lag`.
            let tol_um = pos_sigma_um.hypot(slope_tol * dz_true.abs());
            let half_span_lag = (1.15 * tol_um / lag_step_um).clamp(0.0, 4.5);
            let mut best_c = interp_tap(taps, valid_mask, center, meas_lag);
            if half_span_lag >= 0.28 {
                for &frac in &[-1.0, -0.5, 0.5, 1.0] {
                    let q = (meas_lag + frac * half_span_lag).clamp(min_lag, max_lag);
                    let c = interp_tap(taps, valid_mask, center, q) - 0.12 * frac * frac * prom;
                    if c > best_c {
                        best_c = c;
                    }
                }
            }
            let norm = ((best_c - peak) * inv_prom).clamp(-2.5, 0.0);
            let core_ll = max_llr * norm;
            let ll = log_mix(1.0 - eps, core_ll, log_eps);
            self.log_phase[i] += ll;
        }
        if sec >= 0.72 {
            // Periodic/multimodal correlation curve: defer continuous point refinement until CDAF
            // breaks the harmonic tie across the full 256-bin grid.
            self.exact_prec = 0.0;
            self.exact_prec_z = 0.0;
        }
        let eff_llr = (max_llr * (1.0 - 0.55 * (sec - 0.55).max(0.0))).max(0.0);
        self.phase_llr_nats = (self.phase_llr_nats + eff_llr).min(80.0);
        self.normalize_phase();
    }

    /// Applies a negative Bayesian log-likelihood veto across `[z_bad_um - radius_um, z_bad_um + radius_um]`
    /// when a post-slew high-band CDAF check refutes a periodic-autocorrelation harmonic peak,
    /// shifting posterior mass onto the surviving unvetoed harmonic.
    pub fn veto_neighborhood(&mut self, z_bad_um: f64, radius_um: f64, penalty_nats: f64) {
        let r = radius_um.max(self.dz_um);
        let pen = penalty_nats.clamp(1.0, 22.0);
        for i in 0..BAYES_GRID_BINS {
            let u = (self.bin_z(i) - z_bad_um) / r;
            if u.abs() < 2.2 {
                self.log_phase[i] -= pen * (-0.5 * u * u).exp();
            }
        }
        self.exact_prec = 0.0;
        self.exact_prec_z = 0.0;
        self.normalize_phase();
    }

    /// Applies gentle censored negative evidence across `[z_lens - reach_um, z_lens + reach_um]`
    /// when a phase-capable frame in adequate light detects no peak in-window, steering EIG probes
    /// toward the unobserved portion of the lens stroke.
    pub fn update_phase_window_miss(&mut self, z_lens_um: f64, reach_um: f64, miss_weight: f64) {
        let r = reach_um.max(30.0);
        let w = miss_weight.clamp(0.0, 2.2);
        if w <= 1e-4 {
            return;
        }
        let span = (self.z_max_um - self.z_min_um).max(1.0);
        // Only informative when the unobserved stroke exists (`2*r < 0.95 * span`).
        if z_lens_um - r <= self.z_min_um + 15.0 && z_lens_um + r >= self.z_max_um - 15.0 {
            return;
        }
        for i in 0..BAYES_GRID_BINS {
            let dz = (self.bin_z(i) - z_lens_um).abs();
            if dz < 0.92 * r {
                let taper = 1.0 - (dz / r).powi(4);
                self.log_phase[i] -= w * taper.clamp(0.0, 1.0);
            }
        }
        let _ = span;
        self.normalize_phase();
    }

    /// Constant-velocity target motion prediction step shifting the phase posterior by `v * dt`
    /// and convolving with Gaussian diffusion `sigma_diff = hypot(sigma_v * dt, accel_q * dt^2)`.
    pub fn predict_motion(&mut self, shift_um: f64, diff_sigma_um: f64) {
        if !shift_um.is_finite() || !diff_sigma_um.is_finite() {
            return;
        }
        if self.exact_prec > 1e-12 && (shift_um.abs() > 1e-3 || diff_sigma_um > 1e-3) {
            let mu = self.exact_prec_z / self.exact_prec + shift_um;
            let var = 1.0 / self.exact_prec + diff_sigma_um.max(0.0).powi(2);
            self.exact_prec = 1.0 / var;
            self.exact_prec_z = self.exact_prec * mu;
        }
        if shift_um.abs() < 0.15 * self.dz_um && diff_sigma_um < 0.25 * self.dz_um {
            return;
        }
        let sig_bins = (diff_sigma_um / self.dz_um).clamp(0.35, 10.0);
        let inv_2s2 = 0.5 / (sig_bins * sig_bins);
        let rad = ((3.0 * sig_bins).ceil() as isize).clamp(1, 14);
        let shift_bins = shift_um / self.dz_um;
        let mut next = [LOG_POST_FLOOR; BAYES_GRID_BINS];
        for (i, dst) in next.iter_mut().enumerate() {
            let src_center = (i as f64) - shift_bins;
            let j0 = (src_center.round() as isize).clamp(0, (BAYES_GRID_BINS - 1) as isize);
            let mut acc = f64::NEG_INFINITY;
            let lo = (j0 - rad).max(0) as usize;
            let hi = (j0 + rad).min((BAYES_GRID_BINS - 1) as isize) as usize;
            for (j, &lp) in self.log_phase[lo..=hi].iter().enumerate() {
                let jj = lo + j;
                let d = (jj as f64) - src_center;
                let cand = lp - d * d * inv_2s2;
                acc = log_sum_exp(acc, cand);
            }
            *dst = acc;
        }
        self.log_phase = next;
        self.normalize_phase();
    }

    /// Recomputes the exact nuisance-amplitude-marginalized dual-band Lorentzian/Gaussian through-
    /// focus CDAF & analytic DfD log-likelihood across all bins from the stored sample history,
    /// incorporating multiplicative spatial-frequency spectrum mismatch uncertainty and blur-width
    /// marginalization `{0.76, 1.00, 1.34}` so unbracketed ramps guide EIG & resolve periodic
    /// harmonics without pulling sub-pixel PDAF off focus.
    #[cfg(feature = "alloc")]
    fn recompute_cdaf_likelihood(&mut self, hist: &[CdafRecord], lorentz_dfd: bool) {
        self.log_cdaf = [0.0; BAYES_GRID_BINS];
        self.cdaf_llr_nats = 0.0;
        let n = hist.len();
        if n < 2 {
            return;
        }
        if !lorentz_dfd {
            if n < 3 {
                return;
            }
            let mut best = &hist[0];
            let mut min_hi = hist[0].sig_hi;
            for r in hist {
                if r.sig_hi > best.sig_hi {
                    best = r;
                }
                if r.sig_hi < min_hi {
                    min_hi = r.sig_hi;
                }
            }
            let prom_snr = (best.sig_hi - min_hi) / best.sd_hi.max(1e-9);
            if prom_snr < 2.2 {
                return;
            }
            let sig = (best.w_hi_um * 0.85).max(16.0);
            for i in 0..BAYES_GRID_BINS {
                let u = (self.bin_z(i) - best.z_um) / sig;
                self.log_cdaf[i] = (-0.5 * u * u).max(-8.0);
            }
            self.cdaf_llr_nats = (0.35 * prom_snr).min(12.0);
            return;
        }

        // Gather peak/min statistics and pure-noise contrast-variation test against flat scene.
        let mut best_k = 0usize;
        let mut min_k = 0usize;
        let mut max_hi = 0.0f64;
        let mut max_lo = 0.0f64;
        let mut max_snr_hi = 0.0f64;
        let mut max_snr_lo = 0.0f64;
        let mut z_lo_obs = f64::INFINITY;
        let mut z_hi_obs = f64::NEG_INFINITY;
        for (k, r) in hist.iter().enumerate() {
            if r.sig_hi > hist[best_k].sig_hi {
                best_k = k;
            }
            if r.sig_hi < hist[min_k].sig_hi {
                min_k = k;
            }
            max_hi = max_hi.max(r.sig_hi);
            max_lo = max_lo.max(r.sig_lo);
            max_snr_hi = max_snr_hi.max(r.sig_hi / r.sd_hi.max(1e-12));
            max_snr_lo = max_snr_lo.max(r.sig_lo / r.sd_lo.max(1e-12));
            z_lo_obs = z_lo_obs.min(r.z_um);
            z_hi_obs = z_hi_obs.max(r.z_um);
        }
        if max_snr_hi < 2.0 && max_snr_lo < 2.4 {
            return;
        }
        let best = &hist[best_k];
        let pair_sd = best.sd_hi.hypot(hist[min_k].sd_hi).max(1e-12);
        let diff_snr_hi = (best.sig_hi - hist[min_k].sig_hi) / pair_sd;
        let mut min_lo = hist[0].sig_lo;
        let mut min_lo_sd = hist[0].sd_lo;
        for r in hist {
            if r.sig_lo < min_lo {
                min_lo = r.sig_lo;
                min_lo_sd = r.sd_lo;
            }
        }
        let diff_snr_lo = (max_lo - min_lo) / best.sd_lo.hypot(min_lo_sd).max(1e-12);
        if diff_snr_hi < 2.0 && diff_snr_lo < 2.4 {
            return;
        }
        // Require distinct lens poses (`z_hi_obs - z_lo_obs >= 0.25 * w_hi`) so static temporal
        // noise at a fixed pose produces zero spurious CDAF curvature.
        if z_hi_obs - z_lo_obs < (0.25 * best.w_hi_um).max(8.0) {
            return;
        }

        // Check whether the sample history genuinely brackets an interior peak (both a left and a
        // right sample significantly below `best.sig_hi`).
        let mut left_drop_snr = 0.0f64;
        let mut right_drop_snr = 0.0f64;
        let min_arm = (0.30 * best.w_hi_um).max(8.0);
        for r in hist {
            let sd = best.sd_hi.hypot(r.sd_hi).max(1e-12);
            let drop = (best.sig_hi - r.sig_hi) / sd;
            if r.z_um < best.z_um - min_arm && drop > left_drop_snr {
                left_drop_snr = drop;
            }
            if r.z_um > best.z_um + min_arm && drop > right_drop_snr {
                right_drop_snr = drop;
            }
        }
        let is_bracketed = left_drop_snr >= 1.8 && right_drop_snr >= 1.8;

        // Model-mismatch-calibrated per-sample sigmas: shot/read noise + 22% scene-spectrum/flicker
        // shape tolerance so high-SNR CDAF never generates overconfident fake spikes under unknown
        // scene spatial frequency while remaining 100% discriminating across modes and sweeps.
        let mut msd_hi = [1.0f64; MAX_CDAF_HISTORY];
        let mut msd_lo = [1.0f64; MAX_CDAF_HISTORY];
        for (k, r) in hist.iter().enumerate() {
            let sh = r.sig_hi.abs().max(0.08 * max_hi);
            let sl = r.sig_lo.abs().max(0.08 * max_lo);
            msd_hi[k] = r.sd_hi.hypot(0.22 * sh).max(1e-12);
            msd_lo[k] = r.sd_lo.hypot(0.20 * sl).max(1e-12);
        }

        let a_hi_cap = (5.5 * max_hi).max(4.0 * best.sd_hi);
        let a_lo_cap = (5.0 * max_lo).max(4.0 * best.sd_lo);
        let n_scale = 1.0 / (1.0 + 0.16 * (n as f64));
        let temp_hi = 0.50 * n_scale;
        let temp_lo = 0.28 * n_scale;
        const WIDTH_SCALES: [f64; 3] = [0.74, 1.00, 1.38];
        const WIDTH_LOG_W: [f64; 3] = [-1.35, -0.55, -1.35];

        let mut best_ll = f64::NEG_INFINITY;
        for i in 0..BAYES_GRID_BINS {
            let z = self.bin_z(i);
            let mut bin_ll = f64::NEG_INFINITY;
            for (ws_idx, &ws) in WIDTH_SCALES.iter().enumerate() {
                let mut gg_hi = 0.0f64;
                let mut gy_hi = 0.0f64;
                let mut gg_lo = 0.0f64;
                let mut gy_lo = 0.0f64;
                let mut g_buf_hi = [0.0f64; MAX_CDAF_HISTORY];
                let mut g_buf_lo = [0.0f64; MAX_CDAF_HISTORY];
                for (k, r) in hist.iter().enumerate() {
                    let dz = r.z_um - z;
                    let uh = dz / (r.w_hi_um * ws).max(8.0);
                    let ul = dz / (r.w_lo_um * ws).max(20.0);
                    let gh = 1.0 / (1.0 + uh * uh + 0.06 * uh * uh * uh * uh);
                    let gl = 1.0 / (1.0 + ul * ul + 0.05 * ul * ul * ul * ul);
                    g_buf_hi[k] = gh;
                    g_buf_lo[k] = gl;
                    let whi = 1.0 / (msd_hi[k] * msd_hi[k]);
                    let wlo = 1.0 / (msd_lo[k] * msd_lo[k]);
                    gg_hi += whi * gh * gh;
                    gy_hi += whi * gh * r.sig_hi.max(0.0);
                    gg_lo += wlo * gl * gl;
                    gy_lo += wlo * gl * r.sig_lo.max(0.0);
                }
                let reg_hi = 1.0 / (a_hi_cap * a_hi_cap).max(1e-24);
                let reg_lo = 1.0 / (a_lo_cap * a_lo_cap).max(1e-24);
                let a_hi = (gy_hi / (gg_hi + reg_hi).max(1e-24)).clamp(0.0, a_hi_cap);
                let a_lo = (gy_lo / (gg_lo + reg_lo).max(1e-24)).clamp(0.0, a_lo_cap);

                let mut chi2_hi = 0.0f64;
                let mut chi2_lo = 0.0f64;
                for (k, r) in hist.iter().enumerate() {
                    let eh = (r.sig_hi.max(0.0) - a_hi * g_buf_hi[k]) / msd_hi[k];
                    let el = (r.sig_lo.max(0.0) - a_lo * g_buf_lo[k]) / msd_lo[k];
                    chi2_hi += eh * eh;
                    chi2_lo += el * el;
                }
                let dist_obs = if z < z_lo_obs {
                    z_lo_obs - z
                } else if z > z_hi_obs {
                    z - z_hi_obs
                } else {
                    0.0
                };
                let extrap_pen = 0.25 * (dist_obs / best.w_lo_um.max(60.0));
                let ll = WIDTH_LOG_W[ws_idx] - temp_hi * chi2_hi - temp_lo * chi2_lo - extrap_pen;
                bin_ll = log_sum_exp(bin_ll, ll);
            }
            self.log_cdaf[i] = bin_ll;
            if bin_ll > best_ll {
                best_ll = bin_ll;
            }
        }

        let floor = if is_bracketed { -11.0 } else { -5.0 };
        if best_ll.is_finite() {
            for i in 0..BAYES_GRID_BINS {
                let mut v = (self.log_cdaf[i] - best_ll).clamp(floor, 0.0);
                // When unbracketed, keep the immediate neighborhood of `best.z_um` gently flat so
                // sub-pixel in-focus PDAF is never biased by an uncalibrated 2-point CDAF slope,
                // while far wrong-side bins & aliased periodic harmonics stay suppressed by ~4-5 nats.
                if !is_bracketed && (self.bin_z(i) - best.z_um).abs() <= 1.25 * best.w_hi_um {
                    v = v.max(-0.45);
                }
                self.log_cdaf[i] = v;
            }
        }
        // Calibrated CDAF LLR over constant-contrast flat hypothesis (nats).
        let eff_snr = if is_bracketed {
            left_drop_snr.min(right_drop_snr).max(0.65 * diff_snr_hi)
        } else {
            0.55 * diff_snr_hi.max(0.8 * diff_snr_lo)
        };
        self.cdaf_llr_nats = (0.45 * (eff_snr - 1.5).max(0.0).powf(1.35)).min(35.0);
    }

    /// Computes normalized posterior summary (`map_um`, `mass_in_crit`, `mass_outside_fl`,
    /// `entropy_nats`, secondary mode ambiguity, and cumulative SPRT LLR).
    pub fn summarize(&self, r_crit_um: f64, r_std_um: f64, r_fl_um: f64) -> PosteriorSummary {
        self.summarize_weighted(r_crit_um, r_std_um, r_fl_um, 1.0)
    }

    /// Computes normalized posterior summary fusing `log_phase + cdaf_weight * log_cdaf`.
    pub fn summarize_weighted(
        &self,
        r_crit_um: f64,
        r_std_um: f64,
        r_fl_um: f64,
        cdaf_weight: f64,
    ) -> PosteriorSummary {
        let mut comb = [0.0f64; BAYES_GRID_BINS];
        let mut mx = f64::NEG_INFINITY;
        let mut map_i = 0usize;
        for (i, slot) in comb.iter_mut().enumerate() {
            let v = self.log_phase[i] + cdaf_weight * self.log_cdaf[i];
            *slot = v;
            if v > mx {
                mx = v;
                map_i = i;
            }
        }
        let mut probs = [0.0f64; BAYES_GRID_BINS];
        let mut z_norm = 0.0f64;
        for i in 0..BAYES_GRID_BINS {
            let p = (comb[i] - mx).max(LOG_POST_FLOOR).exp();
            probs[i] = p;
            z_norm += p;
        }
        let inv_z = if z_norm > 0.0 {
            1.0 / z_norm
        } else {
            1.0 / (BAYES_GRID_BINS as f64)
        };
        for p in &mut probs {
            *p *= inv_z;
        }

        // Sub-bin quadratic MAP interpolation in log-posterior space.
        let sub_off = if map_i > 0 && map_i + 1 < BAYES_GRID_BINS {
            let ym = comb[map_i - 1];
            let y0 = comb[map_i];
            let yp = comb[map_i + 1];
            let den = ym - 2.0 * y0 + yp;
            if den < -1e-9 {
                (0.5 * (ym - yp) / den).clamp(-0.5, 0.5)
            } else {
                0.0
            }
        } else {
            0.0
        };
        let grid_map_um =
            (self.bin_z(map_i) + sub_off * self.dz_um).clamp(self.z_min_um, self.z_max_um);

        // If continuous sub-bin phase precision aligns with the winning grid mode, use its exact
        // continuous location (eliminating discrete bin error on narrow-DoF full-frame lenses).
        let exact_opt = if self.exact_prec > 1e-12 {
            let mu = (self.exact_prec_z / self.exact_prec).clamp(self.z_min_um, self.z_max_um);
            let sig = (1.0 / self.exact_prec).sqrt();
            if (mu - grid_map_um).abs() <= (1.6 * self.dz_um + 1.5 * sig) {
                Some((mu, sig))
            } else {
                None
            }
        } else {
            None
        };
        let map_um = exact_opt.map_or(grid_map_um, |(mu, _)| mu);

        // Local-basin posterior mean & sigma (within `2.2 * r_fl` of MAP), plus exact sub-bin
        // fractional-overlap integration of `P(|z* - z_hat| <= r_crit)` and `P(|z* - z_hat| > r_fl)`.
        let r_c = r_crit_um.max(1.0);
        let r_s = r_std_um.max(r_c);
        let r_f = r_fl_um.max(r_c);
        let basin_r = (2.2 * r_f).max(3.5 * self.dz_um);
        let mut loc_w = 0.0f64;
        let mut loc_mu = 0.0f64;
        let mut g_mu = 0.0f64;
        let mut entropy = 0.0f64;
        for (i, &p) in probs.iter().enumerate() {
            let z = self.bin_z(i);
            g_mu += p * z;
            if p > 1e-15 {
                entropy -= p * p.ln();
            }
            if (z - map_um).abs() <= basin_r {
                loc_w += p;
                loc_mu += p * z;
            }
        }
        let local_mean_um = exact_opt.map_or_else(
            || {
                if loc_w > 1e-9 {
                    (loc_mu / loc_w).clamp(self.z_min_um, self.z_max_um)
                } else {
                    map_um
                }
            },
            |(mu, _)| mu,
        );
        let z_hat = 0.5 * (map_um + local_mean_um);
        let half_bin = 0.5 * self.dz_um;
        let mut loc_var = 0.0f64;
        let mut g_var = 0.0f64;
        let mut mass_crit = 0.0f64;
        let mut mass_std = 0.0f64;
        let mut mass_in_fl = 0.0f64;
        for (i, &p) in probs.iter().enumerate() {
            let z = self.bin_z(i);
            let dg = z - g_mu;
            g_var += p * dg * dg;
            if (z - map_um).abs() <= basin_r {
                let dl = z - local_mean_um;
                loc_var += p * dl * dl;
            }
            let b0 = z - half_bin;
            let b1 = z + half_bin;
            mass_crit += p * interval_overlap_frac(b0, b1, z_hat - r_c, z_hat + r_c);
            mass_std += p * interval_overlap_frac(b0, b1, z_hat - r_s, z_hat + r_s);
            mass_in_fl += p * interval_overlap_frac(b0, b1, z_hat - r_f, z_hat + r_f);
        }
        // When continuous sub-bin precision is narrower than the discrete grid (`exact_sig < dz`),
        // integrate local-basin mass continuously while preserving exact out-of-basin tail `(1 - loc_w)`.
        let local_sigma_um = if let Some((_, esig)) = exact_opt {
            if esig < 1.25 * self.dz_um && loc_w > 0.05 {
                let mc_cont = loc_w * gauss_central_prob(r_c / esig.max(0.5));
                let ms_cont = loc_w * gauss_central_prob(r_s / esig.max(0.5));
                let mf_cont = loc_w * gauss_central_prob(r_f / esig.max(0.5));
                mass_crit = mass_crit.max(mc_cont).min(loc_w);
                mass_std = mass_std.max(ms_cont).min(loc_w);
                mass_in_fl = mass_in_fl.max(mf_cont).min(loc_w);
            }
            esig
        } else if loc_w > 1e-9 {
            (loc_var / loc_w + 0.04 * self.dz_um * self.dz_um).sqrt()
        } else {
            g_var.sqrt()
        };
        let global_sigma_um = g_var.sqrt();

        // Detect strongest well-separated secondary mode (`|z - map_um| > max(1.8 * r_c, 2.2 * dz)`).
        let sep_um = (1.8 * r_c).max(2.2 * self.dz_um);
        let mut sec_p = 0.0f64;
        let mut sec_z = None;
        for i in 0..BAYES_GRID_BINS {
            let z = self.bin_z(i);
            if (z - map_um).abs() <= sep_um {
                continue;
            }
            let left_ok = i == 0 || comb[i] >= comb[i - 1];
            let right_ok = i + 1 == BAYES_GRID_BINS || comb[i] >= comb[i + 1];
            if left_ok && right_ok && probs[i] > sec_p {
                sec_p = probs[i];
                sec_z = Some(z);
            }
        }
        let map_p = probs[map_i].max(1e-12);
        let sec_ratio = (sec_p / map_p).clamp(0.0, 1.0);

        PosteriorSummary {
            map_um,
            local_mean_um,
            local_sigma_um,
            global_sigma_um,
            mass_in_crit: mass_crit.clamp(0.0, 1.0),
            mass_in_std: mass_std.clamp(0.0, 1.0),
            mass_outside_fl: (1.0 - mass_in_fl).clamp(0.0, 1.0),
            entropy_nats: entropy.max(0.0),
            second_mode_um: sec_z,
            second_mode_ratio: sec_ratio,
            peak_llr_nats: self.phase_llr_nats + self.cdaf_llr_nats,
        }
    }
}

#[inline]
fn log_sum_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

#[inline]
fn log_mix(w_core: f64, log_core: f64, log_floor: f64) -> f64 {
    let a = w_core.max(1e-9).ln() + log_core;
    log_sum_exp(a, log_floor)
}

#[inline]
fn interval_overlap_frac(b0: f64, b1: f64, a0: f64, a1: f64) -> f64 {
    let w = (b1 - b0).max(1e-9);
    let ov = (b1.min(a1) - b0.max(a0)).max(0.0);
    (ov / w).clamp(0.0, 1.0)
}

#[inline]
fn interp_tap(taps: &[f32; PHASE_CORR_TAPS], valid_mask: u64, center: isize, lag: f64) -> f64 {
    let f = (center as f64) + lag;
    let i0 = (f.floor() as isize).clamp(0, (PHASE_CORR_TAPS - 1) as isize) as usize;
    let i1 = (i0 + 1).min(PHASE_CORR_TAPS - 1);
    let t = (f - (i0 as f64)).clamp(0.0, 1.0);
    let ok0 = ((valid_mask >> i0) & 1) != 0 && taps[i0].is_finite();
    let ok1 = ((valid_mask >> i1) & 1) != 0 && taps[i1].is_finite();
    match (ok0, ok1) {
        (true, true) => f64::from(taps[i0]) * (1.0 - t) + f64::from(taps[i1]) * t,
        (true, false) => f64::from(taps[i0]),
        (false, true) => f64::from(taps[i1]),
        (false, false) => -1.0,
    }
}

mod afqw;
mod cal;
mod conj;
#[cfg(feature = "alloc")]
mod controller;
#[cfg(feature = "alloc")]
mod frame;
mod park;

#[cfg(feature = "alloc")]
pub use afqw::PreS1SceneMoveReq;
pub use afqw::{
    expected_laplace_dist_gain_um, AfqwFusionConfig, AfqwFusionDecision, AfqwFusionStats,
    AfqwHeadKind, AfqwLikelihoodKind, AfqwObservation, AfqwSceneSignature, BayesBeliefSnapshot,
    HeteroscedasticUpdate, NeuralCommitGuard, NeuralGuardStats, NeuralPolicyHint,
    AFQW_ON_S1_SIGMA_HARD_CAP_UM, AFQW_SCENE_SIG_CELLS,
};
pub use cal::{
    ObsCalContext, ObsCalibrator, ObsCalibratorSet, ObsEvBucket, ObsRoiZone, PolicyCalibrator,
    PolicyZonePlatt, OBS_CAL_EV_BUCKETS, OBS_CAL_MAX_KNOTS, OBS_CAL_ROI_ZONES,
};
pub use conj::{
    lorentz_peak_um, student_t4_central_prob, student_t4_two_sided_tail, ConjBracketLockInfo,
    ConjBracketMode, ConjDfdObs, ConjSceneObs, ConjScheduleConfig, ConjSpObs, ConjStats,
    ConjugatePosterior, DarkStackFlushReason, DarkStackObs, DarkStackWindow, DfdPoseCtx,
    FrameOcclusionCues, SeparateBeliefChannels, SpPoseCtx, CONJ_FG_TILES, MAX_CONJ_BRACKET_PTS,
    MAX_DARK_STACK_K,
};
#[cfg(feature = "alloc")]
pub use controller::BayesAfController;
#[cfg(feature = "alloc")]
pub use park::PreS1ParkObs;
pub use park::{
    OnlineDrCal, OnlineDrCalSnapshot, OnlineDrCalStep, PreS1ParkMode, PreS1ParkPrior,
    PreS1ParkStats, PreS1SceneCandidate, PreS1SceneQuality, PreS1ShrinkageConfig,
    PreS1ShrinkageResult,
};

/// Fast `#![no_std]` central Gaussian probability `P(|Z| <= z) = erf(z / sqrt(2))`
/// (Abramowitz & Stegun 7.1.26, max error `< 1.5e-7`).
#[inline]
pub fn gauss_central_prob(z: f64) -> f64 {
    if z.is_nan() || z <= 0.0 {
        return 0.0;
    }
    if z >= 8.0 {
        return 1.0;
    }
    let x = z * core::f64::consts::FRAC_1_SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    (1.0 - poly * (-x * x).exp()).clamp(0.0, 1.0)
}

/// Exact analytical probability `P(|X| <= radius_um)` for `X ~ N(offset_um, sd_um^2)` (`1.5e-7`
/// max error, pure `no_std`, zero allocation) — used to evaluate sub-grid lock & false-lock mass
/// at a quantized actuator landing pulse without discrete grid-bin aliasing.
#[inline]
pub fn gauss_band_prob(offset_um: f64, radius_um: f64, sd_um: f64) -> f64 {
    if radius_um.is_nan()
        || radius_um <= 0.0
        || !offset_um.is_finite()
        || !sd_um.is_finite()
        || sd_um < 0.0
    {
        return 0.0;
    }
    if !radius_um.is_finite() {
        return 1.0;
    }
    let sd = sd_um.max(1e-9);
    let e = offset_um.abs();
    let signed_erf = |u: f64| {
        if u >= 0.0 {
            gauss_central_prob(u)
        } else {
            -gauss_central_prob(-u)
        }
    };
    (0.5 * (signed_erf((radius_um - e) / sd) + signed_erf((radius_um + e) / sd))).clamp(0.0, 1.0)
}

/// Fixed-capacity ring tracking pre-S1 / preview active motor events over any rolling
/// `PRE_TRIGGER_DUTY_WINDOW_MS` (`10_000 ms`) window.
pub(crate) const PRE_S1_RING_CAP: usize = 16;

/// Rolling coil-duty ledger enforcing `<= PRE_TRIGGER_MAX_DUTY` (`2.5%`) over every trailing
/// `PRE_TRIGGER_DUTY_WINDOW_MS` (`10 s`) window with fail-closed overflow accounting (`#![no_std]`,
/// zero heap; shared by [`BayesAfController`] and [`crate::whole_system::WakeRestGate`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PreS1Ledger {
    pub(crate) stable_ms: f64,
    pub(crate) last_frame_t_ms: Option<f64>,
    pub(crate) last_move_t_ms: Option<f64>,
    pub(crate) ring: [(f64, f64); PRE_S1_RING_CAP],
    pub(crate) ring_head: usize,
    pub(crate) ring_len: usize,
    /// Overflow accumulator for any un-expired active time evicted if `> PRE_S1_RING_CAP` tiny
    /// moves ever occur inside one window (keeps the `<= 2.5%` rolling duty bound fail-closed).
    pub(crate) overflow_active_ms: f64,
    pub(crate) overflow_until_ms: f64,
    pub(crate) moved_this_cycle: bool,
}

impl PreS1Ledger {
    pub(crate) const NEW: Self = Self {
        stable_ms: 0.0,
        last_frame_t_ms: None,
        last_move_t_ms: None,
        ring: [(0.0, 0.0); PRE_S1_RING_CAP],
        ring_head: 0,
        ring_len: 0,
        overflow_active_ms: 0.0,
        overflow_until_ms: f64::NEG_INFINITY,
        moved_this_cycle: false,
    };

    #[inline]
    pub(crate) fn used_in_window_ms(&self, now_ms: f64, window_ms: f64) -> f64 {
        if !now_ms.is_finite() || !window_ms.is_finite() || window_ms <= 0.0 {
            return 0.0;
        }
        let mut sum = if now_ms < self.overflow_until_ms {
            self.overflow_active_ms
        } else {
            0.0
        };
        let mut k = 0usize;
        while k < self.ring_len {
            let idx = (self.ring_head + PRE_S1_RING_CAP - 1 - k) % PRE_S1_RING_CAP;
            let (ev_t, ev_ms) = self.ring[idx];
            if now_ms - ev_t <= window_ms {
                sum += ev_ms;
            }
            k += 1;
        }
        sum
    }

    #[inline]
    pub(crate) fn record_move(&mut self, now_ms: f64, active_ms: f64, window_ms: f64) {
        if !now_ms.is_finite() || !active_ms.is_finite() || !window_ms.is_finite() {
            return;
        }
        let act_ms = active_ms.max(0.0);
        if self.ring_len == PRE_S1_RING_CAP {
            let (old_t, old_ms) = self.ring[self.ring_head];
            let exp_t = old_t + window_ms;
            if now_ms < exp_t {
                let prev = if now_ms < self.overflow_until_ms {
                    self.overflow_active_ms
                } else {
                    0.0
                };
                self.overflow_active_ms = prev + old_ms;
                self.overflow_until_ms = self.overflow_until_ms.max(exp_t);
            }
        } else {
            self.ring_len += 1;
        }
        self.ring[self.ring_head] = (now_ms, act_ms);
        self.ring_head = (self.ring_head + 1) % PRE_S1_RING_CAP;
        self.last_move_t_ms = Some(now_ms);
    }
}

/// Shared `#![no_std]` nominal anti-backlash step count (`0` on low-lash VCM/linear/piezo).
#[inline]
pub(crate) fn actuator_lash_nom(act: &crate::profile::ActuatorSpec) -> i32 {
    if act.requires_anti_backlash() {
        act.nominal_backlash_steps_i32().max(0)
    } else {
        0
    }
}

/// Shared `#![no_std]` backlash-clearing pullback margin covering `±40%` unit tolerance (`0` on VCM).
#[inline]
pub(crate) fn actuator_lash_margin(act: &crate::profile::ActuatorSpec) -> i32 {
    let l = actuator_lash_nom(act);
    if l == 0 {
        0
    } else {
        ((f64::from(l) * 0.45).ceil() as i32).max(2) + 1
    }
}

/// Shared `#![no_std]` Krasnosel'skii-Pokrovskii open-loop actuator pose & one-way backlash planner
/// used identically by [`BayesAfController`] and [`crate::whole_system`] (`WakeRestGate`,
/// `ContinuousAfServo`, `FullPressSnapResolver`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct KpActuatorPose {
    pub(crate) opt_nom_pulse: i32,
    pub(crate) last_cmd_pulse: i32,
    pub(crate) last_dir: crate::types::MotorDir,
    pub(crate) seated_flank: i8,
    pub(crate) pose_init: bool,
    pub(crate) inf_pulse: i32,
    pub(crate) um_per_step: f64,
}

impl KpActuatorPose {
    /// Initializes a pose tracker from a profile's nominal actuator & step pitch, guarding
    /// non-finite or inverted bounds safely.
    pub(crate) fn from_profile(profile: &crate::profile::CameraProfile) -> Self {
        let act = profile.actuator();
        let (p_min, p_max) = ordered_pos_bounds(act);
        let home = act.home_pos_steps.max(p_min).min(p_max);
        let inf = act.infinity_pos_steps.max(p_min).min(p_max);
        let raw_ups = if profile.lens.image_plane_um_per_step.is_finite()
            && profile.lens.image_plane_um_per_step > 0.0
        {
            profile.lens.image_plane_um_per_step
        } else {
            profile.nominal_um_per_step()
        };
        let ups = if raw_ups.is_finite() && raw_ups > 0.0 {
            raw_ups.max(0.05)
        } else {
            1.0
        };
        Self {
            opt_nom_pulse: home,
            last_cmd_pulse: home,
            last_dir: crate::types::MotorDir::Near,
            seated_flank: 1,
            pose_init: false,
            inf_pulse: inf,
            um_per_step: ups,
        }
    }

    #[inline]
    pub(crate) fn clamp_pos(act: &crate::profile::ActuatorSpec, p: i32) -> i32 {
        let (lo, hi) = ordered_pos_bounds(act);
        p.max(lo).min(hi)
    }

    #[inline]
    pub(crate) fn max_slew_sps(
        act: &crate::profile::ActuatorSpec,
        ambient_temp_c: Option<f64>,
    ) -> u16 {
        let max_v = act.max_velocity_sps.max(1);
        let cold_ok = ambient_temp_c.is_some_and(|t| {
            t.is_finite() && act.cold_derate_below_c.is_finite() && t < act.cold_derate_below_c
        });
        let raw = if cold_ok {
            act.cold_max_velocity_sps
        } else {
            act.max_velocity_sps
        };
        raw.max(1).min(max_v)
    }

    #[inline]
    fn play_steps(act: &crate::profile::ActuatorSpec) -> i32 {
        let lash = actuator_lash_nom(act);
        if lash > 0 {
            lash
        } else if act.backlash_steps.is_finite() {
            let r = act.backlash_steps.round();
            if r >= 1.0 {
                1
            } else {
                0
            }
        } else {
            0
        }
    }

    /// Synchronizes open-loop KP play state with observed `(commanded_pulse, motor_dir)`.
    pub(crate) fn sync(
        &mut self,
        act: &crate::profile::ActuatorSpec,
        commanded_pulse: i32,
        motor_dir: crate::types::MotorDir,
    ) {
        let lash = actuator_lash_nom(act);
        let play = Self::play_steps(act);
        if !self.pose_init {
            self.pose_init = true;
            self.last_cmd_pulse = commanded_pulse;
            self.last_dir = motor_dir;
            self.opt_nom_pulse = match motor_dir {
                crate::types::MotorDir::Near => commanded_pulse,
                crate::types::MotorDir::Far => commanded_pulse.saturating_add(play),
            };
            self.seated_flank = if lash == 0 || motor_dir == crate::types::MotorDir::Near {
                1
            } else {
                -1
            };
            return;
        }
        let delta = i64::from(commanded_pulse) - i64::from(self.last_cmd_pulse);
        if delta != 0 {
            let prev_opt = self.opt_nom_pulse;
            let new_dir = if delta > 0 {
                crate::types::MotorDir::Near
            } else {
                crate::types::MotorDir::Far
            };
            self.opt_nom_pulse = match new_dir {
                crate::types::MotorDir::Near => self.opt_nom_pulse.max(commanded_pulse),
                crate::types::MotorDir::Far => {
                    self.opt_nom_pulse.min(commanded_pulse.saturating_add(play))
                }
            };
            let margin = actuator_lash_margin(act);
            self.seated_flank = if lash == 0 {
                1
            } else if new_dir == crate::types::MotorDir::Near {
                if self.seated_flank > 0 || commanded_pulse >= prev_opt.saturating_add(margin) {
                    1
                } else {
                    0
                }
            } else if self.seated_flank < 0
                || commanded_pulse.saturating_add(lash) <= prev_opt.saturating_sub(margin)
            {
                -1
            } else {
                0
            };
            self.last_cmd_pulse = commanded_pulse;
            self.last_dir = new_dir;
        }
    }

    #[inline]
    pub(crate) fn opt_z_um(&self, lash_delta_steps: f64) -> f64 {
        let dp = f64::from(self.opt_nom_pulse) - f64::from(self.inf_pulse);
        let base = dp * self.um_per_step;
        if self.seated_flank < 0 && lash_delta_steps.is_finite() && lash_delta_steps != 0.0 {
            base + lash_delta_steps * self.um_per_step
        } else {
            base
        }
    }

    #[inline]
    pub(crate) fn pose_lash_sigma_um(&self, act: &crate::profile::ActuatorSpec) -> f64 {
        let l = actuator_lash_nom(act);
        if l == 0 || self.seated_flank > 0 {
            0.0
        } else {
            0.26 * f64::from(l) * self.um_per_step
        }
    }

    #[inline]
    pub(crate) fn z_to_opt_pulse(&self, act: &crate::profile::ActuatorSpec, z_um: f64) -> i32 {
        let (p_min, p_max) = ordered_pos_bounds(act);
        let min_opt = p_min
            .saturating_add(actuator_lash_nom(act))
            .min(self.inf_pulse)
            .max(p_min)
            .min(p_max);
        let dp = sat_round_i32(z_um / self.um_per_step.max(1e-6));
        let raw = self.inf_pulse.saturating_add(dp);
        if min_opt <= p_max {
            raw.max(min_opt).min(p_max)
        } else {
            p_max
        }
    }

    /// Plans `(via_pulse, target_pulse)` within `[pos_min_steps, pos_max_steps]` respecting
    /// one-way flank continuation and canonical `Near`-flank pullback seating on reversal.
    pub(crate) fn plan_move_to_z(
        &self,
        act: &crate::profile::ActuatorSpec,
        target_z_um: f64,
        seat_near: bool,
        lash_delta_steps: f64,
    ) -> (Option<i32>, i32) {
        if !target_z_um.is_finite() {
            return (None, Self::clamp_pos(act, self.last_cmd_pulse));
        }
        let (p_min, _p_max) = ordered_pos_bounds(act);
        let lash = actuator_lash_nom(act);
        let target_opt = self.z_to_opt_pulse(act, target_z_um);
        if lash == 0 {
            let play = Self::play_steps(act);
            let cmd = if play > 0 && target_opt < self.last_cmd_pulse {
                target_opt.saturating_sub(play)
            } else {
                target_opt
            };
            return (None, Self::clamp_pos(act, cmd));
        }
        let cur_z = self.opt_z_um(lash_delta_steps);
        let dz_p = sat_round_i32((target_z_um - cur_z) / self.um_per_step.max(1e-6));
        if self.seated_flank < 0 && dz_p < 0 && !seat_near {
            return (
                None,
                Self::clamp_pos(act, self.last_cmd_pulse.saturating_add(dz_p)),
            );
        }
        if self.seated_flank > 0 && target_opt >= self.last_cmd_pulse {
            return (None, Self::clamp_pos(act, target_opt));
        }
        if seat_near {
            let margin = actuator_lash_margin(act);
            let tgt = Self::clamp_pos(act, target_opt);
            if i64::from(tgt) - i64::from(p_min) >= i64::from(lash) + i64::from(margin) {
                let via = crate::types::plan_canonical_near_via(
                    act,
                    self.last_cmd_pulse,
                    self.last_dir,
                    tgt,
                    margin,
                );
                return (via, tgt);
            }
        }
        if target_opt < self.opt_nom_pulse {
            (None, Self::clamp_pos(act, target_opt.saturating_sub(lash)))
        } else {
            (None, Self::clamp_pos(act, target_opt))
        }
    }

    /// Predicts nominal optical landing pulse after executing `(via, target_pulse)`.
    #[inline]
    pub(crate) fn predict_landing_opt_pulse(
        &self,
        act: &crate::profile::ActuatorSpec,
        via: Option<i32>,
        target_pulse: i32,
    ) -> i32 {
        let play = Self::play_steps(act);
        let step_play = |cur_cmd: i32, cur_opt: i32, cmd: i32| -> (i32, i32) {
            if cmd > cur_cmd {
                (cmd, cur_opt.max(cmd))
            } else if cmd < cur_cmd {
                (cmd, cur_opt.min(cmd.saturating_add(play)))
            } else {
                (cur_cmd, cur_opt)
            }
        };
        let tgt = Self::clamp_pos(act, target_pulse);
        let (mut cur_cmd, mut cur_opt) = (self.last_cmd_pulse, self.opt_nom_pulse);
        if let Some(vp) = via {
            let v = Self::clamp_pos(act, vp);
            if v != cur_cmd && v != tgt {
                (cur_cmd, cur_opt) = step_play(cur_cmd, cur_opt, v);
            }
        }
        step_play(cur_cmd, cur_opt, tgt).1
    }

    /// Applies an emitted `(via, target)` command directly to open-loop KP state.
    pub(crate) fn commit_move(
        &mut self,
        act: &crate::profile::ActuatorSpec,
        via: Option<i32>,
        target_pulse: i32,
    ) {
        let tgt = Self::clamp_pos(act, target_pulse);
        if let Some(vp) = via {
            let v = Self::clamp_pos(act, vp);
            let v_dir = if v >= self.last_cmd_pulse {
                crate::types::MotorDir::Near
            } else {
                crate::types::MotorDir::Far
            };
            self.sync(act, v, v_dir);
        }
        let f_dir = if tgt >= self.last_cmd_pulse {
            crate::types::MotorDir::Near
        } else {
            crate::types::MotorDir::Far
        };
        self.sync(act, tgt, f_dir);
    }

    /// Computes exact `(active_ms, energy_mj)` in SI milliseconds and millijoules for `(via, tgt)`
    /// at `max_pps` using [`crate::readout::pre_trigger_move_energy`] (`1 mWh == 3_600 mJ`).
    pub(crate) fn move_time_and_energy_mj(
        &self,
        act: &crate::profile::ActuatorSpec,
        via: Option<i32>,
        target_pulse: i32,
        max_pps: u16,
    ) -> (f64, f64) {
        let pwr_ok = act.drive_power_mw.is_finite() && act.drive_power_mw >= 0.0;
        let ramp_ok = act.ramp_ms().is_finite() && act.settle_ms().is_finite();
        if !ramp_ok {
            return (0.0, 0.0);
        }
        let tgt = Self::clamp_pos(act, target_pulse);
        let leg = |a: i32, b: i32| -> (f64, f64) {
            let dp = a.abs_diff(b);
            if dp == 0 {
                return (0.0, 0.0);
            }
            let (ms, mwh) = crate::readout::pre_trigger_move_energy(act, dp, max_pps);
            let ms_clean = if ms.is_finite() && ms > 0.0 { ms } else { 0.0 };
            let mj_clean = if pwr_ok && mwh.is_finite() && mwh > 0.0 {
                mwh * 3_600.0
            } else {
                0.0
            };
            (ms_clean, mj_clean)
        };
        if let Some(vp) = via {
            let v = Self::clamp_pos(act, vp);
            if v != self.last_cmd_pulse && v != tgt {
                let (t1, e1) = leg(self.last_cmd_pulse, v);
                let (t2, e2) = leg(v, tgt);
                return (t1 + t2, e1 + e2);
            }
        }
        leg(self.last_cmd_pulse, tgt)
    }
}

#[inline]
pub(crate) fn ordered_pos_bounds(act: &crate::profile::ActuatorSpec) -> (i32, i32) {
    if act.pos_min_steps <= act.pos_max_steps {
        (act.pos_min_steps, act.pos_max_steps)
    } else {
        (act.pos_max_steps, act.pos_min_steps)
    }
}

#[inline]
pub(crate) fn sat_round_i32(x: f64) -> i32 {
    if !x.is_finite() {
        return 0;
    }
    let r = x.round();
    if r <= f64::from(i32::MIN + 1) {
        i32::MIN + 1
    } else if r >= f64::from(i32::MAX - 1) {
        i32::MAX - 1
    } else {
        r as i32
    }
}

// =============================================================================
// Multi-rate `FrameAfController` implementation (14-regime + real-image 2D RGB-D)
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profiles::{ALL, REF_COMPACT_CDAF, REF_FF_DUALPIXEL, RICOH_GR4};

    #[test]
    fn posterior_multimodal_periodic_and_calibrated_mass() {
        let mut p = BayesPosterior1D::new(0.0, 2_000.0);
        // Trimodal periodic correlation profile centered at z_lens = 500 with peaks at -180, 0, +180.
        let mut taps = [0.05f32; PHASE_CORR_TAPS];
        let step_um = 30.0f32;
        for (j, slot) in taps.iter_mut().enumerate() {
            let lag = (j as isize - 24) as f64 * f64::from(step_um);
            let m0 = 0.85 * (-0.5 * ((lag - 180.0) / 36.0).powi(2)).exp();
            let m1 = 0.80 * (-0.5 * (lag / 36.0).powi(2)).exp();
            let m2 = 0.78 * (-0.5 * ((lag + 180.0) / 36.0).powi(2)).exp();
            *slot = (0.04 + m0 + m1 + m2).min(0.98) as f32;
        }
        let mask = (1u64 << PHASE_CORR_TAPS) - 1;
        p.update_phase_taps(PhaseTapUpdate {
            z_lens_um: 500.0,
            taps: &taps,
            valid_mask: mask,
            lag_step_um: 30.0,
            tap_noise_sigma: 0.05,
            sec_peak_ratio: 0.94,
            sat_fraction: 0.0,
            pos_sigma_um: 5.0,
            slope_tol: 0.08,
            gain_est: 1.0,
        });
        let s = p.summarize(32.0, 53.0, 84.0);
        assert!(
            s.second_mode_um.is_some() && s.second_mode_ratio > 0.55,
            "periodic secondary peaks must keep posterior multimodal: {s:?}"
        );
        assert!(
            s.mass_in_crit < 0.55 && s.mass_outside_fl > 0.35,
            "multimodal periodic posterior must never collapse to high P_coc: {s:?}"
        );
    }

    #[test]
    fn specular_saturation_inflates_posterior_uncertainty() {
        let mut clean = BayesPosterior1D::new(0.0, 2_000.0);
        let mut clipped = BayesPosterior1D::new(0.0, 2_000.0);
        let mut taps = [0.02f32; PHASE_CORR_TAPS];
        for (j, slot) in taps.iter_mut().enumerate() {
            let lag = (j as isize - 24) as f64 * 25.0;
            *slot = (0.85 * (-0.5 * ((lag - 100.0) / 30.0).powi(2)).exp()) as f32;
        }
        let mask = (1u64 << PHASE_CORR_TAPS) - 1;
        let base_upd = PhaseTapUpdate {
            z_lens_um: 400.0,
            taps: &taps,
            valid_mask: mask,
            lag_step_um: 25.0,
            tap_noise_sigma: 0.05,
            sec_peak_ratio: 0.15,
            sat_fraction: 0.0,
            pos_sigma_um: 4.0,
            slope_tol: 0.08,
            gain_est: 1.0,
        };
        clean.update_phase_taps(base_upd);
        clipped.update_phase_taps(PhaseTapUpdate {
            sat_fraction: 0.75,
            ..base_upd
        });
        let sc = clean.summarize(32.0, 53.0, 84.0);
        let ss = clipped.summarize(32.0, 53.0, 84.0);
        assert!(
            ss.entropy_nats > sc.entropy_nats && ss.mass_in_crit < sc.mass_in_crit,
            "saturated pixels must inflate posterior entropy: clean={sc:?}, clipped={ss:?}"
        );
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn low_power_and_cdaf_only_and_vcm_invariants() {
        for p in ALL {
            let lp = BayesAfController::for_mode(p, OperatingMode::LowPower);
            assert!(!lp.config().pre_s1_enabled());
        }
        // VCM skips anti-backlash reversal; CDAF-only disables phase stacking cleanly.
        let vcm = BayesAfController::for_profile_alpha(&REF_FF_DUALPIXEL, 0.8);
        assert_eq!(vcm.lash_nom(), 0);
        let (via, _) = vcm.plan_move_to_z(100.0, true);
        assert!(via.is_none(), "low-lash VCM must never emit anti-lash via");

        let cdaf = BayesAfController::for_profile_alpha(&REF_COMPACT_CDAF, 0.6);
        assert!(cdaf.roi_no_pdaf);
        #[cfg(feature = "alloc")]
        {
            assert!(!cdaf.supports_pre_s1_mode0());
            assert_eq!(cdaf.phase_strip_stack_cap(), 1);
            assert!(!cdaf.uses_core3_subject_prior());
            let mut forced = BayesAfController::new(&RICOH_GR4, BayesAfConfig::with_pre_s1(0.6));
            assert!(forced.supports_pre_s1_mode0());
            FrameAfController::reset(
                &mut forced,
                &FrameControllerContext {
                    base: ControllerContext::new(&RICOH_GR4)
                        .with_operating_mode(OperatingMode::LowPower),
                    ..FrameControllerContext::wide_open(&RICOH_GR4)
                },
            );
            assert!(!forced.supports_pre_s1_mode0());
        }
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn backlash_canonical_seating_and_cold_derating() {
        let mut c = BayesAfController::for_profile_alpha(&RICOH_GR4, 0.7);
        c.sync_pose(250, MotorDir::Near);
        // On GR IV (`Near` = increasing pulse, `Far` = decreasing pulse), moving `250 -> 180`
        // (Far) overshoots below `180` via `via_pulse < tgt` and returns on the canonical `Near`
        // flank, while moving `250 -> 320` (Near) continues directly with `via_pulse == None`.
        let step_um = c.um_per_step;
        let (via_far, tgt_far) = c.plan_move_to_z(f64::from(180 - c.inf_pulse) * step_um, true);
        assert!(
            via_far.is_some_and(|v| v < tgt_far) && tgt_far == 180,
            "Far reversal on stepper must overshoot & return Near: via={via_far:?}, tgt={tgt_far}"
        );
        let (via_near, tgt_near) = c.plan_move_to_z(f64::from(320 - c.inf_pulse) * step_um, true);
        assert!(via_near.is_none() && tgt_near == 320);

        let cold = BayesAfController::for_profile_alpha(&RICOH_GR4, 0.7).with_ambient_temp_c(-10.0);
        assert!(
            cold.max_slew_sps() < c.max_slew_sps(),
            "sub-zero ambient must derate max stepper rate: cold={} vs warm={}",
            cold.max_slew_sps(),
            c.max_slew_sps()
        );
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn pre_s1_zero_when_disabled_and_duty_capped_when_enabled() {
        use alloc::vec;
        let mk_obs = |t_ms: f64, cmd_p: i32, defocus_um: f64, gyro: f64| -> AfFrameObs {
            let zone = PdafZoneSample {
                zone_id: 4,
                in_pdaf_region: true,
                phase_defocus_um: defocus_um,
                confidence: 0.92,
                contrast_l: 18.0,
                contrast_r: 18.0,
                sigma_um: 6.0,
                pkr: 3.4,
                hv_ratio: 0.7,
                clipped_fraction: 0.0,
                roi_weight: 1.0,
            };
            AfFrameObs {
                obs: AfObservation {
                    timestamp_ms: t_ms,
                    commanded_pulse: cmd_p,
                    motor_dir: MotorDir::Near,
                    roi_norm: [0.5, 0.5],
                    pdaf_zones: vec![zone],
                    cdaf: CdafSample {
                        fv_hi: 0.04,
                        fv_lo: 0.06,
                        luma: 0.35,
                        noise_floor_est: 1e-4,
                        detail: None,
                    },
                    ev: 9.0,
                    iso: 200,
                    exposure_us: 8_000,
                    frame_dt_ms: 16.67,
                    coadded_frames: 1,
                    gyro_rad_s: [gyro, 0.0],
                    aperture_f: 2.8,
                    subject_hint: None,
                },
                sensor_mode: SensorReadoutMode::Sm9Lv60,
                svr: 0,
                pdaf_enabled: true,
                is_pre_s1_cached: true,
                frame_age_ms: 8.0,
                af_aperture_f: 2.8,
                shooting_aperture_f: 2.8,
                in_motion_blur_um: 0.0,
                lens_velocity_pps: 0.0,
                caf_gain_q13: [8_192; 4],
                corr_curve: None,
                zaf_profile: None,
                zaf_raw: None,
                subject_prior: None,
            }
        };

        // 1. `s1_only` must produce strictly zero pre-S1 commands (`0` moves, `0%` duty).
        let mut s1 = BayesAfController::new(&RICOH_GR4, BayesAfConfig::s1_only(0.6));
        FrameAfController::reset(&mut s1, &FrameControllerContext::wide_open(&RICOH_GR4));
        assert!(!s1.supports_pre_s1_mode0());
        for k in 0..120 {
            let t = -2_000.0 + (k as f64) * 16.67;
            assert!(s1.observe_pre_s1(&mk_obs(t, 200, 180.0, 0.0)).is_none());
        }

        // 2. `with_pre_s1` suppresses all actuation during gyro panning and stays strictly below
        //    `PRE_TRIGGER_MAX_DUTY` (`2.5%`) and `PRE_TRIGGER_MIN_PERIOD_MS` under frequent steps.
        let mut pre = BayesAfController::new(&RICOH_GR4, BayesAfConfig::with_pre_s1(0.6));
        FrameAfController::reset(&mut pre, &FrameControllerContext::wide_open(&RICOH_GR4));
        for k in 0..60 {
            let t = -3_000.0 + (k as f64) * 16.67;
            assert!(
                pre.observe_pre_s1(&mk_obs(t, 200, 180.0, 1.1)).is_none(),
                "gyro pan must block pre-S1 actuation"
            );
        }
        let mut cmd_p = 200i32;
        let mut moves: alloc::vec::Vec<(f64, f64)> = alloc::vec::Vec::new();
        for k in 0..240 {
            let t = -2_000.0 + (k as f64) * 16.67;
            let dz = if (k / 20) % 2 == 0 { 180.0 } else { -180.0 };
            if let Some(m) = pre.observe_pre_s1(&mk_obs(t, cmd_p, dz, 0.02)) {
                if let Some(&(prev_t, _)) = moves.last() {
                    assert!(t - prev_t + 1e-6 >= PRE_TRIGGER_MIN_PERIOD_MS);
                }
                let dp = (m.target_pulse - cmd_p).unsigned_abs()
                    + m.via_pulse.map_or(0, |v| {
                        (v - cmd_p).unsigned_abs() + (m.target_pulse - v).unsigned_abs()
                    });
                let (act_ms, _) = pre_trigger_move_energy(RICOH_GR4.actuator(), dp, m.max_pps);
                moves.push((t, act_ms));
                let win_ms: f64 = moves
                    .iter()
                    .filter(|&&(mt, _)| t - mt <= PRE_TRIGGER_DUTY_WINDOW_MS)
                    .map(|&(_, ms)| ms)
                    .sum();
                assert!(
                    win_ms <= PRE_TRIGGER_MAX_DUTY * PRE_TRIGGER_DUTY_WINDOW_MS + 1e-6,
                    "pre-S1 rolling duty exceeded cap: {win_ms} ms"
                );
                cmd_p = m.target_pulse;
            }
        }
        assert!(!moves.is_empty(), "pre-S1 must actuate on steady target");
    }

    #[test]
    fn gauss_and_interp_tap_guard_non_finite_inputs() {
        assert_eq!(gauss_central_prob(f64::NAN), 0.0);
        assert_eq!(gauss_central_prob(f64::NEG_INFINITY), 0.0);
        assert_eq!(gauss_central_prob(-1.0), 0.0);
        assert_eq!(gauss_central_prob(0.0), 0.0);
        assert_eq!(gauss_central_prob(f64::INFINITY), 1.0);

        assert_eq!(gauss_band_prob(2.0, 10.0, f64::NAN), 0.0);
        assert_eq!(gauss_band_prob(2.0, 10.0, f64::INFINITY), 0.0);
        assert_eq!(gauss_band_prob(2.0, 10.0, f64::NEG_INFINITY), 0.0);
        assert_eq!(gauss_band_prob(2.0, 10.0, -1.0), 0.0);
        assert_eq!(gauss_band_prob(f64::NAN, 10.0, 3.0), 0.0);
        assert_eq!(gauss_band_prob(2.0, f64::NAN, 3.0), 0.0);
        assert_eq!(gauss_band_prob(2.0, f64::NEG_INFINITY, 3.0), 0.0);
        assert_eq!(gauss_band_prob(2.0, f64::INFINITY, 3.0), 1.0);
        assert!((gauss_band_prob(2.0, 10.0, 0.0) - 1.0).abs() < 1e-6);
        assert_eq!(gauss_band_prob(12.0, 10.0, 0.0), 0.0);

        let mut taps = [0.5f32; PHASE_CORR_TAPS];
        taps[24] = f32::NAN;
        taps[25] = 0.75;
        let v = interp_tap(&taps, !0u64, 24, 0.4);
        assert!((v - 0.75).abs() < 1e-6, "NaN tap must be skipped, got {v}");
        taps[25] = f32::INFINITY;
        assert_eq!(interp_tap(&taps, !0u64, 24, 0.4), -1.0);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn frame_move_via_and_landing_predictor_preserve_exact_backlash_pose() {
        use crate::profile::OperatingMode;
        use crate::profiles::{RICOH_GR3, RICOH_GR4};
        use crate::readout::{
            AfFrameObs, FrameAfCommand, FrameAfController, FrameControllerContext,
            SensorReadoutMode,
        };
        use crate::types::{AfObservation, CdafSample, MotorDir};

        // Exact P1-1 regression oracle on GR IV (10p lash, 6p margin) and GR III (28p lash):
        // seated on Near flank at pulse 100, command a seated 10-pulse Far step to 90 via pullback.
        for prof in [&RICOH_GR4, &RICOH_GR3] {
            let mut ctrl = BayesAfController::new(prof, BayesAfConfig::s1_only(0.6));
            let ctx = FrameControllerContext::for_profile(prof, 2.8, 30.0);
            FrameAfController::reset(&mut ctrl, &ctx);
            ctrl.sync_pose(100, MotorDir::Near);
            assert_eq!(ctrl.opt_nom_pulse, 100);
            assert_eq!(ctrl.seated_flank, 1);

            let target_z = f64::from(90 - ctrl.inf_pulse) * ctrl.um_per_step;
            let (via, tgt) = ctrl.plan_move_to_z(target_z, true);
            assert_eq!(tgt, 90);
            assert!(via.is_some_and(|v| v < 90));
            assert_eq!(ctrl.predict_landing_opt_pulse(via, tgt), 90);

            let cmd = ctrl.emit_frame_move(via, tgt, 1200, false, None);
            assert!(matches!(
                cmd,
                FrameAfCommand::MoveVia {
                    target_pulse: 90,
                    ..
                }
            ));
            // Next frame after plant finishes both MoveVia legs (`motor == opt == 90`, `Near`):
            ctrl.sync_pose(90, MotorDir::Near);
            assert_eq!(
                ctrl.opt_nom_pulse, 90,
                "{}: MoveVia must land opt_nom_pulse == 90 (0 backlash offset)",
                prof.id
            );
            assert_eq!(
                ctrl.seated_flank, 1,
                "{}: MoveVia must finish seated on Near flank (+1)",
                prof.id
            );

            // Single-leg Far fallback (near pos_min_steps or unseated `via = None`) must include
            // `+lash_nom()` in `predict_landing_opt_pulse` (P3-2).
            let (via1, tgt1) =
                ctrl.plan_move_to_z(f64::from(80 - ctrl.inf_pulse) * ctrl.um_per_step, false);
            assert!(via1.is_none());
            assert_eq!(tgt1, 80 - ctrl.lash_nom());
            assert_eq!(ctrl.predict_landing_opt_pulse(None, tgt1), 80);
        }

        // Custom `ctx.inf_pulse` re-sizes posterior domain in `FrameAfController::reset` (P2-4).
        let mut ctrl = BayesAfController::new(&RICOH_GR4, BayesAfConfig::with_pre_s1(0.6));
        let mut ctx = FrameControllerContext::for_profile(&RICOH_GR4, 2.8, 30.0);
        ctx.inf_pulse = RICOH_GR4.actuator().infinity_pos_steps + 25;
        FrameAfController::reset(&mut ctrl, &ctx);
        let expect_max =
            f64::from(RICOH_GR4.actuator().pos_max_steps - ctx.inf_pulse) * ctrl.um_per_step;
        assert!((ctrl.posterior.z_max_um() - expect_max).abs() < 1e-6);

        // `LowPower -> Normal` transition preserves caller's `cfg.pre_s1_tracking` (P3-2).
        ctx.base.operating_knob = Some(OperatingKnob::from_mode(OperatingMode::LowPower));
        FrameAfController::reset(&mut ctrl, &ctx);
        assert!(!ctrl.supports_pre_s1_mode0());
        assert!(ctrl.cfg.pre_s1_tracking);
        ctx.base.operating_knob = Some(OperatingKnob::from_mode(OperatingMode::Balanced));
        FrameAfController::reset(&mut ctrl, &ctx);
        assert!(ctrl.supports_pre_s1_mode0());

        // Gyro pan during pre-S1 live view flushes accumulated posterior mass to uniform (P2-4).
        ctrl.posterior
            .update_phase_point(420.0, 8.0, 12.0, true, 1.0);
        assert!(ctrl.posterior.summarize(30.0, 50.0, 80.0).mass_in_crit > 0.50);
        let pan_obs = AfFrameObs {
            obs: AfObservation {
                timestamp_ms: -500.0,
                commanded_pulse: 120,
                motor_dir: MotorDir::Near,
                roi_norm: [0.5, 0.5],
                pdaf_zones: alloc::vec::Vec::new(),
                cdaf: CdafSample {
                    fv_hi: 0.04,
                    fv_lo: 0.06,
                    luma: 0.35,
                    noise_floor_est: 1e-4,
                    detail: None,
                },
                ev: 9.0,
                iso: 200,
                exposure_us: 8_000,
                frame_dt_ms: 16.67,
                coadded_frames: 1,
                gyro_rad_s: [1.2, 0.0],
                aperture_f: 2.8,
                subject_hint: None,
            },
            sensor_mode: SensorReadoutMode::Sm9Lv60,
            svr: 0,
            pdaf_enabled: true,
            is_pre_s1_cached: true,
            frame_age_ms: 8.0,
            af_aperture_f: 2.8,
            shooting_aperture_f: 2.8,
            in_motion_blur_um: 0.0,
            lens_velocity_pps: 0.0,
            caf_gain_q13: [8_192; 4],
            corr_curve: None,
            zaf_profile: None,
            zaf_raw: None,
            subject_prior: None,
        };
        assert!(ctrl.observe_pre_s1(&pan_obs).is_none());
        assert!(ctrl.posterior.summarize(30.0, 50.0, 80.0).mass_in_crit < 0.05);

        // Rolling 10 s pre-S1 duty ledger never exceeds cap and recovers after 10 s (P2-4).
        let mut ledger = PreS1Ledger::NEW;
        for i in 0..20 {
            let t = (i as f64) * 200.0;
            ledger.record_move(t, 12.0, 10_000.0);
        }
        assert!((ledger.used_in_window_ms(4_000.0, 10_000.0) - 240.0).abs() < 1e-9);
        assert_eq!(ledger.used_in_window_ms(20_000.0, 10_000.0), 0.0);
    }
}
