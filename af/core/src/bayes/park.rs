//! Camera-agnostic, `#![no_std]`, zero-ML opt-in classical extensions for
//! [`BayesAfController`]:
//!
//! 1. [`PreS1ParkMode`]: zero-FLOP, optics-only pre-S1 resting prior derived
//!    strictly from [`LensSpec`] (`focal_length_mm`, active `f_number`,
//!    `coc_standard_um`, `min_focus_distance_m()`) and actuator stroke — zero
//!    hardcoded scene distances or camera-specific constants. Reuses the exact
//!    Laplace expected-travel-gain vs net-extra-`mWh` deadband, `<= 2.5%`
//!    rolling 10 s coil-duty cap, and gyro/scene-jump whip-pan flush, and never
//!    grants a 1-frame post-pre-S1 lock bonus.
//! 2. [`OnlineDrCal`]: opt-in 2-step observable
//!    `(dp_cmd, d_obs_t, d_obs_t1, reversal)` sequential conjugate-Gaussian
//!    phase-gain and backlash-delta updater (zero hidden tolerance access).
//!
//! When disabled (the default), neither extension is allocated or touched and
//! [`BayesAfController`] stays bit-identical to its prior zero-ML path.

#![forbid(unsafe_code)]

use super::afqw::expected_laplace_dist_gain_um;
#[cfg(feature = "alloc")]
use super::afqw::{AfqwFusionConfig, AfqwFusionDecision, AfqwSceneSignature, LaplaceMoveReq};
#[cfg(feature = "alloc")]
use super::controller::BayesAfController;
#[cfg(feature = "alloc")]
use super::GYRO_PAN_GATE_RAD_S;
use crate::math::ln_f64;
#[cfg(not(feature = "std"))]
use crate::math::FloatExt;
use crate::profile::LensSpec;
#[cfg(feature = "alloc")]
use crate::readout::{PRE_TRIGGER_MIN_PERIOD_MS, PRE_TRIGGER_MIN_STABLE_MS};
#[cfg(feature = "alloc")]
use crate::types::MotorDir;
#[cfg(feature = "alloc")]
use crate::{AfFrameObs, PreTriggerMotorCmd};
use core::f64::consts::LN_2;
use serde::{Deserialize, Serialize};

/// Opt-in zero-ML, zero-FLOP optics-derived pre-S1 resting prior.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreS1ParkMode {
    /// Disabled (default; preserves bit-exact baseline behavior).
    #[default]
    Off,
    /// Exact thin-lens hyperfocal extension `z_H = ext(H(f, N, c_std))` with
    /// dispersion `0.5 * (sqrt(z_H * z_mfd) - z_H)` (floored at `z_H`).
    Hyperfocal,
    /// L1-optimal median of the half-power prior `p(z) ∝ z^{-3/2}`
    /// (`p(s) ∝ s^{-1/2}`, bridging uniform-in-distance and Jeffreys
    /// log-distance) on `[z_H, z_mfd]`, with exact Laplace-matched
    /// interquartile scale `b = (z_q75 - z_q25) / (2 ln 2)`.
    ExpectedTravel,
    /// L1-optimal median `sqrt(z_H * z_mfd)` of the scale-invariant Jeffreys
    /// prior `p(z) ∝ 1/z` on `[z_H, z_mfd]`, with exact Laplace-matched
    /// median-absolute-deviation scale `b = m * (r - 1) / ((r + 1) ln 2)`
    /// where `r = (z_mfd / z_H)^{1/2}` (`P(|Z - m| <= d) = 0.5`).
    LogDistance,
}

/// Optics-derived `(z_park_um, b_um)` Laplace resting prior in image-plane `µm`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PreS1ParkPrior {
    /// Target resting focus extension from infinity (`µm`).
    pub z_park_um: f64,
    /// Laplace scale parameter (`µm`, strictly positive).
    pub b_um: f64,
    /// Hyperfocal focus extension `z_H` (`µm`).
    pub z_hyperfocal_um: f64,
    /// Clamped minimum-focus-distance extension `z_mfd` (`µm`).
    pub z_mfd_um: f64,
}

impl PreS1ParkMode {
    /// Stable lowercase identifier for CLI/JSON reporting.
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Hyperfocal => "hyperfocal",
            Self::ExpectedTravel => "expected_travel",
            Self::LogDistance => "log_distance",
        }
    }

    /// Computes the pure-optics resting prior for `lens` at `f_number` and
    /// image-plane actuator `stroke_um`. Returns `None` when `Off` or when
    /// inputs are non-finite / degenerate.
    pub fn prior_for_lens(
        self,
        lens: &LensSpec,
        f_number: f64,
        stroke_um: f64,
    ) -> Option<PreS1ParkPrior> {
        if self == Self::Off {
            return None;
        }
        if !lens.focal_length_mm.is_finite()
            || lens.focal_length_mm <= 0.0
            || !lens.coc_standard_um.is_finite()
            || lens.coc_standard_um <= 0.0
            || !lens.min_focus_distance_mm.is_finite()
            || lens.min_focus_distance_mm <= lens.focal_length_mm
            || !f_number.is_finite()
            || !stroke_um.is_finite()
            || stroke_um <= 0.0
        {
            return None;
        }
        let n = lens.clamp_f_number(f_number);
        let coc = lens.coc_standard_um;
        let h_m = lens.hyperfocal_m(n, coc);
        let z_h_raw = lens.extension_um(h_m);
        let z_mfd_raw = lens.extension_um(lens.min_focus_distance_m());
        if !z_h_raw.is_finite() || !z_mfd_raw.is_finite() || z_h_raw <= 0.0 || z_mfd_raw <= 0.0 {
            return None;
        }
        let z_mfd = z_mfd_raw.min(stroke_um);
        let z_h = z_h_raw.min(z_mfd);
        let (z_park, b_um) = match self {
            Self::Off => return None,
            Self::Hyperfocal => {
                let z_geom = (z_h * z_mfd).sqrt();
                let b = (0.5 * (z_geom - z_h)).max(z_h);
                (z_h, b)
            }
            Self::ExpectedTravel => {
                // CDF of p(z) ∝ z^{-3/2} on [z_h, z_mfd]:
                // u(q) = u0 + q * (u1 - u0), z(q) = 1 / u(q)^2.
                let u0 = 1.0 / z_h.sqrt();
                let u1 = 1.0 / z_mfd.sqrt();
                let u25 = u0 + 0.25 * (u1 - u0);
                let u50 = 0.5 * (u0 + u1);
                let u75 = u0 + 0.75 * (u1 - u0);
                let z25 = 1.0 / (u25 * u25);
                let z50 = 1.0 / (u50 * u50);
                let z75 = 1.0 / (u75 * u75);
                let b = ((z75 - z25) / (2.0 * LN_2)).max(z_h);
                (z50, b)
            }
            Self::LogDistance => {
                let z_med = (z_h * z_mfd).sqrt();
                let r = (z_mfd / z_h).max(1.0).sqrt();
                let mad_med = z_med * (r - 1.0) / (r + 1.0);
                let b = (mad_med / LN_2).max(z_h);
                (z_med, b)
            }
        };
        Some(PreS1ParkPrior {
            z_park_um: z_park.clamp(0.0, stroke_um),
            b_um: b_um.max(1e-3),
            z_hyperfocal_um: z_h,
            z_mfd_um: z_mfd,
        })
    }
}

/// Camera-agnostic, DoF- and optics-prior-normalized empirical-Bayes pre-S1
/// shrinkage parameters blending a calibrated monocular `Scene` prediction with
/// [`PreS1ParkPrior`].
///
/// Only departs from the zero-FLOP optics park `(z_park_um, b_um)` when the
/// scene head's quality-adjusted dispersion strictly contracts `b_um` by at least
/// `min_info_gain_*_nats` AND the precision-shrunk posterior median improves
/// expected Laplace travel utility over `z_park_um` by at least
/// `min_utility_gain_*_dof * r_crit_um` (plus any net-extra slew energy cost).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PreS1ShrinkageConfig {
    /// Minimum posterior contraction `ln(b_optics / b_scene_eff)` inside PDAF (`[0.0, 3.0]`).
    pub min_info_gain_pdaf_nats: f64,
    /// Minimum posterior contraction `ln(b_optics / b_scene_eff)` on `!has_pdaf` (`[0.0, 3.0]`).
    pub min_info_gain_no_pdaf_nats: f64,
    /// Minimum expected Laplace travel gain over `z_park_um` inside PDAF (`r_crit_um` units, `[0.0, 20.0]`).
    pub min_utility_gain_pdaf_dof: f64,
    /// Minimum expected Laplace travel gain over `z_park_um` on `!has_pdaf` (`r_crit_um` units, `[0.0, 20.0]`).
    pub min_utility_gain_no_pdaf_dof: f64,
    /// Asymmetric dispersion multiplier (`[1.0, 4.0]`) applied on `!has_pdaf` when
    /// `z_scene_um > z_park_um`, penalizing upper-tail macro pulls off hyperfocal/expected-travel DoF.
    pub no_pdaf_near_sigma_mult: f64,
    /// Heavy-tailed Student-t/Cauchy prior-predictive tempering coefficient (`[0.0, 2.0]`)
    /// downweighting `tau_scene` by `1 / (1 + c * (|z_s - z_0| / b_0)^2)`.
    pub outlier_temper: f64,
    /// Weight on observable foreground/background bimodality in scene confidence (`[0.0, 0.95]`).
    pub bimodal_discount: f64,
    /// Weight on observable specular/low-texture cue in scene confidence (`[0.0, 0.95]`).
    pub spec_lowt_discount: f64,
}

impl Default for PreS1ShrinkageConfig {
    fn default() -> Self {
        Self::balanced()
    }
}

impl PreS1ShrinkageConfig {
    /// Balanced camera-agnostic empirical-Bayes shrinkage defaults.
    pub const fn balanced() -> Self {
        Self {
            min_info_gain_pdaf_nats: 0.05,
            min_info_gain_no_pdaf_nats: 0.08,
            min_utility_gain_pdaf_dof: 0.55,
            min_utility_gain_no_pdaf_dof: 0.65,
            no_pdaf_near_sigma_mult: 1.18,
            outlier_temper: 0.15,
            bimodal_discount: 0.55,
            spec_lowt_discount: 0.45,
        }
    }

    /// Validates all parameters fail-closed at configuration boundaries.
    pub fn is_valid(&self) -> bool {
        self.min_info_gain_pdaf_nats.is_finite()
            && (0.0..=3.0).contains(&self.min_info_gain_pdaf_nats)
            && self.min_info_gain_no_pdaf_nats.is_finite()
            && (0.0..=3.0).contains(&self.min_info_gain_no_pdaf_nats)
            && self.min_utility_gain_pdaf_dof.is_finite()
            && (0.0..=20.0).contains(&self.min_utility_gain_pdaf_dof)
            && self.min_utility_gain_no_pdaf_dof.is_finite()
            && (0.0..=20.0).contains(&self.min_utility_gain_no_pdaf_dof)
            && self.no_pdaf_near_sigma_mult.is_finite()
            && (1.0..=4.0).contains(&self.no_pdaf_near_sigma_mult)
            && self.outlier_temper.is_finite()
            && (0.0..=2.0).contains(&self.outlier_temper)
            && self.bimodal_discount.is_finite()
            && (0.0..=0.95).contains(&self.bimodal_discount)
            && self.spec_lowt_discount.is_finite()
            && (0.0..=0.95).contains(&self.spec_lowt_discount)
    }
}

/// Strictly observable confidence and non-bimodal/non-specular quality cues for
/// a monocular `Scene` prediction entering [`PreS1ParkPrior::shrink_scene`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PreS1SceneQuality {
    /// Calibrated scene confidence in `[0, 1]` (`1.0` when already absorbed into `b_scene_um`).
    pub conf: f64,
    /// Observable foreground/background bimodality probability in `[0, 1]`.
    pub p_bimodal: f64,
    /// Observable specular-highlight or low-texture probability in `[0, 1]`.
    pub p_spec_lowt: f64,
}

impl PreS1SceneQuality {
    /// Neutral quality cues when auxiliary scene heads are absent (e.g. `AFQW v1` `H3_scene`).
    pub const UNIT: Self = Self {
        conf: 1.0,
        p_bimodal: 0.0,
        p_spec_lowt: 0.0,
    };

    /// Computes effective precision multiplier `q in [0, 1]` under `cfg`.
    #[inline]
    pub fn precision_factor(self, cfg: &PreS1ShrinkageConfig) -> f64 {
        if !self.conf.is_finite() || !self.p_bimodal.is_finite() || !self.p_spec_lowt.is_finite() {
            return 0.0;
        }
        let c = self.conf.clamp(0.0, 1.0);
        let b = 1.0 - cfg.bimodal_discount * self.p_bimodal.clamp(0.0, 1.0);
        let s = 1.0 - cfg.spec_lowt_discount * self.p_spec_lowt.clamp(0.0, 1.0);
        (c * b * s).clamp(0.0, 1.0)
    }
}

/// Input scene observation (in focus-extension `µm` from infinity) for
/// [`PreS1ParkPrior::shrink_scene`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreS1SceneCandidate {
    /// Predicted scene focus extension from infinity (`µm`).
    pub z_scene_um: f64,
    /// Calibrated scene dispersion (`µm`, including any unseated pose backlash).
    pub b_scene_um: f64,
    /// Maximum admissible scene dispersion (`µm`; e.g. `pre_s1_max_sigma_um`).
    pub max_scene_sigma_um: f64,
    /// Observable confidence / bimodality / specular quality cues.
    pub quality: PreS1SceneQuality,
    /// Runtime hardware PDAF availability at the active ROI.
    pub has_pdaf: bool,
    /// Observable critical half-DoF radius `r_crit_um` (`µm`).
    pub r_crit_um: f64,
    /// Actuator focus-extension stroke (`µm`, strictly positive).
    pub stroke_um: f64,
}

/// Outcome of [`PreS1ParkPrior::shrink_scene`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreS1ShrinkageResult {
    /// Selected resting focus extension from infinity (`µm`, in `[0, stroke_um]`).
    pub target_z_um: f64,
    /// Posterior dispersion (`µm`, strictly positive).
    pub b_eff_um: f64,
    /// Empirical-Bayes precision weight placed on `Scene` (`0.0` when optics prior retained).
    pub scene_weight: f64,
    /// Expected Laplace travel gain (`µm`) over parking at `prior.z_park_um`.
    pub utility_gain_vs_park_um: f64,
    /// `true` iff `Scene` passed precision & Laplace/DoF utility gates; `false` = pure optics park.
    pub used_scene: bool,
    /// Underlying zero-FLOP optics resting prior.
    pub prior: PreS1ParkPrior,
}

impl PreS1ParkPrior {
    /// Pure optics fallback outcome (`scene_weight == 0.0`, `used_scene == false`).
    #[inline]
    pub const fn fallback_result(self) -> PreS1ShrinkageResult {
        PreS1ShrinkageResult {
            target_z_um: self.z_park_um,
            b_eff_um: self.b_um,
            scene_weight: 0.0,
            utility_gain_vs_park_um: 0.0,
            used_scene: false,
            prior: self,
        }
    }

    /// Precision-weighted empirical-Bayes shrinkage between a calibrated monocular
    /// `Scene` prediction and this zero-FLOP optics prior (`#![no_std]`, zero heap,
    /// zero camera-specific constants).
    ///
    /// Falls back cleanly to [`Self::fallback_result`] whenever `Scene` fails finite/cap
    /// checks, lacks non-bimodal/non-specular precision gain over `self.b_um`, or fails
    /// to improve expected Laplace/DoF utility over `self.z_park_um`.
    pub fn shrink_scene(
        self,
        cand: &PreS1SceneCandidate,
        cfg: &PreS1ShrinkageConfig,
    ) -> PreS1ShrinkageResult {
        if !cfg.is_valid()
            || !self.z_park_um.is_finite()
            || !self.b_um.is_finite()
            || self.b_um <= 0.0
            || !cand.stroke_um.is_finite()
            || cand.stroke_um <= 0.0
            || !cand.r_crit_um.is_finite()
            || !cand.z_scene_um.is_finite()
            || !cand.b_scene_um.is_finite()
            || cand.b_scene_um <= 0.0
            || !cand.max_scene_sigma_um.is_finite()
            || cand.b_scene_um > cand.max_scene_sigma_um
        {
            return self.fallback_result();
        }
        let q = cand.quality.precision_factor(cfg);
        if q <= 1e-3 {
            return self.fallback_result();
        }
        let z0 = self.z_park_um.clamp(0.0, cand.stroke_um);
        let b0 = self.b_um.max(1e-3);
        let zs = cand.z_scene_um.clamp(0.0, cand.stroke_um);
        let mut bs_eff = cand.b_scene_um / q.sqrt();
        if !cand.has_pdaf && zs > z0 {
            bs_eff *= cfg.no_pdaf_near_sigma_mult;
        }
        if !bs_eff.is_finite() || bs_eff <= 0.0 {
            return self.fallback_result();
        }
        let req_info = if cand.has_pdaf {
            cfg.min_info_gain_pdaf_nats
        } else {
            cfg.min_info_gain_no_pdaf_nats
        };
        let info_nats = ln_f64(b0 / bs_eff.max(1e-3));
        if info_nats < req_info {
            return self.fallback_result();
        }

        // Heavy-tailed conjugate precision shrinkage (tempers prior-predictive outliers).
        let tau0 = 1.0 / (b0 * b0);
        let z_disc = (zs - z0).abs() / b0.max(1.0);
        let robust = 1.0 / (1.0 + cfg.outlier_temper * z_disc * z_disc);
        let taus = robust / (bs_eff * bs_eff);
        let tau_sum = tau0 + taus;
        if !tau_sum.is_finite() || tau_sum <= tau0 {
            return self.fallback_result();
        }
        let w = (taus / tau_sum).clamp(0.0, 1.0);
        let z_post = ((1.0 - w) * z0 + w * zs).clamp(0.0, cand.stroke_um);
        let b_post = (1.0 / tau_sum).sqrt().max(1e-3);

        // Exact Laplace expected travel savings vs staying with optics park `z0`, plus
        // hyperfocal DoF coverage guard on `!has_pdaf` when pulling nearer than `z_H`.
        let rc = cand.r_crit_um.max(1.0);
        let travel_gain = expected_laplace_dist_gain_um((z_post - z0).abs(), b_post);
        let hyp_guard = if !cand.has_pdaf && z0 <= self.z_hyperfocal_um + rc && z_post > z0 + rc {
            0.35 * rc
        } else {
            0.0
        };
        let req_dof = if cand.has_pdaf {
            cfg.min_utility_gain_pdaf_dof
        } else {
            cfg.min_utility_gain_no_pdaf_dof
        };
        let net_gain = travel_gain - hyp_guard;
        if net_gain < req_dof * rc {
            return self.fallback_result();
        }
        PreS1ShrinkageResult {
            target_z_um: z_post,
            b_eff_um: b_post,
            scene_weight: w,
            utility_gain_vs_park_um: travel_gain,
            used_scene: true,
            prior: self,
        }
    }
}

/// Per-episode counters for [`PreS1ParkMode`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreS1ParkStats {
    pub park_moves: u32,
    pub deadband_skips: u32,
    pub duty_skips: u32,
    pub phase_preferred_skips: u32,
    pub pan_flushes: u32,
    pub scene_jump_flushes: u32,
    /// Pre-S1 moves placed at an empirical-Bayes precision-shrunk `Scene <-> PreS1ParkPrior` target.
    pub scene_shrunk_moves: u32,
    /// Pre-S1 moves that fell back cleanly to `PreS1ParkPrior` when `Scene` lacked precision/utility.
    pub scene_fallback_parks: u32,
}

/// Observable inputs for a single-rate [`BayesAfController::observe_pre_s1_park`] call.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreS1ParkObs {
    pub cur_cmd_pulse: i32,
    pub cur_dir: MotorDir,
    pub gyro_omega_rad_s: f64,
    pub ev: f64,
    pub mean_luma: f64,
    pub timestamp_ms: f64,
    pub frame_dt_ms: f64,
    pub in_pdaf_region: bool,
    pub scene_sig: Option<AfqwSceneSignature>,
}

/// One strictly observable 2-step phase-calibration transition (zero `tol.*`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OnlineDrCalStep {
    /// Commanded motor displacement `cmd_{t+1} - cmd_t` (steps).
    pub dp_cmd: i32,
    /// Raw (un-debiased) phase defocus at `t` (`µm`, positive = focus nearer).
    pub d_obs_t_um: f64,
    /// Raw (un-debiased) phase defocus at `t+1` (`µm`).
    pub d_obs_t1_um: f64,
    /// Measurement 1-sigma at `t` (`µm`).
    pub sigma_t_um: f64,
    /// Measurement 1-sigma at `t+1` (`µm`).
    pub sigma_t1_um: f64,
    /// Seated flank at `t` (`+1` Near, `-1` Far, `0` unknown).
    pub prev_flank: i8,
    /// Seated flank at `t+1` (`+1` Near, `-1` Far, `0` unknown).
    pub cur_flank: i8,
    /// True when the transition crossed between opposite seated flanks.
    pub reversal: bool,
}

/// Read-only snapshot of [`OnlineDrCal`] posterior state.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OnlineDrCalSnapshot {
    pub gain_est: f64,
    pub gain_sigma: f64,
    pub lash_delta_steps: f64,
    pub lash_sigma_steps: f64,
    pub gain_updates: u32,
    pub lash_updates: u32,
}

/// Sequential conjugate-Gaussian 2-step observable phase-gain and backlash
/// updater. Uses strictly `(dp_cmd, d_obs_t, d_obs_t1, reversal)` and nominal
/// profile geometry; never reads hidden per-unit tolerances.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OnlineDrCal {
    gain_est: f64,
    gain_info: f64,
    lash_delta_steps: f64,
    lash_info: f64,
    lash_nom: i32,
    lash_margin: i32,
    um_per_step: f64,
    gain_updates: u32,
    lash_updates: u32,
    prev: Option<(i32, f64, f64, i8)>,
}

const GAIN_PRIOR_SIGMA: f64 = 0.095;
const GAIN_MIN: f64 = 0.82;
const GAIN_MAX: f64 = 1.22;
const GAIN_INFO_MAX: f64 = 1_600.0;
const LASH_PRIOR_FRAC: f64 = 0.26;
const LASH_CLAMP_FRAC: f64 = 0.45;

impl OnlineDrCal {
    /// Initializes a fresh updater from nominal actuator geometry.
    pub fn new(lash_nom: i32, lash_margin: i32, um_per_step: f64) -> Self {
        let ln = lash_nom.max(0);
        let lm = lash_margin.max(0);
        let ups = if um_per_step.is_finite() {
            um_per_step.max(0.1)
        } else {
            1.0
        };
        let lash_sig0 = (LASH_PRIOR_FRAC * f64::from(ln)).max(0.25);
        Self {
            gain_est: 1.0,
            gain_info: 1.0 / (GAIN_PRIOR_SIGMA * GAIN_PRIOR_SIGMA),
            lash_delta_steps: 0.0,
            lash_info: if ln > 0 {
                1.0 / (lash_sig0 * lash_sig0)
            } else {
                0.0
            },
            lash_nom: ln,
            lash_margin: lm,
            um_per_step: ups,
            gain_updates: 0,
            lash_updates: 0,
            prev: None,
        }
    }

    /// Resets posterior and previous observation for a new episode/unit.
    pub fn reset(&mut self, lash_nom: i32, lash_margin: i32, um_per_step: f64) {
        *self = Self::new(lash_nom, lash_margin, um_per_step);
    }

    /// Drops the previous phase anchor (e.g. on whip-pan or scene jump) while
    /// keeping the already-estimated mechanical lens calibration.
    #[inline]
    pub fn clear_prev(&mut self) {
        self.prev = None;
    }

    /// Current posterior snapshot.
    #[inline]
    pub fn snapshot(&self) -> OnlineDrCalSnapshot {
        OnlineDrCalSnapshot {
            gain_est: self.gain_est,
            gain_sigma: self.gain_sigma(),
            lash_delta_steps: self.lash_delta_steps,
            lash_sigma_steps: self.lash_sigma_steps(),
            gain_updates: self.gain_updates,
            lash_updates: self.lash_updates,
        }
    }

    #[inline]
    pub fn gain_est(&self) -> f64 {
        self.gain_est
    }

    #[inline]
    pub fn gain_sigma(&self) -> f64 {
        (1.0 / self.gain_info.max(1.0)).sqrt()
    }

    #[inline]
    pub fn lash_delta_steps(&self) -> f64 {
        if self.lash_nom > 0 {
            self.lash_delta_steps
        } else {
            0.0
        }
    }

    #[inline]
    pub fn lash_sigma_steps(&self) -> f64 {
        if self.lash_nom > 0 && self.lash_info > 0.0 {
            (1.0 / self.lash_info).sqrt()
        } else {
            0.0
        }
    }

    #[inline]
    pub const fn has_gain_update(&self) -> bool {
        self.gain_updates > 0
    }

    /// Applies one explicit 2-step observable transition. Returns
    /// `(updated_gain, updated_lash)`.
    pub fn update_step(&mut self, s: OnlineDrCalStep, min_gain_span_um: f64) -> (bool, bool) {
        if s.dp_cmd == 0
            || !s.d_obs_t_um.is_finite()
            || !s.d_obs_t1_um.is_finite()
            || !s.sigma_t_um.is_finite()
            || !s.sigma_t1_um.is_finite()
            || s.sigma_t_um < 0.0
            || s.sigma_t1_um < 0.0
        {
            return (false, false);
        }
        let dd_um = s.d_obs_t_um - s.d_obs_t1_um;
        let same_flank = !s.reversal
            && ((s.prev_flank != 0 && s.prev_flank == s.cur_flank) || self.lash_nom == 0);
        if same_flank {
            // Note: on a 2-leg Near->via->Near pullback, both endpoints are
            // seated on the Near flank, so `opt_t1 - opt_t == dp_cmd` holds
            // identically independent of unknown unit backlash.
            let dz_um = f64::from(s.dp_cmd) * self.um_per_step;
            let span_req = if min_gain_span_um.is_finite() {
                min_gain_span_um.max(4.0 * self.um_per_step)
            } else {
                10.0 * self.um_per_step
            };
            if dz_um.abs() < span_req {
                return (false, false);
            }
            let g_obs = dd_um / dz_um;
            if !(0.72..=1.32).contains(&g_obs) {
                return (false, false);
            }
            let step_floor = 0.5 * self.um_per_step;
            let obs_var = ((s.sigma_t_um * s.sigma_t_um
                + s.sigma_t1_um * s.sigma_t1_um
                + step_floor * step_floor)
                / (dz_um * dz_um))
                .max(0.0009);
            if obs_var > 0.04 {
                return (false, false);
            }
            let oi = (1.0 / obs_var).min(800.0);
            let new_info = self.gain_info + oi;
            self.gain_est = ((self.gain_info * self.gain_est + oi * g_obs) / new_info)
                .clamp(GAIN_MIN, GAIN_MAX);
            self.gain_info = new_info.min(GAIN_INFO_MAX);
            self.gain_updates = self.gain_updates.saturating_add(1);
            return (true, false);
        }

        if self.lash_nom > 0
            && s.reversal
            && matches!((s.prev_flank, s.cur_flank), (1, -1) | (-1, 1))
        {
            let dir_ok = (s.prev_flank < 0 && s.dp_cmd > 0) || (s.prev_flank > 0 && s.dp_cmd < 0);
            let abs_dp = s.dp_cmd.unsigned_abs();
            let clear_req = (self.lash_nom.saturating_add(self.lash_margin)) as u32;
            if !dir_ok || abs_dp <= clear_req {
                return (false, false);
            }
            let g = self.gain_est.clamp(GAIN_MIN, GAIN_MAX);
            let sgn = if s.dp_cmd > 0 { 1.0 } else { -1.0 };
            let opt_move_steps = sgn * dd_um / (g * self.um_per_step);
            let l_obs = f64::from(abs_dp) - f64::from(self.lash_nom) - opt_move_steps;
            let max_lash = LASH_CLAMP_FRAC * f64::from(self.lash_nom);
            if l_obs.abs() > 1.45 * max_lash {
                return (false, false);
            }
            let meas_var = (s.sigma_t_um * s.sigma_t_um + s.sigma_t1_um * s.sigma_t1_um)
                / (g * g * self.um_per_step * self.um_per_step);
            let gain_var = 1.0 / self.gain_info.max(1.0);
            let slope_var = (opt_move_steps / g) * (opt_move_steps / g) * gain_var;
            let obs_var = (meas_var + slope_var + 0.5).max(1.5);
            if obs_var > (2.0 * max_lash) * (2.0 * max_lash) {
                return (false, false);
            }
            let oi = (1.0 / obs_var).min(1.5);
            let new_info = self.lash_info + oi;
            self.lash_delta_steps = ((self.lash_info * self.lash_delta_steps + oi * l_obs)
                / new_info)
                .clamp(-max_lash, max_lash);
            self.lash_info = new_info.min(4.0);
            self.lash_updates = self.lash_updates.saturating_add(1);
            return (false, true);
        }
        (false, false)
    }

    /// Records a clean observable phase reading and updates against the prior
    /// anchor if present.
    pub fn observe(
        &mut self,
        cmd_pulse: i32,
        d_obs_um: f64,
        sigma_um: f64,
        flank: i8,
        min_gain_span_um: f64,
    ) -> (bool, bool) {
        if !d_obs_um.is_finite() || !sigma_um.is_finite() || sigma_um < 0.0 {
            return (false, false);
        }
        let res = if let Some((pc, pd, ps, pf)) = self.prev {
            let dp_cmd = cmd_pulse.saturating_sub(pc);
            let reversal = pf != 0 && flank != 0 && pf != flank;
            self.update_step(
                OnlineDrCalStep {
                    dp_cmd,
                    d_obs_t_um: pd,
                    d_obs_t1_um: d_obs_um,
                    sigma_t_um: ps,
                    sigma_t1_um: sigma_um,
                    prev_flank: pf,
                    cur_flank: flank,
                    reversal,
                },
                min_gain_span_um,
            )
        } else {
            (false, false)
        };
        if flank != 0 || self.lash_nom == 0 {
            self.prev = Some((cmd_pulse, d_obs_um, sigma_um, flank));
        }
        res
    }

    /// Lightly fuses an external observable phase-gain cue (e.g. from a
    /// 2-step neural split-pupil head) with bounded precision `info`.
    pub fn fuse_external_gain(&mut self, g_hat: f64, info: f64) -> bool {
        if !g_hat.is_finite() || !info.is_finite() || info <= 0.0 || !(0.76..=1.28).contains(&g_hat)
        {
            return false;
        }
        let oi = info.min(40.0);
        let new_info = self.gain_info + oi;
        self.gain_est =
            ((self.gain_info * self.gain_est + oi * g_hat) / new_info).clamp(GAIN_MIN, GAIN_MAX);
        self.gain_info = new_info.min(GAIN_INFO_MAX);
        self.gain_updates = self.gain_updates.saturating_add(1);
        true
    }

    /// Lightly fuses an external observable backlash-delta cue (steps) with
    /// bounded precision `info` (no-op on zero-backlash actuators).
    pub fn fuse_external_lash(&mut self, lash_delta_steps: f64, info: f64) -> bool {
        if self.lash_nom <= 0 || !lash_delta_steps.is_finite() || !info.is_finite() || info <= 0.0 {
            return false;
        }
        let max_lash = LASH_CLAMP_FRAC * f64::from(self.lash_nom);
        if lash_delta_steps.abs() > 1.45 * max_lash {
            return false;
        }
        let oi = info.min(0.5);
        let new_info = self.lash_info + oi;
        self.lash_delta_steps = ((self.lash_info * self.lash_delta_steps + oi * lash_delta_steps)
            / new_info)
            .clamp(-max_lash, max_lash);
        self.lash_info = new_info.min(4.0);
        self.lash_updates = self.lash_updates.saturating_add(1);
        true
    }
}

#[cfg(feature = "alloc")]
#[derive(Debug, Clone)]
pub(super) struct PreS1ParkState {
    pub mode: PreS1ParkMode,
    pub shrink: Option<PreS1ShrinkageConfig>,
    pub moved_by_park: bool,
    pub flushed: bool,
    pub last_ev: Option<f64>,
    pub last_luma: Option<f64>,
    pub last_sig: Option<AfqwSceneSignature>,
    pub staged_sig: Option<AfqwSceneSignature>,
    pub stats: PreS1ParkStats,
}

#[cfg(feature = "alloc")]
impl PreS1ParkState {
    pub fn with_shrink(mode: PreS1ParkMode, shrink: Option<PreS1ShrinkageConfig>) -> Self {
        Self {
            mode,
            shrink: shrink.filter(PreS1ShrinkageConfig::is_valid),
            moved_by_park: false,
            flushed: false,
            last_ev: None,
            last_luma: None,
            last_sig: None,
            staged_sig: None,
            stats: PreS1ParkStats::default(),
        }
    }

    pub fn reset_episode(&mut self) {
        *self = Self::with_shrink(self.mode, self.shrink);
    }
}

#[cfg(feature = "alloc")]
impl BayesAfController {
    /// Enables or disables the opt-in zero-ML optics-derived pre-S1 resting
    /// prior (`PreS1ParkMode::Off` leaves `BayesAfController` bit-identical).
    pub fn with_pre_s1_park(mut self, mode: PreS1ParkMode) -> Self {
        self.set_pre_s1_park(mode);
        self
    }

    /// Updates the opt-in [`PreS1ParkMode`] in place.
    pub fn set_pre_s1_park(&mut self, mode: PreS1ParkMode) {
        let prev_shrink = self.park.as_ref().and_then(|s| s.shrink);
        self.park = if mode == PreS1ParkMode::Off {
            None
        } else {
            Some(PreS1ParkState::with_shrink(mode, prev_shrink))
        };
    }

    /// Attaches (or clears) opt-in empirical-Bayes [`PreS1ShrinkageConfig`] on the
    /// active [`PreS1ParkMode`]. Invalid configs fail closed (`false`, unchanged).
    pub fn set_pre_s1_shrinkage(&mut self, cfg: Option<PreS1ShrinkageConfig>) -> bool {
        if let Some(ref c) = cfg {
            if !c.is_valid() {
                return false;
            }
        }
        let Some(ref mut st) = self.park else {
            return cfg.is_none();
        };
        st.shrink = cfg;
        true
    }

    /// Returns the active [`PreS1ShrinkageConfig`] when both parking and shrinkage are enabled.
    #[inline]
    pub fn pre_s1_shrinkage(&self) -> Option<PreS1ShrinkageConfig> {
        self.park.as_ref().and_then(|s| s.shrink)
    }

    /// Evaluates [`PreS1ParkPrior::shrink_scene`] against the controller's active lens,
    /// shooting aperture, actuator stroke, and marginal slew-energy deadband over `z_park_um`.
    pub(super) fn resolve_pre_s1_scene_shrinkage(
        &self,
        z_scene_abs_um: f64,
        b_scene_um: f64,
        max_scene_sigma_um: f64,
        quality: PreS1SceneQuality,
        has_pdaf: bool,
        min_saved_ms_per_extra_mwh: f64,
    ) -> Option<PreS1ShrinkageResult> {
        let (mode, scfg) = self
            .park
            .as_ref()
            .and_then(|s| s.shrink.map(|c| (s.mode, c)))?;
        let z_min = self.posterior.z_min_um();
        let z_max = self.posterior.z_max_um();
        let stroke = (z_max - z_min).max(50.0);
        let prior = mode.prior_for_lens(&self.profile.lens, self.shooting_aperture_f, stroke)?;
        let res = prior.shrink_scene(
            &PreS1SceneCandidate {
                z_scene_um: (z_scene_abs_um - z_min).clamp(0.0, stroke),
                b_scene_um,
                max_scene_sigma_um,
                quality,
                has_pdaf,
                r_crit_um: self.r_crit_um,
                stroke_um: stroke,
            },
            &scfg,
        );
        if !res.used_scene {
            return Some(res);
        }
        // Marginal energy check vs pure optics park `z_park`: if slewing to `z_post`
        // consumes extra coil energy over `z_park`, require the Laplace expected saved
        // post-S1 slew time over `z_park` to clear `min_saved_ms_per_extra_mwh`.
        if min_saved_ms_per_extra_mwh.is_finite() && min_saved_ms_per_extra_mwh > 0.0 {
            let max_pps = self.max_slew_sps();
            let (_, p_park) =
                self.plan_move_to_z((z_min + prior.z_park_um).clamp(z_min, z_max), false);
            let (_, p_post) =
                self.plan_move_to_z((z_min + res.target_z_um).clamp(z_min, z_max), false);
            let (_, e_park) = crate::readout::pre_trigger_move_energy(
                self.profile.actuator(),
                (p_park - self.last_cmd_pulse).unsigned_abs(),
                max_pps,
            );
            let (_, e_post) = crate::readout::pre_trigger_move_energy(
                self.profile.actuator(),
                (p_post - self.last_cmd_pulse).unsigned_abs(),
                max_pps,
            );
            let extra_mwh = (e_post - e_park).max(0.0);
            if extra_mwh > 1e-9 {
                let speed_um_per_ms =
                    (f64::from(max_pps).max(1.0) * self.um_per_step.max(0.1)) * 1e-3;
                let saved_ms = res.utility_gain_vs_park_um / speed_um_per_ms.max(1e-3);
                if saved_ms < min_saved_ms_per_extra_mwh * extra_mwh {
                    return Some(prior.fallback_result());
                }
            }
        }
        Some(res)
    }

    /// Returns the active [`PreS1ParkMode`].
    pub fn pre_s1_park_mode(&self) -> PreS1ParkMode {
        self.park.as_ref().map_or(PreS1ParkMode::Off, |s| s.mode)
    }

    /// Returns per-episode [`PreS1ParkStats`] when parking is enabled.
    pub fn pre_s1_park_stats(&self) -> Option<PreS1ParkStats> {
        self.park.as_ref().map(|s| s.stats)
    }

    /// Enables or disables the opt-in 2-step observable phase-gain/backlash
    /// updater (`false` leaves `BayesAfController` bit-identical).
    pub fn with_online_dr_cal(mut self, enabled: bool) -> Self {
        self.set_online_dr_cal(enabled);
        self
    }

    /// Updates the opt-in 2-step observable phase-gain/backlash updater.
    pub fn set_online_dr_cal(&mut self, enabled: bool) {
        self.dr_cal = if enabled {
            Some(OnlineDrCal::new(
                self.lash_nom(),
                self.lash_margin(),
                self.um_per_step,
            ))
        } else {
            None
        };
    }

    /// Returns the current [`OnlineDrCalSnapshot`] when enabled.
    pub fn online_dr_cal_state(&self) -> Option<OnlineDrCalSnapshot> {
        self.dr_cal.as_ref().map(OnlineDrCal::snapshot)
    }

    /// Fuses optional external observable `(value, precision)` gain/backlash
    /// cues into the active [`OnlineDrCal`] (no-op when disabled).
    pub fn fuse_external_dr_cal(
        &mut self,
        gain_cue: Option<(f64, f64)>,
        lash_cue_steps: Option<(f64, f64)>,
    ) {
        let Some(ref mut dc) = self.dr_cal else {
            return;
        };
        if let Some((g, info)) = gain_cue {
            if dc.fuse_external_gain(g, info) {
                self.gain_est = dc.gain_est();
                self.gain_adapted = true;
            }
        }
        if let Some((l, info)) = lash_cue_steps {
            let _ = dc.fuse_external_lash(l, info);
        }
    }

    /// Checks gyro + EV/luma + optional `4x4` scene signature continuity for
    /// [`PreS1ParkMode`], flushing stale pre-S1 posterior state on pan/jump.
    pub(super) fn check_park_continuity(
        &mut self,
        gyro_omega_rad_s: f64,
        ev: f64,
        mean_luma: f64,
        sig_override: Option<AfqwSceneSignature>,
    ) -> Option<AfqwFusionDecision> {
        let cfg = AfqwFusionConfig::balanced();
        let (reason, new_sig) = {
            let st = self.park.as_mut()?;
            let sig = sig_override.or_else(|| st.staged_sig.take());
            if gyro_omega_rad_s.is_finite() && gyro_omega_rad_s > GYRO_PAN_GATE_RAD_S {
                (Some(AfqwFusionDecision::GyroPan), sig)
            } else if let (Some(prev), Some(cur)) = (st.last_sig, sig) {
                if prev.is_scene_jump(&cur, &cfg) {
                    (Some(AfqwFusionDecision::SceneJump), Some(cur))
                } else {
                    (None, Some(cur))
                }
            } else if let Some(prev_ev) = st.last_ev {
                let ev_jump = ev.is_finite() && (ev - prev_ev).abs() > cfg.scene_jump_ev;
                let luma_jump = st.last_luma.is_some_and(|pl| {
                    mean_luma.is_finite()
                        && (mean_luma - pl).abs() > cfg.scene_jump_luma_abs * pl.abs().max(1.0)
                });
                if ev_jump || luma_jump {
                    (Some(AfqwFusionDecision::SceneJump), sig)
                } else {
                    (None, sig)
                }
            } else {
                (None, sig)
            }
        };
        if let Some(r) = reason {
            let had_state = if let Some(ref mut st) = self.park {
                let active = st.moved_by_park || st.last_sig.is_some() || st.last_ev.is_some();
                st.moved_by_park = false;
                st.flushed = true;
                st.last_sig = new_sig;
                if ev.is_finite() {
                    st.last_ev = Some(ev);
                }
                if mean_luma.is_finite() {
                    st.last_luma = Some(mean_luma);
                }
                if r == AfqwFusionDecision::GyroPan {
                    st.stats.pan_flushes = st.stats.pan_flushes.saturating_add(1);
                } else {
                    st.stats.scene_jump_flushes = st.stats.scene_jump_flushes.saturating_add(1);
                }
                active
            } else {
                false
            };
            if had_state {
                self.reset_pre_s1_posterior_on_flush();
            }
            if let Some(ref mut dc) = self.dr_cal {
                dc.clear_prev();
            }
            return Some(r);
        }
        if let Some(ref mut st) = self.park {
            if let Some(s) = new_sig {
                st.last_sig = Some(s);
            }
            if ev.is_finite() {
                st.last_ev = Some(ev);
            }
            if mean_luma.is_finite() {
                st.last_luma = Some(mean_luma);
            }
        }
        None
    }

    /// Evaluates the opt-in zero-ML optics-derived pre-S1 park directly for
    /// single-rate [`crate::AfController`] callers.
    pub fn observe_pre_s1_park(
        &mut self,
        obs: &PreS1ParkObs,
    ) -> (Option<PreTriggerMotorCmd>, AfqwFusionDecision) {
        if self.park.is_none() {
            return (None, AfqwFusionDecision::Disabled);
        }
        if !self.cfg.pre_s1_enabled() {
            return (None, AfqwFusionDecision::PreS1Disabled);
        }
        let omega = if self.profile.imu().present && obs.gyro_omega_rad_s.is_finite() {
            obs.gyro_omega_rad_s
        } else {
            0.0
        };
        if let Some(reason) =
            self.check_park_continuity(omega, obs.ev, obs.mean_luma, obs.scene_sig)
        {
            return (None, reason);
        }
        let dt = if obs.frame_dt_ms.is_finite() {
            obs.frame_dt_ms.clamp(0.0, 500.0)
        } else {
            0.0
        };
        self.pre_s1.last_frame_t_ms = Some(obs.timestamp_ms);
        self.pre_s1.stable_ms += dt;
        self.sync_pose(obs.cur_cmd_pulse, obs.cur_dir);
        let has_pd = self.profile.phase_detect().is_present() && obs.in_pdaf_region;
        self.eval_pre_s1_park_core(has_pd, obs.timestamp_ms, dt.max(5.0))
    }

    pub(super) fn try_pre_s1_park_after_classical(
        &mut self,
        fobs: &AfFrameObs,
        classical_ran: bool,
    ) -> Option<PreTriggerMotorCmd> {
        self.park.as_ref()?;
        let t_ms = fobs.obs.timestamp_ms;
        let frame_dt = fobs.obs.frame_dt_ms.clamp(2.0, 200.0);
        if !classical_ran {
            let dt = self
                .pre_s1
                .last_frame_t_ms
                .map_or(frame_dt, |prev| (t_ms - prev).clamp(0.0, 200.0));
            self.pre_s1.last_frame_t_ms = Some(t_ms);
            self.pre_s1.stable_ms += dt;
            self.sync_pose(fobs.obs.commanded_pulse, fobs.obs.motor_dir);
        }
        let has_pd = self.profile.phase_detect().is_present()
            && fobs.obs.pdaf_zones.iter().any(|z| z.in_pdaf_region);
        let (cmd, _) = self.eval_pre_s1_park_core(has_pd, t_ms, frame_dt);
        cmd
    }

    pub(super) fn eval_pre_s1_park_core(
        &mut self,
        has_pd: bool,
        t_ms: f64,
        frame_dt_ms: f64,
    ) -> (Option<PreTriggerMotorCmd>, AfqwFusionDecision) {
        let Some(mode) = self.park.as_ref().map(|s| s.mode) else {
            return (None, AfqwFusionDecision::Disabled);
        };
        if self.pre_s1.moved_this_cycle {
            return (None, AfqwFusionDecision::AlreadyMoved);
        }
        if self.pre_s1.stable_ms + 1e-6 < PRE_TRIGGER_MIN_STABLE_MS {
            return (None, AfqwFusionDecision::NotYetStable);
        }
        if let Some(last_mv) = self.pre_s1.last_move_t_ms {
            if t_ms - last_mv < PRE_TRIGGER_MIN_PERIOD_MS {
                return (None, AfqwFusionDecision::Refractory);
            }
        }
        let z_min = self.posterior.z_min_um();
        let z_max = self.posterior.z_max_um();
        let stroke = (z_max - z_min).max(50.0);
        let Some(prior) = mode.prior_for_lens(&self.profile.lens, self.shooting_aperture_f, stroke)
        else {
            return (None, AfqwFusionDecision::InvalidValue);
        };
        let lash_sig = if self.seated_flank > 0 {
            0.0
        } else {
            self.pose_lash_sigma_um()
        };
        let b_eff = prior.b_um.hypot(lash_sig);
        let cfg = AfqwFusionConfig::balanced();
        if b_eff > 0.40 * stroke {
            return (None, AfqwFusionDecision::SigmaTooWide);
        }
        let prior_mad = (0.25 * stroke).max(self.r_std_um);
        if ln_f64(prior_mad / b_eff.max(1.0)) < cfg.pre_s1_min_info_gain_nats {
            return (None, AfqwFusionDecision::UninformativeVsPosterior);
        }
        if has_pd {
            let s = self.posterior_summary();
            if s.peak_llr_nats >= 2.0 && s.local_sigma_um < 0.75 * b_eff {
                if let Some(ref mut st) = self.park {
                    st.stats.phase_preferred_skips =
                        st.stats.phase_preferred_skips.saturating_add(1);
                }
                return (None, AfqwFusionDecision::ClassicalPhasePreferred);
            }
        }
        let target_z = (z_min + prior.z_park_um).clamp(z_min, z_max);
        let (cmd, dec) = self.eval_pre_s1_laplace_move(LaplaceMoveReq {
            target_z_um: target_z,
            b_eff_um: b_eff,
            min_snr_dz: cfg.pre_s1_min_snr_dz,
            min_deadband_dof: cfg.pre_s1_min_deadband_dof,
            min_saved_ms_per_extra_mwh: cfg.pre_s1_min_saved_ms_per_extra_mwh,
            seat_max_sigma_dof: cfg.pre_s1_seat_max_sigma_dof,
            has_pd,
            t_ms,
            frame_dt_ms,
        });
        if let Some(ref mut st) = self.park {
            match dec {
                AfqwFusionDecision::Accepted if cmd.is_some() => {
                    st.moved_by_park = true;
                    st.flushed = false;
                    st.stats.park_moves = st.stats.park_moves.saturating_add(1);
                }
                AfqwFusionDecision::BelowEnergyDeadband => {
                    st.stats.deadband_skips = st.stats.deadband_skips.saturating_add(1);
                }
                AfqwFusionDecision::DutyBudgetExceeded => {
                    st.stats.duty_skips = st.stats.duty_skips.saturating_add(1);
                }
                _ => {}
            }
        }
        (cmd, dec)
    }
}
