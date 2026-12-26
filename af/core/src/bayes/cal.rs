//! Camera-agnostic, `#![no_std]`, zero-heap out-of-fold observation and policy
//! calibrators ([`ObsCalibrator`], [`ObsCalibratorSet`], [`PolicyCalibrator`]).
//!
//! Designed for strict scene-grouped out-of-fold (OOF) `--split train` fitting:
//! - Monotone, shrunk Huber/affine debias (`slope > 0`, shrunk toward identity
//!   by `shrinkage in [0, 1]`) for absolute-extension monocular scene priors
//!   and relative-defocus split-pupil / multi-frame defocus heads;
//! - Smooth zero-defocus taper on converged relative heads (`zero_preserve_um`)
//!   so an in-focus verification frame (`|dz| << r_crit`) is never pushed off
//!   zero disparity by prior-mean bias;
//! - EV-bucket (`Bright` / `Mid` / `Dark`) and ROI-zone (`CentralPdaf` /
//!   `OuterNoPdaf`) conformal `sigma` scales plus conservative quantile
//!   inflation and tight-`SP` floors guarding against `train -> val` covariate
//!   shift;
//! - Platt / temperature scaling of `PolicyNetS8` logits (`p_hit_lock`,
//!   `p_fl_lock`, `p_hit_verify`, `p_fl_verify`, and expected verify latency).
//!
//! All values are validated at the configuration boundary via `is_valid()`;
//! invalid calibrators fail closed.

#![forbid(unsafe_code)]

#[cfg(not(feature = "std"))]
use crate::math::FloatExt;
use serde::{Deserialize, Serialize};

use super::afqw::NeuralPolicyHint;

/// Number of coarse observable exposure buckets (`Bright`, `Mid`, `Dark`).
pub const OBS_CAL_EV_BUCKETS: usize = 3;
/// Number of ROI phase-coverage zones (`CentralPdaf`, `OuterNoPdaf`).
pub const OBS_CAL_ROI_ZONES: usize = 2;
/// Maximum number of knots in an optional piecewise-linear monotone residual curve.
pub const OBS_CAL_MAX_KNOTS: usize = 5;

/// Coarse observable scene-exposure bucket for conformal `sigma` and intercept lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObsEvBucket {
    /// Well-lit (`EV >= 1.5`).
    Bright,
    /// Indoor / dusk (`-1.5 < EV < 1.5`).
    Mid,
    /// Photon-starved low light (`EV <= -1.5`).
    Dark,
}

impl ObsEvBucket {
    /// Classifies an observable `EV100` measurement into an [`ObsEvBucket`].
    #[inline]
    pub fn from_ev(ev: f64) -> Self {
        if !ev.is_finite() || ev <= -1.5 {
            Self::Dark
        } else if ev < 1.5 {
            Self::Mid
        } else {
            Self::Bright
        }
    }

    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::Bright => 0,
            Self::Mid => 1,
            Self::Dark => 2,
        }
    }
}

/// Observable ROI phase-coverage zone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObsRoiZone {
    /// ROI overlaps active on-sensor phase-detect coverage (`central_63`).
    CentralPdaf,
    /// Phase-free ROI outside PDAF coverage or CDAF-only camera (`outer_37`).
    OuterNoPdaf,
}

impl ObsRoiZone {
    #[inline]
    pub const fn from_in_pdaf(in_pdaf: bool) -> Self {
        if in_pdaf {
            Self::CentralPdaf
        } else {
            Self::OuterNoPdaf
        }
    }

    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::CentralPdaf => 0,
            Self::OuterNoPdaf => 1,
        }
    }
}

/// Strictly camera-observable auxiliary cues passed to [`ObsCalibrator::apply`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObsCalContext {
    /// Observable exposure value (`EV100`).
    pub ev: f64,
    /// Whether the ROI lies inside on-sensor PDAF coverage.
    pub in_pdaf: bool,
    /// Head validity probability in `[0, 1]` (`1.0` if unmodeled).
    pub p_valid: f64,
    /// Periodic-alias probability in `[0, 1]` (`0.0` if unmodeled).
    pub p_alias: f64,
    /// Foreground/background bimodality probability in `[0, 1]` (`0.0` if unmodeled).
    pub p_bimodal: f64,
    /// Stationary temporal stack count `K in 1..=8` (`1` if unstacked).
    pub stack_k: u8,
    /// Critical half-DoF radius `r_crit_um` (`µm`, strictly observable from lens `f/#` & CoC).
    pub r_crit_um: f64,
}

impl ObsCalContext {
    /// Minimal context when only `(ev, in_pdaf, r_crit_um)` are relevant.
    #[inline]
    pub const fn basic(ev: f64, in_pdaf: bool, r_crit_um: f64) -> Self {
        Self {
            ev,
            in_pdaf,
            p_valid: 1.0,
            p_alias: 0.0,
            p_bimodal: 0.0,
            stack_k: 1,
            r_crit_um,
        }
    }
}

/// Compact `#![no_std]` monotone Huber/affine debias + EV/ROI conformal `sigma`
/// calibrator for a single observation head (expressed in DoF-normalized or
/// image-plane pulse-equivalent units scaled by `unit_um`, typically
/// `um_per_step` or `r_crit_um`).
///
/// Given raw `(y_raw, sig_raw)` in calibrator units (where `y_raw` is either
/// predicted absolute extension `z_fg >= 0` for `Scene` or relative defocus
/// `dz` for `SplitPupil` / `Defocus`):
///
/// 1. Raw affine/monotone-knot debias:
///    `y_fit = slope * y_raw + intercept_ev[b] + sig_bias * sig_raw + knot_interp(y_raw)`
/// 2. OOF shrinkage + zero-defocus preservation (when `zero_preserve_units > 0`):
///    `w = shrinkage * (y_raw^2 / (y_raw^2 + zero_preserve_units^2))`
///    `y_cal = (1 - w) * y_raw + w * y_fit`
///    (clamped to `>= 0` when `non_negative` is true).
/// 3. Conservative EV-bucket & ROI-zone conformal uncertainty:
///    `sig_base = hypot(sig_raw * sigma_scale_ev[b] * sigma_scale_zone[z], rel_sigma_slope * |y_cal|)`
///    `sig_floor = max(sigma_floor_ev[b], tight_floor_units when sig_raw <= tight_thresh_units)`
///    `sig_cal = max(sig_base, sig_floor) * conformal_inflate * aux_inflate(alias, bimodal, valid)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ObsCalibrator {
    /// Shrinkage weight in `[0.0, 1.0]` (`0.0` = exact identity on mean).
    pub shrinkage: f64,
    /// Strictly positive monotone slope in `(0.05, 2.0]`.
    pub slope: f64,
    /// Per-EV-bucket additive intercept (`[Bright, Mid, Dark]`, calibrator units).
    pub intercept_ev: [f64; OBS_CAL_EV_BUCKETS],
    /// Uncertainty-proportional debias coefficient (`[-2.0, 2.0]`); corrects
    /// heteroscedastic prior-pull bias when `sig_raw` is large.
    pub sig_bias: f64,
    /// Optional smooth zero-defocus preservation radius (`>= 0`, calibrator units).
    /// When `> 0`, debias vanishes quadratically as `|y_raw| -> 0` so at-focus
    /// verification reads remain strictly unbiased at zero disparity.
    pub zero_preserve_units: f64,
    /// Number of active monotone piecewise-linear knots (`0..=OBS_CAL_MAX_KNOTS`).
    #[serde(default)]
    pub num_knots: usize,
    /// Strictly increasing knot positions in calibrator units.
    #[serde(default)]
    pub knot_x: [f64; OBS_CAL_MAX_KNOTS],
    /// Monotone-constrained knot targets `y_knot` (used instead of `slope * y` when `num_knots >= 2`).
    #[serde(default)]
    pub knot_y: [f64; OBS_CAL_MAX_KNOTS],
    /// Clamp calibrated mean to `>= 0.0` (true for absolute-extension `Scene` head).
    #[serde(default)]
    pub non_negative: bool,
    /// Per-EV-bucket conformal `sigma` multiplier (`[Bright, Mid, Dark]`, each in `[0.25, 8.0]`).
    pub sigma_scale_ev: [f64; OBS_CAL_EV_BUCKETS],
    /// Per-ROI-zone conformal `sigma` multiplier (`[CentralPdaf, OuterNoPdaf]`, each in `[0.25, 8.0]`).
    pub sigma_scale_zone: [f64; OBS_CAL_ROI_ZONES],
    /// Per-EV-bucket minimum conformal `sigma` floor (`>= 0`, calibrator units).
    pub sigma_floor_ev: [f64; OBS_CAL_EV_BUCKETS],
    /// Per-ROI-zone minimum conformal `sigma` floor (`[CentralPdaf, OuterNoPdaf]`, `>= 0`,
    /// calibrator units; guards `!has_pdaf` DR uncertainty on `Scene` and `D2-U`/`D3-U`).
    #[serde(default)]
    pub sigma_floor_zone: [f64; OBS_CAL_ROI_ZONES],
    /// Magnitude-proportional conformal uncertainty slope (`[0.0, 1.5]`).
    #[serde(default)]
    pub rel_sigma_slope: f64,
    /// Optional monotone upper-tail saturation ceiling on `y_cal` (`0.0` = disabled;
    /// `> 0.0` clamps extreme positive upper-tail runaway to OOF-supported range).
    #[serde(default)]
    pub upper_cap_units: f64,
    /// Raw-prediction threshold above which `upper_tail_sigma_slope` inflates uncertainty
    /// (`>= 0`, calibrator units; unused when `upper_tail_sigma_slope == 0.0`).
    #[serde(default)]
    pub upper_tail_thresh: f64,
    /// Heteroscedastic upper-tail conformal `sigma` slope (`[0.0, 3.0]`, applied via
    /// `hypot(sig, slope * max(0, y_raw - upper_tail_thresh))`).
    #[serde(default)]
    pub upper_tail_sigma_slope: f64,
    /// Conservative global OOF quantile inflation (`[0.5, 4.0]`; `>= 1.0` guards `train -> val` shift).
    pub conformal_inflate: f64,
    /// Raw-`sigma` threshold below which `tight_sigma_floor` activates (`>= 0`, guards tight-`SP` overconfidence).
    #[serde(default)]
    pub tight_sigma_thresh: f64,
    /// Conservative minimum `sigma` applied when `sig_raw <= tight_sigma_thresh` (`>= 0`).
    #[serde(default)]
    pub tight_sigma_floor: f64,
    /// Additional variance-inflation coefficient on `p_alias^2` (`[0.0, 6.0]`).
    #[serde(default)]
    pub alias_sigma_gain: f64,
    /// Additional variance-inflation coefficient on `p_bimodal` (`[0.0, 4.0]`).
    #[serde(default)]
    pub bimodal_sigma_gain: f64,
    /// Additional variance-inflation coefficient on `(1 - p_valid)` (`[0.0, 4.0]`).
    #[serde(default)]
    pub low_valid_sigma_gain: f64,
}

impl Default for ObsCalibrator {
    fn default() -> Self {
        Self::identity()
    }
}

impl ObsCalibrator {
    /// Exact identity calibrator (`y_cal == y_raw`, `sig_cal == sig_raw`).
    pub const fn identity() -> Self {
        Self {
            shrinkage: 0.0,
            slope: 1.0,
            intercept_ev: [0.0; OBS_CAL_EV_BUCKETS],
            sig_bias: 0.0,
            zero_preserve_units: 0.0,
            num_knots: 0,
            knot_x: [0.0; OBS_CAL_MAX_KNOTS],
            knot_y: [0.0; OBS_CAL_MAX_KNOTS],
            non_negative: false,
            sigma_scale_ev: [1.0; OBS_CAL_EV_BUCKETS],
            sigma_scale_zone: [1.0; OBS_CAL_ROI_ZONES],
            sigma_floor_ev: [0.0; OBS_CAL_EV_BUCKETS],
            sigma_floor_zone: [0.0; OBS_CAL_ROI_ZONES],
            rel_sigma_slope: 0.0,
            upper_cap_units: 0.0,
            upper_tail_thresh: 0.0,
            upper_tail_sigma_slope: 0.0,
            conformal_inflate: 1.0,
            tight_sigma_thresh: 0.0,
            tight_sigma_floor: 0.0,
            alias_sigma_gain: 0.0,
            bimodal_sigma_gain: 0.0,
            low_valid_sigma_gain: 0.0,
        }
    }

    /// Validates finiteness, domain bounds, and strict monotonicity at parse/attach boundaries.
    pub fn is_valid(&self) -> bool {
        if !self.shrinkage.is_finite()
            || !(0.0..=1.0).contains(&self.shrinkage)
            || !self.slope.is_finite()
            || !(0.05..=2.0).contains(&self.slope)
            || !self.sig_bias.is_finite()
            || !(-2.0..=2.0).contains(&self.sig_bias)
            || !self.zero_preserve_units.is_finite()
            || self.zero_preserve_units < 0.0
            || !self.rel_sigma_slope.is_finite()
            || !(0.0..=1.5).contains(&self.rel_sigma_slope)
            || !self.upper_cap_units.is_finite()
            || !(0.0..=20_000.0).contains(&self.upper_cap_units)
            || !self.upper_tail_thresh.is_finite()
            || !(0.0..=20_000.0).contains(&self.upper_tail_thresh)
            || !self.upper_tail_sigma_slope.is_finite()
            || !(0.0..=3.0).contains(&self.upper_tail_sigma_slope)
            || !self.conformal_inflate.is_finite()
            || !(0.5..=4.0).contains(&self.conformal_inflate)
            || !self.tight_sigma_thresh.is_finite()
            || self.tight_sigma_thresh < 0.0
            || !self.tight_sigma_floor.is_finite()
            || self.tight_sigma_floor < 0.0
            || !self.alias_sigma_gain.is_finite()
            || !(0.0..=6.0).contains(&self.alias_sigma_gain)
            || !self.bimodal_sigma_gain.is_finite()
            || !(0.0..=4.0).contains(&self.bimodal_sigma_gain)
            || !self.low_valid_sigma_gain.is_finite()
            || !(0.0..=4.0).contains(&self.low_valid_sigma_gain)
        {
            return false;
        }
        if self
            .intercept_ev
            .iter()
            .any(|v| !v.is_finite() || v.abs() > 2_000.0)
        {
            return false;
        }
        if self
            .sigma_scale_ev
            .iter()
            .any(|v| !v.is_finite() || !(0.25..=8.0).contains(v))
        {
            return false;
        }
        if self
            .sigma_scale_zone
            .iter()
            .any(|v| !v.is_finite() || !(0.25..=8.0).contains(v))
        {
            return false;
        }
        if self
            .sigma_floor_ev
            .iter()
            .any(|v| !v.is_finite() || !(0.0..=2_000.0).contains(v))
        {
            return false;
        }
        if self
            .sigma_floor_zone
            .iter()
            .any(|v| !v.is_finite() || !(0.0..=2_000.0).contains(v))
        {
            return false;
        }
        if self.num_knots == 1 || self.num_knots > OBS_CAL_MAX_KNOTS {
            return false;
        }
        if self.num_knots >= 2 {
            for i in 0..self.num_knots {
                if !self.knot_x[i].is_finite() || !self.knot_y[i].is_finite() {
                    return false;
                }
                if i > 0
                    && (self.knot_x[i] <= self.knot_x[i - 1] || self.knot_y[i] < self.knot_y[i - 1])
                {
                    return false;
                }
            }
        }
        true
    }

    #[inline]
    fn eval_monotone_curve(&self, y: f64) -> f64 {
        let k = self.num_knots;
        if k < 2 {
            return self.slope * y;
        }
        if y <= self.knot_x[0] {
            let s0 = ((self.knot_y[1] - self.knot_y[0])
                / (self.knot_x[1] - self.knot_x[0]).max(1e-9))
            .clamp(0.05, 2.0);
            return self.knot_y[0] + s0 * (y - self.knot_x[0]);
        }
        if y >= self.knot_x[k - 1] {
            // Preserve legacy `[0.05, 2.0]` upper-slope clamp unless opt-in `upper_cap_units > 0.0`
            // explicitly enables bounded/flat upper-tail extrapolation.
            let sl_min = if self.upper_cap_units > 0.0 {
                0.0
            } else {
                0.05
            };
            let sl = ((self.knot_y[k - 1] - self.knot_y[k - 2])
                / (self.knot_x[k - 1] - self.knot_x[k - 2]).max(1e-9))
            .clamp(sl_min, 2.0);
            return self.knot_y[k - 1] + sl * (y - self.knot_x[k - 1]);
        }
        for i in 1..k {
            if y <= self.knot_x[i] {
                let t = (y - self.knot_x[i - 1]) / (self.knot_x[i] - self.knot_x[i - 1]).max(1e-9);
                return self.knot_y[i - 1] + t * (self.knot_y[i] - self.knot_y[i - 1]);
            }
        }
        self.knot_y[k - 1]
    }

    /// Applies monotone shrunk debias and EV/ROI conformal `sigma` scaling to
    /// `(y_raw, sig_raw)`. Returns `None` on non-finite or non-positive `sig_raw`.
    pub fn apply(&self, y_raw: f64, sig_raw: f64, ctx: &ObsCalContext) -> Option<(f64, f64)> {
        if !y_raw.is_finite() || !sig_raw.is_finite() || sig_raw <= 0.0 {
            return None;
        }
        let eb = ObsEvBucket::from_ev(ctx.ev).index();
        let zb = ObsRoiZone::from_in_pdaf(ctx.in_pdaf).index();

        let y_fit =
            self.eval_monotone_curve(y_raw) + self.intercept_ev[eb] + self.sig_bias * sig_raw;
        let taper = if self.zero_preserve_units > 0.0 {
            let z2 = self.zero_preserve_units * self.zero_preserve_units;
            let y2 = y_raw * y_raw;
            y2 / (y2 + z2).max(1e-12)
        } else {
            1.0
        };
        let w = (self.shrinkage * taper).clamp(0.0, 1.0);
        let mut y_cal = (1.0 - w) * y_raw + w * y_fit;
        if self.upper_cap_units > 0.0 && self.shrinkage > 0.0 && y_cal > self.upper_cap_units {
            y_cal = self.upper_cap_units;
        }
        if self.non_negative && y_cal < 0.0 {
            y_cal = 0.0;
        }

        let sc = self.sigma_scale_ev[eb] * self.sigma_scale_zone[zb];
        let mut sig = (sig_raw * sc).hypot(self.rel_sigma_slope * y_cal.abs());
        if self.upper_tail_sigma_slope > 0.0 && y_raw > self.upper_tail_thresh {
            sig = sig.hypot(self.upper_tail_sigma_slope * (y_raw - self.upper_tail_thresh));
        }
        let mut floor = self.sigma_floor_ev[eb].max(self.sigma_floor_zone[zb]);
        if self.tight_sigma_thresh > 0.0 && sig_raw <= self.tight_sigma_thresh {
            // Smoothly blend in the tight-sigma conformal floor without a step inversion:
            // `max(sig, tight_sigma_floor)` keeps calibrated uncertainty monotone non-decreasing.
            floor = floor.max(self.tight_sigma_floor);
        }
        sig = sig.max(floor) * self.conformal_inflate;

        let pa = if ctx.p_alias.is_finite() {
            ctx.p_alias.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let pb = if ctx.p_bimodal.is_finite() {
            ctx.p_bimodal.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let pv = if ctx.p_valid.is_finite() {
            ctx.p_valid.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let aux = (1.0 + self.alias_sigma_gain * pa * pa)
            * (1.0 + self.bimodal_sigma_gain * pb)
            * (1.0 + self.low_valid_sigma_gain * (1.0 - pv));
        let sig_out = (sig * aux).max(1e-6);
        if !y_cal.is_finite() || !sig_out.is_finite() {
            return None;
        }
        Some((y_cal, sig_out))
    }
}

/// Multi-head scene-grouped OOF observation calibrator bundle covering
/// `SceneNet-U`, `SplitPupilNet-UT` (`P2-UT` / `P3-UT`), `DefocusNet-2` (`D2-U`),
/// and `DefocusNet-3` (`D3-U`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ObsCalibratorSet {
    #[serde(default)]
    pub scene: ObsCalibrator,
    #[serde(default)]
    pub sp: ObsCalibrator,
    #[serde(default)]
    pub dfd2: ObsCalibrator,
    #[serde(default)]
    pub dfd3: ObsCalibrator,
}

impl ObsCalibratorSet {
    /// Exact all-identity bundle.
    pub const fn identity() -> Self {
        Self {
            scene: ObsCalibrator::identity(),
            sp: ObsCalibrator::identity(),
            dfd2: ObsCalibrator::identity(),
            dfd3: ObsCalibrator::identity(),
        }
    }

    /// Validates all four head calibrators at configuration boundaries.
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.scene.is_valid() && self.sp.is_valid() && self.dfd2.is_valid() && self.dfd3.is_valid()
    }
}

/// Optional `!has_pdaf` (`outer_37` & CDAF-only camera) Platt parameters paired with
/// [`PolicyCalibrator`] so phase-free CDAF/DfD commit and bracket decisions receive
/// regime-specific OOF probability calibration without disturbing `has_pdaf` Platt scaling.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PolicyZonePlatt {
    pub hit_lock_scale: f64,
    pub hit_lock_bias: f64,
    pub fl_lock_scale: f64,
    pub fl_lock_bias: f64,
    pub hit_verify_scale: f64,
    pub hit_verify_bias: f64,
    pub fl_verify_scale: f64,
    pub fl_verify_bias: f64,
    pub dt_scale: f64,
    pub dt_bias: f64,
    pub dt_max_ms: f64,
    #[serde(default = "default_one")]
    pub bracket_scale: f64,
    #[serde(default)]
    pub bracket_bias: f64,
}

impl Default for PolicyZonePlatt {
    fn default() -> Self {
        Self::identity()
    }
}

impl PolicyZonePlatt {
    /// Exact identity zone Platt parameters.
    pub const fn identity() -> Self {
        Self {
            hit_lock_scale: 1.0,
            hit_lock_bias: 0.0,
            fl_lock_scale: 1.0,
            fl_lock_bias: 0.0,
            hit_verify_scale: 1.0,
            hit_verify_bias: 0.0,
            fl_verify_scale: 1.0,
            fl_verify_bias: 0.0,
            dt_scale: 1.0,
            dt_bias: 0.0,
            dt_max_ms: 220.0,
            bracket_scale: 1.0,
            bracket_bias: 0.0,
        }
    }

    /// Validates all scales/biases at configuration boundaries.
    pub fn is_valid(&self) -> bool {
        let pos = |s: f64| s.is_finite() && (0.05..=10.0).contains(&s);
        let bias = |b: f64| b.is_finite() && (-10.0..=10.0).contains(&b);
        pos(self.hit_lock_scale)
            && bias(self.hit_lock_bias)
            && pos(self.fl_lock_scale)
            && bias(self.fl_lock_bias)
            && pos(self.hit_verify_scale)
            && bias(self.hit_verify_bias)
            && pos(self.fl_verify_scale)
            && bias(self.fl_verify_bias)
            && pos(self.dt_scale)
            && bias(self.dt_bias)
            && self.dt_max_ms.is_finite()
            && (10.0..=1_000.0).contains(&self.dt_max_ms)
            && pos(self.bracket_scale)
            && bias(self.bracket_bias)
    }

    /// Maps raw 6-D `PolicyNetS8` logits to `(NeuralPolicyHint, p_prefer_bracket)`.
    pub fn calibrate(&self, logits: &[f32; 6]) -> Option<(NeuralPolicyHint, f64)> {
        if logits.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let p_hit_lock =
            sigmoid_cal(self.hit_lock_scale * f64::from(logits[0]) + self.hit_lock_bias);
        let p_fl_lock = sigmoid_cal(self.fl_lock_scale * f64::from(logits[1]) + self.fl_lock_bias);
        let p_hit_verify =
            sigmoid_cal(self.hit_verify_scale * f64::from(logits[2]) + self.hit_verify_bias);
        let p_fl_verify =
            sigmoid_cal(self.fl_verify_scale * f64::from(logits[3]) + self.fl_verify_bias);
        let dt_frac = sigmoid_cal(self.dt_scale * f64::from(logits[4]) + self.dt_bias);
        if !self.dt_max_ms.is_finite() || self.dt_max_ms <= 0.0 {
            return None;
        }
        let dt_lo = 4.0_f64.min(self.dt_max_ms);
        let pred_verify_dt_ms = (dt_frac * self.dt_max_ms).clamp(dt_lo, self.dt_max_ms);
        let p_bracket = sigmoid_cal(self.bracket_scale * f64::from(logits[5]) + self.bracket_bias);
        let hint = NeuralPolicyHint {
            p_hit_lock,
            p_fl_lock,
            p_hit_verify,
            p_fl_verify,
            pred_verify_dt_ms,
        };
        hint.is_valid().then_some((hint, p_bracket))
    }
}

/// Compact `#![no_std]` scene-grouped OOF Platt / temperature calibrator for
/// `PolicyNetS8` raw logits `[logit_hit_lock, logit_fl_lock, logit_hit_verify,
/// logit_fl_verify, logit_verify_dt, logit_prefer_bracket]`, with optional
/// `has_pdaf`-conditioned `!has_pdaf` branch (`no_pdaf`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PolicyCalibrator {
    /// Platt slope (`1 / T`) and intercept for `p_hit_lock`.
    pub hit_lock_scale: f64,
    pub hit_lock_bias: f64,
    /// Platt slope (`1 / T`) and intercept for `p_fl_lock` (bias includes optional
    /// conservative upper-quantile log-odds margin against `train -> val` shift).
    pub fl_lock_scale: f64,
    pub fl_lock_bias: f64,
    /// Platt slope (`1 / T`) and intercept for `p_hit_verify`.
    pub hit_verify_scale: f64,
    pub hit_verify_bias: f64,
    /// Platt slope (`1 / T`) and intercept for `p_fl_verify`.
    pub fl_verify_scale: f64,
    pub fl_verify_bias: f64,
    /// Full-scale verify duration (`ms`) multiplying `sigmoid(dt_scale * l4 + dt_bias)`.
    pub dt_scale: f64,
    pub dt_bias: f64,
    pub dt_max_ms: f64,
    /// Platt slope (`1 / T`) and intercept for `p_prefer_bracket` (6th logit).
    #[serde(default = "default_one")]
    pub bracket_scale: f64,
    #[serde(default)]
    pub bracket_bias: f64,
    /// Optional `!has_pdaf` (`outer_37` / CDAF-only) OOF Platt branch; when `None`,
    /// [`Self::calibrate_for_zone`] uses the primary Platt parameters identically for both zones.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_pdaf: Option<PolicyZonePlatt>,
}

const fn default_one() -> f64 {
    1.0
}

impl Default for PolicyCalibrator {
    fn default() -> Self {
        Self::identity()
    }
}

#[inline]
fn sigmoid_cal(x: f64) -> f64 {
    if !x.is_finite() {
        return 0.5;
    }
    let c = x.clamp(-40.0, 40.0);
    if c >= 0.0 {
        1.0 / (1.0 + (-c).exp())
    } else {
        let e = c.exp();
        e / (1.0 + e)
    }
}

impl PolicyCalibrator {
    /// Exact identity mapping matching legacy `PolicyNetS8 v1` post-processing.
    pub const fn identity() -> Self {
        Self {
            hit_lock_scale: 1.0,
            hit_lock_bias: 0.0,
            fl_lock_scale: 1.0,
            fl_lock_bias: 0.0,
            hit_verify_scale: 1.0,
            hit_verify_bias: 0.0,
            fl_verify_scale: 1.0,
            fl_verify_bias: 0.0,
            dt_scale: 1.0,
            dt_bias: 0.0,
            dt_max_ms: 220.0,
            bracket_scale: 1.0,
            bracket_bias: 0.0,
            no_pdaf: None,
        }
    }

    #[inline]
    const fn primary_platt(&self) -> PolicyZonePlatt {
        PolicyZonePlatt {
            hit_lock_scale: self.hit_lock_scale,
            hit_lock_bias: self.hit_lock_bias,
            fl_lock_scale: self.fl_lock_scale,
            fl_lock_bias: self.fl_lock_bias,
            hit_verify_scale: self.hit_verify_scale,
            hit_verify_bias: self.hit_verify_bias,
            fl_verify_scale: self.fl_verify_scale,
            fl_verify_bias: self.fl_verify_bias,
            dt_scale: self.dt_scale,
            dt_bias: self.dt_bias,
            dt_max_ms: self.dt_max_ms,
            bracket_scale: self.bracket_scale,
            bracket_bias: self.bracket_bias,
        }
    }

    /// Validates all Platt scales/biases (including optional `no_pdaf`) at configuration boundaries.
    pub fn is_valid(&self) -> bool {
        self.primary_platt().is_valid()
            && self.no_pdaf.as_ref().is_none_or(PolicyZonePlatt::is_valid)
    }

    /// Maps raw 6-D `PolicyNetS8` logits to `(NeuralPolicyHint, p_prefer_bracket)`
    /// (with expected refine hit gain `p_hit_verify - p_hit_lock`).
    pub fn calibrate(&self, logits: &[f32; 6]) -> Option<(NeuralPolicyHint, f64)> {
        self.primary_platt().calibrate(logits)
    }

    /// Regime-conditioned mapping using runtime-observable `has_pdaf`: applies
    /// `self.no_pdaf` when `!has_pdaf` and configured, otherwise [`Self::calibrate`].
    #[inline]
    pub fn calibrate_for_zone(
        &self,
        logits: &[f32; 6],
        has_pdaf: bool,
    ) -> Option<(NeuralPolicyHint, f64)> {
        if !has_pdaf {
            if let Some(ref np) = self.no_pdaf {
                return np.calibrate(logits);
            }
        }
        self.calibrate(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx(ev: f64, in_pdaf: bool) -> ObsCalContext {
        ObsCalContext {
            ev,
            in_pdaf,
            p_valid: 0.95,
            p_alias: 0.05,
            p_bimodal: 0.10,
            stack_k: 1,
            r_crit_um: 14.0,
        }
    }

    #[test]
    fn identity_obs_calibrator_is_exact_no_op_and_rejects_nonfinite() {
        let cal = ObsCalibrator::default();
        assert!(cal.is_valid());
        assert!(ObsCalibratorSet::default().is_valid());
        for &(y, s, ev, pd) in &[
            (-120.5, 8.25, 12.0, true),
            (0.0, 2.0, 0.0, true),
            (340.75, 45.5, -4.0, false),
        ] {
            let (yc, sc) = cal.apply(y, s, &ctx(ev, pd)).expect("finite");
            assert_eq!(yc, y);
            assert_eq!(sc, s);
        }
        assert!(cal.apply(f64::NAN, 5.0, &ctx(6.0, true)).is_none());
        assert!(cal.apply(5.0, f64::INFINITY, &ctx(6.0, true)).is_none());
        assert!(cal.apply(5.0, 0.0, &ctx(6.0, true)).is_none());
        assert!(cal.apply(5.0, -1.0, &ctx(6.0, true)).is_none());
    }

    #[test]
    fn obs_calibrator_shrinkage_zero_preserve_and_monotone_knots() {
        let cal = ObsCalibrator {
            shrinkage: 0.80,
            slope: 0.90,
            intercept_ev: [-20.0, -25.0, -35.0],
            sig_bias: -0.25,
            zero_preserve_units: 12.0,
            sigma_scale_ev: [1.05, 1.15, 1.35],
            sigma_scale_zone: [1.00, 1.25],
            sigma_floor_ev: [3.0, 5.0, 8.0],
            conformal_inflate: 1.12,
            tight_sigma_thresh: 6.0,
            tight_sigma_floor: 7.5,
            ..ObsCalibrator::default()
        };
        assert!(cal.is_valid());
        // Exact zero-defocus preservation: at y_raw == 0 with zero_preserve_units > 0, yc == 0.
        let (y0, s0) = cal.apply(0.0, 4.0, &ctx(6.0, true)).unwrap();
        assert!(y0.abs() < 1e-12, "zero-preserve violated: {y0}");
        // Conservative tight-SP overconfidence floor activates when sig_raw <= tight_sigma_thresh.
        assert!(s0 >= 7.5, "tight_sigma_floor not enforced: {s0}");
        // Positive near-bias pulled down in dark & outer zone gets strictly wider conformal sigma.
        let (yb, sb) = cal.apply(200.0, 30.0, &ctx(8.0, true)).unwrap();
        let (yd, sd) = cal.apply(200.0, 30.0, &ctx(-3.0, false)).unwrap();
        assert!(yb < 200.0 && yd < yb);
        assert!(sd > sb * 1.45);
        // Zero shrinkage restores exact identity on mean even with active intercepts.
        let mut s_zero = cal;
        s_zero.shrinkage = 0.0;
        let (yz, _) = s_zero.apply(123.4, 20.0, &ctx(-3.0, false)).unwrap();
        assert!((yz - 123.4).abs() < 1e-12);

        // Piecewise-linear monotone knot table preserves ordering and rejects non-monotone knots.
        let mut kcal = ObsCalibrator {
            shrinkage: 1.0,
            non_negative: true,
            num_knots: 4,
            ..ObsCalibrator::default()
        };
        kcal.knot_x[..4].copy_from_slice(&[0.0, 100.0, 300.0, 600.0]);
        kcal.knot_y[..4].copy_from_slice(&[0.0, 80.0, 250.0, 540.0]);
        assert!(kcal.is_valid());
        let mut prev = -1.0;
        for step in -2..=14 {
            let x = f64::from(step) * 50.0;
            let (yk, _) = kcal.apply(x, 15.0, &ctx(4.0, true)).unwrap();
            assert!(yk >= 0.0 && yk >= prev - 1e-12);
            prev = yk;
        }
        kcal.knot_y[2] = 70.0;
        assert!(!kcal.is_valid());
    }

    #[test]
    fn policy_calibrator_platt_bounds_and_extreme_logit_stability() {
        let mut pc = PolicyCalibrator {
            fl_lock_scale: 0.55,
            fl_lock_bias: 0.16,
            dt_max_ms: 220.0,
            ..PolicyCalibrator::default()
        };
        assert!(pc.is_valid());
        let (h0, pb0) = pc.calibrate(&[0.0; 6]).unwrap();
        // Positive fl_lock_bias conservatively inflates p_fl_lock above 0.5 at zero logit.
        assert!(h0.p_fl_lock > 0.53 && (h0.p_hit_lock - 0.5).abs() < 1e-9);
        assert!((pb0 - 0.5).abs() < 1e-9);
        // Extreme finite logits never panic or produce NaN; non-finite rejected fail-closed.
        let (he, pbe) = pc
            .calibrate(&[1e6, -1e6, 500.0, -500.0, 1e4, -1e4])
            .unwrap();
        assert!(he.is_valid() && (0.0..=1.0).contains(&pbe));
        assert!((he.pred_verify_dt_ms - 220.0).abs() < 1e-6);
        assert!(pc.calibrate(&[f32::NAN, 0.0, 0.0, 0.0, 0.0, 0.0]).is_none());
        // Direct calls with `dt_max_ms < 4.0`, `<= 0`, or non-finite never panic.
        for bad_dt in [0.0, -5.0, f64::NAN, f64::INFINITY] {
            let p_bad = PolicyCalibrator {
                dt_max_ms: bad_dt,
                ..PolicyCalibrator::default()
            };
            assert!(p_bad.calibrate(&[0.0; 6]).is_none());
        }
        let p_tiny = PolicyCalibrator {
            dt_max_ms: 1.5,
            ..PolicyCalibrator::default()
        };
        let (ht, _) = p_tiny.calibrate(&[0.0; 6]).unwrap();
        assert!(ht.pred_verify_dt_ms > 0.0 && ht.pred_verify_dt_ms <= 1.5);
        pc.fl_lock_scale = -0.1;
        assert!(!pc.is_valid());
    }

    #[test]
    fn upper_tail_debias_zone_floor_and_has_pdaf_policy_calibrator() {
        let mut sc = ObsCalibrator {
            shrinkage: 0.96,
            non_negative: true,
            num_knots: 4,
            sigma_floor_ev: [80.0, 95.0, 120.0],
            sigma_floor_zone: [80.0, 145.0],
            upper_cap_units: 750.0,
            upper_tail_thresh: 500.0,
            upper_tail_sigma_slope: 0.55,
            conformal_inflate: 1.05,
            ..ObsCalibrator::default()
        };
        sc.knot_x[..4].copy_from_slice(&[0.0, 250.0, 650.0, 1_800.0]);
        sc.knot_y[..4].copy_from_slice(&[40.0, 160.0, 480.0, 480.0]);
        assert!(sc.is_valid());
        // Upper-tail runaway (3,200 um) is compressed below upper_cap_units with wide sigma.
        let (y_hi, s_hi) = sc.apply(3_200.0, 600.0, &ctx(-3.0, false)).unwrap();
        let (y_md, s_md) = sc.apply(300.0, 110.0, &ctx(4.0, true)).unwrap();
        assert!(y_hi <= 750.0 && y_hi >= y_md);
        assert!(s_hi > 1_500.0 && s_hi > s_md * 4.0);
        // OuterNoPdaf sigma_floor_zone raises small-sigma floor strictly above CentralPdaf.
        let (_, s_c) = sc.apply(200.0, 30.0, &ctx(6.0, true)).unwrap();
        let (_, s_o) = sc.apply(200.0, 30.0, &ctx(6.0, false)).unwrap();
        assert!(s_o > s_c && s_o >= 145.0 * 1.05);

        let pcal = PolicyCalibrator {
            fl_lock_scale: 0.70,
            fl_lock_bias: -0.10,
            no_pdaf: Some(PolicyZonePlatt {
                fl_lock_scale: 0.95,
                fl_lock_bias: 0.45,
                ..PolicyZonePlatt::identity()
            }),
            ..PolicyCalibrator::identity()
        };
        assert!(pcal.is_valid());
        let (hp, _) = pcal.calibrate_for_zone(&[0.0; 6], true).unwrap();
        let (hnp, _) = pcal.calibrate_for_zone(&[0.0; 6], false).unwrap();
        assert!(hp.p_fl_lock < 0.5 && hnp.p_fl_lock > 0.6);
        let id = PolicyCalibrator::identity();
        assert_eq!(
            id.calibrate_for_zone(&[0.3, -0.7, 0.5, -1.2, 0.1, -0.4], false),
            id.calibrate(&[0.3, -0.7, 0.5, -1.2, 0.1, -0.4])
        );
        let bad = PolicyCalibrator {
            no_pdaf: Some(PolicyZonePlatt {
                fl_lock_bias: f64::NAN,
                ..PolicyZonePlatt::identity()
            }),
            ..PolicyCalibrator::identity()
        };
        assert!(!bad.is_valid());

        // Legacy (`upper_cap_units == 0.0`) flat final knot preserves `0.05` min upper slope;
        // opt-in `upper_cap_units > 0.0` allows exact `0.0` flat upper-tail extrapolation.
        let mut legacy = ObsCalibrator {
            shrinkage: 1.0,
            num_knots: 3,
            ..ObsCalibrator::identity()
        };
        legacy.knot_x[..3].copy_from_slice(&[0.0, 50.0, 100.0]);
        legacy.knot_y[..3].copy_from_slice(&[20.0, 50.0, 50.0]);
        assert!((legacy.apply(200.0, 10.0, &ctx(4.0, true)).unwrap().0 - 55.0).abs() < 1e-9);
        let mut capped = legacy;
        capped.upper_cap_units = 100.0;
        assert!((capped.apply(200.0, 10.0, &ctx(4.0, true)).unwrap().0 - 50.0).abs() < 1e-9);
    }
}
