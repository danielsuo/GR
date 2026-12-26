//! Camera-agnostic, `#![no_std]`, `#![forbid(unsafe_code)]` opt-in conjugate
//! bracket-refine endgame ([`ConjBracketMode`]), strictly non-double-counted
//! 4-channel conjugate belief ([`SeparateBeliefChannels`]: `SP`, `DfD`, `CDAF`,
//! and zero-lock-authority Cauchy-gated `Scene`), pan/move/jump-flushed
//! stationary `K <= 8` dark-stack phase window ([`DarkStackWindow`]), and
//! monotone speed-to-guarded `alpha` commit schedule ([`ConjScheduleConfig`])
//! for [`BayesAfController`].
//!
//! Every spatial threshold is parameterized strictly by thin-lens optical DoF
//! (`r_crit_um`, `r_fl_um`, hyperfocal extension `z_H`, MFD stroke `z_mfd`) and
//! [`crate::profile::ActuatorSpec`] (`pos_min_steps`, `pos_max_steps`,
//! `infinity_pos_steps`, backlash, velocity) — zero hardcoded camera constants,
//! zero ground-truth `z_subj` or hidden `tol.*` inputs, and bit-exact identity
//! with baseline [`BayesAfController`] whenever [`ConjBracketMode::Off`] (the
//! default) is selected.

#![forbid(unsafe_code)]

#[cfg(not(feature = "std"))]
use crate::math::FloatExt;
use crate::readout::PHASE_WAVE_RING_SLOTS;
use serde::{Deserialize, Serialize};

#[cfg(feature = "alloc")]
use super::afqw::NeuralPolicyHint;
use super::afqw::{AfqwFusionConfig, AfqwFusionDecision, AfqwSceneSignature};

#[cfg(feature = "alloc")]
use super::controller::{BayesAfController, PhaseExtract};
#[cfg(feature = "alloc")]
use super::{
    AfCommand, AfFrameObs, AfObservation, AfStatus, CdafSample, FrameAfCommand, MotorDir,
    SensorModeRequest, SensorReadoutMode, GYRO_PAN_GATE_RAD_S, MAX_ZONE_TILES,
};

/// Fixed capacity of the zero-heap directional Lorentzian CDAF bracket buffer.
pub const MAX_CONJ_BRACKET_PTS: usize = 32;
/// Hard physical upper bound on stationary phase-strip coadd reuse (`K <= 8`).
pub const MAX_DARK_STACK_K: u8 = PHASE_WAVE_RING_SLOTS as u8;
/// Default scene-tile count (`3x3` ROI grid).
pub const CONJ_FG_TILES: usize = 9;

/// Exact cancellation-free two-sided Student-t (`df = 4`) tail mass `P(|T_4| > t)`
/// for `t >= 0` (`1.0` at `t = 0`, `O(t^{-4})` as `t -> +inf`).
#[inline]
pub fn student_t4_two_sided_tail(t: f64) -> f64 {
    if !t.is_finite() || t <= 0.0 {
        return 1.0;
    }
    let d = 4.0 + t * t;
    if !d.is_finite() {
        return 0.0;
    }
    let q = (t / d.sqrt()).clamp(0.0, 1.0);
    let opq = 1.0 + q;
    (8.0 * (2.0 + q) / (d * d * opq * opq)).clamp(0.0, 1.0)
}

/// Exact two-sided Student-t (`df = 4`) central mass `P(|T_4| <= t)`.
#[inline]
pub fn student_t4_central_prob(t: f64) -> f64 {
    (1.0 - student_t4_two_sided_tail(t)).clamp(0.0, 1.0)
}

/// Three-point inverse-Lorentzian sub-sample peak interpolation on `(z0 < z1 < z2)`
/// with local maximum at `z1` (`v1 > v0`, `v1 > v2`). Clamps offset to half-step.
#[inline]
pub fn lorentz_peak_um(z0: f64, v0: f64, z1: f64, v1: f64, z2: f64, v2: f64, floor: f64) -> f64 {
    let fl = 0.78 * floor.max(0.0).min(v0.min(v2));
    let y0 = 1.0 / (v0 - fl).max(1e-12);
    let y1 = 1.0 / (v1 - fl).max(1e-12);
    let y2 = 1.0 / (v2 - fl).max(1e-12);
    let den = y0 - 2.0 * y1 + y2;
    let step = (0.5 * (z2 - z0)).abs().max(1e-6);
    let off = if den > 1e-12 {
        (0.5 * (y0 - y2) / den).clamp(-0.5, 0.5) * step
    } else {
        0.0
    };
    (z1 + off).clamp(z0.min(z2), z0.max(z2))
}

/// Opt-in conjugate bracket-refine and separate-channel controller mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConjBracketMode {
    /// Disabled (default; preserves bit-exact `d947453` behavior).
    #[default]
    Off,
    /// Camera-agnostic seated Near-flank Lorentzian dual-band + 2-tile
    /// closest-foreground CDAF bracket-refine endgame (zero-ML compatible).
    Endgame,
    /// Unified `Endgame` + non-double-counted `SP`/`DfD`/`CDAF`/`Scene`
    /// conjugate belief channels + pan-flushed `K <= 8` stationary dark-stack
    /// window + monotone `alpha` speed-to-guarded commit schedule.
    Full,
}

impl ConjBracketMode {
    /// Stable lowercase identifier for CLI/JSON reporting.
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Endgame => "endgame",
            Self::Full => "full",
        }
    }

    #[inline]
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }
}

/// DoF-normalized, camera-agnostic parameters for the monotone `alpha in [0, 1]`
/// speed-to-guarded commit schedule and `PolicyNetS8` active stopping rule.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConjScheduleConfig {
    /// Scale multiplier on the `alpha`-scheduled Student-t4 false-lock cap (`[0.1, 4.0]`).
    pub fl_cap_scale: f64,
    /// Tight-alpha (`alpha = 1.0`) sensor-sigma cap in units of `r_crit_um` (`[0.25, 2.5]`).
    pub sp_sig_cap_tight_dof: f64,
    /// Extra sensor-sigma allowance at `alpha = 0.0` in units of `r_crit_um` (`[0.0, 4.0]`).
    pub sp_sig_cap_speed_dof: f64,
    /// Exponent shaping `(1 - alpha)^p` transition from speed to guarded commit (`[0.6, 3.5]`).
    pub sp_sig_cap_exp: f64,
    /// Direct `DfD` sensor-sigma cap at `alpha = 1.0` in `r_crit_um` (`[0.25, 2.5]`).
    pub dfd_sig_cap_tight_dof: f64,
    /// Extra direct `DfD` sensor-sigma allowance at `alpha = 0.0` in `r_crit_um` (`[0.0, 4.0]`).
    pub dfd_sig_cap_speed_dof: f64,
    /// DR-slope-safe 1-step Near-flank radius at canonical `alpha` in `r_crit_um` (`[1.0, 14.0]`).
    pub slope_safe_dof: f64,
    /// Irreducible unit PDAF zero-point calibration floor in `r_crit_um` (`[0.05, 0.8]`).
    pub sp_zp_floor_dof: f64,
    /// Maximum stationary dark-stack count `K in 1..=8`.
    pub dark_stack_cap: u8,
    /// Enable bimodal closest-foreground bracket verification on far-wall locks.
    pub enable_bimodal_fg_check: bool,
    /// Enable ultra-fast high-`alpha` sub-pulse CDAF trim on borderline `SP` uncertainty.
    pub enable_precision_trim: bool,
    /// Weight on calibrated `PolicyNetS8` `p_fl_lock` in `max(p_fl_bayes, w * p_fl_pol)` (`[0.0, 2.5]`).
    pub policy_fl_weight: f64,
    /// Scale on the `alpha`-scheduled `PolicyNetS8` hard false-lock veto (`[0.1, 4.0]`).
    pub policy_veto_scale: f64,
    /// Expected-value-of-verification gain threshold triggering an extra verify/bracket step (`[0.0, 0.5]`).
    pub policy_refine_margin: f64,
    /// Allow high-confidence `PolicyNetS8` (`p_hit >= 0.68`, low `p_fl`) to unlock 1-step commits.
    pub policy_enable_fast_1step: bool,
    /// Allow `PolicyNetS8` to abort hopeless dark/flat episodes early.
    pub policy_enable_abort: bool,
    /// Minimum `p_valid` required at precision tier `alpha >= 0.85` (`[0.25, 0.90]`).
    pub hi_alpha_min_valid: f64,
    /// Require `>= 2` independent phase poses (or tight in-cone arrival) at `alpha >= this` (`[0.5, 1.05]`).
    pub require_2step_alpha: f64,
    /// Opt-in camera-agnostic `!has_pdaf` / `last_sp == None` regime discipline (default `false`
    /// for bit-exact `71362855` backwards compatibility): `D2-U` ambiguity/near-bias & CDAF-sign
    /// guard, direct bright/mid-EV Lorentzian bracket priority with upper-tail-safe anchoring,
    /// and monotone mid/high-`alpha` CDAF/DfD commit verification.
    #[serde(default)]
    pub no_pdaf_guard: bool,
    /// Opt-in 1-step DR-slope and low-light (`EV <= -1.5`) phase-commit verification at
    /// `alpha >= 0.62` (default `false` for bit-exact `71362855` backwards compatibility).
    #[serde(default)]
    pub sp_1step_guard: bool,
}

impl Default for ConjScheduleConfig {
    fn default() -> Self {
        Self {
            fl_cap_scale: 1.0,
            sp_sig_cap_tight_dof: 0.72,
            sp_sig_cap_speed_dof: 1.75,
            sp_sig_cap_exp: 1.55,
            dfd_sig_cap_tight_dof: 0.58,
            dfd_sig_cap_speed_dof: 1.55,
            slope_safe_dof: 4.2,
            sp_zp_floor_dof: 0.20,
            dark_stack_cap: MAX_DARK_STACK_K,
            enable_bimodal_fg_check: true,
            enable_precision_trim: true,
            policy_fl_weight: 1.0,
            policy_veto_scale: 1.0,
            policy_refine_margin: 0.045,
            policy_enable_fast_1step: true,
            policy_enable_abort: true,
            hi_alpha_min_valid: 0.52,
            require_2step_alpha: 0.90,
            no_pdaf_guard: false,
            sp_1step_guard: false,
        }
    }
}

impl ConjScheduleConfig {
    /// Validates configuration bounds at parse/attach time.
    pub fn is_valid(&self) -> bool {
        self.fl_cap_scale.is_finite()
            && (0.1..=4.0).contains(&self.fl_cap_scale)
            && self.sp_sig_cap_tight_dof.is_finite()
            && (0.25..=2.5).contains(&self.sp_sig_cap_tight_dof)
            && self.sp_sig_cap_speed_dof.is_finite()
            && (0.0..=4.0).contains(&self.sp_sig_cap_speed_dof)
            && self.sp_sig_cap_exp.is_finite()
            && (0.6..=3.5).contains(&self.sp_sig_cap_exp)
            && self.dfd_sig_cap_tight_dof.is_finite()
            && (0.25..=2.5).contains(&self.dfd_sig_cap_tight_dof)
            && self.dfd_sig_cap_speed_dof.is_finite()
            && (0.0..=4.0).contains(&self.dfd_sig_cap_speed_dof)
            && self.slope_safe_dof.is_finite()
            && (1.0..=14.0).contains(&self.slope_safe_dof)
            && self.sp_zp_floor_dof.is_finite()
            && (0.05..=0.8).contains(&self.sp_zp_floor_dof)
            && (1..=MAX_DARK_STACK_K).contains(&self.dark_stack_cap)
            && self.policy_fl_weight.is_finite()
            && (0.0..=2.5).contains(&self.policy_fl_weight)
            && self.policy_veto_scale.is_finite()
            && (0.1..=4.0).contains(&self.policy_veto_scale)
            && self.policy_refine_margin.is_finite()
            && (0.0..=0.5).contains(&self.policy_refine_margin)
            && self.hi_alpha_min_valid.is_finite()
            && (0.25..=0.90).contains(&self.hi_alpha_min_valid)
            && self.require_2step_alpha.is_finite()
            && (0.5..=1.05).contains(&self.require_2step_alpha)
    }

    #[cfg(feature = "alloc")]
    #[inline]
    pub(super) fn sp_sig_cap_um(&self, alpha: f64, r_crit_um: f64) -> f64 {
        let a = alpha.clamp(0.0, 1.0);
        let speed_bonus = if a < 0.04 { 0.85 } else { 0.0 };
        let dof = self.sp_sig_cap_tight_dof
            + self.sp_sig_cap_speed_dof * (1.0 - a).powf(self.sp_sig_cap_exp)
            + speed_bonus;
        dof * r_crit_um
    }

    #[cfg(feature = "alloc")]
    #[inline]
    pub(super) fn dfd_sig_cap_um(&self, alpha: f64, r_crit_um: f64) -> f64 {
        let a = alpha.clamp(0.0, 1.0);
        let speed_bonus = if a < 0.04 { 0.85 } else { 0.0 };
        let dof = self.dfd_sig_cap_tight_dof
            + self.dfd_sig_cap_speed_dof * (1.0 - a).powf(2.25)
            + speed_bonus;
        dof * r_crit_um
    }

    /// Smooth monotone Student-t4 false-lock cap across `alpha in [0, 1]`:
    /// generous at `alpha = 0.0` (rapid ballistic corner), `~0.045` at canonical
    /// `alpha = 0.55` (`FL <= 5%` knee), and `~0.008..0.018` at `alpha = 0.85..1.00`
    /// (`FL <= 2% / 1%` certified green-box corner).
    #[cfg(feature = "alloc")]
    #[inline]
    pub(super) fn p_fl_max(&self, alpha: f64) -> f64 {
        let a = alpha.clamp(0.0, 1.0);
        let base = if a < 0.82 {
            0.46 * (0.033_f64 / 0.46).powf((a / 0.82).powf(0.95))
        } else {
            let u = (a - 0.82) / 0.18;
            0.033 * (0.0135_f64 / 0.033).powf(u.powf(0.92))
        };
        (base * self.fl_cap_scale).clamp(1e-4, 0.95)
    }

    /// Smooth monotone `PolicyNetS8` calibrated `p_fl_lock` veto threshold.
    #[cfg(feature = "alloc")]
    #[inline]
    pub(super) fn policy_veto_thresh(&self, alpha: f64) -> f64 {
        let a = alpha.clamp(0.0, 1.0);
        let base = 0.74 * (0.145_f64 / 0.74).powf(a.powf(1.22));
        (base * self.policy_veto_scale).clamp(0.04, 0.98)
    }

    /// Adaptive episode latency ceiling (`ms`) cutting `p95` tail hunting at low/mid
    /// `alpha` while keeping full low-light stacking headroom at high `alpha`.
    #[inline]
    pub fn max_episode_ms(&self, alpha: f64) -> f64 {
        let a = alpha.clamp(0.0, 1.0);
        if a < 0.05 {
            280.0
        } else if a < 0.16 {
            370.0
        } else if a < 0.35 {
            480.0
        } else if a < 0.60 {
            620.0
        } else if a < 0.80 {
            780.0
        } else {
            1_150.0
        }
    }

    /// Speed-vs-accuracy marginal time price (`p_hit` points per `ms`) for optimal stopping.
    #[cfg(feature = "alloc")]
    #[inline]
    pub(super) fn time_price_per_ms(&self, alpha: f64) -> f64 {
        let a = alpha.clamp(0.0, 1.0);
        if a < 0.04 {
            0.020
        } else {
            0.0060 * (0.04_f64).powf(a)
        }
    }
}

/// Strictly camera-observable, DoF-normalized split-aperture and multi-tile
/// foreground/background occlusion cues extracted from one [`AfFrameObs`].
///
/// Zero simulator ground truth, zero camera-specific stroke constants: scales
/// identically across all focal lengths, sensor formats, and phase-detect designs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameOcclusionCues {
    /// Closest high-confidence in-ROI PDAF sub-zone defocus (`µm`) when it lies
    /// substantially nearer (`> target_dz_um + 1.8 * r_crit_um`) than `target_dz_um`.
    pub near_fg_dz_um: Option<f64>,
    /// Depth spread `(max_dz - min_dz) / r_crit_um` across reliable in-ROI PDAF sub-zones.
    pub spread_dof: f64,
    /// Ratio `center_tile_fv / max_edge_tile_fv` in `[0, 1]` when outer edge tiles
    /// are strongly in focus (`1.0` when uniform or low-SNR; small on hollow center).
    pub center_edge_ratio: f64,
    /// Observable left/right half-pupil occlusion asymmetry in `[0, 1]`.
    pub lr_asym: f64,
    /// Observable saturated fraction in `[0, 1]` and secondary correlation peak ratio in `[0, 1]`.
    pub sec_peak: f64,
    /// True on a 1D-horizontal PDAF sensor viewing pure horizontal edges (`fv_v >> 5 * fv_h`).
    pub pure_horiz_1d: bool,
}

impl FrameOcclusionCues {
    /// Extracts strictly observable occlusion & aperture cues from `fobs`.
    #[cfg(feature = "alloc")]
    #[must_use]
    pub fn from_frame(
        fobs: &AfFrameObs,
        target_dz_um: f64,
        r_crit_um: f64,
        has_vertical_pd: bool,
    ) -> Self {
        let rc = r_crit_um.max(1.0);
        let sig_max = (18.5 * rc).max(110.0);
        let mut z_lo = f64::INFINITY;
        let mut z_hi = f64::NEG_INFINITY;
        let mut best_near: Option<f64> = None;
        let mut n_in = 0u8;
        let mut n_lo_hv = 0u8;
        for z in &fobs.obs.pdaf_zones {
            if !z.in_pdaf_region {
                continue;
            }
            n_in = n_in.saturating_add(1);
            if z.hv_ratio < 0.19 {
                n_lo_hv = n_lo_hv.saturating_add(1);
            }
            if z.confidence >= 0.24
                && z.pkr >= 0.20
                && z.contrast_l.min(z.contrast_r) >= 1.3
                && z.sigma_um > 0.0
                && z.sigma_um <= sig_max
                && z.phase_defocus_um.is_finite()
            {
                let d = z.phase_defocus_um;
                z_lo = z_lo.min(d);
                z_hi = z_hi.max(d);
                if d > target_dz_um + 1.8 * rc && best_near.is_none_or(|b| d > b) {
                    best_near = Some(d);
                }
            }
        }
        let spread_dof = if z_hi > z_lo {
            ((z_hi - z_lo) / rc).clamp(0.0, 40.0)
        } else {
            0.0
        };
        let nf = fobs.obs.cdaf.noise_floor_est;
        let mut center_edge_ratio = 1.0_f64;
        let mut pure_horiz_1d = false;
        if let Some(ref d) = fobs.obs.cdaf.detail {
            let c4 = (d.tile_fv_hi[4] - nf).max(0.0);
            let mut edge_max = 0.0_f64;
            for (ti, &tv) in d.tile_fv_hi.iter().enumerate() {
                if ti != 4 && d.tile_clipped_frac[ti] < 0.08 {
                    edge_max = edge_max.max((tv - nf).max(0.0));
                }
            }
            if edge_max > 6.5 * d.noise_sd_hi_est.max(1e-12) {
                center_edge_ratio = (c4 / edge_max).clamp(0.0, 1.0);
            }
            if !has_vertical_pd && n_in > 0 && n_lo_hv == n_in {
                let eh = (d.fv_hi_h - nf).max(0.0);
                let ev_v = (d.fv_hi_v - nf).max(0.0);
                pure_horiz_1d = ev_v > 5.0 * eh.max(1e-9) && ev_v > 3.5 * d.noise_sd_hi_est;
            }
        }
        let (lr_asym, sec_peak) = fobs.zaf_profile.as_ref().map_or((0.0, 0.0), |p| {
            (
                f64::from(p.lr_asymmetry).clamp(0.0, 1.0),
                f64::from(p.secondary_peak_ratio).clamp(0.0, 1.0),
            )
        });
        Self {
            near_fg_dz_um: best_near,
            spread_dof,
            center_edge_ratio,
            lr_asym,
            sec_peak,
            pure_horiz_1d,
        }
    }

    /// Monotone `alpha`-scheduled split-aperture occlusion & hollow-center gate:
    /// permissive on the fast wing (`alpha < 0.50`), rejects gross split-aperture
    /// background traps at mid `alpha` (`FL <= 5%`), and enforces strict single-plane
    /// coherence on the certified green-box wing (`alpha >= 0.85`, `FL <= 2%`).
    #[must_use]
    pub fn allows_phase_lock(&self, alpha: f64, target_dz_um: f64, r_crit_um: f64) -> bool {
        let a = alpha.clamp(0.0, 1.0);
        if a < 0.50 {
            return true;
        }
        let rc = r_crit_um.max(1.0);
        if a < 0.85 {
            let t = ((a - 0.50) / 0.35).clamp(0.0, 1.0);
            let near_bad = self
                .near_fg_dz_um
                .is_some_and(|d| d > target_dz_um + (3.6 - 1.2 * t) * rc);
            let spread_bad = self.spread_dof > (5.2 - 2.0 * t);
            let hollow_bad = self.center_edge_ratio < (0.11 + 0.11 * t);
            let lr_bad = self.lr_asym >= (0.34 - 0.08 * t);
            return !near_bad && !spread_bad && !hollow_bad && !lr_bad;
        }
        let s = ((a - 0.85) / 0.15).clamp(0.0, 1.0);
        let near_bad = self
            .near_fg_dz_um
            .is_some_and(|d| d > target_dz_um + (2.2 - 0.6 * s) * rc);
        let spread_bad = self.spread_dof > (2.5 - 1.15 * s);
        let hollow_bad = self.center_edge_ratio < (0.25 + 0.22 * s);
        let lr_bad = s >= 0.25 && self.lr_asym >= (0.27 - 0.07 * s);
        let sec_bad = s >= 0.35 && self.sec_peak >= (0.88 - 0.05 * s);
        !near_bad && !spread_bad && !hollow_bad && !lr_bad && !sec_bad
    }
}

/// Strictly observable split-pupil (`SP`) observation for [`SeparateBeliefChannels`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConjSpObs {
    /// Relative defocus `z* - z_lens` (`µm`, after any OOF [`super::cal::ObsCalibrator`]).
    pub defocus_um: f64,
    /// Calibrated 1-sigma measurement noise (`µm`, before backlash/slope/unit-ZP).
    pub sigma_um: f64,
    /// Optional per-frame learned phase-gain cue `(g_hat, info)` (observable only).
    pub gain_cue: Option<(f64, f64)>,
    /// Head validity probability in `[0, 1]`.
    pub p_valid: f64,
    /// Periodic-alias probability in `[0, 1]`.
    pub p_alias: f64,
    /// Bimodal foreground/background probability in `[0, 1]`.
    pub p_bimodal: f64,
    /// Stationary cumulative stack count `K in 1..=8` of the consumed raw strips.
    pub stack_k: u8,
    /// Optional same-frame classical `F7` pyramid cue `(defocus_um, sigma_um, conf, is_fg_pin)`.
    /// Combined strictly via Julier-Uhlmann Covariance Intersection (`prec_ci <= max(prec_sp, prec_f7)`)
    /// so sharing the same raw strip never inflates precision.
    pub f7_cue: Option<(f64, f64, f64, bool)>,
    /// Whether the active ROI overlaps on-sensor PDAF coverage.
    pub in_pdaf_region: bool,
}

impl ConjSpObs {
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.defocus_um.is_finite()
            && self.sigma_um.is_finite()
            && self.sigma_um > 0.0
            && self.p_valid.is_finite()
            && (0.0..=1.0).contains(&self.p_valid)
            && self.p_alias.is_finite()
            && (0.0..=1.0).contains(&self.p_alias)
            && self.p_bimodal.is_finite()
            && (0.0..=1.0).contains(&self.p_bimodal)
            && (1..=MAX_DARK_STACK_K).contains(&self.stack_k)
            && self.gain_cue.is_none_or(|(g, inf)| {
                g.is_finite() && (0.5..=1.6).contains(&g) && inf.is_finite() && inf >= 0.0
            })
            && self.f7_cue.is_none_or(|(d, s, c, _)| {
                d.is_finite()
                    && s.is_finite()
                    && s > 0.0
                    && c.is_finite()
                    && (0.0..=1.0).contains(&c)
            })
    }
}

/// Strictly phase-free 2-frame or 3-frame defocus (`DfD`) observation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConjDfdObs {
    /// True for 3-frame `D3-U`, false for 2-frame `D2-U`.
    pub is_3frame: bool,
    /// True when this 3-frame `D3(s_{k-2}, s_{k-1}, s_k)` shares `(s_{k-2}, s_{k-1})`
    /// with the immediately preceding 2-frame `D2(s_{k-2}, s_{k-1})` update —
    /// replaces the prior `D2` contribution instead of summing (zero double-counting).
    pub supersedes_prev_d2: bool,
    /// True if the consumed frames spanned a direction reversal.
    pub mixed_flank: bool,
    /// Relative defocus `z* - z_lens` (`µm`).
    pub defocus_um: f64,
    /// Calibrated 1-sigma measurement noise (`µm`, before unseated pose backlash).
    pub sigma_um: f64,
    /// Optional observable mixed-flank backlash-delta estimate `(steps, info)`.
    pub lash_cue: Option<(f64, f64)>,
    /// Head validity probability in `[0, 1]`.
    pub p_valid: f64,
    /// Provenance flag: MUST be `false` (any `true` is rejected as `PhaseLeakage`).
    pub uses_phase: bool,
}

impl ConjDfdObs {
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.defocus_um.is_finite()
            && self.sigma_um.is_finite()
            && self.sigma_um > 0.0
            && self.p_valid.is_finite()
            && (0.0..=1.0).contains(&self.p_valid)
            && self.lash_cue.is_none_or(|(l, inf)| {
                l.is_finite() && (-12.0..=12.0).contains(&l) && inf.is_finite() && inf >= 0.0
            })
    }
}

/// Strictly phase-free monocular `SceneNet-U` prior observation (zero lock authority).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConjSceneObs {
    /// Predicted absolute foreground extension from infinity (`µm`, `>= 0`).
    pub z_fg_um: f64,
    /// Calibrated 1-sigma foreground uncertainty (`µm`, `> 0`).
    pub sigma_fg_um: f64,
    /// Predicted absolute background extension (`µm`, `>= 0`).
    pub z_bg_um: f64,
    /// Multi-plane occlusion probability in `[0, 1]`.
    pub p_bimodal: f64,
    /// Max of specular-glint and low-texture probabilities in `[0, 1]`.
    pub p_spec_lowt: f64,
    /// Calibrated in-range confidence in `[0, 1]`.
    pub conf: f64,
    /// `3x3` sub-tile foreground salience weights in `[0, 1]`.
    pub fg9: [f32; CONJ_FG_TILES],
    /// Optional `4x4` causal scene signature for silent-jump detection.
    pub scene_sig: Option<AfqwSceneSignature>,
    /// Provenance flag: MUST be `false` (any `true` is rejected as `PhaseLeakage`).
    pub uses_phase: bool,
}

impl ConjSceneObs {
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.z_fg_um.is_finite()
            && self.z_fg_um >= 0.0
            && self.sigma_fg_um.is_finite()
            && self.sigma_fg_um > 0.0
            && self.z_bg_um.is_finite()
            && self.z_bg_um >= 0.0
            && self.p_bimodal.is_finite()
            && (0.0..=1.0).contains(&self.p_bimodal)
            && self.p_spec_lowt.is_finite()
            && (0.0..=1.0).contains(&self.p_spec_lowt)
            && self.conf.is_finite()
            && (0.0..=1.0).contains(&self.conf)
            && self.fg9.iter().all(|v| v.is_finite() && *v >= 0.0)
            && self.scene_sig.is_none_or(|s| s.is_finite())
    }
}

/// Pooled query result from [`SeparateBeliefChannels::posterior`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConjugatePosterior {
    /// Pooled MAP optical extension from infinity (`µm`).
    pub map_z_um: f64,
    /// Total 1-sigma uncertainty (`µm`, including Cauchy-gated `Scene` prior).
    pub total_sigma_um: f64,
    /// Direct-sensor-only 1-sigma uncertainty (`µm`; `+inf` when `n_sensor_obs == 0`!).
    pub sensor_sigma_um: f64,
    /// Heavy-tailed (`t_4`) posterior probability inside `[-r_crit_um, +r_crit_um]`.
    pub p_in_crit: f64,
    /// Heavy-tailed (`t_4`) posterior false-lock probability outside `[-r_fl_um, +r_fl_um]`.
    pub p_false_lock: f64,
    /// Number of independent post-S1 direct sensor observations (`SP`, `DfD`, `CDAF`).
    /// `Scene` NEVER increments this counter, so `n_sensor_obs == 0` never locks.
    pub n_sensor_obs: u16,
    pub has_sp: bool,
    pub has_dfd: bool,
    pub has_cdaf_peak: bool,
    pub has_scene: bool,
}

/// Pose context for [`SeparateBeliefChannels::update_sp`] (strictly observable).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpPoseCtx {
    pub frame_seq: u32,
    pub cur_z_um: f64,
    pub cmd_pulse: i32,
    pub seated_flank: i8,
    pub lash_sigma_um: f64,
    pub um_per_step: f64,
    pub r_crit_um: f64,
    /// Minimum threshold (`>= 0`) for valid observation acceptance.
    pub min_valid: f64,
    /// Maximum alias threshold (`<= 1`) for valid observation acceptance.
    pub max_alias: f64,
    /// True if observed after S1 (increments `n_sensor_obs`; pre-S1 reads do not).
    pub is_post_s1: bool,
}

/// Pose context for [`SeparateBeliefChannels::update_dfd`] (strictly observable).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DfdPoseCtx {
    pub frame_seq: u32,
    pub cur_z_um: f64,
    pub seated_flank: i8,
    pub lash_sigma_um: f64,
    pub min_valid: f64,
    pub max_sigma_um: f64,
    pub is_post_s1: bool,
}

#[derive(Debug, Clone, Copy)]
struct SpChannel {
    wmu: f64,
    prec: f64,
    /// Contribution of the current stationary `(cmd_pulse, flank)` pose; replaced
    /// when a newer cumulative `K`-frame stack arrives at the same pose.
    pose_wmu: f64,
    pose_prec: f64,
    pose_cmd: i32,
    pose_flank: i8,
    pose_z_um: f64,
    has_pose: bool,
    /// Flank-specific optical extension accumulator (`0.0` unit-backlash error on same flank).
    near_wmu: f64,
    near_prec: f64,
    near_pose_wmu: f64,
    near_pose_prec: f64,
    far_wmu: f64,
    far_prec: f64,
    far_pose_wmu: f64,
    far_pose_prec: f64,
    /// Previous distinct pose `(z_nom_um, flank, raw_dz_um, sigma_um)` for 2-step `g_hat`.
    prev_distinct: Option<(f64, i8, f64, f64)>,
    pub last_dz_um: f64,
    pub last_sig_um: f64,
    pub last_valid: f64,
    pub last_alias: f64,
    pub last_bimodal: f64,
    pub last_stack_k: u8,
    pub f7_disagree: bool,
    pub min_sig_um: f64,
    pub obs_count: u16,
    /// Count of distinct post-S1 lens poses with accepted `SP` measurements.
    pub post_s1_poses: u16,
    pub stack_replacements: u16,
    last_frame_seq: Option<u32>,
}

impl SpChannel {
    const EMPTY: Self = Self {
        wmu: 0.0,
        prec: 0.0,
        pose_wmu: 0.0,
        pose_prec: 0.0,
        pose_cmd: 0,
        pose_flank: 0,
        pose_z_um: 0.0,
        has_pose: false,
        near_wmu: 0.0,
        near_prec: 0.0,
        near_pose_wmu: 0.0,
        near_pose_prec: 0.0,
        far_wmu: 0.0,
        far_prec: 0.0,
        far_pose_wmu: 0.0,
        far_pose_prec: 0.0,
        prev_distinct: None,
        last_dz_um: 0.0,
        last_sig_um: f64::INFINITY,
        last_valid: 0.0,
        last_alias: 0.0,
        last_bimodal: 0.0,
        last_stack_k: 0,
        f7_disagree: false,
        min_sig_um: f64::INFINITY,
        obs_count: 0,
        post_s1_poses: 0,
        stack_replacements: 0,
        last_frame_seq: None,
    };
}

#[derive(Debug, Clone, Copy)]
struct DfdChannel {
    wmu: f64,
    prec: f64,
    /// Stored `(wmu, prec)` of the most recent `D2(s_{k-2}, s_{k-1})` pair so a
    /// subsequent `D3(s_{k-2}, s_{k-1}, s_k)` replaces it with zero overlap double-counting.
    pending_d2_wmu: f64,
    pending_d2_prec: f64,
    pub last_dz_um: f64,
    pub last_sig_um: f64,
    pub last_valid: f64,
    pub min_sig_um: f64,
    pub n_d2: u16,
    pub n_d3: u16,
    pub post_s1_obs: u16,
    pub d3_replacements: u16,
    last_frame_seq: Option<u32>,
}

impl DfdChannel {
    const EMPTY: Self = Self {
        wmu: 0.0,
        prec: 0.0,
        pending_d2_wmu: 0.0,
        pending_d2_prec: 0.0,
        last_dz_um: 0.0,
        last_sig_um: f64::INFINITY,
        last_valid: 0.0,
        min_sig_um: f64::INFINITY,
        n_d2: 0,
        n_d3: 0,
        post_s1_obs: 0,
        d3_replacements: 0,
        last_frame_seq: None,
    };
}

#[derive(Debug, Clone, Copy)]
struct CdafPeakChannel {
    has_peak: bool,
    z_pk_um: f64,
    sig_pk_um: f64,
    prom_snr: f64,
}

impl CdafPeakChannel {
    const EMPTY: Self = Self {
        has_peak: false,
        z_pk_um: 0.0,
        sig_pk_um: f64::INFINITY,
        prom_snr: 0.0,
    };
}

#[derive(Debug, Clone, Copy)]
pub(super) struct SceneChannel {
    pub has_scene: bool,
    pub z_fg_um: f64,
    pub sig_fg_um: f64,
    pub z_bg_um: f64,
    pub p_bimodal: f64,
    pub p_spec_lowt: f64,
    pub conf: f64,
    pub fg9: [f32; CONJ_FG_TILES],
    pub scene_sig: Option<AfqwSceneSignature>,
    pub updates: u16,
}

impl SceneChannel {
    const EMPTY: Self = Self {
        has_scene: false,
        z_fg_um: 0.0,
        sig_fg_um: f64::INFINITY,
        z_bg_um: 0.0,
        p_bimodal: 0.0,
        p_spec_lowt: 0.0,
        conf: 0.0,
        fg9: [1.0; CONJ_FG_TILES],
        scene_sig: None,
        updates: 0,
    };
}

/// Strictly non-double-counted 4-channel (`SP`, `DfD`, `CDAF`, `Scene`) conjugate
/// belief state in camera-agnostic image-plane `µm`, with online 2-step observable
/// phase-gain `g_hat` and backlash-delta `lash_delta_steps` estimation.
#[derive(Debug, Clone, Copy)]
pub struct SeparateBeliefChannels {
    sp: SpChannel,
    dfd: DfdChannel,
    cdaf: CdafPeakChannel,
    pub(super) scene: SceneChannel,
    /// Online observable phase-gain estimate (`1.0` prior; prior `sd = 0.072`).
    g_hat: f64,
    g_info: f64,
    /// Online observable unit backlash delta in steps (`0.0` prior; `L_hat = L_nom + delta`).
    lash_delta_steps: f64,
    lash_info: f64,
    /// Valid range `[z_min_um, z_max_um]` of subject optical extension.
    z_min_um: f64,
    z_max_um: f64,
    /// Irreducible unit PDAF zero-point calibration 1-sigma (`µm`), pooled once on `SP`.
    sp_zp_sigma_um: f64,
    /// True if actuator has non-zero nominal backlash (allows `lash_delta` update).
    has_backlash: bool,
}

impl SeparateBeliefChannels {
    /// Creates an empty 4-channel belief on `[z_min_um, z_max_um]`.
    pub fn new(z_min_um: f64, z_max_um: f64, sp_zp_sigma_um: f64, has_backlash: bool) -> Self {
        let lo = if z_min_um.is_finite() { z_min_um } else { 0.0 };
        let hi = if z_max_um.is_finite() && z_max_um > lo {
            z_max_um
        } else {
            lo + 100.0
        };
        let zp = if sp_zp_sigma_um.is_finite() && sp_zp_sigma_um >= 0.0 {
            sp_zp_sigma_um
        } else {
            0.0
        };
        Self {
            sp: SpChannel::EMPTY,
            dfd: DfdChannel::EMPTY,
            cdaf: CdafPeakChannel::EMPTY,
            scene: SceneChannel::EMPTY,
            // Prior g ~ N(1.0, 0.072^2) => info = 192.9 (matches ±12% uniform DR).
            g_hat: 1.0,
            g_info: 192.9,
            lash_delta_steps: 0.0,
            lash_info: 0.25,
            z_min_um: lo,
            z_max_um: hi,
            sp_zp_sigma_um: zp,
            has_backlash,
        }
    }

    /// Resets all four channels and online calibration for a new episode.
    pub fn reset(&mut self, z_min_um: f64, z_max_um: f64, sp_zp_sigma_um: f64, has_backlash: bool) {
        *self = Self::new(z_min_um, z_max_um, sp_zp_sigma_um, has_backlash);
    }

    /// Flushes stale pre-S1 scene, SP, and DfD state on whip-pan or silent scene jump.
    pub fn flush_on_discontinuity(&mut self) {
        self.sp = SpChannel::EMPTY;
        self.dfd = DfdChannel::EMPTY;
        self.cdaf = CdafPeakChannel::EMPTY;
        self.scene = SceneChannel::EMPTY;
    }

    /// Clears only the monocular `Scene` prior (retaining verified post-S1 sensor channels).
    pub fn clear_scene(&mut self) {
        self.scene = SceneChannel::EMPTY;
    }

    #[inline]
    pub const fn gain_est(&self) -> f64 {
        self.g_hat
    }

    #[inline]
    pub const fn gain_info(&self) -> f64 {
        self.g_info
    }

    #[inline]
    pub fn lash_delta_steps(&self) -> f64 {
        if self.has_backlash {
            self.lash_delta_steps
        } else {
            0.0
        }
    }

    #[inline]
    pub fn sp_obs_count(&self) -> u16 {
        self.sp.obs_count
    }

    #[inline]
    pub fn sp_post_s1_poses(&self) -> u16 {
        self.sp.post_s1_poses
    }

    #[inline]
    pub fn sp_stack_replacements(&self) -> u16 {
        self.sp.stack_replacements
    }

    #[inline]
    pub fn dfd_counts(&self) -> (u16, u16, u16) {
        (self.dfd.n_d2, self.dfd.n_d3, self.dfd.d3_replacements)
    }

    #[inline]
    pub fn sp_precision(&self) -> f64 {
        self.sp.prec
    }

    #[inline]
    pub fn dfd_precision(&self) -> f64 {
        self.dfd.prec
    }

    #[inline]
    pub fn has_scene(&self) -> bool {
        self.scene.has_scene
    }

    #[inline]
    pub fn fg9(&self) -> [f32; CONJ_FG_TILES] {
        self.scene.fg9
    }

    /// Returns true if a split-pupil observation has already been ingested on `frame_seq`.
    #[inline]
    pub fn sp_updated_on_frame(&self, frame_seq: u32) -> bool {
        self.sp.last_frame_seq == Some(frame_seq)
    }

    /// Ingests one `SP` observation with guaranteed non-double-counting:
    /// - Rejects duplicate updates on the same `frame_seq`;
    /// - Replaces (rather than adds) when the lens is stationary at the same
    ///   `(cmd_pulse, seated_flank)` (e.g. cumulative `K = 1..8` raw-strip stack);
    /// - Fuses any same-frame `F7` pyramid cue via exact Julier-Uhlmann Covariance
    ///   Intersection (`prec_ci = w * prec_sp + (1 - w) * prec_f7 <= max(prec_sp, prec_f7)`);
    /// - Propagates residual phase-slope and flank-change backlash variance across slews.
    pub fn update_sp(&mut self, obs: &ConjSpObs, ctx: &SpPoseCtx) -> AfqwFusionDecision {
        if !obs.in_pdaf_region {
            return AfqwFusionDecision::NoPdafCoverage;
        }
        if !obs.is_valid()
            || !ctx.cur_z_um.is_finite()
            || !ctx.lash_sigma_um.is_finite()
            || ctx.lash_sigma_um < 0.0
            || !ctx.um_per_step.is_finite()
            || ctx.um_per_step <= 0.0
            || !ctx.r_crit_um.is_finite()
            || ctx.r_crit_um <= 0.0
        {
            return AfqwFusionDecision::InvalidValue;
        }
        if self.sp.last_frame_seq == Some(ctx.frame_seq) {
            return AfqwFusionDecision::UninformativeVsPosterior;
        }
        self.sp.last_valid = obs.p_valid;
        self.sp.last_alias = obs.p_alias;
        self.sp.last_bimodal = obs.p_bimodal;
        self.sp.last_stack_k = obs.stack_k;
        if obs.p_valid < ctx.min_valid || obs.p_alias > ctx.max_alias {
            return AfqwFusionDecision::SigmaTooWide;
        }

        let same_pose = self.sp.has_pose
            && self.sp.pose_cmd == ctx.cmd_pulse
            && self.sp.pose_flank == ctx.seated_flank;

        // Online observable 2-step phase-gain `g_hat` & Far->Near backlash-delta calibration.
        if !same_pose && obs.p_valid >= 0.50 && obs.p_alias <= 0.45 {
            if let Some((g_nn, info_nn)) = obs.gain_cue {
                if info_nn > 0.0 && obs.sigma_um <= 4.0 * ctx.r_crit_um {
                    let eff_i = info_nn * obs.p_valid;
                    self.g_hat = ((self.g_info * self.g_hat + eff_i * g_nn)
                        / (self.g_info + eff_i))
                        .clamp(0.84, 1.18);
                    self.g_info = (self.g_info + eff_i).min(900.0);
                }
            }
            if let Some((pz, pfl, pdz, psig)) = self.sp.prev_distinct {
                let dm = ctx.cur_z_um - pz;
                let comb_var = psig * psig
                    + obs.sigma_um * obs.sigma_um
                    + 0.10 * ctx.r_crit_um * ctx.r_crit_um;
                let same_fl = (pfl != 0 && pfl == ctx.seated_flank) || !self.has_backlash;
                if same_fl
                    && dm.abs() >= 3.0 * ctx.r_crit_um
                    && comb_var <= (2.8 * ctx.r_crit_um).powi(2)
                {
                    let g_obs = (pdz - obs.defocus_um) / dm;
                    if (0.76..=1.26).contains(&g_obs) {
                        let obs_var = (comb_var / (dm * dm)).max(1.0e-3);
                        let oi = (1.0 / obs_var).min(600.0);
                        self.g_hat = ((self.g_info * self.g_hat + oi * g_obs) / (self.g_info + oi))
                            .clamp(0.84, 1.18);
                        self.g_info = (self.g_info + oi).min(1_200.0);
                    }
                } else if self.has_backlash
                    && pfl < 0
                    && ctx.seated_flank > 0
                    && comb_var <= (1.5 * ctx.r_crit_um).powi(2)
                {
                    let l_um =
                        (ctx.cur_z_um + obs.defocus_um / self.g_hat) - (pz + pdz / self.g_hat);
                    let l_steps = l_um / ctx.um_per_step;
                    if (-5.5..=5.5).contains(&l_steps) {
                        let var_st = (comb_var / (ctx.um_per_step * ctx.um_per_step)).max(2.0);
                        let oi = (1.0 / var_st).min(1.5);
                        self.lash_delta_steps = ((self.lash_info * self.lash_delta_steps
                            + oi * l_steps)
                            / (self.lash_info + oi))
                            .clamp(-4.0, 4.0);
                        self.lash_info = (self.lash_info + oi).min(4.0);
                    }
                }
            }
        }

        // Exact Julier-Uhlmann Covariance Intersection with same-frame F7 cue (never inflates prec!).
        let mut dz_corr = obs.defocus_um / self.g_hat;
        let mut sig_meas = obs.sigma_um;
        let mut f7_disagree = false;
        if let Some((f7_dz_raw, f7_sig, f7_conf, is_fg_pin)) = obs.f7_cue {
            let f7_dz = f7_dz_raw / self.g_hat;
            let gap = (f7_dz - dz_corr).abs();
            if gap >= 3.2 * ctx.r_crit_um && f7_conf >= 0.40 && f7_sig <= 2.8 * ctx.r_crit_um {
                f7_disagree = true;
            }
            if is_fg_pin
                && f7_conf >= 0.50
                && f7_sig <= 2.2 * ctx.r_crit_um
                && f7_dz - dz_corr >= 3.2 * ctx.r_crit_um
            {
                // Foreground pinpoint override: replace with foreground F7 estimate (1 source only).
                dz_corr = f7_dz;
                sig_meas = f7_sig.max(0.25 * ctx.r_crit_um);
                f7_disagree = false;
            } else if f7_conf >= 0.32
                && f7_sig <= 4.0 * ctx.r_crit_um
                && gap <= (2.6 * ctx.r_crit_um).max(1.8 * sig_meas.hypot(f7_sig))
            {
                let p_sp = 1.0 / (sig_meas * sig_meas).max(1e-6);
                let f7_eff = f7_sig / f7_conf.clamp(0.35, 1.0);
                let p_f7 = 1.0 / (f7_eff * f7_eff).max(1e-6);
                // Convex combination `omega in [0, 1]` => `p_ci <= max(p_sp, p_f7)` identically!
                let omega = (p_sp / (p_sp + p_f7)).clamp(0.25, 0.90);
                let p_ci = omega * p_sp + (1.0 - omega) * p_f7;
                dz_corr = (omega * p_sp * dz_corr + (1.0 - omega) * p_f7 * f7_dz) / p_ci;
                sig_meas = (1.0 / p_ci).sqrt();
            }
        }
        self.sp.f7_disagree = f7_disagree;

        let g_sig = (1.0 / self.g_info.max(64.0)).sqrt();
        let lash_corr_um = if self.has_backlash && ctx.seated_flank < 0 && self.lash_info > 0.45 {
            self.lash_delta_steps * ctx.um_per_step
        } else {
            0.0
        };
        let eff_lash_sig = if ctx.seated_flank > 0 || !self.has_backlash {
            0.0
        } else if self.lash_info > 0.45 {
            ctx.lash_sigma_um
                .min((1.0 / self.lash_info).sqrt() * ctx.um_per_step)
        } else {
            ctx.lash_sigma_um
        };
        let base_z = ctx.cur_z_um + lash_corr_um;
        let z_obs = base_z + dz_corr;

        // Bimodal systematic floor prevents overconfident collapse on split FG/BG apertures.
        let bim_infl = if self.scene.has_scene && self.scene.p_bimodal >= 0.50 {
            1.0 + 0.45 * (self.scene.p_bimodal - 0.40)
        } else {
            1.0
        };
        let tot_sig = ((sig_meas * bim_infl).powi(2)
            + (g_sig * dz_corr.abs()).powi(2)
            + eff_lash_sig * eff_lash_sig)
            .sqrt()
            .max(0.12 * ctx.r_crit_um);
        let p_new = 1.0 / (tot_sig * tot_sig);
        let w_new = p_new * z_obs;

        if same_pose {
            // Stationary cumulative stack replacement: remove previous read at this exact pose!
            let base_p = (self.sp.prec - self.sp.pose_prec).max(0.0);
            let base_w = if base_p > 0.0 {
                self.sp.wmu - self.sp.pose_wmu
            } else {
                0.0
            };
            self.sp.prec = base_p + p_new;
            self.sp.wmu = base_w + w_new;
            self.sp.pose_prec = p_new;
            self.sp.pose_wmu = w_new;
            self.sp.stack_replacements = self.sp.stack_replacements.saturating_add(1);
        } else {
            // Distinct lens pose: propagate prior uncertainty through residual slope + flank drift,
            // and apply consistency discounting on depth-layer jumps before adding `p_new`.
            if self.sp.prec > 0.0 {
                let step_z = (ctx.cur_z_um - self.sp.pose_z_um).abs();
                let flank_var = if self.sp.pose_flank == ctx.seated_flank || !self.has_backlash {
                    0.0
                } else {
                    eff_lash_sig * eff_lash_sig
                };
                let drift_var = (g_sig * step_z).powi(2) + flank_var;
                let cur_mu = self.sp.wmu / self.sp.prec;
                let new_var = 1.0 / self.sp.prec + drift_var;
                let mut p_prior = 1.0 / new_var;
                let gap2 = (z_obs - cur_mu).powi(2) / (tot_sig * tot_sig + new_var);
                if gap2 > 5.5 {
                    p_prior *= 0.18;
                } else if gap2 > 2.4 {
                    p_prior *= 0.55;
                }
                self.sp.prec = p_prior;
                self.sp.wmu = p_prior * cur_mu;
            }
            self.sp.prec += p_new;
            self.sp.wmu += w_new;
            self.sp.pose_prec = p_new;
            self.sp.pose_wmu = w_new;
            self.sp.pose_cmd = ctx.cmd_pulse;
            self.sp.pose_flank = ctx.seated_flank;
            self.sp.pose_z_um = ctx.cur_z_um;
            self.sp.has_pose = true;
            if ctx.is_post_s1 {
                self.sp.post_s1_poses = self.sp.post_s1_poses.saturating_add(1);
            }
        }

        // Flank-specific estimator (zero unit-backlash variance on same seated flank).
        let fl_sig = (sig_meas * sig_meas + (g_sig.max(0.065) * dz_corr.abs()).powi(2))
            .sqrt()
            .max(0.15 * ctx.r_crit_um);
        let p_fl = 1.0 / (fl_sig * fl_sig);
        let z_fl = ctx.cur_z_um + dz_corr;
        let w_fl = p_fl * z_fl;
        if ctx.seated_flank < 0 {
            let (bp, bw) = if same_pose {
                let p = (self.sp.far_prec - self.sp.far_pose_prec).max(0.0);
                (
                    p,
                    if p > 0.0 {
                        self.sp.far_wmu - self.sp.far_pose_wmu
                    } else {
                        0.0
                    },
                )
            } else if self.sp.far_prec > 0.0 {
                let mu = self.sp.far_wmu / self.sp.far_prec;
                let disc = if (z_fl - mu).powi(2) > 9.0 * (fl_sig * fl_sig + 1.0 / self.sp.far_prec)
                {
                    0.25
                } else {
                    1.0
                };
                (self.sp.far_prec * disc, self.sp.far_wmu * disc)
            } else {
                (0.0, 0.0)
            };
            self.sp.far_prec = bp + p_fl;
            self.sp.far_wmu = bw + w_fl;
            self.sp.far_pose_prec = p_fl;
            self.sp.far_pose_wmu = w_fl;
        } else if ctx.seated_flank > 0 {
            let (bp, bw) = if same_pose {
                let p = (self.sp.near_prec - self.sp.near_pose_prec).max(0.0);
                (
                    p,
                    if p > 0.0 {
                        self.sp.near_wmu - self.sp.near_pose_wmu
                    } else {
                        0.0
                    },
                )
            } else if self.sp.near_prec > 0.0 {
                let mu = self.sp.near_wmu / self.sp.near_prec;
                let disc =
                    if (z_fl - mu).powi(2) > 9.0 * (fl_sig * fl_sig + 1.0 / self.sp.near_prec) {
                        0.25
                    } else {
                        1.0
                    };
                (self.sp.near_prec * disc, self.sp.near_wmu * disc)
            } else {
                (0.0, 0.0)
            };
            self.sp.near_prec = bp + p_fl;
            self.sp.near_wmu = bw + w_fl;
            self.sp.near_pose_prec = p_fl;
            self.sp.near_pose_wmu = w_fl;
        }

        if obs.p_valid >= 0.45 && obs.p_alias <= 0.48 {
            self.sp.prev_distinct =
                Some((ctx.cur_z_um, ctx.seated_flank, obs.defocus_um, obs.sigma_um));
        }
        self.sp.last_dz_um = dz_corr;
        self.sp.last_sig_um = tot_sig.hypot(self.sp_zp_sigma_um);
        self.sp.min_sig_um = self.sp.min_sig_um.min(self.sp.last_sig_um);
        self.sp.obs_count = self.sp.obs_count.saturating_add(1);
        if ctx.is_post_s1 && self.sp.post_s1_poses == 0 {
            self.sp.post_s1_poses = 1;
        }
        self.sp.last_frame_seq = Some(ctx.frame_seq);
        AfqwFusionDecision::Accepted
    }

    /// Returns the backlash-free optical target on `seated_flank` when available.
    #[inline]
    pub fn same_flank_sp_target_um(&self, seated_flank: i8) -> Option<f64> {
        if seated_flank > 0 && self.sp.near_prec > 0.0 {
            Some((self.sp.near_wmu / self.sp.near_prec).clamp(self.z_min_um, self.z_max_um))
        } else if seated_flank < 0 && self.sp.far_prec > 0.0 {
            Some((self.sp.far_wmu / self.sp.far_prec).clamp(self.z_min_um, self.z_max_um))
        } else {
            None
        }
    }

    /// Ingests one phase-free `DfD` (`D2-U` or `D3-U`) observation with guaranteed
    /// non-double-counting:
    /// - Hard-rejects `uses_phase == true` (`PhaseLeakage`);
    /// - Rejects duplicate updates on the same `frame_seq`;
    /// - When `is_3frame && supersedes_prev_d2`, replaces the stored prior `D2`
    ///   `(wmu, prec)` so the two shared frames are counted once, never twice.
    pub fn update_dfd(&mut self, obs: &ConjDfdObs, ctx: &DfdPoseCtx) -> AfqwFusionDecision {
        if obs.uses_phase {
            return AfqwFusionDecision::PhaseLeakage;
        }
        if !obs.is_valid()
            || !ctx.cur_z_um.is_finite()
            || !ctx.lash_sigma_um.is_finite()
            || ctx.lash_sigma_um < 0.0
        {
            return AfqwFusionDecision::InvalidValue;
        }
        if self.dfd.last_frame_seq == Some(ctx.frame_seq) {
            return AfqwFusionDecision::UninformativeVsPosterior;
        }
        self.dfd.last_valid = obs.p_valid;
        if obs.p_valid < ctx.min_valid || obs.sigma_um > ctx.max_sigma_um {
            return AfqwFusionDecision::SigmaTooWide;
        }

        if self.has_backlash && obs.mixed_flank && obs.p_valid >= 0.55 {
            if let Some((l_st, inf)) = obs.lash_cue {
                if inf > 0.0 {
                    self.lash_delta_steps = ((self.lash_info * self.lash_delta_steps + inf * l_st)
                        / (self.lash_info + inf))
                        .clamp(-4.0, 4.0);
                    self.lash_info = (self.lash_info + inf).min(4.0);
                }
            }
        }

        let lash_s = if ctx.seated_flank > 0 || !self.has_backlash {
            0.0
        } else {
            0.75 * ctx.lash_sigma_um
        };
        let eff_sig = obs.sigma_um.hypot(lash_s).max(1.0);
        let z_obs = ctx.cur_z_um + obs.defocus_um;

        // Remove superseded D2 pair BEFORE adding superseding D3 (exact zero overlap!).
        if obs.is_3frame && obs.supersedes_prev_d2 && self.dfd.pending_d2_prec > 0.0 {
            let rem_p = (self.dfd.prec - self.dfd.pending_d2_prec).max(0.0);
            let rem_w = if rem_p > 1e-12 {
                self.dfd.wmu - self.dfd.pending_d2_wmu
            } else {
                0.0
            };
            self.dfd.prec = rem_p;
            self.dfd.wmu = rem_w;
            self.dfd.pending_d2_prec = 0.0;
            self.dfd.pending_d2_wmu = 0.0;
            self.dfd.d3_replacements = self.dfd.d3_replacements.saturating_add(1);
        }

        // Mild consistency discount on conflicting sequential DfD updates.
        if self.dfd.prec > 0.0 {
            let cur_mu = self.dfd.wmu / self.dfd.prec;
            let gap2 = (z_obs - cur_mu).powi(2) / (eff_sig * eff_sig + 1.0 / self.dfd.prec);
            if gap2 > 3.5 {
                self.dfd.prec *= 0.50;
                self.dfd.wmu = self.dfd.prec * cur_mu;
                self.dfd.pending_d2_prec *= 0.50;
                self.dfd.pending_d2_wmu *= 0.50;
            }
        }

        let mut pe = 1.0 / (eff_sig * eff_sig);
        // Cauchy conflict discount if a high-precision SP posterior disagrees sharply.
        if self.sp.prec > 0.0 {
            let sp_mu = self.sp.wmu / self.sp.prec;
            let sp_var = 1.0 / self.sp.prec + self.sp_zp_sigma_um * self.sp_zp_sigma_um;
            let z2 = (z_obs - sp_mu).powi(2) / (eff_sig * eff_sig + sp_var);
            if z2 > 9.0 {
                pe /= 1.0 + 0.5 * (z2 - 9.0);
            }
        }
        let we = pe * z_obs;
        self.dfd.prec += pe;
        self.dfd.wmu += we;
        if !obs.is_3frame {
            self.dfd.pending_d2_prec = pe;
            self.dfd.pending_d2_wmu = we;
            self.dfd.n_d2 = self.dfd.n_d2.saturating_add(1);
        } else {
            // Sequential D3(k-1,k,k+1) after D3(k-2,k-1,k) shares frames; record no D2 pending
            // and apply sliding-window overlap discount to additional D3 observations.
            self.dfd.pending_d2_prec = 0.0;
            self.dfd.pending_d2_wmu = 0.0;
            if self.dfd.n_d3 >= 1 {
                // Discount the newly added precision by 1/3 (only 1 of 3 frames is newly drawn).
                let keep = pe / 3.0;
                self.dfd.prec -= pe - keep;
                self.dfd.wmu -= (pe - keep) * z_obs;
            }
            self.dfd.n_d3 = self.dfd.n_d3.saturating_add(1);
        }

        self.dfd.last_dz_um = obs.defocus_um;
        self.dfd.last_sig_um = eff_sig;
        self.dfd.min_sig_um = self.dfd.min_sig_um.min(eff_sig);
        if ctx.is_post_s1 {
            self.dfd.post_s1_obs = self.dfd.post_s1_obs.saturating_add(1);
        }
        self.dfd.last_frame_seq = Some(ctx.frame_seq);
        AfqwFusionDecision::Accepted
    }

    /// Sets or replaces the monocular `Scene` prior (strictly phase-free,
    /// replacement-only so repeating never inflates precision, and zero lock authority).
    pub fn set_scene(&mut self, obs: &ConjSceneObs) -> AfqwFusionDecision {
        if obs.uses_phase {
            return AfqwFusionDecision::PhaseLeakage;
        }
        if !obs.is_valid() {
            return AfqwFusionDecision::InvalidValue;
        }
        let mut fg9 = [1.0_f32; CONJ_FG_TILES];
        for (dst, &src) in fg9.iter_mut().zip(obs.fg9.iter()) {
            *dst = src.clamp(0.05, 1.0);
        }
        let clamp_lo = self.z_min_um.max(0.0).min(self.z_max_um);
        self.scene = SceneChannel {
            has_scene: true,
            z_fg_um: obs.z_fg_um.clamp(clamp_lo, self.z_max_um),
            sig_fg_um: obs.sigma_fg_um.max(1.0),
            z_bg_um: obs.z_bg_um.clamp(clamp_lo, self.z_max_um),
            p_bimodal: obs.p_bimodal,
            p_spec_lowt: obs.p_spec_lowt,
            conf: obs.conf,
            fg9,
            scene_sig: obs.scene_sig,
            updates: self.scene.updates.saturating_add(1),
        };
        AfqwFusionDecision::Accepted
    }

    /// Records a verified two-sided optical contrast peak from [`ConjBracketState`]
    /// (replacement semantics, zero PDAF zero-point error).
    pub fn set_cdaf_peak(&mut self, z_pk_um: f64, sig_pk_um: f64, prom_snr: f64) {
        if !z_pk_um.is_finite() || !sig_pk_um.is_finite() || sig_pk_um <= 0.0 {
            return;
        }
        let clamp_lo = self.z_min_um.max(0.0).min(self.z_max_um);
        self.cdaf = CdafPeakChannel {
            has_peak: true,
            z_pk_um: z_pk_um.clamp(clamp_lo, self.z_max_um),
            sig_pk_um: sig_pk_um.max(0.5),
            prom_snr: prom_snr.max(0.0),
        };
    }

    /// Returns `(z_pk_um, sig_pk_um, prom_snr)` if a verified CDAF bracket peak is set.
    #[inline]
    pub const fn cdaf_peak(&self) -> Option<(f64, f64, f64)> {
        if self.cdaf.has_peak {
            Some((self.cdaf.z_pk_um, self.cdaf.sig_pk_um, self.cdaf.prom_snr))
        } else {
            None
        }
    }

    /// Returns the active monocular scene prior (if any).
    #[inline]
    pub const fn scene_prior(&self) -> Option<ConjSceneObs> {
        if self.scene.has_scene {
            Some(ConjSceneObs {
                z_fg_um: self.scene.z_fg_um,
                sigma_fg_um: self.scene.sig_fg_um,
                z_bg_um: self.scene.z_bg_um,
                p_bimodal: self.scene.p_bimodal,
                p_spec_lowt: self.scene.p_spec_lowt,
                conf: self.scene.conf,
                fg9: self.scene.fg9,
                scene_sig: self.scene.scene_sig,
                uses_phase: false,
            })
        } else {
            None
        }
    }

    /// Pools the 4 separate channels into an exact [`ConjugatePosterior`].
    ///
    /// Guarantees:
    /// - `SP` variance adds `sp_zp_sigma_um^2` once (shrunk only by zero-point-free
    ///   `DfD` or verified `CDAF`);
    /// - `Scene` never contributes to `sensor_sigma_um` or `n_sensor_obs`, and is
    ///   Cauchy-gated against any sensor evidence;
    /// - `p_in_crit` and `p_false_lock` are evaluated under the heavy-tailed
    ///   `Student-t(df = 4)` distribution on `sensor_sigma_um` (`p_false_lock = 1.0`
    ///   whenever `n_sensor_obs == 0`).
    pub fn posterior(&self, r_crit_um: f64, r_fl_um: f64) -> Option<ConjugatePosterior> {
        let mut s_prec = 0.0_f64;
        let mut s_wmu = 0.0_f64;
        let has_cdaf = self.cdaf.has_peak;
        if has_cdaf {
            // Verified two-sided optical CDAF bracket peak supersedes unbracketed DfD
            // (zero double-counting of through-focus contrast frames).
            let pc = 1.0 / (self.cdaf.sig_pk_um * self.cdaf.sig_pk_um);
            s_prec += pc;
            s_wmu += pc * self.cdaf.z_pk_um;
        } else {
            if self.sp.prec > 0.0 {
                let var_sp = 1.0 / self.sp.prec + self.sp_zp_sigma_um * self.sp_zp_sigma_um;
                let pe = 1.0 / var_sp;
                let mu = self.sp.wmu / self.sp.prec;
                s_prec += pe;
                s_wmu += pe * mu;
            }
            if self.dfd.prec > 0.0 {
                s_prec += self.dfd.prec;
                s_wmu += self.dfd.wmu;
            }
        }
        let n_sensor = self
            .sp
            .post_s1_poses
            .saturating_add(self.dfd.post_s1_obs)
            .saturating_add(u16::from(has_cdaf));
        let sensor_sigma = if s_prec > 0.0 && n_sensor > 0 {
            (1.0 / s_prec).sqrt()
        } else {
            f64::INFINITY
        };

        let mut tot_prec = s_prec;
        let mut tot_wmu = s_wmu;
        if self.scene.has_scene && !has_cdaf {
            let pmu = self.scene.z_fg_um;
            let psig = self.scene.sig_fg_um;
            let rc = r_crit_um.max(1.0);
            let strong_thresh = 1.0 / (2.5 * rc * 2.5 * rc);
            let eff_psig = if s_prec > strong_thresh {
                psig * 4.0
            } else if s_prec > 0.0 {
                psig * 2.5
            } else {
                psig
            };
            let mut pp = 1.0 / (eff_psig * eff_psig);
            if s_prec > 0.0 {
                let s_mu = s_wmu / s_prec;
                let z2 = (s_mu - pmu).powi(2) / (psig * psig + 1.0 / s_prec);
                if z2 > 1.2 {
                    pp /= 1.0 + 3.0 * (z2 - 1.2);
                }
            }
            tot_prec += pp;
            tot_wmu += pp * pmu;
        }
        if tot_prec <= 1e-15 {
            return None;
        }
        let clamp_lo = self.z_min_um.max(0.0).min(self.z_max_um);
        let map_z = (tot_wmu / tot_prec).clamp(clamp_lo, self.z_max_um);
        let total_sigma = (1.0 / tot_prec).sqrt();
        let (p_in_crit, p_false_lock) = if sensor_sigma.is_finite() && sensor_sigma > 0.0 {
            let rc = r_crit_um.max(1e-3);
            let rf = r_fl_um.max(rc);
            (
                student_t4_central_prob(rc / sensor_sigma),
                student_t4_two_sided_tail(rf / sensor_sigma),
            )
        } else {
            (0.0, 1.0)
        };
        Some(ConjugatePosterior {
            map_z_um: map_z,
            total_sigma_um: total_sigma,
            sensor_sigma_um: sensor_sigma,
            p_in_crit,
            p_false_lock,
            n_sensor_obs: n_sensor,
            has_sp: self.sp.prec > 0.0,
            has_dfd: self.dfd.prec > 0.0,
            has_cdaf_peak: has_cdaf,
            has_scene: self.scene.has_scene,
        })
    }
}

/// Reason a [`DarkStackWindow`] flushed its stationary accumulation state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DarkStackFlushReason {
    LensMoved,
    DirectionReversed,
    ModeChanged,
    GyroPan,
    ExposureJump,
    LumaJump,
    SceneSignatureJump,
}

/// Observable frame continuity descriptor for [`DarkStackWindow::observe`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DarkStackObs {
    pub cmd_pulse: i32,
    pub is_near_dir: bool,
    pub mode_tag: u16,
    pub gyro_omega_rad_s: f64,
    pub pan_gate_rad_s: f64,
    pub ev: f64,
    pub mean_luma: f64,
    pub reported_stack_k: u8,
    pub scene_sig: Option<AfqwSceneSignature>,
}

/// Stationary sliding-window `K <= 8` dark-stack phase-reuse state machine.
///
/// Tracks strictly contiguous, same-pose, same-mode, stationary frames and
/// flushes immediately on ANY lens step `|dp| > 0`, direction reversal, readout
/// mode/SVR change, `gyro > pan_gate_rad_s`, EV shift (`> 1.0 EV`), brightness
/// jump (`> 1.85x`), or 4×4 `AfqwSceneSignature` silent scene jump.
#[derive(Debug, Clone, Copy)]
pub struct DarkStackWindow {
    cap: u8,
    active: bool,
    cmd_pulse: i32,
    is_near_dir: bool,
    mode_tag: u16,
    ev: f64,
    mean_luma: f64,
    scene_sig: Option<AfqwSceneSignature>,
    valid_k: u8,
    waits_at_pose: u8,
    pub flushes: u32,
    pub waits_total: u32,
    pub extra_frames_billed: u32,
    pub last_flush: Option<DarkStackFlushReason>,
}

impl DarkStackWindow {
    pub const fn new(cap: u8) -> Self {
        let c = if cap < 1 {
            1
        } else if cap > MAX_DARK_STACK_K {
            MAX_DARK_STACK_K
        } else {
            cap
        };
        Self {
            cap: c,
            active: false,
            cmd_pulse: 0,
            is_near_dir: true,
            mode_tag: 0,
            ev: 0.0,
            mean_luma: 0.0,
            scene_sig: None,
            valid_k: 0,
            waits_at_pose: 0,
            flushes: 0,
            waits_total: 0,
            extra_frames_billed: 0,
            last_flush: None,
        }
    }

    #[inline]
    pub const fn valid_k(&self) -> u8 {
        self.valid_k
    }

    #[inline]
    pub const fn waits_at_pose(&self) -> u8 {
        self.waits_at_pose
    }

    #[inline]
    pub const fn cap(&self) -> u8 {
        self.cap
    }

    /// Explicitly flushes the window (e.g. when issuing a motor slew command).
    pub fn flush(&mut self, reason: DarkStackFlushReason) {
        if self.active || self.valid_k > 0 {
            self.flushes = self.flushes.saturating_add(1);
            self.last_flush = Some(reason);
        }
        self.active = false;
        self.valid_k = 0;
        self.waits_at_pose = 0;
        self.scene_sig = None;
    }

    /// Validates continuity of `obs`, returning `(usable_stack_k, flush_reason)`.
    /// On a pan flush, `usable_stack_k == 0`; on a pose/mode/jump change to a
    /// stationary new frame, the stale stack is flushed and restarted at `K = 1`.
    pub fn observe(
        &mut self,
        obs: &DarkStackObs,
        sig_cfg: &AfqwFusionConfig,
    ) -> (u8, Option<DarkStackFlushReason>) {
        let pan = !obs.gyro_omega_rad_s.is_finite() || obs.gyro_omega_rad_s > obs.pan_gate_rad_s;
        if pan {
            self.flush(DarkStackFlushReason::GyroPan);
            return (0, Some(DarkStackFlushReason::GyroPan));
        }
        let mut flushed = None;
        if self.active {
            let reason = if obs.cmd_pulse != self.cmd_pulse {
                Some(DarkStackFlushReason::LensMoved)
            } else if obs.is_near_dir != self.is_near_dir {
                Some(DarkStackFlushReason::DirectionReversed)
            } else if obs.mode_tag != self.mode_tag {
                Some(DarkStackFlushReason::ModeChanged)
            } else if obs.ev.is_finite()
                && self.ev.is_finite()
                && (obs.ev - self.ev).abs() > sig_cfg.scene_jump_ev
            {
                Some(DarkStackFlushReason::ExposureJump)
            } else if obs.mean_luma.is_finite()
                && self.mean_luma.is_finite()
                && obs.mean_luma > 1e-4
                && self.mean_luma > 1e-4
                && ((obs.mean_luma - self.mean_luma).abs() > sig_cfg.scene_jump_luma_abs || {
                    let r = obs.mean_luma / self.mean_luma;
                    !(0.50..=2.00).contains(&r)
                })
            {
                Some(DarkStackFlushReason::LumaJump)
            } else if let (Some(prev), Some(cur)) = (self.scene_sig, obs.scene_sig) {
                prev.is_scene_jump(&cur, sig_cfg)
                    .then_some(DarkStackFlushReason::SceneSignatureJump)
            } else {
                None
            };
            if let Some(r) = reason {
                self.flush(r);
                flushed = Some(r);
            }
        }

        let rep = obs.reported_stack_k.clamp(1, self.cap);
        let k_now = if flushed.is_some() {
            // Stale frames before the discontinuity are discarded; only the fresh frame counts.
            1
        } else if !self.active {
            rep
        } else {
            self.valid_k.saturating_add(1).max(rep).min(self.cap)
        };
        self.active = true;
        self.cmd_pulse = obs.cmd_pulse;
        self.is_near_dir = obs.is_near_dir;
        self.mode_tag = obs.mode_tag;
        if obs.ev.is_finite() {
            self.ev = obs.ev;
        }
        if obs.mean_luma.is_finite() && obs.mean_luma > 0.0 {
            self.mean_luma = obs.mean_luma;
        }
        if let Some(s) = obs.scene_sig {
            self.scene_sig = Some(s);
        }
        self.valid_k = k_now;
        (k_now, flushed)
    }

    /// Computes how many additional *unelapsed* stationary frames `k_add` (`0`, `1`, or `2`)
    /// to request (and bill) in dim light (`EV <= -0.8`) to bring `sensor_sigma_um`
    /// toward `sig_cap_um` within the physical `K <= cap <= 8` sliding window.
    pub fn recommend_wait_frames(
        &mut self,
        ev: f64,
        alpha: f64,
        sensor_sigma_um: f64,
        sig_cap_um: f64,
        near_target: bool,
    ) -> u8 {
        let a = alpha.clamp(0.0, 1.0);
        if !self.active || self.cap <= 1 || a < 0.14 || ev > -0.8 || !near_target {
            return 0;
        }
        let max_waits: u8 = if ev <= -3.0 {
            if a >= 0.72 {
                3
            } else if a >= 0.35 {
                2
            } else {
                1
            }
        } else if ev <= -1.5 {
            if a >= 0.50 {
                2
            } else {
                1
            }
        } else {
            u8::from(a >= 0.45)
        };
        let k_goal: u8 = if ev <= -3.0 {
            if a >= 0.45 {
                self.cap
            } else {
                4.min(self.cap)
            }
        } else if ev <= -1.5 {
            if a >= 0.65 {
                6.min(self.cap)
            } else {
                4.min(self.cap)
            }
        } else {
            3.min(self.cap)
        };
        if self.waits_at_pose >= max_waits || self.valid_k >= k_goal {
            return 0;
        }
        if sensor_sigma_um.is_finite()
            && (sensor_sigma_um <= sig_cap_um || sensor_sigma_um > 4.2 * sig_cap_um)
        {
            return 0;
        }
        let rem = k_goal - self.valid_k;
        let k_add = if ev <= -3.0 && a >= 0.55 && rem >= 2 {
            2
        } else {
            1
        };
        self.waits_at_pose = self.waits_at_pose.saturating_add(1);
        self.waits_total = self.waits_total.saturating_add(1);
        self.extra_frames_billed = self.extra_frames_billed.saturating_add(u32::from(k_add));
        k_add
    }
}

#[cfg(feature = "alloc")]
#[inline]
fn direct_no_pdaf_bracket_active(ev: f64, alpha: f64) -> bool {
    (ev >= -0.8 && alpha >= 0.08) || (ev >= -2.2 && alpha >= 0.14)
}

/// Per-episode telemetry for [`ConjBracketMode`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConjStats {
    pub bracket_entries: u16,
    /// Candidate Lorentzian bracket peaks emitted by the bracket fitter (prior to any
    /// optional external post-fit [`BayesAfController::audit_conj_bracket_lock`] veto).
    pub bracket_locks: u16,
    pub bracket_lo_locks: u16,
    pub bracket_fg_locks: u16,
    pub bracket_fallbacks: u16,
    pub sp_updates: u16,
    pub sp_stack_replacements: u16,
    pub dfd_d2_updates: u16,
    pub dfd_d3_updates: u16,
    pub dfd_d3_replacements: u16,
    pub scene_updates: u16,
    pub dark_stack_waits: u16,
    pub dark_stack_extra_frames: u16,
    pub dark_stack_flushes: u16,
    pub zero_move_locks: u16,
    pub fast_1step_locks: u16,
    pub policy_vetoes: u16,
    pub policy_refines: u16,
    pub policy_fast_locks: u16,
    pub policy_aborts: u16,
    /// `D2-U`/`DfD` observations flagged by the observable CDAF-sign / near-bias ambiguity guard.
    #[serde(default)]
    pub dfd_ambiguity_guards: u16,
}

/// Strictly observable summary of a candidate [`ConjBracketMode`] peak commit exposed to
/// unified `has_pdaf` / `!has_pdaf` `PolicyNetS8 v3` stopping and foreground-extension audit.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConjBracketLockInfo {
    /// Fitted Lorentzian peak extension from infinity (`µm`).
    pub z_lock_um: f64,
    /// Estimated peak localization 1-sigma (`µm`).
    pub sig_um: f64,
    /// Peak prominence signal-to-noise ratio (`(pk - min) / sd`).
    pub prom_snr: f64,
    /// Peak-to-floor contrast ratio (`pk / max(min, sd)`).
    pub pk_ratio: f64,
    /// Matched-filter 3-point neighbor smoothness SNR.
    pub nb_snr: f64,
    /// Center-to-max-edge tile contrast ratio at the peak (`1.0` when tiles unavailable).
    pub center_edge_ratio: f64,
    /// Number of sweep samples collected in the bracket.
    pub n_pts: u8,
    /// True when selected by the multi-tile closest-foreground detector.
    pub is_fg_tile: bool,
    /// True when selected from the wide low-band contrast channel without high-band crest.
    pub is_lo_band: bool,
    /// True when this bracket had already extended through foreground (`z_fg_sweep_um`).
    pub fg_swept: bool,
}

/// Fixed-capacity zero-heap state for the camera-agnostic directional Near-flank
/// Lorentzian dual-band + 2-tile-corroborated foreground bracket sweep.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy)]
pub(super) struct ConjBracketState {
    pub active: bool,
    pub trim_only: bool,
    pub fg_checked: bool,
    pub bim_extend: bool,
    pub mode: SensorModeRequest,
    pub end_z_um: f64,
    pub fallback_z_um: Option<f64>,
    pub len: usize,
    pub z_pts: [f64; MAX_CONJ_BRACKET_PTS],
    pub fv_hi: [f64; MAX_CONJ_BRACKET_PTS],
    pub sd_hi: [f64; MAX_CONJ_BRACKET_PTS],
    pub fv_lo: [f64; MAX_CONJ_BRACKET_PTS],
    pub sd_lo: [f64; MAX_CONJ_BRACKET_PTS],
    pub tiles: [[f32; MAX_ZONE_TILES]; MAX_CONJ_BRACKET_PTS],
    pub has_tiles: bool,
    pub tile_sd: f64,
    pub drops: u8,
    pub extensions: u8,
    pub rewound_left: bool,
}

#[cfg(feature = "alloc")]
impl ConjBracketState {
    pub const EMPTY: Self = Self {
        active: false,
        trim_only: false,
        fg_checked: false,
        bim_extend: false,
        mode: SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 0),
        end_z_um: 0.0,
        fallback_z_um: None,
        len: 0,
        z_pts: [0.0; MAX_CONJ_BRACKET_PTS],
        fv_hi: [0.0; MAX_CONJ_BRACKET_PTS],
        sd_hi: [1e-9; MAX_CONJ_BRACKET_PTS],
        fv_lo: [0.0; MAX_CONJ_BRACKET_PTS],
        sd_lo: [1e-9; MAX_CONJ_BRACKET_PTS],
        tiles: [[0.0; MAX_ZONE_TILES]; MAX_CONJ_BRACKET_PTS],
        has_tiles: false,
        tile_sd: 1e-9,
        drops: 0,
        extensions: 0,
        rewound_left: false,
    };

    fn clear_samples(&mut self) {
        self.len = 0;
        self.has_tiles = false;
        self.tile_sd = 1e-9;
        self.drops = 0;
    }
}

/// Outcome of evaluating one step of [`ConjBracketState`].
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy)]
enum BracketOutcome {
    /// Advance monotonically on seated Near flank to `next_z_um` (`in_motion`).
    Advance {
        next_z_um: f64,
        step_um: f64,
        in_motion: bool,
    },
    /// Restart cleanly from legal over-infinity left flank `start_z_um`.
    RestartLeft { start_z_um: f64 },
    /// Verified two-sided sub-pulse peak lock.
    Lock(ConjBracketLockInfo),
    /// Return to verified PDAF fallback `z_fb_um` (foreground check saw no closer peak).
    LockFallback { z_fb_um: f64 },
    /// Exhausted range without a verified peak (caller checks SP fallback or `SnapFallback`).
    Exhausted,
}

/// Attached runtime state for [`ConjBracketMode`] inside [`BayesAfController`].
#[cfg(feature = "alloc")]
#[derive(Debug, Clone)]
pub(super) struct ConjRuntime {
    pub mode: ConjBracketMode,
    pub sched: ConjScheduleConfig,
    pub channels: SeparateBeliefChannels,
    pub dark_stack: DarkStackWindow,
    pub bracket: ConjBracketState,
    pub stats: ConjStats,
    pub frame_seq: u32,
    pub sp_moves: u8,
    pub dfd_probes: u8,
    pub has_pre_s1_dfd: bool,
    pub best_cdaf_snr: f64,
    pub staged_sp: Option<ConjSpObs>,
    pub staged_dfd: Option<ConjDfdObs>,
    pub staged_scene: Option<ConjSceneObs>,
    pub staged_policy: Option<(NeuralPolicyHint, f64)>,
    pub staged_sig: Option<AfqwSceneSignature>,
    /// Whether neural `SP` or `DfD` channels are configured on this episode.
    pub neural_sp_active: bool,
    pub neural_dfd_active: bool,
    /// True after [`BayesAfController::prepare_conj_step`] assimilated the current
    /// frame (so `PolicyNetS8` reads the exact post-update belief and the following
    /// `on_s1`/`step` skips duplicate assimilation).
    pub pre_assimilated: bool,
    pub pre_pan_abort: bool,
    /// Previous pose `(z_um, fv_hi, sd_hi)` for observable CDAF-gradient sign verification of `DfD`.
    pub prev_cdaf_pose: Option<(f64, f64, f64)>,
    /// True when the latest `D2-U`/`DfD` update failed CDAF-sign or near-bias ambiguity checks.
    pub dfd_ambiguous: bool,
    /// True when observable CDAF contrast rose significantly along the approach into the current pose.
    pub cdaf_rise_confirmed: bool,
    /// Most recent `ConjBracket` candidate lock emitted on the current step (cleared on next step).
    pub last_bracket_lock: Option<ConjBracketLockInfo>,
}

#[cfg(feature = "alloc")]
impl ConjRuntime {
    pub fn new(
        mode: ConjBracketMode,
        sched: ConjScheduleConfig,
        z_min_um: f64,
        z_max_um: f64,
        r_crit_um: f64,
        has_backlash: bool,
    ) -> Self {
        let zp = sched.sp_zp_floor_dof * r_crit_um.max(1.0);
        let cap = sched.dark_stack_cap;
        Self {
            mode,
            sched,
            channels: SeparateBeliefChannels::new(z_min_um, z_max_um, zp, has_backlash),
            dark_stack: DarkStackWindow::new(cap),
            bracket: ConjBracketState::EMPTY,
            stats: ConjStats::default(),
            frame_seq: 0,
            sp_moves: 0,
            dfd_probes: 0,
            has_pre_s1_dfd: false,
            best_cdaf_snr: 0.0,
            staged_sp: None,
            staged_dfd: None,
            staged_scene: None,
            staged_policy: None,
            staged_sig: None,
            neural_sp_active: false,
            neural_dfd_active: false,
            pre_assimilated: false,
            pre_pan_abort: false,
            prev_cdaf_pose: None,
            dfd_ambiguous: false,
            cdaf_rise_confirmed: false,
            last_bracket_lock: None,
        }
    }

    pub fn reset_episode(
        &mut self,
        z_min_um: f64,
        z_max_um: f64,
        r_crit_um: f64,
        has_backlash: bool,
    ) {
        let zp = self.sched.sp_zp_floor_dof * r_crit_um.max(1.0);
        self.channels.reset(z_min_um, z_max_um, zp, has_backlash);
        self.dark_stack = DarkStackWindow::new(self.sched.dark_stack_cap);
        self.bracket = ConjBracketState::EMPTY;
        self.stats = ConjStats::default();
        self.frame_seq = 0;
        self.sp_moves = 0;
        self.dfd_probes = 0;
        self.has_pre_s1_dfd = false;
        self.best_cdaf_snr = 0.0;
        self.staged_sp = None;
        self.staged_dfd = None;
        self.staged_scene = None;
        self.staged_policy = None;
        self.staged_sig = None;
        self.pre_assimilated = false;
        self.pre_pan_abort = false;
        self.prev_cdaf_pose = None;
        self.dfd_ambiguous = false;
        self.cdaf_rise_confirmed = false;
        self.last_bracket_lock = None;
    }

    fn sync_channel_stats(&mut self) {
        self.stats.sp_updates = self.channels.sp_obs_count();
        self.stats.sp_stack_replacements = self.channels.sp_stack_replacements();
        let (d2, d3, rep) = self.channels.dfd_counts();
        self.stats.dfd_d2_updates = d2;
        self.stats.dfd_d3_updates = d3;
        self.stats.dfd_d3_replacements = rep;
        self.stats.scene_updates = self.channels.scene.updates;
        self.stats.dark_stack_waits = self.dark_stack.waits_total.min(u32::from(u16::MAX)) as u16;
        self.stats.dark_stack_extra_frames =
            self.dark_stack.extra_frames_billed.min(u32::from(u16::MAX)) as u16;
        self.stats.dark_stack_flushes = self.dark_stack.flushes.min(u32::from(u16::MAX)) as u16;
    }
}

#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy)]
struct ConjFrameCtx {
    cur_z: f64,
    ev: f64,
    elapsed: f64,
    omega: f64,
    in_pdaf: bool,
    rc: f64,
    rf: f64,
}

/// Pure-optics geometry derived from [`crate::profile::LensSpec`] & [`crate::profile::ActuatorSpec`]
/// for camera-agnostic foreground-occlusion and over-infinity bracket bounds.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy)]
struct BracketOptics {
    r_crit_um: f64,
    r_fl_um: f64,
    z_max_um: f64,
    /// Legal seated Near-flank over-infinity start (`<= 0.0 µm`; `0.0` if no over-infinity room).
    z_over_inf_um: f64,
    /// Background-wall lower/upper range (`µm`) for observable defocus-occlusion checks.
    z_bg_min_um: f64,
    z_bg_max_um: f64,
    /// Close-foreground sweep ceiling (`2 * sqrt(z_H * z_mfd)`, clamped to stroke).
    z_fg_sweep_um: f64,
}

/// Foreground-weighted, PTC noise-floor-subtracted `(fv_hi, sd_hi, fv_lo, sd_lo, tiles, has_tiles, tile_sd)`
/// extracted strictly from observable [`CdafSample`] (zero cross-mode noise-floor bias).
#[cfg(feature = "alloc")]
fn extract_observable_cdaf(
    cdaf: &CdafSample,
    fg9: &[f32; CONJ_FG_TILES],
) -> (f64, f64, f64, f64, [f32; MAX_ZONE_TILES], bool, f64) {
    let nf_hi = cdaf.noise_floor_est.max(1e-12);
    let mut tiles = [0.0_f32; MAX_ZONE_TILES];
    if let Some(d) = cdaf.detail.as_ref() {
        let nf_lo = d.noise_floor_lo_est.max(1e-12);
        let sd_hi = d.noise_sd_hi_est.max(1e-12);
        let sd_lo = d.noise_sd_lo_est.max(1e-12);
        let mut w_sum = 0.0_f64;
        let mut w2_sum = 0.0_f64;
        let mut acc_hi = 0.0_f64;
        let mut n_clean = 0usize;
        let mut uniform = true;
        for t in 0..MAX_ZONE_TILES {
            let fw = f64::from(fg9[t]).clamp(0.15, 1.0);
            if (fw - 1.0).abs() > 0.05 {
                uniform = false;
            }
            if d.tile_clipped_frac[t] < 0.45 {
                let hi_t = (d.tile_fv_hi[t] - d.tile_noise_floor[t]).max(0.0);
                let lo_t = (d.tile_fv_lo[t] - d.tile_noise_floor[t]).max(0.0);
                tiles[t] = (hi_t + 0.35 * lo_t) as f32;
                acc_hi += fw * hi_t;
                w_sum += fw;
                w2_sum += fw * fw;
                n_clean += 1;
            }
        }
        let (fv_hi, eff_sd_hi) = if !uniform && n_clean >= 3 && w_sum > 1e-6 {
            let kish_scale = (9.0 * w2_sum).sqrt() / w_sum;
            (
                (acc_hi / w_sum).max(0.0),
                (sd_hi * kish_scale.max(1.0)).max(1e-12),
            )
        } else {
            ((0.5 * (d.fv_hi_h + d.fv_hi_v) - nf_hi).max(0.0), sd_hi)
        };
        let fv_lo = (0.5 * (d.fv_lo_h + d.fv_lo_v) - nf_lo).max(0.0);
        let tile_sd = (3.0 * sd_hi.hypot(0.35 * sd_lo)).max(1e-12);
        (fv_hi, eff_sd_hi, fv_lo, sd_lo, tiles, true, tile_sd)
    } else {
        let fv_hi = (cdaf.fv_hi - nf_hi).max(0.0);
        let fv_lo = (cdaf.fv_lo - nf_hi).max(0.0);
        let sd_hi = (0.09 * nf_hi + 0.025 * fv_hi).max(1e-12);
        let sd_lo = (0.08 * nf_hi + 0.025 * fv_lo).max(1e-12);
        (fv_hi, sd_hi, fv_lo, sd_lo, tiles, false, 1e-9)
    }
}

#[cfg(feature = "alloc")]
impl BayesAfController {
    /// Enables or disables [`ConjBracketMode`] with default DoF-normalized schedule.
    /// Passing [`ConjBracketMode::Off`] removes all runtime state and restores
    /// bit-exact `d947453` behavior.
    pub fn set_conj_bracket(&mut self, mode: ConjBracketMode) {
        self.set_conj_bracket_with_schedule(mode, ConjScheduleConfig::default());
    }

    /// Enables [`ConjBracketMode`] with a validated [`ConjScheduleConfig`].
    /// Returns `false` (leaving state disabled) if `sched` fails validation.
    pub fn set_conj_bracket_with_schedule(
        &mut self,
        mode: ConjBracketMode,
        sched: ConjScheduleConfig,
    ) -> bool {
        if mode == ConjBracketMode::Off {
            self.conj = None;
            return true;
        }
        if !sched.is_valid() {
            return false;
        }
        let has_lash = self.lash_nom() > 0;
        self.conj = Some(alloc::boxed::Box::new(ConjRuntime::new(
            mode,
            sched,
            self.posterior.z_min_um(),
            self.posterior.z_max_um(),
            self.r_crit_um,
            has_lash,
        )));
        true
    }

    /// Declares whether external neural `SP` and/or `DfD` observations are active
    /// in [`ConjBracketMode::Full`] (suppresses redundant classical phase double-fusion).
    pub fn set_conj_neural_channels(&mut self, neural_sp: bool, neural_dfd: bool) {
        if let Some(ref mut cj) = self.conj {
            cj.neural_sp_active = neural_sp && self.profile.phase_detect().is_present();
            cj.neural_dfd_active = neural_dfd;
        }
    }

    /// Returns the active [`ConjBracketMode`].
    #[inline]
    pub fn conj_bracket_mode(&self) -> ConjBracketMode {
        self.conj.as_ref().map_or(ConjBracketMode::Off, |c| c.mode)
    }

    /// Returns true while a directional CDAF bracket sweep is actively stepping
    /// (zero neural calls needed during pure CDAF bracket frames).
    #[inline]
    pub fn conj_bracket_active(&self) -> bool {
        self.conj.as_ref().is_some_and(|c| c.bracket.active)
    }

    /// Returns current [`ConjStats`] when [`ConjBracketMode`] is enabled.
    #[inline]
    pub fn conj_stats(&self) -> Option<ConjStats> {
        self.conj.as_ref().map(|c| c.stats)
    }

    /// Returns a reference to [`SeparateBeliefChannels`] when enabled.
    #[inline]
    pub fn conj_channels(&self) -> Option<&SeparateBeliefChannels> {
        self.conj.as_ref().map(|c| &c.channels)
    }

    /// Returns a reference to [`DarkStackWindow`] when enabled.
    #[inline]
    pub fn dark_stack_window(&self) -> Option<&DarkStackWindow> {
        self.conj.as_ref().map(|c| &c.dark_stack)
    }

    /// Queries the current pooled [`ConjugatePosterior`] when enabled.
    #[inline]
    pub fn conj_posterior(&self) -> Option<ConjugatePosterior> {
        self.conj
            .as_ref()
            .and_then(|c| c.channels.posterior(self.r_crit_um, self.r_fl_um))
    }

    /// Returns `(dark_stack_valid_k, best_cdaf_snr)` when the conjugate runtime is active.
    #[must_use]
    pub fn conj_stack_and_cdaf_snr(&self) -> Option<(u8, f64)> {
        let cj = self.conj.as_ref()?;
        Some((cj.dark_stack.valid_k(), cj.best_cdaf_snr))
    }

    /// Returns `(dfd_ambiguous, cdaf_rise_confirmed, sp_post_s1_poses)` for strictly
    /// observable `PolicyNetS8 v3` feature construction.
    #[must_use]
    #[inline]
    pub fn conj_regime_flags(&self) -> Option<(bool, bool, u16)> {
        let cj = self.conj.as_ref()?;
        Some((
            cj.dfd_ambiguous,
            cj.cdaf_rise_confirmed,
            cj.channels.sp_post_s1_poses(),
        ))
    }

    /// Returns the [`ConjBracketLockInfo`] emitted on the most recent `ConjBracket` step, if any.
    #[must_use]
    #[inline]
    pub fn last_conj_bracket_lock(&self) -> Option<ConjBracketLockInfo> {
        self.conj.as_ref().and_then(|c| c.last_bracket_lock)
    }

    /// Returns `true` when runtime-observable `!in_pdaf` (`last_sp == None`) with
    /// `no_pdaf_guard` enabled will immediately enter a direct Near-flank Lorentzian
    /// `ConjBracket` in bright/mid EV without consuming neural `DfD` probes.
    #[must_use]
    #[inline]
    pub fn conj_prefers_direct_bracket(&self, fobs: &AfFrameObs) -> bool {
        let Some(ref cj) = self.conj else {
            return false;
        };
        if cj.mode != ConjBracketMode::Full || !cj.sched.no_pdaf_guard {
            return false;
        }
        let in_pdaf = self.profile.phase_detect().is_present()
            && fobs.obs.pdaf_zones.iter().any(|z| z.in_pdaf_region);
        if in_pdaf || cj.channels.sp_obs_count() > 0 {
            return false;
        }
        let a = self.cfg.alpha.clamp(0.0, 1.0);
        let ev = fobs.obs.ev;
        direct_no_pdaf_bracket_active(ev, a)
    }

    /// Audits a just-emitted [`ConjBracketMode`] peak commit with an OOF-calibrated
    /// `PolicyNetS8 v3` hint across both `has_pdaf` and `!has_pdaf` regimes.
    ///
    /// If the policy vetoes a far/mid-range `!has_pdaf` peak that has not yet swept
    /// foreground and `p_prefer_bracket` (or hollow-center geometry) indicates a closer
    /// subject within episode budget, resumes the seated Near-flank sweep through
    /// `z_fg_sweep_um`; otherwise blocks the commit (`SnapFallback`) and increments
    /// `policy_vetoes` strictly once (`ConjStats::bracket_locks` records candidate
    /// peaks emitted prior to this post-fit audit).
    pub fn audit_conj_bracket_lock(
        &mut self,
        hint: NeuralPolicyHint,
        p_prefer_bracket: f64,
        fobs: &AfFrameObs,
        cmd: FrameAfCommand,
    ) -> FrameAfCommand {
        if !hint.is_valid() || !p_prefer_bracket.is_finite() {
            return cmd;
        }
        let is_lock = matches!(
            cmd,
            FrameAfCommand::Finish(AfStatus::Locked)
                | FrameAfCommand::MoveAndFinish {
                    status: AfStatus::Locked,
                    ..
                }
        );
        let Some(info) = self.conj.as_mut().and_then(|c| c.last_bracket_lock.take()) else {
            return cmd;
        };
        if !is_lock {
            return cmd;
        }
        let a = self.cfg.alpha.clamp(0.0, 1.0);
        if a < 0.16 {
            return cmd;
        }
        let (sched, has_sp, bmode) = match self.conj.as_ref() {
            Some(c) => (c.sched, c.channels.sp_obs_count() > 0, c.bracket.mode),
            None => return cmd,
        };
        let p_fl_pol = (sched.policy_fl_weight * hint.p_fl_lock).clamp(0.0, 1.0);
        let crisp_hi = !info.is_lo_band
            && !info.is_fg_tile
            && info.prom_snr >= 22.0
            && info.pk_ratio >= 1.48
            && info.center_edge_ratio >= 0.42;
        let disc = if !crisp_hi {
            1.0
        } else if a >= 0.85 {
            0.90
        } else {
            0.74
        };
        if p_fl_pol * disc <= sched.policy_veto_thresh(a) {
            return cmd;
        }

        let opt = self.bracket_optics();
        let rc = opt.r_crit_um;
        let elapsed = fobs.obs.timestamp_ms.max(0.0);
        let budget_ms = (180.0 + 780.0 * a).min(960.0);
        let cur_z = self.opt_z_um();
        let can_extend_fg = !has_sp
            && !info.fg_swept
            && !info.is_fg_tile
            && fobs.obs.ev >= -1.2
            && (0.22..0.90).contains(&a)
            && info.z_lock_um <= opt.z_bg_max_um
            && cur_z + 3.5 * rc < opt.z_fg_sweep_um
            && elapsed + 85.0 < budget_ms
            && (p_prefer_bracket >= 0.42 || info.center_edge_ratio < 0.34);

        if let Some(ref mut cj) = self.conj {
            cj.stats.policy_vetoes = cj.stats.policy_vetoes.saturating_add(1);
            cj.channels.cdaf = CdafPeakChannel::EMPTY;
        }
        if can_extend_fg {
            let step_min = self.um_per_step.max(0.5);
            let step_um = (1.82 * rc).max(2.0 * step_min);
            let end_z = opt.z_fg_sweep_um.min(opt.z_max_um);
            let next_z = (cur_z + step_um).min(end_z);
            let raw_opt = self.inf_pulse + (next_z / step_min).round() as i32;
            let tgt = self.clamp_cmd_pulse(raw_opt.max(self.last_cmd_pulse + 1));
            if tgt > self.last_cmd_pulse {
                if let Some(ref mut cj) = self.conj {
                    cj.stats.policy_refines = cj.stats.policy_refines.saturating_add(1);
                    cj.bracket.active = true;
                    cj.bracket.fg_checked = true;
                    cj.bracket.bim_extend = true;
                    cj.bracket.drops = 0;
                    cj.bracket.end_z_um = end_z;
                }
                let max_pps = self.max_slew_sps();
                let cur_m = SensorModeRequest::new(fobs.sensor_mode, fobs.svr);
                let opt_m = (bmode.normalized() != cur_m.normalized()).then_some(bmode);
                self.slew_count = self.slew_count.saturating_add(1);
                return FrameAfCommand::MoveTo {
                    target_pulse: tgt,
                    max_pps,
                    flyby: true,
                    in_motion_read: opt_m.is_none() && fobs.obs.ev >= -2.5,
                    mode_req: opt_m,
                };
            }
        }
        FrameAfCommand::Finish(AfStatus::SnapFallback)
    }

    /// Stages a split-pupil observation for the next `on_s1` or `step` in `Full` mode.
    pub fn stage_conj_sp(&mut self, obs: ConjSpObs) -> AfqwFusionDecision {
        let Some(ref mut cj) = self.conj else {
            return AfqwFusionDecision::Disabled;
        };
        if cj.mode != ConjBracketMode::Full {
            return AfqwFusionDecision::Disabled;
        }
        if !self.profile.phase_detect().is_present() || !obs.in_pdaf_region || self.roi_no_pdaf {
            return AfqwFusionDecision::NoPdafCoverage;
        }
        if !obs.is_valid() {
            return AfqwFusionDecision::InvalidValue;
        }
        cj.staged_sp = Some(obs);
        AfqwFusionDecision::Accepted
    }

    /// Stages a phase-free multi-frame `DfD` observation for the next `on_s1` or `step`.
    pub fn stage_conj_dfd(&mut self, obs: ConjDfdObs) -> AfqwFusionDecision {
        let Some(ref mut cj) = self.conj else {
            return AfqwFusionDecision::Disabled;
        };
        if cj.mode != ConjBracketMode::Full {
            return AfqwFusionDecision::Disabled;
        }
        if obs.uses_phase {
            return AfqwFusionDecision::PhaseLeakage;
        }
        if !obs.is_valid() {
            return AfqwFusionDecision::InvalidValue;
        }
        cj.staged_dfd = Some(obs);
        AfqwFusionDecision::Accepted
    }

    /// Sets or replaces the monocular `Scene` prior directly (pre-S1 or on-S1; zero lock authority).
    pub fn set_conj_scene(&mut self, obs: ConjSceneObs) -> AfqwFusionDecision {
        let Some(ref mut cj) = self.conj else {
            return AfqwFusionDecision::Disabled;
        };
        if cj.mode != ConjBracketMode::Full {
            return AfqwFusionDecision::Disabled;
        }
        let dec = cj.channels.set_scene(&obs);
        cj.sync_channel_stats();
        dec
    }

    /// Records a pre-S1 `SP` or `DfD` observation into the conjugate channels
    /// (`is_post_s1 = false`, so `n_sensor_obs` stays `0` until live post-S1 verification!).
    pub fn record_conj_pre_s1_sp(&mut self, obs: &ConjSpObs, cmd_pulse: i32, dir: MotorDir) {
        if !self.profile.phase_detect().is_present() {
            return;
        }
        self.sync_pose(cmd_pulse, dir);
        let cur_z = self.opt_z_um();
        let flank = self.seated_flank;
        let lash_sig = if flank > 0 {
            0.0
        } else {
            self.pose_lash_sigma_um()
        };
        let um = self.um_per_step;
        let rc = self.r_crit_um;
        if let Some(ref mut cj) = self.conj {
            if cj.mode == ConjBracketMode::Full {
                cj.frame_seq = cj.frame_seq.wrapping_add(1);
                let seq = cj.frame_seq;
                let _ = cj.channels.update_sp(
                    obs,
                    &SpPoseCtx {
                        frame_seq: seq,
                        cur_z_um: cur_z,
                        cmd_pulse,
                        seated_flank: flank,
                        lash_sigma_um: lash_sig,
                        um_per_step: um,
                        r_crit_um: rc,
                        min_valid: 0.35,
                        max_alias: 0.60,
                        is_post_s1: false,
                    },
                );
                cj.sync_channel_stats();
            }
        }
    }

    /// Records a phase-free pre-S1 `DfD` observation (`is_post_s1 = false`: zero lock authority
    /// until verified on a post-S1 frame).
    pub fn record_conj_pre_s1_dfd(&mut self, obs: &ConjDfdObs, cmd_pulse: i32, dir: MotorDir) {
        self.sync_pose(cmd_pulse, dir);
        let cur_z = self.opt_z_um();
        let flank = self.seated_flank;
        let lash_sig = if flank > 0 {
            0.0
        } else {
            self.pose_lash_sigma_um()
        };
        let rc = self.r_crit_um;
        if let Some(ref mut cj) = self.conj {
            if cj.mode == ConjBracketMode::Full {
                cj.frame_seq = cj.frame_seq.wrapping_add(1);
                let seq = cj.frame_seq;
                let dec = cj.channels.update_dfd(
                    obs,
                    &DfdPoseCtx {
                        frame_seq: seq,
                        cur_z_um: cur_z,
                        seated_flank: flank,
                        lash_sigma_um: lash_sig,
                        min_valid: 0.35,
                        max_sigma_um: 25.0 * rc,
                        is_post_s1: false,
                    },
                );
                if dec == AfqwFusionDecision::Accepted
                    && obs.p_valid >= 0.55
                    && obs.sigma_um <= 5.5 * rc
                {
                    cj.has_pre_s1_dfd = true;
                }
                cj.sync_channel_stats();
            }
        }
    }

    /// Stages a causal 4×4 scene signature for discontinuity flushing of
    /// [`SeparateBeliefChannels`] and [`DarkStackWindow`].
    pub fn stage_conj_scene_signature(&mut self, sig: AfqwSceneSignature) {
        if sig.is_finite() {
            if let Some(ref mut cj) = self.conj {
                cj.staged_sig = Some(sig);
            }
        }
    }

    /// Stages a calibrated [`NeuralPolicyHint`] and `p_prefer_bracket` for active stopping.
    pub fn stage_conj_policy(&mut self, hint: NeuralPolicyHint, p_prefer_bracket: f64) -> bool {
        if !hint.is_valid() || !p_prefer_bracket.is_finite() {
            return false;
        }
        if let Some(ref mut cj) = self.conj {
            cj.staged_policy = Some((hint, p_prefer_bracket.clamp(0.0, 1.0)));
            return true;
        }
        false
    }

    /// Explicitly flushes all pre-S1 conjugate state and dark-stack ring on pan/scene jump.
    pub fn flush_conj_on_discontinuity(&mut self, reason: DarkStackFlushReason) {
        if let Some(ref mut cj) = self.conj {
            cj.channels.flush_on_discontinuity();
            cj.dark_stack.flush(reason);
            cj.has_pre_s1_dfd = false;
            cj.staged_sp = None;
            cj.staged_dfd = None;
            cj.staged_scene = None;
            cj.sync_channel_stats();
        }
    }

    /// Re-initializes [`ConjRuntime`] on episode reset while keeping `(mode, sched, neural_*)`.
    pub(super) fn reset_conj_runtime(&mut self) {
        let z0 = self.posterior.z_min_um();
        let z1 = self.posterior.z_max_um();
        let rc = self.r_crit_um;
        let has_lash = self.lash_nom() > 0;
        if let Some(ref mut cj) = self.conj {
            cj.reset_episode(z0, z1, rc, has_lash);
        }
    }

    /// Pure thin-lens geometry for camera-agnostic bracket ranges (zero camera constants).
    fn bracket_optics(&self) -> BracketOptics {
        let act = self.profile.actuator();
        let lens = &self.profile.lens;
        let seat_p = if self.lash_nom() > 0 {
            self.lash_nom() + self.lash_margin()
        } else {
            0
        };
        let min_seated_opt = act.pos_min_steps + seat_p + 2;
        let avail_over_steps = (self.inf_pulse - min_seated_opt).max(0);
        let avail_over_um = f64::from(avail_over_steps) * self.um_per_step;
        let z_over_inf_um = -avail_over_um.min(2.75 * self.r_crit_um);

        let z_max = self.posterior.z_max_um().max(4.0 * self.r_crit_um);
        let ap = lens.clamp_f_number(self.shooting_aperture_f);
        let coc = lens.coc_standard_um.max(4.0);
        let z_h = lens
            .extension_um(lens.hyperfocal_m(ap, coc))
            .clamp(self.r_crit_um, z_max);
        let z_geom = (z_h * z_max).sqrt();
        let z_bg_min = (0.22 * z_geom).max(2.5 * self.r_crit_um);
        let z_bg_max = (0.72 * z_geom)
            .max(z_bg_min + 3.0 * self.r_crit_um)
            .min(0.45 * z_max);
        let z_fg_sweep = (2.0 * z_geom)
            .max(12.0 * self.r_crit_um)
            .min(0.55 * z_max)
            .min(z_max);
        BracketOptics {
            r_crit_um: self.r_crit_um.max(1.0),
            r_fl_um: self.r_fl_um.max(self.r_crit_um),
            z_max_um: z_max,
            z_over_inf_um,
            z_bg_min_um: z_bg_min,
            z_bg_max_um: z_bg_max,
            z_fg_sweep_um: z_fg_sweep,
        }
    }

    /// Optimal readout mode for directional CDAF bracket and phase-free `DfD` probes.
    fn select_conj_dfd_mode(&self, ev: f64, trim_only: bool) -> SensorModeRequest {
        if !self.cfg.levers.eig_flyby_schedule || self.cfg.low_power {
            return crate::readout::idle_lv_mode(ev, self.af_aperture_f);
        }
        let ap = self.af_aperture_f.clamp(0.7, 64.0);
        let ev_eff = ev - 2.0 * (ap / 2.8).log2();
        let a = self.cfg.alpha.clamp(0.0, 1.0);
        if ev_eff >= 5.0 {
            SensorModeRequest::new(SensorReadoutMode::Sm26Caf400, 0)
        } else if ev_eff >= 1.5 {
            SensorModeRequest::new(SensorReadoutMode::Sm23Caf200, 0)
        } else if ev_eff >= -0.5 {
            SensorModeRequest::new(SensorReadoutMode::Sm21Caf100, 0)
        } else if ev_eff >= -2.5 {
            let svr = if a >= 0.58 && !trim_only { 1 } else { 0 };
            SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, svr)
        } else {
            let svr = if a >= 0.75 {
                3
            } else if a >= 0.45 {
                1
            } else {
                0
            };
            SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, svr)
        }
    }

    /// Optimal readout mode for fast post-slew phase verification & low-light stacking.
    fn select_conj_pdaf_mode(&self, ev: f64, omega: f64) -> SensorModeRequest {
        if !self.l1_fast_pdaf || !self.cfg.levers.eig_flyby_schedule {
            return crate::readout::idle_lv_mode(ev, self.af_aperture_f);
        }
        let ap = self.af_aperture_f.clamp(0.7, 64.0);
        let ev_eff = ev - 2.0 * (ap / 2.8).log2();
        if ev_eff >= 4.5 {
            SensorModeRequest::new(SensorReadoutMode::Sm23Caf200, 0)
        } else if ev_eff >= 1.0 {
            SensorModeRequest::new(SensorReadoutMode::Sm21Caf100, 0)
        } else {
            let mut m = crate::readout::idle_lv_mode(ev, self.af_aperture_f);
            if omega > 0.14 && m.svr > 1 {
                m = SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 1);
            } else if omega > 0.085 && m.svr > 3 {
                m = SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 3);
            }
            m
        }
    }

    /// Plans a seated Near-flank move to arbitrary `z_um` (including negative
    /// legal over-infinity `z_over_inf_um`) for zero-backlash bracket entry/lock.
    fn plan_seated_near_z(&self, target_z_um: f64) -> (Option<i32>, i32) {
        let act = self.profile.actuator();
        let raw_opt = self.inf_pulse + (target_z_um / self.um_per_step).round() as i32;
        let tgt = self.clamp_cmd_pulse(raw_opt);
        let lash = self.lash_nom();
        if lash == 0 {
            let play = (act.backlash_steps.round() as i32).clamp(0, 1);
            let cmd = if play > 0 && tgt < self.last_cmd_pulse {
                self.clamp_cmd_pulse(tgt - play)
            } else {
                tgt
            };
            return (None, cmd);
        }
        let seat_p = lash + self.lash_margin();
        if self.seated_flank > 0 && tgt >= self.last_cmd_pulse {
            return (None, tgt);
        }
        if self.seated_flank < 0 && tgt - self.last_cmd_pulse >= seat_p {
            return (None, tgt);
        }
        let via = (tgt - seat_p).max(act.pos_min_steps);
        if tgt - via >= (lash + 2).min(seat_p) && via != self.last_cmd_pulse {
            return (Some(via), tgt);
        }
        (None, tgt)
    }

    /// Emits a final `Locked` command onto `target_z_um` (seated on Near flank, or
    /// fast single-leg `lash_delta`-compensated lock at rapid `alpha < 0.08`).
    fn emit_conj_lock(
        &mut self,
        target_z_um: f64,
        max_pps: u16,
        allow_fast_unseated: bool,
        allow_same_flank: bool,
    ) -> FrameAfCommand {
        let z = target_z_um.clamp(self.posterior.z_min_um(), self.posterior.z_max_um());
        let (via, tgt) = if allow_same_flank && self.seated_flank != 0 {
            self.plan_move_on_flank(z, self.seated_flank)
        } else if allow_fast_unseated && self.lash_nom() > 0 && z < self.opt_z_um() {
            let lash_d = self
                .conj
                .as_ref()
                .map_or(0.0, |c| c.channels.lash_delta_steps());
            let eff_lash = (f64::from(self.lash_nom()) + lash_d)
                .round()
                .clamp(0.0, f64::from(self.lash_nom() + self.lash_margin()))
                as i32;
            let opt = self.z_to_opt_pulse(z);
            (None, self.clamp_cmd_pulse(opt - eff_lash))
        } else {
            self.plan_seated_near_z(z)
        };
        if let Some(ref mut cj) = self.conj {
            if via.is_some() || tgt != self.last_cmd_pulse {
                cj.dark_stack.flush(DarkStackFlushReason::LensMoved);
                cj.sync_channel_stats();
            }
        }
        if via.is_none() && tgt == self.last_cmd_pulse {
            return FrameAfCommand::Finish(AfStatus::Locked);
        }
        FrameAfCommand::MoveAndFinish {
            via_pulse: via,
            target_pulse: tgt,
            max_pps,
            confirm_frame: false,
            status: AfStatus::Locked,
        }
    }

    /// Initializes [`ConjBracketState`] centered on `(center_z_um, sigma_z_um)` and
    /// returns the seated Near-flank entry command to `start_z_um`.
    pub(super) fn start_conj_bracket_frame(
        &mut self,
        fobs: &AfFrameObs,
        center_z_um: f64,
        sigma_z_um: f64,
        trim_only: bool,
        fallback_z_um: Option<f64>,
    ) -> FrameAfCommand {
        let opt = self.bracket_optics();
        let a = self.cfg.alpha.clamp(0.0, 1.0);
        let ev = fobs.obs.ev;
        let rc = opt.r_crit_um;
        let half = if trim_only {
            sigma_z_um.clamp(2.4 * rc, 3.7 * rc)
        } else {
            ((1.50 + 1.05 * a) * sigma_z_um).clamp(4.1 * rc, 16.5 * rc)
        };
        let (has_scene, sc_fg, sc_bim, sp_bim, strict_no_pdaf_loc) =
            self.conj
                .as_ref()
                .map_or((false, 0.0, 0.0, 0.0, false), |c| {
                    let guard_np = c.sched.no_pdaf_guard && c.channels.sp_obs_count() == 0;
                    let blocked_loc = guard_np
                        && (c.dfd_ambiguous
                            || sigma_z_um > 3.6 * rc
                            || (c.channels.scene.has_scene
                                && (c.channels.scene.conf < 0.70
                                    || c.channels.scene.p_bimodal >= 0.34
                                    || c.channels.scene.p_spec_lowt >= 0.38)));
                    (
                        c.channels.scene.has_scene,
                        c.channels.scene.z_fg_um,
                        c.channels.scene.p_bimodal,
                        c.channels.sp.last_bimodal,
                        blocked_loc,
                    )
                });
        let localized = !strict_no_pdaf_loc
            && sigma_z_um <= 5.3 * rc
            && center_z_um >= 6.0 * rc
            && sc_bim < 0.42;
        let start_z = if trim_only {
            (center_z_um - half).max(opt.z_over_inf_um)
        } else if fallback_z_um.is_some() {
            (center_z_um - half).max(0.0)
        } else if ev >= -2.5
            && !localized
            && (center_z_um <= 14.2 * rc || (strict_no_pdaf_loc && center_z_um <= 22.0 * rc))
        {
            opt.z_over_inf_um
        } else {
            (center_z_um - half).max(opt.z_over_inf_um)
        }
        .min(opt.z_max_um - 2.0 * rc);

        let bim_extend = !trim_only
            && (fallback_z_um.is_some()
                || (a >= 0.35 && ev >= -1.2 && (sc_bim >= 0.42 || sp_bim >= 0.46)));
        let min_span = if trim_only { 4.6 * rc } else { 7.8 * rc };
        let mut end_z = (center_z_um + half).max(start_z + min_span);
        if bim_extend {
            let fg_hi = if has_scene {
                (sc_fg + 6.8 * rc)
                    .max(opt.z_fg_sweep_um)
                    .min(opt.z_fg_sweep_um + 5.5 * rc)
            } else {
                opt.z_fg_sweep_um
            };
            end_z = end_z.max(fg_hi);
        }
        let end_lo = (start_z + 2.0 * self.um_per_step).min(opt.z_max_um);
        end_z = end_z.clamp(end_lo, opt.z_max_um);
        let bmode = self.select_conj_dfd_mode(ev, trim_only);

        if let Some(ref mut cj) = self.conj {
            cj.bracket = ConjBracketState {
                active: true,
                trim_only,
                fg_checked: cj.bracket.fg_checked || fallback_z_um.is_some() || trim_only,
                bim_extend,
                mode: bmode,
                end_z_um: end_z,
                fallback_z_um,
                ..ConjBracketState::EMPTY
            };
            cj.stats.bracket_entries = cj.stats.bracket_entries.saturating_add(1);
            cj.dark_stack.flush(DarkStackFlushReason::LensMoved);
            cj.sync_channel_stats();
        }
        let max_pps = self.max_slew_sps();
        let (via, tgt) = self.plan_seated_near_z(start_z);
        let cur_m = SensorModeRequest::new(fobs.sensor_mode, fobs.svr);
        let opt_m = (bmode.normalized() != cur_m.normalized()).then_some(bmode);
        if via.is_none() && tgt == self.last_cmd_pulse {
            return FrameAfCommand::WaitFrames {
                mode_req: opt_m,
                coadd_frames: 1,
                discard_inflight: false,
            };
        }
        self.slew_count = self.slew_count.saturating_add(1);
        self.emit_frame_move(via, tgt, max_pps, false, opt_m)
    }

    /// Core camera-agnostic evaluation of one sample inside [`ConjBracketState`],
    /// shared by both multi-rate [`FrameAfController`] and single-rate [`AfController`].
    fn eval_conj_bracket_sample(
        &mut self,
        cdaf: &CdafSample,
        ev: f64,
        cur_z_um: f64,
        allow_in_motion: bool,
    ) -> BracketOutcome {
        let opt = self.bracket_optics();
        let rc = opt.r_crit_um;
        let a = self.cfg.alpha.clamp(0.0, 1.0);
        let step_min_um = self.um_per_step.max(0.5);
        let Some(ref mut cj) = self.conj else {
            return BracketOutcome::Exhausted;
        };
        cj.last_bracket_lock = None;
        // Runtime-observable `!has_pdaf` / `last_sp == None` guard active on CDAF-only
        // cameras and outer non-PDAF ROIs when `sched.no_pdaf_guard` is enabled.
        let guard_no_pdaf =
            cj.sched.no_pdaf_guard && cj.channels.sp_obs_count() == 0 && self.phase_hits == 0;
        let fg9 = cj.channels.fg9();
        let (fv_hi, sd_hi, fv_lo, sd_lo, tiles, has_t, tsd) = extract_observable_cdaf(cdaf, &fg9);
        if sd_hi > 0.0 {
            cj.best_cdaf_snr = cj.best_cdaf_snr.max(fv_hi / sd_hi);
        }

        let br = &mut cj.bracket;
        if br.len < MAX_CONJ_BRACKET_PTS {
            let idx = br.len;
            // Merge near-coincident pose (`< 0.5 * step`) instead of duplicating.
            if idx > 0 && (cur_z_um - br.z_pts[idx - 1]).abs() < 0.5 * step_min_um {
                br.fv_hi[idx - 1] = 0.5 * (br.fv_hi[idx - 1] + fv_hi);
                br.fv_lo[idx - 1] = 0.5 * (br.fv_lo[idx - 1] + fv_lo);
            } else {
                br.z_pts[idx] = cur_z_um;
                br.fv_hi[idx] = fv_hi;
                br.sd_hi[idx] = sd_hi;
                br.fv_lo[idx] = fv_lo;
                br.sd_lo[idx] = sd_lo;
                if has_t {
                    br.tiles[idx] = tiles;
                    br.has_tiles = true;
                    br.tile_sd = br.tile_sd.max(tsd);
                }
                br.len += 1;
            }
        }
        let n = br.len;
        if n == 0 {
            return BracketOutcome::Exhausted;
        }

        // 1. High-band peak + matched-filter 3-point neighbor smoothness (`nb_snr_hi`).
        let (mut bi, mut min_hi, mut max_sd) = (0usize, f64::INFINITY, 1e-12_f64);
        for i in 0..n {
            min_hi = min_hi.min(br.fv_hi[i]);
            max_sd = max_sd.max(br.sd_hi[i]);
            if br.fv_hi[i] > br.fv_hi[bi] {
                bi = i;
            }
        }
        let pk_hi = br.fv_hi[bi];
        let prom_hi = (pk_hi - min_hi).max(0.0);
        let snr_hi = prom_hi / max_sd;
        let rat_hi = pk_hi / min_hi.max(max_sd);
        let strict = a >= 0.96;
        let np_s = if guard_no_pdaf && a >= 0.26 {
            ((a - 0.26) / 0.74).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let req_snr = (if strict { 9.5 } else { 4.9 + 2.5 * a }) + 0.65 * np_s;
        let req_nb = (if strict { 6.6 } else { 3.2 + 1.7 * a }) + 0.45 * np_s;
        let req_rat = (if strict { 1.52 } else { 1.24 + 0.16 * a }) + 0.04 * np_s;
        let nb_hi = if bi > 0 && bi + 1 < n {
            (0.5 * (br.fv_hi[bi - 1] + br.fv_hi[bi + 1]) - min_hi) / max_sd
        } else {
            0.0
        };
        let rat_mid_floor = if guard_no_pdaf {
            1.14 + 0.05 * np_s
        } else {
            1.13
        };
        let rat_ok = rat_hi >= req_rat
            || (snr_hi >= 11.5 + 1.8 * np_s && rat_hi >= rat_mid_floor)
            || (snr_hi >= 24.0 && rat_hi >= 1.07 && (!guard_no_pdaf || nb_hi >= 14.0));
        let near_inf = br.z_pts[bi] <= 2.3 * rc;
        let left_req = (if near_inf { 0.12 } else { 0.18 }) + 0.08 * np_s;
        let right_req = 0.20 + 0.07 * np_s;
        // Sub-quantization featureless sky/wall guard when normalized luma is positive.
        let non_flat = cdaf.luma <= 0.0 || pk_hi >= 1.0e-5;
        let conf_hi = non_flat
            && bi > 0
            && bi + 1 < n
            && pk_hi > br.fv_hi[bi - 1]
            && pk_hi > br.fv_hi[bi + 1]
            && snr_hi >= req_snr
            && nb_hi >= req_nb
            && rat_ok
            && (pk_hi - br.fv_hi[0]) >= left_req * prom_hi
            && (pk_hi - br.fv_hi[n - 1]) >= right_req * prom_hi;

        // Monotone infinity-rail crest on cameras without over-infinity travel (`z_over_inf == 0`).
        let conf_inf_rail = non_flat
            && opt.z_over_inf_um >= -0.5 * step_min_um
            && bi == 0
            && n >= 4
            && br.z_pts[0] <= 1.2 * step_min_um
            && snr_hi >= 12.5
            && rat_hi >= 3.2
            && br.fv_hi[0] > br.fv_hi[1] * 1.25 + 2.6 * max_sd
            && br.fv_hi[1] > br.fv_hi[2] * 1.18 + 1.8 * max_sd
            && br.fv_hi[2] > br.fv_hi[3] + 1.0 * max_sd;

        // 2. Wide low-band peak (`fv_lo - nf_lo`, 8-16x higher SNR on soft/low-light `1/f^2` scenes).
        let (mut bi_lo, mut min_lo, mut max_sd_lo) = (0usize, f64::INFINITY, 1e-12_f64);
        for i in 0..n {
            min_lo = min_lo.min(br.fv_lo[i]);
            max_sd_lo = max_sd_lo.max(br.sd_lo[i]);
            if br.fv_lo[i] > br.fv_lo[bi_lo] {
                bi_lo = i;
            }
        }
        let pk_lo = br.fv_lo[bi_lo];
        let prom_lo = (pk_lo - min_lo).max(0.0);
        let snr_lo = prom_lo / max_sd_lo;
        let rat_lo = pk_lo / min_lo.max(max_sd_lo);
        let nb_lo = if bi_lo > 0 && bi_lo + 1 < n {
            (0.5 * (br.fv_lo[bi_lo - 1] + br.fv_lo[bi_lo + 1]) - min_lo) / max_sd_lo
        } else {
            0.0
        };
        let lo_left = if br.z_pts[bi_lo] <= 2.3 * rc {
            0.10
        } else {
            0.16
        };
        let req_snr_lo = if strict {
            9.8
        } else if a >= 0.86 {
            8.0
        } else {
            5.3 + 2.1 * a
        };
        let req_nb_lo = if strict {
            7.2
        } else if a >= 0.86 {
            5.8
        } else {
            3.8 + 1.5 * a
        };
        let conf_lo = (br.fallback_z_um.is_none() || br.trim_only)
            && (cdaf.luma <= 0.0 || pk_lo >= 1.5e-5)
            && n >= 4
            && bi_lo > 0
            && bi_lo + 1 < n
            && pk_lo > br.fv_lo[bi_lo - 1]
            && pk_lo > br.fv_lo[bi_lo + 1]
            && snr_lo >= req_snr_lo
            && nb_lo >= req_nb_lo
            && (rat_lo >= 1.20 + 0.12 * a || (snr_lo >= 12.5 && rat_lo >= 1.10))
            && (pk_lo - br.fv_lo[0]) >= lo_left * prom_lo
            && (pk_lo - br.fv_lo[n - 1]) >= 0.20 * prom_lo;

        // 3. Observable defocus-occlusion auto-extension: far background peak with blurred interior tile(s).
        let best_z = br.z_pts[bi];
        let occ_min_a = if guard_no_pdaf { 0.28 } else { 0.36 };
        let occ_min_ev = if guard_no_pdaf { -0.5 } else { 0.5 };
        if !br.bim_extend
            && !br.trim_only
            && br.has_tiles
            && (conf_hi || conf_lo)
            && a >= occ_min_a
            && ev >= occ_min_ev
            && best_z >= opt.z_bg_min_um
            && best_z <= opt.z_bg_max_um
        {
            let tb = &br.tiles[bi];
            let mut tmax = 0.0_f64;
            for &v in tb {
                tmax = tmax.max(f64::from(v));
            }
            if tmax >= 16.0 * br.tile_sd {
                let n_sh = tb.iter().filter(|&&v| f64::from(v) >= 0.34 * tmax).count();
                let n_bl = [1usize, 3, 4, 5, 7]
                    .iter()
                    .filter(|&&t| f64::from(tb[t]) <= 0.20 * tmax)
                    .count();
                if n_sh >= 3 && n_bl >= 1 {
                    br.bim_extend = true;
                    br.end_z_um = br.end_z_um.max(opt.z_fg_sweep_um).min(opt.z_max_um);
                }
            }
        }

        let fast_drop = (n >= 4
            && ((conf_hi && snr_hi >= 11.5 && (pk_hi - br.fv_hi[n - 1]) >= 0.30 * prom_hi)
                || (conf_lo && snr_lo >= 12.5 && (pk_lo - br.fv_lo[n - 1]) >= 0.28 * prom_lo)))
            || conf_inf_rail;
        if n >= 3 && (conf_hi || conf_lo || conf_inf_rail) {
            br.drops = if fast_drop {
                2
            } else {
                br.drops.saturating_add(1)
            };
        } else {
            br.drops = 0;
        }

        // Check if any foreground sub-tile is actively rising past a far background peak.
        let mut fg_rising = false;
        if conf_hi
            && br.has_tiles
            && best_z < opt.z_bg_max_um * 1.1
            && n >= 4
            && a >= 0.22
            && ev >= -1.0
        {
            let tsd_cur = br.tile_sd.max(1e-12);
            for (t, &fw) in fg9.iter().enumerate() {
                if fw < 0.28 {
                    continue;
                }
                let (v0, v1, v2) = (
                    f64::from(br.tiles[n - 3][t]),
                    f64::from(br.tiles[n - 2][t]),
                    f64::from(br.tiles[n - 1][t]),
                );
                if v2 > v1 && v1 > v0 && (v2 - v0) >= 6.0 * tsd_cur && v2 >= 1.18 * v0 {
                    fg_rising = true;
                    break;
                }
            }
        }

        let mut defocus_occ = false;
        if conf_hi
            && br.has_tiles
            && best_z >= opt.z_bg_min_um * 0.85
            && best_z <= opt.z_bg_max_um
            && a >= 0.35
            && ev >= 0.0
        {
            let tb = &br.tiles[bi];
            let mut tmax = 0.0_f64;
            for &v in tb {
                tmax = tmax.max(f64::from(v));
            }
            if tmax >= 32.0 * br.tile_sd.max(1e-12) {
                let n_sh = tb.iter().filter(|&&v| f64::from(v) >= 0.35 * tmax).count();
                let n_bl = [1usize, 3, 4, 5, 7]
                    .iter()
                    .filter(|&&t| {
                        let v = f64::from(tb[t]);
                        v > 0.0 && v <= 0.11 * tmax
                    })
                    .count();
                if n_sh >= 3 && n_bl >= 2 {
                    defocus_occ = true;
                    br.end_z_um = br.end_z_um.max(opt.z_fg_sweep_um).min(opt.z_max_um);
                }
            }
        }

        let is_fg_sweep = br.fallback_z_um.is_some() && !br.trim_only;
        let hold_fg = !br.trim_only
            && (is_fg_sweep
                || fg_rising
                || defocus_occ
                || (br.bim_extend
                    && best_z < opt.z_bg_max_um
                    && cur_z_um < (br.end_z_um - rc).min(opt.z_fg_sweep_um + rc)))
            && cur_z_um + 0.5 * step_min_um < br.end_z_um
            && n + 2 < MAX_CONJ_BRACKET_PTS;

        let max_n = if ev < -2.5 { 14 } else { MAX_CONJ_BRACKET_PTS };
        if (br.drops >= 2 && !hold_fg) || cur_z_um + 0.5 * step_min_um >= br.end_z_um || n >= max_n
        {
            // 4. Two-tile-corroborated dominant-peak closest-foreground sub-tile detector (zero heap).
            let fg_sep = (1.15 * opt.r_fl_um).max(3.0 * rc);
            let fg_agree = (1.60 * rc).max(2.0 * step_min_um);
            if !br.trim_only && br.has_tiles && n >= 5 && a >= 0.25 && ev >= -1.2 {
                let tsd_cur = br.tile_sd.max(1e-12);
                let base_z = if let Some(fb) = br.fallback_z_um {
                    fb
                } else if conf_hi {
                    br.z_pts[bi]
                } else if conf_lo {
                    br.z_pts[bi_lo]
                } else {
                    0.0
                };
                let req_closer = br.fallback_z_um.is_some() || conf_hi || conf_lo;
                let mut cand_z = [0.0_f64; MAX_ZONE_TILES];
                let mut cand_snr = [0.0_f64; MAX_ZONE_TILES];
                let mut cand_w = [0.0_f64; MAX_ZONE_TILES];
                let mut cand_core = [false; MAX_ZONE_TILES];
                let mut nc = 0usize;
                for (t, &fw_raw) in fg9.iter().enumerate().take(MAX_ZONE_TILES) {
                    let fw = f64::from(fw_raw).clamp(0.45, 1.4);
                    let (mut tmin, mut tmax) = (f64::INFINITY, 0.0_f64);
                    for row in &br.tiles[..n] {
                        let v = f64::from(row[t]);
                        tmin = tmin.min(v);
                        tmax = tmax.max(v);
                    }
                    if tmax <= tmin + 11.0 * tsd_cur {
                        continue;
                    }
                    let (mut best_k, mut best_v, mut best_s) = (0usize, 0.0_f64, 0.0_f64);
                    for k in 1..(n - 1) {
                        if req_closer && br.z_pts[k] < base_z + fg_sep * 0.93 {
                            continue;
                        }
                        let vk = f64::from(br.tiles[k][t]);
                        if vk < 0.92 * tmax {
                            continue;
                        }
                        let vkm = f64::from(br.tiles[k - 1][t]);
                        let vkp = f64::from(br.tiles[k + 1][t]);
                        if vk > vkm && vk > vkp && vk > best_v {
                            let mut lmin = f64::INFINITY;
                            for row in &br.tiles[..k] {
                                lmin = lmin.min(f64::from(row[t]));
                            }
                            let mut rmin = f64::INFINITY;
                            for row in &br.tiles[(k + 1)..n] {
                                rmin = rmin.min(f64::from(row[t]));
                            }
                            let prom_t = vk - tmin;
                            let snr_t = (vk - lmin.max(rmin)) / tsd_cur;
                            let nb_t = (0.5 * (vkm + vkp) - tmin) / tsd_cur;
                            let rat_l = vk / lmin.max(tsd_cur);
                            let rat_r = vk / rmin.max(tsd_cur);
                            let req_fg_snr = (if a >= 0.88 {
                                13.5 + 45.0 * (a - 0.88)
                            } else {
                                10.0 + 3.5 * a
                            }) + 2.4 * np_s;
                            if snr_t >= req_fg_snr
                                && nb_t >= 6.8 + 2.2 * a + 1.4 * np_s
                                && rat_l >= 1.30 + 0.06 * np_s + if a >= 0.88 { 0.15 } else { 0.0 }
                                && rat_r >= 1.26 + 0.06 * np_s + if a >= 0.88 { 0.12 } else { 0.0 }
                                && (vk - lmin) >= 0.26 * prom_t
                                && (vk - rmin) >= 0.26 * prom_t
                            {
                                best_v = vk;
                                best_k = k;
                                best_s = snr_t;
                            }
                        }
                    }
                    if best_k > 0 {
                        let z_t = lorentz_peak_um(
                            br.z_pts[best_k - 1],
                            f64::from(br.tiles[best_k - 1][t]),
                            br.z_pts[best_k],
                            f64::from(br.tiles[best_k][t]),
                            br.z_pts[best_k + 1],
                            f64::from(br.tiles[best_k + 1][t]),
                            tmin,
                        );
                        cand_z[nc] = z_t;
                        cand_snr[nc] = best_s;
                        cand_w[nc] = (if t == 4 { 1.35 } else { 1.0 }) * fw;
                        cand_core[nc] = matches!(t, 1 | 3 | 4 | 5 | 7);
                        nc += 1;
                    }
                }
                if nc >= 2 {
                    // Insertion-sort descending by `z` (closest 2-tile-corroborated subject first).
                    for i in 1..nc {
                        let mut j = i;
                        while j > 0 && cand_z[j] > cand_z[j - 1] {
                            cand_z.swap(j, j - 1);
                            cand_snr.swap(j, j - 1);
                            cand_w.swap(j, j - 1);
                            cand_core.swap(j, j - 1);
                            j -= 1;
                        }
                    }
                    for i in 0..nc {
                        let zc = cand_z[i];
                        let (mut nag, mut ncore, mut ws, mut zs, mut smax) =
                            (0usize, 0usize, 0.0, 0.0, 0.0_f64);
                        for j in 0..nc {
                            if (cand_z[j] - zc).abs() <= fg_agree {
                                nag += 1;
                                ncore += usize::from(cand_core[j]);
                                let w = cand_w[j] * cand_snr[j].sqrt();
                                ws += w;
                                zs += w * cand_z[j];
                                smax = smax.max(cand_snr[j]);
                            }
                        }
                        // On `!has_pdaf` at mid/high alpha, reject pure 2-corner edge noise unless
                        // at least one center/cardinal tile agrees or 3+ tiles corroborate.
                        let core_ok = !guard_no_pdaf || a < 0.26 || ncore >= 1 || nag >= 3;
                        if nag >= 2 && core_ok && (!req_closer || zc >= base_z + fg_sep) && ws > 0.0
                        {
                            let fg_sw = br.bim_extend || br.fg_checked;
                            br.active = false;
                            br.fallback_z_um = None;
                            let z_fg = (zs / ws).clamp(0.0, opt.z_max_um);
                            return BracketOutcome::Lock(ConjBracketLockInfo {
                                z_lock_um: z_fg,
                                sig_um: (0.28 * rc).max(0.5 * step_min_um),
                                prom_snr: smax,
                                pk_ratio: rat_hi.max(1.30),
                                nb_snr: smax * 0.72,
                                center_edge_ratio: if ncore >= 1 { 0.85 } else { 0.45 },
                                n_pts: n.min(255) as u8,
                                is_fg_tile: true,
                                is_lo_band: false,
                                fg_swept: fg_sw,
                            });
                        }
                    }
                }
            }

            let center_edge_at = |idx: usize| -> f64 {
                if !br.has_tiles || idx >= n {
                    return 1.0;
                }
                let row = &br.tiles[idx];
                let c4 = f64::from(row[4]);
                let mut em = 0.0_f64;
                for (ti, &tv) in row.iter().enumerate() {
                    if ti != 4 {
                        em = em.max(f64::from(tv));
                    }
                }
                if em > 8.0 * br.tile_sd.max(1e-12) {
                    (c4 / em).clamp(0.0, 2.0)
                } else {
                    1.0
                }
            };
            let fg_swept_now = br.bim_extend || br.fg_checked || br.end_z_um >= opt.z_fg_sweep_um;

            // Fallback-only foreground verification: lock closer whole-ROI peak only if unmistakable.
            if !br.trim_only {
                if let Some(fb_z) = br.fallback_z_um.take() {
                    let ce = center_edge_at(bi);
                    br.active = false;
                    if conf_hi
                        && n >= 4
                        && br.z_pts[bi] >= fb_z + fg_sep
                        && snr_hi >= 15.0
                        && rat_hi >= 1.45
                    {
                        let z_star = lorentz_peak_um(
                            br.z_pts[bi - 1],
                            br.fv_hi[bi - 1],
                            br.z_pts[bi],
                            br.fv_hi[bi],
                            br.z_pts[bi + 1],
                            br.fv_hi[bi + 1],
                            min_hi,
                        )
                        .clamp(0.0, opt.z_max_um);
                        return BracketOutcome::Lock(ConjBracketLockInfo {
                            z_lock_um: z_star,
                            sig_um: (0.22 * rc).max(0.4 * step_min_um),
                            prom_snr: snr_hi,
                            pk_ratio: rat_hi,
                            nb_snr: nb_hi,
                            center_edge_ratio: ce,
                            n_pts: n.min(255) as u8,
                            is_fg_tile: false,
                            is_lo_band: false,
                            fg_swept: true,
                        });
                    }
                    return BracketOutcome::LockFallback { z_fb_um: fb_z };
                }
            }

            // Reject whole-ROI hollow-center background locks (from `a >= 0.26` when
            // `guard_no_pdaf` is active on phase-free ROIs, `a >= 0.68` otherwise;
            // `is_fg_tile` above still claims verified closer foreground peaks).
            let (hollow_min_a, hollow_span) = if guard_no_pdaf {
                (0.26, 0.74)
            } else {
                (0.68, 0.32)
            };
            let hollow_at = |idx: usize| -> bool {
                if !br.has_tiles || a < hollow_min_a {
                    return false;
                }
                let s = ((a - hollow_min_a) / hollow_span).clamp(0.0, 1.0);
                let row = &br.tiles[idx];
                let c4 = f64::from(row[4]);
                let mut em = 0.0_f64;
                for (ti, &tv) in row.iter().enumerate() {
                    if ti != 4 {
                        em = em.max(f64::from(tv));
                    }
                }
                let frac = if guard_no_pdaf {
                    0.12 + 0.14 * s
                } else {
                    0.14 + 0.26 * s
                };
                em > 12.0 * br.tile_sd.max(1e-12) && c4 < frac * em
            };
            let hi_snr_ok = a < 0.86 || snr_hi >= 9.0 + 38.0 * (a - 0.86);
            let lo_snr_ok = if guard_no_pdaf && a >= 0.26 {
                // Coarse low-band-only peaks without a high-band crest are prone to >1.5*r_crit
                // false locks on bimodal/DR `!has_pdaf` ROIs; enforce smooth ratio & prominence
                // verification on the balanced/quality wing while keeping rapid low-alpha recall.
                a < 0.94
                    && snr_lo >= 7.2 + 5.0 * a
                    && rat_lo >= 1.21 + 0.12 * a
                    && nb_lo >= 4.6 + 2.6 * a
            } else {
                a < 0.86 || (a < 0.95 && snr_lo >= 11.0 + 45.0 * (a - 0.86))
            };
            let inf_rail_max_a = if guard_no_pdaf { 0.80 } else { 0.88 };

            let was_trim = br.trim_only;
            br.trim_only = false;
            let trim_guard = 3.0 * rc;
            if conf_hi && n >= 3 && hi_snr_ok && (was_trim || !hollow_at(bi)) {
                let ce = center_edge_at(bi);
                br.active = false;
                let fb_opt = br.fallback_z_um.take();
                let z_star = lorentz_peak_um(
                    br.z_pts[bi - 1],
                    br.fv_hi[bi - 1],
                    br.z_pts[bi],
                    br.fv_hi[bi],
                    br.z_pts[bi + 1],
                    br.fv_hi[bi + 1],
                    min_hi,
                )
                .clamp(0.0, opt.z_max_um);
                let z_use = match (was_trim, fb_opt) {
                    (true, Some(fb)) if (z_star - fb).abs() > trim_guard => fb,
                    _ => z_star,
                };
                return BracketOutcome::Lock(ConjBracketLockInfo {
                    z_lock_um: z_use,
                    sig_um: (0.20 * rc).max(0.35 * step_min_um),
                    prom_snr: snr_hi,
                    pk_ratio: rat_hi,
                    nb_snr: nb_hi,
                    center_edge_ratio: ce,
                    n_pts: n.min(255) as u8,
                    is_fg_tile: false,
                    is_lo_band: false,
                    fg_swept: fg_swept_now,
                });
            }
            if conf_inf_rail && a < inf_rail_max_a && !hollow_at(0) {
                let ce = center_edge_at(0);
                br.active = false;
                br.fallback_z_um = None;
                return BracketOutcome::Lock(ConjBracketLockInfo {
                    z_lock_um: 0.25 * step_min_um,
                    sig_um: (0.32 * rc).max(0.5 * step_min_um),
                    prom_snr: snr_hi,
                    pk_ratio: rat_hi,
                    nb_snr: snr_hi * 0.65,
                    center_edge_ratio: ce,
                    n_pts: n.min(255) as u8,
                    is_fg_tile: false,
                    is_lo_band: false,
                    fg_swept: fg_swept_now,
                });
            }
            if conf_lo && n >= 4 && lo_snr_ok && (was_trim || !hollow_at(bi_lo)) {
                let ce = center_edge_at(bi_lo);
                br.active = false;
                let fb_opt = br.fallback_z_um.take();
                let z_star = lorentz_peak_um(
                    br.z_pts[bi_lo - 1],
                    br.fv_lo[bi_lo - 1],
                    br.z_pts[bi_lo],
                    br.fv_lo[bi_lo],
                    br.z_pts[bi_lo + 1],
                    br.fv_lo[bi_lo + 1],
                    min_lo,
                )
                .clamp(0.0, opt.z_max_um);
                let z_use = match (was_trim, fb_opt) {
                    (true, Some(fb)) if (z_star - fb).abs() > trim_guard => fb,
                    _ => z_star,
                };
                return BracketOutcome::Lock(ConjBracketLockInfo {
                    z_lock_um: z_use,
                    sig_um: (0.28 * rc).max(0.45 * step_min_um),
                    prom_snr: snr_lo,
                    pk_ratio: rat_lo,
                    nb_snr: nb_lo,
                    center_edge_ratio: ce,
                    n_pts: n.min(255) as u8,
                    is_fg_tile: false,
                    is_lo_band: true,
                    fg_swept: fg_swept_now,
                });
            }
            if let Some(fb_z) = br.fallback_z_um.take() {
                br.active = false;
                return BracketOutcome::LockFallback { z_fb_um: fb_z };
            }

            // 5. Bidirectional boundary extension (climbing right -> macro; monotone fall -> left).
            if (bi + 2 >= n || fg_rising)
                && snr_hi >= 4.0
                && ev >= -2.5
                && n + 5 <= max_n
                && br.extensions < 4
                && br.end_z_um + 2.8 * rc < opt.z_max_um
            {
                br.end_z_um = (br.end_z_um + 12.4 * rc).min(opt.z_max_um);
                br.extensions = br.extensions.saturating_add(1);
            } else if !br.rewound_left
                && bi == 0
                && br.z_pts[0] > opt.z_over_inf_um + 2.2 * rc
                && snr_hi >= 3.8
                && ev >= -2.5
                && n <= 16
            {
                let prev_left = br.z_pts[0];
                br.clear_samples();
                br.rewound_left = true;
                br.bim_extend = false;
                br.end_z_um = (prev_left + 3.2 * rc)
                    .max(opt.z_over_inf_um + 6.4 * rc)
                    .min(opt.z_max_um);
                return BracketOutcome::RestartLeft {
                    start_z_um: opt.z_over_inf_um,
                };
            } else {
                br.active = false;
                return BracketOutcome::Exhausted;
            }
        }

        // Advance one DoF-scaled step monotonically on seated Near flank!
        let step_dof = if br.trim_only {
            1.15
        } else if br.fallback_z_um.is_some() || ev < -1.5 {
            2.05
        } else if a >= 0.72 {
            1.60
        } else {
            1.82
        };
        let step_um = (step_dof * rc).max(2.0 * step_min_um);
        let next_z = (cur_z_um + step_um).min(br.end_z_um);
        let in_mot = allow_in_motion && ev >= -2.5;
        BracketOutcome::Advance {
            next_z_um: next_z,
            step_um,
            in_motion: in_mot,
        }
    }

    /// Executes one multi-rate frame step of an active [`ConjBracketState`].
    pub(super) fn step_conj_bracket_frame(
        &mut self,
        fobs: &AfFrameObs,
        cur_z_um: f64,
        elapsed_ms: f64,
    ) -> FrameAfCommand {
        let a = self.cfg.alpha.clamp(0.0, 1.0);
        let omega = if self.profile.imu().present {
            fobs.gyro_omega_rad_s()
        } else {
            0.0
        };
        let budget_ms = (180.0 + 780.0 * a).min(960.0);
        let max_pps = self.max_slew_sps();
        if omega > 2.2 * GYRO_PAN_GATE_RAD_S || elapsed_ms + 22.0 >= budget_ms {
            let fb = self.conj.as_mut().and_then(|cj| {
                cj.bracket.active = false;
                cj.bracket.fallback_z_um.take()
            });
            if let Some(z_fb) = fb {
                if let Some(ref mut cj) = self.conj {
                    cj.stats.bracket_fallbacks = cj.stats.bracket_fallbacks.saturating_add(1);
                }
                return self.emit_conj_lock(z_fb, max_pps, false, false);
            }
            return FrameAfCommand::Finish(AfStatus::SnapFallback);
        }

        let bmode = self
            .conj
            .as_ref()
            .map_or(SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 0), |c| {
                c.bracket.mode
            });
        match self.eval_conj_bracket_sample(
            &fobs.obs.cdaf,
            fobs.obs.ev,
            cur_z_um,
            self.cfg.levers.eig_flyby_schedule && !self.cfg.low_power,
        ) {
            BracketOutcome::Advance {
                next_z_um,
                step_um,
                in_motion,
            } => {
                let raw_opt = self.inf_pulse + (next_z_um / self.um_per_step).round() as i32;
                let tgt = self.clamp_cmd_pulse(raw_opt.max(self.last_cmd_pulse + 1));
                let cur_m = SensorModeRequest::new(fobs.sensor_mode, fobs.svr);
                let opt_m = (bmode.normalized() != cur_m.normalized()).then_some(bmode);
                if tgt <= self.last_cmd_pulse {
                    if let Some(ref mut cj) = self.conj {
                        cj.bracket.active = false;
                    }
                    return FrameAfCommand::Finish(AfStatus::SnapFallback);
                }
                let t_vd = bmode.period_ms().max(2.5);
                let cruise = if in_motion {
                    let steps = (step_um / self.um_per_step).max(1.0);
                    let want = (steps * 1_000.0 / t_vd).round() as i32;
                    let max_i = i32::from(max_pps).max(1);
                    let floor_sps = (max_i * 15 / 100).clamp(60, 380).min(max_i);
                    want.clamp(floor_sps, max_i) as u16
                } else {
                    max_pps
                };
                self.slew_count = self.slew_count.saturating_add(1);
                FrameAfCommand::MoveTo {
                    target_pulse: tgt,
                    max_pps: cruise,
                    flyby: true,
                    in_motion_read: in_motion && opt_m.is_none(),
                    mode_req: opt_m,
                }
            }
            BracketOutcome::RestartLeft { start_z_um } => {
                let (via, tgt) = self.plan_seated_near_z(start_z_um);
                let cur_m = SensorModeRequest::new(fobs.sensor_mode, fobs.svr);
                let opt_m = (bmode.normalized() != cur_m.normalized()).then_some(bmode);
                self.slew_count = self.slew_count.saturating_add(1);
                self.emit_frame_move(via, tgt, max_pps, false, opt_m)
            }
            BracketOutcome::Lock(info) => {
                if let Some(ref mut cj) = self.conj {
                    cj.channels
                        .set_cdaf_peak(info.z_lock_um, info.sig_um, info.prom_snr);
                    cj.last_bracket_lock = Some(info);
                    cj.stats.bracket_locks = cj.stats.bracket_locks.saturating_add(1);
                    if info.is_fg_tile {
                        cj.stats.bracket_fg_locks = cj.stats.bracket_fg_locks.saturating_add(1);
                    }
                    if info.is_lo_band {
                        cj.stats.bracket_lo_locks = cj.stats.bracket_lo_locks.saturating_add(1);
                    }
                }
                self.emit_conj_lock(info.z_lock_um, max_pps, false, false)
            }
            BracketOutcome::LockFallback { z_fb_um } => {
                if let Some(ref mut cj) = self.conj {
                    cj.stats.bracket_fallbacks = cj.stats.bracket_fallbacks.saturating_add(1);
                }
                self.emit_conj_lock(z_fb_um, max_pps, false, false)
            }
            BracketOutcome::Exhausted => {
                // Fall back to a verified tight SP channel posterior if present (e.g. EV -2/-4).
                let sp_fb = self.conj.as_ref().and_then(|cj| {
                    if a < 0.88
                        && cj.mode == ConjBracketMode::Full
                        && cj.channels.sp.post_s1_poses >= 1
                        && cj.channels.sp.prec > 0.0
                    {
                        let zp = cj.channels.sp_zp_sigma_um;
                        let sig = (1.0 / cj.channels.sp.prec + zp * zp).sqrt();
                        let cap = cj.sched.sp_sig_cap_um(a, self.r_crit_um);
                        let p_fl = student_t4_two_sided_tail(self.r_fl_um / sig);
                        if sig <= cap && p_fl <= cj.sched.p_fl_max(a) {
                            return Some(cj.channels.sp.wmu / cj.channels.sp.prec);
                        }
                    }
                    None
                });
                if let Some(z_sp) = sp_fb {
                    return self.emit_conj_lock(z_sp, max_pps, false, false);
                }
                FrameAfCommand::Finish(AfStatus::SnapFallback)
            }
        }
    }

    /// Zero-ML [`ConjBracketMode::Endgame`] hook called from `decide_frame_command`
    /// on non-PDAF / horizontal-blind CDAF entry and optional bimodal-FG / precision trim.
    pub(super) fn try_endgame_bracket_on_cdaf(
        &mut self,
        fobs: &AfFrameObs,
        horiz_blind: bool,
    ) -> Option<FrameAfCommand> {
        let mode = self.conj_bracket_mode();
        if mode != ConjBracketMode::Endgame {
            return None;
        }
        let a = self.cfg.alpha.clamp(0.0, 1.0);
        let ev = fobs.obs.ev;
        if !(self.roi_no_pdaf || horiz_blind) || self.phase_hits > 0 {
            return None;
        }
        // Fail fast on dark outer-37% at ultra-rapid alpha (preserves fast p50 & 0% FL).
        if ev < -2.5 || (ev < -0.5 && a < 0.25) || a < 0.08 {
            return None;
        }
        let opt = self.bracket_optics();
        let (ctr, sig) = if let Some((z_g, b_g)) = self.afqw.as_ref().and_then(|s| s.neural_guide) {
            if b_g <= 10.0 * opt.r_crit_um {
                (z_g, b_g.min(7.5 * opt.r_crit_um))
            } else {
                (0.55 * opt.z_fg_sweep_um, 0.44 * opt.z_fg_sweep_um)
            }
        } else {
            (0.55 * opt.z_fg_sweep_um, 0.44 * opt.z_fg_sweep_um)
        };
        Some(self.start_conj_bracket_frame(fobs, ctr, sig, false, None))
    }

    /// Observable multi-plane defocus-occlusion check on a candidate background PDAF lock.
    fn should_run_bimodal_fg_check(
        &self,
        fobs: &AfFrameObs,
        map_z_um: f64,
        rem_move_um: f64,
        elapsed_ms: f64,
    ) -> Option<(f64, f64)> {
        let cj = self.conj.as_ref()?;
        if !cj.sched.enable_bimodal_fg_check || cj.bracket.fg_checked {
            return None;
        }
        let a = self.cfg.alpha.clamp(0.0, 1.0);
        let ev = fobs.obs.ev;
        if a < 0.34 || ev < -1.2 || elapsed_ms + 75.0 >= (220.0 + 700.0 * a).min(920.0) {
            return None;
        }
        let opt = self.bracket_optics();
        let rc = opt.r_crit_um;
        if map_z_um < opt.z_bg_min_um || map_z_um > opt.z_bg_max_um {
            return None;
        }
        let d = fobs.obs.cdaf.detail.as_ref()?;
        let sd_t = (3.0 * d.noise_sd_hi_est).max(1e-9);
        let mut vals = [0.0_f64; MAX_ZONE_TILES];
        let mut tmax = 0.0_f64;
        for (t, slot) in vals.iter_mut().enumerate() {
            if d.tile_clipped_frac[t] < 0.35 {
                let v = (d.tile_fv_hi[t] - d.tile_noise_floor[t]).max(0.0);
                *slot = v;
                tmax = tmax.max(v);
            }
        }
        if tmax < 14.0 * sd_t {
            return None;
        }
        let n_sh = (0..MAX_ZONE_TILES)
            .filter(|&t| d.tile_clipped_frac[t] < 0.35 && vals[t] >= 0.32 * tmax)
            .count();
        let sc = &cj.channels.scene;
        let sc_bim = sc.has_scene && sc.p_bimodal >= 0.42 && sc.z_fg_um >= map_z_um + 1.5 * rc;
        let sp_mix =
            cj.channels.sp.last_sig_um >= 1.20 * rc && rem_move_um <= 1.5 * rc && ev >= -0.5;
        let (ratio_cap, min_bl) = if sc_bim || sp_mix {
            (0.24, 1)
        } else {
            (0.10, 2)
        };
        let n_bl = [1usize, 3, 4, 5, 7]
            .iter()
            .filter(|&&t| d.tile_clipped_frac[t] < 0.35 && vals[t] <= ratio_cap * tmax)
            .count();
        if n_sh >= 3 && n_bl >= min_bl && (sc_bim || sp_mix || (a >= 0.48 && ev >= 1.5)) {
            let lo = (map_z_um + 1.4 * rc).max(3.6 * rc);
            let hi = if sc.has_scene {
                (sc.z_fg_um + 5.5 * rc)
                    .max(opt.z_fg_sweep_um)
                    .min(opt.z_fg_sweep_um + 4.0 * rc)
            } else {
                opt.z_fg_sweep_um
            }
            .min(opt.z_max_um);
            if hi > lo + 4.0 * rc {
                let mid = 0.5 * (lo + hi);
                let sig_w = (0.5 * (hi - lo) / 1.9).clamp(2.8 * rc, 7.8 * rc);
                return Some((mid, sig_w));
            }
        }
        None
    }

    /// Single-rate [`AfController`] hook for [`ConjBracketMode::Endgame`] / `Full`
    /// on pure-CDAF cameras (`PhaseDetectSpec::None`), `outer_37` non-PDAF ROIs, and
    /// 1D-phase-blind horizontal textures across all 8 camera profiles.
    pub(super) fn try_conj_bracket_single_rate(
        &mut self,
        obs: &AfObservation,
        cur_z_um: f64,
        pex_valid: bool,
        cam_budget_ms: f64,
    ) -> Option<AfCommand> {
        let mode = self.conj_bracket_mode();
        if !mode.is_enabled() {
            return None;
        }
        let max_pps = self.max_slew_sps();
        let active = self.conj.as_ref().is_some_and(|c| c.bracket.active);
        if active {
            if obs.timestamp_ms + 1.5 * obs.frame_dt_ms >= cam_budget_ms {
                let fb = self.conj.as_mut().and_then(|cj| {
                    cj.bracket.active = false;
                    cj.bracket.fallback_z_um.take()
                });
                if let Some(z_fb) = fb {
                    let (via, tgt) = self.plan_seated_near_z(z_fb);
                    if via.is_none() && tgt == self.last_cmd_pulse {
                        return Some(AfCommand::Finish(AfStatus::Locked));
                    }
                    return Some(AfCommand::MoveAndFinish {
                        via_pulse: via,
                        target_pulse: tgt,
                        max_pps,
                        status: AfStatus::Locked,
                    });
                }
                return Some(AfCommand::Finish(AfStatus::SnapFallback));
            }
            return Some(
                match self.eval_conj_bracket_sample(&obs.cdaf, obs.ev, cur_z_um, false) {
                    BracketOutcome::Advance { next_z_um, .. } => {
                        let raw = self.inf_pulse + (next_z_um / self.um_per_step).round() as i32;
                        let tgt = self.clamp_cmd_pulse(raw.max(self.last_cmd_pulse + 1));
                        if tgt <= self.last_cmd_pulse {
                            if let Some(ref mut cj) = self.conj {
                                cj.bracket.active = false;
                            }
                            AfCommand::Finish(AfStatus::SnapFallback)
                        } else {
                            self.slew_count = self.slew_count.saturating_add(1);
                            AfCommand::MoveTo {
                                target_pulse: tgt,
                                max_pps,
                                flyby: true,
                            }
                        }
                    }
                    BracketOutcome::RestartLeft { start_z_um } => {
                        let (via, tgt) = self.plan_seated_near_z(start_z_um);
                        self.slew_count = self.slew_count.saturating_add(1);
                        self.emit_conj_single_move(via, tgt, max_pps, false)
                    }
                    BracketOutcome::Lock(info) => {
                        if let Some(ref mut cj) = self.conj {
                            cj.channels
                                .set_cdaf_peak(info.z_lock_um, info.sig_um, info.prom_snr);
                            cj.last_bracket_lock = Some(info);
                            cj.stats.bracket_locks = cj.stats.bracket_locks.saturating_add(1);
                            if info.is_fg_tile {
                                cj.stats.bracket_fg_locks =
                                    cj.stats.bracket_fg_locks.saturating_add(1);
                            }
                            if info.is_lo_band {
                                cj.stats.bracket_lo_locks =
                                    cj.stats.bracket_lo_locks.saturating_add(1);
                            }
                        }
                        let (via, tgt) = self.plan_seated_near_z(info.z_lock_um);
                        if via.is_none() && tgt == self.last_cmd_pulse {
                            AfCommand::Finish(AfStatus::Locked)
                        } else {
                            AfCommand::MoveAndFinish {
                                via_pulse: via,
                                target_pulse: tgt,
                                max_pps,
                                status: AfStatus::Locked,
                            }
                        }
                    }
                    BracketOutcome::LockFallback { z_fb_um } => {
                        let (via, tgt) = self.plan_seated_near_z(z_fb_um);
                        if via.is_none() && tgt == self.last_cmd_pulse {
                            AfCommand::Finish(AfStatus::Locked)
                        } else {
                            AfCommand::MoveAndFinish {
                                via_pulse: via,
                                target_pulse: tgt,
                                max_pps,
                                status: AfStatus::Locked,
                            }
                        }
                    }
                    BracketOutcome::Exhausted => AfCommand::Finish(AfStatus::SnapFallback),
                },
            );
        }

        // Only enter single-rate bracket when phase is genuinely absent and frame rate is fast
        // enough to complete a localized Near-flank sweep inside the episode budget.
        let a = self.cfg.alpha.clamp(0.0, 1.0);
        if pex_valid
            || self.phase_hits > 0
            || !self.roi_no_pdaf
            || obs.ev < -2.0
            || a < 0.15
            || self.cdaf_len == 0
            || self.cdaf_len > 5
        {
            return None;
        }
        // Only activate on single-rate streams when a compact 14-step sweep fits in budget
        // and either a neural guide localized focus or stroke <= 28 DoF.
        let opt = self.bracket_optics();
        let rc = opt.r_crit_um;
        let guide = self.afqw.as_ref().and_then(|s| s.neural_guide);
        let s_post = self.posterior_summary();
        let (ctr, sig) = if let Some((z_g, b_g)) = guide {
            if b_g > 9.0 * rc {
                return None;
            }
            (z_g, b_g.clamp(2.8 * rc, 6.5 * rc))
        } else if self.cdaf_len >= 2
            && self.cdaf_len <= 5
            && s_post.local_sigma_um.is_finite()
            && s_post.local_sigma_um > 0.72 * rc
            && s_post.local_sigma_um <= 6.5 * rc
            && obs.frame_dt_ms <= 22.0
        {
            (
                s_post.map_um,
                s_post.local_sigma_um.clamp(2.4 * rc, 5.5 * rc),
            )
        } else if self.cdaf_len == 1 && obs.frame_dt_ms <= 18.0 && opt.z_fg_sweep_um <= 52.0 * rc {
            (0.55 * opt.z_fg_sweep_um, 0.44 * opt.z_fg_sweep_um)
        } else {
            return None;
        };
        let half = ((1.45 + 0.95 * a) * sig).clamp(4.0 * rc, 15.0 * rc);
        let est_steps = (2.0 * half / (1.8 * rc).max(2.0 * self.um_per_step)).ceil();
        if obs.timestamp_ms + (est_steps + 2.0) * obs.frame_dt_ms >= cam_budget_ms {
            return None;
        }
        let start_z = if (guide.is_some() || self.cdaf_len >= 2) && ctr >= 5.5 * rc {
            (ctr - half).max(opt.z_over_inf_um)
        } else {
            opt.z_over_inf_um
        };
        let end_z = (ctr + half).max(start_z + 7.5 * rc).min(opt.z_max_um);
        if let Some(ref mut cj) = self.conj {
            cj.bracket = ConjBracketState {
                active: true,
                end_z_um: end_z,
                ..ConjBracketState::EMPTY
            };
            cj.stats.bracket_entries = cj.stats.bracket_entries.saturating_add(1);
        }
        let (via, tgt) = self.plan_seated_near_z(start_z);
        if via.is_none() && tgt == self.last_cmd_pulse {
            return Some(AfCommand::Capture { frames: 1 });
        }
        self.slew_count = self.slew_count.saturating_add(1);
        Some(self.emit_conj_single_move(via, tgt, max_pps, false))
    }

    fn emit_conj_single_move(
        &mut self,
        via: Option<i32>,
        tgt: i32,
        max_pps: u16,
        flyby: bool,
    ) -> AfCommand {
        let tgt = self.clamp_cmd_pulse(tgt);
        if let Some(vp) = via {
            let v = self.clamp_cmd_pulse(vp);
            if v != self.last_cmd_pulse && v != tgt {
                let d = if v > self.last_cmd_pulse {
                    MotorDir::Near
                } else {
                    MotorDir::Far
                };
                self.sync_pose(v, d);
                return AfCommand::MoveVia {
                    via_pulse: v,
                    target_pulse: tgt,
                    max_pps,
                };
            }
        }
        AfCommand::MoveTo {
            target_pulse: tgt,
            max_pps,
            flyby,
        }
    }

    /// Assimilates one multi-rate frame into [`ConjRuntime`] in [`ConjBracketMode::Full`]
    /// with strict per-channel non-double-counting (either staged neural `SP` OR classical
    /// phase updates `SpChannel`, never both; `DfD` updates only `DfdChannel`; `Scene`
    /// updates only zero-lock-authority `SceneChannel`), and emits the optimal
    /// `alpha`-scheduled [`FrameAfCommand`].
    /// Pre-assimilates staged `Scene` / `SP` / `DfD` observations for `fobs` in
    /// [`ConjBracketMode::Full`] so an external on-policy `PolicyNetS8` sees the
    /// freshly updated [`Self::belief_snapshot`] before [`Self::stage_conj_policy`]
    /// and `on_s1`/`step`. Returns `true` when `PolicyNetS8` should be queried
    /// (`false` during pure CDAF bracket frames or pan-flushed pre-S1 frames).
    /// Idempotent per frame: the subsequent `on_s1`/`step` never re-assimilates.
    pub fn prepare_conj_step(&mut self, fobs: &AfFrameObs, at_s1: bool) -> bool {
        if self.conj_bracket_mode() != ConjBracketMode::Full || self.conj_bracket_active() {
            return false;
        }
        self.sync_pose(fobs.obs.commanded_pulse, fobs.obs.motor_dir);
        let pan_abort = self.assimilate_conj_full_frame(fobs, at_s1);
        if let Some(ref mut cj) = self.conj {
            cj.pre_assimilated = true;
            cj.pre_pan_abort = pan_abort;
        }
        !pan_abort
    }

    fn assimilate_conj_full_frame(&mut self, fobs: &AfFrameObs, at_s1: bool) -> bool {
        self.sync_pose(fobs.obs.commanded_pulse, fobs.obs.motor_dir);
        let cur_z = self.opt_z_um();
        let omega = if self.profile.imu().present {
            fobs.gyro_omega_rad_s()
        } else {
            0.0
        };
        let ev = fobs.obs.ev;
        let has_pd_hw = self.profile.phase_detect().is_present();
        let in_pdaf = has_pd_hw && fobs.obs.pdaf_zones.iter().any(|z| z.in_pdaf_region);
        if fobs.pdaf_enabled && !fobs.obs.pdaf_zones.is_empty() {
            self.roi_no_pdaf = !in_pdaf;
        }

        // Update sliding-window `K <= 8` dark-stack continuity & detect pan / silent scene jump!
        let sig_cfg = self
            .afqw
            .as_ref()
            .map_or_else(AfqwFusionConfig::balanced, |s| s.cfg);
        let rep_k = fobs.zaf_raw.as_ref().map_or_else(
            || {
                fobs.zaf_profile
                    .as_ref()
                    .map_or(1, |p| (p.stacked_slots & 0x0f).max(1))
            },
            |r| r.stack_n.max(1),
        );
        let mode_tag = ((fobs.sensor_mode as u16) << 8) | u16::from(fobs.svr);
        let mut usable_k = 1u8;
        if let Some(ref mut cj) = self.conj {
            let staged_sig = cj.staged_sig.take();
            let (uk, mut flush_reason) = cj.dark_stack.observe(
                &DarkStackObs {
                    cmd_pulse: fobs.obs.commanded_pulse,
                    is_near_dir: matches!(fobs.obs.motor_dir, MotorDir::Near),
                    mode_tag,
                    gyro_omega_rad_s: omega,
                    pan_gate_rad_s: GYRO_PAN_GATE_RAD_S,
                    ev,
                    mean_luma: fobs.obs.cdaf.luma,
                    reported_stack_k: rep_k,
                    scene_sig: staged_sig,
                },
                &sig_cfg,
            );
            usable_k = uk;
            // Also check staged signature against stored pre-S1 SceneChannel signature!
            if flush_reason.is_none() {
                if let (Some(ps), Some(cs)) = (cj.channels.scene.scene_sig, staged_sig) {
                    if ps.is_scene_jump(&cs, &sig_cfg) {
                        cj.dark_stack
                            .flush(DarkStackFlushReason::SceneSignatureJump);
                        flush_reason = Some(DarkStackFlushReason::SceneSignatureJump);
                    }
                }
            }
            if matches!(
                flush_reason,
                Some(
                    DarkStackFlushReason::GyroPan
                        | DarkStackFlushReason::ExposureJump
                        | DarkStackFlushReason::LumaJump
                        | DarkStackFlushReason::SceneSignatureJump
                )
            ) {
                if at_s1 {
                    cj.channels.flush_on_discontinuity();
                    cj.has_pre_s1_dfd = false;
                    cj.prev_cdaf_pose = None;
                    cj.dfd_ambiguous = false;
                    cj.cdaf_rise_confirmed = false;
                } else {
                    cj.channels.clear_scene();
                    cj.prev_cdaf_pose = None;
                    cj.cdaf_rise_confirmed = false;
                }
            }
            cj.sync_channel_stats();
        }

        // Pre-S1 cached frame invalidated by whip-pan: discard in-flight frame & read clean post-S1 VD.
        let pan_now = self.cfg.levers.motion_imu_update && omega > GYRO_PAN_GATE_RAD_S;
        if at_s1 && fobs.is_pre_s1_cached && pan_now {
            if let Some(ref mut cj) = self.conj {
                cj.staged_sp = None;
                cj.staged_dfd = None;
                cj.staged_scene = None;
                cj.staged_policy = None;
            }
            return true;
        }

        // Record observable CDAF SNR (no posterior double-fusion with DfD/SP).
        let fg9 = self
            .conj
            .as_ref()
            .map_or([1.0; CONJ_FG_TILES], |c| c.channels.fg9());
        let (fv_hi, sd_hi, _, _, _, _, _) = extract_observable_cdaf(&fobs.obs.cdaf, &fg9);
        let cur_cdaf_snr = if sd_hi > 0.0 { fv_hi / sd_hi } else { 0.0 };

        // Advance per-frame sequence and ingest at most ONE update per channel!
        let flank = self.seated_flank;
        let lash_sig = if flank > 0 {
            0.0
        } else {
            self.pose_lash_sigma_um()
        };
        let um = self.um_per_step;
        let rc = self.r_crit_um;
        let cmd_p = fobs.obs.commanded_pulse;

        let (had_neural_sp, neural_sp_on) = self.conj.as_mut().map_or((false, false), |cj| {
            cj.last_bracket_lock = None;
            cj.best_cdaf_snr = cj.best_cdaf_snr.max(cur_cdaf_snr);
            // Observable frame-to-frame CDAF high-band gradient along actuator displacement.
            let mut dfv_snr = 0.0_f64;
            let mut dz_step = 0.0_f64;
            if let Some((pz, pfv, psd)) = cj.prev_cdaf_pose {
                let d = cur_z - pz;
                if d.abs() >= 0.8 * rc {
                    dz_step = d;
                    dfv_snr = (fv_hi - pfv) / sd_hi.max(psd).max(1e-12);
                    if dfv_snr >= 2.6 && cur_cdaf_snr >= 5.5 {
                        cj.cdaf_rise_confirmed = true;
                    } else if dfv_snr <= -2.2 {
                        cj.cdaf_rise_confirmed = false;
                    }
                }
            }
            if !pan_now && sd_hi.is_finite() && sd_hi > 0.0 && fv_hi.is_finite() {
                cj.prev_cdaf_pose = Some((cur_z, fv_hi, sd_hi));
            }
            cj.frame_seq = cj.frame_seq.wrapping_add(1);
            let seq = cj.frame_seq;
            if let Some(sc_obs) = cj.staged_scene.take() {
                let _ = cj.channels.set_scene(&sc_obs);
            }
            let mut did_sp = false;
            if let Some(mut sp_obs) = cj.staged_sp.take() {
                did_sp = true;
                sp_obs.stack_k = sp_obs.stack_k.min(usable_k.max(1));
                if in_pdaf && !pan_now {
                    let _ = cj.channels.update_sp(
                        &sp_obs,
                        &SpPoseCtx {
                            frame_seq: seq,
                            cur_z_um: cur_z,
                            cmd_pulse: cmd_p,
                            seated_flank: flank,
                            lash_sigma_um: lash_sig,
                            um_per_step: um,
                            r_crit_um: rc,
                            min_valid: 0.28,
                            max_alias: 0.72,
                            is_post_s1: true,
                        },
                    );
                }
            }
            if let Some(mut dfd_obs) = cj.staged_dfd.take() {
                if !pan_now {
                    // Camera-agnostic `!has_pdaf` / `last_sp == None` D2-U ambiguity & near-bias guard:
                    // uses strictly runtime-observable CDAF contrast gradient, head validity, and
                    // bimodal scene disagreement (zero ground truth, zero camera-specific constants).
                    let guard_np = cj.sched.no_pdaf_guard && cj.channels.sp_obs_count() == 0;
                    if guard_np && dfd_obs.is_valid() {
                        let sign_contra = dz_step.abs() >= 1.2 * rc
                            && dfv_snr <= -2.0
                            && dfd_obs.defocus_um * dz_step.signum() > 1.5 * rc;
                        let d2_near_unconf = !dfd_obs.is_3frame
                            && (dfd_obs.p_valid < 0.56
                                || (dfd_obs.defocus_um > 2.2 * rc && dfv_snr < 2.0));
                        let bim_disagree = !dfd_obs.is_3frame
                            && cj.channels.scene.has_scene
                            && cj.channels.scene.p_bimodal >= 0.42
                            && (cur_z + dfd_obs.defocus_um - cj.channels.scene.z_fg_um).abs()
                                > 6.0 * rc;
                        if sign_contra || d2_near_unconf || bim_disagree {
                            let mult = if sign_contra { 2.25 } else { 1.65 };
                            dfd_obs.sigma_um = (dfd_obs.sigma_um * mult).min(27.5 * rc);
                            cj.dfd_ambiguous = true;
                            cj.stats.dfd_ambiguity_guards =
                                cj.stats.dfd_ambiguity_guards.saturating_add(1);
                        } else if dfd_obs.is_3frame
                            && dfd_obs.p_valid >= 0.66
                            && !sign_contra
                            && (ev < -2.2 || cj.cdaf_rise_confirmed)
                        {
                            cj.dfd_ambiguous = false;
                        }
                    }
                    let _ = cj.channels.update_dfd(
                        &dfd_obs,
                        &DfdPoseCtx {
                            frame_seq: seq,
                            cur_z_um: cur_z,
                            seated_flank: flank,
                            lash_sigma_um: lash_sig,
                            min_valid: if guard_np { 0.38 } else { 0.30 },
                            max_sigma_um: 28.0 * rc,
                            is_post_s1: true,
                        },
                    );
                }
            }
            cj.sync_channel_stats();
            (did_sp, cj.neural_sp_active)
        });

        // Zero-ML classical phase fallback ONLY when neural SP is NOT active on this arm
        // (guaranteed zero classical + neural phase double-counting!).
        if !had_neural_sp && !neural_sp_on && in_pdaf && fobs.pdaf_enabled && !pan_now {
            let k_pd = self
                .profile
                .phase_detect()
                .phase_slope_um_per_px(fobs.af_aperture_f)
                .unwrap_or(24.81)
                .max(2.0);
            let pex: PhaseExtract = self.extract_frame_phase(fobs, cur_z, k_pd);
            if pex.valid {
                let p_val = ((pex.snr - 1.8) / 5.5).clamp(0.32, 0.96);
                let p_al = if pex.periodic_alias {
                    pex.sec_peak_ratio.clamp(0.56, 0.95)
                } else {
                    (0.5 * pex.sec_peak_ratio).clamp(0.0, 0.48)
                };
                let p_bim = if pex.bimodal_fg_bg || pex.ambiguous_layer {
                    0.65
                } else {
                    0.0
                };
                let c_obs = ConjSpObs {
                    defocus_um: pex.defocus_um,
                    sigma_um: pex.sigma_um.max(0.25 * rc),
                    gain_cue: None,
                    p_valid: p_val,
                    p_alias: p_al,
                    p_bimodal: p_bim,
                    stack_k: usable_k.clamp(1, MAX_DARK_STACK_K),
                    f7_cue: None,
                    in_pdaf_region: true,
                };
                if let Some(ref mut cj) = self.conj {
                    let seq = cj.frame_seq;
                    let _ = cj.channels.update_sp(
                        &c_obs,
                        &SpPoseCtx {
                            frame_seq: seq,
                            cur_z_um: cur_z,
                            cmd_pulse: cmd_p,
                            seated_flank: flank,
                            lash_sigma_um: lash_sig,
                            um_per_step: um,
                            r_crit_um: rc,
                            min_valid: 0.30,
                            max_alias: 0.85,
                            is_post_s1: true,
                        },
                    );
                    cj.sync_channel_stats();
                }
            }
        }

        // Sync `self.phase_hits` & `self.sub_mean_um` / `self.sub_prec` for read-only
        // `belief_snapshot()` observability (never re-fused!).
        if let Some(post) = self.conj_posterior() {
            let sp_n = self
                .conj
                .as_ref()
                .map_or(0, |c| c.channels.sp_post_s1_poses());
            self.phase_hits = sp_n.min(255) as u8;
            let use_sig = if post.sensor_sigma_um.is_finite() {
                post.sensor_sigma_um
            } else {
                post.total_sigma_um
            };
            if use_sig.is_finite() && use_sig > 0.0 {
                self.sub_mean_um = post.map_z_um;
                self.sub_prec = 1.0 / (use_sig * use_sig);
            }
        }
        false
    }

    pub(super) fn step_conj_full_frame(
        &mut self,
        fobs: &AfFrameObs,
        at_s1: bool,
    ) -> FrameAfCommand {
        self.sync_pose(fobs.obs.commanded_pulse, fobs.obs.motor_dir);
        let cur_z = self.opt_z_um();
        let elapsed = if at_s1 {
            0.0
        } else {
            fobs.obs.timestamp_ms.max(0.0)
        };
        if self.conj_bracket_active() {
            return self.step_conj_bracket_frame(fobs, cur_z, elapsed);
        }
        let was_pre = self.conj.as_mut().and_then(|cj| {
            if cj.pre_assimilated {
                cj.pre_assimilated = false;
                let pa = cj.pre_pan_abort;
                cj.pre_pan_abort = false;
                Some(pa)
            } else {
                None
            }
        });
        let pan_abort = was_pre.unwrap_or_else(|| self.assimilate_conj_full_frame(fobs, at_s1));
        let in_pdaf = self.profile.phase_detect().is_present()
            && fobs.obs.pdaf_zones.iter().any(|z| z.in_pdaf_region);
        let ev = fobs.obs.ev;
        if pan_abort {
            let mreq = if in_pdaf {
                self.select_conj_pdaf_mode(ev, 0.0)
            } else {
                self.select_conj_dfd_mode(ev, false)
            };
            let opt_m = (mreq != fobs.active_mode()).then_some(mreq);
            return FrameAfCommand::WaitFrames {
                mode_req: opt_m,
                coadd_frames: 1,
                discard_inflight: true,
            };
        }
        let omega = if self.profile.imu().present {
            fobs.gyro_omega_rad_s()
        } else {
            0.0
        };
        let rc = self.r_crit_um;
        let rf = self.r_fl_um;
        self.decide_conj_full_command(
            fobs,
            ConjFrameCtx {
                cur_z,
                ev,
                elapsed,
                omega,
                in_pdaf,
                rc,
                rf,
            },
        )
    }

    /// Monotone `alpha`-scheduled speed-to-guarded closed-loop decision rule over
    /// [`SeparateBeliefChannels`], [`DarkStackWindow`], [`ConjBracketState`], and
    /// optional OOF-calibrated `PolicyNetS8` hint.
    fn decide_conj_full_command(
        &mut self,
        fobs: &AfFrameObs,
        fctx: ConjFrameCtx,
    ) -> FrameAfCommand {
        let ConjFrameCtx {
            cur_z,
            ev,
            elapsed,
            omega,
            in_pdaf,
            rc,
            rf,
        } = fctx;
        let a = self.cfg.alpha.clamp(0.0, 1.0);
        let max_pps = self.max_slew_sps();
        let pan_now = self.cfg.levers.motion_imu_update && omega > GYRO_PAN_GATE_RAD_S;

        let Some((sched, post_opt, pol_opt, best_snr, use_dfd, sp_snap, dfd_snap, sc_snap)) =
            self.conj.as_mut().map(|cj| {
                let pol = cj.staged_policy.take();
                let post = cj.channels.posterior(rc, rf);
                let sp_s = (
                    cj.channels.sp.post_s1_poses,
                    cj.channels.sp.last_dz_um,
                    cj.channels.sp.last_sig_um,
                    cj.channels.sp.last_valid,
                    cj.channels.sp.last_alias,
                    cj.channels.sp.min_sig_um,
                    cj.channels.sp.f7_disagree,
                    cj.sp_moves,
                );
                let dfd_s = (
                    cj.channels.dfd.n_d2,
                    cj.channels.dfd.n_d3,
                    cj.channels.dfd.post_s1_obs,
                    cj.channels.dfd.last_valid,
                    cj.channels.dfd.min_sig_um,
                    cj.dfd_probes,
                    cj.has_pre_s1_dfd,
                    cj.dfd_ambiguous,
                    cj.cdaf_rise_confirmed,
                );
                let sc_s = (
                    cj.channels.scene.has_scene,
                    cj.channels.scene.z_fg_um,
                    cj.channels.scene.z_bg_um,
                    cj.channels.scene.p_bimodal,
                    cj.channels.scene.conf,
                );
                (
                    cj.sched,
                    post,
                    pol,
                    cj.best_cdaf_snr,
                    cj.neural_dfd_active,
                    sp_s,
                    dfd_s,
                    sc_s,
                )
            })
        else {
            return FrameAfCommand::Finish(AfStatus::SnapFallback);
        };

        let (sp_poses, sp_last_dz, sp_last_sig, sp_valid, sp_alias, sp_min_sig, f7_dis, sp_moves) =
            sp_snap;
        let (
            _n_d2,
            n_d3,
            dfd_post_obs,
            dfd_valid,
            dfd_min_sig,
            dfd_probes,
            has_pre_dfd,
            dfd_ambig,
            cdaf_rise,
        ) = dfd_snap;
        let (has_scene, sc_fg, sc_bg, sc_bim, sc_conf) = sc_snap;

        let p_fl_max = sched.p_fl_max(a);
        let sp_cap = sched.sp_sig_cap_um(a, rc);
        let dfd_cap = sched.dfd_sig_cap_um(a, rc);
        let veto_th = sched.policy_veto_thresh(a);

        // PolicyNetS8 active signals (calibrated `p_fl`, expected refine value, 1-step boost, abort).
        let mut pol_veto = false;
        let mut pol_fast = false;
        let mut pol_want_refine = false;
        let mut pol_want_bracket = false;
        let mut pol_abort = false;
        let p_fl_eff = post_opt.map_or(1.0, |p| p.p_false_lock);
        if let Some((hint, p_brk)) = pol_opt {
            let p_fl_pol = (sched.policy_fl_weight * hint.p_fl_lock).clamp(0.0, 1.0);
            // Smoothly respect converged 2-step sub-DoF physical verification while retaining full
            // veto authority on 1-step locks and at high-precision `alpha >= 0.80`.
            let conv_2step = sp_poses >= 2
                && !f7_dis
                && sp_valid >= 0.50
                && sp_alias <= 0.40
                && sp_last_dz.abs() <= 1.4 * rc
                && post_opt.is_some_and(|p| p.sensor_sigma_um <= 0.95 * rc);
            let pol_disc = if !conv_2step {
                1.0
            } else if a >= 0.88 {
                0.92
            } else if a >= 0.72 {
                0.80
            } else {
                0.65
            };
            let eff_pol = p_fl_pol * pol_disc;
            // Compare calibrated PolicyNetS8 `p_fl_lock` against its own monotone probability
            // schedule `veto_th(alpha)` (never conflating its Platt floor with the parametric
            // Student-t4 tail `p_fl_max(alpha)`).
            pol_veto = a >= 0.16 && eff_pol > veto_th;
            pol_fast = sched.policy_enable_fast_1step
                && !pol_veto
                && (0.08..=0.78).contains(&a)
                && hint.p_hit_lock >= (0.64 + 0.14 * a)
                && eff_pol <= (0.20 - 0.06 * a).min(veto_th * 0.72);
            if post_opt.is_some() {
                // Compare `p_hit_verify` and `p_hit_lock` on the SAME calibrated policy scale
                // and require genuine positive hit improvement (`> 0.05`) before spending a hop.
                let gain_hit = hint.p_hit_verify - hint.p_hit_lock;
                let fl_save = (eff_pol - hint.p_fl_verify).max(0.0);
                let fl_w = 0.25 + 0.90 * a;
                let net_ev =
                    gain_hit + fl_w * fl_save - sched.time_price_per_ms(a) * hint.pred_verify_dt_ms;
                pol_want_refine = (0.22..=0.88).contains(&a)
                    && gain_hit > 0.05
                    && net_ev > sched.policy_refine_margin.max(0.06);
            }
            pol_want_bracket = a >= 0.25 && ev >= -1.5 && p_brk >= 0.62;
            pol_abort = sched.policy_enable_abort
                && self.step_idx >= 2
                && ev <= -1.5
                && a <= 0.78
                && hint.p_hit_lock < 0.07
                && hint.p_hit_verify < 0.11
                && best_snr < 3.6;
        }

        // 1. Adaptive tail-latency ceiling & PolicyNetS8 hopeless-dark early abort.
        let max_ms = sched.max_episode_ms(a);
        if pol_abort || (self.step_idx >= 1 && (elapsed >= max_ms || self.step_idx >= 48)) {
            if pol_abort {
                if let Some(ref mut cj) = self.conj {
                    cj.stats.policy_aborts = cj.stats.policy_aborts.saturating_add(1);
                }
            } else if let Some(post) = post_opt {
                if post.n_sensor_obs >= 1
                    && post.sensor_sigma_um <= sp_cap.min(0.90 * rc)
                    && p_fl_eff <= p_fl_max
                {
                    if pol_veto {
                        if let Some(ref mut cj) = self.conj {
                            cj.stats.policy_vetoes = cj.stats.policy_vetoes.saturating_add(1);
                        }
                    } else {
                        return self.emit_conj_lock(post.map_z_um, max_pps, false, false);
                    }
                }
            }
            return FrameAfCommand::Finish(AfStatus::SnapFallback);
        }

        let texture_ok = {
            let best_obs = sp_min_sig.min(dfd_min_sig);
            let max_single = (1.15 + 0.85 * (1.0 - a)) * rc;
            (best_snr >= 3.6 + 2.8 * a && best_obs <= 1.55 * max_single) || best_obs <= max_single
        };

        let emit_flyby_or_seat =
            |this: &mut Self, tgt_z: f64, mode: SensorModeRequest, force_seat: bool| {
                let z = tgt_z.clamp(this.posterior.z_min_um(), this.posterior.z_max_um());
                let same_near = this.seated_flank > 0 && z >= cur_z;
                let seat = force_seat && !same_near && this.lash_nom() > 0;
                let (via, tgt) = if seat {
                    this.plan_seated_near_z(z)
                } else {
                    this.plan_move_to_z(z, false)
                };
                let cur_m = SensorModeRequest::new(fobs.sensor_mode, fobs.svr);
                let opt_m = (mode.normalized() != cur_m.normalized()).then_some(mode);
                if via.is_none() && tgt == this.last_cmd_pulse {
                    return FrameAfCommand::WaitFrames {
                        mode_req: opt_m,
                        coadd_frames: 1,
                        discard_inflight: false,
                    };
                }
                if let Some(ref mut cj) = this.conj {
                    cj.dark_stack.flush(DarkStackFlushReason::LensMoved);
                    cj.sync_channel_stats();
                }
                this.slew_count = this.slew_count.saturating_add(1);
                let in_motion = via.is_none() && ev > -1.2;
                this.emit_frame_move(via, tgt, max_pps, in_motion, opt_m)
            };

        // 2. Branch A: In-PDAF ROI (`central_63` / full-frame DualPixel / QuadPd).
        if in_pdaf {
            if let Some(post) = post_opt {
                // Choose same-flank target when converged (`sp_poses >= 2`) so opposite-flank
                // unit backlash cancels identically to `0.000 µm`.
                let target_z = if sp_poses >= 2 && self.seated_flank != 0 {
                    self.conj
                        .as_ref()
                        .and_then(|c| c.channels.same_flank_sp_target_um(self.seated_flank))
                        .unwrap_or(post.map_z_um)
                } else {
                    post.map_z_um
                };
                let target_dz = target_z - cur_z;
                let dz_abs = target_dz.abs();
                let on_near = self.seated_flank > 0 || self.lash_nom() == 0;
                let same_flank = on_near || (self.seated_flank < 0 && target_z <= cur_z + 0.1 * rc);
                let occ = FrameOcclusionCues::from_frame(
                    fobs,
                    target_dz,
                    rc,
                    self.profile.phase_detect().has_vertical_disparity(),
                );
                let occ_ok = occ.allows_phase_lock(a, target_dz, rc);

                // On 1D-horizontal PDAF viewing pure horizontal stripes in bright/mid EV,
                // hand off directly to vertical CDAF bracket (100x higher Fisher information).
                if occ.pure_horiz_1d && ev >= -1.2 && (0.18..0.90).contains(&a) {
                    let b_sig = post.total_sigma_um.clamp(3.0 * rc, 7.5 * rc);
                    return self.start_conj_bracket_frame(fobs, post.map_z_um, b_sig, false, None);
                }

                // 2a. Stationary sliding-window `K <= 8` dark-stack phase reuse (bills ONLY
                //     unelapsed `k_add` frames via `WaitFrames`, zero motor cost, zero mode flush!).
                if !pan_now && fobs.pdaf_enabled && (post.has_sp || self.step_idx == 0) {
                    let near_tgt = dz_abs <= 3.0 * rc
                        || (self.step_idx == 0
                            && post.sensor_sigma_um > 2.2 * rc
                            && post.sensor_sigma_um < 18.0 * rc);
                    let k_add = self.conj.as_mut().map_or(0, |cj| {
                        let k = cj.dark_stack.recommend_wait_frames(
                            ev,
                            a,
                            post.sensor_sigma_um,
                            sp_cap,
                            near_tgt,
                        );
                        if k > 0 {
                            cj.sync_channel_stats();
                        }
                        k
                    });
                    if k_add > 0 {
                        let opt_m = if fobs.sensor_mode == SensorReadoutMode::Sm9Lv60 {
                            None
                        } else {
                            let m = self.select_conj_pdaf_mode(ev, omega);
                            (m != fobs.active_mode()).then_some(m)
                        };
                        return FrameAfCommand::WaitFrames {
                            mode_req: opt_m,
                            coadd_frames: if opt_m.is_some() { 1 } else { k_add },
                            discard_inflight: false,
                        };
                    }
                }

                // Multi-plane foreground-over-background trap guard.
                let scene_bg_trap = has_scene
                    && ((sc_conf >= 0.62
                        && sc_bim >= 0.68
                        && (sc_fg - sc_bg) >= 9.5 * rc
                        && (target_z - sc_bg).abs() <= 1.6 * rc
                        && (sc_fg - target_z) >= 8.5 * rc)
                        || (a >= 0.90
                            && sc_conf >= 0.65
                            && sc_bim >= 0.42
                            && (sc_fg - target_z) >= 3.2 * rc));

                // Smooth monotone DR-slope-safe direct-commit distance (`r_crit_um` units).
                let base_direct_dof = if a < 0.05 {
                    45.0
                } else if a < 0.15 {
                    18.0
                } else if a < 0.28 {
                    11.5
                } else if a < 0.45 {
                    7.5
                } else if a < 0.68 {
                    sched.slope_safe_dof
                } else if a < 0.85 {
                    3.2
                } else {
                    1.8
                };
                let max_direct_um = (base_direct_dof + if pol_fast { 4.0 } else { 0.0 }) * rc;

                let alias_ok =
                    a < 0.06 || sp_alias < (0.56 - 0.18 * a) || sp_poses >= 2 || post.has_dfd;
                let hi_alpha_ok = a < 0.85
                    || (sp_valid >= sched.hi_alpha_min_valid
                        && sp_alias <= 0.40
                        && !f7_dis
                        && sp_last_sig <= (if a >= 0.96 { 1.15 } else { 1.55 }) * rc
                        && (a < sched.require_2step_alpha
                            || sp_poses >= 2
                            || (on_near && dz_abs <= 0.42 * rc)));

                // Zero-move in-cone instant `Finish(Locked)` (0.0 ms drive + settle when seated in CoC!).
                let zero_tol_um = (if a < 0.05 {
                    0.85
                } else if a < 0.30 {
                    if sp_poses >= 2 {
                        0.70
                    } else {
                        0.56
                    }
                } else if a < 0.75 {
                    if sp_poses >= 2 {
                        0.58
                    } else {
                        0.45
                    }
                } else if sp_poses >= 2 {
                    0.44
                } else {
                    0.34
                }) * rc;

                let fl_ok = a < 0.04 || p_fl_eff <= p_fl_max * if pol_fast { 1.45 } else { 1.0 };
                // Closer sub-zone foreground rescue: sweep closer foreground plane before
                // committing or abstaining on a split-aperture multi-depth ROI!
                if let Some(d_fg) = occ.near_fg_dz_um {
                    let fg_unchecked = self.conj.as_ref().is_some_and(|c| !c.bracket.fg_checked);
                    if fg_unchecked
                        && sched.enable_bimodal_fg_check
                        && (0.34..0.88).contains(&a)
                        && ev >= -1.0
                        && d_fg > target_dz + 2.6 * rc
                        && elapsed + 75.0 < max_ms
                    {
                        let fg_z = (cur_z + d_fg)
                            .clamp(self.posterior.z_min_um(), self.posterior.z_max_um());
                        let fb = (a < 0.50 && occ_ok).then_some(target_z);
                        return self.start_conj_bracket_frame(fobs, fg_z, 4.2 * rc, false, fb);
                    }
                }
                let one_step_ok = !sched.sp_1step_guard
                    || a < 0.62
                    || sp_poses >= 2
                    || (sp_valid >= (0.54 + 0.20 * a)
                        && sp_alias <= (0.34 - 0.12 * a)
                        && !f7_dis
                        && p_fl_eff <= 0.64 * p_fl_max
                        && post.sensor_sigma_um <= 0.85 * sp_cap
                        && dz_abs <= 0.75 * max_direct_um
                        && (ev > -1.5
                            || (dz_abs <= 1.6 * rc && post.sensor_sigma_um <= 0.80 * sp_cap)));
                let direct_lock_ready = post.n_sensor_obs >= 1
                    && post.has_sp
                    && post.sensor_sigma_um <= sp_cap * if pol_fast { 1.18 } else { 1.0 }
                    && fl_ok
                    && occ_ok
                    && alias_ok
                    && hi_alpha_ok
                    && one_step_ok
                    && !scene_bg_trap
                    && (!f7_dis || sp_poses >= 2 || a < 0.06)
                    && (a < 0.15 || texture_ok)
                    && (dz_abs <= max_direct_um
                        || (sp_poses >= 2 && same_flank && dz_abs <= 6.5 * rc));
                if direct_lock_ready && pol_veto {
                    if let Some(ref mut cj) = self.conj {
                        cj.stats.policy_vetoes = cj.stats.policy_vetoes.saturating_add(1);
                    }
                }
                let can_direct_lock = direct_lock_ready && !pol_veto;

                // Compute available verification moves before deciding whether to refine or commit.
                let macro_hop = u8::from(dz_abs >= 9.5 * rc && a >= 0.18)
                    + u8::from(dz_abs >= 19.5 * rc && a >= 0.30);
                let max_moves: u8 = if a < 0.05 {
                    0
                } else if a < 0.15 {
                    u8::from(post.sensor_sigma_um <= 3.0 * rc)
                } else {
                    1 + u8::from(a >= 0.35) + u8::from(a >= 0.68) + u8::from(a >= 0.88) + macro_hop
                };

                // Defer an early 1-step commit if PolicyNetS8 predicts positive net refine value!
                let defer_for_refine = pol_want_refine
                    && sp_poses <= 1
                    && sp_moves < max_moves
                    && dz_abs > zero_tol_um
                    && !pol_fast;
                if can_direct_lock && defer_for_refine {
                    if let Some(ref mut cj) = self.conj {
                        cj.stats.policy_refines = cj.stats.policy_refines.saturating_add(1);
                    }
                }

                if can_direct_lock && !defer_for_refine {
                    // Optional bimodal closest-foreground bracket check (with verified PDAF fallback).
                    if a >= 0.34 {
                        if let Some((mid_z, sig_w)) =
                            self.should_run_bimodal_fg_check(fobs, target_z, dz_abs, elapsed)
                        {
                            return self.start_conj_bracket_frame(
                                fobs,
                                mid_z,
                                sig_w,
                                false,
                                Some(target_z),
                            );
                        }
                    }
                    // Optional 12.5 ms Near-flank Lorentzian sub-pulse trim on marginal high-alpha SP.
                    if sched.enable_precision_trim
                        && self.conj.as_ref().is_some_and(|c| !c.bracket.fg_checked)
                        && a >= 0.74
                        && ev >= 1.5
                        && (sp_last_sig >= 1.30 * rc || pol_want_bracket)
                        && post.sensor_sigma_um >= 0.85 * rc
                        && elapsed + 50.0 < (220.0 + 700.0 * a).min(920.0)
                    {
                        return self.start_conj_bracket_frame(
                            fobs,
                            target_z,
                            2.5 * rc,
                            true,
                            Some(target_z),
                        );
                    }
                    if let Some(ref mut cj) = self.conj {
                        if pol_fast && sp_poses <= 1 {
                            cj.stats.policy_fast_locks =
                                cj.stats.policy_fast_locks.saturating_add(1);
                        }
                        if dz_abs <= zero_tol_um && (on_near || a < 0.05) {
                            cj.stats.zero_move_locks = cj.stats.zero_move_locks.saturating_add(1);
                            return FrameAfCommand::Finish(AfStatus::Locked);
                        }
                        if sp_poses <= 1 {
                            cj.stats.fast_1step_locks = cj.stats.fast_1step_locks.saturating_add(1);
                        }
                    }
                    let same_fl_lock = sp_poses >= 2 && same_flank;
                    return self.emit_conj_lock(target_z, max_pps, a < 0.08, same_fl_lock);
                }

                // 2b. Multi-hop phase slew + online 2-step `g_hat` & backlash cancellation.
                // Skip pointless 1-pulse in-place retries when already seated at `target_z`
                // and only split-aperture occlusion (`!occ_ok`) or `pol_veto` blocked lock!
                let stuck_occluded = (!occ_ok || (pol_veto && a >= 0.82))
                    && on_near
                    && dz_abs <= 0.95 * rc
                    && post.sensor_sigma_um <= sp_cap;
                if post.has_sp
                    && !stuck_occluded
                    && sp_moves < max_moves
                    && post.total_sigma_um < 24.0 * rc
                {
                    if let Some(ref mut cj) = self.conj {
                        cj.sp_moves = cj.sp_moves.saturating_add(1);
                    }
                    let move_z =
                        if dz_abs < 1.3 * rc && use_dfd && post.sensor_sigma_um > 1.28 * sp_cap {
                            let step = if on_near { 3.2 * rc } else { -3.2 * rc };
                            (cur_z + step)
                                .clamp(self.posterior.z_min_um(), self.posterior.z_max_um())
                        } else {
                            target_z
                        };
                    let vmode = self.select_conj_pdaf_mode(ev, omega);
                    let force_seat = a >= 0.28 && !(on_near && move_z >= cur_z);
                    return emit_flyby_or_seat(self, move_z, vmode, force_seat);
                }

                // 2c. Post-max-moves commit or localized Near-flank Lorentzian bracket handoff.
                let post_moves_ready = post.n_sensor_obs >= 1
                    && post.has_sp
                    && hi_alpha_ok
                    && occ_ok
                    && !scene_bg_trap
                    && post.sensor_sigma_um <= sp_cap * (if a >= 0.82 { 1.02 } else { 1.15 })
                    && post.sensor_sigma_um <= 1.20 * rc
                    && (a < 0.06
                        || p_fl_eff <= (p_fl_max * if a >= 0.85 { 1.0 } else { 1.25 }).min(0.18))
                    && (a < 0.15 || texture_ok);
                if post_moves_ready {
                    if pol_veto {
                        // Avoid double-incrementing if `direct_lock_ready` already logged the block.
                        if !direct_lock_ready {
                            if let Some(ref mut cj) = self.conj {
                                cj.stats.policy_vetoes = cj.stats.policy_vetoes.saturating_add(1);
                            }
                        }
                    } else {
                        let same_fl_lock = sp_poses >= 2 && same_flank;
                        return self.emit_conj_lock(target_z, max_pps, a < 0.08, same_fl_lock);
                    }
                }

                // Localized Near-flank Lorentzian sub-pulse bracket rescues periodic alias,
                // horizontal-only stripes, bimodal occlusion, and residual phase uncertainty
                // in bright/mid EV (while EV <= -2 keeps fast K<=8 stacked phase without slow
                // dark single-frame CDAF hunting, and a >= 0.88 abstains on unresolved traps!).
                let brk_ev_min = if post.has_sp { -1.2 } else { -1.8 };
                if ev >= brk_ev_min
                    && (0.18..0.90).contains(&a)
                    && (occ_ok || occ.near_fg_dz_um.is_some() || occ.pure_horiz_1d)
                    && (post.total_sigma_um <= 11.5 * rc || pol_want_bracket)
                {
                    let b_sig = post.total_sigma_um.min(7.0 * rc);
                    return self.start_conj_bracket_frame(fobs, post.map_z_um, b_sig, false, None);
                }
                // Prevent rejected/dark/high-alpha SP beliefs from falling through into slow
                // phase-free DfD/CDAF sweeps (saves 150..250 ms and blocks hollow-BG relocks!).
                if !use_dfd || (post.has_sp && (!occ_ok || ev <= -1.2 || a >= 0.86 || pol_veto)) {
                    if a < 0.15
                        && post.n_sensor_obs >= 1
                        && post.has_sp
                        && post.sensor_sigma_um <= 1.6 * rc
                    {
                        if pol_veto {
                            if !direct_lock_ready && !post_moves_ready {
                                if let Some(ref mut cj) = self.conj {
                                    cj.stats.policy_vetoes =
                                        cj.stats.policy_vetoes.saturating_add(1);
                                }
                            }
                        } else {
                            return self.emit_conj_lock(target_z, max_pps, true, false);
                        }
                    }
                    // If SP never fired at all (e.g. horizontal stripes), sweep bracket in bright/mid EV.
                    if !post.has_sp && ev >= -1.5 && (0.20..0.90).contains(&a) {
                        let opt = self.bracket_optics();
                        return self.start_conj_bracket_frame(
                            fobs,
                            0.55 * opt.z_fg_sweep_um,
                            0.44 * opt.z_fg_sweep_um,
                            false,
                            None,
                        );
                    }
                    return FrameAfCommand::Finish(AfStatus::SnapFallback);
                }
            } else if !use_dfd {
                // Zero SP & zero Scene yet (dim/OOW/horizontal): stack in dim, else bracket!
                if !pan_now && ev <= 0.5 && a >= 0.18 {
                    let k_add = self.conj.as_mut().map_or(0, |cj| {
                        let k =
                            cj.dark_stack
                                .recommend_wait_frames(ev, a, f64::INFINITY, sp_cap, true);
                        if k > 0 {
                            cj.sync_channel_stats();
                        }
                        k
                    });
                    if k_add > 0 {
                        return FrameAfCommand::WaitFrames {
                            mode_req: None,
                            coadd_frames: k_add,
                            discard_inflight: false,
                        };
                    }
                }
                if ev >= -1.8 && a >= 0.16 {
                    let opt = self.bracket_optics();
                    return self.start_conj_bracket_frame(
                        fobs,
                        0.55 * opt.z_fg_sweep_um,
                        0.44 * opt.z_fg_sweep_um,
                        false,
                        None,
                    );
                }
                return FrameAfCommand::Finish(AfStatus::SnapFallback);
            }
        }

        // 3. Branch B: Phase-free `DfD` + directional `ConjBracket` (`outer_37`, CDAF-only,
        //    and horizontal-only / wide-OOW central ROIs where `SP` yielded no lock).
        //    When `sched.no_pdaf_guard` is enabled on `!in_pdaf` (`last_sp == None`) in
        //    bright/mid EV, dispatch direct Near-flank Lorentzian CDAF bracketing immediately
        //    (avoiding slow/near-biased unconfirmed `D2-U`/`D3-U` probes and anchoring safely
        //    from `z_over_inf_um` unless `Scene` has sharp non-bimodal posterior precision),
        //    while reserving neural `DfD` probes for photon-starved low light (`ev < -2.2`)
        //    under strict CDAF-sign/ambiguity and multi-pose verification.
        //    On ultra-rapid `a < 0.08`, abstain cleanly in `0` moves (`0%` FL, exact optics park)
        //    whenever `post_opt` has no sharp verified sensor lock; from `a >= 0.08` in bright/mid
        //    EV (and `a >= 0.14` down to `ev >= -2.2`), dispatch direct Near-flank Lorentzian CDAF
        //    bracketing immediately (centering on calibrated non-bimodal `Scene` when
        //    `total_sigma_um <= 3.8 * rc`, otherwise full optics foreground sweep), reserving
        //    neural `DfD` probes for dark `ev < -2.2`.
        if sched.no_pdaf_guard
            && !in_pdaf
            && a < 0.08
            && post_opt.is_none_or(|p| !p.has_sp && p.sensor_sigma_um > 0.75 * dfd_cap)
        {
            return FrameAfCommand::Finish(AfStatus::SnapFallback);
        }
        let direct_np_bracket = sched.no_pdaf_guard
            && !in_pdaf
            && post_opt.is_none_or(|p| !p.has_sp)
            && direct_no_pdaf_bracket_active(ev, a);
        if direct_np_bracket {
            let opt = self.bracket_optics();
            let (ctr, sig) = match post_opt {
                Some(p)
                    if !dfd_ambig
                        && p.total_sigma_um <= 3.8 * rc
                        && (!has_scene || (sc_conf >= 0.70 && sc_bim < 0.36)) =>
                {
                    (p.map_z_um, p.total_sigma_um)
                }
                _ => (0.55 * opt.z_fg_sweep_um, 0.44 * opt.z_fg_sweep_um),
            };
            return self.start_conj_bracket_frame(fobs, ctr, sig, false, None);
        }

        if use_dfd {
            if let Some(post) = post_opt {
                let dz_abs = (post.map_z_um - cur_z).abs();
                let np_guard = sched.no_pdaf_guard && !post.has_sp;
                let np_direct_ok = !np_guard
                    || (!dfd_ambig
                        && (!has_scene || sc_bim < 0.48)
                        && dfd_valid >= (0.60 + 0.22 * a)
                        && dz_abs <= (if a < 0.08 { 12.0 } else { 3.2 }) * rc
                        && (a < 0.08
                            || (ev < -2.2
                                && a < 0.84
                                && (n_d3 >= 1 || dfd_post_obs >= 2)
                                && post.sensor_sigma_um <= 0.88 * dfd_cap)));
                let dfd_direct_ready = post.n_sensor_obs >= 1
                    && dfd_post_obs >= 1
                    && post.sensor_sigma_um <= dfd_cap
                    && (a < 0.04 || p_fl_eff <= p_fl_max)
                    && dfd_valid >= (0.48 + 0.18 * a)
                    && (a < 0.12 || (ev < -2.5 && a < 0.88))
                    && (a < 0.15 || texture_ok)
                    && dz_abs <= (if a < 0.10 { 22.0 } else { 5.5 }) * rc
                    && np_direct_ok;
                if dfd_direct_ready {
                    if pol_veto {
                        if let Some(ref mut cj) = self.conj {
                            cj.stats.policy_vetoes = cj.stats.policy_vetoes.saturating_add(1);
                        }
                    } else {
                        return self.emit_conj_lock(post.map_z_um, max_pps, a < 0.08, false);
                    }
                }

                let want_d3 = u8::from(!in_pdaf && n_d3 == 0 && a >= 0.12);
                let dark_ref =
                    u8::from(!in_pdaf && ev < -2.5 && a >= 0.45 && post.total_sigma_um <= 3.8 * rc);
                let max_probes: u8 = if a < 0.05 {
                    1
                } else if !in_pdaf {
                    1 + want_d3 + dark_ref
                } else {
                    1 + u8::from(ev < -2.5 && a >= 0.45)
                };
                if dfd_probes < max_probes {
                    if let Some(ref mut cj) = self.conj {
                        cj.dfd_probes = cj.dfd_probes.saturating_add(1);
                    }
                    let dmode = self.select_conj_dfd_mode(ev, false);
                    let trust_jump = if np_guard {
                        !dfd_ambig
                            && ((post.sensor_sigma_um.is_finite()
                                && post.sensor_sigma_um <= 5.5 * rc)
                                || post.total_sigma_um <= 3.4 * rc)
                    } else {
                        post.sensor_sigma_um.is_finite() || post.total_sigma_um <= 4.2 * rc
                    };
                    if dz_abs >= 2.3 * rc && trust_jump {
                        let seat = a >= 0.70 && dfd_probes >= 1;
                        return emit_flyby_or_seat(self, post.map_z_um, dmode, seat);
                    }
                    let probe_dof = if has_pre_dfd && dfd_probes == 0 {
                        2.55
                    } else if ev <= 0.0 {
                        4.15
                    } else if dfd_probes == 0 {
                        3.45
                    } else {
                        2.55
                    };
                    let step_um = (probe_dof * rc).max(3.0 * self.um_per_step);
                    let z_hi = self.posterior.z_max_um() - rc;
                    let z_lo = self.posterior.z_min_um() + rc;
                    let (next_z, need_seat) = if self.seated_flank >= 0 && cur_z + step_um <= z_hi {
                        (cur_z + step_um, false)
                    } else if self.seated_flank < 0 && cur_z - step_um >= z_lo {
                        (cur_z - step_um, false)
                    } else if cur_z + step_um <= z_hi {
                        (cur_z + step_um, true)
                    } else {
                        ((cur_z - step_um).max(0.0), true)
                    };
                    return emit_flyby_or_seat(self, next_z, dmode, need_seat);
                }

                // Post-probe high-confidence dark DfD direct lock (strictly CDAF- or multi-pose
                // confirmed and non-ambiguous when `np_guard` is active).
                let np_post_ok = !np_guard
                    || (!dfd_ambig
                        && dfd_valid >= (0.60 + 0.22 * a)
                        && (!has_scene || sc_bim < 0.48)
                        && (n_d3 >= 1 || dfd_post_obs >= 2 || cdaf_rise)
                        && (ev < -2.2 || (cdaf_rise && a < 0.50))
                        && post.sensor_sigma_um <= 0.90 * dfd_cap
                        && post.sensor_sigma_um <= 0.88 * rc
                        && dz_abs <= 3.2 * rc);
                let dfd_post_ready = post.n_sensor_obs >= 1
                    && dfd_post_obs >= 1
                    && post.sensor_sigma_um <= dfd_cap * (if a >= 0.82 { 1.0 } else { 1.06 })
                    && post.sensor_sigma_um <= 1.02 * rc
                    && p_fl_eff <= p_fl_max
                    && dz_abs <= 4.6 * rc
                    && (a < 0.15 || texture_ok)
                    && np_post_ok;
                if dfd_post_ready {
                    if pol_veto {
                        // Avoid double-incrementing if `dfd_direct_ready` already logged this block.
                        if !dfd_direct_ready {
                            if let Some(ref mut cj) = self.conj {
                                cj.stats.policy_vetoes = cj.stats.policy_vetoes.saturating_add(1);
                            }
                        }
                    } else {
                        return self.emit_conj_lock(post.map_z_um, max_pps, false, false);
                    }
                }

                // Hand off localized DfD/Scene posterior to fast Near-flank Lorentzian bracket!
                if (ev >= -2.5 && a >= 0.14) || (ev >= -4.5 && a >= 0.35) {
                    let cap_s = (if ev < -2.5 { 5.5 } else { 7.4 }) * rc;
                    let loc_ok = if np_guard {
                        !dfd_ambig
                            && ((post.sensor_sigma_um.is_finite()
                                && post.total_sigma_um <= 7.5 * rc)
                                || (has_scene
                                    && sc_conf >= 0.68
                                    && sc_bim < 0.38
                                    && post.total_sigma_um <= 5.5 * rc))
                    } else {
                        (post.sensor_sigma_um.is_finite() && post.total_sigma_um <= 12.0 * rc)
                            || (has_scene && post.total_sigma_um <= 10.6 * rc)
                    };
                    if loc_ok {
                        return self.start_conj_bracket_frame(
                            fobs,
                            post.map_z_um,
                            post.total_sigma_um.min(cap_s),
                            false,
                            None,
                        );
                    }
                    if !in_pdaf && (ev >= -0.5 || a >= 0.35) {
                        let opt = self.bracket_optics();
                        let scale = if ev < -2.5 { 0.75 } else { 1.0 };
                        return self.start_conj_bracket_frame(
                            fobs,
                            0.55 * scale * opt.z_fg_sweep_um,
                            0.44 * scale * opt.z_fg_sweep_um,
                            false,
                            None,
                        );
                    }
                }
                return FrameAfCommand::Finish(AfStatus::SnapFallback);
            }

            // First outer-37% frame with no Scene prior: take one crisp 2-frame DfD probe!
            if dfd_probes == 0 && dfd_post_obs == 0 {
                if let Some(ref mut cj) = self.conj {
                    cj.dfd_probes = 1;
                }
                let dmode = self.select_conj_dfd_mode(ev, false);
                let step_um =
                    ((if ev <= 0.0 { 4.15 } else { 3.45 }) * rc).max(3.0 * self.um_per_step);
                let z_hi = self.posterior.z_max_um() - rc;
                let z_lo = self.posterior.z_min_um() + rc;
                let next_z = if self.seated_flank >= 0 && cur_z + step_um <= z_hi {
                    cur_z + step_um
                } else if self.seated_flank < 0 && cur_z - step_um >= z_lo {
                    cur_z - step_um
                } else if cur_z > 0.35 * self.posterior.z_max_um() {
                    (cur_z - step_um).max(0.0)
                } else {
                    (cur_z + step_um).min(self.posterior.z_max_um())
                };
                return emit_flyby_or_seat(self, next_z, dmode, false);
            }
        }

        // 4. Pure zero-ML outer-37% CDAF fallback via `ConjBracket` (when `use_dfd == false`).
        if !in_pdaf && ((ev >= -2.5 && a >= 0.14) || (ev >= -0.5 && a >= 0.08)) {
            let opt = self.bracket_optics();
            let (ctr, sig) = match post_opt {
                Some(p) if p.has_scene && p.total_sigma_um <= 10.6 * rc => {
                    (p.map_z_um, p.total_sigma_um.min(7.4 * rc))
                }
                _ => (0.55 * opt.z_fg_sweep_um, 0.44 * opt.z_fg_sweep_um),
            };
            return self.start_conj_bracket_frame(fobs, ctr, sig, false, None);
        }

        FrameAfCommand::Finish(AfStatus::SnapFallback)
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use crate::profiles;
    use crate::readout::{AfFrameObs, FrameAfController, SensorReadoutMode};
    use crate::types::{AfObservation, CdafSample, MotorDir, PdafZoneSample};

    fn mk_test_frame(seq: u32, pos: i32, has_pdaf: bool, dp_um: f64, sig_um: f64) -> AfFrameObs {
        let pz = if has_pdaf {
            alloc::vec![PdafZoneSample {
                zone_id: 0,
                in_pdaf_region: true,
                phase_defocus_um: dp_um,
                confidence: 0.94,
                contrast_l: 18.0,
                contrast_r: 18.0,
                sigma_um: sig_um,
                pkr: 3.2,
                hv_ratio: 0.65,
                clipped_fraction: 0.0,
                roi_weight: 1.0,
            }]
        } else {
            alloc::vec![]
        };
        AfFrameObs {
            obs: AfObservation {
                timestamp_ms: f64::from(seq) * 16.6,
                commanded_pulse: pos,
                motor_dir: MotorDir::Near,
                roi_norm: [0.5, 0.5],
                pdaf_zones: pz,
                cdaf: CdafSample {
                    fv_hi: 4_200.0,
                    fv_lo: 3_100.0,
                    luma: 0.42,
                    noise_floor_est: 35.0,
                    detail: None,
                },
                ev: 6.0,
                iso: 100,
                exposure_us: 8_000,
                frame_dt_ms: 16.6,
                coadded_frames: 1,
                gyro_rad_s: [0.01, 0.0],
                aperture_f: 2.8,
                subject_hint: None,
            },
            sensor_mode: SensorReadoutMode::Sm21Caf100,
            svr: 0,
            pdaf_enabled: has_pdaf,
            is_pre_s1_cached: false,
            frame_age_ms: 4.0,
            af_aperture_f: 2.8,
            shooting_aperture_f: 2.8,
            in_motion_blur_um: 0.0,
            lens_velocity_pps: 0.0,
            caf_gain_q13: [8192; 4],
            corr_curve: None,
            zaf_profile: None,
            zaf_raw: None,
            subject_prior: None,
        }
    }

    fn sp_ctx(seq: u32, z: f64, pulse: i32, flank: i8) -> SpPoseCtx {
        SpPoseCtx {
            frame_seq: seq,
            cur_z_um: z,
            cmd_pulse: pulse,
            seated_flank: flank,
            lash_sigma_um: 0.0,
            um_per_step: 3.0,
            r_crit_um: 15.0,
            min_valid: 0.25,
            max_alias: 0.85,
            is_post_s1: true,
        }
    }

    fn sp_obs(dp: f64, sig: f64, k: u8) -> ConjSpObs {
        ConjSpObs {
            defocus_um: dp,
            sigma_um: sig,
            gain_cue: None,
            p_valid: 0.95,
            p_alias: 0.05,
            p_bimodal: 0.05,
            stack_k: k,
            f7_cue: None,
            in_pdaf_region: true,
        }
    }

    #[test]
    fn separate_channels_never_double_count_and_exclude_scene_from_sensor_sigma() {
        let mut ch = SeparateBeliefChannels::new(0.0, 2_000.0, 0.0, true);
        // 1. Mono SceneNet prior alone NEVER counts as a direct-commit sensor observation.
        let sc = ConjSceneObs {
            z_fg_um: 420.0,
            sigma_fg_um: 30.0,
            z_bg_um: 420.0,
            p_bimodal: 0.05,
            conf: 0.92,
            p_spec_lowt: 0.05,
            fg9: [1.0; CONJ_FG_TILES],
            scene_sig: None,
            uses_phase: false,
        };
        assert_eq!(ch.set_scene(&sc), AfqwFusionDecision::Accepted);
        let p0 = ch.posterior(15.0, 22.5).unwrap();
        assert!(p0.has_scene && !p0.has_sp && !p0.has_dfd);
        assert_eq!(p0.n_sensor_obs, 0);
        assert!(!p0.sensor_sigma_um.is_finite());

        // 2. Duplicate same-frame SP observation is hard-rejected (zero double-counting).
        assert_eq!(
            ch.update_sp(&sp_obs(80.0, 12.0, 1), &sp_ctx(1, 320.0, 100, 1)),
            AfqwFusionDecision::Accepted
        );
        let prec1 = ch.sp_precision();
        assert!(ch.sp_updated_on_frame(1));
        assert_ne!(
            ch.update_sp(&sp_obs(80.0, 12.0, 1), &sp_ctx(1, 320.0, 100, 1)),
            AfqwFusionDecision::Accepted
        );
        assert_eq!(ch.sp_precision(), prec1);

        // 3. Cumulative K=4 dark-stack at the SAME stationary pose replaces (never adds to) K=1:
        //    precision matches a brand-new single K=4 update to machine epsilon!
        assert_eq!(
            ch.update_sp(&sp_obs(78.0, 6.0, 4), &sp_ctx(2, 320.0, 100, 1)),
            AfqwFusionDecision::Accepted
        );
        let mut ch_fresh = SeparateBeliefChannels::new(0.0, 2_000.0, 0.0, true);
        assert_eq!(
            ch_fresh.update_sp(&sp_obs(78.0, 6.0, 4), &sp_ctx(2, 320.0, 100, 1)),
            AfqwFusionDecision::Accepted
        );
        assert_eq!(ch.sp_stack_replacements(), 1);
        assert_eq!(ch.sp_post_s1_poses(), 1);
        assert!((ch.sp_precision() - ch_fresh.sp_precision()).abs() < 1e-12);
        assert!((ch.dfd_precision() - 0.0).abs() < 1e-12);

        // 4. Separate DfD channel: D3 superseding D2 matches a fresh single D3 to machine epsilon.
        let dctx = |seq| DfdPoseCtx {
            frame_seq: seq,
            cur_z_um: 398.0,
            seated_flank: 1,
            lash_sigma_um: 0.0,
            min_valid: 0.25,
            max_sigma_um: 500.0,
            is_post_s1: true,
        };
        let d2 = ConjDfdObs {
            is_3frame: false,
            supersedes_prev_d2: false,
            defocus_um: 4.0,
            sigma_um: 20.0,
            lash_cue: None,
            p_valid: 0.90,
            mixed_flank: false,
            uses_phase: false,
        };
        assert_eq!(ch.update_dfd(&d2, &dctx(3)), AfqwFusionDecision::Accepted);
        assert!(ch.dfd_precision() > 0.0);
        let d3 = ConjDfdObs {
            is_3frame: true,
            supersedes_prev_d2: true,
            sigma_um: 10.0,
            ..d2
        };
        assert_eq!(ch.update_dfd(&d3, &dctx(4)), AfqwFusionDecision::Accepted);
        let mut ch_d3_only = SeparateBeliefChannels::new(0.0, 2_000.0, 0.0, true);
        assert_eq!(
            ch_d3_only.update_dfd(&d3, &dctx(4)),
            AfqwFusionDecision::Accepted
        );
        assert_eq!(ch.dfd_counts(), (1, 1, 1));
        assert!((ch.dfd_precision() - ch_d3_only.dfd_precision()).abs() < 1e-12);

        // 5. Same-flank target isolates current flank so opposite-flank backlash cancels to 0.
        assert_eq!(
            ch.update_sp(&sp_obs(-2.0, 8.0, 1), &sp_ctx(5, 412.0, 130, -1)),
            AfqwFusionDecision::Accepted
        );
        let near_tgt = ch.same_flank_sp_target_um(1).unwrap();
        let far_tgt = ch.same_flank_sp_target_um(-1).unwrap();
        assert!((near_tgt - 398.0).abs() < 1e-6);
        assert!((far_tgt - 410.0).abs() < 1e-6);

        // 6. Discontinuity flush wipes all accumulated channels cleanly.
        ch.flush_on_discontinuity();
        assert!(!ch.has_scene() && ch.sp_precision() == 0.0 && ch.dfd_precision() == 0.0);
    }

    #[test]
    fn dark_stack_window_caps_at_k8_and_flushes_on_every_discontinuity() {
        let mut ds = DarkStackWindow::new(8);
        let cfg = AfqwFusionConfig::default();
        let sig_a = AfqwSceneSignature {
            mean_luma: 0.18,
            grad_energy: 0.04,
            ev: -3.0,
            grid: [0.18; 16],
        };
        let sig_b = AfqwSceneSignature {
            mean_luma: 0.18,
            grad_energy: 0.38,
            ev: -3.0,
            grid: [
                0.02, 0.95, 0.02, 0.95, 0.95, 0.02, 0.95, 0.02, 0.02, 0.95, 0.02, 0.95, 0.95, 0.02,
                0.95, 0.02,
            ],
        };
        let base = DarkStackObs {
            cmd_pulse: 250,
            is_near_dir: true,
            mode_tag: 7,
            gyro_omega_rad_s: 0.02,
            pan_gate_rad_s: 0.35,
            ev: -3.0,
            mean_luma: 0.18,
            reported_stack_k: 1,
            scene_sig: Some(sig_a),
        };
        // Stationary accumulation monotonically grows and hard-caps at K = 8.
        for step in 1..=11_u8 {
            let (k, r) = ds.observe(&base, &cfg);
            assert!(r.is_none());
            assert_eq!(k, step.min(8));
        }
        // At K = 8, zero extra wait frames are ever requested.
        assert_eq!(ds.recommend_wait_frames(-4.0, 0.90, 40.0, 12.0, true), 0);

        // 1. Any lens move |dp| = 1 flushes immediately to K = 1.
        let (k, r) = ds.observe(
            &DarkStackObs {
                cmd_pulse: 251,
                ..base
            },
            &cfg,
        );
        assert_eq!((k, r), (1, Some(DarkStackFlushReason::LensMoved)));
        // Incremental wait request at K=1 stays strictly bounded so K_have + k_add <= 8.
        let k_add = ds.recommend_wait_frames(-4.0, 0.85, 35.0, 12.0, true);
        assert!((1..=7).contains(&k_add));

        // 2. Gyro pan flushes immediately to K = 0.
        let (k, r) = ds.observe(
            &DarkStackObs {
                cmd_pulse: 251,
                gyro_omega_rad_s: 0.80,
                ..base
            },
            &cfg,
        );
        assert_eq!((k, r), (0, Some(DarkStackFlushReason::GyroPan)));

        // Re-prime and verify EV jump, luma jump, and 4x4 scene-signature jump flushes.
        let _ = ds.observe(&base, &cfg);
        let (k, r) = ds.observe(&DarkStackObs { ev: -0.5, ..base }, &cfg);
        assert_eq!((k, r), (1, Some(DarkStackFlushReason::ExposureJump)));
        let (k, r) = ds.observe(
            &DarkStackObs {
                ev: -0.5,
                mean_luma: 0.50,
                ..base
            },
            &cfg,
        );
        assert_eq!((k, r), (1, Some(DarkStackFlushReason::LumaJump)));
        let _ = ds.observe(&base, &cfg);
        let (k, r) = ds.observe(
            &DarkStackObs {
                scene_sig: Some(sig_b),
                ..base
            },
            &cfg,
        );
        assert_eq!((k, r), (1, Some(DarkStackFlushReason::SceneSignatureJump)));
    }

    #[test]
    fn conj_schedule_monotone_and_all_8_camera_profiles_respect_bounds() {
        let sc = ConjScheduleConfig::default();
        assert!(sc.is_valid());
        let alphas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.55, 0.65, 0.75, 0.85, 0.93, 1.0];
        for w in alphas.windows(2) {
            assert!(sc.p_fl_max(w[1]) <= sc.p_fl_max(w[0]) + 1e-12);
            assert!(sc.policy_veto_thresh(w[1]) <= sc.policy_veto_thresh(w[0]) + 1e-12);
            assert!(sc.max_episode_ms(w[1]) >= sc.max_episode_ms(w[0]));
        }

        for prof in profiles::ALL {
            let lo = prof.actuator().pos_min_steps;
            let hi = prof.actuator().pos_max_steps;
            let p0 = prof.actuator().infinity_pos_steps.clamp(lo, hi);
            let has_pd = prof.phase_detect().coverage_area_fraction() > 0.0;
            // Default & explicit ConjBracketMode::Off are bit-identical.
            let mut c_def = BayesAfController::for_profile_alpha(prof, 0.55);
            let mut c_none = BayesAfController::for_profile_alpha(prof, 0.55);
            c_none.set_conj_bracket(ConjBracketMode::Off);
            let f0 = mk_test_frame(1, p0, has_pd, 65.0, 9.0);
            assert_eq!(c_def.on_s1(Some(&f0)), c_none.on_s1(Some(&f0)));

            // Both Endgame and Full stay strictly within [pos_min, pos_max] on all 8 profiles.
            for mode in [ConjBracketMode::Endgame, ConjBracketMode::Full] {
                let mut c = BayesAfController::for_profile_alpha(prof, 0.55);
                c.set_conj_bracket(mode);
                let mut pos = p0;
                for seq in 1..=8 {
                    let fr = mk_test_frame(seq, pos, has_pd, 65.0, 9.0);
                    let cmd = if seq == 1 {
                        c.on_s1(Some(&fr))
                    } else {
                        c.step(&fr)
                    };
                    match cmd {
                        FrameAfCommand::MoveTo { target_pulse, .. }
                        | FrameAfCommand::SwitchThenMove { target_pulse, .. } => {
                            assert!((lo..=hi).contains(&target_pulse));
                            pos = target_pulse;
                        }
                        FrameAfCommand::MoveVia {
                            via_pulse,
                            target_pulse,
                            ..
                        } => {
                            assert!((lo..=hi).contains(&via_pulse));
                            assert!((lo..=hi).contains(&target_pulse));
                            pos = target_pulse;
                        }
                        FrameAfCommand::MoveAndFinish {
                            via_pulse,
                            target_pulse,
                            ..
                        } => {
                            if let Some(v) = via_pulse {
                                assert!((lo..=hi).contains(&v));
                            }
                            assert!((lo..=hi).contains(&target_pulse));
                            break;
                        }
                        FrameAfCommand::Finish(_) => break,
                        FrameAfCommand::WaitFrames { coadd_frames, .. } => {
                            assert!((1..=8).contains(&coadd_frames));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn conj_policy_v2_veto_blocks_high_fl_commit() {
        let prof = &profiles::RICOH_GR4;
        let p0 = prof.actuator().infinity_pos_steps + 130;
        let run = |alpha: f64, p_fl_lock: f64| -> (FrameAfCommand, ConjStats) {
            let mut c = BayesAfController::for_profile_alpha(prof, alpha);
            c.set_conj_bracket(ConjBracketMode::Full);
            c.set_conj_neural_channels(true, false);
            c.sync_pose(p0, MotorDir::Near);
            c.seated_flank = 1;
            let f = mk_test_frame(1, p0, true, 0.0, 3.0);
            c.stage_conj_sp(sp_obs(0.0, 3.0, 1));
            assert!(c.prepare_conj_step(&f, false));
            assert!(c.stage_conj_policy(
                NeuralPolicyHint {
                    p_hit_lock: 0.90,
                    p_fl_lock,
                    p_hit_verify: 0.85,
                    p_fl_verify: 0.01,
                    pred_verify_dt_ms: 45.0,
                },
                0.02,
            ));
            let cmd = c.step(&f);
            let st = c.conj_stats().unwrap();
            // Idempotent prepare_conj_step + step must assimilate SP exactly once.
            assert_eq!(st.sp_updates, 1);
            (cmd, st)
        };
        // Ceteris paribus at identical alpha = 0.65: low p_fl_lock locks in 0 moves, high vetoes!
        let (cmd_lo, st_lo) = run(0.65, 0.04);
        let (cmd_hi, st_hi) = run(0.65, 0.85);
        assert_eq!(st_lo.policy_vetoes, 0);
        assert!(
            matches!(
                cmd_lo,
                FrameAfCommand::Finish(AfStatus::Locked) | FrameAfCommand::MoveAndFinish { .. }
            ),
            "expected commit on low p_fl_lock, got {cmd_lo:?} st={st_lo:?} hi={cmd_hi:?} st_hi={st_hi:?}"
        );
        assert_eq!(st_hi.policy_vetoes, 1);
        assert!(
            !matches!(
                cmd_hi,
                FrameAfCommand::Finish(AfStatus::Locked) | FrameAfCommand::MoveAndFinish { .. }
            ),
            "expected veto on high p_fl_lock, got {cmd_hi:?}"
        );

        // P2-4: high p_fl_lock on a wide-sigma step that would NOT have committed must record 0 vetoes.
        let mut c_nc = BayesAfController::for_profile_alpha(prof, 0.65);
        c_nc.set_conj_bracket(ConjBracketMode::Full);
        c_nc.set_conj_neural_channels(true, false);
        let f_nc = mk_test_frame(1, p0, true, 120.0, 95.0);
        c_nc.stage_conj_sp(ConjSpObs {
            defocus_um: 120.0,
            sigma_um: 95.0,
            p_valid: 0.85,
            p_alias: 0.05,
            p_bimodal: 0.10,
            stack_k: 1,
            gain_cue: None,
            f7_cue: None,
            in_pdaf_region: true,
        });
        assert!(c_nc.prepare_conj_step(&f_nc, true));
        assert!(c_nc.stage_conj_policy(
            NeuralPolicyHint {
                p_hit_lock: 0.10,
                p_fl_lock: 0.92,
                p_hit_verify: 0.80,
                p_fl_verify: 0.05,
                pred_verify_dt_ms: 25.0,
            },
            0.02,
        ));
        let _ = c_nc.on_s1(Some(&f_nc));
        assert_eq!(c_nc.conj_stats().unwrap().policy_vetoes, 0);
    }

    #[test]
    fn all_eight_profiles_stopped_down_and_adversarial_clamp_bounds_never_panic() {
        use crate::types::{AfController, ControllerContext};
        // P1-3: exercises `bracket_optics`, `start_conj_bracket_frame`, bracket cruise slew,
        // and `SeparateBeliefChannels` across all 8 built-in profiles at `min_f_number`, `f/8`,
        // `f/11`, `f/16`, and `max_f_number` (including `f/22` on XC15-45) in both multi-rate
        // (`coc_crit = 0.6 * coc_std`) and single-rate modes, plus slow-slew (`max_pps < 60`),
        // coarse-step (`um_per_step > r_crit`), and negative-range channel bounds.
        for prof in profiles::ALL {
            let lens = &prof.lens;
            let act = prof.actuator();
            let (lo, hi) = (act.pos_min_steps, act.pos_max_steps);
            let p0 = act.infinity_pos_steps.clamp(lo, hi);
            let has_pd = prof.phase_detect().coverage_area_fraction() > 0.0;
            for ap in [
                lens.min_f_number,
                8.0_f64.clamp(lens.min_f_number, lens.max_f_number),
                11.0_f64.clamp(lens.min_f_number, lens.max_f_number),
                16.0_f64.clamp(lens.min_f_number, lens.max_f_number),
                lens.max_f_number,
            ] {
                for mode in [ConjBracketMode::Endgame, ConjBracketMode::Full] {
                    // Multi-rate (`coc_crit = 0.6 * coc_std`)
                    let mut cm = BayesAfController::for_profile_alpha(prof, 0.65);
                    cm.set_conj_bracket(mode);
                    let ctx = ControllerContext::new(prof).with_aperture(ap);
                    cm.init_for_context(&ctx, true);
                    let opt = cm.bracket_optics();
                    assert!(opt.z_fg_sweep_um.is_finite() && opt.z_fg_sweep_um <= opt.z_max_um);
                    let f = mk_test_frame(1, p0, has_pd, 45.0, 12.0);
                    let _ = cm.start_conj_bracket_frame(
                        &f,
                        0.98 * opt.z_max_um,
                        opt.r_crit_um,
                        false,
                        None,
                    );
                    for s in 2..=5_u32 {
                        let mut fs = mk_test_frame(s, p0, has_pd, 30.0, 12.0);
                        fs.in_motion_blur_um = 4.0;
                        let _ = FrameAfController::step(&mut cm, &fs);
                    }

                    // Single-rate (`AfController::step`)
                    let mut cs = BayesAfController::for_profile_alpha(prof, 0.65);
                    cs.set_conj_bracket(mode);
                    let sctx = ControllerContext::new(prof).with_aperture(ap);
                    <BayesAfController as AfController>::reset(&mut cs, &sctx);
                    for s in 1..=4_u32 {
                        let fr = mk_test_frame(s, p0, false, 40.0, 18.0);
                        let _ = <BayesAfController as AfController>::step(&mut cs, &fr.obs);
                    }
                }
            }
        }

        // Adversarial slow-slew (`max_pps = 25 < 60`) + coarse-step (`um_per_step = 40 > r_crit`
        // at `min_f_number` where `r_crit = 31.92 um < 40.0 um`, and `max_f_number` as well).
        let mut custom = profiles::RICOH_GR4;
        custom.lens.actuator.max_velocity_sps = 25;
        custom.lens.actuator.scan_velocity_sps = 25;
        custom.lens.actuator.cold_max_velocity_sps = 25;
        custom.lens.image_plane_um_per_step = 40.0;
        for (ap_idx, ap) in [custom.lens.min_f_number, custom.lens.max_f_number]
            .into_iter()
            .enumerate()
        {
            let mut cc = BayesAfController::for_profile_alpha(&custom, 0.65);
            cc.set_conj_bracket(ConjBracketMode::Full);
            let cctx = ControllerContext::new(&custom).with_aperture(ap);
            cc.init_for_context(&cctx, true);
            let opt = cc.bracket_optics();
            if ap_idx == 0 {
                assert!(
                    opt.r_crit_um < custom.lens.image_plane_um_per_step,
                    "expected r_crit ({}) < um_per_step (40.0) at min_f_number",
                    opt.r_crit_um
                );
            }
            let p0 = custom.actuator().infinity_pos_steps;
            let mut f0 = mk_test_frame(1, p0, true, 50.0, 15.0);
            f0.in_motion_blur_um = 4.0;
            let _ = cc.start_conj_bracket_frame(&f0, opt.z_max_um, 10.0, true, None);
            let mut f1 = mk_test_frame(2, p0, true, 40.0, 15.0);
            f1.in_motion_blur_um = 4.0;
            let _ = FrameAfController::step(&mut cc, &f1);
        }

        // Public `SeparateBeliefChannels::new` with negative `z_max_um < 0.0` never panics.
        let mut neg = SeparateBeliefChannels::new(-80.0, -10.0, 2.0, true);
        assert_eq!(
            neg.set_scene(&ConjSceneObs {
                z_fg_um: 5.0,
                sigma_fg_um: 12.0,
                z_bg_um: 25.0,
                p_bimodal: 0.2,
                p_spec_lowt: 0.1,
                conf: 0.8,
                fg9: [1.0; CONJ_FG_TILES],
                scene_sig: None,
                uses_phase: false,
            }),
            AfqwFusionDecision::Accepted
        );
        neg.set_cdaf_peak(0.0, 4.0, 5.0);
        let pn = neg.posterior(10.0, 20.0).unwrap();
        assert!(pn.map_z_um.is_finite() && pn.map_z_um <= -10.0);
    }

    #[test]
    fn dfd_veto_never_double_increments_and_no_pdaf_guards_unconfirmed_d2_and_shrinkage() {
        use crate::bayes::park::{
            PreS1ParkMode, PreS1SceneCandidate, PreS1SceneQuality, PreS1ShrinkageConfig,
        };
        use crate::types::ControllerContext;

        // 1. P3-2 regression: dark outer-37% step passing BOTH `dfd_direct_ready` and
        //    `dfd_post_ready` with `pol_veto` increments `policy_vetoes` strictly once.
        let prof = &profiles::RICOH_GR4;
        let mut ctrl = BayesAfController::for_profile_alpha(prof, 0.55);
        ctrl.set_conj_bracket(ConjBracketMode::Full);
        ctrl.set_conj_neural_channels(false, true);
        let ctx = ControllerContext::new(prof).with_aperture(prof.lens.min_f_number);
        ctrl.init_for_context(&ctx, true);
        let p0 = prof.actuator().infinity_pos_steps + 20;
        if let Some(ref mut cj) = ctrl.conj {
            cj.dfd_probes = 4;
        }
        assert_eq!(
            ctrl.stage_conj_dfd(ConjDfdObs {
                defocus_um: 2.0,
                sigma_um: 4.0,
                is_3frame: true,
                supersedes_prev_d2: false,
                mixed_flank: false,
                p_valid: 0.92,
                lash_cue: None,
                uses_phase: false,
            }),
            AfqwFusionDecision::Accepted
        );
        let mut f_dark = mk_test_frame(1, p0, false, 0.0, 50.0);
        f_dark.obs.ev = -3.5;
        assert!(ctrl.prepare_conj_step(&f_dark, true));
        assert!(ctrl.stage_conj_policy(
            NeuralPolicyHint {
                p_hit_lock: 0.25,
                p_fl_lock: 0.85,
                p_hit_verify: 0.20,
                p_fl_verify: 0.30,
                pred_verify_dt_ms: 60.0,
            },
            0.0,
        ));
        let cmd = FrameAfController::on_s1(&mut ctrl, Some(&f_dark));
        assert!(
            !matches!(
                cmd,
                FrameAfCommand::Finish(AfStatus::Locked)
                    | FrameAfCommand::MoveAndFinish {
                        status: AfStatus::Locked,
                        ..
                    }
            ),
            "vetoed dfd lock must not commit: {cmd:?}"
        );
        assert_eq!(ctrl.conj_stats().unwrap().policy_vetoes, 1);

        // 2. `no_pdaf_guard` blocks unconfirmed near-biased `D2-U` commits even at tight sigma
        //    and flags `dfd_ambiguity_guards` when CDAF contrast contradicts positive near-bias.
        let mut gc = BayesAfController::for_profile_alpha(prof, 0.55);
        gc.set_conj_bracket_with_schedule(
            ConjBracketMode::Full,
            ConjScheduleConfig {
                no_pdaf_guard: true,
                sp_1step_guard: true,
                ..ConjScheduleConfig::default()
            },
        );
        gc.set_conj_neural_channels(false, true);
        gc.init_for_context(&ctx, true);
        let mut f_a = mk_test_frame(1, p0, false, 0.0, 50.0);
        f_a.obs.ev = -3.5;
        f_a.obs.cdaf.fv_hi = 0.080;
        f_a.obs.cdaf.noise_floor_est = 0.002;
        assert_eq!(
            gc.stage_conj_dfd(ConjDfdObs {
                defocus_um: 90.0,
                sigma_um: 55.0,
                is_3frame: false,
                supersedes_prev_d2: false,
                mixed_flank: false,
                p_valid: 0.65,
                lash_cue: None,
                uses_phase: false,
            }),
            AfqwFusionDecision::Accepted
        );
        let cmd_a = FrameAfController::on_s1(&mut gc, Some(&f_a));
        let p1 = match cmd_a {
            FrameAfCommand::MoveTo { target_pulse, .. }
            | FrameAfCommand::MoveVia { target_pulse, .. } => target_pulse,
            other => panic!("expected MoveTo/MoveVia near-flank probe from {p0}, got {other:?}"),
        };
        assert!(
            p1 > p0,
            "expected near-flank probe move from {p0}, got {cmd_a:?}"
        );
        // Step nearer (`p1 > p0`), contrast drops sharply, yet `D2-U` predicts `+40 um` nearer!
        assert_eq!(
            gc.stage_conj_dfd(ConjDfdObs {
                defocus_um: 40.0,
                sigma_um: 5.0,
                is_3frame: false,
                supersedes_prev_d2: false,
                mixed_flank: false,
                p_valid: 0.72,
                lash_cue: None,
                uses_phase: false,
            }),
            AfqwFusionDecision::Accepted
        );
        let mut f_b = mk_test_frame(2, p1, false, 0.0, 50.0);
        f_b.obs.ev = -3.5;
        f_b.obs.timestamp_ms = 35.0;
        f_b.obs.cdaf.fv_hi = 0.020;
        f_b.obs.cdaf.noise_floor_est = 0.002;
        let cmd_b = FrameAfController::step(&mut gc, &f_b);
        assert!(gc.conj_stats().unwrap().dfd_ambiguity_guards >= 1);
        assert!(gc.conj_regime_flags().unwrap().0);
        assert!(!matches!(
            cmd_b,
            FrameAfCommand::Finish(AfStatus::Locked)
                | FrameAfCommand::MoveAndFinish {
                    status: AfStatus::Locked,
                    ..
                }
        ));

        // 3. `PreS1ParkPrior::shrink_scene` across all 8 built-in profiles: falls back cleanly
        //    to exact optics park when `Scene` has wide/bimodal/upper-tail uncertainty, and
        //    blends smoothly between `z_park_um` and `z_scene_um` when `Scene` is sharp.
        let scfg = PreS1ShrinkageConfig::balanced();
        assert!(scfg.is_valid());
        for p in profiles::ALL {
            let stroke = p.actuator().usable_stroke_steps().max(10) as f64
                * p.lens.image_plane_um_per_step.max(1.0);
            let rc = p.lens.critical_half_dof_um(p.lens.min_f_number).max(1.0);
            for mode in [
                PreS1ParkMode::Hyperfocal,
                PreS1ParkMode::ExpectedTravel,
                PreS1ParkMode::LogDistance,
            ] {
                let pr = mode
                    .prior_for_lens(&p.lens, p.lens.min_f_number, stroke)
                    .unwrap();
                // Wide H3 uncertainty (> b_um) -> exact fallback to z_park_um!
                let fb = pr.shrink_scene(
                    &PreS1SceneCandidate {
                        z_scene_um: (pr.z_park_um + 12.0 * rc).min(stroke),
                        b_scene_um: pr.b_um * 1.15,
                        max_scene_sigma_um: stroke,
                        quality: PreS1SceneQuality::UNIT,
                        has_pdaf: false,
                        r_crit_um: rc,
                        stroke_um: stroke,
                    },
                    &scfg,
                );
                assert!(!fb.used_scene && (fb.target_z_um - pr.z_park_um).abs() < 1e-12);
                // Bimodal/specular scene on `!has_pdaf` -> exact fallback to z_park_um!
                let fb_bim = pr.shrink_scene(
                    &PreS1SceneCandidate {
                        z_scene_um: (pr.z_park_um + 12.0 * rc).min(stroke),
                        b_scene_um: pr.b_um * 0.68,
                        max_scene_sigma_um: stroke,
                        quality: PreS1SceneQuality {
                            conf: 0.55,
                            p_bimodal: 0.75,
                            p_spec_lowt: 0.50,
                        },
                        has_pdaf: false,
                        r_crit_um: rc,
                        stroke_um: stroke,
                    },
                    &scfg,
                );
                assert!(!fb_bim.used_scene);
                // High-precision confident non-bimodal scene -> strict shrinkage in (z_0, z_s)!
                let z_sharp = (pr.z_park_um + (8.0 * rc).max(0.85 * pr.b_um)).min(0.95 * stroke);
                if z_sharp > pr.z_park_um + (4.0 * rc).max(0.45 * pr.b_um) {
                    let sh = pr.shrink_scene(
                        &PreS1SceneCandidate {
                            z_scene_um: z_sharp,
                            b_scene_um: pr.b_um * 0.30,
                            max_scene_sigma_um: stroke,
                            quality: PreS1SceneQuality {
                                conf: 0.95,
                                p_bimodal: 0.02,
                                p_spec_lowt: 0.02,
                            },
                            has_pdaf: false,
                            r_crit_um: rc,
                            stroke_um: stroke,
                        },
                        &scfg,
                    );
                    assert!(sh.used_scene);
                    assert!(sh.target_z_um > pr.z_park_um && sh.target_z_um < z_sharp);
                    assert!(
                        sh.b_eff_um < pr.b_um && sh.scene_weight > 0.0 && sh.scene_weight < 1.0
                    );
                }
            }
        }
    }

    #[test]
    fn default_off_bracket_rat_1135_and_audit_extend_invariants() {
        use crate::types::ControllerContext;

        let prof = &profiles::RICOH_GR4;
        let ctx = ControllerContext::new(prof).with_aperture(prof.lens.min_f_number);

        // 1. Default-off `no_pdaf_guard = false` preserves exact `71362855` `rat_hi >= 1.13`
        //    (`rat_hi = 1.135`, `snr_hi = 16.875`, `alpha = 0.25` so `np_s = 0.0`), while
        //    opt-in `no_pdaf_guard = true` rejects `1.135 < 1.14` on phase-free ROIs.
        let run_rat = |guard: bool| -> bool {
            let mut c = BayesAfController::for_profile_alpha(prof, 0.25);
            c.set_conj_bracket_with_schedule(
                ConjBracketMode::Full,
                ConjScheduleConfig {
                    no_pdaf_guard: guard,
                    ..ConjScheduleConfig::default()
                },
            );
            c.init_for_context(&ctx, true);
            {
                let cj = c.conj.as_mut().unwrap();
                cj.bracket.active = true;
                cj.bracket.len = 3;
                cj.bracket.z_pts[..3].copy_from_slice(&[0.0, 140.0, 280.0]);
                // After appending `(420.0, 1.010)`: min_hi = 1.000, pk_hi = 1.135 -> rat_hi = 1.135,
                // max_sd = 0.008 -> snr_hi = 16.875 in `[11.5, 24.0)`. Set `fv_lo` flat so the
                // decision exercises `conf_hi`'s `rat_mid_floor` (`1.13` vs `1.14 + 0.05 * np_s`).
                cj.bracket.fv_hi[..3].copy_from_slice(&[1.000, 1.070, 1.135]);
                cj.bracket.fv_lo[..3].copy_from_slice(&[1.000; 3]);
                cj.bracket.sd_hi[..3].copy_from_slice(&[0.008; 3]);
                cj.bracket.sd_lo[..3].copy_from_slice(&[0.008; 3]);
                cj.bracket.has_tiles = false;
                cj.bracket.end_z_um = 400.0;
                cj.bracket.fg_checked = true;
                cj.bracket.drops = 2;
            }
            let mut s = mk_test_frame(4, prof.actuator().infinity_pos_steps, false, 0.0, 50.0)
                .obs
                .cdaf;
            s.noise_floor_est = 1e-6;
            s.luma = 0.4;
            s.detail = Some(crate::types::CdafDetail {
                fv_hi_h: 1.010,
                fv_hi_v: 1.010,
                fv_lo_h: 1.000,
                fv_lo_v: 1.000,
                noise_floor_lo_est: 1e-6,
                noise_sd_hi_est: 0.008,
                noise_sd_lo_est: 0.008,
                tile_fv_hi: [1.010; MAX_ZONE_TILES],
                tile_fv_lo: [1.000; MAX_ZONE_TILES],
                tile_noise_floor: [1e-6; MAX_ZONE_TILES],
                tile_clipped_frac: [0.0; MAX_ZONE_TILES],
                luma_p99: 0.5,
                noise_sigma_est: 0.004,
                clipped_fraction: 0.0,
            });
            matches!(
                c.eval_conj_bracket_sample(&s, 8.0, 420.0, true),
                BracketOutcome::Lock { .. }
            )
        };
        assert!(
            run_rat(false),
            "default-off must accept rat_hi=1.135 @ snr_hi=16.875 (exact 71362855)"
        );
        assert!(
            !run_rat(true),
            "no_pdaf_guard=true must reject weak rat_hi=1.135 on !has_pdaf"
        );

        // 2. Continuous-alpha parity between `conj_prefers_direct_bracket` and `direct_np_bracket`.
        for (ev, a, want) in [
            (4.0, 0.06, false),
            (4.0, 0.08, true),
            (-1.5, 0.13, false),
            (-1.5, 0.14, true),
        ] {
            let mut c = BayesAfController::for_profile_alpha(prof, a);
            c.set_conj_bracket_with_schedule(
                ConjBracketMode::Full,
                ConjScheduleConfig {
                    no_pdaf_guard: true,
                    ..ConjScheduleConfig::default()
                },
            );
            c.init_for_context(&ctx, true);
            let mut f = mk_test_frame(0, prof.actuator().infinity_pos_steps, false, 0.0, 50.0);
            f.obs.ev = ev;
            assert_eq!(c.conj_prefers_direct_bracket(&f), want, "ev={ev} a={a}");
        }

        // 3. `audit_conj_bracket_lock` foreground-extension path increments `policy_refines`
        //    on a real forward `MoveTo` and does NOT increment `policy_refines` (or leave
        //    `bracket.active = true`) when already clamped at the near rail.
        let veto_hint = NeuralPolicyHint {
            p_hit_lock: 0.10,
            p_fl_lock: 0.85,
            p_hit_verify: 0.80,
            p_fl_verify: 0.05,
            pred_verify_dt_ms: 40.0,
        };
        let lock_info = ConjBracketLockInfo {
            z_lock_um: 120.0,
            sig_um: 25.0,
            pk_ratio: 1.25,
            prom_snr: 14.0,
            nb_snr: 18.0,
            is_lo_band: false,
            is_fg_tile: false,
            fg_swept: false,
            center_edge_ratio: 0.25,
            n_pts: 4,
        };
        let mut c = BayesAfController::for_profile_alpha(prof, 0.80);
        c.set_conj_bracket_with_schedule(
            ConjBracketMode::Full,
            ConjScheduleConfig {
                no_pdaf_guard: true,
                ..ConjScheduleConfig::default()
            },
        );
        c.init_for_context(&ctx, true);
        let p0 = prof.actuator().infinity_pos_steps + 10;
        let f = mk_test_frame(1, p0, false, 0.0, 50.0);
        c.last_cmd_pulse = p0;
        {
            let cj = c.conj.as_mut().unwrap();
            cj.last_bracket_lock = Some(lock_info);
            cj.bracket.active = false;
            cj.bracket.fg_checked = false;
            cj.bracket.bim_extend = false;
        }
        let lock_cmd = FrameAfCommand::Finish(AfStatus::Locked);
        let ext = c.audit_conj_bracket_lock(veto_hint, 0.80, &f, lock_cmd);
        assert!(
            matches!(ext, FrameAfCommand::MoveTo { target_pulse, .. } if target_pulse > p0),
            "expected foreground extension MoveTo, got {ext:?}"
        );
        let st = c.conj_stats().unwrap();
        assert_eq!((st.policy_vetoes, st.policy_refines), (1, 1));
        assert!(c.conj.as_ref().unwrap().bracket.active);

        // Rail-clamped case: place `inf_pulse` & `last_cmd_pulse` at near rail so `cur_z == 0`
        // (`can_extend_fg == true`) yet `clamp_cmd_pulse` yields `tgt == last_cmd_pulse`.
        let p_rail = c.clamp_cmd_pulse(i32::MAX / 2);
        c.inf_pulse = p_rail;
        c.last_cmd_pulse = p_rail;
        {
            let cj = c.conj.as_mut().unwrap();
            cj.last_bracket_lock = Some(lock_info);
            cj.bracket.active = false;
            cj.bracket.fg_checked = false;
            cj.bracket.bim_extend = false;
            cj.stats.policy_vetoes = 0;
            cj.stats.policy_refines = 0;
        }
        let f_rail = mk_test_frame(2, p_rail, false, 0.0, 50.0);
        let clamped = c.audit_conj_bracket_lock(veto_hint, 0.80, &f_rail, lock_cmd);
        assert_eq!(clamped, FrameAfCommand::Finish(AfStatus::SnapFallback));
        let st2 = c.conj_stats().unwrap();
        assert_eq!((st2.policy_vetoes, st2.policy_refines), (1, 0));
        assert!(!c.conj.as_ref().unwrap().bracket.active);
    }
}
