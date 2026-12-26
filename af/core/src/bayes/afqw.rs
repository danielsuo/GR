//! Optional, fail-closed, camera-agnostic `#![no_std]` Bayesian fusion hooks for
//! calibrated `AFQW v1` neural observations (`H1_split_pupil`, `H2_defocus`,
//! `H3_scene`).
//!
//! When [`BayesAfController`] has no [`AfqwFusionConfig`] attached
//! (`afqw == None`, the default), every hook is strictly bypassed so zero-ML
//! behavior remains bit-identical to `d5b03e0`.

use core::f64::consts::PI;

use serde::{Deserialize, Serialize};

#[cfg(not(feature = "std"))]
use crate::math::FloatExt;
use crate::math::{exp_f64, lgamma_f64, ln_f64};

use super::{log_mix, BayesPosterior1D, BAYES_GRID_BINS};

#[cfg(feature = "alloc")]
use super::controller::{BayesAfController, VelocityTracker};
#[cfg(feature = "alloc")]
use super::{
    pre_trigger_move_energy, AfFrameObs, AfStatus, FrameAfCommand, MotorDir, PreTriggerMotorCmd,
    GYRO_PAN_GATE_RAD_S, PRE_TRIGGER_DUTY_WINDOW_MS, PRE_TRIGGER_MAX_DUTY,
    PRE_TRIGGER_MIN_PERIOD_MS, PRE_TRIGGER_MIN_STABLE_MS,
};

/// Strict upper bound on any on-S1 calibrated-`sigma` acceptance gate (`< 160 µm`,
/// addressing the `AF-GATE-2` `160 µm` host-gate cliff).
pub const AFQW_ON_S1_SIGMA_HARD_CAP_UM: f64 = 159.0;
/// Number of cells in the `4x4` causal low-frequency luma scene signature.
pub const AFQW_SCENE_SIG_CELLS: usize = 16;

/// Causal neural head family supplying an [`AfqwObservation`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AfqwHeadKind {
    /// `H1_split_pupil`: phase-dependent; strictly disabled when `has_pdaf == false`
    /// or outside PDAF coverage (`outer_37`).
    SplitPupil,
    /// `H2_defocus`: multi-frame defocus/contrast; strictly phase-free.
    Defocus,
    /// `H3_scene`: monocular live-view scene/ROI prior; strictly phase-free.
    Scene,
}

impl AfqwHeadKind {
    #[inline]
    pub const fn allows_phase(self) -> bool {
        matches!(self, Self::SplitPupil)
    }

    #[cfg(feature = "alloc")]
    #[inline]
    const fn slot(self) -> usize {
        match self {
            Self::SplitPupil => 0,
            Self::Defocus => 1,
            Self::Scene => 2,
        }
    }
}

/// Heavy-tailed heteroscedastic likelihood family for [`AfqwObservation`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum AfqwLikelihoodKind {
    /// `p(z) = (1 / (2 s)) exp(-|z - mu| / s)`.
    Laplace,
    /// Student-t with `df > 1.0` degrees of freedom and scale `s = b_cal / mad_factor`.
    StudentT { df: f64 },
}

impl AfqwLikelihoodKind {
    #[inline]
    pub fn is_valid(self) -> bool {
        match self {
            Self::Laplace => true,
            Self::StudentT { df } => df.is_finite() && df > 1.0,
        }
    }

    /// Exact `ln(Z)` where `Z = integral_{-inf}^{inf} kernel(u) du` for unit scale.
    #[inline]
    pub fn log_normalizer(self) -> f64 {
        match self {
            Self::Laplace => core::f64::consts::LN_2,
            Self::StudentT { df } => {
                let nu = df.max(1.000_1);
                0.5 * ln_f64(nu * PI) + lgamma_f64(0.5 * nu) - lgamma_f64(0.5 * (nu + 1.0))
            }
        }
    }

    /// Unnormalized `ln kernel(u)` at standardized residual `u = (z - mu) / s`.
    #[inline]
    pub fn log_kernel(self, u: f64) -> f64 {
        match self {
            Self::Laplace => -u.abs(),
            Self::StudentT { df } => {
                let nu = df.max(1.000_1);
                -0.5 * (nu + 1.0) * ln_f64(1.0 + (u * u) / nu)
            }
        }
    }

    /// Effective Gaussian-equivalent standard deviation for precision tracking.
    #[inline]
    pub fn equiv_sigma_um(self, scale_um: f64) -> f64 {
        match self {
            Self::Laplace => scale_um * core::f64::consts::SQRT_2,
            Self::StudentT { df } if df > 2.2 => scale_um * (df / (df - 2.0)).sqrt(),
            Self::StudentT { .. } => scale_um * 3.3,
        }
    }
}

/// Compact, phase-free, `#![no_std]` causal scene signature used to invalidate
/// stale pre-S1 neural priors immediately on brightness or structure jumps.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AfqwSceneSignature {
    /// Mean normalized luma in `[0, 1]`.
    pub mean_luma: f64,
    /// Mean squared normalized spatial gradient energy (`>= 0`).
    pub grad_energy: f64,
    /// Scene exposure value (`EV100`).
    pub ev: f64,
    /// `4x4` low-frequency luma grid in `[0, 1]` (row-major; insensitive to
    /// moderate defocus changes on the same scene, sensitive to reframing).
    pub grid: [f32; AFQW_SCENE_SIG_CELLS],
}

impl AfqwSceneSignature {
    /// Builds a signature from a row-major `u8` luma image (`width, height >= 4`).
    pub fn from_luma_u8(luma: &[u8], width: usize, height: usize, ev: f64) -> Option<Self> {
        if width < 4 || height < 4 || !ev.is_finite() {
            return None;
        }
        let need = width.checked_mul(height)?;
        if luma.len() < need {
            return None;
        }
        let mut grid = [0.0_f32; AFQW_SCENE_SIG_CELLS];
        let mut sum_all = 0.0_f64;
        for gy in 0..4 {
            let y0 = gy * height / 4;
            let y1 = ((gy + 1) * height / 4).max(y0 + 1).min(height);
            for gx in 0..4 {
                let x0 = gx * width / 4;
                let x1 = ((gx + 1) * width / 4).max(x0 + 1).min(width);
                let mut acc = 0u64;
                let mut cnt = 0u64;
                for y in y0..y1 {
                    let row = &luma[y * width + x0..y * width + x1];
                    for &v in row {
                        acc += u64::from(v);
                    }
                    cnt += (x1 - x0) as u64;
                }
                let m = (acc as f64) / ((cnt.max(1) as f64) * 255.0);
                grid[gy * 4 + gx] = m as f32;
                sum_all += m;
            }
        }
        let mean_luma = sum_all / (AFQW_SCENE_SIG_CELLS as f64);
        // Compute coarse low-frequency gradient energy on the 4x4 grid so
        // reframing and flat<->textured swaps show up without false-firing on defocus.
        let mut g_sum = 0.0_f64;
        let mut g_cnt = 0u32;
        for gy in 0..4 {
            for gx in 0..4 {
                let c = f64::from(grid[gy * 4 + gx]);
                if gx + 1 < 4 {
                    let dx = f64::from(grid[gy * 4 + gx + 1]) - c;
                    g_sum += dx * dx;
                    g_cnt += 1;
                }
                if gy + 1 < 4 {
                    let dy = f64::from(grid[(gy + 1) * 4 + gx]) - c;
                    g_sum += dy * dy;
                    g_cnt += 1;
                }
            }
        }
        let grad_energy = g_sum / f64::from(g_cnt.max(1));
        Some(Self {
            mean_luma,
            grad_energy,
            ev,
            grid,
        })
    }

    /// Validates and wraps a pre-computed causal scene signature.
    pub fn from_summary(
        mean_luma: f64,
        grad_energy: f64,
        ev: f64,
        grid: [f32; AFQW_SCENE_SIG_CELLS],
    ) -> Option<Self> {
        if !mean_luma.is_finite()
            || !grad_energy.is_finite()
            || grad_energy < 0.0
            || !ev.is_finite()
            || grid.iter().any(|v| !v.is_finite())
        {
            return None;
        }
        Some(Self {
            mean_luma,
            grad_energy,
            ev,
            grid,
        })
    }

    #[inline]
    pub fn is_finite(&self) -> bool {
        self.mean_luma.is_finite()
            && self.grad_energy.is_finite()
            && self.grad_energy >= 0.0
            && self.ev.is_finite()
            && self.grid.iter().all(|v| v.is_finite())
    }

    /// Returns `true` when brightness, EV, or `4x4` spatial structure shifted
    /// enough to indicate a scene change / reframe / target jump.
    pub fn is_scene_jump(&self, other: &Self, cfg: &AfqwFusionConfig) -> bool {
        if !self.is_finite() || !other.is_finite() {
            return true;
        }
        if (self.mean_luma - other.mean_luma).abs() > cfg.scene_jump_luma_abs {
            return true;
        }
        if (self.ev - other.ev).abs() > cfg.scene_jump_ev {
            return true;
        }
        let mut l1 = 0.0_f64;
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for i in 0..AFQW_SCENE_SIG_CELLS {
            let a = f64::from(self.grid[i]) - self.mean_luma;
            let b = f64::from(other.grid[i]) - other.mean_luma;
            l1 += (a - b).abs();
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        let mean_l1 = l1 / (AFQW_SCENE_SIG_CELLS as f64);
        if mean_l1 > cfg.scene_jump_grid_l1 {
            return true;
        }
        let min_var = 1e-3 * (AFQW_SCENE_SIG_CELLS as f64);
        if na > min_var && nb > min_var {
            let cos = dot / (na * nb).sqrt();
            if cos < cfg.scene_jump_min_cos {
                return true;
            }
        }
        let log_g = ln_f64((self.grad_energy + 1e-4) / (other.grad_energy + 1e-4)).abs();
        log_g > cfg.scene_jump_log_grad
    }
}

/// One causal, calibrated neural observation produced from live sensor data.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AfqwObservation {
    pub head: AfqwHeadKind,
    /// Predicted signed defocus `z_subj - z_opt_nom` in micrometers.
    pub mu_defocus_um: f64,
    /// Calibrated Laplace-MAD-equivalent uncertainty `b_cal_um` (`> 0`, `µm`).
    pub sigma_cal_um: f64,
    /// Distribution scale parameter (`b_cal_um / mad_factor` for Student-t,
    /// `b_cal_um` for Laplace; `> 0`, `µm`).
    pub scale_um: f64,
    pub likelihood: AfqwLikelihoodKind,
    /// Whether the active ROI lies inside hardware PDAF coverage (required for `H1`).
    pub in_pdaf_region: bool,
    /// Provenance flag: `true` if any phase channel was consumed (rejected on `H2`/`H3`).
    pub uses_phase: bool,
    /// Frame timestamp in milliseconds.
    pub timestamp_ms: f64,
    /// Optional causal phase-free scene signature for target-jump invalidation.
    pub scene_sig: Option<AfqwSceneSignature>,
}

impl AfqwObservation {
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.mu_defocus_um.is_finite()
            && self.sigma_cal_um.is_finite()
            && self.sigma_cal_um > 0.0
            && self.scale_um.is_finite()
            && self.scale_um > 0.0
            && self.timestamp_ms.is_finite()
            && self.likelihood.is_valid()
            && self.scene_sig.is_none_or(|s| s.is_finite())
    }
}

/// Typed audit outcome for every staged/evaluated [`AfqwObservation`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AfqwFusionDecision {
    Accepted,
    Disabled,
    InvalidValue,
    PhaseLeakage,
    NoPdafCoverage,
    WrongHeadForPreS1,
    PreS1Disabled,
    AlreadyMoved,
    GyroPan,
    SceneJump,
    NotYetStable,
    Refractory,
    ClassicalPhasePreferred,
    SigmaTooWide,
    UninformativeVsPosterior,
    BelowEnergyDeadband,
    DutyBudgetExceeded,
}

/// Configuration for optional `AFQW v1` pre-S1 and on-S1 Bayesian fusion.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AfqwFusionConfig {
    pub enable_pre_s1_scene: bool,
    pub enable_on_s1_split_pupil: bool,
    pub enable_on_s1_defocus: bool,
    pub enable_on_s1_scene: bool,
    /// Maximum calibrated `b_cal_um` allowed to trigger a pre-S1 `H3_scene` move.
    pub pre_s1_max_sigma_um: f64,
    /// Minimum `|dz| / b_eff` ratio before pre-S1 `H3_scene` actuates.
    pub pre_s1_min_snr_dz: f64,
    /// Minimum `|dz| / r_crit_um` deadband before pre-S1 `H3_scene` actuates.
    pub pre_s1_min_deadband_dof: f64,
    /// Minimum posterior entropy contraction `ln(prior_mad / b_eff)` (nats) for pre-S1.
    pub pre_s1_min_info_gain_nats: f64,
    /// Minimum expected post-S1 latency saved per expected net-extra motor `mWh`
    /// (`3600.0 ms/mWh == 1.0 ms/mJ`, matching the `500 ms / 500 mJ` 3D-HV slope).
    pub pre_s1_min_saved_ms_per_extra_mwh: f64,
    /// Only pay anti-backlash `Near`-flank pullback energy during pre-S1 when
    /// `b_eff <= pre_s1_seat_max_sigma_dof * r_crit_um`.
    pub pre_s1_seat_max_sigma_dof: f64,
    /// Upper cap on on-S1 adaptive `sigma_cal` gate (hard-clamped `< 160 µm`).
    pub on_s1_sigma_cap_um: f64,
    /// Whether an accepted pre-S1 `H3_scene` prior may retain a soft, non-locking
    /// directional/EIG guide into S1 (flushed immediately on pan or scene jump).
    pub retain_pre_s1_soft_prior: bool,
    /// Absolute normalized luma jump threshold invalidating pre-S1 neural state.
    pub scene_jump_luma_abs: f64,
    /// Absolute `EV100` jump threshold invalidating pre-S1 neural state.
    pub scene_jump_ev: f64,
    /// Mean-centered `4x4` luma grid L1 jump threshold.
    pub scene_jump_grid_l1: f64,
    /// Minimum mean-centered `4x4` luma grid cosine similarity (when textured).
    pub scene_jump_min_cos: f64,
    /// Maximum `|ln((g1 + 1e-4) / (g2 + 1e-4))|` coarse-gradient jump.
    pub scene_jump_log_grad: f64,
}

impl Default for AfqwFusionConfig {
    fn default() -> Self {
        Self::balanced()
    }
}

impl AfqwFusionConfig {
    /// Balanced energy-aware default (`1.0 ms/mJ` 3D-HV break-even deadband).
    pub const fn balanced() -> Self {
        Self {
            enable_pre_s1_scene: true,
            enable_on_s1_split_pupil: true,
            enable_on_s1_defocus: true,
            enable_on_s1_scene: true,
            pre_s1_max_sigma_um: 220.0,
            pre_s1_min_snr_dz: 1.10,
            pre_s1_min_deadband_dof: 1.50,
            pre_s1_min_info_gain_nats: 0.35,
            pre_s1_min_saved_ms_per_extra_mwh: 3_600.0,
            pre_s1_seat_max_sigma_dof: 1.50,
            on_s1_sigma_cap_um: 120.0,
            retain_pre_s1_soft_prior: true,
            scene_jump_luma_abs: 0.12,
            scene_jump_ev: 1.0,
            scene_jump_grid_l1: 0.10,
            scene_jump_min_cos: 0.65,
            scene_jump_log_grad: 2.5,
        }
    }

    /// Stricter energy-saving pre-S1 deadband (`2.0 ms/mJ`, high-confidence long slews only).
    pub const fn energy_saving() -> Self {
        Self {
            pre_s1_max_sigma_um: 160.0,
            pre_s1_min_snr_dz: 1.60,
            pre_s1_min_deadband_dof: 2.50,
            pre_s1_min_info_gain_nats: 0.60,
            pre_s1_min_saved_ms_per_extra_mwh: 7_200.0,
            ..Self::balanced()
        }
    }

    /// Faster pre-S1 deadband (`0.5 ms/mJ`) for latency-first Pareto points.
    pub const fn fast() -> Self {
        Self {
            pre_s1_max_sigma_um: 240.0,
            pre_s1_min_snr_dz: 0.85,
            pre_s1_min_deadband_dof: 1.00,
            pre_s1_min_info_gain_nats: 0.20,
            pre_s1_min_saved_ms_per_extra_mwh: 1_800.0,
            ..Self::balanced()
        }
    }

    /// Adaptive on-S1 calibrated-`sigma` acceptance gate (`µm`), strictly
    /// `< 160.0 µm`, scaling with `dof_half_um` and tightening as `alpha -> 1`.
    pub fn on_s1_sigma_gate_um(&self, head: AfqwHeadKind, dof_half_um: f64, alpha: f64) -> f64 {
        let a = if alpha.is_finite() {
            alpha.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let dof = if dof_half_um.is_finite() {
            dof_half_um.max(1.0)
        } else {
            1.0
        };
        let user_cap = if self.on_s1_sigma_cap_um.is_finite() {
            self.on_s1_sigma_cap_um
                .clamp(0.0, AFQW_ON_S1_SIGMA_HARD_CAP_UM)
        } else {
            0.0
        };
        let (mult, floor, head_cap) = match head {
            AfqwHeadKind::SplitPupil => (2.8 - 1.2 * a, 18.0, 120.0),
            AfqwHeadKind::Defocus => (2.6 - 1.2 * a, 16.0, 110.0),
            AfqwHeadKind::Scene => (2.2 - 1.0 * a, 16.0, 96.0),
        };
        (dof * mult).max(floor).min(head_cap).min(user_cap)
    }

    #[cfg(feature = "alloc")]
    #[inline]
    const fn on_s1_enabled(&self, head: AfqwHeadKind) -> bool {
        match head {
            AfqwHeadKind::SplitPupil => self.enable_on_s1_split_pupil,
            AfqwHeadKind::Defocus => self.enable_on_s1_defocus,
            AfqwHeadKind::Scene => self.enable_on_s1_scene,
        }
    }
}

/// Exact Laplace expected absolute-defocus reduction `E[|Z - z_cur|] - E[|Z - mu|]`
/// for `Z ~ Laplace(mu, b)` at distance `d = |mu - z_cur|`:
/// `d - b * (1 - exp(-d / b))` (always in `[0, d]`).
#[inline]
pub fn expected_laplace_dist_gain_um(d_um: f64, b_um: f64) -> f64 {
    if !d_um.is_finite() || !b_um.is_finite() || d_um <= 0.0 || b_um <= 0.0 {
        return 0.0;
    }
    let u = d_um / b_um;
    let one_minus_exp = if u > 40.0 { 1.0 } else { 1.0 - exp_f64(-u) };
    (d_um - b_um * one_minus_exp).clamp(0.0, d_um)
}

/// Per-episode telemetry counters for `AFQW v1` fusion (zero-heap).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AfqwFusionStats {
    pub pre_s1_moves: u16,
    pub pre_s1_deadband_skips: u16,
    pub pre_s1_sigma_skips: u16,
    pub pre_s1_flushes: u16,
    pub on_s1_accepted: [u16; 3],
    pub on_s1_rejected: [u16; 3],
    pub guided_hops: u16,
    pub last_decision: Option<AfqwFusionDecision>,
}

/// Parameters for [`BayesPosterior1D::update_heteroscedastic`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeteroscedasticUpdate {
    pub z_meas_um: f64,
    pub scale_um: f64,
    pub likelihood: AfqwLikelihoodKind,
    pub outlier_floor: f64,
    pub info_weight: f64,
    /// When `true`, also updates the sub-bin precision tracker and `phase_llr_nats`.
    /// Keep `false` for coarse/monocular priors so they guide search without ever
    /// authorizing a blind unverified lock.
    pub update_exact_prec: bool,
}

impl BayesPosterior1D {
    /// Applies a properly normalized Student-t or Laplace likelihood mixed with
    /// a uniform `1 / R` outlier floor across `[z_min_um, z_max_um]`.
    pub fn update_heteroscedastic(&mut self, upd: HeteroscedasticUpdate) {
        if !upd.z_meas_um.is_finite()
            || !upd.scale_um.is_finite()
            || upd.scale_um <= 0.0
            || !upd.info_weight.is_finite()
            || upd.info_weight <= 0.0
            || !upd.likelihood.is_valid()
        {
            return;
        }
        let sc = upd.scale_um.max(1.5);
        let eff_sc = sc.max(0.58 * self.dz_um);
        let inv_sc = 1.0 / eff_sc;
        let grid_span = (self.z_max_um - self.z_min_um).max(self.dz_um);
        let log_z = upd.likelihood.log_normalizer();
        let inlier_log_norm = (ln_f64(grid_span / eff_sc) - log_z).max(0.0);
        let eps = if upd.outlier_floor.is_finite() {
            upd.outlier_floor.clamp(1e-4, 0.50)
        } else {
            0.25
        };
        let log_eps = ln_f64(eps);
        let w = upd.info_weight.clamp(0.01, 1.0);
        let mut peak_add = 0.0_f64;
        for i in 0..BAYES_GRID_BINS {
            let u = (self.bin_z(i) - upd.z_meas_um) * inv_sc;
            let core = inlier_log_norm + upd.likelihood.log_kernel(u);
            let add = w * (log_mix(1.0 - eps, core, log_eps) - log_eps);
            if add > peak_add {
                peak_add = add;
            }
            self.log_phase[i] += add;
        }
        if upd.update_exact_prec {
            self.phase_llr_nats = (self.phase_llr_nats + peak_add.max(0.0)).min(80.0);
            let sig = upd.likelihood.equiv_sigma_um(sc).max(1.5);
            let prec_add = w / (sig * sig);
            if self.exact_prec > 1e-12 {
                let mu_prev = self.exact_prec_z / self.exact_prec;
                let var_prev = 1.0 / self.exact_prec;
                let innov2 = (upd.z_meas_um - mu_prev).powi(2) / (var_prev + sig * sig / w);
                if innov2 > 6.25 {
                    let keep = (3.0 / (3.0 + innov2)).clamp(0.08, 1.0);
                    self.exact_prec *= keep;
                    self.exact_prec_z = self.exact_prec * mu_prev;
                }
            }
            self.exact_prec += prec_add;
            self.exact_prec_z += prec_add * upd.z_meas_um;
        }
        self.normalize_phase();
    }
}

#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy)]
struct SoftPrior {
    z_um: f64,
    b_eff_um: f64,
    scale_um: f64,
    likelihood: AfqwLikelihoodKind,
}

#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy)]
pub(super) struct AfqwFusionState {
    pub(super) cfg: AfqwFusionConfig,
    pub(super) staged_pre_s1: Option<AfqwObservation>,
    staged_on_s1: [Option<AfqwObservation>; 3],
    staged_scene_sig: Option<AfqwSceneSignature>,
    last_scene_sig: Option<AfqwSceneSignature>,
    last_pre_s1_ev: Option<f64>,
    last_pre_s1_luma: Option<f64>,
    pre_s1_prior: Option<SoftPrior>,
    pub(super) pre_s1_moved_by_afqw: bool,
    pub(super) pre_s1_flushed: bool,
    pub(super) neural_guide: Option<(f64, f64)>,
    neural_hop_used: bool,
    neural_hops_taken: u8,
    pub(super) guard: Option<NeuralCommitGuard>,
    staged_policy: Option<NeuralPolicyHint>,
    policy_defers_used: u8,
    pre_s1_neural_moves: u8,
    pub(super) guard_stats: NeuralGuardStats,
    pub(super) stats: AfqwFusionStats,
}

#[cfg(feature = "alloc")]
impl AfqwFusionState {
    pub(super) fn new(cfg: AfqwFusionConfig) -> Self {
        Self {
            cfg,
            staged_pre_s1: None,
            staged_on_s1: [None; 3],
            staged_scene_sig: None,
            last_scene_sig: None,
            last_pre_s1_ev: None,
            last_pre_s1_luma: None,
            pre_s1_prior: None,
            pre_s1_moved_by_afqw: false,
            pre_s1_flushed: false,
            neural_guide: None,
            neural_hop_used: false,
            neural_hops_taken: 0,
            guard: None,
            staged_policy: None,
            policy_defers_used: 0,
            pre_s1_neural_moves: 0,
            guard_stats: NeuralGuardStats::default(),
            stats: AfqwFusionStats::default(),
        }
    }

    pub(super) fn reset_episode(&mut self) {
        let guard = self.guard;
        *self = Self::new(self.cfg);
        self.guard = guard;
    }

    fn clear_prior_only(&mut self, reason: AfqwFusionDecision) {
        self.staged_pre_s1 = None;
        self.pre_s1_prior = None;
        self.neural_guide = None;
        self.last_scene_sig = None;
        self.last_pre_s1_ev = None;
        self.last_pre_s1_luma = None;
        self.pre_s1_flushed = true;
        self.stats.pre_s1_flushes = self.stats.pre_s1_flushes.saturating_add(1);
        self.stats.last_decision = Some(reason);
    }
}

#[cfg(feature = "alloc")]
impl BayesAfController {
    /// Attaches optional, fail-closed `AFQW v1` neural fusion configuration.
    pub fn with_afqw_fusion(mut self, cfg: AfqwFusionConfig) -> Self {
        self.afqw = Some(AfqwFusionState::new(cfg));
        self
    }

    /// Enables or clears optional `AFQW v1` neural fusion. Passing `None`
    /// restores exact zero-ML `d5b03e0` behavior.
    pub fn set_afqw_fusion(&mut self, cfg: Option<AfqwFusionConfig>) {
        self.afqw = cfg.map(AfqwFusionState::new);
    }

    /// Returns current per-episode `AFQW v1` fusion telemetry (if enabled).
    #[inline]
    pub fn afqw_stats(&self) -> Option<AfqwFusionStats> {
        self.afqw.as_ref().map(|s| s.stats)
    }

    /// Returns `true` when a pre-S1 neural prior is currently active (unflushed).
    #[inline]
    pub fn has_active_afqw_pre_s1_prior(&self) -> bool {
        self.afqw
            .as_ref()
            .is_some_and(|s| s.pre_s1_prior.is_some() || s.neural_guide.is_some())
    }

    /// Returns the controller's current adaptive on-S1 `sigma_cal` gate (`µm`).
    #[inline]
    pub fn afqw_on_s1_sigma_gate_um(&self, head: AfqwHeadKind) -> Option<f64> {
        self.afqw.as_ref().map(|s| {
            s.cfg
                .on_s1_sigma_gate_um(head, self.r_crit_um, self.cfg.alpha)
        })
    }

    /// Stages a causal phase-free scene signature to be checked on the next
    /// `observe_pre_s1`, `on_s1`, or `step` call.
    pub fn stage_afqw_scene_signature(&mut self, sig: AfqwSceneSignature) {
        if !sig.is_finite() {
            return;
        }
        if let Some(ref mut st) = self.afqw {
            st.staged_scene_sig = Some(sig);
        }
        if let Some(ref mut st) = self.park {
            st.staged_sig = Some(sig);
        }
    }

    /// Stages a pre-S1 monocular `H3_scene` observation to be evaluated inside
    /// the next [`crate::FrameAfController::observe_pre_s1`] call (after
    /// classical PDAF gets first priority).
    pub fn stage_afqw_pre_s1(&mut self, obs: AfqwObservation) -> AfqwFusionDecision {
        let Some(ref mut st) = self.afqw else {
            return AfqwFusionDecision::Disabled;
        };
        if !st.cfg.enable_pre_s1_scene {
            st.stats.last_decision = Some(AfqwFusionDecision::Disabled);
            return AfqwFusionDecision::Disabled;
        }
        if obs.head != AfqwHeadKind::Scene {
            st.stats.last_decision = Some(AfqwFusionDecision::WrongHeadForPreS1);
            return AfqwFusionDecision::WrongHeadForPreS1;
        }
        if obs.uses_phase {
            st.stats.last_decision = Some(AfqwFusionDecision::PhaseLeakage);
            return AfqwFusionDecision::PhaseLeakage;
        }
        if !obs.is_valid() {
            st.stats.last_decision = Some(AfqwFusionDecision::InvalidValue);
            return AfqwFusionDecision::InvalidValue;
        }
        if let Some(sig) = obs.scene_sig {
            st.staged_scene_sig = Some(sig);
        }
        st.staged_pre_s1 = Some(obs);
        AfqwFusionDecision::Accepted
    }

    /// Stages an on-S1 calibrated `H1`/`H2`/`H3` observation to be fused inside
    /// the next `on_s1` or `step` call right after classical assimilation.
    pub fn stage_afqw_observation(&mut self, obs: AfqwObservation) -> AfqwFusionDecision {
        let has_pd_hw = self.profile.phase_detect().is_present();
        let Some(ref mut st) = self.afqw else {
            return AfqwFusionDecision::Disabled;
        };
        let slot = obs.head.slot();
        let reject = |st: &mut AfqwFusionState, r: AfqwFusionDecision| {
            st.stats.on_s1_rejected[slot] = st.stats.on_s1_rejected[slot].saturating_add(1);
            st.stats.last_decision = Some(r);
            r
        };
        if !st.cfg.on_s1_enabled(obs.head) {
            return reject(st, AfqwFusionDecision::Disabled);
        }
        if !obs.head.allows_phase() && obs.uses_phase {
            return reject(st, AfqwFusionDecision::PhaseLeakage);
        }
        if obs.head == AfqwHeadKind::SplitPupil && (!has_pd_hw || !obs.in_pdaf_region) {
            return reject(st, AfqwFusionDecision::NoPdafCoverage);
        }
        if !obs.is_valid() {
            return reject(st, AfqwFusionDecision::InvalidValue);
        }
        if let Some(sig) = obs.scene_sig {
            st.staged_scene_sig = Some(sig);
        }
        st.staged_on_s1[slot] = Some(obs);
        AfqwFusionDecision::Accepted
    }

    /// Immediately invalidates any pre-S1 neural prior and resets stale
    /// pre-pan/pre-jump posterior state when a whip-pan or scene jump occurs.
    pub fn invalidate_afqw_pre_s1(&mut self, reason: AfqwFusionDecision) {
        let had_state = if let Some(ref mut st) = self.afqw {
            let active = st.pre_s1_prior.is_some()
                || st.pre_s1_moved_by_afqw
                || st.neural_guide.is_some()
                || st.last_scene_sig.is_some()
                || st.staged_pre_s1.is_some();
            st.clear_prior_only(reason);
            st.pre_s1_moved_by_afqw = false;
            active
        } else {
            return;
        };
        if had_state {
            self.reset_pre_s1_posterior_on_flush();
        }
        if let Some(ref mut dc) = self.dr_cal {
            dc.clear_prev();
        }
    }

    pub(super) fn reset_pre_s1_posterior_on_flush(&mut self) {
        self.pre_s1.stable_ms = 0.0;
        let (z0, z1) = (self.posterior.z_min_um(), self.posterior.z_max_um());
        self.posterior.reset(z0, z1);
        self.cdaf_len = 0;
        self.phase_hits = 0;
        self.phase_misses = 0;
        self.prev_phase = None;
        self.vel = VelocityTracker::NEW;
        self.sub_mean_um = 0.0;
        self.sub_prec = 0.0;
    }

    /// Checks gyro + brightness/EV + `4x4` scene signature continuity against
    /// the stored pre-S1 anchor; returns `Some(reason)` and flushes on jump.
    pub fn check_afqw_scene_continuity(
        &mut self,
        gyro_omega_rad_s: f64,
        ev: f64,
        mean_luma: f64,
        sig_override: Option<AfqwSceneSignature>,
    ) -> Option<AfqwFusionDecision> {
        let (jump_reason, new_sig) = {
            let st = self.afqw.as_mut()?;
            let sig = sig_override.or_else(|| st.staged_scene_sig.take());
            if gyro_omega_rad_s.is_finite() && gyro_omega_rad_s > GYRO_PAN_GATE_RAD_S {
                (Some(AfqwFusionDecision::GyroPan), sig)
            } else if let (Some(prev), Some(cur)) = (st.last_scene_sig, sig) {
                if prev.is_scene_jump(&cur, &st.cfg) {
                    (Some(AfqwFusionDecision::SceneJump), Some(cur))
                } else {
                    (None, Some(cur))
                }
            } else if let Some(prev_ev) = st.last_pre_s1_ev {
                let ev_jump = ev.is_finite() && (ev - prev_ev).abs() > st.cfg.scene_jump_ev;
                let luma_jump = st.last_pre_s1_luma.is_some_and(|pl| {
                    mean_luma.is_finite()
                        && (mean_luma - pl).abs() > st.cfg.scene_jump_luma_abs * pl.abs().max(1.0)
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
        if let Some(reason) = jump_reason {
            self.invalidate_afqw_pre_s1(reason);
            if let Some(ref mut st) = self.afqw {
                st.last_scene_sig = new_sig;
                if ev.is_finite() {
                    st.last_pre_s1_ev = Some(ev);
                }
                if mean_luma.is_finite() {
                    st.last_pre_s1_luma = Some(mean_luma);
                }
            }
            return Some(reason);
        }
        if let Some(ref mut st) = self.afqw {
            if let Some(s) = new_sig {
                st.last_scene_sig = Some(s);
            }
        }
        None
    }

    /// Evaluates a pre-S1 monocular `H3_scene` observation directly (used by
    /// single-rate [`crate::AfController`] callers and as the fallback inside
    /// [`crate::FrameAfController::observe_pre_s1`]).
    pub fn observe_pre_s1_afqw(
        &mut self,
        obs: &AfqwObservation,
        cur_cmd_pulse: i32,
        cur_dir: MotorDir,
        gyro_omega_rad_s: f64,
        frame_dt_ms: f64,
    ) -> (Option<PreTriggerMotorCmd>, AfqwFusionDecision) {
        let Some(cfg) = self.afqw.as_ref().map(|s| s.cfg) else {
            return (None, AfqwFusionDecision::Disabled);
        };
        if !cfg.enable_pre_s1_scene {
            return self.record_pre_s1_decision(None, AfqwFusionDecision::Disabled);
        }
        if !self.cfg.pre_s1_enabled() {
            return self.record_pre_s1_decision(None, AfqwFusionDecision::PreS1Disabled);
        }
        if obs.head != AfqwHeadKind::Scene {
            return self.record_pre_s1_decision(None, AfqwFusionDecision::WrongHeadForPreS1);
        }
        if obs.uses_phase {
            return self.record_pre_s1_decision(None, AfqwFusionDecision::PhaseLeakage);
        }
        if !obs.is_valid() {
            return self.record_pre_s1_decision(None, AfqwFusionDecision::InvalidValue);
        }
        let omega = if self.profile.imu().present && gyro_omega_rad_s.is_finite() {
            gyro_omega_rad_s
        } else {
            0.0
        };
        let ev = obs.scene_sig.map_or(f64::NAN, |s| s.ev);
        let luma = obs.scene_sig.map_or(f64::NAN, |s| s.mean_luma);
        if let Some(reason) = self.check_afqw_scene_continuity(omega, ev, luma, obs.scene_sig) {
            return (None, reason);
        }
        let dt = if frame_dt_ms.is_finite() {
            frame_dt_ms.clamp(0.0, 500.0)
        } else {
            0.0
        };
        self.pre_s1.last_frame_t_ms = Some(obs.timestamp_ms);
        self.pre_s1.stable_ms += dt;
        self.sync_pose(cur_cmd_pulse, cur_dir);
        let has_pd = self.profile.phase_detect().is_present() && obs.in_pdaf_region;
        self.eval_pre_s1_scene_core(obs, has_pd, ev, luma, dt.max(5.0))
    }

    pub(super) fn try_pre_s1_scene_after_classical(
        &mut self,
        fobs: &AfFrameObs,
        classical_ran: bool,
    ) -> Option<PreTriggerMotorCmd> {
        let obs = self.afqw.as_mut()?.staged_pre_s1.take()?;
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
        let (cmd, _) =
            self.eval_pre_s1_scene_core(&obs, has_pd, fobs.obs.ev, fobs.obs.cdaf.luma, frame_dt);
        cmd
    }

    pub(super) fn discard_staged_pre_s1(&mut self, reason: AfqwFusionDecision) {
        if let Some(ref mut st) = self.afqw {
            if st.staged_pre_s1.take().is_some() {
                st.stats.last_decision = Some(reason);
            }
        }
    }

    fn record_pre_s1_decision(
        &mut self,
        cmd: Option<PreTriggerMotorCmd>,
        dec: AfqwFusionDecision,
    ) -> (Option<PreTriggerMotorCmd>, AfqwFusionDecision) {
        if let Some(ref mut st) = self.afqw {
            st.stats.last_decision = Some(dec);
            match dec {
                AfqwFusionDecision::Accepted if cmd.is_some() => {
                    st.stats.pre_s1_moves = st.stats.pre_s1_moves.saturating_add(1);
                }
                AfqwFusionDecision::BelowEnergyDeadband => {
                    st.stats.pre_s1_deadband_skips =
                        st.stats.pre_s1_deadband_skips.saturating_add(1);
                }
                AfqwFusionDecision::SigmaTooWide | AfqwFusionDecision::UninformativeVsPosterior => {
                    st.stats.pre_s1_sigma_skips = st.stats.pre_s1_sigma_skips.saturating_add(1);
                }
                _ => {}
            }
        }
        (cmd, dec)
    }

    fn eval_pre_s1_scene_core(
        &mut self,
        obs: &AfqwObservation,
        has_pd: bool,
        ev: f64,
        mean_luma: f64,
        frame_dt_ms: f64,
    ) -> (Option<PreTriggerMotorCmd>, AfqwFusionDecision) {
        let Some(cfg) = self.afqw.as_ref().map(|s| s.cfg) else {
            return (None, AfqwFusionDecision::Disabled);
        };
        if self.pre_s1.moved_this_cycle {
            return self.record_pre_s1_decision(None, AfqwFusionDecision::AlreadyMoved);
        }
        if self.pre_s1.stable_ms + 1e-6 < PRE_TRIGGER_MIN_STABLE_MS {
            return self.record_pre_s1_decision(None, AfqwFusionDecision::NotYetStable);
        }
        let t_ms = obs.timestamp_ms;
        if let Some(last_mv) = self.pre_s1.last_move_t_ms {
            if t_ms - last_mv < PRE_TRIGGER_MIN_PERIOD_MS {
                return self.record_pre_s1_decision(None, AfqwFusionDecision::Refractory);
            }
        }

        let z_min = self.posterior.z_min_um();
        let z_max = self.posterior.z_max_um();
        let stroke = (z_max - z_min).max(50.0);
        let lash_sig = if self.seated_flank > 0 {
            0.0
        } else {
            self.pose_lash_sigma_um()
        };
        let b_eff = obs.sigma_cal_um.hypot(lash_sig);
        let max_sig = cfg.pre_s1_max_sigma_um.min(0.40 * stroke);
        let cur_z = self.opt_z_um();
        let raw_target_z = (cur_z + obs.mu_defocus_um).clamp(z_min, z_max);

        // Opt-in empirical-Bayes shrinkage toward active `PreS1ParkPrior` (default off:
        // `resolve_pre_s1_scene_shrinkage` returns `None` unless both `PreS1ParkMode != Off`
        // and `PreS1ShrinkageConfig` are attached).
        let shrunk = self.resolve_pre_s1_scene_shrinkage(
            raw_target_z,
            b_eff,
            max_sig,
            super::park::PreS1SceneQuality::UNIT,
            has_pd,
            cfg.pre_s1_min_saved_ms_per_extra_mwh,
        );
        if let Some(sr) = shrunk {
            if !sr.used_scene {
                // Keep causal pan/scene-jump anchors active while falling back to the
                // exact zero-FLOP optics resting prior (never injecting a noisy rejected
                // H3 soft prior into on-S1 belief).
                if let Some(ref mut st) = self.afqw {
                    if let Some(sig) = obs.scene_sig {
                        st.last_scene_sig = Some(sig);
                    }
                    if ev.is_finite() {
                        st.last_pre_s1_ev = Some(ev);
                    }
                    if mean_luma.is_finite() {
                        st.last_pre_s1_luma = Some(mean_luma);
                    }
                }
                let (cmd, dec) = self.eval_pre_s1_park_core(has_pd, t_ms, frame_dt_ms);
                if cmd.is_some() {
                    if let Some(ref mut pk) = self.park {
                        pk.stats.scene_fallback_parks =
                            pk.stats.scene_fallback_parks.saturating_add(1);
                    }
                }
                return self.record_pre_s1_decision(cmd, dec);
            }
        }

        if b_eff > max_sig {
            return self.record_pre_s1_decision(None, AfqwFusionDecision::SigmaTooWide);
        }

        // Uniform-stroke MAD is `stroke / 4`; require genuine posterior contraction.
        let prior_mad = (0.25 * stroke).max(self.r_std_um);
        let (target_z, b_use, used_shrunk) = match shrunk {
            Some(sr) if sr.used_scene => (
                (z_min + sr.target_z_um).clamp(z_min, z_max),
                sr.b_eff_um,
                true,
            ),
            _ => (raw_target_z, b_eff, false),
        };
        let info_gain_nats = ln_f64(prior_mad / b_use.max(1.0));
        if info_gain_nats < cfg.pre_s1_min_info_gain_nats {
            if used_shrunk {
                let (cmd, dec) = self.eval_pre_s1_park_core(has_pd, t_ms, frame_dt_ms);
                if cmd.is_some() {
                    if let Some(ref mut pk) = self.park {
                        pk.stats.scene_fallback_parks =
                            pk.stats.scene_fallback_parks.saturating_add(1);
                    }
                }
                return self.record_pre_s1_decision(cmd, dec);
            }
            return self.record_pre_s1_decision(None, AfqwFusionDecision::UninformativeVsPosterior);
        }
        // Never let a coarser monocular H3_scene prior override an already-sharp
        // classical PDAF posterior (e.g. lens already sitting inside PDAF deadband).
        if has_pd {
            let s = self.posterior_summary();
            if s.peak_llr_nats >= 2.0 && s.local_sigma_um < 0.75 * b_use {
                return self
                    .record_pre_s1_decision(None, AfqwFusionDecision::ClassicalPhasePreferred);
            }
        }

        // Record soft, non-locking prior & scene anchor even if the slew stays inside deadband.
        if let Some(ref mut st) = self.afqw {
            if cfg.retain_pre_s1_soft_prior {
                let sc_use = if used_shrunk && b_eff > 1e-6 {
                    obs.scale_um.hypot(lash_sig) * (b_use / b_eff)
                } else {
                    obs.scale_um.hypot(lash_sig)
                };
                st.pre_s1_prior = Some(SoftPrior {
                    z_um: target_z,
                    b_eff_um: b_use,
                    scale_um: sc_use.max(1e-3),
                    likelihood: obs.likelihood,
                });
                st.pre_s1_flushed = false;
            }
            if let Some(sig) = obs.scene_sig {
                st.last_scene_sig = Some(sig);
            }
            if ev.is_finite() {
                st.last_pre_s1_ev = Some(ev);
            }
            if mean_luma.is_finite() {
                st.last_pre_s1_luma = Some(mean_luma);
            }
        }

        let (cmd, dec) = self.eval_pre_s1_laplace_move(LaplaceMoveReq {
            target_z_um: target_z,
            b_eff_um: b_use,
            min_snr_dz: cfg.pre_s1_min_snr_dz,
            min_deadband_dof: cfg.pre_s1_min_deadband_dof,
            min_saved_ms_per_extra_mwh: cfg.pre_s1_min_saved_ms_per_extra_mwh,
            seat_max_sigma_dof: cfg.pre_s1_seat_max_sigma_dof,
            has_pd,
            t_ms,
            frame_dt_ms,
        });
        if cmd.is_some() {
            if let Some(ref mut st) = self.afqw {
                st.pre_s1_moved_by_afqw = true;
            }
            if used_shrunk {
                if let Some(ref mut pk) = self.park {
                    pk.stats.scene_shrunk_moves = pk.stats.scene_shrunk_moves.saturating_add(1);
                }
            }
        }
        self.record_pre_s1_decision(cmd, dec)
    }

    /// Shared Laplace expected-distance-gain vs net-extra-`mWh` deadband,
    /// `<= 2.5%` rolling 10 s duty-cap check, and open-loop pre-S1 move commit
    /// used by both neural `H3_scene` and zero-ML [`super::PreS1ParkMode`].
    pub(super) fn eval_pre_s1_laplace_move(
        &mut self,
        req: LaplaceMoveReq,
    ) -> (Option<PreTriggerMotorCmd>, AfqwFusionDecision) {
        let z_min = self.posterior.z_min_um();
        let z_max = self.posterior.z_max_um();
        let cur_z = self.opt_z_um();
        let target_z = req.target_z_um;
        let b_eff = req.b_eff_um;
        let d_um = (target_z - cur_z).abs();
        let min_d = (req.min_deadband_dof * self.r_crit_um).max(req.min_snr_dz * b_eff);
        if d_um < min_d {
            return (None, AfqwFusionDecision::BelowEnergyDeadband);
        }

        // Skip anti-backlash pullback seating when prior uncertainty dominates
        // backlash (`b_eff > seat_max_sigma_dof * r_crit_um`) to save slew mWh & duty.
        let max_pps = self.max_slew_sps();
        let want_seat = self.lash_nom() > 0
            && target_z < cur_z
            && b_eff <= req.seat_max_sigma_dof * self.r_crit_um;
        let max_duty_ms = PRE_TRIGGER_MAX_DUTY * PRE_TRIGGER_DUTY_WINDOW_MS - 0.5;
        let used_ms = self
            .pre_s1
            .used_in_window_ms(req.t_ms, PRE_TRIGGER_DUTY_WINDOW_MS);
        let avail_ms = (max_duty_ms - used_ms).max(0.0);
        let (via_cand, tgt_cand) = self.plan_move_to_z(target_z, want_seat);
        let (via, tgt, active_ms, move_mwh) = if let Some(vp) = via_cand {
            let p1 = (vp - self.last_cmd_pulse).unsigned_abs();
            let p2 = (tgt_cand - vp).unsigned_abs();
            let (t1, e1) = pre_trigger_move_energy(self.profile.actuator(), p1, max_pps);
            let (t2, e2) = pre_trigger_move_energy(self.profile.actuator(), p2, max_pps);
            if t1 + t2 <= avail_ms && t1 + t2 <= 95.0 {
                (Some(vp), tgt_cand, t1 + t2, e1 + e2)
            } else {
                let (_, tgt1) = self.plan_move_to_z(target_z, false);
                let p = (tgt1 - self.last_cmd_pulse).unsigned_abs();
                let (t, e) = pre_trigger_move_energy(self.profile.actuator(), p, max_pps);
                (None, tgt1, t, e)
            }
        } else {
            let p = (tgt_cand - self.last_cmd_pulse).unsigned_abs();
            let (t, e) = pre_trigger_move_energy(self.profile.actuator(), p, max_pps);
            (None, tgt_cand, t, e)
        };

        if tgt == self.last_cmd_pulse || active_ms <= 0.0 {
            return (None, AfqwFusionDecision::BelowEnergyDeadband);
        }
        if active_ms > avail_ms {
            return (None, AfqwFusionDecision::DutyBudgetExceeded);
        }

        // Principled posterior-gain vs net-extra-mWh slew-energy gate:
        // `gain_um = E[|Z - cur_z|] - E[|Z - target_z|]` under calibrated Laplace(mu, b_eff).
        // The `gain_um / d_um` fraction replaces travel that would have been paid post-S1;
        // the remainder plus fixed ramp/settle overhead is expected net extra motor `mWh`.
        let gain_um = expected_laplace_dist_gain_um(d_um, b_eff);
        let v_um_per_ms = (f64::from(max_pps) * 1e-3 * self.um_per_step).max(0.1);
        let slew_saved_ms = gain_um / v_um_per_ms;
        let scan_saved_ms = if !req.has_pd {
            let stride_um = (2.25 * self.r_crit_um).max(3.5 * self.um_per_step);
            (gain_um / stride_um) * req.frame_dt_ms.clamp(2.5, 16.7)
        } else {
            0.0
        };
        let expected_saved_ms = slew_saved_ms + scan_saved_ms;
        let act = self.profile.actuator();
        let overhead_ms = act.ramp_ms() + act.settle_ms();
        let overhead_mwh = (act.drive_power_mw * 1e-3) * overhead_ms / 3_600.0;
        let waste_frac = (1.0 - gain_um / d_um.max(1e-6)).clamp(0.0, 1.0);
        let expected_extra_mwh = (move_mwh * waste_frac).max(overhead_mwh);
        if expected_extra_mwh > 0.0
            && expected_saved_ms < req.min_saved_ms_per_extra_mwh * expected_extra_mwh
        {
            return (None, AfqwFusionDecision::BelowEnergyDeadband);
        }

        // Commit open-loop pose; keep posterior clean/unbiased for post-S1 verification.
        if let Some(vp) = via {
            self.sync_pose(vp, MotorDir::Far);
        }
        let prev_cmd = via.unwrap_or(self.last_cmd_pulse);
        let final_dir = if tgt >= prev_cmd {
            MotorDir::Near
        } else {
            MotorDir::Far
        };
        self.sync_pose(tgt, final_dir);
        self.posterior.reset(z_min, z_max);
        self.cdaf_len = 0;
        self.phase_hits = 0;
        self.phase_misses = 0;
        self.prev_phase = None;
        self.sub_mean_um = 0.0;
        self.sub_prec = 0.0;
        self.pre_s1
            .record_move(req.t_ms, active_ms, PRE_TRIGGER_DUTY_WINDOW_MS);
        self.pre_s1.moved_this_cycle = true;
        (
            Some(PreTriggerMotorCmd {
                via_pulse: via,
                target_pulse: tgt,
                max_pps,
            }),
            AfqwFusionDecision::Accepted,
        )
    }

    /// Fuses any surviving soft pre-S1 prior (once at S1) and all staged on-S1
    /// `AFQW v1` observations right after classical CDAF/PDAF assimilation.
    pub(super) fn drain_afqw_on_s1(&mut self, cur_z_um: f64, is_s1: bool) {
        let (prior, staged) = {
            let Some(ref mut st) = self.afqw else {
                return;
            };
            let pr = if is_s1 && !st.pre_s1_flushed {
                st.pre_s1_prior.take()
            } else {
                None
            };
            let obs = core::mem::take(&mut st.staged_on_s1);
            (pr, obs)
        };
        if let Some(pr) = prior {
            // Soft, non-locking prior: never touches `exact_prec`, `sub_prec`, or `phase_hits`.
            if self.phase_hits == 0 {
                let soft_scale = pr.scale_um.max(2.5 * self.r_crit_um);
                self.posterior
                    .update_heteroscedastic(HeteroscedasticUpdate {
                        z_meas_um: pr.z_um,
                        scale_um: soft_scale,
                        likelihood: pr.likelihood,
                        outlier_floor: 0.25,
                        info_weight: 0.30,
                        update_exact_prec: false,
                    });
                if let Some(ref mut st) = self.afqw {
                    st.neural_guide = Some((pr.z_um, pr.b_eff_um));
                }
            }
        }
        for obs in staged.into_iter().flatten() {
            let _ = self.apply_afqw_on_s1_one(&obs, cur_z_um);
        }
    }

    /// Directly fuses one on-S1 [`AfqwObservation`] at the controller's current
    /// nominal optical pose, returning the typed [`AfqwFusionDecision`].
    pub fn apply_afqw_on_s1(&mut self, obs: &AfqwObservation) -> AfqwFusionDecision {
        let cur_z = self.opt_z_um();
        self.apply_afqw_on_s1_one(obs, cur_z)
    }

    fn apply_afqw_on_s1_one(&mut self, obs: &AfqwObservation, cur_z_um: f64) -> AfqwFusionDecision {
        let Some(cfg) = self.afqw.as_ref().map(|s| s.cfg) else {
            return AfqwFusionDecision::Disabled;
        };
        let slot = obs.head.slot();
        let finish = |this: &mut Self, dec: AfqwFusionDecision| {
            if let Some(ref mut st) = this.afqw {
                st.stats.last_decision = Some(dec);
                if dec == AfqwFusionDecision::Accepted {
                    st.stats.on_s1_accepted[slot] = st.stats.on_s1_accepted[slot].saturating_add(1);
                } else {
                    st.stats.on_s1_rejected[slot] = st.stats.on_s1_rejected[slot].saturating_add(1);
                }
            }
            dec
        };

        if !cfg.on_s1_enabled(obs.head) {
            return finish(self, AfqwFusionDecision::Disabled);
        }
        if !obs.head.allows_phase() && obs.uses_phase {
            return finish(self, AfqwFusionDecision::PhaseLeakage);
        }
        if obs.head == AfqwHeadKind::SplitPupil
            && (!self.profile.phase_detect().is_present()
                || !obs.in_pdaf_region
                || self.roi_no_pdaf)
        {
            return finish(self, AfqwFusionDecision::NoPdafCoverage);
        }
        if !obs.is_valid() {
            return finish(self, AfqwFusionDecision::InvalidValue);
        }

        let lash_sig = if self.seated_flank > 0 {
            0.0
        } else {
            self.pose_lash_sigma_um()
        };
        let guard = self.afqw.as_ref().and_then(|s| s.guard);
        let b_eff = obs.sigma_cal_um.hypot(lash_sig);
        let base_gate = cfg.on_s1_sigma_gate_um(obs.head, self.r_crit_um, self.cfg.alpha);
        let gate = match guard {
            Some(g) if g.on_s1_guide_cap_dof > 0.0 => {
                base_gate.max(g.on_s1_guide_cap_dof * self.r_crit_um)
            }
            _ => base_gate,
        };
        if gate <= 0.0 || b_eff >= gate {
            return finish(self, AfqwFusionDecision::SigmaTooWide);
        }

        // Never dilute an already-sharper classical PDAF posterior.
        if self.phase_hits > 0 {
            let cur_sd = if self.sub_prec > 0.0 {
                (1.0 / self.sub_prec).sqrt()
            } else {
                self.posterior_summary().local_sigma_um
            };
            if cur_sd < 0.75 * b_eff {
                return finish(self, AfqwFusionDecision::UninformativeVsPosterior);
            }
        }

        // Smooth linear taper in `[0.5 * gate, gate]` removes the hard-cliff
        // discontinuity observed at `160 µm` in `AF-GATE-2`.
        let taper = ((gate - b_eff) / (0.5 * gate).max(1e-6)).clamp(0.0, 1.0);
        if taper < 0.02 {
            return finish(self, AfqwFusionDecision::SigmaTooWide);
        }
        let ratio = (b_eff / gate).clamp(0.0, 1.0);
        let z_meas = (cur_z_um + obs.mu_defocus_um)
            .clamp(self.posterior.z_min_um(), self.posterior.z_max_um());
        let scale_eff = obs.scale_um.hypot(lash_sig).max(0.5 * self.r_crit_um);
        let is_tight_h1 = obs.head == AfqwHeadKind::SplitPupil && b_eff <= 1.25 * self.r_crit_um;
        let (base_w, eps) = if is_tight_h1 {
            (0.65, 0.08 + 0.22 * ratio)
        } else {
            (0.50, 0.14 + 0.26 * ratio)
        };
        self.posterior
            .update_heteroscedastic(HeteroscedasticUpdate {
                z_meas_um: z_meas,
                scale_um: scale_eff,
                likelihood: obs.likelihood,
                outlier_floor: eps,
                info_weight: base_w * taper,
                update_exact_prec: is_tight_h1,
            });
        if is_tight_h1 && self.sub_prec > 0.0 {
            let sig = obs.likelihood.equiv_sigma_um(scale_eff);
            let p_add = (base_w * taper) / (sig * sig);
            let p_new = self.sub_prec + p_add;
            self.sub_mean_um = (self.sub_prec * self.sub_mean_um + p_add * z_meas) / p_new;
            self.sub_prec = p_new;
        } else if let Some(g) = guard {
            // Opt-in dark/wide-defocus H1 rescue: when classical PDAF missed
            // (`phase_hits == 0`), seed `sub_mean_um`/`sub_prec` from a calibrated
            // split-pupil estimate (never bumps `phase_hits` to 2, so Bayes still
            // enforces `p_fl <= p_fl_max` before locking).
            if obs.head == AfqwHeadKind::SplitPupil
                && g.h1_seed_max_dof > 0.0
                && self.phase_hits == 0
                && b_eff <= g.h1_seed_max_dof * self.r_crit_um
            {
                let sig = obs
                    .likelihood
                    .equiv_sigma_um(scale_eff)
                    .max(0.75 * self.r_crit_um);
                self.sub_mean_um = z_meas;
                self.sub_prec = (base_w * taper) / (sig * sig);
                self.phase_hits = 1;
                if let Some(ref mut st) = self.afqw {
                    st.guard_stats.h1_seeds = st.guard_stats.h1_seeds.saturating_add(1);
                }
            }
        }
        if let Some(ref mut st) = self.afqw {
            let better = if st.guard.is_some() {
                st.neural_guide
                    .is_none_or(|(_, prev_b)| b_eff <= 1.15 * prev_b)
            } else {
                st.neural_guide.is_none_or(|(_, prev_b)| b_eff <= prev_b)
            };
            if better {
                st.neural_guide = Some((z_meas, b_eff));
            }
        }
        finish(self, AfqwFusionDecision::Accepted)
    }

    /// Returns a guided EIG CDAF hop when a calibrated neural guide is strictly
    /// tighter than the adaptive on-S1 gate and outside its uncertainty ball
    /// (at most 1 hop when `NeuralCommitGuard` is `None`, matching `b18c852`).
    pub(super) fn take_afqw_guided_hop(&mut self, cur_z_um: f64, w_hi_um: f64) -> Option<f64> {
        let (z_g, b_g, gate, min_snr, consume) = {
            let st = self.afqw.as_ref()?;
            let base_gate =
                st.cfg
                    .on_s1_sigma_gate_um(AfqwHeadKind::Defocus, self.r_crit_um, self.cfg.alpha);
            if let Some(g) = st.guard {
                if st.neural_hops_taken >= g.max_guided_hops
                    || self.cdaf_len > usize::from(g.max_guided_cdaf_len)
                {
                    return None;
                }
                let (z_g, b_g) = st.neural_guide?;
                let gate = if g.on_s1_guide_cap_dof > 0.0 {
                    base_gate.max(g.on_s1_guide_cap_dof * self.r_crit_um)
                } else {
                    base_gate
                };
                (z_g, b_g, gate, g.guided_hop_min_snr.max(0.25), true)
            } else {
                if st.neural_hop_used || self.cdaf_len > 3 {
                    return None;
                }
                let (z_g, b_g) = st.neural_guide?;
                (z_g, b_g, base_gate, 1.5, false)
            }
        };
        if b_g >= gate || (z_g - cur_z_um).abs() <= min_snr * b_g {
            return None;
        }
        if self.visited_within(z_g, 0.8 * w_hi_um) {
            return None;
        }
        if let Some(ref mut st) = self.afqw {
            st.neural_hop_used = true;
            st.neural_hops_taken = st.neural_hops_taken.saturating_add(1);
            if consume {
                st.neural_guide = None;
            }
            st.stats.guided_hops = st.stats.guided_hops.saturating_add(1);
        }
        Some(z_g.clamp(self.posterior.z_min_um(), self.posterior.z_max_um()))
    }

    /// Drops any lingering neural guide during post-S1 steps on gyro pan or
    /// scene-signature jump without discarding active post-S1 classical CDAF/PDAF
    /// when no pre-S1 prior is active.
    pub(super) fn check_afqw_post_s1_guide(&mut self, gyro_omega_rad_s: f64) {
        let Some(ref mut st) = self.afqw else {
            return;
        };
        let sig = st.staged_scene_sig.take();
        let pan = gyro_omega_rad_s.is_finite() && gyro_omega_rad_s > GYRO_PAN_GATE_RAD_S;
        let jump = match (st.last_scene_sig, sig) {
            (Some(prev), Some(cur)) => prev.is_scene_jump(&cur, &st.cfg),
            _ => false,
        };
        if (pan || jump) && (st.neural_guide.is_some() || st.pre_s1_prior.is_some()) {
            let reason = if pan {
                AfqwFusionDecision::GyroPan
            } else {
                AfqwFusionDecision::SceneJump
            };
            st.clear_prior_only(reason);
        }
        if let Some(s) = sig {
            st.last_scene_sig = Some(s);
        }
    }

    /// Optional initial CDAF sweep direction bias from a surviving neural guide
    /// when no 2-frame contrast gradient exists yet.
    pub(super) fn afqw_initial_sweep_dir(&self, cur_z_um: f64) -> Option<MotorDir> {
        let st = self.afqw.as_ref()?;
        let (z_g, b_g) = st.neural_guide?;
        let dz = z_g - cur_z_um;
        if dz.abs() <= 0.75 * b_g {
            return None;
        }
        Some(if dz > 0.0 {
            MotorDir::Near
        } else {
            MotorDir::Far
        })
    }
}

/// Parameters for [`BayesAfController::eval_pre_s1_laplace_move`].
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy)]
pub(super) struct LaplaceMoveReq {
    pub target_z_um: f64,
    pub b_eff_um: f64,
    pub min_snr_dz: f64,
    pub min_deadband_dof: f64,
    pub min_saved_ms_per_extra_mwh: f64,
    pub seat_max_sigma_dof: f64,
    pub has_pd: bool,
    pub t_ms: f64,
    pub frame_dt_ms: f64,
}

/// Camera-agnostic, opt-in multi-hop neural guidance, pre-S1 tracking, and
/// `alpha`-scheduled false-lock commit guard (all lengths in `r_crit_um` DoF
/// multiples; `None` preserves bit-exact `b18c852` behavior).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NeuralCommitGuard {
    /// On-S1 soft-fusion & guide acceptance cap in `r_crit_um` multiples
    /// (`0.0` keeps `AFQW_ON_S1_SIGMA_HARD_CAP_UM`).
    pub on_s1_guide_cap_dof: f64,
    /// Maximum guided CDAF hops per episode (e.g. `Scene -> D2 -> D3`).
    pub max_guided_hops: u8,
    /// Maximum `cdaf_len` at which a guided hop may still fire.
    pub max_guided_cdaf_len: u8,
    /// Minimum `|z_guide - cur_z| / b_eff` required for a guided hop.
    pub guided_hop_min_snr: f64,
    /// When `> 0`, allows a calibrated `SplitPupil` observation with
    /// `b_eff <= h1_seed_max_dof * r_crit_um` to seed `phase_hits = 1` when
    /// classical PDAF missed (`phase_hits == 0`).
    pub h1_seed_max_dof: f64,
    /// Maximum pre-S1 neural moves (initial slew + trim) within the `<= 2.5%`
    /// rolling 10 s duty budget.
    pub max_pre_s1_moves: u8,
    /// When `true`, allows a valid post-pre-S1-move classical PDAF frame at S1
    /// (on an unflushed scene) to confirm a pre-S1 neural move under the normal
    /// `p_fl <= p_fl_max` gate.
    pub allow_pre_s1_pdaf_confirm: bool,
    /// Multiplicative scale on `BayesAfController`'s `alpha`-scheduled
    /// `p_fl_max` (`< 1.0` tightens false-lock protection).
    pub fl_guard_scale: f64,
    /// Optional `alpha`-scheduled `PolicyNet` `p_fl_lock` veto at `alpha = 0`.
    pub policy_fl_veto_alpha0: f64,
    /// Optional `alpha`-scheduled `PolicyNet` `p_fl_lock` veto at `alpha = 1`.
    pub policy_fl_veto_alpha1: f64,
    /// Minimum `p_hit_verify - p_hit_lock` to request 1 verification frame
    /// instead of locking immediately when `p_fl_lock > 0.5 * veto(alpha)`.
    pub policy_verify_gain_min: f64,
    /// Maximum `PolicyNet`-triggered verification deferrals per episode.
    pub max_policy_defers: u8,
    /// When `true`, a commit exceeding `veto(alpha)` with no deferrals left is
    /// downgraded to `AfStatus::SnapFallback` (honest amber abstain) once
    /// `alpha >= policy_abstain_min_alpha`.
    pub policy_abstain_on_veto: bool,
    /// Minimum `alpha` at which `policy_abstain_on_veto` downgrades a vetoed
    /// lock to `AfStatus::SnapFallback` (below this, `PolicyNet` only defers).
    #[serde(default)]
    pub policy_abstain_min_alpha: f64,
    /// Hard posterior `mass_outside_fl` cap at `alpha = 1` (`>= 1.0` disables);
    /// interpolated exponentially from `1.0` at `alpha = 0` to this value at `1`.
    pub post_fl_cap_alpha1: f64,
    /// When `true`, allows a tight calibrated `Defocus` or `SplitPupil`
    /// observation to suppress the blind `EV <= -1.5` 2-probe abort while a
    /// guided hop remains.
    pub keep_dark_guided_probe: bool,
}

impl Default for NeuralCommitGuard {
    fn default() -> Self {
        Self {
            on_s1_guide_cap_dof: 10.0,
            max_guided_hops: 3,
            max_guided_cdaf_len: 6,
            guided_hop_min_snr: 0.9,
            h1_seed_max_dof: 4.0,
            max_pre_s1_moves: 2,
            allow_pre_s1_pdaf_confirm: true,
            fl_guard_scale: 0.75,
            policy_fl_veto_alpha0: 0.45,
            policy_fl_veto_alpha1: 0.08,
            policy_verify_gain_min: 0.06,
            max_policy_defers: 1,
            policy_abstain_on_veto: true,
            policy_abstain_min_alpha: 0.0,
            post_fl_cap_alpha1: 1.0,
            keep_dark_guided_probe: true,
        }
    }
}

impl NeuralCommitGuard {
    /// Smooth exponential `PolicyNet` false-lock veto threshold for `alpha ∈ [0, 1]`.
    #[inline]
    pub fn policy_fl_veto(&self, alpha: f64) -> f64 {
        let a = alpha.clamp(0.0, 1.0);
        let lo = self.policy_fl_veto_alpha0.clamp(1e-4, 1.0);
        let hi = self.policy_fl_veto_alpha1.clamp(1e-4, 1.0);
        lo * (a * (hi / lo).ln()).exp()
    }
}

/// Calibrated probabilities decoded from an external stopping-policy head
/// (e.g. `PolicyNetS8` 6-D output).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NeuralPolicyHint {
    pub p_hit_lock: f64,
    pub p_fl_lock: f64,
    pub p_hit_verify: f64,
    pub p_fl_verify: f64,
    pub pred_verify_dt_ms: f64,
}

impl NeuralPolicyHint {
    #[inline]
    pub fn is_valid(&self) -> bool {
        [
            self.p_hit_lock,
            self.p_fl_lock,
            self.p_hit_verify,
            self.p_fl_verify,
            self.pred_verify_dt_ms,
        ]
        .iter()
        .all(|v| v.is_finite())
            && (0.0..=1.0).contains(&self.p_hit_lock)
            && (0.0..=1.0).contains(&self.p_fl_lock)
            && (0.0..=1.0).contains(&self.p_hit_verify)
            && (0.0..=1.0).contains(&self.p_fl_verify)
    }
}

/// Per-episode telemetry for [`NeuralCommitGuard`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NeuralGuardStats {
    pub h1_seeds: u16,
    pub policy_defers: u16,
    pub policy_abstains: u16,
    pub pre_s1_trims: u16,
}

/// Strictly observable snapshot of [`BayesAfController`]'s current belief state
/// (zero hidden ground-truth or plant-tolerance fields).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BayesBeliefSnapshot {
    pub opt_z_um: f64,
    pub map_z_um: f64,
    pub local_sigma_um: f64,
    pub mass_in_crit: f64,
    pub mass_outside_fl: f64,
    pub r_crit_um: f64,
    pub r_fl_um: f64,
    pub um_per_step: f64,
    pub phase_hits: u16,
    pub cdaf_len: usize,
    pub first_cdaf_fv: f64,
    pub best_cdaf_fv: f64,
    pub seated_flank: i8,
    pub gain_est: f64,
    pub lash_delta_steps: f64,
}

#[cfg(feature = "alloc")]
impl BayesAfController {
    /// Attaches or clears the opt-in [`NeuralCommitGuard`] (requires
    /// [`Self::set_afqw_fusion`] to be enabled first).
    pub fn set_neural_commit_guard(&mut self, guard: Option<NeuralCommitGuard>) {
        if let Some(ref mut st) = self.afqw {
            st.guard = guard;
        }
    }

    /// Returns current [`NeuralGuardStats`] if neural fusion is attached.
    #[inline]
    pub fn neural_guard_stats(&self) -> Option<NeuralGuardStats> {
        self.afqw.as_ref().map(|s| s.guard_stats)
    }

    /// Stages a validated [`NeuralPolicyHint`] for the next `on_s1` or `step`.
    pub fn stage_neural_policy_hint(&mut self, hint: NeuralPolicyHint) -> bool {
        if !hint.is_valid() {
            return false;
        }
        if let Some(ref mut st) = self.afqw {
            st.staged_policy = Some(hint);
            return true;
        }
        false
    }

    /// Returns a strictly observable snapshot of the current Bayesian belief.
    pub fn belief_snapshot(&self) -> BayesBeliefSnapshot {
        if let Some(ref cj) = self.conj {
            if cj.mode == super::conj::ConjBracketMode::Full {
                if let Some(post) = cj.channels.posterior(self.r_crit_um, self.r_fl_um) {
                    let sig = if post.sensor_sigma_um.is_finite() {
                        post.sensor_sigma_um
                    } else {
                        post.total_sigma_um
                    };
                    let best_fv = cj.best_cdaf_snr.max(1.0);
                    return BayesBeliefSnapshot {
                        opt_z_um: self.opt_z_um(),
                        map_z_um: post.map_z_um,
                        local_sigma_um: sig,
                        mass_in_crit: post.p_in_crit,
                        mass_outside_fl: post.p_false_lock,
                        r_crit_um: self.r_crit_um,
                        r_fl_um: self.r_fl_um,
                        um_per_step: self.um_per_step,
                        phase_hits: cj.channels.sp_post_s1_poses(),
                        cdaf_len: cj.bracket.len.max(self.cdaf_len),
                        first_cdaf_fv: 1.0,
                        best_cdaf_fv: best_fv,
                        seated_flank: self.seated_flank,
                        gain_est: cj.channels.gain_est(),
                        lash_delta_steps: cj.channels.lash_delta_steps(),
                    };
                }
            }
        }
        let s = self.posterior_summary();
        let (map_z_um, local_sigma_um) = if self.sub_prec > 0.0 {
            (self.sub_mean_um, (1.0 / self.sub_prec).sqrt())
        } else {
            (s.map_um, s.local_sigma_um)
        };
        let mut first_fv = 1e-9_f64;
        let mut best_fv = 1e-9_f64;
        for (i, rec) in self.cdaf_hist.iter().enumerate().take(self.cdaf_len) {
            let fv = (rec.sig_hi + 0.25 * rec.sig_lo).max(1e-9);
            if i == 0 {
                first_fv = fv;
            }
            if fv > best_fv {
                best_fv = fv;
            }
        }
        let (gain_est, lash_delta_steps) = self
            .dr_cal
            .as_ref()
            .map_or((1.0, 0.0), |dc| (dc.gain_est(), dc.lash_delta_steps()));
        BayesBeliefSnapshot {
            opt_z_um: self.opt_z_um(),
            map_z_um,
            local_sigma_um,
            mass_in_crit: s.mass_in_crit,
            mass_outside_fl: s.mass_outside_fl,
            r_crit_um: self.r_crit_um,
            r_fl_um: self.r_fl_um,
            um_per_step: self.um_per_step,
            phase_hits: u16::from(self.phase_hits),
            cdaf_len: self.cdaf_len,
            first_cdaf_fv: first_fv,
            best_cdaf_fv: best_fv,
            seated_flank: self.seated_flank,
            gain_est,
            lash_delta_steps,
        }
    }

    /// Evaluates an opt-in pre-S1 neural slew or trim (`Scene`, `SplitPupil`
    /// only inside PDAF, or phase-free `Defocus`) through the exact Laplace
    /// gain-vs-`mWh` deadband and `<= 2.5%` rolling 10 s coil-duty budget.
    pub fn observe_pre_s1_neural_move(
        &mut self,
        obs: &AfqwObservation,
        fobs: &AfFrameObs,
        min_snr_dz: f64,
        min_deadband_dof: f64,
        record_soft_prior: bool,
    ) -> (Option<PreTriggerMotorCmd>, AfqwFusionDecision) {
        let Some((cfg, guard, n_mv)) = self
            .afqw
            .as_ref()
            .and_then(|s| s.guard.map(|g| (s.cfg, g, s.pre_s1_neural_moves)))
        else {
            return (None, AfqwFusionDecision::Disabled);
        };
        if !self.cfg.pre_s1_enabled() {
            return (None, AfqwFusionDecision::PreS1Disabled);
        }
        if n_mv >= guard.max_pre_s1_moves {
            return (None, AfqwFusionDecision::AlreadyMoved);
        }
        if !obs.head.allows_phase() && obs.uses_phase {
            return (None, AfqwFusionDecision::PhaseLeakage);
        }
        let has_pd_hw = self.profile.phase_detect().is_present();
        if obs.head == AfqwHeadKind::SplitPupil && (!has_pd_hw || !obs.in_pdaf_region) {
            return (None, AfqwFusionDecision::NoPdafCoverage);
        }
        if !obs.is_valid() {
            return (None, AfqwFusionDecision::InvalidValue);
        }
        let omega = if self.profile.imu().present {
            fobs.gyro_omega_rad_s()
        } else {
            0.0
        };
        if let Some(reason) =
            self.check_afqw_scene_continuity(omega, fobs.obs.ev, fobs.obs.cdaf.luma, obs.scene_sig)
        {
            return (None, reason);
        }
        self.sync_pose(fobs.obs.commanded_pulse, fobs.obs.motor_dir);
        let lash_sig = if self.seated_flank > 0 {
            0.0
        } else {
            self.pose_lash_sigma_um()
        };
        let b_eff = obs.sigma_cal_um.hypot(lash_sig);
        if b_eff > cfg.pre_s1_max_sigma_um {
            return (None, AfqwFusionDecision::SigmaTooWide);
        }
        let z_min = self.posterior.z_min_um();
        let z_max = self.posterior.z_max_um();
        let target_z = (self.opt_z_um() + obs.mu_defocus_um).clamp(z_min, z_max);
        if let Some(ref mut st) = self.afqw {
            if record_soft_prior && cfg.retain_pre_s1_soft_prior {
                st.pre_s1_prior = Some(SoftPrior {
                    z_um: target_z,
                    b_eff_um: b_eff,
                    scale_um: obs.scale_um.hypot(lash_sig),
                    likelihood: obs.likelihood,
                });
                st.pre_s1_flushed = false;
            }
            if let Some(sig) = obs.scene_sig {
                st.last_scene_sig = Some(sig);
            }
            if fobs.obs.ev.is_finite() {
                st.last_pre_s1_ev = Some(fobs.obs.ev);
            }
            if fobs.obs.cdaf.luma.is_finite() {
                st.last_pre_s1_luma = Some(fobs.obs.cdaf.luma);
            }
        }
        let (cmd, dec) = self.eval_pre_s1_laplace_move(LaplaceMoveReq {
            target_z_um: target_z,
            b_eff_um: b_eff,
            min_snr_dz,
            min_deadband_dof,
            min_saved_ms_per_extra_mwh: cfg.pre_s1_min_saved_ms_per_extra_mwh,
            seat_max_sigma_dof: cfg.pre_s1_seat_max_sigma_dof,
            has_pd: has_pd_hw && obs.in_pdaf_region,
            t_ms: fobs.obs.timestamp_ms,
            frame_dt_ms: fobs.obs.frame_dt_ms.clamp(2.0, 200.0),
        });
        if cmd.is_some() {
            if let Some(ref mut st) = self.afqw {
                st.pre_s1_moved_by_afqw = true;
                if st.pre_s1_neural_moves > 0 {
                    st.guard_stats.pre_s1_trims = st.guard_stats.pre_s1_trims.saturating_add(1);
                }
                st.pre_s1_neural_moves = st.pre_s1_neural_moves.saturating_add(1);
            }
        }
        self.record_pre_s1_decision(cmd, dec)
    }
}

/// Typed request for [`BayesAfController::observe_pre_s1_scene_shrunk`].
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy)]
pub struct PreS1SceneMoveReq<'a> {
    pub obs: &'a AfqwObservation,
    pub fobs: &'a AfFrameObs,
    pub quality: super::park::PreS1SceneQuality,
    pub scene_valid: bool,
    pub min_snr_dz: f64,
    pub min_deadband_dof: f64,
    pub record_soft_prior: bool,
}

#[cfg(feature = "alloc")]
impl BayesAfController {
    /// Evaluates a pre-S1 monocular `Scene` slew with empirical-Bayes shrinkage toward
    /// the controller's active [`super::park::PreS1ParkMode`] optics prior (when both
    /// `PreS1ParkMode != Off` and [`super::park::PreS1ShrinkageConfig`] are active).
    ///
    /// When `Scene` is valid and passes the precision & Laplace/DoF + marginal-energy
    /// utility gates over `z_park_um`, slews to the precision-shrunk target; otherwise
    /// falls back cleanly to `z_park_um` through the exact same duty-capped Laplace
    /// energy deadband. When shrinkage is not configured, delegates bit-identically to
    /// [`Self::observe_pre_s1_neural_move`].
    pub fn observe_pre_s1_scene_shrunk(
        &mut self,
        req: PreS1SceneMoveReq<'_>,
    ) -> (
        Option<PreTriggerMotorCmd>,
        AfqwFusionDecision,
        Option<super::park::PreS1ShrinkageResult>,
    ) {
        if self.pre_s1_shrinkage().is_none() {
            if !req.scene_valid {
                return (None, AfqwFusionDecision::SigmaTooWide, None);
            }
            let (c, d) = self.observe_pre_s1_neural_move(
                req.obs,
                req.fobs,
                req.min_snr_dz,
                req.min_deadband_dof,
                req.record_soft_prior,
            );
            return (c, d, None);
        }
        let Some((cfg, guard, n_mv)) = self
            .afqw
            .as_ref()
            .and_then(|s| s.guard.map(|g| (s.cfg, g, s.pre_s1_neural_moves)))
        else {
            return (None, AfqwFusionDecision::Disabled, None);
        };
        if !self.cfg.pre_s1_enabled() {
            return (None, AfqwFusionDecision::PreS1Disabled, None);
        }
        if n_mv >= guard.max_pre_s1_moves || self.pre_s1.moved_this_cycle {
            return (None, AfqwFusionDecision::AlreadyMoved, None);
        }
        let obs = req.obs;
        let fobs = req.fobs;
        if obs.head != AfqwHeadKind::Scene {
            return (None, AfqwFusionDecision::WrongHeadForPreS1, None);
        }
        if obs.uses_phase {
            return (None, AfqwFusionDecision::PhaseLeakage, None);
        }
        let omega = if self.profile.imu().present {
            fobs.gyro_omega_rad_s()
        } else {
            0.0
        };
        if let Some(reason) =
            self.check_afqw_scene_continuity(omega, fobs.obs.ev, fobs.obs.cdaf.luma, obs.scene_sig)
        {
            return (None, reason, None);
        }
        self.sync_pose(fobs.obs.commanded_pulse, fobs.obs.motor_dir);
        let has_pd = self.profile.phase_detect().is_present() && obs.in_pdaf_region;
        let lash_sig = if self.seated_flank > 0 {
            0.0
        } else {
            self.pose_lash_sigma_um()
        };
        let z_min = self.posterior.z_min_um();
        let z_max = self.posterior.z_max_um();
        let (z_cand, b_cand) = if req.scene_valid && obs.is_valid() {
            (
                (self.opt_z_um() + obs.mu_defocus_um).clamp(z_min, z_max),
                obs.sigma_cal_um.hypot(lash_sig),
            )
        } else {
            (f64::NAN, f64::INFINITY)
        };
        let Some(sr) = self.resolve_pre_s1_scene_shrinkage(
            z_cand,
            b_cand,
            cfg.pre_s1_max_sigma_um,
            req.quality,
            has_pd,
            cfg.pre_s1_min_saved_ms_per_extra_mwh,
        ) else {
            return (None, AfqwFusionDecision::InvalidValue, None);
        };
        if let Some(ref mut st) = self.afqw {
            if sr.used_scene && req.record_soft_prior && cfg.retain_pre_s1_soft_prior {
                let sc_use = if b_cand.is_finite() && b_cand > 1e-6 {
                    obs.scale_um.hypot(lash_sig) * (sr.b_eff_um / b_cand)
                } else {
                    sr.b_eff_um
                };
                st.pre_s1_prior = Some(SoftPrior {
                    z_um: (z_min + sr.target_z_um).clamp(z_min, z_max),
                    b_eff_um: sr.b_eff_um,
                    scale_um: sc_use.max(1e-3),
                    likelihood: obs.likelihood,
                });
                st.pre_s1_flushed = false;
            }
            if let Some(sig) = obs.scene_sig {
                st.last_scene_sig = Some(sig);
            }
            if fobs.obs.ev.is_finite() {
                st.last_pre_s1_ev = Some(fobs.obs.ev);
            }
            if fobs.obs.cdaf.luma.is_finite() {
                st.last_pre_s1_luma = Some(fobs.obs.cdaf.luma);
            }
        }
        let target_z = (z_min + sr.target_z_um).clamp(z_min, z_max);
        let b_use = if sr.used_scene {
            sr.b_eff_um
        } else {
            sr.b_eff_um.hypot(lash_sig)
        };
        let bcfg = AfqwFusionConfig::balanced();
        if !sr.used_scene {
            let stroke = (z_max - z_min).max(50.0);
            let prior_mad = (0.25 * stroke).max(self.r_std_um);
            if b_use > 0.40 * stroke
                || ln_f64(prior_mad / b_use.max(1.0)) < bcfg.pre_s1_min_info_gain_nats
            {
                let (c, d) =
                    self.record_pre_s1_decision(None, AfqwFusionDecision::UninformativeVsPosterior);
                return (c, d, Some(sr));
            }
        }
        let (cmd, dec) = self.eval_pre_s1_laplace_move(LaplaceMoveReq {
            target_z_um: target_z,
            b_eff_um: b_use,
            min_snr_dz: if sr.used_scene {
                req.min_snr_dz
            } else {
                bcfg.pre_s1_min_snr_dz
            },
            min_deadband_dof: if sr.used_scene {
                req.min_deadband_dof
            } else {
                bcfg.pre_s1_min_deadband_dof
            },
            min_saved_ms_per_extra_mwh: if sr.used_scene {
                cfg.pre_s1_min_saved_ms_per_extra_mwh
            } else {
                bcfg.pre_s1_min_saved_ms_per_extra_mwh
            },
            seat_max_sigma_dof: if sr.used_scene {
                cfg.pre_s1_seat_max_sigma_dof
            } else {
                bcfg.pre_s1_seat_max_sigma_dof
            },
            has_pd,
            t_ms: fobs.obs.timestamp_ms,
            frame_dt_ms: fobs.obs.frame_dt_ms.clamp(2.0, 200.0),
        });
        if cmd.is_some() {
            if let Some(ref mut pk) = self.park {
                if sr.used_scene {
                    pk.stats.scene_shrunk_moves = pk.stats.scene_shrunk_moves.saturating_add(1);
                } else {
                    pk.moved_by_park = true;
                    pk.flushed = false;
                    pk.stats.park_moves = pk.stats.park_moves.saturating_add(1);
                    pk.stats.scene_fallback_parks = pk.stats.scene_fallback_parks.saturating_add(1);
                }
            }
            if let Some(ref mut st) = self.afqw {
                st.pre_s1_moved_by_afqw = sr.used_scene;
                st.pre_s1_neural_moves = st.pre_s1_neural_moves.saturating_add(1);
            }
        }
        let (cmd_out, dec_out) = self.record_pre_s1_decision(cmd, dec);
        (cmd_out, dec_out, Some(sr))
    }
}

#[cfg(feature = "alloc")]
impl BayesAfController {
    #[inline]
    pub(super) fn has_dark_guided_hop_left(&self) -> bool {
        self.afqw.as_ref().is_some_and(|st| {
            st.guard.is_some_and(|g| {
                g.keep_dark_guided_probe
                    && st.neural_guide.is_some()
                    && st.neural_hops_taken < g.max_guided_hops
                    && self.cdaf_len <= usize::from(g.max_guided_cdaf_len)
            })
        })
    }

    /// Applies [`NeuralCommitGuard`] using a post-assimilation [`NeuralPolicyHint`]
    /// computed from the freshly updated [`Self::belief_snapshot`].
    pub fn guard_commit_with_policy(
        &mut self,
        cmd: FrameAfCommand,
        elapsed_ms: f64,
        hint: NeuralPolicyHint,
    ) -> FrameAfCommand {
        if !self.stage_neural_policy_hint(hint) {
            return cmd;
        }
        self.apply_neural_commit_guard(cmd, elapsed_ms)
    }

    /// Applies the opt-in `alpha`-scheduled [`NeuralCommitGuard`] + staged
    /// [`NeuralPolicyHint`] to a candidate `FrameAfCommand` (no-op when `None`).
    pub(super) fn apply_neural_commit_guard(
        &mut self,
        cmd: FrameAfCommand,
        elapsed_ms: f64,
    ) -> FrameAfCommand {
        let Some((guard, hint, defers_used)) = self.afqw.as_mut().and_then(|st| {
            let h = st.staged_policy.take();
            st.guard.map(|g| (g, h, st.policy_defers_used))
        }) else {
            return cmd;
        };
        let is_lock = matches!(
            cmd,
            FrameAfCommand::Finish(AfStatus::Locked)
                | FrameAfCommand::MoveAndFinish {
                    status: AfStatus::Locked,
                    ..
                }
        );
        if !is_lock {
            return cmd;
        }
        let a = self.cfg.alpha.clamp(0.0, 1.0);
        let (_, _, _, budget_ms, _) = self.decision_thresholds();
        let veto = guard.policy_fl_veto(a);
        let mut hard_veto = false;
        let mut want_verify = false;
        if guard.post_fl_cap_alpha1 < 1.0 {
            let cap = (a * guard.post_fl_cap_alpha1.clamp(1e-4, 1.0).ln()).exp();
            if self.posterior_summary().mass_outside_fl > cap {
                hard_veto = true;
            }
        }
        if let Some(h) = hint {
            if h.p_fl_lock > veto {
                hard_veto = true;
            } else if h.p_fl_lock > 0.5 * veto
                && (h.p_hit_verify - h.p_hit_lock) >= guard.policy_verify_gain_min
                && elapsed_ms + h.pred_verify_dt_ms.clamp(8.0, 120.0) < budget_ms
            {
                want_verify = true;
            }
        }
        if !hard_veto && !want_verify {
            return cmd;
        }
        let can_defer = defers_used < guard.max_policy_defers && elapsed_ms + 18.0 < budget_ms;
        if can_defer {
            if let Some(ref mut st) = self.afqw {
                st.policy_defers_used = st.policy_defers_used.saturating_add(1);
                st.guard_stats.policy_defers = st.guard_stats.policy_defers.saturating_add(1);
            }
            return match cmd {
                FrameAfCommand::MoveAndFinish {
                    via_pulse: Some(via),
                    target_pulse,
                    max_pps,
                    ..
                } => FrameAfCommand::MoveVia {
                    via_pulse: via,
                    target_pulse,
                    max_pps,
                    mode_req: None,
                },
                FrameAfCommand::MoveAndFinish {
                    via_pulse: None,
                    target_pulse,
                    max_pps,
                    ..
                } => FrameAfCommand::MoveTo {
                    target_pulse,
                    max_pps,
                    flyby: false,
                    in_motion_read: false,
                    mode_req: None,
                },
                _ => FrameAfCommand::WaitFrames {
                    mode_req: None,
                    coadd_frames: 1,
                    discard_inflight: false,
                },
            };
        }
        if hard_veto && guard.policy_abstain_on_veto && a >= guard.policy_abstain_min_alpha {
            if let Some(ref mut st) = self.afqw {
                st.guard_stats.policy_abstains = st.guard_stats.policy_abstains.saturating_add(1);
            }
            return FrameAfCommand::Finish(AfStatus::SnapFallback);
        }
        cmd
    }
}
