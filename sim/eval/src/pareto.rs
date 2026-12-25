//! Ricoh GR IV (`KB636`, `v1.21`) multi-objective AF speed-vs-accuracy Pareto frontier
//! evaluator, hypervolume & gap-to-physics scorer, and locked 30/20/50 split enforcer.
//!
//! Strictly scoped to GR IV (`KB636`). Enforces:
//! - Sealed `locked_holdout` (50%): refuses `--tune` and arbitrary `--alpha-grid` sweeps; only
//!   evaluates immutable pre-registered named frozen presets ([`FROZEN_PRESETS`]).
//! - Zero single-scalar hiding of false locks: computes exact non-dominated Pareto fronts in
//!   `(p50_ms, 100 - hit_crit_11_4um_pct)` and `(p95_ms, 100 - hit_crit_11_4um_pct)` under the
//!   explicit `false_lock_30um_pct <= 1.0%` cap (and unconstrained), plus the unconstrained 3D
//!   front `(p50_ms, 100 - hit_crit_11_4um_pct, false_lock_30um_pct)`.
//! - Side-by-side nominal and domain-randomized (`±12%` phase gain, `±4p` backlash, `0.8–1.4×`
//!   read noise, `±1.5p` zero-point offset) curves on every run.
//! - Separate `no_pre_s1` and `with_pre_s1` Cramér-Rao + stock-motor `PhysicsOracleEnvelope`
//!   reference frontiers (never merged into deployable envelopes).

use crate::eval2d::{
    load_split_patches, load_verified_calibration, par_map_indexed, rgbd_trial_seed,
    PreparedRgbdScene, RgbdEvalError, DEFAULT_RGBD_THREADS,
};
use crate::metrics::{SeedRange, SeedSplit};
use crate::vision_af::{PersonHeadDetector, VisionAfError, DEFAULT_VISION_WEIGHTS_PATH};
use gr_af_core::{
    decode_vision_seqlock_prior, exposure_time_s, idle_lv_mode, shutter_open_breakdown, AfStatus,
    FrameAfController, FrameControllerContext, FrontierController, FrontierParams, FrontierRung,
    FrontierTune, HybridLadderRung, LadderController, MotorDir, SensorReadoutMode, SubjectPrior,
    VisionSeqlockBox, VisionSeqlockRead, PHASE_WAVE_RING_SLOTS, PRE_TRIGGER_DUTY_WINDOW_MS,
    PRE_TRIGGER_MAX_DUTY, VISION_SEQLOCK_MAGIC, VISION_SEQLOCK_MAX_BOXES, VISION_SEQLOCK_VERSION,
};
use gr_af_vision::decode::SubjectClass;
use gr_fw::{CameraModel, CameraSpec};
use gr_sim_camera::gr4_plant::{
    gr4_coc_um, gr4_mode_exposures, gr4_pre_s1_stationary_ring_slots, gr4_regime_roi_bbox_norm,
    render_gr4_frame_2d, render_gr4_pdaf_strips_2d, run_gr4_regime_episode, sample_gr4_frame_2d,
    sample_gr4_frame_2d_with_ring, Gr4EpisodeOpts, Gr4MultiRatePlant, Gr4PlantInit,
    Gr4PlantTolerance, Gr4Readout2dParams, Gr4RegimeScene, OraclePreS1Mode, PhysicsOracleEnvelope,
    PhysicsOracleInput, PlantRealism, ZafWave2dRing, GR4_COC_CRIT_UM, GR4_COC_DOF_UM,
    GR4_COC_FALSE_LOCK_UM, GR4_V121_REF_STOCK_67P_MS, ZAF_RING_PAN_INVALIDATE_RAD_S,
};
use gr_sim_camera::{
    compute_cdaf_2d, roi_has_any_pdaf, roi_tile_centers_norm, AnalyticDefocusOptics,
    CorrelationMode, ForwardOpticsEvaluator, PatchGeometry, ReadNoiseMode, ReadoutScratch,
    SensorNoiseCalibration, SimRng, DEFAULT_EV_LADDER, MAX_APERTURE_F, MIN_APERTURE_F,
};
use gr_sim_world::{load_png_rgb8, DataManifest, DatasetSplit, ScenarioKind};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use thiserror::Error;

/// Byte-verified GR IV `v1.21` open-aperture (`f/2.8`, `SM=9 SVR=0`) `AF lock -> S2 shutter open`
/// baseline latency (`ms`; mode-specific `SM->9` revert vs H9 direct `SM=26/23/21/20->still`,
/// `+18.0 ms` `SVR >= 1` warm reset @ `0x5387a954`, and `31.9..73.7 ms` `f/3.2..f/16` stopdown are
/// computed per trial via [`shutter_open_breakdown`] unless overridden by caller).
pub const DEFAULT_T_S2_CAPTURE_OVERHEAD_MS: f64 =
    gr_af_core::profiles::ricoh_gr4::CAPTURE_OPEN_BASE_MS;
/// Provenance note stamped into every Pareto JSON and Markdown report for the byte-verified GR IV
/// `v1.21` S2 shutter-open model (`SM->9` revert vs H9 direct `SM->still`, `SVR>=1 +18ms`, Av table).
pub const S2_OVERHEAD_PROVENANCE: &str =
    "gr4_v121_byte_verified_s2_model_sm9_revert_vs_h9_direct_svr18ms_av_stopdown";
/// Strict green-box catastrophic false-lock (`CoC > 30 µm`) cap for primary 2D Pareto fronts (`%`).
pub const DEFAULT_FALSE_LOCK_CAP_PCT: f64 = 1.0;
/// Fixed dominated-hypervolume reference nadir for median latency `p50_ms` (`ms`).
pub const HV_REF_P50_MS: f64 = 500.0;
/// Fixed dominated-hypervolume reference nadir for tail latency `p95_ms` (`ms`).
pub const HV_REF_P95_MS: f64 = 1_000.0;
/// Fixed dominated-hypervolume reference nadir for critical miss rate `100 - hit_crit` (`%`).
pub const HV_REF_MISS_CRIT_PCT: f64 = 100.0;
/// Fixed dominated-hypervolume reference nadir for catastrophic false-lock rate (`%`).
pub const HV_REF_FALSE_LOCK_PCT: f64 = 50.0;
/// Maximum closed-loop steps per episode (hard termination safety cap).
const MAX_EPISODE_STEPS: usize = 96;
/// Default total seeds per synthetic stress regime across the 30/20/50 split (`60 / 40 / 100`).
pub const DEFAULT_REGIME_TOTAL_SEEDS: u64 = 200;

/// Immutable pre-registered named frozen presets across `alpha ∈ [0, 1]`.
///
/// Only these named configs are permitted on `--split holdout`.
pub const FROZEN_PRESETS: [(&str, f64); 7] = [
    ("rapid", 0.00),
    ("fast", 0.18),
    ("snappy", 0.36),
    ("canonical", 0.55),
    ("strict", 0.72),
    ("accurate", 0.86),
    ("precision", 1.00),
];

/// Default 11-point `alpha` sweep for `train` and `val` frontier mapping.
pub const DEFAULT_DEV_ALPHA_GRID: [(&str, f64); 11] = [
    ("alpha_0.00", 0.00),
    ("alpha_0.10", 0.10),
    ("alpha_0.20", 0.20),
    ("alpha_0.30", 0.30),
    ("alpha_0.40", 0.40),
    ("canonical", 0.55),
    ("alpha_0.65", 0.65),
    ("alpha_0.75", 0.75),
    ("alpha_0.85", 0.85),
    ("alpha_0.93", 0.93),
    ("alpha_1.00", 1.00),
];

/// Locked 30/20/50 dataset/seed split selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParetoSplit {
    /// 30% development split (`45` RGB-D scenes; seeds `[0, 0.3*N)`).
    Train,
    /// 20% validation split (`30` RGB-D scenes; seeds `[0.3*N, 0.5*N)`).
    Val,
    /// 50% sealed holdout split (`75` RGB-D scenes; seeds `[0.5*N, N)`). Sweeps/tuning refused.
    Holdout,
}

impl ParetoSplit {
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Val => "val",
            Self::Holdout => "holdout",
        }
    }

    pub const fn dataset_split(self) -> DatasetSplit {
        match self {
            Self::Train => DatasetSplit::Train,
            Self::Val => DatasetSplit::Val,
            Self::Holdout => DatasetSplit::LockedHoldout,
        }
    }
}

/// Benchmark family selector for `gr-sim pareto`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParetoBenchmark {
    /// 150 real RGB-D depth-layered 2D forward-optics scenes across the 6-EV ladder.
    Rgbd2d,
    /// All 14 physical stress regimes (lighting/SNR, optical/geometry traps, motion/control).
    Regimes,
    /// Both 150 real RGB-D 2D scenes and all 14 stress regimes.
    Both,
}

impl ParetoBenchmark {
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Rgbd2d => "2d",
            Self::Regimes => "regimes",
            Self::Both => "both",
        }
    }
}

/// Errors produced by [`run_gr4_pareto`].
#[derive(Debug, Error)]
pub enum ParetoError {
    #[error(
        "sealed holdout discipline violation: {0} (use --split train or --split val for sweeps/tuning; holdout only evaluates named frozen presets)"
    )]
    HoldoutSweepForbidden(&'static str),
    #[error("unknown frozen preset '{0}' (valid: rapid, fast, snappy, canonical, strict, accurate, precision)")]
    UnknownFrozenPreset(String),
    #[error("invalid GR IV pareto config: {0}")]
    InvalidConfig(&'static str),
    #[error(transparent)]
    Rgbd(#[from] RgbdEvalError),
    #[error("seed split error: {0}")]
    SeedSplit(String),
    #[error(transparent)]
    Vision(#[from] VisionAfError),
}

/// Complete configuration for a GR IV Pareto frontier run.
#[derive(Debug, Clone)]
pub struct ParetoConfig {
    pub split: ParetoSplit,
    pub benchmark: ParetoBenchmark,
    pub data_dir: PathBuf,
    /// Shooting (capture) aperture f-number (`2.8..=16.0`) for CoC scaling; AF runs at `f/2.8`.
    pub shooting_aperture_f: f64,
    /// Parameterized S2 capture-release overhead (`ms`) added for `s1_to_shutter_p50_ms`.
    pub t_s2_capture_overhead_ms: f64,
    /// Catastrophic false-lock (`CoC > 30 µm`) ceiling (`%`) for constrained 2D Pareto fronts.
    pub false_lock_cap_pct: f64,
    pub ev_ladder: Vec<f64>,
    pub noise_mode: ReadNoiseMode,
    pub corr_mode: CorrelationMode,
    pub geom: PatchGeometry,
    pub base_seed: u64,
    /// Total seeds per regime across all 3 splits (partitioned 30/20/50 by [`SeedSplit`]).
    pub regime_total_seeds: u64,
    pub threads: usize,
    /// Optional custom `alpha` grid (`train`/`val` only — hard-rejected on `holdout`!).
    pub custom_alpha_grid: Option<Vec<f64>>,
    /// If `true`, runs multi-objective Pareto hypervolume tuning over [`FrontierTune`] + knee
    /// selection (`--split train` ONLY — hard-rejected on both `val` and `holdout`!).
    pub tune_selection: bool,
    /// Number of multi-objective Pareto hypervolume candidate evaluations when `tune_selection` is
    /// `true` (`0` = knee selection only).
    pub tune_iters: usize,
    /// Frozen [`FrontierTune`] parameters for [`FrontierController`] (`F1..=F6`).
    pub frontier_tune: FrontierTune,
    /// Path to shipped INT8 `PersonHead-Nano` `GRPHQ7` v1 weights (`.q7`) for 0.0-ms async Core 3
    /// pixel-only detection on 2D RGB-D scenes (zero ground-truth labels).
    pub vision_weights_path: PathBuf,
    /// Optional filter of named frozen presets (e.g. `["canonical"]` or all 7 [`FROZEN_PRESETS`]).
    pub frozen_preset_names: Option<Vec<String>>,
}

impl Default for ParetoConfig {
    fn default() -> Self {
        Self {
            split: ParetoSplit::Val,
            benchmark: ParetoBenchmark::Both,
            data_dir: PathBuf::from("data"),
            shooting_aperture_f: 2.8,
            t_s2_capture_overhead_ms: DEFAULT_T_S2_CAPTURE_OVERHEAD_MS,
            false_lock_cap_pct: DEFAULT_FALSE_LOCK_CAP_PCT,
            ev_ladder: DEFAULT_EV_LADDER.to_vec(),
            noise_mode: ReadNoiseMode::OpticalBlack,
            corr_mode: CorrelationMode::Zncc,
            geom: PatchGeometry::default(),
            base_seed: 20_261_224,
            regime_total_seeds: DEFAULT_REGIME_TOTAL_SEEDS,
            threads: DEFAULT_RGBD_THREADS,
            custom_alpha_grid: None,
            tune_selection: false,
            tune_iters: 24,
            frontier_tune: FrontierTune::DEFAULT,
            vision_weights_path: PathBuf::from(DEFAULT_VISION_WEIGHTS_PATH),
            frozen_preset_names: None,
        }
    }
}

impl ParetoConfig {
    /// `true` iff using the default byte-verified per-trial GR IV `v1.21` S2 release chain model.
    #[inline]
    pub fn uses_byte_verified_s2(&self) -> bool {
        (self.t_s2_capture_overhead_ms - DEFAULT_T_S2_CAPTURE_OVERHEAD_MS).abs() <= 1e-9
    }
    /// Validates config and enforces sealed 30/20/50 holdout discipline before any data is loaded.
    pub fn resolve_operating_points(&self) -> Result<Vec<(String, f64)>, ParetoError> {
        if !(MIN_APERTURE_F..=MAX_APERTURE_F).contains(&self.shooting_aperture_f) {
            return Err(ParetoError::InvalidConfig(
                "shooting_aperture_f must be in [2.8, 16.0]",
            ));
        }
        if !self.t_s2_capture_overhead_ms.is_finite() || self.t_s2_capture_overhead_ms < 0.0 {
            return Err(ParetoError::InvalidConfig(
                "t_s2_capture_overhead_ms must be finite and >= 0",
            ));
        }
        if !self.false_lock_cap_pct.is_finite() || !(0.0..=100.0).contains(&self.false_lock_cap_pct)
        {
            return Err(ParetoError::InvalidConfig(
                "false_lock_cap_pct must be in [0.0, 100.0]",
            ));
        }
        if self.ev_ladder.is_empty() {
            return Err(ParetoError::InvalidConfig("ev_ladder must not be empty"));
        }
        if self
            .ev_ladder
            .iter()
            .any(|ev| !ev.is_finite() || !(-10.0..=22.0).contains(ev))
        {
            return Err(ParetoError::InvalidConfig(
                "every EV in ev_ladder must be finite and within [-10.0, +22.0]",
            ));
        }
        if self.regime_total_seeds < 10 {
            return Err(ParetoError::InvalidConfig(
                "regime_total_seeds must be >= 10",
            ));
        }

        if self.tune_selection && self.split != ParetoSplit::Train {
            return Err(ParetoError::HoldoutSweepForbidden(
                if self.split == ParetoSplit::Holdout {
                    "--tune optimization/selection is prohibited on locked holdout"
                } else {
                    "--tune hyperparameter optimization is permitted only on --split train (validate frozen params on val)"
                },
            ));
        }

        if self.split == ParetoSplit::Holdout {
            if self.custom_alpha_grid.is_some() {
                return Err(ParetoError::HoldoutSweepForbidden(
                    "custom --alpha-grid sweeps are prohibited on locked holdout",
                ));
            }
            return self.resolve_frozen_presets();
        }

        if self.frozen_preset_names.is_some() {
            return self.resolve_frozen_presets();
        }
        if let Some(grid) = &self.custom_alpha_grid {
            if grid.is_empty() {
                return Err(ParetoError::InvalidConfig("alpha_grid must not be empty"));
            }
            let mut pts = Vec::with_capacity(grid.len());
            for &a in grid {
                if !a.is_finite() || !(0.0..=1.0).contains(&a) {
                    return Err(ParetoError::InvalidConfig(
                        "every alpha in alpha_grid must lie in [0.0, 1.0]",
                    ));
                }
                let name = if (a - 0.55).abs() < 1e-6 {
                    "canonical".to_string()
                } else {
                    format!("alpha_{a:.3}")
                };
                pts.push((name, a));
            }
            return Ok(pts);
        }
        Ok(DEFAULT_DEV_ALPHA_GRID
            .iter()
            .map(|&(n, a)| (n.to_string(), a))
            .collect())
    }

    fn resolve_frozen_presets(&self) -> Result<Vec<(String, f64)>, ParetoError> {
        match &self.frozen_preset_names {
            None => Ok(FROZEN_PRESETS
                .iter()
                .map(|&(n, a)| (n.to_string(), a))
                .collect()),
            Some(names) => {
                if names.is_empty() {
                    return Err(ParetoError::InvalidConfig("presets list must not be empty"));
                }
                let mut out = Vec::with_capacity(names.len());
                for raw in names {
                    let trimmed = raw.trim();
                    let Some(&(_, a)) = FROZEN_PRESETS.iter().find(|&&(n, _)| n == trimmed) else {
                        return Err(ParetoError::UnknownFrozenPreset(trimmed.to_string()));
                    };
                    out.push((trimmed.to_string(), a));
                }
                Ok(out)
            }
        }
    }
}

/// Internal per-trial outcome record aggregated into [`ParetoPoint`].
#[derive(Debug, Clone, Copy)]
struct RawTrial {
    latency_ms: f64,
    shutter_ms: f64,
    locked: bool,
    coc_um: f64,
    hit_crit: bool,
    hit_dof: bool,
    false_lock: bool,
    mtf50_ratio: f64,
    extra_mwh: f64,
    pre_s1_duty_pct: f64,
    post_s1_mwh: f64,
    pulses: u32,
    reversals: u32,
    mode_switches: u32,
    frames: u32,
    safety_clean: bool,
}

/// Aggregated metrics for one `(controller_family, config_name, alpha, plant_realism)` point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParetoPoint {
    pub family_id: String,
    pub family_label: String,
    pub config_name: String,
    /// Threshold parameter `alpha ∈ [0, 1]` (`stock_gr4_v121` canonical sits at `0.50`).
    pub alpha: f64,
    pub realism: PlantRealism,
    pub is_oracle: bool,
    pub uses_pre_s1_cache: bool,
    pub uses_pre_s1_motor: bool,
    pub uses_l1_fast_pdaf: bool,
    pub n_trials: usize,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub mean_ms: f64,
    pub s1_to_shutter_p50_ms: f64,
    pub s1_to_shutter_p95_ms: f64,
    pub hit_crit_11_4um_pct: f64,
    pub hit_dof_19um_pct: f64,
    pub false_lock_30um_pct: f64,
    pub lock_rate_pct: f64,
    pub median_coc_um: f64,
    pub p95_coc_um: f64,
    pub median_mtf50_ratio: f64,
    pub extra_mwh_per_shot: f64,
    pub max_pre_s1_duty_pct: f64,
    pub post_s1_mwh_per_shot: f64,
    pub mean_pulses: f64,
    pub mean_reversals: f64,
    pub mean_mode_switches: f64,
    pub mean_frames: f64,
    pub safety_violations: u32,
}

impl ParetoPoint {
    /// Critical-sharpness miss rate `100 - hit_crit_11_4um_pct` (`%`, minimized).
    #[inline]
    pub fn miss_crit_pct(&self) -> f64 {
        (100.0 - self.hit_crit_11_4um_pct).clamp(0.0, 100.0)
    }
}

/// Compact coordinate identifying a non-dominated point on a 2D or 3D Pareto frontier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrontierMember {
    pub family_id: String,
    pub config_name: String,
    pub alpha: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub s1_to_shutter_p50_ms: f64,
    pub hit_crit_11_4um_pct: f64,
    pub hit_dof_19um_pct: f64,
    pub false_lock_30um_pct: f64,
    pub median_coc_um: f64,
    pub p95_coc_um: f64,
    pub median_mtf50_ratio: f64,
    pub extra_mwh_per_shot: f64,
    pub max_pre_s1_duty_pct: f64,
}

impl From<&ParetoPoint> for FrontierMember {
    fn from(p: &ParetoPoint) -> Self {
        Self {
            family_id: p.family_id.clone(),
            config_name: p.config_name.clone(),
            alpha: p.alpha,
            p50_ms: p.p50_ms,
            p95_ms: p.p95_ms,
            s1_to_shutter_p50_ms: p.s1_to_shutter_p50_ms,
            hit_crit_11_4um_pct: p.hit_crit_11_4um_pct,
            hit_dof_19um_pct: p.hit_dof_19um_pct,
            false_lock_30um_pct: p.false_lock_30um_pct,
            median_coc_um: p.median_coc_um,
            p95_coc_um: p.p95_coc_um,
            median_mtf50_ratio: p.median_mtf50_ratio,
            extra_mwh_per_shot: p.extra_mwh_per_shot,
            max_pre_s1_duty_pct: p.max_pre_s1_duty_pct,
        }
    }
}

/// Per-family Pareto frontier, normalized hypervolumes, and `% Stock -> Physics gap closed`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FamilyFrontierSummary {
    pub family_id: String,
    pub family_label: String,
    pub realism: PlantRealism,
    pub is_oracle: bool,
    /// Exact normalized 2D hypervolume in `(p50_ms / 500, miss_crit_pct / 100)` across all points.
    pub hv_2d_p50: f64,
    /// Exact normalized 2D hypervolume in `(p50_ms / 500, miss_crit_pct / 100)` restricted to
    /// `false_lock_30um_pct <= false_lock_cap_pct` (`1.0%` default).
    pub hv_2d_p50_capped: f64,
    /// Exact normalized 2D hypervolume in `(p95_ms / 1000, miss_crit_pct / 100)`.
    pub hv_2d_p95: f64,
    /// Exact normalized 2D hypervolume in `(p95_ms / 1000, miss_crit_pct / 100)` under the
    /// `false_lock_30um_pct <= false_lock_cap_pct` cap.
    pub hv_2d_p95_capped: f64,
    /// Exact normalized 3D hypervolume in `(p50_ms / 500, miss_crit / 100, false_lock / 50)`.
    pub hv_3d: f64,
    /// `%` of `Stock -> Physics(with_pre_s1)` `hv_2d_p50` gap closed.
    pub pct_gap_closed_p50: f64,
    /// `%` of `Stock -> Physics(no_pre_s1)` `hv_2d_p50` gap closed.
    pub pct_gap_closed_p50_no_pre_s1: f64,
    /// `%` of `Stock -> Physics(with_pre_s1)` `hv_2d_p95` gap closed.
    pub pct_gap_closed_p95: f64,
    /// `%` of `Stock -> Physics(with_pre_s1)` `hv_3d` gap closed.
    pub pct_gap_closed_3d: f64,
    /// `%` of `Stock -> Physics(with_pre_s1)` false-lock-capped `hv_2d_p50_capped` gap closed.
    pub pct_gap_closed_p50_capped: f64,
    /// Non-dominated 2D `(p50_ms, miss_crit)` front subject to `false_lock <= cap`.
    pub front_2d_p50_capped: Vec<FrontierMember>,
    /// Unconstrained non-dominated 2D `(p50_ms, miss_crit)` front.
    pub front_2d_p50_unconstrained: Vec<FrontierMember>,
    /// Non-dominated 2D `(p95_ms, miss_crit)` front subject to `false_lock <= cap`.
    pub front_2d_p95_capped: Vec<FrontierMember>,
    /// Unconstrained non-dominated 2D `(p95_ms, miss_crit)` front.
    pub front_2d_p95_unconstrained: Vec<FrontierMember>,
    /// Unconstrained non-dominated 3D `(p50_ms, miss_crit, false_lock)` front.
    pub front_3d_unconstrained: Vec<FrontierMember>,
    /// Canonical knee snapshot for quick side-by-side table readout.
    pub canonical: FrontierMember,
    /// Populated only when `tune_selection == true` on `train`/`val` (always `None` on `holdout`).
    pub tuned_knee: Option<FrontierMember>,
}

/// Per-regime (or per-EV slice) gap-to-physics leaderboard row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SliceGapRow {
    pub slice_id: String,
    pub realism: PlantRealism,
    pub n_trials: usize,
    pub stock_p50_ms: f64,
    pub stock_p95_ms: f64,
    pub stock_hit_crit_pct: f64,
    pub stock_false_lock_pct: f64,
    pub l4_p50_ms: f64,
    pub l4_l2_p50_ms: f64,
    pub day0_best_p50_ms: f64,
    pub day0_best_p95_ms: f64,
    pub day0_best_hit_crit_pct: f64,
    pub day0_best_false_lock_pct: f64,
    pub day0_best_median_coc_um: f64,
    pub day0_best_mtf50: f64,
    pub frontier_f5_p50_ms: f64,
    pub frontier_f5_p95_ms: f64,
    pub frontier_f5_shutter_p50_ms: f64,
    pub frontier_f5_hit_crit_pct: f64,
    pub frontier_f5_hit_dof_pct: f64,
    pub frontier_f5_false_lock_pct: f64,
    pub frontier_f5_median_coc_um: f64,
    pub frontier_f5_mtf50: f64,
    pub frontier_f5_pct_latency_gap_closed: f64,
    pub frontier_f6_pres1_p50_ms: f64,
    pub frontier_f6_pres1_hit_crit_pct: f64,
    pub frontier_f6_pres1_false_lock_pct: f64,
    pub frontier_f6_pres1_extra_mwh: f64,
    pub frontier_f7_p50_ms: f64,
    pub frontier_f7_p95_ms: f64,
    pub frontier_f7_shutter_p50_ms: f64,
    pub frontier_f7_hit_crit_pct: f64,
    pub frontier_f7_hit_dof_pct: f64,
    pub frontier_f7_false_lock_pct: f64,
    pub frontier_f7_median_coc_um: f64,
    pub frontier_f7_mtf50: f64,
    pub frontier_f7_pct_latency_gap_closed: f64,
    pub frontier_f7_pres1_p50_ms: f64,
    pub frontier_f7_pres1_hit_crit_pct: f64,
    pub frontier_f7_pres1_false_lock_pct: f64,
    pub frontier_f7_pres1_extra_mwh: f64,
    pub physics_no_pre_s1_p50_ms: f64,
    pub physics_with_pre_s1_p50_ms: f64,
    pub physics_with_pre_s1_hit_crit_pct: f64,
    /// Remaining latency gap `frontier_f7_p50_ms - physics_with_pre_s1_p50_ms` (`ms`).
    pub remaining_p50_gap_ms: f64,
    /// Remaining critical hit-rate gap `physics_hit_crit - frontier_f7_hit_crit` (`pp`).
    pub remaining_hit_crit_gap_pp: f64,
    /// `%` of `stock_p50_ms - physics_with_pre_s1_p50_ms` closed by `+L4+L2+L1`.
    pub pct_latency_gap_closed: f64,
}

/// Complete Pareto evaluation block for one benchmark (`2d` or `regimes`) across both plant
/// realism tiers (`nominal` and `domain_randomized`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkParetoReport {
    pub benchmark_id: String,
    pub split: ParetoSplit,
    pub n_scenes_or_regimes: usize,
    pub trials_per_point: usize,
    pub points: Vec<ParetoPoint>,
    pub families: Vec<FamilyFrontierSummary>,
    /// Combined `0.0-mWh` deployable (non-oracle, non-pre-S1-motor) Pareto front per realism tier.
    pub deployable_front_p50_capped_nominal: Vec<FrontierMember>,
    pub deployable_front_p50_capped_randomized: Vec<FrontierMember>,
    pub deployable_front_3d_nominal: Vec<FrontierMember>,
    pub deployable_front_3d_randomized: Vec<FrontierMember>,
    /// Strictly separate opt-in `SetFocusCtrlMode(0)` pre-S1 (`+F6`) Pareto front per realism tier
    /// (accounted with explicit `extra_mwh_per_shot` & `<= 2.5%` duty; never merged into `0-mWh`).
    pub pre_s1_front_p50_capped_nominal: Vec<FrontierMember>,
    pub pre_s1_front_p50_capped_randomized: Vec<FrontierMember>,
    pub pre_s1_front_3d_nominal: Vec<FrontierMember>,
    pub pre_s1_front_3d_randomized: Vec<FrontierMember>,
    /// Paired `B = 1,000` bootstrap 95% CIs on DR `F5` vs `Day-0 +L4+L2+L1` and `Stock v1.21`.
    pub paired_bootstrap_dr: Option<PairedFrontierBootstrap>,
    /// Per-regime (or per-tag) gap-to-physics leaderboard sorted by remaining headroom.
    pub regime_leaderboard: Vec<SliceGapRow>,
    /// Per-EV gap-to-physics breakdown (populated on `2d`).
    pub ev_leaderboard: Vec<SliceGapRow>,
    /// Total firmware safety-fence violations across all points & trials (must equal `0`).
    pub total_safety_violations: u32,
}

/// Headline `67p` (`0.7 m -> ∞`, `f/2.8`) calibration anchor row vs GR IV v1.21 reference timeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Headline67pRow {
    pub ev: f64,
    pub ref_stock_ms: f64,
    pub sim_stock_p50_ms: f64,
    pub stock_delta_ms: f64,
    pub sim_l4_p50_ms: f64,
    pub sim_l4_l2_p50_ms: f64,
    pub sim_l4_l2_l1_p50_ms: f64,
    pub sim_frontier_f5_p50_ms: f64,
    pub sim_frontier_f6_pres1_p50_ms: f64,
    pub sim_frontier_f7_p50_ms: f64,
    pub sim_frontier_f7_pres1_p50_ms: f64,
    pub sim_stock_shutter_p50_ms: f64,
    pub sim_frontier_f5_shutter_p50_ms: f64,
    pub sim_frontier_f7_shutter_p50_ms: f64,
    pub physics_no_pre_s1_p50_ms: f64,
    pub physics_with_pre_s1_p50_ms: f64,
}

/// Paired trial-level bootstrap 95% confidence intervals (domain-randomized canonical operating point).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairedFrontierBootstrap {
    pub n_trials: usize,
    pub n_resamples: usize,
    /// `F5 p50 - Day-0 best p50` (`ms`, negative = faster).
    pub f5_vs_day0_delta_p50_ms: [f64; 3],
    /// `F5 p95 - Day-0 best p95` (`ms`, negative = faster).
    pub f5_vs_day0_delta_p95_ms: [f64; 3],
    /// `F5 S1->S2 shutter p50 - Day-0 best S1->S2 shutter p50` (`ms`, negative = faster).
    pub f5_vs_day0_delta_shutter_p50_ms: [f64; 3],
    /// `F5 hit_crit - Day-0 best hit_crit` (`pp`, positive = sharper).
    pub f5_vs_day0_delta_hit_crit_pp: [f64; 3],
    /// `F5 false_lock - Day-0 best false_lock` (`pp`, negative = safer).
    pub f5_vs_day0_delta_false_lock_pp: [f64; 3],
    /// `F5 p50 - Stock v1.21 p50` (`ms`, negative = faster).
    pub f5_vs_stock_delta_p50_ms: [f64; 3],
    /// `F5 hit_crit - Stock v1.21 hit_crit` (`pp`, positive = sharper).
    pub f5_vs_stock_delta_hit_crit_pp: [f64; 3],
    /// `F7 p50 - M2C F5 p50` (`ms`, negative = faster).
    pub f7_vs_f5_delta_p50_ms: [f64; 3],
    /// `F7 p95 - M2C F5 p95` (`ms`, negative = faster).
    pub f7_vs_f5_delta_p95_ms: [f64; 3],
    /// `F7 S1->S2 shutter p50 - M2C F5 shutter p50` (`ms`, negative = faster).
    pub f7_vs_f5_delta_shutter_p50_ms: [f64; 3],
    /// `F7 hit_crit - M2C F5 hit_crit` (`pp`, positive = sharper).
    pub f7_vs_f5_delta_hit_crit_pp: [f64; 3],
    /// `F7 false_lock - M2C F5 false_lock` (`pp`, negative = safer).
    pub f7_vs_f5_delta_false_lock_pp: [f64; 3],
    /// `F7 p50 - Day-0 best p50` (`ms`, negative = faster).
    pub f7_vs_day0_delta_p50_ms: [f64; 3],
    /// `F7 p95 - Day-0 best p95` (`ms`, negative = faster).
    pub f7_vs_day0_delta_p95_ms: [f64; 3],
    /// `F7 S1->S2 shutter p50 - Day-0 best shutter p50` (`ms`, negative = faster).
    pub f7_vs_day0_delta_shutter_p50_ms: [f64; 3],
    /// `F7 hit_crit - Day-0 best hit_crit` (`pp`, positive = sharper).
    pub f7_vs_day0_delta_hit_crit_pp: [f64; 3],
    /// `F7 false_lock - Day-0 best false_lock` (`pp`, negative = safer).
    pub f7_vs_day0_delta_false_lock_pp: [f64; 3],
    /// `F7 p50 - Stock v1.21 p50` (`ms`, negative = faster).
    pub f7_vs_stock_delta_p50_ms: [f64; 3],
    /// `F7 hit_crit - Stock v1.21 hit_crit` (`pp`, positive = sharper).
    pub f7_vs_stock_delta_hit_crit_pp: [f64; 3],
    /// `F7 false_lock - Stock v1.21 false_lock` (`pp`, negative = safer).
    pub f7_vs_stock_delta_false_lock_pp: [f64; 3],
}

/// Summary of a strict `--split train --tune` multi-objective Pareto hypervolume optimization run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrontierTuneReport {
    pub evaluations: usize,
    pub accepted_steps: usize,
    pub initial_objective: f64,
    pub best_objective: f64,
    pub initial_tune: FrontierTune,
    pub best_tune: FrontierTune,
    pub train_regimes_hv_p50_dr: Option<f64>,
    pub train_rgbd_hv_p50_dr: Option<f64>,
}

/// Top-level JSON/Markdown report returned by [`run_gr4_pareto`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Gr4ParetoReport {
    pub schema_version: String,
    pub camera_model: String,
    pub firmware_baseline: String,
    pub split: ParetoSplit,
    pub holdout_sealed: bool,
    pub tune_selection: bool,
    pub af_aperture_f: f64,
    pub shooting_aperture_f: f64,
    pub t_s2_capture_overhead_ms: f64,
    pub t_s2_capture_overhead_provenance: String,
    pub false_lock_cap_pct: f64,
    pub hypervolume_reference: HypervolumeRef,
    pub split_lock_sha256: Option<String>,
    pub calibration_sha256: Option<String>,
    pub base_seed: u64,
    pub frontier_tune: FrontierTune,
    pub vision_weights_sha256: Option<String>,
    pub vision_detected_scenes: Option<usize>,
    pub tune_report: Option<FrontierTuneReport>,
    pub headline_67p_anchor: Vec<Headline67pRow>,
    pub rgbd_2d: Option<BenchmarkParetoReport>,
    pub regimes_14: Option<BenchmarkParetoReport>,
}

/// Documented fixed reference nadir for all normalized `[0, 1]` dominated-hypervolume metrics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HypervolumeRef {
    pub ref_p50_ms: f64,
    pub ref_p95_ms: f64,
    pub ref_miss_crit_pct: f64,
    pub ref_false_lock_pct: f64,
}

impl Default for HypervolumeRef {
    fn default() -> Self {
        Self {
            ref_p50_ms: HV_REF_P50_MS,
            ref_p95_ms: HV_REF_P95_MS,
            ref_miss_crit_pct: HV_REF_MISS_CRIT_PCT,
            ref_false_lock_pct: HV_REF_FALSE_LOCK_PCT,
        }
    }
}

// =============================================================================
// Exact non-dominated Pareto sorting & 2D/3D dominated hypervolume geometry
// =============================================================================

const DOM_EPS: f64 = 1e-9;

/// Returns indices of exact non-dominated minimization points `(x, y)` sorted by ascending `x`
/// (and strictly descending `y`).
pub fn pareto_front_2d_min(coords: &[(f64, f64)]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..coords.len())
        .filter(|&i| coords[i].0.is_finite() && coords[i].1.is_finite())
        .collect();
    order.sort_by(|&a, &b| {
        coords[a]
            .0
            .total_cmp(&coords[b].0)
            .then_with(|| coords[a].1.total_cmp(&coords[b].1))
            .then_with(|| a.cmp(&b))
    });
    let mut front: Vec<usize> = Vec::new();
    let mut best_y = f64::INFINITY;
    for idx in order {
        let (x, y) = coords[idx];
        if let Some(&last) = front.last() {
            if (x - coords[last].0).abs() <= DOM_EPS && (y - coords[last].1).abs() <= DOM_EPS {
                continue;
            }
        }
        if y + DOM_EPS < best_y {
            best_y = y;
            front.push(idx);
        }
    }
    front
}

/// Returns indices of exact non-dominated minimization points `(x, y, z)` sorted by ascending
/// `(x, y, z)`.
pub fn pareto_front_3d_min(coords: &[(f64, f64, f64)]) -> Vec<usize> {
    let valid: Vec<usize> = (0..coords.len())
        .filter(|&i| {
            let (x, y, z) = coords[i];
            x.is_finite() && y.is_finite() && z.is_finite()
        })
        .collect();
    let mut out = Vec::new();
    'outer: for &i in &valid {
        let (xi, yi, zi) = coords[i];
        for &j in &valid {
            if i == j {
                continue;
            }
            let (xj, yj, zj) = coords[j];
            let all_le = xj <= xi + DOM_EPS && yj <= yi + DOM_EPS && zj <= zi + DOM_EPS;
            let any_lt = xj + DOM_EPS < xi || yj + DOM_EPS < yi || zj + DOM_EPS < zi;
            let tie_earlier = (xj - xi).abs() <= DOM_EPS
                && (yj - yi).abs() <= DOM_EPS
                && (zj - zi).abs() <= DOM_EPS
                && j < i;
            if (all_le && any_lt) || tie_earlier {
                continue 'outer;
            }
        }
        out.push(i);
    }
    out.sort_by(|&a, &b| {
        coords[a]
            .0
            .total_cmp(&coords[b].0)
            .then_with(|| coords[a].1.total_cmp(&coords[b].1))
            .then_with(|| coords[a].2.total_cmp(&coords[b].2))
    });
    out
}

/// Exact normalized `[0, 1]` 2D dominated hypervolume for minimization objectives `(x, y)`
/// relative to Utopia `(0, 0)` and nadir `(ref_x, ref_y)`.
pub fn hypervolume_2d_normalized(coords: &[(f64, f64)], ref_x: f64, ref_y: f64) -> f64 {
    if ref_x <= 0.0 || ref_y <= 0.0 {
        return 0.0;
    }
    let clipped: Vec<(f64, f64)> = coords
        .iter()
        .copied()
        .filter(|&(x, y)| x.is_finite() && y.is_finite() && x < ref_x && y < ref_y)
        .map(|(x, y)| (x.max(0.0), y.max(0.0)))
        .collect();
    if clipped.is_empty() {
        return 0.0;
    }
    let front = pareto_front_2d_min(&clipped);
    let mut area = 0.0;
    for (pos, &idx) in front.iter().enumerate() {
        let (x, y) = clipped[idx];
        let next_x = front.get(pos + 1).map_or(ref_x, |&ni| clipped[ni].0);
        if next_x > x {
            area += (next_x - x) * (ref_y - y);
        }
    }
    (area / (ref_x * ref_y)).clamp(0.0, 1.0)
}

/// Exact normalized `[0, 1]` 3D dominated hypervolume for minimization objectives `(x, y, z)`
/// relative to Utopia `(0, 0, 0)` and nadir `(ref_x, ref_y, ref_z)` by exact `z`-slab integration.
pub fn hypervolume_3d_normalized(
    coords: &[(f64, f64, f64)],
    ref_x: f64,
    ref_y: f64,
    ref_z: f64,
) -> f64 {
    if ref_x <= 0.0 || ref_y <= 0.0 || ref_z <= 0.0 {
        return 0.0;
    }
    let mut clipped: Vec<(f64, f64, f64)> = coords
        .iter()
        .copied()
        .filter(|&(x, y, z)| {
            x.is_finite() && y.is_finite() && z.is_finite() && x < ref_x && y < ref_y && z < ref_z
        })
        .map(|(x, y, z)| (x.max(0.0), y.max(0.0), z.max(0.0)))
        .collect();
    if clipped.is_empty() {
        return 0.0;
    }
    clipped.sort_by(|a, b| a.2.total_cmp(&b.2));
    let mut vol_norm = 0.0;
    let mut active_xy: Vec<(f64, f64)> = Vec::with_capacity(clipped.len());
    let mut i = 0;
    while i < clipped.len() {
        let z_cur = clipped[i].2;
        while i < clipped.len() && (clipped[i].2 - z_cur).abs() <= DOM_EPS {
            active_xy.push((clipped[i].0, clipped[i].1));
            i += 1;
        }
        let z_next = if i < clipped.len() {
            clipped[i].2
        } else {
            ref_z
        };
        let dz_norm = (z_next - z_cur) / ref_z;
        if dz_norm > 0.0 {
            vol_norm += dz_norm * hypervolume_2d_normalized(&active_xy, ref_x, ref_y);
        }
    }
    vol_norm.clamp(0.0, 1.0)
}

#[inline]
fn pct_gap_closed(hv: f64, hv_stock: f64, hv_oracle: f64) -> f64 {
    let denom = hv_oracle - hv_stock;
    if denom.abs() <= 1e-9 {
        0.0
    } else {
        100.0 * (hv - hv_stock) / denom
    }
}

fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

#[derive(Clone, Copy)]
struct TrialSummaryMeta<'a> {
    family_id: &'a str,
    family_label: &'a str,
    config_name: &'a str,
    alpha: f64,
    realism: PlantRealism,
    is_oracle: bool,
    uses_pre_s1_cache: bool,
    uses_pre_s1_motor: bool,
    uses_l1_fast_pdaf: bool,
}

fn summarize_trials(meta: TrialSummaryMeta<'_>, trials: &[RawTrial]) -> ParetoPoint {
    let TrialSummaryMeta {
        family_id,
        family_label,
        config_name,
        alpha,
        realism,
        is_oracle,
        uses_pre_s1_cache,
        uses_pre_s1_motor,
        uses_l1_fast_pdaf,
    } = meta;
    let n = trials.len();
    let nf = n.max(1) as f64;
    let mut lats: Vec<f64> = trials.iter().map(|t| t.latency_ms).collect();
    let mut shuts: Vec<f64> = trials.iter().map(|t| t.shutter_ms).collect();
    let mut cocs: Vec<f64> = trials.iter().map(|t| t.coc_um).collect();
    let mut mtfs: Vec<f64> = trials.iter().map(|t| t.mtf50_ratio).collect();
    lats.sort_by(f64::total_cmp);
    shuts.sort_by(f64::total_cmp);
    cocs.sort_by(f64::total_cmp);
    mtfs.sort_by(f64::total_cmp);

    let p50_ms = quantile_sorted(&lats, 0.50);
    let p95_ms = quantile_sorted(&lats, 0.95);
    let shutter_p50_ms = quantile_sorted(&shuts, 0.50);
    let shutter_p95_ms = quantile_sorted(&shuts, 0.95);
    let mean_ms = trials.iter().map(|t| t.latency_ms).sum::<f64>() / nf;
    let hit_crit = 100.0 * (trials.iter().filter(|t| t.hit_crit).count() as f64) / nf;
    let hit_dof = 100.0 * (trials.iter().filter(|t| t.hit_dof).count() as f64) / nf;
    let false_lock = 100.0 * (trials.iter().filter(|t| t.false_lock).count() as f64) / nf;
    let lock_rate = 100.0 * (trials.iter().filter(|t| t.locked).count() as f64) / nf;
    let extra_mwh = trials.iter().map(|t| t.extra_mwh).sum::<f64>() / nf;
    let max_pre_s1_duty_pct = trials
        .iter()
        .map(|t| t.pre_s1_duty_pct)
        .fold(0.0_f64, f64::max);
    let post_mwh = trials.iter().map(|t| t.post_s1_mwh).sum::<f64>() / nf;
    let mean_pulses = trials.iter().map(|t| f64::from(t.pulses)).sum::<f64>() / nf;
    let mean_rev = trials.iter().map(|t| f64::from(t.reversals)).sum::<f64>() / nf;
    let mean_sw = trials
        .iter()
        .map(|t| f64::from(t.mode_switches))
        .sum::<f64>()
        / nf;
    let mean_fr = trials.iter().map(|t| f64::from(t.frames)).sum::<f64>() / nf;
    let safety_violations = trials.iter().filter(|t| !t.safety_clean).count() as u32;

    ParetoPoint {
        family_id: family_id.to_string(),
        family_label: family_label.to_string(),
        config_name: config_name.to_string(),
        alpha,
        realism,
        is_oracle,
        uses_pre_s1_cache,
        uses_pre_s1_motor,
        uses_l1_fast_pdaf,
        n_trials: n,
        p50_ms,
        p95_ms,
        mean_ms,
        s1_to_shutter_p50_ms: shutter_p50_ms,
        s1_to_shutter_p95_ms: shutter_p95_ms,
        hit_crit_11_4um_pct: hit_crit,
        hit_dof_19um_pct: hit_dof,
        false_lock_30um_pct: false_lock,
        lock_rate_pct: lock_rate,
        median_coc_um: quantile_sorted(&cocs, 0.50),
        p95_coc_um: quantile_sorted(&cocs, 0.95),
        median_mtf50_ratio: quantile_sorted(&mtfs, 0.50),
        extra_mwh_per_shot: extra_mwh,
        max_pre_s1_duty_pct,
        post_s1_mwh_per_shot: post_mwh,
        mean_pulses,
        mean_reversals: mean_rev,
        mean_mode_switches: mean_sw,
        mean_frames: mean_fr,
        safety_violations,
    }
}

fn build_family_summaries(
    points: &[ParetoPoint],
    false_lock_cap_pct: f64,
    tune_selection: bool,
) -> Vec<FamilyFrontierSummary> {
    let ordered_ids: [&str; 14] = [
        HybridLadderRung::StockV121.id(),
        HybridLadderRung::L4SkipCaf.id(),
        HybridLadderRung::L4L2PreS1.id(),
        HybridLadderRung::L4L2L1FastVerify.id(),
        FrontierRung::F1BayesSprt.id(),
        FrontierRung::F2InfoStack.id(),
        FrontierRung::F3FlybyCdaf.id(),
        FrontierRung::F4KalmanFlyby.id(),
        FrontierRung::F5VisionPrior.id(),
        FrontierRung::F7RawPyramid.id(),
        FrontierRung::F6PreS1Mode0.id(),
        FrontierRung::F7PreS1Mode0.id(),
        OraclePreS1Mode::NoPreS1.id(),
        OraclePreS1Mode::WithPreS1.id(),
    ];

    let mut out = Vec::new();
    for realism in [PlantRealism::Nominal, PlantRealism::DomainRandomized] {
        struct RawFam<'a> {
            id: &'a str,
            pts: Vec<&'a ParetoPoint>,
            hv_p50: f64,
            hv_p50_cap: f64,
            hv_p95: f64,
            hv_p95_cap: f64,
            hv_3d: f64,
        }
        let mut raws = Vec::new();
        for &fid in &ordered_ids {
            let pts: Vec<&ParetoPoint> = points
                .iter()
                .filter(|p| p.realism == realism && p.family_id == fid)
                .collect();
            if pts.is_empty() {
                continue;
            }
            let c_p50: Vec<(f64, f64)> =
                pts.iter().map(|p| (p.p50_ms, p.miss_crit_pct())).collect();
            let c_p50_cap: Vec<(f64, f64)> = pts
                .iter()
                .filter(|p| p.false_lock_30um_pct <= false_lock_cap_pct + DOM_EPS)
                .map(|p| (p.p50_ms, p.miss_crit_pct()))
                .collect();
            let c_p95: Vec<(f64, f64)> =
                pts.iter().map(|p| (p.p95_ms, p.miss_crit_pct())).collect();
            let c_p95_cap: Vec<(f64, f64)> = pts
                .iter()
                .filter(|p| p.false_lock_30um_pct <= false_lock_cap_pct + DOM_EPS)
                .map(|p| (p.p95_ms, p.miss_crit_pct()))
                .collect();
            let c_3d: Vec<(f64, f64, f64)> = pts
                .iter()
                .map(|p| (p.p50_ms, p.miss_crit_pct(), p.false_lock_30um_pct))
                .collect();

            raws.push(RawFam {
                id: fid,
                pts,
                hv_p50: hypervolume_2d_normalized(&c_p50, HV_REF_P50_MS, HV_REF_MISS_CRIT_PCT),
                hv_p50_cap: hypervolume_2d_normalized(
                    &c_p50_cap,
                    HV_REF_P50_MS,
                    HV_REF_MISS_CRIT_PCT,
                ),
                hv_p95: hypervolume_2d_normalized(&c_p95, HV_REF_P95_MS, HV_REF_MISS_CRIT_PCT),
                hv_p95_cap: hypervolume_2d_normalized(
                    &c_p95_cap,
                    HV_REF_P95_MS,
                    HV_REF_MISS_CRIT_PCT,
                ),
                hv_3d: hypervolume_3d_normalized(
                    &c_3d,
                    HV_REF_P50_MS,
                    HV_REF_MISS_CRIT_PCT,
                    HV_REF_FALSE_LOCK_PCT,
                ),
            });
        }

        let stock = raws
            .iter()
            .find(|r| r.id == HybridLadderRung::StockV121.id());
        let ora_pre = raws
            .iter()
            .find(|r| r.id == OraclePreS1Mode::WithPreS1.id());
        let ora_cold = raws.iter().find(|r| r.id == OraclePreS1Mode::NoPreS1.id());

        let (s_p50, s_cap, s_p95, s_3d) = stock.map_or((0.0, 0.0, 0.0, 0.0), |s| {
            (s.hv_p50, s.hv_p50_cap, s.hv_p95, s.hv_3d)
        });
        let (o_p50, o_cap, o_p95, o_3d) = ora_pre.map_or((1.0, 1.0, 1.0, 1.0), |o| {
            (o.hv_p50, o.hv_p50_cap, o.hv_p95, o.hv_3d)
        });
        let oc_p50 = ora_cold.map_or(o_p50, |o| o.hv_p50);

        for rf in raws {
            let first = rf.pts[0];
            let capped_pts: Vec<&ParetoPoint> = rf
                .pts
                .iter()
                .copied()
                .filter(|p| p.false_lock_30um_pct <= false_lock_cap_pct + DOM_EPS)
                .collect();

            let f_p50_cap = {
                let cs: Vec<_> = capped_pts
                    .iter()
                    .map(|p| (p.p50_ms, p.miss_crit_pct()))
                    .collect();
                pareto_front_2d_min(&cs)
                    .into_iter()
                    .map(|i| FrontierMember::from(capped_pts[i]))
                    .collect::<Vec<_>>()
            };
            let f_p50_all = {
                let cs: Vec<_> = rf
                    .pts
                    .iter()
                    .map(|p| (p.p50_ms, p.miss_crit_pct()))
                    .collect();
                pareto_front_2d_min(&cs)
                    .into_iter()
                    .map(|i| FrontierMember::from(rf.pts[i]))
                    .collect::<Vec<_>>()
            };
            let f_p95_cap = {
                let cs: Vec<_> = capped_pts
                    .iter()
                    .map(|p| (p.p95_ms, p.miss_crit_pct()))
                    .collect();
                pareto_front_2d_min(&cs)
                    .into_iter()
                    .map(|i| FrontierMember::from(capped_pts[i]))
                    .collect::<Vec<_>>()
            };
            let f_p95_all = {
                let cs: Vec<_> = rf
                    .pts
                    .iter()
                    .map(|p| (p.p95_ms, p.miss_crit_pct()))
                    .collect();
                pareto_front_2d_min(&cs)
                    .into_iter()
                    .map(|i| FrontierMember::from(rf.pts[i]))
                    .collect::<Vec<_>>()
            };
            let f_3d = {
                let cs: Vec<_> = rf
                    .pts
                    .iter()
                    .map(|p| (p.p50_ms, p.miss_crit_pct(), p.false_lock_30um_pct))
                    .collect();
                pareto_front_3d_min(&cs)
                    .into_iter()
                    .map(|i| FrontierMember::from(rf.pts[i]))
                    .collect::<Vec<_>>()
            };

            let canonical_pt = rf
                .pts
                .iter()
                .copied()
                .find(|p| p.config_name == "canonical")
                .unwrap_or_else(|| {
                    rf.pts
                        .iter()
                        .copied()
                        .min_by(|a, b| (a.alpha - 0.55).abs().total_cmp(&(b.alpha - 0.55).abs()))
                        .expect("non-empty family")
                });

            let tuned_knee = if tune_selection && !first.is_oracle {
                let pool = if !f_p50_cap.is_empty() {
                    &f_p50_cap
                } else {
                    &f_p50_all
                };
                // Maximize single-point dominated 3D box volume inside the reference space.
                pool.iter()
                    .max_by(|a, b| {
                        let va = ((HV_REF_P50_MS - a.p50_ms).max(0.0) / HV_REF_P50_MS)
                            * (a.hit_crit_11_4um_pct / 100.0)
                            * ((HV_REF_FALSE_LOCK_PCT - a.false_lock_30um_pct).max(0.0)
                                / HV_REF_FALSE_LOCK_PCT);
                        let vb = ((HV_REF_P50_MS - b.p50_ms).max(0.0) / HV_REF_P50_MS)
                            * (b.hit_crit_11_4um_pct / 100.0)
                            * ((HV_REF_FALSE_LOCK_PCT - b.false_lock_30um_pct).max(0.0)
                                / HV_REF_FALSE_LOCK_PCT);
                        va.total_cmp(&vb)
                    })
                    .cloned()
            } else {
                None
            };

            out.push(FamilyFrontierSummary {
                family_id: first.family_id.clone(),
                family_label: first.family_label.clone(),
                realism,
                is_oracle: first.is_oracle,
                hv_2d_p50: rf.hv_p50,
                hv_2d_p50_capped: rf.hv_p50_cap,
                hv_2d_p95: rf.hv_p95,
                hv_2d_p95_capped: rf.hv_p95_cap,
                hv_3d: rf.hv_3d,
                pct_gap_closed_p50: pct_gap_closed(rf.hv_p50, s_p50, o_p50),
                pct_gap_closed_p50_no_pre_s1: pct_gap_closed(rf.hv_p50, s_p50, oc_p50),
                pct_gap_closed_p95: pct_gap_closed(rf.hv_p95, s_p95, o_p95),
                pct_gap_closed_3d: pct_gap_closed(rf.hv_3d, s_3d, o_3d),
                pct_gap_closed_p50_capped: pct_gap_closed(rf.hv_p50_cap, s_cap, o_cap),
                front_2d_p50_capped: f_p50_cap,
                front_2d_p50_unconstrained: f_p50_all,
                front_2d_p95_capped: f_p95_cap,
                front_2d_p95_unconstrained: f_p95_all,
                front_3d_unconstrained: f_3d,
                canonical: FrontierMember::from(canonical_pt),
                tuned_knee,
            });
        }
    }
    out
}

/// Builds a combined non-dominated front strictly over either `0.0-mWh` deployable points
/// (`want_pre_s1_motor = false`) or opt-in `SetFocusCtrlMode(0)` pre-S1 points (`true`),
/// guaranteeing pre-S1 motor energy is never mixed into the `0.0-mWh` deployable frontier.
fn partition_fronts(
    points: &[ParetoPoint],
    realism: PlantRealism,
    false_lock_cap_pct: f64,
    want_pre_s1_motor: bool,
) -> (Vec<FrontierMember>, Vec<FrontierMember>) {
    let dep: Vec<&ParetoPoint> = points
        .iter()
        .filter(|p| {
            !p.is_oracle && p.uses_pre_s1_motor == want_pre_s1_motor && p.realism == realism
        })
        .collect();
    let capped: Vec<&ParetoPoint> = dep
        .iter()
        .copied()
        .filter(|p| p.false_lock_30um_pct <= false_lock_cap_pct + DOM_EPS)
        .collect();
    let cs2: Vec<_> = capped
        .iter()
        .map(|p| (p.p50_ms, p.miss_crit_pct()))
        .collect();
    let f2 = pareto_front_2d_min(&cs2)
        .into_iter()
        .map(|i| FrontierMember::from(capped[i]))
        .collect();
    let cs3: Vec<_> = dep
        .iter()
        .map(|p| (p.p50_ms, p.miss_crit_pct(), p.false_lock_30um_pct))
        .collect();
    let f3 = pareto_front_3d_min(&cs3)
        .into_iter()
        .map(|i| FrontierMember::from(dep[i]))
        .collect();
    (f2, f3)
}

fn deployable_fronts(
    points: &[ParetoPoint],
    realism: PlantRealism,
    false_lock_cap_pct: f64,
) -> (Vec<FrontierMember>, Vec<FrontierMember>) {
    partition_fronts(points, realism, false_lock_cap_pct, false)
}

fn pre_s1_fronts(
    points: &[ParetoPoint],
    realism: PlantRealism,
    false_lock_cap_pct: f64,
) -> (Vec<FrontierMember>, Vec<FrontierMember>) {
    partition_fronts(points, realism, false_lock_cap_pct, true)
}

/// Computes deterministic paired trial-level bootstrap (`B = 1,000`) 95% confidence intervals
/// `[point, ci_lo_2.5%, ci_hi_97.5%]` comparing DR `frontier_f5_vision_prior` against
/// Paired `B = 1,000` trial-level bootstrap 95% CIs comparing `F7` and `F5` against each other,
/// `day0_l4_l2_l1`, and `stock_gr4_v121` on the exact same domain-randomized trial draws.
fn compute_paired_bootstrap(
    stock: &[RawTrial],
    day0: &[RawTrial],
    f5: &[RawTrial],
    f7: &[RawTrial],
    seed: u64,
) -> Option<PairedFrontierBootstrap> {
    let n = stock.len();
    if n == 0 || day0.len() != n || f5.len() != n || f7.len() != n {
        return None;
    }
    const B: usize = 1_000;
    let nf = n as f64;
    let point_stats = |xs: &[RawTrial]| -> (f64, f64, f64, f64, f64) {
        let mut l: Vec<f64> = xs.iter().map(|t| t.latency_ms).collect();
        let mut sh: Vec<f64> = xs.iter().map(|t| t.shutter_ms).collect();
        l.sort_by(f64::total_cmp);
        sh.sort_by(f64::total_cmp);
        let hc = 100.0 * (xs.iter().filter(|t| t.hit_crit).count() as f64) / nf;
        let fl = 100.0 * (xs.iter().filter(|t| t.false_lock).count() as f64) / nf;
        (
            quantile_sorted(&l, 0.50),
            quantile_sorted(&l, 0.95),
            quantile_sorted(&sh, 0.50),
            hc,
            fl,
        )
    };
    let ps = point_stats(stock);
    let pd = point_stats(day0);
    let pf = point_stats(f5);
    let p7 = point_stats(f7);

    let mut rng = SimRng::from_seed(seed ^ 0xB007_57AA_6843_F5D0);
    let mut d_p50 = Vec::with_capacity(B);
    let mut d_p95 = Vec::with_capacity(B);
    let mut d_sh = Vec::with_capacity(B);
    let mut d_hc = Vec::with_capacity(B);
    let mut d_fl = Vec::with_capacity(B);
    let mut s_p50 = Vec::with_capacity(B);
    let mut s_hc = Vec::with_capacity(B);
    let mut m_p50 = Vec::with_capacity(B);
    let mut m_p95 = Vec::with_capacity(B);
    let mut m_sh = Vec::with_capacity(B);
    let mut m_hc = Vec::with_capacity(B);
    let mut m_fl = Vec::with_capacity(B);
    let mut d7_p50 = Vec::with_capacity(B);
    let mut d7_p95 = Vec::with_capacity(B);
    let mut d7_sh = Vec::with_capacity(B);
    let mut d7_hc = Vec::with_capacity(B);
    let mut d7_fl = Vec::with_capacity(B);
    let mut s7_p50 = Vec::with_capacity(B);
    let mut s7_hc = Vec::with_capacity(B);
    let mut s7_fl = Vec::with_capacity(B);
    let mut ls = vec![0.0f64; n];
    let mut ld = vec![0.0f64; n];
    let mut lf = vec![0.0f64; n];
    let mut l7 = vec![0.0f64; n];
    let mut shd = vec![0.0f64; n];
    let mut shf = vec![0.0f64; n];
    let mut sh7 = vec![0.0f64; n];

    for _ in 0..B {
        let (mut hc_s, mut hc_d, mut hc_f, mut hc_7) = (0usize, 0usize, 0usize, 0usize);
        let (mut fl_s, mut fl_d, mut fl_f, mut fl_7) = (0usize, 0usize, 0usize, 0usize);
        for j in 0..n {
            let idx = (rng.next_u64() as usize) % n;
            let (ts, td, tf, t7) = (&stock[idx], &day0[idx], &f5[idx], &f7[idx]);
            ls[j] = ts.latency_ms;
            ld[j] = td.latency_ms;
            lf[j] = tf.latency_ms;
            l7[j] = t7.latency_ms;
            shd[j] = td.shutter_ms;
            shf[j] = tf.shutter_ms;
            sh7[j] = t7.shutter_ms;
            hc_s += usize::from(ts.hit_crit);
            hc_d += usize::from(td.hit_crit);
            hc_f += usize::from(tf.hit_crit);
            hc_7 += usize::from(t7.hit_crit);
            fl_s += usize::from(ts.false_lock);
            fl_d += usize::from(td.false_lock);
            fl_f += usize::from(tf.false_lock);
            fl_7 += usize::from(t7.false_lock);
        }
        ls.sort_by(f64::total_cmp);
        ld.sort_by(f64::total_cmp);
        lf.sort_by(f64::total_cmp);
        l7.sort_by(f64::total_cmp);
        shd.sort_by(f64::total_cmp);
        shf.sort_by(f64::total_cmp);
        sh7.sort_by(f64::total_cmp);
        let (ls50, ld50, lf50, l750) = (
            quantile_sorted(&ls, 0.50),
            quantile_sorted(&ld, 0.50),
            quantile_sorted(&lf, 0.50),
            quantile_sorted(&l7, 0.50),
        );
        let (ld95, lf95, l795) = (
            quantile_sorted(&ld, 0.95),
            quantile_sorted(&lf, 0.95),
            quantile_sorted(&l7, 0.95),
        );
        let (sd50, sf50, s750) = (
            quantile_sorted(&shd, 0.50),
            quantile_sorted(&shf, 0.50),
            quantile_sorted(&sh7, 0.50),
        );
        d_p50.push(lf50 - ld50);
        d_p95.push(lf95 - ld95);
        d_sh.push(sf50 - sd50);
        d_hc.push(100.0 * ((hc_f as f64) - (hc_d as f64)) / nf);
        d_fl.push(100.0 * ((fl_f as f64) - (fl_d as f64)) / nf);
        s_p50.push(lf50 - ls50);
        s_hc.push(100.0 * ((hc_f as f64) - (hc_s as f64)) / nf);
        m_p50.push(l750 - lf50);
        m_p95.push(l795 - lf95);
        m_sh.push(s750 - sf50);
        m_hc.push(100.0 * ((hc_7 as f64) - (hc_f as f64)) / nf);
        m_fl.push(100.0 * ((fl_7 as f64) - (fl_f as f64)) / nf);
        d7_p50.push(l750 - ld50);
        d7_p95.push(l795 - ld95);
        d7_sh.push(s750 - sd50);
        d7_hc.push(100.0 * ((hc_7 as f64) - (hc_d as f64)) / nf);
        d7_fl.push(100.0 * ((fl_7 as f64) - (fl_d as f64)) / nf);
        s7_p50.push(l750 - ls50);
        s7_hc.push(100.0 * ((hc_7 as f64) - (hc_s as f64)) / nf);
        s7_fl.push(100.0 * ((fl_7 as f64) - (fl_s as f64)) / nf);
    }
    let ci = |pt: f64, mut v: Vec<f64>| -> [f64; 3] {
        v.sort_by(f64::total_cmp);
        [pt, quantile_sorted(&v, 0.025), quantile_sorted(&v, 0.975)]
    };
    Some(PairedFrontierBootstrap {
        n_trials: n,
        n_resamples: B,
        f5_vs_day0_delta_p50_ms: ci(pf.0 - pd.0, d_p50),
        f5_vs_day0_delta_p95_ms: ci(pf.1 - pd.1, d_p95),
        f5_vs_day0_delta_shutter_p50_ms: ci(pf.2 - pd.2, d_sh),
        f5_vs_day0_delta_hit_crit_pp: ci(pf.3 - pd.3, d_hc),
        f5_vs_day0_delta_false_lock_pp: ci(pf.4 - pd.4, d_fl),
        f5_vs_stock_delta_p50_ms: ci(pf.0 - ps.0, s_p50),
        f5_vs_stock_delta_hit_crit_pp: ci(pf.3 - ps.3, s_hc),
        f7_vs_f5_delta_p50_ms: ci(p7.0 - pf.0, m_p50),
        f7_vs_f5_delta_p95_ms: ci(p7.1 - pf.1, m_p95),
        f7_vs_f5_delta_shutter_p50_ms: ci(p7.2 - pf.2, m_sh),
        f7_vs_f5_delta_hit_crit_pp: ci(p7.3 - pf.3, m_hc),
        f7_vs_f5_delta_false_lock_pp: ci(p7.4 - pf.4, m_fl),
        f7_vs_day0_delta_p50_ms: ci(p7.0 - pd.0, d7_p50),
        f7_vs_day0_delta_p95_ms: ci(p7.1 - pd.1, d7_p95),
        f7_vs_day0_delta_shutter_p50_ms: ci(p7.2 - pd.2, d7_sh),
        f7_vs_day0_delta_hit_crit_pp: ci(p7.3 - pd.3, d7_hc),
        f7_vs_day0_delta_false_lock_pp: ci(p7.4 - pd.4, d7_fl),
        f7_vs_stock_delta_p50_ms: ci(p7.0 - ps.0, s7_p50),
        f7_vs_stock_delta_hit_crit_pp: ci(p7.3 - ps.3, s7_hc),
        f7_vs_stock_delta_false_lock_pp: ci(p7.4 - ps.4, s7_fl),
    })
}

fn build_slice_row(
    slice_id: &str,
    realism: PlantRealism,
    by_fam: &[(&str, &[RawTrial]); 10],
) -> SliceGapRow {
    let sp = |idx: usize| -> ParetoPoint {
        summarize_trials(
            TrialSummaryMeta {
                family_id: by_fam[idx].0,
                family_label: by_fam[idx].0,
                config_name: "canonical",
                alpha: 0.55,
                realism,
                is_oracle: idx >= 8,
                uses_pre_s1_cache: matches!(idx, 2..=7 | 9),
                uses_pre_s1_motor: matches!(idx, 5 | 7),
                // `idx`: 0=Stock, 1=L4, 2=L4+L2 (no L1), 3=L4+L2+L1, 4=F5, 5=F6, 6=F7, 7=F7+PreS1, 8..=9=Oracles.
                // (For the 8-entry M2C prefix, strictly `3..=5` — `L4+L2` and Oracles do NOT use L1.)
                uses_l1_fast_pdaf: matches!(idx, 3..=7),
            },
            by_fam[idx].1,
        )
    };
    let s0 = sp(0);
    let s1 = sp(1);
    let s2 = sp(2);
    let s3 = sp(3);
    let f5 = sp(4);
    let f6 = sp(5);
    let f7 = sp(6);
    let f7p = sp(7);
    let on = sp(8);
    let ow = sp(9);
    let rem_ms = f7.p50_ms - ow.p50_ms;
    let rem_hit = ow.hit_crit_11_4um_pct - f7.hit_crit_11_4um_pct;
    let denom = s0.p50_ms - ow.p50_ms;
    let pct = if denom > 1e-6 {
        100.0 * (s0.p50_ms - s3.p50_ms) / denom
    } else {
        0.0
    };
    let f5_pct = if denom > 1e-6 {
        100.0 * (s0.p50_ms - f5.p50_ms) / denom
    } else {
        0.0
    };
    let f7_pct = if denom > 1e-6 {
        100.0 * (s0.p50_ms - f7.p50_ms) / denom
    } else {
        0.0
    };
    SliceGapRow {
        slice_id: slice_id.to_string(),
        realism,
        n_trials: s0.n_trials,
        stock_p50_ms: s0.p50_ms,
        stock_p95_ms: s0.p95_ms,
        stock_hit_crit_pct: s0.hit_crit_11_4um_pct,
        stock_false_lock_pct: s0.false_lock_30um_pct,
        l4_p50_ms: s1.p50_ms,
        l4_l2_p50_ms: s2.p50_ms,
        day0_best_p50_ms: s3.p50_ms,
        day0_best_p95_ms: s3.p95_ms,
        day0_best_hit_crit_pct: s3.hit_crit_11_4um_pct,
        day0_best_false_lock_pct: s3.false_lock_30um_pct,
        day0_best_median_coc_um: s3.median_coc_um,
        day0_best_mtf50: s3.median_mtf50_ratio,
        frontier_f5_p50_ms: f5.p50_ms,
        frontier_f5_p95_ms: f5.p95_ms,
        frontier_f5_shutter_p50_ms: f5.s1_to_shutter_p50_ms,
        frontier_f5_hit_crit_pct: f5.hit_crit_11_4um_pct,
        frontier_f5_hit_dof_pct: f5.hit_dof_19um_pct,
        frontier_f5_false_lock_pct: f5.false_lock_30um_pct,
        frontier_f5_median_coc_um: f5.median_coc_um,
        frontier_f5_mtf50: f5.median_mtf50_ratio,
        frontier_f5_pct_latency_gap_closed: f5_pct,
        frontier_f6_pres1_p50_ms: f6.p50_ms,
        frontier_f6_pres1_hit_crit_pct: f6.hit_crit_11_4um_pct,
        frontier_f6_pres1_false_lock_pct: f6.false_lock_30um_pct,
        frontier_f6_pres1_extra_mwh: f6.extra_mwh_per_shot,
        frontier_f7_p50_ms: f7.p50_ms,
        frontier_f7_p95_ms: f7.p95_ms,
        frontier_f7_shutter_p50_ms: f7.s1_to_shutter_p50_ms,
        frontier_f7_hit_crit_pct: f7.hit_crit_11_4um_pct,
        frontier_f7_hit_dof_pct: f7.hit_dof_19um_pct,
        frontier_f7_false_lock_pct: f7.false_lock_30um_pct,
        frontier_f7_median_coc_um: f7.median_coc_um,
        frontier_f7_mtf50: f7.median_mtf50_ratio,
        frontier_f7_pct_latency_gap_closed: f7_pct,
        frontier_f7_pres1_p50_ms: f7p.p50_ms,
        frontier_f7_pres1_hit_crit_pct: f7p.hit_crit_11_4um_pct,
        frontier_f7_pres1_false_lock_pct: f7p.false_lock_30um_pct,
        frontier_f7_pres1_extra_mwh: f7p.extra_mwh_per_shot,
        physics_no_pre_s1_p50_ms: on.p50_ms,
        physics_with_pre_s1_p50_ms: ow.p50_ms,
        physics_with_pre_s1_hit_crit_pct: ow.hit_crit_11_4um_pct,
        remaining_p50_gap_ms: rem_ms,
        remaining_hit_crit_gap_pp: rem_hit,
        pct_latency_gap_closed: pct,
    }
}

// =============================================================================
// 14-regime GR IV multi-rate physical benchmark
// =============================================================================

struct RegimeTrialSpec {
    kind: ScenarioKind,
    seed: u64,
    scene: Gr4RegimeScene,
    start_opt: i32,
    start_dir: MotorDir,
    s1_phase_u_ms: f64,
}

fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn generate_gr4_regime_trial(
    spec: &CameraSpec,
    kind: ScenarioKind,
    seed: u64,
    base_seed: u64,
    shooting_aperture_f: f64,
) -> RegimeTrialSpec {
    let tag = (kind as u64)
        .wrapping_add(1)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut rng = SimRng::from_seed(mix64(
        base_seed ^ tag ^ seed.wrapping_mul(0x94d0_49bb_1331_11eb),
    ));
    let af_ap = spec.optics.max_aperture_f;

    // Default central-63% ROI + moderate street framing pan probability (16% of general shots).
    let mut roi_norm = [rng.uniform(0.28, 0.72), rng.uniform(0.28, 0.72)];
    let ev;
    let mut dist_m = rng.uniform(0.85, 12.0);
    let mut vel_m_s = 0.0;
    let mut contrast = rng.uniform(0.42, 0.80);
    let mut hv_ratio = rng.uniform(0.35, 0.65);
    let mut distractor_distance_m = None;
    let mut distractor_tiles = 0usize;
    let mut distractor_contrast_mult = 1.0;
    let mut specular_tiles = 0usize;
    let mut specular_clip_frac = 0.0;
    let mut moire_period_um = None;
    let mut moire_lobe_ratio = 0.0;
    let mut post_gyro = 0.008;
    let mut pre_pan = rng.uniform(0.0, 1.0) < 0.16;

    match kind {
        ScenarioKind::BrightDaylight => {
            ev = rng.uniform(10.0, 14.5);
            dist_m = if rng.uniform(0.0, 1.0) < 0.35 {
                rng.uniform(8.0, 200.0)
            } else {
                rng.uniform(0.70, 8.0)
            };
        }
        ScenarioKind::ShadedOvercast => {
            ev = rng.uniform(5.5, 8.5);
            contrast = rng.uniform(0.35, 0.72);
        }
        ScenarioKind::DimIndoor => {
            ev = rng.uniform(1.0, 3.8);
            dist_m = rng.uniform(0.80, 6.0);
            contrast = rng.uniform(0.30, 0.68);
        }
        ScenarioKind::NightStreetSpeculars => {
            ev = rng.uniform(-3.2, 0.5);
            dist_m = rng.uniform(1.2, 25.0);
            contrast = rng.uniform(0.28, 0.75);
            specular_tiles = rng.int_inclusive(1, 2) as usize;
            specular_clip_frac = rng.uniform(0.40, 0.80);
        }
        ScenarioKind::StrongBacklightFlare => {
            ev = rng.uniform(7.5, 13.0);
            dist_m = rng.uniform(0.9, 6.0);
            contrast = rng.uniform(0.22, 0.48);
            specular_tiles = 2;
            specular_clip_frac = rng.uniform(0.55, 0.92);
        }
        ScenarioKind::MacroInfinityJump => {
            ev = rng.uniform(5.5, 12.5);
            dist_m = if rng.uniform(0.0, 1.0) < 0.5 {
                rng.uniform(0.14, 0.32)
            } else {
                rng.uniform(15.0, 500.0)
            };
            contrast = rng.uniform(0.42, 0.82);
        }
        ScenarioKind::ForegroundBusyBackground => {
            ev = rng.uniform(5.5, 12.0);
            dist_m = rng.uniform(0.85, 1.9);
            contrast = rng.uniform(0.36, 0.65);
            distractor_distance_m = Some(rng.uniform(4.5, 40.0));
            distractor_tiles = rng.int_inclusive(3, 4) as usize;
            distractor_contrast_mult = rng.uniform(1.25, 1.65);
        }
        ScenarioKind::HorizontalBlinds => {
            ev = rng.uniform(5.5, 12.5);
            dist_m = rng.uniform(0.9, 8.0);
            contrast = rng.uniform(0.45, 0.82);
            hv_ratio = rng.uniform(0.02, 0.07);
        }
        ScenarioKind::PeriodicBrickAliasing => {
            ev = rng.uniform(6.0, 12.5);
            dist_m = rng.uniform(1.1, 10.0);
            contrast = rng.uniform(0.48, 0.82);
            moire_period_um = Some(rng.uniform(115.0, 210.0));
            moire_lobe_ratio = rng.uniform(0.48, 0.82);
        }
        ScenarioKind::LowContrastSkinConcrete => {
            ev = rng.uniform(1.5, 7.5);
            dist_m = rng.uniform(0.85, 6.0);
            contrast = rng.uniform(0.15, 0.30);
        }
        ScenarioKind::OffCenterRoi => {
            ev = rng.uniform(4.5, 12.5);
            dist_m = rng.uniform(0.85, 12.0);
            // Strictly outside GR IV's `IMX571_PDAF` rectangle (`87.79% W x 71.22% H = 62.53%`
            // area: `x ∈ [0.0614, 0.9393]`, `y ∈ [0.1446, 0.8568]`) with `>= half_box` (`0.03`)
            // clearance so 0/9 ROI tiles intersect PDAF (true outer-37% CDAF-only regime).
            let dx = f64::from(spec.pdaf.x1_norm - spec.pdaf.x0_norm).max(1.0);
            let dy = f64::from(spec.pdaf.y_last_norm - spec.pdaf.y0_norm).max(1.0);
            let px0 = f64::from(spec.pdaf.x0_norm) * spec.pdaf.width_fraction() / dx;
            let px1 = f64::from(spec.pdaf.x1_norm) * spec.pdaf.width_fraction() / dx;
            let py0 = f64::from(spec.pdaf.y0_norm) * spec.pdaf.height_fraction() / dy;
            let py1 = f64::from(spec.pdaf.y_last_norm) * spec.pdaf.height_fraction() / dy;
            const MARGIN: f64 = 0.031;
            let x_lo_max = px0 - MARGIN;
            let x_hi_min = px1 + MARGIN;
            let y_lo_max = py0 - MARGIN;
            let y_hi_min = py1 + MARGIN;
            let use_lr = x_lo_max > 0.025 && x_hi_min < 0.975 && rng.uniform(0.0, 1.0) < 0.20;
            roi_norm = if use_lr {
                [
                    if rng.uniform(0.0, 1.0) < 0.5 {
                        rng.uniform(0.022, x_lo_max)
                    } else {
                        rng.uniform(x_hi_min, 0.978)
                    },
                    rng.uniform(0.06, 0.94),
                ]
            } else {
                [
                    rng.uniform(0.06, 0.94),
                    if rng.uniform(0.0, 1.0) < 0.5 {
                        rng.uniform(0.030, y_lo_max.max(0.031))
                    } else {
                        rng.uniform(y_hi_min.min(0.969), 0.970)
                    },
                ]
            };
            debug_assert!(
                !roi_has_any_pdaf(spec, gr4_regime_roi_bbox_norm(roi_norm)),
                "OffCenterRoi {roi_norm:?} intersected IMX571_PDAF"
            );
        }
        ScenarioKind::ApproachingWalker => {
            ev = rng.uniform(5.5, 12.5);
            dist_m = rng.uniform(1.7, 3.8);
            vel_m_s = -rng.uniform(0.85, 1.85);
            contrast = rng.uniform(0.42, 0.78);
        }
        ScenarioKind::PanAndGyroShake => {
            ev = rng.uniform(4.0, 11.5);
            dist_m = rng.uniform(1.0, 10.0);
            pre_pan = true;
            post_gyro = rng.uniform(0.018, 0.055);
        }
        ScenarioKind::NearPeakBacklashReversal => {
            ev = rng.uniform(5.0, 12.5);
            dist_m = rng.uniform(0.75, 4.5);
        }
    }

    let (pre_s1_gyro_rad_s, pre_s1_pan_bias_um) = if pre_pan {
        let mag = if kind == ScenarioKind::PanAndGyroShake {
            rng.uniform(0.20, 0.72)
        } else {
            rng.uniform(0.14, 0.45)
        };
        let ang = rng.uniform(0.0, std::f64::consts::TAU);
        let sign = if rng.uniform(0.0, 1.0) < 0.5 {
            1.0
        } else {
            -1.0
        };
        let bias = sign * rng.uniform(110.0, 260.0);
        ([mag * ang.cos(), mag * ang.sin()], bias)
    } else {
        (
            [
                post_gyro * rng.standard_normal(),
                post_gyro * rng.standard_normal(),
            ],
            0.0,
        )
    };

    let subj_pulse = gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS
        + (spec.optics.extension_um(dist_m) / gr_af_core::profiles::ricoh_gr4::UM_PER_STEP).round()
            as i32;
    let (start_opt, start_dir) = match kind {
        ScenarioKind::MacroInfinityJump => {
            if dist_m < 0.5 {
                (
                    gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + rng.int_inclusive(0, 25),
                    MotorDir::Far,
                )
            } else {
                (
                    gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS
                        + rng.int_inclusive(180, 360),
                    MotorDir::Near,
                )
            }
        }
        ScenarioKind::NearPeakBacklashReversal => {
            let delta = rng.int_inclusive(14, 48);
            if rng.uniform(0.0, 1.0) < 0.5 {
                (
                    (subj_pulse + delta).clamp(
                        gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS,
                        gr_af_core::profiles::ricoh_gr4::POS_MAX_STEPS - 16,
                    ),
                    MotorDir::Near, // must reverse Far
                )
            } else {
                (
                    (subj_pulse - delta).clamp(
                        gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS,
                        gr_af_core::profiles::ricoh_gr4::POS_MAX_STEPS - 16,
                    ),
                    MotorDir::Far, // must reverse Near
                )
            }
        }
        _ => {
            let delta = rng.int_inclusive(18, 95);
            let sign = if rng.uniform(0.0, 1.0) < 0.5 { 1 } else { -1 };
            let raw = subj_pulse + sign * delta;
            let clamped = if raw < gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS {
                (subj_pulse + delta).min(gr_af_core::profiles::ricoh_gr4::POS_MAX_STEPS - 16)
            } else {
                raw.clamp(
                    gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS,
                    gr_af_core::profiles::ricoh_gr4::POS_MAX_STEPS - 16,
                )
            };
            let dir = if rng.uniform(0.0, 1.0) < 0.5 {
                MotorDir::Near
            } else {
                MotorDir::Far
            };
            (clamped, dir)
        }
    };

    let idle = idle_lv_mode(ev, af_ap);
    let s1_phase_u_ms = rng.uniform(0.0, idle.period_ms() * 0.9999);

    RegimeTrialSpec {
        kind,
        seed,
        scene: Gr4RegimeScene {
            ev,
            af_aperture_f: af_ap,
            shooting_aperture_f,
            roi_norm,
            subject_distance_m: dist_m,
            subject_radial_vel_m_s: vel_m_s,
            scene_contrast: contrast,
            hv_ratio,
            distractor_distance_m,
            distractor_tiles,
            distractor_contrast_mult,
            specular_tiles,
            specular_clip_frac,
            moire_period_um,
            moire_lobe_ratio,
            post_s1_gyro_rms_rad_s: post_gyro,
            pre_s1_gyro_rad_s,
            pre_s1_pan_bias_um,
            macro_mode: kind == ScenarioKind::MacroInfinityJump,
            subject_hint: synthesize_fallible_core3_regime_prior(
                kind,
                roi_norm,
                dist_m,
                pre_s1_gyro_rad_s,
                mix64(base_seed ^ seed ^ ((kind as u64 + 71).wrapping_mul(0x94d0_49bb_1331_11eb))),
            ),
        },
        start_opt,
        start_dir,
        s1_phase_u_ms,
    }
}

/// Minimum `Q15` detector score (`0.38`) accepted by the non-blocking `0x50ac0100` Core 3 seqlock.
const VISION_SEQLOCK_MIN_SCORE_Q15: u16 = 12_452;

/// Simulates a realistic fallible async Core 3 `PersonHead-Nano` packet over `0x50ac0100` on
/// human/foreground-clutter 14-regime scenarios (22% false negatives, 8% stale `Δframe > 6`,
/// 4% odd-sequence torn reads, 10% background-distractor false positives, ±35% scale scatter, and
/// pan invalidation; carries strictly 2D box + score and zero ground-truth focus pulse).
fn synthesize_fallible_core3_regime_prior(
    kind: ScenarioKind,
    roi_norm: [f64; 2],
    dist_m: f64,
    pre_s1_gyro: [f64; 2],
    seed: u64,
) -> Option<SubjectPrior> {
    let has_person_prob = match kind {
        ScenarioKind::ForegroundBusyBackground | ScenarioKind::ApproachingWalker => 0.78,
        ScenarioKind::OffCenterRoi => 0.55,
        ScenarioKind::BrightDaylight | ScenarioKind::PanAndGyroShake => 0.42,
        ScenarioKind::DimIndoor => 0.30,
        _ => 0.0,
    };
    if has_person_prob <= 0.0 {
        return None;
    }
    let mut r = SimRng::from_seed(seed);
    if r.uniform(0.0, 1.0) > has_person_prob {
        return None;
    }
    let bbox = gr4_regime_roi_bbox_norm(roi_norm);
    let fp_distractor = matches!(
        kind,
        ScenarioKind::ForegroundBusyBackground | ScenarioKind::OffCenterRoi
    ) && r.uniform(0.0, 1.0) < 0.10;
    let is_head = !fp_distractor && r.uniform(0.0, 1.0) < 0.65;
    // GR IV pinhole scale (`f = 18.3 mm`, `H_sensor = 15.7 mm`): `h_norm = H_real * 1.166 / d_m`
    // (`H_head ≈ 0.22 m`, `H_person ≈ 1.65 m`), with large `±35%` pose/crop/subject scatter and
    // random wrong-scale false-positive boxes on `fp_distractor` trials.
    let nom_h = if fp_distractor {
        r.uniform(0.05, 0.55)
    } else if is_head {
        0.256 / dist_m.clamp(0.4, 15.0)
    } else {
        1.92 / dist_m.clamp(0.4, 15.0)
    };
    let h = (nom_h * (1.0 + 0.22 * r.standard_normal()).clamp(0.55, 1.65)).clamp(0.03, 0.72);
    let w = (h * if is_head { 0.78 } else { 0.42 }).clamp(0.025, 0.65);
    let rw = (bbox[2] - bbox[0]).max(0.04);
    let rh = (bbox[3] - bbox[1]).max(0.04);
    // In `sample_gr4_frame_regime`, corner tiles `[0, 2, 6, 8]` carry background distractors while
    // center/cardinal tiles `[1, 3, 4, 5, 7]` carry the true foreground subject: place the 10% FP
    // distractor box on bottom-right corner tile `8` and the true foreground box on center tile `4`.
    let (cx, cy) = if fp_distractor {
        (
            (bbox[0] + 0.84 * rw + 0.02 * r.standard_normal()).clamp(0.04, 0.96),
            (bbox[1] + 0.84 * rh + 0.02 * r.standard_normal()).clamp(0.04, 0.96),
        )
    } else if matches!(kind, ScenarioKind::ForegroundBusyBackground) {
        (
            (bbox[0] + 0.50 * rw + 0.025 * r.standard_normal()).clamp(0.04, 0.96),
            (bbox[1] + 0.50 * rh + 0.025 * r.standard_normal()).clamp(0.04, 0.96),
        )
    } else {
        (
            (roi_norm[0] + 0.10 * rw + 0.025 * r.standard_normal()).clamp(0.04, 0.96),
            (roi_norm[1] + 0.12 * rh + 0.025 * r.standard_normal()).clamp(0.04, 0.96),
        )
    };
    let q16 = |v: f64| (v.clamp(0.0, 1.0) * 65_535.0).round() as u16;
    let score_q15 = (r.uniform(0.42, 0.88) * 32_767.0)
        .round()
        .clamp(1.0, 32_767.0) as u16;
    let age_frames = if r.uniform(0.0, 1.0) < 0.08 {
        8u32
    } else {
        2u32
    };
    let seq = if r.uniform(0.0, 1.0) < 0.04 {
        11u32
    } else {
        12u32
    };
    let mut boxes = [VisionSeqlockBox::ZERO; VISION_SEQLOCK_MAX_BOXES];
    boxes[0] = VisionSeqlockBox {
        x0_q16: q16(cx - 0.5 * w),
        y0_q16: q16(cy - 0.5 * h),
        x1_q16: q16(cx + 0.5 * w),
        y1_q16: q16(cy + 0.5 * h),
        score_q15,
        cls: u8::from(!is_head),
        track_id: 1,
        vx_q15: 0,
        vy_q15: 0,
    };
    let pkt = VisionSeqlockRead {
        seq_before: seq,
        seq_after: seq,
        magic: VISION_SEQLOCK_MAGIC,
        version: VISION_SEQLOCK_VERSION,
        src_frame_id: 100,
        n_boxes: 1,
        flags: 0,
        boxes,
    };
    let fast_pan = pre_s1_gyro[0].hypot(pre_s1_gyro[1]) > ZAF_RING_PAN_INVALIDATE_RAD_S;
    decode_vision_seqlock_prior(
        &[pkt],
        100 + age_frames,
        VISION_SEQLOCK_MIN_SCORE_Q15,
        fast_pan,
        bbox,
    )
    .ok()
}

/// Computes per-trial `AF lock -> S2 shutter exposure start` delay (`ms`): exact byte-verified
/// GR IV `v1.21` mode/SVR/aperture release chain by default, or caller's explicit override.
#[inline]
fn trial_s2_delay_ms(
    plant: &Gr4MultiRatePlant,
    direct_s2_handoff: bool,
    t_s2_ms: f64,
    byte_verified_s2: bool,
) -> f64 {
    if byte_verified_s2 {
        plant
            .s2_shutter_open(direct_s2_handoff, false)
            .total_lock_to_exposure_ms
    } else {
        t_s2_ms
    }
}

#[derive(Clone, Copy)]
struct RegimeEvalMeta {
    base_seed: u64,
    alpha: f64,
    realism: PlantRealism,
    t_s2_ms: f64,
    byte_verified_s2: bool,
}

fn eval_regime_controller_trial(
    ts: &RegimeTrialSpec,
    spec: &CameraSpec,
    optics: &AnalyticDefocusOptics,
    ctrl: &mut dyn FrameAfController,
    meta: RegimeEvalMeta,
) -> RawTrial {
    let key = mix64(
        meta.base_seed ^ ts.seed ^ ((ts.kind as u64 + 17).wrapping_mul(0x517c_c1b7_2722_0a95)),
    );
    let tol = Gr4PlantTolerance::sample(meta.realism, key);
    let mut rng = SimRng::from_seed(key ^ 0xA7F0_6835_0001_BEEF);
    let direct_s2 = ctrl.supports_direct_s2_handoff();
    let uses_pre_motor = ctrl.supports_pre_s1_mode0();
    let (plant, status) = run_gr4_regime_episode(
        ctrl,
        &ts.scene,
        Gr4EpisodeOpts {
            start_optical_pulse: ts.start_opt,
            start_dir: ts.start_dir,
            s1_phase_u_ms: ts.s1_phase_u_ms,
            tol,
            t_s2_capture_overhead_ms: meta.t_s2_ms,
            max_steps: MAX_EPISODE_STEPS,
        },
        &mut rng,
    );
    let true_ext = ts.scene.subject_extension_um_at_ms(spec, plant.time_ms);
    let err_um = (plant.optical_extension_um() - true_ext).abs();
    let shoot_ap = ts.scene.shooting_aperture_f;
    let coc_um = gr4_coc_um(err_um, shoot_ap);
    let mtf50_ratio = optics
        .evaluate_sharpness(&spec.optics, shoot_ap, err_um)
        .mtf50_ratio;
    let locked = status == AfStatus::Locked;
    let s2_ms = trial_s2_delay_ms(&plant, direct_s2, meta.t_s2_ms, meta.byte_verified_s2);
    let duty = plant.pre_s1_duty();
    let duty_clean = if uses_pre_motor {
        duty <= PRE_TRIGGER_MAX_DUTY + 1e-6
    } else {
        plant.extra_pre_s1_mwh == 0.0 && duty == 0.0
    };
    RawTrial {
        latency_ms: plant.time_ms,
        shutter_ms: plant.time_ms + s2_ms,
        locked,
        coc_um,
        hit_crit: locked && coc_um <= GR4_COC_CRIT_UM,
        hit_dof: locked && coc_um <= GR4_COC_DOF_UM,
        false_lock: locked && coc_um > GR4_COC_FALSE_LOCK_UM,
        mtf50_ratio,
        extra_mwh: plant.extra_pre_s1_mwh,
        pre_s1_duty_pct: 100.0 * duty,
        post_s1_mwh: plant.post_s1_mwh,
        pulses: plant.total_pulses,
        reversals: plant.reversals,
        mode_switches: plant.mode_switches,
        frames: plant.frames_read,
        safety_clean: plant.safety().is_clean() && duty_clean,
    }
}

fn eval_regime_ladder_trial(
    ts: &RegimeTrialSpec,
    spec: &CameraSpec,
    optics: &AnalyticDefocusOptics,
    rung: HybridLadderRung,
    meta: RegimeEvalMeta,
) -> RawTrial {
    let mut ctrl = LadderController::from_alpha(rung, meta.alpha);
    eval_regime_controller_trial(ts, spec, optics, &mut ctrl, meta)
}

fn eval_regime_frontier_trial(
    ts: &RegimeTrialSpec,
    spec: &CameraSpec,
    optics: &AnalyticDefocusOptics,
    rung: FrontierRung,
    tune: FrontierTune,
    meta: RegimeEvalMeta,
) -> RawTrial {
    let mut ctrl =
        FrontierController::new(FrontierParams::from_alpha_tuned(rung, meta.alpha, tune));
    eval_regime_controller_trial(ts, spec, optics, &mut ctrl, meta)
}

fn eval_regime_oracle_trial(
    ts: &RegimeTrialSpec,
    spec: &CameraSpec,
    optics: &AnalyticDefocusOptics,
    mode: OraclePreS1Mode,
    meta: RegimeEvalMeta,
) -> RawTrial {
    let key = mix64(
        meta.base_seed ^ ts.seed ^ ((ts.kind as u64 + 17).wrapping_mul(0x517c_c1b7_2722_0a95)),
    );
    let tol = Gr4PlantTolerance::sample(meta.realism, key);
    let mut rng = SimRng::from_seed(key ^ 0x0FAC_1E00_6835_CAFE);
    // Match `sample_gr4_frame_regime`'s exact 3x3 subwindow `IMX571_PDAF` intersection.
    let bbox = gr4_regime_roi_bbox_norm(ts.scene.roi_norm);
    let in_pdaf = roi_has_any_pdaf(spec, bbox);
    let in_tiles = if in_pdaf {
        roi_tile_centers_norm(bbox)
            .iter()
            .filter(|&&[nx, ny]| spec.pdaf.contains_normalized(nx, ny))
            .count() as f64
    } else {
        0.0
    };
    let has_h = ts.scene.hv_ratio >= 0.12;
    let n_eff = if in_tiles > 0.0 && has_h {
        (48.0 * in_tiles) * (2.0 * ts.scene.hv_ratio).clamp(0.2, 1.3)
    } else {
        0.0
    };
    let env = PhysicsOracleEnvelope::from_alpha(meta.alpha);
    let res = env.evaluate(
        &PhysicsOracleInput {
            ev: ts.scene.ev,
            af_aperture_f: ts.scene.af_aperture_f,
            shooting_aperture_f: ts.scene.shooting_aperture_f,
            start_optical_pulse: ts.start_opt,
            start_dir: ts.start_dir,
            true_backlash_pulses: tol.true_backlash_pulses(),
            subject_ext_um_at_s1: ts.scene.subject_extension_um_at_ms(spec, 0.0),
            subject_ext_vel_um_per_ms: ts.scene.subject_ext_vel_um_per_ms(spec),
            n_eff_pdaf_px: n_eff,
            scene_contrast: ts.scene.scene_contrast,
            read_noise_e: gr_af_core::profiles::ricoh_gr4::READ_NOISE_E * tol.read_noise_scale,
            pre_s1_mode: mode,
        },
        &mut rng,
    );
    let mtf50_ratio = optics
        .evaluate_sharpness(
            &spec.optics,
            ts.scene.shooting_aperture_f,
            res.residual_defocus_um,
        )
        .mtf50_ratio;
    let oracle_s2 = if meta.byte_verified_s2 {
        shutter_open_breakdown(
            &gr_af_core::profiles::RICOH_GR4,
            SensorReadoutMode::Sm9Lv60,
            0,
            ts.scene.shooting_aperture_f,
            true,
            false,
        )
        .total_lock_to_exposure_ms
    } else {
        meta.t_s2_ms
    };
    RawTrial {
        latency_ms: res.latency_ms,
        shutter_ms: res.latency_ms + oracle_s2,
        locked: true,
        coc_um: res.coc_um,
        hit_crit: res.hit_crit,
        hit_dof: res.hit_dof,
        false_lock: res.false_lock,
        mtf50_ratio,
        extra_mwh: 0.0,
        pre_s1_duty_pct: 0.0,
        post_s1_mwh: 0.0,
        pulses: (res.final_optical_pulse - ts.start_opt).unsigned_abs(),
        reversals: 0,
        mode_switches: 0,
        frames: 1,
        safety_clean: (gr_af_core::profiles::ricoh_gr4::POS_MIN_STEPS
            ..=gr_af_core::profiles::ricoh_gr4::POS_MAX_STEPS)
            .contains(&res.final_optical_pulse),
    }
}

fn run_regimes_pareto(
    cfg: &ParetoConfig,
    spec: &CameraSpec,
    op_points: &[(String, f64)],
) -> Result<BenchmarkParetoReport, ParetoError> {
    // Exact disjoint 30% train / 20% val / 50% sealed holdout seed partition (overflow-safe).
    let n = cfg.regime_total_seeds;
    let n_train = (((u128::from(n) * 3) / 10) as u64).max(1);
    let n_val_end = (((u128::from(n) * 5) / 10) as u64).max(n_train + 1);
    let split = SeedSplit::new(
        SeedRange::new(0, n_train),
        SeedRange::new(n_train, n_val_end),
        SeedRange::new(n_val_end, n),
    )
    .map_err(|e| ParetoError::SeedSplit(e.to_string()))?;
    let range = match cfg.split {
        ParetoSplit::Train => split.train(),
        ParetoSplit::Val => split.val(),
        ParetoSplit::Holdout => split.locked_holdout(),
    };
    let mut specs = Vec::with_capacity(ScenarioKind::ALL.len() * (range.len() as usize));
    for kind in ScenarioKind::ALL {
        for seed in range.start..range.end {
            specs.push(generate_gr4_regime_trial(
                spec,
                kind,
                seed,
                cfg.base_seed,
                cfg.shooting_aperture_f,
            ));
        }
    }

    let optics = AnalyticDefocusOptics::default();
    let mut points = Vec::new();
    let mut total_safety_violations = 0u32;

    // Preserve canonical per-trial slices for the 14-regime gap-to-physics leaderboard.
    let mut canonical_trials: BTreeMap<(PlantRealism, &'static str), Vec<RawTrial>> =
        BTreeMap::new();
    let canonical_idx = op_points
        .iter()
        .position(|(n, _)| n == "canonical")
        .unwrap_or(op_points.len() / 2);

    let byte_s2 = cfg.uses_byte_verified_s2();
    for realism in [PlantRealism::Nominal, PlantRealism::DomainRandomized] {
        for rung in HybridLadderRung::ALL {
            for (pi, (cname, alpha)) in op_points.iter().enumerate() {
                let eff_alpha = if rung == HybridLadderRung::StockV121 && cname == "canonical" {
                    0.50
                } else {
                    *alpha
                };
                let trials = par_map_indexed(&specs, cfg.threads, |_, ts| {
                    eval_regime_ladder_trial(
                        ts,
                        spec,
                        &optics,
                        rung,
                        RegimeEvalMeta {
                            base_seed: cfg.base_seed,
                            alpha: eff_alpha,
                            realism,
                            t_s2_ms: cfg.t_s2_capture_overhead_ms,
                            byte_verified_s2: byte_s2,
                        },
                    )
                });
                let pt = summarize_trials(
                    TrialSummaryMeta {
                        family_id: rung.id(),
                        family_label: rung.display_name(),
                        config_name: cname,
                        alpha: eff_alpha,
                        realism,
                        is_oracle: false,
                        uses_pre_s1_cache: rung.has_l2(),
                        uses_pre_s1_motor: false,
                        uses_l1_fast_pdaf: rung.has_l1(),
                    },
                    &trials,
                );
                total_safety_violations += pt.safety_violations;
                points.push(pt);
                if pi == canonical_idx {
                    canonical_trials.insert((realism, rung.id()), trials);
                }
            }
        }

        for frung in FrontierRung::ALL {
            for (pi, (cname, alpha)) in op_points.iter().enumerate() {
                let trials = par_map_indexed(&specs, cfg.threads, |_, ts| {
                    eval_regime_frontier_trial(
                        ts,
                        spec,
                        &optics,
                        frung,
                        cfg.frontier_tune,
                        RegimeEvalMeta {
                            base_seed: cfg.base_seed,
                            alpha: *alpha,
                            realism,
                            t_s2_ms: cfg.t_s2_capture_overhead_ms,
                            byte_verified_s2: byte_s2,
                        },
                    )
                });
                let pt = summarize_trials(
                    TrialSummaryMeta {
                        family_id: frung.id(),
                        family_label: frung.short_label(),
                        config_name: cname,
                        alpha: *alpha,
                        realism,
                        is_oracle: false,
                        uses_pre_s1_cache: true,
                        uses_pre_s1_motor: frung.has_f6(),
                        uses_l1_fast_pdaf: true,
                    },
                    &trials,
                );
                total_safety_violations += pt.safety_violations;
                points.push(pt);
                if pi == canonical_idx {
                    canonical_trials.insert((realism, frung.id()), trials);
                }
            }
        }

        for mode in [OraclePreS1Mode::NoPreS1, OraclePreS1Mode::WithPreS1] {
            for (oi, &oa) in PhysicsOracleEnvelope::DEFAULT_ALPHAS.iter().enumerate() {
                let cname = if oi == 6 {
                    "canonical".to_string()
                } else {
                    format!("crb_{oa:.3}")
                };
                let trials = par_map_indexed(&specs, cfg.threads, |_, ts| {
                    eval_regime_oracle_trial(
                        ts,
                        spec,
                        &optics,
                        mode,
                        RegimeEvalMeta {
                            base_seed: cfg.base_seed,
                            alpha: oa,
                            realism,
                            t_s2_ms: cfg.t_s2_capture_overhead_ms,
                            byte_verified_s2: byte_s2,
                        },
                    )
                });
                let pt = summarize_trials(
                    TrialSummaryMeta {
                        family_id: mode.id(),
                        family_label: mode.display_name(),
                        config_name: &cname,
                        alpha: oa,
                        realism,
                        is_oracle: true,
                        uses_pre_s1_cache: mode == OraclePreS1Mode::WithPreS1,
                        uses_pre_s1_motor: false,
                        uses_l1_fast_pdaf: false,
                    },
                    &trials,
                );
                total_safety_violations += pt.safety_violations;
                points.push(pt);
                if oi == 6 {
                    canonical_trials.insert((realism, mode.id()), trials);
                }
            }
        }
    }

    let mut regime_leaderboard = Vec::new();
    let per_reg = range.len() as usize;
    for realism in [PlantRealism::Nominal, PlantRealism::DomainRandomized] {
        let mut rows = Vec::with_capacity(ScenarioKind::ALL.len());
        let ids: [&str; 10] = [
            HybridLadderRung::StockV121.id(),
            HybridLadderRung::L4SkipCaf.id(),
            HybridLadderRung::L4L2PreS1.id(),
            HybridLadderRung::L4L2L1FastVerify.id(),
            FrontierRung::F5VisionPrior.id(),
            FrontierRung::F6PreS1Mode0.id(),
            FrontierRung::F7RawPyramid.id(),
            FrontierRung::F7PreS1Mode0.id(),
            OraclePreS1Mode::NoPreS1.id(),
            OraclePreS1Mode::WithPreS1.id(),
        ];
        for (ri, kind) in ScenarioKind::ALL.iter().enumerate() {
            let s = ri * per_reg;
            let e = s + per_reg;
            let slices: [(&str, &[RawTrial]); 10] = std::array::from_fn(|fi| {
                let v = &canonical_trials[&(realism, ids[fi])][s..e];
                (ids[fi], v)
            });
            rows.push(build_slice_row(kind.label(), realism, &slices));
        }
        // Sort descending by remaining latency gap so highest-ROI M2C headroom regimes lead.
        rows.sort_by(|a, b| b.remaining_p50_gap_ms.total_cmp(&a.remaining_p50_gap_ms));
        regime_leaderboard.extend(rows);
    }

    let families = build_family_summaries(&points, cfg.false_lock_cap_pct, cfg.tune_selection);
    let (dep2_nom, dep3_nom) =
        deployable_fronts(&points, PlantRealism::Nominal, cfg.false_lock_cap_pct);
    let (dep2_rnd, dep3_rnd) = deployable_fronts(
        &points,
        PlantRealism::DomainRandomized,
        cfg.false_lock_cap_pct,
    );

    let (pre2_nom, pre3_nom) =
        pre_s1_fronts(&points, PlantRealism::Nominal, cfg.false_lock_cap_pct);
    let (pre2_rnd, pre3_rnd) = pre_s1_fronts(
        &points,
        PlantRealism::DomainRandomized,
        cfg.false_lock_cap_pct,
    );
    let paired_bootstrap_dr = compute_paired_bootstrap(
        &canonical_trials[&(
            PlantRealism::DomainRandomized,
            HybridLadderRung::StockV121.id(),
        )],
        &canonical_trials[&(
            PlantRealism::DomainRandomized,
            HybridLadderRung::L4L2L1FastVerify.id(),
        )],
        &canonical_trials[&(
            PlantRealism::DomainRandomized,
            FrontierRung::F5VisionPrior.id(),
        )],
        &canonical_trials[&(
            PlantRealism::DomainRandomized,
            FrontierRung::F7RawPyramid.id(),
        )],
        cfg.base_seed ^ 0x14,
    );

    Ok(BenchmarkParetoReport {
        benchmark_id: "regimes_14".to_string(),
        split: cfg.split,
        n_scenes_or_regimes: ScenarioKind::ALL.len(),
        trials_per_point: specs.len(),
        points,
        families,
        deployable_front_p50_capped_nominal: dep2_nom,
        deployable_front_p50_capped_randomized: dep2_rnd,
        deployable_front_3d_nominal: dep3_nom,
        deployable_front_3d_randomized: dep3_rnd,
        pre_s1_front_p50_capped_nominal: pre2_nom,
        pre_s1_front_p50_capped_randomized: pre2_rnd,
        pre_s1_front_3d_nominal: pre3_nom,
        pre_s1_front_3d_randomized: pre3_rnd,
        paired_bootstrap_dr,
        regime_leaderboard,
        ev_leaderboard: Vec::new(),
        total_safety_violations,
    })
}

// =============================================================================
// 150 real RGB-D 2D forward-optics GR IV multi-rate benchmark
// =============================================================================

struct Rgbd2dTrialSetup {
    scene_idx: usize,
    ev_idx: usize,
    ev: f64,
    trial_seed: u64,
    start_opt: i32,
    start_dir: MotorDir,
    s1_phase_u_ms: f64,
    pre_s1_gyro: [f64; 2],
    pre_s1_pan_bias_um: f64,
    post_s1_gyro_rms: f64,
    has_pdaf: bool,
    pdaf_n_eff_px: f64,
    est_contrast: f64,
}

fn build_rgbd_setups(
    scenes: &[PreparedRgbdScene],
    spec: &CameraSpec,
    cal: &SensorNoiseCalibration,
    ev_ladder: &[f64],
    base_seed: u64,
) -> Vec<Rgbd2dTrialSetup> {
    let af_ap = spec.optics.max_aperture_f;
    // Low-noise EV +12 reference exposure strictly to measure each scene's noiseless in-focus
    // horizontal-vs-vertical gradient fraction (`horizontal_dominant` attenuates horizontal PDAF).
    let ref_exp =
        cal.exposure_for_max_exp_s(spec, 12.0, af_ap, ReadNoiseMode::OpticalBlack, 0.016_675);
    let mut out = Vec::with_capacity(scenes.len() * ev_ladder.len());
    for (si, sc) in scenes.iter().enumerate() {
        let bbox = sc.roi_bbox_norm;
        let in_tiles = roi_tile_centers_norm(bbox)
            .iter()
            .filter(|&&[nx, ny]| spec.pdaf.contains_normalized(nx, ny))
            .count();
        let has_pdaf = in_tiles > 0;
        let is_horiz_dom = sc.regime_tags.iter().any(|t| t == "horizontal_dominant");
        let focus_rel =
            (sc.subject_z_um / gr_af_core::profiles::ricoh_gr4::UM_PER_STEP).round() as i32;
        let g = sc.renderer.patch().geom();
        let in_focus = sc.renderer.frame_at_pulse(focus_rel);
        let (_, tile_hv) = compute_cdaf_2d(&in_focus.full, g, &ref_exp, 1);
        let mean_hv = tile_hv.iter().sum::<f64>() / (tile_hv.len() as f64);
        let pdaf_n_eff_px = if !has_pdaf || mean_hv < 0.04 {
            0.0
        } else {
            let hv_scale = if is_horiz_dom {
                (2.0 * mean_hv).clamp(0.08, 1.0)
            } else {
                (2.0 * mean_hv).clamp(0.15, 1.2)
            };
            (48.0 * (in_tiles as f64)) * hv_scale
        };
        let is_low_c = sc.regime_tags.iter().any(|t| t == "low_contrast");
        let est_contrast = if is_low_c { 0.22 } else { 0.48 };

        for (ei, &ev) in ev_ladder.iter().enumerate() {
            let tseed = rgbd_trial_seed(base_seed, CameraModel::Kb636, &sc.id, ei);
            let mut rng = SimRng::from_seed(tseed);
            // 70% moderate street defocus (60..490 um = 8..67p), 30% wide cold-start (0..900 um).
            let init_um = if rng.uniform(0.0, 1.0) < 0.70 {
                let mag = rng.uniform(60.0, 490.0);
                let sign = if rng.uniform(0.0, 1.0) < 0.5 {
                    -1.0
                } else {
                    1.0
                };
                let cand = sc.subject_z_um + sign * mag;
                if cand < 0.0 {
                    sc.subject_z_um + mag
                } else {
                    cand
                }
            } else {
                rng.uniform(0.0, spec.optics.extension_um(0.38))
            };
            let rel_p = (init_um / gr_af_core::profiles::ricoh_gr4::UM_PER_STEP).round() as i32;
            let start_opt = (gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + rel_p).clamp(
                gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS,
                gr_af_core::profiles::ricoh_gr4::POS_MAX_STEPS - 16,
            );
            let start_dir = if rng.uniform(0.0, 1.0) < 0.5 {
                MotorDir::Near
            } else {
                MotorDir::Far
            };
            let idle = idle_lv_mode(ev, af_ap);
            let s1_phase_u_ms = rng.uniform(0.0, idle.period_ms() * 0.9999);
            let post_gyro = 0.006;
            // 16% handheld street framing pan before S1 (tests L2 gyro invalidation on 2D scenes).
            let (pre_s1_gyro, pre_s1_pan_bias_um) = if rng.uniform(0.0, 1.0) < 0.16 {
                let mag = rng.uniform(0.15, 0.48);
                let ang = rng.uniform(0.0, std::f64::consts::TAU);
                let sign = if rng.uniform(0.0, 1.0) < 0.5 {
                    1.0
                } else {
                    -1.0
                };
                (
                    [mag * ang.cos(), mag * ang.sin()],
                    sign * rng.uniform(110.0, 240.0),
                )
            } else {
                (
                    [
                        post_gyro * rng.standard_normal(),
                        post_gyro * rng.standard_normal(),
                    ],
                    0.0,
                )
            };
            out.push(Rgbd2dTrialSetup {
                scene_idx: si,
                ev_idx: ei,
                ev,
                trial_seed: tseed,
                start_opt,
                start_dir,
                s1_phase_u_ms,
                pre_s1_gyro,
                pre_s1_pan_bias_um,
                post_s1_gyro_rms: post_gyro,
                has_pdaf,
                pdaf_n_eff_px,
                est_contrast,
            });
        }
    }
    out
}

#[derive(Clone, Copy)]
struct Rgbd2dEvalCtx<'a> {
    spec: &'a CameraSpec,
    cal: &'a SensorNoiseCalibration,
    cfg: &'a ParetoConfig,
    realism: PlantRealism,
}

fn eval_rgbd_2d_trial(
    ectx: Rgbd2dEvalCtx<'_>,
    setup: &Rgbd2dTrialSetup,
    scene: &PreparedRgbdScene,
    mtf_scene: &PreparedRgbdScene,
    scratch: &mut ReadoutScratch,
    controller: &mut dyn FrameAfController,
) -> RawTrial {
    let Rgbd2dEvalCtx {
        spec,
        cal,
        cfg,
        realism,
    } = ectx;
    let tol = Gr4PlantTolerance::sample(realism, setup.trial_seed);
    let mut rng = SimRng::from_seed(setup.trial_seed ^ 0x2D68_35AF_BEEF_1234);
    let af_ap = spec.optics.max_aperture_f;
    let l1 = controller.supports_l1_fast_pdaf();
    let direct_s2 = controller.supports_direct_s2_handoff();
    let uses_pre_motor = controller.supports_pre_s1_mode0();
    let stack_cap = controller
        .phase_strip_stack_cap()
        .clamp(1, PHASE_WAVE_RING_SLOTS as u8);
    let use_raw = controller.uses_phase_raw_strips();
    let mut zaf_ring = ZafWave2dRing::with_raw_strips(use_raw);

    let mut plant = Gr4MultiRatePlant::new_engaged(Gr4PlantInit {
        start_optical_pulse: setup.start_opt,
        start_dir: setup.start_dir,
        ev: setup.ev,
        af_aperture_f: af_ap,
        shooting_aperture_f: cfg.shooting_aperture_f,
        s1_phase_u_ms: setup.s1_phase_u_ms,
        tol,
        l1_unlocked: l1,
    });
    let mut ctx = FrameControllerContext::for_profile(
        &gr_af_core::profiles::RICOH_GR4,
        cfg.shooting_aperture_f,
        cfg.t_s2_capture_overhead_ms,
    );
    ctx.af_aperture_f = af_ap;
    ctx.l1_fast_pdaf_unlocked = l1;
    controller.reset(&ctx);

    // Non-blocking `0x50ac0100` Core 3 seqlock read (`0.0 ms` post-S1 wait, 5-mode fallback:
    // fast camera pan prior to S1 invalidates any stale Core 3 detection; zero ground truth).
    // Strictly gated to `uses_core3_subject_prior()` (`F5`/`F6`) so `Stock`, `Day-0`, and `F1..F4`
    // baselines remain completely unmutated (`subject_hint: None`).
    let uses_vision = controller.uses_core3_subject_prior();
    let pre_pan_fast =
        setup.pre_s1_gyro[0].hypot(setup.pre_s1_gyro[1]) > ZAF_RING_PAN_INVALIDATE_RAD_S;
    let scene_prior_pre = if !uses_vision || pre_pan_fast {
        None
    } else {
        scene.subject_hint
    };
    let scene_prior_post = if uses_vision {
        scene.subject_hint
    } else {
        None
    };

    struct RgbdFrameReq {
        mode: gr_af_core::SensorModeRequest,
        coadd: u8,
        is_pre: bool,
        t_mid_ms: f64,
        delivery_ms: f64,
        true_blur_um: f64,
        obs_blur_um: f64,
        vel_pps: f64,
    }

    let sample_at = |pl: &Gr4MultiRatePlant,
                     freq: RgbdFrameReq,
                     ring: Option<&mut ZafWave2dRing>,
                     sc_buf: &mut ReadoutScratch,
                     r: &mut SimRng|
     -> gr_af_core::AfFrameObs {
        let (nom_exp, true_exp) =
            gr4_mode_exposures(cal, spec, setup.ev, af_ap, cfg.noise_mode, freq.mode, tol);
        let rel_pulse = pl.optical_pulse() - gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS;
        let frame = render_gr4_frame_2d(&scene.renderer, rel_pulse, freq.true_blur_um);
        let raw_lr_buf = if use_raw && ring.is_some() {
            render_gr4_pdaf_strips_2d(&scene.renderer, rel_pulse, freq.true_blur_um, pl)
        } else {
            None
        };
        // Preserve pre-S1 pan gyro & parallax bias when an in-flight LV frame's exposure midpoint
        // preceded S1 (`t_mid_ms < 0`, e.g. `WaitFrames { discard_inflight: false }`).
        let in_pre_pan = freq.is_pre || freq.t_mid_ms < 0.0;
        let gyro = if in_pre_pan {
            setup.pre_s1_gyro
        } else {
            [
                setup.post_s1_gyro_rms * r.standard_normal(),
                setup.post_s1_gyro_rms * r.standard_normal(),
            ]
        };
        let exp_ms = f64::from(nom_exp.exposure_us) * 1e-3;
        let age_ms = if freq.is_pre {
            (freq.delivery_ms - freq.t_mid_ms).max(0.5 * exp_ms)
        } else {
            0.5 * exp_ms * f64::from(freq.coadd.max(1))
        };
        let rd_params = Gr4Readout2dParams {
            geom: &cfg.geom,
            nominal_exposure: &nom_exp,
            true_exposure: &true_exp,
            roi_bbox_norm: scene.roi_bbox_norm,
            mode: freq.mode,
            timestamp_ms: freq.delivery_ms,
            coadded_frames: freq.coadd,
            corr_mode: cfg.corr_mode,
            gyro_rad_s: gyro,
            is_pre_s1_cached: freq.is_pre,
            frame_age_ms: age_ms,
            in_motion_blur_um: freq.obs_blur_um,
            lens_velocity_pps: freq.vel_pps,
            pan_parallax_bias_um: if in_pre_pan {
                setup.pre_s1_pan_bias_um
            } else {
                0.0
            },
            subject_hint: if in_pre_pan {
                scene_prior_pre
            } else {
                scene_prior_post
            },
            raw_pdaf_lr: raw_lr_buf
                .as_ref()
                .map(|(l, rr)| (l.as_slice(), rr.as_slice())),
        };
        if let Some(rg) = ring {
            sample_gr4_frame_2d_with_ring(&frame, pl, &rd_params, sc_buf, Some(rg), stack_cap, r)
        } else {
            sample_gr4_frame_2d(&frame, pl, &rd_params, sc_buf, r)
        }
    };

    let idle = plant.idle_lv_mode();
    let t_lv = idle.period_ms();
    let idle_exp_ms =
        exposure_time_s(&gr_af_core::profiles::RICOH_GR4, setup.ev, af_ap, idle) * 1e3;

    let on_s1_cache = if stack_cap > 1 && uses_pre_motor {
        let lead_ms = plant.s1_phase_u_ms() + (6.0 * t_lv).min(120.0);
        // Feed consecutive steady-framing idle `SM=9` deliveries spanning
        // `>= PRE_TRIGGER_MIN_STABLE_MS` (`100 ms`) with strictly causal integration-to-delivery
        // `frame_age_ms = 0.5 * idle_exp_ms` (`is_pre = false`, zero future time-to-S1 leak).
        let svr_slots = u32::from(idle.svr.saturating_add(1).min(8)).max(1);
        let n_stable = 6u32.div_ceil(svr_slots).max(1);
        let mut pre_cmd_opt = None;
        for back in (0..n_stable).rev() {
            let deliv = lead_ms + f64::from(back) * t_lv;
            let mut lead_obs = sample_at(
                &plant,
                RgbdFrameReq {
                    mode: idle,
                    coadd: 1,
                    is_pre: false,
                    t_mid_ms: -(deliv + 0.5 * idle_exp_ms),
                    delivery_ms: -deliv,
                    true_blur_um: 0.0,
                    obs_blur_um: 0.0,
                    vel_pps: 0.0,
                },
                Some(&mut zaf_ring),
                scratch,
                &mut rng,
            );
            lead_obs.obs.timestamp_ms = -deliv;
            lead_obs.frame_age_ms = 0.5 * idle_exp_ms;
            pre_cmd_opt = controller.observe_pre_s1(&lead_obs);
            if pre_cmd_opt.is_some() {
                break;
            }
        }
        if let Some(pre_cmd) = pre_cmd_opt {
            let mut rem_lead = lead_ms;
            let mut total_moved = 0u32;
            let mut total_elapsed = 0.0f64;
            let mut n_legs = 1u32;
            if let Some(via) = pre_cmd.via_pulse {
                let r1 = plant.apply_pre_s1_move_at(
                    rem_lead,
                    PRE_TRIGGER_DUTY_WINDOW_MS,
                    via,
                    pre_cmd.max_pps,
                );
                total_moved += r1.motor_pulses_moved;
                total_elapsed += r1.elapsed_ms;
                n_legs = 2;
                rem_lead = (rem_lead
                    - (gr_af_core::profiles::ricoh_gr4::MIN_COMPUTE_MS + r1.elapsed_ms))
                    .max(0.0);
            }
            let r2 = plant.apply_pre_s1_move_at(
                rem_lead,
                PRE_TRIGGER_DUTY_WINDOW_MS,
                pre_cmd.target_pulse,
                pre_cmd.max_pps,
            );
            total_moved += r2.motor_pulses_moved;
            total_elapsed += r2.elapsed_ms;
            if total_moved > 0 {
                zaf_ring.clear();
                let rem_before_s1 = lead_ms
                    - (f64::from(n_legs) * gr_af_core::profiles::ricoh_gr4::MIN_COMPUTE_MS
                        + total_elapsed);
                if rem_before_s1 >= t_lv {
                    let raw_completed = (rem_before_s1 / t_lv).floor() as u32;
                    let last_u = (rem_before_s1 - f64::from(raw_completed) * t_lv).max(0.0);
                    let completed_after = raw_completed.clamp(1, 3);
                    let mut latest = None;
                    for back in (0..completed_after).rev() {
                        let slot_u = last_u + f64::from(back) * t_lv;
                        let mut f = sample_at(
                            &plant,
                            RgbdFrameReq {
                                mode: idle,
                                coadd: 1,
                                is_pre: true,
                                t_mid_ms: -(slot_u + 0.5 * idle_exp_ms),
                                delivery_ms: -slot_u,
                                true_blur_um: 0.0,
                                obs_blur_um: 0.0,
                                vel_pps: 0.0,
                            },
                            Some(&mut zaf_ring),
                            scratch,
                            &mut rng,
                        );
                        f.frame_age_ms = slot_u + 0.5 * idle_exp_ms;
                        latest = Some(f);
                    }
                    latest
                } else {
                    None
                }
            } else {
                let mut f = sample_at(
                    &plant,
                    RgbdFrameReq {
                        mode: idle,
                        coadd: 1,
                        is_pre: true,
                        t_mid_ms: -plant.pre_s1_frame_age_ms(),
                        delivery_ms: -plant.s1_phase_u_ms(),
                        true_blur_um: 0.0,
                        obs_blur_um: 0.0,
                        vel_pps: 0.0,
                    },
                    Some(&mut zaf_ring),
                    scratch,
                    &mut rng,
                );
                f.frame_age_ms = plant.pre_s1_frame_age_ms();
                Some(f)
            }
        } else {
            let mut f = sample_at(
                &plant,
                RgbdFrameReq {
                    mode: idle,
                    coadd: 1,
                    is_pre: true,
                    t_mid_ms: -plant.pre_s1_frame_age_ms(),
                    delivery_ms: -plant.s1_phase_u_ms(),
                    true_blur_um: 0.0,
                    obs_blur_um: 0.0,
                    vel_pps: 0.0,
                },
                Some(&mut zaf_ring),
                scratch,
                &mut rng,
            );
            f.frame_age_ms = plant.pre_s1_frame_age_ms();
            Some(f)
        }
    } else {
        let n_pre = gr4_pre_s1_stationary_ring_slots(
            idle,
            plant.s1_phase_u_ms(),
            setup.pre_s1_gyro[0].hypot(setup.pre_s1_gyro[1]),
            stack_cap,
        );
        if n_pre > 1 {
            let mut pre_rng = SimRng::from_seed(rng.next_u64() ^ 0x5A41_4632_4452_4E47);
            for back in (1..n_pre).rev() {
                let slot_u = plant.s1_phase_u_ms() + f64::from(back) * t_lv;
                let mut slot_obs = sample_at(
                    &plant,
                    RgbdFrameReq {
                        mode: idle,
                        coadd: 1,
                        is_pre: false,
                        t_mid_ms: -(slot_u + 0.5 * idle_exp_ms),
                        delivery_ms: -slot_u,
                        true_blur_um: 0.0,
                        obs_blur_um: 0.0,
                        vel_pps: 0.0,
                    },
                    Some(&mut zaf_ring),
                    scratch,
                    &mut pre_rng,
                );
                slot_obs.frame_age_ms = 0.5 * idle_exp_ms;
                let _ = controller.observe_pre_s1(&slot_obs);
            }
        }
        let mut pre_obs = sample_at(
            &plant,
            RgbdFrameReq {
                mode: idle,
                coadd: 1,
                is_pre: true,
                t_mid_ms: -plant.pre_s1_frame_age_ms(),
                delivery_ms: -plant.s1_phase_u_ms(),
                true_blur_um: 0.0,
                obs_blur_um: 0.0,
                vel_pps: 0.0,
            },
            if stack_cap > 1 || use_raw {
                Some(&mut zaf_ring)
            } else {
                None
            },
            scratch,
            &mut rng,
        );
        pre_obs.frame_age_ms = plant.pre_s1_frame_age_ms();
        let mut obs_pre_live = pre_obs.clone();
        obs_pre_live.is_pre_s1_cached = false;
        let live_age_ms = 0.5 * idle_exp_ms;
        obs_pre_live.frame_age_ms = live_age_ms;
        let u_ms = plant.s1_phase_u_ms();
        if let Some(ref mut zp) = obs_pre_live.zaf_profile {
            zp.effective_age_ms = (zp.effective_age_ms - (u_ms as f32)).max(live_age_ms as f32);
        }
        if let Some(ref mut zr) = obs_pre_live.zaf_raw {
            let sub_q2 = (u_ms * 4.0).round().clamp(0.0, 65_535.0) as u16;
            let min_q2 = (live_age_ms * 4.0).round().clamp(0.0, 65_535.0) as u16;
            zr.effective_age_q2 = zr.effective_age_q2.saturating_sub(sub_q2).max(min_q2);
        }
        if let Some(pre_cmd) = controller.observe_pre_s1(&obs_pre_live) {
            let rec = plant.apply_pre_s1_move(pre_cmd.target_pulse, pre_cmd.max_pps);
            if rec.motor_pulses_moved > 0 {
                zaf_ring.clear();
                let rem_before_s1 = plant.s1_phase_u_ms()
                    - (gr_af_core::profiles::ricoh_gr4::MIN_COMPUTE_MS + rec.elapsed_ms);
                if rem_before_s1 >= t_lv {
                    let post_u = (rem_before_s1 - t_lv).max(0.0);
                    let mut f = sample_at(
                        &plant,
                        RgbdFrameReq {
                            mode: idle,
                            coadd: 1,
                            is_pre: true,
                            t_mid_ms: -(post_u + 0.5 * idle_exp_ms),
                            delivery_ms: -post_u,
                            true_blur_um: 0.0,
                            obs_blur_um: 0.0,
                            vel_pps: 0.0,
                        },
                        None,
                        scratch,
                        &mut rng,
                    );
                    f.frame_age_ms = post_u + 0.5 * idle_exp_ms;
                    Some(f)
                } else {
                    None
                }
            } else {
                Some(pre_obs)
            }
        } else {
            Some(pre_obs)
        }
    };

    let mut cmd = controller.on_s1(on_s1_cache.as_ref());
    let mut final_status = AfStatus::Failed;
    for _ in 0..MAX_EPISODE_STEPS {
        let pulses_before = plant.total_pulses;
        let tr = plant.execute(cmd);
        if plant.total_pulses != pulses_before {
            zaf_ring.clear();
        }
        if let Some(st) = tr.finished {
            final_status = st;
            break;
        }
        let active = plant.active_mode();
        let fobs = sample_at(
            &plant,
            RgbdFrameReq {
                mode: active,
                coadd: tr.coadd_frames,
                is_pre: false,
                t_mid_ms: tr.integration_mid_ms,
                delivery_ms: plant.time_ms,
                true_blur_um: tr.in_motion_blur_um,
                obs_blur_um: tr.obs_in_motion_blur_um,
                vel_pps: tr.lens_velocity_pps,
            },
            if stack_cap > 1 || use_raw {
                Some(&mut zaf_ring)
            } else {
                None
            },
            scratch,
            &mut rng,
        );
        cmd = controller.step(&fobs);
    }

    let final_rel = plant.optical_pulse() - gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS;
    let err_um = (plant.optical_extension_um() - scene.subject_z_um).abs();
    let coc_um = gr4_coc_um(err_um, cfg.shooting_aperture_f);
    let mtf50_ratio = mtf_scene.mtf50_ratio_at_pulse(final_rel, coc_um);
    let locked = final_status == AfStatus::Locked;
    let s2_ms = trial_s2_delay_ms(
        &plant,
        direct_s2,
        cfg.t_s2_capture_overhead_ms,
        cfg.uses_byte_verified_s2(),
    );
    let duty = plant.pre_s1_duty();
    let duty_clean = if uses_pre_motor {
        duty <= PRE_TRIGGER_MAX_DUTY + 1e-6
    } else {
        plant.extra_pre_s1_mwh == 0.0 && duty == 0.0
    };

    RawTrial {
        latency_ms: plant.time_ms,
        shutter_ms: plant.time_ms + s2_ms,
        locked,
        coc_um,
        hit_crit: locked && coc_um <= GR4_COC_CRIT_UM,
        hit_dof: locked && coc_um <= GR4_COC_DOF_UM,
        false_lock: locked && coc_um > GR4_COC_FALSE_LOCK_UM,
        mtf50_ratio,
        extra_mwh: plant.extra_pre_s1_mwh,
        pre_s1_duty_pct: 100.0 * duty,
        post_s1_mwh: plant.post_s1_mwh,
        pulses: plant.total_pulses,
        reversals: plant.reversals,
        mode_switches: plant.mode_switches,
        frames: plant.frames_read,
        safety_clean: plant.safety().is_clean() && duty_clean,
    }
}

fn eval_rgbd_2d_oracle(
    setup: &Rgbd2dTrialSetup,
    scene: &PreparedRgbdScene,
    mtf_scene: &PreparedRgbdScene,
    ectx: Rgbd2dEvalCtx<'_>,
    mode: OraclePreS1Mode,
    alpha: f64,
) -> RawTrial {
    let Rgbd2dEvalCtx {
        spec, cfg, realism, ..
    } = ectx;
    let tol = Gr4PlantTolerance::sample(realism, setup.trial_seed);
    let mut rng = SimRng::from_seed(setup.trial_seed ^ 0x2D0F_AC1E_6835_CAFE);
    let n_eff = setup.pdaf_n_eff_px;
    let env = PhysicsOracleEnvelope::from_alpha(alpha);
    let res = env.evaluate(
        &PhysicsOracleInput {
            ev: setup.ev,
            af_aperture_f: spec.optics.max_aperture_f,
            shooting_aperture_f: cfg.shooting_aperture_f,
            start_optical_pulse: setup.start_opt,
            start_dir: setup.start_dir,
            true_backlash_pulses: tol.true_backlash_pulses(),
            subject_ext_um_at_s1: scene.subject_z_um,
            subject_ext_vel_um_per_ms: 0.0,
            n_eff_pdaf_px: n_eff,
            scene_contrast: setup.est_contrast,
            read_noise_e: gr_af_core::profiles::ricoh_gr4::READ_NOISE_E * tol.read_noise_scale,
            pre_s1_mode: mode,
        },
        &mut rng,
    );
    let final_rel = res.final_optical_pulse - gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS;
    let mtf50_ratio = mtf_scene.mtf50_ratio_at_pulse(final_rel, res.coc_um);
    let oracle_s2 = if cfg.uses_byte_verified_s2() {
        shutter_open_breakdown(
            &gr_af_core::profiles::RICOH_GR4,
            SensorReadoutMode::Sm9Lv60,
            0,
            cfg.shooting_aperture_f,
            true,
            false,
        )
        .total_lock_to_exposure_ms
    } else {
        cfg.t_s2_capture_overhead_ms
    };
    RawTrial {
        latency_ms: res.latency_ms,
        shutter_ms: res.latency_ms + oracle_s2,
        locked: true,
        coc_um: res.coc_um,
        hit_crit: res.hit_crit,
        hit_dof: res.hit_dof,
        false_lock: res.false_lock,
        mtf50_ratio,
        extra_mwh: 0.0,
        pre_s1_duty_pct: 0.0,
        post_s1_mwh: 0.0,
        pulses: (res.final_optical_pulse - setup.start_opt).unsigned_abs(),
        reversals: 0,
        mode_switches: 0,
        frames: 1,
        safety_clean: (gr_af_core::profiles::ricoh_gr4::POS_MIN_STEPS
            ..=gr_af_core::profiles::ricoh_gr4::POS_MAX_STEPS)
            .contains(&res.final_optical_pulse),
    }
}

/// Runs the real shipped INT8 `PersonHead-Nano` (`GRPHQ7` v1) detector on every split scene's raw
/// `RGB8` image and passes its output through a wire-true `0x50ac0100` [`VisionSeqlockRead`] packet
/// and [`decode_vision_seqlock_prior`] (strictly pixel-only; zero ground-truth labels ever!).
fn attach_real_core3_vision_priors(
    cfg: &ParetoConfig,
    manifest: &DataManifest,
    scenes: &mut [PreparedRgbdScene],
) -> Result<(Option<String>, usize), ParetoError> {
    let detector = PersonHeadDetector::load_q7(&cfg.vision_weights_path)?;
    let sha = detector.weights_sha256().to_string();
    let entries: Vec<_> = manifest.rgbd_in_split(cfg.split.dataset_split()).collect();
    assert_eq!(
        entries.len(),
        scenes.len(),
        "RGB-D split entry count ({}) must match prepared scene count ({})",
        entries.len(),
        scenes.len()
    );
    let rois: Vec<[f64; 4]> = scenes.iter().map(|s| s.roi_bbox_norm).collect();
    let priors: Vec<Result<Option<SubjectPrior>, ParetoError>> =
        par_map_indexed(&entries, cfg.threads, |idx, entry| {
            let img_path = cfg.data_dir.join(&entry.image_path);
            let rgb = load_png_rgb8(&entry.id, &img_path, entry.width, entry.height)
                .map_err(RgbdEvalError::from)?;
            let dec = detector.detect_rgb8(
                &entry.id,
                &rgb,
                entry.width as usize,
                entry.height as usize,
            )?;
            let dets = dec.detections();
            let n = dets.len().min(VISION_SEQLOCK_MAX_BOXES);
            if n == 0 {
                return Ok(None);
            }
            let mut boxes = [VisionSeqlockBox::ZERO; VISION_SEQLOCK_MAX_BOXES];
            for (bi, d) in dets.iter().take(n).enumerate() {
                boxes[bi] = VisionSeqlockBox {
                    x0_q16: d.x0_q16,
                    y0_q16: d.y0_q16,
                    x1_q16: d.x1_q16,
                    y1_q16: d.y1_q16,
                    score_q15: d.score_q16 >> 1,
                    cls: u8::from(d.class != SubjectClass::Head),
                    track_id: (bi + 1) as u8,
                    vx_q15: 0,
                    vy_q15: 0,
                };
            }
            // Async Core 3 publishes at ~32 Hz (`Δframe = 2` frames @ 60p, `0.0 ms` post-S1 wait).
            let pkt = VisionSeqlockRead {
                seq_before: 2,
                seq_after: 2,
                magic: VISION_SEQLOCK_MAGIC,
                version: VISION_SEQLOCK_VERSION,
                src_frame_id: 100,
                n_boxes: n as u32,
                flags: 0,
                boxes,
            };
            Ok(decode_vision_seqlock_prior(
                &[pkt],
                102,
                VISION_SEQLOCK_MIN_SCORE_Q15,
                false,
                rois[idx],
            )
            .ok())
        });
    let mut detected = 0usize;
    for (sc, pr_res) in scenes.iter_mut().zip(priors) {
        let pr = pr_res?;
        if pr.is_some() {
            detected += 1;
        }
        sc.subject_hint = pr;
    }
    Ok((Some(sha), detected))
}

fn run_rgbd_2d_pareto(
    cfg: &ParetoConfig,
    spec: &CameraSpec,
    manifest: &DataManifest,
    cal: &SensorNoiseCalibration,
    op_points: &[(String, f64)],
) -> Result<(BenchmarkParetoReport, Option<String>, usize), ParetoError> {
    let patches = load_split_patches(
        &cfg.data_dir,
        manifest,
        cfg.split.dataset_split(),
        cfg.geom,
        cfg.threads,
    )?;
    // Always prepare 2D AF optics at GR IV's open-aperture AF f/2.8 and exact 7.320 um/p scale;
    // when stopped down (`--aperture > 2.8`), evaluate final capture MTF50 on a separate lazy
    // capture-aperture renderer so `mtf50_ratio` matches the stopped-down `coc_um`.
    let af_ap = spec.optics.max_aperture_f;
    let mut scenes = par_map_indexed(&patches, cfg.threads, |_, p| {
        PreparedRgbdScene::new_with_um_per_pulse(
            p,
            spec,
            af_ap,
            gr_af_core::profiles::ricoh_gr4::UM_PER_STEP,
        )
    });
    let (vision_sha, vision_detected) =
        attach_real_core3_vision_priors(cfg, manifest, &mut scenes)?;
    let stopped_mtf_scenes = if (cfg.shooting_aperture_f - af_ap).abs() > 1e-6 {
        Some(par_map_indexed(&patches, cfg.threads, |_, p| {
            PreparedRgbdScene::new_with_um_per_pulse(
                p,
                spec,
                cfg.shooting_aperture_f,
                gr_af_core::profiles::ricoh_gr4::UM_PER_STEP,
            )
        }))
    } else {
        None
    };
    let mtf_scenes = stopped_mtf_scenes.as_deref().unwrap_or(&scenes);
    let setups = build_rgbd_setups(&scenes, spec, cal, &cfg.ev_ladder, cfg.base_seed);

    let mut points = Vec::new();
    let mut total_safety_violations = 0u32;
    let mut canonical_trials: BTreeMap<(PlantRealism, &'static str), Vec<RawTrial>> =
        BTreeMap::new();
    let canonical_idx = op_points
        .iter()
        .position(|(n, _)| n == "canonical")
        .unwrap_or(op_points.len() / 2);

    for realism in [PlantRealism::Nominal, PlantRealism::DomainRandomized] {
        for rung in HybridLadderRung::ALL {
            for (pi, (cname, alpha)) in op_points.iter().enumerate() {
                let eff_alpha = if rung == HybridLadderRung::StockV121 && cname == "canonical" {
                    0.50
                } else {
                    *alpha
                };
                let trials = par_map_indexed(&setups, cfg.threads, |_, st| {
                    let mut scratch = ReadoutScratch::default();
                    let mut ctrl = LadderController::from_alpha(rung, eff_alpha);
                    eval_rgbd_2d_trial(
                        Rgbd2dEvalCtx {
                            spec,
                            cal,
                            cfg,
                            realism,
                        },
                        st,
                        &scenes[st.scene_idx],
                        &mtf_scenes[st.scene_idx],
                        &mut scratch,
                        &mut ctrl,
                    )
                });
                let pt = summarize_trials(
                    TrialSummaryMeta {
                        family_id: rung.id(),
                        family_label: rung.display_name(),
                        config_name: cname,
                        alpha: eff_alpha,
                        realism,
                        is_oracle: false,
                        uses_pre_s1_cache: rung.has_l2(),
                        uses_pre_s1_motor: false,
                        uses_l1_fast_pdaf: rung.has_l1(),
                    },
                    &trials,
                );
                total_safety_violations += pt.safety_violations;
                points.push(pt);
                if pi == canonical_idx {
                    canonical_trials.insert((realism, rung.id()), trials);
                }
            }
        }

        for frung in FrontierRung::ALL {
            for (pi, (cname, alpha)) in op_points.iter().enumerate() {
                let trials = par_map_indexed(&setups, cfg.threads, |_, st| {
                    let mut scratch = ReadoutScratch::default();
                    let mut ctrl = FrontierController::new(FrontierParams::from_alpha_tuned(
                        frung,
                        *alpha,
                        cfg.frontier_tune,
                    ));
                    eval_rgbd_2d_trial(
                        Rgbd2dEvalCtx {
                            spec,
                            cal,
                            cfg,
                            realism,
                        },
                        st,
                        &scenes[st.scene_idx],
                        &mtf_scenes[st.scene_idx],
                        &mut scratch,
                        &mut ctrl,
                    )
                });
                let pt = summarize_trials(
                    TrialSummaryMeta {
                        family_id: frung.id(),
                        family_label: frung.short_label(),
                        config_name: cname,
                        alpha: *alpha,
                        realism,
                        is_oracle: false,
                        uses_pre_s1_cache: true,
                        uses_pre_s1_motor: frung.has_f6(),
                        uses_l1_fast_pdaf: true,
                    },
                    &trials,
                );
                total_safety_violations += pt.safety_violations;
                points.push(pt);
                if pi == canonical_idx {
                    canonical_trials.insert((realism, frung.id()), trials);
                }
            }
        }

        for mode in [OraclePreS1Mode::NoPreS1, OraclePreS1Mode::WithPreS1] {
            for (oi, &oa) in PhysicsOracleEnvelope::DEFAULT_ALPHAS.iter().enumerate() {
                let cname = if oi == 6 {
                    "canonical".to_string()
                } else {
                    format!("crb_{oa:.3}")
                };
                let trials = par_map_indexed(&setups, cfg.threads, |_, st| {
                    eval_rgbd_2d_oracle(
                        st,
                        &scenes[st.scene_idx],
                        &mtf_scenes[st.scene_idx],
                        Rgbd2dEvalCtx {
                            spec,
                            cal,
                            cfg,
                            realism,
                        },
                        mode,
                        oa,
                    )
                });
                let pt = summarize_trials(
                    TrialSummaryMeta {
                        family_id: mode.id(),
                        family_label: mode.display_name(),
                        config_name: &cname,
                        alpha: oa,
                        realism,
                        is_oracle: true,
                        uses_pre_s1_cache: mode == OraclePreS1Mode::WithPreS1,
                        uses_pre_s1_motor: false,
                        uses_l1_fast_pdaf: false,
                    },
                    &trials,
                );
                total_safety_violations += pt.safety_violations;
                points.push(pt);
                if oi == 6 {
                    canonical_trials.insert((realism, mode.id()), trials);
                }
            }
        }
    }

    let ids: [&str; 10] = [
        HybridLadderRung::StockV121.id(),
        HybridLadderRung::L4SkipCaf.id(),
        HybridLadderRung::L4L2PreS1.id(),
        HybridLadderRung::L4L2L1FastVerify.id(),
        FrontierRung::F5VisionPrior.id(),
        FrontierRung::F6PreS1Mode0.id(),
        FrontierRung::F7RawPyramid.id(),
        FrontierRung::F7PreS1Mode0.id(),
        OraclePreS1Mode::NoPreS1.id(),
        OraclePreS1Mode::WithPreS1.id(),
    ];

    // Per-RGB-D-regime-tag gap-to-physics leaderboard + per-EV breakdown.
    let mut regime_leaderboard = Vec::new();
    let mut ev_leaderboard = Vec::new();
    for realism in [PlantRealism::Nominal, PlantRealism::DomainRandomized] {
        let mut tag_rows = Vec::new();
        for tag in &manifest.required_rgbd_regime_tags {
            let idxs: Vec<usize> = setups
                .iter()
                .enumerate()
                .filter(|(_, st)| scenes[st.scene_idx].regime_tags.iter().any(|t| t == tag))
                .map(|(i, _)| i)
                .collect();
            if idxs.is_empty() {
                continue;
            }
            let bufs: [Vec<RawTrial>; 10] = std::array::from_fn(|fi| {
                let src = &canonical_trials[&(realism, ids[fi])];
                idxs.iter().map(|&i| src[i]).collect()
            });
            let slices: [(&str, &[RawTrial]); 10] =
                std::array::from_fn(|fi| (ids[fi], bufs[fi].as_slice()));
            tag_rows.push(build_slice_row(tag, realism, &slices));
        }
        // Also add explicit outer_37_no_pdaf vs central_63_pdaf geometric split rows.
        for (label, want_pdaf) in [("outer_37_no_pdaf", false), ("central_63_pdaf", true)] {
            let idxs: Vec<usize> = setups
                .iter()
                .enumerate()
                .filter(|(_, st)| st.has_pdaf == want_pdaf)
                .map(|(i, _)| i)
                .collect();
            if !idxs.is_empty() {
                let bufs: [Vec<RawTrial>; 10] = std::array::from_fn(|fi| {
                    let src = &canonical_trials[&(realism, ids[fi])];
                    idxs.iter().map(|&i| src[i]).collect()
                });
                let slices: [(&str, &[RawTrial]); 10] =
                    std::array::from_fn(|fi| (ids[fi], bufs[fi].as_slice()));
                tag_rows.push(build_slice_row(label, realism, &slices));
            }
        }
        tag_rows.sort_by(|a, b| b.remaining_p50_gap_ms.total_cmp(&a.remaining_p50_gap_ms));
        regime_leaderboard.extend(tag_rows);

        for (ei, &ev) in cfg.ev_ladder.iter().enumerate() {
            let idxs: Vec<usize> = setups
                .iter()
                .enumerate()
                .filter(|(_, st)| st.ev_idx == ei)
                .map(|(i, _)| i)
                .collect();
            if idxs.is_empty() {
                continue;
            }
            let bufs: [Vec<RawTrial>; 10] = std::array::from_fn(|fi| {
                let src = &canonical_trials[&(realism, ids[fi])];
                idxs.iter().map(|&i| src[i]).collect()
            });
            let slices: [(&str, &[RawTrial]); 10] =
                std::array::from_fn(|fi| (ids[fi], bufs[fi].as_slice()));
            ev_leaderboard.push(build_slice_row(&format!("EV{ev:+.0}"), realism, &slices));
        }
    }

    let families = build_family_summaries(&points, cfg.false_lock_cap_pct, cfg.tune_selection);
    let (dep2_nom, dep3_nom) =
        deployable_fronts(&points, PlantRealism::Nominal, cfg.false_lock_cap_pct);
    let (dep2_rnd, dep3_rnd) = deployable_fronts(
        &points,
        PlantRealism::DomainRandomized,
        cfg.false_lock_cap_pct,
    );
    let (pre2_nom, pre3_nom) =
        pre_s1_fronts(&points, PlantRealism::Nominal, cfg.false_lock_cap_pct);
    let (pre2_rnd, pre3_rnd) = pre_s1_fronts(
        &points,
        PlantRealism::DomainRandomized,
        cfg.false_lock_cap_pct,
    );
    let paired_bootstrap_dr = compute_paired_bootstrap(
        &canonical_trials[&(
            PlantRealism::DomainRandomized,
            HybridLadderRung::StockV121.id(),
        )],
        &canonical_trials[&(
            PlantRealism::DomainRandomized,
            HybridLadderRung::L4L2L1FastVerify.id(),
        )],
        &canonical_trials[&(
            PlantRealism::DomainRandomized,
            FrontierRung::F5VisionPrior.id(),
        )],
        &canonical_trials[&(
            PlantRealism::DomainRandomized,
            FrontierRung::F7RawPyramid.id(),
        )],
        cfg.base_seed ^ 0x2D,
    );

    Ok((
        BenchmarkParetoReport {
            benchmark_id: "rgbd_2d".to_string(),
            split: cfg.split,
            n_scenes_or_regimes: scenes.len(),
            trials_per_point: setups.len(),
            points,
            families,
            deployable_front_p50_capped_nominal: dep2_nom,
            deployable_front_p50_capped_randomized: dep2_rnd,
            deployable_front_3d_nominal: dep3_nom,
            deployable_front_3d_randomized: dep3_rnd,
            pre_s1_front_p50_capped_nominal: pre2_nom,
            pre_s1_front_p50_capped_randomized: pre2_rnd,
            pre_s1_front_3d_nominal: pre3_nom,
            pre_s1_front_3d_randomized: pre3_rnd,
            paired_bootstrap_dr,
            regime_leaderboard,
            ev_leaderboard,
            total_safety_violations,
        },
        vision_sha,
        vision_detected,
    ))
}

/// Evaluates the headline `67p` (`0.7 m -> ∞`, `f/2.8`) calibration anchor across `EV +12..−2`.
fn compute_headline_67p_anchor(
    spec: &CameraSpec,
    base_seed: u64,
    tune: FrontierTune,
) -> Vec<Headline67pRow> {
    let start_opt = gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 67;
    let af_ap = spec.optics.max_aperture_f;
    let n = 33u64;
    let mut rows = Vec::with_capacity(GR4_V121_REF_STOCK_67P_MS.len());

    for &(ev, ref_ms) in &GR4_V121_REF_STOCK_67P_MS {
        let contrast = if ev <= -1.5 { 0.68 } else { 0.55 };
        let scene = Gr4RegimeScene {
            ev,
            af_aperture_f: af_ap,
            shooting_aperture_f: 2.8,
            roi_norm: [0.5, 0.5],
            subject_distance_m: 5_000.0,
            subject_radial_vel_m_s: 0.0,
            scene_contrast: contrast,
            hv_ratio: 0.5,
            distractor_distance_m: None,
            distractor_tiles: 0,
            distractor_contrast_mult: 1.0,
            specular_tiles: 0,
            specular_clip_frac: 0.0,
            moire_period_um: None,
            moire_lobe_ratio: 0.0,
            post_s1_gyro_rms_rad_s: 0.004,
            pre_s1_gyro_rad_s: [0.003, -0.002],
            pre_s1_pan_bias_um: 0.0,
            macro_mode: false,
            subject_hint: None,
        };
        let mean_u = 0.5 * idle_lv_mode(ev, af_ap).period_ms();
        let rung_p50 = |rung: HybridLadderRung| -> f64 {
            let mut ts = Vec::with_capacity(n as usize);
            for i in 0..n {
                let mut ctrl = LadderController::canonical(rung);
                let mut rng = SimRng::from_seed(mix64(
                    base_seed ^ i.wrapping_mul(131) ^ (ev as i64 + 32) as u64,
                ));
                let (p, _) = run_gr4_regime_episode(
                    &mut ctrl,
                    &scene,
                    Gr4EpisodeOpts {
                        start_optical_pulse: start_opt,
                        start_dir: MotorDir::Far,
                        s1_phase_u_ms: mean_u,
                        tol: Gr4PlantTolerance::nominal(),
                        t_s2_capture_overhead_ms: 0.0,
                        max_steps: MAX_EPISODE_STEPS,
                    },
                    &mut rng,
                );
                ts.push(p.time_ms);
            }
            ts.sort_by(f64::total_cmp);
            ts[ts.len() / 2]
        };
        let ora_p50 = |pm: OraclePreS1Mode| -> f64 {
            let env = PhysicsOracleEnvelope::from_alpha(0.75);
            let mut ts = Vec::with_capacity(n as usize);
            for i in 0..n {
                let mut rng = SimRng::from_seed(mix64(base_seed ^ 0x0FAC ^ i));
                let r = env.evaluate(
                    &PhysicsOracleInput {
                        ev,
                        af_aperture_f: af_ap,
                        shooting_aperture_f: 2.8,
                        start_optical_pulse: start_opt,
                        start_dir: MotorDir::Far,
                        true_backlash_pulses: 10,
                        subject_ext_um_at_s1: 0.0,
                        subject_ext_vel_um_per_ms: 0.0,
                        n_eff_pdaf_px: 432.0,
                        scene_contrast: contrast,
                        read_noise_e: gr_af_core::profiles::ricoh_gr4::READ_NOISE_E,
                        pre_s1_mode: pm,
                    },
                    &mut rng,
                );
                ts.push(r.latency_ms);
            }
            ts.sort_by(f64::total_cmp);
            ts[ts.len() / 2]
        };

        let s_ms = rung_p50(HybridLadderRung::StockV121);
        let frontier_p50 = |frung: FrontierRung| -> (f64, f64) {
            let mut ts = Vec::with_capacity(n as usize);
            let mut shs = Vec::with_capacity(n as usize);
            for i in 0..n {
                let mut ctrl =
                    FrontierController::new(FrontierParams::from_alpha_tuned(frung, 0.55, tune));
                let direct = ctrl.supports_direct_s2_handoff();
                let mut rng = SimRng::from_seed(mix64(
                    base_seed ^ i.wrapping_mul(131) ^ (ev as i64 + 32) as u64,
                ));
                let (p, _) = run_gr4_regime_episode(
                    &mut ctrl,
                    &scene,
                    Gr4EpisodeOpts {
                        start_optical_pulse: start_opt,
                        start_dir: MotorDir::Far,
                        s1_phase_u_ms: mean_u,
                        tol: Gr4PlantTolerance::nominal(),
                        t_s2_capture_overhead_ms: DEFAULT_T_S2_CAPTURE_OVERHEAD_MS,
                        max_steps: MAX_EPISODE_STEPS,
                    },
                    &mut rng,
                );
                let s2 = p.s2_shutter_open(direct, false).total_lock_to_exposure_ms;
                ts.push(p.time_ms);
                shs.push(p.time_ms + s2);
            }
            ts.sort_by(f64::total_cmp);
            shs.sort_by(f64::total_cmp);
            (ts[ts.len() / 2], shs[shs.len() / 2])
        };
        let stock_shutter_p50 = {
            let mut shs = Vec::with_capacity(n as usize);
            for i in 0..n {
                let mut ctrl = LadderController::canonical(HybridLadderRung::StockV121);
                let mut rng = SimRng::from_seed(mix64(
                    base_seed ^ i.wrapping_mul(131) ^ (ev as i64 + 32) as u64,
                ));
                let (p, _) = run_gr4_regime_episode(
                    &mut ctrl,
                    &scene,
                    Gr4EpisodeOpts {
                        start_optical_pulse: start_opt,
                        start_dir: MotorDir::Far,
                        s1_phase_u_ms: mean_u,
                        tol: Gr4PlantTolerance::nominal(),
                        t_s2_capture_overhead_ms: 0.0,
                        max_steps: MAX_EPISODE_STEPS,
                    },
                    &mut rng,
                );
                shs.push(p.time_ms + p.s2_shutter_open(false, false).total_lock_to_exposure_ms);
            }
            shs.sort_by(f64::total_cmp);
            shs[shs.len() / 2]
        };
        let (f5_ms, f5_sh_ms) = frontier_p50(FrontierRung::F5VisionPrior);
        let (f6_ms, _) = frontier_p50(FrontierRung::F6PreS1Mode0);
        let (f7_ms, f7_sh_ms) = frontier_p50(FrontierRung::F7RawPyramid);
        let (f7p_ms, _) = frontier_p50(FrontierRung::F7PreS1Mode0);
        rows.push(Headline67pRow {
            ev,
            ref_stock_ms: ref_ms,
            sim_stock_p50_ms: s_ms,
            stock_delta_ms: s_ms - ref_ms,
            sim_l4_p50_ms: rung_p50(HybridLadderRung::L4SkipCaf),
            sim_l4_l2_p50_ms: rung_p50(HybridLadderRung::L4L2PreS1),
            sim_l4_l2_l1_p50_ms: rung_p50(HybridLadderRung::L4L2L1FastVerify),
            sim_frontier_f5_p50_ms: f5_ms,
            sim_frontier_f6_pres1_p50_ms: f6_ms,
            sim_frontier_f7_p50_ms: f7_ms,
            sim_frontier_f7_pres1_p50_ms: f7p_ms,
            sim_stock_shutter_p50_ms: stock_shutter_p50,
            sim_frontier_f5_shutter_p50_ms: f5_sh_ms,
            sim_frontier_f7_shutter_p50_ms: f7_sh_ms,
            physics_no_pre_s1_p50_ms: ora_p50(OraclePreS1Mode::NoPreS1),
            physics_with_pre_s1_p50_ms: ora_p50(OraclePreS1Mode::WithPreS1),
        });
    }
    rows
}

struct TrainRgbdTuneCtx<'a> {
    scenes: &'a [PreparedRgbdScene],
    mtf_scenes: &'a [PreparedRgbdScene],
    setups: &'a [Rgbd2dTrialSetup],
    cal: &'a SensorNoiseCalibration,
}

/// Multi-objective Pareto hypervolume optimizer over [`FrontierTune`], strictly restricted to
/// `--split train` (zero `val` or `holdout` access). Maximizes joint domain-randomized `F5`
/// hypervolume `HV(p50) + 0.45*HV(p95) + 0.45*HV(p50, FL<=cap) + 0.35*HV(3D)` while requiring
/// zero firmware safety violations.
fn optimize_frontier_tune_on_train(
    cfg: &ParetoConfig,
    spec: &CameraSpec,
    rgbd_ctx: Option<TrainRgbdTuneCtx<'_>>,
) -> Result<FrontierTuneReport, ParetoError> {
    assert_eq!(
        cfg.split,
        ParetoSplit::Train,
        "optimize_frontier_tune_on_train must only execute on ParetoSplit::Train"
    );
    let n = cfg.regime_total_seeds;
    let n_train = (((u128::from(n) * 3) / 10) as u64).max(1);
    let mut reg_specs = Vec::new();
    if matches!(
        cfg.benchmark,
        ParetoBenchmark::Regimes | ParetoBenchmark::Both
    ) {
        for kind in ScenarioKind::ALL {
            for seed in 0..n_train {
                reg_specs.push(generate_gr4_regime_trial(
                    spec,
                    kind,
                    seed,
                    cfg.base_seed,
                    cfg.shooting_aperture_f,
                ));
            }
        }
    }
    let optics = AnalyticDefocusOptics::default();
    let byte_s2 = cfg.uses_byte_verified_s2();
    let score_tune = |tune: FrontierTune| -> (f64, Option<f64>, Option<f64>) {
        let mut obj = 0.0f64;
        let mut wsum = 0.0f64;
        let mut reg_hv = None;
        let mut rgbd_hv = None;
        let mut safe_ok = true;

        let hv_bundle = |pts: &[ParetoPoint]| -> (f64, f64, bool) {
            let ok = pts.iter().all(|p| p.safety_violations == 0);
            let c50: Vec<_> = pts.iter().map(|p| (p.p50_ms, p.miss_crit_pct())).collect();
            let c50c: Vec<_> = pts
                .iter()
                .filter(|p| p.false_lock_30um_pct <= cfg.false_lock_cap_pct + DOM_EPS)
                .map(|p| (p.p50_ms, p.miss_crit_pct()))
                .collect();
            let c95: Vec<_> = pts.iter().map(|p| (p.p95_ms, p.miss_crit_pct())).collect();
            let c3: Vec<_> = pts
                .iter()
                .map(|p| (p.p50_ms, p.miss_crit_pct(), p.false_lock_30um_pct))
                .collect();
            let h50 = hypervolume_2d_normalized(&c50, HV_REF_P50_MS, HV_REF_MISS_CRIT_PCT);
            let h50c = hypervolume_2d_normalized(&c50c, HV_REF_P50_MS, HV_REF_MISS_CRIT_PCT);
            let h95 = hypervolume_2d_normalized(&c95, HV_REF_P95_MS, HV_REF_MISS_CRIT_PCT);
            let h3 = hypervolume_3d_normalized(
                &c3,
                HV_REF_P50_MS,
                HV_REF_MISS_CRIT_PCT,
                HV_REF_FALSE_LOCK_PCT,
            );
            // Penalize canonical false-lock above cap smoothly so `FL<=1%` dominates on regimes
            // and `FL<=4%` dominates on 2D RGB-D without collapsing speed.
            let can_fl = pts
                .iter()
                .find(|p| p.config_name == "canonical")
                .map_or(0.0, |p| p.false_lock_30um_pct);
            let fl_pen = 0.008 * (can_fl - cfg.false_lock_cap_pct).max(0.0);
            (
                h50,
                (h50 + 0.45 * h95 + 0.45 * h50c + 0.35 * h3) / 2.25 - fl_pen,
                ok,
            )
        };

        if !reg_specs.is_empty() {
            let mut pts = Vec::with_capacity(FROZEN_PRESETS.len());
            for &(cname, alpha) in &FROZEN_PRESETS {
                let trials = par_map_indexed(&reg_specs, cfg.threads, |_, ts| {
                    eval_regime_frontier_trial(
                        ts,
                        spec,
                        &optics,
                        FrontierRung::F7RawPyramid,
                        tune,
                        RegimeEvalMeta {
                            base_seed: cfg.base_seed,
                            alpha,
                            realism: PlantRealism::DomainRandomized,
                            t_s2_ms: cfg.t_s2_capture_overhead_ms,
                            byte_verified_s2: byte_s2,
                        },
                    )
                });
                pts.push(summarize_trials(
                    TrialSummaryMeta {
                        family_id: FrontierRung::F7RawPyramid.id(),
                        family_label: FrontierRung::F7RawPyramid.short_label(),
                        config_name: cname,
                        alpha,
                        realism: PlantRealism::DomainRandomized,
                        is_oracle: false,
                        uses_pre_s1_cache: true,
                        uses_pre_s1_motor: false,
                        uses_l1_fast_pdaf: true,
                    },
                    &trials,
                ));
            }
            let (h50, bscore, ok) = hv_bundle(&pts);
            reg_hv = Some(h50);
            safe_ok &= ok;
            obj += 1.0 * bscore;
            wsum += 1.0;
        }

        if let Some(ref rc) = rgbd_ctx {
            let (scenes, mtf_scenes, setups, cal) = (rc.scenes, rc.mtf_scenes, rc.setups, rc.cal);
            let mut pts = Vec::with_capacity(FROZEN_PRESETS.len());
            for &(cname, alpha) in &FROZEN_PRESETS {
                let trials = par_map_indexed(setups, cfg.threads, |_, st| {
                    let mut scratch = ReadoutScratch::default();
                    let mut ctrl = FrontierController::new(FrontierParams::from_alpha_tuned(
                        FrontierRung::F7RawPyramid,
                        alpha,
                        tune,
                    ));
                    eval_rgbd_2d_trial(
                        Rgbd2dEvalCtx {
                            spec,
                            cal,
                            cfg,
                            realism: PlantRealism::DomainRandomized,
                        },
                        st,
                        &scenes[st.scene_idx],
                        &mtf_scenes[st.scene_idx],
                        &mut scratch,
                        &mut ctrl,
                    )
                });
                pts.push(summarize_trials(
                    TrialSummaryMeta {
                        family_id: FrontierRung::F7RawPyramid.id(),
                        family_label: FrontierRung::F7RawPyramid.short_label(),
                        config_name: cname,
                        alpha,
                        realism: PlantRealism::DomainRandomized,
                        is_oracle: false,
                        uses_pre_s1_cache: true,
                        uses_pre_s1_motor: false,
                        uses_l1_fast_pdaf: true,
                    },
                    &trials,
                ));
            }
            let (h50, bscore, ok) = hv_bundle(&pts);
            rgbd_hv = Some(h50);
            safe_ok &= ok;
            obj += 1.35 * bscore;
            wsum += 1.35;
        }
        let final_obj = if safe_ok && wsum > 0.0 {
            obj / wsum
        } else {
            -1.0
        };
        (final_obj, reg_hv, rgbd_hv)
    };

    let init = cfg.frontier_tune;
    let (init_obj, mut best_reg_hv, mut best_rgbd_hv) = score_tune(init);
    let mut best = init;
    let mut best_obj = init_obj;
    let mut accepted = 0usize;
    let mut evals = 1usize;
    let mut rng = SimRng::from_seed(cfg.base_seed ^ 0x70E0_6843_4856_0001);

    let perturb = |base: FrontierTune, idx: usize, scale: f32, r: &mut SimRng| -> FrontierTune {
        let mut t = base;
        let step = |v: f32, span: f32, lo: f32, hi: f32, rr: &mut SimRng| -> f32 {
            (v + span * scale * (rr.standard_normal() as f32)).clamp(lo, hi)
        };
        // First 12 indices do focused single-coordinate proposals; remaining do 3-coord moves.
        let mask: u16 = if idx < 12 {
            1u16 << idx
        } else {
            let a = (r.next_u64() as usize) % 12;
            let b = (r.next_u64() as usize) % 12;
            let c = (r.next_u64() as usize) % 12;
            (1u16 << a) | (1u16 << b) | (1u16 << c)
        };
        if (mask & (1 << 0)) != 0 {
            t.sprt_lock_scale = step(t.sprt_lock_scale, 0.10, 0.35, 0.85, r);
        }
        if (mask & (1 << 1)) != 0 {
            t.pooled_contrast_gate = step(t.pooled_contrast_gate, 0.65, 1.80, 5.50, r);
        }
        if (mask & (1 << 2)) != 0 {
            t.tile_contrast_gate = step(t.tile_contrast_gate, 0.70, 2.80, 6.50, r);
        }
        if (mask & (1 << 3)) != 0 {
            t.periodic_sec_gate = step(t.periodic_sec_gate, 0.10, 0.45, 0.90, r);
        }
        if (mask & (1 << 4)) != 0 {
            t.fg_cluster_ratio = step(t.fg_cluster_ratio, 0.07, 0.16, 0.45, r);
        }
        if (mask & (1 << 5)) != 0 {
            t.cdaf_prom_snr = step(t.cdaf_prom_snr, 1.10, 3.00, 9.00, r);
        }
        if (mask & (1 << 6)) != 0 {
            t.flyby_step_pulses = step(t.flyby_step_pulses, 3.20, 10.0, 26.0, r);
        }
        if (mask & (1 << 7)) != 0 {
            t.sm23_min_ev = step(t.sm23_min_ev, 0.90, 2.50, 6.80, r);
        }
        if (mask & (1 << 8)) != 0 {
            t.kalman_innov_gate = step(t.kalman_innov_gate, 0.45, 1.10, 3.40, r);
        }
        if (mask & (1 << 9)) != 0 {
            t.kalman_lead_gain = step(t.kalman_lead_gain, 0.18, 0.50, 1.25, r);
        }
        if (mask & (1 << 10)) != 0 {
            t.initial_slew_damping = step(t.initial_slew_damping, 0.03, 0.92, 1.02, r);
        }
        if (mask & (1 << 11)) != 0 {
            t.stack_target_scale = step(t.stack_target_scale, 0.18, 0.70, 1.55, r);
        }
        t
    };

    for it in 0..cfg.tune_iters {
        let progress = (it as f32) / (cfg.tune_iters.max(1) as f32);
        let scale = 1.0 - 0.60 * progress;
        let cand = perturb(best, it, scale, &mut rng);
        let (c_obj, c_reg, c_rgbd) = score_tune(cand);
        evals += 1;
        if c_obj > best_obj + 1e-5 {
            best = cand;
            best_obj = c_obj;
            best_reg_hv = c_reg;
            best_rgbd_hv = c_rgbd;
            accepted += 1;
        }
    }

    Ok(FrontierTuneReport {
        evaluations: evals,
        accepted_steps: accepted,
        initial_objective: init_obj,
        best_objective: best_obj,
        initial_tune: init,
        best_tune: best,
        train_regimes_hv_p50_dr: best_reg_hv,
        train_rgbd_hv_p50_dr: best_rgbd_hv,
    })
}

/// Executes the full Ricoh GR IV (`KB636`, `v1.21`) Pareto frontier evaluation.
pub fn run_gr4_pareto(cfg: &ParetoConfig) -> Result<Gr4ParetoReport, ParetoError> {
    let op_points = cfg.resolve_operating_points()?;
    let spec = CameraModel::Kb636.spec();
    let mut eff_cfg = cfg.clone();

    let tune_report = if cfg.tune_selection && cfg.tune_iters > 0 {
        let tr = match cfg.benchmark {
            ParetoBenchmark::Rgbd2d | ParetoBenchmark::Both => {
                let manifest = DataManifest::load(cfg.data_dir.join("manifest.json"))
                    .map_err(RgbdEvalError::from)?;
                let cal = load_verified_calibration(&cfg.data_dir, &manifest)?;
                let patches = load_split_patches(
                    &cfg.data_dir,
                    &manifest,
                    DatasetSplit::Train,
                    cfg.geom,
                    cfg.threads,
                )?;
                let af_ap = spec.optics.max_aperture_f;
                let mut scenes = par_map_indexed(&patches, cfg.threads, |_, p| {
                    PreparedRgbdScene::new_with_um_per_pulse(
                        p,
                        &spec,
                        af_ap,
                        gr_af_core::profiles::ricoh_gr4::UM_PER_STEP,
                    )
                });
                let _ = attach_real_core3_vision_priors(cfg, &manifest, &mut scenes)?;
                let stopped = if (cfg.shooting_aperture_f - af_ap).abs() > 1e-6 {
                    Some(par_map_indexed(&patches, cfg.threads, |_, p| {
                        PreparedRgbdScene::new_with_um_per_pulse(
                            p,
                            &spec,
                            cfg.shooting_aperture_f,
                            gr_af_core::profiles::ricoh_gr4::UM_PER_STEP,
                        )
                    }))
                } else {
                    None
                };
                let mtf_scenes = stopped.as_deref().unwrap_or(&scenes);
                let setups = build_rgbd_setups(&scenes, &spec, &cal, &cfg.ev_ladder, cfg.base_seed);
                optimize_frontier_tune_on_train(
                    cfg,
                    &spec,
                    Some(TrainRgbdTuneCtx {
                        scenes: &scenes,
                        mtf_scenes,
                        setups: &setups,
                        cal: &cal,
                    }),
                )?
            }
            ParetoBenchmark::Regimes => optimize_frontier_tune_on_train(cfg, &spec, None)?,
        };
        eff_cfg.frontier_tune = tr.best_tune;
        Some(tr)
    } else {
        None
    };

    let headline = compute_headline_67p_anchor(&spec, eff_cfg.base_seed, eff_cfg.frontier_tune);

    let (rgbd_2d, split_sha, cal_sha, vision_sha, vision_detected) = match eff_cfg.benchmark {
        ParetoBenchmark::Rgbd2d | ParetoBenchmark::Both => {
            let manifest = DataManifest::load(eff_cfg.data_dir.join("manifest.json"))
                .map_err(RgbdEvalError::from)?;
            let cal = load_verified_calibration(&eff_cfg.data_dir, &manifest)?;
            let (rep, vsha, vdet) =
                run_rgbd_2d_pareto(&eff_cfg, &spec, &manifest, &cal, &op_points)?;
            (
                Some(rep),
                Some(manifest.split_policy.split_lock_sha256),
                Some(manifest.sensor_noise_calibration.sha256),
                vsha,
                Some(vdet),
            )
        }
        ParetoBenchmark::Regimes => (None, None, None, None, None),
    };

    let regimes_14 = match eff_cfg.benchmark {
        ParetoBenchmark::Regimes | ParetoBenchmark::Both => {
            Some(run_regimes_pareto(&eff_cfg, &spec, &op_points)?)
        }
        ParetoBenchmark::Rgbd2d => None,
    };

    Ok(Gr4ParetoReport {
        schema_version: "1.1.0".to_string(),
        camera_model: "KB636 (Ricoh GR IV, f=18.3mm f/2.8, Sony IMX571 25.7MP BSI)".to_string(),
        firmware_baseline: "v1.21 (fwdc248b)".to_string(),
        split: eff_cfg.split,
        holdout_sealed: eff_cfg.split == ParetoSplit::Holdout,
        tune_selection: eff_cfg.tune_selection,
        af_aperture_f: spec.optics.max_aperture_f,
        shooting_aperture_f: eff_cfg.shooting_aperture_f,
        t_s2_capture_overhead_ms: eff_cfg.t_s2_capture_overhead_ms,
        t_s2_capture_overhead_provenance: if eff_cfg.uses_byte_verified_s2() {
            S2_OVERHEAD_PROVENANCE.to_string()
        } else {
            format!(
                "caller_override_{:.3}ms_s2_capture_overhead",
                eff_cfg.t_s2_capture_overhead_ms
            )
        },
        false_lock_cap_pct: eff_cfg.false_lock_cap_pct,
        hypervolume_reference: HypervolumeRef::default(),
        split_lock_sha256: split_sha,
        calibration_sha256: cal_sha,
        base_seed: eff_cfg.base_seed,
        frontier_tune: eff_cfg.frontier_tune,
        vision_weights_sha256: vision_sha,
        vision_detected_scenes: vision_detected,
        tune_report,
        headline_67p_anchor: headline,
        rgbd_2d,
        regimes_14,
    })
}

/// Renders a self-explaining Markdown report from [`Gr4ParetoReport`].
pub fn format_pareto_markdown(rep: &Gr4ParetoReport) -> String {
    let mut s = String::with_capacity(16_384);
    let _ = writeln!(
        s,
        "# Ricoh GR IV (`KB636`, `v1.21`) AF Speed-vs-Accuracy Pareto Frontier (`split = {}`)\n",
        rep.split.slug()
    );
    let _ = writeln!(
        s,
        "- **Camera / Baseline:** {} — {}\n\
         - **Apertures:** AF wide-open `f/{:.1}`, capture CoC evaluated at `f/{:.1}` (`crit <= 11.4 µm`, `DoF <= 19.0 µm`, `false-lock > 30.0 µm`)\n\
         - **S2 Capture Overhead:** `t_s2_capture_overhead_ms = {:.1} ms` (`{}`)\n\
         - **False-Lock Cap (2D Fronts):** `false_lock_30um_pct <= {:.1}%` (plus unconstrained 2D `p50`/`p95` and 3D `(p50, miss_crit, false_lock)` fronts)\n\
         - **Hypervolume Reference Nadir:** `p50 <= {:.0} ms`, `p95 <= {:.0} ms`, `miss_crit <= {:.0}%`, `false_lock <= {:.0}%` (normalized `[0, 1]`; higher is better)\n\
         - **Domain Randomization:** `±12%` PDAF slope, `±4p` backlash (`6..=14p`), `0.8–1.4×` read noise, `±1.5p` (`±10.98 µm`) zero-point offset",
        rep.camera_model,
        rep.firmware_baseline,
        rep.af_aperture_f,
        rep.shooting_aperture_f,
        rep.t_s2_capture_overhead_ms,
        rep.t_s2_capture_overhead_provenance,
        rep.false_lock_cap_pct,
        rep.hypervolume_reference.ref_p50_ms,
        rep.hypervolume_reference.ref_p95_ms,
        rep.hypervolume_reference.ref_miss_crit_pct,
        rep.hypervolume_reference.ref_false_lock_pct,
    );
    let _ = writeln!(
        s,
        "- **Split Discipline:** `holdout_sealed = {}`, `tune_selection = {}`, `base_seed = {}`{}{}\n",
            rep.holdout_sealed,
            rep.tune_selection,
            rep.base_seed,
            rep.split_lock_sha256
                .as_deref()
                .map_or_else(String::new, |h| {
                    format!(", `split_lock_sha256 = {}`", &h[..16.min(h.len())])
                }),
            rep.vision_weights_sha256
                .as_deref()
                .map_or_else(String::new, |h| {
                    format!(
                        ", `person_head_nano_sha256 = {}` (`{}` scenes detected)",
                        &h[..16.min(h.len())],
                        rep.vision_detected_scenes.unwrap_or(0)
                    )
                }),
        );
    if let Some(tr) = &rep.tune_report {
        let _ = writeln!(
            s,
            "- **Train-Only Multi-Objective HV Tune:** `{}` evals (`{}` accepted), objective `{:.4} -> {:.4}` (`train_regimes_hv_dr = {:?}`, `train_rgbd_hv_dr = {:?}`)\n",
            tr.evaluations,
            tr.accepted_steps,
            tr.initial_objective,
            tr.best_objective,
            tr.train_regimes_hv_p50_dr,
            tr.train_rgbd_hv_p50_dr,
        );
    }

    let _ = writeln!(
        s,
        "## 1. Headline `67p` (`0.7 m -> ∞`, `f/2.8`) Calibration Anchor vs GR IV v1.21 Reference Timeline\n"
    );
    let _ = writeln!(
        s,
        "| EV_100 | Ref Stock | Sim Stock p50 | Δ (ms) | +L4+L2+L1 | **F5 Frontier** | F6 Pre-S1 (opt-in) | S1->Shut Stock -> F5 | Physics (cold / pre-S1) |"
    );
    let _ = writeln!(s, "|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for r in &rep.headline_67p_anchor {
        let _ = writeln!(
            s,
            "| `EV {:+.0}` | {:.1} | {:.1} | {:+.2} | {:.1} | **{:.1}** | {:.1} | {:.1} -> **{:.1}** | {:.1} / {:.1} |",
            r.ev,
            r.ref_stock_ms,
            r.sim_stock_p50_ms,
            r.stock_delta_ms,
            r.sim_l4_l2_l1_p50_ms,
            r.sim_frontier_f5_p50_ms,
            r.sim_frontier_f6_pres1_p50_ms,
            r.sim_stock_shutter_p50_ms,
            r.sim_frontier_f5_shutter_p50_ms,
            r.physics_no_pre_s1_p50_ms,
            r.physics_with_pre_s1_p50_ms,
        );
    }
    let _ = writeln!(s);

    for (sec_idx, bench) in [&rep.rgbd_2d, &rep.regimes_14]
        .into_iter()
        .flatten()
        .enumerate()
    {
        let sec = sec_idx + 2;
        let title = if bench.benchmark_id == "rgbd_2d" {
            format!(
                "Real RGB-D 2D Forward-Optics Benchmark (`{}` scenes, `{}` trials/point)",
                bench.n_scenes_or_regimes, bench.trials_per_point
            )
        } else {
            format!(
                "14-Regime Stress Benchmark (`{}` regimes, `{}` trials/point)",
                bench.n_scenes_or_regimes, bench.trials_per_point
            )
        };
        let _ = writeln!(
            s,
            "## {sec}. {title} — Safety Violations: `{}`\n",
            bench.total_safety_violations
        );

        let is_pre_s1_fam = |fid: &str| {
            fid == FrontierRung::F6PreS1Mode0.id() || fid == FrontierRung::F7PreS1Mode0.id()
        };

        for realism in [PlantRealism::Nominal, PlantRealism::DomainRandomized] {
            let _ = writeln!(
                s,
                "### Day-0 + M2C/M2D Frontier Ablation Ladder & Hypervolume (`{}`, zero-pre-S1-motor; opt-in F6/F7+PreS1 separated below)\n",
                realism.slug()
            );
            let _ = writeln!(
                s,
                "| Controller Curve | HV(p50) | Gap Closed% | HV(p50,FL<=cap) | HV(p95) | HV(3D) | 3D Gap% | Canon p50 / p95 (ms) | S1->Shut p50 | Hit<11.4% | Hit<19% | FL>30% | Med/p95 CoC (µm) | MTF50 | +mWh (duty%) |"
            );
            let _ = writeln!(
                s,
                "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
            );
            for f in bench
                .families
                .iter()
                .filter(|f| f.realism == realism && !is_pre_s1_fam(&f.family_id))
            {
                let c = &f.canonical;
                let _ = writeln!(
                    s,
                    "| {} | {:.4} | {:+.1}% | {:.4} | {:.4} | {:.4} | {:+.1}% | {:.1} / {:.1} | {:.1} | {:.1}% | {:.1}% | {:.2}% | {:.1} / {:.1} | {:.3} | {:.4} ({:.2}%) |",
                    f.family_label,
                    f.hv_2d_p50,
                    f.pct_gap_closed_p50,
                    f.hv_2d_p50_capped,
                    f.hv_2d_p95,
                    f.hv_3d,
                    f.pct_gap_closed_3d,
                    c.p50_ms,
                    c.p95_ms,
                    c.s1_to_shutter_p50_ms,
                    c.hit_crit_11_4um_pct,
                    c.hit_dof_19um_pct,
                    c.false_lock_30um_pct,
                    c.median_coc_um,
                    c.p95_coc_um,
                    c.median_mtf50_ratio,
                    c.extra_mwh_per_shot,
                    c.max_pre_s1_duty_pct,
                );
            }
            for f in bench
                .families
                .iter()
                .filter(|f| f.realism == realism && is_pre_s1_fam(&f.family_id))
            {
                let c = &f.canonical;
                let _ = writeln!(
                    s,
                    "| *[Opt-in Pre-S1]* {} | {:.4} | {:+.1}% | {:.4} | {:.4} | {:.4} | {:+.1}% | {:.1} / {:.1} | {:.1} | {:.1}% | {:.1}% | {:.2}% | {:.1} / {:.1} | {:.3} | {:.4} ({:.2}%) |",
                    f.family_label,
                    f.hv_2d_p50,
                    f.pct_gap_closed_p50,
                    f.hv_2d_p50_capped,
                    f.hv_2d_p95,
                    f.hv_3d,
                    f.pct_gap_closed_3d,
                    c.p50_ms,
                    c.p95_ms,
                    c.s1_to_shutter_p50_ms,
                    c.hit_crit_11_4um_pct,
                    c.hit_dof_19um_pct,
                    c.false_lock_30um_pct,
                    c.median_coc_um,
                    c.p95_coc_um,
                    c.median_mtf50_ratio,
                    c.extra_mwh_per_shot,
                    c.max_pre_s1_duty_pct,
                );
            }
            let _ = writeln!(s);

            if !bench.ev_leaderboard.is_empty() {
                let _ = writeln!(
                    s,
                    "#### Per-EV Gap-to-Physics Breakdown (`{}`)\n",
                    realism.slug()
                );
                let _ = writeln!(
                    s,
                    "| EV | N | Stock p50 (Hit%) | M2A +L4+L2+L1 p50 (Hit%, FL%) | **M2C F5 p50 / p95 (Hit%, FL%)** | Opt-in F6 p50 (Hit%, +mWh) | Physics pre-S1 | F5 Closed% |"
                );
                let _ = writeln!(s, "|:---|---:|---:|---:|---:|---:|---:|---:|");
                for r in bench.ev_leaderboard.iter().filter(|r| r.realism == realism) {
                    let _ = writeln!(
                        s,
                        "| `{}` | {} | {:.1} ({:.1}%) | {:.1} ({:.1}%, {:.2}%) | **{:.1}** / {:.1} (**{:.1}%**, {:.2}%) | {:.1} ({:.1}%, {:.4}) | {:.1} ({:.1}%) | {:.1}% |",
                        r.slice_id,
                        r.n_trials,
                        r.stock_p50_ms,
                        r.stock_hit_crit_pct,
                        r.day0_best_p50_ms,
                        r.day0_best_hit_crit_pct,
                        r.day0_best_false_lock_pct,
                        r.frontier_f5_p50_ms,
                        r.frontier_f5_p95_ms,
                        r.frontier_f5_hit_crit_pct,
                        r.frontier_f5_false_lock_pct,
                        r.frontier_f6_pres1_p50_ms,
                        r.frontier_f6_pres1_hit_crit_pct,
                        r.frontier_f6_pres1_extra_mwh,
                        r.physics_with_pre_s1_p50_ms,
                        r.physics_with_pre_s1_hit_crit_pct,
                        r.frontier_f5_pct_latency_gap_closed,
                    );
                }
                let _ = writeln!(s);
            }

            let _ = writeln!(
                s,
                "#### Per-Regime Gap-to-Physics Leaderboard (`{}`, sorted by remaining latency gap)\n",
                realism.slug()
            );
            let _ = writeln!(
                s,
                "| Regime | N | Stock p50 (Hit%, FL%) | M2A +L4+L2+L1 p50 (Hit%, FL%) | **M2C F5 p50 / p95 (Hit%, FL%, MTF50)** | Opt-in F6 p50 (Hit%, +mWh) | Physics pre-S1 | F5 Gap / Closed% |"
            );
            let _ = writeln!(s, "|:---|---:|---:|---:|---:|---:|---:|---:|");
            for r in bench
                .regime_leaderboard
                .iter()
                .filter(|r| r.realism == realism)
            {
                let _ = writeln!(
                    s,
                    "| `{}` | {} | {:.1} ({:.1}%, {:.1}%) | {:.1} ({:.1}%, {:.2}%) | **{:.1}** / {:.1} (**{:.1}%**, {:.2}%, {:.3}) | {:.1} ({:.1}%, {:.4}) | {:.1} | {:+.1} ms ({:.1}%) |",
                    r.slice_id,
                    r.n_trials,
                    r.stock_p50_ms,
                    r.stock_hit_crit_pct,
                    r.stock_false_lock_pct,
                    r.day0_best_p50_ms,
                    r.day0_best_hit_crit_pct,
                    r.day0_best_false_lock_pct,
                    r.frontier_f5_p50_ms,
                    r.frontier_f5_p95_ms,
                    r.frontier_f5_hit_crit_pct,
                    r.frontier_f5_false_lock_pct,
                    r.frontier_f5_mtf50,
                    r.frontier_f6_pres1_p50_ms,
                    r.frontier_f6_pres1_hit_crit_pct,
                    r.frontier_f6_pres1_extra_mwh,
                    r.physics_with_pre_s1_p50_ms,
                    r.frontier_f5_p50_ms - r.physics_with_pre_s1_p50_ms,
                    r.frontier_f5_pct_latency_gap_closed,
                );
            }
            let _ = writeln!(s);
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pareto_2d_3d_and_hypervolume_match_exact_hand_geometry() {
        // Two non-dominated points (100, 20) and (200, 10) + one dominated (250, 25), ref (500, 100):
        // area = (200-100)*(100-20) + (500-200)*(100-10) = 8_000 + 27_000 = 35_000 / 50_000 = 0.70.
        let pts = [(250.0, 25.0), (100.0, 20.0), (200.0, 10.0), (100.0, 20.0)];
        let f = pareto_front_2d_min(&pts);
        assert_eq!(f, vec![1, 2]);
        let hv = hypervolume_2d_normalized(&pts, 500.0, 100.0);
        assert!((hv - 0.70).abs() < 1e-12, "hv={hv}");

        // 3D single box (100, 20, 5) in (500, 100, 50) -> 0.8 * 0.8 * 0.9 = 0.576.
        let hv3 = hypervolume_3d_normalized(&[(100.0, 20.0, 5.0)], 500.0, 100.0, 50.0);
        assert!((hv3 - 0.576).abs() < 1e-12, "hv3={hv3}");

        // Point with fast p50 & high hit but worse false-lock stays on 3D front without hiding
        // the safer low-false-lock point.
        let p3 = [
            (50.0, 10.0, 4.0), // fast, higher false-lock
            (60.0, 12.0, 0.4), // slightly slower, <1% false-lock -> NOT dominated in 3D!
            (70.0, 15.0, 5.0), // strictly dominated
        ];
        assert_eq!(pareto_front_3d_min(&p3), vec![0, 1]);
        assert!(
            hypervolume_3d_normalized(&p3, 500.0, 100.0, 50.0)
                > hypervolume_3d_normalized(&[p3[0]], 500.0, 100.0, 50.0)
        );
    }

    #[test]
    fn holdout_guard_refuses_tuning_and_custom_sweeps_but_allows_named_frozen_presets() {
        let tune_cfg = ParetoConfig {
            split: ParetoSplit::Holdout,
            tune_selection: true,
            ..ParetoConfig::default()
        };
        assert!(matches!(
            tune_cfg.resolve_operating_points(),
            Err(ParetoError::HoldoutSweepForbidden(_))
        ));

        let sweep_cfg = ParetoConfig {
            split: ParetoSplit::Holdout,
            custom_alpha_grid: Some(vec![0.1, 0.5, 0.9]),
            ..ParetoConfig::default()
        };
        assert!(matches!(
            sweep_cfg.resolve_operating_points(),
            Err(ParetoError::HoldoutSweepForbidden(_))
        ));

        let bad_preset = ParetoConfig {
            split: ParetoSplit::Holdout,
            frozen_preset_names: Some(vec!["hand_tuned_on_holdout".to_string()]),
            ..ParetoConfig::default()
        };
        assert!(matches!(
            bad_preset.resolve_operating_points(),
            Err(ParetoError::UnknownFrozenPreset(_))
        ));

        let frozen_ok = ParetoConfig {
            split: ParetoSplit::Holdout,
            ..ParetoConfig::default()
        };
        let pts = frozen_ok.resolve_operating_points().unwrap();
        assert_eq!(pts.len(), FROZEN_PRESETS.len());
        assert!(pts.iter().any(|(n, _)| n == "canonical"));
    }

    #[test]
    fn day0_ladder_shifts_val_regimes_pareto_and_hypervolume_monotonically_outward() {
        let cfg = ParetoConfig {
            split: ParetoSplit::Val,
            benchmark: ParetoBenchmark::Regimes,
            regime_total_seeds: 80, // 16 val seeds x 14 regimes = 224 trials/point
            custom_alpha_grid: Some(vec![0.0, 0.25, 0.55, 0.80, 1.0]),
            threads: 4,
            ..ParetoConfig::default()
        };
        let rep = run_gr4_pareto(&cfg).unwrap();
        // Headline 67p anchor must be within +-3.0 ms of GR IV v1.21 reference timeline across all 5 EVs.
        for h in &rep.headline_67p_anchor {
            assert!(
                h.stock_delta_ms.abs() <= 3.0,
                "EV {:+.0}: delta {:+.2} ms > 3 ms",
                h.ev,
                h.stock_delta_ms
            );
        }
        let reg = rep.regimes_14.as_ref().unwrap();
        assert_eq!(reg.total_safety_violations, 0);

        for realism in [PlantRealism::Nominal, PlantRealism::DomainRandomized] {
            let fam = |id: &str| -> &FamilyFrontierSummary {
                reg.families
                    .iter()
                    .find(|f| f.realism == realism && f.family_id == id)
                    .unwrap()
            };
            let s = fam("stock_gr4_v121");
            let l4 = fam("day0_l4");
            let l42 = fam("day0_l4_l2");
            let l421 = fam("day0_l4_l2_l1");
            let ora = fam("physics_oracle_with_pre_s1");

            assert!(
                s.hv_2d_p50 < l4.hv_2d_p50
                    && l4.hv_2d_p50 < l42.hv_2d_p50
                    && l42.hv_2d_p50 < l421.hv_2d_p50
                    && l421.hv_2d_p50 < ora.hv_2d_p50,
                "{realism:?}: non-monotonic HV(p50) ladder: stock={:.4} l4={:.4} l4+l2={:.4} l4+l2+l1={:.4} oracle={:.4}",
                s.hv_2d_p50,
                l4.hv_2d_p50,
                l42.hv_2d_p50,
                l421.hv_2d_p50,
                ora.hv_2d_p50
            );
            assert!(
                s.hv_3d < l4.hv_3d
                    && l4.hv_3d < l42.hv_3d
                    && l42.hv_3d < l421.hv_3d
                    && l421.hv_3d < ora.hv_3d,
                "{realism:?}: non-monotonic HV(3D) ladder: stock={:.4} l4={:.4} l4+l2={:.4} l4+l2+l1={:.4} oracle={:.4}",
                s.hv_3d,
                l4.hv_3d,
                l42.hv_3d,
                l421.hv_3d,
                ora.hv_3d
            );
        }
    }

    #[test]
    fn p1_6_off_center_roi_never_intersects_imx571_pdaf_and_config_guards_work() {
        let spec = CameraModel::Kb636.spec();
        let mut saw_lr = false;
        let mut saw_tb = false;
        for seed in 0..512u64 {
            let ts =
                generate_gr4_regime_trial(&spec, ScenarioKind::OffCenterRoi, seed, 20_261_224, 2.8);
            let [cx, cy] = ts.scene.roi_norm;
            let bbox = gr4_regime_roi_bbox_norm(ts.scene.roi_norm);
            assert!(
                !spec.pdaf.contains_normalized(cx, cy),
                "seed {seed}: OffCenterRoi center [{cx:.4}, {cy:.4}] fell inside IMX571_PDAF"
            );
            assert!(
                !roi_has_any_pdaf(&spec, bbox),
                "seed {seed}: OffCenterRoi 3x3 bbox {bbox:?} intersected IMX571_PDAF"
            );
            if !(0.05..=0.95).contains(&cx) {
                saw_lr = true;
            }
            if !(0.13..=0.87).contains(&cy) {
                saw_tb = true;
            }
        }
        assert!(
            saw_lr && saw_tb,
            "OffCenterRoi must sample both left/right and top/bottom outer-37% strips"
        );

        let macro_ts =
            generate_gr4_regime_trial(&spec, ScenarioKind::MacroInfinityJump, 0, 20_261_224, 2.8);
        assert!(macro_ts.scene.macro_mode);

        // Non-finite EV rejected; custom S2 overhead updates provenance; base_seed perturbs trials.
        let mut bad = ParetoConfig {
            ev_ladder: vec![12.0, f64::NAN],
            ..ParetoConfig::default()
        };
        assert!(matches!(
            bad.resolve_operating_points(),
            Err(ParetoError::InvalidConfig(_))
        ));
        bad.ev_ladder = vec![12.0, f64::INFINITY];
        assert!(matches!(
            bad.resolve_operating_points(),
            Err(ParetoError::InvalidConfig(_))
        ));

        let rep_custom = run_gr4_pareto(&ParetoConfig {
            split: ParetoSplit::Val,
            benchmark: ParetoBenchmark::Regimes,
            t_s2_capture_overhead_ms: 12.5,
            custom_alpha_grid: Some(vec![0.55]),
            regime_total_seeds: 20,
            threads: 2,
            ..ParetoConfig::default()
        })
        .unwrap();
        assert!(
            rep_custom
                .t_s2_capture_overhead_provenance
                .starts_with("caller_override_12.500ms"),
            "unexpected provenance: {}",
            rep_custom.t_s2_capture_overhead_provenance
        );

        let rep_other_seed = run_gr4_pareto(&ParetoConfig {
            split: ParetoSplit::Val,
            benchmark: ParetoBenchmark::Regimes,
            base_seed: 99_999_991,
            t_s2_capture_overhead_ms: 12.5,
            custom_alpha_grid: Some(vec![0.55]),
            regime_total_seeds: 20,
            threads: 2,
            ..ParetoConfig::default()
        })
        .unwrap();
        assert_ne!(
            rep_custom.regimes_14.unwrap().points[0].p50_ms.to_bits(),
            rep_other_seed.regimes_14.unwrap().points[0]
                .p50_ms
                .to_bits(),
            "base_seed must deterministically perturb generated trials"
        );
    }

    #[test]
    fn m2c_frontier_outward_dominates_day0_and_strictly_separates_f6_pre_s1() {
        let rep = run_gr4_pareto(&ParetoConfig {
            split: ParetoSplit::Val,
            benchmark: ParetoBenchmark::Regimes,
            regime_total_seeds: 50,
            threads: 4,
            ..ParetoConfig::default()
        })
        .expect("val regimes pareto");
        let reg = rep.regimes_14.expect("regimes");
        assert!(reg.points.iter().all(|p| p.safety_violations == 0));

        let fam = |id: &str| {
            reg.families
                .iter()
                .find(|f| f.realism == PlantRealism::DomainRandomized && f.family_id == id)
                .unwrap_or_else(|| panic!("missing DR family {id}"))
        };
        let d0 = fam("day0_l4_l2_l1");
        let f3 = fam("frontier_f3_flyby_cdaf");
        let f5 = fam("frontier_f5_vision_prior");
        let f6 = fam("frontier_f6_pre_s1_mode0");
        assert!(
            f5.hv_2d_p50 > d0.hv_2d_p50 + 0.02,
            "F5 must beat Day-0 HV(p50)"
        );
        assert!(
            f5.hv_2d_p95 > d0.hv_2d_p95 + 0.06,
            "F5 must beat Day-0 HV(p95)"
        );
        assert!(f5.hv_3d > d0.hv_3d + 0.04, "F5 must beat Day-0 HV(3D)");
        assert!(f5.canonical.p50_ms < d0.canonical.p50_ms - 20.0);
        assert!(f5.canonical.hit_crit_11_4um_pct > d0.canonical.hit_crit_11_4um_pct + 5.0);
        assert!(f5.canonical.false_lock_30um_pct <= 1.0);
        assert!(f3.canonical.extra_mwh_per_shot == 0.0 && f5.canonical.extra_mwh_per_shot == 0.0);

        // Strict F6 isolation: never mixed into zero-mWh overall deployable fronts, and bounded
        // within M2B H6 energy (`<= 0.025 mWh/shot`) and rolling duty (`<= 2.5%`).
        assert!(f6.canonical.extra_mwh_per_shot > 0.0 && f6.canonical.extra_mwh_per_shot <= 0.025);
        assert!(f6.canonical.max_pre_s1_duty_pct > 0.0 && f6.canonical.max_pre_s1_duty_pct <= 2.5);
        assert!(f6.canonical.p50_ms <= 34.0);
        assert!(!reg.pre_s1_front_p50_capped_randomized.is_empty());
        for m in reg
            .deployable_front_p50_capped_nominal
            .iter()
            .chain(reg.deployable_front_p50_capped_randomized.iter())
            .chain(reg.deployable_front_3d_nominal.iter())
            .chain(reg.deployable_front_3d_randomized.iter())
        {
            assert_ne!(
                m.family_id, "frontier_f6_pre_s1_mode0",
                "opt-in pre-S1 F6 must never leak into 0-mWh deployable fronts"
            );
            assert_eq!(m.extra_mwh_per_shot, 0.0);
        }
    }
}
