//! Camera-agnostic Whole-System Multi-Frame Video-Sequence Autofocus & Battery
//! Benchmark (`whole_system`).
//!
//! Evaluates all 3 shooting modes (`AfSingle`, `AfContinuous`, `FullPressSnap`),
//! all 3 deployable idle/preview battery modes (`ZeroIdleReturnHome`,
//! `RaiseToShoot`, `ContinuousTrack`) plus the explicit `NaiveAlwaysOnPreview`
//! battery-cost control, and all 8 real-world scenario families across any
//! validated [`gr_af_core::CameraProfile`] (all 8 built-in profiles in
//! `af/profiles/*.toml` by default).
//!
//! `--split holdout` (`DatasetSplit::LockedHoldout`) is strictly sealed and
//! fails closed with [`WholeSystemError::HoldoutForbidden`] (zero disk reads)
//! at both library and CLI boundaries.

#![forbid(unsafe_code)]

mod controllers;
mod cooperative;
mod runner;
pub(crate) mod scenes;
mod scorecard;

use gr_af_core::{profiles, CameraProfile};
use gr_sim_camera::whole_system::{MaskGranularity, PowerMode};
use gr_sim_world::{DatasetSplit, ManifestError, RgbdError};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use thiserror::Error;

/// Schema version tag emitted in [`WholeSystemReport`].
pub const WHOLE_SYSTEM_SCHEMA_VERSION: &str = "1.0.0";
/// Default deterministic benchmark seed.
pub const DEFAULT_WHOLE_SYSTEM_SEED: u64 = 20_261_226;
/// Default number of sequences per `(camera, scenario, shooting_mode, power_mode)`.
pub const DEFAULT_TRIALS_PER_SCENARIO: usize = 12;
/// Default parallel worker thread count (`<= 12`).
pub const DEFAULT_WHOLE_SYSTEM_THREADS: usize = 8;

/// Canonical arm identifiers.
pub const ARM_STOCK_STYLE: &str = "stock_style";
pub const ARM_UPGRADED_DA1BBD41: &str = "upgraded_da1bbd41";
pub const ARM_SERVO_134_ONLY: &str = "servo_134_only";
pub const ARM_STOCK_PLUS_STAGE2: &str = "stock_plus_stage2";
pub const ARM_STOCK_PLUS_STAGE2_GRMK: &str = "stock_plus_stage2_grmk";
pub const ARM_COOP_ZERO_WEIGHT_16X16: &str = "coop_zero_weight_16x16";
pub const ARM_COOP_ZERO_WEIGHT_8X8: &str = "coop_zero_weight_8x8";
pub const ARM_COOP_ZERO_WEIGHT_4X4: &str = "coop_zero_weight_4x4";
pub const ARM_COOP_GRMK_NANO_16X16: &str = "coop_grmk_nano_16x16";
pub const ARM_COOP_GRMK_SMALL_16X16: &str = "coop_grmk_small_16x16";
pub const ARM_COOP_GRMK_SMALL_8X8: &str = "coop_grmk_small_8x8";
pub const ARM_COOP_GRMK_SMALL_4X4: &str = "coop_grmk_small_4x4";
pub const ARM_COOP_GRMK_MED_16X16: &str = "coop_grmk_med_16x16";
pub const ARM_COOP_GRMK_MED_8X8: &str = "coop_grmk_med_8x8";
pub const ARM_COOP_GRMK_MED_4X4: &str = "coop_grmk_med_4x4";
pub const ARM_COOP_GRMK_SMALL_STOP18K_16X16: &str = "coop_grmk_small_stop18k_16x16";
pub const ARM_ORACLE_MASK_16X16: &str = "oracle_mask_16x16";
pub const ARM_ORACLE_MASK_8X8: &str = "oracle_mask_8x8";
pub const ARM_ORACLE_MASK_4X4: &str = "oracle_mask_4x4";
pub const ARM_KINEMATIC_ORACLE: &str = "kinematic_oracle";

/// Typed error returned by whole-system scene loading, validation, and execution.
#[derive(Debug, Error)]
pub enum WholeSystemError {
    #[error("HoldoutForbidden: --split holdout is sealed for whole-system benchmarking (use train or val)")]
    HoldoutForbidden,
    #[error("invalid whole-system configuration: {0}")]
    InvalidConfig(String),
    #[error("manifest error: {0}")]
    Manifest(#[from] ManifestError),
    #[error("RGB-D cache error: {0}")]
    Rgbd(#[from] RgbdError),
    #[error("I/O error reading '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("unsupported depth format for scene '{id}': {format}")]
    UnsupportedDepthFormat { id: String, format: String },
    #[error("{kind} SHA-256 mismatch for scene '{id}': expected {expected}, got {actual}")]
    ChecksumMismatch {
        id: String,
        kind: &'static str,
        expected: String,
        actual: String,
    },
    #[error("no RGB-D scenes found in manifest for split '{0}'")]
    EmptySplit(&'static str),
}

/// Explicit, fail-closed scene source (never silently falls back from cached
/// RGB-D pixels to manifest metadata).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SceneSource {
    /// Load `<data_dir>/manifest.json` and SHA-256-verify every `train`/`val`
    /// cached PNG + `.depth.f32` file (never touching any `holdout` path).
    RealRgbdCache { data_dir: PathBuf },
    /// Offline CI mode: load `<manifest_path>` (validating `split_lock_sha256`
    /// and zero cross-split leakage) and derive deterministic RGB/gradient
    /// patches strictly from each `train`/`val` entry's real metadata.
    ManifestMetadata { manifest_path: PathBuf },
}

impl SceneSource {
    #[inline]
    pub const fn tag(&self) -> &'static str {
        match self {
            Self::RealRgbdCache { .. } => "real_rgbd_cache",
            Self::ManifestMetadata { .. } => "manifest_metadata",
        }
    }
}

/// The 3 real-world camera shooting modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShootingMode {
    /// Single-shot autofocus (half-press to lock, then shutter release).
    AfSingle,
    /// Continuous autofocus (hold half-press while tracking, shutter fires at `t_s2`).
    AfContinuous,
    /// Instant Full-Press Snap (single-move, zero-search-lag smash to shutter).
    FullPressSnap,
}

impl ShootingMode {
    pub const ALL: [Self; 3] = [Self::AfSingle, Self::AfContinuous, Self::FullPressSnap];

    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::AfSingle => "af_single",
            Self::AfContinuous => "af_continuous",
            Self::FullPressSnap => "full_press_snap",
        }
    }

    #[inline]
    pub const fn plain_label(self) -> &'static str {
        match self {
            Self::AfSingle => "Single-shot (AF-S)",
            Self::AfContinuous => "Continuous (AF-C)",
            Self::FullPressSnap => "Full-Press Snap",
        }
    }
}

/// The 8 real-world scenario families from the whole-system AF specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScenarioFamily {
    DaylightCenter,
    ExtremeDefocusMacroToStreet,
    OuterZoneAndCdaf,
    ClutterAndObstacles,
    DimBarAndNight,
    FlatHorizontalAndStripes,
    WalkingAndBriefObstacle,
    ReframeWhipPanAndSnap,
}

impl ScenarioFamily {
    pub const ALL: [Self; 8] = [
        Self::DaylightCenter,
        Self::ExtremeDefocusMacroToStreet,
        Self::OuterZoneAndCdaf,
        Self::ClutterAndObstacles,
        Self::DimBarAndNight,
        Self::FlatHorizontalAndStripes,
        Self::WalkingAndBriefObstacle,
        Self::ReframeWhipPanAndSnap,
    ];

    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::DaylightCenter => "daylight_center",
            Self::ExtremeDefocusMacroToStreet => "extreme_defocus_macro_to_street",
            Self::OuterZoneAndCdaf => "outer_zone_and_cdaf",
            Self::ClutterAndObstacles => "clutter_and_obstacles",
            Self::DimBarAndNight => "dim_bar_and_night",
            Self::FlatHorizontalAndStripes => "flat_horizontal_and_stripes",
            Self::WalkingAndBriefObstacle => "walking_and_brief_obstacle",
            Self::ReframeWhipPanAndSnap => "reframe_whip_pan_and_snap",
        }
    }

    #[inline]
    pub const fn plain_label(self) -> &'static str {
        match self {
            Self::DaylightCenter => "1. Everyday daylight center",
            Self::ExtremeDefocusMacroToStreet => "2. Extreme blur (macro to street)",
            Self::OuterZoneAndCdaf => "3. Phase-blind outer zone & contrast-only",
            Self::ClutterAndObstacles => "4. Clutter & obstacles (glasses/fence/bg)",
            Self::DimBarAndNight => "5. Dim bar & night street (incl. pitch dark)",
            Self::FlatHorizontalAndStripes => "6. Flat, horizontal lines & stripes",
            Self::WalkingAndBriefObstacle => "7. Walking subject & brief obstacle",
            Self::ReframeWhipPanAndSnap => "8. Reframe, whip-pan carry & snap",
        }
    }
}

/// Concrete sub-case inside one of the 8 [`ScenarioFamily`] groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScenarioSubcase {
    DaylightCenter,
    MacroToStreetWithPrecedingCloseup,
    MacroToStreetColdStranded,
    OuterExtendedTouchingInner,
    OuterIsolatedSubject,
    ClutterGlassesRim,
    ClutterPeriodicFence,
    ClutterFineBranches,
    ClutterWindowReflection,
    ClutterEdgeBusyBg60,
    DimEvMinus1,
    DimEvMinus2,
    NightEvMinus4,
    UnfocusableEvMinus6,
    FlatSurface,
    HorizontalOnlyLines,
    RepeatingStripes,
    ApproachingWalker,
    RecedingWalker,
    NoisyStationaryAntiWobble,
    BriefForegroundOccluder,
    CenterLockReframeOuter,
    WalkWhipPanCarry5s,
    InstantStreetSnap,
}

/// Configuration for [`run_whole_system_benchmark`].
#[derive(Debug, Clone)]
pub struct WholeSystemConfig {
    pub split: DatasetSplit,
    pub scene_source: SceneSource,
    pub cameras: Vec<CameraProfile>,
    pub trials_per_scenario: usize,
    pub seed: u64,
    pub domain_randomization: bool,
    pub ambient_temp_c: f64,
    pub primary_power_mode: PowerMode,
    pub power_modes: Vec<PowerMode>,
    /// Mask granularities evaluated for the oracle-mask diagnostic ceiling on
    /// `primary_power_mode` (default: `16×16`, `8×8`, `4×4`).
    pub oracle_mask_granularities: Vec<MaskGranularity>,
    /// Optional factorized ablation + `8×8`/`4×4` causal sub-tile sweep toggle
    /// (default: `true`; evaluates `servo_134_only`, `stock_plus_stage2`, and
    /// `coop_*_{8x8,4x4}` on `primary_power_mode`).
    pub include_ablations: bool,
    /// Optional fail-closed validated `GRMK v1` (`NANO`, `SMALL`, `MED`) Stage-2
    /// mask + re-ID weight containers (empty by default for zero-extra-blob runs).
    pub grmk_weights: Vec<LoadedGrmkWeights>,
    /// Optional fail-closed validated `~18 KB` signed-`s8` `AFQW v1` stopping
    /// confidence head (`None` by default).
    pub stop18k_weights: Option<LoadedStop18kWeights>,
    pub threads: usize,
}

impl Default for WholeSystemConfig {
    fn default() -> Self {
        Self {
            split: DatasetSplit::Val,
            scene_source: SceneSource::RealRgbdCache {
                data_dir: PathBuf::from("data"),
            },
            cameras: profiles::ALL.iter().map(|p| **p).collect(),
            trials_per_scenario: DEFAULT_TRIALS_PER_SCENARIO,
            seed: DEFAULT_WHOLE_SYSTEM_SEED,
            domain_randomization: true,
            ambient_temp_c: 22.0,
            primary_power_mode: PowerMode::ZeroIdleReturnHome,
            power_modes: PowerMode::ALL.to_vec(),
            oracle_mask_granularities: MaskGranularity::ALL.to_vec(),
            include_ablations: true,
            grmk_weights: Vec::new(),
            stop18k_weights: None,
            threads: DEFAULT_WHOLE_SYSTEM_THREADS,
        }
    }
}

impl WholeSystemConfig {
    /// Validates the configuration, failing closed on `LockedHoldout` first
    /// (before any filesystem operation).
    pub fn validate(&self) -> Result<(), WholeSystemError> {
        if self.split == DatasetSplit::LockedHoldout {
            return Err(WholeSystemError::HoldoutForbidden);
        }
        if self.cameras.is_empty() {
            return Err(WholeSystemError::InvalidConfig(
                "at least one camera profile is required".to_owned(),
            ));
        }
        for cam in &self.cameras {
            cam.validate().map_err(|e| {
                WholeSystemError::InvalidConfig(format!("invalid profile '{}': {e}", cam.id))
            })?;
        }
        if self.trials_per_scenario == 0 {
            return Err(WholeSystemError::InvalidConfig(
                "trials_per_scenario must be >= 1".to_owned(),
            ));
        }
        if !self.ambient_temp_c.is_finite() {
            return Err(WholeSystemError::InvalidConfig(
                "ambient_temp_c must be finite".to_owned(),
            ));
        }
        if self.power_modes.is_empty() {
            return Err(WholeSystemError::InvalidConfig(
                "at least one power mode is required".to_owned(),
            ));
        }
        if !self.power_modes.contains(&self.primary_power_mode) {
            return Err(WholeSystemError::InvalidConfig(format!(
                "power_modes must include primary_power_mode '{}'",
                self.primary_power_mode.slug()
            )));
        }
        if self.threads == 0 || self.threads > 64 {
            return Err(WholeSystemError::InvalidConfig(
                "threads must be in 1..=64".to_owned(),
            ));
        }
        Ok(())
    }
}

pub use controllers::{
    ActionKind, ControllerAction, OracleMaskUpperBoundController, OracleWholeSystemController,
    StockStyleAfController, UpgradedFocusLoopController, WholeSystemContext, WholeSystemController,
};
pub use cooperative::{
    CooperativeVariant, CooperativeWholeSystemController, GrmkTier, GrmkWeightReceipt,
    LoadedGrmkWeights, LoadedStop18kWeights, OracleStage134Controller, StockPlusStage2Controller,
    Stop18kReceipt,
};
pub use runner::{
    run_whole_system_benchmark, ArmDescriptor, WholeSystemRunner, WholeSystemTrialOutcome,
};
pub use scenes::{
    build_trial_spec, build_whole_system_suite, load_whole_system_scenes, LoadedSceneBank,
    PreviewTimeline, SceneTemplate, TrialSpec, TrialSpecInput,
};
pub use scorecard::{
    format_whole_system_markdown, summarize_trials, ArmScorecardRow, BatteryScorecardRow,
    CameraBatterySummary, CameraScorecardRow, GapDecompositionRow, MaskGranularityRow,
    ModeScorecardRow, PowerModeScorecardRow, ScenarioScorecardRow, ShooterScorecard,
    WholeSystemReport,
};
