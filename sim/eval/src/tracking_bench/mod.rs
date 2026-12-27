//! Deterministic, camera-agnostic autofocus tracking and tap-anywhere
//! hillclimbing benchmark (`gr-sim tracking-bench`).
//!
//! Evaluates deployable strictly causal `#![no_std]` `gr_af_vision` + `gr_af_core`
//! controllers against `stock_baseline` and a strictly causal physical
//! `oracle_ceiling` reference across all 11 built-in cameras (60–240 Hz native
//! sensor readout), 6 multi-event 3D dynamic tracking scenarios (`360–600`
//! frames), and 6 arbitrary tap-anywhere scenarios (`AF-S`, `AF-C`, and
//! `Full-Press Snap`).
//!
//! `--split holdout` (`DatasetSplit::LockedHoldout`) is sealed and fails closed
//! with [`TrackingBenchError::HoldoutSealed`] before touching the filesystem
//! unless `unlock_holdout` is explicitly set.

#![forbid(unsafe_code)]

mod compare;
mod controllers;
mod report;
mod runner;
mod scorer;
mod stock_repro_arm;
mod world;

use crate::whole_system::{LoadedGrmkWeights, ShootingMode, WholeSystemError};
use gr_af_core::stock_repro::FujiAfcCustomSet;
use gr_af_core::{profiles, CameraProfile};
use gr_sim_camera::load_camera_profile;
use gr_sim_camera::whole_system::{BatteryProvenance, BatterySpec};
use gr_sim_world::{DatasetSplit, ManifestError, RgbdError};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use thiserror::Error;

/// Schema version tag emitted in [`TrackingBenchReport`].
pub const TRACKING_BENCH_SCHEMA_VERSION: &str = "1.0.0";
/// Default deterministic benchmark base seed.
pub const DEFAULT_TRACKING_BENCH_SEED: u64 = 20_261_227;
/// Default episodes per `(camera, scenario)` in a full split run.
pub const DEFAULT_TRACKING_TRIALS_PER_SCENARIO: usize = 6;
/// Default episodes per `(camera, scenario)` in `--quick` inner-loop runs.
pub const QUICK_TRACKING_TRIALS_PER_SCENARIO: usize = 3;
/// Fallback parallel worker thread count when host parallelism cannot be queried.
pub const DEFAULT_TRACKING_BENCH_THREADS: usize = 8;

/// Returns the default deterministic worker thread count (`1..=16`; output is
/// bit-exact across all thread counts).
pub fn default_tracking_bench_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 16))
        .unwrap_or(DEFAULT_TRACKING_BENCH_THREADS)
}

/// Canonical arm identifiers.
pub const ARM_STOCK_BASELINE: &str = "stock_baseline";
pub const ARM_STOCK_REPRO: &str = "stock_repro";
pub const ARM_MODULAR_TRACKER_ONLY: &str = "modular_tracker_only";
pub const ARM_MODULAR_SERVO_ONLY: &str = "modular_servo_only";
pub const ARM_WHOLE_SYSTEM: &str = "whole_system";
pub const ARM_WHOLE_SYSTEM_GRMK_NANO: &str = "whole_system_grmk_nano";
pub const ARM_WHOLE_SYSTEM_GRMK_SMALL: &str = "whole_system_grmk_small";
pub const ARM_WHOLE_SYSTEM_GRMK_MED: &str = "whole_system_grmk_med";
pub const ARM_ORACLE_CEILING: &str = "oracle_ceiling";

/// All 11 built-in cameras benchmarked by `--camera all` (matching the 11-camera
/// interactive Autofocus Lab lineup): the 8 TOML-backed profiles in [`profiles::ALL`]
/// plus the 240 Hz contrast-only Panasonic Lumix GM1 (12 mm wide and 32 mm tele)
/// and GM5 (12 mm wide + EVF) Micro Four Thirds presets from
/// [`profiles::ALL_CAMERA_PROFILES`]. (All 12 entries in
/// [`profiles::ALL_CAMERA_PROFILES`], including `panasonic_gm5_12_32_tele`, and
/// any external `.toml` profile are also selectable via `--camera`.)
pub const TRACKING_BENCH_CAMERAS: [&CameraProfile; 11] = [
    &profiles::RICOH_GR4,
    &profiles::RICOH_GR3,
    &profiles::RICOH_GR3X,
    &profiles::FUJI_X100VI,
    &profiles::FUJI_XT30III,
    &profiles::FUJI_XT30III_XC15_45,
    &profiles::REF_FF_DUALPIXEL,
    &profiles::REF_COMPACT_CDAF,
    &profiles::PANASONIC_GM1_12_32,
    &profiles::PANASONIC_GM1_12_32_TELE,
    &profiles::PANASONIC_GM5_12_32,
];

/// Representative 4-camera inner-loop subset used by `--quick`:
/// 60 Hz 1D-phase stepper + IBIS (`ricoh_gr4`), 120 Hz unit-focus 1D-phase
/// (`fuji_x100vi`), 120 Hz full-frame Dual-Pixel VCM (`ref_ff_dualpixel`), and
/// 240 Hz zero-phase contrast-only Micro Four Thirds (`panasonic_gm1_12_32`).
pub const QUICK_TRACKING_CAMERAS: [&CameraProfile; 4] = [
    &profiles::RICOH_GR4,
    &profiles::FUJI_X100VI,
    &profiles::REF_FF_DUALPIXEL,
    &profiles::PANASONIC_GM1_12_32,
];

/// Typed fail-closed error returned by `tracking_bench`.
#[derive(Debug, Error)]
pub enum TrackingBenchError {
    #[error(
        "HoldoutSealed: --split holdout is sealed for hillclimbing (use train or val; pass --unlock-holdout only for one-shot final evaluation)"
    )]
    HoldoutSealed,
    #[error("invalid tracking-bench configuration: {0}")]
    InvalidConfig(String),
    #[error("manifest error: {0}")]
    Manifest(#[from] ManifestError),
    #[error("RGB-D cache error: {0}")]
    Rgbd(#[from] RgbdError),
    #[error("whole-system weight error: {0}")]
    Weight(#[from] WholeSystemError),
    #[error("I/O error reading '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("JSON error on '{path}': {source}")]
    Json {
        path: String,
        #[source]
        source: serde_json::Error,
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

/// Maps a factory Fujifilm AF-C Custom Set index (`1..=5`) to [`FujiAfcCustomSet`].
pub fn fuji_afc_set_from_index(set: u8) -> Result<FujiAfcCustomSet, TrackingBenchError> {
    match set {
        1 => Ok(FujiAfcCustomSet::Set1),
        2 => Ok(FujiAfcCustomSet::Set2),
        3 => Ok(FujiAfcCustomSet::Set3),
        4 => Ok(FujiAfcCustomSet::Set4),
        5 => Ok(FujiAfcCustomSet::Set5),
        other => Err(TrackingBenchError::InvalidConfig(format!(
            "fuji_afc_set must be in 1..=5, got {other}"
        ))),
    }
}

/// Replaces any built-in standard [`CameraProfile`] with its exact clean-room
/// physical counterpart from [`profiles::verified::verified_profile_by_id`],
/// leaving custom/modified `.toml` profiles untouched.
pub fn apply_verified_profiles(cameras: &[CameraProfile]) -> Vec<CameraProfile> {
    cameras
        .iter()
        .map(|cam| {
            let id = cam.id.as_str();
            let is_std_builtin = profiles::profile_by_id(id).is_some_and(|std_p| std_p == cam);
            if is_std_builtin {
                profiles::verified::verified_profile_by_id(id)
                    .copied()
                    .unwrap_or(*cam)
            } else {
                *cam
            }
        })
        .collect()
}

/// Resolves a camera selector (`"all"`, `"quick"`, canonical/alias name, comma
/// list, or `.toml` file path) into validated standard [`CameraProfile`]s.
pub fn resolve_tracking_cameras(spec: &str) -> Result<Vec<CameraProfile>, TrackingBenchError> {
    resolve_tracking_cameras_with_profiles(spec, false)
}

/// Resolves a camera selector (`"all"`, `"quick"`, canonical/alias name, comma
/// list, or `.toml` file path) into validated [`CameraProfile`]s, selecting
/// [`profiles::verified::verified_profile_by_id`] for built-in presets when
/// `verified` is `true`.
pub fn resolve_tracking_cameras_with_profiles(
    spec: &str,
    verified: bool,
) -> Result<Vec<CameraProfile>, TrackingBenchError> {
    let pick_builtin = |preset: &CameraProfile| -> Result<CameraProfile, TrackingBenchError> {
        if !verified {
            return Ok(*preset);
        }
        let id = preset.id.as_str();
        profiles::verified::verified_profile_by_id(id)
            .copied()
            .ok_or_else(|| {
                TrackingBenchError::InvalidConfig(format!(
                    "missing verified profile for built-in camera '{id}'"
                ))
            })
    };
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(TrackingBenchError::InvalidConfig(
            "camera selector must not be empty".to_owned(),
        ));
    }
    if trimmed.eq_ignore_ascii_case("all") {
        return TRACKING_BENCH_CAMERAS
            .iter()
            .map(|p| pick_builtin(p))
            .collect();
    }
    if trimmed.eq_ignore_ascii_case("quick") {
        return QUICK_TRACKING_CAMERAS
            .iter()
            .map(|p| pick_builtin(p))
            .collect();
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        let token = part.trim();
        if token.is_empty() {
            continue;
        }
        let cam = if let Some(preset) = profiles::by_id_or_alias(token) {
            pick_builtin(preset)?
        } else {
            load_camera_profile(token).map_err(|e| {
                TrackingBenchError::InvalidConfig(format!("unknown camera '{token}': {e}"))
            })?
        };
        cam.validate().map_err(|e| {
            TrackingBenchError::InvalidConfig(format!("invalid camera '{}': {e}", cam.id))
        })?;
        if !out
            .iter()
            .any(|existing: &CameraProfile| existing.id == cam.id)
        {
            out.push(cam);
        }
    }
    if out.is_empty() {
        return Err(TrackingBenchError::InvalidConfig(format!(
            "no cameras matched selector '{trimmed}'"
        )));
    }
    Ok(out)
}

/// Resolves the physical battery pack and CIPA rating for any built-in or custom
/// [`CameraProfile`], including Panasonic DMW-BLH7 (5.0 Wh, 230/210 CIPA shots)
/// on the Lumix GM1 and GM5 (EVF) bodies.
pub fn battery_spec_for_camera(profile: &CameraProfile) -> BatterySpec {
    match profile.id.as_str() {
        "panasonic_gm1_12_32" | "panasonic_gm1_12_32_tele" => BatterySpec::from_cipa(
            "Panasonic DMW-BLH7 (5.0 Wh)",
            5_000.0,
            230.0,
            30.0,
            2_200.0,
            BatteryProvenance::PublishedSpec,
        ),
        "panasonic_gm5_12_32" | "panasonic_gm5_12_32_tele" => BatterySpec::from_cipa(
            "Panasonic DMW-BLH7 (5.0 Wh, EVF)",
            5_000.0,
            210.0,
            30.0,
            2_200.0,
            BatteryProvenance::PublishedSpec,
        ),
        _ => BatterySpec::for_profile(profile),
    }
}

/// Top-level benchmark suite category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrackingSuite {
    /// Continuous multi-event 3D tracking (`360–600` frames @ native 60–240 Hz).
    DynamicTracking,
    /// Arbitrary touch/box-AF (`AF-S`, `AF-C`, and `Full-Press Snap`).
    TapAnywhere,
}

impl TrackingSuite {
    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::DynamicTracking => "dynamic_tracking",
            Self::TapAnywhere => "tap_anywhere",
        }
    }

    #[inline]
    pub const fn plain_label(self) -> &'static str {
        match self {
            Self::DynamicTracking => "Dynamic 3D Tracking",
            Self::TapAnywhere => "Arbitrary Tap-Anywhere",
        }
    }
}

/// The 12 benchmark scenarios: 6 dynamic multi-event tracking + 6 tap-anywhere.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrackingScenario {
    // --- Suite A: 6 Dynamic Tracking Scenarios (360-600 frames @ 60-240 Hz) ---
    ErraticSprintAndStop,
    PillarAndCrowdCrossover,
    WalkBehindFence,
    DimCafeWalk,
    ApproachingWeaveAndPole,
    WhipPanAndCornerReframe,
    // --- Suite B: 6 Arbitrary Tap-Anywhere Scenarios (AF-S + AF-C + Snap) ---
    TapDistantBg,
    TapMidground,
    TapNearFg,
    TapFlatLowContrast,
    TapNarrowFenceGap,
    TapMovingSubjectWithDistractor,
}

impl TrackingScenario {
    pub const DYNAMIC: [Self; 6] = [
        Self::ErraticSprintAndStop,
        Self::PillarAndCrowdCrossover,
        Self::WalkBehindFence,
        Self::DimCafeWalk,
        Self::ApproachingWeaveAndPole,
        Self::WhipPanAndCornerReframe,
    ];

    pub const TAP: [Self; 6] = [
        Self::TapDistantBg,
        Self::TapMidground,
        Self::TapNearFg,
        Self::TapFlatLowContrast,
        Self::TapNarrowFenceGap,
        Self::TapMovingSubjectWithDistractor,
    ];

    pub const ALL: [Self; 12] = [
        Self::ErraticSprintAndStop,
        Self::PillarAndCrowdCrossover,
        Self::WalkBehindFence,
        Self::DimCafeWalk,
        Self::ApproachingWeaveAndPole,
        Self::WhipPanAndCornerReframe,
        Self::TapDistantBg,
        Self::TapMidground,
        Self::TapNearFg,
        Self::TapFlatLowContrast,
        Self::TapNarrowFenceGap,
        Self::TapMovingSubjectWithDistractor,
    ];

    #[inline]
    pub const fn suite(self) -> TrackingSuite {
        match self {
            Self::ErraticSprintAndStop
            | Self::PillarAndCrowdCrossover
            | Self::WalkBehindFence
            | Self::DimCafeWalk
            | Self::ApproachingWeaveAndPole
            | Self::WhipPanAndCornerReframe => TrackingSuite::DynamicTracking,
            Self::TapDistantBg
            | Self::TapMidground
            | Self::TapNearFg
            | Self::TapFlatLowContrast
            | Self::TapNarrowFenceGap
            | Self::TapMovingSubjectWithDistractor => TrackingSuite::TapAnywhere,
        }
    }

    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::ErraticSprintAndStop => "erratic_sprint_and_stop",
            Self::PillarAndCrowdCrossover => "pillar_and_crowd_crossover",
            Self::WalkBehindFence => "walk_behind_fence",
            Self::DimCafeWalk => "dim_cafe_walk",
            Self::ApproachingWeaveAndPole => "approaching_weave_and_pole",
            Self::WhipPanAndCornerReframe => "whip_pan_and_corner_reframe",
            Self::TapDistantBg => "tap_distant_bg",
            Self::TapMidground => "tap_midground",
            Self::TapNearFg => "tap_near_fg",
            Self::TapFlatLowContrast => "tap_flat_low_contrast",
            Self::TapNarrowFenceGap => "tap_narrow_fence_gap",
            Self::TapMovingSubjectWithDistractor => "tap_moving_subject_with_distractor",
        }
    }

    #[inline]
    pub const fn plain_label(self) -> &'static str {
        match self {
            Self::ErraticSprintAndStop => "Erratic sprint & abrupt stop (4.2 m <-> 0.95 m)",
            Self::PillarAndCrowdCrossover => "Pillar & two-person crowd crossover",
            Self::WalkBehindFence => "3D walk behind thin fence & branches",
            Self::DimCafeWalk => "Dim cafe 3D walk + specular bokeh (EV -0.5..+1.5)",
            Self::ApproachingWeaveAndPole => "Approaching 3D weave & brief pole occlusion",
            Self::WhipPanAndCornerReframe => "Corner phase-boundary reframe & whip-pan recovery",
            Self::TapDistantBg => "Tap distant background (with near corner edge)",
            Self::TapMidground => "Tap midground 2D landmark",
            Self::TapNearFg => "Tap close foreground against busy background",
            Self::TapFlatLowContrast => "Tap flat wall / sky / 1D edge / repeating stripes",
            Self::TapNarrowFenceGap => "Tap background through narrow fence gap",
            Self::TapMovingSubjectWithDistractor => "Tap moving subject alongside distractor",
        }
    }

    pub fn from_slug(s: &str) -> Option<Self> {
        let norm = s.trim().to_ascii_lowercase().replace('-', "_");
        Self::ALL.iter().copied().find(|sc| sc.slug() == norm)
    }
}

/// Target selection sub-mode on [`TrackingScenario::PillarAndCrowdCrossover`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CrossoverSelectMode {
    /// Automatic subject acquisition without user tap.
    Auto,
    /// User taps Person 1 (starts deeper, passes behind pillar and behind Person 2).
    TapPerson1,
    /// User taps Person 2 (starts closer, passes in front of then behind Person 1 and behind pillar).
    TapPerson2,
}

impl CrossoverSelectMode {
    pub const ALL: [Self; 3] = [Self::Auto, Self::TapPerson1, Self::TapPerson2];

    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::TapPerson1 => "tap_person_1",
            Self::TapPerson2 => "tap_person_2",
        }
    }
}

/// Degenerate texture sub-case on [`TrackingScenario::TapFlatLowContrast`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlatTrapKind {
    /// Uniform flat wall + photon/read noise + small gyro drift (unfocusable).
    FlatWall,
    /// Smooth low-frequency sky/chroma gradient in outer zone (unfocusable).
    SmoothSky,
    /// Pure 1D horizontal/vertical aperture-problem edge (focusable via orthogonal contrast, zero box slide).
    OneDimEdge,
    /// Periodic repeating stripes/windows (multi-peak phase alias trap, zero box jump).
    RepeatingStripes,
}

impl FlatTrapKind {
    pub const ALL: [Self; 4] = [
        Self::FlatWall,
        Self::SmoothSky,
        Self::OneDimEdge,
        Self::RepeatingStripes,
    ];

    #[inline]
    pub const fn is_unfocusable(self) -> bool {
        matches!(self, Self::FlatWall | Self::SmoothSky)
    }

    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::FlatWall => "flat_wall",
            Self::SmoothSky => "smooth_sky",
            Self::OneDimEdge => "one_dim_edge",
            Self::RepeatingStripes => "repeating_stripes",
        }
    }
}

/// Sensor-plane axial trim policy (models physical slew-bounded Z voice-coil
/// arrival and coil energy on stabilized bodies; `Off` on fixed-mount bodies).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AxialShiftPolicy {
    /// Fixed sensor plane (`0 µm` axial shift; all focus travel uses lens motor).
    Off,
    /// Enable fast `±160 µm` slew-limited axial vernier trim on in-body stabilized cameras.
    AutoIbisVernier,
}

/// Split-locked scene and texture source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrackingSceneSource {
    /// Load `<data_dir>/manifest.json` and SHA-256-verify every cached PNG +
    /// `.depth.f32` belonging to `split` (never opening files from other splits).
    RealRgbdCache { data_dir: PathBuf },
    /// Load `<manifest_path>` (verifying `split_lock_sha256` and zero cross-split
    /// physical-scene overlap) and synthesize deterministic split-locked textures
    /// without reading binary cache files.
    ManifestOffline { manifest_path: PathBuf },
    /// Pure offline synthetic physics mode (disjoint split-domain seeds, zero disk I/O).
    PureOffline,
}

impl TrackingSceneSource {
    #[inline]
    pub const fn tag(&self) -> &'static str {
        match self {
            Self::RealRgbdCache { .. } => "real_rgbd_cache",
            Self::ManifestOffline { .. } => "manifest_offline",
            Self::PureOffline => "pure_offline",
        }
    }

    /// Selects [`Self::RealRgbdCache`] when `data_dir` contains both
    /// `manifest.json` and a `cache/rgbd` directory (and `force_offline` is
    /// false), otherwise selects [`Self::ManifestOffline`] when `manifest.json`
    /// is present, failing closed if `data_dir` lacks `manifest.json`.
    pub fn resolve_data_dir(
        data_dir: PathBuf,
        force_offline: bool,
    ) -> Result<Self, TrackingBenchError> {
        let manifest_path = data_dir.join("manifest.json");
        if !manifest_path.is_file() {
            return Err(TrackingBenchError::InvalidConfig(format!(
                "manifest.json not found in '{}'",
                data_dir.display()
            )));
        }
        if !force_offline && data_dir.join("cache").join("rgbd").is_dir() {
            Ok(Self::RealRgbdCache { data_dir })
        } else {
            Ok(Self::ManifestOffline { manifest_path })
        }
    }
}

/// Top-level configuration for [`run_tracking_benchmark`].
#[derive(Debug, Clone)]
pub struct TrackingBenchConfig {
    pub split: DatasetSplit,
    /// Explicit safety gate required to evaluate `DatasetSplit::LockedHoldout`.
    /// Defaults to `false` so holdout stays sealed throughout hillclimbing.
    pub unlock_holdout: bool,
    pub scene_source: TrackingSceneSource,
    pub cameras: Vec<CameraProfile>,
    pub scenarios: Vec<TrackingScenario>,
    pub trials_per_scenario: usize,
    pub seed: u64,
    pub domain_randomization: bool,
    pub ambient_temp_c: f64,
    pub axial_shift: AxialShiftPolicy,
    /// Run built-in cameras on [`profiles::verified::verified_profile_by_id`]
    /// physical plants (recorded in report provenance; `--compare` fails closed
    /// on mismatch).
    pub verified_profiles: bool,
    /// Fujifilm AF-C Custom Setting (`Set1..=Set5`, default `Set1`) passed to
    /// `stock_repro` on Fujifilm X-Processor 5 bodies.
    pub fuji_afc_set: FujiAfcCustomSet,
    /// Also evaluate `modular_tracker_only` and `modular_servo_only` factorized arms.
    pub include_modular: bool,
    /// Also evaluate causal physical `oracle_ceiling` arm for headroom analysis.
    pub include_oracle: bool,
    /// Optional validated `GRMK v1` (`NANO`, `SMALL`, `MED`) Stage-2 neural mask + re-ID heads.
    pub grmk_weights: Vec<LoadedGrmkWeights>,
    /// Fast inner-loop flag (recorded in report metadata; selects representative subset in CLI).
    pub quick: bool,
    pub threads: usize,
}

impl Default for TrackingBenchConfig {
    fn default() -> Self {
        Self {
            split: DatasetSplit::Train,
            unlock_holdout: false,
            scene_source: TrackingSceneSource::ManifestOffline {
                manifest_path: PathBuf::from("data/manifest.json"),
            },
            cameras: TRACKING_BENCH_CAMERAS.iter().map(|p| **p).collect(),
            scenarios: TrackingScenario::ALL.to_vec(),
            trials_per_scenario: DEFAULT_TRACKING_TRIALS_PER_SCENARIO,
            seed: DEFAULT_TRACKING_BENCH_SEED,
            domain_randomization: true,
            ambient_temp_c: 22.0,
            axial_shift: AxialShiftPolicy::Off,
            verified_profiles: false,
            fuji_afc_set: FujiAfcCustomSet::Set1,
            include_modular: false,
            include_oracle: true,
            grmk_weights: Vec::new(),
            quick: false,
            threads: default_tracking_bench_threads(),
        }
    }
}

impl TrackingBenchConfig {
    /// Builds the `< 5 s` release `--quick` inner-loop configuration across 4
    /// representative cameras and all 12 scenarios on `DatasetSplit::Train`.
    pub fn quick_train(scene_source: TrackingSceneSource) -> Self {
        Self {
            split: DatasetSplit::Train,
            unlock_holdout: false,
            scene_source,
            cameras: QUICK_TRACKING_CAMERAS.iter().map(|p| **p).collect(),
            scenarios: TrackingScenario::ALL.to_vec(),
            trials_per_scenario: QUICK_TRACKING_TRIALS_PER_SCENARIO,
            quick: true,
            ..Self::default()
        }
    }

    /// Validates configuration at the library boundary, failing closed on sealed
    /// `LockedHoldout` before any disk I/O or worker spawn.
    pub fn validate(&self) -> Result<(), TrackingBenchError> {
        if self.split == DatasetSplit::LockedHoldout && !self.unlock_holdout {
            return Err(TrackingBenchError::HoldoutSealed);
        }
        if self.cameras.is_empty() {
            return Err(TrackingBenchError::InvalidConfig(
                "at least one camera profile is required".to_owned(),
            ));
        }
        for cam in &self.cameras {
            cam.validate().map_err(|e| {
                TrackingBenchError::InvalidConfig(format!("invalid profile '{}': {e}", cam.id))
            })?;
        }
        if self.scenarios.is_empty() {
            return Err(TrackingBenchError::InvalidConfig(
                "at least one scenario is required".to_owned(),
            ));
        }
        if self.trials_per_scenario == 0 {
            return Err(TrackingBenchError::InvalidConfig(
                "trials_per_scenario must be >= 1".to_owned(),
            ));
        }
        if !self.ambient_temp_c.is_finite() || !(-30.0..=60.0).contains(&self.ambient_temp_c) {
            return Err(TrackingBenchError::InvalidConfig(
                "ambient_temp_c must be finite in [-30, 60]".to_owned(),
            ));
        }
        if self.threads == 0 || self.threads > 64 {
            return Err(TrackingBenchError::InvalidConfig(
                "threads must be in 1..=64".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Resolves the camera's nominal active AF readout rate (`60–240 Hz`) directly
/// from [`CameraProfile`], including `240 Hz` contrast-only Panasonic Lumix
/// GM1/GM5 readout and `120 Hz` Dual-Pixel / high-rate hybrid bodies.
pub fn native_af_readout_hz(profile: &CameraProfile) -> f64 {
    let s = profile.sensor();
    match profile.phase_detect().array() {
        Some(pa) => pa.tick_rate_hz.max(s.live_view_rate_hz).clamp(59.97, 240.0),
        None => {
            if s.max_contrast_rate_hz >= 200.0 {
                s.max_contrast_rate_hz.clamp(60.0, 240.0)
            } else {
                s.live_view_rate_hz.clamp(59.97, 240.0)
            }
        }
    }
}

/// Effective sensor frame rate (`Hz`) at scene `ev` (`EV100`), stepping down
/// physically in low light so photon integration stays within the frame period.
pub fn effective_readout_hz(profile: &CameraProfile, ev: f64) -> f64 {
    let native = native_af_readout_hz(profile);
    let min_hz = profile.sensor().min_live_view_rate_hz.clamp(7.5, 60.0);
    if ev >= 5.0 {
        native
    } else if ev >= 2.0 {
        native.min(120.0)
    } else if ev >= 0.0 {
        native.min(60.0)
    } else if ev >= -2.0 {
        native.min(45.0).max(min_hz)
    } else {
        native.min(20.0).max(min_hz)
    }
}

/// Canonical dynamic-suite frame count (`360..=600` frames at native `60–240 Hz`):
/// `360` frames at `60 Hz` (`6.0 s`), `480` frames at `120 Hz` (`4.0 s`), and
/// `600` frames at `240 Hz` (`2.5 s`). Because scenario trajectories advance in
/// normalized episode phase `tau = frame / (frame_count - 1)`, high-rate bodies
/// also experience correspondingly steeper real-time stress (e.g. `10.7 m/s` on
/// `erratic_sprint_and_stop`'s final sprint burst at `240 Hz` vs. `4.47 m/s` at
/// `60 Hz`) within the bounded `360..=600`-frame horizon.
pub fn dynamic_frame_count(profile: &CameraProfile) -> usize {
    let hz = native_af_readout_hz(profile);
    if hz >= 200.0 {
        600
    } else if hz >= 110.0 {
        480
    } else {
        360
    }
}

/// Canonical tap-anywhere shooting modes (`AF-S`, `AF-C`, `Full-Press Snap`).
pub const TAP_SHOOTING_MODES: [ShootingMode; 3] = ShootingMode::ALL;

pub use compare::{
    compare_reports, compute_composite, format_comparison_table, ArmComparisonRow,
    ComparisonReport, CompositeBreakdown, CompositeWeights, GateVerdict, GuardrailCheck,
    HillclimbGatePolicy, SliceDeltaRow, ID_P50_CAP_MS, RELOCK_P50_CAP_MS, SETTLE_P50_CAP_MS,
    SETTLE_P95_CAP_MS, SWAPS_PER_100_CAP, TAP_DRIFT_P95_CAP_PX,
};
pub use controllers::{
    CausalRoiRequest, CausalTrackingObs, CausalVisionObs, OracleTrackingController,
    OracleTrackingHint, TrackingAction, TrackingArmInfo, TrackingController, TrackingEpisodeCtx,
};
pub use report::{
    format_tracking_markdown, format_tracking_summary_table, load_report_json,
    quantile_imputed_capped, save_report_json, summarize_episodes, ArmReportRow, CameraReportRow,
    CameraScenarioRow, CrossoverModeRow, HeadroomOpportunity, ScenarioReportRow,
    StockReproDeltaRow, StockReproDescriptorRow, TapModeRow, TrackingBenchReport,
    TrackingScorecard,
};
pub use runner::{run_tracking_benchmark, run_tracking_benchmark_with_custom, CustomArmFactory};
pub use scorer::{
    box_iou, compute_z_buffered_visible_frac, score_episode_trace, DistractorKind, EpisodeMeta,
    EpisodeScore, FrameTraceRecord, GtDistractor, GtFrame, GtStopEvent, ObsFrame, RelockEvent,
    EVAL_REF_HEIGHT_PX, EVAL_REF_WIDTH_PX, LOSS_DEBOUNCE_FRAMES, VIS_OCCLUDED_THRESH,
};
pub use stock_repro_arm::{
    build_stock_camera_af, static_stock_profile_for, stock_descriptor_for_profile,
    stock_provenance_slug, StockAfFamily, StockObsAudit, StockReproTrackingController,
};
pub use world::{
    build_episode_specs, derive_trial_seed, ext_um_to_dist_m, load_tracking_scene_bank,
    EpisodeSpec, TrackingSceneBank, TrackingSceneEntry, LV_HEIGHT, LV_RGB_BYTES, LV_WIDTH,
    MAX_THERMAL_DUTY_PCT, THERMAL_WINDOW_MS,
};
