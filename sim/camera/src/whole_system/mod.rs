//! Camera-agnostic, causal, multi-frame whole-system autofocus & battery plant.
//!
//! Extends [`crate::LeadscrewPlant`] and [`crate::AnalyticDefocusOptics`] with:
//! - A `60–120 Hz` causal video-sequence loop (with EV-scaled integration when
//!   `T_exp` requires slower dim-light readout), explicit sensor/ISP readout
//!   delay, and shutter-release lag.
//! - Spatial RGB, metric-depth, subject, subject-extension, obstacle, and
//!   transient-occluder layers supporting fine `16×16` ROI pixel masks as well
//!   as coarse hardware ISP sub-tile grids (`8×8` and `4×4`).
//! - Inner-zone vs. outer-zone phase-detect coverage geometry, 33-tap
//!   multi-peak phase correlation curves (horizontal-line blindness, 2-peak
//!   periodic stripe aliasing, extreme-defocus blur saturation), and
//!   EV-dependent photon shot + read noise.
//! - Strict causal/oracle separation: [`CausalFrameObs`] and [`IdleGateTick`]
//!   contain zero ground-truth depth, velocity, obstacle labels, or per-unit
//!   domain-randomization tolerances. [`OracleSideInfo`] is strictly separate
//!   for eval-side `is_oracle: true` reference adapters.
//! - Exact per-camera SI-mJ CPU, motor, and idle-preview energy accounting and
//!   CIPA DC-002 battery shots-per-charge estimation across all 8 built-in
//!   camera profiles (plus custom `.toml` profiles).

#![forbid(unsafe_code)]

mod battery;
mod plant;
mod scene;

/// Side length of the canonical fine ROI mask grid (`16×16`).
pub const ROI_MASK_SIDE: usize = 16;
/// Total cell count of the canonical fine ROI mask grid (`256`).
pub const ROI_MASK_CELLS: usize = ROI_MASK_SIDE * ROI_MASK_SIDE;
/// Number of symmetric lags in [`PhaseCorrCurve33`] (`-16..=+16`).
pub const CORR_TAPS: usize = 33;
/// Half-span of [`PhaseCorrCurve33`] in integer tap steps.
pub const CORR_HALF_TAPS: usize = CORR_TAPS / 2;
/// Maximum candidate peaks extracted from a single phase correlation curve.
pub const MAX_PHASE_PEAKS: usize = 3;
/// Maximum causal inner-zone cross-zone phase anchors sampled per frame.
pub const MAX_CROSS_ZONE_ANCHORS: usize = 4;
/// Width of the causal defocused/noisy live-view RGB thumbnail (`px`).
pub const THUMB_W: usize = 32;
/// Height of the causal defocused/noisy live-view RGB thumbnail (`px`).
pub const THUMB_H: usize = 24;
/// Side length of the causal defocused/noisy ISP AF-ROI RGB8 crop (`32×32 px`).
pub const ROI_CROP_SIDE: usize = 32;
/// Exact SI conversion from milliwatt-hours to millijoules (`1 mWh = 3.6 J = 3,600 mJ`).
pub const MWH_TO_MJ: f64 = 3_600.0;
/// Standard CIPA DC-002 inter-shot live-view cycle duration (`s`).
pub const CIPA_INTER_SHOT_S: f64 = 30.0;
/// Minimum post-trigger firmware decision floor (`ms`).
pub const MIN_S1_DECISION_MS: f64 = 1.0;

pub use battery::{
    BatteryProvenance, BatterySpec, EnergyLedger, EnergyPhase, PowerMode, ShotEnergyEstimate,
};
pub use plant::{
    curve_to_pdaf_zone, CausalFrameObs, CrossZoneAnchorObs, EpisodePhase, FrameRequest,
    IdleGateTick, MaskedOpticalRead, MotionSample, MotionTraceSummary, OracleSideInfo,
    PhaseCorrCurve33, PhasePeak, PlantSafetyAudit, TileOpticalRead, UnitToleranceDr,
    WholeSystemMoveReceipt, WholeSystemPlant, WholeSystemPlantConfig,
};
pub use scene::{
    clamp_roi_xyxy, default_inner_anchor_points, ray_cosine_at_norm, roi_center, roi_iou,
    CarryMotionSpec, MaskGranularity, ObstacleSpec, RaiseMotionSpec, ReframeSpec, RoiMask,
    SceneLayerKind, SceneSnapshot, SubjectExtensionSpec, TextureOverride, TexturePatch16,
    TransientOccluder, VideoSceneSpec,
};
