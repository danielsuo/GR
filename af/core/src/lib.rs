//! Camera-agnostic `#![no_std]` autofocus research core.
//!
//! Zero dependency on firmware (`fw/*`) or simulator (`sim/*`) crates, zero `unsafe` code,
//! and optional `alloc` / `std` / `embedded-abi` features:
//! - [`profile`] & [`profiles`]: unit-explicit [`CameraProfile`] (`BodySpec`, `LensSpec`,
//!   `SensorSpec`, `PhaseDetectSpec`, `ActuatorSpec`, `ImuSpec`, `ComputeEnvelope`,
//!   `OperatingMode`, `OperatingKnob`) plus validated `const` presets mirroring `af/profiles/*.toml`.
//! - [`types`] & [`controller`]: closed-loop `AfController` trait, `BaselineAfController`, and
//!   phase + contrast/DfD + belief + backlash-aware `HybridAfController`.
//! - [`cdaf2d`]: `#![no_std]` 2D directional contrast & multi-zone focus-value helpers.
//! - [`readout`], [`ladder`], & [`frontier`]: multi-rate sensor readout & photon-budget models,
//!   lock-free vision seqlock decoder, raw `u16` split-pupil phase-strip pyramid correlator,
//!   ablation ladder, and fixed-point zero-FP/zero-heap `FrontierController`.

#![no_std]
#![cfg_attr(not(feature = "embedded-abi"), forbid(unsafe_code))]
#![cfg_attr(feature = "embedded-abi", deny(unsafe_code))]

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub mod bayes;
#[cfg(feature = "alloc")]
pub mod cdaf2d;
#[cfg(feature = "alloc")]
pub mod controller;
pub mod frontier;
#[cfg(feature = "alloc")]
pub mod ladder;
pub mod math;
pub mod profile;
pub mod profiles;
pub mod readout;
pub mod stock_repro;
pub mod types;
pub mod whole_system;

pub use bayes::{
    expected_laplace_dist_gain_um, gauss_band_prob, gauss_central_prob, lorentz_peak_um,
    student_t4_central_prob, student_t4_two_sided_tail, AfqwFusionConfig, AfqwFusionDecision,
    AfqwFusionStats, AfqwHeadKind, AfqwLikelihoodKind, AfqwObservation, AfqwSceneSignature,
    BayesAfConfig, BayesBeliefSnapshot, BayesLevers, BayesPosterior1D, ConjBracketLockInfo,
    ConjBracketMode, ConjDfdObs, ConjSceneObs, ConjScheduleConfig, ConjSpObs, ConjStats,
    ConjugatePosterior, DarkStackFlushReason, DarkStackObs, DarkStackWindow, DfdPoseCtx,
    FrameOcclusionCues, HeteroscedasticUpdate, NeuralCommitGuard, NeuralGuardStats,
    NeuralPolicyHint, ObsCalContext, ObsCalibrator, ObsCalibratorSet, ObsEvBucket, ObsRoiZone,
    OnlineDrCal, OnlineDrCalSnapshot, OnlineDrCalStep, PhaseTapUpdate, PolicyCalibrator,
    PolicyZonePlatt, PosteriorSummary, PreS1ParkMode, PreS1ParkPrior, PreS1ParkStats,
    PreS1SceneCandidate, PreS1SceneQuality, PreS1ShrinkageConfig, PreS1ShrinkageResult,
    SeparateBeliefChannels, SpPoseCtx, AFQW_ON_S1_SIGMA_HARD_CAP_UM, AFQW_SCENE_SIG_CELLS,
    CONJ_FG_TILES, MAX_CONJ_BRACKET_PTS, MAX_DARK_STACK_K, OBS_CAL_EV_BUCKETS, OBS_CAL_MAX_KNOTS,
    OBS_CAL_ROI_ZONES,
};
#[cfg(feature = "alloc")]
pub use bayes::{BayesAfController, PreS1ParkObs, PreS1SceneMoveReq};
#[cfg(feature = "alloc")]
pub use controller::*;
pub use frontier::*;
#[cfg(feature = "alloc")]
pub use ladder::*;
pub use profile::*;
pub use profiles::{profile_by_id, ALL_CAMERA_PROFILES};
pub use readout::*;
pub use stock_repro::{
    FujiAfcCustomSet, FujiDetectMode, FujiEyeSelect, FujiModel, FujiReleasePriority,
    FujiSubjectClass, FujiXProc5StockAf, FujiZoneSwitch, PanasonicBody, PanasonicOneAreaSize,
    PanasonicVenusStockAf, PanasonicZoom, RefCompactCdafStockAf, RefDualPixelStockAf,
    RicohFaceMode, RicohFocusLimiter, RicohGrStockAf, RicohModel, RicohSsdTracker, RicohTouchAf,
    StockAfConfig, StockAfDescriptor, StockAreaMode, StockAspectRatio, StockCameraAf,
    StockDetection, StockFocusMode, StockFrameObs, StockLumaGrid, StockProvenance, StockRoi,
    StockSnapDistance, StockStepOutput, StockSubjectPart,
};
pub use types::*;
pub use whole_system::{
    estimate_two_frame_masked_dfd, fuse_cross_zone_anchors, reduce_masked_contrast,
    reduce_masked_contrast_centered, reduce_masked_phase, reduce_masked_phase_centered,
    resolve_multi_peak_phase, AfcContrastObs, AfcFrameInput, AfcOpticalObs, AfcState,
    AfcStepOutput, ContinuousAfConfig, ContinuousAfServo, ContinuousAfStats, ContrastCellObs,
    CooperativeFusionInput, CooperativeFusionOutput, CooperativeOpticalFuser,
    CrossZoneFusionResult, CrossZonePhaseAnchor, FullPressSnapConfig, FullPressSnapInput,
    FullPressSnapResolver, FusionSource, IdlePowerMode, MaskSupportStatus, MaskWeights,
    MaskedContrastReduction, MaskedDfdEstimate, MaskedPhaseReduction, MultiPeakContext,
    MultiPeakPhaseObs, MultiPeakResolution, PhaseCellObs, PhasePeakCandidate, ReframeMemory,
    ReframeProjection, SizeDistanceBackup, SnapDecisionKind, SnapFallbackReason, SnapResolution,
    Stage3FusionConfig, TrackStatus, TrackedSnapEstimate, WakeRestConfig, WakeRestDecision,
    WakeRestEnergyLedger, WakeRestGate, WakeRestObs, WakeRestOutput, WakeRestTarget,
    MASK_GRID_MAX_CELLS, MASK_GRID_MAX_SIDE, MAX_CROSS_ZONE_ANCHORS, MAX_MASKED_DARK_STACK,
    MAX_PHASE_PEAKS,
};
