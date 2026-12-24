//! World simulation for Ricoh GR autofocus evaluation: 14-regime exhaustive
//! scene generator (lighting/SNR, optical/geometry traps, motion/control traps),
//! `ForwardOpticsEvaluator` & `FocusBracketReplay` seams, `AfTraceRecord` /
//! `DngBracketSweep` JSONL replay & calibration, and the `data/manifest.json`
//! loader seam.

mod manifest;
mod rgbd;
mod scenario;
mod trace;

pub use gr_sim_camera::{AnalyticDefocusOptics, ForwardOpticsEvaluator, OpticsSample};
pub use manifest::{
    BackgroundRoi, CalibrationRef, CameraIntrinsics, CiFixture, DataManifest, DatasetSplit,
    HumanBox, HumanSceneEntry, ManifestError, PdafZoneTag, RadianceMetadata, RgbdSceneEntry,
    SplitCounts, SplitPolicy, TargetRoi, MANIFEST_SCHEMA_VERSION,
};
pub use rgbd::{
    apply_specular_boost, build_planar_patch, ci_fixture_rgb8_64x64, fnv1a_64, linear_to_srgb_u8,
    load_ci_fixture_patch, load_png_rgb8, load_rgbd_scene_patch, rgbd_cache_present,
    srgb_u8_to_linear, write_rgb_png, PlanarPatchInput, RgbdError, RgbdPatchData,
    DEFAULT_SPECULAR_THRESHOLD_LINEAR, DEPTH_FORMAT_F32_LE, TRANSFER_SRGB,
};
pub use scenario::{RegimeCategory, ScenarioKind, TrialScene};
pub use trace::{
    calibrate_from_bracket, read_jsonl, replay_bracket, replay_trace, write_jsonl, AfTraceRecord,
    BracketCalibration, BracketReplayOutcome, DngBracketPoint, DngBracketSweep, FocusBracketReplay,
    TraceError, TraceReplayStep,
};
