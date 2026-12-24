//! World simulation for Ricoh GR autofocus evaluation: 14-regime exhaustive
//! scene generator (lighting/SNR, optical/geometry traps, motion/control traps),
//! `ForwardOpticsEvaluator` & `FocusBracketReplay` seams, `AfTraceRecord` /
//! `DngBracketSweep` JSONL replay & calibration, and the `data/manifest.json`
//! loader seam.

mod manifest;
mod scenario;
mod trace;

pub use gr_sim_camera::{AnalyticDefocusOptics, ForwardOpticsEvaluator, OpticsSample};
pub use manifest::{DataManifest, DatasetSplit, ManifestEntry, ManifestError};
pub use scenario::{RegimeCategory, ScenarioKind, TrialScene};
pub use trace::{
    calibrate_from_bracket, read_jsonl, replay_bracket, replay_trace, write_jsonl, AfTraceRecord,
    BracketCalibration, BracketReplayOutcome, DngBracketPoint, DngBracketSweep, FocusBracketReplay,
    TraceError, TraceReplayStep,
};
