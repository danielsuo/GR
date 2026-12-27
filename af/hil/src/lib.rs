#![forbid(unsafe_code)]

//! Camera-agnostic tethered hardware-in-the-loop (`af/hil`) autofocus engine.
//!
//! This crate is 100% camera-general and contains zero vendor firmware addresses,
//! partition tables, register offsets, GPL emulator dependencies, or raw socket/HTTP
//! stacks. Camera-specific firmware/daemon targets live outside `af/` (e.g. under
//! `fw/hil/<target>/`) and plug into [`TetherTransport`] and [`rpc`].
//!
//! Core layers:
//! - [`transport`]: Unified [`TetherTransport`] trait, [`DeviceCaps`] across
//!   `Tier 0` (stock PTP/HTTP/gPhoto2/V4L2), `Tier 1` (zero-flash RAM agent +
//!   `< 50 ms` model/tune hot-swap + hardware-timer bench), and `Tier 2` (exact
//!   actuator stepping + raw phase/LV/trace streaming + Stock-vs-Candidate switch).
//! - [`rpc`]: Compact IEEE-CRC32-framed `af-hil-rpc` v1 codec over any `Read + Write`
//!   byte stream (USB-C CDC-ACM serial, Wi-Fi stream, UNIX socket, pipe, or duplex).
//! - [`safety`]: Non-bypassable [`GuardedTransport<T>`] parameterized by declarative
//!   [`SafetyLimits`] (with per-lens interchangeable-lens overrides & strict TOML loader).
//! - [`bracket`]: Self-labeled bidirectional focus-bracket oracle (`<= 0.35` step RMSE,
//!   IMU + shape motion rejection, `af/data`-compatible `valid_mask` shards).
//! - [`sysid`]: `< 30`-sweep per-body system ID (backlash, phase slope, zero-point,
//!   aperture focus shift, read noise; clean CDAF-only & low-lash VCM degradation,
//!   plus lens-swap calibration invalidation).
//! - [`hillclimb`]: Safe interleaved `Stock`-vs-`Candidate` trust-region Pareto
//!   hill-climber (`<= 60` tethered trials, `0` shutter wear, auto-revert on fault).
//! - [`panasonic_wifi`]: Protocol-level, zero-flash, trait-based Panasonic Lumix
//!   stock Wi-Fi `cam.cgi` codec, UDP MJPEG frame-header parser, and
//!   [`TetherTransport`] adapter (abstracted behind `CamCgiClient`; zero raw
//!   sockets or hand-rolled HTTP stacks).
//! - [`sim`]: Deterministic multi-camera physics [`SimTransport`] testbed.

pub mod bracket;
pub mod hillclimb;
pub mod panasonic_wifi;
pub mod rpc;
pub mod safety;
pub mod sim;
pub mod sysid;
pub mod toml_lite;
pub mod transport;

pub use bracket::{
    fit_through_focus_lorentzian, run_focus_bracket, write_dataset_shard, BracketConfig,
    BracketResult, DatasetShardManifest, LorentzianFit, SelfLabeledGt, SelfLabeledRecord,
    SensorObsRecord, SweepDirection, VALID_AF_TRACE, VALID_GT_BACKLASH, VALID_GT_PEAK_STEP,
    VALID_IMU_GYRO, VALID_LV_LUMA_PATCH, VALID_LV_SHARPNESS, VALID_PHASE_DISPARITY,
    VALID_PHASE_STRIP, VALID_RAW_ANCHOR,
};
pub use hillclimb::{
    build_trial_suite, compute_2d_hv, evaluate_tune_on_suite, run_hillclimb, summarize_pareto,
    HillClimbConfig, HillClimbReport, HillClimbStep, ParetoMetrics,
};
pub use rpc::{
    duplex_pair, encode_frame, read_frame, write_frame, FrameKind, PipeReader, PipeWriter,
    RpcClient, RpcFrame, RpcOp, RpcServer, MAX_RPC_PAYLOAD_BYTES, RPC_HEADER_BYTES, RPC_MAGIC,
    RPC_TRAILER_BYTES, RPC_VERSION,
};
pub use safety::{
    h_fs12032_zone_for_focal_mm, CameraHilProfile, GuardedTransport, LensSafetyProfile,
    MftZoomZone, SafetyAudit, SafetyLimits, H_FS12032_MFD_TELE_M, H_FS12032_MFD_WIDE_M,
    H_FS12032_STROKE_MAX_STEPS, H_FS12032_STROKE_MIN_STEPS, H_FS12032_ZOOM_ZONES,
};
pub use sim::{BodyTolerance, SimFaults, SimScene, SimTransport};
pub use sysid::{
    identify_body, BodyCalibration, CalibrationStamp, PhaseCalStatus, SysIdConfig, MAX_SYSID_SWEEPS,
};
pub use transport::{
    ActuatorKind, AfTraceBlob, AttachedLensInfo, BenchReceipt, BenchRequest, CapabilityFlags,
    ColorFilterKind, ControllerSlot, DeviceCaps, DeviceHealth, HotSwapPayload, HotSwapReceipt,
    HotSwapSlot, LinkKind, LiveSnapshot, LiveViewObs, PhaseSensorKind, PhaseStripObs,
    RawStillAnchor, SafetyViolationKind, StepReceipt, TetherError, TetherTier, TetherTransport,
    TrialOutcome, TrialRequest, TuneVector,
};
