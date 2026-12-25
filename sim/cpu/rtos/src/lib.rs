//! Unicorn 2.1.5 ARM32 Cortex-A7 + VFPv4/NEON `A7RTOS` function emulator,
//! non-destructive in-RAM patch overlay, freestanding C++17 code-cave verifier,
//! and pluggable [`RtosAfStep`] differential bridge for Ricoh GR III `v2.21`,
//! GR IIIx `v1.71`, and GR IV `v1.21`.

pub mod af_functions;
pub mod error;
pub mod firmware;
pub mod gr4_trace;
pub mod harness;
pub mod patch;
pub mod rgbd_bench;
pub mod sim_bridge;

pub use error::{EmuError, FirmwareError, MemoryFaultKind, PatchError, RedzoneZone};
pub use firmware::{
    firmware_dir_from_env, sha256_hex, A7RtosImage, A7RtosLayout, AddrRange, FirmwareModel,
    FirmwareSpec, Gr3ParityReport, ProjectId, GR_FW_DIR_ENV, PAGE_SIZE,
};
pub use gr4_trace::{
    crc32_ieee, decode_trace_ring, decode_trace_stream, Gr4AfTraceRingHeader, Gr4AfTraceV1,
    TraceDecodeError, TraceRingReport, TraceStreamReport,
};
pub use gr_af_hooks as hooks;
pub use harness::{
    CallOutcome, CallSpec, MemoryWriteRecord, MmioStub, RtosHarness, StubAction, StubHit,
    CALLER_SP_VA, DEFAULT_MAX_INSTRUCTIONS, HEAP_BASE_VA, HOOK_RAM_BASE_VA, REDZONE_BYTES,
    RETURN_TRAMPOLINE_VA, SCRATCH_BASE_VA, STACK_BASE_VA,
};
pub use patch::{
    encode_branch_link, AppliedOverlay, AppliedPatchRecord, PatchOverlay, PatchRecordKind,
};
pub use rgbd_bench::{
    analyze_sad_curve, export_zaf_train_val_dataset, format_unicorn_markdown_report,
    quantize_pdaf_tile_u16, run_unicorn_fixture_smoke, run_unicorn_rgbd_benchmark,
    ArmExecutionSummary, BenchSplit, CaveArtifactSummary, LimiterPreset, QuantizedPdafTile,
    RtosBenchError, RtosRgbdConfig, SadCurveSummary, SwLimiterEvalReport, UnicornArmReport,
    UnicornBodyReport, UnicornRgbdReport, ZafGatingMetrics, ZafTrainValDataset, ZafTrainingSample,
    ZAF_BLACK_PEDESTAL_ADU, ZAF_WAVEFORM_BITS, ZAF_WAVEFORM_MAX_ADU,
};
pub use sim_bridge::{
    run_ab_pair, run_differential_suites, DiffCaseReport, DiffError, DiffSuiteFilter,
    DiffSuiteReport, DifferentialReport, RtosAfStep, StepMeasurement, SwFocusLimiterAfStep,
    SwFocusLimiterStepInput, SwFocusLimiterStepOutput, ZafContrastAfStep, ZafStepInput,
    ZafStepOutput,
};
