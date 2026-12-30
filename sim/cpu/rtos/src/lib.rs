//! Vendor-agnostic Unicorn 2.1.5 ARM32 Cortex-A7 + VFPv4/NEON RTOS emulation
//! harness, non-destructive in-RAM patch overlay, and freestanding C++17
//! code-cave verifier, paired with isolated Ricoh GR target-family fixtures.
//!
//! ## Scope & Layering
//!
//! - **Reusable ARM32 RTOS harness infrastructure:** [`harness`] (`W^X` mapping,
//!   AAPCS callee-saved sentinels, stack redzones, instruction watchdog, MMIO
//!   stubs), [`patch`] (in-RAM-only `BL`/`BLX` overlay and cave-fill checks),
//!   [`error`], and the pluggable [`RtosAfStep`] differential bridge in
//!   [`sim_bridge`]. `unicorn-engine` (GPL) is confined strictly to this crate.
//! - **Target-specific fixtures ([`targets::ricoh_gr`]):** [`firmware`],
//!   [`af_functions`], [`gr4_trace`], and [`rgbd_bench`] (plus the Ricoh-specific
//!   `A7RTOS` memory-map/partition fences and differential suites) apply strictly
//!   to the Ricoh GR `ContainerVerifyAndRamTrial` family (`ricoh-gr-iii` `v2.21`,
//!   `ricoh-gr-iiix` `v1.71`, `ricoh-gr-iv` `v1.21`). Read-only and tether-only
//!   targets (Panasonic Lumix, Fujifilm X) register no RTOS firmware fixtures
//!   here. Existing top-level module paths and the `gr-sim-cpu-rtos` package
//!   name remain unchanged for stability.

pub mod af_functions;
pub mod error;
pub mod firmware;
pub mod gr4_trace;
pub mod harness;
pub mod patch;
pub mod rgbd_bench;
pub mod sim_bridge;

/// Target-scoped RTOS firmware fixture namespaces layered on top of the ARM32
/// emulation harness.
pub mod targets {
    /// Ricoh GR III `v2.21`, GR IIIx `v1.71`, and GR IV `v1.21` `A7RTOS`
    /// fixture modules (re-exported from the stable top-level paths).
    pub mod ricoh_gr {
        pub use crate::{af_functions, firmware, gr4_trace, rgbd_bench};
    }
}

pub use error::{EmuError, FirmwareError, MemoryFaultKind, PatchError, RedzoneZone};
pub use firmware::{
    firmware_dir_from_env, sha256_hex, A7RtosImage, A7RtosLayout, AddrRange, FirmwareModel,
    FirmwareSpec, Gr3ParityReport, ProjectId, GR_FW_DIR_ENV, PAGE_SIZE,
};
pub use gr4_trace::{
    crc32_ieee, decode_trace_ring, decode_trace_stream, Gr4AfTraceRingHeader, Gr4AfTraceV1,
    TraceDecodeError, TraceRingReport, TraceStreamReport,
};
pub use gr_fw_hooks as hooks;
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
