//! Typed, fail-closed errors for the isolated Ricoh GR IV `v1.21` custom
//! firmware repacker, SquashFS 4.0 LZ4 overlay engine, safety auditor, and
//! `GR/ENABLE.CFG` opt-in kill-switch.

use crate::targets::ricoh_gr::PartitionKind;
use thiserror::Error;

/// Result alias for [`Gr4CfwError`].
pub type Result<T> = std::result::Result<T, Gr4CfwError>;

/// Fail-closed error returned by any Ricoh GR IV `v1.21` CFW boundary check.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum Gr4CfwError {
    #[error(
        "on-camera CFW flash staging is disabled at compile time (CFW_FLASH_STAGE_ENABLED = false)"
    )]
    FlashStageDisabled,

    #[error("input is not a Ricoh GR IV v1.21 firmware container: {0}")]
    UnsupportedTarget(String),

    #[error("{component} size mismatch: expected {expected} bytes, got {actual} bytes")]
    SizeMismatch {
        component: &'static str,
        expected: usize,
        actual: usize,
    },

    #[error("{component} exceeds hard limit: {actual} bytes > {limit} bytes")]
    LimitExceeded {
        component: &'static str,
        actual: usize,
        limit: usize,
    },

    #[error("{component} length {actual} is not aligned to {align} bytes")]
    UnalignedLength {
        component: &'static str,
        actual: usize,
        align: usize,
    },

    #[error("{component} SHA-256 mismatch: expected {expected}, got {actual}")]
    Sha256Mismatch {
        component: String,
        expected: String,
        actual: String,
    },

    #[error("{component} checksum mismatch: expected 0x{expected:08x}, got 0x{actual:08x}")]
    ChecksumMismatch {
        component: &'static str,
        expected: u32,
        actual: u32,
    },

    #[error("{component} checksum 0x{value:08x} is a firmware checksum-skip sentinel")]
    ChecksumSkipSentinel { component: &'static str, value: u32 },

    #[error("container framing error: {0}")]
    ContainerInvalid(String),

    #[error("numeric firmware version modified or mismatched: {0}")]
    VersionMismatch(String),

    #[error("RELC Type-2 LZSS stream violates silicon safety envelope: {0}")]
    RelcEnvelopeViolation(String),

    #[error(
        "compressed stream ({comp_len} B) must be strictly smaller than uncompressed stream ({uncomp_len} B) to avoid the updater cache-invalidate-only bypass"
    )]
    RelcNotStrictlySmaller { comp_len: usize, uncomp_len: usize },

    #[error("decode-back round-trip mismatch: {0}")]
    RoundTripMismatch(String),

    #[error("fenced partition {partition} violation: {reason}")]
    FencedPartitionViolation {
        partition: PartitionKind,
        reason: String,
    },

    #[error("partition layout error: {0}")]
    PartitionLayoutInvalid(String),

    #[error("PARTPARA validation error: {0}")]
    PartParaInvalid(String),

    #[error("RTOS L1 MMU validation error: {0}")]
    MmuInvalid(String),

    #[error("DspFwUpdate walk simulation failed: {0}")]
    UpdaterWalkFailed(String),

    #[error("invalid patch set: {0}")]
    PatchSetInvalid(String),

    #[error(
        "patch `{name}` (0x{start_va:08x}..0x{end_va:08x}) overlaps forbidden RTOS range `{fence}` (0x{fence_start:08x}..0x{fence_end:08x})"
    )]
    ForbiddenVaOverlap {
        name: String,
        start_va: u32,
        end_va: u32,
        fence: &'static str,
        fence_start: u32,
        fence_end: u32,
    },

    #[error("patch `{name}` pre-image mismatch at VA 0x{va:08x} (offset {offset} within hunk)")]
    PreImageMismatch {
        name: String,
        va: u32,
        offset: usize,
    },

    #[error("cave `{name}` target span is not all-zero at VA 0x{va:08x} (byte 0x{byte:02x})")]
    NonZeroCaveByte { name: String, va: u32, byte: u8 },

    #[error("unauthorized RTOS byte difference at VA 0x{va:08x}")]
    UnauthorizedRtosDiff { va: u32 },

    #[error("SquashFS 4.0 LZ4 error: {0}")]
    SquashfsInvalid(String),

    #[error("INITFS overlay rejected: {0}")]
    OverlayRejected(String),

    #[error("GR/ENABLE.CFG invalid: {0}")]
    EnableCfgInvalid(String),

    #[error("SD staging rejected: {0}")]
    SdStagingRejected(String),

    #[error("I/O error during {context}: {message}")]
    Io {
        context: &'static str,
        message: String,
    },
}

impl Gr4CfwError {
    pub(crate) fn io(context: &'static str, err: std::io::Error) -> Self {
        Self::Io {
            context,
            message: err.to_string(),
        }
    }
}
