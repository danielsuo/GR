//! Typed domain errors for firmware loading, in-RAM patching, and Unicorn
//! `A7RTOS` emulation. No raw Unicorn FFI types cross this module boundary.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Classification of an illegal guest memory access trapped by Unicorn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryFaultKind {
    ReadUnmapped,
    WriteUnmapped,
    FetchUnmapped,
    ReadProtected,
    WriteProtected,
    FetchProtected,
}

/// Which stack guard redzone was corrupted during a guest call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RedzoneZone {
    AboveCallerSp,
    BelowStackFloor,
}

/// Errors loading or verifying a read-only unpacked Ricoh GR firmware image.
#[derive(Debug, Error)]
pub enum FirmwareError {
    #[error("failed to read firmware `{path}`: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error(
        "firmware `{model}` truncated: file is {file_len} bytes, need offset {offset:#x} + size {size:#x}"
    )]
    Truncated {
        model: &'static str,
        file_len: usize,
        offset: usize,
        size: usize,
    },
    #[error("firmware `{model}` A7RTOS SHA-256 mismatch: expected {expected}, got {actual}")]
    Sha256Mismatch {
        model: &'static str,
        expected: &'static str,
        actual: String,
    },
    #[error(
        "GR III / GR IIIx AF parity violation at VA {va:#010x}: gr3={gr3_byte:#04x}, gr3x={gr3x_byte:#04x}"
    )]
    ParityMismatch {
        va: u32,
        gr3_byte: u8,
        gr3x_byte: u8,
    },
}

/// Errors validating or applying a non-destructive in-RAM [`crate::PatchOverlay`].
#[derive(Debug, Error, PartialEq, Eq)]
pub enum PatchError {
    #[error("patch range [{addr:#010x}, {end:#010x}) lies outside allowed A7RTOS region")]
    OutsideAllowedRegion { addr: u32, end: u32 },
    #[error(
        "patch range [{addr:#010x}, {end:#010x}) hits protected A7RTOS boot/MMU fence ({zone})"
    )]
    ForbiddenZone {
        addr: u32,
        end: u32,
        zone: &'static str,
    },
    #[error("cave [{addr:#010x}, {end:#010x}) is not inside a verified A7RTOS cave window")]
    OutsideCaveWindow { addr: u32, end: u32 },
    #[error("misaligned {what} address {addr:#010x} (requires {required_align}-byte alignment)")]
    MisalignedAddress {
        what: &'static str,
        addr: u32,
        required_align: u32,
    },
    #[error("empty cave payload at {addr:#010x}")]
    EmptyPayload { addr: u32 },
    #[error(
        "cave at {addr:#010x} is not uniform 0x00/0xFF fill (byte at {bad_addr:#010x} is {found:#04x}, expected {expected:#04x})"
    )]
    CaveNotEmpty {
        addr: u32,
        bad_addr: u32,
        expected: u8,
        found: u8,
    },
    #[error(
        "overlapping patch range [{addr:#010x}, {end:#010x}) conflicts with [{existing_addr:#010x}, {existing_end:#010x})"
    )]
    OverlappingPatch {
        addr: u32,
        end: u32,
        existing_addr: u32,
        existing_end: u32,
    },
    #[error(
        "branch from {from_va:#010x} to {target_va:#010x} (delta {delta} B) exceeds {isa} limit [{min_delta}, {max_delta}]"
    )]
    BranchOutOfRange {
        isa: &'static str,
        from_va: u32,
        target_va: u32,
        delta: i64,
        min_delta: i64,
        max_delta: i64,
    },
    #[error("invalid SHA-256 hex digest `{digest}`")]
    InvalidDigestHex { digest: String },
    #[error("stock 4-byte digest mismatch at {addr:#010x}: expected {expected}, got {actual}")]
    StockDigestMismatch {
        addr: u32,
        expected: String,
        actual: String,
    },
}

/// Errors raised by the Unicorn `A7RTOS` harness before, during, or after a call.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum EmuError {
    #[error("emulator setup failed: {detail}")]
    Setup { detail: String },
    #[error("misaligned ARM entry address {entry:#010x} (must be 4-byte aligned, or set bit 0 for Thumb)")]
    MisalignedEntry { entry: u32 },
    #[error("invalid call specification: {detail}")]
    InvalidCallSpec { detail: String },
    #[error(
        "scratch arena exhausted: requested {requested} B (align {align}), remaining {remaining} B"
    )]
    ScratchExhausted {
        requested: u32,
        align: u32,
        remaining: u32,
    },
    #[error("illegal memory access ({kind:?}) at pc={pc:#010x}, addr={addr:#010x}, size={size}")]
    IllegalMemoryAccess {
        pc: u32,
        addr: u32,
        size: u32,
        kind: MemoryFaultKind,
    },
    #[error("instruction budget exceeded: limit={max_instructions}, last_pc={last_pc:#010x}")]
    InstructionBudgetExceeded { max_instructions: u64, last_pc: u32 },
    #[error("invalid or privileged trap instruction at pc={pc:#010x} ({reason})")]
    InvalidInstruction { pc: u32, reason: String },
    #[error(
        "unexpected memory write outside allowed ranges at pc={pc:#010x}, addr={addr:#010x}, size={size}"
    )]
    UnexpectedMemoryWrite { pc: u32, addr: u32, size: u32 },
    #[error(
        "AAPCS callee-saved register `{reg}` clobbered: expected {expected:#018x}, got {actual:#018x}"
    )]
    CalleeSavedClobbered {
        reg: &'static str,
        expected: u64,
        actual: u64,
    },
    #[error("stack pointer corrupted on return: expected {expected:#010x}, got {actual:#010x}")]
    StackPointerMismatch { expected: u32, actual: u32 },
    #[error(
        "CPSR invariant violated on return: expected {expected:#010x}, got {actual:#010x} (mask {mask:#010x})"
    )]
    CpsrInvariantViolated {
        expected: u32,
        actual: u32,
        mask: u32,
    },
    #[error(
        "stack guard redzone ({zone:?}) clobbered at {addr:#010x}: expected {expected:#010x}, got {actual:#010x}"
    )]
    StackRedzoneClobbered {
        zone: RedzoneZone,
        addr: u32,
        expected: u32,
        actual: u32,
    },
    #[error("execution halted at unexpected pc={actual:#010x} (expected return trampoline {expected:#010x})")]
    UnexpectedStopPc { expected: u32, actual: u32 },
    #[error("Unicorn engine error during `{op}`: {detail}")]
    Engine { op: &'static str, detail: String },
}
