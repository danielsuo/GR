//! Clean-room `#![no_std]`, zero-FP, zero-heap camera-agnostic AFNN v1 ARMv7-A Cortex-A7
//! NEON inference runtime and `AFNN` v1 asymmetric-QAT / Sparse-MoE container.
//!
//! # Architecture & safety boundary
//! - On `x86_64`, `wasm32`, and any build without `all(target_arch = "arm", feature = "neon")`,
//!   this entire module enforces `#![forbid(unsafe_code)]` and executes the exact
//!   integer scalar reference.
//! - On 32-bit ARM with `feature = "neon"` (matching [`crate::active_backend`];
//!   stable `rustc` does not expose `cfg(target_feature = "neon")` on 32-bit ARM),
//!   all `unsafe` is strictly isolated inside the private `ffi` submodule wrapping
//!   the 22 leaf kernels in `af/vision/asm/afnn_neon_a7.S` and the raw-asm
//!   AAPCS-VFP verifier `afnn_aapcs_check_call16` in `af/vision/asm/afnn_aapcs_check.S`.
//!   Every buffer length, pointer alignment, tile multiple, BCSR offset, shift
//!   offset, and weight overflow bound is validated in safe Rust before entering
//!   assembly.
//! - Zero floating-point types or instructions, zero `static mut`, zero heap
//!   allocation during parsing or inference (`AfnnBuilder` and `AlignedVec` are
//!   gated behind `feature = "alloc"`).
//!
//! # Overflow bounds (exact `0` LSB parity with `s8` activations in `[-128, 127]`)
//! - `K1a`, `K7a`, `K2a`, `K2b`, `K3c`, `U5a`: symmetric `w` in `[-127, 127]`;
//!   2-tap `s16` accumulation gives `2 * (-128) * (-127) = 32,512 <= 32,767`.
//! - `K4b`, `K4c`, `U3b`: `w` in `[-8, 7]`; `s16` flushed every `30` 8-lane steps
//!   (`K = 240`, or `15` 16-ch blocks): `30 * 128 * 8 = 30,720 <= 32,767`.
//! - `U0b`, `K7c`, `U3c`: ternary `TL2` (`g = 3`) `s8` LUT in `[-126, 126]`,
//!   1's-complement in `[-127, 126]`; `s16 -> s32` flushed every `G = 240` groups
//!   (`60` 4-group blocks): `240 * 128 = 30,720 <= 32,767`.
//! - `U1e`: binary `w1a8` (`g = 4`) `s8` LUT in `[-128, 127]`; `s16 -> s32`
//!   flushed every `G = 240` groups: `240 * 128 = 30,720 <= 32,767`.
//! - `U4d`: `DW3x3` `w` in `[-28, 28]`; `9 * 128 * 28 = 32,256 <= 32,767`.
//! - `U0a`: `u16` 1D cost volume with exact `u64` SSD (no overflow at `65535`).

#![cfg_attr(not(all(target_arch = "arm", feature = "neon")), forbid(unsafe_code))]

#[cfg(all(target_arch = "arm", feature = "neon"))]
mod ffi;

pub mod container;
pub mod kernels;
pub mod ops;

use thiserror::Error;

pub use crate::kernels::{requant_i8, vqrdmulh_s32, vqrshl_s32};
#[cfg(feature = "alloc")]
pub use container::{AfnnBuilder, AfnnBuilderConfig};
pub use container::{
    AfnnHeader, AfnnModel, DeltaRunCtx, ExpertSlot, InputShapeDesc, LayerDesc, ModelSlot, OpKind,
    PrecisionTag, RunReport, TensorDesc, TensorDtype, AFNN_FLAG_HAS_DELTA_CACHE,
    AFNN_FLAG_HAS_MOE_ROUTER, AFNN_HEADER_BYTES, LAYER_FLAG_DELTA_TILE_LOCAL,
    LAYER_FLAG_MOE_DISPATCH, TENSOR_FLAG_INPUT, TENSOR_FLAG_OUTPUT,
};
pub use ops::{
    Activation, ActivationKind, DeltaCacheState, DeltaDecision, DeltaFrameReq, KeyframeReason,
    PoolKind, UpsampleKind,
};

/// `AFNN` v1 4-byte container magic.
pub const AFNN_MAGIC: [u8; 4] = *b"AFNN";
/// `AFNN` v1 schema version.
pub const AFNN_VERSION: u16 = 1;
/// Wildcard `camera_id_hash` (`0`) accepting any validated `CameraProfile`.
pub const AFNN_CAMERA_ID_ANY: u32 = 0;
/// Hard resident RAM cap (`80 MiB`) covering container + arena + delta cache.
pub const AFNN_MAX_RAM_BYTES: usize = 80 * 1024 * 1024;
/// Required byte alignment for `AFNN` containers, payloads, and arena slices.
pub const AFNN_ALIGN: usize = 8;

/// Minimum symmetric `s8` weight for 2-tap `s16`-accumulating kernels.
pub const Q7_SYM_MIN: i8 = -127;
/// Maximum symmetric `s8` weight for 2-tap `s16`-accumulating kernels.
pub const Q7_SYM_MAX: i8 = 127;
/// Minimum signed 4-bit weight (`K4b`/`K4c`/`U3b`).
pub const W4_MIN: i8 = -8;
/// Maximum signed 4-bit weight (`K4b`/`K4c`/`U3b`).
pub const W4_MAX: i8 = 7;
/// Minimum `U4d` `s16`-accumulating `DW3x3` weight (`9 * 28 * 128 = 32,256`).
pub const W5_MIN: i8 = -28;
/// Maximum `U4d` `s16`-accumulating `DW3x3` weight (`9 * 28 * 128 = 32,256`).
pub const W5_MAX: i8 = 28;
/// Maximum canonical `TL2` (`g = 3`) LUT index (`0..=13`).
pub const TL2_MAX_IDX: u8 = 13;
/// `s16 -> s32` flush chunk size in groups for `U0b`, `K7c`, `U3c`, and `U1e`.
pub const TL2_CHUNK_GROUPS: usize = 240;
/// Maximum allowed `s32` requantization shift range (matches `VQRSHL.S32`).
pub const SHIFT32_MIN: i32 = -31;
/// Maximum allowed `s32` requantization shift.
pub const SHIFT32_MAX: i32 = 15;
/// Minimum allowed `s16` requantization shift (`U4d`, matches `VQRSHL.S16`).
pub const SHIFT16_MIN: i16 = -15;
/// Maximum allowed `s16` requantization shift (`U4d`).
pub const SHIFT16_MAX: i16 = 15;
/// Maximum `U5b` image dimension (`H, W <= 32760`) so `Q16` coordinates stay exact.
pub const U5B_MAX_DIM: usize = 32_760;
/// Mandatory temporal tile-delta dirty percentage forcing a full-frame keyframe.
pub const DELTA_DIRTY_KEYFRAME_PCT: u8 = 60;
/// Number of exported ARMv7-A NEON leaf kernels in `af/vision/asm/afnn_neon_a7.S`.
pub const NEON_LEAF_KERNEL_COUNT: usize = 22;

/// Typed error returned by `afnn` kernels, `AFNN` parsing, and execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum AfnnError {
    #[error("invalid AFNN magic header")]
    BadMagic,
    #[error("unsupported AFNN version {actual} (expected {expected})")]
    UnsupportedVersion { expected: u16, actual: u16 },
    #[error("AFNN CRC-32 mismatch: expected 0x{expected:08x}, computed 0x{actual:08x}")]
    CrcMismatch { expected: u32, actual: u32 },
    #[error("truncated AFNN buffer: need {needed} bytes, have {actual}")]
    Truncated { needed: usize, actual: usize },
    #[error("AFNN length mismatch: header declares {declared} bytes, have {actual}")]
    LengthMismatch { declared: usize, actual: usize },
    #[error("AFNN RAM budget {requested} bytes exceeds hard cap {cap} bytes")]
    RamCapExceeded { requested: u64, cap: usize },
    #[error("arena too small: need {needed} bytes, have {actual}")]
    ArenaTooSmall { needed: usize, actual: usize },
    #[error("arena offset/size overflow")]
    ArenaOverflow,
    #[error("unaligned offset {offset} (required alignment {align})")]
    UnalignedOffset { offset: usize, align: usize },
    #[error("unaligned buffer pointer (required alignment {align})")]
    UnalignedBuffer { align: usize },
    #[error("invalid shape or dimension parameter: {0}")]
    InvalidShape(&'static str),
    #[error("buffer too small for {name}: need {needed}, have {actual}")]
    BufferTooSmall {
        name: &'static str,
        needed: usize,
        actual: usize,
    },
    #[error("tensor index {index} out of bounds (count {count})")]
    InvalidTensorIndex { index: u16, count: u16 },
    #[error("invalid or mismatched tensor dtype {0}")]
    InvalidTensorDtype(u8),
    #[error("overlapping arena regions in layer {layer}")]
    TensorOverlap { layer: u16 },
    #[error("invalid op kind {0}")]
    InvalidOp(u8),
    #[error("invalid or unsupported precision tag {0}")]
    InvalidPrecision(u8),
    #[error("invalid activation kind {0}")]
    InvalidActivation(u8),
    #[error("invalid model slot {0}")]
    InvalidModelSlot(u8),
    #[error("invalid expert index {expert} (num_experts {count})")]
    InvalidExpert { expert: u16, count: u16 },
    #[error("invalid BCSR/sparse index metadata: {0}")]
    InvalidBcsr(&'static str),
    #[error("ShiftConv offset {offset} out of padded input bounds")]
    InvalidShiftOffset { offset: i32 },
    #[error("weight or LUT entry {value} outside [{min}, {max}]")]
    WeightOutOfRange { value: i32, min: i32, max: i32 },
    #[error("shift {value} outside [{min}, {max}]")]
    ShiftOutOfRange { value: i32, min: i32, max: i32 },
    #[error("invalid or reserved flags 0x{0:02x}")]
    InvalidFlags(u8),
    #[error("AFNN camera_id_hash 0x{expected:08x} does not match profile 0x{actual:08x}")]
    CameraIdMismatch { expected: u32, actual: u32 },
    #[error("AFNN tensor {tensor} shape mismatch: expected ({eh},{ew},{ec},{ed:?}), got ({ah},{aw},{ac},{ad:?})")]
    InputShapeMismatch {
        tensor: u16,
        eh: u16,
        ew: u16,
        ec: u16,
        ed: u8,
        ah: u16,
        aw: u16,
        ac: u16,
        ad: u8,
    },
    #[error("AFNN model slot mismatch: expected {expected}, got {actual}")]
    ModelSlotMismatch { expected: u8, actual: u8 },
    #[error("invalid temporal delta cache configuration: {0}")]
    InvalidDeltaConfig(&'static str),
    #[error("AAPCS-VFP callee-saved clobber in {kernel}: mask 0x{mask:08x}")]
    AapcsClobber { kernel: &'static str, mask: u32 },
}

/// 16-byte-aligned fixed-size byte buffer for stack/static `AFNN` arenas.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct AlignedBuf<const N: usize> {
    pub bytes: [u8; N],
}

impl<const N: usize> AlignedBuf<N> {
    /// Creates a zero-initialized 16-byte-aligned buffer.
    pub const fn zeroed() -> Self {
        Self { bytes: [0_u8; N] }
    }
}

/// Returns the largest 8-byte-aligned mutable subslice of `buf` (safe, zero `unsafe`).
pub fn align_slice_mut(buf: &mut [u8]) -> &mut [u8] {
    let off = buf.as_ptr().align_offset(AFNN_ALIGN);
    if off >= buf.len() {
        &mut []
    } else {
        &mut buf[off..]
    }
}

/// Returns the largest 8-byte-aligned immutable subslice of `buf` (safe, zero `unsafe`).
pub fn align_slice(buf: &[u8]) -> &[u8] {
    let off = buf.as_ptr().align_offset(AFNN_ALIGN);
    if off >= buf.len() {
        &[]
    } else {
        &buf[off..]
    }
}

/// Heap-backed 8-byte-aligned byte buffer implemented without `unsafe`.
#[cfg(feature = "alloc")]
pub struct AlignedVec {
    storage: alloc::vec::Vec<u8>,
    offset: usize,
    len: usize,
}

#[cfg(feature = "alloc")]
impl Clone for AlignedVec {
    fn clone(&self) -> Self {
        Self::from_slice(self.as_slice())
    }
}

#[cfg(feature = "alloc")]
impl AlignedVec {
    /// Allocates a zero-initialized buffer of `len` bytes with `>= 8`-byte alignment.
    pub fn zeroed(len: usize) -> Self {
        let storage = alloc::vec![0_u8; len.saturating_add(AFNN_ALIGN - 1)];
        let offset = storage.as_ptr().align_offset(AFNN_ALIGN);
        Self {
            storage,
            offset,
            len,
        }
    }

    /// Copies `src` into a newly allocated 8-byte-aligned buffer.
    pub fn from_slice(src: &[u8]) -> Self {
        let mut out = Self::zeroed(src.len());
        out.as_mut_slice().copy_from_slice(src);
        out
    }

    /// Returns the 8-byte-aligned slice of length `self.len()`.
    pub fn as_slice(&self) -> &[u8] {
        &self.storage[self.offset..self.offset + self.len]
    }

    /// Returns the 8-byte-aligned mutable slice of length `self.len()`.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.storage[self.offset..self.offset + self.len]
    }

    /// Returns the logical byte length.
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when `len == 0`.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Rounds `n` up to a multiple of `8`, returning `None` on overflow.
#[inline]
pub const fn align_up8(n: usize) -> Option<usize> {
    match n.checked_add(7) {
        Some(v) => Some(v & !7),
        None => None,
    }
}

/// Per-channel `s32` requantization parameters (`bias`, `mult`, `shift`, `zp_out`).
#[derive(Debug, Clone, Copy)]
pub struct Requant32<'a> {
    pub bias: &'a [i32],
    pub mult: &'a [i32],
    pub shift: &'a [i32],
    pub zp_out: i8,
}

impl Requant32<'_> {
    /// Validates slice lengths (`>= n`) and every `shift` in `[-31, 15]`.
    pub fn validate(&self, n: usize) -> Result<(), AfnnError> {
        check_len("rq.bias", self.bias.len(), n)?;
        check_len("rq.mult", self.mult.len(), n)?;
        check_len("rq.shift", self.shift.len(), n)?;
        for &s in &self.shift[..n] {
            if !(SHIFT32_MIN..=SHIFT32_MAX).contains(&s) {
                return Err(AfnnError::ShiftOutOfRange {
                    value: s,
                    min: SHIFT32_MIN,
                    max: SHIFT32_MAX,
                });
            }
        }
        Ok(())
    }
}

/// Compact per-channel `s16` requantization parameters for `U4d` (`6 B/ch`).
#[derive(Debug, Clone, Copy)]
pub struct Requant16<'a> {
    pub bias: &'a [i16],
    pub mult: &'a [i16],
    pub shift: &'a [i16],
    pub zp_out: i8,
}

impl Requant16<'_> {
    /// Validates slice lengths (`>= c`) and every `shift` in `[-15, 15]`.
    pub fn validate(&self, c: usize) -> Result<(), AfnnError> {
        check_len("rq16.bias", self.bias.len(), c)?;
        check_len("rq16.mult", self.mult.len(), c)?;
        check_len("rq16.shift", self.shift.len(), c)?;
        for &s in &self.shift[..c] {
            if !(SHIFT16_MIN..=SHIFT16_MAX).contains(&s) {
                return Err(AfnnError::ShiftOutOfRange {
                    value: i32::from(s),
                    min: i32::from(SHIFT16_MIN),
                    max: i32::from(SHIFT16_MAX),
                });
            }
        }
        Ok(())
    }
}

/// Exact scalar reference for ARMv7-A `VQRDMULH.S16`.
#[inline]
pub const fn vqrdmulh_s16(a: i16, b: i16) -> i16 {
    if a == i16::MIN && b == i16::MIN {
        return i16::MAX;
    }
    let prod = (a as i32) * (b as i32);
    ((prod + (1_i32 << 14)) >> 15) as i16
}

/// Exact scalar reference for ARMv7-A `VQRSHL.S16` with `shift` in `[-15, 15]`.
#[inline]
pub const fn vqrshl_s16(x: i16, shift: i8) -> i16 {
    debug_assert!(shift >= -15 && shift <= 15);
    if shift == 0 {
        x
    } else if shift < 0 {
        let r = (-shift) as u32;
        (((x as i32) + (1_i32 << (r - 1))) >> r) as i16
    } else {
        let s = (x as i32) << (shift as u32);
        if s > i16::MAX as i32 {
            i16::MAX
        } else if s < i16::MIN as i32 {
            i16::MIN
        } else {
            s as i16
        }
    }
}

#[inline]
pub(crate) const fn clamp_i8(v: i32) -> i8 {
    if v > 127 {
        127
    } else if v < -128 {
        -128
    } else {
        v as i8
    }
}

/// Exact fused `s32 -> s8` requantization matching the W3A/W3A+ NEON epilogue:
/// `vqadd.s8(vqmovn.s16(vqmovn.s32(vqrshl.s32(vqrdmulh.s32(vqadd.s32(acc, bias), mult), shift))), zp_out)`.
#[inline]
pub const fn requant_fused_s32(acc: i32, bias: i32, mult: i32, shift: i32, zp_out: i8) -> i8 {
    let ab = acc.saturating_add(bias);
    let pr = vqrdmulh_s32(ab, mult);
    let sh = vqrshl_s32(pr, shift as i8);
    clamp_i8(sh).saturating_add(zp_out)
}

/// Exact fused `s16 -> s8` requantization matching the `U4d` NEON epilogue:
/// `vqadd.s8(vqmovn.s16(vqrshl.s16(vqrdmulh.s16(vqadd.s16(acc, bias), mult), shift)), zp_out)`.
#[inline]
pub const fn requant_fused_s16(acc: i16, bias: i16, mult: i16, shift: i16, zp_out: i8) -> i8 {
    let ab = acc.saturating_add(bias);
    let pr = vqrdmulh_s16(ab, mult);
    let sh = vqrshl_s16(pr, shift as i8);
    clamp_i8(sh as i32).saturating_add(zp_out)
}

/// Exact `s32 -> s8` requantization adding `zp_out` in the `s32` domain before
/// saturating to `[-128, 127]` (used by standalone `OpKind::Requant`).
#[inline]
pub const fn requant_s32_exact(acc: i32, bias: i32, mult: i32, shift: i32, zp_out: i8) -> i8 {
    requant_i8(acc.saturating_add(bias), mult, shift as i8, zp_out)
}

/// Active `afnn` execution backend (`"armv7-neon"` or `"scalar-ref"`).
pub const fn backend() -> &'static str {
    crate::active_backend()
}

/// Enables or disables routing every ARMv7-A NEON leaf call through the raw-asm
/// `afnn_aapcs_check_call16` (`r4-r11`, `d8-d15`, `sp`) canary wrapper.
/// No-op on non-ARM / non-`neon` targets.
pub fn set_aapcs_guard(enabled: bool) {
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    ffi::set_aapcs_guard(enabled);
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    let _ = enabled;
}

/// Resets the AAPCS-VFP checked-call counter and per-kernel coverage bitmask.
pub fn reset_aapcs_stats() {
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    ffi::reset_aapcs_stats();
}

/// Snapshot of raw-asm AAPCS-VFP checks executed since the last reset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AapcsStats {
    /// Total leaf-kernel invocations wrapped by `afnn_aapcs_check_call16`.
    pub calls_checked: u32,
    /// Bitmask over the [`NEON_LEAF_KERNEL_COUNT`] (22) leaf kernels exercised.
    pub kernel_mask: u32,
}

/// Returns the current [`AapcsStats`] (always zero on non-ARM builds).
pub fn aapcs_stats() -> AapcsStats {
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    {
        ffi::aapcs_stats()
    }
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    {
        AapcsStats {
            calls_checked: 0,
            kernel_mask: 0,
        }
    }
}

#[inline]
pub(crate) fn check_len(name: &'static str, actual: usize, needed: usize) -> Result<(), AfnnError> {
    if actual < needed {
        Err(AfnnError::BufferTooSmall {
            name,
            needed,
            actual,
        })
    } else {
        Ok(())
    }
}

#[inline]
pub(crate) fn check_mul(a: usize, b: usize, msg: &'static str) -> Result<usize, AfnnError> {
    a.checked_mul(b).ok_or(AfnnError::InvalidShape(msg))
}

#[inline]
pub(crate) fn check_add(a: usize, b: usize, msg: &'static str) -> Result<usize, AfnnError> {
    a.checked_add(b).ok_or(AfnnError::InvalidShape(msg))
}

#[inline]
pub(crate) fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
pub(crate) fn read_i16_le(b: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
pub(crate) fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
pub(crate) fn read_i32_le(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
pub(crate) fn write_u32_le(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub(crate) fn write_i32_le(b: &mut [u8], off: usize, v: i32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub(crate) fn write_u64_le(b: &mut [u8], off: usize, v: u64) {
    b[off..off + 8].copy_from_slice(&v.to_le_bytes());
}
