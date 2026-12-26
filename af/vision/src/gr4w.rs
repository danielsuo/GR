//! Camera-agnostic, `#![no_std]`, zero-heap, fail-closed `GR4W` signed-`s8`
//! (`zp = 0`) container loader and integer execution bridge.
//!
//! Supports both `GR4W` revisions sharing the 64-byte header, IEEE 802.3
//! CRC-32 at `[12..16]`, strict `zp = 0` symmetric signed-`s8` activations,
//! `80 MiB` [`AFNN_MAX_RAM_BYTES`] cap, and `K <= 16` Sparse-MoE:
//!
//! - **`GR4W v1`** ([`Gr4wV1Pack`]): multi-expert JSON-indexed layer weight-bank
//!   archive (`w8`, `w5`, `w4`, 2-bit ternary, dense or `4×1` output-block BCSR,
//!   `bias_i32` / `mult_q31` / `shift_s8`), executing exact
//!   `vqrdmulh_s32` + `vqrshl_s32` `s8 -> s8` (`[-127, 127]`) layers.
//! - **`GR4W v2`** ([`Gr4wModel`]): compact binary executable NHWC DAG with
//!   exact post-QAT BN-folded signed Q31 requantization, per-output-channel
//!   `1×4` / `1×12` BCSR, `U4a` zero-MAC `ShiftConv2d` (with optional folded
//!   BN), separable `1×5`/`5×1` depthwise convs, `U5a` `1`-of-`K` MoE routing,
//!   and `U5` `16×16` temporal tile-delta execution (`>= 60%` dirty, `1`-in-`10`,
//!   and expert-switch mandatory keyframes).
//!
//! This module enforces `#![forbid(unsafe_code)]`; on ARMv7 with `feature =
//! "neon"`, it dispatches directly through the safe validated wrappers in
//! [`crate::afnn::kernels`] (`k1a_pw_q7x8`, `k1a_pw_q7x8_i32`,
//! `k4c_w4a8_unpack`, `u5a_moe_router_s8`) with a bit-exact portable scalar
//! fallback on all other targets.

#![forbid(unsafe_code)]

mod exec;
mod v1;
mod v2;

pub use exec::{
    Gr4wDeltaBufs, Gr4wDeltaStats, Gr4wDfdOut, Gr4wPolicyOut, Gr4wSceneOut, Gr4wSpOut,
    Gr4wWorkspaceMut,
};
#[cfg(feature = "alloc")]
pub use exec::{Gr4wDeltaCache, Gr4wWorkspace};
pub use v1::{Gr4wV1Layer, Gr4wV1Pack, Gr4wV1Prec, Gr4wV1Slot, GR4W_V1_MAX_LAYERS};
pub use v2::{Gr4wModel, Gr4wModelKind, Gr4wOpKind, Gr4wRqMode, Gr4wSlotDesc, Gr4wWeightFmt};

use crate::afnn::container::compute_afnn_crc32;
use crate::afnn::{
    requant_fused_s32, vqrdmulh_s32, vqrshl_s32, AfnnError, AFNN_ALIGN, AFNN_MAX_RAM_BYTES,
    SHIFT32_MAX, SHIFT32_MIN,
};
use crate::afqw::AfqwError;
use thiserror::Error;

/// 4-byte container magic (`b"GR4W"`).
pub const GR4W_MAGIC: [u8; 4] = *b"GR4W";
/// Fixed 64-byte header size for both `GR4W v1` and `GR4W v2`.
pub const GR4W_HEADER_BYTES: usize = 64;
/// Maximum Sparse-MoE expert count (`K <= 16`).
pub const GR4W_MAX_EXPERTS: usize = 16;
/// Header flag: container holds `K > 1` Sparse-MoE experts.
pub const GR4W_FLAG_HAS_MOE: u16 = 1 << 0;
/// Header flag: container supports `U5` temporal tile-delta execution.
pub const GR4W_FLAG_HAS_DELTA: u16 = 1 << 1;
/// Header flag (`v2` only): single-frame split-pupil mode (masks temporal meta).
pub const GR4W_FLAG_G1_SINGLE_FRAME: u16 = 1 << 2;
/// Maximum left shift for `GR4W v2` `Q16.16` post-bias requantization.
pub const GR4W_Q16_SHIFT_MAX: i32 = 30;
/// Fixed-point `Q16.16` unit scale (`65536.0`).
pub(crate) const Q16_SCALE: f64 = 65_536.0;
pub(crate) const Q16_INV_F32: f32 = 1.0 / 65_536.0;

/// Typed error returned by `GR4W` parsing and execution (zero panics).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum Gr4wError {
    #[error("invalid GR4W magic")]
    BadMagic,
    #[error("unsupported GR4W version {0}")]
    UnsupportedVersion(u16),
    #[error("GR4W CRC-32 mismatch: expected 0x{expected:08x}, actual 0x{actual:08x}")]
    CrcMismatch { expected: u32, actual: u32 },
    #[error("truncated GR4W buffer: need {needed}, have {actual}")]
    Truncated { needed: usize, actual: usize },
    #[error("GR4W length mismatch: declared {declared}, actual {actual}")]
    LengthMismatch { declared: usize, actual: usize },
    #[error("GR4W RAM budget {requested} exceeds cap {cap}")]
    RamCapExceeded { requested: u64, cap: usize },
    #[error("unaligned GR4W offset or size {0}")]
    Unaligned(usize),
    #[error("invalid GR4W header: {0}")]
    InvalidHeader(&'static str),
    #[error("invalid GR4W JSON metadata: {0}")]
    InvalidJson(&'static str),
    #[error("non-zero quantization zero-point forbidden in GR4W")]
    NonZeroPoint,
    #[error("invalid GR4W layer or op: {0}")]
    InvalidLayer(&'static str),
    #[error("invalid GR4W BCSR metadata: {0}")]
    InvalidBcsr(&'static str),
    #[error("GR4W weight or code out of range: {0}")]
    WeightOutOfRange(i32),
    #[error("GR4W shift out of range: {0}")]
    ShiftOutOfRange(i32),
    #[error("GR4W index out of bounds: {0}")]
    IndexOutOfBounds(&'static str),
    #[error("GR4W buffer too small for {name}: need {needed}, have {actual}")]
    BufferTooSmall {
        name: &'static str,
        needed: usize,
        actual: usize,
    },
    #[error("GR4W model kind mismatch")]
    KindMismatch,
    #[error("non-finite GR4W input or parameter")]
    NonFinite,
    #[error("AFNN kernel error: {0}")]
    Afnn(#[from] AfnnError),
}

impl From<AfqwError> for Gr4wError {
    fn from(e: AfqwError) -> Self {
        match e {
            AfqwError::InvalidJson(msg) => Self::InvalidJson(msg),
            _ => Self::InvalidJson("malformed JSON token"),
        }
    }
}

#[inline]
pub(super) fn rd_u16(b: &[u8], off: usize) -> Result<u16, Gr4wError> {
    let s = b
        .get(off..off.saturating_add(2))
        .ok_or(Gr4wError::Truncated {
            needed: off.saturating_add(2),
            actual: b.len(),
        })?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

#[inline]
pub(super) fn rd_u32(b: &[u8], off: usize) -> Result<u32, Gr4wError> {
    let s = b
        .get(off..off.saturating_add(4))
        .ok_or(Gr4wError::Truncated {
            needed: off.saturating_add(4),
            actual: b.len(),
        })?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
pub(super) fn rd_i32(b: &[u8], off: usize) -> Result<i32, Gr4wError> {
    rd_u32(b, off).map(|v| v as i32)
}

#[inline]
pub(super) fn rd_f32(b: &[u8], off: usize) -> Result<f32, Gr4wError> {
    let v = f32::from_bits(rd_u32(b, off)?);
    if !v.is_finite() {
        return Err(Gr4wError::NonFinite);
    }
    Ok(v)
}

#[inline]
pub(super) fn rd_u16_fast(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
pub(super) fn rd_u32_fast(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
pub(super) fn rd_i32_fast(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
pub(super) fn align8(n: usize) -> Result<usize, Gr4wError> {
    n.checked_add(7)
        .map(|v| v & !7)
        .ok_or(Gr4wError::InvalidLayer("alignment overflow"))
}

#[inline]
pub(super) fn check_zero_pad(b: &[u8], msg: &'static str) -> Result<(), Gr4wError> {
    if b.iter().any(|&x| x != 0) {
        return Err(Gr4wError::InvalidLayer(msg));
    }
    Ok(())
}

/// Validates the common `GR4W` magic, version, 8-byte alignment, 80 MiB cap,
/// and IEEE 802.3 CRC-32 at `[12..16]`.
pub(super) fn verify_common_header(raw: &[u8], want_ver: u16) -> Result<u32, Gr4wError> {
    if raw.len() < GR4W_HEADER_BYTES {
        return Err(Gr4wError::Truncated {
            needed: GR4W_HEADER_BYTES,
            actual: raw.len(),
        });
    }
    if raw[0..4] != GR4W_MAGIC {
        return Err(Gr4wError::BadMagic);
    }
    let ver = rd_u16(raw, 4)?;
    if ver != want_ver {
        return Err(Gr4wError::UnsupportedVersion(ver));
    }
    let total = usize::try_from(rd_u32(raw, 16)?)
        .map_err(|_| Gr4wError::InvalidHeader("total_bytes overflow"))?;
    if total != raw.len() {
        return Err(Gr4wError::LengthMismatch {
            declared: total,
            actual: raw.len(),
        });
    }
    if !total.is_multiple_of(AFNN_ALIGN) {
        return Err(Gr4wError::Unaligned(total));
    }
    if total > AFNN_MAX_RAM_BYTES {
        return Err(Gr4wError::RamCapExceeded {
            requested: total as u64,
            cap: AFNN_MAX_RAM_BYTES,
        });
    }
    let expected = rd_u32(raw, 12)?;
    let actual = compute_afnn_crc32(raw);
    if actual != expected {
        return Err(Gr4wError::CrcMismatch { expected, actual });
    }
    Ok(expected)
}

/// Exact symmetric `s8` (`[-127, 127]`, `zp = 0`) fused `vqrdmulh_s32` +
/// `vqrshl_s32` requantization.
#[inline]
pub const fn requant_sym_s8(acc: i32, bias: i32, mult: i32, shift: i8) -> i8 {
    let v = requant_fused_s32(acc, bias, mult, shift as i32, 0);
    if v == -128 {
        -127
    } else {
        v
    }
}

/// Exact overflow-free integer `Q31` multiply-and-shift for `shift in [-31, 30]`
/// (out-of-range external shifts saturate cleanly without panicking).
/// For `shift in -31..=0`, delegates directly to `afnn::vqrshl_s32(afnn::vqrdmulh_s32(x, mult), shift)`.
/// For `shift in 1..=30`, computes rounded `(x * mult) >> (31 - shift)` in `i64`
/// (identical to `vqrdmulh_s32(x << shift, mult)` without premature left-shift saturation).
#[inline]
pub const fn mul_q31_s32(x: i32, mult: i32, shift: i8) -> i32 {
    if shift < -31 {
        0
    } else if shift <= 0 {
        vqrshl_s32(vqrdmulh_s32(x, mult), shift)
    } else if shift <= 30 {
        let r = (31 - shift) as u32;
        let prod = (x as i64) * (mult as i64);
        let rounded = (prod + (1_i64 << (r - 1))) >> r;
        if rounded > i32::MAX as i64 {
            i32::MAX
        } else if rounded < i32::MIN as i64 {
            i32::MIN
        } else {
            rounded as i32
        }
    } else {
        let prod = (x as i64) * (mult as i64);
        if prod == 0 {
            return 0;
        }
        let l = (shift - 31) as u32;
        if l >= 32 {
            return if prod > 0 { i32::MAX } else { i32::MIN };
        }
        let shifted = (prod as i128) << l;
        if shifted > i32::MAX as i128 {
            i32::MAX
        } else if shifted < i32::MIN as i128 {
            i32::MIN
        } else {
            shifted as i32
        }
    }
}

#[inline]
pub(super) const fn decode_tern_code(code: u8) -> i8 {
    match code & 0x3 {
        1 => 1,
        2 => -1,
        _ => 0,
    }
}

#[inline]
pub(super) const fn decode_i4_lo(b: u8) -> i8 {
    ((b << 4) as i8) >> 4
}

#[inline]
pub(super) const fn decode_i4_hi(b: u8) -> i8 {
    (b as i8) >> 4
}

#[inline]
pub(super) fn validate_tern_bytes(bytes: &[u8], count: usize) -> Result<(), Gr4wError> {
    let need = count.div_ceil(4);
    if bytes.len() < need {
        return Err(Gr4wError::Truncated {
            needed: need,
            actual: bytes.len(),
        });
    }
    for (bi, &b) in bytes[..need].iter().enumerate() {
        // Fast check: any 2-bit lane equal to 0b11 has both bit 0 and bit 1 set.
        if (b & (b >> 1) & 0x55) != 0 {
            return Err(Gr4wError::WeightOutOfRange(3));
        }
        if bi + 1 == need {
            let rem = count & 3;
            if rem != 0 && (b >> (rem * 2)) != 0 {
                return Err(Gr4wError::InvalidLayer("non-zero ternary tail padding"));
            }
        }
    }
    Ok(())
}

#[inline]
pub(super) fn validate_i4_bytes(
    bytes: &[u8],
    count: usize,
    allow_neg8: bool,
) -> Result<(), Gr4wError> {
    let need = count.div_ceil(2);
    if bytes.len() < need {
        return Err(Gr4wError::Truncated {
            needed: need,
            actual: bytes.len(),
        });
    }
    if !allow_neg8 {
        for &b in &bytes[..need] {
            if (b & 0x0F) == 0x08 || (b >> 4) == 0x08 {
                return Err(Gr4wError::WeightOutOfRange(-8));
            }
        }
    }
    if (count & 1) == 1 && (bytes[need - 1] >> 4) != 0 {
        return Err(Gr4wError::InvalidLayer("non-zero int4 tail padding"));
    }
    Ok(())
}

#[inline]
pub(super) fn validate_i8_bytes(bytes: &[u8], min_v: i8, max_v: i8) -> Result<(), Gr4wError> {
    for &b in bytes {
        let v = b as i8;
        if v < min_v || v > max_v {
            return Err(Gr4wError::WeightOutOfRange(i32::from(v)));
        }
    }
    Ok(())
}

#[inline]
pub(super) fn validate_rq_block(
    blob: &[u8],
    off: usize,
    oc: usize,
    allow_neg_mult: bool,
    sh_max: i32,
) -> Result<usize, Gr4wError> {
    let rq_len = oc
        .checked_mul(9)
        .ok_or(Gr4wError::InvalidLayer("rq length overflow"))?;
    let end = off
        .checked_add(rq_len)
        .ok_or(Gr4wError::InvalidLayer("rq offset overflow"))?;
    if end > blob.len() {
        return Err(Gr4wError::Truncated {
            needed: end,
            actual: blob.len(),
        });
    }
    let m_off = off + oc * 4;
    let s_off = off + oc * 8;
    for c in 0..oc {
        let m = rd_i32_fast(blob, m_off + c * 4);
        if m == i32::MIN || (!allow_neg_mult && m < 0) {
            return Err(Gr4wError::InvalidLayer("mult_q31 out of range"));
        }
        let sh = i32::from(blob[s_off + c] as i8);
        if sh < SHIFT32_MIN || sh > sh_max {
            return Err(Gr4wError::ShiftOutOfRange(sh));
        }
    }
    Ok(end)
}

#[inline]
pub(super) fn f32_to_q16(v: f32) -> Result<i32, Gr4wError> {
    if !v.is_finite() {
        return Err(Gr4wError::NonFinite);
    }
    let s = f64::from(v) * Q16_SCALE;
    let r = if s >= 0.0 { s + 0.5 } else { s - 0.5 };
    if r >= f64::from(i32::MAX) {
        Ok(i32::MAX)
    } else if r <= f64::from(i32::MIN) {
        Ok(i32::MIN)
    } else {
        Ok(r as i32)
    }
}

#[inline]
pub(super) fn round_f32_to_sym_s8(v: f32) -> Result<i8, Gr4wError> {
    if !v.is_finite() {
        return Err(Gr4wError::NonFinite);
    }
    let r = if v >= 0.0 { v + 0.5 } else { v - 0.5 };
    if r >= 127.0 {
        Ok(127)
    } else if r <= -127.0 {
        Ok(-127)
    } else {
        Ok(r as i8)
    }
}

#[inline]
pub(super) fn check_s8_shift_max() -> i32 {
    SHIFT32_MAX
}
