//! Safe, `#![no_std]`, zero-FP, zero-heap, zero-`unsafe` public APIs, exact
//! scalar references, and weight packers for all 22 GR IV Wave-3 ARMv7-A
//! Cortex-A7 NEON kernels (`K1a`, `K7a`, `K4b`, `K4c`, `U3b`, `K5b`, `U0b`,
//! `K7c`, `U3c`, `U1d`, `U1e`, `K2a`, `K2b`, `U4d`, `U4a`, `K3c`, `U0a`,
//! `U5a`, `U5b`, `U5c`).

#![forbid(unsafe_code)]

use super::ops::Rq32Slice;
use super::{
    check_add, check_len, check_mul, clamp_i8, read_i16_le, read_i32_le, read_u16_le, read_u32_le,
    requant_fused_s16, requant_fused_s32, write_i32_le, write_u32_le, write_u64_le, Gr4NeonError,
    Requant16, Requant32, Q7_SYM_MAX, Q7_SYM_MIN, SHIFT16_MAX, SHIFT16_MIN, TL2_MAX_IDX,
    U5B_MAX_DIM, W4_MAX, W4_MIN, W5_MAX, W5_MIN,
};

#[cfg(all(target_arch = "arm", feature = "neon"))]
use super::ffi;

/// Canonical 14 ternary `TL2` (`g = 3`) coefficients for `idx = t - 13` (`t in 13..=26`).
pub const TL2_C0: [i8; 14] = [0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1];
pub const TL2_C1: [i8; 14] = [0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1];
pub const TL2_C2: [i8; 14] = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1];

// ---- Zero-cost, zero-unsafe typed/byte-slice view traits (single scalar source) ----

trait I8Rd: Copy {
    fn get(self, i: usize) -> i8;
}
impl I8Rd for &[i8] {
    #[inline]
    fn get(self, i: usize) -> i8 {
        self[i]
    }
}
impl I8Rd for &[u8] {
    #[inline]
    fn get(self, i: usize) -> i8 {
        self[i] as i8
    }
}

trait I8Wr {
    fn set(&mut self, i: usize, v: i8);
}
impl I8Wr for [i8] {
    #[inline]
    fn set(&mut self, i: usize, v: i8) {
        self[i] = v;
    }
}
impl I8Wr for [u8] {
    #[inline]
    fn set(&mut self, i: usize, v: i8) {
        self[i] = v as u8;
    }
}

trait U16Rd: Copy {
    fn get(self, i: usize) -> u16;
}
impl U16Rd for &[u16] {
    #[inline]
    fn get(self, i: usize) -> u16 {
        self[i]
    }
}
impl U16Rd for &[u8] {
    #[inline]
    fn get(self, i: usize) -> u16 {
        read_u16_le(self, i * 2)
    }
}

trait I32Rd: Copy {
    fn get(self, i: usize) -> i32;
}
impl I32Rd for &[i32] {
    #[inline]
    fn get(self, i: usize) -> i32 {
        self[i]
    }
}
impl I32Rd for &[u8] {
    #[inline]
    fn get(self, i: usize) -> i32 {
        read_i32_le(self, i * 4)
    }
}

trait U32Rd: Copy {
    fn get(self, i: usize) -> u32;
}
impl U32Rd for &[u32] {
    #[inline]
    fn get(self, i: usize) -> u32 {
        self[i]
    }
}
impl U32Rd for &[u8] {
    #[inline]
    fn get(self, i: usize) -> u32 {
        read_u32_le(self, i * 4)
    }
}

trait I32Wr {
    fn set(&mut self, i: usize, v: i32);
}
impl I32Wr for [i32] {
    #[inline]
    fn set(&mut self, i: usize, v: i32) {
        self[i] = v;
    }
}
impl I32Wr for [u8] {
    #[inline]
    fn set(&mut self, i: usize, v: i32) {
        write_i32_le(self, i * 4, v);
    }
}

trait Rq32Rd: Copy {
    fn fused(self, acc: i32, ch: usize) -> i8;
}
impl Rq32Rd for Requant32<'_> {
    #[inline]
    fn fused(self, acc: i32, ch: usize) -> i8 {
        requant_fused_s32(
            acc,
            self.bias[ch],
            self.mult[ch],
            self.shift[ch],
            self.zp_out,
        )
    }
}
impl Rq32Rd for Rq32Slice<'_> {
    #[inline]
    fn fused(self, acc: i32, ch: usize) -> i8 {
        Rq32Slice::fused(self, acc, ch)
    }
}

/// Byte-slice view of `Requant16` (shared with `container.rs`).
#[derive(Clone, Copy)]
pub(crate) struct Rq16Slice<'a> {
    pub bias: &'a [u8],
    pub mult: &'a [u8],
    pub shift: &'a [u8],
    pub zp_out: i8,
}

impl Rq16Slice<'_> {
    pub(crate) fn validate(self, c: usize) -> Result<(), Gr4NeonError> {
        let need = check_mul(c, 2, "rq16 bytes")?;
        check_len("rq16.bias", self.bias.len(), need)?;
        check_len("rq16.mult", self.mult.len(), need)?;
        check_len("rq16.shift", self.shift.len(), need)?;
        for i in 0..c {
            let s = read_i16_le(self.shift, i * 2);
            if !(SHIFT16_MIN..=SHIFT16_MAX).contains(&s) {
                return Err(Gr4NeonError::ShiftOutOfRange {
                    value: i32::from(s),
                    min: i32::from(SHIFT16_MIN),
                    max: i32::from(SHIFT16_MAX),
                });
            }
        }
        Ok(())
    }
}

trait Rq16Rd: Copy {
    fn fused(self, acc: i16, ch: usize) -> i8;
}
impl Rq16Rd for Requant16<'_> {
    #[inline]
    fn fused(self, acc: i16, ch: usize) -> i8 {
        requant_fused_s16(
            acc,
            self.bias[ch],
            self.mult[ch],
            self.shift[ch],
            self.zp_out,
        )
    }
}
impl Rq16Rd for Rq16Slice<'_> {
    #[inline]
    fn fused(self, acc: i16, ch: usize) -> i8 {
        let o = ch * 2;
        requant_fused_s16(
            acc,
            read_i16_le(self.bias, o),
            read_i16_le(self.mult, o),
            read_i16_le(self.shift, o),
            self.zp_out,
        )
    }
}

#[cfg(all(target_arch = "arm", feature = "neon"))]
#[inline]
fn rq32_to_ffi(rq: Requant32<'_>) -> ffi::Rq32Bytes<'_> {
    ffi::Rq32Bytes {
        bias: ffi::i32_as_u8(rq.bias),
        mult: ffi::i32_as_u8(rq.mult),
        shift: ffi::i32_as_u8(rq.shift),
        zp_out: rq.zp_out,
    }
}

#[cfg(all(target_arch = "arm", feature = "neon"))]
#[inline]
fn rq32s_to_ffi(rq: Rq32Slice<'_>) -> ffi::Rq32Bytes<'_> {
    ffi::Rq32Bytes {
        bias: rq.bias,
        mult: rq.mult,
        shift: rq.shift,
        zp_out: rq.zp_out,
    }
}

#[cfg(all(target_arch = "arm", feature = "neon"))]
#[inline]
fn rq16_to_ffi(rq: Requant16<'_>) -> ffi::Rq16Bytes<'_> {
    ffi::Rq16Bytes {
        bias: ffi::i16_as_u8(rq.bias),
        mult: ffi::i16_as_u8(rq.mult),
        shift: ffi::i16_as_u8(rq.shift),
        zp_out: rq.zp_out,
    }
}

#[cfg(all(target_arch = "arm", feature = "neon"))]
#[inline]
fn rq16s_to_ffi(rq: Rq16Slice<'_>) -> ffi::Rq16Bytes<'_> {
    ffi::Rq16Bytes {
        bias: rq.bias,
        mult: rq.mult,
        shift: rq.shift,
        zp_out: rq.zp_out,
    }
}

// ---- Shared validators ----

#[inline]
fn require(cond: bool, msg: &'static str) -> Result<(), Gr4NeonError> {
    if cond {
        Ok(())
    } else {
        Err(Gr4NeonError::InvalidShape(msg))
    }
}

pub(crate) fn validate_i8_range_bytes(b: &[u8], min: i8, max: i8) -> Result<(), Gr4NeonError> {
    for &x in b {
        let v = x as i8;
        if v < min || v > max {
            return Err(Gr4NeonError::WeightOutOfRange {
                value: i32::from(v),
                min: i32::from(min),
                max: i32::from(max),
            });
        }
    }
    Ok(())
}

fn validate_i8_range(s: &[i8], min: i8, max: i8) -> Result<(), Gr4NeonError> {
    for &v in s {
        if v < min || v > max {
            return Err(Gr4NeonError::WeightOutOfRange {
                value: i32::from(v),
                min: i32::from(min),
                max: i32::from(max),
            });
        }
    }
    Ok(())
}

pub(crate) fn validate_tl2_idx(w_idx: &[u8]) -> Result<(), Gr4NeonError> {
    for &b in w_idx {
        let lo = b & 0x0F;
        let hi = b >> 4;
        if lo > TL2_MAX_IDX || hi > TL2_MAX_IDX {
            let bad = if lo > TL2_MAX_IDX { lo } else { hi };
            return Err(Gr4NeonError::WeightOutOfRange {
                value: i32::from(bad),
                min: 0,
                max: i32::from(TL2_MAX_IDX),
            });
        }
    }
    Ok(())
}

fn validate_row_shifts(shifts: &[u8], m: usize) -> Result<(), Gr4NeonError> {
    check_len("shifts", shifts.len(), m)?;
    for &s in &shifts[..m] {
        if s > 2 {
            return Err(Gr4NeonError::ShiftOutOfRange {
                value: i32::from(s),
                min: 0,
                max: 2,
            });
        }
    }
    Ok(())
}

pub(crate) fn validate_blk_off_bytes(
    blk_off: &[u8],
    count: usize,
    span: usize,
    align: usize,
    limit: usize,
) -> Result<(), Gr4NeonError> {
    check_len("blk_off", blk_off.len(), check_mul(count, 2, "blk_off")?)?;
    for i in 0..count {
        let off = usize::from(read_u16_le(blk_off, i * 2));
        if !off.is_multiple_of(align) || off.saturating_add(span) > limit {
            return Err(Gr4NeonError::InvalidBcsr(
                "blk_off out of bounds or unaligned",
            ));
        }
    }
    Ok(())
}

fn validate_blk_off_u16(
    blk_off: &[u16],
    count: usize,
    span: usize,
    align: usize,
    limit: usize,
) -> Result<(), Gr4NeonError> {
    check_len("blk_off", blk_off.len(), count)?;
    for &o in &blk_off[..count] {
        let off = usize::from(o);
        if !off.is_multiple_of(align) || off.saturating_add(span) > limit {
            return Err(Gr4NeonError::InvalidBcsr(
                "blk_off out of bounds or unaligned",
            ));
        }
    }
    Ok(())
}

pub(crate) fn validate_row_ptr_bytes(
    row_ptr: &[u8],
    panels: usize,
    expected_nnz: Option<usize>,
) -> Result<usize, Gr4NeonError> {
    check_len(
        "row_ptr",
        row_ptr.len(),
        check_mul(panels + 1, 4, "row_ptr")?,
    )?;
    let mut prev = read_u32_le(row_ptr, 0);
    if prev != 0 {
        return Err(Gr4NeonError::InvalidBcsr("row_ptr[0] must be 0"));
    }
    for p in 1..=panels {
        let cur = read_u32_le(row_ptr, p * 4);
        if cur < prev {
            return Err(Gr4NeonError::InvalidBcsr("row_ptr not monotonic"));
        }
        prev = cur;
    }
    let nnz = prev as usize;
    if let Some(exp) = expected_nnz {
        if nnz != exp {
            return Err(Gr4NeonError::InvalidBcsr("row_ptr[last] != declared nnz"));
        }
    }
    Ok(nnz)
}

fn validate_row_ptr_u32(row_ptr: &[u32], panels: usize) -> Result<usize, Gr4NeonError> {
    check_len("row_ptr", row_ptr.len(), panels + 1)?;
    let mut prev = row_ptr[0];
    if prev != 0 {
        return Err(Gr4NeonError::InvalidBcsr("row_ptr[0] must be 0"));
    }
    for &cur in &row_ptr[1..=panels] {
        if cur < prev {
            return Err(Gr4NeonError::InvalidBcsr("row_ptr not monotonic"));
        }
        prev = cur;
    }
    Ok(prev as usize)
}

// ---- K1a: dense w8a8 (q7x8) 1x1 / Conv1d (w_pack [N/4, K/16, 4, 16]) ----

/// Shape for `K1a` (`a_stride` may be `< k` for zero-im2col 1D `Conv1d`).
#[derive(Debug, Clone, Copy)]
pub struct K1Shape {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub a_stride: usize,
}

fn k1a_scalar_rows_s8<A: I8Rd, W: I8Rd, O: I8Wr + ?Sized, R: Rq32Rd>(
    a: A,
    w_pack: W,
    out: &mut O,
    s: K1Shape,
    m_start: usize,
    rq: R,
) {
    let kb = s.k / 16;
    for m in m_start..s.m {
        let ar = m * s.a_stride;
        for p in 0..(s.n / 4) {
            let wp = p * kb * 64;
            let mut acc = [0_i32; 4];
            for b in 0..kb {
                let ab = ar + b * 16;
                let wb = wp + b * 64;
                for (r, ac) in acc.iter_mut().enumerate() {
                    let wr = wb + r * 16;
                    for i in 0..16 {
                        *ac = ac
                            .wrapping_add(i32::from(a.get(ab + i)) * i32::from(w_pack.get(wr + i)));
                    }
                }
            }
            for (r, &ac) in acc.iter().enumerate() {
                let n = p * 4 + r;
                out.set(m * s.n + n, rq.fused(ac, n));
            }
        }
    }
}

fn k1a_scalar_rows_i32<A: I8Rd, W: I8Rd, O: I32Wr + ?Sized>(
    a: A,
    w_pack: W,
    out: &mut O,
    s: K1Shape,
    m_start: usize,
) {
    let kb = s.k / 16;
    for m in m_start..s.m {
        let ar = m * s.a_stride;
        for p in 0..(s.n / 4) {
            let wp = p * kb * 64;
            let mut acc = [0_i32; 4];
            for b in 0..kb {
                let ab = ar + b * 16;
                let wb = wp + b * 64;
                for (r, ac) in acc.iter_mut().enumerate() {
                    let wr = wb + r * 16;
                    for i in 0..16 {
                        *ac = ac
                            .wrapping_add(i32::from(a.get(ab + i)) * i32::from(w_pack.get(wr + i)));
                    }
                }
            }
            for (r, &ac) in acc.iter().enumerate() {
                out.set(m * s.n + p * 4 + r, ac);
            }
        }
    }
}

fn validate_k1(
    a_len: usize,
    w_pack: &[i8],
    out_len: usize,
    s: K1Shape,
) -> Result<(), Gr4NeonError> {
    require(
        s.n >= 4 && s.n.is_multiple_of(4),
        "k1a n must be >=4 mult of 4",
    )?;
    require(
        s.k >= 16 && s.k.is_multiple_of(16),
        "k1a k must be >=16 mult of 16",
    )?;
    if s.m > 0 {
        let a_need = check_add(check_mul(s.m - 1, s.a_stride, "k1a a")?, s.k, "k1a a")?;
        check_len("a", a_len, a_need)?;
    }
    let w_need = check_mul(s.n, s.k, "k1a w")?;
    check_len("w_pack", w_pack.len(), w_need)?;
    validate_i8_range(&w_pack[..w_need], Q7_SYM_MIN, Q7_SYM_MAX)?;
    check_len("out", out_len, check_mul(s.m, s.n, "k1a out")?)
}

/// `K1a` dense `w8a8` (`q7x8`, `w in [-127, 127]`, `a in [-128, 127]`) with fused requant.
pub fn k1a_pw_q7x8(
    a: &[i8],
    w_pack: &[i8],
    out: &mut [i8],
    s: K1Shape,
    rq: Requant32<'_>,
) -> Result<(), Gr4NeonError> {
    validate_k1(a.len(), w_pack, out.len(), s)?;
    rq.validate(s.n)?;
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    let m_done = {
        let me = s.m & !1;
        if me >= 2 {
            ffi::call_k1a(ffi::K1Call {
                a: ffi::i8_as_u8(a),
                w_pack: ffi::i8_as_u8(w_pack),
                out: ffi::i8_as_u8_mut(out),
                m: me,
                n: s.n,
                k: s.k,
                a_stride: s.a_stride,
                rq: Some(rq32_to_ffi(rq)),
            })?;
        }
        me
    };
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    let m_done = 0;
    k1a_scalar_rows_s8(a, w_pack, out, s, m_done, rq);
    Ok(())
}

/// `K1a` exact scalar reference (`s8` output).
pub fn k1a_pw_q7x8_scalar(
    a: &[i8],
    w_pack: &[i8],
    out: &mut [i8],
    s: K1Shape,
    rq: Requant32<'_>,
) -> Result<(), Gr4NeonError> {
    validate_k1(a.len(), w_pack, out.len(), s)?;
    rq.validate(s.n)?;
    k1a_scalar_rows_s8(a, w_pack, out, s, 0, rq);
    Ok(())
}

/// `K1a` dense `w8a8` emitting raw `i32[M, N]` accumulators (used by `K3c` & `LinearHead`).
pub fn k1a_pw_q7x8_i32(
    a: &[i8],
    w_pack: &[i8],
    out: &mut [i32],
    s: K1Shape,
) -> Result<(), Gr4NeonError> {
    validate_k1(a.len(), w_pack, out.len(), s)?;
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    let m_done = {
        let me = s.m & !1;
        if me >= 2 {
            ffi::call_k1a(ffi::K1Call {
                a: ffi::i8_as_u8(a),
                w_pack: ffi::i8_as_u8(w_pack),
                out: ffi::i32_as_u8_mut(out),
                m: me,
                n: s.n,
                k: s.k,
                a_stride: s.a_stride,
                rq: None,
            })?;
        }
        me
    };
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    let m_done = 0;
    k1a_scalar_rows_i32(a, w_pack, out, s, m_done);
    Ok(())
}

pub(crate) fn k1a_bytes_s8(
    a: &[u8],
    w_pack: &[u8],
    out: &mut [u8],
    s: K1Shape,
    rq: Rq32Slice<'_>,
) -> Result<(), Gr4NeonError> {
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    let m_done = {
        let me = s.m & !1;
        if me >= 2 {
            ffi::call_k1a(ffi::K1Call {
                a,
                w_pack,
                out,
                m: me,
                n: s.n,
                k: s.k,
                a_stride: s.a_stride,
                rq: Some(rq32s_to_ffi(rq)),
            })?;
        }
        me
    };
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    let m_done = 0;
    k1a_scalar_rows_s8(a, w_pack, out, s, m_done, rq);
    Ok(())
}

pub(crate) fn k1a_bytes_i32(
    a: &[u8],
    w_pack: &[u8],
    out: &mut [u8],
    s: K1Shape,
) -> Result<(), Gr4NeonError> {
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    let m_done = {
        let me = s.m & !1;
        if me >= 2 {
            ffi::call_k1a(ffi::K1Call {
                a,
                w_pack,
                out,
                m: me,
                n: s.n,
                k: s.k,
                a_stride: s.a_stride,
                rq: None,
            })?;
        }
        me
    };
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    let m_done = 0;
    k1a_scalar_rows_i32(a, w_pack, out, s, m_done);
    Ok(())
}

// ---- K7a: w8a8 block-sparse 1x1 (K_blk=16, N_tile=4) ----

/// Shape for `K7a` fixed-`n_blk` block-sparse `w8a8`.
#[derive(Debug, Clone, Copy)]
pub struct K7aShape {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub n_blk: usize,
}

fn k7a_scalar_rows<A: I8Rd, W: I8Rd, B: U16Rd, O: I8Wr + ?Sized, R: Rq32Rd>(
    a: A,
    w_nz: W,
    blk_off: B,
    out: &mut O,
    s: K7aShape,
    m_start: usize,
    rq: R,
) {
    for p in 0..(s.n / 4) {
        let wp = p * s.n_blk * 64;
        let bp = p * s.n_blk;
        for m in m_start..s.m {
            let ar = m * s.k;
            let mut acc = [0_i32; 4];
            for b in 0..s.n_blk {
                let ab = ar + usize::from(blk_off.get(bp + b));
                let wb = wp + b * 64;
                for (r, ac) in acc.iter_mut().enumerate() {
                    let wr = wb + r * 16;
                    for i in 0..16 {
                        *ac =
                            ac.wrapping_add(i32::from(a.get(ab + i)) * i32::from(w_nz.get(wr + i)));
                    }
                }
            }
            for (r, &ac) in acc.iter().enumerate() {
                let n = p * 4 + r;
                out.set(m * s.n + n, rq.fused(ac, n));
            }
        }
    }
}

/// `K7a` 50% (or arbitrary uniform `n_blk`) `K_blk=16` block-sparse `w8a8`.
pub fn k7a_pw_s8_blk50(
    a: &[i8],
    w_nz: &[i8],
    blk_off: &[u16],
    out: &mut [i8],
    s: K7aShape,
    rq: Requant32<'_>,
) -> Result<(), Gr4NeonError> {
    require(
        s.n >= 4 && s.n.is_multiple_of(4),
        "k7a n must be >=4 mult of 4",
    )?;
    check_len("a", a.len(), check_mul(s.m, s.k, "k7a a")?)?;
    let total_blk = check_mul(s.n / 4, s.n_blk, "k7a blk")?;
    let w_need = check_mul(total_blk, 64, "k7a w")?;
    check_len("w_nz", w_nz.len(), w_need)?;
    validate_i8_range(&w_nz[..w_need], Q7_SYM_MIN, Q7_SYM_MAX)?;
    validate_blk_off_u16(blk_off, total_blk, 16, 1, s.k)?;
    check_len("out", out.len(), check_mul(s.m, s.n, "k7a out")?)?;
    rq.validate(s.n)?;
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    let m_done = {
        let me = s.m & !1;
        if me >= 2 && s.n_blk >= 1 && s.k >= 16 {
            ffi::call_k7a(ffi::K7aCall {
                a: ffi::i8_as_u8(a),
                w_nz: ffi::i8_as_u8(w_nz),
                blk_off: ffi::u16_as_u8(blk_off),
                out: ffi::i8_as_u8_mut(out),
                m: me,
                n: s.n,
                k: s.k,
                n_blk: s.n_blk,
                rq: rq32_to_ffi(rq),
            })?;
            me
        } else {
            0
        }
    };
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    let m_done = 0;
    k7a_scalar_rows(a, w_nz, blk_off, out, s, m_done, rq);
    Ok(())
}

pub(crate) fn k7a_bytes(
    a: &[u8],
    w_nz: &[u8],
    blk_off: &[u8],
    out: &mut [u8],
    s: K7aShape,
    rq: Rq32Slice<'_>,
) -> Result<(), Gr4NeonError> {
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    let m_done = {
        let me = s.m & !1;
        if me >= 2 && s.n_blk >= 1 && s.k >= 16 {
            ffi::call_k7a(ffi::K7aCall {
                a,
                w_nz,
                blk_off,
                out,
                m: me,
                n: s.n,
                k: s.k,
                n_blk: s.n_blk,
                rq: rq32s_to_ffi(rq),
            })?;
            me
        } else {
            0
        }
    };
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    let m_done = 0;
    k7a_scalar_rows(a, w_nz, blk_off, out, s, m_done, rq);
    Ok(())
}

// ---- K4b / K4c: exact w4a8 (vtbl LUT & two's-complement shift-unpack) ----

/// GEMM `(m, n, k)` shape.
#[derive(Debug, Clone, Copy)]
pub struct GemmShape {
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

fn k4_scalar_rows<A: I8Rd, L: I8Rd, O: I8Wr + ?Sized, R: Rq32Rd>(
    a: A,
    w_pack: &[u8],
    lut16: Option<L>,
    out: &mut O,
    s: GemmShape,
    m_start: usize,
    rq: R,
) {
    for m in m_start..s.m {
        let ar = m * s.k;
        for p in 0..(s.n / 2) {
            let wp = p * s.k;
            let mut a0 = 0_i32;
            let mut a1 = 0_i32;
            for k in 0..s.k {
                let b = w_pack[wp + k];
                let (w0, w1) = match lut16 {
                    Some(l) => (l.get(usize::from(b & 0x0F)), l.get(usize::from(b >> 4))),
                    None => (((b << 4) as i8) >> 4, (b as i8) >> 4),
                };
                let av = i32::from(a.get(ar + k));
                a0 = a0.wrapping_add(av * i32::from(w0));
                a1 = a1.wrapping_add(av * i32::from(w1));
            }
            out.set(m * s.n + p * 2, rq.fused(a0, p * 2));
            out.set(m * s.n + p * 2 + 1, rq.fused(a1, p * 2 + 1));
        }
    }
}

fn k4_impl(
    a: &[i8],
    w_pack: &[u8],
    lut16: Option<&[i8]>,
    out: &mut [i8],
    s: GemmShape,
    rq: Requant32<'_>,
) -> Result<(), Gr4NeonError> {
    require(s.n >= 2 && s.n.is_multiple_of(2), "k4 n must be >=2 even")?;
    require(s.k >= 1, "k4 k must be >=1")?;
    check_len("a", a.len(), check_mul(s.m, s.k, "k4 a")?)?;
    check_len("w_pack", w_pack.len(), check_mul(s.n / 2, s.k, "k4 w")?)?;
    check_len("out", out.len(), check_mul(s.m, s.n, "k4 out")?)?;
    if let Some(l) = lut16 {
        check_len("lut16", l.len(), 16)?;
        validate_i8_range(&l[..16], W4_MIN, W4_MAX)?;
    }
    rq.validate(s.n)?;
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    let m_done = {
        let m4 = s.m & !3;
        if m4 >= 4 && s.k.is_multiple_of(8) {
            ffi::call_k4(ffi::K4Call {
                a: ffi::i8_as_u8(a),
                w_pack,
                lut16: lut16.map(ffi::i8_as_u8),
                out: ffi::i8_as_u8_mut(out),
                m: m4,
                n: s.n,
                k: s.k,
                rq: rq32_to_ffi(rq),
            })?;
            m4
        } else {
            0
        }
    };
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    let m_done = 0;
    k4_scalar_rows(a, w_pack, lut16, out, s, m_done, rq);
    Ok(())
}

/// `K4b` exact `w4a8` via 16-entry `vtbl.8` codebook (`lut16[i] in [-8, 7]`).
pub fn k4b_w4a8_vtbl(
    a: &[i8],
    w_pack: &[u8],
    lut16: &[i8],
    out: &mut [i8],
    s: GemmShape,
    rq: Requant32<'_>,
) -> Result<(), Gr4NeonError> {
    k4_impl(a, w_pack, Some(lut16), out, s, rq)
}

/// `K4c` exact `w4a8` linear two's-complement shift-unpack (`w in [-8, 7]`).
pub fn k4c_w4a8_unpack(
    a: &[i8],
    w_pack: &[u8],
    out: &mut [i8],
    s: GemmShape,
    rq: Requant32<'_>,
) -> Result<(), Gr4NeonError> {
    k4_impl(a, w_pack, None, out, s, rq)
}

pub(crate) fn k4_bytes(
    a: &[u8],
    w_pack: &[u8],
    lut16: Option<&[u8]>,
    out: &mut [u8],
    s: GemmShape,
    rq: Rq32Slice<'_>,
) -> Result<(), Gr4NeonError> {
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    let m_done = {
        let m4 = s.m & !3;
        if m4 >= 4 && s.k >= 8 && s.k.is_multiple_of(8) {
            ffi::call_k4(ffi::K4Call {
                a,
                w_pack,
                lut16,
                out,
                m: m4,
                n: s.n,
                k: s.k,
                rq: rq32s_to_ffi(rq),
            })?;
            m4
        } else {
            0
        }
    };
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    let m_done = 0;
    k4_scalar_rows(a, w_pack, lut16, out, s, m_done, rq);
    Ok(())
}

// ---- U3b: variable-nnz BCSR exact w4a8 (K_blk=16, N_tile=2, offset-binary nib-8) ----

/// Packed `U3b` BCSR weight bundle (`w = nib - 8` in `[-8, 7]`).
#[derive(Clone, Copy)]
pub struct U3bWeights<'a> {
    pub w_nz: &'a [u8],
    pub blk_off: &'a [u16],
    pub row_ptr: &'a [u32],
}

fn u3b_scalar_rows<A: I8Rd, B: U16Rd, P: U32Rd, O: I8Wr + ?Sized, R: Rq32Rd>(
    a: A,
    w_nz: &[u8],
    meta: (B, P),
    out: &mut O,
    s: GemmShape,
    m_start: usize,
    rq: R,
) {
    let (blk_off, row_ptr) = meta;
    for p in 0..(s.n / 2) {
        let b0 = row_ptr.get(p) as usize;
        let b1 = row_ptr.get(p + 1) as usize;
        for m in m_start..s.m {
            let ar = m * s.k;
            let mut a0 = 0_i32;
            let mut a1 = 0_i32;
            for b in b0..b1 {
                let off = usize::from(blk_off.get(b));
                let wb = b * 16;
                for k in 0..16 {
                    let byte = w_nz[wb + k];
                    let w0 = i32::from(byte & 0x0F) - 8;
                    let w1 = i32::from(byte >> 4) - 8;
                    let av = i32::from(a.get(ar + off + k));
                    a0 = a0.wrapping_add(av * w0);
                    a1 = a1.wrapping_add(av * w1);
                }
            }
            out.set(m * s.n + p * 2, rq.fused(a0, p * 2));
            out.set(m * s.n + p * 2 + 1, rq.fused(a1, p * 2 + 1));
        }
    }
}

/// `U3b` variable-nnz BCSR exact `w4a8` (`K_blk=16`, `N_tile=2`, 15-block `s16` flush).
pub fn u3b_pw_w4a8_bcsr(
    a: &[i8],
    w: U3bWeights<'_>,
    out: &mut [i8],
    s: GemmShape,
    rq: Requant32<'_>,
) -> Result<(), Gr4NeonError> {
    require(s.n >= 2 && s.n.is_multiple_of(2), "u3b n must be >=2 even")?;
    check_len("a", a.len(), check_mul(s.m, s.k, "u3b a")?)?;
    let nnz = validate_row_ptr_u32(w.row_ptr, s.n / 2)?;
    check_len("w_nz", w.w_nz.len(), check_mul(nnz, 16, "u3b w")?)?;
    validate_blk_off_u16(w.blk_off, nnz, 16, 1, s.k)?;
    check_len("out", out.len(), check_mul(s.m, s.n, "u3b out")?)?;
    rq.validate(s.n)?;
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    let m_done = {
        let m4 = s.m & !3;
        if m4 >= 4 {
            ffi::call_u3b(ffi::U3bCall {
                a: ffi::i8_as_u8(a),
                w_nz: w.w_nz,
                blk_off: ffi::u16_as_u8(w.blk_off),
                row_ptr: ffi::u32_as_u8(w.row_ptr),
                out: ffi::i8_as_u8_mut(out),
                m: m4,
                n: s.n,
                k: s.k,
                rq: rq32_to_ffi(rq),
            })?;
        }
        m4
    };
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    let m_done = 0;
    u3b_scalar_rows(a, w.w_nz, (w.blk_off, w.row_ptr), out, s, m_done, rq);
    Ok(())
}

pub(crate) fn u3b_bytes(
    a: &[u8],
    w: (&[u8], &[u8], &[u8]), // (w_nz, blk_off, row_ptr)
    out: &mut [u8],
    s: GemmShape,
    rq: Rq32Slice<'_>,
) -> Result<(), Gr4NeonError> {
    let (w_nz, blk_off, row_ptr) = w;
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    let m_done = {
        let m4 = s.m & !3;
        if m4 >= 4 {
            ffi::call_u3b(ffi::U3bCall {
                a,
                w_nz,
                blk_off,
                row_ptr,
                out,
                m: m4,
                n: s.n,
                k: s.k,
                rq: rq32s_to_ffi(rq),
            })?;
        }
        m4
    };
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    let m_done = 0;
    u3b_scalar_rows(a, w_nz, (blk_off, row_ptr), out, s, m_done, rq);
    Ok(())
}

// ---- K5b / U0b / K7c / U3c: ternary TL2 (g=3) w1.58a8 ----

/// Shape for LUT-based GEMMs (`m` rows, `n` cols, `g` input groups).
#[derive(Debug, Clone, Copy)]
pub struct LutGemmShape {
    pub m: usize,
    pub n: usize,
    pub g: usize,
}

fn k5b_lut_scalar<A: I8Rd, O: I8Wr + ?Sized>(
    a_pad: A,
    lut_out: &mut O,
    shifts: &mut [u8],
    m: usize,
    g: usize,
) {
    let kp = g * 3;
    for (r, shift_out) in shifts.iter_mut().enumerate().take(m) {
        let ar = r * kp;
        let mut mx = 0_u32;
        for k in 0..kp {
            let av = i32::from(a_pad.get(ar + k)).unsigned_abs();
            if av > mx {
                mx = av;
            }
        }
        let sh: u8 = if mx <= 42 {
            0
        } else if mx <= 84 {
            1
        } else {
            2
        };
        *shift_out = sh;
        for gi in 0..g {
            let x0 = i32::from(a_pad.get(ar + 3 * gi));
            let x1 = i32::from(a_pad.get(ar + 3 * gi + 1));
            let x2 = i32::from(a_pad.get(ar + 3 * gi + 2));
            let lb = (r * g + gi) * 16;
            for i in 0..14 {
                let s = i32::from(TL2_C0[i]) * x0
                    + i32::from(TL2_C1[i]) * x1
                    + i32::from(TL2_C2[i]) * x2;
                let q = if sh == 0 {
                    s
                } else {
                    (s + (1 << (sh - 1))) >> sh
                };
                lut_out.set(lb + i, clamp_i8(q));
            }
            lut_out.set(lb + 14, 0);
            lut_out.set(lb + 15, 0);
        }
    }
}

/// `K5b` builds the `TL2` (`g = 3`) `s8` LUT `[M, G, 16]` and per-row `shifts[M]`.
pub fn k5b_tl2_lut_build(
    a_pad: &[i8],
    lut_out: &mut [i8],
    shifts: &mut [u8],
    m: usize,
    g: usize,
) -> Result<(), Gr4NeonError> {
    let mg = check_mul(m, g, "k5b mg")?;
    check_len("a_pad", a_pad.len(), check_mul(mg, 3, "k5b a")?)?;
    check_len("lut_out", lut_out.len(), check_mul(mg, 16, "k5b lut")?)?;
    check_len("shifts", shifts.len(), m)?;
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    if m >= 1 && g >= 1 {
        return ffi::call_k5b_lut(
            ffi::i8_as_u8(a_pad),
            ffi::i8_as_u8_mut(lut_out),
            shifts,
            m,
            g,
        );
    }
    k5b_lut_scalar(a_pad, lut_out, shifts, m, g);
    Ok(())
}

pub(crate) fn k5b_lut_bytes(
    a_pad: &[u8],
    lut_out: &mut [u8],
    shifts: &mut [u8],
    m: usize,
    g: usize,
) -> Result<(), Gr4NeonError> {
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    if m >= 1 && g >= 1 {
        return ffi::call_k5b_lut(a_pad, lut_out, shifts, m, g);
    }
    k5b_lut_scalar(a_pad, lut_out, shifts, m, g);
    Ok(())
}

#[inline]
fn tl2_accum_group<L: I8Rd>(acc: &mut [i32; 16], lut: L, lb: usize, wi: &[u8], s0: u8, s1: u8) {
    for j in 0..8 {
        let b = wi[j];
        let mut v0 = lut.get(lb + usize::from(b & 0x0F));
        let mut v1 = lut.get(lb + usize::from(b >> 4));
        if ((s0 >> j) & 1) != 0 {
            v0 = !v0;
        }
        if ((s1 >> j) & 1) != 0 {
            v1 = !v1;
        }
        acc[j] = acc[j].wrapping_add(i32::from(v0));
        acc[8 + j] = acc[8 + j].wrapping_add(i32::from(v1));
    }
}

/// Dense `TL2` (`U0b`) packed weights.
#[derive(Clone, Copy)]
pub struct Tl2DenseWeights<'a> {
    pub w_idx: &'a [u8],
    pub w_sgn: &'a [u8],
    pub sgn_cnt: &'a [u16],
}

fn u0b_scalar_rows<L: I8Rd, S: U16Rd, O: I8Wr + ?Sized, R: Rq32Rd>(
    lut: L,
    shifts: &[u8],
    w: (&[u8], &[u8], S),
    out: &mut O,
    s: LutGemmShape,
    m_start: usize,
    rq: R,
) {
    let (w_idx, w_sgn, sgn_cnt) = w;
    for (m, &shift) in shifts.iter().enumerate().take(s.m).skip(m_start) {
        let sh = u32::from(shift);
        let lr = m * s.g * 16;
        for p in 0..(s.n / 16) {
            let mut acc = [0_i32; 16];
            let wi_base = p * s.g * 8;
            let ws_base = p * s.g * 2;
            for gi in 0..s.g {
                tl2_accum_group(
                    &mut acc,
                    lut,
                    lr + gi * 16,
                    &w_idx[wi_base + gi * 8..wi_base + gi * 8 + 8],
                    w_sgn[ws_base + gi * 2],
                    w_sgn[ws_base + gi * 2 + 1],
                );
            }
            for (j, &ac) in acc.iter().enumerate() {
                let n = p * 16 + j;
                let tot = ac.wrapping_add(i32::from(sgn_cnt.get(n))).wrapping_shl(sh);
                out.set(m * s.n + n, rq.fused(tot, n));
            }
        }
    }
}

/// `U0b` dense `w1.58a8` ternary `TL2` GEMM with exact `G = 240` `s16 -> s32` flush.
pub fn u0b_tern_tl2_gemm(
    lut: &[i8],
    shifts: &[u8],
    w: Tl2DenseWeights<'_>,
    out: &mut [i8],
    s: LutGemmShape,
    rq: Requant32<'_>,
) -> Result<(), Gr4NeonError> {
    require(
        s.n >= 16 && s.n.is_multiple_of(16),
        "u0b n must be >=16 mult of 16",
    )?;
    check_len(
        "lut",
        lut.len(),
        check_mul(check_mul(s.m, s.g, "u0b")?, 16, "u0b")?,
    )?;
    validate_row_shifts(shifts, s.m)?;
    let pg = check_mul(s.n / 16, s.g, "u0b pg")?;
    let wi_need = check_mul(pg, 8, "u0b wi")?;
    check_len("w_idx", w.w_idx.len(), wi_need)?;
    validate_tl2_idx(&w.w_idx[..wi_need])?;
    check_len("w_sgn", w.w_sgn.len(), check_mul(pg, 2, "u0b ws")?)?;
    check_len("sgn_cnt", w.sgn_cnt.len(), s.n)?;
    check_len("out", out.len(), check_mul(s.m, s.n, "u0b out")?)?;
    rq.validate(s.n)?;
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    let m_done = {
        let m4 = s.m & !3;
        if m4 >= 4 && s.g >= 1 {
            ffi::call_u0b(ffi::U0bCall {
                lut: ffi::i8_as_u8(lut),
                shifts,
                w_idx: w.w_idx,
                w_sgn: w.w_sgn,
                sgn_cnt: ffi::u16_as_u8(w.sgn_cnt),
                out: ffi::i8_as_u8_mut(out),
                m: m4,
                n: s.n,
                g: s.g,
                rq: rq32_to_ffi(rq),
            })?;
            m4
        } else {
            0
        }
    };
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    let m_done = 0;
    u0b_scalar_rows(
        lut,
        shifts,
        (w.w_idx, w.w_sgn, w.sgn_cnt),
        out,
        s,
        m_done,
        rq,
    );
    Ok(())
}

pub(crate) fn u0b_bytes(
    lut: &[u8],
    shifts: &[u8],
    w: (&[u8], &[u8], &[u8]), // (w_idx, w_sgn, sgn_cnt)
    out: &mut [u8],
    s: LutGemmShape,
    rq: Rq32Slice<'_>,
) -> Result<(), Gr4NeonError> {
    let (w_idx, w_sgn, sgn_cnt) = w;
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    let m_done = {
        let m4 = s.m & !3;
        if m4 >= 4 && s.g >= 1 {
            ffi::call_u0b(ffi::U0bCall {
                lut,
                shifts,
                w_idx,
                w_sgn,
                sgn_cnt,
                out,
                m: m4,
                n: s.n,
                g: s.g,
                rq: rq32s_to_ffi(rq),
            })?;
            m4
        } else {
            0
        }
    };
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    let m_done = 0;
    u0b_scalar_rows(lut, shifts, (w_idx, w_sgn, sgn_cnt), out, s, m_done, rq);
    Ok(())
}

/// Uniform-`n_blk` 4-group (`K_blk = 12`) sparse `TL2` (`K7c`) weights.
#[derive(Clone, Copy)]
pub struct K7cWeights<'a> {
    pub w_idx: &'a [u8],
    pub w_sgn: &'a [u8],
    pub sgn_cnt: &'a [u16],
    pub blk_off: &'a [u16],
    pub n_blk: usize,
}

/// Variable-nnz BCSR 4-group (`K_blk = 12`) sparse `TL2` (`U3c`) weights.
#[derive(Clone, Copy)]
pub struct U3cWeights<'a> {
    pub w_idx: &'a [u8],
    pub w_sgn: &'a [u8],
    pub sgn_cnt: &'a [u16],
    pub blk_off: &'a [u16],
    pub row_ptr: &'a [u32],
}

fn tl2_sparse4_scalar_rows<L: I8Rd, S: U16Rd, B: U16Rd, O: I8Wr + ?Sized, R: Rq32Rd, F>(
    lut: L,
    shifts: &[u8],
    w: (&[u8], &[u8], S, B),
    out: &mut O,
    cfg: (LutGemmShape, usize, R),
    range_of: F,
) where
    F: Fn(usize) -> (usize, usize),
{
    let (w_idx, w_sgn, sgn_cnt, blk_off) = w;
    let (s, m_start, rq) = cfg;
    for (m, &shift) in shifts.iter().enumerate().take(s.m).skip(m_start) {
        let sh = u32::from(shift);
        let lr = m * s.g * 16;
        for p in 0..(s.n / 16) {
            let (b0, b1) = range_of(p);
            let mut acc = [0_i32; 16];
            for b in b0..b1 {
                let off = usize::from(blk_off.get(b));
                for t in 0..4 {
                    let gi = b * 4 + t;
                    tl2_accum_group(
                        &mut acc,
                        lut,
                        lr + off + t * 16,
                        &w_idx[gi * 8..gi * 8 + 8],
                        w_sgn[gi * 2],
                        w_sgn[gi * 2 + 1],
                    );
                }
            }
            for (j, &ac) in acc.iter().enumerate() {
                let n = p * 16 + j;
                let tot = ac.wrapping_add(i32::from(sgn_cnt.get(n))).wrapping_shl(sh);
                out.set(m * s.n + n, rq.fused(tot, n));
            }
        }
    }
}

/// `K7c` block-sparse `w1.58a8` ternary `TL2` (`K_blk = 12`, `G = 240` flush for `n_blk > 60`).
pub fn k7c_tern_tl2_blk50_gemm(
    lut: &[i8],
    shifts: &[u8],
    w: K7cWeights<'_>,
    out: &mut [i8],
    s: LutGemmShape,
    rq: Requant32<'_>,
) -> Result<(), Gr4NeonError> {
    require(
        s.n >= 16 && s.n.is_multiple_of(16),
        "k7c n must be >=16 mult of 16",
    )?;
    let row_bytes = check_mul(s.g, 16, "k7c row")?;
    check_len("lut", lut.len(), check_mul(s.m, row_bytes, "k7c lut")?)?;
    validate_row_shifts(shifts, s.m)?;
    let total_blk = check_mul(s.n / 16, w.n_blk, "k7c blk")?;
    let wi_need = check_mul(total_blk, 32, "k7c wi")?;
    check_len("w_idx", w.w_idx.len(), wi_need)?;
    validate_tl2_idx(&w.w_idx[..wi_need])?;
    check_len("w_sgn", w.w_sgn.len(), check_mul(total_blk, 8, "k7c ws")?)?;
    check_len("sgn_cnt", w.sgn_cnt.len(), s.n)?;
    validate_blk_off_u16(w.blk_off, total_blk, 64, 16, row_bytes)?;
    check_len("out", out.len(), check_mul(s.m, s.n, "k7c out")?)?;
    rq.validate(s.n)?;
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    let m_done = {
        let m4 = s.m & !3;
        if m4 >= 4 && s.g >= 1 {
            ffi::call_k7c(ffi::K7cCall {
                lut: ffi::i8_as_u8(lut),
                shifts,
                w_idx: w.w_idx,
                w_sgn: w.w_sgn,
                sgn_cnt: ffi::u16_as_u8(w.sgn_cnt),
                blk_off: ffi::u16_as_u8(w.blk_off),
                out: ffi::i8_as_u8_mut(out),
                m: m4,
                n: s.n,
                g: s.g,
                n_blk: w.n_blk,
                rq: rq32_to_ffi(rq),
            })?;
            m4
        } else {
            0
        }
    };
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    let m_done = 0;
    tl2_sparse4_scalar_rows(
        lut,
        shifts,
        (w.w_idx, w.w_sgn, w.sgn_cnt, w.blk_off),
        out,
        (s, m_done, rq),
        |p| (p * w.n_blk, (p + 1) * w.n_blk),
    );
    Ok(())
}

pub(crate) fn k7c_bytes(
    lut: &[u8],
    shifts: &[u8],
    w: (&[u8], &[u8], &[u8], &[u8], usize), // (w_idx, w_sgn, sgn_cnt, blk_off, n_blk)
    out: &mut [u8],
    s: LutGemmShape,
    rq: Rq32Slice<'_>,
) -> Result<(), Gr4NeonError> {
    let (w_idx, w_sgn, sgn_cnt, blk_off, n_blk) = w;
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    let m_done = {
        let m4 = s.m & !3;
        if m4 >= 4 && s.g >= 1 {
            ffi::call_k7c(ffi::K7cCall {
                lut,
                shifts,
                w_idx,
                w_sgn,
                sgn_cnt,
                blk_off,
                out,
                m: m4,
                n: s.n,
                g: s.g,
                n_blk,
                rq: rq32s_to_ffi(rq),
            })?;
            m4
        } else {
            0
        }
    };
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    let m_done = 0;
    tl2_sparse4_scalar_rows(
        lut,
        shifts,
        (w_idx, w_sgn, sgn_cnt, blk_off),
        out,
        (s, m_done, rq),
        |p| (p * n_blk, (p + 1) * n_blk),
    );
    Ok(())
}

/// `U3c` variable-nnz BCSR `w1.58a8` ternary `TL2` (`K_blk = 12`, hoisted `ldrhne`, `G = 240` flush).
pub fn u3c_tern_tl2_bcsr_gemm(
    lut: &[i8],
    shifts: &[u8],
    w: U3cWeights<'_>,
    out: &mut [i8],
    s: LutGemmShape,
    rq: Requant32<'_>,
) -> Result<(), Gr4NeonError> {
    require(
        s.n >= 16 && s.n.is_multiple_of(16),
        "u3c n must be >=16 mult of 16",
    )?;
    let row_bytes = check_mul(s.g, 16, "u3c row")?;
    check_len("lut", lut.len(), check_mul(s.m, row_bytes, "u3c lut")?)?;
    validate_row_shifts(shifts, s.m)?;
    let nnz = validate_row_ptr_u32(w.row_ptr, s.n / 16)?;
    let wi_need = check_mul(nnz, 32, "u3c wi")?;
    check_len("w_idx", w.w_idx.len(), wi_need)?;
    validate_tl2_idx(&w.w_idx[..wi_need])?;
    check_len("w_sgn", w.w_sgn.len(), check_mul(nnz, 8, "u3c ws")?)?;
    check_len("sgn_cnt", w.sgn_cnt.len(), s.n)?;
    validate_blk_off_u16(w.blk_off, nnz, 64, 16, row_bytes)?;
    check_len("out", out.len(), check_mul(s.m, s.n, "u3c out")?)?;
    rq.validate(s.n)?;
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    let m_done = {
        let m4 = s.m & !3;
        if m4 >= 4 {
            ffi::call_u3c(ffi::U3cCall {
                lut: ffi::i8_as_u8(lut),
                shifts,
                w_idx: w.w_idx,
                w_sgn: w.w_sgn,
                sgn_cnt: ffi::u16_as_u8(w.sgn_cnt),
                blk_off: ffi::u16_as_u8(w.blk_off),
                row_ptr: ffi::u32_as_u8(w.row_ptr),
                out: ffi::i8_as_u8_mut(out),
                m: m4,
                n: s.n,
                g: s.g,
                rq: rq32_to_ffi(rq),
            })?;
        }
        m4
    };
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    let m_done = 0;
    tl2_sparse4_scalar_rows(
        lut,
        shifts,
        (w.w_idx, w.w_sgn, w.sgn_cnt, w.blk_off),
        out,
        (s, m_done, rq),
        |p| (w.row_ptr[p] as usize, w.row_ptr[p + 1] as usize),
    );
    Ok(())
}

pub(crate) type U3cByteWeights<'a> = (&'a [u8], &'a [u8], &'a [u8], &'a [u8], &'a [u8]);

pub(crate) fn u3c_bytes(
    lut: &[u8],
    shifts: &[u8],
    w: U3cByteWeights<'_>, // (w_idx, w_sgn, sgn_cnt, blk_off, row_ptr)
    out: &mut [u8],
    s: LutGemmShape,
    rq: Rq32Slice<'_>,
) -> Result<(), Gr4NeonError> {
    let (w_idx, w_sgn, sgn_cnt, blk_off, row_ptr) = w;
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    let m_done = {
        let m4 = s.m & !3;
        if m4 >= 4 {
            ffi::call_u3c(ffi::U3cCall {
                lut,
                shifts,
                w_idx,
                w_sgn,
                sgn_cnt,
                blk_off,
                row_ptr,
                out,
                m: m4,
                n: s.n,
                g: s.g,
                rq: rq32s_to_ffi(rq),
            })?;
        }
        m4
    };
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    let m_done = 0;
    tl2_sparse4_scalar_rows(
        lut,
        shifts,
        (w_idx, w_sgn, sgn_cnt, blk_off),
        out,
        (s, m_done, rq),
        |p| {
            (
                read_u32_le(row_ptr, p * 4) as usize,
                read_u32_le(row_ptr, (p + 1) * 4) as usize,
            )
        },
    );
    Ok(())
}

// ---- U1d / U1e: dense w1a8 1-reg vtbl.8 (g=4) ----

fn u1d_scalar<A: I8Rd, O: I8Wr + ?Sized>(a: A, lut: &mut O, shifts: &mut [u8], m: usize, g: usize) {
    let k_len = g * 4;
    for (r, shift_out) in shifts.iter_mut().enumerate().take(m) {
        let ar = r * k_len;
        let mut mx = 0_u32;
        for k in 0..k_len {
            let av = i32::from(a.get(ar + k)).unsigned_abs();
            if av > mx {
                mx = av;
            }
        }
        let sh: u8 = if mx <= 31 {
            0
        } else if mx <= 63 {
            1
        } else {
            2
        };
        *shift_out = sh;
        for gi in 0..g {
            let x0 = i32::from(a.get(ar + 4 * gi));
            let x1 = i32::from(a.get(ar + 4 * gi + 1));
            let x2 = i32::from(a.get(ar + 4 * gi + 2));
            let x3 = i32::from(a.get(ar + 4 * gi + 3));
            let lb = (r * g + gi) * 8;
            for i in 0..8 {
                let s = (if (i & 1) != 0 { x0 } else { -x0 })
                    + (if (i & 2) != 0 { x1 } else { -x1 })
                    + (if (i & 4) != 0 { x2 } else { -x2 })
                    + x3;
                let q = if sh == 0 {
                    s
                } else {
                    (s + (1 << (sh - 1))) >> sh
                };
                lut.set(lb + i, clamp_i8(q));
            }
        }
    }
}

/// `U1d` builds the `w1a8` (`g = 4`) 8-entry mirror-symmetric LUT `[M, G, 8]` + `shifts[M]`.
pub fn u1d_w1a8_lut4_build(
    a: &[i8],
    lut: &mut [i8],
    shifts: &mut [u8],
    m: usize,
    g: usize,
) -> Result<(), Gr4NeonError> {
    let mg = check_mul(m, g, "u1d mg")?;
    check_len("a", a.len(), check_mul(mg, 4, "u1d a")?)?;
    check_len("lut", lut.len(), check_mul(mg, 8, "u1d lut")?)?;
    check_len("shifts", shifts.len(), m)?;
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    if m >= 1 && g >= 1 {
        return ffi::call_u1d(ffi::i8_as_u8(a), ffi::i8_as_u8_mut(lut), shifts, m, g);
    }
    u1d_scalar(a, lut, shifts, m, g);
    Ok(())
}

pub(crate) fn u1d_bytes(
    a: &[u8],
    lut: &mut [u8],
    shifts: &mut [u8],
    m: usize,
    g: usize,
) -> Result<(), Gr4NeonError> {
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    if m >= 1 && g >= 1 {
        return ffi::call_u1d(a, lut, shifts, m, g);
    }
    u1d_scalar(a, lut, shifts, m, g);
    Ok(())
}

fn u1e_scalar_rows<L: I8Rd, S: U16Rd, O: I8Wr + ?Sized, R: Rq32Rd>(
    lut: L,
    shifts: &[u8],
    w: (&[u8], S),
    out: &mut O,
    s: LutGemmShape,
    m_start: usize,
    rq: R,
) {
    let (w_nib, sgn_cnt) = w;
    for (m, &shift) in shifts.iter().enumerate().take(s.m).skip(m_start) {
        let sh = u32::from(shift);
        let lr = m * s.g * 8;
        for p in 0..(s.n / 16) {
            let mut acc = [0_i32; 16];
            let wp = p * s.g * 8;
            for gi in 0..s.g {
                let lb = lr + gi * 8;
                let wg = wp + gi * 8;
                for j in 0..8 {
                    let byte = w_nib[wg + j];
                    let lo = byte & 0x0F;
                    let hi = byte >> 4;
                    let mut v0 = lut.get(lb + usize::from(lo & 7));
                    let mut v1 = lut.get(lb + usize::from(hi & 7));
                    if (lo & 8) != 0 {
                        v0 = !v0;
                    }
                    if (hi & 8) != 0 {
                        v1 = !v1;
                    }
                    acc[j] = acc[j].wrapping_add(i32::from(v0));
                    acc[8 + j] = acc[8 + j].wrapping_add(i32::from(v1));
                }
            }
            for (j, &ac) in acc.iter().enumerate() {
                let n = p * 16 + j;
                let tot = ac.wrapping_add(i32::from(sgn_cnt.get(n))).wrapping_shl(sh);
                out.set(m * s.n + n, rq.fused(tot, n));
            }
        }
    }
}

/// `U1e` dense `w1a8` 1-reg `vtbl.8` (`g = 4`, `1.0 bpw`, `G = 240` `s16 -> s32` flush).
pub fn u1e_w1a8_lut4_gemm(
    lut: &[i8],
    shifts: &[u8],
    w_nib: &[u8],
    sgn_cnt: &[u16],
    out: &mut [i8],
    s: LutGemmShape,
    rq: Requant32<'_>,
) -> Result<(), Gr4NeonError> {
    require(
        s.n >= 16 && s.n.is_multiple_of(16),
        "u1e n must be >=16 mult of 16",
    )?;
    check_len(
        "lut",
        lut.len(),
        check_mul(check_mul(s.m, s.g, "u1e")?, 8, "u1e")?,
    )?;
    validate_row_shifts(shifts, s.m)?;
    check_len(
        "w_nib",
        w_nib.len(),
        check_mul(check_mul(s.n / 16, s.g, "u1e")?, 8, "u1e")?,
    )?;
    check_len("sgn_cnt", sgn_cnt.len(), s.n)?;
    check_len("out", out.len(), check_mul(s.m, s.n, "u1e out")?)?;
    rq.validate(s.n)?;
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    let m_done = {
        let m4 = s.m & !3;
        if m4 >= 4 && s.g >= 1 {
            ffi::call_u1e(ffi::U1eCall {
                lut: ffi::i8_as_u8(lut),
                shifts,
                w_nib,
                sgn_cnt: ffi::u16_as_u8(sgn_cnt),
                out: ffi::i8_as_u8_mut(out),
                m: m4,
                n: s.n,
                g: s.g,
                rq: rq32_to_ffi(rq),
            })?;
            m4
        } else {
            0
        }
    };
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    let m_done = 0;
    u1e_scalar_rows(lut, shifts, (w_nib, sgn_cnt), out, s, m_done, rq);
    Ok(())
}

pub(crate) fn u1e_bytes(
    lut: &[u8],
    shifts: &[u8],
    w_nib: &[u8],
    sgn_cnt: &[u8],
    out: &mut [u8],
    s: LutGemmShape,
    rq: Rq32Slice<'_>,
) -> Result<(), Gr4NeonError> {
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    let m_done = {
        let m4 = s.m & !3;
        if m4 >= 4 && s.g >= 1 {
            ffi::call_u1e(ffi::U1eCall {
                lut,
                shifts,
                w_nib,
                sgn_cnt,
                out,
                m: m4,
                n: s.n,
                g: s.g,
                rq: rq32s_to_ffi(rq),
            })?;
            m4
        } else {
            0
        }
    };
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    let m_done = 0;
    u1e_scalar_rows(lut, shifts, (w_nib, sgn_cnt), out, s, m_done, rq);
    Ok(())
}

// ---- K2a / K2b / U4d: NHWC depthwise conv (w_pack [ceil(C/8), K*K, 8]) ----

/// Padded NHWC depthwise convolution / ShiftConv shape.
#[derive(Debug, Clone, Copy)]
pub struct DwPadShape {
    pub h: usize,
    pub w: usize,
    pub c: usize,
    pub stride: usize,
    pub in_w: usize,
}

fn dw_scalar_cols_s32<A: I8Rd, W: I8Rd, O: I8Wr + ?Sized, R: Rq32Rd>(
    in_pad: A,
    w_pack: W,
    out: &mut O,
    s: DwPadShape,
    ksize: usize,
    x_start: usize,
    rq: R,
) {
    let in_rs = s.in_w * s.c;
    let kk = ksize * ksize;
    for y in 0..s.h {
        for x in x_start..s.w {
            let base = y * s.stride * in_rs + x * s.stride * s.c;
            let ob = (y * s.w + x) * s.c;
            for ch in 0..s.c {
                let cg = ch / 8;
                let lane = ch % 8;
                let wb = cg * kk * 8 + lane;
                let mut acc = 0_i32;
                for ky in 0..ksize {
                    let rb = base + ky * in_rs + ch;
                    for kx in 0..ksize {
                        acc += i32::from(in_pad.get(rb + kx * s.c))
                            * i32::from(w_pack.get(wb + (ky * ksize + kx) * 8));
                    }
                }
                out.set(ob + ch, rq.fused(acc, ch));
            }
        }
    }
}

fn validate_dw(
    in_len: usize,
    w_pack: &[i8],
    out_len: usize,
    s: DwPadShape,
    ksize: usize,
    w_bounds: (i8, i8),
) -> Result<(), Gr4NeonError> {
    require(s.c >= 1, "dw c must be >=1")?;
    if s.h > 0 && s.w > 0 {
        let min_iw = check_add(check_mul(s.w - 1, s.stride, "dw iw")?, ksize, "dw iw")?;
        let min_ih = check_add(check_mul(s.h - 1, s.stride, "dw ih")?, ksize, "dw ih")?;
        require(s.in_w >= min_iw, "dw in_w too small")?;
        check_len(
            "in_pad",
            in_len,
            check_mul(check_mul(min_ih, s.in_w, "dw in")?, s.c, "dw in")?,
        )?;
    }
    let c_pad = check_mul(s.c.div_ceil(8), 8, "dw w")?;
    let w_need = check_mul(c_pad, ksize * ksize, "dw w")?;
    check_len("w_pack", w_pack.len(), w_need)?;
    validate_i8_range(&w_pack[..w_need], w_bounds.0, w_bounds.1)?;
    check_len(
        "out",
        out_len,
        check_mul(check_mul(s.h, s.w, "dw out")?, s.c, "dw out")?,
    )
}

#[cfg(all(target_arch = "arm", feature = "neon"))]
fn k2_neon_dispatch(
    kind: u8,
    in_pad: &[u8],
    w_pack: &[u8],
    out: &mut [u8],
    s: DwPadShape,
    rq: ffi::Rq32Bytes<'_>,
) -> Result<usize, Gr4NeonError> {
    if s.h == 0 || s.w == 0 || !s.c.is_multiple_of(8) {
        return Ok(0);
    }
    let need_even = kind != 1;
    if !need_even || s.w.is_multiple_of(2) {
        ffi::call_k2(
            kind,
            ffi::K2Call {
                in_pad,
                w_pack,
                out,
                h: s.h,
                w: s.w,
                c: s.c,
                in_w: s.in_w,
                rq,
            },
        )?;
        return Ok(s.w);
    }
    let we = s.w & !1;
    if we >= 2 {
        let in_rs = s.in_w * s.c;
        let out_rs = s.w * s.c;
        for y in 0..s.h {
            ffi::call_k2(
                kind,
                ffi::K2Call {
                    in_pad: &in_pad[y * in_rs..],
                    w_pack,
                    out: &mut out[y * out_rs..y * out_rs + we * s.c],
                    h: 1,
                    w: we,
                    c: s.c,
                    in_w: s.in_w,
                    rq,
                },
            )?;
        }
    }
    Ok(we)
}

/// `K2a` NHWC `w8a8` `DW3x3` (stride 1 or 2; arbitrary `H, W, C` with scalar tail).
pub fn k2a_dw3x3_s8(
    in_pad: &[i8],
    w_pack: &[i8],
    out: &mut [i8],
    s: DwPadShape,
    rq: Requant32<'_>,
) -> Result<(), Gr4NeonError> {
    require(s.stride == 1 || s.stride == 2, "k2a stride must be 1 or 2")?;
    validate_dw(
        in_pad.len(),
        w_pack,
        out.len(),
        s,
        3,
        (Q7_SYM_MIN, Q7_SYM_MAX),
    )?;
    rq.validate(s.c)?;
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    let x_done = k2_neon_dispatch(
        if s.stride == 1 { 0 } else { 1 },
        ffi::i8_as_u8(in_pad),
        ffi::i8_as_u8(w_pack),
        ffi::i8_as_u8_mut(out),
        s,
        rq32_to_ffi(rq),
    )?;
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    let x_done = 0;
    if x_done < s.w {
        dw_scalar_cols_s32(in_pad, w_pack, out, s, 3, x_done, rq);
    }
    Ok(())
}

/// `K2b` NHWC `w8a8` `DW5x5` (stride 1; arbitrary `H, W, C` with scalar tail).
pub fn k2b_dw5x5_s8(
    in_pad: &[i8],
    w_pack: &[i8],
    out: &mut [i8],
    s: DwPadShape,
    rq: Requant32<'_>,
) -> Result<(), Gr4NeonError> {
    require(s.stride == 1, "k2b stride must be 1")?;
    validate_dw(
        in_pad.len(),
        w_pack,
        out.len(),
        s,
        5,
        (Q7_SYM_MIN, Q7_SYM_MAX),
    )?;
    rq.validate(s.c)?;
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    let x_done = k2_neon_dispatch(
        2,
        ffi::i8_as_u8(in_pad),
        ffi::i8_as_u8(w_pack),
        ffi::i8_as_u8_mut(out),
        s,
        rq32_to_ffi(rq),
    )?;
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    let x_done = 0;
    if x_done < s.w {
        dw_scalar_cols_s32(in_pad, w_pack, out, s, 5, x_done, rq);
    }
    Ok(())
}

pub(crate) fn k2_bytes(
    kind: u8,
    in_pad: &[u8],
    w_pack: &[u8],
    out: &mut [u8],
    s: DwPadShape,
    rq: Rq32Slice<'_>,
) -> Result<(), Gr4NeonError> {
    let ksize = if kind == 2 { 5 } else { 3 };
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    let x_done = k2_neon_dispatch(kind, in_pad, w_pack, out, s, rq32s_to_ffi(rq))?;
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    let x_done = 0;
    if x_done < s.w {
        dw_scalar_cols_s32(in_pad, w_pack, out, s, ksize, x_done, rq);
    }
    Ok(())
}

fn u4d_scalar_cols<A: I8Rd, W: I8Rd, O: I8Wr + ?Sized, R: Rq16Rd>(
    in_pad: A,
    w_pack: W,
    out: &mut O,
    s: DwPadShape,
    x_start: usize,
    rq16: R,
) {
    let in_rs = s.in_w * s.c;
    for y in 0..s.h {
        for x in x_start..s.w {
            let base = y * in_rs + x * s.c;
            let ob = (y * s.w + x) * s.c;
            for ch in 0..s.c {
                let wb = (ch / 8) * 72 + (ch % 8);
                let mut acc = 0_i32;
                for ky in 0..3 {
                    let rb = base + ky * in_rs + ch;
                    for kx in 0..3 {
                        acc += i32::from(in_pad.get(rb + kx * s.c))
                            * i32::from(w_pack.get(wb + (ky * 3 + kx) * 8));
                    }
                }
                out.set(ob + ch, rq16.fused(acc as i16, ch));
            }
        }
    }
}

#[cfg(all(target_arch = "arm", feature = "neon"))]
fn u4d_neon_dispatch(
    in_pad: &[u8],
    w_pack: &[u8],
    out: &mut [u8],
    s: DwPadShape,
    rq16: ffi::Rq16Bytes<'_>,
) -> Result<usize, Gr4NeonError> {
    if s.h == 0 || s.w < 2 || !s.c.is_multiple_of(8) {
        return Ok(0);
    }
    if s.w.is_multiple_of(2) {
        ffi::call_u4d(ffi::U4dCall {
            in_pad,
            w_pack,
            out,
            h: s.h,
            w: s.w,
            c: s.c,
            in_w: s.in_w,
            rq16,
        })?;
        return Ok(s.w);
    }
    let we = s.w & !1;
    let in_rs = s.in_w * s.c;
    let out_rs = s.w * s.c;
    for y in 0..s.h {
        ffi::call_u4d(ffi::U4dCall {
            in_pad: &in_pad[y * in_rs..],
            w_pack,
            out: &mut out[y * out_rs..y * out_rs + we * s.c],
            h: 1,
            w: we,
            c: s.c,
            in_w: s.in_w,
            rq16,
        })?;
    }
    Ok(we)
}

/// `U4d` `w5` (`[-28, 28]`) `s16`-accumulating NHWC `DW3x3` (stride 1, 0 spills).
pub fn u4d_dw3x3_w5_s16(
    in_pad: &[i8],
    w_pack: &[i8],
    out: &mut [i8],
    s: DwPadShape,
    rq16: Requant16<'_>,
) -> Result<(), Gr4NeonError> {
    require(s.stride == 1, "u4d stride must be 1")?;
    validate_dw(in_pad.len(), w_pack, out.len(), s, 3, (W5_MIN, W5_MAX))?;
    rq16.validate(s.c)?;
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    let x_done = u4d_neon_dispatch(
        ffi::i8_as_u8(in_pad),
        ffi::i8_as_u8(w_pack),
        ffi::i8_as_u8_mut(out),
        s,
        rq16_to_ffi(rq16),
    )?;
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    let x_done = 0;
    if x_done < s.w {
        u4d_scalar_cols(in_pad, w_pack, out, s, x_done, rq16);
    }
    Ok(())
}

pub(crate) fn u4d_bytes(
    in_pad: &[u8],
    w_pack: &[u8],
    out: &mut [u8],
    s: DwPadShape,
    rq16: Rq16Slice<'_>,
) -> Result<(), Gr4NeonError> {
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    let x_done = u4d_neon_dispatch(in_pad, w_pack, out, s, rq16s_to_ffi(rq16))?;
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    let x_done = 0;
    if x_done < s.w {
        u4d_scalar_cols(in_pad, w_pack, out, s, x_done, rq16);
    }
    Ok(())
}

// ---- U4a: zero-MAC ShiftConv (y-strip-mined / c-inner + strided pld) ----

pub(crate) fn validate_shift_offsets<F: Fn(usize) -> i32>(
    in_len: usize,
    center_offset: usize,
    s: DwPadShape,
    get_off: F,
) -> Result<(), Gr4NeonError> {
    require(s.c >= 1, "u4a c must be >=1")?;
    require(s.stride == 1 || s.stride == 2, "u4a stride must be 1 or 2")?;
    require(center_offset <= in_len, "u4a center_offset > in_pad.len()")?;
    if s.h == 0 || s.w == 0 {
        return Ok(());
    }
    let in_rs = check_mul(s.in_w, s.c, "u4a rs")?;
    let max_y = check_mul(check_mul(s.h - 1, s.stride, "u4a y")?, in_rs, "u4a y")?;
    let max_x = check_mul(check_mul(s.w - 1, s.stride, "u4a x")?, s.c, "u4a x")?;
    let max_base = check_add(center_offset, check_add(max_y, max_x, "u4a b")?, "u4a b")?;
    let min_i64 = i64::try_from(center_offset)
        .map_err(|_| Gr4NeonError::InvalidShape("u4a center overflow"))?;
    let max_i64 =
        i64::try_from(max_base).map_err(|_| Gr4NeonError::InvalidShape("u4a base overflow"))?;
    let len_i64 =
        i64::try_from(in_len).map_err(|_| Gr4NeonError::InvalidShape("u4a len overflow"))?;
    let groups = s.c.div_ceil(8);
    for g in 0..groups {
        let lanes = (s.c - g * 8).min(8) as i64;
        let off = get_off(g);
        let lo = min_i64.checked_add(i64::from(off));
        let hi = max_i64
            .checked_add(i64::from(off))
            .and_then(|v| v.checked_add(lanes));
        if lo.is_none_or(|v| v < 0) || hi.is_none_or(|v| v > len_i64) {
            return Err(Gr4NeonError::InvalidShiftOffset { offset: off });
        }
    }
    Ok(())
}

fn u4a_scalar<A: I8Rd, S: I32Rd, O: I8Wr + ?Sized>(
    in_pad: A,
    center_offset: usize,
    shift_off: S,
    out: &mut O,
    s: DwPadShape,
) {
    let in_rs = s.in_w * s.c;
    let groups = s.c.div_ceil(8);
    for y in 0..s.h {
        for x in 0..s.w {
            let base = (center_offset + y * s.stride * in_rs + x * s.stride * s.c) as i64;
            let ob = (y * s.w + x) * s.c;
            for g in 0..groups {
                let lanes = (s.c - g * 8).min(8);
                let src = (base + i64::from(shift_off.get(g))) as usize;
                for j in 0..lanes {
                    out.set(ob + g * 8 + j, in_pad.get(src + j));
                }
            }
        }
    }
}

/// `U4a` zero-MAC `ShiftConv` (stride 1 or 2; `shift_off[g] = dy*in_w*C + dx*C + g*8`).
pub fn u4a_shiftconv_s8(
    in_pad: &[i8],
    center_offset: usize,
    shift_off: &[i32],
    out: &mut [i8],
    s: DwPadShape,
) -> Result<(), Gr4NeonError> {
    require(s.c >= 1, "u4a c must be >=1")?;
    check_len("shift_off", shift_off.len(), s.c.div_ceil(8))?;
    validate_shift_offsets(in_pad.len(), center_offset, s, |g| shift_off[g])?;
    check_len(
        "out",
        out.len(),
        check_mul(check_mul(s.h, s.w, "u4a out")?, s.c, "u4a out")?,
    )?;
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    if s.h >= 1 && s.w >= 1 && s.c.is_multiple_of(8) {
        return ffi::call_u4a(ffi::U4aCall {
            in_pad: ffi::i8_as_u8(in_pad),
            center_offset,
            shift_off: ffi::i32_as_u8(shift_off),
            out: ffi::i8_as_u8_mut(out),
            h: s.h,
            w: s.w,
            c: s.c,
            stride: s.stride,
            in_w: s.in_w,
        });
    }
    u4a_scalar(in_pad, center_offset, shift_off, out, s);
    Ok(())
}

pub(crate) fn u4a_bytes(
    in_pad: &[u8],
    center_offset: usize,
    shift_off: &[u8],
    out: &mut [u8],
    s: DwPadShape,
) -> Result<(), Gr4NeonError> {
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    if s.h >= 1 && s.w >= 1 && s.c.is_multiple_of(8) {
        return ffi::call_u4a(ffi::U4aCall {
            in_pad,
            center_offset,
            shift_off,
            out,
            h: s.h,
            w: s.w,
            c: s.c,
            stride: s.stride,
            in_w: s.in_w,
        });
    }
    u4a_scalar(in_pad, center_offset, shift_off, out, s);
    Ok(())
}

// ---- K3c: Winograd F(2x2, 3x3) s8 ----

/// Shape for `K3c` Winograd `F(2x2, 3x3)` `s8` (`h, w` even, `cin % 16 == 0`, `cout % 4 == 0`).
#[derive(Debug, Clone, Copy)]
pub struct WinoShape {
    pub h: usize,
    pub w: usize,
    pub cin: usize,
    pub cout: usize,
}

#[cfg(not(all(target_arch = "arm", feature = "neon")))]
fn wino_in_scalar<A: I8Rd, O: I8Wr + ?Sized>(
    in_pad: A,
    v_out: &mut O,
    h: usize,
    w: usize,
    cin: usize,
) {
    let in_w = w + 2;
    let tiles = (h / 2) * (w / 2);
    let ps = tiles * cin;
    let mut tile = 0;
    for ty in (0..h).step_by(2) {
        for tx in (0..w).step_by(2) {
            for ci in 0..cin {
                let mut d = [[0_i32; 4]; 4];
                for (r, row) in d.iter_mut().enumerate() {
                    for (c, cell) in row.iter_mut().enumerate() {
                        *cell = i32::from(in_pad.get(((ty + r) * in_w + (tx + c)) * cin + ci));
                    }
                }
                let mut t = [[0_i32; 4]; 4];
                for c in 0..4 {
                    t[0][c] = d[0][c] - d[2][c];
                    t[1][c] = d[1][c] + d[2][c];
                    t[2][c] = d[2][c] - d[1][c];
                    t[3][c] = d[1][c] - d[3][c];
                }
                for (r, tr) in t.iter().enumerate() {
                    let vr = [tr[0] - tr[2], tr[1] + tr[2], tr[2] - tr[1], tr[1] - tr[3]];
                    for (c, &val) in vr.iter().enumerate() {
                        v_out.set((r * 4 + c) * ps + tile * cin + ci, clamp_i8((val + 2) >> 2));
                    }
                }
            }
            tile += 1;
        }
    }
}

#[cfg(not(all(target_arch = "arm", feature = "neon")))]
fn wino_out_scalar<M: I32Rd, O: I8Wr + ?Sized, R: Rq32Rd>(
    m_in: M,
    out: &mut O,
    h: usize,
    w: usize,
    cout: usize,
    rq: R,
) {
    let tiles = (h / 2) * (w / 2);
    let ps = tiles * cout;
    let mut tile = 0;
    for ty in (0..h).step_by(2) {
        for tx in (0..w).step_by(2) {
            for co in 0..cout {
                let idx = tile * cout + co;
                let mut at0 = [0_i32; 4];
                let mut at1 = [0_i32; 4];
                for (c, (r0, r1)) in at0.iter_mut().zip(at1.iter_mut()).enumerate() {
                    let m0 = m_in.get(c * ps + idx);
                    let m1 = m_in.get((4 + c) * ps + idx);
                    let m2 = m_in.get((8 + c) * ps + idx);
                    let m3 = m_in.get((12 + c) * ps + idx);
                    *r0 = m0.wrapping_add(m1).wrapping_add(m2);
                    *r1 = m1.wrapping_sub(m2).wrapping_sub(m3);
                }
                let at = [at0, at1];
                let y00 = at[0][0]
                    .wrapping_add(at[0][1])
                    .wrapping_add(at[0][2])
                    .wrapping_shl(3);
                let y01 = at[0][1]
                    .wrapping_sub(at[0][2])
                    .wrapping_sub(at[0][3])
                    .wrapping_shl(3);
                let y10 = at[1][0]
                    .wrapping_add(at[1][1])
                    .wrapping_add(at[1][2])
                    .wrapping_shl(3);
                let y11 = at[1][1]
                    .wrapping_sub(at[1][2])
                    .wrapping_sub(at[1][3])
                    .wrapping_shl(3);
                out.set((ty * w + tx) * cout + co, rq.fused(y00, co));
                out.set((ty * w + tx + 1) * cout + co, rq.fused(y01, co));
                out.set(((ty + 1) * w + tx) * cout + co, rq.fused(y10, co));
                out.set(((ty + 1) * w + tx + 1) * cout + co, rq.fused(y11, co));
            }
            tile += 1;
        }
    }
}

/// Caller-supplied scratch for [`k3c_conv3x3_wino_s8`].
pub struct WinoScratch<'a> {
    /// Length `>= 16 * (h/2) * (w/2) * cin`.
    pub v: &'a mut [i8],
    /// Length `>= 16 * (h/2) * (w/2) * cout`.
    pub m: &'a mut [i32],
}

/// `K3c` quantized `s8` Winograd `F(2x2, 3x3)` (`u_pack` is `[16, cout/4, cin/16, 4, 16]`).
pub fn k3c_conv3x3_wino_s8(
    in_pad: &[i8],
    u_pack: &[i8],
    out: &mut [i8],
    scratch: WinoScratch<'_>,
    s: WinoShape,
    rq: Requant32<'_>,
) -> Result<(), Gr4NeonError> {
    require(s.h >= 2 && s.h.is_multiple_of(2), "k3c h must be >=2 even")?;
    require(s.w >= 2 && s.w.is_multiple_of(2), "k3c w must be >=2 even")?;
    require(
        s.cin >= 16 && s.cin.is_multiple_of(16),
        "k3c cin mult of 16",
    )?;
    require(
        s.cout >= 4 && s.cout.is_multiple_of(4),
        "k3c cout mult of 4",
    )?;
    let in_need = check_mul(check_mul(s.h + 2, s.w + 2, "k3c in")?, s.cin, "k3c in")?;
    check_len("in_pad", in_pad.len(), in_need)?;
    let u_plane = check_mul(s.cout, s.cin, "k3c u")?;
    let u_need = check_mul(u_plane, 16, "k3c u")?;
    check_len("u_pack", u_pack.len(), u_need)?;
    validate_i8_range(&u_pack[..u_need], Q7_SYM_MIN, Q7_SYM_MAX)?;
    let tiles = check_mul(s.h / 2, s.w / 2, "k3c t")?;
    let v_plane = check_mul(tiles, s.cin, "k3c v")?;
    let m_plane = check_mul(tiles, s.cout, "k3c m")?;
    check_len(
        "scratch.v",
        scratch.v.len(),
        check_mul(v_plane, 16, "k3c v")?,
    )?;
    check_len(
        "scratch.m",
        scratch.m.len(),
        check_mul(m_plane, 16, "k3c m")?,
    )?;
    check_len(
        "out",
        out.len(),
        check_mul(check_mul(s.h, s.w, "k3c o")?, s.cout, "k3c o")?,
    )?;
    rq.validate(s.cout)?;

    #[cfg(all(target_arch = "arm", feature = "neon"))]
    {
        ffi::call_k3_wino_in(ffi::WinoInCall {
            in_pad: ffi::i8_as_u8(in_pad),
            v_out: ffi::i8_as_u8_mut(scratch.v),
            h: s.h,
            w: s.w,
            cin: s.cin,
        })?;
        let ks = K1Shape {
            m: tiles,
            n: s.cout,
            k: s.cin,
            a_stride: s.cin,
        };
        for p in 0..16 {
            k1a_bytes_i32(
                ffi::i8_as_u8(&scratch.v[p * v_plane..(p + 1) * v_plane]),
                ffi::i8_as_u8(&u_pack[p * u_plane..(p + 1) * u_plane]),
                ffi::i32_as_u8_mut(&mut scratch.m[p * m_plane..(p + 1) * m_plane]),
                ks,
            )?;
        }
        ffi::call_k3_wino_out(ffi::WinoOutCall {
            m_in: ffi::i32_as_u8(scratch.m),
            out: ffi::i8_as_u8_mut(out),
            h: s.h,
            w: s.w,
            cout: s.cout,
            shift: 3,
            rq: rq32_to_ffi(rq),
        })
    }
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    {
        wino_in_scalar(in_pad, scratch.v, s.h, s.w, s.cin);
        let ks = K1Shape {
            m: tiles,
            n: s.cout,
            k: s.cin,
            a_stride: s.cin,
        };
        for p in 0..16 {
            k1a_scalar_rows_i32(
                &scratch.v[p * v_plane..(p + 1) * v_plane],
                &u_pack[p * u_plane..(p + 1) * u_plane],
                &mut scratch.m[p * m_plane..(p + 1) * m_plane],
                ks,
                0,
            );
        }
        wino_out_scalar(&*scratch.m, out, s.h, s.w, s.cout, rq);
        Ok(())
    }
}

pub(crate) fn k3c_bytes(
    in_pad: &[u8],
    u_pack: &[u8],
    out: &mut [u8],
    scratch: (&mut [u8], &mut [u8]), // (v_bytes, m_bytes)
    s: WinoShape,
    rq: Rq32Slice<'_>,
) -> Result<(), Gr4NeonError> {
    let (v_buf, m_buf) = scratch;
    let tiles = (s.h / 2) * (s.w / 2);
    let v_plane = tiles * s.cin;
    let m_plane_b = tiles * s.cout * 4;
    let u_plane = s.cout * s.cin;
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    ffi::call_k3_wino_in(ffi::WinoInCall {
        in_pad,
        v_out: v_buf,
        h: s.h,
        w: s.w,
        cin: s.cin,
    })?;
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    wino_in_scalar(in_pad, v_buf, s.h, s.w, s.cin);

    let ks = K1Shape {
        m: tiles,
        n: s.cout,
        k: s.cin,
        a_stride: s.cin,
    };
    for p in 0..16 {
        k1a_bytes_i32(
            &v_buf[p * v_plane..(p + 1) * v_plane],
            &u_pack[p * u_plane..(p + 1) * u_plane],
            &mut m_buf[p * m_plane_b..(p + 1) * m_plane_b],
            ks,
        )?;
    }

    #[cfg(all(target_arch = "arm", feature = "neon"))]
    ffi::call_k3_wino_out(ffi::WinoOutCall {
        m_in: m_buf,
        out,
        h: s.h,
        w: s.w,
        cout: s.cout,
        shift: 3,
        rq: rq32s_to_ffi(rq),
    })?;
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    wino_out_scalar(&*m_buf, out, s.h, s.w, s.cout, rq);
    Ok(())
}

// ---- U0a: exact u64 SSD 1D split-pupil u16 cost volume ----

/// `U0a` 1D raw `u16` strip SAD (`u32`) and exact SSD (`u64`, zero overflow at `65535`).
pub fn u0a_costvol_1d_u16_u64(
    left: &[u16],
    right: &[u16],
    out_sad: &mut [u32],
    out_ssd: &mut [u64],
    len: usize,
    num_disp: usize,
) -> Result<(), Gr4NeonError> {
    check_len("left", left.len(), len)?;
    if len > 0 && num_disp > 0 {
        check_len(
            "right",
            right.len(),
            check_add(len, num_disp - 1, "u0a right")?,
        )?;
    }
    check_len("out_sad", out_sad.len(), num_disp)?;
    check_len("out_ssd", out_ssd.len(), num_disp)?;
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    if len >= 1 && num_disp >= 1 {
        return ffi::call_u0a(ffi::U0aCall {
            left: ffi::u16_as_u8(left),
            right: ffi::u16_as_u8(right),
            out_sad: ffi::u32_as_u8_mut(out_sad),
            out_ssd: ffi::u64_as_u8_mut(out_ssd),
            len,
            num_disp,
        });
    }
    for d in 0..num_disp {
        let mut sad = 0_u32;
        let mut ssd = 0_u64;
        for i in 0..len {
            let ad = u32::from(left[i].abs_diff(right[d + i]));
            sad = sad.wrapping_add(ad);
            ssd += u64::from(ad) * u64::from(ad);
        }
        out_sad[d] = sad;
        out_ssd[d] = ssd;
    }
    Ok(())
}

pub(crate) fn u0a_bytes(
    left: &[u8],
    right: &[u8],
    out_sad: &mut [u8],
    out_ssd: &mut [u8],
    len: usize,
    num_disp: usize,
) -> Result<(), Gr4NeonError> {
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    if len >= 1 && num_disp >= 1 {
        return ffi::call_u0a(ffi::U0aCall {
            left,
            right,
            out_sad,
            out_ssd,
            len,
            num_disp,
        });
    }
    for d in 0..num_disp {
        let mut sad = 0_u32;
        let mut ssd = 0_u64;
        for i in 0..len {
            let lv = read_u16_le(left, i * 2);
            let rv = read_u16_le(right, (d + i) * 2);
            let ad = u32::from(lv.abs_diff(rv));
            sad = sad.wrapping_add(ad);
            ssd += u64::from(ad) * u64::from(ad);
        }
        write_u32_le(out_sad, d * 4, sad);
        write_u64_le(out_ssd, d * 8, ssd);
    }
    Ok(())
}

// ---- U5a: 1-of-K / top-2 MoE router with hysteresis ----

/// `U5a` router parameters.
#[derive(Debug, Clone, Copy)]
pub struct MoeRouterCfg {
    pub d: usize,
    pub k_exp: usize,
    /// Previous active expert index, or `-1` when none.
    pub prev_expert: i32,
    pub hyst_margin: i32,
}

fn u5a_scalar<F: I8Rd, W: I8Rd, B: I32Rd, O: I32Wr + ?Sized>(
    feat: F,
    w: W,
    bias: B,
    logits: &mut O,
    cfg: MoeRouterCfg,
) -> [u32; 2] {
    let mut i1 = 0_u32;
    let mut i2 = 0_u32;
    let mut v1 = i32::MIN;
    let mut v2 = i32::MIN;
    for e in 0..cfg.k_exp {
        let mut acc = 0_i32;
        let wb = e * cfg.d;
        for d in 0..cfg.d {
            acc = acc.wrapping_add(i32::from(feat.get(d)) * i32::from(w.get(wb + d)));
        }
        let mut v = acc.saturating_add(bias.get(e));
        if (e as i32) == cfg.prev_expert {
            v = v.saturating_add(cfg.hyst_margin);
        }
        logits.set(e, v);
        if e == 0 {
            i1 = 0;
            v1 = v;
        } else if e == 1 {
            if v > v1 {
                i2 = i1;
                v2 = v1;
                i1 = 1;
                v1 = v;
            } else {
                i2 = 1;
                v2 = v;
            }
        } else if v > v1 {
            i2 = i1;
            v2 = v1;
            i1 = e as u32;
            v1 = v;
        } else if v > v2 {
            i2 = e as u32;
            v2 = v;
        }
    }
    [i1, i2]
}

/// `U5a` `1`-of-`K` / top-2 MoE router with hysteresis and lowest-index tie-break.
pub fn u5a_moe_router_s8(
    feat: &[i8],
    w: &[i8],
    bias: &[i32],
    logits: &mut [i32],
    cfg: MoeRouterCfg,
) -> Result<[u32; 2], Gr4NeonError> {
    require(cfg.d >= 1 && cfg.k_exp >= 1, "u5a d/k_exp must be >=1")?;
    check_len("feat", feat.len(), cfg.d)?;
    let w_need = check_mul(cfg.k_exp, cfg.d, "u5a w")?;
    check_len("w", w.len(), w_need)?;
    validate_i8_range(&w[..w_need], Q7_SYM_MIN, Q7_SYM_MAX)?;
    check_len("bias", bias.len(), cfg.k_exp)?;
    check_len("logits", logits.len(), cfg.k_exp)?;
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    if cfg.d.is_multiple_of(16) && cfg.k_exp.is_multiple_of(4) {
        let mut top2 = [0_u32; 2];
        ffi::call_u5a(ffi::U5aCall {
            feat: ffi::i8_as_u8(feat),
            w: ffi::i8_as_u8(w),
            bias: ffi::i32_as_u8(bias),
            logits: ffi::i32_as_u8_mut(logits),
            out_top2: &mut top2,
            d: cfg.d,
            k_exp: cfg.k_exp,
            prev_expert: cfg.prev_expert,
            hyst_margin: cfg.hyst_margin,
        })?;
        return Ok(top2);
    }
    Ok(u5a_scalar(feat, w, bias, logits, cfg))
}

pub(crate) fn u5a_bytes(
    feat: &[i8],
    w: &[u8],
    bias: &[u8],
    logits: &mut [u8],
    cfg: MoeRouterCfg,
) -> Result<[u32; 2], Gr4NeonError> {
    check_len("feat", feat.len(), cfg.d)?;
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    if cfg.d >= 16 && cfg.d.is_multiple_of(16) && cfg.k_exp >= 4 && cfg.k_exp.is_multiple_of(4) {
        let mut top2 = [0_u32; 2];
        ffi::call_u5a(ffi::U5aCall {
            feat: ffi::i8_as_u8(feat),
            w,
            bias,
            logits,
            out_top2: &mut top2,
            d: cfg.d,
            k_exp: cfg.k_exp,
            prev_expert: cfg.prev_expert,
            hyst_margin: cfg.hyst_margin,
        })?;
        return Ok(top2);
    }
    Ok(u5a_scalar(feat, w, bias, logits, cfg))
}

// ---- U5b: Q16 SrGyro affine Q8-bilinear 8x8 tile-SAD delta mask ----

/// `U5b` frame dimensions and SAD threshold.
#[derive(Debug, Clone, Copy)]
pub struct GyroWarpCfg {
    pub h: usize,
    pub w: usize,
    pub sad_thresh: u32,
}

/// `U5b` per-`8x8`-tile `Q16` affine `Q8`-bilinear warp + SAD + dirty mask.
/// Returns the number of dirty tiles (`dirty[t] != 0`).
pub fn u5b_gyro_warp_tile_sad(
    prev_y: &[u8],
    curr_y: &[u8],
    tile_aff: &[i32],
    tile_sad: &mut [u32],
    dirty: &mut [u8],
    cfg: GyroWarpCfg,
) -> Result<usize, Gr4NeonError> {
    require(cfg.h >= 1 && cfg.h <= U5B_MAX_DIM, "u5b h out of 1..=32760")?;
    require(cfg.w >= 1 && cfg.w <= U5B_MAX_DIM, "u5b w out of 1..=32760")?;
    let px = check_mul(cfg.h, cfg.w, "u5b px")?;
    let th = cfg.h.div_ceil(8);
    let tw = cfg.w.div_ceil(8);
    let tiles = check_mul(th, tw, "u5b tiles")?;
    check_len("prev_y", prev_y.len(), px)?;
    check_len("curr_y", curr_y.len(), px)?;
    check_len("tile_aff", tile_aff.len(), check_mul(tiles, 6, "u5b aff")?)?;
    check_len("tile_sad", tile_sad.len(), tiles)?;
    check_len("dirty", dirty.len(), tiles)?;

    #[cfg(all(target_arch = "arm", feature = "neon"))]
    if cfg.h.is_multiple_of(8) && cfg.w.is_multiple_of(8) {
        ffi::call_u5b(ffi::U5bCall {
            prev_y,
            curr_y,
            tile_aff,
            tile_sad,
            dirty,
            h: cfg.h,
            w: cfg.w,
            sad_thresh: cfg.sad_thresh,
        })?;
        return Ok(dirty[..tiles].iter().filter(|&&d| d != 0).count());
    }

    let mut dirty_cnt = 0_usize;
    for ty in 0..th {
        let rh = (cfg.h - ty * 8).min(8);
        for tx in 0..tw {
            let cw = (cfg.w - tx * 8).min(8);
            let t = ty * tw + tx;
            let af = &tile_aff[t * 6..t * 6 + 6];
            let (u0, v0, dudx, dvdx, dudy, dvdy) = (af[0], af[1], af[2], af[3], af[4], af[5]);
            let mut sad = 0_u32;
            let mut oob = false;
            'rows: for r in 0..rh {
                let mut ur = u0.wrapping_add((r as i32).wrapping_mul(dudy));
                let mut vr = v0.wrapping_add((r as i32).wrapping_mul(dvdy));
                let cb = (ty * 8 + r) * cfg.w + tx * 8;
                for c in 0..cw {
                    let ix = ur >> 16;
                    let iy = vr >> 16;
                    let fx = ((ur as u32) >> 8) & 0xFF;
                    let fy = ((vr as u32) >> 8) & 0xFF;
                    if ix < 0
                        || iy < 0
                        || (ix as usize) >= cfg.w
                        || (iy as usize) >= cfg.h
                        || (fx != 0 && (ix as usize) + 1 >= cfg.w)
                        || (fy != 0 && (iy as usize) + 1 >= cfg.h)
                    {
                        oob = true;
                        break 'rows;
                    }
                    let (ix0, iy0) = (ix as usize, iy as usize);
                    let ix1 = if fx != 0 { ix0 + 1 } else { ix0 };
                    let iy1 = if fy != 0 { iy0 + 1 } else { iy0 };
                    let p00 = u32::from(prev_y[iy0 * cfg.w + ix0]);
                    let p01 = u32::from(prev_y[iy0 * cfg.w + ix1]);
                    let p10 = u32::from(prev_y[iy1 * cfg.w + ix0]);
                    let p11 = u32::from(prev_y[iy1 * cfg.w + ix1]);
                    let top = p00 * (256 - fx) + p01 * fx;
                    let bot = p10 * (256 - fx) + p11 * fx;
                    let wp = (top * (256 - fy) + bot * fy + 32_768) >> 16;
                    sad += wp.abs_diff(u32::from(curr_y[cb + c]));
                    ur = ur.wrapping_add(dudx);
                    vr = vr.wrapping_add(dvdx);
                }
            }
            if oob {
                tile_sad[t] = u32::MAX;
                dirty[t] = 1;
                dirty_cnt += 1;
            } else {
                tile_sad[t] = sad;
                let d = u8::from(sad > cfg.sad_thresh);
                dirty[t] = d;
                dirty_cnt += usize::from(d);
            }
        }
    }
    Ok(dirty_cnt)
}

// ---- U5c: Small YCC 4:2:2 4x4 subsample -> s8 luma ----

/// `U5c` Small YCC 4:2:2 (`Y0 U0 Y1 V0`) `4x4` subsample to `s8` luma (`Y - 128`).
pub fn u5c_ycc422_down4_s8(
    src_ycc: &[u8],
    out_s8: &mut [i8],
    out_h: usize,
    out_w: usize,
    src_row_stride: usize,
) -> Result<(), Gr4NeonError> {
    if out_h > 0 && out_w > 0 {
        let row_need = check_mul(out_w, 8, "u5c row")?;
        require(src_row_stride >= row_need, "u5c src_row_stride < out_w*8")?;
        let src_need = check_add(
            check_mul(check_mul(out_h - 1, 4, "u5c y")?, src_row_stride, "u5c y")?,
            row_need,
            "u5c src",
        )?;
        check_len("src_ycc", src_ycc.len(), src_need)?;
    }
    check_len("out_s8", out_s8.len(), check_mul(out_h, out_w, "u5c out")?)?;
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    let x_done = if out_h >= 1 && out_w >= 8 {
        if out_w.is_multiple_of(8) {
            ffi::call_u5c(
                src_ycc,
                ffi::i8_as_u8_mut(out_s8),
                out_h,
                out_w,
                src_row_stride,
            )?;
            out_w
        } else {
            let w8 = out_w & !7;
            for y in 0..out_h {
                ffi::call_u5c(
                    &src_ycc[y * 4 * src_row_stride..],
                    ffi::i8_as_u8_mut(&mut out_s8[y * out_w..y * out_w + w8]),
                    1,
                    w8,
                    src_row_stride,
                )?;
            }
            w8
        }
    } else {
        0
    };
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    let x_done = 0;
    if x_done < out_w {
        for y in 0..out_h {
            let sr = y * 4 * src_row_stride;
            let or = y * out_w;
            for x in x_done..out_w {
                out_s8[or + x] = (i32::from(src_ycc[sr + x * 8]) - 128) as i8;
            }
        }
    }
    Ok(())
}

// ---- Weight-packing helpers (no_std, zero-heap) ----

/// Packs row-major `w[n, k]` into `K1a` layout `[n/4, k/16, 4, 16]`.
pub fn pack_k1a_weights(w: &[i8], out: &mut [i8], n: usize, k: usize) -> Result<(), Gr4NeonError> {
    require(n >= 4 && n.is_multiple_of(4), "pack_k1a n")?;
    require(k >= 16 && k.is_multiple_of(16), "pack_k1a k")?;
    let need = check_mul(n, k, "pack_k1a")?;
    check_len("w", w.len(), need)?;
    check_len("out", out.len(), need)?;
    validate_i8_range(&w[..need], Q7_SYM_MIN, Q7_SYM_MAX)?;
    let kb = k / 16;
    for p in 0..(n / 4) {
        for b in 0..kb {
            for r in 0..4 {
                let s0 = (p * 4 + r) * k + b * 16;
                let d0 = (p * kb + b) * 64 + r * 16;
                out[d0..d0 + 16].copy_from_slice(&w[s0..s0 + 16]);
            }
        }
    }
    Ok(())
}

/// Packs `w[ksize*ksize, c]` into depthwise layout `[ceil(c/8), ksize*ksize, 8]`.
pub fn pack_dw_weights(
    w: &[i8],
    out: &mut [i8],
    c: usize,
    ksize: usize,
) -> Result<(), Gr4NeonError> {
    require(c >= 1 && ksize >= 1, "pack_dw dims")?;
    let kk = check_mul(ksize, ksize, "pack_dw kk")?;
    check_len("w", w.len(), check_mul(kk, c, "pack_dw w")?)?;
    let c_pad = check_mul(c.div_ceil(8), 8, "pack_dw out")?;
    let out_need = check_mul(c_pad, kk, "pack_dw out")?;
    check_len("out", out.len(), out_need)?;
    out[..out_need].fill(0);
    for t in 0..kk {
        for ch in 0..c {
            out[(ch / 8) * kk * 8 + t * 8 + (ch % 8)] = w[t * c + ch];
        }
    }
    Ok(())
}

/// Packs ternary `w[n, g*3]` (`{-1, 0, +1}`) into `TL2` `(w_idx, w_sgn, sgn_cnt)`.
pub fn pack_tl2_weights(
    w: &[i8],
    w_idx: &mut [u8],
    w_sgn: &mut [u8],
    sgn_cnt: &mut [u16],
    n: usize,
    g: usize,
) -> Result<(), Gr4NeonError> {
    require(n >= 16 && n.is_multiple_of(16), "pack_tl2 n")?;
    require(g <= usize::from(u16::MAX), "pack_tl2 g > 65535")?;
    let kp = check_mul(g, 3, "pack_tl2 kp")?;
    let w_need = check_mul(n, kp, "pack_tl2 w")?;
    check_len("w", w.len(), w_need)?;
    validate_i8_range(&w[..w_need], -1, 1)?;
    let pg = check_mul(n / 16, g, "pack_tl2 pg")?;
    check_len("w_idx", w_idx.len(), check_mul(pg, 8, "pack_tl2 wi")?)?;
    check_len("w_sgn", w_sgn.len(), check_mul(pg, 2, "pack_tl2 ws")?)?;
    check_len("sgn_cnt", sgn_cnt.len(), n)?;
    sgn_cnt[..n].fill(0);
    for p in 0..(n / 16) {
        for gi in 0..g {
            let mut s0 = 0_u8;
            let mut s1 = 0_u8;
            for j in 0..8 {
                let (i0, n0) = encode_tl2_triplet(&w[(p * 16 + j) * kp + gi * 3..]);
                let (i1, n1) = encode_tl2_triplet(&w[(p * 16 + 8 + j) * kp + gi * 3..]);
                w_idx[(p * g + gi) * 8 + j] = i0 | (i1 << 4);
                if n0 {
                    s0 |= 1 << j;
                    sgn_cnt[p * 16 + j] += 1;
                }
                if n1 {
                    s1 |= 1 << j;
                    sgn_cnt[p * 16 + 8 + j] += 1;
                }
            }
            w_sgn[(p * g + gi) * 2] = s0;
            w_sgn[(p * g + gi) * 2 + 1] = s1;
        }
    }
    Ok(())
}

#[inline]
fn encode_tl2_triplet(t: &[i8]) -> (u8, bool) {
    let code = (i32::from(t[0]) + 1) + 3 * (i32::from(t[1]) + 1) + 9 * (i32::from(t[2]) + 1);
    if code >= 13 {
        ((code - 13) as u8, false)
    } else {
        ((13 - code) as u8, true)
    }
}

/// Packs binary `w[n, g*4]` (`{-1, +1}`) into `U1e` `(w_nib, sgn_cnt)`.
pub fn pack_w1a8_lut4_weights(
    w: &[i8],
    w_nib: &mut [u8],
    sgn_cnt: &mut [u16],
    n: usize,
    g: usize,
) -> Result<(), Gr4NeonError> {
    require(n >= 16 && n.is_multiple_of(16), "pack_u1e n")?;
    require(g <= usize::from(u16::MAX), "pack_u1e g > 65535")?;
    let k = check_mul(g, 4, "pack_u1e k")?;
    let w_need = check_mul(n, k, "pack_u1e w")?;
    check_len("w", w.len(), w_need)?;
    for &v in &w[..w_need] {
        if v != -1 && v != 1 {
            return Err(Gr4NeonError::WeightOutOfRange {
                value: i32::from(v),
                min: -1,
                max: 1,
            });
        }
    }
    check_len(
        "w_nib",
        w_nib.len(),
        check_mul(check_mul(n / 16, g, "pack_u1e")?, 8, "pack_u1e")?,
    )?;
    check_len("sgn_cnt", sgn_cnt.len(), n)?;
    sgn_cnt[..n].fill(0);
    for p in 0..(n / 16) {
        for gi in 0..g {
            for j in 0..8 {
                let (lo, n0) = encode_w1_quad(&w[(p * 16 + j) * k + gi * 4..]);
                let (hi, n1) = encode_w1_quad(&w[(p * 16 + 8 + j) * k + gi * 4..]);
                w_nib[(p * g + gi) * 8 + j] = lo | (hi << 4);
                sgn_cnt[p * 16 + j] += u16::from(n0);
                sgn_cnt[p * 16 + 8 + j] += u16::from(n1);
            }
        }
    }
    Ok(())
}

#[inline]
fn encode_w1_quad(q: &[i8]) -> (u8, bool) {
    let neg = q[3] < 0;
    let flip = if neg { -1 } else { 1 };
    let mut idx = 0_u8;
    for (bit, &v) in q[..3].iter().enumerate() {
        if v * flip > 0 {
            idx |= 1 << bit;
        }
    }
    if neg {
        idx |= 8;
    }
    (idx, neg)
}

/// Computes `U4a` `shift_off[g] = dy * in_w * c + dx * c + g * 8` from `(dy, dx)` pairs.
pub fn compute_shift_offsets(
    deltas: &[(i8, i8)],
    in_w: usize,
    c: usize,
    out: &mut [i32],
) -> Result<(), Gr4NeonError> {
    require(c >= 1, "shift c")?;
    let groups = c.div_ceil(8);
    check_len("deltas", deltas.len(), groups)?;
    check_len("out", out.len(), groups)?;
    let in_rs = i64::try_from(check_mul(in_w, c, "shift rs")?)
        .map_err(|_| Gr4NeonError::InvalidShape("shift rs"))?;
    let c64 = i64::try_from(c).map_err(|_| Gr4NeonError::InvalidShape("shift c"))?;
    for (g, &(dy, dx)) in deltas[..groups].iter().enumerate() {
        let g8 = i64::try_from(g)
            .ok()
            .and_then(|v| v.checked_mul(8))
            .ok_or(Gr4NeonError::InvalidShape("shift off overflow"))?;
        let v = i64::from(dy)
            .checked_mul(in_rs)
            .and_then(|a| a.checked_add(i64::from(dx).checked_mul(c64)?))
            .and_then(|a| a.checked_add(g8))
            .ok_or(Gr4NeonError::InvalidShape("shift off overflow"))?;
        out[g] = i32::try_from(v).map_err(|_| Gr4NeonError::InvalidShape("shift off overflow"))?;
    }
    Ok(())
}
