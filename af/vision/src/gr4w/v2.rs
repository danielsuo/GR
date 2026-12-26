//! Fail-closed, zero-heap `GR4W v2` executable NHWC DAG container parser.
//!
//! Stores per-expert `ep_params` (`[f32; 4]`), liveness-colored `Q16.16` arena
//! slots, static NHWC DAG ops (`Conv2d`, `Shift`, `UpAdd`, `Gap`), an optional
//! `U5a` `1`-of-`K` MoE router blob, and an explicit `[K, num_weights]` index
//! table of 8-byte-aligned signed-`s8` (`zp = 0`) weight blobs.

use super::{
    align8, check_s8_shift_max, check_zero_pad, rd_f32, rd_i32, rd_i32_fast, rd_u16, rd_u16_fast,
    rd_u32, rd_u32_fast, validate_i4_bytes, validate_i8_bytes, validate_rq_block,
    validate_tern_bytes, verify_common_header, Gr4wError, GR4W_FLAG_G1_SINGLE_FRAME,
    GR4W_FLAG_HAS_DELTA, GR4W_FLAG_HAS_MOE, GR4W_HEADER_BYTES, GR4W_MAX_EXPERTS,
    GR4W_Q16_SHIFT_MAX,
};
use crate::afnn::{AFNN_ALIGN, AFNN_MAX_RAM_BYTES, SHIFT32_MIN};

pub(super) const NONE_U16: u16 = 0xFFFF;
pub(super) const MAX_V2_SLOTS: usize = 256;
pub(super) const MAX_V2_OPS: usize = 256;
pub(super) const MAX_V2_WEIGHTS: usize = 256;
pub(super) const MAX_V2_ROUTER_DIM: usize = 64;
pub(super) const MAX_V2_META_DIM: usize = 64;
pub(super) const MAX_V2_HEAD_CH: usize = 512;
pub(super) const W_HDR_BYTES: usize = 16;
pub(super) const ACT_RELU_PRE: u8 = 1;
pub(super) const ACT_RELU_POST: u8 = 2;

/// Model family carried by a `GR4W v2` container.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gr4wModelKind {
    /// Pre-S1 multi-plane `SceneNet-U` (`19`-D ROI output + `U5` tile-delta).
    SceneNet = 0,
    /// On-S1 4-scale cost-volume `SplitPupilNet-UT` (`6`-D output).
    SplitPupil = 1,
    /// On-S1 2-frame `DefocusNet-2` (`4`-D output).
    Defocus2 = 2,
    /// On-S1 3-frame `DefocusNet-3` (`4`-D output, parabola-anchored).
    Defocus3 = 3,
    /// G3 exact signed-`s8` `PolicyNet-17k` (`28 -> 112 -> 112 -> 6`).
    Policy = 4,
}

impl Gr4wModelKind {
    fn from_u8(v: u8) -> Result<Self, Gr4wError> {
        match v {
            0 => Ok(Self::SceneNet),
            1 => Ok(Self::SplitPupil),
            2 => Ok(Self::Defocus2),
            3 => Ok(Self::Defocus3),
            4 => Ok(Self::Policy),
            _ => Err(Gr4wError::InvalidHeader("unknown v2 model kind")),
        }
    }
}

/// Packed weight format inside a `GR4W v2` weight blob.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gr4wWeightFmt {
    DenseW8 = 0,
    DenseW5 = 1,
    DenseW4 = 2,
    DenseTern = 3,
    BcsrW8x4 = 4,
    BcsrW4x4 = 5,
    BcsrTern1x12 = 6,
    Shift = 7,
}

impl Gr4wWeightFmt {
    pub(super) fn from_u8(v: u8) -> Result<Self, Gr4wError> {
        match v {
            0 => Ok(Self::DenseW8),
            1 => Ok(Self::DenseW5),
            2 => Ok(Self::DenseW4),
            3 => Ok(Self::DenseTern),
            4 => Ok(Self::BcsrW8x4),
            5 => Ok(Self::BcsrW4x4),
            6 => Ok(Self::BcsrTern1x12),
            7 => Ok(Self::Shift),
            _ => Err(Gr4wError::InvalidLayer("unknown v2 weight format")),
        }
    }
}

/// Per-channel requantization mode inside a `GR4W v2` weight blob.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gr4wRqMode {
    /// `mul_q31_s32(acc, mult[c], shift[c]) + bias_q16[c]` (signed `mult`, `shift in [-31, 30]`).
    Q16PostBias = 0,
    /// `requant_sym_s8(acc, bias[c], mult[c], shift[c])` (`mult >= 0`, `shift in [-31, 15]`).
    S8PreBias = 1,
    /// No requantization block (un-normalized `U4a` shift only).
    Identity = 2,
}

impl Gr4wRqMode {
    pub(super) fn from_u8(v: u8) -> Result<Self, Gr4wError> {
        match v {
            0 => Ok(Self::Q16PostBias),
            1 => Ok(Self::S8PreBias),
            2 => Ok(Self::Identity),
            _ => Err(Gr4wError::InvalidLayer("unknown v2 rq_mode")),
        }
    }
}

/// Static NHWC DAG opcode in `GR4W v2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gr4wOpKind {
    Conv2d = 0,
    Shift = 1,
    UpAdd = 2,
    Gap = 3,
}

impl Gr4wOpKind {
    pub(super) fn from_u8(v: u8) -> Result<Self, Gr4wError> {
        match v {
            0 => Ok(Self::Conv2d),
            1 => Ok(Self::Shift),
            2 => Ok(Self::UpAdd),
            3 => Ok(Self::Gap),
            _ => Err(Gr4wError::InvalidLayer("unknown v2 op kind")),
        }
    }
}

/// Liveness-colored NHWC tensor slot in the `i32` `Q16.16` arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gr4wSlotDesc {
    pub off: usize,
    pub h: usize,
    pub w: usize,
    pub c: usize,
}

impl Gr4wSlotDesc {
    #[inline]
    pub const fn elems(&self) -> usize {
        self.h * self.w * self.c
    }

    #[inline]
    pub(super) const fn overlaps(&self, other: &Self) -> bool {
        self.off < other.off + other.elems() && other.off < self.off + self.elems()
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct V2Op {
    pub kind: Gr4wOpKind,
    pub act: u8,
    pub is_dw: bool,
    pub ti: usize,
    pub to: usize,
    pub ta: Option<usize>,
    pub wi: Option<usize>,
    pub kh: usize,
    pub kw: usize,
    pub sh: usize,
    pub sw: usize,
    pub ph: usize,
    pub pw: usize,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct V2WeightHdr {
    pub fmt: Gr4wWeightFmt,
    pub rq: Gr4wRqMode,
    pub oc: usize,
    pub k: usize,
    pub q_in_mult: i32,
    pub q_in_shift: i8,
    pub pay_off: usize,
}

/// Zero-copy, fully validated `GR4W v2` executable DAG model.
#[derive(Debug, Clone, Copy)]
pub struct Gr4wModel<'a> {
    raw: &'a [u8],
    crc32: u32,
    flags: u16,
    kind: Gr4wModelKind,
    num_experts: usize,
    num_ops: usize,
    num_slots: usize,
    num_weights: usize,
    in_hwc: (usize, usize, usize),
    meta_dim: usize,
    router_dim: usize,
    arena_elems: usize,
    scratch_i8_len: usize,
    outs: [usize; 3],
    head_base: usize,
    ep_off: usize,
    sl_off: usize,
    op_off: usize,
    wi_off: usize,
    router_off: usize,
    router_len: usize,
}

pub(super) fn read_weight_hdr_fast(blob: &[u8]) -> V2WeightHdr {
    let fmt = match blob[0] {
        0 => Gr4wWeightFmt::DenseW8,
        1 => Gr4wWeightFmt::DenseW5,
        2 => Gr4wWeightFmt::DenseW4,
        3 => Gr4wWeightFmt::DenseTern,
        4 => Gr4wWeightFmt::BcsrW8x4,
        5 => Gr4wWeightFmt::BcsrW4x4,
        6 => Gr4wWeightFmt::BcsrTern1x12,
        _ => Gr4wWeightFmt::Shift,
    };
    let rq = match blob[1] {
        0 => Gr4wRqMode::Q16PostBias,
        1 => Gr4wRqMode::S8PreBias,
        _ => Gr4wRqMode::Identity,
    };
    let oc = usize::from(rd_u16_fast(blob, 4));
    let k = usize::from(rd_u16_fast(blob, 6));
    let q_in_mult = rd_i32_fast(blob, 8);
    let q_in_shift = blob[12] as i8;
    let pay_off = if rq == Gr4wRqMode::Identity {
        W_HDR_BYTES
    } else {
        W_HDR_BYTES + oc * 9
    };
    V2WeightHdr {
        fmt,
        rq,
        oc,
        k,
        q_in_mult,
        q_in_shift,
        pay_off,
    }
}

fn validate_bcsr_v2(
    blob: &[u8],
    pay_off: usize,
    oc: usize,
    k: usize,
    blk_w: usize,
    fmt: Gr4wWeightFmt,
) -> Result<usize, Gr4wError> {
    if k == 0 {
        return Err(Gr4wError::InvalidBcsr("bcsr k == 0"));
    }
    let nb = k.div_ceil(blk_w);
    let nnz = rd_u32(blob, pay_off)? as usize;
    let max_nnz = oc
        .checked_mul(nb)
        .ok_or(Gr4wError::InvalidBcsr("nnz overflow"))?;
    if nnz > max_nnz {
        return Err(Gr4wError::InvalidBcsr("nnz exceeds oc * nb"));
    }
    let rp_off = pay_off + 4;
    let rp_bytes = oc
        .checked_add(1)
        .and_then(|n| n.checked_mul(4))
        .ok_or(Gr4wError::InvalidBcsr("rp overflow"))?;
    let ci_off = rp_off
        .checked_add(rp_bytes)
        .ok_or(Gr4wError::InvalidBcsr("rp overflow"))?;
    let ci_bytes = nnz
        .checked_mul(2)
        .ok_or(Gr4wError::InvalidBcsr("ci overflow"))?;
    let va_off = ci_off
        .checked_add(ci_bytes)
        .ok_or(Gr4wError::InvalidBcsr("ci overflow"))?;
    let v_cnt = nnz
        .checked_mul(blk_w)
        .ok_or(Gr4wError::InvalidBcsr("val overflow"))?;
    let v_len = match fmt {
        Gr4wWeightFmt::BcsrW8x4 => v_cnt,
        Gr4wWeightFmt::BcsrW4x4 => v_cnt / 2,
        Gr4wWeightFmt::BcsrTern1x12 => v_cnt / 4,
        _ => return Err(Gr4wError::InvalidBcsr("unexpected bcsr fmt")),
    };
    let end = va_off
        .checked_add(v_len)
        .ok_or(Gr4wError::InvalidBcsr("end overflow"))?;
    if end > blob.len() {
        return Err(Gr4wError::Truncated {
            needed: end,
            actual: blob.len(),
        });
    }
    let mut prev = rd_u32_fast(blob, rp_off) as usize;
    if prev != 0 {
        return Err(Gr4wError::InvalidBcsr("row_ptr[0] != 0"));
    }
    for r in 0..oc {
        let cur = rd_u32_fast(blob, rp_off + (r + 1) * 4) as usize;
        if cur < prev || cur > nnz {
            return Err(Gr4wError::InvalidBcsr("non-monotonic row_ptr"));
        }
        let mut last_c: Option<usize> = None;
        for idx in prev..cur {
            let c = usize::from(rd_u16_fast(blob, ci_off + idx * 2));
            if c >= nb {
                return Err(Gr4wError::InvalidBcsr("col_idx >= nb"));
            }
            if last_c.is_some_and(|lc| c <= lc) {
                return Err(Gr4wError::InvalidBcsr("col_idx not strictly increasing"));
            }
            last_c = Some(c);
        }
        prev = cur;
    }
    if prev != nnz {
        return Err(Gr4wError::InvalidBcsr("row_ptr[last] != nnz"));
    }
    match fmt {
        Gr4wWeightFmt::BcsrW8x4 => validate_i8_bytes(&blob[va_off..end], -127, 127)?,
        Gr4wWeightFmt::BcsrW4x4 => validate_i4_bytes(&blob[va_off..end], v_cnt, true)?,
        Gr4wWeightFmt::BcsrTern1x12 => validate_tern_bytes(&blob[va_off..end], v_cnt)?,
        _ => {}
    }
    Ok(end)
}

fn validate_weight_blob(blob: &[u8]) -> Result<V2WeightHdr, Gr4wError> {
    if blob.len() < W_HDR_BYTES {
        return Err(Gr4wError::Truncated {
            needed: W_HDR_BYTES,
            actual: blob.len(),
        });
    }
    if !blob.len().is_multiple_of(AFNN_ALIGN) {
        return Err(Gr4wError::Unaligned(blob.len()));
    }
    let fmt = Gr4wWeightFmt::from_u8(blob[0])?;
    let rq = Gr4wRqMode::from_u8(blob[1])?;
    if blob[2] != 0 || blob[3] != 0 {
        return Err(Gr4wError::NonZeroPoint);
    }
    let oc = usize::from(rd_u16(blob, 4)?);
    let k = usize::from(rd_u16(blob, 6)?);
    if oc == 0 {
        return Err(Gr4wError::InvalidLayer("weight oc == 0"));
    }
    let q_in_mult = rd_i32(blob, 8)?;
    let q_in_shift = blob[12] as i8;
    if q_in_mult < 0 {
        return Err(Gr4wError::InvalidLayer("negative q_in_mult"));
    }
    if i32::from(q_in_shift) < SHIFT32_MIN || i32::from(q_in_shift) > GR4W_Q16_SHIFT_MAX {
        return Err(Gr4wError::ShiftOutOfRange(i32::from(q_in_shift)));
    }
    check_zero_pad(&blob[13..16], "non-zero v2 weight header pad")?;
    let pay_off = match rq {
        Gr4wRqMode::Q16PostBias => {
            validate_rq_block(blob, W_HDR_BYTES, oc, true, GR4W_Q16_SHIFT_MAX)?
        }
        Gr4wRqMode::S8PreBias => {
            if fmt != Gr4wWeightFmt::DenseW8 {
                return Err(Gr4wError::InvalidLayer("S8PreBias requires DenseW8"));
            }
            validate_rq_block(blob, W_HDR_BYTES, oc, false, check_s8_shift_max())?
        }
        Gr4wRqMode::Identity => {
            if fmt != Gr4wWeightFmt::Shift {
                return Err(Gr4wError::InvalidLayer("Identity rq requires Shift"));
            }
            W_HDR_BYTES
        }
    };
    let raw_end = match fmt {
        Gr4wWeightFmt::Shift => {
            if k != 0 {
                return Err(Gr4wError::InvalidLayer("Shift weight must have k == 0"));
            }
            let end = pay_off
                .checked_add(oc * 2)
                .ok_or(Gr4wError::InvalidLayer("shift overflow"))?;
            if end > blob.len() {
                return Err(Gr4wError::Truncated {
                    needed: end,
                    actual: blob.len(),
                });
            }
            validate_i8_bytes(&blob[pay_off..end], -1, 1)?;
            end
        }
        Gr4wWeightFmt::DenseW8 | Gr4wWeightFmt::DenseW5 => {
            if k == 0 {
                return Err(Gr4wError::InvalidLayer("dense weight k == 0"));
            }
            let cnt = oc
                .checked_mul(k)
                .ok_or(Gr4wError::InvalidLayer("dense overflow"))?;
            let end = pay_off
                .checked_add(cnt)
                .ok_or(Gr4wError::InvalidLayer("dense overflow"))?;
            if end > blob.len() {
                return Err(Gr4wError::Truncated {
                    needed: end,
                    actual: blob.len(),
                });
            }
            let lim = if fmt == Gr4wWeightFmt::DenseW5 {
                28
            } else {
                127
            };
            validate_i8_bytes(&blob[pay_off..end], -lim, lim)?;
            end
        }
        Gr4wWeightFmt::DenseW4 => {
            if k == 0 {
                return Err(Gr4wError::InvalidLayer("dense w4 k == 0"));
            }
            let cnt = oc
                .checked_mul(k)
                .ok_or(Gr4wError::InvalidLayer("dense overflow"))?;
            let end = pay_off
                .checked_add(cnt.div_ceil(2))
                .ok_or(Gr4wError::InvalidLayer("dense overflow"))?;
            if end > blob.len() {
                return Err(Gr4wError::Truncated {
                    needed: end,
                    actual: blob.len(),
                });
            }
            validate_i4_bytes(&blob[pay_off..end], cnt, true)?;
            end
        }
        Gr4wWeightFmt::DenseTern => {
            if k == 0 {
                return Err(Gr4wError::InvalidLayer("dense tern k == 0"));
            }
            let cnt = oc
                .checked_mul(k)
                .ok_or(Gr4wError::InvalidLayer("dense overflow"))?;
            let end = pay_off
                .checked_add(cnt.div_ceil(4))
                .ok_or(Gr4wError::InvalidLayer("dense overflow"))?;
            if end > blob.len() {
                return Err(Gr4wError::Truncated {
                    needed: end,
                    actual: blob.len(),
                });
            }
            validate_tern_bytes(&blob[pay_off..end], cnt)?;
            end
        }
        Gr4wWeightFmt::BcsrW8x4 | Gr4wWeightFmt::BcsrW4x4 => {
            validate_bcsr_v2(blob, pay_off, oc, k, 4, fmt)?
        }
        Gr4wWeightFmt::BcsrTern1x12 => validate_bcsr_v2(blob, pay_off, oc, k, 12, fmt)?,
    };
    if align8(raw_end)? != blob.len() {
        return Err(Gr4wError::InvalidLayer("v2 weight blob size mismatch"));
    }
    check_zero_pad(&blob[raw_end..], "non-zero v2 weight blob pad")?;
    Ok(V2WeightHdr {
        fmt,
        rq,
        oc,
        k,
        q_in_mult,
        q_in_shift,
        pay_off,
    })
}

fn check_conv_out(dim: usize, k: usize, s: usize, p: usize) -> Result<usize, Gr4wError> {
    if k == 0 || s == 0 || k > 7 || s > 4 || p > 4 {
        return Err(Gr4wError::InvalidLayer(
            "conv kernel/stride/pad out of range",
        ));
    }
    let padded = dim + 2 * p;
    if padded < k {
        return Err(Gr4wError::InvalidLayer("conv input smaller than kernel"));
    }
    Ok((padded - k) / s + 1)
}

impl<'a> Gr4wModel<'a> {
    /// Parses and exhaustively validates a `GR4W v2` executable DAG container.
    pub fn parse(raw: &'a [u8]) -> Result<Self, Gr4wError> {
        let crc32 = verify_common_header(raw, 2)?;
        let flags = rd_u16(raw, 6)?;
        let valid_flags = GR4W_FLAG_HAS_MOE | GR4W_FLAG_HAS_DELTA | GR4W_FLAG_G1_SINGLE_FRAME;
        if (flags & !valid_flags) != 0 {
            return Err(Gr4wError::InvalidHeader("reserved v2 flag bit set"));
        }
        let k_exp = usize::from(rd_u16(raw, 8)?);
        if k_exp == 0 || k_exp > GR4W_MAX_EXPERTS {
            return Err(Gr4wError::InvalidHeader("num_experts outside 1..=16"));
        }
        if ((flags & GR4W_FLAG_HAS_MOE) != 0) != (k_exp > 1) {
            return Err(Gr4wError::InvalidHeader(
                "HAS_MOE flag mismatches num_experts",
            ));
        }
        let num_ops = usize::from(rd_u16(raw, 10)?);
        let payload_off = rd_u32(raw, 20)? as usize;
        let arena_elems = rd_u32(raw, 24)? as usize;
        let scratch_i8_len = rd_u32(raw, 28)? as usize;
        let kind = Gr4wModelKind::from_u8(raw[32])?;
        let in_hwc = (
            usize::from(raw[33]),
            usize::from(raw[34]),
            usize::from(raw[35]),
        );
        if in_hwc.0 == 0 || in_hwc.1 == 0 || in_hwc.2 == 0 {
            return Err(Gr4wError::InvalidHeader("zero input dimension"));
        }
        let num_slots = usize::from(rd_u16(raw, 36)?);
        let num_weights = usize::from(rd_u16(raw, 38)?);
        let meta_dim = usize::from(rd_u16(raw, 40)?);
        let router_dim = usize::from(rd_u16(raw, 42)?);
        if num_ops > MAX_V2_OPS
            || num_slots > MAX_V2_SLOTS
            || num_weights == 0
            || num_weights > MAX_V2_WEIGHTS
            || meta_dim > MAX_V2_META_DIM
            || router_dim > MAX_V2_ROUTER_DIM
        {
            return Err(Gr4wError::InvalidHeader("v2 table count exceeds bound"));
        }
        let out_packed = rd_u32(raw, 44)?;
        let outs = [
            (out_packed & 0xFF) as usize,
            ((out_packed >> 8) & 0xFF) as usize,
            ((out_packed >> 16) & 0xFF) as usize,
        ];
        let head_base = ((out_packed >> 24) & 0xFF) as usize;
        let router_off = rd_u32(raw, 48)? as usize;
        let router_len = rd_u32(raw, 52)? as usize;
        check_zero_pad(&raw[56..64], "non-zero v2 header reserved bytes")?;

        let total_ram = (raw.len() as u64)
            .saturating_add((arena_elems as u64).saturating_mul(4))
            .saturating_add(scratch_i8_len as u64);
        if total_ram > AFNN_MAX_RAM_BYTES as u64 {
            return Err(Gr4wError::RamCapExceeded {
                requested: total_ram,
                cap: AFNN_MAX_RAM_BYTES,
            });
        }

        let ep_off = GR4W_HEADER_BYTES;
        let sl_off = ep_off + k_exp * 16;
        let op_off = sl_off + num_slots * 16;
        let wi_off = op_off + num_ops * 24;
        let expect_pay = wi_off + k_exp * num_weights * 8;
        if payload_off != expect_pay || !payload_off.is_multiple_of(AFNN_ALIGN) {
            return Err(Gr4wError::InvalidHeader("v2 payload_off mismatch"));
        }
        if payload_off > raw.len() {
            return Err(Gr4wError::Truncated {
                needed: payload_off,
                actual: raw.len(),
            });
        }

        for e in 0..k_exp {
            let mut ep = [0.0_f32; 4];
            for (j, slot) in ep.iter_mut().enumerate() {
                *slot = rd_f32(raw, ep_off + e * 16 + j * 4)?;
            }
            // `ep[0]` is `in_scale` (Policy) or `sig_t` (DAG); `ep[1]` is
            // `out_scale` (Policy) or `max_p` / `max_dp` clamp bound (DAG).
            if ep[0] <= 0.0 || ep[1] <= 0.0 {
                return Err(Gr4wError::InvalidLayer(
                    "non-positive expert scale or clamp bound",
                ));
            }
        }
        for s in 0..num_slots {
            let base = sl_off + s * 16;
            let off = rd_u32(raw, base)? as usize;
            let h = usize::from(rd_u16(raw, base + 4)?);
            let w = usize::from(rd_u16(raw, base + 6)?);
            let c = usize::from(rd_u16(raw, base + 8)?);
            check_zero_pad(&raw[base + 10..base + 16], "non-zero v2 slot pad")?;
            if h == 0 || w == 0 || c == 0 {
                return Err(Gr4wError::InvalidLayer("zero slot dimension"));
            }
            let elems = h
                .checked_mul(w)
                .and_then(|v| v.checked_mul(c))
                .ok_or(Gr4wError::InvalidLayer("slot size overflow"))?;
            if off.checked_add(elems).is_none_or(|end| end > arena_elems) {
                return Err(Gr4wError::InvalidLayer("slot exceeds arena"));
            }
        }

        let mut cursor = payload_off;
        if k_exp > 1 {
            if router_dim == 0 || router_len == 0 || router_off != cursor {
                return Err(Gr4wError::InvalidHeader("missing or misplaced MoE router"));
            }
            let r_end = router_off
                .checked_add(router_len)
                .ok_or(Gr4wError::InvalidHeader("router overflow"))?;
            if r_end > raw.len() {
                return Err(Gr4wError::Truncated {
                    needed: r_end,
                    actual: raw.len(),
                });
            }
            let rh = validate_weight_blob(&raw[router_off..r_end])?;
            if rh.fmt != Gr4wWeightFmt::DenseW8
                || rh.rq != Gr4wRqMode::Q16PostBias
                || rh.oc != k_exp
                || rh.k != router_dim
            {
                return Err(Gr4wError::InvalidLayer(
                    "invalid MoE router weight shape/fmt",
                ));
            }
            cursor = r_end;
        } else if router_dim != 0 || router_off != 0 || router_len != 0 {
            return Err(Gr4wError::InvalidHeader("unexpected router on K=1 model"));
        }

        let mut e0_shapes = [(0_u16, 0_u16, false, Gr4wRqMode::Q16PostBias); MAX_V2_WEIGHTS];
        for e in 0..k_exp {
            for (wi, shape0) in e0_shapes.iter_mut().enumerate().take(num_weights) {
                let idx_off = wi_off + (e * num_weights + wi) * 8;
                let off = rd_u32(raw, idx_off)? as usize;
                let len = rd_u32(raw, idx_off + 4)? as usize;
                if off != cursor || !off.is_multiple_of(AFNN_ALIGN) {
                    return Err(Gr4wError::InvalidLayer("non-contiguous v2 weight blob"));
                }
                let end = off
                    .checked_add(len)
                    .ok_or(Gr4wError::InvalidLayer("weight end overflow"))?;
                if end > raw.len() {
                    return Err(Gr4wError::Truncated {
                        needed: end,
                        actual: raw.len(),
                    });
                }
                let wh = validate_weight_blob(&raw[off..end])?;
                let sig = (
                    wh.oc as u16,
                    wh.k as u16,
                    wh.fmt == Gr4wWeightFmt::Shift,
                    wh.rq,
                );
                if e == 0 {
                    *shape0 = sig;
                } else if *shape0 != sig {
                    return Err(Gr4wError::InvalidLayer("expert weight shape mismatch"));
                }
                cursor = end;
            }
        }
        if cursor != raw.len() {
            return Err(Gr4wError::InvalidLayer("trailing bytes after v2 payload"));
        }

        let model = Self {
            raw,
            crc32,
            flags,
            kind,
            num_experts: k_exp,
            num_ops,
            num_slots,
            num_weights,
            in_hwc,
            meta_dim,
            router_dim,
            arena_elems,
            scratch_i8_len,
            outs,
            head_base,
            ep_off,
            sl_off,
            op_off,
            wi_off,
            router_off,
            router_len,
        };
        model.validate_dag_and_heads(&e0_shapes)?;
        Ok(model)
    }

    fn validate_dag_and_heads(
        &self,
        e0: &[(u16, u16, bool, Gr4wRqMode); MAX_V2_WEIGHTS],
    ) -> Result<(), Gr4wError> {
        if self.kind == Gr4wModelKind::Policy {
            if self.num_ops != 0
                || self.num_slots != 0
                || self.num_experts != 1
                || self.head_base != 0
                || self.num_weights != 3
                || self.meta_dim != 28
            {
                return Err(Gr4wError::InvalidHeader("invalid PolicyNet v2 layout"));
            }
            let want = [(112, 28), (112, 112), (6, 112)];
            for (i, &(oc, k)) in want.iter().enumerate() {
                if e0[i] != (oc, k, false, Gr4wRqMode::S8PreBias) {
                    return Err(Gr4wError::InvalidLayer("invalid PolicyNet layer shape"));
                }
            }
            let ep = self.expert_params(0)?;
            if ep[0] <= 0.0 || ep[1] <= 0.0 {
                return Err(Gr4wError::InvalidLayer("invalid PolicyNet in/out scale"));
            }
            return Ok(());
        }

        if self.num_slots == 0 || self.head_base > self.num_weights {
            return Err(Gr4wError::InvalidHeader("invalid DAG slot/head_base"));
        }
        let s0 = self.slot(0);
        if (s0.h, s0.w, s0.c) != self.in_hwc {
            return Err(Gr4wError::InvalidLayer("slot 0 mismatches in_hwc"));
        }
        for oi in 0..self.num_ops {
            let base = self.op_off + oi * 24;
            let kind = Gr4wOpKind::from_u8(self.raw[base])?;
            let act = self.raw[base + 1];
            let dw = self.raw[base + 2];
            if (act & !(ACT_RELU_PRE | ACT_RELU_POST)) != 0 || dw > 1 || self.raw[base + 3] != 0 {
                return Err(Gr4wError::InvalidLayer("invalid v2 op flags"));
            }
            check_zero_pad(&self.raw[base + 18..base + 24], "non-zero v2 op pad")?;
            let op = self.op(oi);
            if op.ti >= self.num_slots || op.to >= self.num_slots {
                return Err(Gr4wError::IndexOutOfBounds("op slot"));
            }
            let si = self.slot(op.ti);
            let so = self.slot(op.to);
            if si.overlaps(&so) {
                return Err(Gr4wError::InvalidLayer("op input overlaps output slot"));
            }
            if let Some(ta) = op.ta {
                if ta >= self.num_slots {
                    return Err(Gr4wError::IndexOutOfBounds("op add slot"));
                }
                if self.slot(ta).overlaps(&so) {
                    return Err(Gr4wError::InvalidLayer("op add overlaps output slot"));
                }
            }
            match kind {
                Gr4wOpKind::Conv2d => {
                    let wi = op
                        .wi
                        .ok_or(Gr4wError::InvalidLayer("conv missing weight"))?;
                    if wi >= self.head_base {
                        return Err(Gr4wError::IndexOutOfBounds("conv weight"));
                    }
                    let (oc, k, is_shift, rq) = e0[wi];
                    if is_shift || rq != Gr4wRqMode::Q16PostBias {
                        return Err(Gr4wError::InvalidLayer("conv weight type mismatch"));
                    }
                    let oh = check_conv_out(si.h, op.kh, op.sh, op.ph)?;
                    let ow = check_conv_out(si.w, op.kw, op.sw, op.pw)?;
                    if (oh, ow, usize::from(oc)) != (so.h, so.w, so.c) {
                        return Err(Gr4wError::InvalidLayer("conv output shape mismatch"));
                    }
                    let want_k = if op.is_dw {
                        if si.c != so.c {
                            return Err(Gr4wError::InvalidLayer("dw conv c_in != c_out"));
                        }
                        op.kh * op.kw
                    } else {
                        op.kh * op.kw * si.c
                    };
                    if usize::from(k) != want_k || si.elems() > self.scratch_i8_len {
                        return Err(Gr4wError::InvalidLayer("conv k or scratch mismatch"));
                    }
                    if let Some(ta) = op.ta {
                        let sa = self.slot(ta);
                        if (sa.h, sa.w, sa.c) != (so.h, so.w, so.c) {
                            return Err(Gr4wError::InvalidLayer("conv residual shape mismatch"));
                        }
                    }
                }
                Gr4wOpKind::Shift => {
                    let wi = op
                        .wi
                        .ok_or(Gr4wError::InvalidLayer("shift missing weight"))?;
                    if wi >= self.head_base {
                        return Err(Gr4wError::IndexOutOfBounds("shift weight"));
                    }
                    let (oc, _, is_shift, _) = e0[wi];
                    if !is_shift
                        || usize::from(oc) != si.c
                        || (si.h, si.w, si.c) != (so.h, so.w, so.c)
                    {
                        return Err(Gr4wError::InvalidLayer("shift shape mismatch"));
                    }
                    if let Some(ta) = op.ta {
                        let sa = self.slot(ta);
                        if (sa.h, sa.w, sa.c) != (so.h, so.w, so.c) {
                            return Err(Gr4wError::InvalidLayer("shift residual shape mismatch"));
                        }
                    }
                }
                Gr4wOpKind::UpAdd => {
                    let ta = op.ta.ok_or(Gr4wError::InvalidLayer("up_add missing rhs"))?;
                    let sb = self.slot(ta);
                    if (si.h, si.w, si.c) != (so.h, so.w, so.c) || sb.c != si.c {
                        return Err(Gr4wError::InvalidLayer("up_add shape mismatch"));
                    }
                }
                Gr4wOpKind::Gap => {
                    if (so.h, so.w, so.c) != (1, 1, si.c) || op.ta.is_some() {
                        return Err(Gr4wError::InvalidLayer("gap shape mismatch"));
                    }
                }
            }
        }

        let hb = self.head_base;
        let q16 = |idx: usize| -> Result<(usize, usize), Gr4wError> {
            let (oc, k, is_shift, rq) = e0[idx];
            if is_shift || rq != Gr4wRqMode::Q16PostBias {
                return Err(Gr4wError::InvalidLayer("head weight must be Q16PostBias"));
            }
            Ok((usize::from(oc), usize::from(k)))
        };
        match self.kind {
            Gr4wModelKind::SceneNet => {
                if self.num_weights != hb + 4
                    || self.outs.iter().any(|&o| o >= self.num_slots)
                    || self.in_hwc.2 < 3
                {
                    return Err(Gr4wError::InvalidLayer("invalid SceneNet head/outs"));
                }
                let (p2, p4, dm) = (
                    self.slot(self.outs[0]),
                    self.slot(self.outs[1]),
                    self.slot(self.outs[2]),
                );
                let (tp_oc, tp_k) = q16(hb)?;
                let (tf_oc, tf_k) = q16(hb + 1)?;
                let (gp_oc, gp_k) = q16(hb + 2)?;
                let (oh_oc, oh_k) = q16(hb + 3)?;
                if p2.c > MAX_V2_HEAD_CH
                    || p4.c > MAX_V2_HEAD_CH
                    || dm.c != 3
                    || (tp_oc, tp_k) != (64, p2.c)
                    || (tf_oc, tf_k) != (1, 64)
                    || gp_k != p4.c + 64 + 27 + self.meta_dim
                    || gp_k > MAX_V2_HEAD_CH
                    || gp_oc > MAX_V2_HEAD_CH
                    || (oh_oc, oh_k) != (10, gp_oc)
                {
                    return Err(Gr4wError::InvalidLayer("SceneNet head dims mismatch"));
                }
            }
            Gr4wModelKind::SplitPupil => {
                if self.num_weights != hb + 6
                    || self.outs[0] >= self.num_slots
                    || self.in_hwc != (9, 33, 10)
                    || self.meta_dim < 23
                {
                    return Err(Gr4wError::InvalidLayer("invalid SplitPupil head/input"));
                }
                let hs = self.slot(self.outs[0]);
                let (f0_oc, f0_k) = q16(hb)?;
                let (f1_oc, f1_k) = q16(hb + 1)?;
                let (fl_oc, fl_k) = q16(hb + 2)?;
                let (mf_oc, mf_k) = q16(hb + 3)?;
                let (fu_oc, fu_k) = q16(hb + 4)?;
                let (oh_oc, oh_k) = q16(hb + 5)?;
                if (hs.h, hs.w) != (1, 1)
                    || f0_k != 30
                    || f0_oc > 128
                    || (f1_oc, f1_k) != (f0_oc, 3 * f0_oc)
                    || (fl_oc, fl_k) != (3, f0_oc)
                    || (mf_oc, mf_k) != (64, self.meta_dim)
                    || fu_k != hs.c + 64 + 6
                    || fu_k > MAX_V2_HEAD_CH
                    || fu_oc > MAX_V2_HEAD_CH
                    || (oh_oc, oh_k) != (7, fu_oc)
                {
                    return Err(Gr4wError::InvalidLayer("SplitPupil head dims mismatch"));
                }
            }
            Gr4wModelKind::Defocus2 | Gr4wModelKind::Defocus3 => {
                let min_meta = if self.kind == Gr4wModelKind::Defocus3 {
                    23
                } else {
                    1
                };
                if self.num_weights != hb + 4
                    || self.outs[0] >= self.num_slots
                    || self.meta_dim < min_meta
                {
                    return Err(Gr4wError::InvalidLayer("invalid Defocus head/input"));
                }
                let hs = self.slot(self.outs[0]);
                let (m0_oc, m0_k) = q16(hb)?;
                let (m1_oc, m1_k) = q16(hb + 1)?;
                let (fu_oc, fu_k) = q16(hb + 2)?;
                let (oh_oc, oh_k) = q16(hb + 3)?;
                if (hs.h, hs.w) != (1, 1)
                    || m0_k != self.meta_dim
                    || m0_oc > 128
                    || m1_k != m0_oc
                    || m1_oc > 128
                    || fu_k != hs.c + m1_oc
                    || fu_k > MAX_V2_HEAD_CH
                    || fu_oc > MAX_V2_HEAD_CH
                    || (oh_oc, oh_k) != (4, fu_oc)
                {
                    return Err(Gr4wError::InvalidLayer("Defocus head dims mismatch"));
                }
            }
            Gr4wModelKind::Policy => {}
        }
        Ok(())
    }

    pub const fn crc32(&self) -> u32 {
        self.crc32
    }
    pub const fn flags(&self) -> u16 {
        self.flags
    }
    pub const fn kind(&self) -> Gr4wModelKind {
        self.kind
    }
    pub const fn num_experts(&self) -> usize {
        self.num_experts
    }
    pub const fn num_ops(&self) -> usize {
        self.num_ops
    }
    pub const fn num_weights(&self) -> usize {
        self.num_weights
    }
    pub const fn in_hwc(&self) -> (usize, usize, usize) {
        self.in_hwc
    }
    pub const fn meta_dim(&self) -> usize {
        self.meta_dim
    }
    pub const fn router_dim(&self) -> usize {
        self.router_dim
    }
    pub const fn arena_elems(&self) -> usize {
        self.arena_elems
    }
    pub const fn scratch_i8_len(&self) -> usize {
        self.scratch_i8_len
    }
    pub const fn raw_len(&self) -> usize {
        self.raw.len()
    }
    pub const fn has_delta(&self) -> bool {
        (self.flags & GR4W_FLAG_HAS_DELTA) != 0
    }
    pub(super) const fn outs(&self) -> [usize; 3] {
        self.outs
    }
    pub(super) const fn head_base(&self) -> usize {
        self.head_base
    }

    /// Total resident RAM bytes (`weights + Q16 arena + s8 scratch`).
    pub const fn total_ram_bytes(&self) -> usize {
        self.raw.len() + self.arena_elems * 4 + self.scratch_i8_len
    }

    /// Returns `(p2, p4, dmap)` slot descriptors for a `SceneNet` model.
    pub fn scene_map_slots(&self) -> Result<(Gr4wSlotDesc, Gr4wSlotDesc, Gr4wSlotDesc), Gr4wError> {
        if self.kind != Gr4wModelKind::SceneNet {
            return Err(Gr4wError::KindMismatch);
        }
        Ok((
            self.slot(self.outs[0]),
            self.slot(self.outs[1]),
            self.slot(self.outs[2]),
        ))
    }

    pub fn expert_params(&self, expert: usize) -> Result<[f32; 4], Gr4wError> {
        if expert >= self.num_experts {
            return Err(Gr4wError::IndexOutOfBounds("expert"));
        }
        let base = self.ep_off + expert * 16;
        Ok([
            f32::from_bits(rd_u32_fast(self.raw, base)),
            f32::from_bits(rd_u32_fast(self.raw, base + 4)),
            f32::from_bits(rd_u32_fast(self.raw, base + 8)),
            f32::from_bits(rd_u32_fast(self.raw, base + 12)),
        ])
    }

    #[inline]
    pub(super) fn slot(&self, idx: usize) -> Gr4wSlotDesc {
        let base = self.sl_off + idx * 16;
        Gr4wSlotDesc {
            off: rd_u32_fast(self.raw, base) as usize,
            h: usize::from(rd_u16_fast(self.raw, base + 4)),
            w: usize::from(rd_u16_fast(self.raw, base + 6)),
            c: usize::from(rd_u16_fast(self.raw, base + 8)),
        }
    }

    #[inline]
    pub(super) fn op(&self, idx: usize) -> V2Op {
        let b = self.op_off + idx * 24;
        let kind = match self.raw[b] {
            0 => Gr4wOpKind::Conv2d,
            1 => Gr4wOpKind::Shift,
            2 => Gr4wOpKind::UpAdd,
            _ => Gr4wOpKind::Gap,
        };
        let ta_raw = rd_u16_fast(self.raw, b + 8);
        let wi_raw = rd_u16_fast(self.raw, b + 10);
        V2Op {
            kind,
            act: self.raw[b + 1],
            is_dw: self.raw[b + 2] != 0,
            ti: usize::from(rd_u16_fast(self.raw, b + 4)),
            to: usize::from(rd_u16_fast(self.raw, b + 6)),
            ta: (ta_raw != NONE_U16).then_some(usize::from(ta_raw)),
            wi: (wi_raw != NONE_U16).then_some(usize::from(wi_raw)),
            kh: usize::from(self.raw[b + 12]),
            kw: usize::from(self.raw[b + 13]),
            sh: usize::from(self.raw[b + 14]),
            sw: usize::from(self.raw[b + 15]),
            ph: usize::from(self.raw[b + 16]),
            pw: usize::from(self.raw[b + 17]),
        }
    }

    #[inline]
    pub(super) fn router_blob(&self) -> &'a [u8] {
        &self.raw[self.router_off..self.router_off + self.router_len]
    }

    #[inline]
    pub(super) fn weight_blob(&self, expert: usize, wi: usize) -> &'a [u8] {
        let idx_off = self.wi_off + (expert * self.num_weights + wi) * 8;
        let off = rd_u32_fast(self.raw, idx_off) as usize;
        let len = rd_u32_fast(self.raw, idx_off + 4) as usize;
        &self.raw[off..off + len]
    }
}
