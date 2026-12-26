//! Zero-heap `#![no_std]` integer executor for validated `GR4W v2` DAG models.
//!
//! All `Conv2d` / `Linear` / `Router` MACs execute in exact signed `s8 x i8 -> i32`
//! with `zp = 0` and overflow-free `Q31` requantization ([`mul_q31_s32`] /
//! [`requant_sym_s8`]). On ARMv7 with `feature = "neon"`, aligned pointwise
//! convolutions dispatch through [`crate::afnn::kernels::k1a_pw_q7x8_i32`] and
//! MoE routing dispatches through [`crate::afnn::kernels::u5a_moe_router_s8`].

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use super::v2::{
    read_weight_hdr_fast, Gr4wModel, Gr4wModelKind, Gr4wOpKind, Gr4wRqMode, Gr4wSlotDesc,
    Gr4wWeightFmt, V2Op, V2WeightHdr, ACT_RELU_POST, ACT_RELU_PRE, MAX_V2_HEAD_CH,
    MAX_V2_ROUTER_DIM, W_HDR_BYTES,
};
use super::{
    decode_i4_hi, decode_i4_lo, decode_tern_code, f32_to_q16, mul_q31_s32, rd_i32_fast,
    rd_u16_fast, rd_u32_fast, requant_sym_s8, round_f32_to_sym_s8, Gr4wError, GR4W_MAX_EXPERTS,
    Q16_INV_F32,
};
#[cfg(all(target_arch = "arm", feature = "neon"))]
use crate::afnn::kernels::{k1a_pw_q7x8_i32, K1Shape};
use crate::afnn::kernels::{u5a_moe_router_s8, MoeRouterCfg};
use gr_af_core::math::{exp_f32, ln_f32, tanh_f32};

/// Maximum `16x16` tile grid dimensions supported by `U5` delta (`256x256`).
const MAX_U5_TILES_SIDE: usize = 16;
/// `U5` tile size in input pixels.
pub const U5_TILE_PX: usize = 16;
/// `U5` mandatory keyframe period (every 10th frame).
pub const U5_KEYFRAME_PERIOD: u32 = 10;
/// `U5` dirty-tile fraction threshold forcing a full-frame keyframe.
pub const U5_DIRTY_KF_FRAC: f32 = 0.60;
/// Default `U5` RGB L1 tile SAD threshold.
pub const U5_DEFAULT_DIRTY_THR: f32 = 0.055;

/// Caller-supplied mutable workspace slices (zero heap allocation).
pub struct Gr4wWorkspaceMut<'a> {
    pub arena: &'a mut [i32],
    pub scratch_i8: &'a mut [i8],
}

/// Heap-backed reusable workspace (available with `feature = "alloc"`).
#[cfg(feature = "alloc")]
pub struct Gr4wWorkspace {
    arena: Vec<i32>,
    scratch_i8: Vec<i8>,
}

#[cfg(feature = "alloc")]
impl Gr4wWorkspace {
    pub fn for_model(model: &Gr4wModel<'_>) -> Self {
        Self {
            arena: vec![0_i32; model.arena_elems()],
            scratch_i8: vec![0_i8; model.scratch_i8_len()],
        }
    }

    pub fn as_mut(&mut self) -> Gr4wWorkspaceMut<'_> {
        Gr4wWorkspaceMut {
            arena: &mut self.arena,
            scratch_i8: &mut self.scratch_i8,
        }
    }
}

/// Caller-supplied `U5` temporal tile-delta cache buffers for `SceneNet`.
pub struct Gr4wDeltaBufs<'a> {
    pub cached_rgb: &'a mut [f32],
    pub cached_p2: &'a mut [i32],
    pub cached_p4: &'a mut [i32],
    pub cached_dm: &'a mut [i32],
    pub frame_idx: &'a mut u32,
    pub last_expert: &'a mut Option<usize>,
}

/// Heap-backed `U5` temporal tile-delta cache (available with `feature = "alloc"`).
#[cfg(feature = "alloc")]
pub struct Gr4wDeltaCache {
    cached_rgb: Vec<f32>,
    cached_p2: Vec<i32>,
    cached_p4: Vec<i32>,
    cached_dm: Vec<i32>,
    frame_idx: u32,
    last_expert: Option<usize>,
}

#[cfg(feature = "alloc")]
impl Gr4wDeltaCache {
    pub fn for_model(model: &Gr4wModel<'_>) -> Result<Self, Gr4wError> {
        let (p2, p4, dm) = model.scene_map_slots()?;
        let (h, w, _) = model.in_hwc();
        Ok(Self {
            cached_rgb: vec![0.0; h * w * 3],
            cached_p2: vec![0; p2.elems()],
            cached_p4: vec![0; p4.elems()],
            cached_dm: vec![0; dm.elems()],
            frame_idx: 0,
            last_expert: None,
        })
    }

    pub fn reset(&mut self) {
        self.frame_idx = 0;
        self.last_expert = None;
    }

    pub fn as_bufs(&mut self) -> Gr4wDeltaBufs<'_> {
        Gr4wDeltaBufs {
            cached_rgb: &mut self.cached_rgb,
            cached_p2: &mut self.cached_p2,
            cached_p4: &mut self.cached_p4,
            cached_dm: &mut self.cached_dm,
            frame_idx: &mut self.frame_idx,
            last_expert: &mut self.last_expert,
        }
    }
}

/// Per-frame `U5` temporal tile-delta execution diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gr4wDeltaStats {
    pub expert: usize,
    pub is_keyframe: bool,
    pub expert_switched: bool,
    pub dirty_frac: f32,
    pub halo_frac: f32,
}

/// `SceneNet-U` 19-D multi-plane output (`[p_fg, lsig_fg, p_bg, lsig_bg, logit_w_fg, tile_fg[9], bim, spec, lowt, conf, dhint]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gr4wSceneOut {
    pub expert: usize,
    pub raw_q16: [i32; 10],
    pub tile_fg_q16: [i32; 9],
    pub pred: [f32; 19],
}

/// `SplitPupilNet-UT` 6-D output (`[dp_hat, lsig, g_hat, logit_alias, logit_valid, logit_bim]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gr4wSpOut {
    pub expert: usize,
    pub raw_q16: [i32; 7],
    pub pred: [f32; 6],
}

/// `DefocusNet-U` 4-D output (`[dp_hat, lsig, lash_hat, logit_valid]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gr4wDfdOut {
    pub expert: usize,
    pub raw_q16: [i32; 4],
    pub pred: [f32; 4],
}

/// `PolicyNet-17k` exact signed-`s8` 6-D output.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gr4wPolicyOut {
    pub raw_s8: [i8; 6],
    pub pred: [f32; 6],
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + exp_f32(-x.min(40.0)))
    } else {
        let e = exp_f32(x.max(-40.0));
        e / (1.0 + e)
    }
}

#[inline]
fn expm1_f32(x: f32) -> f32 {
    if x.abs() < 1e-3 {
        x + 0.5 * x * x + (1.0 / 6.0) * x * x * x
    } else {
        exp_f32(x) - 1.0
    }
}

#[inline]
fn floor_i32(x: f32) -> i32 {
    let t = x as i32;
    if (t as f32) > x {
        t - 1
    } else {
        t
    }
}

#[inline]
fn quant_q16_to_s8(v: i32, qm: i32, qs: i8) -> i8 {
    mul_q31_s32(v, qm, qs).clamp(-127, 127) as i8
}

#[inline]
fn rq_params(blob: &[u8], oc: usize, ch: usize) -> (i32, i32, i8) {
    let b = rd_i32_fast(blob, W_HDR_BYTES + ch * 4);
    let m = rd_i32_fast(blob, W_HDR_BYTES + (oc + ch) * 4);
    let s = blob[W_HDR_BYTES + oc * 8 + ch] as i8;
    (b, m, s)
}

#[inline]
fn apply_q16_epilogue(acc: i32, b: i32, m: i32, s: i8, act: u8, res: Option<i32>) -> i32 {
    let mut y = mul_q31_s32(acc, m, s).saturating_add(b);
    if (act & ACT_RELU_PRE) != 0 && y < 0 {
        y = 0;
    }
    if let Some(r) = res {
        y = y.saturating_add(r);
    }
    if (act & ACT_RELU_POST) != 0 && y < 0 {
        y = 0;
    }
    y
}

#[inline]
fn read_dense_w(fmt: Gr4wWeightFmt, pay: &[u8], idx: usize) -> i8 {
    match fmt {
        Gr4wWeightFmt::DenseW8 | Gr4wWeightFmt::DenseW5 => pay[idx] as i8,
        Gr4wWeightFmt::DenseW4 => {
            let b = pay[idx >> 1];
            if (idx & 1) == 0 {
                decode_i4_lo(b)
            } else {
                decode_i4_hi(b)
            }
        }
        Gr4wWeightFmt::DenseTern => decode_tern_code(pay[idx >> 2] >> ((idx & 3) * 2)),
        _ => 0,
    }
}

#[inline]
fn dot_row_v2(wh: &V2WeightHdr, pay: &[u8], ch: usize, x: &[i8]) -> i32 {
    let k = wh.k;
    let mut acc = 0_i32;
    match wh.fmt {
        Gr4wWeightFmt::DenseW8 | Gr4wWeightFmt::DenseW5 => {
            let wr = &pay[ch * k..(ch + 1) * k];
            for (w, xv) in wr.iter().zip(x.iter()) {
                acc = acc.wrapping_add(i32::from(*w as i8) * i32::from(*xv));
            }
        }
        Gr4wWeightFmt::DenseW4 => {
            let wb = ch * k;
            if (wb & 1) == 0 {
                let pairs = k >> 1;
                let pb = wb >> 1;
                for p in 0..pairs {
                    let b = pay[pb + p];
                    acc = acc.wrapping_add(i32::from(decode_i4_lo(b)) * i32::from(x[p * 2]));
                    acc = acc.wrapping_add(i32::from(decode_i4_hi(b)) * i32::from(x[p * 2 + 1]));
                }
                if (k & 1) == 1 {
                    acc = acc.wrapping_add(
                        i32::from(decode_i4_lo(pay[pb + pairs])) * i32::from(x[k - 1]),
                    );
                }
            } else {
                for (j, &xv) in x.iter().enumerate() {
                    acc = acc
                        .wrapping_add(i32::from(read_dense_w(wh.fmt, pay, wb + j)) * i32::from(xv));
                }
            }
        }
        Gr4wWeightFmt::DenseTern => {
            let wb = ch * k;
            if (wb & 3) == 0 {
                let quads = k >> 2;
                let pb = wb >> 2;
                for q in 0..quads {
                    let b = pay[pb + q];
                    if b == 0 {
                        continue;
                    }
                    let j = q * 4;
                    acc = acc.wrapping_add(i32::from(decode_tern_code(b)) * i32::from(x[j]));
                    acc =
                        acc.wrapping_add(i32::from(decode_tern_code(b >> 2)) * i32::from(x[j + 1]));
                    acc =
                        acc.wrapping_add(i32::from(decode_tern_code(b >> 4)) * i32::from(x[j + 2]));
                    acc =
                        acc.wrapping_add(i32::from(decode_tern_code(b >> 6)) * i32::from(x[j + 3]));
                }
                for (j, &xv) in x.iter().enumerate().take(k).skip(quads * 4) {
                    acc = acc
                        .wrapping_add(i32::from(read_dense_w(wh.fmt, pay, wb + j)) * i32::from(xv));
                }
            } else {
                for (j, &xv) in x.iter().enumerate() {
                    acc = acc
                        .wrapping_add(i32::from(read_dense_w(wh.fmt, pay, wb + j)) * i32::from(xv));
                }
            }
        }
        Gr4wWeightFmt::BcsrW8x4 => {
            let nnz = rd_u32_fast(pay, 0) as usize;
            let p0 = rd_u32_fast(pay, 4 + ch * 4) as usize;
            let p1 = rd_u32_fast(pay, 8 + ch * 4) as usize;
            let ci_off = 4 + (wh.oc + 1) * 4;
            let va_off = ci_off + nnz * 2;
            for idx in p0..p1 {
                let c0 = usize::from(rd_u16_fast(pay, ci_off + idx * 2)) * 4;
                let vb = va_off + idx * 4;
                if c0 + 4 <= k {
                    acc = acc.wrapping_add(i32::from(pay[vb] as i8) * i32::from(x[c0]));
                    acc = acc.wrapping_add(i32::from(pay[vb + 1] as i8) * i32::from(x[c0 + 1]));
                    acc = acc.wrapping_add(i32::from(pay[vb + 2] as i8) * i32::from(x[c0 + 2]));
                    acc = acc.wrapping_add(i32::from(pay[vb + 3] as i8) * i32::from(x[c0 + 3]));
                } else {
                    for l in 0..(k - c0) {
                        acc = acc.wrapping_add(i32::from(pay[vb + l] as i8) * i32::from(x[c0 + l]));
                    }
                }
            }
        }
        Gr4wWeightFmt::BcsrW4x4 => {
            let nnz = rd_u32_fast(pay, 0) as usize;
            let p0 = rd_u32_fast(pay, 4 + ch * 4) as usize;
            let p1 = rd_u32_fast(pay, 8 + ch * 4) as usize;
            let ci_off = 4 + (wh.oc + 1) * 4;
            let va_off = ci_off + nnz * 2;
            for idx in p0..p1 {
                let c0 = usize::from(rd_u16_fast(pay, ci_off + idx * 2)) * 4;
                let b0 = pay[va_off + idx * 2];
                let b1 = pay[va_off + idx * 2 + 1];
                let ws = [
                    decode_i4_lo(b0),
                    decode_i4_hi(b0),
                    decode_i4_lo(b1),
                    decode_i4_hi(b1),
                ];
                let lanes = (k - c0).min(4);
                for l in 0..lanes {
                    acc = acc.wrapping_add(i32::from(ws[l]) * i32::from(x[c0 + l]));
                }
            }
        }
        Gr4wWeightFmt::BcsrTern1x12 => {
            let nnz = rd_u32_fast(pay, 0) as usize;
            let p0 = rd_u32_fast(pay, 4 + ch * 4) as usize;
            let p1 = rd_u32_fast(pay, 8 + ch * 4) as usize;
            let ci_off = 4 + (wh.oc + 1) * 4;
            let va_off = ci_off + nnz * 2;
            for idx in p0..p1 {
                let c0 = usize::from(rd_u16_fast(pay, ci_off + idx * 2)) * 12;
                let vb = va_off + idx * 3;
                if c0 + 12 <= k {
                    for q in 0..3 {
                        let b = pay[vb + q];
                        if b == 0 {
                            continue;
                        }
                        let j = c0 + q * 4;
                        acc = acc.wrapping_add(i32::from(decode_tern_code(b)) * i32::from(x[j]));
                        acc = acc.wrapping_add(
                            i32::from(decode_tern_code(b >> 2)) * i32::from(x[j + 1]),
                        );
                        acc = acc.wrapping_add(
                            i32::from(decode_tern_code(b >> 4)) * i32::from(x[j + 2]),
                        );
                        acc = acc.wrapping_add(
                            i32::from(decode_tern_code(b >> 6)) * i32::from(x[j + 3]),
                        );
                    }
                } else {
                    for l in 0..(k - c0) {
                        let w = decode_tern_code(pay[vb + (l >> 2)] >> ((l & 3) * 2));
                        acc = acc.wrapping_add(i32::from(w) * i32::from(x[c0 + l]));
                    }
                }
            }
        }
        Gr4wWeightFmt::Shift => {}
    }
    acc
}

fn unpack_row_v2(wh: &V2WeightHdr, pay: &[u8], ch: usize, dst: &mut [i8]) {
    let k = wh.k;
    match wh.fmt {
        Gr4wWeightFmt::DenseW8 | Gr4wWeightFmt::DenseW5 => {
            let wr = &pay[ch * k..(ch + 1) * k];
            for (d, &w) in dst[..k].iter_mut().zip(wr.iter()) {
                *d = w as i8;
            }
        }
        Gr4wWeightFmt::DenseW4 | Gr4wWeightFmt::DenseTern => {
            let wb = ch * k;
            for (j, d) in dst[..k].iter_mut().enumerate() {
                *d = read_dense_w(wh.fmt, pay, wb + j);
            }
        }
        Gr4wWeightFmt::BcsrW8x4 | Gr4wWeightFmt::BcsrW4x4 | Gr4wWeightFmt::BcsrTern1x12 => {
            dst[..k].fill(0);
            let nnz = rd_u32_fast(pay, 0) as usize;
            let p0 = rd_u32_fast(pay, 4 + ch * 4) as usize;
            let p1 = rd_u32_fast(pay, 8 + ch * 4) as usize;
            let ci_off = 4 + (wh.oc + 1) * 4;
            let va_off = ci_off + nnz * 2;
            let blk = if wh.fmt == Gr4wWeightFmt::BcsrTern1x12 {
                12
            } else {
                4
            };
            for idx in p0..p1 {
                let c0 = usize::from(rd_u16_fast(pay, ci_off + idx * 2)) * blk;
                let lanes = (k - c0).min(blk);
                for l in 0..lanes {
                    dst[c0 + l] = match wh.fmt {
                        Gr4wWeightFmt::BcsrW8x4 => pay[va_off + idx * 4 + l] as i8,
                        Gr4wWeightFmt::BcsrW4x4 => {
                            let b = pay[va_off + idx * 2 + (l >> 1)];
                            if (l & 1) == 0 {
                                decode_i4_lo(b)
                            } else {
                                decode_i4_hi(b)
                            }
                        }
                        _ => decode_tern_code(pay[va_off + idx * 3 + (l >> 2)] >> ((l & 3) * 2)),
                    };
                }
            }
        }
        Gr4wWeightFmt::Shift => {}
    }
}

struct PwTarget {
    out_off: usize,
    add_off: Option<usize>,
    act: u8,
    m: usize,
}

fn exec_pw_q16(
    blob: &[u8],
    wh: &V2WeightHdr,
    x_s8: &[i8],
    arena: &mut [i32],
    tgt: PwTarget,
) -> Result<(), Gr4wError> {
    let oc = wh.oc;
    let k = wh.k;
    let pay = &blob[wh.pay_off..];
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    let oc_done = if tgt.m >= 2 && oc >= 4 && k >= 16 && k.is_multiple_of(16) && k <= 1024 {
        let mut row = [0_i8; 1024];
        let mut w_pack = [0_i8; 4096];
        let mut acc_tile = [0_i32; 64];
        let panels = oc / 4;
        for p in 0..panels {
            for l in 0..4 {
                unpack_row_v2(wh, pay, p * 4 + l, &mut row[..k]);
                for c in 0..k {
                    w_pack[(c >> 4) * 64 + l * 16 + (c & 15)] = row[c];
                }
            }
            let rqs = [
                rq_params(blob, oc, p * 4),
                rq_params(blob, oc, p * 4 + 1),
                rq_params(blob, oc, p * 4 + 2),
                rq_params(blob, oc, p * 4 + 3),
            ];
            let mut r0 = 0usize;
            while r0 < tgt.m {
                let mt = (tgt.m - r0).min(16);
                k1a_pw_q7x8_i32(
                    &x_s8[r0 * k..(r0 + mt) * k],
                    &w_pack[..k * 4],
                    &mut acc_tile[..mt * 4],
                    K1Shape {
                        m: mt,
                        n: 4,
                        k,
                        a_stride: k,
                    },
                )?;
                for dr in 0..mt {
                    let base = (r0 + dr) * oc + p * 4;
                    for (l, &(b, mu, sh)) in rqs.iter().enumerate() {
                        let res = tgt.add_off.map(|ao| arena[ao + base + l]);
                        arena[tgt.out_off + base + l] =
                            apply_q16_epilogue(acc_tile[dr * 4 + l], b, mu, sh, tgt.act, res);
                    }
                }
                r0 += mt;
            }
        }
        panels * 4
    } else {
        0
    };
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    let oc_done = 0usize;

    // For host/tail with large `m`, unpack dense/sparse rows once when `k <= 512`
    // and `m >= 8` (keeps weights in L1 and lets LLVM auto-vectorize `s8 x s8`).
    if oc_done < oc {
        let is_sparse = matches!(
            wh.fmt,
            Gr4wWeightFmt::BcsrW8x4 | Gr4wWeightFmt::BcsrW4x4 | Gr4wWeightFmt::BcsrTern1x12
        );
        if !is_sparse && tgt.m >= 4 && k <= 512 {
            let mut row = [0_i8; 512];
            for ch in oc_done..oc {
                unpack_row_v2(wh, pay, ch, &mut row[..k]);
                let (b, mu, sh) = rq_params(blob, oc, ch);
                let wr = &row[..k];
                for r in 0..tgt.m {
                    let xr = &x_s8[r * k..(r + 1) * k];
                    let mut acc = 0_i32;
                    for (w, xv) in wr.iter().zip(xr.iter()) {
                        acc = acc.wrapping_add(i32::from(*w) * i32::from(*xv));
                    }
                    let idx = r * oc + ch;
                    let res = tgt.add_off.map(|ao| arena[ao + idx]);
                    arena[tgt.out_off + idx] = apply_q16_epilogue(acc, b, mu, sh, tgt.act, res);
                }
            }
        } else {
            for r in 0..tgt.m {
                let xr = &x_s8[r * k..(r + 1) * k];
                let base = r * oc;
                for ch in oc_done..oc {
                    let acc = dot_row_v2(wh, pay, ch, xr);
                    let (b, mu, sh) = rq_params(blob, oc, ch);
                    let res = tgt.add_off.map(|ao| arena[ao + base + ch]);
                    arena[tgt.out_off + base + ch] =
                        apply_q16_epilogue(acc, b, mu, sh, tgt.act, res);
                }
            }
        }
    }
    Ok(())
}

fn exec_conv2d_op(
    model: &Gr4wModel<'_>,
    expert: usize,
    op: &V2Op,
    arena: &mut [i32],
    scratch_i8: &mut [i8],
) -> Result<(), Gr4wError> {
    let si = model.slot(op.ti);
    let so = model.slot(op.to);
    let add_off = op.ta.map(|ta| model.slot(ta).off);
    let wi = op
        .wi
        .ok_or(Gr4wError::InvalidLayer("conv missing weight"))?;
    let blob = model.weight_blob(expert, wi);
    let wh = read_weight_hdr_fast(blob);
    let pay = &blob[wh.pay_off..];

    let in_n = si.elems();
    for i in 0..in_n {
        scratch_i8[i] = quant_q16_to_s8(arena[si.off + i], wh.q_in_mult, wh.q_in_shift);
    }
    let x_s8 = &scratch_i8[..in_n];

    if op.is_dw {
        let mut kw_buf = [0_i8; 49];
        let c = si.c;
        for ch in 0..c {
            unpack_row_v2(&wh, pay, ch, &mut kw_buf[..wh.k]);
            let (b, mu, sh) = rq_params(blob, c, ch);
            for oy in 0..so.h {
                let iy0 = (oy * op.sh) as isize - op.ph as isize;
                for ox in 0..so.w {
                    let ix0 = (ox * op.sw) as isize - op.pw as isize;
                    let mut acc = 0_i32;
                    for ky in 0..op.kh {
                        let iy = iy0 + ky as isize;
                        if iy < 0 || iy >= si.h as isize {
                            continue;
                        }
                        let row_base = (iy as usize) * si.w * c + ch;
                        let wb = ky * op.kw;
                        for kx in 0..op.kw {
                            let ix = ix0 + kx as isize;
                            if ix < 0 || ix >= si.w as isize {
                                continue;
                            }
                            let xv = x_s8[row_base + (ix as usize) * c];
                            acc = acc.wrapping_add(i32::from(kw_buf[wb + kx]) * i32::from(xv));
                        }
                    }
                    let idx = (oy * so.w + ox) * c + ch;
                    let res = add_off.map(|ao| arena[ao + idx]);
                    arena[so.off + idx] = apply_q16_epilogue(acc, b, mu, sh, op.act, res);
                }
            }
        }
        return Ok(());
    }

    if op.kh == 1 && op.kw == 1 && op.sh == 1 && op.sw == 1 && op.ph == 0 && op.pw == 0 {
        return exec_pw_q16(
            blob,
            &wh,
            x_s8,
            arena,
            PwTarget {
                out_off: so.off,
                add_off,
                act: op.act,
                m: so.h * so.w,
            },
        );
    }

    // General spatial conv (e.g. 3x3 stem/block, 1x1 stride-2 shortcut).
    const MAX_PATCH: usize = 8192;
    if wh.k > MAX_PATCH {
        return Err(Gr4wError::InvalidLayer("spatial conv patch exceeds 8192"));
    }
    let mut patch = [0_i8; MAX_PATCH];
    let cin = si.c;
    let oc = so.c;
    for oy in 0..so.h {
        let iy0 = (oy * op.sh) as isize - op.ph as isize;
        for ox in 0..so.w {
            let ix0 = (ox * op.sw) as isize - op.pw as isize;
            for ky in 0..op.kh {
                let iy = iy0 + ky as isize;
                for kx in 0..op.kw {
                    let dst_off = (ky * op.kw + kx) * cin;
                    let ix = ix0 + kx as isize;
                    if iy >= 0 && iy < si.h as isize && ix >= 0 && ix < si.w as isize {
                        let src_off = ((iy as usize) * si.w + (ix as usize)) * cin;
                        patch[dst_off..dst_off + cin]
                            .copy_from_slice(&x_s8[src_off..src_off + cin]);
                    } else {
                        patch[dst_off..dst_off + cin].fill(0);
                    }
                }
            }
            let p = &patch[..wh.k];
            let base = (oy * so.w + ox) * oc;
            for ch in 0..oc {
                let acc = dot_row_v2(&wh, pay, ch, p);
                let (b, mu, sh) = rq_params(blob, oc, ch);
                let res = add_off.map(|ao| arena[ao + base + ch]);
                arena[so.off + base + ch] = apply_q16_epilogue(acc, b, mu, sh, op.act, res);
            }
        }
    }
    Ok(())
}

fn exec_shift_op(
    model: &Gr4wModel<'_>,
    expert: usize,
    op: &V2Op,
    arena: &mut [i32],
) -> Result<(), Gr4wError> {
    let si = model.slot(op.ti);
    let so = model.slot(op.to);
    let add_off = op.ta.map(|ta| model.slot(ta).off);
    let wi = op
        .wi
        .ok_or(Gr4wError::InvalidLayer("shift missing weight"))?;
    let blob = model.weight_blob(expert, wi);
    let wh = read_weight_hdr_fast(blob);
    let pay = &blob[wh.pay_off..];
    let c = si.c;
    let has_bn = wh.rq == Gr4wRqMode::Q16PostBias;
    for ch in 0..c {
        let dy = isize::from(pay[ch * 2] as i8);
        let dx = isize::from(pay[ch * 2 + 1] as i8);
        let (b, mu, sh) = if has_bn {
            rq_params(blob, c, ch)
        } else {
            (0, 0, 0)
        };
        for oy in 0..si.h {
            let iy = oy as isize + dy;
            for ox in 0..si.w {
                let ix = ox as isize + dx;
                let v = if iy >= 0 && iy < si.h as isize && ix >= 0 && ix < si.w as isize {
                    arena[si.off + ((iy as usize) * si.w + (ix as usize)) * c + ch]
                } else {
                    0
                };
                let idx = (oy * si.w + ox) * c + ch;
                let res = add_off.map(|ao| arena[ao + idx]);
                arena[so.off + idx] = if has_bn {
                    apply_q16_epilogue(v, b, mu, sh, op.act, res)
                } else {
                    let mut y = v;
                    if (op.act & ACT_RELU_PRE) != 0 && y < 0 {
                        y = 0;
                    }
                    if let Some(r) = res {
                        y = y.saturating_add(r);
                    }
                    if (op.act & ACT_RELU_POST) != 0 && y < 0 {
                        y = 0;
                    }
                    y
                };
            }
        }
    }
    Ok(())
}

fn exec_dag(
    model: &Gr4wModel<'_>,
    expert: usize,
    in_nhwc: &[f32],
    ws: &mut Gr4wWorkspaceMut<'_>,
) -> Result<(), Gr4wError> {
    if expert >= model.num_experts() {
        return Err(Gr4wError::IndexOutOfBounds("expert"));
    }
    if ws.arena.len() < model.arena_elems() {
        return Err(Gr4wError::BufferTooSmall {
            name: "arena",
            needed: model.arena_elems(),
            actual: ws.arena.len(),
        });
    }
    if ws.scratch_i8.len() < model.scratch_i8_len() {
        return Err(Gr4wError::BufferTooSmall {
            name: "scratch_i8",
            needed: model.scratch_i8_len(),
            actual: ws.scratch_i8.len(),
        });
    }
    let s0 = model.slot(0);
    if in_nhwc.len() != s0.elems() {
        return Err(Gr4wError::BufferTooSmall {
            name: "in_nhwc",
            needed: s0.elems(),
            actual: in_nhwc.len(),
        });
    }
    for (i, &v) in in_nhwc.iter().enumerate() {
        ws.arena[s0.off + i] = f32_to_q16(v)?;
    }
    for oi in 0..model.num_ops() {
        let op = model.op(oi);
        match op.kind {
            Gr4wOpKind::Conv2d => exec_conv2d_op(model, expert, &op, ws.arena, ws.scratch_i8)?,
            Gr4wOpKind::Shift => exec_shift_op(model, expert, &op, ws.arena)?,
            Gr4wOpKind::UpAdd => {
                let si = model.slot(op.ti);
                let so = model.slot(op.to);
                let sb = model.slot(op.ta.ok_or(Gr4wError::InvalidLayer("up_add rhs"))?);
                let c = si.c;
                for oy in 0..si.h {
                    let by = (oy * sb.h) / si.h;
                    for ox in 0..si.w {
                        let bx = (ox * sb.w) / si.w;
                        let a_base = (oy * si.w + ox) * c;
                        let b_base = (by * sb.w + bx) * c;
                        for ch in 0..c {
                            ws.arena[so.off + a_base + ch] = ws.arena[si.off + a_base + ch]
                                .saturating_add(ws.arena[sb.off + b_base + ch]);
                        }
                    }
                }
            }
            Gr4wOpKind::Gap => {
                let si = model.slot(op.ti);
                let so = model.slot(op.to);
                let hw = si.h * si.w;
                let hwi = hw as i64;
                for ch in 0..si.c {
                    let mut sum = 0_i64;
                    for p in 0..hw {
                        sum += i64::from(ws.arena[si.off + p * si.c + ch]);
                    }
                    let half = if sum >= 0 { hwi / 2 } else { -(hwi / 2) };
                    ws.arena[so.off + ch] = ((sum + half) / hwi) as i32;
                }
            }
        }
    }
    Ok(())
}

fn linear_q16(blob: &[u8], x_q16: &[i32], out_q16: &mut [i32], relu: bool) {
    let wh = read_weight_hdr_fast(blob);
    let pay = &blob[wh.pay_off..];
    let mut xs = [0_i8; MAX_V2_HEAD_CH];
    for j in 0..wh.k {
        xs[j] = quant_q16_to_s8(x_q16[j], wh.q_in_mult, wh.q_in_shift);
    }
    let act = if relu { ACT_RELU_PRE } else { 0 };
    for (ch, slot) in out_q16.iter_mut().enumerate().take(wh.oc) {
        let acc = dot_row_v2(&wh, pay, ch, &xs[..wh.k]);
        let (b, mu, sh) = rq_params(blob, wh.oc, ch);
        *slot = apply_q16_epilogue(acc, b, mu, sh, act, None);
    }
}

fn sample_bilinear_border(
    map: &[i32],
    desc: Gr4wSlotDesc,
    gx: f32,
    gy: f32,
    out_q16: &mut [i32],
) -> Result<(), Gr4wError> {
    let ix = ((gx + 1.0) * (desc.w as f32) - 1.0) * 0.5;
    let iy = ((gy + 1.0) * (desc.h as f32) - 1.0) * 0.5;
    let x0f = floor_i32(ix);
    let y0f = floor_i32(iy);
    let tx = ix - (x0f as f32);
    let ty = iy - (y0f as f32);
    let w_max = (desc.w - 1) as i32;
    let h_max = (desc.h - 1) as i32;
    let x0 = x0f.clamp(0, w_max) as usize;
    let x1 = (x0f + 1).clamp(0, w_max) as usize;
    let y0 = y0f.clamp(0, h_max) as usize;
    let y1 = (y0f + 1).clamp(0, h_max) as usize;
    let w00 = (1.0 - tx) * (1.0 - ty);
    let w01 = tx * (1.0 - ty);
    let w10 = (1.0 - tx) * ty;
    let w11 = tx * ty;
    let c = desc.c;
    let i00 = (y0 * desc.w + x0) * c;
    let i01 = (y0 * desc.w + x1) * c;
    let i10 = (y1 * desc.w + x0) * c;
    let i11 = (y1 * desc.w + x1) * c;
    for (ch, dst) in out_q16.iter_mut().enumerate().take(c) {
        let v = (map[i00 + ch] as f32) * w00
            + (map[i01 + ch] as f32) * w01
            + (map[i10 + ch] as f32) * w10
            + (map[i11 + ch] as f32) * w11;
        *dst = f32_to_q16(v * Q16_INV_F32)?;
    }
    Ok(())
}

struct SceneMaps<'a> {
    p2: &'a [i32],
    p4: &'a [i32],
    dm: &'a [i32],
}

fn exec_scene_head(
    model: &Gr4wModel<'_>,
    expert: usize,
    maps: SceneMaps<'_>,
    roi_xywh: [f32; 4],
    obs_meta: &[f32],
) -> Result<Gr4wSceneOut, Gr4wError> {
    if obs_meta.len() != model.meta_dim() {
        return Err(Gr4wError::BufferTooSmall {
            name: "obs_meta",
            needed: model.meta_dim(),
            actual: obs_meta.len(),
        });
    }
    if roi_xywh.iter().any(|v| !v.is_finite()) {
        return Err(Gr4wError::NonFinite);
    }
    let (dp2, dp4, ddm) = model.scene_map_slots()?;
    let hb = model.head_base();
    let w_tp = model.weight_blob(expert, hb);
    let w_tf = model.weight_blob(expert, hb + 1);
    let w_gp = model.weight_blob(expert, hb + 2);
    let w_oh = model.weight_blob(expert, hb + 3);

    let rw = roi_xywh[2].max(0.03);
    let rh = roi_xywh[3].max(0.03);
    let mut p2_samp = [0_i32; MAX_V2_HEAD_CH];
    let mut dm_samp = [0_i32; 3];
    let mut dm_nchw = [0_i32; 27];
    let mut tp = [[0_i32; 64]; 9];
    let mut tile_fg_q16 = [0_i32; 9];
    let mut tile_fg = [0.0_f32; 9];
    for ty in 0..3 {
        let ry = roi_xywh[1] + rh * ((ty as f32 + 0.5) / 3.0);
        let gy = (ry * 2.0 - 1.0).clamp(-1.0, 1.0);
        for tx in 0..3 {
            let rx = roi_xywh[0] + rw * ((tx as f32 + 0.5) / 3.0);
            let gx = (rx * 2.0 - 1.0).clamp(-1.0, 1.0);
            let t = ty * 3 + tx;
            sample_bilinear_border(maps.p2, dp2, gx, gy, &mut p2_samp[..dp2.c])?;
            sample_bilinear_border(maps.dm, ddm, gx, gy, &mut dm_samp)?;
            for c in 0..3 {
                dm_nchw[c * 9 + t] = dm_samp[c];
            }
            linear_q16(w_tp, &p2_samp[..dp2.c], &mut tp[t], true);
            let mut fg1 = [0_i32; 1];
            linear_q16(w_tf, &tp[t], &mut fg1, false);
            tile_fg_q16[t] = fg1[0];
            tile_fg[t] = (fg1[0] as f32) * Q16_INV_F32;
        }
    }
    let mut tw = [0.0_f32; 9];
    softmax_f32(&tile_fg, &mut tw);

    let mut cat = [0_i32; MAX_V2_HEAD_CH];
    let hw4 = dp4.h * dp4.w;
    let hw4i = hw4 as i64;
    for (ch, slot) in cat.iter_mut().enumerate().take(dp4.c) {
        let mut sum = 0_i64;
        for p in 0..hw4 {
            sum += i64::from(maps.p4[p * dp4.c + ch]);
        }
        let half = if sum >= 0 { hw4i / 2 } else { -(hw4i / 2) };
        *slot = ((sum + half) / hw4i) as i32;
    }
    let mut pos = dp4.c;
    for ch in 0..64 {
        let mut s = 0.0_f32;
        for t in 0..9 {
            s += (tp[t][ch] as f32) * Q16_INV_F32 * tw[t];
        }
        cat[pos + ch] = f32_to_q16(s)?;
    }
    pos += 64;
    cat[pos..pos + 27].copy_from_slice(&dm_nchw);
    pos += 27;
    for (i, &mv) in obs_meta.iter().enumerate() {
        cat[pos + i] = f32_to_q16(mv)?;
    }
    pos += obs_meta.len();

    let gp_oc = read_weight_hdr_fast(w_gp).oc;
    let mut h = [0_i32; MAX_V2_HEAD_CH];
    linear_q16(w_gp, &cat[..pos], &mut h[..gp_oc], true);
    let mut raw_q16 = [0_i32; 10];
    linear_q16(w_oh, &h[..gp_oc], &mut raw_q16, false);
    let mut raw = [0.0_f32; 10];
    for i in 0..10 {
        raw[i] = (raw_q16[i] as f32) * Q16_INV_F32;
    }

    let ep = model.expert_params(expert)?;
    let sig_t = ep[0].clamp(0.25, 4.0);
    let max_p = ep[1];
    let lp_scale = ep[2];
    let lp_fg = lp_scale * sigmoid_f32(raw[0]);
    let p_fg = expm1_f32(lp_fg).clamp(0.0, max_p);
    let lsig_fg = raw[1].clamp(ln_f32(2.0), ln_f32(220.0)) + ln_f32(sig_t);
    let lp_bg = lp_fg * sigmoid_f32(raw[2]);
    let p_bg = expm1_f32(lp_bg).clamp(0.0, max_p);
    let lsig_bg = raw[3].clamp(ln_f32(2.5), ln_f32(240.0));

    let mut pred = [0.0_f32; 19];
    pred[0] = p_fg;
    pred[1] = lsig_fg;
    pred[2] = p_bg;
    pred[3] = lsig_bg;
    pred[4] = raw[4];
    pred[5..14].copy_from_slice(&tile_fg);
    pred[14..19].copy_from_slice(&raw[5..10]);
    Ok(Gr4wSceneOut {
        expert,
        raw_q16,
        tile_fg_q16,
        pred,
    })
}

fn softmax_f32(src: &[f32], dst: &mut [f32]) {
    let mut mx = f32::NEG_INFINITY;
    for &v in src {
        if v > mx {
            mx = v;
        }
    }
    let mut sum = 0.0_f32;
    for (d, &v) in dst.iter_mut().zip(src.iter()) {
        let e = exp_f32((v - mx).max(-80.0));
        *d = e;
        sum += e;
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for d in dst.iter_mut() {
        *d *= inv;
    }
}

fn conv1d_k3_q16(blob: &[u8], x_q16: &[i32], cin: usize, out_q16: &mut [i32]) {
    const TAPS: usize = 33;
    let wh = read_weight_hdr_fast(blob);
    let pay = &blob[wh.pay_off..];
    let mut xs = [0_i8; TAPS * 128];
    for i in 0..(TAPS * cin) {
        xs[i] = quant_q16_to_s8(x_q16[i], wh.q_in_mult, wh.q_in_shift);
    }
    let mut patch = [0_i8; 3 * 128];
    for t in 0..TAPS {
        for kt in 0..3 {
            let it = t as isize + kt as isize - 1;
            let d = kt * cin;
            if it >= 0 && it < TAPS as isize {
                let s = (it as usize) * cin;
                patch[d..d + cin].copy_from_slice(&xs[s..s + cin]);
            } else {
                patch[d..d + cin].fill(0);
            }
        }
        let p = &patch[..wh.k];
        for ch in 0..wh.oc {
            let acc = dot_row_v2(&wh, pay, ch, p);
            let (b, mu, sh) = rq_params(blob, wh.oc, ch);
            out_q16[t * wh.oc + ch] = apply_q16_epilogue(acc, b, mu, sh, ACT_RELU_PRE, None);
        }
    }
}

impl Gr4wModel<'_> {
    /// Routes a `1`-of-`K` Sparse-MoE expert using `afnn::kernels::u5a_moe_router_s8`
    /// plus exact per-expert `Q31` dequantization (returns `0` for `K == 1`).
    pub fn route_expert(&self, feat: &[f32]) -> Result<usize, Gr4wError> {
        let k_exp = self.num_experts();
        if k_exp == 1 {
            return Ok(0);
        }
        let d = self.router_dim();
        if feat.len() != d {
            return Err(Gr4wError::BufferTooSmall {
                name: "router_feat",
                needed: d,
                actual: feat.len(),
            });
        }
        let blob = self.router_blob();
        let wh = read_weight_hdr_fast(blob);
        let pay = &blob[wh.pay_off..];
        let d_pad = d.div_ceil(16) * 16;
        let k_pad = k_exp.div_ceil(4) * 4;
        let mut f_s8 = [0_i8; MAX_V2_ROUTER_DIM];
        for (i, &v) in feat.iter().enumerate() {
            f_s8[i] = quant_q16_to_s8(f32_to_q16(v)?, wh.q_in_mult, wh.q_in_shift);
        }
        let mut w_pad = [0_i8; GR4W_MAX_EXPERTS * MAX_V2_ROUTER_DIM];
        for e in 0..k_exp {
            for j in 0..d {
                w_pad[e * d_pad + j] = pay[e * d + j] as i8;
            }
        }
        let zero_bias = [0_i32; GR4W_MAX_EXPERTS];
        let mut acc = [0_i32; GR4W_MAX_EXPERTS];
        let _ = u5a_moe_router_s8(
            &f_s8[..d_pad],
            &w_pad[..k_pad * d_pad],
            &zero_bias[..k_pad],
            &mut acc[..k_pad],
            MoeRouterCfg {
                d: d_pad,
                k_exp: k_pad,
                prev_expert: -1,
                hyst_margin: 0,
            },
        )?;
        let mut best_e = 0usize;
        let mut best_v = i32::MIN;
        for (e, &a) in acc.iter().enumerate().take(k_exp) {
            let (b, mu, sh) = rq_params(blob, k_exp, e);
            let v = mul_q31_s32(a, mu, sh).saturating_add(b);
            if e == 0 || v > best_v {
                best_v = v;
                best_e = e;
            }
        }
        Ok(best_e)
    }

    /// Runs full-frame `SceneNet-U` inference for one explicit `expert`.
    pub fn infer_scene(
        &self,
        expert: usize,
        img_nhwc: &[f32],
        roi_xywh: [f32; 4],
        obs_meta: &[f32],
        ws: &mut Gr4wWorkspaceMut<'_>,
    ) -> Result<Gr4wSceneOut, Gr4wError> {
        let (dp2, dp4, ddm) = self.scene_map_slots()?;
        exec_dag(self, expert, img_nhwc, ws)?;
        let maps = SceneMaps {
            p2: &ws.arena[dp2.off..dp2.off + dp2.elems()],
            p4: &ws.arena[dp4.off..dp4.off + dp4.elems()],
            dm: &ws.arena[ddm.off..ddm.off + ddm.elems()],
        };
        exec_scene_head(self, expert, maps, roi_xywh, obs_meta)
    }

    /// Runs one `U5` temporal tile-delta `SceneNet-U` step (mandatory keyframe
    /// on frame 0, every 10th frame, expert switch, `force_keyframe`, or
    /// `dirty_frac >= 0.60`; 1-tile `3x3` halo dilation and `>= 0.50` `p4` blend).
    ///
    /// Note: this reference executor runs the full `exec_dag` and splices cached
    /// clean-tile feature maps for exact `U5` numerical parity rather than
    /// skipping clean-tile convolution MACs on-device.
    pub fn infer_scene_u5_step(
        &self,
        expert: usize,
        img_nhwc: &[f32],
        roi_xywh: [f32; 4],
        obs_meta: &[f32],
        force_keyframe: bool,
        ws_and_cache: (&mut Gr4wWorkspaceMut<'_>, &mut Gr4wDeltaBufs<'_>),
    ) -> Result<(Gr4wSceneOut, Gr4wDeltaStats), Gr4wError> {
        let (ws, cache) = ws_and_cache;
        let (dp2, dp4, ddm) = self.scene_map_slots()?;
        let (h, w, c) = self.in_hwc();
        if !h.is_multiple_of(U5_TILE_PX) || !w.is_multiple_of(U5_TILE_PX) {
            return Err(Gr4wError::InvalidLayer("U5 requires H,W divisible by 16"));
        }
        let th = h / U5_TILE_PX;
        let tw = w / U5_TILE_PX;
        if th > MAX_U5_TILES_SIDE || tw > MAX_U5_TILES_SIDE {
            return Err(Gr4wError::InvalidLayer("U5 tile grid exceeds 16x16"));
        }
        if img_nhwc.len() != h * w * c {
            return Err(Gr4wError::BufferTooSmall {
                name: "img_nhwc",
                needed: h * w * c,
                actual: img_nhwc.len(),
            });
        }
        if cache.cached_rgb.len() < h * w * 3
            || cache.cached_p2.len() < dp2.elems()
            || cache.cached_p4.len() < dp4.elems()
            || cache.cached_dm.len() < ddm.elems()
        {
            return Err(Gr4wError::BufferTooSmall {
                name: "delta_cache",
                needed: dp2.elems(),
                actual: cache.cached_p2.len(),
            });
        }

        let fi = *cache.frame_idx;
        let expert_switched = cache.last_expert.is_some_and(|pe| pe != expert);
        let mut is_kf = fi == 0
            || fi.is_multiple_of(U5_KEYFRAME_PERIOD)
            || cache.last_expert.is_none()
            || expert_switched
            || force_keyframe;
        let mut dirty = [false; MAX_U5_TILES_SIDE * MAX_U5_TILES_SIDE];
        let mut dirty_frac = 1.0_f32;
        if !is_kf {
            let mut n_dirty = 0usize;
            let inv = 1.0 / ((U5_TILE_PX * U5_TILE_PX * 3) as f32);
            for ty in 0..th {
                for tx in 0..tw {
                    let mut sad = 0.0_f32;
                    for dy in 0..U5_TILE_PX {
                        let y = ty * U5_TILE_PX + dy;
                        for dx in 0..U5_TILE_PX {
                            let p = y * w + tx * U5_TILE_PX + dx;
                            for ch in 0..3 {
                                sad += (img_nhwc[p * c + ch] - cache.cached_rgb[p * 3 + ch]).abs();
                            }
                        }
                    }
                    if sad * inv > U5_DEFAULT_DIRTY_THR {
                        dirty[ty * tw + tx] = true;
                        n_dirty += 1;
                    }
                }
            }
            dirty_frac = (n_dirty as f32) / ((th * tw) as f32);
            if dirty_frac >= U5_DIRTY_KF_FRAC {
                is_kf = true;
            }
        }

        exec_dag(self, expert, img_nhwc, ws)?;
        let p2_new = &ws.arena[dp2.off..dp2.off + dp2.elems()];
        let p4_new = &ws.arena[dp4.off..dp4.off + dp4.elems()];
        let dm_new = &ws.arena[ddm.off..ddm.off + ddm.elems()];
        let halo_frac = if is_kf {
            for p in 0..(h * w) {
                cache.cached_rgb[p * 3..p * 3 + 3].copy_from_slice(&img_nhwc[p * c..p * c + 3]);
            }
            cache.cached_p2[..dp2.elems()].copy_from_slice(p2_new);
            cache.cached_p4[..dp4.elems()].copy_from_slice(p4_new);
            cache.cached_dm[..ddm.elems()].copy_from_slice(dm_new);
            1.0
        } else {
            let mut halo = [false; MAX_U5_TILES_SIDE * MAX_U5_TILES_SIDE];
            let mut n_halo = 0usize;
            for ty in 0..th {
                for tx in 0..tw {
                    let mut any = false;
                    for dy in -1_isize..=1 {
                        let ny = ty as isize + dy;
                        if ny < 0 || ny >= th as isize {
                            continue;
                        }
                        for dx in -1_isize..=1 {
                            let nx = tx as isize + dx;
                            if nx >= 0
                                && nx < tw as isize
                                && dirty[(ny as usize) * tw + (nx as usize)]
                            {
                                any = true;
                            }
                        }
                    }
                    halo[ty * tw + tx] = any;
                    if any {
                        n_halo += 1;
                    }
                }
            }
            blend_map(cache.cached_p2, p2_new, dp2, &halo, (th, tw), false);
            blend_map(cache.cached_dm, dm_new, ddm, &halo, (th, tw), false);
            blend_map(cache.cached_p4, p4_new, dp4, &halo, (th, tw), true);
            for y in 0..h {
                let ty = y / U5_TILE_PX;
                for x in 0..w {
                    if dirty[ty * tw + x / U5_TILE_PX] {
                        let p = y * w + x;
                        cache.cached_rgb[p * 3..p * 3 + 3]
                            .copy_from_slice(&img_nhwc[p * c..p * c + 3]);
                    }
                }
            }
            (n_halo as f32) / ((th * tw) as f32)
        };
        *cache.frame_idx = fi.wrapping_add(1);
        *cache.last_expert = Some(expert);
        let out = exec_scene_head(
            self,
            expert,
            SceneMaps {
                p2: &cache.cached_p2[..dp2.elems()],
                p4: &cache.cached_p4[..dp4.elems()],
                dm: &cache.cached_dm[..ddm.elems()],
            },
            roi_xywh,
            obs_meta,
        )?;
        Ok((
            out,
            Gr4wDeltaStats {
                expert,
                is_keyframe: is_kf,
                expert_switched,
                dirty_frac,
                halo_frac,
            },
        ))
    }

    /// Runs `SplitPupilNet-UT` (`cv_nhwc` `[9, 33, 10]`, `meta` `[meta_dim]`).
    pub fn infer_split_pupil(
        &self,
        expert: usize,
        cv_nhwc: &[f32],
        meta: &[f32],
        ws: &mut Gr4wWorkspaceMut<'_>,
    ) -> Result<Gr4wSpOut, Gr4wError> {
        if self.kind() != Gr4wModelKind::SplitPupil {
            return Err(Gr4wError::KindMismatch);
        }
        if meta.len() != self.meta_dim() {
            return Err(Gr4wError::BufferTooSmall {
                name: "meta",
                needed: self.meta_dim(),
                actual: meta.len(),
            });
        }
        exec_dag(self, expert, cv_nhwc, ws)?;
        let hs = self.slot(self.outs()[0]);
        let mut h = [0_i32; MAX_V2_HEAD_CH];
        h[..hs.c].copy_from_slice(&ws.arena[hs.off..hs.off + hs.c]);

        // Foreground-weighted row pool for fine 1D 33-tap branch.
        let mut fg_l = [0.0_f32; 9];
        for (r, slot) in fg_l.iter_mut().enumerate() {
            let base = r * 33 * 10;
            *slot = (cv_nhwc[base + 8] + cv_nhwc[base + 9]) * 1.5;
        }
        let mut fg_w = [0.0_f32; 9];
        softmax_f32(&fg_l, &mut fg_w);
        let mut cv_1d = [0_i32; 33 * 10];
        for t in 0..33 {
            for c in 0..10 {
                let mut s = 0.0_f32;
                for (r, &w) in fg_w.iter().enumerate() {
                    s += cv_nhwc[(r * 33 + t) * 10 + c] * w;
                }
                cv_1d[t * 10 + c] = f32_to_q16(s)?;
            }
        }
        let hb = self.head_base();
        let w_f0 = self.weight_blob(expert, hb);
        let w_f1 = self.weight_blob(expert, hb + 1);
        let w_fl = self.weight_blob(expert, hb + 2);
        let c1 = read_weight_hdr_fast(w_f0).oc;
        let mut f_a = [0_i32; 33 * 128];
        let mut f_b = [0_i32; 33 * 128];
        conv1d_k3_q16(w_f0, &cv_1d, 10, &mut f_a[..33 * c1]);
        conv1d_k3_q16(w_f1, &f_a[..33 * c1], c1, &mut f_b[..33 * c1]);
        let mut fl = [[0.0_f32; 33]; 3];
        for t in 0..33 {
            let mut o3 = [0_i32; 3];
            linear_q16(w_fl, &f_b[t * c1..(t + 1) * c1], &mut o3, false);
            for b in 0..3 {
                fl[b][t] = (o3[b] as f32) * Q16_INV_F32;
            }
        }
        let inv_ln33 = 1.0 / ln_f32(33.0);
        let mut sa = [0.0_f32; 3];
        let mut ent = [0.0_f32; 3];
        let mut fp = [0.0_f32; 33];
        for b in 0..3 {
            softmax_f32(&fl[b], &mut fp);
            let mut s = 0.0_f32;
            let mut e = 0.0_f32;
            for (t, &p) in fp.iter().enumerate() {
                let g = -1.0 + (2.0 * (t as f32)) / 32.0;
                s += p * g;
                e -= p * ln_f32(p.max(1e-6));
            }
            sa[b] = s;
            ent[b] = e * inv_ln33;
        }

        let mut mq = [0_i32; 64];
        for (i, &mv) in meta.iter().enumerate() {
            mq[i] = f32_to_q16(mv)?;
        }
        let mut hm = [0_i32; 64];
        linear_q16(
            self.weight_blob(expert, hb + 3),
            &mq[..meta.len()],
            &mut hm,
            true,
        );
        let mut cat = [0_i32; MAX_V2_HEAD_CH];
        cat[..hs.c].copy_from_slice(&h[..hs.c]);
        cat[hs.c..hs.c + 64].copy_from_slice(&hm);
        for b in 0..3 {
            cat[hs.c + 64 + b] = f32_to_q16(sa[b])?;
            cat[hs.c + 67 + b] = f32_to_q16(ent[b])?;
        }
        let w_fu = self.weight_blob(expert, hb + 4);
        let fu_oc = read_weight_hdr_fast(w_fu).oc;
        let mut z = [0_i32; MAX_V2_HEAD_CH];
        linear_q16(w_fu, &cat[..hs.c + 70], &mut z[..fu_oc], true);
        let mut raw_q16 = [0_i32; 7];
        linear_q16(
            self.weight_blob(expert, hb + 5),
            &z[..fu_oc],
            &mut raw_q16,
            false,
        );
        let mut raw = [0.0_f32; 7];
        for i in 0..7 {
            raw[i] = (raw_q16[i] as f32) * Q16_INV_F32;
        }

        let ep = self.expert_params(expert)?;
        let sig_t = ep[0].clamp(0.3, 3.5);
        let max_dp = ep[1];
        let f7_dp = meta[15] * ep[2];
        let f7_conf = meta[17].clamp(0.0, 1.0);
        let g_obs = (1.0 + meta[22] * 0.125).clamp(0.84, 1.20);
        let f7_debias = f7_dp / g_obs;
        let cv_dp = raw[0] * 110.0 - sa[0] * 64.0 - sa[1] * 32.0;
        let w_f7 = if f7_conf > 0.08 {
            sigmoid_f32(raw[6] + 1.2)
        } else {
            0.0
        };
        let dp_hat = (w_f7 * (f7_debias + raw[0] * 28.0 - sa[0] * 12.0) + (1.0 - w_f7) * cv_dp)
            .clamp(-max_dp, max_dp);
        let lsig = raw[1].clamp(ln_f32(0.45), ln_f32(240.0)) + ln_f32(sig_t);
        let g_hat = 0.80 + 0.45 * sigmoid_f32(raw[2]);
        Ok(Gr4wSpOut {
            expert,
            raw_q16,
            pred: [dp_hat, lsig, g_hat, raw[3], raw[4], raw[5]],
        })
    }

    /// Runs `DefocusNet-2` or `DefocusNet-3` (`fmap_nhwc` `[18, 26, C]`, `meta`).
    pub fn infer_defocus(
        &self,
        expert: usize,
        fmap_nhwc: &[f32],
        meta: &[f32],
        ws: &mut Gr4wWorkspaceMut<'_>,
    ) -> Result<Gr4wDfdOut, Gr4wError> {
        let is_3 = match self.kind() {
            Gr4wModelKind::Defocus2 => false,
            Gr4wModelKind::Defocus3 => true,
            _ => return Err(Gr4wError::KindMismatch),
        };
        if meta.len() != self.meta_dim() {
            return Err(Gr4wError::BufferTooSmall {
                name: "meta",
                needed: self.meta_dim(),
                actual: meta.len(),
            });
        }
        exec_dag(self, expert, fmap_nhwc, ws)?;
        let hs = self.slot(self.outs()[0]);
        let mut mq = [0_i32; 64];
        for (i, &mv) in meta.iter().enumerate() {
            mq[i] = f32_to_q16(mv)?;
        }
        let hb = self.head_base();
        let w_m0 = self.weight_blob(expert, hb);
        let w_m1 = self.weight_blob(expert, hb + 1);
        let w_fu = self.weight_blob(expert, hb + 2);
        let m0_oc = read_weight_hdr_fast(w_m0).oc;
        let m1_oc = read_weight_hdr_fast(w_m1).oc;
        let fu_oc = read_weight_hdr_fast(w_fu).oc;
        let mut m0 = [0_i32; 128];
        let mut m1 = [0_i32; 128];
        linear_q16(w_m0, &mq[..meta.len()], &mut m0[..m0_oc], true);
        linear_q16(w_m1, &m0[..m0_oc], &mut m1[..m1_oc], true);
        let mut cat = [0_i32; MAX_V2_HEAD_CH];
        cat[..hs.c].copy_from_slice(&ws.arena[hs.off..hs.off + hs.c]);
        cat[hs.c..hs.c + m1_oc].copy_from_slice(&m1[..m1_oc]);
        let mut z = [0_i32; MAX_V2_HEAD_CH];
        linear_q16(w_fu, &cat[..hs.c + m1_oc], &mut z[..fu_oc], true);
        let mut raw_q16 = [0_i32; 4];
        linear_q16(
            self.weight_blob(expert, hb + 3),
            &z[..fu_oc],
            &mut raw_q16,
            false,
        );
        let mut raw = [0.0_f32; 4];
        for i in 0..4 {
            raw[i] = (raw_q16[i] as f32) * Q16_INV_F32;
        }
        let ep = self.expert_params(expert)?;
        let sig_t = ep[0].clamp(0.3, 3.5);
        let max_dp = ep[1];
        let para = if is_3 {
            meta[21] * meta[22] * ep[3]
        } else {
            0.0
        };
        let dp_hat = (raw[0] * ep[2] + para).clamp(-max_dp, max_dp);
        let lsig = raw[1].clamp(ln_f32(0.55), ln_f32(240.0)) + ln_f32(sig_t);
        let lash_hat = 4.5 * tanh_f32(raw[2]);
        Ok(Gr4wDfdOut {
            expert,
            raw_q16,
            pred: [dp_hat, lsig, lash_hat, raw[3]],
        })
    }

    /// Runs `PolicyNet-17k` (`28 -> 112 -> 112 -> 6`) using exact signed-`s8`
    /// (`zp = 0`) `vqrdmulh_s32` + `vqrshl_s32` with zero workspace allocation.
    pub fn infer_policy(&self, feat: &[f32; 28]) -> Result<Gr4wPolicyOut, Gr4wError> {
        if self.kind() != Gr4wModelKind::Policy {
            return Err(Gr4wError::KindMismatch);
        }
        let ep = self.expert_params(0)?;
        let inv_in = 1.0 / ep[0];
        let mut x0 = [0_i8; 28];
        for (i, &v) in feat.iter().enumerate() {
            x0[i] = round_f32_to_sym_s8(v * inv_in)?;
        }
        self.infer_policy_s8(&x0)
    }

    /// Runs `PolicyNet-17k` directly from pre-quantized `s8` inputs (`[-127, 127]`).
    pub fn infer_policy_s8(&self, x0: &[i8; 28]) -> Result<Gr4wPolicyOut, Gr4wError> {
        if self.kind() != Gr4wModelKind::Policy {
            return Err(Gr4wError::KindMismatch);
        }
        let mut h1 = [0_i8; 112];
        let mut h2 = [0_i8; 112];
        let mut raw_s8 = [0_i8; 6];
        linear_s8(self.weight_blob(0, 0), x0, &mut h1, true);
        linear_s8(self.weight_blob(0, 1), &h1, &mut h2, true);
        linear_s8(self.weight_blob(0, 2), &h2, &mut raw_s8, false);
        let out_scale = self.expert_params(0)?[1];
        let mut pred = [0.0_f32; 6];
        for i in 0..6 {
            pred[i] = (raw_s8[i] as f32) * out_scale;
        }
        Ok(Gr4wPolicyOut { raw_s8, pred })
    }
}

fn linear_s8(blob: &[u8], x: &[i8], out: &mut [i8], relu: bool) {
    let wh = read_weight_hdr_fast(blob);
    let pay = &blob[wh.pay_off..];
    for (ch, dst) in out.iter_mut().enumerate().take(wh.oc) {
        let acc = dot_row_v2(&wh, pay, ch, x);
        let (b, mu, sh) = rq_params(blob, wh.oc, ch);
        let mut q = requant_sym_s8(acc, b, mu, sh);
        if relu && q < 0 {
            q = 0;
        }
        *dst = q;
    }
}

fn blend_map(
    cached: &mut [i32],
    fresh: &[i32],
    desc: Gr4wSlotDesc,
    halo: &[bool],
    grid: (usize, usize),
    half_clean: bool,
) {
    let (th, tw) = grid;
    for y in 0..desc.h {
        let ty = (y * th) / desc.h;
        for x in 0..desc.w {
            let tx = (x * tw) / desc.w;
            let base = (y * desc.w + x) * desc.c;
            if halo[ty * tw + tx] {
                cached[base..base + desc.c].copy_from_slice(&fresh[base..base + desc.c]);
            } else if half_clean {
                for ch in 0..desc.c {
                    let s = i64::from(cached[base + ch]) + i64::from(fresh[base + ch]);
                    cached[base + ch] = (s >> 1) as i32;
                }
            }
        }
    }
}
