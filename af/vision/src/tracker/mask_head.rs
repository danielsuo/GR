//! Pluggable zero-heap `#![no_std]` Stage-2 segmentation/keypoint/re-ID trait
//! ([`MaskTrackBackend`]), fail-closed signed-`s8` (`zp = 0`) ARMv7 NEON
//! [`MaskEmbedHead`] executor, and `< 1.5 ms` @ 800 MHz Cortex-A7 zero-blob
//! [`ClassicalMaskBackend`] (with optional `PersonHead-Nano` and `MaskEmbedHead`
//! attachment).

use crate::afnn::container::compute_afnn_crc32;
use crate::afnn::kernels::{
    k1a_pw_q7x8, k2a_dw3x3_s8, u5a_moe_router_s8, DwPadShape, K1Shape, MoeRouterCfg,
};
use crate::afnn::{Requant32, AFNN_ALIGN, Q7_SYM_MAX, Q7_SYM_MIN, SHIFT32_MAX, SHIFT32_MIN};
use crate::decode::{decode, DecodeConfig};
use crate::person_head::{
    self, HeadOutputs, PersonHeadArena, ValidatedWeights, INPUT_BYTES, PEAK_RAM_WITH_HEADS_BYTES,
};
use crate::preprocess::letterbox_rgb_to_ycbcr_i8;
use crate::weights::SIGMOID_LUT_Q16;

use super::types::{
    candidates_from_decode, combine_subject_obstacle_q8, cosine_similarity_q7_q15,
    l2_normalize_to_q7, AppearanceTemplate, EyeKeypoint, EyeSide, FrameView, PixelFormat, PointQ16,
    RectQ16, SubjectCandidate, SubjectMaskGrid, TargetKind, TrackerError, EMBED_DIM, MASK_CELLS,
    MASK_HEAD_MAX_SRAM_BYTES, MASK_SIDE, MAX_CANDIDATES, Q16_ONE,
};

/// 4-byte container magic for serialized INT8 [`MaskEmbedHead`] weights (`b"GRMK"`).
pub const MASK_HEAD_MAGIC: [u8; 4] = *b"GRMK";
/// Container format version for [`MaskEmbedHead`] (`1`).
pub const MASK_HEAD_VERSION: u16 = 1;
/// Fixed header size for `GRMK v1` containers (`32` bytes, 8-byte aligned).
pub const MASK_HEAD_HEADER_BYTES: usize = 32;
/// Header flag enabling residual skip connections across `16×16×C` DW-PW blocks.
pub const MASK_HEAD_FLAG_RESIDUAL: u16 = 1 << 0;
/// Header flag enabling conditional top-1 `U5a` NEON expert routing (`header[26] = num_experts`).
pub const MASK_HEAD_FLAG_MOE: u16 = 1 << 1;
/// ROI input resolution sampled into [`MaskEmbedHead`] and classical masking (`32×32`).
pub const MASK_HEAD_ROI_SIDE: usize = 32;
/// Space-to-depth (`2×2` of 4-ch `[Y, Cb, Cr, Grad]`) stem input channels (`16`).
pub const MASK_HEAD_STEM_CIN: usize = 16;
/// Output channels of the spatial `16×16` head (`[subject, obstacle, eye_l, eye_r]`).
pub const MASK_HEAD_OUT_CH: usize = 4;
/// Maximum supported trunk channel width for [`MaskEmbedHead`] (`192`, multiple of 16).
pub const MASK_HEAD_MAX_CHANNELS: usize = 192;
/// Maximum supported depthwise-separable block count for [`MaskEmbedHead`] (`16`).
pub const MASK_HEAD_MAX_BLOCKS: usize = 16;
/// Maximum supported top-1 conditional expert count for [`MaskEmbedHead`] (`16`, multiple of 4).
pub const MASK_HEAD_MAX_EXPERTS: usize = 16;

/// Pinned Cortex-A7 `a7_strict_64b` milli-cycles/MAC constants (matching `crate::afqw::cost`).
const MCYC_PW_I8: u64 = 506;
const MCYC_DW3_S1: u64 = 1_088;
const MCYC_GEMV_I8: u64 = 608;
// Empirically calibrated Cortex-A7 (`800 MHz`) cycle constants (strict upper bound on measured
// `qemu-arm -cpu cortex-a7 -d in_asm,exec,nochain` dynamic instructions in `tracker_verify`):
const CYC_ROI_32X32_EXTRACT: u64 = 175_000;
const CYC_CLASSICAL_MASK_EMBED: u64 = 235_000;
const CYC_CLASSICAL_DETECT_32X24: u64 = 52_000;
const CYC_CLASSICAL_EYE_REFINE: u64 = 32_000;
const CYC_CLASSICAL_ROI_REFINE: u64 = 115_000;
const CYC_PERSON_HEAD_DECODE: u64 = 95_000;

/// Per-call MAC and conservative Cortex-A7 cycle accounting returned by [`MaskTrackBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BackendWork {
    pub active_macs: u64,
    pub cycles_est: u64,
}

impl BackendWork {
    #[inline]
    pub const fn add(self, other: Self) -> Self {
        Self {
            active_macs: self.active_macs.saturating_add(other.active_macs),
            cycles_est: self.cycles_est.saturating_add(other.cycles_est),
        }
    }
}

/// Output of one ROI mask, obstacle, landmark, and appearance-embedding extraction pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaskEmbedOutput {
    /// Fine `16×16` dual `subject_weight` + `obstacle_ignore` mask over `roi`.
    pub mask: SubjectMaskGrid,
    /// Obstacle-excluded multi-channel appearance template + L2-normalized Q7 `embed_q7`.
    pub template: AppearanceTemplate,
    /// Fraction of core ROI cells occluded relative to prior template (`Q8 0..=255`).
    pub occluded_frac_q8: u8,
    /// Optional tight object box fitted to the high-confidence subject mask inside `roi`.
    pub tight_box: Option<RectQ16>,
    /// Optional localized left eye within `roi` (for `Face`/`Head` promotion & IPD).
    pub left_eye: Option<EyeKeypoint>,
    /// Optional localized right eye within `roi` (for `Face`/`Head` promotion & IPD).
    pub right_eye: Option<EyeKeypoint>,
}

impl Default for MaskEmbedOutput {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl MaskEmbedOutput {
    pub const EMPTY: Self = Self {
        mask: SubjectMaskGrid::EMPTY,
        template: AppearanceTemplate::EMPTY,
        occluded_frac_q8: 0,
        tight_box: None,
        left_eye: None,
        right_eye: None,
    };
}

/// Pluggable `#![no_std]` zero-heap Stage-2 detector, dual-mask segmenter, and re-ID backend.
pub trait MaskTrackBackend {
    /// Populates up to [`MAX_CANDIDATES`] subject detections for the current frame.
    fn detect_candidates(
        &mut self,
        frame: &FrameView<'_>,
        search_hint: Option<RectQ16>,
        out: &mut [SubjectCandidate; MAX_CANDIDATES],
    ) -> Result<(usize, BackendWork), TrackerError>;

    /// Extracts dual `16×16` subject/obstacle masks, L2-normalized Q7 appearance embedding,
    /// core occlusion fraction, and optional eye keypoints inside `roi`.
    fn extract_mask_and_embed(
        &mut self,
        frame: &FrameView<'_>,
        roi: RectQ16,
        kind: TargetKind,
        prior: Option<&AppearanceTemplate>,
        out: &mut MaskEmbedOutput,
    ) -> Result<BackendWork, TrackerError>;

    /// Refines a Kalman+gyro-predicted ROI against `template` via local translation/scale search.
    fn refine_roi(
        &mut self,
        frame: &FrameView<'_>,
        predicted_roi: RectQ16,
        template: &AppearanceTemplate,
    ) -> Result<(Option<(RectQ16, i16)>, BackendWork), TrackerError> {
        Ok(refine_roi_classical(frame, predicted_roi, template))
    }

    /// Resident weights + scratch SRAM footprint in bytes.
    fn sram_bytes(&self) -> u32;
}

#[inline]
fn ceil_mcyc(macs: u64, mcyc: u64) -> u64 {
    let prod = u128::from(macs) * u128::from(mcyc);
    prod.div_ceil(1_000).min(u128::from(u64::MAX)) as u64
}

#[inline]
fn align8(n: usize) -> Option<usize> {
    n.checked_add(AFNN_ALIGN - 1).map(|v| v & !(AFNN_ALIGN - 1))
}

#[inline]
fn rd_u16(b: &[u8], off: usize) -> Result<u16, TrackerError> {
    let end = off
        .checked_add(2)
        .ok_or(TrackerError::InvalidMaskHead("offset overflow"))?;
    let s = b.get(off..end).ok_or(TrackerError::MaskHeadTruncated {
        needed: end,
        actual: b.len(),
    })?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

#[inline]
fn rd_u32(b: &[u8], off: usize) -> Result<u32, TrackerError> {
    let end = off
        .checked_add(4)
        .ok_or(TrackerError::InvalidMaskHead("offset overflow"))?;
    let s = b.get(off..end).ok_or(TrackerError::MaskHeadTruncated {
        needed: end,
        actual: b.len(),
    })?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
fn rd_i32_fast(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// Architecture hyperparameters for a zero-heap signed-`s8` (`zp = 0`) [`MaskEmbedHead`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaskEmbedSpec {
    /// Trunk feature width `C` (`16..=192`, multiple of 16 for ARMv7 NEON `K1a`/`K2a`/`U5a`).
    pub channels: u8,
    /// Number of `16×16×C` depthwise-3×3 + pointwise-1×1 residual blocks (`1..=16`).
    pub num_blocks: u8,
    /// Number of top-1 conditional expert trunks (`1` for dense, or multiple of 4 in `4..=16`
    /// routed via ARMv7 NEON `U5a` with `MASK_HEAD_FLAG_MOE`).
    pub num_experts: u8,
    /// Enables saturating symmetric-`s8` residual skip connections on each block.
    pub residual: bool,
    /// Eye-keypoint activation threshold on the `SIGMOID_LUT_Q16` eye channels (`Q16`).
    pub eye_score_thr_q16: u16,
}

impl MaskEmbedSpec {
    /// Ultra-compact `~10.6 KB` weight / `38.4 KB` total-SRAM INT8 tier (`C=32, B=4, E=1`, `~1.5 ms`).
    pub const NANO: Self = Self {
        channels: 32,
        num_blocks: 4,
        num_experts: 1,
        residual: true,
        eye_score_thr_q16: 39_321,
    };

    /// Small `~204 KB` weight / `~262 KB` total-SRAM conditional INT8 tier (`C=64, B=8, E=4`, `~7.9 ms`).
    pub const SMALL_250K: Self = Self {
        channels: 64,
        num_blocks: 8,
        num_experts: 4,
        residual: true,
        eye_score_thr_q16: 39_321,
    };

    /// Mid-tier `~580 KiB` dense total-SRAM INT8 configuration (`C=192, B=12, E=1`, inside `0.5–5 MiB`).
    pub const STANDARD_512K: Self = Self {
        channels: 192,
        num_blocks: 12,
        num_experts: 1,
        residual: true,
        eye_score_thr_q16: 39_321,
    };

    /// Medium `~1.50 MB` weight / `~1.62 MB` total-SRAM conditional INT8 tier (`C=128, B=9, E=8`, `~29.4 ms`).
    pub const MED_1_5M: Self = Self {
        channels: 128,
        num_blocks: 9,
        num_experts: 8,
        residual: true,
        eye_score_thr_q16: 39_321,
    };

    /// Validates channel alignment, block count, and expert count bounds.
    pub const fn validate(&self) -> Result<(), TrackerError> {
        let c = self.channels as usize;
        let b = self.num_blocks as usize;
        let e = self.num_experts as usize;
        if c < 16 || c > MASK_HEAD_MAX_CHANNELS || !c.is_multiple_of(16) {
            return Err(TrackerError::InvalidMaskHead(
                "channels must be a multiple of 16 in 16..=192",
            ));
        }
        if b == 0 || b > MASK_HEAD_MAX_BLOCKS {
            return Err(TrackerError::InvalidMaskHead(
                "num_blocks must be in 1..=16",
            ));
        }
        if e != 1 && (e < 4 || e > MASK_HEAD_MAX_EXPERTS || !e.is_multiple_of(4)) {
            return Err(TrackerError::InvalidMaskHead(
                "num_experts must be 1 or a multiple of 4 in 4..=16",
            ));
        }
        if self.eye_score_thr_q16 == 0 {
            return Err(TrackerError::InvalidMaskHead(
                "eye_score_thr_q16 must be >= 1",
            ));
        }
        Ok(())
    }

    /// Exact caller-supplied `i8` scratch length required to execute [`MaskEmbedHead::infer`].
    ///
    /// Layout: `buf_a[256*C] + buf_b[256*C] + pad[18*18*C] + w_stage[max_layer_w]`.
    pub const fn scratch_len(&self) -> usize {
        let c = self.channels as usize;
        let e = self.num_experts as usize;
        let feat = MASK_CELLS * c;
        let pad = (MASK_SIDE + 2) * (MASK_SIDE + 2) * c;
        let max_w1 = c * c;
        let max_w2 = EMBED_DIM * c;
        let max_w3 = MASK_HEAD_STEM_CIN * c;
        let max_w4 = e * c;
        let m12 = if max_w1 > max_w2 { max_w1 } else { max_w2 };
        let m123 = if m12 > max_w3 { m12 } else { max_w3 };
        let w_stage = if m123 > max_w4 { m123 } else { max_w4 };
        feat * 2 + pad + w_stage
    }

    /// Exact serialized `GRMK v1` container byte size (8-byte aligned).
    pub fn container_bytes(&self) -> Result<usize, TrackerError> {
        self.validate()?;
        let c = self.channels as usize;
        let b = self.num_blocks as usize;
        let e = self.num_experts as usize;
        let layer_bytes = |w_len: usize, c_out: usize| -> Option<usize> {
            let rq = c_out.checked_mul(12)?; // bias_i32 + mult_i32 + shift_i32
            align8(w_len)?.checked_add(align8(rq)?)
        };
        let mut total = MASK_HEAD_HEADER_BYTES;
        // Stem: K1a(K=16, N=C)
        total = total
            .checked_add(
                layer_bytes(MASK_HEAD_STEM_CIN * c, c)
                    .ok_or(TrackerError::InvalidMaskHead("stem size overflow"))?,
            )
            .ok_or(TrackerError::InvalidMaskHead("container overflow"))?;
        // Optional conditional top-1 router: U5a(D=C, K=E) + bias_i32[E]
        if e > 1 {
            let rtr_b = align8(e * c)
                .and_then(|w| w.checked_add(align8(e * 4)?))
                .ok_or(TrackerError::InvalidMaskHead("router bytes overflow"))?;
            total = total
                .checked_add(rtr_b)
                .ok_or(TrackerError::InvalidMaskHead("container overflow"))?;
        }
        // `E` expert trunks, each: `B` x (DW3x3(C) + PW1x1(C -> C)) + mask head K1a(K=C, N=4)
        let dw_b = layer_bytes(9 * c, c).ok_or(TrackerError::InvalidMaskHead("dw overflow"))?;
        let pw_b = layer_bytes(c * c, c).ok_or(TrackerError::InvalidMaskHead("pw overflow"))?;
        let msk_b = layer_bytes(c * MASK_HEAD_OUT_CH, MASK_HEAD_OUT_CH)
            .ok_or(TrackerError::InvalidMaskHead("mask head overflow"))?;
        let one_exp = dw_b
            .checked_add(pw_b)
            .and_then(|v| v.checked_mul(b))
            .and_then(|v| v.checked_add(msk_b))
            .ok_or(TrackerError::InvalidMaskHead("expert bytes overflow"))?;
        let all_exp = one_exp
            .checked_mul(e)
            .ok_or(TrackerError::InvalidMaskHead("all-experts bytes overflow"))?;
        total = total
            .checked_add(all_exp)
            .ok_or(TrackerError::InvalidMaskHead("container overflow"))?;
        // Shared-space re-ID embedding head: U5a GEMV(D=C, K=EMBED_DIM) + bias_i32[EMBED_DIM]
        let emb_b = align8(EMBED_DIM * c)
            .and_then(|w| w.checked_add(align8(EMBED_DIM * 4)?))
            .ok_or(TrackerError::InvalidMaskHead("embed head overflow"))?;
        total
            .checked_add(emb_b)
            .ok_or(TrackerError::InvalidMaskHead("container overflow"))
    }

    /// Exact active INT8 MACs per ROI forward pass (only 1 routed expert executes when `E > 1`).
    pub const fn active_macs(&self) -> u64 {
        let m = MASK_CELLS as u64;
        let c = self.channels as u64;
        let b = self.num_blocks as u64;
        let e = self.num_experts as u64;
        let stem = m * (MASK_HEAD_STEM_CIN as u64) * c;
        let router = if e > 1 { c * e } else { 0 };
        let blocks = b * (m * c * 9 + m * c * c);
        let mask = m * c * (MASK_HEAD_OUT_CH as u64);
        let embed = c * (EMBED_DIM as u64);
        stem + router + blocks + mask + embed
    }

    /// Conservative Cortex-A7 `a7_strict_64b` integer cycle estimate per ROI forward pass.
    pub fn cycles_est(&self) -> u64 {
        let m = MASK_CELLS as u64;
        let c = self.channels as u64;
        let b = self.num_blocks as u64;
        let e = self.num_experts as u64;
        let stem_cyc = ceil_mcyc(m * (MASK_HEAD_STEM_CIN as u64) * c, MCYC_PW_I8);
        let router_cyc = if e > 1 {
            m * c * 2 + ceil_mcyc(c * e, MCYC_GEMV_I8) + 128
        } else {
            0
        };
        let dw_cyc = ceil_mcyc(m * c * 9, MCYC_DW3_S1);
        let pw_cyc = ceil_mcyc(m * c * c, MCYC_PW_I8);
        let nonmac_blk = m * c * 3; // pad + ReLU + residual add
        let mask_cyc = ceil_mcyc(m * c * (MASK_HEAD_OUT_CH as u64), MCYC_PW_I8) + m * 8;
        let pool_emb_cyc = m * c * 2 + ceil_mcyc(c * (EMBED_DIM as u64), MCYC_GEMV_I8) + 256;
        CYC_ROI_32X32_EXTRACT
            .saturating_add(stem_cyc)
            .saturating_add(router_cyc)
            .saturating_add(b.saturating_mul(dw_cyc + pw_cyc + nonmac_blk))
            .saturating_add(mask_cyc)
            .saturating_add(pool_emb_cyc)
    }
}

#[derive(Debug, Clone, Copy)]
struct LayerSlice {
    w_off: usize,
    w_len: usize,
    rq_off: usize,
    c_out: usize,
}

/// Validated, fail-closed, zero-heap `#![no_std]` signed-`s8` (`zp = 0`) INT8 segmentation,
/// eye-keypoint, and `32`-D Q7 re-ID embedding head (`<= 5 MiB` SRAM hard cap).
///
/// Dispatches directly through the audited ARMv7-A Cortex-A7 NEON `afnn::kernels`
/// (`k1a_pw_q7x8`, `k2a_dw3x3_s8`, `u5a_moe_router_s8`) with `0` LSB parity against the
/// portable scalar reference, ready for drop-in trained JAX INT8 `GRMK v1` weights.
#[derive(Debug, Clone, Copy)]
pub struct MaskEmbedHead<'a> {
    raw: &'a [u8],
    spec: MaskEmbedSpec,
    crc32: u32,
    sram_bytes: usize,
    stem: LayerSlice,
    router_w_off: usize,
    router_b_off: usize,
    /// Byte stride between consecutive experts (`0` when `num_experts == 1`).
    expert_stride: usize,
    /// Expert-0 block slices; expert `e` sits at `offset + e * expert_stride`.
    blocks: [(LayerSlice, LayerSlice); MASK_HEAD_MAX_BLOCKS],
    /// Expert-0 mask-output slice; expert `e` sits at `offset + e * expert_stride`.
    mask_out: LayerSlice,
    embed_w_off: usize,
    embed_b_off: usize,
}

impl LayerSlice {
    #[inline]
    const fn shifted(self, delta: usize) -> Self {
        Self {
            w_off: self.w_off + delta,
            w_len: self.w_len,
            rq_off: self.rq_off + delta,
            c_out: self.c_out,
        }
    }
}

/// Encodes a deterministic, valid `GRMK v1` container header and updates its IEEE 802.3
/// CRC-32 in-place (zero heap; caller fills layer payload bytes before calling).
pub fn write_grmk_header_and_crc(buf: &mut [u8], spec: MaskEmbedSpec) -> Result<u32, TrackerError> {
    spec.validate()?;
    let total = spec.container_bytes()?;
    if buf.len() != total {
        return Err(TrackerError::MaskHeadLengthMismatch {
            declared: total,
            actual: buf.len(),
        });
    }
    let sram = total
        .checked_add(spec.scratch_len())
        .ok_or(TrackerError::InvalidMaskHead("SRAM size overflow"))?;
    if sram > MASK_HEAD_MAX_SRAM_BYTES {
        return Err(TrackerError::MaskHeadSramExceeded {
            needed: sram,
            budget: MASK_HEAD_MAX_SRAM_BYTES,
        });
    }
    let mut flags = if spec.residual {
        MASK_HEAD_FLAG_RESIDUAL
    } else {
        0
    };
    if spec.num_experts > 1 {
        flags |= MASK_HEAD_FLAG_MOE;
    }
    buf[0..4].copy_from_slice(&MASK_HEAD_MAGIC);
    buf[4..6].copy_from_slice(&MASK_HEAD_VERSION.to_le_bytes());
    buf[6..8].copy_from_slice(&flags.to_le_bytes());
    buf[8] = spec.channels;
    buf[9] = spec.num_blocks;
    buf[10] = EMBED_DIM as u8;
    buf[11] = 0; // strict zp = 0
    buf[12..16].copy_from_slice(&0u32.to_le_bytes());
    buf[16..20].copy_from_slice(&(total as u32).to_le_bytes());
    buf[20..24].copy_from_slice(&(sram as u32).to_le_bytes());
    buf[24..26].copy_from_slice(&spec.eye_score_thr_q16.to_le_bytes());
    buf[26] = if spec.num_experts > 1 {
        spec.num_experts
    } else {
        0
    };
    buf[27..32].fill(0);
    let crc = compute_afnn_crc32(buf);
    buf[12..16].copy_from_slice(&crc.to_le_bytes());
    Ok(crc)
}

impl<'a> MaskEmbedHead<'a> {
    /// Parses and validates a `GRMK v1` signed-`s8` (`zp = 0`) container against `sram_budget_bytes`
    /// (clamped by [`MASK_HEAD_MAX_SRAM_BYTES`] = `5 MiB`). Fails closed on bad magic/version/CRC,
    /// truncated/trailing bytes, non-zero zero-point, out-of-range weights (`-128`), invalid shifts,
    /// accumulator overflow, non-zero padding, or SRAM budget overrun.
    pub fn from_bytes(raw: &'a [u8], sram_budget_bytes: usize) -> Result<Self, TrackerError> {
        if sram_budget_bytes == 0 || sram_budget_bytes > MASK_HEAD_MAX_SRAM_BYTES {
            return Err(TrackerError::MaskHeadSramExceeded {
                needed: sram_budget_bytes,
                budget: MASK_HEAD_MAX_SRAM_BYTES,
            });
        }
        if raw.len() < MASK_HEAD_HEADER_BYTES {
            return Err(TrackerError::MaskHeadTruncated {
                needed: MASK_HEAD_HEADER_BYTES,
                actual: raw.len(),
            });
        }
        if raw[0..4] != MASK_HEAD_MAGIC {
            return Err(TrackerError::BadMaskHeadMagic);
        }
        let ver = rd_u16(raw, 4)?;
        if ver != MASK_HEAD_VERSION {
            return Err(TrackerError::UnsupportedMaskHeadVersion(ver));
        }
        let flags = rd_u16(raw, 6)?;
        if flags & !(MASK_HEAD_FLAG_RESIDUAL | MASK_HEAD_FLAG_MOE) != 0 {
            return Err(TrackerError::InvalidMaskHead("unknown header flag bits"));
        }
        let channels = raw[8];
        let num_blocks = raw[9];
        let embed_dim = raw[10] as usize;
        let zp = raw[11];
        if embed_dim != EMBED_DIM {
            return Err(TrackerError::InvalidMaskHead("unsupported embed_dim"));
        }
        if zp != 0 {
            return Err(TrackerError::InvalidMaskHead(
                "non-zero quantization zero-point forbidden (zp must be 0)",
            ));
        }
        let expected_crc = rd_u32(raw, 12)?;
        let declared_total = rd_u32(raw, 16)? as usize;
        if declared_total != raw.len() {
            return Err(TrackerError::MaskHeadLengthMismatch {
                declared: declared_total,
                actual: raw.len(),
            });
        }
        if !declared_total.is_multiple_of(AFNN_ALIGN) {
            return Err(TrackerError::InvalidMaskHead(
                "container byte length must be 8-byte aligned",
            ));
        }
        let is_moe = (flags & MASK_HEAD_FLAG_MOE) != 0;
        let num_experts = if is_moe {
            let e = raw[26];
            if e <= 1 {
                return Err(TrackerError::InvalidMaskHead(
                    "MASK_HEAD_FLAG_MOE requires num_experts >= 4",
                ));
            }
            if raw[27..32].iter().any(|&b| b != 0) {
                return Err(TrackerError::InvalidMaskHead(
                    "reserved header bytes must be zero",
                ));
            }
            e
        } else {
            if raw[26..32].iter().any(|&b| b != 0) {
                return Err(TrackerError::InvalidMaskHead(
                    "reserved header bytes must be zero",
                ));
            }
            1
        };
        let eye_score_thr_q16 = rd_u16(raw, 24)?;
        let spec = MaskEmbedSpec {
            channels,
            num_blocks,
            num_experts,
            residual: (flags & MASK_HEAD_FLAG_RESIDUAL) != 0,
            eye_score_thr_q16,
        };
        spec.validate()?;
        let exact_bytes = spec.container_bytes()?;
        if raw.len() != exact_bytes {
            return Err(TrackerError::MaskHeadLengthMismatch {
                declared: exact_bytes,
                actual: raw.len(),
            });
        }
        let needed_sram = raw
            .len()
            .checked_add(spec.scratch_len())
            .ok_or(TrackerError::InvalidMaskHead("SRAM size overflow"))?;
        let declared_sram = rd_u32(raw, 20)? as usize;
        if declared_sram < needed_sram {
            return Err(TrackerError::InvalidMaskHead(
                "declared_sram_bytes smaller than weights + scratch",
            ));
        }
        let effective_sram = declared_sram.max(needed_sram);
        if effective_sram > sram_budget_bytes {
            return Err(TrackerError::MaskHeadSramExceeded {
                needed: effective_sram,
                budget: sram_budget_bytes,
            });
        }
        let actual_crc = compute_afnn_crc32(raw);
        if actual_crc != expected_crc {
            return Err(TrackerError::MaskHeadCrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let mut cursor = MASK_HEAD_HEADER_BYTES;
        let check_conv = |cur: &mut usize,
                          w_len: usize,
                          c_out: usize,
                          fan_in: usize|
         -> Result<LayerSlice, TrackerError> {
            let w_off = *cur;
            let w_pad = align8(w_len).ok_or(TrackerError::InvalidMaskHead("align overflow"))?;
            for &wb in &raw[w_off..w_off + w_len] {
                let v = wb as i8;
                if !(Q7_SYM_MIN..=Q7_SYM_MAX).contains(&v) {
                    return Err(TrackerError::InvalidMaskHead(
                        "weight -128 forbidden in symmetric s8 kernel",
                    ));
                }
            }
            if raw[w_off + w_len..w_off + w_pad].iter().any(|&b| b != 0) {
                return Err(TrackerError::InvalidMaskHead(
                    "non-zero weight alignment pad",
                ));
            }
            let rq_off = w_off + w_pad;
            let rq_len = c_out * 12;
            let rq_pad = align8(rq_len).ok_or(TrackerError::InvalidMaskHead("align overflow"))?;
            let worst_mac = 128i64 * i64::from(Q7_SYM_MAX) * (fan_in as i64);
            for ch in 0..c_out {
                let bias = rd_i32_fast(raw, rq_off + ch * 4);
                let mult = rd_i32_fast(raw, rq_off + c_out * 4 + ch * 4);
                let shift = rd_i32_fast(raw, rq_off + c_out * 8 + ch * 4);
                if mult < 0 {
                    return Err(TrackerError::InvalidMaskHead("negative Q31 requant mult"));
                }
                if !(SHIFT32_MIN..=SHIFT32_MAX).contains(&shift) {
                    return Err(TrackerError::InvalidMaskHead(
                        "requant shift outside [-31, 15]",
                    ));
                }
                let bound = i64::from(bias).abs().saturating_add(worst_mac);
                if bound > i64::from(i32::MAX) {
                    return Err(TrackerError::InvalidMaskHead(
                        "worst-case i32 accumulator overflow",
                    ));
                }
            }
            if raw[rq_off + rq_len..rq_off + rq_pad]
                .iter()
                .any(|&b| b != 0)
            {
                return Err(TrackerError::InvalidMaskHead("non-zero requant pad"));
            }
            *cur = rq_off + rq_pad;
            Ok(LayerSlice {
                w_off,
                w_len,
                rq_off,
                c_out,
            })
        };

        let check_gemv = |cur: &mut usize,
                          k_out: usize,
                          fan_in: usize|
         -> Result<(usize, usize), TrackerError> {
            let w_off = *cur;
            let w_len = k_out * fan_in;
            let w_pad = align8(w_len).ok_or(TrackerError::InvalidMaskHead("align overflow"))?;
            for &wb in &raw[w_off..w_off + w_len] {
                let v = wb as i8;
                if !(Q7_SYM_MIN..=Q7_SYM_MAX).contains(&v) {
                    return Err(TrackerError::InvalidMaskHead(
                        "embed weight -128 forbidden in symmetric s8 kernel",
                    ));
                }
            }
            if raw[w_off + w_len..w_off + w_pad].iter().any(|&x| x != 0) {
                return Err(TrackerError::InvalidMaskHead("non-zero embed weight pad"));
            }
            let b_off = w_off + w_pad;
            let b_len = k_out * 4;
            let b_pad = align8(b_len).ok_or(TrackerError::InvalidMaskHead("align overflow"))?;
            let worst = 128i64 * i64::from(Q7_SYM_MAX) * (fan_in as i64);
            for k in 0..k_out {
                let bias = rd_i32_fast(raw, b_off + k * 4);
                if i64::from(bias).abs().saturating_add(worst) > i64::from(i32::MAX) {
                    return Err(TrackerError::InvalidMaskHead("embed accumulator overflow"));
                }
            }
            if raw[b_off + b_len..b_off + b_pad].iter().any(|&x| x != 0) {
                return Err(TrackerError::InvalidMaskHead("non-zero embed bias pad"));
            }
            *cur = b_off + b_pad;
            Ok((w_off, b_off))
        };

        let c = spec.channels as usize;
        let b = spec.num_blocks as usize;
        let e = spec.num_experts as usize;
        let stem = check_conv(&mut cursor, MASK_HEAD_STEM_CIN * c, c, MASK_HEAD_STEM_CIN)?;
        let (router_w_off, router_b_off) = if e > 1 {
            check_gemv(&mut cursor, e, c)?
        } else {
            (0, 0)
        };
        let exp0_start = cursor;
        let empty_ls = LayerSlice {
            w_off: 0,
            w_len: 0,
            rq_off: 0,
            c_out: 0,
        };
        let mut blocks = [(empty_ls, empty_ls); MASK_HEAD_MAX_BLOCKS];
        for slot in blocks.iter_mut().take(b) {
            let dw = check_conv(&mut cursor, 9 * c, c, 9)?;
            let pw = check_conv(&mut cursor, c * c, c, c)?;
            *slot = (dw, pw);
        }
        let mask_out = check_conv(&mut cursor, c * MASK_HEAD_OUT_CH, MASK_HEAD_OUT_CH, c)?;
        let one_exp_stride = cursor - exp0_start;
        // Fail-closed validate all remaining experts `1..E` at parse time.
        for _ in 1..e {
            let ei_start = cursor;
            for _ in 0..b {
                let _ = check_conv(&mut cursor, 9 * c, c, 9)?;
                let _ = check_conv(&mut cursor, c * c, c, c)?;
            }
            let _ = check_conv(&mut cursor, c * MASK_HEAD_OUT_CH, MASK_HEAD_OUT_CH, c)?;
            debug_assert_eq!(cursor - ei_start, one_exp_stride);
        }
        let expert_stride = if e > 1 { one_exp_stride } else { 0 };
        let (embed_w_off, embed_b_off) = check_gemv(&mut cursor, EMBED_DIM, c)?;
        debug_assert_eq!(cursor, raw.len());

        Ok(Self {
            raw,
            spec,
            crc32: expected_crc,
            sram_bytes: effective_sram,
            stem,
            router_w_off,
            router_b_off,
            expert_stride,
            blocks,
            mask_out,
            embed_w_off,
            embed_b_off,
        })
    }
}

/// Pre-validated, immutably owned `GRMK v1` container (`alloc` / `std`) that verifies magic,
/// version, SRAM budget, CRC-32, `zp = 0`, `-128`-free weights, and bias overflow headroom once
/// at load time and borrows [`MaskEmbedHead`] in `O(1)` without re-hashing on every frame.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone)]
pub struct OwnedMaskEmbedHead {
    raw: alloc::sync::Arc<[u8]>,
    spec: MaskEmbedSpec,
    crc32: u32,
    sram_bytes: usize,
    stem: LayerSlice,
    router_w_off: usize,
    router_b_off: usize,
    expert_stride: usize,
    blocks: [(LayerSlice, LayerSlice); MASK_HEAD_MAX_BLOCKS],
    mask_out: LayerSlice,
    embed_w_off: usize,
    embed_b_off: usize,
}

#[cfg(feature = "alloc")]
impl OwnedMaskEmbedHead {
    /// Validates and takes shared immutable ownership of a `GRMK v1` container.
    pub fn from_bytes(
        raw: alloc::vec::Vec<u8>,
        sram_budget_bytes: usize,
    ) -> Result<Self, TrackerError> {
        let arc: alloc::sync::Arc<[u8]> = alloc::sync::Arc::from(raw);
        let h = MaskEmbedHead::from_bytes(&arc, sram_budget_bytes)?;
        let (
            spec,
            crc32,
            sram_bytes,
            stem,
            router_w_off,
            router_b_off,
            expert_stride,
            blocks,
            mask_out,
            embed_w_off,
            embed_b_off,
        ) = (
            h.spec,
            h.crc32,
            h.sram_bytes,
            h.stem,
            h.router_w_off,
            h.router_b_off,
            h.expert_stride,
            h.blocks,
            h.mask_out,
            h.embed_w_off,
            h.embed_b_off,
        );
        Ok(Self {
            raw: arc,
            spec,
            crc32,
            sram_bytes,
            stem,
            router_w_off,
            router_b_off,
            expert_stride,
            blocks,
            mask_out,
            embed_w_off,
            embed_b_off,
        })
    }

    /// Borrows a zero-cost [`MaskEmbedHead`] view into the pre-validated immutable container.
    #[inline]
    #[must_use]
    pub fn as_head(&self) -> MaskEmbedHead<'_> {
        MaskEmbedHead {
            raw: &self.raw,
            spec: self.spec,
            crc32: self.crc32,
            sram_bytes: self.sram_bytes,
            stem: self.stem,
            router_w_off: self.router_w_off,
            router_b_off: self.router_b_off,
            expert_stride: self.expert_stride,
            blocks: self.blocks,
            mask_out: self.mask_out,
            embed_w_off: self.embed_w_off,
            embed_b_off: self.embed_b_off,
        }
    }
}

impl<'a> MaskEmbedHead<'a> {
    #[inline]
    pub const fn spec(&self) -> MaskEmbedSpec {
        self.spec
    }

    #[inline]
    pub const fn crc32(&self) -> u32 {
        self.crc32
    }

    #[inline]
    pub const fn weight_bytes(&self) -> usize {
        self.raw.len()
    }

    #[inline]
    pub const fn scratch_len(&self) -> usize {
        self.spec.scratch_len()
    }

    #[inline]
    pub const fn sram_bytes(&self) -> usize {
        self.sram_bytes
    }

    #[inline]
    pub const fn active_macs(&self) -> u64 {
        self.spec.active_macs()
    }

    #[inline]
    pub fn cycles_est(&self) -> u64 {
        self.spec.cycles_est()
    }

    fn load_layer<'s>(
        &self,
        ls: LayerSlice,
        w_stage: &'s mut [i8],
        bias: &'s mut [i32; MASK_HEAD_MAX_CHANNELS],
        mult: &'s mut [i32; MASK_HEAD_MAX_CHANNELS],
        shift: &'s mut [i32; MASK_HEAD_MAX_CHANNELS],
    ) -> (&'s [i8], Requant32<'s>) {
        let src = &self.raw[ls.w_off..ls.w_off + ls.w_len];
        for (d, &s) in w_stage[..ls.w_len].iter_mut().zip(src.iter()) {
            *d = s as i8;
        }
        let n = ls.c_out;
        for ch in 0..n {
            bias[ch] = rd_i32_fast(self.raw, ls.rq_off + ch * 4);
            mult[ch] = rd_i32_fast(self.raw, ls.rq_off + n * 4 + ch * 4);
            shift[ch] = rd_i32_fast(self.raw, ls.rq_off + n * 8 + ch * 4);
        }
        (
            &w_stage[..ls.w_len],
            Requant32 {
                bias: &bias[..n],
                mult: &mult[..n],
                shift: &shift[..n],
                zp_out: 0,
            },
        )
    }

    /// Executes the INT8 signed-`s8` (`zp = 0`) mask + eye-keypoint + `32`-D Q7 re-ID forward
    /// pass on `roi` of `frame` using caller-supplied `scratch` (zero heap allocation, bit-exact
    /// between x86-64 scalar and ARMv7 Cortex-A7 NEON).
    pub fn infer(
        &self,
        frame: &FrameView<'_>,
        roi: RectQ16,
        prior: Option<&AppearanceTemplate>,
        scratch: &mut [i8],
        out: &mut MaskEmbedOutput,
    ) -> Result<BackendWork, TrackerError> {
        if !roi.is_valid() {
            return Err(TrackerError::InvalidRect("MaskEmbedHead roi is empty"));
        }
        let need = self.spec.scratch_len();
        if scratch.len() < need {
            return Err(TrackerError::ScratchTooSmall {
                needed: need,
                actual: scratch.len(),
            });
        }

        let patch = extract_roi_patch32(frame, roi);
        // Pack 32x32x4 `[Y, Cb, Cr, Grad]` via 2x2 space-to-depth into 16x16x16 (`4,096 B`).
        let mut s2d = [0i8; MASK_CELLS * MASK_HEAD_STEM_CIN];
        for mr in 0..MASK_SIDE {
            for mc in 0..MASK_SIDE {
                let dst = (mr * MASK_SIDE + mc) * MASK_HEAD_STEM_CIN;
                let mut k = 0usize;
                for dr in 0..2 {
                    for dc in 0..2 {
                        let idx = (mr * 2 + dr) * MASK_HEAD_ROI_SIDE + (mc * 2 + dc);
                        s2d[dst + k] = patch.y[idx];
                        s2d[dst + k + 1] = patch.cb[idx];
                        s2d[dst + k + 2] = patch.cr[idx];
                        s2d[dst + k + 3] = ((i16::from(patch.grad[idx]) / 2).min(127)) as i8;
                        k += 4;
                    }
                }
            }
        }

        let c = self.spec.channels as usize;
        let feat_len = MASK_CELLS * c;
        let pad_len = (MASK_SIDE + 2) * (MASK_SIDE + 2) * c;
        let (buf_a, rest) = scratch[..need].split_at_mut(feat_len);
        let (buf_b, rest) = rest.split_at_mut(feat_len);
        let (pad_buf, w_stage) = rest.split_at_mut(pad_len);

        let mut bias = [0i32; MASK_HEAD_MAX_CHANNELS];
        let mut mult = [0i32; MASK_HEAD_MAX_CHANNELS];
        let mut shift = [0i32; MASK_HEAD_MAX_CHANNELS];

        // 1. Stem K1a (256 x 16 -> 256 x C) + symmetric-s8 ReLU.
        {
            let (w_pack, rq) =
                self.load_layer(self.stem, w_stage, &mut bias, &mut mult, &mut shift);
            k1a_pw_q7x8(
                &s2d,
                w_pack,
                buf_a,
                K1Shape {
                    m: MASK_CELLS,
                    n: c,
                    k: MASK_HEAD_STEM_CIN,
                    a_stride: MASK_HEAD_STEM_CIN,
                },
                rq,
            )?;
            relu_sym_s8(buf_a);
        }

        // 1b. Optional conditional top-1 expert routing via ARMv7 NEON `U5a` (`0` LSB exact).
        let exp_delta = if self.spec.num_experts > 1 {
            let e = self.spec.num_experts as usize;
            let mut rtr_sum = [0i32; MASK_HEAD_MAX_CHANNELS];
            for i in 0..MASK_CELLS {
                let row = &buf_a[i * c..(i + 1) * c];
                for ch in 0..c {
                    // `buf_a` is post-ReLU in `0..=127` -> `sum <= 32,512`, exact `(sum + 128) >> 8`.
                    rtr_sum[ch] += i32::from(row[ch]);
                }
            }
            let mut rtr_feat = [0i8; MASK_HEAD_MAX_CHANNELS];
            for ch in 0..c {
                rtr_feat[ch] = ((rtr_sum[ch] + (MASK_CELLS as i32 / 2)) >> 8).clamp(0, 127) as i8;
            }
            let rw_len = e * c;
            for (d, &s) in w_stage[..rw_len]
                .iter_mut()
                .zip(self.raw[self.router_w_off..self.router_w_off + rw_len].iter())
            {
                *d = s as i8;
            }
            let mut rtr_bias = [0i32; MASK_HEAD_MAX_EXPERTS];
            for (k, slot) in rtr_bias.iter_mut().enumerate().take(e) {
                *slot = rd_i32_fast(self.raw, self.router_b_off + k * 4);
            }
            let mut rtr_logits = [0i32; MASK_HEAD_MAX_EXPERTS];
            let top2 = u5a_moe_router_s8(
                &rtr_feat[..c],
                &w_stage[..rw_len],
                &rtr_bias[..e],
                &mut rtr_logits[..e],
                MoeRouterCfg {
                    d: c,
                    k_exp: e,
                    prev_expert: 0,
                    hyst_margin: 0,
                },
            )?;
            let best_e = (top2[0] as usize).min(e - 1);
            best_e * self.expert_stride
        } else {
            0
        };

        // 2. `B` x (ZeroPad1 -> K2a DW3x3 + ReLU -> K1a PW1x1 + Residual + ReLU).
        let pw_pad_w = MASK_SIDE + 2;
        for blk_idx in 0..(self.spec.num_blocks as usize) {
            let (dw_ls0, pw_ls0) = self.blocks[blk_idx];
            let dw_ls = dw_ls0.shifted(exp_delta);
            let pw_ls = pw_ls0.shifted(exp_delta);
            zero_pad_16x16(buf_a, pad_buf, c);
            let (dw_w, dw_rq) = self.load_layer(dw_ls, w_stage, &mut bias, &mut mult, &mut shift);
            k2a_dw3x3_s8(
                pad_buf,
                dw_w,
                buf_b,
                DwPadShape {
                    h: MASK_SIDE,
                    w: MASK_SIDE,
                    c,
                    stride: 1,
                    in_w: pw_pad_w,
                },
                dw_rq,
            )?;
            relu_sym_s8(buf_b);

            let (pw_w, pw_rq) = self.load_layer(pw_ls, w_stage, &mut bias, &mut mult, &mut shift);
            // Reuse first `feat_len` bytes of `pad_buf` (`18*18*C > 16*16*C`) for PW output.
            let pw_out = &mut pad_buf[..feat_len];
            k1a_pw_q7x8(
                buf_b,
                pw_w,
                pw_out,
                K1Shape {
                    m: MASK_CELLS,
                    n: c,
                    k: c,
                    a_stride: c,
                },
                pw_rq,
            )?;
            if self.spec.residual {
                for (a, &d) in buf_a.iter_mut().zip(pw_out.iter()) {
                    let s = (i16::from(*a) + i16::from(d)).clamp(0, 127);
                    *a = s as i8;
                }
            } else {
                for (a, &d) in buf_a.iter_mut().zip(pw_out.iter()) {
                    *a = d.max(0);
                }
            }
        }

        // 3. Spatial 16x16x4 dual-mask + bilateral eye-keypoint head via K1a.
        let mut head_logits = [0i8; MASK_CELLS * MASK_HEAD_OUT_CH];
        {
            let (mw, mrq) = self.load_layer(
                self.mask_out.shifted(exp_delta),
                w_stage,
                &mut bias,
                &mut mult,
                &mut shift,
            );
            k1a_pw_q7x8(
                buf_a,
                mw,
                &mut head_logits,
                K1Shape {
                    m: MASK_CELLS,
                    n: MASK_HEAD_OUT_CH,
                    k: c,
                    a_stride: c,
                },
                mrq,
            )?;
        }

        let mut mask = SubjectMaskGrid {
            roi,
            subject_weight: [0u8; MASK_CELLS],
            obstacle_ignore: [0u8; MASK_CELLS],
        };
        let mut eye_l_q16 = [0u16; MASK_CELLS];
        let mut eye_r_q16 = [0u16; MASK_CELLS];
        for i in 0..MASK_CELLS {
            let base = i * MASK_HEAD_OUT_CH;
            let s_q16 = SIGMOID_LUT_Q16[(i16::from(head_logits[base]) + 128) as usize];
            let o_q16 = SIGMOID_LUT_Q16[(i16::from(head_logits[base + 1]) + 128) as usize];
            eye_l_q16[i] = SIGMOID_LUT_Q16[(i16::from(head_logits[base + 2]) + 128) as usize];
            eye_r_q16[i] = SIGMOID_LUT_Q16[(i16::from(head_logits[base + 3]) + 128) as usize];
            mask.obstacle_ignore[i] = (o_q16 >> 8) as u8;
            let raw_s = (s_q16 >> 8) as u8;
            mask.subject_weight[i] = combine_subject_obstacle_q8(raw_s, mask.obstacle_ignore[i]);
        }

        // 4. Obstacle-excluded subject-masked average pooling -> U5a NEON GEMV -> L2 Q7 embed.
        let mut pooled = [0i8; MASK_HEAD_MAX_CHANNELS];
        let mut w_sum = 0u32;
        let mut acc_pool = [0i32; MASK_HEAD_MAX_CHANNELS];
        for i in 0..MASK_CELLS {
            let ew = i32::from(combine_subject_obstacle_q8(
                mask.subject_weight[i],
                mask.obstacle_ignore[i],
            ));
            if ew > 0 {
                w_sum += ew as u32;
                let row = &buf_a[i * c..(i + 1) * c];
                for ch in 0..c {
                    acc_pool[ch] += ew * i32::from(row[ch]);
                }
            }
        }
        if w_sum > 0 {
            let denom = w_sum as i32;
            let half = denom / 2;
            for ch in 0..c {
                let v = if acc_pool[ch] >= 0 {
                    (acc_pool[ch] + half) / denom
                } else {
                    (acc_pool[ch] - half) / denom
                };
                pooled[ch] = v.clamp(-127, 127) as i8;
            }
        }

        let ew_len = EMBED_DIM * c;
        for (d, &s) in w_stage[..ew_len]
            .iter_mut()
            .zip(self.raw[self.embed_w_off..self.embed_w_off + ew_len].iter())
        {
            *d = s as i8;
        }
        let mut emb_bias = [0i32; EMBED_DIM];
        for (k, slot) in emb_bias.iter_mut().enumerate() {
            *slot = rd_i32_fast(self.raw, self.embed_b_off + k * 4);
        }
        let mut emb_raw = [0i32; EMBED_DIM];
        u5a_moe_router_s8(
            &pooled[..c],
            &w_stage[..ew_len],
            &emb_bias,
            &mut emb_raw,
            MoeRouterCfg {
                d: c,
                k_exp: EMBED_DIM,
                prev_expert: 0,
                hyst_margin: 0,
            },
        )?;
        let embed_q7 = l2_normalize_to_q7(&emb_raw);

        // Populate spatial template stats from obstacle-excluded mask + learned `embed_q7`.
        let cells = summarize_cells16_means(&patch);
        let occluded_frac_q8 =
            prior.map_or(0, |tpl| flag_temporal_occluders(&cells, tpl, &mut mask));
        let mut template = build_template_from_mask(&patch, &cells, &mask);
        if embed_q7.iter().any(|&v| v != 0) {
            template.embed_q7 = embed_q7;
            template.valid = true;
        }

        let left_eye = decode_eye_heatmap(
            roi,
            &eye_l_q16,
            &mask.obstacle_ignore,
            EyeSide::Left,
            self.spec.eye_score_thr_q16,
        );
        let right_eye = decode_eye_heatmap(
            roi,
            &eye_r_q16,
            &mask.obstacle_ignore,
            EyeSide::Right,
            self.spec.eye_score_thr_q16,
        );

        *out = MaskEmbedOutput {
            tight_box: fit_tight_mask_box(&mask),
            mask,
            template,
            occluded_frac_q8,
            left_eye,
            right_eye,
        };
        Ok(BackendWork {
            active_macs: self.active_macs(),
            cycles_est: self.cycles_est(),
        })
    }
}

#[inline]
fn relu_sym_s8(buf: &mut [i8]) {
    for v in buf.iter_mut() {
        if *v < 0 {
            *v = 0;
        }
    }
}

fn zero_pad_16x16(src: &[i8], dst: &mut [i8], c: usize) {
    let pw = MASK_SIDE + 2;
    let row_b = MASK_SIDE * c;
    let pad_row_b = pw * c;
    dst[..pad_row_b].fill(0);
    for r in 0..MASK_SIDE {
        let doff = (r + 1) * pad_row_b;
        dst[doff..doff + c].fill(0);
        dst[doff + c..doff + c + row_b].copy_from_slice(&src[r * row_b..(r + 1) * row_b]);
        dst[doff + c + row_b..doff + pad_row_b].fill(0);
    }
    dst[(MASK_SIDE + 1) * pad_row_b..pw * pad_row_b].fill(0);
}

fn decode_eye_heatmap(
    roi: RectQ16,
    heat_q16: &[u16; MASK_CELLS],
    obstacle: &[u8; MASK_CELLS],
    side: EyeSide,
    thr_q16: u16,
) -> Option<EyeKeypoint> {
    let (c_lo, c_hi) = match side {
        EyeSide::Left => (1usize, MASK_SIDE / 2),
        EyeSide::Right => (MASK_SIDE / 2, MASK_SIDE - 1),
    };
    let mut best = (0u16, 0usize, 0usize);
    for r in 1..(MASK_SIDE - 1) {
        for c in c_lo..c_hi {
            let idx = r * MASK_SIDE + c;
            if obstacle[idx] >= 180 {
                continue;
            }
            let s = heat_q16[idx];
            if s >= thr_q16 && s > best.0 {
                best = (s, r, c);
            }
        }
    }
    if best.0 == 0 {
        return None;
    }
    let (_, br, bc) = best;
    let rw = u32::from(roi.width_q16());
    let rh = u32::from(roi.height_q16());
    let cx = (u32::from(roi.x0_q16) + (rw * (2 * bc as u32 + 1)) / (2 * MASK_SIDE as u32))
        .min(Q16_ONE) as u16;
    let cy = (u32::from(roi.y0_q16) + (rh * (2 * br as u32 + 1)) / (2 * MASK_SIDE as u32))
        .min(Q16_ONE) as u16;
    let ew = ((rw * 22) / 100).max(2) as i32;
    let eh = ((rh * 14) / 100).max(2) as i32;
    let bbox = RectQ16::from_center_size_clamped(i32::from(cx), i32::from(cy), ew, eh, 2);
    Some(EyeKeypoint {
        side,
        center: PointQ16::new(cx, cy),
        bbox,
        score_q16: best.0,
    })
}

// ============================================================================
// Zero-blob deterministic classical dual-mask, obstacle, eye & re-ID backend
// ============================================================================

struct RoiPatch32 {
    y: [i8; MASK_HEAD_ROI_SIDE * MASK_HEAD_ROI_SIDE],
    cb: [i8; MASK_HEAD_ROI_SIDE * MASK_HEAD_ROI_SIDE],
    cr: [i8; MASK_HEAD_ROI_SIDE * MASK_HEAD_ROI_SIDE],
    grad: [u8; MASK_HEAD_ROI_SIDE * MASK_HEAD_ROI_SIDE],
    orient: [u8; MASK_HEAD_ROI_SIDE * MASK_HEAD_ROI_SIDE],
}

#[derive(Clone, Copy)]
struct CellStats16 {
    y: [i8; MASK_CELLS],
    cb: [i8; MASK_CELLS],
    cr: [i8; MASK_CELLS],
    grad: [u8; MASK_CELLS],
    ridge_h: [u8; MASK_CELLS], // horizontal 2nd-deriv -> vertical bar
    ridge_v: [u8; MASK_CELLS], // vertical 2nd-deriv -> horizontal bar
    ridge_d: [u8; MASK_CELLS], // diagonal 2nd-deriv -> diagonal wire/branch/rim
    specular: [u8; MASK_CELLS],
}

fn extract_roi_patch32(frame: &FrameView<'_>, roi: RectQ16) -> RoiPatch32 {
    const N: usize = MASK_HEAD_ROI_SIDE; // 32 (2*N = 64 = 2^6; q_den = 2^22 -> pure bit-shift!)
    let mut p = RoiPatch32 {
        y: [0; N * N],
        cb: [0; N * N],
        cr: [0; N * N],
        grad: [0; N * N],
        orient: [0; N * N],
    };
    let rx0_64 = u64::from(roi.x0_q16) << 6;
    let ry0_64 = u64::from(roi.y0_q16) << 6;
    let rw = u64::from(roi.width_q16().max(1));
    let rh = u64::from(roi.height_q16().max(1));
    let fw = frame.width() as u64;
    let fh = frame.height() as u64;
    let max_x = frame.width() - 1;
    let max_y = frame.height() - 1;

    let mut xs = [0usize; N];
    for (u, slot) in xs.iter_mut().enumerate() {
        let xq = rx0_64 + rw * (2 * u as u64 + 1);
        *slot = (((xq * fw) >> 22) as usize).min(max_x);
    }
    let data = frame.data();
    let stride = frame.stride_bytes();
    match frame.format() {
        super::types::PixelFormat::RgbU8 => {
            for v in 0..N {
                let sy = ((((ry0_64 + rh * (2 * v as u64 + 1)) * fh) >> 22) as usize).min(max_y);
                let src = &data[sy * stride..];
                let row = v * N;
                for (u, &sx) in xs.iter().enumerate() {
                    let o = sx * 3;
                    let yuv =
                        crate::preprocess::rgb_pixel_to_ycbcr_i8(src[o], src[o + 1], src[o + 2]);
                    p.y[row + u] = yuv[0];
                    p.cb[row + u] = yuv[1];
                    p.cr[row + u] = yuv[2];
                }
            }
        }
        super::types::PixelFormat::LumaU8 => {
            for v in 0..N {
                let sy = ((((ry0_64 + rh * (2 * v as u64 + 1)) * fh) >> 22) as usize).min(max_y);
                let src = &data[sy * stride..];
                let row = v * N;
                for (u, &sx) in xs.iter().enumerate() {
                    p.y[row + u] = src[sx].wrapping_sub(128) as i8;
                }
            }
        }
        super::types::PixelFormat::YCbCrU8 => {
            for v in 0..N {
                let sy = ((((ry0_64 + rh * (2 * v as u64 + 1)) * fh) >> 22) as usize).min(max_y);
                let src = &data[sy * stride..];
                let row = v * N;
                for (u, &sx) in xs.iter().enumerate() {
                    let o = sx * 3;
                    p.y[row + u] = src[o].wrapping_sub(128) as i8;
                    p.cb[row + u] = src[o + 1].wrapping_sub(128) as i8;
                    p.cr[row + u] = src[o + 2].wrapping_sub(128) as i8;
                }
            }
        }
    }

    // Fast 32-bit central-difference gradient + 4-bin orientation (`0°, 90°, 45°, 135°`).
    for v in 0..N {
        let r_cur = v * N;
        let r_up = v.saturating_sub(1) * N;
        let r_dn = (v + 1).min(N - 1) * N;
        for u in 0..N {
            let um = u.saturating_sub(1);
            let up = (u + 1).min(N - 1);
            let ax = (i32::from(p.y[r_cur + up]) - i32::from(p.y[r_cur + um])).abs();
            let ay = (i32::from(p.y[r_dn + u]) - i32::from(p.y[r_up + u])).abs();
            let mag = (ax + ay).min(255) as u8;
            p.grad[r_cur + u] = mag;
            if mag >= 8 {
                let ad1 =
                    ((i32::from(p.y[r_dn + up]) - i32::from(p.y[r_up + um])).abs() * 181) >> 8;
                let ad2 =
                    ((i32::from(p.y[r_dn + um]) - i32::from(p.y[r_up + up])).abs() * 181) >> 8;
                let mut best_v = ax;
                let mut best_k = 0u8;
                if ay > best_v {
                    best_v = ay;
                    best_k = 1;
                }
                if ad1 > best_v {
                    best_v = ad1;
                    best_k = 2;
                }
                if ad2 > best_v {
                    best_k = 3;
                }
                p.orient[r_cur + u] = best_k;
            }
        }
    }
    p
}

/// Fast 1D luma-only symmetric bipolar ridge check (4 integer ops on non-ridge pixels;
/// catches 1–2 sub-pixel thin wires, fences, and eyeglass rims).
#[inline]
fn luma_ridge_q8(c: i32, l: i32, r: i32) -> u8 {
    let dl = c - l;
    let dr = c - r;
    if (dl ^ dr) >= 0 {
        let prom = dl.abs().min(dr.abs());
        if prom >= 20 {
            let flank = (l - r).abs();
            if flank * 3 <= prom * 2 + 18 {
                return (((prom - (flank >> 2)) * 11) >> 2).clamp(0, 255) as u8;
            }
        }
    }
    0
}

/// Full YCbCr symmetric bipolar 1D ridge check on `16×16` cells (also catches iso-luminant
/// colored bars/frames).
#[inline]
fn bipolar_ridge_q8(c: [i8; 3], l: [i8; 3], r: [i8; 3]) -> u8 {
    let dl = i32::from(c[0]) - i32::from(l[0]);
    let dr = i32::from(c[0]) - i32::from(r[0]);
    let luma_ridge = if (dl ^ dr) >= 0 {
        let prom = dl.abs().min(dr.abs());
        if prom >= 20 {
            let flank = (i32::from(l[0]) - i32::from(r[0])).abs()
                + (((i32::from(l[1]) - i32::from(r[1])).abs()
                    + (i32::from(l[2]) - i32::from(r[2])).abs())
                    >> 1);
            if flank * 3 <= prom * 2 + 18 {
                (((prom - (flank >> 2)) * 11) >> 2).clamp(0, 255) as u8
            } else {
                0
            }
        } else {
            0
        }
    } else {
        0
    };

    let dcb_l = i32::from(c[1]) - i32::from(l[1]);
    let dcb_r = i32::from(c[1]) - i32::from(r[1]);
    let dcr_l = i32::from(c[2]) - i32::from(l[2]);
    let dcr_r = i32::from(c[2]) - i32::from(r[2]);
    let c_prom_b = if (dcb_l ^ dcb_r) >= 0 {
        dcb_l.abs().min(dcb_r.abs())
    } else {
        0
    };
    let c_prom_r = if (dcr_l ^ dcr_r) >= 0 {
        dcr_l.abs().min(dcr_r.abs())
    } else {
        0
    };
    let c_prom = c_prom_b + c_prom_r;
    if c_prom >= 26 {
        let c_flank =
            (i32::from(l[1]) - i32::from(r[1])).abs() + (i32::from(l[2]) - i32::from(r[2])).abs();
        if c_flank * 2 <= c_prom + 12 {
            let cr = (((c_prom - (c_flank >> 2)) * 5) >> 1).clamp(0, 255) as u8;
            return luma_ridge.max(cr);
        }
    }
    luma_ridge
}

/// Fast `16×16` cell mean summary (no ridge pass; used by [`MaskEmbedHead`] post-processing).
fn summarize_cells16_means(p: &RoiPatch32) -> CellStats16 {
    const N: usize = MASK_HEAD_ROI_SIDE;
    let mut cs = CellStats16 {
        y: [0; MASK_CELLS],
        cb: [0; MASK_CELLS],
        cr: [0; MASK_CELLS],
        grad: [0; MASK_CELLS],
        ridge_h: [0; MASK_CELLS],
        ridge_v: [0; MASK_CELLS],
        ridge_d: [0; MASK_CELLS],
        specular: [0; MASK_CELLS],
    };
    for mr in 0..MASK_SIDE {
        let r0 = (mr * 2) * N;
        let r1 = r0 + N;
        for mc in 0..MASK_SIDE {
            let u0 = mc * 2;
            let i00 = r0 + u0;
            let i01 = i00 + 1;
            let i10 = r1 + u0;
            let i11 = i10 + 1;
            let idx = mr * MASK_SIDE + mc;
            cs.y[idx] = ((i32::from(p.y[i00])
                + i32::from(p.y[i01])
                + i32::from(p.y[i10])
                + i32::from(p.y[i11])
                + 2)
                >> 2) as i8;
            cs.cb[idx] = ((i32::from(p.cb[i00])
                + i32::from(p.cb[i01])
                + i32::from(p.cb[i10])
                + i32::from(p.cb[i11])
                + 2)
                >> 2) as i8;
            cs.cr[idx] = ((i32::from(p.cr[i00])
                + i32::from(p.cr[i01])
                + i32::from(p.cr[i10])
                + i32::from(p.cr[i11])
                + 2)
                >> 2) as i8;
            cs.grad[idx] = ((u32::from(p.grad[i00])
                + u32::from(p.grad[i01])
                + u32::from(p.grad[i10])
                + u32::from(p.grad[i11])
                + 2)
                >> 2) as u8;
        }
    }
    cs
}

/// Two-scale `16×16` cell + thin-ridge summary: sub-cell (`32×32`, `d=1,2`) fine luma ridges
/// (gated by local gradient so flat cells execute zero ridge checks) fused with `16×16`
/// (`d=1,2`) full YCbCr ridges (~7× fewer Cortex-A7 cycles than exhaustive 32×32 multi-scale).
fn summarize_cells16(p: &RoiPatch32) -> CellStats16 {
    const N: usize = MASK_HEAD_ROI_SIDE;
    let mut cs = summarize_cells16_means(p);

    // 1. Fine 32x32 sub-cell luma ridge (only on cells touching an edge).
    for mr in 0..MASK_SIDE {
        for mc in 0..MASK_SIDE {
            let idx = mr * MASK_SIDE + mc;
            let mut rh = 0u8;
            let mut rv = 0u8;
            let mut sp = 0u8;
            let mut any_edge = cs.grad[idx] >= 12;
            if !any_edge {
                let r0 = (mr * 2) * N + mc * 2;
                any_edge = p.y[r0] >= 110 || p.y[r0 + 1] >= 110;
            }
            if any_edge {
                for dr in 0..2usize {
                    let v = mr * 2 + dr;
                    let row = v * N;
                    let vm1 = v.saturating_sub(1) * N;
                    let vp1 = (v + 1).min(N - 1) * N;
                    let vm2 = v.saturating_sub(2) * N;
                    let vp2 = (v + 2).min(N - 1) * N;
                    let vm3 = v.saturating_sub(3) * N;
                    let vp3 = (v + 3).min(N - 1) * N;
                    for dc in 0..2usize {
                        let u = mc * 2 + dc;
                        let pi = row + u;
                        let cy = i32::from(p.y[pi]);
                        if cy >= 110
                            && p.cb[pi].unsigned_abs() <= 14
                            && p.cr[pi].unsigned_abs() <= 14
                        {
                            sp = 200;
                        }
                        if p.grad[pi] < 16 && cy.abs() < 32 {
                            continue;
                        }
                        let rh1 = luma_ridge_q8(
                            cy,
                            i32::from(p.y[row + u.saturating_sub(1)]),
                            i32::from(p.y[row + (u + 1).min(N - 1)]),
                        );
                        let rh2 = luma_ridge_q8(
                            cy,
                            i32::from(p.y[row + u.saturating_sub(2)]),
                            i32::from(p.y[row + (u + 2).min(N - 1)]),
                        );
                        let rh3 = if rh1.max(rh2) < 180 {
                            luma_ridge_q8(
                                cy,
                                i32::from(p.y[row + u.saturating_sub(3)]),
                                i32::from(p.y[row + (u + 3).min(N - 1)]),
                            )
                        } else {
                            0
                        };
                        rh = rh.max(rh1).max(rh2).max(rh3);

                        let rv1 =
                            luma_ridge_q8(cy, i32::from(p.y[vm1 + u]), i32::from(p.y[vp1 + u]));
                        let rv2 =
                            luma_ridge_q8(cy, i32::from(p.y[vm2 + u]), i32::from(p.y[vp2 + u]));
                        let rv3 = if rv1.max(rv2) < 180 {
                            luma_ridge_q8(cy, i32::from(p.y[vm3 + u]), i32::from(p.y[vp3 + u]))
                        } else {
                            0
                        };
                        rv = rv.max(rv1).max(rv2).max(rv3);
                    }
                }
            }
            cs.ridge_h[idx] = rh;
            cs.ridge_v[idx] = rv;
            cs.specular[idx] = sp;
        }
    }

    // 2. Coarse 16x16 `d=1` YCbCr ridge (catches iso-luminant colored frames & diagonals without
    // aliasing across 4-cell gaps between periodic fence bars; skips flat uniform cells).
    let cell = |i: usize| -> [i8; 3] { [cs.y[i], cs.cb[i], cs.cr[i]] };
    for r in 0..MASK_SIDE {
        let rm1 = r.saturating_sub(1) * MASK_SIDE;
        let rp1 = (r + 1).min(MASK_SIDE - 1) * MASK_SIDE;
        let row = r * MASK_SIDE;
        for c in 0..MASK_SIDE {
            let idx = row + c;
            let cm1 = c.saturating_sub(1);
            let cp1 = (c + 1).min(MASK_SIDE - 1);
            let cur = cell(idx);
            let l = cell(row + cm1);
            if cs.grad[idx] < 12
                && cur[1].abs_diff(l[1]) < 10
                && cur[2].abs_diff(l[2]) < 10
                && cur[1].abs_diff(cs.cb[rm1 + c]) < 10
                && cur[2].abs_diff(cs.cr[rm1 + c]) < 10
            {
                continue;
            }
            cs.ridge_h[idx] = cs.ridge_h[idx].max(bipolar_ridge_q8(cur, l, cell(row + cp1)));
            cs.ridge_v[idx] =
                cs.ridge_v[idx].max(bipolar_ridge_q8(cur, cell(rm1 + c), cell(rp1 + c)));
            cs.ridge_d[idx] = bipolar_ridge_q8(cur, cell(rm1 + cm1), cell(rp1 + cp1))
                .max(bipolar_ridge_q8(cur, cell(rm1 + cp1), cell(rp1 + cm1)));
        }
    }
    cs
}

/// Computes thin foreground clutter ignore weights (`0..=255`) for periodic bars/fences,
/// thin branches/wires, and eyeglass rims while preserving compact 2D eye pupils and
/// coherent subject interiors.
fn detect_thin_obstacles(cs: &CellStats16, kind: TargetKind) -> [u8; MASK_CELLS] {
    let mut out = [0u8; MASK_CELLS];

    // Detect periodic vertical or horizontal bar columns/rows (fences, railings, blinds, cages).
    let mut vbar_col = [false; MASK_SIDE];
    let mut hbar_row = [false; MASK_SIDE];
    let mut vbar_count = 0usize;
    let mut hbar_count = 0usize;
    let mut prev_v = false;
    for (c, slot) in vbar_col.iter_mut().enumerate() {
        let hits = (0..MASK_SIDE)
            .filter(|&r| cs.ridge_h[r * MASK_SIDE + c] >= 72)
            .count();
        if hits >= 8 {
            *slot = true;
            if !prev_v {
                vbar_count += 1;
            }
        }
        prev_v = *slot;
    }
    let mut prev_h = false;
    for (r, slot) in hbar_row.iter_mut().enumerate() {
        let hits = (0..MASK_SIDE)
            .filter(|&c| cs.ridge_v[r * MASK_SIDE + c] >= 72)
            .count();
        if hits >= 8 {
            *slot = true;
            if !prev_h {
                hbar_count += 1;
            }
        }
        prev_h = *slot;
    }
    let periodic_v = vbar_count >= 2;
    let periodic_h = hbar_count >= 2;
    let eye_or_face = matches!(
        kind,
        TargetKind::Eye(_) | TargetKind::Face | TargetKind::Head
    );

    for (r, &is_hbar) in hbar_row.iter().enumerate() {
        for (c, &is_vbar) in vbar_col.iter().enumerate() {
            let idx = r * MASK_SIDE + c;
            let mut score = 0u32;

            // Vertical bar / vertical frame edge: tangent support along column `c`.
            let rh = u32::from(cs.ridge_h[idx]);
            if rh >= 52 {
                let r0 = r.saturating_sub(3);
                let r1 = (r + 3).min(MASK_SIDE - 1);
                let sup = (r0..=r1)
                    .filter(|&rr| cs.ridge_h[rr * MASK_SIDE + c] >= 52)
                    .count();
                // Compact 2D pupil blob is simultaneously a short ridge in BOTH H and V;
                // an elongated 1D bar/rim has high tangent support and low orthogonal ridge.
                let compact_blob = sup <= 2 && cs.ridge_v[idx] >= 52;
                let s = if is_vbar && periodic_v {
                    (rh * 3 / 2 + 48).max(205)
                } else if is_vbar || sup >= 5 {
                    rh * 11 / 8 + 28
                } else if sup >= 3 && (!compact_blob) {
                    if eye_or_face {
                        rh * 5 / 4 + 20 // eyeglass vertical rim / nose bridge
                    } else {
                        rh * 9 / 8
                    }
                } else if compact_blob {
                    0
                } else {
                    rh / 4
                };
                score = score.max(s);
            }

            // Horizontal bar / branch / eyeglass top & bottom rim: tangent support along row `r`.
            let rv = u32::from(cs.ridge_v[idx]);
            if rv >= 52 {
                let c0 = c.saturating_sub(3);
                let c1 = (c + 3).min(MASK_SIDE - 1);
                let sup = (c0..=c1)
                    .filter(|&cc| cs.ridge_v[r * MASK_SIDE + cc] >= 52)
                    .count();
                let compact_blob = sup <= 2 && cs.ridge_h[idx] >= 52;
                let s = if is_hbar && periodic_h {
                    (rv * 3 / 2 + 48).max(205)
                } else if is_hbar || sup >= 5 {
                    rv * 11 / 8 + 28
                } else if sup >= 3 && !compact_blob {
                    if eye_or_face {
                        rv * 5 / 4 + 20 // eyeglass horizontal rim / bridge
                    } else {
                        rv * 9 / 8
                    }
                } else if compact_blob {
                    0
                } else {
                    rv / 4
                };
                score = score.max(s);
            }

            // Diagonal wire / chain-link / branch / curved glasses rim.
            let rd = u32::from(cs.ridge_d[idx]);
            if rd >= 64 && cs.ridge_h[idx] < 52 && cs.ridge_v[idx] < 52 {
                let mut dsup1 = 0usize;
                let mut dsup2 = 0usize;
                for k in -2i32..=2 {
                    let rr = r as i32 + k;
                    let c1 = c as i32 + k;
                    let c2 = c as i32 - k;
                    if (0..MASK_SIDE as i32).contains(&rr)
                        && (0..MASK_SIDE as i32).contains(&c1)
                        && cs.ridge_d[rr as usize * MASK_SIDE + c1 as usize] >= 60
                    {
                        dsup1 += 1;
                    }
                    if (0..MASK_SIDE as i32).contains(&rr)
                        && (0..MASK_SIDE as i32).contains(&c2)
                        && cs.ridge_d[rr as usize * MASK_SIDE + c2 as usize] >= 60
                    {
                        dsup2 += 1;
                    }
                }
                if dsup1.max(dsup2) >= 4 {
                    score = score.max(rd * 5 / 4 + 16);
                }
            }

            // Narrow specular highlight on glasses frame/lens (only if isolated/thin, not bright face).
            if eye_or_face && cs.specular[idx] > 0 && (rh >= 44 || rv >= 44 || rd >= 44) {
                score = score.max(u32::from(cs.specular[idx]));
            }

            out[idx] = score.min(255) as u8;
        }
    }
    out
}

/// Estimates robust interior `(mean_ycbcr, mad_ycbcr)` while excluding thin-obstacle cells
/// so fences/bars/glasses never hijack the subject color model.
fn estimate_interior_appearance(
    cs: &CellStats16,
    thin_obs: &[u8; MASK_CELLS],
    prior: Option<&AppearanceTemplate>,
) -> ([i8; 3], [u8; 3]) {
    // 32-bit exact: max `wsum <= 100 * 255 * 26 = 663,000`; `|wy| <= 8.49e7 << i32::MAX`.
    let mut wy = 0i32;
    let mut wcb = 0i32;
    let mut wcr = 0i32;
    let mut wsum = 0i32;

    for r in 3..13usize {
        let dy = (2 * r as i32 - 15).abs();
        for c in 3..13usize {
            let dx = (2 * c as i32 - 15).abs();
            let idx = r * MASK_SIDE + c;
            let clean = 255 - i32::from(thin_obs[idx]);
            if clean < 64 {
                continue;
            }
            let spatial = (26 - dx - dy).max(4);
            let mut w = clean * spatial;
            if let Some(tpl) = prior {
                if tpl.valid && ycbcr_dist([cs.y[idx], cs.cb[idx], cs.cr[idx]], tpl.mean_ycbcr) > 95
                {
                    w >>= 3;
                }
            }
            wy += w * i32::from(cs.y[idx]);
            wcb += w * i32::from(cs.cb[idx]);
            wcr += w * i32::from(cs.cr[idx]);
            wsum += w;
        }
    }

    if wsum == 0 {
        if let Some(tpl) = prior {
            if tpl.valid {
                return (tpl.mean_ycbcr, tpl.mad_ycbcr);
            }
        }
        let mid = 8 * MASK_SIDE + 8;
        return ([cs.y[mid], cs.cb[mid], cs.cr[mid]], [16, 12, 12]);
    }

    let mean = [
        (wy / wsum).clamp(-128, 127) as i8,
        (wcb / wsum).clamp(-128, 127) as i8,
        (wcr / wsum).clamp(-128, 127) as i8,
    ];

    let mut dy_s = 0u32;
    let mut dcb_s = 0u32;
    let mut dcr_s = 0u32;
    let mut d_w = 0u32;
    for r in 3..13usize {
        for c in 3..13usize {
            let idx = r * MASK_SIDE + c;
            let clean = 255u32 - u32::from(thin_obs[idx]);
            if clean < 96 {
                continue;
            }
            dy_s += clean * u32::from(cs.y[idx].abs_diff(mean[0]));
            dcb_s += clean * u32::from(cs.cb[idx].abs_diff(mean[1]));
            dcr_s += clean * u32::from(cs.cr[idx].abs_diff(mean[2]));
            d_w += clean;
        }
    }
    let mad = match (
        dy_s.checked_div(d_w),
        dcb_s.checked_div(d_w),
        dcr_s.checked_div(d_w),
    ) {
        (Some(my), Some(mcb), Some(mcr)) => [
            my.clamp(6, 96) as u8,
            mcb.clamp(5, 96) as u8,
            mcr.clamp(5, 96) as u8,
        ],
        _ => [16, 12, 12],
    };
    (mean, mad)
}

/// Weighted L1 YCbCr perceptual distance (chroma weighted 1.5x to resist mild shadows).
#[inline]
pub(crate) fn ycbcr_dist(a: [i8; 3], b: [i8; 3]) -> u32 {
    let dy = u32::from(a[0].abs_diff(b[0]));
    let dcb = u32::from(a[1].abs_diff(b[1]));
    let dcr = u32::from(a[2].abs_diff(b[2]));
    dy + ((dcb + dcr) * 3) / 2
}

/// Flags cells that abruptly diverge from the locked prior template (passing pole/passerby)
/// into `mask.obstacle_ignore` and returns the occluded core-cell fraction (`Q8 0..=255`).
fn flag_temporal_occluders(
    cs: &CellStats16,
    tpl: &AppearanceTemplate,
    mask: &mut SubjectMaskGrid,
) -> u8 {
    if !tpl.valid {
        return 0;
    }
    let global_tol = u32::from(tpl.mad_ycbcr[0]) * 2
        + (u32::from(tpl.mad_ycbcr[1]) + u32::from(tpl.mad_ycbcr[2])) * 2
        + 42;
    let patch_tol = global_tol * 4 / 5 + 14;

    let mut core_occ = 0u32;
    let mut core_tot = 0u32;

    for r in 0..MASK_SIDE {
        for c in 0..MASK_SIDE {
            let idx = r * MASK_SIDE + c;
            let pr = r / 4;
            let pc = c / 4;
            let pidx = pr * 4 + pc;
            let pw = tpl.cell_weight_q8[pidx];
            let pix = [cs.y[idx], cs.cb[idx], cs.cr[idx]];
            let d_patch = ycbcr_dist(pix, tpl.cell_ycbcr[pidx]);
            let d_mean = ycbcr_dist(pix, tpl.mean_ycbcr);

            let is_core = (3..13).contains(&r) && (3..13).contains(&c);
            if is_core && pw >= 64 {
                core_tot += u32::from(pw);
                if d_patch > patch_tol && d_mean > global_tol {
                    let excess = (d_patch - patch_tol).min(128);
                    let intruder_q8 = (144 + excess).min(255) as u8;
                    mask.obstacle_ignore[idx] = mask.obstacle_ignore[idx].max(intruder_q8);
                    mask.subject_weight[idx] =
                        combine_subject_obstacle_q8(mask.subject_weight[idx], intruder_q8);
                    core_occ += u32::from(pw);
                }
            } else if pw >= 96 && d_patch > patch_tol + 24 && d_mean > global_tol + 24 {
                let intruder_q8 = (128 + (d_patch - patch_tol).min(110)) as u8;
                mask.obstacle_ignore[idx] = mask.obstacle_ignore[idx].max(intruder_q8);
                mask.subject_weight[idx] =
                    combine_subject_obstacle_q8(mask.subject_weight[idx], intruder_q8);
            }
        }
    }

    (core_occ * 255 + core_tot / 2)
        .checked_div(core_tot)
        .map_or(0, |q| q.min(255) as u8)
}

/// Builds the dual `16×16` subject + obstacle mask classically from `cells`.
fn build_classical_dual_mask(
    roi: RectQ16,
    cs: &CellStats16,
    kind: TargetKind,
    prior: Option<&AppearanceTemplate>,
) -> (SubjectMaskGrid, u8) {
    let mut obstacle = detect_thin_obstacles(cs, kind);
    let (mean, mad) = estimate_interior_appearance(cs, &obstacle, prior);
    let scale = (u32::from(mad[0]) * 2 + (u32::from(mad[1]) + u32::from(mad[2])) * 3 + 36).max(36);

    let mut raw_subj = [0u8; MASK_CELLS];
    for r in 0..MASK_SIDE {
        // Normalized centered coords in `[-15, +15]`.
        let ny = 2 * (r as i32) - 15;
        for c in 0..MASK_SIDE {
            let nx = 2 * (c as i32) - 15;
            let idx = r * MASK_SIDE + c;
            let d = ycbcr_dist([cs.y[idx], cs.cb[idx], cs.cr[idx]], mean);

            // Color-luminance affinity in `0..=255`.
            let color_aff: u32 = if d <= scale / 2 {
                255
            } else if d >= scale * 3 {
                0
            } else {
                let rem = scale * 3 - d;
                let span = scale * 3 - scale / 2;
                (rem * 255) / span.max(1)
            };

            // Class-appropriate soft spatial envelope (elliptical for Eye/Face/Head,
            // vertical torso for Person, broad connected plateau for GenericTap).
            let r2 = match kind {
                TargetKind::Eye(_) | TargetKind::Face | TargetKind::Head => {
                    (nx * nx * 11 + ny * ny * 9) / 10
                }
                TargetKind::Person => (nx * nx * 13 + ny * ny * 7) / 10,
                TargetKind::GenericTap => (nx * nx + ny * ny) * 4 / 5,
            };
            let spatial_q8: u32 = if r2 <= 160 {
                255
            } else if r2 >= 520 {
                48
            } else {
                255 - ((r2 - 160) as u32 * 207) / 360
            };

            let s = ((color_aff * spatial_q8 + 127) / 255).min(255);
            raw_subj[idx] = s as u8;

            // High-contrast background border bleed near ROI margins (windows, bright sky,
            // busy background edges intruding into a rectangular AF box).
            let on_border = !(2..14).contains(&r) || !(2..14).contains(&c);
            if on_border && color_aff <= 72 {
                let bleed = if cs.grad[idx] >= 28 || d >= scale * 2 {
                    (160 + (72 - color_aff) * 4 / 3).min(250)
                } else {
                    (112 + (72 - color_aff)).min(210)
                };
                obstacle[idx] = obstacle[idx].max(bleed as u8);
            }
        }
    }

    // Two-pass edge-stopping connectivity from interior core (prevents disconnected
    // outer-corner islands while bridging seamlessly across 1-2 cell thin foreground bars).
    let mut reach = [0u8; MASK_CELLS];
    for r in 4..12usize {
        for c in 4..12usize {
            let idx = r * MASK_SIDE + c;
            if obstacle[idx] < 160 {
                reach[idx] = raw_subj[idx];
            }
        }
    }
    for _ in 0..2 {
        for r in 0..MASK_SIDE {
            for c in 0..MASK_SIDE {
                let idx = r * MASK_SIDE + c;
                let mut best_nb = reach[idx];
                if r > 0 {
                    best_nb = best_nb.max(reach[(r - 1) * MASK_SIDE + c]);
                }
                if c > 0 {
                    best_nb = best_nb.max(reach[r * MASK_SIDE + c - 1]);
                }
                if r >= 2 && obstacle[(r - 1) * MASK_SIDE + c] >= 160 {
                    best_nb = best_nb.max(reach[(r - 2) * MASK_SIDE + c]);
                }
                if c >= 2 && obstacle[r * MASK_SIDE + c - 1] >= 160 {
                    best_nb = best_nb.max(reach[r * MASK_SIDE + c - 2]);
                }
                let propagated = best_nb.saturating_sub(8).min(raw_subj[idx]);
                if propagated > reach[idx] {
                    reach[idx] = propagated;
                }
            }
        }
        for r in (0..MASK_SIDE).rev() {
            for c in (0..MASK_SIDE).rev() {
                let idx = r * MASK_SIDE + c;
                let mut best_nb = reach[idx];
                if r + 1 < MASK_SIDE {
                    best_nb = best_nb.max(reach[(r + 1) * MASK_SIDE + c]);
                }
                if c + 1 < MASK_SIDE {
                    best_nb = best_nb.max(reach[r * MASK_SIDE + c + 1]);
                }
                if r + 2 < MASK_SIDE && obstacle[(r + 1) * MASK_SIDE + c] >= 160 {
                    best_nb = best_nb.max(reach[(r + 2) * MASK_SIDE + c]);
                }
                if c + 2 < MASK_SIDE && obstacle[r * MASK_SIDE + c + 1] >= 160 {
                    best_nb = best_nb.max(reach[r * MASK_SIDE + c + 2]);
                }
                let propagated = best_nb.saturating_sub(8).min(raw_subj[idx]);
                if propagated > reach[idx] {
                    reach[idx] = propagated;
                }
            }
        }
    }

    // Ensure every high-obstacle cell receives strictly attenuated `subject_weight`.
    let mut subject_weight = [0u8; MASK_CELLS];
    for i in 0..MASK_CELLS {
        let base = if reach[i] > 0 {
            reach[i]
        } else {
            raw_subj[i] / 4
        };
        subject_weight[i] = combine_subject_obstacle_q8(base, obstacle[i]);
    }

    let mut mask = SubjectMaskGrid {
        roi,
        subject_weight,
        obstacle_ignore: obstacle,
    };
    let occ_q8 = prior.map_or(0, |tpl| flag_temporal_occluders(cs, tpl, &mut mask));
    (mask, occ_q8)
}

/// Builds a compact zero-heap [`AppearanceTemplate`] and `32`-D L2-normalized signed-`Q7`
/// embedding strictly from obstacle-rejected subject pixels.
fn build_template_from_mask(
    patch: &RoiPatch32,
    cs: &CellStats16,
    mask: &SubjectMaskGrid,
) -> AppearanceTemplate {
    // 32-bit exact: max `tot_w <= 256 * 255 = 65,280`; `|tot_y| <= 8.36e6 << i32::MAX`.
    let mut cell_ycbcr = [[0i8; 3]; 16];
    let mut cell_weight_q8 = [0u8; 16];
    let mut tot_y = 0i32;
    let mut tot_cb = 0i32;
    let mut tot_cr = 0i32;
    let mut tot_w = 0i32;
    let mut bg_y = 0i32;
    let mut bg_cb = 0i32;
    let mut bg_cr = 0i32;
    let mut bg_w = 0i32;

    // 4x4 pooled obstacle-rejected spatial patches.
    for pr in 0..4usize {
        for pc in 0..4usize {
            let mut sy = 0i32;
            let mut scb = 0i32;
            let mut scr = 0i32;
            let mut sw = 0i32;
            for dr in 0..4usize {
                for dc in 0..4usize {
                    let idx = (pr * 4 + dr) * MASK_SIDE + (pc * 4 + dc);
                    let ew = i32::from(combine_subject_obstacle_q8(
                        mask.subject_weight[idx],
                        mask.obstacle_ignore[idx],
                    ));
                    sy += ew * i32::from(cs.y[idx]);
                    scb += ew * i32::from(cs.cb[idx]);
                    scr += ew * i32::from(cs.cr[idx]);
                    sw += ew;
                    if mask.subject_weight[idx] < 64 && mask.obstacle_ignore[idx] < 200 {
                        let bw = 255 - i32::from(mask.subject_weight[idx]);
                        bg_y += bw * i32::from(cs.y[idx]);
                        bg_cb += bw * i32::from(cs.cb[idx]);
                        bg_cr += bw * i32::from(cs.cr[idx]);
                        bg_w += bw;
                    }
                }
            }
            let pidx = pr * 4 + pc;
            if sw > 0 {
                cell_ycbcr[pidx] = [
                    (sy / sw).clamp(-128, 127) as i8,
                    (scb / sw).clamp(-128, 127) as i8,
                    (scr / sw).clamp(-128, 127) as i8,
                ];
                cell_weight_q8[pidx] = (sw >> 4).min(255) as u8;
                tot_y += sy;
                tot_cb += scb;
                tot_cr += scr;
                tot_w += sw;
            }
        }
    }

    // Fallback when heavily occluded: still compute raw embedding of the visible content so
    // cosine similarity against the locked template genuinely reflects the mismatch!
    let valid = tot_w >= 256;
    let mean_ycbcr = if tot_w > 0 {
        [
            (tot_y / tot_w).clamp(-128, 127) as i8,
            (tot_cb / tot_w).clamp(-128, 127) as i8,
            (tot_cr / tot_w).clamp(-128, 127) as i8,
        ]
    } else {
        let sy: i32 = cs.y.iter().map(|&v| i32::from(v)).sum();
        let scb: i32 = cs.cb.iter().map(|&v| i32::from(v)).sum();
        let scr: i32 = cs.cr.iter().map(|&v| i32::from(v)).sum();
        [
            (sy / MASK_CELLS as i32) as i8,
            (scb / MASK_CELLS as i32) as i8,
            (scr / MASK_CELLS as i32) as i8,
        ]
    };

    let mut mad_acc = [0u32; 3];
    if tot_w > 0 {
        for i in 0..MASK_CELLS {
            let ew = u32::from(combine_subject_obstacle_q8(
                mask.subject_weight[i],
                mask.obstacle_ignore[i],
            ));
            mad_acc[0] += ew * u32::from(cs.y[i].abs_diff(mean_ycbcr[0]));
            mad_acc[1] += ew * u32::from(cs.cb[i].abs_diff(mean_ycbcr[1]));
            mad_acc[2] += ew * u32::from(cs.cr[i].abs_diff(mean_ycbcr[2]));
        }
    }
    let mad_ycbcr = if tot_w > 0 {
        let tw = tot_w as u32;
        [
            (mad_acc[0] / tw).clamp(6, 96) as u8,
            (mad_acc[1] / tw).clamp(5, 96) as u8,
            (mad_acc[2] / tw).clamp(5, 96) as u8,
        ]
    } else {
        [16, 12, 12]
    };

    // 4-bin oriented gradient histogram gated by clean effective subject weight
    // (`1024 * 255 * 255 = 6.66e7 << u32::MAX`; `osum * 255` shifted by `>> 4` fits in `u32`).
    let mut ohist = [0u32; 4];
    for v in 0..MASK_HEAD_ROI_SIDE {
        let mr = v >> 1;
        for u in 0..MASK_HEAD_ROI_SIDE {
            let mc = u >> 1;
            let idx = mr * MASK_SIDE + mc;
            let pidx = v * MASK_HEAD_ROI_SIDE + u;
            let g = patch.grad[pidx];
            if g > 0 {
                let ew = u32::from(combine_subject_obstacle_q8(
                    mask.subject_weight[idx],
                    mask.obstacle_ignore[idx],
                ));
                ohist[(patch.orient[pidx] as usize) & 3] += ew * u32::from(g);
            }
        }
    }
    let osum: u32 = ohist.iter().sum();
    let mut orient_hist_q8 = [0u8; 4];
    let (o_shr, o_den) = if osum >= 64 {
        (6u32, osum >> 6)
    } else {
        (0u32, osum)
    };
    for (dst, &oh) in orient_hist_q8.iter_mut().zip(ohist.iter()) {
        if let Some(q) = ((oh >> o_shr) * 255 + o_den / 2).checked_div(o_den) {
            *dst = q.min(255) as u8;
        }
    }

    // Interior-vs-exterior depth-continuity separation score (`0..=255`).
    let depth_continuity_q8 = if bg_w > 0 {
        let bg = [
            (bg_y / bg_w).clamp(-128, 127) as i8,
            (bg_cb / bg_w).clamp(-128, 127) as i8,
            (bg_cr / bg_w).clamp(-128, 127) as i8,
        ];
        (ycbcr_dist(mean_ycbcr, bg) * 2).min(255) as u8
    } else {
        128
    };

    // Pack 32-D multi-channel descriptor and L2-normalize into signed Q7:
    //   [0..16]  4x4 spatial luma structure (both centered contrast & absolute tone)
    //   [16..20] 2x2 quadrant Cb chroma
    //   [20..24] 2x2 quadrant Cr chroma
    //   [24..28] 4-bin oriented gradient energy
    //   [28..32] global [Y, 1.5*Cb, 1.5*Cr, texture_density]
    let mut raw = [0i32; EMBED_DIM];
    for p in 0..16 {
        let y_val = if cell_weight_q8[p] >= 16 {
            i32::from(cell_ycbcr[p][0])
        } else {
            // Fall back to observed patch average when occluded so mismatch is surfaced.
            let pr = p / 4;
            let pc = p % 4;
            let mut s = 0i32;
            for dr in 0..4 {
                for dc in 0..4 {
                    s += i32::from(cs.y[(pr * 4 + dr) * MASK_SIDE + pc * 4 + dc]);
                }
            }
            s / 16
        };
        let rel = y_val - i32::from(mean_ycbcr[0]);
        raw[p] = rel * 2 + y_val / 2;
    }
    for qr in 0..2usize {
        for qc in 0..2usize {
            let mut scb = 0i32;
            let mut scr = 0i32;
            let mut cnt = 0i32;
            for dr in 0..2 {
                for dc in 0..2 {
                    let p = (qr * 2 + dr) * 4 + (qc * 2 + dc);
                    if cell_weight_q8[p] >= 16 {
                        scb += i32::from(cell_ycbcr[p][1]);
                        scr += i32::from(cell_ycbcr[p][2]);
                        cnt += 1;
                    }
                }
            }
            let (qcb, qcr) = if cnt > 0 {
                (scb / cnt, scr / cnt)
            } else {
                let mut fb_cb = 0i32;
                let mut fb_cr = 0i32;
                for dr in 0..8 {
                    for dc in 0..8 {
                        let idx = (qr * 8 + dr) * MASK_SIDE + qc * 8 + dc;
                        fb_cb += i32::from(cs.cb[idx]);
                        fb_cr += i32::from(cs.cr[idx]);
                    }
                }
                (fb_cb / 64, fb_cr / 64)
            };
            let q = qr * 2 + qc;
            raw[16 + q] = qcb * 3;
            raw[20 + q] = qcr * 3;
        }
    }
    for k in 0..4 {
        raw[24 + k] = i32::from(orient_hist_q8[k]) - 64;
    }
    raw[28] = i32::from(mean_ycbcr[0]) * 2;
    raw[29] = i32::from(mean_ycbcr[1]) * 4;
    raw[30] = i32::from(mean_ycbcr[2]) * 4;
    let tex = if tot_w > 0 {
        ((osum / ((tot_w as u32) << 2).max(1)).min(127) as i32) - 32
    } else {
        0
    };
    raw[31] = tex * 2;
    // Guarantee non-zero unit embedding even on exact mid-grey `(128, 128, 128)` flat patches.
    if raw.iter().all(|&v| v == 0) {
        raw[31] = 32;
    }
    let embed_q7 = l2_normalize_to_q7(&raw);

    AppearanceTemplate {
        embed_q7,
        cell_ycbcr,
        cell_weight_q8,
        orient_hist_q8,
        mean_ycbcr,
        mad_ycbcr,
        depth_continuity_q8,
        valid,
    }
}

/// Computes a tight sub-box enclosing the obstacle-rejected subject mask when well-localized.
fn fit_tight_mask_box(mask: &SubjectMaskGrid) -> Option<RectQ16> {
    if !mask.roi.is_valid() {
        return None;
    }
    let mut r_min = MASK_SIDE;
    let mut r_max = 0usize;
    let mut c_min = MASK_SIDE;
    let mut c_max = 0usize;
    let mut active = 0usize;
    for r in 0..MASK_SIDE {
        for c in 0..MASK_SIDE {
            if mask.effective_at(r, c) >= 128 {
                r_min = r_min.min(r);
                r_max = r_max.max(r);
                c_min = c_min.min(c);
                c_max = c_max.max(c);
                active += 1;
            }
        }
    }
    if active < 8 || r_min > r_max || c_min > c_max {
        return None;
    }
    let rw = u32::from(mask.roi.width_q16());
    let rh = u32::from(mask.roi.height_q16());
    let x0 = u32::from(mask.roi.x0_q16) + (rw * (c_min as u32)) / (MASK_SIDE as u32);
    let x1 = u32::from(mask.roi.x0_q16) + (rw * ((c_max + 1) as u32)) / (MASK_SIDE as u32);
    let y0 = u32::from(mask.roi.y0_q16) + (rh * (r_min as u32)) / (MASK_SIDE as u32);
    let y1 = u32::from(mask.roi.y0_q16) + (rh * ((r_max + 1) as u32)) / (MASK_SIDE as u32);
    RectQ16::new(
        x0.min(Q16_ONE - 1) as u16,
        y0.min(Q16_ONE - 1) as u16,
        x1.max(x0 + 1).min(Q16_ONE) as u16,
        y1.max(y0 + 1).min(Q16_ONE) as u16,
    )
    .ok()
}

/// Localizes compact dark-iris / high-local-contrast bilateral eye keypoints in the upper-middle
/// band of a `Face` or `Head` ROI while strictly excluding elongated fence bars & glasses rims.
/// Fast zero-heap ocular-band (`rows 6..22` of `32×32`) luma eye-keypoint finder for candidate
/// refinement. Requires all 4 cardinal annulus offsets (`±2` horiz and `±2` vert) + `>= 7/8`
/// total ring samples to be brighter than the core by `>= 24`, rejecting 1D bars, fences,
/// brows, and diagonal wires without running a redundant full-ROI obstacle pass.
fn detect_eyes_in_face_luma_fast(
    frame: &FrameView<'_>,
    roi: RectQ16,
) -> (Option<EyeKeypoint>, Option<EyeKeypoint>) {
    const N: usize = MASK_HEAD_ROI_SIDE;
    const V0: usize = 6;
    const V1: usize = 22;
    const BAND: usize = V1 - V0;
    let mut ly = [0i8; BAND * N];

    let rx0_64 = u64::from(roi.x0_q16) << 6;
    let ry0_64 = u64::from(roi.y0_q16) << 6;
    let rw = u64::from(roi.width_q16().max(1));
    let rh = u64::from(roi.height_q16().max(1));
    let fw = frame.width() as u64;
    let fh = frame.height() as u64;
    let max_x = frame.width() - 1;
    let max_y = frame.height() - 1;

    let mut xs = [0usize; N];
    for (u, slot) in xs.iter_mut().enumerate() {
        *slot = ((((rx0_64 + rw * (2 * u as u64 + 1)) * fw) >> 22) as usize).min(max_x);
    }
    let data = frame.data();
    let stride = frame.stride_bytes();
    for b in 0..BAND {
        let v = V0 + b;
        let sy = ((((ry0_64 + rh * (2 * v as u64 + 1)) * fh) >> 22) as usize).min(max_y);
        let src = &data[sy * stride..];
        let row = b * N;
        match frame.format() {
            super::types::PixelFormat::RgbU8 => {
                for (u, &sx) in xs.iter().enumerate() {
                    let o = sx * 3;
                    ly[row + u] =
                        crate::preprocess::rgb_pixel_to_ycbcr_i8(src[o], src[o + 1], src[o + 2])[0];
                }
            }
            super::types::PixelFormat::LumaU8 => {
                for (u, &sx) in xs.iter().enumerate() {
                    ly[row + u] = src[sx].wrapping_sub(128) as i8;
                }
            }
            super::types::PixelFormat::YCbCrU8 => {
                for (u, &sx) in xs.iter().enumerate() {
                    ly[row + u] = src[sx * 3].wrapping_sub(128) as i8;
                }
            }
        }
    }

    let find_half = |u_lo: usize, u_hi: usize, side: EyeSide| -> Option<EyeKeypoint> {
        let mut best = (0i32, 0usize, 0usize);
        for b in 2..(BAND - 2) {
            let row = b * N;
            let rup = (b - 2) * N;
            let rdn = (b + 2) * N;
            for u in u_lo..u_hi {
                let cy = i32::from(ly[row + u]);
                let yr = i32::from(ly[row + u + 2]);
                if yr - cy < 24 {
                    continue;
                }
                let yl = i32::from(ly[row + u - 2]);
                let yt = i32::from(ly[rup + u]);
                let yb = i32::from(ly[rdn + u]);
                // All 4 cardinal ring points must be >= 24 brighter (kills 1D H/V bars & rims!).
                if yl - cy < 24 || yt - cy < 24 || yb - cy < 24 {
                    continue;
                }
                let d0 = i32::from(ly[rup + u - 2]);
                let d1 = i32::from(ly[rup + u + 2]);
                let d2 = i32::from(ly[rdn + u - 2]);
                let d3 = i32::from(ly[rdn + u + 2]);
                let diag_ok = i32::from(d0 - cy >= 24)
                    + i32::from(d1 - cy >= 24)
                    + i32::from(d2 - cy >= 24)
                    + i32::from(d3 - cy >= 24);
                // >= 3/4 diagonals brighter too (kills 1D 45°/135° diagonal wires!).
                if diag_ok < 3 {
                    continue;
                }
                let dip = ((yl + yr + yt + yb + d0 + d1 + d2 + d3) >> 3) - cy;
                if dip >= 36 && dip > best.0 {
                    best = (dip, u, V0 + b);
                }
            }
        }
        if best.0 == 0 {
            return None;
        }
        let (dip, bu, bv) = best;
        let rw = u32::from(roi.width_q16());
        let rh = u32::from(roi.height_q16());
        let cx = (u32::from(roi.x0_q16) + ((rw * (2 * bu as u32 + 1)) >> 6)).min(Q16_ONE) as u16;
        let cy = (u32::from(roi.y0_q16) + ((rh * (2 * bv as u32 + 1)) >> 6)).min(Q16_ONE) as u16;
        let ew = ((rw * 22) / 100).max(2) as i32;
        let eh = ((rh * 14) / 100).max(2) as i32;
        let bbox = RectQ16::from_center_size_clamped(i32::from(cx), i32::from(cy), ew, eh, 4);
        let score_q16 = (28_000u32 + (dip as u32) * 340).min(63_500) as u16;
        Some(EyeKeypoint {
            side,
            center: PointQ16::new(cx, cy),
            bbox,
            score_q16,
        })
    };

    (
        find_half(4, 15, EyeSide::Left),
        find_half(17, 28, EyeSide::Right),
    )
}

fn detect_eyes_in_face_patch(
    roi: RectQ16,
    patch: &RoiPatch32,
    obstacle: &[u8; MASK_CELLS],
) -> (Option<EyeKeypoint>, Option<EyeKeypoint>) {
    const N: usize = MASK_HEAD_ROI_SIDE;
    // Upper-middle ocular band: rows 8..20 (`0.25..0.625` of face/head height).
    let find_half = |u_lo: usize, u_hi: usize, side: EyeSide| -> Option<EyeKeypoint> {
        let mut best = (0i32, 0usize, 0usize);
        for v in 8..20usize {
            for u in u_lo..u_hi {
                let obs = obstacle[(v / 2) * MASK_SIDE + (u / 2)];
                if obs >= 150 {
                    continue;
                }
                let cy = i32::from(patch.y[v * N + u]);
                // Quick reject before scanning 8-point annulus: candidate core must be darker
                // than at least its immediate horizontal or vertical ring neighbor (`>= 24` luma).
                if i32::from(patch.y[v * N + (u + 2).min(N - 1)]) - cy < 16
                    && i32::from(patch.y[v * N + u.saturating_sub(2)]) - cy < 16
                {
                    continue;
                }
                // Compare 2x2 pupil core against a 2-step annular sclera/skin ring.
                let mut ring = 0i32;
                let mut rcnt = 0i32;
                let offs: [(i32, i32); 8] = [
                    (-2, 0),
                    (2, 0),
                    (0, -2),
                    (0, 2),
                    (-2, -2),
                    (2, -2),
                    (-2, 2),
                    (2, 2),
                ];
                let mut darker_count = 0i32;
                for (du, dv) in offs {
                    let uu = (u as i32 + du).max(0).min(N as i32 - 1) as usize;
                    let vv = (v as i32 + dv).max(0).min(N as i32 - 1) as usize;
                    if obstacle[(vv / 2) * MASK_SIDE + (uu / 2)] >= 170 {
                        continue;
                    }
                    let ry = i32::from(patch.y[vv * N + uu]);
                    ring += ry;
                    rcnt += 1;
                    if ry - cy >= 24 {
                        darker_count += 1;
                    }
                }
                // Compact 2D pupil must be darker than surrounding sclera/skin in >= 6/8 directions
                // (rejects 1D lines/edges/brows!).
                if rcnt >= 5 && darker_count >= (rcnt * 3 + 3) / 4 {
                    let dip = ring / rcnt - cy;
                    if dip >= 36 && dip > best.0 {
                        best = (dip, u, v);
                    }
                }
            }
        }
        if best.0 == 0 {
            return None;
        }
        let (dip, bu, bv) = best;
        let rw = u32::from(roi.width_q16());
        let rh = u32::from(roi.height_q16());
        let cx = (u32::from(roi.x0_q16) + (rw * (2 * bu as u32 + 1)) / (2 * N as u32)).min(Q16_ONE)
            as u16;
        let cy = (u32::from(roi.y0_q16) + (rh * (2 * bv as u32 + 1)) / (2 * N as u32)).min(Q16_ONE)
            as u16;
        let ew = ((rw * 22) / 100).max(2) as i32;
        let eh = ((rh * 14) / 100).max(2) as i32;
        let bbox = RectQ16::from_center_size_clamped(i32::from(cx), i32::from(cy), ew, eh, 2);
        let score_q16 = (28_000u32 + (dip as u32) * 320).min(62_000) as u16;
        Some(EyeKeypoint {
            side,
            center: PointQ16::new(cx, cy),
            bbox,
            score_q16,
        })
    };

    let le = find_half(5, 15, EyeSide::Left);
    let re = find_half(17, 27, EyeSide::Right);
    // Validate vertical alignment when both eyes fire (`|dy| <= 0.16 * roi_h`).
    if let (Some(l), Some(r)) = (le, re) {
        let max_dy = (u32::from(roi.height_q16()) * 16 / 100).max(256) as u16;
        if l.center.y_q16.abs_diff(r.center.y_q16) > max_dy {
            return if l.score_q16 >= r.score_q16 {
                (Some(l), None)
            } else {
                (None, Some(r))
            };
        }
    }
    (le, re)
}

/// Fast local obstacle-aware appearance correlation search around `predicted_roi`
/// (25 translation offsets + 2 scale probes on lightweight `4×4` sub-sampled descriptors).
pub fn refine_roi_classical(
    frame: &FrameView<'_>,
    predicted_roi: RectQ16,
    template: &AppearanceTemplate,
) -> (Option<(RectQ16, i16)>, BackendWork) {
    if !predicted_roi.is_valid() || !template.valid {
        return (
            None,
            BackendWork {
                active_macs: 0,
                cycles_est: 256,
            },
        );
    }

    let c0 = predicted_roi.center();
    let w = i32::from(predicted_roi.width_q16().max(4));
    let h = i32::from(predicted_roi.height_q16().max(4));
    // Search +/- 0.65 box widths in 5 steps (covers frame-to-frame walk + residual hand shake).
    let step_x = (w * 32 / 100).max(256);
    let step_y = (h * 32 / 100).max(256);

    let score_cand = |rect: RectQ16| -> i32 {
        let rx0 = u32::from(rect.x0_q16);
        let ry0 = u32::from(rect.y0_q16);
        let rw = u32::from(rect.width_q16().max(1));
        let rh = u32::from(rect.height_q16().max(1));
        let mut sad = 0u64;
        let mut wsum = 0u64;
        let mut py = [0i32; 16];
        let mut pcb = [0i32; 16];
        let mut pcr = [0i32; 16];
        let mut my = 0i32;
        for pr in 0..4u32 {
            for pc in 0..4u32 {
                // Average 2 diagonal taps per patch for anti-aliasing at tiny cycle cost.
                let x_a = (rx0 + (rw * (pc * 4 + 1)) / 16).min(Q16_ONE) as u16;
                let y_a = (ry0 + (rh * (pr * 4 + 1)) / 16).min(Q16_ONE) as u16;
                let x_b = (rx0 + (rw * (pc * 4 + 3)) / 16).min(Q16_ONE) as u16;
                let y_b = (ry0 + (rh * (pr * 4 + 3)) / 16).min(Q16_ONE) as u16;
                let a = frame.sample_ycbcr_q16(x_a, y_a);
                let b = frame.sample_ycbcr_q16(x_b, y_b);
                let avg = [
                    ((i16::from(a[0]) + i16::from(b[0])) / 2) as i8,
                    ((i16::from(a[1]) + i16::from(b[1])) / 2) as i8,
                    ((i16::from(a[2]) + i16::from(b[2])) / 2) as i8,
                ];
                let idx = (pr * 4 + pc) as usize;
                py[idx] = i32::from(avg[0]);
                pcb[idx] = i32::from(avg[1]);
                pcr[idx] = i32::from(avg[2]);
                my += py[idx];
                let pw = u64::from(template.cell_weight_q8[idx]);
                if pw >= 16 {
                    // Truncated robust L1 (caps contribution of a single fence bar!).
                    let d = ycbcr_dist(avg, template.cell_ycbcr[idx]).min(140);
                    sad += pw * u64::from(d);
                    wsum += pw;
                }
            }
        }
        my /= 16;
        // Also verify exterior ring contrast so the box does not slide inside a larger uniform area.
        let mut raw = [0i32; EMBED_DIM];
        for i in 0..16 {
            raw[i] = (py[i] - my) * 2 + py[i] / 2;
        }
        for qr in 0..2usize {
            for qc in 0..2usize {
                let q = qr * 2 + qc;
                let mut scb = 0i32;
                let mut scr = 0i32;
                for dr in 0..2 {
                    for dc in 0..2 {
                        let p = (qr * 2 + dr) * 4 + (qc * 2 + dc);
                        scb += pcb[p];
                        scr += pcr[p];
                    }
                }
                raw[16 + q] = (scb / 4) * 3;
                raw[20 + q] = (scr / 4) * 3;
            }
        }
        for k in 0..4 {
            raw[24 + k] = i32::from(template.orient_hist_q8[k]) - 64;
        }
        raw[28] = my * 2;
        raw[29] = ((pcb.iter().sum::<i32>()) / 16) * 4;
        raw[30] = ((pcr.iter().sum::<i32>()) / 16) * 4;
        if raw.iter().all(|&v| v == 0) {
            raw[31] = 32;
        }
        let emb = l2_normalize_to_q7(&raw);
        let cos = i32::from(cosine_similarity_q7_q15(&template.embed_q7, &emb));
        let mean_sad = sad.checked_div(wsum).map_or(140, |q| q as i32);
        // Combine cosine similarity with robust spatial patch agreement (max ~32767).
        cos - mean_sad * 180
    };

    let center_score = score_cand(predicted_roi);
    let mut best_rect = predicted_roi;
    let mut best_score = center_score;
    for gy in -2i32..=2 {
        for gx in -2i32..=2 {
            if gx == 0 && gy == 0 {
                continue;
            }
            let cx = i32::from(c0.x_q16) + gx * step_x;
            let cy = i32::from(c0.y_q16) + gy * step_y;
            let cand = RectQ16::from_center_size_clamped(cx, cy, w, h, 4);
            // Require a genuine perceptual improvement (>~6 LSB SAD above photon/read noise) to
            // displace `predicted_roi`, eliminating stationary random-walk drift on dim/flat/low-
            // contrast scenes while still locking cleanly onto walking & reframed subjects.
            let motion_pen = 1_080 + (gx * gx + gy * gy) * 320;
            let sc = score_cand(cand) - motion_pen;
            if sc > best_score {
                best_score = sc;
                best_rect = cand;
            }
        }
    }

    // Fine half-step + mild +/-6% scale probe around best translation.
    let bc = best_rect.center();
    let fine_x = (step_x / 2).max(64);
    let fine_y = (step_y / 2).max(64);
    for (dx, dy) in [(-fine_x, 0), (fine_x, 0), (0, -fine_y), (0, fine_y)] {
        let cand = RectQ16::from_center_size_clamped(
            i32::from(bc.x_q16) + dx,
            i32::from(bc.y_q16) + dy,
            w,
            h,
            4,
        );
        let sc = score_cand(cand) - 620;
        if sc > best_score {
            best_score = sc;
            best_rect = cand;
        }
    }
    let fc = best_rect.center();
    for scale_pct in [94i32, 106i32] {
        let sw = (w * scale_pct + 50) / 100;
        let sh = (h * scale_pct + 50) / 100;
        if sw >= 4 && sh >= 4 {
            let cand = RectQ16::from_center_size_clamped(
                i32::from(fc.x_q16),
                i32::from(fc.y_q16),
                sw,
                sh,
                4,
            );
            // Require clear improvement to change scale (prevents breathing & drift jitter).
            let sc = score_cand(cand) - 1_280;
            if sc > best_score {
                best_score = sc;
                best_rect = cand;
            }
        }
    }

    let sim_q15 = best_score.clamp(-32_767, 32_767) as i16;
    (
        Some((best_rect, sim_q15)),
        BackendWork {
            active_macs: 0,
            cycles_est: CYC_CLASSICAL_ROI_REFINE,
        },
    )
}

/// Lightweight deterministic `32×24` skin-tone portrait head + torso detector used when
/// `PersonHead-Nano` weights are not attached (zero blobs, zero heap, `< 0.25 ms` @ 800 MHz).
fn detect_skin_portraits_classical(
    frame: &FrameView<'_>,
    out: &mut [SubjectCandidate; MAX_CANDIDATES],
) -> usize {
    // Only color frames carry BT.601 skin-chroma (`Cb in [-48, -6], Cr in [8, 52]`).
    if frame.format() == PixelFormat::LumaU8 {
        return 0;
    }
    const GW: usize = 32;
    const GH: usize = 24;
    let mut skin = [false; GW * GH];
    let mut y_grid = [0i8; GW * GH];
    let mut cb_grid = [0i8; GW * GH];
    let mut cr_grid = [0i8; GW * GH];
    let mut skin_total = 0usize;

    for gy in 0..GH {
        let sy = ((gy * 2 + 1) * frame.height()) / (2 * GH);
        for gx in 0..GW {
            let sx = ((gx * 2 + 1) * frame.width()) / (2 * GW);
            let yuv = frame.sample_ycbcr_i8(sx.min(frame.width() - 1), sy.min(frame.height() - 1));
            let idx = gy * GW + gx;
            y_grid[idx] = yuv[0];
            cb_grid[idx] = yuv[1];
            cr_grid[idx] = yuv[2];
            // Standard BT.601 human skin chrominance locus across diverse skin tones (`Y >= 40`).
            let is_skin = yuv[0] >= -88
                && (-50..=-5).contains(&yuv[1])
                && (8..=54).contains(&yuv[2])
                && i16::from(yuv[2]) + i16::from(yuv[1]) / 2 >= 2;
            if is_skin {
                skin[idx] = true;
                skin_total += 1;
            }
        }
    }
    // Reject if absent or if entire frame is warm-toned wall (> 55% of frame).
    if !(4..=(GW * GH * 55) / 100).contains(&skin_total) {
        return 0;
    }

    // Connected-component extraction via tiny fixed-size BFS queue (zero heap).
    let mut visited = [false; GW * GH];
    let mut queue = [0u16; GW * GH];
    let mut count = 0usize;

    for start in 0..(GW * GH) {
        if !skin[start] || visited[start] || count >= MAX_CANDIDATES {
            continue;
        }
        let mut qh = 0usize;
        let mut qt = 0usize;
        visited[start] = true;
        queue[qt] = start as u16;
        qt += 1;
        let mut x0 = GW;
        let mut x1 = 0usize;
        let mut y0 = GH;
        let mut y1 = 0usize;
        let mut area = 0usize;

        while qh < qt {
            let cur = queue[qh] as usize;
            qh += 1;
            let cx = cur % GW;
            let cy = cur / GW;
            x0 = x0.min(cx);
            x1 = x1.max(cx);
            y0 = y0.min(cy);
            y1 = y1.max(cy);
            area += 1;
            // Allow 1-cell horizontal/vertical bridge across thin fence bars or glasses rims!
            for (dx, dy) in [
                (-1i32, 0),
                (1, 0),
                (0, -1),
                (0, 1),
                (-2, 0),
                (2, 0),
                (0, -2),
                (0, 2),
            ] {
                let nx = cx as i32 + dx;
                let ny = cy as i32 + dy;
                if (0..GW as i32).contains(&nx) && (0..GH as i32).contains(&ny) {
                    let ni = ny as usize * GW + nx as usize;
                    if skin[ni] && !visited[ni] {
                        visited[ni] = true;
                        queue[qt] = ni as u16;
                        qt += 1;
                    }
                }
            }
        }

        let bw = x1 - x0 + 1;
        let bh = y1 - y0 + 1;
        // Require plausible compact face/head extent & fill factor.
        if area < 4 || bw < 2 || bh < 2 || bw > 22 || bh > 20 {
            continue;
        }
        let fill_pct = (area * 100) / (bw * bh);
        // Allow >= 38% fill so faces crossed by periodic fence bars still pass cleanly.
        if fill_pct < 38 || bw > bh * 2 || bh > bw * 3 {
            continue;
        }

        let rx0 = ((x0 as u32) * Q16_ONE / (GW as u32)) as u16;
        let ry0 = ((y0 as u32) * Q16_ONE / (GH as u32)) as u16;
        let rx1 = (((x1 + 1) as u32) * Q16_ONE / (GW as u32))
            .max(u32::from(rx0) + 1)
            .min(Q16_ONE) as u16;
        let ry1 = (((y1 + 1) as u32) * Q16_ONE / (GH as u32))
            .max(u32::from(ry0) + 1)
            .min(Q16_ONE) as u16;
        let Ok(head_box) = RectQ16::new(rx0, ry0, rx1, ry1) else {
            continue;
        };

        // Check for a distinct coherent torso region immediately beneath the head (vs background).
        let grid = CoarseYuvGrid {
            y: &y_grid,
            cb: &cb_grid,
            cr: &cr_grid,
            w: GW,
            h: GH,
        };
        let person_box = detect_attached_torso(&grid, [x0, y0, x1, y1], head_box);

        let score_q16 = (34_000u32 + (fill_pct.min(100) as u32) * 220).min(58_000) as u16;
        let mut cand = SubjectCandidate::new(TargetKind::Face, head_box, score_q16);
        cand.person_box = person_box;
        cand.head_or_face_box = Some(head_box);
        out[count] = cand;
        count += 1;
    }
    count
}

struct CoarseYuvGrid<'a> {
    y: &'a [i8],
    cb: &'a [i8],
    cr: &'a [i8],
    w: usize,
    h: usize,
}

fn detect_attached_torso(
    g: &CoarseYuvGrid<'_>,
    [hx0, hy0, hx1, hy1]: [usize; 4],
    head_box: RectQ16,
) -> Option<RectQ16> {
    let (gw, gh) = (g.w, g.h);
    if hy1 + 2 >= gh {
        return None;
    }
    // Estimate ambient background from far corners outside the head column.
    let mut bg_acc = [0i32; 3];
    let mut bg_n = 0i32;
    let hcx = (hx0 + hx1) / 2;
    for gy in [0usize, gh / 3] {
        for gx in [0usize, gw / 2, gw - 1] {
            if gx.abs_diff(hcx) > (hx1 - hx0 + 2) {
                let i = gy * gw + gx;
                bg_acc[0] += i32::from(g.y[i]);
                bg_acc[1] += i32::from(g.cb[i]);
                bg_acc[2] += i32::from(g.cr[i]);
                bg_n += 1;
            }
        }
    }
    if bg_n == 0 {
        return None;
    }
    let bg = [
        (bg_acc[0] / bg_n) as i8,
        (bg_acc[1] / bg_n) as i8,
        (bg_acc[2] / bg_n) as i8,
    ];
    let ty_seed = (hy1 + 2).min(gh - 1);
    let seed_i = ty_seed * gw + hcx;
    let seed = [g.y[seed_i], g.cb[seed_i], g.cr[seed_i]];
    if ycbcr_dist(seed, bg) < 28 {
        return None;
    }
    let hw = hx1 - hx0 + 1;
    let search_x0 = hx0.saturating_sub(hw);
    let search_x1 = (hx1 + hw).min(gw - 1);
    let mut tx0 = hcx;
    let mut tx1 = hcx;
    let mut ty1 = ty_seed;
    let mut torso_cells = 0usize;
    for gy in (hy1 + 1)..gh {
        let mut row_hits = 0usize;
        for gx in search_x0..=search_x1 {
            let i = gy * gw + gx;
            let p = [g.y[i], g.cb[i], g.cr[i]];
            if ycbcr_dist(p, seed) <= 34 && ycbcr_dist(p, bg) >= 24 {
                tx0 = tx0.min(gx);
                tx1 = tx1.max(gx);
                ty1 = ty1.max(gy);
                row_hits += 1;
                torso_cells += 1;
            }
        }
        if row_hits == 0 {
            break;
        }
    }
    if torso_cells < 6 {
        return None;
    }
    let px0 = ((tx0.min(hx0) as u32) * Q16_ONE / (gw as u32)) as u16;
    let py0 = ((hy0 as u32) * Q16_ONE / (gh as u32)).min(u32::from(head_box.y0_q16)) as u16;
    let px1 = (((tx1.max(hx1) + 1) as u32) * Q16_ONE / (gw as u32))
        .max(u32::from(head_box.x1_q16))
        .min(Q16_ONE) as u16;
    let py1 = (((ty1 + 1) as u32) * Q16_ONE / (gh as u32))
        .max(u32::from(head_box.y1_q16))
        .min(Q16_ONE) as u16;
    RectQ16::new(px0, py0, px1, py1).ok()
}

/// Zero-weight, zero-heap deterministic Stage-2 reference backend (`< 1.5 ms` @ 800 MHz
/// Cortex-A7 with zero external blobs), optionally fusing the existing INT8 NEON
/// `PersonHead-Nano` detector and/or a trained signed-`s8` [`MaskEmbedHead`].
pub struct ClassicalMaskBackend<'a> {
    person_head: Option<(ValidatedWeights<'a>, &'a mut PersonHeadArena, DecodeConfig)>,
    mask_head: Option<(MaskEmbedHead<'a>, &'a mut [i8])>,
    /// Optional native-resolution causal ISP AF-ROI crop `(crop_roi, crop_frame)`.
    roi_crop: Option<(RectQ16, FrameView<'a>)>,
    enable_eye_refinement: bool,
    enable_classical_portrait_detect: bool,
}

impl Default for ClassicalMaskBackend<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> ClassicalMaskBackend<'a> {
    /// Zero-blob, zero-heap reference backend (`< 1.5 ms` @ 800 MHz Cortex-A7, `~6 KiB` stack SRAM).
    pub const fn new() -> Self {
        Self {
            person_head: None,
            mask_head: None,
            roi_crop: None,
            enable_eye_refinement: true,
            enable_classical_portrait_detect: true,
        }
    }

    /// Attaches an optional higher-resolution causal ISP AF-ROI crop covering `crop_roi` (e.g. a
    /// dedicated `32×32` hardware AF window readout alongside a `32×24` global live-view thumb).
    /// When `extract_mask_and_embed` requests an ROI contained in or tightly aligned with
    /// `crop_roi`, sampling runs directly on `crop_frame` and preserves full-frame `roi` bounds.
    pub const fn with_roi_crop(mut self, crop_roi: RectQ16, crop_frame: FrameView<'a>) -> Self {
        if crop_roi.is_valid() {
            self.roi_crop = Some((crop_roi, crop_frame));
        }
        self
    }

    /// Attaches validated INT8 `PersonHead-Nano` weights and caller-owned arena (zero heap).
    pub fn with_person_head(
        mut self,
        weights: ValidatedWeights<'a>,
        arena: &'a mut PersonHeadArena,
        decode_cfg: DecodeConfig,
    ) -> Self {
        self.person_head = Some((weights, arena, decode_cfg));
        self
    }

    /// Attaches a validated signed-`s8` (`zp = 0`) [`MaskEmbedHead`] and caller-owned scratch
    /// (validating `scratch.len() >= head.scratch_len()` fail-closed).
    pub fn with_mask_head(
        mut self,
        head: MaskEmbedHead<'a>,
        scratch: &'a mut [i8],
    ) -> Result<Self, TrackerError> {
        if scratch.len() < head.scratch_len() {
            return Err(TrackerError::ScratchTooSmall {
                needed: head.scratch_len(),
                actual: scratch.len(),
            });
        }
        self.mask_head = Some((head, scratch));
        Ok(self)
    }

    /// Enables or disables bilateral eye-keypoint refinement inside `Face`/`Head` boxes.
    pub const fn with_eye_refinement(mut self, enabled: bool) -> Self {
        self.enable_eye_refinement = enabled;
        self
    }

    /// Enables or disables the fallback `32×24` skin-portrait detector when `PersonHead` is absent.
    pub const fn with_classical_portrait_detect(mut self, enabled: bool) -> Self {
        self.enable_classical_portrait_detect = enabled;
        self
    }

    /// Refines a `Face` or `Head` candidate in-place with detected bilateral eye keypoints.
    fn populate_candidate_eyes(
        &mut self,
        frame: &FrameView<'_>,
        cand: &mut SubjectCandidate,
    ) -> Result<BackendWork, TrackerError> {
        if !self.enable_eye_refinement
            || !matches!(cand.kind, TargetKind::Face | TargetKind::Head)
            || (cand.left_eye.is_some() || cand.right_eye.is_some())
            || !cand.bbox.is_valid()
        {
            return Ok(BackendWork::default());
        }
        if let Some((head, scratch)) = self.mask_head.as_mut() {
            let mut tmp = MaskEmbedOutput::EMPTY;
            let w = head.infer(frame, cand.bbox, None, scratch, &mut tmp)?;
            cand.left_eye = tmp.left_eye;
            cand.right_eye = tmp.right_eye;
            if tmp.template.valid {
                cand.embed_q7 = Some(tmp.template.embed_q7);
            }
            return Ok(w);
        }
        let (le, re) = detect_eyes_in_face_luma_fast(frame, cand.bbox);
        cand.left_eye = le;
        cand.right_eye = re;
        Ok(BackendWork {
            active_macs: 0,
            cycles_est: CYC_CLASSICAL_EYE_REFINE,
        })
    }
}

impl MaskTrackBackend for ClassicalMaskBackend<'_> {
    fn detect_candidates(
        &mut self,
        frame: &FrameView<'_>,
        _search_hint: Option<RectQ16>,
        out: &mut [SubjectCandidate; MAX_CANDIDATES],
    ) -> Result<(usize, BackendWork), TrackerError> {
        let mut work = BackendWork::default();
        let mut count = 0usize;

        // 1. Run INT8 NEON `PersonHead-Nano` when attached (reusing `preprocess` + `person_head` + `decode`).
        if let Some((weights, arena, decode_cfg)) = self.person_head.as_mut() {
            let mut input = [0i8; INPUT_BYTES];
            let lb = if let Some(rgb) = frame.as_tight_rgb() {
                letterbox_rgb_to_ycbcr_i8(rgb, frame.width(), frame.height(), &mut input)?
            } else {
                letterbox_frame_view_to_ycbcr_i8(frame, &mut input)?
            };
            let mut heads = HeadOutputs::new();
            person_head::forward(*weights, &input, arena, &mut heads);
            let decoded = decode(&heads, lb, *decode_cfg);
            count = candidates_from_decode(&decoded, out);
            let ph_macs = person_head::total_macs();
            // Pinned Cortex-A7 `q7x8` throughput (~0.62 cyc/MAC + preprocess + decode).
            let ph_cyc = ceil_mcyc(ph_macs, 620) + CYC_PERSON_HEAD_DECODE + 180_000;
            work = work.add(BackendWork {
                active_macs: ph_macs,
                cycles_est: ph_cyc,
            });
        }

        // 2. Fallback lightweight zero-blob portrait detector when no `PersonHead` hit occurred.
        if count == 0 && self.enable_classical_portrait_detect {
            count = detect_skin_portraits_classical(frame, out);
            work = work.add(BackendWork {
                active_macs: 0,
                cycles_est: CYC_CLASSICAL_DETECT_32X24,
            });
        }

        // 3. Refine up to top-2 Head/Face detections with bilateral eye keypoints.
        let mut eyes_checked = 0usize;
        for cand in out.iter_mut().take(count) {
            if matches!(cand.kind, TargetKind::Face | TargetKind::Head) && eyes_checked < 2 {
                let ew = self.populate_candidate_eyes(frame, cand)?;
                work = work.add(ew);
                eyes_checked += 1;
            }
        }
        Ok((count, work))
    }

    fn extract_mask_and_embed(
        &mut self,
        frame: &FrameView<'_>,
        roi: RectQ16,
        kind: TargetKind,
        prior: Option<&AppearanceTemplate>,
        out: &mut MaskEmbedOutput,
    ) -> Result<BackendWork, TrackerError> {
        if !roi.is_valid() {
            return Err(TrackerError::InvalidRect("mask extraction ROI is empty"));
        }
        // Resolve sub-ROI inside the dedicated causal ISP AF-ROI crop when aligned (`IoU >= 0.75`
        // or fully enclosed inside `crop_roi`), mapping returned mask/box/eyes back to full-frame.
        let (eff_frame, eff_roi): (&FrameView<'_>, RectQ16) =
            if let Some((crop_roi, ref crop_view)) = self.roi_crop {
                if let Some(sub) = map_roi_into_crop(roi, crop_roi) {
                    (crop_view, sub)
                } else {
                    (frame, roi)
                }
            } else {
                (frame, roi)
            };
        let used_sub_crop = !core::ptr::eq(eff_frame, frame);
        if let Some((head, scratch)) = self.mask_head.as_mut() {
            let mut w = head.infer(eff_frame, eff_roi, prior, scratch, out)?;
            if eff_roi != roi || used_sub_crop {
                remap_mask_output_roi(out, roi);
            }
            if used_sub_crop && out.template.valid {
                // Keep GRMK v1's learned neural `embed_q7` + high-res crop `mask`, while syncing
                // coarse `4×4` spatial localization cells to `frame` so `refine_roi(frame, ...)`
                // compares in the exact same spatial/radiometric domain (billing the full
                // `32×32` frame extraction + cell/template pass).
                sync_template_spatial_to_frame(frame, roi, &out.mask, &mut out.template, false);
                w.cycles_est = w.cycles_est.saturating_add(CYC_ROI_32X32_EXTRACT);
            }
            return Ok(w);
        }

        let patch = extract_roi_patch32(eff_frame, eff_roi);
        let cs = summarize_cells16(&patch);
        let (mut mask, occluded_frac_q8) = build_classical_dual_mask(roi, &cs, kind, prior);
        mask.roi = roi;
        let mut template = build_template_from_mask(&patch, &cs, &mask);
        let mut extra_sync_cycles = 0u64;
        if used_sub_crop && template.valid {
            sync_template_spatial_to_frame(frame, roi, &mask, &mut template, true);
            extra_sync_cycles = CYC_ROI_32X32_EXTRACT;
        }
        let (left_eye, right_eye) =
            if self.enable_eye_refinement && matches!(kind, TargetKind::Face | TargetKind::Head) {
                detect_eyes_in_face_patch(roi, &patch, &mask.obstacle_ignore)
            } else {
                (None, None)
            };
        let tight_box = fit_tight_mask_box(&mask);
        *out = MaskEmbedOutput {
            mask,
            template,
            occluded_frac_q8,
            tight_box,
            left_eye,
            right_eye,
        };
        Ok(BackendWork {
            active_macs: 0,
            cycles_est: (CYC_ROI_32X32_EXTRACT + CYC_CLASSICAL_MASK_EMBED)
                .saturating_add(extra_sync_cycles),
        })
    }

    fn refine_roi(
        &mut self,
        frame: &FrameView<'_>,
        predicted_roi: RectQ16,
        template: &AppearanceTemplate,
    ) -> Result<(Option<(RectQ16, i16)>, BackendWork), TrackerError> {
        // When `self.mask_head` is attached, `template.embed_q7` lives in the learned `GRMK v1`
        // neural re-ID space rather than the hand-crafted classical space, so spatial refinement
        // scores strictly on obstacle-excluded 4x4 YCbCr patch SAD; both paths enforce a
        // noise-immune shift/scale hysteresis margin so coarse/noisy/defocused frames never drift
        // off a stationary or gyro-stabilized target while genuine lateral motion tracks smoothly.
        if self.mask_head.is_some() || self.roi_crop.is_some() {
            Ok(refine_roi_spatial_anchored(
                frame,
                predicted_roi,
                template,
                self.mask_head.is_none(),
            ))
        } else {
            Ok(refine_roi_classical(frame, predicted_roi, template))
        }
    }

    fn sram_bytes(&self) -> u32 {
        // Fixed stack working set for 32x32 patch + 16x16 cell summaries (~6 KiB).
        let mut bytes: usize = 6 * 1024;
        if let Some((weights, _, _)) = &self.person_head {
            bytes = bytes
                .saturating_add(PEAK_RAM_WITH_HEADS_BYTES)
                .saturating_add(INPUT_BYTES)
                .saturating_add(weights.as_raw().total_param_bytes());
        }
        if let Some((head, _)) = &self.mask_head {
            bytes = bytes.saturating_add(head.sram_bytes());
        }
        bytes.min(u32::MAX as usize) as u32
    }
}

/// Letterboxes arbitrary strided/luma/YCbCr [`FrameView`]s into `PersonHead-Nano`'s `128×96×3`
/// zero-centered BT.601 YCbCr `i8` buffer using [`crate::preprocess::Letterbox`].
fn letterbox_frame_view_to_ycbcr_i8(
    frame: &FrameView<'_>,
    out: &mut [i8; INPUT_BYTES],
) -> Result<crate::preprocess::Letterbox, TrackerError> {
    let lb = crate::preprocess::Letterbox::compute(frame.width(), frame.height())?;
    out.fill(0);
    let nw = usize::from(lb.new_w);
    let nh = usize::from(lb.new_h);
    let px = usize::from(lb.pad_x);
    let py = usize::from(lb.pad_y);
    let sw = frame.width();
    let sh = frame.height();
    for dy in 0..nh {
        let sy =
            (((dy as u64) * 2 + 1) * (sh as u64) / ((nh as u64) * 2)).min((sh - 1) as u64) as usize;
        let out_row = (py + dy) * person_head::INPUT_W * 3;
        for dx in 0..nw {
            let sx = (((dx as u64) * 2 + 1) * (sw as u64) / ((nw as u64) * 2)).min((sw - 1) as u64)
                as usize;
            let yuv = frame.sample_ycbcr_i8(sx, sy);
            let dst = out_row + (px + dx) * 3;
            out[dst] = yuv[0];
            out[dst + 1] = yuv[1];
            out[dst + 2] = yuv[2];
        }
    }
    Ok(lb)
}

/// Maps full-frame `roi` into local `Q16` coordinates of `crop_roi` when `roi` is contained in
/// `crop_roi` (`>= 96.9%` overlap) or closely aligned (`IoU >= 0.75`), using exact 64-bit integer
/// arithmetic (`0` FP, bit-exact across x86-64 and ARMv7).
fn map_roi_into_crop(roi: RectQ16, crop_roi: RectQ16) -> Option<RectQ16> {
    if !roi.is_valid() || !crop_roi.is_valid() {
        return None;
    }
    if roi == crop_roi {
        return Some(RectQ16::FULL);
    }
    let contained = roi.overlap_fraction_q16(crop_roi) >= 63_500;
    let aligned = roi.iou_q16(crop_roi) >= 49_152;
    if !contained && !aligned {
        return None;
    }
    let inter = roi.intersect(crop_roi)?;
    let cw = u64::from(crop_roi.width_q16().max(1));
    let ch = u64::from(crop_roi.height_q16().max(1));
    let q = u64::from(Q16_ONE);
    let sx0 = ((u64::from(inter.x0_q16 - crop_roi.x0_q16) * q + cw / 2) / cw).min(q - 1) as u16;
    let sy0 = ((u64::from(inter.y0_q16 - crop_roi.y0_q16) * q + ch / 2) / ch).min(q - 1) as u16;
    let sx1 = ((u64::from(inter.x1_q16 - crop_roi.x0_q16) * q + cw / 2) / cw)
        .max(u64::from(sx0) + 1)
        .min(q) as u16;
    let sy1 = ((u64::from(inter.y1_q16 - crop_roi.y0_q16) * q + ch / 2) / ch)
        .max(u64::from(sy0) + 1)
        .min(q) as u16;
    RectQ16::new(sx0, sy0, sx1, sy1).ok()
}

/// Remaps local `crop_view`-relative coordinates in `MaskEmbedOutput` back onto full-frame `roi`
/// using exact 64-bit integer arithmetic (`0` FP).
fn remap_mask_output_roi(out: &mut MaskEmbedOutput, roi: RectQ16) {
    let local = out.mask.roi;
    out.mask.roi = roi;
    out.tight_box = fit_tight_mask_box(&out.mask);
    if !local.is_valid() {
        return;
    }
    let lw = u64::from(local.width_q16().max(1));
    let lh = u64::from(local.height_q16().max(1));
    let rw = u64::from(roi.width_q16());
    let rh = u64::from(roi.height_q16());
    let map_x = |lx: u16| -> u16 {
        let rel = u64::from(lx.saturating_sub(local.x0_q16)).min(lw);
        (u64::from(roi.x0_q16) + (rel * rw + lw / 2) / lw).min(u64::from(Q16_ONE)) as u16
    };
    let map_y = |ly: u16| -> u16 {
        let rel = u64::from(ly.saturating_sub(local.y0_q16)).min(lh);
        (u64::from(roi.y0_q16) + (rel * rh + lh / 2) / lh).min(u64::from(Q16_ONE)) as u16
    };
    let map_eye = |ek: EyeKeypoint| -> EyeKeypoint {
        let cx = map_x(ek.center.x_q16);
        let cy = map_y(ek.center.y_q16);
        let bx0 = map_x(ek.bbox.x0_q16).min(Q16_ONE as u16 - 1);
        let by0 = map_y(ek.bbox.y0_q16).min(Q16_ONE as u16 - 1);
        let bx1 = map_x(ek.bbox.x1_q16).max(bx0 + 1);
        let by1 = map_y(ek.bbox.y1_q16).max(by0 + 1);
        let bbox = RectQ16::new(bx0, by0, bx1, by1).unwrap_or(ek.bbox);
        EyeKeypoint {
            side: ek.side,
            center: PointQ16::new(cx, cy),
            bbox,
            score_q16: ek.score_q16,
        }
    };
    out.left_eye = out.left_eye.map(map_eye);
    out.right_eye = out.right_eye.map(map_eye);
}

/// Aligns `tpl`'s coarse `4×4` spatial localization statistics (`cell_ycbcr`, `cell_weight_q8`,
/// `mean_ycbcr`, and — when `sync_classical_embed` is `true` — classical `embed_q7`) to the
/// full-frame `frame` domain using the high-resolution `mask` extracted from `roi_crop`.
fn sync_template_spatial_to_frame(
    frame: &FrameView<'_>,
    roi: RectQ16,
    mask: &SubjectMaskGrid,
    tpl: &mut AppearanceTemplate,
    sync_classical_embed: bool,
) {
    let fpatch = extract_roi_patch32(frame, roi);
    let fcs = summarize_cells16(&fpatch);
    let ftpl = build_template_from_mask(&fpatch, &fcs, mask);
    if !ftpl.valid {
        return;
    }
    tpl.mean_ycbcr = ftpl.mean_ycbcr;
    tpl.cell_ycbcr = ftpl.cell_ycbcr;
    tpl.cell_weight_q8 = ftpl.cell_weight_q8;
    if sync_classical_embed {
        tpl.orient_hist_q8 = ftpl.orient_hist_q8;
        tpl.embed_q7 = ftpl.embed_q7;
    }
}

/// Zero-FP obstacle-weighted 4x4 YCbCr spatial ROI refiner safe for both learned `GRMK v1`
/// embeddings (`use_classical_cos == false`) and noisy/defocused viewfinder thumbnails.
/// Evaluates the same `5×5` candidate search grid as [`refine_roi_classical`] and bills
/// [`CYC_CLASSICAL_ROI_REFINE`] conservatively.
fn refine_roi_spatial_anchored(
    frame: &FrameView<'_>,
    predicted_roi: RectQ16,
    template: &AppearanceTemplate,
    use_classical_cos: bool,
) -> (Option<(RectQ16, i16)>, BackendWork) {
    if !predicted_roi.is_valid() || !template.valid {
        return (
            None,
            BackendWork {
                active_macs: 0,
                cycles_est: 256,
            },
        );
    }

    let c0 = predicted_roi.center();
    let w = i32::from(predicted_roi.width_q16().max(4));
    let h = i32::from(predicted_roi.height_q16().max(4));
    let step_x = (w * 22 / 100).max(256);
    let step_y = (h * 22 / 100).max(256);

    let score_cand = |rect: RectQ16| -> (i32, i32) {
        let rx0 = u32::from(rect.x0_q16);
        let ry0 = u32::from(rect.y0_q16);
        let rw = u32::from(rect.width_q16().max(1));
        let rh = u32::from(rect.height_q16().max(1));
        let mut sad = 0u64;
        let mut wsum = 0u64;
        let mut py = [0i32; 16];
        let mut pcb = [0i32; 16];
        let mut pcr = [0i32; 16];
        let mut my = 0i32;
        for pr in 0..4u32 {
            for pc in 0..4u32 {
                let x_a = (rx0 + (rw * (pc * 4 + 1)) / 16).min(Q16_ONE) as u16;
                let y_a = (ry0 + (rh * (pr * 4 + 1)) / 16).min(Q16_ONE) as u16;
                let x_b = (rx0 + (rw * (pc * 4 + 3)) / 16).min(Q16_ONE) as u16;
                let y_b = (ry0 + (rh * (pr * 4 + 3)) / 16).min(Q16_ONE) as u16;
                let a = frame.sample_ycbcr_q16(x_a, y_a);
                let b = frame.sample_ycbcr_q16(x_b, y_b);
                let avg = [
                    ((i16::from(a[0]) + i16::from(b[0])) / 2) as i8,
                    ((i16::from(a[1]) + i16::from(b[1])) / 2) as i8,
                    ((i16::from(a[2]) + i16::from(b[2])) / 2) as i8,
                ];
                let idx = (pr * 4 + pc) as usize;
                py[idx] = i32::from(avg[0]);
                pcb[idx] = i32::from(avg[1]);
                pcr[idx] = i32::from(avg[2]);
                my += py[idx];
                let pw = u64::from(template.cell_weight_q8[idx]);
                if pw >= 24 {
                    let d = ycbcr_dist(avg, template.cell_ycbcr[idx]).min(160);
                    sad += pw * u64::from(d);
                    wsum += pw;
                } else {
                    let d = ycbcr_dist(avg, template.mean_ycbcr).min(160);
                    sad += 16 * u64::from(d);
                    wsum += 16;
                }
            }
        }
        let mean_sad = sad.checked_div(wsum).map_or(160, |q| q as i32);
        let mut sc = 32_767 - mean_sad * 256;
        if use_classical_cos {
            my /= 16;
            let mut raw = [0i32; EMBED_DIM];
            for i in 0..16 {
                raw[i] = (py[i] - my) * 2 + py[i] / 2;
            }
            for qr in 0..2usize {
                for qc in 0..2usize {
                    let q = qr * 2 + qc;
                    let mut scb = 0i32;
                    let mut scr = 0i32;
                    for dr in 0..2 {
                        for dc in 0..2 {
                            let p = (qr * 2 + dr) * 4 + (qc * 2 + dc);
                            scb += pcb[p];
                            scr += pcr[p];
                        }
                    }
                    raw[16 + q] = (scb / 4) * 3;
                    raw[20 + q] = (scr / 4) * 3;
                }
            }
            for k in 0..4 {
                raw[24 + k] = i32::from(template.orient_hist_q8[k]) - 64;
            }
            raw[28] = my * 2;
            raw[29] = (pcb.iter().sum::<i32>() / 16) * 4;
            raw[30] = (pcr.iter().sum::<i32>() / 16) * 4;
            if raw.iter().all(|&v| v == 0) {
                raw[31] = 32;
            }
            let emb = l2_normalize_to_q7(&raw);
            let cos = i32::from(cosine_similarity_q7_q15(&template.embed_q7, &emb));
            sc += cos / 4;
        }
        (sc, mean_sad)
    };

    let (center_sc, center_sad) = score_cand(predicted_roi);
    // If `predicted_roi` already tightly matches the locked subject (`center_sad <= 28`), only allow
    // movement if a shifted window improves strongly (eliminates jitter on stationary/dim scenes).
    let shift_hyst: i32 = if center_sad <= 28 { 4_200 } else { 2_800 };
    let mut best_rect = predicted_roi;
    let mut best_sc = center_sc;
    let mut best_sad = center_sad;

    for gy in -2i32..=2 {
        for gx in -2i32..=2 {
            if gx == 0 && gy == 0 {
                continue;
            }
            let cx = i32::from(c0.x_q16) + gx * step_x;
            let cy = i32::from(c0.y_q16) + gy * step_y;
            let cand = RectQ16::from_center_size_clamped(cx, cy, w, h, 4);
            let dist_pen = shift_hyst + (gx * gx + gy * gy) * 640;
            let (raw_sc, sad) = score_cand(cand);
            let eff_sc = raw_sc - dist_pen;
            // Also require the shifted patch itself to resemble the subject (`sad <= 56`) so a
            // partial/total occluder never kicks the box onto an unrelated background region.
            if eff_sc > best_sc && sad <= 56 {
                best_sc = eff_sc;
                best_rect = cand;
                best_sad = sad;
            }
        }
    }

    let sim_q15 = (32_767 - best_sad * 256).clamp(-32_768, 32_767) as i16;
    (
        Some((best_rect, sim_q15)),
        BackendWork {
            active_macs: 0,
            cycles_est: CYC_CLASSICAL_ROI_REFINE,
        },
    )
}
