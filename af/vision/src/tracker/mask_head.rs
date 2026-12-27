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
const CYC_TAP_TRACKABILITY_GATE: u64 = 48_000;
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

    /// Populates up to [`MAX_CANDIDATES`] verified semantic subject detections for binding a
    /// user [`super::TapRequest`] into [`super::TapRegime::SemanticTap`].
    ///
    /// Defaults to [`Self::detect_candidates`]; [`ClassicalMaskBackend`] additionally rejects
    /// unverified skin-chroma-only patches lacking both eye keypoints and an attached torso so
    /// warm-toned walls/tables/objects are never misclassified as human faces on tap.
    fn detect_candidates_for_tap(
        &mut self,
        frame: &FrameView<'_>,
        search_hint: Option<RectQ16>,
        out: &mut [SubjectCandidate; MAX_CANDIDATES],
    ) -> Result<(usize, BackendWork), TrackerError> {
        self.detect_candidates(frame, search_hint, out)
    }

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
/// with 2D response-surface Peak-to-Sidelobe Ratio (`PSR`) & second-peak uniqueness gating,
/// quadratic displacement prior, and fixed box dimensions (zero `±6%` scale random-walk).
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

    // Reject translation search on featureless / low-spatial-structure templates (prevents noise
    // skating when `refine_roi_classical` is called directly on uniform walls or mild gradients).
    if !template_has_2d_cell_variation(template) {
        let sim_q15 = template.cosine_sim_q15(&template.embed_q7);
        return (
            Some((predicted_roi, sim_q15)),
            BackendWork {
                active_macs: 0,
                cycles_est: 1_024,
            },
        );
    }

    // Search +/- 0.48 box widths on a 5x5 coarse grid (covers walking & residual hand shake
    // without leaping onto distant background or adjacent repeating windows).
    let step_x = (w * 24 / 100).max(256);
    let step_y = (h * 24 / 100).max(256);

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
        let mut mcb = 0i32;
        let mut mcr = 0i32;
        let mut mw_tot = 0i32;
        for pr in 0..4u32 {
            for pc in 0..4u32 {
                // Aligned 2x2 quad average per patch (64 anti-aliased taps total), matching the
                // spatial support of `build_template_from_mask` without diagonal aliasing.
                let x_a = (rx0 + (rw * (pc * 4 + 1)) / 16).min(Q16_ONE) as u16;
                let y_a = (ry0 + (rh * (pr * 4 + 1)) / 16).min(Q16_ONE) as u16;
                let x_b = (rx0 + (rw * (pc * 4 + 3)) / 16).min(Q16_ONE) as u16;
                let y_b = (ry0 + (rh * (pr * 4 + 3)) / 16).min(Q16_ONE) as u16;
                let p00 = frame.sample_ycbcr_q16(x_a, y_a);
                let p10 = frame.sample_ycbcr_q16(x_b, y_a);
                let p01 = frame.sample_ycbcr_q16(x_a, y_b);
                let p11 = frame.sample_ycbcr_q16(x_b, y_b);
                let avg = [
                    ((i16::from(p00[0])
                        + i16::from(p10[0])
                        + i16::from(p01[0])
                        + i16::from(p11[0]))
                        / 4) as i8,
                    ((i16::from(p00[1])
                        + i16::from(p10[1])
                        + i16::from(p01[1])
                        + i16::from(p11[1]))
                        / 4) as i8,
                    ((i16::from(p00[2])
                        + i16::from(p10[2])
                        + i16::from(p01[2])
                        + i16::from(p11[2]))
                        / 4) as i8,
                ];
                let idx = (pr * 4 + pc) as usize;
                py[idx] = i32::from(avg[0]);
                pcb[idx] = i32::from(avg[1]);
                pcr[idx] = i32::from(avg[2]);
                let pw = i32::from(template.cell_weight_q8[idx]);
                if pw >= 16 {
                    my += pw * py[idx];
                    mcb += pw * pcb[idx];
                    mcr += pw * pcr[idx];
                    mw_tot += pw;
                    // Truncated robust L1 (caps contribution of a single fence bar).
                    let d = ycbcr_dist(avg, template.cell_ycbcr[idx]).min(140);
                    sad += (pw as u64) * u64::from(d);
                    wsum += pw as u64;
                }
            }
        }
        if mw_tot > 0 {
            my /= mw_tot;
            mcb /= mw_tot;
            mcr /= mw_tot;
        } else {
            my = py.iter().sum::<i32>() / 16;
            mcb = pcb.iter().sum::<i32>() / 16;
            mcr = pcr.iter().sum::<i32>() / 16;
        }

        // Compute candidate's own 4-bin orientation + texture density on the 4x4 grid (never
        // copying `template.orient_hist_q8` verbatim or zeroing `raw[31]`).
        let mut ohist = [0u32; 4];
        for r in 0..4usize {
            let ru = r.saturating_sub(1);
            let rd = (r + 1).min(3);
            for c in 0..4usize {
                let cl = c.saturating_sub(1);
                let cr = (c + 1).min(3);
                let ax = (py[r * 4 + cr] - py[r * 4 + cl]).abs();
                let ay = (py[rd * 4 + c] - py[ru * 4 + c]).abs();
                let mag = ax + ay;
                if mag >= 8 {
                    let ad1 = ((py[rd * 4 + cr] - py[ru * 4 + cl]).abs() * 181) >> 8;
                    let ad2 = ((py[rd * 4 + cl] - py[ru * 4 + cr]).abs() * 181) >> 8;
                    let (mut bv, mut bk) = (ax, 0usize);
                    if ay > bv {
                        bv = ay;
                        bk = 1;
                    }
                    if ad1 > bv {
                        bv = ad1;
                        bk = 2;
                    }
                    if ad2 > bv {
                        bk = 3;
                    }
                    let ew = u32::from(template.cell_weight_q8[r * 4 + c].max(16));
                    ohist[bk] += ew * (mag.min(255) as u32);
                }
            }
        }
        let osum: u32 = ohist.iter().sum();

        let mut raw = [0i32; EMBED_DIM];
        for i in 0..16 {
            raw[i] = (py[i] - my) * 2 + py[i] / 2;
        }
        for qr in 0..2usize {
            for qc in 0..2usize {
                let q = qr * 2 + qc;
                let mut scb = 0i32;
                let mut scr = 0i32;
                let mut cnt = 0i32;
                for dr in 0..2 {
                    for dc in 0..2 {
                        let p = (qr * 2 + dr) * 4 + (qc * 2 + dc);
                        if template.cell_weight_q8[p] >= 16 {
                            scb += pcb[p];
                            scr += pcr[p];
                            cnt += 1;
                        }
                    }
                }
                let (qcb, qcr) = if cnt > 0 {
                    (scb / cnt, scr / cnt)
                } else {
                    (0, 0)
                };
                raw[16 + q] = qcb * 3;
                raw[20 + q] = qcr * 3;
            }
        }
        for k in 0..4 {
            let q = if osum > 0 {
                ((u64::from(ohist[k]) * 255 + u64::from(osum) / 2) / u64::from(osum)).min(255)
                    as i32
            } else {
                0
            };
            raw[24 + k] = q - 64;
        }
        raw[28] = my * 2;
        raw[29] = mcb * 4;
        raw[30] = mcr * 4;
        let tex = if mw_tot > 0 {
            (((osum / (mw_tot as u32).max(1)).min(127)) as i32) - 32
        } else {
            0
        };
        raw[31] = tex * 2;
        if raw.iter().all(|&v| v == 0) {
            raw[31] = 32;
        }
        let emb = l2_normalize_to_q7(&raw);
        let cos = i32::from(cosine_similarity_q7_q15(&template.embed_q7, &emb));
        let mean_sad = sad.checked_div(wsum).map_or(140, |q| q as i32);
        (cos - mean_sad * 220, mean_sad)
    };

    let mut raw_grid = [i32::MIN; 25];
    let mut valid_grid = [false; 25];
    let (center_raw, center_sad) = score_cand(predicted_roi);
    raw_grid[12] = center_raw;
    valid_grid[12] = true;

    let mut best_gx = 0i32;
    let mut best_gy = 0i32;
    let mut best_rect = predicted_roi;
    let mut best_pen_score = center_raw;
    let mut best_raw_score = center_raw;
    let mut best_sad = center_sad;
    let shift_margin = if center_sad <= 18 { 1_760 } else { 1_320 };

    for gy in -2i32..=2 {
        for gx in -2i32..=2 {
            if gx == 0 && gy == 0 {
                continue;
            }
            let cx = i32::from(c0.x_q16) + gx * step_x;
            let cy = i32::from(c0.y_q16) + gy * step_y;
            let cand = RectQ16::from_center_size_clamped(cx, cy, w, h, 4);
            if cand == predicted_roi {
                continue;
            }
            let (raw_sc, sad) = score_cand(cand);
            let gidx = ((gy + 2) * 5 + (gx + 2)) as usize;
            raw_grid[gidx] = raw_sc;
            valid_grid[gidx] = true;
            let motion_pen = shift_margin + (gx * gx + gy * gy) * 440;
            let pen_sc = raw_sc - motion_pen;
            if pen_sc > best_pen_score && sad <= 52 {
                best_pen_score = pen_sc;
                best_raw_score = raw_sc;
                best_sad = sad;
                best_gx = gx;
                best_gy = gy;
                best_rect = cand;
            }
        }
    }

    // Peak-to-Sidelobe Ratio (`PSR`) & 2D second-peak uniqueness gate: reject non-zero coarse
    // shifts whenever a non-adjacent grid offset or orthogonal 1D-edge neighbor ties the peak.
    if (best_gx != 0 || best_gy != 0)
        && !grid5_peak_is_unique(&raw_grid, &valid_grid, best_gx, best_gy, 2_400, 176)
    {
        best_gx = 0;
        best_gy = 0;
        best_rect = predicted_roi;
        best_pen_score = center_raw;
        best_raw_score = center_raw;
        best_sad = center_sad;
    }

    // Fine half-step translation refinement (only after a verified unique coarse shift, or when
    // all 4 cardinal neighbors show a strict 2D peak significantly above noise; zero scale walk).
    if best_gx != 0 || best_gy != 0 {
        let bc = best_rect.center();
        let fine_x = (step_x / 2).max(64);
        let fine_y = (step_y / 2).max(64);
        let mut fine_best_rect = best_rect;
        let mut fine_best_pen = best_pen_score;
        let mut fine_best_raw = best_raw_score;
        let mut fine_best_sad = best_sad;
        for (dx, dy) in [(-fine_x, 0), (fine_x, 0), (0, -fine_y), (0, fine_y)] {
            let cand = RectQ16::from_center_size_clamped(
                i32::from(bc.x_q16) + dx,
                i32::from(bc.y_q16) + dy,
                w,
                h,
                4,
            );
            let (raw_sc, sad) = score_cand(cand);
            let tot_dx = i64::from(cand.center().x_q16) - i64::from(c0.x_q16);
            let tot_dy = i64::from(cand.center().y_q16) - i64::from(c0.y_q16);
            let qx = (tot_dx * tot_dx * 440) / i64::from(step_x).pow(2).max(1);
            let qy = (tot_dy * tot_dy * 440) / i64::from(step_y).pow(2).max(1);
            let pen_sc = raw_sc - shift_margin - ((qx + qy).min(20_000) as i32);
            if pen_sc > fine_best_pen + 220 && sad <= 52 {
                fine_best_pen = pen_sc;
                fine_best_raw = raw_sc;
                fine_best_sad = sad;
                fine_best_rect = cand;
            }
        }
        best_rect = fine_best_rect;
        best_raw_score = fine_best_raw;
        let _ = fine_best_sad;
    }

    let sim_q15 = best_raw_score.clamp(-32_767, 32_767) as i16;
    (
        Some((best_rect, sim_q15)),
        BackendWork {
            active_macs: 0,
            cycles_est: CYC_CLASSICAL_ROI_REFINE,
        },
    )
}

/// Checks that `template`'s obstacle-rejected `4×4` spatial cells exhibit meaningful gradient
/// variation along BOTH horizontal and vertical axes (rejects uniform patches and 1D stripes/edges).
fn template_has_2d_cell_variation(tpl: &AppearanceTemplate) -> bool {
    let mut hx = 0u32;
    let mut hy = 0u32;
    let mut nx = 0u32;
    let mut ny = 0u32;
    for r in 0..4usize {
        for c in 0..3usize {
            let a = r * 4 + c;
            let b = a + 1;
            if tpl.cell_weight_q8[a] >= 24 && tpl.cell_weight_q8[b] >= 24 {
                let d = ycbcr_dist(tpl.cell_ycbcr[a], tpl.cell_ycbcr[b]).saturating_sub(8);
                hx += d * d;
                nx += 1;
            }
        }
    }
    for r in 0..3usize {
        for c in 0..4usize {
            let a = r * 4 + c;
            let b = a + 4;
            if tpl.cell_weight_q8[a] >= 24 && tpl.cell_weight_q8[b] >= 24 {
                let d = ycbcr_dist(tpl.cell_ycbcr[a], tpl.cell_ycbcr[b]).saturating_sub(8);
                hy += d * d;
                ny += 1;
            }
        }
    }
    // Note: bounded single-color objects filling a tight `TapRequest::Box` rely on their exterior
    // boundary contrast (`depth_continuity_q8 >= 120` or frame-level contrast during scoring).
    if nx == 0 || ny == 0 {
        return false;
    }
    let vx = hx / nx;
    let vy = hy / ny;
    (vx >= 18 && vy >= 18) || tpl.depth_continuity_q8 >= 136
}

/// Verifies that `(best_gx, best_gy)` on a `5×5` response surface (`gx, gy in -2..=2`) is an
/// unambiguous 2D peak: exceeds every non-adjacent sidelobe (`max(|dx|,|dy|) >= 2`) by at least
/// `min_gap` and `min_psr_gap_q8 / 256` sidelobe standard deviations, and drops along both axes
/// (rejecting flat surfaces, 1D edges, and repeating periodic lattices).
fn grid5_peak_is_unique(
    raw: &[i32; 25],
    valid: &[bool; 25],
    best_gx: i32,
    best_gy: i32,
    min_gap: i32,
    min_psr_gap_q8: i64,
) -> bool {
    let bidx = ((best_gy + 2) * 5 + (best_gx + 2)) as usize;
    if !valid[bidx] {
        return false;
    }
    let s_best = i64::from(raw[bidx]);
    let mut second = i64::MIN;
    let mut sum = 0i64;
    let mut sum_sq = 0i128;
    let mut cnt = 0i64;
    for gy in -2i32..=2 {
        for gx in -2i32..=2 {
            let idx = ((gy + 2) * 5 + (gx + 2)) as usize;
            if !valid[idx] {
                continue;
            }
            if (gx - best_gx).abs().max((gy - best_gy).abs()) >= 2 {
                let s = i64::from(raw[idx]);
                if s > second {
                    second = s;
                }
                sum += s;
                sum_sq += i128::from(s) * i128::from(s);
                cnt += 1;
            }
        }
    }
    if cnt < 4 {
        return false;
    }
    let gap = s_best - second;
    if gap < i64::from(min_gap) {
        return false;
    }
    let mean = sum / cnt;
    let var = (sum_sq / i128::from(cnt) - i128::from(mean) * i128::from(mean)).max(0) as u128;
    let std_s = (var.isqrt() as i64).max(512);
    if gap * 256 < min_psr_gap_q8 * std_s {
        return false;
    }

    // Orthogonal 1D aperture-edge concavity guard: along BOTH X and Y, the response surface must
    // drop off sharply by at least `min_gap / 2` across immediate neighbors (using `min` so a true
    // 2D peak straddling halfway between two grid samples passes cleanly, while a 1D vertical or
    // horizontal edge — which stays flat across BOTH neighbors on its tangent axis — is rejected).
    let min_ortho_drop = i64::from(min_gap) / 2;
    let mut min_x_nb = i64::MAX;
    for d in [-1i32, 1] {
        let nx = best_gx + d;
        if (-2..=2).contains(&nx) {
            let idx = ((best_gy + 2) * 5 + (nx + 2)) as usize;
            if valid[idx] {
                min_x_nb = min_x_nb.min(i64::from(raw[idx]));
            }
        }
    }
    let mut min_y_nb = i64::MAX;
    for d in [-1i32, 1] {
        let ny = best_gy + d;
        if (-2..=2).contains(&ny) {
            let idx = ((ny + 2) * 5 + (best_gx + 2)) as usize;
            if valid[idx] {
                min_y_nb = min_y_nb.min(i64::from(raw[idx]));
            }
        }
    }
    if min_x_nb < i64::MAX && s_best - min_x_nb < min_ortho_drop {
        return false;
    }
    if min_y_nb < i64::MAX && s_best - min_y_nb < min_ortho_drop {
        return false;
    }
    true
}

/// Compact immutable `8×8` luma + `4×4` chroma obstacle-rejected anchor descriptor (`165` B,
/// zero heap, zero FP) captured at [`super::SubjectTracker::select_tap`] for `LandmarkTap`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct LandmarkPatch8 {
    pub y: [i8; 64],
    pub cb: [i8; 16],
    pub cr: [i8; 16],
    pub weight_q8: [u8; 64],
    pub mean_y: i8,
    pub mean_cb: i8,
    pub mean_cr: i8,
    /// Optional context collar (`0` for point taps; `32` = `12.5%` for tight box taps).
    pub collar_pad_q8: u8,
    pub valid: bool,
}

impl LandmarkPatch8 {
    pub const EMPTY: Self = Self {
        y: [0; 64],
        cb: [0; 16],
        cr: [0; 16],
        weight_q8: [0; 64],
        mean_y: 0,
        mean_cb: 0,
        mean_cr: 0,
        collar_pad_q8: 0,
        valid: false,
    };
}

/// Result of one anchored `LandmarkTap` correlation refinement step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct LandmarkRefineResult {
    pub bbox: RectQ16,
    /// Joint ZNCC (`Q15`) against the immutable `tap_anchor_patch`.
    pub anchor_zncc_q15: i16,
    /// Weighted truncated YCbCr SAD (`Q4`, `16 == 1.0 LSB`) against `tap_anchor_patch`.
    pub anchor_sad_q4: u16,
    /// Peak-uniqueness quality (`Q8 0..=255`) scaling Kalman velocity gain.
    pub uniqueness_q8: u8,
    /// `true` when the candidate shifted beyond the predicted center.
    pub moved: bool,
}

#[inline]
const fn soft_grad_deadzone(diff: i32, thr: i32) -> i32 {
    if diff > thr {
        diff - thr
    } else if diff < -thr {
        diff + thr
    } else {
        0
    }
}

/// Computes `(lambda_min, two_lambda_min, two_lambda_max, valid_samples)` of the 2D gradient
/// structure tensor over `[lo..hi)^2` of `patch` (pure 64/128-bit integer, rotationally invariant:
/// rejects flat patches, smooth gradients, and 1D vertical, horizontal, AND diagonal edges).
fn shi_tomasi_eigen_2d(
    patch: &RoiPatch32,
    obstacle: Option<&[u8; MASK_CELLS]>,
    lo: usize,
    hi: usize,
) -> (u64, u64, u64, u64) {
    const N: usize = MASK_HEAD_ROI_SIDE;
    let lo_c = lo.max(2);
    let hi_c = hi.min(N - 2);
    let mut s_xx = 0u64;
    let mut s_yy = 0u64;
    let mut s_xy = 0i64;
    let mut n = 0u64;

    for v in lo_c..hi_c {
        let mr = v >> 1;
        for u in lo_c..hi_c {
            if let Some(obs) = obstacle {
                if obs[mr * MASK_SIDE + (u >> 1)] >= 136 {
                    continue;
                }
            }
            let rm = (v - 1) * N;
            let r = v * N;
            let rp = (v + 1) * N;
            // Perpendicular [1, 2, 1]/4 Sobel smoothing suppresses high-ISO pixel shot noise on
            // dim EV -3 scenes without attenuating coherent 2D corners or object boundaries.
            let sobel_x = |ch: &[i8; N * N]| -> i32 {
                let pos = i32::from(ch[rm + u + 2])
                    + 2 * i32::from(ch[r + u + 2])
                    + i32::from(ch[rp + u + 2]);
                let neg = i32::from(ch[rm + u - 2])
                    + 2 * i32::from(ch[r + u - 2])
                    + i32::from(ch[rp + u - 2]);
                (pos - neg) / 4
            };
            let sobel_y = |ch: &[i8; N * N]| -> i32 {
                let r2p = (v + 2) * N;
                let r2m = (v - 2) * N;
                let pos = i32::from(ch[r2p + u - 1])
                    + 2 * i32::from(ch[r2p + u])
                    + i32::from(ch[r2p + u + 1]);
                let neg = i32::from(ch[r2m + u - 1])
                    + 2 * i32::from(ch[r2m + u])
                    + i32::from(ch[r2m + u + 1]);
                (pos - neg) / 4
            };
            let gx_y = soft_grad_deadzone(sobel_x(&patch.y), 12);
            let gy_y = soft_grad_deadzone(sobel_y(&patch.y), 12);
            let gx_cb = soft_grad_deadzone(sobel_x(&patch.cb), 10);
            let gy_cb = soft_grad_deadzone(sobel_y(&patch.cb), 10);
            let gx_cr = soft_grad_deadzone(sobel_x(&patch.cr), 10);
            let gy_cr = soft_grad_deadzone(sobel_y(&patch.cr), 10);

            let xx = gx_y * gx_y + ((gx_cb * gx_cb + gx_cr * gx_cr) >> 1);
            let yy = gy_y * gy_y + ((gy_cb * gy_cb + gy_cr * gy_cr) >> 1);
            let xy = gx_y * gy_y + ((gx_cb * gy_cb + gx_cr * gy_cr) >> 1);
            s_xx += xx as u64;
            s_yy += yy as u64;
            s_xy += i64::from(xy);
            n += 1;
        }
    }
    if n == 0 {
        return (0, 0, 0, 0);
    }
    let trace = s_xx + s_yy;
    let diff = s_xx.abs_diff(s_yy);
    let abs_xy = s_xy.unsigned_abs();
    let disc = (u128::from(diff) * u128::from(diff)
        + 4u128 * u128::from(abs_xy) * u128::from(abs_xy))
    .isqrt() as u64;
    let two_lmin = trace.saturating_sub(disc);
    let two_lmax = trace.saturating_add(disc);
    let lmin = two_lmin / (2 * n);
    (lmin, two_lmin, two_lmax, n)
}

/// Samples an aligned `8×8` luma + `4×4` chroma patch using identical anti-aliased sub-cell taps
/// for both anchor capture and candidate correlation (`4×4` foveated taps in the central `4×4`
/// cells for sub-2-px corner pinning, `2×2` symmetric taps on the outer ring; zero heap, zero FP).
fn sample_patch8_raw(frame: &FrameView<'_>, roi: RectQ16) -> ([i8; 64], [i8; 16], [i8; 16]) {
    let mut y = [0i8; 64];
    let mut cb_acc = [0i32; 16];
    let mut cr_acc = [0i32; 16];
    let mut q_n = [0i32; 16];

    let rx0 = u64::from(roi.x0_q16);
    let ry0 = u64::from(roi.y0_q16);
    let rw = u64::from(roi.width_q16().max(1));
    let rh = u64::from(roi.height_q16().max(1));
    let q_max = u64::from(u16::MAX);

    let mut x4 = [[0u16; 4]; 8];
    for (c, xs) in x4.iter_mut().enumerate() {
        let base = (c as u64) * 8;
        xs[0] = (rx0 + ((rw * (base + 1)) >> 6)).min(q_max) as u16;
        xs[1] = (rx0 + ((rw * (base + 3)) >> 6)).min(q_max) as u16;
        xs[2] = (rx0 + ((rw * (base + 5)) >> 6)).min(q_max) as u16;
        xs[3] = (rx0 + ((rw * (base + 7)) >> 6)).min(q_max) as u16;
    }

    for r in 0..8usize {
        let rbase = (r as u64) * 8;
        let ys = [
            (ry0 + ((rh * (rbase + 1)) >> 6)).min(q_max) as u16,
            (ry0 + ((rh * (rbase + 3)) >> 6)).min(q_max) as u16,
            (ry0 + ((rh * (rbase + 5)) >> 6)).min(q_max) as u16,
            (ry0 + ((rh * (rbase + 7)) >> 6)).min(q_max) as u16,
        ];
        for (c, xs) in x4.iter().enumerate() {
            let q = (r >> 1) * 4 + (c >> 1);
            if (2..6).contains(&r) && (2..6).contains(&c) {
                let mut y_acc = 0i32;
                for &yy in &ys {
                    for &xx in xs {
                        let p = frame.sample_ycbcr_q16(xx, yy);
                        y_acc += i32::from(p[0]);
                        cb_acc[q] += i32::from(p[1]);
                        cr_acc[q] += i32::from(p[2]);
                    }
                }
                y[r * 8 + c] = (y_acc / 16).clamp(-128, 127) as i8;
                q_n[q] += 16;
            } else {
                let a = frame.sample_ycbcr_q16(xs[1], ys[1]);
                let b = frame.sample_ycbcr_q16(xs[2], ys[1]);
                let d = frame.sample_ycbcr_q16(xs[1], ys[2]);
                let e = frame.sample_ycbcr_q16(xs[2], ys[2]);
                let y_acc = i32::from(a[0]) + i32::from(b[0]) + i32::from(d[0]) + i32::from(e[0]);
                y[r * 8 + c] = (y_acc / 4).clamp(-128, 127) as i8;
                cb_acc[q] += i32::from(a[1]) + i32::from(b[1]) + i32::from(d[1]) + i32::from(e[1]);
                cr_acc[q] += i32::from(a[2]) + i32::from(b[2]) + i32::from(d[2]) + i32::from(e[2]);
                q_n[q] += 4;
            }
        }
    }
    let mut cb = [0i8; 16];
    let mut cr = [0i8; 16];
    for q in 0..16 {
        let den = q_n[q].max(1);
        cb[q] = (cb_acc[q] / den).clamp(-128, 127) as i8;
        cr[q] = (cr_acc[q] / den).clamp(-128, 127) as i8;
    }
    (y, cb, cr)
}

fn build_landmark_patch8(
    frame: &FrameView<'_>,
    roi: RectQ16,
    mask: &SubjectMaskGrid,
    collar_pad_q8: u8,
) -> LandmarkPatch8 {
    if !roi.is_valid() {
        return LandmarkPatch8::EMPTY;
    }
    let sample_roi = if collar_pad_q8 > 0 {
        roi.expanded_q8(u16::from(collar_pad_q8))
    } else {
        roi
    };
    let (y, cb, cr) = sample_patch8_raw(frame, sample_roi);
    let mut weight_q8 = [0u8; 64];
    let mut wy = 0i32;
    let mut wtot = 0i32;

    for r in 0..8usize {
        for c in 0..8usize {
            let idx = r * 8 + c;
            let w = if collar_pad_q8 > 0 && (r == 0 || r == 7 || c == 0 || c == 7) {
                // Exterior silhouette ring on box taps anchors all 4 edges while keeping
                // interior object cells dominant if background tone shifts along the path.
                128u8
            } else {
                // Preserve full weight on BOTH sides of a 2D corner edge while suppressing thin
                // foreground obstacle wires/fence bars (`obstacle_ignore`).
                let mut clean_sum = 0u32;
                for dr in 0..2usize {
                    for dc in 0..2usize {
                        let mr = (r * 2 + dr).min(MASK_SIDE - 1);
                        let mc = (c * 2 + dc).min(MASK_SIDE - 1);
                        let obs = mask.obstacle_ignore[mr * MASK_SIDE + mc];
                        // Ignore border-bleed flags on step-edge corner flanks (`obs` only
                        // suppresses interior wire/bar/occluder cells with `obs >= 140`).
                        let on_outer = !(2..14).contains(&mr) || !(2..14).contains(&mc);
                        let pass = if !on_outer && obs >= 140 {
                            255u32.saturating_sub(u32::from(obs))
                        } else {
                            255u32
                        };
                        clean_sum += pass;
                    }
                }
                (clean_sum >> 2).min(255) as u8
            };
            weight_q8[idx] = w;
            wy += i32::from(w) * i32::from(y[idx]);
            wtot += i32::from(w);
        }
    }
    if wtot < 256 * 12 {
        return LandmarkPatch8::EMPTY;
    }

    let mut wcb = 0i32;
    let mut wcr = 0i32;
    let mut wq_tot = 0i32;
    for q in 0..16usize {
        let qr = (q / 4) * 2;
        let qc = (q % 4) * 2;
        let qw = (i32::from(weight_q8[qr * 8 + qc])
            + i32::from(weight_q8[qr * 8 + qc + 1])
            + i32::from(weight_q8[(qr + 1) * 8 + qc])
            + i32::from(weight_q8[(qr + 1) * 8 + qc + 1]))
            >> 2;
        wcb += qw * i32::from(cb[q]);
        wcr += qw * i32::from(cr[q]);
        wq_tot += qw;
    }
    let wq_den = wq_tot.max(1);
    LandmarkPatch8 {
        y,
        cb,
        cr,
        weight_q8,
        mean_y: (wy / wtot).clamp(-128, 127) as i8,
        mean_cb: (wcb / wq_den).clamp(-128, 127) as i8,
        mean_cr: (wcr / wq_den).clamp(-128, 127) as i8,
        collar_pad_q8,
        valid: true,
    }
}

/// Evaluates `(composite_score, zncc_q15, sad_q4)` between immutable `anchor` and a candidate
/// `8×8` patch using joint zero-mean normalized cross-correlation (with 4-LSB noise-variance
/// regularization) plus obstacle-weighted truncated YCbCr SAD in `Q4` (`16 == 1.0 LSB`).
fn score_patch8_against_anchor(
    anchor: &LandmarkPatch8,
    cy: &[i8; 64],
    ccb: &[i8; 16],
    ccr: &[i8; 16],
) -> (i32, i32, i32) {
    let mut wy = 0i32;
    let mut wtot = 0i32;
    for (&wq8, &yv) in anchor.weight_q8.iter().zip(cy.iter()) {
        let w = i32::from(wq8);
        wy += w * i32::from(yv);
        wtot += w;
    }
    if wtot <= 0 {
        return (-32_767, 0, 2_240);
    }
    let c_mean_y = wy / wtot;

    let mut q_w = [0i32; 16];
    let mut wcb = 0i32;
    let mut wcr = 0i32;
    let mut wq_tot = 0i32;
    for q in 0..16usize {
        let qr = (q / 4) * 2;
        let qc = (q % 4) * 2;
        let qw = (i32::from(anchor.weight_q8[qr * 8 + qc])
            + i32::from(anchor.weight_q8[qr * 8 + qc + 1])
            + i32::from(anchor.weight_q8[(qr + 1) * 8 + qc])
            + i32::from(anchor.weight_q8[(qr + 1) * 8 + qc + 1]))
            >> 2;
        q_w[q] = qw;
        wcb += qw * i32::from(ccb[q]);
        wcr += qw * i32::from(ccr[q]);
        wq_tot += qw;
    }
    let wq_den = wq_tot.max(1);
    let c_mean_cb = wcb / wq_den;
    let c_mean_cr = wcr / wq_den;

    let a_my = i32::from(anchor.mean_y);
    let a_mcb = i32::from(anchor.mean_cb);
    let a_mcr = i32::from(anchor.mean_cr);

    let mut cov = 0i64;
    let mut var_a = 0u64;
    let mut var_b = 0u64;
    let mut sad_num = 0u64;

    for r in 0..8usize {
        for c in 0..8usize {
            let i = r * 8 + c;
            let w = i64::from(anchor.weight_q8[i]);
            if w == 0 {
                continue;
            }
            let ay = i32::from(anchor.y[i]);
            let by = i32::from(cy[i]);
            let da = i64::from(ay - a_my);
            let db = i64::from(by - c_mean_y);
            cov += w * da * db;
            var_a += (w * da * da) as u64;
            var_b += (w * db * db) as u64;

            let q = (r >> 1) * 4 + (c >> 1);
            let dy = (ay - by).unsigned_abs();
            let dcb = (i32::from(anchor.cb[q]) - i32::from(ccb[q])).unsigned_abs();
            let dcr = (i32::from(anchor.cr[q]) - i32::from(ccr[q])).unsigned_abs();
            let d = (dy + ((dcb + dcr) * 3) / 4).min(140);
            sad_num += (w as u64) * u64::from(d);
        }
    }
    for q in 0..16 {
        let w4 = i64::from(q_w[q]) * 4;
        if w4 == 0 {
            continue;
        }
        let dcb_a = i64::from(i32::from(anchor.cb[q]) - a_mcb);
        let dcb_b = i64::from(i32::from(ccb[q]) - c_mean_cb);
        let dcr_a = i64::from(i32::from(anchor.cr[q]) - a_mcr);
        let dcr_b = i64::from(i32::from(ccr[q]) - c_mean_cr);
        cov += w4 * (dcb_a * dcb_b + dcr_a * dcr_b);
        var_a += (w4 * (dcb_a * dcb_a + dcr_a * dcr_a)) as u64;
        var_b += (w4 * (dcb_b * dcb_b + dcr_b * dcr_b)) as u64;
    }

    // 4-LSB noise-variance regularization suppresses spurious noise correlation on uniform patches.
    let noise_var = (wtot as u64) * 16;
    let denom = (u128::from(var_a + noise_var) * u128::from(var_b + noise_var)).isqrt() as i64;
    let zncc_q15 = if denom > 0 {
        ((i128::from(cov) * 32_767) / i128::from(denom)).clamp(-32_767, 32_767) as i32
    } else {
        0
    };
    let sad_q4 = (((sad_num << 4) + (wtot as u64) / 2) / (wtot as u64)).min(2_240) as i32;
    let composite = (zncc_q15 >> 1) + 16_384 - sad_q4 * 16;
    (composite, zncc_q15, sad_q4)
}

/// Constructs an unclipped in-bounds candidate rectangle centered at `(cx, cy)` with exact size
/// `(w, h)`, returning `None` if it would clip against `[0, Q16_ONE]` (so border clamping never
/// creates a false duplicate peak during self-autocorrelation PSR assessment).
#[inline]
fn rect_in_bounds_exact(cx: i32, cy: i32, w: i32, h: i32) -> Option<RectQ16> {
    let x0 = cx - w / 2;
    let y0 = cy - h / 2;
    let x1 = x0 + w;
    let y1 = y0 + h;
    if x0 < 0 || y0 < 0 || x1 > Q16_ONE as i32 || y1 > Q16_ONE as i32 || x1 <= x0 || y1 <= y0 {
        return None;
    }
    RectQ16::new(x0 as u16, y0 as u16, x1 as u16, y1 as u16).ok()
}

/// Returns `true` when `roi` is centered on a compact, solid 2D foreground object bounded on ALL
/// four cardinal sides (left, right, top, bottom) by contrasting ambient background across both
/// near (`0.25×` box) and outer (`0.45×` box) exterior rings (rejecting flat walls, gradients,
/// 1D edges, and thin wire/fence apertures where the same background resumes beyond the wire).
fn is_four_sided_bounded_object(frame: &FrameView<'_>, roi: RectQ16) -> bool {
    let c = roi.center();
    let cx = i32::from(c.x_q16);
    let cy = i32::from(c.y_q16);
    let hw = i32::from(roi.width_q16()) / 2;
    let hh = i32::from(roi.height_q16()) / 2;
    if hw < 256 || hh < 256 {
        return false;
    }
    // Average 5 interior samples for a noise-immune object color reference.
    let mut acc = [0i32; 3];
    for (ox, oy) in [(0, 0), (-hw / 3, 0), (hw / 3, 0), (0, -hh / 3), (0, hh / 3)] {
        let s = frame.sample_ycbcr_q16(
            (cx + ox).clamp(0, Q16_ONE as i32) as u16,
            (cy + oy).clamp(0, Q16_ONE as i32) as u16,
        );
        acc[0] += i32::from(s[0]);
        acc[1] += i32::from(s[1]);
        acc[2] += i32::from(s[2]);
    }
    let obj_col = [(acc[0] / 5) as i8, (acc[1] / 5) as i8, (acc[2] / 5) as i8];

    let dirs: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    for (dx, dy) in dirs {
        // Near ring (`1.50 * half_side = 0.25 * box` outside border) AND outer ring (`1.90 * half_side =
        // 0.45 * box` outside border) must BOTH stay in-bounds and strongly distinct from `obj_col`.
        for num in [150i32, 190i32] {
            let px = cx + (dx * hw * num) / 100;
            let py = cy + (dy * hh * num) / 100;
            if !(0..=Q16_ONE as i32).contains(&px) || !(0..=Q16_ONE as i32).contains(&py) {
                return false;
            }
            let ext = frame.sample_ycbcr_q16(px as u16, py as u16);
            if ycbcr_dist(ext, obj_col) < 38 {
                return false;
            }
        }
    }
    true
}

/// Classifies a non-semantic user tap into `LandmarkTap` (`Some(anchor_patch)`) vs. `SpotTap`
/// (`None`) using BOTH:
/// 1. A rotationally invariant 2D Shi-Tomasi minimum-eigenvalue corner check (`λ_min >= 42` and
///    `λ_min / λ_max >= 0.10`), rejecting flat walls, photon noise, smooth sky gradients, narrow
///    fence gaps, and 1D vertical/horizontal/diagonal aperture edges; AND
/// 2. A 2D spatial self-autocorrelation Peak-to-Sidelobe Ratio (`PSR`) + second-best peak margin
///    gate across `0.36..=2.16×` box shifts, rejecting periodic windows, stripes, blinds, bricks,
///    and repeating fence meshes.
pub(super) fn assess_tap_landmark(
    frame: &FrameView<'_>,
    roi: RectQ16,
    mask: &SubjectMaskGrid,
    is_point_tap: bool,
) -> (Option<LandmarkPatch8>, u8, u64) {
    if !roi.is_valid() || frame.width() < 8 || frame.height() < 8 {
        return (None, 0, 1_024);
    }

    // For point taps, reject ROIs laced with multiple thin foreground fence/branch wire cells
    // so tapping a gap through a fence pins on the gap (`SpotTap`) rather than wire crossings.
    if is_point_tap {
        let mut wire_cells = 0u32;
        for r in 2..14usize {
            for c in 2..14usize {
                if mask.obstacle_ignore[r * MASK_SIDE + c] >= 140 {
                    wire_cells += 1;
                }
            }
        }
        if wire_cells >= 22 {
            return (None, 0, 2_048);
        }
    }

    // Gate 1: Rotationally invariant 2D Shi-Tomasi minimum eigenvalue `λ_min` & isotropy ratio.
    // For point taps, first require 2D corner structure inside `roi` (including its central core);
    // if the tapped point lands dead-center on a compact object filling `roi` (bounded on all 4
    // sides by contrasting background across both near & outer rings), include its 4-edge collar
    // and still subject it to the full Gate-2 self-autocorrelation PSR uniqueness check (which
    // rejects repeating windows, tiles, and fence grids).
    let mut collar_pad_q8: u8 = if is_point_tap { 0 } else { 32 };
    let st_roi = if collar_pad_q8 > 0 {
        roi.expanded_q8(u16::from(collar_pad_q8))
    } else {
        roi
    };
    let patch = extract_roi_patch32(frame, st_roi);
    let obs_filter = if is_point_tap {
        Some(&mask.obstacle_ignore)
    } else {
        None
    };
    let (lmin, two_lmin, two_lmax, n_valid) = shi_tomasi_eigen_2d(&patch, obs_filter, 2, 30);
    let mut gate1_ok = n_valid >= 128 && lmin >= 42 && two_lmin * 100 >= two_lmax * 10;
    if gate1_ok && is_point_tap {
        // Require the tapped inner core (`~44%` of ROI width/height centered directly on the touch
        // point) to carry genuine 2D corner energy so tapping a clean background/sky gap framed by
        // flanking foreground branches or fence bars stays `SpotTap` rather than latching onto the
        // flanking wires.
        let (core_lmin, core_2min, core_2max, core_n) =
            shi_tomasi_eigen_2d(&patch, obs_filter, 9, 23);
        gate1_ok = core_n >= 48 && core_lmin >= 38 && core_2min * 100 >= core_2max * 10;
    }
    if !gate1_ok && is_point_tap && is_four_sided_bounded_object(frame, roi) {
        let col_patch = extract_roi_patch32(frame, roi.expanded_q8(56));
        let (clmin, c2min, c2max, cn) = shi_tomasi_eigen_2d(&col_patch, None, 2, 30);
        if cn >= 128 && clmin >= 64 && c2min * 100 >= c2max * 12 {
            collar_pad_q8 = 56;
            gate1_ok = true;
        }
    }
    if !gate1_ok {
        return (None, 0, CYC_TAP_TRACKABILITY_GATE / 2);
    }

    // Gate 2: 2D spatial self-autocorrelation PSR & second-best uniqueness margin.
    let anchor = build_landmark_patch8(frame, roi, mask, collar_pad_q8);
    if !anchor.valid {
        return (None, 0, CYC_TAP_TRACKABILITY_GATE / 2);
    }
    let (s0, zncc0, _) = score_patch8_against_anchor(&anchor, &anchor.y, &anchor.cb, &anchor.cr);
    // Require strong self-normalized variance (rules out low-contrast noise patches).
    if zncc0 < 27_500 || s0 < 29_500 {
        return (None, 0, CYC_TAP_TRACKABILITY_GATE / 2);
    }

    let c0 = roi.center();
    let w = i32::from(roi.width_q16().max(4));
    let h = i32::from(roi.height_q16().max(4));
    // Ensure a grid step advances by at least ~1.5 source pixels.
    let min_px_x = ((Q16_ONE as i32) / (frame.width() as i32).max(1)).max(64);
    let min_px_y = ((Q16_ONE as i32) / (frame.height() as i32).max(1)).max(64);
    let step_x = (w * 18 / 100).max(min_px_x * 3 / 2);
    let step_y = (h * 18 / 100).max(min_px_y * 3 / 2);

    let eval_offset = |gx: i32, gy: i32| -> Option<(i32, i32, i32)> {
        let cx = i32::from(c0.x_q16) + gx * step_x;
        let cy = i32::from(c0.y_q16) + gy * step_y;
        let cand = rect_in_bounds_exact(cx, cy, w, h)?;
        let s_roi = if collar_pad_q8 > 0 {
            cand.expanded_q8(u16::from(collar_pad_q8))
        } else {
            cand
        };
        let (py, pcb, pcr) = sample_patch8_raw(frame, s_roi);
        Some(score_patch8_against_anchor(&anchor, &py, &pcb, &pcr))
    };

    // (2a) Short-period aliasing & white high-ISO grain guard (`0.18x` vs `0.36x` box): catches
    // dense stripes, blinds, fine grids, tight diamond/chain-link fences, and uncorrelated dim
    // shot-noise patches (whose `0.18x`-shift ZNCC collapses while a real 2D landmark stays coherent).
    let mut max_adj_zncc = i32::MIN;
    let mut n_adj = 0u8;
    for (dx, dy) in [
        (1i32, 0i32),
        (-1, 0),
        (0, 1),
        (0, -1),
        (1, 1),
        (-1, -1),
        (1, -1),
        (-1, 1),
    ] {
        let o1 = eval_offset(dx, dy);
        if let Some((_, z1, _)) = o1 {
            if dx == 0 || dy == 0 {
                max_adj_zncc = max_adj_zncc.max(z1);
                n_adj += 1;
            }
        }
        if let (Some((_, _, sad1)), Some((_, z2, sad2))) = (o1, eval_offset(dx * 2, dy * 2)) {
            if (sad2 + 28 < sad1 && sad2 < 240) || (sad2 < 112 && z2 > 28_500) {
                return (None, 0, CYC_TAP_TRACKABILITY_GATE);
            }
        }
    }
    if n_adj > 0 && max_adj_zncc < 12_500 {
        return (None, 0, CYC_TAP_TRACKABILITY_GATE);
    }

    // (2b) Full 2D non-adjacent sidelobe surface (`0.54..=0.90x` box grid) plus 8-ray medium/wide
    // periodicity sweep (`1.08..=2.16x` box) catching repeating windows, bricks, and fence posts.
    let mut s_second = i64::MIN;
    let mut max_zncc = i32::MIN;
    let mut min_sad_q4 = i32::MAX;
    let mut sum_s = 0i64;
    let mut sum_s2 = 0i128;
    let mut n_side = 0i64;

    let mut observe = |gx: i32, gy: i32| {
        if let Some((sc, z, sad)) = eval_offset(gx, gy) {
            let s = i64::from(sc);
            if s > s_second {
                s_second = s;
            }
            if z > max_zncc {
                max_zncc = z;
            }
            if sad < min_sad_q4 {
                min_sad_q4 = sad;
            }
            sum_s += s;
            sum_s2 += i128::from(s) * i128::from(s);
            n_side += 1;
        }
    };

    for gy in -5i32..=5 {
        for gx in -5i32..=5 {
            if gx.abs().max(gy.abs()) < 3 {
                continue;
            }
            observe(gx, gy);
        }
    }
    for k in 6i32..=12 {
        for (dx, dy) in [
            (k, 0),
            (-k, 0),
            (0, k),
            (0, -k),
            (k, k),
            (-k, -k),
            (k, -k),
            (-k, k),
        ] {
            observe(dx, dy);
        }
    }

    if n_side < 8 {
        return (None, 0, CYC_TAP_TRACKABILITY_GATE);
    }

    let s0_i64 = i64::from(s0);
    let peak_gap = s0_i64 - s_second;
    let mean_s = sum_s / n_side;
    let mean_gap = s0_i64 - mean_s;
    let var_s =
        (sum_s2 / i128::from(n_side) - i128::from(mean_s) * i128::from(mean_s)).max(0) as u128;
    let std_s = (var_s.isqrt() as i64).max(512);

    let psr_mean_q8 = (mean_gap * 256) / std_s;
    let psr_gap_q8 = (peak_gap * 256) / std_s;

    // Require strict peak separation, non-trivial SAD in every direction, bounded non-adjacent
    // ZNCC, and high PSR (both above mean and above second-best non-adjacent peak).
    if peak_gap < 5_600
        || min_sad_q4 < 168
        || max_zncc > 24_800
        || psr_mean_q8 < 540
        || psr_gap_q8 < 270
    {
        return (None, 0, CYC_TAP_TRACKABILITY_GATE);
    }

    let uniq_from_gap = ((peak_gap * 200) / 14_000).clamp(96, 255);
    let uniq_from_psr = (psr_gap_q8 / 3).clamp(96, 255);
    let uniq_q8 = ((uniq_from_gap + uniq_from_psr) / 2).clamp(96, 255) as u8;
    (Some(anchor), uniq_q8, CYC_TAP_TRACKABILITY_GATE)
}

/// Anchored coarse-to-fine local correlation tracker for [`super::TapRegime::LandmarkTap`].
///
/// Blends the immutable `tap_anchor_patch` (`65%`, preventing cumulative template walk) with the
/// drift-clamped working `work_template` (`35%`), enforces fixed `[w, h]` dimensions (`0` scale
/// breathing), quadratic displacement prior, 5×5 PSR peak uniqueness, and immutable anchor floor.
pub(super) fn refine_landmark_anchored(
    frame: &FrameView<'_>,
    predicted_roi: RectQ16,
    fixed_size_q16: [u16; 2],
    anchor: &LandmarkPatch8,
    work_template: &AppearanceTemplate,
) -> (LandmarkRefineResult, BackendWork) {
    let w = i32::from(fixed_size_q16[0].max(4));
    let h = i32::from(fixed_size_q16[1].max(4));
    let c0 = predicted_roi.center();
    let base_roi =
        RectQ16::from_center_size_clamped(i32::from(c0.x_q16), i32::from(c0.y_q16), w, h, 4);

    if !predicted_roi.is_valid() || !anchor.valid {
        return (
            LandmarkRefineResult {
                bbox: base_roi,
                anchor_zncc_q15: 0,
                anchor_sad_q4: 2_240,
                uniqueness_q8: 0,
                moved: false,
            },
            BackendWork {
                active_macs: 0,
                cycles_est: 256,
            },
        );
    }

    let pad = u16::from(anchor.collar_pad_q8);
    let score_rect = |rect: RectQ16| -> (i32, i32, i32) {
        let s_roi = if pad > 0 { rect.expanded_q8(pad) } else { rect };
        let (py, pcb, pcr) = sample_patch8_raw(frame, s_roi);
        let (anc_sc, anc_zncc, anc_sad_q4) = score_patch8_against_anchor(anchor, &py, &pcb, &pcr);
        // Use 100% immutable `anchor` on high-fidelity matches (`anc_zncc >= 22_000`) for
        // sub-pixel zero-drift corner pinning; blend in 30% drift-clamped `work_template` only
        // when moderate rotation/illumination change reduces `anc_zncc` below `22_000`.
        if !work_template.valid || pad > 0 || anc_zncc >= 22_000 {
            return (anc_sc, anc_zncc, anc_sad_q4);
        }
        // Pool 8x8 -> 4x4 luma + existing 4x4 chroma for the 35% working-template blend.
        let mut wsad = 0u64;
        let mut wsum = 0u64;
        for q in 0..16usize {
            let pw = u64::from(work_template.cell_weight_q8[q]);
            if pw >= 24 {
                let qr = (q / 4) * 2;
                let qc = (q % 4) * 2;
                let qy = ((i32::from(py[qr * 8 + qc])
                    + i32::from(py[qr * 8 + qc + 1])
                    + i32::from(py[(qr + 1) * 8 + qc])
                    + i32::from(py[(qr + 1) * 8 + qc + 1]))
                    / 4) as i8;
                let d = ycbcr_dist([qy, pcb[q], pcr[q]], work_template.cell_ycbcr[q]).min(140);
                wsad += pw * u64::from(d);
                wsum += pw;
            }
        }
        let work_sc = ((wsad << 4) + wsum / 2)
            .checked_div(wsum)
            .map_or(anc_sc, |wsad_q4| 32_767 - (wsad_q4 as i32) * 16);
        let blended = ((anc_sc * 13) + (work_sc * 7)) / 20;
        (blended, anc_zncc, anc_sad_q4)
    };

    let min_px_x = ((Q16_ONE as i32) / (frame.width() as i32).max(1)).max(64);
    let min_px_y = ((Q16_ONE as i32) / (frame.height() as i32).max(1)).max(64);
    let step_x = (w * 22 / 100).max(min_px_x * 2);
    let step_y = (h * 22 / 100).max(min_px_y * 2);
    let sx2 = i64::from(step_x).saturating_mul(i64::from(step_x)).max(1);
    let sy2 = i64::from(step_y).saturating_mul(i64::from(step_y)).max(1);
    let quad_prior = |rect: RectQ16| -> i32 {
        let rc = rect.center();
        let dx = i64::from(rc.x_q16) - i64::from(c0.x_q16);
        let dy = i64::from(rc.y_q16) - i64::from(c0.y_q16);
        (((dx * dx * 380) / sx2) + ((dy * dy * 380) / sy2)).min(24_000) as i32
    };

    // Immutable anchor drift clamp: never accept a shifted candidate that wandered off the
    // original tapped 2D landmark onto an unrelated surface.
    const ANCHOR_MIN_ZNCC_Q15: i32 = 13_500;
    const ANCHOR_MAX_SAD_Q4: i32 = 608; // 38.0 LSB
    const COARSE_CENTER_MARGIN: i32 = 1_120; // ~4.4 LSB net improvement above noise
    const FINE_FROM_REST_MARGIN: i32 = 280; // ~6σ over 384-tap foveated patch8, sub-2-px pan lock

    let (center_sc, center_zncc, center_sad_q4) = score_rect(base_roi);
    let mut raw_grid = [i32::MIN; 25];
    let mut valid_grid = [false; 25];
    raw_grid[12] = center_sc;
    valid_grid[12] = true;

    let mut best_gx = 0i32;
    let mut best_gy = 0i32;
    let mut best_rect = base_roi;
    let mut best_raw = center_sc;
    let mut best_pen = center_sc;
    let mut best_zncc = center_zncc;
    let mut best_sad_q4 = center_sad_q4;

    for gy in -2i32..=2 {
        for gx in -2i32..=2 {
            if gx == 0 && gy == 0 {
                continue;
            }
            let cx = i32::from(c0.x_q16) + gx * step_x;
            let cy = i32::from(c0.y_q16) + gy * step_y;
            let cand = RectQ16::from_center_size_clamped(cx, cy, w, h, 4);
            if cand == base_roi {
                continue;
            }
            let (raw_sc, zncc, sad_q4) = score_rect(cand);
            let idx = ((gy + 2) * 5 + (gx + 2)) as usize;
            raw_grid[idx] = raw_sc;
            valid_grid[idx] = true;
            if zncc < ANCHOR_MIN_ZNCC_Q15 || sad_q4 > ANCHOR_MAX_SAD_Q4 {
                continue;
            }
            let pen_sc = raw_sc - COARSE_CENTER_MARGIN - quad_prior(cand);
            if pen_sc > best_pen {
                best_pen = pen_sc;
                best_raw = raw_sc;
                best_zncc = zncc;
                best_sad_q4 = sad_q4;
                best_gx = gx;
                best_gy = gy;
                best_rect = cand;
            }
        }
    }

    // Enforce 5x5 peak uniqueness + PSR before accepting a coarse shift.
    let mut coarse_moved = best_gx != 0 || best_gy != 0;
    if coarse_moved && !grid5_peak_is_unique(&raw_grid, &valid_grid, best_gx, best_gy, 2_200, 168) {
        coarse_moved = false;
        best_gx = 0;
        best_gy = 0;
        best_rect = base_roi;
        best_raw = center_sc;
        best_zncc = center_zncc;
        best_sad_q4 = center_sad_q4;
    }

    // Compute uniqueness_q8 from the 5x5 response gap around `(best_gx, best_gy)`.
    let mut second_raw = i32::MIN;
    for gy in -2i32..=2 {
        for gx in -2i32..=2 {
            let idx = ((gy + 2) * 5 + (gx + 2)) as usize;
            if valid_grid[idx] && (gx - best_gx).abs().max((gy - best_gy).abs()) >= 2 {
                second_raw = second_raw.max(raw_grid[idx]);
            }
        }
    }
    let gap = if second_raw > i32::MIN {
        (best_raw - second_raw).max(0)
    } else {
        0
    };
    let uniqueness_q8 = if gap < 2_000 {
        0
    } else {
        (((gap - 2_000) * 255) / 9_000).clamp(32, 255) as u8
    };

    // Hierarchical 3-level 3x3 fine refinement (`step/2 -> step/4 -> ~1 px`) for sub-2-px
    // landmark tracking accuracy under smooth motion/pan while holding 0.0 px on static corners.
    if uniqueness_q8 >= 48 {
        let mut moved = coarse_moved;
        let mut fx = (step_x / 2).max(min_px_x);
        let mut fy = (step_y / 2).max(min_px_y);
        for level in 0..4u8 {
            let bc = best_rect.center();
            let mut lvl_rect = best_rect;
            let mut lvl_raw = best_raw;
            let mut lvl_pen = if moved {
                best_raw - quad_prior(best_rect)
            } else {
                center_sc
            };
            let mut lvl_zncc = best_zncc;
            let mut lvl_sad = best_sad_q4;
            let mut lvl_moved = moved;

            for dy_s in -1i32..=1 {
                for dx_s in -1i32..=1 {
                    if dx_s == 0 && dy_s == 0 {
                        continue;
                    }
                    let cand = RectQ16::from_center_size_clamped(
                        i32::from(bc.x_q16) + dx_s * fx,
                        i32::from(bc.y_q16) + dy_s * fy,
                        w,
                        h,
                        4,
                    );
                    if cand == best_rect {
                        continue;
                    }
                    let (raw_sc, zncc, sad_q4) = score_rect(cand);
                    if zncc < ANCHOR_MIN_ZNCC_Q15 || sad_q4 > ANCHOR_MAX_SAD_Q4 {
                        continue;
                    }
                    let qp = quad_prior(cand);
                    if moved {
                        let cand_pen = raw_sc - qp;
                        if cand_pen > lvl_pen + 110 {
                            lvl_pen = cand_pen;
                            lvl_raw = raw_sc;
                            lvl_zncc = zncc;
                            lvl_sad = sad_q4;
                            lvl_rect = cand;
                        }
                    } else if zncc >= 16_000 && sad_q4 <= 544 {
                        let cand_pen = raw_sc - qp - FINE_FROM_REST_MARGIN;
                        if cand_pen > lvl_pen {
                            lvl_pen = cand_pen;
                            lvl_raw = raw_sc;
                            lvl_zncc = zncc;
                            lvl_sad = sad_q4;
                            lvl_rect = cand;
                            lvl_moved = true;
                        }
                    }
                }
            }

            // When breaking out of rest on a fine step, verify 2D axial localization along both
            // X and Y (using at least a 2-source-pixel probe so sub-pixel steps are not starved
            // by integer pixel rounding, while a 1D edge remains flat on its tangent axis).
            if !moved && lvl_moved {
                let lc = lvl_rect.center();
                let ax = fx.max(min_px_x * 2);
                let ay = fy.max(min_px_y * 2);
                let x_l = score_rect(RectQ16::from_center_size_clamped(
                    i32::from(lc.x_q16) - ax,
                    i32::from(lc.y_q16),
                    w,
                    h,
                    4,
                ))
                .0;
                let x_r = score_rect(RectQ16::from_center_size_clamped(
                    i32::from(lc.x_q16) + ax,
                    i32::from(lc.y_q16),
                    w,
                    h,
                    4,
                ))
                .0;
                let y_u = score_rect(RectQ16::from_center_size_clamped(
                    i32::from(lc.x_q16),
                    i32::from(lc.y_q16) - ay,
                    w,
                    h,
                    4,
                ))
                .0;
                let y_d = score_rect(RectQ16::from_center_size_clamped(
                    i32::from(lc.x_q16),
                    i32::from(lc.y_q16) + ay,
                    w,
                    h,
                    4,
                ))
                .0;
                let drop_x = lvl_raw - x_l.min(x_r);
                let drop_y = lvl_raw - y_u.min(y_d);
                if drop_x < 340 || drop_y < 340 {
                    lvl_moved = false;
                    lvl_rect = best_rect;
                    lvl_raw = best_raw;
                    lvl_zncc = best_zncc;
                    lvl_sad = best_sad_q4;
                }
            }

            best_rect = lvl_rect;
            best_raw = lvl_raw;
            best_zncc = lvl_zncc;
            best_sad_q4 = lvl_sad;
            moved = lvl_moved;

            if level < 3 {
                let nfx = (fx / 2).max(min_px_x.min(128));
                let nfy = (fy / 2).max(min_px_y.min(128));
                if nfx == fx && nfy == fy {
                    break;
                }
                fx = nfx;
                fy = nfy;
            }
        }
    }

    let moved = best_rect != base_roi;
    (
        LandmarkRefineResult {
            bbox: best_rect,
            anchor_zncc_q15: best_zncc.clamp(-32_767, 32_767) as i16,
            anchor_sad_q4: best_sad_q4.clamp(0, 2_240) as u16,
            uniqueness_q8,
            moved,
        },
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

    fn detect_candidates_for_tap(
        &mut self,
        frame: &FrameView<'_>,
        _search_hint: Option<RectQ16>,
        out: &mut [SubjectCandidate; MAX_CANDIDATES],
    ) -> Result<(usize, BackendWork), TrackerError> {
        let mut work = BackendWork::default();
        let mut count = 0usize;
        let mut from_neural = false;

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
            from_neural = count > 0;
            let ph_macs = person_head::total_macs();
            let ph_cyc = ceil_mcyc(ph_macs, 620) + CYC_PERSON_HEAD_DECODE + 180_000;
            work = work.add(BackendWork {
                active_macs: ph_macs,
                cycles_est: ph_cyc,
            });
        }

        if count == 0 && self.enable_classical_portrait_detect {
            count = detect_skin_portraits_classical(frame, out);
            work = work.add(BackendWork {
                active_macs: 0,
                cycles_est: CYC_CLASSICAL_DETECT_32X24,
            });
        }

        // Refine candidate eyes (on all fallback skin blobs so multi-portrait scenes remain
        // verified; top-2 on neural `PersonHead-Nano` to preserve bounded detect latency).
        let eye_cap = if from_neural { 2 } else { count };
        for cand in out.iter_mut().take(eye_cap) {
            if matches!(cand.kind, TargetKind::Face | TargetKind::Head) {
                let ew = self.populate_candidate_eyes(frame, cand)?;
                work = work.add(ew);
            }
        }

        // For classical skin-chroma-only hits, require structural portrait confirmation (at least
        // one ocular landmark OR an attached contrasting torso) so warm-toned walls, wood tables,
        // and beige boxes never hallucinate `SemanticTap(Face)` on tap.
        if !from_neural {
            let mut kept = 0usize;
            for i in 0..count {
                let c = out[i];
                if c.left_eye.is_some() || c.right_eye.is_some() || c.person_box.is_some() {
                    out[kept] = c;
                    kept += 1;
                }
            }
            for slot in out.iter_mut().take(count).skip(kept) {
                *slot = SubjectCandidate::EMPTY;
            }
            count = kept;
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
    let mut raw_grid = [i32::MIN; 25];
    let mut valid_grid = [false; 25];
    raw_grid[12] = center_sc;
    valid_grid[12] = true;
    // If `predicted_roi` already tightly matches the locked subject (`center_sad <= 28`), only allow
    // movement if a shifted window improves strongly (eliminates jitter on stationary/dim scenes).
    let shift_hyst: i32 = if center_sad <= 28 { 4_200 } else { 2_800 };
    let mut best_gx = 0i32;
    let mut best_gy = 0i32;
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
            if cand == predicted_roi {
                continue;
            }
            let dist_pen = shift_hyst + (gx * gx + gy * gy) * 640;
            let (raw_sc, sad) = score_cand(cand);
            let idx = ((gy + 2) * 5 + (gx + 2)) as usize;
            raw_grid[idx] = raw_sc;
            valid_grid[idx] = true;
            let eff_sc = raw_sc - dist_pen;
            // Also require the shifted patch itself to resemble the subject (`sad <= 56`) so a
            // partial/total occluder never kicks the box onto an unrelated background region.
            if eff_sc > best_sc && sad <= 56 {
                best_sc = eff_sc;
                best_gx = gx;
                best_gy = gy;
                best_rect = cand;
                best_sad = sad;
            }
        }
    }

    if (best_gx != 0 || best_gy != 0)
        && !grid5_peak_is_unique(&raw_grid, &valid_grid, best_gx, best_gy, 2_400, 176)
    {
        best_rect = predicted_roi;
        best_sad = center_sad;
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
