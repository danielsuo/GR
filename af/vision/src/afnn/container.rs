//! Compact, validated, `#![no_std]`, zero-heap, zero-`unsafe` `AFNN` v1 binary
//! model & Sparse-MoE bank container and arena executor.
//!
//! # Wire format (little-endian, all table/payload/arena offsets 8-byte aligned)
//! - `[0..64]`: [`AfnnHeader`] (`magic = b"AFNN"`, `version = 1`, IEEE 802.3
//!   `crc32` at `[12..16]` covering `[0..12] || [0,0,0,0] || [16..total_bytes]`).
//! - Tensor table: `num_tensors * 16` bytes ([`TensorDesc`]).
//! - Layer table: `num_layers * 48` bytes ([`LayerDesc`]).
//! - Expert-slot table: `num_expert_slots * 16` bytes ([`ExpertSlot`]).
//! - Payload: `[payload_offset..total_bytes]`, 8-byte-aligned router & layer
//!   parameter blobs (every sub-section padded up to an 8-byte boundary).
//!
//! # Validation guarantees
//! [`AfnnModel::parse`] rejects bad magic/version/CRC32, truncated or oversized
//! buffers, `total_bytes + arena_bytes + delta_cache_bytes > 80 MiB`, unaligned
//! buffers/offsets, arena overflows, tensor/scratch overlaps, OOB tensor/expert
//! indices, non-monotonic or OOB BCSR metadata, OOB `ShiftConv` offsets, and
//! out-of-range weights/LUTs/shifts with a typed [`AfnnError`] — zero
//! `unwrap()`, zero panic, and zero `unsafe`.

#![forbid(unsafe_code)]

use core::ops::Range;

use super::kernels::{
    self, DwPadShape, GemmShape, GyroWarpCfg, K1Shape, K7aShape, LutGemmShape, MoeRouterCfg,
    Rq16Slice, WinoShape,
};
use super::ops::{
    self, Activation, ActivationKind, BinaryQuant, Conv2dSpec, DeltaCacheState, DeltaDecision,
    DeltaFrameReq, KeyframeReason, PadSpec, PoolKind, PoolSpec, Rq32Slice, UpsampleKind,
    UpsampleSpec,
};
use super::{
    align_up8, check_add, check_len, check_mul, read_i16_le, read_i32_le, read_u16_le, read_u32_le,
    write_i32_le, AfnnError, AFNN_ALIGN, AFNN_CAMERA_ID_ANY, AFNN_MAGIC, AFNN_MAX_RAM_BYTES,
    AFNN_VERSION, DELTA_DIRTY_KEYFRAME_PCT, Q7_SYM_MAX, Q7_SYM_MIN, W4_MAX, W4_MIN, W5_MAX, W5_MIN,
};

/// Fixed byte size of the `AFNN` v1 header.
pub const AFNN_HEADER_BYTES: usize = 64;
/// Fixed byte size of one [`TensorDesc`] entry.
pub const AFNN_TENSOR_BYTES: usize = 16;
/// Fixed byte size of one [`LayerDesc`] entry.
pub const AFNN_LAYER_BYTES: usize = 48;
/// Fixed byte size of one [`ExpertSlot`] entry.
pub const AFNN_EXPERT_SLOT_BYTES: usize = 16;
/// Sentinel value for unused optional tensor / `expert_only` fields.
pub const AFNN_NONE_U16: u16 = 0xFFFF;

/// Header flag: container embeds a `U5a` `1`-of-`K` MoE router.
pub const AFNN_FLAG_HAS_MOE_ROUTER: u8 = 1 << 0;
/// Header flag: container declares a temporal tile-delta `t-1` feature cache.
pub const AFNN_FLAG_HAS_DELTA_CACHE: u8 = 1 << 1;

/// Tensor flag: graph input tensor.
pub const TENSOR_FLAG_INPUT: u8 = 1 << 0;
/// Tensor flag: graph output tensor.
pub const TENSOR_FLAG_OUTPUT: u8 = 1 << 1;

/// Layer flag: select params from `expert_slots[aux0 + active_expert]`.
pub const LAYER_FLAG_MOE_DISPATCH: u8 = 1 << 0;
/// Layer flag: on a non-keyframe delta step, reuse clean tiles from `feat_cache`.
pub const LAYER_FLAG_DELTA_TILE_LOCAL: u8 = 1 << 1;

// ---- Fast 1 KiB table-driven IEEE 802.3 CRC-32 (matches `crate::weights::crc32_ieee`) ----

const fn build_crc32_table() -> [u32; 256] {
    let mut tbl = [0_u32; 256];
    let mut i = 0_usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            let mask = (c & 1).wrapping_neg();
            c = (c >> 1) ^ (0xedb8_8320 & mask);
            k += 1;
        }
        tbl[i] = c;
        i += 1;
    }
    tbl
}

static CRC32_TABLE: [u32; 256] = build_crc32_table();

#[inline]
fn crc32_update(mut state: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        let idx = ((state ^ u32::from(b)) & 0xFF) as usize;
        state = (state >> 8) ^ CRC32_TABLE[idx];
    }
    state
}

/// Computes the `AFNN` v1 IEEE 802.3 CRC-32 over `bytes` with `[12..16]` zeroed.
pub fn compute_afnn_crc32(bytes: &[u8]) -> u32 {
    if bytes.len() < 16 {
        return !crc32_update(!0_u32, bytes);
    }
    let s = crc32_update(!0_u32, &bytes[..12]);
    let s = crc32_update(s, &[0, 0, 0, 0]);
    !crc32_update(s, &bytes[16..])
}

// ---- Schema enums & descriptors ----

/// Wave-3 model slot identifier.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelSlot {
    /// Async pre-trigger `SceneNet` (scene/regime embedding & prior).
    SceneNet = 0,
    /// Split-pupil phase-detect `SplitPupilNet` (1D/2D L/R correlation & confidence).
    SplitPupilNet = 1,
    /// Single/multi-frame `DefocusNet` (Depth-from-Defocus regression).
    DefocusNet = 2,
    /// Live-view subject / face / eye detector `SubjectHeadNet`.
    SubjectHeadNet = 3,
    /// Sparse Mixture-of-Experts autofocus policy/head `FocusMoE`.
    FocusMoE = 4,
}

impl ModelSlot {
    pub const fn from_u8(v: u8) -> Result<Self, AfnnError> {
        match v {
            0 => Ok(Self::SceneNet),
            1 => Ok(Self::SplitPupilNet),
            2 => Ok(Self::DefocusNet),
            3 => Ok(Self::SubjectHeadNet),
            4 => Ok(Self::FocusMoE),
            _ => Err(AfnnError::InvalidModelSlot(v)),
        }
    }
}

/// Tensor element data type (all integer, zero FP).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorDtype {
    I8 = 0,
    U8 = 1,
    U16 = 2,
    I32 = 3,
    U32 = 4,
    U64 = 5,
}

impl TensorDtype {
    pub const fn from_u8(v: u8) -> Result<Self, AfnnError> {
        match v {
            0 => Ok(Self::I8),
            1 => Ok(Self::U8),
            2 => Ok(Self::U16),
            3 => Ok(Self::I32),
            4 => Ok(Self::U32),
            5 => Ok(Self::U64),
            _ => Err(AfnnError::InvalidTensorDtype(v)),
        }
    }

    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::U16 => 2,
            Self::I32 | Self::U32 => 4,
            Self::U64 => 8,
        }
    }
}

/// Layer operator kind.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpKind {
    Pointwise = 0,
    Depthwise = 1,
    ShiftConv = 2,
    Conv = 3,
    CostVol1d = 4,
    Requant = 5,
    Activate = 6,
    Pool = 7,
    Upsample = 8,
    Add = 9,
    Mul = 10,
    ConcatC = 11,
    LinearHead = 12,
}

impl OpKind {
    pub const fn from_u8(v: u8) -> Result<Self, AfnnError> {
        match v {
            0 => Ok(Self::Pointwise),
            1 => Ok(Self::Depthwise),
            2 => Ok(Self::ShiftConv),
            3 => Ok(Self::Conv),
            4 => Ok(Self::CostVol1d),
            5 => Ok(Self::Requant),
            6 => Ok(Self::Activate),
            7 => Ok(Self::Pool),
            8 => Ok(Self::Upsample),
            9 => Ok(Self::Add),
            10 => Ok(Self::Mul),
            11 => Ok(Self::ConcatC),
            12 => Ok(Self::LinearHead),
            _ => Err(AfnnError::InvalidOp(v)),
        }
    }
}

/// Per-layer precision / sparsity kernel tag enabling asymmetric QAT graphs.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrecisionTag {
    None = 0,
    K1aW8A8 = 1,
    K7aW8A8Blk50 = 2,
    K4bW4A8Vtbl = 3,
    K4cW4A8Linear = 4,
    U3bW4A8Bcsr = 5,
    U0bW158A8Tl2 = 6,
    K7cW158A8Blk50 = 7,
    U3cW158A8Bcsr = 8,
    U1eW1A8Lut4 = 9,
    K2aDw3W8A8 = 10,
    K2bDw5W8A8 = 11,
    U4dDw3W5S16 = 12,
    U4aShift = 13,
    K3cWino3W8A8 = 14,
    U0aCostVolU16 = 15,
    W8A8General = 16,
}

impl PrecisionTag {
    pub const fn from_u8(v: u8) -> Result<Self, AfnnError> {
        match v {
            0 => Ok(Self::None),
            1 => Ok(Self::K1aW8A8),
            2 => Ok(Self::K7aW8A8Blk50),
            3 => Ok(Self::K4bW4A8Vtbl),
            4 => Ok(Self::K4cW4A8Linear),
            5 => Ok(Self::U3bW4A8Bcsr),
            6 => Ok(Self::U0bW158A8Tl2),
            7 => Ok(Self::K7cW158A8Blk50),
            8 => Ok(Self::U3cW158A8Bcsr),
            9 => Ok(Self::U1eW1A8Lut4),
            10 => Ok(Self::K2aDw3W8A8),
            11 => Ok(Self::K2bDw5W8A8),
            12 => Ok(Self::U4dDw3W5S16),
            13 => Ok(Self::U4aShift),
            14 => Ok(Self::K3cWino3W8A8),
            15 => Ok(Self::U0aCostVolU16),
            16 => Ok(Self::W8A8General),
            _ => Err(AfnnError::InvalidPrecision(v)),
        }
    }
}

/// Validated tensor shape descriptor `(tensor_index, h, w, c, dtype, byte_len)` for an `AFNN` I/O binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InputShapeDesc {
    pub tensor_index: u16,
    pub h: u16,
    pub w: u16,
    pub c: u16,
    pub dtype: TensorDtype,
    pub byte_len: u32,
}

impl InputShapeDesc {
    #[inline]
    pub const fn elem_count(&self) -> u64 {
        (self.h as u64) * (self.w as u64) * (self.c as u64)
    }

    #[inline]
    pub const fn dims_hwc(&self) -> (u16, u16, u16) {
        (self.h, self.w, self.c)
    }
}

/// Decoded `AFNN` v1 64-byte header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AfnnHeader {
    pub version: u16,
    pub model_slot: ModelSlot,
    pub flags: u8,
    pub total_bytes: u32,
    pub crc32: u32,
    pub arena_bytes: u32,
    pub scratch_offset: u32,
    pub scratch_bytes: u32,
    pub delta_cache_bytes: u32,
    pub num_tensors: u16,
    pub num_layers: u16,
    pub num_experts: u16,
    pub num_expert_slots: u16,
    pub router_dim: u16,
    pub delta_tensor: u16,
    pub router_offset: u32,
    pub router_hyst: i32,
    pub delta_keyframe_period: u16,
    pub delta_dirty_pct: u8,
    pub payload_offset: u32,
    /// FNV-1a 32-bit camera profile identifier (`0` = [`AFNN_CAMERA_ID_ANY`]).
    pub camera_id_hash: u32,
}

impl AfnnHeader {
    pub const fn has_moe_router(&self) -> bool {
        (self.flags & AFNN_FLAG_HAS_MOE_ROUTER) != 0
    }

    pub const fn has_delta_cache(&self) -> bool {
        (self.flags & AFNN_FLAG_HAS_DELTA_CACHE) != 0
    }

    /// Total resident RAM budget (`container + arena + delta_cache`).
    pub const fn total_ram_bytes(&self) -> u64 {
        (self.total_bytes as u64) + (self.arena_bytes as u64) + (self.delta_cache_bytes as u64)
    }
}

/// Decoded 16-byte tensor descriptor inside the caller-supplied arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorDesc {
    pub arena_offset: u32,
    pub byte_len: u32,
    pub h: u16,
    pub w: u16,
    pub c: u16,
    pub dtype: TensorDtype,
    pub flags: u8,
}

impl TensorDesc {
    #[inline]
    pub const fn range(self) -> Range<usize> {
        let s = self.arena_offset as usize;
        s..s + (self.byte_len as usize)
    }

    #[inline]
    pub const fn pixels(self) -> usize {
        (self.h as usize) * (self.w as usize)
    }
}

/// Decoded 48-byte layer descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerDesc {
    pub op: OpKind,
    pub precision: PrecisionTag,
    pub activation: Activation,
    pub flags: u8,
    pub in0: u16,
    pub in1: u16,
    pub out0: u16,
    pub out1: u16,
    pub param_offset: u32,
    pub param_len: u32,
    pub aux0: u32,
    pub aux1: u32,
    pub kh: u8,
    pub kw: u8,
    pub sh: u8,
    pub sw: u8,
    pub ph: u8,
    pub pw: u8,
    pub dh: u8,
    pub dw: u8,
    pub pad_val: i8,
    pub zp_out: i8,
    pub shift_a: i8,
    pub shift_b: i8,
    pub zp_a: i8,
    pub zp_b: i8,
    pub expert_only: u16,
}

impl LayerDesc {
    /// Creates a minimal layer descriptor with sensible defaults (`1x1`, no activation).
    pub const fn new(op: OpKind, precision: PrecisionTag, in0: u16, out0: u16) -> Self {
        Self {
            op,
            precision,
            activation: Activation::NONE,
            flags: 0,
            in0,
            in1: AFNN_NONE_U16,
            out0,
            out1: AFNN_NONE_U16,
            param_offset: 0,
            param_len: 0,
            aux0: 0,
            aux1: 0,
            kh: 1,
            kw: 1,
            sh: 1,
            sw: 1,
            ph: 0,
            pw: 0,
            dh: 1,
            dw: 1,
            pad_val: 0,
            zp_out: 0,
            shift_a: 0,
            shift_b: 0,
            zp_a: 0,
            zp_b: 0,
            expert_only: AFNN_NONE_U16,
        }
    }

    pub const fn is_moe_dispatch(&self) -> bool {
        (self.flags & LAYER_FLAG_MOE_DISPATCH) != 0
    }

    pub const fn is_delta_tile_local(&self) -> bool {
        (self.flags & LAYER_FLAG_DELTA_TILE_LOCAL) != 0
    }
}

/// Decoded 16-byte per-expert parameter override entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertSlot {
    pub param_offset: u32,
    pub param_len: u32,
    /// Per-expert `n_blk` (`K7a`/`K7c`) or `total_nnz` (`U3b`/`U3c`).
    pub aux_count: u32,
}

/// Execution summary returned by [`AfnnModel::run_expert`] / [`AfnnModel::run_delta`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunReport {
    pub active_expert: u16,
    pub top2_experts: [u16; 2],
    pub layers_executed: u16,
    pub delta: Option<DeltaDecision>,
    pub skipped_tiles: usize,
}

/// Inputs and scratch buffers for [`AfnnModel::run_delta`].
pub struct DeltaRunCtx<'a> {
    pub feat_cache: &'a mut [u8],
    pub state: &'a mut DeltaCacheState,
    pub prev_y: &'a [u8],
    pub curr_y: &'a [u8],
    pub tile_aff: &'a [i32],
    pub tile_sad: &'a mut [u32],
    pub dirty: &'a mut [u8],
    pub warp_cfg: GyroWarpCfg,
    /// Router feature vector (required when `expert_override` is `None` and model has router).
    pub router_feat: Option<&'a [i8]>,
    /// Optional explicit expert override (`0..num_experts`).
    pub expert_override: Option<u16>,
    pub force_keyframe: bool,
}

// ---- Param-blob cursor (8-byte-aligned sub-sections) ----

struct BlobCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BlobCursor<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], AfnnError> {
        let padded = align_up8(len).ok_or(AfnnError::ArenaOverflow)?;
        let end = self
            .pos
            .checked_add(padded)
            .ok_or(AfnnError::ArenaOverflow)?;
        if end > self.buf.len() {
            return Err(AfnnError::Truncated {
                needed: end,
                actual: self.buf.len(),
            });
        }
        let s = &self.buf[self.pos..self.pos + len];
        self.pos = end;
        Ok(s)
    }

    fn take_rq32(&mut self, n: usize, zp_out: i8) -> Result<Rq32Slice<'a>, AfnnError> {
        let b = check_mul(n, 4, "rq32 len")?;
        Ok(Rq32Slice {
            bias: self.take(b)?,
            mult: self.take(b)?,
            shift: self.take(b)?,
            zp_out,
        })
    }

    fn take_rq16(&mut self, c: usize, zp_out: i8) -> Result<Rq16Slice<'a>, AfnnError> {
        let b = check_mul(c, 2, "rq16 len")?;
        Ok(Rq16Slice {
            bias: self.take(b)?,
            mult: self.take(b)?,
            shift: self.take(b)?,
            zp_out,
        })
    }
}

#[inline]
fn check_align8_off(offset: usize) -> Result<(), AfnnError> {
    if !offset.is_multiple_of(AFNN_ALIGN) {
        Err(AfnnError::UnalignedOffset {
            offset,
            align: AFNN_ALIGN,
        })
    } else {
        Ok(())
    }
}

#[inline]
fn ranges_overlap(a: &Range<usize>, b: &Range<usize>) -> bool {
    a.start < b.end && b.start < a.end
}

#[inline]
fn require_dtype(t: TensorDesc, expected: TensorDtype) -> Result<(), AfnnError> {
    if t.dtype == expected {
        Ok(())
    } else {
        Err(AfnnError::InvalidTensorDtype(t.dtype as u8))
    }
}

#[inline]
fn require_shape(cond: bool, msg: &'static str) -> Result<(), AfnnError> {
    if cond {
        Ok(())
    } else {
        Err(AfnnError::InvalidShape(msg))
    }
}

/// Computes the exact 8-byte-aligned scratch bytes required by a single layer.
pub fn layer_scratch_bytes(
    l: &LayerDesc,
    t_in: TensorDesc,
    t_out: TensorDesc,
) -> Result<usize, AfnnError> {
    let m = t_in.pixels();
    let cin = usize::from(t_in.c);
    let cout = usize::from(t_out.c);
    let a8 = |n: usize| align_up8(n).ok_or(AfnnError::ArenaOverflow);
    match (l.op, l.precision) {
        (
            OpKind::Pointwise,
            PrecisionTag::U0bW158A8Tl2 | PrecisionTag::K7cW158A8Blk50 | PrecisionTag::U3cW158A8Bcsr,
        ) => {
            let g = cin.div_ceil(3);
            let lut = a8(check_mul(check_mul(m, g, "tl2 lut")?, 16, "tl2 lut")?)?;
            let sh = a8(m)?;
            let pad = if cin.is_multiple_of(3) {
                0
            } else {
                a8(check_mul(check_mul(m, g, "tl2 pad")?, 3, "tl2 pad")?)?
            };
            check_add(check_add(lut, sh, "tl2 scr")?, pad, "tl2 scr")
        }
        (OpKind::Pointwise, PrecisionTag::U1eW1A8Lut4) => {
            let g = cin.div_ceil(4);
            let lut = a8(check_mul(check_mul(m, g, "u1e lut")?, 8, "u1e lut")?)?;
            let sh = a8(m)?;
            let pad = if cin.is_multiple_of(4) {
                0
            } else {
                a8(check_mul(check_mul(m, g, "u1e pad")?, 4, "u1e pad")?)?
            };
            check_add(check_add(lut, sh, "u1e scr")?, pad, "u1e scr")
        }
        (OpKind::Depthwise, _) | (OpKind::ShiftConv, _) => {
            let ph = usize::from(t_in.h) + 2 * usize::from(l.ph);
            let pw = usize::from(t_in.w) + 2 * usize::from(l.pw);
            a8(check_mul(check_mul(ph, pw, "dw pad")?, cin, "dw pad")?)
        }
        (OpKind::Conv, PrecisionTag::K3cWino3W8A8) => {
            let h = usize::from(t_in.h);
            let w = usize::from(t_in.w);
            let he = (h + 1) & !1;
            let we = (w + 1) & !1;
            let in_pad = a8(check_mul(check_mul(he + 2, we + 2, "wino")?, cin, "wino")?)?;
            let tiles = check_mul(he / 2, we / 2, "wino t")?;
            let v = a8(check_mul(check_mul(tiles, cin, "wino v")?, 16, "wino v")?)?;
            let mb = a8(check_mul(check_mul(tiles, cout, "wino m")?, 64, "wino m")?)?;
            let ot = if he == h && we == w {
                0
            } else {
                a8(check_mul(check_mul(he, we, "wino ot")?, cout, "wino ot")?)?
            };
            check_add(
                check_add(in_pad, v, "wino scr")?,
                check_add(mb, ot, "wino scr")?,
                "wino scr",
            )
        }
        _ => Ok(0),
    }
}

/// Validated, zero-copy `#![no_std]` view over a `AFNN` v1 binary container.
#[derive(Clone, Copy)]
pub struct AfnnModel<'a> {
    bytes: &'a [u8],
    header: AfnnHeader,
}

impl<'a> AfnnModel<'a> {
    /// Parses and exhaustively validates a `AFNN` v1 binary buffer.
    /// Parses and validates an `AFNN` v1 model using [`AFNN_MAX_RAM_BYTES`].
    pub fn parse(bytes: &'a [u8]) -> Result<Self, AfnnError> {
        Self::parse_with_ram_cap(bytes, AFNN_MAX_RAM_BYTES)
    }

    /// Parses and validates an `AFNN` v1 model against `profile` (`ram_cap_bytes` & `camera_id_hash`).
    pub fn parse_for_profile(
        bytes: &'a [u8],
        profile: &gr_af_core::CameraProfile,
    ) -> Result<Self, AfnnError> {
        let cap = usize::try_from(profile.compute().ram_cap_bytes).unwrap_or(usize::MAX);
        let m = Self::parse_with_ram_cap(bytes, cap)?;
        m.check_profile(profile)?;
        Ok(m)
    }

    /// Verifies this model's `camera_id_hash` and RAM footprint against `profile`.
    pub fn check_profile(&self, profile: &gr_af_core::CameraProfile) -> Result<(), AfnnError> {
        let expected = profile.camera_id_u32();
        if self.header.camera_id_hash != AFNN_CAMERA_ID_ANY
            && self.header.camera_id_hash != expected
        {
            return Err(AfnnError::CameraIdMismatch {
                expected: self.header.camera_id_hash,
                actual: expected,
            });
        }
        let ram_sum = u64::from(self.header.total_bytes)
            .saturating_add(u64::from(self.header.arena_bytes))
            .saturating_add(u64::from(self.header.delta_cache_bytes));
        let cap = profile.compute().ram_cap_bytes;
        if ram_sum > cap {
            return Err(AfnnError::RamCapExceeded {
                requested: ram_sum,
                cap: usize::try_from(cap).unwrap_or(usize::MAX),
            });
        }
        Ok(())
    }

    /// Verifies that `header.model_slot == expected`.
    pub const fn check_slot(&self, expected: ModelSlot) -> Result<(), AfnnError> {
        if self.header.model_slot as u8 != expected as u8 {
            return Err(AfnnError::ModelSlotMismatch {
                expected: expected as u8,
                actual: self.header.model_slot as u8,
            });
        }
        Ok(())
    }

    /// Validates that `tensor_index` has exact `(h, w, c, dtype)` and returns its [`TensorDesc`].
    pub fn validate_tensor_shape(
        &self,
        tensor_index: u16,
        ah: u16,
        aw: u16,
        ac: u16,
        ad: TensorDtype,
    ) -> Result<TensorDesc, AfnnError> {
        let t = self.tensor(tensor_index)?;
        if t.h != ah || t.w != aw || t.c != ac || t.dtype != ad {
            return Err(AfnnError::InputShapeMismatch {
                tensor: tensor_index,
                eh: t.h,
                ew: t.w,
                ec: t.c,
                ed: t.dtype as u8,
                ah,
                aw,
                ac,
                ad: ad as u8,
            });
        }
        Ok(t)
    }

    /// Parses and validates an `AFNN` v1 model against an explicit `ram_cap_bytes` budget.
    pub fn parse_with_ram_cap(bytes: &'a [u8], ram_cap_bytes: usize) -> Result<Self, AfnnError> {
        if bytes.len() > ram_cap_bytes {
            return Err(AfnnError::RamCapExceeded {
                requested: bytes.len() as u64,
                cap: ram_cap_bytes,
            });
        }
        if bytes.len() < 4 {
            return Err(AfnnError::Truncated {
                needed: AFNN_HEADER_BYTES,
                actual: bytes.len(),
            });
        }
        if bytes[..4] != AFNN_MAGIC {
            return Err(AfnnError::BadMagic);
        }
        if bytes.len() < AFNN_HEADER_BYTES {
            return Err(AfnnError::Truncated {
                needed: AFNN_HEADER_BYTES,
                actual: bytes.len(),
            });
        }
        let version = read_u16_le(bytes, 4);
        if version != AFNN_VERSION {
            return Err(AfnnError::UnsupportedVersion {
                expected: AFNN_VERSION,
                actual: version,
            });
        }
        let total_bytes = read_u32_le(bytes, 8);
        let arena_bytes = read_u32_le(bytes, 16);
        let delta_cache_bytes = read_u32_le(bytes, 28);
        let ram_sum = u64::from(total_bytes)
            .saturating_add(u64::from(arena_bytes))
            .saturating_add(u64::from(delta_cache_bytes));
        if ram_sum > ram_cap_bytes as u64 {
            return Err(AfnnError::RamCapExceeded {
                requested: ram_sum,
                cap: ram_cap_bytes,
            });
        }
        let declared = total_bytes as usize;
        if bytes.len() < declared {
            return Err(AfnnError::Truncated {
                needed: declared,
                actual: bytes.len(),
            });
        }
        if bytes.len() != declared {
            return Err(AfnnError::LengthMismatch {
                declared,
                actual: bytes.len(),
            });
        }
        let crc32 = read_u32_le(bytes, 12);
        let actual_crc = compute_afnn_crc32(bytes);
        if actual_crc != crc32 {
            return Err(AfnnError::CrcMismatch {
                expected: crc32,
                actual: actual_crc,
            });
        }
        if bytes.as_ptr().align_offset(AFNN_ALIGN) != 0 {
            return Err(AfnnError::UnalignedBuffer { align: AFNN_ALIGN });
        }

        let model_slot = ModelSlot::from_u8(bytes[6])?;
        let flags = bytes[7];
        if (flags & !(AFNN_FLAG_HAS_MOE_ROUTER | AFNN_FLAG_HAS_DELTA_CACHE)) != 0 {
            return Err(AfnnError::InvalidFlags(flags));
        }
        if bytes[55] != 0 {
            return Err(AfnnError::InvalidFlags(bytes[55]));
        }
        let camera_id_hash = read_u32_le(bytes, 60);

        let header = AfnnHeader {
            version,
            model_slot,
            flags,
            total_bytes,
            crc32,
            arena_bytes,
            scratch_offset: read_u32_le(bytes, 20),
            scratch_bytes: read_u32_le(bytes, 24),
            delta_cache_bytes,
            num_tensors: read_u16_le(bytes, 32),
            num_layers: read_u16_le(bytes, 34),
            num_experts: read_u16_le(bytes, 36),
            num_expert_slots: read_u16_le(bytes, 38),
            router_dim: read_u16_le(bytes, 40),
            delta_tensor: read_u16_le(bytes, 42),
            router_offset: read_u32_le(bytes, 44),
            router_hyst: read_i32_le(bytes, 48),
            delta_keyframe_period: read_u16_le(bytes, 52),
            delta_dirty_pct: bytes[54],
            payload_offset: read_u32_le(bytes, 56),
            camera_id_hash,
        };

        check_align8_off(header.arena_bytes as usize)?;
        check_align8_off(header.scratch_offset as usize)?;
        check_align8_off(header.scratch_bytes as usize)?;
        check_align8_off(header.delta_cache_bytes as usize)?;
        check_align8_off(header.payload_offset as usize)?;

        let scr_end = (header.scratch_offset as usize)
            .checked_add(header.scratch_bytes as usize)
            .ok_or(AfnnError::ArenaOverflow)?;
        if scr_end > header.arena_bytes as usize {
            return Err(AfnnError::ArenaOverflow);
        }
        require_shape(header.num_tensors >= 1, "num_tensors must be >= 1")?;
        require_shape(header.num_experts >= 1, "num_experts must be >= 1")?;

        let tables_end = AFNN_HEADER_BYTES
            .checked_add(usize::from(header.num_tensors) * AFNN_TENSOR_BYTES)
            .and_then(|v| v.checked_add(usize::from(header.num_layers) * AFNN_LAYER_BYTES))
            .and_then(|v| {
                v.checked_add(usize::from(header.num_expert_slots) * AFNN_EXPERT_SLOT_BYTES)
            })
            .ok_or(AfnnError::ArenaOverflow)?;
        if tables_end > declared || (header.payload_offset as usize) < tables_end {
            return Err(AfnnError::Truncated {
                needed: tables_end,
                actual: declared.min(header.payload_offset as usize),
            });
        }
        if (header.payload_offset as usize) > declared {
            return Err(AfnnError::Truncated {
                needed: header.payload_offset as usize,
                actual: declared,
            });
        }

        let model = Self { bytes, header };
        model.validate_tensors()?;
        model.validate_router()?;
        model.validate_delta_header()?;
        model.validate_expert_slots_reserved()?;
        for li in 0..header.num_layers {
            model.validate_layer(li)?;
        }
        Ok(model)
    }

    /// Returns the number of tensors flagged as inputs in this model.
    pub fn input_count(&self) -> usize {
        (0..self.header.num_tensors)
            .filter(|&i| {
                self.tensor(i)
                    .is_ok_and(|t| (t.flags & TENSOR_FLAG_INPUT) != 0)
            })
            .count()
    }

    /// Returns the number of tensors flagged as outputs in this model.
    pub fn output_count(&self) -> usize {
        (0..self.header.num_tensors)
            .filter(|&i| {
                self.tensor(i)
                    .is_ok_and(|t| (t.flags & TENSOR_FLAG_OUTPUT) != 0)
            })
            .count()
    }

    /// Returns the `ordinal`-th input tensor's [`InputShapeDesc`] (in tensor-table order).
    pub fn input_shape(&self, ordinal: usize) -> Option<InputShapeDesc> {
        let mut seen = 0usize;
        for idx in 0..self.header.num_tensors {
            let t = self.tensor(idx).ok()?;
            if (t.flags & TENSOR_FLAG_INPUT) != 0 {
                if seen == ordinal {
                    return Some(InputShapeDesc {
                        tensor_index: idx,
                        h: t.h,
                        w: t.w,
                        c: t.c,
                        dtype: t.dtype,
                        byte_len: t.byte_len,
                    });
                }
                seen += 1;
            }
        }
        None
    }

    /// Returns the `ordinal`-th output tensor's [`InputShapeDesc`] (in tensor-table order).
    pub fn output_shape(&self, ordinal: usize) -> Option<InputShapeDesc> {
        let mut seen = 0usize;
        for idx in 0..self.header.num_tensors {
            let t = self.tensor(idx).ok()?;
            if (t.flags & TENSOR_FLAG_OUTPUT) != 0 {
                if seen == ordinal {
                    return Some(InputShapeDesc {
                        tensor_index: idx,
                        h: t.h,
                        w: t.w,
                        c: t.c,
                        dtype: t.dtype,
                        byte_len: t.byte_len,
                    });
                }
                seen += 1;
            }
        }
        None
    }

    pub const fn header(&self) -> &AfnnHeader {
        &self.header
    }

    pub const fn scratch_range(&self) -> Range<usize> {
        let s = self.header.scratch_offset as usize;
        s..s + (self.header.scratch_bytes as usize)
    }

    /// Returns the validated [`TensorDesc`] at `index`.
    pub fn tensor(&self, index: u16) -> Result<TensorDesc, AfnnError> {
        if index >= self.header.num_tensors {
            return Err(AfnnError::InvalidTensorIndex {
                index,
                count: self.header.num_tensors,
            });
        }
        let o = AFNN_HEADER_BYTES + usize::from(index) * AFNN_TENSOR_BYTES;
        Ok(TensorDesc {
            arena_offset: read_u32_le(self.bytes, o),
            byte_len: read_u32_le(self.bytes, o + 4),
            h: read_u16_le(self.bytes, o + 8),
            w: read_u16_le(self.bytes, o + 10),
            c: read_u16_le(self.bytes, o + 12),
            dtype: TensorDtype::from_u8(self.bytes[o + 14])?,
            flags: self.bytes[o + 15],
        })
    }

    /// Returns the validated [`LayerDesc`] at `index`.
    pub fn layer(&self, index: u16) -> Result<LayerDesc, AfnnError> {
        if index >= self.header.num_layers {
            return Err(AfnnError::InvalidShape("layer index out of bounds"));
        }
        let o = AFNN_HEADER_BYTES
            + usize::from(self.header.num_tensors) * AFNN_TENSOR_BYTES
            + usize::from(index) * AFNN_LAYER_BYTES;
        let b = self.bytes;
        Ok(LayerDesc {
            op: OpKind::from_u8(b[o])?,
            precision: PrecisionTag::from_u8(b[o + 1])?,
            activation: Activation {
                kind: ActivationKind::from_u8(b[o + 2])?,
                zp: b[o + 38] as i8,
                cap: b[o + 39] as i8,
                three_q: read_i16_le(b, o + 40),
            },
            flags: b[o + 3],
            in0: read_u16_le(b, o + 4),
            in1: read_u16_le(b, o + 6),
            out0: read_u16_le(b, o + 8),
            out1: read_u16_le(b, o + 10),
            param_offset: read_u32_le(b, o + 12),
            param_len: read_u32_le(b, o + 16),
            aux0: read_u32_le(b, o + 20),
            aux1: read_u32_le(b, o + 24),
            kh: b[o + 28],
            kw: b[o + 29],
            sh: b[o + 30],
            sw: b[o + 31],
            ph: b[o + 32],
            pw: b[o + 33],
            dh: b[o + 34],
            dw: b[o + 35],
            pad_val: b[o + 36] as i8,
            zp_out: b[o + 37] as i8,
            shift_a: b[o + 42] as i8,
            shift_b: b[o + 43] as i8,
            zp_a: b[o + 44] as i8,
            zp_b: b[o + 45] as i8,
            expert_only: read_u16_le(b, o + 46),
        })
    }

    fn expert_slot(&self, idx: usize) -> Result<ExpertSlot, AfnnError> {
        if idx >= usize::from(self.header.num_expert_slots) {
            return Err(AfnnError::InvalidExpert {
                expert: idx.min(usize::from(u16::MAX)) as u16,
                count: self.header.num_expert_slots,
            });
        }
        let o = AFNN_HEADER_BYTES
            + usize::from(self.header.num_tensors) * AFNN_TENSOR_BYTES
            + usize::from(self.header.num_layers) * AFNN_LAYER_BYTES
            + idx * AFNN_EXPERT_SLOT_BYTES;
        Ok(ExpertSlot {
            param_offset: read_u32_le(self.bytes, o),
            param_len: read_u32_le(self.bytes, o + 4),
            aux_count: read_u32_le(self.bytes, o + 8),
        })
    }

    fn payload_slice(&self, off: u32, len: u32) -> Result<&'a [u8], AfnnError> {
        if len == 0 {
            return Ok(&[]);
        }
        let o = off as usize;
        let l = len as usize;
        check_align8_off(o)?;
        if o < self.header.payload_offset as usize {
            return Err(AfnnError::Truncated {
                needed: self.header.payload_offset as usize,
                actual: o,
            });
        }
        let end = o.checked_add(l).ok_or(AfnnError::ArenaOverflow)?;
        if end > self.bytes.len() {
            return Err(AfnnError::Truncated {
                needed: end,
                actual: self.bytes.len(),
            });
        }
        Ok(&self.bytes[o..end])
    }

    fn validate_tensors(&self) -> Result<(), AfnnError> {
        let scr = self.scratch_range();
        let arena_len = self.header.arena_bytes as usize;
        for i in 0..self.header.num_tensors {
            let t = self.tensor(i)?;
            if (t.flags & !(TENSOR_FLAG_INPUT | TENSOR_FLAG_OUTPUT)) != 0 {
                return Err(AfnnError::InvalidFlags(t.flags));
            }
            require_shape(t.h >= 1 && t.w >= 1 && t.c >= 1, "tensor zero dim")?;
            check_align8_off(t.arena_offset as usize)?;
            let expected = check_mul(
                check_mul(usize::from(t.h), usize::from(t.w), "tensor hw")?,
                check_mul(usize::from(t.c), t.dtype.elem_bytes(), "tensor cb")?,
                "tensor bytes",
            )?;
            if expected != t.byte_len as usize {
                return Err(AfnnError::InvalidShape("tensor byte_len mismatch"));
            }
            let end = (t.arena_offset as usize)
                .checked_add(expected)
                .ok_or(AfnnError::ArenaOverflow)?;
            if end > arena_len {
                return Err(AfnnError::ArenaOverflow);
            }
            if !scr.is_empty() && ranges_overlap(&t.range(), &scr) {
                return Err(AfnnError::TensorOverlap { layer: i });
            }
        }
        Ok(())
    }

    fn validate_router(&self) -> Result<(), AfnnError> {
        let h = &self.header;
        if !h.has_moe_router() {
            if h.router_dim != 0 || h.router_offset != 0 {
                return Err(AfnnError::InvalidFlags(h.flags));
            }
            return Ok(());
        }
        require_shape(h.router_dim >= 1, "router_dim must be >= 1")?;
        let d = usize::from(h.router_dim);
        let k = usize::from(h.num_experts);
        let w_len = check_mul(k, d, "router w")?;
        let b_len = check_mul(k, 4, "router b")?;
        let need = check_add(
            align_up8(w_len).ok_or(AfnnError::ArenaOverflow)?,
            align_up8(b_len).ok_or(AfnnError::ArenaOverflow)?,
            "router blob",
        )?;
        let blob = self.payload_slice(
            h.router_offset,
            u32::try_from(need).map_err(|_| AfnnError::ArenaOverflow)?,
        )?;
        kernels::validate_i8_range_bytes(&blob[..w_len], Q7_SYM_MIN, Q7_SYM_MAX)?;
        let logit_need = align_up8(b_len).ok_or(AfnnError::ArenaOverflow)?;
        if (h.scratch_bytes as usize) < logit_need {
            return Err(AfnnError::ArenaTooSmall {
                needed: logit_need,
                actual: h.scratch_bytes as usize,
            });
        }
        Ok(())
    }

    fn validate_delta_header(&self) -> Result<(), AfnnError> {
        let h = &self.header;
        if !h.has_delta_cache() {
            if h.delta_cache_bytes != 0 || h.delta_tensor != AFNN_NONE_U16 {
                return Err(AfnnError::InvalidDeltaConfig(
                    "delta fields set without HAS_DELTA_CACHE",
                ));
            }
            return Ok(());
        }
        if h.delta_keyframe_period == 0 {
            return Err(AfnnError::InvalidDeltaConfig("keyframe_period == 0"));
        }
        if h.delta_dirty_pct == 0 || h.delta_dirty_pct > DELTA_DIRTY_KEYFRAME_PCT {
            return Err(AfnnError::InvalidDeltaConfig(
                "delta_dirty_pct outside 1..=60",
            ));
        }
        let dt = self.tensor(h.delta_tensor)?;
        require_dtype(dt, TensorDtype::I8)?;
        let need = align_up8(dt.byte_len as usize).ok_or(AfnnError::ArenaOverflow)?;
        if (h.delta_cache_bytes as usize) < need {
            return Err(AfnnError::InvalidDeltaConfig(
                "delta_cache_bytes smaller than delta_tensor",
            ));
        }
        Ok(())
    }

    fn validate_expert_slots_reserved(&self) -> Result<(), AfnnError> {
        let base = AFNN_HEADER_BYTES
            + usize::from(self.header.num_tensors) * AFNN_TENSOR_BYTES
            + usize::from(self.header.num_layers) * AFNN_LAYER_BYTES;
        for i in 0..usize::from(self.header.num_expert_slots) {
            if read_u32_le(self.bytes, base + i * AFNN_EXPERT_SLOT_BYTES + 12) != 0 {
                return Err(AfnnError::InvalidFlags(0xFF));
            }
        }
        Ok(())
    }

    fn validate_layer(&self, li: u16) -> Result<(), AfnnError> {
        let l = self.layer(li)?;
        if (l.flags & !(LAYER_FLAG_MOE_DISPATCH | LAYER_FLAG_DELTA_TILE_LOCAL)) != 0 {
            return Err(AfnnError::InvalidFlags(l.flags));
        }
        if l.expert_only != AFNN_NONE_U16 && l.expert_only >= self.header.num_experts {
            return Err(AfnnError::InvalidExpert {
                expert: l.expert_only,
                count: self.header.num_experts,
            });
        }
        l.activation.validate()?;

        let t0 = self.tensor(l.in0)?;
        let to0 = self.tensor(l.out0)?;
        if ranges_overlap(&t0.range(), &to0.range()) {
            return Err(AfnnError::TensorOverlap { layer: li });
        }
        let needs_in1 = matches!(
            l.op,
            OpKind::Add | OpKind::Mul | OpKind::ConcatC | OpKind::CostVol1d
        );
        let t1 = if needs_in1 {
            let t = self.tensor(l.in1)?;
            if ranges_overlap(&t.range(), &to0.range()) {
                return Err(AfnnError::TensorOverlap { layer: li });
            }
            if t.range() != t0.range() && ranges_overlap(&t0.range(), &t.range()) {
                return Err(AfnnError::TensorOverlap { layer: li });
            }
            Some(t)
        } else {
            if l.in1 != AFNN_NONE_U16 {
                return Err(AfnnError::InvalidTensorIndex {
                    index: l.in1,
                    count: self.header.num_tensors,
                });
            }
            None
        };
        let to1 = if l.op == OpKind::CostVol1d {
            let t = self.tensor(l.out1)?;
            if ranges_overlap(&t.range(), &to0.range())
                || ranges_overlap(&t.range(), &t0.range())
                || t1.is_some_and(|x| ranges_overlap(&t.range(), &x.range()))
            {
                return Err(AfnnError::TensorOverlap { layer: li });
            }
            Some(t)
        } else {
            if l.out1 != AFNN_NONE_U16 {
                return Err(AfnnError::InvalidTensorIndex {
                    index: l.out1,
                    count: self.header.num_tensors,
                });
            }
            None
        };

        if l.is_delta_tile_local()
            && (!self.header.has_delta_cache()
                || l.out0 != self.header.delta_tensor
                || !matches!(l.op, OpKind::Pointwise | OpKind::Activate))
        {
            return Err(AfnnError::InvalidDeltaConfig(
                "DELTA_TILE_LOCAL requires Pointwise/Activate writing delta_tensor",
            ));
        }

        let scr_need = layer_scratch_bytes(&l, t0, to0)?;
        if scr_need > self.header.scratch_bytes as usize {
            return Err(AfnnError::ArenaTooSmall {
                needed: scr_need,
                actual: self.header.scratch_bytes as usize,
            });
        }

        if l.is_moe_dispatch() {
            if !matches!(
                l.op,
                OpKind::Pointwise
                    | OpKind::Depthwise
                    | OpKind::ShiftConv
                    | OpKind::Conv
                    | OpKind::LinearHead
                    | OpKind::Requant
            ) {
                return Err(AfnnError::InvalidFlags(l.flags));
            }
            let base = l.aux0 as usize;
            let k = usize::from(self.header.num_experts);
            let end = base.checked_add(k).ok_or(AfnnError::ArenaOverflow)?;
            if end > usize::from(self.header.num_expert_slots) {
                return Err(AfnnError::InvalidExpert {
                    expert: end.min(usize::from(u16::MAX)) as u16,
                    count: self.header.num_expert_slots,
                });
            }
            for e in 0..k {
                let slot = self.expert_slot(base + e)?;
                let blob = self.payload_slice(slot.param_offset, slot.param_len)?;
                validate_layer_params(&l, t0, t1, to0, to1, blob, slot.aux_count)?;
            }
        } else {
            let blob = self.payload_slice(l.param_offset, l.param_len)?;
            validate_layer_params(&l, t0, t1, to0, to1, blob, l.aux0)?;
        }
        Ok(())
    }

    /// Creates a fresh [`DeltaCacheState`] matching this container's header policy.
    pub fn new_delta_state(&self) -> Result<DeltaCacheState, AfnnError> {
        if !self.header.has_delta_cache() {
            return Err(AfnnError::InvalidDeltaConfig("model has no delta cache"));
        }
        DeltaCacheState::new(
            u32::from(self.header.delta_keyframe_period),
            self.header.delta_dirty_pct,
        )
    }

    /// Returns a slice of tensor `index` inside `arena`.
    pub fn tensor_slice<'b>(&self, arena: &'b [u8], index: u16) -> Result<&'b [u8], AfnnError> {
        self.check_arena(arena)?;
        let t = self.tensor(index)?;
        Ok(&arena[t.range()])
    }

    /// Returns a mutable slice of tensor `index` inside `arena`.
    pub fn tensor_slice_mut<'b>(
        &self,
        arena: &'b mut [u8],
        index: u16,
    ) -> Result<&'b mut [u8], AfnnError> {
        self.check_arena(arena)?;
        let t = self.tensor(index)?;
        Ok(&mut arena[t.range()])
    }

    fn check_arena(&self, arena: &[u8]) -> Result<(), AfnnError> {
        let need = self.header.arena_bytes as usize;
        if arena.len() < need {
            return Err(AfnnError::ArenaTooSmall {
                needed: need,
                actual: arena.len(),
            });
        }
        if arena.as_ptr().align_offset(AFNN_ALIGN) != 0 {
            return Err(AfnnError::UnalignedBuffer { align: AFNN_ALIGN });
        }
        Ok(())
    }

    /// Runs the embedded `U5a` `1`-of-`K` MoE router using `arena`'s scratch for logits.
    pub fn route_expert(
        &self,
        feat: &[i8],
        prev_expert: Option<u16>,
        arena: &mut [u8],
    ) -> Result<[u16; 2], AfnnError> {
        self.check_arena(arena)?;
        let h = &self.header;
        if !h.has_moe_router() {
            return Err(AfnnError::InvalidFlags(h.flags));
        }
        let d = usize::from(h.router_dim);
        let k = usize::from(h.num_experts);
        let w_len = k * d;
        let w_pad = align_up8(w_len).ok_or(AfnnError::ArenaOverflow)?;
        let b_len = k * 4;
        let ro = h.router_offset as usize;
        let w = &self.bytes[ro..ro + w_len];
        let bias = &self.bytes[ro + w_pad..ro + w_pad + b_len];
        let scr = &mut arena[self.scratch_range()];
        let top2 = kernels::u5a_bytes(
            feat,
            w,
            bias,
            &mut scr[..b_len],
            MoeRouterCfg {
                d,
                k_exp: k,
                prev_expert: prev_expert.map_or(-1, i32::from),
                hyst_margin: h.router_hyst,
            },
        )?;
        Ok([top2[0] as u16, top2[1] as u16])
    }

    /// Executes the full graph for a specific `expert_id` (`0` for non-MoE models).
    pub fn run_expert(&self, arena: &mut [u8], expert_id: u16) -> Result<RunReport, AfnnError> {
        self.check_arena(arena)?;
        if expert_id >= self.header.num_experts {
            return Err(AfnnError::InvalidExpert {
                expert: expert_id,
                count: self.header.num_experts,
            });
        }
        let (executed, _) = self.exec_layers(arena, expert_id, None)?;
        Ok(RunReport {
            active_expert: expert_id,
            top2_experts: [expert_id, expert_id],
            layers_executed: executed,
            delta: None,
            skipped_tiles: 0,
        })
    }

    /// Routes via `U5a` and executes the selected `1`-of-`K` expert (full frame).
    pub fn run_routed(
        &self,
        arena: &mut [u8],
        router_feat: &[i8],
        prev_expert: Option<u16>,
    ) -> Result<RunReport, AfnnError> {
        let top2 = self.route_expert(router_feat, prev_expert, arena)?;
        let (executed, _) = self.exec_layers(arena, top2[0], None)?;
        Ok(RunReport {
            active_expert: top2[0],
            top2_experts: top2,
            layers_executed: executed,
            delta: None,
            skipped_tiles: 0,
        })
    }

    /// Executes a `U5a` + `U5b` temporal tile-delta Sparse-MoE step with
    /// mandatory full-frame keyframe fallback on `dirty >= 60%`, keyframe period,
    /// or `active_expert_id` switch (atomically invalidating `feat_cache`).
    pub fn run_delta(
        &self,
        arena: &mut [u8],
        ctx: DeltaRunCtx<'_>,
    ) -> Result<RunReport, AfnnError> {
        self.check_arena(arena)?;
        if !self.header.has_delta_cache() {
            return Err(AfnnError::InvalidDeltaConfig("model has no delta cache"));
        }
        let cache_bytes = self.header.delta_cache_bytes as usize;
        check_len("feat_cache", ctx.feat_cache.len(), cache_bytes)?;

        let top2 = match ctx.expert_override {
            Some(e) => {
                if e >= self.header.num_experts {
                    return Err(AfnnError::InvalidExpert {
                        expert: e,
                        count: self.header.num_experts,
                    });
                }
                [e, e]
            }
            None if self.header.has_moe_router() => {
                let feat = ctx.router_feat.ok_or(AfnnError::InvalidDeltaConfig(
                    "missing router_feat for MoE model",
                ))?;
                self.route_expert(feat, ctx.state.active_expert_id(), arena)?
            }
            None => [0, 0],
        };
        let expert_id = top2[0];

        let dirty_tiles = kernels::u5b_gyro_warp_tile_sad(
            ctx.prev_y,
            ctx.curr_y,
            ctx.tile_aff,
            ctx.tile_sad,
            ctx.dirty,
            ctx.warp_cfg,
        )?;
        let th = ctx.warp_cfg.h.div_ceil(8);
        let tw = ctx.warp_cfg.w.div_ceil(8);
        let total_tiles = th * tw;
        let dt = self.tensor(self.header.delta_tensor)?;

        let decision = ctx.state.begin_frame(
            DeltaFrameReq {
                expert_id,
                dirty_tiles,
                total_tiles,
                shape: (dt.h, dt.w, dt.c),
                cache_bytes,
                force_keyframe: ctx.force_keyframe,
            },
            ctx.feat_cache,
        )?;

        let (executed, skipped_tiles) = if decision.is_keyframe {
            debug_assert!(decision.reason != KeyframeReason::None);
            let res = self.exec_layers(arena, expert_id, None)?;
            let src = &arena[dt.range()];
            ctx.feat_cache[..src.len()].copy_from_slice(src);
            ctx.state.commit_keyframe();
            res
        } else {
            let mut active = ActiveDelta {
                dirty: &ctx.dirty[..total_tiles],
                th,
                tw,
                feat_cache: &mut ctx.feat_cache[..dt.byte_len as usize],
            };
            match self.exec_layers(arena, expert_id, Some(&mut active)) {
                Ok(res) => res,
                Err(err) => {
                    ctx.state.invalidate(&mut ctx.feat_cache[..cache_bytes]);
                    return Err(err);
                }
            }
        };

        Ok(RunReport {
            active_expert: expert_id,
            top2_experts: top2,
            layers_executed: executed,
            delta: Some(decision),
            skipped_tiles,
        })
    }

    fn exec_layers(
        &self,
        arena: &mut [u8],
        expert_id: u16,
        mut delta: Option<&mut ActiveDelta<'_>>,
    ) -> Result<(u16, usize), AfnnError> {
        let scr_range = self.scratch_range();
        let mut executed = 0_u16;
        let mut skipped_tiles = 0_usize;
        for li in 0..self.header.num_layers {
            let l = self.layer(li)?;
            if l.expert_only != AFNN_NONE_U16 && l.expert_only != expert_id {
                continue;
            }
            let (blob, aux0) = if l.is_moe_dispatch() {
                let slot = self.expert_slot(l.aux0 as usize + usize::from(expert_id))?;
                (
                    self.payload_slice(slot.param_offset, slot.param_len)?,
                    slot.aux_count,
                )
            } else {
                (self.payload_slice(l.param_offset, l.param_len)?, l.aux0)
            };
            let t0 = self.tensor(l.in0)?;
            let to0 = self.tensor(l.out0)?;
            let overlap_err = |_| AfnnError::TensorOverlap { layer: li };

            match l.op {
                OpKind::Pointwise => {
                    let (in_s, out_s, scr_s) =
                        split_io_scr(arena, t0.range(), to0.range(), &scr_range, li)?;
                    if l.is_delta_tile_local() {
                        if let Some(d) = delta.as_deref_mut() {
                            skipped_tiles +=
                                exec_pw_delta(&l, t0, to0, (blob, aux0), (in_s, out_s, scr_s), d)?;
                            executed += 1;
                            continue;
                        }
                    }
                    exec_pointwise(
                        &l,
                        (t0.pixels(), usize::from(t0.c), usize::from(to0.c)),
                        (blob, aux0),
                        in_s,
                        out_s,
                        scr_s,
                    )?;
                }
                OpKind::Activate => {
                    let [in_s, out_s] = arena
                        .get_disjoint_mut([t0.range(), to0.range()])
                        .map_err(overlap_err)?;
                    if l.is_delta_tile_local() {
                        if let Some(d) = delta.as_deref_mut() {
                            skipped_tiles += exec_act_delta(l.activation, t0, in_s, out_s, d);
                            executed += 1;
                            continue;
                        }
                    }
                    out_s.copy_from_slice(in_s);
                    ops::activate_bytes_in_place(out_s, l.activation);
                }
                OpKind::Depthwise => {
                    let (in_s, out_s, scr_s) =
                        split_io_scr(arena, t0.range(), to0.range(), &scr_range, li)?;
                    exec_depthwise(&l, t0, to0, blob, in_s, out_s, scr_s)?;
                }
                OpKind::ShiftConv => {
                    let (in_s, out_s, scr_s) =
                        split_io_scr(arena, t0.range(), to0.range(), &scr_range, li)?;
                    exec_shiftconv(&l, t0, to0, blob, in_s, out_s, scr_s)?;
                }
                OpKind::Conv => {
                    let (in_s, out_s, scr_s) =
                        split_io_scr(arena, t0.range(), to0.range(), &scr_range, li)?;
                    exec_conv(&l, t0, to0, blob, in_s, out_s, scr_s)?;
                }
                OpKind::CostVol1d => {
                    let t1 = self.tensor(l.in1)?;
                    let to1 = self.tensor(l.out1)?;
                    let len = usize::from(t0.w);
                    let nd = usize::from(to0.w);
                    if t0.range() == t1.range() {
                        let [lr, sad, ssd] = arena
                            .get_disjoint_mut([t0.range(), to0.range(), to1.range()])
                            .map_err(overlap_err)?;
                        kernels::u0a_bytes(lr, lr, sad, ssd, len, nd)?;
                    } else {
                        let [left, right, sad, ssd] = arena
                            .get_disjoint_mut([t0.range(), t1.range(), to0.range(), to1.range()])
                            .map_err(overlap_err)?;
                        kernels::u0a_bytes(left, right, sad, ssd, len, nd)?;
                    }
                }
                OpKind::Requant => {
                    let [in_s, out_s] = arena
                        .get_disjoint_mut([t0.range(), to0.range()])
                        .map_err(overlap_err)?;
                    let mut cur = BlobCursor::new(blob);
                    let rq = cur.take_rq32(usize::from(t0.c), l.zp_out)?;
                    ops::requant_s32_bytes(
                        in_s,
                        out_s,
                        t0.pixels(),
                        usize::from(t0.c),
                        rq,
                        l.activation,
                    );
                }
                OpKind::Pool => {
                    let [in_s, out_s] = arena
                        .get_disjoint_mut([t0.range(), to0.range()])
                        .map_err(overlap_err)?;
                    ops::pool2d_s8_bytes(in_s, out_s, make_pool_spec(&l, t0, to0, aux0)?)?;
                    ops::activate_bytes_in_place(out_s, l.activation);
                }
                OpKind::Upsample => {
                    let [in_s, out_s] = arena
                        .get_disjoint_mut([t0.range(), to0.range()])
                        .map_err(overlap_err)?;
                    ops::upsample2d_s8_bytes(
                        in_s,
                        out_s,
                        UpsampleSpec {
                            kind: UpsampleKind::from_u32(aux0)?,
                            in_h: usize::from(t0.h),
                            in_w: usize::from(t0.w),
                            out_h: usize::from(to0.h),
                            out_w: usize::from(to0.w),
                            c: usize::from(t0.c),
                        },
                    )?;
                }
                OpKind::Add | OpKind::Mul | OpKind::ConcatC => {
                    let t1 = self.tensor(l.in1)?;
                    if t0.range() == t1.range() {
                        let [a, out_s] = arena
                            .get_disjoint_mut([t0.range(), to0.range()])
                            .map_err(overlap_err)?;
                        exec_binary(&l, t0, t1, aux0, a, a, out_s);
                    } else {
                        let [a, b, out_s] = arena
                            .get_disjoint_mut([t0.range(), t1.range(), to0.range()])
                            .map_err(overlap_err)?;
                        exec_binary(&l, t0, t1, aux0, a, b, out_s);
                    }
                }
                OpKind::LinearHead => {
                    let [in_s, out_s] = arena
                        .get_disjoint_mut([t0.range(), to0.range()])
                        .map_err(overlap_err)?;
                    exec_linear_head(&l, t0, to0, blob, in_s, out_s)?;
                }
            }
            executed += 1;
        }
        Ok((executed, skipped_tiles))
    }
}

type IoScratch<'b> = (&'b [u8], &'b mut [u8], &'b mut [u8]);

fn split_io_scr<'b>(
    arena: &'b mut [u8],
    in_r: Range<usize>,
    out_r: Range<usize>,
    scr_r: &Range<usize>,
    layer: u16,
) -> Result<IoScratch<'b>, AfnnError> {
    let err = |_| AfnnError::TensorOverlap { layer };
    if scr_r.is_empty() {
        let [i, o] = arena.get_disjoint_mut([in_r, out_r]).map_err(err)?;
        Ok((i, o, &mut []))
    } else {
        let [i, o, s] = arena
            .get_disjoint_mut([in_r, out_r, scr_r.clone()])
            .map_err(err)?;
        Ok((i, o, s))
    }
}

struct ActiveDelta<'a> {
    dirty: &'a [u8],
    th: usize,
    tw: usize,
    feat_cache: &'a mut [u8],
}

fn make_pool_spec(
    l: &LayerDesc,
    t0: TensorDesc,
    to0: TensorDesc,
    aux0: u32,
) -> Result<PoolSpec, AfnnError> {
    Ok(PoolSpec {
        kind: PoolKind::from_u32(aux0)?,
        in_h: usize::from(t0.h),
        in_w: usize::from(t0.w),
        out_h: usize::from(to0.h),
        out_w: usize::from(to0.w),
        c: usize::from(t0.c),
        kh: usize::from(l.kh),
        kw: usize::from(l.kw),
        sh: usize::from(l.sh),
        sw: usize::from(l.sw),
        ph: usize::from(l.ph),
        pw: usize::from(l.pw),
    })
}

fn make_conv_spec(l: &LayerDesc, t0: TensorDesc, to0: TensorDesc) -> Conv2dSpec {
    Conv2dSpec {
        in_h: usize::from(t0.h),
        in_w: usize::from(t0.w),
        cin: usize::from(t0.c),
        out_h: usize::from(to0.h),
        out_w: usize::from(to0.w),
        cout: usize::from(to0.c),
        kh: usize::from(l.kh),
        kw: usize::from(l.kw),
        sh: usize::from(l.sh),
        sw: usize::from(l.sw),
        ph: usize::from(l.ph),
        pw: usize::from(l.pw),
        dh: usize::from(l.dh),
        dw: usize::from(l.dw),
        pad_val: l.pad_val,
    }
}

fn validate_layer_params(
    l: &LayerDesc,
    t0: TensorDesc,
    t1: Option<TensorDesc>,
    to0: TensorDesc,
    to1: Option<TensorDesc>,
    blob: &[u8],
    aux0: u32,
) -> Result<(), AfnnError> {
    let cin = usize::from(t0.c);
    let cout = usize::from(to0.c);
    let mut cur = BlobCursor::new(blob);
    match l.op {
        OpKind::Pointwise => {
            require_dtype(t0, TensorDtype::I8)?;
            require_dtype(to0, TensorDtype::I8)?;
            require_shape(t0.h == to0.h && t0.w == to0.w, "pw hw mismatch")?;
            validate_pw_params(l.precision, cin, cout, aux0 as usize, l.zp_out, &mut cur)
        }
        OpKind::Depthwise => {
            require_dtype(t0, TensorDtype::I8)?;
            require_dtype(to0, TensorDtype::I8)?;
            require_shape(cin == cout, "dw cin != cout")?;
            require_shape(l.sh == l.sw && l.dh == 1 && l.dw == 1, "dw stride/dilation")?;
            let (ksize, allow_s2, is_w5) = match l.precision {
                PrecisionTag::K2aDw3W8A8 => (3, true, false),
                PrecisionTag::K2bDw5W8A8 => (5, false, false),
                PrecisionTag::U4dDw3W5S16 => (3, false, true),
                p => return Err(AfnnError::InvalidPrecision(p as u8)),
            };
            require_shape(
                usize::from(l.kh) == ksize && usize::from(l.kw) == ksize,
                "dw kernel size",
            )?;
            require_shape(l.sh == 1 || (allow_s2 && l.sh == 2), "dw stride")?;
            make_conv_spec(l, t0, to0).validate()?;
            let w = cur.take(check_mul(cin.div_ceil(8) * 8, ksize * ksize, "dw w")?)?;
            if is_w5 {
                kernels::validate_i8_range_bytes(w, W5_MIN, W5_MAX)?;
                cur.take_rq16(cin, l.zp_out)?.validate(cin)
            } else {
                kernels::validate_i8_range_bytes(w, Q7_SYM_MIN, Q7_SYM_MAX)?;
                cur.take_rq32(cin, l.zp_out)?.validate(cin)
            }
        }
        OpKind::ShiftConv => {
            require_dtype(t0, TensorDtype::I8)?;
            require_dtype(to0, TensorDtype::I8)?;
            if l.precision != PrecisionTag::U4aShift {
                return Err(AfnnError::InvalidPrecision(l.precision as u8));
            }
            require_shape(
                cin == cout && l.sh == l.sw && (l.sh == 1 || l.sh == 2),
                "u4a cfg",
            )?;
            let pad_h = usize::from(t0.h) + 2 * usize::from(l.ph);
            let pad_w = usize::from(t0.w) + 2 * usize::from(l.pw);
            let in_len = check_mul(check_mul(pad_h, pad_w, "u4a")?, cin, "u4a")?;
            let center = (usize::from(l.ph) * pad_w + usize::from(l.pw)) * cin;
            let groups = cin.div_ceil(8);
            let so = cur.take(check_mul(groups, 4, "u4a so")?)?;
            let s = DwPadShape {
                h: usize::from(to0.h),
                w: usize::from(to0.w),
                c: cin,
                stride: usize::from(l.sh),
                in_w: pad_w,
            };
            kernels::validate_shift_offsets(in_len, center, s, |g| read_i32_le(so, g * 4))
        }
        OpKind::Conv => {
            require_dtype(t0, TensorDtype::I8)?;
            require_dtype(to0, TensorDtype::I8)?;
            let spec = make_conv_spec(l, t0, to0);
            spec.validate()?;
            match l.precision {
                PrecisionTag::K3cWino3W8A8 => {
                    require_shape(
                        l.kh == 3
                            && l.kw == 3
                            && l.sh == 1
                            && l.sw == 1
                            && l.ph == 1
                            && l.pw == 1
                            && l.dh == 1
                            && l.dw == 1,
                        "k3c requires 3x3 s1 p1 d1",
                    )?;
                    require_shape(
                        cin >= 16 && cin.is_multiple_of(16) && cout >= 4 && cout.is_multiple_of(4),
                        "k3c cin%16 cout%4",
                    )?;
                    let u = cur.take(check_mul(check_mul(cout, cin, "k3c u")?, 16, "k3c u")?)?;
                    kernels::validate_i8_range_bytes(u, Q7_SYM_MIN, Q7_SYM_MAX)?;
                    cur.take_rq32(cout, l.zp_out)?.validate(cout)
                }
                PrecisionTag::W8A8General => {
                    let wn =
                        check_mul(check_mul(cout, spec.kh * spec.kw, "conv w")?, cin, "conv w")?;
                    let _ = cur.take(wn)?;
                    cur.take_rq32(cout, l.zp_out)?.validate(cout)
                }
                p => Err(AfnnError::InvalidPrecision(p as u8)),
            }
        }
        OpKind::CostVol1d => {
            if l.precision != PrecisionTag::U0aCostVolU16 {
                return Err(AfnnError::InvalidPrecision(l.precision as u8));
            }
            let tr = t1.ok_or(AfnnError::InvalidShape("u0a missing right"))?;
            let tssd = to1.ok_or(AfnnError::InvalidShape("u0a missing ssd"))?;
            require_dtype(t0, TensorDtype::U16)?;
            require_dtype(tr, TensorDtype::U16)?;
            require_dtype(to0, TensorDtype::U32)?;
            require_dtype(tssd, TensorDtype::U64)?;
            require_shape(
                t0.h == 1 && t0.c == 1 && tr.h == 1 && tr.c == 1,
                "u0a input must be 1xLx1",
            )?;
            require_shape(
                to0.h == 1 && to0.c == 1 && tssd.h == 1 && tssd.c == 1 && to0.w == tssd.w,
                "u0a output must be 1xDx1",
            )?;
            let r_need = usize::from(t0.w) + usize::from(to0.w) - 1;
            require_shape(usize::from(tr.w) >= r_need, "u0a right strip too short")
        }
        OpKind::Requant => {
            require_dtype(t0, TensorDtype::I32)?;
            require_dtype(to0, TensorDtype::I8)?;
            require_shape(
                t0.h == to0.h && t0.w == to0.w && cin == cout,
                "requant shape",
            )?;
            cur.take_rq32(cout, l.zp_out)?.validate(cout)
        }
        OpKind::Activate => {
            require_dtype(t0, TensorDtype::I8)?;
            require_dtype(to0, TensorDtype::I8)?;
            require_shape(t0.h == to0.h && t0.w == to0.w && cin == cout, "act shape")
        }
        OpKind::Pool => {
            require_dtype(t0, TensorDtype::I8)?;
            require_dtype(to0, TensorDtype::I8)?;
            require_shape(cin == cout, "pool cin != cout")?;
            make_pool_spec(l, t0, to0, aux0)?.validate()
        }
        OpKind::Upsample => {
            require_dtype(t0, TensorDtype::I8)?;
            require_dtype(to0, TensorDtype::I8)?;
            require_shape(cin == cout, "upsample cin != cout")?;
            let _ = UpsampleKind::from_u32(aux0)?;
            Ok(())
        }
        OpKind::Add | OpKind::Mul => {
            let tb = t1.ok_or(AfnnError::InvalidShape("binary missing in1"))?;
            require_dtype(t0, TensorDtype::I8)?;
            require_dtype(tb, TensorDtype::I8)?;
            require_dtype(to0, TensorDtype::I8)?;
            require_shape(
                t0.h == to0.h && t0.w == to0.w && t0.c == tb.c && t0.c == to0.c,
                "binary shape",
            )?;
            require_shape(
                (tb.h == t0.h && tb.w == t0.w) || (tb.h == 1 && tb.w == 1),
                "binary in1 must match or be 1x1xC",
            )?;
            BinaryQuant {
                mult_a: aux0 as i32,
                mult_b: l.aux1 as i32,
                shift_a: l.shift_a,
                shift_b: l.shift_b,
                zp_a: l.zp_a,
                zp_b: l.zp_b,
                zp_out: l.zp_out,
                act: l.activation,
            }
            .validate()
        }
        OpKind::ConcatC => {
            let tb = t1.ok_or(AfnnError::InvalidShape("concat missing in1"))?;
            require_shape(
                t0.dtype == tb.dtype && t0.dtype == to0.dtype,
                "concat dtype",
            )?;
            require_shape(
                t0.h == tb.h && t0.w == tb.w && t0.h == to0.h && t0.w == to0.w,
                "concat hw",
            )?;
            require_shape(cin + usize::from(tb.c) == cout, "concat c sum")
        }
        OpKind::LinearHead => {
            require_dtype(t0, TensorDtype::I8)?;
            require_dtype(to0, TensorDtype::I32)?;
            require_shape(t0.h == to0.h && t0.w == to0.w, "head hw mismatch")?;
            match l.precision {
                PrecisionTag::K1aW8A8 => {
                    require_shape(
                        cin >= 16 && cin.is_multiple_of(16) && cout >= 4 && cout.is_multiple_of(4),
                        "k1a head cin%16 cout%4",
                    )?;
                    let w = cur.take(check_mul(cout, cin, "head w")?)?;
                    kernels::validate_i8_range_bytes(w, Q7_SYM_MIN, Q7_SYM_MAX)?;
                }
                PrecisionTag::W8A8General => {
                    let _ = cur.take(check_mul(cout, cin, "head w")?)?;
                }
                p => return Err(AfnnError::InvalidPrecision(p as u8)),
            }
            cur.take_rq32(cout, 0)?.validate(cout)
        }
    }
}

fn validate_pw_params(
    prec: PrecisionTag,
    cin: usize,
    cout: usize,
    aux: usize,
    zp_out: i8,
    cur: &mut BlobCursor<'_>,
) -> Result<(), AfnnError> {
    match prec {
        PrecisionTag::K1aW8A8 => {
            require_shape(
                cin >= 16 && cin.is_multiple_of(16) && cout >= 4 && cout.is_multiple_of(4),
                "k1a cin%16 cout%4",
            )?;
            let w = cur.take(check_mul(cout, cin, "k1a w")?)?;
            kernels::validate_i8_range_bytes(w, Q7_SYM_MIN, Q7_SYM_MAX)?;
        }
        PrecisionTag::K7aW8A8Blk50 => {
            require_shape(cout >= 4 && cout.is_multiple_of(4), "k7a cout%4")?;
            let total = check_mul(cout / 4, aux, "k7a blk")?;
            let w = cur.take(check_mul(total, 64, "k7a w")?)?;
            kernels::validate_i8_range_bytes(w, Q7_SYM_MIN, Q7_SYM_MAX)?;
            let bo = cur.take(check_mul(total, 2, "k7a bo")?)?;
            kernels::validate_blk_off_bytes(bo, total, 16, 1, cin)?;
        }
        PrecisionTag::K4bW4A8Vtbl => {
            require_shape(cout >= 2 && cout.is_multiple_of(2), "k4b cout%2")?;
            let _ = cur.take(check_mul(cout / 2, cin, "k4b w")?)?;
            let lut = cur.take(16)?;
            kernels::validate_i8_range_bytes(lut, W4_MIN, W4_MAX)?;
        }
        PrecisionTag::K4cW4A8Linear => {
            require_shape(cout >= 2 && cout.is_multiple_of(2), "k4c cout%2")?;
            let _ = cur.take(check_mul(cout / 2, cin, "k4c w")?)?;
        }
        PrecisionTag::U3bW4A8Bcsr => {
            require_shape(cout >= 2 && cout.is_multiple_of(2), "u3b cout%2")?;
            let _ = cur.take(check_mul(aux, 16, "u3b w")?)?;
            let bo = cur.take(check_mul(aux, 2, "u3b bo")?)?;
            let rp = cur.take(check_mul(cout / 2 + 1, 4, "u3b rp")?)?;
            kernels::validate_row_ptr_bytes(rp, cout / 2, Some(aux))?;
            kernels::validate_blk_off_bytes(bo, aux, 16, 1, cin)?;
        }
        PrecisionTag::U0bW158A8Tl2 => {
            require_shape(cout >= 16 && cout.is_multiple_of(16), "u0b cout%16")?;
            let g = cin.div_ceil(3);
            let pg = check_mul(cout / 16, g, "u0b pg")?;
            let wi = cur.take(check_mul(pg, 8, "u0b wi")?)?;
            kernels::validate_tl2_idx(wi)?;
            let _ = cur.take(check_mul(pg, 2, "u0b ws")?)?;
            let _ = cur.take(check_mul(cout, 2, "u0b sc")?)?;
        }
        PrecisionTag::K7cW158A8Blk50 => {
            require_shape(cout >= 16 && cout.is_multiple_of(16), "k7c cout%16")?;
            let g = cin.div_ceil(3);
            let total = check_mul(cout / 16, aux, "k7c blk")?;
            let wi = cur.take(check_mul(total, 32, "k7c wi")?)?;
            kernels::validate_tl2_idx(wi)?;
            let _ = cur.take(check_mul(total, 8, "k7c ws")?)?;
            let _ = cur.take(check_mul(cout, 2, "k7c sc")?)?;
            let bo = cur.take(check_mul(total, 2, "k7c bo")?)?;
            kernels::validate_blk_off_bytes(bo, total, 64, 16, g * 16)?;
        }
        PrecisionTag::U3cW158A8Bcsr => {
            require_shape(cout >= 16 && cout.is_multiple_of(16), "u3c cout%16")?;
            let g = cin.div_ceil(3);
            let wi = cur.take(check_mul(aux, 32, "u3c wi")?)?;
            kernels::validate_tl2_idx(wi)?;
            let _ = cur.take(check_mul(aux, 8, "u3c ws")?)?;
            let _ = cur.take(check_mul(cout, 2, "u3c sc")?)?;
            let bo = cur.take(check_mul(aux, 2, "u3c bo")?)?;
            let rp = cur.take(check_mul(cout / 16 + 1, 4, "u3c rp")?)?;
            kernels::validate_row_ptr_bytes(rp, cout / 16, Some(aux))?;
            kernels::validate_blk_off_bytes(bo, aux, 64, 16, g * 16)?;
        }
        PrecisionTag::U1eW1A8Lut4 => {
            require_shape(cout >= 16 && cout.is_multiple_of(16), "u1e cout%16")?;
            let g = cin.div_ceil(4);
            let _ = cur.take(check_mul(check_mul(cout / 16, g, "u1e")?, 8, "u1e")?)?;
            let _ = cur.take(check_mul(cout, 2, "u1e sc")?)?;
        }
        PrecisionTag::W8A8General => {
            let _ = cur.take(check_mul(cout, cin, "pw w")?)?;
        }
        p => return Err(AfnnError::InvalidPrecision(p as u8)),
    }
    cur.take_rq32(cout, zp_out)?.validate(cout)
}

fn zero_pad_rows(src: &[u8], dst: &mut [u8], m: usize, cin: usize, kp: usize) {
    for r in 0..m {
        let d = r * kp;
        dst[d..d + cin].copy_from_slice(&src[r * cin..(r + 1) * cin]);
        dst[d + cin..d + kp].fill(0);
    }
}

fn exec_pointwise(
    l: &LayerDesc,
    dims: (usize, usize, usize), // (m, cin, cout)
    params: (&[u8], u32),
    in_s: &[u8],
    out_s: &mut [u8],
    scr_s: &mut [u8],
) -> Result<(), AfnnError> {
    let (m, cin, cout) = dims;
    if m == 0 {
        return Ok(());
    }
    let (blob, aux0) = params;
    let aux = aux0 as usize;
    let mut cur = BlobCursor::new(blob);
    match l.precision {
        PrecisionTag::K1aW8A8 => {
            let w = cur.take(cout * cin)?;
            let rq = cur.take_rq32(cout, l.zp_out)?;
            kernels::k1a_bytes_s8(
                in_s,
                w,
                out_s,
                K1Shape {
                    m,
                    n: cout,
                    k: cin,
                    a_stride: cin,
                },
                rq,
            )?;
        }
        PrecisionTag::K7aW8A8Blk50 => {
            let total = (cout / 4) * aux;
            let w = cur.take(total * 64)?;
            let bo = cur.take(total * 2)?;
            let rq = cur.take_rq32(cout, l.zp_out)?;
            kernels::k7a_bytes(
                in_s,
                w,
                bo,
                out_s,
                K7aShape {
                    m,
                    n: cout,
                    k: cin,
                    n_blk: aux,
                },
                rq,
            )?;
        }
        PrecisionTag::K4bW4A8Vtbl => {
            let w = cur.take((cout / 2) * cin)?;
            let lut = cur.take(16)?;
            let rq = cur.take_rq32(cout, l.zp_out)?;
            kernels::k4_bytes(
                in_s,
                w,
                Some(lut),
                out_s,
                GemmShape { m, n: cout, k: cin },
                rq,
            )?;
        }
        PrecisionTag::K4cW4A8Linear => {
            let w = cur.take((cout / 2) * cin)?;
            let rq = cur.take_rq32(cout, l.zp_out)?;
            kernels::k4_bytes(in_s, w, None, out_s, GemmShape { m, n: cout, k: cin }, rq)?;
        }
        PrecisionTag::U3bW4A8Bcsr => {
            let w = cur.take(aux * 16)?;
            let bo = cur.take(aux * 2)?;
            let rp = cur.take((cout / 2 + 1) * 4)?;
            let rq = cur.take_rq32(cout, l.zp_out)?;
            kernels::u3b_bytes(
                in_s,
                (w, bo, rp),
                out_s,
                GemmShape { m, n: cout, k: cin },
                rq,
            )?;
        }
        PrecisionTag::U0bW158A8Tl2 | PrecisionTag::K7cW158A8Blk50 | PrecisionTag::U3cW158A8Bcsr => {
            let g = cin.div_ceil(3);
            let lut_b = align_up8(m * g * 16).ok_or(AfnnError::ArenaOverflow)?;
            let sh_b = align_up8(m).ok_or(AfnnError::ArenaOverflow)?;
            let (lut, rest) = scr_s.split_at_mut(lut_b);
            let (shifts, pad_buf) = rest.split_at_mut(sh_b);
            if cin.is_multiple_of(3) {
                kernels::k5b_lut_bytes(in_s, lut, shifts, m, g)?;
            } else {
                zero_pad_rows(in_s, pad_buf, m, cin, g * 3);
                kernels::k5b_lut_bytes(pad_buf, lut, shifts, m, g)?;
            }
            let ls = LutGemmShape { m, n: cout, g };
            match l.precision {
                PrecisionTag::U0bW158A8Tl2 => {
                    let pg = (cout / 16) * g;
                    let wi = cur.take(pg * 8)?;
                    let ws = cur.take(pg * 2)?;
                    let sc = cur.take(cout * 2)?;
                    let rq = cur.take_rq32(cout, l.zp_out)?;
                    kernels::u0b_bytes(lut, shifts, (wi, ws, sc), out_s, ls, rq)?;
                }
                PrecisionTag::K7cW158A8Blk50 => {
                    let total = (cout / 16) * aux;
                    let wi = cur.take(total * 32)?;
                    let ws = cur.take(total * 8)?;
                    let sc = cur.take(cout * 2)?;
                    let bo = cur.take(total * 2)?;
                    let rq = cur.take_rq32(cout, l.zp_out)?;
                    kernels::k7c_bytes(lut, shifts, (wi, ws, sc, bo, aux), out_s, ls, rq)?;
                }
                _ => {
                    let wi = cur.take(aux * 32)?;
                    let ws = cur.take(aux * 8)?;
                    let sc = cur.take(cout * 2)?;
                    let bo = cur.take(aux * 2)?;
                    let rp = cur.take((cout / 16 + 1) * 4)?;
                    let rq = cur.take_rq32(cout, l.zp_out)?;
                    kernels::u3c_bytes(lut, shifts, (wi, ws, sc, bo, rp), out_s, ls, rq)?;
                }
            }
        }
        PrecisionTag::U1eW1A8Lut4 => {
            let g = cin.div_ceil(4);
            let lut_b = align_up8(m * g * 8).ok_or(AfnnError::ArenaOverflow)?;
            let sh_b = align_up8(m).ok_or(AfnnError::ArenaOverflow)?;
            let (lut, rest) = scr_s.split_at_mut(lut_b);
            let (shifts, pad_buf) = rest.split_at_mut(sh_b);
            if cin.is_multiple_of(4) {
                kernels::u1d_bytes(in_s, lut, shifts, m, g)?;
            } else {
                zero_pad_rows(in_s, pad_buf, m, cin, g * 4);
                kernels::u1d_bytes(pad_buf, lut, shifts, m, g)?;
            }
            let wn = cur.take((cout / 16) * g * 8)?;
            let sc = cur.take(cout * 2)?;
            let rq = cur.take_rq32(cout, l.zp_out)?;
            kernels::u1e_bytes(
                lut,
                shifts,
                wn,
                sc,
                out_s,
                LutGemmShape { m, n: cout, g },
                rq,
            )?;
        }
        PrecisionTag::W8A8General => {
            let w = cur.take(cout * cin)?;
            let rq = cur.take_rq32(cout, l.zp_out)?;
            let spec = Conv2dSpec {
                in_h: 1,
                in_w: m,
                cin,
                out_h: 1,
                out_w: m,
                cout,
                kh: 1,
                kw: 1,
                sh: 1,
                sw: 1,
                ph: 0,
                pw: 0,
                dh: 1,
                dw: 1,
                pad_val: 0,
            };
            ops::conv2d_s8_bytes(in_s, w, out_s, spec, rq, l.activation);
            return Ok(());
        }
        p => return Err(AfnnError::InvalidPrecision(p as u8)),
    }
    ops::activate_bytes_in_place(out_s, l.activation);
    Ok(())
}

fn exec_pw_delta(
    l: &LayerDesc,
    t0: TensorDesc,
    to0: TensorDesc,
    params: (&[u8], u32),
    bufs: (&[u8], &mut [u8], &mut [u8]),
    d: &mut ActiveDelta<'_>,
) -> Result<usize, AfnnError> {
    let (in_s, out_s, scr_s) = bufs;
    let (h, w, cin, cout) = (
        usize::from(t0.h),
        usize::from(t0.w),
        usize::from(t0.c),
        usize::from(to0.c),
    );
    let mut skipped = 0_usize;
    for ty in 0..d.th {
        let y0 = ty * h / d.th;
        let y1 = (ty + 1) * h / d.th;
        for tx in 0..d.tw {
            let x0 = tx * w / d.tw;
            let x1 = (tx + 1) * w / d.tw;
            let is_dirty = d.dirty[ty * d.tw + tx] != 0;
            if !is_dirty {
                skipped += 1;
            }
            let span = x1 - x0;
            if span == 0 {
                continue;
            }
            for y in y0..y1 {
                let o0 = (y * w + x0) * cout;
                let o1 = o0 + span * cout;
                if !is_dirty {
                    out_s[o0..o1].copy_from_slice(&d.feat_cache[o0..o1]);
                } else {
                    let i0 = (y * w + x0) * cin;
                    let i1 = i0 + span * cin;
                    exec_pointwise(
                        l,
                        (span, cin, cout),
                        params,
                        &in_s[i0..i1],
                        &mut out_s[o0..o1],
                        scr_s,
                    )?;
                    d.feat_cache[o0..o1].copy_from_slice(&out_s[o0..o1]);
                }
            }
        }
    }
    Ok(skipped)
}

fn exec_act_delta(
    act: Activation,
    t0: TensorDesc,
    in_s: &[u8],
    out_s: &mut [u8],
    d: &mut ActiveDelta<'_>,
) -> usize {
    let (h, w, c) = (usize::from(t0.h), usize::from(t0.w), usize::from(t0.c));
    let mut skipped = 0_usize;
    for ty in 0..d.th {
        let y0 = ty * h / d.th;
        let y1 = (ty + 1) * h / d.th;
        for tx in 0..d.tw {
            let x0 = tx * w / d.tw;
            let x1 = (tx + 1) * w / d.tw;
            let is_dirty = d.dirty[ty * d.tw + tx] != 0;
            if !is_dirty {
                skipped += 1;
            }
            for y in y0..y1 {
                let o0 = (y * w + x0) * c;
                let o1 = (y * w + x1) * c;
                if !is_dirty {
                    out_s[o0..o1].copy_from_slice(&d.feat_cache[o0..o1]);
                } else {
                    out_s[o0..o1].copy_from_slice(&in_s[o0..o1]);
                    ops::activate_bytes_in_place(&mut out_s[o0..o1], act);
                    d.feat_cache[o0..o1].copy_from_slice(&out_s[o0..o1]);
                }
            }
        }
    }
    skipped
}

fn exec_depthwise(
    l: &LayerDesc,
    t0: TensorDesc,
    to0: TensorDesc,
    blob: &[u8],
    in_s: &[u8],
    out_s: &mut [u8],
    scr_s: &mut [u8],
) -> Result<(), AfnnError> {
    let c = usize::from(t0.c);
    let pad_h = usize::from(t0.h) + 2 * usize::from(l.ph);
    let pad_w = usize::from(t0.w) + 2 * usize::from(l.pw);
    ops::pad_nhwc_bytes(
        in_s,
        scr_s,
        PadSpec {
            in_h: usize::from(t0.h),
            in_w: usize::from(t0.w),
            c,
            pad_top: usize::from(l.ph),
            pad_left: usize::from(l.pw),
            out_h: pad_h,
            out_w: pad_w,
            pad_val: l.pad_val,
        },
    )?;
    let s = DwPadShape {
        h: usize::from(to0.h),
        w: usize::from(to0.w),
        c,
        stride: usize::from(l.sh),
        in_w: pad_w,
    };
    let mut cur = BlobCursor::new(blob);
    match l.precision {
        PrecisionTag::K2aDw3W8A8 => {
            let w = cur.take(c.div_ceil(8) * 72)?;
            let rq = cur.take_rq32(c, l.zp_out)?;
            kernels::k2_bytes(if l.sh == 1 { 0 } else { 1 }, scr_s, w, out_s, s, rq)?;
        }
        PrecisionTag::K2bDw5W8A8 => {
            let w = cur.take(c.div_ceil(8) * 200)?;
            let rq = cur.take_rq32(c, l.zp_out)?;
            kernels::k2_bytes(2, scr_s, w, out_s, s, rq)?;
        }
        PrecisionTag::U4dDw3W5S16 => {
            let w = cur.take(c.div_ceil(8) * 72)?;
            let rq16 = cur.take_rq16(c, l.zp_out)?;
            kernels::u4d_bytes(scr_s, w, out_s, s, rq16)?;
        }
        p => return Err(AfnnError::InvalidPrecision(p as u8)),
    }
    ops::activate_bytes_in_place(out_s, l.activation);
    Ok(())
}

fn exec_shiftconv(
    l: &LayerDesc,
    t0: TensorDesc,
    to0: TensorDesc,
    blob: &[u8],
    in_s: &[u8],
    out_s: &mut [u8],
    scr_s: &mut [u8],
) -> Result<(), AfnnError> {
    let c = usize::from(t0.c);
    let pad_h = usize::from(t0.h) + 2 * usize::from(l.ph);
    let pad_w = usize::from(t0.w) + 2 * usize::from(l.pw);
    let in_len = pad_h * pad_w * c;
    ops::pad_nhwc_bytes(
        in_s,
        &mut scr_s[..in_len],
        PadSpec {
            in_h: usize::from(t0.h),
            in_w: usize::from(t0.w),
            c,
            pad_top: usize::from(l.ph),
            pad_left: usize::from(l.pw),
            out_h: pad_h,
            out_w: pad_w,
            pad_val: l.pad_val,
        },
    )?;
    let center = (usize::from(l.ph) * pad_w + usize::from(l.pw)) * c;
    let mut cur = BlobCursor::new(blob);
    let so = cur.take(c.div_ceil(8) * 4)?;
    kernels::u4a_bytes(
        &scr_s[..in_len],
        center,
        so,
        out_s,
        DwPadShape {
            h: usize::from(to0.h),
            w: usize::from(to0.w),
            c,
            stride: usize::from(l.sh),
            in_w: pad_w,
        },
    )?;
    ops::activate_bytes_in_place(out_s, l.activation);
    Ok(())
}

fn exec_conv(
    l: &LayerDesc,
    t0: TensorDesc,
    to0: TensorDesc,
    blob: &[u8],
    in_s: &[u8],
    out_s: &mut [u8],
    scr_s: &mut [u8],
) -> Result<(), AfnnError> {
    let mut cur = BlobCursor::new(blob);
    match l.precision {
        PrecisionTag::K3cWino3W8A8 => {
            let (h, w, cin, cout) = (
                usize::from(t0.h),
                usize::from(t0.w),
                usize::from(t0.c),
                usize::from(to0.c),
            );
            let he = (h + 1) & !1;
            let we = (w + 1) & !1;
            let a8 = |n: usize| align_up8(n).ok_or(AfnnError::ArenaOverflow);
            let ip_b = a8((he + 2) * (we + 2) * cin)?;
            let tiles = (he / 2) * (we / 2);
            let v_b = a8(tiles * cin * 16)?;
            let m_b = a8(tiles * cout * 64)?;
            let (in_pad, rest) = scr_s.split_at_mut(ip_b);
            let (v_buf, rest) = rest.split_at_mut(v_b);
            let (m_buf, out_tmp) = rest.split_at_mut(m_b);
            ops::pad_nhwc_bytes(
                in_s,
                in_pad,
                PadSpec {
                    in_h: h,
                    in_w: w,
                    c: cin,
                    pad_top: 1,
                    pad_left: 1,
                    out_h: he + 2,
                    out_w: we + 2,
                    pad_val: l.pad_val,
                },
            )?;
            let u = cur.take(16 * cout * cin)?;
            let rq = cur.take_rq32(cout, l.zp_out)?;
            let ws = WinoShape {
                h: he,
                w: we,
                cin,
                cout,
            };
            if he == h && we == w {
                kernels::k3c_bytes(in_pad, u, out_s, (v_buf, m_buf), ws, rq)?;
            } else {
                kernels::k3c_bytes(in_pad, u, out_tmp, (v_buf, m_buf), ws, rq)?;
                for y in 0..h {
                    let s0 = y * we * cout;
                    let d0 = y * w * cout;
                    out_s[d0..d0 + w * cout].copy_from_slice(&out_tmp[s0..s0 + w * cout]);
                }
            }
            ops::activate_bytes_in_place(out_s, l.activation);
            Ok(())
        }
        PrecisionTag::W8A8General => {
            let spec = make_conv_spec(l, t0, to0);
            let w = cur.take(spec.cout * spec.kh * spec.kw * spec.cin)?;
            let rq = cur.take_rq32(spec.cout, l.zp_out)?;
            ops::conv2d_s8_bytes(in_s, w, out_s, spec, rq, l.activation);
            Ok(())
        }
        p => Err(AfnnError::InvalidPrecision(p as u8)),
    }
}

fn exec_binary(
    l: &LayerDesc,
    t0: TensorDesc,
    t1: TensorDesc,
    aux0: u32,
    a: &[u8],
    b: &[u8],
    out_s: &mut [u8],
) {
    let px = t0.pixels();
    match l.op {
        OpKind::ConcatC => {
            let eb = t0.dtype.elem_bytes();
            ops::concat_c_bytes(
                a,
                b,
                out_s,
                px,
                usize::from(t0.c) * eb,
                usize::from(t1.c) * eb,
            );
        }
        OpKind::Add | OpKind::Mul => {
            let bcast = t1.h == 1 && t1.w == 1 && (t0.h != 1 || t0.w != 1);
            let q = BinaryQuant {
                mult_a: aux0 as i32,
                mult_b: l.aux1 as i32,
                shift_a: l.shift_a,
                shift_b: l.shift_b,
                zp_a: l.zp_a,
                zp_b: l.zp_b,
                zp_out: l.zp_out,
                act: l.activation,
            };
            if l.op == OpKind::Add {
                ops::add_s8_bytes(a, b, out_s, px, usize::from(t0.c), bcast, q);
            } else {
                ops::mul_s8_bytes(a, b, out_s, px, usize::from(t0.c), bcast, q);
            }
        }
        _ => {}
    }
}

fn exec_linear_head(
    l: &LayerDesc,
    t0: TensorDesc,
    to0: TensorDesc,
    blob: &[u8],
    in_s: &[u8],
    out_s: &mut [u8],
) -> Result<(), AfnnError> {
    let (m, cin, cout) = (t0.pixels(), usize::from(t0.c), usize::from(to0.c));
    let mut cur = BlobCursor::new(blob);
    let w = cur.take(cout * cin)?;
    let rq = cur.take_rq32(cout, 0)?;
    match l.precision {
        PrecisionTag::K1aW8A8 => {
            kernels::k1a_bytes_i32(
                in_s,
                w,
                out_s,
                K1Shape {
                    m,
                    n: cout,
                    k: cin,
                    a_stride: cin,
                },
            )?;
        }
        PrecisionTag::W8A8General => {
            for r in 0..m {
                let ib = r * cin;
                for co in 0..cout {
                    let wb = co * cin;
                    let mut acc = 0_i32;
                    for ci in 0..cin {
                        acc = acc.saturating_add(
                            i32::from(in_s[ib + ci] as i8) * i32::from(w[wb + ci] as i8),
                        );
                    }
                    write_i32_le(out_s, (r * cout + co) * 4, acc);
                }
            }
        }
        p => return Err(AfnnError::InvalidPrecision(p as u8)),
    }
    ops::scale_head_i32_bytes(out_s, m, cout, rq);
    Ok(())
}

// ---- `alloc`-gated deterministic `AFNN` v1 builder ----

#[cfg(feature = "alloc")]
mod builder {
    use alloc::vec::Vec;

    use super::*;
    use crate::afnn::{AlignedVec, Requant16, Requant32};

    /// Configuration for [`AfnnBuilder`].
    #[derive(Debug, Clone, Copy)]
    pub struct AfnnBuilderConfig {
        pub model_slot: ModelSlot,
        pub num_experts: u16,
        pub delta_tensor: Option<u16>,
        pub delta_keyframe_period: u16,
        pub delta_dirty_pct: u8,
        pub camera_id_hash: u32,
    }

    impl AfnnBuilderConfig {
        pub const fn simple(model_slot: ModelSlot) -> Self {
            Self {
                model_slot,
                num_experts: 1,
                delta_tensor: None,
                delta_keyframe_period: 0,
                delta_dirty_pct: 0,
                camera_id_hash: AFNN_CAMERA_ID_ANY,
            }
        }
    }

    /// Helper for writing 8-byte-aligned `AFNN` parameter blobs.
    #[derive(Default)]
    pub struct ParamBlob {
        buf: Vec<u8>,
    }

    impl ParamBlob {
        pub fn new() -> Self {
            Self { buf: Vec::new() }
        }

        fn pad8(&mut self) {
            let rem = self.buf.len() & 7;
            if rem != 0 {
                self.buf.resize(self.buf.len() + (8 - rem), 0);
            }
        }

        pub fn push_u8(&mut self, s: &[u8]) -> &mut Self {
            self.buf.extend_from_slice(s);
            self.pad8();
            self
        }

        pub fn push_i8(&mut self, s: &[i8]) -> &mut Self {
            self.buf.extend(s.iter().map(|&v| v as u8));
            self.pad8();
            self
        }

        pub fn push_u16(&mut self, s: &[u16]) -> &mut Self {
            for &v in s {
                self.buf.extend_from_slice(&v.to_le_bytes());
            }
            self.pad8();
            self
        }

        pub fn push_i16(&mut self, s: &[i16]) -> &mut Self {
            for &v in s {
                self.buf.extend_from_slice(&v.to_le_bytes());
            }
            self.pad8();
            self
        }

        pub fn push_u32(&mut self, s: &[u32]) -> &mut Self {
            for &v in s {
                self.buf.extend_from_slice(&v.to_le_bytes());
            }
            self.pad8();
            self
        }

        pub fn push_i32(&mut self, s: &[i32]) -> &mut Self {
            for &v in s {
                self.buf.extend_from_slice(&v.to_le_bytes());
            }
            self.pad8();
            self
        }

        pub fn push_rq32(&mut self, rq: Requant32<'_>) -> &mut Self {
            self.push_i32(rq.bias).push_i32(rq.mult).push_i32(rq.shift)
        }

        pub fn push_rq16(&mut self, rq: Requant16<'_>) -> &mut Self {
            self.push_i16(rq.bias).push_i16(rq.mult).push_i16(rq.shift)
        }

        pub fn as_bytes(&self) -> &[u8] {
            &self.buf
        }
    }

    impl AfnnBuilderConfig {
        pub const fn with_camera_id(mut self, camera_id_hash: u32) -> Self {
            self.camera_id_hash = camera_id_hash;
            self
        }
    }

    /// Deterministic `AFNN` v1 serializer (auto-computes arena/scratch/CRC32).
    pub struct AfnnBuilder {
        cfg: AfnnBuilderConfig,
        tensors: Vec<TensorDesc>,
        layers: Vec<LayerDesc>,
        expert_slots: Vec<ExpertSlot>,
        payload: Vec<u8>,
        arena_cursor: usize,
        router: Option<(u16, u32, i32)>, // (dim, rel_off, hyst)
    }

    impl AfnnBuilder {
        pub fn new(cfg: AfnnBuilderConfig) -> Self {
            Self {
                cfg,
                tensors: Vec::new(),
                layers: Vec::new(),
                expert_slots: Vec::new(),
                payload: Vec::new(),
                arena_cursor: 0,
                router: None,
            }
        }

        /// Allocates a new 8-byte-aligned tensor in the arena and returns its index.
        pub fn add_tensor(
            &mut self,
            shape: (u16, u16, u16),
            dtype: TensorDtype,
            flags: u8,
        ) -> Result<u16, AfnnError> {
            let (h, w, c) = shape;
            let len = check_mul(
                check_mul(usize::from(h), usize::from(w), "t hw")?,
                check_mul(usize::from(c), dtype.elem_bytes(), "t cb")?,
                "t len",
            )?;
            let off = self.arena_cursor;
            self.arena_cursor = check_add(
                off,
                align_up8(len).ok_or(AfnnError::ArenaOverflow)?,
                "arena",
            )?;
            let idx = u16::try_from(self.tensors.len())
                .map_err(|_| AfnnError::InvalidShape("too many tensors"))?;
            self.tensors.push(TensorDesc {
                arena_offset: u32::try_from(off).map_err(|_| AfnnError::ArenaOverflow)?,
                byte_len: u32::try_from(len).map_err(|_| AfnnError::ArenaOverflow)?,
                h,
                w,
                c,
                dtype,
                flags,
            });
            Ok(idx)
        }

        /// Configures the temporal tile-delta cache tensor and policy.
        pub fn set_delta_cache(&mut self, tensor: u16, keyframe_period: u16, dirty_pct: u8) {
            self.cfg.delta_tensor = Some(tensor);
            self.cfg.delta_keyframe_period = keyframe_period;
            self.cfg.delta_dirty_pct = dirty_pct;
        }

        fn push_payload(&mut self, bytes: &[u8]) -> Result<(u32, u32), AfnnError> {
            if bytes.is_empty() {
                return Ok((0, 0));
            }
            let rel = self.payload.len();
            self.payload.extend_from_slice(bytes);
            let rem = self.payload.len() & 7;
            if rem != 0 {
                self.payload.resize(self.payload.len() + (8 - rem), 0);
            }
            Ok((
                u32::try_from(rel).map_err(|_| AfnnError::ArenaOverflow)?,
                u32::try_from(bytes.len()).map_err(|_| AfnnError::ArenaOverflow)?,
            ))
        }

        /// Attaches a `U5a` `1`-of-`K` MoE router (`w` is `[num_experts, dim]`).
        pub fn set_router(
            &mut self,
            dim: u16,
            w: &[i8],
            bias: &[i32],
            hyst_margin: i32,
        ) -> Result<(), AfnnError> {
            let k = usize::from(self.cfg.num_experts);
            let w_need = check_mul(k, usize::from(dim), "router w")?;
            check_len("router.w", w.len(), w_need)?;
            check_len("router.bias", bias.len(), k)?;
            let mut pb = ParamBlob::new();
            pb.push_i8(&w[..w_need]).push_i32(&bias[..k]);
            let (rel, _) = self.push_payload(pb.as_bytes())?;
            self.router = Some((dim, rel, hyst_margin));
            Ok(())
        }

        /// Appends a non-MoE (or `expert_only`) layer with its parameter blob.
        pub fn add_layer(&mut self, mut desc: LayerDesc, params: &[u8]) -> Result<u16, AfnnError> {
            let (rel, len) = self.push_payload(params)?;
            desc.param_offset = rel;
            desc.param_len = len;
            let idx = u16::try_from(self.layers.len())
                .map_err(|_| AfnnError::InvalidShape("too many layers"))?;
            self.layers.push(desc);
            Ok(idx)
        }

        /// Appends a `1`-of-`K` `MOE_DISPATCH` layer with one `(params, aux_count)` per expert.
        pub fn add_moe_layer(
            &mut self,
            mut desc: LayerDesc,
            experts: &[(&[u8], u32)],
        ) -> Result<u16, AfnnError> {
            if experts.len() != usize::from(self.cfg.num_experts) {
                return Err(AfnnError::InvalidExpert {
                    expert: experts.len().min(usize::from(u16::MAX)) as u16,
                    count: self.cfg.num_experts,
                });
            }
            let base =
                u32::try_from(self.expert_slots.len()).map_err(|_| AfnnError::ArenaOverflow)?;
            for &(params, aux_count) in experts {
                let (rel, len) = self.push_payload(params)?;
                self.expert_slots.push(ExpertSlot {
                    param_offset: rel,
                    param_len: len,
                    aux_count,
                });
            }
            desc.flags |= LAYER_FLAG_MOE_DISPATCH;
            desc.param_offset = 0;
            desc.param_len = 0;
            desc.aux0 = base;
            let idx = u16::try_from(self.layers.len())
                .map_err(|_| AfnnError::InvalidShape("too many layers"))?;
            self.layers.push(desc);
            Ok(idx)
        }

        /// Serializes and self-validates the `AFNN` v1 container against [`AFNN_MAX_RAM_BYTES`].
        pub fn build(self) -> Result<AlignedVec, AfnnError> {
            self.build_with_ram_cap(AFNN_MAX_RAM_BYTES)
        }

        /// Serializes and self-validates the `AFNN` v1 container against `profile`'s
        /// `compute.ram_cap_bytes` (supporting `> 80 MiB` camera profiles such as `256 MiB`
        /// ARM64 bodies) and `camera_id_hash`.
        pub fn build_for_profile(
            self,
            profile: &gr_af_core::CameraProfile,
        ) -> Result<AlignedVec, AfnnError> {
            let cap = usize::try_from(profile.compute().ram_cap_bytes).unwrap_or(usize::MAX);
            let out = self.build_with_ram_cap(cap)?;
            let _ = AfnnModel::parse_for_profile(out.as_slice(), profile)?;
            Ok(out)
        }

        /// Serializes and self-validates the `AFNN` v1 container under an explicit
        /// `ram_cap_bytes` budget via [`AfnnModel::parse_with_ram_cap`].
        pub fn build_with_ram_cap(self, ram_cap_bytes: usize) -> Result<AlignedVec, AfnnError> {
            let mut scratch = 0_usize;
            if self.router.is_some() {
                scratch = scratch.max(
                    align_up8(usize::from(self.cfg.num_experts) * 4)
                        .ok_or(AfnnError::ArenaOverflow)?,
                );
            }
            for l in &self.layers {
                let t0 =
                    *self
                        .tensors
                        .get(usize::from(l.in0))
                        .ok_or(AfnnError::InvalidTensorIndex {
                            index: l.in0,
                            count: self.tensors.len() as u16,
                        })?;
                let to0 = *self.tensors.get(usize::from(l.out0)).ok_or(
                    AfnnError::InvalidTensorIndex {
                        index: l.out0,
                        count: self.tensors.len() as u16,
                    },
                )?;
                scratch = scratch.max(layer_scratch_bytes(l, t0, to0)?);
            }
            let scratch_off = self.arena_cursor;
            let arena_bytes = check_add(scratch_off, scratch, "arena+scratch")?;
            let (delta_tensor, delta_bytes, mut flags) = match self.cfg.delta_tensor {
                Some(idx) => {
                    let dt = *self.tensors.get(usize::from(idx)).ok_or(
                        AfnnError::InvalidTensorIndex {
                            index: idx,
                            count: self.tensors.len() as u16,
                        },
                    )?;
                    let db = align_up8(dt.byte_len as usize).ok_or(AfnnError::ArenaOverflow)?;
                    (idx, db, AFNN_FLAG_HAS_DELTA_CACHE)
                }
                None => (AFNN_NONE_U16, 0, 0),
            };
            let payload_off = AFNN_HEADER_BYTES
                + self.tensors.len() * AFNN_TENSOR_BYTES
                + self.layers.len() * AFNN_LAYER_BYTES
                + self.expert_slots.len() * AFNN_EXPERT_SLOT_BYTES;
            let total = check_add(payload_off, self.payload.len(), "total")?;
            let ram_sum = (total as u64)
                .saturating_add(arena_bytes as u64)
                .saturating_add(delta_bytes as u64);
            if ram_sum > ram_cap_bytes as u64 {
                return Err(AfnnError::RamCapExceeded {
                    requested: ram_sum,
                    cap: ram_cap_bytes,
                });
            }
            let po_u32 = u32::try_from(payload_off).map_err(|_| AfnnError::ArenaOverflow)?;
            let (r_dim, r_off, r_hyst) = match self.router {
                Some((d, rel, h)) => {
                    flags |= AFNN_FLAG_HAS_MOE_ROUTER;
                    (d, po_u32 + rel, h)
                }
                None => (0, 0, 0),
            };

            let mut out = AlignedVec::zeroed(total);
            let b = out.as_mut_slice();
            b[0..4].copy_from_slice(&AFNN_MAGIC);
            b[4..6].copy_from_slice(&AFNN_VERSION.to_le_bytes());
            b[6] = self.cfg.model_slot as u8;
            b[7] = flags;
            b[8..12].copy_from_slice(&(total as u32).to_le_bytes());
            b[16..20].copy_from_slice(&(arena_bytes as u32).to_le_bytes());
            b[20..24].copy_from_slice(&(scratch_off as u32).to_le_bytes());
            b[24..28].copy_from_slice(&(scratch as u32).to_le_bytes());
            b[28..32].copy_from_slice(&(delta_bytes as u32).to_le_bytes());
            b[32..34].copy_from_slice(&(self.tensors.len() as u16).to_le_bytes());
            b[34..36].copy_from_slice(&(self.layers.len() as u16).to_le_bytes());
            b[36..38].copy_from_slice(&self.cfg.num_experts.to_le_bytes());
            b[38..40].copy_from_slice(
                &u16::try_from(self.expert_slots.len())
                    .map_err(|_| AfnnError::InvalidShape("too many expert slots"))?
                    .to_le_bytes(),
            );
            b[40..42].copy_from_slice(&r_dim.to_le_bytes());
            b[42..44].copy_from_slice(&delta_tensor.to_le_bytes());
            b[44..48].copy_from_slice(&r_off.to_le_bytes());
            b[48..52].copy_from_slice(&r_hyst.to_le_bytes());
            b[52..54].copy_from_slice(&self.cfg.delta_keyframe_period.to_le_bytes());
            b[54] = self.cfg.delta_dirty_pct;
            b[56..60].copy_from_slice(&po_u32.to_le_bytes());
            b[60..64].copy_from_slice(&self.cfg.camera_id_hash.to_le_bytes());

            let mut pos = AFNN_HEADER_BYTES;
            for t in &self.tensors {
                b[pos..pos + 4].copy_from_slice(&t.arena_offset.to_le_bytes());
                b[pos + 4..pos + 8].copy_from_slice(&t.byte_len.to_le_bytes());
                b[pos + 8..pos + 10].copy_from_slice(&t.h.to_le_bytes());
                b[pos + 10..pos + 12].copy_from_slice(&t.w.to_le_bytes());
                b[pos + 12..pos + 14].copy_from_slice(&t.c.to_le_bytes());
                b[pos + 14] = t.dtype as u8;
                b[pos + 15] = t.flags;
                pos += AFNN_TENSOR_BYTES;
            }
            for l in &self.layers {
                let abs_off = if l.param_len == 0 {
                    0
                } else {
                    po_u32 + l.param_offset
                };
                b[pos] = l.op as u8;
                b[pos + 1] = l.precision as u8;
                b[pos + 2] = l.activation.kind as u8;
                b[pos + 3] = l.flags;
                b[pos + 4..pos + 6].copy_from_slice(&l.in0.to_le_bytes());
                b[pos + 6..pos + 8].copy_from_slice(&l.in1.to_le_bytes());
                b[pos + 8..pos + 10].copy_from_slice(&l.out0.to_le_bytes());
                b[pos + 10..pos + 12].copy_from_slice(&l.out1.to_le_bytes());
                b[pos + 12..pos + 16].copy_from_slice(&abs_off.to_le_bytes());
                b[pos + 16..pos + 20].copy_from_slice(&l.param_len.to_le_bytes());
                b[pos + 20..pos + 24].copy_from_slice(&l.aux0.to_le_bytes());
                b[pos + 24..pos + 28].copy_from_slice(&l.aux1.to_le_bytes());
                b[pos + 28] = l.kh;
                b[pos + 29] = l.kw;
                b[pos + 30] = l.sh;
                b[pos + 31] = l.sw;
                b[pos + 32] = l.ph;
                b[pos + 33] = l.pw;
                b[pos + 34] = l.dh;
                b[pos + 35] = l.dw;
                b[pos + 36] = l.pad_val as u8;
                b[pos + 37] = l.zp_out as u8;
                b[pos + 38] = l.activation.zp as u8;
                b[pos + 39] = l.activation.cap as u8;
                b[pos + 40..pos + 42].copy_from_slice(&l.activation.three_q.to_le_bytes());
                b[pos + 42] = l.shift_a as u8;
                b[pos + 43] = l.shift_b as u8;
                b[pos + 44] = l.zp_a as u8;
                b[pos + 45] = l.zp_b as u8;
                b[pos + 46..pos + 48].copy_from_slice(&l.expert_only.to_le_bytes());
                pos += AFNN_LAYER_BYTES;
            }
            for s in &self.expert_slots {
                let abs_off = if s.param_len == 0 {
                    0
                } else {
                    po_u32 + s.param_offset
                };
                b[pos..pos + 4].copy_from_slice(&abs_off.to_le_bytes());
                b[pos + 4..pos + 8].copy_from_slice(&s.param_len.to_le_bytes());
                b[pos + 8..pos + 12].copy_from_slice(&s.aux_count.to_le_bytes());
                pos += AFNN_EXPERT_SLOT_BYTES;
            }
            b[payload_off..].copy_from_slice(&self.payload);
            let crc = compute_afnn_crc32(b);
            b[12..16].copy_from_slice(&crc.to_le_bytes());
            let _ = AfnnModel::parse_with_ram_cap(b, ram_cap_bytes)?;
            Ok(out)
        }
    }
}

#[cfg(feature = "alloc")]
pub use builder::{AfnnBuilder, AfnnBuilderConfig, ParamBlob};
