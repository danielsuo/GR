//! Camera-agnostic, `#![no_std]`, zero-heap, deterministic `AFQW v1` container
//! loader and inference runtime matching `af/scripts/af_common.py` and
//! `af/scripts/train.py`.
//!
//! Supports both landed model architecture families:
//! - `mlp`: dense (`split_pupil`, `defocus`, `scene`) and Sparse-MoE (`moe`,
//!   `K <= 8`, `1 <= top_k <= K`, Switch or unit-gate `top_k = 1`).
//! - `physics_res`: `split_pupil` (1D DW-sep), `defocus2` / `defocus3`
//!   (2D multi-frame DW-sep), and `scenenet` (multi-scale 2D DW-sep
//!   ConvNeXt-lite + optics FiLM + ROI Gaussian pool), dense `K = 1` and
//!   Sparse-MoE `K <= 8`.
//!
//! All parsing is zero-copy and fail-closed with checked arithmetic and zero
//! heap allocations. Weights are symmetric signed INT8 (`[-127, 127]`, `-128`
//! forbidden) or packed INT4 (`[-7, 7]`, nibble `0` / `-8` forbidden) with
//! finite strictly positive per-row `f32` scales and fixed-point `i32` Q16.16
//! biases.

#![forbid(unsafe_code)]

mod cost;
mod infer;
pub(crate) mod json;
mod parse;

pub use cost::{
    bill_inference_step, estimate_afqw_cost, AfqwCostEstimate, AfqwLayerCost, AfqwStepBill,
};
pub use infer::{AfqwMlpOutput, AfqwPrediction, AfqwSpatialInput, PhysicsResInput};

use crate::afnn::container::compute_afnn_crc32;
use gr_af_core::math::{exp_f64, ln_f64};
use thiserror::Error;

/// 4-byte container magic (`b"AFQW"`).
pub const AFQW_MAGIC: [u8; 4] = *b"AFQW";
/// Supported `AFQW` format version.
pub const AFQW_VERSION: u16 = 1;
/// Fixed binary header size in bytes (`<4sHHIIIIII`).
pub const AFQW_HEADER_BYTES: usize = 32;
/// Required byte alignment for metadata end, total size, and every tensor slice.
pub const AFQW_ALIGN: usize = 8;
/// Header flag bit indicating presence of a Sparse-MoE `router` tensor.
pub const AFQW_FLAG_HAS_MOE_ROUTER: u16 = 1 << 0;
/// Fixed-point Q16.16 bias divisor (`65536.0`).
pub const AFQW_BIAS_SCALE: f64 = 65_536.0;
/// Maximum allowed `AFQW v1` container length (512 MiB).
pub const AFQW_MAX_BYTES: usize = 512 * 1024 * 1024;
/// Maximum allowed JSON metadata length (1 MiB).
pub const AFQW_MAX_META_BYTES: usize = 1024 * 1024;
/// Canonical multi-task MLP output width (`af_common.py::OUT_DIM`).
pub const AFQW_OUT_DIM: usize = 9;
/// Lower clamp on predicted/anchor `log_sigma_defocus`.
pub const AFQW_LOG_SIGMA_MIN: f64 = -4.0;
/// Upper clamp on predicted/anchor `log_sigma_defocus`.
pub const AFQW_LOG_SIGMA_MAX: f64 = 2.5;
/// Symmetric clip applied after `feat_norm` standardization (`train.py`).
pub const AFQW_FEAT_NORM_CLIP: f32 = 10.0;
/// Maximum supported Sparse-MoE expert count (`K <= 8`).
pub const AFQW_MAX_EXPERTS: usize = 8;
/// Maximum tensor count in any supported `AFQW v1` model (`scenenet` `K=8` = 39).
pub const AFQW_MAX_TENSORS: usize = 40;
/// Maximum isotonic `SigmaCalibration` knot count.
pub const AFQW_MAX_CAL_KNOTS: usize = 64;
/// Maximum embedded `feat_norm` vector length.
pub const AFQW_MAX_FEAT_NORM: usize = 1024;
/// Maximum allowed single-sample spatial element count (prevents 32-bit overflow).
pub const AFQW_MAX_SPATIAL_ELEMS: usize = 1_048_576;
/// Maximum allowed single-sample `f32` scratch arena slots (16 MiB).
pub const AFQW_MAX_ARENA_F32: usize = 4 * 1024 * 1024;

/// Canonical `AFDSHD01` `physics_res` scalar feature width for `split_pupil`.
pub const AFDS_SPLIT_PUPIL_IN_DIM: usize = 469;
/// Canonical phase-free `AFDSHD01` `physics_res` feature width for `defocus2`.
pub const AFDS_DEFOCUS2_IN_DIM: usize = 328;
/// Canonical phase-free `AFDSHD01` `physics_res` feature width for `defocus3`.
pub const AFDS_DEFOCUS3_IN_DIM: usize = 510;
/// Canonical phase-free `AFDSHD01` `physics_res` feature width for `scenenet`.
pub const AFDS_SCENENET_IN_DIM: usize = 362;

/// Computes the IEEE CRC-32 of an `AFQW v1` buffer with header bytes `12..16`
/// zeroed (identical layout and polynomial to `AFNN v1`).
#[inline]
pub fn compute_afqw_crc32(bytes: &[u8]) -> u32 {
    compute_afnn_crc32(bytes)
}

/// Checked upward alignment to [`AFQW_ALIGN`] (8 bytes).
#[inline]
pub const fn align_up8(n: usize) -> Option<usize> {
    match n.checked_add(AFQW_ALIGN - 1) {
        Some(v) => Some(v & !(AFQW_ALIGN - 1)),
        None => None,
    }
}

/// Typed fail-closed error returned by `AFQW v1` parsing, validation, and inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum AfqwError {
    #[error("invalid AFQW byte length: {0}")]
    InvalidLength(usize),
    #[error("bad AFQW magic bytes")]
    BadMagic,
    #[error("unsupported AFQW version: {0}")]
    UnsupportedVersion(u16),
    #[error("invalid AFQW header flags or non-zero reserved field")]
    InvalidFlags,
    #[error("AFQW total_bytes mismatch or not 8-byte aligned")]
    TotalBytesMismatch,
    #[error("AFQW CRC-32 mismatch (header={expected:#010x}, actual={actual:#010x})")]
    CrcMismatch { expected: u32, actual: u32 },
    #[error("invalid AFQW metadata length or payload offset")]
    InvalidPayloadOffset,
    #[error("non-zero padding byte or unused INT4 nibble in AFQW container")]
    NonZeroPadding,
    #[error("malformed AFQW metadata JSON: {0}")]
    InvalidJson(&'static str),
    #[error("unexpected AFQW metadata schema")]
    UnsupportedSchema,
    #[error("invalid AFQW metadata: {0}")]
    InvalidMetadata(&'static str),
    #[error("invalid AFQW architecture: {0}")]
    InvalidArch(&'static str),
    #[error("AFQW expert count or top_k out of supported range (K <= 8)")]
    ExpertOutOfRange,
    #[error("AFQW HAS_MOE_ROUTER flag disagrees with architecture")]
    MoeFlagMismatch,
    #[error("AFQW phase-isolation violation: {0}")]
    PhaseLeakage(&'static str),
    #[error("AFQW oracle/split leakage violation: {0}")]
    OracleLeakage(&'static str),
    #[error("AFQW tensor count mismatch")]
    TensorCountMismatch,
    #[error("duplicate AFQW tensor name")]
    DuplicateTensor,
    #[error("missing or unexpected AFQW tensor name")]
    TensorNameMismatch,
    #[error("AFQW tensor shape or bitwidth mismatch")]
    TensorShapeMismatch,
    #[error("AFQW tensor slice out of bounds, unaligned, or overlapping")]
    InvalidTensorSlice,
    #[error("non-finite or non-positive AFQW per-row scale")]
    InvalidScale,
    #[error("forbidden asymmetric quantized weight (-128 / -8) or bias (i32::MIN)")]
    ForbiddenQuantValue,
    #[error("invalid AFQW SigmaCalibration metadata: {0}")]
    InvalidCalibration(&'static str),
    #[error("invalid AFQW feat_norm metadata: {0}")]
    InvalidFeatNorm(&'static str),
    #[error("AFQW model capacity exceeds fixed no_std limit: {0}")]
    CapacityExceeded(&'static str),
    #[error("AFQW scratch arena too small (need {need}, got {got})")]
    ArenaTooSmall { need: usize, got: usize },
    #[error("AFQW inference input mismatch: {0}")]
    InvalidInput(&'static str),
    #[error("non-finite value encountered during AFQW inference")]
    NonFiniteValue,
}

/// Top-level `model_family` tag in `AFQW v1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AfqwFamily {
    SplitPupil,
    Defocus,
    Scene,
    Moe,
}

impl AfqwFamily {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "split_pupil" => Some(Self::SplitPupil),
            "defocus" => Some(Self::Defocus),
            "scene" => Some(Self::Scene),
            "moe" => Some(Self::Moe),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SplitPupil => "split_pupil",
            Self::Defocus => "defocus",
            Self::Scene => "scene",
            Self::Moe => "moe",
        }
    }
}

/// Quantization mode declared by an `AFQW v1` container.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AfqwQuantMode {
    Int8,
    Int4,
    Mixed,
}

impl AfqwQuantMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "int8" => Some(Self::Int8),
            "int4" => Some(Self::Int4),
            "mixed" => Some(Self::Mixed),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Int8 => "int8",
            Self::Int4 => "int4",
            Self::Mixed => "mixed",
        }
    }
}

/// Architecture family (`arch.arch_kind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AfqwArchKind {
    Mlp,
    PhysicsRes,
}

impl AfqwArchKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "mlp" => Some(Self::Mlp),
            "physics_res" => Some(Self::PhysicsRes),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mlp => "mlp",
            Self::PhysicsRes => "physics_res",
        }
    }
}

/// `AFDSHD01` head kind for `physics_res` models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AfdsKind {
    SplitPupil,
    Defocus2,
    Defocus3,
    SceneNet,
}

impl AfdsKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "split_pupil" => Some(Self::SplitPupil),
            "defocus2" => Some(Self::Defocus2),
            "defocus3" => Some(Self::Defocus3),
            "scenenet" => Some(Self::SceneNet),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SplitPupil => "split_pupil",
            Self::Defocus2 => "defocus2",
            Self::Defocus3 => "defocus3",
            Self::SceneNet => "scenenet",
        }
    }

    /// Canonical `af_common.py::extract_afds_physics_batch` scalar feature width.
    pub const fn canonical_in_dim(self) -> usize {
        match self {
            Self::SplitPupil => AFDS_SPLIT_PUPIL_IN_DIM,
            Self::Defocus2 => AFDS_DEFOCUS2_IN_DIM,
            Self::Defocus3 => AFDS_DEFOCUS3_IN_DIM,
            Self::SceneNet => AFDS_SCENENET_IN_DIM,
        }
    }

    /// Whether this head consumes split-pupil phase-detection observations.
    pub const fn uses_phase(self) -> bool {
        matches!(self, Self::SplitPupil)
    }
}

/// Heteroscedastic regression loss family (`laplace` or `student_t`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AfqwLossKind {
    Laplace,
    StudentT,
}

impl AfqwLossKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "laplace" => Some(Self::Laplace),
            "student_t" => Some(Self::StudentT),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Laplace => "laplace",
            Self::StudentT => "student_t",
        }
    }
}

/// Sparse-MoE initialization tag (`cold` or `warm_residual`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AfqwMoeInit {
    Cold,
    WarmResidual,
}

impl AfqwMoeInit {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "cold" => Some(Self::Cold),
            "warm_residual" => Some(Self::WarmResidual),
            _ => None,
        }
    }
}

/// Post-hoc uncertainty calibration mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SigmaCalMode {
    None,
    Temp,
    Isotonic,
}

impl SigmaCalMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "none" => Some(Self::None),
            "temp" => Some(Self::Temp),
            "isotonic" => Some(Self::Isotonic),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Temp => "temp",
            Self::Isotonic => "isotonic",
        }
    }
}

/// Intended closed-loop slot when binding an `AFQW v1` checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AfqwHeadRole {
    /// `H1_split_pupil` (phase-dependent; forbidden when `has_pdaf == false`).
    SplitPupil,
    /// `H2_defocus` (strictly phase-free).
    Defocus,
    /// `H3_scene` (strictly phase-free).
    Scene,
}

/// Parsed `input_shape` camera descriptor from `AFQW v1` metadata.
///
/// Note: `af_common.py::input_shape_descriptor` records the training camera's
/// hardware `has_phase` / `phase_strip_*` capability alongside the
/// family-specific `feature_dim`. Whether a model *reads* phase is given by
/// [`AfqwModel::uses_phase`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AfqwInputShape<'a> {
    pub feature_dim: usize,
    pub phase_strip_len: usize,
    pub phase_strip_rows: usize,
    pub lv_width_px: usize,
    pub lv_height_px: usize,
    pub has_phase: bool,
    pub cfa_pattern: &'a str,
}

/// Exact `af_common.py::feature_dim_for` formula derived from `input_shape`.
pub fn expected_mlp_feature_dim(family: AfqwFamily, shape: &AfqwInputShape<'_>) -> usize {
    let gx = (shape.lv_width_px / 32).clamp(3, 6);
    let gy = (shape.lv_height_px / 32).clamp(3, 4);
    let tiles = gx * gy;
    let tel = 10usize;
    let phase_dim = if shape.has_phase {
        let max_lag = (shape.phase_strip_len / 12).clamp(4, 16);
        2 * max_lag + 11
    } else {
        0
    };
    match family {
        AfqwFamily::SplitPupil => {
            if shape.has_phase {
                phase_dim + tel
            } else {
                0
            }
        }
        AfqwFamily::Defocus | AfqwFamily::Scene => 2 * tiles + 6 + tel,
        AfqwFamily::Moe => phase_dim + 1 + 2 * tiles + 6 + tel,
    }
}

/// Exact `af_common.py::bits_for_layer` assignment.
pub fn bits_for_layer(name: &str, mode: AfqwQuantMode) -> u8 {
    match mode {
        AfqwQuantMode::Int8 => 8,
        AfqwQuantMode::Int4 => 4,
        AfqwQuantMode::Mixed => {
            if matches!(name, "stem" | "router" | "head") || name.starts_with("enc_") {
                8
            } else {
                4
            }
        }
    }
}

/// Monotone post-hoc uncertainty calibrator matching `af_common.py::SigmaCalibration`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SigmaCalibration<'a> {
    pub mode: SigmaCalMode,
    pub temp: f64,
    pub n_knots: usize,
    pub log_b_knots: [f64; AFQW_MAX_CAL_KNOTS],
    pub log_b_cal_knots: [f64; AFQW_MAX_CAL_KNOTS],
    pub n_fit: u64,
    pub loss_kind: AfqwLossKind,
    pub student_t_df: f64,
    pub mad_factor: f64,
    pub fit_split: &'a str,
}

impl<'a> Default for SigmaCalibration<'a> {
    fn default() -> Self {
        Self {
            mode: SigmaCalMode::None,
            temp: 1.0,
            n_knots: 0,
            log_b_knots: [0.0; AFQW_MAX_CAL_KNOTS],
            log_b_cal_knots: [0.0; AFQW_MAX_CAL_KNOTS],
            n_fit: 0,
            loss_kind: AfqwLossKind::Laplace,
            student_t_df: 4.0,
            mad_factor: 1.0,
            fit_split: "val_sel",
        }
    }
}

fn contains_ascii_ci(haystack: &str, needle_lower: &[u8]) -> bool {
    let hb = haystack.as_bytes();
    if needle_lower.is_empty() || hb.len() < needle_lower.len() {
        return false;
    }
    hb.windows(needle_lower.len()).any(|w| {
        w.iter()
            .zip(needle_lower.iter())
            .all(|(&a, &b)| a.to_ascii_lowercase() == b)
    })
}

impl<'a> SigmaCalibration<'a> {
    /// Validates monotonicity, finiteness, and split-leakage fences.
    pub fn validate(&self) -> Result<(), AfqwError> {
        let sp = self.fit_split.trim();
        if sp.is_empty() {
            return Err(AfqwError::InvalidCalibration("empty fit_split"));
        }
        if contains_ascii_ci(sp, b"holdout")
            || sp.eq_ignore_ascii_case("test")
            || sp.eq_ignore_ascii_case("val_eval")
            || sp.eq_ignore_ascii_case("corpus_holdout")
        {
            return Err(AfqwError::OracleLeakage(
                "calibration fit_split references holdout/test/val_eval",
            ));
        }
        if !self.temp.is_finite() || self.temp <= 0.0 {
            return Err(AfqwError::InvalidCalibration("temp must be finite and > 0"));
        }
        if !self.mad_factor.is_finite() || self.mad_factor <= 0.0 {
            return Err(AfqwError::InvalidCalibration(
                "mad_factor must be finite and > 0",
            ));
        }
        if !self.student_t_df.is_finite() || self.student_t_df <= 1.0 {
            return Err(AfqwError::InvalidCalibration(
                "student_t_df must be finite and > 1",
            ));
        }
        if self.n_knots > AFQW_MAX_CAL_KNOTS {
            return Err(AfqwError::CapacityExceeded("calibration knots"));
        }
        for i in 0..self.n_knots {
            if !self.log_b_knots[i].is_finite() || !self.log_b_cal_knots[i].is_finite() {
                return Err(AfqwError::InvalidCalibration("non-finite calibration knot"));
            }
        }
        if self.mode == SigmaCalMode::Isotonic && self.n_knots > 0 {
            if self.n_knots < 2 {
                return Err(AfqwError::InvalidCalibration(
                    "isotonic calibration requires >= 2 knots when present",
                ));
            }
            for i in 1..self.n_knots {
                if self.log_b_knots[i] <= self.log_b_knots[i - 1] {
                    return Err(AfqwError::InvalidCalibration(
                        "log_b_knots must be strictly increasing",
                    ));
                }
                if self.log_b_cal_knots[i] + 1e-12 < self.log_b_cal_knots[i - 1] {
                    return Err(AfqwError::InvalidCalibration(
                        "log_b_cal_knots must be non-decreasing",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Maps a positive Laplace-MAD-equivalent scale `b_um` to calibrated `b_cal_um`,
    /// matching `af_common.py::SigmaCalibration.apply_scalar` with unit-slope
    /// log-space extrapolation outside the knot range.
    pub fn apply_scalar(&self, b_um: f64) -> Result<f64, AfqwError> {
        if !b_um.is_finite() {
            return Err(AfqwError::NonFiniteValue);
        }
        let b = b_um.max(1e-3);
        let out = match self.mode {
            SigmaCalMode::None => b,
            SigmaCalMode::Temp => (b * self.temp).max(1e-3),
            SigmaCalMode::Isotonic if self.n_knots < 2 => (b * self.temp).max(1e-3),
            SigmaCalMode::Isotonic => {
                let x = ln_f64(b);
                let xs = &self.log_b_knots[..self.n_knots];
                let ys = &self.log_b_cal_knots[..self.n_knots];
                let last = self.n_knots - 1;
                let y = if x <= xs[0] {
                    ys[0] + (x - xs[0])
                } else if x >= xs[last] {
                    ys[last] + (x - xs[last])
                } else {
                    let mut lo = 0usize;
                    let mut hi = last;
                    while hi - lo > 1 {
                        let mid = lo + (hi - lo) / 2;
                        if xs[mid] <= x {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    let t = (x - xs[lo]) / (xs[hi] - xs[lo]);
                    ys[lo] + t * (ys[hi] - ys[lo])
                };
                if !y.is_finite() || y > 709.0 {
                    return Err(AfqwError::NonFiniteValue);
                }
                exp_f64(y).max(1e-3)
            }
        };
        if !out.is_finite() {
            return Err(AfqwError::NonFiniteValue);
        }
        Ok(out)
    }

    /// Active input log-scale knots slice.
    #[inline]
    pub fn knots_x(&self) -> &[f64] {
        &self.log_b_knots[..self.n_knots]
    }

    /// Active calibrated output log-scale knots slice.
    #[inline]
    pub fn knots_y(&self) -> &[f64] {
        &self.log_b_cal_knots[..self.n_knots]
    }
}

/// Embedded `feat_norm` (`mean`, `std`) standardization vectors stored in `f32`
/// (matching `train.py`'s `float32` Welford export).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AfqwFeatNorm {
    pub len: usize,
    pub mean: [f32; AFQW_MAX_FEAT_NORM],
    pub std: [f32; AFQW_MAX_FEAT_NORM],
}

impl AfqwFeatNorm {
    #[inline]
    pub fn mean(&self) -> &[f32] {
        &self.mean[..self.len]
    }

    #[inline]
    pub fn std(&self) -> &[f32] {
        &self.std[..self.len]
    }

    /// Applies `clip((x - mean) / std, -10.0, 10.0)` into `out`.
    pub fn apply(&self, raw: &[f32], out: &mut [f32]) -> Result<(), AfqwError> {
        if raw.len() != self.len || out.len() != self.len {
            return Err(AfqwError::InvalidInput("feat_norm length mismatch"));
        }
        for ((&v, (&m, &s)), dst) in raw
            .iter()
            .zip(
                self.mean[..self.len]
                    .iter()
                    .zip(self.std[..self.len].iter()),
            )
            .zip(out.iter_mut())
        {
            if !v.is_finite() {
                return Err(AfqwError::NonFiniteValue);
            }
            let z = (v - m) / s;
            if !z.is_finite() {
                return Err(AfqwError::NonFiniteValue);
            }
            *dst = z.clamp(-AFQW_FEAT_NORM_CLIP, AFQW_FEAT_NORM_CLIP);
        }
        Ok(())
    }
}

/// Validated `AFQW v1` model architecture descriptor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AfqwArch {
    pub family: AfqwFamily,
    pub in_dim: usize,
    pub hidden_dim: usize,
    pub expert_dim: usize,
    pub out_dim: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub defocus_scale_um: f64,
    pub arch_kind: AfqwArchKind,
    pub afds_kind: Option<AfdsKind>,
    pub spatial_ndim: usize,
    pub spatial_shape: [usize; 3],
    pub cond_dim: usize,
    pub base_c: usize,
    pub loss_kind: AfqwLossKind,
    pub student_t_df: f64,
    pub residual_anchor: bool,
    pub moe_init: AfqwMoeInit,
    pub unit_gate_top1: bool,
}

/// Expected `(name, rows, cols)` entry for a single `AFQW v1` tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpectedLayer {
    pub name: &'static str,
    pub rows: usize,
    pub cols: usize,
}

/// Summary of `physics_res` spatial encoder shapes, output width, params, and MACs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncoderSpec {
    pub layers: [ExpectedLayer; 20],
    pub n_layers: usize,
    pub enc_out: usize,
    pub enc_params: u64,
    pub enc_macs: u64,
}

const EMPTY_LAYER: ExpectedLayer = ExpectedLayer {
    name: "",
    rows: 0,
    cols: 0,
};

pub(crate) const EXPERT_FC1_NAMES: [&str; AFQW_MAX_EXPERTS] = [
    "expert_0_fc1",
    "expert_1_fc1",
    "expert_2_fc1",
    "expert_3_fc1",
    "expert_4_fc1",
    "expert_5_fc1",
    "expert_6_fc1",
    "expert_7_fc1",
];

pub(crate) const EXPERT_FC2_NAMES: [&str; AFQW_MAX_EXPERTS] = [
    "expert_0_fc2",
    "expert_1_fc2",
    "expert_2_fc2",
    "expert_3_fc2",
    "expert_4_fc2",
    "expert_5_fc2",
    "expert_6_fc2",
    "expert_7_fc2",
];

fn mul_u(a: usize, b: usize) -> Result<usize, AfqwError> {
    a.checked_mul(b)
        .ok_or(AfqwError::CapacityExceeded("dimension overflow"))
}

fn add_u(a: usize, b: usize) -> Result<usize, AfqwError> {
    a.checked_add(b)
        .ok_or(AfqwError::CapacityExceeded("dimension overflow"))
}

fn mul64(a: u64, b: u64) -> Result<u64, AfqwError> {
    a.checked_mul(b)
        .ok_or(AfqwError::CapacityExceeded("param/MAC overflow"))
}

fn add64(a: u64, b: u64) -> Result<u64, AfqwError> {
    a.checked_add(b)
        .ok_or(AfqwError::CapacityExceeded("param/MAC overflow"))
}

/// Computes `af_common.py::physics_res_encoder_spec` with checked arithmetic.
pub fn physics_res_encoder_spec(
    kind: AfdsKind,
    spatial_shape: &[usize],
    base_c: usize,
    cond_dim: usize,
) -> Result<EncoderSpec, AfqwError> {
    if base_c == 0 || cond_dim == 0 {
        return Err(AfqwError::InvalidArch("base_c and cond_dim must be >= 1"));
    }
    let c0 = base_c;
    let c2 = mul_u(2, c0)?;
    let chs = [c0, c2, c2];
    let mut layers = [EMPTY_LAYER; 20];
    let mut n_layers = 0usize;
    let mut push = |name: &'static str, rows: usize, cols: usize| {
        layers[n_layers] = ExpectedLayer { name, rows, cols };
        n_layers += 1;
    };
    let mut enc_macs = 0u64;
    let enc_out = match kind {
        AfdsKind::SplitPupil => {
            if spatial_shape.len() != 2 || spatial_shape[0] == 0 || spatial_shape[1] == 0 {
                return Err(AfqwError::InvalidArch(
                    "split_pupil spatial_shape must be (W>=1, C>=1)",
                ));
            }
            if mul_u(spatial_shape[0], spatial_shape[1])? > AFQW_MAX_SPATIAL_ELEMS {
                return Err(AfqwError::CapacityExceeded("spatial_shape"));
            }
            const DW: [&str; 3] = ["enc_dw0", "enc_dw1", "enc_dw2"];
            const PW: [&str; 3] = ["enc_pw0", "enc_pw1", "enc_pw2"];
            let mut w_cur = spatial_shape[0];
            let mut ci = spatial_shape[1];
            for (i, &co) in chs.iter().enumerate() {
                let w_out = w_cur.div_ceil(2);
                push(DW[i], ci, 5);
                push(PW[i], co, ci);
                let per = add64(mul64(ci as u64, 5)?, mul64(co as u64, ci as u64)?)?;
                enc_macs = add64(enc_macs, mul64(w_out as u64, per)?)?;
                w_cur = w_out;
                ci = co;
            }
            mul_u(2, ci)?
        }
        AfdsKind::Defocus2 | AfdsKind::Defocus3 => {
            if spatial_shape.len() != 3
                || spatial_shape[0] < 2
                || spatial_shape[1] < 2
                || spatial_shape[2] < 2
            {
                return Err(AfqwError::InvalidArch(
                    "defocus spatial_shape must be (H>=2, W>=2, T>=2)",
                ));
            }
            let expected_t = if kind == AfdsKind::Defocus2 { 2 } else { 3 };
            if spatial_shape[2] != expected_t {
                return Err(AfqwError::InvalidArch(
                    "defocus spatial_shape T disagrees with afds_kind",
                ));
            }
            let elems = mul_u(mul_u(spatial_shape[0], spatial_shape[1])?, spatial_shape[2])?;
            if elems > AFQW_MAX_SPATIAL_ELEMS {
                return Err(AfqwError::CapacityExceeded("spatial_shape"));
            }
            const DW: [&str; 3] = ["enc_dw0", "enc_dw1", "enc_dw2"];
            const PW: [&str; 3] = ["enc_pw0", "enc_pw1", "enc_pw2"];
            const ST: [usize; 3] = [2, 2, 1];
            let mut h_cur = spatial_shape[0] / 2;
            let mut w_cur = spatial_shape[1] / 2;
            let t_len = spatial_shape[2];
            let mut ci = 1 + t_len + 2 * (t_len - 1) + 1 + 2;
            for (i, (&co, &st)) in chs.iter().zip(ST.iter()).enumerate() {
                let h_out = h_cur.div_ceil(st);
                let w_out = w_cur.div_ceil(st);
                push(DW[i], ci, 9);
                push(PW[i], co, ci);
                let hw = mul64(h_out as u64, w_out as u64)?;
                let per = add64(mul64(ci as u64, 9)?, mul64(co as u64, ci as u64)?)?;
                enc_macs = add64(enc_macs, mul64(hw, per)?)?;
                h_cur = h_out;
                w_cur = w_out;
                ci = co;
            }
            mul_u(2, ci)?
        }
        AfdsKind::SceneNet => {
            if spatial_shape.len() != 3
                || spatial_shape[0] < 4
                || spatial_shape[1] < 4
                || spatial_shape[2] < 1
            {
                return Err(AfqwError::InvalidArch(
                    "scenenet spatial_shape must be (H>=4, W>=4, C>=1)",
                ));
            }
            if cond_dim < 2 {
                return Err(AfqwError::InvalidArch(
                    "scenenet requires cond_dim >= 2 for (roi_x, roi_y)",
                ));
            }
            let elems = mul_u(mul_u(spatial_shape[0], spatial_shape[1])?, spatial_shape[2])?;
            if elems > AFQW_MAX_SPATIAL_ELEMS {
                return Err(AfqwError::CapacityExceeded("spatial_shape"));
            }
            const DS_DW: [&str; 3] = ["", "enc_ds_dw1", "enc_ds_dw2"];
            const DS_PW: [&str; 3] = ["", "enc_ds_pw1", "enc_ds_pw2"];
            const DW: [&str; 3] = ["enc_dw0", "enc_dw1", "enc_dw2"];
            const LN: [&str; 3] = ["enc_ln0", "enc_ln1", "enc_ln2"];
            const PW1: [&str; 3] = ["enc_pw1_0", "enc_pw1_1", "enc_pw1_2"];
            const PW2: [&str; 3] = ["enc_pw2_0", "enc_pw2_1", "enc_pw2_2"];
            const FILM: [&str; 3] = ["enc_film0", "enc_film1", "enc_film2"];

            let ci = add_u(spatial_shape[2], 7)?;
            let mut h_cur = spatial_shape[0].div_ceil(4);
            let mut w_cur = spatial_shape[1].div_ceil(4);
            let stem_cols = mul_u(16, ci)?;
            push("enc_stem", chs[0], stem_cols);
            let stem_hw = mul64(h_cur as u64, w_cur as u64)?;
            enc_macs = add64(
                enc_macs,
                mul64(stem_hw, mul64(chs[0] as u64, stem_cols as u64)?)?,
            )?;
            for (si, &co) in chs.iter().enumerate() {
                if si > 0 {
                    let prev_c = chs[si - 1];
                    h_cur = h_cur.div_ceil(2);
                    w_cur = w_cur.div_ceil(2);
                    push(DS_DW[si], prev_c, 4);
                    push(DS_PW[si], co, prev_c);
                    let hw = mul64(h_cur as u64, w_cur as u64)?;
                    let per = add64(mul64(prev_c as u64, 4)?, mul64(co as u64, prev_c as u64)?)?;
                    enc_macs = add64(enc_macs, mul64(hw, per)?)?;
                }
                let mid = mul_u(2, co)?;
                push(DW[si], co, 25);
                push(LN[si], co, 1);
                push(PW1[si], mid, co);
                push(PW2[si], co, mid);
                push(FILM[si], mid, cond_dim);
                let hw = mul64(h_cur as u64, w_cur as u64)?;
                let co64 = co as u64;
                let mid64 = mid as u64;
                let per_px = add64(
                    add64(mul64(co64, 25)?, mul64(2, mul64(co64, mid64)?)?)?,
                    mul64(2, co64)?,
                )?;
                let film_m = mul64(mid64, cond_dim as u64)?;
                enc_macs = add64(enc_macs, add64(mul64(hw, per_px)?, film_m)?)?;
            }
            add_u(mul_u(2, chs[1])?, mul_u(2, chs[2])?)?
        }
    };
    let mut enc_params = 0u64;
    for l in &layers[..n_layers] {
        let r = l.rows as u64;
        let c = l.cols as u64;
        enc_params = add64(enc_params, add64(mul64(r, c)?, r)?)?;
    }
    Ok(EncoderSpec {
        layers,
        n_layers,
        enc_out,
        enc_params,
        enc_macs,
    })
}

impl AfqwArch {
    /// Active spatial shape slice (`[]` for `mlp`, `(W, C)` or `(H, W, C/T)` for `physics_res`).
    #[inline]
    pub fn spatial_shape(&self) -> &[usize] {
        &self.spatial_shape[..self.spatial_ndim]
    }

    /// Matches `af_common.py::ModelArch.is_moe`.
    #[inline]
    pub const fn is_moe(&self) -> bool {
        match self.arch_kind {
            AfqwArchKind::PhysicsRes => self.num_experts > 1,
            AfqwArchKind::Mlp => matches!(self.family, AfqwFamily::Moe),
        }
    }

    /// Returns `(active_params, total_params)` with checked arithmetic.
    pub fn param_counts(&self) -> Result<(u64, u64), AfqwError> {
        let h = self.hidden_dim as u64;
        let e = self.expert_dim as u64;
        let k = self.num_experts as u64;
        let tk = self.top_k as u64;
        match self.arch_kind {
            AfqwArchKind::PhysicsRes => {
                let kind = self
                    .afds_kind
                    .ok_or(AfqwError::InvalidArch("missing afds_kind"))?;
                let spec = physics_res_encoder_spec(
                    kind,
                    self.spatial_shape(),
                    self.base_c,
                    self.cond_dim,
                )?;
                let trunk_in = add64(self.in_dim as u64, spec.enc_out as u64)?;
                let head_rows = add64(self.out_dim as u64, 1)?;
                let stem = add64(mul64(trunk_in, h)?, h)?;
                let router = if self.num_experts > 1 {
                    add64(mul64(h, k)?, k)?
                } else {
                    0
                };
                let per_exp = add64(add64(mul64(h, e)?, e)?, add64(mul64(e, h)?, h)?)?;
                let head = add64(mul64(h, head_rows)?, head_rows)?;
                let base = add64(add64(spec.enc_params, stem)?, add64(router, head)?)?;
                Ok((
                    add64(base, mul64(tk, per_exp)?)?,
                    add64(base, mul64(k, per_exp)?)?,
                ))
            }
            AfqwArchKind::Mlp => {
                let o = self.out_dim as u64;
                let stem = add64(mul64(self.in_dim as u64, h)?, h)?;
                let head = add64(mul64(h, o)?, o)?;
                if !self.is_moe() {
                    let body = add64(mul64(h, h)?, h)?;
                    let tot = add64(add64(stem, body)?, head)?;
                    return Ok((tot, tot));
                }
                let router = add64(mul64(h, k)?, k)?;
                let per_exp = add64(add64(mul64(h, e)?, e)?, add64(mul64(e, h)?, h)?)?;
                let base = add64(add64(stem, router)?, head)?;
                Ok((
                    add64(base, mul64(tk, per_exp)?)?,
                    add64(base, mul64(k, per_exp)?)?,
                ))
            }
        }
    }

    /// Returns `(active_macs, total_macs)` per single sample with checked arithmetic.
    pub fn mac_counts(&self) -> Result<(u64, u64), AfqwError> {
        let h = self.hidden_dim as u64;
        let e = self.expert_dim as u64;
        let k = self.num_experts as u64;
        let tk = self.top_k as u64;
        match self.arch_kind {
            AfqwArchKind::PhysicsRes => {
                let kind = self
                    .afds_kind
                    .ok_or(AfqwError::InvalidArch("missing afds_kind"))?;
                let spec = physics_res_encoder_spec(
                    kind,
                    self.spatial_shape(),
                    self.base_c,
                    self.cond_dim,
                )?;
                let trunk_in = add64(self.in_dim as u64, spec.enc_out as u64)?;
                let head_rows = add64(self.out_dim as u64, 1)?;
                let stem = mul64(trunk_in, h)?;
                let router = if self.num_experts > 1 {
                    mul64(h, k)?
                } else {
                    0
                };
                let per_exp = mul64(2, mul64(h, e)?)?;
                let head = mul64(h, head_rows)?;
                let base = add64(add64(spec.enc_macs, stem)?, add64(router, head)?)?;
                Ok((
                    add64(base, mul64(tk, per_exp)?)?,
                    add64(base, mul64(k, per_exp)?)?,
                ))
            }
            AfqwArchKind::Mlp => {
                let o = self.out_dim as u64;
                let stem = mul64(self.in_dim as u64, h)?;
                let head = mul64(h, o)?;
                if !self.is_moe() {
                    let body = mul64(h, h)?;
                    let tot = add64(add64(stem, body)?, head)?;
                    return Ok((tot, tot));
                }
                let router = mul64(h, k)?;
                let per_exp = mul64(2, mul64(h, e)?)?;
                let base = add64(add64(stem, router)?, head)?;
                Ok((
                    add64(base, mul64(tk, per_exp)?)?,
                    add64(base, mul64(k, per_exp)?)?,
                ))
            }
        }
    }

    /// Populates the exact ordered list of expected tensors (`af_common.py::layer_shapes_for`).
    pub fn expected_layers(&self) -> Result<([ExpectedLayer; AFQW_MAX_TENSORS], usize), AfqwError> {
        if self.num_experts == 0 || self.num_experts > AFQW_MAX_EXPERTS {
            return Err(AfqwError::ExpertOutOfRange);
        }
        let mut out = [EMPTY_LAYER; AFQW_MAX_TENSORS];
        let mut n = 0usize;
        let mut push = |name: &'static str, rows: usize, cols: usize| {
            out[n] = ExpectedLayer { name, rows, cols };
            n += 1;
        };
        match self.arch_kind {
            AfqwArchKind::PhysicsRes => {
                let kind = self
                    .afds_kind
                    .ok_or(AfqwError::InvalidArch("missing afds_kind"))?;
                let spec = physics_res_encoder_spec(
                    kind,
                    self.spatial_shape(),
                    self.base_c,
                    self.cond_dim,
                )?;
                for l in &spec.layers[..spec.n_layers] {
                    push(l.name, l.rows, l.cols);
                }
                push("stem", self.hidden_dim, add_u(self.in_dim, spec.enc_out)?);
                if self.num_experts > 1 {
                    push("router", self.num_experts, self.hidden_dim);
                }
                for e in 0..self.num_experts {
                    push(EXPERT_FC1_NAMES[e], self.expert_dim, self.hidden_dim);
                    push(EXPERT_FC2_NAMES[e], self.hidden_dim, self.expert_dim);
                }
                push("head", add_u(self.out_dim, 1)?, self.hidden_dim);
            }
            AfqwArchKind::Mlp => {
                push("stem", self.hidden_dim, self.in_dim);
                if !self.is_moe() {
                    push("body", self.hidden_dim, self.hidden_dim);
                    push("head", self.out_dim, self.hidden_dim);
                } else {
                    push("router", self.num_experts, self.hidden_dim);
                    for e in 0..self.num_experts {
                        push(EXPERT_FC1_NAMES[e], self.expert_dim, self.hidden_dim);
                        push(EXPERT_FC2_NAMES[e], self.hidden_dim, self.expert_dim);
                    }
                    push("head", self.out_dim, self.hidden_dim);
                }
            }
        }
        Ok((out, n))
    }
}

/// Zero-copy view of one validated symmetric quantized linear/conv tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AfqwTensor<'a> {
    pub name: &'static str,
    pub rows: usize,
    pub cols: usize,
    pub bits: u8,
    w: &'a [u8],
    scales: &'a [u8],
    bias_q: &'a [u8],
}

impl<'a> AfqwTensor<'a> {
    pub(crate) const EMPTY: Self = Self {
        name: "",
        rows: 0,
        cols: 0,
        bits: 8,
        w: &[],
        scales: &[],
        bias_q: &[],
    };

    #[inline]
    pub fn scale_f32(&self, row: usize) -> f32 {
        let o = row * 4;
        f32::from_le_bytes([
            self.scales[o],
            self.scales[o + 1],
            self.scales[o + 2],
            self.scales[o + 3],
        ])
    }

    #[inline]
    pub fn bias_q16(&self, row: usize) -> i32 {
        let o = row * 4;
        i32::from_le_bytes([
            self.bias_q[o],
            self.bias_q[o + 1],
            self.bias_q[o + 2],
            self.bias_q[o + 3],
        ])
    }

    #[inline]
    pub fn bias_f32(&self, row: usize) -> f32 {
        (f64::from(self.bias_q16(row)) / AFQW_BIAS_SCALE) as f32
    }

    #[inline]
    pub fn bias_f64(&self, row: usize) -> f64 {
        f64::from(self.bias_q16(row)) / AFQW_BIAS_SCALE
    }

    /// Returns the signed quantized integer weight at flat index `idx`
    /// (`[-127, 127]` for INT8, `[-7, 7]` for INT4).
    #[inline]
    pub fn quant_at_flat(&self, idx: usize) -> i8 {
        if self.bits == 8 {
            self.w[idx] as i8
        } else {
            let byte = self.w[idx >> 1];
            let nib = if (idx & 1) != 0 {
                (byte >> 4) & 0x0F
            } else {
                byte & 0x0F
            };
            (nib as i8) - 8
        }
    }

    /// Returns the signed quantized integer weight at `(row, col)`.
    #[inline]
    pub fn quant_weight(&self, row: usize, col: usize) -> Option<i8> {
        if row >= self.rows || col >= self.cols {
            return None;
        }
        Some(self.quant_at_flat(row * self.cols + col))
    }

    /// Returns the dequantized `f32` weight at `(row, col)`.
    #[inline]
    pub fn dequant_weight_f32(&self, row: usize, col: usize) -> Option<f32> {
        let q = self.quant_weight(row, col)?;
        Some(f32::from(q) * self.scale_f32(row))
    }

    /// Exact integer `i32` symmetric dot product of `row` against signed INT8
    /// activations `x_q` (returns `Err` on length mismatch or `i32` overflow).
    pub fn dot_row_i8(&self, row: usize, x_q: &[i8]) -> Result<i32, AfqwError> {
        if row >= self.rows || x_q.len() != self.cols {
            return Err(AfqwError::InvalidInput("dot_row_i8 shape mismatch"));
        }
        let base = row * self.cols;
        let mut acc = 0i64;
        if self.bits == 8 {
            for (&wb, &xv) in self.w[base..base + self.cols].iter().zip(x_q.iter()) {
                acc += i64::from(wb as i8) * i64::from(xv);
            }
        } else {
            for (c, &xv) in x_q.iter().enumerate() {
                acc += i64::from(self.quant_at_flat(base + c)) * i64::from(xv);
            }
        }
        i32::try_from(acc).map_err(|_| AfqwError::CapacityExceeded("dot_row_i8 i32 overflow"))
    }

    /// Raw packed weight bytes slice (for fast inner loops in `infer`).
    #[inline]
    pub(crate) fn raw_weights(&self) -> &'a [u8] {
        self.w
    }
}

/// Validated, zero-copy `#![no_std]` `AFQW v1` model view.
#[derive(Debug, Clone, PartialEq)]
pub struct AfqwModel<'a> {
    camera_id: &'a str,
    lens_id: &'a str,
    quant_mode: AfqwQuantMode,
    input_shape: AfqwInputShape<'a>,
    arch: AfqwArch,
    /// Tensors stored in canonical `arch.expected_layers()` order.
    tensors: [AfqwTensor<'a>; AFQW_MAX_TENSORS],
    n_tensors: usize,
    raw_bytes_len: usize,
    calibration: SigmaCalibration<'a>,
    feat_norm: Option<AfqwFeatNorm>,
}

impl<'a> AfqwModel<'a> {
    /// Parses and strictly validates an `AFQW v1` byte slice with zero heap
    /// allocation and zero panics on arbitrary input bytes.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, AfqwError> {
        parse::parse_afqw(bytes)
    }

    #[inline]
    pub const fn camera_id(&self) -> &'a str {
        self.camera_id
    }

    #[inline]
    pub const fn lens_id(&self) -> &'a str {
        self.lens_id
    }

    #[inline]
    pub const fn quant_mode(&self) -> AfqwQuantMode {
        self.quant_mode
    }

    #[inline]
    pub const fn input_shape(&self) -> &AfqwInputShape<'a> {
        &self.input_shape
    }

    #[inline]
    pub const fn arch(&self) -> &AfqwArch {
        &self.arch
    }

    #[inline]
    pub const fn raw_bytes_len(&self) -> usize {
        self.raw_bytes_len
    }

    #[inline]
    pub const fn calibration(&self) -> &SigmaCalibration<'a> {
        &self.calibration
    }

    #[inline]
    pub const fn feat_norm(&self) -> Option<&AfqwFeatNorm> {
        self.feat_norm.as_ref()
    }

    /// Ordered slice of validated tensors.
    #[inline]
    pub fn tensors(&self) -> &[AfqwTensor<'a>] {
        &self.tensors[..self.n_tensors]
    }

    /// Looks up a tensor by canonical name.
    pub fn tensor(&self, name: &str) -> Option<&AfqwTensor<'a>> {
        self.tensors().iter().find(|t| t.name == name)
    }

    /// Returns `true` iff this model consumes split-pupil phase-detection inputs.
    #[inline]
    pub const fn uses_phase(&self) -> bool {
        match self.arch.arch_kind {
            AfqwArchKind::PhysicsRes => match self.arch.afds_kind {
                Some(k) => k.uses_phase(),
                None => false,
            },
            AfqwArchKind::Mlp => match self.arch.family {
                AfqwFamily::SplitPupil => true,
                AfqwFamily::Defocus | AfqwFamily::Scene => false,
                AfqwFamily::Moe => self.input_shape.has_phase,
            },
        }
    }

    /// Verifies that this model may legally execute on a camera with `has_pdaf`.
    pub fn validate_for_camera(&self, has_pdaf: bool) -> Result<(), AfqwError> {
        if !has_pdaf && self.uses_phase() {
            return Err(AfqwError::PhaseLeakage(
                "phase-dependent AFQW model cannot run on a zero-PDAF camera",
            ));
        }
        Ok(())
    }

    /// Verifies that this model matches the requested closed-loop head role and
    /// camera PDAF capability (strictly blocking phase models in `Defocus`/`Scene`).
    pub fn validate_for_head(&self, role: AfqwHeadRole, has_pdaf: bool) -> Result<(), AfqwError> {
        match role {
            AfqwHeadRole::SplitPupil => {
                if !has_pdaf {
                    return Err(AfqwError::PhaseLeakage(
                        "H1_split_pupil disabled on zero-PDAF camera",
                    ));
                }
                let ok = match self.arch.arch_kind {
                    AfqwArchKind::PhysicsRes => self.arch.afds_kind == Some(AfdsKind::SplitPupil),
                    AfqwArchKind::Mlp => {
                        self.arch.family == AfqwFamily::SplitPupil
                            || (self.arch.family == AfqwFamily::Moe && self.input_shape.has_phase)
                    }
                };
                if !ok {
                    return Err(AfqwError::InvalidArch(
                        "model is not compatible with H1_split_pupil role",
                    ));
                }
            }
            AfqwHeadRole::Defocus => {
                if self.uses_phase() {
                    return Err(AfqwError::PhaseLeakage(
                        "phase-dependent model rejected for H2_defocus role",
                    ));
                }
                let ok = match self.arch.arch_kind {
                    AfqwArchKind::PhysicsRes => matches!(
                        self.arch.afds_kind,
                        Some(AfdsKind::Defocus2 | AfdsKind::Defocus3)
                    ),
                    AfqwArchKind::Mlp => self.arch.family == AfqwFamily::Defocus,
                };
                if !ok {
                    return Err(AfqwError::InvalidArch(
                        "model is not compatible with H2_defocus role",
                    ));
                }
            }
            AfqwHeadRole::Scene => {
                if self.uses_phase() {
                    return Err(AfqwError::PhaseLeakage(
                        "phase-dependent model rejected for H3_scene role",
                    ));
                }
                let ok = match self.arch.arch_kind {
                    AfqwArchKind::PhysicsRes => self.arch.afds_kind == Some(AfdsKind::SceneNet),
                    AfqwArchKind::Mlp => self.arch.family == AfqwFamily::Scene,
                };
                if !ok {
                    return Err(AfqwError::InvalidArch(
                        "model is not compatible with H3_scene role",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Validates that a `physics_res` model matches the exact canonical
    /// `AFDSHD01` feature width, `cond_dim == 6`, and spatial shape produced by
    /// `af_common.py::extract_afds_physics_batch`.
    pub fn validate_canonical_afds_schema(&self) -> Result<AfdsKind, AfqwError> {
        if self.arch.arch_kind != AfqwArchKind::PhysicsRes {
            return Err(AfqwError::InvalidArch("expected physics_res architecture"));
        }
        let kind = self
            .arch
            .afds_kind
            .ok_or(AfqwError::InvalidArch("missing afds_kind"))?;
        if self.arch.in_dim != kind.canonical_in_dim() {
            if !kind.uses_phase() && self.arch.in_dim > kind.canonical_in_dim() {
                return Err(AfqwError::PhaseLeakage(
                    "non-phase physics_res in_dim exceeds canonical phase-free width",
                ));
            }
            return Err(AfqwError::InvalidArch(
                "physics_res in_dim differs from canonical AFDSHD01 width",
            ));
        }
        if self.arch.cond_dim != 6 {
            return Err(AfqwError::InvalidArch(
                "canonical AFDSHD01 physics_res requires cond_dim == 6",
            ));
        }
        let sp = self.arch.spatial_shape();
        let sp_ok = match kind {
            AfdsKind::SplitPupil => sp == [116, 20],
            AfdsKind::Defocus2 => sp == [32, 48, 2],
            AfdsKind::Defocus3 => sp == [32, 48, 3],
            AfdsKind::SceneNet => sp == [48, 64, 4],
        };
        if !sp_ok {
            return Err(AfqwError::InvalidArch(
                "physics_res spatial_shape differs from canonical AFDSHD01 shape",
            ));
        }
        Ok(kind)
    }

    /// Normalizes `raw_x` using the embedded `feat_norm` (or copies unchanged
    /// after checking finiteness if no `feat_norm` is present).
    pub fn normalize_features(&self, raw_x: &[f32], out: &mut [f32]) -> Result<(), AfqwError> {
        if raw_x.len() != self.arch.in_dim || out.len() != self.arch.in_dim {
            return Err(AfqwError::InvalidInput("feature vector length mismatch"));
        }
        if let Some(fnorm) = &self.feat_norm {
            fnorm.apply(raw_x, out)
        } else {
            for (&v, dst) in raw_x.iter().zip(out.iter_mut()) {
                if !v.is_finite() {
                    return Err(AfqwError::NonFiniteValue);
                }
                *dst = v;
            }
            Ok(())
        }
    }

    /// Required `f64` scratch arena length for [`Self::forward_mlp`].
    pub fn mlp_arena_f64_len(&self) -> Result<usize, AfqwError> {
        infer::mlp_arena_f64_len(&self.arch)
    }

    /// Required `f32` scratch arena length for [`Self::forward_physics_res`].
    pub fn physics_res_arena_f32_len(&self) -> Result<usize, AfqwError> {
        infer::physics_res_arena_f32_len(&self.arch)
    }

    /// Runs deterministic `mlp` inference matching `af_common.py::forward_reference`.
    pub fn forward_mlp(&self, x: &[f64], arena: &mut [f64]) -> Result<AfqwMlpOutput, AfqwError> {
        infer::forward_mlp(self, x, arena)
    }

    /// Runs deterministic `physics_res` inference matching
    /// `train.py::forward_physics_res_jax` + `SigmaCalibration`.
    pub fn forward_physics_res(
        &self,
        input: &PhysicsResInput<'_>,
        arena: &mut [f32],
    ) -> Result<AfqwPrediction, AfqwError> {
        infer::forward_physics_res(self, input, arena)
    }
}
