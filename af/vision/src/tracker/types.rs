//! Domain types, fixed-point geometry, dual subject/obstacle mask grids,
//! hardware sub-tile projection, cross-zone phase bridge descriptors, and
//! compute/energy telemetry for the Stage-2 `#![no_std]` tracker.

use gr_af_core::{CameraProfile, ComputeEnvelope, ComputeIsa, SubjectHint, SubjectKind};
use thiserror::Error;

use crate::afnn::AfnnError;
use crate::decode::{DecodeResult, Detection, SubjectClass};
use crate::models::FrameSliceU8;
use crate::preprocess::{rgb_pixel_to_ycbcr_i8, PreprocessError};

/// Unit value (`1.0`) in normalized `Q16` sensor coordinates (`0..=65_535`),
/// matching [`crate::decode::Detection`].
pub const Q16_ONE: u32 = 65_535;
/// Midpoint (`0.5`) in normalized `Q16` sensor coordinates.
pub const Q16_HALF: u16 = 32_768;
/// Unit value (`1.0`) in unsigned `Q15` cosine/ratio fields (`32_768 == 1.0`).
pub const Q15_UNIT: u16 = 32_768;
/// Maximum positive value in signed `Q15` similarity fields (`32_767 ≈ 1.0`).
pub const Q15_MAX: i16 = 32_767;

/// Spatial width and height of the fine ROI [`SubjectMaskGrid`] (`16×16`).
pub const MASK_SIDE: usize = 16;
/// Total number of cells in [`SubjectMaskGrid`] (`256`).
pub const MASK_CELLS: usize = MASK_SIDE * MASK_SIDE;
/// Maximum rows or columns in a projected hardware ISP sub-tile grid (`16×16`).
pub const MAX_TILE_SIDE: usize = 16;
/// Maximum total tiles in [`TileMaskProjection`] (`256`).
pub const MAX_TILE_CELLS: usize = MAX_TILE_SIDE * MAX_TILE_SIDE;
/// Maximum inner-phase anchors emitted by [`CrossZoneLink`] (`K = 4`).
pub const MAX_CROSS_ZONE_ANCHORS: usize = 4;
/// L2-normalized signed-`Q7` appearance embedding dimensionality (multiple of 16 for NEON).
pub const EMBED_DIM: usize = 32;
/// Maximum candidate detections fused per tick (zero heap).
pub const MAX_CANDIDATES: usize = 32;
/// Compact nominal on-chip SRAM tier for [`super::MaskEmbedHead`] (`0.5 MiB`).
pub const MASK_HEAD_COMPACT_SRAM_BYTES: usize = 512 * 1024;
/// Hard resident SRAM cap for [`super::MaskEmbedHead`] weights + scratch (`5 MiB`).
pub const MASK_HEAD_MAX_SRAM_BYTES: usize = 5 * 1024 * 1024;

/// Maximum accepted image dimension (`65_535` px) for `u16`-indexed frames.
const MAX_FRAME_DIM: usize = 65_535;
/// Minimum accepted focal length (`0.5 mm = 500 µm`).
pub(super) const MIN_FOCAL_UM: u32 = 500;
/// Maximum accepted focal length (`2_000 mm = 2_000_000 µm`).
pub(super) const MAX_FOCAL_UM: u32 = 2_000_000;
/// Minimum accepted physical sensor dimension (`0.5 mm = 500 µm`).
pub(super) const MIN_SENSOR_UM: u32 = 500;
/// Maximum accepted physical sensor dimension (`200 mm = 200_000 µm`).
pub(super) const MAX_SENSOR_UM: u32 = 200_000;
/// Maximum accepted angular velocity magnitude (`100 rad/s = 100_000_000 µrad/s`).
pub(super) const MAX_OMEGA_URAD_S: i64 = 100_000_000;

/// Typed fail-closed error returned by `af/vision::tracker` entry points.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum TrackerError {
    #[error("invalid tracker configuration: {0}")]
    InvalidConfig(&'static str),
    #[error("invalid tracker optical geometry: {0}")]
    InvalidOptics(&'static str),
    #[error("invalid gyro sample: {0}")]
    InvalidGyro(&'static str),
    #[error("invalid frame view: {0}")]
    InvalidFrame(&'static str),
    #[error("frame buffer length {actual} smaller than required {expected}")]
    FrameLenMismatch { expected: usize, actual: usize },
    #[error("invalid normalized rectangle: {0}")]
    InvalidRect(&'static str),
    #[error(
        "invalid ISP tile projection grid {rows}x{cols} (each must be in 1..={MAX_TILE_SIDE})"
    )]
    InvalidTileGrid { rows: usize, cols: usize },
    #[error("invalid MaskEmbedHead magic header")]
    BadMaskHeadMagic,
    #[error("unsupported MaskEmbedHead version {0}")]
    UnsupportedMaskHeadVersion(u16),
    #[error("MaskEmbedHead CRC-32 mismatch: expected 0x{expected:08x}, actual 0x{actual:08x}")]
    MaskHeadCrcMismatch { expected: u32, actual: u32 },
    #[error("truncated MaskEmbedHead buffer: need {needed} bytes, have {actual}")]
    MaskHeadTruncated { needed: usize, actual: usize },
    #[error("MaskEmbedHead length mismatch: declared {declared} bytes, have {actual}")]
    MaskHeadLengthMismatch { declared: usize, actual: usize },
    #[error("MaskEmbedHead SRAM {needed} bytes exceeds budget {budget} bytes")]
    MaskHeadSramExceeded { needed: usize, budget: usize },
    #[error("invalid MaskEmbedHead specification or weights: {0}")]
    InvalidMaskHead(&'static str),
    #[error("scratch buffer too small: need {needed} bytes, have {actual}")]
    ScratchTooSmall { needed: usize, actual: usize },
    #[error("non-finite floating-point value supplied at tracker boundary")]
    NonFiniteInput,
    #[error(transparent)]
    Afnn(#[from] AfnnError),
    #[error(transparent)]
    Preprocess(#[from] PreprocessError),
}

/// Converts a validated finite normalized `[0.0, 1.0]` coordinate to `Q16`.
#[inline]
pub fn norm_f64_to_q16(v: f64) -> Result<u16, TrackerError> {
    if !v.is_finite() {
        return Err(TrackerError::NonFiniteInput);
    }
    let c = v.clamp(0.0, 1.0);
    Ok((c * (Q16_ONE as f64) + 0.5) as u16)
}

/// Converts a `Q16` coordinate (`0..=65_535`) to normalized `[0.0, 1.0]`.
#[inline]
pub fn q16_to_norm_f64(v: u16) -> f64 {
    f64::from(v) / (Q16_ONE as f64)
}

/// Converts a `Q16` score (`0..=65_535`) to `[0.0, 1.0]` `f32`.
#[inline]
pub fn q16_to_f32(v: u16) -> f32 {
    f32::from(v) / (Q16_ONE as f32)
}

/// Normalized `Q16` 2D point in `[0, 65_535]^2` (`(0, 0)` top-left, `(65535, 65535)` bottom-right).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PointQ16 {
    pub x_q16: u16,
    pub y_q16: u16,
}

impl PointQ16 {
    pub const CENTER: Self = Self {
        x_q16: Q16_HALF,
        y_q16: Q16_HALF,
    };

    #[inline]
    pub const fn new(x_q16: u16, y_q16: u16) -> Self {
        Self { x_q16, y_q16 }
    }

    pub fn from_norm(x: f64, y: f64) -> Result<Self, TrackerError> {
        if !x.is_finite() || !y.is_finite() {
            return Err(TrackerError::NonFiniteInput);
        }
        if !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) {
            return Err(TrackerError::InvalidRect("point outside [0, 1]"));
        }
        Ok(Self {
            x_q16: norm_f64_to_q16(x)?,
            y_q16: norm_f64_to_q16(y)?,
        })
    }

    #[inline]
    pub fn to_norm_f64(self) -> [f64; 2] {
        [q16_to_norm_f64(self.x_q16), q16_to_norm_f64(self.y_q16)]
    }

    /// Squared Euclidean distance in `Q16^2` (exact `u64`, zero overflow).
    #[inline]
    pub const fn dist_sq(self, other: Self) -> u64 {
        let dx = self.x_q16.abs_diff(other.x_q16) as u64;
        let dy = self.y_q16.abs_diff(other.y_q16) as u64;
        dx * dx + dy * dy
    }
}

/// Axis-aligned normalized `Q16` rectangle `[x0, y0, x1, y1]` in `[0, 65_535]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RectQ16 {
    pub x0_q16: u16,
    pub y0_q16: u16,
    pub x1_q16: u16,
    pub y1_q16: u16,
}

impl RectQ16 {
    pub const EMPTY: Self = Self {
        x0_q16: 0,
        y0_q16: 0,
        x1_q16: 0,
        y1_q16: 0,
    };

    pub const FULL: Self = Self {
        x0_q16: 0,
        y0_q16: 0,
        x1_q16: u16::MAX,
        y1_q16: u16::MAX,
    };

    /// Validated non-empty constructor (`x0 < x1` and `y0 < y1`).
    pub const fn new(
        x0_q16: u16,
        y0_q16: u16,
        x1_q16: u16,
        y1_q16: u16,
    ) -> Result<Self, TrackerError> {
        if x0_q16 >= x1_q16 || y0_q16 >= y1_q16 {
            return Err(TrackerError::InvalidRect(
                "rect requires x0 < x1 and y0 < y1",
            ));
        }
        Ok(Self {
            x0_q16,
            y0_q16,
            x1_q16,
            y1_q16,
        })
    }

    /// Validated constructor from normalized `[0.0, 1.0]` floating-point bounds.
    pub fn from_norm(x0: f64, y0: f64, x1: f64, y1: f64) -> Result<Self, TrackerError> {
        if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
            return Err(TrackerError::NonFiniteInput);
        }
        if x0 < 0.0 || y0 < 0.0 || x1 > 1.0 || y1 > 1.0 || x0 >= x1 || y0 >= y1 {
            return Err(TrackerError::InvalidRect(
                "normalized rect must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1",
            ));
        }
        let mut rx0 = norm_f64_to_q16(x0)?;
        let mut ry0 = norm_f64_to_q16(y0)?;
        let mut rx1 = norm_f64_to_q16(x1)?;
        let mut ry1 = norm_f64_to_q16(y1)?;
        if rx1 <= rx0 {
            if rx0 == u16::MAX {
                rx0 = u16::MAX - 1;
                rx1 = u16::MAX;
            } else {
                rx1 = rx0 + 1;
            }
        }
        if ry1 <= ry0 {
            if ry0 == u16::MAX {
                ry0 = u16::MAX - 1;
                ry1 = u16::MAX;
            } else {
                ry1 = ry0 + 1;
            }
        }
        Self::new(rx0, ry0, rx1, ry1)
    }

    /// Builds a guaranteed valid (`>= min_side` per axis) in-frame rectangle around `(cx, cy)`.
    #[inline]
    pub fn from_center_size_clamped(cx: i32, cy: i32, w: i32, h: i32, min_side: u16) -> Self {
        let min_s = i32::from(min_side.max(1));
        let ws = w.max(min_s).min(Q16_ONE as i32);
        let hs = h.max(min_s).min(Q16_ONE as i32);
        let mut x0 = cx.saturating_sub(ws / 2);
        let mut y0 = cy.saturating_sub(hs / 2);
        let max_x0 = (Q16_ONE as i32) - ws;
        let max_y0 = (Q16_ONE as i32) - hs;
        x0 = x0.max(0).min(max_x0);
        y0 = y0.max(0).min(max_y0);
        let x1 = (x0 + ws).max(x0 + 1).min(Q16_ONE as i32);
        let y1 = (y0 + hs).max(y0 + 1).min(Q16_ONE as i32);
        Self {
            x0_q16: x0 as u16,
            y0_q16: y0 as u16,
            x1_q16: x1 as u16,
            y1_q16: y1 as u16,
        }
    }

    #[inline]
    pub const fn is_valid(self) -> bool {
        self.x1_q16 > self.x0_q16 && self.y1_q16 > self.y0_q16
    }

    #[inline]
    pub const fn width_q16(self) -> u16 {
        self.x1_q16.saturating_sub(self.x0_q16)
    }

    #[inline]
    pub const fn height_q16(self) -> u16 {
        self.y1_q16.saturating_sub(self.y0_q16)
    }

    #[inline]
    pub const fn center(self) -> PointQ16 {
        PointQ16 {
            x_q16: ((self.x0_q16 as u32 + self.x1_q16 as u32) / 2) as u16,
            y_q16: ((self.y0_q16 as u32 + self.y1_q16 as u32) / 2) as u16,
        }
    }

    #[inline]
    pub const fn area_u64(self) -> u64 {
        (self.width_q16() as u64) * (self.height_q16() as u64)
    }

    #[inline]
    pub const fn contains_point(self, p: PointQ16) -> bool {
        self.is_valid()
            && p.x_q16 >= self.x0_q16
            && p.x_q16 <= self.x1_q16
            && p.y_q16 >= self.y0_q16
            && p.y_q16 <= self.y1_q16
    }

    #[inline]
    pub fn intersect(self, other: Self) -> Option<Self> {
        let x0 = self.x0_q16.max(other.x0_q16);
        let y0 = self.y0_q16.max(other.y0_q16);
        let x1 = self.x1_q16.min(other.x1_q16);
        let y1 = self.y1_q16.min(other.y1_q16);
        if x1 > x0 && y1 > y0 {
            Some(Self {
                x0_q16: x0,
                y0_q16: y0,
                x1_q16: x1,
                y1_q16: y1,
            })
        } else {
            None
        }
    }

    /// Exact integer intersection-over-union in `Q16` (`0..=65_535`).
    #[inline]
    pub fn iou_q16(self, other: Self) -> u16 {
        let Some(inter) = self.intersect(other) else {
            return 0;
        };
        let ia = inter.area_u64();
        let union = self.area_u64() + other.area_u64() - ia;
        if union == 0 {
            return 0;
        }
        ((ia * u64::from(Q16_ONE) + union / 2) / union).min(u64::from(Q16_ONE)) as u16
    }

    /// Fraction of `self` covered by `other` in `Q16` (`0..=65_535`).
    #[inline]
    pub fn overlap_fraction_q16(self, other: Self) -> u16 {
        let sa = self.area_u64();
        if sa == 0 {
            return 0;
        }
        let Some(inter) = self.intersect(other) else {
            return 0;
        };
        ((inter.area_u64() * u64::from(Q16_ONE) + sa / 2) / sa).min(u64::from(Q16_ONE)) as u16
    }

    /// Expands `self` symmetrically by `pad_frac_q8 / 256` of width/height, clamped in-frame.
    #[inline]
    pub fn expanded_q8(self, pad_frac_q8: u16) -> Self {
        if !self.is_valid() {
            return self;
        }
        let dx = ((u32::from(self.width_q16()) * u32::from(pad_frac_q8)) >> 8) as i32;
        let dy = ((u32::from(self.height_q16()) * u32::from(pad_frac_q8)) >> 8) as i32;
        let x0 = (i32::from(self.x0_q16) - dx).max(0) as u16;
        let y0 = (i32::from(self.y0_q16) - dy).max(0) as u16;
        let x1 = (i32::from(self.x1_q16) + dx)
            .min(Q16_ONE as i32)
            .max(i32::from(x0) + 1) as u16;
        let y1 = (i32::from(self.y1_q16) + dy)
            .min(Q16_ONE as i32)
            .max(i32::from(y0) + 1) as u16;
        Self {
            x0_q16: x0,
            y0_q16: y0,
            x1_q16: x1,
            y1_q16: y1,
        }
    }

    /// Returns `(touches_horiz_edge, touches_vert_edge)` within `margin_q16` of sensor borders.
    #[inline]
    pub const fn border_contact(self, margin_q16: u16) -> (bool, bool) {
        let hi = u16::MAX.saturating_sub(margin_q16);
        let h = self.x0_q16 <= margin_q16 || self.x1_q16 >= hi;
        let v = self.y0_q16 <= margin_q16 || self.y1_q16 >= hi;
        (h, v)
    }

    #[inline]
    pub fn to_norm_f64(self) -> [f64; 4] {
        [
            q16_to_norm_f64(self.x0_q16),
            q16_to_norm_f64(self.y0_q16),
            q16_to_norm_f64(self.x1_q16),
            q16_to_norm_f64(self.y1_q16),
        ]
    }
}

/// Live-view pixel encoding accepted by [`FrameView`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PixelFormat {
    /// Single-channel 8-bit luma (`Y`).
    LumaU8 = 0,
    /// Interleaved 3-channel 8-bit sRGB (`R, G, B`).
    RgbU8 = 1,
    /// Interleaved 3-channel 8-bit full-range BT.601 YCbCr (`Y, Cb, Cr`).
    YCbCrU8 = 2,
}

impl PixelFormat {
    #[inline]
    pub const fn channels(self) -> usize {
        match self {
            Self::LumaU8 => 1,
            Self::RgbU8 | Self::YCbCrU8 => 3,
        }
    }
}

/// Validated, zero-copy, arbitrary-resolution live-view frame descriptor.
#[derive(Debug, Clone, Copy)]
pub struct FrameView<'a> {
    data: &'a [u8],
    width: usize,
    height: usize,
    stride_bytes: usize,
    format: PixelFormat,
}

impl<'a> FrameView<'a> {
    /// Validates a strided frame buffer (`1 <= w, h <= 65_535`, zero overflow).
    pub fn from_strided(
        data: &'a [u8],
        width: usize,
        height: usize,
        stride_bytes: usize,
        format: PixelFormat,
    ) -> Result<Self, TrackerError> {
        if width == 0 || height == 0 || width > MAX_FRAME_DIM || height > MAX_FRAME_DIM {
            return Err(TrackerError::InvalidFrame(
                "frame width and height must be in 1..=65535",
            ));
        }
        let ch = format.channels();
        let min_row = width
            .checked_mul(ch)
            .ok_or(TrackerError::InvalidFrame("frame row byte overflow"))?;
        if stride_bytes < min_row {
            return Err(TrackerError::InvalidFrame(
                "row stride smaller than width * channels",
            ));
        }
        let expected = (height - 1)
            .checked_mul(stride_bytes)
            .and_then(|n| n.checked_add(min_row))
            .ok_or(TrackerError::InvalidFrame("frame buffer byte overflow"))?;
        if data.len() < expected {
            return Err(TrackerError::FrameLenMismatch {
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            data,
            width,
            height,
            stride_bytes,
            format,
        })
    }

    /// Wraps an existing [`FrameSliceU8`] from [`crate::models`].
    pub fn from_frame_slice(
        slice: FrameSliceU8<'a>,
        format: PixelFormat,
    ) -> Result<Self, TrackerError> {
        if usize::from(slice.c) != format.channels() {
            return Err(TrackerError::InvalidFrame(
                "FrameSliceU8 channel count does not match PixelFormat",
            ));
        }
        let w = usize::from(slice.w);
        let h = usize::from(slice.h);
        let stride = w
            .checked_mul(format.channels())
            .ok_or(TrackerError::InvalidFrame("frame stride overflow"))?;
        Self::from_strided(slice.data, w, h, stride, format)
    }

    /// Tightly packed interleaved 8-bit sRGB constructor.
    pub fn from_rgb(data: &'a [u8], width: usize, height: usize) -> Result<Self, TrackerError> {
        let stride = width
            .checked_mul(3)
            .ok_or(TrackerError::InvalidFrame("RGB stride overflow"))?;
        Self::from_strided(data, width, height, stride, PixelFormat::RgbU8)
    }

    /// Tightly packed 8-bit luma constructor.
    pub fn from_luma(data: &'a [u8], width: usize, height: usize) -> Result<Self, TrackerError> {
        Self::from_strided(data, width, height, width, PixelFormat::LumaU8)
    }

    /// Tightly packed interleaved 8-bit BT.601 YCbCr constructor.
    pub fn from_ycbcr(data: &'a [u8], width: usize, height: usize) -> Result<Self, TrackerError> {
        let stride = width
            .checked_mul(3)
            .ok_or(TrackerError::InvalidFrame("YCbCr stride overflow"))?;
        Self::from_strided(data, width, height, stride, PixelFormat::YCbCrU8)
    }

    #[inline]
    pub const fn width(&self) -> usize {
        self.width
    }

    #[inline]
    pub const fn height(&self) -> usize {
        self.height
    }

    #[inline]
    pub const fn stride_bytes(&self) -> usize {
        self.stride_bytes
    }

    #[inline]
    pub const fn format(&self) -> PixelFormat {
        self.format
    }

    #[inline]
    pub const fn data(&self) -> &'a [u8] {
        self.data
    }

    /// Returns tightly packed RGB slice when `format == RgbU8` and `stride == 3 * width`.
    #[inline]
    pub fn as_tight_rgb(&self) -> Option<&'a [u8]> {
        if self.format == PixelFormat::RgbU8 && self.stride_bytes == self.width * 3 {
            let n = self.width * self.height * 3;
            self.data.get(..n)
        } else {
            None
        }
    }

    /// Samples zero-centered BT.601 YCbCr `i8` (`[-128, 127]`) at clamped `(x, y)`,
    /// reusing [`crate::preprocess::rgb_pixel_to_ycbcr_i8`].
    #[inline]
    pub fn sample_ycbcr_i8(&self, x: usize, y: usize) -> [i8; 3] {
        let sx = x.min(self.width - 1);
        let sy = y.min(self.height - 1);
        let row = sy * self.stride_bytes;
        match self.format {
            PixelFormat::LumaU8 => [(i16::from(self.data[row + sx]) - 128) as i8, 0, 0],
            PixelFormat::RgbU8 => {
                let p = row + sx * 3;
                rgb_pixel_to_ycbcr_i8(self.data[p], self.data[p + 1], self.data[p + 2])
            }
            PixelFormat::YCbCrU8 => {
                let p = row + sx * 3;
                [
                    (i16::from(self.data[p]) - 128) as i8,
                    (i16::from(self.data[p + 1]) - 128) as i8,
                    (i16::from(self.data[p + 2]) - 128) as i8,
                ]
            }
        }
    }

    /// Maps normalized `Q16` `(x, y)` to clamped integer pixel coordinates `(px, py)`.
    /// Since `x_q16 <= 65_535 < 2^16` and `width <= 65_535`, `x_q16 * width < u32::MAX`
    /// and `(x_q16 * width) >> 16 < width` (2 ARMv7 instructions, zero 64-bit division).
    #[inline]
    pub fn q16_to_px(&self, x_q16: u16, y_q16: u16) -> (usize, usize) {
        let px = ((u32::from(x_q16) * (self.width as u32)) >> 16) as usize;
        let py = ((u32::from(y_q16) * (self.height as u32)) >> 16) as usize;
        (px, py)
    }

    /// Samples zero-centered BT.601 YCbCr `i8` at normalized `Q16` coordinates.
    #[inline]
    pub fn sample_ycbcr_q16(&self, x_q16: u16, y_q16: u16) -> [i8; 3] {
        let (px, py) = self.q16_to_px(x_q16, y_q16);
        self.sample_ycbcr_i8(px, py)
    }
}

/// Camera-agnostic optical & phase-coverage parameters for one frame (zero camera hardcoding).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrackerOptics {
    /// Active effective focal length in micrometers (`500..=2_000_000`).
    pub focal_length_um: u32,
    /// Active physical sensor width in micrometers (`500..=200_000`).
    pub sensor_w_um: u32,
    /// Active physical sensor height in micrometers (`500..=200_000`).
    pub sensor_h_um: u32,
    /// Active aperture `f_number * 100` (e.g. `280` for `f/2.8`; informational, clamped `50..=6400`).
    pub aperture_x100: u32,
    /// Optional normalized phase-detect coverage rectangle (`None` on CDAF-only bodies).
    pub pdaf_coverage_rect: Option<RectQ16>,
    /// Logical inner-phase sub-tile rows (`1..=16`) used when indexing [`CrossZoneLink`].
    pub pdaf_grid_rows: u8,
    /// Logical inner-phase sub-tile columns (`1..=16`) used when indexing [`CrossZoneLink`].
    pub pdaf_grid_cols: u8,
}

impl TrackerOptics {
    /// Validates physical lens & sensor dimensions in millimeters (`0.5..=2000 mm` focal,
    /// `0.5..=200 mm` sensor) plus optional caller-supplied `pdaf_coverage_rect`.
    pub fn from_mm(
        focal_length_mm: f64,
        sensor_w_mm: f64,
        sensor_h_mm: f64,
        pdaf_coverage_rect: Option<RectQ16>,
    ) -> Result<Self, TrackerError> {
        if !focal_length_mm.is_finite() || !sensor_w_mm.is_finite() || !sensor_h_mm.is_finite() {
            return Err(TrackerError::NonFiniteInput);
        }
        let f_um_f = focal_length_mm * 1_000.0;
        let sw_um_f = sensor_w_mm * 1_000.0;
        let sh_um_f = sensor_h_mm * 1_000.0;
        if !(f64::from(MIN_FOCAL_UM)..=f64::from(MAX_FOCAL_UM)).contains(&f_um_f) {
            return Err(TrackerError::InvalidOptics(
                "focal_length_mm outside [0.5, 2000.0] mm",
            ));
        }
        if !(f64::from(MIN_SENSOR_UM)..=f64::from(MAX_SENSOR_UM)).contains(&sw_um_f)
            || !(f64::from(MIN_SENSOR_UM)..=f64::from(MAX_SENSOR_UM)).contains(&sh_um_f)
        {
            return Err(TrackerError::InvalidOptics(
                "sensor_w_mm / sensor_h_mm outside [0.5, 200.0] mm",
            ));
        }
        if let Some(r) = pdaf_coverage_rect {
            if !r.is_valid() {
                return Err(TrackerError::InvalidOptics("pdaf_coverage_rect is empty"));
            }
        }
        Ok(Self {
            focal_length_um: (f_um_f + 0.5) as u32,
            sensor_w_um: (sw_um_f + 0.5) as u32,
            sensor_h_um: (sh_um_f + 0.5) as u32,
            aperture_x100: 280,
            pdaf_coverage_rect,
            pdaf_grid_rows: 8,
            pdaf_grid_cols: 8,
        })
    }

    /// Derives [`TrackerOptics`] directly from any validated [`CameraProfile`]
    /// (including `PhaseDetectSpec::None` CDAF-only bodies and arbitrary lenses).
    pub fn from_camera_profile(profile: &CameraProfile) -> Result<Self, TrackerError> {
        let (pdaf_rect, rows, cols) = match profile.phase_detect().array() {
            Some(a) => {
                let rect = RectQ16::from_norm(
                    a.coverage_x0_norm,
                    a.coverage_y0_norm,
                    a.coverage_x1_norm,
                    a.coverage_y1_norm,
                )?;
                let r = a.grid_rows.max(1).min(MAX_TILE_SIDE as u16) as u8;
                let c = a.grid_cols.max(1).min(MAX_TILE_SIDE as u16) as u8;
                (Some(rect), r, c)
            }
            None => (None, 8, 8),
        };
        Self::from_mm(
            profile.lens.focal_length_mm,
            profile.sensor().width_mm,
            profile.sensor().height_mm,
            pdaf_rect,
        )?
        .with_pdaf_grid(rows, cols)?
        .with_aperture(profile.lens.min_f_number)
    }

    /// Configures the logical inner-phase sub-tile grid (`1..=16 × 1..=16`).
    pub const fn with_pdaf_grid(mut self, rows: u8, cols: u8) -> Result<Self, TrackerError> {
        if rows == 0 || cols == 0 || rows as usize > MAX_TILE_SIDE || cols as usize > MAX_TILE_SIDE
        {
            return Err(TrackerError::InvalidTileGrid {
                rows: rows as usize,
                cols: cols as usize,
            });
        }
        self.pdaf_grid_rows = rows;
        self.pdaf_grid_cols = cols;
        Ok(self)
    }

    /// Records the active lens f-number (`0.5..=64.0`; fail-closed on non-finite/non-positive).
    pub fn with_aperture(mut self, f_number: f64) -> Result<Self, TrackerError> {
        if !f_number.is_finite() {
            return Err(TrackerError::NonFiniteInput);
        }
        if f_number <= 0.0 {
            return Err(TrackerError::InvalidOptics("f_number must be > 0"));
        }
        let x100 = (f_number * 100.0 + 0.5).clamp(50.0, 6_400.0) as u32;
        self.aperture_x100 = x100;
        Ok(self)
    }

    /// Re-checks invariants when a caller mutates public fields directly.
    pub const fn validate(&self) -> Result<(), TrackerError> {
        if self.focal_length_um < MIN_FOCAL_UM || self.focal_length_um > MAX_FOCAL_UM {
            return Err(TrackerError::InvalidOptics("focal_length_um out of bounds"));
        }
        if self.sensor_w_um < MIN_SENSOR_UM
            || self.sensor_w_um > MAX_SENSOR_UM
            || self.sensor_h_um < MIN_SENSOR_UM
            || self.sensor_h_um > MAX_SENSOR_UM
        {
            return Err(TrackerError::InvalidOptics("sensor_um out of bounds"));
        }
        if self.aperture_x100 < 50 || self.aperture_x100 > 6_400 {
            return Err(TrackerError::InvalidOptics("aperture_x100 out of bounds"));
        }
        if self.pdaf_grid_rows == 0
            || self.pdaf_grid_cols == 0
            || self.pdaf_grid_rows as usize > MAX_TILE_SIDE
            || self.pdaf_grid_cols as usize > MAX_TILE_SIDE
        {
            return Err(TrackerError::InvalidTileGrid {
                rows: self.pdaf_grid_rows as usize,
                cols: self.pdaf_grid_cols as usize,
            });
        }
        if let Some(r) = self.pdaf_coverage_rect {
            if !r.is_valid() {
                return Err(TrackerError::InvalidOptics("pdaf_coverage_rect is empty"));
            }
        }
        Ok(())
    }

    #[inline]
    pub fn focal_length_mm(&self) -> f64 {
        f64::from(self.focal_length_um) * 1e-3
    }
}

/// Camera-frame IMU angular-rate sample for ego-motion prediction and whip-pan detection.
///
/// Right-handed camera axes (`+X` right, `+Y` down, `+Z` optical axis forward):
/// - `omega_yaw > 0`: camera pans right -> stationary world image shifts left (`-x`).
/// - `omega_pitch > 0`: camera tilts up -> stationary world image shifts down (`+y`).
/// - `omega_roll > 0`: camera rolls clockwise around `+Z`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GyroSample {
    /// Pitch rate in micro-radians per second (`[-1e8, 1e8]`).
    pub omega_pitch_urad_s: i64,
    /// Yaw rate in micro-radians per second (`[-1e8, 1e8]`).
    pub omega_yaw_urad_s: i64,
    /// Roll rate in micro-radians per second (`[-1e8, 1e8]`).
    pub omega_roll_urad_s: i64,
    /// Elapsed frame interval in microseconds (`0` allowed; clamped to `<= 2_000_000` in filter).
    pub dt_us: u32,
}

impl GyroSample {
    #[inline]
    pub const fn stationary(dt_us: u32) -> Self {
        Self {
            omega_pitch_urad_s: 0,
            omega_yaw_urad_s: 0,
            omega_roll_urad_s: 0,
            dt_us,
        }
    }

    /// Validated boundary constructor converting `rad/s` (`pitch, yaw`) into fixed-point `µrad/s`.
    pub fn from_pitch_yaw(
        omega_pitch_rad_s: f32,
        omega_yaw_rad_s: f32,
        dt_us: u32,
    ) -> Result<Self, TrackerError> {
        Self::from_rad_s(omega_pitch_rad_s, omega_yaw_rad_s, 0.0, dt_us)
    }

    /// Validated boundary constructor converting `rad/s` (`pitch, yaw, roll`) into `µrad/s`.
    pub fn from_rad_s(
        omega_pitch_rad_s: f32,
        omega_yaw_rad_s: f32,
        omega_roll_rad_s: f32,
        dt_us: u32,
    ) -> Result<Self, TrackerError> {
        #[inline]
        fn to_urad_s(v: f32) -> Result<i64, TrackerError> {
            if !v.is_finite() {
                return Err(TrackerError::NonFiniteInput);
            }
            let lim = MAX_OMEGA_URAD_S as f64;
            let scaled = (f64::from(v) * 1_000_000.0).max(-lim).min(lim);
            if scaled >= 0.0 {
                Ok((scaled + 0.5) as i64)
            } else {
                Ok((scaled - 0.5) as i64)
            }
        }
        Ok(Self {
            omega_pitch_urad_s: to_urad_s(omega_pitch_rad_s)?,
            omega_yaw_urad_s: to_urad_s(omega_yaw_rad_s)?,
            omega_roll_urad_s: to_urad_s(omega_roll_rad_s)?,
            dt_us,
        })
    }

    /// Re-checks angular-rate bounds when constructed from raw integer fields.
    pub const fn validate(&self) -> Result<(), TrackerError> {
        if self.omega_pitch_urad_s < -MAX_OMEGA_URAD_S
            || self.omega_pitch_urad_s > MAX_OMEGA_URAD_S
            || self.omega_yaw_urad_s < -MAX_OMEGA_URAD_S
            || self.omega_yaw_urad_s > MAX_OMEGA_URAD_S
            || self.omega_roll_urad_s < -MAX_OMEGA_URAD_S
            || self.omega_roll_urad_s > MAX_OMEGA_URAD_S
        {
            return Err(TrackerError::InvalidGyro(
                "omega_urad_s exceeds +/-100 rad/s",
            ));
        }
        Ok(())
    }

    /// Pitch+yaw angular speed magnitude in `µrad/s` (exact integer `isqrt`, zero overflow).
    #[inline]
    pub fn pan_tilt_speed_urad_s(&self) -> u64 {
        let p = u128::from(self.omega_pitch_urad_s.unsigned_abs());
        let y = u128::from(self.omega_yaw_urad_s.unsigned_abs());
        (p * p + y * y).isqrt() as u64
    }

    /// Integrated `(d_pitch, d_yaw, d_roll)` over `dt_us` (clamped `<= 1 s`) in `µrad`.
    #[inline]
    pub fn integrated_urad(&self) -> (i64, i64, i64) {
        let dt = i128::from(self.dt_us.min(1_000_000));
        let scale = |w: i64| -> i64 {
            let num = i128::from(w) * dt;
            let adj = if num >= 0 {
                (num + 500_000) / 1_000_000
            } else {
                (num - 500_000) / 1_000_000
            };
            adj as i64
        };
        (
            scale(self.omega_pitch_urad_s),
            scale(self.omega_yaw_urad_s),
            scale(self.omega_roll_urad_s),
        )
    }
}

/// Eye laterality in image coordinates (`Left` = smaller image `x`, `Right` = larger image `x`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum EyeSide {
    Left = 0,
    Right = 1,
}

impl EyeSide {
    #[inline]
    pub const fn other(self) -> Self {
        match self {
            Self::Left => Self::Right,
            Self::Right => Self::Left,
        }
    }
}

/// Hierarchical Stage-2 autofocus target class (`Eye -> Face -> Head -> Person`, plus `GenericTap`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TargetKind {
    Eye(EyeSide),
    Face,
    Head,
    Person,
    GenericTap,
}

impl TargetKind {
    /// Strict priority tier for hierarchical automatic selection:
    /// `Eye (4) > Face (3) > Head (2) > Person (1)`.
    #[inline]
    pub const fn cascade_tier(self) -> u8 {
        match self {
            Self::Eye(_) => 4,
            Self::Face => 3,
            Self::Head => 2,
            Self::Person => 1,
            Self::GenericTap => 5,
        }
    }

    #[inline]
    pub const fn is_human_part(self) -> bool {
        !matches!(self, Self::GenericTap)
    }

    /// Canonical focus-anchor point inside `bbox` for this target class.
    #[inline]
    pub fn default_anchor(self, bbox: RectQ16) -> PointQ16 {
        let cx = bbox.center().x_q16;
        let h = u32::from(bbox.height_q16());
        let y = match self {
            Self::Eye(_) | Self::GenericTap => u32::from(bbox.center().y_q16),
            // Eye plane inside a face or head bounding box (matches `decode::select_af_target`).
            Self::Face => u32::from(bbox.y0_q16) + (h * 40 + 50) / 100,
            Self::Head => u32::from(bbox.y0_q16) + (h * 45 + 50) / 100,
            // Upper-torso / sternum plane avoiding arm-torso background holes.
            Self::Person => u32::from(bbox.y0_q16) + (h + 2) / 4,
        };
        PointQ16::new(cx, y.min(Q16_ONE) as u16)
    }
}

/// Detected eye keypoint + local eye-socket box in normalized `Q16`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EyeKeypoint {
    pub side: EyeSide,
    pub center: PointQ16,
    pub bbox: RectQ16,
    pub score_q16: u16,
}

/// Candidate subject observation from `PersonHead-Nano`, `MaskEmbedHead`, or an external head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubjectCandidate {
    pub kind: TargetKind,
    pub bbox: RectQ16,
    pub score_q16: u16,
    /// Optional associated full/upper-body box (powers `CrossZoneLink` torso phase bridge).
    pub person_box: Option<RectQ16>,
    /// Optional associated face/head box (powers anthropometric `SizeDistancePrior`).
    pub head_or_face_box: Option<RectQ16>,
    /// Optional left-eye landmark within this face/head.
    pub left_eye: Option<EyeKeypoint>,
    /// Optional right-eye landmark within this face/head.
    pub right_eye: Option<EyeKeypoint>,
    /// Optional pre-computed L2-normalized signed-`Q7` appearance embedding.
    pub embed_q7: Option<[i8; EMBED_DIM]>,
}

impl SubjectCandidate {
    pub const EMPTY: Self = Self {
        kind: TargetKind::Person,
        bbox: RectQ16::EMPTY,
        score_q16: 0,
        person_box: None,
        head_or_face_box: None,
        left_eye: None,
        right_eye: None,
        embed_q7: None,
    };

    /// Creates a basic candidate from `(kind, bbox, score_q16)`.
    pub const fn new(kind: TargetKind, bbox: RectQ16, score_q16: u16) -> Self {
        let person_box = if matches!(kind, TargetKind::Person) {
            Some(bbox)
        } else {
            None
        };
        let head_or_face_box = if matches!(kind, TargetKind::Head | TargetKind::Face) {
            Some(bbox)
        } else {
            None
        };
        Self {
            kind,
            bbox,
            score_q16,
            person_box,
            head_or_face_box,
            left_eye: None,
            right_eye: None,
            embed_q7: None,
        }
    }

    /// Lossless bridge from an existing `PersonHead-Nano` [`Detection`].
    #[inline]
    pub const fn from_detection(det: &Detection) -> Self {
        let kind = match det.class {
            SubjectClass::Head => TargetKind::Head,
            SubjectClass::Person => TargetKind::Person,
        };
        let bbox = RectQ16 {
            x0_q16: det.x0_q16,
            y0_q16: det.y0_q16,
            x1_q16: det.x1_q16,
            y1_q16: det.y1_q16,
        };
        Self::new(kind, bbox, det.score_q16)
    }
}

/// Converts a `PersonHead-Nano` [`DecodeResult`] into up to [`MAX_CANDIDATES`] candidates,
/// linking each `Head` detection to its best enclosing `Person` detection so torso geometry
/// is preserved for [`CrossZoneLink`] and [`SizeDistancePrior`].
pub fn candidates_from_decode(
    decoded: &DecodeResult,
    out: &mut [SubjectCandidate; MAX_CANDIDATES],
) -> usize {
    let dets = decoded.detections();
    let mut n = 0usize;
    for d in dets {
        if n >= MAX_CANDIDATES {
            break;
        }
        let c = SubjectCandidate::from_detection(d);
        if c.bbox.is_valid() && c.score_q16 > 0 {
            out[n] = c;
            n += 1;
        }
    }
    link_candidate_hierarchy(&mut out[..n]);
    n
}

/// Links `Eye -> Face/Head -> Person` parent boxes in-place across a candidate slice.
pub fn link_candidate_hierarchy(cands: &mut [SubjectCandidate]) {
    let len = cands.len();
    for i in 0..len {
        let ci = cands[i];
        if !ci.bbox.is_valid() {
            continue;
        }
        // Attach enclosing Head/Face box to standalone Eye or Face candidates.
        if matches!(ci.kind, TargetKind::Eye(_) | TargetKind::Face) && ci.head_or_face_box.is_none()
        {
            let mut best: Option<(u16, RectQ16)> = None;
            for cj in cands.iter() {
                if i < len
                    && matches!(cj.kind, TargetKind::Face | TargetKind::Head)
                    && cj.bbox.area_u64() > ci.bbox.area_u64()
                {
                    let ov = ci.bbox.overlap_fraction_q16(cj.bbox);
                    if ov >= 32_768 && best.is_none_or(|(b, _)| ov > b) {
                        best = Some((ov, cj.bbox));
                    }
                }
            }
            if let Some((_, hb)) = best {
                cands[i].head_or_face_box = Some(hb);
            }
        }
        // Attach enclosing/attached Person box to Eye/Face/Head candidates.
        if matches!(
            ci.kind,
            TargetKind::Eye(_) | TargetKind::Face | TargetKind::Head
        ) && ci.person_box.is_none()
        {
            let ref_box = cands[i].head_or_face_box.unwrap_or(ci.bbox);
            let ref_c = ref_box.center();
            let mut best: Option<(u32, RectQ16)> = None;
            for cj in cands.iter() {
                if cj.kind != TargetKind::Person || !cj.bbox.is_valid() {
                    continue;
                }
                if cj.bbox.area_u64() <= ref_box.area_u64() {
                    continue;
                }
                let ov = ref_box.overlap_fraction_q16(cj.bbox);
                // Also accept a torso box anchored immediately below the head.
                let horiz_ok = ref_c.x_q16 >= cj.bbox.x0_q16 && ref_c.x_q16 <= cj.bbox.x1_q16;
                let top_gap = cj.bbox.y0_q16.abs_diff(ref_box.y1_q16);
                let attached = horiz_ok && top_gap <= ref_box.height_q16() / 2;
                if ov >= 22_000 || attached {
                    let score = u32::from(ov) + u32::from(cj.score_q16) / 2;
                    if best.is_none_or(|(bs, _)| score > bs) {
                        best = Some((score, cj.bbox));
                    }
                }
            }
            if let Some((_, pb)) = best {
                cands[i].person_box = Some(pb);
            }
        }
    }
}

/// User tap-point or half-press-box touch-AF tracking command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TapRequest {
    /// Touch-AF tap point plus initial box side in `Q16` (tightened only onto cleanly bounded 2D objects).
    Point {
        point: PointQ16,
        initial_side_q16: u16,
    },
    /// Explicit half-press / user-selected AF box in normalized `Q16`.
    Box(RectQ16),
}

impl TapRequest {
    /// Default touch-AF point selection (`~14%` initial window).
    #[inline]
    pub const fn point(point: PointQ16) -> Self {
        Self::Point {
            point,
            initial_side_q16: 9_175,
        }
    }

    /// Explicit half-press AF box selection.
    #[inline]
    pub const fn from_box(rect: RectQ16) -> Self {
        Self::Box(rect)
    }
}

/// Three-regime touch/box-AF operating mode ([`TapRegime::None`] during auto-detect).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum TapRegime {
    /// Automatic hierarchical `Eye -> Face -> Head -> Person` acquisition (no user tap active).
    #[default]
    None = 0,
    /// User tap bound to a verified `Eye`/`Face`/`Head`/`Person` detection: preserves full
    /// semantic class, re-ID, torso bridge, and [`SizeDistancePrior`] under strict tap ownership
    /// so no other face/person can hijack the track until [`super::SubjectTracker::clear_tap`].
    SemanticTap = 1,
    /// User tap on a unique 2D corner/object landmark passing both the rotationally invariant
    /// Shi-Tomasi minimum-eigenvalue (`λ_min`) corner gate and the spatial autocorrelation
    /// Peak-to-Sidelobe Ratio (`PSR`) uniqueness gate: tracks with aligned spatial correlation,
    /// immutable anchor-template drift clamp, fixed box size, and damped Kalman velocity.
    LandmarkTap = 2,
    /// User tap on a low-texture surface, smooth sky gradient, 1D aperture edge, fence gap, or
    /// periodic repeating pattern: pins at the tapped world ray with pure [`GyroSample`] pinhole
    /// rotational shift compensation, zero visual translation/velocity, and fixed box size.
    SpotTap = 3,
}

impl TapRegime {
    /// `true` while the user owns target selection (`SemanticTap`, `LandmarkTap`, or `SpotTap`).
    #[inline]
    pub const fn is_active(self) -> bool {
        !matches!(self, Self::None)
    }

    /// `true` for non-semantic touch-AF regimes (`LandmarkTap` or `SpotTap`).
    #[inline]
    pub const fn is_non_semantic(self) -> bool {
        matches!(self, Self::LandmarkTap | Self::SpotTap)
    }
}

/// Compact zero-heap quantized appearance + oriented-gradient + depth-continuity template.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppearanceTemplate {
    /// L2-normalized signed-`Q7` (`||e||_2 ≈ 127`) multi-channel re-ID embedding.
    pub embed_q7: [i8; EMBED_DIM],
    /// `4×4` obstacle-excluded spatial YCbCr patch means (`[-128, 127]`).
    pub cell_ycbcr: [[i8; 3]; 16],
    /// `4×4` effective subject confidence per patch (`Q8 0..=255`).
    pub cell_weight_q8: [u8; 16],
    /// 4-bin oriented Sobel gradient histogram (`0°, 90°, 45°, 135°`, normalized `Q8`).
    pub orient_hist_q8: [u8; 4],
    /// Robust interior subject mean YCbCr (`[-128, 127]`).
    pub mean_ycbcr: [i8; 3],
    /// Robust interior mean-absolute-deviation per channel (`[1, 127]`).
    pub mad_ycbcr: [u8; 3],
    /// Interior-vs-exterior depth-continuity separation score (`Q8 0..=255`).
    pub depth_continuity_q8: u8,
    /// `true` once initialized from a verified target observation.
    pub valid: bool,
}

impl AppearanceTemplate {
    pub const EMPTY: Self = Self {
        embed_q7: [0; EMBED_DIM],
        cell_ycbcr: [[0; 3]; 16],
        cell_weight_q8: [0; 16],
        orient_hist_q8: [0; 4],
        mean_ycbcr: [0; 3],
        mad_ycbcr: [16; 3],
        depth_continuity_q8: 0,
        valid: false,
    };

    /// Cosine similarity with `other` in signed `Q15` (`[-32_767, 32_767]`).
    #[inline]
    pub fn cosine_sim_q15(&self, other: &[i8; EMBED_DIM]) -> i16 {
        cosine_similarity_q7_q15(&self.embed_q7, other)
    }

    /// Exponential moving-average update (`alpha_q8` in `0..=256`, new weight) applied ONLY
    /// on unoccluded verified matches — never during [`TrackState::CoastingOccluded`].
    pub fn update_ema(&mut self, obs: &Self, alpha_q8: u16) {
        if !obs.valid {
            return;
        }
        if !self.valid || alpha_q8 >= 256 {
            *self = *obs;
            return;
        }
        if alpha_q8 == 0 {
            return;
        }
        let a = i32::from(alpha_q8);
        let b = 256 - a;
        self.embed_q7 = ema_blend_embed_q7(&self.embed_q7, &obs.embed_q7, alpha_q8);
        for c in 0..16 {
            // Only blend spatial patches that are unoccluded in the new observation.
            let cw = (a * i32::from(obs.cell_weight_q8[c])) >> 8;
            let keep = 256 - cw;
            for ch in 0..3 {
                let v = (keep * i32::from(self.cell_ycbcr[c][ch])
                    + cw * i32::from(obs.cell_ycbcr[c][ch])
                    + 128)
                    >> 8;
                self.cell_ycbcr[c][ch] = v.clamp(-128, 127) as i8;
            }
            let nw = (b * i32::from(self.cell_weight_q8[c])
                + a * i32::from(obs.cell_weight_q8[c])
                + 128)
                >> 8;
            self.cell_weight_q8[c] = nw.clamp(0, 255) as u8;
        }
        for k in 0..4 {
            let v = (b * i32::from(self.orient_hist_q8[k])
                + a * i32::from(obs.orient_hist_q8[k])
                + 128)
                >> 8;
            self.orient_hist_q8[k] = v.clamp(0, 255) as u8;
        }
        for ch in 0..3 {
            let m =
                (b * i32::from(self.mean_ycbcr[ch]) + a * i32::from(obs.mean_ycbcr[ch]) + 128) >> 8;
            self.mean_ycbcr[ch] = m.clamp(-128, 127) as i8;
            let d =
                (b * i32::from(self.mad_ycbcr[ch]) + a * i32::from(obs.mad_ycbcr[ch]) + 128) >> 8;
            self.mad_ycbcr[ch] = d.clamp(4, 127) as u8;
        }
        let dc = (b * i32::from(self.depth_continuity_q8)
            + a * i32::from(obs.depth_continuity_q8)
            + 128)
            >> 8;
        self.depth_continuity_q8 = dc.clamp(0, 255) as u8;
    }
}

/// Exponential moving-average blend of two same-basis L2-normalized `Q7` embeddings with
/// exact integer L2 re-normalization (`alpha_q8` in `0..=256`).
#[inline]
pub(super) fn ema_blend_embed_q7(
    cur: &[i8; EMBED_DIM],
    obs: &[i8; EMBED_DIM],
    alpha_q8: u16,
) -> [i8; EMBED_DIM] {
    if alpha_q8 >= 256 {
        return *obs;
    }
    if alpha_q8 == 0 {
        return *cur;
    }
    let a = i32::from(alpha_q8);
    let b = 256 - a;
    let mut raw = [0i32; EMBED_DIM];
    for (i, slot) in raw.iter_mut().enumerate() {
        *slot = b * i32::from(cur[i]) + a * i32::from(obs[i]);
    }
    l2_normalize_to_q7(&raw)
}

/// Deterministic integer L2-normalization into signed `Q7` (`[-127, 127]`, `||out||_2 ≈ 127`).
#[inline]
pub fn l2_normalize_to_q7(raw: &[i32; EMBED_DIM]) -> [i8; EMBED_DIM] {
    // Pre-scale down if large so `sum(v^2)` stays far below `u128::MAX`.
    let mut max_abs = 0u32;
    for &v in raw {
        let a = v.unsigned_abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0 {
        return [0i8; EMBED_DIM];
    }
    let shift = if max_abs > (1 << 20) {
        (32 - max_abs.leading_zeros()).saturating_sub(20)
    } else {
        0
    };
    let mut sum_sq = 0u64;
    let mut scaled = [0i64; EMBED_DIM];
    for i in 0..EMBED_DIM {
        let s = i64::from(raw[i] >> shift);
        scaled[i] = s;
        sum_sq = sum_sq.saturating_add((s * s) as u64);
    }
    // Compute norm in Q4 (`sqrt(sum_sq * 256)`) for sub-LSB accuracy.
    let norm_q4 = (u128::from(sum_sq) << 8).isqrt() as i64;
    if norm_q4 == 0 {
        return [0i8; EMBED_DIM];
    }
    let mut out = [0i8; EMBED_DIM];
    let half = norm_q4 / 2;
    for i in 0..EMBED_DIM {
        let num = scaled[i] * (127 * 16);
        let q = if num >= 0 {
            (num + half) / norm_q4
        } else {
            (num - half) / norm_q4
        };
        out[i] = q.clamp(-127, 127) as i8;
    }
    out
}

/// Exact integer cosine similarity between two signed-`Q7` vectors in `Q15` (`[-32_767, 32_767]`).
#[inline]
pub fn cosine_similarity_q7_q15(a: &[i8; EMBED_DIM], b: &[i8; EMBED_DIM]) -> i16 {
    let mut dot = 0i64;
    let mut na = 0u64;
    let mut nb = 0u64;
    for i in 0..EMBED_DIM {
        let ai = i64::from(a[i]);
        let bi = i64::from(b[i]);
        dot += ai * bi;
        na += (ai * ai) as u64;
        nb += (bi * bi) as u64;
    }
    if na == 0 || nb == 0 {
        return 0;
    }
    let denom = (u128::from(na) * u128::from(nb)).isqrt() as i64;
    if denom == 0 {
        return 0;
    }
    let num = dot * i64::from(Q15_MAX);
    let half = denom / 2;
    let q = if num >= 0 {
        (num + half) / denom
    } else {
        (num - half) / denom
    };
    q.max(-i64::from(Q15_MAX)).min(i64::from(Q15_MAX)) as i16
}

/// Sampled dual-mask weights at a single normalized sensor point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MaskSample {
    /// Target-pixel soft membership weight (`Q8 0..=255`).
    pub subject_weight: u8,
    /// Foreground obstacle / border-clutter ignore weight (`Q8 0..=255`).
    pub obstacle_ignore: u8,
    /// Combined clean optical readout weight `round(subject * (255 - obstacle) / 255)`.
    pub effective_weight: u8,
}

/// Computes `round(subject * (255 - obstacle) / 255)` in exact integer arithmetic.
#[inline]
pub const fn combine_subject_obstacle_q8(subject_q8: u8, obstacle_q8: u8) -> u8 {
    let pass = 255u32 - (obstacle_q8 as u32);
    (((subject_q8 as u32) * pass + 127) / 255) as u8
}

/// Fine `16×16` dual soft pixel mask over `roi` for mask-filtered phase & contrast AF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubjectMaskGrid {
    /// Normalized `Q16` bounding region tiled uniformly into `16×16` row-major cells.
    pub roi: RectQ16,
    /// Target-subject soft weight (`Q8 0..=255`, row-major `[row * 16 + col]`).
    pub subject_weight: [u8; MASK_CELLS],
    /// Foreground occluder / clutter ignore mask (`Q8 0..=255`, row-major `[row * 16 + col]`):
    /// flags glasses rims, thin periodic bars/fence/branches, high-contrast background border
    /// bleed, and passing occluders.
    pub obstacle_ignore: [u8; MASK_CELLS],
}

impl Default for SubjectMaskGrid {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl SubjectMaskGrid {
    pub const EMPTY: Self = Self {
        roi: RectQ16::EMPTY,
        subject_weight: [0; MASK_CELLS],
        obstacle_ignore: [0; MASK_CELLS],
    };

    #[inline]
    pub const fn cell_index(row: usize, col: usize) -> usize {
        row * MASK_SIDE + col
    }

    #[inline]
    pub fn subject_at(&self, row: usize, col: usize) -> u8 {
        if row < MASK_SIDE && col < MASK_SIDE {
            self.subject_weight[Self::cell_index(row, col)]
        } else {
            0
        }
    }

    #[inline]
    pub fn obstacle_at(&self, row: usize, col: usize) -> u8 {
        if row < MASK_SIDE && col < MASK_SIDE {
            self.obstacle_ignore[Self::cell_index(row, col)]
        } else {
            0
        }
    }

    /// Combined clean optical weight `round(subject * (255 - obstacle) / 255)` at `(row, col)`.
    #[inline]
    pub fn effective_at(&self, row: usize, col: usize) -> u8 {
        combine_subject_obstacle_q8(self.subject_at(row, col), self.obstacle_at(row, col))
    }

    /// Returns all `256` combined clean optical weights (`Q8 0..=255`).
    pub fn effective_weights(&self) -> [u8; MASK_CELLS] {
        let mut out = [0u8; MASK_CELLS];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = combine_subject_obstacle_q8(self.subject_weight[i], self.obstacle_ignore[i]);
        }
        out
    }

    /// Normalized `Q16` rectangle covered by cell `(row, col)`.
    #[inline]
    pub fn cell_rect(&self, row: usize, col: usize) -> RectQ16 {
        if !self.roi.is_valid() || row >= MASK_SIDE || col >= MASK_SIDE {
            return RectQ16::EMPTY;
        }
        let w = u32::from(self.roi.width_q16());
        let h = u32::from(self.roi.height_q16());
        let x0 = u32::from(self.roi.x0_q16) + (w * (col as u32)) / (MASK_SIDE as u32);
        let x1 = u32::from(self.roi.x0_q16) + (w * ((col + 1) as u32)) / (MASK_SIDE as u32);
        let y0 = u32::from(self.roi.y0_q16) + (h * (row as u32)) / (MASK_SIDE as u32);
        let y1 = u32::from(self.roi.y0_q16) + (h * ((row + 1) as u32)) / (MASK_SIDE as u32);
        RectQ16 {
            x0_q16: x0.min(Q16_ONE) as u16,
            y0_q16: y0.min(Q16_ONE) as u16,
            x1_q16: x1.min(Q16_ONE) as u16,
            y1_q16: y1.min(Q16_ONE) as u16,
        }
    }

    /// Mean `subject_weight` across all `256` cells (`Q8 0..=255`).
    #[inline]
    pub fn mean_subject_q8(&self) -> u8 {
        let s: u32 = self.subject_weight.iter().map(|&v| u32::from(v)).sum();
        ((s + (MASK_CELLS as u32) / 2) / (MASK_CELLS as u32)) as u8
    }

    /// Mean `obstacle_ignore` across all `256` cells (`Q8 0..=255`).
    #[inline]
    pub fn mean_obstacle_q8(&self) -> u8 {
        let s: u32 = self.obstacle_ignore.iter().map(|&v| u32::from(v)).sum();
        ((s + (MASK_CELLS as u32) / 2) / (MASK_CELLS as u32)) as u8
    }

    /// Mean combined clean optical weight across all `256` cells (`Q8 0..=255`).
    #[inline]
    pub fn mean_effective_q8(&self) -> u8 {
        let mut s = 0u32;
        for i in 0..MASK_CELLS {
            s += u32::from(combine_subject_obstacle_q8(
                self.subject_weight[i],
                self.obstacle_ignore[i],
            ));
        }
        ((s + (MASK_CELLS as u32) / 2) / (MASK_CELLS as u32)) as u8
    }

    /// Fine-pixel mask lookup at any normalized sensor coordinate `p` (for raw phase-strip
    /// or per-pixel contrast gating; returns zero subject weight outside `roi`).
    #[inline]
    pub fn sample_q16(&self, p: PointQ16) -> MaskSample {
        if !self.roi.contains_point(p) {
            return MaskSample::default();
        }
        let w = u32::from(self.roi.width_q16()).max(1);
        let h = u32::from(self.roi.height_q16()).max(1);
        let rx = u32::from(p.x_q16 - self.roi.x0_q16);
        let ry = u32::from(p.y_q16 - self.roi.y0_q16);
        let col = (((rx * (MASK_SIDE as u32)) / w) as usize).min(MASK_SIDE - 1);
        let row = (((ry * (MASK_SIDE as u32)) / h) as usize).min(MASK_SIDE - 1);
        let idx = Self::cell_index(row, col);
        let sw = self.subject_weight[idx];
        let oi = self.obstacle_ignore[idx];
        MaskSample {
            subject_weight: sw,
            obstacle_ignore: oi,
            effective_weight: combine_subject_obstacle_q8(sw, oi),
        }
    }

    /// Exact area-weighted projection of this `16×16` ROI mask onto an arbitrary `rows × cols`
    /// (`1..=16 × 1..=16`) camera ISP hardware sub-tile grid covering `grid_rect`.
    ///
    /// - `subject_weight[t]`: mean target soft weight over the entire tile `t` (attenuated by
    ///   fractional ROI coverage so background outside `roi` contributes `0`).
    /// - `obstacle_ignore[t]`: overlap-weighted foreground obstacle mask over `roi ∩ tile_t`
    ///   (`0` if `tile_t` does not intersect `roi`).
    /// - `effective_weight[t]`: mean obstacle-rejected target weight over the entire tile `t`,
    ///   guaranteed `<= subject_weight[t]` and `<= combine(subject, obstacle)` on uniform tiles.
    /// - `coverage_q8[t]`: fraction of `tile_t` overlapped by `roi` (`Q8 0..=255`).
    pub fn project_to_tiles(
        &self,
        grid_rect: RectQ16,
        rows: usize,
        cols: usize,
        out: &mut TileMaskProjection,
    ) -> Result<(), TrackerError> {
        if rows == 0 || cols == 0 || rows > MAX_TILE_SIDE || cols > MAX_TILE_SIDE {
            return Err(TrackerError::InvalidTileGrid { rows, cols });
        }
        if !grid_rect.is_valid() {
            return Err(TrackerError::InvalidRect("tile grid_rect is empty"));
        }
        *out = TileMaskProjection {
            grid_rect,
            rows: rows as u8,
            cols: cols as u8,
            subject_weight: [0; MAX_TILE_CELLS],
            obstacle_ignore: [0; MAX_TILE_CELLS],
            effective_weight: [0; MAX_TILE_CELLS],
            coverage_q8: [0; MAX_TILE_CELLS],
        };
        if !self.roi.is_valid() || self.roi.intersect(grid_rect).is_none() {
            return Ok(());
        }

        // Work in exact scaled `Q20` (`Q16 << 4`) so even 1-unit Q16 ROIs subdivide cleanly
        // into 16 non-empty cells with zero rounding loss and exact area conservation.
        let gx0 = u64::from(grid_rect.x0_q16) << 4;
        let gy0 = u64::from(grid_rect.y0_q16) << 4;
        let gw = u64::from(grid_rect.width_q16()) << 4;
        let gh = u64::from(grid_rect.height_q16()) << 4;

        let rx0 = u64::from(self.roi.x0_q16) << 4;
        let ry0 = u64::from(self.roi.y0_q16) << 4;
        let rw = u64::from(self.roi.width_q16()) << 4;
        let rh = u64::from(self.roi.height_q16()) << 4;

        let mut cell_x = [(0u64, 0u64); MASK_SIDE];
        let mut cell_y = [(0u64, 0u64); MASK_SIDE];
        for i in 0..MASK_SIDE {
            cell_x[i] = (
                rx0 + (rw * (i as u64)) / (MASK_SIDE as u64),
                rx0 + (rw * ((i + 1) as u64)) / (MASK_SIDE as u64),
            );
            cell_y[i] = (
                ry0 + (rh * (i as u64)) / (MASK_SIDE as u64),
                ry0 + (rh * ((i + 1) as u64)) / (MASK_SIDE as u64),
            );
        }

        let r_u64 = rows as u64;
        let c_u64 = cols as u64;
        for tr in 0..rows {
            let ty0 = gy0 + (gh * (tr as u64)) / r_u64;
            let ty1 = gy0 + (gh * ((tr + 1) as u64)) / r_u64;
            if ty1 <= ty0 || ty1 <= ry0 || ty0 >= ry0 + rh {
                continue;
            }
            let th = ty1 - ty0;
            for tc in 0..cols {
                let tx0 = gx0 + (gw * (tc as u64)) / c_u64;
                let tx1 = gx0 + (gw * ((tc + 1) as u64)) / c_u64;
                if tx1 <= tx0 || tx1 <= rx0 || tx0 >= rx0 + rw {
                    continue;
                }
                let tile_area = u128::from(th) * u128::from(tx1 - tx0);
                let mut ov_area = 0u128;
                let mut sum_subj = 0u128;
                let mut sum_obs = 0u128;
                let mut sum_eff = 0u128;

                for (mr, &(cy0, cy1)) in cell_y.iter().enumerate() {
                    let oy0 = ty0.max(cy0);
                    let oy1 = ty1.min(cy1);
                    if oy1 <= oy0 {
                        continue;
                    }
                    let dy = u128::from(oy1 - oy0);
                    let row_base = mr * MASK_SIDE;
                    for (mc, &(cx0, cx1)) in cell_x.iter().enumerate() {
                        let ox0 = tx0.max(cx0);
                        let ox1 = tx1.min(cx1);
                        if ox1 <= ox0 {
                            continue;
                        }
                        let a = dy * u128::from(ox1 - ox0);
                        let sw = self.subject_weight[row_base + mc];
                        let oi = self.obstacle_ignore[row_base + mc];
                        let ew = combine_subject_obstacle_q8(sw, oi);
                        ov_area += a;
                        sum_subj += a * u128::from(sw);
                        sum_obs += a * u128::from(oi);
                        sum_eff += a * u128::from(ew);
                    }
                }

                if ov_area > 0 && tile_area > 0 {
                    let idx = tr * cols + tc;
                    let sw_t = ((sum_subj + tile_area / 2) / tile_area).min(255) as u8;
                    let oi_t = ((sum_obs + ov_area / 2) / ov_area).min(255) as u8;
                    let ew_t = ((sum_eff + tile_area / 2) / tile_area)
                        .min(u128::from(sw_t))
                        .min(255) as u8;
                    let cov_t = ((ov_area * 255 + tile_area / 2) / tile_area).min(255) as u8;
                    out.subject_weight[idx] = sw_t;
                    out.obstacle_ignore[idx] = oi_t;
                    out.effective_weight[idx] = ew_t;
                    out.coverage_q8[idx] = cov_t;
                }
            }
        }
        Ok(())
    }

    /// Convenience projection onto a full-sensor `rows × cols` ISP tile grid.
    #[inline]
    pub fn project_to_full_frame_tiles(
        &self,
        rows: usize,
        cols: usize,
        out: &mut TileMaskProjection,
    ) -> Result<(), TrackerError> {
        self.project_to_tiles(RectQ16::FULL, rows, cols, out)
    }

    /// Convenience projection onto a local `rows × cols` sub-tile grid matching `self.roi`
    /// (e.g. `3×3` or `7×7` AF subwindow weights).
    #[inline]
    pub fn project_to_roi_tiles(
        &self,
        rows: usize,
        cols: usize,
        out: &mut TileMaskProjection,
    ) -> Result<(), TrackerError> {
        if !self.roi.is_valid() {
            if rows == 0 || cols == 0 || rows > MAX_TILE_SIDE || cols > MAX_TILE_SIDE {
                return Err(TrackerError::InvalidTileGrid { rows, cols });
            }
            *out = TileMaskProjection::empty(rows as u8, cols as u8);
            return Ok(());
        }
        self.project_to_tiles(self.roi, rows, cols, out)
    }
}

/// Area-weighted projection of [`SubjectMaskGrid`] onto an `R×C <= 16×16` hardware ISP tile grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileMaskProjection {
    pub grid_rect: RectQ16,
    pub rows: u8,
    pub cols: u8,
    pub subject_weight: [u8; MAX_TILE_CELLS],
    pub obstacle_ignore: [u8; MAX_TILE_CELLS],
    pub effective_weight: [u8; MAX_TILE_CELLS],
    pub coverage_q8: [u8; MAX_TILE_CELLS],
}

impl Default for TileMaskProjection {
    fn default() -> Self {
        Self::empty(0, 0)
    }
}

impl TileMaskProjection {
    pub const fn empty(rows: u8, cols: u8) -> Self {
        Self {
            grid_rect: RectQ16::EMPTY,
            rows,
            cols,
            subject_weight: [0; MAX_TILE_CELLS],
            obstacle_ignore: [0; MAX_TILE_CELLS],
            effective_weight: [0; MAX_TILE_CELLS],
            coverage_q8: [0; MAX_TILE_CELLS],
        }
    }

    #[inline]
    pub const fn len(&self) -> usize {
        (self.rows as usize) * (self.cols as usize)
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn subject_slice(&self) -> &[u8] {
        &self.subject_weight[..self.len()]
    }

    #[inline]
    pub fn obstacle_slice(&self) -> &[u8] {
        &self.obstacle_ignore[..self.len()]
    }

    #[inline]
    pub fn effective_slice(&self) -> &[u8] {
        &self.effective_weight[..self.len()]
    }

    #[inline]
    pub fn coverage_slice(&self) -> &[u8] {
        &self.coverage_q8[..self.len()]
    }

    #[inline]
    pub fn at(&self, row: usize, col: usize) -> MaskSample {
        let r = self.rows as usize;
        let c = self.cols as usize;
        if row < r && col < c {
            let i = row * c + col;
            MaskSample {
                subject_weight: self.subject_weight[i],
                obstacle_ignore: self.obstacle_ignore[i],
                effective_weight: self.effective_weight[i],
            }
        } else {
            MaskSample::default()
        }
    }
}

/// Physical affinity mechanism connecting an outer-zone focus target to an inner-PDAF anchor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
#[derive(Default)]
pub enum CrossZoneKind {
    /// Direct overlap of the primary target's own obstacle-rejected [`SubjectMaskGrid`].
    #[default]
    SameMaskOverlap = 0,
    /// Same tracked person's verified torso/shoulder extending inside `pdaf_coverage_rect`.
    SameBodyTorso = 1,
    /// Boundary-free contiguous surface/plane bridging the target into `pdaf_coverage_rect`.
    ContiguousSurface = 2,
}

/// One candidate inner-phase sub-tile inside `pdaf_coverage_rect` belonging to the tracked subject.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CrossZoneAnchor {
    /// Sub-tile bounds, guaranteed strictly inside `pdaf_coverage_rect`.
    pub rect: RectQ16,
    /// Sub-tile center inside `pdaf_coverage_rect`.
    pub center: PointQ16,
    /// Row index on `(optics.pdaf_grid_rows × optics.pdaf_grid_cols)`.
    pub tile_row: u8,
    /// Column index on `(optics.pdaf_grid_rows × optics.pdaf_grid_cols)`.
    pub tile_col: u8,
    /// Affinity link mechanism.
    pub kind: CrossZoneKind,
    /// Calibrated probability that this inner tile lies on the same subject/plane (`Q16 0..=65_535`).
    pub same_object_conf_q16: u16,
    /// Exact pinhole angular separation between target anchor and this inner tile (`mrad`).
    pub angular_offset_mrad: u16,
    /// Cosine of angular separation `cos(Δθ)` in `Q15` (`32_768 == 1.0`).
    pub expected_tilt_cos_q15: u16,
    /// Expected axial focus-plane ratio `cos(θ_target) / cos(θ_anchor)` in `Q15` (`32_768 == 1.0`).
    pub expected_depth_ratio_q15: u16,
}

impl CrossZoneAnchor {
    /// Calibrated same-object confidence in `[0.0, 1.0]`.
    #[inline]
    pub fn same_object_conf(&self) -> f32 {
        q16_to_f32(self.same_object_conf_q16)
    }

    /// Angular offset between primary focus anchor and this inner tile in radians.
    #[inline]
    pub fn angular_offset_rad(&self) -> f32 {
        f32::from(self.angular_offset_mrad) * 1e-3
    }

    /// Cosine of angular offset `cos(Δθ)` in `(0.0, 1.0]`.
    #[inline]
    pub fn expected_tilt_cos(&self) -> f32 {
        f32::from(self.expected_tilt_cos_q15) / f32::from(Q15_UNIT)
    }

    /// Signed fractional axial tilt offset `(cos(θ_target)/cos(θ_anchor) - 1.0)` for a
    /// constant-range subject/surface.
    #[inline]
    pub fn expected_tilt_offset(&self) -> f32 {
        (f32::from(self.expected_depth_ratio_q15) - f32::from(Q15_UNIT)) / f32::from(Q15_UNIT)
    }
}

/// Up to `K = 4` highest-affinity inner-phase anchors when primary target lies outside PDAF coverage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CrossZoneLink {
    pub anchors: [CrossZoneAnchor; MAX_CROSS_ZONE_ANCHORS],
    pub count: u8,
}

impl CrossZoneLink {
    pub const EMPTY: Self = Self {
        anchors: [CrossZoneAnchor {
            rect: RectQ16::EMPTY,
            center: PointQ16 { x_q16: 0, y_q16: 0 },
            tile_row: 0,
            tile_col: 0,
            kind: CrossZoneKind::SameMaskOverlap,
            same_object_conf_q16: 0,
            angular_offset_mrad: 0,
            expected_tilt_cos_q15: Q15_UNIT,
            expected_depth_ratio_q15: Q15_UNIT,
        }; MAX_CROSS_ZONE_ANCHORS],
        count: 0,
    };

    #[inline]
    pub const fn len(&self) -> usize {
        self.count as usize
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[CrossZoneAnchor] {
        let n = (self.count as usize).min(MAX_CROSS_ZONE_ANCHORS);
        &self.anchors[..n]
    }

    #[inline]
    pub fn best(&self) -> Option<&CrossZoneAnchor> {
        self.as_slice().first()
    }
}

/// Explicit multi-frame sticky tracker & occlusion lifecycle state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TrackState {
    /// No active target; scanning for `Eye -> Face -> Head -> Person` (or awaiting tap).
    Searching = 0,
    /// Actively tracking a verified subject with persistent non-zero `track_id`.
    Locked = 1,
    /// Target temporarily blocked by an occluder or brief dropout (`<= max_coast_ms`);
    /// `track_id` and `AppearanceTemplate` are strictly frozen while coasting via Kalman+gyro.
    CoastingOccluded = 2,
    /// Actively tracking the same `track_id` across camera focus-and-reframe (including into
    /// phase-blind outer zones) with gyro-consistent 2D shift and calibrated `reframe_cosine`.
    Reframed = 3,
    /// Previous target timed out past `max_coast_ms` or was flushed by a fast whip-pan.
    Lost = 4,
}

impl TrackState {
    /// `true` while an active `track_id` is held (`Locked`, `CoastingOccluded`, or `Reframed`).
    #[inline]
    pub const fn has_active_track(self) -> bool {
        matches!(self, Self::Locked | Self::CoastingOccluded | Self::Reframed)
    }
}

/// Biometric or phase-anchored scale cue powering [`SizeDistancePrior`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SizeAnchorSource {
    /// Disabled (no active target or unknown-scale unanchored generic tap object).
    None = 0,
    /// Inter-pupillary distance (~63 mm) across a frontal left/right eye pair.
    InterPupillary = 1,
    /// Single eye-socket width (~28 mm) when only one eye is visible.
    EyeWidth = 2,
    /// Anthropometric face height/breadth (~185 mm / ~140 mm).
    FaceSize = 3,
    /// Anthropometric full head height/breadth (~225 mm / ~155 mm).
    HeadSize = 4,
    /// Anthropometric standing body height / shoulder-torso breadth (~1680 mm / ~430 mm).
    PersonTorso = 5,
    /// Generic tap object previously anchored by an optical phase measurement on the same `track_id`.
    PhaseAnchoredTap = 6,
}

/// Camera-agnostic pinhole apparent-size coarse distance backup with heavy-tailed uncertainty.
///
/// Explicitly marked as a coarse backup (`is_coarse_backup == true` whenever active): prevents
/// catastrophic macro-to-street or dim-light blind sweeps and disambiguates split phase peaks,
/// while carrying wide `sigma_um` / `log_sigma_q12` so direct optical phase/contrast always wins
/// whenever informative. Disabled (`confidence_q16 == 0`) on unanchored generic tap targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SizeDistancePrior {
    /// Estimated object distance from lens entrance pupil in micrometers (`0` when disabled).
    pub z_est_um: u64,
    /// Heavy-tailed 1-sigma radial distance uncertainty in micrometers (`0` when disabled).
    pub sigma_um: u64,
    /// Heavy-tailed log-distance uncertainty `sigma_ln_z` in `Q12` (`4096 == 1.0`).
    pub log_sigma_q12: u16,
    /// Calibrated coarse-backup confidence in `Q16` (`0..=65_535`; `0` when disabled).
    pub confidence_q16: u16,
    /// Physical scale source used for this estimate.
    pub source: SizeAnchorSource,
    /// `true` when the subject box touches a sensor border or exhibits turned/profile foreshortening.
    pub is_partial_or_turned: bool,
    /// Always `true` when active (`source != None`): downstream fusion must never lock on size alone.
    pub is_coarse_backup: bool,
}

impl Default for SizeDistancePrior {
    fn default() -> Self {
        Self::NONE
    }
}

impl SizeDistancePrior {
    pub const NONE: Self = Self {
        z_est_um: 0,
        sigma_um: 0,
        log_sigma_q12: 0,
        confidence_q16: 0,
        source: SizeAnchorSource::None,
        is_partial_or_turned: false,
        is_coarse_backup: false,
    };

    #[inline]
    pub const fn is_active(&self) -> bool {
        !matches!(self.source, SizeAnchorSource::None)
            && self.confidence_q16 > 0
            && self.z_est_um > 0
    }

    /// Confidence in `[0.0, 1.0]`.
    #[inline]
    pub fn confidence(&self) -> f32 {
        q16_to_f32(self.confidence_q16)
    }

    /// Heavy-tailed log-distance scale `sigma_ln_z` (dimensionless).
    #[inline]
    pub fn log_sigma(&self) -> f32 {
        f32::from(self.log_sigma_q12) / 4_096.0
    }

    /// Converts `(z_est_um, sigma_um)` into Newtonian thin-lens image-plane shift beyond infinity
    /// `(dz_um, sigma_dz_um)` with `dz = f^2 / max(z - f, f * 0.05)` (strictly finite & panic-free).
    pub fn newtonian_image_shift_um(&self, focal_length_mm: f64) -> Option<(f64, f64)> {
        if !self.is_active() || !focal_length_mm.is_finite() || focal_length_mm <= 0.0 {
            return None;
        }
        let f_um = (focal_length_mm * 1_000.0).clamp(500.0, 2_000_000.0);
        let z = self.z_est_um as f64;
        let denom = (z - f_um).max(f_um * 0.05);
        let dz = (f_um * f_um) / denom;
        let sig_z = self.sigma_um as f64;
        // Propagate heavy-tailed far/near asymmetric spread conservatively via near side.
        let denom_near = ((z - sig_z * 0.5).max(f_um * 1.05) - f_um).max(f_um * 0.05);
        let dz_near = (f_um * f_um) / denom_near;
        let linear_sig = dz * (sig_z / denom);
        let sig_dz = linear_sig.max((dz_near - dz).abs()).min(1.0e7);
        if dz.is_finite() && sig_dz.is_finite() {
            Some((dz, sig_dz))
        } else {
            None
        }
    }
}

/// Per-step compute cycle, latency, SRAM, and active-energy telemetry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackerCost {
    /// Conservative integer CPU cycles executed on the target core.
    pub cycles_est: u64,
    /// Active INT8 multiply-accumulate operations (`0` on classical/gyro-only steps).
    pub active_macs: u64,
    /// Resident tracker + backend SRAM footprint in bytes.
    pub sram_bytes: u32,
    /// Estimated wall-clock latency in milliseconds (`cycles_est / (core_mhz * 1000)`).
    pub latency_ms: f32,
    /// Estimated active compute energy in microjoules (`active_power_mw * latency_ms`).
    pub energy_uj: f32,
}

/// Exact pure-integer IEEE-754 binary32 round-to-nearest-even `num / den` for `num < 2^96, den: u64`,
/// returned as raw `u32` bits so even hard-float ARMv7 (`eabihf`) at `-Oz` passes the result in `r0`
/// rather than `s0` (0 VFP/NEON opcodes, 0 ULP, no double rounding across every architecture).
#[inline]
const fn ratio_u96_u64_to_f32_bits(num: u128, den: u64) -> u32 {
    if num == 0 || den == 0 {
        return 0;
    }
    let mut n = num;
    let mut d = den as u128;
    // `0 <= bn <= 95`, `0 <= bd <= 63` -> `-63 <= e <= 95`.
    let bn = 127 - (n.leading_zeros() as i32);
    let bd = 127 - (d.leading_zeros() as i32);
    let mut e = bn - bd;
    let cmp_ok = if e >= 0 {
        // `bd + e = bn <= 95 < 128`.
        n >= (d << (e as u32))
    } else {
        // `bn + (-e) = bd <= 63 < 128`.
        (n << ((-e) as u32)) >= d
    };
    if !cmp_ok {
        e -= 1;
    }
    // Normal exponent range (`e >= -64 > -126`, `e <= 95 < 127`).
    let s = 23 - e;
    if s >= 0 {
        // `bn + s <= bn + 24 + bd - bn = 24 + bd <= 87 < 128`.
        n <<= s as u32;
    } else {
        // `bd + (-s) <= bd + bn - bd - 23 = bn - 23 <= 72 < 128`.
        d <<= (-s) as u32;
    }
    let mut q = n / d;
    let r = n % d;
    // `2 * r < 2 * d < 2^89 < 2^128`.
    let twice_r = r << 1;
    if twice_r > d || (twice_r == d && (q & 1) != 0) {
        q += 1;
    }
    if q >= (1 << 24) {
        q >>= 1;
        e += 1;
    }
    let biased = (e + 127) as u32;
    (biased << 23) | ((q as u32) & 0x007f_ffff)
}

impl TrackerCost {
    pub const ZERO: Self = Self {
        cycles_est: 0,
        active_macs: 0,
        sram_bytes: 0,
        latency_ms: 0.0,
        energy_uj: 0.0,
    };

    /// Computes exact deterministic latency (`ms`) and active energy (`µJ`) at `(core_mhz, power_mw)`
    /// via exact pure-integer IEEE-754 binary32 rounding (0 VFP opcodes on ARMv7, 0 ULP).
    #[inline(always)]
    pub const fn from_cycles(
        cycles_est: u64,
        active_macs: u64,
        sram_bytes: u32,
        core_mhz: u32,
        power_mw: u32,
    ) -> Self {
        let mhz = if core_mhz == 0 { 1 } else { core_mhz };
        let cyc_per_ms = (mhz as u64).saturating_mul(1_000);
        let latency_bits = ratio_u96_u64_to_f32_bits(cycles_est as u128, cyc_per_ms);
        // `cycles_est * power_mw < 2^96` (1 mW * 1 ms = 1 µJ).
        let energy_bits =
            ratio_u96_u64_to_f32_bits((cycles_est as u128) * (power_mw as u128), cyc_per_ms);
        Self {
            cycles_est,
            active_macs,
            sram_bytes,
            latency_ms: f32::from_bits(latency_bits),
            energy_uj: f32::from_bits(energy_bits),
        }
    }
}

/// Camera-agnostic Stage-2 tracker runtime configuration (validated at [`super::SubjectTracker::new`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrackerConfig {
    /// Target full detection + mask extraction period in microseconds (`80_000 µs` = `12.5 Hz`,
    /// inside `10–15 Hz`; set `0` to run detection every frame).
    pub detect_interval_us: u32,
    /// When `true`, skips full detection between `detect_interval_us` ticks and runs `< 0.05 ms`
    /// gyro+Kalman propagation at `60–120 Hz` (immediately waking on initial lock/tap/events).
    pub event_gated_skip: bool,
    /// Maximum duration in milliseconds to hold `CoastingOccluded` before transitioning to `Lost`.
    pub max_coast_ms: u32,
    /// Sticky eye-switch hysteresis margin in `Q16` (`7_864 ≈ 0.12`): opposite eye on the same face
    /// must exceed locked eye priority by this margin to trigger a switch.
    pub eye_switch_hyst_q16: u16,
    /// Consecutive detection ticks opposite eye must beat hysteresis before switching (`>= 1`).
    pub eye_switch_hold_ticks: u8,
    /// Minimum Q7 appearance cosine similarity (`Q15`) to accept a normal match without occlusion.
    pub occlusion_sim_thr_q15: i16,
    /// Minimum Q7 appearance cosine similarity (`Q15`) to re-acquire the frozen `track_id` after occlusion.
    pub reacquire_sim_thr_q15: i16,
    /// Core ROI occluded-cell fraction (`Q8 0..=255`) triggering `CoastingOccluded`.
    pub occlusion_cell_frac_q8: u8,
    /// Appearance template EMA learning rate (`Q8 0..=256`, active only in unoccluded `Locked`/`Reframed`).
    pub template_ema_q8: u16,
    /// Fast whip-pan angular speed threshold in `µrad/s` (`2_400_000 = 2.4 rad/s ≈ 137°/s`).
    pub whip_pan_speed_urad_s: u64,
    /// Single-step or rapid burst angular sweep flushing stale tracks in `µrad` (`780_000 ≈ 45°`).
    pub whip_pan_sweep_urad: u64,
    /// Minimum gyro-explained anchor displacement from initial lock (`Q16`) to enter `Reframed`.
    pub reframe_shift_thr_q16: u16,
    /// Minimum calibrated `same_object_conf_q16` required to emit a [`CrossZoneAnchor`].
    pub min_cross_zone_conf_q16: u16,
    /// Target CPU core clock in MHz for [`TrackerCost`] billing (`800` MHz default).
    pub core_mhz: u32,
    /// Active CPU core power draw in milliwatts for [`TrackerCost`] billing (`350` mW default).
    pub active_power_mw: u32,
    /// ISA cycle-scaling factor in permille relative to Cortex-A7 NEON (`1000` = `1.0×`).
    pub isa_cycle_permille: u16,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl TrackerConfig {
    /// Balanced `12.5 Hz` detect + `60–120 Hz` `< 0.05 ms` gyro-propagated Stage-2 defaults.
    pub const DEFAULT: Self = Self {
        detect_interval_us: 80_000,
        event_gated_skip: true,
        max_coast_ms: 500,
        eye_switch_hyst_q16: 7_864,
        eye_switch_hold_ticks: 3,
        occlusion_sim_thr_q15: 13_500,
        reacquire_sim_thr_q15: 17_500,
        occlusion_cell_frac_q8: 112,
        template_ema_q8: 36,
        whip_pan_speed_urad_s: 2_400_000,
        whip_pan_sweep_urad: 780_000,
        reframe_shift_thr_q16: 5_898,
        min_cross_zone_conf_q16: 19_660,
        core_mhz: 800,
        active_power_mw: 350,
        isa_cycle_permille: 1_000,
    };

    /// Adapts compute/energy billing fields (`core_mhz`, `active_power_mw`, `isa_cycle_permille`)
    /// from any camera's [`ComputeEnvelope`].
    pub fn with_compute_envelope(mut self, env: &ComputeEnvelope) -> Result<Self, TrackerError> {
        if env.clock_mhz == 0 {
            return Err(TrackerError::InvalidConfig(
                "ComputeEnvelope.clock_mhz == 0",
            ));
        }
        if !env.active_power_mw.is_finite() || env.active_power_mw < 0.0 {
            return Err(TrackerError::InvalidConfig(
                "ComputeEnvelope.active_power_mw must be finite >= 0",
            ));
        }
        self.core_mhz = env.clock_mhz;
        self.active_power_mw = (env.active_power_mw + 0.5).min(100_000.0) as u32;
        self.isa_cycle_permille = match env.isa {
            ComputeIsa::Scalar32 => 2_500,
            ComputeIsa::Armv7Neon | ComputeIsa::RiscvVector => 1_000,
            ComputeIsa::Arm64Neon => 750,
            ComputeIsa::Arm64DotProd | ComputeIsa::X86Simd => 500,
        };
        Ok(self)
    }

    /// Validates all configuration bounds at tracker creation time.
    pub const fn validate(&self) -> Result<(), TrackerError> {
        if self.max_coast_ms > 60_000 {
            return Err(TrackerError::InvalidConfig(
                "max_coast_ms exceeds 60_000 ms",
            ));
        }
        if self.eye_switch_hold_ticks == 0 {
            return Err(TrackerError::InvalidConfig(
                "eye_switch_hold_ticks must be >= 1",
            ));
        }
        if self.template_ema_q8 > 256 {
            return Err(TrackerError::InvalidConfig(
                "template_ema_q8 must be <= 256",
            ));
        }
        if self.reacquire_sim_thr_q15 < self.occlusion_sim_thr_q15 {
            return Err(TrackerError::InvalidConfig(
                "reacquire_sim_thr_q15 must be >= occlusion_sim_thr_q15",
            ));
        }
        if self.whip_pan_speed_urad_s == 0 || self.whip_pan_sweep_urad == 0 {
            return Err(TrackerError::InvalidConfig(
                "whip_pan thresholds must be > 0",
            ));
        }
        if self.core_mhz == 0 || self.core_mhz > 100_000 {
            return Err(TrackerError::InvalidConfig(
                "core_mhz must be in 1..=100_000",
            ));
        }
        if self.isa_cycle_permille == 0 || self.isa_cycle_permille > 10_000 {
            return Err(TrackerError::InvalidConfig(
                "isa_cycle_permille must be in 1..=10_000",
            ));
        }
        Ok(())
    }
}

/// Complete per-frame Stage-2 output packet delivered to the `af/core` optical focus loop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackerOutput {
    /// Explicit tracker lifecycle state.
    pub state: TrackState,
    /// Persistent monotonic target identifier (`0` when `Searching`/`Lost`; invariant across
    /// `Locked <-> CoastingOccluded <-> Reframed` on the same subject).
    pub track_id: u32,
    /// Active target class (`None` when `Searching`/`Lost`).
    pub target_kind: Option<TargetKind>,
    /// Active touch/box-AF regime (`TapRegime::None` in automatic acquisition mode; preserved
    /// across `CoastingOccluded`, `Lost`, and `whip_pan_reset` until explicit `clear_tap()`).
    pub tap_regime: TapRegime,
    /// Tracked subject bounding box in normalized `Q16`.
    pub target_box: RectQ16,
    /// Exact priority focus-anchor point in normalized `Q16`.
    pub anchor: PointQ16,
    /// Optional associated full/upper-body bounding box in normalized `Q16`.
    pub person_box: Option<RectQ16>,
    /// Estimated subject world-motion 2D velocity in `Q16` units per second (gyro ego-motion removed).
    pub velocity_q16_per_s: [i32; 2],
    /// Track confidence in `Q16` (`0..=65_535`).
    pub confidence_q16: u16,
    /// Appearance cosine similarity (`Q15`) against the locked subject template.
    pub appearance_sim_q15: i16,
    /// Dual `16×16` fine ROI `subject_weight` + `obstacle_ignore` mask grid.
    pub mask: SubjectMaskGrid,
    /// Up to `K = 4` inner-phase anchors when primary target lies outside `pdaf_coverage_rect`.
    pub cross_zone: CrossZoneLink,
    /// Pinhole apparent-size coarse distance backup + heavy-tailed uncertainty.
    pub size_prior: SizeDistancePrior,
    /// Cosine of reframe angle `cos(Δθ)` relative to initial lock / last inner-PDAF ray (`Q15`, `32768 == 1.0`).
    pub reframe_cosine_q15: u16,
    /// Expected axial focus-plane ratio `cos(θ_cur) / cos(θ_ref)` in `Q15` (`32768 == 1.0`).
    pub reframe_depth_ratio_q15: u16,
    /// `true` iff `anchor` currently falls inside `optics.pdaf_coverage_rect`.
    pub in_pdaf_zone: bool,
    /// Frames elapsed since the tracked subject's anchor was last inside `pdaf_coverage_rect`.
    pub frames_since_inner_pdaf: u32,
    /// Accumulated occlusion coast duration in milliseconds (`0` unless `CoastingOccluded`).
    pub occluded_ms: u32,
    /// `true` on the frame a fast whip-pan flushed the active track.
    pub whip_pan_reset: bool,
    /// `true` when full detection + mask extraction executed; `false` on fast gyro-propagated steps.
    pub ran_detection: bool,
    /// Cycle, latency (`ms`), SRAM, and active-energy (`µJ`) telemetry for this frame.
    pub cost: TrackerCost,
}

impl TrackerOutput {
    /// Cosine of reframe angle `cos(Δθ)` in `(0.0, 1.0]`.
    #[inline]
    pub fn reframe_cosine(&self) -> f32 {
        f32::from(self.reframe_cosine_q15) / f32::from(Q15_UNIT)
    }

    /// Axial focus-plane ratio `cos(θ_cur) / cos(θ_ref)` for rectilinear focus-and-reframe compensation.
    #[inline]
    pub fn reframe_depth_ratio(&self) -> f32 {
        f32::from(self.reframe_depth_ratio_q15) / f32::from(Q15_UNIT)
    }

    /// Track confidence in `[0.0, 1.0]`.
    #[inline]
    pub fn confidence(&self) -> f32 {
        q16_to_f32(self.confidence_q16)
    }

    /// Converts an active, unoccluded track into a `gr_af_core::SubjectHint` for seamless
    /// backwards-compatible interop with existing `af/core` controllers.
    pub fn to_subject_hint(&self, active_roi: RectQ16) -> Option<SubjectHint> {
        if !matches!(self.state, TrackState::Locked | TrackState::Reframed)
            || !self.target_box.is_valid()
            || !active_roi.is_valid()
        {
            return None;
        }
        let kind = match self.target_kind? {
            TargetKind::Eye(_) | TargetKind::Face | TargetKind::Head => SubjectKind::Head,
            TargetKind::Person | TargetKind::GenericTap => SubjectKind::Person,
        };
        let conf = f64::from(self.confidence_q16) / f64::from(Q16_ONE);
        if conf < SubjectHint::MIN_CONFIDENCE {
            return None;
        }
        Some(SubjectHint {
            kind,
            bbox_norm: self.target_box.to_norm_f64(),
            anchor_norm: self.anchor.to_norm_f64(),
            confidence: conf,
            roi_bbox_norm: active_roi.to_norm_f64(),
        })
    }
}
