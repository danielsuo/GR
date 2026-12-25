//! Deterministic, integer-only `#![no_std]` preprocessing for `PersonHead-Nano`.
//!
//! Matches `train/model.py`'s `rgb_to_ycbcr_i8` and `letterbox_rgb_box_i8`
//! bit-for-bit (BT.601 full-range YCbCr shifted by `-128` into `[-128, 127]`,
//! neutral gray `(128, 128, 128)` -> `(0, 0, 0)` letterbox padding).

use crate::person_head::{INPUT_BYTES, INPUT_H, INPUT_W};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum PreprocessError {
    #[error("invalid source image dimensions {width}x{height}")]
    InvalidDimensions { width: usize, height: usize },
    #[error("RGB buffer length {actual} does not match expected {expected}")]
    BufferLenMismatch { expected: usize, actual: usize },
    #[error("invalid phase-detect ADC clip ceiling {adc_clip_u16} (must be >= 1)")]
    InvalidAdcClip { adc_clip_u16: u16 },
}

/// Aspect-preserving letterbox transform from `(src_w, src_h)` into `128x96`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Letterbox {
    pub src_w: u32,
    pub src_h: u32,
    pub new_w: u16,
    pub new_h: u16,
    pub pad_x: u16,
    pub pad_y: u16,
}

impl Letterbox {
    /// Compute the deterministic integer letterbox geometry for `(src_w, src_h)`.
    pub fn compute(src_w: usize, src_h: usize) -> Result<Self, PreprocessError> {
        if src_w == 0 || src_h == 0 || src_w > (1 << 20) || src_h > (1 << 20) {
            return Err(PreprocessError::InvalidDimensions {
                width: src_w,
                height: src_h,
            });
        }
        let sw = src_w as u64;
        let sh = src_h as u64;
        let iw = INPUT_W as u64;
        let ih = INPUT_H as u64;
        let (nw, nh) = if sw * ih >= sh * iw {
            let h = ((sh * iw + sw / 2) / sw).clamp(1, ih);
            (iw, h)
        } else {
            let w = ((sw * ih + sh / 2) / sh).clamp(1, iw);
            (w, ih)
        };
        Ok(Self {
            src_w: src_w as u32,
            src_h: src_h as u32,
            new_w: nw as u16,
            new_h: nh as u16,
            pad_x: ((iw - nw) / 2) as u16,
            pad_y: ((ih - nh) / 2) as u16,
        })
    }

    /// Map a `Q8` coordinate in `128x96` letterbox space to normalized `Q16`
    /// (`[0, 65535]`, representing `[0.0, 1.0]`) in original image coordinates.
    #[inline]
    pub fn unmap_x_q16(self, x_q8: u16) -> u16 {
        let span = u32::from(self.new_w.min(INPUT_W as u16)) << 8;
        if span == 0 {
            return 0;
        }
        let rel = i32::from(x_q8) - (i32::from(self.pad_x) << 8);
        let clamped = rel.clamp(0, span as i32) as u32;
        // span <= 32_768, so clamped * 65_535 + span / 2 <= 2_147_467_264 < u32::MAX
        // (avoids 64-bit `__aeabi_uldivmod` on ARMv7 with identical rounding).
        ((clamped * 65_535 + span / 2) / span) as u16
    }

    /// Map a `Q8` Y coordinate in `128x96` letterbox space to normalized `Q16`
    /// (`[0, 65535]`, representing `[0.0, 1.0]`) in original image coordinates.
    #[inline]
    pub fn unmap_y_q16(self, y_q8: u16) -> u16 {
        let span = u32::from(self.new_h.min(INPUT_H as u16)) << 8;
        if span == 0 {
            return 0;
        }
        let rel = i32::from(y_q8) - (i32::from(self.pad_y) << 8);
        let clamped = rel.clamp(0, span as i32) as u32;
        // span <= 24_576, so clamped * 65_535 + span / 2 <= 1_610_600_448 < u32::MAX.
        ((clamped * 65_535 + span / 2) / span) as u16
    }
}

/// Convert one sRGB `(r, g, b)` pixel to zero-centered BT.601 full-range YCbCr `i8`.
#[inline]
pub const fn rgb_pixel_to_ycbcr_i8(r: u8, g: u8, b: u8) -> [i8; 3] {
    let ri = r as i32;
    let gi = g as i32;
    let bi = b as i32;
    let y = (77 * ri + 150 * gi + 29 * bi + 128) >> 8;
    let cb = ((-43 * ri - 85 * gi + 128 * bi + 128) >> 8) + 128;
    let cr = ((128 * ri - 107 * gi - 21 * bi + 128) >> 8) + 128;
    [clamp_u8_to_i8(y), clamp_u8_to_i8(cb), clamp_u8_to_i8(cr)]
}

#[inline]
const fn clamp_u8_to_i8(v: i32) -> i8 {
    let c = if v < 0 {
        0
    } else if v > 255 {
        255
    } else {
        v
    };
    (c - 128) as i8
}

/// Convert an interleaved `128x96x3` unsigned YCbCr buffer (e.g. companion core
/// live-view YUV) into zero-centered `i8` (`v - 128`).
pub fn ycbcr_u8_to_i8(src: &[u8; INPUT_BYTES], dst: &mut [i8; INPUT_BYTES]) {
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        *d = (i16::from(*s) - 128) as i8;
    }
}

/// Box-average letterbox an interleaved `src_h x src_w x 3` sRGB `u8` image
/// into a `96 x 128 x 3` zero-centered BT.601 YCbCr `i8` tensor (zero heap).
pub fn letterbox_rgb_to_ycbcr_i8(
    rgb: &[u8],
    src_w: usize,
    src_h: usize,
    out: &mut [i8; INPUT_BYTES],
) -> Result<Letterbox, PreprocessError> {
    let lb = Letterbox::compute(src_w, src_h)?;
    let expected = src_w
        .checked_mul(src_h)
        .and_then(|n| n.checked_mul(3))
        .ok_or(PreprocessError::InvalidDimensions {
            width: src_w,
            height: src_h,
        })?;
    if rgb.len() != expected {
        return Err(PreprocessError::BufferLenMismatch {
            expected,
            actual: rgb.len(),
        });
    }

    // Neutral gray (128, 128, 128) maps to (0, 0, 0) in YCbCr i8.
    out.fill(0);

    let nw = usize::from(lb.new_w);
    let nh = usize::from(lb.new_h);
    let px = usize::from(lb.pad_x);
    let py = usize::from(lb.pad_y);
    let row_stride = src_w * 3;

    for dy in 0..nh {
        let y0 = (dy * src_h) / nh;
        let y1 = ((dy + 1) * src_h).div_ceil(nh).max(y0 + 1).min(src_h);
        let out_row = (py + dy) * INPUT_W * 3;
        for dx in 0..nw {
            let x0 = (dx * src_w) / nw;
            let x1 = ((dx + 1) * src_w).div_ceil(nw).max(x0 + 1).min(src_w);
            let mut sr = 0_u64;
            let mut sg = 0_u64;
            let mut sb = 0_u64;
            for sy in y0..y1 {
                let base = sy * row_stride;
                for sx in x0..x1 {
                    let p = base + sx * 3;
                    sr += u64::from(rgb[p]);
                    sg += u64::from(rgb[p + 1]);
                    sb += u64::from(rgb[p + 2]);
                }
            }
            let cnt = ((y1 - y0) * (x1 - x0)) as u64;
            let half = cnt / 2;
            let r = ((sr + half) / cnt) as u8;
            let g = ((sg + half) / cnt) as u8;
            let b = ((sb + half) / cnt) as u8;
            let yuv = rgb_pixel_to_ycbcr_i8(r, g, b);
            let dst = out_row + (px + dx) * 3;
            out[dst] = yuv[0];
            out[dst + 1] = yuv[1];
            out[dst + 2] = yuv[2];
        }
    }
    Ok(lb)
}

/// Shifts an arbitrary `(width, height, channels)` `u8` YCbCr tensor (`q = v - 128`) into `out_i8`.
pub fn ycbcr_u8_slice_to_i8(
    src_u8: &[u8],
    width: usize,
    height: usize,
    channels: usize,
    out_i8: &mut [i8],
) -> Result<(), PreprocessError> {
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(channels))
        .filter(|&n| n > 0)
        .ok_or(PreprocessError::InvalidDimensions { width, height })?;
    if src_u8.len() != expected {
        return Err(PreprocessError::BufferLenMismatch {
            expected,
            actual: src_u8.len(),
        });
    }
    if out_i8.len() != expected {
        return Err(PreprocessError::BufferLenMismatch {
            expected,
            actual: out_i8.len(),
        });
    }
    for (d, &s) in out_i8.iter_mut().zip(src_u8.iter()) {
        *d = (i32::from(s) - 128) as i8;
    }
    Ok(())
}

/// Aspect-preserving integer letterbox + BT.601 YCbCr `-128` conversion from arbitrary
/// `src_w x src_h` RGB24 into arbitrary `dst_w x dst_h x 3` signed Q7 HWC (`#![no_std]`, zero FP).
pub fn letterbox_rgb_to_ycbcr_i8_sized(
    rgb: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    out_i8: &mut [i8],
) -> Result<Letterbox, PreprocessError> {
    if src_w == 0 || src_h == 0 || src_w > (u16::MAX as usize) || src_h > (u16::MAX as usize) {
        return Err(PreprocessError::InvalidDimensions {
            width: src_w,
            height: src_h,
        });
    }
    if dst_w == 0 || dst_h == 0 || dst_w > (u16::MAX as usize) || dst_h > (u16::MAX as usize) {
        return Err(PreprocessError::InvalidDimensions {
            width: dst_w,
            height: dst_h,
        });
    }
    let expected_rgb = src_w
        .checked_mul(src_h)
        .and_then(|n| n.checked_mul(3))
        .ok_or(PreprocessError::InvalidDimensions {
            width: src_w,
            height: src_h,
        })?;
    if rgb.len() != expected_rgb {
        return Err(PreprocessError::BufferLenMismatch {
            expected: expected_rgb,
            actual: rgb.len(),
        });
    }
    let expected_out = dst_w
        .checked_mul(dst_h)
        .and_then(|n| n.checked_mul(3))
        .ok_or(PreprocessError::InvalidDimensions {
            width: dst_w,
            height: dst_h,
        })?;
    if out_i8.len() != expected_out {
        return Err(PreprocessError::BufferLenMismatch {
            expected: expected_out,
            actual: out_i8.len(),
        });
    }
    let (new_w, new_h) = if (src_w as u64) * (dst_h as u64) >= (src_h as u64) * (dst_w as u64) {
        let nh = (((src_h as u64) * (dst_w as u64) + (src_w as u64) / 2) / (src_w as u64))
            .clamp(1, dst_h as u64) as usize;
        (dst_w, nh)
    } else {
        let nw = (((src_w as u64) * (dst_h as u64) + (src_h as u64) / 2) / (src_h as u64))
            .clamp(1, dst_w as u64) as usize;
        (nw, dst_h)
    };
    let pad_x = (dst_w - new_w) / 2;
    let pad_y = (dst_h - new_h) / 2;
    out_i8.fill(0);
    for dy in 0..new_h {
        let sy = (((dy as u64) * 2 + 1) * (src_h as u64) / ((new_h as u64) * 2))
            .min((src_h - 1) as u64) as usize;
        let out_row = (pad_y + dy) * dst_w;
        let src_row = sy * src_w;
        for dx in 0..new_w {
            let sx = (((dx as u64) * 2 + 1) * (src_w as u64) / ((new_w as u64) * 2))
                .min((src_w - 1) as u64) as usize;
            let si = (src_row + sx) * 3;
            let r = i32::from(rgb[si]);
            let g = i32::from(rgb[si + 1]);
            let b = i32::from(rgb[si + 2]);
            let y = ((77 * r + 150 * g + 29 * b + 128) >> 8).clamp(0, 255) - 128;
            let cb = (((-43 * r - 85 * g + 128 * b + 128) >> 8) + 128).clamp(0, 255) - 128;
            let cr = (((128 * r - 107 * g - 21 * b + 128) >> 8) + 128).clamp(0, 255) - 128;
            let oi = (out_row + pad_x + dx) * 3;
            out_i8[oi] = y as i8;
            out_i8[oi + 1] = cb as i8;
            out_i8[oi + 2] = cr as i8;
        }
    }
    Ok(Letterbox {
        src_w: src_w as u32,
        src_h: src_h as u32,
        new_w: new_w as u16,
        new_h: new_h as u16,
        pad_x: pad_x as u16,
        pad_y: pad_y as u16,
    })
}

/// Normalizes paired `u16` left/right split-pupil phase strips of arbitrary length `N >= 1`
/// against `adc_clip_u16` into interleaved `[L_0, R_0, L_1, R_1, ...]` signed Q7 (`[-128, 127]`),
/// returning the count of saturated (`>= adc_clip_u16`) sub-pixels (`#![no_std]`, zero FP).
pub fn normalize_split_pupil_u16_to_i8(
    left: &[u16],
    right: &[u16],
    adc_clip_u16: u16,
    out_i8: &mut [i8],
) -> Result<usize, PreprocessError> {
    if adc_clip_u16 == 0 {
        return Err(PreprocessError::InvalidAdcClip { adc_clip_u16 });
    }
    if left.is_empty() {
        return Err(PreprocessError::InvalidDimensions {
            width: 0,
            height: 1,
        });
    }
    if left.len() != right.len() {
        return Err(PreprocessError::BufferLenMismatch {
            expected: left.len(),
            actual: right.len(),
        });
    }
    let expected = left
        .len()
        .checked_mul(2)
        .ok_or(PreprocessError::InvalidDimensions {
            width: left.len(),
            height: 2,
        })?;
    if out_i8.len() != expected {
        return Err(PreprocessError::BufferLenMismatch {
            expected,
            actual: out_i8.len(),
        });
    }
    let clip = u32::from(adc_clip_u16);
    let mut clipped = 0usize;
    for i in 0..left.len() {
        let lv = left[i];
        let rv = right[i];
        if lv >= adc_clip_u16 {
            clipped += 1;
        }
        if rv >= adc_clip_u16 {
            clipped += 1;
        }
        let lq = ((u32::from(lv.min(adc_clip_u16)) * 255 + clip / 2) / clip) as i32 - 128;
        let rq = ((u32::from(rv.min(adc_clip_u16)) * 255 + clip / 2) / clip) as i32 - 128;
        out_i8[2 * i] = lq.clamp(-128, 127) as i8;
        out_i8[2 * i + 1] = rq.clamp(-128, 127) as i8;
    }
    Ok(clipped)
}
