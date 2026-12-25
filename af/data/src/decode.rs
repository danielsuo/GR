//! Fault-tolerant image, linear RAW/HDR, and depth decoders.
//!
//! Native linear RAW/HDR sources (16-bit linear PNG, 12/16-bit Bayer PGM,
//! uncompressed 12/14/16-bit Bayer DNG/TIFF, Radiance `.hdr`, OpenEXR `.exr`,
//! and `.pfm`) stay strictly in unclipped scene-linear `f32` photon space
//! (preserving `10^4:1+` highlight-to-shadow dynamic range). A tonemapped sRGB
//! `u8` preview is produced solely for perceptual-hash leakage checking.

use crate::types::SkipReason;
use gr_sim_world::linear_to_srgb_u8;
use image::ImageReader;
use serde::{Deserialize, Serialize};
use std::io::Cursor;
use std::path::Path;
use std::process::Command;
use tiff::decoder::{Decoder as TiffDecoder, DecodingResult};
use tiff::tags::Tag;

pub const MIN_IMAGE_DIM: usize = 32;
pub const MAX_IMAGE_DIM: usize = 16_384;
pub const MIN_VALID_DEPTH_M: f32 = 0.03;
pub const MAX_VALID_DEPTH_M: f32 = 200.0;
pub const TARTANAIR_SKY_SENTINEL: f32 = 65_000.0;
pub const MIN_VALID_DEPTH_FRAC: f64 = 0.05;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BayerPattern {
    Rggb,
    Bggr,
    Grbg,
    Gbrg,
}

impl BayerPattern {
    pub fn parse(s: Option<&str>) -> Self {
        match s.map(|x| x.to_ascii_uppercase()).as_deref() {
            Some("BGGR") => Self::Bggr,
            Some("GRBG") => Self::Grbg,
            Some("GBRG") => Self::Gbrg,
            _ => Self::Rggb,
        }
    }

    /// Returns color channel `0=R, 1=G, 2=B` for `(row & 1, col & 1)`.
    #[inline]
    pub const fn channel(self, r: usize, c: usize) -> usize {
        match (self, r & 1, c & 1) {
            (Self::Rggb, 0, 0) => 0,
            (Self::Rggb, 1, 1) => 2,
            (Self::Bggr, 0, 0) => 2,
            (Self::Bggr, 1, 1) => 0,
            (Self::Grbg, 0, 1) => 0,
            (Self::Grbg, 1, 0) => 2,
            (Self::Gbrg, 0, 1) => 2,
            (Self::Gbrg, 1, 0) => 0,
            _ => 1,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ExifMeta {
    pub exposure_s: Option<f32>,
    pub f_number: Option<f32>,
    pub iso: Option<f32>,
    pub focal_length_mm: Option<f32>,
}

impl ExifMeta {
    pub const fn is_present(&self) -> bool {
        self.exposure_s.is_some()
            || self.f_number.is_some()
            || self.iso.is_some()
            || self.focal_length_mm.is_some()
    }
}

/// Decoded image resized to `<= max_side` (while keeping a pre-resize preview
/// for exact perceptual hashing when available).
#[derive(Debug, Clone)]
pub struct DecodedImage {
    pub w: usize,
    pub h: usize,
    /// Interleaved sRGB `u8` (`w * h * 3`) for sRGB sources, or tonemapped
    /// preview for linear RAW/HDR sources (used for hashing/teachers).
    pub srgb8: Vec<u8>,
    /// Unclipped scene-linear RGB `f32` (`w * h * 3`) populated ONLY for
    /// native linear RAW/HDR sources (`is_native_raw == true`).
    pub linear_rgb: Option<Vec<f32>>,
    pub is_native_raw: bool,
    /// Observed linear peak-to-p10 dynamic range ratio (for RAW/HDR audit).
    pub dynamic_range: f32,
    pub exif: ExifMeta,
}

fn target_dims(w: usize, h: usize, max_side: usize) -> (usize, usize) {
    let m = w.max(h);
    if m <= max_side {
        return (w, h);
    }
    let s = (max_side as f64) / (m as f64);
    let nw = ((w as f64 * s).round() as usize).max(MIN_IMAGE_DIM);
    let nh = ((h as f64 * s).round() as usize).max(MIN_IMAGE_DIM);
    (nw, nh)
}

/// Fast area-average downsample for interleaved `u8` RGB.
pub fn resize_rgb8_area(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let mut out = vec![0u8; dw * dh * 3];
    for y in 0..dh {
        let y0 = (y * sh) / dh;
        let y1 = (((y + 1) * sh) / dh).max(y0 + 1).min(sh);
        for x in 0..dw {
            let x0 = (x * sw) / dw;
            let x1 = (((x + 1) * sw) / dw).max(x0 + 1).min(sw);
            let (mut sr, mut sg, mut sb) = (0u64, 0u64, 0u64);
            let cnt = ((y1 - y0) * (x1 - x0)) as u64;
            for yy in y0..y1 {
                let row = yy * sw;
                for xx in x0..x1 {
                    let i = (row + xx) * 3;
                    sr += u64::from(src[i]);
                    sg += u64::from(src[i + 1]);
                    sb += u64::from(src[i + 2]);
                }
            }
            let o = (y * dw + x) * 3;
            out[o] = ((sr + cnt / 2) / cnt) as u8;
            out[o + 1] = ((sg + cnt / 2) / cnt) as u8;
            out[o + 2] = ((sb + cnt / 2) / cnt) as u8;
        }
    }
    out
}

/// Energy-conserving area-average downsample for interleaved linear `f32` RGB.
pub fn resize_rgbf32_area(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let mut out = vec![0.0f32; dw * dh * 3];
    for y in 0..dh {
        let y0 = (y * sh) / dh;
        let y1 = (((y + 1) * sh) / dh).max(y0 + 1).min(sh);
        for x in 0..dw {
            let x0 = (x * sw) / dw;
            let x1 = (((x + 1) * sw) / dw).max(x0 + 1).min(sw);
            let (mut sr, mut sg, mut sb) = (0.0f64, 0.0f64, 0.0f64);
            let inv = 1.0 / (((y1 - y0) * (x1 - x0)) as f64);
            for yy in y0..y1 {
                let row = yy * sw;
                for xx in x0..x1 {
                    let i = (row + xx) * 3;
                    sr += f64::from(src[i]);
                    sg += f64::from(src[i + 1]);
                    sb += f64::from(src[i + 2]);
                }
            }
            let o = (y * dw + x) * 3;
            out[o] = (sr * inv) as f32;
            out[o + 1] = (sg * inv) as f32;
            out[o + 2] = (sb * inv) as f32;
        }
    }
    out
}

/// Nearest-neighbor resize for depth maps (preserves sharp occlusion edges and
/// avoids fabricating floating intermediate depths across `NaN` holes).
pub fn resize_f32_nearest(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let mut out = vec![f32::NAN; dw * dh];
    for y in 0..dh {
        let sy = ((y * sh) / dh).min(sh - 1);
        for x in 0..dw {
            let sx = ((x * sw) / dw).min(sw - 1);
            out[y * dw + x] = src[sy * sw + sx];
        }
    }
    out
}

/// Area-average resize for single-channel `u8` masks.
pub fn resize_u8_area(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let mut out = vec![0u8; dw * dh];
    for y in 0..dh {
        let y0 = (y * sh) / dh;
        let y1 = (((y + 1) * sh) / dh).max(y0 + 1).min(sh);
        for x in 0..dw {
            let x0 = (x * sw) / dw;
            let x1 = (((x + 1) * sw) / dw).max(x0 + 1).min(sw);
            let mut s = 0u64;
            let cnt = ((y1 - y0) * (x1 - x0)) as u64;
            for yy in y0..y1 {
                for xx in x0..x1 {
                    s += u64::from(src[yy * sw + xx]);
                }
            }
            out[y * dw + x] = ((s + cnt / 2) / cnt) as u8;
        }
    }
    out
}

/// Area-average resize for single-channel `u16` (e.g. raw dual-pixel planes).
pub fn resize_u16_area(src: &[u16], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u16> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let mut out = vec![0u16; dw * dh];
    for y in 0..dh {
        let y0 = (y * sh) / dh;
        let y1 = (((y + 1) * sh) / dh).max(y0 + 1).min(sh);
        for x in 0..dw {
            let x0 = (x * sw) / dw;
            let x1 = (((x + 1) * sw) / dw).max(x0 + 1).min(sw);
            let mut s = 0u64;
            let cnt = ((y1 - y0) * (x1 - x0)) as u64;
            for yy in y0..y1 {
                for xx in x0..x1 {
                    s += u64::from(src[yy * sw + xx]);
                }
            }
            out[y * dw + x] = ((s + cnt / 2) / cnt).min(65_535) as u16;
        }
    }
    out
}

fn check_dims(w: usize, h: usize, corrupt: SkipReason) -> Result<(), SkipReason> {
    if w == 0 || h == 0 || w > MAX_IMAGE_DIM || h > MAX_IMAGE_DIM {
        return Err(corrupt);
    }
    if w < MIN_IMAGE_DIM || h < MIN_IMAGE_DIM {
        return Err(SkipReason::ImageTooSmall);
    }
    Ok(())
}

/// Decodes a standard 8-bit sRGB PNG/JPEG/etc. image.
pub fn decode_srgb(bytes: &[u8], max_side: usize) -> Result<DecodedImage, SkipReason> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|_| SkipReason::CorruptImage)?;
    let img = reader.decode().map_err(|_| SkipReason::CorruptImage)?;
    let rgb = img.to_rgb8();
    let (sw, sh) = (rgb.width() as usize, rgb.height() as usize);
    check_dims(sw, sh, SkipReason::CorruptImage)?;
    let (dw, dh) = target_dims(sw, sh, max_side);
    let srgb8 = resize_rgb8_area(rgb.as_raw(), sw, sh, dw, dh);
    Ok(DecodedImage {
        w: dw,
        h: dh,
        srgb8,
        linear_rgb: None,
        is_native_raw: false,
        dynamic_range: 1.0,
        exif: ExifMeta::default(),
    })
}

/// Normalizes unclipped non-negative linear RGB so the scene median luminance
/// sits near `0.18` (without clipping highlights at `1.0`!), preserving true
/// `10^4:1+` specular-to-shadow ratios, and produces a Reinhard-tonemapped
/// sRGB preview strictly for perceptual hashing and optional teachers.
fn finalize_linear_rgb(
    mut lin: Vec<f32>,
    sw: usize,
    sh: usize,
    max_side: usize,
    exif: ExifMeta,
) -> Result<DecodedImage, SkipReason> {
    check_dims(sw, sh, SkipReason::CorruptRaw)?;
    let n = sw * sh;
    if lin.len() != n * 3 {
        return Err(SkipReason::CorruptRaw);
    }
    let mut non_finite = 0usize;
    let mut peak = 0.0f32;
    for v in &mut lin {
        if !v.is_finite() {
            non_finite += 1;
            *v = 0.0;
        } else if *v < 0.0 {
            *v = 0.0;
        } else if *v > peak {
            peak = *v;
        }
    }
    if non_finite * 4 > lin.len() || peak <= 1e-12 {
        return Err(SkipReason::CorruptRaw);
    }

    // Measure dynamic range & median on full-res subsampled luma before scaling.
    let stride = (n / 8192).max(1);
    let mut lumas = Vec::with_capacity(n / stride + 1);
    let mut max_luma = 0.0f32;
    for i in (0..n).step_by(stride) {
        let y = 0.2126 * lin[i * 3] + 0.7152 * lin[i * 3 + 1] + 0.0722 * lin[i * 3 + 2];
        if y > 0.0 {
            lumas.push(y);
            if y > max_luma {
                max_luma = y;
            }
        }
    }
    if lumas.is_empty() {
        return Err(SkipReason::CorruptRaw);
    }
    lumas.sort_by(f32::total_cmp);
    let p10 = lumas[lumas.len() / 10].max(1e-7);
    let p50 = lumas[lumas.len() / 2].max(1e-7);
    let dyn_range = (peak.max(max_luma) / p10).clamp(1.0, 1.0e7);

    // Anchor median to 0.18 while keeping highlights completely unclipped (up to 1e6).
    let gain = (0.18 / p50).clamp(1e-5, 1e5);
    let (dw, dh) = target_dims(sw, sh, max_side);
    let mut ds = resize_rgbf32_area(&lin, sw, sh, dw, dh);
    let mut srgb8 = vec![0u8; dw * dh * 3];
    for (i, v) in ds.iter_mut().enumerate() {
        let scaled = (*v * gain).clamp(0.0, 1.0e6);
        *v = scaled;
        let tm = scaled / (1.0 + scaled);
        srgb8[i] = linear_to_srgb_u8(tm.clamp(0.0, 1.0));
    }
    Ok(DecodedImage {
        w: dw,
        h: dh,
        srgb8,
        linear_rgb: Some(ds),
        is_native_raw: true,
        dynamic_range: dyn_range,
        exif,
    })
}

/// Decodes a 16-bit linear PNG (e.g. Cube++ Canon DSLR linear PNG with
/// `black_level = 2048`, `white_level = 16383`) directly in linear space.
pub fn decode_linear_png16(
    bytes: &[u8],
    black_level: f32,
    white_level: f32,
    max_side: usize,
) -> Result<DecodedImage, SkipReason> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|_| SkipReason::CorruptRaw)?;
    let img = reader.decode().map_err(|_| SkipReason::CorruptRaw)?;
    let rgb16 = img.to_rgb16();
    let (sw, sh) = (rgb16.width() as usize, rgb16.height() as usize);
    check_dims(sw, sh, SkipReason::CorruptRaw)?;
    let denom = (white_level - black_level).max(1.0);
    let inv = 1.0 / denom;
    let lin: Vec<f32> = rgb16
        .as_raw()
        .iter()
        .map(|&v| ((f32::from(v) - black_level) * inv).max(0.0))
        .collect();
    finalize_linear_rgb(lin, sw, sh, max_side, ExifMeta::default())
}

/// Half-resolution 2x2 superpixel Bayer demosaic (exact, zero-ringing, strictly
/// linear, preserves exact photon counts and dynamic range).
fn demosaic_bayer_2x2(
    raw: &[u16],
    w: usize,
    h: usize,
    pattern: BayerPattern,
    black: [f32; 3],
    white: f32,
    wb: [f32; 3],
) -> (Vec<f32>, usize, usize) {
    let ow = w / 2;
    let oh = h / 2;
    let mut out = vec![0.0f32; ow * oh * 3];
    let inv = [
        wb[0] / (white - black[0]).max(1.0),
        wb[1] / (white - black[1]).max(1.0),
        wb[2] / (white - black[2]).max(1.0),
    ];
    for y in 0..oh {
        let r0 = y * 2;
        for x in 0..ow {
            let c0 = x * 2;
            let mut sum = [0.0f32; 3];
            let mut cnt = [0u8; 3];
            for dr in 0..2 {
                for dc in 0..2 {
                    let ch = pattern.channel(dr, dc);
                    let dn = f32::from(raw[(r0 + dr) * w + (c0 + dc)]);
                    sum[ch] += ((dn - black[ch]) * inv[ch]).max(0.0);
                    cnt[ch] += 1;
                }
            }
            let o = (y * ow + x) * 3;
            out[o] = sum[0] / f32::from(cnt[0].max(1));
            out[o + 1] = sum[1] / f32::from(cnt[1].max(1));
            out[o + 2] = sum[2] / f32::from(cnt[2].max(1));
        }
    }
    (out, ow, oh)
}

/// Decodes a 12/16-bit binary Bayer PGM (`P5`) in linear space.
pub fn decode_bayer_pgm(
    bytes: &[u8],
    pattern: BayerPattern,
    black_level: f32,
    white_level: f32,
    max_side: usize,
    exif: ExifMeta,
) -> Result<DecodedImage, SkipReason> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|_| SkipReason::CorruptRaw)?;
    let img = reader.decode().map_err(|_| SkipReason::CorruptRaw)?;
    let g16 = img.to_luma16();
    let (sw, sh) = (g16.width() as usize, g16.height() as usize);
    check_dims(sw, sh, SkipReason::CorruptRaw)?;
    let (lin, ow, oh) = demosaic_bayer_2x2(
        g16.as_raw(),
        sw,
        sh,
        pattern,
        [black_level; 3],
        white_level,
        [1.0, 1.0, 1.0],
    );
    finalize_linear_rgb(lin, ow, oh, max_side, exif)
}

fn tag_f32_first<R: std::io::Read + std::io::Seek>(
    dec: &mut TiffDecoder<R>,
    tag: Tag,
) -> Option<f32> {
    use tiff::decoder::ifd::Value;
    match dec.get_tag(tag).ok()? {
        Value::Unsigned(v) => Some(v as f32),
        Value::Short(v) => Some(f32::from(v)),
        Value::Byte(v) => Some(f32::from(v)),
        Value::Float(v) => Some(v),
        Value::Double(v) => Some(v as f32),
        Value::Rational(n, d) if d > 0 => Some((n as f64 / d as f64) as f32),
        Value::List(vs) => vs.first().and_then(|x| match x {
            Value::Unsigned(v) => Some(*v as f32),
            Value::Short(v) => Some(f32::from(*v)),
            Value::Rational(n, d) if *d > 0 => Some((*n as f64 / *d as f64) as f32),
            Value::Float(v) => Some(*v),
            Value::Double(v) => Some(*v as f32),
            _ => None,
        }),
        _ => None,
    }
}

fn tag_wb_from_as_shot_neutral<R: std::io::Read + std::io::Seek>(
    dec: &mut TiffDecoder<R>,
) -> [f32; 3] {
    use tiff::decoder::ifd::Value;
    // DNG AsShotNeutral = tag 50728 (3 rationals: [r, g, b] neutral; WB gain = g / c)
    let Ok(Value::List(vs)) = dec.get_tag(Tag::Unknown(50_728)) else {
        return [1.0, 1.0, 1.0];
    };
    if vs.len() < 3 {
        return [1.0, 1.0, 1.0];
    }
    let mut n = [0.0f32; 3];
    for i in 0..3 {
        n[i] = match vs[i] {
            Value::Rational(a, b) if b > 0 => (a as f64 / b as f64) as f32,
            _ => return [1.0, 1.0, 1.0],
        };
        if n[i] <= 1e-4 || !n[i].is_finite() {
            return [1.0, 1.0, 1.0];
        }
    }
    [
        (n[1] / n[0]).clamp(0.25, 8.0),
        1.0,
        (n[1] / n[2]).clamp(0.25, 8.0),
    ]
}

/// Linear 3x3 superpixel demosaic for a 6x6 X-Trans CFA (every 3x3 quadrant of
/// Fujifilm's 6x6 X-Trans array contains 5 G, 2 R, and 2 B photosites).
fn demosaic_xtrans_6x6(
    raw: &[u16],
    w: usize,
    h: usize,
    cfa: &[u8; 36],
    black: f32,
    white: f32,
    wb: [f32; 3],
) -> (Vec<f32>, usize, usize) {
    let ow = w / 3;
    let oh = h / 3;
    let mut out = vec![0.0f32; ow * oh * 3];
    let inv = 1.0 / (white - black).max(1.0);
    for y in 0..oh {
        let r0 = y * 3;
        for x in 0..ow {
            let c0 = x * 3;
            let mut sum = [0.0f32; 3];
            let mut cnt = [0u8; 3];
            for dr in 0..3 {
                for dc in 0..3 {
                    let rr = r0 + dr;
                    let cc = c0 + dc;
                    let ch = usize::from(cfa[(rr % 6) * 6 + (cc % 6)].min(2));
                    let dn = f32::from(raw[rr * w + cc]);
                    sum[ch] += ((dn - black) * inv * wb[ch]).max(0.0);
                    cnt[ch] += 1;
                }
            }
            let o = (y * ow + x) * 3;
            out[o] = sum[0] / f32::from(cnt[0].max(1));
            out[o + 1] = sum[1] / f32::from(cnt[1].max(1));
            out[o + 2] = sum[2] / f32::from(cnt[2].max(1));
        }
    }
    (out, ow, oh)
}

enum DetectedCfa {
    Bayer(BayerPattern),
    XTrans([u8; 36]),
}

fn tag_cfa_pattern<R: std::io::Read + std::io::Seek>(dec: &mut TiffDecoder<R>) -> DetectedCfa {
    use tiff::decoder::ifd::Value;
    // TIFF/EP CFAPattern = tag 33422 (0=R, 1=G, 2=B); 4 bytes for 2x2 Bayer, 36 for 6x6 X-Trans.
    let Ok(Value::List(vs)) = dec.get_tag(Tag::Unknown(33_422)) else {
        return DetectedCfa::Bayer(BayerPattern::Rggb);
    };
    let b: Vec<u8> = vs
        .iter()
        .take(36)
        .filter_map(|v| match v {
            Value::Byte(x) => Some(*x),
            Value::Short(x) => Some(*x as u8),
            Value::Unsigned(x) => Some(*x as u8),
            _ => None,
        })
        .collect();
    if b.len() == 36 && b.iter().all(|&c| c <= 2) {
        let mut arr = [0u8; 36];
        arr.copy_from_slice(&b);
        return DetectedCfa::XTrans(arr);
    }
    let pat = match b.get(..4) {
        Some([0, 1, 1, 2]) => BayerPattern::Rggb,
        Some([2, 1, 1, 0]) => BayerPattern::Bggr,
        Some([1, 0, 2, 1]) => BayerPattern::Grbg,
        Some([1, 2, 0, 1]) => BayerPattern::Gbrg,
        _ => BayerPattern::Rggb,
    };
    DetectedCfa::Bayer(pat)
}

/// Decodes an uncompressed 12/14/16-bit Bayer DNG or linear TIFF natively in
/// pure permissive Rust (reads `BlackLevel`, `WhiteLevel`, `CFAPattern`,
/// `AsShotNeutral`, and basic EXIF tags). Compressed/lossless-JPEG DNGs return
/// `SkipReason::UnsupportedRawCodec` so callers may optionally invoke
/// `decode_raw.py`.
pub fn decode_dng_or_tiff(bytes: &[u8], max_side: usize) -> Result<DecodedImage, SkipReason> {
    let mut dec = TiffDecoder::new(Cursor::new(bytes)).map_err(|_| SkipReason::CorruptRaw)?;
    let (w_u32, h_u32) = dec.dimensions().map_err(|_| SkipReason::CorruptRaw)?;
    let (sw, sh) = (w_u32 as usize, h_u32 as usize);
    check_dims(sw, sh, SkipReason::CorruptRaw)?;
    let black = tag_f32_first(&mut dec, Tag::Unknown(50_714)).unwrap_or(0.0);
    let white = tag_f32_first(&mut dec, Tag::Unknown(50_717)).unwrap_or(65_535.0);
    let wb = tag_wb_from_as_shot_neutral(&mut dec);
    let cfa = tag_cfa_pattern(&mut dec);
    let exif = ExifMeta {
        exposure_s: tag_f32_first(&mut dec, Tag::Unknown(33_434)),
        f_number: tag_f32_first(&mut dec, Tag::Unknown(33_437)),
        iso: tag_f32_first(&mut dec, Tag::Unknown(34_855)),
        focal_length_mm: tag_f32_first(&mut dec, Tag::Unknown(37_386)),
    };
    let comp = tag_f32_first(&mut dec, Tag::Compression).unwrap_or(1.0) as u32;
    let res = match dec.read_image() {
        Ok(r) => r,
        Err(_) => {
            return Err(if comp != 1 {
                SkipReason::UnsupportedRawCodec
            } else {
                SkipReason::CorruptRaw
            });
        }
    };
    match res {
        DecodingResult::U16(buf) => {
            if buf.len() == sw * sh {
                let (lin, ow, oh) = match cfa {
                    DetectedCfa::Bayer(pat) => {
                        demosaic_bayer_2x2(&buf, sw, sh, pat, [black; 3], white, wb)
                    }
                    DetectedCfa::XTrans(ref arr) => {
                        demosaic_xtrans_6x6(&buf, sw, sh, arr, black, white, wb)
                    }
                };
                finalize_linear_rgb(lin, ow, oh, max_side, exif)
            } else if buf.len() == sw * sh * 3 {
                let inv = 1.0 / (white - black).max(1.0);
                let lin: Vec<f32> = buf
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| ((f32::from(v) - black) * inv * wb[i % 3]).max(0.0))
                    .collect();
                finalize_linear_rgb(lin, sw, sh, max_side, exif)
            } else {
                Err(SkipReason::CorruptRaw)
            }
        }
        DecodingResult::F32(buf) if buf.len() == sw * sh * 3 => {
            finalize_linear_rgb(buf, sw, sh, max_side, exif)
        }
        _ => Err(SkipReason::UnsupportedRawCodec),
    }
}

/// Decodes a Radiance `.hdr` or OpenEXR `.exr` unclipped linear float32 image.
pub fn decode_hdr_or_exr(bytes: &[u8], max_side: usize) -> Result<DecodedImage, SkipReason> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|_| SkipReason::CorruptRaw)?;
    let img = reader.decode().map_err(|_| SkipReason::CorruptRaw)?;
    let rgb = img.to_rgb32f();
    let (sw, sh) = (rgb.width() as usize, rgb.height() as usize);
    finalize_linear_rgb(rgb.into_raw(), sw, sh, max_side, ExifMeta::default())
}

/// Decodes a Portable FloatMap (`.pfm`, `PF` RGB or `Pf` grayscale) in linear space.
pub fn decode_pfm(bytes: &[u8]) -> Result<(Vec<f32>, usize, usize, usize), SkipReason> {
    let mut pos = 0usize;
    let mut next_line = || -> Option<&str> {
        let nl = bytes[pos..].iter().position(|&b| b == b'\n')?;
        let s = std::str::from_utf8(&bytes[pos..pos + nl]).ok()?.trim();
        pos += nl + 1;
        Some(s)
    };
    let magic = next_line().ok_or(SkipReason::CorruptRaw)?;
    let ch = match magic {
        "PF" => 3usize,
        "Pf" => 1usize,
        _ => return Err(SkipReason::CorruptRaw),
    };
    let dims = next_line().ok_or(SkipReason::CorruptRaw)?;
    let mut it = dims.split_whitespace();
    let w: usize = it
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or(SkipReason::CorruptRaw)?;
    let h: usize = it
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or(SkipReason::CorruptRaw)?;
    let scale: f32 = next_line()
        .and_then(|s| s.parse().ok())
        .ok_or(SkipReason::CorruptRaw)?;
    if !scale.is_finite() || scale == 0.0 {
        return Err(SkipReason::CorruptRaw);
    }
    check_dims(w, h, SkipReason::CorruptRaw)?;
    let little = scale < 0.0;
    let factor = scale.abs();
    let need = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(ch))
        .and_then(|n| n.checked_mul(4))
        .ok_or(SkipReason::CorruptRaw)?;
    if bytes.len().saturating_sub(pos) < need {
        return Err(SkipReason::CorruptRaw);
    }
    let payload = &bytes[pos..pos + need];
    // PFM stores rows bottom-to-top.
    let mut out = vec![0.0f32; w * h * ch];
    let row_elems = w * ch;
    for y in 0..h {
        let src_row = &payload[(h - 1 - y) * row_elems * 4..(h - y) * row_elems * 4];
        let dst_row = &mut out[y * row_elems..(y + 1) * row_elems];
        for (i, &c) in src_row.as_chunks::<4>().0.iter().enumerate() {
            let v = if little {
                f32::from_le_bytes(c)
            } else {
                f32::from_be_bytes(c)
            };
            dst_row[i] = v * factor;
        }
    }
    Ok((out, w, h, ch))
}

pub fn decode_pfm_rgb(
    bytes: &[u8],
    max_side: usize,
    exif: ExifMeta,
) -> Result<DecodedImage, SkipReason> {
    let (data, w, h, ch) = decode_pfm(bytes)?;
    let rgb = if ch == 3 {
        data
    } else {
        let mut v = Vec::with_capacity(data.len() * 3);
        for x in data {
            v.extend_from_slice(&[x, x, x]);
        }
        v
    };
    finalize_linear_rgb(rgb, w, h, max_side, exif)
}

/// Optionally invokes `af/data/tools/decode_raw.py` (using caller-specified
/// Python + script path) to decode proprietary compressed RAWs (`.ARW`, `.RAF`,
/// `.CR2`, lossless-JPEG `.DNG`) into unclipped linear `PF` PFM on stdout.
/// Returns `SkipReason::UnsupportedRawCodec` when no decoder is configured.
pub fn decode_raw_via_helper(
    helper: Option<(&Path, &Path)>,
    raw_path: &Path,
    max_side: usize,
) -> Result<DecodedImage, SkipReason> {
    let Some((python, script)) = helper else {
        return Err(SkipReason::UnsupportedRawCodec);
    };
    let out = Command::new(python)
        .env("OMP_NUM_THREADS", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("MKL_NUM_THREADS", "1")
        .env("NUMEXPR_NUM_THREADS", "1")
        .arg("-B")
        .arg(script)
        .arg("--input")
        .arg(raw_path)
        .arg("--max-side")
        .arg(max_side.to_string())
        .output()
        .map_err(|_| SkipReason::UnsupportedRawCodec)?;
    if !out.status.success() {
        return Err(SkipReason::CorruptRaw);
    }
    let exif = std::str::from_utf8(&out.stderr)
        .ok()
        .and_then(|s| s.lines().find_map(|ln| ln.strip_prefix("EXIF_JSON:")))
        .and_then(|j| serde_json::from_str::<ExifMeta>(j).ok())
        .unwrap_or(ExifMeta {
            iso: None,
            exposure_s: None,
            f_number: None,
            focal_length_mm: None,
        });
    decode_pfm_rgb(&out.stdout, max_side, exif)
}

/// Validates a metric/relative depth map: replaces out-of-range/sentinel/NaN
/// holes with `f32::NAN`, and rejects maps dominated by `NaN`/`Inf` or
/// all-zero/constant-degenerate values.
pub fn validate_depth(mut depth: Vec<f32>, min_m: f32, max_m: f32) -> Result<Vec<f32>, SkipReason> {
    if depth.is_empty() {
        return Err(SkipReason::CorruptDepth);
    }
    let total = depth.len();
    let mut non_finite = 0usize;
    let mut valid = 0usize;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for v in &mut depth {
        if !v.is_finite() {
            non_finite += 1;
            *v = f32::NAN;
        } else if *v < min_m || *v > max_m {
            *v = f32::NAN;
        } else {
            valid += 1;
            min_v = min_v.min(*v);
            max_v = max_v.max(*v);
        }
    }
    if (valid as f64) < (total as f64) * MIN_VALID_DEPTH_FRAC {
        if non_finite > total / 2 {
            return Err(SkipReason::DepthNanOrInf);
        }
        return Err(SkipReason::DepthDegenerate);
    }
    if max_v - min_v <= 1e-6 {
        return Err(SkipReason::DepthDegenerate);
    }
    Ok(depth)
}

/// Decodes a TartanAir V2 RGBA8 PNG depth map (written via OpenCV BGRA byte
/// order, so PNG `[r, g, b, a]` reinterprets as `f32::from_le_bytes([b, g, r, a])`;
/// sky sentinel `65504.0` is masked to `NaN`).
pub fn decode_tartanair_v2_depth(
    bytes: &[u8],
    dw: usize,
    dh: usize,
) -> Result<Vec<f32>, SkipReason> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|_| SkipReason::CorruptDepth)?;
    let img = reader.decode().map_err(|_| SkipReason::CorruptDepth)?;
    let rgba = img.into_rgba8();
    let (sw, sh) = (rgba.width() as usize, rgba.height() as usize);
    if sw == 0 || sh == 0 {
        return Err(SkipReason::CorruptDepth);
    }
    let raw = rgba.as_raw();
    let mut out = Vec::with_capacity(sw * sh);
    for px in raw.as_chunks::<4>().0 {
        let v = f32::from_le_bytes([px[2], px[1], px[0], px[3]]);
        if v.is_finite() && v >= TARTANAIR_SKY_SENTINEL {
            out.push(0.0); // sentinel -> masked as invalid hole
        } else {
            out.push(v);
        }
    }
    let ds = resize_f32_nearest(&out, sw, sh, dw, dh);
    validate_depth(ds, MIN_VALID_DEPTH_M, MAX_VALID_DEPTH_M)
}

/// Decodes a 16-bit unsigned integer depth PNG (`depth_m = u16 * scale_m`,
/// e.g. TUM `1/5000 = 0.0002`, BOP `depth_scale * 1e-3`).
pub fn decode_depth_png_u16(
    bytes: &[u8],
    scale_m: f32,
    dw: usize,
    dh: usize,
) -> Result<Vec<f32>, SkipReason> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|_| SkipReason::CorruptDepth)?;
    let img = reader.decode().map_err(|_| SkipReason::CorruptDepth)?;
    let g16 = img.to_luma16();
    let (sw, sh) = (g16.width() as usize, g16.height() as usize);
    if sw == 0 || sh == 0 {
        return Err(SkipReason::CorruptDepth);
    }
    let raw = g16.as_raw();
    let mut ds = vec![0.0f32; dw * dh];
    for y in 0..dh {
        let sy = ((y * sh) / dh).min(sh - 1);
        for x in 0..dw {
            let sx = ((x * sw) / dw).min(sw - 1);
            let dn = raw[sy * sw + sx];
            ds[y * dw + x] = if dn == 0 {
                0.0
            } else {
                f32::from(dn) * scale_m
            };
        }
    }
    validate_depth(ds, MIN_VALID_DEPTH_M, MAX_VALID_DEPTH_M)
}

/// Decodes a float32 OpenEXR depth map (e.g. ClearGrasp, meters in channel 0).
pub fn decode_depth_exr(bytes: &[u8], dw: usize, dh: usize) -> Result<Vec<f32>, SkipReason> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|_| SkipReason::CorruptDepth)?;
    let img = reader.decode().map_err(|_| SkipReason::CorruptDepth)?;
    let rgb = img.to_rgb32f();
    let (sw, sh) = (rgb.width() as usize, rgb.height() as usize);
    if sw == 0 || sh == 0 {
        return Err(SkipReason::CorruptDepth);
    }
    let raw = rgb.as_raw();
    let mut ds = vec![0.0f32; dw * dh];
    for y in 0..dh {
        let sy = ((y * sh) / dh).min(sh - 1);
        for x in 0..dw {
            let sx = ((x * sw) / dw).min(sw - 1);
            ds[y * dw + x] = raw[(sy * sw + sx) * 3];
        }
    }
    validate_depth(ds, MIN_VALID_DEPTH_M, MAX_VALID_DEPTH_M)
}

/// Decodes a raw little-endian `f32` depth buffer matching `(sw, sh)`.
pub fn decode_depth_f32_le(
    bytes: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
) -> Result<Vec<f32>, SkipReason> {
    if sw == 0 || sh == 0 || bytes.len() != sw * sh * 4 {
        return Err(SkipReason::CorruptDepth);
    }
    let vals: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    let ds = resize_f32_nearest(&vals, sw, sh, dw, dh);
    validate_depth(ds, MIN_VALID_DEPTH_M, MAX_VALID_DEPTH_M)
}

/// Decodes a Google DPMVD 8-bit inverse-perspective depth PNG (`[0.2, 100.0]`,
/// relative/affine scale — NOT guaranteed absolute metric!).
pub fn decode_dpmvd_rel_depth(bytes: &[u8], dw: usize, dh: usize) -> Result<Vec<f32>, SkipReason> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|_| SkipReason::CorruptDepth)?;
    let img = reader.decode().map_err(|_| SkipReason::CorruptDepth)?;
    let g8 = img.to_luma8();
    let (sw, sh) = (g8.width() as usize, g8.height() as usize);
    if sw == 0 || sh == 0 {
        return Err(SkipReason::CorruptDepth);
    }
    const Z_MIN: f32 = 0.2;
    const Z_MAX: f32 = 100.0;
    let raw = g8.as_raw();
    let mut ds = vec![0.0f32; dw * dh];
    for y in 0..dh {
        let sy = ((y * sh) / dh).min(sh - 1);
        for x in 0..dw {
            let sx = ((x * sw) / dw).min(sw - 1);
            let d = f32::from(raw[sy * sw + sx]) / 255.0;
            ds[y * dw + x] = (Z_MAX * Z_MIN) / (Z_MAX - (Z_MAX - Z_MIN) * d);
        }
    }
    validate_depth(ds, 0.1, 120.0)
}

/// Decodes a single-channel `u8` mask PNG (0..=255) resized to `(dw, dh)`.
pub fn decode_mask_u8(bytes: &[u8], dw: usize, dh: usize) -> Option<Vec<u8>> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .ok()?;
    let img = reader.decode().ok()?;
    let g8 = img.to_luma8();
    let (sw, sh) = (g8.width() as usize, g8.height() as usize);
    if sw == 0 || sh == 0 {
        return None;
    }
    Some(resize_u8_area(g8.as_raw(), sw, sh, dw, dh))
}

/// Decodes a single-channel 16-bit dual-pixel plane PNG/TIFF resized to `(dw, dh)`.
pub fn decode_gray_u16(bytes: &[u8], dw: usize, dh: usize) -> Result<Vec<u16>, SkipReason> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|_| SkipReason::CorruptImage)?;
    let img = reader.decode().map_err(|_| SkipReason::CorruptImage)?;
    let g16 = img.to_luma16();
    let (sw, sh) = (g16.width() as usize, g16.height() as usize);
    check_dims(sw, sh, SkipReason::CorruptImage)?;
    Ok(resize_u16_area(g16.as_raw(), sw, sh, dw, dh))
}

/// Decodes a Google DPMVD confidence EXR (`[0, 1]`) into `u8` `[0, 255]`.
pub fn decode_conf_exr_u8(bytes: &[u8], dw: usize, dh: usize) -> Option<Vec<u8>> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .ok()?;
    let img = reader.decode().ok()?;
    let rgb = img.to_rgb32f();
    let (sw, sh) = (rgb.width() as usize, rgb.height() as usize);
    if sw == 0 || sh == 0 {
        return None;
    }
    let raw = rgb.as_raw();
    let mut out = vec![0u8; dw * dh];
    for y in 0..dh {
        let sy = ((y * sh) / dh).min(sh - 1);
        for x in 0..dw {
            let sx = ((x * sw) / dw).min(sw - 1);
            let v = raw[(sy * sw + sx) * 3];
            out[y * dw + x] = if v.is_finite() {
                (v.clamp(0.0, 1.0) * 255.0).round() as u8
            } else {
                0
            };
        }
    }
    Some(out)
}
