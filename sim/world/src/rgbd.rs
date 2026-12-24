//! Real RGB-D scene loader (PNG + raw IEEE-754 LE `f32` metric depth), IEC 61966-2-1 sRGB
//! linearization, specular inverse-tonemap / multi-exposure-bracket boost, and padded
//! [`LayeredScenePatch`] extraction (including front-to-back occluded `fg_busy_bg` composition).

use crate::manifest::{CiFixture, DataManifest, DatasetSplit, PdafZoneTag, RgbdSceneEntry};
use gr_fw::OpticsSpec;
use gr_sim_camera::{LayeredScenePatch, OccludedPatchInput, PatchGeometry};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use thiserror::Error;

/// Expected raw depth format token in `data/manifest.json`.
pub const DEPTH_FORMAT_F32_LE: &str = "ieee754_f32_le_row_major_meters_nan_invalid";
/// Expected sRGB transfer function token in `data/manifest.json`.
pub const TRANSFER_SRGB: &str = "srgb_iec61966_2_1";
/// Default linear specular threshold matching `manifest.json` (`sRGB 242/255 ≈ 0.88792`).
pub const DEFAULT_SPECULAR_THRESHOLD_LINEAR: f64 = 0.88792;
/// Minimum depth gap (meters) to compose a real `background_roi` behind a masked `target_roi`
/// on `fg_busy_bg` / `strong_backlight` scenes.
const MIN_OCCLUSION_GAP_M: f64 = 1.0;

#[derive(Debug, Error)]
pub enum RgbdError {
    #[error("I/O error reading {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("PNG decode error for {path}: {source}")]
    PngDecode {
        path: String,
        #[source]
        source: png::DecodingError,
    },
    #[error("PNG encode error for {path}: {source}")]
    PngEncode {
        path: String,
        #[source]
        source: png::EncodingError,
    },
    #[error("unsupported transfer function {0:?} (expected {TRANSFER_SRGB:?})")]
    UnsupportedTransfer(String),
    #[error("unsupported depth format {0:?} (expected {DEPTH_FORMAT_F32_LE:?})")]
    UnsupportedDepthFormat(String),
    #[error("image dimensions mismatch for {id}: expected {exp_w}x{exp_h}, got {got_w}x{got_h}")]
    DimensionMismatch {
        id: String,
        exp_w: u32,
        exp_h: u32,
        got_w: u32,
        got_h: u32,
    },
    #[error(
        "generated CI fixture {kind} SHA-256 mismatch for {id}: expected {expected}, got {actual}"
    )]
    FixtureChecksumMismatch {
        id: String,
        kind: &'static str,
        expected: String,
        actual: String,
    },
    #[error("depth byte length mismatch for {id}: expected {expected}, got {actual}")]
    DepthSizeMismatch {
        id: String,
        expected: usize,
        actual: usize,
    },
    #[error("unsupported PNG color layout for {path}: {color:?} / {bits:?}")]
    UnsupportedPngLayout {
        path: String,
        color: png::ColorType,
        bits: png::BitDepth,
    },
    #[error("missing cached RGB-D file {path} (run `python3 data/fetch_and_verify.py`)")]
    MissingCacheFile { path: String },
}

/// Exact IEC 61966-2-1 sRGB byte -> scene-linear `[0, 1]` conversion.
#[inline]
pub fn srgb_u8_to_linear(v: u8) -> f32 {
    let c = f64::from(v) / 255.0;
    let lin = if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    };
    lin as f32
}

/// Exact IEC 61966-2-1 scene-linear `[0, 1]` -> clamped sRGB byte conversion.
#[inline]
pub fn linear_to_srgb_u8(lin: f32) -> u8 {
    let c = f64::from(lin).clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

fn build_srgb_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = srgb_u8_to_linear(i as u8);
    }
    lut
}

/// Applies Rec. 709 luminance weighting and a `C^1`-smooth quadratic specular inverse-tonemap /
/// multi-exposure-bracket boost above `threshold` (reaching exact `boost` at linear `1.0`).
#[inline]
pub fn apply_specular_boost(rgb: [f32; 3], threshold: f32, boost: f32) -> ([f32; 3], f32) {
    let y = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    if boost > 1.0 && y > threshold && threshold < 1.0 {
        let t = ((y - threshold) / (1.0 - threshold)).clamp(0.0, 1.0);
        let gain = 1.0 + (boost - 1.0) * t * t;
        ([rgb[0] * gain, rgb[1] * gain, rgb[2] * gain], y * gain)
    } else {
        (rgb, y)
    }
}

/// Deterministic 64-bit FNV-1a hash of a scene identifier (used for balanced L/R occlusion side
/// and reproducible per-scene trial seeds).
pub fn fnv1a_64(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in s.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[inline]
fn reflect_101(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = (2 * (len - 1)) as isize;
    let m = idx.rem_euclid(period) as usize;
    if m < len {
        m
    } else {
        (period as usize) - m
    }
}

struct DecodedRgbd {
    w: usize,
    h: usize,
    rgb_bytes: Vec<u8>,
    channels: usize,
    depth_m: Vec<f32>,
}

fn decode_png_u8(
    id: &str,
    img_path: &Path,
    exp_w: u32,
    exp_h: u32,
) -> Result<(Vec<u8>, usize), RgbdError> {
    if !img_path.is_file() {
        return Err(RgbdError::MissingCacheFile {
            path: img_path.display().to_string(),
        });
    }

    let file = File::open(img_path).map_err(|source| RgbdError::Io {
        path: img_path.display().to_string(),
        source,
    })?;
    let mut decoder = png::Decoder::new(BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(|source| RgbdError::PngDecode {
        path: img_path.display().to_string(),
        source,
    })?;
    let hdr = reader.info();
    if hdr.width != exp_w || hdr.height != exp_h {
        return Err(RgbdError::DimensionMismatch {
            id: id.to_owned(),
            exp_w,
            exp_h,
            got_w: hdr.width,
            got_h: hdr.height,
        });
    }
    let buf_len = reader
        .output_buffer_size()
        .ok_or_else(|| RgbdError::DimensionMismatch {
            id: id.to_owned(),
            exp_w,
            exp_h,
            got_w: hdr.width,
            got_h: hdr.height,
        })?;
    let mut buf = vec![0u8; buf_len];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|source| RgbdError::PngDecode {
            path: img_path.display().to_string(),
            source,
        })?;
    buf.truncate(info.buffer_size());

    if info.width != exp_w || info.height != exp_h {
        return Err(RgbdError::DimensionMismatch {
            id: id.to_owned(),
            exp_w,
            exp_h,
            got_w: info.width,
            got_h: info.height,
        });
    }
    let channels = match (info.color_type, info.bit_depth) {
        (png::ColorType::Grayscale, png::BitDepth::Eight) => 1,
        (png::ColorType::GrayscaleAlpha, png::BitDepth::Eight) => 2,
        (png::ColorType::Rgb, png::BitDepth::Eight) => 3,
        (png::ColorType::Rgba, png::BitDepth::Eight) => 4,
        (color, bits) => {
            return Err(RgbdError::UnsupportedPngLayout {
                path: img_path.display().to_string(),
                color,
                bits,
            });
        }
    };
    Ok((buf, channels))
}

/// Decodes a PNG image of expected dimensions `exp_w x exp_h` into interleaved row-major `RGB8`.
pub fn load_png_rgb8(
    id: &str,
    img_path: &Path,
    exp_w: u32,
    exp_h: u32,
) -> Result<Vec<u8>, RgbdError> {
    let (buf, channels) = decode_png_u8(id, img_path, exp_w, exp_h)?;
    if channels == 3 {
        return Ok(buf);
    }
    let n_px = (exp_w as usize) * (exp_h as usize);
    let mut rgb = Vec::with_capacity(n_px * 3);
    for i in 0..n_px {
        let bi = i * channels;
        if channels <= 2 {
            let g = buf[bi];
            rgb.extend_from_slice(&[g, g, g]);
        } else {
            rgb.extend_from_slice(&[buf[bi], buf[bi + 1], buf[bi + 2]]);
        }
    }
    Ok(rgb)
}

fn decode_rgbd_files(
    id: &str,
    img_path: &Path,
    depth_path: &Path,
    exp_w: u32,
    exp_h: u32,
    depth_bounds_m: [f64; 2],
) -> Result<DecodedRgbd, RgbdError> {
    if !img_path.is_file() {
        return Err(RgbdError::MissingCacheFile {
            path: img_path.display().to_string(),
        });
    }
    if !depth_path.is_file() {
        return Err(RgbdError::MissingCacheFile {
            path: depth_path.display().to_string(),
        });
    }
    let (buf, channels) = decode_png_u8(id, img_path, exp_w, exp_h)?;

    let raw_depth = fs::read(depth_path).map_err(|source| RgbdError::Io {
        path: depth_path.display().to_string(),
        source,
    })?;
    let n_px = (exp_w as usize) * (exp_h as usize);
    let expected = n_px * 4;
    if raw_depth.len() != expected {
        return Err(RgbdError::DepthSizeMismatch {
            id: id.to_owned(),
            expected,
            actual: raw_depth.len(),
        });
    }
    let d_lo = depth_bounds_m[0] as f32;
    let d_hi = depth_bounds_m[1] as f32;
    let mut depth_m = Vec::with_capacity(n_px);
    let (chunks, _) = raw_depth.as_chunks::<4>();
    for &chunk in chunks {
        let v = f32::from_le_bytes(chunk);
        if v.is_finite() && v >= d_lo && v <= d_hi {
            depth_m.push(v);
        } else {
            depth_m.push(f32::NAN);
        }
    }

    Ok(DecodedRgbd {
        w: exp_w as usize,
        h: exp_h as usize,
        rgb_bytes: buf,
        channels,
        depth_m,
    })
}

#[derive(Debug, Clone)]
struct CanvasPlane {
    luma: Vec<f32>,
    depth_m: Vec<f32>,
    /// Optional planar `[R, G, B]` linear radiance (populated only when `keep_rgb == true`).
    rgb: Option<[Vec<f32>; 3]>,
}

struct CropSpec {
    src_anchor: (isize, isize),
    dst_anchor: (isize, isize),
    spec_threshold: f32,
    spec_boost: f32,
    keep_rgb: bool,
}

fn crop_plane(
    src: &DecodedRgbd,
    geom: &PatchGeometry,
    lut: &[f32; 256],
    cs: &CropSpec,
) -> CanvasPlane {
    let cw = geom.canvas_w();
    let ch = geom.canvas_h();
    let n = cw * ch;
    let mut luma = vec![0.0f32; n];
    let mut depth_m = vec![f32::NAN; n];
    let mut rgb = cs
        .keep_rgb
        .then(|| [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]]);

    let ox = cs.src_anchor.0 - cs.dst_anchor.0;
    let oy = cs.src_anchor.1 - cs.dst_anchor.1;
    for py in 0..ch {
        let sy = reflect_101(oy + py as isize, src.h);
        let row_off = sy * src.w;
        for px in 0..cw {
            let sx = reflect_101(ox + px as isize, src.w);
            let si = row_off + sx;
            let bi = si * src.channels;
            let lin = if src.channels <= 2 {
                let g = lut[src.rgb_bytes[bi] as usize];
                [g, g, g]
            } else {
                [
                    lut[src.rgb_bytes[bi] as usize],
                    lut[src.rgb_bytes[bi + 1] as usize],
                    lut[src.rgb_bytes[bi + 2] as usize],
                ]
            };
            let (boosted, y) = apply_specular_boost(lin, cs.spec_threshold, cs.spec_boost);
            let di = py * cw + px;
            luma[di] = y;
            depth_m[di] = src.depth_m[si];
            if let Some(ref mut planes) = rgb {
                planes[0][di] = boosted[0];
                planes[1][di] = boosted[1];
                planes[2][di] = boosted[2];
            }
        }
    }
    CanvasPlane { luma, depth_m, rgb }
}

fn median_valid_depth(
    depth_m: &[f32],
    geom: &PatchGeometry,
    rect_roi: [usize; 4],
    fallback: f64,
) -> f64 {
    let cw = geom.canvas_w();
    let px = geom.pad_x();
    let py = geom.pad_y();
    let [x0, y0, x1, y1] = rect_roi;
    let mut vals = Vec::with_capacity((x1 - x0) * (y1 - y0));
    for ry in y0..y1 {
        let row = &depth_m[(py + ry) * cw..];
        for rx in x0..x1 {
            let v = row[px + rx];
            if v.is_finite() && v > 0.0 {
                vals.push(v);
            }
        }
    }
    if vals.is_empty() {
        return fallback;
    }
    vals.sort_by(f32::total_cmp);
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        f64::from(vals[mid])
    } else {
        0.5 * (f64::from(vals[mid - 1]) + f64::from(vals[mid]))
    }
}

#[derive(Debug, Clone)]
enum PatchPayload {
    Single(CanvasPlane),
    Occluded {
        fg: CanvasPlane,
        fg_mask: Vec<bool>,
        bg: CanvasPlane,
    },
}

/// Camera-body-independent extracted RGB-D AF patch (loaded once from disk, then reused across
/// GR III `KB588`, GR IIIx `KB609`, and GR IV `KB636`).
///
/// Oracle fields (`subject_depth_m`, `bg_depth_m`, `regime_tags`, `split`, `subject_rect_roi`)
/// stay strictly inside `sim/world` and `sim/eval`; `af/core` cannot depend on this crate.
#[derive(Debug, Clone)]
pub struct RgbdPatchData {
    pub id: String,
    pub dataset: String,
    pub split: Option<DatasetSplit>,
    pub geom: PatchGeometry,
    pub roi_bbox_norm: [f64; 4],
    pub pdaf_zone: PdafZoneTag,
    /// Median valid depth (m) of the rendered foreground subject rectangle (oracle only).
    pub subject_depth_m: f64,
    /// Original `manifest.json` `subject_depth_m` (oracle only).
    pub manifest_subject_depth_m: f64,
    /// Distracting background plane depth (m) when present (oracle only).
    pub bg_depth_m: Option<f64>,
    /// Whether this patch was composed as a masked real `target_roi` occluding a complete real
    /// `background_roi` canvas from the same scene.
    pub is_occluded_composite: bool,
    /// ROI-relative `[x0, y0, x1, y1]` foreground rectangle for rendered-image MTF50 scoring.
    pub subject_rect_roi: [usize; 4],
    pub regime_tags: Vec<String>,
    pub specular_boost_linear: f64,
    /// Peak scene-linear luminance inside the active ROI after specular boost.
    pub roi_peak_linear_luma: f32,
    payload: PatchPayload,
}

impl RgbdPatchData {
    /// Builds a body-specific front-to-back [`LayeredScenePatch`] for `optics`.
    pub fn build_layered_patch(&self, optics: OpticsSpec) -> LayeredScenePatch {
        match &self.payload {
            PatchPayload::Single(p) => {
                LayeredScenePatch::from_rgbd(&p.luma, &p.depth_m, self.geom, optics)
            }
            PatchPayload::Occluded { fg, fg_mask, bg } => LayeredScenePatch::from_occluded_fg_bg(
                OccludedPatchInput {
                    fg_luma: &fg.luma,
                    fg_depth_m: &fg.depth_m,
                    fg_mask,
                    bg_luma: &bg.luma,
                    bg_depth_m: &bg.depth_m,
                },
                self.geom,
                optics,
            ),
        }
    }

    /// Renders a noiseless `roi_w * roi_h` interleaved sRGB8 image (requires `keep_rgb = true`,
    /// otherwise replicates luminance) scaled by `exposure_gain` for diagnostic visualization.
    pub fn render_roi_srgb(
        &self,
        optics: OpticsSpec,
        z_lens_um: f64,
        aperture_f: f64,
        exposure_gain: f32,
    ) -> Vec<u8> {
        let n = self.geom.roi_w * self.geom.roi_h;
        let chans: [Vec<f32>; 3] = match &self.payload {
            PatchPayload::Single(p) => match &p.rgb {
                Some(rgb) => std::array::from_fn(|c| {
                    LayeredScenePatch::from_rgbd(&rgb[c], &p.depth_m, self.geom, optics)
                        .render_roi_full(z_lens_um, aperture_f)
                }),
                None => {
                    let y = self
                        .build_layered_patch(optics)
                        .render_roi_full(z_lens_um, aperture_f);
                    [y.clone(), y.clone(), y]
                }
            },
            PatchPayload::Occluded { fg, fg_mask, bg } => match (&fg.rgb, &bg.rgb) {
                (Some(fr), Some(br)) => std::array::from_fn(|c| {
                    LayeredScenePatch::from_occluded_fg_bg(
                        OccludedPatchInput {
                            fg_luma: &fr[c],
                            fg_depth_m: &fg.depth_m,
                            fg_mask,
                            bg_luma: &br[c],
                            bg_depth_m: &bg.depth_m,
                        },
                        self.geom,
                        optics,
                    )
                    .render_roi_full(z_lens_um, aperture_f)
                }),
                _ => {
                    let y = self
                        .build_layered_patch(optics)
                        .render_roi_full(z_lens_um, aperture_f);
                    [y.clone(), y.clone(), y]
                }
            },
        };
        let [rc, gc, bc] = &chans;
        let mut out = Vec::with_capacity(n * 3);
        for ((&r, &g), &b) in rc.iter().zip(gc).zip(bc).take(n) {
            out.push(linear_to_srgb_u8(r * exposure_gain));
            out.push(linear_to_srgb_u8(g * exposure_gain));
            out.push(linear_to_srgb_u8(b * exposure_gain));
        }
        out
    }

    pub fn has_regime(&self, tag: &str) -> bool {
        self.regime_tags.iter().any(|t| t == tag)
    }
}

fn roi_peak_luma(payload: &PatchPayload, geom: &PatchGeometry) -> f32 {
    let cw = geom.canvas_w();
    let px = geom.pad_x();
    let py = geom.pad_y();
    let mut peak = 0.0f32;
    for ry in 0..geom.roi_h {
        for rx in 0..geom.roi_w {
            let i = (py + ry) * cw + (px + rx);
            let v = match payload {
                PatchPayload::Single(p) => p.luma[i],
                PatchPayload::Occluded { fg, fg_mask, bg } => {
                    if fg_mask[i] {
                        fg.luma[i]
                    } else {
                        bg.luma[i]
                    }
                }
            };
            if v > peak {
                peak = v;
            }
        }
    }
    peak
}

/// Loads one standardized RGB-D scene from `data_dir` and extracts its padded AF ROI patch.
pub fn load_rgbd_scene_patch(
    data_dir: &Path,
    entry: &RgbdSceneEntry,
    depth_bounds_m: [f64; 2],
    geom: PatchGeometry,
    keep_rgb: bool,
) -> Result<RgbdPatchData, RgbdError> {
    if entry.radiance_metadata.transfer_function != TRANSFER_SRGB {
        return Err(RgbdError::UnsupportedTransfer(
            entry.radiance_metadata.transfer_function.clone(),
        ));
    }
    if entry.depth_format != DEPTH_FORMAT_F32_LE {
        return Err(RgbdError::UnsupportedDepthFormat(
            entry.depth_format.clone(),
        ));
    }

    let decoded = decode_rgbd_files(
        &entry.id,
        &data_dir.join(&entry.image_path),
        &data_dir.join(&entry.depth_path),
        entry.width,
        entry.height,
        depth_bounds_m,
    )?;
    let lut = build_srgb_lut();
    let spec_thr = entry.radiance_metadata.specular_threshold_linear as f32;
    let spec_boost = entry.radiance_metadata.specular_boost_linear.max(1.0) as f32;

    let [tx0, ty0, tx1, ty1] = entry.target_roi.bbox_xyxy_px;
    let t_cx = ((tx0 + tx1) / 2) as isize;
    let t_cy = ((ty0 + ty1) / 2) as isize;
    let t_w = (tx1 - tx0) as usize;
    let t_h = (ty1 - ty0) as usize;

    let cw = geom.canvas_w();
    let ch = geom.canvas_h();
    let px = geom.pad_x();
    let py = geom.pad_y();
    let rw = geom.roi_w;
    let rh = geom.roi_h;

    let want_occluded = (entry.has_regime("fg_busy_bg") || entry.has_regime("strong_backlight"))
        && entry
            .background_roi
            .as_ref()
            .is_some_and(|bg| bg.depth_gap_m >= MIN_OCCLUSION_GAP_M);

    let (payload, subject_rect_roi, subject_depth_m, bg_depth_m, is_occluded_composite) =
        if want_occluded {
            let bg_roi = entry.background_roi.as_ref().expect("checked is_some_and");
            let [bx0, by0, bx1, by1] = bg_roi.bbox_xyxy_px;
            let b_cx = ((bx0 + bx1) / 2) as isize;
            let b_cy = ((by0 + by1) / 2) as isize;

            // Alternate foreground side deterministically by scene ID so no controller can
            // exploit a fixed left/right tile bias (41.7% FG, 58.3% BG, real occlusion edge).
            let fg_on_left = (fnv1a_64(&entry.id) & 1) == 0;
            let fg_w = ((rw * 5) / 12).clamp(16, rw - 16);
            let (fg_dst_x, bg_dst_x, subj_rect, bg_rect) = if fg_on_left {
                (
                    (px + fg_w / 2) as isize,
                    (px + fg_w + (rw - fg_w) / 2) as isize,
                    [0, 0, fg_w.saturating_sub(4).max(8), rh],
                    [fg_w + 4, 0, rw, rh],
                )
            } else {
                let split_x = rw - fg_w;
                (
                    (px + split_x + fg_w / 2) as isize,
                    (px + split_x / 2) as isize,
                    [(split_x + 4).min(rw - 8), 0, rw, rh],
                    [0, 0, split_x.saturating_sub(4).max(8), rh],
                )
            };
            let dst_y = (py + rh / 2) as isize;

            let mut fg = crop_plane(
                &decoded,
                &geom,
                &lut,
                &CropSpec {
                    src_anchor: (t_cx, t_cy),
                    dst_anchor: (fg_dst_x, dst_y),
                    spec_threshold: spec_thr,
                    spec_boost,
                    keep_rgb,
                },
            );
            let mut bg = crop_plane(
                &decoded,
                &geom,
                &lut,
                &CropSpec {
                    src_anchor: (b_cx, b_cy),
                    dst_anchor: (bg_dst_x, dst_y),
                    spec_threshold: spec_thr,
                    spec_boost,
                    keep_rgb,
                },
            );

            // Keep stray outlier pixels in the padded crop strictly ordered across the real
            // midpoint plane so the foreground occluder never inverts behind the background.
            let mid_d = (0.5 * (entry.subject_depth_m + bg_roi.bg_depth_m)) as f32;
            for d in &mut fg.depth_m {
                if d.is_finite() && *d > mid_d {
                    *d = mid_d;
                }
            }
            for d in &mut bg.depth_m {
                if d.is_finite() && *d < mid_d {
                    *d = mid_d;
                }
            }

            let mut fg_mask = vec![false; cw * ch];
            let cut_x = if fg_on_left {
                px + fg_w
            } else {
                px + rw - fg_w
            };
            for cy in 0..ch {
                let row = &mut fg_mask[cy * cw..(cy + 1) * cw];
                if fg_on_left {
                    row[..cut_x].fill(true);
                } else {
                    row[cut_x..].fill(true);
                }
            }

            let sd = median_valid_depth(&fg.depth_m, &geom, subj_rect, entry.subject_depth_m);
            let bd = median_valid_depth(&bg.depth_m, &geom, bg_rect, bg_roi.bg_depth_m);
            (
                PatchPayload::Occluded { fg, fg_mask, bg },
                subj_rect,
                sd,
                Some(bd),
                true,
            )
        } else {
            let plane = crop_plane(
                &decoded,
                &geom,
                &lut,
                &CropSpec {
                    src_anchor: (t_cx, t_cy),
                    dst_anchor: ((px + rw / 2) as isize, (py + rh / 2) as isize),
                    spec_threshold: spec_thr,
                    spec_boost,
                    keep_rgb,
                },
            );
            let sw = t_w.min(rw).max(16).min(rw);
            let sh = t_h.min(rh).max(16).min(rh);
            let sx0 = (rw - sw) / 2;
            let sy0 = (rh - sh) / 2;
            let subj_rect = [sx0, sy0, sx0 + sw, sy0 + sh];
            let sd = median_valid_depth(&plane.depth_m, &geom, subj_rect, entry.subject_depth_m);
            (PatchPayload::Single(plane), subj_rect, sd, None, false)
        };

    let roi_peak_linear_luma = roi_peak_luma(&payload, &geom);
    Ok(RgbdPatchData {
        id: entry.id.clone(),
        dataset: entry.dataset.clone(),
        split: Some(entry.split),
        geom,
        roi_bbox_norm: entry.target_roi.bbox_xyxy_norm,
        pdaf_zone: entry.target_roi.pdaf_zone,
        subject_depth_m,
        manifest_subject_depth_m: entry.subject_depth_m,
        bg_depth_m,
        is_occluded_composite,
        subject_rect_roi,
        regime_tags: entry.regime_tags.clone(),
        specular_boost_linear: f64::from(spec_boost),
        roi_peak_linear_luma,
        payload,
    })
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn create_unique_temp_dir(prefix: &str, seq: &AtomicU64) -> Result<PathBuf, RgbdError> {
    let base = std::env::temp_dir();
    let pid = std::process::id();
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    for attempt in 0..64u32 {
        let n = seq.fetch_add(1, Ordering::Relaxed);
        let cand = base.join(format!("{prefix}_{pid}_{nanos:x}_{n}"));
        match builder.create(&cand) {
            Ok(()) => return Ok(cand),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && attempt < 63 => continue,
            Err(source) => {
                return Err(RgbdError::Io {
                    path: cand.display().to_string(),
                    source,
                });
            }
        }
    }
    unreachable!("loop returns on attempt 63")
}

/// Synthesizes the canonical deterministic 64x64 CC0-1.0 `fixture_smoke_64x64` RGB8 +
/// IEEE-754 LE `f32` depth buffers (matching `data/fetch_and_verify.py::_generate_ci_fixture`):
/// 2-px vertical-stripe 4.0 m background, 16x16 two-tone 1.5 m foreground at `[24, 24, 40, 40]`,
/// 2x2 white specular at `[51, 9, 53, 11]`, and 4 canonical quiet-NaN corner pixels.
fn synthesize_smoke_64x64() -> (Vec<u8>, Vec<u8>) {
    const W: usize = 64;
    const H: usize = 64;
    let mut rgb = Vec::with_capacity(W * H * 3);
    let mut depth = Vec::with_capacity(W * H * 4);
    for y in 0..H {
        for x in 0..W {
            let px: [u8; 3] = if (9..=10).contains(&y) && (51..=52).contains(&x) {
                [255, 255, 255]
            } else if (24..40).contains(&y) && (24..32).contains(&x) {
                [160, 110, 80]
            } else if (24..40).contains(&y) && (32..40).contains(&x) {
                [70, 95, 140]
            } else if (x / 2) % 2 == 0 {
                [210, 210, 210]
            } else {
                [45, 45, 45]
            };
            rgb.extend_from_slice(&px);

            let d_bytes = if (x == 0 || x == W - 1) && (y == 0 || y == H - 1) {
                0x7fc0_0000u32.to_le_bytes()
            } else if (24..40).contains(&y) && (24..40).contains(&x) {
                1.5f32.to_le_bytes()
            } else {
                4.0f32.to_le_bytes()
            };
            depth.extend_from_slice(&d_bytes);
        }
    }
    (rgb, depth)
}

/// Inputs for extracting a padded [`RgbdPatchData`] from an in-memory `RGB8` image paired with a
/// per-pixel metric depth map (used by the closed-loop vision->AF benchmark and offline tests).
pub struct PlanarPatchInput<'a> {
    pub id: &'a str,
    pub dataset: &'a str,
    pub split: Option<DatasetSplit>,
    pub rgb8: &'a [u8],
    pub depth_m: &'a [f32],
    pub width: usize,
    pub height: usize,
    pub center_norm: [f64; 2],
    pub geom: PatchGeometry,
    pub pdaf_zone: PdafZoneTag,
    pub subject_depth_m: f64,
    pub bg_depth_m: Option<f64>,
    pub regime_tags: &'a [String],
}

/// Extracts a padded [`RgbdPatchData`] centered on `center_norm` (clamped so the active ROI stays
/// inside `[0, 1]^2` when the image is at least `roi_w x roi_h`) from interleaved sRGB `RGB8` and
/// a row-major metric depth map (meters).
pub fn build_planar_patch(input: &PlanarPatchInput<'_>) -> RgbdPatchData {
    let w = input.width.max(1);
    let h = input.height.max(1);
    let n_px = w * h;
    assert_eq!(input.rgb8.len(), n_px * 3, "rgb8 length must equal w*h*3");
    assert_eq!(input.depth_m.len(), n_px, "depth_m length must equal w*h");

    let geom = input.geom;
    let cx = (input.center_norm[0].clamp(0.0, 1.0) * (w as f64)).round() as isize;
    let cy = (input.center_norm[1].clamp(0.0, 1.0) * (h as f64)).round() as isize;
    let x0 = if w >= geom.roi_w {
        (cx - (geom.roi_w as isize) / 2).clamp(0, (w - geom.roi_w) as isize)
    } else {
        0
    };
    let y0 = if h >= geom.roi_h {
        (cy - (geom.roi_h as isize) / 2).clamp(0, (h - geom.roi_h) as isize)
    } else {
        0
    };
    let roi_bbox_norm = [
        (x0 as f64 / w as f64).clamp(0.0, 1.0),
        (y0 as f64 / h as f64).clamp(0.0, 1.0),
        ((x0 as usize + geom.roi_w).min(w) as f64 / w as f64).clamp(0.0, 1.0),
        ((y0 as usize + geom.roi_h).min(h) as f64 / h as f64).clamp(0.0, 1.0),
    ];

    let lut = build_srgb_lut();
    let cw = geom.canvas_w();
    let ch = geom.canvas_h();
    let pad_x = geom.pad_x();
    let pad_y = geom.pad_y();
    let mut luma = vec![0.0f32; cw * ch];
    let mut depth_m = vec![f32::NAN; cw * ch];
    let ox = x0 - pad_x as isize;
    let oy = y0 - pad_y as isize;
    let mut peak = 0.0f32;
    for py in 0..ch {
        let sy = reflect_101(oy + py as isize, h);
        let row_off = sy * w;
        let in_y = py >= pad_y && py < pad_y + geom.roi_h;
        for px in 0..cw {
            let sx = reflect_101(ox + px as isize, w);
            let si = row_off + sx;
            let bi = si * 3;
            let lin = [
                lut[input.rgb8[bi] as usize],
                lut[input.rgb8[bi + 1] as usize],
                lut[input.rgb8[bi + 2] as usize],
            ];
            let (_, y) = apply_specular_boost(lin, DEFAULT_SPECULAR_THRESHOLD_LINEAR as f32, 1.0);
            let di = py * cw + px;
            luma[di] = y;
            depth_m[di] = input.depth_m[si];
            if in_y && px >= pad_x && px < pad_x + geom.roi_w && y > peak {
                peak = y;
            }
        }
    }

    RgbdPatchData {
        id: input.id.to_owned(),
        dataset: input.dataset.to_owned(),
        split: input.split,
        geom,
        roi_bbox_norm,
        pdaf_zone: input.pdaf_zone,
        subject_depth_m: input.subject_depth_m,
        manifest_subject_depth_m: input.subject_depth_m,
        bg_depth_m: input.bg_depth_m,
        is_occluded_composite: false,
        subject_rect_roi: [0, 0, geom.roi_w, geom.roi_h],
        regime_tags: input.regime_tags.to_vec(),
        specular_boost_linear: 1.0,
        roi_peak_linear_luma: peak,
        payload: PatchPayload::Single(CanvasPlane {
            luma,
            depth_m,
            rgb: None,
        }),
    }
}

/// Returns the deterministic interleaved `RGB8` bytes (`64 * 64 * 3`) of `fixture_smoke_64x64`.
pub fn ci_fixture_rgb8_64x64() -> Vec<u8> {
    synthesize_smoke_64x64().0
}

/// Deterministically generates the offline 64x64 CI RGB-D smoke fixture (`fixture_smoke_64x64`)
/// into a temporary directory under `$TMPDIR`, verifies its `rgb_sha256` and `depth_sha256`
/// against `manifest.ci_fixture`, and round-trips it through the PNG + `.depth.f32` disk loader
/// without touching `data/cache/` or requiring any checked-in binary files.
pub fn load_ci_fixture_patch(
    manifest: &DataManifest,
    geom: PatchGeometry,
) -> Result<RgbdPatchData, RgbdError> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let fx: &CiFixture = &manifest.ci_fixture;
    if fx.depth_format != DEPTH_FORMAT_F32_LE {
        return Err(RgbdError::UnsupportedDepthFormat(fx.depth_format.clone()));
    }
    if fx.width != 64 || fx.height != 64 {
        return Err(RgbdError::DimensionMismatch {
            id: fx.id.clone(),
            exp_w: 64,
            exp_h: 64,
            got_w: fx.width,
            got_h: fx.height,
        });
    }
    let (rgb, depth) = synthesize_smoke_64x64();
    let depth_sha = hex::encode(Sha256::digest(&depth));
    if depth_sha != fx.depth_sha256 {
        return Err(RgbdError::FixtureChecksumMismatch {
            id: fx.id.clone(),
            kind: "depth",
            expected: fx.depth_sha256.clone(),
            actual: depth_sha,
        });
    }

    let tmp_dir = create_unique_temp_dir("gr_ci_fixture", &SEQ)?;
    let _guard = TempDirGuard(tmp_dir.clone());
    let png_path = tmp_dir.join("smoke_64x64.png");
    let depth_path = tmp_dir.join("smoke_64x64.depth.f32");
    write_rgb_png(&png_path, fx.width, fx.height, &rgb)?;
    fs::write(&depth_path, &depth).map_err(|source| RgbdError::Io {
        path: depth_path.display().to_string(),
        source,
    })?;

    let decoded = decode_rgbd_files(
        &fx.id,
        &png_path,
        &depth_path,
        fx.width,
        fx.height,
        manifest.depth_validity_bounds_m,
    )?;
    let rgb_sha = hex::encode(Sha256::digest(&decoded.rgb_bytes));
    if rgb_sha != fx.rgb_sha256 {
        return Err(RgbdError::FixtureChecksumMismatch {
            id: fx.id.clone(),
            kind: "rgb",
            expected: fx.rgb_sha256.clone(),
            actual: rgb_sha,
        });
    }
    let lut = build_srgb_lut();
    let [tx0, ty0, tx1, ty1] = fx.target_roi_xyxy_px;
    let t_cx = ((tx0 + tx1) / 2) as isize;
    let t_cy = ((ty0 + ty1) / 2) as isize;
    let t_w = (tx1 - tx0) as usize;
    let t_h = (ty1 - ty0) as usize;
    let plane = crop_plane(
        &decoded,
        &geom,
        &lut,
        &CropSpec {
            src_anchor: (t_cx, t_cy),
            dst_anchor: (
                (geom.pad_x() + geom.roi_w / 2) as isize,
                (geom.pad_y() + geom.roi_h / 2) as isize,
            ),
            spec_threshold: DEFAULT_SPECULAR_THRESHOLD_LINEAR as f32,
            spec_boost: fx.specular_boost_linear.max(1.0) as f32,
            keep_rgb: false,
        },
    );
    let sw = t_w.min(geom.roi_w).max(8).min(geom.roi_w);
    let sh = t_h.min(geom.roi_h).max(8).min(geom.roi_h);
    let sx0 = (geom.roi_w - sw) / 2;
    let sy0 = (geom.roi_h - sh) / 2;
    let subj_rect = [sx0, sy0, sx0 + sw, sy0 + sh];
    let sd = median_valid_depth(&plane.depth_m, &geom, subj_rect, fx.subject_depth_m);
    let payload = PatchPayload::Single(plane);
    let roi_peak_linear_luma = roi_peak_luma(&payload, &geom);
    Ok(RgbdPatchData {
        id: fx.id.clone(),
        dataset: "ci_fixture".to_owned(),
        split: None,
        geom,
        roi_bbox_norm: fx.target_roi_xyxy_norm,
        pdaf_zone: fx.target_pdaf_zone,
        subject_depth_m: sd,
        manifest_subject_depth_m: fx.subject_depth_m,
        bg_depth_m: Some(fx.background_depth_m),
        is_occluded_composite: false,
        subject_rect_roi: subj_rect,
        regime_tags: vec!["ci_fixture".to_owned()],
        specular_boost_linear: fx.specular_boost_linear.max(1.0),
        roi_peak_linear_luma,
        payload,
    })
}

/// Returns true if all 150 RGB-D scene image and depth files are present under `data_dir`.
pub fn rgbd_cache_present(data_dir: &Path, manifest: &DataManifest) -> bool {
    !manifest.rgbd_scenes.is_empty()
        && manifest.rgbd_scenes.iter().all(|e| {
            data_dir.join(&e.image_path).is_file() && data_dir.join(&e.depth_path).is_file()
        })
}

/// Writes an interleaved 8-bit sRGB buffer (`width * height * 3`) to a PNG file.
pub fn write_rgb_png(
    path: impl AsRef<Path>,
    width: u32,
    height: u32,
    rgb: &[u8],
) -> Result<(), RgbdError> {
    let path = path.as_ref();
    let file = File::create(path).map_err(|source| RgbdError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let mut enc = png::Encoder::new(BufWriter::new(file), width, height);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().map_err(|source| RgbdError::PngEncode {
        path: path.display().to_string(),
        source,
    })?;
    writer
        .write_image_data(rgb)
        .map_err(|source| RgbdError::PngEncode {
            path: path.display().to_string(),
            source,
        })?;
    writer.finish().map_err(|source| RgbdError::PngEncode {
        path: path.display().to_string(),
        source,
    })
}
