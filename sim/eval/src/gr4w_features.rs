//! Strictly observable, zero-leakage, live-pixel feature extractors and
//! `W3A+` `a7_strict_64b` billing helpers for `GR4W v2` closed-loop evaluation.
//!
//! Zero access to `z_subj`, `tol.*`, or ground-truth depth inside any model or
//! controller input (scene depth is used solely inside [`Gr4wLvScene::render`]
//! to simulate physical optical defocus blur at the current lens pulse before
//! adding calibrated sensor shot+read noise). Zero PDAF access inside
//! `SceneNet-U`, `DefocusNet-2`, or `DefocusNet-3`.

#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;

use gr_af_core::readout::{PhaseRawStrips, PHASE_U16_PEDESTAL, PHASE_U16_SCALE};
use gr_af_core::{
    correlate_raw_phase_strips, AfFrameObs, AfqwSceneSignature, BayesBeliefSnapshot, MotorDir,
    RAW_PYR_FULL,
};
use gr_sim_camera::{CalibratedExposure, SimRng};
use gr_sim_world::{
    linear_to_srgb_u8, load_png_rgb8, srgb_u8_to_linear, DatasetSplit, RgbdError, RgbdSceneEntry,
};
use sha2::{Digest, Sha256};

use crate::afqw_eval::AfqwEvalError;

/// `SceneNet-U` input spatial dimensions (`H=96, W=128, C=6`).
pub const GR4W_LV_H: usize = 96;
pub const GR4W_LV_W: usize = 128;
pub const GR4W_LV_C: usize = 6;
/// `SplitPupilNet-UT` cost-volume dimensions (`H=9, W=33, C=10`).
pub const GR4W_SP_ROWS: usize = 9;
pub const GR4W_SP_TAPS: usize = 33;
pub const GR4W_SP_CH: usize = 10;
pub const GR4W_SP_META: usize = 24;
/// `DefocusNet-U` pooled energy-map dimensions (`H=18, W=26`).
pub const GR4W_DFD_H: usize = 18;
pub const GR4W_DFD_W: usize = 26;
pub const GR4W_DFD2_CH: usize = 14;
pub const GR4W_DFD2_META: usize = 20;
pub const GR4W_DFD3_CH: usize = 22;
pub const GR4W_DFD3_META: usize = 28;
/// Ricoh DB-120 nominal battery capacity (`mWh`, `3.85 V × 1,800 mAh`).
pub const DB120_CAPACITY_MWH: f64 = 6_930.0;
/// Default NEON 9-tile `F7` raw-strip pyramid latency at `800 MHz` (`ms`).
pub const F7_NEON_FULL9_MS_800: f64 = 0.453;
/// Conservative scalar `PYR_RO_EXT` 9-tile `F7` latency at `800 MHz` (`ms`).
pub const F7_SCALAR_FULL9_MS_800: f64 = 1.730;
/// Reference `mWh` per `mJ` (`1 mWh = 3.6 J = 3,600 mJ`).
pub const MJ_TO_MWH: f64 = 1.0 / 3_600.0;

/// Precomputed 5-level linear-RGB blur pyramid (`96×128`) for simulating
/// observable defocused, noisy live-view RGB frames (never exposed to models).
pub struct Gr4wLvScene {
    blurs: [Vec<f32>; 5],
    rel_p: Vec<f32>,
    coc_per_p_lv: f32,
}

fn box_blur_rgb(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    if r == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0.0_f32; w * h * 3];
    let mut out = vec![0.0_f32; w * h * 3];
    let ri = r as isize;
    let inv = 1.0 / ((2 * r + 1) as f32);
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0_f32; 3];
            for dx in -ri..=ri {
                let sx = (x as isize + dx).clamp(0, (w - 1) as isize) as usize;
                let si = (y * w + sx) * 3;
                acc[0] += src[si];
                acc[1] += src[si + 1];
                acc[2] += src[si + 2];
            }
            let di = (y * w + x) * 3;
            tmp[di] = acc[0] * inv;
            tmp[di + 1] = acc[1] * inv;
            tmp[di + 2] = acc[2] * inv;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0_f32; 3];
            for dy in -ri..=ri {
                let sy = (y as isize + dy).clamp(0, (h - 1) as isize) as usize;
                let si = (sy * w + x) * 3;
                acc[0] += tmp[si];
                acc[1] += tmp[si + 1];
                acc[2] += tmp[si + 2];
            }
            let di = (y * w + x) * 3;
            out[di] = acc[0] * inv;
            out[di + 1] = acc[1] * inv;
            out[di + 2] = acc[2] * inv;
        }
    }
    out
}

/// Optics constants for building a [`Gr4wLvScene`].
#[derive(Debug, Clone, Copy)]
pub struct LvOptics {
    pub focal_mm: f64,
    pub af_aperture_f: f64,
    pub pixel_pitch_um: f64,
    pub um_per_pulse: f64,
    pub sensor_width_px: f64,
}

impl Gr4wLvScene {
    /// Loads a non-holdout [`RgbdSceneEntry`] (verifying `depth_sha256`).
    pub fn from_rgbd_entry(
        data_dir: &Path,
        entry: &RgbdSceneEntry,
        opt: LvOptics,
    ) -> Result<Self, AfqwEvalError> {
        if entry.split == DatasetSplit::LockedHoldout {
            return Err(AfqwEvalError::HoldoutForbidden);
        }
        if entry.depth_format != "ieee754_f32_le_row_major_meters_nan_invalid" {
            return Err(AfqwEvalError::UnsupportedDepthFormat {
                id: entry.id.clone(),
                format: entry.depth_format.clone(),
            });
        }
        let img_path = data_dir.join(&entry.image_path);
        let rgb = load_png_rgb8(&entry.id, &img_path, entry.width, entry.height)?;
        let depth_path = data_dir.join(&entry.depth_path);
        let raw_depth = fs::read(&depth_path).map_err(|source| AfqwEvalError::Io {
            path: depth_path.display().to_string(),
            source,
        })?;
        let ow = entry.width as usize;
        let oh = entry.height as usize;
        let expected = ow
            .checked_mul(oh)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| {
                AfqwEvalError::Rgbd(RgbdError::DepthSizeMismatch {
                    id: entry.id.clone(),
                    expected: usize::MAX,
                    actual: raw_depth.len(),
                })
            })?;
        if raw_depth.len() != expected {
            return Err(AfqwEvalError::Rgbd(RgbdError::DepthSizeMismatch {
                id: entry.id.clone(),
                expected,
                actual: raw_depth.len(),
            }));
        }
        let actual_sha = hex::encode(Sha256::digest(&raw_depth));
        if actual_sha != entry.depth_sha256 {
            return Err(AfqwEvalError::DepthShaMismatch {
                id: entry.id.clone(),
                expected: entry.depth_sha256.clone(),
                actual: actual_sha,
            });
        }
        let f2_um = opt.focal_mm * opt.focal_mm * 1_000.0;
        let mut lin = vec![0.0_f32; GR4W_LV_W * GR4W_LV_H * 3];
        let mut rel_p = vec![f32::NAN; GR4W_LV_W * GR4W_LV_H];
        let mut sum_p = 0.0_f64;
        let mut cnt_p = 0_usize;
        for y in 0..GR4W_LV_H {
            let y0 = (y * oh) / GR4W_LV_H;
            let y1 = (((y + 1) * oh) / GR4W_LV_H).max(y0 + 1).min(oh);
            let sy_m = (y0 + y1) / 2;
            for x in 0..GR4W_LV_W {
                let x0 = (x * ow) / GR4W_LV_W;
                let x1 = (((x + 1) * ow) / GR4W_LV_W).max(x0 + 1).min(ow);
                let mut acc = [0.0_f32; 3];
                let mut n = 0_u32;
                for sy in y0..y1 {
                    for sx in x0..x1 {
                        let si = (sy * ow + sx) * 3;
                        acc[0] += srgb_u8_to_linear(rgb[si]);
                        acc[1] += srgb_u8_to_linear(rgb[si + 1]);
                        acc[2] += srgb_u8_to_linear(rgb[si + 2]);
                        n += 1;
                    }
                }
                let inv = 1.0 / (n.max(1) as f32);
                let di = (y * GR4W_LV_W + x) * 3;
                lin[di] = acc[0] * inv;
                lin[di + 1] = acc[1] * inv;
                lin[di + 2] = acc[2] * inv;
                let sx_m = (x0 + x1) / 2;
                let dp_off = (sy_m * ow + sx_m) * 4;
                let zm = f64::from(f32::from_le_bytes([
                    raw_depth[dp_off],
                    raw_depth[dp_off + 1],
                    raw_depth[dp_off + 2],
                    raw_depth[dp_off + 3],
                ]));
                if zm.is_finite() && zm > 0.08 && zm < 80.0 {
                    let z_mm = zm * 1_000.0;
                    let dz_um = if z_mm > opt.focal_mm + 5.0 {
                        f2_um / (z_mm - opt.focal_mm)
                    } else {
                        1_640.0
                    };
                    let p = (dz_um / opt.um_per_pulse).clamp(0.0, 420.0) as f32;
                    rel_p[y * GR4W_LV_W + x] = p;
                    sum_p += f64::from(p);
                    cnt_p += 1;
                }
            }
        }
        let fill = if cnt_p > 0 {
            (sum_p / cnt_p as f64) as f32
        } else {
            20.0
        };
        for v in &mut rel_p {
            if !v.is_finite() {
                *v = fill;
            }
        }
        let b1 = box_blur_rgb(&lin, GR4W_LV_W, GR4W_LV_H, 1);
        let b2 = box_blur_rgb(&lin, GR4W_LV_W, GR4W_LV_H, 2);
        let b4 = box_blur_rgb(&lin, GR4W_LV_W, GR4W_LV_H, 4);
        let b8 = box_blur_rgb(&lin, GR4W_LV_W, GR4W_LV_H, 8);
        let px_scale = (GR4W_LV_W as f64) / opt.sensor_width_px.max(1.0);
        let coc_per_p_lv =
            ((opt.um_per_pulse / (opt.af_aperture_f * opt.pixel_pitch_um)) * px_scale) as f32;
        Ok(Self {
            blurs: [lin, b1, b2, b4, b8],
            rel_p,
            coc_per_p_lv,
        })
    }

    /// Renders an observable defocused, noisy sRGB `[0, 1]` `96×128×3` LV frame
    /// (with optional integer pixel shift `(dx, dy)` for live `U5` jitter) and
    /// returns its phase-free [`AfqwSceneSignature`].
    pub fn render_rgb01(
        &self,
        lens_rel_pulse: f32,
        true_exp: &CalibratedExposure,
        ev: f64,
        shift_xy: (isize, isize),
        rng: &mut SimRng,
        out_rgb01: &mut [f32],
    ) -> Option<AfqwSceneSignature> {
        let n = GR4W_LV_W * GR4W_LV_H;
        let mut ch = vec![0.0_f32; n];
        let mut noisy = vec![0.0_f32; n];
        let (dx, dy) = shift_xy;
        for c in 0..3 {
            for y in 0..GR4W_LV_H {
                let sy = (y as isize - dy).clamp(0, (GR4W_LV_H - 1) as isize) as usize;
                for x in 0..GR4W_LV_W {
                    let sx = (x as isize - dx).clamp(0, (GR4W_LV_W - 1) as isize) as usize;
                    let si = sy * GR4W_LV_W + sx;
                    let rad = 0.5 * (self.rel_p[si] - lens_rel_pulse).abs() * self.coc_per_p_lv;
                    let bi = if rad < 0.6 {
                        0
                    } else if rad < 1.6 {
                        1
                    } else if rad < 3.0 {
                        2
                    } else if rad < 6.0 {
                        3
                    } else {
                        4
                    };
                    ch[y * GR4W_LV_W + x] = self.blurs[bi][si * 3 + c];
                }
            }
            true_exp.sample_noisy_into(&ch, &mut noisy, 1.0, 1, rng);
            for i in 0..n {
                let u = linear_to_srgb_u8(noisy[i].clamp(0.0, 1.0));
                out_rgb01[i * 3 + c] = f32::from(u) / 255.0;
            }
        }
        let mut luma = vec![0_u8; n];
        for i in 0..n {
            let yv = 0.299 * out_rgb01[i * 3]
                + 0.587 * out_rgb01[i * 3 + 1]
                + 0.114 * out_rgb01[i * 3 + 2];
            luma[i] = (yv * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        AfqwSceneSignature::from_luma_u8(&luma, GR4W_LV_W, GR4W_LV_H, ev)
    }
}

fn percentile_mut(v: &mut [f32], q: f32) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f32::total_cmp);
    let pos = q.clamp(0.0, 1.0) * ((v.len() - 1) as f32);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(v.len() - 1);
    let t = pos - (lo as f32);
    v[lo] * (1.0 - t) + v[hi] * t
}

fn median_mut(v: &mut [f32]) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let mid = v.len() / 2;
    v.select_nth_unstable_by(mid, f32::total_cmp);
    if v.len() % 2 == 1 {
        v[mid]
    } else {
        let hi = v[mid];
        let lo = v[..mid].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        0.5 * (lo + hi)
    }
}

fn rect_mean_std(y: &[f32], w: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> (f64, f64) {
    if x1 <= x0 || y1 <= y0 {
        return (0.0, 0.0);
    }
    let n = ((x1 - x0) * (y1 - y0)) as f64;
    let mut s = 0.0_f64;
    let mut s2 = 0.0_f64;
    for r in y0..y1 {
        for c in x0..x1 {
            let v = f64::from(y[r * w + c]);
            s += v;
            s2 += v * v;
        }
    }
    let m = s / n;
    let var = (s2 / n - m * m).max(0.0);
    (m, var.sqrt())
}

/// Converts a normalized `[x0, y0, x1, y1]` ROI bounding box (as stored on
/// `PreparedRgbdScene::roi_bbox_norm`) into `[x0, y0, w, h]` expected by
/// [`make_scenenet_input`] and `Gr4wModel::infer_scene`, clamping width and
/// height to at least `0.02` to match `scenenet_u_pipeline.py`.
#[inline]
pub fn roi_xyxy_to_xywh(bbox_xyxy: [f64; 4]) -> [f32; 4] {
    let san = |v: f64, fb: f64| if v.is_finite() { v } else { fb };
    let x0 = san(bbox_xyxy[0], 0.0).clamp(0.0, 0.98);
    let y0 = san(bbox_xyxy[1], 0.0).clamp(0.0, 0.98);
    let x1 = san(bbox_xyxy[2], 1.0).clamp(0.0, 1.0);
    let y1 = san(bbox_xyxy[3], 1.0).clamp(0.0, 1.0);
    [
        x0 as f32,
        y0 as f32,
        (x1 - x0).clamp(0.02, 1.0 - x0) as f32,
        (y1 - y0).clamp(0.02, 1.0 - y0) as f32,
    ]
}

/// Observable `SceneNet-U` input packet (`[96, 128, 6]` NHWC, `obs_meta[8]`, `router_feat[32]`).
/// `roi` must be normalized `[x0, y0, w, h]` (see [`roi_xyxy_to_xywh`]).
pub fn make_scenenet_input(
    rgb01: &[f32],
    roi: [f32; 4],
    ev: f64,
    start_p_rel: f64,
    out_nhwc: &mut [f32],
) -> ([f32; 8], [f32; 32]) {
    let (h, w) = (GR4W_LV_H, GR4W_LV_W);
    let n = h * w;
    let mean = [0.485_f32, 0.456, 0.406];
    let std = [0.229_f32, 0.224, 0.225];
    let mx0 = (roi[0] * w as f32).round().clamp(0.0, (w - 1) as f32) as usize;
    let my0 = (roi[1] * h as f32).round().clamp(0.0, (h - 1) as f32) as usize;
    let mx1 = ((roi[0] + roi[2]) * w as f32)
        .round()
        .clamp((mx0 + 1) as f32, w as f32) as usize;
    let my1 = ((roi[1] + roi[3]) * h as f32)
        .round()
        .clamp((my0 + 1) as f32, h as f32) as usize;
    let sp_n = (start_p_rel - 100.0) / 150.0;
    let ev_n = (ev - 2.0) / 6.0;

    let mut y = vec![0.0_f32; n];
    let (mut sat_s, mut rb_s, mut grb_s, mut clip_s, mut shad_s) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for r in 0..h {
        for c in 0..w {
            let i = r * w + c;
            let (rv, gv, bv) = (rgb01[i * 3], rgb01[i * 3 + 1], rgb01[i * 3 + 2]);
            let o = i * GR4W_LV_C;
            out_nhwc[o] = (rv - mean[0]) / std[0];
            out_nhwc[o + 1] = (gv - mean[1]) / std[1];
            out_nhwc[o + 2] = (bv - mean[2]) / std[2];
            out_nhwc[o + 3] = if r >= my0 && r < my1 && c >= mx0 && c < mx1 {
                1.5
            } else {
                -0.5
            };
            out_nhwc[o + 4] = sp_n as f32;
            out_nhwc[o + 5] = ev_n as f32;
            let yv = 0.299 * rv + 0.587 * gv + 0.114 * bv;
            y[i] = yv;
            sat_s += f64::from(rv.max(gv).max(bv) - rv.min(gv).min(bv));
            rb_s += f64::from(rv - bv);
            grb_s += f64::from(gv - 0.5 * (rv + bv));
            if yv > 0.94 {
                clip_s += 1.0;
            }
            if yv < 0.08 {
                shad_s += 1.0;
            }
        }
    }

    let x0 = (roi[0] * w as f32).round().clamp(0.0, (w - 2) as f32) as usize;
    let y0 = (roi[1] * h as f32).round().clamp(0.0, (h - 2) as f32) as usize;
    let x1 = ((roi[0] + roi[2]) * w as f32)
        .round()
        .clamp((x0 + 2) as f32, w as f32) as usize;
    let y1 = ((roi[1] + roi[3]) * h as f32)
        .round()
        .clamp((y0 + 2) as f32, h as f32) as usize;

    let (mut gx_s, mut gy_s, mut top_g_s, mut bot_g_s) = (0.0, 0.0, 0.0, 0.0);
    for r in 0..h {
        for c in 0..(w - 1) {
            let d = f64::from((y[r * w + c + 1] - y[r * w + c]).abs());
            gx_s += d;
            if r < h / 3 {
                top_g_s += d;
            }
            if r >= 2 * h / 3 {
                bot_g_s += d;
            }
        }
    }
    for r in 0..(h - 1) {
        for c in 0..w {
            gy_s += f64::from((y[(r + 1) * w + c] - y[r * w + c]).abs());
        }
    }
    let gx_m = gx_s / ((h * (w - 1)) as f64);
    let gy_m = gy_s / (((h - 1) * w) as f64);
    let top_g = top_g_s / (((h / 3) * (w - 1)) as f64);
    let bot_g = bot_g_s / (((h - 2 * h / 3) * (w - 1)) as f64);

    let (mut rgx_s, mut rgy_s, mut rclip, mut rshad) = (0.0, 0.0, 0.0, 0.0);
    for r in y0..y1 {
        for c in x0..x1 {
            let yv = y[r * w + c];
            if yv > 0.94 {
                rclip += 1.0;
            }
            if yv < 0.08 {
                rshad += 1.0;
            }
            if c + 1 < x1 {
                rgx_s += f64::from((y[r * w + c + 1] - yv).abs());
            }
            if r + 1 < y1 {
                rgy_s += f64::from((y[(r + 1) * w + c] - yv).abs());
            }
        }
    }
    let rn = ((y1 - y0) * (x1 - x0)) as f64;
    let rgx_m = rgx_s / (((y1 - y0) * (x1 - x0 - 1)) as f64);
    let rgy_m = rgy_s / (((y1 - y0 - 1) * (x1 - x0)) as f64);

    let mut lap = Vec::with_capacity((h - 2) * (w - 2));
    for r in 1..(h - 1) {
        for c in 1..(w - 1) {
            let v = 4.0 * y[r * w + c]
                - y[(r - 1) * w + c]
                - y[(r + 1) * w + c]
                - y[r * w + c - 1]
                - y[r * w + c + 1];
            lap.push(v.abs());
        }
    }
    let lap_med = f64::from(percentile_mut(&mut lap, 0.5));
    let pos90 = 0.9 * ((lap.len() - 1) as f32);
    let l90 = pos90.floor() as usize;
    let h90 = (l90 + 1).min(lap.len() - 1);
    let lap_p90 =
        f64::from(lap[l90] * (1.0 - (pos90 - l90 as f32)) + lap[h90] * (pos90 - l90 as f32));

    let (mut gx4_s, mut gy4_s) = (0.0, 0.0);
    for r in 0..h {
        for c in 0..(w - 4) {
            gx4_s += f64::from((y[r * w + c + 4] - y[r * w + c]).abs());
        }
    }
    for r in 0..(h - 4) {
        for c in 0..w {
            gy4_s += f64::from((y[(r + 4) * w + c] - y[r * w + c]).abs());
        }
    }
    let g1 = gx_m + gy_m + 1e-5;
    let g4 = gx4_s / ((h * (w - 4)) as f64) + gy4_s / (((h - 4) * w) as f64) + 1e-5;
    let rg1 = rgx_m + rgy_m + 1e-5;

    let mh = ((y0 + y1) / 2).max(y0 + 1);
    let mw = ((x0 + x1) / 2).max(x0 + 1);
    let qs = [
        rect_mean_std(&y, w, x0, y0, mw, mh).1,
        rect_mean_std(&y, w, mw, y0, x1, mh).1,
        rect_mean_std(&y, w, x0, mh, mw, y1).1,
        rect_mean_std(&y, w, mw, mh, x1, y1).1,
    ];
    let q_spread = qs.iter().copied().fold(0.0_f64, f64::max)
        - qs.iter().copied().fold(f64::INFINITY, f64::min);

    let (ym, ys) = rect_mean_std(&y, w, 0, 0, w, h);
    let (rym, rys) = rect_mean_std(&y, w, x0, y0, x1, y1);
    let top_y = rect_mean_std(&y, w, 0, 0, w, h / 3).0;
    let bot_y = rect_mean_std(&y, w, 0, 2 * h / 3, w, h).0;
    let cx = f64::from(roi[0] + 0.5 * roi[2]);
    let cy = f64::from(roi[1] + 0.5 * roi[3]);
    let ecc = (cx - 0.5).hypot(cy - 0.5);
    let nf = n as f64;
    let raw = [
        ev_n,
        if ev >= 4.0 { 1.0 } else { 0.0 },
        if (-0.5..4.0).contains(&ev) { 1.0 } else { 0.0 },
        if ev < -0.5 { 1.0 } else { 0.0 },
        if ev <= -3.0 { 1.0 } else { 0.0 },
        sp_n,
        ym * 2.0 - 1.0,
        ys * 4.0 - 1.0,
        rym * 2.0 - 1.0,
        rys * 4.0 - 1.0,
        (rym - ym) * 3.0,
        (rg1 / g1 + 1e-4).ln() * 0.5,
        (g1 / g4 + 1e-4).ln(),
        ((rgx_m + 1e-4) / (rgy_m + 1e-4)).ln() * 0.5,
        (lap_med * 15.0).min(3.0),
        (lap_p90 * 6.0).min(3.0),
        (g4 * 8.0).min(3.0),
        (q_spread * 6.0).min(3.0),
        ((clip_s / nf) * 10.0).min(3.0),
        ((rclip / rn) * 10.0).min(3.0),
        ((shad_s / nf) * 4.0).min(3.0),
        ((rshad / rn) * 4.0).min(3.0),
        (cx - 0.5) * 2.0,
        (cy - 0.5) * 2.0,
        ecc * 2.5 - 0.8,
        f64::from(roi[2] * roi[3]).max(1e-4).sqrt() * 4.0 - 0.6,
        (top_y - bot_y) * 2.5,
        (bot_g - top_g) * 8.0,
        (rb_s / nf) * 4.0,
        (grb_s / nf) * 4.0,
        (sat_s / nf) * 4.0 - 1.0,
        1.0,
    ];
    let rfeat = raw.map(|v| v.clamp(-3.5, 3.5) as f32);
    let obs_meta = [
        rfeat[0], rfeat[5], rfeat[11], rfeat[12], rfeat[14], rfeat[19], rfeat[17], rfeat[24],
    ];
    (obs_meta, rfeat)
}

/// Decodes observable `K <= 8` stacked `PhaseRawStrips` back to normalized
/// `[9, strip_w]` float32 L/R strips (inverting `encode_phase_strip_u16`),
/// zeroing any 3-row band outside `in_box_mask`.
pub fn decode_zaf_raw_strips(zr: &PhaseRawStrips) -> Option<(Vec<f32>, Vec<f32>, usize, u8)> {
    if zr.in_box_mask == 0 || zr.rpt_active == 0 || zr.stack_n == 0 {
        return None;
    }
    let w = usize::from(zr.strip_w);
    let rows = usize::from(zr.rpt_full) * 3;
    if rows != GR4W_SP_ROWS || w < 32 || rows * w > zr.left_sum.len() {
        return None;
    }
    let inv_k = 1.0 / f32::from(zr.stack_n);
    let ped = PHASE_U16_PEDESTAL as f32;
    let inv_s = 1.0 / (PHASE_U16_SCALE as f32);
    let mut left = vec![0.0_f32; rows * w];
    let mut right = vec![0.0_f32; rows * w];
    for tr in 0..3 {
        if ((zr.in_box_mask >> (tr * 3)) & 0x7) == 0 {
            continue;
        }
        for sub in 0..3 {
            let r = tr * 3 + sub;
            let base = r * w;
            for x in 0..w {
                left[base + x] = ((zr.left_sum[base + x] as f32) * inv_k - ped) * inv_s;
                right[base + x] = ((zr.right_sum[base + x] as f32) * inv_k - ped) * inv_s;
            }
        }
    }
    Some((left, right, w, zr.stack_n))
}

/// Exact per-call `F7` raw-strip correlation latency (`ms`) matching W3D billing.
#[inline]
pub fn f7_correlate_call_ms(effective_mask: u16, mode_flags: u8, full9_ms_800: f64) -> f64 {
    let tiles = (effective_mask & 0x01ff).count_ones() as f64;
    if tiles <= 0.0 || full9_ms_800 <= 0.0 {
        return 0.0;
    }
    let scale_frac = if (mode_flags & 1) == 0 { 0.55 } else { 1.0 };
    let ovh = 0.025_f64.min(0.25 * full9_ms_800);
    ovh + (full9_ms_800 - ovh) * (tiles / 9.0) * scale_frac
}

/// Result of observable `F7` raw-strip pyramid + 3-column foreground pin,
/// including the exact billed latency of EVERY executed correlation call.
#[derive(Debug, Clone, Copy)]
pub struct F7CueResult {
    pub dp_p: f64,
    pub sig_p: f64,
    pub conf: f64,
    pub sec: f64,
    pub valid: bool,
    pub fg_pinned: bool,
    pub calls: u8,
    pub billed_ms: f64,
}

/// Runs observable `F7` full-box + optional 3-column/center foreground pin and
/// bills every executed `correlate_raw_phase_strips` invocation.
pub fn compute_f7_cue(
    zr: &PhaseRawStrips,
    fg9: &[f32; 9],
    scene_bimodal: f64,
    um_per_pulse: f64,
    full9_ms_800: f64,
) -> F7CueResult {
    let mut fg_bits = 0_u16;
    let (mut fmin, mut fmax) = (1.0_f32, 0.0_f32);
    for &fp in fg9 {
        fmin = fmin.min(fp);
        fmax = fmax.max(fp);
    }
    if scene_bimodal >= 0.58 && fmax - fmin >= 0.52 {
        for (bi, &fp) in fg9.iter().enumerate() {
            if fp >= 0.35 {
                fg_bits |= 1_u16 << bi;
            }
        }
        if fg_bits.count_ones() < 3 {
            fg_bits = 0;
        }
    }
    let base_mask = if fg_bits == 0 { 0x1ff } else { fg_bits };
    let eff_base = zr.in_box_mask & base_mask;
    let mut calls = 0_u8;
    let mut billed_ms = 0.0_f64;
    let est = correlate_raw_phase_strips(zr, base_mask, RAW_PYR_FULL);
    if eff_base != 0 {
        calls += 1;
        billed_ms += f7_correlate_call_ms(eff_base, RAW_PYR_FULL, full9_ms_800);
    }
    if !est.valid() {
        return F7CueResult {
            dp_p: 0.0,
            sig_p: 120.0,
            conf: 0.0,
            sec: 1.0,
            valid: false,
            fg_pinned: false,
            calls,
            billed_ms,
        };
    }
    let dp_box = (f64::from(est.defocus_q2) * 0.25) / um_per_pulse;
    let sg_box = (f64::from(est.sigma_q2) * 0.25) / um_per_pulse;
    let cf_box = (f64::from(est.z_peak_q5) / (32.0 * 10.0)).clamp(0.0, 1.0);
    let sc_box = f64::from(est.sec_q8) / 255.0;
    let mut best_fg: Option<(f64, f64, f64)> = None;
    if zr.in_box_mask.count_ones() >= 6 {
        let mut far_col_dp = f64::INFINITY;
        let mut cands = [(false, 0.0, 0.0, 0.0, 0.0, 0usize); 4];
        for (ci, (cmask, col_idx)) in [(0x049_u16, 0usize), (0x092, 1), (0x124, 2), (0x010, 3)]
            .into_iter()
            .enumerate()
        {
            let active = zr.in_box_mask & cmask;
            if (col_idx < 3 && active.count_ones() < 2) || active == 0 {
                continue;
            }
            let es = correlate_raw_phase_strips(zr, active, RAW_PYR_FULL);
            calls += 1;
            billed_ms += f7_correlate_call_ms(active, RAW_PYR_FULL, full9_ms_800);
            if !es.valid() {
                continue;
            }
            let dp_s = (f64::from(es.defocus_q2) * 0.25) / um_per_pulse;
            let sg_s = (f64::from(es.sigma_q2) * 0.25) / um_per_pulse;
            let z_s = f64::from(es.z_peak_q5) / 32.0;
            let sec_s = f64::from(es.sec_q8) / 255.0;
            if col_idx < 3 && z_s >= 6.8 && sec_s <= 0.56 && sg_s <= 6.5 {
                far_col_dp = far_col_dp.min(dp_s);
            }
            cands[ci] = (true, dp_s, sg_s, z_s, sec_s, col_idx);
        }
        for (ok, dp_s, sg_s, z_s, sec_s, col_idx) in cands {
            if !ok {
                continue;
            }
            let col_fg = if col_idx < 3 {
                (fg9[col_idx] + fg9[col_idx + 3] + fg9[col_idx + 6]) / 3.0
            } else {
                fg9[4]
            };
            if scene_bimodal >= 0.60 && col_fg < 0.16 {
                continue;
            }
            let gap = dp_s - dp_box;
            let two_plane = if far_col_dp.is_finite() {
                dp_s - far_col_dp
            } else {
                0.0
            };
            let min_z = if col_idx < 3 { 8.6 } else { 9.2 };
            if z_s >= min_z
                && sec_s <= 0.46
                && sg_s <= 5.2
                && (17.0..=165.0).contains(&gap)
                && two_plane >= 18.0
            {
                let cf_s = (z_s / 10.0).clamp(0.60, 1.0);
                if best_fg.is_none_or(|(bdp, _, _)| dp_s > bdp) {
                    best_fg = Some((dp_s, sg_s, cf_s));
                }
            }
        }
    }
    if let Some((dpc, sgc, cfc)) = best_fg {
        F7CueResult {
            dp_p: dpc,
            sig_p: sgc,
            conf: cfc,
            sec: sc_box.max(0.55),
            valid: true,
            fg_pinned: true,
            calls,
            billed_ms,
        }
    } else {
        F7CueResult {
            dp_p: dp_box,
            sig_p: sg_box,
            conf: cf_box,
            sec: sc_box,
            valid: true,
            fg_pinned: false,
            calls,
            billed_ms,
        }
    }
}

/// Observable horizontal-to-vertical CDAF contrast ratio (clamped `[0.02, 50]`).
pub fn observable_hv_ratio(fobs: &AfFrameObs) -> f64 {
    let c = &fobs.obs.cdaf;
    let Some(ref d) = c.detail else {
        return 1.0;
    };
    let nf = 0.5 * c.noise_floor_est.max(0.0);
    let h = (d.fv_hi_h - nf).max(1e-6);
    let v = (d.fv_hi_v - nf).max(1e-6);
    (h / v).clamp(0.02, 50.0)
}

fn corr_33(
    la: &[f32],
    ra: &[f32],
    ww: usize,
    step: isize,
    nvar_eff: f64,
) -> (
    [[f32; GR4W_SP_TAPS]; GR4W_SP_ROWS],
    [[f32; GR4W_SP_TAPS]; GR4W_SP_ROWS],
) {
    let mut sad = [[1.0_f32; GR4W_SP_TAPS]; GR4W_SP_ROWS];
    let mut ssd = [[1.0_f32; GR4W_SP_TAPS]; GR4W_SP_ROWS];
    for r in 0..GR4W_SP_ROWS {
        let lr = &la[r * ww..(r + 1) * ww];
        let rr = &ra[r * ww..(r + 1) * ww];
        let (mut e2, mut ea) = (0.0_f64, 0.0_f64);
        for x in 0..ww {
            let (lv, rv) = (f64::from(lr[x]), f64::from(rr[x]));
            e2 += lv * lv + rv * rv;
            ea += lv.abs() + rv.abs();
        }
        let inv_2w = 0.5 / (ww as f64);
        let sig_e = (e2 * inv_2w - nvar_eff).max(1e-6);
        let sig_a = (ea * inv_2w).max(1e-4);
        for ki in 0..GR4W_SP_TAPS {
            let d = (ki as isize - 16) * step;
            if d.unsigned_abs() + 8 >= ww {
                continue;
            }
            let (l0, r0, len) = if d >= 0 {
                let du = d as usize;
                (du, 0, ww - du)
            } else {
                let du = (-d) as usize;
                (0, du, ww - du)
            };
            let (mut sa, mut ss) = (0.0_f64, 0.0_f64);
            for i in 0..len {
                let df = f64::from(lr[l0 + i] - rr[r0 + i]);
                sa += df.abs();
                ss += df * df;
            }
            let inv_l = 1.0 / (len as f64);
            sad[r][ki] = ((sa * inv_l) / (1.414 * sig_a)) as f32;
            ssd[r][ki] = (((ss * inv_l - 2.0 * nvar_eff).max(0.0)) / (2.0 * sig_e)) as f32;
        }
        let ma = sad[r].iter().sum::<f32>() / (GR4W_SP_TAPS as f32);
        let md = ssd[r].iter().sum::<f32>() / (GR4W_SP_TAPS as f32);
        for ki in 0..GR4W_SP_TAPS {
            sad[r][ki] = ((ma - sad[r][ki]) * 2.5).clamp(-2.5, 2.5);
            ssd[r][ki] = ((md - ssd[r][ki]) * 2.0).clamp(-2.5, 2.5);
        }
    }
    (sad, ssd)
}

fn box_bin_rows(a: &[f32], w: usize, b: usize) -> (Vec<f32>, usize) {
    let nw = w / b;
    let inv = 1.0 / (b as f32);
    let mut out = vec![0.0_f32; GR4W_SP_ROWS * nw];
    for r in 0..GR4W_SP_ROWS {
        for x in 0..nw {
            let mut s = 0.0_f32;
            for k in 0..b {
                s += a[r * w + x * b + k];
            }
            out[r * nw + x] = s * inv;
        }
    }
    (out, nw)
}

fn box8_same_rows(a: &[f32], w: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; GR4W_SP_ROWS * w];
    let mut cs = vec![0.0_f32; w + 8];
    for r in 0..GR4W_SP_ROWS {
        let mut run = 0.0_f32;
        for (i, slot) in cs.iter_mut().enumerate() {
            let v = if i >= 4 && i < 4 + w {
                a[r * w + i - 4]
            } else {
                0.0
            };
            run += v;
            *slot = run;
        }
        for x in 0..w {
            out[r * w + x] = (cs[x + 8] - cs[x]) * 0.125;
        }
    }
    out
}

/// Computes exact 4-scale `SplitPupilNet-UT` `[9, 33, 10]` NHWC cost volume +
/// `24`-D observable metadata (`meta_in` = `[ev, stack_k, hv, f7_dp, f7_sig,
/// f7_conf, f7_sec, has_prev, dm_prev, rev_prev, dp_prev, sig_prev, ...]`).
pub fn compute_sp_features(
    left: &[f32],
    right: &[f32],
    w: usize,
    fg9: &[f32; 9],
    meta_in: &[f32; 16],
    out_nhwc: &mut [f32],
) -> [f32; GR4W_SP_META] {
    let mut d2l = Vec::with_capacity(GR4W_SP_ROWS * (w - 2));
    let mut d2r = Vec::with_capacity(GR4W_SP_ROWS * (w - 2));
    let mut lm = vec![0.0_f32; GR4W_SP_ROWS * w];
    let mut rm = vec![0.0_f32; GR4W_SP_ROWS * w];
    let mut lg = vec![0.0_f32; GR4W_SP_ROWS * w];
    let mut rg = vec![0.0_f32; GR4W_SP_ROWS * w];
    let mut sat_row = [0.0_f64; GR4W_SP_ROWS];
    for r in 0..GR4W_SP_ROWS {
        let lr = &left[r * w..(r + 1) * w];
        let rr = &right[r * w..(r + 1) * w];
        let ml = lr.iter().sum::<f32>() / (w as f32);
        let mr = rr.iter().sum::<f32>() / (w as f32);
        let mut sc = 0_usize;
        for x in 0..w {
            lm[r * w + x] = lr[x] - ml;
            rm[r * w + x] = rr[x] - mr;
            if lr[x] >= 0.96 {
                sc += 1;
            }
            if rr[x] >= 0.96 {
                sc += 1;
            }
            if x >= 1 && x + 1 < w {
                d2l.push((lr[x + 1] - 2.0 * lr[x] + lr[x - 1]).abs());
                d2r.push((rr[x + 1] - 2.0 * rr[x] + rr[x - 1]).abs());
                lg[r * w + x] = 0.5 * (lr[x + 1] - lr[x - 1]);
                rg[r * w + x] = 0.5 * (rr[x + 1] - rr[x - 1]);
            }
        }
        sat_row[r] = (sc as f64) / ((2 * w) as f64);
    }
    let noise_hat =
        1.4826 * 0.5 * f64::from(median_mut(&mut d2l) + median_mut(&mut d2r)) / 6.0_f64.sqrt();
    let noise_var = noise_hat * noise_hat + 1e-8;

    let b1l: Vec<f32> = lm
        .iter()
        .zip(&lg)
        .map(|(&m, &g)| 0.6 * m + 0.8 * g)
        .collect();
    let b1r: Vec<f32> = rm
        .iter()
        .zip(&rg)
        .map(|(&m, &g)| 0.6 * m + 0.8 * g)
        .collect();
    let (s1a, s1d) = corr_33(&b1l, &b1r, w, 1, noise_var * 0.68);
    let (l2, w2) = box_bin_rows(&lm, w, 2);
    let (r2, _) = box_bin_rows(&rm, w, 2);
    let (s2a, s2d) = corr_33(&l2, &r2, w2, 1, noise_var * 0.50);
    let (l4, w4) = box_bin_rows(&lm, w, 4);
    let (r4, _) = box_bin_rows(&rm, w, 4);
    let (s4a, s4d) = corr_33(&l4, &r4, w4, 1, noise_var * 0.25);
    let l8 = box8_same_rows(&lm, w);
    let r8 = box8_same_rows(&rm, w);
    let (s8a, _) = corr_33(&l8, &r8, w, 5, noise_var * 0.125);

    let mut row_snr_n = [0.0_f32; GR4W_SP_ROWS];
    let mut row_rel = [0.0_f32; GR4W_SP_ROWS];
    let mut fg_row = [0.0_f32; GR4W_SP_ROWS];
    let mut row_d1 = [0.0_f32; GR4W_SP_ROWS];
    for r in 0..GR4W_SP_ROWS {
        let mut ge = 0.0_f64;
        for x in 0..w {
            let (a, b) = (f64::from(lg[r * w + x]), f64::from(rg[r * w + x]));
            ge += a * a + b * b;
        }
        let row_e = (0.5 * ge / (w as f64) - 0.5 * noise_var).max(0.0);
        let snr = (row_e.sqrt() / noise_hat.max(1e-4)).ln_1p();
        row_snr_n[r] = (snr / 2.5).clamp(0.0, 2.0) as f32;
        row_rel[r] = ((1.0 - 2.0 * sat_row[r]).clamp(0.0, 1.0) as f32) * row_snr_n[r];
        let band = (r / 3) * 3;
        fg_row[r] = (fg9[band] + fg9[band + 1] + fg9[band + 2]) / 3.0;

        let mut tmp = s1a[r];
        let med = median_mut(&mut tmp);
        let (mut best_k, mut best_v) = (0usize, f32::NEG_INFINITY);
        for (k, &v) in s1a[r].iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_k = k;
            }
        }
        row_d1[r] = (best_k as f32) - 16.0;
        let prom = (best_v - med) * 0.8;
        let fgc = fg_row[r].clamp(0.05, 1.0) * 2.0 - 1.0;
        let relc = row_rel[r] - 0.5;
        for t in 0..GR4W_SP_TAPS {
            let o = (r * GR4W_SP_TAPS + t) * GR4W_SP_CH;
            let vals = [
                s1a[r][t], s1d[r][t], s2a[r][t], s2d[r][t], s4a[r][t], s4d[r][t], s8a[r][t], prom,
                fgc, relc,
            ];
            for (c, v) in vals.into_iter().enumerate() {
                out_nhwc[o + c] = v.clamp(-3.0, 3.0);
            }
        }
    }

    let mut rw = [0.0_f32; GR4W_SP_ROWS];
    let mut rws = 0.0_f32;
    for r in 0..GR4W_SP_ROWS {
        rw[r] = (fg_row[r] * (row_rel[r] + 0.05)).max(1e-4);
        rws += rw[r];
    }
    for v in &mut rw {
        *v /= rws;
    }
    let subpix = |a: &[[f32; GR4W_SP_TAPS]; GR4W_SP_ROWS],
                  b: Option<&[[f32; GR4W_SP_TAPS]; GR4W_SP_ROWS]>,
                  px: f64|
     -> (f64, f64, f64) {
        let mut c = [0.0_f32; GR4W_SP_TAPS];
        for r in 0..GR4W_SP_ROWS {
            for t in 0..GR4W_SP_TAPS {
                let v = match b {
                    Some(bb) => 0.5 * (a[r][t] + bb[r][t]),
                    None => a[r][t],
                };
                c[t] += v * rw[r];
            }
        }
        let (mut k, mut pk) = (0usize, f32::NEG_INFINITY);
        for (i, &v) in c.iter().enumerate() {
            if v > pk {
                pk = v;
                k = i;
            }
        }
        let delta = if k > 0 && k + 1 < GR4W_SP_TAPS {
            let den = c[k - 1] - 2.0 * c[k] + c[k + 1];
            if den.abs() > 1e-5 {
                (0.5 * (c[k - 1] - c[k + 1]) / den).clamp(-0.5, 0.5)
            } else {
                0.0
            }
        } else {
            0.0
        };
        let mut sec = f32::NEG_INFINITY;
        for (i, &v) in c.iter().enumerate() {
            if i.abs_diff(k) >= 3 && v > sec {
                sec = v;
            }
        }
        if !sec.is_finite() {
            sec = 0.0;
        }
        let mut tmp = c;
        let med = median_mut(&mut tmp);
        let prom = f64::from(pk - med).max(1e-4);
        let sr = (f64::from(sec - med) / prom).clamp(0.0, 1.2);
        (((k as f64 - 16.0) + f64::from(delta)) * px, prom, sr)
    };
    let (d1, pr1, sr1) = subpix(&s1a, Some(&s1d), 1.0);
    let (d2, pr2, _) = subpix(&s2a, Some(&s2d), 2.0);
    let (d4, pr4, _) = subpix(&s4a, Some(&s4d), 4.0);
    let (d8, _, _) = subpix(&s8a, None, 5.0);
    let p20 = percentile_mut(&mut row_d1, 0.2);
    let p80 = percentile_mut(&mut row_d1, 0.8);
    let row_iqr = f64::from(p80 - p20);

    let m = |i: usize| f64::from(meta_in[i]);
    let (ev, sk, hv, f7_dp, f7_sig, f7_conf) = (m(0), m(1), m(2), m(3), m(4), m(5));
    let (has_prev, dm_prev, rev_prev, dp_prev, sig_prev) = (m(7), m(8), m(9), m(10), m(11));
    let mut g_hat_obs = 1.0_f64;
    if has_prev > 0.5 && dm_prev.abs() >= 12.0 && rev_prev < 0.5 {
        let dp_cur = if f7_conf > 0.35 && f7_dp.abs() < 250.0 {
            f7_dp
        } else {
            -d1 * 4.6
        };
        let raw_g = (dp_prev - dp_cur) / dm_prev;
        if (0.65..=1.45).contains(&raw_g) {
            let wg = ((dm_prev * dm_prev) / (dm_prev * dm_prev + (sig_prev * 4.0).powi(2) + 225.0))
                .min(0.82);
            g_hat_obs = 1.0 + wg * (raw_g - 1.0);
        }
    }
    let snr_mean = f64::from(row_snr_n.iter().sum::<f32>()) / (GR4W_SP_ROWS as f64);
    let sat_mean = sat_row.iter().sum::<f64>() / (GR4W_SP_ROWS as f64);
    let raw = [
        (ev - 2.0) / 6.0,
        sk.max(1.0).log2() / 3.0,
        (noise_hat * 50.0).ln_1p().min(3.0),
        snr_mean,
        sat_mean * 3.0,
        hv.max(0.02).ln().clamp(-3.0, 3.0) * 0.5,
        d1 / 16.0,
        d2 / 32.0,
        d4 / 64.0,
        d8 / 80.0,
        pr1.min(3.0),
        pr2.min(3.0),
        pr4.min(3.0),
        sr1,
        (row_iqr / 12.0).min(2.5),
        (f7_dp / 120.0).clamp(-3.0, 3.0),
        (f7_sig.max(0.0).ln_1p() / 4.0).clamp(0.0, 2.0),
        f7_conf.clamp(0.0, 1.0),
        has_prev,
        (dm_prev / 120.0).clamp(-3.0, 3.0),
        rev_prev,
        (dp_prev / 120.0).clamp(-3.0, 3.0),
        ((g_hat_obs - 1.0) * 8.0).clamp(-2.5, 2.5),
        0.0,
    ];
    raw.map(|v| v.clamp(-3.5, 3.5) as f32)
}

const DFD_N: usize = GR4W_DFD_H * GR4W_DFD_W;

fn area_pool_18x26(src: &[f32], h: usize, w: usize, dst: &mut [f32; DFD_N]) {
    for oy in 0..GR4W_DFD_H {
        let y0 = (oy * h) / GR4W_DFD_H;
        let y1 = ((oy + 1) * h).div_ceil(GR4W_DFD_H).min(h).max(y0 + 1);
        for ox in 0..GR4W_DFD_W {
            let x0 = (ox * w) / GR4W_DFD_W;
            let x1 = ((ox + 1) * w).div_ceil(GR4W_DFD_W).min(w).max(x0 + 1);
            let mut s = 0.0_f32;
            for y in y0..y1 {
                for x in x0..x1 {
                    s += src[y * w + x];
                }
            }
            dst[oy * GR4W_DFD_W + ox] = s / (((y1 - y0) * (x1 - x0)) as f32);
        }
    }
}

struct DfdFrameEnergies {
    nv: f64,
    eh: [[f32; DFD_N]; 5],
    ev: [[f32; DFD_N]; 5],
    rel: [f32; DFD_N],
}

fn dfd_frame_energies(im: &[f32], h: usize, w: usize) -> DfdFrameEnergies {
    let mut lap = Vec::with_capacity((h - 2) * (w - 2));
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            lap.push(
                (4.0 * im[y * w + x]
                    - im[(y - 1) * w + x]
                    - im[(y + 1) * w + x]
                    - im[y * w + x - 1]
                    - im[y * w + x + 1])
                    .abs(),
            );
        }
    }
    let sig = 1.4826 * f64::from(median_mut(&mut lap)) / 20.0_f64.sqrt();
    let nv = sig * sig + 1e-9;

    let mut cur = im.to_vec();
    let mut sm = vec![0.0_f32; h * w];
    let mut eh_f = vec![0.0_f32; h * w];
    let mut ev_f = vec![0.0_f32; h * w];
    let mut eh = [[0.0_f32; DFD_N]; 5];
    let mut ev = [[0.0_f32; DFD_N]; 5];
    let mut nv_cur = nv;
    for (si, step) in [1usize, 2, 3, 5, 8].into_iter().enumerate() {
        if si == 2 || si == 4 {
            for y in 0..h {
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(h - 1);
                for x in 0..w {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(w - 1);
                    sm[y * w + x] = (cur[ym * w + xm]
                        + cur[ym * w + x]
                        + cur[ym * w + xp]
                        + cur[y * w + xm]
                        + cur[y * w + x]
                        + cur[y * w + xp]
                        + cur[yp * w + xm]
                        + cur[yp * w + x]
                        + cur[yp * w + xp])
                        / 9.0;
                }
            }
            core::mem::swap(&mut cur, &mut sm);
            nv_cur /= 6.5;
        }
        let nf = (2.10 * nv_cur) as f32;
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let gx = if x >= step {
                    cur[i] - cur[i - step]
                } else {
                    0.0
                };
                let gy = if y >= step {
                    cur[i] - cur[(y - step) * w + x]
                } else {
                    0.0
                };
                eh_f[i] = (gx * gx - nf).max(0.0);
                ev_f[i] = (gy * gy - nf).max(0.0);
            }
        }
        area_pool_18x26(&eh_f, h, w, &mut eh[si]);
        area_pool_18x26(&ev_f, h, w, &mut ev[si]);
    }
    for (d, &v) in eh_f.iter_mut().zip(im.iter()) {
        *d = if v > 0.01 && v < 0.96 { 1.0 } else { 0.0 };
    }
    let mut rel = [0.0_f32; DFD_N];
    area_pool_18x26(&eh_f, h, w, &mut rel);
    DfdFrameEnergies { nv, eh, ev, rel }
}

fn expand_fg9(fg9: &[f32; 9]) -> [f32; DFD_N] {
    let mut out = [0.0_f32; DFD_N];
    let ry = GR4W_DFD_H / 3;
    let rx = GR4W_DFD_W.div_ceil(3);
    for y in 0..GR4W_DFD_H {
        for x in 0..GR4W_DFD_W {
            out[y * GR4W_DFD_W + x] = fg9[(y / ry) * 3 + (x / rx)].clamp(0.05, 1.0);
        }
    }
    out
}

/// Strictly phase-free 2-frame `DefocusNet-2` `[18, 26, 14]` NHWC + `20`-D meta.
pub fn compute_dfd2_features(
    im0: &[f32],
    im1: &[f32],
    hw: (usize, usize),
    fg9: &[f32; 9],
    meta_in: &[f32; 10],
    out_nhwc: &mut [f32],
) -> [f32; GR4W_DFD2_META] {
    let f0 = dfd_frame_energies(im0, hw.0, hw.1);
    let f1 = dfd_frame_energies(im1, hw.0, hw.1);
    let nv = 0.5 * (f0.nv + f1.nv);
    let eps = (1.5 * nv).max(1e-6) as f32;
    let nv7 = nv.max(1e-7) as f32;
    let nv12 = (12.0 * nv).max(1e-6) as f32;
    let fg = expand_fg9(fg9);
    let mut w_sp = [0.0_f64; DFD_N];
    let mut ws = 0.0_f64;
    let mut hi_lo = [0.0_f32; DFD_N];
    let mut sharp1 = [0.0_f32; DFD_N];
    for i in 0..DFD_N {
        let o = i * GR4W_DFD2_CH;
        let mut e1_sum = 0.0_f32;
        for b in 0..5 {
            out_nhwc[o + b] =
                (0.5 * ((f1.eh[b][i] + eps) / (f0.eh[b][i] + eps)).ln()).clamp(-2.8, 2.8);
            out_nhwc[o + 5 + b] =
                (0.5 * ((f1.ev[b][i] + eps) / (f0.ev[b][i] + eps)).ln()).clamp(-2.8, 2.8);
            e1_sum += f1.eh[b][i] + f1.ev[b][i];
        }
        let e1_0 = f1.eh[0][i] + f1.ev[0][i];
        let e1_4 = f1.eh[4][i] + f1.ev[4][i];
        sharp1[i] = ((e1_0 / nv7).ln_1p() / 4.0 - 0.8).clamp(-2.5, 2.5);
        hi_lo[i] = (0.4 * ((e1_0 + eps) / (e1_4 + eps)).ln()).clamp(-2.5, 2.5);
        let rel = (f0.rel[i].min(f1.rel[i]) * (e1_sum / nv12).tanh()).clamp(0.0, 1.0);
        out_nhwc[o + 10] = sharp1[i];
        out_nhwc[o + 11] = hi_lo[i];
        out_nhwc[o + 12] = (rel * 2.0 - 1.0).clamp(-3.0, 3.0);
        out_nhwc[o + 13] = (fg[i] * 2.0 - 1.0).clamp(-3.0, 3.0);
        let wt = f64::from((fg[i] * (rel + 0.05)).max(1e-4));
        w_sp[i] = wt;
        ws += wt;
    }
    for wt in &mut w_sp {
        *wt /= ws;
    }
    let m = |i: usize| f64::from(meta_in[i]);
    let (ev, sk, dm_cmd, d0f, d1f, p0, p1) = (m(0), m(1), m(2), m(3), m(4), m(5), m(6));
    let dp_nom = p1 - p0;
    let sign_s = if dp_nom >= 0.0 { 1.0 } else { -1.0 };
    let eps64 = f64::from(eps);
    let mut band_lr = [0.0_f64; 5];
    let mut e1_2_w = 0.0_f64;
    for (b, slot) in band_lr.iter_mut().enumerate() {
        let (mut s0, mut s1) = (0.0_f64, 0.0_f64);
        for (i, &wt) in w_sp.iter().enumerate() {
            s0 += f64::from(f0.eh[b][i] + f0.ev[b][i]) * wt;
            s1 += f64::from(f1.eh[b][i] + f1.ev[b][i]) * wt;
        }
        if b == 2 {
            e1_2_w = s1;
        }
        *slot = 0.5 * ((s1 + eps64) / (s0 + eps64)).ln() * sign_s;
    }
    let (mut eh1w, mut ev1w, mut hlw, mut shw) = (0.0, 0.0, 0.0, 0.0);
    for (i, &wt) in w_sp.iter().enumerate() {
        eh1w += f64::from(f1.eh[1][i]) * wt;
        ev1w += f64::from(f1.ev[1][i]) * wt;
        hlw += f64::from(hi_lo[i]) * wt;
        shw += f64::from(sharp1[i]) * wt;
    }
    let hv_log = 0.5 * ((eh1w + eps64) / (ev1w + eps64)).ln();
    let raw = [
        (ev - 2.0) / 6.0,
        sk.max(1.0).log2() / 3.0,
        (nv.sqrt() * 60.0).ln_1p().min(3.0),
        (e1_2_w / nv.max(1e-8)).ln_1p() / 5.0,
        dp_nom / 40.0,
        dp_nom.abs() / 40.0,
        dm_cmd / 40.0,
        d0f,
        d1f,
        if (d1f - d0f).abs() > 0.5 { 1.0 } else { 0.0 },
        band_lr[0],
        band_lr[1],
        band_lr[2],
        band_lr[3],
        band_lr[4],
        hlw,
        shw,
        hv_log.clamp(-2.5, 2.5),
        0.0,
        0.0,
    ];
    raw.map(|v| v.clamp(-3.5, 3.5) as f32)
}

/// Strictly phase-free 3-frame `DefocusNet-3` `[18, 26, 22]` NHWC + `28`-D meta.
pub fn compute_dfd3_features(
    ims: (&[f32], &[f32], &[f32]),
    hw: (usize, usize),
    fg9: &[f32; 9],
    meta_in: &[f32; 12],
    out_nhwc: &mut [f32],
) -> [f32; GR4W_DFD3_META] {
    let f0 = dfd_frame_energies(ims.0, hw.0, hw.1);
    let f1 = dfd_frame_energies(ims.1, hw.0, hw.1);
    let f2 = dfd_frame_energies(ims.2, hw.0, hw.1);
    let nv = (f0.nv + f1.nv + f2.nv) / 3.0;
    let eps = (1.5 * nv).max(1e-6) as f32;
    let nv12 = (12.0 * nv).max(1e-6) as f32;
    let fg = expand_fg9(fg9);
    let mut w_sp = [0.0_f64; DFD_N];
    let mut ws = 0.0_f64;
    let mut hi_lo2 = [0.0_f32; DFD_N];
    for i in 0..DFD_N {
        let o = i * GR4W_DFD3_CH;
        let mut e2_sum = 0.0_f32;
        for b in 0..5 {
            out_nhwc[o + b] =
                (0.5 * ((f2.eh[b][i] + eps) / (f1.eh[b][i] + eps)).ln()).clamp(-2.8, 2.8);
            out_nhwc[o + 5 + b] =
                (0.5 * ((f2.ev[b][i] + eps) / (f1.ev[b][i] + eps)).ln()).clamp(-2.8, 2.8);
            out_nhwc[o + 10 + b] =
                (0.5 * ((f1.eh[b][i] + eps) / (f0.eh[b][i] + eps)).ln()).clamp(-2.8, 2.8);
            out_nhwc[o + 15 + b] =
                (0.5 * ((f1.ev[b][i] + eps) / (f0.ev[b][i] + eps)).ln()).clamp(-2.8, 2.8);
            e2_sum += f2.eh[b][i] + f2.ev[b][i];
        }
        let e2_0 = f2.eh[0][i] + f2.ev[0][i];
        let e2_4 = f2.eh[4][i] + f2.ev[4][i];
        hi_lo2[i] = (0.4 * ((e2_0 + eps) / (e2_4 + eps)).ln()).clamp(-2.5, 2.5);
        let rel =
            (f0.rel[i].min(f1.rel[i]).min(f2.rel[i]) * (e2_sum / nv12).tanh()).clamp(0.0, 1.0);
        out_nhwc[o + 20] = (0.5 * hi_lo2[i] + 0.5 * (rel * 2.0 - 1.0)).clamp(-3.0, 3.0);
        out_nhwc[o + 21] = (fg[i] * 2.0 - 1.0).clamp(-3.0, 3.0);
        let wt = f64::from((fg[i] * (rel + 0.05)).max(1e-4));
        w_sp[i] = wt;
        ws += wt;
    }
    for wt in &mut w_sp {
        *wt /= ws;
    }
    let m = |i: usize| f64::from(meta_in[i]);
    let (ev, sk, dm01, dm12, d0f, d1f, d2f, p0, p1, p2) =
        (m(0), m(1), m(2), m(3), m(4), m(5), m(6), m(7), m(8), m(9));
    let (dp01, dp12, dp02) = (p1 - p0, p2 - p1, p2 - p0);
    let eps64 = f64::from(eps);
    let (mut r01_b, mut r12_b) = ([0.0_f64; 5], [0.0_f64; 5]);
    let (mut p_ests, mut p_ws) = ([0.0_f64; 5], [0.0_f64; 5]);
    let mut pw_sum = 0.0_f64;
    let (mut m0, mut m1, mut m2) = (0.0_f64, 0.0_f64, 0.0_f64);
    for b in 0..5 {
        let (mut s0, mut s1, mut s2) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (i, &wt) in w_sp.iter().enumerate() {
            s0 += f64::from(f0.eh[b][i] + f0.ev[b][i]) * wt;
            s1 += f64::from(f1.eh[b][i] + f1.ev[b][i]) * wt;
            s2 += f64::from(f2.eh[b][i] + f2.ev[b][i]) * wt;
        }
        if b == 1 {
            m0 = s0;
            m1 = s1;
            m2 = s2;
        }
        let (v0, v1, v2) = (s0 + eps64, s1 + eps64, s2 + eps64);
        let r01 = (v1 / v0).ln();
        let r12 = (v2 / v1).ln();
        r01_b[b] = (0.5 * r01).clamp(-3.0, 3.0);
        r12_b[b] = (0.5 * r12).clamp(-3.0, 3.0);
        if dp01.abs() >= 2.0 && dp12.abs() >= 2.0 && dp02.abs() >= 3.0 {
            let sl01 = r01 / dp01;
            let sl12 = r12 / dp12;
            let k2 = 2.0 * (sl01 - sl12) / dp02;
            if k2 > 1e-5 {
                p_ests[b] = (sl12 / k2 - 0.5 * dp12).clamp(-260.0, 260.0);
                let wt = (v0.max(v1).max(v2) / eps64).ln_1p() * (k2 * 400.0).min(2.0);
                p_ws[b] = wt;
                pw_sum += wt;
            }
        }
    }
    let (para_dp, para_spread, para_ok) = if pw_sum > 1e-5 {
        let dp = (0..5).map(|b| p_ws[b] * p_ests[b]).sum::<f64>() / pw_sum;
        let var = (0..5)
            .map(|b| p_ws[b] * (p_ests[b] - dp).powi(2))
            .sum::<f64>()
            / pw_sum;
        (dp, (var + 1.0).sqrt(), 1.0)
    } else {
        (0.0, 60.0, 0.0)
    };
    let hlw: f64 = w_sp
        .iter()
        .enumerate()
        .map(|(i, &wt)| f64::from(hi_lo2[i]) * wt)
        .sum();
    let raw = [
        (ev - 2.0) / 6.0,
        sk.max(1.0).log2() / 3.0,
        (nv.sqrt() * 60.0).ln_1p().min(3.0),
        (m0.max(m1).max(m2) / nv.max(1e-8)).ln_1p() / 5.0,
        dp01 / 40.0,
        dp12 / 40.0,
        dm01 / 40.0,
        dm12 / 40.0,
        d0f,
        d1f,
        d2f,
        r01_b[0],
        r01_b[1],
        r01_b[2],
        r01_b[3],
        r01_b[4],
        r12_b[0],
        r12_b[1],
        r12_b[2],
        r12_b[3],
        r12_b[4],
        para_ok,
        (para_dp / 60.0).clamp(-3.0, 3.0),
        (para_spread.ln_1p() / 4.0).clamp(0.0, 2.0),
        if m1 > m0 && m1 > m2 { 1.0 } else { 0.0 },
        hlw,
        0.0,
        0.0,
    ];
    raw.map(|v| v.clamp(-3.5, 3.5) as f32)
}

/// Strictly observable neural history counters for `PolicyNetS8`'s 28-D state.
#[derive(Debug, Clone, Copy, Default)]
pub struct PolicyObsHistory {
    pub step: u32,
    pub n_sp_obs: u32,
    pub last_sp_valid: f64,
    pub last_sp_k: u8,
    pub last_sp_alias: f64,
    pub last_sp_sig_p: f64,
    pub last_sp_dp_p: f64,
    pub n_dfd2_obs: u32,
    pub n_dfd3_obs: u32,
    pub last_dfd_valid: f64,
    pub has_scene: bool,
    pub scene_conf: f64,
    pub scene_fg_rel_p: f64,
    pub scene_fg_sig_p: f64,
    pub scene_bimodal: f64,
    pub scene_spec_or_lowt: f64,
}

/// Builds the exact strictly observable 28-D `PolicyNetS8` state vector.
pub fn build_policy_state_28(
    snap: &BayesBeliefSnapshot,
    hist: &PolicyObsHistory,
    ev: f64,
    elapsed_ms: f64,
    cur_dir: MotorDir,
    has_pdaf: bool,
    hv_ratio: f64,
) -> [f32; 28] {
    let up = snap.um_per_step.max(1e-3);
    let nom_rel = snap.opt_z_um / up;
    let map_rel = snap.map_z_um / up;
    let map_sig = snap.local_sigma_um / up;
    let crit = (snap.r_crit_um / up).max(1.0);
    let fl = (snap.r_fl_um / up).max(2.0);
    let cdaf_gain = (snap.best_cdaf_fv / snap.first_cdaf_fv.max(1e-9))
        .ln()
        .clamp(-2.0, 3.0);
    let sc_diff = if hist.has_scene
        && !(hist.n_sp_obs >= 2 && hist.last_sp_sig_p <= 7.5 && hist.last_sp_dp_p.abs() <= 6.0)
    {
        ((hist.scene_fg_rel_p - map_rel) / 80.0).clamp(-3.0, 3.0)
    } else {
        0.0
    };
    let s = [
        ((ev - 2.0) / 6.0).clamp(-2.0, 2.5),
        (f64::from(hist.step) + 1.0).ln() / 2.5,
        (elapsed_ms / 250.0).clamp(0.0, 3.5),
        if matches!(cur_dir, MotorDir::Near) {
            1.0
        } else {
            0.0
        },
        (nom_rel / 250.0).clamp(-0.5, 2.0),
        (map_rel / 250.0).clamp(0.0, 2.0),
        ((map_rel - nom_rel) / 80.0).clamp(-3.0, 3.0),
        (1.0 + map_sig).ln() / 3.5,
        (map_sig / crit).clamp(0.0, 4.0),
        (map_sig / fl).clamp(0.0, 3.5),
        if has_pdaf { 1.0 } else { 0.0 },
        (f64::from(hist.n_sp_obs) / 3.0).min(2.5),
        hist.last_sp_valid,
        f64::from(hist.last_sp_k.max(1)).log2() / 3.0,
        hist.last_sp_alias,
        (f64::from(hist.n_dfd2_obs) / 3.0).min(2.5),
        (f64::from(hist.n_dfd3_obs) / 2.0).min(2.5),
        hist.last_dfd_valid,
        cdaf_gain,
        (hv_ratio.ln() * 0.5).clamp(-2.5, 2.5),
        if hist.has_scene { hist.scene_conf } else { 0.0 },
        sc_diff,
        if hist.has_scene {
            (1.0 + hist.scene_fg_sig_p).ln() / 4.0
        } else {
            1.2
        },
        hist.scene_bimodal,
        hist.scene_spec_or_lowt,
        ((snap.gain_est - 1.0) * 6.0).clamp(-2.0, 2.0),
        (snap.lash_delta_steps / 4.0).clamp(-1.2, 1.2),
        if map_rel >= 145.0 { 1.0 } else { 0.0 },
    ];
    s.map(|v| v.clamp(-3.5, 3.5) as f32)
}

/// Winitzki inverse error function refined with two Newton steps
/// (`|err| < 1e-6` on `x in [0, 0.99]`).
fn erfinv_pos(x: f64) -> f64 {
    let x = x.clamp(0.0, 0.999_999);
    if x == 0.0 {
        return 0.0;
    }
    const A: f64 = 0.147;
    let ln = (1.0 - x * x).ln();
    let t = 2.0 / (std::f64::consts::PI * A) + 0.5 * ln;
    let mut y = ((t * t - ln / A).max(0.0).sqrt() - t).max(0.0).sqrt();
    // Abramowitz & Stegun 7.1.26 erf(y) (|err| <= 1.5e-7) for 2 Newton steps.
    let erf_approx = |z: f64| -> f64 {
        let u = 1.0 / (1.0 + 0.327_591_1 * z);
        let poly =
            (((((1.061_405_429 * u - 1.453_152_027) * u) + 1.421_413_741) * u - 0.284_496_736) * u
                + 0.254_829_592)
                * u;
        1.0 - poly * (-z * z).exp()
    };
    for _ in 0..2 {
        let d = std::f64::consts::FRAC_2_SQRT_PI * (-y * y).exp();
        if d > 1e-12 {
            y = (y - (erf_approx(y) - x) / d).max(0.0);
        }
    }
    y
}

/// Analytical `SceneNet-U` foreground uncertainty calibration matching W3D
/// (`conf = P(|err_fg| <= 18 p)` consistency + thin-lens monocular relative
/// scale floor `hypot(6, 0.22 * p_fg)`, clamped to `[6, 220]` pulses).
#[inline]
pub fn calibrate_scenenet_sigma_fg(p_fg: f64, lsig_fg: f64, logit_conf: f64) -> f64 {
    let raw_sig = lsig_fg.clamp(-10.0, 10.0).exp().clamp(2.0, 220.0);
    let conf = if logit_conf >= 0.0 {
        1.0 / (1.0 + (-logit_conf.min(40.0)).exp())
    } else {
        let e = logit_conf.max(-40.0).exp();
        e / (1.0 + e)
    };
    let q18 = erfinv_pos(conf.clamp(0.08, 0.96)) * std::f64::consts::SQRT_2;
    let sig_conf = 18.0 / q18.max(0.14);
    let scale_floor = 6.0_f64.hypot(0.22 * p_fg.max(0.0));
    raw_sig.max(sig_conf).max(scale_floor).clamp(6.0, 220.0)
}

/// Measured-dirty-tile `U5`/`U6` `SceneNet-U` per-frame latency & energy (`ms, mJ`).
/// Keyframes (frame 0, `1`-in-`10`, expert switch, non-finite, or `dirty_frac >= 0.60`)
/// always pay full `cold_switch_ms` / `e_mj_cold_switch`. Delta frames with
/// `dirty_frac > 0.25` interpolate conservatively toward `cold_switch`.
#[inline]
pub fn bill_u5_scene_frame(
    is_keyframe: bool,
    dirty_frac: f64,
    warm_ms: f64,
    cold_switch_ms: f64,
    e_mj_hot: f64,
    e_mj_cold_switch: f64,
) -> (f64, f64) {
    if is_keyframe || !dirty_frac.is_finite() || dirty_frac >= 0.60 {
        return (cold_switch_ms, e_mj_cold_switch);
    }
    if dirty_frac > 0.25 {
        let t = ((dirty_frac - 0.25) / 0.75).clamp(0.0, 1.0);
        let ms = warm_ms + t * (cold_switch_ms - warm_ms).max(0.0);
        let mj = e_mj_hot + t * (e_mj_cold_switch - e_mj_hot).max(0.0);
        (ms, mj)
    } else {
        (warm_ms, e_mj_hot)
    }
}

/// Conservative synchronous on-S1 ML + `F7` + `sig_lat_ms` billing returning
/// `(delta_ms, vd_slip_ms)`. Never refunds classical ZAF compute (`delta =
/// ml_lat_ms >= 0.0`), applies `.ceil()` VD slip on every non-finish step, and
/// additionally enforces exact step-0 `WaitFrames` `sync_ms` missed-VD slip.
#[inline]
pub fn bill_gr4w_on_s1_latency(
    ml_lat_ms: f64,
    classical_compute_ms: f64,
    t_vd_ms: f64,
    is_finish: bool,
    step0_wait_sync_ms: Option<f64>,
) -> (f64, f64) {
    if !ml_lat_ms.is_finite() || ml_lat_ms <= 0.0 {
        return (0.0, 0.0);
    }
    let total = ml_lat_ms + classical_compute_ms.max(0.0);
    let mut slip = if !is_finish && t_vd_ms > 0.0 && total > t_vd_ms + 1e-9 {
        (total / t_vd_ms).ceil() * t_vd_ms - total
    } else {
        0.0
    };
    if let Some(sync_ms) = step0_wait_sync_ms {
        let s = sync_ms.max(0.0);
        if t_vd_ms > 0.0 && ml_lat_ms > s + 1e-6 {
            let missed = ((ml_lat_ms - s) / t_vd_ms).ceil().max(1.0);
            slip = slip.max((missed * t_vd_ms - ml_lat_ms).max(0.0));
        }
    }
    (ml_lat_ms, slip)
}

/// Input bundle for [`build_conj_policy_state_28`] (strictly observable
/// separated-channel belief + sensor/actuator telemetry; zero ground truth).
#[derive(Debug, Clone, Copy)]
pub struct ConjPolicyStateInput<'a> {
    pub post: &'a gr_af_core::ConjugatePosterior,
    pub snap: &'a BayesBeliefSnapshot,
    pub hist: &'a PolicyObsHistory,
    pub occ: gr_af_core::FrameOcclusionCues,
    pub dark_stack_k: u8,
    pub cdaf_snr: f64,
    pub ev: f64,
    pub elapsed_ms: f64,
    pub cur_dir: MotorDir,
    pub has_pdaf: bool,
    pub hv_ratio: f64,
}

/// Builds the 28-D strictly observable feature vector for on-policy OOF-calibrated
/// `PolicyNetS8 v2` over [`gr_af_core::SeparateBeliefChannels`] + [`gr_af_core::DarkStackWindow`].
#[must_use]
pub fn build_conj_policy_state_28(inp: &ConjPolicyStateInput<'_>) -> [f32; 28] {
    let up = inp.snap.um_per_step.max(1e-3);
    let rc = inp.snap.r_crit_um.max(1.0);
    let rf = inp.snap.r_fl_um.max(2.0);
    let cur_z = inp.snap.opt_z_um;
    let map_z = inp.post.map_z_um;
    let sens_sig = inp.post.sensor_sigma_um;
    let sc_gap = if inp.hist.has_scene {
        ((inp.hist.scene_fg_rel_p - map_z / up) / (rf / up).max(2.0)).clamp(-3.0, 3.0)
    } else {
        0.0
    };
    let s = [
        ((inp.ev - 1.0) / 5.0).clamp(-2.5, 2.5),
        (f64::from(inp.hist.step) + 1.0).ln() / 2.5,
        (inp.elapsed_ms / 200.0).clamp(0.0, 3.5),
        if matches!(inp.cur_dir, MotorDir::Near) {
            1.0
        } else {
            -1.0
        },
        (inp.occ.spread_dof / 4.0).clamp(0.0, 3.5),
        (inp.occ.center_edge_ratio * 2.0 - 1.0).clamp(-1.0, 1.0),
        ((map_z - cur_z) / rc).clamp(-3.5, 3.5),
        if sens_sig.is_finite() {
            (sens_sig / rc).clamp(0.0, 3.5)
        } else {
            3.5
        },
        if sens_sig.is_finite() {
            (sens_sig / rf).clamp(0.0, 3.5)
        } else {
            3.5
        },
        (inp.post.p_in_crit * 2.0 - 1.0).clamp(-1.0, 1.0),
        (inp.post.p_false_lock.clamp(1e-4, 0.9999).ln() / 4.0 + 1.2).clamp(-2.5, 2.5),
        (inp.occ.lr_asym * 4.0 - 0.8).clamp(-1.0, 3.2),
        (f64::from(inp.post.n_sensor_obs) / 3.0).min(2.5),
        (if inp.post.has_sp { 1.0 } else { 0.0 })
            + (if inp.post.has_dfd { -0.5 } else { 0.0 })
            + (if inp.post.has_cdaf_peak { 1.5 } else { 0.0 }),
        if inp.has_pdaf { 1.0 } else { -1.0 },
        (f64::from(inp.hist.n_sp_obs) / 3.0).min(2.5),
        inp.hist.last_sp_valid * 2.0 - 1.0,
        f64::from(inp.dark_stack_k.max(inp.hist.last_sp_k.max(1))).log2() / 3.0,
        inp.hist.last_sp_alias * 2.0 - 1.0,
        (f64::from(inp.hist.n_dfd2_obs) / 3.0).min(2.5),
        (f64::from(inp.hist.n_dfd3_obs) / 2.0).min(2.5),
        inp.hist.last_dfd_valid * 2.0 - 1.0,
        ((1.0 + inp.cdaf_snr.max(0.0)).ln() / 2.5).clamp(0.0, 3.0),
        (inp.hv_ratio.max(1e-3).ln() * 0.5).clamp(-2.5, 2.5),
        if inp.hist.has_scene {
            inp.hist.scene_conf
        } else {
            0.0
        },
        sc_gap,
        inp.hist.scene_bimodal.max(inp.hist.scene_spec_or_lowt),
        ((inp.snap.gain_est - 1.0) * 5.0 + inp.snap.lash_delta_steps * 0.15).clamp(-2.5, 2.5),
    ];
    s.map(|v| {
        if v.is_finite() {
            v.clamp(-3.5, 3.5) as f32
        } else {
            0.0
        }
    })
}

/// Unified 28-D state encoding for `PolicyNetS8 v3`, covering both pre-step conjugate
/// `SP`/`DfD` commits (`bracket_lock = None`) and post-fit `ConjBracket` Lorentzian peak
/// commits (`bracket_lock = Some(_)`), plus observable `!has_pdaf` `DfD` ambiguity/CDAF-rise
/// regime flags and the controller's operating knob `alpha`. Strictly runtime-observable
/// (zero ground truth, zero camera-specific constants).
pub fn build_conj_policy_v3_state_28(
    inp: &ConjPolicyStateInput<'_>,
    alpha: f64,
    regime_flags: (bool, bool, u16),
    bracket_lock: Option<gr_af_core::ConjBracketLockInfo>,
) -> [f32; 28] {
    let up = inp.snap.um_per_step.max(1e-3);
    let rc = inp.snap.r_crit_um.max(1.0);
    let rf = inp.snap.r_fl_um.max(2.0);
    let cur_z = inp.snap.opt_z_um;
    let (map_z, sens_sig, p_crit, p_fl, n_obs, mode_code, csnr, ce_rat) =
        if let Some(blk) = bracket_lock {
            let sig = blk.sig_um.max(1e-3);
            let pc = gr_af_core::student_t4_central_prob(rc / sig);
            let pf = gr_af_core::student_t4_two_sided_tail(rf / sig);
            let mc = 2.0_f64 + if blk.is_fg_tile { 0.5 } else { 0.0 }
                - if blk.is_lo_band { 0.6 } else { 0.0 };
            (
                blk.z_lock_um,
                blk.sig_um,
                pc,
                pf,
                u16::from(blk.n_pts),
                mc,
                blk.prom_snr.max(blk.nb_snr),
                (blk.center_edge_ratio.clamp(0.0, 2.0) - 1.0).clamp(-1.0, 1.0),
            )
        } else {
            let mc = (if inp.post.has_sp { 1.0 } else { 0.0 })
                + (if inp.post.has_dfd { -0.75 } else { 0.0 })
                + (if inp.post.has_cdaf_peak { 1.5 } else { 0.0 });
            (
                inp.post.map_z_um,
                inp.post.sensor_sigma_um,
                inp.post.p_in_crit,
                inp.post.p_false_lock,
                inp.post.n_sensor_obs,
                mc,
                inp.cdaf_snr,
                (inp.occ.center_edge_ratio * 2.0 - 1.0).clamp(-1.0, 1.0),
            )
        };
    let sc_gap = if inp.hist.has_scene {
        ((inp.hist.scene_fg_rel_p - map_z / up) / (rf / up).max(2.0)).clamp(-3.0, 3.0)
    } else {
        0.0
    };
    let ambig_code = (if regime_flags.0 { -1.0 } else { 0.0 })
        + (if regime_flags.1 { 1.0 } else { 0.0 })
        - 0.20 * f64::from(regime_flags.2.min(4));
    let s: [f64; 28] = [
        ((inp.ev - 1.0) / 5.0).clamp(-2.5, 2.5),
        (f64::from(inp.hist.step) + 1.0).ln() / 2.5,
        (inp.elapsed_ms / 200.0).clamp(0.0, 3.5),
        (alpha.clamp(0.0, 1.0) * 2.0 - 1.0).clamp(-1.0, 1.0),
        (inp.occ.spread_dof / 4.0).clamp(0.0, 3.5),
        ce_rat,
        ((map_z - cur_z) / rc).clamp(-3.5, 3.5),
        if sens_sig.is_finite() {
            (sens_sig / rc).clamp(0.0, 3.5)
        } else {
            3.5
        },
        if sens_sig.is_finite() {
            (sens_sig / rf).clamp(0.0, 3.5)
        } else {
            3.5
        },
        (p_crit * 2.0 - 1.0).clamp(-1.0, 1.0),
        (p_fl.clamp(1e-4, 0.9999).ln() / 4.0 + 1.2).clamp(-2.5, 2.5),
        (inp.occ.lr_asym * 4.0 - 0.8).clamp(-1.0, 3.2),
        (f64::from(n_obs) / 3.0).min(2.5),
        mode_code.clamp(-2.0, 3.0),
        if inp.has_pdaf { 1.0 } else { -1.0 },
        (f64::from(inp.hist.n_sp_obs) / 3.0).min(2.5),
        inp.hist.last_sp_valid * 2.0 - 1.0,
        f64::from(inp.dark_stack_k.max(inp.hist.last_sp_k.max(1))).log2() / 3.0,
        inp.hist.last_sp_alias * 2.0 - 1.0,
        (f64::from(inp.hist.n_dfd2_obs) / 3.0).min(2.5),
        (f64::from(inp.hist.n_dfd3_obs) / 2.0).min(2.5),
        inp.hist.last_dfd_valid * 2.0 - 1.0,
        ((1.0 + csnr.max(0.0)).ln() / 2.5).clamp(0.0, 3.0),
        (inp.hv_ratio.max(1e-3).ln() * 0.5).clamp(-2.5, 2.5),
        if inp.hist.has_scene {
            inp.hist.scene_conf
        } else {
            0.0
        },
        sc_gap,
        inp.hist.scene_bimodal.max(inp.hist.scene_spec_or_lowt),
        ambig_code.clamp(-2.5, 2.5),
    ];
    s.map(|v| {
        if v.is_finite() {
            v.clamp(-3.5, 3.5) as f32
        } else {
            0.0
        }
    })
}
