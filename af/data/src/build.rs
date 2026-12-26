//! Forward-optics sensor shard builder (`gr-af-data build`).
//!
//! Links unmodified `gr-sim-camera` to transform canonical `AFDCAN01` bundles
//! (plus optional `AFDTCH01` permissive teacher overlays) into zero-copy
//! `AFDSHD01` shards (`scenenet`, `split_pupil`, `defocus2`, `defocus3`,
//! `dual_pixel`) with strict structural `obs` / `gt` / `meta` separation.
//!
//! - For `ricoh_gr4` (default): calls exact `LayeredScenePatch`,
//!   `CachedPatchRenderer`, `Gr4MultiRatePlant`, `Gr4PlantTolerance`,
//!   `ZafWave2dRing::with_raw_strips(true)`, `render_gr4_frame_2d`,
//!   `render_gr4_pdaf_strips_2d`, and `sample_gr4_frame_2d_with_ring`
//!   (`GR4_ZAF_U16_CLIP = 48,497`, `SM=9/20/21/23(200Hz)/26(400Hz)`).
//! - For all other camera profiles (`ricoh_gr3`, `ricoh_gr3x`, `fuji_x100vi`,
//!   `fuji_xt30iii`, `fuji_xt30iii_xf23`, `ref_ff_dualpixel`,
//!   `ref_compact_cdaf`, or custom TOML): calls `LayeredScenePatch` +
//!   `CachedPatchRenderer` + `CalibratedExposure` + `compute_cdaf_2d` +
//!   `correlate_1d_rows` with zoom/aperture sampling, and omits phase tensors
//!   completely on CDAF-only bodies (`ValidMask::PHASE_STRIPS == 0`).

use crate::camera::CameraProfile;
use crate::canonical::{
    read_canonical_bundle, read_teacher_overlay, CanonicalRecord, IndexEntry, TeacherEntry, DP_H,
    DP_W, MASK_H, MASK_W,
};
use crate::decode::{resize_f32_nearest, resize_rgb8_area, resize_u8_area};
use crate::disk::{
    check_disk_headroom, dir_size_bytes, query_disk_stats, remove_stale_parts, sha256_file,
    write_json_atomic,
};
use crate::error::{DataError, DataResult};
use crate::leakage::LeakageFence;
use crate::report::{PipelineReport, SkipEvent};
use crate::shard::{
    read_shard_header, write_shard_version, CorpusManifest, RawTensor, ShardManifestEntry,
    ShardVersion, ShardWriteSpec, TensorGroup, MANIFEST_SCHEMA,
};
use crate::types::{regime, CorpusSplit, DepthKind, ShardKind, SkipReason, ValidMask};
use gr_af_core::profiles::ricoh_gr4;
use gr_af_core::{
    AfFrameObs, CdafSample, FrameAfCommand, MotorDir, SensorModeRequest, SensorReadoutMode,
    PHASE_CORR_TAPS, PHASE_RAW_MAX_ROWS, PHASE_U16_PEDESTAL, PHASE_U16_SCALE,
};
use gr_sim_camera::gr4_plant::{
    gr4_coc_um, gr4_mode_exposures, gr4_regime_roi_bbox_norm, render_gr4_frame_2d,
    render_gr4_pdaf_strips_2d, sample_gr4_frame_2d_with_ring, Gr4MultiRatePlant, Gr4PlantInit,
    Gr4PlantTolerance, Gr4Readout2dParams, PlantRealism, ZafWave2dRing,
    ZAF_RING_PAN_INVALIDATE_RAD_S,
};
use gr_sim_camera::{
    compute_cdaf_2d, correlate_1d_rows, inpaint_invalid, roi_tile_centers_norm,
    split_pupil_k_pd_um_per_px, CachedPatchRenderer, CalibratedExposure, CorrelationMode,
    LayeredScenePatch, NoiselessFrame, PatchGeometry, PdafZoneInput, ReadNoiseMode, ReadoutScratch,
    SensorNoiseCalibration, SimRng, ADC_CLIP_THRESHOLD, DEFAULT_EV_LADDER,
    PDAF_HALF_PUPIL_THROUGHPUT,
};
use gr_sim_world::{
    apply_specular_boost, fnv1a_64, linear_to_srgb_u8, srgb_u8_to_linear,
    DEFAULT_SPECULAR_THRESHOLD_LINEAR,
};
use half::f16;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

pub const STRIP_ROWS: usize = PHASE_RAW_MAX_ROWS; // 9
pub const STRIP_W: usize = 116; // PatchGeometry::default().pdaf_w() = 96 + 2*10
pub const CDAF_DIM: usize = 50;
pub const SCALAR_DIM: usize = 26;
pub const SCENE_SCALAR_DIM: usize = 12;
pub const PREV_SCALAR_DIM: usize = 10;
pub const ZONE_DIM: usize = 10;
pub const ROI_LUMA_W: usize = 48;
pub const ROI_LUMA_H: usize = 32;
pub const YCC_HI_W: usize = 192;
pub const YCC_HI_H: usize = 128;
pub const YCC_LO_W: usize = 128;
pub const YCC_LO_H: usize = 96;

// `AFDSHD02` additive observation dimensions (strict superset of `AFDSHD01`).
pub const NATIVE_ROI_W: usize = 64;
pub const NATIVE_ROI_H: usize = 64;
pub const SUBTILE_GRID: usize = 4;
pub const SUBTILE_CH: usize = 16; // 4 octaves * (brenner, lap, tenengrad) + 4 tile stats
pub const ROI_EXP_META_DIM: usize = 8;
pub const PHASE_STACK_MAX_K: usize = 8;
pub const STACK_FRAME_META_DIM: usize = 5;
pub const STACK_SUMMARY_DIM: usize = 8;
pub const PAIR_META_DIM: usize = 12;
const DARK_STACK_PAN_PROB: f64 = 0.12;

const APERTURE_STOPS: [f64; 7] = [1.8, 2.0, 2.8, 4.0, 5.6, 8.0, 11.0];

#[derive(Debug, Clone)]
pub struct BuildOptions {
    pub work_dir: PathBuf,
    pub fence_path: PathBuf,
    pub manifest_path: PathBuf,
    pub calibration_path: PathBuf,
    pub camera: CameraProfile,
    pub sources_filter: Vec<String>,
    pub seed: u64,
    pub scenenet_per_image: usize,
    pub split_pupil_per_image: usize,
    pub defocus2_per_image: usize,
    pub defocus3_per_image: usize,
    pub shard_prefix: String,
    pub shard_version: ShardVersion,
    pub min_free_pct: f64,
    pub purge_raw: bool,
    pub purge_canonical: bool,
    pub strict: bool,
    pub allow_empty: bool,
}

impl BuildOptions {
    pub fn new(
        work_dir: PathBuf,
        fence_path: PathBuf,
        manifest_path: PathBuf,
        calibration_path: PathBuf,
        camera: CameraProfile,
    ) -> Self {
        Self {
            work_dir,
            fence_path,
            manifest_path,
            calibration_path,
            camera,
            sources_filter: Vec::new(),
            seed: 20_261_225,
            scenenet_per_image: 1,
            split_pupil_per_image: 2,
            defocus2_per_image: 1,
            defocus3_per_image: 1,
            shard_prefix: String::new(),
            shard_version: ShardVersion::V1,
            min_free_pct: 20.0,
            purge_raw: false,
            purge_canonical: false,
            strict: false,
            allow_empty: false,
        }
    }
}

fn srgb_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut a = [0.0f32; 256];
        for (i, slot) in a.iter_mut().enumerate() {
            *slot = srgb_u8_to_linear(i as u8);
        }
        a
    })
}

fn lin_to_srgb_lut() -> &'static [u8; 4097] {
    static LUT: OnceLock<[u8; 4097]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut a = [0u8; 4097];
        for (i, slot) in a.iter_mut().enumerate() {
            *slot = linear_to_srgb_u8((i as f32) / 4096.0);
        }
        a
    })
}

#[inline]
fn fast_srgb_u8(lin: f32) -> u8 {
    let idx = (lin.clamp(0.0, 1.0) * 4096.0 + 0.5) as usize;
    lin_to_srgb_lut()[idx.min(4096)]
}

#[inline]
fn finite_f32(v: f64) -> f32 {
    if v.is_finite() {
        (v as f32).clamp(-1.0e9, 1.0e9)
    } else {
        0.0
    }
}

#[inline]
fn f16_bits(v: f32) -> u16 {
    if v.is_finite() {
        f16::from_f32(v.clamp(-65_000.0, 65_000.0)).to_bits()
    } else {
        0
    }
}

#[inline]
fn quantize_zaf_u16(adc: f32) -> u16 {
    let q = (f64::from(adc) * f64::from(PHASE_U16_SCALE)).round() + f64::from(PHASE_U16_PEDESTAL);
    q.clamp(0.0, 65_535.0) as u16
}

fn sample_ev(rng: &mut SimRng) -> f64 {
    let idx = rng.int_inclusive(0, (DEFAULT_EV_LADDER.len() - 1) as i32) as usize;
    DEFAULT_EV_LADDER[idx]
}

fn sample_shooting_aperture(wide_f: f64, min_f: f64, rng: &mut SimRng) -> f64 {
    let mut cands = [0.0f64; 9];
    let mut n = 0usize;
    cands[n] = wide_f;
    n += 1;
    for &s in &APERTURE_STOPS {
        if s > wide_f + 0.05 && s < min_f - 0.05 {
            cands[n] = s;
            n += 1;
        }
    }
    if min_f > wide_f + 0.05 {
        cands[n] = min_f;
        n += 1;
    }
    let idx = rng.int_inclusive(0, (n - 1) as i32) as usize;
    cands[idx]
}

fn sample_distance_m(cam: &CameraProfile, rng: &mut SimRng) -> f64 {
    let u = rng.next_f64();
    let mfd = cam.mfd_macro_m.max(0.08);
    if u < 0.20 {
        rng.uniform(mfd, 0.55_f64.max(mfd + 0.1))
    } else if u < 0.50 {
        rng.uniform(0.55, 2.2)
    } else if u < 0.80 {
        rng.uniform(2.2, 8.0)
    } else {
        rng.uniform(8.0, 50.0)
    }
}

fn sample_tolerance(cam: &CameraProfile, seed: u64, rng: &mut SimRng) -> Gr4PlantTolerance {
    if rng.bernoulli(0.15) {
        return Gr4PlantTolerance::nominal();
    }
    if cam.is_gr4_exact() {
        return Gr4PlantTolerance::sample(PlantRealism::DomainRandomized, seed);
    }
    let t = cam.tolerance;
    Gr4PlantTolerance {
        phase_gain_scale: rng.uniform(t.phase_gain_min, t.phase_gain_max),
        backlash_delta_pulses: rng.int_inclusive(-t.backlash_delta_abs, t.backlash_delta_abs),
        read_noise_scale: rng.uniform(t.read_noise_scale_min, t.read_noise_scale_max),
        cal_offset_pulses: rng.uniform(-t.cal_offset_pulses_abs, t.cal_offset_pulses_abs),
    }
}

fn distance_regime(d_m: f64) -> u32 {
    if d_m < 0.5 {
        regime::MACRO_CLOSE
    } else if d_m < 2.2 {
        regime::MID_PORTRAIT
    } else if d_m < 8.0 {
        regime::STREET_MID
    } else {
        regime::FAR_INFINITY
    }
}

fn group_hash(source_id: &str, group_id: &str) -> u64 {
    fnv1a_64(&format!(
        "{source_id}\0{}",
        group_id.trim().to_ascii_lowercase()
    ))
}

/// Converts a canonical record into scene-linear RGB + luma.
/// - `is_native_raw`: kept strictly unclipped (zero inverse-CRF, zero boost!).
/// - sRGB: exact IEC 61966-2-1 inverse-CRF + `apply_specular_boost` on highlights.
fn prepare_linear_scene(rec: &CanonicalRecord, spec_boost: f32) -> (Vec<f32>, Vec<f32>, bool) {
    let n = (rec.header.w as usize) * (rec.header.h as usize);
    if rec.header.is_native_raw {
        if let Some(lin) = &rec.linear_rgb {
            let mut luma = Vec::with_capacity(n);
            let mut has_spec = false;
            for i in 0..n {
                let y = 0.2126 * lin[i * 3] + 0.7152 * lin[i * 3 + 1] + 0.0722 * lin[i * 3 + 2];
                let yf = if y.is_finite() && y > 0.0 { y } else { 0.0 };
                if yf > 1.2 {
                    has_spec = true;
                }
                luma.push(yf);
            }
            return (lin.clone(), luma, has_spec);
        }
    }
    let lut = srgb_lut();
    let mut rgb = Vec::with_capacity(n * 3);
    let mut luma = Vec::with_capacity(n);
    let mut has_spec = false;
    for i in 0..n {
        let raw = [
            lut[usize::from(rec.srgb8[i * 3])],
            lut[usize::from(rec.srgb8[i * 3 + 1])],
            lut[usize::from(rec.srgb8[i * 3 + 2])],
        ];
        let (boosted, y) =
            apply_specular_boost(raw, DEFAULT_SPECULAR_THRESHOLD_LINEAR as f32, spec_boost);
        if y > 1.2 {
            has_spec = true;
        }
        rgb.extend_from_slice(&boosted);
        luma.push(y);
    }
    (rgb, luma, has_spec)
}

/// Fast O(1)-per-pixel 2-pass separable box blur (horizontal + vertical) on a
/// 3-channel interleaved linear `f32` buffer.
fn box_blur_rgb(src: &[f32], w: usize, h: usize, rad: usize) -> Vec<f32> {
    if rad == 0 {
        return src.to_vec();
    }
    let r = rad
        .min(w.saturating_sub(1) / 2)
        .min(h.saturating_sub(1) / 2);
    if r == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0.0f32; w * h * 3];
    let mut out = vec![0.0f32; w * h * 3];
    let inv = 1.0 / ((2 * r + 1) as f32);
    // Horizontal pass (clamp-to-edge).
    for y in 0..h {
        let row = &src[y * w * 3..(y + 1) * w * 3];
        let dst = &mut tmp[y * w * 3..(y + 1) * w * 3];
        let mut s0 = row[0] * (r as f32);
        let mut s1 = row[1] * (r as f32);
        let mut s2 = row[2] * (r as f32);
        for x in 0..=r {
            s0 += row[x * 3];
            s1 += row[x * 3 + 1];
            s2 += row[x * 3 + 2];
        }
        for x in 0..w {
            dst[x * 3] = s0 * inv;
            dst[x * 3 + 1] = s1 * inv;
            dst[x * 3 + 2] = s2 * inv;
            let add = (x + r + 1).min(w - 1);
            let sub = x.saturating_sub(r);
            s0 += row[add * 3] - row[sub * 3];
            s1 += row[add * 3 + 1] - row[sub * 3 + 1];
            s2 += row[add * 3 + 2] - row[sub * 3 + 2];
        }
    }
    // Vertical pass (clamp-to-edge).
    let mut col_sum = vec![0.0f32; w * 3];
    let top = &tmp[0..w * 3];
    for i in 0..w * 3 {
        col_sum[i] = top[i] * (r as f32);
    }
    for y in 0..=r {
        let row = &tmp[y * w * 3..(y + 1) * w * 3];
        for i in 0..w * 3 {
            col_sum[i] += row[i];
        }
    }
    for y in 0..h {
        let dst = &mut out[y * w * 3..(y + 1) * w * 3];
        for i in 0..w * 3 {
            dst[i] = col_sum[i] * inv;
        }
        let add = (y + r + 1).min(h - 1);
        let sub = y.saturating_sub(r);
        let ra = &tmp[add * w * 3..(add + 1) * w * 3];
        let rs = &tmp[sub * w * 3..(sub + 1) * w * 3];
        for i in 0..w * 3 {
            col_sum[i] += ra[i] - rs[i];
        }
    }
    out
}

/// Renders a defocused `Small YCC` live-view frame on the camera's native LV
/// grid (`lv_raw_w x lv_raw_h`, e.g. `736x512` for `ricoh_gr4`) using a
/// depth-dependent CoC blur pyramid + `CalibratedExposure` shot/read noise
/// (with sensor-to-LV binning variance) + ISP tone curve + BT.601 YCbCr, then
/// area-downsamples to planar `CHW` `192x128` and `128x96`.
struct SmallYccReq<'a> {
    lin_rgb: &'a [f32],
    depth_m: Option<&'a [f32]>,
    sw: usize,
    sh: usize,
    cam: &'a CameraProfile,
    fl_mm: f64,
    af_f: f64,
    focus_rel_pulse: f64,
    fallback_depth_m: f64,
    exp: &'a CalibratedExposure,
}

fn render_small_ycc(req: &SmallYccReq<'_>, rng: &mut SimRng) -> (Vec<u8>, Vec<u8>) {
    let SmallYccReq {
        lin_rgb,
        depth_m,
        sw,
        sh,
        cam,
        fl_mm,
        af_f,
        focus_rel_pulse,
        fallback_depth_m,
        exp,
    } = *req;
    // CoC radius in canonical-image pixels scaled to the camera's sensor width,
    // quantized to a 4-level blur pyramid on the LV-resolution-equivalent grid.
    let lv_w = cam.lv_raw_w as usize;
    let lv_h = cam.lv_raw_h as usize;
    let lv_px_um = (cam.sensor_width_mm * 1_000.0) / (lv_w as f64);
    let canon_px_um = (cam.sensor_width_mm * 1_000.0) / (sw as f64);
    let lv_to_canon = lv_px_um / canon_px_um;

    // 4-tier blur pyramid (radii 0, 2, 5, 11 in canonical px, scaled from 736x512 CoC).
    let r1 = (2.0 * lv_to_canon).round().max(1.0) as usize;
    let r2 = (5.0 * lv_to_canon).round().max(2.0) as usize;
    let r3 = (11.0 * lv_to_canon).round().max(4.0) as usize;
    let b1 = box_blur_rgb(lin_rgb, sw, sh, r1);
    let b2 = box_blur_rgb(&b1, sw, sh, r2.saturating_sub(r1).max(1));
    let b3 = box_blur_rgb(&b2, sw, sh, r3.saturating_sub(r2).max(1));

    // Composite spatially varying defocus in linear space, then apply
    // CalibratedExposure sensor noise on the exact `lv_w x lv_h` -> `192x128`
    // downsampled stream (binning `bin_k` native pixels per LV pixel).
    let mut defoc = vec![0.0f32; sw * sh * 3];
    let fallback_p = cam.depth_m_to_rel_pulse_at(fallback_depth_m, fl_mm);
    let tiers = [0.0f32, 2.0, 5.0, 11.0];
    for i in 0..sw * sh {
        let p = match depth_m {
            Some(dm) if dm[i].is_finite() && dm[i] > 0.0 => {
                cam.depth_m_to_rel_pulse_at(f64::from(dm[i]), fl_mm)
            }
            _ => fallback_p,
        };
        let dz_um = (p - focus_rel_pulse).abs() * cam.um_per_pulse;
        let coc_rad_lv = (0.5 * gr4_coc_um(dz_um, af_f) / lv_px_um) as f32;
        let (lo, hi, t) = if coc_rad_lv <= tiers[1] {
            (
                lin_rgb,
                b1.as_slice(),
                (coc_rad_lv / tiers[1]).clamp(0.0, 1.0),
            )
        } else if coc_rad_lv <= tiers[2] {
            (
                b1.as_slice(),
                b2.as_slice(),
                ((coc_rad_lv - tiers[1]) / (tiers[2] - tiers[1])).clamp(0.0, 1.0),
            )
        } else {
            (
                b2.as_slice(),
                b3.as_slice(),
                ((coc_rad_lv - tiers[2]) / (tiers[3] - tiers[2])).clamp(0.0, 1.0),
            )
        };
        let o = i * 3;
        defoc[o] = lo[o] + (hi[o] - lo[o]) * t;
        defoc[o + 1] = lo[o + 1] + (hi[o + 1] - lo[o + 1]) * t;
        defoc[o + 2] = lo[o + 2] + (hi[o + 2] - lo[o + 2]) * t;
    }

    // Resample to 192x128 & 128x96 after modeling `lv_w x lv_h` (736x512)
    // subsampled ADC clipping + shot/read noise (effective coadd = LV->out area
    // ratio clamped to [1, 8], using `CalibratedExposure::sample_noisy_into`).
    let hi_lin = crate::decode::resize_rgbf32_area(&defoc, sw, sh, YCC_HI_W, YCC_HI_H);
    let mut hi_noisy = vec![0.0f32; hi_lin.len()];
    let lv_bin = ((lv_w * lv_h) / (YCC_HI_W * YCC_HI_H)).clamp(1, 8) as u8;
    exp.sample_noisy_into(&hi_lin, &mut hi_noisy, 1.0, lv_bin, rng);

    let mut ycc_hi_hwc = vec![0u8; YCC_HI_W * YCC_HI_H * 3];
    let mut ycc_hi = vec![0u8; YCC_HI_W * YCC_HI_H * 3];
    let plane_hi = YCC_HI_W * YCC_HI_H;
    let inv_wh = (1.0 / exp.white_headroom.max(0.1)) as f32;
    for i in 0..plane_hi {
        // Simple camera ISP highlight-shoulder + sRGB gamma -> BT.601 full-range YCbCr.
        let r = f32::from(fast_srgb_u8(hi_noisy[i * 3].max(0.0) * inv_wh));
        let g = f32::from(fast_srgb_u8(hi_noisy[i * 3 + 1].max(0.0) * inv_wh));
        let b = f32::from(fast_srgb_u8(hi_noisy[i * 3 + 2].max(0.0) * inv_wh));
        let y = (0.299 * r + 0.587 * g + 0.114 * b)
            .round()
            .clamp(0.0, 255.0) as u8;
        let cb = (128.0 - 0.168_736 * r - 0.331_264 * g + 0.5 * b)
            .round()
            .clamp(0.0, 255.0) as u8;
        let cr = (128.0 + 0.5 * r - 0.418_688 * g - 0.081_312 * b)
            .round()
            .clamp(0.0, 255.0) as u8;
        ycc_hi[i] = y;
        ycc_hi[plane_hi + i] = cb;
        ycc_hi[2 * plane_hi + i] = cr;
        ycc_hi_hwc[i * 3] = y;
        ycc_hi_hwc[i * 3 + 1] = cb;
        ycc_hi_hwc[i * 3 + 2] = cr;
    }
    let ycc_lo_hwc = resize_rgb8_area(&ycc_hi_hwc, YCC_HI_W, YCC_HI_H, YCC_LO_W, YCC_LO_H);
    let plane_lo = YCC_LO_W * YCC_LO_H;
    let mut ycc_lo = vec![0u8; plane_lo * 3];
    for i in 0..plane_lo {
        ycc_lo[i] = ycc_lo_hwc[i * 3];
        ycc_lo[plane_lo + i] = ycc_lo_hwc[i * 3 + 1];
        ycc_lo[2 * plane_lo + i] = ycc_lo_hwc[i * 3 + 2];
    }
    (ycc_hi, ycc_lo)
}

struct PatchCrop {
    luma: Vec<f32>,
    depth_m: Vec<f32>,
    subject_depth_m: f64,
    subject_rel_pulse: f64,
    bg_rel_pulse: f64,
    is_bimodal: bool,
    fg_tiles9: [f32; 9],
    fg_tiles16: [f32; SUBTILE_GRID * SUBTILE_GRID],
    tile_rel_pulse16: [f64; SUBTILE_GRID * SUBTILE_GRID],
    row_fg9: [f32; STRIP_ROWS],
    used_synth_surface: bool,
    low_contrast: bool,
    horizontal_only: bool,
    periodic_alias: bool,
    has_specular: bool,
}

struct CropCtx<'a> {
    luma: &'a [f32],
    depth_m: Option<&'a [f32]>,
    depth_kind: DepthKind,
    sw: usize,
    sh: usize,
    geom: &'a PatchGeometry,
    cam: &'a CameraProfile,
    fl_mm: f64,
}

fn extract_patch_crop(ctx: &CropCtx<'_>, rng: &mut SimRng) -> PatchCrop {
    let cw = ctx.geom.canvas_w();
    let ch = ctx.geom.canvas_h();
    let mut patch_luma = vec![0.0f32; cw * ch];
    let mut patch_depth = vec![f32::NAN; cw * ch];

    let x0_max = ctx.sw.saturating_sub(cw);
    let y0_max = ctx.sh.saturating_sub(ch);
    let x0 = if x0_max > 0 {
        rng.int_inclusive(0, x0_max as i32) as usize
    } else {
        0
    };
    let y0 = if y0_max > 0 {
        rng.int_inclusive(0, y0_max as i32) as usize
    } else {
        0
    };
    let hflip = rng.bernoulli(0.5);

    for y in 0..ch {
        let sy = if ctx.sh >= ch {
            y0 + y
        } else {
            ((y * ctx.sh) / ch).min(ctx.sh - 1)
        };
        for x in 0..cw {
            let xx = if hflip { cw - 1 - x } else { x };
            let sx = if ctx.sw >= cw {
                x0 + xx
            } else {
                ((xx * ctx.sw) / cw).min(ctx.sw - 1)
            };
            let si = sy * ctx.sw + sx;
            patch_luma[y * cw + x] = ctx.luma[si];
            if let Some(dm) = ctx.depth_m {
                patch_depth[y * cw + x] = dm[si];
            }
        }
    }

    // Check if native/teacher depth covers enough of the ROI; otherwise place
    // the real image texture onto a sampled planar, tilted, or 2-layer
    // FG/BG surface (exact for on-S1 PDAF/DfD defocus, flagged SYNTH_SURFACE_DEPTH).
    let px = ctx.geom.pad_x();
    let py = ctx.geom.pad_y();
    let rw = ctx.geom.roi_w;
    let rh = ctx.geom.roi_h;
    let mut valid_cnt = 0usize;
    if ctx.depth_m.is_some() && ctx.depth_kind != DepthKind::None {
        for y in py..py + rh {
            for x in px..px + rw {
                let d = patch_depth[y * cw + x];
                if d.is_finite() && (0.04..=200.0).contains(&d) {
                    valid_cnt += 1;
                }
            }
        }
    }

    let used_synth_surface = valid_cnt * 4 < rw * rh;
    let mut synth_bimodal = false;
    if used_synth_surface {
        let fg_d = sample_distance_m(ctx.cam, rng);
        let u = rng.next_f64();
        if u < 0.35 {
            // 2-layer busy-BG/FG occlusion split (vertical, horizontal, or center box).
            synth_bimodal = true;
            let bg_d = (fg_d * rng.uniform(1.8, 6.0)).clamp(fg_d + 0.3, 60.0);
            let split_x = px + ((rw as f64 * rng.uniform(0.32, 0.68)) as usize);
            let left_fg = rng.bernoulli(0.5);
            for y in 0..ch {
                for x in 0..cw {
                    let is_fg = if left_fg { x < split_x } else { x >= split_x };
                    patch_depth[y * cw + x] = (if is_fg { fg_d } else { bg_d }) as f32;
                }
            }
        } else if u < 0.65 {
            // Gently tilted plane.
            let slope = rng.uniform(-0.18, 0.18) * fg_d;
            for y in 0..ch {
                for x in 0..cw {
                    let t = (x as f64 / cw as f64) - 0.5;
                    patch_depth[y * cw + x] = (fg_d + slope * t).clamp(0.08, 120.0) as f32;
                }
            }
        } else {
            patch_depth.fill(fg_d as f32);
        }
    } else {
        // Clamp valid range, mask outliers to NaN, and inpaint small sensor holes.
        for d in &mut patch_depth {
            if !d.is_finite() || *d < 0.04 || *d > 200.0 {
                *d = f32::NAN;
            }
        }
        inpaint_invalid(&mut patch_depth, cw, ch, true, 2.0);
        // If relative-only depth, rescale median into a realistic camera distance.
        if ctx.depth_kind == DepthKind::RelativeOnly {
            let mut tmp = Vec::with_capacity(rw * rh / 4);
            for y in (py..py + rh).step_by(2) {
                for x in (px..px + rw).step_by(2) {
                    let d = patch_depth[y * cw + x];
                    if d.is_finite() && d > 0.0 {
                        tmp.push(d);
                    }
                }
            }
            if !tmp.is_empty() {
                tmp.sort_by(f32::total_cmp);
                let med = f64::from(tmp[tmp.len() / 2]).max(0.05);
                let target = sample_distance_m(ctx.cam, rng);
                let sc = (target / med) as f32;
                for d in &mut patch_depth {
                    *d = (*d * sc).clamp(0.08, 120.0);
                }
            }
        }
        for d in &mut patch_depth {
            if !d.is_finite() || *d < 0.04 {
                *d = 2.0;
            }
        }
    }

    // Small targeted fraction (6%) of texture stress: horizontal-only or periodic grating
    // blended onto low-diversity synthetic-surface crops? Keep real textures intact and
    // measure actual horizontal-only / low-contrast / periodic / specular statistics!
    let mut roi_depths = Vec::with_capacity(rw * rh);
    let (mut gx_sum, mut gy_sum, mut l_sum, mut l_sq, mut spec_cnt) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize);
    for y in py..py + rh {
        for x in px..px + rw {
            let v = f64::from(patch_luma[y * cw + x]);
            if v > 1.2 {
                spec_cnt += 1;
            }
            let vc = v.min(2.0);
            l_sum += vc;
            l_sq += vc * vc;
            let dx = f64::from(patch_luma[y * cw + x + 1] - patch_luma[y * cw + x])
                .abs()
                .min(2.0);
            let dy = f64::from(patch_luma[(y + 1) * cw + x] - patch_luma[y * cw + x])
                .abs()
                .min(2.0);
            gx_sum += dx;
            gy_sum += dy;
            roi_depths.push(patch_depth[y * cw + x]);
        }
    }
    let nf = (rw * rh) as f64;
    let mean = l_sum / nf;
    let std = (l_sq / nf - mean * mean).max(0.0).sqrt();
    let low_contrast = std < 0.025;
    let horizontal_only = (gx_sum + gy_sum) > 1e-3 && gx_sum / (gx_sum + gy_sum) < 0.25;
    let has_specular = spec_cnt * 200 >= rw * rh;

    roi_depths.sort_by(f32::total_cmp);
    let p20_d = f64::from(roi_depths[roi_depths.len() / 5]);
    let p50_d = f64::from(roi_depths[roi_depths.len() / 2]);
    let p80_d = f64::from(roi_depths[(roi_depths.len() * 4) / 5]);
    let p_near = ctx.cam.depth_m_to_rel_pulse_at(p20_d, ctx.fl_mm);
    let p_far = ctx.cam.depth_m_to_rel_pulse_at(p80_d, ctx.fl_mm);
    let is_bimodal = synth_bimodal || (p_near - p_far).abs() >= 12.0;
    let subject_depth_m = if is_bimodal { p20_d } else { p50_d };
    let subject_rel_pulse = ctx.cam.depth_m_to_rel_pulse_at(subject_depth_m, ctx.fl_mm);
    let bg_rel_pulse = p_far;

    // 3x3 GT foreground tile fraction (strictly stored in `gt`, NEVER `obs`).
    let mut fg_tiles9 = [0.0f32; 9];
    let fg_thresh_p = (subject_rel_pulse - 6.0).max(0.0);
    for ty in 0..3 {
        let r0 = py + (ty * rh) / 3;
        let r1 = py + ((ty + 1) * rh) / 3;
        for tx in 0..3 {
            let c0 = px + (tx * rw) / 3;
            let c1 = px + ((tx + 1) * rw) / 3;
            let mut hit = 0usize;
            let mut tot = 0usize;
            for y in r0..r1 {
                for x in c0..c1 {
                    let p = ctx
                        .cam
                        .depth_m_to_rel_pulse_at(f64::from(patch_depth[y * cw + x]), ctx.fl_mm);
                    if !is_bimodal || p >= fg_thresh_p {
                        hit += 1;
                    }
                    tot += 1;
                }
            }
            fg_tiles9[ty * 3 + tx] = (hit as f32) / (tot.max(1) as f32);
        }
    }

    // `AFDSHD02` 4x4 GT foreground tile fraction + median tile rel pulse, and
    // per-PDAF-row GT foreground fraction (strictly stored in `gt`, NEVER `obs`;
    // zero RNG draws so `AFDSHD01` stays bit-identical).
    let mut fg_tiles16 = [0.0f32; SUBTILE_GRID * SUBTILE_GRID];
    let mut tile_rel_pulse16 = [0.0f64; SUBTILE_GRID * SUBTILE_GRID];
    let mut tile_depths = Vec::with_capacity((rw / SUBTILE_GRID + 1) * (rh / SUBTILE_GRID + 1));
    for ty in 0..SUBTILE_GRID {
        let r0 = py + (ty * rh) / SUBTILE_GRID;
        let r1 = py + ((ty + 1) * rh) / SUBTILE_GRID;
        for tx in 0..SUBTILE_GRID {
            let c0 = px + (tx * rw) / SUBTILE_GRID;
            let c1 = px + ((tx + 1) * rw) / SUBTILE_GRID;
            let mut hit = 0usize;
            tile_depths.clear();
            for y in r0..r1 {
                for x in c0..c1 {
                    let d = patch_depth[y * cw + x];
                    tile_depths.push(d);
                    let p = ctx.cam.depth_m_to_rel_pulse_at(f64::from(d), ctx.fl_mm);
                    if !is_bimodal || p >= fg_thresh_p {
                        hit += 1;
                    }
                }
            }
            let idx = ty * SUBTILE_GRID + tx;
            let tot = tile_depths.len().max(1);
            fg_tiles16[idx] = (hit as f32) / (tot as f32);
            if tile_depths.is_empty() {
                tile_rel_pulse16[idx] = subject_rel_pulse;
            } else {
                let mid = tile_depths.len() / 2;
                tile_depths.select_nth_unstable_by(mid, f32::total_cmp);
                tile_rel_pulse16[idx] = ctx
                    .cam
                    .depth_m_to_rel_pulse_at(f64::from(tile_depths[mid]), ctx.fl_mm);
            }
        }
    }
    let mut row_fg9 = [0.0f32; STRIP_ROWS];
    for (ri, ry) in ctx
        .geom
        .pdaf_roi_rows()
        .into_iter()
        .take(STRIP_ROWS)
        .enumerate()
    {
        let y = py + ry.min(rh.saturating_sub(1));
        let mut hit = 0usize;
        for x in px..px + rw {
            let p = ctx
                .cam
                .depth_m_to_rel_pulse_at(f64::from(patch_depth[y * cw + x]), ctx.fl_mm);
            if !is_bimodal || p >= fg_thresh_p {
                hit += 1;
            }
        }
        row_fg9[ri] = (hit as f32) / (rw.max(1) as f32);
    }

    PatchCrop {
        luma: patch_luma,
        depth_m: patch_depth,
        subject_depth_m,
        subject_rel_pulse,
        bg_rel_pulse,
        is_bimodal,
        fg_tiles9,
        fg_tiles16,
        tile_rel_pulse16,
        row_fg9,
        used_synth_surface,
        low_contrast,
        horizontal_only,
        periodic_alias: false,
        has_specular,
    }
}

fn pack_cdaf(c: &CdafSample) -> [f32; CDAF_DIM] {
    let mut out = [0.0f32; CDAF_DIM];
    out[0] = finite_f32(c.fv_hi);
    out[1] = finite_f32(c.fv_lo);
    out[2] = finite_f32(c.luma);
    out[3] = finite_f32(c.noise_floor_est);
    if let Some(d) = &c.detail {
        out[4] = finite_f32(d.fv_hi_h);
        out[5] = finite_f32(d.fv_hi_v);
        out[6] = finite_f32(d.fv_lo_h);
        out[7] = finite_f32(d.fv_lo_v);
        out[8] = finite_f32(d.noise_floor_lo_est);
        out[9] = finite_f32(d.noise_sd_hi_est);
        out[10] = finite_f32(d.noise_sd_lo_est);
        out[11] = finite_f32(d.luma_p99);
        out[12] = finite_f32(d.noise_sigma_est);
        out[13] = finite_f32(d.clipped_fraction);
        for i in 0..9 {
            out[14 + i] = finite_f32(d.tile_fv_hi[i]);
            out[23 + i] = finite_f32(d.tile_fv_lo[i]);
            out[32 + i] = finite_f32(d.tile_noise_floor[i]);
            out[41 + i] = finite_f32(d.tile_clipped_frac[i]);
        }
    }
    out
}

fn sample_roi_luma_u8(
    frame: &NoiselessFrame,
    geom: &PatchGeometry,
    exp: &CalibratedExposure,
    coadd: u8,
    buf: &mut Vec<f32>,
    rng: &mut SimRng,
) -> [u8; ROI_LUMA_W * ROI_LUMA_H] {
    buf.resize(frame.full.len(), 0.0);
    exp.sample_noisy_into(&frame.full, buf, 1.0, coadd.clamp(1, 8), rng);
    let fw = geom.full_w();
    let pad = geom.cdaf_pad;
    let rw = geom.roi_w;
    let rh = geom.roi_h;
    let inv_wh = (1.0 / exp.white_headroom.max(0.1)) as f32;
    let mut out = [0u8; ROI_LUMA_W * ROI_LUMA_H];
    for y in 0..ROI_LUMA_H {
        let y0 = pad + (y * rh) / ROI_LUMA_H;
        let y1 = pad + (((y + 1) * rh) / ROI_LUMA_H).max((y * rh) / ROI_LUMA_H + 1);
        for x in 0..ROI_LUMA_W {
            let x0 = pad + (x * rw) / ROI_LUMA_W;
            let x1 = pad + (((x + 1) * rw) / ROI_LUMA_W).max((x * rw) / ROI_LUMA_W + 1);
            let mut s = 0.0f32;
            let mut cnt = 0u32;
            for yy in y0..y1 {
                for xx in x0..x1 {
                    s += buf[yy * fw + xx].max(0.0);
                    cnt += 1;
                }
            }
            out[y * ROI_LUMA_W + x] = fast_srgb_u8((s / cnt as f32) * inv_wh);
        }
    }
    out
}

struct NativeDfdV2 {
    roi_native: [u16; NATIVE_ROI_H * NATIVE_ROI_W],
    subtile_dfd: [f32; SUBTILE_GRID * SUBTILE_GRID * SUBTILE_CH],
    exp_meta: [f32; ROI_EXP_META_DIM],
}

struct PhaseStackV2 {
    left: Vec<u16>,  // PHASE_STACK_MAX_K * STRIP_ROWS * STRIP_W
    right: Vec<u16>, // PHASE_STACK_MAX_K * STRIP_ROWS * STRIP_W
    frame_meta: [f32; PHASE_STACK_MAX_K * STACK_FRAME_META_DIM],
    summary: [f32; STACK_SUMMARY_DIM],
    valid: bool,
}

impl PhaseStackV2 {
    fn empty(nom_exp: &CalibratedExposure, frame_dt_ms: f64) -> Self {
        let sz = PHASE_STACK_MAX_K * STRIP_ROWS * STRIP_W;
        Self {
            left: vec![0u16; sz],
            right: vec![0u16; sz],
            frame_meta: [0.0f32; PHASE_STACK_MAX_K * STACK_FRAME_META_DIM],
            summary: [
                0.0,
                0.0,
                0.0,
                finite_f32(frame_dt_ms),
                finite_f32((nom_exp.exposure_us as f64) * 1e-3),
                0.0,
                finite_f32(nom_exp.shot_a_norm),
                finite_f32(nom_exp.read_var_norm),
            ],
            valid: false,
        }
    }
}

struct PhasePairV2 {
    left_sum: [u32; STRIP_ROWS * STRIP_W],
    right_sum: [u32; STRIP_ROWS * STRIP_W],
    left_clip: [u32; STRIP_ROWS * 4],
    right_clip: [u32; STRIP_ROWS * 4],
    strip_meta: [u16; 12],
    zones: [u16; 9 * ZONE_DIM],
    meta: [f32; PAIR_META_DIM],
    gt_pair_opt_rel_pulse: f32,
    valid: bool,
}

struct SpV2Extra {
    stack: PhaseStackV2,
    pair: PhasePairV2,
    fg_tiles16: [u16; SUBTILE_GRID * SUBTILE_GRID],
    row_fg9: [u16; STRIP_ROWS],
}

struct DfdV2Extra {
    fg_tiles16: [u16; SUBTILE_GRID * SUBTILE_GRID],
    tile_defocus_um16: [f32; SUBTILE_GRID * SUBTILE_GRID],
    row_fg9: [u16; STRIP_ROWS],
}

fn downsample_2x2(src: &[f32], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut dst = vec![0.0f32; nw * nh];
    for y in 0..nh {
        let y0 = (2 * y).min(h - 1);
        let y1 = (2 * y + 1).min(h - 1);
        for x in 0..nw {
            let x0 = (2 * x).min(w - 1);
            let x1 = (2 * x + 1).min(w - 1);
            dst[y * nw + x] =
                0.25 * (src[y0 * w + x0] + src[y0 * w + x1] + src[y1 * w + x0] + src[y1 * w + x1]);
        }
    }
    (dst, nw, nh)
}

fn accum_octave_ops(
    img: &[f32],
    stride: usize,
    pad: usize,
    w: usize,
    h: usize,
    oct: usize,
    out: &mut [f32; SUBTILE_GRID * SUBTILE_GRID * SUBTILE_CH],
) {
    let max_x = (stride - 1) as isize;
    let max_y = (img.len() / stride - 1) as isize;
    let at = |ix: isize, iy: isize| -> f64 {
        let cx = ix.clamp(0, max_x) as usize;
        let cy = iy.clamp(0, max_y) as usize;
        f64::from(img[cy * stride + cx])
    };
    let ch0 = oct * 3;
    for ty in 0..SUBTILE_GRID {
        let y0 = (ty * h) / SUBTILE_GRID;
        let y1 = (((ty + 1) * h) / SUBTILE_GRID).max((y0 + 1).min(h));
        for tx in 0..SUBTILE_GRID {
            let x0 = (tx * w) / SUBTILE_GRID;
            let x1 = (((tx + 1) * w) / SUBTILE_GRID).max((x0 + 1).min(w));
            let (mut br, mut lp, mut tn, mut cnt) = (0.0f64, 0.0f64, 0.0f64, 0usize);
            for y in y0..y1 {
                let py = (pad + y) as isize;
                for x in x0..x1 {
                    let px = (pad + x) as isize;
                    let c = at(px, py);
                    let l = at(px - 1, py);
                    let r = at(px + 1, py);
                    let u = at(px, py - 1);
                    let d = at(px, py + 1);
                    let ul = at(px - 1, py - 1);
                    let ur = at(px + 1, py - 1);
                    let dl = at(px - 1, py + 1);
                    let dr = at(px + 1, py + 1);
                    let dx = r - l;
                    let dy = d - u;
                    br += dx * dx + dy * dy;
                    let lap = l + r + u + d - 4.0 * c;
                    lp += lap * lap;
                    let gx = 0.25 * ((ur + 2.0 * r + dr) - (ul + 2.0 * l + dl));
                    let gy = 0.25 * ((dl + 2.0 * d + dr) - (ul + 2.0 * u + ur));
                    tn += gx * gx + gy * gy;
                    cnt += 1;
                }
            }
            let inv = 1.0 / (cnt.max(1) as f64);
            let base = (ty * SUBTILE_GRID + tx) * SUBTILE_CH + ch0;
            out[base] = finite_f32(br * inv);
            out[base + 1] = finite_f32(lp * inv);
            out[base + 2] = finite_f32(tn * inv);
        }
    }
}

/// Extracts `AFDSHD02` native-resolution linear-ADC `64x64` crop + `4x4`
/// 4-octave (Brenner, Laplacian, Tenengrad) sub-tile energy grid directly from
/// the *already-sampled* noisy `roi_buf` (zero extra RNG draw, zero 2x photon
/// cheat). Uses strictly controller-visible `nom_exp` for noise/scale metadata.
fn extract_native_dfd_v2(
    noisy_full: &[f32],
    geom: &PatchGeometry,
    nom_exp: &CalibratedExposure,
    cam: &CameraProfile,
    system_sigma_px: f64,
) -> Box<NativeDfdV2> {
    let fw = geom.full_w();
    let pad = geom.cdaf_pad;
    let rw = geom.roi_w;
    let rh = geom.roi_h;

    let ox = pad + rw.saturating_sub(NATIVE_ROI_W) / 2;
    let oy = pad + rh.saturating_sub(NATIVE_ROI_H) / 2;
    let max_x = pad + rw.saturating_sub(1);
    let max_y = pad + rh.saturating_sub(1);
    let mut roi_native = [0u16; NATIVE_ROI_H * NATIVE_ROI_W];
    for y in 0..NATIVE_ROI_H {
        let sy = (oy + y).min(max_y);
        let row = &noisy_full[sy * fw..];
        let dst = &mut roi_native[y * NATIVE_ROI_W..(y + 1) * NATIVE_ROI_W];
        for (x, slot) in dst.iter_mut().enumerate() {
            *slot = f16_bits(row[(ox + x).min(max_x)]);
        }
    }

    let mut subtile_dfd = [0.0f32; SUBTILE_GRID * SUBTILE_GRID * SUBTILE_CH];
    accum_octave_ops(noisy_full, fw, pad, rw, rh, 0, &mut subtile_dfd);

    let mut l0 = vec![0.0f32; rw * rh];
    for y in 0..rh {
        let src = &noisy_full[(pad + y) * fw + pad..(pad + y) * fw + pad + rw];
        l0[y * rw..(y + 1) * rw].copy_from_slice(src);
    }
    let (l1, w1, h1) = downsample_2x2(&l0, rw, rh);
    accum_octave_ops(&l1, w1, 0, w1, h1, 1, &mut subtile_dfd);
    let (l2, w2, h2) = downsample_2x2(&l1, w1, h1);
    accum_octave_ops(&l2, w2, 0, w2, h2, 2, &mut subtile_dfd);
    let (l3, w3, h3) = downsample_2x2(&l2, w2, h2);
    accum_octave_ops(&l3, w3, 0, w3, h3, 3, &mut subtile_dfd);

    for ty in 0..SUBTILE_GRID {
        let y0 = (ty * rh) / SUBTILE_GRID;
        let y1 = ((ty + 1) * rh) / SUBTILE_GRID;
        for tx in 0..SUBTILE_GRID {
            let x0 = (tx * rw) / SUBTILE_GRID;
            let x1 = ((tx + 1) * rw) / SUBTILE_GRID;
            let (mut s, mut sq, mut clip, mut cnt) = (0.0f64, 0.0f64, 0usize, 0usize);
            for y in y0..y1 {
                let row = &l0[y * rw..];
                for &v in &row[x0..x1] {
                    let vf = f64::from(v);
                    s += vf;
                    sq += vf * vf;
                    if v >= ADC_CLIP_THRESHOLD {
                        clip += 1;
                    }
                    cnt += 1;
                }
            }
            let inv = 1.0 / (cnt.max(1) as f64);
            let mean = s * inv;
            let var = (sq * inv - mean * mean).max(0.0);
            let base = (ty * SUBTILE_GRID + tx) * SUBTILE_CH;
            subtile_dfd[base + 12] = finite_f32(mean);
            subtile_dfd[base + 13] = finite_f32(var);
            subtile_dfd[base + 14] = finite_f32((clip as f64) * inv);
            subtile_dfd[base + 15] = finite_f32(nom_exp.pixel_var_norm(mean, 1));
        }
    }

    let exp_meta = [
        finite_f32(nom_exp.shot_a_norm),
        finite_f32(nom_exp.read_var_norm),
        finite_f32(nom_exp.white_headroom),
        finite_f32(nom_exp.signal_scale(1.0)),
        finite_f32(cam.pixel_pitch_um),
        finite_f32(cam.um_per_pulse),
        finite_f32(system_sigma_px),
        f32::from(cam.nominal_backlash_pulses),
    ];
    Box::new(NativeDfdV2 {
        roi_native,
        subtile_dfd,
        exp_meta,
    })
}

fn shift_rows_1d_clamped(src: &[f32], dst: &mut [f32], w: usize, delta_px: f64) {
    if w == 0 || delta_px.abs() <= 1e-6 {
        dst.copy_from_slice(src);
        return;
    }
    let max_x = (w - 1) as f64;
    for (s_row, d_row) in src.chunks_exact(w).zip(dst.chunks_exact_mut(w)) {
        for (x, out) in d_row.iter_mut().enumerate() {
            let u = ((x as f64) + delta_px).clamp(0.0, max_x);
            let i0 = (u.floor() as usize).min(w - 1);
            let i1 = (i0 + 1).min(w - 1);
            let frac = (u - (i0 as f64)) as f32;
            *out = s_row[i0] + frac * (s_row[i1] - s_row[i0]);
        }
    }
}

const PHASE_STACK_MAX_DT_S: f64 = 0.25;
const PHASE_STACK_MAX_CAM_DX_PX: f64 = 48.0;

struct PhaseStackReq<'a> {
    cur: &'a StepObs,
    base_l: &'a [f32],
    base_r: &'a [f32],
    pw: usize,
    n_rows: usize,
    shift_px: f64,
    throughput: f64,
    clip_u16: u16,
    nom_exp: &'a CalibratedExposure,
    true_exp: &'a CalibratedExposure,
    ev: f64,
    frame_dt_ms: f64,
    f_over_pitch_px: f64,
    sr_residual_gain: f64,
}

/// Computes per-chronological-frame horizontal camera-motion drift (`px`)
/// matching `gr_sim_camera::gr4_plant::ZafWaveRawU16Ring::prepare_and_cam_dx`.
///
/// Resets to `0.0` at `last_flush` so a pan-flush frame's own gyro is never
/// integrated. When `reuse_slot0` is true, anchors the origin at the newest
/// frame `k_req - 1` (`0.0`) to stay continuous with `cur`'s reused photon draw
/// while preserving every signed inter-slot delta `dx[t] - dx[t - 1]` unless
/// the re-anchored offset exceeds `±PHASE_STACK_MAX_CAM_DX_PX` and is clamped.
fn compute_phase_stack_cam_dx(
    gyros: &[[f64; 2]; PHASE_STACK_MAX_K],
    k_req: usize,
    last_flush: usize,
    frame_dt_ms: f64,
    px_per_rad: f64,
    reuse_slot0: bool,
) -> [f64; PHASE_STACK_MAX_K] {
    let mut cum = [0.0f64; PHASE_STACK_MAX_K];
    let k = k_req.min(PHASE_STACK_MAX_K);
    if k == 0 || last_flush >= k {
        return cum;
    }
    let dt_s = (frame_dt_ms.max(0.0) * 1e-3).min(PHASE_STACK_MAX_DT_S);
    let gain = if dt_s.is_finite() && px_per_rad.is_finite() {
        dt_s * px_per_rad.max(0.0)
    } else {
        0.0
    };
    for t in (last_flush + 1)..k {
        let gx = if gyros[t][0].is_finite() {
            gyros[t][0]
        } else {
            0.0
        };
        cum[t] =
            (cum[t - 1] + gx * gain).clamp(-PHASE_STACK_MAX_CAM_DX_PX, PHASE_STACK_MAX_CAM_DX_PX);
    }
    if reuse_slot0 {
        let ref_dx = cum[k - 1];
        for d in cum.iter_mut().take(k).skip(last_flush) {
            *d = (*d - ref_dx).clamp(-PHASE_STACK_MAX_CAM_DX_PX, PHASE_STACK_MAX_CAM_DX_PX);
        }
    }
    cum
}

/// Samples a causal, newest-first `K <= 8` multi-row L/R phase stack at `cur`
/// using an isolated `v2_rng` (never touching the `AFDSHD01` RNG stream).
/// When `EV <= 0`, simulates 8 sequential exposures obeying
/// `ZAF_RING_PAN_INVALIDATE_RAD_S` gyro-pan flush (flushed older slots are
/// zeroed) and applies per-slot sub-threshold horizontal `cam_dx` gyro drift
/// prior to each slot's independent shot/read noise draw; when
/// `cur.stack_n == 1`, slot 0 reuses `cur`'s exact photon draw.
fn sample_phase_stack_v2(req: &PhaseStackReq<'_>, v2_rng: &mut SimRng) -> PhaseStackV2 {
    let mut out = PhaseStackV2::empty(req.nom_exp, req.frame_dt_ms);
    if !req.cur.has_phase || req.base_l.is_empty() || req.base_l.len() != req.base_r.len() {
        return out;
    }
    let k_req = if req.ev <= 0.0 { PHASE_STACK_MAX_K } else { 1 };
    let reuse_slot0 = req.cur.stack_n == 1;
    let mut gyros = [[0.0f64; 2]; PHASE_STACK_MAX_K];
    let pan_idx = if k_req > 1 && v2_rng.bernoulli(DARK_STACK_PAN_PROB) {
        Some(v2_rng.int_inclusive(1, (k_req - 1) as i32) as usize)
    } else {
        None
    };
    for (t, g) in gyros.iter_mut().enumerate().take(k_req) {
        if Some(t) == pan_idx {
            let omega = v2_rng.uniform(0.16, 0.45);
            let ang = v2_rng.uniform(0.0, std::f64::consts::TAU);
            *g = [omega * ang.cos(), omega * ang.sin()];
        } else if t + 1 == k_req && reuse_slot0 {
            *g = [f64::from(req.cur.scalar[12]), f64::from(req.cur.scalar[13])];
        } else {
            *g = [v2_rng.normal(0.0, 0.015), v2_rng.normal(0.0, 0.015)];
        }
    }
    let mut last_flush = 0usize;
    let mut pan_flushed = false;
    for (t, g) in gyros.iter().enumerate().take(k_req).skip(1) {
        if g[0].hypot(g[1]) > ZAF_RING_PAN_INVALIDATE_RAD_S {
            last_flush = t;
            pan_flushed = true;
        }
    }
    let k_valid = (k_req - last_flush).clamp(1, k_req);

    let sw = req.pw.min(STRIP_W);
    let n_rows = req.n_rows.min(STRIP_ROWS);
    let plane = STRIP_ROWS * STRIP_W;
    let need_draw = k_valid > 1 || !reuse_slot0;
    let mut sh_l = Vec::new();
    let mut sh_r = Vec::new();
    let mut nl = Vec::new();
    let mut nr = Vec::new();
    let cam_dx_by_t = if need_draw {
        let n_samp = req.base_l.len();
        sh_l.resize(n_samp, 0.0);
        sh_r.resize(n_samp, 0.0);
        nl.resize(n_samp, 0.0);
        nr.resize(n_samp, 0.0);
        let px_per_rad = req.f_over_pitch_px.max(0.0) * req.sr_residual_gain.max(0.0);
        compute_phase_stack_cam_dx(
            &gyros,
            k_req,
            last_flush,
            req.frame_dt_ms,
            px_per_rad,
            reuse_slot0,
        )
    } else {
        [0.0f64; PHASE_STACK_MAX_K]
    };

    for slot in 0..k_req {
        let t = k_req - 1 - slot; // slot 0 = newest
        let [gx, gy] = gyros[t];
        let age_ms = (slot as f64) * req.frame_dt_ms;
        let mo = slot * STACK_FRAME_META_DIM;
        if slot >= k_valid {
            out.frame_meta[mo..mo + STACK_FRAME_META_DIM].copy_from_slice(&[
                0.0,
                finite_f32(age_ms),
                finite_f32(gx),
                finite_f32(gy),
                0.0,
            ]);
            continue;
        }
        let po = slot * plane;
        let mut clip_cnt = 0usize;
        let mut tot_cnt = 0usize;
        if slot == 0 && reuse_slot0 {
            for r in 0..n_rows {
                let ro = r * STRIP_W;
                for x in 0..sw {
                    let ql = req.cur.left_sum[ro + x].min(u32::from(u16::MAX)) as u16;
                    let qr = req.cur.right_sum[ro + x].min(u32::from(u16::MAX)) as u16;
                    out.left[po + ro + x] = ql;
                    out.right[po + ro + x] = qr;
                    clip_cnt += usize::from(ql >= req.clip_u16) + usize::from(qr >= req.clip_u16);
                    tot_cnt += 2;
                }
            }
        } else {
            let cam_dx = cam_dx_by_t[t];
            shift_rows_1d_clamped(req.base_l, &mut sh_l, req.pw, cam_dx + 0.5 * req.shift_px);
            shift_rows_1d_clamped(req.base_r, &mut sh_r, req.pw, cam_dx - 0.5 * req.shift_px);
            req.true_exp
                .sample_noisy_into(&sh_l, &mut nl, req.throughput, 1, v2_rng);
            req.true_exp
                .sample_noisy_into(&sh_r, &mut nr, req.throughput, 1, v2_rng);
            for r in 0..n_rows {
                let so = r * req.pw;
                let ro = r * STRIP_W;
                if so + sw > nl.len() {
                    break;
                }
                for x in 0..sw {
                    let ql = quantize_zaf_u16(nl[so + x]);
                    let qr = quantize_zaf_u16(nr[so + x]);
                    out.left[po + ro + x] = ql;
                    out.right[po + ro + x] = qr;
                    clip_cnt += usize::from(ql >= req.clip_u16) + usize::from(qr >= req.clip_u16);
                    tot_cnt += 2;
                }
            }
        }
        let cf = (clip_cnt as f64) / (tot_cnt.max(1) as f64);
        out.frame_meta[mo..mo + STACK_FRAME_META_DIM].copy_from_slice(&[
            1.0,
            finite_f32(age_ms),
            finite_f32(gx),
            finite_f32(gy),
            finite_f32(cf),
        ]);
    }
    out.summary = [
        k_req as f32,
        k_valid as f32,
        if pan_flushed { 1.0 } else { 0.0 },
        finite_f32(req.frame_dt_ms),
        finite_f32((req.nom_exp.exposure_us as f64) * 1e-3),
        if reuse_slot0 { 1.0 } else { 0.0 },
        finite_f32(req.nom_exp.shot_a_norm),
        finite_f32(req.nom_exp.read_var_norm),
    ];
    out.valid = true;
    out
}

fn make_phase_pair_v2(
    cur: &StepObs,
    pair: Option<(&StepObs, bool)>,
    cam: &CameraProfile,
) -> PhasePairV2 {
    let Some((p, is_prior)) = pair else {
        return PhasePairV2 {
            left_sum: [0u32; STRIP_ROWS * STRIP_W],
            right_sum: [0u32; STRIP_ROWS * STRIP_W],
            left_clip: [0u32; STRIP_ROWS * 4],
            right_clip: [0u32; STRIP_ROWS * 4],
            strip_meta: [0u16; 12],
            zones: [0u16; 9 * ZONE_DIM],
            meta: [0.0f32; PAIR_META_DIM],
            gt_pair_opt_rel_pulse: finite_f32(cur.true_opt_rel_pulse),
            valid: false,
        };
    };
    let valid = cur.has_phase && p.has_phase;
    let dp_cmd = cur.cmd_rel_pulse - p.cmd_rel_pulse;
    let dir_rev = if (cur.motor_dir_f - p.motor_dir_f).abs() > 0.5 {
        1.0
    } else {
        0.0
    };
    PhasePairV2 {
        left_sum: p.left_sum,
        right_sum: p.right_sum,
        left_clip: p.left_clip,
        right_clip: p.right_clip,
        strip_meta: p.strip_meta,
        zones: p.zones,
        meta: [
            if valid { 1.0 } else { 0.0 },
            dp_cmd,
            finite_f32(f64::from(dp_cmd) * cam.um_per_pulse),
            cur.motor_dir_f,
            p.motor_dir_f,
            dir_rev,
            (cur.timestamp_ms - p.timestamp_ms).abs(),
            if is_prior { 1.0 } else { 0.0 },
            p.mode_id,
            f32::from(p.stack_n),
            f32::from(cam.nominal_backlash_pulses),
            finite_f32(cam.um_per_pulse),
        ],
        gt_pair_opt_rel_pulse: finite_f32(p.true_opt_rel_pulse),
        valid,
    }
}

struct StepObs {
    left_sum: [u32; STRIP_ROWS * STRIP_W],
    right_sum: [u32; STRIP_ROWS * STRIP_W],
    left_clip: [u32; STRIP_ROWS * 4],
    right_clip: [u32; STRIP_ROWS * 4],
    strip_meta: [u16; 12],
    taps49: [u16; PHASE_CORR_TAPS],
    zaf_valid_mask: u64,
    zones: [u16; 9 * ZONE_DIM],
    cdaf: [f32; CDAF_DIM],
    scalar: [f32; SCALAR_DIM],
    has_phase: bool,
    best_defocus_um: f32,
    best_conf: f32,
    cmd_rel_pulse: f32,
    motor_dir_f: f32,
    timestamp_ms: f32,
    mode_id: f32,
    stack_n: u16,
    true_opt_rel_pulse: f64,
    roi_luma: Option<[u8; ROI_LUMA_W * ROI_LUMA_H]>,
    native_dfd: Option<Box<NativeDfdV2>>,
    periodic_hint: bool,
}

fn mode_sm_id(m: SensorReadoutMode) -> f32 {
    match m {
        SensorReadoutMode::Sm9Lv60 => 9.0,
        SensorReadoutMode::Sm20Caf50 => 20.0,
        SensorReadoutMode::Sm21Caf100 => 21.0,
        SensorReadoutMode::Sm23Caf200 => 23.0,
        SensorReadoutMode::Sm26Caf400 => 26.0,
    }
}

fn pack_gr4_step(
    fo: &AfFrameObs,
    fl_mm: f64,
    true_opt_rel_pulse: f64,
    roi_luma: Option<[u8; ROI_LUMA_W * ROI_LUMA_H]>,
) -> StepObs {
    let mut left_sum = [0u32; STRIP_ROWS * STRIP_W];
    let mut right_sum = [0u32; STRIP_ROWS * STRIP_W];
    let mut left_clip = [0u32; STRIP_ROWS * 4];
    let mut right_clip = [0u32; STRIP_ROWS * 4];
    let mut strip_meta = [0u16; 12];
    let mut has_phase = false;
    let mut stack_n = 0u16;

    if let Some(raw) = &fo.zaf_raw {
        let sw = usize::from(raw.strip_w).min(STRIP_W);
        let n_rows = (3 * usize::from(raw.rpt_full)).min(STRIP_ROWS);
        for r in 0..n_rows {
            let src_off = r * usize::from(raw.strip_w);
            let dst_off = r * STRIP_W;
            if src_off + sw <= raw.left_sum.len() {
                left_sum[dst_off..dst_off + sw]
                    .copy_from_slice(&raw.left_sum[src_off..src_off + sw]);
                right_sum[dst_off..dst_off + sw]
                    .copy_from_slice(&raw.right_sum[src_off..src_off + sw]);
            }
            left_clip[r * 4..r * 4 + 4].copy_from_slice(&raw.left_clip[r]);
            right_clip[r * 4..r * 4 + 4].copy_from_slice(&raw.right_clip[r]);
        }
        stack_n = u16::from(raw.stack_n);
        strip_meta = [
            raw.k_pd_q6,
            raw.clip_u16,
            raw.effective_age_q2,
            raw.in_box_mask,
            raw.strip_w as u16,
            raw.roi_w as u16,
            raw.half_lag_pad as u16,
            raw.max_lag as u16,
            raw.rpt_full as u16,
            raw.rpt_active as u16,
            stack_n,
            u16::from(raw.stacked_slots),
        ];
        has_phase = raw.stack_n > 0 && raw.in_box_mask != 0;
    }

    let mut taps49 = [0u16; PHASE_CORR_TAPS];
    let mut zaf_valid_mask = 0u64;
    let (mut lag_step, mut tap_sig, mut lr_asym, mut sat_frac, mut valid_slots) =
        (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
    if let Some(zp) = &fo.zaf_profile {
        for (i, &t) in zp.taps.iter().enumerate() {
            taps49[i] = f16_bits(t);
        }
        zaf_valid_mask = zp.valid_mask;
        lag_step = finite_f32(f64::from(zp.lag_step_um));
        tap_sig = finite_f32(f64::from(zp.tap_noise_sigma));
        lr_asym = finite_f32(f64::from(zp.lr_asymmetry));
        sat_frac = finite_f32(f64::from(zp.sat_fraction));
        valid_slots = f32::from(zp.valid_ring_slots);
    }

    let mut zones = [0u16; 9 * ZONE_DIM];
    let mut best_conf = 0.0f32;
    let mut best_defocus_um = 0.0f32;
    let mut periodic_hint = false;
    for z in &fo.obs.pdaf_zones {
        let zi = usize::from(z.zone_id);
        if zi >= 9 {
            continue;
        }
        let o = zi * ZONE_DIM;
        zones[o] = f16_bits(if z.in_pdaf_region { 1.0 } else { 0.0 });
        zones[o + 1] = f16_bits(finite_f32(z.phase_defocus_um));
        zones[o + 2] = f16_bits(finite_f32(z.confidence));
        zones[o + 3] = f16_bits(finite_f32(z.contrast_l));
        zones[o + 4] = f16_bits(finite_f32(z.contrast_r));
        zones[o + 5] = f16_bits(finite_f32(z.sigma_um));
        zones[o + 6] = f16_bits(finite_f32(z.pkr));
        zones[o + 7] = f16_bits(finite_f32(z.hv_ratio));
        zones[o + 8] = f16_bits(finite_f32(z.clipped_fraction));
        zones[o + 9] = f16_bits(finite_f32(z.roi_weight));
        if z.in_pdaf_region && (z.confidence as f32) > best_conf {
            best_conf = z.confidence as f32;
            best_defocus_um = finite_f32(z.phase_defocus_um);
            if z.confidence > 0.5 && z.pkr < 1.15 {
                periodic_hint = true;
            }
        }
    }

    let o = &fo.obs;
    let cmd_rel = (o.commanded_pulse - ricoh_gr4::INFINITY_POS_STEPS) as f32;
    let dir_f = match o.motor_dir {
        MotorDir::Near => 1.0,
        MotorDir::Far => -1.0,
    };
    let sm = mode_sm_id(fo.sensor_mode);
    let scalar = [
        finite_f32(o.ev),
        finite_f32((o.iso.max(1) as f64).log2()),
        o.exposure_us as f32,
        finite_f32(o.frame_dt_ms),
        finite_f32(fo.frame_age_ms),
        finite_f32(fo.af_aperture_f),
        finite_f32(fo.shooting_aperture_f),
        finite_f32(fl_mm),
        cmd_rel,
        dir_f,
        finite_f32(o.roi_norm[0]),
        finite_f32(o.roi_norm[1]),
        finite_f32(o.gyro_rad_s[0]),
        finite_f32(o.gyro_rad_s[1]),
        sm,
        f32::from(fo.svr),
        f32::from(o.coadded_frames),
        if fo.pdaf_enabled { 1.0 } else { 0.0 },
        if fo.is_pre_s1_cached { 1.0 } else { 0.0 },
        finite_f32(fo.in_motion_blur_um),
        finite_f32(fo.lens_velocity_pps),
        lag_step,
        tap_sig,
        lr_asym,
        sat_frac,
        valid_slots,
    ];

    StepObs {
        left_sum,
        right_sum,
        left_clip,
        right_clip,
        strip_meta,
        taps49,
        zaf_valid_mask,
        zones,
        cdaf: pack_cdaf(&o.cdaf),
        scalar,
        has_phase,
        best_defocus_um,
        best_conf,
        cmd_rel_pulse: cmd_rel,
        motor_dir_f: dir_f,
        timestamp_ms: finite_f32(o.timestamp_ms),
        mode_id: sm,
        stack_n,
        true_opt_rel_pulse,
        roi_luma,
        native_dfd: None,
        periodic_hint,
    }
}

struct GenericStepReq<'a> {
    cam: &'a CameraProfile,
    geom: &'a PatchGeometry,
    renderer: &'a CachedPatchRenderer,
    nom_exp: &'a CalibratedExposure,
    true_exp: &'a CalibratedExposure,
    roi_norm: [f64; 2],
    roi_bbox: [f64; 4],
    fl_mm: f64,
    af_f: f64,
    shoot_f: f64,
    rate_hz: f64,
    cmd_rel: i32,
    opt_rel: i32,
    dir: MotorDir,
    gyro: [f64; 2],
    t_ms: f64,
    stack_n: u8,
    tol: Gr4PlantTolerance,
    want_roi_luma: bool,
}

fn sample_generic_step(req: &GenericStepReq<'_>, buf: &mut Vec<f32>, rng: &mut SimRng) -> StepObs {
    let frame = req.renderer.frame_at_pulse(req.opt_rel);
    buf.resize(frame.full.len(), 0.0);
    req.true_exp
        .sample_noisy_into(&frame.full, buf, 1.0, 1, rng);
    let (cdaf, hv9) = compute_cdaf_2d(buf, req.geom, req.nom_exp, 1);
    let roi_luma = if req.want_roi_luma {
        Some(sample_roi_luma_u8(
            &frame,
            req.geom,
            req.true_exp,
            1,
            buf,
            rng,
        ))
    } else {
        None
    };

    let mut left_sum = [0u32; STRIP_ROWS * STRIP_W];
    let mut right_sum = [0u32; STRIP_ROWS * STRIP_W];
    let mut left_clip = [0u32; STRIP_ROWS * 4];
    let mut right_clip = [0u32; STRIP_ROWS * 4];
    let mut strip_meta = [0u16; 12];
    let mut taps49 = [0u16; PHASE_CORR_TAPS];
    let mut zaf_valid_mask = 0u64;
    let mut zones = [0u16; 9 * ZONE_DIM];
    let mut has_phase = false;
    let mut best_conf = 0.0f32;
    let mut best_defocus_um = 0.0f32;
    let mut lag_step = 0.0f32;
    let mut sat_frac = 0.0f32;
    let mut lr_asym = 0.0f32;
    let mut used_stack = 0u16;

    if req.cam.has_phase_sensor() {
        let centers = roi_tile_centers_norm(req.roi_bbox);
        let mut in_box_mask = 0u16;
        for (i, &[cx, cy]) in centers.iter().enumerate() {
            if req.cam.pdaf_contains(cx, cy) {
                in_box_mask |= 1 << i;
            }
        }
        let dr_pair = if (req.tol.phase_gain_scale - 1.0).abs() > 1e-9 {
            req.renderer
                .pdaf_strips_at_pulse_with_gain(req.opt_rel, req.tol.phase_gain_scale)
        } else {
            None
        };
        let lr_opt = match &dr_pair {
            Some((l, r)) => Some((l.as_slice(), r.as_slice())),
            None => frame.pdaf_left.as_deref().zip(frame.pdaf_right.as_deref()),
        };
        if let Some((pl, pr)) = lr_opt {
            if in_box_mask != 0 {
                let sw = req.geom.pdaf_w().min(STRIP_W);
                let rpt = req.geom.pdaf_rows_per_tile;
                let n_rows = (3 * rpt).min(STRIP_ROWS);
                let k = req.stack_n.clamp(1, 8);
                let mut nl = vec![0.0f32; pl.len()];
                let mut nr = vec![0.0f32; pr.len()];
                let mut acc_l = vec![0.0f32; pl.len()];
                let mut acc_r = vec![0.0f32; pr.len()];
                let mut clip_cnt = 0usize;
                let mut tot_cnt = 0usize;
                let (mut sl_sum, mut sr_sum) = (0.0f64, 0.0f64);
                for _ in 0..k {
                    req.true_exp
                        .sample_noisy_into(pl, &mut nl, req.cam.phase_throughput, 1, rng);
                    req.true_exp
                        .sample_noisy_into(pr, &mut nr, req.cam.phase_throughput, 1, rng);
                    for r in 0..n_rows {
                        let off = r * req.geom.pdaf_w();
                        let doff = r * STRIP_W;
                        for x in 0..sw {
                            let lv = nl[off + x];
                            let rv = nr[off + x];
                            acc_l[off + x] += lv / f32::from(k);
                            acc_r[off + x] += rv / f32::from(k);
                            sl_sum += f64::from(lv.max(0.0));
                            sr_sum += f64::from(rv.max(0.0));
                            let ql = quantize_zaf_u16(lv);
                            let qr = quantize_zaf_u16(rv);
                            left_sum[doff + x] += u32::from(ql);
                            right_sum[doff + x] += u32::from(qr);
                            if ql >= req.cam.phase_clip_u16 {
                                left_clip[r * 4 + (x >> 5)] |= 1 << (x & 31);
                                clip_cnt += 1;
                            }
                            if qr >= req.cam.phase_clip_u16 {
                                right_clip[r * 4 + (x >> 5)] |= 1 << (x & 31);
                                clip_cnt += 1;
                            }
                            tot_cnt += 2;
                        }
                    }
                }
                let optics_spec = req.cam.optics_spec_at(req.fl_mm, req.af_f);
                let k_pd = split_pupil_k_pd_um_per_px(&optics_spec, req.af_f);
                lag_step = k_pd as f32;
                sat_frac = (clip_cnt as f32) / (tot_cnt.max(1) as f32);
                lr_asym = if sl_sum + sr_sum > 1e-6 {
                    ((sl_sum - sr_sum).abs() / (sl_sum + sr_sum)) as f32
                } else {
                    0.0
                };
                used_stack = u16::from(k);
                strip_meta = [
                    (k_pd * 64.0).round().clamp(64.0, 65_000.0) as u16,
                    req.cam.phase_clip_u16,
                    ((500.0 / req.rate_hz) * 4.0).round().clamp(0.0, 65_535.0) as u16,
                    in_box_mask,
                    sw as u16,
                    req.geom.roi_w as u16,
                    req.geom.pdaf_half_lag() as u16,
                    req.geom.pdaf_max_lag as u16,
                    rpt as u16,
                    rpt as u16,
                    used_stack,
                    used_stack,
                ];
                let tw = req.geom.roi_w / 3;
                let half_lag = req.geom.pdaf_half_lag();
                let cal_off_um = req.tol.cal_offset_pulses * req.cam.um_per_pulse;
                for ty in 0..3 {
                    for tx in 0..3 {
                        let zi = ty * 3 + tx;
                        let in_p = (in_box_mask & (1 << zi)) != 0;
                        let o = zi * ZONE_DIM;
                        zones[o] = f16_bits(if in_p { 1.0 } else { 0.0 });
                        if !in_p {
                            continue;
                        }
                        let sw_pd = req.geom.pdaf_w();
                        let x0 = half_lag + tx * tw;
                        let x1 = x0 + tw;
                        let mut l_ptrs = Vec::with_capacity(rpt);
                        let mut r_ptrs = Vec::with_capacity(rpt);
                        let mut sum_u = 0.0f64;
                        let mut cnt_u = 0usize;
                        for ri in 0..rpt {
                            let off = (ty * rpt + ri) * sw_pd;
                            let lr = &acc_l[off..off + sw_pd];
                            let rr = &acc_r[off..off + sw_pd];
                            for &v in &lr[x0..x1] {
                                sum_u += f64::from(v);
                                cnt_u += 1;
                            }
                            for &v in &rr[x0..x1] {
                                sum_u += f64::from(v);
                                cnt_u += 1;
                            }
                            l_ptrs.push(lr);
                            r_ptrs.push(rr);
                        }
                        let mu_pd = if cnt_u > 0 {
                            (sum_u / (cnt_u as f64)).max(0.0)
                        } else {
                            0.5
                        };
                        let k_eff = k.max(1);
                        let var_pd = req
                            .nom_exp
                            .pixel_var_norm(mu_pd, k_eff)
                            .max(req.nom_exp.read_var_norm / f64::from(k_eff) * 0.25);
                        let cr = correlate_1d_rows(&PdafZoneInput {
                            left_rows: &l_ptrs,
                            right_rows: &r_ptrs,
                            x_start: x0,
                            x_end: x1,
                            max_lag: req.geom.pdaf_max_lag,
                            pixel_var_est: var_pd,
                            k_pd_um_per_px: k_pd,
                            mode: CorrelationMode::Zncc,
                        });
                        let def_um = cr.disparity_px * k_pd + cal_off_um;
                        zones[o + 1] = f16_bits(finite_f32(def_um));
                        zones[o + 2] = f16_bits(finite_f32(cr.confidence));
                        zones[o + 3] = f16_bits(finite_f32(cr.contrast_l));
                        zones[o + 4] = f16_bits(finite_f32(cr.contrast_r));
                        zones[o + 5] = f16_bits(finite_f32(cr.sigma_disp_px * k_pd));
                        zones[o + 6] = f16_bits(finite_f32(cr.pkr));
                        zones[o + 7] = f16_bits(finite_f32(hv9[zi]));
                        zones[o + 8] = f16_bits(finite_f32(cr.clipped_fraction));
                        zones[o + 9] = f16_bits(if zi == 4 { 1.0 } else { 0.6 });
                        if (cr.confidence as f32) > best_conf {
                            best_conf = cr.confidence as f32;
                            best_defocus_um = finite_f32(def_um);
                        }
                        if zi == 4 {
                            let ml = cr.max_lag as isize;
                            for (li, &zv) in cr.zncc_curve.iter().enumerate() {
                                let lag = (li as isize) - ml;
                                let ti = 24 + lag;
                                if (0..49).contains(&ti) {
                                    taps49[ti as usize] = f16_bits(finite_f32(zv));
                                    zaf_valid_mask |= 1u64 << (ti as u32);
                                }
                            }
                        }
                    }
                }
                has_phase = true;
            }
        }
    }

    let dt_ms = 1_000.0 / req.rate_hz;
    let dir_f = match req.dir {
        MotorDir::Near => 1.0,
        MotorDir::Far => -1.0,
    };
    let mode_id = req.rate_hz.round() as f32;
    let scalar = [
        finite_f32(req.nom_exp.ev),
        finite_f32((req.nom_exp.iso.max(1) as f64).log2()),
        req.nom_exp.exposure_us as f32,
        finite_f32(dt_ms),
        finite_f32(0.5 * (req.nom_exp.exposure_us as f64) * 1e-3),
        finite_f32(req.af_f),
        finite_f32(req.shoot_f),
        finite_f32(req.fl_mm),
        req.cmd_rel as f32,
        dir_f,
        finite_f32(req.roi_norm[0]),
        finite_f32(req.roi_norm[1]),
        finite_f32(req.gyro[0]),
        finite_f32(req.gyro[1]),
        mode_id,
        0.0,
        1.0,
        if req.cam.has_phase_sensor() { 1.0 } else { 0.0 },
        0.0,
        0.0,
        0.0,
        lag_step,
        0.0,
        lr_asym,
        sat_frac,
        f32::from(used_stack),
    ];

    StepObs {
        left_sum,
        right_sum,
        left_clip,
        right_clip,
        strip_meta,
        taps49,
        zaf_valid_mask,
        zones,
        cdaf: pack_cdaf(&cdaf),
        scalar,
        has_phase,
        best_defocus_um,
        best_conf,
        cmd_rel_pulse: req.cmd_rel as f32,
        motor_dir_f: dir_f,
        timestamp_ms: finite_f32(req.t_ms),
        mode_id,
        stack_n: used_stack,
        true_opt_rel_pulse: f64::from(req.opt_rel),
        roi_luma,
        native_dfd: None,
        periodic_hint: false,
    }
}

fn make_prev_scalar(cur: &StepObs, prev: &StepObs) -> [f32; PREV_SCALAR_DIM] {
    [
        cur.cmd_rel_pulse - prev.cmd_rel_pulse,
        prev.motor_dir_f,
        prev.best_defocus_um,
        prev.best_conf,
        prev.cdaf[0],
        prev.cdaf[1],
        prev.cdaf[3],
        (cur.timestamp_ms - prev.timestamp_ms).max(0.0),
        prev.mode_id,
        f32::from(prev.stack_n),
    ]
}

fn make_gt_target(crop: &PatchCrop, opt_rel: f64, cam: &CameraProfile, shoot_f: f64) -> [f32; 8] {
    let def_p = crop.subject_rel_pulse - opt_rel;
    let def_um = def_p * cam.um_per_pulse;
    let coc = gr4_coc_um(def_um, shoot_f);
    [
        finite_f32(def_p),
        finite_f32(def_um),
        finite_f32(crop.subject_rel_pulse),
        finite_f32(crop.subject_depth_m),
        finite_f32(opt_rel),
        finite_f32(crop.bg_rel_pulse),
        finite_f32(coc),
        if crop.is_bimodal { 1.0 } else { 0.0 },
    ]
}

fn make_gt_tol(cam: &CameraProfile, tol: Gr4PlantTolerance) -> [f32; 4] {
    let b = (i32::from(cam.nominal_backlash_pulses) + tol.backlash_delta_pulses).max(0);
    [
        finite_f32(tol.phase_gain_scale),
        finite_f32(tol.cal_offset_pulses),
        b as f32,
        finite_f32(tol.read_noise_scale),
    ]
}

#[derive(Clone, Copy)]
struct SampleMeta {
    valid_mask: u32,
    modality: u8,
    is_native_raw: u8,
    depth_kind: u8,
    sample_hash: u64,
    group_hash: u64,
    dynamic_range: f32,
}

struct SceneSample {
    source_id: String,
    spdx: String,
    ycc_hi: Vec<u8>,
    ycc_lo: Vec<u8>,
    scalar: [f32; SCENE_SCALAR_DIM],
    depth_m: Vec<u16>,
    rel_pulse: Vec<u16>,
    depth_valid: Vec<u8>,
    fg_mask: Vec<u8>,
    face_mask: Vec<u8>,
    eye_mask: Vec<u8>,
    occ_mask: Vec<u8>,
    spec_mask: Vec<u8>,
    roi_target: [f32; 4],
    regime_flags: u32,
    meta: SampleMeta,
}

struct SpSample {
    source_id: String,
    spdx: String,
    step: StepObs,
    prev_taps: [u16; 2 * PHASE_CORR_TAPS],
    prev_scalar: [f32; 2 * PREV_SCALAR_DIM],
    target: [f32; 8],
    tol: [f32; 4],
    fg_tiles9: [u16; 9],
    regime_flags: u32,
    meta: SampleMeta,
    v2: Option<Box<SpV2Extra>>,
}

struct DfdSample {
    source_id: String,
    spdx: String,
    steps: Vec<StepObs>,
    target: [f32; 8],
    tol: [f32; 4],
    fg_tiles9: [u16; 9],
    regime_flags: u32,
    meta: SampleMeta,
    v2: Option<Box<DfdV2Extra>>,
}

struct DpSample {
    source_id: String,
    spdx: String,
    dp_left: Vec<u16>,
    dp_right: Vec<u16>,
    rgb_chw: Vec<u8>,
    rel_depth: Vec<u16>,
    depth_conf: Vec<u8>,
    regime_flags: u32,
    meta: SampleMeta,
}

struct RecordOut {
    split: CorpusSplit,
    scene: Vec<SceneSample>,
    sp: Vec<SpSample>,
    dfd2: Vec<DfdSample>,
    dfd3: Vec<DfdSample>,
    dp: Option<DpSample>,
    missing_teacher: bool,
    no_phase_skips: u64,
}

fn sample_roi_norm(cam: &CameraProfile, allow_outer: bool, rng: &mut SimRng) -> [f64; 2] {
    if !cam.has_phase_sensor() {
        return [rng.uniform(0.12, 0.88), rng.uniform(0.12, 0.88)];
    }
    let [x0, y0, x1, y1] = cam.pdaf_box_norm;
    let mx = ((x1 - x0) * 0.06).min(0.04);
    let my = ((y1 - y0) * 0.06).min(0.04);
    let has_outer_x = x0 > 0.08 && x1 < 0.92;
    let has_outer_y = y0 > 0.08 && y1 < 0.92;
    if allow_outer && (has_outer_x || has_outer_y) && rng.bernoulli(0.28) {
        let pick_x = has_outer_x && (!has_outer_y || rng.bernoulli(0.5));
        if pick_x {
            let nx = if rng.bernoulli(0.5) {
                rng.uniform(0.05, x0)
            } else {
                rng.uniform(x1, 0.95)
            };
            return [nx, rng.uniform(0.10, 0.90)];
        }
        let ny = if rng.bernoulli(0.5) {
            rng.uniform(0.05, y0)
        } else {
            rng.uniform(y1, 0.95)
        };
        return [rng.uniform(0.10, 0.90), ny];
    }
    // Sample 10% of remaining ROIs straddling a PDAF boundary so partial-PDAF
    // 3x3 zone masks (0 < mask < 0x01ff) are represented alongside full-9-zone ROIs.
    if (has_outer_x || has_outer_y) && rng.bernoulli(0.10) {
        let pick_x = has_outer_x && (!has_outer_y || rng.bernoulli(0.5));
        if pick_x {
            let edge = if rng.bernoulli(0.5) { x0 } else { x1 };
            let nx = (edge + rng.uniform(-0.015, 0.015)).clamp(0.05, 0.95);
            return [nx, rng.uniform(y0 + my, y1 - my)];
        }
        let edge = if rng.bernoulli(0.5) { y0 } else { y1 };
        let ny = (edge + rng.uniform(-0.015, 0.015)).clamp(0.05, 0.95);
        return [rng.uniform(x0 + mx, x1 - mx), ny];
    }
    [rng.uniform(x0 + mx, x1 - mx), rng.uniform(y0 + my, y1 - my)]
}

/// Strictly observable prior-step phase summary passed to
/// [`sample_causal_step_delta`]. Intentionally omits `subject_rel_pulse`,
/// `true_opt_rel_pulse`, and `Gr4PlantTolerance` so the `si >= 1` move law
/// cannot leak ground truth into `obs.prev_scalar`.
#[derive(Debug, Clone, Copy)]
pub struct CausalMoveObs {
    pub has_phase: bool,
    pub best_conf: f32,
    pub best_defocus_um: f32,
}

impl StepObs {
    fn causal_move_obs(&self) -> CausalMoveObs {
        CausalMoveObs {
            has_phase: self.has_phase,
            best_conf: self.best_conf,
            best_defocus_um: self.best_defocus_um,
        }
    }
}

/// Maximum open-loop probe/slew step magnitude (pulses) when low-confidence or
/// exploring; also bounds the interior soft-stop margin checked by `verify`.
pub const MAX_OPEN_LOOP_STEP_PULSES: i32 = 56;
/// Minimum prior-step phase confidence to permit a causal phase-guided move.
pub const CAUSAL_MOVE_MIN_CONF: f32 = 0.15;

fn sample_open_loop_probe(rng: &mut SimRng) -> i32 {
    let mag = if rng.bernoulli(0.80) {
        rng.int_inclusive(4, 28)
    } else {
        rng.int_inclusive(29, MAX_OPEN_LOOP_STEP_PULSES)
    };
    if rng.bernoulli(0.5) {
        mag
    } else {
        -mag
    }
}

/// Samples a strictly causal, non-zero commanded pulse delta for trajectory
/// step `si >= 1` from the prior step's observable phase estimate alone.
///
/// - For DfD (`for_dfd = true`): symmetric open-loop probe in `±[4, 28]` pulses.
/// - For `split_pupil`: when `prev` has `has_phase && best_conf > 0.15`, with
///   70% probability applies a randomized-gain phase step
///   `(best_defocus_um / um_per_pulse) * U(0.5, 1.35) + N(0, 6)` (clamped to
///   `±180` pulses) so undershoot, overshoot, and bimodal-background/alias
///   mis-steps all occur causally; otherwise takes a target-independent
///   symmetric open-loop probe/slew (`80% ±[4, 28]`, `20% ±[29, 56]`).
pub fn sample_causal_step_delta(
    prev: Option<CausalMoveObs>,
    um_per_pulse: f64,
    for_dfd: bool,
    rng: &mut SimRng,
) -> i32 {
    let raw = if for_dfd {
        let mag = rng.int_inclusive(4, 28);
        if rng.bernoulli(0.5) {
            mag
        } else {
            -mag
        }
    } else if let Some(p) = prev.filter(|p| {
        p.has_phase
            && p.best_conf.is_finite()
            && p.best_conf > CAUSAL_MOVE_MIN_CONF
            && p.best_defocus_um.is_finite()
    }) {
        if rng.bernoulli(0.70) {
            let est_p = f64::from(p.best_defocus_um) / um_per_pulse.max(1e-6);
            let gain = rng.uniform(0.5, 1.35);
            (est_p * gain + rng.normal(0.0, 6.0))
                .round()
                .clamp(-180.0, 180.0) as i32
        } else {
            sample_open_loop_probe(rng)
        }
    } else {
        sample_open_loop_probe(rng)
    };
    if raw == 0 {
        if rng.bernoulli(0.5) {
            6
        } else {
            -6
        }
    } else {
        raw
    }
}

fn sample_gr4_mode_for_step(
    ev: f64,
    step_idx: usize,
    for_dfd: bool,
    rng: &mut SimRng,
) -> SensorModeRequest {
    if step_idx == 0 && rng.bernoulli(0.55) {
        let svr = if ev <= -2.0 {
            if rng.bernoulli(0.5) {
                3
            } else {
                7
            }
        } else if ev <= 0.0 {
            if rng.bernoulli(0.5) {
                1
            } else {
                0
            }
        } else {
            0
        };
        return SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, svr);
    }
    if for_dfd && rng.bernoulli(0.45) {
        return SensorModeRequest::new(SensorReadoutMode::Sm26Caf400, 0);
    }
    let u = rng.next_f64();
    if u < 0.45 {
        SensorModeRequest::new(SensorReadoutMode::Sm23Caf200, 0)
    } else if u < 0.70 {
        SensorModeRequest::new(SensorReadoutMode::Sm21Caf100, 0)
    } else if u < 0.88 {
        let svr = if ev <= -2.0 { 1 } else { 0 };
        SensorModeRequest::new(SensorReadoutMode::Sm20Caf50, svr)
    } else {
        SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 0)
    }
}

struct TrajCtx<'a> {
    cam: &'a CameraProfile,
    cal: &'a SensorNoiseCalibration,
    geom: &'a PatchGeometry,
    renderer: &'a CachedPatchRenderer,
    crop: &'a PatchCrop,
    fl_mm: f64,
    af_f: f64,
    shoot_f: f64,
    ev: f64,
    tol: Gr4PlantTolerance,
    roi_norm: [f64; 2],
    n_steps: usize,
    for_dfd: bool,
    /// When `Some(seed)`, populates `AFDSHD02` additive observations using a
    /// strictly isolated `SimRng` so `AFDSHD01` tensors remain bit-identical.
    v2_seed: Option<u64>,
    system_sigma_px: f64,
}

struct TrajOut {
    steps: Vec<StepObs>,
    sp_stack: Option<PhaseStackV2>,
    sp_fwd_pair: Option<Box<StepObs>>,
}

fn run_trajectory(
    tc: &TrajCtx<'_>,
    scratch: &mut ReadoutScratch,
    roi_buf: &mut Vec<f32>,
    rng: &mut SimRng,
) -> TrajOut {
    let roi_bbox = gr4_regime_roi_bbox_norm(tc.roi_norm);
    let max_rel = tc.cam.max_rel_pulse();
    let min_rel = tc.cam.soft_min_pulse - tc.cam.inf_pulse;
    let start_rel = if rng.bernoulli(0.15) {
        rng.int_inclusive(min_rel, max_rel)
    } else {
        let init_err = if rng.bernoulli(0.65) {
            rng.uniform(-45.0, 45.0)
        } else {
            rng.uniform(-140.0, 140.0)
        };
        ((tc.crop.subject_rel_pulse - init_err).round() as i32).clamp(min_rel, max_rel)
    };
    let start_dir = if rng.bernoulli(0.5) {
        MotorDir::Near
    } else {
        MotorDir::Far
    };
    let mut steps = Vec::with_capacity(tc.n_steps);
    let want_v2 = tc.v2_seed.is_some();
    let mut sp_stack = None;
    let mut sp_fwd_pair = None;

    if tc.cam.is_gr4_exact() {
        let mut plant = Gr4MultiRatePlant::new_engaged(Gr4PlantInit {
            start_optical_pulse: ricoh_gr4::INFINITY_POS_STEPS + start_rel,
            start_dir,
            ev: tc.ev,
            af_aperture_f: tc.af_f,
            shooting_aperture_f: tc.shoot_f,
            s1_phase_u_ms: rng.uniform(0.0, 16.0),
            tol: tc.tol,
            l1_unlocked: true,
        });
        let mut ring = ZafWave2dRing::with_raw_strips(true);
        let m0 = sample_gr4_mode_for_step(tc.ev, 0, tc.for_dfd, rng);
        let (nom0, true0) = gr4_mode_exposures(
            tc.cal,
            plant.spec(),
            tc.ev,
            tc.af_f,
            ReadNoiseMode::OpticalBlack,
            m0,
            tc.tol,
        );
        let rel0 = plant.optical_pulse() - ricoh_gr4::INFINITY_POS_STEPS;
        let frame0 = render_gr4_frame_2d(tc.renderer, rel0, 0.0);
        let dr0 = render_gr4_pdaf_strips_2d(tc.renderer, rel0, 0.0, &plant);
        let pre_k = if tc.ev <= 0.0 {
            rng.int_inclusive(1, 8) as u8
        } else {
            rng.int_inclusive(1, 4) as u8
        };
        let mut last_fo = None;
        for si in 0..pre_k {
            let gyro = [rng.normal(0.0, 0.015), rng.normal(0.0, 0.015)];
            let t_ms = -f64::from(pre_k - 1 - si) * m0.period_ms();
            let fo = sample_gr4_frame_2d_with_ring(
                &frame0,
                &plant,
                &Gr4Readout2dParams {
                    geom: tc.geom,
                    nominal_exposure: &nom0,
                    true_exposure: &true0,
                    roi_bbox_norm: roi_bbox,
                    mode: m0,
                    timestamp_ms: t_ms,
                    coadded_frames: 1,
                    corr_mode: CorrelationMode::Zncc,
                    gyro_rad_s: gyro,
                    is_pre_s1_cached: true,
                    frame_age_ms: plant.pre_s1_frame_age_ms(),
                    in_motion_blur_um: 0.0,
                    lens_velocity_pps: 0.0,
                    pan_parallax_bias_um: 0.0,
                    subject_hint: None,
                    raw_pdaf_lr: dr0.as_ref().map(|(l, r)| (l.as_slice(), r.as_slice())),
                },
                scratch,
                Some(&mut ring),
                pre_k,
                rng,
            );
            last_fo = Some(fo);
        }
        let rl0 = if tc.for_dfd {
            Some(sample_roi_luma_u8(
                &frame0, tc.geom, &true0, 1, roi_buf, rng,
            ))
        } else {
            None
        };
        if let Some(fo) = last_fo {
            let mut st = pack_gr4_step(&fo, tc.fl_mm, f64::from(rel0), rl0);
            if tc.for_dfd && want_v2 {
                st.native_dfd = Some(extract_native_dfd_v2(
                    roi_buf,
                    tc.geom,
                    &nom0,
                    tc.cam,
                    tc.system_sigma_px,
                ));
            }
            steps.push(st);
        }
        let mut last_mode = m0;
        let mut last_nom = nom0;
        let mut last_true = true0;
        let mut last_rel = rel0;
        let mut last_blur = 0.0f64;

        for si in 1..tc.n_steps {
            let cur_cmd = plant.motor_pulse();
            let delta = sample_causal_step_delta(
                steps.last().map(StepObs::causal_move_obs),
                tc.cam.um_per_pulse,
                tc.for_dfd,
                rng,
            );
            let target = tc.cam.clamp_soft(cur_cmd + delta);
            let ms = sample_gr4_mode_for_step(tc.ev, si, tc.for_dfd, rng);
            let in_motion = tc.for_dfd && rng.bernoulli(0.25);
            let tr = plant.execute(FrameAfCommand::MoveTo {
                target_pulse: target,
                max_pps: ricoh_gr4::MAX_SLEW_SPS,
                flyby: in_motion,
                in_motion_read: in_motion,
                mode_req: Some(ms),
            });
            let (noms, trues) = gr4_mode_exposures(
                tc.cal,
                plant.spec(),
                tc.ev,
                tc.af_f,
                ReadNoiseMode::OpticalBlack,
                ms,
                tc.tol,
            );
            let rels = plant.optical_pulse() - ricoh_gr4::INFINITY_POS_STEPS;
            let frames = render_gr4_frame_2d(tc.renderer, rels, tr.in_motion_blur_um);
            let drs = render_gr4_pdaf_strips_2d(tc.renderer, rels, tr.in_motion_blur_um, &plant);
            let gyro = [rng.normal(0.0, 0.02), rng.normal(0.0, 0.02)];
            let fo = sample_gr4_frame_2d_with_ring(
                &frames,
                &plant,
                &Gr4Readout2dParams {
                    geom: tc.geom,
                    nominal_exposure: &noms,
                    true_exposure: &trues,
                    roi_bbox_norm: roi_bbox,
                    mode: ms,
                    timestamp_ms: tr.integration_mid_ms,
                    coadded_frames: tr.coadd_frames.clamp(1, 8),
                    corr_mode: CorrelationMode::Zncc,
                    gyro_rad_s: gyro,
                    is_pre_s1_cached: false,
                    frame_age_ms: 0.5 * (noms.exposure_us as f64) * 1e-3,
                    // Strictly open-loop blur (never leaks true backlash).
                    in_motion_blur_um: tr.obs_in_motion_blur_um,
                    lens_velocity_pps: tr.lens_velocity_pps,
                    pan_parallax_bias_um: 0.0,
                    subject_hint: None,
                    raw_pdaf_lr: drs.as_ref().map(|(l, r)| (l.as_slice(), r.as_slice())),
                },
                scratch,
                Some(&mut ring),
                4,
                rng,
            );
            let rls = if tc.for_dfd {
                Some(sample_roi_luma_u8(
                    &frames, tc.geom, &trues, 1, roi_buf, rng,
                ))
            } else {
                None
            };
            let mut st = pack_gr4_step(&fo, tc.fl_mm, f64::from(rels), rls);
            if tc.for_dfd && want_v2 {
                st.native_dfd = Some(extract_native_dfd_v2(
                    roi_buf,
                    tc.geom,
                    &noms,
                    tc.cam,
                    tc.system_sigma_px,
                ));
            }
            steps.push(st);
            last_mode = ms;
            last_nom = noms;
            last_true = trues;
            last_rel = rels;
            last_blur = tr.in_motion_blur_um;
        }
        if !tc.for_dfd {
            if let (Some(v2_seed), Some(cur)) = (tc.v2_seed, steps.last()) {
                let mut v2_rng = SimRng::from_seed(v2_seed);
                let frame_c = render_gr4_frame_2d(tc.renderer, last_rel, last_blur);
                let dr_c = render_gr4_pdaf_strips_2d(tc.renderer, last_rel, last_blur, &plant);
                let (bl, br) = match (
                    dr_c.as_ref(),
                    frame_c.pdaf_left.as_deref(),
                    frame_c.pdaf_right.as_deref(),
                ) {
                    (Some((l, r)), _, _) if l.len() == r.len() => (l.as_slice(), r.as_slice()),
                    (_, Some(l), Some(r)) => (l, r),
                    _ => (&[][..], &[][..]),
                };
                let k_pd = split_pupil_k_pd_um_per_px(&plant.spec().optics, last_nom.aperture_f);
                let shift_px = (tc.tol.cal_offset_pulses * tc.cam.um_per_pulse) / k_pd.max(1e-6);
                let f_over_pitch_px = (plant.spec().optics.focal_length_mm * 1e3)
                    / plant.spec().optics.pixel_pitch_um.max(0.5);
                sp_stack = Some(sample_phase_stack_v2(
                    &PhaseStackReq {
                        cur,
                        base_l: bl,
                        base_r: br,
                        pw: tc.geom.pdaf_w(),
                        n_rows: 3 * tc.geom.pdaf_rows_per_tile.max(1),
                        shift_px,
                        throughput: PDAF_HALF_PUPIL_THROUGHPUT,
                        clip_u16: ricoh_gr4::PHASE_ADC_CLIP_U16,
                        nom_exp: &last_nom,
                        true_exp: &last_true,
                        ev: tc.ev,
                        frame_dt_ms: last_mode.period_ms(),
                        f_over_pitch_px,
                        sr_residual_gain: tc.cam.sr_residual_gain,
                    },
                    &mut v2_rng,
                ));
                if steps.len() == 1 {
                    let cur_cmd = plant.motor_pulse();
                    let delta = sample_causal_step_delta(
                        Some(cur.causal_move_obs()),
                        tc.cam.um_per_pulse,
                        false,
                        &mut v2_rng,
                    );
                    let target = tc.cam.clamp_soft(cur_cmd + delta);
                    let mp = sample_gr4_mode_for_step(tc.ev, 1, false, &mut v2_rng);
                    let tr = plant.execute(FrameAfCommand::MoveTo {
                        target_pulse: target,
                        max_pps: ricoh_gr4::MAX_SLEW_SPS,
                        flyby: false,
                        in_motion_read: false,
                        mode_req: Some(mp),
                    });
                    let (nomp, truep) = gr4_mode_exposures(
                        tc.cal,
                        plant.spec(),
                        tc.ev,
                        tc.af_f,
                        ReadNoiseMode::OpticalBlack,
                        mp,
                        tc.tol,
                    );
                    let relp = plant.optical_pulse() - ricoh_gr4::INFINITY_POS_STEPS;
                    let framep = render_gr4_frame_2d(tc.renderer, relp, tr.in_motion_blur_um);
                    let drp =
                        render_gr4_pdaf_strips_2d(tc.renderer, relp, tr.in_motion_blur_um, &plant);
                    let gyro = [v2_rng.normal(0.0, 0.02), v2_rng.normal(0.0, 0.02)];
                    let fo = sample_gr4_frame_2d_with_ring(
                        &framep,
                        &plant,
                        &Gr4Readout2dParams {
                            geom: tc.geom,
                            nominal_exposure: &nomp,
                            true_exposure: &truep,
                            roi_bbox_norm: roi_bbox,
                            mode: mp,
                            timestamp_ms: tr.integration_mid_ms,
                            coadded_frames: tr.coadd_frames.clamp(1, 8),
                            corr_mode: CorrelationMode::Zncc,
                            gyro_rad_s: gyro,
                            is_pre_s1_cached: false,
                            frame_age_ms: 0.5 * (nomp.exposure_us as f64) * 1e-3,
                            in_motion_blur_um: tr.obs_in_motion_blur_um,
                            lens_velocity_pps: tr.lens_velocity_pps,
                            pan_parallax_bias_um: 0.0,
                            subject_hint: None,
                            raw_pdaf_lr: drp.as_ref().map(|(l, r)| (l.as_slice(), r.as_slice())),
                        },
                        scratch,
                        Some(&mut ring),
                        4,
                        &mut v2_rng,
                    );
                    sp_fwd_pair = Some(Box::new(pack_gr4_step(
                        &fo,
                        tc.fl_mm,
                        f64::from(relp),
                        None,
                    )));
                }
            }
        }
    } else {
        let mut ref_spec = tc.cam.noise_ref_spec();
        ref_spec.optics = tc.cam.optics_spec_at(tc.fl_mm, tc.af_f);
        let b = (i32::from(tc.cam.nominal_backlash_pulses) + tc.tol.backlash_delta_pulses).max(0);
        let mut opt_rel = start_rel;
        let mut cmd_rel = match start_dir {
            MotorDir::Near => opt_rel,
            MotorDir::Far => opt_rel - b,
        };
        let mut dir = start_dir;
        let mut t_ms = 0.0f64;
        let mut last_gen_exp: Option<(CalibratedExposure, CalibratedExposure, f64)> = None;
        for si in 0..tc.n_steps {
            if si > 0 {
                let delta = sample_causal_step_delta(
                    steps.last().map(StepObs::causal_move_obs),
                    tc.cam.um_per_pulse,
                    tc.for_dfd,
                    rng,
                );
                let next_cmd = (cmd_rel + delta).clamp(min_rel, max_rel);
                if next_cmd > cmd_rel {
                    dir = MotorDir::Near;
                } else if next_cmd < cmd_rel {
                    dir = MotorDir::Far;
                }
                let move_ms = ((next_cmd - cmd_rel).abs() as f64)
                    / f64::from(tc.cam.max_slew_pps.max(100))
                    * 1_000.0;
                cmd_rel = next_cmd;
                opt_rel = opt_rel.clamp(cmd_rel, cmd_rel + b);
                t_ms += move_ms;
            }
            let ri = rng.int_inclusive(0, (tc.cam.af_rates_hz.len() - 1) as i32) as usize;
            let rate_hz = tc.cam.af_rates_hz[ri];
            let nom = tc.cal.exposure_for_max_exp_s(
                &ref_spec,
                tc.ev,
                tc.af_f,
                ReadNoiseMode::OpticalBlack,
                1.0 / rate_hz,
            );
            let truth = nom.with_read_noise_scale(tc.tol.read_noise_scale);
            let stack_n = if si == 0 && tc.ev <= 0.0 {
                rng.int_inclusive(1, 4) as u8
            } else {
                1
            };
            let gyro_sd = 0.015 * (1.0 + tc.cam.sr_residual_gain);
            let gyro = [rng.normal(0.0, gyro_sd), rng.normal(0.0, gyro_sd)];
            t_ms += 1_000.0 / rate_hz;
            let mut st = sample_generic_step(
                &GenericStepReq {
                    cam: tc.cam,
                    geom: tc.geom,
                    renderer: tc.renderer,
                    nom_exp: &nom,
                    true_exp: &truth,
                    roi_norm: tc.roi_norm,
                    roi_bbox,
                    fl_mm: tc.fl_mm,
                    af_f: tc.af_f,
                    shoot_f: tc.shoot_f,
                    rate_hz,
                    cmd_rel,
                    opt_rel,
                    dir,
                    gyro,
                    t_ms,
                    stack_n,
                    tol: tc.tol,
                    want_roi_luma: tc.for_dfd,
                },
                roi_buf,
                rng,
            );
            if tc.for_dfd && want_v2 {
                st.native_dfd = Some(extract_native_dfd_v2(
                    roi_buf,
                    tc.geom,
                    &nom,
                    tc.cam,
                    tc.system_sigma_px,
                ));
            }
            steps.push(st);
            last_gen_exp = Some((nom, truth, rate_hz));
        }
        if !tc.for_dfd && tc.cam.has_phase_sensor() {
            if let (Some(v2_seed), Some(cur), Some((lnom, ltrue, lrate))) =
                (tc.v2_seed, steps.last(), last_gen_exp.as_ref())
            {
                let mut v2_rng = SimRng::from_seed(v2_seed);
                let frame_c = tc.renderer.frame_at_pulse(opt_rel);
                let dr_c = if (tc.tol.phase_gain_scale - 1.0).abs() > 1e-9 {
                    tc.renderer
                        .pdaf_strips_at_pulse_with_gain(opt_rel, tc.tol.phase_gain_scale)
                } else {
                    None
                };
                let (bl, br) = match (
                    dr_c.as_ref(),
                    frame_c.pdaf_left.as_deref(),
                    frame_c.pdaf_right.as_deref(),
                ) {
                    (Some((l, r)), _, _) if l.len() == r.len() => (l.as_slice(), r.as_slice()),
                    (_, Some(l), Some(r)) => (l, r),
                    _ => (&[][..], &[][..]),
                };
                let f_over_pitch_px = (tc.fl_mm * 1e3) / tc.cam.pixel_pitch_um.max(0.5);
                sp_stack = Some(sample_phase_stack_v2(
                    &PhaseStackReq {
                        cur,
                        base_l: bl,
                        base_r: br,
                        pw: tc.geom.pdaf_w(),
                        n_rows: 3 * tc.geom.pdaf_rows_per_tile.max(1),
                        shift_px: 0.0,
                        throughput: tc.cam.phase_throughput,
                        clip_u16: tc.cam.phase_clip_u16,
                        nom_exp: lnom,
                        true_exp: ltrue,
                        ev: tc.ev,
                        frame_dt_ms: 1_000.0 / lrate.max(1.0),
                        f_over_pitch_px,
                        sr_residual_gain: tc.cam.sr_residual_gain,
                    },
                    &mut v2_rng,
                ));
                if steps.len() == 1 {
                    let delta = sample_causal_step_delta(
                        Some(cur.causal_move_obs()),
                        tc.cam.um_per_pulse,
                        false,
                        &mut v2_rng,
                    );
                    let next_cmd = (cmd_rel + delta).clamp(min_rel, max_rel);
                    if next_cmd > cmd_rel {
                        dir = MotorDir::Near;
                    } else if next_cmd < cmd_rel {
                        dir = MotorDir::Far;
                    }
                    let move_ms = ((next_cmd - cmd_rel).abs() as f64)
                        / f64::from(tc.cam.max_slew_pps.max(100))
                        * 1_000.0;
                    cmd_rel = next_cmd;
                    opt_rel = opt_rel.clamp(cmd_rel, cmd_rel + b);
                    t_ms += move_ms;
                    let ri =
                        v2_rng.int_inclusive(0, (tc.cam.af_rates_hz.len() - 1) as i32) as usize;
                    let rate_hz = tc.cam.af_rates_hz[ri];
                    let nomp = tc.cal.exposure_for_max_exp_s(
                        &ref_spec,
                        tc.ev,
                        tc.af_f,
                        ReadNoiseMode::OpticalBlack,
                        1.0 / rate_hz,
                    );
                    let truep = nomp.with_read_noise_scale(tc.tol.read_noise_scale);
                    let gyro_sd = 0.015 * (1.0 + tc.cam.sr_residual_gain);
                    let gyro = [v2_rng.normal(0.0, gyro_sd), v2_rng.normal(0.0, gyro_sd)];
                    t_ms += 1_000.0 / rate_hz;
                    sp_fwd_pair = Some(Box::new(sample_generic_step(
                        &GenericStepReq {
                            cam: tc.cam,
                            geom: tc.geom,
                            renderer: tc.renderer,
                            nom_exp: &nomp,
                            true_exp: &truep,
                            roi_norm: tc.roi_norm,
                            roi_bbox,
                            fl_mm: tc.fl_mm,
                            af_f: tc.af_f,
                            shoot_f: tc.shoot_f,
                            rate_hz,
                            cmd_rel,
                            opt_rel,
                            dir,
                            gyro,
                            t_ms,
                            stack_n: 1,
                            tol: tc.tol,
                            want_roi_luma: false,
                        },
                        roi_buf,
                        &mut v2_rng,
                    )));
                }
            }
        }
    }
    TrajOut {
        steps,
        sp_stack,
        sp_fwd_pair,
    }
}

fn process_record(
    rec: &CanonicalRecord,
    teacher: Option<&TeacherEntry>,
    opts: &BuildOptions,
    cal: &SensorNoiseCalibration,
    geom: &PatchGeometry,
) -> RecordOut {
    let cam = &opts.camera;
    let shash = fnv1a_64(&rec.header.sample_id);
    let ghash = group_hash(&rec.header.source_id, &rec.header.group_id);
    let rec_seed = opts.seed ^ shash.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut rng = SimRng::from_seed(rec_seed);

    let (sw, sh) = (rec.header.w as usize, rec.header.h as usize);
    let (fl_mm, wide_f) = cam.zoom_state(rng.next_f64());
    let af_f = wide_f;

    // Merge optional teacher overlay without overwriting native GT.
    let mut depth_kind = rec.header.depth_kind;
    let teacher_depth_resized: Option<Vec<f32>> = if rec.depth_m.is_none() {
        teacher.and_then(|t| {
            t.depth_m.as_ref().map(|dm| {
                depth_kind = DepthKind::TeacherMetric;
                resize_f32_nearest(dm, t.depth_w, t.depth_h, sw, sh)
            })
        })
    } else {
        None
    };
    let depth_ref = rec.depth_m.as_deref().or(teacher_depth_resized.as_deref());

    let mut used_teacher_sem = false;
    let fg_opt = rec.fg_mask.as_deref().or_else(|| {
        teacher.and_then(|t| t.fg_mask.as_deref()).inspect(|_| {
            used_teacher_sem = true;
        })
    });
    let face_opt = rec.face_mask.as_deref().or_else(|| {
        teacher.and_then(|t| t.face_mask.as_deref()).inspect(|_| {
            used_teacher_sem = true;
        })
    });
    let eye_opt = rec.eye_mask.as_deref().or_else(|| {
        teacher.and_then(|t| t.eye_mask.as_deref()).inspect(|_| {
            used_teacher_sem = true;
        })
    });

    let spec_boost = if rec.header.is_native_raw {
        1.0
    } else if rng.bernoulli(0.35) {
        rng.uniform(2.0, 8.0) as f32
    } else {
        1.5
    };
    let (lin_rgb, luma, scene_has_spec) = prepare_linear_scene(rec, spec_boost);

    let base_vm = ValidMask::empty()
        .with(ValidMask::IMAGE, true)
        .with(
            ValidMask::METRIC_DEPTH,
            depth_kind == DepthKind::MetricNative,
        )
        .with(ValidMask::REL_DEPTH, depth_kind == DepthKind::RelativeOnly)
        .with(
            ValidMask::TEACHER_DEPTH,
            depth_kind == DepthKind::TeacherMetric,
        )
        .with(ValidMask::FG_MASK, fg_opt.is_some())
        .with(ValidMask::FACE_MASK, face_opt.is_some())
        .with(ValidMask::EYE_MASK, eye_opt.is_some())
        .with(ValidMask::OCCLUSION_MASK, depth_ref.is_some())
        .with(ValidMask::SPECULAR_MASK, true)
        .with(ValidMask::NATIVE_RAW, rec.header.is_native_raw)
        .with(ValidMask::EXIF, rec.header.exif.is_present())
        .with(ValidMask::TEACHER_SEMANTICS, used_teacher_sem);

    let mut base_reg = 0u32;
    if rec.header.is_native_raw {
        base_reg |= regime::NATIVE_RAW_HDR;
    }
    if rec.header.transparent_glass {
        base_reg |= regime::TRANSPARENT_GLASS;
    }
    if face_opt.is_some_and(|m| m.iter().any(|&v| v > 128)) {
        base_reg |= regime::PORTRAIT_FACE;
    }

    let mut out = RecordOut {
        split: rec.header.split,
        scene: Vec::with_capacity(opts.scenenet_per_image),
        sp: Vec::with_capacity(opts.split_pupil_per_image),
        dfd2: Vec::with_capacity(opts.defocus2_per_image),
        dfd3: Vec::with_capacity(opts.defocus3_per_image),
        dp: None,
        missing_teacher: teacher.is_none(),
        no_phase_skips: 0,
    };

    // 1. SceneNet Small YCC samples.
    if opts.scenenet_per_image > 0 {
        let mn = MASK_W * MASK_H;
        let mut dm_f16 = vec![0u16; mn];
        let mut rp_f16 = vec![0u16; mn];
        let mut dvalid = vec![0u8; mn];
        let mut occ = vec![0u8; mn];
        let mut dm_ds = vec![f32::NAN; mn];
        if let Some(dm) = depth_ref {
            dm_ds = resize_f32_nearest(dm, sw, sh, MASK_W, MASK_H);
            for i in 0..mn {
                let d = dm_ds[i];
                if d.is_finite() && (0.03..=200.0).contains(&d) {
                    dm_f16[i] = f16_bits(d);
                    rp_f16[i] = f16_bits(cam.depth_m_to_rel_pulse_at(f64::from(d), fl_mm) as f32);
                    dvalid[i] = 1;
                }
            }
            for y in 0..MASK_H {
                for x in 0..MASK_W {
                    let c = dm_ds[y * MASK_W + x];
                    if !c.is_finite() {
                        continue;
                    }
                    let mut jump = 0.0f32;
                    if x + 1 < MASK_W && dm_ds[y * MASK_W + x + 1].is_finite() {
                        let n = dm_ds[y * MASK_W + x + 1];
                        jump = jump.max((c - n).abs() / c.min(n).max(0.05));
                    }
                    if y + 1 < MASK_H && dm_ds[(y + 1) * MASK_W + x].is_finite() {
                        let n = dm_ds[(y + 1) * MASK_W + x];
                        jump = jump.max((c - n).abs() / c.min(n).max(0.05));
                    }
                    occ[y * MASK_W + x] = ((jump / 0.35).clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
        }
        let mut spec_mask = vec![0u8; mn];
        for y in 0..MASK_H {
            let y0 = (y * sh) / MASK_H;
            let y1 = (((y + 1) * sh) / MASK_H).max(y0 + 1).min(sh);
            for x in 0..MASK_W {
                let x0 = (x * sw) / MASK_W;
                let x1 = (((x + 1) * sw) / MASK_W).max(x0 + 1).min(sw);
                let mut mx = 0.0f32;
                for yy in y0..y1 {
                    for xx in x0..x1 {
                        mx = mx.max(luma[yy * sw + xx]);
                    }
                }
                let s = ((mx - 0.9) / 2.0).clamp(0.0, 1.0);
                spec_mask[y * MASK_W + x] = (s * 255.0).round() as u8;
            }
        }
        let mut ref_spec = cam.noise_ref_spec();
        ref_spec.optics = cam.optics_spec_at(fl_mm, af_f);
        for _ in 0..opts.scenenet_per_image {
            let ev = sample_ev(&mut rng);
            let shoot_f = sample_shooting_aperture(wide_f, cam.min_aperture_f, &mut rng);
            let roi = sample_roi_norm(cam, true, &mut rng);
            let max_exp_s = if ev <= -2.0 { 1.0 / 15.0 } else { 1.0 / 60.0 };
            let exp = cal.exposure_for_max_exp_s(
                &ref_spec,
                ev,
                af_f,
                ReadNoiseMode::OpticalBlack,
                max_exp_s,
            );
            let rx = ((roi[0] * MASK_W as f64) as usize).min(MASK_W - 1);
            let ry = ((roi[1] * MASK_H as f64) as usize).min(MASK_H - 1);
            let subj_d = if dm_ds[ry * MASK_W + rx].is_finite() {
                f64::from(dm_ds[ry * MASK_W + rx])
            } else {
                sample_distance_m(cam, &mut rng)
            };
            let subj_p = cam.depth_m_to_rel_pulse_at(subj_d, fl_mm);
            // Mix 50% independent pre-S1 lens parking positions (prevents
            // SceneNet from shortcutting `cmd_rel_pulse` as a depth proxy)
            // with 50% near/moderate defocus around the subject (keeps macro
            // frames informative rather than uniformly washed out).
            let opt_p = if rng.bernoulli(0.5) {
                cam.depth_m_to_rel_pulse_at(sample_distance_m(cam, &mut rng), fl_mm)
            } else {
                subj_p + rng.uniform(-120.0, 120.0)
            }
            .clamp(0.0, f64::from(cam.max_rel_pulse()));
            let dir = if rng.bernoulli(0.5) { 1.0f32 } else { -1.0f32 };
            let b_off = if dir > 0.0 {
                0.0
            } else {
                f64::from(cam.nominal_backlash_pulses)
            };
            let cmd_p = (opt_p - b_off).round();
            let gyro = [rng.normal(0.0, 0.015), rng.normal(0.0, 0.015)];
            let (ycc_hi, ycc_lo) = render_small_ycc(
                &SmallYccReq {
                    lin_rgb: &lin_rgb,
                    depth_m: depth_ref,
                    sw,
                    sh,
                    cam,
                    fl_mm,
                    af_f,
                    focus_rel_pulse: opt_p,
                    fallback_depth_m: subj_d,
                    exp: &exp,
                },
                &mut rng,
            );
            let mut rf = base_reg | distance_regime(subj_d);
            if ev <= 0.0 && scene_has_spec {
                rf |= regime::NIGHT_SPECULAR;
            }
            if !cam.pdaf_contains(roi[0], roi[1]) {
                rf |= regime::OUTER_NO_PDAF;
            }
            let has_roi_d = dm_ds[ry * MASK_W + rx].is_finite();
            let vm = base_vm.with(ValidMask::DEFOCUS_TARGET, has_roi_d);
            out.scene.push(SceneSample {
                source_id: rec.header.source_id.clone(),
                spdx: rec.header.spdx.as_str().to_string(),
                ycc_hi,
                ycc_lo,
                scalar: [
                    finite_f32(ev),
                    finite_f32((exp.iso.max(1) as f64).log2()),
                    finite_f32((exp.exposure_us as f64) * 1e-3),
                    finite_f32(af_f),
                    finite_f32(shoot_f),
                    finite_f32(fl_mm),
                    finite_f32(cmd_p),
                    dir,
                    finite_f32(roi[0]),
                    finite_f32(roi[1]),
                    finite_f32(gyro[0]),
                    finite_f32(gyro[1]),
                ],
                depth_m: dm_f16.clone(),
                rel_pulse: rp_f16.clone(),
                depth_valid: dvalid.clone(),
                fg_mask: fg_opt.map_or_else(|| vec![0u8; mn], <[u8]>::to_vec),
                face_mask: face_opt.map_or_else(|| vec![0u8; mn], <[u8]>::to_vec),
                eye_mask: eye_opt.map_or_else(|| vec![0u8; mn], <[u8]>::to_vec),
                occ_mask: occ.clone(),
                spec_mask: spec_mask.clone(),
                roi_target: [
                    finite_f32(if has_roi_d { subj_d } else { 0.0 }),
                    finite_f32(if has_roi_d { subj_p } else { 0.0 }),
                    finite_f32(opt_p),
                    finite_f32(if has_roi_d { subj_p - opt_p } else { 0.0 }),
                ],
                regime_flags: rf,
                meta: SampleMeta {
                    valid_mask: vm.0,
                    modality: rec.header.modality as u8,
                    is_native_raw: u8::from(rec.header.is_native_raw),
                    depth_kind: depth_kind as u8,
                    sample_hash: shash,
                    group_hash: ghash,
                    dynamic_range: rec.header.dynamic_range,
                },
            });
        }
    }

    // 2. On-S1 SplitPupilNet-T + DefocusNet-2/3 sharing one CachedPatchRenderer per image!
    let want_sp = if cam.has_phase_sensor() {
        opts.split_pupil_per_image
    } else {
        out.no_phase_skips += opts.split_pupil_per_image as u64;
        0
    };
    if want_sp + opts.defocus2_per_image + opts.defocus3_per_image > 0 {
        let crop = extract_patch_crop(
            &CropCtx {
                luma: &luma,
                depth_m: depth_ref,
                depth_kind,
                sw,
                sh,
                geom,
                cam,
                fl_mm,
            },
            &mut rng,
        );
        let optics = cam.optics_spec_at(fl_mm, af_f);
        let system_sigma_px = geom.system_sigma_px(&optics, af_f);
        let want_v2 = opts.shard_version == ShardVersion::V2;
        let patch = LayeredScenePatch::from_rgbd(&crop.luma, &crop.depth_m, *geom, optics);
        let renderer =
            CachedPatchRenderer::new(patch, af_f, cam.um_per_pulse, cam.has_phase_sensor());
        let mut scratch = ReadoutScratch::default();
        let mut roi_buf = Vec::new();
        let fg9_bits = crop.fg_tiles9.map(f16_bits);
        let fg16_bits = crop.fg_tiles16.map(f16_bits);
        let row_fg9_bits = crop.row_fg9.map(f16_bits);
        let mut patch_reg = base_reg | distance_regime(crop.subject_depth_m);
        if crop.is_bimodal {
            patch_reg |= regime::BUSY_BG_BIMODAL;
        }
        if crop.low_contrast {
            patch_reg |= regime::LOW_CONTRAST;
        }
        if crop.horizontal_only {
            patch_reg |= regime::HORIZONTAL_ONLY;
        }
        if crop.periodic_alias {
            patch_reg |= regime::PERIODIC_ALIAS;
        }
        let patch_vm = base_vm
            .with(ValidMask::SYNTH_SURFACE_DEPTH, crop.used_synth_surface)
            .with(ValidMask::DEFOCUS_TARGET, true);

        for k in 0..want_sp {
            let ev = sample_ev(&mut rng);
            let shoot_f = sample_shooting_aperture(wide_f, cam.min_aperture_f, &mut rng);
            let tol = sample_tolerance(cam, rec_seed ^ (0x1000 + k as u64), &mut rng);
            let roi = sample_roi_norm(cam, false, &mut rng);
            let n_steps = rng.int_inclusive(1, 3) as usize;
            let v2_seed = want_v2.then(|| {
                rec_seed ^ 0xAFD2_0000_0000_0001 ^ (k as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
            });
            let mut tout = run_trajectory(
                &TrajCtx {
                    cam,
                    cal,
                    geom,
                    renderer: &renderer,
                    crop: &crop,
                    fl_mm,
                    af_f,
                    shoot_f,
                    ev,
                    tol,
                    roi_norm: roi,
                    n_steps,
                    for_dfd: false,
                    v2_seed,
                    system_sigma_px,
                },
                &mut scratch,
                &mut roi_buf,
                &mut rng,
            );
            let steps = &mut tout.steps;
            if let Some(cur) = steps.pop() {
                let mut prev_taps = [0u16; 2 * PHASE_CORR_TAPS];
                let mut prev_scalar = [0.0f32; 2 * PREV_SCALAR_DIM];
                let has_p1 = !steps.is_empty();
                let has_p2 = steps.len() >= 2;
                if let Some(p1) = steps.last() {
                    prev_taps[..PHASE_CORR_TAPS].copy_from_slice(&p1.taps49);
                    prev_scalar[..PREV_SCALAR_DIM].copy_from_slice(&make_prev_scalar(&cur, p1));
                }
                if has_p2 {
                    let p2 = &steps[steps.len() - 2];
                    prev_taps[PHASE_CORR_TAPS..].copy_from_slice(&p2.taps49);
                    prev_scalar[PREV_SCALAR_DIM..].copy_from_slice(&make_prev_scalar(&cur, p2));
                }
                let mut rf = patch_reg;
                if ev <= 0.0 && crop.has_specular {
                    rf |= regime::NIGHT_SPECULAR;
                }
                if cur.periodic_hint {
                    rf |= regime::PERIODIC_ALIAS;
                }
                if (cur.mode_id - 23.0).abs() < 0.5 || (cur.mode_id - 200.0).abs() < 0.5 {
                    rf |= regime::MODE_200HZ;
                }
                let mask_bits = cur.strip_meta[3];
                if mask_bits != 0 && mask_bits != 0x01ff {
                    rf |= regime::PARTIAL_PDAF;
                }
                let v2 = if want_v2 {
                    tout.sp_stack.map(|stack| {
                        let pair_src = if let Some(p1) = steps.last() {
                            Some((p1, true))
                        } else {
                            tout.sp_fwd_pair.as_deref().map(|fp| (fp, false))
                        };
                        let pair = make_phase_pair_v2(&cur, pair_src, cam);
                        Box::new(SpV2Extra {
                            stack,
                            pair,
                            fg_tiles16: fg16_bits,
                            row_fg9: row_fg9_bits,
                        })
                    })
                } else {
                    None
                };
                let mut vm = patch_vm
                    .with(ValidMask::PHASE_STRIPS, cur.has_phase)
                    .with(ValidMask::HAS_STEP_PREV1, has_p1)
                    .with(ValidMask::HAS_STEP_PREV2, has_p2);
                if let Some(ref ex) = v2 {
                    vm = vm
                        .with(ValidMask::PHASE_STACK, ex.stack.valid)
                        .with(ValidMask::PHASE_PAIR_2STEP, ex.pair.valid)
                        .with(ValidMask::SUBTILE_FG_GT, true);
                }
                let target = make_gt_target(&crop, cur.true_opt_rel_pulse, cam, shoot_f);
                out.sp.push(SpSample {
                    source_id: rec.header.source_id.clone(),
                    spdx: rec.header.spdx.as_str().to_string(),
                    step: cur,
                    prev_taps,
                    prev_scalar,
                    target,
                    tol: make_gt_tol(cam, tol),
                    fg_tiles9: fg9_bits,
                    regime_flags: rf,
                    meta: SampleMeta {
                        valid_mask: vm.0,
                        modality: rec.header.modality as u8,
                        is_native_raw: u8::from(rec.header.is_native_raw),
                        depth_kind: depth_kind as u8,
                        sample_hash: shash,
                        group_hash: ghash,
                        dynamic_range: rec.header.dynamic_range,
                    },
                    v2,
                });
            }
        }

        for (t_steps, count, tag) in [
            (2usize, opts.defocus2_per_image, 0x2000u64),
            (3usize, opts.defocus3_per_image, 0x3000u64),
        ] {
            for k in 0..count {
                let ev = sample_ev(&mut rng);
                let shoot_f = sample_shooting_aperture(wide_f, cam.min_aperture_f, &mut rng);
                let tol = sample_tolerance(cam, rec_seed ^ (tag + k as u64), &mut rng);
                let roi = sample_roi_norm(cam, true, &mut rng);
                let v2_seed = want_v2.then(|| {
                    rec_seed
                        ^ 0xAFD2_0000_0000_0002
                        ^ (tag + k as u64).wrapping_mul(0x94D0_49BB_1331_11EB)
                });
                let steps = run_trajectory(
                    &TrajCtx {
                        cam,
                        cal,
                        geom,
                        renderer: &renderer,
                        crop: &crop,
                        fl_mm,
                        af_f,
                        shoot_f,
                        ev,
                        tol,
                        roi_norm: roi,
                        n_steps: t_steps,
                        for_dfd: true,
                        v2_seed,
                        system_sigma_px,
                    },
                    &mut scratch,
                    &mut roi_buf,
                    &mut rng,
                )
                .steps;
                if steps.len() != t_steps {
                    continue;
                }
                let last = &steps[t_steps - 1];
                let any_phase = cam.has_phase_sensor() && steps.iter().any(|s| s.has_phase);
                let mut rf = patch_reg;
                if ev <= 0.0 && crop.has_specular {
                    rf |= regime::NIGHT_SPECULAR;
                }
                if !cam.pdaf_contains(roi[0], roi[1]) {
                    rf |= regime::OUTER_NO_PDAF;
                }
                if steps.iter().any(|s| (s.mode_id - 23.0).abs() < 0.5) {
                    rf |= regime::MODE_200HZ;
                }
                if steps.iter().any(|s| (s.mode_id - 26.0).abs() < 0.5) {
                    rf |= regime::MODE_400HZ;
                }
                let mut vm = patch_vm
                    .with(ValidMask::PHASE_STRIPS, any_phase)
                    .with(ValidMask::HAS_STEP_PREV1, true)
                    .with(ValidMask::HAS_STEP_PREV2, t_steps >= 3);
                let v2 = if want_v2 {
                    let has_native = steps.iter().all(|s| s.native_dfd.is_some());
                    vm = vm
                        .with(ValidMask::NATIVE_ROI_DFD, has_native)
                        .with(ValidMask::SUBTILE_FG_GT, true);
                    let mut tile_defocus_um16 = [0.0f32; SUBTILE_GRID * SUBTILE_GRID];
                    for (dst, &tp) in tile_defocus_um16.iter_mut().zip(&crop.tile_rel_pulse16) {
                        *dst = finite_f32((tp - last.true_opt_rel_pulse) * cam.um_per_pulse);
                    }
                    Some(Box::new(DfdV2Extra {
                        fg_tiles16: fg16_bits,
                        tile_defocus_um16,
                        row_fg9: row_fg9_bits,
                    }))
                } else {
                    None
                };
                let sample = DfdSample {
                    source_id: rec.header.source_id.clone(),
                    spdx: rec.header.spdx.as_str().to_string(),
                    target: make_gt_target(&crop, last.true_opt_rel_pulse, cam, shoot_f),
                    steps,
                    tol: make_gt_tol(cam, tol),
                    fg_tiles9: fg9_bits,
                    regime_flags: rf,
                    meta: SampleMeta {
                        valid_mask: vm.0,
                        modality: rec.header.modality as u8,
                        is_native_raw: u8::from(rec.header.is_native_raw),
                        depth_kind: depth_kind as u8,
                        sample_hash: shash,
                        group_hash: ghash,
                        dynamic_range: rec.header.dynamic_range,
                    },
                    v2,
                };
                if t_steps == 2 {
                    out.dfd2.push(sample);
                } else {
                    out.dfd3.push(sample);
                }
            }
        }
    }

    // 3. M3 real optical dual-pixel shard row (when present).
    if let (Some(dl), Some(dr)) = (&rec.dp_left, &rec.dp_right) {
        let rgb_hwc = resize_rgb8_area(&rec.srgb8, sw, sh, DP_W, DP_H);
        let plane = DP_W * DP_H;
        let mut rgb_chw = vec![0u8; plane * 3];
        for i in 0..plane {
            rgb_chw[i] = rgb_hwc[i * 3];
            rgb_chw[plane + i] = rgb_hwc[i * 3 + 1];
            rgb_chw[2 * plane + i] = rgb_hwc[i * 3 + 2];
        }
        let mn = MASK_W * MASK_H;
        let rel_depth = match depth_ref {
            Some(dm) => resize_f32_nearest(dm, sw, sh, MASK_W, MASK_H)
                .into_iter()
                .map(f16_bits)
                .collect(),
            None => vec![0u16; mn],
        };
        let depth_conf = match &rec.dp_conf {
            Some(c) => resize_u8_area(c, DP_W, DP_H, MASK_W, MASK_H),
            None => vec![0u8; mn],
        };
        let vm = base_vm.with(ValidMask::DUAL_PIXEL, true);
        out.dp = Some(DpSample {
            source_id: rec.header.source_id.clone(),
            spdx: rec.header.spdx.as_str().to_string(),
            dp_left: dl.clone(),
            dp_right: dr.clone(),
            rgb_chw,
            rel_depth,
            depth_conf,
            regime_flags: base_reg | regime::REAL_DUAL_PIXEL,
            meta: SampleMeta {
                valid_mask: vm.0,
                modality: rec.header.modality as u8,
                is_native_raw: u8::from(rec.header.is_native_raw),
                depth_kind: depth_kind as u8,
                sample_hash: shash,
                group_hash: ghash,
                dynamic_range: rec.header.dynamic_range,
            },
        });
    }

    out
}

fn svec(xs: &[&str]) -> Vec<String> {
    xs.iter().map(|s| (*s).to_string()).collect()
}

fn scalar_feature_names() -> Vec<String> {
    svec(&[
        "ev",
        "log2_iso",
        "exposure_us",
        "frame_dt_ms",
        "frame_age_ms",
        "af_aperture_f",
        "shooting_aperture_f",
        "focal_length_mm",
        "cmd_rel_pulse",
        "motor_dir",
        "roi_nx",
        "roi_ny",
        "gyro_yaw_rad_s",
        "gyro_pitch_rad_s",
        "sensor_mode_id",
        "svr",
        "coadded_frames",
        "pdaf_enabled",
        "is_pre_s1_cached",
        "obs_in_motion_blur_um",
        "lens_velocity_pps",
        "lag_step_um",
        "tap_noise_sigma",
        "lr_asymmetry",
        "sat_fraction",
        "valid_ring_slots",
    ])
}

fn push_meta_tensors(metas: &[SampleMeta], out: &mut Vec<RawTensor>) -> Vec<u32> {
    let n = metas.len();
    let vm: Vec<u32> = metas.iter().map(|m| m.valid_mask).collect();
    let modv: Vec<u8> = metas.iter().map(|m| m.modality).collect();
    let rawv: Vec<u8> = metas.iter().map(|m| m.is_native_raw).collect();
    let dkv: Vec<u8> = metas.iter().map(|m| m.depth_kind).collect();
    let shv: Vec<u64> = metas.iter().map(|m| m.sample_hash).collect();
    let ghv: Vec<u64> = metas.iter().map(|m| m.group_hash).collect();
    let drv: Vec<f32> = metas.iter().map(|m| m.dynamic_range).collect();
    out.push(RawTensor::u32(
        TensorGroup::Meta,
        "valid_mask",
        vec![n],
        &vm,
    ));
    out.push(RawTensor::u8(TensorGroup::Meta, "modality", vec![n], modv));
    out.push(RawTensor::u8(
        TensorGroup::Meta,
        "is_native_raw",
        vec![n],
        rawv,
    ));
    out.push(RawTensor::u8(TensorGroup::Meta, "depth_kind", vec![n], dkv));
    out.push(RawTensor::u64(
        TensorGroup::Meta,
        "sample_hash",
        vec![n],
        &shv,
    ));
    out.push(RawTensor::u64(
        TensorGroup::Meta,
        "group_hash",
        vec![n],
        &ghv,
    ));
    out.push(RawTensor::f32(
        TensorGroup::Meta,
        "dynamic_range",
        vec![n],
        &drv,
    ));
    vm
}

fn count_src_spdx<'a>(
    it: impl Iterator<Item = (&'a str, &'a str)>,
) -> (BTreeMap<String, u64>, BTreeMap<String, u64>) {
    let mut sc = BTreeMap::new();
    let mut lc = BTreeMap::new();
    for (s, l) in it {
        *sc.entry(s.to_string()).or_insert(0) += 1;
        *lc.entry(l.to_string()).or_insert(0) += 1;
    }
    (sc, lc)
}

fn shard_paths(
    opts: &BuildOptions,
    split: CorpusSplit,
    kind: ShardKind,
    stem: &str,
) -> (String, String, PathBuf) {
    let pfx = if opts.shard_prefix.is_empty() {
        String::new()
    } else {
        format!("{}_", opts.shard_prefix)
    };
    let id = format!("{pfx}{}_{}_{stem}", split.as_str(), kind.as_str());
    let rel = format!("shards/{}/{}/{id}.afds", split.as_str(), kind.as_str());
    let abs = opts.work_dir.join(&rel);
    (id, rel, abs)
}

fn write_scene_shard(
    opts: &BuildOptions,
    split: CorpusSplit,
    stem: &str,
    rows: &[SceneSample],
) -> DataResult<ShardManifestEntry> {
    let n = rows.len();
    let (id, rel, abs) = shard_paths(opts, split, ShardKind::Scenenet, stem);
    let mut yhi = Vec::with_capacity(n * 3 * YCC_HI_H * YCC_HI_W);
    let mut ylo = Vec::with_capacity(n * 3 * YCC_LO_H * YCC_LO_W);
    let mut sc = Vec::with_capacity(n * SCENE_SCALAR_DIM);
    let mut dm = Vec::with_capacity(n * MASK_H * MASK_W);
    let mut rp = Vec::with_capacity(n * MASK_H * MASK_W);
    let mut dv = Vec::with_capacity(n * MASK_H * MASK_W);
    let mut fg = Vec::with_capacity(n * MASK_H * MASK_W);
    let mut fa = Vec::with_capacity(n * MASK_H * MASK_W);
    let mut ey = Vec::with_capacity(n * MASK_H * MASK_W);
    let mut oc = Vec::with_capacity(n * MASK_H * MASK_W);
    let mut sp = Vec::with_capacity(n * MASK_H * MASK_W);
    let mut rt = Vec::with_capacity(n * 4);
    let mut rf = Vec::with_capacity(n);
    let mut metas = Vec::with_capacity(n);
    for r in rows {
        yhi.extend_from_slice(&r.ycc_hi);
        ylo.extend_from_slice(&r.ycc_lo);
        sc.extend_from_slice(&r.scalar);
        dm.extend_from_slice(&r.depth_m);
        rp.extend_from_slice(&r.rel_pulse);
        dv.extend_from_slice(&r.depth_valid);
        fg.extend_from_slice(&r.fg_mask);
        fa.extend_from_slice(&r.face_mask);
        ey.extend_from_slice(&r.eye_mask);
        oc.extend_from_slice(&r.occ_mask);
        sp.extend_from_slice(&r.spec_mask);
        rt.extend_from_slice(&r.roi_target);
        rf.push(r.regime_flags);
        metas.push(r.meta);
    }
    let mut tensors = vec![
        RawTensor::u8(
            TensorGroup::Obs,
            "ycc_192x128",
            vec![n, 3, YCC_HI_H, YCC_HI_W],
            yhi,
        ),
        RawTensor::u8(
            TensorGroup::Obs,
            "ycc_128x96",
            vec![n, 3, YCC_LO_H, YCC_LO_W],
            ylo,
        ),
        RawTensor::f32(TensorGroup::Obs, "scalar", vec![n, SCENE_SCALAR_DIM], &sc),
        RawTensor::f16_bits(TensorGroup::Gt, "depth_m", vec![n, MASK_H, MASK_W], &dm),
        RawTensor::f16_bits(TensorGroup::Gt, "rel_pulse", vec![n, MASK_H, MASK_W], &rp),
        RawTensor::u8(TensorGroup::Gt, "depth_valid", vec![n, MASK_H, MASK_W], dv),
        RawTensor::u8(TensorGroup::Gt, "fg_mask", vec![n, MASK_H, MASK_W], fg),
        RawTensor::u8(TensorGroup::Gt, "face_mask", vec![n, MASK_H, MASK_W], fa),
        RawTensor::u8(TensorGroup::Gt, "eye_mask", vec![n, MASK_H, MASK_W], ey),
        RawTensor::u8(
            TensorGroup::Gt,
            "occlusion_mask",
            vec![n, MASK_H, MASK_W],
            oc,
        ),
        RawTensor::u8(
            TensorGroup::Gt,
            "specular_mask",
            vec![n, MASK_H, MASK_W],
            sp,
        ),
        RawTensor::f32(TensorGroup::Gt, "roi_target", vec![n, 4], &rt),
        RawTensor::u32(TensorGroup::Gt, "regime_flags", vec![n], &rf),
    ];
    let vms = push_meta_tensors(&metas, &mut tensors);
    let (source_counts, spdx_counts) =
        count_src_spdx(rows.iter().map(|r| (r.source_id.as_str(), r.spdx.as_str())));
    let mut fnames = BTreeMap::new();
    fnames.insert(
        "obs.scalar".to_string(),
        svec(&[
            "ev",
            "log2_iso",
            "exposure_ms",
            "af_aperture_f",
            "shooting_aperture_f",
            "focal_length_mm",
            "cmd_rel_pulse",
            "motor_dir",
            "roi_nx",
            "roi_ny",
            "gyro_yaw_rad_s",
            "gyro_pitch_rad_s",
        ]),
    );
    fnames.insert(
        "gt.roi_target".to_string(),
        svec(&[
            "subject_depth_m",
            "subject_rel_pulse",
            "true_opt_rel_pulse",
            "defocus_pulses",
        ]),
    );
    write_shard_version(
        &abs,
        opts.shard_version,
        ShardWriteSpec {
            shard_id: id,
            rel_path: rel,
            kind: ShardKind::Scenenet,
            split,
            camera: &opts.camera,
            seed: opts.seed,
            num_samples: n,
            valid_masks: &vms,
            source_counts,
            spdx_counts,
            feature_names: fnames,
            tensors,
        },
    )
}

fn write_sp_shard(
    opts: &BuildOptions,
    split: CorpusSplit,
    stem: &str,
    rows: &[SpSample],
) -> DataResult<ShardManifestEntry> {
    let n = rows.len();
    let (id, rel, abs) = shard_paths(opts, split, ShardKind::SplitPupil, stem);
    let mut ls = Vec::with_capacity(n * STRIP_ROWS * STRIP_W);
    let mut rs = Vec::with_capacity(n * STRIP_ROWS * STRIP_W);
    let mut lc = Vec::with_capacity(n * STRIP_ROWS * 4);
    let mut rc = Vec::with_capacity(n * STRIP_ROWS * 4);
    let mut sm = Vec::with_capacity(n * 12);
    let mut tp = Vec::with_capacity(n * PHASE_CORR_TAPS);
    let mut zvm = Vec::with_capacity(n * 2);
    let mut zn = Vec::with_capacity(n * 9 * ZONE_DIM);
    let mut cd = Vec::with_capacity(n * CDAF_DIM);
    let mut sc = Vec::with_capacity(n * SCALAR_DIM);
    let mut pt = Vec::with_capacity(n * 2 * PHASE_CORR_TAPS);
    let mut ps = Vec::with_capacity(n * 2 * PREV_SCALAR_DIM);
    let mut tg = Vec::with_capacity(n * 8);
    let mut tl = Vec::with_capacity(n * 4);
    let mut fg9 = Vec::with_capacity(n * 9);
    let mut rf = Vec::with_capacity(n);
    let mut metas = Vec::with_capacity(n);
    for r in rows {
        ls.extend_from_slice(&r.step.left_sum);
        rs.extend_from_slice(&r.step.right_sum);
        lc.extend_from_slice(&r.step.left_clip);
        rc.extend_from_slice(&r.step.right_clip);
        sm.extend_from_slice(&r.step.strip_meta);
        tp.extend_from_slice(&r.step.taps49);
        zvm.push(r.step.zaf_valid_mask as u32);
        zvm.push((r.step.zaf_valid_mask >> 32) as u32);
        zn.extend_from_slice(&r.step.zones);
        cd.extend_from_slice(&r.step.cdaf);
        sc.extend_from_slice(&r.step.scalar);
        pt.extend_from_slice(&r.prev_taps);
        ps.extend_from_slice(&r.prev_scalar);
        tg.extend_from_slice(&r.target);
        tl.extend_from_slice(&r.tol);
        fg9.extend_from_slice(&r.fg_tiles9);
        rf.push(r.regime_flags);
        metas.push(r.meta);
    }
    let mut tensors = vec![
        RawTensor::u32(
            TensorGroup::Obs,
            "left_sum",
            vec![n, STRIP_ROWS, STRIP_W],
            &ls,
        ),
        RawTensor::u32(
            TensorGroup::Obs,
            "right_sum",
            vec![n, STRIP_ROWS, STRIP_W],
            &rs,
        ),
        RawTensor::u32(TensorGroup::Obs, "left_clip", vec![n, STRIP_ROWS, 4], &lc),
        RawTensor::u32(TensorGroup::Obs, "right_clip", vec![n, STRIP_ROWS, 4], &rc),
        RawTensor::u16(TensorGroup::Obs, "strip_meta", vec![n, 12], &sm),
        RawTensor::f16_bits(
            TensorGroup::Obs,
            "zaf_taps49",
            vec![n, PHASE_CORR_TAPS],
            &tp,
        ),
        RawTensor::u32(TensorGroup::Obs, "zaf_valid_mask", vec![n, 2], &zvm),
        RawTensor::f16_bits(TensorGroup::Obs, "zones", vec![n, 9, ZONE_DIM], &zn),
        RawTensor::f32(TensorGroup::Obs, "cdaf", vec![n, CDAF_DIM], &cd),
        RawTensor::f32(TensorGroup::Obs, "scalar", vec![n, SCALAR_DIM], &sc),
        RawTensor::f16_bits(
            TensorGroup::Obs,
            "prev_taps49",
            vec![n, 2, PHASE_CORR_TAPS],
            &pt,
        ),
        RawTensor::f32(
            TensorGroup::Obs,
            "prev_scalar",
            vec![n, 2, PREV_SCALAR_DIM],
            &ps,
        ),
        RawTensor::f32(TensorGroup::Gt, "target", vec![n, 8], &tg),
        RawTensor::f32(TensorGroup::Gt, "tol", vec![n, 4], &tl),
        RawTensor::f16_bits(TensorGroup::Gt, "fg_tiles9", vec![n, 9], &fg9),
        RawTensor::u32(TensorGroup::Gt, "regime_flags", vec![n], &rf),
    ];
    let vms = push_meta_tensors(&metas, &mut tensors);
    let (source_counts, spdx_counts) =
        count_src_spdx(rows.iter().map(|r| (r.source_id.as_str(), r.spdx.as_str())));
    let mut fnames = BTreeMap::new();
    fnames.insert("obs.scalar".to_string(), scalar_feature_names());
    fnames.insert(
        "obs.zaf_valid_mask".to_string(),
        svec(&["bits_0_31", "bits_32_48"]),
    );
    fnames.insert(
        "obs.zones".to_string(),
        svec(&[
            "in_pdaf",
            "phase_defocus_um",
            "confidence",
            "contrast_l",
            "contrast_r",
            "sigma_um",
            "pkr",
            "hv_ratio",
            "clipped_frac",
            "roi_weight",
        ]),
    );
    fnames.insert(
        "obs.strip_meta".to_string(),
        svec(&[
            "k_pd_q6",
            "clip_u16",
            "effective_age_q2",
            "in_box_mask",
            "strip_w",
            "roi_w",
            "half_lag_pad",
            "max_lag",
            "rpt_full",
            "rpt_active",
            "stack_n",
            "stacked_slots",
        ]),
    );
    fnames.insert(
        "gt.target".to_string(),
        svec(&[
            "defocus_pulses",
            "defocus_um",
            "subject_rel_pulse",
            "subject_depth_m",
            "true_opt_rel_pulse",
            "bg_rel_pulse",
            "coc_um",
            "is_bimodal",
        ]),
    );
    fnames.insert(
        "gt.tol".to_string(),
        svec(&[
            "phase_gain_scale",
            "cal_offset_pulses",
            "true_backlash_pulses",
            "read_noise_scale",
        ]),
    );
    if opts.shard_version == ShardVersion::V2 {
        let stk_plane = PHASE_STACK_MAX_K * STRIP_ROWS * STRIP_W;
        let mut lstk = Vec::with_capacity(n * stk_plane);
        let mut rstk = Vec::with_capacity(n * stk_plane);
        let mut sfmeta = Vec::with_capacity(n * PHASE_STACK_MAX_K * STACK_FRAME_META_DIM);
        let mut ssum = Vec::with_capacity(n * STACK_SUMMARY_DIM);
        let mut pls = Vec::with_capacity(n * STRIP_ROWS * STRIP_W);
        let mut prs = Vec::with_capacity(n * STRIP_ROWS * STRIP_W);
        let mut plc = Vec::with_capacity(n * STRIP_ROWS * 4);
        let mut prc = Vec::with_capacity(n * STRIP_ROWS * 4);
        let mut psm = Vec::with_capacity(n * 12);
        let mut pzn = Vec::with_capacity(n * 9 * ZONE_DIM);
        let mut pmeta = Vec::with_capacity(n * PAIR_META_DIM);
        let mut fg16 = Vec::with_capacity(n * SUBTILE_GRID * SUBTILE_GRID);
        let mut rfg9 = Vec::with_capacity(n * STRIP_ROWS);
        let mut popt = Vec::with_capacity(n);
        for r in rows {
            let ex = r.v2.as_deref().expect("AFDSHD02 SpSample missing v2 extra");
            lstk.extend_from_slice(&ex.stack.left);
            rstk.extend_from_slice(&ex.stack.right);
            sfmeta.extend_from_slice(&ex.stack.frame_meta);
            ssum.extend_from_slice(&ex.stack.summary);
            pls.extend_from_slice(&ex.pair.left_sum);
            prs.extend_from_slice(&ex.pair.right_sum);
            plc.extend_from_slice(&ex.pair.left_clip);
            prc.extend_from_slice(&ex.pair.right_clip);
            psm.extend_from_slice(&ex.pair.strip_meta);
            pzn.extend_from_slice(&ex.pair.zones);
            pmeta.extend_from_slice(&ex.pair.meta);
            fg16.extend_from_slice(&ex.fg_tiles16);
            rfg9.extend_from_slice(&ex.row_fg9);
            popt.push(ex.pair.gt_pair_opt_rel_pulse);
        }
        tensors.extend([
            RawTensor::u16(
                TensorGroup::Obs,
                "left_stack",
                vec![n, PHASE_STACK_MAX_K, STRIP_ROWS, STRIP_W],
                &lstk,
            ),
            RawTensor::u16(
                TensorGroup::Obs,
                "right_stack",
                vec![n, PHASE_STACK_MAX_K, STRIP_ROWS, STRIP_W],
                &rstk,
            ),
            RawTensor::f32(
                TensorGroup::Obs,
                "stack_frame_meta",
                vec![n, PHASE_STACK_MAX_K, STACK_FRAME_META_DIM],
                &sfmeta,
            ),
            RawTensor::f32(
                TensorGroup::Obs,
                "stack_summary",
                vec![n, STACK_SUMMARY_DIM],
                &ssum,
            ),
            RawTensor::u32(
                TensorGroup::Obs,
                "pair_left_sum",
                vec![n, STRIP_ROWS, STRIP_W],
                &pls,
            ),
            RawTensor::u32(
                TensorGroup::Obs,
                "pair_right_sum",
                vec![n, STRIP_ROWS, STRIP_W],
                &prs,
            ),
            RawTensor::u32(
                TensorGroup::Obs,
                "pair_left_clip",
                vec![n, STRIP_ROWS, 4],
                &plc,
            ),
            RawTensor::u32(
                TensorGroup::Obs,
                "pair_right_clip",
                vec![n, STRIP_ROWS, 4],
                &prc,
            ),
            RawTensor::u16(TensorGroup::Obs, "pair_strip_meta", vec![n, 12], &psm),
            RawTensor::f16_bits(TensorGroup::Obs, "pair_zones", vec![n, 9, ZONE_DIM], &pzn),
            RawTensor::f32(
                TensorGroup::Obs,
                "pair_meta",
                vec![n, PAIR_META_DIM],
                &pmeta,
            ),
            RawTensor::f16_bits(
                TensorGroup::Gt,
                "fg_tiles16",
                vec![n, SUBTILE_GRID, SUBTILE_GRID],
                &fg16,
            ),
            RawTensor::f16_bits(TensorGroup::Gt, "row_fg9", vec![n, STRIP_ROWS], &rfg9),
            RawTensor::f32(TensorGroup::Gt, "pair_opt_rel_pulse", vec![n], &popt),
        ]);
        fnames.insert(
            "obs.stack_frame_meta".to_string(),
            svec(&[
                "valid",
                "age_ms",
                "gyro_x_rad_s",
                "gyro_y_rad_s",
                "clip_frac",
            ]),
        );
        fnames.insert(
            "obs.stack_summary".to_string(),
            svec(&[
                "k_req",
                "k_valid",
                "pan_flushed",
                "frame_dt_ms",
                "exposure_ms",
                "slot0_reuses_cur",
                "nom_shot_a",
                "nom_read_var",
            ]),
        );
        fnames.insert(
            "obs.pair_meta".to_string(),
            svec(&[
                "has_pair",
                "dp_cmd_pulses",
                "dp_cmd_um",
                "cur_dir",
                "pair_dir",
                "dir_reversed",
                "dt_ms",
                "is_prior",
                "pair_mode_id",
                "pair_stack_n",
                "nom_deadband_pulses",
                "um_per_pulse",
            ]),
        );
    }
    write_shard_version(
        &abs,
        opts.shard_version,
        ShardWriteSpec {
            shard_id: id,
            rel_path: rel,
            kind: ShardKind::SplitPupil,
            split,
            camera: &opts.camera,
            seed: opts.seed,
            num_samples: n,
            valid_masks: &vms,
            source_counts,
            spdx_counts,
            feature_names: fnames,
            tensors,
        },
    )
}

fn write_dfd_shard(
    opts: &BuildOptions,
    split: CorpusSplit,
    kind: ShardKind,
    t_steps: usize,
    stem: &str,
    rows: &[DfdSample],
) -> DataResult<ShardManifestEntry> {
    let n = rows.len();
    let (id, rel, abs) = shard_paths(opts, split, kind, stem);
    let mut cd = Vec::with_capacity(n * t_steps * CDAF_DIM);
    let mut sc = Vec::with_capacity(n * t_steps * SCALAR_DIM);
    let mut rl = Vec::with_capacity(n * t_steps * ROI_LUMA_H * ROI_LUMA_W);
    let has_phase = opts.camera.has_phase_sensor();
    let mut tp = if has_phase {
        Vec::with_capacity(n * t_steps * PHASE_CORR_TAPS)
    } else {
        Vec::new()
    };
    let mut zn = if has_phase {
        Vec::with_capacity(n * t_steps * 9 * ZONE_DIM)
    } else {
        Vec::new()
    };
    let mut sop = Vec::with_capacity(n * t_steps);
    let mut tg = Vec::with_capacity(n * 8);
    let mut tl = Vec::with_capacity(n * 4);
    let mut fg9 = Vec::with_capacity(n * 9);
    let mut rf = Vec::with_capacity(n);
    let mut metas = Vec::with_capacity(n);
    let zero_rl = [0u8; ROI_LUMA_W * ROI_LUMA_H];
    for r in rows {
        for s in &r.steps {
            cd.extend_from_slice(&s.cdaf);
            sc.extend_from_slice(&s.scalar);
            rl.extend_from_slice(s.roi_luma.as_ref().unwrap_or(&zero_rl));
            if has_phase {
                tp.extend_from_slice(&s.taps49);
                zn.extend_from_slice(&s.zones);
            }
            sop.push(finite_f32(s.true_opt_rel_pulse));
        }
        tg.extend_from_slice(&r.target);
        tl.extend_from_slice(&r.tol);
        fg9.extend_from_slice(&r.fg_tiles9);
        rf.push(r.regime_flags);
        metas.push(r.meta);
    }
    let mut tensors = vec![
        RawTensor::f32(
            TensorGroup::Obs,
            "cdaf_seq",
            vec![n, t_steps, CDAF_DIM],
            &cd,
        ),
        RawTensor::f32(
            TensorGroup::Obs,
            "scalar_seq",
            vec![n, t_steps, SCALAR_DIM],
            &sc,
        ),
        RawTensor::u8(
            TensorGroup::Obs,
            "roi_luma_seq",
            vec![n, t_steps, ROI_LUMA_H, ROI_LUMA_W],
            rl,
        ),
    ];
    if has_phase {
        tensors.push(RawTensor::f16_bits(
            TensorGroup::Obs,
            "zaf_taps49_seq",
            vec![n, t_steps, PHASE_CORR_TAPS],
            &tp,
        ));
        tensors.push(RawTensor::f16_bits(
            TensorGroup::Obs,
            "zones_seq",
            vec![n, t_steps, 9, ZONE_DIM],
            &zn,
        ));
    }
    tensors.extend([
        RawTensor::f32(TensorGroup::Gt, "target", vec![n, 8], &tg),
        RawTensor::f32(
            TensorGroup::Gt,
            "step_opt_rel_pulse",
            vec![n, t_steps],
            &sop,
        ),
        RawTensor::f32(TensorGroup::Gt, "tol", vec![n, 4], &tl),
        RawTensor::f16_bits(TensorGroup::Gt, "fg_tiles9", vec![n, 9], &fg9),
        RawTensor::u32(TensorGroup::Gt, "regime_flags", vec![n], &rf),
    ]);
    let vms = push_meta_tensors(&metas, &mut tensors);
    let (source_counts, spdx_counts) =
        count_src_spdx(rows.iter().map(|r| (r.source_id.as_str(), r.spdx.as_str())));
    let mut fnames = BTreeMap::new();
    fnames.insert("obs.scalar_seq".to_string(), scalar_feature_names());
    if opts.shard_version == ShardVersion::V2 {
        let mut rnat = Vec::with_capacity(n * t_steps * NATIVE_ROI_H * NATIVE_ROI_W);
        let mut stg = Vec::with_capacity(n * t_steps * SUBTILE_GRID * SUBTILE_GRID * SUBTILE_CH);
        let mut em = Vec::with_capacity(n * t_steps * ROI_EXP_META_DIM);
        let mut fg16 = Vec::with_capacity(n * SUBTILE_GRID * SUBTILE_GRID);
        let mut tdef = Vec::with_capacity(n * SUBTILE_GRID * SUBTILE_GRID);
        let mut rfg9 = Vec::with_capacity(n * STRIP_ROWS);
        let mut ph_l = if has_phase {
            Vec::with_capacity(n * STRIP_ROWS * STRIP_W)
        } else {
            Vec::new()
        };
        let mut ph_r = if has_phase {
            Vec::with_capacity(n * STRIP_ROWS * STRIP_W)
        } else {
            Vec::new()
        };
        let mut ph_lc = if has_phase {
            Vec::with_capacity(n * STRIP_ROWS * 4)
        } else {
            Vec::new()
        };
        let mut ph_rc = if has_phase {
            Vec::with_capacity(n * STRIP_ROWS * 4)
        } else {
            Vec::new()
        };
        let mut ph_sm = if has_phase {
            Vec::with_capacity(n * 12)
        } else {
            Vec::new()
        };
        let mut ph_idx = if has_phase {
            Vec::with_capacity(n)
        } else {
            Vec::new()
        };
        let zero_strip = [0u32; STRIP_ROWS * STRIP_W];
        let zero_clip = [0u32; STRIP_ROWS * 4];
        let zero_sm = [0u16; 12];
        for r in rows {
            for s in &r.steps {
                let nd = s
                    .native_dfd
                    .as_deref()
                    .expect("AFDSHD02 DfdSample step missing native_dfd");
                rnat.extend_from_slice(&nd.roi_native);
                stg.extend_from_slice(&nd.subtile_dfd);
                em.extend_from_slice(&nd.exp_meta);
            }
            let ex =
                r.v2.as_deref()
                    .expect("AFDSHD02 DfdSample missing v2 extra");
            fg16.extend_from_slice(&ex.fg_tiles16);
            tdef.extend_from_slice(&ex.tile_defocus_um16);
            rfg9.extend_from_slice(&ex.row_fg9);
            if has_phase {
                if let Some((si, ps)) = r.steps.iter().enumerate().rev().find(|(_, s)| s.has_phase)
                {
                    ph_l.extend_from_slice(&ps.left_sum);
                    ph_r.extend_from_slice(&ps.right_sum);
                    ph_lc.extend_from_slice(&ps.left_clip);
                    ph_rc.extend_from_slice(&ps.right_clip);
                    ph_sm.extend_from_slice(&ps.strip_meta);
                    ph_idx.push(si as u8);
                } else {
                    ph_l.extend_from_slice(&zero_strip);
                    ph_r.extend_from_slice(&zero_strip);
                    ph_lc.extend_from_slice(&zero_clip);
                    ph_rc.extend_from_slice(&zero_clip);
                    ph_sm.extend_from_slice(&zero_sm);
                    ph_idx.push(u8::MAX);
                }
            }
        }
        tensors.extend([
            RawTensor::f16_bits(
                TensorGroup::Obs,
                "roi_native_seq",
                vec![n, t_steps, NATIVE_ROI_H, NATIVE_ROI_W],
                &rnat,
            ),
            RawTensor::f32(
                TensorGroup::Obs,
                "subtile_dfd_seq",
                vec![n, t_steps, SUBTILE_GRID, SUBTILE_GRID, SUBTILE_CH],
                &stg,
            ),
            RawTensor::f32(
                TensorGroup::Obs,
                "roi_exp_meta_seq",
                vec![n, t_steps, ROI_EXP_META_DIM],
                &em,
            ),
            RawTensor::f16_bits(
                TensorGroup::Gt,
                "fg_tiles16",
                vec![n, SUBTILE_GRID, SUBTILE_GRID],
                &fg16,
            ),
            RawTensor::f32(
                TensorGroup::Gt,
                "tile_defocus_um16",
                vec![n, SUBTILE_GRID, SUBTILE_GRID],
                &tdef,
            ),
            RawTensor::f16_bits(TensorGroup::Gt, "row_fg9", vec![n, STRIP_ROWS], &rfg9),
        ]);
        if has_phase {
            tensors.extend([
                RawTensor::u32(
                    TensorGroup::Obs,
                    "phase_left_last",
                    vec![n, STRIP_ROWS, STRIP_W],
                    &ph_l,
                ),
                RawTensor::u32(
                    TensorGroup::Obs,
                    "phase_right_last",
                    vec![n, STRIP_ROWS, STRIP_W],
                    &ph_r,
                ),
                RawTensor::u32(
                    TensorGroup::Obs,
                    "phase_left_clip_last",
                    vec![n, STRIP_ROWS, 4],
                    &ph_lc,
                ),
                RawTensor::u32(
                    TensorGroup::Obs,
                    "phase_right_clip_last",
                    vec![n, STRIP_ROWS, 4],
                    &ph_rc,
                ),
                RawTensor::u16(
                    TensorGroup::Obs,
                    "phase_strip_meta_last",
                    vec![n, 12],
                    &ph_sm,
                ),
                RawTensor::u8(TensorGroup::Obs, "phase_step_idx_last", vec![n], ph_idx),
            ]);
        }
        fnames.insert(
            "obs.subtile_dfd_seq".to_string(),
            svec(&[
                "oct0_brenner",
                "oct0_lap",
                "oct0_tenengrad",
                "oct1_brenner",
                "oct1_lap",
                "oct1_tenengrad",
                "oct2_brenner",
                "oct2_lap",
                "oct2_tenengrad",
                "oct3_brenner",
                "oct3_lap",
                "oct3_tenengrad",
                "mean_lin",
                "var_lin",
                "clip_frac",
                "nom_noise_var",
            ]),
        );
        fnames.insert(
            "obs.roi_exp_meta_seq".to_string(),
            svec(&[
                "nom_shot_a",
                "nom_read_var",
                "white_headroom",
                "nom_signal_scale",
                "pixel_pitch_um",
                "um_per_pulse",
                "system_sigma_px",
                "nom_deadband_pulses",
            ]),
        );
    }
    write_shard_version(
        &abs,
        opts.shard_version,
        ShardWriteSpec {
            shard_id: id,
            rel_path: rel,
            kind,
            split,
            camera: &opts.camera,
            seed: opts.seed,
            num_samples: n,
            valid_masks: &vms,
            source_counts,
            spdx_counts,
            feature_names: fnames,
            tensors,
        },
    )
}

fn write_dp_shard(
    opts: &BuildOptions,
    split: CorpusSplit,
    stem: &str,
    rows: &[DpSample],
) -> DataResult<ShardManifestEntry> {
    let n = rows.len();
    let (id, rel, abs) = shard_paths(opts, split, ShardKind::DualPixel, stem);
    let mut dl = Vec::with_capacity(n * DP_H * DP_W);
    let mut dr = Vec::with_capacity(n * DP_H * DP_W);
    let mut rgb = Vec::with_capacity(n * 3 * DP_H * DP_W);
    let mut rd = Vec::with_capacity(n * MASK_H * MASK_W);
    let mut dc = Vec::with_capacity(n * MASK_H * MASK_W);
    let mut rf = Vec::with_capacity(n);
    let mut metas = Vec::with_capacity(n);
    for r in rows {
        dl.extend_from_slice(&r.dp_left);
        dr.extend_from_slice(&r.dp_right);
        rgb.extend_from_slice(&r.rgb_chw);
        rd.extend_from_slice(&r.rel_depth);
        dc.extend_from_slice(&r.depth_conf);
        rf.push(r.regime_flags);
        metas.push(r.meta);
    }
    let mut tensors = vec![
        RawTensor::u16(TensorGroup::Obs, "dp_left", vec![n, DP_H, DP_W], &dl),
        RawTensor::u16(TensorGroup::Obs, "dp_right", vec![n, DP_H, DP_W], &dr),
        RawTensor::u8(TensorGroup::Obs, "rgb_preview", vec![n, 3, DP_H, DP_W], rgb),
        RawTensor::f16_bits(TensorGroup::Gt, "rel_depth_m", vec![n, MASK_H, MASK_W], &rd),
        RawTensor::u8(TensorGroup::Gt, "depth_conf", vec![n, MASK_H, MASK_W], dc),
        RawTensor::u32(TensorGroup::Gt, "regime_flags", vec![n], &rf),
    ];
    let vms = push_meta_tensors(&metas, &mut tensors);
    let (source_counts, spdx_counts) =
        count_src_spdx(rows.iter().map(|r| (r.source_id.as_str(), r.spdx.as_str())));
    write_shard_version(
        &abs,
        opts.shard_version,
        ShardWriteSpec {
            shard_id: id,
            rel_path: rel,
            kind: ShardKind::DualPixel,
            split,
            camera: &opts.camera,
            seed: opts.seed,
            num_samples: n,
            valid_masks: &vms,
            source_counts,
            spdx_counts,
            feature_names: BTreeMap::new(),
            tensors,
        },
    )
}

fn count_index_images(idx_path: &Path) -> (u64, u64, u64) {
    let Ok(f) = File::open(idx_path) else {
        return (0, 0, 0);
    };
    let (mut tot, mut tr, mut va) = (0u64, 0u64, 0u64);
    for line in BufReader::with_capacity(1 << 20, f)
        .lines()
        .map_while(Result::ok)
    {
        if let Ok(row) = serde_json::from_str::<IndexEntry>(&line) {
            tot += 1;
            match row.split {
                CorpusSplit::CorpusTrain => tr += 1,
                CorpusSplit::CorpusVal => va += 1,
            }
        }
    }
    (tot, tr, va)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BuildCheckpoint {
    input_fp: String,
    entries: Vec<ShardManifestEntry>,
}

fn build_config_fingerprint(opts: &BuildOptions) -> DataResult<String> {
    let cam_json = serde_json::to_vec(&opts.camera)
        .map_err(|e| DataError::json("camera_profile".to_string(), e))?;
    let (cal_sha, _) = sha256_file(&opts.calibration_path)?;
    let mut h = Sha256::new();
    h.update(b"af_data_build_ckpt_v2\0");
    h.update(&cam_json);
    h.update(b"\0");
    h.update(cal_sha.as_bytes());
    h.update(b"\0");
    h.update(opts.seed.to_le_bytes());
    h.update((opts.scenenet_per_image as u64).to_le_bytes());
    h.update((opts.split_pupil_per_image as u64).to_le_bytes());
    h.update((opts.defocus2_per_image as u64).to_le_bytes());
    h.update((opts.defocus3_per_image as u64).to_le_bytes());
    h.update(opts.shard_prefix.as_bytes());
    if opts.shard_version == ShardVersion::V2 {
        h.update(b"\0afdshd02");
    }
    Ok(hex::encode(&h.finalize()[..8]))
}

fn bundle_input_fingerprint(bpath: &Path, tpath: &Path) -> DataResult<String> {
    let (b_sha, b_len) = sha256_file(bpath)?;
    let mut h = Sha256::new();
    h.update(b"af_data_bundle_fp_v1\0");
    h.update(b_sha.as_bytes());
    h.update(b_len.to_le_bytes());
    if tpath.is_file() {
        let (t_sha, t_len) = sha256_file(tpath)?;
        h.update(b"\x01");
        h.update(t_sha.as_bytes());
        h.update(t_len.to_le_bytes());
    } else {
        h.update(b"\x00");
    }
    Ok(hex::encode(&h.finalize()[..16]))
}

/// Runs the `build` stage over all `canonical/*.afdc` bundles, resuming from
/// already-finalized per-bundle shard checkpoints (keyed by config, bundle, and
/// optional teacher overlay fingerprints) and cleaning stale `.part`s.
pub fn run_build(opts: &BuildOptions, report: &mut PipelineReport) -> DataResult<CorpusManifest> {
    let t0 = Instant::now();
    opts.camera.validate()?;
    let fence = LeakageFence::load(&opts.fence_path, &opts.manifest_path)?;
    let cal = SensorNoiseCalibration::load(&opts.calibration_path).map_err(|e| {
        DataError::Calibration {
            path: opts.calibration_path.clone(),
            reason: e.to_string(),
        }
    })?;
    let geom = PatchGeometry::default();
    let shards_dir = opts.work_dir.join("shards");
    let ckpt_dir = shards_dir.join(".done");
    fs::create_dir_all(&ckpt_dir).map_err(|e| DataError::io(&ckpt_dir, e))?;

    let recovered = remove_stale_parts(&shards_dir);
    if recovered > 0 {
        report.record_global_skip(SkipReason::RecoveredPartialShard, recovered);
        report.push_event(SkipEvent {
            stage: "build".to_string(),
            source_id: "*".to_string(),
            reason: SkipReason::RecoveredPartialShard,
            item: shards_dir.display().to_string(),
            detail: format!("removed {recovered} interrupted .part shard file(s)"),
        });
    }

    let canon_dir = opts.work_dir.join("canonical");
    let mut bundles: Vec<PathBuf> = Vec::new();
    if let Ok(rd) = fs::read_dir(&canon_dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) == Some("afdc") {
                if !opts.sources_filter.is_empty() {
                    let src_ok = p
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .and_then(|st| st.rsplit_once('_'))
                        .is_some_and(|(sid, _)| opts.sources_filter.iter().any(|f| f == sid));
                    if !src_ok {
                        continue;
                    }
                }
                bundles.push(p);
            }
        }
    }
    bundles.sort();

    let cfg_fp = build_config_fingerprint(opts)?;
    let ckpt_pfx = format!("{}_{}_{}_", opts.camera.camera_id, opts.seed, cfg_fp);
    let teacher_dir = opts.work_dir.join("teachers");
    let mut all_entries: Vec<ShardManifestEntry> = Vec::new();
    let mut seen_stems: BTreeMap<String, bool> = BTreeMap::new();

    for (bi, bpath) in bundles.iter().enumerate() {
        let stem = bpath
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("bundle")
            .to_string();
        seen_stems.insert(stem.clone(), true);
        let tpath = teacher_dir.join(format!("{stem}.afdt"));
        let input_fp = bundle_input_fingerprint(bpath, &tpath)?;
        let ckpt_path = ckpt_dir.join(format!("{ckpt_pfx}{stem}.json"));
        if ckpt_path.is_file() {
            if let Ok(txt) = fs::read_to_string(&ckpt_path) {
                if let Ok(prev) = serde_json::from_str::<BuildCheckpoint>(&txt) {
                    if prev.input_fp == input_fp
                        && prev
                            .entries
                            .iter()
                            .all(|e| read_shard_header(&opts.work_dir.join(&e.rel_path)).is_ok())
                    {
                        all_entries.extend(prev.entries);
                        continue;
                    }
                }
            }
        }

        if let Err(e) = check_disk_headroom(&shards_dir, opts.min_free_pct, 0) {
            report.record_global_skip(SkipReason::DiskHeadroomLow, 1);
            report.push_event(SkipEvent {
                stage: "build".to_string(),
                source_id: stem,
                reason: SkipReason::DiskHeadroomLow,
                item: bpath.display().to_string(),
                detail: e.to_string(),
            });
            break;
        }

        let records = match read_canonical_bundle(bpath) {
            Ok(r) => r,
            Err(msg) => {
                report.record_global_skip(SkipReason::CorruptCanonicalBundle, 1);
                report.push_event(SkipEvent {
                    stage: "build".to_string(),
                    source_id: stem,
                    reason: SkipReason::CorruptCanonicalBundle,
                    item: bpath.display().to_string(),
                    detail: msg,
                });
                continue;
            }
        };

        let teacher_map: HashMap<String, TeacherEntry> = if tpath.is_file() {
            match read_teacher_overlay(&tpath)? {
                Ok(m) => m,
                Err(msg) => {
                    report.record_global_skip(SkipReason::CorruptTeacherOverlay, 1);
                    report.push_event(SkipEvent {
                        stage: "build".to_string(),
                        source_id: stem.clone(),
                        reason: SkipReason::CorruptTeacherOverlay,
                        item: tpath.display().to_string(),
                        detail: msg,
                    });
                    HashMap::new()
                }
            }
        } else {
            HashMap::new()
        };

        let outs: Vec<RecordOut> = records
            .par_iter()
            .map(|rec| {
                process_record(
                    rec,
                    teacher_map.get(&rec.header.sample_id),
                    opts,
                    &cal,
                    &geom,
                )
            })
            .collect();

        let mut miss_t = 0u64;
        let mut no_ph = 0u64;
        let mut tr_sc = Vec::new();
        let mut va_sc = Vec::new();
        let mut tr_sp = Vec::new();
        let mut va_sp = Vec::new();
        let mut tr_d2 = Vec::new();
        let mut va_d2 = Vec::new();
        let mut tr_d3 = Vec::new();
        let mut va_d3 = Vec::new();
        let mut tr_dp = Vec::new();
        let mut va_dp = Vec::new();

        for o in outs {
            if o.missing_teacher {
                miss_t += 1;
            }
            no_ph += o.no_phase_skips;
            match o.split {
                CorpusSplit::CorpusTrain => {
                    tr_sc.extend(o.scene);
                    tr_sp.extend(o.sp);
                    tr_d2.extend(o.dfd2);
                    tr_d3.extend(o.dfd3);
                    if let Some(d) = o.dp {
                        tr_dp.push(d);
                    }
                }
                CorpusSplit::CorpusVal => {
                    va_sc.extend(o.scene);
                    va_sp.extend(o.sp);
                    va_d2.extend(o.dfd2);
                    va_d3.extend(o.dfd3);
                    if let Some(d) = o.dp {
                        va_dp.push(d);
                    }
                }
            }
        }
        report.record_global_skip(SkipReason::MissingOptionalTeacher, miss_t);
        report.record_global_skip(SkipReason::CameraNoPhaseSensor, no_ph);

        let mut bundle_entries = Vec::new();
        for (split, sc, sp, d2, d3, dp) in [
            (
                CorpusSplit::CorpusTrain,
                &tr_sc,
                &tr_sp,
                &tr_d2,
                &tr_d3,
                &tr_dp,
            ),
            (
                CorpusSplit::CorpusVal,
                &va_sc,
                &va_sp,
                &va_d2,
                &va_d3,
                &va_dp,
            ),
        ] {
            if !sc.is_empty() {
                bundle_entries.push(write_scene_shard(opts, split, &stem, sc)?);
            }
            if !sp.is_empty() {
                bundle_entries.push(write_sp_shard(opts, split, &stem, sp)?);
            }
            if !d2.is_empty() {
                bundle_entries.push(write_dfd_shard(
                    opts,
                    split,
                    ShardKind::Defocus2,
                    2,
                    &stem,
                    d2,
                )?);
            }
            if !d3.is_empty() {
                bundle_entries.push(write_dfd_shard(
                    opts,
                    split,
                    ShardKind::Defocus3,
                    3,
                    &stem,
                    d3,
                )?);
            }
            if !dp.is_empty() {
                bundle_entries.push(write_dp_shard(opts, split, &stem, dp)?);
            }
        }
        write_json_atomic(
            &ckpt_path,
            &BuildCheckpoint {
                input_fp,
                entries: bundle_entries.clone(),
            },
        )?;
        all_entries.extend(bundle_entries);

        if opts.purge_canonical {
            let sz = fs::metadata(bpath).map_or(0, |m| m.len());
            if fs::remove_file(bpath).is_ok() {
                report.bytes_purged_total += sz;
            }
        }
        if (bi + 1) % 10 == 0 || bi + 1 == bundles.len() {
            let built: usize = all_entries.iter().map(|e| e.num_samples).sum();
            eprintln!(
                "[build] {}/{} bundles ({} tuples, {:.1}s)",
                bi + 1,
                bundles.len(),
                built,
                t0.elapsed().as_secs_f64()
            );
        }
    }

    // Also include previously finalized checkpoints (matching this exact config
    // fingerprint) whose canonical bundle was purged.
    if let Ok(rd) = fs::read_dir(&ckpt_dir) {
        for e in rd.flatten() {
            let p = e.path();
            let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let Some(rest) = fname
                .strip_prefix(&ckpt_pfx)
                .and_then(|s| s.strip_suffix(".json"))
            else {
                continue;
            };
            if seen_stems.contains_key(rest) {
                continue;
            }
            if let Ok(txt) = fs::read_to_string(&p) {
                if let Ok(prev) = serde_json::from_str::<BuildCheckpoint>(&txt) {
                    if prev
                        .entries
                        .iter()
                        .all(|x| opts.work_dir.join(&x.rel_path).is_file())
                    {
                        all_entries.extend(prev.entries);
                    }
                }
            }
        }
    }

    all_entries.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));

    let mut total_tuples = 0u64;
    let mut total_bytes = 0u64;
    let mut tuples_by_kind = BTreeMap::new();
    let mut tuples_by_split = BTreeMap::new();
    let mut tuples_by_source = BTreeMap::new();
    let mut tuples_by_spdx = BTreeMap::new();
    for e in &all_entries {
        let ns = e.num_samples as u64;
        total_tuples += ns;
        total_bytes += e.bytes;
        *tuples_by_kind
            .entry(e.kind.as_str().to_string())
            .or_insert(0) += ns;
        *tuples_by_split
            .entry(e.split.as_str().to_string())
            .or_insert(0) += ns;
        for (k, &v) in &e.source_counts {
            *tuples_by_source.entry(k.clone()).or_insert(0) += v;
        }
        for (k, &v) in &e.spdx_counts {
            *tuples_by_spdx.entry(k.clone()).or_insert(0) += v;
        }
    }

    if opts.purge_raw && total_tuples > 0 {
        let raw_dir = opts.work_dir.join("raw");
        let sz = dir_size_bytes(&raw_dir);
        if raw_dir.exists() && fs::remove_dir_all(&raw_dir).is_ok() {
            report.bytes_purged_total += sz;
        }
    }

    let (u_tot, u_tr, u_va) = count_index_images(&opts.work_dir.join("dedup_index.jsonl"));
    let manifest = CorpusManifest {
        schema: MANIFEST_SCHEMA.to_string(),
        camera_id: opts.camera.camera_id.clone(),
        lens_id: opts.camera.lens_mount.lens_id().to_string(),
        cfa_pattern: opts.camera.cfa_pattern,
        camera_profile: opts.camera.clone(),
        seed: opts.seed,
        fence_manifest_sha256: fence.manifest_sha256.clone(),
        fence_entry_count: fence.entry_count,
        valid_mask_legend: opts.shard_version.valid_mask_legend(),
        unique_images_total: u_tot,
        unique_images_train: u_tr,
        unique_images_val: u_va,
        total_tuples,
        total_bytes,
        tuples_by_kind: tuples_by_kind.clone(),
        tuples_by_split,
        tuples_by_source,
        tuples_by_spdx,
        shards: all_entries,
    };
    write_json_atomic(&opts.work_dir.join("corpus_manifest.json"), &manifest)?;

    report.camera_id = opts.camera.camera_id.clone();
    report.fence_manifest_sha256 = Some(fence.manifest_sha256);
    report.fence_entry_count = Some(fence.entry_count);
    report.total_tuples_built = tuples_by_kind;
    report.disk_stats = query_disk_stats(&opts.work_dir).ok();
    report.recompute_totals();
    report.mark_stage("build", t0.elapsed().as_secs_f64());
    report.save(&opts.work_dir.join("pipeline_report.json"))?;

    if opts.strict {
        let faults = report.strict_fault_count();
        if faults > 0 {
            return Err(DataError::StrictFailure {
                stage: "build",
                skipped: faults,
            });
        }
    }
    if total_tuples == 0 && !opts.allow_empty {
        return Err(DataError::EmptyOutput { stage: "build" });
    }
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_exposure() -> CalibratedExposure {
        let cal_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/sensor_noise_calibration.json");
        let cal = SensorNoiseCalibration::load(&cal_path).expect("load sensor noise calibration");
        let cam = CameraProfile::ricoh_gr4();
        let spec = cam.noise_ref_spec();
        cal.exposure_for_max_exp_s(&spec, -2.0, 2.8, ReadNoiseMode::OpticalBlack, 1.0 / 50.0)
    }

    fn dummy_step(stack_n: u16, gyro_x: f32, gyro_y: f32, sentinel: u16) -> StepObs {
        let mut scalar = [0.0f32; SCALAR_DIM];
        scalar[12] = gyro_x;
        scalar[13] = gyro_y;
        StepObs {
            left_sum: [u32::from(sentinel); STRIP_ROWS * STRIP_W],
            right_sum: [u32::from(sentinel.saturating_add(7)); STRIP_ROWS * STRIP_W],
            left_clip: [0u32; STRIP_ROWS * 4],
            right_clip: [0u32; STRIP_ROWS * 4],
            strip_meta: [0u16; 12],
            taps49: [0u16; PHASE_CORR_TAPS],
            zaf_valid_mask: 0,
            zones: [0u16; 9 * ZONE_DIM],
            cdaf: [0.0f32; CDAF_DIM],
            scalar,
            has_phase: true,
            best_defocus_um: 0.0,
            best_conf: 0.0,
            cmd_rel_pulse: 0.0,
            motor_dir_f: 1.0,
            timestamp_ms: 0.0,
            mode_id: 20.0,
            stack_n,
            true_opt_rel_pulse: 0.0,
            roi_luma: None,
            native_dfd: None,
            periodic_hint: false,
        }
    }

    #[test]
    fn phase_stack_cam_dx_matches_ring_reset_clamp_and_reuse_anchor() {
        let cam = CameraProfile::ricoh_gr4();
        assert!((cam.sr_residual_gain - 0.08).abs() < 1e-12);
        let f_over_pitch = (cam.focal_length_mm * 1e3) / cam.pixel_pitch_um.max(0.5);
        let px_per_rad = f_over_pitch * cam.sr_residual_gain;

        // Pan flush at t=3: gyros[0..=3] must not contribute to retained drift.
        let gyros = [
            [0.05, 0.0],
            [-0.04, 0.0],
            [0.03, 0.0],
            [0.35, 0.20], // flush frame
            [0.02, 0.09], // y-axis ignored for horizontal strip shift
            [-0.01, 0.0],
            [0.04, -0.02],
            [0.03, 0.01],
        ];
        let dt_ms = 20.0;
        let step_gain = 0.02 * px_per_rad;
        let fresh = compute_phase_stack_cam_dx(&gyros, 8, 3, dt_ms, px_per_rad, false);
        assert_eq!(fresh[0..=3], [0.0, 0.0, 0.0, 0.0]);
        assert!((fresh[4] - 0.02 * step_gain).abs() < 1e-12);
        assert!((fresh[5] - 0.01 * step_gain).abs() < 1e-12);
        assert!((fresh[6] - 0.05 * step_gain).abs() < 1e-12);
        assert!((fresh[7] - 0.08 * step_gain).abs() < 1e-12);

        // When slot 0 is reused, t=7 anchors at 0.0 and preserves every inter-slot delta.
        let reused = compute_phase_stack_cam_dx(&gyros, 8, 3, dt_ms, px_per_rad, true);
        assert_eq!(reused[0..3], [0.0, 0.0, 0.0]);
        assert_eq!(reused[7], 0.0);
        for t in 4..8 {
            let d_fresh = fresh[t] - fresh[t - 1];
            let d_reuse = reused[t] - reused[t - 1];
            assert!((d_fresh - d_reuse).abs() < 1e-12);
        }

        // dt_s caps at 0.25 s and cumulative drift clamps symmetrically to [-48, 48] px.
        let big_dt = [[0.01, 0.0]; PHASE_STACK_MAX_K];
        let d250 = compute_phase_stack_cam_dx(&big_dt, 4, 0, 250.0, 1000.0, false);
        let d900 = compute_phase_stack_cam_dx(&big_dt, 4, 0, 900.0, 1000.0, false);
        assert_eq!(d250, d900);
        assert!((d250[3] - 7.5).abs() < 1e-12);

        let sat_pos = [[0.10, 0.0]; PHASE_STACK_MAX_K];
        let sat_neg = [[-0.10, 0.0]; PHASE_STACK_MAX_K];
        let cp = compute_phase_stack_cam_dx(&sat_pos, 8, 0, 250.0, 5000.0, false);
        let cn = compute_phase_stack_cam_dx(&sat_neg, 8, 0, 250.0, 5000.0, false);
        assert_eq!(cp[7], 48.0);
        assert_eq!(cn[7], -48.0);
    }

    #[test]
    fn sample_phase_stack_v2_applies_per_slot_cam_dx_before_noise() {
        let cam = CameraProfile::ricoh_gr4();
        let f_over_pitch = (cam.focal_length_mm * 1e3) / cam.pixel_pitch_um.max(0.5);
        let pw = STRIP_W;
        let n_rows = 2usize;
        let slope = 0.006f32;
        let mut base = vec![0.0f32; n_rows * pw];
        for r in 0..n_rows {
            for x in 0..pw {
                base[r * pw + x] = 0.1 + slope * (x as f32);
            }
        }
        let nom = test_exposure();
        let mut noiseless = nom;
        noiseless.shot_a_norm = 0.0;
        noiseless.read_var_norm = 0.0;
        noiseless.white_headroom = 1.0;
        noiseless.underexposure = 1.0;

        let shift_px = 1.5;
        let frame_dt_ms = 20.0;
        let plane = STRIP_ROWS * STRIP_W;

        // 1) reuse_slot0=true: pick deterministic seed with k_valid == 8 and verify
        //    slot 0 is untouched while slots 1..8 shift by exact cam_dx (preserving L-R disparity).
        let cur_reuse = dummy_step(1, 0.06, -0.01, 22_222);
        let mut found_full = false;
        let mut found_flush = false;
        for seed in 1u64..128 {
            let mut rng_d = SimRng::from_seed(seed);
            let drifted = sample_phase_stack_v2(
                &PhaseStackReq {
                    cur: &cur_reuse,
                    base_l: &base,
                    base_r: &base,
                    pw,
                    n_rows,
                    shift_px,
                    throughput: 1.0,
                    clip_u16: ricoh_gr4::PHASE_ADC_CLIP_U16,
                    nom_exp: &nom,
                    true_exp: &noiseless,
                    ev: -2.0,
                    frame_dt_ms,
                    f_over_pitch_px: f_over_pitch,
                    sr_residual_gain: cam.sr_residual_gain,
                },
                &mut rng_d,
            );
            let mut rng_0 = SimRng::from_seed(seed);
            let tripod = sample_phase_stack_v2(
                &PhaseStackReq {
                    cur: &cur_reuse,
                    base_l: &base,
                    base_r: &base,
                    pw,
                    n_rows,
                    shift_px,
                    throughput: 1.0,
                    clip_u16: ricoh_gr4::PHASE_ADC_CLIP_U16,
                    nom_exp: &nom,
                    true_exp: &noiseless,
                    ev: -2.0,
                    frame_dt_ms,
                    f_over_pitch_px: f_over_pitch,
                    sr_residual_gain: 0.0,
                },
                &mut rng_0,
            );
            // Zero extra RNG draws; identical frame_meta gyros and summary.
            assert_eq!(
                rng_d.standard_normal().to_bits(),
                rng_0.standard_normal().to_bits()
            );
            assert_eq!(drifted.summary, tripod.summary);
            assert_eq!(drifted.frame_meta, tripod.frame_meta);

            let k_valid = drifted.summary[1] as usize;
            if k_valid == PHASE_STACK_MAX_K && !found_full {
                found_full = true;
                // Slot 0 keeps cur's exact sentinel photon draw.
                for x in 0..pw {
                    assert_eq!(drifted.left[x], 22_222);
                    assert_eq!(drifted.right[x], 22_229);
                }
                let mut gyros = [[0.0f64; 2]; PHASE_STACK_MAX_K];
                for slot in 0..PHASE_STACK_MAX_K {
                    let t = PHASE_STACK_MAX_K - 1 - slot;
                    let mo = slot * STACK_FRAME_META_DIM;
                    gyros[t] = [
                        f64::from(drifted.frame_meta[mo + 2]),
                        f64::from(drifted.frame_meta[mo + 3]),
                    ];
                }
                let exp_dx = compute_phase_stack_cam_dx(
                    &gyros,
                    PHASE_STACK_MAX_K,
                    0,
                    frame_dt_ms,
                    f_over_pitch * cam.sr_residual_gain,
                    true,
                );
                let mut any_shifted = false;
                let mut exp_l = vec![0.0f32; n_rows * pw];
                let mut exp_r = vec![0.0f32; n_rows * pw];
                for slot in 1..PHASE_STACK_MAX_K {
                    let t = PHASE_STACK_MAX_K - 1 - slot;
                    let dx = exp_dx[t];
                    shift_rows_1d_clamped(&base, &mut exp_l, pw, dx + 0.5 * shift_px);
                    shift_rows_1d_clamped(&base, &mut exp_r, pw, dx - 0.5 * shift_px);
                    let po = slot * plane;
                    for x in 20..90 {
                        let ql = drifted.left[po + x];
                        let qr = drifted.right[po + x];
                        let el = quantize_zaf_u16(exp_l[x]);
                        let er = quantize_zaf_u16(exp_r[x]);
                        // <= 1 LSB tolerance only for f32-rounded gyro stored in frame_meta.
                        assert!(ql.abs_diff(el) <= 1, "slot={slot} x={x} ql={ql} el={el}");
                        assert!(qr.abs_diff(er) <= 1, "slot={slot} x={x} qr={qr} er={er}");
                        // L-R disparity on linear ramp is unchanged by common-mode cam_dx.
                        let disp_d = i32::from(ql) - i32::from(qr);
                        let disp_0 =
                            i32::from(tripod.left[po + x]) - i32::from(tripod.right[po + x]);
                        assert!((disp_d - disp_0).abs() <= 1);
                        if ql != tripod.left[po + x] {
                            any_shifted = true;
                        }
                    }
                    // Tripod control keeps all drawn slots identical.
                    assert_eq!(&tripod.left[po..po + pw], &tripod.left[plane..plane + pw]);
                }
                assert!(any_shifted, "expected nonzero sub-threshold cam_dx shift");

                // 2) With real shot+read noise, same seed differs between drifted and tripod,
                //    and valid slots receive independent noise draws.
                let mut rn_d = SimRng::from_seed(seed);
                let noisy_d = sample_phase_stack_v2(
                    &PhaseStackReq {
                        cur: &cur_reuse,
                        base_l: &base,
                        base_r: &base,
                        pw,
                        n_rows,
                        shift_px,
                        throughput: PDAF_HALF_PUPIL_THROUGHPUT,
                        clip_u16: ricoh_gr4::PHASE_ADC_CLIP_U16,
                        nom_exp: &nom,
                        true_exp: &nom,
                        ev: -2.0,
                        frame_dt_ms,
                        f_over_pitch_px: f_over_pitch,
                        sr_residual_gain: cam.sr_residual_gain,
                    },
                    &mut rn_d,
                );
                let mut rn_0 = SimRng::from_seed(seed);
                let noisy_0 = sample_phase_stack_v2(
                    &PhaseStackReq {
                        cur: &cur_reuse,
                        base_l: &base,
                        base_r: &base,
                        pw,
                        n_rows,
                        shift_px,
                        throughput: PDAF_HALF_PUPIL_THROUGHPUT,
                        clip_u16: ricoh_gr4::PHASE_ADC_CLIP_U16,
                        nom_exp: &nom,
                        true_exp: &nom,
                        ev: -2.0,
                        frame_dt_ms,
                        f_over_pitch_px: f_over_pitch,
                        sr_residual_gain: 0.0,
                    },
                    &mut rn_0,
                );
                assert_ne!(
                    &noisy_d.left[plane..plane + pw],
                    &noisy_0.left[plane..plane + pw]
                );
                assert_ne!(
                    &noisy_d.left[plane..plane + pw],
                    &noisy_d.left[2 * plane..2 * plane + pw]
                );
            } else if (2..PHASE_STACK_MAX_K).contains(&k_valid) && !found_flush {
                found_flush = true;
                for slot in k_valid..PHASE_STACK_MAX_K {
                    let po = slot * plane;
                    assert!(drifted.left[po..po + plane].iter().all(|&v| v == 0));
                    assert!(drifted.right[po..po + plane].iter().all(|&v| v == 0));
                    assert_eq!(drifted.frame_meta[slot * STACK_FRAME_META_DIM], 0.0);
                }
            }
            if found_full && found_flush {
                break;
            }
        }
        assert!(
            found_full && found_flush,
            "expected both full and flushed seeds"
        );

        // 3) reuse_slot0=false (stack_n > 1): oldest retained slot has cam_dx == 0,
        //    matching tripod, while newest slot 0 accumulates drift.
        let cur_fresh = dummy_step(4, 0.0, 0.0, 11_111);
        let mut checked_fresh = false;
        for seed in 1u64..64 {
            let mut r1 = SimRng::from_seed(seed);
            let d = sample_phase_stack_v2(
                &PhaseStackReq {
                    cur: &cur_fresh,
                    base_l: &base,
                    base_r: &base,
                    pw,
                    n_rows,
                    shift_px,
                    throughput: 1.0,
                    clip_u16: ricoh_gr4::PHASE_ADC_CLIP_U16,
                    nom_exp: &nom,
                    true_exp: &noiseless,
                    ev: -2.0,
                    frame_dt_ms,
                    f_over_pitch_px: f_over_pitch,
                    sr_residual_gain: 1.0,
                },
                &mut r1,
            );
            let mut r0 = SimRng::from_seed(seed);
            let t0 = sample_phase_stack_v2(
                &PhaseStackReq {
                    cur: &cur_fresh,
                    base_l: &base,
                    base_r: &base,
                    pw,
                    n_rows,
                    shift_px,
                    throughput: 1.0,
                    clip_u16: ricoh_gr4::PHASE_ADC_CLIP_U16,
                    nom_exp: &nom,
                    true_exp: &noiseless,
                    ev: -2.0,
                    frame_dt_ms,
                    f_over_pitch_px: f_over_pitch,
                    sr_residual_gain: 0.0,
                },
                &mut r0,
            );
            let kv = d.summary[1] as usize;
            if kv == PHASE_STACK_MAX_K {
                let oldest = (kv - 1) * plane;
                assert_eq!(&d.left[oldest..oldest + pw], &t0.left[oldest..oldest + pw]);
                assert_ne!(&d.left[20..90], &t0.left[20..90]);
                checked_fresh = true;
                break;
            }
        }
        assert!(checked_fresh);
    }
}
