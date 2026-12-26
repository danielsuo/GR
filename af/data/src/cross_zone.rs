//! Strictly causal inner-PDAF split-pupil anchor renderer for phase-blind
//! outer-zone cross-zone relative-depth transfer (`cross_zone_rel`).
//!
//! For each requested outer focus ROI `(outer_nx, outer_ny)` strictly outside
//! the sensor's PDAF coverage rectangle `pdaf_box_norm = [x0, y0, x1, y1]`,
//! this module:
//! 1. Extracts an [`InnerPdafCrop`] containing **only** canonical pixels and
//!    depths whose pixel centers fall strictly inside `pdaf_box_norm`.
//!    [`render_inner_anchors`] accepts only `&InnerPdafCrop`, making outer-zone
//!    phase or ground-truth depth access structurally impossible.
//! 2. Selects [`NUM_INNER_ANCHORS`] (`4`) deterministic inner-PDAF anchor
//!    centers forming a local 2D plane basis (nearest boundary point, inward
//!    normal step, and `±` tangential steps along the PDAF boundary).
//! 3. Renders genuine 2D front-to-back depth-layered split-pupil L/R strips via
//!    unmodified `gr_sim_camera::LayeredScenePatch::render_pdaf_strips_with_gain`
//!    with domain-randomized `Gr4PlantTolerance` (`phase_gain_scale`,
//!    `cal_offset_pulses`, `read_noise_scale`), applies calibrated photon shot
//!    and optical-black read noise via `CalibratedExposure::sample_noisy_into` at
//!    `cam.phase_throughput`, and runs `gr_sim_camera::correlate_1d_rows`
//!    (`CorrelationMode::Zncc`, `max_lag = 20`).
//! 4. Writes a compact `AFDCZP01` sidecar with strictly separated `obs` and
//!    `gt` tensor blocks, leaving `AFDSHD01`/`AFDSHD02` shards untouched.

use crate::camera::CameraProfile;
use crate::canonical::{read_canonical_bundle, CanonicalRecord};
use crate::disk::{part_path, sha256_file};
use crate::error::{DataError, DataResult};
use crate::shard::FORBIDDEN_OBS_TOKENS;
use gr_sim_camera::gr4_plant::{Gr4PlantTolerance, PlantRealism};
use gr_sim_camera::{
    correlate_1d_rows, inpaint_invalid, split_pupil_k_pd_um_per_px, CorrelationMode,
    LayeredScenePatch, PatchGeometry, PdafZoneInput, ReadNoiseMode, SensorNoiseCalibration, SimRng,
};
use gr_sim_world::{
    apply_specular_boost, fnv1a_64, srgb_u8_to_linear, DEFAULT_SPECULAR_THRESHOLD_LINEAR,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub const CZ_REQ_MAGIC: &[u8; 8] = b"AFDCZR01";
pub const CZ_OUT_MAGIC: &[u8; 8] = b"AFDCZP01";
pub const CZ_SCHEMA: &str = "af_data_cross_zone_phase_v1";
pub const CZ_REQ_ROW_BYTES: usize = 32;
pub const NUM_INNER_ANCHORS: usize = 4;
pub const ANCHOR_OBS_COLS: usize = 12;
pub const ANCHOR_GT_COLS: usize = 2;
pub const OUTER_GT_COLS: usize = 3;
pub const ANCHOR_MARGIN_NORM: f64 = 0.025;
pub const ANCHOR_STEP_NORM: f64 = 0.10;
const MIN_VALID_DEPTH_FRAC: f64 = 0.25;
const CZ_ALIGN: usize = 64;

pub const ANCHOR_OBS_NAMES: [&str; ANCHOR_OBS_COLS] = [
    "anchor_nx",
    "anchor_ny",
    "valid",
    "phase_shift_um",
    "phase_sigma_um",
    "confidence",
    "pkr",
    "contrast_l",
    "contrast_r",
    "clipped_frac",
    "at_boundary",
    "best_zncc",
];

pub const ANCHOR_GT_NAMES: [&str; ANCHOR_GT_COLS] = ["inner_defocus_um", "inner_depth_valid"];
pub const OUTER_GT_NAMES: [&str; OUTER_GT_COLS] =
    ["outer_depth_m", "outer_defocus_um", "outer_depth_valid"];

/// Single 32-byte little-endian request row matching a rendered `scenenet` frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InnerPhaseRequest {
    pub sample_hash: u64,
    pub ev: f32,
    pub af_f: f32,
    pub fl_mm: f32,
    pub opt_rel_pulse: f32,
    pub outer_nx: f32,
    pub outer_ny: f32,
}

/// CLI/library options for [`run_inner_phase`].
#[derive(Debug, Clone)]
pub struct InnerPhaseOptions {
    pub work_dir: PathBuf,
    pub calibration_path: PathBuf,
    pub requests_path: PathBuf,
    pub out_path: PathBuf,
    pub camera: CameraProfile,
    pub pdaf_box_override: Option<[f64; 4]>,
    pub seed: u64,
    pub stack_n_dark: u8,
    pub domain_randomize: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InnerPhaseHeader {
    pub schema: String,
    pub camera_id: String,
    pub pdaf_box_norm: [f64; 4],
    pub seed: u64,
    pub stack_n_dark: u8,
    pub domain_randomize: bool,
    pub num_rows: usize,
    pub num_matched: usize,
    pub num_anchors: usize,
    pub obs_cols: usize,
    pub gt_cols: usize,
    pub outer_gt_cols: usize,
    pub data_offset: u64,
    pub obs_feature_names: Vec<String>,
    pub gt_feature_names: Vec<String>,
    pub outer_gt_feature_names: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct InnerPhaseSummary {
    pub num_rows: usize,
    pub num_matched: usize,
    pub num_valid_anchors: usize,
    pub out_bytes: u64,
    pub out_sha256: String,
}

/// Sub-rectangle of canonical `(luma, depth_m)` strictly inside `pdaf_box_norm`.
///
/// No pixel outside `[ix0, ix1) x [iy0, iy1)` is stored here.
#[derive(Debug, Clone)]
pub struct InnerPdafCrop {
    pub full_w: usize,
    pub full_h: usize,
    pub ix0: usize,
    pub iy0: usize,
    pub w: usize,
    pub h: usize,
    pub pdaf_box: [f64; 4],
    pub luma: Vec<f32>,
    pub depth_m: Vec<f32>,
}

/// Rendered causal `obs` and strictly separated `gt` for one outer-ROI request.
#[derive(Debug, Clone, Copy)]
pub struct InnerAnchorResult {
    pub obs: [[f32; ANCHOR_OBS_COLS]; NUM_INNER_ANCHORS],
    pub gt: [[f32; ANCHOR_GT_COLS]; NUM_INNER_ANCHORS],
}

/// Per-request rendering context passed to [`render_inner_anchors`].
pub struct AnchorRenderCtx<'a> {
    pub cam: &'a CameraProfile,
    pub cal: &'a SensorNoiseCalibration,
    pub req: InnerPhaseRequest,
    pub seed: u64,
    pub stack_n_dark: u8,
    pub domain_randomize: bool,
}

fn srgb_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0.0f32; 256];
        for (i, slot) in t.iter_mut().enumerate() {
            *slot = srgb_u8_to_linear(i as u8);
        }
        t
    })
}

#[inline]
fn finite_f32(v: f64) -> f32 {
    if v.is_finite() {
        v as f32
    } else {
        0.0
    }
}

fn reject_holdout_path(path: &Path) -> DataResult<()> {
    let lc = path.to_string_lossy().to_ascii_lowercase();
    if lc.contains("holdout") {
        return Err(DataError::LeakageFence {
            path: path.to_path_buf(),
            reason: "holdout paths are strictly forbidden in inner-phase".to_string(),
        });
    }
    Ok(())
}

pub fn validate_pdaf_box(b: [f64; 4], profile_id: &str) -> DataResult<()> {
    let [x0, y0, x1, y1] = b;
    let ok = b.iter().all(|v| v.is_finite())
        && 0.0 <= x0
        && x0 < x1
        && x1 <= 1.0
        && 0.0 <= y0
        && y0 < y1
        && y1 <= 1.0
        && (x1 - x0) >= 0.05
        && (y1 - y0) >= 0.05;
    if !ok {
        return Err(DataError::InvalidCamera {
            profile: profile_id.to_string(),
            reason: format!("invalid pdaf_box_norm {b:?}"),
        });
    }
    Ok(())
}

#[inline]
pub fn box_contains(b: [f64; 4], nx: f64, ny: f64) -> bool {
    nx >= b[0] && nx <= b[2] && ny >= b[1] && ny <= b[3]
}

/// Validates that none of [`ANCHOR_OBS_NAMES`] triggers [`FORBIDDEN_OBS_TOKENS`].
pub fn audit_anchor_obs_names() -> Result<(), String> {
    for name in ANCHOR_OBS_NAMES {
        let lc = name.to_ascii_lowercase();
        if lc == "tol" || lc == "defocus_pulses" || lc == "defocus_um" || lc == "coc_um" {
            return Err(format!("forbidden oracle anchor obs column `{name}`"));
        }
        for tok in FORBIDDEN_OBS_TOKENS {
            if lc.contains(tok) {
                return Err(format!(
                    "anchor obs column `{name}` contains forbidden token `{tok}`"
                ));
            }
        }
    }
    Ok(())
}

/// Selects 4 deterministic inner-PDAF anchor centers strictly inside `pdaf_box`
/// for an outer ROI `(outer_nx, outer_ny)` strictly outside `pdaf_box`.
///
/// Mirrors `af_sem1.select_inner_anchors` in Python:
/// - `A0`: closest point inside the inset PDAF box.
/// - `A1`: stepped inward along the normal from outer ROI toward `A0`.
/// - `A2`, `A3`: stepped `±ANCHOR_STEP_NORM` tangentially along the boundary.
pub fn select_inner_anchors(
    pdaf_box: [f64; 4],
    outer_nx: f64,
    outer_ny: f64,
) -> Result<[[f64; 2]; NUM_INNER_ANCHORS], String> {
    if !outer_nx.is_finite() || !outer_ny.is_finite() {
        return Err("non-finite outer ROI coordinate".to_string());
    }
    if box_contains(pdaf_box, outer_nx, outer_ny) {
        return Err(format!(
            "outer ROI ({outer_nx:.4}, {outer_ny:.4}) lies inside pdaf_box_norm {pdaf_box:?}"
        ));
    }
    let [x0, y0, x1, y1] = pdaf_box;
    let mx = ANCHOR_MARGIN_NORM.min(0.15 * (x1 - x0));
    let my = ANCHOR_MARGIN_NORM.min(0.15 * (y1 - y0));
    let (lx, hx) = (x0 + mx, x1 - mx);
    let (ly, hy) = (y0 + my, y1 - my);

    let a0x = outer_nx.clamp(lx, hx);
    let a0y = outer_ny.clamp(ly, hy);
    let dx = a0x - outer_nx;
    let dy = a0y - outer_ny;
    let norm = dx.hypot(dy).max(1e-9);
    let (ux, uy) = (dx / norm, dy / norm);
    let (tx, ty) = (-uy, ux);
    let step_n = ANCHOR_STEP_NORM.min(0.45 * (hx - lx).min(hy - ly).max(0.02));
    let step_t = ANCHOR_STEP_NORM;

    let clamp_in = |x: f64, y: f64| [x.clamp(lx, hx), y.clamp(ly, hy)];
    let a0 = [a0x, a0y];
    let a1 = clamp_in(a0x + ux * step_n, a0y + uy * step_n);
    let a2 = clamp_in(a0x - tx * step_t, a0y - ty * step_t);
    let a3 = clamp_in(a0x + tx * step_t, a0y + ty * step_t);
    Ok([a0, a1, a2, a3])
}

/// Extracts only pixels whose normalized center `((x + 0.5) / w, (y + 0.5) / h)`
/// lies strictly inside `pdaf_box`.
pub fn extract_inner_crop(
    luma: &[f32],
    depth_m: &[f32],
    full_w: usize,
    full_h: usize,
    pdaf_box: [f64; 4],
) -> Option<InnerPdafCrop> {
    if full_w == 0 || full_h == 0 || luma.len() != full_w * full_h || depth_m.len() != luma.len() {
        return None;
    }
    let [x0, y0, x1, y1] = pdaf_box;
    let fw = full_w as f64;
    let fh = full_h as f64;
    // Strict inequality: (x + 0.5) / fw > x0 and (x + 0.5) / fw < x1.
    let mut ix0 = (x0 * fw).floor().max(0.0) as usize;
    while ix0 < full_w && (ix0 as f64 + 0.5) / fw <= x0 {
        ix0 += 1;
    }
    let mut ix1 = (x1 * fw).ceil().min(fw) as usize;
    while ix1 > ix0 && ((ix1 - 1) as f64 + 0.5) / fw >= x1 {
        ix1 -= 1;
    }
    let mut iy0 = (y0 * fh).floor().max(0.0) as usize;
    while iy0 < full_h && (iy0 as f64 + 0.5) / fh <= y0 {
        iy0 += 1;
    }
    let mut iy1 = (y1 * fh).ceil().min(fh) as usize;
    while iy1 > iy0 && ((iy1 - 1) as f64 + 0.5) / fh >= y1 {
        iy1 -= 1;
    }
    let w = ix1.saturating_sub(ix0);
    let h = iy1.saturating_sub(iy0);
    if w < 8 || h < 8 {
        return None;
    }
    let mut out_l = Vec::with_capacity(w * h);
    let mut out_d = Vec::with_capacity(w * h);
    for y in iy0..iy1 {
        let row = y * full_w;
        out_l.extend_from_slice(&luma[row + ix0..row + ix1]);
        out_d.extend_from_slice(&depth_m[row + ix0..row + ix1]);
    }
    Some(InnerPdafCrop {
        full_w,
        full_h,
        ix0,
        iy0,
        w,
        h,
        pdaf_box,
        luma: out_l,
        depth_m: out_d,
    })
}

fn anchor_patch_geom() -> PatchGeometry {
    PatchGeometry {
        roi_w: 48,
        roi_h: 12,
        cdaf_pad: 4,
        pdaf_max_lag: 20,
        max_psf_radius_px: 20,
        pdaf_rows_per_tile: 1,
        base_sigma_px: 0.45,
        wavelength_um: 0.55,
        max_layers: 4,
        min_layer_span_um: 12.0,
    }
}

#[inline]
fn reflect_idx(i: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len as isize - 1);
    let mut m = i.rem_euclid(period);
    if m >= len as isize {
        m = period - m;
    }
    m as usize
}

fn median_f32(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return f32::NAN;
    }
    let mid = vals.len() / 2;
    vals.select_nth_unstable_by(mid, f32::total_cmp);
    vals[mid]
}

fn sample_tol(cam: &CameraProfile, seed: u64, dr: bool, rng: &mut SimRng) -> Gr4PlantTolerance {
    if !dr || rng.bernoulli(0.15) {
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

/// Renders noisy, aliased, causal split-pupil observations for the 4 inner-PDAF
/// anchors using **only** `crop` (zero outer-zone pixels or depths accessible).
pub fn render_inner_anchors(
    crop: &InnerPdafCrop,
    ctx: &AnchorRenderCtx<'_>,
) -> Result<InnerAnchorResult, String> {
    if !ctx.cam.has_phase_sensor() {
        return Err(format!(
            "camera `{}` has no phase sensor",
            ctx.cam.camera_id
        ));
    }
    let anchors = select_inner_anchors(
        crop.pdaf_box,
        f64::from(ctx.req.outer_nx),
        f64::from(ctx.req.outer_ny),
    )?;
    let ev = f64::from(ctx.req.ev);
    let af_f = f64::from(ctx.req.af_f).max(1.0);
    let fl_mm = f64::from(ctx.req.fl_mm).max(1.0);
    let opt_p = f64::from(ctx.req.opt_rel_pulse);
    let z_lens_um = opt_p * ctx.cam.um_per_pulse;

    let mut ref_spec = ctx.cam.noise_ref_spec();
    let optics = ctx.cam.optics_spec_at(fl_mm, af_f);
    ref_spec.optics = optics;
    let max_exp_s = if ev <= -2.0 { 1.0 / 15.0 } else { 1.0 / 60.0 };
    let nom_exp =
        ctx.cal
            .exposure_for_max_exp_s(&ref_spec, ev, af_f, ReadNoiseMode::OpticalBlack, max_exp_s);
    let row_seed = ctx.seed ^ ctx.req.sample_hash.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut rng = SimRng::from_seed(row_seed);
    let tol = sample_tol(
        ctx.cam,
        row_seed ^ 0x517c_c1b7_2722_0a95,
        ctx.domain_randomize,
        &mut rng,
    );
    let true_exp = nom_exp.with_read_noise_scale(tol.read_noise_scale);
    let k_pd = split_pupil_k_pd_um_per_px(&optics, af_f);
    let cal_off_um = tol.cal_offset_pulses * ctx.cam.um_per_pulse;
    let stack_k = if ev <= -2.0 {
        ctx.stack_n_dark.clamp(1, 8)
    } else {
        1
    };

    let geom = anchor_patch_geom();
    let cw = geom.canvas_w();
    let ch = geom.canvas_h();
    let px = geom.pad_x();
    let py = geom.pad_y();
    let pw = geom.pdaf_w();
    let half_lag = geom.pdaf_half_lag();
    let n_rows = geom.pdaf_total_rows();

    let mut patch_l = vec![0.0f32; cw * ch];
    let mut patch_d = vec![f32::NAN; cw * ch];
    let mut roi_depths = Vec::with_capacity(geom.roi_w * geom.roi_h);
    let mut nl = Vec::new();
    let mut nr = Vec::new();
    let mut acc_l = Vec::new();
    let mut acc_r = Vec::new();

    let mut obs = [[0.0f32; ANCHOR_OBS_COLS]; NUM_INNER_ANCHORS];
    let mut gt = [[0.0f32; ANCHOR_GT_COLS]; NUM_INNER_ANCHORS];

    for (mi, &[ax, ay]) in anchors.iter().enumerate() {
        obs[mi][0] = ax as f32;
        obs[mi][1] = ay as f32;
        // Anchor center mapped into local InnerPdafCrop coordinates.
        let cx_local = (ax * crop.full_w as f64 - 0.5).round() as isize - crop.ix0 as isize;
        let cy_local = (ay * crop.full_h as f64 - 0.5).round() as isize - crop.iy0 as isize;
        let x_start_l = cx_local - (cw as isize) / 2;
        let y_start_l = cy_local - (ch as isize) / 2;

        roi_depths.clear();
        for yy in 0..ch {
            let sy = reflect_idx(y_start_l + yy as isize, crop.h);
            let srow = sy * crop.w;
            let drow = yy * cw;
            let in_ry = yy >= py && yy < py + geom.roi_h;
            for xx in 0..cw {
                let sx = reflect_idx(x_start_l + xx as isize, crop.w);
                let lv = crop.luma[srow + sx];
                let dv = crop.depth_m[srow + sx];
                patch_l[drow + xx] = if lv.is_finite() && lv > 0.0 { lv } else { 0.0 };
                let d_ok = dv.is_finite() && dv > 0.02 && dv < 1000.0;
                patch_d[drow + xx] = if d_ok { dv } else { f32::NAN };
                if in_ry && xx >= px && xx < px + geom.roi_w && d_ok {
                    roi_depths.push(dv);
                }
            }
        }
        let valid_frac = roi_depths.len() as f64 / (geom.roi_w * geom.roi_h) as f64;
        if valid_frac < MIN_VALID_DEPTH_FRAC {
            continue;
        }
        let med_d = f64::from(median_f32(&mut roi_depths));
        let inner_true_p = ctx.cam.depth_m_to_rel_pulse_at(med_d, fl_mm);
        let inner_true_def_um = (inner_true_p - opt_p) * ctx.cam.um_per_pulse;
        gt[mi][0] = finite_f32(inner_true_def_um);
        gt[mi][1] = 1.0;

        inpaint_invalid(&mut patch_d, cw, ch, true, med_d as f32);
        let patch = LayeredScenePatch::from_rgbd(&patch_l, &patch_d, geom, optics);
        let (pl, pr) = patch.render_pdaf_strips_with_gain(z_lens_um, af_f, tol.phase_gain_scale);

        nl.resize(pl.len(), 0.0);
        nr.resize(pr.len(), 0.0);
        acc_l.clear();
        acc_l.resize(pl.len(), 0.0);
        acc_r.clear();
        acc_r.resize(pr.len(), 0.0);
        let inv_k = 1.0 / f32::from(stack_k);
        for _ in 0..stack_k {
            true_exp.sample_noisy_into(&pl, &mut nl, ctx.cam.phase_throughput, 1, &mut rng);
            true_exp.sample_noisy_into(&pr, &mut nr, ctx.cam.phase_throughput, 1, &mut rng);
            for i in 0..pl.len() {
                acc_l[i] += nl[i] * inv_k;
                acc_r[i] += nr[i] * inv_k;
            }
        }

        let x0 = half_lag;
        let x1 = half_lag + geom.roi_w;
        let mut l_ptrs = Vec::with_capacity(n_rows);
        let mut r_ptrs = Vec::with_capacity(n_rows);
        let mut sum_u = 0.0f64;
        let mut cnt_u = 0usize;
        for ri in 0..n_rows {
            let off = ri * pw;
            let lr = &acc_l[off..off + pw];
            let rr = &acc_r[off..off + pw];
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
            (sum_u / cnt_u as f64).max(0.0)
        } else {
            0.5
        };
        let var_pd = nom_exp
            .pixel_var_norm(mu_pd, stack_k)
            .max(nom_exp.read_var_norm / f64::from(stack_k) * 0.25);
        let cr = correlate_1d_rows(&PdafZoneInput {
            left_rows: &l_ptrs,
            right_rows: &r_ptrs,
            x_start: x0,
            x_end: x1,
            max_lag: geom.pdaf_max_lag,
            pixel_var_est: var_pd,
            k_pd_um_per_px: k_pd,
            mode: CorrelationMode::Zncc,
        });
        let shift_um = cr.disparity_px * k_pd + cal_off_um;
        let sig_um = (cr.sigma_disp_px * k_pd).clamp(1.0, 2_000.0);
        // Causal validity gate: excludes completely flat/zero-SNR or clipped dropouts.
        let is_valid = cr.confidence.is_finite()
            && shift_um.is_finite()
            && cr.confidence >= 0.02
            && cr.clipped_fraction < 0.95;
        obs[mi] = [
            ax as f32,
            ay as f32,
            if is_valid { 1.0 } else { 0.0 },
            if is_valid { finite_f32(shift_um) } else { 0.0 },
            if is_valid {
                finite_f32(sig_um)
            } else {
                2_000.0
            },
            finite_f32(cr.confidence),
            finite_f32(cr.pkr),
            finite_f32(cr.contrast_l),
            finite_f32(cr.contrast_r),
            finite_f32(cr.clipped_fraction),
            if cr.at_boundary { 1.0 } else { 0.0 },
            finite_f32(cr.best_zncc),
        ];
    }
    Ok(InnerAnchorResult { obs, gt })
}

fn canonical_linear_luma(rec: &CanonicalRecord) -> Vec<f32> {
    let n = (rec.header.w as usize) * (rec.header.h as usize);
    if rec.header.is_native_raw {
        if let Some(lin) = &rec.linear_rgb {
            let mut luma = Vec::with_capacity(n);
            for i in 0..n {
                let y = 0.2126 * lin[i * 3] + 0.7152 * lin[i * 3 + 1] + 0.0722 * lin[i * 3 + 2];
                luma.push(if y.is_finite() && y > 0.0 { y } else { 0.0 });
            }
            return luma;
        }
    }
    let lut = srgb_lut();
    let mut luma = Vec::with_capacity(n);
    for i in 0..n {
        let raw = [
            lut[usize::from(rec.srgb8[i * 3])],
            lut[usize::from(rec.srgb8[i * 3 + 1])],
            lut[usize::from(rec.srgb8[i * 3 + 2])],
        ];
        let (_, y) = apply_specular_boost(raw, DEFAULT_SPECULAR_THRESHOLD_LINEAR as f32, 3.0);
        luma.push(y);
    }
    luma
}

fn sample_outer_gt(
    depth_m: &[f32],
    w: usize,
    h: usize,
    cam: &CameraProfile,
    req: &InnerPhaseRequest,
) -> [f32; OUTER_GT_COLS] {
    let cx = ((f64::from(req.outer_nx) * w as f64).floor() as isize).clamp(0, w as isize - 1);
    let cy = ((f64::from(req.outer_ny) * h as f64).floor() as isize).clamp(0, h as isize - 1);
    let rx = (w / 96).max(1) as isize;
    let ry = (h / 64).max(1) as isize;
    let mut vals = Vec::with_capacity(((2 * rx + 1) * (2 * ry + 1)) as usize);
    for yy in (cy - ry).max(0)..=(cy + ry).min(h as isize - 1) {
        for xx in (cx - rx).max(0)..=(cx + rx).min(w as isize - 1) {
            let d = depth_m[yy as usize * w + xx as usize];
            if d.is_finite() && d > 0.02 && d < 1000.0 {
                vals.push(d);
            }
        }
    }
    if vals.is_empty() {
        return [0.0, 0.0, 0.0];
    }
    let med_d = f64::from(median_f32(&mut vals));
    let fl_mm = f64::from(req.fl_mm).max(1.0);
    let subj_p = cam.depth_m_to_rel_pulse_at(med_d, fl_mm);
    let def_um = (subj_p - f64::from(req.opt_rel_pulse)) * cam.um_per_pulse;
    [finite_f32(med_d), finite_f32(def_um), 1.0]
}

/// Reads an `AFDCZR01` request file (`[magic:8][count:u64][rows: count * 32]`).
pub fn read_requests(path: &Path) -> DataResult<Vec<InnerPhaseRequest>> {
    reject_holdout_path(path)?;
    let raw = fs::read(path).map_err(|e| DataError::io(path, e))?;
    if raw.len() < 16 || &raw[..8] != CZ_REQ_MAGIC {
        return Err(DataError::ShardFormat {
            path: path.to_path_buf(),
            reason: "invalid AFDCZR01 magic or truncated header".to_string(),
        });
    }
    let mut cbuf = [0u8; 8];
    cbuf.copy_from_slice(&raw[8..16]);
    let count = u64::from_le_bytes(cbuf) as usize;
    let expected = 16usize.saturating_add(count.saturating_mul(CZ_REQ_ROW_BYTES));
    if raw.len() != expected {
        return Err(DataError::ShardFormat {
            path: path.to_path_buf(),
            reason: format!(
                "expected {expected} bytes for {count} rows, got {}",
                raw.len()
            ),
        });
    }
    let f32_at = |s: &[u8], o: usize| -> f32 {
        let mut b = [0u8; 4];
        b.copy_from_slice(&s[o..o + 4]);
        f32::from_le_bytes(b)
    };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let s = &raw[16 + i * CZ_REQ_ROW_BYTES..16 + (i + 1) * CZ_REQ_ROW_BYTES];
        let mut hb = [0u8; 8];
        hb.copy_from_slice(&s[0..8]);
        out.push(InnerPhaseRequest {
            sample_hash: u64::from_le_bytes(hb),
            ev: f32_at(s, 8),
            af_f: f32_at(s, 12),
            fl_mm: f32_at(s, 16),
            opt_rel_pulse: f32_at(s, 20),
            outer_nx: f32_at(s, 24),
            outer_ny: f32_at(s, 28),
        });
    }
    Ok(out)
}

/// Streams `canonical/*.afdc` bundles in `opts.work_dir`, renders causal
/// inner-PDAF split-pupil anchor observations for every matching request, and
/// atomically writes an `AFDCZP01` sidecar to `opts.out_path`.
pub fn run_inner_phase(opts: &InnerPhaseOptions) -> DataResult<InnerPhaseSummary> {
    reject_holdout_path(&opts.work_dir)?;
    reject_holdout_path(&opts.requests_path)?;
    reject_holdout_path(&opts.out_path)?;
    audit_anchor_obs_names().map_err(DataError::VerificationFailed)?;
    if !opts.camera.has_phase_sensor() {
        return Err(DataError::InvalidCamera {
            profile: opts.camera.camera_id.clone(),
            reason: "inner-phase requires a camera with a phase sensor".to_string(),
        });
    }
    let pdaf_box = opts.pdaf_box_override.unwrap_or(opts.camera.pdaf_box_norm);
    validate_pdaf_box(pdaf_box, &opts.camera.camera_id)?;
    let cal = SensorNoiseCalibration::load(&opts.calibration_path).map_err(|e| {
        DataError::Calibration {
            path: opts.calibration_path.clone(),
            reason: e.to_string(),
        }
    })?;
    let reqs = read_requests(&opts.requests_path)?;
    for (i, r) in reqs.iter().enumerate() {
        select_inner_anchors(pdaf_box, f64::from(r.outer_nx), f64::from(r.outer_ny)).map_err(
            |e| DataError::InvalidConfig {
                path: opts.requests_path.clone(),
                reason: format!("request row {i}: {e}"),
            },
        )?;
    }

    let mut by_hash: HashMap<u64, Vec<usize>> = HashMap::with_capacity(reqs.len());
    for (i, r) in reqs.iter().enumerate() {
        by_hash.entry(r.sample_hash).or_default().push(i);
    }

    let canon_dir = opts.work_dir.join("canonical");
    let mut bundles: Vec<PathBuf> = fs::read_dir(&canon_dir)
        .map_err(|e| DataError::io(&canon_dir, e))?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("afdc"))
        .collect();
    bundles.sort();

    let n = reqs.len();
    let mut obs_all = vec![[[0.0f32; ANCHOR_OBS_COLS]; NUM_INNER_ANCHORS]; n];
    let mut gt_all = vec![[[0.0f32; ANCHOR_GT_COLS]; NUM_INNER_ANCHORS]; n];
    let mut ogt_all = vec![[0.0f32; OUTER_GT_COLS]; n];
    let mut matched = vec![false; n];

    // Process one bundle at a time (records in parallel) to keep peak RSS < 1 GiB.
    for bp in &bundles {
        let recs = read_canonical_bundle(bp).map_err(|reason| DataError::ShardFormat {
            path: bp.clone(),
            reason,
        })?;
        let hits: Vec<(usize, InnerAnchorResult, [f32; OUTER_GT_COLS])> = recs
            .par_iter()
            .filter_map(|rec| {
                let sh = fnv1a_64(&rec.header.sample_id);
                let idxs = by_hash.get(&sh)?;
                let depth = rec.depth_m.as_deref()?;
                let w = rec.header.w as usize;
                let h = rec.header.h as usize;
                let luma = canonical_linear_luma(rec);
                let crop = extract_inner_crop(&luma, depth, w, h, pdaf_box)?;
                let mut local = Vec::with_capacity(idxs.len());
                for &ri in idxs {
                    let req = reqs[ri];
                    let ctx = AnchorRenderCtx {
                        cam: &opts.camera,
                        cal: &cal,
                        req,
                        seed: opts.seed,
                        stack_n_dark: opts.stack_n_dark,
                        domain_randomize: opts.domain_randomize,
                    };
                    if let Ok(res) = render_inner_anchors(&crop, &ctx) {
                        let ogt = sample_outer_gt(depth, w, h, &opts.camera, &req);
                        local.push((ri, res, ogt));
                    }
                }
                Some(local)
            })
            .flatten()
            .collect();
        for (ri, res, ogt) in hits {
            obs_all[ri] = res.obs;
            gt_all[ri] = res.gt;
            ogt_all[ri] = ogt;
            matched[ri] = true;
        }
    }

    let num_matched = matched.iter().filter(|&&m| m).count();
    let num_valid_anchors = obs_all
        .iter()
        .flat_map(|row| row.iter())
        .filter(|a| a[2] > 0.5)
        .count();

    let mut hdr = InnerPhaseHeader {
        schema: CZ_SCHEMA.to_string(),
        camera_id: opts.camera.camera_id.clone(),
        pdaf_box_norm: pdaf_box,
        seed: opts.seed,
        stack_n_dark: opts.stack_n_dark.clamp(1, 8),
        domain_randomize: opts.domain_randomize,
        num_rows: n,
        num_matched,
        num_anchors: NUM_INNER_ANCHORS,
        obs_cols: ANCHOR_OBS_COLS,
        gt_cols: ANCHOR_GT_COLS,
        outer_gt_cols: OUTER_GT_COLS,
        data_offset: 0,
        obs_feature_names: ANCHOR_OBS_NAMES.iter().map(|s| (*s).to_string()).collect(),
        gt_feature_names: ANCHOR_GT_NAMES.iter().map(|s| (*s).to_string()).collect(),
        outer_gt_feature_names: OUTER_GT_NAMES.iter().map(|s| (*s).to_string()).collect(),
    };
    let mut hj = serde_json::to_vec(&hdr).map_err(|e| DataError::json("AFDCZP01 header", e))?;
    loop {
        let off = (16 + hj.len()).div_ceil(CZ_ALIGN) * CZ_ALIGN;
        if hdr.data_offset == off as u64 {
            break;
        }
        hdr.data_offset = off as u64;
        hj = serde_json::to_vec(&hdr).map_err(|e| DataError::json("AFDCZP01 header", e))?;
    }

    if let Some(parent) = opts.out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| DataError::io(parent, e))?;
    }
    let tmp = part_path(&opts.out_path);
    {
        let f = File::create(&tmp).map_err(|e| DataError::io(&tmp, e))?;
        let mut bw = BufWriter::with_capacity(1 << 20, f);
        bw.write_all(CZ_OUT_MAGIC)
            .map_err(|e| DataError::io(&tmp, e))?;
        bw.write_all(&(hj.len() as u64).to_le_bytes())
            .map_err(|e| DataError::io(&tmp, e))?;
        bw.write_all(&hj).map_err(|e| DataError::io(&tmp, e))?;
        let pad = hdr.data_offset as usize - (16 + hj.len());
        if pad > 0 {
            bw.write_all(&vec![0u8; pad])
                .map_err(|e| DataError::io(&tmp, e))?;
        }
        for r in &reqs {
            bw.write_all(&r.sample_hash.to_le_bytes())
                .map_err(|e| DataError::io(&tmp, e))?;
        }
        for r in &reqs {
            bw.write_all(&r.outer_nx.to_le_bytes())
                .map_err(|e| DataError::io(&tmp, e))?;
            bw.write_all(&r.outer_ny.to_le_bytes())
                .map_err(|e| DataError::io(&tmp, e))?;
        }
        for row in &obs_all {
            for a in row {
                for &v in a {
                    bw.write_all(&v.to_le_bytes())
                        .map_err(|e| DataError::io(&tmp, e))?;
                }
            }
        }
        for row in &gt_all {
            for a in row {
                for &v in a {
                    bw.write_all(&v.to_le_bytes())
                        .map_err(|e| DataError::io(&tmp, e))?;
                }
            }
        }
        for row in &ogt_all {
            for &v in row {
                bw.write_all(&v.to_le_bytes())
                    .map_err(|e| DataError::io(&tmp, e))?;
            }
        }
        bw.flush().map_err(|e| DataError::io(&tmp, e))?;
    }
    fs::rename(&tmp, &opts.out_path).map_err(|e| DataError::io(&opts.out_path, e))?;
    let (out_sha256, out_bytes) = sha256_file(&opts.out_path)?;
    Ok(InnerPhaseSummary {
        num_rows: n,
        num_matched,
        num_valid_anchors,
        out_bytes,
        out_sha256,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load_cal() -> SensorNoiseCalibration {
        let cal_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/sensor_noise_calibration.json");
        SensorNoiseCalibration::load(&cal_path).expect("load sensor noise calibration")
    }

    fn textured_scene(w: usize, h: usize, depth_val: f32) -> (Vec<f32>, Vec<f32>) {
        let mut luma = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let xf = x as f32;
                let yf = y as f32;
                // Aperiodic multi-frequency vertical texture for crisp ZNCC peak.
                let v = 0.45
                    + 0.18 * (xf * 0.23 + yf * 0.05).sin()
                    + 0.14 * (xf * 0.61 - 0.7).cos()
                    + 0.10 * (xf * 1.13 + 1.2).sin();
                luma[y * w + x] = v.clamp(0.05, 0.90);
            }
        }
        (luma, vec![depth_val; w * h])
    }

    #[test]
    fn anchor_selection_strictly_inside_and_rejects_inner_roi() {
        audit_anchor_obs_names().expect("obs names free of oracle tokens");
        let cam = CameraProfile::ricoh_gr4();
        let b = cam.pdaf_box_norm;
        assert!(select_inner_anchors(b, 0.5, 0.5).is_err());
        assert!(select_inner_anchors(b, b[0], 0.5).is_err());
        for (ox, oy) in [
            (0.5, 0.05),
            (0.5, 0.95),
            (0.02, 0.5),
            (0.98, 0.5),
            (0.02, 0.04),
            (0.98, 0.96),
        ] {
            let ancs = select_inner_anchors(b, ox, oy).expect("valid outer ROI");
            for [ax, ay] in ancs {
                assert!(ax > b[0] && ax < b[2], "ax={ax} not strictly in {b:?}");
                assert!(ay > b[1] && ay < b[3], "ay={ay} not strictly in {b:?}");
            }
        }
    }

    #[test]
    fn outer_zone_perturbation_is_bit_identical_and_sign_matches_defocus() {
        let cam = CameraProfile::ricoh_gr4();
        let cal = load_cal();
        let b = cam.pdaf_box_norm;
        let (w, h) = (320, 216);
        let (l1, d1) = textured_scene(w, h, 1.0);
        let mut l2 = l1.clone();
        let mut d2 = d1.clone();
        // Adversarially corrupt every single pixel outside pdaf_box_norm.
        let mut corrupted = 0usize;
        for y in 0..h {
            let ny = (y as f64 + 0.5) / h as f64;
            for x in 0..w {
                let nx = (x as f64 + 0.5) / w as f64;
                if !(nx > b[0] && nx < b[2] && ny > b[1] && ny < b[3]) {
                    l2[y * w + x] = if (x + y) % 2 == 0 { 99.0 } else { 0.0 };
                    d2[y * w + x] = 0.08;
                    corrupted += 1;
                }
            }
        }
        assert!(corrupted > (w * h) / 4);

        let c1 = extract_inner_crop(&l1, &d1, w, h, b).expect("crop 1");
        let c2 = extract_inner_crop(&l2, &d2, w, h, b).expect("crop 2");
        let subj_p = cam.depth_m_to_rel_pulse(1.0);
        let req_pos = InnerPhaseRequest {
            sample_hash: 0x1234_5678_9abc_def0,
            ev: 12.0,
            af_f: 2.8,
            fl_mm: 18.3,
            opt_rel_pulse: (subj_p - 16.0) as f32, // +117 um defocus
            outer_nx: 0.5,
            outer_ny: 0.05,
        };
        let ctx_pos = AnchorRenderCtx {
            cam: &cam,
            cal: &cal,
            req: req_pos,
            seed: 20_261_225,
            stack_n_dark: 1,
            domain_randomize: false,
        };
        let r1 = render_inner_anchors(&c1, &ctx_pos).expect("render 1");
        let r2 = render_inner_anchors(&c2, &ctx_pos).expect("render 2");
        for m in 0..NUM_INNER_ANCHORS {
            for k in 0..ANCHOR_OBS_COLS {
                assert_eq!(r1.obs[m][k].to_bits(), r2.obs[m][k].to_bits());
            }
            assert_eq!(r1.obs[m][2], 1.0);
            let err = (r1.obs[m][3] - r1.gt[m][0]).abs();
            assert!(
                err < 25.0,
                "anchor {m} bright +defocus mismatch: obs={} gt={}",
                r1.obs[m][3],
                r1.gt[m][0]
            );
        }

        // Negative defocus flips sign; CDAF-only camera is rejected.
        let mut req_neg = req_pos;
        req_neg.opt_rel_pulse = (subj_p + 16.0) as f32;
        let rn = render_inner_anchors(
            &c1,
            &AnchorRenderCtx {
                req: req_neg,
                ..ctx_pos
            },
        )
        .expect("render neg");
        assert!(
            rn.obs[0][3] < -70.0,
            "expected negative shift, got {}",
            rn.obs[0][3]
        );

        // Deep dark EV=-4 substantially degrades SNR/confidence or increases sigma vs EV=12.
        let mut req_dark = req_pos;
        req_dark.ev = -4.0;
        let rd = render_inner_anchors(
            &c1,
            &AnchorRenderCtx {
                req: req_dark,
                ..ctx_pos
            },
        )
        .expect("render dark");
        assert!(
            rd.obs[0][4] > r1.obs[0][4] || rd.obs[0][5] < r1.obs[0][5] || rd.obs[0][2] == 0.0,
            "expected EV=-4 degradation: bright={:?} dark={:?}",
            r1.obs[0],
            rd.obs[0]
        );

        let cdaf = CameraProfile::ref_compact_cdaf();
        assert!(render_inner_anchors(
            &c1,
            &AnchorRenderCtx {
                cam: &cdaf,
                ..ctx_pos
            }
        )
        .is_err());

        // Holdout path is refused fail-closed without reading disk.
        assert!(matches!(
            read_requests(Path::new("/nonexistent/holdout_reqs.czr")),
            Err(DataError::LeakageFence { .. })
        ));

        // Periodic grating produces low PKR (aliasing ambiguity) vs aperiodic texture.
        let mut lp = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                lp[y * w + x] = 0.45 + 0.30 * (x as f32 * std::f32::consts::TAU / 6.0).sin();
            }
        }
        let cp = extract_inner_crop(&lp, &d1, w, h, b).expect("periodic crop");
        let rp = render_inner_anchors(&cp, &ctx_pos).expect("render periodic");
        assert!(
            rp.obs[0][6] < r1.obs[0][6] || rp.obs[0][5] < r1.obs[0][5],
            "expected periodic aliasing to lower pkr/conf: periodic={:?} aperiodic={:?}",
            rp.obs[0],
            r1.obs[0]
        );
    }
}
