//! Physically grounded 2D depth-layered forward-optics renderer for real RGB-D patches.
//!
//! Models a native-sensor-pitch focal-plane ROI patch across `f/2.8..f/16`:
//! - **Circular pillbox defocus PSF** (exact flat-top bokeh discs, NOT Gaussian blur) for CDAF
//!   and final captured-image MTF50 evaluation.
//! - **1D horizontal left/right split-pupil half-disc PSFs** whose centroid separation is the
//!   exact semicircle distance `d = 8r / (3π) = (4 / (3π)) * (Δz' / N)` and whose sign flips
//!   across focus (`Δz' = z_layer - z_lens`).
//! - **Front-to-back Porter-Duff alpha occlusion** over depth layers quantized in image-plane
//!   extension `z_ext_um`, so sharp foregrounds never bleed background and defocused foreground
//!   silhouettes semi-transparently reveal sharp background behind them.
//! - **In-focus lens + Airy diffraction Gaussian** (`σ_0 = hypot(base_sigma_px, 0.42 λ N / p)`).
//!
//! Performance: small radii (`r <= 4 px`) use exact equal-area polar-quadrature bilinear-splatted
//! half-disc kernels (sub-`0.005 px` centroid accuracy down to `r = 0.05 px`); larger radii use
//! `O(R)` branchless `f64` horizontal row-prefix-sum scanlines (no `O(R^2)` loop and no
//! catastrophic cancellation on HDR speculars). [`CachedPatchRenderer`] caches deterministic
//! *noiseless* frames per integer optical pulse; shot + read noise is always drawn fresh per
//! exposure.

use gr_fw::OpticsSpec;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, PI};
use std::sync::{Arc, Mutex};

/// Radius threshold (px) switching from exact polar-quadrature 2D kernel to `O(R)` prefix-sum
/// scanline integration.
const SMALL_KERNEL_MAX_R: f64 = 4.0;
/// Half-width of the separable in-focus lens + diffraction Gaussian kernel (supports `f/16`).
const GAUSS_PAD: usize = 3;
/// Minimum/maximum supported aperture f-number on Ricoh GR III/IIIx/IV lenses.
pub const MIN_APERTURE_F: f64 = 2.8;
pub const MAX_APERTURE_F: f64 = 16.0;

/// Exact geometric split-pupil defocus-to-disparity conversion factor `K_pd = (3π / 4) * N * p`
/// in micrometers of image-plane defocus per pixel of L/R half-disc centroid disparity.
#[inline]
pub fn split_pupil_k_pd_um_per_px(optics: &OpticsSpec, aperture_f: f64) -> f64 {
    let n = aperture_f.clamp(MIN_APERTURE_F, MAX_APERTURE_F);
    0.75 * PI * n * optics.pixel_pitch_um
}

/// Geometry and optical-rendering parameters for a padded 2D AF ROI patch.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PatchGeometry {
    /// Active AF ROI width in native sensor pixels (must be `>= 12`, multiple of 3 preferred).
    pub roi_w: usize,
    /// Active AF ROI height in native sensor pixels (must be `>= 12`).
    pub roi_h: usize,
    /// Extra border around the ROI rendered for the low-band CDAF filter (`>= 4`).
    pub cdaf_pad: usize,
    /// Maximum 1D PDAF integer disparity search lag `±max_lag` in pixels.
    pub pdaf_max_lag: usize,
    /// Maximum circular pillbox PSF radius in pixels.
    pub max_psf_radius_px: usize,
    /// Number of sparse horizontal PDAF rows sampled per vertical tile (3 tiles total).
    pub pdaf_rows_per_tile: usize,
    /// Residual in-focus lens + pixel-aperture Gaussian sigma in pixels.
    pub base_sigma_px: f64,
    /// Reference wavelength in micrometers for Airy diffraction (`0.55 µm`, green).
    pub wavelength_um: f64,
    /// Maximum quantized depth layers per single-image RGB-D plane.
    pub max_layers: usize,
    /// Minimum image-plane extension span (`µm`) before splitting into multiple depth layers.
    pub min_layer_span_um: f64,
}

impl Default for PatchGeometry {
    fn default() -> Self {
        Self {
            roi_w: 96,
            roi_h: 64,
            cdaf_pad: 4,
            pdaf_max_lag: 20,
            max_psf_radius_px: 28,
            pdaf_rows_per_tile: 3,
            base_sigma_px: 0.45,
            wavelength_um: 0.55,
            max_layers: 8,
            min_layer_span_um: 10.0,
        }
    }
}

impl PatchGeometry {
    /// Horizontal margin needed for symmetric 1D PDAF correlation (`±ceil(max_lag / 2)`).
    #[inline]
    pub const fn pdaf_half_lag(&self) -> usize {
        self.pdaf_max_lag.div_ceil(2)
    }

    #[inline]
    pub const fn out_pad_x(&self) -> usize {
        let h = self.pdaf_half_lag();
        if self.cdaf_pad > h {
            self.cdaf_pad
        } else {
            h
        }
    }

    #[inline]
    pub const fn out_pad_y(&self) -> usize {
        self.cdaf_pad
    }

    /// Total horizontal canvas padding on each side of the active ROI.
    #[inline]
    pub const fn pad_x(&self) -> usize {
        self.out_pad_x() + GAUSS_PAD + self.max_psf_radius_px + 2
    }

    /// Total vertical canvas padding on each side of the active ROI.
    #[inline]
    pub const fn pad_y(&self) -> usize {
        self.out_pad_y() + GAUSS_PAD + self.max_psf_radius_px + 2
    }

    #[inline]
    pub const fn canvas_w(&self) -> usize {
        self.roi_w + 2 * self.pad_x()
    }

    #[inline]
    pub const fn canvas_h(&self) -> usize {
        self.roi_h + 2 * self.pad_y()
    }

    /// Width of the rendered full-aperture CDAF buffer (`roi_w + 2 * cdaf_pad`).
    #[inline]
    pub const fn full_w(&self) -> usize {
        self.roi_w + 2 * self.cdaf_pad
    }

    /// Height of the rendered full-aperture CDAF buffer (`roi_h + 2 * cdaf_pad`).
    #[inline]
    pub const fn full_h(&self) -> usize {
        self.roi_h + 2 * self.cdaf_pad
    }

    /// Width of each rendered horizontal PDAF strip (`roi_w + 2 * pdaf_half_lag`).
    #[inline]
    pub const fn pdaf_w(&self) -> usize {
        self.roi_w + 2 * self.pdaf_half_lag()
    }

    /// Total number of sparse PDAF rows across the 3 vertical tiles.
    #[inline]
    pub const fn pdaf_total_rows(&self) -> usize {
        3 * self.pdaf_rows_per_tile
    }

    /// ROI-relative `y` coordinates of the sparse horizontal PDAF rows (grouped by tile row 0..3).
    pub fn pdaf_roi_rows(&self) -> Vec<usize> {
        let rpt = self.pdaf_rows_per_tile.max(1);
        let mut rows = Vec::with_capacity(3 * rpt);
        for ty in 0..3 {
            let y0 = (ty * self.roi_h) / 3;
            let y1 = ((ty + 1) * self.roi_h) / 3;
            let th = (y1 - y0).max(1);
            for k in 0..rpt {
                let y = y0 + ((2 * k + 1) * th) / (2 * rpt);
                rows.push(y.min(self.roi_h - 1));
            }
        }
        rows
    }

    /// In-focus Gaussian sigma (px) combining residual lens/pixel blur and Airy diffraction.
    #[inline]
    pub fn system_sigma_px(&self, optics: &OpticsSpec, aperture_f: f64) -> f64 {
        let n = aperture_f.clamp(MIN_APERTURE_F, MAX_APERTURE_F);
        let sigma_diff_px = 0.42 * self.wavelength_um * n / optics.pixel_pitch_um;
        self.base_sigma_px.hypot(sigma_diff_px)
    }

    /// Clamped circular pillbox defocus radius (px) for axial defocus `dz_um`.
    #[inline]
    pub fn blur_radius_px(&self, optics: &OpticsSpec, aperture_f: f64, dz_um: f64) -> f64 {
        let n = aperture_f.clamp(MIN_APERTURE_F, MAX_APERTURE_F);
        let r = 0.5 * dz_um.abs() / (n * optics.pixel_pitch_um);
        r.min(self.max_psf_radius_px as f64)
    }
}

/// One quantized depth layer with premultiplied linear radiance, alpha, and `f64` horizontal
/// row prefix sums for `O(R)` exact circular/half-disc convolution.
#[derive(Debug, Clone)]
struct DepthLayer {
    z_ext_um: f64,
    is_opaque: bool,
    premul: Vec<f32>,
    alpha: Vec<f32>,
    pref_premul: Vec<f64>,
    pref_alpha: Vec<f64>,
}

fn build_row_prefix(src: &[f32], w: usize, h: usize) -> Vec<f64> {
    let stride = w + 1;
    let mut pref = vec![0.0f64; stride * h];
    for y in 0..h {
        let srow = &src[y * w..(y + 1) * w];
        let prow = &mut pref[y * stride..(y + 1) * stride];
        let mut acc = 0.0f64;
        for (i, &v) in srow.iter().enumerate() {
            acc += f64::from(v);
            prow[i + 1] = acc;
        }
    }
    pref
}

impl DepthLayer {
    fn new(z_ext_um: f64, premul: Vec<f32>, alpha: Vec<f32>, w: usize, h: usize) -> Self {
        let is_opaque = alpha.iter().all(|&a| a >= 1.0 - 1e-6);
        let pref_premul = build_row_prefix(&premul, w, h);
        let pref_alpha = if is_opaque {
            Vec::new()
        } else {
            build_row_prefix(&alpha, w, h)
        };
        Self {
            z_ext_um,
            is_opaque,
            premul,
            alpha,
            pref_premul,
            pref_alpha,
        }
    }
}

/// Fills invalid (`!is_finite()` or `<= 0` when `positive_only`) pixels in-place using a fast
/// two-pass Manhattan chamfer nearest-valid propagation.
pub fn inpaint_invalid(buf: &mut [f32], w: usize, h: usize, positive_only: bool, fallback: f32) {
    const INF: u32 = 1 << 28;
    let mut dist = vec![INF; w * h];
    let mut any_valid = false;
    for (i, &v) in buf.iter().enumerate() {
        let ok = v.is_finite() && (!positive_only || v > 0.0);
        if ok {
            dist[i] = 0;
            any_valid = true;
        }
    }
    if !any_valid {
        buf.fill(fallback);
        return;
    }
    if dist.iter().all(|&d| d == 0) {
        return;
    }
    // Forward pass (top-left -> bottom-right).
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if x > 0 && dist[i - 1] + 1 < dist[i] {
                dist[i] = dist[i - 1] + 1;
                buf[i] = buf[i - 1];
            }
            if y > 0 && dist[i - w] + 1 < dist[i] {
                dist[i] = dist[i - w] + 1;
                buf[i] = buf[i - w];
            }
        }
    }
    // Backward pass (bottom-right -> top-left).
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let i = y * w + x;
            if x + 1 < w && dist[i + 1] + 1 < dist[i] {
                dist[i] = dist[i + 1] + 1;
                buf[i] = buf[i + 1];
            }
            if y + 1 < h && dist[i + w] + 1 < dist[i] {
                dist[i] = dist[i + w] + 1;
                buf[i] = buf[i + w];
            }
        }
    }
}

/// Quantizes a (possibly masked) `(luma, depth_m)` canvas into front-to-back [`DepthLayer`]s.
/// When `inpaint_deepest` is true, the farthest layer is dilated behind nearer pixels so it is
/// fully opaque and prevents dark disocclusion holes under defocused foreground edges.
fn quantize_layers(
    luma: &[f32],
    depth_m: &[f32],
    mask: Option<&[bool]>,
    geom: &PatchGeometry,
    optics: &OpticsSpec,
    max_layers: usize,
    inpaint_deepest: bool,
) -> Vec<DepthLayer> {
    let w = geom.canvas_w();
    let h = geom.canvas_h();
    let n = w * h;
    debug_assert_eq!(luma.len(), n);
    debug_assert_eq!(depth_m.len(), n);

    let mut clean_depth = depth_m.to_vec();
    inpaint_invalid(&mut clean_depth, w, h, true, 2.0);

    let mut z_ext = vec![0.0f64; n];
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    let mut active_cnt = 0usize;
    let mut z_sum = 0.0f64;
    for i in 0..n {
        let active = mask.is_none_or(|m| m[i]);
        if !active {
            continue;
        }
        let z = optics.extension_um(f64::from(clean_depth[i]));
        z_ext[i] = z;
        z_min = z_min.min(z);
        z_max = z_max.max(z);
        z_sum += z;
        active_cnt += 1;
    }
    if active_cnt == 0 {
        return Vec::new();
    }

    let span = z_max - z_min;
    let k_max = max_layers.max(1);
    let n_bins = if span <= geom.min_layer_span_um || k_max == 1 {
        1
    } else {
        ((span / geom.min_layer_span_um).ceil() as usize).clamp(2, k_max)
    };

    if n_bins == 1 {
        let mut premul = vec![0.0f32; n];
        let mut alpha = vec![0.0f32; n];
        for i in 0..n {
            if mask.is_none_or(|m| m[i]) {
                premul[i] = luma[i].max(0.0);
                alpha[i] = 1.0;
            }
        }
        if inpaint_deepest && mask.is_some() {
            for i in 0..n {
                if alpha[i] == 0.0 {
                    premul[i] = f32::NAN;
                }
            }
            inpaint_invalid(&mut premul, w, h, false, 0.0);
            alpha.fill(1.0);
        }
        return vec![DepthLayer::new(
            z_sum / (active_cnt as f64),
            premul,
            alpha,
            w,
            h,
        )];
    }

    // 1D histogram-accelerated Lloyd (k-means) binning in image-plane extension `z_ext_um`.
    // Unlike naive uniform binning, a few stray far/near pixels in the padded bokeh margin
    // cannot stretch an empty gap and smear a narrow foreground object across a 100+ um bin.
    const NB: usize = 64;
    let inv_h = (NB as f64) / span;
    let mut h_cnt = [0u32; NB];
    let mut h_sum = [0.0f64; NB];
    for i in 0..n {
        if mask.is_none_or(|m| m[i]) {
            let hb = (((z_ext[i] - z_min) * inv_h).floor() as usize).min(NB - 1);
            h_cnt[hb] += 1;
            h_sum[hb] += z_ext[i];
        }
    }
    let mut h_mean = [0.0f64; NB];
    let mut h_pop = 0usize;
    for hb in 0..NB {
        if h_cnt[hb] > 0 {
            h_mean[hb] = h_sum[hb] / f64::from(h_cnt[hb]);
            h_pop += 1;
        }
    }
    let k = n_bins.min(h_pop).max(1);
    // Seed centers at equal-population quantiles (plus extremes so distant outliers isolate).
    let mut centers = Vec::with_capacity(k);
    if k == 1 {
        centers.push(z_sum / (active_cnt as f64));
    } else {
        let first_pop = (0..NB).find(|&b| h_cnt[b] > 0).unwrap_or(0);
        let last_pop = (0..NB).rev().find(|&b| h_cnt[b] > 0).unwrap_or(NB - 1);
        centers.push(h_mean[first_pop]);
        if k > 2 {
            let inner = k - 2;
            for q in 0..inner {
                let target = ((active_cnt as f64) * ((q as f64) + 0.5) / (inner as f64)) as u64;
                let mut cum = 0u64;
                let mut pick = first_pop;
                for (hb, &c) in h_cnt.iter().enumerate() {
                    cum += u64::from(c);
                    if cum > target && c > 0 {
                        pick = hb;
                        break;
                    }
                }
                centers.push(h_mean[pick]);
            }
        }
        centers.push(h_mean[last_pop]);
        centers.sort_by(f64::total_cmp);
        centers.dedup_by(|a, b| (*a - *b).abs() < 0.5 * geom.min_layer_span_um);
    }
    for _ in 0..6 {
        let m = centers.len();
        let mut c_sum = vec![0.0f64; m];
        let mut c_cnt = vec![0u64; m];
        for hb in 0..NB {
            if h_cnt[hb] == 0 {
                continue;
            }
            let z = h_mean[hb];
            let mut best = 0usize;
            let mut best_d = (z - centers[0]).abs();
            for (ci, &ctr) in centers.iter().enumerate().skip(1) {
                let d = (z - ctr).abs();
                if d < best_d {
                    best_d = d;
                    best = ci;
                }
            }
            c_sum[best] += h_sum[hb];
            c_cnt[best] += u64::from(h_cnt[hb]);
        }
        let mut next = Vec::with_capacity(m);
        for ci in 0..m {
            if c_cnt[ci] > 0 {
                next.push(c_sum[ci] / (c_cnt[ci] as f64));
            }
        }
        next.sort_by(f64::total_cmp);
        next.dedup_by(|a, b| (*a - *b).abs() < 0.5 * geom.min_layer_span_um);
        if next.is_empty() {
            break;
        }
        centers = next;
    }

    let n_bins = centers.len();
    let mut bin_idx = vec![usize::MAX; n];
    let mut bin_sum = vec![0.0f64; n_bins];
    let mut bin_cnt = vec![0usize; n_bins];
    for i in 0..n {
        if mask.is_none_or(|m| m[i]) {
            let z = z_ext[i];
            let mut b = 0usize;
            let mut best_d = (z - centers[0]).abs();
            for (ci, &ctr) in centers.iter().enumerate().skip(1) {
                let d = (z - ctr).abs();
                if d < best_d {
                    best_d = d;
                    b = ci;
                }
            }
            bin_idx[i] = b;
            bin_sum[b] += z;
            bin_cnt[b] += 1;
        }
    }

    let deepest_bin = (0..n_bins).find(|&b| bin_cnt[b] > 0);
    let mut layers = Vec::with_capacity(n_bins);
    // Front-to-back: largest `z_ext_um` (nearest) first.
    for b in (0..n_bins).rev() {
        if bin_cnt[b] == 0 {
            continue;
        }
        let is_deepest = inpaint_deepest && Some(b) == deepest_bin;
        let mut premul = vec![if is_deepest { f32::NAN } else { 0.0 }; n];
        let mut alpha = vec![0.0f32; n];
        for i in 0..n {
            if bin_idx[i] == b {
                premul[i] = luma[i].max(0.0);
                alpha[i] = 1.0;
            }
        }
        if is_deepest {
            inpaint_invalid(&mut premul, w, h, false, 0.0);
            alpha.fill(1.0);
        }
        layers.push(DepthLayer::new(
            bin_sum[b] / (bin_cnt[b] as f64),
            premul,
            alpha,
            w,
            h,
        ));
    }
    layers
}

/// Inputs for composing a real foreground RGB-D occluder in front of a complete, unmasked real
/// background RGB-D canvas (exact physical disocclusion behind defocused foreground edges).
pub struct OccludedPatchInput<'a> {
    pub fg_luma: &'a [f32],
    pub fg_depth_m: &'a [f32],
    pub fg_mask: &'a [bool],
    pub bg_luma: &'a [f32],
    pub bg_depth_m: &'a [f32],
}

/// Precomputed front-to-back depth-layered 2D scene patch ready for fast defocus rendering.
#[derive(Debug, Clone)]
pub struct LayeredScenePatch {
    geom: PatchGeometry,
    optics: OpticsSpec,
    layers: Vec<DepthLayer>,
    pdaf_rows: Vec<usize>,
}

/// Exact small-radius right half-disc kernel (`dx in 0..=rad`, `dy in -rad..=rad`), sum = `1.0`.
struct SmallHalfDisc {
    rad: usize,
    stride: usize,
    weights: Vec<f32>,
}

impl SmallHalfDisc {
    fn build(r: f64) -> Self {
        let rad = (r.ceil() as usize) + 1;
        let stride = rad + 1;
        let rows = 2 * rad + 1;
        let mut w = vec![0.0f64; rows * stride];
        const NR: usize = 16;
        const NTH: usize = 24;
        let inv_n = 1.0 / ((NR * NTH) as f64);
        for ir in 0..NR {
            let rho = r * (((ir as f64) + 0.5) / (NR as f64)).sqrt();
            for it in 0..NTH {
                let th = -FRAC_PI_2 + PI * (((it as f64) + 0.5) / (NTH as f64));
                let u = (rho * th.cos()).max(0.0);
                let v = rho * th.sin();
                let ix = u.floor() as usize;
                let fx = u - (ix as f64);
                let vy = v + (rad as f64);
                let iy = vy.floor() as usize;
                let fy = vy - (iy as f64);
                w[iy * stride + ix] += (1.0 - fx) * (1.0 - fy) * inv_n;
                w[iy * stride + ix + 1] += fx * (1.0 - fy) * inv_n;
                w[(iy + 1) * stride + ix] += (1.0 - fx) * fy * inv_n;
                w[(iy + 1) * stride + ix + 1] += fx * fy * inv_n;
            }
        }
        Self {
            rad,
            stride,
            weights: w.into_iter().map(|v| v as f32).collect(),
        }
    }
}

/// One precomputed scanline of a circular pillbox / split-pupil half-disc for `O(R)` prefix sums.
#[derive(Clone, Copy)]
struct Scanline {
    dy: isize,
    wy: f64,
    lo_i: isize,
    lo_f: f64,
    hi_i: isize,
    hi_f: f64,
}

struct ScanlineDisc {
    lines: Vec<Scanline>,
    inv_half_area: f64,
    inv_full_area: f64,
}

impl ScanlineDisc {
    fn build(r: f64) -> Self {
        let rad = (r + 0.5).ceil() as isize;
        let mut lines = Vec::with_capacity((2 * rad + 1) as usize);
        let mut half_area = 0.0f64;
        const SUB_Y: usize = 8;
        for dy in -rad..=rad {
            let v0 = ((dy as f64) - 0.5).max(-r);
            let v1 = ((dy as f64) + 0.5).min(r);
            let wy = v1 - v0;
            if wy <= 1e-9 {
                continue;
            }
            let mut hw_sum = 0.0f64;
            for s in 0..SUB_Y {
                let v = v0 + wy * (((s as f64) + 0.5) / (SUB_Y as f64));
                hw_sum += (r * r - v * v).max(0.0).sqrt();
            }
            let hw = hw_sum / (SUB_Y as f64);
            if hw <= 1e-9 {
                continue;
            }
            let lo = 0.5 - hw;
            let hi = 0.5 + hw;
            let lo_fl = lo.floor();
            let hi_fl = hi.floor();
            lines.push(Scanline {
                dy,
                wy,
                lo_i: lo_fl as isize,
                lo_f: lo - lo_fl,
                hi_i: hi_fl as isize,
                hi_f: hi - hi_fl,
            });
            half_area += wy * hw;
        }
        let inv_half_area = 1.0 / half_area.max(1e-12);
        Self {
            lines,
            inv_half_area,
            inv_full_area: 0.5 * inv_half_area,
        }
    }
}

enum PsfKernel {
    Identity,
    Small(SmallHalfDisc),
    Scan(ScanlineDisc),
}

impl PsfKernel {
    fn for_radius(r: f64) -> Self {
        if r < 1e-4 {
            Self::Identity
        } else if r <= SMALL_KERNEL_MAX_R {
            Self::Small(SmallHalfDisc::build(r))
        } else {
            Self::Scan(ScanlineDisc::build(r))
        }
    }
}

/// Evaluates the full circular pillbox convolution of one horizontal output row
/// `canvas[cy, x0..x0+out.len()]`.
fn convolve_row_full(
    src: &[f32],
    pref: &[f64],
    cw: usize,
    cy: usize,
    x0: usize,
    psf: &PsfKernel,
    out: &mut [f32],
) {
    match psf {
        PsfKernel::Identity => {
            let start = cy * cw + x0;
            out.copy_from_slice(&src[start..start + out.len()]);
        }
        PsfKernel::Small(k) => {
            out.fill(0.0);
            let rad = k.rad as isize;
            for dy in -rad..=rad {
                let sy = (cy as isize + dy) as usize;
                let srow = &src[sy * cw..(sy + 1) * cw];
                let krow = &k.weights[(dy + rad) as usize * k.stride..][..k.stride];
                let w0 = krow[0];
                if w0 != 0.0 {
                    for (i, o) in out.iter_mut().enumerate() {
                        *o += w0 * srow[x0 + i];
                    }
                }
                for (dx, &wk) in krow.iter().enumerate().skip(1) {
                    if wk == 0.0 {
                        continue;
                    }
                    let hw = 0.5 * wk;
                    for (i, o) in out.iter_mut().enumerate() {
                        let cx = x0 + i;
                        *o += hw * (srow[cx + dx] + srow[cx - dx]);
                    }
                }
            }
        }
        PsfKernel::Scan(sc) => {
            let pstride = cw + 1;
            out.fill(0.0);
            let inv = sc.inv_full_area;
            for ln in &sc.lines {
                let sy = (cy as isize + ln.dy) as usize;
                let prow = &pref[sy * pstride..(sy + 1) * pstride];
                let scale = ln.wy * inv;
                let lo_base = (x0 as isize + ln.lo_i) as usize;
                let hi_base = (x0 as isize + ln.hi_i) as usize;
                let lo_f = ln.lo_f;
                let hi_f = ln.hi_f;
                for (i, o) in out.iter_mut().enumerate() {
                    let li = lo_base + i;
                    let hi = hi_base + i;
                    let p_lo = prow[li] + lo_f * (prow[li + 1] - prow[li]);
                    let p_hi = prow[hi] + hi_f * (prow[hi + 1] - prow[hi]);
                    *o += ((p_hi - p_lo) * scale) as f32;
                }
            }
        }
    }
}

struct RowSource<'a> {
    src: &'a [f32],
    pref: &'a [f64],
    cw: usize,
    cy: usize,
    x0: usize,
}

/// Evaluates the `(pos, neg)` split-pupil half-disc convolutions of one horizontal output row:
/// `out_pos` gathers `I[x + u]` (`u >= 0`), `out_neg` gathers `I[x - u]` (`u >= 0`).
fn convolve_row_split(
    rs: RowSource<'_>,
    psf: &PsfKernel,
    out_pos: &mut [f32],
    out_neg: &mut [f32],
) {
    let RowSource {
        src,
        pref,
        cw,
        cy,
        x0,
    } = rs;
    match psf {
        PsfKernel::Identity => {
            let start = cy * cw + x0;
            let slice = &src[start..start + out_pos.len()];
            out_pos.copy_from_slice(slice);
            out_neg.copy_from_slice(slice);
        }
        PsfKernel::Small(k) => {
            out_pos.fill(0.0);
            out_neg.fill(0.0);
            let rad = k.rad as isize;
            for dy in -rad..=rad {
                let sy = (cy as isize + dy) as usize;
                let srow = &src[sy * cw..(sy + 1) * cw];
                let krow = &k.weights[(dy + rad) as usize * k.stride..][..k.stride];
                let w0 = krow[0];
                if w0 != 0.0 {
                    for i in 0..out_pos.len() {
                        let v = w0 * srow[x0 + i];
                        out_pos[i] += v;
                        out_neg[i] += v;
                    }
                }
                for (dx, &wk) in krow.iter().enumerate().skip(1) {
                    if wk == 0.0 {
                        continue;
                    }
                    for i in 0..out_pos.len() {
                        let cx = x0 + i;
                        out_pos[i] += wk * srow[cx + dx];
                        out_neg[i] += wk * srow[cx - dx];
                    }
                }
            }
        }
        PsfKernel::Scan(sc) => {
            let pstride = cw + 1;
            out_pos.fill(0.0);
            out_neg.fill(0.0);
            let inv = sc.inv_half_area;
            for ln in &sc.lines {
                let sy = (cy as isize + ln.dy) as usize;
                let prow = &pref[sy * pstride..(sy + 1) * pstride];
                let scale = ln.wy * inv;
                let lo_base = (x0 as isize + ln.lo_i) as usize;
                let hi_base = (x0 as isize + ln.hi_i) as usize;
                let lo_f = ln.lo_f;
                let hi_f = ln.hi_f;
                for i in 0..out_pos.len() {
                    let li = lo_base + i;
                    let mi = x0 + i;
                    let hi = hi_base + i;
                    let p_lo = prow[li] + lo_f * (prow[li + 1] - prow[li]);
                    let p_mid = 0.5 * (prow[mi] + prow[mi + 1]);
                    let p_hi = prow[hi] + hi_f * (prow[hi + 1] - prow[hi]);
                    out_pos[i] += ((p_hi - p_mid) * scale) as f32;
                    out_neg[i] += ((p_mid - p_lo) * scale) as f32;
                }
            }
        }
    }
}

fn gaussian_taps_7(sigma: f64) -> [f32; 2 * GAUSS_PAD + 1] {
    if sigma < 0.05 {
        return [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    }
    let mut raw = [0.0f64; 2 * GAUSS_PAD + 1];
    let mut sum = 0.0;
    let inv = -0.5 / (sigma * sigma);
    for (i, slot) in raw.iter_mut().enumerate() {
        let d = (i as isize - GAUSS_PAD as isize) as f64;
        let v = (inv * d * d).exp();
        *slot = v;
        sum += v;
    }
    let mut out = [0.0f32; 2 * GAUSS_PAD + 1];
    for (o, &v) in out.iter_mut().zip(raw.iter()) {
        *o = (v / sum) as f32;
    }
    out
}

#[inline]
fn apply_gauss_1d_row(src: &[f32], taps: &[f32; 7], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len() + 2 * GAUSS_PAD);
    for (i, o) in dst.iter_mut().enumerate() {
        *o = taps[0] * (src[i] + src[i + 6])
            + taps[1] * (src[i + 1] + src[i + 5])
            + taps[2] * (src[i + 2] + src[i + 4])
            + taps[3] * src[i + 3];
    }
}

fn apply_gauss_2d(src: &[f32], out_w: usize, out_h: usize, taps: &[f32; 7]) -> Vec<f32> {
    let in_w = out_w + 2 * GAUSS_PAD;
    let in_h = out_h + 2 * GAUSS_PAD;
    let mut tmp = vec![0.0f32; out_w * in_h];
    for y in 0..in_h {
        apply_gauss_1d_row(
            &src[y * in_w..(y + 1) * in_w],
            taps,
            &mut tmp[y * out_w..(y + 1) * out_w],
        );
    }
    let mut dst = vec![0.0f32; out_w * out_h];
    for y in 0..out_h {
        let drow = &mut dst[y * out_w..(y + 1) * out_w];
        let r0 = &tmp[y * out_w..];
        let r1 = &tmp[(y + 1) * out_w..];
        let r2 = &tmp[(y + 2) * out_w..];
        let r3 = &tmp[(y + 3) * out_w..];
        let r4 = &tmp[(y + 4) * out_w..];
        let r5 = &tmp[(y + 5) * out_w..];
        let r6 = &tmp[(y + 6) * out_w..];
        for x in 0..out_w {
            drow[x] = taps[0] * (r0[x] + r6[x])
                + taps[1] * (r1[x] + r5[x])
                + taps[2] * (r2[x] + r4[x])
                + taps[3] * r3[x];
        }
    }
    dst
}

/// Deterministic noiseless rendered linear-radiance frame at one `(z_lens_um, aperture_f)`.
#[derive(Debug, Clone)]
pub struct NoiselessFrame {
    /// Full-aperture linear radiance of size `geom.full_w() * geom.full_h()`.
    pub full: Vec<f32>,
    /// Optional left-pupil sparse PDAF strips of size `geom.pdaf_total_rows() * geom.pdaf_w()`.
    pub pdaf_left: Option<Vec<f32>>,
    /// Optional right-pupil sparse PDAF strips of size `geom.pdaf_total_rows() * geom.pdaf_w()`.
    pub pdaf_right: Option<Vec<f32>>,
}

/// Full 2D `(full, left, right)` linear-radiance images over the active `roi_w * roi_h` window.
#[derive(Debug, Clone)]
pub struct RenderedPupils2d {
    pub width: usize,
    pub height: usize,
    pub full: Vec<f32>,
    pub left: Vec<f32>,
    pub right: Vec<f32>,
}

impl LayeredScenePatch {
    /// Builds a front-to-back depth-layered patch from a single padded `(luma, depth_m)` canvas.
    pub fn from_rgbd(
        luma: &[f32],
        depth_m: &[f32],
        geom: PatchGeometry,
        optics: OpticsSpec,
    ) -> Self {
        let layers = quantize_layers(luma, depth_m, None, &geom, &optics, geom.max_layers, true);
        let pdaf_rows = geom.pdaf_roi_rows();
        Self {
            geom,
            optics,
            layers,
            pdaf_rows,
        }
    }

    /// Builds a front-to-back depth-layered patch placing a masked foreground RGB-D occluder in
    /// front of a complete, unmasked background RGB-D canvas for exact disocclusion at edges.
    pub fn from_occluded_fg_bg(
        input: OccludedPatchInput<'_>,
        geom: PatchGeometry,
        optics: OpticsSpec,
    ) -> Self {
        let fg_cap = (geom.max_layers / 2).max(2);
        let bg_cap = (geom.max_layers - fg_cap).max(2);
        let mut layers = quantize_layers(
            input.fg_luma,
            input.fg_depth_m,
            Some(input.fg_mask),
            &geom,
            &optics,
            fg_cap,
            false,
        );
        let bg_layers = quantize_layers(
            input.bg_luma,
            input.bg_depth_m,
            None,
            &geom,
            &optics,
            bg_cap,
            true,
        );
        layers.extend(bg_layers);
        let pdaf_rows = geom.pdaf_roi_rows();
        Self {
            geom,
            optics,
            layers,
            pdaf_rows,
        }
    }

    #[inline]
    pub const fn geom(&self) -> &PatchGeometry {
        &self.geom
    }

    #[inline]
    pub const fn optics(&self) -> &OpticsSpec {
        &self.optics
    }

    #[inline]
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    fn build_layer_psfs(&self, z_lens_um: f64, aperture_f: f64) -> Vec<(PsfKernel, bool)> {
        self.layers
            .iter()
            .map(|ly| {
                let dz = ly.z_ext_um - z_lens_um;
                let r = self.geom.blur_radius_px(&self.optics, aperture_f, dz);
                (PsfKernel::for_radius(r), dz >= 0.0)
            })
            .collect()
    }

    fn render_full_rect(
        &self,
        psfs: &[(PsfKernel, bool)],
        cx0: usize,
        cy0: usize,
        w: usize,
        h: usize,
    ) -> Vec<f32> {
        let cw = self.geom.canvas_w();
        let mut out = vec![0.0f32; w * h];
        if self.layers.len() == 1 && self.layers[0].is_opaque {
            let ly = &self.layers[0];
            for y in 0..h {
                convolve_row_full(
                    &ly.premul,
                    &ly.pref_premul,
                    cw,
                    cy0 + y,
                    cx0,
                    &psfs[0].0,
                    &mut out[y * w..(y + 1) * w],
                );
            }
            return out;
        }

        let mut trans = vec![1.0f32; w];
        let mut c_buf = vec![0.0f32; w];
        let mut a_buf = vec![0.0f32; w];
        for y in 0..h {
            let acc = &mut out[y * w..(y + 1) * w];
            trans.fill(1.0);
            let cy = cy0 + y;
            for (ly, (psf, _)) in self.layers.iter().zip(psfs.iter()) {
                convolve_row_full(&ly.premul, &ly.pref_premul, cw, cy, cx0, psf, &mut c_buf);
                if ly.is_opaque {
                    for i in 0..w {
                        acc[i] += trans[i] * c_buf[i];
                        trans[i] = 0.0;
                    }
                    break;
                }
                convolve_row_full(&ly.alpha, &ly.pref_alpha, cw, cy, cx0, psf, &mut a_buf);
                for i in 0..w {
                    let a = a_buf[i].clamp(0.0, 1.0);
                    acc[i] += trans[i] * c_buf[i];
                    trans[i] *= 1.0 - a;
                }
            }
            for i in 0..w {
                if trans[i] > 1e-4 {
                    let cov = (1.0 - trans[i]).max(1e-6);
                    acc[i] /= cov;
                }
            }
        }
        out
    }

    fn composite_split_row(
        &self,
        psfs: &[(PsfKernel, bool)],
        origin: (usize, usize),
        acc_l: &mut [f32],
        acc_r: &mut [f32],
        scratch: &mut SplitScratch,
    ) {
        let (cx0, cy) = origin;
        let cw = self.geom.canvas_w();
        let w = acc_l.len();
        acc_l.fill(0.0);
        acc_r.fill(0.0);
        if self.layers.len() == 1 && self.layers[0].is_opaque {
            let ly = &self.layers[0];
            let (psf, dz_pos) = &psfs[0];
            let rs = RowSource {
                src: &ly.premul,
                pref: &ly.pref_premul,
                cw,
                cy,
                x0: cx0,
            };
            if *dz_pos {
                convolve_row_split(rs, psf, acc_l, acc_r);
            } else {
                convolve_row_split(rs, psf, acc_r, acc_l);
            }
            return;
        }

        scratch.tl.fill(1.0);
        scratch.tr.fill(1.0);
        for (ly, (psf, dz_pos)) in self.layers.iter().zip(psfs.iter()) {
            let rs_c = RowSource {
                src: &ly.premul,
                pref: &ly.pref_premul,
                cw,
                cy,
                x0: cx0,
            };
            if *dz_pos {
                convolve_row_split(rs_c, psf, &mut scratch.cl, &mut scratch.cr);
            } else {
                convolve_row_split(rs_c, psf, &mut scratch.cr, &mut scratch.cl);
            }
            if ly.is_opaque {
                for i in 0..w {
                    acc_l[i] += scratch.tl[i] * scratch.cl[i];
                    acc_r[i] += scratch.tr[i] * scratch.cr[i];
                    scratch.tl[i] = 0.0;
                    scratch.tr[i] = 0.0;
                }
                break;
            }
            let rs_a = RowSource {
                src: &ly.alpha,
                pref: &ly.pref_alpha,
                cw,
                cy,
                x0: cx0,
            };
            if *dz_pos {
                convolve_row_split(rs_a, psf, &mut scratch.al, &mut scratch.ar);
            } else {
                convolve_row_split(rs_a, psf, &mut scratch.ar, &mut scratch.al);
            }
            for i in 0..w {
                let al = scratch.al[i].clamp(0.0, 1.0);
                let ar = scratch.ar[i].clamp(0.0, 1.0);
                acc_l[i] += scratch.tl[i] * scratch.cl[i];
                acc_r[i] += scratch.tr[i] * scratch.cr[i];
                scratch.tl[i] *= 1.0 - al;
                scratch.tr[i] *= 1.0 - ar;
            }
        }
        for i in 0..w {
            if scratch.tl[i] > 1e-4 {
                acc_l[i] /= (1.0 - scratch.tl[i]).max(1e-6);
            }
            if scratch.tr[i] > 1e-4 {
                acc_r[i] /= (1.0 - scratch.tr[i]).max(1e-6);
            }
        }
    }

    /// Renders a noiseless CDAF full-aperture buffer (plus optional sparse 1D L/R PDAF strips
    /// when `need_pdaf` is true; skipped entirely outside the sensor's PDAF coverage box).
    pub fn render_frame(&self, z_lens_um: f64, aperture_f: f64, need_pdaf: bool) -> NoiselessFrame {
        let g = &self.geom;
        let psfs = self.build_layer_psfs(z_lens_um, aperture_f);
        let taps = gaussian_taps_7(g.system_sigma_px(&self.optics, aperture_f));

        let fw = g.full_w();
        let fh = g.full_h();
        let cx0 = g.pad_x() - g.cdaf_pad - GAUSS_PAD;
        let cy0 = g.pad_y() - g.cdaf_pad - GAUSS_PAD;
        let raw_full =
            self.render_full_rect(&psfs, cx0, cy0, fw + 2 * GAUSS_PAD, fh + 2 * GAUSS_PAD);
        let full = apply_gauss_2d(&raw_full, fw, fh, &taps);

        if !need_pdaf {
            return NoiselessFrame {
                full,
                pdaf_left: None,
                pdaf_right: None,
            };
        }

        let pw = g.pdaf_w();
        let in_pw = pw + 2 * GAUSS_PAD;
        let pcx0 = g.pad_x() - g.pdaf_half_lag() - GAUSS_PAD;
        let n_rows = self.pdaf_rows.len();
        let mut pdaf_left = vec![0.0f32; n_rows * pw];
        let mut pdaf_right = vec![0.0f32; n_rows * pw];
        let mut raw_l = vec![0.0f32; in_pw];
        let mut raw_r = vec![0.0f32; in_pw];
        let mut scratch = SplitScratch::new(in_pw);
        for (ri, &ry) in self.pdaf_rows.iter().enumerate() {
            let cy = g.pad_y() + ry;
            self.composite_split_row(&psfs, (pcx0, cy), &mut raw_l, &mut raw_r, &mut scratch);
            apply_gauss_1d_row(&raw_l, &taps, &mut pdaf_left[ri * pw..(ri + 1) * pw]);
            apply_gauss_1d_row(&raw_r, &taps, &mut pdaf_right[ri * pw..(ri + 1) * pw]);
        }

        NoiselessFrame {
            full,
            pdaf_left: Some(pdaf_left),
            pdaf_right: Some(pdaf_right),
        }
    }

    /// Renders noiseless sparse 1D split-pupil L/R PDAF strips with physical microlens pupil
    /// baseline scale `phase_gain_scale` (`1.0` nominal; domain-randomized `[0.88, 1.12]` scales
    /// every depth layer's split-pupil disparity directly in forward optics with zero truth leak).
    pub fn render_pdaf_strips_with_gain(
        &self,
        z_lens_um: f64,
        aperture_f: f64,
        phase_gain_scale: f64,
    ) -> (Vec<f32>, Vec<f32>) {
        let g = &self.geom;
        let gain = phase_gain_scale.clamp(0.25, 4.0);
        let psfs: Vec<(PsfKernel, bool)> = self
            .layers
            .iter()
            .map(|ly| {
                let dz = (ly.z_ext_um - z_lens_um) * gain;
                let r = g.blur_radius_px(&self.optics, aperture_f, dz);
                (PsfKernel::for_radius(r), dz >= 0.0)
            })
            .collect();
        let taps = gaussian_taps_7(g.system_sigma_px(&self.optics, aperture_f));
        let pw = g.pdaf_w();
        let in_pw = pw + 2 * GAUSS_PAD;
        let pcx0 = g.pad_x() - g.pdaf_half_lag() - GAUSS_PAD;
        let n_rows = self.pdaf_rows.len();
        let mut pdaf_left = vec![0.0f32; n_rows * pw];
        let mut pdaf_right = vec![0.0f32; n_rows * pw];
        let mut raw_l = vec![0.0f32; in_pw];
        let mut raw_r = vec![0.0f32; in_pw];
        let mut scratch = SplitScratch::new(in_pw);
        for (ri, &ry) in self.pdaf_rows.iter().enumerate() {
            let cy = g.pad_y() + ry;
            self.composite_split_row(&psfs, (pcx0, cy), &mut raw_l, &mut raw_r, &mut scratch);
            apply_gauss_1d_row(&raw_l, &taps, &mut pdaf_left[ri * pw..(ri + 1) * pw]);
            apply_gauss_1d_row(&raw_r, &taps, &mut pdaf_right[ri * pw..(ri + 1) * pw]);
        }
        (pdaf_left, pdaf_right)
    }

    /// Renders full 2D `(full, left, right)` linear-radiance images over `roi_w * roi_h`
    /// (for PSF centroid verification, bokeh inspection, and diagnostic visualization).
    pub fn render_full_and_pupils(&self, z_lens_um: f64, aperture_f: f64) -> RenderedPupils2d {
        let g = &self.geom;
        let psfs = self.build_layer_psfs(z_lens_um, aperture_f);
        let taps = gaussian_taps_7(g.system_sigma_px(&self.optics, aperture_f));
        let rw = g.roi_w;
        let rh = g.roi_h;
        let in_w = rw + 2 * GAUSS_PAD;
        let in_h = rh + 2 * GAUSS_PAD;
        let cx0 = g.pad_x() - GAUSS_PAD;
        let cy0 = g.pad_y() - GAUSS_PAD;

        let raw_full = self.render_full_rect(&psfs, cx0, cy0, in_w, in_h);
        let mut raw_l = vec![0.0f32; in_w * in_h];
        let mut raw_r = vec![0.0f32; in_w * in_h];
        let mut scratch = SplitScratch::new(in_w);
        for y in 0..in_h {
            self.composite_split_row(
                &psfs,
                (cx0, cy0 + y),
                &mut raw_l[y * in_w..(y + 1) * in_w],
                &mut raw_r[y * in_w..(y + 1) * in_w],
                &mut scratch,
            );
        }
        RenderedPupils2d {
            width: rw,
            height: rh,
            full: apply_gauss_2d(&raw_full, rw, rh, &taps),
            left: apply_gauss_2d(&raw_l, rw, rh, &taps),
            right: apply_gauss_2d(&raw_r, rw, rh, &taps),
        }
    }

    /// Renders only the active `roi_w * roi_h` full-aperture linear image (for RGB visualization).
    pub fn render_roi_full(&self, z_lens_um: f64, aperture_f: f64) -> Vec<f32> {
        let g = &self.geom;
        let psfs = self.build_layer_psfs(z_lens_um, aperture_f);
        let taps = gaussian_taps_7(g.system_sigma_px(&self.optics, aperture_f));
        let cx0 = g.pad_x() - GAUSS_PAD;
        let cy0 = g.pad_y() - GAUSS_PAD;
        let raw = self.render_full_rect(
            &psfs,
            cx0,
            cy0,
            g.roi_w + 2 * GAUSS_PAD,
            g.roi_h + 2 * GAUSS_PAD,
        );
        apply_gauss_2d(&raw, g.roi_w, g.roi_h, &taps)
    }
}

struct SplitScratch {
    tl: Vec<f32>,
    tr: Vec<f32>,
    cl: Vec<f32>,
    cr: Vec<f32>,
    al: Vec<f32>,
    ar: Vec<f32>,
}

impl SplitScratch {
    fn new(w: usize) -> Self {
        Self {
            tl: vec![1.0; w],
            tr: vec![1.0; w],
            cl: vec![0.0; w],
            cr: vec![0.0; w],
            al: vec![0.0; w],
            ar: vec![0.0; w],
        }
    }
}

/// Thread-safe per-optical-pulse cache of deterministic *noiseless* [`NoiselessFrame`]s.
///
/// Noise is never stored here; callers always sample fresh shot + read noise per frame.
pub struct CachedPatchRenderer {
    patch: LayeredScenePatch,
    aperture_f: f64,
    um_per_pulse: f64,
    need_pdaf: bool,
    cache: Mutex<HashMap<i32, Arc<NoiselessFrame>>>,
}

impl CachedPatchRenderer {
    pub fn new(
        patch: LayeredScenePatch,
        aperture_f: f64,
        um_per_pulse: f64,
        need_pdaf: bool,
    ) -> Self {
        Self {
            patch,
            aperture_f: aperture_f.clamp(MIN_APERTURE_F, MAX_APERTURE_F),
            um_per_pulse,
            need_pdaf,
            cache: Mutex::new(HashMap::new()),
        }
    }

    #[inline]
    pub const fn patch(&self) -> &LayeredScenePatch {
        &self.patch
    }

    #[inline]
    pub const fn aperture_f(&self) -> f64 {
        self.aperture_f
    }

    /// Returns the deterministic noiseless frame at integer `optical_pulse`, rendering on miss
    /// outside the mutex so parallel workers never block each other.
    pub fn frame_at_pulse(&self, optical_pulse: i32) -> Arc<NoiselessFrame> {
        if let Some(hit) = self
            .cache
            .lock()
            .expect("render cache mutex poisoned")
            .get(&optical_pulse)
            .cloned()
        {
            return hit;
        }
        let z_lens_um = f64::from(optical_pulse) * self.um_per_pulse;
        let rendered = Arc::new(self.patch.render_frame(
            z_lens_um,
            self.aperture_f,
            self.need_pdaf,
        ));
        let mut guard = self.cache.lock().expect("render cache mutex poisoned");
        Arc::clone(guard.entry(optical_pulse).or_insert(rendered))
    }

    /// Renders noiseless 1D L/R PDAF strips at `optical_pulse` with physical split-pupil baseline
    /// scale `phase_gain_scale` (`None` outside the sensor's PDAF coverage rectangle).
    pub fn pdaf_strips_at_pulse_with_gain(
        &self,
        optical_pulse: i32,
        phase_gain_scale: f64,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        if !self.need_pdaf {
            return None;
        }
        let z_lens_um = f64::from(optical_pulse) * self.um_per_pulse;
        Some(
            self.patch
                .render_pdaf_strips_with_gain(z_lens_um, self.aperture_f, phase_gain_scale),
        )
    }
}
