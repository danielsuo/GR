//! Pixel-derived 1D split-pupil PDAF phase correlation (SAD/ZNCC), 2D directional dual-band
//! CDAF focus-value filters, [`AfObservation`] readout, and cross-spectral rendered-image
//! subject MTF50 retention.
//!
//! Every observable placed into [`AfObservation`] is computed strictly from noisy rendered
//! pixels, `CameraSpec`, `CalibratedExposure`, and open-loop `LeadscrewPlant` telemetry —
//! never from ground-truth depth, occlusion masks, regime tags, or dataset split.

use crate::noise::{CalibratedExposure, ADC_CLIP_THRESHOLD};
use crate::optics::{ForwardOpticsEvaluator, OpticsSample};
use crate::optics2d::{
    split_pupil_k_pd_um_per_px, LayeredScenePatch, NoiselessFrame, PatchGeometry, MAX_APERTURE_F,
    MIN_APERTURE_F,
};
use crate::plant::LeadscrewPlant;
use crate::rng::SimRng;
use gr_af_core::{AfObservation, CdafDetail, CdafSample, PdafZoneSample};
use gr_fw::{CameraSpec, OpticsSpec};
use serde::{Deserialize, Serialize};
use std::f64::consts::{LN_2, PI, TAU};

/// Optical throughput of a masked half-pupil PDAF photodiode relative to a full-aperture pixel.
pub const PDAF_HALF_PUPIL_THROUGHPUT: f64 = 0.5;

/// Squared L2 norm of the normalized Sobel filter `([1, 2, 1]/4) x ([-1, 0, 1]/2)`.
const SOBEL_NORM_SQ: f64 = 3.0 / 16.0;
/// Squared L2 norm of the low-band filter `0.5 * (box3x3(x+3) - box3x3(x-3))` (disjoint boxes).
const LOW_BAND_NORM_SQ: f64 = 1.0 / 18.0;
/// Symmetric 3x3 row-major ROI centrality weights (never encodes subject/background position).
pub(crate) const TILE_WEIGHTS: [f64; 9] = [0.78, 0.90, 0.78, 0.92, 1.00, 0.92, 0.78, 0.90, 0.78];

/// Primary 1D phase-correlation metric used to extract `disparity_px`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CorrelationMode {
    /// Zero-mean normalized cross-correlation (maximize).
    Zncc,
    /// Zero-mean sum of absolute differences (minimize, stock-style).
    Sad,
}

/// Output of 1D split-pupil phase correlation over integer lags `[-max_lag, +max_lag]`.
#[derive(Debug, Clone, PartialEq)]
pub struct PhaseCorrelationResult {
    pub max_lag: usize,
    pub disparity_px: f64,
    pub zncc_disparity_px: f64,
    pub sad_disparity_px: f64,
    pub best_zncc: f64,
    pub second_zncc: f64,
    pub best_sad: f64,
    pub second_sad: f64,
    /// Peak-to-second-peak uniqueness ratio in `[0, 1]` (near `0` on periodic aliasing).
    pub pkr: f64,
    /// Number of distinct local minima in the ZSAD curve (with prominence above noise ripple).
    pub sad_local_minima: usize,
    /// Number of distinct local maxima in the ZNCC curve.
    pub zncc_local_maxima: usize,
    /// Integrated horizontal AC waveform SNR of left/right pupils.
    pub contrast_l: f64,
    pub contrast_r: f64,
    /// Estimated 1-sigma disparity uncertainty in pixels (Cramér-Rao bound + fit residual).
    pub sigma_disp_px: f64,
    /// Normalized correlation confidence in `[0, 1]`.
    pub confidence: f64,
    /// Fraction of saturated pixels (`>= ADC_CLIP_THRESHOLD`) in the zone's PDAF rows.
    pub clipped_fraction: f64,
    pub at_boundary: bool,
    pub zncc_curve: Vec<f64>,
    pub sad_curve: Vec<f64>,
}

#[inline]
pub(crate) fn parabola_offset(ym: f64, y0: f64, yp: f64) -> f64 {
    let denom = ym - 2.0 * y0 + yp;
    if denom.abs() <= 1e-12 {
        0.0
    } else {
        (0.5 * (ym - yp) / denom).clamp(-0.5, 0.5)
    }
}

/// Input slice specification for [`correlate_1d_rows`].
pub struct PdafZoneInput<'a> {
    /// Left-pupil noisy rows, each of length `strip_w = roi_w + 2 * half_lag`.
    pub left_rows: &'a [&'a [f32]],
    /// Right-pupil noisy rows, matching `left_rows`.
    pub right_rows: &'a [&'a [f32]],
    /// Horizontal offset inside each strip where the zone starts (must satisfy
    /// `x_start >= half_lag` and `x_end + half_lag <= strip_w`).
    pub x_start: usize,
    pub x_end: usize,
    pub max_lag: usize,
    /// Estimated per-pixel noise variance of the noisy PDAF rows (from noisy mean luma + PTC).
    pub pixel_var_est: f64,
    /// Defocus-per-pixel factor `K_pd` (`µm/px`) used to scale `confidence` consistently.
    pub k_pd_um_per_px: f64,
    pub mode: CorrelationMode,
}

/// Computes both ZNCC and ZSAD 1D phase correlation with sub-pixel parabolic interpolation,
/// multi-peak ambiguity (`pkr`), and Cramér-Rao disparity uncertainty across a zone's rows.
pub fn correlate_1d_rows(inp: &PdafZoneInput<'_>) -> PhaseCorrelationResult {
    let n_rows = inp.left_rows.len();
    let zw = inp.x_end - inp.x_start;
    let n_samp = (n_rows * zw).max(1) as f64;
    let d_max = inp.max_lag as isize;
    let n_lags = 2 * inp.max_lag + 1;
    let var_n = inp.pixel_var_est.max(1e-12);
    let sd_n = var_n.sqrt();

    // Measure AC waveform contrast, horizontal gradient energy (for CRB), and clipping at lag 0.
    let mut ac_l_sum = 0.0f64;
    let mut ac_r_sum = 0.0f64;
    let mut gx_sq_sum = 0.0f64;
    let mut clipped = 0usize;
    let mut gx_cnt = 0usize;
    for (lr, rr) in inp.left_rows.iter().zip(inp.right_rows.iter()) {
        let mut ml = 0.0f64;
        let mut mr = 0.0f64;
        for x in inp.x_start..inp.x_end {
            let lv = lr[x];
            let rv = rr[x];
            if lv >= ADC_CLIP_THRESHOLD {
                clipped += 1;
            }
            if rv >= ADC_CLIP_THRESHOLD {
                clipped += 1;
            }
            ml += f64::from(lv);
            mr += f64::from(rv);
        }
        ml /= zw as f64;
        mr /= zw as f64;
        for x in inp.x_start..inp.x_end {
            let dl = f64::from(lr[x]) - ml;
            let dr = f64::from(rr[x]) - mr;
            ac_l_sum += dl * dl;
            ac_r_sum += dr * dr;
            if x > 0 && x + 1 < lr.len() {
                let gl = 0.5 * f64::from(lr[x + 1] - lr[x - 1]);
                let gr = 0.5 * f64::from(rr[x + 1] - rr[x - 1]);
                gx_sq_sum += 0.5 * (gl * gl + gr * gr);
                gx_cnt += 1;
            }
        }
    }
    let clipped_fraction = (clipped as f64) / (2.0 * n_samp);
    let dof = (n_samp - n_rows as f64).max(1.0);
    // Integrated AC waveform SNR (noise-subtracted, zero-floored).
    let net_ac_l = (ac_l_sum - dof * var_n).max(0.0);
    let net_ac_r = (ac_r_sum - dof * var_n).max(0.0);
    let contrast_l = net_ac_l.sqrt() / sd_n;
    let contrast_r = net_ac_r.sqrt() / sd_n;

    // Symmetric-shift ZNCC and ZSAD curves: L[x - d_l] vs R[x + d_r] with d_l + d_r = d.
    // Subtracting each row's own mean cancels pure vertical (horizontal-stripe) intensity steps.
    let mut zncc_curve = vec![0.0f64; n_lags];
    let mut sad_curve = vec![0.0f64; n_lags];
    let inv_zw = 1.0 / (zw as f64);
    for (li, d) in (-d_max..=d_max).enumerate() {
        let d_l = d.div_euclid(2);
        let d_r = d - d_l;
        let ls = (inp.x_start as isize - d_l) as usize;
        let rs = (inp.x_start as isize + d_r) as usize;
        let mut num = 0.0f64;
        let mut den_l = 0.0f64;
        let mut den_r = 0.0f64;
        let mut sad = 0.0f64;
        for (lr, rr) in inp.left_rows.iter().zip(inp.right_rows.iter()) {
            let mut ml = 0.0f64;
            let mut mr = 0.0f64;
            for i in 0..zw {
                ml += f64::from(lr[ls + i]);
                mr += f64::from(rr[rs + i]);
            }
            ml *= inv_zw;
            mr *= inv_zw;
            for i in 0..zw {
                let a = f64::from(lr[ls + i]) - ml;
                let b = f64::from(rr[rs + i]) - mr;
                num += a * b;
                den_l += a * a;
                den_r += b * b;
                sad += (a - b).abs();
            }
        }
        // Regularize denominator by the noise floor so flat/horizontal-stripe rows yield ~0 ZNCC.
        let reg = 0.5 * dof * var_n;
        let denom = ((den_l + reg) * (den_r + reg)).sqrt();
        zncc_curve[li] = (num / denom.max(1e-18)).clamp(-1.0, 1.0);
        sad_curve[li] = sad / n_samp;
    }

    // Best ZNCC (max) and best ZSAD (min).
    let (mut z_best_i, mut best_zncc) = (0usize, f64::NEG_INFINITY);
    let mut min_zncc = f64::INFINITY;
    let (mut s_best_i, mut best_sad) = (0usize, f64::INFINITY);
    let mut max_sad = f64::NEG_INFINITY;
    for i in 0..n_lags {
        if zncc_curve[i] > best_zncc {
            best_zncc = zncc_curve[i];
            z_best_i = i;
        }
        min_zncc = min_zncc.min(zncc_curve[i]);
        if sad_curve[i] < best_sad {
            best_sad = sad_curve[i];
            s_best_i = i;
        }
        max_sad = max_sad.max(sad_curve[i]);
    }

    let z_at_edge = z_best_i == 0 || z_best_i + 1 == n_lags;
    let s_at_edge = s_best_i == 0 || s_best_i + 1 == n_lags;
    let z_sub = if z_at_edge {
        0.0
    } else {
        parabola_offset(
            zncc_curve[z_best_i - 1],
            zncc_curve[z_best_i],
            zncc_curve[z_best_i + 1],
        )
    };
    let s_sub = if s_at_edge {
        0.0
    } else {
        parabola_offset(
            sad_curve[s_best_i - 1],
            sad_curve[s_best_i],
            sad_curve[s_best_i + 1],
        )
    };
    let zncc_disparity_px = (z_best_i as isize - d_max) as f64 + z_sub;
    let sad_disparity_px = (s_best_i as isize - d_max) as f64 + s_sub;

    // Prominent secondary local extrema (separated by >= 2 lags with a real intervening dip/ridge).
    let z_span = (best_zncc - min_zncc).max(1e-9);
    let z_prom_min = (0.04 * z_span).max(0.02);
    let mut second_zncc = min_zncc;
    let mut zncc_local_maxima = 0usize;
    for i in 1..n_lags.saturating_sub(1) {
        if zncc_curve[i] >= zncc_curve[i - 1]
            && zncc_curve[i] >= zncc_curve[i + 1]
            && (zncc_curve[i] > zncc_curve[i - 1] || zncc_curve[i] > zncc_curve[i + 1])
        {
            if i == z_best_i {
                zncc_local_maxima += 1;
                continue;
            }
            if i.abs_diff(z_best_i) >= 2 {
                let (lo, hi) = (i.min(z_best_i), i.max(z_best_i));
                let valley = zncc_curve[lo..=hi]
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min);
                if zncc_curve[i] - valley >= z_prom_min {
                    zncc_local_maxima += 1;
                    second_zncc = second_zncc.max(zncc_curve[i]);
                }
            }
        }
    }

    let s_span = (max_sad - best_sad).max(1e-9);
    let s_prom_min = (0.04 * s_span).max(1e-5);
    let mut second_sad = max_sad;
    let mut sad_local_minima = 0usize;
    for i in 1..n_lags.saturating_sub(1) {
        if sad_curve[i] <= sad_curve[i - 1]
            && sad_curve[i] <= sad_curve[i + 1]
            && (sad_curve[i] < sad_curve[i - 1] || sad_curve[i] < sad_curve[i + 1])
        {
            if i == s_best_i {
                sad_local_minima += 1;
                continue;
            }
            if i.abs_diff(s_best_i) >= 2 {
                let (lo, hi) = (i.min(s_best_i), i.max(s_best_i));
                let ridge = sad_curve[lo..=hi]
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                if ridge - sad_curve[i] >= s_prom_min {
                    sad_local_minima += 1;
                    second_sad = second_sad.min(sad_curve[i]);
                }
            }
        }
    }

    let pkr_zncc = ((best_zncc - second_zncc) / z_span.max(0.25)).clamp(0.0, 1.0);
    let pkr_sad = ((second_sad - best_sad) / s_span.max(sd_n)).clamp(0.0, 1.0);
    let (disparity_px, at_boundary, pkr) = match inp.mode {
        CorrelationMode::Zncc => (zncc_disparity_px, z_at_edge, pkr_zncc),
        CorrelationMode::Sad => (sad_disparity_px, s_at_edge, pkr_sad),
    };

    // Cramér-Rao lower bound for 1D shift between two noisy waveforms:
    // central-diff `0.5*(x[i+1]-x[i-1])` has noise variance `0.5 * var_n`.
    let gx_noise = 0.5 * var_n * (gx_cnt as f64);
    let net_gx_sq = (gx_sq_sum - gx_noise).max(0.0);
    let c_min = contrast_l.min(contrast_r);
    let (sigma_disp_px, confidence) = if at_boundary || net_gx_sq <= 1e-18 || c_min < 1.5 {
        (999.0 / inp.k_pd_um_per_px.max(1.0), 0.0)
    } else {
        let crb_px = (2.0 * var_n / net_gx_sq).sqrt();
        // Sub-pixel parabola bias floor + half-disc asymmetry growth with |disparity| + mismatch.
        let mismatch = (1.0 - best_zncc.clamp(0.0, 1.0)).sqrt();
        let asym_px = 0.14 + 0.06 * disparity_px.abs() + 0.35 * mismatch;
        let sig_px = crb_px
            .hypot(asym_px)
            .min(999.0 / inp.k_pd_um_per_px.max(1.0));
        let sig_um = sig_px * inp.k_pd_um_per_px;
        let snr_gate = (1.0 - (-(c_min / 5.0).powi(2)).exp()).clamp(0.0, 1.0);
        let z_gate = best_zncc.clamp(0.0, 1.0);
        let conf = (z_gate * snr_gate / (1.0 + (sig_um / 28.0).powi(2))).clamp(0.0, 0.99);
        (sig_px, conf)
    };

    PhaseCorrelationResult {
        max_lag: inp.max_lag,
        disparity_px,
        zncc_disparity_px,
        sad_disparity_px,
        best_zncc,
        second_zncc,
        best_sad,
        second_sad,
        pkr,
        sad_local_minima,
        zncc_local_maxima,
        contrast_l,
        contrast_r,
        sigma_disp_px,
        confidence,
        clipped_fraction,
        at_boundary,
        zncc_curve,
        sad_curve,
    }
}

/// Computes 2D directional dual-band CDAF focus values (whole-ROI + 3x3 subwindow tiles) and
/// per-tile `hv_ratio` strictly from a noisy full-aperture buffer of size `full_w * full_h`.
///
/// Both `fv_hi` and `fv_lo` are divided by their exact filter `||h||_2^2` so that under pure
/// white noise of variance `sigma^2`, `E[fv_hi] == E[fv_lo] == noise_floor_est == sigma^2`.
pub fn compute_cdaf_2d(
    noisy_full: &[f32],
    geom: &PatchGeometry,
    exposure: &CalibratedExposure,
    coadd: u8,
) -> (CdafSample, [f64; 9]) {
    let fw = geom.full_w();
    let fh = geom.full_h();
    let pad = geom.cdaf_pad;
    let rw = geom.roi_w;
    let rh = geom.roi_h;
    debug_assert!(pad >= 4);
    debug_assert_eq!(noisy_full.len(), fw * fh);

    // Precompute 3x3 box-smoothed image over `[1..fh-1, 1..fw-1]` for the low-band filter.
    let mut hsum = vec![0.0f32; fw * fh];
    for y in 0..fh {
        let s = &noisy_full[y * fw..(y + 1) * fw];
        let d = &mut hsum[y * fw..(y + 1) * fw];
        for x in 1..fw - 1 {
            d[x] = s[x - 1] + s[x] + s[x + 1];
        }
    }
    let mut box3 = vec![0.0f32; fw * fh];
    const INV9: f32 = 1.0 / 9.0;
    for y in 1..fh - 1 {
        let r0 = &hsum[(y - 1) * fw..];
        let r1 = &hsum[y * fw..];
        let r2 = &hsum[(y + 1) * fw..];
        let d = &mut box3[y * fw..(y + 1) * fw];
        for x in 1..fw - 1 {
            d[x] = (r0[x] + r1[x] + r2[x]) * INV9;
        }
    }

    let mut t_hi_h = [0.0f64; 9];
    let mut t_hi_v = [0.0f64; 9];
    let mut t_lo_h = [0.0f64; 9];
    let mut t_lo_v = [0.0f64; 9];
    let mut t_luma = [0.0f64; 9];
    let mut t_unclip_luma = [0.0f64; 9];
    let mut t_clip = [0usize; 9];
    let mut t_cnt = [0usize; 9];
    let mut hist = [0u32; 256];

    for ry in 0..rh {
        let ty = ((ry * 3) / rh).min(2);
        let y = ry + pad;
        let rm = &noisy_full[(y - 1) * fw..];
        let r0 = &noisy_full[y * fw..];
        let rp = &noisy_full[(y + 1) * fw..];
        let bm = &box3[(y - 3) * fw..];
        let b0 = &box3[y * fw..];
        let bp = &box3[(y + 3) * fw..];
        for rx in 0..rw {
            let tx = ((rx * 3) / rw).min(2);
            let ti = ty * 3 + tx;
            let x = rx + pad;
            let v = r0[x];
            let vf = f64::from(v);
            t_luma[ti] += vf;
            t_cnt[ti] += 1;
            if v >= ADC_CLIP_THRESHOLD {
                t_clip[ti] += 1;
            } else {
                t_unclip_luma[ti] += vf;
            }
            let bin = (v.clamp(0.0, 1.0) * 255.0).round() as usize;
            hist[bin.min(255)] += 1;

            // Normalized Sobel: ([1,2,1]/4) x ([-1,0,1]/2) -> factor 1/8.
            let gh = 0.125
                * f64::from(
                    (rm[x + 1] - rm[x - 1])
                        + 2.0 * (r0[x + 1] - r0[x - 1])
                        + (rp[x + 1] - rp[x - 1]),
                );
            let gv = 0.125
                * f64::from(
                    (rp[x - 1] - rm[x - 1]) + 2.0 * (rp[x] - rm[x]) + (rp[x + 1] - rm[x + 1]),
                );
            t_hi_h[ti] += gh * gh;
            t_hi_v[ti] += gv * gv;

            // Disjoint 3x3-box stride-3 central difference.
            let glh = 0.5 * f64::from(b0[x + 3] - b0[x - 3]);
            let glv = 0.5 * f64::from(bp[x] - bm[x]);
            t_lo_h[ti] += glh * glh;
            t_lo_v[ti] += glv * glv;
        }
    }

    let mut tile_fv_hi = [0.0f64; 9];
    let mut tile_fv_lo = [0.0f64; 9];
    let mut tile_noise_floor = [0.0f64; 9];
    let mut tile_clipped_frac = [0.0f64; 9];
    let mut tile_hv_ratio = [0.0f64; 9];

    let mut tot_hi_h = 0.0;
    let mut tot_hi_v = 0.0;
    let mut tot_lo_h = 0.0;
    let mut tot_lo_v = 0.0;
    let mut tot_luma = 0.0;
    let mut tot_nf_w = 0.0;
    let mut tot_clip = 0usize;
    let total = (rw * rh) as f64;

    for ti in 0..9 {
        let c = t_cnt[ti].max(1) as f64;
        let hh = (t_hi_h[ti] / c) / SOBEL_NORM_SQ;
        let hv = (t_hi_v[ti] / c) / SOBEL_NORM_SQ;
        let lh = (t_lo_h[ti] / c) / LOW_BAND_NORM_SQ;
        let lv = (t_lo_v[ti] / c) / LOW_BAND_NORM_SQ;
        tile_fv_hi[ti] = 0.5 * (hh + hv);
        tile_fv_lo[ti] = 0.5 * (lh + lv);
        let cf = (t_clip[ti] as f64) / c;
        tile_clipped_frac[ti] = cf;
        let unclip_n = t_cnt[ti].saturating_sub(t_clip[ti]);
        let nf = if unclip_n == 0 {
            0.0
        } else {
            let mu_u = (t_unclip_luma[ti] / (unclip_n as f64)).max(0.0);
            (1.0 - cf) * exposure.pixel_var_norm(mu_u, coadd)
        };
        tile_noise_floor[ti] = nf;

        let net_h = (hh - nf).max(0.0) + 0.5 * (lh - nf).max(0.0);
        let net_v = (hv - nf).max(0.0) + 0.5 * (lv - nf).max(0.0);
        let denom = net_h + net_v;
        tile_hv_ratio[ti] = if denom > 1e-12 { net_h / denom } else { 0.0 };

        tot_hi_h += t_hi_h[ti];
        tot_hi_v += t_hi_v[ti];
        tot_lo_h += t_lo_h[ti];
        tot_lo_v += t_lo_v[ti];
        tot_luma += t_luma[ti];
        tot_nf_w += nf * c;
        tot_clip += t_clip[ti];
    }

    let fv_hi_h = (tot_hi_h / total) / SOBEL_NORM_SQ;
    let fv_hi_v = (tot_hi_v / total) / SOBEL_NORM_SQ;
    let fv_lo_h = (tot_lo_h / total) / LOW_BAND_NORM_SQ;
    let fv_lo_v = (tot_lo_v / total) / LOW_BAND_NORM_SQ;
    let fv_hi = 0.5 * (fv_hi_h + fv_hi_v);
    let fv_lo = 0.5 * (fv_lo_h + fv_lo_v);
    let luma = (tot_luma / total).max(0.0);
    let noise_floor = (tot_nf_w / total).max(1e-12);
    let clipped_fraction = (tot_clip as f64) / total;

    // 99th-percentile noisy luminance from the 256-bin histogram.
    let target_rank = ((total * 0.99).ceil() as u32).max(1);
    let mut cum = 0u32;
    let mut p99_bin = 255usize;
    for (b, &cnt) in hist.iter().enumerate() {
        cum += cnt;
        if cum >= target_rank {
            p99_bin = b;
            break;
        }
    }
    let luma_p99 = (p99_bin as f64) / 255.0;

    // Sampling std-dev of noise-normalized mean-squared filter response including signal-noise
    // cross term `var((s+n)^2) = 2*sigma^4 + 4*s^2*sigma^2`, adjusted for filter correlation.
    let m_eff_hi = (total / 2.5).max(1.0);
    let m_eff_lo = (total / 9.0).max(1.0);
    let sig_hi = (fv_hi - noise_floor).max(0.0);
    let sig_lo = (fv_lo - noise_floor).max(0.0);
    let noise_sd_hi_est = ((2.0 * noise_floor * noise_floor + 4.0 * sig_hi * noise_floor)
        / m_eff_hi)
        .sqrt()
        .max(1e-12);
    let noise_sd_lo_est = ((2.0 * noise_floor * noise_floor + 4.0 * sig_lo * noise_floor)
        / m_eff_lo)
        .sqrt()
        .max(1e-12);

    let sample = CdafSample {
        fv_hi,
        fv_lo,
        luma,
        noise_floor_est: noise_floor,
        detail: Some(CdafDetail {
            fv_hi_h,
            fv_hi_v,
            fv_lo_h,
            fv_lo_v,
            noise_floor_lo_est: noise_floor,
            noise_sd_hi_est,
            noise_sd_lo_est,
            tile_fv_hi,
            tile_fv_lo,
            tile_noise_floor,
            tile_clipped_frac,
            luma_p99,
            noise_sigma_est: noise_floor.sqrt(),
            clipped_fraction,
        }),
    };
    (sample, tile_hv_ratio)
}

/// Returns the 3x3 row-major normalized `(nx, ny)` tile centers strictly inside `roi_bbox_norm`.
pub fn roi_tile_centers_norm(roi_bbox_norm: [f64; 4]) -> [[f64; 2]; 9] {
    let [x0, y0, x1, y1] = roi_bbox_norm;
    let mut out = [[0.0; 2]; 9];
    for ty in 0..3 {
        let ny = y0 + ((2 * ty + 1) as f64 / 6.0) * (y1 - y0);
        for tx in 0..3 {
            let nx = x0 + ((2 * tx + 1) as f64 / 6.0) * (x1 - x0);
            out[ty * 3 + tx] = [nx.clamp(0.0, 1.0), ny.clamp(0.0, 1.0)];
        }
    }
    out
}

/// Returns true if any of the 3x3 subwindow centers inside `roi_bbox_norm` falls within
/// `spec.pdaf`'s active `ZafOperationConfig` coverage rectangle.
pub fn roi_has_any_pdaf(spec: &CameraSpec, roi_bbox_norm: [f64; 4]) -> bool {
    roi_tile_centers_norm(roi_bbox_norm)
        .iter()
        .any(|&[nx, ny]| spec.pdaf.contains_normalized(nx, ny))
}

/// Reusable scratch buffers for zero-allocation-per-frame noisy 2D readout.
#[derive(Debug, Default)]
pub struct ReadoutScratch {
    pub(crate) noisy_full: Vec<f32>,
    pub(crate) noisy_left: Vec<f32>,
    pub(crate) noisy_right: Vec<f32>,
}

/// Per-frame readout parameters for [`sample_observation_2d`].
#[derive(Debug, Clone, Copy)]
pub struct ReadoutParams<'a> {
    pub spec: &'a CameraSpec,
    pub geom: &'a PatchGeometry,
    pub exposure: &'a CalibratedExposure,
    pub roi_bbox_norm: [f64; 4],
    pub timestamp_ms: f64,
    pub coadded_frames: u8,
    pub corr_mode: CorrelationMode,
    /// Small handheld gyro noise baseline (rad/s); `0.0` for static tripod capture.
    pub gyro_rad_s: [f64; 2],
}

/// Draws fresh calibrated shot + read noise over a [`NoiselessFrame`] and computes a strictly
/// pixel-derived [`AfObservation`] (3x3 1D PDAF gated by `spec.pdaf` + 2D directional/tile CDAF).
pub fn sample_observation_2d(
    frame: &NoiselessFrame,
    plant: &LeadscrewPlant,
    params: &ReadoutParams<'_>,
    scratch: &mut ReadoutScratch,
    rng: &mut SimRng,
) -> AfObservation {
    let k = params.coadded_frames.clamp(1, 8);
    scratch.noisy_full.resize(frame.full.len(), 0.0);
    params
        .exposure
        .sample_noisy_into(&frame.full, &mut scratch.noisy_full, 1.0, k, rng);

    let (cdaf, tile_hv) = compute_cdaf_2d(&scratch.noisy_full, params.geom, params.exposure, k);

    let centers = roi_tile_centers_norm(params.roi_bbox_norm);
    let any_pdaf = centers
        .iter()
        .any(|&[nx, ny]| params.spec.pdaf.contains_normalized(nx, ny));
    let has_strips = any_pdaf && frame.pdaf_left.is_some() && frame.pdaf_right.is_some();

    if has_strips {
        let pl = frame.pdaf_left.as_deref().expect("checked is_some");
        let pr = frame.pdaf_right.as_deref().expect("checked is_some");
        scratch.noisy_left.resize(pl.len(), 0.0);
        scratch.noisy_right.resize(pr.len(), 0.0);
        params.exposure.sample_noisy_into(
            pl,
            &mut scratch.noisy_left,
            PDAF_HALF_PUPIL_THROUGHPUT,
            k,
            rng,
        );
        params.exposure.sample_noisy_into(
            pr,
            &mut scratch.noisy_right,
            PDAF_HALF_PUPIL_THROUGHPUT,
            k,
            rng,
        );
    }

    let g = params.geom;
    let pw = g.pdaf_w();
    let half_lag = g.pdaf_half_lag();
    let rpt = g.pdaf_rows_per_tile.max(1);
    let k_pd = split_pupil_k_pd_um_per_px(&params.spec.optics, params.exposure.aperture_f);
    let mut pdaf_zones = Vec::with_capacity(9);
    let mut l_ptrs: Vec<&[f32]> = Vec::with_capacity(rpt);
    let mut r_ptrs: Vec<&[f32]> = Vec::with_capacity(rpt);

    for ty in 0..3 {
        for tx in 0..3 {
            let ti = ty * 3 + tx;
            let [nx, ny] = centers[ti];
            let roi_weight = TILE_WEIGHTS[ti];
            let in_box = params.spec.pdaf.contains_normalized(nx, ny);
            if !in_box || !has_strips {
                pdaf_zones.push(PdafZoneSample {
                    zone_id: ti as u8,
                    in_pdaf_region: false,
                    phase_defocus_um: 0.0,
                    confidence: 0.0,
                    contrast_l: 0.0,
                    contrast_r: 0.0,
                    sigma_um: 999.0,
                    pkr: 0.0,
                    hv_ratio: tile_hv[ti],
                    clipped_fraction: 0.0,
                    roi_weight,
                });
                continue;
            }

            let x0 = half_lag + (tx * g.roi_w) / 3;
            let x1 = half_lag + ((tx + 1) * g.roi_w) / 3;
            l_ptrs.clear();
            r_ptrs.clear();
            let mut sum_u = 0.0f64;
            let mut cnt_u = 0usize;
            let mut cnt_tot = 0usize;
            for ri in 0..rpt {
                let row_idx = ty * rpt + ri;
                let lr = &scratch.noisy_left[row_idx * pw..(row_idx + 1) * pw];
                let rr = &scratch.noisy_right[row_idx * pw..(row_idx + 1) * pw];
                for x in x0..x1 {
                    for v in [lr[x], rr[x]] {
                        cnt_tot += 1;
                        if v < ADC_CLIP_THRESHOLD {
                            sum_u += f64::from(v);
                            cnt_u += 1;
                        }
                    }
                }
                l_ptrs.push(lr);
                r_ptrs.push(rr);
            }
            let mu_pd = if cnt_u > 0 {
                (sum_u / (cnt_u as f64)).max(0.0)
            } else {
                1.0
            };
            let unclip_frac = (cnt_u as f64) / (cnt_tot.max(1) as f64);
            let var_pd = (unclip_frac * params.exposure.pixel_var_norm(mu_pd, k))
                .max(params.exposure.read_var_norm / f64::from(k) * 0.25);

            let res = correlate_1d_rows(&PdafZoneInput {
                left_rows: &l_ptrs,
                right_rows: &r_ptrs,
                x_start: x0,
                x_end: x1,
                max_lag: g.pdaf_max_lag,
                pixel_var_est: var_pd,
                k_pd_um_per_px: k_pd,
                mode: params.corr_mode,
            });
            let tile_clip = cdaf.detail.map_or(res.clipped_fraction, |d| {
                d.tile_clipped_frac[ti].max(res.clipped_fraction)
            });
            pdaf_zones.push(PdafZoneSample {
                zone_id: ti as u8,
                in_pdaf_region: true,
                phase_defocus_um: res.disparity_px * k_pd,
                confidence: res.confidence,
                contrast_l: res.contrast_l,
                contrast_r: res.contrast_r,
                sigma_um: (res.sigma_disp_px * k_pd).min(999.0),
                pkr: res.pkr,
                hv_ratio: tile_hv[ti],
                clipped_fraction: tile_clip,
                roi_weight,
            });
        }
    }

    let [bx0, by0, bx1, by1] = params.roi_bbox_norm;
    AfObservation {
        timestamp_ms: params.timestamp_ms,
        commanded_pulse: plant.motor_pulse(),
        motor_dir: plant.dir(),
        roi_norm: [0.5 * (bx0 + bx1), 0.5 * (by0 + by1)],
        pdaf_zones,
        cdaf,
        ev: params.exposure.ev,
        iso: params.exposure.iso,
        exposure_us: params.exposure.exposure_us,
        frame_dt_ms: params.exposure.tier.frame_dt_ms(),
        coadded_frames: k,
        gyro_rad_s: params.gyro_rad_s,
        aperture_f: params.exposure.aperture_f,
        subject_hint: None,
    }
}

// =============================================================================
// Cross-spectral rendered-image subject MTF50 retention (oracle only)
// =============================================================================

fn fft_1d_radix2(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let half = len / 2;
        let ang = -TAU / (len as f64);
        let (wlen_im, wlen_re) = ang.sin_cos();
        for start in (0..n).step_by(len) {
            let mut wr = 1.0;
            let mut wi = 0.0;
            for k in 0..half {
                let u = start + k;
                let v = u + half;
                let tr = wr * re[v] - wi * im[v];
                let ti = wr * im[v] + wi * re[v];
                re[v] = re[u] - tr;
                im[v] = im[u] - ti;
                re[u] += tr;
                im[u] += ti;
                let nwr = wr * wlen_re - wi * wlen_im;
                wi = wr * wlen_im + wi * wlen_re;
                wr = nwr;
            }
        }
        len <<= 1;
    }
}

fn fft_2d_windowed(
    img: &[f32],
    stride: usize,
    x0: usize,
    y0: usize,
    n: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut mean = 0.0;
    for y in 0..n {
        let row = &img[(y0 + y) * stride + x0..];
        for &v in &row[..n] {
            mean += f64::from(v);
        }
    }
    mean /= (n * n) as f64;

    let hann: Vec<f64> = (0..n)
        .map(|i| 0.5 * (1.0 - (TAU * (i as f64) / ((n - 1).max(1) as f64)).cos()))
        .collect();
    let mut re = vec![0.0f64; n * n];
    let mut im = vec![0.0f64; n * n];
    for y in 0..n {
        let wy = hann[y];
        let row = &img[(y0 + y) * stride + x0..];
        let r_out = &mut re[y * n..(y + 1) * n];
        for x in 0..n {
            r_out[x] = (f64::from(row[x]) - mean) * wy * hann[x];
        }
        fft_1d_radix2(r_out, &mut im[y * n..(y + 1) * n]);
    }
    let mut col_re = vec![0.0f64; n];
    let mut col_im = vec![0.0f64; n];
    for x in 0..n {
        for y in 0..n {
            col_re[y] = re[y * n + x];
            col_im[y] = im[y * n + x];
        }
        fft_1d_radix2(&mut col_re, &mut col_im);
        for y in 0..n {
            re[y * n + x] = col_re[y];
            im[y * n + x] = col_im[y];
        }
    }
    (re, im)
}

/// Precomputed in-focus reference spectrum over a scene's foreground subject rectangle
/// (in `full` buffer coordinates) for fast cross-spectral rendered-image MTF50 measurement.
#[derive(Debug, Clone)]
pub struct SubjectMtfReference {
    stride: usize,
    x0: usize,
    y0: usize,
    n: usize,
    sigma0_px: f64,
    peak_mtf50_cy_px: f64,
    ref_re: Vec<f64>,
    ref_im: Vec<f64>,
    bin_ref_pow: Vec<f64>,
    total_ref_pow: f64,
}

impl SubjectMtfReference {
    /// Builds the reference spectrum from a noiseless in-focus `full` buffer and an ROI-relative
    /// foreground subject rectangle `[rx0, ry0, rx1, ry1]`.
    pub fn from_in_focus_full(
        ref_full: &[f32],
        geom: &PatchGeometry,
        subject_rect_roi: [usize; 4],
        sigma0_px: f64,
    ) -> Self {
        let [rx0, ry0, rx1, ry1] = subject_rect_roi;
        let sw = rx1.saturating_sub(rx0).min(geom.roi_w);
        let sh = ry1.saturating_sub(ry0).min(geom.roi_h);
        let side = sw.min(sh).max(8);
        let mut n = 8usize;
        while n * 2 <= side && n * 2 <= 64 {
            n *= 2;
        }
        let cx = rx0 + sw / 2;
        let cy = ry0 + sh / 2;
        let ox = cx.saturating_sub(n / 2).min(geom.roi_w.saturating_sub(n));
        let oy = cy.saturating_sub(n / 2).min(geom.roi_h.saturating_sub(n));
        let x0 = geom.cdaf_pad + ox;
        let y0 = geom.cdaf_pad + oy;
        let stride = geom.full_w();

        let (ref_re, ref_im) = fft_2d_windowed(ref_full, stride, x0, y0, n);
        let n_bins = n / 2;
        let mut bin_ref_pow = vec![0.0f64; n_bins + 1];
        let mut total_ref_pow = 0.0f64;
        for ky in 0..n {
            let fy = if ky <= n / 2 { ky } else { n - ky } as f64;
            for kx in 0..n {
                let fx = if kx <= n / 2 { kx } else { n - kx } as f64;
                let r = fx.hypot(fy);
                let b = r.round() as usize;
                if b == 0 || b > n_bins {
                    continue;
                }
                let idx = ky * n + kx;
                let p = ref_re[idx] * ref_re[idx] + ref_im[idx] * ref_im[idx];
                bin_ref_pow[b] += p;
                total_ref_pow += p;
            }
        }
        let s0 = sigma0_px.max(0.25);
        let peak_mtf50_cy_px = ((LN_2 / (2.0 * PI * PI * s0 * s0)).sqrt()).min(0.5);
        Self {
            stride,
            x0,
            y0,
            n,
            sigma0_px: s0,
            peak_mtf50_cy_px,
            ref_re,
            ref_im,
            bin_ref_pow,
            total_ref_pow,
        }
    }

    /// Measures rendered-image subject MTF50 from `cap_full` using the radially binned real
    /// cross-spectral transfer ratio `T(f) = Re(F_cap * conj(F_ref)) / |F_ref|^2` multiplied by
    /// the in-focus system MTF `M_0(f) = exp(-2 pi^2 sigma0^2 f^2)`.
    ///
    /// Using the signed real cross-spectrum automatically rejects phase-reversed pillbox
    /// sidelobes past the first zero of `J_1` and uncorrelated leaked background texture.
    pub fn measure(&self, cap_full: &[f32], blur_diameter_um: f64) -> OpticsSample {
        if self.total_ref_pow <= 1e-18 {
            return OpticsSample {
                blur_diameter_um,
                peak_mtf50_cy_px: self.peak_mtf50_cy_px,
                mtf50_cy_px: 0.0,
                mtf50_ratio: 0.0,
            };
        }
        let n = self.n;
        let n_bins = n / 2;
        let (cap_re, cap_im) = fft_2d_windowed(cap_full, self.stride, self.x0, self.y0, n);
        let mut bin_cross = vec![0.0f64; n_bins + 1];
        for ky in 0..n {
            let fy = if ky <= n / 2 { ky } else { n - ky } as f64;
            for kx in 0..n {
                let fx = if kx <= n / 2 { kx } else { n - kx } as f64;
                let b = fx.hypot(fy).round() as usize;
                if b == 0 || b > n_bins {
                    continue;
                }
                let idx = ky * n + kx;
                bin_cross[b] += cap_re[idx] * self.ref_re[idx] + cap_im[idx] * self.ref_im[idx];
            }
        }

        let two_pi_sq_s2 = 2.0 * PI * PI * self.sigma0_px * self.sigma0_px;
        let min_bin_pow = self.total_ref_pow * 1e-9;
        let mut prev_f = 0.0f64;
        let mut prev_m = 1.0f64;
        let mut f50 = self.peak_mtf50_cy_px;
        for (b, &cross) in bin_cross.iter().enumerate().take(n_bins + 1).skip(1) {
            if self.bin_ref_pow[b] < min_bin_pow {
                continue;
            }
            let f = (b as f64) / (n as f64);
            let t_img = (cross / self.bin_ref_pow[b]).clamp(0.0, 1.0);
            let m0 = (-two_pi_sq_s2 * f * f).exp();
            let m = m0 * t_img;
            if m <= 0.5 {
                let denom = (prev_m - m).max(1e-12);
                let frac = ((prev_m - 0.5) / denom).clamp(0.0, 1.0);
                f50 = (prev_f + frac * (f - prev_f)).min(self.peak_mtf50_cy_px);
                break;
            }
            prev_f = f;
            prev_m = m;
        }
        let ratio = (f50 / self.peak_mtf50_cy_px).clamp(0.0, 1.0);
        OpticsSample {
            blur_diameter_um,
            peak_mtf50_cy_px: self.peak_mtf50_cy_px,
            mtf50_cy_px: f50,
            mtf50_ratio: ratio,
        }
    }
}

/// [`ForwardOpticsEvaluator`] implementation backed by a real 2D [`LayeredScenePatch`].
pub struct RenderedPatchEvaluator<'a> {
    pub patch: &'a LayeredScenePatch,
    pub subject_z_um: f64,
    pub subject_rect_roi: [usize; 4],
}

impl ForwardOpticsEvaluator for RenderedPatchEvaluator<'_> {
    fn evaluate_sharpness(
        &self,
        optics: &OpticsSpec,
        aperture_f: f64,
        defocus_um: f64,
    ) -> OpticsSample {
        let n = aperture_f.clamp(MIN_APERTURE_F, MAX_APERTURE_F);
        let sigma0 = self.patch.geom().system_sigma_px(optics, n);
        let ref_frame = self.patch.render_frame(self.subject_z_um, n, false);
        let mtf_ref = SubjectMtfReference::from_in_focus_full(
            &ref_frame.full,
            self.patch.geom(),
            self.subject_rect_roi,
            sigma0,
        );
        let cap_frame = self
            .patch
            .render_frame(self.subject_z_um + defocus_um, n, false);
        mtf_ref.measure(&cap_frame.full, defocus_um.abs() / n)
    }
}
