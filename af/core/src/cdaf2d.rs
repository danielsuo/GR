//! `#![no_std]` scale-invariant, 3x3 multi-tile, near-subject-aware 2D CDAF helpers.
//!
//! Operates strictly on pixel-derived [`CdafDetail`] telemetry (zero ground-truth depth,
//! mask, or regime inputs).

#[cfg(not(feature = "std"))]
use crate::math::FloatExt;
use crate::types::{AfObservation, CdafDetail};
use alloc::vec::Vec;

/// Bitmask selecting all 9 tiles of the 3x3 CDAF subwindow grid.
pub(crate) const ALL_TILES_MASK: u16 = 0x1ff;

/// One noise-subtracted, specular-attenuated 3x3 CDAF sample recorded on the canonical `Near` flank.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Cdaf2dPoint {
    pub pulse: i32,
    pub z_um: f64,
    pub tile_hi: [f64; 9],
    pub tile_lo: [f64; 9],
    pub tile_sd_hi: [f64; 9],
    pub tile_sd_lo: [f64; 9],
    pub tile_clip: [f64; 9],
    pub use_lo_only: bool,
}

impl Cdaf2dPoint {
    pub(crate) fn from_obs(
        obs: &AfObservation,
        d: &CdafDetail,
        um_per_pulse: f64,
        use_lo_only: bool,
    ) -> Self {
        let roi_nf_hi = obs.cdaf.noise_floor_est.max(1e-18);
        let roi_nf_lo = d.noise_floor_lo_est.max(1e-18);
        let roi_sig_hi = (obs.cdaf.fv_hi - roi_nf_hi).max(0.0);
        let roi_sig_lo = (obs.cdaf.fv_lo - roi_nf_lo).max(0.0);
        let den_hi = (roi_nf_hi * (roi_nf_hi + 2.0 * roi_sig_hi)).max(1e-30);
        let den_lo = (roi_nf_lo * (roi_nf_lo + 2.0 * roi_sig_lo)).max(1e-30);

        let mut tile_hi = [0.0; 9];
        let mut tile_lo = [0.0; 9];
        let mut tile_sd_hi = [0.0; 9];
        let mut tile_sd_lo = [0.0; 9];
        for t in 0..9 {
            let nf = d.tile_noise_floor[t].max(1e-18);
            let raw_hi = (d.tile_fv_hi[t] - nf).max(0.0);
            let raw_lo = (d.tile_fv_lo[t] - nf).max(0.0);
            let clip = d.tile_clipped_frac[t].clamp(0.0, 1.0);
            // Penalize bloated ADC-clipped bokeh discs (which expand when defocused).
            let w_clip = 1.0 / (1.0 + 4.0 * clip);
            tile_hi[t] = raw_hi * w_clip;
            tile_lo[t] = raw_lo * w_clip;

            // Each tile covers 1/9 of the ROI, so sampling std-dev scales by 3x and by the
            // tile's own (nf, signal) variance factor (keeps dark FG tiles visible next to
            // bright backlit BG tiles).
            let scale_hi = ((nf * (nf + 2.0 * raw_hi)) / den_hi)
                .sqrt()
                .clamp(0.02, 4.0);
            let scale_lo = ((nf * (nf + 2.0 * raw_lo)) / den_lo)
                .sqrt()
                .clamp(0.02, 4.0);
            tile_sd_hi[t] = (3.0 * d.noise_sd_hi_est * scale_hi * w_clip).max(1e-12);
            tile_sd_lo[t] = (3.0 * d.noise_sd_lo_est * scale_lo * w_clip).max(1e-12);
        }
        Self {
            pulse: obs.commanded_pulse,
            z_um: f64::from(obs.commanded_pulse) * um_per_pulse,
            tile_hi,
            tile_lo,
            tile_sd_hi,
            tile_sd_lo,
            tile_clip: d.tile_clipped_frac,
            use_lo_only,
        }
    }

    /// Mean `(signal, sd)` across tiles set in `mask` for either `hi` or `lo` band.
    pub(crate) fn masked_band(&self, mask: u16, use_lo: bool) -> (f64, f64) {
        let mut s = 0.0;
        let mut v = 0.0;
        let mut cnt = 0usize;
        for t in 0..9 {
            if (mask & (1 << t)) == 0 {
                continue;
            }
            let (val, sd) = if use_lo {
                (self.tile_lo[t], self.tile_sd_lo[t])
            } else {
                (self.tile_hi[t], self.tile_sd_hi[t])
            };
            s += val;
            v += sd * sd;
            cnt += 1;
        }
        if cnt == 0 {
            return (0.0, 1.0);
        }
        let inv = 1.0 / (cnt as f64);
        (s * inv, (v.sqrt() * inv).max(1e-12))
    }
}

/// Inserts `pt` into `pts` sorted ascending by `pulse`, replacing an existing identical pulse.
pub(crate) fn insert_sorted(pts: &mut Vec<Cdaf2dPoint>, pt: Cdaf2dPoint) {
    match pts.binary_search_by_key(&pt.pulse, |p| p.pulse) {
        Ok(i) => pts[i] = pt,
        Err(i) => pts.insert(i, pt),
    }
}

/// Summary of 3x3 tile and pooled-ROI progress along a monotonic coarse sweep segment.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CoarseStatus {
    /// Tiles with a clear peak that has already dropped significantly past the peak.
    pub dropped: usize,
    /// Tiles whose low-band contrast is currently rising significantly.
    pub rising: usize,
    /// Tiles whose low-band contrast fell significantly from `prev` to `last`.
    pub falling: usize,
    /// Tiles that have shown meaningful focus-dependent prominence so far.
    pub active: usize,
    /// Tiles that have not dropped yet but still carry notable low-band signal at `last`.
    pub unpeaked_bright: usize,
    /// Tiles inside `focus_mask` that have peaked and dropped.
    pub focus_dropped: usize,
    /// Tiles inside `focus_mask` that are currently rising significantly.
    pub focus_rising: usize,
    /// Tiles inside `focus_mask` with meaningful focus-dependent prominence so far.
    pub focus_active: usize,
    /// Whether the pooled ROI (over `focus_mask`) has a clear peak that has dropped past the peak.
    pub roi_dropped: bool,
    /// Distance (`µm`) from the pooled-ROI peak to `last`.
    pub roi_past_um: f64,
    /// Whether the pooled-ROI peak sits strictly at `prefix[0]` (monotonically falling from start).
    pub roi_peak_at_start: bool,
    /// Maximum of pooled-ROI `(hi, lo)` prominence SNR across `prefix`.
    pub roi_prom_snr: f64,
    /// Maximum of pooled-ROI `(hi, lo)` peak-to-floor ratio across `prefix`.
    pub roi_ratio: f64,
    /// Number of samples in `prefix`.
    pub count: usize,
    /// Focus span (`µm`) from `prefix[0]` to `last`.
    pub span_um: f64,
}

/// Evaluates peak-drop, rising, and flat-curve status along `pts` in `[start_pulse, cur_pulse]`.
pub(crate) fn coarse_tile_status(
    pts: &[Cdaf2dPoint],
    start_pulse: i32,
    cur_pulse: i32,
    focus_mask: u16,
) -> CoarseStatus {
    let begin = pts.partition_point(|p| p.pulse < start_pulse);
    let end = pts.partition_point(|p| p.pulse <= cur_pulse);
    if begin >= end {
        return CoarseStatus::default();
    }
    let prefix = &pts[begin..end];
    if prefix.len() < 2 {
        return CoarseStatus {
            count: prefix.len(),
            ..CoarseStatus::default()
        };
    }
    let last = &prefix[prefix.len() - 1];
    let prev = &prefix[prefix.len() - 2];
    let mut st = CoarseStatus {
        count: prefix.len(),
        span_um: last.z_um - prefix[0].z_um,
        ..CoarseStatus::default()
    };

    let mask = if focus_mask != 0 {
        focus_mask
    } else {
        ALL_TILES_MASK
    };
    for t in 0..9 {
        let in_focus = (mask & (1 << t)) != 0;
        let mut tile_dropped = false;
        let mut tile_active = false;
        if prefix.len() >= 3 {
            for use_lo in [false, true] {
                let mut best_v = 0.0f64;
                let mut best_sd = 1e-12f64;
                let mut min_v = f64::INFINITY;
                let mut best_i = 0usize;
                for (i, p) in prefix.iter().enumerate() {
                    let (v, sd) = if use_lo {
                        (p.tile_lo[t], p.tile_sd_lo[t])
                    } else {
                        (p.tile_hi[t], p.tile_sd_hi[t])
                    };
                    if v > best_v {
                        best_v = v;
                        best_sd = sd;
                        best_i = i;
                    }
                    min_v = min_v.min(v);
                }
                let (lv, pv) = if use_lo {
                    (last.tile_lo[t], prev.tile_lo[t])
                } else {
                    (last.tile_hi[t], prev.tile_hi[t])
                };
                let prom = best_v - min_v;
                if prom >= 3.2 * best_sd && best_v >= 1.22 * (min_v + best_sd) {
                    tile_active = true;
                }
                let has_peak = prom >= 4.0 * best_sd && best_v >= 1.35 * (min_v + best_sd);
                let past_um = last.z_um - prefix[best_i].z_um;
                let two_step_drop = past_um >= 85.0 && pv <= 0.90 * best_v && lv < 0.78 * best_v;
                let strong_one_step =
                    past_um >= 65.0 && lv < 0.58 * best_v && (best_v - lv) >= 4.0 * best_sd;
                if has_peak && best_i + 1 < prefix.len() && (two_step_drop || strong_one_step) {
                    tile_dropped = true;
                }
            }
        }
        if tile_dropped {
            st.dropped += 1;
            if in_focus {
                st.focus_dropped += 1;
            }
        } else if last.tile_lo[t] >= 3.5 * last.tile_sd_lo[t] {
            st.unpeaked_bright += 1;
        }
        if tile_active {
            st.active += 1;
            if in_focus {
                st.focus_active += 1;
            }
        }
        let d_lo = last.tile_lo[t] - prev.tile_lo[t];
        let sd_diff = last.tile_sd_lo[t].hypot(prev.tile_sd_lo[t]);
        if d_lo > 2.2 * sd_diff && last.tile_lo[t] > prev.tile_lo[t] * 1.08 {
            st.rising += 1;
            if in_focus {
                st.focus_rising += 1;
            }
        } else if -d_lo > 2.0 * sd_diff && last.tile_lo[t] < prev.tile_lo[t] * 0.90 {
            st.falling += 1;
        }
    }

    let mut lo_peak_at_start = false;
    for use_lo in [true, false] {
        let mut best_v = 0.0f64;
        let mut best_sd = 1e-12f64;
        let mut min_v = f64::INFINITY;
        let mut best_i = 0usize;
        for (i, p) in prefix.iter().enumerate() {
            let (v, sd) = p.masked_band(mask, use_lo);
            if v > best_v {
                best_v = v;
                best_sd = sd;
                best_i = i;
            }
            min_v = min_v.min(v);
        }
        let prom_snr = (best_v - min_v).max(0.0) / best_sd;
        let ratio = best_v / (min_v + best_sd).max(1e-12);
        st.roi_prom_snr = st.roi_prom_snr.max(prom_snr);
        st.roi_ratio = st.roi_ratio.max(ratio);
        if use_lo && best_i == 0 && prom_snr >= 3.0 && ratio >= 1.15 {
            lo_peak_at_start = true;
        }
        if prefix.len() >= 3 && best_i + 1 < prefix.len() {
            let (lv, _) = last.masked_band(mask, use_lo);
            let past_um = last.z_um - prefix[best_i].z_um;
            if prom_snr >= 6.0
                && ratio >= 1.25
                && past_um >= 85.0
                && lv < 0.72 * best_v
                && (best_v - lv) >= 4.0 * best_sd
            {
                st.roi_dropped = true;
                st.roi_past_um = st.roi_past_um.max(past_um);
            }
        }
    }
    st.roi_peak_at_start = lo_peak_at_start;
    st
}

/// Returns `(max_prom_snr, max_peak_snr)` over `mask` across `hi` and `lo` bands.
pub(crate) fn masked_peak_snr(pts: &[Cdaf2dPoint], mask: u16) -> (f64, f64) {
    let mut max_prom = 0.0f64;
    let mut max_peak = 0.0f64;
    for use_lo in [false, true] {
        let mut best_v = 0.0f64;
        let mut best_sd = 1e-12f64;
        let mut min_v = f64::INFINITY;
        for p in pts {
            let (v, sd) = p.masked_band(mask, use_lo);
            if v > best_v {
                best_v = v;
                best_sd = sd;
            }
            min_v = min_v.min(v);
        }
        max_prom = max_prom.max((best_v - min_v).max(0.0) / best_sd);
        max_peak = max_peak.max(best_v / best_sd);
    }
    (max_prom, max_peak)
}

/// Selected coarse near-subject depth cluster and its contributing 3x3 tile bitmask.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TileCluster {
    pub z_um: f64,
    pub mask: u16,
}

/// Parameters for [`select_near_tile_cluster`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct ClusterParams {
    pub cluster_gap_um: f64,
    pub fg_lambda: f64,
    pub dz_crit: f64,
    pub z_cap_um: f64,
    pub max_clipped_frac: f64,
    pub min_tile_snr: f64,
    /// Optional strict-subset 3x3 subject-priority bitmask from `SubjectHint` (`0` = inactive).
    pub subject_mask: u16,
}

#[derive(Clone, Copy)]
struct TilePeak {
    tile: usize,
    z_um: f64,
    snr: f64,
    clipped: bool,
    at_right_edge: bool,
}

fn quad_peak_3(x0: f64, y0: f64, x1: f64, y1: f64, x2: f64, y2: f64) -> Option<f64> {
    let h1 = x1 - x0;
    let h2 = x2 - x1;
    if h1 <= 1e-6 || h2 <= 1e-6 {
        return None;
    }
    let s1 = (y1 - y0) / h1;
    let s2 = (y2 - y1) / h2;
    let a = (s2 - s1) / (h1 + h2);
    if a >= -1e-18 {
        return None;
    }
    let zp = 0.5 * (x0 + x1) - s1 / (2.0 * a);
    Some(zp.clamp(x0, x2))
}

fn tile_peak_for_band(pts: &[Cdaf2dPoint], t: usize, use_lo: bool) -> (usize, f64, f64, f64) {
    let mut best_i = 0usize;
    let mut best_v = -1.0f64;
    let mut best_sd = 1e-12f64;
    let mut min_v = f64::INFINITY;
    for (i, p) in pts.iter().enumerate() {
        let (v, sd) = if use_lo {
            (p.tile_lo[t], p.tile_sd_lo[t])
        } else {
            (p.tile_hi[t], p.tile_sd_hi[t])
        };
        if v > best_v {
            best_v = v;
            best_sd = sd;
            best_i = i;
        }
        min_v = min_v.min(v);
    }
    let prom = (best_v - min_v).max(0.0);
    let snr = prom / best_sd;
    let ratio = best_v / (min_v + best_sd).max(1e-12);
    let z_est = if best_i > 0 && best_i + 1 < pts.len() {
        let v = |idx: usize| {
            if use_lo {
                pts[idx].tile_lo[t]
            } else {
                pts[idx].tile_hi[t]
            }
        };
        quad_peak_3(
            pts[best_i - 1].z_um,
            v(best_i - 1),
            pts[best_i].z_um,
            v(best_i),
            pts[best_i + 1].z_um,
            v(best_i + 1),
        )
        .unwrap_or(pts[best_i].z_um)
    } else {
        pts[best_i].z_um
    };
    (best_i, z_est, snr, ratio)
}

/// Selects the winning near-subject 3x3 tile cluster using saturating-SNR closest-subject
/// weighting (matching `CandidateController::fuse_pdaf`), preferring unclipped tiles when
/// available and falling back to whole-ROI `lo` band in extreme low light.
pub(crate) fn select_near_tile_cluster(
    pts: &[Cdaf2dPoint],
    cp: &ClusterParams,
) -> Option<TileCluster> {
    if pts.len() < 2 {
        return None;
    }
    let mut peaks = [TilePeak {
        tile: 0,
        z_um: 0.0,
        snr: 0.0,
        clipped: false,
        at_right_edge: false,
    }; 9];
    let mut n = 0usize;
    let mut n_unclipped = 0usize;

    for t in 0..9 {
        let (hi_i, hi_z, hi_snr, hi_rat) = tile_peak_for_band(pts, t, false);
        let (lo_i, lo_z, lo_snr, lo_rat) = tile_peak_for_band(pts, t, true);
        // Prefer hi-band when clearly resolved (sharper FG/BG separation), else wide lo-band.
        // At high SNR, require a stronger peak/floor ratio so minor pillbox J_1 sidelobes or
        // nearly flat tiles cannot masquerade as a nearer foreground plane.
        let hi_min_rat = if hi_snr >= 12.0 { 1.55 } else { 1.25 };
        let lo_min_rat = if lo_snr >= 12.0 { 1.40 } else { 1.20 };
        let (bi, z_um, snr, rat, min_rat) =
            if hi_snr >= cp.min_tile_snr.max(5.0) && hi_rat >= hi_min_rat {
                (hi_i, hi_z, hi_snr, hi_rat, hi_min_rat)
            } else {
                (lo_i, lo_z, lo_snr, lo_rat, lo_min_rat)
            };
        if snr >= cp.min_tile_snr && rat >= min_rat {
            let clipped = pts[bi].tile_clip[t] > cp.max_clipped_frac;
            if !clipped {
                n_unclipped += 1;
            }
            peaks[n] = TilePeak {
                tile: t,
                z_um,
                snr,
                clipped,
                at_right_edge: pts.len() >= 3 && bi + 1 == pts.len(),
            };
            n += 1;
        }
    }

    // Filter out heavily clipped specular tiles if >= 2 unclipped tiles have real peaks.
    let mut filt = [peaks[0]; 9];
    let mut nf = 0usize;
    for &pk in &peaks[..n] {
        if n_unclipped >= 2 && pk.clipped {
            continue;
        }
        filt[nf] = pk;
        nf += 1;
    }

    // When a strict-subset SubjectHint mask is active, prefer subject-tile peaks so surrounding
    // busy background (or non-subject foreground distractor) tiles cannot hijack focus; fall back
    // cleanly to all-tile clustering only when the subject tiles carry no resolvable peak.
    let subj_mask = if cp.subject_mask != 0 && cp.subject_mask != ALL_TILES_MASK {
        cp.subject_mask & ALL_TILES_MASK
    } else {
        0
    };
    if subj_mask != 0 {
        let mut subj = [peaks[0]; 9];
        let mut ns = 0usize;
        for &pk in &filt[..nf] {
            if (subj_mask & (1 << pk.tile)) != 0 {
                subj[ns] = pk;
                ns += 1;
            }
        }
        if ns >= 2 {
            if let Some(cl) = cluster_tile_peaks(&mut subj[..ns], cp) {
                return Some(cl);
            }
            if let Some(cl) = pooled_mask_peak(pts, subj_mask, cp.min_tile_snr, 1.20) {
                return Some(cl);
            }
        } else if ns == 1
            && !subj[0].at_right_edge
            && subj[0].snr >= cp.min_tile_snr.max(5.0)
            && subj_mask.count_ones() <= 4
        {
            return Some(TileCluster {
                z_um: subj[0].z_um,
                mask: 1 << subj[0].tile,
            });
        } else if let Some(cl) = pooled_mask_peak(pts, subj_mask, cp.min_tile_snr, 1.20) {
            return Some(cl);
        }
    }

    if nf >= 2 {
        if let Some(cl) = cluster_tile_peaks(&mut filt[..nf], cp) {
            return Some(cl);
        }
    }

    // Whole-ROI fallback for very dim/low-contrast scenes where individual tiles are < threshold
    // but pooling all 9 tiles gains 3x SNR.
    pooled_mask_peak(pts, ALL_TILES_MASK, cp.min_tile_snr, 1.15)
}

fn cluster_tile_peaks(slice: &mut [TilePeak], cp: &ClusterParams) -> Option<TileCluster> {
    let nf = slice.len();
    slice.sort_by(|a, b| a.z_um.total_cmp(&b.z_um));
    let mut best_u = -1.0;
    let mut best_tier = 0u8;
    let mut best = None;
    let mut i = 0;
    while i < nf {
        let mut j = i + 1;
        while j < nf && (slice[j].z_um - slice[j - 1].z_um) <= cp.cluster_gap_um {
            j += 1;
        }
        let cl = &slice[i..j];
        let cnt = cl.len();
        let is_multi = cnt >= 2;
        let has_interior = cl.iter().any(|pk| !pk.at_right_edge);
        // Tier 2: >= 2-tile cluster with at least one non-right-edge peak (prevents bloated
        // bokeh/sidelobe drift at the near sweep boundary from hijacking via large fg_boost).
        // Tier 1: >= 2-tile cluster sitting solely on the rightmost sampled pulse.
        // Tier 0: lone single tile (never overrides any >= 2-tile coherent cluster).
        let tier = match (is_multi, has_interior) {
            (true, true) => 2,
            (true, false) => 1,
            (false, _) => 0,
        };
        let mut z_sum = 0.0;
        let mut w_sum = 0.0;
        let mut snr_sq = 0.0;
        let mut mask = 0u16;
        for pk in cl {
            // Saturating weight prevents one super-busy tile from skewing the cluster mean.
            let w = pk.snr.min(20.0);
            z_sum += w * pk.z_um;
            w_sum += w;
            snr_sq += pk.snr * pk.snr;
            mask |= 1 << pk.tile;
        }
        let z_g = z_sum / w_sum.max(1e-9);
        let s_g = snr_sq.sqrt();
        let sat = 1.0 - (-(s_g / 6.0).powi(2)).exp();
        let fg_boost = 1.0 + cp.fg_lambda * (z_g.min(cp.z_cap_um) / cp.dz_crit.max(1.0));
        let u = sat * fg_boost;
        if tier > best_tier || (tier == best_tier && u > best_u) {
            best_tier = tier;
            best_u = u;
            best = Some(TileCluster { z_um: z_g, mask });
        }
        i = j;
    }
    if best_tier >= 1 {
        best
    } else {
        None
    }
}

fn pooled_mask_peak(
    pts: &[Cdaf2dPoint],
    mask: u16,
    min_snr: f64,
    min_ratio: f64,
) -> Option<TileCluster> {
    for use_lo in [true, false] {
        let mut best_i = 0usize;
        let mut best_v = -1.0f64;
        let mut best_sd = 1e-12f64;
        let mut min_v = f64::INFINITY;
        for (i, p) in pts.iter().enumerate() {
            let (v, sd) = p.masked_band(mask, use_lo);
            if v > best_v {
                best_v = v;
                best_sd = sd;
                best_i = i;
            }
            min_v = min_v.min(v);
        }
        if (best_v - min_v) >= min_snr * best_sd && best_v >= min_ratio * (min_v + best_sd) {
            return Some(TileCluster {
                z_um: pts[best_i].z_um,
                mask,
            });
        }
    }
    None
}

/// Parameters for [`fit_masked_peak`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct PeakFitParams {
    pub mask: u16,
    pub win_lo_pulse: i32,
    pub win_hi_pulse: i32,
    pub lo_bound_pulse: i32,
    pub min_peak_snr: f64,
    pub max_bracket_step_um: f64,
    pub max_bracket_step_lo_um: f64,
    pub max_edge_step_um: f64,
    pub um_per_pulse: f64,
}

/// Fits a verified sub-step CDAF peak over `mask` within `[win_lo_pulse, win_hi_pulse]`,
/// preferring `hi` band and falling back to `lo` band in dim light or under gyro shake.
pub(crate) fn fit_masked_peak(pts: &[Cdaf2dPoint], fp: &PeakFitParams) -> Option<i32> {
    if pts.len() < 3 {
        return None;
    }
    let any_lo_only = pts
        .iter()
        .any(|p| p.pulse >= fp.win_lo_pulse && p.pulse <= fp.win_hi_pulse && p.use_lo_only);
    let bands: &[bool] = if any_lo_only { &[true] } else { &[false, true] };

    for &use_lo in bands {
        let mut g_min = f64::INFINITY;
        let mut g_max = 0.0f64;
        let mut best_i = None;
        let mut best_v = -1.0f64;
        let mut best_sd = 1e-12f64;
        for (i, p) in pts.iter().enumerate() {
            let (v, sd) = p.masked_band(fp.mask, use_lo);
            g_min = g_min.min(v);
            g_max = g_max.max(v);
            if p.pulse >= fp.win_lo_pulse && p.pulse <= fp.win_hi_pulse && v > best_v {
                best_v = v;
                best_sd = sd;
                best_i = Some(i);
            }
        }
        let Some(bi) = best_i else { continue };
        let prom = best_v - g_min;
        let prom_snr = prom / best_sd;
        // At high SNR, require a stronger peak/floor ratio so minor pillbox J_1 sidelobes or
        // nearly flat high-contrast ripples cannot pass as a real focus peak.
        let min_ratio = if prom_snr >= 15.0 {
            if use_lo {
                1.28
            } else {
                1.38
            }
        } else if use_lo {
            1.18
        } else {
            1.22
        };
        if prom_snr < fp.min_peak_snr || best_v < g_min * min_ratio || best_v < 0.85 * g_max {
            continue;
        }

        let max_step = if use_lo {
            fp.max_bracket_step_lo_um
        } else {
            fp.max_bracket_step_um
        };
        // Infinity-boundary peak (e.g. 15-25 m subject sitting near pulse 0..2).
        // Strictly capped at `max_edge_step_um` so a wide coarse step cannot snap a ~35-65 um
        // subject onto pulse 0; when `v1` is close to `v0`, refine via 3-point log-Gaussian.
        if bi == 0 && pts[0].pulse == fp.lo_bound_pulse {
            let (v1, sd1) = pts[1].masked_band(fp.mask, use_lo);
            let (v2, _) = pts[2].masked_band(fp.mask, use_lo);
            let h = pts[1].z_um - pts[0].z_um;
            if h <= fp.max_edge_step_um
                && best_v > v1 + 1.5 * best_sd.hypot(sd1)
                && v2 <= 0.90 * best_v
            {
                let eps = (0.05 * best_v).max(1e-12);
                let mid = 0.5 * (pts[0].z_um + pts[1].z_um);
                let z_est = if v1 >= 0.72 * best_v && v2 > eps {
                    quad_peak_3(
                        pts[0].z_um,
                        best_v.ln(),
                        pts[1].z_um,
                        v1.ln(),
                        pts[2].z_um,
                        v2.ln(),
                    )
                    .map_or(
                        if v1 >= 0.88 * best_v {
                            0.7 * mid
                        } else {
                            pts[0].z_um
                        },
                        |z| z.clamp(pts[0].z_um, mid),
                    )
                } else {
                    pts[0].z_um
                };
                return Some((z_est / fp.um_per_pulse).round() as i32);
            }
            continue;
        }

        if bi == 0 || bi + 1 >= pts.len() {
            continue;
        }
        let p0 = &pts[bi - 1];
        let p1 = &pts[bi];
        let p2 = &pts[bi + 1];
        let h1 = p1.z_um - p0.z_um;
        let h2 = p2.z_um - p1.z_um;
        if h1 > max_step || h2 > max_step {
            continue;
        }
        let wide_lo = use_lo && (h1 > fp.max_bracket_step_um || h2 > fp.max_bracket_step_um);
        if wide_lo && (prom_snr < 1.15 * fp.min_peak_snr || best_v < g_min * 1.28) {
            continue;
        }
        let (v0, _) = p0.masked_band(fp.mask, use_lo);
        let (v2, _) = p2.masked_band(fp.mask, use_lo);
        if !(best_v > v0 && best_v > v2) {
            continue;
        }
        // Require both a statistically clear and a relative drop within 2 steps so high-SNR
        // sub-percent ripples and half-dropped broad lo-band shoulders are rejected.
        let min_left = pts[..bi]
            .iter()
            .rev()
            .take(2)
            .map(|p| p.masked_band(fp.mask, use_lo).0)
            .fold(f64::INFINITY, f64::min);
        let min_right = pts[bi + 1..]
            .iter()
            .take(2)
            .map(|p| p.masked_band(fp.mask, use_lo).0)
            .fold(f64::INFINITY, f64::min);
        let drop_req = 2.5 * best_sd;
        let (rel_left, rel_right) = if wide_lo {
            (0.92, 0.86)
        } else if use_lo {
            (0.96, 0.93)
        } else {
            (0.94, 0.90)
        };
        if (best_v - min_left) < drop_req * 0.5
            || (best_v - min_right) < drop_req
            || min_left > rel_left * best_v
            || min_right > rel_right * best_v
        {
            continue;
        }

        let eps = (0.05 * best_v).max(1e-12);
        let z_peak = if v0 > eps && v2 > eps {
            quad_peak_3(p0.z_um, v0.ln(), p1.z_um, best_v.ln(), p2.z_um, v2.ln())
        } else {
            quad_peak_3(p0.z_um, v0, p1.z_um, best_v, p2.z_um, v2)
        }
        .unwrap_or(p1.z_um);
        return Some((z_peak / fp.um_per_pulse).round() as i32);
    }
    None
}
