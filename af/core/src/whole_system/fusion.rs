//! Stage 3 — Camera-agnostic `#![no_std]` zero-heap mask-filtered cooperative optical observation
//! fusion:
//!
//! - [`MaskWeights`], [`reduce_masked_phase`], [`reduce_masked_contrast`], and
//!   [`estimate_two_frame_masked_dfd`]: weights per-cell phase & multi-band H/V contrast strictly
//!   by `subject_weight * (1 - obstacle_ignore)` across `16×16` fine pixel grids and arbitrary
//!   `R×C <= 16×16` hardware ISP sub-tile grids, with confidence-weighted outlier trimming and
//!   graceful low-effective-area fallback (zero division by zero; never trusts a single noisy cell).
//! - [`MultiPeakPhaseObs`] & [`resolve_multi_peak_phase`]: handles up to `3` candidate correlation
//!   peaks plus peak width/wide-bump/saturation — never averages separated peaks, blocks false green
//!   confirmation while secondary-peak posterior mass exceeds threshold, requests a disambiguating
//!   2-frame-blur/contrast probe, and applies a backlash-safe damped (`~85–90%`) first jump on
//!   wide-bump extreme-defocus reads for overshoot-free, reversal-free 2-move locks.
//! - [`CrossZonePhaseAnchor`] & [`fuse_cross_zone_anchors`], [`ReframeMemory`], and
//!   [`SizeDistanceBackup`]: fuses up to `K = 4` borrowed inner-PDAF anchors with heavy-tailed
//!   Student-t/Cauchy outlier rejection, carries reframed track distance with exact rectilinear
//!   `reframe_cosine` projection & time-growing uncertainty (flushed instantly on whip-pan or
//!   track-ID change), and applies coarse apparent-size distance backup strictly as a wide
//!   heavy-tailed prior guiding blind first jumps without overriding sharp optical reads.
//! - [`CooperativeOpticalFuser`]: unified per-frame Stage-3 belief fuser keeping direct phase,
//!   borrowed cross-zone phase, masked contrast/2-frame-blur, reframe memory, and size backup in
//!   strictly separated, non-double-counted channels.

#![forbid(unsafe_code)]

use crate::bayes::{
    gauss_central_prob, lorentz_peak_um, student_t4_central_prob, student_t4_two_sided_tail,
    GYRO_PAN_GATE_RAD_S,
};
#[cfg(not(feature = "std"))]
use crate::math::FloatExt;
use crate::math::{exp_f64, ln_f64};
use crate::profile::{CameraProfile, LensSpec};
use crate::types::{
    CdafDetail, CdafSample, PdafZoneSample, NOMINAL_CDAF_SIGMA_HI_UM, NOMINAL_CDAF_SIGMA_LO_UM,
};
use serde::{Deserialize, Serialize};

use super::{
    clamp_ordered, distance_m_from_extension_um, project_extension_by_depth_ratio,
    safe_critical_half_dof_um, safe_extension_um, safe_f_number, safe_normal_stroke_um,
    safe_standard_half_dof_um, TrackStatus,
};

/// Maximum rows or columns in [`MaskWeights`] (`16`, matching Stage-2 `SubjectMaskGrid` and
/// `TileMaskProjection`).
pub const MASK_GRID_MAX_SIDE: usize = 16;
/// Maximum cell capacity in [`MaskWeights`] (`16 * 16 = 256`).
pub const MASK_GRID_MAX_CELLS: usize = MASK_GRID_MAX_SIDE * MASK_GRID_MAX_SIDE;
/// Maximum candidate phase correlation peaks evaluated per frame.
pub const MAX_PHASE_PEAKS: usize = 3;
/// Maximum cross-zone inner-PDAF anchors fused per frame (`K = 4`).
pub const MAX_CROSS_ZONE_ANCHORS: usize = 4;
/// Maximum stationary steady-hold dark-frame masked-phase samples stacked.
pub const MAX_MASKED_DARK_STACK: u8 = 4;
/// Maximum masked through-focus contrast poses retained per episode (zero heap).
const MAX_MASKED_CDAF_POSES: usize = 16;

/// Dual Q8 (`0..=255`) `(subject_weight, obstacle_ignore)` mask grid supporting both `16×16` fine
/// ROI pixel masks and arbitrary `R×C <= 16×16` hardware ISP sub-tile grids (zero heap).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaskWeights {
    rows: u8,
    cols: u8,
    /// Row-major `0..=255` target-subject weights (`[r * cols + c]`).
    pub subject_weight: [u8; MASK_GRID_MAX_CELLS],
    /// Row-major `0..=255` foreground-obstacle/clutter ignore weights (`[r * cols + c]`).
    pub obstacle_ignore: [u8; MASK_GRID_MAX_CELLS],
}

impl Default for MaskWeights {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl MaskWeights {
    /// Empty `0×0` mask (triggers graceful [`MaskSupportStatus::EmptyGrid`] fallback).
    pub const EMPTY: Self = Self {
        rows: 0,
        cols: 0,
        subject_weight: [0; MASK_GRID_MAX_CELLS],
        obstacle_ignore: [0; MASK_GRID_MAX_CELLS],
    };

    /// Constructs a `16×16` fine ROI pixel mask directly from Stage-2 Q8 weight arrays.
    #[inline]
    pub const fn fine_16x16(
        subject_weight: [u8; MASK_GRID_MAX_CELLS],
        obstacle_ignore: [u8; MASK_GRID_MAX_CELLS],
    ) -> Self {
        Self {
            rows: MASK_GRID_MAX_SIDE as u8,
            cols: MASK_GRID_MAX_SIDE as u8,
            subject_weight,
            obstacle_ignore,
        }
    }

    /// Constructs an `R×C` (`1 <= R, C <= 16`) sub-tile mask from row-major Q8 slices.
    pub fn from_grid(rows: u8, cols: u8, subject: &[u8], obstacle: &[u8]) -> Option<Self> {
        let r = rows as usize;
        let c = cols as usize;
        if r == 0 || c == 0 || r > MASK_GRID_MAX_SIDE || c > MASK_GRID_MAX_SIDE {
            return None;
        }
        let n = r * c;
        if subject.len() < n || obstacle.len() < n {
            return None;
        }
        let mut sw = [0u8; MASK_GRID_MAX_CELLS];
        let mut oi = [0u8; MASK_GRID_MAX_CELLS];
        sw[..n].copy_from_slice(&subject[..n]);
        oi[..n].copy_from_slice(&obstacle[..n]);
        Some(Self {
            rows,
            cols,
            subject_weight: sw,
            obstacle_ignore: oi,
        })
    }

    #[inline]
    pub const fn rows(&self) -> u8 {
        self.rows
    }

    #[inline]
    pub const fn cols(&self) -> u8 {
        self.cols
    }

    #[inline]
    pub const fn cell_count(&self) -> usize {
        let r = self.rows as usize;
        let c = self.cols as usize;
        if r > MASK_GRID_MAX_SIDE || c > MASK_GRID_MAX_SIDE {
            0
        } else {
            r * c
        }
    }

    /// Exact normalized effective weight `s * (1 - o)` in `[0.0, 1.0]` for linear cell `idx`,
    /// where `s = subject_weight / 255` and `o = obstacle_ignore / 255`.
    #[inline]
    pub fn effective_weight(&self, idx: usize) -> f64 {
        if idx >= self.cell_count() {
            return 0.0;
        }
        let s = f64::from(self.subject_weight[idx]) / 255.0;
        let o = f64::from(self.obstacle_ignore[idx]) / 255.0;
        (s * (1.0 - o)).clamp(0.0, 1.0)
    }

    /// Returns `(sum_weight, kish_effective_cells, effective_area_fraction)` with zero division on
    /// empty or all-ignored masks.
    pub fn support_stats(&self) -> (f64, f64, f64) {
        let n = self.cell_count();
        if n == 0 {
            return (0.0, 0.0, 0.0);
        }
        let mut sum_w = 0.0_f64;
        let mut sum_w2 = 0.0_f64;
        for i in 0..n {
            let w = self.effective_weight(i);
            sum_w += w;
            sum_w2 += w * w;
        }
        let n_eff = if sum_w2 > 1e-18 {
            (sum_w * sum_w) / sum_w2
        } else {
            0.0
        };
        let area = (sum_w / (n as f64)).clamp(0.0, 1.0);
        (sum_w, n_eff, area)
    }

    /// Projects this mask onto a target `dst_rows × dst_cols` (`1..=16`) hardware ISP sub-tile
    /// grid by exact area-weighted integration, preserving `subject_weight * (1 - obstacle_ignore)`
    /// on partially occluded tiles.
    pub fn project_to_tiles(&self, dst_rows: u8, dst_cols: u8) -> Option<Self> {
        let sr = self.rows as usize;
        let sc = self.cols as usize;
        let dr = dst_rows as usize;
        let dc = dst_cols as usize;
        if sr == 0
            || sc == 0
            || sr > MASK_GRID_MAX_SIDE
            || sc > MASK_GRID_MAX_SIDE
            || dr == 0
            || dc == 0
            || dr > MASK_GRID_MAX_SIDE
            || dc > MASK_GRID_MAX_SIDE
        {
            return None;
        }
        let mut sw = [0u8; MASK_GRID_MAX_CELLS];
        let mut oi = [0u8; MASK_GRID_MAX_CELLS];
        // Exact integer coordinate grid of LCM-free size `sr * dr` by `sc * dc`.
        let cell_area = (sr * sc) as f64;
        for tr in 0..dr {
            let ty0 = tr * sr;
            let ty1 = (tr + 1) * sr;
            for tc in 0..dc {
                let tx0 = tc * sc;
                let tx1 = (tc + 1) * sc;
                let mut acc_s = 0.0_f64;
                let mut acc_eff = 0.0_f64;
                let mut acc_o = 0.0_f64;
                for r in 0..sr {
                    let sy0 = r * dr;
                    let sy1 = (r + 1) * dr;
                    let oy = sy1.min(ty1).saturating_sub(sy0.max(ty0));
                    if oy == 0 {
                        continue;
                    }
                    for c in 0..sc {
                        let sx0 = c * dc;
                        let sx1 = (c + 1) * dc;
                        let ox = sx1.min(tx1).saturating_sub(sx0.max(tx0));
                        if ox == 0 {
                            continue;
                        }
                        let area = (ox * oy) as f64;
                        let idx = r * sc + c;
                        let s = f64::from(self.subject_weight[idx]) / 255.0;
                        let o = f64::from(self.obstacle_ignore[idx]) / 255.0;
                        acc_s += area * s;
                        acc_eff += area * s * (1.0 - o);
                        acc_o += area * o;
                    }
                }
                let mean_s = (acc_s / cell_area).clamp(0.0, 1.0);
                let mean_eff = (acc_eff / cell_area).clamp(0.0, mean_s);
                // Preserve exact `mean_s * (1 - eff_o) == mean_eff` whenever subject is present,
                // and take `max` with area obstacle coverage so obstacle-heavy border tiles keep
                // high ignore weight.
                let eff_o = if mean_s > 1e-4 {
                    (1.0 - mean_eff / mean_s)
                        .max(acc_o / cell_area)
                        .clamp(0.0, 1.0)
                } else {
                    (acc_o / cell_area).clamp(0.0, 1.0)
                };
                let dst_idx = tr * dc + tc;
                sw[dst_idx] = (mean_s * 255.0).round().clamp(0.0, 255.0) as u8;
                oi[dst_idx] = (eff_o * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
        Some(Self {
            rows: dst_rows,
            cols: dst_cols,
            subject_weight: sw,
            obstacle_ignore: oi,
        })
    }
}

/// Mask support / fallback outcome for [`reduce_masked_phase`] and [`reduce_masked_contrast`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaskSupportStatus {
    /// Sufficient clean subject support after obstacle exclusion and outlier trimming.
    Ok,
    /// Mask had `0×0` dimensions.
    EmptyGrid,
    /// Observation slice had fewer entries than `mask.rows() * mask.cols()`.
    DimensionMismatch,
    /// Clean subject support (`sum(s * (1 - o))` or effective cell count) fell below minimum
    /// threshold (e.g. all-zero, all-obstacle, or a single isolated noisy pixel).
    InsufficientEffectiveArea,
    /// Cells had mask support but lacked valid finite optical measurements (e.g. outside PDAF
    /// zone, pure horizontal stripes, saturated, or below confidence floor).
    LowSignalQuality,
}

/// Per-cell phase observation input (matches a fine `16×16` cell or `R×C` ISP PDAF sub-tile).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PhaseCellObs {
    /// Signed defocus estimate `z_target - z_lens` (`µm`, positive = focus nearer).
    pub defocus_um: f64,
    /// Estimated 1-sigma measurement uncertainty (`µm`, strictly positive).
    pub sigma_um: f64,
    /// Normalized correlation confidence in `[0.0, 1.0]`.
    pub confidence: f64,
    /// Primary-to-secondary peak ratio (`>= 1.0`; low on repeating periodic stripes).
    pub pkr: f64,
    /// Fraction of horizontal (1D-PDAF-visible) gradient energy in `[0.0, 1.0]`.
    pub hv_ratio: f64,
    /// Fraction of ADC-clipped pixels in `[0.0, 1.0]`.
    pub clipped_fraction: f64,
    /// Whether this cell falls inside active hardware PDAF coverage.
    pub in_pdaf_region: bool,
}

impl PhaseCellObs {
    /// Disabled / non-PDAF cell sentinel.
    pub const INVALID: Self = Self {
        defocus_um: 0.0,
        sigma_um: 0.0,
        confidence: 0.0,
        pkr: 1.0,
        hv_ratio: 0.0,
        clipped_fraction: 0.0,
        in_pdaf_region: false,
    };

    /// Clean valid PDAF cell constructor.
    pub const fn new(defocus_um: f64, sigma_um: f64, confidence: f64) -> Self {
        Self {
            defocus_um,
            sigma_um,
            confidence,
            pkr: 2.5,
            hv_ratio: 0.7,
            clipped_fraction: 0.0,
            in_pdaf_region: true,
        }
    }

    /// Converts an existing [`PdafZoneSample`] into a [`PhaseCellObs`].
    #[inline]
    pub const fn from_pdaf_zone(z: &PdafZoneSample) -> Self {
        Self {
            defocus_um: z.phase_defocus_um,
            sigma_um: z.sigma_um,
            confidence: z.confidence,
            pkr: z.pkr,
            hv_ratio: z.hv_ratio,
            clipped_fraction: z.clipped_fraction,
            in_pdaf_region: z.in_pdaf_region,
        }
    }
}

/// Per-cell multi-band directional contrast observation (`16×16` fine or `R×C` hardware sub-tile).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ContrastCellObs {
    /// Horizontal-gradient high-frequency focus value (`>= 0`).
    pub fv_hi_h: f64,
    /// Vertical-gradient high-frequency focus value (`>= 0`, sensitive to horizontal lines).
    pub fv_hi_v: f64,
    /// Horizontal-gradient low-frequency focus value (`>= 0`, wider DfD capture basin).
    pub fv_lo_h: f64,
    /// Vertical-gradient low-frequency focus value (`>= 0`).
    pub fv_lo_v: f64,
    /// Cell mean normalized luminance in `[0.0, 1.0]`.
    pub luma: f64,
    /// Additive high-band shot/read noise floor estimate (`>= 0`).
    pub noise_floor_hi: f64,
    /// Additive low-band shot/read noise floor estimate (`>= 0`).
    pub noise_floor_lo: f64,
    /// Fraction of ADC-saturated pixels in `[0.0, 1.0]`.
    pub clipped_fraction: f64,
}

impl ContrastCellObs {
    /// Constructs an isotropic cell splitting `(fv_hi, fv_lo)` evenly across H and V gradients.
    pub const fn isotropic(fv_hi: f64, fv_lo: f64, luma: f64, noise_floor: f64) -> Self {
        Self {
            fv_hi_h: 0.5 * fv_hi,
            fv_hi_v: 0.5 * fv_hi,
            fv_lo_h: 0.5 * fv_lo,
            fv_lo_v: 0.5 * fv_lo,
            luma,
            noise_floor_hi: noise_floor,
            noise_floor_lo: noise_floor,
            clipped_fraction: 0.0,
        }
    }

    /// Expands a 3×3 [`CdafDetail`] + ROI luma into 9 row-major contrast cells.
    pub fn from_cdaf_detail_3x3(detail: &CdafDetail, roi_luma: f64) -> [Self; 9] {
        let tot_hi = (detail.fv_hi_h + detail.fv_hi_v).max(1e-12);
        let h_frac_hi = if tot_hi.is_finite() && detail.fv_hi_h.is_finite() {
            (detail.fv_hi_h / tot_hi).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let tot_lo = (detail.fv_lo_h + detail.fv_lo_v).max(1e-12);
        let h_frac_lo = if tot_lo.is_finite() && detail.fv_lo_h.is_finite() {
            (detail.fv_lo_h / tot_lo).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let luma = if roi_luma.is_finite() {
            roi_luma.clamp(0.0, 1.0)
        } else {
            0.0
        };
        core::array::from_fn(|i| {
            let hi = detail.tile_fv_hi[i];
            let lo = detail.tile_fv_lo[i];
            let nf = detail.tile_noise_floor[i];
            Self {
                fv_hi_h: hi * h_frac_hi,
                fv_hi_v: hi * (1.0 - h_frac_hi),
                fv_lo_h: lo * h_frac_lo,
                fv_lo_v: lo * (1.0 - h_frac_lo),
                luma,
                noise_floor_hi: nf,
                noise_floor_lo: nf,
                clipped_fraction: detail.tile_clipped_frac[i],
            }
        })
    }
}

/// Candidate phase correlation peak for [`MultiPeakPhaseObs`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PhasePeakCandidate {
    /// Signed defocus `z_peak - z_lens` (`µm`, positive = drive nearer).
    pub defocus_um: f64,
    /// Estimated 1-sigma local peak uncertainty (`µm`, strictly positive).
    pub sigma_um: f64,
    /// Relative correlation peak height / likelihood weight (`> 0`).
    pub peak_score: f64,
    /// Agreement with high-weight subject-mask pixels in `[0.0, 1.0]` (`1.0` when uniform across
    /// subject mask as on periodic stripes; low on background/obstacle bleed peaks).
    pub mask_affinity: f64,
}

impl PhasePeakCandidate {
    pub const ZERO: Self = Self {
        defocus_um: 0.0,
        sigma_um: 0.0,
        peak_score: 0.0,
        mask_affinity: 0.0,
    };

    pub const fn new(defocus_um: f64, sigma_um: f64, peak_score: f64, mask_affinity: f64) -> Self {
        Self {
            defocus_um,
            sigma_um,
            peak_score,
            mask_affinity,
        }
    }
}

/// Result of [`reduce_masked_phase`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MaskedPhaseReduction {
    /// `true` iff clean masked subject support and inlier phase quality passed all gates.
    pub valid: bool,
    /// Support / fallback status (never panics or returns NaN when `!valid`).
    pub status: MaskSupportStatus,
    /// Outlier-trimmed, mask- and precision-weighted signed defocus (`µm`).
    pub defocus_um: f64,
    /// Calibrated 1-sigma uncertainty (`µm`), including trimmed inter-cell dispersion.
    pub sigma_um: f64,
    /// Effective subject-masked phase confidence in `[0.0, 1.0]`.
    pub confidence: f64,
    /// Kish effective count of contributing clean subject cells (`>= 0`).
    pub effective_cells: f64,
    /// Fraction of grid area covered by valid clean subject weight (`[0.0, 1.0]`).
    pub effective_area_frac: f64,
    /// Number of retained inlier cells.
    pub inlier_cells: u16,
    /// Number of masked cells rejected by confidence-weighted outlier trimming.
    pub trimmed_cells: u16,
    /// Fraction of masked precision weight removed as outliers (`[0.0, 1.0]`).
    pub trimmed_weight_frac: f64,
    /// Mask-weighted horizontal gradient fraction (`[0.0, 1.0]`; `~0` on horizontal stripes).
    pub mean_hv_ratio: f64,
    /// Separated coherent secondary cluster within the mask (when substantial residual clutter
    /// survived masking), surfaced for multi-peak disambiguation instead of naive averaging.
    pub secondary_peak: Option<PhasePeakCandidate>,
}

impl MaskedPhaseReduction {
    const fn invalid(status: MaskSupportStatus, eff_cells: f64, eff_area: f64) -> Self {
        Self {
            valid: false,
            status,
            defocus_um: 0.0,
            sigma_um: 0.0,
            confidence: 0.0,
            effective_cells: eff_cells,
            effective_area_frac: eff_area,
            inlier_cells: 0,
            trimmed_cells: 0,
            trimmed_weight_frac: 0.0,
            mean_hv_ratio: 0.0,
            secondary_peak: None,
        }
    }

    /// Promotes this masked phase reduction into a [`MultiPeakPhaseObs`] (preserving any detected
    /// secondary depth cluster without averaging).
    pub fn to_multi_peak_obs(
        &self,
        peak_width_px: f64,
        wide_bump: bool,
        saturated: bool,
    ) -> MultiPeakPhaseObs {
        if !self.valid {
            return MultiPeakPhaseObs::EMPTY;
        }
        let primary = PhasePeakCandidate::new(
            self.defocus_um,
            self.sigma_um,
            self.confidence.max(0.05),
            1.0,
        );
        let mut peaks = [PhasePeakCandidate::ZERO; MAX_PHASE_PEAKS];
        peaks[0] = primary;
        let count = if let Some(sec) = self.secondary_peak {
            peaks[1] = sec;
            2
        } else {
            1
        };
        MultiPeakPhaseObs {
            peaks,
            peak_count: count,
            peak_width_px,
            wide_bump,
            saturated,
            hv_ratio: self.mean_hv_ratio,
        }
    }
}

/// Result of [`reduce_masked_contrast`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MaskedContrastReduction {
    /// `true` iff sufficient clean subject support existed.
    pub valid: bool,
    /// Support / fallback status.
    pub status: MaskSupportStatus,
    /// Mask-weighted high-band total contrast (`fv_hi_h + fv_hi_v`, `>= 0`).
    pub fv_hi: f64,
    /// Mask-weighted low-band total contrast (`fv_lo_h + fv_lo_v`, `>= 0`).
    pub fv_lo: f64,
    /// Mask-weighted horizontal-gradient high-band contrast.
    pub fv_hi_h: f64,
    /// Mask-weighted vertical-gradient high-band contrast (tracks horizontal-only lines).
    pub fv_hi_v: f64,
    /// Mask-weighted horizontal-gradient low-band contrast.
    pub fv_lo_h: f64,
    /// Mask-weighted vertical-gradient low-band contrast.
    pub fv_lo_v: f64,
    /// Mask-weighted high-band noise floor (`>= 0`).
    pub noise_floor_hi: f64,
    /// Mask-weighted low-band noise floor (`>= 0`).
    pub noise_floor_lo: f64,
    /// Noise-subtracted high-band contrast signal (`>= 0`).
    pub sig_hi: f64,
    /// Noise-subtracted low-band contrast signal (`>= 0`).
    pub sig_lo: f64,
    /// Propagated 1-sigma sampling uncertainty of `fv_hi` (`> 0` when `valid`).
    pub noise_sd_hi: f64,
    /// Propagated 1-sigma sampling uncertainty of `fv_lo` (`> 0` when `valid`).
    pub noise_sd_lo: f64,
    /// Mask-weighted subject luminance (`[0.0, 1.0]`).
    pub luma: f64,
    /// Kish effective count of clean subject cells.
    pub effective_cells: f64,
    /// Clean subject effective area fraction (`[0.0, 1.0]`).
    pub effective_area_frac: f64,
    /// Border/clutter cells trimmed by outlier rejection.
    pub trimmed_cells: u16,
    /// `true` when vertical gradients (horizontal lines, blind to 1D L/R PDAF) carry `>= 82%` of
    /// subject contrast energy.
    pub horizontal_dominant: bool,
}

impl MaskedContrastReduction {
    const fn invalid(status: MaskSupportStatus, eff_cells: f64, eff_area: f64) -> Self {
        Self {
            valid: false,
            status,
            fv_hi: 0.0,
            fv_lo: 0.0,
            fv_hi_h: 0.0,
            fv_hi_v: 0.0,
            fv_lo_h: 0.0,
            fv_lo_v: 0.0,
            noise_floor_hi: 0.0,
            noise_floor_lo: 0.0,
            sig_hi: 0.0,
            sig_lo: 0.0,
            noise_sd_hi: 0.0,
            noise_sd_lo: 0.0,
            luma: 0.0,
            effective_cells: eff_cells,
            effective_area_frac: eff_area,
            trimmed_cells: 0,
            horizontal_dominant: false,
        }
    }

    /// Converts this mask-filtered contrast readout into a standard [`CdafSample`] (preserving
    /// directional H/V bands and calibrated noise floors) for [`crate::BayesAfController`].
    pub fn to_cdaf_sample(&self) -> Option<CdafSample> {
        if !self.valid {
            return None;
        }
        Some(CdafSample {
            fv_hi: self.fv_hi,
            fv_lo: self.fv_lo,
            luma: self.luma,
            noise_floor_est: self.noise_floor_hi,
            detail: Some(CdafDetail {
                fv_hi_h: self.fv_hi_h,
                fv_hi_v: self.fv_hi_v,
                fv_lo_h: self.fv_lo_h,
                fv_lo_v: self.fv_lo_v,
                noise_floor_lo_est: self.noise_floor_lo,
                noise_sd_hi_est: self.noise_sd_hi,
                noise_sd_lo_est: self.noise_sd_lo,
                tile_fv_hi: [self.fv_hi; 9],
                tile_fv_lo: [self.fv_lo; 9],
                tile_noise_floor: [self.noise_floor_hi; 9],
                tile_clipped_frac: [0.0; 9],
                luma_p99: self.luma,
                noise_sigma_est: self.noise_sd_hi,
                clipped_fraction: 0.0,
            }),
        })
    }
}

/// Signed 2-frame masked blur / depth-from-defocus estimate from two masked contrast samples.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MaskedDfdEstimate {
    /// Estimated target focus extension (`µm`).
    pub z_est_um: f64,
    /// Calibrated 1-sigma uncertainty (`µm`).
    pub sigma_um: f64,
    /// Signed direction toward sharper focus (`+1` nearer / higher `z`, `-1` farther / lower `z`).
    pub direction_sign: i8,
    /// Significance (`|Δfv| / σ_Δfv`) of the 2-frame sharpness change.
    pub delta_snr: f64,
}

/// Multi-peak and huge-defocus phase observation (`<= 3` correlation peaks).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MultiPeakPhaseObs {
    /// Candidate correlation peaks (only `peaks[..peak_count]` are consulted).
    pub peaks: [PhasePeakCandidate; MAX_PHASE_PEAKS],
    /// Number of populated candidate peaks (`0..=3`).
    pub peak_count: u8,
    /// Primary correlation peak FWHM width in phase pixels (`0.0` when unspecified; wide bumps
    /// `>= cfg.wide_bump_width_px` trigger damped extreme-defocus first jumps).
    pub peak_width_px: f64,
    /// Explicit severe-defocus wide correlation bump flag.
    pub wide_bump: bool,
    /// Explicit disparity-window saturation / truncation flag.
    pub saturated: bool,
    /// Horizontal-to-total gradient energy ratio in `[0.0, 1.0]`.
    pub hv_ratio: f64,
}

impl Default for MultiPeakPhaseObs {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl MultiPeakPhaseObs {
    pub const EMPTY: Self = Self {
        peaks: [PhasePeakCandidate::ZERO; MAX_PHASE_PEAKS],
        peak_count: 0,
        peak_width_px: 0.0,
        wide_bump: false,
        saturated: false,
        hv_ratio: 0.7,
    };

    /// Single sharp phase peak.
    pub const fn single(defocus_um: f64, sigma_um: f64, peak_score: f64) -> Self {
        let mut peaks = [PhasePeakCandidate::ZERO; MAX_PHASE_PEAKS];
        peaks[0] = PhasePeakCandidate::new(defocus_um, sigma_um, peak_score, 1.0);
        Self {
            peaks,
            peak_count: 1,
            peak_width_px: 2.0,
            wide_bump: false,
            saturated: false,
            hv_ratio: 0.7,
        }
    }

    /// Single extreme-defocus wide-bump (optionally disparity-saturated) phase observation.
    pub const fn wide_defocus(
        defocus_um: f64,
        sigma_um: f64,
        peak_score: f64,
        peak_width_px: f64,
        saturated: bool,
    ) -> Self {
        let mut peaks = [PhasePeakCandidate::ZERO; MAX_PHASE_PEAKS];
        peaks[0] = PhasePeakCandidate::new(defocus_um, sigma_um, peak_score, 1.0);
        Self {
            peaks,
            peak_count: 1,
            peak_width_px,
            wide_bump: true,
            saturated,
            hv_ratio: 0.7,
        }
    }

    /// Builds a 2- or 3-peak correlation observation from a slice (`<= 3` peaks retained).
    pub fn from_peaks(cands: &[PhasePeakCandidate], peak_width_px: f64, saturated: bool) -> Self {
        let mut peaks = [PhasePeakCandidate::ZERO; MAX_PHASE_PEAKS];
        let k = cands.len().min(MAX_PHASE_PEAKS);
        peaks[..k].copy_from_slice(&cands[..k]);
        Self {
            peaks,
            peak_count: k as u8,
            peak_width_px,
            wide_bump: false,
            saturated,
            hv_ratio: 0.7,
        }
    }
}

/// Optional prior or local-contrast evidence passed into [`resolve_multi_peak_phase`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MultiPeakContext {
    /// Current lens optical extension (`µm`).
    pub cur_z_um: f64,
    /// Minimum allowed focus extension (`µm`).
    pub z_min_um: f64,
    /// Maximum allowed focus extension (`µm`).
    pub z_max_um: f64,
    /// Critical half-DoF radius (`µm`).
    pub r_crit_um: f64,
    /// Nominal actuator step size (`µm/step`).
    pub um_per_step: f64,
    /// Whether the actuator has gear backlash requiring extra undershoot care on reversals.
    pub has_backlash: bool,
    /// Current seated flank (`+1` Near, `-1` Far, `0` unseated).
    pub seated_flank: i8,
    /// Online phase-slope gain estimate (`1.0` nominal).
    pub gain_est: f64,
    /// Optional heavy-tailed prior `(z_prior_um, sigma_prior_um)` (from reframe memory, borrowed
    /// inner phase, or coarse size backup — never averages peaks, only shifts peak weights!).
    pub prior: Option<(f64, f64)>,
    /// Optional 2-frame masked contrast/DfD cue breaking periodic-stripe ties.
    pub dfd: Option<MaskedDfdEstimate>,
    /// Optional previous contrast comparison `(z_prev_um, sig_prev, z_cur_um, sig_cur, noise_sd)`
    /// refuting a candidate harmonic when moving toward it reduced masked contrast.
    pub contrast_trend: Option<(f64, f64, f64, f64, f64)>,
    /// Optional candidate extension (`µm`) already visited and refuted by flat masked contrast.
    pub vetoed_mode_z_um: Option<f64>,
    /// `true` when the previous small probe saw flat out-of-basin contrast, escalating the next
    /// probe directly onto the nearest un-vetoed candidate mode (still blocking green lock until
    /// contrast confirms it).
    pub escalate_probe_to_mode: bool,
}

/// Outcome of [`resolve_multi_peak_phase`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MultiPeakResolution {
    /// `true` when at least one valid phase peak was resolved.
    pub valid: bool,
    /// Number of distinct non-merged candidate modes (`0..=3`).
    pub distinct_peaks: u8,
    /// Winning peak's absolute focus extension (`µm`) — ALWAYS an actual candidate mode, never a
    /// naive average of separated peaks.
    pub selected_z_um: f64,
    /// Recommended command focus extension for the next move (`µm`): equals `selected_z_um` for a
    /// crisp unambiguous peak, a damped `~85–90%` step on wide-bump extreme defocus, or a short
    /// disambiguating probe step when `needs_disambig_probe` is `true`.
    pub command_z_um: f64,
    /// Calibrated 1-sigma uncertainty of the winning peak (`µm`, inflated for wide bumps).
    pub sigma_um: f64,
    /// Normalized posterior probability of each distinct mode (`sum == 1.0`).
    pub mode_weights: [f64; MAX_PHASE_PEAKS],
    /// Distinct candidate mode extensions (`µm`).
    pub mode_z_um: [f64; MAX_PHASE_PEAKS],
    /// Distinct candidate mode 1-sigma widths (`µm`).
    pub mode_sigma_um: [f64; MAX_PHASE_PEAKS],
    /// Total posterior mass carried by separated non-primary peaks (`[0.0, 1.0)`).
    pub secondary_peak_mass: f64,
    /// Applied first-jump damping factor (`1.0` when undamped; in `[0.85, 0.90]` when damped).
    pub applied_damping: f64,
    /// `true` when a wide-bump / saturated / huge-defocus damped jump was applied.
    pub damped_huge_defocus: bool,
    /// `true` when unresolved multi-peak ambiguity requests a probe / 2-frame-blur step.
    pub needs_disambig_probe: bool,
    /// `true` iff green focus confirmation is allowed from this phase read (strictly `false` while
    /// `secondary_peak_mass > max_secondary_peak_mass` or `damped_huge_defocus` or `saturated`).
    pub allow_green_lock: bool,
}

impl MultiPeakResolution {
    pub const INVALID: Self = Self {
        valid: false,
        distinct_peaks: 0,
        selected_z_um: 0.0,
        command_z_um: 0.0,
        sigma_um: 0.0,
        mode_weights: [0.0; MAX_PHASE_PEAKS],
        mode_z_um: [0.0; MAX_PHASE_PEAKS],
        mode_sigma_um: [0.0; MAX_PHASE_PEAKS],
        secondary_peak_mass: 0.0,
        applied_damping: 1.0,
        damped_huge_defocus: false,
        needs_disambig_probe: false,
        allow_green_lock: false,
    };
}

/// One borrowed inner-PDAF anchor observation linked to an outer-zone subject (`K <= 4`).
///
/// Maps directly from Stage-2 `CrossZoneAnchor` (`same_object_conf`, `depth_ratio`,
/// `angular_offset_rad`) paired with the inner tile's phase defocus read.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CrossZonePhaseAnchor {
    /// Measured signed phase defocus `z_anchor - z_lens` at the inner-PDAF tile (`µm`).
    pub defocus_um: f64,
    /// Measured 1-sigma uncertainty of the inner-PDAF tile (`µm`).
    pub sigma_um: f64,
    /// Calibrated probability `[0.0, 1.0]` that this inner tile belongs to the same subject/plane.
    pub same_object_conf: f64,
    /// Expected axial focus-plane distance ratio `d_target / d_anchor = cos(θ_target)/cos(θ_anchor)`
    /// (`1.0` for fronto-parallel subject at equal axial depth).
    pub depth_ratio: f64,
    /// Pinhole angular separation between outer target and inner anchor (`rad`, `>= 0`).
    pub angular_offset_rad: f64,
}

impl CrossZonePhaseAnchor {
    /// Constructs a borrowed inner-PDAF anchor with explicit `same_object_conf`, `depth_ratio`,
    /// and `angular_offset_rad`.
    pub const fn new(
        defocus_um: f64,
        sigma_um: f64,
        same_object_conf: f64,
        depth_ratio: f64,
        angular_offset_rad: f64,
    ) -> Self {
        Self {
            defocus_um,
            sigma_um,
            same_object_conf,
            depth_ratio,
            angular_offset_rad,
        }
    }
}

/// Result of heavy-tailed Student-t/Cauchy [`fuse_cross_zone_anchors`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CrossZoneFusionResult {
    /// `true` iff at least one anchor survived confidence and Student-t/Cauchy outlier gates.
    pub valid: bool,
    /// Fused projected target focus extension (`µm`).
    pub z_est_um: f64,
    /// Calibrated 1-sigma uncertainty (`µm`, including geometric tilt slack and affinity scaling).
    pub sigma_um: f64,
    /// Combined calibrated inlier confidence in `[0.0, 1.0]`.
    pub confidence: f64,
    /// Number of retained inlier anchors (`0..=4`).
    pub inlier_anchors: u8,
    /// Number of anchors rejected by heavy-tailed Student-t/Cauchy outlier gating (`0..=4`).
    pub rejected_outliers: u8,
    /// `true` when skipped to avoid double-counting an already-valid direct in-zone phase read.
    pub skipped_direct_phase: bool,
}

impl CrossZoneFusionResult {
    pub const NONE: Self = Self {
        valid: false,
        z_est_um: 0.0,
        sigma_um: 0.0,
        confidence: 0.0,
        inlier_anchors: 0,
        rejected_outliers: 0,
        skipped_direct_phase: false,
    };
}

/// Reframed-track focus-distance memory carrying locked or crisp phase-measured subject distance
/// across center -> outer-37% focus-and-reframe with rectilinear `reframe_cosine` projection and
/// time-growing uncertainty, flushed instantly on whip-pan or `track_id` change (zero heap).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ReframeMemory {
    active: bool,
    track_id: u32,
    anchor_z_um: f64,
    anchor_sigma_um: f64,
    anchor_t_ms: f64,
    last_consumed_anchor_t_ms: Option<f64>,
    /// Cumulative whip-pan flush count.
    pub whip_pan_flushes: u32,
    /// Cumulative track-ID-change flush count.
    pub track_change_flushes: u32,
}

/// Projected focus extension & uncertainty produced by [`ReframeMemory::project`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReframeProjection {
    /// Cosine-projected target focus extension (`µm`).
    pub z_proj_um: f64,
    /// Time- and angle-inflated 1-sigma uncertainty (`µm`).
    pub sigma_um: f64,
    /// Elapsed age since the inner-zone / locked optical measurement (`ms`).
    pub age_ms: f64,
    /// Applied cosine/depth ratio.
    pub applied_cosine: f64,
}

impl ReframeMemory {
    pub const fn new() -> Self {
        Self {
            active: false,
            track_id: 0,
            anchor_z_um: 0.0,
            anchor_sigma_um: 0.0,
            anchor_t_ms: 0.0,
            last_consumed_anchor_t_ms: None,
            whip_pan_flushes: 0,
            track_change_flushes: 0,
        }
    }

    #[inline]
    pub const fn is_active(&self) -> bool {
        self.active
    }

    #[inline]
    pub const fn track_id(&self) -> u32 {
        if self.active {
            self.track_id
        } else {
            0
        }
    }

    /// Clears any stored track distance anchor without incrementing discontinuity counters.
    pub fn clear(&mut self) {
        self.active = false;
        self.track_id = 0;
        self.last_consumed_anchor_t_ms = None;
    }

    /// Allows the currently stored anchor to be applied once as a prior in a new AF-S episode.
    #[inline]
    pub fn begin_episode(&mut self) {
        self.last_consumed_anchor_t_ms = None;
    }

    /// Flushes stored memory immediately on a fast whip-pan.
    pub fn flush_whip_pan(&mut self) {
        if self.active {
            self.whip_pan_flushes = self.whip_pan_flushes.saturating_add(1);
        }
        self.clear();
    }

    /// Records a locked or high-confidence direct-phase measurement for non-zero `track_id`.
    pub fn record_anchor(
        &mut self,
        track_id: u32,
        z_um: f64,
        sigma_um: f64,
        timestamp_ms: f64,
    ) -> bool {
        if track_id == 0
            || !z_um.is_finite()
            || !(0.0..=1e7).contains(&z_um)
            || !sigma_um.is_finite()
            || sigma_um <= 0.0
            || !timestamp_ms.is_finite()
        {
            return false;
        }
        if self.active && self.track_id != track_id {
            self.track_change_flushes = self.track_change_flushes.saturating_add(1);
        }
        self.active = true;
        self.track_id = track_id;
        self.anchor_z_um = z_um;
        self.anchor_sigma_um = sigma_um.clamp(1.0, 1e7);
        self.anchor_t_ms = timestamp_ms;
        self.last_consumed_anchor_t_ms = None;
        true
    }

    /// Validates track continuity (flushing immediately on whip-pan, lost track, or `track_id`
    /// change) and returns `true` iff a flush occurred.
    pub fn observe_track_state(
        &mut self,
        track_id: u32,
        status: TrackStatus,
        whip_pan: bool,
        gyro_omega_rad_s: f64,
        cfg: &Stage3FusionConfig,
    ) -> bool {
        let whip_thresh = if cfg.whip_pan_rad_s.is_finite() {
            cfg.whip_pan_rad_s.clamp(0.15, 20.0)
        } else {
            1.10
        };
        let gyro_whip = !gyro_omega_rad_s.is_finite() || gyro_omega_rad_s.abs() > whip_thresh;
        if whip_pan || gyro_whip {
            let had = self.active;
            self.flush_whip_pan();
            return had;
        }
        if !self.active {
            return false;
        }
        if matches!(status, TrackStatus::Lost | TrackStatus::Searching) || track_id == 0 {
            self.track_change_flushes = self.track_change_flushes.saturating_add(1);
            self.clear();
            return true;
        }
        if track_id != self.track_id {
            self.track_change_flushes = self.track_change_flushes.saturating_add(1);
            self.clear();
            return true;
        }
        false
    }

    /// Projects stored subject focus distance into the current reframed camera pose using exact
    /// rectilinear geometry `d_perp = d_anchor * reframe_cosine` (`z_proj = f^2 / (d_perp - f)`)
    /// and time-growing uncertainty.
    ///
    /// For a center lock rotated by angle `Δθ` into the outer 37%, `reframe_cosine = cos(Δθ) < 1`
    /// (equivalently Stage-2 `reframe_depth_ratio = cos(θ_cur) / cos(θ_ref)`), yielding the exact
    /// closer perpendicular conjugate plane (`z_proj > z_anchor`).
    pub fn project(
        &self,
        lens: &LensSpec,
        track_id: u32,
        reframe_cosine: f64,
        now_ms: f64,
        stroke_um: f64,
        cfg: &Stage3FusionConfig,
    ) -> Option<ReframeProjection> {
        let cfg = cfg.sanitized();
        if !self.active
            || track_id == 0
            || track_id != self.track_id
            || !reframe_cosine.is_finite()
            || !(0.35..=2.50).contains(&reframe_cosine)
            || !now_ms.is_finite()
            || !stroke_um.is_finite()
            || stroke_um <= 0.0
        {
            return None;
        }
        let stroke_um = stroke_um.min(1e7);
        let age_ms = now_ms - self.anchor_t_ms;
        if !age_ms.is_finite() || age_ms < -1e-6 || age_ms > cfg.max_reframe_age_ms {
            return None;
        }
        let dt_ms = age_ms.max(0.0);
        let dt_s = dt_ms * 1e-3;
        let z_proj = project_extension_by_depth_ratio(
            lens,
            self.anchor_z_um,
            reframe_cosine,
            stroke_um.max(1.0),
        )?;
        // Exact thin-lens Jacobian `|dz_proj / dz_anchor| = r * (z_proj / z_anchor)^2` (`≈ 1 / r`
        // for `d >> f`, exact at close macro too), plus diffusive random-walk + linear axial-drift
        // + slight camera-translation parallax term.
        let jac = depth_ratio_jacobian(self.anchor_z_um, z_proj, reframe_cosine);
        let base_sig = self.anchor_sigma_um * jac;
        let rw_sig = cfg.reframe_rw_um_per_sqrt_s * dt_s.sqrt();
        let drift_sig = cfg.reframe_drift_um_per_s * dt_s;
        let geom_sig = cfg.reframe_parallax_frac * (1.0 - reframe_cosine).abs() * z_proj.max(20.0);
        let sigma_um = base_sig
            .hypot(rw_sig)
            .hypot(drift_sig)
            .hypot(geom_sig)
            .max(1.5);
        Some(ReframeProjection {
            z_proj_um: z_proj,
            sigma_um,
            age_ms: dt_ms,
            applied_cosine: reframe_cosine,
        })
    }

    fn consume_once(
        &mut self,
        lens: &LensSpec,
        track_id: u32,
        reframe_cosine: f64,
        now_ms: f64,
        stroke_um: f64,
        cfg: &Stage3FusionConfig,
    ) -> Option<ReframeProjection> {
        if self
            .last_consumed_anchor_t_ms
            .is_some_and(|t| (t - self.anchor_t_ms).abs() <= 1e-9)
        {
            return None;
        }
        let p = self.project(lens, track_id, reframe_cosine, now_ms, stroke_um, cfg)?;
        self.last_consumed_anchor_t_ms = Some(self.anchor_t_ms);
        Some(p)
    }
}

/// Coarse apparent-size distance backup `(z_est_um, sigma_um, conf)` fused strictly as a wide
/// heavy-tailed Student-t/Cauchy prior: guides blind first jumps in dark, phase-blind outer-zone,
/// CDAF-only, or extreme-blur conditions, never authorizes green lock alone, and never biases
/// sharp optical phase or bracketed contrast reads.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SizeDistanceBackup {
    /// Estimated focus extension from infinity (`µm`).
    pub z_est_um: f64,
    /// Estimated 1-sigma focus-extension uncertainty (`µm`, floored to wide heavy-tailed scale).
    pub sigma_um: f64,
    /// Calibrated coarse-backup confidence in `[0.0, 1.0]` (`0.0` = disabled).
    pub conf: f64,
}

impl SizeDistanceBackup {
    pub const NONE: Self = Self {
        z_est_um: 0.0,
        sigma_um: 0.0,
        conf: 0.0,
    };

    /// Constructs a coarse size-distance backup directly in image-plane focus extension (`µm`).
    pub const fn from_extension_um(z_est_um: f64, sigma_um: f64, conf: f64) -> Self {
        Self {
            z_est_um,
            sigma_um,
            conf,
        }
    }

    /// Converts a Stage-2 pinhole object-distance estimate `(dist_est_um, dist_sigma_um, conf)`
    /// (where `dist_est_um` is subject range from the entrance pupil in `µm`, e.g. `2_000_000` for
    /// `2.0 m`, matching `af/vision::tracker::SizeDistancePrior`) into image-plane extension `µm`
    /// with exact nonlinear near/far uncertainty propagation.
    pub fn from_object_distance_um(
        lens: &LensSpec,
        dist_est_um: u64,
        dist_sigma_um: u64,
        conf: f64,
    ) -> Self {
        if dist_est_um == 0
            || dist_sigma_um == 0
            || !conf.is_finite()
            || conf <= 0.0
            || !lens.focal_length_mm.is_finite()
            || lens.focal_length_mm <= 0.0
        {
            return Self::NONE;
        }
        let f_m = lens.focal_length_mm * 1e-3;
        let min_d_m = if lens.macro_min_focus_distance_mm.is_finite()
            && lens.macro_min_focus_distance_mm > lens.focal_length_mm * 1.02
        {
            lens.macro_min_focus_distance_m()
        } else {
            (f_m * 1.25).max(0.05)
        };
        let d_m = ((dist_est_um as f64) * 1e-6).max(min_d_m);
        let sd_m = ((dist_sigma_um as f64) * 1e-6).max(0.02 * d_m);
        let z_est = safe_extension_um(lens, d_m);
        let d_near = (d_m - sd_m).max(min_d_m).max(0.55 * d_m);
        let d_far = d_m + sd_m;
        let span_sig =
            0.5 * (safe_extension_um(lens, d_near) - safe_extension_um(lens, d_far)).abs();
        let denom_m = (d_m - f_m).max(1e-3);
        let jac_sig = z_est * (sd_m / denom_m);
        let sig_um = span_sig.max(jac_sig).max(1.0);
        if !z_est.is_finite() || !sig_um.is_finite() {
            return Self::NONE;
        }
        Self {
            z_est_um: z_est,
            sigma_um: sig_um,
            conf: conf.clamp(0.0, 1.0),
        }
    }

    /// Returns sanitized `(z_um, wide_sigma_um, conf)` floored strictly as a wide backup prior.
    pub fn effective(
        &self,
        stroke_um: f64,
        r_crit_um: f64,
        cfg: &Stage3FusionConfig,
    ) -> Option<(f64, f64, f64)> {
        let cfg = cfg.sanitized();
        if !self.z_est_um.is_finite()
            || !self.sigma_um.is_finite()
            || self.sigma_um <= 0.0
            || !self.conf.is_finite()
            || self.conf < cfg.min_size_backup_conf
        {
            return None;
        }
        let stroke = if stroke_um.is_finite() && stroke_um > 0.0 {
            stroke_um.clamp(1.0, 1e7)
        } else {
            3_000.0
        };
        let rc = if r_crit_um.is_finite() && r_crit_um > 0.0 {
            r_crit_um.clamp(1.0, 1e5)
        } else {
            14.0
        };
        let c = self.conf.clamp(cfg.min_size_backup_conf, 1.0);
        let z = clamp_ordered(self.z_est_um, 0.0, stroke);
        let floor_sig = (cfg.size_min_sigma_dof * rc).max(cfg.size_min_sigma_um);
        let sig = (self.sigma_um.max(floor_sig) / c.sqrt()).min((2.0 * stroke).max(500.0));
        sig.is_finite().then_some((z, sig, c))
    }
}

/// Camera-agnostic tuning parameters for Stage-3 cooperative optical fusion.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Stage3FusionConfig {
    /// Minimum cell effective weight `s * (1 - o)` to enter phase/contrast reduction.
    pub min_cell_mask_weight: f64,
    /// Minimum cell phase confidence.
    pub min_cell_phase_conf: f64,
    /// Minimum Kish effective cells on fine (`>= 64` cell) grids (rejects 1–2 isolated noisy px).
    pub min_effective_cells_fine: f64,
    /// Minimum Kish effective cells on coarse (`4..63` cell) sub-tile grids (rejects 1 noisy tile).
    pub min_effective_cells_coarse: f64,
    /// Minimum summed effective mask weight `Σ s * (1 - o)` on fine grids.
    pub min_weight_sum_fine: f64,
    /// Minimum summed effective mask weight `Σ s * (1 - o)` on coarse grids.
    pub min_weight_sum_coarse: f64,
    /// Outlier trim threshold in multiples of `max(cell_sigma, robust_mad)` for masked phase.
    pub phase_outlier_sigma_mult: f64,
    /// Maximum partial mask weight below which high-contrast border/clutter bleed tiles are trimmed.
    pub contrast_border_trim_max_w: f64,
    /// Contrast outlier multiplier above the weighted subject median for partial border tiles.
    pub contrast_border_outlier_mult: f64,
    /// Maximum secondary-peak posterior mass allowed for green lock confirmation.
    pub max_secondary_peak_mass: f64,
    /// Exponent weighting subject-mask affinity during multi-peak disambiguation.
    pub mask_affinity_strength: f64,
    /// Correlation peak FWHM width (pixels) triggering wide-bump extreme-defocus damping.
    pub wide_bump_width_px: f64,
    /// Defocus multiple of `r_crit_um` triggering long-slew damping.
    pub huge_defocus_dof_mult: f64,
    /// Minimum absolute defocus (`µm`) for non-flagged long-slew damping.
    pub huge_defocus_min_um: f64,
    /// Nominal first-jump damping factor on wide-bump extreme-defocus reads (`0.88`, in `[0.85, 0.90]`).
    pub wide_bump_damping: f64,
    /// Minimum `same_object_conf` accepted for a cross-zone borrowed inner-PDAF anchor.
    pub min_cross_zone_conf: f64,
    /// Standardized Student-t/Cauchy residual cutoff rejecting outlier cross-zone anchors.
    pub cross_zone_outlier_z: f64,
    /// Minimum Cauchy posterior inlier probability vs. an independent target prior/DfD cue.
    pub cross_zone_min_inlier_prob: f64,
    /// Geometric depth-plane slack per `sin(angular_offset)` for borrowed cross-zone phase.
    pub cross_zone_tilt_slack: f64,
    /// Maximum age (`ms`) of stored [`ReframeMemory`].
    pub max_reframe_age_ms: f64,
    /// Diffusive uncertainty growth of [`ReframeMemory`] (`µm / sqrt(s)`).
    pub reframe_rw_um_per_sqrt_s: f64,
    /// Linear axial-drift uncertainty growth of [`ReframeMemory`] (`µm / s`).
    pub reframe_drift_um_per_s: f64,
    /// Fractional parallax uncertainty on large reframe angles (`(1 - cos(Δθ)) * z`).
    pub reframe_parallax_frac: f64,
    /// Gyro angular rate (`rad/s`) triggering immediate whip-pan flush of [`ReframeMemory`].
    pub whip_pan_rad_s: f64,
    /// Minimum accepted confidence for [`SizeDistanceBackup`].
    pub min_size_backup_conf: f64,
    /// Minimum critical-DoF multiple floor on [`SizeDistanceBackup`] 1-sigma uncertainty.
    pub size_min_sigma_dof: f64,
    /// Minimum absolute `µm` floor on [`SizeDistanceBackup`] 1-sigma uncertainty.
    pub size_min_sigma_um: f64,
    /// Minimum calibrated in-DoF probability required for `lock_permitted`.
    pub min_lock_in_dof_prob: f64,
}

impl Default for Stage3FusionConfig {
    fn default() -> Self {
        Self::balanced()
    }
}

impl Stage3FusionConfig {
    pub const fn balanced() -> Self {
        Self {
            min_cell_mask_weight: 0.04,
            min_cell_phase_conf: 0.06,
            min_effective_cells_fine: 2.5,
            min_effective_cells_coarse: 1.8,
            min_weight_sum_fine: 1.8,
            min_weight_sum_coarse: 1.05,
            phase_outlier_sigma_mult: 2.8,
            contrast_border_trim_max_w: 0.45,
            contrast_border_outlier_mult: 3.0,
            max_secondary_peak_mass: 0.12,
            mask_affinity_strength: 2.0,
            wide_bump_width_px: 5.5,
            huge_defocus_dof_mult: 16.0,
            huge_defocus_min_um: 480.0,
            wide_bump_damping: 0.88,
            min_cross_zone_conf: 0.25,
            cross_zone_outlier_z: 3.0,
            cross_zone_min_inlier_prob: 0.35,
            cross_zone_tilt_slack: 0.12,
            max_reframe_age_ms: 5_000.0,
            reframe_rw_um_per_sqrt_s: 14.0,
            reframe_drift_um_per_s: 22.0,
            reframe_parallax_frac: 0.06,
            whip_pan_rad_s: 1.35,
            min_size_backup_conf: 0.12,
            size_min_sigma_dof: 2.6,
            size_min_sigma_um: 55.0,
            min_lock_in_dof_prob: 0.68,
        }
    }

    /// Fail-closed parameter sanitizer.
    pub fn sanitized(mut self) -> Self {
        let fin = |v: f64, d: f64, lo: f64, hi: f64| -> f64 {
            if v.is_finite() {
                clamp_ordered(v, lo, hi)
            } else {
                clamp_ordered(d, lo, hi)
            }
        };
        self.min_cell_mask_weight = fin(self.min_cell_mask_weight, 0.04, 0.005, 0.90);
        self.min_cell_phase_conf = fin(self.min_cell_phase_conf, 0.06, 0.01, 0.95);
        self.min_effective_cells_fine = fin(self.min_effective_cells_fine, 2.5, 1.5, 64.0);
        self.min_effective_cells_coarse = fin(self.min_effective_cells_coarse, 1.8, 1.4, 16.0);
        self.min_weight_sum_fine = fin(self.min_weight_sum_fine, 1.8, 1.05, 64.0);
        self.min_weight_sum_coarse = fin(self.min_weight_sum_coarse, 1.05, 0.60, 16.0);
        self.phase_outlier_sigma_mult = fin(self.phase_outlier_sigma_mult, 2.8, 1.5, 8.0);
        self.contrast_border_trim_max_w = fin(self.contrast_border_trim_max_w, 0.45, 0.0, 0.80);
        self.contrast_border_outlier_mult = fin(self.contrast_border_outlier_mult, 3.0, 1.5, 20.0);
        self.max_secondary_peak_mass = fin(self.max_secondary_peak_mass, 0.12, 0.02, 0.40);
        self.mask_affinity_strength = fin(self.mask_affinity_strength, 2.0, 0.5, 6.0);
        self.wide_bump_width_px = fin(self.wide_bump_width_px, 5.5, 2.5, 30.0);
        self.huge_defocus_dof_mult = fin(self.huge_defocus_dof_mult, 16.0, 4.0, 200.0);
        self.huge_defocus_min_um = fin(self.huge_defocus_min_um, 480.0, 100.0, 20_000.0);
        self.wide_bump_damping = fin(self.wide_bump_damping, 0.88, 0.85, 0.90);
        self.min_cross_zone_conf = fin(self.min_cross_zone_conf, 0.25, 0.05, 0.99);
        self.cross_zone_outlier_z = fin(self.cross_zone_outlier_z, 3.0, 1.5, 8.0);
        self.cross_zone_min_inlier_prob = fin(self.cross_zone_min_inlier_prob, 0.35, 0.05, 0.95);
        self.cross_zone_tilt_slack = fin(self.cross_zone_tilt_slack, 0.12, 0.0, 1.0);
        self.max_reframe_age_ms = fin(self.max_reframe_age_ms, 5_000.0, 100.0, 60_000.0);
        self.reframe_rw_um_per_sqrt_s = fin(self.reframe_rw_um_per_sqrt_s, 14.0, 1.0, 500.0);
        self.reframe_drift_um_per_s = fin(self.reframe_drift_um_per_s, 22.0, 1.0, 1_000.0);
        self.reframe_parallax_frac = fin(self.reframe_parallax_frac, 0.06, 0.0, 1.0);
        self.whip_pan_rad_s = fin(self.whip_pan_rad_s, 1.35, 0.25, 20.0);
        self.min_size_backup_conf = fin(self.min_size_backup_conf, 0.12, 0.02, 0.99);
        self.size_min_sigma_dof = fin(self.size_min_sigma_dof, 2.6, 1.5, 20.0);
        self.size_min_sigma_um = fin(self.size_min_sigma_um, 55.0, 20.0, 2_000.0);
        self.min_lock_in_dof_prob = fin(self.min_lock_in_dof_prob, 0.68, 0.35, 0.995);
        self
    }

    #[inline]
    fn support_thresholds(&self, n_cells: usize) -> (f64, f64, usize) {
        if n_cells >= 64 {
            (self.min_effective_cells_fine, self.min_weight_sum_fine, 2)
        } else if n_cells >= 4 {
            (
                self.min_effective_cells_coarse,
                self.min_weight_sum_coarse,
                2,
            )
        } else {
            // Tiny 2..3 cell masks still reject a lone noisy cell; 1x1 rejected explicitly.
            (1.5, 0.9, 2)
        }
    }
}

/// Stack-only insertion sort on `(value, weight)` pairs (`len <= 256`, zero heap, NaN-free).
fn sort_val_weight(buf: &mut [(f64, f64)], len: usize) {
    let mut i = 1usize;
    while i < len {
        let key = buf[i];
        let mut j = i;
        while j > 0 && buf[j - 1].0 > key.0 {
            buf[j] = buf[j - 1];
            j -= 1;
        }
        buf[j] = key;
        i += 1;
    }
}

/// Exact weighted median of non-empty finite `(value, positive_weight)` pairs (`len <= 256`).
fn weighted_median(buf: &mut [(f64, f64)], len: usize) -> f64 {
    if len == 0 {
        return 0.0;
    }
    sort_val_weight(buf, len);
    let mut total = 0.0_f64;
    for item in &buf[..len] {
        total += item.1;
    }
    if total <= 0.0 || !total.is_finite() {
        return buf[len / 2].0;
    }
    let half = 0.5 * total;
    let mut acc = 0.0_f64;
    for item in &buf[..len] {
        acc += item.1;
        if acc >= half {
            return item.0;
        }
    }
    buf[len - 1].0
}

/// Common-mode noise-floor-calibrated 1-sigma uncertainty for a reduced contrast band.
///
/// Accounts for ROI-wide read-noise floor estimation tolerance and frame-to-frame exposure/shot
/// fluctuation that does not average down as `1 / sqrt(N_cells)` on uniform flat walls or sky.
#[inline]
pub(crate) fn contrast_floor_sd(sig: f64, sd: f64, noise_floor: f64) -> f64 {
    let s = if sig.is_finite() { sig.max(0.0) } else { 0.0 };
    let d = if sd.is_finite() { sd.max(0.0) } else { 0.0 };
    let nf = if noise_floor.is_finite() {
        noise_floor.max(0.0)
    } else {
        0.0
    };
    d.hypot(0.65 * nf + 0.035 * s).max(1e-6)
}

/// Sanitizes an optional normalized user-tap center `[cx, cy]` inside `[0.0, 1.0]^2`.
#[inline]
fn sanitize_tap_center(center: [f64; 2]) -> [f64; 2] {
    let cx = if center[0].is_finite() {
        center[0].clamp(0.0, 1.0)
    } else {
        0.5
    };
    let cy = if center[1].is_finite() {
        center[1].clamp(0.0, 1.0)
    } else {
        0.5
    };
    [cx, cy]
}

/// Smooth isotropic 2D Gaussian user-tap center weight in `[0.12, 1.0]` for cell `idx` on a
/// `rows × cols` ROI grid (`1.0` everywhere when `tap_center` is `None`, keeping default non-tap
/// reductions bit-identical).
#[inline]
fn tap_center_cell_weight(rows: u8, cols: u8, idx: usize, tap_center: Option<[f64; 2]>) -> f64 {
    let Some(raw) = tap_center else {
        return 1.0;
    };
    let [cx, cy] = sanitize_tap_center(raw);
    let cols_u = usize::from(cols.max(1));
    let r = idx / cols_u;
    let c = idx % cols_u;
    let u = (c as f64 + 0.5) / (cols_u as f64);
    let v = (r as f64 + 0.5) / f64::from(rows.max(1));
    let dx = 2.0 * (u - cx);
    let dy = 2.0 * (v - cy);
    exp_f64(-1.5 * (dx * dx + dy * dy)).clamp(0.12, 1.0)
}

/// Reduces per-cell phase observations using strict `subject_weight * (1 - obstacle_ignore)`
/// masking, confidence-weighted outlier trimming, and graceful low-effective-area fallback.
pub fn reduce_masked_phase(
    mask: &MaskWeights,
    cells: &[PhaseCellObs],
    cfg: &Stage3FusionConfig,
) -> MaskedPhaseReduction {
    reduce_masked_phase_inner(mask, cells, None, cfg)
}

/// Reduces per-cell phase observations for an explicit user tap, combining strict
/// `subject_weight * (1 - obstacle_ignore)` masking with smooth Gaussian tap-center weighting
/// around `tap_center_norm` (`[0.5, 0.5]` for a centered tap box) so peripheral foreground
/// intrusions near the box edge cannot hijack a center-on-background tap.
#[must_use]
pub fn reduce_masked_phase_centered(
    mask: &MaskWeights,
    cells: &[PhaseCellObs],
    tap_center_norm: [f64; 2],
    cfg: &Stage3FusionConfig,
) -> MaskedPhaseReduction {
    reduce_masked_phase_inner(mask, cells, Some(tap_center_norm), cfg)
}

fn reduce_masked_phase_inner(
    mask: &MaskWeights,
    cells: &[PhaseCellObs],
    tap_center: Option<[f64; 2]>,
    cfg: &Stage3FusionConfig,
) -> MaskedPhaseReduction {
    let cfg = cfg.sanitized();
    let n = mask.cell_count();
    if n == 0 {
        return MaskedPhaseReduction::invalid(MaskSupportStatus::EmptyGrid, 0.0, 0.0);
    }
    if cells.len() < n {
        return MaskedPhaseReduction::invalid(MaskSupportStatus::DimensionMismatch, 0.0, 0.0);
    }
    let (mask_sum_w, mask_n_eff, mask_area) = mask.support_stats();
    let (req_neff, req_sum, req_cnt) = cfg.support_thresholds(n);
    if mask_sum_w < req_sum || mask_n_eff < req_neff {
        return MaskedPhaseReduction::invalid(
            MaskSupportStatus::InsufficientEffectiveArea,
            mask_n_eff,
            mask_area,
        );
    }

    // Gather valid in-PDAF masked cells (zero heap, fixed 256-entry stack buffers).
    let mut d_arr = [0.0_f64; MASK_GRID_MAX_CELLS];
    let mut s_arr = [0.0_f64; MASK_GRID_MAX_CELLS];
    let mut mw_arr = [0.0_f64; MASK_GRID_MAX_CELLS];
    let mut conf_arr = [0.0_f64; MASK_GRID_MAX_CELLS];
    let mut prec_arr = [0.0_f64; MASK_GRID_MAX_CELLS];
    let mut hv_num = 0.0_f64;
    let mut hv_den = 0.0_f64;
    let mut valid_mw_sum = 0.0_f64;
    let mut valid_mw2_sum = 0.0_f64;
    let mut m = 0usize;

    for (i, c) in cells.iter().take(n).enumerate() {
        let mw = mask.effective_weight(i);
        if mw < cfg.min_cell_mask_weight {
            continue;
        }
        if c.hv_ratio.is_finite() {
            hv_num += mw * c.hv_ratio.clamp(0.0, 1.0);
            hv_den += mw;
        }
        if !c.in_pdaf_region
            || !c.defocus_um.is_finite()
            || c.defocus_um.abs() > 1e7
            || !c.sigma_um.is_finite()
            || c.sigma_um <= 0.0
            || !c.confidence.is_finite()
            || !c.pkr.is_finite()
            || !c.hv_ratio.is_finite()
            || !c.clipped_fraction.is_finite()
        {
            continue;
        }
        let conf = c.confidence.clamp(0.0, 1.0);
        let hv = c.hv_ratio.clamp(0.0, 1.0);
        let clip = c.clipped_fraction.clamp(0.0, 1.0);
        if conf < cfg.min_cell_phase_conf || hv < 0.06 || clip >= 0.85 {
            continue;
        }
        let hv_fac = (hv / 0.35).clamp(0.18, 1.0);
        let clip_fac = (1.0 - clip).clamp(0.15, 1.0);
        let pkr_fac = ((c.pkr.max(1.0) - 0.85) / 1.15).clamp(0.25, 1.0);
        let sig = c.sigma_um.clamp(1.0, 50_000.0);
        let qual = conf * hv_fac * clip_fac * pkr_fac;
        let cw = tap_center_cell_weight(mask.rows(), mask.cols(), i, tap_center);
        let ew = mw * cw;
        // Weight robust median slightly superlinearly in `ew` so clean interior/tap-center cells
        // always dominate partial border-bleed coarse tiles or peripheral edge intrusions.
        let prec = (ew * qual) / (sig * sig);
        if !prec.is_finite() || prec <= 0.0 {
            continue;
        }
        d_arr[m] = clamp_ordered(c.defocus_um, -100_000.0, 100_000.0);
        s_arr[m] = sig;
        mw_arr[m] = if tap_center.is_some() { ew } else { mw };
        conf_arr[m] = qual;
        prec_arr[m] = prec;
        valid_mw_sum += mw;
        valid_mw2_sum += mw * mw;
        m += 1;
    }

    let mean_hv = if hv_den > 1e-12 {
        (hv_num / hv_den).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let valid_neff = if valid_mw2_sum > 1e-18 {
        (valid_mw_sum * valid_mw_sum) / valid_mw2_sum
    } else {
        0.0
    };
    let valid_area = (valid_mw_sum / (n as f64)).clamp(0.0, 1.0);
    if m < req_cnt || valid_neff < req_neff || valid_mw_sum < req_sum {
        let st = if m == 0 {
            MaskSupportStatus::LowSignalQuality
        } else {
            MaskSupportStatus::InsufficientEffectiveArea
        };
        let mut out = MaskedPhaseReduction::invalid(st, valid_neff, valid_area);
        out.mean_hv_ratio = mean_hv;
        return out;
    }

    // Mask-area- and confidence-weighted median + MAD/sigma outlier trimming.
    // Deliberately omits `1/sigma^2` during mode selection so a small in-focus foreground slat
    // or peripheral edge (tiny `sigma`) cannot outweigh a larger, defocused masked subject;
    // inverse-variance `prec_arr` is still used below to fuse the selected inlier cluster.
    let mut scratch = [(0.0_f64, 0.0_f64); MASK_GRID_MAX_CELLS];
    for k in 0..m {
        scratch[k] = (d_arr[k], mw_arr[k] * mw_arr[k] * conf_arr[k]);
    }
    let d_med = weighted_median(&mut scratch, m);

    for k in 0..m {
        scratch[k] = (s_arr[k], mw_arr[k] * conf_arr[k]);
    }
    let sig_med = weighted_median(&mut scratch, m).max(1.5);

    for k in 0..m {
        scratch[k] = (
            (d_arr[k] - d_med).abs(),
            mw_arr[k] * mw_arr[k] * conf_arr[k],
        );
    }
    let mad = 1.482_6 * weighted_median(&mut scratch, m);
    // Cap `s_rob` relative to `sig_med` so a 30%-weight outlier cluster cannot blow up MAD and
    // escape trimming.
    let s_rob = mad.min(2.2 * sig_med).max(0.75 * sig_med).max(2.0);

    let mut total_prec = 0.0_f64;
    let mut in_prec = 0.0_f64;
    let mut in_d_num = 0.0_f64;
    let mut in_mw = 0.0_f64;
    let mut in_mw2 = 0.0_f64;
    let mut in_conf_num = 0.0_f64;
    let mut in_cnt = 0u16;
    let mut trim_cnt = 0u16;

    // Secondary outlier-cluster accumulator (surfaces residual in-mask clutter without averaging).
    let mut out_prec = 0.0_f64;
    let mut out_d_num = 0.0_f64;
    let mut out_mw = 0.0_f64;
    let mut out_conf_num = 0.0_f64;

    for k in 0..m {
        let p = prec_arr[k];
        total_prec += p;
        let scale = s_arr[k].max(s_rob);
        let resid = (d_arr[k] - d_med).abs();
        if resid <= cfg.phase_outlier_sigma_mult * scale {
            // Mild Huber tempering near the trim boundary.
            let u = resid / scale.max(1e-6);
            let huber = if u > 1.6 { 1.6 / u } else { 1.0 };
            let pe = p * huber;
            in_prec += pe;
            in_d_num += pe * d_arr[k];
            in_mw += mw_arr[k];
            in_mw2 += mw_arr[k] * mw_arr[k];
            in_conf_num += mw_arr[k] * conf_arr[k];
            in_cnt = in_cnt.saturating_add(1);
        } else {
            trim_cnt = trim_cnt.saturating_add(1);
            out_prec += p;
            out_d_num += p * d_arr[k];
            out_mw += mw_arr[k];
            out_conf_num += mw_arr[k] * conf_arr[k];
        }
    }

    let in_neff = if in_mw2 > 1e-18 {
        (in_mw * in_mw) / in_mw2
    } else {
        0.0
    };
    let in_area = (in_mw / (n as f64)).clamp(0.0, 1.0);
    if (in_cnt as usize) < req_cnt || in_prec <= 1e-15 || in_mw <= 1e-9 || in_neff < 1.3 {
        let mut out = MaskedPhaseReduction::invalid(
            MaskSupportStatus::InsufficientEffectiveArea,
            in_neff,
            in_area,
        );
        out.mean_hv_ratio = mean_hv;
        out.trimmed_cells = trim_cnt;
        return out;
    }

    let mean_d = in_d_num / in_prec;
    // Propagate both statistical inverse-variance precision and empirical inter-cell dispersion.
    let mut var_resid_num = 0.0_f64;
    for k in 0..m {
        let scale = s_arr[k].max(s_rob);
        if (d_arr[k] - d_med).abs() <= cfg.phase_outlier_sigma_mult * scale {
            let diff = d_arr[k] - mean_d;
            var_resid_num += prec_arr[k] * diff * diff;
        }
    }
    let dof_denom = (in_neff - 1.0).max(1.0);
    let chi2_red = (var_resid_num / dof_denom).max(1.0);
    let var_fused = (chi2_red / in_prec).max(1.0);
    let sigma_um = var_fused.sqrt().clamp(1.2, 50_000.0);
    let mean_conf = (in_conf_num / in_mw).clamp(0.0, 1.0);
    // Smooth low-area confidence scaling without hard cliffs.
    let area_conf = (in_neff / (req_neff + 1.5)).clamp(0.35, 1.0);
    let conf_out = (mean_conf * area_conf).clamp(0.0, 1.0);
    let trimmed_frac = if total_prec > 1e-15 {
        (out_prec / total_prec).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Only report a secondary peak when the outlier cluster itself has high interior mask affinity
    // (genuine in-mask bimodal split, NOT low-weight border bleed).
    let secondary_peak = if trim_cnt >= 2 && out_prec > 0.30 * total_prec && out_mw > 0.35 * in_mw {
        let sec_d = out_d_num / out_prec;
        let sec_sig = (1.0 / out_prec).sqrt().clamp(2.0, 50_000.0);
        let mean_in_mw = in_mw / f64::from(in_cnt.max(1));
        let mean_out_mw = out_mw / f64::from(trim_cnt.max(1));
        let affinity = (mean_out_mw / mean_in_mw.max(0.1)).clamp(0.05, 0.95);
        let sec_score =
            ((out_conf_num / out_mw.max(1e-6)) * (out_mw / (in_mw + out_mw))).clamp(0.02, 1.0);
        if mean_out_mw >= 0.55 && (sec_d - mean_d).abs() > 2.5 * sigma_um.max(sec_sig) {
            Some(PhasePeakCandidate::new(sec_d, sec_sig, sec_score, affinity))
        } else {
            None
        }
    } else {
        None
    };

    MaskedPhaseReduction {
        valid: true,
        status: MaskSupportStatus::Ok,
        defocus_um: mean_d,
        sigma_um,
        confidence: conf_out,
        effective_cells: in_neff,
        effective_area_frac: in_area,
        inlier_cells: in_cnt,
        trimmed_cells: trim_cnt,
        trimmed_weight_frac: trimmed_frac,
        mean_hv_ratio: mean_hv,
        secondary_peak,
    }
}

/// Reduces per-cell multi-band directional contrast using strict
/// `subject_weight * (1 - obstacle_ignore)` masking, partial-tile clutter outlier trimming, and
/// graceful low-effective-area fallback (zero division by zero; rejects a lone noisy pixel/tile).
pub fn reduce_masked_contrast(
    mask: &MaskWeights,
    cells: &[ContrastCellObs],
    cfg: &Stage3FusionConfig,
) -> MaskedContrastReduction {
    reduce_masked_contrast_inner(mask, cells, None, cfg)
}

/// Reduces per-cell multi-band directional contrast for an explicit user tap, combining strict
/// `subject_weight * (1 - obstacle_ignore)` masking with smooth Gaussian tap-center weighting
/// around `tap_center_norm` (`[0.5, 0.5]` for a centered tap box) so peripheral foreground
/// contrast spikes near the ROI edge cannot hijack a center-on-background tap.
#[must_use]
pub fn reduce_masked_contrast_centered(
    mask: &MaskWeights,
    cells: &[ContrastCellObs],
    tap_center_norm: [f64; 2],
    cfg: &Stage3FusionConfig,
) -> MaskedContrastReduction {
    reduce_masked_contrast_inner(mask, cells, Some(tap_center_norm), cfg)
}

fn reduce_masked_contrast_inner(
    mask: &MaskWeights,
    cells: &[ContrastCellObs],
    tap_center: Option<[f64; 2]>,
    cfg: &Stage3FusionConfig,
) -> MaskedContrastReduction {
    let cfg = cfg.sanitized();
    let n = mask.cell_count();
    if n == 0 {
        return MaskedContrastReduction::invalid(MaskSupportStatus::EmptyGrid, 0.0, 0.0);
    }
    if cells.len() < n {
        return MaskedContrastReduction::invalid(MaskSupportStatus::DimensionMismatch, 0.0, 0.0);
    }
    let (mask_sum_w, mask_n_eff, mask_area) = mask.support_stats();
    let (req_neff, req_sum, req_cnt) = cfg.support_thresholds(n);
    if mask_sum_w < req_sum || mask_n_eff < req_neff {
        return MaskedContrastReduction::invalid(
            MaskSupportStatus::InsufficientEffectiveArea,
            mask_n_eff,
            mask_area,
        );
    }

    let mut idxs = [0usize; MASK_GRID_MAX_CELLS];
    let mut mw_arr = [0.0_f64; MASK_GRID_MAX_CELLS];
    let mut w_arr = [0.0_f64; MASK_GRID_MAX_CELLS];
    let mut hi_arr = [0.0_f64; MASK_GRID_MAX_CELLS];
    let mut lo_arr = [0.0_f64; MASK_GRID_MAX_CELLS];
    let mut m = 0usize;

    for (i, c) in cells.iter().take(n).enumerate() {
        let mw = mask.effective_weight(i);
        if mw < cfg.min_cell_mask_weight {
            continue;
        }
        let ok = c.fv_hi_h.is_finite()
            && c.fv_hi_v.is_finite()
            && c.fv_lo_h.is_finite()
            && c.fv_lo_v.is_finite()
            && c.luma.is_finite()
            && c.noise_floor_hi.is_finite()
            && c.noise_floor_lo.is_finite()
            && c.clipped_fraction.is_finite();
        if !ok {
            continue;
        }
        let clip = c.clipped_fraction.clamp(0.0, 1.0);
        if clip >= 0.90 {
            continue;
        }
        // Downweight specular-clipped tiles so bokeh highlights never corrupt masked CDAF.
        let spec_w = if clip > 0.04 {
            (1.0 - 1.1 * (clip - 0.04)).clamp(0.10, 1.0)
        } else {
            1.0
        };
        let hi = c.fv_hi_h.max(0.0) + c.fv_hi_v.max(0.0);
        let lo = c.fv_lo_h.max(0.0) + c.fv_lo_v.max(0.0);
        if !hi.is_finite() || !lo.is_finite() || hi > 1e12 || lo > 1e12 {
            continue;
        }
        let cw = tap_center_cell_weight(mask.rows(), mask.cols(), i, tap_center);
        let ew = if tap_center.is_some() { mw * cw } else { mw };
        idxs[m] = i;
        mw_arr[m] = ew;
        w_arr[m] = ew * spec_w;
        hi_arr[m] = hi;
        lo_arr[m] = lo;
        m += 1;
    }

    if m < req_cnt {
        return MaskedContrastReduction::invalid(MaskSupportStatus::LowSignalQuality, 0.0, 0.0);
    }

    // Robust weighted median of subject high- and low-band contrast (stops partial border tiles
    // leaking a 10x background/fence edge from injecting a false contrast peak).
    let mut scratch = [(0.0_f64, 0.0_f64); MASK_GRID_MAX_CELLS];
    for k in 0..m {
        scratch[k] = (hi_arr[k], w_arr[k] * mw_arr[k]);
    }
    let med_hi = weighted_median(&mut scratch, m);
    for k in 0..m {
        scratch[k] = ((hi_arr[k] - med_hi).abs(), w_arr[k] * mw_arr[k]);
    }
    let mad_hi = 1.482_6 * weighted_median(&mut scratch, m);
    let hi_cap = med_hi + cfg.contrast_border_outlier_mult * med_hi.max(mad_hi).max(1e-6);

    for k in 0..m {
        scratch[k] = (lo_arr[k], w_arr[k] * mw_arr[k]);
    }
    let med_lo = weighted_median(&mut scratch, m);
    for k in 0..m {
        scratch[k] = ((lo_arr[k] - med_lo).abs(), w_arr[k] * mw_arr[k]);
    }
    let mad_lo = 1.482_6 * weighted_median(&mut scratch, m);
    let lo_cap = med_lo + cfg.contrast_border_outlier_mult * med_lo.max(mad_lo).max(1e-6);

    let mut sum_w = 0.0_f64;
    let mut sum_w2 = 0.0_f64;
    let mut raw_kept_w = 0.0_f64;
    let mut acc_hi_h = 0.0_f64;
    let mut acc_hi_v = 0.0_f64;
    let mut acc_lo_h = 0.0_f64;
    let mut acc_lo_v = 0.0_f64;
    let mut acc_nf_hi = 0.0_f64;
    let mut acc_nf_lo = 0.0_f64;
    let mut acc_luma = 0.0_f64;
    let mut trimmed = 0u16;
    let mut kept = 0usize;

    for k in 0..m {
        let trim_max_w = if tap_center.is_some() {
            cfg.contrast_border_trim_max_w.max(0.72)
        } else {
            cfg.contrast_border_trim_max_w
        };
        let is_partial = mw_arr[k] < trim_max_w;
        if is_partial && (hi_arr[k] > hi_cap || lo_arr[k] > lo_cap) {
            trimmed = trimmed.saturating_add(1);
            continue;
        }
        let w = w_arr[k];
        let c = &cells[idxs[k]];
        sum_w += w;
        sum_w2 += w * w;
        raw_kept_w += mask.effective_weight(idxs[k]);
        acc_hi_h += w * c.fv_hi_h.max(0.0);
        acc_hi_v += w * c.fv_hi_v.max(0.0);
        acc_lo_h += w * c.fv_lo_h.max(0.0);
        acc_lo_v += w * c.fv_lo_v.max(0.0);
        let nf_hi = if c.noise_floor_hi.is_finite() {
            c.noise_floor_hi.clamp(0.0, 1e12)
        } else {
            0.0
        };
        let nf_lo = if c.noise_floor_lo.is_finite() {
            c.noise_floor_lo.clamp(0.0, 1e12)
        } else {
            0.0
        };
        acc_nf_hi += w * nf_hi;
        acc_nf_lo += w * nf_lo;
        acc_luma += w * c.luma.clamp(0.0, 1.0);
        kept += 1;
    }

    let n_eff = if sum_w2 > 1e-18 {
        (sum_w * sum_w) / sum_w2
    } else {
        0.0
    };
    let area = (sum_w / (n as f64)).clamp(0.0, 1.0);
    let support_w = if tap_center.is_some() {
        raw_kept_w
    } else {
        sum_w
    };
    if kept < req_cnt || sum_w <= 1e-12 || support_w < 0.85 * req_sum || n_eff < 1.3 {
        return MaskedContrastReduction::invalid(
            MaskSupportStatus::InsufficientEffectiveArea,
            n_eff,
            area,
        );
    }

    let inv_w = 1.0 / sum_w;
    let fv_hi_h = acc_hi_h * inv_w;
    let fv_hi_v = acc_hi_v * inv_w;
    let fv_lo_h = acc_lo_h * inv_w;
    let fv_lo_v = acc_lo_v * inv_w;
    let fv_hi = fv_hi_h + fv_hi_v;
    let fv_lo = fv_lo_h + fv_lo_v;
    let nf_hi = acc_nf_hi * inv_w;
    let nf_lo = acc_nf_lo * inv_w;
    let sig_hi = (fv_hi - nf_hi).max(0.0);
    let sig_lo = (fv_lo - nf_lo).max(0.0);
    let inv_sqrt_n = 1.0 / n_eff.max(1.0).sqrt();
    let sd_hi = ((0.35 * nf_hi + 0.035 * sig_hi) * inv_sqrt_n).max(1e-6);
    let sd_lo = ((0.35 * nf_lo + 0.030 * sig_lo) * inv_sqrt_n).max(1e-6);
    let luma = (acc_luma * inv_w).clamp(0.0, 1.0);
    let tot_dir = fv_hi + 0.5 * fv_lo;
    let v_dir = fv_hi_v + 0.5 * fv_lo_v;
    let horiz_dom = tot_dir > 2.0 * (nf_hi + 0.5 * nf_lo) && v_dir >= 0.82 * tot_dir;

    MaskedContrastReduction {
        valid: true,
        status: MaskSupportStatus::Ok,
        fv_hi,
        fv_lo,
        fv_hi_h,
        fv_hi_v,
        fv_lo_h,
        fv_lo_v,
        noise_floor_hi: nf_hi,
        noise_floor_lo: nf_lo,
        sig_hi,
        sig_lo,
        noise_sd_hi: sd_hi,
        noise_sd_lo: sd_lo,
        luma,
        effective_cells: n_eff,
        effective_area_frac: area,
        trimmed_cells: trimmed,
        horizontal_dominant: horiz_dom,
    }
}

/// Estimates signed focus direction and target extension from two masked multi-band contrast
/// observations captured at distinct optical planes `z1_um` and `z2_um` (`#![no_std]`, zero heap).
///
/// Under Gaussian through-focus contrast `S_b(z) = S_{b,0} exp(-(z - z*)^2 / (2 w_b^2))`,
/// `ln(S_b(z2) / S_b(z1)) = ((z2 - z1) / w_b^2) * (z* - 0.5 * (z1 + z2))`.
pub fn estimate_two_frame_masked_dfd(
    z1_um: f64,
    c1: &MaskedContrastReduction,
    z2_um: f64,
    c2: &MaskedContrastReduction,
    f_number: f64,
    stroke_um: f64,
) -> Option<MaskedDfdEstimate> {
    if !c1.valid
        || !c2.valid
        || !z1_um.is_finite()
        || !z2_um.is_finite()
        || !stroke_um.is_finite()
        || stroke_um <= 0.0
    {
        return None;
    }
    let step = z2_um - z1_um;
    if !step.is_finite() || step.abs() < 4.0 || step.abs() > 1e7 {
        return None;
    }
    let ap_scale = if f_number.is_finite() && f_number > 0.5 {
        (f_number / 2.8).clamp(0.4, 8.0)
    } else {
        1.0
    };
    let w_hi = NOMINAL_CDAF_SIGMA_HI_UM * ap_scale;
    let w_lo = NOMINAL_CDAF_SIGMA_LO_UM * ap_scale;
    let mid = 0.5 * (z1_um + z2_um);
    if !mid.is_finite() || mid.abs() > 1e7 {
        return None;
    }
    let max_span = stroke_um.clamp(200.0, 1e7);

    // Common-mode floor-calibrated change z-score per band (rejects flat-wall read-noise drift).
    let band_delta_snr =
        |s1: f64, sd1: f64, nf1: f64, s2: f64, sd2: f64, nf2: f64| -> Option<f64> {
            if !s1.is_finite()
                || !s2.is_finite()
                || !sd1.is_finite()
                || !sd2.is_finite()
                || !nf1.is_finite()
                || !nf2.is_finite()
                || s1 < 0.0
                || s2 < 0.0
                || sd1 < 0.0
                || sd2 < 0.0
                || nf1 < 0.0
                || nf2 < 0.0
                || s1 > 1e12
                || s2 > 1e12
                || sd1 > 1e12
                || sd2 > 1e12
                || nf1 > 1e12
                || nf2 > 1e12
            {
                return None;
            }
            let f1 = contrast_floor_sd(s1, sd1, nf1);
            let f2 = contrast_floor_sd(s2, sd2, nf2);
            Some((s2 - s1) / f1.hypot(f2).max(1e-6))
        };
    let d_hi_floor = band_delta_snr(
        c1.sig_hi,
        c1.noise_sd_hi,
        c1.noise_floor_hi,
        c2.sig_hi,
        c2.noise_sd_hi,
        c2.noise_floor_hi,
    );
    let d_lo_floor = band_delta_snr(
        c1.sig_lo,
        c1.noise_sd_lo,
        c1.noise_floor_lo,
        c2.sig_lo,
        c2.noise_sd_lo,
        c2.noise_floor_lo,
    );
    let dual_coherent = match (d_hi_floor, d_lo_floor) {
        (Some(dh), Some(dl)) => {
            dh * dl > 0.0 && dh.abs() >= 1.75 && dl.abs() >= 1.75 && dh.hypot(dl) >= 2.95
        }
        _ => false,
    };

    let band_est = |pair: ((f64, f64, f64), (f64, f64, f64)),
                    other_d: Option<f64>,
                    w: f64|
     -> Option<(f64, f64, f64)> {
        let ((s1, sd1, nf1), (s2, sd2, nf2)) = pair;
        let d_snr = band_delta_snr(s1, sd1, nf1, s2, sd2, nf2)?;
        if s1 <= 0.0 || s2 <= 0.0 {
            return None;
        }
        let min_snr = 2.4;
        if s1 < min_snr * sd1 || s2 < min_snr * sd2 {
            return None;
        }
        // Require real optical contrast above the baseline noise floor on the sharper frame.
        let (s_max, f_max, nf_max) = if s2 >= s1 {
            (s2, contrast_floor_sd(s2, sd2, nf2), nf2.max(nf1))
        } else {
            (s1, contrast_floor_sd(s1, sd1, nf1), nf1.max(nf2))
        };
        if s_max < 3.4 * f_max || (nf_max > 0.0 && s_max < 4.8 * nf_max) {
            return None;
        }
        let min_d_snr = if dual_coherent { 1.75 } else { 2.75 };
        if d_snr.abs() < min_d_snr {
            return None;
        }
        // Reject single-band noise spikes when the companion band dropped significantly in the
        // opposite direction (physical optical defocus moves both frequency bands coherently).
        if let Some(od) = other_d {
            if od * d_snr < 0.0 && od.abs() >= 0.90 {
                return None;
            }
        }
        let f1 = contrast_floor_sd(s1, sd1, nf1);
        let f2 = contrast_floor_sd(s2, sd2, nf2);
        let lr = ln_f64((s2 / s1).clamp(1e-4, 1e4));
        let offset = clamp_ordered(lr * (w * w) / step, -max_span, max_span);
        let lr_sd = (f1 / s1).hypot(f2 / s2);
        // Include width-model uncertainty (`±28%` scene spatial-frequency dispersion).
        let stat_sig = lr_sd * (w * w) / step.abs();
        let model_sig = 0.35 * offset.abs() + 0.25 * w;
        let sig = stat_sig.hypot(model_sig).max(8.0);
        Some((mid + offset, sig, d_snr))
    };

    let hi = band_est(
        (
            (c1.sig_hi, c1.noise_sd_hi, c1.noise_floor_hi),
            (c2.sig_hi, c2.noise_sd_hi, c2.noise_floor_hi),
        ),
        d_lo_floor,
        w_hi,
    );
    let lo = band_est(
        (
            (c1.sig_lo, c1.noise_sd_lo, c1.noise_floor_lo),
            (c2.sig_lo, c2.noise_sd_lo, c2.noise_floor_lo),
        ),
        d_hi_floor,
        w_lo,
    );
    let (z_raw, sig, d_snr) = match (hi, lo) {
        (Some((zh, sh, dh)), Some((zl, sl, dl))) => {
            if dh * dl < 0.0 {
                return None;
            }
            let ph = 1.0 / (sh * sh);
            let pl = 1.0 / (sl * sl);
            let z = (ph * zh + pl * zl) / (ph + pl);
            let s = (1.0 / (ph + pl)).sqrt();
            let ds = if dh.abs() >= dl.abs() { dh } else { dl };
            (z, s, ds)
        }
        (Some(v), None) | (None, Some(v)) => v,
        (None, None) => return None,
    };
    let dir = if (d_snr > 0.0 && step > 0.0) || (d_snr < 0.0 && step < 0.0) {
        1
    } else {
        -1
    };
    Some(MaskedDfdEstimate {
        z_est_um: clamp_ordered(z_raw, 0.0, max_span),
        sigma_um: sig,
        direction_sign: dir,
        delta_snr: d_snr.abs(),
    })
}

/// Heavy-tailed Student-t (`df = 2`) unnormalized log-kernel `-1.5 * ln(1 + u^2 / 2)`
/// (overflow-safe across all finite `u`).
#[inline]
fn student_t2_log_kernel(u: f64) -> f64 {
    let uc = if u.is_finite() {
        u.clamp(-1e6, 1e6)
    } else {
        1e6
    };
    -1.5 * ln_f64(1.0 + 0.5 * uc * uc)
}

/// Exact thin-lens focus-extension Jacobian `|dz_proj / dz_anchor| = r * (z_proj / z_anchor)^2`
/// under perpendicular depth scaling `d_proj = r * d_anchor` (reduces to `1 / r` for `d >> f`).
#[inline]
fn depth_ratio_jacobian(z_anchor_um: f64, z_proj_um: f64, depth_ratio: f64) -> f64 {
    let r = depth_ratio.clamp(0.25, 4.0);
    let raw = if z_anchor_um.is_finite() && z_proj_um.is_finite() && z_anchor_um >= 1.0 {
        let q = (z_proj_um / z_anchor_um).clamp(0.0, 16.0);
        r * q * q
    } else {
        1.0 / r
    };
    if raw.is_finite() && raw > 0.0 {
        raw.clamp(0.25, 8.0)
    } else {
        (1.0 / r).clamp(0.25, 8.0)
    }
}

/// Resolves a [`MultiPeakPhaseObs`] (`<= 3` peaks + wide-bump/saturation) without ever averaging
/// well-separated peaks, blocking false green locks when secondary-peak posterior mass exceeds
/// `cfg.max_secondary_peak_mass`, and applying a backlash-safe damped (`~85–90%`) first jump on
/// wide-bump extreme-defocus reads.
pub fn resolve_multi_peak_phase(
    obs: &MultiPeakPhaseObs,
    ctx: &MultiPeakContext,
    cfg: &Stage3FusionConfig,
) -> MultiPeakResolution {
    let cfg = cfg.sanitized();
    if !ctx.cur_z_um.is_finite()
        || ctx.cur_z_um.abs() > 1e7
        || !ctx.z_min_um.is_finite()
        || !ctx.z_max_um.is_finite()
        || !ctx.r_crit_um.is_finite()
    {
        return MultiPeakResolution::INVALID;
    }
    if obs.hv_ratio.is_finite() && obs.hv_ratio < 0.06 {
        return MultiPeakResolution::INVALID;
    }
    let (z_lo, z_hi) = if ctx.z_min_um <= ctx.z_max_um {
        (ctx.z_min_um.clamp(-1e6, 1e7), ctx.z_max_um.clamp(-1e6, 1e7))
    } else {
        (ctx.z_max_um.clamp(-1e6, 1e7), ctx.z_min_um.clamp(-1e6, 1e7))
    };
    let r_crit = ctx.r_crit_um.max(1.0);
    let ups = if ctx.um_per_step.is_finite() && ctx.um_per_step > 0.0 {
        ctx.um_per_step.max(0.05)
    } else {
        1.0
    };
    let gain = if ctx.gain_est.is_finite() && ctx.gain_est > 0.0 {
        ctx.gain_est.clamp(0.80, 1.25)
    } else {
        1.0
    };
    let width_px = if obs.peak_width_px.is_finite() && obs.peak_width_px > 0.0 {
        obs.peak_width_px
    } else {
        2.0
    };
    let is_wide = obs.wide_bump || obs.saturated || width_px >= cfg.wide_bump_width_px;
    let width_sigma_mult = if width_px > 3.0 {
        (1.0 + 0.30 * (width_px - 3.0)).min(6.0)
    } else {
        1.0
    } * if obs.saturated { 1.8 } else { 1.0 };

    // Collect valid candidate peaks and merge ONLY nearly coincident duplicates (`<= 0.85 r_crit`);
    // separated peaks remain strictly distinct modes and are NEVER averaged.
    let count = (obs.peak_count as usize).min(MAX_PHASE_PEAKS);
    let mut mz = [0.0_f64; MAX_PHASE_PEAKS];
    let mut ms = [0.0_f64; MAX_PHASE_PEAKS];
    let mut mscore = [0.0_f64; MAX_PHASE_PEAKS];
    let mut maff = [0.0_f64; MAX_PHASE_PEAKS];
    let mut k_modes = 0usize;

    for cand in obs.peaks.iter().take(count) {
        if !cand.defocus_um.is_finite()
            || !cand.sigma_um.is_finite()
            || cand.sigma_um <= 0.0
            || !cand.peak_score.is_finite()
            || cand.peak_score <= 0.0
            || !cand.mask_affinity.is_finite()
            || cand.mask_affinity <= 0.0
        {
            continue;
        }
        let dz = clamp_ordered(cand.defocus_um / gain, -100_000.0, 100_000.0);
        let z_raw = ctx.cur_z_um + dz;
        let sig = (cand.sigma_um.clamp(1.0, 50_000.0) * width_sigma_mult).min(50_000.0);
        let sc = cand.peak_score.clamp(1e-6, 1e6);
        let aff = cand.mask_affinity.clamp(0.01, 1.0);

        // Check whether this peak is a trivial sub-CoC duplicate of an existing mode.
        let mut merged = false;
        for j in 0..k_modes {
            let merge_tol = (0.75 * r_crit).min(0.85 * ms[j].min(sig));
            if (z_raw - mz[j]).abs() <= merge_tol {
                // Keep the stronger mode's location (still no cross-mode averaging).
                if sc * aff > mscore[j] * maff[j] {
                    mz[j] = z_raw;
                    ms[j] = sig.min(ms[j]);
                    maff[j] = aff;
                }
                mscore[j] += sc;
                merged = true;
                break;
            }
        }
        if !merged && k_modes < MAX_PHASE_PEAKS {
            mz[k_modes] = z_raw;
            ms[k_modes] = sig;
            mscore[k_modes] = sc;
            maff[k_modes] = aff;
            k_modes += 1;
        }
    }

    if k_modes == 0 {
        return MultiPeakResolution::INVALID;
    }

    // Score each distinct mode by correlation strength, subject-mask affinity, domain validity,
    // optional heavy-tailed prior, and optional 2-frame masked blur/contrast consistency.
    let mut log_w = [0.0_f64; MAX_PHASE_PEAKS];
    let mut max_lw = f64::NEG_INFINITY;
    for j in 0..k_modes {
        let mut lw = ln_f64(mscore[j]) + cfg.mask_affinity_strength * ln_f64(maff[j]);

        // Penalize candidate harmonics falling far outside physical actuator travel.
        let out_um = if mz[j] < z_lo {
            z_lo - mz[j]
        } else if mz[j] > z_hi {
            mz[j] - z_hi
        } else {
            0.0
        };
        if out_um > 0.0 {
            let u = out_um / ms[j].max(2.0 * r_crit);
            lw -= 0.5 * (u * u).min(24.0);
        }

        // Prior consistency (reframe memory, borrowed inner phase, or coarse size backup).
        if let Some((zp, sp)) = ctx.prior {
            if zp.is_finite() && sp.is_finite() && sp > 0.0 {
                let denom = ms[j].hypot(sp).max(1.0);
                lw += student_t2_log_kernel((mz[j] - zp) / denom);
            }
        }

        // 2-frame masked DfD consistency (breaks equal-height repeating-stripe ties in 1 step).
        if let Some(dfd) = ctx.dfd {
            if dfd.z_est_um.is_finite() && dfd.sigma_um.is_finite() && dfd.sigma_um > 0.0 {
                let denom = ms[j].hypot(dfd.sigma_um).max(1.0);
                lw += student_t2_log_kernel((mz[j] - dfd.z_est_um) / denom);
            }
        }

        // Monotonic contrast-trend check: if the lens stepped from `z_prev` to `z_cur` closer to
        // mode `j` yet masked contrast dropped significantly (or farther yet rose significantly),
        // mode `j` is a false periodic harmonic.
        if let Some((z_prev, s_prev, z_cur, s_cur, sd)) = ctx.contrast_trend {
            if z_prev.is_finite()
                && s_prev.is_finite()
                && z_cur.is_finite()
                && s_cur.is_finite()
                && sd.is_finite()
                && sd >= 0.0
                && z_prev.abs() <= 1e7
                && z_cur.abs() <= 1e7
            {
                let sd_c = sd.clamp(1e-6, 1e12);
                let d_snr = (s_cur - s_prev) / (core::f64::consts::SQRT_2 * sd_c);
                if d_snr.is_finite() && d_snr.abs() >= 1.8 {
                    let dist_prev = (mz[j] - z_prev).abs();
                    let dist_cur = (mz[j] - z_cur).abs();
                    let approached = dist_cur + 0.5 * r_crit < dist_prev;
                    let receded = dist_cur > dist_prev + 0.5 * r_crit;
                    let strength = (d_snr.abs() - 1.2).clamp(0.0, 4.5);
                    if (approached && d_snr < 0.0) || (receded && d_snr > 0.0) {
                        lw -= 1.35 * strength;
                    } else if (approached && d_snr > 0.0) || (receded && d_snr < 0.0) {
                        lw += 0.65 * strength;
                    }
                }
            }
        }

        // Harmonic plane already visited and refuted by absent high-band subject contrast.
        if let Some(vz) = ctx.vetoed_mode_z_um {
            if vz.is_finite() && (mz[j] - vz).abs() <= (2.2 * r_crit).max(3.0 * ups) {
                lw -= 6.5;
            }
        }

        log_w[j] = lw;
        if lw > max_lw {
            max_lw = lw;
        }
    }

    let mut weights = [0.0_f64; MAX_PHASE_PEAKS];
    let mut w_sum = 0.0_f64;
    for j in 0..k_modes {
        let w = exp_f64((log_w[j] - max_lw).max(-50.0));
        weights[j] = w;
        w_sum += w;
    }
    if w_sum > 0.0 {
        for w in &mut weights[..k_modes] {
            *w /= w_sum;
        }
    } else {
        weights[0] = 1.0;
    }

    // Pick argmax mode (STRICTLY a mode, never the weighted average of separated peaks).
    let mut best = 0usize;
    for j in 1..k_modes {
        if weights[j] > weights[best] {
            best = j;
        }
    }

    let mut mode_z = [0.0_f64; MAX_PHASE_PEAKS];
    for j in 0..k_modes {
        mode_z[j] = clamp_ordered(mz[j], z_lo, z_hi);
    }

    let sep_gate = (1.2 * r_crit).max(2.0 * ups);
    let mut sec_mass = 0.0_f64;
    let mut runner_up: Option<usize> = None;
    for j in 0..k_modes {
        if j == best {
            continue;
        }
        if (mode_z[j] - mode_z[best]).abs() > sep_gate {
            sec_mass += weights[j];
            if runner_up.is_none_or(|r| weights[j] > weights[r]) {
                runner_up = Some(j);
            }
        }
    }
    sec_mass = sec_mass.clamp(0.0, 1.0);

    let selected_z = mode_z[best];
    let selected_sig = ms[best];
    let ambiguous = sec_mass > cfg.max_secondary_peak_mass;

    if ambiguous {
        // Request a short one-way disambiguating probe move so 2-frame masked blur/contrast breaks
        // the tie on the next frame — never average the two peaks and never allow green lock.
        let alt_z = runner_up.map_or(selected_z, |r| mode_z[r]);
        let probe_z = if ctx.escalate_probe_to_mode {
            // Far-separated harmonics outside the low-band DfD basin: visit the nearer candidate
            // directly (still with `allow_green_lock: false`) so high-band contrast immediately
            // confirms or refutes it on the next frame without ever averaging the modes.
            if (alt_z - ctx.cur_z_um).abs() + r_crit < (selected_z - ctx.cur_z_um).abs() {
                alt_z
            } else {
                selected_z
            }
        } else {
            choose_disambig_probe_z(
                ctx.cur_z_um,
                selected_z,
                alt_z,
                r_crit,
                ups,
                ctx.seated_flank,
                (z_lo, z_hi),
            )
        };
        return MultiPeakResolution {
            valid: true,
            distinct_peaks: k_modes as u8,
            selected_z_um: selected_z,
            command_z_um: probe_z,
            sigma_um: selected_sig,
            mode_weights: weights,
            mode_z_um: mode_z,
            mode_sigma_um: ms,
            secondary_peak_mass: sec_mass,
            applied_damping: 1.0,
            damped_huge_defocus: false,
            needs_disambig_probe: true,
            allow_green_lock: false,
        };
    }

    // Backlash-safe damped (~85–90%) first jump on wide-bump / saturated / huge-defocus reads:
    // undershoots slightly so the 2nd read is crisp and the finishing trim continues in the EXACT
    // SAME motor direction with zero overshoot and zero gear reversal.
    let dz = selected_z - ctx.cur_z_um;
    let adz = dz.abs();
    let huge_min = cfg.huge_defocus_min_um.max(0.22 * (z_hi - z_lo).max(1.0));
    let is_huge_slew = adz >= cfg.huge_defocus_dof_mult * r_crit && adz >= huge_min;
    let should_damp = (is_wide && adz > 2.5 * r_crit.max(ups)) || is_huge_slew;
    let (command_z, damp, damped_flag) = if should_damp {
        let mut d = cfg.wide_bump_damping;
        // Slightly more conservative within [0.85, 0.90] when reversing onto a geared stepper or
        // when correlation peak is extremely broad, preventing overshoot under +12% slope error.
        let reversing_with_lash = ctx.has_backlash
            && ((dz < 0.0 && ctx.seated_flank >= 0) || (dz > 0.0 && ctx.seated_flank < 0));
        if reversing_with_lash {
            d -= 0.012;
        }
        if width_px >= 2.0 * cfg.wide_bump_width_px {
            d -= 0.010;
        }
        let d_clamped = d.clamp(0.85, 0.90);
        let cmd = clamp_ordered(ctx.cur_z_um + d_clamped * dz, z_lo, z_hi);
        (cmd, d_clamped, true)
    } else {
        (selected_z, 1.0, false)
    };

    let allow_lock = !ambiguous && !damped_flag && !is_wide && !obs.saturated;
    MultiPeakResolution {
        valid: true,
        distinct_peaks: k_modes as u8,
        selected_z_um: selected_z,
        command_z_um: command_z,
        sigma_um: selected_sig,
        mode_weights: weights,
        mode_z_um: mode_z,
        mode_sigma_um: ms,
        secondary_peak_mass: sec_mass,
        applied_damping: damp,
        damped_huge_defocus: damped_flag,
        needs_disambig_probe: false,
        allow_green_lock: allow_lock,
    }
}

/// Selects a short, backlash-friendly probe target that produces maximum 2-frame contrast/blur
/// discrimination between `z_a` and `z_b` while explicitly avoiding their midpoint `(z_a + z_b)/2`.
fn choose_disambig_probe_z(
    cur_z: f64,
    z_a: f64,
    z_b: f64,
    r_crit: f64,
    um_per_step: f64,
    seated_flank: i8,
    (z_lo, z_hi): (f64, f64),
) -> f64 {
    let mid = 0.5 * (z_a + z_b);
    let sep = (z_a - z_b).abs();
    // Pick the candidate nearer to `cur_z` (breaking ties by preserving the currently seated flank)
    // so a small one-way step enters its contrast basin and yields an immediate signed 2-frame blur.
    let da = (z_a - cur_z).abs();
    let db = (z_b - cur_z).abs();
    let prefer_b = if (da - db).abs() <= 1.5 * r_crit && seated_flank != 0 {
        let dir_b = z_b - cur_z;
        (seated_flank > 0 && dir_b > 0.0) || (seated_flank < 0 && dir_b < 0.0)
    } else {
        db < da
    };
    let toward = if prefer_b { z_b } else { z_a };
    let delta = toward - cur_z;
    let min_probe = (1.8 * r_crit).max(3.0 * um_per_step);
    let max_probe = (3.8 * r_crit).max(6.0 * um_per_step);
    let raw = if delta.abs() <= min_probe {
        // Already sitting near `toward`: step a small probe toward the interior/away side.
        let sign = if seated_flank < 0 && cur_z - min_probe >= z_lo {
            -1.0
        } else if cur_z + min_probe <= z_hi {
            1.0
        } else {
            -1.0
        };
        cur_z + sign * min_probe
    } else {
        let step_mag = delta.abs().min(max_probe).max(min_probe);
        cur_z + delta.signum() * step_mag.min(delta.abs())
    };
    let mut cand = clamp_ordered(raw, z_lo, z_hi);
    // Explicitly avoid landing on the naive average `(z_a + z_b) / 2` where both peaks have equal
    // distance and symmetric contrast.
    let mid_guard = (0.18 * sep).min(1.5 * r_crit);
    if sep > 2.0 * r_crit && (cand - mid).abs() < mid_guard {
        let shifted = if cand <= mid {
            mid - mid_guard
        } else {
            mid + mid_guard
        };
        let shifted_c = clamp_ordered(shifted, z_lo, z_hi);
        if (shifted_c - cur_z).abs() >= um_per_step {
            cand = shifted_c;
        }
    }
    cand
}

/// Fuses up to `K = 4` borrowed inner-PDAF anchors ([`CrossZonePhaseAnchor`]) using exact
/// thin-lens depth-ratio projection and heavy-tailed Student-t (`df = 2`) / Cauchy outlier
/// rejection so mislinked background never corrupts an isolated outer-zone subject.
///
/// - When `direct_phase_valid` is `true`, returns `skipped_direct_phase: true` immediately (zero
///   double-counting of inner-zone PDAF pixels).
/// - `reference_prior` is an optional independent target estimate `(z_ref_um, sigma_ref_um)` (from
///   reframe memory, 2-frame masked DfD/contrast, or size backup) used to reject mislinked
///   background anchors even when `K = 1` or all anchors hit the background.
pub fn fuse_cross_zone_anchors(
    lens: &LensSpec,
    cur_z_um: f64,
    stroke_um: f64,
    anchors: &[CrossZonePhaseAnchor],
    direct_phase_valid: bool,
    reference_prior: Option<(f64, f64)>,
    cfg: &Stage3FusionConfig,
) -> CrossZoneFusionResult {
    if direct_phase_valid {
        return CrossZoneFusionResult {
            skipped_direct_phase: true,
            ..CrossZoneFusionResult::NONE
        };
    }
    let cfg = cfg.sanitized();
    if !cur_z_um.is_finite()
        || cur_z_um.abs() > 1e7
        || !stroke_um.is_finite()
        || stroke_um <= 0.0
        || anchors.is_empty()
    {
        return CrossZoneFusionResult::NONE;
    }
    let stroke_um = stroke_um.min(1e7);

    let k_in = anchors.len().min(MAX_CROSS_ZONE_ANCHORS);
    let mut z_arr = [0.0_f64; MAX_CROSS_ZONE_ANCHORS];
    let mut s_arr = [0.0_f64; MAX_CROSS_ZONE_ANCHORS];
    let mut c_arr = [0.0_f64; MAX_CROSS_ZONE_ANCHORS];
    let mut m = 0usize;
    let mut rejected = 0u8;

    let ref_clean =
        reference_prior.filter(|(zr, sr)| zr.is_finite() && sr.is_finite() && *sr > 0.0);

    for a in anchors.iter().take(k_in) {
        if !a.defocus_um.is_finite()
            || !a.sigma_um.is_finite()
            || a.sigma_um <= 0.0
            || !a.same_object_conf.is_finite()
            || !a.depth_ratio.is_finite()
            || !a.angular_offset_rad.is_finite()
        {
            continue;
        }
        let conf = a.same_object_conf.clamp(0.0, 1.0);
        if conf < cfg.min_cross_zone_conf || !(0.25..=4.0).contains(&a.depth_ratio) {
            continue;
        }
        let z_anchor = clamp_ordered(cur_z_um + a.defocus_um, 0.0, stroke_um);
        let Some(z_proj) =
            project_extension_by_depth_ratio(lens, z_anchor, a.depth_ratio, stroke_um)
        else {
            continue;
        };
        let ang = a.angular_offset_rad.abs().min(1.30);
        // Small-angle-exact bounded `sin(ang)` approximation (no extra libm trig needed; exact to
        // < 0.2% on `[0, 1.3]`: `x - x^3/6 + x^5/120`).
        let a2 = ang * ang;
        let sin_ang = (ang * (1.0 - a2 / 6.0 + (a2 * a2) / 120.0)).clamp(0.0, 1.0);
        let jac = depth_ratio_jacobian(z_anchor, z_proj, a.depth_ratio);
        let tilt_sig = cfg.cross_zone_tilt_slack * sin_ang * z_proj.max(30.0);
        let sig_eff = ((a.sigma_um.clamp(1.5, 50_000.0) * jac).hypot(tilt_sig) / conf.sqrt())
            .clamp(2.0, 50_000.0);

        // Heavy-tailed Student-t (df = 3) / Cauchy contamination test against independent
        // outer-target evidence (`t_3(u) = (1 + u^2 / 3)^-2`): prevents a mislinked distant/near
        // background anchor from ever corrupting an isolated outer subject even when `K == 1`,
        // while accepting genuine same-subject links (`u <= 2.5`) at full reliability.
        if let Some((z_ref, s_ref)) = ref_clean {
            let comb_s = sig_eff.hypot(s_ref).max(8.0);
            let u = (z_proj - z_ref).abs() / comb_s;
            let t3_like = 1.0 / (1.0 + (u * u) / 3.0).powi(2);
            let bg_like = 0.22_f64;
            let pi = conf.min(0.88);
            let p_in = (pi * t3_like) / (pi * t3_like + (1.0 - pi) * bg_like).max(1e-12);
            if u > cfg.cross_zone_outlier_z && p_in < cfg.cross_zone_min_inlier_prob {
                rejected = rejected.saturating_add(1);
                continue;
            }
        }

        z_arr[m] = z_proj;
        s_arr[m] = sig_eff;
        c_arr[m] = conf;
        m += 1;
    }

    if m == 0 {
        return CrossZoneFusionResult {
            rejected_outliers: rejected,
            ..CrossZoneFusionResult::NONE
        };
    }

    // Inter-anchor heavy-tailed Student-t (df = 2) IRLS M-estimator initialized at the confidence-
    // and precision-weighted median (rejects minority mislinked background anchors even with zero
    // external prior!).
    let mut med_buf = [(0.0_f64, 0.0_f64); MAX_CROSS_ZONE_ANCHORS];
    for i in 0..m {
        // Weight median by `conf^2 / sigma` (bounded influence of sharp wrong background anchors).
        med_buf[i] = (z_arr[i], (c_arr[i] * c_arr[i]) / s_arr[i].max(4.0));
    }
    let mut mu = weighted_median(&mut med_buf, m);
    for _ in 0..4 {
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for i in 0..m {
            let r = (z_arr[i] - mu) / s_arr[i];
            // Cauchy / Student-t (df = 2) IRLS weight `3 / (2 + r^2)`.
            let wt = 1.0 / (1.0 + 0.5 * r * r);
            let p = wt / (s_arr[i] * s_arr[i]);
            num += p * z_arr[i];
            den += p;
        }
        if den > 1e-15 {
            mu = num / den;
        }
    }

    let mut sum_p = 0.0_f64;
    let mut sum_pz = 0.0_f64;
    let mut stay_out_prob = 1.0_f64;
    let mut inliers = 0u8;
    for i in 0..m {
        let r = (z_arr[i] - mu).abs() / s_arr[i];
        if m >= 2 && r > cfg.cross_zone_outlier_z {
            rejected = rejected.saturating_add(1);
            continue;
        }
        let wt = 1.0 / (1.0 + 0.5 * r * r);
        let p = wt / (s_arr[i] * s_arr[i]);
        sum_p += p;
        sum_pz += p * z_arr[i];
        stay_out_prob *= (1.0 - c_arr[i] * wt).clamp(0.0, 1.0);
        inliers = inliers.saturating_add(1);
    }

    if inliers == 0 || sum_p <= 1e-15 {
        return CrossZoneFusionResult {
            rejected_outliers: rejected,
            ..CrossZoneFusionResult::NONE
        };
    }

    let z_fused = clamp_ordered(sum_pz / sum_p, 0.0, stroke_um);
    // Inflate for any residual spread across surviving inliers.
    let mut chi2 = 0.0_f64;
    for i in 0..m {
        let r = (z_arr[i] - mu).abs() / s_arr[i];
        if m < 2 || r <= cfg.cross_zone_outlier_z {
            let d = (z_arr[i] - z_fused) / s_arr[i];
            chi2 += d * d;
        }
    }
    let spread = if inliers >= 2 {
        (chi2 / f64::from(inliers - 1)).max(1.0)
    } else {
        1.0
    };
    let sigma_fused = (spread / sum_p).sqrt().clamp(2.0, 50_000.0);
    let conf_fused = (1.0 - stay_out_prob).clamp(0.0, 1.0);

    CrossZoneFusionResult {
        valid: true,
        z_est_um: z_fused,
        sigma_um: sigma_fused,
        confidence: conf_fused,
        inlier_anchors: inliers,
        rejected_outliers: rejected,
        skipped_direct_phase: false,
    }
}

/// Primary information channel driving [`CooperativeFusionOutput`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FusionSource {
    /// Clean single-peak or disambiguated direct masked phase (or steady dark-stacked phase).
    DirectMaskedPhase,
    /// Ambiguous multi-peak phase requesting a 1-step blur/contrast disambiguation probe.
    MultiPeakProbe,
    /// Heavy-tailed borrowed inner-PDAF cross-zone anchor(s).
    BorrowedInnerPhase,
    /// Verified 3-point bracketed masked contrast peak.
    MaskedContrastPeak,
    /// 2-frame masked blur / contrast direction & scale estimate.
    MaskedDfd,
    /// Cosine-projected focus-and-reframe track distance memory.
    ReframeMemory,
    /// Coarse heavy-tailed apparent-size distance backup (first-jump guide only; never locks).
    SizeBackup,
    /// No informative optical or backup cue on this frame.
    Uninformative,
}

/// Per-frame Stage-3 inputs delivered to [`CooperativeOpticalFuser::fuse_frame`].
#[derive(Debug, Clone, Copy)]
pub struct CooperativeFusionInput<'a> {
    /// Monotonic frame timestamp (`ms`).
    pub timestamp_ms: f64,
    /// Current lens optical extension (`µm` from infinity).
    pub cur_z_um: f64,
    /// Active shooting aperture f-number.
    pub aperture_f: f64,
    /// Current seated actuator flank (`+1` Near, `-1` Far, `0` unseated).
    pub seated_flank: i8,
    /// Online phase-slope calibration gain (`1.0` nominal).
    pub gain_est: f64,
    /// Gyro angular speed (`rad/s`).
    pub gyro_omega_rad_s: f64,
    /// Explicit Stage-2 whip-pan reset flag.
    pub whip_pan: bool,
    /// Active Stage-2 tracker status.
    pub track_status: TrackStatus,
    /// Persistent Stage-2 track ID (`0` when untracked).
    pub track_id: u32,
    /// Cosine of camera reframe rotation `cos(Δθ)` (or `cos(θ_cur)/cos(θ_ref)`; `1.0` un-reframed).
    pub reframe_cosine: f64,
    /// Optional subject/obstacle mask paired with per-cell phase observations.
    pub masked_phase: Option<(&'a MaskWeights, &'a [PhaseCellObs])>,
    /// Optional explicit multi-peak / wide-bump / saturated phase observation (if both
    /// `masked_phase` and `multi_peak` are set, `multi_peak` supplies the peak structure on the
    /// same pixels — never double-counted!).
    pub multi_peak: Option<MultiPeakPhaseObs>,
    /// Optional subject/obstacle mask paired with per-cell multi-band contrast observations.
    pub masked_contrast: Option<(&'a MaskWeights, &'a [ContrastCellObs])>,
    /// Up to `K = 4` cross-zone borrowed inner-PDAF anchors (consulted only when direct phase is
    /// absent/unusable).
    pub cross_zone_anchors: &'a [CrossZonePhaseAnchor],
    /// Optional coarse apparent-size distance backup `(z_est_um, sigma_um, conf)`.
    pub size_backup: Option<SizeDistanceBackup>,
    /// Scene exposure value (`EV100`, enables stationary dark-frame phase stacking when dim).
    pub ev: f64,
}

impl<'a> CooperativeFusionInput<'a> {
    /// Minimal frame input at `(timestamp_ms, cur_z_um, aperture_f)` with all optional cues empty.
    pub const fn empty(timestamp_ms: f64, cur_z_um: f64, aperture_f: f64) -> Self {
        Self {
            timestamp_ms,
            cur_z_um,
            aperture_f,
            seated_flank: 1,
            gain_est: 1.0,
            gyro_omega_rad_s: 0.0,
            whip_pan: false,
            track_status: TrackStatus::Searching,
            track_id: 0,
            reframe_cosine: 1.0,
            masked_phase: None,
            multi_peak: None,
            masked_contrast: None,
            cross_zone_anchors: &[],
            size_backup: None,
            ev: 8.0,
        }
    }
}

/// Complete per-frame Stage-3 cooperative fusion result (zero heap).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CooperativeFusionOutput {
    /// Primary channel governing this frame's focus estimate.
    pub source: FusionSource,
    /// `true` when at least one optical or backup channel produced a finite focus estimate.
    pub has_estimate: bool,
    /// `true` when backed by genuine optical/reframed evidence (`false` for pure size backup).
    pub has_optical_support: bool,
    /// Posterior focus-extension estimate (`µm`).
    pub target_z_um: f64,
    /// Recommended actuator target extension for this step (`µm`, incorporating wide-bump damping
    /// or 2-peak disambiguation probe step).
    pub command_z_um: f64,
    /// Calibrated posterior 1-sigma uncertainty (`µm`).
    pub sigma_um: f64,
    /// Calibrated probability that `target_z_um` lies within critical DoF (`[0.0, 1.0]`).
    pub in_dof_prob: f64,
    /// Calibrated probability that `target_z_um` lies within standard DoF (`[0.0, 1.0]`).
    pub in_std_dof_prob: f64,
    /// Calibrated false-lock risk outside `2.2 * r_std` including secondary-peak mass (`[0.0, 1.0]`).
    pub false_lock_prob: f64,
    /// `true` iff green focus confirmation is safe (blocked on multi-peak ambiguity, wide-bump
    /// damped first jump, size-only prior, occlusion coast, and unfocusable/dark noise).
    pub lock_permitted: bool,
    /// Unresolved secondary phase-peak posterior mass (`[0.0, 1.0]`).
    pub secondary_peak_mass: f64,
    /// `true` when a wide-bump extreme-defocus damped (`~85–90%`) first jump was applied.
    pub damped_huge_defocus: bool,
    /// `true` when a short probe move was requested to break multi-peak phase ambiguity.
    pub needs_disambig_probe: bool,
    /// Number of stationary dim-light masked-phase frames coherently stacked (`0..=4`).
    pub dark_stack_frames: u8,
    /// `true` when `ReframeMemory` was flushed by a whip-pan or track-ID switch on this frame.
    pub reframe_flushed: bool,
    /// `true` when projected `ReframeMemory` contributed on this frame.
    pub reframe_applied: bool,
    /// `true` when coarse `SizeDistanceBackup` guided or contributed on this frame.
    pub size_backup_applied: bool,
    /// Masked phase reduction telemetry.
    pub phase: MaskedPhaseReduction,
    /// Multi-peak resolution telemetry.
    pub multi_peak: MultiPeakResolution,
    /// Masked multi-band contrast reduction telemetry.
    pub contrast: MaskedContrastReduction,
    /// Cross-zone borrowed inner-phase fusion telemetry.
    pub cross_zone: CrossZoneFusionResult,
    /// Optional 2-frame masked blur estimate on this frame.
    pub dfd: Option<MaskedDfdEstimate>,
}

/// Shared `#![no_std]` dual-band contrast node used by both Stage-3 [`CooperativeOpticalFuser`]
/// and Stage-4 phase-blind [`super::servo::ContinuousAfServo`] bracketing.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct MaskedCdafNode {
    pub(super) z_um: f64,
    pub(super) sig_hi: f64,
    pub(super) sd_hi: f64,
    pub(super) nf_hi: f64,
    pub(super) sig_lo: f64,
    pub(super) sd_lo: f64,
    pub(super) nf_lo: f64,
}

impl MaskedCdafNode {
    #[inline]
    pub(super) fn eff_sd_hi(self) -> f64 {
        contrast_floor_sd(self.sig_hi, self.sd_hi, self.nf_hi)
    }

    #[inline]
    pub(super) fn eff_sd_lo(self) -> f64 {
        contrast_floor_sd(self.sig_lo, self.sd_lo, self.nf_lo)
    }

    #[inline]
    pub(super) fn has_real_signal(self) -> bool {
        let hi_ok = self.sig_hi >= 4.6 * self.eff_sd_hi()
            && (self.nf_hi <= 0.0 || self.sig_hi >= 4.5 * self.nf_hi);
        let lo_ok = self.sig_lo >= 4.6 * self.eff_sd_lo()
            && (self.nf_lo <= 0.0 || self.sig_lo >= 4.5 * self.nf_lo);
        hi_ok || lo_ok
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct DarkPhaseStack {
    pose_z_um: f64,
    prec_sum: f64,
    prec_z_sum: f64,
    count: u8,
}

impl DarkPhaseStack {
    fn clear(&mut self) {
        *self = Self::default();
    }

    fn push(
        &mut self,
        pose_z_um: f64,
        z_meas_um: f64,
        sigma_um: f64,
        pose_tol_um: f64,
    ) -> (f64, f64, u8) {
        if self.count == 0
            || self.count >= MAX_MASKED_DARK_STACK
            || (pose_z_um - self.pose_z_um).abs() > pose_tol_um
        {
            if self.count >= MAX_MASKED_DARK_STACK
                && (pose_z_um - self.pose_z_um).abs() <= pose_tol_um
            {
                // Sliding exponential decay keeping effective count bounded at `MAX_MASKED_DARK_STACK`.
                let keep = f64::from(MAX_MASKED_DARK_STACK - 1) / f64::from(MAX_MASKED_DARK_STACK);
                self.prec_sum *= keep;
                self.prec_z_sum *= keep;
            } else {
                self.clear();
                self.pose_z_um = pose_z_um;
            }
        }
        let p = 1.0 / (sigma_um * sigma_um).max(1.0);
        // Student-t outlier guard inside dark stack.
        if self.prec_sum > 1e-12 {
            let mu = self.prec_z_sum / self.prec_sum;
            let s_comb = (1.0 / self.prec_sum + sigma_um * sigma_um).sqrt();
            if (z_meas_um - mu).abs() > 3.5 * s_comb {
                self.clear();
                self.pose_z_um = pose_z_um;
            }
        }
        self.prec_sum += p;
        self.prec_z_sum += p * z_meas_um;
        self.count = self.count.saturating_add(1).min(MAX_MASKED_DARK_STACK);
        (
            self.prec_z_sum / self.prec_sum,
            (1.0 / self.prec_sum).sqrt(),
            self.count,
        )
    }
}

/// Stateful `#![no_std]` zero-heap Stage-3 cooperative optical fuser maintaining strictly
/// separated, non-double-counted direct-phase, borrowed-phase, masked-contrast/DfD,
/// [`ReframeMemory`], and [`SizeDistanceBackup`] channels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CooperativeOpticalFuser {
    profile: CameraProfile,
    cfg: Stage3FusionConfig,
    z_min_um: f64,
    z_max_um: f64,
    /// Persistent across focus-and-reframe episodes; flushed immediately on whip-pan or ID change.
    reframe: ReframeMemory,
    /// Current-episode direct optical phase belief `(z_um, sigma_um, was_wide_bump)` plus last
    /// `(pose_z, raw_dz, sigma, flank)` for 2-frame same-flank phase-slope debiasing.
    direct_phase_ch: Option<(f64, f64, bool)>,
    prev_direct_sample: Option<(f64, f64, f64, i8)>,
    episode_gain_est: f64,
    /// Current-episode borrowed inner-PDAF channel `(z_um, sigma_um)` and local contrast/DfD
    /// corroboration status (blocks premature false lock on mislinked same-color foreground).
    borrowed_ch: Option<(f64, f64)>,
    borrowed_verified: bool,
    borrowed_visited: bool,
    borrowed_approach_sign: i8,
    /// Refuted borrowed plane (`µm`) when post-jump masked subject contrast contradicted it.
    refuted_borrowed_z: Option<f64>,
    /// Periodic-stripe candidate mode (`µm`) visited and refuted by flat masked contrast, plus
    /// last unresolved candidate modes (all up to `MAX_PHASE_PEAKS = 3`) for visit escalation.
    vetoed_mode_z: Option<f64>,
    last_ambig_modes: [f64; MAX_PHASE_PEAKS],
    last_ambig_count: u8,
    escalate_stripe_probe: bool,
    /// Current-episode single-application reframe prior `(z_um, sigma_um)`.
    reframe_ch: Option<(f64, f64)>,
    /// Current-episode replaceable wide heavy-tailed size backup `(z_um, sigma_um, conf)`.
    size_ch: Option<(f64, f64, f64)>,
    /// Current-episode masked 2-frame DfD estimate (non-sticky: cleared on uncorroborated steps
    /// or stationary staleness; `dfd_support_verified` gates `has_optical_support`).
    dfd_ch: Option<MaskedDfdEstimate>,
    dfd_support_verified: bool,
    dfd_stale_frames: u8,
    /// Previous masked contrast frame `(z_um, MaskedContrastReduction)` for 2-frame DfD.
    prev_contrast: Option<(f64, MaskedContrastReduction)>,
    /// Masked through-focus contrast pose table for 3-point Lorentzian peak verification.
    cdaf_nodes: [MaskedCdafNode; MAX_MASKED_CDAF_POSES],
    cdaf_len: usize,
    /// Latched once `>= 3` contrast probes confirm a flat, zero-modulation region; holds bracket
    /// dead-still until scene contrast rises genuinely above noise floor (or episode resets).
    flat_hold_latched: bool,
    /// Last critical half-DoF (`µm`) observed, for flat-response abstention checks.
    last_r_crit_um: f64,
    /// Optional normalized user-tap center `[cx, cy]` in `[0, 1]^2` inside the active mask ROI
    /// (enables smooth Gaussian center weighting & strict cross-zone tap verification).
    user_tap_center: Option<[f64; 2]>,
    /// Steady-hold dim-light masked-phase stacker (`K <= 4`).
    dark_stack: DarkPhaseStack,
    /// Last active track ID observed in this episode (`0` while untracked/searching/lost).
    last_track_id: u32,
}

impl CooperativeOpticalFuser {
    /// Creates a new Stage-3 fuser for `profile` and sanitized `cfg`.
    pub fn new(profile: &CameraProfile, cfg: Stage3FusionConfig) -> Self {
        let stroke = safe_normal_stroke_um(&profile.lens);
        let n0 = safe_f_number(&profile.lens, profile.lens.min_f_number);
        let rc0 = safe_critical_half_dof_um(&profile.lens, n0);
        Self {
            profile: *profile,
            cfg: cfg.sanitized(),
            z_min_um: 0.0,
            z_max_um: stroke,
            reframe: ReframeMemory::new(),
            direct_phase_ch: None,
            prev_direct_sample: None,
            episode_gain_est: 1.0,
            borrowed_ch: None,
            borrowed_verified: false,
            borrowed_visited: false,
            borrowed_approach_sign: 0,
            refuted_borrowed_z: None,
            vetoed_mode_z: None,
            last_ambig_modes: [0.0; MAX_PHASE_PEAKS],
            last_ambig_count: 0,
            escalate_stripe_probe: false,
            reframe_ch: None,
            size_ch: None,
            dfd_ch: None,
            dfd_support_verified: false,
            dfd_stale_frames: 0,
            prev_contrast: None,
            cdaf_nodes: [MaskedCdafNode::default(); MAX_MASKED_CDAF_POSES],
            cdaf_len: 0,
            flat_hold_latched: false,
            last_r_crit_um: rc0,
            user_tap_center: None,
            dark_stack: DarkPhaseStack::default(),
            last_track_id: 0,
        }
    }

    /// Configures user-tap center priority (`Some([cx, cy])` in normalized `[0, 1]^2` ROI
    /// coordinates, e.g. `Some([0.5, 0.5])` for a centered tap box; `None` restores default
    /// auto-subject weighting).
    #[must_use]
    pub fn with_user_tap(mut self, tap_center_norm: Option<[f64; 2]>) -> Self {
        self.set_user_tap(tap_center_norm);
        self
    }

    /// Sets or clears active user-tap center weighting (`Some([cx, cy])` in `[0, 1]^2`, or `None`
    /// for default auto-subject fusion). Preserved across [`Self::reset_episode`] and cleared by
    /// [`Self::reset_all`].
    #[inline]
    pub fn set_user_tap(&mut self, tap_center_norm: Option<[f64; 2]>) {
        let next = tap_center_norm.map(sanitize_tap_center);
        if next != self.user_tap_center {
            self.user_tap_center = next;
            if next.is_some() {
                self.borrowed_verified = false;
            }
        }
    }

    /// Returns the active normalized user-tap center `[cx, cy]` in `[0, 1]^2`, if set.
    #[inline]
    #[must_use]
    pub const fn user_tap(&self) -> Option<[f64; 2]> {
        self.user_tap_center
    }

    /// Returns `true` once the lens has already visited an unverified cross-zone borrowed plane
    /// (so a local bracket closes both shoulders instead of bouncing back onto `zb`).
    #[cfg(feature = "alloc")]
    #[inline]
    pub(super) const fn borrowed_needs_local_bracket(&self) -> bool {
        self.borrowed_ch.is_some() && self.borrowed_visited && !self.borrowed_verified
    }

    /// Returns `true` when recent phase-blind masked-contrast probes confirmed a flat,
    /// zero-modulation region (blank wall/sky) where further CDAF bracketing should hold still
    /// and abstain cleanly rather than hunt.
    #[inline]
    #[must_use]
    pub fn low_contrast_abstain(&self) -> bool {
        self.direct_phase_ch.is_none()
            && self.borrowed_ch.is_none()
            && self.reframe_ch.is_none()
            && !self.dfd_support_verified
            && (self.flat_hold_latched || self.is_low_contrast_flat(self.last_r_crit_um))
    }

    /// Resets per-episode optical channels for a new AF-S cycle while preserving persistent
    /// [`ReframeMemory`] (so a center lock carries cleanly into an outer-37% reframe unless
    /// flushed by whip-pan or `track_id` change).
    pub fn reset_episode(&mut self, z_min_um: f64, z_max_um: f64) {
        let stroke = safe_normal_stroke_um(&self.profile.lens);
        if z_min_um.is_finite() && z_max_um.is_finite() && z_max_um > z_min_um {
            self.z_min_um = z_min_um.max(0.0);
            self.z_max_um = z_max_um.max(self.z_min_um + 1.0);
        } else {
            self.z_min_um = 0.0;
            self.z_max_um = stroke;
        }
        self.direct_phase_ch = None;
        self.prev_direct_sample = None;
        self.episode_gain_est = 1.0;
        self.borrowed_ch = None;
        self.borrowed_verified = false;
        self.borrowed_visited = false;
        self.borrowed_approach_sign = 0;
        self.refuted_borrowed_z = None;
        self.vetoed_mode_z = None;
        self.last_ambig_modes = [0.0; MAX_PHASE_PEAKS];
        self.last_ambig_count = 0;
        self.escalate_stripe_probe = false;
        self.reframe_ch = None;
        self.size_ch = None;
        self.dfd_ch = None;
        self.dfd_support_verified = false;
        self.dfd_stale_frames = 0;
        self.prev_contrast = None;
        self.cdaf_len = 0;
        self.flat_hold_latched = false;
        self.dark_stack.clear();
        self.last_track_id = 0;
        self.reframe.begin_episode();
    }

    /// Resets both episode channels and persistent [`ReframeMemory`].
    pub fn reset_all(&mut self) {
        let stroke = safe_normal_stroke_um(&self.profile.lens);
        self.reset_episode(0.0, stroke);
        self.user_tap_center = None;
        self.reframe.clear();
    }

    #[inline]
    pub const fn reframe_memory(&self) -> &ReframeMemory {
        &self.reframe
    }

    #[inline]
    pub fn reframe_memory_mut(&mut self) -> &mut ReframeMemory {
        &mut self.reframe
    }

    #[inline]
    pub const fn config(&self) -> &Stage3FusionConfig {
        &self.cfg
    }

    /// Returns the bound [`CameraProfile`].
    #[inline]
    pub const fn profile(&self) -> &CameraProfile {
        &self.profile
    }

    /// Records a confirmed focus lock for `track_id` into [`ReframeMemory`].
    pub fn notify_confirmed_lock(
        &mut self,
        track_id: u32,
        locked_z_um: f64,
        sigma_um: f64,
        timestamp_ms: f64,
    ) -> bool {
        self.reframe
            .record_anchor(track_id, locked_z_um, sigma_um, timestamp_ms)
    }

    /// Fuses a single frame's Stage-3 masked optical & tracker cues with zero pixel double-counting.
    pub fn fuse_frame(&mut self, inp: &CooperativeFusionInput<'_>) -> CooperativeFusionOutput {
        let empty_phase = MaskedPhaseReduction::invalid(MaskSupportStatus::EmptyGrid, 0.0, 0.0);
        let empty_contrast =
            MaskedContrastReduction::invalid(MaskSupportStatus::EmptyGrid, 0.0, 0.0);
        if !inp.timestamp_ms.is_finite() || !inp.cur_z_um.is_finite() {
            return Self::uninformative_output(
                empty_phase,
                empty_contrast,
                CrossZoneFusionResult::NONE,
                false,
            );
        }

        let n = safe_f_number(&self.profile.lens, inp.aperture_f);
        let r_crit = safe_critical_half_dof_um(&self.profile.lens, n);
        self.last_r_crit_um = r_crit;
        let r_std = safe_standard_half_dof_um(&self.profile.lens, n);
        let r_fl = (2.2 * r_std).max(2.5 * r_crit);
        let cur_z = clamp_ordered(inp.cur_z_um, self.z_min_um, self.z_max_um);
        let ups = if self.profile.lens.image_plane_um_per_step.is_finite()
            && self.profile.lens.image_plane_um_per_step > 0.0
        {
            self.profile.lens.image_plane_um_per_step.max(0.05)
        } else {
            let n_ups = self.profile.nominal_um_per_step();
            if n_ups.is_finite() && n_ups > 0.0 {
                n_ups.max(0.05)
            } else {
                1.0
            }
        };
        let omega = if self.profile.imu().present {
            inp.gyro_omega_rad_s
        } else {
            0.0
        };

        // 1. Track continuity & instant whip-pan / track-ID flush on ReframeMemory.
        let flushed = self.reframe.observe_track_state(
            inp.track_id,
            inp.track_status,
            inp.whip_pan,
            omega,
            &self.cfg,
        );
        // Also flush stale per-episode optical channels when acquiring a new tracked subject
        // (`Searching/Lost tid=0 -> Locked tid=N`, or `tid=A -> tid=B` before `ReframeMemory`
        // recorded an anchor) so an untracked foreground-fence lock cannot pin the new track.
        let has_episode_obs = self.direct_phase_ch.is_some()
            || self.cdaf_len > 0
            || self.borrowed_ch.is_some()
            || self.dfd_ch.is_some();
        let track_switched = has_episode_obs
            && inp.track_id != 0
            && inp.track_id != self.last_track_id
            && matches!(
                inp.track_status,
                TrackStatus::Locked | TrackStatus::Reframed
            );
        if matches!(inp.track_status, TrackStatus::Searching | TrackStatus::Lost) {
            self.last_track_id = 0;
        } else if inp.track_id != 0 {
            self.last_track_id = inp.track_id;
        }
        if flushed
            || track_switched
            || inp.whip_pan
            || !omega.is_finite()
            || omega.abs() > self.cfg.whip_pan_rad_s
        {
            self.reframe_ch = None;
            self.size_ch = None;
            self.direct_phase_ch = None;
            self.prev_direct_sample = None;
            self.borrowed_ch = None;
            self.borrowed_verified = false;
            self.borrowed_visited = false;
            self.borrowed_approach_sign = 0;
            self.refuted_borrowed_z = None;
            self.vetoed_mode_z = None;
            self.last_ambig_modes = [0.0; MAX_PHASE_PEAKS];
            self.last_ambig_count = 0;
            self.escalate_stripe_probe = false;
            self.dfd_ch = None;
            self.dfd_support_verified = false;
            self.dfd_stale_frames = 0;
            self.prev_contrast = None;
            self.cdaf_len = 0;
            self.flat_hold_latched = false;
            self.dark_stack.clear();
        }
        if !omega.is_finite() || omega.abs() > GYRO_PAN_GATE_RAD_S {
            self.dark_stack.clear();
        }

        // During explicit occlusion coasting, reject all optical updates so a passing pole or
        // passerby never contaminates episode channels or ReframeMemory.
        if inp.track_status == TrackStatus::CoastingOccluded {
            self.dark_stack.clear();
            return Self::uninformative_output(
                empty_phase,
                empty_contrast,
                CrossZoneFusionResult::NONE,
                flushed,
            );
        }

        // 2. Replaceable single-application priors: ReframeMemory & wide SizeDistanceBackup.
        let mut reframe_applied = false;
        if let Some(proj) = self.reframe.consume_once(
            &self.profile.lens,
            inp.track_id,
            inp.reframe_cosine,
            inp.timestamp_ms,
            self.z_max_um,
            &self.cfg,
        ) {
            self.reframe_ch = Some((proj.z_proj_um, proj.sigma_um));
            reframe_applied = true;
        } else if self.reframe_ch.is_some() {
            // Re-project in place if reframe angle continued shifting on the same anchor
            // (replaces `reframe_ch`, never accumulates precision), and drop cleanly once expired.
            if let Some(proj) = self.reframe.project(
                &self.profile.lens,
                inp.track_id,
                inp.reframe_cosine,
                inp.timestamp_ms,
                self.z_max_um,
                &self.cfg,
            ) {
                self.reframe_ch = Some((proj.z_proj_um, proj.sigma_um));
                reframe_applied = true;
            } else {
                self.reframe_ch = None;
            }
        }

        if let Some(sb) = inp.size_backup {
            self.size_ch = sb.effective(self.z_max_um, r_crit, &self.cfg);
        }

        // 3. Mask-filtered multi-band contrast, 2-frame masked blur (DfD), & 3-pt peak check.
        let contrast = match inp.masked_contrast {
            Some((mask, cells)) => {
                reduce_masked_contrast_inner(mask, cells, self.user_tap_center, &self.cfg)
            }
            None => empty_contrast,
        };
        let mut contrast_trend: Option<(f64, f64, f64, f64, f64)> = None;
        let mut frame_dfd: Option<MaskedDfdEstimate> = None;
        let probe_min = (0.8 * r_crit).max(2.0 * ups);
        let near_borrow_tol = (1.6 * r_crit).max(2.2 * ups);
        if contrast.valid {
            let mut stepped = false;
            if let Some((pz, pc)) = self.prev_contrast {
                if (cur_z - pz).abs() >= probe_min {
                    stepped = true;
                    contrast_trend = Some((
                        pz,
                        pc.sig_hi + 0.35 * pc.sig_lo,
                        cur_z,
                        contrast.sig_hi + 0.35 * contrast.sig_lo,
                        pc.noise_sd_hi.hypot(0.35 * pc.noise_sd_lo),
                    ));
                    frame_dfd =
                        estimate_two_frame_masked_dfd(pz, &pc, cur_z, &contrast, n, self.z_max_um);
                    if let Some(d) = frame_dfd {
                        // Gate `has_optical_support` on genuine above-noise-floor optical contrast
                        // modulation; clear immediately whenever subsequent steps fail DfD.
                        let f_hi_max = contrast_floor_sd(
                            contrast.sig_hi,
                            contrast.noise_sd_hi,
                            contrast.noise_floor_hi,
                        );
                        let f_hi_prev =
                            contrast_floor_sd(pc.sig_hi, pc.noise_sd_hi, pc.noise_floor_hi);
                        let f_lo_max = contrast_floor_sd(
                            contrast.sig_lo,
                            contrast.noise_sd_lo,
                            contrast.noise_floor_lo,
                        );
                        let f_lo_prev =
                            contrast_floor_sd(pc.sig_lo, pc.noise_sd_lo, pc.noise_floor_lo);
                        let nf_hi_max = contrast.noise_floor_hi.max(pc.noise_floor_hi);
                        let nf_lo_max = contrast.noise_floor_lo.max(pc.noise_floor_lo);
                        let hi_peak_ok = (contrast.sig_hi / f_hi_max).max(pc.sig_hi / f_hi_prev)
                            >= 5.2
                            && (nf_hi_max <= 0.0
                                || contrast.sig_hi.max(pc.sig_hi) >= 5.5 * nf_hi_max);
                        let lo_peak_ok = (contrast.sig_lo / f_lo_max).max(pc.sig_lo / f_lo_prev)
                            >= 5.2
                            && (nf_lo_max <= 0.0
                                || contrast.sig_lo.max(pc.sig_lo) >= 5.5 * nf_lo_max);
                        self.dfd_ch = Some(d);
                        self.dfd_support_verified =
                            (hi_peak_ok || lo_peak_ok) && d.delta_snr >= 2.2;
                        self.dfd_stale_frames = 0;
                    } else {
                        // Non-sticky `dfd_ch`: stepping across poses without significant DfD slope
                        // immediately expires any prior 2-frame slope cue.
                        self.dfd_ch = None;
                        self.dfd_support_verified = false;
                        self.dfd_stale_frames = 0;
                    }

                    // Corroborate or refute an unverified cross-zone borrowed inner-phase plane
                    // against local on-target masked contrast & 2-frame DfD (A5).
                    self.evaluate_borrowed_against_contrast(
                        (pz, &pc),
                        (cur_z, &contrast),
                        frame_dfd,
                        (r_crit, r_std, near_borrow_tol),
                        inp.cross_zone_anchors,
                    );
                }
            }
            if !stepped && self.dfd_ch.is_some() {
                self.dfd_stale_frames = self.dfd_stale_frames.saturating_add(1);
                if self.dfd_stale_frames >= 2 {
                    self.dfd_ch = None;
                    self.dfd_support_verified = false;
                    self.dfd_stale_frames = 0;
                }
            }
            if let Some((zb, _)) = self.borrowed_ch {
                if (cur_z - zb).abs() <= near_borrow_tol {
                    self.borrowed_visited = true;
                }
            }
            if self
                .prev_contrast
                .is_none_or(|(pz, _)| (cur_z - pz).abs() >= probe_min)
            {
                self.prev_contrast = Some((cur_z, contrast));
            }
            self.record_cdaf_node(cur_z, &contrast, (0.55 * r_crit).max(1.5 * ups));
            let f_hi_c = contrast_floor_sd(
                contrast.sig_hi,
                contrast.noise_sd_hi,
                contrast.noise_floor_hi,
            );
            let f_lo_c = contrast_floor_sd(
                contrast.sig_lo,
                contrast.noise_sd_lo,
                contrast.noise_floor_lo,
            );
            let real_scene_tex = (contrast.sig_hi >= 5.2 * f_hi_c
                && (contrast.noise_floor_hi <= 0.0
                    || contrast.sig_hi >= 5.2 * contrast.noise_floor_hi))
                || (contrast.sig_lo >= 5.2 * f_lo_c
                    && (contrast.noise_floor_lo <= 0.0
                        || contrast.sig_lo >= 5.2 * contrast.noise_floor_lo));
            if real_scene_tex {
                self.flat_hold_latched = false;
            } else if self.is_low_contrast_flat(r_crit) {
                self.flat_hold_latched = true;
            }
            if self.flat_hold_latched {
                self.dfd_ch = None;
                self.dfd_support_verified = false;
                self.dfd_stale_frames = 0;
            }
            // Check whether `cur_z` just visited a previously ambiguous stripe candidate mode and
            // found flat low-SNR high-band contrast (refuting that false harmonic immediately), or
            // whether a small probe stayed outside both contrast basins (escalate to mode visit).
            if self.last_ambig_count >= 2 {
                let visit_tol = (1.6 * r_crit).max(2.5 * ups);
                let hi_snr = contrast.sig_hi / contrast.noise_sd_hi.max(1e-6);
                let n_modes = (self.last_ambig_count as usize).min(MAX_PHASE_PEAKS);
                let mut visited_flat = None;
                let mut visited_any = false;
                for &mz in &self.last_ambig_modes[..n_modes] {
                    if (cur_z - mz).abs() <= visit_tol {
                        visited_any = true;
                        if hi_snr < 5.0 {
                            visited_flat = Some(mz);
                            break;
                        }
                    }
                }
                if let Some(vm) = visited_flat {
                    self.vetoed_mode_z = Some(vm);
                } else if !visited_any
                    && frame_dfd.is_none()
                    && contrast_trend.is_some_and(|(_, sp, _, sc, sd)| {
                        sd.is_finite()
                            && (sc - sp).abs()
                                < 1.8 * core::f64::consts::SQRT_2 * sd.clamp(1e-6, 1e12)
                    })
                {
                    self.escalate_stripe_probe = true;
                }
            }
        } else if self.dfd_ch.is_some() {
            // Also age out `dfd_ch` across dropped/invalid contrast frames so a stale 2-frame slope
            // cue never stays latched indefinitely when contrast disappears.
            self.dfd_stale_frames = self.dfd_stale_frames.saturating_add(1);
            if self.dfd_stale_frames >= 2 {
                self.dfd_ch = None;
                self.dfd_support_verified = false;
                self.dfd_stale_frames = 0;
            }
        }
        let cdaf_peak = self.find_bracketed_contrast_peak(r_crit);

        // 4. Mask-filtered direct phase & multi-peak / huge-defocus resolution (single channel:
        //    never double-counts `masked_phase` and `multi_peak` on the same frame).
        let phase_red = if self.profile.phase_detect().is_present() {
            match inp.masked_phase {
                Some((mask, cells)) => {
                    reduce_masked_phase_inner(mask, cells, self.user_tap_center, &self.cfg)
                }
                None => empty_phase,
            }
        } else {
            empty_phase
        };

        let mp_obs_opt = if !self.profile.phase_detect().is_present() {
            None
        } else if let Some(mp) = inp.multi_peak {
            (mp.peak_count > 0).then(|| {
                if mp.peak_count >= 2 && phase_red.valid {
                    if let Some((mask, cells)) = inp.masked_phase {
                        return reweight_multi_peak_from_mask(
                            mp,
                            mask,
                            cells,
                            self.user_tap_center,
                            &self.cfg,
                        );
                    }
                }
                mp
            })
        } else if phase_red.valid {
            Some(phase_red.to_multi_peak_obs(2.0, false, false))
        } else {
            None
        };

        let prior_for_peaks = self
            .direct_phase_ch
            .map(|(z, s, _)| (z, s))
            .or(self.reframe_ch)
            .or(self.borrowed_ch)
            .or_else(|| self.size_ch.map(|(z, s, _)| (z, s)));

        // Two-frame observable phase-slope gain update on unambiguous single-peak slews: debiases
        // residual unit phase-slope tolerance on Frame 2 of a damped extreme-defocus jump.
        let mut eff_gain = if inp.gain_est.is_finite() && (0.80..=1.25).contains(&inp.gain_est) {
            inp.gain_est
        } else {
            1.0
        };
        if (eff_gain - 1.0).abs() < 1e-6 {
            eff_gain = self.episode_gain_est;
        }
        if let Some(ref mp) = mp_obs_opt {
            let hv_ok = !mp.hv_ratio.is_finite() || mp.hv_ratio >= 0.06;
            if mp.peak_count == 1 && !mp.saturated && hv_ok {
                let pk = mp.peaks[0];
                let raw_dz = pk.defocus_um;
                let raw_sig = pk.sigma_um;
                if raw_dz.is_finite()
                    && raw_dz.abs() <= 1e7
                    && raw_sig.is_finite()
                    && raw_sig > 0.0
                    && pk.peak_score.is_finite()
                    && pk.peak_score > 0.0
                    && pk.mask_affinity.is_finite()
                    && pk.mask_affinity > 0.0
                {
                    if let Some((pz, pdz, psig, pfl)) = self.prev_direct_sample {
                        let step_um = cur_z - pz;
                        let same_fl = pfl == inp.seated_flank && pfl != 0;
                        let min_span = (6.0 * r_crit).max(120.0);
                        let comb_s = psig.hypot(raw_sig);
                        if step_um.abs() >= min_span
                            && (same_fl || step_um.abs() >= 12.0 * r_crit)
                            && comb_s < 0.14 * step_um.abs()
                        {
                            let g_obs = (pdz - raw_dz) / step_um;
                            if (0.78..=1.26).contains(&g_obs) {
                                let p_var = 0.095_f64.powi(2);
                                let o_var = (comb_s / step_um.abs()).powi(2).max(0.02_f64.powi(2));
                                let w = p_var / (p_var + o_var);
                                self.episode_gain_est = (1.0 + w * (g_obs - 1.0)).clamp(0.82, 1.22);
                                if (inp.gain_est - 1.0).abs() < 1e-6 {
                                    eff_gain = self.episode_gain_est;
                                }
                            }
                        }
                    }
                    self.prev_direct_sample = Some((cur_z, raw_dz, raw_sig, inp.seated_flank));
                }
            }
        }

        let mp_res = match mp_obs_opt {
            Some(ref mp) => resolve_multi_peak_phase(
                mp,
                &MultiPeakContext {
                    cur_z_um: cur_z,
                    z_min_um: self.z_min_um,
                    z_max_um: self.z_max_um,
                    r_crit_um: r_crit,
                    um_per_step: ups,
                    has_backlash: self.profile.actuator().requires_anti_backlash(),
                    seated_flank: inp.seated_flank,
                    gain_est: eff_gain,
                    prior: prior_for_peaks,
                    dfd: frame_dfd.or(self.dfd_ch),
                    contrast_trend,
                    vetoed_mode_z_um: self.vetoed_mode_z,
                    escalate_probe_to_mode: self.escalate_stripe_probe,
                },
                &self.cfg,
            ),
            None => MultiPeakResolution::INVALID,
        };
        if mp_res.valid && mp_res.needs_disambig_probe && mp_res.distinct_peaks >= 2 {
            let nm = (mp_res.distinct_peaks as usize).min(MAX_PHASE_PEAKS);
            self.last_ambig_modes = mp_res.mode_z_um;
            self.last_ambig_count = nm as u8;
        } else if mp_res.valid && !mp_res.needs_disambig_probe {
            self.last_ambig_count = 0;
            self.escalate_stripe_probe = false;
        }

        // Update direct-phase channel (with steady-hold dark stacking at EV <= 1.5).
        let mut stack_frames = 0u8;
        if mp_res.valid && !mp_res.needs_disambig_probe {
            let is_dim_steady = inp.ev.is_finite()
                && inp.ev <= 1.5
                && omega.is_finite()
                && omega.abs() <= GYRO_PAN_GATE_RAD_S
                && !mp_res.damped_huge_defocus;
            let (z_ph, mut sig_ph) = if is_dim_steady {
                let (zs, ss, cnt) = self.dark_stack.push(
                    cur_z,
                    mp_res.selected_z_um,
                    mp_res.sigma_um,
                    (0.5 * r_crit).max(ups),
                );
                stack_frames = cnt;
                (zs, ss)
            } else {
                self.dark_stack.clear();
                stack_frames = 1;
                (mp_res.selected_z_um, mp_res.sigma_um)
            };
            // Fuse sequentially with previous same-episode direct phase using Student-t tempering;
            // when the previous read was a wide-bump extreme-defocus jump and the current read is
            // crisp, replace cleanly so the coarse wide bump never biases the fine landing.
            let fused_ph = if let Some((pz, ps, prev_wide)) = self.direct_phase_ch {
                if prev_wide && !mp_res.damped_huge_defocus && sig_ph < ps {
                    (z_ph, sig_ph)
                } else if !is_dim_steady {
                    let p_new = 1.0 / (sig_ph * sig_ph).max(1.0);
                    let innov2 = (z_ph - pz).powi(2) / (ps * ps + sig_ph * sig_ph).max(1.0);
                    let keep = if innov2 > 4.0 {
                        (3.0 / (3.0 + innov2)).clamp(0.05, 1.0)
                    } else {
                        1.0
                    };
                    let p_old = keep / (ps * ps).max(1.0);
                    let p_tot = p_old + p_new;
                    ((p_old * pz + p_new * z_ph) / p_tot, (1.0 / p_tot).sqrt())
                } else {
                    (z_ph, sig_ph)
                }
            } else {
                (z_ph, sig_ph)
            };
            sig_ph = fused_ph.1.max(1.0);
            self.direct_phase_ch = Some((fused_ph.0, sig_ph, mp_res.damped_huge_defocus));

            // Refresh ReframeMemory when direct phase yields a crisp unambiguous measurement on a
            // tracked subject (so subsequent center->outer-37% reframe carries exact distance).
            if mp_res.allow_green_lock
                && inp.track_id != 0
                && matches!(
                    inp.track_status,
                    TrackStatus::Locked | TrackStatus::Reframed
                )
                && sig_ph <= (1.5 * r_std).max(2.0 * r_crit)
            {
                let _ =
                    self.reframe
                        .record_anchor(inp.track_id, fused_ph.0, sig_ph, inp.timestamp_ms);
                self.reframe.last_consumed_anchor_t_ms = Some(inp.timestamp_ms);
            }
        }

        // 5. Cross-zone borrowed inner-phase (strictly skipped whenever direct phase is valid;
        //    checked first against any verified 3-point local masked contrast peak).
        let ref_for_cz = cdaf_peak
            .or(self.reframe_ch)
            .or_else(|| self.dfd_ch.map(|d| (d.z_est_um, d.sigma_um)))
            .or_else(|| self.size_ch.map(|(z, s, _)| (z, s)));
        let mut cz_res = if self.profile.phase_detect().is_present() {
            fuse_cross_zone_anchors(
                &self.profile.lens,
                cur_z,
                self.z_max_um,
                inp.cross_zone_anchors,
                mp_res.valid,
                ref_for_cz,
                &self.cfg,
            )
        } else {
            CrossZoneFusionResult::NONE
        };
        if cz_res.valid {
            if let Some(ref_z) = self.refuted_borrowed_z {
                if (cz_res.z_est_um - ref_z).abs() <= (2.5 * cz_res.sigma_um).max(2.0 * r_std) {
                    cz_res.valid = false;
                    cz_res.rejected_outliers = cz_res
                        .rejected_outliers
                        .saturating_add(cz_res.inlier_anchors);
                    cz_res.inlier_anchors = 0;
                }
            }
        }
        if cz_res.valid {
            if let Some((prev_bz, prev_bs)) = self.borrowed_ch {
                if (cz_res.z_est_um - prev_bz).abs() > 2.2 * prev_bs.max(r_std) {
                    self.borrowed_verified = false;
                    self.borrowed_visited = false;
                    self.borrowed_approach_sign = 0;
                }
            } else {
                self.borrowed_verified = false;
                self.borrowed_visited =
                    (cur_z - cz_res.z_est_um).abs() <= near_borrow_tol && contrast.valid;
                let dz_b = cz_res.z_est_um - cur_z;
                self.borrowed_approach_sign = if dz_b > 0.5 * r_crit {
                    1
                } else if dz_b < -0.5 * r_crit {
                    -1
                } else {
                    0
                };
            }
            self.borrowed_ch = Some((cz_res.z_est_um, cz_res.sigma_um));
        }
        // If a verified 3-point local masked contrast peak strongly contradicts an earlier stored
        // borrowed anchor, refute that mislinked background anchor immediately so it cannot linger.
        if let (Some((z_pk, s_pk)), Some((zb, sb))) = (cdaf_peak, self.borrowed_ch) {
            if (zb - z_pk).abs() > 3.0 * s_pk.max(1.0).hypot(sb.max(1.0)) {
                self.refute_borrowed(zb);
            } else if (zb - z_pk).abs() <= 2.0 * s_pk.max(1.0).hypot(sb.max(1.0)) {
                self.borrowed_verified = true;
            }
        }

        // 6. Combine separated channels WITHOUT double-counting and WITHOUT letting wide size
        //    backup or mislinked cross-zone anchors override or bias verified subject reads.
        self.synthesize_output(SynthCtx {
            cur_z,
            r_crit,
            r_std,
            r_fl,
            phase_red,
            mp_res,
            contrast,
            cz_res,
            frame_dfd,
            cdaf_peak,
            stack_frames,
            flushed,
            reframe_applied,
        })
    }

    fn synthesize_output(&self, c: SynthCtx) -> CooperativeFusionOutput {
        // Case A: Ambiguous multi-peak phase -> request disambiguation probe, block green lock.
        if c.mp_res.valid && c.mp_res.needs_disambig_probe {
            // If a verified 3-point masked contrast peak already resolved the true mode, lock it!
            if let Some((z_pk, s_pk)) = c.cdaf_peak {
                let p_crit = gauss_central_prob(c.r_crit / s_pk.max(1.0));
                let p_std = gauss_central_prob(c.r_std / s_pk.max(1.0));
                let p_fl = (1.0 - gauss_central_prob(c.r_fl / s_pk.max(1.0))).clamp(0.0, 1.0);
                return CooperativeFusionOutput {
                    source: FusionSource::MaskedContrastPeak,
                    has_estimate: true,
                    has_optical_support: true,
                    target_z_um: z_pk,
                    command_z_um: z_pk,
                    sigma_um: s_pk,
                    in_dof_prob: p_crit,
                    in_std_dof_prob: p_std,
                    false_lock_prob: p_fl,
                    lock_permitted: p_crit >= self.cfg.min_lock_in_dof_prob && p_fl <= 0.08,
                    secondary_peak_mass: 0.0,
                    damped_huge_defocus: false,
                    needs_disambig_probe: false,
                    dark_stack_frames: c.stack_frames,
                    reframe_flushed: c.flushed,
                    reframe_applied: c.reframe_applied,
                    size_backup_applied: false,
                    phase: c.phase_red,
                    multi_peak: c.mp_res,
                    contrast: c.contrast,
                    cross_zone: c.cz_res,
                    dfd: c.frame_dfd,
                };
            }
            let p_crit = gauss_central_prob(c.r_crit / c.mp_res.sigma_um.max(1.0))
                * (1.0 - c.mp_res.secondary_peak_mass);
            let p_std = gauss_central_prob(c.r_std / c.mp_res.sigma_um.max(1.0))
                * (1.0 - c.mp_res.secondary_peak_mass);
            return CooperativeFusionOutput {
                source: FusionSource::MultiPeakProbe,
                has_estimate: true,
                has_optical_support: true,
                target_z_um: c.mp_res.selected_z_um,
                command_z_um: c.mp_res.command_z_um,
                sigma_um: c.mp_res.sigma_um,
                in_dof_prob: p_crit,
                in_std_dof_prob: p_std,
                false_lock_prob: c.mp_res.secondary_peak_mass.clamp(0.0, 1.0),
                lock_permitted: false,
                secondary_peak_mass: c.mp_res.secondary_peak_mass,
                damped_huge_defocus: false,
                needs_disambig_probe: true,
                dark_stack_frames: c.stack_frames,
                reframe_flushed: c.flushed,
                reframe_applied: c.reframe_applied,
                size_backup_applied: false,
                phase: c.phase_red,
                multi_peak: c.mp_res,
                contrast: c.contrast,
                cross_zone: c.cz_res,
                dfd: c.frame_dfd,
            };
        }

        // Case B: Direct masked phase (single peak or disambiguated multi-peak or dark-stacked).
        if let Some((z_ph, s_ph, _)) = self.direct_phase_ch.filter(|_| c.mp_res.valid) {
            // Only blend coarse size backup when direct phase itself is extremely noisy (wider than
            // `0.55 * s_size`, e.g. near-black EV -4 wide uncertainty) and consistent; on ANY sharp
            // or moderately sharp optical read (`s_ph <= 0.55 * s_size`), size backup contributes
            // strictly 0.0 weight (zero bias!).
            let (mut z_f, mut s_f, size_used) = blend_optional_size_prior(z_ph, s_ph, self.size_ch);
            // Fuse independent verified masked contrast peak if consistent (direct phase anchored).
            if let Some((z_pk, s_pk)) = c.cdaf_peak {
                (z_f, s_f, _) = student_t_fuse_anchored(z_f, s_f, z_pk, s_pk);
            }
            let cmd_z = if c.mp_res.damped_huge_defocus {
                c.mp_res.command_z_um
            } else {
                z_f
            };
            let sec = c.mp_res.secondary_peak_mass;
            let (p_crit, p_std, p_fl) = calibrated_probs(s_f, c.r_crit, c.r_std, c.r_fl, sec);
            let lock_ok = c.mp_res.allow_green_lock
                && sec <= self.cfg.max_secondary_peak_mass
                && p_crit >= self.cfg.min_lock_in_dof_prob
                && p_fl <= 0.08;
            return CooperativeFusionOutput {
                source: FusionSource::DirectMaskedPhase,
                has_estimate: true,
                has_optical_support: true,
                target_z_um: z_f,
                command_z_um: cmd_z,
                sigma_um: s_f,
                in_dof_prob: p_crit,
                in_std_dof_prob: p_std,
                false_lock_prob: p_fl,
                lock_permitted: lock_ok,
                secondary_peak_mass: sec,
                damped_huge_defocus: c.mp_res.damped_huge_defocus,
                needs_disambig_probe: false,
                dark_stack_frames: c.stack_frames,
                reframe_flushed: c.flushed,
                reframe_applied: c.reframe_applied,
                size_backup_applied: size_used,
                phase: c.phase_red,
                multi_peak: c.mp_res,
                contrast: c.contrast,
                cross_zone: c.cz_res,
                dfd: c.frame_dfd,
            };
        }

        // Case C: Verified 3-point masked contrast peak (outer-37% / CDAF-only / horiz stripes).
        // Anchor strictly on the verified on-subject `(z_pk, s_pk)` peak so a sharper mislinked
        // `borrowed_ch` or stale `reframe_ch` can NEVER swap roles and hijack the local lock.
        if let Some((z_pk, s_pk)) = c.cdaf_peak {
            let (mut z_f, mut s_f) = (z_pk, s_pk);
            if let Some((zb, sb)) = self.borrowed_ch {
                (z_f, s_f, _) = student_t_fuse_anchored(z_f, s_f, zb, sb);
            }
            if let Some((zr, sr)) = self.reframe_ch {
                (z_f, s_f, _) = student_t_fuse_anchored(z_f, s_f, zr, sr);
            }
            let (p_crit, p_std, p_fl) = calibrated_probs(s_f, c.r_crit, c.r_std, c.r_fl, 0.0);
            return CooperativeFusionOutput {
                source: FusionSource::MaskedContrastPeak,
                has_estimate: true,
                has_optical_support: true,
                target_z_um: z_f,
                command_z_um: z_f,
                sigma_um: s_f,
                in_dof_prob: p_crit,
                in_std_dof_prob: p_std,
                false_lock_prob: p_fl,
                lock_permitted: {
                    let ups = self.profile.lens.image_plane_um_per_step;
                    let p_lock = if ups.is_finite() && c.r_crit < 0.85 * ups {
                        student_t4_central_prob((0.85 * ups) / s_f.max(0.5))
                    } else {
                        p_crit
                    };
                    p_lock >= self.cfg.min_lock_in_dof_prob && p_fl <= 0.08
                },
                secondary_peak_mass: 0.0,
                damped_huge_defocus: false,
                needs_disambig_probe: false,
                dark_stack_frames: 0,
                reframe_flushed: c.flushed,
                reframe_applied: c.reframe_applied,
                size_backup_applied: false,
                phase: c.phase_red,
                multi_peak: c.mp_res,
                contrast: c.contrast,
                cross_zone: c.cz_res,
                dfd: c.frame_dfd,
            };
        }

        // Case D: Cross-zone borrowed inner phase and/or reframed track memory (phase-blind outer 37%).
        // When both exist, keep same-track `reframe_ch` as the anchored primary so a sharp
        // mislinked background `borrowed_ch` (`u > 3.0`) is rejected cleanly instead of hijacking
        // the reframed subject, while consistent (`u <= 3.0`) borrowed phase sharpens it.
        if self.borrowed_ch.is_some() || self.reframe_ch.is_some() {
            let (mut z_f, mut s_f, src) = match (self.borrowed_ch, self.reframe_ch) {
                (Some((zb, sb)), Some((zr, sr))) => {
                    let (z, s, used_borrow) = student_t_fuse_anchored(zr, sr, zb, sb);
                    let src = if used_borrow && sb <= sr {
                        FusionSource::BorrowedInnerPhase
                    } else {
                        FusionSource::ReframeMemory
                    };
                    (z, s, src)
                }
                (Some((zb, sb)), None) => (zb, sb, FusionSource::BorrowedInnerPhase),
                (None, Some((zr, sr))) => (zr, sr, FusionSource::ReframeMemory),
                (None, None) => (c.cur_z, 1_000.0, FusionSource::Uninformative),
            };
            if let Some(d) = self.dfd_ch {
                (z_f, s_f, _) = student_t_fuse_anchored(z_f, s_f, d.z_est_um, d.sigma_um);
            }
            let (z_f, s_f, size_used) = blend_optional_size_prior(z_f, s_f, self.size_ch);
            let dz = z_f - c.cur_z;
            let huge = dz.abs() >= self.cfg.huge_defocus_dof_mult * c.r_crit
                && dz.abs() >= self.cfg.huge_defocus_min_um;
            let cmd_z = if huge {
                clamp_ordered(
                    c.cur_z + self.cfg.wide_bump_damping * dz,
                    self.z_min_um,
                    self.z_max_um,
                )
            } else {
                z_f
            };
            let (p_crit, p_std, p_fl) = calibrated_probs(s_f, c.r_crit, c.r_std, c.r_fl, 0.0);
            // Never permit direct green lock on an uncorroborated `BorrowedInnerPhase` (e.g. an
            // outer-zone 12.5 m background tap with a same-color 1.1–2.1 m inner foreground
            // anchor): allow it to guide the first jump cleanly (`command_z_um`), and unlock only
            // once corroborated by same-track `ReframeMemory` or verified local contrast/DfD.
            let borrow_corroborated = src != FusionSource::BorrowedInnerPhase
                || self.reframe_ch.is_some()
                || (self.borrowed_verified && (c.cz_res.confidence >= 0.70 || !c.cz_res.valid));
            let borrow_opt_support = src != FusionSource::BorrowedInnerPhase
                || self.reframe_ch.is_some()
                || self.borrowed_verified
                || self.user_tap_center.is_none();
            let lock_ok = !huge
                && borrow_corroborated
                && p_crit >= self.cfg.min_lock_in_dof_prob
                && p_fl <= 0.08;
            return CooperativeFusionOutput {
                source: src,
                has_estimate: true,
                has_optical_support: borrow_opt_support,
                target_z_um: z_f,
                command_z_um: cmd_z,
                sigma_um: s_f,
                in_dof_prob: p_crit,
                in_std_dof_prob: p_std,
                false_lock_prob: p_fl,
                lock_permitted: lock_ok,
                secondary_peak_mass: 0.0,
                damped_huge_defocus: huge,
                needs_disambig_probe: false,
                dark_stack_frames: 0,
                reframe_flushed: c.flushed,
                reframe_applied: c.reframe_applied || self.reframe_ch.is_some(),
                size_backup_applied: size_used,
                phase: c.phase_red,
                multi_peak: c.mp_res,
                contrast: c.contrast,
                cross_zone: c.cz_res,
                dfd: c.frame_dfd,
            };
        }

        // Case E: 2-frame masked blur (DfD) direction & scale (guides short CDAF bracket; waits
        // for 3-point peak before green lock, and asserts `has_optical_support` only when backed
        // by genuine above-noise-floor contrast modulation).
        if let Some(d) = self.dfd_ch {
            let (z_f, s_f, size_used) =
                blend_optional_size_prior(d.z_est_um, d.sigma_um, self.size_ch);
            let (p_crit, p_std, p_fl) = calibrated_probs(s_f, c.r_crit, c.r_std, c.r_fl, 0.0);
            return CooperativeFusionOutput {
                source: FusionSource::MaskedDfd,
                has_estimate: true,
                has_optical_support: self.dfd_support_verified,
                target_z_um: z_f,
                command_z_um: clamp_ordered(z_f, self.z_min_um, self.z_max_um),
                sigma_um: s_f,
                in_dof_prob: p_crit,
                in_std_dof_prob: p_std,
                false_lock_prob: p_fl,
                lock_permitted: false,
                secondary_peak_mass: 0.0,
                damped_huge_defocus: false,
                needs_disambig_probe: false,
                dark_stack_frames: 0,
                reframe_flushed: c.flushed,
                reframe_applied: false,
                size_backup_applied: size_used,
                phase: c.phase_red,
                multi_peak: c.mp_res,
                contrast: c.contrast,
                cross_zone: c.cz_res,
                dfd: c.frame_dfd,
            };
        }

        // Case F: Coarse apparent-size distance backup ONLY (dark / blind outer / huge-blur phase
        // dropout): guides damped-or-direct blind first jump, STRICTLY never locks (`false`) and
        // sets `has_optical_support: false`.
        if let Some((z_sz, s_sz, _conf)) = self.size_ch {
            let z_clamped = clamp_ordered(z_sz, self.z_min_um, self.z_max_um);
            let dz = z_clamped - c.cur_z;
            let huge = dz.abs() >= self.cfg.huge_defocus_dof_mult * c.r_crit
                && dz.abs() >= self.cfg.huge_defocus_min_um;
            let cmd_z = if huge {
                clamp_ordered(
                    c.cur_z + self.cfg.wide_bump_damping * dz,
                    self.z_min_um,
                    self.z_max_um,
                )
            } else {
                z_clamped
            };
            let p_crit = student_t4_central_prob(c.r_crit / s_sz.max(1.0));
            let p_std = student_t4_central_prob(c.r_std / s_sz.max(1.0));
            let p_fl = student_t4_two_sided_tail(c.r_fl / s_sz.max(1.0));
            return CooperativeFusionOutput {
                source: FusionSource::SizeBackup,
                has_estimate: true,
                has_optical_support: false,
                target_z_um: z_clamped,
                command_z_um: cmd_z,
                sigma_um: s_sz,
                in_dof_prob: p_crit,
                in_std_dof_prob: p_std,
                false_lock_prob: p_fl.max(0.20),
                lock_permitted: false,
                secondary_peak_mass: 0.0,
                damped_huge_defocus: huge,
                needs_disambig_probe: false,
                dark_stack_frames: 0,
                reframe_flushed: c.flushed,
                reframe_applied: false,
                size_backup_applied: true,
                phase: c.phase_red,
                multi_peak: c.mp_res,
                contrast: c.contrast,
                cross_zone: c.cz_res,
                dfd: None,
            };
        }

        Self::uninformative_output(c.phase_red, c.contrast, c.cz_res, c.flushed)
    }

    #[inline]
    fn refute_borrowed(&mut self, zb: f64) {
        self.refuted_borrowed_z = Some(zb);
        self.borrowed_ch = None;
        self.borrowed_verified = false;
        self.borrowed_visited = false;
        self.borrowed_approach_sign = 0;
    }

    /// Evaluates a stored `borrowed_ch` against a real multi-pose masked-contrast transition
    /// `(pz, pc) -> (cur_z, cur)` and optional 2-frame `frame_dfd` (A5).
    ///
    /// Refutes any borrowed plane where stepping toward `zb` reduced contrast, stepping away from
    /// `zb` increased contrast, `frame_dfd` pointed away from `zb`, or probing around `zb` found a
    /// flat/out-of-focus tail rather than a crisp focus peak. Corroborates a high-confidence
    /// contiguous-subject borrow once approaching directly onto `zb` yields a sharp, high-SNR
    /// high-frequency contrast crest (requiring full two-sided peak bracketing on explicit user
    /// taps or wider-offset anchors).
    fn evaluate_borrowed_against_contrast(
        &mut self,
        (pz, pc): (f64, &MaskedContrastReduction),
        (cur_z, cur): (f64, &MaskedContrastReduction),
        frame_dfd: Option<MaskedDfdEstimate>,
        (r_crit, r_std, near_tol): (f64, f64, f64),
        anchors: &[CrossZonePhaseAnchor],
    ) {
        let Some((zb, sb)) = self.borrowed_ch else {
            return;
        };
        let d_prev = (zb - pz).abs();
        let d_cur = (zb - cur_z).abs();
        let approached = d_cur + 0.75 * r_crit < d_prev;
        let receded = d_cur > d_prev + 0.75 * r_crit;

        let f_hi = contrast_floor_sd(pc.sig_hi, pc.noise_sd_hi, pc.noise_floor_hi).hypot(
            contrast_floor_sd(cur.sig_hi, cur.noise_sd_hi, cur.noise_floor_hi),
        );
        let f_lo = contrast_floor_sd(pc.sig_lo, pc.noise_sd_lo, pc.noise_floor_lo).hypot(
            contrast_floor_sd(cur.sig_lo, cur.noise_sd_lo, cur.noise_floor_lo),
        );
        let d_hi = cur.sig_hi - pc.sig_hi;
        let d_lo = cur.sig_lo - pc.sig_lo;
        let cur_f_hi = contrast_floor_sd(cur.sig_hi, cur.noise_sd_hi, cur.noise_floor_hi);
        let prev_f_hi = contrast_floor_sd(pc.sig_hi, pc.noise_sd_hi, pc.noise_floor_hi);
        let cur_hi_snr = cur.sig_hi / cur_f_hi;
        let prev_hi_snr = pc.sig_hi / prev_f_hi;

        // (a) Moving toward `zb` blurred the tapped patch, or moving away from `zb` sharpened it.
        let fell_on_approach =
            approached && (d_hi < -2.0 * f_hi || (cur_hi_snr < 4.5 && d_lo < -1.9 * f_lo));
        let rose_on_retreat =
            receded && (d_hi > 2.0 * f_hi || (prev_hi_snr < 4.5 && d_lo > 1.9 * f_lo));
        if fell_on_approach || rose_on_retreat {
            self.refute_borrowed(zb);
            return;
        }

        // (b) 2-frame masked DfD points strongly away from `zb` (never refuting an unvisited `zb`
        //     while a coarse long-range DfD slope is still pointing monotonically toward `zb`).
        if let Some(d) = frame_dfd {
            let gap = (d.z_est_um - zb).abs();
            let visited_pair = d_cur <= near_tol || d_prev <= near_tol;
            let moving_toward_zb = !visited_pair
                && d.direction_sign != 0
                && (zb - cur_z) * f64::from(d.direction_sign) > 0.0;
            let wrong_side_after_visit = visited_pair && gap > (2.4 * r_std).max(1.4 * d.sigma_um);
            if (!moving_toward_zb && gap > 2.4 * sb.hypot(d.sigma_um)) || wrong_side_after_visit {
                self.refute_borrowed(zb);
                return;
            }
        }

        // (c) Probed off a previously visited `zb` and found flat response or pure blurred low-freq
        //     tail at `zb` (no high-frequency contrast peak at the borrowed distance).
        if self.borrowed_visited && d_prev <= near_tol && receded {
            let prev_f_lo = contrast_floor_sd(pc.sig_lo, pc.noise_sd_lo, pc.noise_floor_lo);
            let flat_at_zb = (-d_hi) < 2.2 * f_hi && prev_hi_snr < 4.8;
            let blurred_tail_at_zb = pc.sig_lo >= 4.5 * prev_f_lo && pc.sig_hi < 0.40 * pc.sig_lo;
            if flat_at_zb || blurred_tail_at_zb {
                self.refute_borrowed(zb);
                return;
            }
        }

        // (d) Direct arrival corroboration for a high-confidence, tight-angle contiguous-subject
        //     cross-zone borrow (disabled on explicit `user_tap`, which waits for two-sided local
        //     contrast bracketing).
        if self.user_tap_center.is_none() && approached && d_cur <= r_crit.max(0.6 * near_tol) {
            let agree_tol = 2.0 * sb.max(r_crit);
            let tight_high_conf = anchors.iter().take(MAX_CROSS_ZONE_ANCHORS).any(|a| {
                if !(a.defocus_um.is_finite()
                    && a.sigma_um.is_finite()
                    && a.sigma_um > 0.0
                    && a.same_object_conf.is_finite()
                    && a.angular_offset_rad.is_finite()
                    && a.depth_ratio.is_finite()
                    && (0.25..=4.0).contains(&a.depth_ratio)
                    && a.same_object_conf >= 0.84
                    && a.angular_offset_rad.abs() <= 0.09)
                {
                    return false;
                }
                let z_raw = clamp_ordered(cur_z + a.defocus_um, self.z_min_um, self.z_max_um);
                project_extension_by_depth_ratio(
                    &self.profile.lens,
                    z_raw,
                    a.depth_ratio,
                    self.z_max_um,
                )
                .is_some_and(|zp| {
                    (zp - zb).abs() <= agree_tol.max(2.0 * a.sigma_um.min(4.0 * r_crit))
                })
            });
            let sharp_hi_crest = cur_hi_snr >= 10.0
                && d_hi >= 5.0 * f_hi
                && cur.sig_hi >= 2.2 * pc.sig_hi.max(prev_f_hi)
                && cur.sig_hi >= 0.82 * cur.sig_lo.max(1e-9);
            let dfd_agrees =
                frame_dfd.is_none_or(|d| (d.z_est_um - zb).abs() <= 1.8 * sb.hypot(d.sigma_um));
            if tight_high_conf && sharp_hi_crest && dfd_agrees {
                self.borrowed_verified = true;
            }
        }
    }

    /// Returns `true` when `>= 3` recorded contrast poses across `>= 2.6 * r_crit_um` show a flat,
    /// non-monotonic, near-noise-floor response (blank wall or featureless sky).
    fn is_low_contrast_flat(&self, r_crit_um: f64) -> bool {
        if self.cdaf_len < 3 {
            return false;
        }
        let rc = if r_crit_um.is_finite() {
            r_crit_um.max(1.0)
        } else {
            14.0
        };
        let nodes = &self.cdaf_nodes[..self.cdaf_len];
        let span = (nodes[self.cdaf_len - 1].z_um - nodes[0].z_um).abs();
        if span < 2.6 * rc || self.find_bracketed_contrast_peak(rc).is_some() {
            return false;
        }

        let (mut min_hi, mut max_hi) = (nodes[0], nodes[0]);
        let (mut min_lo, mut max_lo) = (nodes[0], nodes[0]);
        let mut max_hi_snr = 0.0_f64;
        let mut max_lo_snr = 0.0_f64;
        for &nd in nodes {
            if nd.sig_hi < min_hi.sig_hi {
                min_hi = nd;
            }
            if nd.sig_hi > max_hi.sig_hi {
                max_hi = nd;
            }
            if nd.sig_lo < min_lo.sig_lo {
                min_lo = nd;
            }
            if nd.sig_lo > max_lo.sig_lo {
                max_lo = nd;
            }
            max_hi_snr = max_hi_snr.max(nd.sig_hi / nd.eff_sd_hi());
            max_lo_snr = max_lo_snr.max(nd.sig_lo / nd.eff_sd_lo());
        }
        let hi_range_snr =
            (max_hi.sig_hi - min_hi.sig_hi) / max_hi.eff_sd_hi().hypot(min_hi.eff_sd_hi());
        let lo_range_snr =
            (max_lo.sig_lo - min_lo.sig_lo) / max_lo.eff_sd_lo().hypot(min_lo.eff_sd_lo());
        let first = nodes[0];
        let last = nodes[self.cdaf_len - 1];
        let mono_hi = nodes.windows(2).all(|w| w[1].sig_hi >= w[0].sig_hi)
            || nodes.windows(2).all(|w| w[1].sig_hi <= w[0].sig_hi);
        let mono_lo = nodes.windows(2).all(|w| w[1].sig_lo >= w[0].sig_lo)
            || nodes.windows(2).all(|w| w[1].sig_lo <= w[0].sig_lo);
        let end_hi_snr =
            (last.sig_hi - first.sig_hi).abs() / last.eff_sd_hi().hypot(first.eff_sd_hi());
        let end_lo_snr =
            (last.sig_lo - first.sig_lo).abs() / last.eff_sd_lo().hypot(first.eff_sd_lo());
        if (mono_hi && end_hi_snr >= 2.2) || (mono_lo && end_lo_snr >= 2.2) {
            return false;
        }
        let max_snr = max_hi_snr.max(max_lo_snr);
        let max_range = hi_range_snr.max(lo_range_snr);
        let hi_above_floor =
            max_hi_snr >= 5.0 && (max_hi.nf_hi <= 0.0 || max_hi.sig_hi >= 4.8 * max_hi.nf_hi);
        let lo_above_floor =
            max_lo_snr >= 5.0 && (max_lo.nf_lo <= 0.0 || max_lo.sig_lo >= 4.8 * max_lo.nf_lo);
        let any_real_signal = hi_above_floor || lo_above_floor;
        if !any_real_signal && max_snr < 3.8 && max_range < 2.5 {
            return true;
        }
        if self.cdaf_len >= 4 && span >= 3.8 * rc && !any_real_signal && max_range < 4.2 {
            return true;
        }
        self.cdaf_len >= 5 && !any_real_signal
    }

    fn record_cdaf_node(&mut self, z_um: f64, c: &MaskedContrastReduction, merge_um: f64) {
        // Merge repeated captures at the same pose (averaging without unbounded proliferation).
        for node in &mut self.cdaf_nodes[..self.cdaf_len] {
            if (node.z_um - z_um).abs() <= merge_um {
                node.z_um = 0.5 * (node.z_um + z_um);
                node.sig_hi = 0.5 * (node.sig_hi + c.sig_hi);
                node.sd_hi = 0.5 * node.sd_hi.hypot(c.noise_sd_hi);
                node.nf_hi = 0.5 * (node.nf_hi + c.noise_floor_hi);
                node.sig_lo = 0.5 * (node.sig_lo + c.sig_lo);
                node.sd_lo = 0.5 * node.sd_lo.hypot(c.noise_sd_lo);
                node.nf_lo = 0.5 * (node.nf_lo + c.noise_floor_lo);
                return;
            }
        }
        let fresh = MaskedCdafNode {
            z_um,
            sig_hi: c.sig_hi,
            sd_hi: c.noise_sd_hi,
            nf_hi: c.noise_floor_hi,
            sig_lo: c.sig_lo,
            sd_lo: c.noise_sd_lo,
            nf_lo: c.noise_floor_lo,
        };
        if self.cdaf_len < MAX_MASKED_CDAF_POSES {
            self.cdaf_nodes[self.cdaf_len] = fresh;
            self.cdaf_len += 1;
        } else {
            // Replace the lowest-contrast boundary node to preserve peak bracketing.
            let mut worst = 0usize;
            for i in 1..self.cdaf_len {
                if self.cdaf_nodes[i].sig_hi < self.cdaf_nodes[worst].sig_hi {
                    worst = i;
                }
            }
            self.cdaf_nodes[worst] = fresh;
        }
        // Keep sorted by `z_um` (`<= 16` elements).
        let mut i = 1usize;
        while i < self.cdaf_len {
            let key = self.cdaf_nodes[i];
            let mut j = i;
            while j > 0 && self.cdaf_nodes[j - 1].z_um > key.z_um {
                self.cdaf_nodes[j] = self.cdaf_nodes[j - 1];
                j -= 1;
            }
            self.cdaf_nodes[j] = key;
            i += 1;
        }
    }

    /// Returns the number of distinct masked-contrast poses recorded in this episode.
    #[inline]
    #[must_use]
    pub const fn cdaf_pose_count(&self) -> usize {
        self.cdaf_len
    }

    /// Proposes the next short masked-contrast probe closing a strict two-sided 3-point bracket
    /// around the highest observed masked contrast node without boundary oscillation or flat-wall
    /// ping-pong (returns `cur_z_um` clamped to episode bounds once flat low-modulation contrast
    /// is detected so the lens holds dead-still).
    pub fn next_contrast_bracket_z(
        &self,
        cur_z_um: f64,
        r_crit_um: f64,
        um_per_step: f64,
        preferred_sign: f64,
    ) -> f64 {
        let rc = if r_crit_um.is_finite() {
            r_crit_um.max(1.0)
        } else {
            14.0
        };
        let ups = if um_per_step.is_finite() {
            um_per_step.max(0.1)
        } else {
            1.0
        };
        let cur_clamped = clamp_ordered(cur_z_um, self.z_min_um, self.z_max_um);
        let stride = (2.1 * rc).max(2.5 * ups);
        let dir = if preferred_sign >= 0.0 { 1.0 } else { -1.0 };

        // If sitting near an unverified borrowed cross-zone candidate, probe its unvisited flanking
        // shoulders (`zb + cont * stride` first to avoid reversal, then `zb - cont * stride` to
        // close a two-sided 3-point bracket — skipping any already-sampled shoulder so starting
        // near `zb` never ping-pongs `zb <-> zb + stride`).
        let visit_tol = (0.45 * stride).max(1.2 * ups);
        if let Some((zb, _)) = self.borrowed_ch.filter(|_| !self.borrowed_verified) {
            if !self.flat_hold_latched
                && (cur_clamped - zb).abs() <= (stride + 1.2 * rc).max(3.5 * ups)
            {
                let cont = if self.borrowed_approach_sign != 0 {
                    f64::from(self.borrowed_approach_sign)
                } else {
                    dir
                };
                let fwd = clamp_ordered(zb + cont * stride, self.z_min_um, self.z_max_um);
                let bwd = clamp_ordered(zb - cont * stride, self.z_min_um, self.z_max_um);
                let unvisited = |cand: f64| -> bool {
                    (cand - cur_clamped).abs() >= 0.85 * ups
                        && (cand - zb).abs() >= 0.85 * ups
                        && !self.cdaf_nodes[..self.cdaf_len]
                            .iter()
                            .any(|nd| (nd.z_um - cand).abs() <= visit_tol)
                };
                if unvisited(fwd) {
                    return fwd;
                }
                if unvisited(bwd) {
                    return bwd;
                }
            }
        }

        // Flat zero-modulation hold (A6): stop probing and hold still once `>= 3` poses confirm
        // blank wall / featureless sky noise (zero back-and-forth ping-pong).
        if self.flat_hold_latched || self.is_low_contrast_flat(rc) {
            return cur_clamped;
        }

        if self.cdaf_len == 2 {
            // Keep the 3-pose flat-check monotonic in `dir` whenever the two initial samples are
            // statistically indistinguishable (avoids an unnecessary reversal on blank walls while
            // still bracketing real peaks immediately).
            let n0 = self.cdaf_nodes[0];
            let n1 = self.cdaf_nodes[1];
            let comb_sd = n0.eff_sd_hi().hypot(n1.eff_sd_hi());
            if (n1.sig_hi - n0.sig_hi).abs() < 1.8 * comb_sd {
                let mono = if dir >= 0.0 {
                    n1.z_um + stride
                } else {
                    n0.z_um - stride
                };
                if mono >= self.z_min_um && mono <= self.z_max_um {
                    return mono;
                }
            }
        }

        if self.cdaf_len >= 2 {
            // Rank nodes by `sig_hi` with low-band tie-breaker when high-band is flat in the far
            // defocus tail (guides brackets cleanly back from a refuted borrowed foreground plane).
            let mut best_hi_i = 0usize;
            let mut min_hi_i = 0usize;
            let mut best_lo_i = 0usize;
            for i in 1..self.cdaf_len {
                if self.cdaf_nodes[i].sig_hi > self.cdaf_nodes[best_hi_i].sig_hi {
                    best_hi_i = i;
                }
                if self.cdaf_nodes[i].sig_hi < self.cdaf_nodes[min_hi_i].sig_hi {
                    min_hi_i = i;
                }
                if self.cdaf_nodes[i].sig_lo > self.cdaf_nodes[best_lo_i].sig_lo {
                    best_lo_i = i;
                }
            }
            let hi_mod = (self.cdaf_nodes[best_hi_i].sig_hi - self.cdaf_nodes[min_hi_i].sig_hi)
                / self.cdaf_nodes[best_hi_i]
                    .eff_sd_hi()
                    .hypot(self.cdaf_nodes[min_hi_i].eff_sd_hi());
            let best_lo = self.cdaf_nodes[best_lo_i];
            let best_i = if hi_mod < 1.8 && best_lo.sig_lo >= 4.5 * best_lo.eff_sd_lo() {
                best_lo_i
            } else {
                best_hi_i
            };
            let best = self.cdaf_nodes[best_i];
            let bz = best.z_um;
            if best_i + 1 == self.cdaf_len && bz + 0.8 * ups < self.z_max_um {
                return clamp_ordered(bz + stride, self.z_min_um, self.z_max_um);
            }
            if best_i == 0 && bz - 0.8 * ups > self.z_min_um {
                return clamp_ordered(bz - stride, self.z_min_um, self.z_max_um);
            }
            // Highest is interior: if either side has a wide gap (`> 1.5 * stride`, e.g. from the
            // initial pre-jump pose), tighten that gap at `bz ± stride`; otherwise expand one side
            // monotonically (or hold once `>= 6` poses have still found no significant shoulder).
            if best_i > 0 && best_i + 1 < self.cdaf_len {
                let left = self.cdaf_nodes[best_i - 1];
                let right = self.cdaf_nodes[best_i + 1];
                let span_l = (bz - left.z_um).abs();
                let span_r = (right.z_um - bz).abs();
                let dl = best.sig_hi - left.sig_hi;
                let dr = best.sig_hi - right.sig_hi;
                let sd_l = best.eff_sd_hi().hypot(left.eff_sd_hi());
                let sd_r = best.eff_sd_hi().hypot(right.eff_sd_hi());
                if self.cdaf_len >= 6 && dl < 2.2 * sd_l && dr < 2.2 * sd_r {
                    return cur_clamped;
                }
                let raw = if span_l > 1.5 * stride && dl > 2.2 * sd_l && span_l >= span_r {
                    bz - stride.min(0.5 * span_l)
                } else if span_r > 1.5 * stride && dr > 2.2 * sd_r {
                    bz + stride.min(0.5 * span_r)
                } else if dr <= dl
                    && self.cdaf_nodes[self.cdaf_len - 1].z_um + 0.8 * ups < self.z_max_um
                {
                    self.cdaf_nodes[self.cdaf_len - 1].z_um + stride
                } else if self.cdaf_nodes[0].z_um - 0.8 * ups > self.z_min_um {
                    self.cdaf_nodes[0].z_um - stride
                } else if self.cdaf_nodes[self.cdaf_len - 1].z_um + 0.8 * ups < self.z_max_um {
                    self.cdaf_nodes[self.cdaf_len - 1].z_um + stride
                } else {
                    return cur_clamped;
                };
                return clamp_ordered(raw, self.z_min_um, self.z_max_um);
            }
        }
        let fwd = cur_clamped + dir * stride;
        if fwd >= self.z_min_um && fwd <= self.z_max_um {
            fwd
        } else {
            clamp_ordered(cur_clamped - dir * stride, self.z_min_um, self.z_max_um)
        }
    }

    /// Detects a strict two-sided interior 3-point masked contrast peak and interpolates its exact
    /// focus plane via [`lorentz_peak_um`] (zero duplicate peak-fit math!).
    fn find_bracketed_contrast_peak(&self, r_crit_um: f64) -> Option<(f64, f64)> {
        if self.cdaf_len < 3 {
            return None;
        }
        let mut best_i = 0usize;
        let mut best_v = -1.0_f64;
        for (i, nd) in self.cdaf_nodes[..self.cdaf_len].iter().enumerate() {
            if nd.sig_hi > best_v {
                best_v = nd.sig_hi;
                best_i = i;
            }
        }
        if best_i == 0 || best_i + 1 >= self.cdaf_len {
            return None;
        }
        let left = self.cdaf_nodes[best_i - 1];
        let mid = self.cdaf_nodes[best_i];
        let right = self.cdaf_nodes[best_i + 1];
        // Require a local two-sided shoulder (rejects fitting an asymmetric 3-point curve against
        // a far pre-jump pose > 6 DoF away before the near flanking shoulder has been sampled).
        let rc = if r_crit_um.is_finite() && r_crit_um > 0.0 {
            r_crit_um
        } else {
            14.0
        };
        let arm_l = (mid.z_um - left.z_um).abs();
        let arm_r = (right.z_um - mid.z_um).abs();
        let max_arm = (6.0 * rc).max(2.6 * arm_l.min(arm_r).max(rc));
        if arm_l > max_arm || arm_r > max_arm {
            return None;
        }
        let snr_peak = mid.sig_hi / mid.sd_hi.max(1e-6);
        let drop_l = (mid.sig_hi - left.sig_hi) / mid.sd_hi.hypot(left.sd_hi).max(1e-6);
        let drop_r = (mid.sig_hi - right.sig_hi) / mid.sd_hi.hypot(right.sd_hi).max(1e-6);
        if snr_peak < 5.0 || drop_l < 2.2 || drop_r < 2.2 {
            return None;
        }
        // Reject noise-floor fluctuations on uniform flat walls/sky where `sig_hi` has not risen
        // meaningfully above the common-mode baseline floor.
        let mid_eff = mid.eff_sd_hi();
        let snr_eff = mid.sig_hi / mid_eff;
        let drop_l_eff = (mid.sig_hi - left.sig_hi) / mid_eff.hypot(left.eff_sd_hi());
        let drop_r_eff = (mid.sig_hi - right.sig_hi) / mid_eff.hypot(right.eff_sd_hi());
        if snr_eff < 5.0
            || (mid.nf_hi > 0.0 && mid.sig_hi < 4.8 * mid.nf_hi)
            || drop_l_eff < 2.1
            || drop_r_eff < 2.1
        {
            return None;
        }
        let floor = mid.sd_hi.max(1e-6);
        let z_pk = lorentz_peak_um(
            left.z_um,
            left.sig_hi + floor,
            mid.z_um,
            mid.sig_hi + floor,
            right.z_um,
            right.sig_hi + floor,
            0.0,
        );
        let half_span = 0.5 * (right.z_um - left.z_um).abs();
        let prom = drop_l.min(drop_r).clamp(1.5, 30.0);
        let stat_sig = half_span / (1.45 * prom);
        let shape_sig = 0.14 * half_span;
        let sig_pk = stat_sig.hypot(shape_sig).max(0.18 * r_crit_um).max(1.5);
        Some((clamp_ordered(z_pk, self.z_min_um, self.z_max_um), sig_pk))
    }

    const fn uninformative_output(
        phase: MaskedPhaseReduction,
        contrast: MaskedContrastReduction,
        cross_zone: CrossZoneFusionResult,
        reframe_flushed: bool,
    ) -> CooperativeFusionOutput {
        CooperativeFusionOutput {
            source: FusionSource::Uninformative,
            has_estimate: false,
            has_optical_support: false,
            target_z_um: 0.0,
            command_z_um: 0.0,
            sigma_um: 0.0,
            in_dof_prob: 0.0,
            in_std_dof_prob: 0.0,
            false_lock_prob: 1.0,
            lock_permitted: false,
            secondary_peak_mass: 0.0,
            damped_huge_defocus: false,
            needs_disambig_probe: false,
            dark_stack_frames: 0,
            reframe_flushed,
            reframe_applied: false,
            size_backup_applied: false,
            phase,
            multi_peak: MultiPeakResolution::INVALID,
            contrast,
            cross_zone,
            dfd: None,
        }
    }
}

/// Re-scores candidate `multi_peak` weights using the spatially resolved `masked_phase` grid when
/// the peaks correspond to distinct, high-PKR spatial depth planes (e.g. foreground fence slats or
/// peripheral background around a tapped subject) rather than intra-cell periodic-stripe aliasing.
///
/// Leaves `defocus_um` and `sigma_um` untouched (zero Fisher-precision double-counting) and returns
/// `mp` verbatim on coarse (`< 16`-cell) grids, low-PKR periodic textures, or whenever a strong
/// candidate peak lacks distinct spatial cell support.
fn reweight_multi_peak_from_mask(
    mut mp: MultiPeakPhaseObs,
    mask: &MaskWeights,
    cells: &[PhaseCellObs],
    tap_center: Option<[f64; 2]>,
    cfg: &Stage3FusionConfig,
) -> MultiPeakPhaseObs {
    let n = mask.cell_count();
    let count = (mp.peak_count as usize).min(MAX_PHASE_PEAKS);
    if n < 16 || cells.len() < n || count < 2 {
        return mp;
    }
    let mut max_score = 0.0_f64;
    let mut pk_valid = [false; MAX_PHASE_PEAKS];
    for (j, valid) in pk_valid.iter_mut().enumerate().take(count) {
        let pk = mp.peaks[j];
        if pk.defocus_um.is_finite()
            && pk.sigma_um.is_finite()
            && pk.sigma_um > 0.0
            && pk.peak_score.is_finite()
            && pk.peak_score > 0.0
            && pk.mask_affinity.is_finite()
            && pk.mask_affinity > 0.0
        {
            *valid = true;
            max_score = max_score.max(pk.peak_score);
        }
    }
    if max_score <= 0.0 {
        return mp;
    }

    let mut raw_cnt = [0u16; MAX_PHASE_PEAKS];
    let mut masked_w = [0.0_f64; MAX_PHASE_PEAKS];
    let mut total_valid = 0u16;
    let mut low_pkr_cnt = 0u16;
    let mut assigned_total = 0u16;

    for (i, c) in cells.iter().take(n).enumerate() {
        if !c.in_pdaf_region
            || !c.defocus_um.is_finite()
            || c.defocus_um.abs() > 1e7
            || !c.sigma_um.is_finite()
            || c.sigma_um <= 0.0
            || !c.confidence.is_finite()
            || !c.pkr.is_finite()
            || !c.hv_ratio.is_finite()
            || !c.clipped_fraction.is_finite()
        {
            continue;
        }
        let conf = c.confidence.clamp(0.0, 1.0);
        let hv = c.hv_ratio.clamp(0.0, 1.0);
        let clip = c.clipped_fraction.clamp(0.0, 1.0);
        if conf < cfg.min_cell_phase_conf || hv < 0.06 || clip >= 0.85 {
            continue;
        }
        total_valid = total_valid.saturating_add(1);
        if c.pkr < 1.25 {
            low_pkr_cnt = low_pkr_cnt.saturating_add(1);
        }

        let mut best_j: Option<usize> = None;
        let mut best_dist = f64::INFINITY;
        for (j, &valid) in pk_valid.iter().enumerate().take(count) {
            if !valid {
                continue;
            }
            let pk = mp.peaks[j];
            let dist = (c.defocus_um - pk.defocus_um).abs();
            let tol = 3.0 * c.sigma_um.max(pk.sigma_um).max(4.0);
            if dist <= tol && dist < best_dist {
                best_dist = dist;
                best_j = Some(j);
            }
        }
        let Some(j) = best_j else {
            continue;
        };
        raw_cnt[j] = raw_cnt[j].saturating_add(1);
        assigned_total = assigned_total.saturating_add(1);

        let mw = mask.effective_weight(i);
        if mw < cfg.min_cell_mask_weight {
            continue;
        }
        let cw = tap_center_cell_weight(mask.rows(), mask.cols(), i, tap_center);
        let ew = mw * cw;
        let hv_fac = (hv / 0.35).clamp(0.18, 1.0);
        let clip_fac = (1.0 - clip).clamp(0.15, 1.0);
        let pkr_fac = ((c.pkr.max(1.0) - 0.85) / 1.15).clamp(0.25, 1.0);
        let qual = conf * hv_fac * clip_fac * pkr_fac;
        // Weight by mask area and quality (not `1/sigma^2`) so an in-focus foreground slat or
        // peripheral edge cannot outweigh a larger, slightly defocused masked subject.
        masked_w[j] += ew * ew * qual;
    }

    if total_valid < 8
        || usize::from(low_pkr_cnt) * 5 >= usize::from(total_valid)
        || usize::from(assigned_total) * 2 < usize::from(total_valid)
    {
        return mp;
    }

    let mut supported = 0usize;
    let mut total_masked_w = 0.0_f64;
    for j in 0..count {
        if !pk_valid[j] {
            continue;
        }
        if raw_cnt[j] >= 2 {
            supported += 1;
        } else if mp.peaks[j].peak_score >= 0.40 * max_score {
            // Strong candidate absent from the spatial cell grid (e.g. periodic harmonic alias).
            return mp;
        }
        total_masked_w += masked_w[j];
    }
    if supported < 2 || !total_masked_w.is_finite() || total_masked_w <= 1e-9 {
        return mp;
    }

    for j in 0..count {
        if !pk_valid[j] {
            continue;
        }
        let share = (masked_w[j] / total_masked_w).clamp(0.0, 1.0);
        mp.peaks[j].peak_score = share.max(0.005);
        mp.peaks[j].mask_affinity = share.clamp(0.01, 1.0);
    }
    mp
}

/// Blends an optional coarse `SizeDistanceBackup` ONLY when optical uncertainty is itself very
/// broad (`s_opt > 0.55 * s_size`, e.g. ultra-dim noisy read) AND consistent under Cauchy tails.
/// Whenever the optical read is sharp (`s_opt <= 0.55 * s_size`), returns `(z_opt, s_opt, false)`
/// with literally `0.0` bias.
fn blend_optional_size_prior(
    z_opt: f64,
    s_opt: f64,
    size_ch: Option<(f64, f64, f64)>,
) -> (f64, f64, bool) {
    let Some((z_sz, s_sz, _)) = size_ch else {
        return (z_opt, s_opt, false);
    };
    if s_opt <= 0.55 * s_sz {
        return (z_opt, s_opt, false);
    }
    let u = (z_opt - z_sz).abs() / s_opt.hypot(s_sz).max(1.0);
    if u > 2.5 {
        return (z_opt, s_opt, false);
    }
    let cauchy_w = 1.0 / (1.0 + u * u);
    let p_opt = 1.0 / (s_opt * s_opt).max(1.0);
    let p_sz = cauchy_w / (s_sz * s_sz).max(1.0);
    let p_tot = p_opt + p_sz;
    (
        ((p_opt * z_opt + p_sz * z_sz) / p_tot),
        (1.0 / p_tot).sqrt(),
        true,
    )
}

/// Anchored heavy-tailed Student-t pair fusion: keeps the higher-trust primary `(z_pri, s_pri)`
/// strictly uncorrupted when the auxiliary channel `(z_aux, s_aux)` disagrees (`u > 3.0`), NEVER
/// swapping roles even if `s_aux < s_pri` (so a sharp mislinked background anchor cannot hijack a
/// verified local 3-point masked contrast peak or same-track reframe memory). Returns
/// `(z_fused, sigma_fused, aux_accepted)`.
fn student_t_fuse_anchored(z_pri: f64, s_pri: f64, z_aux: f64, s_aux: f64) -> (f64, f64, bool) {
    let sp = if s_pri.is_finite() {
        s_pri.clamp(1.0, 1e7)
    } else {
        1e7
    };
    if !z_aux.is_finite() || !s_aux.is_finite() || s_aux <= 0.0 || !z_pri.is_finite() {
        return (z_pri, sp, false);
    }
    let sa = s_aux.clamp(1.0, 1e7);
    let u = (z_pri - z_aux).abs() / sp.hypot(sa);
    if !u.is_finite() || u > 3.0 {
        return (z_pri, sp, false);
    }
    let pp = 1.0 / (sp * sp);
    let pa = if u <= 1.8 {
        let wt = 1.0 / (1.0 + 0.5 * u * u);
        wt / (sa * sa)
    } else {
        // Moderate disagreement (`1.8 < u <= 3.0`): strongly temper AND cap auxiliary precision at
        // the primary's own precision so a sharper borderline outlier cannot pull past mid-point.
        let t = 0.5 * u * u;
        let wt = 1.0 / (1.0 + t * t);
        (wt / (sa * sa)).min(pp)
    };
    let pt = pp + pa;
    if !pt.is_finite() || pt <= 0.0 {
        return (z_pri, sp, false);
    }
    ((pp * z_pri + pa * z_aux) / pt, (1.0 / pt).sqrt(), pa > 0.0)
}

#[inline]
fn calibrated_probs(
    sigma_um: f64,
    r_crit: f64,
    r_std: f64,
    r_fl: f64,
    sec_mass: f64,
) -> (f64, f64, f64) {
    let s = sigma_um.max(1.0);
    let keep = (1.0 - sec_mass).clamp(0.0, 1.0);
    let p_crit = (student_t4_central_prob(r_crit / s) * keep).clamp(0.0, 1.0);
    let p_std = (student_t4_central_prob(r_std / s) * keep).clamp(0.0, 1.0);
    let p_fl = (student_t4_two_sided_tail(r_fl / s) * keep + sec_mass).clamp(0.0, 1.0);
    (p_crit, p_std, p_fl)
}

#[derive(Debug, Clone, Copy)]
struct SynthCtx {
    cur_z: f64,
    r_crit: f64,
    r_std: f64,
    r_fl: f64,
    phase_red: MaskedPhaseReduction,
    mp_res: MultiPeakResolution,
    contrast: MaskedContrastReduction,
    cz_res: CrossZoneFusionResult,
    frame_dfd: Option<MaskedDfdEstimate>,
    cdaf_peak: Option<(f64, f64)>,
    stack_frames: u8,
    flushed: bool,
    reframe_applied: bool,
}

/// Helper converting a stored [`ReframeMemory`] extension back to approximate axial subject
/// distance in meters (`None` when inactive).
impl ReframeMemory {
    #[inline]
    pub fn anchor_distance_m(&self, lens: &LensSpec) -> Option<f64> {
        self.active
            .then(|| distance_m_from_extension_um(lens, self.anchor_z_um))
            .flatten()
    }
}
