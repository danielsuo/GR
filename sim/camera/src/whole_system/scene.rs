//! Spatial multi-layer video-sequence scene specification, ROI masking
//! granularities (`16×16`, `8×8`, `4×4`), pinhole reframe cosine geometry, and
//! deterministic ground-truth trajectory snapshots (eval/plant-only).

use super::{MAX_CROSS_ZONE_ANCHORS, ROI_MASK_CELLS, ROI_MASK_SIDE, THUMB_H, THUMB_W};
use gr_af_core::CameraProfile;
use serde::{Deserialize, Serialize};

/// Hardware ISP masking granularity exposed to the optical focus reducer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaskGranularity {
    /// Fine `16×16` ROI pixel/sub-cell mask (`256` independent weights).
    Fine16x16,
    /// Medium `8×8` hardware ISP sub-tile grid (`64` pooled `2×2` tiles).
    Tile8x8,
    /// Coarse `4×4` hardware ISP sub-tile grid (`16` pooled `4×4` tiles).
    Tile4x4,
}

impl MaskGranularity {
    pub const ALL: [Self; 3] = [Self::Fine16x16, Self::Tile8x8, Self::Tile4x4];

    #[inline]
    pub const fn side(self) -> usize {
        match self {
            Self::Fine16x16 => 16,
            Self::Tile8x8 => 8,
            Self::Tile4x4 => 4,
        }
    }

    /// Number of fine `16×16` cells along each edge of one pooled hardware tile.
    #[inline]
    pub const fn cell_span(self) -> usize {
        ROI_MASK_SIDE / self.side()
    }

    #[inline]
    pub const fn tile_count(self) -> usize {
        self.side() * self.side()
    }

    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Fine16x16 => "16x16",
            Self::Tile8x8 => "8x8",
            Self::Tile4x4 => "4x4",
        }
    }

    #[inline]
    pub const fn plain_label(self) -> &'static str {
        match self {
            Self::Fine16x16 => "Fine 16×16 mask",
            Self::Tile8x8 => "Medium 8×8 tile grid",
            Self::Tile4x4 => "Coarse 4×4 tile grid",
        }
    }
}

/// Row-major `16×16` dual subject-inclusion and obstacle-ignore mask (`u8` Q8).
///
/// Effective per-cell weight is `(subject_q8 / 255) * (1 - obstacle_q8 / 255)`,
/// matching the Stage-2/Stage-3 `af/vision` ↔ `af/core` contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoiMask {
    pub subject_q8: [u8; ROI_MASK_CELLS],
    pub obstacle_q8: [u8; ROI_MASK_CELLS],
}

impl RoiMask {
    /// Uniform loose rectangular box (`subject = 255`, `obstacle = 0`).
    pub const fn full_box() -> Self {
        Self {
            subject_q8: [255; ROI_MASK_CELLS],
            obstacle_q8: [0; ROI_MASK_CELLS],
        }
    }

    /// Empty mask (`subject = 0`, `obstacle = 0`).
    pub const fn empty() -> Self {
        Self {
            subject_q8: [0; ROI_MASK_CELLS],
            obstacle_q8: [0; ROI_MASK_CELLS],
        }
    }

    #[inline]
    pub fn cell_weight(&self, r: usize, c: usize) -> f64 {
        let idx = r * ROI_MASK_SIDE + c;
        let s = f64::from(self.subject_q8[idx]) / 255.0;
        let o = f64::from(self.obstacle_q8[idx]) / 255.0;
        s * (1.0 - o)
    }

    /// Mean `(subject_frac, obstacle_frac)` over hardware tile `(tr, tc)` at `gran`.
    pub fn tile_means(&self, tr: usize, tc: usize, gran: MaskGranularity) -> (f64, f64) {
        let span = gran.cell_span();
        let r0 = tr * span;
        let c0 = tc * span;
        let mut sum_s = 0u32;
        let mut sum_o = 0u32;
        for r in r0..(r0 + span) {
            for c in c0..(c0 + span) {
                let idx = r * ROI_MASK_SIDE + c;
                sum_s += u32::from(self.subject_q8[idx]);
                sum_o += u32::from(self.obstacle_q8[idx]);
            }
        }
        let denom = (span * span * 255) as f64;
        (f64::from(sum_s) / denom, f64::from(sum_o) / denom)
    }

    /// Scalar weight assigned to hardware tile `(tr, tc)` at `gran`:
    /// `mean(subject) * (1 - mean(obstacle))`.
    pub fn tile_weight(&self, tr: usize, tc: usize, gran: MaskGranularity) -> f64 {
        let (s, o) = self.tile_means(tr, tc, gran);
        (s * (1.0 - o)).clamp(0.0, 1.0)
    }

    /// Projects a fine `16×16` mask onto a coarse hardware tile grid, preferring
    /// pure uncontaminated subject tiles (vetoing tiles containing obstacle or
    /// heavy background contamination whenever at least one clean tile exists),
    /// and falling back smoothly to the cleanest available tiles when every
    /// coarse tile is partially mixed (e.g., fine branches spanning all `4×4`
    /// tiles).
    pub fn conservative_tile_projection(&self, gran: MaskGranularity) -> Self {
        if gran == MaskGranularity::Fine16x16 {
            return *self;
        }
        let side = gran.side();
        let span = gran.cell_span();
        let mut stats = [(0.0_f64, 0.0_f64); 64];
        let mut has_pure = false;
        let mut has_mostly_clean = false;
        for tr in 0..side {
            for tc in 0..side {
                let (s, o) = self.tile_means(tr, tc, gran);
                stats[tr * side + tc] = (s, o);
                if s >= 0.85 && o <= 0.02 {
                    has_pure = true;
                }
                if s >= 0.55 && o <= 0.20 {
                    has_mostly_clean = true;
                }
            }
        }
        let mut out = Self::empty();
        for tr in 0..side {
            for tc in 0..side {
                let (s, o) = stats[tr * side + tc];
                let (sq, oq) = if has_pure {
                    if s >= 0.85 && o <= 0.02 {
                        ((s * 255.0).round() as u8, 0u8)
                    } else {
                        (0u8, 255u8)
                    }
                } else if has_mostly_clean {
                    if s >= 0.55 && o <= 0.20 {
                        let w = (s * (1.0 - o) * (1.0 - o)).clamp(0.0, 1.0);
                        ((w * 255.0).round() as u8, (o * 255.0).round() as u8)
                    } else {
                        (0u8, 255u8)
                    }
                } else {
                    let w = (s * (1.0 - o)).clamp(0.0, 1.0);
                    ((w * 255.0).round() as u8, (o * 255.0).round() as u8)
                };
                for r in (tr * span)..((tr + 1) * span) {
                    for c in (tc * span)..((tc + 1) * span) {
                        let idx = r * ROI_MASK_SIDE + c;
                        out.subject_q8[idx] = sq;
                        out.obstacle_q8[idx] = oq;
                    }
                }
            }
        }
        out
    }
}

/// Real (or manifest-seeded) `16×16` spatial appearance and texture patch.
#[derive(Debug, Clone, PartialEq)]
pub struct TexturePatch16 {
    /// Scene-linear RGB in `[0, 4]` (allows modest specular headroom).
    pub rgb_linear: [[f32; 3]; ROI_MASK_CELLS],
    /// Local normalized gradient contrast in `[0, 2]`.
    pub contrast: [f32; ROI_MASK_CELLS],
    /// Horizontal-gradient (L/R phase-visible) share of total gradient energy in `[0, 1]`.
    pub hv_ratio: [f32; ROI_MASK_CELLS],
    /// Fraction of ADC-clipped / specular pixels in `[0, 1]`.
    pub clipped_frac: [f32; ROI_MASK_CELLS],
}

impl TexturePatch16 {
    /// Uniform synthetic patch helper for unit tests and flat layers.
    pub fn uniform(rgb: [f32; 3], contrast: f32, hv_ratio: f32, clipped_frac: f32) -> Self {
        Self {
            rgb_linear: [rgb; ROI_MASK_CELLS],
            contrast: [contrast.max(0.0); ROI_MASK_CELLS],
            hv_ratio: [hv_ratio.clamp(0.0, 1.0); ROI_MASK_CELLS],
            clipped_frac: [clipped_frac.clamp(0.0, 1.0); ROI_MASK_CELLS],
        }
    }

    pub fn mean_rgb(&self) -> [f32; 3] {
        let mut acc = [0.0_f64; 3];
        for px in &self.rgb_linear {
            acc[0] += f64::from(px[0]);
            acc[1] += f64::from(px[1]);
            acc[2] += f64::from(px[2]);
        }
        let inv = 1.0 / (ROI_MASK_CELLS as f64);
        [
            (acc[0] * inv) as f32,
            (acc[1] * inv) as f32,
            (acc[2] * inv) as f32,
        ]
    }
}

/// Semantic depth layer (strictly plant/eval-internal; never exposed in `CausalFrameObs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SceneLayerKind {
    Subject,
    SubjectExtension,
    Obstacle,
    Occluder,
    Background,
}

/// Static foreground/clutter obstacle overlaid across the subject region.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObstacleSpec {
    None,
    /// High-contrast glasses frame rim encircling the central eye (`rows 4..12, cols 4..12`
    /// remain clean eye so both `16×16` and `4×4` can isolate the eye while an unmasked box
    /// is dominated by the closer frame rim).
    GlassesRim {
        depth_m: f64,
        contrast_mult: f64,
        rgb_linear: [f32; 3],
    },
    /// Periodic vertical fence slats specified by a 16-bit column mask inside the ROI
    /// (e.g., `cols 0..3` and `8..11` leave `4×4` tile columns `1` and `3` clean).
    PeriodicFence {
        depth_m: f64,
        slat_cols_mask: u16,
        contrast_mult: f64,
        rgb_linear: [f32; 3],
    },
    /// Fine lattice of twigs/branches (`1–2` cells wide crossing every `4×4` tile)
    /// so `16×16` cleanly separates subject from branches while coarse `4×4` mixes them.
    FineBranches {
        depth_m: f64,
        contrast_mult: f64,
        rgb_linear: [f32; 3],
    },
    /// Bright specular window reflection bands at a distinct reflected depth plane.
    WindowReflection {
        depth_m: f64,
        contrast_mult: f64,
        clipped_frac: f64,
        rgb_linear: [f32; 3],
    },
}

impl ObstacleSpec {
    /// Returns the obstacle's metric depth (`m`), if present.
    pub const fn depth_m(self) -> Option<f64> {
        match self {
            Self::None => None,
            Self::GlassesRim { depth_m, .. }
            | Self::PeriodicFence { depth_m, .. }
            | Self::FineBranches { depth_m, .. }
            | Self::WindowReflection { depth_m, .. } => Some(depth_m),
        }
    }

    /// Evaluates whether local normalized ROI coordinate `(u, v)` in `[0, 1)^2`
    /// (quantized to `16×16` cell `(r, c)`) is covered by the obstacle.
    pub fn hits_cell(self, r: usize, c: usize) -> bool {
        match self {
            Self::None => false,
            Self::GlassesRim { .. } => {
                // Thick top/bottom/side frame rim occupying the outer 4-cell border,
                // leaving the central 8×8 eye (4 pure 4×4 tiles) unobstructed.
                let on_top_bot = (1..4).contains(&r) || (12..15).contains(&r);
                let on_sides = (1..4).contains(&c) || (12..15).contains(&c);
                on_top_bot || on_sides
            }
            Self::PeriodicFence { slat_cols_mask, .. } => (slat_cols_mask & (1u16 << c)) != 0,
            Self::FineBranches { .. } => {
                // Crosses every 4×4 block with a 1-cell vertical twig + 1-cell horizontal twig
                // (7/16 = 43.75% of each 4×4 tile, leaving 9/16 clean at 16×16 and 1/4 pure at 8×8).
                (c % 4 == 1) || (r % 4 == 1)
            }
            Self::WindowReflection { .. } => {
                // Bright vertical glare on left half + narrow specular streak on col 10.
                c < 7 || (c == 10 && r < 12)
            }
        }
    }
}

/// Optional deterministic surface-texture override for Scenario 6 (and `EV -6` dark check).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextureOverride {
    /// Use the real RGB-D patch's natural per-cell contrast and `hv_ratio`.
    Natural,
    /// Featureless / very low-contrast surface.
    FlatLowContrast { contrast: f64 },
    /// Pure horizontal-only edges (`hv_ratio = 0.0`, invisible to 1D L/R phase detect,
    /// crisp to vertical-gradient contrast AF and `QuadPd`).
    HorizontalOnly { contrast: f64 },
    /// Periodic vertical stripes creating a second phase-correlation peak separated by
    /// `alias_period_px` (with relative amplitude `secondary_amp_ratio`).
    RepeatingStripes {
        contrast: f64,
        alias_period_px: f64,
        alias_sign: f64,
        secondary_amp_ratio: f64,
    },
}

/// Same-subject / same-surface extension (e.g., torso or wall) anchored relative
/// to the primary subject and optionally reaching into the inner phase-detect zone.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SubjectExtensionSpec {
    /// Normalized bounding box `[x0, y0, x1, y1]` at `t = 0` (shifts with subject/reframe).
    pub bbox_xyxy_norm: [f64; 4],
    /// Small depth offset relative to `subject_depth_m` (e.g., `±0.03 m` for torso).
    pub depth_offset_m: f64,
}

/// Brief foreground pole or passerby sweeping across the subject in `[start_ms, end_ms]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TransientOccluder {
    pub start_ms: f64,
    pub end_ms: f64,
    pub depth_m: f64,
    pub contrast: f64,
    pub rgb_linear: [f32; 3],
}

impl TransientOccluder {
    /// Returns the horizontal occlusion fraction `[0, 1]` and covered normalized
    /// box `[x0, y0, x1, y1]` relative to `subj_roi` at timestamp `t_ms`.
    /// Strictly `None` outside `(start_ms, end_ms)`.
    pub fn active_box(&self, t_ms: f64, subj_roi: [f64; 4]) -> Option<[f64; 4]> {
        if t_ms < self.start_ms || t_ms >= self.end_ms || self.end_ms <= self.start_ms {
            return None;
        }
        let prog = ((t_ms - self.start_ms) / (self.end_ms - self.start_ms)).clamp(0.0, 1.0);
        let sw = (subj_roi[2] - subj_roi[0]).max(0.04);
        let pole_w = (sw * 1.35).clamp(0.08, 0.40);
        // Smoothly enters from left of subject, covers full subject across middle 60%, exits right.
        let cx_start = subj_roi[0] - 0.15 * pole_w;
        let cx_end = subj_roi[2] + 0.15 * pole_w;
        let cx = cx_start + (cx_end - cx_start) * prog;
        let x0 = (cx - 0.5 * pole_w).clamp(0.0, 1.0);
        let x1 = (cx + 0.5 * pole_w).clamp(0.0, 1.0);
        if x1 <= x0 + 1e-4 {
            None
        } else {
            Some([x0, 0.0, x1, 1.0])
        }
    }
}

/// Smooth nodal-point camera rotation shifting the subject from `start_center`
/// to `end_center` with exact pinhole `cos(theta)` focus-plane projection.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReframeSpec {
    pub start_ms: f64,
    pub end_ms: f64,
    /// Target normalized shift `[dx_norm, dy_norm]` of the subject on the sensor.
    pub delta_norm: [f64; 2],
}

/// Pre-S1 lift-and-level camera raise motion (causal IMU signature for `RaiseToShoot`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RaiseMotionSpec {
    pub lift_start_ms: f64,
    pub lift_end_ms: f64,
    /// Downward pitch angle while carried before lifting (radians, e.g. `-0.65`).
    pub carry_pitch_rad: f64,
}

/// Walk / whip-pan carry motion applied during `[start_ms, end_ms]` before S1.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CarryMotionSpec {
    pub start_ms: f64,
    pub end_ms: f64,
    /// Peak angular velocity during pan/walk bursts (`rad/s`).
    pub peak_omega_rad_s: f64,
    /// Fraction of each `1,000 ms` carry cycle spent actively panning/walking (`0..=1`).
    pub pan_duty_frac: f64,
    /// Near/far depth swing (`m`) of background objects swept past during carry.
    pub sweep_depth_near_m: f64,
    pub sweep_depth_far_m: f64,
}

/// Complete deterministic multi-frame video scene specification.
#[derive(Debug, Clone)]
pub struct VideoSceneSpec {
    pub scene_id: String,
    pub ev: f64,
    /// Initial subject radial/plane distance at `t = 0` (`m`, before reframe cosine).
    pub subject_dist_0_m: f64,
    /// Axial subject velocity (`m/s`; negative = approaching, positive = receding).
    pub subject_vz_mps: f64,
    /// Initial subject bounding box `[x0, y0, x1, y1]` (normalized `[0, 1]`) at `t = 0`.
    pub subject_roi_0_norm: [f64; 4],
    /// Initial user/camera AF box `[x0, y0, x1, y1]` (may be wider/offset than `subject_roi_0_norm`,
    /// e.g. for 60% high-contrast background edge clutter!).
    pub initial_af_roi_norm: [f64; 4],
    /// Subject lateral velocity in normalized frame units per second.
    pub subject_vxy_norm_s: [f64; 2],
    /// Background plane distance (`m`).
    pub bg_dist_m: f64,
    /// Multiplier applied to background patch contrast (e.g. `2.8` for busy background).
    pub bg_contrast_mult: f64,
    /// Multiplier applied to subject patch contrast.
    pub subject_contrast_mult: f64,
    /// Optional obstacle overlaid across `initial_af_roi_norm` / subject region.
    pub obstacle: ObstacleSpec,
    /// Optional surface-texture override on the subject.
    pub texture_override: TextureOverride,
    /// Optional same-object extension touching the inner phase-detect zone.
    pub subject_extension: Option<SubjectExtensionSpec>,
    /// Optional brief foreground occluder (pole/passerby).
    pub occluder: Option<TransientOccluder>,
    /// Optional nodal-point focus-and-reframe rotation.
    pub reframe: Option<ReframeSpec>,
    /// Optional pre-S1 lift-and-level raise motion.
    pub raise_motion: Option<RaiseMotionSpec>,
    /// Optional pre-S1 walk/whip-pan carry motion.
    pub carry_motion: Option<CarryMotionSpec>,
    /// Physiological hand-tremor amplitude (`rad/s`).
    pub tremor_rad_s: f64,
    /// Deterministic phase seed for tremor/carry waveforms.
    pub motion_phase: f64,
    /// Whether this trial is intentionally unfocusable (e.g. `EV -6` honest-abstain check).
    pub is_unfocusable: bool,
    /// Whether the subject is stationary for AF-C anti-wobble evaluation.
    pub is_stationary_wobble_check: bool,
    /// Real or manifest-seeded `16×16` subject appearance/texture patch.
    pub subject_patch: TexturePatch16,
    /// Real or manifest-seeded `16×16` background appearance/texture patch.
    pub bg_patch: TexturePatch16,
    /// Downsampled `32×24` scene-linear RGB background canvas (`THUMB_W * THUMB_H`).
    pub canvas_rgb_linear: Vec<[f32; 3]>,
}

/// Ground-truth scene state at a single timestamp `t_ms` (strictly plant/eval-only).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneSnapshot {
    pub t_ms: f64,
    /// Plane-parallel optical distance to the subject (`m`, including reframe cosine).
    pub subject_dist_m: f64,
    /// Image-plane optical extension of the subject (`µm` from infinity, incl. focus shift).
    pub subject_ext_um: f64,
    /// Background distance (`m`) and optical extension (`µm`).
    pub bg_dist_m: f64,
    pub bg_ext_um: f64,
    /// Optional obstacle optical extension (`µm`).
    pub obstacle_ext_um: Option<f64>,
    /// Optional active transient occluder box and optical extension (`µm`).
    pub occluder_box_norm: Option<[f64; 4]>,
    pub occluder_ext_um: Option<f64>,
    /// Subject bounding box in normalized frame coordinates `[x0, y0, x1, y1]`.
    pub subject_roi_norm: [f64; 4],
    /// Reference frame box for obstacle alignment (shifts with subject/reframe).
    pub obstacle_frame_norm: [f64; 4],
    /// Optional shifted same-subject extension box and optical extension (`µm`).
    pub extension_box_norm: Option<[f64; 4]>,
    pub extension_ext_um: Option<f64>,
    /// True raw body angular velocity `[yaw, pitch]` (`rad/s`, before IBIS/OIS).
    pub body_gyro_rad_s: [f64; 2],
    /// True body pitch angle (`rad`, `0.0` = level, negative = pointing down).
    pub body_pitch_rad: f64,
    /// Exact pinhole `cos(theta_now) / cos(theta_0)` ratio from reframe geometry.
    pub reframe_cosine_ratio: f64,
    /// Whether the camera is currently inside a carry-pan sweep segment.
    pub in_carry_sweep: bool,
    /// Carry-sweep apparent scene depth override (`µm`) when sweeping past street clutter.
    pub carry_override_ext_um: Option<f64>,
}

/// Cosine of the pinhole ray angle at normalized sensor coordinate `(nx, ny)`.
#[inline]
pub fn ray_cosine_at_norm(profile: &CameraProfile, nx: f64, ny: f64) -> f64 {
    let f = profile.lens.focal_length_mm.max(1.0);
    let x_mm = (nx - 0.5) * profile.sensor().width_mm;
    let y_mm = (ny - 0.5) * profile.sensor().height_mm;
    let r2 = (x_mm * x_mm + y_mm * y_mm) / (f * f);
    1.0 / (1.0 + r2).sqrt()
}

/// Clamps and normalizes an `[x0, y0, x1, y1]` ROI inside `[0, 1]^2` with minimum size `min_side`.
pub fn clamp_roi_xyxy(roi: [f64; 4], min_side: f64) -> [f64; 4] {
    let ms = min_side.clamp(0.01, 0.5);
    let safe = |v: f64, fallback: f64| if v.is_finite() { v } else { fallback };
    let mut x0 = safe(roi[0], 0.4).clamp(0.0, 1.0);
    let mut y0 = safe(roi[1], 0.4).clamp(0.0, 1.0);
    let mut x1 = safe(roi[2], 0.6).clamp(0.0, 1.0);
    let mut y1 = safe(roi[3], 0.6).clamp(0.0, 1.0);
    if x1 < x0 {
        core::mem::swap(&mut x0, &mut x1);
    }
    if y1 < y0 {
        core::mem::swap(&mut y0, &mut y1);
    }
    let w = (x1 - x0).clamp(ms, 1.0);
    let h = (y1 - y0).clamp(ms, 1.0);
    let cx = (0.5 * (x0 + x1)).clamp(0.5 * w, 1.0 - 0.5 * w);
    let cy = (0.5 * (y0 + y1)).clamp(0.5 * h, 1.0 - 0.5 * h);
    [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h]
}

#[inline]
pub fn roi_center(roi: [f64; 4]) -> [f64; 2] {
    [0.5 * (roi[0] + roi[2]), 0.5 * (roi[1] + roi[3])]
}

/// Intersection-over-union of two normalized `[x0, y0, x1, y1]` boxes.
pub fn roi_iou(a: [f64; 4], b: [f64; 4]) -> f64 {
    let ix = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let iy = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = ix * iy;
    if inter <= 0.0 {
        return 0.0;
    }
    let aa = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let ab = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = aa + ab - inter;
    if union <= 1e-12 {
        0.0
    } else {
        (inter / union).clamp(0.0, 1.0)
    }
}

/// Picks up to [`MAX_CROSS_ZONE_ANCHORS`] causal inner-phase-detect sample points
/// nearest to `roi_xyxy_norm` (strictly from public `CameraProfile` geometry).
pub fn default_inner_anchor_points(profile: &CameraProfile, roi: [f64; 4]) -> Vec<[f64; 2]> {
    let Some(arr) = profile.phase_detect().array() else {
        return Vec::new();
    };
    let pad_x = (0.03_f64).min(0.2 * arr.coverage_width_fraction());
    let pad_y = (0.03_f64).min(0.2 * arr.coverage_height_fraction());
    let ix0 = arr.coverage_x0_norm + pad_x;
    let ix1 = (arr.coverage_x1_norm - pad_x).max(ix0);
    let iy0 = arr.coverage_y0_norm + pad_y;
    let iy1 = (arr.coverage_y1_norm - pad_y).max(iy0);
    let [cx, cy] = roi_center(roi);
    let nx = cx.clamp(ix0, ix1);
    let ny = cy.clamp(iy0, iy1);
    let offsets = [[0.0, 0.0], [-0.06, 0.0], [0.06, 0.0], [0.0, 0.06]];
    let mut out = Vec::with_capacity(MAX_CROSS_ZONE_ANCHORS);
    for [ox, oy] in offsets {
        let dir_y = if cy > 0.5 { -oy } else { oy };
        out.push([(nx + ox).clamp(ix0, ix1), (ny + dir_y).clamp(iy0, iy1)]);
    }
    out
}

/// Smoothstep `3u^2 - 2u^3` and its derivative `6u(1 - u)` on `[0, 1]`.
#[inline]
fn smoothstep_and_deriv(u: f64) -> (f64, f64) {
    if u <= 0.0 {
        (0.0, 0.0)
    } else if u >= 1.0 {
        (1.0, 0.0)
    } else {
        (u * u * (3.0 - 2.0 * u), 6.0 * u * (1.0 - u))
    }
}

impl VideoSceneSpec {
    /// Converts a metric distance (`m`) to clamped image-plane extension (`µm`).
    #[inline]
    pub fn dist_to_ext_um(profile: &CameraProfile, aperture_f: f64, dist_m: f64) -> f64 {
        let mfd = profile.lens.min_focus_distance_m();
        let d = dist_m.clamp(mfd * 1.01, 200.0);
        let stroke = profile.lens.normal_stroke_um().max(20.0);
        let shift = profile.lens.focus_shift_um(aperture_f);
        (profile.lens.extension_um(d) + shift).clamp(0.0, stroke * 0.98)
    }

    /// Evaluates the exact deterministic ground-truth snapshot at `t_ms`.
    pub fn snapshot_at(
        &self,
        profile: &CameraProfile,
        aperture_f: f64,
        t_ms: f64,
    ) -> SceneSnapshot {
        let mfd = profile.lens.min_focus_distance_m();
        let t_motion_s = (t_ms.max(-1_500.0)) * 1e-3;
        // Freeze axial/lateral walking during distant pre-S1 carry so the subject arrives at
        // `subject_dist_0_m` cleanly at S1 (`t = 0`), while still moving during the last 0.8 s
        // of preview if `t_ms > -800.0` (so preview tracking observes real motion!).
        let t_walk_s = if t_ms < -800.0 { -0.8 } else { t_motion_s };
        let base_dist_m =
            (self.subject_dist_0_m + self.subject_vz_mps * t_walk_s).clamp(mfd * 1.05, 80.0);

        // Smooth nodal-point reframe shift and corresponding camera angular velocity.
        let mut reframe_dx = 0.0;
        let mut reframe_dy = 0.0;
        let mut reframe_gyro = [0.0, 0.0];
        if let Some(rf) = self.reframe {
            let dur_ms = (rf.end_ms - rf.start_ms).max(1.0);
            let u = (t_ms - rf.start_ms) / dur_ms;
            let (s, ds_du) = smoothstep_and_deriv(u);
            reframe_dx = rf.delta_norm[0] * s;
            reframe_dy = rf.delta_norm[1] * s;
            let du_dt_s = 1_000.0 / dur_ms;
            let f_mm = profile.lens.focal_length_mm.max(1.0);
            // Sensor shift `dnx = -dyaw * f / w` -> `yaw_rate = -(dnx/dt) * w / f`.
            reframe_gyro[0] =
                -(rf.delta_norm[0] * ds_du * du_dt_s) * profile.sensor().width_mm / f_mm;
            reframe_gyro[1] =
                -(rf.delta_norm[1] * ds_du * du_dt_s) * profile.sensor().height_mm / f_mm;
        }

        // Apparent angular size scales inversely with distance (`d0 / d(t)`).
        let scale = (self.subject_dist_0_m / base_dist_m.max(0.05)).clamp(0.55, 1.85);
        let [c0x, c0y] = roi_center(self.subject_roi_0_norm);
        let w0 = (self.subject_roi_0_norm[2] - self.subject_roi_0_norm[0]).max(0.02);
        let h0 = (self.subject_roi_0_norm[3] - self.subject_roi_0_norm[1]).max(0.02);
        let shift_x = self.subject_vxy_norm_s[0] * t_walk_s + reframe_dx;
        let shift_y = self.subject_vxy_norm_s[1] * t_walk_s + reframe_dy;
        let cx = c0x + shift_x;
        let cy = c0y + shift_y;
        let sw = (w0 * scale).clamp(0.02, 0.90);
        let sh = (h0 * scale).clamp(0.02, 0.90);
        let subject_roi_norm = clamp_roi_xyxy(
            [cx - 0.5 * sw, cy - 0.5 * sh, cx + 0.5 * sw, cy + 0.5 * sh],
            0.02,
        );
        let obstacle_frame_norm = clamp_roi_xyxy(
            [
                self.initial_af_roi_norm[0] + shift_x,
                self.initial_af_roi_norm[1] + shift_y,
                self.initial_af_roi_norm[2] + shift_x,
                self.initial_af_roi_norm[3] + shift_y,
            ],
            0.03,
        );

        // Exact pinhole cosine focus-plane projection when reframing around the nodal point:
        // radial distance `R = base_dist_m / cos(theta_0)`, plane distance `d = R * cos(theta_now)`.
        let [cn_x, cn_y] = roi_center(subject_roi_norm);
        let reframe_cosine_ratio = if self.reframe.is_some() {
            let cos0 = ray_cosine_at_norm(profile, c0x, c0y).max(0.2);
            let cos_now = ray_cosine_at_norm(profile, cn_x, cn_y).max(0.2);
            cos_now / cos0
        } else {
            1.0
        };
        let subject_dist_m = (base_dist_m * reframe_cosine_ratio).clamp(mfd * 1.03, 80.0);
        let subject_ext_um = Self::dist_to_ext_um(profile, aperture_f, subject_dist_m);

        let bg_dist_m = self.bg_dist_m.clamp(mfd * 1.02, 150.0);
        let bg_ext_um = Self::dist_to_ext_um(profile, aperture_f, bg_dist_m);
        let obstacle_ext_um = self
            .obstacle
            .depth_m()
            .map(|d| Self::dist_to_ext_um(profile, aperture_f, d));

        let (occluder_box_norm, occluder_ext_um) = match self.occluder {
            Some(occ) => match occ.active_box(t_ms, subject_roi_norm) {
                Some(b) => (
                    Some(b),
                    Some(Self::dist_to_ext_um(profile, aperture_f, occ.depth_m)),
                ),
                None => (None, None),
            },
            None => (None, None),
        };

        let (extension_box_norm, extension_ext_um) = match self.subject_extension {
            Some(ext) => {
                let b = clamp_roi_xyxy(
                    [
                        ext.bbox_xyxy_norm[0] + shift_x,
                        ext.bbox_xyxy_norm[1] + shift_y,
                        ext.bbox_xyxy_norm[2] + shift_x,
                        ext.bbox_xyxy_norm[3] + shift_y,
                    ],
                    0.02,
                );
                let d = (subject_dist_m + ext.depth_offset_m).clamp(mfd * 1.02, 80.0);
                (Some(b), Some(Self::dist_to_ext_um(profile, aperture_f, d)))
            }
            None => (None, None),
        };

        // Raise-to-shoot pitch profile.
        let mut body_pitch_rad = 0.0;
        let mut raise_pitch_rate = 0.0;
        if let Some(rm) = self.raise_motion {
            let dur_ms = (rm.lift_end_ms - rm.lift_start_ms).max(1.0);
            let u = (t_ms - rm.lift_start_ms) / dur_ms;
            let (s, ds_du) = smoothstep_and_deriv(u);
            body_pitch_rad = rm.carry_pitch_rad * (1.0 - s);
            raise_pitch_rate = (-rm.carry_pitch_rad) * ds_du * (1_000.0 / dur_ms);
        }

        // Carry walk/whip-pan motion and drifting street depth.
        let mut carry_gyro = [0.0, 0.0];
        let mut in_carry_sweep = false;
        let mut carry_override_ext_um = None;
        if let Some(cm) = self.carry_motion {
            if t_ms >= cm.start_ms && t_ms < cm.end_ms {
                let local_ms = t_ms - cm.start_ms;
                let cycle_frac = (local_ms % 1_000.0) / 1_000.0;
                if cycle_frac < cm.pan_duty_frac.clamp(0.0, 1.0) {
                    in_carry_sweep = true;
                    let w = cm.peak_omega_rad_s.max(0.0);
                    let ph = local_ms * 0.009 + self.motion_phase;
                    // Keep magnitude clearly above pan threshold during the active pan burst.
                    carry_gyro[0] = w
                        * (0.65 + 0.35 * ph.sin())
                        * if (local_ms as i64 / 500) % 2 == 0 {
                            1.0
                        } else {
                            -1.0
                        };
                    carry_gyro[1] = 0.45 * w * (ph * 1.3 + 0.6).cos();
                    let wave = 0.5 + 0.5 * (local_ms * 0.0065 + self.motion_phase).sin();
                    let d_near = cm.sweep_depth_near_m.max(mfd * 1.15);
                    let d_far = cm.sweep_depth_far_m.max(d_near + 0.5);
                    let d_sweep = d_near + (d_far - d_near) * wave;
                    carry_override_ext_um =
                        Some(Self::dist_to_ext_um(profile, aperture_f, d_sweep));
                }
            }
        }

        // Multi-frequency physiological hand tremor (~7–10 Hz).
        let ph = self.motion_phase;
        let tremor_x = self.tremor_rad_s
            * (0.7 * (0.044 * t_ms + ph).sin() + 0.3 * (0.061 * t_ms + 1.7 * ph).cos());
        let tremor_y = self.tremor_rad_s
            * (0.6 * (0.049 * t_ms + ph + 1.1).cos() + 0.4 * (0.037 * t_ms + 0.5).sin());

        let body_gyro_rad_s = [
            tremor_x + reframe_gyro[0] + carry_gyro[0],
            tremor_y + reframe_gyro[1] + raise_pitch_rate + carry_gyro[1],
        ];

        SceneSnapshot {
            t_ms,
            subject_dist_m,
            subject_ext_um,
            bg_dist_m,
            bg_ext_um,
            obstacle_ext_um,
            occluder_box_norm,
            occluder_ext_um,
            subject_roi_norm,
            obstacle_frame_norm,
            extension_box_norm,
            extension_ext_um,
            body_gyro_rad_s,
            body_pitch_rad,
            reframe_cosine_ratio,
            in_carry_sweep,
            carry_override_ext_um,
        }
    }

    /// Classifies the front-most visible layer at normalized frame coordinate `(nx, ny)`.
    #[inline]
    pub fn layer_at(&self, snap: &SceneSnapshot, nx: f64, ny: f64) -> SceneLayerKind {
        if let Some(occ) = snap.occluder_box_norm {
            if contains_pt(occ, nx, ny) {
                return SceneLayerKind::Occluder;
            }
        }
        if !matches!(self.obstacle, ObstacleSpec::None)
            && contains_pt(snap.obstacle_frame_norm, nx, ny)
        {
            let of = snap.obstacle_frame_norm;
            let u = ((nx - of[0]) / (of[2] - of[0]).max(1e-6)).clamp(0.0, 0.999_999);
            let v = ((ny - of[1]) / (of[3] - of[1]).max(1e-6)).clamp(0.0, 0.999_999);
            let c = (u * ROI_MASK_SIDE as f64) as usize;
            let r = (v * ROI_MASK_SIDE as f64) as usize;
            if self.obstacle.hits_cell(r, c) {
                return SceneLayerKind::Obstacle;
            }
        }
        if contains_pt(snap.subject_roi_norm, nx, ny) {
            return SceneLayerKind::Subject;
        }
        if let Some(ext) = snap.extension_box_norm {
            if contains_pt(ext, nx, ny) {
                return SceneLayerKind::SubjectExtension;
            }
        }
        SceneLayerKind::Background
    }

    /// Looks up the background canvas RGB at thumbnail cell `(tx, ty)`.
    #[inline]
    pub fn canvas_rgb_at(&self, tx: usize, ty: usize) -> [f32; 3] {
        let idx = ty.min(THUMB_H - 1) * THUMB_W + tx.min(THUMB_W - 1);
        self.canvas_rgb_linear
            .get(idx)
            .copied()
            .unwrap_or([0.18, 0.18, 0.18])
    }
}

#[inline]
fn contains_pt(b: [f64; 4], x: f64, y: f64) -> bool {
    x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]
}
