//! Strictly causal per-camera faithful stock autofocus arm (`stock_repro`)
//! wrapping [`gr_af_core::stock_repro::StockCameraAf`].
//!
//! Feeds each camera family strictly the causal observations its real hardware
//! and firmware support (zero obstacle-mask weighting, zero axial IBIS focus,
//! zero PDAF on contrast-only bodies, zero eye detections when `!has_eye_af`,
//! zero body/DNN detections when `!has_subject_dnn`, and zero ground truth),
//! and forwards raw [`AfCommand`] outputs unmasked to `TrackingPlant`.

use crate::whole_system::ShootingMode;
use gr_af_core::stock_repro::{
    box_average_luma, FujiAfcCustomSet, FujiCafState, FujiDetectMode, FujiEyeSelect,
    PanasonicOneAreaSize, RicohFaceMode, RicohTouchAf, StockAfConfig, StockAfDescriptor,
    StockAreaMode, StockCameraAf, StockDetection, StockFocusMode, StockFrameObs, StockLumaGrid,
    StockProvenance, StockRoi, StockSnapDistance, StockSubjectPart, PANASONIC_AREA_23_ORIGINS,
};
use gr_af_core::{
    profiles, AfCommand, AfController, AfStatus, CameraProfile, PdafZoneSample,
    MAX_CROSS_ZONE_ANCHORS,
};
use gr_af_vision::decode::DecodeConfig;
use gr_af_vision::person_head::PersonHeadArena;
use gr_af_vision::tracker::{
    q16_to_f32, ClassicalMaskBackend, EyeSide, FrameView, MaskTrackBackend, RectQ16,
    SubjectCandidate, TapRegime, TargetKind, MAX_CANDIDATES,
};
use gr_af_vision::weights::OwnedPersonHeadWeights;
use serde::{Deserialize, Serialize};

use super::controllers::{
    cached_person_head, center_default_box, clamp_box, idle_action, tap_box_around,
    CausalRoiRequest, CausalTrackingObs, CausalVisionObs, TrackingAction, TrackingArmInfo,
    TrackingController, TrackingEpisodeCtx,
};
use super::world::{LV_HEIGHT, LV_RGB_BYTES, LV_WIDTH, ROI_SIDE};
use super::ARM_STOCK_REPRO;

const CYC_STOCK_REPRO_STEP: u64 = 52_000;
const CYC_LUMA_GRID: u64 = 18_000;
const CYC_PATCH_TRACK: u64 = 24_000;
const CYC_AREA_23: u64 = 4_000;

/// Downsampled luma plane dimensions (`128x96` box-averaged `2x2` -> `64x48`)
/// supplied to Ricoh's frozen `8x8` SSD tracker (`8/64 = 0.125`, `8/48 = 0.167`).
const LUMA_GRID_W: usize = LV_WIDTH / 2;
const LUMA_GRID_H: usize = LV_HEIGHT / 2;
const LUMA_GRID_CELLS: usize = LUMA_GRID_W * LUMA_GRID_H;
const LUMA_FULL_CELLS: usize = LV_WIDTH * LV_HEIGHT;

const MAX_STOCK_DETECTIONS: usize = 32;
const MAX_TRACKLETS: usize = 16;
const TRACKLET_TTL_MS: f64 = 180.0;
const DETECT_PERIOD_MS: f64 = 15.0;
const PERSON_HEAD_PERIOD_MS: f64 = 250.0;
const TAP_HIT_PAD: f32 = 0.03;

/// Phase-cell confidence half-saturation SNR used by `world::observe_roi_optics`
/// (`conf = eff_snr / (eff_snr + 2.2)`) and 1D waveform contrast gain matching
/// `sim/camera`'s noise-normalized PDAF zone scale (`5.8 * snr`).
const PHASE_CONF_HALF_SNR: f64 = 2.2;
const PHASE_SNR_TO_CONTRAST: f64 = 5.8;

/// Discriminated stock autofocus reproduction family matching [`StockCameraAf`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StockAfFamily {
    RicohGr,
    PanasonicVenus,
    #[serde(rename = "fuji_xproc5")]
    FujiXProc5,
    RefDualPixel,
    RefCompactCdaf,
}

impl StockAfFamily {
    /// Classifies a live [`StockCameraAf`] instance by its active inner engine.
    pub const fn of(af: &StockCameraAf) -> Self {
        if af.as_ricoh().is_some() {
            Self::RicohGr
        } else if af.as_panasonic().is_some() {
            Self::PanasonicVenus
        } else if af.as_fuji().is_some() {
            Self::FujiXProc5
        } else if af.as_ref_dual_pixel().is_some() {
            Self::RefDualPixel
        } else {
            Self::RefCompactCdaf
        }
    }

    #[inline]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::RicohGr => "ricoh_gr",
            Self::PanasonicVenus => "panasonic_venus",
            Self::FujiXProc5 => "fuji_xproc5",
            Self::RefDualPixel => "ref_dual_pixel",
            Self::RefCompactCdaf => "ref_compact_cdaf",
        }
    }
}

/// Compact string tag for [`StockProvenance`] in terminal and Markdown tables.
#[inline]
pub const fn stock_provenance_slug(p: StockProvenance) -> &'static str {
    match p {
        StockProvenance::FirmwareVerified => "firmware_verified",
        StockProvenance::FirmwarePlusSpec => "firmware_plus_spec",
        StockProvenance::ReferenceLiterature => "reference_literature",
    }
}

/// Resolves the `'static` [`CameraProfile`] backing [`StockCameraAf`] for a
/// built-in (standard or verified) or custom `.toml` profile.
pub fn static_stock_profile_for(profile: &CameraProfile, verified: bool) -> &'static CameraProfile {
    let id = profile.id.as_str();
    let found = if verified {
        profiles::verified::verified_profile_by_id(id).or_else(|| profiles::profile_by_id(id))
    } else {
        profiles::profile_by_id(id)
    };
    found.unwrap_or_else(|| {
        if profile.phase_detect().is_present() {
            &profiles::REF_FF_DUALPIXEL
        } else {
            &profiles::REF_COMPACT_CDAF
        }
    })
}

/// Returns the [`StockAfFamily`] and [`StockAfDescriptor`] instantiated for `profile`.
pub fn stock_descriptor_for_profile(
    profile: &CameraProfile,
    verified: bool,
) -> (StockAfFamily, &'static StockAfDescriptor) {
    let static_p = static_stock_profile_for(profile, verified);
    let af = StockCameraAf::for_profile(static_p);
    (StockAfFamily::of(&af), af.descriptor())
}

/// Builds a [`StockCameraAf`] bound to `ctx.profile` (preserving verified
/// `'static` profile identity and exact custom `.toml` plant bounds).
pub fn build_stock_camera_af(
    ctx: &TrackingEpisodeCtx,
    verified: bool,
    cfg: StockAfConfig,
) -> StockCameraAf {
    let static_p = static_stock_profile_for(&ctx.profile, verified);
    let mut af = StockCameraAf::with_config(static_p, cfg);
    // Sync bounds, linear um/pulse, snap distance, and shutter lag to the exact
    // episode `ctx.profile` (including external `.toml` overrides).
    af.reset(&ctx.to_controller_context());
    af
}

/// Observable per-episode capability-gating audit counters for `stock_repro`
/// (proving zero eye boxes on `!has_eye_af`, zero PDAF on 0%-PDAF bodies, zero
/// obstacle mask, and zero axial IBIS actuation).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StockObsAudit {
    pub steps: u32,
    pub face_detections_fed: u32,
    pub eye_detections_fed: u32,
    pub body_detections_fed: u32,
    pub pdaf_zones_fed: u32,
    pub pdaf_active_steps: u32,
    pub luma_grids_fed: u32,
    pub fv_mid_fed: u32,
    pub patch_tracks_fed: u32,
    pub area_23_fed: u32,
    pub nonzero_axial_steps: u32,
    pub obstacle_mask_steps: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TapBinding {
    Auto,
    Human,
    Patch,
}

#[derive(Debug, Clone, Copy)]
struct CausalTracklet {
    id: u16,
    roi: StockRoi,
    mean_ycbcr: [f32; 3],
    last_seen_ms: f64,
}

/// Simple causal `8x8` YCbCr template tracker for inanimate `patch_track` inputs
/// (zero obstacle mask, zero corner/PSR tap guard, zero ground truth).
#[derive(Debug, Clone)]
struct CausalPatchTracker {
    initialized: bool,
    roi: StockRoi,
    template: [[i16; 3]; 64],
}

impl CausalPatchTracker {
    fn new() -> Self {
        Self {
            initialized: false,
            roi: StockRoi::from_center_size(0.5, 0.5, 0.12, 0.13),
            template: [[0; 3]; 64],
        }
    }

    fn reset(&mut self) {
        self.initialized = false;
    }

    fn sample_patch(rgb: &[u8; LV_RGB_BYTES], roi: StockRoi) -> [[i16; 3]; 64] {
        let mut out = [[0i16; 3]; 64];
        let w = f64::from(roi.width());
        let h = f64::from(roi.height());
        let x0 = f64::from(roi.x0);
        let y0 = f64::from(roi.y0);
        for r in 0..8usize {
            let ny = (y0 + (r as f64 + 0.5) * 0.125 * h).clamp(0.0, 0.9999);
            let py = ((ny * LV_HEIGHT as f64) as usize).min(LV_HEIGHT - 1);
            for c in 0..8usize {
                let nx = (x0 + (c as f64 + 0.5) * 0.125 * w).clamp(0.0, 0.9999);
                let px = ((nx * LV_WIDTH as f64) as usize).min(LV_WIDTH - 1);
                let off = (py * LV_WIDTH + px) * 3;
                out[r * 8 + c] = rgb_to_ycbcr_i16(rgb[off], rgb[off + 1], rgb[off + 2]);
            }
        }
        out
    }

    fn seed(&mut self, rgb: &[u8; LV_RGB_BYTES], center: [f64; 2]) -> (StockRoi, f32) {
        let roi = StockRoi::from_center_size(center[0] as f32, center[1] as f32, 0.12, 0.13);
        self.template = Self::sample_patch(rgb, roi);
        self.roi = roi;
        self.initialized = true;
        (roi, 1.0)
    }

    fn update(&mut self, rgb: &[u8; LV_RGB_BYTES], fallback_center: [f64; 2]) -> (StockRoi, f32) {
        if !self.initialized {
            return self.seed(rgb, fallback_center);
        }
        let (cx0, cy0) = self.roi.center();
        let w = self.roi.width().clamp(0.06, 0.24);
        let h = self.roi.height().clamp(0.06, 0.24);
        let mut best_cost = i32::MAX;
        let mut best_sad = i32::MAX;
        let mut best_roi = self.roi;
        for dy in -4..=4i32 {
            for dx in -4..=4i32 {
                let cx = cx0 + (dx as f32) * 0.012;
                let cy = cy0 + (dy as f32) * 0.012;
                let cand = StockRoi::from_center_size(cx, cy, w, h);
                let patch = Self::sample_patch(rgb, cand);
                let mut sad = 0i32;
                for (p, t) in patch.iter().zip(self.template.iter()) {
                    sad += i32::from((p[0] - t[0]).abs())
                        + i32::from((p[1] - t[1]).abs())
                        + i32::from((p[2] - t[2]).abs());
                }
                // Small displacement penalty breaks flat-noise ties toward staying put.
                let cost = sad + (dx * dx + dy * dy) * 8;
                if cost < best_cost {
                    best_cost = cost;
                    best_sad = sad;
                    best_roi = cand;
                }
            }
        }
        let mean_diff = (best_sad as f32) / 64.0;
        let sim = (1.0 - mean_diff / 96.0).clamp(0.0, 1.0);
        if sim >= 0.55 {
            self.roi = best_roi;
            if sim >= 0.72 {
                let cur = Self::sample_patch(rgb, best_roi);
                for (slot, c) in self.template.iter_mut().zip(cur.iter()) {
                    slot[0] = (slot[0] * 7 + c[0]) >> 3;
                    slot[1] = (slot[1] * 7 + c[1]) >> 3;
                    slot[2] = (slot[2] * 7 + c[2]) >> 3;
                }
            }
        }
        (best_roi, sim)
    }
}

#[inline]
fn rgb_to_luma_u8(r: u8, g: u8, b: u8) -> u8 {
    ((77 * u32::from(r) + 150 * u32::from(g) + 29 * u32::from(b) + 128) >> 8) as u8
}

#[inline]
fn rgb_to_ycbcr_i16(r: u8, g: u8, b: u8) -> [i16; 3] {
    let ri = i32::from(r);
    let gi = i32::from(g);
    let bi = i32::from(b);
    let y = (77 * ri + 150 * gi + 29 * bi + 128) >> 8;
    let cb = ((-43 * ri - 85 * gi + 128 * bi + 128) >> 8) + 128;
    let cr = ((128 * ri - 107 * gi - 21 * bi + 128) >> 8) + 128;
    [y as i16, cb as i16, cr as i16]
}

fn mean_roi_ycbcr(rgb: &[u8; LV_RGB_BYTES], roi: StockRoi) -> [f32; 3] {
    let mut sum = [0i32; 3];
    let w = f64::from(roi.width());
    let h = f64::from(roi.height());
    for r in 0..4usize {
        let ny = (f64::from(roi.y0) + (r as f64 + 0.5) * 0.25 * h).clamp(0.0, 0.9999);
        let py = ((ny * LV_HEIGHT as f64) as usize).min(LV_HEIGHT - 1);
        for c in 0..4usize {
            let nx = (f64::from(roi.x0) + (c as f64 + 0.5) * 0.25 * w).clamp(0.0, 0.9999);
            let px = ((nx * LV_WIDTH as f64) as usize).min(LV_WIDTH - 1);
            let off = (py * LV_WIDTH + px) * 3;
            let ycc = rgb_to_ycbcr_i16(rgb[off], rgb[off + 1], rgb[off + 2]);
            sum[0] += i32::from(ycc[0]);
            sum[1] += i32::from(ycc[1]);
            sum[2] += i32::from(ycc[2]);
        }
    }
    [
        sum[0] as f32 / 16.0,
        sum[1] as f32 / 16.0,
        sum[2] as f32 / 16.0,
    ]
}

#[inline]
fn color_similarity(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = 0.5 * (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs();
    (1.0 - d / 120.0).clamp(0.0, 1.0)
}

#[inline]
fn rect_to_stock_roi(r: RectQ16) -> StockRoi {
    let b = r.to_norm_f64();
    StockRoi::new(b[0] as f32, b[1] as f32, b[2] as f32, b[3] as f32).clamp_unit()
}

#[inline]
fn roi_contains_padded(roi: StockRoi, tx: f32, ty: f32, pad: f32) -> bool {
    tx >= roi.x0 - pad && tx <= roi.x1 + pad && ty >= roi.y0 - pad && ty <= roi.y1 + pad
}

/// Computes causal 23-area tile gradient energy on Panasonic's `12x12` grid
/// directly from the live-view RGB8 buffer (zero ground truth).
fn compute_panasonic_area_fv_23(rgb: &[u8; LV_RGB_BYTES]) -> [f64; 23] {
    let mut out = [0.0_f64; 23];
    for (i, &(r, c)) in PANASONIC_AREA_23_ORIGINS.iter().enumerate() {
        let x0 = (usize::from(c) * LV_WIDTH) / 12;
        let x1 = ((usize::from(c) + 2) * LV_WIDTH / 12).min(LV_WIDTH - 1);
        let y0 = (usize::from(r) * LV_HEIGHT) / 12;
        let y1 = ((usize::from(r) + 2) * LV_HEIGHT / 12).min(LV_HEIGHT - 1);
        let mut grad = 0u32;
        let mut n = 0u32;
        let mut py = y0.max(1);
        while py < y1 {
            let mut px = x0.max(1);
            while px < x1 {
                let o = (py * LV_WIDTH + px) * 3;
                let ol = o - 3;
                let ou = o - LV_WIDTH * 3;
                let yc = i32::from(rgb_to_luma_u8(rgb[o], rgb[o + 1], rgb[o + 2]));
                let yl = i32::from(rgb_to_luma_u8(rgb[ol], rgb[ol + 1], rgb[ol + 2]));
                let yu = i32::from(rgb_to_luma_u8(rgb[ou], rgb[ou + 1], rgb[ou + 2]));
                grad += ((yc - yl).abs() + (yc - yu).abs()) as u32;
                n += 1;
                px += 4;
            }
            py += 4;
        }
        out[i] = if n > 0 {
            f64::from(grad) / (f64::from(n) * 255.0)
        } else {
            0.0
        };
    }
    out
}

/// Derives causal live-view `(exposure_us, iso)` from `(ev, aperture_f, frame_dt_ms)`
/// using the standard `EV100 = log2(N^2 / t) - log2(ISO / 100)` relation.
fn causal_exposure_and_iso(ev: f64, aperture_f: f64, frame_dt_ms: f64) -> (u32, u32) {
    let t_exp_s = (frame_dt_ms * 0.82 * 1e-3).clamp(1.25e-4, 0.133);
    let exposure_us = (t_exp_s * 1e6).round().clamp(125.0, 133_000.0) as u32;
    let n = aperture_f.clamp(1.0, 32.0);
    let ev_c = if ev.is_finite() {
        ev.clamp(-6.0, 20.0)
    } else {
        8.0
    };
    let iso_f = 100.0 * (n * n) / (t_exp_s * 2.0_f64.powf(ev_c));
    let iso = iso_f.round().clamp(100.0, 25_600.0) as u32;
    (exposure_us, iso)
}

/// Builds unmasked causal [`PdafZoneSample`]s for `StockCameraAf`, replacing
/// `world`'s CDAF-`fv_hi`-scaled `contrast_l/r` with the noise-normalized 1D
/// PDAF waveform SNR recovered strictly from causal `obs.phase_cells` (so
/// defocused in-window PDAF is not artificially starved by the 38 um CDAF
/// Lorentzian roll-off). Returns `0` zones on contrast-only cameras.
fn build_causal_pdaf_zones(
    profile: &CameraProfile,
    obs: &CausalTrackingObs<'_>,
    out: &mut [PdafZoneSample; 5],
) -> usize {
    if !profile.phase_detect().is_present() || obs.unmasked_pdaf_zones.is_empty() {
        return 0;
    }
    let mut quad_snr = [0.0_f64; 4];
    let mut quad_n = [0usize; 4];
    let mut all_snr = 0.0_f64;
    let mut all_n = 0usize;
    for r in 0..ROI_SIDE {
        for c in 0..ROI_SIDE {
            let cell = &obs.phase_cells[r * ROI_SIDE + c];
            if cell.in_pdaf_region
                && cell.confidence.is_finite()
                && cell.confidence > 0.0
                && cell.sigma_um.is_finite()
                && cell.sigma_um > 0.0
            {
                let cf = cell.confidence.clamp(0.0, 0.98);
                let snr = PHASE_CONF_HALF_SNR * cf / (1.0 - cf);
                let qi = (r / (ROI_SIDE / 2)) * 2 + (c / (ROI_SIDE / 2));
                quad_snr[qi] += snr;
                quad_n[qi] += 1;
                all_snr += snr;
                all_n += 1;
            }
        }
    }
    let all_ctr = if all_n > 0 {
        (PHASE_SNR_TO_CONTRAST * (all_snr / all_n as f64)).clamp(0.2, 240.0)
    } else {
        0.0
    };
    let count = obs.unmasked_pdaf_zones.len().min(5);
    for (i, src) in obs.unmasked_pdaf_zones.iter().take(count).enumerate() {
        let mut z = *src;
        let qi = usize::from(z.zone_id);
        let pd_ctr = if qi < 4 && quad_n[qi] > 0 {
            (PHASE_SNR_TO_CONTRAST * (quad_snr[qi] / quad_n[qi] as f64)).clamp(0.2, 240.0)
        } else {
            all_ctr
        };
        if pd_ctr > 0.0 {
            z.contrast_l = pd_ctr;
            z.contrast_r = pd_ctr;
        }
        out[i] = z;
    }
    count
}

fn make_stock_config(
    ctx: &TrackingEpisodeCtx,
    fuji_afc_set: FujiAfcCustomSet,
    binding: TapBinding,
) -> StockAfConfig {
    let act = ctx.profile.actuator();
    let mode = match ctx.shooting_mode {
        ShootingMode::AfSingle => StockFocusMode::AfS,
        ShootingMode::AfContinuous => StockFocusMode::AfC,
        ShootingMode::FullPressSnap => StockFocusMode::FullPressSnap,
    };
    let (area, ricoh_face_mode, fuji_detect_mode) = match binding {
        TapBinding::Auto => (
            StockAreaMode::AutoArea,
            RicohFaceMode::On,
            FujiDetectMode::FaceEye(FujiEyeSelect::Auto),
        ),
        TapBinding::Human => (
            StockAreaMode::SinglePoint,
            RicohFaceMode::On,
            FujiDetectMode::FaceEye(FujiEyeSelect::Auto),
        ),
        TapBinding::Patch => match ctx.shooting_mode {
            ShootingMode::AfContinuous => (
                StockAreaMode::Tracking,
                RicohFaceMode::Off,
                FujiDetectMode::Off,
            ),
            ShootingMode::AfSingle | ShootingMode::FullPressSnap => (
                StockAreaMode::SinglePoint,
                RicohFaceMode::OnlyAutoArea,
                FujiDetectMode::Off,
            ),
        },
    };
    let snap_m = (ctx.profile.body.default_snap_distance_mm * 1e-3).clamp(0.5, 10.0);
    StockAfConfig {
        mode,
        area,
        macro_mode: false,
        snap_distance: StockSnapDistance::nearest(snap_m),
        ambient_temp_c: Some(ctx.ambient_temp_c),
        ricoh_face_mode,
        ricoh_touch_af: RicohTouchAf::MoveAndFocus,
        ricoh_calibrated_backlash_pls: act.backlash_steps.round().clamp(0.0, 32.0) as u8,
        // `S` (2/12 = 0.167) matches a single 23-area tile and standard touch-AF box.
        panasonic_one_area_size: PanasonicOneAreaSize::S,
        panasonic_wobble_hz: 60,
        fuji_custom_set: fuji_afc_set,
        fuji_detect_mode,
        pulse_bounds_override: Some((act.pos_min_steps, act.pos_max_steps)),
        infinity_pulse_override: Some(ctx.infinity_pulse()),
        um_per_pulse_override: Some(ctx.um_per_pulse),
        max_slew_override_sps: Some(ctx.max_legal_pps),
        ..StockAfConfig::default()
    }
}

/// Faithful per-camera causal stock autofocus controller arm (`stock_repro`).
pub struct StockReproTrackingController {
    verified_profiles: bool,
    fuji_afc_set: FujiAfcCustomSet,
    ctx: Option<TrackingEpisodeCtx>,
    af: Option<StockCameraAf>,
    family: StockAfFamily,
    descriptor: Option<&'static StockAfDescriptor>,
    binding: TapBinding,
    tap_point: Option<[f64; 2]>,
    roi: [f64; 4],
    has_active_roi: bool,
    target_identified: bool,
    last_status: Option<AfStatus>,
    terminal: Option<AfStatus>,
    awaiting_settle: bool,
    last_requested_hz: f32,
    has_stepped: bool,
    // Causal vision & tracking buffers (zero ground truth, zero obstacle mask).
    person_arena: Box<PersonHeadArena>,
    last_detect_ms: f64,
    last_vision_ms: f64,
    vision_pending: bool,
    last_person_probe_ms: f64,
    tracklets: Vec<CausalTracklet>,
    next_tracklet_id: u16,
    detections: Vec<StockDetection>,
    luma_full: Box<[u8; LUMA_FULL_CELLS]>,
    luma_grid: Box<[u8; LUMA_GRID_CELLS]>,
    luma_dims: Option<(u16, u16)>,
    patch_tracker: CausalPatchTracker,
    last_patch_track: Option<(StockRoi, f32)>,
    area_fv_23: [f64; 23],
    has_area_fv_23: bool,
    prepared_vision_cycles: u64,
    vision_billed_this_frame: bool,
    audit: StockObsAudit,
}

impl StockReproTrackingController {
    pub fn new(verified_profiles: bool, fuji_afc_set: FujiAfcCustomSet) -> Self {
        Self {
            verified_profiles,
            fuji_afc_set,
            ctx: None,
            af: None,
            family: StockAfFamily::RefCompactCdaf,
            descriptor: None,
            binding: TapBinding::Auto,
            tap_point: None,
            roi: center_default_box(),
            has_active_roi: false,
            target_identified: false,
            last_status: None,
            terminal: None,
            awaiting_settle: false,
            last_requested_hz: 60.0,
            has_stepped: false,
            person_arena: Box::new(PersonHeadArena::new()),
            last_detect_ms: -1e9,
            last_vision_ms: -1e9,
            vision_pending: true,
            last_person_probe_ms: -1e9,
            tracklets: Vec::with_capacity(MAX_TRACKLETS),
            next_tracklet_id: 1,
            detections: Vec::with_capacity(MAX_STOCK_DETECTIONS),
            luma_full: Box::new([0u8; LUMA_FULL_CELLS]),
            luma_grid: Box::new([0u8; LUMA_GRID_CELLS]),
            luma_dims: None,
            patch_tracker: CausalPatchTracker::new(),
            last_patch_track: None,
            area_fv_23: [0.0; 23],
            has_area_fv_23: false,
            prepared_vision_cycles: 0,
            vision_billed_this_frame: false,
            audit: StockObsAudit::default(),
        }
    }

    /// Borrows the active [`StockCameraAf`] after [`TrackingController::reset`].
    pub fn stock_camera_af(&self) -> Option<&StockCameraAf> {
        self.af.as_ref()
    }

    /// Returns the active [`StockAfFamily`].
    pub const fn family(&self) -> StockAfFamily {
        self.family
    }

    /// Returns the active [`StockAfDescriptor`] after [`TrackingController::reset`].
    pub const fn descriptor(&self) -> Option<&'static StockAfDescriptor> {
        self.descriptor
    }

    /// Returns the cumulative causal observation capability-gating audit for the current episode.
    pub const fn obs_audit(&self) -> StockObsAudit {
        self.audit
    }

    fn assign_tracklet_id(
        &mut self,
        roi: StockRoi,
        ycc: [f32; 3],
        now_ms: f64,
        used: &mut [bool; MAX_TRACKLETS],
    ) -> (u16, f32) {
        let (cx, cy) = roi.center();
        let mut best: Option<(usize, f32)> = None;
        for (i, tr) in self.tracklets.iter().enumerate() {
            if used[i] {
                continue;
            }
            let iou = tr.roi.iou(roi);
            let (tx, ty) = tr.roi.center();
            let dist = (cx - tx).hypot(cy - ty);
            if iou < 0.15 && dist > 0.12 {
                continue;
            }
            let csim = color_similarity(tr.mean_ycbcr, ycc);
            let score = iou * 2.0 + (0.20 - dist).max(0.0) * 3.0 + 0.25 * csim;
            if best.is_none_or(|(_, bs)| score > bs) {
                best = Some((i, score));
            }
        }
        if let Some((idx, _)) = best {
            used[idx] = true;
            let tr = &mut self.tracklets[idx];
            let sim = color_similarity(tr.mean_ycbcr, ycc);
            tr.roi = roi;
            tr.last_seen_ms = now_ms;
            return (tr.id, sim);
        }
        let id = self.next_tracklet_id;
        self.next_tracklet_id = self.next_tracklet_id.wrapping_add(1).max(1);
        let entry = CausalTracklet {
            id,
            roi,
            mean_ycbcr: ycc,
            last_seen_ms: now_ms,
        };
        if self.tracklets.len() < MAX_TRACKLETS {
            let idx = self.tracklets.len();
            self.tracklets.push(entry);
            used[idx] = true;
        } else if let Some((oldest, _)) = self
            .tracklets
            .iter()
            .enumerate()
            .filter(|(i, _)| !used[*i])
            .min_by(|a, b| a.1.last_seen_ms.total_cmp(&b.1.last_seen_ms))
        {
            self.tracklets[oldest] = entry;
            used[oldest] = true;
        }
        (id, 1.0)
    }

    fn run_causal_detector(
        &mut self,
        vobs: &CausalVisionObs<'_>,
        desc: &StockAfDescriptor,
        for_tap: bool,
    ) -> u64 {
        let Ok(frame) = FrameView::from_rgb(vobs.rgb_128x96, LV_WIDTH, LV_HEIGHT) else {
            self.detections.clear();
            return 0;
        };
        let use_person_head = desc.has_subject_dnn
            && !for_tap
            && self.detections.is_empty()
            && (vobs.t_delivery_ms - self.last_person_probe_ms >= PERSON_HEAD_PERIOD_MS);
        if use_person_head {
            self.last_person_probe_ms = vobs.t_delivery_ms;
        }
        let pw_view = if use_person_head {
            cached_person_head().map(OwnedPersonHeadWeights::as_weights)
        } else {
            None
        };
        let mut backend = ClassicalMaskBackend::new().with_eye_refinement(desc.has_eye_af);
        if let Some(ref wv) = pw_view {
            if let Ok(valid) = wv.validate() {
                backend = backend.with_person_head(
                    valid,
                    self.person_arena.as_mut(),
                    DecodeConfig::DEFAULT,
                );
            }
        }
        let mut cands = [SubjectCandidate::EMPTY; MAX_CANDIDATES];
        let res = if for_tap {
            backend.detect_candidates_for_tap(&frame, None, &mut cands)
        } else {
            backend.detect_candidates(&frame, None, &mut cands)
        };
        let Ok((count, work)) = res else {
            self.detections.clear();
            return 0;
        };

        let now_ms = vobs.t_delivery_ms;
        self.tracklets
            .retain(|t| now_ms - t.last_seen_ms <= TRACKLET_TTL_MS);
        let mut used = [false; MAX_TRACKLETS];
        self.detections.clear();

        for cand in cands.iter().take(count) {
            if !cand.bbox.is_valid() || !cand.kind.is_human_part() {
                continue;
            }
            let score = q16_to_f32(cand.score_q16);
            let roi = rect_to_stock_roi(cand.bbox);
            let part = match cand.kind {
                TargetKind::Face => StockSubjectPart::Face,
                TargetKind::Head => {
                    if desc.has_subject_dnn {
                        StockSubjectPart::Head
                    } else {
                        continue;
                    }
                }
                TargetKind::Person => {
                    if desc.has_subject_dnn {
                        StockSubjectPart::Body
                    } else {
                        continue;
                    }
                }
                TargetKind::Eye(side) => {
                    if !desc.has_eye_af {
                        continue;
                    }
                    match side {
                        EyeSide::Left => StockSubjectPart::EyeLeft,
                        EyeSide::Right => StockSubjectPart::EyeRight,
                    }
                }
                TargetKind::GenericTap => continue,
            };

            let ycc = mean_roi_ycbcr(vobs.rgb_128x96, roi);
            let (cid, csim) = self.assign_tracklet_id(roi, ycc, now_ms, &mut used);
            let mut det = StockDetection::human(cid, part, roi, score);
            det.color_similarity = csim;
            if part.is_eye() {
                det.extent_units = [
                    (roi.width() * 1_000_000.0) as u32,
                    (roi.height() * 1_000_000.0) as u32,
                ];
            }
            if self.detections.len() < MAX_STOCK_DETECTIONS {
                self.detections.push(det);
            }

            // Emit linked bilateral eye boxes strictly when `desc.has_eye_af` is true
            // (sharing the parent face's `candidate_id` for Ricoh/Panasonic/Fuji pairing).
            if desc.has_eye_af {
                for eye in [cand.left_eye, cand.right_eye].into_iter().flatten() {
                    if !eye.bbox.is_valid() || self.detections.len() >= MAX_STOCK_DETECTIONS {
                        continue;
                    }
                    let eroi = rect_to_stock_roi(eye.bbox);
                    let epart = match eye.side {
                        EyeSide::Left => StockSubjectPart::EyeLeft,
                        EyeSide::Right => StockSubjectPart::EyeRight,
                    };
                    let mut edet =
                        StockDetection::human(cid, epart, eroi, q16_to_f32(eye.score_q16));
                    edet.color_similarity = csim;
                    edet.extent_units = [
                        (eroi.width() * 1_000_000.0) as u32,
                        (eroi.height() * 1_000_000.0) as u32,
                    ];
                    self.detections.push(edet);
                }
            }

            // Emit linked body box strictly for DNN-equipped bodies (Fuji X-Proc 5, Ref DP).
            if desc.has_subject_dnn && part != StockSubjectPart::Body {
                if let Some(pb) = cand.person_box.filter(|r| r.is_valid()) {
                    if self.detections.len() < MAX_STOCK_DETECTIONS {
                        let broi = rect_to_stock_roi(pb);
                        let mut bdet =
                            StockDetection::human(cid, StockSubjectPart::Body, broi, score * 0.9);
                        bdet.color_similarity = csim;
                        self.detections.push(bdet);
                    }
                }
            }
        }
        self.last_detect_ms = now_ms;
        work.cycles_est
    }

    fn update_ricoh_luma_grid(&mut self, rgb: &[u8; LV_RGB_BYTES]) {
        for (i, slot) in self.luma_full.iter_mut().enumerate() {
            let o = i * 3;
            *slot = rgb_to_luma_u8(rgb[o], rgb[o + 1], rgb[o + 2]);
        }
        self.luma_dims = box_average_luma(
            self.luma_full.as_slice(),
            LV_WIDTH,
            LV_HEIGHT,
            2,
            2,
            self.luma_grid.as_mut_slice(),
        );
    }

    fn pick_tapped_candidate_id(&self, tap: [f64; 2]) -> Option<u16> {
        let tx = tap[0] as f32;
        let ty = tap[1] as f32;
        let mut best: Option<(u16, f32)> = None;
        for d in &self.detections {
            if !roi_contains_padded(d.roi, tx, ty, TAP_HIT_PAD) {
                continue;
            }
            let (cx, cy) = d.roi.center();
            let dist = (cx - tx).hypot(cy - ty);
            if best.is_none_or(|(_, bd)| dist < bd) {
                best = Some((d.candidate_id, dist));
            }
        }
        best.map(|(id, _)| id)
    }

    fn initial_detection_roi(&self) -> Option<[f64; 4]> {
        let mut best: Option<(&StockDetection, f32)> = None;
        for d in &self.detections {
            let tier = match d.part {
                StockSubjectPart::EyeLeft | StockSubjectPart::EyeRight => 3.0,
                StockSubjectPart::Face => 2.0,
                StockSubjectPart::Head => 1.0,
                _ => 0.0,
            };
            let rank = tier * 2.0 + d.score;
            if best.is_none_or(|(_, br)| rank > br) {
                best = Some((d, rank));
            }
        }
        best.map(|(d, _)| d.roi.to_xyxy_f64())
    }

    fn should_wait_for_settle(&self, ctx: &TrackingEpisodeCtx, cmd: &AfCommand) -> bool {
        let non_flyby = matches!(
            cmd,
            AfCommand::MoveTo { flyby: false, .. } | AfCommand::MoveVia { .. }
        );
        if !non_flyby {
            return false;
        }
        if matches!(ctx.shooting_mode, ShootingMode::AfSingle) {
            return true;
        }
        match self.family {
            // Discrete pre-slews, peak returns, wobble, and backlash-compensated probes
            // expect mechanical arrival before advancing their contrast/scan FSM.
            StockAfFamily::RicohGr
            | StockAfFamily::PanasonicVenus
            | StockAfFamily::RefCompactCdaf => true,
            // Fuji AF-C continuously updates its alpha-beta-gamma filter from `cur_z + dz_um`
            // during `PhaseJump`, so only pause for discrete `MicroWobble` steps.
            StockAfFamily::FujiXProc5 => self
                .af
                .as_ref()
                .and_then(StockCameraAf::as_fuji)
                .is_some_and(|f| f.caf_state() == FujiCafState::MicroWobble),
            StockAfFamily::RefDualPixel => false,
        }
    }
}

impl TrackingController for StockReproTrackingController {
    fn info(&self) -> TrackingArmInfo {
        TrackingArmInfo {
            id: ARM_STOCK_REPRO.to_owned(),
            display_name: "Faithful per-camera stock AF reproduction (clean-room no_std)"
                .to_owned(),
            is_oracle: false,
            backend_tag: "stock_repro_clean_room".to_owned(),
        }
    }

    fn reset(&mut self, ctx: &TrackingEpisodeCtx) {
        let init_binding = if ctx.initial_tap_xy.is_some() {
            TapBinding::Patch
        } else {
            TapBinding::Auto
        };
        let cfg = make_stock_config(ctx, self.fuji_afc_set, init_binding);
        let af = build_stock_camera_af(ctx, self.verified_profiles, cfg);
        self.family = StockAfFamily::of(&af);
        self.descriptor = Some(af.descriptor());
        self.af = Some(af);
        self.ctx = Some(*ctx);
        self.binding = init_binding;
        self.tap_point = ctx.initial_tap_xy;
        self.roi = ctx
            .initial_tap_xy
            .map_or_else(center_default_box, tap_box_around);
        self.has_active_roi = ctx.initial_tap_xy.is_some();
        self.target_identified = false;
        self.last_status = None;
        self.terminal = None;
        self.awaiting_settle = false;
        self.last_requested_hz = ctx.native_hz as f32;
        self.has_stepped = false;
        self.last_detect_ms = -1e9;
        self.last_person_probe_ms = -1e9;
        self.tracklets.clear();
        self.next_tracklet_id = 1;
        self.detections.clear();
        self.luma_dims = None;
        self.patch_tracker.reset();
        self.last_patch_track = None;
        self.area_fv_23 = [0.0; 23];
        self.has_area_fv_23 = false;
        self.prepared_vision_cycles = 0;
        self.vision_billed_this_frame = false;
        self.last_vision_ms = -1e9;
        self.vision_pending = true;
        self.audit = StockObsAudit::default();
    }

    fn run_preview(&mut self, ctx: &TrackingEpisodeCtx, _ev: f64) -> (f64, f64) {
        // Same baseline live-view metering/AF polling power model as `stock_baseline`.
        let mw = ctx.profile.compute().active_power_mw * 0.08;
        (mw * ctx.preview_lead_ms * 1e-3, 0.0)
    }

    fn prepare_roi(&mut self, vobs: &CausalVisionObs<'_>) -> CausalRoiRequest {
        let (Some(ctx), Some(desc)) = (self.ctx, self.descriptor) else {
            return CausalRoiRequest {
                roi_xyxy: vobs.prev_roi_xyxy,
                cross_zone_xy: [None; MAX_CROSS_ZONE_ANCHORS],
            };
        };
        let mut cycles = 0u64;
        self.vision_billed_this_frame = false;
        if vobs.tap_request_xy.is_some()
            || vobs.t_delivery_ms - self.last_vision_ms >= DETECT_PERIOD_MS
        {
            self.last_vision_ms = vobs.t_delivery_ms;
            self.vision_pending = true;
        }

        if let Some(tap) = vobs.tap_request_xy {
            self.tap_point = Some(tap);
            cycles = cycles.saturating_add(self.run_causal_detector(vobs, desc, true));
            let new_binding = if let Some(hit_id) = self.pick_tapped_candidate_id(tap) {
                // Touch-to-select-subject on the tap frame: bind the tapped candidate;
                // subsequent frames pass all causal detections so the camera's own
                // hysteresis/persistence governs crossover retention and swaps.
                self.detections.retain(|d| d.candidate_id == hit_id);
                TapBinding::Human
            } else {
                self.detections.clear();
                TapBinding::Patch
            };
            if new_binding != self.binding {
                self.binding = new_binding;
                let cfg = make_stock_config(&ctx, self.fuji_afc_set, new_binding);
                self.af = Some(build_stock_camera_af(&ctx, self.verified_profiles, cfg));
            }
            if new_binding == TapBinding::Patch
                && matches!(ctx.shooting_mode, ShootingMode::AfContinuous)
                && self.family != StockAfFamily::RicohGr
            {
                self.last_patch_track = Some(self.patch_tracker.seed(vobs.rgb_128x96, tap));
                cycles = cycles.saturating_add(CYC_PATCH_TRACK);
            } else {
                self.last_patch_track = None;
            }
            self.roi = if new_binding == TapBinding::Human {
                self.initial_detection_roi()
                    .unwrap_or_else(|| tap_box_around(tap))
            } else {
                tap_box_around(tap)
            };
        } else {
            match self.binding {
                TapBinding::Auto | TapBinding::Human => {
                    if vobs.t_delivery_ms - self.last_detect_ms >= DETECT_PERIOD_MS {
                        cycles = cycles.saturating_add(self.run_causal_detector(vobs, desc, false));
                    }
                    if !self.has_stepped {
                        if let Some(det_roi) = self.initial_detection_roi() {
                            self.roi = det_roi;
                        }
                    }
                }
                TapBinding::Patch => {
                    self.detections.clear();
                    if matches!(ctx.shooting_mode, ShootingMode::AfContinuous)
                        && self.family != StockAfFamily::RicohGr
                    {
                        let fb = self.tap_point.unwrap_or([0.5, 0.5]);
                        let pt = self.patch_tracker.update(vobs.rgb_128x96, fb);
                        self.last_patch_track = Some(pt);
                        if self.family == StockAfFamily::RefDualPixel && pt.1 >= 0.55 {
                            self.roi = pt.0.to_xyxy_f64();
                        }
                        cycles = cycles.saturating_add(CYC_PATCH_TRACK);
                    }
                }
            }
        }

        // Ricoh always receives a real causal downsampled 8-bit luma plane for its
        // frozen `8x8` SSD tracker (`box_average_luma` 128x96 -> 64x48).
        if self.family == StockAfFamily::RicohGr {
            self.update_ricoh_luma_grid(vobs.rgb_128x96);
            cycles = cycles.saturating_add(CYC_LUMA_GRID);
        } else {
            self.luma_dims = None;
        }

        // Panasonic 23-area tile contrast in untargeted AutoArea mode.
        if self.family == StockAfFamily::PanasonicVenus
            && self.binding == TapBinding::Auto
            && self.detections.is_empty()
        {
            self.area_fv_23 = compute_panasonic_area_fv_23(vobs.rgb_128x96);
            self.has_area_fv_23 = true;
            cycles = cycles.saturating_add(CYC_AREA_23);
        } else {
            self.has_area_fv_23 = false;
        }

        self.prepared_vision_cycles = cycles;
        CausalRoiRequest {
            roi_xyxy: clamp_box(self.roi),
            cross_zone_xy: [None; MAX_CROSS_ZONE_ANCHORS],
        }
    }

    fn requested_substep_hz(&self) -> Option<f64> {
        let ctx = self.ctx?;
        if self.terminal.is_some() || self.awaiting_settle {
            return None;
        }
        // Only Ricoh's 200/400 Hz fly-by CAF steps by fixed `v_scan / caf_hz`
        // strides faster than the 60 Hz live-view tick; Panasonic already runs
        // at native 240 Hz.
        if self.family == StockAfFamily::RicohGr
            && f64::from(self.last_requested_hz) > ctx.native_hz * 1.25
        {
            Some(f64::from(self.last_requested_hz))
        } else {
            None
        }
    }

    fn step(&mut self, obs: &CausalTrackingObs<'_>) -> TrackingAction {
        let Some(ctx) = self.ctx else {
            return idle_action(obs.roi_xyxy);
        };
        let vis_cyc = if self.vision_billed_this_frame {
            0
        } else {
            self.vision_billed_this_frame = true;
            self.prepared_vision_cycles
        };
        let total_cpu_ms = ctx.cycles_to_ms(vis_cyc.saturating_add(CYC_STOCK_REPRO_STEP));
        let vision_id_cpu_ms = if vis_cyc > 0 {
            ctx.cycles_to_ms(vis_cyc).min(total_cpu_ms)
        } else {
            total_cpu_ms * 0.5
        };

        if let Some(st) = self.terminal {
            return TrackingAction {
                command: AfCommand::Capture { frames: 1 },
                axial_shift_target_um: 0.0,
                reported_roi: self.roi,
                has_active_roi: self.has_active_roi,
                target_identified: self.target_identified,
                vision_id_cpu_ms,
                total_cpu_ms,
                reported_status: Some(st),
                tap_regime: TapRegime::None,
            };
        }

        if self.awaiting_settle && obs.lens_moving && obs.tap_request_xy.is_none() {
            return TrackingAction {
                command: AfCommand::Capture { frames: 1 },
                axial_shift_target_um: 0.0,
                reported_roi: self.roi,
                has_active_roi: self.has_active_roi,
                target_identified: self.target_identified,
                vision_id_cpu_ms,
                total_cpu_ms,
                reported_status: self.last_status,
                tap_regime: TapRegime::None,
            };
        }
        self.awaiting_settle = false;

        let mut pdaf_buf = [PdafZoneSample {
            zone_id: 0,
            in_pdaf_region: false,
            phase_defocus_um: 0.0,
            confidence: 0.0,
            contrast_l: 0.0,
            contrast_r: 0.0,
            sigma_um: 0.0,
            pkr: 1.0,
            hv_ratio: 0.0,
            clipped_fraction: 0.0,
            roi_weight: 0.0,
        }; 5];
        let pdaf_n = build_causal_pdaf_zones(&ctx.profile, obs, &mut pdaf_buf);
        let pdaf_slice = &pdaf_buf[..pdaf_n];

        // Attach causal measured PDAF defocus to detections overlapping the sampled ROI.
        let sampled_roi = StockRoi::new(
            obs.roi_xyxy[0] as f32,
            obs.roi_xyxy[1] as f32,
            obs.roi_xyxy[2] as f32,
            obs.roi_xyxy[3] as f32,
        );
        let roi_pd_def = pdaf_slice
            .last()
            .filter(|z| z.in_pdaf_region && z.phase_defocus_um.is_finite())
            .map(|z| z.phase_defocus_um as f32);
        for d in &mut self.detections {
            d.measured_defocus_um = if d.roi.iou(sampled_roi) >= 0.25 {
                roi_pd_def
            } else {
                None
            };
        }

        let (exposure_us, iso) = causal_exposure_and_iso(obs.ev, obs.aperture_f, obs.frame_dt_ms);
        let readout_hz = if obs.frame_dt_ms.is_finite() && obs.frame_dt_ms > 0.05 {
            Some((1_000.0 / obs.frame_dt_ms).clamp(1.0, 1_000.0))
        } else {
            Some(ctx.native_hz)
        };
        let luma_grid = self.luma_dims.map(|(width, height)| StockLumaGrid {
            cells: &self.luma_grid[..usize::from(width) * usize::from(height)],
            width,
            height,
        });
        let area_fv_23 = self.has_area_fv_23.then_some(&self.area_fv_23);
        let roi_norm = [
            0.5 * (obs.roi_xyxy[0] + obs.roi_xyxy[2]),
            0.5 * (obs.roi_xyxy[1] + obs.roi_xyxy[3]),
        ];
        let fv_mid = Some(obs.unmasked_fv_mid);
        let fv_vertical = obs.unmasked_cdaf.detail.map(|d| d.fv_hi_v);
        let tap_xy = obs.tap_request_xy.map(|p| [p[0] as f32, p[1] as f32]);

        // Record capability-gating audit before stepping.
        self.audit.steps = self.audit.steps.saturating_add(1);
        for d in &self.detections {
            if d.part.is_eye() {
                self.audit.eye_detections_fed = self.audit.eye_detections_fed.saturating_add(1);
            } else if d.part == StockSubjectPart::Face {
                self.audit.face_detections_fed = self.audit.face_detections_fed.saturating_add(1);
            } else if matches!(d.part, StockSubjectPart::Body | StockSubjectPart::Head) {
                self.audit.body_detections_fed = self.audit.body_detections_fed.saturating_add(1);
            }
        }
        self.audit.pdaf_zones_fed = self.audit.pdaf_zones_fed.saturating_add(pdaf_n as u32);
        if luma_grid.is_some() {
            self.audit.luma_grids_fed = self.audit.luma_grids_fed.saturating_add(1);
        }
        if fv_mid.is_some() {
            self.audit.fv_mid_fed = self.audit.fv_mid_fed.saturating_add(1);
        }
        if self.last_patch_track.is_some() {
            self.audit.patch_tracks_fed = self.audit.patch_tracks_fed.saturating_add(1);
        }
        if area_fv_23.is_some() {
            self.audit.area_23_fed = self.audit.area_23_fed.saturating_add(1);
        }

        let fobs = StockFrameObs {
            timestamp_ms: obs.t_delivery_ms,
            frame_dt_ms: obs.frame_dt_ms,
            commanded_pulse: obs.commanded_pulse,
            motor_dir: obs.motor_dir,
            lens_moving: obs.lens_moving,
            roi_norm,
            pdaf_zones: pdaf_slice,
            cdaf: obs.unmasked_cdaf,
            fv_mid,
            fv_vertical,
            area_fv_23,
            ev: obs.ev,
            iso,
            exposure_us,
            aperture_f: obs.aperture_f,
            gyro_rad_s: obs.gyro_rad_s,
            readout_hz,
            ambient_temp_c: Some(ctx.ambient_temp_c),
            tap_xy,
            detections: &self.detections,
            luma_grid,
            patch_track: self.last_patch_track,
            assist_active: false,
            // `runner.rs` samples `observe_roi_optics` instantaneously at the current
            // `plant.z_actual_um()` matching `commanded_pulse` (zero mid-exposure lag).
            exposure_mid_delay_ms: None,
            vision_updated: core::mem::take(&mut self.vision_pending) || tap_xy.is_some(),
        };

        let Some(af) = self.af.as_mut() else {
            return idle_action(obs.roi_xyxy);
        };
        let out = af.step_frame(&fobs);
        self.has_stepped = true;

        if out.pdaf_active {
            self.audit.pdaf_active_steps = self.audit.pdaf_active_steps.saturating_add(1);
        }
        if out.axial_shift_um != 0.0 {
            self.audit.nonzero_axial_steps = self.audit.nonzero_axial_steps.saturating_add(1);
        }
        if out.obstacle_mask_applied {
            self.audit.obstacle_mask_steps = self.audit.obstacle_mask_steps.saturating_add(1);
        }

        // Preset `FullPressSnap` bypasses AF and drives straight to the snap distance
        // without emitting a green AF-lock confirmation beep; match all other arms'
        // `SnapFallback` indicator while forwarding `out.command` completely unmasked.
        let reported_status =
            if matches!(ctx.shooting_mode, ShootingMode::FullPressSnap) && out.status.is_some() {
                Some(AfStatus::SnapFallback)
            } else {
                out.status
            };

        if !matches!(ctx.shooting_mode, ShootingMode::AfContinuous) {
            if let AfCommand::Finish(s) | AfCommand::MoveAndFinish { status: s, .. } = out.command {
                self.terminal = reported_status.or(Some(s));
            }
        }

        self.awaiting_settle = self.should_wait_for_settle(&ctx, &out.command);
        self.last_requested_hz = out.requested_readout_hz;
        self.roi = out.active_roi.to_xyxy_f64();
        self.has_active_roi = out.has_active_roi;
        self.target_identified = out.has_active_roi
            && (out.selected_part.is_some()
                || self.binding != TapBinding::Auto
                || self.family == StockAfFamily::PanasonicVenus);
        self.last_status = reported_status;

        TrackingAction {
            command: out.command,
            axial_shift_target_um: out.axial_shift_um,
            reported_roi: self.roi,
            has_active_roi: self.has_active_roi,
            target_identified: self.target_identified,
            vision_id_cpu_ms,
            total_cpu_ms,
            reported_status,
            tap_regime: TapRegime::None,
        }
    }
}
