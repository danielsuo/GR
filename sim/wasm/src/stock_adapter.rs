//! Strictly causal Autofocus Lab adapter wrapping [`gr_af_core::stock_repro::StockCameraAf`].
//!
//! Never imports or reads `SceneFrame` ground truth, never applies foreground obstacle masks, and
//! never commands axial sensor-shift actuation. Feeds each camera's clean-room stock reproduction
//! capability-accurate causal observations (face/eye/body detections gated by
//! [`StockAfDescriptor`], `box_average_luma` grid for Ricoh's frozen `8×8` SSD tracker, YCbCr
//! template patch tracking for non-Ricoh inanimate taps, Panasonic 23-area contrast tiles,
//! unmasked in-coverage phase, and 3-band contrast with `exposure_mid_delay_ms: None` matching
//! instantaneous end-of-tick `observe_roi` readouts).

use crate::plant::{LensPlant, RoiOpticalObs};
use crate::scene::{LV_HEIGHT, LV_RGB_BYTES, LV_WIDTH};
use crate::system::ShootingMode;
use gr_af_core::profiles;
use gr_af_core::stock_repro::{
    box_average_luma, FujiAfcCustomSet, FujiCafState, FujiDetectMode, FujiEyeSelect,
    FujiZoneSwitch, PanasonicOneAreaSize, RicohFaceMode, RicohTouchAf, StockAfConfig,
    StockAfDescriptor, StockAreaMode, StockCameraAf, StockDetection, StockFocusMode, StockFrameObs,
    StockLumaGrid, StockProvenance, StockRoi, StockSnapDistance, StockStepOutput, StockSubjectPart,
    PANASONIC_AREA_23_ORIGINS,
};
use gr_af_core::{
    AfCommand, AfController, CameraProfile, ControllerContext, MotorDir, OperatingMode,
    PhaseDetectSpec,
};
use gr_af_vision::tracker::{
    q16_to_norm_f64, ClassicalMaskBackend, EyeSide, FrameView, MaskTrackBackend, RectQ16,
    SubjectCandidate, TargetKind, MAX_CANDIDATES,
};

const MAX_STOCK_DETECTIONS: usize = 24;
const MAX_TRACKLETS: usize = 12;
const TRACKLET_TTL_MS: f64 = 1_600.0;
const TAP_HIT_PAD: f32 = 0.025;
const LUMA_FULL_LEN: usize = LV_WIDTH * LV_HEIGHT;
const LUMA_GRID_LEN: usize = (LV_WIDTH / 2) * (LV_HEIGHT / 2);
const DEFAULT_AMBIENT_TEMP_C: f64 = 22.0;

/// Discriminated stock autofocus family matching [`StockCameraAf`]'s active inner engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StockFamily {
    Ricoh,
    Panasonic,
    Fuji,
    RefDualPixel,
    RefCompact,
}

impl StockFamily {
    pub const fn of(af: &StockCameraAf) -> Self {
        if af.as_ricoh().is_some() {
            Self::Ricoh
        } else if af.as_panasonic().is_some() {
            Self::Panasonic
        } else if af.as_fuji().is_some() {
            Self::Fuji
        } else if af.as_ref_dual_pixel().is_some() {
            Self::RefDualPixel
        } else {
            Self::RefCompact
        }
    }

    fn detector_period_ms(self, ev: f64) -> f64 {
        match self {
            Self::Ricoh | Self::Panasonic => 1_000.0 / 30.0,
            Self::Fuji => {
                if ev <= 1.0 {
                    50.0
                } else {
                    1_000.0 / 30.0
                }
            }
            Self::RefDualPixel => 1_000.0 / 60.0,
            Self::RefCompact => 1_000.0 / 15.0,
        }
    }
}

/// Resolves the `'static` verified [`CameraProfile`] backing [`StockCameraAf`].
pub fn static_verified_profile(profile: &CameraProfile) -> &'static CameraProfile {
    if let Some(p) = profiles::verified::verified_profile_by_id(profile.id.as_str()) {
        return p;
    }
    match profile.body.phase_detect {
        PhaseDetectSpec::None => &profiles::verified::REF_COMPACT_CDAF,
        _ => &profiles::verified::REF_FF_DUALPIXEL,
    }
}

/// Returns the canonical [`StockAfDescriptor`] for a camera profile.
pub fn stock_descriptor_for(profile: &CameraProfile) -> &'static StockAfDescriptor {
    StockCameraAf::for_profile(static_verified_profile(profile)).descriptor()
}

/// Returns `true` when `profile` maps to Fujifilm's `X-Processor 5` stock AF (supports Sets 1–5).
pub fn is_fuji_stock_profile(profile: &CameraProfile) -> bool {
    StockCameraAf::for_profile(static_verified_profile(profile))
        .as_fuji()
        .is_some()
}

/// Maps a 1-based UI/WASM integer (`1..=5`) into the factory [`FujiAfcCustomSet`].
pub const fn fuji_afc_set_from_u8(v: u8) -> FujiAfcCustomSet {
    match v {
        2 => FujiAfcCustomSet::Set2,
        3 => FujiAfcCustomSet::Set3,
        4 => FujiAfcCustomSet::Set4,
        5 => FujiAfcCustomSet::Set5,
        _ => FujiAfcCustomSet::Set1,
    }
}

/// Plain-English factory title for Fujifilm continuous-focus Custom Sets 1–5 (`0`-based index).
pub const fn fuji_afc_set_name(idx: usize) -> &'static str {
    match idx {
        0 => "Set 1 · Multi-Purpose",
        1 => "Set 2 · Ignore Obstacles",
        2 => "Set 3 · Accelerating / Slowing",
        3 => "Set 4 · Suddenly Appearing",
        _ => "Set 5 · Erratic & Accelerating",
    }
}

/// Plain-English label for [`FujiZoneSwitch`].
pub const fn fuji_zone_switch_label(z: FujiZoneSwitch) -> &'static str {
    match z {
        FujiZoneSwitch::Auto => "Auto",
        FujiZoneSwitch::Center => "Center",
        FujiZoneSwitch::Front => "Front",
    }
}

/// Canonical wire key for [`StockProvenance`].
pub const fn stock_provenance_key(p: StockProvenance) -> &'static str {
    match p {
        StockProvenance::FirmwareVerified => "firmware_verified",
        StockProvenance::FirmwarePlusSpec => "firmware_plus_spec",
        StockProvenance::ReferenceLiterature => "reference_literature",
    }
}

/// Plain-English UI badge label for [`StockProvenance`].
pub const fn stock_provenance_label(p: StockProvenance) -> &'static str {
    match p {
        StockProvenance::FirmwareVerified => "Firmware-verified",
        StockProvenance::FirmwarePlusSpec => "Firmware + spec",
        StockProvenance::ReferenceLiterature => "Published reference",
    }
}

/// Concise plain-English provenance qualifier (notes bounded XF 23/2 kinematics on X-T30 III).
pub fn stock_provenance_note(profile_id: &str, p: StockProvenance) -> &'static str {
    match profile_id {
        "fuji_xt30iii" => {
            "Verified body tables + published specs; bounded XF 23/2 lens motor kinematics"
        }
        "fuji_xt30iii_xc15_45" => {
            "Verified XC 15-45 lens tables & body structure + published specs"
        }
        "fuji_x100vi" => "Verified derated 23.66 mm lens kinematics & tables + published specs",
        _ => match p {
            StockProvenance::FirmwareVerified => {
                "State machine, timing, and numeric tables from verified firmware parameters"
            }
            StockProvenance::FirmwarePlusSpec => {
                "Verified motor tables and state structure paired with published specs"
            }
            StockProvenance::ReferenceLiterature => {
                "Vendor-neutral model from published specs, patents, and autofocus literature"
            }
        },
    }
}

/// Concise factual `(pill_label, compact_label)` pair for viewfinder pills, derived from
/// [`StockAfDescriptor::profile_id`].
pub fn stock_pill_labels(profile_id: &str) -> (&'static str, &'static str) {
    match profile_id {
        "ricoh_gr4" => ("GR IV Stock", "GR IV Stock"),
        "ricoh_gr3" => ("GR III Stock", "GR III Stock"),
        "ricoh_gr3x" => ("GR IIIx Stock", "GR IIIx Stock"),
        "panasonic_gm1_12_32" | "panasonic_gm1_12_32_tele" => ("GM1 Stock", "GM1 Stock"),
        "panasonic_gm5_12_32" | "panasonic_gm5_12_32_tele" => ("GM5 Stock", "GM5 Stock"),
        "fuji_x100vi" => ("X100VI Stock", "X100VI Stock"),
        "fuji_xt30iii" | "fuji_xt30iii_xc15_45" => ("X-T30 III Stock", "X-T30 Stock"),
        "ref_ff_dualpixel" => ("Ref Dual-Pixel", "Ref Dual-Px"),
        "ref_compact_cdaf" => ("Ref Compact Contrast", "Ref Contrast"),
        _ => ("Camera Stock", "Stock"),
    }
}

/// Observable per-episode capability-gating audit counters (strictly for verification/tests).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StockObsAudit {
    pub steps: u32,
    pub face_detections_fed: u32,
    pub eye_detections_fed: u32,
    pub body_detections_fed: u32,
    pub pdaf_zones_fed: u32,
    pub luma_grids_fed: u32,
    pub patch_tracks_fed: u32,
    pub area_23_fed: u32,
    pub fv_mid_fed: u32,
    pub max_sub_n: u8,
    pub max_requested_hz: u16,
    pub saw_pdaf_active: bool,
    pub saw_wobble: bool,
    pub saw_tracker_lost: bool,
    pub saw_waiting_switch: bool,
    pub saw_eye_selected: bool,
    pub saw_face_selected: bool,
    pub saw_obstacle_mask: bool,
    pub saw_axial_shift: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StockTapBinding {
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

/// Strictly causal vision-preparation input for one 60 Hz display frame.
pub struct StockVisionInput<'a> {
    pub profile: &'a CameraProfile,
    pub aperture_f: f64,
    pub shooting_mode: ShootingMode,
    pub now_ms: f64,
    pub ev: f64,
    pub user_tap: Option<[f64; 2]>,
    pub tap_changed: bool,
    pub lv_rgb: &'a [u8; LV_RGB_BYTES],
}

/// Strictly causal optical sub-tick input delivered to [`StockReproRunner::step_subtick`].
pub struct StockSubtickInput<'a> {
    pub timestamp_ms: f64,
    pub frame_dt_ms: f64,
    pub commanded_pulse: i32,
    pub motor_dir: MotorDir,
    pub lens_moving: bool,
    pub sampled_roi: [f64; 4],
    pub roi_obs: &'a RoiOpticalObs,
    pub ev: f64,
    pub aperture_f: f64,
    pub gyro_rad_s: [f64; 2],
    pub sub_n: usize,
}

/// Result of preparing causal 60 Hz vision before the optical sub-tick loop.
pub struct StockVisionPrep {
    pub seed_roi: Option<[f64; 4]>,
    pub cpu_us_at_800mhz: f64,
}

/// Stateful per-instance wrapper around [`StockCameraAf`] and its strictly causal vision feeders.
pub struct StockReproRunner {
    af: StockCameraAf,
    family: StockFamily,
    mode: ShootingMode,
    binding: StockTapBinding,
    fuji_afc_set: FujiAfcCustomSet,
    has_stepped: bool,
    awaiting_settle: bool,
    vision_pending: bool,
    last_requested_hz: f32,
    last_detect_ms: f64,
    pending_tap: Option<[f32; 2]>,
    tap_filter_cid: Option<u16>,
    tracklets: Vec<CausalTracklet>,
    next_tracklet_id: u16,
    detections: Vec<StockDetection>,
    patch_tracker: CausalPatchTracker,
    last_patch_track: Option<(StockRoi, f32)>,
    luma_full: Box<[u8; LUMA_FULL_LEN]>,
    luma_grid: Box<[u8; LUMA_GRID_LEN]>,
    luma_dims: Option<(u16, u16)>,
    area_fv_23: [f64; 23],
    has_area_fv_23: bool,
    pub last_has_active_roi: bool,
    pub last_tracker_lost: bool,
    pub last_selected_part: Option<StockSubjectPart>,
    pub last_det_conf: f32,
    pub last_det_id: u16,
    pub last_person_box: Option<[f64; 4]>,
    pub has_live_detection: bool,
    pub audit: StockObsAudit,
}

impl StockReproRunner {
    pub fn new(profile: &CameraProfile, aperture_f: f64, fuji_afc_set: FujiAfcCustomSet) -> Self {
        let mode = ShootingMode::SingleShot;
        let binding = StockTapBinding::Auto;
        let af = build_stock_af(profile, aperture_f, mode, binding, fuji_afc_set);
        let family = StockFamily::of(&af);
        Self {
            af,
            family,
            mode,
            binding,
            fuji_afc_set,
            has_stepped: false,
            awaiting_settle: false,
            vision_pending: true,
            last_requested_hz: 60.0,
            last_detect_ms: f64::NEG_INFINITY,
            pending_tap: None,
            tap_filter_cid: None,
            tracklets: Vec::with_capacity(MAX_TRACKLETS),
            next_tracklet_id: 1,
            detections: Vec::with_capacity(MAX_STOCK_DETECTIONS),
            patch_tracker: CausalPatchTracker::new(),
            last_patch_track: None,
            luma_full: Box::new([0u8; LUMA_FULL_LEN]),
            luma_grid: Box::new([0u8; LUMA_GRID_LEN]),
            luma_dims: None,
            area_fv_23: [0.0; 23],
            has_area_fv_23: false,
            last_has_active_roi: true,
            last_tracker_lost: false,
            last_selected_part: None,
            last_det_conf: 0.0,
            last_det_id: 0,
            last_person_box: None,
            has_live_detection: false,
            audit: StockObsAudit::default(),
        }
    }

    pub const fn descriptor(&self) -> &'static StockAfDescriptor {
        self.af.descriptor()
    }

    pub const fn family(&self) -> StockFamily {
        self.family
    }

    pub const fn binding(&self) -> StockTapBinding {
        self.binding
    }

    pub const fn controller(&self) -> &StockCameraAf {
        &self.af
    }

    pub const fn last_requested_hz(&self) -> f32 {
        self.last_requested_hz
    }

    pub fn should_skip_while_slewing(&self) -> bool {
        self.awaiting_settle && self.pending_tap.is_none()
    }

    /// Re-arms the stock controller for a fresh half-press or refocus without clearing the user's
    /// active tap binding (a subsequent `tap_changed` will re-classify if the user tapped).
    pub fn restart(&mut self, profile: &CameraProfile, aperture_f: f64) {
        self.af = build_stock_af(
            profile,
            aperture_f,
            self.mode,
            self.binding,
            self.fuji_afc_set,
        );
        self.family = StockFamily::of(&self.af);
        self.has_stepped = false;
        self.awaiting_settle = false;
        self.vision_pending = true;
        self.last_requested_hz = 60.0;
        self.last_detect_ms = f64::NEG_INFINITY;
        self.last_tracker_lost = false;
        self.last_has_active_roi = true;
    }

    /// Computes the exposure-limited optical sub-tick count per 60 Hz display frame:
    /// - Panasonic GM1/GM5: up to `240 Hz` (`1..=4`)
    /// - Ricoh GR III/IIIx (`200 Hz`) & GR IV (`400 Hz`): up to `1..=7` when fly-by CAF requests it
    /// - Ref Dual-Pixel: up to `120 Hz` (`1..=2`)
    pub fn desired_sub_n(&self, profile: &CameraProfile, ev: f64) -> usize {
        let exp_ms_est =
            (16.6 * 2.0_f64.powf(((4.0 - ev) * 0.45).clamp(-3.0, 3.0))).clamp(1.0, 133.0);
        match self.family {
            StockFamily::Panasonic => {
                // Scan at up to 240 Hz; hold and VSYNC-locked wobble run at <= 60 Hz
                // (never 120/240 Hz on the 12-32 mm lens).
                if self.has_stepped && f64::from(self.last_requested_hz) <= 75.0 {
                    return 1;
                }
                let max_fps = profile.body.sensor.max_contrast_rate_hz.clamp(60.0, 240.0);
                let fps_est = (1_000.0 / exp_ms_est.max(1_000.0 / max_fps)).clamp(7.5, max_fps);
                (((fps_est + 1e-6) / 60.0).floor() as usize).clamp(1, 4)
            }
            StockFamily::Ricoh => {
                let req = f64::from(self.last_requested_hz);
                if req <= 75.0 {
                    return 1;
                }
                let max_fps = profile
                    .body
                    .sensor
                    .max_contrast_rate_hz
                    .clamp(60.0, 400.0)
                    .min(req);
                let fps_est = (1_000.0 / exp_ms_est.max(1_000.0 / max_fps)).clamp(7.5, max_fps);
                ((fps_est / 60.0).round() as usize).clamp(1, 7)
            }
            StockFamily::RefDualPixel => {
                let req = f64::from(self.last_requested_hz).max(120.0);
                let max_fps = profile
                    .body
                    .sensor
                    .live_view_rate_hz
                    .clamp(60.0, 120.0)
                    .min(req);
                let fps_est = (1_000.0 / exp_ms_est.max(1_000.0 / max_fps)).clamp(7.5, max_fps);
                (((fps_est + 1e-6) / 60.0).floor() as usize).clamp(1, 2)
            }
            StockFamily::Fuji | StockFamily::RefCompact => 1,
        }
    }

    /// Prepares strictly causal 60 Hz detections, luma grid, patch track, and 23-area contrast.
    pub fn prepare_vision(
        &mut self,
        vin: &StockVisionInput<'_>,
        backend: &mut ClassicalMaskBackend<'_>,
    ) -> StockVisionPrep {
        let mut cpu_us = 0.0_f64;
        self.vision_pending = true;
        let mut need_reconfig = vin.shooting_mode != self.mode;
        self.mode = vin.shooting_mode;

        let period = self.family.detector_period_ms(vin.ev);
        let due =
            !self.last_detect_ms.is_finite() || (vin.now_ms - self.last_detect_ms) >= period - 0.5;
        let want_detect = vin.tap_changed || (self.binding != StockTapBinding::Patch && due);
        if want_detect {
            let cycles = self.run_causal_detector(vin.lv_rgb, vin.now_ms, backend);
            cpu_us += (cycles as f64 / 800.0).max(120.0);
        }

        let mut seed_roi = None;
        self.tap_filter_cid = None;
        if vin.tap_changed {
            let new_binding = if let Some(tap) = vin.user_tap {
                self.pending_tap = Some([tap[0] as f32, tap[1] as f32]);
                if let Some(cid) = self.pick_tapped_candidate_id(tap) {
                    // Filter strictly on the tap frame so the camera acquires the tapped person,
                    // then let its own hysteresis/hold rules govern subsequent frames honestly.
                    self.tap_filter_cid = Some(cid);
                    self.patch_tracker.reset();
                    self.last_patch_track = None;
                    seed_roi = self.best_detection_roi(Some(cid));
                    StockTapBinding::Human
                } else {
                    if self.family != StockFamily::Ricoh && vin.shooting_mode.is_continuous_like() {
                        self.last_patch_track = Some(self.patch_tracker.seed(vin.lv_rgb, tap));
                        cpu_us += 95.0;
                    } else {
                        self.patch_tracker.reset();
                        self.last_patch_track = None;
                    }
                    let r = StockRoi::from_center_size(tap[0] as f32, tap[1] as f32, 0.12, 0.13);
                    seed_roi = Some(r.to_xyxy_f64());
                    StockTapBinding::Patch
                }
            } else {
                self.pending_tap = None;
                self.patch_tracker.reset();
                self.last_patch_track = None;
                self.luma_dims = None;
                seed_roi = self.best_detection_roi(None).or_else(|| {
                    Some(StockRoi::from_center_size(0.50, 0.42, 0.20, 0.22).to_xyxy_f64())
                });
                StockTapBinding::Auto
            };
            if new_binding != self.binding {
                self.binding = new_binding;
                need_reconfig = true;
            }
            self.awaiting_settle = false;
        }

        if need_reconfig {
            self.af = build_stock_af(
                vin.profile,
                vin.aperture_f,
                self.mode,
                self.binding,
                self.fuji_afc_set,
            );
            self.family = StockFamily::of(&self.af);
            self.awaiting_settle = false;
            self.has_stepped = false;
        }

        // Update Ricoh's 2×2 box-averaged luma grid (`64×48`) for its frozen 8×8 SSD tracker, or
        // the YCbCr template patch tracker for non-Ricoh inanimate tracking taps.
        if self.binding == StockTapBinding::Patch && vin.shooting_mode.is_continuous_like() {
            if self.family == StockFamily::Ricoh {
                self.update_ricoh_luma_grid(vin.lv_rgb);
                self.last_patch_track = None;
                cpu_us += 65.0;
            } else {
                self.luma_dims = None;
                if !vin.tap_changed {
                    let fb = vin.user_tap.unwrap_or([0.50, 0.42]);
                    self.last_patch_track = Some(self.patch_tracker.update(vin.lv_rgb, fb));
                    cpu_us += 95.0;
                }
            }
        } else {
            self.luma_dims = None;
            self.last_patch_track = None;
        }

        // Panasonic 23-area contrast tiles for AutoArea fallback when no face is present.
        if self.family == StockFamily::Panasonic && self.binding == StockTapBinding::Auto {
            self.area_fv_23 = compute_panasonic_area_fv_23(vin.lv_rgb);
            self.has_area_fv_23 = true;
            cpu_us += 25.0;
        } else {
            self.has_area_fv_23 = false;
        }

        if !self.has_stepped && seed_roi.is_none() {
            seed_roi = match self.binding {
                StockTapBinding::Patch => {
                    let c = vin.user_tap.unwrap_or([0.50, 0.42]);
                    Some(
                        StockRoi::from_center_size(c[0] as f32, c[1] as f32, 0.12, 0.13)
                            .to_xyxy_f64(),
                    )
                }
                StockTapBinding::Auto | StockTapBinding::Human => {
                    self.best_detection_roi(None).or_else(|| {
                        let c = vin.user_tap.unwrap_or([0.50, 0.42]);
                        Some(
                            StockRoi::from_center_size(c[0] as f32, c[1] as f32, 0.20, 0.22)
                                .to_xyxy_f64(),
                        )
                    })
                }
            };
        }

        StockVisionPrep {
            seed_roi,
            cpu_us_at_800mhz: cpu_us,
        }
    }

    /// Advances [`StockCameraAf`] by one causal optical sub-tick.
    pub fn step_subtick(&mut self, sin: &StockSubtickInput<'_>) -> StockStepOutput {
        self.awaiting_settle = false;
        let sampled_roi = StockRoi::new(
            sin.sampled_roi[0] as f32,
            sin.sampled_roi[1] as f32,
            sin.sampled_roi[2] as f32,
            sin.sampled_roi[3] as f32,
        );
        let pdaf_slice = sin.roi_obs.pdaf_zones.as_slice();
        let roi_pd_def = pdaf_slice
            .iter()
            .filter(|z| z.in_pdaf_region && z.confidence > 0.1 && z.phase_defocus_um.is_finite())
            .max_by(|a, b| (a.confidence * a.roi_weight).total_cmp(&(b.confidence * b.roi_weight)))
            .map(|z| z.phase_defocus_um as f32);

        let mut fed_buf = [StockDetection::human(
            0,
            StockSubjectPart::Face,
            StockRoi::new(0.0, 0.0, 0.1, 0.1),
            0.0,
        ); MAX_STOCK_DETECTIONS];
        let mut fed_n = 0usize;
        if self.binding != StockTapBinding::Patch {
            let filter_cid = self.tap_filter_cid;
            for d in &self.detections {
                if let Some(cid) = filter_cid {
                    if d.candidate_id != cid {
                        continue;
                    }
                }
                if fed_n >= MAX_STOCK_DETECTIONS {
                    break;
                }
                let mut det = *d;
                det.measured_defocus_um = if det.roi.iou(sampled_roi) >= 0.25 {
                    roi_pd_def
                } else {
                    None
                };
                fed_buf[fed_n] = det;
                fed_n += 1;
            }
        }
        let fed_dets = &fed_buf[..fed_n];

        let tap_xy = self.pending_tap.take();
        self.tap_filter_cid = None;
        let vision_updated = core::mem::take(&mut self.vision_pending) || tap_xy.is_some();
        let luma_grid = if vision_updated {
            self.luma_dims.map(|(width, height)| StockLumaGrid {
                cells: &self.luma_grid[..usize::from(width) * usize::from(height)],
                width,
                height,
            })
        } else {
            None
        };
        let area_fv_23 = self.has_area_fv_23.then_some(&self.area_fv_23);
        let readout_hz = if sin.frame_dt_ms.is_finite() && sin.frame_dt_ms > 0.05 {
            Some((1_000.0 / sin.frame_dt_ms).clamp(1.0, 1_000.0))
        } else {
            Some(60.0)
        };

        let fobs = StockFrameObs {
            timestamp_ms: sin.timestamp_ms,
            frame_dt_ms: sin.frame_dt_ms,
            commanded_pulse: sin.commanded_pulse,
            motor_dir: sin.motor_dir,
            lens_moving: sin.lens_moving,
            roi_norm: [
                0.5 * (sin.sampled_roi[0] + sin.sampled_roi[2]),
                0.5 * (sin.sampled_roi[1] + sin.sampled_roi[3]),
            ],
            pdaf_zones: pdaf_slice,
            cdaf: sin.roi_obs.cdaf,
            fv_mid: Some(sin.roi_obs.fv_mid),
            fv_vertical: sin.roi_obs.cdaf.detail.map(|d| d.fv_hi_v),
            area_fv_23,
            ev: sin.ev,
            iso: sin.roi_obs.iso,
            exposure_us: sin.roi_obs.exposure_us,
            aperture_f: sin.aperture_f,
            gyro_rad_s: sin.gyro_rad_s,
            readout_hz,
            ambient_temp_c: Some(DEFAULT_AMBIENT_TEMP_C),
            tap_xy,
            detections: fed_dets,
            luma_grid,
            patch_track: self.last_patch_track,
            assist_active: false,
            // `observe_roi` samples instantaneously at end-of-tick `effective_z_um` matching
            // `commanded_pulse` (zero mid-exposure lag); passing `None` avoids shifting
            // Panasonic's 240 Hz fly-by 3-pt equiangular peak backward by half a stride.
            exposure_mid_delay_ms: None,
            vision_updated,
        };

        let out = self.af.step_frame(&fobs);
        self.has_stepped = true;
        self.last_requested_hz = out.requested_readout_hz;
        self.last_has_active_roi = out.has_active_roi;
        self.last_tracker_lost = out.tracker_lost;
        self.last_selected_part = out.selected_part;
        self.awaiting_settle = self.should_wait_for_settle(&out.command);

        // Match selected ROI back to live causal detections strictly for X-Ray telemetry (ID/conf).
        self.has_live_detection = false;
        self.last_det_conf = 0.0;
        self.last_person_box = None;
        if let Some(part) = out.selected_part {
            let mut best_match: Option<(&StockDetection, f32)> = None;
            for d in fed_dets {
                if d.part == part {
                    let iou = d.roi.iou(out.active_roi);
                    if iou > 0.05 && best_match.is_none_or(|(_, bi)| iou > bi) {
                        best_match = Some((d, iou));
                    }
                }
            }
            if let Some((m, _)) = best_match {
                self.has_live_detection = true;
                self.last_det_conf = m.score.clamp(0.0, 1.0);
                self.last_det_id = m.candidate_id;
                if let Some(body) = fed_dets
                    .iter()
                    .find(|d| d.candidate_id == m.candidate_id && d.part == StockSubjectPart::Body)
                {
                    self.last_person_box = Some(body.roi.to_xyxy_f64());
                }
            } else if self.last_det_id == 0 {
                self.last_det_id = 1;
            }
        }

        // Update capability-gating audit counters.
        self.audit.steps = self.audit.steps.saturating_add(1);
        for d in fed_dets {
            if d.part.is_eye() {
                self.audit.eye_detections_fed = self.audit.eye_detections_fed.saturating_add(1);
            } else if d.part == StockSubjectPart::Face {
                self.audit.face_detections_fed = self.audit.face_detections_fed.saturating_add(1);
            } else if matches!(d.part, StockSubjectPart::Body | StockSubjectPart::Head) {
                self.audit.body_detections_fed = self.audit.body_detections_fed.saturating_add(1);
            }
        }
        self.audit.pdaf_zones_fed = self
            .audit
            .pdaf_zones_fed
            .saturating_add(pdaf_slice.len() as u32);
        if luma_grid.is_some() {
            self.audit.luma_grids_fed = self.audit.luma_grids_fed.saturating_add(1);
        }
        if self.last_patch_track.is_some() {
            self.audit.patch_tracks_fed = self.audit.patch_tracks_fed.saturating_add(1);
        }
        if area_fv_23.is_some() {
            self.audit.area_23_fed = self.audit.area_23_fed.saturating_add(1);
        }
        self.audit.fv_mid_fed = self.audit.fv_mid_fed.saturating_add(1);
        self.audit.max_sub_n = self.audit.max_sub_n.max(sin.sub_n.min(255) as u8);
        self.audit.max_requested_hz = self
            .audit
            .max_requested_hz
            .max(out.requested_readout_hz.round().clamp(0.0, 65_535.0) as u16);
        self.audit.saw_pdaf_active |= out.pdaf_active;
        self.audit.saw_wobble |= out.wobble_half_amp_steps > 0;
        self.audit.saw_tracker_lost |= out.tracker_lost;
        self.audit.saw_waiting_switch |= out.waiting_target_switch;
        self.audit.saw_eye_selected |= out.selected_part.is_some_and(StockSubjectPart::is_eye);
        self.audit.saw_face_selected |= out.selected_part == Some(StockSubjectPart::Face);
        self.audit.saw_obstacle_mask |= out.obstacle_mask_applied;
        self.audit.saw_axial_shift |= out.axial_shift_um != 0.0;

        out
    }

    fn should_wait_for_settle(&self, cmd: &AfCommand) -> bool {
        let non_flyby = matches!(
            cmd,
            AfCommand::MoveTo { flyby: false, .. } | AfCommand::MoveVia { .. }
        );
        if !non_flyby {
            return false;
        }
        if matches!(self.mode, ShootingMode::SingleShot) {
            return true;
        }
        match self.family {
            StockFamily::Ricoh | StockFamily::Panasonic | StockFamily::RefCompact => true,
            StockFamily::Fuji => self
                .af
                .as_fuji()
                .is_some_and(|f| f.caf_state() == FujiCafState::MicroWobble),
            StockFamily::RefDualPixel => false,
        }
    }

    fn run_causal_detector(
        &mut self,
        rgb: &[u8; LV_RGB_BYTES],
        now_ms: f64,
        backend: &mut ClassicalMaskBackend<'_>,
    ) -> u64 {
        self.detections.clear();
        self.tracklets
            .retain(|t| (now_ms - t.last_seen_ms) <= TRACKLET_TTL_MS);
        let Ok(frame) = FrameView::from_rgb(rgb, LV_WIDTH, LV_HEIGHT) else {
            self.last_detect_ms = now_ms;
            return 0;
        };
        let mut raw = [SubjectCandidate::EMPTY; MAX_CANDIDATES];
        let (n, work) = match backend.detect_candidates(&frame, None, &mut raw) {
            Ok((cnt, w)) => (cnt.min(raw.len()), w),
            Err(_) => {
                self.last_detect_ms = now_ms;
                return 0;
            }
        };
        let desc = self.af.descriptor();
        let mut used = [false; MAX_TRACKLETS];
        for cand in &raw[..n] {
            if !cand.bbox.is_valid() {
                continue;
            }
            let score = q16_to_norm_f64(cand.score_q16) as f32;
            if !score.is_finite() || score < 0.25 {
                continue;
            }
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
            let roi = rect_to_stock_roi(cand.bbox);
            let ycc = mean_roi_ycbcr(rgb, roi);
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
                    let mut edet = StockDetection::human(
                        cid,
                        epart,
                        eroi,
                        q16_to_norm_f64(eye.score_q16) as f32,
                    );
                    edet.color_similarity = csim;
                    edet.extent_units = [
                        (eroi.width() * 1_000_000.0) as u32,
                        (eroi.height() * 1_000_000.0) as u32,
                    ];
                    self.detections.push(edet);
                }
            }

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

    fn pick_tapped_candidate_id(&self, tap: [f64; 2]) -> Option<u16> {
        let tx = tap[0] as f32;
        let ty = tap[1] as f32;
        let mut best: Option<(u16, f32)> = None;
        for d in &self.detections {
            if d.part == StockSubjectPart::Body && (d.roi.area() > 0.34 || d.roi.width() > 0.65) {
                continue;
            }
            if tx < d.roi.x0 - TAP_HIT_PAD
                || tx > d.roi.x1 + TAP_HIT_PAD
                || ty < d.roi.y0 - TAP_HIT_PAD
                || ty > d.roi.y1 + TAP_HIT_PAD
            {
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

    fn best_detection_roi(&self, only_cid: Option<u16>) -> Option<[f64; 4]> {
        let mut best: Option<(&StockDetection, f32)> = None;
        for d in &self.detections {
            if only_cid.is_some_and(|cid| d.candidate_id != cid) {
                continue;
            }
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
}

fn build_stock_af(
    profile: &CameraProfile,
    aperture_f: f64,
    shooting_mode: ShootingMode,
    binding: StockTapBinding,
    fuji_afc_set: FujiAfcCustomSet,
) -> StockCameraAf {
    let act = profile.actuator();
    let (inf_pulse, um_per_step) = LensPlant::pose_params(profile);
    let mode = match shooting_mode {
        ShootingMode::SingleShot => StockFocusMode::AfS,
        ShootingMode::Continuous | ShootingMode::Tracking => StockFocusMode::AfC,
        ShootingMode::FullPressSnap => StockFocusMode::FullPressSnap,
    };
    let (area, ricoh_face_mode, fuji_detect_mode) = match binding {
        StockTapBinding::Auto => (
            StockAreaMode::AutoArea,
            RicohFaceMode::On,
            FujiDetectMode::FaceEye(FujiEyeSelect::Auto),
        ),
        StockTapBinding::Human => (
            StockAreaMode::SinglePoint,
            RicohFaceMode::On,
            FujiDetectMode::FaceEye(FujiEyeSelect::Auto),
        ),
        StockTapBinding::Patch => {
            if shooting_mode.is_continuous_like() {
                (
                    StockAreaMode::Tracking,
                    RicohFaceMode::Off,
                    FujiDetectMode::Off,
                )
            } else {
                (
                    StockAreaMode::SinglePoint,
                    RicohFaceMode::OnlyAutoArea,
                    FujiDetectMode::Off,
                )
            }
        }
    };
    let fuji_zoom_frac = profile.lens.focal_range_mm.map_or(0.0, |[w, t]| {
        let span = (t - w).max(1e-6);
        ((profile.lens.focal_length_mm - w) / span).clamp(0.0, 1.0) as f32
    });
    let snap_m = profile.body.default_snap_distance_m().clamp(0.3, 100.0);
    let cfg = StockAfConfig {
        mode,
        area,
        // Normal focus range across all 12 street/portrait scenes (keeps Ricoh's full normal
        // stroke and 2.5 m fail-park active instead of locking into 6–15 cm macro).
        macro_mode: false,
        snap_distance: StockSnapDistance::nearest(snap_m),
        ambient_temp_c: Some(DEFAULT_AMBIENT_TEMP_C),
        ricoh_face_mode,
        ricoh_touch_af: RicohTouchAf::MoveAndFocus,
        ricoh_calibrated_backlash_pls: act.backlash_steps.round().clamp(0.0, 32.0) as u8,
        panasonic_one_area_size: PanasonicOneAreaSize::S,
        panasonic_wobble_hz: 60,
        fuji_custom_set: fuji_afc_set,
        fuji_detect_mode,
        fuji_zoom_frac,
        pulse_bounds_override: Some((act.pos_min_steps, act.pos_max_steps)),
        infinity_pulse_override: Some(inf_pulse),
        um_per_pulse_override: Some(um_per_step),
        max_slew_override_sps: Some(act.max_velocity_sps.max(1)),
        ..StockAfConfig::default()
    };
    let static_p = static_verified_profile(profile);
    let mut af = StockCameraAf::with_config(static_p, cfg);
    // Sync bounds, focal length, aperture limits, shutter lag, and physical `um_per_step`
    // (matching `LensPlant::pose_params`, not `nominal_um_per_step`) to any live custom overrides.
    let mut ctx = ControllerContext::new(profile)
        .with_aperture(aperture_f)
        .with_operating_mode(OperatingMode::Balanced);
    ctx.macro_mode = false;
    ctx.um_per_pulse = um_per_step;
    af.reset(&ctx);
    af
}

#[inline]
fn rgb_to_luma_u8(r: u8, g: u8, b: u8) -> u8 {
    ((u32::from(r) * 77 + u32::from(g) * 150 + u32::from(b) * 29 + 128) >> 8) as u8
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
    let x0 = ((f64::from(roi.x0) * LV_WIDTH as f64) as usize).min(LV_WIDTH - 1);
    let x1 = ((f64::from(roi.x1) * LV_WIDTH as f64).ceil() as usize).clamp(x0 + 1, LV_WIDTH);
    let y0 = ((f64::from(roi.y0) * LV_HEIGHT as f64) as usize).min(LV_HEIGHT - 1);
    let y1 = ((f64::from(roi.y1) * LV_HEIGHT as f64).ceil() as usize).clamp(y0 + 1, LV_HEIGHT);
    let sx = ((x1 - x0) / 8).max(1);
    let sy = ((y1 - y0) / 8).max(1);
    let (mut sy_acc, mut scb, mut scr, mut n) = (0i32, 0i32, 0i32, 0u32);
    let mut py = y0;
    while py < y1 {
        let mut px = x0;
        while px < x1 {
            let o = (py * LV_WIDTH + px) * 3;
            let [y, cb, cr] = rgb_to_ycbcr_i16(rgb[o], rgb[o + 1], rgb[o + 2]);
            sy_acc += i32::from(y);
            scb += i32::from(cb);
            scr += i32::from(cr);
            n += 1;
            px += sx;
        }
        py += sy;
    }
    let inv = 1.0 / (n.max(1) as f32);
    [sy_acc as f32 * inv, scb as f32 * inv, scr as f32 * inv]
}

fn color_similarity(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dist = (a[0] - b[0]).abs() * 0.5 + (a[1] - b[1]).abs() + (a[2] - b[2]).abs();
    (1.0 - dist / 120.0).clamp(0.0, 1.0)
}

fn rect_to_stock_roi(r: RectQ16) -> StockRoi {
    StockRoi::new(
        q16_to_norm_f64(r.x0_q16) as f32,
        q16_to_norm_f64(r.y0_q16) as f32,
        q16_to_norm_f64(r.x1_q16) as f32,
        q16_to_norm_f64(r.y1_q16) as f32,
    )
    .clamp_unit()
}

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
