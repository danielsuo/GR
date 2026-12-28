//! Clean-room `#![no_std]` per-camera stock autofocus behavioral reproductions.
//!
//! Covers all 12 built-in profiles in [`crate::profiles::ALL_CAMERA_PROFILES`] with fixed-size
//! stack state (`size_of::<StockCameraAf>() <= 4096`), zero heap allocation, zero `unsafe` code,
//! deterministic `libm`-backed floating-point math, zero obstacle-mask weighting, zero axial
//! IBIS focus actuation, and a strict type-level causal boundary (zero ground-truth fields).
//!
//! Implemented strictly from clean-room functional, mathematical, and published specifications:
//! - [`ricoh::RicohGrStockAf`]: Ricoh GR III, GR IIIx, GR IV
//! - [`panasonic::PanasonicVenusStockAf`]: Panasonic Lumix GM1 & GM5 + H-FS12032 (wide & tele)
//! - [`fujifilm::FujiXProc5StockAf`]: Fujifilm X100VI, X-T30 III (XF 23mm f/2 & XC 15-45mm)
//! - [`reference::RefDualPixelStockAf`]: Reference full-frame Dual-Pixel servo AF
//! - [`reference::RefCompactCdafStockAf`]: Reference compact contrast-only AF

pub mod fujifilm;
pub mod panasonic;
pub mod reference;
pub mod ricoh;

use crate::profile::{CameraProfile, PhaseDetectSpec};
use crate::types::{AfCommand, AfStatus, CdafSample, MotorDir, PdafZoneSample};
#[cfg(feature = "alloc")]
use crate::types::{AfController, AfObservation, ControllerContext};
use serde::{Deserialize, Serialize};

pub use fujifilm::{
    fuji_afc_preset_params, fuji_cdaf_min_ev, fuji_move_overhead_us, fuji_pdaf_f_stop_gain,
    fuji_pdaf_min_ev, fuji_trapezoid_move, FujiAfcCustomSet, FujiAfcParams, FujiCafState,
    FujiDetectMode, FujiDriveSpec, FujiEyeSelect, FujiFocusPriorityAction, FujiModel,
    FujiMoveTiming, FujiPhaseSlot, FujiReleasePriority, FujiSubjectClass, FujiSubjectStage,
    FujiXProc5StockAf, FujiZoneSwitch, FUJI_AFC_PRESETS, FUJI_PART_PRIORITY, FUJI_PDAF_F_STOPS,
};
pub use panasonic::{
    panasonic_clamp_pps_outside_notch, panasonic_control_hz, panasonic_dof_eff,
    panasonic_equiangular_peak_f64, panasonic_equiangular_peak_i64, panasonic_mid_exposure_pos,
    panasonic_noise_floor, panasonic_ramp_steps, panasonic_scan_speed, panasonic_wobble_amplitude,
    panasonic_zvel_to_pps, PanasonicBody, PanasonicOneAreaSize, PanasonicScanPlan,
    PanasonicVenusStockAf, PanasonicWobbleAmp, PanasonicWobbleVote, PanasonicZoom,
    VenusNoiseTableKind, PANASONIC_AREA_23_ORIGINS, PANASONIC_AREA_23_WEIGHTS, PANASONIC_FNO_X100,
    PANASONIC_NOTCH_HI_PPS, PANASONIC_NOTCH_LO_PPS, PANASONIC_PPS_TABLE, PANASONIC_ZVEL_Z0,
    PANASONIC_ZVEL_Z31,
};
pub use reference::{RefCompactCdafStockAf, RefCompactPhase, RefDualPixelStockAf};
pub use ricoh::{
    box_average_luma, ricoh_center_weight, ricoh_fit_peak_5pt, ricoh_iris_wait_frames,
    ricoh_move_duration_ms, ricoh_noise_threshold, ricoh_normalize_fv, ricoh_peak_return,
    ricoh_phase_correlate_defocus, ricoh_phase_preslew, ricoh_prominence_slot, ricoh_scan_speed,
    ricoh_select_initial_tier, ricoh_step_down_tier, RicohFaceMode, RicohFocusLimiter,
    RicohGrStockAf, RicohModel, RicohPeakReturn, RicohPreslew, RicohPreslewInput, RicohRoiKind,
    RicohSsdTracker, RicohState, RicohTouchAf, RICOH_OFF_H, RICOH_OFF_V, RICOH_SSD_MAX_MATCH,
};

/// Provenance tier of a clean-room stock autofocus reproduction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StockProvenance {
    /// Core state machine, kinematics, and numeric tables derived from a clean-room
    /// firmware-verified behavioral specification.
    FirmwareVerified,
    /// Verified actuator kinematics, tables, and state structure paired with published
    /// specifications, manuals, patents, and bounded tuning constants.
    FirmwarePlusSpec,
    /// Vendor-neutral reference model grounded in published specs, patents, and AF literature.
    ReferenceLiterature,
}

/// Self-describing factual metadata and 4-stage pipeline summary for a stock AF model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct StockAfDescriptor {
    pub profile_id: &'static str,
    pub label: &'static str,
    pub short_label: &'static str,
    pub mechanism_summary: &'static str,
    pub provenance: StockProvenance,
    pub detection: &'static str,
    pub tracking: &'static str,
    pub fusion: &'static str,
    pub drive: &'static str,
    pub has_eye_af: bool,
    pub has_subject_dnn: bool,
    /// Always `false`: stock reproductions never apply foreground obstacle-mask weighting.
    pub uses_obstacle_mask: bool,
    /// Always `false`: stock reproductions never actuate axial IBIS for focus.
    pub uses_axial_ibis: bool,
}

/// Focus operating mode for [`StockCameraAf`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StockFocusMode {
    /// Single-shot autofocus (locks once and finishes).
    #[default]
    AfS,
    /// Flexible autofocus (Panasonic hold-then-retrigger; behaves as AF-C on other families).
    AfF,
    /// Continuous autofocus.
    AfC,
    /// Direct preset-distance snap focus (bypasses phase/contrast search).
    Snap,
    /// Immediate full-press snap drive and release.
    FullPressSnap,
    /// Continuous movie-recording autofocus.
    Movie,
}

/// AF area-selection mode for [`StockCameraAf`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StockAreaMode {
    AutoArea,
    AutoAreaCenter,
    Zone,
    #[default]
    SinglePoint,
    Pinpoint,
    WideTracking,
    Tracking,
}

/// Frame aspect ratio used for normalized ROI sizing and clamping.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StockAspectRatio {
    #[default]
    ThreeTwo,
    OneOne,
    SixteenNine,
}

/// The 8 discrete Ricoh GR Snap Focus distances (`0.3, 1.0, 1.5, 2.0, 2.5, 3.5, 5.0, inf` m).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StockSnapDistance {
    M0_3,
    M1_0,
    M1_5,
    #[default]
    M2_0,
    M2_5,
    M3_5,
    M5_0,
    Infinity,
}

impl StockSnapDistance {
    /// All 8 discrete snap distances in ascending order.
    pub const ALL: [Self; 8] = [
        Self::M0_3,
        Self::M1_0,
        Self::M1_5,
        Self::M2_0,
        Self::M2_5,
        Self::M3_5,
        Self::M5_0,
        Self::Infinity,
    ];

    /// Distance in meters (`f64::INFINITY` for [`Self::Infinity`]).
    pub const fn meters(self) -> f64 {
        match self {
            Self::M0_3 => 0.3,
            Self::M1_0 => 1.0,
            Self::M1_5 => 1.5,
            Self::M2_0 => 2.0,
            Self::M2_5 => 2.5,
            Self::M3_5 => 3.5,
            Self::M5_0 => 5.0,
            Self::Infinity => f64::INFINITY,
        }
    }

    /// Picks the nearest discrete snap preset for an arbitrary distance in meters.
    pub fn nearest(distance_m: f64) -> Self {
        if !distance_m.is_finite() || distance_m >= 10.0 {
            return if distance_m.is_nan() {
                Self::M2_0
            } else {
                Self::Infinity
            };
        }
        let mut best = Self::M0_3;
        let mut best_err = f64::INFINITY;
        for cand in &Self::ALL[..7] {
            let err = (cand.meters() - distance_m).abs();
            if err < best_err {
                best_err = err;
                best = *cand;
            }
        }
        best
    }
}

/// Normalized `[x0, y0, x1, y1]` bounding box in `[0.0, 1.0]^2`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StockRoi {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

impl StockRoi {
    pub const fn new(x0: f32, y0: f32, x1: f32, y1: f32) -> Self {
        Self { x0, y0, x1, y1 }
    }

    pub fn from_center_size(cx: f32, cy: f32, w: f32, h: f32) -> Self {
        let cx = finite_f32(cx, 0.5).clamp(0.0, 1.0);
        let cy = finite_f32(cy, 0.5).clamp(0.0, 1.0);
        let w = finite_f32(w, 0.1).clamp(0.001, 1.0);
        let h = finite_f32(h, 0.1).clamp(0.001, 1.0);
        let x0 = (cx - 0.5 * w).clamp(0.0, 1.0 - w);
        let y0 = (cy - 0.5 * h).clamp(0.0, 1.0 - h);
        Self {
            x0,
            y0,
            x1: (x0 + w).clamp(x0, 1.0),
            y1: (y0 + h).clamp(y0, 1.0),
        }
    }

    pub fn is_valid(self) -> bool {
        self.x0.is_finite()
            && self.y0.is_finite()
            && self.x1.is_finite()
            && self.y1.is_finite()
            && self.x0 < self.x1
            && self.y0 < self.y1
    }

    pub fn clamp_unit(self) -> Self {
        if !self.is_valid() {
            return Self::from_center_size(0.5, 0.5, 0.1, 0.1);
        }
        let x0 = self.x0.clamp(0.0, 0.999);
        let y0 = self.y0.clamp(0.0, 0.999);
        let x1 = self.x1.clamp(x0 + 0.001, 1.0);
        let y1 = self.y1.clamp(y0 + 0.001, 1.0);
        Self { x0, y0, x1, y1 }
    }

    pub fn clamp_inside_centered(self, max_w: f32, max_h: f32) -> Self {
        let bx0 = (0.5 - 0.5 * max_w).clamp(0.0, 0.49);
        let bx1 = (0.5 + 0.5 * max_w).clamp(0.51, 1.0);
        let by0 = (0.5 - 0.5 * max_h).clamp(0.0, 0.49);
        let by1 = (0.5 + 0.5 * max_h).clamp(0.51, 1.0);
        let w = self.width().clamp(0.001, bx1 - bx0);
        let h = self.height().clamp(0.001, by1 - by0);
        let (cx, cy) = self.center();
        let x0 = (cx - 0.5 * w).clamp(bx0, bx1 - w);
        let y0 = (cy - 0.5 * h).clamp(by0, by1 - h);
        Self {
            x0,
            y0,
            x1: x0 + w,
            y1: y0 + h,
        }
    }

    #[inline]
    pub fn width(self) -> f32 {
        (self.x1 - self.x0).max(0.0)
    }

    #[inline]
    pub fn height(self) -> f32 {
        (self.y1 - self.y0).max(0.0)
    }

    #[inline]
    pub fn area(self) -> f32 {
        self.width() * self.height()
    }

    #[inline]
    pub fn center(self) -> (f32, f32) {
        (0.5 * (self.x0 + self.x1), 0.5 * (self.y0 + self.y1))
    }

    pub fn iou(self, other: Self) -> f32 {
        if !self.is_valid() || !other.is_valid() {
            return 0.0;
        }
        let ix = (self.x1.min(other.x1) - self.x0.max(other.x0)).max(0.0);
        let iy = (self.y1.min(other.y1) - self.y0.max(other.y0)).max(0.0);
        let inter = ix * iy;
        let union = self.area() + other.area() - inter;
        if union <= 0.0 {
            0.0
        } else {
            (inter / union).clamp(0.0, 1.0)
        }
    }

    #[inline]
    pub const fn to_xyxy_f64(self) -> [f64; 4] {
        [
            self.x0 as f64,
            self.y0 as f64,
            self.x1 as f64,
            self.y1 as f64,
        ]
    }
}

/// Detected anatomical or vehicle part (8-entry index aligned with [`FUJI_PART_PRIORITY`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StockSubjectPart {
    EyeLeft = 0,
    EyeRight = 1,
    Face = 2,
    Head = 3,
    Helmet = 4,
    Cockpit = 5,
    Body = 6,
    Whole = 7,
}

impl StockSubjectPart {
    #[inline]
    pub const fn is_eye(self) -> bool {
        matches!(self, Self::EyeLeft | Self::EyeRight)
    }

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Single causal detector output (zero ground-truth depth or oracle identity).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StockDetection {
    pub candidate_id: u16,
    pub is_human: bool,
    pub subject_class: Option<FujiSubjectClass>,
    pub part: StockSubjectPart,
    pub roi: StockRoi,
    pub score: f32,
    /// Optional causal measured PDAF defocus (`um`) inside this candidate box.
    pub measured_defocus_um: Option<f32>,
    /// Optional appearance/color-histogram similarity in `[0, 1]`.
    pub color_similarity: f32,
    /// Optional ROI extent units used by Ricoh's eye-ROI retry sensitivity-tier gate.
    pub extent_units: [u32; 2],
}

impl StockDetection {
    pub const fn human(
        candidate_id: u16,
        part: StockSubjectPart,
        roi: StockRoi,
        score: f32,
    ) -> Self {
        Self {
            candidate_id,
            is_human: true,
            subject_class: None,
            part,
            roi,
            score,
            measured_defocus_um: None,
            color_similarity: 1.0,
            extent_units: [0, 0],
        }
    }
}

/// Borrowed downsampled 8-bit luma plane for Ricoh's frozen `8x8` SSD tracker.
#[derive(Debug, Clone, Copy)]
pub struct StockLumaGrid<'a> {
    pub cells: &'a [u8],
    pub width: u16,
    pub height: u16,
}

/// Explicit mode, area, and per-family configuration for [`StockCameraAf`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StockAfConfig {
    pub mode: StockFocusMode,
    pub area: StockAreaMode,
    pub macro_mode: bool,
    pub snap_distance: StockSnapDistance,
    pub ambient_temp_c: Option<f64>,
    pub nd_engaged: bool,
    pub aspect_ratio: StockAspectRatio,
    pub ricoh_limiter: RicohFocusLimiter,
    pub ricoh_face_mode: RicohFaceMode,
    pub ricoh_touch_af: RicohTouchAf,
    pub ricoh_calibrated_backlash_pls: u8,
    pub panasonic_one_area_size: PanasonicOneAreaSize,
    pub panasonic_fast_afc: bool,
    pub panasonic_monochrome: bool,
    pub panasonic_wobble_hz: u16,
    pub fuji_custom_set: FujiAfcCustomSet,
    pub fuji_detect_mode: FujiDetectMode,
    pub fuji_release_priority: FujiReleasePriority,
    pub fuji_af_plus_mf: bool,
    pub fuji_boost_100p: bool,
    pub fuji_zoom_frac: f32,
    pub fuji_range_limiter_m: Option<(f32, f32)>,
    /// Optional tighter `[min, max]` pulse bounds intersected with the profile's soft stops.
    pub pulse_bounds_override: Option<(i32, i32)>,
    /// Optional infinity pulse override (e.g. `0` for single-rate `[0, pos_max]` plants).
    pub infinity_pulse_override: Option<i32>,
    /// Optional linear `um/pulse` override (e.g. from [`crate::ControllerContext`]).
    pub um_per_pulse_override: Option<f64>,
    /// Optional tighter slew-rate cap in steps/s.
    pub max_slew_override_sps: Option<u16>,
}

impl Default for StockAfConfig {
    fn default() -> Self {
        Self {
            mode: StockFocusMode::AfS,
            area: StockAreaMode::SinglePoint,
            macro_mode: false,
            snap_distance: StockSnapDistance::M2_0,
            ambient_temp_c: None,
            nd_engaged: false,
            aspect_ratio: StockAspectRatio::ThreeTwo,
            ricoh_limiter: RicohFocusLimiter::Off,
            ricoh_face_mode: RicohFaceMode::On,
            ricoh_touch_af: RicohTouchAf::MoveAndFocus,
            ricoh_calibrated_backlash_pls: 0,
            panasonic_one_area_size: PanasonicOneAreaSize::M,
            panasonic_fast_afc: false,
            panasonic_monochrome: false,
            panasonic_wobble_hz: 60,
            fuji_custom_set: FujiAfcCustomSet::Set1,
            fuji_detect_mode: FujiDetectMode::FaceEye(FujiEyeSelect::Auto),
            fuji_release_priority: FujiReleasePriority::Focus,
            fuji_af_plus_mf: false,
            fuji_boost_100p: false,
            fuji_zoom_frac: 0.0,
            fuji_range_limiter_m: None,
            pulse_bounds_override: None,
            infinity_pulse_override: None,
            um_per_pulse_override: None,
            max_slew_override_sps: None,
        }
    }
}

/// Strictly causal `#![no_std]` per-frame observation delivered to [`StockCameraAf::step_frame`].
///
/// Contains zero ground-truth fields, zero obstacle-mask inputs, and zero axial-IBIS controls.
#[derive(Debug, Clone, Copy)]
pub struct StockFrameObs<'a> {
    pub timestamp_ms: f64,
    pub frame_dt_ms: f64,
    pub commanded_pulse: i32,
    pub motor_dir: MotorDir,
    pub lens_moving: bool,
    pub roi_norm: [f64; 2],
    pub pdaf_zones: &'a [PdafZoneSample],
    pub cdaf: CdafSample,
    /// Optional mid-band contrast focus value for 3-band CDAF (defaults to `0.5*(fv_hi+fv_lo)`).
    pub fv_mid: Option<f64>,
    /// Optional vertical-gradient contrast focus value (defaults to `cdaf.detail.fv_hi_v`).
    pub fv_vertical: Option<f64>,
    /// Optional 23-area per-tile focus values for Panasonic `23-Area` mode.
    pub area_fv_23: Option<&'a [f64; 23]>,
    pub ev: f64,
    pub iso: u32,
    pub exposure_us: u32,
    pub aperture_f: f64,
    pub gyro_rad_s: [f64; 2],
    /// Optional active sensor readout rate in Hz (defaults to `1000 / frame_dt_ms`).
    pub readout_hz: Option<f64>,
    /// Optional ambient temperature in Celsius (overrides `StockAfConfig::ambient_temp_c`).
    pub ambient_temp_c: Option<f64>,
    /// Optional user tap coordinate `(nx, ny)` in `[0, 1]^2`.
    pub tap_xy: Option<[f32; 2]>,
    /// Optional causal face/eye/subject detections.
    pub detections: &'a [StockDetection],
    /// Optional causal downsampled 8-bit luma plane for Ricoh's frozen `8x8` SSD tracker.
    pub luma_grid: Option<StockLumaGrid<'a>>,
    /// Optional causal `(roi, color_similarity)` candidate for inanimate patch tracking.
    pub patch_track: Option<(StockRoi, f32)>,
    /// Whether the AF-assist illuminator is active.
    pub assist_active: bool,
    /// Optional exposure-midpoint delay in ms for Panasonic fly-by position alignment.
    pub exposure_mid_delay_ms: Option<f64>,
    /// Whether this tick carries a fresh live-view vision/gyro frame. Set `false` on extra
    /// high-rate contrast-AF sub-ticks so frame-counted face hold, `8x8` SSD tracking, and gyro
    /// pan-ring updates stay at live-view cadence rather than sub-step rate.
    pub vision_updated: bool,
}

impl<'a> StockFrameObs<'a> {
    /// Builds a minimal causal frame observation with sensible defaults for optional channels.
    pub const fn basic(
        timestamp_ms: f64,
        frame_dt_ms: f64,
        commanded_pulse: i32,
        motor_dir: MotorDir,
        cdaf: CdafSample,
        pdaf_zones: &'a [PdafZoneSample],
        aperture_f: f64,
    ) -> Self {
        Self {
            timestamp_ms,
            frame_dt_ms,
            commanded_pulse,
            motor_dir,
            lens_moving: false,
            roi_norm: [0.5, 0.5],
            pdaf_zones,
            cdaf,
            fv_mid: None,
            fv_vertical: None,
            area_fv_23: None,
            ev: 8.0,
            iso: 100,
            exposure_us: 2_000,
            aperture_f,
            gyro_rad_s: [0.0, 0.0],
            readout_hz: None,
            ambient_temp_c: None,
            tap_xy: None,
            detections: &[],
            luma_grid: None,
            patch_track: None,
            assist_active: false,
            exposure_mid_delay_ms: None,
            vision_updated: true,
        }
    }

    /// Borrows a standard [`AfObservation`] without allocating.
    #[cfg(feature = "alloc")]
    pub fn from_af_observation(obs: &'a AfObservation) -> Self {
        Self {
            timestamp_ms: obs.timestamp_ms,
            frame_dt_ms: obs.frame_dt_ms,
            commanded_pulse: obs.commanded_pulse,
            motor_dir: obs.motor_dir,
            lens_moving: false,
            roi_norm: obs.roi_norm,
            pdaf_zones: obs.pdaf_zones.as_slice(),
            cdaf: obs.cdaf,
            fv_mid: None,
            fv_vertical: obs.cdaf.detail.map(|d| d.fv_hi_v),
            area_fv_23: None,
            ev: obs.ev,
            iso: obs.iso,
            exposure_us: obs.exposure_us,
            aperture_f: obs.aperture_f,
            gyro_rad_s: obs.gyro_rad_s,
            readout_hz: None,
            ambient_temp_c: None,
            tap_xy: None,
            detections: &[],
            luma_grid: None,
            patch_track: None,
            assist_active: false,
            exposure_mid_delay_ms: None,
            vision_updated: true,
        }
    }

    #[inline]
    pub(crate) fn effective_hz(&self, fallback: f64) -> f64 {
        if let Some(hz) = self.readout_hz {
            if hz.is_finite() && hz > 0.5 {
                return hz.clamp(1.0, 1_000.0);
            }
        }
        if self.frame_dt_ms.is_finite() && self.frame_dt_ms > 0.05 {
            (1_000.0 / self.frame_dt_ms).clamp(1.0, 1_000.0)
        } else {
            fallback.clamp(1.0, 1_000.0)
        }
    }

    #[inline]
    pub(crate) fn safe_dt_ms(&self, fallback: f64) -> f64 {
        if self.frame_dt_ms.is_finite() && self.frame_dt_ms > 0.0 {
            self.frame_dt_ms.clamp(0.1, 2_000.0)
        } else {
            fallback
        }
    }
}

/// Per-frame command and observable telemetry returned by [`StockCameraAf::step_frame`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StockStepOutput {
    pub command: AfCommand,
    pub status: Option<AfStatus>,
    pub active_roi: StockRoi,
    pub has_active_roi: bool,
    pub tracker_lost: bool,
    pub selected_part: Option<StockSubjectPart>,
    pub requested_readout_hz: f32,
    pub pdaf_active: bool,
    pub low_light_flag: bool,
    pub release_allowed: bool,
    pub wobble_half_amp_steps: i32,
    pub commanded_pps: u16,
    pub estimated_move_ms: f64,
    pub scan_pass: u8,
    pub waiting_target_switch: bool,
    /// Always identically `0.0`: stock controllers never command axial IBIS focus.
    pub axial_shift_um: f64,
    /// Always identically `false`: stock controllers never apply obstacle-mask weighting.
    pub obstacle_mask_applied: bool,
}

/// Compact plant safety and coordinate envelope (avoids embedding a full `CameraProfile` copy).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct StockPlantBounds {
    pub pos_min: i32,
    pub pos_max: i32,
    pub inf_pulse: i32,
    pub max_sps: u16,
    pub cold_max_sps: u16,
    pub cold_below_c: f64,
    pub um_per_pulse: f64,
    pub backlash_steps: f64,
    pub focal_length_mm: f64,
    pub min_f_number: f64,
    pub max_f_number: f64,
    pub coc_limit_um: f64,
    pub shutter_lag_ms: f64,
}

impl StockPlantBounds {
    pub(crate) fn from_profile(profile: &CameraProfile, cfg: &StockAfConfig) -> Self {
        let act = profile.actuator();
        let (mut lo, mut hi) = if act.pos_min_steps <= act.pos_max_steps {
            (act.pos_min_steps, act.pos_max_steps)
        } else {
            (act.pos_max_steps, act.pos_min_steps)
        };
        if let Some((olo, ohi)) = cfg.pulse_bounds_override {
            let (a, b) = if olo <= ohi { (olo, ohi) } else { (ohi, olo) };
            let nlo = lo.max(a).min(hi);
            let nhi = hi.min(b).max(nlo);
            lo = nlo;
            hi = nhi;
        }
        let inf = cfg
            .infinity_pulse_override
            .unwrap_or(act.infinity_pos_steps)
            .clamp(lo, hi);
        let cap = cfg.max_slew_override_sps.unwrap_or(u16::MAX).max(1);
        let max_sps = act.max_velocity_sps.max(1).min(cap);
        let cold_max_sps = act.cold_max_velocity_sps.max(1).min(max_sps);
        let um_per_pulse = match cfg.um_per_pulse_override {
            Some(u) if u.is_finite() && u > 0.01 => u,
            _ => finite_f64(profile.lens.image_plane_um_per_step, 1.0).max(0.01),
        };
        Self {
            pos_min: lo,
            pos_max: hi,
            inf_pulse: inf,
            max_sps,
            cold_max_sps,
            cold_below_c: finite_f64(act.cold_derate_below_c, 5.0),
            um_per_pulse,
            backlash_steps: finite_f64(act.backlash_steps, 0.0).max(0.0),
            focal_length_mm: finite_f64(profile.lens.focal_length_mm, 20.0).max(1.0),
            min_f_number: finite_f64(profile.lens.min_f_number, 2.8).max(0.5),
            max_f_number: finite_f64(profile.lens.max_f_number, 16.0).max(0.5),
            coc_limit_um: finite_f64(profile.lens.coc_limit_um, 7.5).max(0.5),
            shutter_lag_ms: finite_f64(profile.body.shutter_lag_ms(), 40.0).max(0.0),
        }
    }

    #[inline]
    pub(crate) fn clamp_pos(&self, p: i32) -> i32 {
        p.clamp(self.pos_min, self.pos_max)
    }

    #[inline]
    pub(crate) fn max_slew_at_temp(&self, temp_c: Option<f64>) -> u16 {
        match temp_c {
            Some(t) if t.is_finite() && t <= self.cold_below_c => self.cold_max_sps,
            _ => self.max_sps,
        }
    }

    #[inline]
    pub(crate) fn clamp_f(&self, f_num: f64) -> f64 {
        let hi = self.max_f_number.max(self.min_f_number);
        finite_f64(f_num, self.min_f_number).clamp(self.min_f_number, hi)
    }

    #[inline]
    pub(crate) fn half_dof_um(&self, f_num: f64) -> f64 {
        self.clamp_f(f_num) * self.coc_limit_um
    }

    /// Thin-lens image-plane extension in `um` for `distance_m` (`0.0` at infinity).
    pub(crate) fn extension_um(&self, distance_m: f64) -> f64 {
        if !distance_m.is_finite() {
            return 0.0;
        }
        let d_mm = distance_m * 1_000.0;
        let denom = d_mm - self.focal_length_mm;
        if denom <= 0.5 {
            return f64::from((self.pos_max - self.inf_pulse).max(0)) * self.um_per_pulse;
        }
        (self.focal_length_mm * self.focal_length_mm / denom * 1_000.0).max(0.0)
    }

    /// Maps a subject distance in meters to a clamped absolute pulse position.
    pub(crate) fn distance_to_pulse(&self, distance_m: f64, um_per_pulse: f64) -> i32 {
        let ups = if um_per_pulse.is_finite() && um_per_pulse > 0.01 {
            um_per_pulse
        } else {
            self.um_per_pulse
        };
        let ext = self.extension_um(distance_m);
        let dp = round_half_away_i32(ext / ups);
        self.clamp_pos(self.inf_pulse.saturating_add(dp))
    }

    /// Enforces hard `[pos_min, pos_max]` and `[1, max_pps]` bounds on any emitted command.
    pub(crate) fn sanitize_command(&self, cmd: AfCommand, max_legal_pps: u16) -> (AfCommand, u16) {
        let cap = max_legal_pps.max(1);
        match cmd {
            AfCommand::MoveTo {
                target_pulse,
                max_pps,
                flyby,
            } => {
                let pps = max_pps.clamp(1, cap);
                (
                    AfCommand::MoveTo {
                        target_pulse: self.clamp_pos(target_pulse),
                        max_pps: pps,
                        flyby,
                    },
                    pps,
                )
            }
            AfCommand::MoveVia {
                via_pulse,
                target_pulse,
                max_pps,
            } => {
                let pps = max_pps.clamp(1, cap);
                (
                    AfCommand::MoveVia {
                        via_pulse: self.clamp_pos(via_pulse),
                        target_pulse: self.clamp_pos(target_pulse),
                        max_pps: pps,
                    },
                    pps,
                )
            }
            AfCommand::MoveAndFinish {
                via_pulse,
                target_pulse,
                max_pps,
                status,
            } => {
                let pps = max_pps.clamp(1, cap);
                (
                    AfCommand::MoveAndFinish {
                        via_pulse: via_pulse.map(|v| self.clamp_pos(v)),
                        target_pulse: self.clamp_pos(target_pulse),
                        max_pps: pps,
                        status,
                    },
                    pps,
                )
            }
            AfCommand::Capture { frames } => (
                AfCommand::Capture {
                    frames: frames.clamp(1, 8),
                },
                0,
            ),
            AfCommand::Finish(s) => (AfCommand::Finish(s), 0),
        }
    }
}

#[inline]
pub(crate) fn finite_f64(v: f64, fallback: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        fallback
    }
}

#[inline]
pub(crate) fn finite_f32(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        fallback
    }
}

#[inline]
pub(crate) fn round_half_away_i32(v: f64) -> i32 {
    if !v.is_finite() {
        return 0;
    }
    let r = libm::round(v);
    r.clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32
}

/// Shared 3-point parabolic vertex interpolation clamped to `[min(x0,x2), max(x0,x2)]`.
pub(crate) fn parabolic_peak_3pt(p0: (f64, f64), p1: (f64, f64), p2: (f64, f64)) -> f64 {
    let (x0, y0) = p0;
    let (x1, y1) = p1;
    let (x2, y2) = p2;
    let lo = x0.min(x1).min(x2);
    let hi = x0.max(x1).max(x2);
    let d01 = x0 - x1;
    let d02 = x0 - x2;
    let d12 = x1 - x2;
    let denom = d01 * d02 * d12;
    if !denom.is_finite() || denom.abs() <= 1e-12 {
        return x1;
    }
    let a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom;
    let b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denom;
    if !a.is_finite() || !b.is_finite() || a >= -1e-15 {
        return x1;
    }
    let vx = -b / (2.0 * a);
    if vx.is_finite() {
        vx.clamp(lo, hi)
    } else {
        x1
    }
}

/// Scale-invariant contrast signal-to-noise measure from a causal [`CdafSample`].
pub(crate) fn cdaf_snr(fv: f64, noise_floor: f64, luma_dn: f64) -> f64 {
    let fv = finite_f64(fv, 0.0).max(0.0);
    let nf = finite_f64(noise_floor, 0.0).max(0.0);
    let net = (fv - nf).max(0.0);
    if nf > 1e-12 {
        net / nf
    } else if net > 0.0 {
        net / luma_dn.max(1.0) * 200.0
    } else {
        0.0
    }
}

/// Maps normalized `[0, 1]` or raw 10-bit DN luminance into `0..=4095` DN.
pub(crate) fn luma_to_dn(luma: f64) -> f64 {
    let l = finite_f64(luma, 0.0).max(0.0);
    if l <= 2.0 {
        (l * 1_023.0).clamp(0.0, 4_095.0)
    } else {
        l.clamp(0.0, 4_095.0)
    }
}

/// Discriminated union of all 5 clean-room stock AF controller families.
#[derive(Debug, Clone, Copy)]
enum StockAfEngine {
    Ricoh(RicohGrStockAf),
    Panasonic(PanasonicVenusStockAf),
    Fuji(FujiXProc5StockAf),
    RefDualPixel(RefDualPixelStockAf),
    RefCompactCdaf(RefCompactCdafStockAf),
}

/// Unified `#![no_std]` fixed-size stock autofocus controller covering all 12 camera profiles.
#[derive(Debug, Clone, Copy)]
pub struct StockCameraAf {
    profile: &'static CameraProfile,
    config: StockAfConfig,
    bounds: StockPlantBounds,
    engine: StockAfEngine,
}

const _: () = assert!(core::mem::size_of::<StockCameraAf>() <= 4096);

impl StockCameraAf {
    /// Constructs the matching clean-room stock AF controller with default configuration.
    pub fn for_profile(profile: &'static CameraProfile) -> Self {
        Self::with_config(profile, StockAfConfig::default())
    }

    /// Constructs the matching clean-room stock AF controller with explicit configuration.
    pub fn with_config(profile: &'static CameraProfile, config: StockAfConfig) -> Self {
        let bounds = StockPlantBounds::from_profile(profile, &config);
        let engine = Self::make_engine(profile, &config, &bounds);
        Self {
            profile,
            config,
            bounds,
            engine,
        }
    }

    fn make_engine(
        profile: &CameraProfile,
        cfg: &StockAfConfig,
        bounds: &StockPlantBounds,
    ) -> StockAfEngine {
        match profile.id.as_str() {
            "ricoh_gr3" => StockAfEngine::Ricoh(RicohGrStockAf::new(RicohModel::Gr3, cfg, bounds)),
            "ricoh_gr3x" => {
                StockAfEngine::Ricoh(RicohGrStockAf::new(RicohModel::Gr3x, cfg, bounds))
            }
            "ricoh_gr4" => StockAfEngine::Ricoh(RicohGrStockAf::new(RicohModel::Gr4, cfg, bounds)),
            "panasonic_gm1_12_32" => StockAfEngine::Panasonic(PanasonicVenusStockAf::new(
                PanasonicBody::Gm1,
                PanasonicZoom::WideZ0,
                cfg,
            )),
            "panasonic_gm5_12_32" => StockAfEngine::Panasonic(PanasonicVenusStockAf::new(
                PanasonicBody::Gm5,
                PanasonicZoom::WideZ0,
                cfg,
            )),
            "panasonic_gm1_12_32_tele" => StockAfEngine::Panasonic(PanasonicVenusStockAf::new(
                PanasonicBody::Gm1,
                PanasonicZoom::TeleZ31,
                cfg,
            )),
            "panasonic_gm5_12_32_tele" => StockAfEngine::Panasonic(PanasonicVenusStockAf::new(
                PanasonicBody::Gm5,
                PanasonicZoom::TeleZ31,
                cfg,
            )),
            "fuji_x100vi" => StockAfEngine::Fuji(FujiXProc5StockAf::new(FujiModel::X100Vi, cfg)),
            "fuji_xt30iii" => {
                StockAfEngine::Fuji(FujiXProc5StockAf::new(FujiModel::Xt30IiiXf23, cfg))
            }
            "fuji_xt30iii_xc15_45" => {
                StockAfEngine::Fuji(FujiXProc5StockAf::new(FujiModel::Xt30IiiXc15_45, cfg))
            }
            "ref_ff_dualpixel" => StockAfEngine::RefDualPixel(RefDualPixelStockAf::new(cfg)),
            "ref_compact_cdaf" => StockAfEngine::RefCompactCdaf(RefCompactCdafStockAf::new(cfg)),
            _ => match profile.body.phase_detect {
                PhaseDetectSpec::None => {
                    StockAfEngine::RefCompactCdaf(RefCompactCdafStockAf::new(cfg))
                }
                _ => StockAfEngine::RefDualPixel(RefDualPixelStockAf::new(cfg)),
            },
        }
    }

    /// Returns the static [`CameraProfile`] bound to this controller.
    #[inline]
    pub const fn profile(&self) -> &'static CameraProfile {
        self.profile
    }

    /// Returns the active [`StockAfConfig`].
    #[inline]
    pub const fn config(&self) -> &StockAfConfig {
        &self.config
    }

    /// Replaces the configuration and resets internal controller state.
    pub fn set_config(&mut self, config: StockAfConfig) {
        self.config = config;
        self.bounds = StockPlantBounds::from_profile(self.profile, &self.config);
        self.engine = Self::make_engine(self.profile, &self.config, &self.bounds);
    }

    /// Resets internal state while retaining the current profile, config, and bounds.
    pub fn reset_state(&mut self) {
        self.engine = Self::make_engine(self.profile, &self.config, &self.bounds);
    }

    /// Returns the factual [`StockAfDescriptor`] for this controller.
    pub const fn descriptor(&self) -> &'static StockAfDescriptor {
        match &self.engine {
            StockAfEngine::Ricoh(c) => c.descriptor(),
            StockAfEngine::Panasonic(c) => c.descriptor(),
            StockAfEngine::Fuji(c) => c.descriptor(),
            StockAfEngine::RefDualPixel(_) => &reference::REF_DUALPIXEL_DESCRIPTOR,
            StockAfEngine::RefCompactCdaf(_) => &reference::REF_COMPACT_CDAF_DESCRIPTOR,
        }
    }

    /// Returns all 12 descriptors aligned 1:1 with [`crate::profiles::ALL_CAMERA_PROFILES`].
    pub const fn all_descriptors() -> [&'static StockAfDescriptor; 12] {
        [
            &ricoh::RICOH_GR4_DESCRIPTOR,
            &ricoh::RICOH_GR3_DESCRIPTOR,
            &ricoh::RICOH_GR3X_DESCRIPTOR,
            &fujifilm::FUJI_X100VI_DESCRIPTOR,
            &fujifilm::FUJI_XT30III_XF23_DESCRIPTOR,
            &fujifilm::FUJI_XT30III_XC15_45_DESCRIPTOR,
            &reference::REF_DUALPIXEL_DESCRIPTOR,
            &reference::REF_COMPACT_CDAF_DESCRIPTOR,
            &panasonic::PANASONIC_GM1_WIDE_DESCRIPTOR,
            &panasonic::PANASONIC_GM5_WIDE_DESCRIPTOR,
            &panasonic::PANASONIC_GM1_TELE_DESCRIPTOR,
            &panasonic::PANASONIC_GM5_TELE_DESCRIPTOR,
        ]
    }

    /// Advances the stock AF controller by one causal frame, enforcing hard pulse/slew/NaN
    /// bounds and guaranteeing zero axial IBIS focus and zero obstacle-mask weighting.
    pub fn step_frame(&mut self, obs: &StockFrameObs<'_>) -> StockStepOutput {
        let temp_c = obs.ambient_temp_c.or(self.config.ambient_temp_c);
        let mut max_legal_pps = self.bounds.max_slew_at_temp(temp_c);
        let mut out = match &mut self.engine {
            StockAfEngine::Ricoh(c) => c.step(obs, &self.config, &self.bounds, temp_c),
            StockAfEngine::Panasonic(c) => {
                max_legal_pps = panasonic_clamp_pps_outside_notch(max_legal_pps, max_legal_pps);
                c.step(obs, &self.config, &self.bounds, max_legal_pps)
            }
            StockAfEngine::Fuji(c) => c.step(obs, &self.config, &self.bounds, temp_c),
            StockAfEngine::RefDualPixel(c) => {
                c.step(obs, &self.config, &self.bounds, self.profile, max_legal_pps)
            }
            StockAfEngine::RefCompactCdaf(c) => {
                c.step(obs, &self.config, &self.bounds, max_legal_pps)
            }
        };
        let (cmd, pps) = self.bounds.sanitize_command(out.command, max_legal_pps);
        out.command = cmd;
        out.commanded_pps = pps;
        if matches!(self.engine, StockAfEngine::Panasonic(_)) && out.commanded_pps > 0 {
            let safe_pps = panasonic_clamp_pps_outside_notch(out.commanded_pps, max_legal_pps);
            let (ncmd, npps) = self
                .bounds
                .sanitize_command(replace_cmd_pps(out.command, safe_pps), max_legal_pps);
            out.command = ncmd;
            out.commanded_pps = npps;
        }
        out.active_roi = out.active_roi.clamp_unit();
        out.requested_readout_hz = finite_f32(out.requested_readout_hz, 60.0).clamp(1.0, 1_000.0);
        out.estimated_move_ms = finite_f64(out.estimated_move_ms, 0.0).max(0.0);
        out.axial_shift_um = 0.0;
        out.obstacle_mask_applied = false;
        out
    }

    /// Borrow the inner [`RicohGrStockAf`] when this controller models a Ricoh GR body.
    pub const fn as_ricoh(&self) -> Option<&RicohGrStockAf> {
        match &self.engine {
            StockAfEngine::Ricoh(c) => Some(c),
            _ => None,
        }
    }

    /// Borrow the inner [`PanasonicVenusStockAf`] when this controller models a GM1/GM5 body.
    pub const fn as_panasonic(&self) -> Option<&PanasonicVenusStockAf> {
        match &self.engine {
            StockAfEngine::Panasonic(c) => Some(c),
            _ => None,
        }
    }

    /// Borrow the inner [`FujiXProc5StockAf`] when this controller models a Fujifilm body.
    pub const fn as_fuji(&self) -> Option<&FujiXProc5StockAf> {
        match &self.engine {
            StockAfEngine::Fuji(c) => Some(c),
            _ => None,
        }
    }

    /// Borrow the inner [`RefDualPixelStockAf`] when active.
    pub const fn as_ref_dual_pixel(&self) -> Option<&RefDualPixelStockAf> {
        match &self.engine {
            StockAfEngine::RefDualPixel(c) => Some(c),
            _ => None,
        }
    }

    /// Borrow the inner [`RefCompactCdafStockAf`] when active.
    pub const fn as_ref_compact_cdaf(&self) -> Option<&RefCompactCdafStockAf> {
        match &self.engine {
            StockAfEngine::RefCompactCdaf(c) => Some(c),
            _ => None,
        }
    }
}

fn replace_cmd_pps(cmd: AfCommand, pps: u16) -> AfCommand {
    match cmd {
        AfCommand::MoveTo {
            target_pulse,
            flyby,
            ..
        } => AfCommand::MoveTo {
            target_pulse,
            max_pps: pps,
            flyby,
        },
        AfCommand::MoveVia {
            via_pulse,
            target_pulse,
            ..
        } => AfCommand::MoveVia {
            via_pulse,
            target_pulse,
            max_pps: pps,
        },
        AfCommand::MoveAndFinish {
            via_pulse,
            target_pulse,
            status,
            ..
        } => AfCommand::MoveAndFinish {
            via_pulse,
            target_pulse,
            max_pps: pps,
            status,
        },
        other => other,
    }
}

#[cfg(feature = "alloc")]
impl AfController for StockCameraAf {
    fn name(&self) -> &str {
        self.descriptor().short_label
    }

    fn reset(&mut self, ctx: &ControllerContext) {
        if self.profile.id != ctx.profile.id {
            if let Some(p) = crate::profiles::profile_by_id(ctx.profile.id.as_str()) {
                self.profile = p;
            }
        }
        self.config.macro_mode = ctx.macro_mode;
        self.config.snap_distance = StockSnapDistance::nearest(ctx.snap_distance_m);
        if ctx.um_per_pulse.is_finite() && ctx.um_per_pulse > 0.01 {
            self.config.um_per_pulse_override = Some(ctx.um_per_pulse);
        }
        self.bounds = StockPlantBounds::from_profile(&ctx.profile, &self.config);
        self.bounds.shutter_lag_ms = finite_f64(ctx.shutter_lag_ms, self.bounds.shutter_lag_ms);
        self.engine = Self::make_engine(&ctx.profile, &self.config, &self.bounds);
    }

    fn step(&mut self, obs: &AfObservation) -> AfCommand {
        let fobs = StockFrameObs::from_af_observation(obs);
        self.step_frame(&fobs).command
    }
}
