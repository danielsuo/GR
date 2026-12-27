//! Modular autofocus system wrapper uniting all 8 presets and per-mechanism switches over the real
//! `#![no_std]` `gr-af-core` and `gr-af-vision` crates plus physical `SensorShiftStage` actuation.

use crate::plant::{
    coc_to_sharpness, diagnostic_oracle_mask, distance_m_to_extension_um, expand_coarse_to_16x16,
    extension_um_to_distance_m, false_lock_coc_um, observe_inner_phase_anchor, observe_roi,
    pdaf_rect_norm, standard_coc_um, BatteryModel, LensPlant, ObserveParams, ROI_GRID_CELLS,
};
use crate::scene::{SceneFrame, LV_HEIGHT, LV_RGB_BYTES, LV_WIDTH};
use crate::sensor_shift::{
    SensorShiftCapability, SensorShiftMode, SensorShiftStage, ShiftProvenance,
};
use gr_af_core::{
    plan_canonical_near_via, reduce_masked_contrast, AfCommand, AfController, AfFrameRateTier,
    AfObservation, AfStatus, AfcFrameInput, AfcOpticalObs, BaselineAfController, BayesAfController,
    CameraProfile, ContinuousAfConfig, ContinuousAfServo, ControllerContext,
    CooperativeFusionInput, CooperativeFusionOutput, CooperativeOpticalFuser, CrossZonePhaseAnchor,
    FocusLimiter, FullPressSnapConfig, FullPressSnapInput, FullPressSnapResolver, FusionSource,
    IdlePowerMode, MaskWeights, OperatingMode, PhaseCellObs, PhaseDetectSpec, SizeDistanceBackup,
    Stage3FusionConfig, TrackStatus, TrackedSnapEstimate, WakeRestConfig, WakeRestDecision,
    WakeRestGate, WakeRestObs, WakeRestTarget, MAX_CROSS_ZONE_ANCHORS,
};
use gr_af_vision::decode::DecodeConfig;
use gr_af_vision::person_head::PersonHeadArena;
use gr_af_vision::tracker::{
    norm_f64_to_q16, q16_to_norm_f64, ClassicalMaskBackend, CrossZoneLink, EyeSide, FrameView,
    GyroSample, MaskEmbedHead, MaskEmbedOutput, MaskTrackBackend, PointQ16, RectQ16,
    SizeDistancePrior, SubjectTracker, TapRequest, TargetKind, TileMaskProjection, TrackState,
    TrackerConfig, TrackerOptics, TrackerOutput, MASK_HEAD_MAX_SRAM_BYTES,
};
use gr_af_vision::weights::OwnedPersonHeadWeights;

/// Optional runtime-loaded self-trained INT8 neural weights (`0` embedded blobs in Rust source).
pub struct VisionWeightsBank {
    person_head: Option<Box<OwnedPersonHeadWeights>>,
    person_arena: Box<PersonHeadArena>,
    mask_head_bytes: Vec<u8>,
    mask_head_scratch: Vec<i8>,
    mask_head_valid: bool,
}

impl Default for VisionWeightsBank {
    fn default() -> Self {
        Self::new()
    }
}

impl VisionWeightsBank {
    pub fn new() -> Self {
        Self {
            person_head: None,
            person_arena: Box::new(PersonHeadArena::new()),
            mask_head_bytes: Vec::new(),
            mask_head_scratch: Vec::new(),
            mask_head_valid: false,
        }
    }

    /// Validates and installs a `GRPHQ7` v1 `PersonHead-Nano` weight file fail-closed.
    pub fn load_person_head_q7(&mut self, bytes: &[u8]) -> bool {
        let mut owned = Box::new(OwnedPersonHeadWeights::new());
        if owned.load_from_q7_bytes(bytes).is_err() {
            return false;
        }
        if owned.as_weights().validate().is_err() {
            return false;
        }
        self.person_head = Some(owned);
        true
    }

    /// Validates and installs a signed-`s8` `GRMK` v1 [`MaskEmbedHead`] container fail-closed.
    pub fn load_mask_embed_grmk(&mut self, bytes: &[u8]) -> bool {
        let Ok(head) = MaskEmbedHead::from_bytes(bytes, MASK_HEAD_MAX_SRAM_BYTES) else {
            return false;
        };
        let scratch_len = head.scratch_len();
        self.mask_head_bytes = bytes.to_vec();
        self.mask_head_scratch.clear();
        self.mask_head_scratch.resize(scratch_len, 0);
        self.mask_head_valid = true;
        true
    }

    pub const fn has_person_head(&self) -> bool {
        self.person_head.is_some()
    }

    pub const fn has_mask_head(&self) -> bool {
        self.mask_head_valid
    }
}

/// The 8 named AF system presets plus `Custom` when modular toggles are mixed freely.
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum AfPreset {
    #[default]
    StockCamera = 0,
    ContrastOnly = 1,
    HybridPhase = 2,
    StockPlusMask = 3,
    UpgradedFocusLoopOnly = 4,
    FullWholeSystem = 5,
    FullWholeSystemSensorShift = 6,
    PerfectMaskCeiling = 7,
    Custom = 8,
}

impl AfPreset {
    pub const NAMED: [Self; 8] = [
        Self::StockCamera,
        Self::ContrastOnly,
        Self::HybridPhase,
        Self::StockPlusMask,
        Self::UpgradedFocusLoopOnly,
        Self::FullWholeSystem,
        Self::FullWholeSystemSensorShift,
        Self::PerfectMaskCeiling,
    ];

    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::StockCamera,
            1 => Self::ContrastOnly,
            2 => Self::HybridPhase,
            3 => Self::StockPlusMask,
            4 => Self::UpgradedFocusLoopOnly,
            5 => Self::FullWholeSystem,
            6 => Self::FullWholeSystemSensorShift,
            7 => Self::PerfectMaskCeiling,
            _ => Self::Custom,
        }
    }
}

/// Mask grid resolution (`16×16` fine, `8×8` medium, `4×4` coarse ISP sub-tiles).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum MaskGridSize {
    #[default]
    Grid16x16 = 16,
    Grid8x8 = 8,
    Grid4x4 = 4,
}

impl MaskGridSize {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            4 => Self::Grid4x4,
            8 => Self::Grid8x8,
            _ => Self::Grid16x16,
        }
    }

    pub const fn side(self) -> u8 {
        self as u8
    }
}

/// The 4 real-world camera shooting / focus modes (preserving wire IDs `0..=2` + `3 = Tracking`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ShootingMode {
    #[default]
    SingleShot = 0,
    Continuous = 1,
    FullPressSnap = 2,
    /// Continuous 3D subject, appearance re-ID, obstacle-masked, and depth-lead tracking mode.
    Tracking = 3,
}

impl ShootingMode {
    pub const ALL: [Self; 4] = [
        Self::SingleShot,
        Self::Continuous,
        Self::FullPressSnap,
        Self::Tracking,
    ];

    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Continuous,
            2 => Self::FullPressSnap,
            3 => Self::Tracking,
            _ => Self::SingleShot,
        }
    }

    /// True for continuous servo modes (`Continuous` and `Tracking`).
    pub const fn is_continuous_like(self) -> bool {
        matches!(self, Self::Continuous | Self::Tracking)
    }
}

/// The 4 idle/preview battery modes (3 battery-clean Stage-1 modes + `AlwaysOn` drain control).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum BatteryMode {
    #[default]
    ZeroIdleReturnHome = 0,
    RaiseToShoot = 1,
    ContinuousTrack = 2,
    AlwaysOn = 3,
}

impl BatteryMode {
    pub const ALL: [Self; 4] = [
        Self::ZeroIdleReturnHome,
        Self::RaiseToShoot,
        Self::ContinuousTrack,
        Self::AlwaysOn,
    ];

    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::RaiseToShoot,
            2 => Self::ContinuousTrack,
            3 => Self::AlwaysOn,
            _ => Self::ZeroIdleReturnHome,
        }
    }

    pub const fn to_idle_power_mode(self) -> IdlePowerMode {
        match self {
            Self::ZeroIdleReturnHome => IdlePowerMode::ZeroIdleReturnHome,
            Self::RaiseToShoot => IdlePowerMode::RaiseToShoot,
            Self::ContinuousTrack | Self::AlwaysOn => IdlePowerMode::ContinuousTrack,
        }
    }
}

/// Modular per-system autofocus mechanism configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AfSystemConfig {
    pub preset: AfPreset,
    pub tracking_enabled: bool,
    pub mask_grid: MaskGridSize,
    pub phase_enabled: bool,
    pub cross_zone_enabled: bool,
    pub contrast_dfd_enabled: bool,
    pub dark_stack_enabled: bool,
    pub anti_stripe_enabled: bool,
    pub sensor_shift: SensorShiftMode,
    /// Diagnostic-only ground-truth mask ceiling (`true` exclusively on `PerfectMaskCeiling`).
    pub oracle_mask: bool,
    /// Uses `BaselineAfController` stock focus loop (no canonical anti-backlash, mandatory wobble).
    pub stock_focus_loop: bool,
    /// Uses `BayesAfController` Bayesian focus loop (combined with Stage 3/4 when cooperative).
    pub cooperative_stages: bool,
}

impl AfSystemConfig {
    pub const fn for_preset(preset: AfPreset) -> Self {
        match preset {
            AfPreset::StockCamera => Self {
                preset,
                tracking_enabled: false,
                mask_grid: MaskGridSize::Grid16x16,
                phase_enabled: true,
                cross_zone_enabled: false,
                contrast_dfd_enabled: true,
                dark_stack_enabled: false,
                anti_stripe_enabled: false,
                sensor_shift: SensorShiftMode::Off,
                oracle_mask: false,
                stock_focus_loop: true,
                cooperative_stages: false,
            },
            AfPreset::ContrastOnly => Self {
                preset,
                tracking_enabled: false,
                mask_grid: MaskGridSize::Grid16x16,
                phase_enabled: false,
                cross_zone_enabled: false,
                contrast_dfd_enabled: true,
                dark_stack_enabled: false,
                anti_stripe_enabled: false,
                sensor_shift: SensorShiftMode::Off,
                oracle_mask: false,
                stock_focus_loop: true,
                cooperative_stages: false,
            },
            AfPreset::HybridPhase => Self {
                preset,
                tracking_enabled: false,
                mask_grid: MaskGridSize::Grid16x16,
                phase_enabled: true,
                cross_zone_enabled: false,
                contrast_dfd_enabled: true,
                dark_stack_enabled: false,
                anti_stripe_enabled: false,
                sensor_shift: SensorShiftMode::Off,
                oracle_mask: false,
                stock_focus_loop: false,
                cooperative_stages: true,
            },
            AfPreset::StockPlusMask => Self {
                preset,
                tracking_enabled: true,
                mask_grid: MaskGridSize::Grid16x16,
                phase_enabled: true,
                cross_zone_enabled: false,
                contrast_dfd_enabled: true,
                dark_stack_enabled: false,
                anti_stripe_enabled: false,
                sensor_shift: SensorShiftMode::Off,
                oracle_mask: false,
                stock_focus_loop: true,
                cooperative_stages: false,
            },
            AfPreset::UpgradedFocusLoopOnly => Self {
                preset,
                tracking_enabled: false,
                mask_grid: MaskGridSize::Grid16x16,
                phase_enabled: true,
                cross_zone_enabled: false,
                contrast_dfd_enabled: true,
                dark_stack_enabled: true,
                anti_stripe_enabled: true,
                sensor_shift: SensorShiftMode::Off,
                oracle_mask: false,
                stock_focus_loop: false,
                cooperative_stages: false,
            },
            AfPreset::FullWholeSystem => Self {
                preset,
                tracking_enabled: true,
                mask_grid: MaskGridSize::Grid16x16,
                phase_enabled: true,
                cross_zone_enabled: true,
                contrast_dfd_enabled: true,
                dark_stack_enabled: true,
                anti_stripe_enabled: true,
                sensor_shift: SensorShiftMode::Off,
                oracle_mask: false,
                stock_focus_loop: false,
                cooperative_stages: true,
            },
            AfPreset::FullWholeSystemSensorShift => Self {
                preset,
                tracking_enabled: true,
                mask_grid: MaskGridSize::Grid16x16,
                phase_enabled: true,
                cross_zone_enabled: true,
                contrast_dfd_enabled: true,
                dark_stack_enabled: true,
                anti_stripe_enabled: true,
                sensor_shift: SensorShiftMode::AxialVernierTrim,
                oracle_mask: false,
                stock_focus_loop: false,
                cooperative_stages: true,
            },
            AfPreset::PerfectMaskCeiling => Self {
                preset,
                tracking_enabled: true,
                mask_grid: MaskGridSize::Grid16x16,
                phase_enabled: true,
                cross_zone_enabled: true,
                contrast_dfd_enabled: true,
                dark_stack_enabled: true,
                anti_stripe_enabled: true,
                sensor_shift: SensorShiftMode::Off,
                oracle_mask: true,
                stock_focus_loop: false,
                cooperative_stages: true,
            },
            AfPreset::Custom => Self::for_preset(AfPreset::FullWholeSystem),
        }
    }

    /// Promotes to cooperative 4-stage execution and clears diagnostic `oracle_mask` whenever the
    /// user flips an individual modular switch manually.
    pub fn mark_custom_toggle(&mut self) {
        self.preset = AfPreset::Custom;
        self.oracle_mask = false;
        self.stock_focus_loop = false;
        self.cooperative_stages = true;
    }
}

/// Live focus badge state shown on each viewfinder.
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LockBadge {
    /// Idle/standby before half-press.
    #[default]
    Standby = 0,
    /// Actively acquiring focus.
    Focusing = 1,
    /// Green focus confirmation (AF-S lock, AF-C in-focus, or tracked snap lock).
    Locked = 2,
    /// Honest amber snap-distance / hyperfocal / unfocusable fallback.
    SnapFallback = 3,
    /// Red focus failure / timeout.
    Failed = 4,
    /// Active occlusion coasting holding subject distance behind a foreground obstacle.
    Coasting = 5,
}

/// Compact cross-zone anchor overlay point `(nx, ny, confidence)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct AnchorVisual {
    pub x: f32,
    pub y: f32,
    pub conf: f32,
}

/// One phase correlation peak (`z_um`, normalized score `0..1`, `chosen` vs rejected clutter/stripe).
#[derive(Debug, Clone, Copy, Default)]
pub struct PeakVisual {
    pub z_um: f32,
    pub score: f32,
    /// `1` = selected target peak, `2` = rejected obstacle/stripe peak, `0` = unused.
    pub role: u8,
}

/// Live Model & AF X-Ray telemetry populated on every frame directly from the real stages.
#[derive(Debug, Clone, Copy)]
pub struct SystemXRay {
    /// Stage-2 detector confidence (`0..1`) and 32-D embedding identity similarity (`-1..1`).
    pub det_confidence: f32,
    pub appearance_sim: f32,
    /// Stage-2 Kalman 2D image-plane velocity (`norm / s`).
    pub velocity_xy: [f32; 2],
    /// Elapsed occlusion-coast duration (`ms`, `0` when visible).
    pub occluded_ms: f32,
    /// Pinhole apparent-size coarse distance estimate & 1-sigma (`m`; `0` when inactive).
    pub size_est_m: f32,
    pub size_sigma_m: f32,
    /// Fraction of ROI cells weighted as clean subject vs. ignored obstacle (`0..1`).
    pub mask_subject_frac: f32,
    pub mask_obstacle_frac: f32,
    /// Dark multi-frame stack progress (`stack_k` of `stack_n`, `1/1` in daylight).
    pub stack_k: u8,
    pub stack_n: u8,
    /// Exposure telemetry: ISO, exposure time (`ms`), readout cadence (`fps`), and signal SNR (`dB`).
    pub iso: u32,
    pub exposure_ms: f32,
    pub readout_fps: f32,
    pub snr_db: f32,
    /// Current frame's AF + tracker compute time (`ms`, scaled to camera clock).
    pub frame_cpu_ms: f32,
    /// Stage-3/Bayes posterior focus belief (`z_um ± sigma_um`) for the focus-curve mini-plot.
    pub belief_z_um: f32,
    pub belief_sigma_um: f32,
    pub secondary_peak_mass: f32,
    /// Per-zone (`3×3` across ROI) signed phase defocus (`µm`, +near / -far) and confidence (`0..1`).
    pub zone_phase_defocus_um: [f32; 9],
    pub zone_phase_conf: [f32; 9],
    /// Up to 3 phase correlation peaks (chosen subject peak vs. rejected obstacle/stripe peaks).
    pub peaks: [PeakVisual; 3],
    /// Rolling 12-point observed contrast focus curve `(z_um, normalized_fv)` for the mini-plot.
    pub curve_z_um: [f32; 12],
    pub curve_fv: [f32; 12],
    pub curve_len: u8,
    pub curve_cursor: u8,
    /// Stage-4 AF-C state code (`0` idle, `1..5` `AfcState`) and decision reason code for the 1-line explainer.
    pub afc_state_code: u8,
    pub reason_code: u8,
}

impl Default for SystemXRay {
    fn default() -> Self {
        Self {
            det_confidence: 0.0,
            appearance_sim: 0.0,
            velocity_xy: [0.0, 0.0],
            occluded_ms: 0.0,
            size_est_m: 0.0,
            size_sigma_m: 0.0,
            mask_subject_frac: 1.0,
            mask_obstacle_frac: 0.0,
            stack_k: 1,
            stack_n: 1,
            iso: 100,
            exposure_ms: 16.6,
            readout_fps: 60.0,
            snr_db: 24.0,
            frame_cpu_ms: 0.0,
            belief_z_um: 0.0,
            belief_sigma_um: 0.0,
            secondary_peak_mass: 0.0,
            zone_phase_defocus_um: [0.0; 9],
            zone_phase_conf: [0.0; 9],
            peaks: [PeakVisual::default(); 3],
            curve_z_um: [0.0; 12],
            curve_fv: [0.0; 12],
            curve_len: 0,
            curve_cursor: 0,
            afc_state_code: 0,
            reason_code: 0,
        }
    }
}

impl SystemXRay {
    fn push_curve_sample(&mut self, z_um: f64, fv_hi: f64, noise_floor: f64) {
        let norm = (fv_hi / (fv_hi + noise_floor.max(0.5) * 4.5)).clamp(0.0, 1.0) as f32;
        let idx = (self.curve_cursor as usize) % 12;
        self.curve_z_um[idx] = z_um.clamp(0.0, 50_000.0) as f32;
        self.curve_fv[idx] = norm;
        self.curve_cursor = ((idx + 1) % 12) as u8;
        if self.curve_len < 12 {
            self.curve_len += 1;
        }
    }
}

struct DispatchCtx<'a> {
    profile: &'a CameraProfile,
    aperture_f: f64,
    shooting_mode: ShootingMode,
    scene: &'a SceneFrame,
    roi_obs: &'a crate::plant::RoiOpticalObs,
    coadd_frames: u8,
    dt_ms: f64,
    sub_ts_ms: f64,
}

struct HillClimbObs {
    fv_hi: f64,
    noise_floor: f64,
    canonical_seating: bool,
    continuous: bool,
    dt_ms: f64,
    sub_ts_ms: f64,
}

/// Strictly post-hoc live tracking retention & recovery audit accumulator.
///
/// Computed exclusively AFTER all causal vision, fusion, servo, and actuator outputs finish for
/// each tick — ZERO fields of [`TrackingAudit`] are ever read by any controller or tracker!
#[derive(Debug, Clone, Copy, Default)]
pub struct TrackingAudit {
    pub visible_frames: u32,
    pub held_frames: u32,
    pub sharp_frames: u32,
    pub drops: u32,
    pub swaps: u32,
    pub relock_count: u32,
    pub last_re_id_ms: Option<f64>,
    pub last_re_settle_ms: Option<f64>,
    relock_sum_ms: f64,
    pub live_err_cm: Option<f64>,
    err_sq_sum_m2: f64,
    err_samples: u32,
    settled_err_sq_sum_m2: f64,
    settled_err_samples: u32,
    /// `0=acquiring, 1=held+sharp, 2=held+soft, 3=coasting_occluded, 4=dropped, 5=swapped`.
    pub live_frame_state: u8,
    ever_held: bool,
    ever_settled: bool,
    prev_occluded: bool,
    in_drop: bool,
    off_streak: u8,
    on_streak: u8,
    in_swap: bool,
    swap_streak: u8,
    clear_swap_streak: u8,
    recovery_start_ms: Option<f64>,
    pending_re_id_ms: Option<f64>,
}

impl TrackingAudit {
    pub fn held_pct(&self) -> Option<f64> {
        (self.visible_frames > 0).then(|| {
            (100.0 * f64::from(self.held_frames) / f64::from(self.visible_frames)).clamp(0.0, 100.0)
        })
    }

    pub fn sharp_pct(&self) -> Option<f64> {
        (self.visible_frames > 0).then(|| {
            (100.0 * f64::from(self.sharp_frames) / f64::from(self.visible_frames))
                .clamp(0.0, 100.0)
        })
    }

    pub fn mean_relock_ms(&self) -> Option<f64> {
        (self.relock_count > 0).then(|| self.relock_sum_ms / f64::from(self.relock_count))
    }

    pub fn rms_err_cm(&self) -> Option<f64> {
        if self.settled_err_samples > 0 {
            Some(
                ((self.settled_err_sq_sum_m2 / f64::from(self.settled_err_samples)).sqrt() * 100.0)
                    .clamp(0.0, 2_500.0),
            )
        } else if self.err_samples > 0 {
            Some(
                ((self.err_sq_sum_m2 / f64::from(self.err_samples)).sqrt() * 100.0)
                    .clamp(0.0, 2_500.0),
            )
        } else {
            None
        }
    }
}

/// Complete per-system instance telemetry + physical plant state.
pub struct AfSystemInstance {
    pub cfg: AfSystemConfig,
    pub lens: LensPlant,
    pub shift: SensorShiftStage,
    wake_gate: WakeRestGate,
    tracker: SubjectTracker,
    tracker_fast_mode: bool,
    fuser: CooperativeOpticalFuser,
    servo: ContinuousAfServo,
    snap_resolver: FullPressSnapResolver,
    stock_ctrl: BaselineAfController,
    bayes_ctrl: Option<Box<BayesAfController>>,
    // Causal episode state:
    pub badge: LockBadge,
    pub terminal_status: Option<AfStatus>,
    /// Causal time from shared `t = 0` acquisition start to first valid target identification (`ms`).
    pub id_ms: Option<f64>,
    /// Physical time from shared `t = 0` acquisition start to settled optical focus plane (`ms`).
    pub settle_ms: Option<f64>,
    /// Alias kept synchronized with [`Self::settle_ms`] (physical focus settle time in `ms`).
    pub lock_time_ms: Option<f64>,
    pending_settle: bool,
    frame_arrival_ms: f64,
    pub(crate) stage2_id_cpu_ms: f64,
    last_settle_sub_ms: f64,
    /// Strictly causal unmasked contrast-zone center for systems without subject tracking in Tracking mode.
    stock_zone_center: [f64; 2],
    stock_zone_initialized: bool,
    /// Strictly post-hoc tracking retention & recovery audit (never read by causal control!).
    pub audit: TrackingAudit,
    s1_start_ms: f64,
    s1_was_active: bool,
    pub active_roi: [f64; 4],
    pub track_box: [f64; 4],
    pub person_box: Option<[f64; 4]>,
    pub track_id: u32,
    pub track_state: TrackState,
    pub target_kind_code: u8,
    pub fusion_source: FusionSource,
    pub wake_decision: WakeRestDecision,
    pub last_mask: MaskWeights,
    pub last_tile_proj: TileMaskProjection,
    pub anchors: [AnchorVisual; MAX_CROSS_ZONE_ANCHORS],
    pub anchor_count: u8,
    pub last_size_prior: SizeDistancePrior,
    pub last_cross_zone: CrossZoneLink,
    pub last_confidence: f64,
    pub roi_pdaf_fraction: f64,
    pub active_cpu_mj: f64,
    pub preview_event_mj: f64,
    pub post_macro_home_mj: f64,
    pub xray: SystemXRay,
    // Single-shot progress state:
    coadd_pending: u8,
    coadd_accum: u8,
    contrast_dir: i32,
    prev_contrast_fv: f64,
    prev_contrast_z: f64,
    contrast_drops: u8,
    contrast_steps: u8,
    dfd_jumps: u8,
    size_jumped: bool,
    best_contrast_fv: f64,
    best_contrast_z: f64,
    contrast_hold_fv: f64,
    contrast_drop_streak: u8,
    low_mod_frames: u8,
    min_contrast_fv: f64,
    max_contrast_fv: f64,
    last_good_fusion: Option<(CooperativeFusionOutput, f64)>,
    confirm_streak: u8,
    dither_hint: Option<(f64, f64, f64)>, // (target_z_um, sigma_um, conf)
    initial_true_defocus_um: f64,
    recorded_first_move: bool,
    pub wrong_way_first_step: bool,
    pub occluded_pole_grab: bool,
    pub tracking_dropped: bool,
    initial_track_id: u32,
    prev_frame_was_macro: bool,
    /// Last applied user tap sequence & coordinate (causal).
    applied_tap: Option<[f64; 2]>,
    applied_tap_seq: u32,
    /// True once AF-C has converged within critical half-DoF on the current focus episode/tap;
    /// cleared on every new tap/episode so fresh AF-C taps snap all the way to target before
    /// engaging the wider stationary anti-wobble deadband.
    afc_settled_once: bool,
}

/// Inputs for one synchronized per-frame tick (identical stimulus for System A & System B).
pub struct StepInput<'a> {
    pub profile: &'a CameraProfile,
    pub aperture_f: f64,
    pub capability: SensorShiftCapability,
    pub shooting_mode: ShootingMode,
    pub battery_mode: BatteryMode,
    pub scene: &'a SceneFrame,
    pub lv_rgb: &'a [u8; LV_RGB_BYTES],
    pub s1_active: bool,
    pub s2_trigger: bool,
    pub af_locked: bool,
    pub seed: u64,
    pub frame_idx: u64,
    pub use_neural_weights: bool,
    pub weights: &'a mut VisionWeightsBank,
}

impl AfSystemInstance {
    pub fn new(
        profile: &CameraProfile,
        aperture_f: f64,
        capability: SensorShiftCapability,
        cfg: AfSystemConfig,
        battery_mode: BatteryMode,
        start_z_um: f64,
        body_seed: u64,
    ) -> Self {
        let lens = LensPlant::new(profile, start_z_um, body_seed);
        let shift = SensorShiftStage::new(profile, cfg.sensor_shift, capability);
        let wake_cfg = WakeRestConfig::for_mode(battery_mode.to_idle_power_mode());
        let wake_gate = WakeRestGate::new(profile, wake_cfg);
        let mut trk_cfg = TrackerConfig::default();
        if let Ok(c) = trk_cfg.with_compute_envelope(profile.compute()) {
            trk_cfg = c;
        }
        let tracker = match SubjectTracker::new(trk_cfg) {
            Ok(t) => t,
            Err(_) => match SubjectTracker::new(TrackerConfig::default()) {
                Ok(t) => t,
                Err(_) => unreachable!("default TrackerConfig is always valid"),
            },
        };
        let mut s3_cfg = Stage3FusionConfig::balanced();
        if !cfg.anti_stripe_enabled {
            s3_cfg.max_secondary_peak_mass = 0.95;
        }
        let mut fuser = CooperativeOpticalFuser::new(profile, s3_cfg);
        fuser.reset_episode(0.0, profile.lens.macro_stroke_um().max(500.0));
        let servo = ContinuousAfServo::new(profile, ContinuousAfConfig::balanced());
        let snap_resolver = FullPressSnapResolver::new(FullPressSnapConfig::balanced());

        let mut ctx = ControllerContext::new(profile)
            .with_aperture(aperture_f)
            .with_operating_mode(OperatingMode::Balanced);
        ctx.macro_mode = start_z_um > profile.lens.normal_stroke_um() * 0.72;

        let mut stock_ctrl = BaselineAfController::new();
        if cfg.stock_focus_loop {
            stock_ctrl.reset(&ctx);
        }
        let bayes_ctrl = if !cfg.stock_focus_loop && !cfg.cooperative_stages {
            let mut b = Box::new(BayesAfController::for_mode(
                profile,
                OperatingMode::Balanced,
            ));
            b.reset(&ctx);
            Some(b)
        } else {
            None
        };

        let full_mask = MaskWeights::fine_16x16([255u8; ROI_GRID_CELLS], [0u8; ROI_GRID_CELLS]);
        Self {
            cfg,
            lens,
            shift,
            wake_gate,
            tracker,
            tracker_fast_mode: false,
            fuser,
            servo,
            snap_resolver,
            stock_ctrl,
            bayes_ctrl,
            badge: LockBadge::Standby,
            terminal_status: None,
            id_ms: None,
            settle_ms: None,
            lock_time_ms: None,
            pending_settle: false,
            frame_arrival_ms: 0.0,
            stage2_id_cpu_ms: 0.0,
            last_settle_sub_ms: 0.0,
            stock_zone_center: [0.50, 0.40],
            stock_zone_initialized: false,
            audit: TrackingAudit::default(),
            s1_start_ms: 0.0,
            s1_was_active: false,
            active_roi: [0.36, 0.24, 0.64, 0.56],
            track_box: [0.36, 0.24, 0.64, 0.56],
            person_box: None,
            track_id: 0,
            track_state: TrackState::Searching,
            target_kind_code: 0,
            fusion_source: FusionSource::Uninformative,
            wake_decision: WakeRestDecision::Asleep,
            last_mask: full_mask,
            last_tile_proj: TileMaskProjection::empty(16, 16),
            anchors: [AnchorVisual::default(); MAX_CROSS_ZONE_ANCHORS],
            anchor_count: 0,
            last_size_prior: SizeDistancePrior::default(),
            last_cross_zone: CrossZoneLink::default(),
            last_confidence: 0.0,
            roi_pdaf_fraction: 0.0,
            active_cpu_mj: 0.0,
            preview_event_mj: 0.0,
            post_macro_home_mj: 0.0,
            xray: SystemXRay::default(),
            coadd_pending: 1,
            coadd_accum: 0,
            contrast_dir: 1,
            prev_contrast_fv: 0.0,
            prev_contrast_z: start_z_um,
            contrast_drops: 0,
            contrast_steps: 0,
            dfd_jumps: 0,
            size_jumped: false,
            best_contrast_fv: 0.0,
            best_contrast_z: start_z_um,
            contrast_hold_fv: 0.0,
            contrast_drop_streak: 0,
            low_mod_frames: 0,
            min_contrast_fv: f64::INFINITY,
            max_contrast_fv: 0.0,
            last_good_fusion: None,
            confirm_streak: 0,
            dither_hint: None,
            initial_true_defocus_um: 0.0,
            recorded_first_move: false,
            wrong_way_first_step: false,
            occluded_pole_grab: false,
            tracking_dropped: false,
            initial_track_id: 0,
            prev_frame_was_macro: start_z_um > profile.lens.normal_stroke_um() * 0.62,
            applied_tap: None,
            applied_tap_seq: 0,
            afc_settled_once: false,
        }
    }

    /// Re-arms half-press focus acquisition from the current physical lens position, flushing all
    /// stale cross-episode / cross-tap servo, fusion, dither, and contrast-search state.
    pub fn restart_focus(&mut self, profile: &CameraProfile, aperture_f: f64, now_ms: f64) {
        let cur_z = self.effective_z_um();
        self.terminal_status = None;
        self.id_ms = None;
        self.settle_ms = None;
        self.lock_time_ms = None;
        self.pending_settle = false;
        self.frame_arrival_ms = 0.0;
        self.stage2_id_cpu_ms = 0.0;
        self.last_settle_sub_ms = 0.0;
        self.stock_zone_initialized = false;
        self.afc_settled_once = false;
        self.badge = LockBadge::Focusing;
        self.s1_start_ms = now_ms;
        self.s1_was_active = true;
        self.coadd_pending = 1;
        self.coadd_accum = 0;
        self.contrast_dir = 1;
        self.prev_contrast_fv = 0.0;
        self.prev_contrast_z = cur_z;
        self.contrast_drops = 0;
        self.contrast_steps = 0;
        self.dfd_jumps = 0;
        self.size_jumped = false;
        self.best_contrast_fv = 0.0;
        self.best_contrast_z = cur_z;
        self.contrast_hold_fv = 0.0;
        self.contrast_drop_streak = 0;
        self.low_mod_frames = 0;
        self.min_contrast_fv = f64::INFINITY;
        self.max_contrast_fv = 0.0;
        self.last_good_fusion = None;
        self.confirm_streak = 0;
        self.dither_hint = None;
        self.recorded_first_move = false;
        self.wrong_way_first_step = false;
        self.xray.curve_len = 0;
        self.xray.curve_cursor = 0;
        self.xray.velocity_xy = [0.0, 0.0];
        self.shift.recenter_axial(16.67);
        self.servo = ContinuousAfServo::new(profile, ContinuousAfConfig::balanced());
        self.fuser
            .reset_episode(0.0, profile.lens.macro_stroke_um().max(500.0));
        let mut ctx = ControllerContext::new(profile)
            .with_aperture(aperture_f)
            .with_operating_mode(OperatingMode::Balanced);
        ctx.macro_mode = true;
        self.stock_ctrl.reset(&ctx);
        if let Some(ref mut b) = self.bayes_ctrl {
            b.reset(&ctx);
        }
    }

    /// Resets the post-hoc live Tracking HUD session counters (e.g. on a fresh user tap or Auto).
    pub fn reset_tracking_audit(&mut self) {
        self.audit = TrackingAudit::default();
        self.stock_zone_initialized = false;
    }

    /// True once both main lens actuator and axial sensor-shift stage have physically arrived.
    #[inline]
    pub fn is_optically_arrived(&self) -> bool {
        !self.lens.is_in_transit() && !self.shift.is_axial_in_transit()
    }

    /// True when the system holds a genuine causal target identification (`Eye`/`Face`/`Head`/
    /// `Person` or classified `LandmarkTap`/`SpotTap` with a non-empty valid subject mask).
    #[inline]
    pub fn has_valid_causal_target_id(&self) -> bool {
        if !(self.cfg.tracking_enabled || self.cfg.oracle_mask) {
            return false;
        }
        if !matches!(self.track_state, TrackState::Locked | TrackState::Reframed) {
            return false;
        }
        if !(1..=6).contains(&self.target_kind_code) {
            return false;
        }
        let active_cells = self
            .last_mask
            .subject_weight
            .iter()
            .zip(self.last_mask.obstacle_ignore.iter())
            .filter(|(&s, &o)| s >= 80 && s >= o)
            .count();
        active_cells >= 4
    }

    fn latch_settle_at(&mut self, raw_ms: f64) {
        if self.settle_ms.is_some() || !raw_ms.is_finite() {
            return;
        }
        // Physical focus settle can never precede causal target identification (`0 < id_ms <= settle_ms`).
        let floor = self.id_ms.map_or(0.5, |tid| tid.max(0.2));
        let t = raw_ms.max(floor);
        self.settle_ms = Some(t);
        self.lock_time_ms = Some(t);
        self.pending_settle = false;
    }

    /// Latches `settle_ms` immediately if both lens & sensor-shift have physically arrived at the
    /// settled plane, or arms `pending_settle` to latch on the exact tick physical transit finishes.
    fn request_settle(&mut self, sub_ts_ms: f64, sub_dt_ms: f64, instant_snap: bool) {
        if self.settle_ms.is_some() {
            return;
        }
        if !self.is_optically_arrived() {
            self.pending_settle = true;
            return;
        }
        let elapsed = (sub_ts_ms - self.s1_start_ms).max(0.0);
        let stage34_ms = (f64::from(self.xray.frame_cpu_ms) - self.stage2_id_cpu_ms).max(0.18);
        let coil_ms = self.shift.last_axial_move_ms.max(0.0);
        let motor_ms = self.lens.last_step_drive_ms.max(0.0);
        let within_sub = if instant_snap {
            // Zero-search full-press snap with no lens slew: arrival + compute + axial coil snap.
            (self.frame_arrival_ms + self.stage2_id_cpu_ms + stage34_ms + coil_ms)
                .max(motor_ms)
                .clamp(0.8, sub_dt_ms)
        } else {
            // Closed-loop AF confirmation integrates the optical sub-frame while bounding below
            // by causal arrival + compute + full axial voice-coil / lens motor drive within it.
            sub_dt_ms
                .max(self.frame_arrival_ms + self.stage2_id_cpu_ms + stage34_ms + coil_ms)
                .max(motor_ms)
        };
        self.last_settle_sub_ms = within_sub;
        let min_after_id = self.id_ms.map_or(0.5, |tid| tid + stage34_ms + coil_ms);
        self.latch_settle_at((elapsed + within_sub).max(min_after_id));
    }

    /// Checks whether an armed in-flight `pending_settle` move completed during the preceding
    /// actuator advance starting at `sub_start_ms`, latching exact physical transit completion.
    fn poll_pending_settle(&mut self, sub_start_ms: f64) {
        if !self.pending_settle || self.settle_ms.is_some() {
            return;
        }
        if self.is_optically_arrived() {
            let elapsed = (sub_start_ms - self.s1_start_ms).max(0.0);
            let arrival_in_sub = self
                .lens
                .last_step_drive_ms
                .max(self.shift.last_axial_move_ms)
                .max(0.2);
            self.last_settle_sub_ms = arrival_in_sub;
            self.latch_settle_at(elapsed + arrival_in_sub);
            if let Some(st) = self.terminal_status {
                self.badge = status_to_badge(st);
            }
        }
    }

    fn ensure_tracker_mode(&mut self, profile: &CameraProfile, tracking_mode: bool) {
        if self.tracker_fast_mode == tracking_mode {
            return;
        }
        self.tracker_fast_mode = tracking_mode;
        let mut cfg = TrackerConfig::default();
        if tracking_mode {
            // Dedicated Tracking mode: 30 Hz causal candidate association + 60 Hz Kalman/gyro
            // prediction, 950 ms solid-pillar occlusion coasting, and stricter crowd re-ID gates
            // (all extra compute cycles billed honestly via `out.cost`!).
            cfg.detect_interval_us = 33_333;
            cfg.event_gated_skip = false;
            cfg.max_coast_ms = 950;
            cfg.occlusion_sim_thr_q15 = 14_500;
            cfg.reacquire_sim_thr_q15 = 18_000;
        }
        if let Ok(c) = cfg.with_compute_envelope(profile.compute()) {
            cfg = c;
        }
        if let Ok(t) = SubjectTracker::new(cfg) {
            self.tracker = t;
            self.applied_tap = None;
            self.applied_tap_seq = 0;
        }
    }

    /// 100% causal unmasked contrast-zone follower for stock cameras (`!tracking_enabled`) in
    /// `Tracking` mode (and `Continuous` on dynamic scenes): zero `scene.*` ground-truth reads,
    /// zero semantic face/eye detector, zero appearance re-ID, and zero obstacle mask.
    fn step_causal_stock_zone(&mut self, scene: &SceneFrame, lv_rgb: &[u8; LV_RGB_BYTES]) {
        let tap_changed =
            self.applied_tap_seq != scene.tap_seq || self.applied_tap != scene.user_tap;
        if tap_changed {
            self.applied_tap_seq = scene.tap_seq;
            self.applied_tap = scene.user_tap;
            self.stock_zone_center = scene.user_tap.unwrap_or([0.50, 0.40]);
            self.stock_zone_initialized = true;
        } else if !self.stock_zone_initialized {
            self.stock_zone_center = scene.user_tap.unwrap_or([0.50, 0.40]);
            self.stock_zone_initialized = true;
        }
        // Sample 5×5 neighborhood high-frequency contrast on raw `128×96` RGB (pure edge energy:
        // naturally follows a lone walker slowly, lags fast sprints, and grabs high-contrast
        // foreground pillars, fences, crossing passersby, and bright cafe lights).
        let [cx, cy] = self.stock_zone_center;
        let mut best_xy = [cx, cy];
        let mut best_score = -1.0_f64;
        for dy_i in -2..=2_i32 {
            for dx_i in -2..=2_i32 {
                let px = (cx + f64::from(dx_i) * 0.028).clamp(0.12, 0.88);
                let py = (cy + f64::from(dy_i) * 0.022).clamp(0.14, 0.86);
                let edge = sample_rgb_patch_contrast(lv_rgb, px, py, 0.075, 0.09);
                // Mild center-stay inertia unless a stronger local edge sits nearby.
                let dist_pen = 0.035 * f64::from(dx_i * dx_i + dy_i * dy_i).sqrt();
                let score = edge - dist_pen;
                if score > best_score {
                    best_score = score;
                    best_xy = [px, py];
                }
            }
        }
        if best_score > 0.08 {
            let step_x = (best_xy[0] - cx).clamp(-0.0085, 0.0085);
            let step_y = (best_xy[1] - cy).clamp(-0.007, 0.007);
            self.stock_zone_center = [
                (cx + step_x).clamp(0.12, 0.88),
                (cy + step_y).clamp(0.14, 0.86),
            ];
        }
    }

    /// Effective combined back-focus extension (`µm` = true lens optical + axial sensor shift).
    pub fn effective_z_um(&self) -> f64 {
        (self.lens.true_lens_z_um() + self.shift.z_um).max(0.0)
    }

    /// Effective focused subject distance (`m`).
    pub fn focused_distance_m(&self, profile: &CameraProfile, aperture_f: f64) -> f64 {
        extension_um_to_distance_m(profile, aperture_f, self.effective_z_um())
    }

    /// Blur circle diameter (`µm`) and normalized sharpness `[0, 1]` on a plane at `distance_m`.
    pub fn plane_blur_and_sharpness(
        &self,
        profile: &CameraProfile,
        aperture_f: f64,
        distance_m: f64,
    ) -> (f64, f64) {
        let z_plane = distance_m_to_extension_um(profile, aperture_f, distance_m);
        let defocus = (self.effective_z_um() - z_plane).abs();
        let coc_um = profile.lens.coc_diameter_um(defocus, aperture_f);
        (coc_um, coc_to_sharpness(profile, coc_um))
    }

    /// Total energy per photo (`mJ`) and estimated CIPA battery shots/charge.
    pub fn energy_and_battery(
        &self,
        profile: &CameraProfile,
        battery_mode: BatteryMode,
    ) -> (f64, f64, f64) {
        let bat = BatteryModel::for_profile(profile);
        let vernier = matches!(self.shift.active_mode, SensorShiftMode::AxialVernierTrim);
        let idle_mj = bat.inter_shot_idle_mj(
            profile,
            battery_mode as u8,
            self.cfg.tracking_enabled,
            vernier,
            self.post_macro_home_mj + self.preview_event_mj,
        );
        let active_mj = self.lens.motor_energy_mj + self.active_cpu_mj + self.shift.coil_energy_mj;
        let total_mj = active_mj + idle_mj;
        let shots = bat.estimate_shots_per_charge(total_mj);
        (total_mj, idle_mj, shots)
    }

    pub const fn shift_provenance(&self) -> ShiftProvenance {
        self.shift.provenance
    }

    pub fn total_safety_violations(&self) -> u32 {
        self.lens.safety_violations
            + self.lens.slew_violations
            + self.shift.stroke_violations
            + self.shift.slew_violations
            + self.shift.duty_violations
    }

    /// Advances one causal frame (Stage 1 -> Stage 2 -> Stage 3 -> Stage 4 + physical actuators).
    pub fn step(&mut self, mut inp: StepInput<'_>) {
        let profile = inp.profile;
        let scene = inp.scene;
        let dt_ms = scene.frame_dt_ms.clamp(2.0, 150.0);

        // Advance physical main-lens actuator along any pending command first (preserve the
        // lock-frame chip latency readout once a single-shot acquisition has finished).
        let already_done =
            matches!(inp.shooting_mode, ShootingMode::SingleShot) && self.terminal_status.is_some();
        if !already_done {
            self.xray.frame_cpu_ms = 0.0;
            self.stage2_id_cpu_ms = 0.0;
        }
        let is_fast_cdaf = matches!(profile.body.phase_detect, PhaseDetectSpec::None)
            && profile.body.sensor.max_contrast_rate_hz >= 200.0
            && inp.s1_active
            && !inp.af_locked
            && !already_done
            && !matches!(inp.shooting_mode, ShootingMode::FullPressSnap);
        let sub_n: usize = if is_fast_cdaf {
            let exp_ms_est =
                (16.6 * 2.0_f64.powf(((4.0 - scene.ev) * 0.45).clamp(-3.0, 3.0))).clamp(1.0, 133.0);
            let max_fps = profile.body.sensor.max_contrast_rate_hz.clamp(60.0, 240.0);
            let fps_est = (1_000.0 / exp_ms_est.max(1_000.0 / max_fps)).clamp(7.5, max_fps);
            ((fps_est / 60.0).floor() as usize).clamp(1, 4)
        } else {
            1
        };
        let sub_dt_ms = dt_ms / (sub_n as f64);

        // Causal sensor binned-AF arrival latency (`ms`) from readout rate & light-limited exposure.
        if !already_done {
            let max_lv_fps = if matches!(profile.body.phase_detect, PhaseDetectSpec::None) {
                profile.body.sensor.max_contrast_rate_hz.clamp(60.0, 240.0)
            } else {
                profile.body.sensor.live_view_rate_hz.clamp(60.0, 120.0)
            };
            let min_frame_ms = 1_000.0 / max_lv_fps;
            let ev_eff = scene.ev - 2.0 * (inp.aperture_f.max(0.7) / 2.8).log2();
            let exp_est_ms = if matches!(profile.body.phase_detect, PhaseDetectSpec::None) {
                (16.6 * 2.0_f64.powf(((4.0 - scene.ev) * 0.45).clamp(-3.0, 3.0))).clamp(1.0, 133.0)
            } else {
                AfFrameRateTier::from_ev(ev_eff)
                    .frame_dt_ms()
                    .clamp(min_frame_ms, 133.0)
            };
            let base_slice = (min_frame_ms * 0.25).max(0.8);
            let dim_extra = if exp_est_ms > min_frame_ms * 1.15 {
                0.28 * (exp_est_ms - min_frame_ms)
            } else {
                0.0
            };
            self.frame_arrival_ms = (base_slice + dim_extra).clamp(0.8, dt_ms * 0.82);
        }

        let prev_opt_z = self.lens.true_lens_z_um() + self.shift.z_um;
        self.lens.advance(profile, sub_dt_ms);
        self.shift.advance_pending_axial(sub_dt_ms);
        self.poll_pending_settle(scene.timestamp_ms);

        // Synchronize WakeRestGate mode with user battery selector.
        let desired_idle = inp.battery_mode.to_idle_power_mode();
        if self.wake_gate.mode() != desired_idle {
            self.wake_gate.set_mode(desired_idle);
        }

        // Detect rising half-press edge (evaluation-only `initial_true_defocus_um` stored purely
        // for the wrong-way-first-step audit metric, NEVER read by any control branch!).
        let af_active = inp.s1_active || inp.s2_trigger;
        if af_active && !self.s1_was_active {
            self.s1_was_active = true;
            self.s1_start_ms = scene.timestamp_ms;
            self.id_ms = None;
            self.settle_ms = None;
            self.lock_time_ms = None;
            self.pending_settle = false;
            self.recorded_first_move = false;
            self.wrong_way_first_step = false;
            let eval_d = scene.eval_target().1.distance_m;
            let z_subj_eval = distance_m_to_extension_um(profile, inp.aperture_f, eval_d);
            self.initial_true_defocus_um = z_subj_eval - self.effective_z_um();
            if self.terminal_status.is_none() {
                self.badge = LockBadge::Focusing;
            }
        } else if !af_active && self.s1_was_active {
            self.s1_was_active = false;
        }

        // Record first-move direction accuracy (strictly post-hoc evaluation counter).
        if af_active && !self.recorded_first_move {
            let moved_um = (self.lens.true_lens_z_um() - (prev_opt_z - self.shift.z_um)).abs();
            if moved_um > profile.lens.critical_half_dof_um(inp.aperture_f).max(8.0) * 0.7 {
                self.recorded_first_move = true;
                if self.initial_true_defocus_um.abs() > 45.0 {
                    let lens_delta = self.lens.true_lens_z_um() - (prev_opt_z - self.shift.z_um);
                    if lens_delta * self.initial_true_defocus_um < 0.0 {
                        self.wrong_way_first_step = true;
                    }
                }
            }
        }

        // --- Stage 1: Idle / Preview Wake-Rest Gate when shutter is NOT pressed ---
        if !af_active {
            self.step_idle_preview(&inp, dt_ms);
            return;
        }

        // --- Focus Lock (AF-L) & Single-Shot (AF-S) Post-Lock Freeze ---
        // Freeze the locked AF frame, mask, velocity, and per-shot compute billing once AF-S
        // reaches a terminal decision (or while user holds Focus Lock to recompose), matching real
        // production camera behavior with zero post-lock reticle drift or energy creep.
        if inp.af_locked || (already_done && !inp.s2_trigger) {
            // Update live-view exposure/ISO readout when f/ or light changes while focus stays locked.
            let ev_eff = scene.ev - 2.0 * (inp.aperture_f.max(0.7) / 2.8).log2();
            let exp_ms = if matches!(profile.body.phase_detect, PhaseDetectSpec::None) {
                (16.6 * 2.0_f64.powf(((4.0 - scene.ev) * 0.45).clamp(-3.0, 3.0))).clamp(1.0, 133.0)
            } else {
                AfFrameRateTier::from_ev(ev_eff)
                    .frame_dt_ms()
                    .clamp(4.0, 133.0)
            };
            let raw_iso = (100.0 * 2.0_f64.powf((9.0 - ev_eff).clamp(0.0, 9.0)))
                .clamp(profile.body.sensor.base_iso, profile.body.sensor.max_iso);
            self.xray.iso = ((raw_iso / 50.0).round() * 50.0).clamp(100.0, 51_200.0) as u32;
            self.xray.exposure_ms = exp_ms as f32;
            let max_fps = if matches!(profile.body.phase_detect, PhaseDetectSpec::None) {
                profile.body.sensor.max_contrast_rate_hz.clamp(60.0, 240.0)
            } else {
                profile.body.sensor.live_view_rate_hz.clamp(60.0, 120.0)
            };
            self.xray.readout_fps =
                (1_000.0 / exp_ms.max(1_000.0 / max_fps)).clamp(7.5, max_fps) as f32;
            self.xray.velocity_xy = [0.0, 0.0];
            self.shift.freeze_post_lock();
            return;
        }

        // Active lateral X-Y IBIS step (stabilization + half-pixel quadrature probe + coil billing).
        let tier = AfFrameRateTier::from_ev(scene.ev);
        let exp_ms = tier.frame_dt_ms().clamp(4.0, 133.0);
        self.shift
            .step_lateral(scene.gyro_rad_s, exp_ms, dt_ms, true);

        // --- Stage 2: Subject / Eye / Obstacle Mask & Sticky ID Tracker (causal 128×96 RGB) ---
        let mut tracker_out: Option<TrackerOutput> = None;
        if self.cfg.tracking_enabled {
            self.ensure_tracker_mode(profile, matches!(inp.shooting_mode, ShootingMode::Tracking));
            let cpu_before = f64::from(self.xray.frame_cpu_ms);
            if let Some(out) = self.run_stage2_tracker(&mut inp, dt_ms) {
                tracker_out = Some(out);
            }
            self.stage2_id_cpu_ms = (f64::from(self.xray.frame_cpu_ms) - cpu_before).max(0.05);
        } else {
            // Unmasked systems have no semantic eye/face detector, appearance re-ID, or obstacle
            // mask: in Tracking mode run a 100% causal unmasked local contrast-zone follower (`0`
            // ground-truth reads, `0` scene-kind switches!); otherwise use the photographer's
            // placed focus box or touch coordinate.
            let center = if matches!(inp.shooting_mode, ShootingMode::Tracking) {
                self.step_causal_stock_zone(scene, inp.lv_rgb);
                self.stock_zone_center
            } else {
                scene.user_tap.unwrap_or(scene.subject_xy)
            };
            self.active_roi = roi_around(center[0], center[1], 0.24, 0.28);
            self.track_box = self.active_roi;
            self.person_box = None;
            self.track_id = 0;
            self.track_state = TrackState::Searching;
            self.target_kind_code = 0;
            self.anchor_count = 0;
            self.last_cross_zone = CrossZoneLink::default();
            self.last_size_prior = SizeDistancePrior::default();
            self.last_mask =
                MaskWeights::fine_16x16([255u8; ROI_GRID_CELLS], [0u8; ROI_GRID_CELLS]);
            self.xray.det_confidence = 0.0;
            self.xray.appearance_sim = 0.0;
            self.xray.velocity_xy = [0.0, 0.0];
            self.xray.occluded_ms = 0.0;
            self.xray.size_est_m = 0.0;
            self.xray.size_sigma_m = 0.0;
            self.bill_cpu_us(profile, 180.0);
        }

        // Diagnostic-only Perfect-Mask Ceiling (explicitly flagged, still uses noisy optics only).
        if self.cfg.oracle_mask {
            let at = scene.audit_target();
            self.active_roi = pad_box(at.face_box, 0.035);
            self.track_box = at.face_box;
            self.last_mask =
                diagnostic_oracle_mask(scene, self.active_roi, self.cfg.mask_grid.side());
            if at.occluded {
                self.track_state = TrackState::CoastingOccluded;
            } else if !at.unfocusable {
                if self.track_id == 0 {
                    self.track_id = 1;
                }
                self.track_state = TrackState::Locked;
                if self.target_kind_code == 0 {
                    self.target_kind_code = if at.is_person { 3 } else { 6 };
                }
            }
        }

        // Latch causal target-ID latency `id_ms` on the first frame after shared `t = 0` that
        // establishes a genuine semantic or classified tap identification with valid mask.
        // Do not latch post-hoc after a completed `FullPressSnap` (which already fired with `ID —`
        // and its locked physical `settle_ms`).
        let snap_already_fired = matches!(inp.shooting_mode, ShootingMode::FullPressSnap)
            && self.terminal_status.is_some()
            && !inp.s2_trigger;
        if !snap_already_fired && self.id_ms.is_none() && self.has_valid_causal_target_id() {
            let elapsed_start = (scene.timestamp_ms - self.s1_start_ms).max(0.0);
            let id_within = (self.frame_arrival_ms + self.stage2_id_cpu_ms).clamp(0.4, dt_ms);
            let tid = elapsed_start + id_within;
            self.id_ms = Some(tid);
            // If an earlier searching-box frame had settled on the background before the subject
            // was identified, re-arm `settle_ms` so it strictly measures physical settle ON the
            // identified target (`0 < id_ms <= settle_ms` invariant).
            if self.settle_ms.is_some_and(|st| st < tid) {
                self.settle_ms = None;
                self.lock_time_ms = None;
                self.pending_settle = false;
            }
        }

        // Multi-frame dark stacking schedule when dim and steady (stabilized by LateralIbis!).
        let omega = scene.gyro_rad_s[0].hypot(scene.gyro_rad_s[1]);
        let eff_omega = omega * self.shift.gyro_smear_factor(scene.gyro_rad_s, exp_ms);
        let coadd_frames = if self.cfg.dark_stack_enabled && scene.ev <= 2.2 && eff_omega < 0.35 {
            if scene.ev <= -1.0 {
                4
            } else {
                2
            }
        } else {
            1
        };

        // Causal noisy optical observation + Stage 3+4 dispatch (supports 240 Hz sub-ticks on
        // fast contrast-only bodies without altering 60 Hz display/tracker cadence).
        for sub_i in 0..sub_n {
            let sub_ts_ms = scene.timestamp_ms + (sub_i as f64) * sub_dt_ms;
            if sub_i > 0 {
                self.lens.advance(profile, sub_dt_ms);
                self.shift.advance_pending_axial(sub_dt_ms);
                self.poll_pending_settle(sub_ts_ms);
                if matches!(
                    inp.shooting_mode,
                    ShootingMode::SingleShot | ShootingMode::FullPressSnap
                ) && self.terminal_status.is_some()
                {
                    // Keep stepping remaining 240 Hz sub-ticks so in-flight `MoveAndFinish` and
                    // axial coil slews physically advance and latch exact sub-frame `settle_ms`.
                    continue;
                }
            }
            let obs_frame_idx = if sub_n > 1 {
                inp.frame_idx.wrapping_mul(4).wrapping_add(sub_i as u64)
            } else {
                inp.frame_idx
            };
            let mut roi_obs = {
                let obs_params = ObserveParams {
                    profile,
                    aperture_f: inp.aperture_f,
                    scene,
                    effective_z_um: self.effective_z_um(),
                    roi: self.active_roi,
                    shift: &self.shift,
                    coadd_frames,
                    seed: inp.seed,
                    frame_idx: obs_frame_idx,
                };
                observe_roi(&obs_params)
            };
            self.roi_pdaf_fraction = if self.cfg.phase_enabled {
                roi_obs.roi_pdaf_fraction
            } else {
                0.0
            };
            if !self.cfg.phase_enabled {
                roi_obs.pdaf_zones.clear();
                roi_obs.multi_peak = None;
                roi_obs.phase_cells.fill(PhaseCellObs::INVALID);
            }

            // Populate live optical & mask X-Ray diagnostics (strictly causal observables!).
            self.populate_optical_xray(profile, &roi_obs, coadd_frames);

            let obs_params = ObserveParams {
                profile,
                aperture_f: inp.aperture_f,
                scene,
                effective_z_um: self.effective_z_um(),
                roi: self.active_roi,
                shift: &self.shift,
                coadd_frames,
                seed: inp.seed,
                frame_idx: obs_frame_idx,
            };

            // Sample causal inner-zone phase at Stage-2 CrossZoneLink anchors when enabled.
            let mut cz_anchors =
                [CrossZonePhaseAnchor::new(0.0, 999.0, 0.0, 1.0, 0.0); MAX_CROSS_ZONE_ANCHORS];
            let mut cz_len = 0usize;
            if sub_i == 0 {
                self.anchor_count = 0;
                if self.cfg.phase_enabled && self.cfg.cross_zone_enabled {
                    if let Some(ref to) = tracker_out {
                        for (slot, anc) in to.cross_zone.as_slice().iter().enumerate() {
                            if cz_len >= MAX_CROSS_ZONE_ANCHORS {
                                break;
                            }
                            let ax = q16_to_norm_f64(anc.center.x_q16);
                            let ay = q16_to_norm_f64(anc.center.y_q16);
                            if let Some((def_um, sig_um)) =
                                observe_inner_phase_anchor(&obs_params, ax, ay, slot as u64)
                            {
                                let conf = f64::from(anc.same_object_conf()).clamp(0.0, 1.0);
                                let depth_ratio =
                                    f64::from(anc.expected_depth_ratio_q15) / 32_768.0;
                                let ang = f64::from(anc.angular_offset_rad());
                                cz_anchors[cz_len] = CrossZonePhaseAnchor::new(
                                    def_um,
                                    sig_um,
                                    conf,
                                    depth_ratio.clamp(0.7, 1.4),
                                    ang,
                                );
                                self.anchors[cz_len] = AnchorVisual {
                                    x: ax as f32,
                                    y: ay as f32,
                                    conf: conf as f32,
                                };
                                cz_len += 1;
                            }
                        }
                    }
                    if cz_len == 0
                        && roi_obs.roi_pdaf_fraction < 0.25
                        && matches!(self.track_state, TrackState::Locked | TrackState::Reframed)
                    {
                        if let (Some(pb), Some(pdr)) = (self.person_box, pdaf_rect_norm(profile)) {
                            let ix0 = pb[0].max(pdr[0] + 0.015);
                            let iy0 = pb[1].max(pdr[1] + 0.015);
                            let ix1 = pb[2].min(pdr[2] - 0.015);
                            let iy1 = pb[3].min(pdr[3] - 0.015);
                            if ix1 > ix0 + 0.02 && iy1 > iy0 + 0.02 {
                                let ax = 0.5 * (ix0 + ix1);
                                let ay = (iy0 + 0.35 * (iy1 - iy0)).clamp(iy0, iy1);
                                if let Some((def_um, sig_um)) =
                                    observe_inner_phase_anchor(&obs_params, ax, ay, 3)
                                {
                                    let rcx = 0.5 * (self.active_roi[0] + self.active_roi[2]);
                                    let rcy = 0.5 * (self.active_roi[1] + self.active_roi[3]);
                                    let ang = ((ax - rcx).hypot(ay - rcy) * 0.65).clamp(0.02, 0.75);
                                    cz_anchors[0] = CrossZonePhaseAnchor::new(
                                        def_um,
                                        sig_um * 1.15,
                                        0.82,
                                        1.0,
                                        ang,
                                    );
                                    self.anchors[0] = AnchorVisual {
                                        x: ax as f32,
                                        y: ay as f32,
                                        conf: 0.82,
                                    };
                                    cz_len = 1;
                                }
                            }
                        }
                    }
                    self.anchor_count = cz_len as u8;
                }
            }

            // Wait for multi-frame dark stack completion if accumulating, or active coarse lens slew.
            if self.lens.is_slewing() {
                self.shift.hold_axial_tick(sub_dt_ms, true);
                continue;
            }
            if coadd_frames > 1 && self.terminal_status.is_none() {
                self.coadd_accum = self.coadd_accum.saturating_add(1);
                self.xray.stack_k = self.coadd_accum.min(coadd_frames);
                self.xray.stack_n = coadd_frames;
                if self.coadd_accum < coadd_frames.min(2) {
                    self.xray.reason_code = 7; // stacking dim frames
                    self.shift.hold_axial_tick(sub_dt_ms, true);
                    self.bill_cpu_us(profile, 90.0);
                    continue;
                }
                self.xray.stack_k = coadd_frames;
                self.coadd_accum = 0;
            } else {
                self.xray.stack_k = 1;
                self.xray.stack_n = coadd_frames.max(1);
            }

            // Full-Press Snap mode resolves immediately in a single zero-search-lag move.
            if matches!(inp.shooting_mode, ShootingMode::FullPressSnap)
                && (inp.s2_trigger || self.terminal_status.is_none())
            {
                if inp.s2_trigger && self.terminal_status.is_some() {
                    self.s1_start_ms = sub_ts_ms;
                    self.settle_ms = None;
                    self.lock_time_ms = None;
                    self.pending_settle = false;
                    self.id_ms = self
                        .has_valid_causal_target_id()
                        .then(|| (self.frame_arrival_ms + self.stage2_id_cpu_ms).clamp(0.4, dt_ms));
                }
                self.execute_full_press_snap(profile, inp.aperture_f, scene, sub_ts_ms, sub_dt_ms);
                break;
            }

            if matches!(inp.shooting_mode, ShootingMode::FullPressSnap)
                && self.terminal_status.is_some()
                && (self.lens.is_in_transit() || scene.user_tap.is_none())
            {
                // Hold the resolved full-press snap target cleanly through physical motor +
                // backlash arrival (only allowing post-snap touch-AF follow-up once arrived).
                break;
            }

            // Single-shot mode holds once locked/finished (until re-triggered by Space or Reset).
            if matches!(inp.shooting_mode, ShootingMode::SingleShot)
                && self.terminal_status.is_some()
            {
                self.shift.hold_axial_tick(sub_dt_ms, true);
                break;
            }

            // Dispatch to stock loop, upgraded BayesAfController loop, or full cooperative Stage 3+4!
            let dctx = DispatchCtx {
                profile,
                aperture_f: inp.aperture_f,
                shooting_mode: inp.shooting_mode,
                scene,
                roi_obs: &roi_obs,
                coadd_frames,
                dt_ms: sub_dt_ms,
                sub_ts_ms,
            };
            if self.cfg.stock_focus_loop {
                self.step_stock_controller(&dctx);
            } else if !self.cfg.cooperative_stages {
                self.step_bayes_only_controller(&dctx);
            } else {
                self.step_cooperative_stages(&dctx, tracker_out.as_ref(), &cz_anchors[..cz_len]);
            }
        }

        // --- Strictly Post-Hoc Audit (never read by any causal controller or tracker!) ---
        if scene.obstacles.pole && scene.pole_occluding {
            let z_pole = distance_m_to_extension_um(profile, inp.aperture_f, scene.pole_distance_m);
            let z_subj =
                distance_m_to_extension_um(profile, inp.aperture_f, scene.subject_distance_m);
            let eff = self.effective_z_um();
            if (eff - z_pole).abs() < (eff - z_subj).abs() * 0.45 {
                self.occluded_pole_grab = true;
            }
        }
        self.record_posthoc_tracking_audit(profile, inp.aperture_f, scene, dt_ms);
    }

    fn step_idle_preview(&mut self, inp: &StepInput<'_>, dt_ms: f64) {
        let profile = inp.profile;
        let scene = inp.scene;
        self.shift
            .step_lateral(scene.gyro_rad_s, 16.6, dt_ms, false);

        if matches!(inp.battery_mode, BatteryMode::AlwaysOn) {
            // Naive Always-On drains continuous compute + lens + coil holding every idle frame.
            let budget_us = f64::from(profile.compute().active_latency_budget_us.max(2_000)) * 0.45;
            let cpu_mj = profile.compute().active_power_mw.max(80.0) * (budget_us * 1e-6);
            self.preview_event_mj += cpu_mj;
            self.shift.hold_axial_tick(dt_ms, true);
            self.wake_decision = WakeRestDecision::ContinuousStandby;
        } else {
            self.shift.hold_axial_tick(dt_ms, false);
            if self.prev_frame_was_macro
                && matches!(inp.battery_mode, BatteryMode::ZeroIdleReturnHome)
            {
                self.prev_frame_was_macro = false;
                let cur_z = self.lens.estimated_open_loop_z_um(profile);
                let _ = self.wake_gate.notify_shot_release(cur_z, inp.aperture_f);
            }
            let mut wobs = WakeRestObs::idle(
                scene.timestamp_ms,
                dt_ms,
                self.lens.commanded_pulse,
                self.lens.motor_dir,
                inp.aperture_f,
                scene.gyro_rad_s,
            );
            wobs.pitch_from_horizon_rad = Some(scene.pitch_from_horizon_rad);
            wobs.continuous_enabled = matches!(inp.battery_mode, BatteryMode::ContinuousTrack);
            wobs.ev = scene.ev;
            let has_pd = self.cfg.phase_enabled
                && profile
                    .body
                    .phase_detect
                    .contains_normalized(scene.subject_xy[0], scene.subject_xy[1]);
            wobs.in_pdaf_region = has_pd;
            if !matches!(inp.battery_mode, BatteryMode::ZeroIdleReturnHome)
                && self.cfg.cooperative_stages
                && has_pd
            {
                // Causal single-peek preview phase sample during raise/continuous wake window.
                let roi = roi_around(scene.subject_xy[0], scene.subject_xy[1], 0.22, 0.24);
                let robs = observe_roi(&ObserveParams {
                    profile,
                    aperture_f: inp.aperture_f,
                    scene,
                    effective_z_um: self.effective_z_um(),
                    roi,
                    shift: &self.shift,
                    coadd_frames: 1,
                    seed: inp.seed,
                    frame_idx: inp.frame_idx,
                });
                if let Some(z) = robs.pdaf_zones.iter().find(|z| z.confidence > 0.35) {
                    let est_z = (self.lens.estimated_open_loop_z_um(profile) + z.phase_defocus_um)
                        .clamp(0.0, profile.lens.normal_stroke_um());
                    wobs.target = Some(WakeRestTarget::optical(est_z, z.sigma_um, z.confidence));
                    wobs.active_cpu_us = 650.0;
                }
            }
            let prev_mj = self.wake_gate.ledger().total_energy_mj();
            let wout = self.wake_gate.step(&wobs);
            let delta_mj = (self.wake_gate.ledger().total_energy_mj() - prev_mj).max(0.0);
            if matches!(wout.decision, WakeRestDecision::ReturnHomeMoved) {
                self.post_macro_home_mj += delta_mj;
            } else {
                self.preview_event_mj += delta_mj;
            }
            self.wake_decision = wout.decision;
            if let Some(cmd) = wout.motor_cmd {
                if self.cfg.cooperative_stages {
                    self.lens
                        .command_move(profile, cmd.via_pulse, cmd.target_pulse, cmd.max_pps);
                }
            }
        }
        if self.terminal_status.is_none() {
            self.badge = LockBadge::Standby;
        }
    }

    fn run_stage2_tracker(&mut self, inp: &mut StepInput<'_>, dt_ms: f64) -> Option<TrackerOutput> {
        let profile = inp.profile;
        let scene = inp.scene;
        let frame = FrameView::from_rgb(inp.lv_rgb, LV_WIDTH, LV_HEIGHT).ok()?;
        let pdaf_rect = if self.cfg.phase_enabled {
            pdaf_rect_norm(profile).map(norm_to_rect)
        } else {
            None
        };
        let mut optics = TrackerOptics::from_mm(
            profile.lens.focal_length_mm,
            profile.body.sensor.width_mm,
            profile.body.sensor.height_mm,
            pdaf_rect,
        )
        .ok()?;
        optics.aperture_x100 = ((inp.aperture_f * 100.0).round() as u32).clamp(50, 6_400);
        let dt_us = ((dt_ms * 1_000.0).round() as u32).clamp(1_000, 250_000);
        let gyro = GyroSample::from_pitch_yaw(
            scene.gyro_rad_s[1] as f32,
            scene.gyro_rad_s[0] as f32,
            dt_us,
        )
        .ok()?;

        // Build pluggable ClassicalMaskBackend (fusing runtime-validated PersonHead-Nano & MaskEmbedHead).
        let bank = &mut *inp.weights;
        let ph_view = if inp.use_neural_weights {
            bank.person_head
                .as_deref()
                .map(OwnedPersonHeadWeights::as_weights)
        } else {
            None
        };
        let mut backend = ClassicalMaskBackend::new();
        if let Some(ref pw) = ph_view {
            if let Ok(valid) = pw.validate() {
                backend = backend.with_person_head(
                    valid,
                    &mut bank.person_arena,
                    DecodeConfig::default(),
                );
            }
        }
        if inp.use_neural_weights && bank.mask_head_valid {
            if let Ok(mh) =
                MaskEmbedHead::from_bytes(&bank.mask_head_bytes, MASK_HEAD_MAX_SRAM_BYTES)
            {
                if let Ok(with_mh) =
                    backend.with_mask_head(mh, bank.mask_head_scratch.as_mut_slice())
                {
                    backend = with_mh;
                } else {
                    backend = ClassicalMaskBackend::new();
                }
            }
        }

        let mut backend = CausalReIdBackend {
            inner: backend,
            active: matches!(inp.shooting_mode, ShootingMode::Tracking),
        };

        // Apply new user touch-AF tap selection (or clear when user clears tap), keyed by
        // monotonic `tap_seq` so even re-tapping the exact same coordinates restarts cleanly.
        let tap_changed =
            self.applied_tap_seq != scene.tap_seq || self.applied_tap != scene.user_tap;
        let out = if tap_changed {
            self.applied_tap_seq = scene.tap_seq;
            self.applied_tap = scene.user_tap;
            if let Some([tx, ty]) = scene.user_tap {
                let pt = PointQ16 {
                    x_q16: to_q16(tx),
                    y_q16: to_q16(ty),
                };
                // Filter out oversized near-full-frame coarse `Person` expansions (> 42% frame
                // area) on touch-AF so tapping foreground/sidewalk objects beside a portrait
                // selects a tight LandmarkTap/SpotTap while taps on Eye/Face/Head/real Person
                // boxes still bind cleanly via SemanticTap (preserving causal re-ID embedding!).
                let mut raw_cands = [gr_af_vision::tracker::SubjectCandidate::EMPTY;
                    gr_af_vision::tracker::MAX_CANDIDATES];
                let raw_n = backend
                    .detect_candidates(&frame, None, &mut raw_cands)
                    .map_or(0, |(n, _)| n.min(raw_cands.len()));
                let mut kept = [gr_af_vision::tracker::SubjectCandidate::EMPTY;
                    gr_af_vision::tracker::MAX_CANDIDATES];
                let mut kept_n = 0usize;
                for &c in &raw_cands[..raw_n] {
                    let b = rect_to_norm(c.bbox);
                    let w = (b[2] - b[0]).max(0.0);
                    let h = (b[3] - b[1]).max(0.0);
                    let oversized_person =
                        matches!(c.kind, TargetKind::Person) && (w * h > 0.34 || w > 0.65);
                    let hits = tx >= b[0] && tx <= b[2] && ty >= b[1] && ty <= b[3];
                    if oversized_person || !hits {
                        continue;
                    }
                    kept[kept_n] = c;
                    kept_n += 1;
                }
                self.tracker
                    .select_tap_with_candidates(
                        &frame,
                        TapRequest::point(pt),
                        &kept[..kept_n],
                        &optics,
                        &mut backend,
                    )
                    .ok()?
            } else {
                self.tracker.clear_tap();
                self.tracker
                    .step(&frame, &optics, gyro, &mut backend)
                    .ok()?
            }
        } else {
            self.tracker
                .step(&frame, &optics, gyro, &mut backend)
                .ok()?
        };

        // Bill exact tracker compute energy and latency into system telemetry.
        self.active_cpu_mj += (f64::from(out.cost.energy_uj) * 1e-3).max(0.01);
        self.xray.frame_cpu_ms += out.cost.latency_ms.max(0.02);
        self.xray.det_confidence = out.confidence().clamp(0.0, 1.0);
        self.xray.appearance_sim = (f32::from(out.appearance_sim_q15) / 32_767.0).clamp(-1.0, 1.0);
        self.xray.velocity_xy = [
            (out.velocity_q16_per_s[0] as f32 / 65_536.0).clamp(-8.0, 8.0),
            (out.velocity_q16_per_s[1] as f32 / 65_536.0).clamp(-8.0, 8.0),
        ];
        self.xray.occluded_ms = out.occluded_ms as f32;
        if out.size_prior.is_active() && out.size_prior.z_est_um > 0 {
            self.xray.size_est_m = (out.size_prior.z_est_um as f32 * 1e-6).clamp(0.1, 50.0);
            self.xray.size_sigma_m = (out.size_prior.sigma_um as f32 * 1e-6).clamp(0.05, 50.0);
        } else {
            self.xray.size_est_m = 0.0;
            self.xray.size_sigma_m = 0.0;
        }

        self.track_state = out.state;
        self.track_id = out.track_id;
        if self.initial_track_id == 0 && out.track_id != 0 {
            self.initial_track_id = out.track_id;
        } else if self.initial_track_id != 0
            && (matches!(out.state, TrackState::Lost)
                || (out.track_id != 0 && out.track_id != self.initial_track_id))
            && !out.whip_pan_reset
        {
            self.tracking_dropped = true;
        }
        let prev_kind = self.target_kind_code;
        self.target_kind_code = match out.target_kind {
            None => 0,
            Some(TargetKind::Eye(EyeSide::Left)) => 1,
            Some(TargetKind::Eye(EyeSide::Right)) => 2,
            Some(TargetKind::Face) => 3,
            Some(TargetKind::Head) => 4,
            Some(TargetKind::Person) => 5,
            Some(TargetKind::GenericTap) => 6,
        };
        if prev_kind != 0 && self.target_kind_code != prev_kind && self.contrast_hold_fv == 0.0 {
            // Re-baseline through-focus contrast peak tracking across semantic hierarchy promotion
            // (e.g. Face -> Eye ROI resize) so a smaller Eye box never compares against a larger Face FV.
            self.prev_contrast_fv = 0.0;
            self.best_contrast_fv = 0.0;
            self.min_contrast_fv = f64::INFINITY;
            self.max_contrast_fv = 0.0;
            self.contrast_steps = 0;
            self.contrast_drops = 0;
        }
        self.last_cross_zone = out.cross_zone;
        self.last_size_prior = out.size_prior;

        if out.state.has_active_track() && out.target_box.is_valid() {
            let tb = rect_to_norm(out.target_box);
            self.track_box = tb;
            self.person_box = out.person_box.filter(|r| r.is_valid()).map(rect_to_norm);
            let mut mroi = if matches!(out.target_kind, Some(TargetKind::GenericTap)) {
                pad_box(tb, 0.015)
            } else if out.mask.roi.is_valid() {
                rect_to_norm(out.mask.roi)
            } else {
                pad_box(tb, 0.03)
            };
            let mut active_mask = out.mask;
            // Strictly causal periocular clutter probe: on a tight eye box, check the surrounding
            // 0.16×0.16 periocular patch in `frame` and widen the optical mask ROI *only* when the
            // image-derived obstacle mask reveals heavy foreground clutter (>= 25% ignored cells,
            // e.g. wire mesh or branches), keeping unoccluded eye-AF (including FF f/1.4) pinpoint.
            if matches!(out.target_kind, Some(TargetKind::Eye(_)))
                && ((mroi[2] - mroi[0]) < 0.14 || (mroi[3] - mroi[1]) < 0.14)
            {
                let cx = 0.5 * (mroi[0] + mroi[2]);
                let cy = 0.5 * (mroi[1] + mroi[3]);
                let wide = roi_around(
                    cx,
                    cy,
                    (mroi[2] - mroi[0]).max(0.16),
                    (mroi[3] - mroi[1]).max(0.16),
                );
                if let Ok(wide_rect) =
                    gr_af_vision::tracker::RectQ16::from_norm(wide[0], wide[1], wide[2], wide[3])
                {
                    let mut wide_me = gr_af_vision::tracker::MaskEmbedOutput::default();
                    if gr_af_vision::tracker::MaskTrackBackend::extract_mask_and_embed(
                        &mut backend,
                        &frame,
                        wide_rect,
                        TargetKind::Face,
                        None,
                        &mut wide_me,
                    )
                    .is_ok()
                    {
                        self.bill_cpu_us(profile, 35.0);
                        let wide_obs_cells = wide_me
                            .mask
                            .obstacle_ignore
                            .iter()
                            .filter(|&&v| v >= 120)
                            .count();
                        if wide_obs_cells * 4 >= ROI_GRID_CELLS {
                            mroi = wide;
                            active_mask = wide_me.mask;
                        }
                    }
                }
            }
            self.active_roi = mroi;

            // Project 16×16 mask through real TileMaskProjection at chosen granularity (16/8/4),
            // preserving foreground obstacle rejection (chain-link fence, branches, glare) on both
            // semantic and non-semantic taps (only falling back to uniform weights if a non-semantic
            // tap would otherwise leave zero kept cells on a solid bright surface).
            let side = self.cfg.mask_grid.side();
            let mut proj = TileMaskProjection::empty(side, side);
            if active_mask
                .project_to_roi_tiles(usize::from(side), usize::from(side), &mut proj)
                .is_ok()
            {
                let mut candidate = if side == 16 {
                    MaskWeights::fine_16x16(active_mask.subject_weight, active_mask.obstacle_ignore)
                } else if let Some(coarse) =
                    MaskWeights::from_grid(side, side, proj.subject_slice(), proj.obstacle_slice())
                {
                    expand_coarse_to_16x16(&coarse)
                } else {
                    self.last_mask
                };
                if matches!(out.target_kind, Some(TargetKind::GenericTap)) {
                    // For a non-semantic spot/landmark tap, retain thin foreground obstacle
                    // rejection (`obstacle_ignore`) while keeping unoccluded background/object
                    // cells active so narrow fence-gap & bright-object taps focus cleanly through
                    // wire mesh without zeroing the tapped surface behind the mesh.
                    let mut kept_cells = 0usize;
                    let mut subj = [0u8; ROI_GRID_CELLS];
                    for (s, &ign) in subj.iter_mut().zip(candidate.obstacle_ignore.iter()) {
                        *s = 255u8.saturating_sub(ign);
                        if ign < 180 {
                            kept_cells += 1;
                        }
                    }
                    candidate = if kept_cells >= 6 {
                        MaskWeights::fine_16x16(subj, candidate.obstacle_ignore)
                    } else {
                        MaskWeights::fine_16x16([255u8; ROI_GRID_CELLS], [0u8; ROI_GRID_CELLS])
                    };
                }
                self.last_mask = candidate;
                self.last_tile_proj = proj;
            }
        } else {
            // Searching fallback: initialize soft focus box around center / tap (100% causal,
            // zero `scene.subject_xy` reads!).
            let center = scene.user_tap.unwrap_or([0.50, 0.42]);
            self.active_roi = roi_around(center[0], center[1], 0.24, 0.28);
            self.track_box = self.active_roi;
            // Extract pixel-causal classical subject/obstacle mask inside the active focus box!
            let box_q16 = norm_to_rect(self.active_roi);
            let mut roi_out = MaskEmbedOutput::EMPTY;
            if backend
                .extract_mask_and_embed(&frame, box_q16, TargetKind::GenericTap, None, &mut roi_out)
                .is_ok()
            {
                let side = self.cfg.mask_grid.side();
                let mut proj = TileMaskProjection::empty(side, side);
                if roi_out
                    .mask
                    .project_to_roi_tiles(usize::from(side), usize::from(side), &mut proj)
                    .is_ok()
                {
                    if side == 16 {
                        self.last_mask = MaskWeights::fine_16x16(
                            roi_out.mask.subject_weight,
                            roi_out.mask.obstacle_ignore,
                        );
                    } else if let Some(coarse) = MaskWeights::from_grid(
                        side,
                        side,
                        proj.subject_slice(),
                        proj.obstacle_slice(),
                    ) {
                        self.last_mask = expand_coarse_to_16x16(&coarse);
                    }
                    self.last_tile_proj = proj;
                }
            }
        }
        Some(out)
    }

    fn step_stock_controller(&mut self, dc: &DispatchCtx<'_>) {
        let (profile, aperture_f, shooting_mode, scene, roi_obs, dt_ms) = (
            dc.profile,
            dc.aperture_f,
            dc.shooting_mode,
            dc.scene,
            dc.roi_obs,
            dc.dt_ms,
        );
        self.bill_cpu_us(profile, 320.0);
        // StockPlusMask filters obstacle cells via Stage-2 mask before passing to BaselineAfController!
        let (pdaf_zones, cdaf) = if self.cfg.tracking_enabled {
            let s3_cfg = Stage3FusionConfig::balanced();
            let mp =
                gr_af_core::reduce_masked_phase(&self.last_mask, &roi_obs.phase_cells, &s3_cfg);
            let mc = reduce_masked_contrast(&self.last_mask, &roi_obs.contrast_cells, &s3_cfg);
            let zones = if mp.valid && self.cfg.phase_enabled {
                let mut z = roi_obs.pdaf_zones.clone();
                for sample in &mut z {
                    if sample.in_pdaf_region {
                        sample.phase_defocus_um = mp.defocus_um;
                        sample.sigma_um = mp.sigma_um;
                        sample.confidence = mp.confidence;
                        sample.contrast_l = 18.0 * mp.confidence.max(0.4);
                        sample.contrast_r = 18.0 * mp.confidence.max(0.4);
                    }
                }
                z
            } else {
                Vec::new()
            };
            let cd = mc.to_cdaf_sample().unwrap_or(roi_obs.cdaf);
            (zones, cd)
        } else {
            (roi_obs.pdaf_zones.clone(), roi_obs.cdaf)
        };

        let sub_ts_ms = dc.sub_ts_ms;
        if shooting_mode.is_continuous_like() {
            // Stock continuous AF: reactive un-coasted single-frame phase or contrast hill-climb
            // (no radial-velocity shutter lead, no occlusion gating — snaps onto passing poles!).
            let best_pd = pdaf_zones
                .iter()
                .filter(|z| z.in_pdaf_region && z.contrast_l >= 7.0 && z.confidence >= 0.25)
                .max_by(|a, b| a.contrast_l.total_cmp(&b.contrast_l));
            if let Some(pd) = best_pd {
                let cur_z = self.lens.estimated_open_loop_z_um(profile);
                let crit = profile.lens.critical_half_dof_um(aperture_f).max(8.0);
                let target_z =
                    (cur_z + pd.phase_defocus_um).clamp(0.0, profile.lens.macro_stroke_um());
                self.fusion_source = FusionSource::DirectMaskedPhase;
                // Apply a standard ~0.9-DoF stationary deadband once locked so Stock AF-C does not
                // chatter on sub-DoF photon noise while remaining reactive to motion & obstacles.
                let hold_deadband = matches!(self.badge, LockBadge::Locked)
                    && pd.phase_defocus_um.abs() <= crit * 0.90;
                if !hold_deadband {
                    self.drive_one_leg_nominal(
                        profile,
                        target_z,
                        profile.actuator().max_velocity_sps,
                    );
                }
                self.badge = if pd.phase_defocus_um.abs() <= crit * 1.85 {
                    self.request_settle(sub_ts_ms, dt_ms, false);
                    if self.pending_settle && self.settle_ms.is_none() {
                        LockBadge::Focusing
                    } else {
                        LockBadge::Locked
                    }
                } else {
                    self.pending_settle = false;
                    LockBadge::Focusing
                };
                self.last_confidence = pd.confidence;
            } else {
                self.step_simple_contrast_hillclimb(
                    profile,
                    aperture_f,
                    scene,
                    HillClimbObs {
                        fv_hi: cdaf.fv_hi,
                        noise_floor: cdaf.noise_floor_est,
                        canonical_seating: false,
                        continuous: true,
                        dt_ms,
                        sub_ts_ms,
                    },
                );
            }
            return;
        }

        // Single-shot: run real `gr_af_core::BaselineAfController` (using exact single-rate pose bijection)!
        let elapsed = (sub_ts_ms - self.s1_start_ms).max(0.0);
        let obs = AfObservation {
            timestamp_ms: elapsed,
            commanded_pulse: self.lens.to_single_rate_pulse(profile),
            motor_dir: self.lens.motor_dir,
            roi_norm: [
                0.5 * (self.active_roi[0] + self.active_roi[2]),
                0.5 * (self.active_roi[1] + self.active_roi[3]),
            ],
            pdaf_zones,
            cdaf,
            ev: scene.ev,
            iso: roi_obs.iso,
            exposure_us: roi_obs.exposure_us,
            frame_dt_ms: dt_ms,
            coadded_frames: 1,
            gyro_rad_s: scene.gyro_rad_s,
            aperture_f,
            subject_hint: None,
        };
        let cmd = self.stock_ctrl.step(&obs);
        self.fusion_source = if self.cfg.phase_enabled && roi_obs.roi_pdaf_fraction > 0.1 {
            FusionSource::DirectMaskedPhase
        } else {
            FusionSource::MaskedContrastPeak
        };
        self.apply_single_rate_af_command(profile, cmd, sub_ts_ms, dt_ms);
        if elapsed > 1_250.0 && self.terminal_status.is_none() {
            self.finish_single_shot(AfStatus::Failed, sub_ts_ms, dt_ms, false);
        }
    }

    fn step_bayes_only_controller(&mut self, dc: &DispatchCtx<'_>) {
        let (profile, aperture_f, shooting_mode, scene, roi_obs, coadd_frames, dt_ms) = (
            dc.profile,
            dc.aperture_f,
            dc.shooting_mode,
            dc.scene,
            dc.roi_obs,
            dc.coadd_frames,
            dc.dt_ms,
        );
        let sub_ts_ms = dc.sub_ts_ms;
        self.bill_cpu_us(profile, 520.0);
        let elapsed = (sub_ts_ms - self.s1_start_ms).max(0.0);
        let obs = AfObservation {
            timestamp_ms: elapsed,
            commanded_pulse: self.lens.to_single_rate_pulse(profile),
            motor_dir: self.lens.motor_dir,
            roi_norm: [
                0.5 * (self.active_roi[0] + self.active_roi[2]),
                0.5 * (self.active_roi[1] + self.active_roi[3]),
            ],
            pdaf_zones: roi_obs.pdaf_zones.clone(),
            cdaf: roi_obs.cdaf,
            ev: scene.ev,
            iso: roi_obs.iso,
            exposure_us: roi_obs.exposure_us,
            frame_dt_ms: dt_ms,
            coadded_frames: coadd_frames,
            gyro_rad_s: scene.gyro_rad_s,
            aperture_f,
            subject_hint: None,
        };
        let Some(ref mut bayes) = self.bayes_ctrl else {
            return;
        };
        bayes.set_roi_priority(if scene.user_tap.is_some() {
            gr_af_core::RoiPriority::SpotTap
        } else {
            gr_af_core::RoiPriority::AutoArea
        });
        let cmd = bayes.step(&obs);
        let summary = bayes.posterior_summary();
        self.last_confidence = summary.mass_in_std.clamp(0.0, 1.0);
        self.fusion_source = if roi_obs.roi_pdaf_fraction > 0.1 {
            FusionSource::DirectMaskedPhase
        } else {
            FusionSource::MaskedDfd
        };
        if shooting_mode.is_continuous_like() {
            // Re-run BayesAfController continuously without stopping on terminal Finish.
            match cmd {
                AfCommand::MoveTo {
                    target_pulse,
                    max_pps,
                    ..
                } => {
                    let tp = self.lens.from_single_rate_target(profile, target_pulse);
                    self.lens.command_move(profile, None, tp, max_pps);
                }
                AfCommand::MoveVia {
                    via_pulse,
                    target_pulse,
                    max_pps,
                } => {
                    let (vp, tp) = self
                        .lens
                        .from_single_rate_via(profile, via_pulse, target_pulse);
                    self.lens.command_move(profile, Some(vp), tp, max_pps);
                }
                AfCommand::MoveAndFinish {
                    via_pulse,
                    target_pulse,
                    max_pps,
                    status,
                } => {
                    let (vp, tp) = match via_pulse {
                        Some(v) => {
                            let (mv, mt) = self.lens.from_single_rate_via(profile, v, target_pulse);
                            (Some(mv), mt)
                        }
                        None => (
                            None,
                            self.lens.from_single_rate_target(profile, target_pulse),
                        ),
                    };
                    self.lens.command_move(profile, vp, tp, max_pps);
                    if matches!(status, AfStatus::Locked) {
                        self.request_settle(sub_ts_ms, dt_ms, false);
                        self.badge = if self.pending_settle && self.settle_ms.is_none() {
                            LockBadge::Focusing
                        } else {
                            LockBadge::Locked
                        };
                    } else {
                        self.pending_settle = false;
                        self.badge = status_to_badge(status);
                    }
                    let mut ctx = ControllerContext::new(profile)
                        .with_aperture(aperture_f)
                        .with_operating_mode(OperatingMode::Balanced);
                    ctx.macro_mode = true;
                    if let Some(ref mut b) = self.bayes_ctrl {
                        b.reset(&ctx);
                    }
                }
                AfCommand::Finish(status) => {
                    if matches!(status, AfStatus::Locked) {
                        self.lens.freeze_at_current();
                        self.request_settle(sub_ts_ms, dt_ms, false);
                    } else {
                        self.pending_settle = false;
                    }
                    self.badge = status_to_badge(status);
                    let mut ctx = ControllerContext::new(profile)
                        .with_aperture(aperture_f)
                        .with_operating_mode(OperatingMode::Balanced);
                    ctx.macro_mode = true;
                    if let Some(ref mut b) = self.bayes_ctrl {
                        b.reset(&ctx);
                    }
                }
                AfCommand::Capture { frames } => self.coadd_pending = frames.clamp(1, 8),
            }
        } else {
            self.apply_single_rate_af_command(profile, cmd, sub_ts_ms, dt_ms);
            if elapsed > 1_200.0 && self.terminal_status.is_none() {
                self.finish_single_shot(AfStatus::SnapFallback, sub_ts_ms, dt_ms, false);
            }
        }
    }

    fn step_cooperative_stages(
        &mut self,
        dc: &DispatchCtx<'_>,
        tracker_out: Option<&TrackerOutput>,
        cz_anchors: &[CrossZonePhaseAnchor],
    ) {
        let (profile, aperture_f, shooting_mode, scene, roi_obs, dt_ms) = (
            dc.profile,
            dc.aperture_f,
            dc.shooting_mode,
            dc.scene,
            dc.roi_obs,
            dc.dt_ms,
        );
        let sub_ts_ms = dc.sub_ts_ms;
        self.bill_cpu_us(profile, 640.0);
        let elapsed = (sub_ts_ms - self.s1_start_ms).max(0.0);
        let est_lens_z = self.lens.estimated_open_loop_z_um(profile);
        let cur_total_z = (est_lens_z + self.shift.z_um).max(0.0);
        let crit_half = profile.lens.critical_half_dof_um(aperture_f).max(7.0);
        let std_half = profile
            .lens
            .half_dof_um(aperture_f, profile.lens.coc_standard_um.max(12.0))
            .max(crit_half);
        let max_z = profile.lens.macro_stroke_um().max(500.0);

        // Map Stage-2 TrackState -> Stage-3/4 TrackStatus (detecting pole occlusion causally).
        let track_status = if self.cfg.tracking_enabled {
            match self.track_state {
                TrackState::Searching => TrackStatus::Searching,
                TrackState::Locked => TrackStatus::Locked,
                TrackState::CoastingOccluded => TrackStatus::CoastingOccluded,
                TrackState::Reframed => TrackStatus::Reframed,
                TrackState::Lost => TrackStatus::Lost,
            }
        } else {
            TrackStatus::Searching
        };

        // Observe any in-flight ±20 µm axial micro-dither contrast pair (100% causal, 0 lens motion).
        let s3_cfg = *self.fuser.config();
        let masked_c = reduce_masked_contrast(&self.last_mask, &roi_obs.contrast_cells, &s3_cfg);
        let dither_obs = if masked_c.valid && self.cfg.contrast_dfd_enabled {
            self.shift.observe_micro_dither(
                self.lens.commanded_pulse,
                masked_c.fv_hi,
                masked_c.fv_lo,
                masked_c.noise_floor_hi,
                crit_half,
            )
        } else {
            crate::sensor_shift::MicroDitherReading::default()
        };
        if dither_obs.valid {
            let z_est = (est_lens_z + dither_obs.defocus_um).clamp(0.0, max_z);
            self.dither_hint = Some((z_est, dither_obs.sigma_um, dither_obs.confidence));
        }

        // Convert Stage-2 SizeDistancePrior -> Stage-3 SizeDistanceBackup (first-jump guide only).
        let size_backup = tracker_out.and_then(|to| {
            if to.size_prior.is_active() {
                Some(SizeDistanceBackup::from_object_distance_um(
                    &profile.lens,
                    to.size_prior.z_est_um,
                    to.size_prior.sigma_um,
                    f64::from(to.size_prior.confidence()),
                ))
            } else {
                None
            }
        });

        let omega = scene.gyro_rad_s[0].hypot(scene.gyro_rad_s[1]);
        let eff_omega = omega * self.shift.gyro_smear_factor(scene.gyro_rad_s, 16.6);
        let whip_pan = tracker_out.is_some_and(|t| t.whip_pan_reset) || omega > 2.35;
        let reframe_cos =
            tracker_out.map_or(1.0, |t| f64::from(t.reframe_cosine()).clamp(0.5, 1.0));

        let mut finp = CooperativeFusionInput::empty(scene.timestamp_ms, cur_total_z, aperture_f);
        finp.seated_flank = match self.lens.motor_dir {
            gr_af_core::MotorDir::Near => 1,
            gr_af_core::MotorDir::Far => -1,
        };
        finp.gyro_omega_rad_s = eff_omega;
        finp.whip_pan = whip_pan;
        finp.track_status = track_status;
        finp.track_id = self.track_id;
        finp.reframe_cosine = reframe_cos;
        finp.masked_phase = if self.cfg.phase_enabled {
            Some((&self.last_mask, &roi_obs.phase_cells))
        } else {
            None
        };
        finp.multi_peak = if self.cfg.phase_enabled && self.cfg.anti_stripe_enabled {
            roi_obs.multi_peak
        } else {
            None
        };
        finp.masked_contrast = if self.cfg.contrast_dfd_enabled {
            Some((&self.last_mask, &roi_obs.contrast_cells))
        } else {
            None
        };
        finp.cross_zone_anchors = cz_anchors;
        finp.size_backup = size_backup;
        finp.ev = if self.cfg.dark_stack_enabled {
            scene.ev
        } else {
            scene.ev.max(5.0)
        };

        // Center-weight non-semantic taps (`LandmarkTap` / `SpotTap`) around the tracked ROI
        // center `[0.5, 0.5]` (which moves with tracked landmarks and gyro-compensated pans), while
        // letting tracked semantic `Eye/Face/Head/Person` taps follow the moving subject mask
        // freely without clamping to stale initial screen coordinates during walk/reframe pans.
        let tap_in_roi = if scene.user_tap.is_some() && matches!(self.target_kind_code, 0 | 6) {
            Some([0.5, 0.5])
        } else {
            None
        };
        // Strictly causal partial-occluder check: the image-derived mask flags significant thin
        // foreground clutter while preserving substantial unoccluded subject aperture and on-sensor
        // phase support (distinguishing see-through clutter from a solid opaque occluder).
        let causal_partial_clutter = self.cfg.tracking_enabled
            && self.xray.mask_obstacle_frac >= 0.14
            && self.xray.mask_obstacle_frac <= 0.88
            && self.xray.mask_subject_frac >= 0.10
            && roi_obs.roi_pdaf_fraction > 0.25;
        if matches!(track_status, TrackStatus::CoastingOccluded) && causal_partial_clutter {
            finp.track_status = TrackStatus::Locked;
        }
        self.fuser.set_user_tap(tap_in_roi);
        let fout = self.fuser.fuse_frame(&finp);
        self.fusion_source = fout.source;
        self.last_confidence = fout.in_std_dof_prob.clamp(0.0, 1.0);
        self.xray.secondary_peak_mass = fout.secondary_peak_mass.clamp(0.0, 1.0) as f32;
        if fout.has_estimate && fout.target_z_um.is_finite() {
            self.xray.belief_z_um = fout.target_z_um.clamp(0.0, max_z) as f32;
            self.xray.belief_sigma_um = fout.sigma_um.clamp(2.0, 2_000.0) as f32;
            self.update_peak_roles(fout.target_z_um, crit_half);
        }
        self.xray.reason_code = match fout.source {
            FusionSource::DirectMaskedPhase => {
                if self.xray.stack_n > 1 {
                    7 // dark multi-frame stacked phase
                } else if self.cfg.tracking_enabled && self.xray.mask_obstacle_frac > 0.08 {
                    2 // masked subject phase (obstacles ignored)
                } else {
                    1 // direct phase jump
                }
            }
            FusionSource::MultiPeakProbe => 3, // disambiguating repeating-stripe peaks
            FusionSource::BorrowedInnerPhase => 4, // borrowing inner-zone phase from connected body
            FusionSource::MaskedContrastPeak => 5, // bracketed contrast peak
            FusionSource::MaskedDfd => 6,      // two-frame blur / micro-dither direction
            FusionSource::ReframeMemory => 8,  // cosine focus-and-reframe track memory
            FusionSource::SizeBackup => 9,     // pinhole subject-size coarse jump
            FusionSource::Uninformative => 10, // low-signal / honest hold
        };

        // Strictly causal low-modulation (flat-wall / cloudless-sky / pitch-dark) tracking:
        // uses ONLY observed masked contrast vs. noise floor & phase support (never peeks at plant).
        let has_phase_like_support = fout.has_optical_support
            && matches!(
                fout.source,
                FusionSource::DirectMaskedPhase
                    | FusionSource::MultiPeakProbe
                    | FusionSource::BorrowedInnerPhase
                    | FusionSource::ReframeMemory
            );
        let nf_hi = masked_c.noise_floor_hi.max(0.35);
        let nf_lo = masked_c.noise_floor_lo.max(0.30);
        // True zero-texture surface has BOTH high- and low-frequency contrast buried in noise
        // (whereas a defocused real subject still carries low-band `fv_lo` energy above floor).
        let low_contrast =
            !masked_c.valid || (masked_c.fv_hi < nf_hi * 1.28 && masked_c.fv_lo < nf_lo * 1.38);
        if !has_phase_like_support && low_contrast {
            if masked_c.valid {
                self.min_contrast_fv = self.min_contrast_fv.min(masked_c.fv_hi);
                self.max_contrast_fv = self.max_contrast_fv.max(masked_c.fv_hi);
            }
            let flat_span = !self.min_contrast_fv.is_finite()
                || (self.max_contrast_fv - self.min_contrast_fv) < nf_hi * 1.05;
            if flat_span {
                self.low_mod_frames = self.low_mod_frames.saturating_add(1);
            }
        } else if has_phase_like_support
            || (masked_c.valid && (masked_c.fv_hi > nf_hi * 1.75 || masked_c.fv_lo > nf_lo * 1.85))
        {
            self.low_mod_frames = 0;
            self.min_contrast_fv = f64::INFINITY;
            self.max_contrast_fv = 0.0;
        }
        // Reject noise-only two-frame DfD when both contrast bands remain stuck at noise floor.
        let unverified_dfd =
            matches!(fout.source, FusionSource::MaskedDfd) && self.low_mod_frames >= 3;
        let low_mod_abstain =
            !has_phase_like_support && self.low_mod_frames >= 6 && elapsed >= 120.0;
        if low_mod_abstain {
            self.fusion_source = FusionSource::Uninformative;
            self.xray.reason_code = 10;
            self.last_confidence = 0.0;
        }

        if fout.has_optical_support && !unverified_dfd && fout.target_z_um.is_finite() {
            self.last_good_fusion = Some((fout, scene.timestamp_ms));
            if fout.lock_permitted && self.track_id != 0 {
                self.fuser.notify_confirmed_lock(
                    self.track_id,
                    fout.target_z_um,
                    fout.sigma_um,
                    scene.timestamp_ms,
                );
            }
        }

        // --- Stage 4A: Continuous & Tracking AF (`ContinuousAfServo` + occlusion coasting + vernier trim) ---
        if shooting_mode.is_continuous_like() {
            if matches!(track_status, TrackStatus::CoastingOccluded) {
                self.badge = LockBadge::Coasting;
            }
            // Pitch-dark / unfocusable scene: when `step_with_contrast` is active it handles
            // deep-defocus vs. flat-wall discrimination itself via bounded monotonic probes and
            // latches dead-still `FlatHold` without prematurely aborting deep-macro->infinity hops.
            if low_mod_abstain
                && (!self.cfg.contrast_dfd_enabled || scene.ev <= -3.5)
                && !matches!(track_status, TrackStatus::CoastingOccluded)
            {
                self.shift.recenter_axial(dt_ms);
                self.badge = LockBadge::Failed;
                self.xray.afc_state_code = 3;
                return;
            }

            let contrast_held =
                self.contrast_hold_fv > 0.0 && masked_c.fv_hi >= self.contrast_hold_fv * 0.76;
            let stale_contrast_peak = matches!(
                fout.source,
                FusionSource::MaskedContrastPeak | FusionSource::MaskedDfd
            ) && (contrast_held
                || masked_c.fv_hi < masked_c.fv_lo * 0.64);
            let stripe_aliased = self.cfg.anti_stripe_enabled && fout.secondary_peak_mass > 0.19;
            // Route all phase-blind AF-C frames (0%-phase cameras, outer corners, 1D horizontal
            // blinds) cleanly through `ContinuousAfServo::step_with_contrast` so its internal
            // 2-frame DfD + 3-point Lorentzian contrast tracker owns acquisition and flat/peak hold
            // without mid-bracket resets from transient uncorroborated DfD/size estimates.
            // Strictly causal clutter-spike rejection: once settled behind heavy image-masked
            // partial clutter on a subject whose servo-estimated axial speed is near-stationary,
            // drop transient outlier phase leaks from foreground clutter or background bleed (while
            // letting genuine tracked subject motion and solid-occluder coasting run unimpeded).
            let cur_total_z = (est_lens_z + self.shift.z_um).clamp(0.0, max_z);
            let servo_vz_um_s = self.servo.snap_estimate().map_or(0.0, |s| s.vz_um_s);
            let servo_stationary = servo_vz_um_s.abs() < 85.0;
            let heavy_causal_clutter =
                causal_partial_clutter && self.xray.mask_obstacle_frac >= 0.20;
            let near_occluder_spike = heavy_causal_clutter
                && servo_stationary
                && (fout.secondary_peak_mass > 0.08
                    || fout.phase.confidence < 0.88
                    || fout.in_std_dof_prob < 0.88)
                && ((self.afc_settled_once
                    && (fout.target_z_um - cur_total_z).abs() > crit_half * 2.2)
                    || (matches!(track_status, TrackStatus::CoastingOccluded)
                        && fout.target_z_um > cur_total_z + crit_half * 2.8));
            let phase_blind_contrast = self.cfg.contrast_dfd_enabled
                && (!has_phase_like_support || profile.body.phase_detect.array().is_none());
            let optical = if phase_blind_contrast
                || near_occluder_spike
                || unverified_dfd
                || low_mod_abstain
                || stale_contrast_peak
                || stripe_aliased
            {
                None
            } else {
                AfcOpticalObs::from_fusion(&fout)
            };

            let _ = contrast_held;
            // Only engage the phase-blind contrast servo when phase coverage is genuinely absent
            // (not when on-sensor PDAF is active behind heavy masked partial clutter).
            let clutter_has_pdaf =
                heavy_causal_clutter && !stripe_aliased && roi_obs.roi_pdaf_fraction > 0.30;
            let allow_cdaf_servo = self.cfg.contrast_dfd_enabled
                && optical.is_none()
                && !near_occluder_spike
                && !clutter_has_pdaf
                && !matches!(track_status, TrackStatus::CoastingOccluded);
            if allow_cdaf_servo && self.lens.is_in_transit() {
                self.shift.recenter_axial(dt_ms);
                return;
            }
            let settled_contrast = if allow_cdaf_servo {
                gr_af_core::AfcContrastObs::from_fusion(&fout)
            } else {
                None
            };
            let see_through_mesh = causal_partial_clutter
                && matches!(
                    fout.source,
                    FusionSource::DirectMaskedPhase | FusionSource::BorrowedInnerPhase
                )
                && fout.has_optical_support
                && !near_occluder_spike;
            let servo_track_status =
                if matches!(track_status, TrackStatus::CoastingOccluded) && see_through_mesh {
                    TrackStatus::Locked
                } else {
                    track_status
                };
            let afc_out = self.servo.step_with_contrast(
                &AfcFrameInput {
                    timestamp_ms: sub_ts_ms,
                    commanded_pulse: self.lens.commanded_pulse,
                    motor_dir: self.lens.motor_dir,
                    aperture_f,
                    shutter_release_lag_ms: profile.body.shutter_lag_ms(),
                    macro_mode: true,
                    track_status: servo_track_status,
                    track_id: self.track_id,
                    gyro_rad_s: scene.gyro_rad_s,
                    whip_pan,
                    optical,
                },
                settled_contrast,
            );

            // See-through wire mesh (unlike a solid pole) still yields clean foreground-masked
            // subject phase through its apertures; only freeze in Coasting when no clean direct
            // masked subject phase is available or the depth gate rejects an occluder jump.
            let clean_see_through_phase = see_through_mesh && !afc_out.rejected_occluder;
            if (matches!(track_status, TrackStatus::CoastingOccluded) && !clean_see_through_phase)
                || afc_out.rejected_occluder
            {
                self.badge = LockBadge::Coasting;
                self.xray.afc_state_code = 4;
                self.xray.reason_code = 11; // coasting behind obstacle, holding subject velocity
                self.shift.hold_axial_tick(dt_ms, true);
                return;
            }
            let in_hold = matches!(
                afc_out.state,
                gr_af_core::AfcState::StationaryHold | gr_af_core::AfcState::PanHold
            );
            self.xray.afc_state_code = match afc_out.state {
                gr_af_core::AfcState::Uninitialized => 0,
                gr_af_core::AfcState::Acquiring => 1,
                gr_af_core::AfcState::TrackingMotion => 2,
                gr_af_core::AfcState::StationaryHold | gr_af_core::AfcState::PanHold => 3,
                gr_af_core::AfcState::CoastingOccluded => 4,
                gr_af_core::AfcState::OcclusionExpired => 5,
            };
            if afc_out.predicted_shutter_z_um.is_finite() {
                self.xray.belief_z_um = afc_out.predicted_shutter_z_um.clamp(0.0, max_z) as f32;
                self.xray.belief_sigma_um = afc_out.predicted_sigma_um.clamp(2.0, 2_000.0) as f32;
            }

            if optical.is_some() && afc_out.predicted_shutter_z_um.is_finite() {
                // With AxialVernierTrim, absorb fine AF-C tracking lead in <2 ms via the ±160 µm
                // voice-coil stage; converge tightly within `0.55 * crit_half` on a fresh episode /
                // tap before entering the wider StationaryHold/PanHold anti-wobble deadband.
                if matches!(self.shift.active_mode, SensorShiftMode::AxialVernierTrim) {
                    let desired = afc_out.predicted_shutter_z_um.clamp(0.0, max_z);
                    let cur_eff = est_lens_z + self.shift.z_um;
                    if (desired - cur_eff).abs() <= crit_half * 0.55 {
                        self.afc_settled_once = true;
                    }
                    let hold_tol = (std_half * 0.72).max(crit_half * 0.95);
                    if self.afc_settled_once && in_hold && (desired - cur_eff).abs() <= hold_tol {
                        if self.shift.hold_axial_tick(dt_ms, true) {
                            // Offload released thermal-hold offset seamlessly onto main lens motor.
                            self.drive_canonical(
                                profile,
                                desired,
                                profile.actuator().max_velocity_sps,
                            );
                        }
                    } else {
                        let (need_lens, lens_z) = self
                            .shift
                            .plan_vernier_split(desired, est_lens_z, dt_ms, true);
                        if need_lens {
                            self.drive_canonical(
                                profile,
                                lens_z,
                                profile.actuator().max_velocity_sps,
                            );
                        }
                    }
                } else {
                    self.shift.recenter_axial(dt_ms);
                    match afc_out.command {
                        AfCommand::MoveTo {
                            target_pulse,
                            max_pps,
                            ..
                        } => self.lens.command_move(profile, None, target_pulse, max_pps),
                        AfCommand::MoveVia {
                            via_pulse,
                            target_pulse,
                            max_pps,
                        } => {
                            self.lens
                                .command_move(profile, Some(via_pulse), target_pulse, max_pps)
                        }
                        AfCommand::Capture { .. }
                        | AfCommand::Finish(_)
                        | AfCommand::MoveAndFinish { .. } => {}
                    }
                }
            } else if allow_cdaf_servo {
                // Execute phase-blind `ContinuousAfServo::step_with_contrast` bracket / hold commands.
                self.shift.recenter_axial(dt_ms);
                match afc_out.command {
                    AfCommand::MoveTo {
                        target_pulse,
                        max_pps,
                        ..
                    } => {
                        self.fusion_source = FusionSource::MaskedContrastPeak;
                        self.xray.reason_code = 5;
                        let raw_tz = self.lens.pulse_to_z_um(f64::from(target_pulse));
                        // Bound single-probe CDAF jumps while climbing an active contrast basin so
                        // a 2-frame DfD overshoot cannot skip right past the high-band crest.
                        let cur_z = self
                            .lens
                            .pulse_to_z_um(f64::from(self.lens.commanded_pulse));
                        let fine_crest = masked_c.fv_hi > masked_c.noise_floor_hi * 5.2;
                        let in_crest = fine_crest
                            || (raw_tz >= cur_z
                                && (masked_c.fv_hi > masked_c.noise_floor_hi * 2.2
                                    || masked_c.fv_lo > masked_c.noise_floor_lo * 6.5));
                        let tz = if in_crest {
                            let max_hop = if fine_crest {
                                (2.0 * crit_half).max(2.6 * self.lens.um_per_step)
                            } else {
                                (2.8 * crit_half).max(3.5 * self.lens.um_per_step)
                            };
                            (cur_z + (raw_tz - cur_z).clamp(-max_hop, max_hop)).clamp(0.0, max_z)
                        } else {
                            raw_tz.clamp(0.0, max_z)
                        };
                        self.drive_canonical(profile, tz, max_pps);
                    }
                    AfCommand::MoveVia {
                        via_pulse,
                        target_pulse,
                        max_pps,
                    } => {
                        self.fusion_source = FusionSource::MaskedContrastPeak;
                        self.xray.reason_code = 5;
                        self.lens
                            .command_move(profile, Some(via_pulse), target_pulse, max_pps);
                    }
                    AfCommand::Capture { .. }
                    | AfCommand::Finish(_)
                    | AfCommand::MoveAndFinish { .. } => {}
                }
                self.last_confidence = afc_out.in_dof_confidence.clamp(0.0, 1.0);
                if afc_out.is_in_focus && !low_contrast {
                    self.fusion_source = FusionSource::MaskedContrastPeak;
                    self.xray.reason_code = 5;
                    self.afc_settled_once = true;
                    self.request_settle(sub_ts_ms, dt_ms, false);
                    self.badge = if self.pending_settle && self.settle_ms.is_none() {
                        LockBadge::Focusing
                    } else {
                        LockBadge::Locked
                    };
                } else if (in_hold || matches!(afc_out.state, gr_af_core::AfcState::Uninitialized))
                    && low_contrast
                    && elapsed >= 100.0
                {
                    self.pending_settle = false;
                    self.badge = LockBadge::Failed;
                } else if !matches!(self.badge, LockBadge::Locked) {
                    self.pending_settle = false;
                    self.badge = LockBadge::Focusing;
                }
                return;
            } else {
                // Optical rejected (e.g. causal clutter spike or low modulation) and CDAF servo
                // held: preserve any settled axial vernier trim and offload smoothly to the lens
                // only if the thermal duty guard releases it.
                let prev_shift_z = self.shift.z_um;
                if self.shift.hold_axial_tick(dt_ms, true) && prev_shift_z.abs() > 0.1 {
                    self.drive_canonical(
                        profile,
                        (est_lens_z + prev_shift_z).clamp(0.0, max_z),
                        profile.actuator().max_velocity_sps,
                    );
                }
            }

            self.last_confidence = afc_out.in_dof_confidence.clamp(0.0, 1.0);
            let verified_optical = optical.is_some() && (has_phase_like_support || !low_contrast);
            let post_cmd_eff_z = self.lens.estimated_open_loop_z_um(profile) + self.shift.z_um;
            let close_enough = verified_optical
                && (afc_out.is_in_focus
                    || (afc_out.predicted_shutter_z_um - post_cmd_eff_z).abs() <= std_half * 1.05);
            self.badge = if close_enough {
                self.afc_settled_once = true;
                self.request_settle(sub_ts_ms, dt_ms, false);
                if self.pending_settle && self.settle_ms.is_none() {
                    LockBadge::Focusing
                } else {
                    LockBadge::Locked
                }
            } else {
                self.pending_settle = false;
                LockBadge::Focusing
            };
            return;
        }

        // --- Stage 3 + Sensor-Shift: Single-Shot AF acquisition ---
        // Honest abstention on pitch-dark / featureless flat wall / smooth sky (zero false locks,
        // zero multi-reversal ping-pong hunting!).
        if low_mod_abstain
            || ((!fout.has_optical_support || unverified_dfd) && low_contrast && elapsed >= 150.0)
        {
            self.shift.recenter_axial(dt_ms);
            let snap_z = distance_m_to_extension_um(
                profile,
                aperture_f,
                profile.body.default_snap_distance_m(),
            );
            self.drive_canonical(profile, snap_z, profile.actuator().max_velocity_sps);
            self.finish_single_shot(AfStatus::SnapFallback, sub_ts_ms, dt_ms, false);
            return;
        }

        // 1. Direct phase, cross-zone borrowed inner phase, multi-peak probe, or reframe memory.
        let has_strong_cue = fout.has_optical_support
            && matches!(
                fout.source,
                FusionSource::DirectMaskedPhase
                    | FusionSource::MultiPeakProbe
                    | FusionSource::BorrowedInnerPhase
                    | FusionSource::MaskedContrastPeak
                    | FusionSource::ReframeMemory
            );
        if has_strong_cue {
            let cmd_z = fout.command_z_um.clamp(0.0, max_z);
            let residual = (fout.target_z_um.clamp(0.0, max_z) - cur_total_z).abs();
            // On ambiguous periodic stripes, use ±20 µm axial micro-dither to verify the true peak
            // without a slow lens detour when sensor-shift dither/vernier is active!
            if matches!(fout.source, FusionSource::MultiPeakProbe)
                && matches!(
                    self.shift.active_mode,
                    SensorShiftMode::AxialMicroDither | SensorShiftMode::AxialVernierTrim
                )
            {
                if dither_obs.valid {
                    let dz_est = (est_lens_z + dither_obs.defocus_um).clamp(0.0, max_z);
                    self.drive_with_shift(profile, dz_est, dt_ms, false);
                    return;
                }
                if self
                    .shift
                    .arm_micro_dither(self.lens.commanded_pulse, crit_half, dt_ms)
                {
                    return;
                }
            }

            // Confirm green lock when residual lies well inside DoF, secondary peak is resolved,
            // and corroboration gates pass (`BorrowedInnerPhase`, `MaskedContrastPeak`, and
            // `MaskedDfd` strictly require `fout.lock_permitted` — never bypassed by `in_std_dof_prob`).
            let tight_tol = if aperture_f < 1.9 { 0.62 } else { 0.85 };
            let requires_strict_permit = matches!(
                fout.source,
                FusionSource::BorrowedInnerPhase
                    | FusionSource::MaskedContrastPeak
                    | FusionSource::MaskedDfd
            );
            let permit_ok = if requires_strict_permit {
                fout.lock_permitted
            } else {
                fout.lock_permitted || fout.in_std_dof_prob >= 0.72
            };
            let can_lock = permit_ok
                && !self.fuser.low_contrast_abstain()
                && residual <= crit_half * (if aperture_f < 1.9 { 0.75 } else { 1.10 })
                && (!self.cfg.anti_stripe_enabled || fout.secondary_peak_mass <= 0.19)
                && (!matches!(fout.source, FusionSource::MaskedContrastPeak)
                    || (masked_c.fv_hi > masked_c.noise_floor_hi * 2.2
                        && residual <= crit_half * 0.55));
            if can_lock && !self.lens.is_in_transit() {
                if matches!(self.shift.active_mode, SensorShiftMode::AxialVernierTrim)
                    && fout.sigma_um <= crit_half * 1.15
                {
                    // Instant zero-backlash sub-step polish within ±160 µm!
                    let fine_z = fout.target_z_um.clamp(0.0, max_z) - est_lens_z;
                    if fine_z.abs() <= self.shift.axial_limit_um() {
                        self.shift.apply_vernier_trim(fine_z, dt_ms);
                    }
                    self.lens.freeze_at_current();
                    self.finish_single_shot(AfStatus::Locked, sub_ts_ms, dt_ms, false);
                    return;
                }
                self.shift.recenter_axial(dt_ms);
                self.confirm_streak = self.confirm_streak.saturating_add(1);
                if self.confirm_streak >= 1
                    && residual <= crit_half * tight_tol
                    && aperture_f >= 1.9
                    || self.confirm_streak >= 2
                {
                    self.lens.freeze_at_current();
                    self.finish_single_shot(AfStatus::Locked, sub_ts_ms, dt_ms, false);
                    return;
                }
            } else {
                self.confirm_streak = 0;
            }
            let next_cmd_z = if matches!(fout.source, FusionSource::BorrowedInnerPhase)
                && !fout.lock_permitted
                && residual <= crit_half * 1.20
                && self.cfg.contrast_dfd_enabled
                && !low_contrast
            {
                // Probe flanking local contrast shoulders to corroborate (or refute) an
                // unverified borrowed inner-zone phase jump before permitting green lock.
                self.fuser
                    .next_contrast_bracket_z(
                        cur_total_z,
                        crit_half,
                        self.lens.um_per_step,
                        f64::from(self.contrast_dir),
                    )
                    .clamp(0.0, max_z)
            } else {
                cmd_z
            };
            self.drive_with_shift(profile, next_cmd_z, dt_ms, false);
            if elapsed > 1_150.0 {
                self.finish_single_shot(AfStatus::SnapFallback, sub_ts_ms, dt_ms, false);
            }
            return;
        }

        // 2. Phase-blind zone or 0%-phase camera: AxialMicroDither / AxialVernierTrim gives an
        //    instant backlash-free focus-direction sign and jump before ever moving the main lens!
        if self.cfg.contrast_dfd_enabled
            && !low_contrast
            && matches!(
                self.shift.active_mode,
                SensorShiftMode::AxialMicroDither | SensorShiftMode::AxialVernierTrim
            )
        {
            if dither_obs.valid {
                self.fusion_source = FusionSource::MaskedDfd;
                self.last_confidence = dither_obs.confidence;
                let target_z = (est_lens_z + dither_obs.defocus_um).clamp(0.0, max_z);
                if dither_obs.defocus_um.abs() <= crit_half * 0.78
                    && dither_obs.confidence >= 0.32
                    && masked_c.fv_hi > masked_c.noise_floor_hi * 2.2
                {
                    if matches!(self.shift.active_mode, SensorShiftMode::AxialVernierTrim) {
                        self.shift.apply_vernier_trim(target_z - est_lens_z, dt_ms);
                    } else {
                        self.shift.recenter_axial(dt_ms);
                    }
                    self.lens.freeze_at_current();
                    self.finish_single_shot(AfStatus::Locked, sub_ts_ms, dt_ms, false);
                    return;
                }
                // Check residual from current combined focus plane `est_lens_z + shift.z_um`!
                let step_z = (est_lens_z + 0.85 * dither_obs.defocus_um).clamp(0.0, max_z);
                if matches!(self.shift.active_mode, SensorShiftMode::AxialVernierTrim)
                    && (step_z - est_lens_z).abs() <= self.shift.axial_limit_um()
                {
                    let (need_lens, lz) = self
                        .shift
                        .plan_vernier_split(step_z, est_lens_z, dt_ms, true);
                    if need_lens {
                        self.drive_canonical(profile, lz, profile.actuator().max_velocity_sps);
                    }
                } else {
                    self.drive_with_shift(profile, step_z, dt_ms, false);
                }
                return;
            }
            if masked_c.valid
                && masked_c.fv_lo > masked_c.noise_floor_lo * 1.18
                && self
                    .shift
                    .arm_micro_dither(self.lens.commanded_pulse, crit_half, dt_ms)
            {
                self.fusion_source = FusionSource::MaskedDfd;
                return;
            }
        }

        // 3. Pure optical Stage-3 masked 2-frame DfD / 3-point parabolic contrast bracket search.
        if self.cfg.contrast_dfd_enabled && masked_c.valid {
            let pure_cdaf_body =
                profile.body.phase_detect.array().is_none() || !self.cfg.phase_enabled;
            if !has_phase_like_support
                && !self.size_jumped
                && self.contrast_steps == 0
                && matches!(fout.source, FusionSource::SizeBackup)
                && fout.has_estimate
                && self.fuser.cdaf_pose_count() <= 1
            {
                let size_z = fout.target_z_um.clamp(0.0, max_z);
                if (size_z - cur_total_z).abs() > crit_half * 2.5 {
                    self.size_jumped = true;
                    self.fusion_source = FusionSource::SizeBackup;
                    self.drive_canonical(profile, size_z, profile.actuator().max_velocity_sps);
                    return;
                }
            }
            if matches!(fout.source, FusionSource::MaskedDfd)
                && fout.has_optical_support
                && !unverified_dfd
                && !self.size_jumped
                && self.dfd_jumps < if pure_cdaf_body { 1 } else { 2 }
                && self.contrast_steps == 0
                && self.fuser.cdaf_pose_count() <= 2
            {
                let cmd_z = fout.command_z_um.clamp(0.0, max_z);
                if (cmd_z - cur_total_z).abs() > crit_half * 0.65 {
                    self.dfd_jumps = self.dfd_jumps.saturating_add(1);
                    self.drive_with_shift(profile, cmd_z, dt_ms, false);
                    return;
                }
            }
            self.shift.recenter_axial(dt_ms);
            if !low_contrast && !pure_cdaf_body {
                let next_z = self
                    .fuser
                    .next_contrast_bracket_z(
                        cur_total_z,
                        crit_half,
                        self.lens.um_per_step,
                        f64::from(self.contrast_dir),
                    )
                    .clamp(0.0, max_z);
                if self.fuser.cdaf_pose_count() <= 6
                    && (next_z - cur_total_z).abs() > self.lens.um_per_step * 0.8
                {
                    self.fusion_source = FusionSource::MaskedContrastPeak;
                    self.drive_canonical(profile, next_z, profile.actuator().scan_velocity_sps);
                    if elapsed > 1_150.0 {
                        self.finish_single_shot(AfStatus::SnapFallback, sub_ts_ms, dt_ms, false);
                    }
                    return;
                }
            }
            self.step_simple_contrast_hillclimb(
                profile,
                aperture_f,
                scene,
                HillClimbObs {
                    fv_hi: masked_c.fv_hi,
                    noise_floor: masked_c.noise_floor_hi,
                    canonical_seating: true,
                    continuous: false,
                    dt_ms,
                    sub_ts_ms,
                },
            );
            return;
        }

        // 4. Size-only backup or no enabled optical channel: honest SnapFallback (never false green).
        if elapsed >= 220.0 {
            self.shift.recenter_axial(dt_ms);
            if matches!(fout.source, FusionSource::SizeBackup) && fout.has_estimate {
                self.drive_canonical(
                    profile,
                    fout.command_z_um.clamp(0.0, max_z),
                    profile.actuator().max_velocity_sps,
                );
            }
            self.finish_single_shot(AfStatus::SnapFallback, sub_ts_ms, dt_ms, false);
        }
    }

    fn execute_full_press_snap(
        &mut self,
        profile: &CameraProfile,
        aperture_f: f64,
        scene: &SceneFrame,
        sub_ts_ms: f64,
        dt_ms: f64,
    ) {
        self.bill_cpu_us(profile, 180.0);
        let snap_m = profile.body.default_snap_distance_m();
        if self.cfg.stock_focus_loop || !self.cfg.cooperative_stages {
            // Stock full-press snap drives straight to fixed preset snap distance (e.g. 2.0 m).
            let snap_z = distance_m_to_extension_um(profile, aperture_f, snap_m);
            self.drive_one_leg_nominal(profile, snap_z, profile.actuator().max_velocity_sps);
            self.finish_single_shot(AfStatus::SnapFallback, sub_ts_ms, dt_ms, true);
            return;
        }
        let tracked = self.servo.snap_estimate().or_else(|| {
            self.last_good_fusion.map(|(ref prev_out, t_ms)| {
                TrackedSnapEstimate::from_stage3_fusion(
                    prev_out,
                    t_ms,
                    TrackStatus::Locked,
                    self.track_id.max(1),
                )
            })
        });
        let res = self.snap_resolver.resolve(
            profile,
            &FullPressSnapInput {
                timestamp_ms: sub_ts_ms,
                commanded_pulse: self.lens.commanded_pulse,
                motor_dir: self.lens.motor_dir,
                aperture_f,
                shutter_release_lag_ms: profile.body.shutter_lag_ms(),
                preset_snap_distance_m: Some(snap_m),
                tracked,
                ev: scene.ev,
                scene_unfocusable: !self.cfg.phase_enabled && !self.cfg.contrast_dfd_enabled
                    || scene.ev <= -3.7,
                gyro_rad_s: scene.gyro_rad_s,
                whip_pan: scene.whip_pan_active,
                macro_mode: false,
                focus_limiter: FocusLimiter::Full,
            },
        );
        self.last_confidence = res.in_dof_confidence;
        if matches!(self.shift.active_mode, SensorShiftMode::AxialVernierTrim) {
            let est_lens = self.lens.estimated_open_loop_z_um(profile);
            let (need_lens, lz) =
                self.shift
                    .plan_vernier_split(res.target_z_um, est_lens, dt_ms, false);
            if need_lens {
                self.drive_canonical(profile, lz, profile.actuator().max_velocity_sps);
            }
            self.finish_single_shot(res.status, sub_ts_ms, dt_ms, true);
        } else {
            self.apply_af_command(profile, res.command, sub_ts_ms, dt_ms, true);
        }
    }

    fn step_simple_contrast_hillclimb(
        &mut self,
        profile: &CameraProfile,
        aperture_f: f64,
        scene: &SceneFrame,
        hc: HillClimbObs,
    ) {
        let fv_hi = hc.fv_hi.max(0.0);
        let noise_floor = hc.noise_floor.max(0.35);
        let canonical_seating = hc.canonical_seating;
        let dt_ms = hc.dt_ms;
        let sub_ts_ms = hc.sub_ts_ms;
        let elapsed = (sub_ts_ms - self.s1_start_ms).max(0.0);
        let _ = scene;
        let cur_z = self.lens.estimated_open_loop_z_um(profile);
        let max_z = profile.lens.normal_stroke_um().max(400.0);
        let crit = profile.lens.critical_half_dof_um(aperture_f).max(10.0);

        // Stationary AF-C contrast-hold deadband: once a valid contrast peak is acquired, stay
        // rock-steady with zero lens wobble until a genuine >=28% sustained focus drop occurs.
        if hc.continuous && self.contrast_hold_fv > 0.0 {
            if fv_hi >= self.contrast_hold_fv * 0.72 {
                self.contrast_drop_streak = 0;
                self.badge = LockBadge::Locked;
                self.xray.afc_state_code = 3;
                self.fusion_source = FusionSource::MaskedContrastPeak;
                self.request_settle(hc.sub_ts_ms, hc.dt_ms, false);
                return;
            }
            self.contrast_drop_streak = self.contrast_drop_streak.saturating_add(1);
            if self.contrast_drop_streak < 3 {
                self.badge = LockBadge::Locked;
                self.xray.afc_state_code = 3;
                return;
            }
            // Genuine target motion / scene change: re-open local peak search cleanly.
            self.contrast_hold_fv = 0.0;
            self.contrast_drop_streak = 0;
            self.contrast_drops = 0;
            self.contrast_steps = 0;
            self.best_contrast_fv = fv_hi;
            self.best_contrast_z = cur_z;
            self.prev_contrast_fv = fv_hi;
            self.prev_contrast_z = cur_z;
        }

        // Flat-wall / zero-modulation guard: never walk into macro rail or claim false green lock.
        self.min_contrast_fv = self.min_contrast_fv.min(fv_hi);
        self.max_contrast_fv = self.max_contrast_fv.max(fv_hi);
        self.contrast_steps = self.contrast_steps.saturating_add(1);
        if self.contrast_steps >= 4
            && self.max_contrast_fv < noise_floor * 1.85
            && (self.max_contrast_fv - self.min_contrast_fv) < noise_floor * 1.40
        {
            self.fusion_source = FusionSource::Uninformative;
            self.xray.reason_code = 10;
            if hc.continuous {
                self.badge = LockBadge::Failed;
                self.xray.afc_state_code = 3;
            } else {
                let st = if canonical_seating {
                    AfStatus::SnapFallback
                } else {
                    AfStatus::Failed
                };
                self.finish_single_shot(st, sub_ts_ms, dt_ms, false);
            }
            return;
        }

        self.xray.reason_code = 5;
        self.fusion_source = FusionSource::MaskedContrastPeak;
        let near_peak = (self.contrast_drops >= 1
            || self.best_contrast_fv.max(fv_hi) > noise_floor * 3.8)
            && self.best_contrast_fv.max(fv_hi) > noise_floor * 2.8;
        let step_um = if near_peak {
            (crit * 0.90).clamp(12.0, 42.0)
        } else {
            (crit * 2.25).clamp(26.0, 110.0)
        };

        if fv_hi > self.best_contrast_fv {
            self.best_contrast_fv = fv_hi;
            self.best_contrast_z = cur_z;
        }
        // Reverse immediately when a probe step decreases contrast (including the very first step
        // away from a distant 12.5 m target so 0%-phase cameras never march into the macro rail!).
        let drop_margin = if self.contrast_steps <= 2 {
            noise_floor * 0.14
        } else {
            noise_floor * 0.62
        };
        let was_climbing = self.contrast_steps > 2 && fv_hi + drop_margin < self.prev_contrast_fv;
        let wrong_way_start =
            self.contrast_steps == 2 && fv_hi + drop_margin < self.prev_contrast_fv;
        if self.prev_contrast_fv > 0.0 && (wrong_way_start || was_climbing) {
            self.contrast_dir = -self.contrast_dir;
            // Only count true peak crossings (not the initial wrong-way direction discovery flip).
            if was_climbing {
                self.contrast_drops = self.contrast_drops.saturating_add(1);
            }
        }
        self.prev_contrast_fv = fv_hi;
        self.prev_contrast_z = cur_z;

        let peak_prominence = self.best_contrast_fv - self.min_contrast_fv.min(fv_hi);
        if self.contrast_drops >= 2
            && self.best_contrast_fv > noise_floor * 3.6
            && (self.best_contrast_fv > noise_floor * 5.2 || self.contrast_steps >= 10)
            && peak_prominence > noise_floor * 1.95
        {
            let sps = profile.actuator().scan_velocity_sps;
            if canonical_seating {
                self.drive_canonical(profile, self.best_contrast_z, sps);
            } else {
                self.drive_one_leg_nominal(profile, self.best_contrast_z, sps);
            }
            self.contrast_drops = 0;
            self.contrast_hold_fv = self.best_contrast_fv;
            self.contrast_drop_streak = 0;
            self.last_confidence = (self.best_contrast_fv
                / (self.best_contrast_fv + 2.2 * noise_floor))
                .clamp(0.35, 0.96);
            self.request_settle(sub_ts_ms, dt_ms, false);
            if hc.continuous {
                self.badge = if self.pending_settle && self.settle_ms.is_none() {
                    LockBadge::Focusing
                } else {
                    LockBadge::Locked
                };
                self.xray.afc_state_code = 3;
            } else {
                self.terminal_status = Some(AfStatus::Locked);
                self.badge = if self.pending_settle {
                    LockBadge::Focusing
                } else {
                    LockBadge::Locked
                };
            }
            return;
        }

        let mut next_z = cur_z + f64::from(self.contrast_dir) * step_um;
        if next_z >= max_z {
            next_z = max_z;
            self.contrast_dir = -1;
            if (max_z - self.best_contrast_z) <= step_um * 1.2 {
                self.contrast_drops = self.contrast_drops.saturating_add(1);
            }
        } else if next_z <= 0.0 {
            next_z = 0.0;
            self.contrast_dir = 1;
            if self.best_contrast_z <= step_um * 1.2 {
                self.contrast_drops = self.contrast_drops.saturating_add(1);
            }
        }
        let sps = profile.actuator().scan_velocity_sps;
        if canonical_seating {
            self.drive_canonical(profile, next_z, sps);
        } else {
            self.drive_one_leg_nominal(profile, next_z, sps);
        }
        if !hc.continuous && elapsed > 1_150.0 {
            let st = if canonical_seating {
                AfStatus::SnapFallback
            } else {
                AfStatus::Failed
            };
            self.finish_single_shot(st, sub_ts_ms, dt_ms, false);
        } else if hc.continuous {
            self.badge = LockBadge::Focusing;
            self.xray.afc_state_code = 1;
        }
    }

    fn drive_with_shift(
        &mut self,
        profile: &CameraProfile,
        desired_total_z_um: f64,
        dt_ms: f64,
        allow_recenter: bool,
    ) {
        if matches!(self.shift.active_mode, SensorShiftMode::AxialVernierTrim) {
            let est_lens = self.lens.estimated_open_loop_z_um(profile);
            let (need_lens, lens_z) =
                self.shift
                    .plan_vernier_split(desired_total_z_um, est_lens, dt_ms, allow_recenter);
            if need_lens {
                self.drive_canonical(profile, lens_z, profile.actuator().max_velocity_sps);
            }
        } else {
            self.shift.recenter_axial(dt_ms);
            self.drive_canonical(
                profile,
                desired_total_z_um,
                profile.actuator().max_velocity_sps,
            );
        }
    }

    fn drive_canonical(&mut self, profile: &CameraProfile, target_z_um: f64, sps: u16) {
        let act = profile.actuator();
        let target_p = act.clamp_pos(self.lens.z_um_to_pulse(target_z_um));
        let via = plan_canonical_near_via(
            act,
            self.lens.commanded_pulse,
            self.lens.motor_dir,
            target_p,
            4,
        );
        let clamped_sps = act.clamp_velocity_sps(sps);
        self.lens.command_move(profile, via, target_p, clamped_sps);
    }

    fn drive_one_leg_nominal(&mut self, profile: &CameraProfile, target_z_um: f64, sps: u16) {
        let act = profile.actuator();
        let lash = act.nominal_backlash_steps_i32().max(0);
        let cur_opt = match self.lens.motor_dir {
            gr_af_core::MotorDir::Near => self.lens.commanded_pulse,
            gr_af_core::MotorDir::Far => self.lens.commanded_pulse + lash,
        };
        let desired_p = act.clamp_pos(self.lens.z_um_to_pulse(target_z_um));
        let cmd_p = if desired_p > cur_opt {
            desired_p
        } else if desired_p < cur_opt {
            act.clamp_pos(desired_p - lash)
        } else {
            self.lens.commanded_pulse
        };
        self.lens
            .command_move(profile, None, cmd_p, act.clamp_velocity_sps(sps));
    }

    /// Applies an [`AfCommand`] emitted by a generic single-rate `AfController`
    /// (`BaselineAfController` / `BayesAfController`, `[0, pos_max]` @ `nominal_um_per_step`)
    /// onto `LensPlant`'s physical `KpActuatorPose` coordinates.
    fn apply_single_rate_af_command(
        &mut self,
        profile: &CameraProfile,
        cmd: AfCommand,
        sub_ts_ms: f64,
        dt_ms: f64,
    ) {
        let mapped = match cmd {
            AfCommand::MoveTo {
                target_pulse,
                max_pps,
                flyby,
            } => AfCommand::MoveTo {
                target_pulse: self.lens.from_single_rate_target(profile, target_pulse),
                max_pps,
                flyby,
            },
            AfCommand::MoveVia {
                via_pulse,
                target_pulse,
                max_pps,
            } => {
                let (vp, tp) = self
                    .lens
                    .from_single_rate_via(profile, via_pulse, target_pulse);
                AfCommand::MoveVia {
                    via_pulse: vp,
                    target_pulse: tp,
                    max_pps,
                }
            }
            AfCommand::MoveAndFinish {
                via_pulse,
                target_pulse,
                max_pps,
                status,
            } => {
                let (vp, tp) = match via_pulse {
                    Some(v) => {
                        let (mv, mt) = self.lens.from_single_rate_via(profile, v, target_pulse);
                        (Some(mv), mt)
                    }
                    None => (
                        None,
                        self.lens.from_single_rate_target(profile, target_pulse),
                    ),
                };
                AfCommand::MoveAndFinish {
                    via_pulse: vp,
                    target_pulse: tp,
                    max_pps,
                    status,
                }
            }
            other => other,
        };
        self.apply_af_command(profile, mapped, sub_ts_ms, dt_ms, false);
    }

    fn apply_af_command(
        &mut self,
        profile: &CameraProfile,
        cmd: AfCommand,
        sub_ts_ms: f64,
        dt_ms: f64,
        is_snap_mode: bool,
    ) {
        let act = profile.actuator();
        match cmd {
            AfCommand::MoveTo {
                target_pulse,
                max_pps,
                ..
            } => {
                self.lens.command_move(
                    profile,
                    None,
                    act.clamp_pos(target_pulse),
                    act.clamp_velocity_sps(max_pps),
                );
                self.badge = LockBadge::Focusing;
            }
            AfCommand::MoveVia {
                via_pulse,
                target_pulse,
                max_pps,
            } => {
                self.lens.command_move(
                    profile,
                    Some(act.clamp_pos(via_pulse)),
                    act.clamp_pos(target_pulse),
                    act.clamp_velocity_sps(max_pps),
                );
                self.badge = LockBadge::Focusing;
            }
            AfCommand::Capture { frames } => {
                self.coadd_pending = frames.clamp(1, 8);
                self.badge = LockBadge::Focusing;
            }
            AfCommand::Finish(status) => {
                if matches!(status, AfStatus::Locked) {
                    self.lens.freeze_at_current();
                }
                self.finish_single_shot(status, sub_ts_ms, dt_ms, is_snap_mode);
            }
            AfCommand::MoveAndFinish {
                via_pulse,
                target_pulse,
                max_pps,
                status,
            } => {
                self.lens.command_move(
                    profile,
                    via_pulse.map(|v| act.clamp_pos(v)),
                    act.clamp_pos(target_pulse),
                    act.clamp_velocity_sps(max_pps),
                );
                self.finish_single_shot(status, sub_ts_ms, dt_ms, is_snap_mode);
            }
        }
    }

    fn finish_single_shot(
        &mut self,
        status: AfStatus,
        sub_ts_ms: f64,
        sub_dt_ms: f64,
        is_snap_mode: bool,
    ) {
        self.terminal_status = Some(status);
        // Latch/arm physical `settle_ms` BEFORE `freeze_post_lock` zeroes `last_axial_move_ms` so
        // real voice-coil slew time (`coil_ms > 0`) and any pending axial arrival are included in
        // `settle_ms`. Refusals (`Failed` or non-Snap `SnapFallback`) honestly report `None` (`—`).
        self.shift.cancel_dither();
        let settles = matches!(status, AfStatus::Locked)
            || (is_snap_mode && matches!(status, AfStatus::SnapFallback));
        if settles {
            self.request_settle(sub_ts_ms, sub_dt_ms, is_snap_mode);
            self.badge = if self.pending_settle && self.settle_ms.is_none() {
                LockBadge::Focusing
            } else {
                status_to_badge(status)
            };
        } else {
            self.pending_settle = false;
            self.badge = status_to_badge(status);
        }
        self.shift.freeze_post_lock();
    }

    #[cfg(test)]
    pub(crate) fn arm_pending_move_for_test(&mut self, profile: &CameraProfile, delta_pulses: i32) {
        let act = &profile.lens.actuator;
        let tgt = act.clamp_pos(self.lens.commanded_pulse + delta_pulses);
        self.s1_was_active = true;
        self.s1_start_ms = 0.0;
        self.lens
            .command_move(profile, None, tgt, act.max_velocity_sps);
        self.finish_single_shot(gr_af_core::AfStatus::Locked, 0.0, 1_000.0 / 240.0, false);
    }

    /// Updates strictly post-hoc live Tracking HUD metrics (`Held %`, `Sharp %`, `Drops`, `Swaps`,
    /// `Re-lock ms` [`re_id_ms` / `re_settle_ms`], and `Err cm`) AFTER all causal control is done.
    /// Zero fields of `self.audit` are ever read by any controller, fuser, servo, or tracker!
    fn record_posthoc_tracking_audit(
        &mut self,
        profile: &CameraProfile,
        aperture_f: f64,
        scene: &SceneFrame,
        dt_ms: f64,
    ) {
        let at = scene.audit_target();
        if at.unfocusable {
            self.audit.live_err_cm = None;
            self.audit.live_frame_state = 0;
            return;
        }

        let focus_m = self.focused_distance_m(profile, aperture_f);
        let err_m = (focus_m - at.distance_m).abs().clamp(0.0, 25.0);
        self.audit.live_err_cm = Some(err_m * 100.0);

        let std_coc = standard_coc_um(profile);
        let fl_coc = false_lock_coc_um(profile);
        let (coc_um, _) = self.plane_blur_and_sharpness(profile, aperture_f, at.distance_m);
        let in_dof = coc_um <= std_coc;

        // Spatial target-box alignment against the true active target.
        let tb = self.track_box;
        let tcx = 0.5 * (tb[0] + tb[2]);
        let tcy = 0.5 * (tb[1] + tb[3]);
        let box_on_target = if matches!(self.track_state, TrackState::Lost)
            || matches!(self.badge, LockBadge::Failed)
        {
            false
        } else if at.is_person {
            // Identical arm-agnostic geometric predicate for both System A and System B: focus box
            // center falls on the subject's head/face, or a compact box tightly frames the face.
            let pad_face = pad_box(at.face_box, 0.032);
            let tb_area = ((tb[2] - tb[0]).max(0.01)) * ((tb[3] - tb[1]).max(0.01));
            let center_on_face = tcx >= pad_face[0]
                && tcx <= pad_face[2]
                && tcy >= pad_face[1]
                && tcy <= pad_face[3];
            let tight_face_frame = tb_area <= 0.10
                && box_overlap_frac(at.face_box, tb) >= 0.50
                && box_overlap_frac(tb, pad_face) >= 0.52;
            center_on_face || tight_face_frame
        } else {
            (tcx - at.target_xy[0]).hypot(tcy - at.target_xy[1]) <= 0.11
        };

        // Wrong-subject (crossing person) or foreground-obstacle identity/focus swap detection.
        let swapped_to_other_person = at.other_person.is_some_and(|(ofb, otb, od_m)| {
            let ocx = 0.5 * (ofb[0] + ofb[2]);
            let ocy = 0.5 * (ofb[1] + ofb[3]);
            let fcx = 0.5 * (at.face_box[0] + at.face_box[2]);
            let fcy = 0.5 * (at.face_box[1] + at.face_box[3]);
            let sep = (ocx - fcx).hypot(ocy - fcy);
            let d_other = (tcx - ocx).hypot(tcy - ocy);
            let d_self = (tcx - fcx).hypot(tcy - fcy);
            let box_hijacked = sep > 0.08
                && d_other + 0.035 < d_self
                && (box_overlap_frac(ofb, tb) >= 0.25
                    || (tcx >= otb[0] && tcx <= otb[2] && tcy >= ofb[1] && tcy <= otb[3]));
            let (other_coc, _) = self.plane_blur_and_sharpness(profile, aperture_f, od_m);
            let depth_hijacked = (od_m - at.distance_m).abs() > 0.40
                && coc_um > fl_coc
                && other_coc <= std_coc * 0.92
                && !matches!(self.badge, LockBadge::Coasting);
            box_hijacked || depth_hijacked
        });

        let mut swapped_to_obstacle = false;
        if coc_um > fl_coc && !matches!(self.badge, LockBadge::Coasting) {
            let mut check_obs = |enabled: bool, obs_d: f64, overlaps_roi: bool| {
                if enabled && overlaps_roi && (at.distance_m - obs_d) > 0.35 {
                    let (oc, _) = self.plane_blur_and_sharpness(profile, aperture_f, obs_d);
                    if oc <= std_coc * 0.95
                        && (focus_m - obs_d).abs() < (focus_m - at.distance_m).abs() * 0.55
                    {
                        swapped_to_obstacle = true;
                    }
                }
            };
            let pole_in_roi = self.active_roi[2] >= scene.pole_x - scene.pole_half_w
                && self.active_roi[0] <= scene.pole_x + scene.pole_half_w;
            check_obs(scene.obstacles.pole, scene.pole_distance_m, pole_in_roi);
            check_obs(scene.obstacles.fence, scene.fence_distance_m, true);
            check_obs(
                scene.obstacles.branches,
                scene.branch_distance_m,
                self.active_roi[1] < 0.42,
            );
            check_obs(scene.obstacles.glare, scene.glare_distance_m, true);
        }

        let hijacked = swapped_to_other_person || swapped_to_obstacle;

        // Debounced swap transition counter (counts distinct hijack episodes on both visible & occluded frames).
        if self.audit.ever_held || self.settle_ms.is_some() || self.audit.visible_frames >= 4 {
            if hijacked {
                self.audit.clear_swap_streak = 0;
                self.audit.swap_streak = self.audit.swap_streak.saturating_add(1);
                if !self.audit.in_swap && self.audit.swap_streak >= 2 {
                    self.audit.in_swap = true;
                    self.audit.swaps = self.audit.swaps.saturating_add(1);
                }
            } else {
                self.audit.swap_streak = 0;
                if self.audit.in_swap {
                    self.audit.clear_swap_streak = self.audit.clear_swap_streak.saturating_add(1);
                    if self.audit.clear_swap_streak >= 3 {
                        self.audit.in_swap = false;
                    }
                }
            }
        }

        // Occluded / active whip-pan frame: do not penalize visible `Held %` for clean coasting,
        // and arm post-occlusion `Re-ID / Re-settle` stopwatch upon emergence.
        if at.occluded {
            // Snapping focus onto the occluder during occlusion also triggers a target loss!
            if swapped_to_obstacle && self.audit.ever_held && !self.audit.in_drop {
                self.audit.in_drop = true;
                self.audit.drops = self.audit.drops.saturating_add(1);
            }
            self.audit.prev_occluded = true;
            self.audit.live_frame_state = if hijacked { 5 } else { 3 };
            return;
        }

        let just_emerged = self.audit.prev_occluded;
        self.audit.prev_occluded = false;
        if just_emerged
            && (self.audit.ever_settled || self.audit.ever_held)
            && self.audit.recovery_start_ms.is_none()
        {
            self.audit.recovery_start_ms = Some(scene.timestamp_ms);
            self.audit.pending_re_id_ms = None;
        }

        let on_target = box_on_target && !hijacked;
        let sharp_and_held = on_target && in_dof;

        self.audit.visible_frames = self.audit.visible_frames.saturating_add(1);
        self.audit.err_sq_sum_m2 += err_m * err_m;
        self.audit.err_samples = self.audit.err_samples.saturating_add(1);
        if self.audit.ever_settled {
            self.audit.settled_err_sq_sum_m2 += err_m * err_m;
            self.audit.settled_err_samples = self.audit.settled_err_samples.saturating_add(1);
        }

        if on_target {
            self.audit.held_frames = self.audit.held_frames.saturating_add(1);
            self.audit.ever_held = true;
            self.audit.off_streak = 0;
            if self.audit.in_drop {
                self.audit.on_streak = self.audit.on_streak.saturating_add(1);
                if self.audit.on_streak >= 2 {
                    self.audit.in_drop = false;
                    self.audit.on_streak = 0;
                }
            }
        } else if self.audit.ever_held {
            self.audit.on_streak = 0;
            self.audit.off_streak = self.audit.off_streak.saturating_add(1);
            if !self.audit.in_drop && self.audit.off_streak >= 2 {
                self.audit.in_drop = true;
                self.audit.drops = self.audit.drops.saturating_add(1);
                if self.audit.recovery_start_ms.is_none() {
                    // Back-date by 1 frame to the exact start of the target-loss event.
                    self.audit.recovery_start_ms = Some((scene.timestamp_ms - dt_ms).max(0.0));
                    self.audit.pending_re_id_ms = None;
                }
            }
        }

        let arrived = self.is_optically_arrived();
        if sharp_and_held {
            self.audit.sharp_frames = self.audit.sharp_frames.saturating_add(1);
            if arrived && self.settle_ms.is_some() {
                self.audit.ever_settled = true;
            }
        }

        // Complete post-occlusion / post-whip-pan / post-drop `Re-ID` & `Re-settle` stopwatch.
        if let Some(rec_t0) = self.audit.recovery_start_ms {
            let rec_elapsed = (scene.timestamp_ms - rec_t0).max(0.0);
            let has_id = self.has_valid_causal_target_id();
            if self.audit.pending_re_id_ms.is_none() && has_id && on_target {
                let id_within = (self.frame_arrival_ms + self.stage2_id_cpu_ms).clamp(0.4, dt_ms);
                let rid = rec_elapsed + id_within;
                self.audit.pending_re_id_ms = Some(rid);
                self.audit.last_re_id_ms = Some(rid);
                // Clear prior recovery's `last_re_settle_ms` while this recovery's optical settle
                // is still in flight so `Inspect` never transiently shows `Re-ID > Re-settle`
                // (while the corner Tracking HUD falls back cleanly to `mean_relock_ms`).
                self.audit.last_re_settle_ms = None;
            }
            let tracking_sys = self.cfg.tracking_enabled || self.cfg.oracle_mask;
            let id_ready = !tracking_sys || has_id;
            if sharp_and_held && arrived && id_ready {
                let stage34_ms =
                    (f64::from(self.xray.frame_cpu_ms) - self.stage2_id_cpu_ms).max(0.18);
                let coil_ms = self.shift.last_axial_move_ms.max(0.0);
                let motor_ms = self.lens.last_step_drive_ms.max(0.0);
                let sub_done =
                    (self.frame_arrival_ms + self.stage2_id_cpu_ms + stage34_ms + coil_ms)
                        .max(motor_ms)
                        .clamp(0.6, dt_ms);
                let min_after_reid = self
                    .audit
                    .pending_re_id_ms
                    .map_or(0.6, |rid| rid + stage34_ms + coil_ms);
                let relock = (rec_elapsed + sub_done).max(min_after_reid);
                self.audit.last_re_settle_ms = Some(relock);
                self.audit.relock_sum_ms += relock;
                self.audit.relock_count = self.audit.relock_count.saturating_add(1);
                self.audit.recovery_start_ms = None;
                self.audit.pending_re_id_ms = None;
            }
        }

        self.audit.live_frame_state = if hijacked {
            5
        } else if sharp_and_held {
            1
        } else if on_target {
            2
        } else if self.audit.ever_held {
            4
        } else {
            0
        };
    }

    fn bill_cpu_us(&mut self, profile: &CameraProfile, ref_us_at_800mhz: f64) {
        let scale = (800.0 / f64::from(profile.compute().clock_mhz.max(200))).clamp(0.30, 2.5);
        let us = ref_us_at_800mhz * scale;
        let mw = profile.compute().active_power_mw.max(80.0);
        self.active_cpu_mj += mw * (us * 1e-6);
        self.xray.frame_cpu_ms += (us * 1e-3) as f32;
    }

    /// Extracts strictly-causal live optical & mask X-Ray diagnostics for viewfinder overlays
    /// and the live focus-curve / multi-peak mini-plot.
    fn populate_optical_xray(
        &mut self,
        profile: &CameraProfile,
        roi_obs: &crate::plant::RoiOpticalObs,
        coadd_frames: u8,
    ) {
        self.xray.iso = roi_obs.iso;
        self.xray.exposure_ms = (roi_obs.exposure_us as f32) * 1e-3;
        self.xray.readout_fps = roi_obs.readout_fps as f32;
        self.xray.snr_db = roi_obs.snr_db as f32;
        self.xray.stack_n = coadd_frames.max(1);

        // Subject vs. obstacle-ignore coverage across the 16×16 ROI mask.
        let mut subj_cnt = 0u32;
        let mut obs_cnt = 0u32;
        for i in 0..ROI_GRID_CELLS {
            let s = self.last_mask.subject_weight[i];
            let o = self.last_mask.obstacle_ignore[i];
            if s >= 96 && s >= o {
                subj_cnt += 1;
            } else if o >= 150 && o > s {
                obs_cnt += 1;
            }
        }
        self.xray.mask_subject_frac = subj_cnt as f32 / ROI_GRID_CELLS as f32;
        self.xray.mask_obstacle_frac = obs_cnt as f32 / ROI_GRID_CELLS as f32;

        // Per-zone 3×3 signed phase signal (+near / -far µm) & confidence.
        self.xray.zone_phase_defocus_um = [0.0; 9];
        self.xray.zone_phase_conf = [0.0; 9];
        for z in &roi_obs.pdaf_zones {
            let zi = z.zone_id as usize;
            if zi < 9 && z.in_pdaf_region && z.confidence > 0.05 {
                self.xray.zone_phase_defocus_um[zi] =
                    z.phase_defocus_um.clamp(-4_000.0, 4_000.0) as f32;
                self.xray.zone_phase_conf[zi] = z.confidence.clamp(0.0, 1.0) as f32;
            }
        }

        // Current causal lens+shift extension & contrast focus-curve sample.
        let cur_z = (self.lens.estimated_open_loop_z_um(profile) + self.shift.z_um).max(0.0);
        let max_z = profile.lens.macro_stroke_um().max(500.0);
        self.xray
            .push_curve_sample(cur_z, roi_obs.cdaf.fv_hi, roi_obs.cdaf.noise_floor_est);

        // Extract up to 3 causal phase peaks (multi-peak stripes OR split obstacle vs. subject clusters!).
        self.xray.peaks = [PeakVisual::default(); 3];
        if let Some(ref mp) = roi_obs.multi_peak {
            for (n, pk) in mp.peaks[..usize::from(mp.peak_count).min(3)]
                .iter()
                .enumerate()
            {
                let pz = (cur_z + pk.defocus_um).clamp(0.0, max_z) as f32;
                self.xray.peaks[n] = PeakVisual {
                    z_um: pz,
                    score: pk.peak_score.clamp(0.0, 1.0) as f32,
                    role: if n == 0 { 1 } else { 2 },
                };
            }
        } else {
            // Cluster valid phase cells into up to 2 distinct depth modes (e.g. near fence vs. subject).
            let mut sum_near = 0.0;
            let mut w_near = 0.0;
            let mut sum_far = 0.0;
            let mut w_far = 0.0;
            let mut mean_def = 0.0;
            let mut tot_w = 0.0;
            for cell in &roi_obs.phase_cells {
                if cell.in_pdaf_region && cell.confidence > 0.12 {
                    mean_def += cell.defocus_um * cell.confidence;
                    tot_w += cell.confidence;
                }
            }
            if tot_w > 0.25 {
                mean_def /= tot_w;
                for cell in &roi_obs.phase_cells {
                    if cell.in_pdaf_region && cell.confidence > 0.12 {
                        if cell.defocus_um >= mean_def {
                            sum_near += cell.defocus_um * cell.confidence;
                            w_near += cell.confidence;
                        } else {
                            sum_far += cell.defocus_um * cell.confidence;
                            w_far += cell.confidence;
                        }
                    }
                }
                let split = w_near > 0.8
                    && w_far > 0.8
                    && ((sum_near / w_near) - (sum_far / w_far)).abs() > 38.0;
                if split {
                    let z_n = (cur_z + sum_near / w_near).clamp(0.0, max_z) as f32;
                    let z_f = (cur_z + sum_far / w_far).clamp(0.0, max_z) as f32;
                    let tot = (w_near + w_far).max(1.0);
                    self.xray.peaks[0] = PeakVisual {
                        z_um: z_f,
                        score: (0.45 + 0.55 * (w_far / tot)).clamp(0.2, 0.98) as f32,
                        role: 1,
                    };
                    self.xray.peaks[1] = PeakVisual {
                        z_um: z_n,
                        score: (0.45 + 0.55 * (w_near / tot)).clamp(0.2, 0.98) as f32,
                        role: 2,
                    };
                } else {
                    self.xray.peaks[0] = PeakVisual {
                        z_um: (cur_z + mean_def).clamp(0.0, max_z) as f32,
                        score: (tot_w / (tot_w + 12.0)).clamp(0.25, 0.96) as f32,
                        role: 1,
                    };
                }
            }
        }

        // Default belief readout for stock/Bayes loops (overwritten with exact Stage-3 posterior below).
        if !self.cfg.cooperative_stages {
            if self.cfg.stock_focus_loop {
                if let Some(best) = roi_obs
                    .pdaf_zones
                    .iter()
                    .filter(|z| z.in_pdaf_region && z.confidence > 0.2)
                    .max_by(|a, b| a.contrast_l.total_cmp(&b.contrast_l))
                {
                    let bz = (cur_z + best.phase_defocus_um).clamp(0.0, max_z);
                    self.xray.belief_z_um = bz as f32;
                    self.xray.belief_sigma_um = best.sigma_um.clamp(6.0, 600.0) as f32;
                    self.xray.reason_code = 12; // stock picked highest-contrast zone
                    self.update_peak_roles(bz, 20.0);
                } else {
                    self.xray.belief_z_um = cur_z as f32;
                    self.xray.belief_sigma_um = 140.0;
                    self.xray.reason_code = 13; // stock contrast sweep
                }
            } else if let Some(ref b) = self.bayes_ctrl {
                let ps = b.posterior_summary();
                self.xray.belief_z_um = ps.local_mean_um.clamp(0.0, max_z) as f32;
                self.xray.belief_sigma_um = ps.local_sigma_um.clamp(4.0, 1_200.0) as f32;
                self.xray.reason_code = 1;
                self.update_peak_roles(ps.local_mean_um, 20.0);
            }
        }
    }

    fn update_peak_roles(&mut self, chosen_z_um: f64, _crit_half: f64) {
        let mut best_i = None;
        let mut best_d = f64::INFINITY;
        for (i, pk) in self.xray.peaks.iter().enumerate() {
            if pk.role != 0 {
                let d = (f64::from(pk.z_um) - chosen_z_um).abs();
                if d < best_d {
                    best_d = d;
                    best_i = Some(i);
                }
            }
        }
        if let Some(bi) = best_i {
            for (i, pk) in self.xray.peaks.iter_mut().enumerate() {
                if pk.role != 0 {
                    pk.role = if i == bi { 1 } else { 2 };
                }
            }
        }
    }
}

const fn status_to_badge(s: AfStatus) -> LockBadge {
    match s {
        AfStatus::Locked => LockBadge::Locked,
        AfStatus::SnapFallback => LockBadge::SnapFallback,
        AfStatus::Failed => LockBadge::Failed,
    }
}

fn rect_to_norm(r: RectQ16) -> [f64; 4] {
    [
        q16_to_norm_f64(r.x0_q16),
        q16_to_norm_f64(r.y0_q16),
        q16_to_norm_f64(r.x1_q16),
        q16_to_norm_f64(r.y1_q16),
    ]
}

fn to_q16(v: f64) -> u16 {
    let clamped = if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.5
    };
    norm_f64_to_q16(clamped).unwrap_or(32_768)
}

fn norm_to_rect(b: [f64; 4]) -> RectQ16 {
    let x0 = to_q16(b[0]);
    let y0 = to_q16(b[1]);
    let x1 = to_q16(b[2]).max(x0.saturating_add(16));
    let y1 = to_q16(b[3]).max(y0.saturating_add(16));
    RectQ16 {
        x0_q16: x0,
        y0_q16: y0,
        x1_q16: x1,
        y1_q16: y1,
    }
}

fn roi_around(cx: f64, cy: f64, w: f64, h: f64) -> [f64; 4] {
    let x0 = (cx - 0.5 * w).clamp(0.01, 0.99 - w);
    let y0 = (cy - 0.5 * h).clamp(0.01, 0.99 - h);
    [x0, y0, (x0 + w).min(0.99), (y0 + h).min(0.99)]
}

fn pad_box(b: [f64; 4], pad: f64) -> [f64; 4] {
    let x0 = (b[0] - pad).clamp(0.01, 0.95);
    let y0 = (b[1] - pad).clamp(0.01, 0.95);
    let x1 = (b[2] + pad).clamp(x0 + 0.04, 0.99);
    let y1 = (b[3] + pad).clamp(y0 + 0.04, 0.99);
    [x0, y0, x1, y1]
}

/// Fraction of `target`'s area covered by `probe` (post-hoc audit helper).
fn box_overlap_frac(target: [f64; 4], probe: [f64; 4]) -> f64 {
    let ix0 = target[0].max(probe[0]);
    let iy0 = target[1].max(probe[1]);
    let ix1 = target[2].min(probe[2]);
    let iy1 = target[3].min(probe[3]);
    let inter = (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0);
    let tarea = ((target[2] - target[0]).max(1e-4)) * ((target[3] - target[1]).max(1e-4));
    (inter / tarea).clamp(0.0, 1.0)
}

/// Strictly causal pixel-gradient energy inside a normalized sub-patch of `128×96` RGB24 live view
/// (used by unmasked stock zone-follower in `Tracking` mode; zero ground-truth inputs).
fn sample_rgb_patch_contrast(
    lv_rgb: &[u8; LV_RGB_BYTES],
    cx: f64,
    cy: f64,
    hw: f64,
    hh: f64,
) -> f64 {
    let x0 = (((cx - hw).clamp(0.02, 0.95)) * (LV_WIDTH as f64)) as usize;
    let x1 = (((cx + hw).clamp(0.04, 0.98)) * (LV_WIDTH as f64)) as usize;
    let y0 = (((cy - hh).clamp(0.02, 0.95)) * (LV_HEIGHT as f64)) as usize;
    let y1 = (((cy + hh).clamp(0.04, 0.98)) * (LV_HEIGHT as f64)) as usize;
    let x1 = x1.min(LV_WIDTH - 2).max(x0 + 1);
    let y1 = y1.min(LV_HEIGHT - 2).max(y0 + 1);
    let luma = |px: usize, py: usize| -> i32 {
        let i = (py * LV_WIDTH + px) * 3;
        (77 * i32::from(lv_rgb[i]) + 150 * i32::from(lv_rgb[i + 1]) + 29 * i32::from(lv_rgb[i + 2]))
            >> 8
    };
    let mut grad_sum = 0_u64;
    let mut samples = 0_u64;
    let mut py = y0;
    while py < y1 {
        let mut px = x0;
        while px < x1 {
            let c = luma(px, py);
            let gx = (luma(px + 1, py) - c).unsigned_abs();
            let gy = (luma(px, py + 1) - c).unsigned_abs();
            grad_sum += u64::from(gx + gy);
            samples += 1;
            px += 2;
        }
        py += 2;
    }
    if samples == 0 {
        0.0
    } else {
        (grad_sum as f64) / ((samples as f64) * 64.0)
    }
}

/// Strictly pixel-causal [`MaskTrackBackend`] adapter wrapping [`ClassicalMaskBackend`] to attach
/// a scale-invariant 32-D Q7 hair+face+collar+torso appearance descriptor (`embed_q7`) derived
/// solely from `frame: &FrameView<'_>` RGB pixels (with honest `BackendWork` cycle billing and
/// ZERO ground-truth reads) for multi-person crossover re-identification in `Tracking` mode.
struct CausalReIdBackend<'a> {
    inner: ClassicalMaskBackend<'a>,
    active: bool,
}

impl CausalReIdBackend<'_> {
    fn attach_reid(
        &self,
        frame: &FrameView<'_>,
        cands: &mut [gr_af_vision::tracker::SubjectCandidate],
        mut work: gr_af_vision::tracker::BackendWork,
    ) -> gr_af_vision::tracker::BackendWork {
        if !self.active {
            return work;
        }
        for c in cands.iter_mut() {
            if c.embed_q7.is_none()
                && matches!(
                    c.kind,
                    TargetKind::Face | TargetKind::Head | TargetKind::Person
                )
            {
                if let Some(emb) = extract_causal_person_reid_q7(frame, c.bbox, c.kind) {
                    c.embed_q7 = Some(emb);
                    work.cycles_est = work.cycles_est.saturating_add(6_400);
                }
            }
        }
        work
    }
}

impl MaskTrackBackend for CausalReIdBackend<'_> {
    fn detect_candidates(
        &mut self,
        frame: &FrameView<'_>,
        search_hint: Option<RectQ16>,
        out: &mut [gr_af_vision::tracker::SubjectCandidate; gr_af_vision::tracker::MAX_CANDIDATES],
    ) -> Result<(usize, gr_af_vision::tracker::BackendWork), gr_af_vision::tracker::TrackerError>
    {
        let (n, work) = self.inner.detect_candidates(frame, search_hint, out)?;
        let work = self.attach_reid(frame, &mut out[..n], work);
        Ok((n, work))
    }

    fn detect_candidates_for_tap(
        &mut self,
        frame: &FrameView<'_>,
        search_hint: Option<RectQ16>,
        out: &mut [gr_af_vision::tracker::SubjectCandidate; gr_af_vision::tracker::MAX_CANDIDATES],
    ) -> Result<(usize, gr_af_vision::tracker::BackendWork), gr_af_vision::tracker::TrackerError>
    {
        let (n, work) = self
            .inner
            .detect_candidates_for_tap(frame, search_hint, out)?;
        let work = self.attach_reid(frame, &mut out[..n], work);
        Ok((n, work))
    }

    fn extract_mask_and_embed(
        &mut self,
        frame: &FrameView<'_>,
        roi: RectQ16,
        kind: TargetKind,
        prior: Option<&gr_af_vision::tracker::AppearanceTemplate>,
        out: &mut MaskEmbedOutput,
    ) -> Result<gr_af_vision::tracker::BackendWork, gr_af_vision::tracker::TrackerError> {
        self.inner
            .extract_mask_and_embed(frame, roi, kind, prior, out)
    }

    fn refine_roi(
        &mut self,
        frame: &FrameView<'_>,
        predicted_roi: RectQ16,
        template: &gr_af_vision::tracker::AppearanceTemplate,
    ) -> Result<
        (Option<(RectQ16, i16)>, gr_af_vision::tracker::BackendWork),
        gr_af_vision::tracker::TrackerError,
    > {
        self.inner.refine_roi(frame, predicted_roi, template)
    }

    fn sram_bytes(&self) -> u32 {
        self.inner.sram_bytes()
    }
}

/// Computes a pure-pixel 32-D L2-normalized Q7 appearance embedding over a detected portrait's
/// `[crown/hair, face, collar, upper-torso coat]` zones (reads ONLY `frame` pixels; zero floats
/// beyond normalization; ignores bright neutral metallic mesh spikes).
fn extract_causal_person_reid_q7(
    frame: &FrameView<'_>,
    bbox: RectQ16,
    kind: TargetKind,
) -> Option<[i8; gr_af_vision::tracker::EMBED_DIM]> {
    let w = frame.width();
    let h = frame.height();
    if w < 16 || h < 16 || !bbox.is_valid() {
        return None;
    }
    let b = rect_to_norm(bbox);
    // Normalize anchor box to estimated head region even when `kind == Person`.
    let (fx0, fy0, fx1, fy1) = if matches!(kind, TargetKind::Person) {
        let bw = (b[2] - b[0]).max(0.04);
        let bh = (b[3] - b[1]).max(0.06);
        let cx = 0.5 * (b[0] + b[2]);
        (cx - 0.26 * bw, b[1], cx + 0.26 * bw, b[1] + 0.42 * bh)
    } else {
        (b[0], b[1], b[2], b[3])
    };
    let fcx = 0.5 * (fx0 + fx1);
    let fw = (fx1 - fx0).max(0.03);
    let fh = (fy1 - fy0).max(0.04);

    let sample_zone = |x_half: f64, y_rel0: f64, y_rel1: f64| -> [f64; 3] {
        let mut sum = [0.0_f64; 3];
        let mut wsum = 0.0_f64;
        for iy in 0..4 {
            let fy =
                (fy0 + (y_rel0 + (y_rel1 - y_rel0) * ((iy as f64 + 0.5) / 4.0))).clamp(0.01, 0.989);
            let py = ((fy * h as f64) as usize).min(h - 1);
            for ix in 0..5 {
                let u = ((ix as f64 + 0.5) / 5.0) * 2.0 - 1.0;
                let fx = (fcx + u * x_half * fw).clamp(0.01, 0.989);
                let px = ((fx * w as f64) as usize).min(w - 1);
                let yuv = frame.sample_ycbcr_i8(px, py);
                let y = f64::from(yuv[0]);
                let cb = f64::from(yuv[1]);
                let cr = f64::from(yuv[2]);
                // Down-weight bright achromatic foreground wire/glare outliers strictly by pixel chroma.
                let wt = if y > 62.0 && cb.abs() < 6.0 && cr.abs() < 6.0 {
                    0.2
                } else {
                    1.0
                };
                sum[0] += wt * y;
                sum[1] += wt * cb;
                sum[2] += wt * cr;
                wsum += wt;
            }
        }
        if wsum > 0.1 {
            [sum[0] / wsum, sum[1] / wsum, sum[2] / wsum]
        } else {
            [0.0; 3]
        }
    };

    let hair = sample_zone(0.42, -0.10 * fh, 0.24 * fh);
    let face = sample_zone(0.36, 0.30 * fh, 0.84 * fh);
    let collar = sample_zone(0.44, 0.96 * fh, 1.24 * fh);
    let chest = sample_zone(0.68, 1.26 * fh, 1.85 * fh);
    let torso = sample_zone(0.76, 1.70 * fh, 2.40 * fh);

    let mut feat = [0.0_f64; gr_af_vision::tracker::EMBED_DIM];
    // Hair/crown brightness & contrast against face (strongly separates dark vs. light hair).
    feat[0] = hair[0] * 1.4;
    feat[1] = hair[1] * 1.1;
    feat[2] = hair[2] * 1.1;
    feat[3] = (hair[0] - face[0]) * 1.5;
    feat[4] = (hair[0] - chest[0]) * 1.3;
    // Face tone & chrominance.
    feat[5] = face[0] * 0.8;
    feat[6] = face[1] * 1.1;
    feat[7] = face[2] * 1.1;
    // Collar / scarf appearance & contrast.
    feat[8] = collar[0] * 1.1;
    feat[9] = collar[1] * 1.3;
    feat[10] = collar[2] * 1.3;
    feat[11] = (collar[0] - chest[0]) * 1.1;
    // Upper-chest & mid-torso coat chrominance (strongly separates navy, emerald, ochre, burgundy).
    feat[12] = chest[0] * 1.0;
    feat[13] = chest[1] * 2.4;
    feat[14] = chest[2] * 2.4;
    feat[15] = (chest[1] - chest[2]) * 2.0;
    feat[16] = (chest[1] + chest[2]) * 2.0;
    feat[17] = torso[0] * 1.0;
    feat[18] = torso[1] * 2.4;
    feat[19] = torso[2] * 2.4;
    feat[20] = (torso[1] - torso[2]) * 2.0;
    feat[21] = (torso[1] + torso[2]) * 2.0;
    // Cross-region relational invariants (stable under global lighting/exposure shifts).
    feat[22] = (face[0] - chest[0]) * 1.2;
    feat[23] = (chest[1] - face[1]) * 1.8;
    feat[24] = (chest[2] - face[2]) * 1.8;
    feat[25] = (torso[1] - hair[1]) * 1.6;
    feat[26] = (torso[2] - hair[2]) * 1.6;
    feat[27] = (hair[0] - torso[0]) * 1.4;
    feat[28] = (collar[1] - chest[1]) * 1.4;
    feat[29] = (collar[2] - chest[2]) * 1.4;
    feat[30] = (hair[0] + collar[0] - face[0]) * 1.0;
    feat[31] = chest[1] * 1.5 - chest[2] * 1.5 + hair[0] * 0.8;

    let norm = feat.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm < 4.0 {
        return None;
    }
    let scale = 126.0 / norm;
    let mut out = [0i8; gr_af_vision::tracker::EMBED_DIM];
    for (dst, &v) in out.iter_mut().zip(feat.iter()) {
        *dst = (v * scale).round().clamp(-127.0, 127.0) as i8;
    }
    Some(out)
}
