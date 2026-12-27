//! Modular autofocus system wrapper uniting all 8 presets and per-mechanism switches over the real
//! `#![no_std]` `gr-af-core` and `gr-af-vision` crates plus physical `SensorShiftStage` actuation.

use crate::plant::{
    coc_to_sharpness, diagnostic_oracle_mask, distance_m_to_extension_um, expand_coarse_to_16x16,
    extension_um_to_distance_m, observe_inner_phase_anchor, observe_roi, pdaf_rect_norm,
    BatteryModel, LensPlant, ObserveParams, ROI_GRID_CELLS,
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
    IdlePowerMode, MaskWeights, OperatingMode, PhaseCellObs, SizeDistanceBackup,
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

/// The 3 real-world camera shooting modes.
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ShootingMode {
    #[default]
    SingleShot = 0,
    Continuous = 1,
    FullPressSnap = 2,
}

impl ShootingMode {
    pub const ALL: [Self; 3] = [Self::SingleShot, Self::Continuous, Self::FullPressSnap];

    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Continuous,
            2 => Self::FullPressSnap,
            _ => Self::SingleShot,
        }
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
}

struct HillClimbObs {
    fv_hi: f64,
    noise_floor: f64,
    canonical_seating: bool,
    dt_ms: f64,
}

/// Complete per-system instance telemetry + physical plant state.
pub struct AfSystemInstance {
    pub cfg: AfSystemConfig,
    pub lens: LensPlant,
    pub shift: SensorShiftStage,
    wake_gate: WakeRestGate,
    tracker: SubjectTracker,
    fuser: CooperativeOpticalFuser,
    servo: ContinuousAfServo,
    snap_resolver: FullPressSnapResolver,
    stock_ctrl: BaselineAfController,
    bayes_ctrl: Option<Box<BayesAfController>>,
    // Causal episode state:
    pub badge: LockBadge,
    pub terminal_status: Option<AfStatus>,
    pub lock_time_ms: Option<f64>,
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
    best_contrast_fv: f64,
    best_contrast_z: f64,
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
    /// Last applied user tap (causal).
    applied_tap: Option<[f64; 2]>,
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
            fuser,
            servo,
            snap_resolver,
            stock_ctrl,
            bayes_ctrl,
            badge: LockBadge::Standby,
            terminal_status: None,
            lock_time_ms: None,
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
            best_contrast_fv: 0.0,
            best_contrast_z: start_z_um,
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
        }
    }

    /// Re-arms half-press focus acquisition from the current physical lens position.
    pub fn restart_focus(&mut self, profile: &CameraProfile, aperture_f: f64, now_ms: f64) {
        self.terminal_status = None;
        self.lock_time_ms = None;
        self.badge = LockBadge::Focusing;
        self.s1_start_ms = now_ms;
        self.s1_was_active = true;
        self.coadd_pending = 1;
        self.coadd_accum = 0;
        self.contrast_dir = 1;
        self.prev_contrast_fv = 0.0;
        self.contrast_drops = 0;
        self.best_contrast_fv = 0.0;
        self.confirm_streak = 0;
        self.dither_hint = None;
        self.recorded_first_move = false;
        self.wrong_way_first_step = false;
        self.xray.curve_len = 0;
        self.xray.curve_cursor = 0;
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
        }
        let prev_opt_z = self.lens.true_lens_z_um() + self.shift.z_um;
        self.lens.advance(profile, dt_ms);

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
            self.recorded_first_move = false;
            self.wrong_way_first_step = false;
            let z_subj_eval =
                distance_m_to_extension_um(profile, inp.aperture_f, scene.subject_distance_m);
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

        // Active lateral X-Y IBIS step (stabilization + half-pixel quadrature probe + coil billing).
        let tier = AfFrameRateTier::from_ev(scene.ev);
        let exp_ms = tier.frame_dt_ms().clamp(4.0, 133.0);
        self.shift
            .step_lateral(scene.gyro_rad_s, exp_ms, dt_ms, true);

        // --- Stage 2: Subject / Eye / Obstacle Mask & Sticky ID Tracker (causal 128×96 RGB) ---
        let mut tracker_out: Option<TrackerOutput> = None;
        if self.cfg.tracking_enabled {
            if let Some(out) = self.run_stage2_tracker(&mut inp, dt_ms) {
                tracker_out = Some(out);
            }
        } else {
            // Unmasked systems use user tap box or fixed scene focus area (no eye/obstacle mask).
            let center = scene.user_tap.unwrap_or(scene.subject_xy);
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
            self.active_roi = pad_box(scene.target_box(), 0.035);
            self.track_box = scene.target_box();
            self.last_mask =
                diagnostic_oracle_mask(scene, self.active_roi, self.cfg.mask_grid.side());
            if scene.pole_occluding {
                self.track_state = TrackState::CoastingOccluded;
            } else if self.track_id == 0 {
                self.track_id = 1;
                self.track_state = TrackState::Locked;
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

        // Causal noisy optical observation over `self.active_roi` at `z_lens_true + z_sensor`.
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
                frame_idx: inp.frame_idx,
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
            frame_idx: inp.frame_idx,
        };

        // Sample causal inner-zone phase at Stage-2 CrossZoneLink anchors when enabled.
        let mut cz_anchors =
            [CrossZonePhaseAnchor::new(0.0, 999.0, 0.0, 1.0, 0.0); MAX_CROSS_ZONE_ANCHORS];
        let mut cz_len = 0usize;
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
                        let depth_ratio = f64::from(anc.expected_depth_ratio_q15) / 32_768.0;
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
            // When primary face is in a phase-blind zone and connected person box reaches inside
            // the camera's phase coverage (same tracked person, non-occluded), verify an inner
            // torso/shoulder anchor if not already populated.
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
                            cz_anchors[0] =
                                CrossZonePhaseAnchor::new(def_um, sig_um * 1.15, 0.82, 1.0, ang);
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

        // Wait for multi-frame dark stack completion if accumulating, or active coarse lens slew.
        if self.lens.is_slewing() {
            self.shift.hold_axial_tick(dt_ms, true);
            return;
        }
        if coadd_frames > 1 && self.terminal_status.is_none() {
            self.coadd_accum = self.coadd_accum.saturating_add(1);
            self.xray.stack_k = self.coadd_accum.min(coadd_frames);
            self.xray.stack_n = coadd_frames;
            if self.coadd_accum < coadd_frames.min(2) {
                self.xray.reason_code = 7; // stacking dim frames
                self.shift.hold_axial_tick(dt_ms, true);
                self.bill_cpu_us(profile, 90.0);
                return;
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
            self.execute_full_press_snap(profile, inp.aperture_f, scene, dt_ms);
            return;
        }

        // Single-shot mode holds once locked/finished (until re-triggered by Space or Reset).
        if matches!(inp.shooting_mode, ShootingMode::SingleShot) && self.terminal_status.is_some() {
            self.shift.hold_axial_tick(dt_ms, true);
            return;
        }

        // Dispatch to stock loop, upgraded BayesAfController loop, or full cooperative Stage 3+4!
        let dctx = DispatchCtx {
            profile,
            aperture_f: inp.aperture_f,
            shooting_mode: inp.shooting_mode,
            scene,
            roi_obs: &roi_obs,
            coadd_frames,
            dt_ms,
        };
        if self.cfg.stock_focus_loop {
            self.step_stock_controller(&dctx);
        } else if !self.cfg.cooperative_stages {
            self.step_bayes_only_controller(&dctx);
        } else {
            self.step_cooperative_stages(&dctx, tracker_out.as_ref(), &cz_anchors[..cz_len]);
        }

        // Post-hoc audit: detect if the system snapped onto the passing foreground pole.
        if scene.obstacles.pole && scene.pole_occluding {
            let z_pole = distance_m_to_extension_um(profile, inp.aperture_f, scene.pole_distance_m);
            let z_subj =
                distance_m_to_extension_um(profile, inp.aperture_f, scene.subject_distance_m);
            let eff = self.effective_z_um();
            if (eff - z_pole).abs() < (eff - z_subj).abs() * 0.45 {
                self.occluded_pole_grab = true;
            }
        }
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

        // Apply new user touch-AF tap selection (or clear when user clears tap).
        let out = if self.applied_tap != scene.user_tap {
            self.applied_tap = scene.user_tap;
            if let Some([tx, ty]) = scene.user_tap {
                let pt = PointQ16 {
                    x_q16: to_q16(tx),
                    y_q16: to_q16(ty),
                };
                self.tracker
                    .select_tap(&frame, TapRequest::point(pt), &optics, &mut backend)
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
        self.target_kind_code = match out.target_kind {
            None => 0,
            Some(TargetKind::Eye(EyeSide::Left)) => 1,
            Some(TargetKind::Eye(EyeSide::Right)) => 2,
            Some(TargetKind::Face) => 3,
            Some(TargetKind::Head) => 4,
            Some(TargetKind::Person) => 5,
            Some(TargetKind::GenericTap) => 6,
        };
        self.last_cross_zone = out.cross_zone;
        self.last_size_prior = out.size_prior;

        if out.state.has_active_track() && out.target_box.is_valid() {
            let tb = rect_to_norm(out.target_box);
            self.track_box = tb;
            self.person_box = out.person_box.filter(|r| r.is_valid()).map(rect_to_norm);
            let mroi = if out.mask.roi.is_valid() {
                rect_to_norm(out.mask.roi)
            } else {
                pad_box(tb, 0.03)
            };
            self.active_roi = mroi;

            // Project 16×16 mask through real TileMaskProjection at chosen granularity (16/8/4).
            let side = self.cfg.mask_grid.side();
            let mut proj = TileMaskProjection::empty(side, side);
            if out
                .mask
                .project_to_roi_tiles(usize::from(side), usize::from(side), &mut proj)
                .is_ok()
            {
                if side == 16 {
                    self.last_mask =
                        MaskWeights::fine_16x16(out.mask.subject_weight, out.mask.obstacle_ignore);
                } else if let Some(coarse) =
                    MaskWeights::from_grid(side, side, proj.subject_slice(), proj.obstacle_slice())
                {
                    self.last_mask = expand_coarse_to_16x16(&coarse);
                }
                self.last_tile_proj = proj;
            }
        } else {
            // Searching fallback: initialize soft focus box around center / tap without oracle labels.
            let center = scene.user_tap.unwrap_or(scene.subject_xy);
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

        if matches!(shooting_mode, ShootingMode::Continuous) {
            // Stock continuous AF: reactive un-coasted single-frame phase or contrast hill-climb
            // (no radial-velocity shutter lead, no occlusion gating — snaps onto passing poles!).
            let best_pd = pdaf_zones
                .iter()
                .filter(|z| z.in_pdaf_region && z.contrast_l >= 7.0 && z.confidence >= 0.25)
                .max_by(|a, b| a.contrast_l.total_cmp(&b.contrast_l));
            if let Some(pd) = best_pd {
                let cur_z = self.lens.estimated_open_loop_z_um(profile);
                let target_z =
                    (cur_z + pd.phase_defocus_um).clamp(0.0, profile.lens.macro_stroke_um());
                self.fusion_source = FusionSource::DirectMaskedPhase;
                self.drive_one_leg_nominal(profile, target_z, profile.actuator().max_velocity_sps);
                let crit = profile.lens.critical_half_dof_um(aperture_f).max(8.0);
                self.badge = if pd.phase_defocus_um.abs() <= crit * 1.9 {
                    if self.lock_time_ms.is_none() {
                        self.lock_time_ms =
                            Some((scene.timestamp_ms - self.s1_start_ms).max(dt_ms));
                    }
                    LockBadge::Locked
                } else {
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
                        dt_ms,
                    },
                );
            }
            return;
        }

        // Single-shot: run real `gr_af_core::BaselineAfController`!
        let elapsed = (scene.timestamp_ms - self.s1_start_ms).max(0.0);
        let obs = AfObservation {
            timestamp_ms: elapsed,
            commanded_pulse: self.lens.commanded_pulse,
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
        self.apply_af_command(profile, cmd, elapsed + dt_ms);
        if elapsed > 1_250.0 && self.terminal_status.is_none() {
            self.finish_single_shot(AfStatus::Failed, elapsed);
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
        self.bill_cpu_us(profile, 520.0);
        let elapsed = (scene.timestamp_ms - self.s1_start_ms).max(0.0);
        let obs = AfObservation {
            timestamp_ms: elapsed,
            commanded_pulse: self.lens.commanded_pulse,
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
        let cmd = bayes.step(&obs);
        let summary = bayes.posterior_summary();
        self.last_confidence = summary.mass_in_std.clamp(0.0, 1.0);
        self.fusion_source = if roi_obs.roi_pdaf_fraction > 0.1 {
            FusionSource::DirectMaskedPhase
        } else {
            FusionSource::MaskedDfd
        };
        if matches!(shooting_mode, ShootingMode::Continuous) {
            // Re-run BayesAfController continuously without stopping on terminal Finish.
            match cmd {
                AfCommand::MoveTo {
                    target_pulse,
                    max_pps,
                    ..
                } => self.lens.command_move(profile, None, target_pulse, max_pps),
                AfCommand::MoveVia {
                    via_pulse,
                    target_pulse,
                    max_pps,
                } => self
                    .lens
                    .command_move(profile, Some(via_pulse), target_pulse, max_pps),
                AfCommand::MoveAndFinish {
                    via_pulse,
                    target_pulse,
                    max_pps,
                    status,
                } => {
                    self.lens
                        .command_move(profile, via_pulse, target_pulse, max_pps);
                    self.badge = status_to_badge(status);
                    if matches!(status, AfStatus::Locked) && self.lock_time_ms.is_none() {
                        self.lock_time_ms = Some(elapsed + dt_ms);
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
                    self.badge = status_to_badge(status);
                    if matches!(status, AfStatus::Locked) && self.lock_time_ms.is_none() {
                        self.lock_time_ms = Some(elapsed + dt_ms);
                    }
                    let mut ctx = ControllerContext::new(profile)
                        .with_aperture(aperture_f)
                        .with_operating_mode(OperatingMode::Balanced);
                    ctx.macro_mode = true;
                    if let Some(ref mut b) = self.bayes_ctrl {
                        b.reset(&ctx);
                    }
                }
                AfCommand::Capture { .. } => {}
            }
        } else {
            self.apply_af_command(profile, cmd, elapsed + dt_ms);
            if elapsed > 1_200.0 && self.terminal_status.is_none() {
                self.finish_single_shot(AfStatus::SnapFallback, elapsed);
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
        self.bill_cpu_us(profile, 640.0);
        let elapsed = (scene.timestamp_ms - self.s1_start_ms).max(0.0);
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

        if fout.has_optical_support && fout.target_z_um.is_finite() {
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

        // --- Stage 4A: Continuous AF (`ContinuousAfServo` + occlusion coasting + vernier trim) ---
        if matches!(shooting_mode, ShootingMode::Continuous) {
            if matches!(track_status, TrackStatus::CoastingOccluded) {
                self.badge = LockBadge::Coasting;
            }
            let optical = AfcOpticalObs::from_fusion(&fout).or_else(|| {
                dither_obs.valid.then(|| {
                    AfcOpticalObs::sharp(
                        (est_lens_z + dither_obs.defocus_um).clamp(0.0, max_z),
                        dither_obs.sigma_um,
                    )
                })
            });

            // When phase & cross-zone are absent and no dither reading yet, arm fast ±20 µm dither!
            if optical.is_none()
                && !matches!(track_status, TrackStatus::CoastingOccluded)
                && self.cfg.contrast_dfd_enabled
                && matches!(
                    self.shift.active_mode,
                    SensorShiftMode::AxialMicroDither | SensorShiftMode::AxialVernierTrim
                )
                && self
                    .shift
                    .arm_micro_dither(self.lens.commanded_pulse, crit_half, dt_ms)
            {
                self.fusion_source = FusionSource::MaskedDfd;
                return;
            }

            let afc_out = self.servo.step(&AfcFrameInput {
                timestamp_ms: scene.timestamp_ms,
                commanded_pulse: self.lens.commanded_pulse,
                motor_dir: self.lens.motor_dir,
                aperture_f,
                shutter_release_lag_ms: profile.body.shutter_lag_ms(),
                macro_mode: true,
                track_status,
                track_id: self.track_id,
                gyro_rad_s: scene.gyro_rad_s,
                whip_pan,
                optical,
            });

            if matches!(track_status, TrackStatus::CoastingOccluded) || afc_out.rejected_occluder {
                self.badge = LockBadge::Coasting;
                self.xray.afc_state_code = 4;
                self.xray.reason_code = 11; // coasting behind obstacle, holding subject velocity
                self.shift.hold_axial_tick(dt_ms, true);
                return;
            }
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
                // With AxialVernierTrim, absorb fine AF-C tracking lead & residuals in <2 ms via
                // the ±160 µm voice-coil stage, offloading coarse travel (>96–160 µm) to the lens!
                if matches!(self.shift.active_mode, SensorShiftMode::AxialVernierTrim) {
                    let desired = afc_out.predicted_shutter_z_um.clamp(0.0, max_z);
                    let (need_lens, lens_z) = self
                        .shift
                        .plan_vernier_split(desired, est_lens_z, dt_ms, true);
                    if need_lens {
                        self.drive_canonical(profile, lens_z, profile.actuator().max_velocity_sps);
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
            } else if self.cfg.contrast_dfd_enabled {
                self.step_simple_contrast_hillclimb(
                    profile,
                    aperture_f,
                    scene,
                    HillClimbObs {
                        fv_hi: masked_c.fv_hi,
                        noise_floor: masked_c.noise_floor_hi,
                        canonical_seating: true,
                        dt_ms,
                    },
                );
                return;
            }

            self.last_confidence = afc_out.in_dof_confidence.clamp(0.0, 1.0);
            let close_enough = afc_out.is_in_focus
                || (optical.is_some()
                    && (afc_out.predicted_shutter_z_um - (est_lens_z + self.shift.z_um)).abs()
                        <= std_half * 1.15);
            self.badge = if close_enough {
                if self.lock_time_ms.is_none() {
                    self.lock_time_ms = Some((elapsed + dt_ms).max(dt_ms));
                }
                LockBadge::Locked
            } else {
                LockBadge::Focusing
            };
            return;
        }

        // --- Stage 3 + Sensor-Shift: Single-Shot AF acquisition ---
        // Honest abstention on pitch-dark / featureless flat wall (zero false green locks!).
        let low_contrast = !masked_c.valid || masked_c.fv_hi < masked_c.noise_floor_hi * 1.55;
        if !fout.has_optical_support && low_contrast && elapsed >= 180.0 {
            self.shift.recenter_axial(dt_ms);
            let snap_z = distance_m_to_extension_um(
                profile,
                aperture_f,
                profile.body.default_snap_distance_m(),
            );
            self.drive_canonical(profile, snap_z, profile.actuator().max_velocity_sps);
            self.finish_single_shot(AfStatus::SnapFallback, elapsed + dt_ms);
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

            // Confirm green lock when residual lies well inside DoF and secondary peak is resolved.
            let tight_tol = if aperture_f < 1.9 { 0.62 } else { 0.85 };
            let can_lock = (fout.lock_permitted || fout.in_std_dof_prob >= 0.72)
                && residual <= crit_half * (if aperture_f < 1.9 { 0.75 } else { 1.10 })
                && (!self.cfg.anti_stripe_enabled || fout.secondary_peak_mass <= 0.28)
                && (!matches!(fout.source, FusionSource::MaskedContrastPeak)
                    || masked_c.fv_hi > masked_c.noise_floor_hi * 2.2);
            if can_lock {
                if matches!(self.shift.active_mode, SensorShiftMode::AxialVernierTrim) {
                    // Instant zero-backlash sub-step polish within ±160 µm!
                    let fine_z = fout.target_z_um.clamp(0.0, max_z) - est_lens_z;
                    if fine_z.abs() <= self.shift.axial_limit_um() {
                        self.shift.apply_vernier_trim(fine_z, dt_ms);
                    }
                    self.finish_single_shot(AfStatus::Locked, elapsed + dt_ms);
                    return;
                }
                self.shift.recenter_axial(dt_ms);
                self.confirm_streak = self.confirm_streak.saturating_add(1);
                if self.confirm_streak >= 1
                    && residual <= crit_half * tight_tol
                    && aperture_f >= 1.9
                    || self.confirm_streak >= 2
                {
                    self.finish_single_shot(AfStatus::Locked, elapsed + dt_ms);
                    return;
                }
            } else {
                self.confirm_streak = 0;
            }
            self.drive_with_shift(profile, cmd_z, dt_ms, false);
            if elapsed > 1_150.0 {
                self.finish_single_shot(AfStatus::SnapFallback, elapsed + dt_ms);
            }
            return;
        }

        // 2. Phase-blind zone or 0%-phase camera: AxialMicroDither / AxialVernierTrim gives an
        //    instant backlash-free focus-direction sign and jump before ever moving the main lens!
        if self.cfg.contrast_dfd_enabled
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
                    self.finish_single_shot(AfStatus::Locked, elapsed + dt_ms);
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
            if matches!(fout.source, FusionSource::MaskedDfd) && fout.has_optical_support {
                let cmd_z = fout.command_z_um.clamp(0.0, max_z);
                if (cmd_z - cur_total_z).abs() > crit_half * 0.65 {
                    self.drive_with_shift(profile, cmd_z, dt_ms, false);
                    return;
                }
            }
            self.shift.recenter_axial(dt_ms);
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
                    self.finish_single_shot(AfStatus::SnapFallback, elapsed + dt_ms);
                }
                return;
            }
            self.step_simple_contrast_hillclimb(
                profile,
                aperture_f,
                scene,
                HillClimbObs {
                    fv_hi: masked_c.fv_hi,
                    noise_floor: masked_c.noise_floor_hi,
                    canonical_seating: true,
                    dt_ms,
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
            self.finish_single_shot(AfStatus::SnapFallback, elapsed + dt_ms);
        }
    }

    fn execute_full_press_snap(
        &mut self,
        profile: &CameraProfile,
        aperture_f: f64,
        scene: &SceneFrame,
        dt_ms: f64,
    ) {
        self.bill_cpu_us(profile, 180.0);
        let snap_m = profile.body.default_snap_distance_m();
        if self.cfg.stock_focus_loop || !self.cfg.cooperative_stages {
            // Stock full-press snap drives straight to fixed preset snap distance (e.g. 2.0 m).
            let snap_z = distance_m_to_extension_um(profile, aperture_f, snap_m);
            self.drive_one_leg_nominal(profile, snap_z, profile.actuator().max_velocity_sps);
            self.finish_single_shot(AfStatus::SnapFallback, dt_ms);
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
                timestamp_ms: scene.timestamp_ms,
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
            self.finish_single_shot(res.status, res.drive_time_ms.min(dt_ms).max(2.0));
        } else {
            self.apply_af_command(profile, res.command, res.drive_time_ms.max(dt_ms));
        }
    }

    fn step_simple_contrast_hillclimb(
        &mut self,
        profile: &CameraProfile,
        aperture_f: f64,
        scene: &SceneFrame,
        hc: HillClimbObs,
    ) {
        let fv_hi = hc.fv_hi;
        let noise_floor = hc.noise_floor;
        let canonical_seating = hc.canonical_seating;
        let dt_ms = hc.dt_ms;
        self.xray.reason_code = 5;
        let elapsed = (scene.timestamp_ms - self.s1_start_ms).max(0.0);
        let cur_z = self.lens.estimated_open_loop_z_um(profile);
        let max_z = profile.lens.normal_stroke_um().max(400.0);
        let crit = profile.lens.critical_half_dof_um(aperture_f).max(10.0);
        let step_um = (crit * 2.1).clamp(24.0, 95.0);
        self.fusion_source = FusionSource::MaskedContrastPeak;

        if fv_hi > self.best_contrast_fv {
            self.best_contrast_fv = fv_hi;
            self.best_contrast_z = cur_z;
        }
        if self.prev_contrast_fv > 0.0 && fv_hi + noise_floor * 0.25 < self.prev_contrast_fv {
            self.contrast_dir = -self.contrast_dir;
            self.contrast_drops = self.contrast_drops.saturating_add(1);
        }
        self.prev_contrast_fv = fv_hi;
        self.prev_contrast_z = cur_z;

        if self.contrast_drops >= 2 && self.best_contrast_fv > noise_floor * 2.45 {
            let sps = profile.actuator().scan_velocity_sps;
            if canonical_seating {
                self.drive_canonical(profile, self.best_contrast_z, sps);
            } else {
                self.drive_one_leg_nominal(profile, self.best_contrast_z, sps);
            }
            self.contrast_drops = 0;
            if self.lock_time_ms.is_none() {
                self.lock_time_ms = Some(elapsed + dt_ms);
            }
            self.badge = LockBadge::Locked;
            self.terminal_status = Some(AfStatus::Locked);
            return;
        }

        let mut next_z = cur_z + f64::from(self.contrast_dir) * step_um;
        if next_z >= max_z {
            next_z = max_z;
            self.contrast_dir = -1;
        } else if next_z <= 0.0 {
            next_z = 0.0;
            self.contrast_dir = 1;
        }
        let sps = profile.actuator().scan_velocity_sps;
        if canonical_seating {
            self.drive_canonical(profile, next_z, sps);
        } else {
            self.drive_one_leg_nominal(profile, next_z, sps);
        }
        if elapsed > 1_150.0 {
            let st = if canonical_seating {
                AfStatus::SnapFallback
            } else {
                AfStatus::Failed
            };
            self.finish_single_shot(st, elapsed + dt_ms);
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
        let raw_p = (target_z_um.max(0.0) / self.lens.um_per_step).round() as i32;
        let target_p = act.clamp_pos(raw_p);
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
        let desired_p =
            act.clamp_pos((target_z_um.max(0.0) / self.lens.um_per_step).round() as i32);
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

    fn apply_af_command(&mut self, profile: &CameraProfile, cmd: AfCommand, lock_ms: f64) {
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
            AfCommand::Finish(status) => self.finish_single_shot(status, lock_ms),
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
                self.finish_single_shot(status, lock_ms);
            }
        }
    }

    fn finish_single_shot(&mut self, status: AfStatus, lock_ms: f64) {
        self.terminal_status = Some(status);
        if self.lock_time_ms.is_none() {
            self.lock_time_ms = Some(lock_ms.max(2.0));
        }
        self.badge = status_to_badge(status);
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
