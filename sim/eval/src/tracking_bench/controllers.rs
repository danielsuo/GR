//! Strictly causal deployable `#![no_std]` controllers (`stock_baseline`,
//! `modular_tracker_only`, `modular_servo_only`, `whole_system`, and
//! `whole_system_grmk_{nano,small,med}`) plus the strictly causal physical
//! `oracle_ceiling` reference arm (`is_oracle: true`).
//!
//! Type-level anti-gaming firewall: [`TrackingController::step`] receives only
//! [`CausalTrackingObs`], which contains zero ground-truth fields.

use crate::vision_af::DEFAULT_VISION_WEIGHTS_PATH;
use crate::whole_system::{GrmkTier, LoadedGrmkWeights, ShootingMode};
use gr_af_core::{
    fuse_cross_zone_anchors, reduce_masked_contrast, reduce_masked_phase,
    reduce_masked_phase_centered, AfCommand, AfController, AfObservation, AfStatus, AfcContrastObs,
    AfcFrameInput, AfcOpticalObs, BaselineAfController, BayesAfConfig, BayesAfController,
    CameraProfile, CdafDetail, CdafSample, ConjBracketMode, ConjScheduleConfig, ContinuousAfConfig,
    ContinuousAfServo, ContrastCellObs, ControllerContext, CooperativeFusionInput,
    CooperativeOpticalFuser, CrossZonePhaseAnchor, FocusLimiter, FullPressSnapConfig,
    FullPressSnapInput, FullPressSnapResolver, FusionSource, IdlePowerMode, MaskWeights, MotorDir,
    MultiPeakPhaseObs, PdafZoneSample, PhaseCellObs, PhasePeakCandidate, RoiPriority,
    SizeDistanceBackup, Stage3FusionConfig, TrackStatus, TrackedSnapEstimate, WakeRestConfig,
    WakeRestDecision, WakeRestGate, WakeRestObs, MAX_CROSS_ZONE_ANCHORS,
};
use gr_af_vision::decode::DecodeConfig;
use gr_af_vision::person_head::PersonHeadArena;
use gr_af_vision::tracker::{
    ClassicalMaskBackend, FrameView, GyroSample, PointQ16, SubjectTracker, TapRegime, TapRequest,
    TrackState, TrackerConfig, TrackerOptics, TrackerOutput,
};
use gr_af_vision::weights::OwnedPersonHeadWeights;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use super::world::{LV_HEIGHT, LV_RGB_BYTES, LV_WIDTH, MAX_AXIAL_SHIFT_UM, ROI_CELLS, ROI_SIDE};
use super::{
    ARM_MODULAR_SERVO_ONLY, ARM_MODULAR_TRACKER_ONLY, ARM_ORACLE_CEILING, ARM_STOCK_BASELINE,
    ARM_WHOLE_SYSTEM, ARM_WHOLE_SYSTEM_GRMK_MED, ARM_WHOLE_SYSTEM_GRMK_NANO,
    ARM_WHOLE_SYSTEM_GRMK_SMALL,
};

const CYC_WAKE_GATE: u64 = 3_200;
const CYC_FUSE_16X16: u64 = 88_000;
const CYC_SERVO_STEP: u64 = 56_000;
const CYC_BAYES_STEP: u64 = 64_000;
const CYC_SNAP_RESOLVE: u64 = 24_000;
const CYC_STOCK_STEP: u64 = 48_000;
const MIN_CPU_MS: f64 = 0.04;

const EMPTY_ANCHOR: CrossZonePhaseAnchor = CrossZonePhaseAnchor {
    defocus_um: 0.0,
    sigma_um: 0.0,
    same_object_conf: 0.0,
    depth_ratio: 1.0,
    angular_offset_rad: 0.0,
};

/// Public metadata for one evaluated benchmark arm.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrackingArmInfo {
    pub id: String,
    pub display_name: String,
    pub is_oracle: bool,
    pub backend_tag: String,
}

/// Zero-leakage per-episode context supplied to controllers at `reset`.
#[derive(Debug, Clone, Copy)]
pub struct TrackingEpisodeCtx {
    pub profile: CameraProfile,
    pub aperture_f: f64,
    pub um_per_pulse: f64,
    pub ambient_temp_c: f64,
    pub max_legal_pps: u16,
    pub shooting_mode: ShootingMode,
    pub native_hz: f64,
    pub initial_tap_xy: Option<[f64; 2]>,
    pub preview_lead_ms: f64,
    pub axial_enabled: bool,
}

impl TrackingEpisodeCtx {
    #[inline]
    pub fn cycles_to_ms(&self, cycles: u64) -> f64 {
        let mhz = f64::from(self.profile.compute().clock_mhz.max(100));
        ((cycles as f64) / (mhz * 1_000.0)).max(MIN_CPU_MS)
    }

    #[inline]
    pub fn to_controller_context(&self) -> ControllerContext {
        let mut ctx = ControllerContext::new(&self.profile).with_aperture(self.aperture_f);
        ctx.um_per_pulse = self.um_per_pulse;
        ctx.snap_distance_m = (self.profile.body.default_snap_distance_mm * 1e-3).clamp(0.5, 10.0);
        ctx.shutter_lag_ms = (self.profile.body.shutter_lag_us as f64 * 1e-3).clamp(5.0, 120.0);
        ctx
    }

    #[inline]
    pub fn infinity_pulse(&self) -> i32 {
        let act = self.profile.actuator();
        act.infinity_pos_steps
            .clamp(act.pos_min_steps, act.pos_max_steps)
    }

    #[inline]
    pub fn nominal_opt_z_um(&self, commanded_pulse: i32, motor_dir: MotorDir) -> f64 {
        let lash = self.profile.actuator().nominal_backlash_steps_i32().max(0);
        let opt_p = match motor_dir {
            MotorDir::Near => commanded_pulse,
            MotorDir::Far => commanded_pulse + lash,
        };
        f64::from(opt_p - self.infinity_pulse()) * self.um_per_pulse
    }

    #[inline]
    pub fn z_um_to_opt_pulse(&self, z_um: f64) -> i32 {
        let act = self.profile.actuator();
        let dp = (z_um / self.um_per_pulse.max(0.05)).round() as i32;
        (self.infinity_pulse() + dp).clamp(act.pos_min_steps, act.pos_max_steps)
    }
}

/// Strictly causal sensor + ISP + IMU frame observation (zero ground truth).
pub struct CausalTrackingObs<'a> {
    pub frame_index: usize,
    pub t_delivery_ms: f64,
    pub frame_dt_ms: f64,
    pub commanded_pulse: i32,
    pub motor_dir: MotorDir,
    /// Causal motor-driver busy flag (`true` while an actuator slew is still in flight).
    pub lens_moving: bool,
    pub z_axial_shift_um: f64,
    pub ev: f64,
    pub aperture_f: f64,
    /// Body IMU angular velocity `[yaw, pitch]` (`rad/s`; `[0, 0]` if `!imu.present`).
    pub gyro_rad_s: [f64; 2],
    /// User tap point `[x, y]` delivered on frame 0 for tap episodes (`None` thereafter).
    pub tap_request_xy: Option<[f64; 2]>,
    /// Active ROI `[x0, y0, x1, y1]` sampled by the ISP on this frame.
    pub roi_xyxy: [f64; 4],
    /// Causal noisy `128×96` RGB8 live-view buffer.
    pub rgb_128x96: &'a [u8; LV_RGB_BYTES],
    /// Per-cell `16×16` phase observations over `roi_xyxy`.
    pub phase_cells: &'a [PhaseCellObs; ROI_CELLS],
    /// Per-cell `16×16` multi-band H/V contrast observations over `roi_xyxy`.
    pub contrast_cells: &'a [ContrastCellObs; ROI_CELLS],
    /// Unmasked candidate phase peaks (`0..=3`) over `roi_xyxy`.
    pub unmasked_peaks: &'a [PhasePeakCandidate],
    pub unmasked_peak_width_px: f64,
    pub unmasked_saturated: bool,
    pub unmasked_cdaf: CdafSample,
    /// Unmasked causal mid-band contrast focus value (`w_mid = sqrt(w_hi * w_lo)`) for 3-band CDAF.
    pub unmasked_fv_mid: f64,
    pub unmasked_pdaf_zones: &'a [PdafZoneSample],
    pub in_pdaf_fraction: f64,
    /// Up to `K = 4` causal inner-PDAF reads `(defocus_um, sigma_um)` requested on this frame.
    pub cross_zone_reads: [Option<(f64, f64)>; MAX_CROSS_ZONE_ANCHORS],
}

/// Sealed eval-only current-frame hint passed exclusively to [`OracleTrackingController`].
pub struct OracleTrackingHint<'a> {
    pub in_frame: bool,
    pub focusable: bool,
    pub target_box: [f64; 4],
    pub z_gt_ext_um: f64,
    pub occluded: bool,
    /// True physical optical pulse (including realized per-unit backlash drift; oracle-only).
    pub optical_pulse: i32,
    /// Realized per-unit physical backlash in pulses (nominal + DR drift; oracle-only).
    pub true_backlash_pulses: i32,
    pub oracle_subject_q8: &'a [u8; ROI_CELLS],
    pub oracle_obstacle_q8: &'a [u8; ROI_CELLS],
}

/// Action and strictly arm-agnostic observable telemetry emitted per frame.
#[derive(Debug, Clone, Copy)]
pub struct TrackingAction {
    /// Raw [`AfCommand`] forwarded unmasked to the plant's safety/slew validator.
    pub command: AfCommand,
    /// Desired axial sensor-shift offset (`µm`; `0.0` unless axial policy enabled).
    pub axial_shift_target_um: f64,
    /// Updated ROI `[x0, y0, x1, y1]` for scoring and the next ISP readout.
    pub reported_roi: [f64; 4],
    /// Whether an active track/focus ROI is maintained (`false` when `Searching`/`Lost`).
    pub has_active_roi: bool,
    /// Whether causal target identification succeeded on this frame.
    pub target_identified: bool,
    /// Stage-2 vision/tracker target-ID compute time (`ms`, included in `id_ms`).
    pub vision_id_cpu_ms: f64,
    /// Total frame CPU compute time (`ms`, billed to battery energy).
    pub total_cpu_ms: f64,
    /// Optional AF confirmation indicator (`Some(Locked)` = green beep).
    pub reported_status: Option<AfStatus>,
    /// Active three-regime tap classification when applicable.
    pub tap_regime: TapRegime,
}

/// Strictly causal Stage-2 live-view + IMU input used to position the ISP's
/// AF window on the current frame before reducing `16×16` ROI optical stats.
pub struct CausalVisionObs<'a> {
    pub frame_index: usize,
    pub t_delivery_ms: f64,
    pub frame_dt_ms: f64,
    pub gyro_rad_s: [f64; 2],
    pub tap_request_xy: Option<[f64; 2]>,
    pub prev_roi_xyxy: [f64; 4],
    pub rgb_128x96: &'a [u8; LV_RGB_BYTES],
}

/// Causal ROI and inner-PDAF anchor selection passed to the ISP stats block.
#[derive(Debug, Clone, Copy)]
pub struct CausalRoiRequest {
    pub roi_xyxy: [f64; 4],
    pub cross_zone_xy: [Option<[f64; 2]>; MAX_CROSS_ZONE_ANCHORS],
}

/// Strictly causal controller trait (`is_oracle == false`).
pub trait TrackingController {
    fn info(&self) -> TrackingArmInfo;
    fn reset(&mut self, ctx: &TrackingEpisodeCtx);
    /// Runs the pre-trigger preview window (`preview_mj`, `max_rolling_duty_frac`).
    fn run_preview(&mut self, _ctx: &TrackingEpisodeCtx, _ev: f64) -> (f64, f64) {
        (0.0, 0.0)
    }
    /// Selects the current frame's AF window from causal live-view RGB + gyro.
    fn prepare_roi(&mut self, vobs: &CausalVisionObs<'_>) -> CausalRoiRequest {
        CausalRoiRequest {
            roi_xyxy: vobs.prev_roi_xyxy,
            cross_zone_xy: [None; MAX_CROSS_ZONE_ANCHORS],
        }
    }
    /// Optional faster contrast-AF readout cadence (`Hz`) requested during an active
    /// fly-by scan (capped by `profile.sensor().max_contrast_rate_hz` in the runner).
    /// Returning `None` keeps the standard single tick per live-view frame.
    fn requested_substep_hz(&self) -> Option<f64> {
        None
    }
    fn step(&mut self, obs: &CausalTrackingObs<'_>) -> TrackingAction;
}

/// Diagnostic causal-kinematics ceiling trait (`is_oracle == true`).
pub trait OracleTrackingController {
    fn info(&self) -> TrackingArmInfo;
    fn reset(&mut self, ctx: &TrackingEpisodeCtx);
    fn step(
        &mut self,
        obs: &CausalTrackingObs<'_>,
        hint: &OracleTrackingHint<'_>,
    ) -> TrackingAction;
}

#[inline]
pub(super) fn clamp_box(b: [f64; 4]) -> [f64; 4] {
    let w = (b[2] - b[0]).clamp(0.04, 0.90);
    let h = (b[3] - b[1]).clamp(0.04, 0.90);
    let cx = (0.5 * (b[0] + b[2])).clamp(0.5 * w, 1.0 - 0.5 * w);
    let cy = (0.5 * (b[1] + b[3])).clamp(0.5 * h, 1.0 - 0.5 * h);
    [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h]
}

#[inline]
pub(super) fn tap_box_around(pt: [f64; 2]) -> [f64; 4] {
    clamp_box([pt[0] - 0.06, pt[1] - 0.065, pt[0] + 0.06, pt[1] + 0.065])
}

#[inline]
pub(super) fn center_default_box() -> [f64; 4] {
    [0.42, 0.36, 0.58, 0.54]
}

pub(super) fn cached_person_head() -> Option<&'static OwnedPersonHeadWeights> {
    static WEIGHTS: OnceLock<Option<Box<OwnedPersonHeadWeights>>> = OnceLock::new();
    WEIGHTS
        .get_or_init(|| {
            let candidates = [
                PathBuf::from(DEFAULT_VISION_WEIGHTS_PATH),
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../")
                    .join(DEFAULT_VISION_WEIGHTS_PATH),
            ];
            for path in &candidates {
                if let Ok(raw) = fs::read(path) {
                    let mut owned = Box::new(OwnedPersonHeadWeights::new());
                    if owned.load_from_q7_bytes(&raw).is_ok()
                        && owned.as_weights().validate().is_ok()
                    {
                        return Some(owned);
                    }
                }
            }
            None
        })
        .as_deref()
}

// =============================================================================
// 1. Stock Baseline Controller (`stock_baseline`, `is_oracle: false`)
// =============================================================================

/// Honest camera-agnostic stock autofocus baseline:
/// - Drives real [`gr_af_core::BaselineAfController`] in AF-S and phase-blind
///   contrast scans (loose rectangular ROI, `RoiPriority::AutoArea`, no obstacle
///   mask, no cross-zone phase bridge).
/// - Standard local-contrast/luma box follower in dynamic/AF-C tracking (follows
///   visible local contrast/skin centroid without L2 identity re-ID, frozen
///   occlusion coasting, or 3-regime corner/PSR tap pinning).
/// - Preset snap distance in `Full-Press Snap`.
pub struct StockTrackingController {
    ctx: Option<TrackingEpisodeCtx>,
    base_af: BaselineAfController,
    roi: [f64; 4],
    tap_active: bool,
    ref_luma: [i16; 16],
    has_template: bool,
    terminal: Option<AfStatus>,
    scan_dir: i32,
    prev_fv: f64,
    cdaf_settled: bool,
    cdaf_peak_fv: f64,
}

impl Default for StockTrackingController {
    fn default() -> Self {
        Self::new()
    }
}

impl StockTrackingController {
    pub fn new() -> Self {
        Self {
            ctx: None,
            base_af: BaselineAfController::new(),
            roi: center_default_box(),
            tap_active: false,
            ref_luma: [0; 16],
            has_template: false,
            terminal: None,
            scan_dir: 1,
            prev_fv: 0.0,
            cdaf_settled: false,
            cdaf_peak_fv: 0.0,
        }
    }

    fn capture_patch4x4(rgb: &[u8; LV_RGB_BYTES], roi: [f64; 4]) -> [i16; 16] {
        let mut out = [0i16; 16];
        let b = clamp_box(roi);
        for r in 0..4 {
            let ny = b[1] + (r as f64 + 0.5) * 0.25 * (b[3] - b[1]);
            let py = ((ny * LV_HEIGHT as f64) as usize).min(LV_HEIGHT - 1);
            for c in 0..4 {
                let nx = b[0] + (c as f64 + 0.5) * 0.25 * (b[2] - b[0]);
                let px = ((nx * LV_WIDTH as f64) as usize).min(LV_WIDTH - 1);
                let off = (py * LV_WIDTH + px) * 3;
                out[r * 4 + c] =
                    (i16::from(rgb[off]) + 2 * i16::from(rgb[off + 1]) + i16::from(rgb[off + 2]))
                        >> 2;
            }
        }
        out
    }

    /// Naive stock local-SAD template + contrast update (updates template every
    /// frame without Shi-Tomasi corner / PSR / L2-ID / occlusion freeze).
    fn update_stock_box(&mut self, rgb: &[u8; LV_RGB_BYTES], allow_global_acq: bool) {
        if !self.has_template {
            if allow_global_acq {
                // Stock wide-area face/contrast pickup picks strongest warm/contrast region.
                if let Some(found) = find_salient_region(rgb) {
                    self.roi = found;
                }
            }
            self.ref_luma = Self::capture_patch4x4(rgb, self.roi);
            self.has_template = true;
            return;
        }
        let w = (self.roi[2] - self.roi[0]).clamp(0.08, 0.22);
        let h = (self.roi[3] - self.roi[1]).clamp(0.09, 0.24);
        let cx0 = 0.5 * (self.roi[0] + self.roi[2]);
        let cy0 = 0.5 * (self.roi[1] + self.roi[3]);
        let mut best_cost = i32::MAX;
        let mut best_c = [cx0, cy0];
        for dy in -3..=3 {
            for dx in -3..=3 {
                let cx = (cx0 + f64::from(dx) * 0.014).clamp(0.5 * w, 1.0 - 0.5 * w);
                let cy = (cy0 + f64::from(dy) * 0.014).clamp(0.5 * h, 1.0 - 0.5 * h);
                let cand = [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h];
                let patch = Self::capture_patch4x4(rgb, cand);
                let mut sad = 0i32;
                for (&p, &r) in patch.iter().zip(self.ref_luma.iter()) {
                    sad += i32::from((p - r).abs());
                }
                // Tiny tie-break favoring center only when strictly lower SAD wins on noise.
                let reg = (dx * dx + dy * dy) / 2;
                let cost = sad + reg;
                if cost < best_cost {
                    best_cost = cost;
                    best_c = [cx, cy];
                }
            }
        }
        self.roi = clamp_box([
            best_c[0] - 0.5 * w,
            best_c[1] - 0.5 * h,
            best_c[0] + 0.5 * w,
            best_c[1] + 0.5 * h,
        ]);
        // Unconditional template update (classic stock drift/occluder overwrite).
        let cur = Self::capture_patch4x4(rgb, self.roi);
        for (slot, &c) in self.ref_luma.iter_mut().zip(cur.iter()) {
            *slot = (*slot * 3 + c) >> 2;
        }
    }

    fn build_af_obs(&self, obs: &CausalTrackingObs<'_>) -> AfObservation {
        make_base_af_obs(
            obs,
            self.roi,
            obs.unmasked_pdaf_zones.to_vec(),
            obs.unmasked_cdaf,
        )
    }
}

fn make_base_af_obs(
    obs: &CausalTrackingObs<'_>,
    roi: [f64; 4],
    pdaf_zones: Vec<PdafZoneSample>,
    cdaf: CdafSample,
) -> AfObservation {
    AfObservation {
        timestamp_ms: obs.t_delivery_ms,
        commanded_pulse: obs.commanded_pulse,
        motor_dir: obs.motor_dir,
        roi_norm: [0.5 * (roi[0] + roi[2]), 0.5 * (roi[1] + roi[3])],
        pdaf_zones,
        cdaf,
        ev: obs.ev,
        iso: 200,
        exposure_us: ((obs.frame_dt_ms * 800.0).round() as u32).clamp(125, 133_000),
        frame_dt_ms: obs.frame_dt_ms,
        coadded_frames: 1,
        gyro_rad_s: obs.gyro_rad_s,
        aperture_f: obs.aperture_f,
        subject_hint: None,
    }
}

fn find_salient_region(rgb: &[u8; LV_RGB_BYTES]) -> Option<[f64; 4]> {
    // Simple 16×12 coarse skin+contrast cell scan (representative stock auto-area pickup).
    let mut best_score = 18i32;
    let mut best_xy = None;
    for gy in 1..11usize {
        for gx in 1..15usize {
            let px = gx * 8 + 4;
            let py = gy * 8 + 4;
            let off = (py * LV_WIDTH + px) * 3;
            let r = i32::from(rgb[off]);
            let g = i32::from(rgb[off + 1]);
            let b = i32::from(rgb[off + 2]);
            let warm = if r > g + 12 && g > b + 6 && r > 60 {
                (r - b).min(90)
            } else {
                0
            };
            let off_l = (py * LV_WIDTH + px.saturating_sub(3)) * 3;
            let grad = (r - i32::from(rgb[off_l])).abs() / 3;
            let center_bonus = 10 - ((gx as i32 - 7).abs() + (gy as i32 - 5).abs());
            let score = warm + grad + center_bonus.max(0);
            if score > best_score {
                best_score = score;
                best_xy = Some([
                    (px as f64) / LV_WIDTH as f64,
                    (py as f64) / LV_HEIGHT as f64,
                ]);
            }
        }
    }
    best_xy.map(|c| clamp_box([c[0] - 0.065, c[1] - 0.08, c[0] + 0.065, c[1] + 0.08]))
}

impl TrackingController for StockTrackingController {
    fn info(&self) -> TrackingArmInfo {
        TrackingArmInfo {
            id: ARM_STOCK_BASELINE.to_owned(),
            display_name: "Stock single-loop baseline (unmasked box, no ID/tap guard)".to_owned(),
            is_oracle: false,
            backend_tag: "stock_unmasked".to_owned(),
        }
    }

    fn reset(&mut self, ctx: &TrackingEpisodeCtx) {
        self.ctx = Some(*ctx);
        self.base_af = BaselineAfController::new();
        self.base_af.reset(&ctx.to_controller_context());
        if let Some(pt) = ctx.initial_tap_xy {
            self.roi = tap_box_around(pt);
            self.tap_active = true;
        } else {
            self.roi = center_default_box();
            self.tap_active = false;
        }
        self.has_template = false;
        self.terminal = None;
        self.scan_dir = 1;
        self.prev_fv = 0.0;
        self.cdaf_settled = false;
        self.cdaf_peak_fv = 0.0;
    }

    fn run_preview(&mut self, ctx: &TrackingEpisodeCtx, _ev: f64) -> (f64, f64) {
        // Stock camera runs basic un-gated metering/AF box polling during active live-view lead-in.
        let mw = ctx.profile.compute().active_power_mw * 0.08;
        (mw * ctx.preview_lead_ms * 1e-3, 0.0)
    }

    fn prepare_roi(&mut self, vobs: &CausalVisionObs<'_>) -> CausalRoiRequest {
        if let Some(pt) = vobs.tap_request_xy {
            self.roi = tap_box_around(pt);
            self.tap_active = true;
            self.has_template = false;
        }
        let omega = vobs.gyro_rad_s[0].hypot(vobs.gyro_rad_s[1]);
        let is_afc = self
            .ctx
            .is_some_and(|c| matches!(c.shooting_mode, ShootingMode::AfContinuous));
        if (is_afc && omega < 3.5) || !self.has_template {
            self.update_stock_box(vobs.rgb_128x96, !self.tap_active);
        }
        CausalRoiRequest {
            roi_xyxy: self.roi,
            cross_zone_xy: [None; MAX_CROSS_ZONE_ANCHORS],
        }
    }

    fn step(&mut self, obs: &CausalTrackingObs<'_>) -> TrackingAction {
        let Some(ctx) = self.ctx else {
            return idle_action(obs.roi_xyxy);
        };
        let act = ctx.profile.actuator();
        let cpu_ms = ctx.cycles_to_ms(CYC_STOCK_STEP);

        let (raw_cmd, status) = match ctx.shooting_mode {
            ShootingMode::FullPressSnap => {
                if let Some(st) = self.terminal {
                    (AfCommand::Capture { frames: 1 }, Some(st))
                } else {
                    let snap_m = (ctx.profile.body.default_snap_distance_mm * 1e-3).clamp(0.8, 5.0);
                    let z_snap = gr_sim_camera::whole_system::VideoSceneSpec::dist_to_ext_um(
                        &ctx.profile,
                        ctx.aperture_f,
                        snap_m,
                    );
                    let p = ctx.z_um_to_opt_pulse(z_snap);
                    self.terminal = Some(AfStatus::SnapFallback);
                    (
                        AfCommand::MoveAndFinish {
                            via_pulse: None,
                            target_pulse: p,
                            max_pps: ctx.max_legal_pps,
                            status: AfStatus::SnapFallback,
                        },
                        Some(AfStatus::SnapFallback),
                    )
                }
            }
            ShootingMode::AfSingle => {
                if let Some(st) = self.terminal {
                    (AfCommand::Capture { frames: 1 }, Some(st))
                } else if obs.lens_moving {
                    // Single-shot `BaselineAfController` expects settled frames between moves.
                    (AfCommand::Capture { frames: 1 }, None)
                } else {
                    let af_obs = self.build_af_obs(obs);
                    let c = self.base_af.step(&af_obs);
                    let st = match c {
                        AfCommand::Finish(s) | AfCommand::MoveAndFinish { status: s, .. } => {
                            self.terminal = Some(s);
                            Some(s)
                        }
                        _ => None,
                    };
                    (c, st)
                }
            }
            ShootingMode::AfContinuous => {
                // Stock AF-C: proportional unmasked nearest/strongest phase jump when in PDAF
                // (no velocity lead, no occlusion coast, snaps straight onto closer obstacles),
                // or reactive single-direction contrast hill-climb when phase is unavailable.
                if let Some(pk) = obs.unmasked_peaks.first() {
                    self.cdaf_settled = false;
                    // Stock proportional gain without velocity lead or anti-backlash via.
                    let dz_um = pk.defocus_um * 0.78;
                    let dp = (dz_um / ctx.um_per_pulse.max(0.05)).round() as i32;
                    let r_std = ctx
                        .profile
                        .lens
                        .half_dof_um(ctx.aperture_f, ctx.profile.lens.coc_standard_um);
                    if pk.defocus_um.abs() <= 0.85 * r_std {
                        (AfCommand::Capture { frames: 1 }, Some(AfStatus::Locked))
                    } else {
                        let target =
                            (obs.commanded_pulse + dp).clamp(act.pos_min_steps, act.pos_max_steps);
                        let pps = (act.scan_velocity_sps.max(ctx.max_legal_pps / 2))
                            .min(ctx.max_legal_pps);
                        (
                            AfCommand::MoveTo {
                                target_pulse: target,
                                max_pps: pps,
                                flyby: false,
                            },
                            None,
                        )
                    }
                } else {
                    // Stock contrast-only hill-climb wobble scan.
                    let fv = obs.unmasked_cdaf.fv_hi;
                    let r_std = ctx
                        .profile
                        .lens
                        .half_dof_um(ctx.aperture_f, ctx.profile.lens.coc_standard_um);
                    let step_um = (0.95 * r_std).clamp(16.0, 95.0);
                    let step_p = ((step_um / ctx.um_per_pulse.max(0.05)).round() as i32).max(2);
                    if self.cdaf_settled {
                        if fv < self.cdaf_peak_fv * 0.76 {
                            self.cdaf_settled = false;
                            self.cdaf_peak_fv = fv;
                        }
                        self.prev_fv = fv;
                        (AfCommand::Capture { frames: 1 }, Some(AfStatus::Locked))
                    } else if obs.frame_index > 0 && fv + 0.004 < self.prev_fv {
                        if self.prev_fv >= 0.14 && fv >= self.prev_fv * 0.80 {
                            // Crest passed: step back one notch and declare lock.
                            self.cdaf_settled = true;
                            self.cdaf_peak_fv = self.prev_fv;
                            let back = (obs.commanded_pulse - self.scan_dir * step_p)
                                .clamp(act.pos_min_steps, act.pos_max_steps);
                            self.prev_fv = fv;
                            (
                                AfCommand::MoveTo {
                                    target_pulse: back,
                                    max_pps: act.scan_velocity_sps.min(ctx.max_legal_pps),
                                    flyby: false,
                                },
                                Some(AfStatus::Locked),
                            )
                        } else {
                            self.scan_dir = -self.scan_dir;
                            let next = (obs.commanded_pulse + self.scan_dir * step_p)
                                .clamp(act.pos_min_steps, act.pos_max_steps);
                            self.prev_fv = fv;
                            (
                                AfCommand::MoveTo {
                                    target_pulse: next,
                                    max_pps: act.scan_velocity_sps.min(ctx.max_legal_pps),
                                    flyby: false,
                                },
                                None,
                            )
                        }
                    } else {
                        let mut next = obs.commanded_pulse + self.scan_dir * step_p;
                        if next > act.pos_max_steps || next < act.pos_min_steps {
                            self.scan_dir = -self.scan_dir;
                            next = (obs.commanded_pulse + self.scan_dir * step_p)
                                .clamp(act.pos_min_steps, act.pos_max_steps);
                        }
                        self.prev_fv = fv;
                        (
                            AfCommand::MoveTo {
                                target_pulse: next,
                                max_pps: act.scan_velocity_sps.min(ctx.max_legal_pps),
                                flyby: false,
                            },
                            None,
                        )
                    }
                }
            }
        };

        TrackingAction {
            command: raw_cmd,
            axial_shift_target_um: 0.0,
            reported_roi: self.roi,
            has_active_roi: true,
            target_identified: true,
            vision_id_cpu_ms: cpu_ms * 0.5,
            total_cpu_ms: cpu_ms,
            reported_status: status,
            tap_regime: TapRegime::None,
        }
    }
}

// =============================================================================
// 2. Real 4-Stage `#![no_std]` Cooperative Controller (`af/vision` + `af/core`)
// =============================================================================

/// Stage-2 neural vs zero-weight classical mask + re-ID backend selection.
#[derive(Clone)]
pub enum Stage2Backend {
    /// Zero-extra-weight `ClassicalMaskBackend` + pinned self-trained `PersonHead-Nano` Q7.
    ZeroWeightClassical,
    /// Validated `GRMK v1` (`NANO`, `SMALL`, or `MED`) signed-`s8` `MaskEmbedHead` (`MaskTrackBackend`).
    Grmk(LoadedGrmkWeights),
}

/// Configuration selecting full `whole_system` or factorized modular ablations.
#[derive(Clone)]
pub enum CooperativeMode {
    /// Full 4-stage pipeline (`WakeRestGate` + `SubjectTracker`/`TapRegime`/`MaskTrackBackend` +
    /// `CooperativeOpticalFuser` + `ContinuousAfServo`/`BayesAfController`/`FullPressSnapResolver`).
    FullWholeSystem(Stage2Backend),
    /// Modular ablation: Stage-2 `SubjectTracker` + stock unmasked focus loop.
    ModularTrackerOnly,
    /// Modular ablation: Stages 1+3+4 focus/servo/snap + loose unmasked box (no Stage-2 tracker).
    ModularServoOnly,
}

#[derive(Debug, Clone, Copy)]
struct PreparedStage2 {
    cycles: u64,
    whip_pan: bool,
    reframe_ratio: f64,
    size_backup: Option<SizeDistanceBackup>,
    anchors: [Option<([f64; 2], f64, f64)>; MAX_CROSS_ZONE_ANCHORS],
}

impl Default for PreparedStage2 {
    fn default() -> Self {
        Self {
            cycles: 0,
            whip_pan: false,
            reframe_ratio: 1.0,
            size_backup: None,
            anchors: [None; MAX_CROSS_ZONE_ANCHORS],
        }
    }
}

pub struct CooperativeTrackingController {
    mode: CooperativeMode,
    ctx: Option<TrackingEpisodeCtx>,
    // Stage 1: `#![no_std]` WakeRestGate (power & <=2.5% preview duty governor).
    wake_gate: WakeRestGate,
    // Stage 2: `#![no_std]` SubjectTracker + 3-regime TapRegime + MaskTrackBackend
    // (`ClassicalMaskBackend` + pinned `PersonHead-Nano` Q7 + optional `GRMK v1` `MaskEmbedHead`).
    tracker: SubjectTracker,
    optics: TrackerOptics,
    person_arena: Box<PersonHeadArena>,
    grmk_scratch: Vec<i8>,
    last_person_probe_ms: f64,
    // Stage 3: `#![no_std]` CooperativeOpticalFuser.
    fusion_cfg: Stage3FusionConfig,
    fuser: CooperativeOpticalFuser,
    // Stage 4: `#![no_std]` ContinuousAfServo + BayesAfController(SpotTap) + FullPressSnapResolver.
    servo: ContinuousAfServo,
    bayes: BayesAfController,
    snap: FullPressSnapResolver,
    // Causal per-episode runtime state (zero ground truth!).
    roi: [f64; 4],
    mask: MaskWeights,
    last_t_ms: Option<f64>,
    last_track_status: TrackStatus,
    last_track_id: u32,
    last_tap_regime: TapRegime,
    prepared_s2: PreparedStage2,
    terminal: Option<AfStatus>,
    stock_fallback: BaselineAfController,
    anchored_dist: bool,
}

impl CooperativeTrackingController {
    pub fn new(mode: CooperativeMode) -> Self {
        let scratch_len = match &mode {
            CooperativeMode::FullWholeSystem(Stage2Backend::Grmk(w)) => w.receipt.scratch_bytes,
            _ => 0,
        };
        let default_cam = &gr_af_core::profiles::RICOH_GR4;
        let tcfg = Self::make_tracker_config(&mode);
        let tracker = SubjectTracker::new(tcfg)
            .unwrap_or_else(|_| SubjectTracker::new(TrackerConfig::DEFAULT).expect("valid cfg"));
        let optics = TrackerOptics::from_camera_profile(default_cam).expect("valid default optics");
        Self {
            mode,
            ctx: None,
            wake_gate: WakeRestGate::new(default_cam, WakeRestConfig::default()),
            tracker,
            optics,
            person_arena: Box::new(PersonHeadArena::new()),
            grmk_scratch: vec![0i8; scratch_len],
            last_person_probe_ms: -1_000.0,
            fusion_cfg: Stage3FusionConfig::default(),
            fuser: CooperativeOpticalFuser::new(default_cam, Stage3FusionConfig::default()),
            servo: ContinuousAfServo::new(default_cam, ContinuousAfConfig::balanced()),
            bayes: Self::make_bayes(default_cam, 22.0, RoiPriority::AutoArea),
            snap: FullPressSnapResolver::new(FullPressSnapConfig::default()),
            roi: center_default_box(),
            mask: full_box_mask(),
            last_t_ms: None,
            last_track_status: TrackStatus::Searching,
            last_track_id: 0,
            last_tap_regime: TapRegime::None,
            prepared_s2: PreparedStage2::default(),
            terminal: None,
            stock_fallback: BaselineAfController::new(),
            anchored_dist: false,
        }
    }

    const fn make_tracker_config(mode: &CooperativeMode) -> TrackerConfig {
        let (occ_sim, reaq_sim) = match mode {
            CooperativeMode::FullWholeSystem(Stage2Backend::Grmk(_)) => (4_608, 7_168),
            _ => (8_192, 11_264),
        };
        TrackerConfig {
            // Event-gated full mask/detection update every 50 ms (20 Hz) with
            // < 0.05 ms gyro+Kalman propagation on intermediate 60–240 Hz ticks.
            detect_interval_us: 50_000,
            event_gated_skip: true,
            max_coast_ms: 680,
            occlusion_sim_thr_q15: occ_sim,
            reacquire_sim_thr_q15: reaq_sim,
            whip_pan_speed_urad_s: 3_600_000,
            whip_pan_sweep_urad: 1_200_000,
            ..TrackerConfig::DEFAULT
        }
    }

    fn make_bayes(
        profile: &CameraProfile,
        ambient_temp_c: f64,
        priority: RoiPriority,
    ) -> BayesAfController {
        let mut ctrl = BayesAfController::new(profile, BayesAfConfig::s1_only(0.55))
            .with_ambient_temp_c(ambient_temp_c)
            .with_roi_priority(priority);
        ctrl.set_online_dr_cal(true);
        ctrl.set_conj_bracket_with_schedule(
            ConjBracketMode::Endgame,
            ConjScheduleConfig {
                no_pdaf_guard: true,
                sp_1step_guard: true,
                ..ConjScheduleConfig::default()
            },
        );
        ctrl
    }

    fn uses_stage2(&self) -> bool {
        !matches!(self.mode, CooperativeMode::ModularServoOnly)
    }

    fn uses_stage34(&self) -> bool {
        !matches!(self.mode, CooperativeMode::ModularTrackerOnly)
    }

    fn run_stage2(
        &mut self,
        vobs: &CausalVisionObs<'_>,
        dt_us: u32,
    ) -> (Option<TrackerOutput>, u64) {
        let Ok(frame) = FrameView::from_rgb(vobs.rgb_128x96, LV_WIDTH, LV_HEIGHT) else {
            return (None, 0);
        };
        let gyro = GyroSample::from_rad_s(
            vobs.gyro_rad_s[1] as f32,
            vobs.gyro_rad_s[0] as f32,
            0.0,
            dt_us,
        )
        .unwrap_or_else(|_| {
            GyroSample::from_pitch_yaw(0.0, 0.0, dt_us.max(1)).expect("valid zero gyro")
        });

        // On ultra-short 240 Hz contrast-only sub-ticks while stably locked, invoke
        // `SubjectTracker::step_gyro_only` (< 0.05 ms IMU/Kalman inter-frame propagation).
        if vobs.tap_request_xy.is_none()
            && dt_us <= 4_500
            && !vobs.frame_index.is_multiple_of(4)
            && matches!(
                self.last_track_status,
                TrackStatus::Locked | TrackStatus::Reframed
            )
        {
            if let Ok(out) = self.tracker.step_gyro_only(&self.optics, gyro) {
                let cyc = out.cost.cycles_est;
                return (Some(out), cyc);
            }
        }

        // Compose real `MaskTrackBackend`: `ClassicalMaskBackend` + pinned self-trained
        // `PersonHead-Nano` Q7 (run during initial search / loss re-acquisition, falling back
        // seamlessly to classical portrait proposals when no NN box exceeds threshold) +
        // optional signed-`s8` `GRMK v1` (`NANO`/`SMALL`/`MED`) `MaskEmbedHead`.
        let needs_global_search = matches!(
            self.last_track_status,
            TrackStatus::Searching | TrackStatus::Lost
        );
        let use_person_head = vobs.tap_request_xy.is_none()
            && matches!(self.last_tap_regime, TapRegime::None)
            && needs_global_search
            && (vobs.t_delivery_ms - self.last_person_probe_ms >= 250.0);
        if use_person_head {
            self.last_person_probe_ms = vobs.t_delivery_ms;
        }
        let grmk_opt = match &self.mode {
            CooperativeMode::FullWholeSystem(Stage2Backend::Grmk(g)) => Some(g.clone()),
            _ => None,
        };

        let pw_view = if use_person_head {
            cached_person_head().map(OwnedPersonHeadWeights::as_weights)
        } else {
            None
        };
        let mut backend = ClassicalMaskBackend::new();
        if let Some(ref wv) = pw_view {
            if let Ok(valid) = wv.validate() {
                backend = backend.with_person_head(
                    valid,
                    self.person_arena.as_mut(),
                    DecodeConfig::DEFAULT,
                );
            }
        }
        let grmk_head = grmk_opt.as_ref().map(LoadedGrmkWeights::head);
        if let Some(head) = grmk_head {
            if let Ok(with_head) = backend.with_mask_head(head, self.grmk_scratch.as_mut_slice()) {
                backend = with_head;
            } else {
                return (None, 0);
            }
        }

        let res = if let Some(pt) = vobs.tap_request_xy {
            let Ok(pq) = PointQ16::from_norm(pt[0].clamp(0.0, 1.0), pt[1].clamp(0.0, 1.0)) else {
                return (None, 0);
            };
            self.tracker
                .select_tap(&frame, TapRequest::point(pq), &self.optics, &mut backend)
        } else {
            self.tracker.step(&frame, &self.optics, gyro, &mut backend)
        };

        match res {
            Ok(out) => {
                let cyc = out.cost.cycles_est;
                (Some(out), cyc)
            }
            Err(_) => (None, 0),
        }
    }

    fn build_masked_af_obs(
        &self,
        ctx: &TrackingEpisodeCtx,
        obs: &CausalTrackingObs<'_>,
        verified_anchors: &[CrossZonePhaseAnchor],
        cur_z_um: f64,
        secondary_peak_mass: f64,
    ) -> AfObservation {
        // Mask-filtered multi-band contrast + 3×3 tile detail (honoring `RoiPriority::SpotTap`).
        let red_c = reduce_masked_contrast(&self.mask, obs.contrast_cells, &self.fusion_cfg);
        let mut tile_hi = [0.0_f64; 9];
        let mut tile_lo = [0.0_f64; 9];
        let mut tile_clip = [0.0_f64; 9];
        let mut tile_w = [0.0_f64; 9];
        let mut nf_hi = 0.003_f64;
        for r in 0..ROI_SIDE {
            let tr = (r * 3) / ROI_SIDE;
            for c in 0..ROI_SIDE {
                let tc = (c * 3) / ROI_SIDE;
                let idx = r * ROI_SIDE + c;
                let w = self.mask.effective_weight(idx).max(0.02);
                let cell = obs.contrast_cells[idx];
                nf_hi = cell.noise_floor_hi.max(0.0005);
                let ti = tr * 3 + tc;
                tile_hi[ti] += w * (cell.fv_hi_h + cell.fv_hi_v);
                tile_lo[ti] += w * (cell.fv_lo_h + cell.fv_lo_v);
                tile_clip[ti] += w * cell.clipped_fraction;
                tile_w[ti] += w;
            }
        }
        let mut clip_mean = 0.0_f64;
        for ti in 0..9 {
            let d = tile_w[ti].max(1e-6);
            tile_hi[ti] /= d;
            tile_lo[ti] /= d;
            tile_clip[ti] = (tile_clip[ti] / d).clamp(0.0, 1.0);
            clip_mean += tile_clip[ti] / 9.0;
        }
        let base_cdaf = red_c.to_cdaf_sample().unwrap_or(obs.unmasked_cdaf);
        let hv_masked = (red_c.fv_hi_h / (red_c.fv_hi_h + red_c.fv_hi_v + 1e-9)).clamp(0.0, 1.0);
        let cdaf = CdafSample {
            fv_hi: base_cdaf.fv_hi,
            fv_lo: base_cdaf.fv_lo,
            luma: base_cdaf.luma,
            noise_floor_est: nf_hi,
            detail: Some(CdafDetail {
                fv_hi_h: red_c.fv_hi_h,
                fv_hi_v: red_c.fv_hi_v,
                fv_lo_h: red_c.fv_lo_h,
                fv_lo_v: red_c.fv_lo_v,
                noise_floor_lo_est: nf_hi * 0.72,
                noise_sd_hi_est: nf_hi * 0.35,
                noise_sd_lo_est: nf_hi * 0.25,
                tile_fv_hi: tile_hi,
                tile_fv_lo: tile_lo,
                tile_noise_floor: [nf_hi; 9],
                tile_clipped_frac: tile_clip,
                luma_p99: (base_cdaf.luma + 0.2 * clip_mean).clamp(0.0, 1.0),
                noise_sigma_est: nf_hi,
                clipped_fraction: clip_mean.clamp(0.0, 1.0),
            }),
        };

        // Mask-filtered phase reduction (center-weighted on `SpotTap`/`LandmarkTap` so peripheral
        // foreground panels or surrounding fence wires never hijack a background tap).
        let red_p = if matches!(
            self.last_tap_regime,
            TapRegime::SpotTap | TapRegime::LandmarkTap
        ) {
            reduce_masked_phase_centered(&self.mask, obs.phase_cells, [0.5, 0.5], &self.fusion_cfg)
        } else {
            reduce_masked_phase(&self.mask, obs.phase_cells, &self.fusion_cfg)
        };
        // Compute causal mask-weighted primary-to-secondary peak ratio (`pkr`) across valid
        // in-coverage PDAF cells (low `pkr` + secondary correlation peak mass flag periodic stripes
        // purely from sensor observations, with zero ground-truth surface labels).
        let mut pkr_num = 0.0_f64;
        let mut pkr_den = 0.0_f64;
        for (idx, cell) in obs.phase_cells.iter().enumerate() {
            if cell.in_pdaf_region
                && cell.confidence > 0.0
                && cell.pkr.is_finite()
                && cell.pkr >= 1.0
            {
                let w = self.mask.effective_weight(idx) * cell.confidence.max(0.05);
                if w > 0.0 {
                    pkr_num += w * cell.pkr;
                    pkr_den += w;
                }
            }
        }
        let observed_pkr = if pkr_den > 1e-9 {
            (pkr_num / pkr_den).clamp(1.0, 6.0)
        } else {
            1.0
        };
        let causal_periodic_ambiguous = observed_pkr < 1.20 && secondary_peak_mass >= 0.25;

        let mut zones = Vec::new();
        let ctr = (base_cdaf.fv_hi * 42.0).clamp(1.0, 40.0);
        if red_p.valid && !causal_periodic_ambiguous {
            zones.push(PdafZoneSample {
                zone_id: 0,
                in_pdaf_region: true,
                phase_defocus_um: red_p.defocus_um,
                confidence: red_p.confidence,
                contrast_l: ctr,
                contrast_r: ctr,
                sigma_um: red_p.sigma_um,
                pkr: observed_pkr,
                hv_ratio: hv_masked,
                clipped_fraction: clip_mean.clamp(0.0, 1.0),
                roi_weight: 1.0,
            });
        } else if !verified_anchors.is_empty() {
            let stroke = ctx.profile.lens.normal_stroke_um().max(50.0);
            let cz = fuse_cross_zone_anchors(
                &ctx.profile.lens,
                cur_z_um,
                stroke,
                verified_anchors,
                false,
                None,
                &self.fusion_cfg,
            );
            if cz.valid {
                let def = cz.z_est_um - cur_z_um;
                zones.push(PdafZoneSample {
                    zone_id: 0,
                    in_pdaf_region: true,
                    phase_defocus_um: def,
                    confidence: cz.confidence.clamp(0.25, 0.85),
                    contrast_l: ctr,
                    contrast_r: ctr,
                    sigma_um: cz.sigma_um,
                    pkr: 2.0,
                    hv_ratio: 0.55,
                    clipped_fraction: 0.0,
                    roi_weight: 0.85,
                });
            }
        }
        make_base_af_obs(obs, self.roi, zones, cdaf)
    }
}

impl TrackingController for CooperativeTrackingController {
    fn info(&self) -> TrackingArmInfo {
        match &self.mode {
            CooperativeMode::FullWholeSystem(Stage2Backend::ZeroWeightClassical) => {
                TrackingArmInfo {
                    id: ARM_WHOLE_SYSTEM.to_owned(),
                    display_name:
                        "Whole-system 4-stage #![no_std] AF (SubjectTracker + TapRegime + Fuser + Servo/Bayes)"
                            .to_owned(),
                    is_oracle: false,
                    backend_tag: "classical_plus_person_head_q7".to_owned(),
                }
            }
            CooperativeMode::FullWholeSystem(Stage2Backend::Grmk(w)) => {
                let (id, label) = match w.receipt.tier {
                    GrmkTier::Nano => (
                        ARM_WHOLE_SYSTEM_GRMK_NANO,
                        "Whole-system 4-stage AF + GRMK-Nano mask/re-ID head",
                    ),
                    GrmkTier::Small => (
                        ARM_WHOLE_SYSTEM_GRMK_SMALL,
                        "Whole-system 4-stage AF + GRMK-Small mask/re-ID head",
                    ),
                    GrmkTier::Med => (
                        ARM_WHOLE_SYSTEM_GRMK_MED,
                        "Whole-system 4-stage AF + GRMK-Med mask/re-ID head",
                    ),
                };
                TrackingArmInfo {
                    id: id.to_owned(),
                    display_name: label.to_owned(),
                    is_oracle: false,
                    backend_tag: format!("grmk_{}", w.receipt.tier.slug()),
                }
            }
            CooperativeMode::ModularTrackerOnly => TrackingArmInfo {
                id: ARM_MODULAR_TRACKER_ONLY.to_owned(),
                display_name: "Modular Stage-2 SubjectTracker + stock focus loop".to_owned(),
                is_oracle: false,
                backend_tag: "stage2_only".to_owned(),
            },
            CooperativeMode::ModularServoOnly => TrackingArmInfo {
                id: ARM_MODULAR_SERVO_ONLY.to_owned(),
                display_name: "Modular Stage-1+3+4 fuser/servo + unmasked loose box".to_owned(),
                is_oracle: false,
                backend_tag: "stage134_only".to_owned(),
            },
        }
    }

    fn reset(&mut self, ctx: &TrackingEpisodeCtx) {
        self.ctx = Some(*ctx);
        // Stage 1: WakeRestGate initialized from camera profile in ZeroIdleReturnHome / ContinuousTrack.
        let mode = if ctx.initial_tap_xy.is_none()
            && matches!(ctx.shooting_mode, ShootingMode::AfContinuous)
        {
            IdlePowerMode::ContinuousTrack
        } else {
            IdlePowerMode::ZeroIdleReturnHome
        };
        let wcfg = WakeRestConfig {
            mode,
            ..WakeRestConfig::default()
        };
        self.wake_gate = WakeRestGate::new(&ctx.profile, wcfg);

        // Stage 2: SubjectTracker + TrackerOptics from profile (stateless fallback, never leaking
        // a previous episode's camera optics if a custom `.toml` supplies out-of-range optics).
        let fallback_optics = TrackerOptics::from_camera_profile(&gr_af_core::profiles::RICOH_GR4)
            .expect("valid default RICOH_GR4 TrackerOptics");
        self.tracker.reset();
        self.optics = TrackerOptics::from_camera_profile(&ctx.profile)
            .and_then(|o| o.with_aperture(ctx.aperture_f))
            .unwrap_or(fallback_optics);
        self.last_person_probe_ms = -1_000.0;

        // Stage 3: CooperativeOpticalFuser (centered user-tap weighting when tapped).
        self.fusion_cfg = Stage3FusionConfig::default();
        let tap_center = ctx.initial_tap_xy.map(|_| [0.5, 0.5]);
        self.fuser =
            CooperativeOpticalFuser::new(&ctx.profile, self.fusion_cfg).with_user_tap(tap_center);

        // Stage 4: ContinuousAfServo + BayesAfController(SpotTap for taps) + FullPressSnapResolver.
        let mut scfg = ContinuousAfConfig::balanced();
        scfg.max_coast_ms = 680.0;
        scfg.max_radial_speed_m_s = 5.0;
        scfg.ambient_temp_c = Some(ctx.ambient_temp_c);
        self.servo = ContinuousAfServo::new(&ctx.profile, scfg);

        let priority = if ctx.initial_tap_xy.is_some() {
            RoiPriority::SpotTap
        } else {
            RoiPriority::AutoArea
        };
        self.bayes = Self::make_bayes(&ctx.profile, ctx.ambient_temp_c, priority);
        self.bayes.reset(&ctx.to_controller_context());

        self.snap = FullPressSnapResolver::new(FullPressSnapConfig {
            ambient_temp_c: Some(ctx.ambient_temp_c),
            ..FullPressSnapConfig::default()
        });
        self.stock_fallback = BaselineAfController::new();
        self.stock_fallback.reset(&ctx.to_controller_context());

        self.roi = ctx
            .initial_tap_xy
            .map_or_else(center_default_box, tap_box_around);
        self.mask = full_box_mask();
        self.last_t_ms = None;
        self.last_track_status = TrackStatus::Searching;
        self.last_track_id = 0;
        self.last_tap_regime = TapRegime::None;
        self.prepared_s2 = PreparedStage2::default();
        self.terminal = None;
        self.anchored_dist = false;
    }

    fn run_preview(&mut self, ctx: &TrackingEpisodeCtx, ev: f64) -> (f64, f64) {
        if !self.uses_stage34() {
            return (0.0, 0.0);
        }
        // Step real `#![no_std]` `WakeRestGate` across the pre-trigger preview window.
        let dt_ms = 16.67_f64;
        let steps = ((ctx.preview_lead_ms / dt_ms).round() as usize).clamp(1, 60);
        let mut max_duty = 0.0_f64;
        let has_pd = ctx.profile.phase_detect().is_present();
        let act = ctx.profile.actuator();
        let p_mid = (act.pos_min_steps.max(0) + act.pos_max_steps) / 4;
        for i in 0..steps {
            let t_ms = (i as f64) * dt_ms;
            let mut wobs = WakeRestObs::idle(
                t_ms,
                dt_ms,
                p_mid,
                MotorDir::Near,
                ctx.aperture_f,
                [0.0, 0.0],
            );
            wobs.ev = ev;
            wobs.mean_luma = 0.32;
            wobs.in_pdaf_region = has_pd;
            wobs.continuous_enabled = ctx.initial_tap_xy.is_none()
                && matches!(ctx.shooting_mode, ShootingMode::AfContinuous);
            let out = self.wake_gate.step(&wobs);
            if !matches!(out.decision, WakeRestDecision::Asleep) {
                let us = ctx.cycles_to_ms(CYC_WAKE_GATE) * 1_000.0;
                self.wake_gate
                    .record_cpu_energy_uj(us * ctx.profile.compute().active_power_mw * 1e-3);
            }
            max_duty = max_duty.max(out.rolling_duty_fraction);
        }
        (self.wake_gate.ledger().total_energy_mj(), max_duty)
    }

    fn prepare_roi(&mut self, vobs: &CausalVisionObs<'_>) -> CausalRoiRequest {
        let Some(ctx) = self.ctx else {
            return CausalRoiRequest {
                roi_xyxy: vobs.prev_roi_xyxy,
                cross_zone_xy: [None; MAX_CROSS_ZONE_ANCHORS],
            };
        };
        let dt_ms = self.last_t_ms.map_or(vobs.frame_dt_ms, |prev| {
            (vobs.t_delivery_ms - prev).max(1.0)
        });
        self.last_t_ms = Some(vobs.t_delivery_ms);
        let dt_us = ((dt_ms * 1_000.0).round() as u32).clamp(500, 500_000);

        let mut prep = PreparedStage2::default();
        let mut cross_zone_xy = [None; MAX_CROSS_ZONE_ANCHORS];

        if self.uses_stage2() {
            let (tout, cyc) = self.run_stage2(vobs, dt_us);
            prep.cycles = cyc;
            if let Some(t) = tout {
                let prev_reg = self.last_tap_regime;
                self.last_tap_regime = t.tap_regime;
                if prev_reg != t.tap_regime && matches!(t.tap_regime, TapRegime::SemanticTap) {
                    self.bayes =
                        Self::make_bayes(&ctx.profile, ctx.ambient_temp_c, RoiPriority::AutoArea);
                    self.bayes.reset(&ctx.to_controller_context());
                    self.fuser.set_user_tap(None);
                }
                self.last_track_status = match t.state {
                    TrackState::Searching => TrackStatus::Searching,
                    TrackState::Locked => TrackStatus::Locked,
                    TrackState::CoastingOccluded => TrackStatus::CoastingOccluded,
                    TrackState::Reframed => TrackStatus::Reframed,
                    TrackState::Lost => TrackStatus::Lost,
                };
                self.last_track_id = t.track_id;
                prep.whip_pan = t.whip_pan_reset;
                prep.reframe_ratio = f64::from(t.reframe_depth_ratio()).clamp(0.70, 1.40);

                if t.state.has_active_track() && t.target_box.is_valid() {
                    self.roi = clamp_box(t.target_box.to_norm_f64());
                    let m = MaskWeights::fine_16x16(t.mask.subject_weight, t.mask.obstacle_ignore);
                    let (_, kish, _) = m.support_stats();
                    self.mask = if matches!(t.tap_regime, TapRegime::SpotTap) {
                        spot_tap_guarded_mask(&t.mask.obstacle_ignore)
                    } else if kish >= 4.0 {
                        m
                    } else {
                        full_box_mask()
                    };
                } else {
                    self.mask = full_box_mask();
                }

                for (i, a) in t.cross_zone.as_slice().iter().enumerate() {
                    if i >= MAX_CROSS_ZONE_ANCHORS {
                        break;
                    }
                    let xy = a.center.to_norm_f64();
                    let conf = (f64::from(a.same_object_conf_q16) / 65_535.0).clamp(0.0, 1.0);
                    let dr = (f64::from(a.expected_tilt_cos_q15) / 32_768.0).clamp(0.75, 1.35);
                    if conf >= 0.35 {
                        cross_zone_xy[i] = Some(xy);
                        prep.anchors[i] = Some((xy, conf, dr));
                    }
                }

                if t.size_prior.z_est_um > 0 && t.size_prior.confidence_q16 >= 10_000 {
                    let sb = SizeDistanceBackup::from_object_distance_um(
                        &ctx.profile.lens,
                        t.size_prior.z_est_um,
                        t.size_prior.sigma_um,
                        f64::from(t.size_prior.confidence_q16) / 65_535.0,
                    );
                    if sb.conf > 0.0 {
                        prep.size_backup = Some(sb);
                    }
                }
            }
        } else {
            if let Some(pt) = vobs.tap_request_xy {
                self.roi = tap_box_around(pt);
            }
            self.mask = full_box_mask();
            self.last_track_status = TrackStatus::Locked;
            self.last_track_id = 1;
            prep.whip_pan = vobs.gyro_rad_s[0].hypot(vobs.gyro_rad_s[1]) > 3.2;
        }

        self.prepared_s2 = prep;
        CausalRoiRequest {
            roi_xyxy: self.roi,
            cross_zone_xy,
        }
    }

    fn step(&mut self, obs: &CausalTrackingObs<'_>) -> TrackingAction {
        let Some(ctx) = self.ctx else {
            return idle_action(obs.roi_xyxy);
        };
        let prep = self.prepared_s2;
        let s2_cycles = prep.cycles;
        let whip_pan = prep.whip_pan;
        let reframe_ratio = prep.reframe_ratio;
        let size_backup = prep.size_backup;
        let mut verified = [EMPTY_ANCHOR; MAX_CROSS_ZONE_ANCHORS];
        let mut verified_n = 0usize;
        for (slot, read) in prep.anchors.iter().zip(obs.cross_zone_reads.iter()) {
            if let (Some((_, conf, dr)), Some((def_um, sig_um))) = (*slot, *read) {
                if verified_n < MAX_CROSS_ZONE_ANCHORS {
                    verified[verified_n] = CrossZonePhaseAnchor {
                        defocus_um: def_um,
                        sigma_um: sig_um,
                        same_object_conf: conf,
                        depth_ratio: dr,
                        angular_offset_rad: 0.08,
                    };
                    verified_n += 1;
                }
            }
        }

        let has_active_roi = matches!(
            self.last_track_status,
            TrackStatus::Locked | TrackStatus::CoastingOccluded | TrackStatus::Reframed
        );
        let vision_id_ms = if self.uses_stage2() {
            ctx.cycles_to_ms(s2_cycles.max(2_400))
        } else {
            MIN_CPU_MS
        };

        // Modular Stage-2-only ablation uses stock unmasked focus control on the tracked ROI.
        if !self.uses_stage34() {
            let mut total_cyc = s2_cycles.saturating_add(CYC_STOCK_STEP);
            let act = ctx.profile.actuator();
            let r_std = ctx
                .profile
                .lens
                .half_dof_um(ctx.aperture_f, ctx.profile.lens.coc_standard_um);
            let (cmd, status) = if matches!(self.last_track_status, TrackStatus::CoastingOccluded)
                || whip_pan
            {
                (AfCommand::Capture { frames: 1 }, None)
            } else if matches!(ctx.shooting_mode, ShootingMode::AfSingle) {
                if let Some(st) = self.terminal {
                    (AfCommand::Capture { frames: 1 }, Some(st))
                } else if obs.lens_moving {
                    (AfCommand::Capture { frames: 1 }, None)
                } else {
                    let aobs = make_base_af_obs(
                        obs,
                        self.roi,
                        obs.unmasked_pdaf_zones.to_vec(),
                        obs.unmasked_cdaf,
                    );
                    let c = self.stock_fallback.step(&aobs);
                    let st = match c {
                        AfCommand::Finish(s) | AfCommand::MoveAndFinish { status: s, .. } => {
                            self.terminal = Some(s);
                            Some(s)
                        }
                        _ => None,
                    };
                    (c, st)
                }
            } else if matches!(ctx.shooting_mode, ShootingMode::FullPressSnap) {
                if let Some(st) = self.terminal {
                    (AfCommand::Capture { frames: 1 }, Some(st))
                } else {
                    let snap_m = (ctx.profile.body.default_snap_distance_mm * 1e-3).clamp(0.8, 5.0);
                    let z_snap = gr_sim_camera::whole_system::VideoSceneSpec::dist_to_ext_um(
                        &ctx.profile,
                        ctx.aperture_f,
                        snap_m,
                    );
                    let p = ctx.z_um_to_opt_pulse(z_snap);
                    self.terminal = Some(AfStatus::SnapFallback);
                    (
                        AfCommand::MoveAndFinish {
                            via_pulse: None,
                            target_pulse: p,
                            max_pps: ctx.max_legal_pps,
                            status: AfStatus::SnapFallback,
                        },
                        Some(AfStatus::SnapFallback),
                    )
                }
            } else if let Some(pk) = obs.unmasked_peaks.first() {
                total_cyc = total_cyc.saturating_add(4_000);
                let dp = ((pk.defocus_um * 0.80) / ctx.um_per_pulse.max(0.05)).round() as i32;
                if pk.defocus_um.abs() <= 0.85 * r_std {
                    (AfCommand::Capture { frames: 1 }, Some(AfStatus::Locked))
                } else {
                    (
                        AfCommand::MoveTo {
                            target_pulse: (obs.commanded_pulse + dp)
                                .clamp(act.pos_min_steps, act.pos_max_steps),
                            max_pps: ctx.max_legal_pps,
                            flyby: false,
                        },
                        None,
                    )
                }
            } else if obs.lens_moving {
                (AfCommand::Capture { frames: 1 }, None)
            } else {
                // Contrast-only bodies (0% PDAF) or phase-blind zones: drive unmasked stock
                // `BaselineAfController` CDAF search inside Stage-2's tracked ROI box.
                total_cyc = total_cyc.saturating_add(4_000);
                if let Some(st) = self.terminal {
                    (
                        AfCommand::Capture { frames: 1 },
                        (st == AfStatus::Locked).then_some(AfStatus::Locked),
                    )
                } else {
                    let aobs = make_base_af_obs(obs, self.roi, Vec::new(), obs.unmasked_cdaf);
                    match self.stock_fallback.step(&aobs) {
                        AfCommand::Finish(s) => {
                            self.terminal = Some(s);
                            (
                                AfCommand::Capture { frames: 1 },
                                (s == AfStatus::Locked).then_some(AfStatus::Locked),
                            )
                        }
                        AfCommand::MoveAndFinish {
                            via_pulse,
                            target_pulse,
                            max_pps,
                            status: s,
                        } => {
                            self.terminal = Some(s);
                            let c = match via_pulse {
                                Some(vp) => AfCommand::MoveVia {
                                    via_pulse: vp,
                                    target_pulse,
                                    max_pps,
                                },
                                None => AfCommand::MoveTo {
                                    target_pulse,
                                    max_pps,
                                    flyby: false,
                                },
                            };
                            (c, (s == AfStatus::Locked).then_some(AfStatus::Locked))
                        }
                        other => (other, None),
                    }
                }
            };
            return TrackingAction {
                command: cmd,
                axial_shift_target_um: 0.0,
                reported_roi: self.roi,
                has_active_roi,
                target_identified: has_active_roi,
                vision_id_cpu_ms: vision_id_ms,
                total_cpu_ms: ctx.cycles_to_ms(total_cyc),
                reported_status: status,
                tap_regime: self.last_tap_regime,
            };
        }

        // --- Stage 3: CooperativeOpticalFuser (mask-filtered phase + contrast + cross-zone + reframe + size) ---
        let cur_z_um =
            ctx.nominal_opt_z_um(obs.commanded_pulse, obs.motor_dir) + obs.z_axial_shift_um;
        let multi_peak = if obs.unmasked_peaks.len() >= 2 {
            Some(MultiPeakPhaseObs::from_peaks(
                obs.unmasked_peaks,
                obs.unmasked_peak_width_px,
                obs.unmasked_saturated,
            ))
        } else {
            None
        };
        let omega = obs.gyro_rad_s[0].hypot(obs.gyro_rad_s[1]);
        let seated = match obs.motor_dir {
            MotorDir::Near => 1,
            MotorDir::Far => -1,
        };
        let use_phase_mask = if matches!(
            self.last_tap_regime,
            TapRegime::SpotTap | TapRegime::LandmarkTap
        ) {
            center_weighted_mask(&self.mask)
        } else {
            self.mask
        };
        let finp = CooperativeFusionInput {
            timestamp_ms: obs.t_delivery_ms,
            cur_z_um,
            aperture_f: ctx.aperture_f,
            seated_flank: seated,
            gain_est: 1.0,
            gyro_omega_rad_s: omega,
            whip_pan,
            track_status: self.last_track_status,
            track_id: self.last_track_id,
            reframe_cosine: reframe_ratio,
            masked_phase: Some((&use_phase_mask, obs.phase_cells)),
            multi_peak,
            masked_contrast: Some((&self.mask, obs.contrast_cells)),
            cross_zone_anchors: &verified[..verified_n],
            size_backup,
            ev: obs.ev,
        };
        let fout = self.fuser.fuse_frame(&finp);
        let red_c_now = reduce_masked_contrast(&self.mask, obs.contrast_cells, &self.fusion_cfg);
        let mut total_cyc = s2_cycles
            .saturating_add(CYC_WAKE_GATE)
            .saturating_add(CYC_FUSE_16X16);

        // Feed optical distance anchor back into Stage-2 apparent-size scale estimator once locked.
        if !self.anchored_dist
            && fout.has_optical_support
            && fout.lock_permitted
            && self.uses_stage2()
        {
            let d_m =
                super::world::ext_um_to_dist_m(&ctx.profile, ctx.aperture_f, fout.target_z_um);
            let d_um = ((d_m * 1e6).round() as u64).clamp(150_000, 30_000_000);
            let _ = self
                .tracker
                .anchor_target_distance_um(d_um, 52_000, &self.optics);
            self.anchored_dist = true;
        }

        // --- Stage 4: Mode-specific #![no_std] controller ---
        let mut axial_target_um = 0.0_f64;
        let shutter_lag_ms = (ctx.profile.body.shutter_lag_us as f64 * 1e-3).clamp(5.0, 120.0);
        // Live continuous finder pursuit leads by one causal frame interval (`frame_dt_ms`);
        // Full-Press Snap leads to shutter-curtain opening (`shutter_lag_ms`).
        let afc_lead_ms = obs.frame_dt_ms.clamp(4.0, 40.0);

        let (raw_cmd, status) = match ctx.shooting_mode {
            ShootingMode::AfContinuous => {
                total_cyc = total_cyc.saturating_add(CYC_SERVO_STEP);
                // Canonical `ContinuousAfServo::step_with_contrast` contract (matches `sim/wasm`):
                // feed direct/borrowed masked phase to the Student-t Kalman servo, and route all
                // phase-blind frames (0%-phase GM1/GM5/Coolpix A/RX1R, outer corners, 1D edges,
                // periodic stripes) to the internal 2-frame DfD + 3-point Lorentzian contrast
                // tracker using settled-lens samples without mid-bracket size/DfD resets.
                let phase_opt = if matches!(
                    fout.source,
                    FusionSource::DirectMaskedPhase | FusionSource::BorrowedInnerPhase
                ) && fout.has_optical_support
                {
                    AfcOpticalObs::from_fusion(&fout)
                } else {
                    None
                };
                let settled_contrast = if obs.lens_moving {
                    None
                } else {
                    AfcContrastObs::from_fusion(&fout)
                };
                let afc_in = AfcFrameInput {
                    timestamp_ms: obs.t_delivery_ms,
                    commanded_pulse: obs.commanded_pulse,
                    motor_dir: obs.motor_dir,
                    aperture_f: ctx.aperture_f,
                    shutter_release_lag_ms: afc_lead_ms,
                    macro_mode: false,
                    track_status: self.last_track_status,
                    track_id: self.last_track_id,
                    gyro_rad_s: obs.gyro_rad_s,
                    whip_pan,
                    optical: phase_opt,
                };
                let sout = self.servo.step_with_contrast(&afc_in, settled_contrast);
                if ctx.axial_enabled && fout.has_optical_support && !whip_pan {
                    let lens_z = ctx.nominal_opt_z_um(obs.commanded_pulse, obs.motor_dir);
                    let resid = sout.z_est_um - lens_z;
                    if resid.abs() <= MAX_AXIAL_SHIFT_UM {
                        axial_target_um =
                            resid.clamp(-0.75 * MAX_AXIAL_SHIFT_UM, 0.75 * MAX_AXIAL_SHIFT_UM);
                    }
                }
                let st = if sout.is_in_focus {
                    Some(AfStatus::Locked)
                } else {
                    None
                };
                (sout.command, st)
            }

            ShootingMode::AfSingle => {
                total_cyc = total_cyc.saturating_add(CYC_BAYES_STEP);
                if let Some(st) = self.terminal {
                    (AfCommand::Capture { frames: 1 }, Some(st))
                } else if obs.lens_moving {
                    // Single-shot `BayesAfController` expects physically settled frames after each move.
                    (AfCommand::Capture { frames: 1 }, None)
                } else {
                    // Causal flat/sky zero-texture abstention: zero phase + both fine & coarse
                    // contrast bands at noise floor over 3 settled frames -> honest refusal without
                    // focus hunt (without prematurely aborting wide-blur CDAF acquisitions where the
                    // coarse Lorentzian band still carries signal).
                    let flat_unfocusable = self.fuser.low_contrast_abstain()
                        || (!fout.has_optical_support
                            && red_c_now.fv_hi < red_c_now.noise_floor_hi * 1.40
                            && red_c_now.fv_lo < red_c_now.noise_floor_lo * 1.40);
                    if flat_unfocusable && obs.frame_index >= 2 {
                        self.terminal = Some(AfStatus::Failed);
                        (AfCommand::Finish(AfStatus::Failed), Some(AfStatus::Failed))
                    } else if flat_unfocusable {
                        (AfCommand::Capture { frames: 1 }, None)
                    } else {
                        let aobs = self.build_masked_af_obs(
                            &ctx,
                            obs,
                            &verified[..verified_n],
                            cur_z_um,
                            fout.secondary_peak_mass,
                        );
                        let c = self.bayes.step(&aobs);
                        let st = match c {
                            AfCommand::Finish(s) | AfCommand::MoveAndFinish { status: s, .. } => {
                                self.terminal = Some(s);
                                Some(s)
                            }
                            _ => None,
                        };
                        (c, st)
                    }
                }
            }

            ShootingMode::FullPressSnap => {
                total_cyc = total_cyc.saturating_add(CYC_SNAP_RESOLVE);
                if let Some(st) = self.terminal {
                    (AfCommand::Capture { frames: 1 }, Some(st))
                } else {
                    let scene_unfocusable = self.fuser.low_contrast_abstain()
                        || (!fout.has_optical_support
                            && red_c_now.fv_hi < red_c_now.noise_floor_hi * 1.40
                            && red_c_now.fv_lo < red_c_now.noise_floor_lo * 1.40);
                    let tracked = self.servo.snap_estimate().or_else(|| {
                        let causal_ambiguous =
                            fout.secondary_peak_mass >= 0.25 && fout.phase.confidence < 0.85;
                        if fout.has_optical_support && !causal_ambiguous {
                            Some(TrackedSnapEstimate {
                                z_um: fout.target_z_um,
                                vz_um_s: 0.0,
                                sigma_z_um: fout.sigma_um,
                                sigma_vz_um_s: 0.0,
                                in_dof_prob: fout.in_std_dof_prob.max(0.55),
                                secondary_peak_mass: fout.secondary_peak_mass,
                                state_t_ms: obs.t_delivery_ms,
                                last_optical_t_ms: obs.t_delivery_ms,
                                track_status: TrackStatus::Locked,
                                track_id: self.last_track_id.max(1),
                                has_optical_support: true,
                            })
                        } else {
                            size_backup.map(|sb| TrackedSnapEstimate {
                                z_um: sb.z_est_um,
                                vz_um_s: 0.0,
                                sigma_z_um: sb.sigma_um,
                                sigma_vz_um_s: 0.0,
                                in_dof_prob: sb.conf.clamp(0.1, 0.8),
                                secondary_peak_mass: 0.0,
                                state_t_ms: obs.t_delivery_ms,
                                last_optical_t_ms: obs.t_delivery_ms,
                                track_status: TrackStatus::Locked,
                                track_id: self.last_track_id.max(1),
                                has_optical_support: false,
                            })
                        }
                    });
                    let preset_m =
                        Some((ctx.profile.body.default_snap_distance_mm * 1e-3).clamp(0.8, 5.0));
                    let res = self.snap.resolve(
                        &ctx.profile,
                        &FullPressSnapInput {
                            timestamp_ms: obs.t_delivery_ms,
                            commanded_pulse: obs.commanded_pulse,
                            motor_dir: obs.motor_dir,
                            aperture_f: ctx.aperture_f,
                            shutter_release_lag_ms: shutter_lag_ms,
                            preset_snap_distance_m: preset_m,
                            tracked,
                            ev: obs.ev,
                            scene_unfocusable,
                            gyro_rad_s: obs.gyro_rad_s,
                            whip_pan,
                            macro_mode: false,
                            focus_limiter: FocusLimiter::Full,
                        },
                    );
                    // On flat/sky unfocusable scenes, keep lens still and return honest SnapFallback
                    // without sweeping across the stroke.
                    if scene_unfocusable {
                        self.terminal = Some(AfStatus::SnapFallback);
                        (
                            AfCommand::Finish(AfStatus::SnapFallback),
                            Some(AfStatus::SnapFallback),
                        )
                    } else {
                        self.terminal = Some(res.status);
                        (res.command, Some(res.status))
                    }
                }
            }
        };

        TrackingAction {
            command: raw_cmd,
            axial_shift_target_um: axial_target_um,
            reported_roi: self.roi,
            has_active_roi,
            target_identified: has_active_roi,
            vision_id_cpu_ms: vision_id_ms,
            total_cpu_ms: ctx.cycles_to_ms(total_cyc),
            reported_status: status,
            tap_regime: self.last_tap_regime,
        }
    }
}

#[inline]
const fn full_box_mask() -> MaskWeights {
    MaskWeights::fine_16x16([255; ROI_CELLS], [0; ROI_CELLS])
}

/// Center-focused Gaussian `16×16` mask preserving obstacle-ignore flags so
/// `SpotTap` and `LandmarkTap` prioritize the exact tapped center over
/// peripheral foreground edges and surrounding fence bars.
fn spot_tap_guarded_mask(obstacle_q8: &[u8; ROI_CELLS]) -> MaskWeights {
    let mut subj = [0u8; ROI_CELLS];
    for r in 0..ROI_SIDE {
        let dy = (r as f64 + 0.5) - 8.0;
        for c in 0..ROI_SIDE {
            let dx = (c as f64 + 0.5) - 8.0;
            let d2 = dx * dx + dy * dy;
            let w = (-d2 / 14.0).exp();
            subj[r * ROI_SIDE + c] = (w * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    MaskWeights::fine_16x16(subj, *obstacle_q8)
}

fn center_weighted_mask(base: &MaskWeights) -> MaskWeights {
    let mut subj = [0u8; ROI_CELLS];
    for r in 0..ROI_SIDE {
        let dy = (r as f64 + 0.5) - 8.0;
        for c in 0..ROI_SIDE {
            let dx = (c as f64 + 0.5) - 8.0;
            let idx = r * ROI_SIDE + c;
            let w = (-0.05 * (dx * dx + dy * dy)).exp().clamp(0.10, 1.0);
            subj[idx] = (f64::from(base.subject_weight[idx]) * w)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }
    MaskWeights::fine_16x16(subj, base.obstacle_ignore)
}

// =============================================================================
// 3. Causal Physical Oracle Ceiling (`oracle_ceiling`, `is_oracle: true`)
// =============================================================================

/// Strictly causal physical upper-bound reference (`is_oracle: true`): receives
/// current-frame `(target_box, z_gt_ext_um)` (zero future lookahead) while
/// obeying the identical sensor frame cadence, readout delay, lens slew rate,
/// hysteresis backlash, settle dwell, and battery accounting. Measures exact
/// remaining algorithm headroom per camera and per scenario.
pub struct CausalOracleCeilingController {
    ctx: Option<TrackingEpisodeCtx>,
    prev_z_um: Option<(f64, f64)>,
    terminal: Option<AfStatus>,
}

impl Default for CausalOracleCeilingController {
    fn default() -> Self {
        Self::new()
    }
}

impl CausalOracleCeilingController {
    pub fn new() -> Self {
        Self {
            ctx: None,
            prev_z_um: None,
            terminal: None,
        }
    }
}

impl OracleTrackingController for CausalOracleCeilingController {
    fn info(&self) -> TrackingArmInfo {
        TrackingArmInfo {
            id: ARM_ORACLE_CEILING.to_owned(),
            display_name: "Causal physical oracle ceiling (same sensor Hz & motor limits)"
                .to_owned(),
            is_oracle: true,
            backend_tag: "oracle_causal_kinematic".to_owned(),
        }
    }

    fn reset(&mut self, ctx: &TrackingEpisodeCtx) {
        self.ctx = Some(*ctx);
        self.prev_z_um = None;
        self.terminal = None;
    }

    fn step(
        &mut self,
        obs: &CausalTrackingObs<'_>,
        hint: &OracleTrackingHint<'_>,
    ) -> TrackingAction {
        let Some(ctx) = self.ctx else {
            return idle_action(obs.roi_xyxy);
        };
        let act = ctx.profile.actuator();
        let _ = (
            hint.occluded,
            hint.oracle_subject_q8,
            hint.oracle_obstacle_q8,
        );

        if !hint.in_frame {
            self.prev_z_um = None;
            return TrackingAction {
                command: AfCommand::Capture { frames: 1 },
                axial_shift_target_um: 0.0,
                reported_roi: obs.roi_xyxy,
                has_active_roi: false,
                target_identified: false,
                vision_id_cpu_ms: MIN_CPU_MS,
                total_cpu_ms: MIN_CPU_MS,
                reported_status: None,
                tap_regime: TapRegime::None,
            };
        }

        let roi = clamp_box(hint.target_box);
        if !hint.focusable {
            let st = match ctx.shooting_mode {
                ShootingMode::AfSingle => Some(AfStatus::Failed),
                ShootingMode::FullPressSnap => Some(AfStatus::SnapFallback),
                ShootingMode::AfContinuous => None,
            };
            self.terminal = st;
            return TrackingAction {
                command: match st {
                    Some(s) => AfCommand::Finish(s),
                    None => AfCommand::Capture { frames: 1 },
                },
                axial_shift_target_um: 0.0,
                reported_roi: roi,
                has_active_roi: true,
                target_identified: true,
                vision_id_cpu_ms: MIN_CPU_MS,
                total_cpu_ms: MIN_CPU_MS,
                reported_status: st,
                tap_regime: TapRegime::SpotTap,
            };
        }

        // Strictly causal 1-step finite-difference velocity lead (half-frame midpoint, zero future read).
        let vz = match self.prev_z_um {
            Some((t_prev, z_prev)) if obs.t_delivery_ms > t_prev + 0.5 => {
                ((hint.z_gt_ext_um - z_prev) / ((obs.t_delivery_ms - t_prev) * 1e-3))
                    .clamp(-2_500.0, 2_500.0)
            }
            _ => 0.0,
        };
        self.prev_z_um = Some((obs.t_delivery_ms, hint.z_gt_ext_um));
        let target_z = hint.z_gt_ext_um + 0.35 * vz * (obs.frame_dt_ms * 1e-3);
        let target_p = ctx.z_um_to_opt_pulse(target_z);
        // Exact single-leg backlash-aware target using oracle-only realized backlash
        // (matching `whole_system::exact_single_leg_to`), while still obeying all physical
        // actuator position bounds, cold-derated slew velocity, ramp, settle, and coil limits.
        let true_lash = hint.true_backlash_pulses.max(0);
        let cur_opt = hint.optical_pulse;
        let cmd_p = if target_p > cur_opt {
            target_p
        } else if target_p < cur_opt {
            (target_p - true_lash).clamp(act.pos_min_steps, act.pos_max_steps)
        } else {
            obs.commanded_pulse
        };
        let r_crit = ctx.profile.lens.critical_half_dof_um(ctx.aperture_f);
        let r_std = ctx
            .profile
            .lens
            .half_dof_um(ctx.aperture_f, ctx.profile.lens.coc_standard_um);
        let deadband_p = ((0.35 * r_crit) / ctx.um_per_pulse.max(0.05)).floor() as i32;
        let in_std_now = ((f64::from(cur_opt - ctx.infinity_pulse()) * ctx.um_per_pulse
            + obs.z_axial_shift_um)
            - hint.z_gt_ext_um)
            .abs()
            <= r_std;

        let (cmd, status) = match ctx.shooting_mode {
            ShootingMode::AfSingle | ShootingMode::FullPressSnap => {
                if let Some(st) = self.terminal {
                    (AfCommand::Capture { frames: 1 }, Some(st))
                } else {
                    self.terminal = Some(AfStatus::Locked);
                    (
                        AfCommand::MoveAndFinish {
                            via_pulse: None,
                            target_pulse: cmd_p,
                            max_pps: ctx.max_legal_pps,
                            status: AfStatus::Locked,
                        },
                        Some(AfStatus::Locked),
                    )
                }
            }
            ShootingMode::AfContinuous => {
                if (target_p - cur_opt).abs() <= deadband_p {
                    let st = (!obs.lens_moving && in_std_now).then_some(AfStatus::Locked);
                    (AfCommand::Capture { frames: 1 }, st)
                } else {
                    let st = (!obs.lens_moving && in_std_now).then_some(AfStatus::Locked);
                    (
                        AfCommand::MoveTo {
                            target_pulse: cmd_p,
                            max_pps: ctx.max_legal_pps,
                            flyby: true,
                        },
                        st,
                    )
                }
            }
        };

        let axial = if ctx.axial_enabled {
            // Compute actual reachable optical pulse (accounting for clamp near `pos_min_steps`).
            let achieved_opt = if target_p < cur_opt {
                (cmd_p + true_lash).min(cur_opt)
            } else if target_p > cur_opt {
                cmd_p.max(cur_opt)
            } else {
                cur_opt
            };
            let resid = hint.z_gt_ext_um
                - f64::from(achieved_opt - ctx.infinity_pulse()) * ctx.um_per_pulse;
            resid.clamp(-0.5 * MAX_AXIAL_SHIFT_UM, 0.5 * MAX_AXIAL_SHIFT_UM)
        } else {
            0.0
        };

        TrackingAction {
            command: cmd,
            axial_shift_target_um: axial,
            reported_roi: roi,
            has_active_roi: true,
            target_identified: true,
            vision_id_cpu_ms: MIN_CPU_MS,
            total_cpu_ms: MIN_CPU_MS,
            reported_status: status,
            tap_regime: TapRegime::None,
        }
    }
}

pub(super) fn idle_action(roi: [f64; 4]) -> TrackingAction {
    TrackingAction {
        command: AfCommand::Capture { frames: 1 },
        axial_shift_target_um: 0.0,
        reported_roi: roi,
        has_active_roi: false,
        target_identified: false,
        vision_id_cpu_ms: MIN_CPU_MS,
        total_cpu_ms: MIN_CPU_MS,
        reported_status: None,
        tap_regime: TapRegime::None,
    }
}
