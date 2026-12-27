//! Causal multi-frame [`WholeSystemPlant`], 33-tap multi-peak phase correlation
//! synthesis, fine/coarse ISP sub-tile masking, and strict causal-vs-oracle
//! observation types.

use super::battery::{BatterySpec, EnergyLedger, EnergyPhase, PowerMode};
use super::scene::{
    clamp_roi_xyxy, default_inner_anchor_points, roi_center, MaskGranularity, ObstacleSpec,
    RoiMask, SceneLayerKind, SceneSnapshot, TextureOverride, VideoSceneSpec,
};
use super::{
    CORR_HALF_TAPS, CORR_TAPS, MAX_CROSS_ZONE_ANCHORS, MAX_PHASE_PEAKS, ROI_CROP_SIDE,
    ROI_MASK_CELLS, ROI_MASK_SIDE, THUMB_H, THUMB_W,
};
use crate::{LeadscrewPlant, PlantConfig, SimRng};
use gr_af_core::{
    phase_flux_e_per_s, AfObservation, CameraProfile, CdafDetail, CdafSample, MotorDir,
    PdafZoneSample, PhaseArraySpec, NOMINAL_CDAF_SIGMA_HI_UM, NOMINAL_CDAF_SIGMA_LO_UM,
    PHASE_MIN_DAYLIGHT_CAP_S, PRE_TRIGGER_MAX_DUTY,
};
use serde::{Deserialize, Serialize};

const NUM_LAYERS: usize = 5;
/// Reference full-ROI effective phase-pair count (matches `gr_af_core::readout::phase_snr`
/// 3-row multi-zone IMX571 baseline `n_eff = 144.0`).
const REF_ROI_PHASE_N_EFF: f64 = 144.0;
/// Reference IMX571 masked-pixel pair density.
const REF_PAIR_DENSITY: f64 = 0.00053;
/// Reference unmasked full-pupil flux at `EV 2, f/2.8` on IMX571 (`2 × 226.5 e-/px/s`).
const REF_FULL_PUPIL_FLUX_EV2: f64 = 453.0;
/// Minimum peak height in units of pooled correlation noise standard deviation.
const PEAK_DETECT_SIGMA: f64 = 3.5;

/// Per-unit hardware tolerance domain randomization (strictly hidden from controllers).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UnitToleranceDr {
    /// Additive backlash drift in actuator steps relative to nominal.
    pub backlash_drift_steps: i32,
    /// Multiplicative phase-slope calibration error (e.g. `1.0 ± 0.05`).
    pub phase_gain: f64,
    /// Additive phase zero-point bias in micrometers.
    pub phase_bias_um: f64,
    /// Multiplicative slew-rate scale in `(0.90, 1.0]` (never exceeds profile `max_velocity_sps`).
    pub slew_scale: f64,
    /// Extra deterministic ISP readout latency jitter (`ms`, `>= 0`).
    pub readout_jitter_ms: f64,
}

impl UnitToleranceDr {
    pub const NOMINAL: Self = Self {
        backlash_drift_steps: 0,
        phase_gain: 1.0,
        phase_bias_um: 0.0,
        slew_scale: 1.0,
        readout_jitter_ms: 0.0,
    };

    pub fn sample(profile: &CameraProfile, enabled: bool, seed: u64) -> Self {
        if !enabled {
            return Self::NOMINAL;
        }
        let mut rng = SimRng::from_seed(seed ^ 0xD1B5_4A32_D192_ED03);
        let act = profile.actuator();
        let lash_scale = if act.requires_anti_backlash() {
            (act.backlash_steps * 0.25).round() as i32
        } else {
            0
        };
        let backlash_drift_steps = if lash_scale > 0 {
            rng.int_inclusive(-lash_scale, lash_scale)
        } else {
            0
        };
        let phase_gain = 1.0 + rng.uniform(-0.05, 0.05);
        let bias_sd = 0.25 * profile.lens.coc_limit_um * profile.lens.min_f_number.clamp(1.0, 4.0);
        let phase_bias_um = rng
            .normal(0.0, bias_sd)
            .clamp(-2.5 * bias_sd, 2.5 * bias_sd);
        let slew_scale = rng.uniform(0.95, 1.0);
        let readout_jitter_ms = rng.uniform(0.0, 0.8);
        Self {
            backlash_drift_steps,
            phase_gain,
            phase_bias_um,
            slew_scale,
            readout_jitter_ms,
        }
    }
}

/// Episode phase visible to camera firmware and controllers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EpisodePhase {
    /// One-shot pre-trigger event window (post-macro release dwell or raise-to-shoot).
    PreviewEvent,
    /// Representative carry / idle preview window.
    PreviewCarry,
    /// Active focusing while half-pressed (AF-S or AF-C).
    ActiveAf,
    /// Instant Full-Press Snap trigger (single-move, zero-search-lag).
    SnapTrigger,
}

impl EpisodePhase {
    #[inline]
    pub const fn energy_phase(self) -> EnergyPhase {
        match self {
            Self::PreviewEvent => EnergyPhase::PreviewEvent,
            Self::PreviewCarry => EnergyPhase::PreviewCarry,
            Self::ActiveAf | Self::SnapTrigger => EnergyPhase::ActiveAf,
        }
    }

    #[inline]
    pub const fn is_preview(self) -> bool {
        matches!(self, Self::PreviewEvent | Self::PreviewCarry)
    }
}

/// One candidate peak extracted from a 33-tap phase correlation curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PhasePeak {
    /// Signed defocus estimate `z_target - z_lens` (`µm`, positive = drive near).
    pub defocus_um: f64,
    /// Signed disparity estimate (`px`).
    pub disparity_px: f64,
    /// Correlation peak height (SNR-normalized units relative to full-ROI noise `1.0`).
    pub score: f64,
    /// Estimated Gaussian half-width (`px`).
    pub width_px: f64,
    /// Estimated 1-sigma defocus uncertainty (`µm`).
    pub sigma_um: f64,
    /// True when the peak is pinned at the search-window edge (extreme defocus).
    pub saturated: bool,
}

/// 33-tap symmetric phase correlation curve and extracted candidate peaks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhaseCorrCurve33 {
    pub taps: [f32; CORR_TAPS],
    pub lag_step_px: f64,
    pub k_pd_um_per_px: f64,
    pub noise_sd: f64,
    pub peaks: [Option<PhasePeak>; MAX_PHASE_PEAKS],
    /// Primary-to-secondary peak uniqueness ratio (`~1.0` on 2-peak stripes/clutter).
    pub pkr: f64,
    pub confidence: f64,
    pub contrast: f64,
    pub hv_ratio: f64,
    pub clipped_fraction: f64,
    pub saturated: bool,
    pub in_pdaf_fraction: f64,
}

impl PhaseCorrCurve33 {
    pub const fn empty() -> Self {
        Self {
            taps: [0.0; CORR_TAPS],
            lag_step_px: 0.0,
            k_pd_um_per_px: 0.0,
            noise_sd: 1.0,
            peaks: [None; MAX_PHASE_PEAKS],
            pkr: 1.0,
            confidence: 0.0,
            contrast: 0.0,
            hv_ratio: 0.0,
            clipped_fraction: 0.0,
            saturated: false,
            in_pdaf_fraction: 0.0,
        }
    }

    #[inline]
    pub fn peak_count(&self) -> usize {
        self.peaks.iter().filter(|p| p.is_some()).count()
    }

    #[inline]
    pub const fn primary_peak(&self) -> Option<PhasePeak> {
        self.peaks[0]
    }
}

/// Single pooled hardware ISP sub-tile readout (`G×G`, `G ∈ {4, 8, 16}`).
/// Contains strictly causal, noisy sensor measurements (zero semantic labels or depth).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TileOpticalRead {
    pub row: u8,
    pub col: u8,
    pub center_norm: [f64; 2],
    pub in_pdaf_fraction: f64,
    pub fv_hi: f64,
    pub fv_lo: f64,
    pub fv_hi_h: f64,
    pub fv_hi_v: f64,
    pub fv_lo_h: f64,
    pub fv_lo_v: f64,
    pub luma: f64,
    pub noise_floor: f64,
    pub noise_var_hi: f64,
    pub noise_var_lo: f64,
    pub clipped_frac: f64,
    pub hv_ratio: f64,
    pub mean_rgb_srgb: [u8; 3],
    pub phase_taps: [f32; CORR_TAPS],
    pub phase_noise_var: f64,
    pub phase_saturated_frac: f64,
}

/// Causal phase/contrast readout at one inner-phase-detect anchor point.
/// Deliberately carries NO `is_same_object` label; trackers must decide linkage
/// from appearance/mask continuity (only `OracleSideInfo` exposes truth linkage).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossZoneAnchorObs {
    pub center_norm: [f64; 2],
    pub in_pdaf: bool,
    pub mean_rgb_srgb: [u8; 3],
    pub luma: f64,
    pub fv_hi: f64,
    pub fv_lo: f64,
    pub phase: PhaseCorrCurve33,
}

/// Result of reducing a frame's `G×G` causal hardware tiles with a [`RoiMask`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaskedOpticalRead {
    pub phase: PhaseCorrCurve33,
    pub cdaf: CdafSample,
    pub effective_area_frac: f64,
    pub blur_ratio_hi_lo: f64,
}

/// Lightweight causal Stage-1 Wake & Rest Gate tick (IMU + firmware state only).
/// Allows sleeping preview controllers to stay at exact `0.0 mW` without waking
/// the full optical/vision pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IdleGateTick {
    pub t_ms: f64,
    pub dt_ms: f64,
    pub phase: EpisodePhase,
    pub gyro_rad_s: [f64; 2],
    pub body_pitch_rad: f64,
    pub just_finished_closeup_shot: bool,
    pub ms_since_last_shot: Option<f64>,
    pub commanded_pulse: i32,
    pub motor_dir: MotorDir,
    pub remaining_preview_motor_ms: f64,
}

/// Strictly causal, zero-leakage per-frame observation delivered to controllers.
///
/// Never contains ground-truth `z_subj`, `vz_subj`, obstacle/occluder labels,
/// true optical pulse, or [`UnitToleranceDr`].
#[derive(Debug, Clone, PartialEq)]
pub struct CausalFrameObs {
    pub frame_index: u32,
    /// Exposure midpoint timestamp relative to S1 (`0.0`, `ms`).
    pub exposure_mid_ms: f64,
    /// Timestamp when the frame finishes ISP readout and reaches the controller (`ms`).
    pub delivery_ms: f64,
    /// Sensor + ISP readout delay after exposure end (`ms`).
    pub readout_delay_ms: f64,
    /// Active sensor frame rate (`Hz`; `60–120 Hz` in normal/bright light, stepped down in dark).
    pub frame_rate_hz: f64,
    /// Nominal camera control-loop cadence (`60–120 Hz`).
    pub nominal_loop_hz: f64,
    pub frame_dt_ms: f64,
    pub coadded_frames: u8,
    pub commanded_pulse: i32,
    pub exposure_commanded_pulse: i32,
    pub motor_dir: MotorDir,
    pub phase: EpisodePhase,
    pub s1_pressed: bool,
    pub s2_pressed: bool,
    pub just_finished_closeup_shot: bool,
    pub ms_since_last_shot: Option<f64>,
    pub remaining_preview_motor_ms: f64,
    pub roi_xyxy_norm: [f64; 4],
    pub granularity: MaskGranularity,
    pub ev: f64,
    pub iso: u32,
    pub exposure_us: u32,
    pub aperture_f: f64,
    /// Raw body IMU angular velocity `[yaw, pitch]` (`rad/s`, `[0, 0]` if no IMU).
    pub gyro_rad_s: [f64; 2],
    /// Residual post-IBIS/OIS angular velocity `[yaw, pitch]` (`rad/s`, `[0, 0]` if no IMU).
    pub stabilized_gyro_rad_s: [f64; 2],
    /// Causal IMU body pitch angle (`rad`, `0.0` = level, negative = pointing down).
    pub body_pitch_rad: f64,
    /// Full loose-box ROI phase correlation curve.
    pub unmasked_phase: PhaseCorrCurve33,
    /// Mask-weighted ROI phase correlation curve (using the requested `RoiMask`).
    pub masked_phase: PhaseCorrCurve33,
    pub unmasked_cdaf: CdafSample,
    pub masked_cdaf: CdafSample,
    pub masked_effective_area_frac: f64,
    pub blur_ratio_hi_lo: f64,
    /// Pooled `G×G` hardware ISP sub-tile reads (`16`, `64`, or `256` entries).
    pub tiles: Vec<TileOpticalRead>,
    /// Up to 4 causal inner-phase-detect anchor reads.
    pub cross_zone_anchors: Vec<CrossZoneAnchorObs>,
    pub thumb_w: u16,
    pub thumb_h: u16,
    /// Causal defocused + noisy live-view RGB8 thumbnail (`THUMB_W * THUMB_H * 3`).
    pub thumb_rgb8: Vec<u8>,
    /// Causal defocused + noisy `16×16` ROI RGB8 patch (`16 * 16 * 3`).
    pub roi_patch_rgb8: Vec<u8>,
    /// Causal defocused + noisy `32×32` ISP AF-ROI RGB8 crop (`ROI_CROP_SIDE * ROI_CROP_SIDE * 3`).
    ///
    /// Rendered purely from physical optical properties (defocus-attenuated linear RGB, oriented
    /// sub-pixel gradient contrast scaled by the physical CDAF OTF, specular ADC saturation, and
    /// EV-dependent photon/read noise) with zero semantic layer labels.
    pub roi_patch32_rgb8: Vec<u8>,
    // Public sensor-derived phase metadata needed by `reduce_with_mask`.
    phase_active: bool,
    phase_is_cross: bool,
    phase_lag_step_px: f64,
    phase_k_pd_um_per_px: f64,
    phase_contrast_gate: f64,
    phase_noise_scale: f64,
}

impl CausalFrameObs {
    /// Reduces the already-delivered causal `G×G` hardware tiles using `mask`
    /// (zero extra plant calls, zero RNG drift, strictly obeying `self.granularity`).
    pub fn reduce_with_mask(&self, mask: &RoiMask) -> MaskedOpticalRead {
        reduce_tiles(
            &self.tiles,
            self.granularity,
            mask,
            PhaseMeta {
                active: self.phase_active,
                is_cross: self.phase_is_cross,
                lag_step_px: self.phase_lag_step_px,
                k_pd_um_per_px: self.phase_k_pd_um_per_px,
                contrast_gate: self.phase_contrast_gate,
                noise_scale: self.phase_noise_scale,
            },
        )
    }

    /// Converts this observation into a standard [`gr_af_core::AfObservation`]
    /// for `BaselineAfController` / `BayesAfController` compatibility.
    ///
    /// When `mask` is `None`, uses the full loose rectangular ROI split into
    /// `2×2` quadrant zones + 1 full-box zone (so multi-zone clutter/bimodality
    /// is faithfully exposed). When `mask` is `Some(m)`, filters both phase
    /// zones and CDAF strictly through `m` at `self.granularity`.
    pub fn to_af_observation(&self, mask: Option<&RoiMask>) -> AfObservation {
        let base_mask = mask.copied().unwrap_or_else(RoiMask::full_box);
        let reduced = match mask {
            Some(m) => self.reduce_with_mask(m),
            None => MaskedOpticalRead {
                phase: self.unmasked_phase,
                cdaf: self.unmasked_cdaf,
                effective_area_frac: 1.0,
                blur_ratio_hi_lo: self.blur_ratio_hi_lo,
            },
        };

        let mut pdaf_zones = Vec::new();
        if self.phase_active {
            // 4 spatial quadrant zones + 1 full-mask pooled zone (or just pooled + active quads).
            let mut zid = 0u8;
            if mask.is_none() {
                for qr in 0..2usize {
                    for qc in 0..2usize {
                        let mut qm = RoiMask::empty();
                        for r in (qr * 8)..((qr + 1) * 8) {
                            for c in (qc * 8)..((qc + 1) * 8) {
                                let idx = r * ROI_MASK_SIDE + c;
                                qm.subject_q8[idx] = base_mask.subject_q8[idx];
                                qm.obstacle_q8[idx] = base_mask.obstacle_q8[idx];
                            }
                        }
                        let qr_read = self.reduce_with_mask(&qm);
                        if let Some(z) = curve_to_pdaf_zone(zid, &qr_read.phase, 0.85) {
                            pdaf_zones.push(z);
                            zid = zid.saturating_add(1);
                        }
                    }
                }
            }
            if let Some(z) = curve_to_pdaf_zone(zid, &reduced.phase, 1.0) {
                pdaf_zones.push(z);
            }
        }

        let ts = if self.phase.is_preview() {
            self.delivery_ms
        } else {
            self.delivery_ms.max(0.0)
        };
        AfObservation {
            timestamp_ms: ts,
            commanded_pulse: self.commanded_pulse,
            motor_dir: self.motor_dir,
            roi_norm: roi_center(self.roi_xyxy_norm),
            pdaf_zones,
            cdaf: reduced.cdaf,
            ev: self.ev,
            iso: self.iso,
            exposure_us: self.exposure_us,
            frame_dt_ms: self.frame_dt_ms,
            coadded_frames: self.coadded_frames,
            gyro_rad_s: self.stabilized_gyro_rad_s,
            aperture_f: self.aperture_f,
            subject_hint: None,
        }
    }
}

/// Converts a [`PhaseCorrCurve33`] primary peak into a [`PdafZoneSample`], if valid.
pub fn curve_to_pdaf_zone(
    zone_id: u8,
    curve: &PhaseCorrCurve33,
    roi_weight: f64,
) -> Option<PdafZoneSample> {
    if curve.in_pdaf_fraction <= 1e-4 {
        return None;
    }
    let pk = curve.primary_peak()?;
    if curve.confidence <= 0.02 || curve.contrast <= 0.05 {
        return None;
    }
    Some(PdafZoneSample {
        zone_id,
        in_pdaf_region: true,
        phase_defocus_um: pk.defocus_um,
        confidence: curve.confidence,
        contrast_l: curve.contrast,
        contrast_r: curve.contrast,
        sigma_um: pk.sigma_um,
        pkr: curve.pkr,
        hv_ratio: curve.hv_ratio,
        clipped_fraction: curve.clipped_fraction,
        roi_weight: roi_weight.clamp(0.05, 1.0),
    })
}

/// Strictly eval-side semantic side information for `is_oracle: true` mask/tracking
/// upper-bound adapters. Deliberately excludes exact `z_subj`, `vz_subj`, and
/// [`UnitToleranceDr`] — only ideal Stage-2 tracking/masking outputs plus a wide
/// noisy coarse apparent-size distance hint (`±25%`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OracleSideInfo {
    pub subject_roi_xyxy_norm: [f64; 4],
    pub subject_mask: RoiMask,
    pub occluded_fraction: f64,
    pub is_occluded: bool,
    pub same_object_anchor_mask: [bool; MAX_CROSS_ZONE_ANCHORS],
    pub reframe_cosine_ratio: f64,
    /// Coarse apparent-size distance prior `(d_est_m, sigma_m)` (`~25%` relative std).
    pub coarse_size_prior_m: Option<(f64, f64)>,
}

/// Request parameters for synthesizing one causal frame from [`WholeSystemPlant`].
#[derive(Debug, Clone)]
pub struct FrameRequest {
    pub phase: EpisodePhase,
    pub s1_pressed: bool,
    pub s2_pressed: bool,
    pub just_finished_closeup_shot: bool,
    pub ms_since_last_shot: Option<f64>,
    pub roi_xyxy_norm: [f64; 4],
    pub mask: RoiMask,
    pub coadd_frames: u8,
    pub anchor_points: Vec<[f64; 2]>,
    /// When `false`, skips advancing the clock (used for instant cached-frame
    /// `SnapTrigger` inspection after paying `MIN_S1_DECISION_MS`).
    pub advance_clock: bool,
}

/// Configuration for constructing a [`WholeSystemPlant`].
#[derive(Debug, Clone)]
pub struct WholeSystemPlantConfig {
    pub profile: CameraProfile,
    pub battery: Option<BatterySpec>,
    pub granularity: MaskGranularity,
    pub power_mode: PowerMode,
    pub aperture_f: Option<f64>,
    pub ambient_temp_c: f64,
    pub domain_randomization: bool,
    pub initial_optical_pulse: i32,
    pub initial_dir: MotorDir,
    pub start_time_ms: f64,
    pub seed: u64,
    /// `1.0` for full physical shot+read+gyro noise; `0.0` for noiseless physics tests.
    pub noise_scale: f64,
}

/// Safety, slew, and preview duty-cycle audit counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct PlantSafetyAudit {
    pub safety_violations: u32,
    pub slew_violations: u32,
    pub clamped_pulse_cmds: u32,
    pub clamped_pps_cmds: u32,
    pub max_applied_pps: u16,
    pub preview_duty_violations: u32,
    pub preview_moves_duty_clipped: u32,
    pub max_preview_duty_10s: f64,
}

/// Telemetry returned by [`WholeSystemPlant::move_to`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WholeSystemMoveReceipt {
    pub applied_target_pulse: i32,
    pub applied_pps: u16,
    pub motor_pulses_moved: u32,
    pub optical_pulses_moved: i32,
    pub reversed: bool,
    pub elapsed_ms: f64,
    pub motor_energy_mj: f64,
    pub duty_clipped: bool,
}

/// One recorded optical/motor pose sample during `ActiveAf`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MotionSample {
    pub t_ms: f64,
    pub optical_pulse: i32,
    pub motor_pulse: i32,
}

/// Active-phase optical excursion and hunt-detection summary.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct MotionTraceSummary {
    pub s1_optical_pulse: i32,
    pub final_optical_pulse: i32,
    pub min_optical_pulse: i32,
    pub max_optical_pulse: i32,
    pub total_optical_travel_steps: u32,
    pub total_motor_steps: u32,
    pub optical_reversals: u32,
    pub large_optical_reversals: u32,
    pub motor_reversals: u32,
}

#[derive(Debug, Clone, Copy)]
struct PhaseMeta {
    active: bool,
    is_cross: bool,
    lag_step_px: f64,
    k_pd_um_per_px: f64,
    contrast_gate: f64,
    noise_scale: f64,
}

#[derive(Debug, Clone, Copy)]
struct LayerPhaseTemplate {
    taps: [f64; CORR_TAPS],
}

#[derive(Debug, Clone, Copy)]
struct LayerCdafTemplate {
    hi_factor: f64,
    lo_factor: f64,
}

/// Multi-frame causal camera physics plant wrapping [`LeadscrewPlant`].
#[derive(Debug, Clone)]
pub struct WholeSystemPlant {
    profile: CameraProfile,
    battery: BatterySpec,
    granularity: MaskGranularity,
    power_mode: PowerMode,
    aperture_f: f64,
    eff_max_sps: u16,
    tol: UnitToleranceDr,
    actuator: LeadscrewPlant,
    s1_actuator: Option<LeadscrewPlant>,
    t_ms: f64,
    unsettled_ms: f64,
    frame_index: u32,
    noise_scale: f64,
    /// Fixed per-episode coarse size-prior relative bias (for `OracleSideInfo`).
    size_prior_rel_err: f64,
    energy: EnergyLedger,
    safety: PlantSafetyAudit,
    rng: SimRng,
    /// Independent RNG stream for `roi_patch32_rgb8` shot/read noise so existing tile/phase/thumb
    /// draws remain bit-exact with the locked `whole_system` v1.0 baseline.
    crop_rng: SimRng,
    // Active-phase motion tracking.
    active_started: bool,
    s1_opt: i32,
    min_opt: i32,
    max_opt: i32,
    total_opt_travel: u32,
    total_motor_steps: u32,
    opt_reversals: u32,
    large_opt_reversals: u32,
    motor_reversals: u32,
    last_opt_dir: i32,
    cur_opt_leg_steps: u32,
    last_large_opt_dir: i32,
    large_rev_thresh_steps: u32,
    samples: Vec<MotionSample>,
}

impl WholeSystemPlant {
    pub fn new(cfg: WholeSystemPlantConfig) -> Self {
        let profile = cfg.profile;
        let battery = cfg
            .battery
            .unwrap_or_else(|| BatterySpec::for_profile(&profile));
        let aperture_f = profile
            .lens
            .clamp_f_number(cfg.aperture_f.unwrap_or(profile.lens.min_f_number));
        let tol = UnitToleranceDr::sample(&profile, cfg.domain_randomization, cfg.seed);
        let mut plant_cfg = PlantConfig::from_profile(&profile);
        let temp_max = profile
            .actuator()
            .max_velocity_at_temp_sps(Some(cfg.ambient_temp_c));
        let eff_max_sps = ((f64::from(temp_max) * tol.slew_scale.clamp(0.5, 1.0)).floor() as u16)
            .clamp(1, temp_max);
        plant_cfg.lens.max_slew_pps = eff_max_sps;
        plant_cfg.lens.scan_max_pps = plant_cfg.lens.scan_max_pps.min(eff_max_sps).max(1);
        for r in &mut plant_cfg.lens.ramp {
            r.pps = r.pps.min(eff_max_sps).max(1);
        }
        if tol.backlash_drift_steps != 0 {
            plant_cfg = plant_cfg.with_backlash_drift(tol.backlash_drift_steps);
        }
        let actuator = LeadscrewPlant::new(plant_cfg, cfg.initial_optical_pulse, cfg.initial_dir);
        let init_opt = actuator.optical_pulse();
        let stroke = profile.actuator().pos_max_steps.max(1) as f64;
        // Large reversal threshold: >= max(4% of stroke, 10 steps) so tiny 1–2 step
        // anti-backlash seating or sub-DoF trim is not misclassified as a visible hunt.
        let large_rev_thresh_steps = ((0.04 * stroke).round() as u32).max(10);
        let mut rng = SimRng::from_seed(cfg.seed ^ 0x94D0_49BB_1331_11EB);
        let crop_rng = SimRng::from_seed(cfg.seed ^ 0xC20B_32A7_55AA_19E3);
        let noise_scale = if cfg.noise_scale.is_finite() {
            cfg.noise_scale.max(0.0)
        } else {
            1.0
        };
        let size_prior_rel_err = (rng.normal(0.0, 0.18) * noise_scale).clamp(-0.40, 0.40);

        Self {
            profile,
            battery,
            granularity: cfg.granularity,
            power_mode: cfg.power_mode,
            aperture_f,
            eff_max_sps,
            tol,
            actuator,
            s1_actuator: None,
            t_ms: cfg.start_time_ms,
            unsettled_ms: 0.0,
            frame_index: 0,
            noise_scale,
            size_prior_rel_err,
            energy: EnergyLedger::default(),
            safety: PlantSafetyAudit::default(),
            rng,
            crop_rng,
            active_started: false,
            s1_opt: init_opt,
            min_opt: init_opt,
            max_opt: init_opt,
            total_opt_travel: 0,
            total_motor_steps: 0,
            opt_reversals: 0,
            large_opt_reversals: 0,
            motor_reversals: 0,
            last_opt_dir: 0,
            cur_opt_leg_steps: 0,
            last_large_opt_dir: 0,
            large_rev_thresh_steps,
            samples: Vec::new(),
        }
    }

    #[inline]
    pub const fn profile(&self) -> &CameraProfile {
        &self.profile
    }

    #[inline]
    pub const fn battery(&self) -> &BatterySpec {
        &self.battery
    }

    #[inline]
    pub const fn aperture_f(&self) -> f64 {
        self.aperture_f
    }

    #[inline]
    pub const fn eff_max_sps(&self) -> u16 {
        self.eff_max_sps
    }

    #[inline]
    pub const fn time_ms(&self) -> f64 {
        self.t_ms
    }

    #[inline]
    pub const fn motor_pulse(&self) -> i32 {
        self.actuator.motor_pulse()
    }

    #[inline]
    pub const fn motor_dir(&self) -> MotorDir {
        self.actuator.dir()
    }

    /// Eval/oracle-only true optical pulse (never exposed to `CausalFrameObs`).
    #[inline]
    pub const fn optical_pulse(&self) -> i32 {
        self.actuator.optical_pulse()
    }

    /// Eval/oracle-only true optical extension in `µm`.
    #[inline]
    pub fn optical_um(&self) -> f64 {
        self.actuator.optical_um()
    }

    /// Eval/oracle-only unit tolerance (never exposed to `CausalFrameObs`).
    #[inline]
    pub const fn tolerance(&self) -> UnitToleranceDr {
        self.tol
    }

    #[inline]
    pub fn um_per_pulse(&self) -> f64 {
        self.actuator.config().um_per_pulse
    }

    #[inline]
    pub const fn energy(&self) -> &EnergyLedger {
        &self.energy
    }

    #[inline]
    pub fn clone_actuator(&self) -> LeadscrewPlant {
        self.actuator.clone()
    }

    #[inline]
    pub fn s1_actuator_snapshot(&self) -> Option<&LeadscrewPlant> {
        self.s1_actuator.as_ref()
    }

    #[inline]
    pub fn motion_samples(&self) -> &[MotionSample] {
        &self.samples
    }

    /// Nominal `60–120 Hz` control/preview loop rate supported by `profile`.
    pub fn nominal_loop_hz(&self) -> f64 {
        let lv = self.profile.sensor().live_view_rate_hz;
        let max_pd = self
            .profile
            .phase_detect()
            .array()
            .map_or(lv, |a| a.max_tick_rate_hz);
        let max_c = self.profile.sensor().max_contrast_rate_hz;
        let peak = lv.max(max_pd).max(max_c);
        if peak >= 119.0 {
            120.0
        } else {
            lv.clamp(59.0, 120.0)
        }
    }

    /// Live-view preview cadence (`~60 Hz`, or `120 Hz` on `ref_ff_dualpixel`).
    pub fn preview_rate_hz(&self) -> f64 {
        self.profile.sensor().live_view_rate_hz.clamp(30.0, 120.0)
    }

    /// Active sensor readout rate (`60–120 Hz` in normal/bright light; steps down
    /// only in dim light `EV < 0` so `T_exp <= T_VD` gathers real photons).
    pub fn sensor_rate_hz_for_ev(&self, ev: f64, is_preview: bool) -> f64 {
        if is_preview {
            return self.preview_rate_hz();
        }
        let min_hz = self.profile.sensor().min_live_view_rate_hz.clamp(7.5, 60.0);
        let lv_hz = self.profile.sensor().live_view_rate_hz.clamp(59.0, 120.0);
        let nom_hz = self.nominal_loop_hz();
        if ev >= 6.0 {
            nom_hz
        } else if ev >= 0.0 {
            lv_hz
        } else if ev >= -2.2 {
            30.0_f64.max(min_hz)
        } else {
            15.0_f64.max(min_hz)
        }
    }

    /// Sensor + ISP readout delay after exposure end (`ms`).
    pub fn readout_delay_ms(&self, frame_dt_ms: f64) -> f64 {
        let isp_ms = self
            .profile
            .phase_detect()
            .array()
            .map_or(1.5, |a| f64::from(a.compute_latency_us) * 1e-3);
        let base = (0.25 * frame_dt_ms).clamp(1.8, 6.0) + isp_ms + self.tol.readout_jitter_ms;
        base.max(1.0)
    }

    /// Marks the transition from pre-S1 preview to active AF at exact `t_ms = 0.0`,
    /// settling any leftover preview flyby and snapshotting the exact actuator state.
    pub fn begin_active_af(&mut self) {
        self.unsettled_ms = 0.0;
        self.t_ms = 0.0;
        self.s1_actuator = Some(self.actuator.clone());
        let opt = self.actuator.optical_pulse();
        self.active_started = true;
        self.s1_opt = opt;
        self.min_opt = opt;
        self.max_opt = opt;
        self.total_opt_travel = 0;
        self.total_motor_steps = 0;
        self.opt_reversals = 0;
        self.large_opt_reversals = 0;
        self.motor_reversals = 0;
        self.last_opt_dir = 0;
        self.cur_opt_leg_steps = 0;
        self.last_large_opt_dir = 0;
        self.samples.clear();
        self.samples.push(MotionSample {
            t_ms: 0.0,
            optical_pulse: opt,
            motor_pulse: self.actuator.motor_pulse(),
        });
    }

    /// Advances the episode clock without motor movement, optionally billing
    /// active-servo hold power.
    pub fn advance_time(&mut self, phase: EnergyPhase, dt_ms: f64, bill_hold: bool) {
        let dt = dt_ms.max(0.0);
        if dt <= 0.0 {
            return;
        }
        self.t_ms += dt;
        self.actuator.advance_time_ms(dt);
        self.unsettled_ms = (self.unsettled_ms - dt).max(0.0);
        self.energy.record_duration(phase, dt);
        if bill_hold {
            self.energy
                .record_hold(phase, dt, self.profile.actuator().hold_power_mw);
        }
    }

    /// Bills CPU compute energy (at `profile.compute().active_power_mw`) and
    /// optionally advances the wall clock by `cpu_ms` (e.g. during active AF).
    pub fn bill_cpu(&mut self, phase: EnergyPhase, cpu_ms: f64, advance_clock: bool) {
        let ms = if cpu_ms.is_finite() {
            cpu_ms.max(0.0)
        } else {
            0.0
        };
        if ms <= 0.0 {
            return;
        }
        self.energy
            .record_cpu(phase, ms, self.profile.compute().active_power_mw);
        if advance_clock {
            self.advance_time(phase, ms, phase == EnergyPhase::ActiveAf);
        }
    }

    /// Ensures any in-flight `flyby` move finishes mechanical damping settle
    /// before terminating AF or releasing the shutter.
    pub fn settle_for_finish(&mut self, phase: EnergyPhase) {
        if self.unsettled_ms > 0.0 {
            let rem = self.unsettled_ms;
            self.advance_time(phase, rem, phase == EnergyPhase::ActiveAf);
            self.unsettled_ms = 0.0;
        }
    }

    fn settle_duration_ms(&self, pps: u16) -> f64 {
        let cfg = self.actuator.config();
        let decel_pps = f64::from(cfg.lens.scan_max_pps.min(pps).max(500));
        1_000.0 * f64::from(cfg.lens.settle_pulses) / decel_pps + cfg.base_settle_ms
    }

    /// Executes one actuator move through the stock safety/slew-clamped [`LeadscrewPlant`].
    /// In `PowerMode::ContinuousTrack` preview phases, enforces the rolling 10 s
    /// `<= 2.5%` preview motor duty cap.
    pub fn move_to(
        &mut self,
        phase: EpisodePhase,
        requested_pulse: i32,
        requested_pps: u16,
        flyby: bool,
    ) -> WholeSystemMoveReceipt {
        let ephase = phase.energy_phase();
        let profile_max_pps = self.profile.actuator().max_velocity_sps;
        if requested_pps > profile_max_pps {
            self.safety.slew_violations = self.safety.slew_violations.saturating_add(1);
        }
        let applied_cap = requested_pps.clamp(1, self.eff_max_sps);
        let mut target = requested_pulse;
        let mut duty_clipped = false;

        if phase.is_preview() && self.power_mode.enforces_preview_duty_cap() {
            let rem_ms = self
                .energy
                .remaining_preview_motor_ms(self.t_ms, PRE_TRIGGER_MAX_DUTY);
            let cur_m = self.actuator.motor_pulse();
            let clamped_t = self.profile.actuator().clamp_pos(target);
            if clamped_t != cur_m {
                let mut probe = self.actuator.clone();
                let est = probe.move_to(clamped_t, applied_cap, flyby).elapsed_ms;
                if est > rem_ms {
                    duty_clipped = true;
                    self.safety.preview_moves_duty_clipped =
                        self.safety.preview_moves_duty_clipped.saturating_add(1);
                    // Binary-search largest partial step fitting strictly within `rem_ms`.
                    let dir = if clamped_t > cur_m { 1 } else { -1 };
                    let mut lo = 0i32;
                    let mut hi = (clamped_t - cur_m).abs();
                    while lo < hi {
                        let mid = lo + (hi - lo + 1) / 2;
                        let mut p = self.actuator.clone();
                        if p.move_to(cur_m + dir * mid, applied_cap, flyby).elapsed_ms <= rem_ms {
                            lo = mid;
                        } else {
                            hi = mid - 1;
                        }
                    }
                    target = cur_m + dir * lo;
                }
            }
        }

        let r = self.actuator.move_to(target, applied_cap, flyby);
        if r.applied_pps > profile_max_pps || r.applied_pps > self.eff_max_sps {
            self.safety.slew_violations = self.safety.slew_violations.saturating_add(1);
        }
        if r.pulse_clamped {
            self.safety.clamped_pulse_cmds = self.safety.clamped_pulse_cmds.saturating_add(1);
        }
        if r.pps_clamped || requested_pps > self.eff_max_sps {
            self.safety.clamped_pps_cmds = self.safety.clamped_pps_cmds.saturating_add(1);
        }
        self.safety.max_applied_pps = self.safety.max_applied_pps.max(r.applied_pps);

        if r.motor_pulses_moved > 0 {
            self.t_ms += r.elapsed_ms;
            self.energy.record_duration(ephase, r.elapsed_ms);
            let drive_mw = self.profile.actuator().drive_power_mw;
            self.energy
                .record_motor(ephase, self.t_ms, r.elapsed_ms, drive_mw);
            self.unsettled_ms = if flyby {
                self.settle_duration_ms(r.applied_pps)
            } else {
                0.0
            };
            if phase.is_preview()
                && self.power_mode.enforces_preview_duty_cap()
                && self.energy.max_preview_duty_10s > PRE_TRIGGER_MAX_DUTY + 1e-6
            {
                self.safety.preview_duty_violations =
                    self.safety.preview_duty_violations.saturating_add(1);
            }
            if self.active_started && !phase.is_preview() {
                self.record_active_motion(r.motor_pulses_moved, r.optical_pulses_moved, r.reversed);
            }
        }

        if self.actuator.verify_invariants().is_err() {
            self.safety.safety_violations = self.safety.safety_violations.saturating_add(1);
        }
        self.safety.max_preview_duty_10s = self.energy.max_preview_duty_10s;

        WholeSystemMoveReceipt {
            applied_target_pulse: r.applied_target_pulse,
            applied_pps: r.applied_pps,
            motor_pulses_moved: r.motor_pulses_moved,
            optical_pulses_moved: r.optical_pulses_moved,
            reversed: r.reversed,
            elapsed_ms: r.elapsed_ms,
            motor_energy_mj: r.elapsed_ms * self.profile.actuator().drive_power_mw * 1e-3,
            duty_clipped,
        }
    }

    fn record_active_motion(&mut self, motor_moved: u32, opt_delta: i32, motor_rev: bool) {
        self.total_motor_steps = self.total_motor_steps.saturating_add(motor_moved);
        if motor_rev {
            self.motor_reversals = self.motor_reversals.saturating_add(1);
        }
        let opt = self.actuator.optical_pulse();
        self.min_opt = self.min_opt.min(opt);
        self.max_opt = self.max_opt.max(opt);
        if opt_delta != 0 {
            let abs_d = opt_delta.unsigned_abs();
            self.total_opt_travel = self.total_opt_travel.saturating_add(abs_d);
            let dir = if opt_delta > 0 { 1 } else { -1 };
            if self.last_opt_dir != 0 && dir != self.last_opt_dir {
                self.opt_reversals = self.opt_reversals.saturating_add(1);
                self.cur_opt_leg_steps = abs_d;
            } else {
                self.cur_opt_leg_steps = self.cur_opt_leg_steps.saturating_add(abs_d);
            }
            self.last_opt_dir = dir;
            if self.cur_opt_leg_steps >= self.large_rev_thresh_steps {
                if self.last_large_opt_dir != 0 && dir != self.last_large_opt_dir {
                    self.large_opt_reversals = self.large_opt_reversals.saturating_add(1);
                }
                self.last_large_opt_dir = dir;
            }
        }
        self.samples.push(MotionSample {
            t_ms: self.t_ms,
            optical_pulse: opt,
            motor_pulse: self.actuator.motor_pulse(),
        });
    }

    /// Records the current pose into the active motion trace (used on hold frames).
    pub fn record_pose_sample(&mut self) {
        if self.active_started {
            self.samples.push(MotionSample {
                t_ms: self.t_ms,
                optical_pulse: self.actuator.optical_pulse(),
                motor_pulse: self.actuator.motor_pulse(),
            });
        }
    }

    pub fn motion_summary(&self) -> MotionTraceSummary {
        MotionTraceSummary {
            s1_optical_pulse: self.s1_opt,
            final_optical_pulse: self.actuator.optical_pulse(),
            min_optical_pulse: self.min_opt,
            max_optical_pulse: self.max_opt,
            total_optical_travel_steps: self.total_opt_travel,
            total_motor_steps: self.total_motor_steps,
            optical_reversals: self.opt_reversals,
            large_optical_reversals: self.large_opt_reversals,
            motor_reversals: self.motor_reversals,
        }
    }

    pub fn safety_audit(&self) -> PlantSafetyAudit {
        let mut s = self.safety;
        if self.actuator.verify_invariants().is_err() && s.safety_violations == 0 {
            s.safety_violations = 1;
        }
        s.max_preview_duty_10s = self.energy.max_preview_duty_10s;
        s
    }

    /// Exact single-leg settled move time (`ms`) and motor target to reach `target_opt`
    /// from an arbitrary cloned [`LeadscrewPlant`] snapshot at `max_pps`.
    pub fn exact_single_leg_to(
        snapshot: &LeadscrewPlant,
        target_opt: i32,
        max_pps: u16,
    ) -> (i32, f64, i32) {
        let cur_opt = snapshot.optical_pulse();
        let lash = i32::from(snapshot.config().true_backlash_pulses);
        let soft_min = i32::from(snapshot.config().lens.soft_min_pulse);
        let soft_max = i32::from(snapshot.config().lens.soft_max_pulse);
        let cmd = if target_opt == cur_opt {
            snapshot.motor_pulse()
        } else if target_opt > cur_opt {
            target_opt.clamp(soft_min, soft_max)
        } else {
            (target_opt - lash).clamp(soft_min, soft_max)
        };
        let mut probe = snapshot.clone();
        let r = probe.move_to(cmd, max_pps, false);
        (cmd, r.elapsed_ms, probe.optical_pulse())
    }

    /// Samples a lightweight causal [`IdleGateTick`] without advancing the clock
    /// or synthesizing the full optical/vision frame.
    pub fn sample_idle_gate(
        &mut self,
        scene: &VideoSceneSpec,
        phase: EpisodePhase,
        dt_ms: f64,
        just_finished_closeup_shot: bool,
        ms_since_last_shot: Option<f64>,
    ) -> IdleGateTick {
        let snap = scene.snapshot_at(&self.profile, self.aperture_f, self.t_ms);
        let (gyro_rad_s, body_pitch_rad) = if self.profile.imu().present {
            let g_sd = self.profile.imu().gyro_noise_rad_s * self.noise_scale;
            (
                [
                    snap.body_gyro_rad_s[0] + self.rng.normal(0.0, g_sd),
                    snap.body_gyro_rad_s[1] + self.rng.normal(0.0, g_sd),
                ],
                snap.body_pitch_rad + self.rng.normal(0.0, 0.005 * self.noise_scale),
            )
        } else {
            ([0.0, 0.0], 0.0)
        };
        let rem = if self.power_mode.enforces_preview_duty_cap() {
            self.energy
                .remaining_preview_motor_ms(self.t_ms, PRE_TRIGGER_MAX_DUTY)
        } else {
            f64::INFINITY
        };
        IdleGateTick {
            t_ms: self.t_ms,
            dt_ms,
            phase,
            gyro_rad_s,
            body_pitch_rad,
            just_finished_closeup_shot,
            ms_since_last_shot,
            commanded_pulse: self.actuator.motor_pulse(),
            motor_dir: self.actuator.dir(),
            remaining_preview_motor_ms: rem,
        }
    }

    /// Captures and delivers one causal frame plus separate eval-only [`OracleSideInfo`].
    pub fn capture_frame(
        &mut self,
        scene: &VideoSceneSpec,
        req: &FrameRequest,
    ) -> (CausalFrameObs, OracleSideInfo) {
        let is_preview = req.phase.is_preview();
        let frame_rate_hz = self.sensor_rate_hz_for_ev(scene.ev, is_preview);
        let nominal_loop_hz = self.nominal_loop_hz();
        let base_dt_ms = 1_000.0 / frame_rate_hz;
        let coadd = req.coadd_frames.clamp(1, 8);
        let coadd_n = f64::from(coadd);
        let frame_dt_ms = base_dt_ms * coadd_n;
        let readout_delay_ms = self.readout_delay_ms(base_dt_ms);

        // Single-frame integration time strictly bounded by `T_VD` and daylight AE cap.
        let ap = self.aperture_f;
        let min_exp_s =
            (f64::from(self.profile.sensor().min_exposure_us) * 1e-6).clamp(1e-6, 1.0 / 8_000.0);
        let t_100_s = (ap * ap) / scene.ev.exp2();
        let ae_cap_s = (t_100_s * (PHASE_MIN_DAYLIGHT_CAP_S / (7.84 / 4_096.0))).max(min_exp_s);
        let t_exp_s = ae_cap_s.min(base_dt_ms * 1e-3);
        let exp_ms = t_exp_s * 1e3;

        let exp_cmd_pulse = self.actuator.motor_pulse();
        let (exposure_mid_ms, delivery_ms) = if req.advance_clock {
            let t_start = self.t_ms;
            let mid = t_start + 0.5 * frame_dt_ms;
            // In preview, frames are pipelined on the `frame_dt_ms` live-view cadence
            // (so a frame delivered at `t_start + frame_dt_ms` was exposed earlier by
            // `readout_delay_ms`). In active AF, waiting for a fresh post-move frame
            // pays full `frame_dt_ms + readout_delay_ms`.
            if is_preview {
                let deliv = t_start + frame_dt_ms;
                let causal_mid = (deliv - readout_delay_ms - 0.5 * exp_ms).min(deliv - 0.5);
                self.advance_time(req.phase.energy_phase(), frame_dt_ms, false);
                (causal_mid, deliv)
            } else {
                let step_ms = frame_dt_ms + readout_delay_ms;
                self.advance_time(EnergyPhase::ActiveAf, step_ms, true);
                (mid, t_start + step_ms)
            }
        } else {
            let deliv = self.t_ms;
            let causal_mid = deliv - readout_delay_ms - 0.5 * exp_ms;
            (causal_mid, deliv)
        };

        let snap = scene.snapshot_at(&self.profile, ap, exposure_mid_ms);
        let lens_z_um = self.actuator.optical_um();

        // Rotational shake & stabilization attenuation.
        let stab = self.profile.stabilization_residual_factor();
        let res_gyro_true = [
            snap.body_gyro_rad_s[0] * stab,
            snap.body_gyro_rad_s[1] * stab,
        ];
        let res_omega = res_gyro_true[0].hypot(res_gyro_true[1]);
        let smear_px = res_omega * t_exp_s * self.profile.px_per_rad();
        let smear_atten = 1.0 / (1.0 + 0.35 * smear_px * smear_px);
        let smear_lo = (-(smear_px / 6.5).powi(2)).exp();

        let (gyro_rad_s, stabilized_gyro_rad_s, body_pitch_rad) = if self.profile.imu().present {
            let g_sd = self.profile.imu().gyro_noise_rad_s * self.noise_scale;
            let nx = self.rng.normal(0.0, g_sd);
            let ny = self.rng.normal(0.0, g_sd);
            (
                [snap.body_gyro_rad_s[0] + nx, snap.body_gyro_rad_s[1] + ny],
                [res_gyro_true[0] + nx * stab, res_gyro_true[1] + ny * stab],
                snap.body_pitch_rad + self.rng.normal(0.0, 0.005 * self.noise_scale),
            )
        } else {
            ([0.0, 0.0], [0.0, 0.0], 0.0)
        };

        // Full-pupil CDAF photon budget (no artificial floor at EV -6!).
        let s = *self.profile.sensor();
        let full_flux = REF_FULL_PUPIL_FLUX_EV2
            * (s.quantum_efficiency / 0.65)
            * (s.cfa.luma_site_fraction() / 0.5)
            * (s.pixel_pitch_um / 3.76).powi(2)
            * (scene.ev - 2.0).exp2()
            * (2.8 / ap).powi(2);
        let n_pe_full = (full_flux * t_exp_s).max(0.0) * coadd_n;
        let read_var_single =
            s.read_noise_e.powi(2) + s.row_noise_e.powi(2) + s.dark_current_e_per_s * t_exp_s;
        let full_px_snr = n_pe_full
            / (n_pe_full * s.shot_noise_gain.max(0.0) + read_var_single * coadd_n)
                .max(1e-12)
                .sqrt();
        let roi_cdaf_snr = full_px_snr * 6.0;
        let cdaf_snr_gain = (roi_cdaf_snr / (roi_cdaf_snr + 2.5)).clamp(0.0, 0.98);
        let ap_scale = (ap / 2.8).clamp(0.25, 8.0);
        let sigma_hi = NOMINAL_CDAF_SIGMA_HI_UM * ap_scale;
        let sigma_lo = NOMINAL_CDAF_SIGMA_LO_UM * ap_scale;
        let noise_floor = (2.5 + 1.8 * read_var_single.sqrt() / coadd_n.sqrt()).max(0.8);
        let flicker = (1.0 + self.rng.normal(0.0, 0.015 * self.noise_scale)).max(0.85);

        // Phase-detect photon budget (reusing `gr_af_core::phase_flux_e_per_s`).
        let pd = self.profile.phase_detect();
        let (phase_meta, snr_unit_roi, max_disp_px) = match pd.array() {
            Some(arr) if scene.ev >= arr.min_ev => {
                let flux_pd = phase_flux_e_per_s(&self.profile, scene.ev, ap);
                let n_pe_pd = (flux_pd * t_exp_s).max(0.0) * coadd_n;
                let px_snr_pd = n_pe_pd
                    / (n_pe_pd * s.shot_noise_gain.max(0.0) + read_var_single * coadd_n)
                        .max(1e-12)
                        .sqrt();
                let density_gain = (arr.pair_density.clamp(1e-5, 1.0) / REF_PAIR_DENSITY)
                    .sqrt()
                    .clamp(0.45, 6.0);
                let strip_gain = (f64::from(arr.strip_length_px) * f64::from(arr.strip_rows)
                    / (116.0 * 8.0))
                    .sqrt()
                    .clamp(0.5, 2.5);
                let snr_u = REF_ROI_PHASE_N_EFF.sqrt()
                    * px_snr_pd
                    * density_gain
                    * strip_gain
                    * smear_atten.sqrt();
                let max_d = f64::from(arr.max_disparity_px).max(4.0);
                let k_pd = arr.phase_slope_um_per_px(ap).max(2.0);
                (
                    PhaseMeta {
                        active: true,
                        is_cross: pd.has_vertical_disparity(),
                        lag_step_px: max_d / (CORR_HALF_TAPS as f64),
                        k_pd_um_per_px: k_pd,
                        contrast_gate: arr.contrast_gate_primary,
                        noise_scale: self.noise_scale,
                    },
                    snr_u,
                    max_d,
                )
            }
            _ => (
                PhaseMeta {
                    active: false,
                    is_cross: false,
                    lag_step_px: 0.0,
                    k_pd_um_per_px: 0.0,
                    contrast_gate: 1.0,
                    noise_scale: self.noise_scale,
                },
                0.0,
                0.0,
            ),
        };

        // Precompute the 5 distinct depth-layer optical templates once per frame.
        let layer_exts = [
            snap.carry_override_ext_um.unwrap_or(snap.subject_ext_um),
            snap.carry_override_ext_um
                .unwrap_or(snap.extension_ext_um.unwrap_or(snap.subject_ext_um)),
            snap.carry_override_ext_um
                .unwrap_or(snap.obstacle_ext_um.unwrap_or(snap.subject_ext_um)),
            snap.carry_override_ext_um
                .unwrap_or(snap.occluder_ext_um.unwrap_or(snap.subject_ext_um)),
            snap.carry_override_ext_um.unwrap_or(snap.bg_ext_um),
        ];
        let mut cdaf_tpl = [LayerCdafTemplate {
            hi_factor: 0.0,
            lo_factor: 0.0,
        }; NUM_LAYERS];
        let mut phase_tpl = [LayerPhaseTemplate {
            taps: [0.0; CORR_TAPS],
        }; NUM_LAYERS];
        for li in 0..NUM_LAYERS {
            let dz = layer_exts[li] - lens_z_um;
            cdaf_tpl[li] = LayerCdafTemplate {
                hi_factor: (-0.5 * (dz / sigma_hi).powi(2)).exp() * smear_atten,
                lo_factor: (-0.5 * (dz / sigma_lo).powi(2)).exp() * smear_lo,
            };
            if phase_meta.active {
                let dz_meas = dz * self.tol.phase_gain + self.tol.phase_bias_um;
                let stripes = if li <= 1 {
                    scene.texture_override
                } else {
                    TextureOverride::Natural
                };
                phase_tpl[li] = build_layer_phase_template(
                    dz_meas / phase_meta.k_pd_um_per_px,
                    max_disp_px,
                    phase_meta.lag_step_px,
                    stripes,
                );
            }
        }

        // Rasterize the 16×16 fine ROI cells and pool into G×G hardware ISP tiles.
        let roi = clamp_roi_xyxy(req.roi_xyxy_norm, 0.02);
        let rw = roi[2] - roi[0];
        let rh = roi[3] - roi[1];
        let side = self.granularity.side();
        let span = self.granularity.cell_span();
        let cells_per_tile = (span * span) as f64;
        let a_tile = 1.0 / (self.granularity.tile_count() as f64);
        let rgb_noise_sd = (0.04 / (full_px_snr + 0.5)).clamp(0.002, 0.12) * self.noise_scale;

        let mut oracle_mask = RoiMask::empty();
        let mut roi_patch_rgb8 = vec![0u8; ROI_MASK_CELLS * 3];
        let mut tiles = Vec::with_capacity(side * side);
        let mut occ_cells = 0usize;
        let mut subj_total_cells = 0usize;

        let pd_arr: Option<&PhaseArraySpec> = self.profile.phase_detect().array();

        for tr in 0..side {
            for tc in 0..side {
                let mut sum_hi = 0.0;
                let mut sum_lo = 0.0;
                let mut sum_hi_h = 0.0;
                let mut sum_hi_v = 0.0;
                let mut sum_lo_h = 0.0;
                let mut sum_lo_v = 0.0;
                let mut sum_luma = 0.0;
                let mut sum_clip = 0.0;
                let mut sum_hv = 0.0;
                let mut sum_rgb = [0.0_f64; 3];
                let mut pd_cells = 0usize;
                let mut layer_pd_weight = [0.0_f64; NUM_LAYERS];

                for r in (tr * span)..((tr + 1) * span) {
                    let ny = roi[1] + ((r as f64 + 0.5) / ROI_MASK_SIDE as f64) * rh;
                    for c in (tc * span)..((tc + 1) * span) {
                        let nx = roi[0] + ((c as f64 + 0.5) / ROI_MASK_SIDE as f64) * rw;
                        let cell_idx = r * ROI_MASK_SIDE + c;
                        let layer = scene.layer_at(&snap, nx, ny);
                        let li = layer_index(layer);
                        let props = sample_cell_props(scene, layer, cell_idx);

                        // Ground-truth oracle mask (never placed into `CausalFrameObs`).
                        match layer {
                            SceneLayerKind::Subject => {
                                oracle_mask.subject_q8[cell_idx] = 255;
                                subj_total_cells += 1;
                            }
                            SceneLayerKind::SubjectExtension => {
                                oracle_mask.subject_q8[cell_idx] = 180;
                            }
                            SceneLayerKind::Obstacle => {
                                oracle_mask.obstacle_q8[cell_idx] = 255;
                            }
                            SceneLayerKind::Occluder => {
                                oracle_mask.obstacle_q8[cell_idx] = 255;
                                occ_cells += 1;
                            }
                            SceneLayerKind::Background => {}
                        }

                        // Defocus-attenuated RGB (blends gently toward neutral mean when blurred).
                        let blur_mix = (1.0 - cdaf_tpl[li].lo_factor).clamp(0.0, 0.55) as f32;
                        let mean_l =
                            0.2126 * props.rgb[0] + 0.7152 * props.rgb[1] + 0.0722 * props.rgb[2];
                        let mut crgb = [0.0_f64; 3];
                        for ch in 0..3 {
                            let v = f64::from(props.rgb[ch] * (1.0 - blur_mix) + mean_l * blur_mix);
                            let noisy = if rgb_noise_sd > 0.0 {
                                (v + (self.rng.next_f64() - 0.5) * 3.464 * rgb_noise_sd)
                                    .clamp(0.0, 1.0)
                            } else {
                                v.clamp(0.0, 1.0)
                            };
                            crgb[ch] = noisy;
                            roi_patch_rgb8[cell_idx * 3 + ch] = lin_to_srgb_u8(noisy);
                        }
                        sum_rgb[0] += crgb[0];
                        sum_rgb[1] += crgb[1];
                        sum_rgb[2] += crgb[2];
                        sum_luma += f64::from(mean_l).max(0.02);

                        let amp = 160.0 * props.contrast * cdaf_snr_gain;
                        let ch_hi = amp * cdaf_tpl[li].hi_factor;
                        let ch_lo = amp * cdaf_tpl[li].lo_factor;
                        sum_hi += ch_hi;
                        sum_lo += ch_lo;
                        sum_hi_h += ch_hi * props.hv_ratio;
                        sum_hi_v += ch_hi * (1.0 - props.hv_ratio);
                        sum_lo_h += ch_lo * props.hv_ratio;
                        sum_lo_v += ch_lo * (1.0 - props.hv_ratio);
                        sum_clip += props.clipped;
                        sum_hv += props.hv_ratio;

                        if phase_meta.active
                            && pd_arr.is_some_and(|a| a.contains_normalized(nx, ny))
                        {
                            pd_cells += 1;
                            let orient = if phase_meta.is_cross {
                                1.0
                            } else {
                                // Isotropic texture (`hv_ratio ≈ 0.5`) has full L/R visibility;
                                // pure horizontal lines (`hv_ratio == 0.0`) stay strictly `0.0`.
                                (props.hv_ratio / 0.45).clamp(0.0, 1.0)
                            };
                            layer_pd_weight[li] += props.contrast * orient;
                        }
                    }
                }

                let inv_c = 1.0 / cells_per_tile;
                let clean_hi = sum_hi * inv_c;
                let clean_lo = sum_lo * inv_c;
                let sd_hi_roi = (0.08 * noise_floor + 0.02 * clean_hi) / coadd_n.sqrt();
                let sd_lo_roi = (0.07 * noise_floor + 0.02 * clean_lo) / coadd_n.sqrt();
                let inv_sqrt_a = 1.0 / a_tile.sqrt();
                let sd_hi_t = sd_hi_roi * inv_sqrt_a;
                let sd_lo_t = sd_lo_roi * inv_sqrt_a;
                let fv_hi = (flicker * (clean_hi + noise_floor)
                    + self.rng.normal(0.0, sd_hi_t * self.noise_scale))
                .max(1e-3);
                let fv_lo = (flicker * (clean_lo + noise_floor)
                    + self.rng.normal(0.0, sd_lo_t * self.noise_scale))
                .max(1e-3);
                let fv_hi_h = (flicker * sum_hi_h * inv_c
                    + 0.5 * noise_floor
                    + self.rng.normal(0.0, 0.7 * sd_hi_t * self.noise_scale))
                .max(0.0);
                let fv_hi_v = (flicker * sum_hi_v * inv_c
                    + 0.5 * noise_floor
                    + self.rng.normal(0.0, 0.7 * sd_hi_t * self.noise_scale))
                .max(0.0);
                let fv_lo_h = (flicker * sum_lo_h * inv_c
                    + 0.5 * noise_floor
                    + self.rng.normal(0.0, 0.7 * sd_lo_t * self.noise_scale))
                .max(0.0);
                let fv_lo_v = (flicker * sum_lo_v * inv_c
                    + 0.5 * noise_floor
                    + self.rng.normal(0.0, 0.7 * sd_lo_t * self.noise_scale))
                .max(0.0);
                // Estimate reported variance strictly from noisy observed focus values (no clean leak).
                let est_sd_hi_t = ((0.08 * noise_floor + 0.02 * (fv_hi - noise_floor).max(0.0))
                    / coadd_n.sqrt())
                    * inv_sqrt_a;
                let est_sd_lo_t = ((0.07 * noise_floor + 0.02 * (fv_lo - noise_floor).max(0.0))
                    / coadd_n.sqrt())
                    * inv_sqrt_a;

                let in_pdaf_frac = (pd_cells as f64) * inv_c;
                let mut phase_taps = [0.0_f32; CORR_TAPS];
                let mut phase_noise_var = 1.0 / a_tile;
                let mut phase_sat_frac = 0.0;
                if phase_meta.active && pd_cells > 0 {
                    let inv_pd = 1.0 / (pd_cells as f64);
                    phase_noise_var = 1.0 / (a_tile * in_pdaf_frac).max(1e-6);
                    let tap_sd = phase_noise_var.sqrt() * self.noise_scale;
                    for (k, slot) in phase_taps.iter_mut().enumerate() {
                        let mut sig = 0.0;
                        for li in 0..NUM_LAYERS {
                            let w = layer_pd_weight[li];
                            if w > 0.0 {
                                sig += w * phase_tpl[li].taps[k];
                            }
                        }
                        sig *= inv_pd * snr_unit_roi;
                        let n = if tap_sd > 0.0 {
                            fast_unit_normal(&mut self.rng) * tap_sd
                        } else {
                            0.0
                        };
                        *slot = (sig + n) as f32;
                    }
                    let edge_max = phase_taps[0]
                        .max(phase_taps[1])
                        .max(phase_taps[CORR_TAPS - 2])
                        .max(phase_taps[CORR_TAPS - 1]);
                    let all_max = phase_taps.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    if f64::from(edge_max) > PEAK_DETECT_SIGMA * phase_noise_var.sqrt()
                        && edge_max >= 0.95 * all_max
                    {
                        phase_sat_frac = 1.0;
                    }
                }

                let cx = roi[0] + ((tc as f64 + 0.5) / side as f64) * rw;
                let cy = roi[1] + ((tr as f64 + 0.5) / side as f64) * rh;
                tiles.push(TileOpticalRead {
                    row: tr as u8,
                    col: tc as u8,
                    center_norm: [cx, cy],
                    in_pdaf_fraction: in_pdaf_frac,
                    fv_hi,
                    fv_lo,
                    fv_hi_h,
                    fv_hi_v,
                    fv_lo_h,
                    fv_lo_v,
                    luma: (flicker * (0.5 + sum_luma * inv_c)).max(0.1),
                    noise_floor,
                    noise_var_hi: est_sd_hi_t * est_sd_hi_t,
                    noise_var_lo: est_sd_lo_t * est_sd_lo_t,
                    clipped_frac: (sum_clip * inv_c).clamp(0.0, 1.0),
                    hv_ratio: (sum_hv * inv_c).clamp(0.0, 1.0),
                    mean_rgb_srgb: [
                        lin_to_srgb_u8(sum_rgb[0] * inv_c),
                        lin_to_srgb_u8(sum_rgb[1] * inv_c),
                        lin_to_srgb_u8(sum_rgb[2] * inv_c),
                    ],
                    phase_taps,
                    phase_noise_var,
                    phase_saturated_frac: phase_sat_frac,
                });
            }
        }

        let unmasked = reduce_tiles(&tiles, self.granularity, &RoiMask::full_box(), phase_meta);
        let masked = reduce_tiles(&tiles, self.granularity, &req.mask, phase_meta);

        // Sample up to 4 causal inner-zone cross-zone phase anchors.
        let anchor_pts = if req.anchor_points.is_empty() {
            default_inner_anchor_points(&self.profile, roi)
        } else {
            req.anchor_points
                .iter()
                .copied()
                .take(MAX_CROSS_ZONE_ANCHORS)
                .collect()
        };
        let mut cross_zone_anchors = Vec::with_capacity(anchor_pts.len());
        let mut same_object_anchor_mask = [false; MAX_CROSS_ZONE_ANCHORS];
        for (ai, pt) in anchor_pts.into_iter().enumerate() {
            let ax = pt[0].clamp(0.0, 1.0);
            let ay = pt[1].clamp(0.0, 1.0);
            let layer = scene.layer_at(&snap, ax, ay);
            let li = layer_index(layer);
            same_object_anchor_mask[ai] = matches!(
                layer,
                SceneLayerKind::Subject | SceneLayerKind::SubjectExtension
            );
            let props = sample_cell_props(scene, layer, (ai * 37 + 19) % ROI_MASK_CELLS);
            let in_pdaf =
                phase_meta.active && pd_arr.is_some_and(|a| a.contains_normalized(ax, ay));
            let phase = if in_pdaf {
                // Each anchor pools roughly a 1/4-ROI zone (`noise_sd = 2.0`).
                let anc_noise_sd = 2.0;
                let orient = if phase_meta.is_cross {
                    1.0
                } else {
                    (props.hv_ratio / 0.45).clamp(0.0, 1.0)
                };
                let gain = props.contrast * orient * snr_unit_roi;
                let mut taps = [0.0_f32; CORR_TAPS];
                for (k, slot) in taps.iter_mut().enumerate() {
                    let n = self.rng.normal(0.0, anc_noise_sd * self.noise_scale);
                    *slot = (gain * phase_tpl[li].taps[k] + n) as f32;
                }
                extract_phase_curve(CurveExtractInput {
                    taps,
                    noise_sd: anc_noise_sd,
                    hv_ratio: props.hv_ratio,
                    clipped_fraction: props.clipped,
                    saturated_frac: 0.0,
                    in_pdaf_fraction: 1.0,
                    meta: phase_meta,
                })
            } else {
                PhaseCorrCurve33::empty()
            };
            let amp = 160.0 * props.contrast * cdaf_snr_gain;
            let anc_hi_clean = amp * cdaf_tpl[li].hi_factor;
            let anc_lo_clean = amp * cdaf_tpl[li].lo_factor;
            let anc_sd_hi = 2.0 * (0.08 * noise_floor + 0.02 * anc_hi_clean) / coadd_n.sqrt();
            let anc_sd_lo = 2.0 * (0.07 * noise_floor + 0.02 * anc_lo_clean) / coadd_n.sqrt();
            let luma =
                f64::from(0.2126 * props.rgb[0] + 0.7152 * props.rgb[1] + 0.0722 * props.rgb[2]);
            cross_zone_anchors.push(CrossZoneAnchorObs {
                center_norm: [ax, ay],
                in_pdaf,
                mean_rgb_srgb: [
                    lin_to_srgb_u8(
                        (f64::from(props.rgb[0]) + self.rng.normal(0.0, rgb_noise_sd))
                            .clamp(0.0, 1.0),
                    ),
                    lin_to_srgb_u8(
                        (f64::from(props.rgb[1]) + self.rng.normal(0.0, rgb_noise_sd))
                            .clamp(0.0, 1.0),
                    ),
                    lin_to_srgb_u8(
                        (f64::from(props.rgb[2]) + self.rng.normal(0.0, rgb_noise_sd))
                            .clamp(0.0, 1.0),
                    ),
                ],
                luma,
                fv_hi: (flicker * (anc_hi_clean + noise_floor)
                    + self.rng.normal(0.0, anc_sd_hi * self.noise_scale))
                .max(1e-3),
                fv_lo: (flicker * (anc_lo_clean + noise_floor)
                    + self.rng.normal(0.0, anc_sd_lo * self.noise_scale))
                .max(1e-3),
                phase,
            });
        }

        // Render causal 32×24 live-view RGB8 thumbnail (with subject, extension, obstacle, occluder)
        // and strictly causal 32×32 ISP AF-ROI RGB8 crop (pure physical OTF + shot/read noise).
        let thumb_rgb8 = self.render_thumbnail(scene, &snap, &cdaf_tpl, rgb_noise_sd);
        let roi_patch32_rgb8 = self.render_roi_crop32(scene, &snap, roi, &cdaf_tpl, rgb_noise_sd);

        // Compute true subject occlusion fraction (strictly for `OracleSideInfo`).
        let occluded_fraction = match snap.occluder_box_norm {
            Some(occ) => {
                let sr = snap.subject_roi_norm;
                let ix = (occ[2].min(sr[2]) - occ[0].max(sr[0])).max(0.0);
                let iy = (occ[3].min(sr[3]) - occ[1].max(sr[1])).max(0.0);
                let sa = ((sr[2] - sr[0]) * (sr[3] - sr[1])).max(1e-6);
                ((ix * iy) / sa).clamp(0.0, 1.0)
            }
            None => 0.0,
        };
        let is_occluded = occluded_fraction >= 0.45
            || (occ_cells > 0 && subj_total_cells == 0 && occluded_fraction >= 0.25);

        let coarse_size_prior_m = if scene.is_unfocusable || is_occluded {
            None
        } else {
            let d_est = (snap.subject_dist_m * (1.0 + self.size_prior_rel_err))
                .clamp(self.profile.lens.min_focus_distance_m() * 1.05, 60.0);
            Some((d_est, (0.25 * d_est).max(0.15)))
        };

        let exposure_us = (t_exp_s * 1e6).round().clamp(10.0, 2_000_000.0) as u32;
        let iso = (s.base_iso * 2.0_f64.powf((8.0 - scene.ev).clamp(0.0, 10.0)))
            .clamp(s.base_iso, s.max_iso)
            .round() as u32;
        let rem_preview = if self.power_mode.enforces_preview_duty_cap() {
            self.energy
                .remaining_preview_motor_ms(self.t_ms, PRE_TRIGGER_MAX_DUTY)
        } else {
            f64::INFINITY
        };

        let obs = CausalFrameObs {
            frame_index: self.frame_index,
            exposure_mid_ms,
            delivery_ms,
            readout_delay_ms,
            frame_rate_hz,
            nominal_loop_hz,
            frame_dt_ms,
            coadded_frames: coadd,
            commanded_pulse: self.actuator.motor_pulse(),
            exposure_commanded_pulse: exp_cmd_pulse,
            motor_dir: self.actuator.dir(),
            phase: req.phase,
            s1_pressed: req.s1_pressed,
            s2_pressed: req.s2_pressed,
            just_finished_closeup_shot: req.just_finished_closeup_shot,
            ms_since_last_shot: req.ms_since_last_shot,
            remaining_preview_motor_ms: rem_preview,
            roi_xyxy_norm: roi,
            granularity: self.granularity,
            ev: scene.ev,
            iso,
            exposure_us,
            aperture_f: ap,
            gyro_rad_s,
            stabilized_gyro_rad_s,
            body_pitch_rad,
            unmasked_phase: unmasked.phase,
            masked_phase: masked.phase,
            unmasked_cdaf: unmasked.cdaf,
            masked_cdaf: masked.cdaf,
            masked_effective_area_frac: masked.effective_area_frac,
            blur_ratio_hi_lo: masked.blur_ratio_hi_lo,
            tiles,
            cross_zone_anchors,
            thumb_w: THUMB_W as u16,
            thumb_h: THUMB_H as u16,
            thumb_rgb8,
            roi_patch_rgb8,
            roi_patch32_rgb8,
            phase_active: phase_meta.active,
            phase_is_cross: phase_meta.is_cross,
            phase_lag_step_px: phase_meta.lag_step_px,
            phase_k_pd_um_per_px: phase_meta.k_pd_um_per_px,
            phase_contrast_gate: phase_meta.contrast_gate,
            phase_noise_scale: phase_meta.noise_scale,
        };
        let side = OracleSideInfo {
            subject_roi_xyxy_norm: snap.subject_roi_norm,
            subject_mask: oracle_mask,
            occluded_fraction,
            is_occluded,
            same_object_anchor_mask,
            reframe_cosine_ratio: snap.reframe_cosine_ratio,
            coarse_size_prior_m,
        };
        self.frame_index = self.frame_index.saturating_add(1);
        (obs, side)
    }

    fn render_thumbnail(
        &mut self,
        scene: &VideoSceneSpec,
        snap: &SceneSnapshot,
        cdaf_tpl: &[LayerCdafTemplate; NUM_LAYERS],
        rgb_noise_sd: f64,
    ) -> Vec<u8> {
        let mut out = vec![0u8; THUMB_W * THUMB_H * 3];
        let subj_mean = scene.subject_patch.mean_rgb();
        let occ_rgb = scene.occluder.map_or([0.08, 0.08, 0.08], |o| o.rgb_linear);
        let obs_rgb = match scene.obstacle {
            ObstacleSpec::None => [0.2, 0.2, 0.2],
            ObstacleSpec::GlassesRim { rgb_linear, .. }
            | ObstacleSpec::PeriodicFence { rgb_linear, .. }
            | ObstacleSpec::FineBranches { rgb_linear, .. }
            | ObstacleSpec::WindowReflection { rgb_linear, .. } => rgb_linear,
        };
        for ty in 0..THUMB_H {
            let ny = (ty as f64 + 0.5) / (THUMB_H as f64);
            for tx in 0..THUMB_W {
                let nx = (tx as f64 + 0.5) / (THUMB_W as f64);
                let layer = scene.layer_at(snap, nx, ny);
                let li = layer_index(layer);
                let base = match layer {
                    SceneLayerKind::Subject | SceneLayerKind::SubjectExtension => subj_mean,
                    SceneLayerKind::Obstacle => obs_rgb,
                    SceneLayerKind::Occluder => occ_rgb,
                    SceneLayerKind::Background => scene.canvas_rgb_at(tx, ty),
                };
                let blur_mix = (1.0 - cdaf_tpl[li].lo_factor).clamp(0.0, 0.45) as f32;
                let bg = scene.canvas_rgb_at(tx, ty);
                let di = (ty * THUMB_W + tx) * 3;
                for ch in 0..3 {
                    let v = f64::from(base[ch] * (1.0 - blur_mix) + bg[ch] * blur_mix);
                    let noisy = if rgb_noise_sd > 0.0 {
                        (v + (self.rng.next_f64() - 0.5) * 3.464 * rgb_noise_sd).clamp(0.0, 1.0)
                    } else {
                        v.clamp(0.0, 1.0)
                    };
                    out[di + ch] = lin_to_srgb_u8(noisy);
                }
            }
        }
        out
    }

    /// Renders a strictly causal `32×32` ISP AF-ROI RGB8 crop using ONLY physical layer optical
    /// properties (`CellProps` + defocus OTF `cdaf_tpl` + EV shot/read noise) — zero semantic
    /// layer branches, so any two layers with matching optical properties and depth produce
    /// byte-for-byte identical output.
    fn render_roi_crop32(
        &mut self,
        scene: &VideoSceneSpec,
        snap: &SceneSnapshot,
        roi: [f64; 4],
        cdaf_tpl: &[LayerCdafTemplate; NUM_LAYERS],
        rgb_noise_sd: f64,
    ) -> Vec<u8> {
        let mut out = vec![0u8; ROI_CROP_SIDE * ROI_CROP_SIDE * 3];
        let rw = roi[2] - roi[0];
        let rh = roi[3] - roi[1];
        let inv_n = 1.0 / (ROI_CROP_SIDE as f64);
        for v in 0..ROI_CROP_SIDE {
            let ny = roi[1] + ((v as f64 + 0.5) * inv_n) * rh;
            let r = (v * ROI_MASK_SIDE) / ROI_CROP_SIDE;
            let sy = if (v & 1) == 1 { 1.0 } else { -1.0 };
            for u in 0..ROI_CROP_SIDE {
                let nx = roi[0] + ((u as f64 + 0.5) * inv_n) * rw;
                let c = (u * ROI_MASK_SIDE) / ROI_CROP_SIDE;
                let sx = if (u & 1) == 1 { 1.0 } else { -1.0 };
                let cell_idx = r * ROI_MASK_SIDE + c;
                let layer = scene.layer_at(snap, nx, ny);
                let li = layer_index(layer);
                let props = sample_cell_props(scene, layer, cell_idx);
                let otf = cdaf_tpl[li];

                let blur_mix = (1.0 - otf.lo_factor).clamp(0.0, 0.55) as f32;
                let mean_l = 0.2126 * props.rgb[0] + 0.7152 * props.rgb[1] + 0.0722 * props.rgb[2];
                // Zero-mean oriented sub-pixel contrast strictly attenuated by physical defocus OTF.
                let hf_amp = (0.11 * props.contrast * otf.hi_factor
                    + 0.05 * props.contrast * otf.lo_factor)
                    .clamp(0.0, 0.34);
                let hv = props.hv_ratio.clamp(0.0, 1.0);
                let orient_mod =
                    std::f64::consts::FRAC_1_SQRT_2 * (sx * hv.sqrt() + sy * (1.0 - hv).sqrt());
                // Physical specular highlight peak when ADC clipping is present on this cell.
                let spec_add = if props.clipped > 0.0 && (v & 1) == 0 && (u & 1) == 1 {
                    (0.45 * props.clipped * otf.lo_factor).clamp(0.0, 0.45)
                } else {
                    0.0
                };
                let delta = hf_amp * orient_mod + spec_add;

                let di = (v * ROI_CROP_SIDE + u) * 3;
                for ch in 0..3 {
                    let base = f64::from(props.rgb[ch] * (1.0 - blur_mix) + mean_l * blur_mix);
                    let px = base + delta;
                    let noisy = if rgb_noise_sd > 0.0 {
                        (px + (self.crop_rng.next_f64() - 0.5) * 3.464 * rgb_noise_sd)
                            .clamp(0.0, 1.0)
                    } else {
                        px.clamp(0.0, 1.0)
                    };
                    out[di + ch] = lin_to_srgb_u8(noisy);
                }
            }
        }
        out
    }
}

#[derive(Debug, Clone, Copy)]
struct CellProps {
    rgb: [f32; 3],
    contrast: f64,
    hv_ratio: f64,
    clipped: f64,
}

#[inline]
const fn layer_index(layer: SceneLayerKind) -> usize {
    match layer {
        SceneLayerKind::Subject => 0,
        SceneLayerKind::SubjectExtension => 1,
        SceneLayerKind::Obstacle => 2,
        SceneLayerKind::Occluder => 3,
        SceneLayerKind::Background => 4,
    }
}

fn sample_cell_props(scene: &VideoSceneSpec, layer: SceneLayerKind, idx: usize) -> CellProps {
    match layer {
        SceneLayerKind::Subject | SceneLayerKind::SubjectExtension => {
            let p = &scene.subject_patch;
            let (contrast, hv_ratio) = match scene.texture_override {
                TextureOverride::Natural => (
                    (f64::from(p.contrast[idx]) * scene.subject_contrast_mult).clamp(0.0, 3.0),
                    f64::from(p.hv_ratio[idx]).clamp(0.0, 1.0),
                ),
                TextureOverride::FlatLowContrast { contrast } => (contrast.max(0.0), 0.5),
                TextureOverride::HorizontalOnly { contrast } => (contrast.max(0.0), 0.0),
                TextureOverride::RepeatingStripes { contrast, .. } => (contrast.max(0.0), 0.96),
            };
            CellProps {
                rgb: p.rgb_linear[idx],
                contrast,
                hv_ratio,
                clipped: f64::from(p.clipped_frac[idx]).clamp(0.0, 1.0),
            }
        }
        SceneLayerKind::Obstacle => match scene.obstacle {
            ObstacleSpec::GlassesRim {
                contrast_mult,
                rgb_linear,
                ..
            }
            | ObstacleSpec::PeriodicFence {
                contrast_mult,
                rgb_linear,
                ..
            }
            | ObstacleSpec::FineBranches {
                contrast_mult,
                rgb_linear,
                ..
            } => CellProps {
                rgb: rgb_linear,
                contrast: (0.75 * contrast_mult).clamp(0.1, 4.0),
                hv_ratio: 0.90,
                clipped: 0.02,
            },
            ObstacleSpec::WindowReflection {
                contrast_mult,
                clipped_frac,
                rgb_linear,
                ..
            } => CellProps {
                rgb: rgb_linear,
                contrast: (0.80 * contrast_mult).clamp(0.1, 4.0),
                hv_ratio: 0.88,
                clipped: clipped_frac.clamp(0.0, 1.0),
            },
            ObstacleSpec::None => CellProps {
                rgb: [0.2, 0.2, 0.2],
                contrast: 0.0,
                hv_ratio: 0.5,
                clipped: 0.0,
            },
        },
        SceneLayerKind::Occluder => {
            let occ = scene.occluder;
            CellProps {
                rgb: occ.map_or([0.08, 0.08, 0.08], |o| o.rgb_linear),
                contrast: occ.map_or(0.9, |o| o.contrast.clamp(0.1, 4.0)),
                hv_ratio: 0.90,
                clipped: 0.0,
            }
        }
        SceneLayerKind::Background => {
            let p = &scene.bg_patch;
            CellProps {
                rgb: p.rgb_linear[idx],
                contrast: (f64::from(p.contrast[idx]) * scene.bg_contrast_mult).clamp(0.0, 4.0),
                hv_ratio: f64::from(p.hv_ratio[idx]).clamp(0.0, 1.0),
                clipped: f64::from(p.clipped_frac[idx]).clamp(0.0, 1.0),
            }
        }
    }
}

fn build_layer_phase_template(
    disp_px: f64,
    max_disp_px: f64,
    lag_step_px: f64,
    texture: TextureOverride,
) -> LayerPhaseTemplate {
    let mut taps = [0.0_f64; CORR_TAPS];
    let abs_d = disp_px.abs();
    if abs_d > 3.2 * max_disp_px || !disp_px.is_finite() {
        // Completely blurred out beyond phase capture range: zero correlation signal
        // and no edge-pinned saturation flag (observable only as a flat noisy curve).
        return LayerPhaseTemplate { taps };
    }
    let (center, saturated, atten) = if abs_d <= max_disp_px - 0.5 * lag_step_px {
        let a = 1.0 / (1.0 + (abs_d / (1.4 * max_disp_px)).powi(2));
        (disp_px, false, a)
    } else {
        let pinned = disp_px.signum() * (max_disp_px - lag_step_px);
        let a = 0.55 / (1.0 + (abs_d / (1.4 * max_disp_px)).powi(2));
        (pinned, true, a)
    };
    let width_px = (1.15 * lag_step_px + 0.09 * abs_d).min(5.0 * lag_step_px);
    let inv_2w2 = 0.5 / (width_px * width_px).max(1e-6);

    let alias = match texture {
        TextureOverride::RepeatingStripes {
            alias_period_px,
            alias_sign,
            secondary_amp_ratio,
            ..
        } if !saturated => {
            let sgn = if alias_sign >= 0.0 { 1.0 } else { -1.0 };
            let limit = max_disp_px - 1.5 * lag_step_px;
            let c1 = center + sgn * alias_period_px;
            let c2 = center - sgn * alias_period_px;
            if c1.abs() <= limit {
                Some((c1, secondary_amp_ratio.clamp(0.2, 1.5)))
            } else if c2.abs() <= limit {
                Some((c2, secondary_amp_ratio.clamp(0.2, 1.5)))
            } else {
                None
            }
        }
        _ => None,
    };

    for (k, slot) in taps.iter_mut().enumerate() {
        let lag = (k as isize - CORR_HALF_TAPS as isize) as f64 * lag_step_px;
        let d0 = lag - center;
        let mut v = atten * (-d0 * d0 * inv_2w2).exp();
        if let Some((ac, ratio)) = alias {
            let d1 = lag - ac;
            v += atten * ratio * (-d1 * d1 * inv_2w2).exp();
        }
        *slot = v;
    }
    LayerPhaseTemplate { taps }
}

fn reduce_tiles(
    tiles: &[TileOpticalRead],
    gran: MaskGranularity,
    mask: &RoiMask,
    meta: PhaseMeta,
) -> MaskedOpticalRead {
    let n_tiles = tiles.len().max(1);
    let mut sum_w = 0.0;
    let mut sum_hi = 0.0;
    let mut sum_lo = 0.0;
    let mut sum_hi_h = 0.0;
    let mut sum_hi_v = 0.0;
    let mut sum_lo_h = 0.0;
    let mut sum_lo_v = 0.0;
    let mut sum_luma = 0.0;
    let mut sum_floor = 0.0;
    let mut sum_clip = 0.0;
    let mut max_luma = 0.0_f64;
    let mut sum_var_hi = 0.0;
    let mut sum_var_lo = 0.0;

    let mut sum_pw = 0.0;
    let mut sum_pd_frac = 0.0;
    let mut sum_p_hv = 0.0;
    let mut sum_p_clip = 0.0;
    let mut sum_p_sat = 0.0;
    let mut sum_p_var = 0.0;
    let mut sum_taps = [0.0_f64; CORR_TAPS];

    // 3×3 subwindow accumulators for `CdafDetail`.
    let mut t3_w = [0.0_f64; 9];
    let mut t3_hi = [0.0_f64; 9];
    let mut t3_lo = [0.0_f64; 9];
    let mut t3_fl = [0.0_f64; 9];
    let mut t3_cl = [0.0_f64; 9];
    let side = gran.side().max(1);

    for t in tiles {
        let w = mask.tile_weight(usize::from(t.row), usize::from(t.col), gran);
        if w <= 1e-6 {
            continue;
        }
        sum_w += w;
        sum_hi += w * t.fv_hi;
        sum_lo += w * t.fv_lo;
        sum_hi_h += w * t.fv_hi_h;
        sum_hi_v += w * t.fv_hi_v;
        sum_lo_h += w * t.fv_lo_h;
        sum_lo_v += w * t.fv_lo_v;
        sum_luma += w * t.luma;
        sum_floor += w * t.noise_floor;
        sum_clip += w * t.clipped_frac;
        if t.luma > max_luma {
            max_luma = t.luma;
        }
        sum_var_hi += w * w * t.noise_var_hi;
        sum_var_lo += w * w * t.noise_var_lo;
        sum_pd_frac += w * t.in_pdaf_fraction;

        let r3 = (usize::from(t.row) * 3 / side).min(2);
        let c3 = (usize::from(t.col) * 3 / side).min(2);
        let i3 = r3 * 3 + c3;
        t3_w[i3] += w;
        t3_hi[i3] += w * t.fv_hi;
        t3_lo[i3] += w * t.fv_lo;
        t3_fl[i3] += w * t.noise_floor;
        t3_cl[i3] += w * t.clipped_frac;

        if meta.active && t.in_pdaf_fraction > 1e-6 {
            let pw = w * t.in_pdaf_fraction;
            sum_pw += pw;
            sum_p_hv += pw * t.hv_ratio;
            sum_p_clip += pw * t.clipped_frac;
            sum_p_sat += pw * t.phase_saturated_frac;
            sum_p_var += pw * pw * t.phase_noise_var;
            for (k, acc) in sum_taps.iter_mut().enumerate() {
                *acc += pw * f64::from(t.phase_taps[k]);
            }
        }
    }

    if sum_w <= 1e-6 {
        let floor = tiles.first().map_or(2.5, |t| t.noise_floor);
        return MaskedOpticalRead {
            phase: PhaseCorrCurve33::empty(),
            cdaf: CdafSample {
                fv_hi: floor,
                fv_lo: floor,
                luma: 0.5,
                noise_floor_est: floor,
                detail: None,
            },
            effective_area_frac: 0.0,
            blur_ratio_hi_lo: 0.0,
        };
    }

    let inv_w = 1.0 / sum_w;
    let fv_hi = sum_hi * inv_w;
    let fv_lo = sum_lo * inv_w;
    let floor = sum_floor * inv_w;
    let sd_hi = (sum_var_hi * inv_w * inv_w).sqrt();
    let sd_lo = (sum_var_lo * inv_w * inv_w).sqrt();
    let mut tile_fv_hi = [floor; 9];
    let mut tile_fv_lo = [floor; 9];
    let mut tile_noise_floor = [floor; 9];
    let mut tile_clipped = [0.0; 9];
    for i in 0..9 {
        if t3_w[i] > 1e-6 {
            let iw = 1.0 / t3_w[i];
            tile_fv_hi[i] = t3_hi[i] * iw;
            tile_fv_lo[i] = t3_lo[i] * iw;
            tile_noise_floor[i] = t3_fl[i] * iw;
            tile_clipped[i] = (t3_cl[i] * iw).clamp(0.0, 1.0);
        }
    }
    let cdaf = CdafSample {
        fv_hi,
        fv_lo,
        luma: (sum_luma * inv_w).max(0.1),
        noise_floor_est: floor,
        detail: Some(CdafDetail {
            fv_hi_h: sum_hi_h * inv_w,
            fv_hi_v: sum_hi_v * inv_w,
            fv_lo_h: sum_lo_h * inv_w,
            fv_lo_v: sum_lo_v * inv_w,
            noise_floor_lo_est: floor,
            noise_sd_hi_est: sd_hi,
            noise_sd_lo_est: sd_lo,
            tile_fv_hi,
            tile_fv_lo,
            tile_noise_floor,
            tile_clipped_frac: tile_clipped,
            luma_p99: max_luma.clamp(0.0, 1.0),
            noise_sigma_est: (sd_hi / (floor + 16.0)).clamp(0.0, 1.0),
            clipped_fraction: (sum_clip * inv_w).clamp(0.0, 1.0),
        }),
    };

    let in_pdaf_fraction = (sum_pd_frac * inv_w).clamp(0.0, 1.0);
    let phase = if meta.active && sum_pw > 1e-6 {
        let inv_pw = 1.0 / sum_pw;
        let mut taps = [0.0_f32; CORR_TAPS];
        for (k, slot) in taps.iter_mut().enumerate() {
            *slot = (sum_taps[k] * inv_pw) as f32;
        }
        let noise_sd = (sum_p_var * inv_pw * inv_pw).sqrt().max(1e-3);
        extract_phase_curve(CurveExtractInput {
            taps,
            noise_sd,
            hv_ratio: (sum_p_hv * inv_pw).clamp(0.0, 1.0),
            clipped_fraction: (sum_p_clip * inv_pw).clamp(0.0, 1.0),
            saturated_frac: (sum_p_sat * inv_pw).clamp(0.0, 1.0),
            in_pdaf_fraction,
            meta,
        })
    } else {
        PhaseCorrCurve33::empty()
    };

    let net_hi = (fv_hi - floor).max(0.0);
    let net_lo = (fv_lo - floor).max(0.0);
    let blur_ratio_hi_lo = if net_lo > 0.25 {
        (net_hi / net_lo).clamp(0.0, 2.0)
    } else {
        0.0
    };

    MaskedOpticalRead {
        phase,
        cdaf,
        effective_area_frac: (sum_w / (n_tiles as f64)).clamp(0.0, 1.0),
        blur_ratio_hi_lo,
    }
}

struct CurveExtractInput {
    taps: [f32; CORR_TAPS],
    noise_sd: f64,
    hv_ratio: f64,
    clipped_fraction: f64,
    saturated_frac: f64,
    in_pdaf_fraction: f64,
    meta: PhaseMeta,
}

fn extract_phase_curve(inp: CurveExtractInput) -> PhaseCorrCurve33 {
    let CurveExtractInput {
        taps,
        noise_sd,
        hv_ratio,
        clipped_fraction,
        saturated_frac,
        in_pdaf_fraction,
        meta,
    } = inp;
    let eff_hv = if meta.is_cross {
        hv_ratio.max(0.85)
    } else {
        hv_ratio
    };
    let mut out = PhaseCorrCurve33 {
        taps,
        lag_step_px: meta.lag_step_px,
        k_pd_um_per_px: meta.k_pd_um_per_px,
        noise_sd,
        peaks: [None; MAX_PHASE_PEAKS],
        pkr: 1.0,
        confidence: 0.0,
        contrast: 0.0,
        hv_ratio: eff_hv,
        clipped_fraction,
        saturated: false,
        in_pdaf_fraction,
    };
    if !meta.active || in_pdaf_fraction <= 1e-4 || eff_hv < 0.05 {
        return out;
    }

    let thresh = if meta.noise_scale <= 1e-6 {
        0.05
    } else {
        (PEAK_DETECT_SIGMA * noise_sd).max(0.05)
    };

    let mut cands: Vec<(usize, f64)> = Vec::new();
    for i in 0..CORR_TAPS {
        let c = f64::from(taps[i]);
        if c < thresh {
            continue;
        }
        let left = if i > 0 {
            f64::from(taps[i - 1])
        } else {
            f64::NEG_INFINITY
        };
        let right = if i + 1 < CORR_TAPS {
            f64::from(taps[i + 1])
        } else {
            f64::NEG_INFINITY
        };
        if c >= left && c >= right && (c > left || c > right) {
            cands.push((i, c));
        }
    }
    cands.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut chosen_idx: [usize; MAX_PHASE_PEAKS] = [0; MAX_PHASE_PEAKS];
    let mut n_chosen = 0usize;
    for (idx, score) in cands {
        if n_chosen >= MAX_PHASE_PEAKS {
            break;
        }
        if chosen_idx[..n_chosen]
            .iter()
            .any(|&prev| prev.abs_diff(idx) < 3)
        {
            continue;
        }
        let (delta, width_taps, peak_score) = if idx > 0 && idx + 1 < CORR_TAPS {
            let l = f64::from(taps[idx - 1]);
            let c = score;
            let r = f64::from(taps[idx + 1]);
            if l > 1e-5 && r > 1e-5 && c > 5.0 * noise_sd.max(1e-3) * meta.noise_scale {
                let ll = l.ln();
                let lc = c.ln();
                let lr = r.ln();
                let denom = ll - 2.0 * lc + lr;
                if denom < -1e-6 {
                    let d = (0.5 * (ll - lr) / denom).clamp(-0.5, 0.5);
                    let w = (-1.0 / denom).sqrt().clamp(0.8, 6.0);
                    let interp = (lc - 0.25 * (ll - lr) * d).exp().clamp(c, c * 1.35);
                    (d, w, interp)
                } else {
                    (0.0, 2.0, c)
                }
            } else {
                let denom = l - 2.0 * c + r;
                if denom < -1e-6 {
                    let d = (0.5 * (l - r) / denom).clamp(-0.5, 0.5);
                    let interp = (c - 0.25 * (l - r) * d).clamp(c, c * 1.25);
                    (d, 1.8, interp)
                } else {
                    (0.0, 1.8, c)
                }
            }
        } else {
            (0.0, 3.0, score)
        };

        let lag_idx = (idx as isize - CORR_HALF_TAPS as isize) as f64 + delta;
        let disparity_px = lag_idx * meta.lag_step_px;
        let width_px = width_taps * meta.lag_step_px;
        // Saturation is detected strictly from observable edge-pinning of the correlation peak.
        let pk_sat = idx <= 1
            || idx + 2 >= CORR_TAPS
            || ((saturated_frac >= 0.5 || width_taps >= 3.0) && (idx <= 2 || idx + 3 >= CORR_TAPS));
        let snr = (peak_score / noise_sd.max(1e-3)).max(0.1);
        let sat_mult = if pk_sat { 4.0 } else { 1.0 };
        let sigma_um = (meta.k_pd_um_per_px * (width_px / snr) * sat_mult)
            .max(if pk_sat { 140.0 } else { 1.0 })
            .min(950.0);

        out.peaks[n_chosen] = Some(PhasePeak {
            defocus_um: disparity_px * meta.k_pd_um_per_px,
            disparity_px,
            score: peak_score,
            width_px,
            sigma_um,
            saturated: pk_sat,
        });
        chosen_idx[n_chosen] = idx;
        n_chosen += 1;
    }
    // Re-sort chosen peaks by sub-tap interpolated height to avoid discrete-lag scalloping.
    out.peaks[..n_chosen].sort_by(|a, b| {
        let sa = a.map_or(f64::NEG_INFINITY, |p| p.score);
        let sb = b.map_or(f64::NEG_INFINITY, |p| p.score);
        sb.total_cmp(&sa)
    });

    if let Some(p0) = out.peaks[0] {
        let snr = (p0.score / noise_sd.max(1e-3)).max(0.0);
        out.pkr = match out.peaks[1] {
            Some(p1) => (p0.score / p1.score.max(1e-6)).clamp(1.0, 8.0),
            None => (1.2 + 2.5 * (snr / (snr + 6.0))).clamp(1.2, 4.0),
        };
        let orient_conf = (eff_hv / 0.45).clamp(0.1, 1.0);
        let raw_conf = (0.18 + 0.80 * (snr / (snr + 5.0)) * orient_conf).clamp(0.05, 0.99);
        out.confidence = if p0.saturated {
            raw_conf.min(0.35)
        } else {
            raw_conf
        };
        out.contrast = (meta.contrast_gate * (snr / 4.5)).clamp(0.1, 240.0);
        out.saturated = out.saturated || p0.saturated;
    }
    out
}

/// Deterministic, transcendental-free zero-mean unit-variance noise sample
/// (6-uniform Irwin-Hall: exact `E = 0`, `Var = 1`, `kurtosis = 2.8`; converges
/// rapidly to `N(0, 1)` when pooled across ISP tiles).
#[inline]
fn fast_unit_normal(rng: &mut SimRng) -> f64 {
    let sum = rng.next_f64()
        + rng.next_f64()
        + rng.next_f64()
        + rng.next_f64()
        + rng.next_f64()
        + rng.next_f64();
    (sum - 3.0) * std::f64::consts::SQRT_2
}

#[inline]
fn lin_to_srgb_u8(lin: f64) -> u8 {
    static LUT: std::sync::OnceLock<[u8; 4097]> = std::sync::OnceLock::new();
    let lut = LUT.get_or_init(|| {
        let mut tbl = [0u8; 4097];
        for (i, slot) in tbl.iter_mut().enumerate() {
            let c = (i as f64) / 4096.0;
            let s = if c <= 0.003_130_8 {
                12.92 * c
            } else {
                1.055 * c.powf(1.0 / 2.4) - 0.055
            };
            *slot = (s * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        tbl
    });
    let idx = (lin.clamp(0.0, 1.0) * 4096.0 + 0.5) as usize;
    lut[idx.min(4096)]
}
