//! Byte-faithful Ricoh GR IV (`KB636`, `v1.21`) multi-rate IMX571 sensor, PDSP PDAF/CDAF,
//! and BU24038GW focus-stepper plant, domain-randomization tolerances, and Cramér-Rao photon +
//! stock-motor `PhysicsOracleEnvelope`.
//!
//! Strictly GR IV (`KB636`) only (`f = 18.3 mm`, `f/2.8..f/16`, `3.76 µm` IMX571, `7.320 µm/p`,
//! soft bounds `[-160, +400] = 560p`, hard bounds `[-176, +416] = 592p`, `2,500 pps` max).
//! Every timing, mode-switch, PDSP class, photon, and motor constant is anchored to the
//! cold-verified GR IV `v1.21` firmware reference model.

use crate::noise::{CalibratedExposure, ReadNoiseMode, SensorNoiseCalibration, ADC_CLIP_THRESHOLD};
use crate::optics2d::{
    split_pupil_k_pd_um_per_px, CachedPatchRenderer, NoiselessFrame, PatchGeometry,
};
use crate::rng::SimRng;
use crate::stats2d::{
    compute_cdaf_2d, correlate_1d_rows, parabola_offset, roi_tile_centers_norm, CorrelationMode,
    PdafZoneInput, ReadoutScratch, PDAF_HALF_PUPIL_THROUGHPUT, TILE_WEIGHTS,
};
use gr_af_core::{
    encode_zaf_strip_u16, gr4_caf_gain_q13, gr4_exposure_time_s, gr4_idle_lv_mode,
    gr4_mode0_pre_s1_move_energy, gr4_motor_drive_ms, gr4_motor_drive_profile,
    gr4_pdaf_flux_e_per_s, gr4_pdaf_photoelectrons, gr4_s2_shutter_open_breakdown, AfFrameObs,
    AfObservation, AfStatus, CdafDetail, CdafSample, Gr4AfCommand, Gr4AfController,
    Gr4ControllerContext, Gr4PdspClass, Gr4S2LatencyBreakdown, Gr4ZafRawStrips, MotorDir,
    PdafCorrCurve, PdafZoneSample, SensorModeRequest, SubjectPrior, ZafCorrProfile49,
    GR4_CAF_SCAN_PPS, GR4_IMX571_READ_NOISE_E, GR4_INF_PULSE, GR4_MIN_COMPUTE_MS,
    GR4_NOMINAL_BACKLASH_PULSES, GR4_PRE_S1_DUTY_WINDOW_MS, GR4_PRE_S1_MAX_DUTY, GR4_SETTLE_MS,
    GR4_SOFT_MAX_PULSE, GR4_SOFT_MIN_PULSE, GR4_UM_PER_PULSE, GR4_ZAF_COMPUTE_MS,
    GR4_ZAF_CORR_TAPS, GR4_ZAF_RAW_MAX_ROWS, GR4_ZAF_RAW_MAX_W, GR4_ZAF_SLEW_PPS, GR4_ZAF_U16_CLIP,
    GR4_ZAF_WAVE_RING_SLOTS, PDAF_CORR_CURVE_BINS,
};
use gr_fw::{CameraModel, CameraSpec};
use serde::{Deserialize, Serialize};

/// GR IV hard mechanical limit bounds (`[-176, +416] = 592p`, `16p` guard past soft limits).
pub const GR4_HARD_MIN_PULSE: i32 = -176;
pub const GR4_HARD_MAX_PULSE: i32 = 416;
/// Critical pixel-level sharpness Circle of Confusion on IMX571 (`3 * 3.76 µm ≈ 11.4 µm`).
pub const GR4_COC_CRIT_UM: f64 = 11.4;
/// Standard APS-C depth-of-field Circle of Confusion (`19.0 µm`).
pub const GR4_COC_DOF_UM: f64 = 19.0;
/// Catastrophic false-lock Circle of Confusion threshold (`30.0 µm`).
pub const GR4_COC_FALSE_LOCK_UM: f64 = 30.0;
/// BU24038GW focus-stepper active phase drive power (`mW`, `1.0 W` typ at `4.5 V` DAC 88;
/// `SetFocusCtrlMode(0)` releases the coil immediately after settle with `0.0 W` hold power).
pub const BU24038GW_DRIVE_MW: f64 = 1_000.0;
/// BU24038GW focus-stepper `5.0 ms` active settle coil power (`mW`, `1.0 W` at `4.5 V` DAC 88).
pub const BU24038GW_SETTLE_MW: f64 = 1_000.0;
/// Maximum stationary pre-S1 freshness horizon (`ms`) for idle `SM=9` `ZafWaveData` ring slots.
const ZAF_PRE_S1_RING_FRESH_MS: f64 = 135.0;
/// Fast-pan angular-rate threshold (`rad/s`) at which `AfPanDetect` flushes `ZafWaveData` stacking.
pub const ZAF_RING_PAN_INVALIDATE_RAD_S: f64 = 0.14;
const MW_MS_TO_MWH: f64 = 1.0 / 3_600_000.0;

/// Headline `67p` (`0.7 m -> ∞`, `f/2.8`) stock GR IV `v1.21` S1->lock reference latencies (ms)
/// for stock GR IV `v1.21` (`EV +12/+6/+2/0/-2`).
pub const GR4_V121_REF_STOCK_67P_MS: [(f64, f64); 5] = [
    (12.0, 139.3),
    (6.0, 149.3),
    (2.0, 209.3),
    (0.0, 251.1),
    (-2.0, 454.4),
];

/// Thin-lens Circle of Confusion diameter (`µm`) for axial image-space defocus `defocus_um`
/// evaluated at capture f-number `shooting_aperture_f` (`f/2.8..f/16`).
#[inline]
pub fn gr4_coc_um(defocus_um: f64, shooting_aperture_f: f64) -> f64 {
    defocus_um.abs() / shooting_aperture_f.clamp(2.8, 16.0)
}

/// Integrated masked-PDAF correlation SNR for an explicit exposure duration `exp_s` (`s`).
#[inline]
pub fn gr4_pdaf_snr_at_exp_s(
    ev: f64,
    af_aperture_f: f64,
    exp_s: f64,
    n_eff: f64,
    contrast: f64,
    sigma_read_e: f64,
) -> f64 {
    let n_pe = gr4_pdaf_flux_e_per_s(ev, af_aperture_f) * exp_s.max(0.0);
    let denom = (n_pe + sigma_read_e * sigma_read_e).max(1e-12).sqrt();
    n_eff.max(0.0).sqrt() * (contrast.max(0.0) * n_pe) / denom
}

/// Plant realism mode: nominal calibrated hardware vs per-trial unit domain randomization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlantRealism {
    /// Zero manufacturing tolerance offset (`gain=1.0`, `backlash=10p`, `read=1.0x`, `cal=0.0p`).
    Nominal,
    /// Per-trial unit tolerances: `±12%` phase sensitivity, `±4p` backlash (`6..=14p`),
    /// `0.8–1.4×` read noise, and `±1.5p` (`±10.98 µm`) PDAF-to-sensor calibration offset.
    DomainRandomized,
}

impl PlantRealism {
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Nominal => "nominal",
            Self::DomainRandomized => "domain_randomized",
        }
    }
}

/// Hidden per-trial GR IV manufacturing/thermal tolerances (never visible to controllers).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Gr4PlantTolerance {
    /// Multiplicative PDAF `sens_a` phase sensitivity factor (`[0.88, 1.12]`).
    pub phase_gain_scale: f64,
    /// Additive directional backlash delta in pulses (`[-4, +4]` around `10p` -> `6..=14p`).
    pub backlash_delta_pulses: i32,
    /// Multiplicative IMX571 input-referred read-noise scale (`[0.80, 1.40]`).
    pub read_noise_scale: f64,
    /// Additive PDAF zero-point calibration offset in pulses (`[-1.5, +1.5]`, `±10.98 µm`).
    pub cal_offset_pulses: f64,
}

impl Default for Gr4PlantTolerance {
    fn default() -> Self {
        Self::nominal()
    }
}

impl Gr4PlantTolerance {
    pub const fn nominal() -> Self {
        Self {
            phase_gain_scale: 1.0,
            backlash_delta_pulses: 0,
            read_noise_scale: 1.0,
            cal_offset_pulses: 0.0,
        }
    }

    /// Deterministically draws per-trial tolerances from an isolated seed (never touches trial RNG).
    pub fn sample(realism: PlantRealism, seed: u64) -> Self {
        match realism {
            PlantRealism::Nominal => Self::nominal(),
            PlantRealism::DomainRandomized => {
                let mut rng = SimRng::from_seed(seed ^ 0x6B62_3633_365F_6472);
                Self {
                    phase_gain_scale: rng.uniform(0.88, 1.12),
                    backlash_delta_pulses: rng.int_inclusive(-4, 4),
                    read_noise_scale: rng.uniform(0.80, 1.40),
                    cal_offset_pulses: rng.uniform(-1.5, 1.5),
                }
            }
        }
    }

    #[inline]
    pub fn true_backlash_pulses(self) -> i32 {
        (i32::from(GR4_NOMINAL_BACKLASH_PULSES) + self.backlash_delta_pulses).clamp(0, 24)
    }

    #[inline]
    pub fn cal_offset_um(self) -> f64 {
        self.cal_offset_pulses * GR4_UM_PER_PULSE
    }
}

/// Summary of a single BU24038GW motor actuation leg.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gr4MoveRecord {
    pub motor_pulses_moved: u32,
    pub optical_pulses_moved: i32,
    pub applied_pps: u16,
    pub drive_ms: f64,
    pub settle_ms: f64,
    pub elapsed_ms: f64,
    pub energy_mwh: f64,
    pub reversed: bool,
}

/// Firmware hard-safety audit counters across one GR IV trial.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Gr4SafetyAudit {
    pub min_motor_pulse: i32,
    pub max_motor_pulse: i32,
    pub min_optical_pulse: i32,
    pub max_optical_pulse: i32,
    pub max_applied_pps: u16,
    pub clamped_pulse_commands: u32,
    pub clamped_rate_commands: u32,
    pub hard_limit_violations: u32,
}

impl Gr4SafetyAudit {
    #[inline]
    pub const fn is_clean(&self) -> bool {
        self.hard_limit_violations == 0
            && self.clamped_pulse_commands == 0
            && self.clamped_rate_commands == 0
            && self.min_motor_pulse >= GR4_SOFT_MIN_PULSE
            && self.max_motor_pulse <= GR4_SOFT_MAX_PULSE
            && self.min_optical_pulse >= GR4_HARD_MIN_PULSE
            && self.max_optical_pulse <= GR4_HARD_MAX_PULSE
            && self.max_applied_pps <= GR4_ZAF_SLEW_PPS
    }
}

/// Discrete-event transition returned by [`Gr4MultiRatePlant::execute`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gr4StepTransition {
    pub finished: Option<AfStatus>,
    pub coadd_frames: u8,
    /// True optical axial slew blur (`µm`) for plant forward-optics rendering only.
    pub in_motion_blur_um: f64,
    /// Open-loop axial slew blur (`µm`) reported in [`AfFrameObs::in_motion_blur_um`]
    /// (computed solely from commanded pulses, speed, and exposure; never leaks true backlash).
    pub obs_in_motion_blur_um: f64,
    pub lens_velocity_pps: f64,
    /// Integration midpoint timestamp (`ms` relative to S1 `t = 0`).
    pub integration_mid_ms: f64,
}

/// Byte-faithful Ricoh GR IV (`KB636`, `v1.21`) multi-rate IMX571 + BU24038GW plant.
#[derive(Debug, Clone)]
pub struct Gr4MultiRatePlant {
    spec: CameraSpec,
    tol: Gr4PlantTolerance,
    l1_unlocked: bool,
    motor_pulse: i32,
    optical_pulse: i32,
    dir: MotorDir,
    /// `true` after a `flyby == true` move that has not yet paid `GR4_SETTLE_MS` (`5.0 ms`).
    unsettled: bool,
    /// Achieved stepping rate (`pps`) of an ongoing continuous `flyby` motion (`0` when stopped).
    cruise_pps: u16,
    /// `true` iff the stepper is inside an active in-motion or high-speed `MoveTo { flyby: true }`
    /// segment, enforcing stop + `5.0 ms` settle + ramp + directional backlash on any reversal.
    flyby_active: bool,
    active_mode: SensorModeRequest,
    idle_lv_mode: SensorModeRequest,
    s1_phase_u_ms: f64,
    at_s1_entry: bool,
    last_frame_had_pdaf: bool,
    pub ev: f64,
    pub af_aperture_f: f64,
    pub shooting_aperture_f: f64,
    /// Elapsed post-S1 wall-clock time (`ms`).
    pub time_ms: f64,
    pub motor_ms: f64,
    pub sensor_ms: f64,
    pub compute_ms: f64,
    pub total_pulses: u32,
    pub pre_s1_pulses: u32,
    pub reversals: u32,
    pub mode_switches: u32,
    pub frames_read: u32,
    pub pdaf_reads: u32,
    pub cdaf_only_reads: u32,
    /// Post-S1 motor energy (`mWh/shot`).
    pub post_s1_mwh: f64,
    /// Extra pre-S1 background tracking motor energy (`mWh/shot`; `0.0` for all non-pre-S1 runs).
    pub extra_pre_s1_mwh: f64,
    /// Active coil energized time (`ms`) spent in opt-in `SetFocusCtrlMode(0)` pre-S1 tracking.
    pub pre_s1_energized_ms: f64,
    /// Pre-S1 rolling duty-cycle accounting window (`ms`) for `pre_s1_duty()`.
    pub pre_s1_window_ms: f64,
    safety: Gr4SafetyAudit,
}

/// Initial state for [`Gr4MultiRatePlant::new_engaged`].
#[derive(Debug, Clone, Copy)]
pub struct Gr4PlantInit {
    pub start_optical_pulse: i32,
    pub start_dir: MotorDir,
    pub ev: f64,
    pub af_aperture_f: f64,
    pub shooting_aperture_f: f64,
    pub s1_phase_u_ms: f64,
    pub tol: Gr4PlantTolerance,
    pub l1_unlocked: bool,
}

/// Per-frame timing & motion metadata wrapped into [`AfFrameObs`] by [`Gr4MultiRatePlant::make_frame_obs`].
#[derive(Debug, Clone, Copy)]
pub struct Gr4FrameStamp {
    pub mode: SensorModeRequest,
    pub is_pre_s1_cached: bool,
    pub frame_age_ms: f64,
    pub in_motion_blur_um: f64,
    pub lens_velocity_pps: f64,
}

impl Gr4MultiRatePlant {
    /// Initializes the GR IV plant with the optical focus group at `init.start_optical_pulse`,
    /// pre-engaged on the `init.start_dir` backlash flank (so continuing `start_dir` loses `0p`
    /// and reversing loses `true_backlash_pulses`), in retail idle LiveView `SM=9`
    /// (`SVR ∈ {0,1,3,7}`) with S1 arrival offset `init.s1_phase_u_ms ∈ [0, T_LV)`.
    pub fn new_engaged(init: Gr4PlantInit) -> Self {
        let spec = CameraModel::Kb636.spec();
        debug_assert_eq!(spec.model, CameraModel::Kb636);
        let b = init.tol.true_backlash_pulses();
        // Play-operator convention matches `LeadscrewPlant`, `plan_canonical_near_via`, and
        // `nominal_opt_pulse`: `motor <= opt <= motor + B` (`Near` flank: `opt == motor`;
        // `Far` flank: `opt == motor + B`).
        let opt = init
            .start_optical_pulse
            .clamp(GR4_SOFT_MIN_PULSE + b, GR4_SOFT_MAX_PULSE);
        let motor = match init.start_dir {
            MotorDir::Near => opt,
            MotorDir::Far => (opt - b).clamp(GR4_SOFT_MIN_PULSE, GR4_SOFT_MAX_PULSE),
        };
        let af_ap = init.af_aperture_f.clamp(spec.optics.max_aperture_f, 16.0);
        let shoot_ap = init
            .shooting_aperture_f
            .clamp(spec.optics.max_aperture_f, 16.0);
        let idle = gr4_idle_lv_mode(init.ev, af_ap);
        let t_lv = idle.period_ms();
        let u = init.s1_phase_u_ms.clamp(0.0, (t_lv - 1e-6).max(0.0));
        let pdaf_on = idle.mode.pdaf_enabled(init.l1_unlocked);
        Self {
            spec,
            tol: init.tol,
            l1_unlocked: init.l1_unlocked,
            motor_pulse: motor,
            optical_pulse: opt,
            dir: init.start_dir,
            unsettled: false,
            cruise_pps: 0,
            flyby_active: false,
            active_mode: idle,
            idle_lv_mode: idle,
            s1_phase_u_ms: u,
            at_s1_entry: true,
            last_frame_had_pdaf: pdaf_on,
            ev: init.ev,
            af_aperture_f: af_ap,
            shooting_aperture_f: shoot_ap,
            time_ms: 0.0,
            motor_ms: 0.0,
            sensor_ms: 0.0,
            compute_ms: 0.0,
            total_pulses: 0,
            pre_s1_pulses: 0,
            reversals: 0,
            mode_switches: 0,
            frames_read: 0,
            pdaf_reads: 0,
            cdaf_only_reads: 0,
            post_s1_mwh: 0.0,
            extra_pre_s1_mwh: 0.0,
            pre_s1_energized_ms: 0.0,
            pre_s1_window_ms: 0.0,
            safety: Gr4SafetyAudit {
                min_motor_pulse: motor,
                max_motor_pulse: motor,
                min_optical_pulse: opt,
                max_optical_pulse: opt,
                max_applied_pps: 0,
                clamped_pulse_commands: 0,
                clamped_rate_commands: 0,
                hard_limit_violations: 0,
            },
        }
    }

    #[inline]
    pub const fn spec(&self) -> &CameraSpec {
        &self.spec
    }

    #[inline]
    pub const fn tolerance(&self) -> Gr4PlantTolerance {
        self.tol
    }

    #[inline]
    pub const fn l1_unlocked(&self) -> bool {
        self.l1_unlocked
    }

    #[inline]
    pub const fn motor_pulse(&self) -> i32 {
        self.motor_pulse
    }

    #[inline]
    pub const fn optical_pulse(&self) -> i32 {
        self.optical_pulse
    }

    #[inline]
    pub const fn dir(&self) -> MotorDir {
        self.dir
    }

    #[inline]
    pub const fn active_mode(&self) -> SensorModeRequest {
        self.active_mode
    }

    #[inline]
    pub const fn idle_lv_mode(&self) -> SensorModeRequest {
        self.idle_lv_mode
    }

    #[inline]
    pub const fn s1_phase_u_ms(&self) -> f64 {
        self.s1_phase_u_ms
    }

    #[inline]
    pub const fn safety(&self) -> Gr4SafetyAudit {
        self.safety
    }

    /// True optical flange extension from infinity focus (`µm`, positive = near/macro).
    #[inline]
    pub fn optical_extension_um(&self) -> f64 {
        f64::from(self.optical_pulse - GR4_INF_PULSE) * GR4_UM_PER_PULSE
    }

    /// Age (`ms`) of the most recent completed pre-S1 LiveView frame at S1 (`t = 0`):
    /// `u + 0.5 * T_exp_ms`.
    #[inline]
    pub fn pre_s1_frame_age_ms(&self) -> f64 {
        let exp_ms = gr4_exposure_time_s(self.ev, self.af_aperture_f, self.idle_lv_mode) * 1e3;
        self.s1_phase_u_ms + 0.5 * exp_ms
    }

    /// Wraps a raw [`AfObservation`] + optional correlation curve into a full [`AfFrameObs`].
    pub fn make_frame_obs(
        &self,
        obs: AfObservation,
        stamp: Gr4FrameStamp,
        corr_curve: Option<PdafCorrCurve>,
    ) -> AfFrameObs {
        let m = stamp.mode.normalized();
        let subject_prior = obs.subject_hint;
        AfFrameObs {
            obs,
            sensor_mode: m.mode,
            svr: m.svr,
            pdaf_enabled: m.mode.pdaf_enabled(self.l1_unlocked),
            is_pre_s1_cached: stamp.is_pre_s1_cached,
            frame_age_ms: stamp.frame_age_ms,
            af_aperture_f: self.af_aperture_f,
            shooting_aperture_f: self.shooting_aperture_f,
            in_motion_blur_um: stamp.in_motion_blur_um,
            lens_velocity_pps: stamp.lens_velocity_pps,
            caf_gain_q13: gr4_caf_gain_q13(self.ev, self.af_aperture_f),
            corr_curve,
            zaf_profile: None,
            zaf_raw: None,
            subject_prior,
        }
    }

    /// Rolling pre-S1 `SetFocusCtrlMode(0)` coil duty fraction (`0.0` for all `0-mWh` runs;
    /// hard-capped at `<= 0.025` = `2.5%`).
    #[inline]
    pub fn pre_s1_duty(&self) -> f64 {
        if self.pre_s1_window_ms > 0.0 {
            self.pre_s1_energized_ms / self.pre_s1_window_ms
        } else {
            0.0
        }
    }

    /// Byte-verified GR IV `v1.21` `AF lock -> S2 shutter exposure start` latency breakdown for
    /// this plant's final `(sensor_mode, svr)` and `shooting_aperture_f`.
    #[inline]
    pub fn s2_shutter_open(
        &self,
        direct_s2_handoff: bool,
        wait_unmasked_ae: bool,
    ) -> Gr4S2LatencyBreakdown {
        gr4_s2_shutter_open_breakdown(
            self.active_mode.mode,
            self.active_mode.svr,
            self.shooting_aperture_f,
            direct_s2_handoff,
            wait_unmasked_ae,
        )
    }

    /// Executes an opt-in pre-S1 background tracking move triggered by the latest completed
    /// pre-S1 LiveView frame at `t = -s1_phase_u_ms` using byte-verified `SetFocusCtrlMode(0)`
    /// `1.0 W` active drive (`0.0 W` hold) and `<= 2.5%` rolling duty enforcement.
    pub fn apply_pre_s1_move(&mut self, target_pulse: i32, max_pps: u16) -> Gr4MoveRecord {
        self.apply_pre_s1_move_at(
            self.s1_phase_u_ms,
            GR4_PRE_S1_DUTY_WINDOW_MS,
            target_pulse,
            max_pps,
        )
    }

    /// Executes an opt-in `SetFocusCtrlMode(0)` + `cmd 0x590a(1)` 1-leg pre-S1 tracking move
    /// initiated at `t = -trigger_before_s1_ms` within a `window_ms` steady framing interval.
    ///
    /// Enforces the hard `<= 2.5%` (`GR4_PRE_S1_MAX_DUTY`) rolling coil duty ceiling (`0` pulses &
    /// `0` mWh if the move would exceed `2.5%`), charges exact `1.0 W` active-only coil energy
    /// (`0.0058 mWh` per `20p @ 2,500 pps`, `0.0 W` post-settle hold), and carries any mechanical
    /// travel + settle spillover past `t = 0` directly into post-S1 `time_ms` / `motor_ms`.
    pub fn apply_pre_s1_move_at(
        &mut self,
        trigger_before_s1_ms: f64,
        window_ms: f64,
        target_pulse: i32,
        max_pps: u16,
    ) -> Gr4MoveRecord {
        let win = window_ms.max(100.0);
        let clamped_target = target_pulse.clamp(GR4_SOFT_MIN_PULSE, GR4_SOFT_MAX_PULSE);
        let applied_pps = max_pps.clamp(1, GR4_ZAF_SLEW_PPS);
        let planned = (clamped_target - self.motor_pulse).unsigned_abs();
        if planned == 0 {
            return self.drive_motor(target_pulse, max_pps, false, true);
        }
        let (t_on_ms, mode0_mwh) = gr4_mode0_pre_s1_move_energy(planned, applied_pps);
        if self.pre_s1_energized_ms + t_on_ms > GR4_PRE_S1_MAX_DUTY * win + 1e-9 {
            return Gr4MoveRecord {
                motor_pulses_moved: 0,
                optical_pulses_moved: 0,
                applied_pps,
                drive_ms: 0.0,
                settle_ms: 0.0,
                elapsed_ms: 0.0,
                energy_mwh: 0.0,
                reversed: false,
            };
        }
        let mut rec = self.drive_motor(target_pulse, max_pps, false, true);
        if rec.motor_pulses_moved > 0 {
            rec.elapsed_ms = t_on_ms;
            rec.energy_mwh = mode0_mwh;
            self.pre_s1_pulses += rec.motor_pulses_moved;
            self.pre_s1_energized_ms += t_on_ms;
            self.pre_s1_window_ms = self.pre_s1_window_ms.max(win);
            self.extra_pre_s1_mwh += mode0_mwh;
            let lead = trigger_before_s1_ms.max(0.0);
            let spillover_ms = (GR4_MIN_COMPUTE_MS + t_on_ms - lead).max(0.0);
            if spillover_ms > 0.0 {
                self.time_ms += spillover_ms;
                self.motor_ms += spillover_ms;
                self.at_s1_entry = false;
            }
        }
        rec
    }

    /// Charges the mandatory `5.0 ms` BU24038GW mechanical settle if a prior `flyby` move has
    /// not yet settled before a stationary wait or terminal `Finish`.
    fn settle_if_unsettled(&mut self) {
        self.cruise_pps = 0;
        self.flyby_active = false;
        if self.unsettled {
            self.unsettled = false;
            self.motor_ms += GR4_SETTLE_MS;
            self.time_ms += GR4_SETTLE_MS;
            self.post_s1_mwh += BU24038GW_SETTLE_MW * GR4_SETTLE_MS * MW_MS_TO_MWH;
        }
    }

    fn drive_motor(
        &mut self,
        target_pulse: i32,
        max_pps: u16,
        flyby: bool,
        is_pre_s1: bool,
    ) -> Gr4MoveRecord {
        let clamped_target = target_pulse.clamp(GR4_SOFT_MIN_PULSE, GR4_SOFT_MAX_PULSE);
        if clamped_target != target_pulse {
            self.safety.clamped_pulse_commands += 1;
        }
        let applied_pps = max_pps.clamp(1, GR4_ZAF_SLEW_PPS);
        if max_pps == 0 || max_pps > GR4_ZAF_SLEW_PPS {
            self.safety.clamped_rate_commands += 1;
        }

        let delta = clamped_target - self.motor_pulse;
        if delta == 0 {
            let settle_ms = if !flyby && self.unsettled && !is_pre_s1 {
                self.unsettled = false;
                self.cruise_pps = 0;
                self.flyby_active = false;
                GR4_SETTLE_MS
            } else {
                0.0
            };
            let energy_mwh = BU24038GW_SETTLE_MW * settle_ms * MW_MS_TO_MWH;
            if !is_pre_s1 {
                self.post_s1_mwh += energy_mwh;
            }
            return Gr4MoveRecord {
                motor_pulses_moved: 0,
                optical_pulses_moved: 0,
                applied_pps,
                drive_ms: 0.0,
                settle_ms,
                elapsed_ms: settle_ms,
                energy_mwh,
                reversed: false,
            };
        }

        let new_dir = if delta > 0 {
            MotorDir::Near
        } else {
            MotorDir::Far
        };
        let reversed = new_dir != self.dir;
        if reversed && !is_pre_s1 {
            self.reversals += 1;
        }

        // Exact Krasnosel'skii-Pokrovskii play operator matching `LeadscrewPlant`,
        // `plan_canonical_near_via`, and `nominal_opt_pulse`: `motor <= opt <= motor + B`
        // (`Near` flank: `opt == motor`; `Far` flank: `opt == motor + B`), with hidden `B = 10 ± 4p`.
        let b = self.tol.true_backlash_pulses();
        let prev_opt = self.optical_pulse;
        self.motor_pulse = clamped_target;
        self.optical_pulse = match new_dir {
            MotorDir::Near => self.optical_pulse.max(self.motor_pulse),
            MotorDir::Far => self.optical_pulse.min(self.motor_pulse + b),
        };
        self.dir = new_dir;

        if self.motor_pulse < GR4_HARD_MIN_PULSE
            || self.motor_pulse > GR4_HARD_MAX_PULSE
            || self.optical_pulse < GR4_HARD_MIN_PULSE
            || self.optical_pulse > GR4_HARD_MAX_PULSE
        {
            self.safety.hard_limit_violations += 1;
        }
        self.safety.min_motor_pulse = self.safety.min_motor_pulse.min(self.motor_pulse);
        self.safety.max_motor_pulse = self.safety.max_motor_pulse.max(self.motor_pulse);
        self.safety.min_optical_pulse = self.safety.min_optical_pulse.min(self.optical_pulse);
        self.safety.max_optical_pulse = self.safety.max_optical_pulse.max(self.optical_pulse);
        self.safety.max_applied_pps = self.safety.max_applied_pps.max(applied_pps);

        let moved = delta.unsigned_abs();
        // Stop-before-retarget on reversal: same-direction fly-by updates continue with zero
        // intermediate settle, whereas ANY direction reversal out of an active fly-by move MUST
        // stop and pay `GR4_SETTLE_MS` (5.0 ms) before paying the new direction's full ramp and
        // directional backlash `B`.
        let pre_reverse_settle_ms = if self.unsettled && reversed && self.flyby_active && !is_pre_s1
        {
            self.unsettled = false;
            self.cruise_pps = 0;
            self.flyby_active = false;
            GR4_SETTLE_MS
        } else {
            0.0
        };
        // Skip the high-speed (> 1,500 pps) trapezoidal ramp only when already ramped to at least
        // `applied_pps` in the same direction; starting from rest, reversing, or stepping after a
        // short pull-in move always pays the full ramp.
        let continuous_same_dir = self.unsettled
            && !reversed
            && self.cruise_pps > GR4_CAF_SCAN_PPS
            && self.cruise_pps >= applied_pps;
        let (drive_ms, achieved_pps) =
            gr4_motor_drive_profile(moved, applied_pps, continuous_same_dir);
        let post_settle_ms = if flyby {
            self.unsettled = true;
            self.cruise_pps = achieved_pps;
            0.0
        } else {
            self.unsettled = false;
            self.cruise_pps = 0;
            self.flyby_active = false;
            GR4_SETTLE_MS
        };
        let settle_ms = pre_reverse_settle_ms + post_settle_ms;
        let elapsed_ms = drive_ms + settle_ms;
        let energy_mwh =
            (BU24038GW_DRIVE_MW * drive_ms + BU24038GW_SETTLE_MW * settle_ms) * MW_MS_TO_MWH;
        if !is_pre_s1 {
            self.total_pulses += moved;
            self.post_s1_mwh += energy_mwh;
        }

        Gr4MoveRecord {
            motor_pulses_moved: moved,
            optical_pulses_moved: self.optical_pulse - prev_opt,
            applied_pps,
            drive_ms,
            settle_ms,
            elapsed_ms,
            energy_mwh,
            reversed,
        }
    }

    fn switch_mode(&mut self, mode_req: Option<SensorModeRequest>) -> f64 {
        let Some(req) = mode_req else {
            return 0.0;
        };
        let next = req.normalized();
        let mask_ms = next.switch_mask_ms_from(self.active_mode);
        if mask_ms > 0.0 {
            self.active_mode = next;
            self.mode_switches += 1;
        }
        mask_ms
    }

    fn charge_zaf_compute(&mut self) {
        if self.last_frame_had_pdaf {
            self.time_ms += GR4_ZAF_COMPUTE_MS;
            self.compute_ms += GR4_ZAF_COMPUTE_MS;
        }
    }

    fn record_read(&mut self, coadd: u8) {
        let k = u32::from(coadd.max(1));
        self.frames_read += k;
        let pdaf_on = self.active_mode.mode.pdaf_enabled(self.l1_unlocked);
        if pdaf_on {
            self.pdaf_reads += k;
        } else {
            self.cdaf_only_reads += k;
        }
        self.last_frame_had_pdaf = pdaf_on;
    }

    /// Executes one multi-rate motor + sensor scheduling command on the GR IV plant.
    pub fn execute(&mut self, cmd: Gr4AfCommand) -> Gr4StepTransition {
        let was_s1 = self.at_s1_entry;
        self.at_s1_entry = false;

        match cmd {
            Gr4AfCommand::Finish(status) => {
                self.charge_zaf_compute();
                self.settle_if_unsettled();
                Gr4StepTransition {
                    finished: Some(status),
                    coadd_frames: 0,
                    in_motion_blur_um: 0.0,
                    obs_in_motion_blur_um: 0.0,
                    lens_velocity_pps: 0.0,
                    integration_mid_ms: self.time_ms,
                }
            }
            Gr4AfCommand::WaitFrames {
                mode_req,
                coadd_frames,
                discard_inflight,
            } => {
                if !was_s1 {
                    self.charge_zaf_compute();
                    self.settle_if_unsettled();
                }
                let k = coadd_frames.clamp(1, 8);
                let switching =
                    mode_req.is_some_and(|m| m.normalized() != self.active_mode.normalized());
                let dt_ms = if was_s1 && !switching {
                    let t_lv = self.active_mode.period_ms();
                    let sync_ms = (t_lv - self.s1_phase_u_ms).max(0.0);
                    if discard_inflight {
                        sync_ms + f64::from(k) * t_lv
                    } else {
                        sync_ms + f64::from(k - 1) * t_lv
                    }
                } else {
                    // At S1, mode switch waits out the active LV VD boundary (`T_LV - u`, mean
                    // `0.5 * T_LV`) before the `1.0 * T_VD(new)` register-masked frame.
                    let sync_ms = if was_s1 {
                        (self.active_mode.period_ms() - self.s1_phase_u_ms).max(0.0)
                    } else {
                        0.0
                    };
                    let mask_ms = self.switch_mode(mode_req);
                    sync_ms + mask_ms + f64::from(k) * self.active_mode.period_ms()
                };
                self.time_ms += dt_ms;
                self.sensor_ms += dt_ms;
                let exp_ms =
                    gr4_exposure_time_s(self.ev, self.af_aperture_f, self.active_mode) * 1e3;
                let mid = self.time_ms - 0.5 * exp_ms * f64::from(k);
                self.record_read(k);
                Gr4StepTransition {
                    finished: None,
                    coadd_frames: k,
                    in_motion_blur_um: 0.0,
                    obs_in_motion_blur_um: 0.0,
                    lens_velocity_pps: 0.0,
                    integration_mid_ms: mid,
                }
            }
            Gr4AfCommand::MoveTo {
                target_pulse,
                max_pps,
                flyby,
                in_motion_read,
                mode_req,
            } => {
                self.charge_zaf_compute();
                let rec = self.drive_motor(target_pulse, max_pps, flyby, false);
                // Record continuous fly-by telemetry when overlapping integration with cruise
                // (`in_motion_read`) or slewing above the `1,500 pps` synchronous CAF scan rate
                // (preserving exact byte-verified stock `v1.21` `flyby: true, max_pps: 1,500`
                // step-read CAF cadence while recording `flyby_reads` on all high-rate/in-motion
                // fly-by commands).
                if flyby
                    && rec.motor_pulses_moved > 0
                    && (in_motion_read || rec.applied_pps > GR4_CAF_SCAN_PPS)
                {
                    self.flyby_active = true;
                }
                let mask_ms = self.switch_mode(mode_req);
                let switch_ready_ms = if was_s1 && mask_ms > 0.0 {
                    // Align S1 mode-switch arming to the next idle LV VD (`T_LV - u`) when moving
                    // a tiny distance; long slews already outlast `(T_LV - u) + mask_ms`.
                    (self.idle_lv_mode.period_ms() - self.s1_phase_u_ms).max(0.0) + mask_ms
                } else {
                    mask_ms
                };
                let t_vd = self.active_mode.period_ms();
                let exp_s = gr4_exposure_time_s(self.ev, self.af_aperture_f, self.active_mode);
                let exp_ms = exp_s * 1e3;
                // 1-VD mode-switch mask (including any initial S1 `T_LV - u` VD sync) overlaps
                // motor slew when issued at slew start; post-mask integration cannot begin before
                // `switch_ready_ms` has elapsed.
                let pre_ms = rec.elapsed_ms.max(switch_ready_ms);
                self.motor_ms += rec.elapsed_ms;

                let signed_v = match self.dir {
                    MotorDir::Near => f64::from(rec.applied_pps),
                    MotorDir::Far => -f64::from(rec.applied_pps),
                };
                let (extra_sensor_ms, true_blur_um, obs_blur_um, vel_pps) = if in_motion_read
                    && flyby
                    && rec.motor_pulses_moved > 0
                    && rec.drive_ms > switch_ready_ms
                {
                    let overlap = (rec.drive_ms - switch_ready_ms).min(t_vd);
                    let tail_ms = (t_vd - overlap).max(0.0);
                    let raw_slew_p = f64::from(rec.applied_pps) * exp_s;
                    let true_slew_p =
                        raw_slew_p.min(f64::from(rec.optical_pulses_moved.unsigned_abs()));
                    // Open-loop blur reported in `AfFrameObs` uses commanded motor pulses only
                    // so hidden per-unit `true_backlash_pulses` is never leaked on reversal.
                    let obs_slew_p = raw_slew_p.min(f64::from(rec.motor_pulses_moved));
                    if tail_ms > 0.0 || pre_ms > rec.elapsed_ms {
                        self.cruise_pps = 0;
                    }
                    (
                        (pre_ms - rec.elapsed_ms) + tail_ms,
                        true_slew_p * GR4_UM_PER_PULSE,
                        obs_slew_p * GR4_UM_PER_PULSE,
                        signed_v,
                    )
                } else {
                    // Stepper paused for a post-step frame readout; any subsequent high-speed
                    // (> 1,500 pps) leg must re-ramp, while `unsettled` stays true if `flyby`.
                    self.cruise_pps = 0;
                    ((pre_ms - rec.elapsed_ms) + t_vd, 0.0, 0.0, 0.0)
                };
                self.time_ms += rec.elapsed_ms + extra_sensor_ms;
                self.sensor_ms += extra_sensor_ms;
                let mid = self.time_ms - 0.5 * exp_ms;
                self.record_read(1);
                Gr4StepTransition {
                    finished: None,
                    coadd_frames: 1,
                    in_motion_blur_um: true_blur_um,
                    obs_in_motion_blur_um: obs_blur_um,
                    lens_velocity_pps: vel_pps,
                    integration_mid_ms: mid,
                }
            }
            Gr4AfCommand::SwitchThenMove {
                mode_req,
                target_pulse,
                max_pps,
                flyby,
            } => {
                // Standalone sequential mode switch (stock Phase 2 CAF handshake), then step + VD.
                self.charge_zaf_compute();
                let mask_ms = self.switch_mode(Some(mode_req));
                if mask_ms > 0.0 {
                    self.cruise_pps = 0;
                }
                let rec = self.drive_motor(target_pulse, max_pps, flyby, false);
                self.cruise_pps = 0;
                let t_vd = self.active_mode.period_ms();
                let exp_ms =
                    gr4_exposure_time_s(self.ev, self.af_aperture_f, self.active_mode) * 1e3;
                self.motor_ms += rec.elapsed_ms;
                self.sensor_ms += mask_ms + t_vd;
                self.time_ms += mask_ms + rec.elapsed_ms + t_vd;
                let mid = self.time_ms - 0.5 * exp_ms;
                self.record_read(1);
                Gr4StepTransition {
                    finished: None,
                    coadd_frames: 1,
                    in_motion_blur_um: 0.0,
                    obs_in_motion_blur_um: 0.0,
                    lens_velocity_pps: 0.0,
                    integration_mid_ms: mid,
                }
            }
            Gr4AfCommand::MoveVia {
                via_pulse,
                target_pulse,
                max_pps,
                mode_req,
            } => {
                self.charge_zaf_compute();
                let r1 = self.drive_motor(via_pulse, max_pps, true, false);
                let r2 = self.drive_motor(target_pulse, max_pps, false, false);
                let tot_motor = r1.elapsed_ms + r2.elapsed_ms;
                let mask_ms = self.switch_mode(mode_req);
                let switch_ready_ms = if was_s1 && mask_ms > 0.0 {
                    (self.idle_lv_mode.period_ms() - self.s1_phase_u_ms).max(0.0) + mask_ms
                } else {
                    mask_ms
                };
                let t_vd = self.active_mode.period_ms();
                let exp_ms =
                    gr4_exposure_time_s(self.ev, self.af_aperture_f, self.active_mode) * 1e3;
                let non_overlap = (switch_ready_ms - tot_motor).max(0.0);
                self.motor_ms += tot_motor;
                self.sensor_ms += non_overlap + t_vd;
                self.time_ms += tot_motor + non_overlap + t_vd;
                let mid = self.time_ms - 0.5 * exp_ms;
                self.record_read(1);
                Gr4StepTransition {
                    finished: None,
                    coadd_frames: 1,
                    in_motion_blur_um: 0.0,
                    obs_in_motion_blur_um: 0.0,
                    lens_velocity_pps: 0.0,
                    integration_mid_ms: mid,
                }
            }
            Gr4AfCommand::MoveAndFinish {
                via_pulse,
                target_pulse,
                max_pps,
                confirm_frame,
                status,
            } => {
                self.charge_zaf_compute();
                let mut tot_motor = 0.0;
                if let Some(vp) = via_pulse {
                    let r1 = self.drive_motor(vp, max_pps, true, false);
                    tot_motor += r1.elapsed_ms;
                }
                let r2 = self.drive_motor(target_pulse, max_pps, false, false);
                tot_motor += r2.elapsed_ms;
                self.motor_ms += tot_motor;
                self.time_ms += tot_motor;
                self.settle_if_unsettled();
                if confirm_frame {
                    let t_vd = self.active_mode.period_ms();
                    self.sensor_ms += t_vd;
                    self.time_ms += t_vd;
                    self.record_read(1);
                }
                Gr4StepTransition {
                    finished: Some(status),
                    coadd_frames: u8::from(confirm_frame),
                    in_motion_blur_um: 0.0,
                    obs_in_motion_blur_um: 0.0,
                    lens_velocity_pps: 0.0,
                    integration_mid_ms: self.time_ms,
                }
            }
        }
    }
}

// =============================================================================
// Multi-rate 2D real RGB-D forward-optics readout (strict T_exp <= T_vd)
// =============================================================================

/// Paired `(nominal, true)` exposures for a GR IV [`SensorModeRequest`], enforcing
/// `T_exp <= T_VD(mode)` and applying hidden per-trial `read_noise_scale` only to `true`.
pub fn gr4_mode_exposures(
    cal: &SensorNoiseCalibration,
    spec: &CameraSpec,
    ev: f64,
    af_aperture_f: f64,
    noise_mode: ReadNoiseMode,
    mode: SensorModeRequest,
    tol: Gr4PlantTolerance,
) -> (CalibratedExposure, CalibratedExposure) {
    let max_exp_s = mode.period_ms() * 1e-3;
    let nominal = cal.exposure_for_max_exp_s(spec, ev, af_aperture_f, noise_mode, max_exp_s);
    let truth = nominal.with_read_noise_scale(tol.read_noise_scale);
    (nominal, truth)
}

/// Renders a noiseless 2D patch frame at infinity-relative `rel_pulse_from_inf`
/// (`plant.optical_pulse() - GR4_INF_PULSE`, spanning `[-30, +530]` inside soft limits and
/// `[-46, +546]` inside hard limits; zero-copy `Arc` when stationary, 3-tap axial boxcar average
/// across `in_motion_blur_um` during in-motion fly-by reads).
pub fn render_gr4_frame_2d(
    renderer: &CachedPatchRenderer,
    rel_pulse_from_inf: i32,
    in_motion_blur_um: f64,
) -> std::sync::Arc<NoiselessFrame> {
    if in_motion_blur_um <= 3.0 {
        return renderer.frame_at_pulse(rel_pulse_from_inf);
    }
    let min_rel = GR4_HARD_MIN_PULSE - GR4_INF_PULSE;
    let max_rel = GR4_HARD_MAX_PULSE - GR4_INF_PULSE;
    let dp = ((0.35 * in_motion_blur_um) / GR4_UM_PER_PULSE)
        .round()
        .max(1.0) as i32;
    let f0 = renderer.frame_at_pulse((rel_pulse_from_inf - dp).clamp(min_rel, max_rel));
    let f1 = renderer.frame_at_pulse(rel_pulse_from_inf.clamp(min_rel, max_rel));
    let f2 = renderer.frame_at_pulse((rel_pulse_from_inf + dp).clamp(min_rel, max_rel));
    let mut full = vec![0.0f32; f1.full.len()];
    for i in 0..f1.full.len() {
        full[i] = (f0.full[i] + f1.full[i] + f2.full[i]) * (1.0 / 3.0);
    }
    let (pdaf_left, pdaf_right) = match (
        (&f0.pdaf_left, &f0.pdaf_right),
        (&f1.pdaf_left, &f1.pdaf_right),
        (&f2.pdaf_left, &f2.pdaf_right),
    ) {
        ((Some(l0), Some(r0)), (Some(l1), Some(r1)), (Some(l2), Some(r2))) => {
            let mut l = vec![0.0f32; l1.len()];
            let mut r = vec![0.0f32; r1.len()];
            for i in 0..l1.len() {
                l[i] = (l0[i] + l1[i] + l2[i]) * (1.0 / 3.0);
                r[i] = (r0[i] + r1[i] + r2[i]) * (1.0 / 3.0);
            }
            (Some(l), Some(r))
        }
        _ => (None, None),
    };
    std::sync::Arc::new(NoiselessFrame {
        full,
        pdaf_left,
        pdaf_right,
    })
}

/// Renders forward-optics 1D split-pupil L/R PDAF strips for `plant`'s physical unit baseline
/// tolerance (`None` when nominal `phase_gain_scale == 1.0`, reusing the cached frame, or when the
/// ROI lies outside the sensor's PDAF coverage rectangle). Never exposes `tolerance()` to callers.
pub fn render_gr4_pdaf_strips_2d(
    renderer: &CachedPatchRenderer,
    rel_pulse_from_inf: i32,
    in_motion_blur_um: f64,
    plant: &Gr4MultiRatePlant,
) -> Option<(Vec<f32>, Vec<f32>)> {
    let gain = plant.tolerance().phase_gain_scale;
    if (gain - 1.0).abs() <= 1e-9 {
        return None;
    }
    let min_rel = GR4_HARD_MIN_PULSE - GR4_INF_PULSE;
    let max_rel = GR4_HARD_MAX_PULSE - GR4_INF_PULSE;
    let mid = rel_pulse_from_inf.clamp(min_rel, max_rel);
    if in_motion_blur_um <= 3.0 {
        return renderer.pdaf_strips_at_pulse_with_gain(mid, gain);
    }
    let dp = ((0.35 * in_motion_blur_um) / GR4_UM_PER_PULSE)
        .round()
        .max(1.0) as i32;
    let (l0, r0) =
        renderer.pdaf_strips_at_pulse_with_gain((mid - dp).clamp(min_rel, max_rel), gain)?;
    let (l1, r1) = renderer.pdaf_strips_at_pulse_with_gain(mid, gain)?;
    let (l2, r2) =
        renderer.pdaf_strips_at_pulse_with_gain((mid + dp).clamp(min_rel, max_rel), gain)?;
    let mut l = vec![0.0f32; l1.len()];
    let mut r = vec![0.0f32; r1.len()];
    for i in 0..l1.len() {
        l[i] = (l0[i] + l1[i] + l2[i]) * (1.0 / 3.0);
        r[i] = (r0[i] + r1[i] + r2[i]) * (1.0 / 3.0);
    }
    Some((l, r))
}

/// Residual LiveView lateral angular shake after GR IV 5-axis SR (`~3.6` stops of the rated
/// `6`-stop IBIS active during AF LV): zero on tripod, sub-pixel at `0.006 rad/s`, and multi-pixel
/// smear across `K` stacked frames under coherent sub-threshold camera drift (`0.08..0.12 rad/s`).
const GR4_LV_SR_RESIDUAL_GAIN: f64 = 0.08;

/// Piecewise-linear horizontal resample `dst[x] = src[clamp(x + delta_px, 0, w - 1)]` per row.
fn shift_rows_1d_clamped(src: &[f32], dst: &mut [f32], w: usize, delta_px: f64) {
    debug_assert_eq!(src.len(), dst.len());
    if w == 0 || delta_px.abs() <= 1e-6 {
        dst.copy_from_slice(src);
        return;
    }
    let max_x = (w - 1) as f64;
    for (s_row, d_row) in src.chunks_exact(w).zip(dst.chunks_exact_mut(w)) {
        for (x, out) in d_row.iter_mut().enumerate() {
            let u = ((x as f64) + delta_px).clamp(0.0, max_x);
            let i0 = (u.floor() as usize).min(w - 1);
            let i1 = (i0 + 1).min(w - 1);
            let frac = (u - (i0 as f64)) as f32;
            *out = s_row[i0] + frac * (s_row[i1] - s_row[i0]);
        }
    }
}

/// Per-frame GR IV 2D RGB-D readout configuration.
#[derive(Debug, Clone, Copy)]
pub struct Gr4Readout2dParams<'a> {
    pub geom: &'a PatchGeometry,
    pub nominal_exposure: &'a CalibratedExposure,
    pub true_exposure: &'a CalibratedExposure,
    pub roi_bbox_norm: [f64; 4],
    pub mode: SensorModeRequest,
    pub timestamp_ms: f64,
    pub coadded_frames: u8,
    pub corr_mode: CorrelationMode,
    pub gyro_rad_s: [f64; 2],
    pub is_pre_s1_cached: bool,
    pub frame_age_ms: f64,
    pub in_motion_blur_um: f64,
    pub lens_velocity_pps: f64,
    /// Transient pre-S1 camera-pan aiming parallax defocus bias (`µm`; `0.0` when stationary).
    pub pan_parallax_bias_um: f64,
    pub subject_hint: Option<SubjectPrior>,
    /// Optional forward-optics DR L/R strips from [`render_gr4_pdaf_strips_2d`] (`None` -> `frame`).
    pub raw_pdaf_lr: Option<(&'a [f32], &'a [f32])>,
}

#[derive(Debug, Clone)]
struct ZafWaveRawU16Slot {
    meta: ZafWaveSlotMeta,
    left_u16: Vec<u16>,
    right_u16: Vec<u16>,
}

#[derive(Debug, Clone, Copy)]
struct RawStripGeom {
    strip_w: usize,
    roi_w: usize,
    half_lag_pad: usize,
    max_lag: u8,
    rpt_full: usize,
    rpt_active: usize,
    in_box_mask: u16,
    k_pd_um_per_px: f64,
    eff_age_ref_ms: f64,
    min_age_ms: f64,
}

/// Shared hardware-faithful 8-slot raw `u16` `ZafWaveData` circular ring (`H1` `0x536402fc`)
/// storing strictly quantized `u16` sensor strips (`0` ground-truth or `Gr4PlantTolerance` fields),
/// enforcing `motor_dir`/`commanded_pulse`/mode/aperture/`±5%` exposure/`AfPanDetect` flushes,
/// real inter-frame horizontal gyro displacement across stacked slots, `sum(coadd) <= 8`, and
/// observable `encode_zaf_strip_u16(0.98) = 48,497` per-pixel saturation flags.
#[derive(Debug, Clone, Default)]
struct ZafWaveRawU16Ring {
    enabled: bool,
    slots: Vec<ZafWaveRawU16Slot>,
    cam_dx_px: f64,
}

impl ZafWaveRawU16Ring {
    fn clear(&mut self) {
        self.slots.clear();
        self.cam_dx_px = 0.0;
    }

    /// Prepares the ring for `meta` and returns the cumulative horizontal camera-motion shift
    /// (`px`) relative to the first retained stationary slot (`0.0` after any flush or on tripod).
    fn prepare_and_cam_dx(
        &mut self,
        meta: &ZafWaveSlotMeta,
        n_samp: usize,
        allow_stack: bool,
        gyro_x_rad_s: f64,
        f_over_pitch_px: f64,
    ) -> f64 {
        if !allow_stack || n_samp == 0 {
            self.clear();
            return 0.0;
        }
        self.slots
            .retain(|s| s.left_u16.len() == n_samp && s.meta.compatible_with(meta));
        let Some(prev) = self.slots.last() else {
            self.cam_dx_px = 0.0;
            return 0.0;
        };
        let dt_s = ((meta.t_mid_ms - prev.meta.t_mid_ms).max(0.0) * 1e-3).min(0.25);
        self.cam_dx_px = (self.cam_dx_px
            + gyro_x_rad_s * dt_s * f_over_pitch_px * GR4_LV_SR_RESIDUAL_GAIN)
            .clamp(-48.0, 48.0);
        self.cam_dx_px
    }

    /// Pushes one literal quantized `u16` L/R slot (`coadd == 1`) without building the coadd yet.
    fn push_one_u16_slot(
        &mut self,
        meta: ZafWaveSlotMeta,
        left_u16: Vec<u16>,
        right_u16: Vec<u16>,
        allow_stack: bool,
    ) {
        if left_u16.is_empty() || left_u16.len() != right_u16.len() {
            self.clear();
            return;
        }
        if !allow_stack {
            self.slots.clear();
            self.cam_dx_px = 0.0;
            self.slots.push(ZafWaveRawU16Slot {
                meta,
                left_u16,
                right_u16,
            });
            return;
        }
        let n = left_u16.len();
        self.slots
            .retain(|s| s.left_u16.len() == n && s.meta.compatible_with(&meta));
        if self.slots.len() >= GR4_ZAF_WAVE_RING_SLOTS {
            self.slots.remove(0);
        }
        self.slots.push(ZafWaveRawU16Slot {
            meta,
            left_u16,
            right_u16,
        });
    }

    /// Sums the most recent `min(stack_cap, valid_slots)` slots (`sum(coadd) <= 8`) into a
    /// strictly observable [`Gr4ZafRawStrips`] with `GR4_ZAF_U16_CLIP = 48,497` saturation masks.
    fn coadd_recent(
        &self,
        stack_cap: u8,
        allow_stack: bool,
        g: RawStripGeom,
    ) -> Box<Gr4ZafRawStrips> {
        let mut out = Box::new(Gr4ZafRawStrips::EMPTY);
        let sw = g.strip_w.min(GR4_ZAF_RAW_MAX_W);
        let rpt_f = g.rpt_full.min(3);
        let rpt_a = g.rpt_active.min(rpt_f);
        let n_rows = (3 * rpt_f).min(GR4_ZAF_RAW_MAX_ROWS);
        out.k_pd_q6 = (g.k_pd_um_per_px * 64.0).round().clamp(64.0, 65_000.0) as u16;
        out.clip_u16 = GR4_ZAF_U16_CLIP;
        out.in_box_mask = g.in_box_mask & 0x01ff;
        out.strip_w = sw as u8;
        out.roi_w = g.roi_w.min(sw) as u8;
        out.half_lag_pad = g.half_lag_pad.min(sw / 2) as u8;
        out.max_lag = g.max_lag.min(24);
        out.rpt_full = rpt_f as u8;
        out.rpt_active = rpt_a as u8;
        if self.slots.is_empty() || sw == 0 || rpt_a == 0 {
            return out;
        }
        let valid = self.slots.len().min(GR4_ZAF_WAVE_RING_SLOTS);
        let cap = if allow_stack {
            (stack_cap.clamp(1, GR4_ZAF_WAVE_RING_SLOTS as u8)) as usize
        } else {
            1
        };
        let max_slots = cap.min(valid).max(1);
        let mut start = self.slots.len();
        let mut total_k = 0usize;
        while start > self.slots.len() - max_slots {
            let nk = usize::from(self.slots[start - 1].meta.coadd.max(1));
            if start < self.slots.len() && total_k + nk > GR4_ZAF_WAVE_RING_SLOTS {
                break;
            }
            start -= 1;
            total_k += nk;
        }
        let used = &self.slots[start..];
        let mut sum_t = 0.0_f64;
        let mut sum_k = 0u32;
        for sl in used {
            let ck = u32::from(sl.meta.coadd.max(1));
            sum_k += ck;
            sum_t += f64::from(ck) * sl.meta.t_mid_ms;
            for r in 0..n_rows {
                let off = r * g.strip_w;
                let dst_off = r * sw;
                if off + sw > sl.left_u16.len() {
                    break;
                }
                let ls = &sl.left_u16[off..off + sw];
                let rs = &sl.right_u16[off..off + sw];
                let ld = &mut out.left_sum[dst_off..dst_off + sw];
                let rd = &mut out.right_sum[dst_off..dst_off + sw];
                let lc = &mut out.left_clip[r];
                let rc = &mut out.right_clip[r];
                for x in 0..sw {
                    let lv = ls[x];
                    let rv = rs[x];
                    ld[x] += ck * u32::from(lv);
                    rd[x] += ck * u32::from(rv);
                    if lv >= GR4_ZAF_U16_CLIP {
                        lc[x >> 5] |= 1u32 << (x & 31);
                    }
                    if rv >= GR4_ZAF_U16_CLIP {
                        rc[x >> 5] |= 1u32 << (x & 31);
                    }
                }
            }
        }
        let mut clip_cnt = 0u32;
        let mut tot_cnt = 0u32;
        for ty in 0..3usize {
            for tx in 0..3usize {
                if (out.in_box_mask & (1u16 << (ty * 3 + tx))) == 0 {
                    continue;
                }
                let x0 = (g.half_lag_pad + (tx * g.roi_w) / 3).min(sw);
                let x1 = (g.half_lag_pad + ((tx + 1) * g.roi_w) / 3).min(sw);
                for ri in 0..rpt_a {
                    let r = ty * rpt_f + ri;
                    for x in x0..x1 {
                        let bit = 1u32 << (x & 31);
                        clip_cnt += u32::from((out.left_clip[r][x >> 5] & bit) != 0);
                        clip_cnt += u32::from((out.right_clip[r][x >> 5] & bit) != 0);
                        tot_cnt += 2;
                    }
                }
            }
        }
        let mean_t = sum_t / f64::from(sum_k.max(1));
        let eff_age_ms = (g.eff_age_ref_ms - mean_t).max(g.min_age_ms).max(0.0);
        out.effective_age_q2 = (eff_age_ms * 4.0).round().clamp(0.0, 65_000.0) as u16;
        out.stack_n = sum_k.clamp(1, GR4_ZAF_WAVE_RING_SLOTS as u32) as u8;
        out.stacked_slots = used.len().clamp(1, GR4_ZAF_WAVE_RING_SLOTS) as u8;
        out.valid_ring_slots = if allow_stack { valid as u8 } else { 1 };
        out.sat_q8 = if tot_cnt > 0 {
            ((clip_cnt * 256 + (tot_cnt >> 1)) / tot_cnt).min(255) as u8
        } else {
            0
        };
        out
    }
}

/// Hardware-faithful 8-slot `ZafWaveData` raw L/R strip circular ring buffer for 2D RGB-D split-pupil
/// readout, enforcing stationary lens pose, sensor mode, aperture, `±5%` exposure key, and
/// `AfPanDetect` gyro gating, and storing strictly noisy sensor waveforms (zero ground-truth fields).
#[derive(Debug, Clone, Default)]
pub struct ZafWave2dRing {
    slots: Vec<ZafWave2dSlot>,
    coadd_left: Vec<f32>,
    coadd_right: Vec<f32>,
    raw_u16: ZafWaveRawU16Ring,
}

#[derive(Debug, Clone)]
struct ZafWaveSlotMeta {
    commanded_pulse: i32,
    motor_dir: MotorDir,
    mode: SensorModeRequest,
    av_x10: u16,
    exposure_us: u32,
    coadd: u8,
    t_mid_ms: f64,
}

impl ZafWaveSlotMeta {
    fn compatible_with(&self, newer: &Self) -> bool {
        if self.commanded_pulse != newer.commanded_pulse
            || self.motor_dir != newer.motor_dir
            || self.mode != newer.mode
            || self.av_x10 != newer.av_x10
        {
            return false;
        }
        let ref_exp = f64::from(newer.exposure_us.max(1));
        let diff = (f64::from(self.exposure_us) - ref_exp).abs();
        if diff > 0.05 * ref_exp {
            return false;
        }
        let dt = newer.t_mid_ms - self.t_mid_ms;
        (-1e-3..=1_100.0).contains(&dt)
    }
}

#[derive(Debug, Clone)]
struct ZafWave2dSlot {
    meta: ZafWaveSlotMeta,
    left: Vec<f32>,
    right: Vec<f32>,
}

impl ZafWave2dRing {
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an 8-slot 2D `ZafWaveData` ring with optional raw `u16` strip export (`+F7`).
    pub fn with_raw_strips(enabled: bool) -> Self {
        let mut s = Self::default();
        s.raw_u16.enabled = enabled;
        s
    }

    #[inline]
    pub const fn raw_strips_enabled(&self) -> bool {
        self.raw_u16.enabled
    }

    pub fn clear(&mut self) {
        self.slots.clear();
        self.raw_u16.clear();
    }

    fn push_and_coadd(
        &mut self,
        meta: ZafWaveSlotMeta,
        left: &[f32],
        right: &[f32],
        allow_stack: bool,
        stack_cap: u8,
    ) -> (u8, u8, u8, f64) {
        if !allow_stack || left.is_empty() || left.len() != right.len() {
            self.slots.clear();
            self.coadd_left.clear();
            self.coadd_left.extend_from_slice(left);
            self.coadd_right.clear();
            self.coadd_right.extend_from_slice(right);
            return (1, 1, meta.coadd.max(1), meta.t_mid_ms);
        }
        self.slots
            .retain(|s| s.left.len() == left.len() && s.meta.compatible_with(&meta));
        if self.slots.len() >= GR4_ZAF_WAVE_RING_SLOTS {
            self.slots.remove(0);
        }
        self.slots.push(ZafWave2dSlot {
            meta,
            left: left.to_vec(),
            right: right.to_vec(),
        });
        let valid = self.slots.len().min(GR4_ZAF_WAVE_RING_SLOTS);
        let cap = (stack_cap.clamp(1, GR4_ZAF_WAVE_RING_SLOTS as u8)) as usize;
        // Non-stalling `lr = min(target, valid_count)` with `<= 8` raw-frame physical ring cap.
        let max_slots = cap.min(valid).max(1);
        let mut start = self.slots.len();
        let mut budget = 0usize;
        while start > self.slots.len() - max_slots {
            let next_k = usize::from(self.slots[start - 1].meta.coadd.max(1));
            if start < self.slots.len() && budget + next_k > GR4_ZAF_WAVE_RING_SLOTS {
                break;
            }
            start -= 1;
            budget += next_k;
        }
        let len = left.len();
        self.coadd_left.assign_len_zero(len);
        self.coadd_right.assign_len_zero(len);
        let mut total_k = 0u32;
        let mut sum_t = 0.0_f64;
        for sl in &self.slots[start..] {
            let w = f32::from(sl.meta.coadd.max(1));
            total_k += u32::from(sl.meta.coadd.max(1));
            sum_t += f64::from(sl.meta.coadd.max(1)) * sl.meta.t_mid_ms;
            for i in 0..len {
                self.coadd_left[i] += w * sl.left[i];
                self.coadd_right[i] += w * sl.right[i];
            }
        }
        let used = self.slots.len() - start;
        let inv = 1.0 / (total_k.max(1) as f32);
        for i in 0..len {
            self.coadd_left[i] *= inv;
            self.coadd_right[i] *= inv;
        }
        let mean_t = sum_t / f64::from(total_k.max(1));
        (valid as u8, used as u8, total_k.clamp(1, 64) as u8, mean_t)
    }
}

trait VecZeroExt {
    fn assign_len_zero(&mut self, len: usize);
}

impl VecZeroExt for Vec<f32> {
    #[inline]
    fn assign_len_zero(&mut self, len: usize) {
        self.clear();
        self.resize(len, 0.0);
    }
}

/// Estimates observable off-peak correlation noise sigma (robust MAD * 1.4826 excluding `±3` taps
/// around the primary peak) and sub-tap parabolic peak `(defocus_um, at_edge, sec_ratio)` strictly
/// from the 49-tap profile (zero hidden `read_noise_scale` or ground-truth dependence).
fn summarize_49tap_profile(
    taps: &[f32; GR4_ZAF_CORR_TAPS],
    valid_mask: u64,
    lag_step_um: f32,
) -> (f32, bool, f32, f32) {
    let mut best_i = 24usize;
    let mut best_v = f32::NEG_INFINITY;
    let mut min_v = f32::INFINITY;
    let mut first_valid = GR4_ZAF_CORR_TAPS;
    let mut last_valid = 0usize;
    for (i, &v) in taps.iter().enumerate() {
        if ((valid_mask >> i) & 1) != 0 {
            first_valid = first_valid.min(i);
            last_valid = last_valid.max(i);
            if v > best_v {
                best_v = v;
                best_i = i;
            }
            if v < min_v {
                min_v = v;
            }
        }
    }
    if !best_v.is_finite() || first_valid >= last_valid {
        return (0.0, true, 1.0, 0.5);
    }
    let at_edge = best_i <= first_valid || best_i >= last_valid;
    let sub = if !at_edge {
        let l = f64::from(taps[best_i - 1]);
        let c = f64::from(taps[best_i]);
        let r = f64::from(taps[best_i + 1]);
        if l - 2.0 * c + r < -1e-6 {
            parabola_offset(l, c, r) as f32
        } else {
            0.0
        }
    } else {
        0.0
    };
    let center = (GR4_ZAF_CORR_TAPS / 2) as f32;
    let defocus_um = ((best_i as f32) - center + sub) * lag_step_um;

    // Prominent secondary local maximum separated by `>= 2` taps with a real intervening dip.
    let span = (best_v - min_v).max(1e-6);
    let dip_min = (0.04 * span).max(0.02);
    let mut sec_v = min_v;
    let mut sec_i = best_i;
    for i in (first_valid + 1)..last_valid {
        let m3 = (valid_mask >> (i - 1)) & 0x7;
        if m3 == 0x7
            && i.abs_diff(best_i) >= 2
            && taps[i] >= taps[i - 1]
            && taps[i] >= taps[i + 1]
            && (taps[i] > taps[i - 1] || taps[i] > taps[i + 1])
        {
            let (lo, hi) = (i.min(best_i), i.max(best_i));
            let mut valley = f32::INFINITY;
            for &tv in &taps[lo..=hi] {
                valley = valley.min(tv);
            }
            if taps[i] - valley >= dip_min && taps[i] > sec_v {
                sec_v = taps[i];
                sec_i = i;
            }
        }
    }
    let sec_ratio = if best_v > 0.05 && sec_i != best_i {
        (sec_v.max(0.0) / best_v).clamp(0.0, 1.0)
    } else if best_v <= 0.05 {
        1.0
    } else {
        0.0
    };

    // Robust off-peak MAD sigma over valid taps outside `±3` of `best_i`.
    let mut off = [0.0f32; GR4_ZAF_CORR_TAPS];
    let mut noff = 0usize;
    for (i, &v) in taps.iter().enumerate() {
        if ((valid_mask >> i) & 1) != 0 && i.abs_diff(best_i) > 3 {
            off[noff] = v;
            noff += 1;
        }
    }
    let tap_sd = if noff >= 5 {
        off[..noff].sort_by(f32::total_cmp);
        let med = off[noff / 2];
        for slot in &mut off[..noff] {
            *slot = (*slot - med).abs();
        }
        off[..noff].sort_by(f32::total_cmp);
        (1.4826 * off[noff / 2]).clamp(0.025, 0.80)
    } else {
        0.25
    };
    (defocus_um, at_edge, sec_ratio, tap_sd)
}

/// Returns how many recent pre-S1 idle `SM=9` `ZafWaveData` ring slots (`1..=4`) completed within
/// the stationary `ZAF_PRE_S1_RING_FRESH_MS` horizon before S1 (`1` when panning or `stack_cap <= 1`).
#[inline]
pub fn gr4_pre_s1_stationary_ring_slots(
    idle_mode: SensorModeRequest,
    s1_phase_u_ms: f64,
    pre_s1_gyro_omega_rad_s: f64,
    stack_cap: u8,
) -> u8 {
    let cap = stack_cap.clamp(1, GR4_ZAF_WAVE_RING_SLOTS as u8);
    if cap <= 1 || pre_s1_gyro_omega_rad_s > ZAF_RING_PAN_INVALIDATE_RAD_S {
        return 1;
    }
    let t_lv = idle_mode.period_ms().max(1.0);
    let extra = ((ZAF_PRE_S1_RING_FRESH_MS - s1_phase_u_ms).max(0.0) / t_lv).floor() as u8;
    (1u8.saturating_add(extra)).min(cap).min(4)
}

/// Variant of [`gr4_pre_s1_stationary_ring_slots`] allowing up to all 8 stationary `ZafWaveData`
/// ring slots within `ZAF_PRE_S1_RING_FRESH_MS` when raw-strip pyramid (`+F7`) is active (keeps
/// `F1..=F6` bit-identical at `<= 4` pre-S1 slots).
#[inline]
pub fn gr4_pre_s1_raw_ring_slots(
    idle_mode: SensorModeRequest,
    s1_phase_u_ms: f64,
    pre_s1_gyro_omega_rad_s: f64,
    stack_cap: u8,
    raw_strips: bool,
) -> u8 {
    if !raw_strips {
        return gr4_pre_s1_stationary_ring_slots(
            idle_mode,
            s1_phase_u_ms,
            pre_s1_gyro_omega_rad_s,
            stack_cap,
        );
    }
    let cap = stack_cap.clamp(1, GR4_ZAF_WAVE_RING_SLOTS as u8);
    if cap <= 1 || pre_s1_gyro_omega_rad_s > ZAF_RING_PAN_INVALIDATE_RAD_S {
        return 1;
    }
    let t_lv = idle_mode.period_ms().max(1.0);
    let extra = ((ZAF_PRE_S1_RING_FRESH_MS - s1_phase_u_ms).max(0.0) / t_lv).floor() as u8;
    (1u8.saturating_add(extra)).min(cap)
}

/// Draws calibrated IMX571 shot + read noise over a rendered 2D [`NoiselessFrame`] and builds a
/// strictly camera-observable [`AfFrameObs`] (including the 15-bin [`PdafCorrCurve`], full 49-tap
/// [`ZafCorrProfile49`], H/V 3×3 CDAF, PDSP grid class density, and hidden unit tolerances).
pub fn sample_gr4_frame_2d(
    frame: &NoiselessFrame,
    plant: &Gr4MultiRatePlant,
    params: &Gr4Readout2dParams<'_>,
    scratch: &mut ReadoutScratch,
    rng: &mut SimRng,
) -> AfFrameObs {
    sample_gr4_frame_2d_with_ring(frame, plant, params, scratch, None, 1, rng)
}

/// Variant of [`sample_gr4_frame_2d`] backed by an 8-slot [`ZafWave2dRing`] implementing byte-true
/// non-stalling `lr = min(stack_cap, valid_ring_slots)` raw L/R strip coadding (`1..=8` frames).
pub fn sample_gr4_frame_2d_with_ring(
    frame: &NoiselessFrame,
    plant: &Gr4MultiRatePlant,
    params: &Gr4Readout2dParams<'_>,
    scratch: &mut ReadoutScratch,
    zaf_ring: Option<&mut ZafWave2dRing>,
    stack_cap: u8,
    rng: &mut SimRng,
) -> AfFrameObs {
    let k = params.coadded_frames.clamp(1, 8);
    let tol = plant.tolerance();
    let spec = plant.spec();
    let mode = params.mode.normalized();
    let pdaf_on = mode.mode.pdaf_enabled(plant.l1_unlocked());

    scratch.noisy_full.resize(frame.full.len(), 0.0);
    params
        .true_exposure
        .sample_noisy_into(&frame.full, &mut scratch.noisy_full, 1.0, k, rng);
    let (cdaf, tile_hv) =
        compute_cdaf_2d(&scratch.noisy_full, params.geom, params.nominal_exposure, k);

    let centers = roi_tile_centers_norm(params.roi_bbox_norm);
    let has_strips = pdaf_on && frame.pdaf_left.is_some() && frame.pdaf_right.is_some();
    if let (true, Some(pl), Some(pr)) = (pdaf_on, &frame.pdaf_left, &frame.pdaf_right) {
        scratch.noisy_left.resize(pl.len(), 0.0);
        scratch.noisy_right.resize(pr.len(), 0.0);
        params.true_exposure.sample_noisy_into(
            pl,
            &mut scratch.noisy_left,
            PDAF_HALF_PUPIL_THROUGHPUT,
            k,
            rng,
        );
        params.true_exposure.sample_noisy_into(
            pr,
            &mut scratch.noisy_right,
            PDAF_HALF_PUPIL_THROUGHPUT,
            k,
            rng,
        );
    }

    let g = params.geom;
    let pw = g.pdaf_w();
    let half_lag = g.pdaf_half_lag();
    let rpt_full = g.pdaf_rows_per_tile.max(1);
    let rpt_active = match mode.mode.timing().pdsp_class {
        Gr4PdspClass::Off => 0,
        Gr4PdspClass::Class2Grid16x12 => ((rpt_full * 12).div_ceil(14)).clamp(1, rpt_full),
        Gr4PdspClass::Class3Grid16x14 => rpt_full,
    };
    let k_pd = split_pupil_k_pd_um_per_px(&spec.optics, params.nominal_exposure.aperture_f);

    let mut pdaf_zones = Vec::with_capacity(9);
    let mut corr_curve = None;
    let mut zaf_profile = None;
    let mut zaf_raw = None;
    let gyro_mag = params.gyro_rad_s.iter().map(|w| w * w).sum::<f64>().sqrt();
    let allow_ring_stack =
        params.in_motion_blur_um <= 0.0 && gyro_mag <= ZAF_RING_PAN_INVALIDATE_RAD_S;
    let av_x10 = (params.nominal_exposure.aperture_f * 10.0)
        .round()
        .clamp(10.0, 320.0) as u16;
    let slot_meta = ZafWaveSlotMeta {
        commanded_pulse: plant.motor_pulse(),
        motor_dir: plant.dir(),
        mode,
        av_x10,
        exposure_us: params.nominal_exposure.exposure_us,
        coadd: k,
        t_mid_ms: params.timestamp_ms - params.frame_age_ms,
    };
    let mut in_box_mask = 0u16;
    for (ti, &[nx, ny]) in centers.iter().enumerate() {
        if spec.pdaf.contains_normalized(nx, ny) {
            in_box_mask |= 1u16 << ti;
        }
    }
    let mut ring_status: (u8, u8, u8, f64) = (1, 1, k, slot_meta.t_mid_ms);
    let mut zaf_ring = zaf_ring;
    if has_strips {
        if let Some(ring) = zaf_ring.as_deref_mut() {
            if ring.raw_u16.enabled && rpt_active > 0 && in_box_mask != 0 && pw <= GR4_ZAF_RAW_MAX_W
            {
                let (base_l, base_r) = match (
                    params.raw_pdaf_lr,
                    frame.pdaf_left.as_deref(),
                    frame.pdaf_right.as_deref(),
                ) {
                    (Some((rl, rr)), _, _) if rl.len() == rr.len() => (rl, rr),
                    (_, Some(fl), Some(fr)) => (fl, fr),
                    _ => (&[][..], &[][..]),
                };
                let n_samp = base_l.len();
                let shift_px = (tol.cal_offset_um() + params.pan_parallax_bias_um) / k_pd.max(1e-6);
                let f_over_pitch =
                    (spec.optics.focal_length_mm * 1e3) / spec.optics.pixel_pitch_um.max(0.5);
                let exact_reuse = k == 1
                    && params.raw_pdaf_lr.is_none()
                    && shift_px.abs() <= 1e-6
                    && params.gyro_rad_s[0].abs() <= 1e-9
                    && ring.raw_u16.cam_dx_px.abs() <= 1e-6;
                if exact_reuse {
                    let _ = ring.raw_u16.prepare_and_cam_dx(
                        &slot_meta,
                        n_samp,
                        allow_ring_stack,
                        0.0,
                        f_over_pitch,
                    );
                    let lu: Vec<u16> = scratch
                        .noisy_left
                        .iter()
                        .map(|&v| encode_zaf_strip_u16(v))
                        .collect();
                    let ru: Vec<u16> = scratch
                        .noisy_right
                        .iter()
                        .map(|&v| encode_zaf_strip_u16(v))
                        .collect();
                    ring.raw_u16
                        .push_one_u16_slot(slot_meta.clone(), lu, ru, allow_ring_stack);
                } else if n_samp > 0 {
                    // Isolated deterministic sub-stream so `cdaf` / baseline RNG stays untouched.
                    let mut raw_rng = SimRng::from_seed(
                        rng.next_u64()
                            ^ 0x5A41_4652_4157_3136
                            ^ (slot_meta.commanded_pulse as i64 as u64).rotate_left(17),
                    );
                    let mut sh_l = vec![0.0f32; n_samp];
                    let mut sh_r = vec![0.0f32; n_samp];
                    let mut nl = vec![0.0f32; n_samp];
                    let mut nr = vec![0.0f32; n_samp];
                    let dt_sub = mode.period_ms();
                    for sub in 0..k {
                        let back = f64::from(k - 1 - sub) - 0.5 * f64::from(k - 1);
                        let sub_meta = ZafWaveSlotMeta {
                            coadd: 1,
                            t_mid_ms: slot_meta.t_mid_ms - back * dt_sub,
                            ..slot_meta.clone()
                        };
                        let cam_dx = ring.raw_u16.prepare_and_cam_dx(
                            &sub_meta,
                            n_samp,
                            allow_ring_stack,
                            params.gyro_rad_s[0],
                            f_over_pitch,
                        );
                        shift_rows_1d_clamped(base_l, &mut sh_l, pw, cam_dx + 0.5 * shift_px);
                        shift_rows_1d_clamped(base_r, &mut sh_r, pw, cam_dx - 0.5 * shift_px);
                        params.true_exposure.sample_noisy_into(
                            &sh_l,
                            &mut nl,
                            PDAF_HALF_PUPIL_THROUGHPUT,
                            1,
                            &mut raw_rng,
                        );
                        params.true_exposure.sample_noisy_into(
                            &sh_r,
                            &mut nr,
                            PDAF_HALF_PUPIL_THROUGHPUT,
                            1,
                            &mut raw_rng,
                        );
                        let lu: Vec<u16> = nl.iter().map(|&v| encode_zaf_strip_u16(v)).collect();
                        let ru: Vec<u16> = nr.iter().map(|&v| encode_zaf_strip_u16(v)).collect();
                        ring.raw_u16
                            .push_one_u16_slot(sub_meta, lu, ru, allow_ring_stack);
                    }
                }
                let eff_ref = if params.is_pre_s1_cached {
                    0.0
                } else {
                    params.timestamp_ms
                };
                // Full 49-tap `±24 px` correlation fits strictly in-bounds whenever `pw >= 48`
                // (`valid_lo = ml + 12`, `valid_hi = pw - mr - 12`, e.g. `116 px -> 92 px` span).
                let raw_max_lag = if pw >= 48 {
                    24u8
                } else {
                    (g.pdaf_max_lag.min(24)) as u8
                };
                zaf_raw = Some(ring.raw_u16.coadd_recent(
                    stack_cap,
                    allow_ring_stack,
                    RawStripGeom {
                        strip_w: pw,
                        roi_w: g.roi_w,
                        half_lag_pad: half_lag,
                        max_lag: raw_max_lag,
                        rpt_full,
                        rpt_active,
                        in_box_mask,
                        k_pd_um_per_px: k_pd,
                        eff_age_ref_ms: eff_ref,
                        min_age_ms: params.frame_age_ms,
                    },
                ));
            }
            ring_status = ring.push_and_coadd(
                slot_meta,
                &scratch.noisy_left,
                &scratch.noisy_right,
                allow_ring_stack,
                stack_cap,
            );
        }
    } else if let Some(ring) = zaf_ring.as_deref_mut() {
        ring.clear();
    }

    if pdaf_on {
        let (left_buf, right_buf, k_eff) = match (has_strips, zaf_ring.as_deref()) {
            (true, Some(ring)) => (
                ring.coadd_left.as_slice(),
                ring.coadd_right.as_slice(),
                ring_status.2,
            ),
            _ => (
                scratch.noisy_left.as_slice(),
                scratch.noisy_right.as_slice(),
                k,
            ),
        };
        let mut l_ptrs: Vec<&[f32]> = Vec::with_capacity(rpt_active);
        let mut r_ptrs: Vec<&[f32]> = Vec::with_capacity(rpt_active);
        let n_lags = 2 * g.pdaf_max_lag + 1;
        let mut agg_zncc = vec![0.0f64; n_lags];
        let mut agg_w = 0.0f64;
        let mut agg_sec = 0.0f64;
        let mut sum_mean_l = 0.0f64;
        let mut sum_mean_r = 0.0f64;
        let mut cnt_sat = 0usize;
        let mut cnt_all = 0usize;
        let mut pooled_l: Vec<&[f32]> = Vec::with_capacity(3 * rpt_active);
        let mut pooled_r: Vec<&[f32]> = Vec::with_capacity(3 * rpt_active);
        let mut pooled_rows_added = [false; 3];
        let mut pooled_x_min = usize::MAX;
        let mut pooled_x_max = 0usize;

        for (ty, row_added) in pooled_rows_added.iter_mut().enumerate() {
            for tx in 0..3 {
                let ti = ty * 3 + tx;
                let [nx, ny] = centers[ti];
                let roi_weight = TILE_WEIGHTS[ti];
                let in_box = spec.pdaf.contains_normalized(nx, ny);
                if !in_box || !has_strips || rpt_active == 0 {
                    pdaf_zones.push(PdafZoneSample {
                        zone_id: ti as u8,
                        in_pdaf_region: false,
                        phase_defocus_um: 0.0,
                        confidence: 0.0,
                        contrast_l: 0.0,
                        contrast_r: 0.0,
                        sigma_um: 999.0,
                        pkr: 0.0,
                        hv_ratio: tile_hv[ti],
                        clipped_fraction: 0.0,
                        roi_weight,
                    });
                    continue;
                }

                let x0 = half_lag + (tx * g.roi_w) / 3;
                let x1 = half_lag + ((tx + 1) * g.roi_w) / 3;
                pooled_x_min = pooled_x_min.min(x0);
                pooled_x_max = pooled_x_max.max(x1);
                l_ptrs.clear();
                r_ptrs.clear();
                let mut sum_u = 0.0f64;
                let mut cnt_u = 0usize;
                let mut cnt_tot = 0usize;
                for ri in 0..rpt_active {
                    let row_idx = ty * rpt_full + ri;
                    let lr = &left_buf[row_idx * pw..(row_idx + 1) * pw];
                    let rr = &right_buf[row_idx * pw..(row_idx + 1) * pw];
                    for x in x0..x1 {
                        let lv = lr[x];
                        let rv = rr[x];
                        sum_mean_l += f64::from(lv.max(0.0));
                        sum_mean_r += f64::from(rv.max(0.0));
                        cnt_all += 2;
                        if lv >= ADC_CLIP_THRESHOLD {
                            cnt_sat += 1;
                        } else {
                            sum_u += f64::from(lv);
                            cnt_u += 1;
                        }
                        if rv >= ADC_CLIP_THRESHOLD {
                            cnt_sat += 1;
                        } else {
                            sum_u += f64::from(rv);
                            cnt_u += 1;
                        }
                        cnt_tot += 2;
                    }
                    l_ptrs.push(lr);
                    r_ptrs.push(rr);
                }
                if !*row_added && cnt_tot > 0 {
                    let clip_band = 1.0 - (cnt_u as f64) / (cnt_tot as f64);
                    if clip_band < 0.35 {
                        *row_added = true;
                        for ri in 0..rpt_active {
                            let row_idx = ty * rpt_full + ri;
                            pooled_l.push(&left_buf[row_idx * pw..(row_idx + 1) * pw]);
                            pooled_r.push(&right_buf[row_idx * pw..(row_idx + 1) * pw]);
                        }
                    }
                }
                let mu_pd = if cnt_u > 0 {
                    (sum_u / (cnt_u as f64)).max(0.0)
                } else {
                    1.0
                };
                let unclip_frac = (cnt_u as f64) / (cnt_tot.max(1) as f64);
                let var_pd = (unclip_frac * params.nominal_exposure.pixel_var_norm(mu_pd, k_eff))
                    .max(params.nominal_exposure.read_var_norm / f64::from(k_eff) * 0.25);

                let res = correlate_1d_rows(&PdafZoneInput {
                    left_rows: &l_ptrs,
                    right_rows: &r_ptrs,
                    x_start: x0,
                    x_end: x1,
                    max_lag: g.pdaf_max_lag,
                    pixel_var_est: var_pd,
                    k_pd_um_per_px: k_pd,
                    mode: params.corr_mode,
                });
                let tile_clip = cdaf.detail.map_or(res.clipped_fraction, |d| {
                    d.tile_clipped_frac[ti].max(res.clipped_fraction)
                });

                // Apply hidden unit PDAF sensitivity + zero-point tolerance & pre-S1 pan parallax.
                let meas_defocus_um = (res.disparity_px * k_pd) * tol.phase_gain_scale
                    + tol.cal_offset_um()
                    + params.pan_parallax_bias_um;

                if tile_clip < 0.35 && res.zncc_curve.len() == n_lags {
                    let tw = roi_weight * (0.25 + tile_hv[ti]);
                    for (acc, &zc) in agg_zncc.iter_mut().zip(res.zncc_curve.iter()) {
                        *acc += tw * zc;
                    }
                    let sec = if res.best_zncc > 0.05 {
                        (res.second_zncc.max(0.0) / res.best_zncc).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    agg_sec += tw * sec;
                    agg_w += tw;
                }

                pdaf_zones.push(PdafZoneSample {
                    zone_id: ti as u8,
                    in_pdaf_region: true,
                    phase_defocus_um: meas_defocus_um,
                    confidence: res.confidence,
                    contrast_l: res.contrast_l,
                    contrast_r: res.contrast_r,
                    sigma_um: (res.sigma_disp_px * k_pd).min(999.0),
                    pkr: res.pkr,
                    hv_ratio: tile_hv[ti],
                    clipped_fraction: tile_clip,
                    roi_weight,
                });
            }
        }

        if agg_w > 1e-6 && n_lags >= 3 {
            let inv_w = 1.0 / agg_w;
            for v in &mut agg_zncc {
                *v *= inv_w;
            }
            // Linearly resample the tolerance/pan-warped curve
            //   `d_app(l_true) = l_true * k_pd * gain + cal_offset_um + pan_bias_um`
            // onto the exact nominal integer `m * k_pd` grid (`m ∈ [-max_lag, +max_lag]`) so every
            // bin carries the true slope/offset warp while `center_lag_um = m_center * k_pd` never
            // leaks fractional `cal_offset_um` or `phase_gain_scale`.
            let gain = tol.phase_gain_scale.max(0.25);
            let shift_px = (tol.cal_offset_um() + params.pan_parallax_bias_um) / k_pd;
            let max_lag_isize = g.pdaf_max_lag as isize;
            let mut resampled = vec![f64::NAN; n_lags];
            let mut best_i = g.pdaf_max_lag;
            let mut best_v = f64::NEG_INFINITY;
            for (mi, slot) in resampled.iter_mut().enumerate() {
                let m_nom = (mi as isize - max_lag_isize) as f64;
                let src_idx = (m_nom - shift_px) / gain + (g.pdaf_max_lag as f64);
                if src_idx >= 0.0 && src_idx <= (n_lags - 1) as f64 {
                    let i0 = (src_idx.floor() as usize).min(n_lags - 1);
                    let i1 = (i0 + 1).min(n_lags - 1);
                    let frac = src_idx - (i0 as f64);
                    let val = agg_zncc[i0] * (1.0 - frac) + agg_zncc[i1] * frac;
                    *slot = val;
                    if val > best_v {
                        best_v = val;
                        best_i = mi;
                    }
                }
            }
            if best_v.is_finite() {
                let half = PDAF_CORR_CURVE_BINS / 2;
                let center_i = if n_lags >= PDAF_CORR_CURVE_BINS {
                    best_i.clamp(half, n_lags - 1 - half)
                } else {
                    g.pdaf_max_lag
                };
                let mut bins = [-1.0f32; PDAF_CORR_CURVE_BINS];
                let mut valid = 0u8;
                for (bi, slot) in bins.iter_mut().enumerate() {
                    let idx = center_i as isize + bi as isize - half as isize;
                    if idx >= 0 && (idx as usize) < n_lags {
                        let v = resampled[idx as usize];
                        if v.is_finite() {
                            *slot = v.clamp(-1.0, 1.0) as f32;
                            valid += 1;
                        }
                    }
                }
                // Recompute `valid` edge-falloff cleanly and keep `center_lag_um` strictly on the
                // nominal integer `m * k_pd` grid.
                let center_lag_px = (center_i as isize - max_lag_isize) as f64;
                let center_lag_um = center_lag_px * k_pd;
                corr_curve = Some(PdafCorrCurve {
                    center_lag_um: center_lag_um as f32,
                    lag_step_um: k_pd as f32,
                    zncc_bins: bins,
                    secondary_peak_ratio: (agg_sec * inv_w).clamp(0.0, 1.0) as f32,
                    valid_bins: valid,
                });
            }

            // Build full fixed-grid 49-tap `ZafCorrProfile49` from pooled raw-strip coadded L/R
            // waveforms (zero hidden `tol` or ground-truth leak: fixed nominal `m * k_pd` grid and
            // fixed geometry `valid_mask`).
            let (raw_curve, pooled_sigma_base, pooled_ac_snr) = if !pooled_l.is_empty()
                && pooled_x_max > pooled_x_min
            {
                let mu_all = ((sum_mean_l + sum_mean_r) / (cnt_all.max(1) as f64)).max(0.0);
                let unclip_all = 1.0 - (cnt_sat as f64) / (cnt_all.max(1) as f64);
                let var_all = (unclip_all * params.nominal_exposure.pixel_var_norm(mu_all, k_eff))
                    .max(params.nominal_exposure.read_var_norm / f64::from(k_eff) * 0.25);
                let pooled = correlate_1d_rows(&PdafZoneInput {
                    left_rows: &pooled_l,
                    right_rows: &pooled_r,
                    x_start: pooled_x_min,
                    x_end: pooled_x_max,
                    max_lag: g.pdaf_max_lag,
                    pixel_var_est: var_all,
                    k_pd_um_per_px: k_pd,
                    mode: params.corr_mode,
                });
                if pooled.zncc_curve.len() == n_lags {
                    // Normalize integrated AC SNR by sqrt(n_tiles) to match per-tile contrast units
                    // while remaining strictly 0.0 on nominal pure Gaussian noise for any K=1..=8.
                    let c_pool = pooled.contrast_l.min(pooled.contrast_r)
                        / (pooled_l.len().max(1) as f64 / (g.pdaf_rows_per_tile.max(1) as f64))
                            .sqrt()
                            .max(1.0);
                    (
                        pooled.zncc_curve,
                        (pooled.sigma_disp_px * k_pd).clamp(1.0, 999.0),
                        c_pool as f32,
                    )
                } else {
                    (agg_zncc.clone(), 999.0, 0.0)
                }
            } else {
                (agg_zncc.clone(), 999.0, 0.0)
            };
            let prof_half = (GR4_ZAF_CORR_TAPS / 2) as isize;
            let reach = (g.pdaf_max_lag as isize).min(prof_half);
            let mut taps = [0.0f32; GR4_ZAF_CORR_TAPS];
            let mut valid_mask = 0u64;
            for m in -reach..=reach {
                let j = (prof_half + m) as usize;
                let src = ((m as f64 - shift_px) / gain + (g.pdaf_max_lag as f64))
                    .clamp(0.0, (n_lags - 1) as f64);
                let i0 = (src.floor() as usize).min(n_lags - 1);
                let i1 = (i0 + 1).min(n_lags - 1);
                let frac = src - (i0 as f64);
                let val = raw_curve[i0] * (1.0 - frac) + raw_curve[i1] * frac;
                taps[j] = val.clamp(-1.0, 1.0) as f32;
                valid_mask |= 1u64 << j;
            }
            let (p_defocus, _p_edge, p_sec, p_tap_sd) =
                summarize_49tap_profile(&taps, valid_mask, k_pd as f32);
            let lr_asym = if cnt_all > 0 {
                ((sum_mean_l - sum_mean_r).abs() / (sum_mean_l + sum_mean_r + 1e-6)).clamp(0.0, 1.0)
                    as f32
            } else {
                0.0
            };
            let sat_frac = if cnt_all > 0 {
                ((cnt_sat as f64) / (cnt_all as f64)).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
            let mut tile_defocus_um = [0.0f32; 9];
            let mut tile_contrast = [0.0f32; 9];
            let mut tile_pkr = [0.0f32; 9];
            let mut sum_tc = 0.0f64;
            let mut sum_tw = 0.0f64;
            for (ti, z) in pdaf_zones.iter().take(9).enumerate() {
                if z.in_pdaf_region {
                    tile_defocus_um[ti] = z.phase_defocus_um as f32;
                    let zc = 0.5 * (z.contrast_l + z.contrast_r);
                    tile_contrast[ti] = zc as f32;
                    tile_pkr[ti] = z.pkr as f32;
                    sum_tc += z.roi_weight * zc;
                    sum_tw += z.roi_weight;
                }
            }
            let pooled_contrast = if pooled_ac_snr > 0.0 {
                pooled_ac_snr
            } else if sum_tw > 1e-6 {
                (sum_tc / sum_tw) as f32
            } else {
                0.0
            };
            let eff_ref = if params.is_pre_s1_cached {
                0.0
            } else {
                params.timestamp_ms
            };
            let eff_age = (eff_ref - ring_status.3).max(params.frame_age_ms) as f32;
            zaf_profile = Some(ZafCorrProfile49 {
                lag_step_um: k_pd as f32,
                taps,
                valid_mask,
                tap_noise_sigma: p_tap_sd,
                valid_ring_slots: ring_status.0,
                stacked_slots: ring_status.1,
                effective_age_ms: eff_age,
                pooled_defocus_um: p_defocus,
                pooled_sigma_um: pooled_sigma_base as f32,
                pooled_contrast,
                secondary_peak_ratio: p_sec,
                lr_asymmetry: lr_asym,
                sat_fraction: sat_frac,
                tile_defocus_um,
                tile_contrast,
                tile_pkr,
            });
        }
    } else {
        for (ti, &hv) in tile_hv.iter().enumerate() {
            pdaf_zones.push(PdafZoneSample {
                zone_id: ti as u8,
                in_pdaf_region: false,
                phase_defocus_um: 0.0,
                confidence: 0.0,
                contrast_l: 0.0,
                contrast_r: 0.0,
                sigma_um: 999.0,
                pkr: 0.0,
                hv_ratio: hv,
                clipped_fraction: 0.0,
                roi_weight: TILE_WEIGHTS[ti],
            });
        }
    }

    let [bx0, by0, bx1, by1] = params.roi_bbox_norm;
    let obs = AfObservation {
        timestamp_ms: params.timestamp_ms,
        commanded_pulse: plant.motor_pulse(),
        motor_dir: plant.dir(),
        roi_norm: [0.5 * (bx0 + bx1), 0.5 * (by0 + by1)],
        pdaf_zones,
        cdaf,
        ev: params.nominal_exposure.ev,
        iso: params.nominal_exposure.iso,
        exposure_us: params.nominal_exposure.exposure_us,
        frame_dt_ms: mode.period_ms(),
        coadded_frames: k,
        gyro_rad_s: params.gyro_rad_s,
        aperture_f: params.nominal_exposure.aperture_f,
        subject_hint: params.subject_hint,
    };
    let mut out = plant.make_frame_obs(
        obs,
        Gr4FrameStamp {
            mode,
            is_pre_s1_cached: params.is_pre_s1_cached,
            frame_age_ms: params.frame_age_ms,
            in_motion_blur_um: params.in_motion_blur_um,
            lens_velocity_pps: params.lens_velocity_pps,
        },
        corr_curve,
    );
    out.zaf_profile = zaf_profile;
    out.zaf_raw = zaf_raw;
    out
}

// =============================================================================
// Multi-rate 14-regime physical scene readout (exact IMX571 photon + 1.1 e- law)
// =============================================================================

/// Physical parameters of a GR IV multi-rate synthetic-regime trial (covers all 14 stress regimes,
/// async S1 arrival, pre-S1 camera pan/recompose, moving subjects, specular highlights, moiré
/// aliasing, depth discontinuities, outer-37% CDAF-only, and horizontal-only aperture problem).
#[derive(Debug, Clone)]
pub struct Gr4RegimeScene {
    pub ev: f64,
    pub af_aperture_f: f64,
    pub shooting_aperture_f: f64,
    pub roi_norm: [f64; 2],
    /// Subject distance at `t = 0` (`m`) and radial velocity (`m/s`, negative = approaching).
    pub subject_distance_m: f64,
    pub subject_radial_vel_m_s: f64,
    /// Subject Michelson/RMS contrast (`[0.05, 0.95]`).
    pub scene_contrast: f64,
    /// Horizontal fraction of spatial gradient energy (`0.5` isotropic, `< 0.08` pure horizontal).
    pub hv_ratio: f64,
    /// Optional foreground/background distractor distance (`m`), tile count (`0..=4`), contrast mult.
    pub distractor_distance_m: Option<f64>,
    pub distractor_tiles: usize,
    pub distractor_contrast_mult: f64,
    /// Specular-clipped tile count (`0..=3`) and clipped fraction (`[0.0, 1.0]`).
    pub specular_tiles: usize,
    pub specular_clip_frac: f64,
    /// Optional periodic moiré defocus alias spacing (`µm`) and secondary-peak ratio (`[0, 1]`).
    pub moire_period_um: Option<f64>,
    pub moire_lobe_ratio: f64,
    /// Post-S1 handheld gyro RMS (`rad/s`).
    pub post_s1_gyro_rms_rad_s: f64,
    /// Pre-S1 framing/pan gyro angular velocity (`rad/s`) and transient aiming parallax bias (`µm`).
    pub pre_s1_gyro_rad_s: [f64; 2],
    pub pre_s1_pan_bias_um: f64,
    /// Whether the photographer engaged GR IV's dedicated Macro focus range (`0.10..0.30 m`).
    pub macro_mode: bool,
    /// Optional 0-ms async Core 3 subject-detection prior (reserved for M2C; never oracle truth).
    pub subject_hint: Option<SubjectPrior>,
}

/// Synthesizes a single-exposure quantized `u16` `9 × 116` L/R `ZafWaveData` strip pair for a
/// 14-regime trial strictly from physical disparity `(z_layer - z_lens) * g + cal + pan`, common
/// lateral gyro shift `cam_dx_px`, IMX571 photon+read noise (including hidden `read_noise_scale`,
/// Fisher-matched to `48 * row_frac` px/tile `<= PhysicsOracleEnvelope`), `GR4_ZAF_U16_CLIP`
/// specular saturation, and `moire_period_um` grating aliasing. Texture phases depend solely on
/// camera-fixed scene appearance (zero `z_subj`, `z_lens`, or `Gr4PlantTolerance` leak).
struct RegimeRawStripSpec<'a> {
    scene: &'a Gr4RegimeScene,
    tile_dz_um: [f64; 9],
    tile_contrast_mult: [f64; 9],
    tile_blur_atten: [f64; 9],
    tile_spec_frac: [f64; 9],
    tile_is_dist: [bool; 9],
    in_box_mask: u16,
    c_horiz: f64,
    step_um: f64,
    n_pe: f64,
    pair_mult: f64,
    true_read_e: f64,
    rpt_full: usize,
    rpt_active: usize,
}

fn synth_regime_raw_u16_slot(
    rs: &RegimeRawStripSpec<'_>,
    cam_dx_px: f64,
    rng: &mut SimRng,
) -> (Vec<u16>, Vec<u16>) {
    const SW: usize = 116;
    const ROI_W: usize = 96;
    const PAD: usize = 10;
    let n_rows = 3 * rs.rpt_full;
    let mut lu = vec![16_384u16; n_rows * SW];
    let mut ru = vec![16_384u16; n_rows * SW];
    // Deterministic camera-fixed appearance seed (independent of focus distance & unit tolerance).
    let mut tex_h = 0x9E37_79B9_7F4A_7C15u64
        ^ ((rs.scene.scene_contrast * 4_096.0).round() as i64 as u64)
        ^ (((rs.scene.hv_ratio * 4_096.0).round() as i64 as u64).rotate_left(13))
        ^ ((rs.scene.distractor_tiles as u64).rotate_left(29))
        ^ ((rs.scene.specular_tiles as u64).rotate_left(37));
    if let Some(mp) = rs.scene.moire_period_um {
        tex_h ^= ((mp * 16.0).round() as i64 as u64).rotate_left(47);
    }
    let hash_u = |k: i64, salt: u64| -> f64 {
        let mut z = tex_h
            .wrapping_add((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add(salt.wrapping_mul(0xBF58_476D_1CE4_E5B9));
        z = (z ^ (z >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // Zero-mean unit-variance uniform in `[-sqrt(3), +sqrt(3)]`.
        (((z >> 11) as f64) * (2.0 / ((1u64 << 53) as f64)) - 1.0) * 1.732_050_807_568_877_2
    };
    let oct_1d = |u: f64, scale_px: f64, salt: u64| -> f64 {
        let s = u / scale_px;
        let k0 = s.floor();
        let f = s - k0;
        let t = f * f * (3.0 - 2.0 * f);
        let i0 = k0 as i64;
        // Normalize Hermite interpolation variance (`E[(1-t)^2 + t^2] = 26/35`) back to `1.0`.
        ((1.0 - t) * hash_u(i0, salt) + t * hash_u(i0 + 1, salt)) * 1.160_238_702_230_642_8
    };
    let profile = |u: f64, ty: usize, ri: usize, is_dist: bool| -> f64 {
        let grp = (ty as u64) * 19 + if is_dist { 400 } else { 0 };
        let r_salt = grp * 7 + (ri as u64) * 31 + 1_000;
        // Continuous-spectrum aperiodic `1/f` natural-image texture (3 vertically coherent octaves
        // across `B in {1, 2, 4, 8}` + per-row fine micro-texture), normalized to unit RMS (`sum w^2 = 1.0`).
        let mut v = 0.50 * oct_1d(u, 18.0, grp + 1)
            + 0.52 * oct_1d(u, 7.5, grp + 2)
            + 0.52 * oct_1d(u, 3.2, grp + 3)
            + 0.46 * oct_1d(u, 1.6, r_salt);
        if let Some(period_um) = rs.scene.moire_period_um {
            let p_px = (period_um / rs.step_um.max(1.0)).clamp(3.2, 40.0);
            let lr = rs.scene.moire_lobe_ratio.clamp(0.0, 0.95);
            let ph = hash_u(7, grp + 9) * 1.813_799_364_234_217_8;
            // Periodic grating + weaker aperiodic mortar/envelope (real brick/grille spectrum).
            v = (1.0 - 0.62 * lr) * v + (1.25 * lr) * (std::f64::consts::TAU * u / p_px + ph).cos();
        }
        v
    };
    let n_pe = rs.n_pe.max(0.0);
    // Match total ROI Fisher information across `32 * rpt_active` active samples/tile to the
    // physical `48 * row_frac` PDAF pairs/tile in `gr4_pdaf_snr_at_exp_s` at every EV & sensor mode:
    // each strip sample aggregates `m_pair` independent half-shielded PDAF reads of `n_pe` e-.
    let m_pair = rs.pair_mult.max(0.05);
    let noise_e = ((n_pe + rs.true_read_e * rs.true_read_e) / m_pair).sqrt();
    let iso_scale = (0.34 / (n_pe + 3.5 * noise_e).max(1.0)).min(0.055);
    let mu_norm = n_pe * iso_scale;
    let sig_norm = noise_e * iso_scale;
    let inv_step = 1.0 / rs.step_um.max(1.0);

    for ty in 0..3usize {
        for ri in 0..rs.rpt_active {
            let r = ty * rs.rpt_full + ri;
            let base = r * SW;
            for x in 0..SW {
                let tx = if x < PAD + ROI_W / 3 {
                    0
                } else if x < PAD + (2 * ROI_W) / 3 {
                    1
                } else {
                    2
                };
                let ti = ty * 3 + tx;
                if (rs.in_box_mask & (1u16 << ti)) == 0 {
                    continue;
                }
                let d_px = rs.tile_dz_um[ti] * inv_step;
                let tx0 = (PAD + (tx * ROI_W) / 3) as f64;
                let spec_w = (rs.tile_spec_frac[ti].clamp(0.0, 0.95) * 32.0).round();
                let xf = (x as f64) + cam_dx_px;
                let (xl, xr) = (xf + 0.5 * d_px, xf - 0.5 * d_px);
                let amp = (rs.c_horiz * rs.tile_contrast_mult[ti] * rs.tile_blur_atten[ti])
                    .clamp(0.0, 0.95)
                    * mu_norm;
                let is_d = rs.tile_is_dist[ti];
                let spec_s0 = tx0 + 2.0;
                let spec_s1 = (spec_s0 + spec_w).min(tx0 + 31.0);
                // Specular highlight clips each half-pupil along its own displaced bokeh projection.
                lu[base + x] = if spec_w > 0.0 && xl >= spec_s0 && xl < spec_s1 {
                    encode_zaf_strip_u16(1.0)
                } else {
                    let sl = mu_norm + amp * profile(xl, ty, ri, is_d);
                    encode_zaf_strip_u16(
                        (sl + sig_norm * rng.standard_normal()).clamp(-0.49, 1.0) as f32
                    )
                };
                ru[base + x] = if spec_w > 0.0 && xr >= spec_s0 && xr < spec_s1 {
                    encode_zaf_strip_u16(1.0)
                } else {
                    let sr = mu_norm + amp * profile(xr, ty, ri, is_d);
                    encode_zaf_strip_u16(
                        (sr + sig_norm * rng.standard_normal()).clamp(-0.49, 1.0) as f32
                    )
                };
            }
        }
    }
    (lu, ru)
}

/// Canonical normalized `±0.03` ROI bounding box `[x0, y0, x1, y1]` for a 14-regime `roi_norm`.
#[inline]
pub fn gr4_regime_roi_bbox_norm(roi_norm: [f64; 2]) -> [f64; 4] {
    const HALF_BOX: f64 = 0.03;
    const BOX_SPAN: f64 = 2.0 * HALF_BOX;
    let x0 = (roi_norm[0] - HALF_BOX).clamp(0.0, 1.0 - BOX_SPAN);
    let y0 = (roi_norm[1] - HALF_BOX).clamp(0.0, 1.0 - BOX_SPAN);
    [x0, y0, x0 + BOX_SPAN, y0 + BOX_SPAN]
}

impl Gr4RegimeScene {
    #[inline]
    pub fn subject_distance_at_ms(&self, t_ms: f64) -> f64 {
        (self.subject_distance_m + self.subject_radial_vel_m_s * (t_ms * 1e-3))
            .clamp(0.10, 10_000.0)
    }

    #[inline]
    pub fn subject_extension_um_at_ms(&self, spec: &CameraSpec, t_ms: f64) -> f64 {
        spec.optics.extension_um(self.subject_distance_at_ms(t_ms))
    }

    /// Instantaneous image-space defocus velocity (`µm/ms`) at `t = 0`.
    #[inline]
    pub fn subject_ext_vel_um_per_ms(&self, spec: &CameraSpec) -> f64 {
        0.05 * (self.subject_extension_um_at_ms(spec, 20.0)
            - self.subject_extension_um_at_ms(spec, 0.0))
    }
}

/// Readout request for [`sample_gr4_frame_regime`].
#[derive(Debug, Clone, Copy)]
pub struct Gr4RegimeReadReq {
    pub mode: SensorModeRequest,
    pub coadd_frames: u8,
    pub is_pre_s1_cached: bool,
    pub t_mid_ms: f64,
    /// True optical axial slew blur (`µm`) for forward-optics SNR/width attenuation.
    pub in_motion_blur_um: f64,
    /// Open-loop axial slew blur (`µm`) reported in [`AfFrameObs::in_motion_blur_um`].
    pub obs_in_motion_blur_um: f64,
    pub lens_velocity_pps: f64,
}

/// Hardware-faithful 8-slot `ZafWaveData` 49-tap raw-waveform ring buffer for the 14-regime
/// multi-rate GR IV plant (`lr = min(stack_cap, valid_slots)`, flushed on lens move, mode switch,
/// aperture change, `> 5%` exposure change, in-motion blur, or `AfPanDetect` camera pan).
#[derive(Debug, Clone, Default)]
pub struct ZafWaveRegimeRing {
    slots: Vec<ZafWaveRegimeSlot>,
    raw_u16: ZafWaveRawU16Ring,
}

#[derive(Debug, Clone)]
struct ZafWaveRegimeSlot {
    meta: ZafWaveSlotMeta,
    taps: [f32; GR4_ZAF_CORR_TAPS],
}

impl ZafWaveRegimeRing {
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an 8-slot 14-regime `ZafWaveData` ring with optional raw `u16` strip export (`+F7`).
    pub fn with_raw_strips(enabled: bool) -> Self {
        let mut s = Self::default();
        s.raw_u16.enabled = enabled;
        s
    }

    #[inline]
    pub const fn raw_strips_enabled(&self) -> bool {
        self.raw_u16.enabled
    }

    pub fn clear(&mut self) {
        self.slots.clear();
        self.raw_u16.clear();
    }

    fn push_and_coadd(
        &mut self,
        meta: &ZafWaveSlotMeta,
        taps: &[f32; GR4_ZAF_CORR_TAPS],
        allow_stack: bool,
        stack_cap: u8,
    ) -> ([f32; GR4_ZAF_CORR_TAPS], u8, u8, f64) {
        if !allow_stack {
            self.slots.clear();
            return (*taps, 1, 1, meta.t_mid_ms);
        }
        self.slots.retain(|s| s.meta.compatible_with(meta));
        if self.slots.len() >= GR4_ZAF_WAVE_RING_SLOTS {
            self.slots.remove(0);
        }
        self.slots.push(ZafWaveRegimeSlot {
            meta: meta.clone(),
            taps: *taps,
        });
        let valid = self.slots.len().min(GR4_ZAF_WAVE_RING_SLOTS);
        let cap = (stack_cap.clamp(1, GR4_ZAF_WAVE_RING_SLOTS as u8)) as usize;
        // Byte-true non-stalling `lr = min(target, valid_count)` (`0x536402fc`) with `<= 8`
        // raw-frame physical ring cap.
        let max_slots = cap.min(valid).max(1);
        let mut start = self.slots.len();
        let mut budget = 0usize;
        while start > self.slots.len() - max_slots {
            let next_k = usize::from(self.slots[start - 1].meta.coadd.max(1));
            if start < self.slots.len() && budget + next_k > GR4_ZAF_WAVE_RING_SLOTS {
                break;
            }
            start -= 1;
            budget += next_k;
        }
        let used = self.slots.len() - start;
        let mut out = [0.0f32; GR4_ZAF_CORR_TAPS];
        let mut total_k = 0u32;
        let mut sum_t = 0.0_f64;
        for sl in &self.slots[start..] {
            let w = f32::from(sl.meta.coadd.max(1));
            total_k += u32::from(sl.meta.coadd.max(1));
            sum_t += f64::from(sl.meta.coadd.max(1)) * sl.meta.t_mid_ms;
            for (dst, &src) in out.iter_mut().zip(sl.taps.iter()) {
                *dst += w * src;
            }
        }
        let inv = 1.0 / (total_k.max(1) as f32);
        for dst in &mut out {
            *dst = (*dst * inv).clamp(-1.0, 1.0);
        }
        (
            out,
            valid as u8,
            used as u8,
            sum_t / f64::from(total_k.max(1)),
        )
    }
}

/// Samples a strictly observable [`AfFrameObs`] from [`Gr4RegimeScene`] under exact GR IV
/// `T_exp <= T_VD` exposure capping, IMX571 `1.1 e⁻` HCG shot+read noise, in-motion slew blur,
/// handheld pan smear, and hidden per-trial manufacturing tolerances.
pub fn sample_gr4_frame_regime(
    scene: &Gr4RegimeScene,
    plant: &Gr4MultiRatePlant,
    req: Gr4RegimeReadReq,
    rng: &mut SimRng,
) -> AfFrameObs {
    sample_gr4_frame_regime_with_ring(scene, plant, req, None, 1, rng)
}

/// Variant of [`sample_gr4_frame_regime`] backed by an 8-slot [`ZafWaveRegimeRing`] implementing
/// non-stalling `lr = min(stack_cap, valid_slots)` 49-tap waveform coadding (`1..=8` frames).
pub fn sample_gr4_frame_regime_with_ring(
    scene: &Gr4RegimeScene,
    plant: &Gr4MultiRatePlant,
    req: Gr4RegimeReadReq,
    zaf_ring: Option<&mut ZafWaveRegimeRing>,
    stack_cap: u8,
    rng: &mut SimRng,
) -> AfFrameObs {
    let m = req.mode.normalized();
    let k = req.coadd_frames.clamp(1, 8);
    let is_pre_s1_cached = req.is_pre_s1_cached;
    let t_mid_ms = req.t_mid_ms;
    let in_motion_blur_um = req.in_motion_blur_um;
    let lens_velocity_pps = req.lens_velocity_pps;
    let kf = f64::from(k);
    let tol = plant.tolerance();
    let spec = plant.spec();
    let pdaf_on = m.mode.pdaf_enabled(plant.l1_unlocked());

    // Exact `T_exp <= T_VD` cap for `(mode, svr)`.
    let exp_s = gr4_exposure_time_s(scene.ev, scene.af_aperture_f, m);
    let exposure_us = (exp_s * 1e6).round().max(1.0) as u32;
    let t_100_s = (scene.af_aperture_f * scene.af_aperture_f) / scene.ev.exp2();
    let iso = ((100.0 * (t_100_s / exp_s).max(1.0)).round() as u32).clamp(100, 204_800);

    // Any frame whose exposure midpoint occurred before S1 (`t_mid_ms < 0`, including an
    // in-flight LV frame awaited with `discard_inflight = false`) experienced the pre-S1 pan.
    let in_pre_s1_pan = is_pre_s1_cached || t_mid_ms < 0.0;
    let gyro = if in_pre_s1_pan {
        scene.pre_s1_gyro_rad_s
    } else {
        [
            scene.post_s1_gyro_rms_rad_s * rng.standard_normal(),
            scene.post_s1_gyro_rms_rad_s * rng.standard_normal(),
        ]
    };
    let omega = gyro[0].hypot(gyro[1]);
    let f_over_pitch = (spec.optics.focal_length_mm * 1e3) / spec.optics.pixel_pitch_um;
    let pan_smear_px = omega * exp_s * f_over_pitch;
    let pan_atten = 1.0 / (1.0 + (pan_smear_px / 2.2).powi(2)).sqrt();
    let slew_atten = 1.0 / (1.0 + (in_motion_blur_um / 52.0).powi(2)).sqrt();

    let z_lens = plant.optical_extension_um();
    let z_subj = scene.subject_extension_um_at_ms(spec, t_mid_ms);
    let z_dist = scene
        .distractor_distance_m
        .map(|d| spec.optics.extension_um(d));
    let pan_bias = if in_pre_s1_pan {
        scene.pre_s1_pan_bias_um
    } else {
        0.0
    };

    let bbox = gr4_regime_roi_bbox_norm(scene.roi_norm);
    let centers = roi_tile_centers_norm(bbox);

    let true_read_e = GR4_IMX571_READ_NOISE_E * tol.read_noise_scale;
    let nom_read_e = GR4_IMX571_READ_NOISE_E;
    let row_frac = m.mode.timing().pdsp_class.vertical_row_fraction();

    // Full-aperture CDAF focus value (`2x` masked-PD photon count). Strict monotonic
    // `var = (N_pe + k * σ_read²) / N_pe²` down through `EV -4` `SM=26` (`N_pe = 0.0177 e⁻`)
    // so shortening `T_VD` in low light never reduces the CDAF noise floor.
    let n_pe_full = 2.0 * gr4_pdaf_photoelectrons(scene.ev, scene.af_aperture_f, m) * kf;
    let denom_pe = n_pe_full.max(1e-4);
    let var_true = (n_pe_full + kf * true_read_e * true_read_e) / (denom_pe * denom_pe);
    let var_nom = (n_pe_full + kf * nom_read_e * nom_read_e) / (denom_pe * denom_pe);
    let nf_true = (var_true * 0.012).max(1e-7);
    let nf_nom = (var_nom * 0.012).max(1e-7);

    let ap_scale = scene.af_aperture_f / 2.8;
    let w_hi = (52.0 * ap_scale).hypot(0.45 * in_motion_blur_um).max(24.0);
    let w_lo = 2.7 * w_hi;
    let c_eff_sq = (scene.scene_contrast * pan_atten * slew_atten).powi(2);

    const DISTRACTOR_TILES: [usize; 4] = [0, 2, 6, 8];
    const SPECULAR_TILES: [usize; 3] = [2, 1, 5];

    let hv = scene.hv_ratio.clamp(0.01, 0.99);
    let mut tile_fv_hi = [0.0f64; 9];
    let mut tile_fv_lo = [0.0f64; 9];
    let tile_nf = [nf_nom; 9];
    let mut tile_clip = [0.0f64; 9];
    let mut sum_hi_h = 0.0;
    let mut sum_hi_v = 0.0;
    let mut sum_lo_h = 0.0;
    let mut sum_lo_v = 0.0;
    let mut sum_w = 0.0;

    for ti in 0..9 {
        let is_dist = z_dist.is_some()
            && DISTRACTOR_TILES
                .iter()
                .take(scene.distractor_tiles.min(4))
                .any(|&d| d == ti);
        let is_spec = SPECULAR_TILES
            .iter()
            .take(scene.specular_tiles.min(3))
            .any(|&s| s == ti);
        let zt = if is_dist {
            z_dist.unwrap_or(z_subj)
        } else {
            z_subj
        };
        let cm = if is_dist {
            scene.distractor_contrast_mult
        } else {
            1.0
        };
        let dz = zt - z_lens;
        let sig_hi = (0.16 * c_eff_sq * cm * cm) / (1.0 + (dz / w_hi).powi(2))
            + if is_spec {
                0.075 / (1.0 + ((dz - 95.0) / (1.4 * w_hi)).powi(2))
            } else {
                0.0
            };
        let sig_lo = (0.11 * c_eff_sq * cm * cm) / (1.0 + (dz / w_lo).powi(2));
        // Exact `CdafDetail` axis contract (`stats2d::compute_cdaf_2d`): each H/V axis carries
        // full isotropic additive `nf_true` + independent Gaussian sampling noise, with signal
        // split `2*hv` / `2*(1-hv)` so `tile_fv_hi == 0.5 * (hh + hv)` and `E[hh|noise] == nf_true`.
        let sig_hi_h = 2.0 * hv * sig_hi;
        let sig_hi_v = 2.0 * (1.0 - hv) * sig_hi;
        let sig_lo_h = 2.0 * hv * sig_lo;
        let sig_lo_v = 2.0 * (1.0 - hv) * sig_lo;
        let sd_hi_h = ((2.0 * nf_true.powi(2) + 4.0 * sig_hi_h * nf_true) / 90.0).sqrt();
        let sd_hi_v = ((2.0 * nf_true.powi(2) + 4.0 * sig_hi_v * nf_true) / 90.0).sqrt();
        let sd_lo_h = ((2.0 * nf_true.powi(2) + 4.0 * sig_lo_h * nf_true) / 36.0).sqrt();
        let sd_lo_v = ((2.0 * nf_true.powi(2) + 4.0 * sig_lo_v * nf_true) / 36.0).sqrt();
        let hh = (nf_true + sig_hi_h + sd_hi_h * rng.standard_normal()).max(1e-12);
        let hv_val = (nf_true + sig_hi_v + sd_hi_v * rng.standard_normal()).max(1e-12);
        let lh = (nf_true + sig_lo_h + sd_lo_h * rng.standard_normal()).max(1e-12);
        let lv_val = (nf_true + sig_lo_v + sd_lo_v * rng.standard_normal()).max(1e-12);
        tile_fv_hi[ti] = 0.5 * (hh + hv_val);
        tile_fv_lo[ti] = 0.5 * (lh + lv_val);
        tile_clip[ti] = if is_spec {
            scene.specular_clip_frac
        } else {
            0.0
        };
        let tw = TILE_WEIGHTS[ti];
        sum_hi_h += tw * hh;
        sum_hi_v += tw * hv_val;
        sum_lo_h += tw * lh;
        sum_lo_v += tw * lv_val;
        sum_w += tw;
    }

    let fv_hi_h = sum_hi_h / sum_w;
    let fv_hi_v = sum_hi_v / sum_w;
    let fv_lo_h = sum_lo_h / sum_w;
    let fv_lo_v = sum_lo_v / sum_w;
    let fv_hi = 0.5 * (fv_hi_h + fv_hi_v);
    let fv_lo = 0.5 * (fv_lo_h + fv_lo_v);
    let sig_hi_nom = (fv_hi - nf_nom).max(0.0);
    let sig_lo_nom = (fv_lo - nf_nom).max(0.0);
    // Weighted sum over 9 tiles has effective sample count `90 * 2 * (sum w)^2 / sum(w^2) ≈ 1,410`.
    let sd_hi_nom = ((2.0 * nf_nom.powi(2) + 4.0 * sig_hi_nom * nf_nom) / 1400.0)
        .sqrt()
        .max(1e-12);
    let sd_lo_nom = ((2.0 * nf_nom.powi(2) + 4.0 * sig_lo_nom * nf_nom) / 560.0)
        .sqrt()
        .max(1e-12);
    let clipped_fraction = tile_clip.iter().sum::<f64>() / 9.0;
    let cdaf = CdafSample {
        fv_hi,
        fv_lo,
        luma: 0.24,
        noise_floor_est: nf_nom,
        detail: Some(CdafDetail {
            fv_hi_h,
            fv_hi_v,
            fv_lo_h,
            fv_lo_v,
            noise_floor_lo_est: nf_nom,
            noise_sd_hi_est: sd_hi_nom,
            noise_sd_lo_est: sd_lo_nom,
            tile_fv_hi,
            tile_fv_lo,
            tile_noise_floor: tile_nf,
            tile_clipped_frac: tile_clip,
            luma_p99: if scene.specular_tiles > 0 { 1.0 } else { 0.68 },
            noise_sigma_est: nf_nom.sqrt(),
            clipped_fraction,
        }),
    };

    let mut pdaf_zones = Vec::with_capacity(9);
    let mut corr_curve = None;
    let mut zaf_profile = None;
    let mut zaf_raw = None;
    let mut zaf_ring = zaf_ring;
    // Strictly causal delivery reference for `effective_age_ms`:
    // - cached pre-S1 frame (`on_s1`): delivered at `t_S1 = 0.0` (`u + 0.5*exp + 0.5*(K-1)*t_lv`);
    // - live pre-S1 frame (`observe_pre_s1`, `t_mid_ms < 0` while `plant.time_ms == 0`): delivered
    //   at its own readout completion `t_mid_ms + 0.5*exp*k <= 0` (`0.5*exp + 0.5*(K-1)*t_lv`,
    //   zero future time-to-S1 leak);
    // - post-S1 live VD frame (`plant.time_ms > 0`): delivered at `plant.time_ms`.
    let delivery_ms = if is_pre_s1_cached {
        0.0
    } else if plant.time_ms == 0.0 && req.t_mid_ms < 0.0 {
        (req.t_mid_ms + 0.5 * exp_s * 1e3 * kf).min(0.0)
    } else {
        plant.time_ms
    };

    if pdaf_on && row_frac > 0.0 {
        let horiz_factor = (2.0 * hv).clamp(0.0, 1.4).sqrt();
        let c_horiz = scene.scene_contrast * horiz_factor;
        let obs_slew_atten = 1.0 / (1.0 + (req.obs_in_motion_blur_um / 52.0).powi(2)).sqrt();
        // Accumulate active in-box tile lobes `(biased_dz, weight, snr_weight)` for the noisy
        // fixed-grid global correlation curve (including distractors and speculars; zero truth leak).
        let mut curve_lobes: [(f64, f64); 9] = [(0.0, 0.0); 9];
        let mut n_lobes = 0usize;
        let mut lobe_w_sum = 0.0;
        let mut raw_in_mask = 0u16;
        let mut raw_tile_dz = [0.0f64; 9];
        let mut raw_tile_cm = [1.0f64; 9];
        let mut raw_tile_atten = [0.0f64; 9];
        let mut raw_tile_spec = [0.0f64; 9];
        let mut raw_tile_dist = [false; 9];

        for (ti, &[nx, ny]) in centers.iter().enumerate() {
            let roi_weight = TILE_WEIGHTS[ti];
            if !spec.pdaf.contains_normalized(nx, ny) {
                pdaf_zones.push(PdafZoneSample {
                    zone_id: ti as u8,
                    in_pdaf_region: false,
                    phase_defocus_um: 0.0,
                    confidence: 0.0,
                    contrast_l: 0.0,
                    contrast_r: 0.0,
                    sigma_um: 999.0,
                    pkr: 0.0,
                    hv_ratio: hv,
                    clipped_fraction: tile_clip[ti],
                    roi_weight,
                });
                continue;
            }

            let is_dist = z_dist.is_some()
                && DISTRACTOR_TILES
                    .iter()
                    .take(scene.distractor_tiles.min(4))
                    .any(|&d| d == ti);
            let is_spec = SPECULAR_TILES
                .iter()
                .take(scene.specular_tiles.min(3))
                .any(|&s| s == ti)
                && scene.specular_clip_frac >= 0.30;
            let zt = if is_dist {
                z_dist.unwrap_or(z_subj)
            } else {
                z_subj
            };
            let cm = if is_dist {
                scene.distractor_contrast_mult
            } else {
                1.0
            };
            let true_dz = zt - z_lens;
            let biased_dz = true_dz * tol.phase_gain_scale
                + tol.cal_offset_um()
                + pan_bias
                + if is_spec { 135.0 } else { 0.0 };
            let lw = roi_weight * cm.max(0.1);
            if !(is_spec && scene.specular_clip_frac >= 0.35) {
                curve_lobes[n_lobes] = (biased_dz, lw);
                n_lobes += 1;
                lobe_w_sum += lw;
            }

            let n_eff_tile = 48.0 * row_frac * kf;
            // GR IV PDSP H_log2=6 zones maintain correlation across ±1,400 µm (~±190p) ZAF range.
            let blur_atten_true =
                pan_atten * slew_atten / (1.0 + (true_dz.abs() / 1_400.0).powf(1.35));
            raw_in_mask |= 1u16 << ti;
            // Raw strip disparity carries only true physical optical defocus + unit slope/offset +
            // pan parallax; specular pixels are physically saturated to `>= 48,497` instead of a
            // synthetic shift on unclipped neighbors.
            raw_tile_dz[ti] = true_dz * tol.phase_gain_scale + tol.cal_offset_um() + pan_bias;
            raw_tile_cm[ti] = cm.max(0.1);
            raw_tile_atten[ti] = blur_atten_true;
            raw_tile_spec[ti] = if is_spec {
                scene.specular_clip_frac
            } else {
                tile_clip[ti]
            };
            raw_tile_dist[ti] = is_dist;
            let c_tile = (c_horiz * cm).min(0.98);
            let snr_true = gr4_pdaf_snr_at_exp_s(
                scene.ev,
                scene.af_aperture_f,
                exp_s,
                n_eff_tile,
                c_tile,
                true_read_e,
            ) * blur_atten_true;
            let sigma_true = ((34.0 * ap_scale / snr_true.max(0.05))
                .hypot(1.5 + 0.015 * true_dz.abs()))
            .min(999.0);

            // Physical Barankin correlation threshold cliff at low SNR (`SNR < 2.2`) + moiré lobe.
            let mut meas_dz = biased_dz + sigma_true * rng.standard_normal();
            if snr_true < 2.2 {
                let p_outlier = (-(0.85 * snr_true * snr_true)).exp().clamp(0.0, 0.90);
                if rng.next_f64() < p_outlier {
                    meas_dz = rng.uniform(-420.0, 420.0);
                }
            }
            let mut pkr_mean = (1.0 - (-(0.30 * snr_true * snr_true)).exp()).clamp(0.04, 0.96);
            if let Some(period_um) = scene.moire_period_um {
                pkr_mean *= (1.0 - 0.72 * scene.moire_lobe_ratio).clamp(0.12, 1.0);
                let p_alias =
                    (0.36 * scene.moire_lobe_ratio * (true_dz.abs() / (true_dz.abs() + 90.0)))
                        .clamp(0.0, 0.45);
                if rng.next_f64() < p_alias {
                    let sign = if rng.next_f64() < 0.5 { 1.0 } else { -1.0 };
                    meas_dz += sign * period_um;
                }
            }
            // Stochastic peak-to-runner-up realization (never a deterministic function of hidden
            // `tol.read_noise_scale`), and observable `sigma_nom` / `contrast` parameterized by
            // `meas_dz.abs()` and `obs_slew_atten` (never noiseless `true_dz` or true backlash).
            let pkr_sd = (0.12 / (1.0 + 0.35 * snr_true)).clamp(0.015, 0.12);
            let pkr = (pkr_mean + pkr_sd * rng.standard_normal()).clamp(0.02, 0.98);

            let blur_atten_obs =
                pan_atten * obs_slew_atten / (1.0 + (meas_dz.abs() / 1_400.0).powf(1.35));
            let snr_nom = gr4_pdaf_snr_at_exp_s(
                scene.ev,
                scene.af_aperture_f,
                exp_s,
                n_eff_tile,
                c_tile,
                nom_read_e,
            ) * blur_atten_obs;
            // Maps 1-row tile SNR to 3-row PDSP zone contrast (EV -2 hi-c c=0.68 -> ~8.0 >= 6.0
            // stock gate -> 454.4 ms ZAF; EV -2 lo-c c=0.25 -> ~3.0 < 6.0 -> pure CAF fallback).
            let contrast_l =
                (5.8 * snr_nom * (1.0 + 0.07 * rng.standard_normal())).clamp(0.2, 240.0);
            let contrast_r =
                (5.8 * snr_nom * (1.0 + 0.07 * rng.standard_normal())).clamp(0.2, 240.0);
            let snr_obs = ((0.5 * (contrast_l + contrast_r)) / 5.8).max(0.05);
            let sigma_nom =
                ((34.0 * ap_scale / snr_obs).hypot(1.5 + 0.015 * meas_dz.abs())).min(999.0);
            let conf = if hv < 0.12 || snr_obs < 0.45 {
                (0.07 * snr_obs).clamp(0.0, 0.14)
            } else {
                let snr_g = (1.0 - (-(snr_obs / 1.40).powi(2)).exp()).clamp(0.0, 1.0);
                (snr_g * (0.45 + 0.55 * pkr) / (1.0 + (sigma_nom / 70.0).powi(2))).clamp(0.01, 0.98)
            };

            pdaf_zones.push(PdafZoneSample {
                zone_id: ti as u8,
                in_pdaf_region: true,
                phase_defocus_um: meas_dz,
                confidence: conf,
                contrast_l,
                contrast_r,
                sigma_um: sigma_nom,
                pkr,
                hv_ratio: hv,
                clipped_fraction: tile_clip[ti],
                roi_weight,
            });
        }

        // Populate 15-bin ROI correlation curve window (extensible slot for M2C curve stacking)
        // by evaluating the full noisy multi-lobe correlation curve (subject + distractors +
        // speculars + moiré + photon/read noise) over a fixed zero-origin 49-bin lag grid and
        // centering the 15-bin window on the *noisy* argmax (zero ground-truth or tolerance leak).
        if n_lobes > 0 && lobe_w_sum > 0.0 && hv >= 0.12 {
            const GLOBAL_BINS: usize = 49;
            const GLOBAL_HALF: isize = (GLOBAL_BINS / 2) as isize;
            let k_pd = split_pupil_k_pd_um_per_px(&spec.optics, scene.af_aperture_f);
            let step_um = 1.5 * k_pd;
            // Exact sum of `n_eff_tile = 48 * row_frac * kf` over the `n_lobes` unclipped tiles
            // (`<= 48 * in_tiles = 432` used by `PhysicsOracleEnvelope`; Stock/Day-0 untouched).
            let snr_roi = gr4_pdaf_snr_at_exp_s(
                scene.ev,
                scene.af_aperture_f,
                exp_s,
                48.0 * (n_lobes as f64) * row_frac * kf,
                c_horiz.min(0.98),
                true_read_e,
            ) * pan_atten
                * slew_atten;
            let amp = (snr_roi / (snr_roi + 1.8)).clamp(0.01, 0.94);
            let n_sd = (amp / (0.85 * snr_roi).max(0.08)).clamp(0.012, 0.65);
            let w_um = 1.35 * step_um;
            let inv_lw = 1.0 / lobe_w_sum;

            let mut global = [0.0f32; GLOBAL_BINS];
            let mut best_v = f32::NEG_INFINITY;
            let mut best_j = GLOBAL_HALF as usize;
            for (gj, gslot) in global.iter_mut().enumerate() {
                let lag = ((gj as isize - GLOBAL_HALF) as f64) * step_um;
                let mut sig = 0.0;
                for &(ldz, lw) in &curve_lobes[..n_lobes] {
                    let nw = lw * inv_lw;
                    sig += nw * amp * (-0.5 * ((lag - ldz) / w_um).powi(2)).exp();
                    if let Some(p_um) = scene.moire_period_um {
                        let ml = nw * amp * scene.moire_lobe_ratio;
                        sig += ml * (-0.5 * ((lag - (ldz + p_um)) / w_um).powi(2)).exp();
                        sig += ml * (-0.5 * ((lag - (ldz - p_um)) / w_um).powi(2)).exp();
                    }
                }
                *gslot = (sig + n_sd * rng.standard_normal()).clamp(-1.0, 1.0) as f32;
                if *gslot > best_v {
                    best_v = *gslot;
                    best_j = gj;
                }
            }
            let mut sec_v = 0.0f32;
            for (gj, &vf) in global.iter().enumerate() {
                if gj.abs_diff(best_j) >= 2 && vf > sec_v {
                    sec_v = vf;
                }
            }
            let half = PDAF_CORR_CURVE_BINS / 2;
            let center_j = best_j.clamp(half, GLOBAL_BINS - 1 - half);
            let center_um = ((center_j as isize - GLOBAL_HALF) as f64) * step_um;
            let mut bins = [0.0f32; PDAF_CORR_CURVE_BINS];
            bins.copy_from_slice(&global[(center_j - half)..=(center_j + half)]);
            let sec_ratio = if best_v > 0.05 {
                (sec_v / best_v).clamp(0.0, 1.0)
            } else {
                1.0
            };
            corr_curve = Some(PdafCorrCurve {
                center_lag_um: center_um as f32,
                lag_step_um: step_um as f32,
                zncc_bins: bins,
                secondary_peak_ratio: sec_ratio,
                valid_bins: PDAF_CORR_CURVE_BINS as u8,
            });

            // Update 8-slot `ZafWaveData` circular ring and emit the full 49-tap profile
            // (`lr = min(stack_cap, valid_slots)`, strictly observable fields, zero truth/tol leak).
            let gyro_mag = gyro[0].hypot(gyro[1]);
            let allow_stack =
                req.obs_in_motion_blur_um <= 0.0 && gyro_mag <= ZAF_RING_PAN_INVALIDATE_RAD_S;
            let av_x10 = (scene.af_aperture_f * 10.0).round().clamp(10.0, 320.0) as u16;
            let meta = ZafWaveSlotMeta {
                commanded_pulse: plant.motor_pulse(),
                motor_dir: plant.dir(),
                mode: m,
                av_x10,
                exposure_us,
                coadd: k,
                t_mid_ms,
            };
            let (stacked_taps, ring_valid, ring_used, mean_t) =
                if let Some(ring) = zaf_ring.as_deref_mut() {
                    ring.push_and_coadd(&meta, &global, allow_stack, stack_cap)
                } else {
                    (global, 1, 1, t_mid_ms)
                };
            let valid_mask = (1u64 << GR4_ZAF_CORR_TAPS) - 1;
            let (p_defocus, _p_edge, p_sec, p_tap_sd) =
                summarize_49tap_profile(&stacked_taps, valid_mask, step_um as f32);
            let peak_v = stacked_taps
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let peak_z = (peak_v.max(0.01) / p_tap_sd.max(0.025)).max(0.20) as f64;
            let p_sigma = ((0.95 * step_um / peak_z)
                .hypot(1.5 + 0.015 * f64::from(p_defocus.abs())))
            .clamp(1.2, 999.0) as f32;
            let mut sum_cl = 0.0f64;
            let mut sum_cr = 0.0f64;
            let mut sum_clip = 0.0f64;
            let mut sum_zw = 0.0f64;
            let mut tile_defocus_um = [0.0f32; 9];
            let mut tile_contrast = [0.0f32; 9];
            let mut tile_pkr = [0.0f32; 9];
            for (ti, z) in pdaf_zones.iter().take(9).enumerate() {
                if z.in_pdaf_region {
                    sum_cl += z.roi_weight * z.contrast_l;
                    sum_cr += z.roi_weight * z.contrast_r;
                    sum_clip += z.roi_weight * z.clipped_fraction;
                    sum_zw += z.roi_weight;
                    tile_defocus_um[ti] = z.phase_defocus_um as f32;
                    tile_contrast[ti] = (0.5 * (z.contrast_l + z.contrast_r)) as f32;
                    tile_pkr[ti] = z.pkr as f32;
                }
            }
            // Pure noise stays uninflated under K-frame stacking; real excess AC SNR grows as sqrt(K).
            let pooled_contrast = if sum_zw > 1e-6 {
                let c_mean = (0.5 * (sum_cl + sum_cr) / sum_zw).max(0.0);
                let excess_sq = (c_mean * c_mean - 1.44).max(0.0);
                (excess_sq * f64::from(ring_used.max(1))).sqrt() as f32
            } else {
                0.0
            };
            let lr_asym = if sum_cl + sum_cr > 1e-6 {
                ((sum_cl - sum_cr).abs() / (sum_cl + sum_cr)).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
            let sat_frac = if sum_zw > 1e-6 {
                (sum_clip / sum_zw).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
            let eff_age = (delivery_ms - mean_t).max(0.0) as f32;
            zaf_profile = Some(ZafCorrProfile49 {
                lag_step_um: step_um as f32,
                taps: stacked_taps,
                valid_mask,
                tap_noise_sigma: p_tap_sd,
                valid_ring_slots: ring_valid,
                stacked_slots: ring_used,
                effective_age_ms: eff_age,
                pooled_defocus_um: p_defocus,
                pooled_sigma_um: p_sigma,
                pooled_contrast,
                secondary_peak_ratio: p_sec,
                lr_asymmetry: lr_asym,
                sat_fraction: sat_frac,
                tile_defocus_um,
                tile_contrast,
                tile_pkr,
            });
        } else if let Some(ring) = zaf_ring.as_deref_mut() {
            ring.clear();
        }

        // Populate raw quantized `u16` L/R `ZafWaveData` 8-slot ring strips when opted into (`+F7`),
        // including pure-horizontal `hv < 0.12` scenes (whose near-zero `c_horiz` honestly yields
        // noise-only strips that must be rejected without oracle hints). Zero RNG draws when off.
        if raw_in_mask != 0 {
            if let Some(ring) = zaf_ring.as_deref_mut() {
                if ring.raw_u16.enabled {
                    let allow_stack =
                        req.in_motion_blur_um <= 0.0 && omega <= ZAF_RING_PAN_INVALIDATE_RAD_S;
                    let av_x10 = (scene.af_aperture_f * 10.0).round().clamp(10.0, 320.0) as u16;
                    let k_pd = split_pupil_k_pd_um_per_px(&spec.optics, scene.af_aperture_f);
                    let step_um = 1.5 * k_pd;
                    let rpt_full = 3usize;
                    let rpt_active = match m.mode.timing().pdsp_class {
                        Gr4PdspClass::Off => 0,
                        Gr4PdspClass::Class2Grid16x12 => 3,
                        Gr4PdspClass::Class3Grid16x14 => 3,
                    };
                    let n_pe =
                        (gr4_pdaf_flux_e_per_s(scene.ev, scene.af_aperture_f) * exp_s).max(0.0);
                    let pair_mult = if rpt_active > 0 {
                        // Exact 1:1 per-tile photoelectron conservation with `gr4_pdaf_snr_at_exp_s`
                        // and `PhysicsOracleEnvelope`: `32 * rpt_active * pair_mult == 48.0 * row_frac`
                        // pairs/tile per sub-exposure (`k = 1 + svr_k` sub-exposures pushed below,
                        // giving `48.0 * row_frac * kf` total pairs/tile — zero extra photons).
                        (48.0 * row_frac) / (32.0 * (rpt_active as f64))
                    } else {
                        0.5
                    };
                    let _ = spec.optics.pixel_pitch_um;
                    let rs = RegimeRawStripSpec {
                        scene,
                        tile_dz_um: raw_tile_dz,
                        tile_contrast_mult: raw_tile_cm,
                        tile_blur_atten: raw_tile_atten,
                        tile_spec_frac: raw_tile_spec,
                        tile_is_dist: raw_tile_dist,
                        in_box_mask: raw_in_mask,
                        // Pure horizontal stripes (`hv < 0.08`) have near-zero horizontal gradient.
                        c_horiz: if hv < 0.09 {
                            scene.scene_contrast * 0.03
                        } else {
                            c_horiz
                        },
                        step_um,
                        n_pe,
                        pair_mult,
                        true_read_e,
                        rpt_full,
                        rpt_active,
                    };
                    let mut raw_rng = SimRng::from_seed(
                        rng.next_u64()
                            ^ 0x5245_4752_4157_3136
                            ^ (plant.motor_pulse() as i64 as u64).rotate_left(19),
                    );
                    let dt_sub = m.period_ms();
                    let n_samp = 3 * rpt_full * 116;
                    for sub in 0..k {
                        let back = f64::from(k - 1 - sub) - 0.5 * f64::from(k - 1);
                        let sub_meta = ZafWaveSlotMeta {
                            commanded_pulse: plant.motor_pulse(),
                            motor_dir: plant.dir(),
                            mode: m,
                            av_x10,
                            exposure_us,
                            coadd: 1,
                            t_mid_ms: req.t_mid_ms - back * dt_sub,
                        };
                        let cam_dx = ring.raw_u16.prepare_and_cam_dx(
                            &sub_meta,
                            n_samp,
                            allow_stack,
                            gyro[0],
                            f_over_pitch,
                        );
                        let (lu, ru) = synth_regime_raw_u16_slot(&rs, cam_dx, &mut raw_rng);
                        ring.raw_u16
                            .push_one_u16_slot(sub_meta, lu, ru, allow_stack);
                    }
                    let min_age = if is_pre_s1_cached {
                        plant.pre_s1_frame_age_ms()
                    } else {
                        0.5 * exp_s * 1e3 * kf
                    };
                    zaf_raw = Some(ring.raw_u16.coadd_recent(
                        stack_cap,
                        allow_stack,
                        RawStripGeom {
                            strip_w: 116,
                            roi_w: 96,
                            half_lag_pad: 10,
                            max_lag: 24,
                            rpt_full,
                            rpt_active,
                            in_box_mask: raw_in_mask,
                            k_pd_um_per_px: step_um,
                            eff_age_ref_ms: delivery_ms,
                            min_age_ms: min_age,
                        },
                    ));
                }
            }
        }
    } else {
        if let Some(ring) = zaf_ring {
            ring.clear();
        }
        for ti in 0..9 {
            pdaf_zones.push(PdafZoneSample {
                zone_id: ti as u8,
                in_pdaf_region: false,
                phase_defocus_um: 0.0,
                confidence: 0.0,
                contrast_l: 0.0,
                contrast_r: 0.0,
                sigma_um: 999.0,
                pkr: 0.0,
                hv_ratio: hv,
                clipped_fraction: tile_clip[ti],
                roi_weight: TILE_WEIGHTS[ti],
            });
        }
    }

    let frame_age_ms = if is_pre_s1_cached {
        plant.pre_s1_frame_age_ms()
    } else {
        0.5 * exp_s * 1e3 * kf
    };
    let obs = AfObservation {
        timestamp_ms: if is_pre_s1_cached {
            -plant.s1_phase_u_ms()
        } else {
            plant.time_ms
        },
        commanded_pulse: plant.motor_pulse(),
        motor_dir: plant.dir(),
        roi_norm: scene.roi_norm,
        pdaf_zones,
        cdaf,
        ev: scene.ev,
        iso,
        exposure_us,
        frame_dt_ms: m.period_ms(),
        coadded_frames: k,
        gyro_rad_s: gyro,
        aperture_f: scene.af_aperture_f,
        subject_hint: scene.subject_hint,
    };
    let mut out = plant.make_frame_obs(
        obs,
        Gr4FrameStamp {
            mode: m,
            is_pre_s1_cached,
            frame_age_ms,
            in_motion_blur_um: req.obs_in_motion_blur_um,
            lens_velocity_pps,
        },
        corr_curve,
    );
    out.zaf_profile = zaf_profile;
    out.zaf_raw = zaf_raw;
    out
}

/// Per-trial plant initialization & limits for [`run_gr4_regime_episode`].
#[derive(Debug, Clone, Copy)]
pub struct Gr4EpisodeOpts {
    pub start_optical_pulse: i32,
    pub start_dir: MotorDir,
    pub s1_phase_u_ms: f64,
    pub tol: Gr4PlantTolerance,
    pub t_s2_capture_overhead_ms: f64,
    pub max_steps: usize,
}

/// Runs a complete GR IV closed-loop episode on a [`Gr4RegimeScene`].
pub fn run_gr4_regime_episode(
    controller: &mut dyn Gr4AfController,
    scene: &Gr4RegimeScene,
    opts: Gr4EpisodeOpts,
    rng: &mut SimRng,
) -> (Gr4MultiRatePlant, AfStatus) {
    let l1 = controller.supports_l1_fast_pdaf();
    let mut plant = Gr4MultiRatePlant::new_engaged(Gr4PlantInit {
        start_optical_pulse: opts.start_optical_pulse,
        start_dir: opts.start_dir,
        ev: scene.ev,
        af_aperture_f: scene.af_aperture_f,
        shooting_aperture_f: scene.shooting_aperture_f,
        s1_phase_u_ms: opts.s1_phase_u_ms,
        tol: opts.tol,
        l1_unlocked: l1,
    });
    let mut ctx =
        Gr4ControllerContext::default_gr4(scene.shooting_aperture_f, opts.t_s2_capture_overhead_ms);
    ctx.af_aperture_f = scene.af_aperture_f;
    ctx.base.macro_mode = scene.macro_mode;
    ctx.l1_fast_pdaf_unlocked = l1;
    controller.reset(&ctx);
    let mut scene_buf: Option<Gr4RegimeScene> = None;
    let scene: &Gr4RegimeScene =
        if scene.subject_hint.is_some() && !controller.uses_core3_subject_prior() {
            let mut s = scene.clone();
            s.subject_hint = None;
            scene_buf.insert(s)
        } else {
            scene
        };
    let stack_cap = controller
        .zaf_wave_stack_cap()
        .clamp(1, GR4_ZAF_WAVE_RING_SLOTS as u8);
    let use_raw = controller.uses_zaf_raw_strips();
    let mut zaf_ring = ZafWaveRegimeRing::with_raw_strips(use_raw);
    let idle_mode = plant.idle_lv_mode();
    let t_lv = idle_mode.period_ms();
    let idle_exp_ms = gr4_exposure_time_s(scene.ev, scene.af_aperture_f, idle_mode) * 1e3;

    // Strictly causal pre-S1 path:
    // - Default `0-mWh` controllers (`uses_pre_s1_tracking() == false`) never move pre-S1; they
    //   receive the stationary pre-S1 `SM=9` frame (plus up to 3 older stationary ring slots when
    //   `stack_cap > 1`, each sampled at its exact earlier negative `t_mid_ms`).
    // - Opt-in `SetFocusCtrlMode(0)` pre-S1 controllers with `stack_cap > 1` act causally on the
    //   prior steady framing readout completed at `t = -lead_ms` (sampled at
    //   `t_mid_ms = -(lead_ms + 0.5 * idle_exp_ms)` — zero look-ahead into `[-lead_ms, 0]`), pay
    //   hard-enforced `<= 2.5%` rolling duty + exact spillover past `t = 0`, and only see a
    //   post-move cached frame on S1 when a full `T_LV` completed after the move settled.
    let pre_req = Gr4RegimeReadReq {
        mode: idle_mode,
        coadd_frames: 1,
        is_pre_s1_cached: true,
        t_mid_ms: -plant.pre_s1_frame_age_ms(),
        in_motion_blur_um: 0.0,
        obs_in_motion_blur_um: 0.0,
        lens_velocity_pps: 0.0,
    };
    let on_s1_cache = if stack_cap > 1 && controller.supports_pre_s1_mode0() {
        let lead_ms = plant.s1_phase_u_ms() + (6.0 * t_lv).min(120.0);
        // Feed consecutive steady-framing idle `SM=9` deliveries ending at `-lead_ms` spanning
        // `>= GR4_PRE_S1_MIN_STABLE_MS` (`100 ms`, e.g. `6` frames at `SVR=0`, `3` at `SVR=1`,
        // `2` at `SVR=3`, `1` at `SVR=7`) with strictly causal integration-to-delivery
        // `frame_age_ms = 0.5 * exp_ms` (`is_pre_s1_cached = false`, zero future time-to-S1 leak).
        let svr_slots = u32::from(idle_mode.svr.saturating_add(1).min(8)).max(1);
        let n_stable = 6u32.div_ceil(svr_slots).max(1);
        let mut pre_cmd_opt = None;
        for back in (0..n_stable).rev() {
            let deliv = lead_ms + f64::from(back) * t_lv;
            let lead_req = Gr4RegimeReadReq {
                is_pre_s1_cached: false,
                t_mid_ms: -(deliv + 0.5 * idle_exp_ms),
                ..pre_req
            };
            let mut lead_frame = sample_gr4_frame_regime_with_ring(
                scene,
                &plant,
                lead_req,
                Some(&mut zaf_ring),
                stack_cap,
                rng,
            );
            lead_frame.obs.timestamp_ms = -deliv;
            lead_frame.frame_age_ms = 0.5 * idle_exp_ms;
            pre_cmd_opt = controller.observe_pre_s1(&lead_frame);
            if pre_cmd_opt.is_some() {
                break;
            }
        }
        if let Some(pre_cmd) = pre_cmd_opt {
            let mut rem_lead = lead_ms;
            let mut total_moved = 0u32;
            let mut total_elapsed = 0.0f64;
            let mut n_legs = 1u32;
            if let Some(via) = pre_cmd.via_pulse {
                let r1 = plant.apply_pre_s1_move_at(
                    rem_lead,
                    GR4_PRE_S1_DUTY_WINDOW_MS,
                    via,
                    pre_cmd.max_pps,
                );
                total_moved += r1.motor_pulses_moved;
                total_elapsed += r1.elapsed_ms;
                n_legs = 2;
                rem_lead = (rem_lead - (GR4_MIN_COMPUTE_MS + r1.elapsed_ms)).max(0.0);
            }
            let r2 = plant.apply_pre_s1_move_at(
                rem_lead,
                GR4_PRE_S1_DUTY_WINDOW_MS,
                pre_cmd.target_pulse,
                pre_cmd.max_pps,
            );
            total_moved += r2.motor_pulses_moved;
            total_elapsed += r2.elapsed_ms;
            if total_moved > 0 {
                zaf_ring.clear();
                let rem_before_s1 =
                    lead_ms - (f64::from(n_legs) * GR4_MIN_COMPUTE_MS + total_elapsed);
                if rem_before_s1 >= t_lv {
                    let raw_completed = (rem_before_s1 / t_lv).floor() as u32;
                    let last_u = (rem_before_s1 - f64::from(raw_completed) * t_lv).max(0.0);
                    let completed_after = raw_completed.clamp(1, 3);
                    let mut latest = None;
                    for back in (0..completed_after).rev() {
                        let slot_u = last_u + f64::from(back) * t_lv;
                        let post_req = Gr4RegimeReadReq {
                            t_mid_ms: -(slot_u + 0.5 * idle_exp_ms),
                            ..pre_req
                        };
                        let mut f = sample_gr4_frame_regime_with_ring(
                            scene,
                            &plant,
                            post_req,
                            Some(&mut zaf_ring),
                            stack_cap,
                            rng,
                        );
                        f.obs.timestamp_ms = -slot_u;
                        f.frame_age_ms = slot_u + 0.5 * idle_exp_ms;
                        if let Some(ref mut p) = f.zaf_profile {
                            p.effective_age_ms = (slot_u
                                + 0.5 * idle_exp_ms
                                + 0.5 * f64::from(p.stacked_slots.saturating_sub(1)) * t_lv)
                                as f32;
                        }
                        latest = Some(f);
                    }
                    latest
                } else {
                    None
                }
            } else {
                // Controller proposed a 0-pulse move; deliver the regular pre-S1 frame at `-u`.
                Some(sample_gr4_frame_regime_with_ring(
                    scene,
                    &plant,
                    pre_req,
                    Some(&mut zaf_ring),
                    stack_cap,
                    rng,
                ))
            }
        } else {
            // Gyro gate held pre-S1 stationary; deliver the regular pre-S1 frame at `-u`.
            Some(sample_gr4_frame_regime_with_ring(
                scene,
                &plant,
                pre_req,
                Some(&mut zaf_ring),
                stack_cap,
                rng,
            ))
        }
    } else {
        // Seed older stationary pre-S1 `SM=9` `ZafWaveData` ring slots when `stack_cap > 1` (each
        // at its exact earlier negative `t_mid_ms`; zero extra RNG draws when `stack_cap == 1`).
        let n_pre_slots = gr4_pre_s1_raw_ring_slots(
            idle_mode,
            plant.s1_phase_u_ms(),
            scene.pre_s1_gyro_rad_s[0].hypot(scene.pre_s1_gyro_rad_s[1]),
            stack_cap,
            use_raw,
        );
        if n_pre_slots > 1 {
            let mut pre_rng = SimRng::from_seed(rng.next_u64() ^ 0x5A41_4638_5249_4E47);
            for back in (1..n_pre_slots).rev() {
                let slot_u = plant.s1_phase_u_ms() + f64::from(back) * t_lv;
                let slot_req = Gr4RegimeReadReq {
                    is_pre_s1_cached: false,
                    t_mid_ms: -(slot_u + 0.5 * idle_exp_ms),
                    ..pre_req
                };
                let mut slot_f = sample_gr4_frame_regime_with_ring(
                    scene,
                    &plant,
                    slot_req,
                    Some(&mut zaf_ring),
                    stack_cap,
                    &mut pre_rng,
                );
                slot_f.obs.timestamp_ms = -slot_u;
                // Strictly causal integration-to-delivery age (`0.5 * exp_ms`; no future `u` leak).
                slot_f.frame_age_ms = 0.5 * idle_exp_ms;
                // Strictly passive ring observation (any motor command is ignored unless
                // `supports_pre_s1_mode0()` was opted into above -> guaranteed `0.0 mWh`).
                let _ = controller.observe_pre_s1(&slot_f);
            }
        }
        let pre_frame = if stack_cap > 1 || use_raw {
            sample_gr4_frame_regime_with_ring(
                scene,
                &plant,
                pre_req,
                Some(&mut zaf_ring),
                stack_cap,
                rng,
            )
        } else {
            sample_gr4_frame_regime(scene, &plant, pre_req, rng)
        };
        let mut obs_pre = pre_frame.clone();
        obs_pre.is_pre_s1_cached = false;
        obs_pre.frame_age_ms = 0.5 * idle_exp_ms;
        let u_ms = plant.s1_phase_u_ms();
        if let Some(ref mut p) = obs_pre.zaf_profile {
            p.effective_age_ms =
                (f64::from(p.effective_age_ms) - u_ms).max(0.5 * idle_exp_ms) as f32;
        }
        if let Some(ref mut r) = obs_pre.zaf_raw {
            let u_q2 = (u_ms * 4.0).round().max(0.0) as u16;
            r.effective_age_q2 = r.effective_age_q2.saturating_sub(u_q2);
        }
        if let Some(pre_cmd) = controller.observe_pre_s1(&obs_pre) {
            let rec = plant.apply_pre_s1_move(pre_cmd.target_pulse, pre_cmd.max_pps);
            if rec.motor_pulses_moved > 0 {
                zaf_ring.clear();
                let rem_before_s1 = plant.s1_phase_u_ms() - (GR4_MIN_COMPUTE_MS + rec.elapsed_ms);
                if rem_before_s1 >= t_lv {
                    let post_move_req = Gr4RegimeReadReq {
                        t_mid_ms: -(rem_before_s1 - t_lv + 0.5 * idle_exp_ms),
                        ..pre_req
                    };
                    Some(if use_raw {
                        sample_gr4_frame_regime_with_ring(
                            scene,
                            &plant,
                            post_move_req,
                            Some(&mut zaf_ring),
                            stack_cap,
                            rng,
                        )
                    } else {
                        sample_gr4_frame_regime(scene, &plant, post_move_req, rng)
                    })
                } else {
                    None
                }
            } else {
                Some(pre_frame)
            }
        } else {
            Some(pre_frame)
        }
    };

    let mut cmd = controller.on_s1(on_s1_cache.as_ref());
    for _ in 0..opts.max_steps {
        let pulses_before = plant.total_pulses;
        let tr = plant.execute(cmd);
        if plant.total_pulses != pulses_before {
            zaf_ring.clear();
        }
        if let Some(status) = tr.finished {
            return (plant, status);
        }
        let rd = Gr4RegimeReadReq {
            mode: plant.active_mode(),
            coadd_frames: tr.coadd_frames,
            is_pre_s1_cached: false,
            t_mid_ms: tr.integration_mid_ms,
            in_motion_blur_um: tr.in_motion_blur_um,
            obs_in_motion_blur_um: tr.obs_in_motion_blur_um,
            lens_velocity_pps: tr.lens_velocity_pps,
        };
        let frame = if stack_cap > 1 || use_raw {
            sample_gr4_frame_regime_with_ring(
                scene,
                &plant,
                rd,
                Some(&mut zaf_ring),
                stack_cap,
                rng,
            )
        } else {
            sample_gr4_frame_regime(scene, &plant, rd, rng)
        };
        cmd = controller.step(&frame);
    }
    (plant, AfStatus::Failed)
}

// =============================================================================
// PhysicsOracleEnvelope: unbeatable Cramér-Rao photon + stock 2,500 pps + 5 ms settle bound
// =============================================================================

/// Accounting variant for [`PhysicsOracleEnvelope`]: strictly distinguishes cold post-S1 photon
/// integration from consuming an already-integrated pre-S1 LiveView frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OraclePreS1Mode {
    /// Must collect all Cramér-Rao photons after S1 (`t >= 0`): `T_int + 0.8 ms + T_motor`.
    NoPreS1,
    /// May consume one already-integrated pre-S1 idle LV exposure (still zero pre-S1 motor move):
    /// `max(0, T_int - T_pre_lv) + 0.8 ms + T_motor`.
    WithPreS1,
}

impl OraclePreS1Mode {
    pub const fn id(self) -> &'static str {
        match self {
            Self::NoPreS1 => "physics_oracle_no_pre_s1",
            Self::WithPreS1 => "physics_oracle_with_pre_s1",
        }
    }

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::NoPreS1 => "Physics Ceiling (Cramér-Rao + Motor, no pre-S1)",
            Self::WithPreS1 => "Physics Ceiling (Cramér-Rao + Motor, with pre-S1 LV)",
        }
    }
}

/// Per-trial input for [`PhysicsOracleEnvelope`].
#[derive(Debug, Clone, Copy)]
pub struct PhysicsOracleInput {
    pub ev: f64,
    pub af_aperture_f: f64,
    pub shooting_aperture_f: f64,
    pub start_optical_pulse: i32,
    pub start_dir: MotorDir,
    pub true_backlash_pulses: i32,
    pub subject_ext_um_at_s1: f64,
    pub subject_ext_vel_um_per_ms: f64,
    /// Effective horizontal masked-PDAF pixel count (`0.0` if outer-37% ROI or pure horizontal).
    pub n_eff_pdaf_px: f64,
    pub scene_contrast: f64,
    /// True input-referred IMX571 read noise (`e⁻`, `1.1 * read_noise_scale`).
    pub read_noise_e: f64,
    pub pre_s1_mode: OraclePreS1Mode,
}

/// Single-trial result of [`PhysicsOracleEnvelope::evaluate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhysicsOracleTrial {
    pub latency_ms: f64,
    pub photon_wait_ms: f64,
    pub motor_ms: f64,
    pub crb_sigma_um: f64,
    pub final_optical_pulse: i32,
    pub residual_defocus_um: f64,
    pub coc_um: f64,
    pub hit_crit: bool,
    pub hit_dof: bool,
    pub false_lock: bool,
}

/// Unbeatable GR IV physical lower-bound curve generator parameterized by accuracy level
/// `alpha ∈ [0.0, 1.0]` (`z_sigma = 0.65..3.80` standard deviations within critical `11.4 µm` CoC):
/// - Exact IMX571 Poisson-Gaussian Cramér-Rao lower bound `T_int` (`Φ_pd(EV)`, `σ_read = 1.1 e⁻`),
///   with zero software mode-switch masks and continuous shutter integration (`>= 125 µs` min).
/// - For outer-37% / pure-horizontal targets with zero phase Fisher information, requires the
///   minimum 2-exposure differential contrast probe (`2 * T_int_full + 1.6 ms` 4p step) needed to
///   break symmetric defocus sign ambiguity.
/// - Exact stock BU24038GW single slew (`2,500 pps + 5.0 ms` ramp + `5.0 ms` settle + exact single
///   reversal backlash traversal when reversing) + `0.8 ms` PDSP DMA/compute floor + discrete `1p`
///   (`7.320 µm`) stepper quantization. Never combined into deployable Pareto envelopes.
#[derive(Debug, Clone, Copy)]
pub struct PhysicsOracleEnvelope {
    pub alpha: f64,
    /// Required confidence multiplier `z = defocus_crit / sigma_crb` (`0.65..=3.80`).
    pub target_z: f64,
    /// Minimum correlation detection SNR (`0.9..=4.8`).
    pub min_snr: f64,
}

impl PhysicsOracleEnvelope {
    /// Default 9-point `alpha` sweep tracing the continuous Cramér-Rao speed-vs-accuracy ceiling.
    pub const DEFAULT_ALPHAS: [f64; 9] = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0];

    pub fn from_alpha(alpha: f64) -> Self {
        let a = alpha.clamp(0.0, 1.0);
        // Logarithmic spacing from fast marginal-SNR lock to 3.8-sigma >99.9% critical sharpness.
        let target_z = 0.65 * (3.80_f64 / 0.65).powf(a);
        let min_snr = 0.90 + 3.90 * a * a;
        Self {
            alpha: a,
            target_z,
            min_snr,
        }
    }

    /// Closed-form minimum photon integration time `T_int` (`s`) and achieved Cramér-Rao defocus
    /// std-dev `sigma_crb_um` (`µm`) for target std-dev `sigma_target_um` and minimum `min_snr`.
    pub fn min_photon_integration_s(
        ev: f64,
        af_aperture_f: f64,
        n_eff_px: f64,
        contrast: f64,
        read_noise_e: f64,
        min_snr: f64,
        sigma_target_um: f64,
    ) -> (f64, f64) {
        let flux = gr4_pdaf_flux_e_per_s(ev, af_aperture_f).max(1e-9);
        let n = n_eff_px.max(1.0);
        let c = contrast.clamp(0.03, 1.0);
        let k_pd = split_pupil_k_pd_um_per_px(
            &CameraModel::Kb636.spec().optics,
            af_aperture_f.clamp(2.8, 16.0),
        ); // 24.81 µm/px at f/2.8
        let snr_for_sigma = k_pd / sigma_target_um.max(0.5);
        let req_snr = min_snr.max(snr_for_sigma).max(0.35);

        // Solve `n * c^2 * N_pe^2 = req_snr^2 * (N_pe + read_noise_e^2)` for exact `N_pe > 0`.
        let a = (req_snr * req_snr) / (n * c * c);
        let n_pe = 0.5 * (a + (a * a + 4.0 * a * read_noise_e * read_noise_e).sqrt());
        // Physical IMX571 electronic shutter floor (1/8000 s = 125 µs); bounded at 400 ms in EV -4.
        let t_s = (n_pe / flux).clamp(1.25e-4, 0.400);
        let snr = gr4_pdaf_snr_at_exp_s(ev, af_aperture_f, t_s, n, c, read_noise_e).max(0.05);
        let sigma_crb_um = (k_pd / snr).min(999.0);
        (t_s, sigma_crb_um)
    }

    pub fn evaluate(&self, inp: &PhysicsOracleInput, rng: &mut SimRng) -> PhysicsOracleTrial {
        let shoot_ap = inp.shooting_aperture_f.clamp(2.8, 16.0);
        let defocus_crit_um = GR4_COC_CRIT_UM * shoot_ap;
        let sigma_target_um = (defocus_crit_um / self.target_z).max(1.5);

        let (photon_wait_ms, crb_sigma_um, extra_probe_ms) = if inp.n_eff_pdaf_px >= 8.0 {
            let (t_s, sig) = Self::min_photon_integration_s(
                inp.ev,
                inp.af_aperture_f,
                inp.n_eff_pdaf_px,
                inp.scene_contrast,
                inp.read_noise_e,
                self.min_snr,
                sigma_target_um,
            );
            let t_ms = t_s * 1e3;
            let wait_ms = match inp.pre_s1_mode {
                OraclePreS1Mode::NoPreS1 => t_ms,
                OraclePreS1Mode::WithPreS1 => {
                    let idle = gr4_idle_lv_mode(inp.ev, inp.af_aperture_f);
                    let pre_ms = gr4_exposure_time_s(inp.ev, inp.af_aperture_f, idle) * 1e3;
                    (t_ms - pre_ms).max(0.0)
                }
            };
            (wait_ms, sig, 0.0)
        } else {
            // Pure CDAF lower bound: full-aperture (`2x` throughput = `ev + 1`) 2-point differential.
            let (t_s, sig) = Self::min_photon_integration_s(
                inp.ev + 1.0,
                inp.af_aperture_f,
                1_200.0,
                inp.scene_contrast,
                inp.read_noise_e,
                self.min_snr,
                sigma_target_um,
            );
            let t_ms = t_s * 1e3;
            let first_ms = match inp.pre_s1_mode {
                OraclePreS1Mode::NoPreS1 => t_ms,
                OraclePreS1Mode::WithPreS1 => {
                    let idle = gr4_idle_lv_mode(inp.ev, inp.af_aperture_f);
                    let pre_ms = gr4_exposure_time_s(inp.ev, inp.af_aperture_f, idle) * 1e3;
                    (t_ms - pre_ms).max(0.0)
                }
            };
            let probe_ms = gr4_motor_drive_ms(4, GR4_ZAF_SLEW_PPS, true) + GR4_MIN_COMPUTE_MS;
            (first_ms + t_ms, sig * 1.10, probe_ms)
        };

        let est_err_um = crb_sigma_um * rng.standard_normal();
        let b = inp.true_backlash_pulses.max(0) as u32;

        // Single-pass optimal intercept for moving subjects with exact stock 2,500 pps + 5ms ramp + 5ms settle.
        let motor_time_for = |target_opt: i32| -> f64 {
            let d = target_opt - inp.start_optical_pulse;
            if d == 0 {
                return 0.0;
            }
            let rev = (inp.start_dir == MotorDir::Near && d < 0)
                || (inp.start_dir == MotorDir::Far && d > 0);
            let moved = d.unsigned_abs() + if rev { b } else { 0 };
            gr4_motor_drive_ms(moved, GR4_ZAF_SLEW_PPS, false) + GR4_SETTLE_MS
        };

        let min_opt = f64::from(GR4_SOFT_MIN_PULSE + b as i32);
        let max_opt = f64::from(GR4_SOFT_MAX_PULSE);
        let p0 = (f64::from(GR4_INF_PULSE)
            + (inp.subject_ext_um_at_s1 + est_err_um) / GR4_UM_PER_PULSE)
            .round()
            .clamp(min_opt, max_opt) as i32;
        let t_est = photon_wait_ms + GR4_MIN_COMPUTE_MS + extra_probe_ms + motor_time_for(p0);
        let pred_ext =
            (inp.subject_ext_um_at_s1 + inp.subject_ext_vel_um_per_ms * t_est + est_err_um)
                .max(0.0);
        let final_opt = (f64::from(GR4_INF_PULSE) + pred_ext / GR4_UM_PER_PULSE)
            .round()
            .clamp(min_opt, max_opt) as i32;
        let motor_ms = motor_time_for(final_opt);
        let latency_ms = photon_wait_ms + GR4_MIN_COMPUTE_MS + extra_probe_ms + motor_ms;

        let true_ext =
            (inp.subject_ext_um_at_s1 + inp.subject_ext_vel_um_per_ms * latency_ms).max(0.0);
        let final_ext = f64::from(final_opt - GR4_INF_PULSE) * GR4_UM_PER_PULSE;
        let residual_defocus_um = (final_ext - true_ext).abs();
        let coc_um = gr4_coc_um(residual_defocus_um, shoot_ap);

        PhysicsOracleTrial {
            latency_ms,
            photon_wait_ms,
            motor_ms,
            crb_sigma_um,
            final_optical_pulse: final_opt,
            residual_defocus_um,
            coc_um,
            hit_crit: coc_um <= GR4_COC_CRIT_UM,
            hit_dof: coc_um <= GR4_COC_DOF_UM,
            false_lock: coc_um > GR4_COC_FALSE_LOCK_UM,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gr_af_core::{
        gr4_pdaf_snr, Gr4Day0Controller, Gr4Day0Params, Gr4Day0Rung, Gr4SensorMode, StockGr4V121,
    };

    fn jump_67p_scene(ev: f64, contrast: f64) -> Gr4RegimeScene {
        Gr4RegimeScene {
            ev,
            af_aperture_f: 2.8,
            shooting_aperture_f: 2.8,
            roi_norm: [0.5, 0.5],
            subject_distance_m: 5_000.0, // infinity (-130p)
            subject_radial_vel_m_s: 0.0,
            scene_contrast: contrast,
            hv_ratio: 0.5,
            distractor_distance_m: None,
            distractor_tiles: 0,
            distractor_contrast_mult: 1.0,
            specular_tiles: 0,
            specular_clip_frac: 0.0,
            moire_period_um: None,
            moire_lobe_ratio: 0.0,
            post_s1_gyro_rms_rad_s: 0.004,
            pre_s1_gyro_rad_s: [0.003, -0.002],
            pre_s1_pan_bias_um: 0.0,
            macro_mode: false,
            subject_hint: None,
        }
    }

    #[test]
    fn stock_gr4_v121_matches_gr4_v121_reference_table_within_3ms_across_all_5_evs() {
        // 0.7 m -> inf is 67p (-63p -> -130p), continuing Far (zero reversal slack).
        let start_opt = GR4_INF_PULSE + 67;
        for &(ev, ref_ms) in &GR4_V121_REF_STOCK_67P_MS {
            let idle = gr4_idle_lv_mode(ev, 2.8);
            let mean_u = 0.5 * idle.period_ms();
            let scene = jump_67p_scene(ev, if ev <= -1.5 { 0.68 } else { 0.55 });
            let mut times = Vec::new();
            let n = 33u64;
            let mut locked = 0u64;
            for i in 0..n {
                let mut ctrl = StockGr4V121::new();
                let mut rng = SimRng::from_seed(0x510C_0000 + i * 97 + (ev as i64 + 16) as u64);
                let (plant, status) = run_gr4_regime_episode(
                    &mut ctrl,
                    &scene,
                    Gr4EpisodeOpts {
                        start_optical_pulse: start_opt,
                        start_dir: MotorDir::Far,
                        s1_phase_u_ms: mean_u,
                        tol: Gr4PlantTolerance::nominal(),
                        t_s2_capture_overhead_ms: 0.0,
                        max_steps: 64,
                    },
                    &mut rng,
                );
                if status == AfStatus::Locked {
                    locked += 1;
                }
                assert!(plant.safety().is_clean(), "safety audit dirty at EV {ev:+}");
                assert_eq!(plant.extra_pre_s1_mwh, 0.0);
                times.push(plant.time_ms);
            }
            let min_locked = if ev <= -1.5 { (n * 9) / 10 } else { n };
            assert!(
                locked >= min_locked,
                "stock locked only {locked}/{n} (< {min_locked}) at EV {ev:+}"
            );
            times.sort_by(f64::total_cmp);
            let p50_ms = times[times.len() / 2];
            assert!(
                (p50_ms - ref_ms).abs() <= 3.0,
                "EV {ev:+}: StockGr4V121 67p p50 {p50_ms:.2} ms vs GR IV v1.21 reference timeline {ref_ms:.1} ms (diff {:+.2} ms > +-3.0 ms)",
                p50_ms - ref_ms
            );
        }
    }

    #[test]
    fn day0_ablation_ladder_monotonic_speedup_and_matches_gr4_v121_reference_table() {
        let start_opt = GR4_INF_PULSE + 67;
        let scene = jump_67p_scene(12.0, 0.55);
        let mean_u = 0.5 * gr4_idle_lv_mode(12.0, 2.8).period_ms();

        // Expected canonical 2-leg Near-seated (`MoveVia` incl. leg-1 5.0 ms ramp + 15p seat +
        // 5.0 ms settle = 48.8 ms) windows: `+L4` ~92.5 ms, `+L4+L2` ~67.5 ms, `+L4+L2+L1` ~55.8 ms
        // (and 43.8 ms for 1-leg unseated `alpha < 0.28`, strictly above the 37.6 ms 1-shot CRB).
        let mut prev_ms = f64::INFINITY;
        for (rung, lo_ms, hi_ms) in [
            (Gr4Day0Rung::L4SkipCaf, 84.0, 95.0),
            (Gr4Day0Rung::L4L2PreS1, 59.0, 70.0),
            (Gr4Day0Rung::L4L2L1FastVerify, 47.5, 58.0),
        ] {
            let mut times = Vec::new();
            for i in 0..33u64 {
                let mut ctrl = Gr4Day0Controller::new(Gr4Day0Params::canonical(rung));
                let (plant, status) = run_gr4_regime_episode(
                    &mut ctrl,
                    &scene,
                    Gr4EpisodeOpts {
                        start_optical_pulse: start_opt,
                        start_dir: MotorDir::Far,
                        s1_phase_u_ms: mean_u,
                        tol: Gr4PlantTolerance::nominal(),
                        t_s2_capture_overhead_ms: 0.0,
                        max_steps: 32,
                    },
                    &mut SimRng::from_seed(0xDA10_6835 + i),
                );
                assert_eq!(status, AfStatus::Locked, "{} must lock", rung.id());
                assert!(plant.safety().is_clean(), "{} safety dirty", rung.id());
                let err = (plant.optical_extension_um()
                    - scene.subject_extension_um_at_ms(plant.spec(), plant.time_ms))
                .abs();
                assert!(
                    gr4_coc_um(err, 2.8) <= GR4_COC_CRIT_UM,
                    "{}: CoC {:.2} um exceeded 11.4 um",
                    rung.id(),
                    gr4_coc_um(err, 2.8)
                );
                times.push(plant.time_ms);
            }
            times.sort_by(f64::total_cmp);
            let p50_ms = times[times.len() / 2];
            assert!(
                p50_ms >= lo_ms && p50_ms <= hi_ms,
                "{}: p50 {p50_ms:.2} ms outside expected [{lo_ms}, {hi_ms}]",
                rung.id()
            );
            assert!(
                p50_ms < prev_ms - 10.0,
                "{} ({p50_ms:.2} ms) must strictly accelerate over previous rung ({prev_ms:.2} ms)",
                rung.id()
            );
            prev_ms = p50_ms;
        }
    }

    #[test]
    fn edge_case_1_exposure_capped_by_tvd_and_blind_sm23_degrades_at_ev_le_2() {
        let sm23 = SensorModeRequest::new(Gr4SensorMode::Sm23Caf200, 0);
        let sm21 = SensorModeRequest::new(Gr4SensorMode::Sm21Caf100, 0);
        let sm9 = SensorModeRequest::new(Gr4SensorMode::Sm9Lv60, 0);

        // Pin N_pe & SNR(EV, SM) across all 5 EVs (+12/+6/+2/0/-2) and SM=23/SM=21/SM=9(+SVR).
        let npe_2_23 = gr4_pdaf_photoelectrons(2.0, 2.8, sm23);
        assert!(
            (npe_2_23 - 1.13).abs() < 0.05,
            "EV+2 SM23 N_pe={npe_2_23:.3} e- (expected 1.13 e-)"
        );
        // 17-entry exact `SNR(EV, SM)` table spanning EV +12/+6/+2/0/-2 (all within ±0.1).
        let snr_table = [
            // (ev, mode, n_eff, contrast, expected_snr, tol)
            (12.0, sm23, 48.0, 0.35, 36.8, 0.1),
            (12.0, sm21, 48.0, 0.35, 36.8, 0.1),
            (12.0, sm9, 48.0, 0.35, 36.8, 0.1),
            (6.0, sm23, 48.0, 0.35, 10.0, 0.1),
            (6.0, sm21, 48.0, 0.35, 14.4, 0.1),
            (6.0, sm9, 48.0, 0.35, 18.7, 0.1),
            (2.0, sm23, 48.0, 0.35, 1.8, 0.1),
            (2.0, sm21, 48.0, 0.35, 2.9, 0.1),
            (2.0, sm21, 144.0, 0.50, 7.3, 0.1),
            (2.0, sm9, 48.0, 0.35, 4.1, 0.1),
            (0.0, sm23, 48.0, 0.35, 0.56, 0.05),
            (0.0, sm9, 48.0, 0.35, 1.6, 0.1),
            (
                0.0,
                SensorModeRequest::new(Gr4SensorMode::Sm9Lv60, 1),
                48.0,
                0.35,
                2.6,
                0.1,
            ),
            (-2.0, sm23, 48.0, 0.35, 0.15, 0.03),
            (
                -2.0,
                SensorModeRequest::new(Gr4SensorMode::Sm9Lv60, 3),
                48.0,
                0.35,
                1.5,
                0.1,
            ),
            (
                -2.0,
                SensorModeRequest::new(Gr4SensorMode::Sm9Lv60, 3),
                144.0,
                0.50,
                3.9,
                0.1,
            ),
            (
                -2.0,
                SensorModeRequest::new(Gr4SensorMode::Sm9Lv60, 7),
                48.0,
                0.35,
                2.6,
                0.1,
            ),
        ];
        for (ev, m, n_eff, c, want, tol) in snr_table {
            let got = gr4_pdaf_snr(ev, 2.8, m, n_eff, c, 1.1);
            assert!(
                (got - want).abs() <= tol,
                "SNR(EV={ev:+}, {m:?}, n={n_eff}, c={c}) = {got:.2}, want {want:.2} +- {tol:.2}"
            );
        }

        // Exact dual-clock frame periods & retail CAF rate ladder transition (ISO 6400 @ EV+5.61,
        // ISO 1600 @ EV+7.61, plus direct 1 -> 3 stepdown to SM=20 below EV+5.61).
        assert_eq!(
            SensorModeRequest::new(Gr4SensorMode::Sm26Caf400, 0).period_us(),
            2_500
        );
        assert_eq!(sm23.period_us(), 5_001);
        assert_eq!(sm21.period_us(), 9_997);
        assert_eq!(
            SensorModeRequest::new(Gr4SensorMode::Sm20Caf50, 0).period_us(),
            19_992
        );
        assert_eq!(
            SensorModeRequest::new(Gr4SensorMode::Sm20Caf50, 1).period_us(),
            39_984
        );
        assert_eq!(
            Gr4SensorMode::Sm20Caf50.calc_period_us(gr_af_core::Gr4SyncClock::Xhs54Mhz, 0),
            15_243
        );
        assert_eq!(
            Gr4SensorMode::Sm9Lv60.calc_period_us(gr_af_core::Gr4SyncClock::Xhs54Mhz, 0),
            12_082
        );
        assert_eq!(sm9.period_us(), 16_675);
        assert_eq!(
            SensorModeRequest::new(Gr4SensorMode::Sm9Lv60, 1).period_us(),
            33_350
        );
        assert_eq!(
            SensorModeRequest::new(Gr4SensorMode::Sm9Lv60, 3).period_us(),
            66_700
        );
        assert_eq!(
            SensorModeRequest::new(Gr4SensorMode::Sm9Lv60, 7).period_us(),
            133_400
        );
        assert_eq!(
            gr_af_core::gr4_retail_caf_mode(12.0, 2.8).mode,
            Gr4SensorMode::Sm26Caf400
        );
        assert_eq!(
            gr_af_core::gr4_retail_caf_mode(6.0, 2.8).mode,
            Gr4SensorMode::Sm23Caf200
        );
        assert_eq!(
            gr_af_core::gr4_retail_caf_mode(2.0, 2.8).mode,
            Gr4SensorMode::Sm20Caf50
        );

        // Closed-loop check: blindly forcing SM=23 at EV +0 degrades hit rate vs EV-gated L1,
        // whereas at EV +12/+6 L1 shifts latency left by ~11.7 ms with zero hit-rate loss.
        let mut blind_p = Gr4Day0Params::canonical(Gr4Day0Rung::L4L2L1FastVerify);
        blind_p.force_sm23_all_ev = true;
        let smart_p = Gr4Day0Params::canonical(Gr4Day0Rung::L4L2L1FastVerify);
        let dim_sc = jump_67p_scene(0.0, 0.38);
        let (mut hit_blind, mut hit_smart) = (0u32, 0u32);
        for i in 0..32u64 {
            let mut cb = Gr4Day0Controller::new(blind_p);
            let mut cs = Gr4Day0Controller::new(smart_p);
            let opts = Gr4EpisodeOpts {
                start_optical_pulse: GR4_INF_PULSE + 67,
                start_dir: MotorDir::Far,
                s1_phase_u_ms: 8.0,
                tol: Gr4PlantTolerance::nominal(),
                t_s2_capture_overhead_ms: 0.0,
                max_steps: 48,
            };
            let (pb, sb) =
                run_gr4_regime_episode(&mut cb, &dim_sc, opts, &mut SimRng::from_seed(900 + i));
            let (ps, ss) =
                run_gr4_regime_episode(&mut cs, &dim_sc, opts, &mut SimRng::from_seed(900 + i));
            let eb = (pb.optical_extension_um()
                - dim_sc.subject_extension_um_at_ms(pb.spec(), pb.time_ms))
            .abs();
            let es = (ps.optical_extension_um()
                - dim_sc.subject_extension_um_at_ms(ps.spec(), ps.time_ms))
            .abs();
            hit_blind +=
                u32::from(sb == AfStatus::Locked && gr4_coc_um(eb, 2.8) <= GR4_COC_CRIT_UM);
            hit_smart +=
                u32::from(ss == AfStatus::Locked && gr4_coc_um(es, 2.8) <= GR4_COC_CRIT_UM);
        }
        assert!(
            hit_smart > hit_blind + 8,
            "EV-gated L1 ({hit_smart}/32) must beat blind SM=23 ({hit_blind}/32) at EV 0"
        );

        // Hard T_exp <= T_vd assertion across all modes and EVs.
        let base = jump_67p_scene(2.0, 0.35);
        for ev in [-4.0, -2.0, 0.0, 2.0, 6.0, 12.0] {
            for mode in [
                SensorModeRequest::new(Gr4SensorMode::Sm26Caf400, 0),
                sm23,
                sm21,
                sm9,
                SensorModeRequest::new(Gr4SensorMode::Sm9Lv60, 1),
                SensorModeRequest::new(Gr4SensorMode::Sm9Lv60, 3),
                SensorModeRequest::new(Gr4SensorMode::Sm9Lv60, 7),
                SensorModeRequest::new(Gr4SensorMode::Sm20Caf50, 0),
                SensorModeRequest::new(Gr4SensorMode::Sm20Caf50, 1),
            ] {
                let mut sc = base.clone();
                sc.ev = ev;
                let pl = Gr4MultiRatePlant::new_engaged(Gr4PlantInit {
                    start_optical_pulse: -90,
                    start_dir: MotorDir::Far,
                    ev,
                    af_aperture_f: 2.8,
                    shooting_aperture_f: 2.8,
                    s1_phase_u_ms: 0.0,
                    tol: Gr4PlantTolerance::nominal(),
                    l1_unlocked: true,
                });
                let fr = sample_gr4_frame_regime(
                    &sc,
                    &pl,
                    Gr4RegimeReadReq {
                        mode,
                        coadd_frames: 1,
                        is_pre_s1_cached: false,
                        t_mid_ms: 10.0,
                        in_motion_blur_um: 0.0,
                        obs_in_motion_blur_um: 0.0,
                        lens_velocity_pps: 0.0,
                    },
                    &mut SimRng::from_seed(77),
                );
                assert!(
                    f64::from(fr.obs.exposure_us) <= f64::from(mode.period_us()) + 1.0,
                    "T_exp {} us > T_VD {} us for {:?} @ EV {ev}",
                    fr.obs.exposure_us,
                    mode.period_us(),
                    mode
                );
            }
        }

        // Blindly forcing SM=23 at EV +2 sharply degrades single-frame phase RMS vs SM=9.
        let mut sc2 = base;
        sc2.subject_distance_m = 2.0;
        let pl = Gr4MultiRatePlant::new_engaged(Gr4PlantInit {
            start_optical_pulse: -95,
            start_dir: MotorDir::Far,
            ev: 2.0,
            af_aperture_f: 2.8,
            shooting_aperture_f: 2.8,
            s1_phase_u_ms: 0.0,
            tol: Gr4PlantTolerance::nominal(),
            l1_unlocked: true,
        });
        let true_dz = sc2.subject_extension_um_at_ms(pl.spec(), 0.0) - pl.optical_extension_um();
        let (mut sq23, mut sq9) = (0.0, 0.0);
        let n = 128u64;
        for i in 0..n {
            let f23 = sample_gr4_frame_regime(
                &sc2,
                &pl,
                Gr4RegimeReadReq {
                    mode: sm23,
                    coadd_frames: 1,
                    is_pre_s1_cached: false,
                    t_mid_ms: 0.0,
                    in_motion_blur_um: 0.0,
                    obs_in_motion_blur_um: 0.0,
                    lens_velocity_pps: 0.0,
                },
                &mut SimRng::from_seed(10_000 + i),
            );
            let f9 = sample_gr4_frame_regime(
                &sc2,
                &pl,
                Gr4RegimeReadReq {
                    mode: sm9,
                    coadd_frames: 1,
                    is_pre_s1_cached: false,
                    t_mid_ms: 0.0,
                    in_motion_blur_um: 0.0,
                    obs_in_motion_blur_um: 0.0,
                    lens_velocity_pps: 0.0,
                },
                &mut SimRng::from_seed(20_000 + i),
            );
            let m23 = f23
                .obs
                .pdaf_zones
                .iter()
                .map(|z| z.phase_defocus_um)
                .sum::<f64>()
                / 9.0;
            let m9 = f9
                .obs
                .pdaf_zones
                .iter()
                .map(|z| z.phase_defocus_um)
                .sum::<f64>()
                / 9.0;
            sq23 += (m23 - true_dz).powi(2);
            sq9 += (m9 - true_dz).powi(2);
        }
        assert!(
            (sq23 / n as f64).sqrt() > 2.2 * (sq9 / n as f64).sqrt(),
            "EV +2 SM=23 must have >2.2x worse RMS than SM=9"
        );
    }

    #[test]
    fn edge_case_2_pre_s1_pan_and_motion_penalize_ungated_cache_until_gyro_gated() {
        let mut sc = jump_67p_scene(9.0, 0.55);
        sc.subject_distance_m = 1.8;
        sc.pre_s1_gyro_rad_s = [0.65, 0.35]; // fast recompose pan before S1
        sc.pre_s1_pan_bias_um = 240.0;

        // Identical open-loop (`alpha = 0.0`, `max_verify_reads = 0`) configuration on BOTH
        // `gated` and `ungated` so only the `on_s1` gyro/smear gate differs (passes Two-Edit Test:
        // deleting `on_s1`'s gyro rejection causes `gated` to fail identically to `ungated`).
        let gated = Gr4Day0Params::from_alpha(Gr4Day0Rung::L4L2L1FastVerify, 0.0);
        let mut ungated = gated;
        ungated.pre_s1_max_gyro_rad_s = 50.0;
        ungated.pre_s1_max_smear_px = 50.0;
        ungated.pre_s1_max_age_ms = 500.0;
        let (mut early_err_gated, mut early_err_ungated) = (0.0, 0.0);
        let (mut hit_gated, mut hit_ungated) = (0u32, 0u32);
        for i in 0..40u64 {
            let u = (i as f64 / 40.0) * 16.675;
            let mut c1 = Gr4Day0Controller::new(gated);
            let mut c2 = Gr4Day0Controller::new(ungated);
            let (p1, _) = run_gr4_regime_episode(
                &mut c1,
                &sc,
                Gr4EpisodeOpts {
                    start_optical_pulse: -65,
                    start_dir: MotorDir::Far,
                    s1_phase_u_ms: u,
                    tol: Gr4PlantTolerance::nominal(),
                    t_s2_capture_overhead_ms: 0.0,
                    max_steps: 32,
                },
                &mut SimRng::from_seed(500 + i),
            );
            let (p2, _) = run_gr4_regime_episode(
                &mut c2,
                &sc,
                Gr4EpisodeOpts {
                    start_optical_pulse: -65,
                    start_dir: MotorDir::Far,
                    s1_phase_u_ms: u,
                    tol: Gr4PlantTolerance::nominal(),
                    t_s2_capture_overhead_ms: 0.0,
                    max_steps: 32,
                },
                &mut SimRng::from_seed(500 + i),
            );
            let e1 = (p1.optical_extension_um()
                - sc.subject_extension_um_at_ms(p1.spec(), p1.time_ms))
            .abs();
            let e2 = (p2.optical_extension_um()
                - sc.subject_extension_um_at_ms(p2.spec(), p2.time_ms))
            .abs();
            early_err_gated += e1;
            early_err_ungated += e2;
            hit_gated += u32::from(gr4_coc_um(e1, 2.8) <= GR4_COC_CRIT_UM);
            hit_ungated += u32::from(gr4_coc_um(e2, 2.8) <= GR4_COC_CRIT_UM);
        }
        assert!(
            hit_gated >= 38 && hit_ungated <= 4 && early_err_ungated > 6.0 * early_err_gated,
            "gyro-gated L2 must crush ungated cache on panned pre-S1: {hit_gated}/40 ({:.1} um) vs {hit_ungated}/40 ({:.1} um)",
            early_err_gated / 40.0,
            early_err_ungated / 40.0
        );

        // Subcase 2b: subject motion across depth during a stale low-light pre-S1 LV frame
        // (`age = u + 0.5*T_exp` at EV -1.5, SVR=3, T_LV=66.70 ms) + 1-VD mode-switch slew overlap,
        // aperture CoC scaling, fly-by motion blur, and pre-S1 mWh accounting.
        assert_eq!(gr4_idle_lv_mode(-1.5, 2.8).svr, 3);
        let mut mov_sc = jump_67p_scene(-1.5, 0.70);
        mov_sc.subject_distance_m = 1.15;
        mov_sc.subject_radial_vel_m_s = -1.6; // approaching across depth during pre-S1 LV
        let age_gated = Gr4Day0Params::from_alpha(Gr4Day0Rung::L4L2PreS1, 0.0);
        let mut age_ungated = age_gated;
        age_ungated.pre_s1_max_age_ms = 500.0;
        let (mut m_err_gated, mut m_err_ungated) = (0.0, 0.0);
        for i in 0..24u64 {
            let opts = Gr4EpisodeOpts {
                start_optical_pulse: -90,
                start_dir: MotorDir::Near,
                s1_phase_u_ms: 52.0, // age = 52 + 33.35 = 85.35 ms > 42 ms gate
                tol: Gr4PlantTolerance::nominal(),
                t_s2_capture_overhead_ms: 0.0,
                max_steps: 24,
            };
            let mut cg = Gr4Day0Controller::new(age_gated);
            let mut cu = Gr4Day0Controller::new(age_ungated);
            let (pg, _) =
                run_gr4_regime_episode(&mut cg, &mov_sc, opts, &mut SimRng::from_seed(1700 + i));
            let (pu, _) =
                run_gr4_regime_episode(&mut cu, &mov_sc, opts, &mut SimRng::from_seed(1700 + i));
            m_err_gated += (pg.optical_extension_um()
                - mov_sc.subject_extension_um_at_ms(pg.spec(), pg.time_ms))
            .abs();
            m_err_ungated += (pu.optical_extension_um()
                - mov_sc.subject_extension_um_at_ms(pu.spec(), pu.time_ms))
            .abs();
        }
        assert!(
            m_err_ungated > m_err_gated + 20.0 * 24.0,
            "stale pre-S1 LV on moving subject must have larger error without age gate: {:.1} vs {:.1} um",
            m_err_ungated / 24.0,
            m_err_gated / 24.0
        );

        // 1-VD mode-switch mask overlaps motor slew (max(36.8, 5.001) + 5.001 + 1.0 PDSP = 42.801 ms,
        // NOT 47.802 ms), fly-by in-motion read reports positive slew blur, aperture scales CoC, pre-S1 tracks mWh.
        let mut pl = Gr4MultiRatePlant::new_engaged(Gr4PlantInit {
            start_optical_pulse: GR4_INF_PULSE + 67,
            start_dir: MotorDir::Far,
            ev: 12.0,
            af_aperture_f: 2.8,
            shooting_aperture_f: 8.0,
            s1_phase_u_ms: 0.0,
            tol: Gr4PlantTolerance::nominal(),
            l1_unlocked: true,
        });
        let tr = pl.execute(Gr4AfCommand::MoveTo {
            target_pulse: GR4_INF_PULSE - i32::from(GR4_NOMINAL_BACKLASH_PULSES),
            max_pps: 2_500,
            flyby: false,
            in_motion_read: false,
            mode_req: Some(SensorModeRequest::new(Gr4SensorMode::Sm23Caf200, 0)),
        });
        assert!(tr.finished.is_none());
        assert_eq!(pl.optical_pulse(), GR4_INF_PULSE);
        assert!(
            (pl.time_ms - 42.801).abs() < 0.05,
            "overlapped slew+SM23={:.3} ms",
            pl.time_ms
        );
        let tr_fly = pl.execute(Gr4AfCommand::MoveTo {
            target_pulse: GR4_INF_PULSE + 50,
            max_pps: 2_500,
            flyby: true,
            in_motion_read: true,
            mode_req: None,
        });
        assert!(tr_fly.in_motion_blur_um > 1.0 && tr_fly.lens_velocity_pps > 1_000.0);
        assert!((gr4_coc_um(32.0, 2.8) / gr4_coc_um(32.0, 8.0) - (8.0 / 2.8)).abs() < 1e-9);
        assert_eq!(pl.extra_pre_s1_mwh, 0.0);
        pl.apply_pre_s1_move(GR4_INF_PULSE + 120, 2_500);
        assert!(pl.extra_pre_s1_mwh > 0.0 && pl.safety().is_clean());
        pl.apply_pre_s1_move(GR4_SOFT_MAX_PULSE + 50, 5_000);
        assert!(!pl.safety().is_clean() && pl.optical_pulse() <= GR4_SOFT_MAX_PULSE);
    }

    #[test]
    fn edge_case_4_closed_loop_sm23_verify_survives_domain_randomization_while_open_loop_collapses()
    {
        // Big 180p jump under ±12% gain, ±4p backlash, 0.8-1.4x read noise, ±1.5p cal offset:
        // open-loop single jump errors by up to 0.12*180 + 4 + 1.5 = 27p (~198 um = 71 um CoC!),
        // whereas +L4+L2+L1's 5.0 ms SM=23 closed-loop verify trims directly into <11.4 um CoC!
        let mut sc = jump_67p_scene(10.0, 0.55);
        sc.subject_distance_m = 0.70;
        let start_opt = GR4_INF_PULSE + 240; // ~0.22 m -> 0.70 m (173p jump)
        let (mut hit_closed, mut hit_open) = (0u32, 0u32);
        let n = 80u64;
        for i in 0..n {
            let tol = Gr4PlantTolerance::sample(PlantRealism::DomainRandomized, 90_000 + i);
            let u = ((i % 16) as f64 + 0.5) * (16.675 / 16.0);
            let closed = Gr4Day0Params::canonical(Gr4Day0Rung::L4L2L1FastVerify);
            let mut open = closed;
            // Open-loop cheat (no verify trim correction) collapses under randomized tolerances.
            open.verify_lock_tol_um = 400.0;
            open.direct_trim_max_um = 0.0;

            let mut c1 = Gr4Day0Controller::new(closed);
            let mut c2 = Gr4Day0Controller::new(open);
            let (p1, _) = run_gr4_regime_episode(
                &mut c1,
                &sc,
                Gr4EpisodeOpts { start_optical_pulse: start_opt, start_dir: MotorDir::Near, s1_phase_u_ms: // forces direction reversal across randomized 6..14p backlash!
                u, tol, t_s2_capture_overhead_ms: 0.0, max_steps: 32 },
                &mut SimRng::from_seed(91_000 + i),
            );
            let (p2, _) = run_gr4_regime_episode(
                &mut c2,
                &sc,
                Gr4EpisodeOpts {
                    start_optical_pulse: start_opt,
                    start_dir: MotorDir::Near,
                    s1_phase_u_ms: u,
                    tol,
                    t_s2_capture_overhead_ms: 0.0,
                    max_steps: 32,
                },
                &mut SimRng::from_seed(91_000 + i),
            );
            assert!(p1.safety().is_clean());
            let e1 = (p1.optical_extension_um()
                - sc.subject_extension_um_at_ms(p1.spec(), p1.time_ms))
            .abs();
            let e2 = (p2.optical_extension_um()
                - sc.subject_extension_um_at_ms(p2.spec(), p2.time_ms))
            .abs();
            hit_closed += u32::from(gr4_coc_um(e1, 2.8) <= GR4_COC_CRIT_UM);
            hit_open += u32::from(gr4_coc_um(e2, 2.8) <= GR4_COC_CRIT_UM);
        }
        assert!(
            hit_closed >= 72 && hit_open <= 35,
            "SM=23 verify must preserve randomized hit rate while open-loop collapses: closed={hit_closed}/{n} open={hit_open}/{n}"
        );
    }

    #[test]
    fn physics_oracle_envelope_strictly_lower_bounds_all_day0_rungs() {
        let start_opt = GR4_INF_PULSE + 67;
        let oracle = PhysicsOracleEnvelope::from_alpha(0.75);
        for &(ev, _) in &GR4_V121_REF_STOCK_67P_MS {
            let sc = jump_67p_scene(ev, 0.55);
            let mean_u = 0.5 * gr4_idle_lv_mode(ev, 2.8).period_ms();
            let base_in = PhysicsOracleInput {
                ev,
                af_aperture_f: 2.8,
                shooting_aperture_f: 2.8,
                start_optical_pulse: start_opt,
                start_dir: MotorDir::Far,
                true_backlash_pulses: 10,
                subject_ext_um_at_s1: 0.0,
                subject_ext_vel_um_per_ms: 0.0,
                n_eff_pdaf_px: 432.0,
                scene_contrast: 0.55,
                read_noise_e: 1.1,
                pre_s1_mode: OraclePreS1Mode::WithPreS1,
            };
            let t_pre = oracle
                .evaluate(&base_in, &mut SimRng::from_seed(1))
                .latency_ms;
            let t_cold = oracle
                .evaluate(
                    &PhysicsOracleInput {
                        pre_s1_mode: OraclePreS1Mode::NoPreS1,
                        ..base_in
                    },
                    &mut SimRng::from_seed(1),
                )
                .latency_ms;
            assert!(t_cold >= t_pre - 1e-9);

            for rung in [
                Gr4Day0Rung::L4SkipCaf,
                Gr4Day0Rung::L4L2PreS1,
                Gr4Day0Rung::L4L2L1FastVerify,
            ] {
                let mut c = Gr4Day0Controller::new(Gr4Day0Params::canonical(rung));
                let (p, _) = run_gr4_regime_episode(
                    &mut c,
                    &sc,
                    Gr4EpisodeOpts {
                        start_optical_pulse: start_opt,
                        start_dir: MotorDir::Far,
                        s1_phase_u_ms: mean_u,
                        tol: Gr4PlantTolerance::nominal(),
                        t_s2_capture_overhead_ms: 0.0,
                        max_steps: 48,
                    },
                    &mut SimRng::from_seed(2),
                );
                let bound = if rung.has_l2() { t_pre } else { t_cold };
                assert!(
                    p.time_ms + 1e-6 >= bound,
                    "EV {ev:+}: {} ({:.2} ms) violated physics bound ({bound:.2} ms)",
                    rung.id(),
                    p.time_ms
                );
            }
        }
    }

    #[test]
    fn p1_1_flat_pure_noise_2d_and_regime_cdaf_have_zero_bias_and_exact_tile_mask_sd() {
        use gr_af_core::extract_cdaf_fv;

        let spec = CameraModel::Kb636.spec();
        let cal = SensorNoiseCalibration::load(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../data/sensor_noise_calibration.json"),
        )
        .unwrap();
        let geom = crate::optics2d::PatchGeometry::default();
        let n = geom.full_w() * geom.full_h();
        let flat = vec![0.18f32; n];
        let mut noisy = vec![0.0f32; n];
        let mut rng = SimRng::from_seed(0xCDAF_0001_6835);

        let modes = [
            (6.0, SensorModeRequest::new(Gr4SensorMode::Sm9Lv60, 0)),
            (6.0, SensorModeRequest::new(Gr4SensorMode::Sm26Caf400, 0)),
            (-2.0, SensorModeRequest::new(Gr4SensorMode::Sm9Lv60, 3)),
            (-2.0, SensorModeRequest::new(Gr4SensorMode::Sm20Caf50, 1)),
            (-4.0, SensorModeRequest::new(Gr4SensorMode::Sm9Lv60, 3)),
            (-4.0, SensorModeRequest::new(Gr4SensorMode::Sm20Caf50, 1)),
        ];
        for (ev, m) in modes {
            let (exp, _) = gr4_mode_exposures(
                &cal,
                &spec,
                ev,
                2.8,
                ReadNoiseMode::OpticalBlack,
                m,
                Gr4PlantTolerance::nominal(),
            );
            let mut snr_full = 0.0;
            let mut snr_stock = 0.0;
            let mut snr_mask1 = 0.0;
            let trials = 48usize;
            for _ in 0..trials {
                exp.sample_noisy_into(&flat, &mut noisy, 1.0, 1, &mut rng);
                let (cdaf, _) = compute_cdaf_2d(&noisy, &geom, &exp, 1);
                let obs = AfObservation {
                    timestamp_ms: 0.0,
                    commanded_pulse: GR4_INF_PULSE,
                    motor_dir: MotorDir::Near,
                    roi_norm: [0.5, 0.5],
                    pdaf_zones: Vec::new(),
                    cdaf,
                    ev,
                    iso: exp.iso,
                    exposure_us: exp.exposure_us,
                    frame_dt_ms: m.period_ms(),
                    coadded_frames: 1,
                    gyro_rad_s: [0.0, 0.0],
                    aperture_f: 2.8,
                    subject_hint: None,
                };
                let (s_full, sd_full) = extract_cdaf_fv(&obs, true, 0);
                let (s_stock, sd_stock) = extract_cdaf_fv(&obs, false, 0);
                let (s_m1, sd_m1) = extract_cdaf_fv(&obs, true, 0b000_010_000);
                let (s_m4, sd_m4) = extract_cdaf_fv(&obs, true, 0b000_110_110);
                assert!(
                    sd_m1 > sd_m4 && sd_m4 > sd_full,
                    "fewer masked tiles must inflate sampling SD: sd1={sd_m1} sd4={sd_m4} sd9={sd_full}"
                );
                let _ = s_m4;
                snr_full += s_full / sd_full;
                snr_stock += s_stock / sd_stock;
                snr_mask1 += s_m1 / sd_m1;
            }
            let mean_full = snr_full / (trials as f64);
            let mean_stock = snr_stock / (trials as f64);
            let mean_mask1 = snr_mask1 / (trials as f64);
            assert!(
                mean_full < 1.1 && mean_stock < 1.1 && mean_mask1 < 1.2,
                "EV {ev:+} {:?}: flat 2D pure noise must have sub-1σ mean peak_snr, got full={mean_full:.2}, stock={mean_stock:.2}, mask1={mean_mask1:.2}",
                m
            );
        }

        // Regime zero-contrast frame across anisotropic `hv_ratio` must also obey `0.5*(h+v)==fv_hi`
        // and sub-1σ mean `extract_cdaf_fv` SNR (no ~35σ noise-floor leak).
        let mut sc = jump_67p_scene(0.0, 0.0);
        sc.hv_ratio = 0.05;
        let pl = Gr4MultiRatePlant::new_engaged(Gr4PlantInit {
            start_optical_pulse: GR4_INF_PULSE,
            start_dir: MotorDir::Near,
            ev: 0.0,
            af_aperture_f: 2.8,
            shooting_aperture_f: 2.8,
            s1_phase_u_ms: 0.0,
            tol: Gr4PlantTolerance::nominal(),
            l1_unlocked: true,
        });
        let mut snr_sum = 0.0;
        let mut snr_stock_sum = 0.0;
        for _ in 0..64 {
            let f = sample_gr4_frame_regime(
                &sc,
                &pl,
                Gr4RegimeReadReq {
                    mode: SensorModeRequest::new(Gr4SensorMode::Sm20Caf50, 0),
                    coadd_frames: 1,
                    is_pre_s1_cached: false,
                    t_mid_ms: 10.0,
                    in_motion_blur_um: 0.0,
                    obs_in_motion_blur_um: 0.0,
                    lens_velocity_pps: 0.0,
                },
                &mut rng,
            );
            let d = f.obs.cdaf.detail.expect("detail present");
            assert!((0.5 * (d.fv_hi_h + d.fv_hi_v) - f.obs.cdaf.fv_hi).abs() < 1e-12);
            assert!((0.5 * (d.fv_lo_h + d.fv_lo_v) - f.obs.cdaf.fv_lo).abs() < 1e-12);
            let (s1, sd1) = extract_cdaf_fv(&f.obs, true, 0);
            let (s2, sd2) = extract_cdaf_fv(&f.obs, false, 0);
            snr_sum += s1 / sd1;
            snr_stock_sum += s2 / sd2;
        }
        assert!(
            snr_sum / 64.0 < 1.1 && snr_stock_sum / 64.0 < 1.1,
            "zero-contrast regime CDAF SNR must stay < 1.1σ, got {:.2} / {:.2}",
            snr_sum / 64.0,
            snr_stock_sum / 64.0
        );
    }

    #[test]
    fn p1_2_and_p1_3_zero_observation_leaks_and_strictly_monotonic_low_light_cdaf_noise() {
        // (1) P1-2.1: At EV -4 low contrast, `corr_curve.center_lag_um` is centered on the noisy
        // fixed-grid argmax (NOT noiseless `biased_dz`), so `|center_lag_um - true_dz|` is far above
        // the 18.6 µm grid half-step and always an exact integer multiple of `lag_step_um`.
        let mut dark = jump_67p_scene(-4.0, 0.15);
        dark.subject_distance_m = 1.4;
        let tol_dr = Gr4PlantTolerance {
            phase_gain_scale: 1.11,
            backlash_delta_pulses: 4,
            read_noise_scale: 1.37,
            cal_offset_pulses: -1.4,
        };
        let pl_dark = Gr4MultiRatePlant::new_engaged(Gr4PlantInit {
            start_optical_pulse: GR4_INF_PULSE + 10,
            start_dir: MotorDir::Near,
            ev: -4.0,
            af_aperture_f: 2.8,
            shooting_aperture_f: 2.8,
            s1_phase_u_ms: 0.0,
            tol: tol_dr,
            l1_unlocked: true,
        });
        let true_dz =
            dark.subject_extension_um_at_ms(pl_dark.spec(), 10.0) - pl_dark.optical_extension_um();
        let mut rng = SimRng::from_seed(0x1EA4_6835);
        let mut err_sum = 0.0;
        let mut pkr_vals = Vec::new();
        for _ in 0..48 {
            let f = sample_gr4_frame_regime(
                &dark,
                &pl_dark,
                Gr4RegimeReadReq {
                    mode: SensorModeRequest::new(Gr4SensorMode::Sm23Caf200, 0),
                    coadd_frames: 1,
                    is_pre_s1_cached: false,
                    t_mid_ms: 10.0,
                    in_motion_blur_um: 0.0,
                    obs_in_motion_blur_um: 0.0,
                    lens_velocity_pps: 0.0,
                },
                &mut rng,
            );
            let cc = f.corr_curve.expect("curve present");
            let grid_idx = f64::from(cc.center_lag_um) / f64::from(cc.lag_step_um);
            assert!(
                (grid_idx - grid_idx.round()).abs() < 1e-4,
                "center_lag_um must sit on exact nominal integer grid: idx={grid_idx}"
            );
            err_sum += (f64::from(cc.center_lag_um) - true_dz).abs();
            pkr_vals.push(f.obs.pdaf_zones[4].pkr);
        }
        assert!(
            err_sum / 48.0 > 180.0,
            "EV -4 SM=23 corr_curve.center_lag_um must not leak true defocus (mean err {:.1} um)",
            err_sum / 48.0
        );
        let pkr_min = pkr_vals.iter().copied().fold(f64::INFINITY, f64::min);
        let pkr_max = pkr_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            pkr_max - pkr_min > 0.03,
            "pkr must carry stochastic sampling variance, got range [{pkr_min:.4}, {pkr_max:.4}]"
        );

        // (2) P1-2.2: `obs_in_motion_blur_um` is identical across hidden `B = 6p` vs `B = 14p`
        // on a 16p fly-by reversal, while internal `in_motion_blur_um` reflects true optical travel.
        let run_rev = |delta_b: i32| {
            let mut pl = Gr4MultiRatePlant::new_engaged(Gr4PlantInit {
                start_optical_pulse: 0,
                start_dir: MotorDir::Near,
                ev: 2.0,
                af_aperture_f: 2.8,
                shooting_aperture_f: 2.8,
                s1_phase_u_ms: 0.0,
                tol: Gr4PlantTolerance {
                    backlash_delta_pulses: delta_b,
                    ..Gr4PlantTolerance::nominal()
                },
                l1_unlocked: true,
            });
            pl.execute(Gr4AfCommand::MoveTo {
                target_pulse: -16,
                max_pps: 1_500,
                flyby: true,
                in_motion_read: true,
                mode_req: None,
            })
        };
        let tr_b6 = run_rev(-4);
        let tr_b14 = run_rev(4);
        assert!(
            (tr_b6.obs_in_motion_blur_um - tr_b14.obs_in_motion_blur_um).abs() < 1e-12,
            "observable in_motion_blur_um leaked true backlash: {} vs {}",
            tr_b6.obs_in_motion_blur_um,
            tr_b14.obs_in_motion_blur_um
        );
        assert!(
            tr_b6.in_motion_blur_um > tr_b14.in_motion_blur_um + 50.0,
            "true optical blur must still honor true backlash: {} vs {}",
            tr_b6.in_motion_blur_um,
            tr_b14.in_motion_blur_um
        );

        // (3) P1-3: `noise_floor_est` must strictly decrease as `T_VD` grows in low light and
        // never decrease when EV drops from +12 down to -4.
        let ordered_modes = [
            SensorModeRequest::new(Gr4SensorMode::Sm26Caf400, 0), // 2.500 ms
            SensorModeRequest::new(Gr4SensorMode::Sm23Caf200, 0), // 5.001 ms
            SensorModeRequest::new(Gr4SensorMode::Sm21Caf100, 0), // 9.997 ms
            SensorModeRequest::new(Gr4SensorMode::Sm9Lv60, 0),    // 16.675 ms
            SensorModeRequest::new(Gr4SensorMode::Sm20Caf50, 0),  // 19.992 ms
            SensorModeRequest::new(Gr4SensorMode::Sm9Lv60, 1),    // 33.350 ms
            SensorModeRequest::new(Gr4SensorMode::Sm20Caf50, 1),  // 39.984 ms
            SensorModeRequest::new(Gr4SensorMode::Sm9Lv60, 3),    // 66.700 ms
            SensorModeRequest::new(Gr4SensorMode::Sm9Lv60, 7),    // 133.400 ms
        ];
        for ev in [4.0, 2.0, 0.0, -2.0, -4.0] {
            let sc = jump_67p_scene(ev, 0.45);
            let pl = Gr4MultiRatePlant::new_engaged(Gr4PlantInit {
                start_optical_pulse: GR4_INF_PULSE,
                start_dir: MotorDir::Near,
                ev,
                af_aperture_f: 2.8,
                shooting_aperture_f: 2.8,
                s1_phase_u_ms: 0.0,
                tol: Gr4PlantTolerance::nominal(),
                l1_unlocked: true,
            });
            let mut prev_nf = f64::INFINITY;
            for m in ordered_modes {
                let nf = sample_gr4_frame_regime(
                    &sc,
                    &pl,
                    Gr4RegimeReadReq {
                        mode: m,
                        coadd_frames: 1,
                        is_pre_s1_cached: false,
                        t_mid_ms: 10.0,
                        in_motion_blur_um: 0.0,
                        obs_in_motion_blur_um: 0.0,
                        lens_velocity_pps: 0.0,
                    },
                    &mut rng,
                )
                .obs
                .cdaf
                .noise_floor_est;
                assert!(
                    nf < prev_nf,
                    "EV {ev:+}: CDAF nf must strictly drop with longer T_VD ({:?}: {nf} >= {prev_nf})",
                    m
                );
                prev_nf = nf;
            }
        }
        for m in ordered_modes {
            let mut prev_nf = 0.0;
            for ev in [12.0, 6.0, 2.0, 0.0, -2.0, -4.0] {
                let sc = jump_67p_scene(ev, 0.45);
                let pl = Gr4MultiRatePlant::new_engaged(Gr4PlantInit {
                    start_optical_pulse: GR4_INF_PULSE,
                    start_dir: MotorDir::Near,
                    ev,
                    af_aperture_f: 2.8,
                    shooting_aperture_f: 2.8,
                    s1_phase_u_ms: 0.0,
                    tol: Gr4PlantTolerance::nominal(),
                    l1_unlocked: true,
                });
                let nf = sample_gr4_frame_regime(
                    &sc,
                    &pl,
                    Gr4RegimeReadReq {
                        mode: m,
                        coadd_frames: 1,
                        is_pre_s1_cached: false,
                        t_mid_ms: 10.0,
                        in_motion_blur_um: 0.0,
                        obs_in_motion_blur_um: 0.0,
                        lens_velocity_pps: 0.0,
                    },
                    &mut rng,
                )
                .obs
                .cdaf
                .noise_floor_est;
                assert!(
                    nf >= prev_nf - 1e-12,
                    "{:?} EV {ev:+}: CDAF nf must not decrease in darker light ({nf} < {prev_nf})",
                    m
                );
                prev_nf = nf;
            }
        }
    }

    #[test]
    fn p1_4_and_p1_5_ramp_settle_invariants_and_leadscrew_flank_convention() {
        use gr_af_core::plan_canonical_near_via;

        // P1-4: No sequence of `MoveAndFinish(via)`, `MoveTo(flyby, in_motion_read) + Finish`,
        // or split `5p + 62p` flyby moves can ever beat `PhysicsOracleEnvelope` (37.60 ms on 67p).
        let start_opt = GR4_INF_PULSE + 67;
        let oracle_ms = PhysicsOracleEnvelope::from_alpha(0.55)
            .evaluate(
                &PhysicsOracleInput {
                    ev: 12.0,
                    af_aperture_f: 2.8,
                    shooting_aperture_f: 2.8,
                    start_optical_pulse: start_opt,
                    start_dir: MotorDir::Far,
                    true_backlash_pulses: i32::from(GR4_NOMINAL_BACKLASH_PULSES),
                    subject_ext_um_at_s1: 0.0,
                    subject_ext_vel_um_per_ms: 0.0,
                    n_eff_pdaf_px: 432.0,
                    scene_contrast: 0.55,
                    read_noise_e: GR4_IMX571_READ_NOISE_E,
                    pre_s1_mode: OraclePreS1Mode::WithPreS1,
                },
                &mut SimRng::from_seed(7),
            )
            .latency_ms;
        assert!((oracle_ms - 37.6).abs() < 1e-6);

        let mk_plant = || {
            Gr4MultiRatePlant::new_engaged(Gr4PlantInit {
                start_optical_pulse: start_opt,
                start_dir: MotorDir::Far,
                ev: 12.0,
                af_aperture_f: 2.8,
                shooting_aperture_f: 2.8,
                s1_phase_u_ms: 8.0,
                tol: Gr4PlantTolerance::nominal(),
                l1_unlocked: true,
            })
        };
        let target_motor_far = GR4_INF_PULSE - i32::from(GR4_NOMINAL_BACKLASH_PULSES);

        // Exploit A: `MoveAndFinish { via_pulse: Some(target + 1), target_pulse: target, 2500 }`.
        let mut pa = mk_plant();
        pa.execute(Gr4AfCommand::MoveAndFinish {
            via_pulse: Some(target_motor_far - 1),
            target_pulse: target_motor_far,
            max_pps: 2_500,
            confirm_frame: false,
            status: AfStatus::Locked,
        });
        assert!(
            pa.time_ms > oracle_ms,
            "MoveAndFinish(via) {:.3} ms beat oracle {oracle_ms:.3} ms",
            pa.time_ms
        );

        // Exploit B: `MoveTo { flyby: true, in_motion_read: true, mode_req: SM26 } + Finish`.
        let mut pb = mk_plant();
        pb.execute(Gr4AfCommand::MoveTo {
            target_pulse: target_motor_far,
            max_pps: 2_500,
            flyby: true,
            in_motion_read: true,
            mode_req: Some(SensorModeRequest::new(Gr4SensorMode::Sm26Caf400, 0)),
        });
        pb.execute(Gr4AfCommand::Finish(AfStatus::Locked));
        assert_eq!(pb.optical_pulse(), GR4_INF_PULSE);
        assert!(
            pb.time_ms > oracle_ms,
            "flyby+Finish {:.3} ms beat oracle {oracle_ms:.3} ms",
            pb.time_ms
        );

        // Exploit C: short 5p pull-in flyby + 62p flyby + 0-pulse MoveAndFinish.
        let mut pc = mk_plant();
        let m0 = pc.motor_pulse();
        pc.execute(Gr4AfCommand::MoveTo {
            target_pulse: m0 - 5,
            max_pps: 2_500,
            flyby: true,
            in_motion_read: true,
            mode_req: Some(SensorModeRequest::new(Gr4SensorMode::Sm26Caf400, 0)),
        });
        pc.execute(Gr4AfCommand::MoveTo {
            target_pulse: target_motor_far,
            max_pps: 2_500,
            flyby: true,
            in_motion_read: true,
            mode_req: None,
        });
        pc.execute(Gr4AfCommand::MoveAndFinish {
            via_pulse: None,
            target_pulse: target_motor_far,
            max_pps: 2_500,
            confirm_frame: false,
            status: AfStatus::Locked,
        });
        assert!(
            pc.time_ms > oracle_ms && pc.motor_ms >= 36.8,
            "split flyby {:.3} ms (motor {:.3} ms) beat oracle {oracle_ms:.3} ms",
            pc.time_ms,
            pc.motor_ms
        );

        // P1-5: `plan_canonical_near_via` seats on exact `opt == desired_opt` regardless of hidden
        // `backlash_delta_pulses ∈ -4..=+4` (`B ∈ 6..=14p`), matching `LeadscrewPlant`.
        let desired_opt = GR4_INF_PULSE + 45;
        let spec = CameraModel::Kb636.spec();
        let final_motor = desired_opt;
        for delta_b in -4i32..=4 {
            let b = i32::from(GR4_NOMINAL_BACKLASH_PULSES) + delta_b;
            for start_dir in [MotorDir::Near, MotorDir::Far] {
                let mut pl = Gr4MultiRatePlant::new_engaged(Gr4PlantInit {
                    start_optical_pulse: GR4_INF_PULSE + 110,
                    start_dir,
                    ev: 10.0,
                    af_aperture_f: 2.8,
                    shooting_aperture_f: 2.8,
                    s1_phase_u_ms: 4.0,
                    tol: Gr4PlantTolerance {
                        backlash_delta_pulses: delta_b,
                        ..Gr4PlantTolerance::nominal()
                    },
                    l1_unlocked: true,
                });
                let via_opt = plan_canonical_near_via(
                    &spec.lens,
                    pl.motor_pulse(),
                    start_dir,
                    desired_opt,
                    5,
                );
                match start_dir {
                    MotorDir::Near => assert_eq!(pl.optical_pulse(), pl.motor_pulse()),
                    MotorDir::Far => assert_eq!(pl.optical_pulse(), pl.motor_pulse() + b),
                }
                if let Some(vp) = via_opt {
                    pl.execute(Gr4AfCommand::MoveVia {
                        via_pulse: vp,
                        target_pulse: final_motor,
                        max_pps: 2_500,
                        mode_req: Some(SensorModeRequest::new(Gr4SensorMode::Sm23Caf200, 0)),
                    });
                }
                assert_eq!(
                    pl.optical_pulse(),
                    desired_opt,
                    "canonical Near seat must yield zero backlash error for B={b}p ({start_dir:?})"
                );
                assert_eq!(pl.motor_pulse(), desired_opt);
                assert_eq!(pl.dir(), MotorDir::Near);
            }
        }

        // P2-2 + P2-3: pre-S1 move spillover charges post-S1 time, and S1 mode-switch waits `T_LV - u`.
        let mut ps = mk_plant();
        ps.apply_pre_s1_move(GR4_INF_PULSE + 20, 2_500);
        assert!(ps.time_ms > 10.0 && ps.extra_pre_s1_mwh > 0.0);
        let mut pw = mk_plant(); // u = 8.0 ms in SM=9 (16.675 ms) -> sync = 8.675 ms
        pw.execute(Gr4AfCommand::WaitFrames {
            mode_req: Some(SensorModeRequest::new(Gr4SensorMode::Sm26Caf400, 0)),
            coadd_frames: 1,
            discard_inflight: true,
        });
        assert!(
            (pw.time_ms - (8.675 + 2.500 + 2.500)).abs() < 0.02,
            "S1 WaitFrames w/ switch must pay (T_LV - u) + 2*T_VD(new), got {:.3} ms",
            pw.time_ms
        );
    }

    #[test]
    fn p2_1_p2_2_p2_3_and_2d_p1_2_invariants() {
        use crate::optics2d::{CachedPatchRenderer, LayeredScenePatch, PatchGeometry};
        use crate::stats2d::ReadoutScratch;
        use gr_af_core::PreS1MotorCmd;

        let spec = CameraModel::Kb636.spec();
        let cal = SensorNoiseCalibration::load(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../data/sensor_noise_calibration.json"),
        )
        .unwrap();

        let geom = PatchGeometry::default();
        let (w, h) = (geom.canvas_w(), geom.canvas_h());
        let mut img = vec![0.12f32; w * h];
        for y in 0..h {
            for x in 0..w {
                if ((x / 7) % 2) == 0 {
                    img[y * w + x] = 0.72;
                }
            }
        }
        // Macro subject at 0.105 m (~505p from inf) to test P2-1 beyond legacy 416p.
        let depth_macro = vec![0.105f32; w * h];
        let patch_macro = LayeredScenePatch::from_rgbd(&img, &depth_macro, geom, spec.optics);
        let renderer_macro = CachedPatchRenderer::new(patch_macro, 2.8, GR4_UM_PER_PULSE, true);

        // P2-1: With in-motion blur, `render_gr4_frame_2d` preserves true macro extension > 416p
        // (sharpest at ~505p, NOT clamped to 416p!).
        let r_416 = render_gr4_frame_2d(&renderer_macro, 416, 18.0);
        let r_505 = render_gr4_frame_2d(&renderer_macro, 505, 18.0);
        let energy = |buf: &[f32]| -> f64 {
            let mean = buf.iter().map(|&v| f64::from(v)).sum::<f64>() / (buf.len() as f64);
            buf.iter()
                .map(|&v| (f64::from(v) - mean).powi(2))
                .sum::<f64>()
        };
        assert!(
            energy(&r_505.full) > energy(&r_416.full) * 1.15,
            "macro 505p (> 416p) must stay sharply focused without 416p clamp: E416={:.3} E505={:.3}",
            energy(&r_416.full),
            energy(&r_505.full)
        );

        // P1-2.2 on 2D path: `pdaf_sens_scale` scales `phase_defocus_um` on `sample_gr4_frame_2d`
        // via pure observable lag-domain calibration (no ground-truth `subject_z_um` needed).
        let depth_far = vec![100.0f32; w * h];
        let patch_far = LayeredScenePatch::from_rgbd(&img, &depth_far, geom, spec.optics);
        let renderer_far = CachedPatchRenderer::new(patch_far, 2.8, GR4_UM_PER_PULSE, true);
        let nf = render_gr4_frame_2d(&renderer_far, 14, 0.0);
        let mode = SensorModeRequest::new(Gr4SensorMode::Sm9Lv60, 0);
        let sample_with_sens = |phase_gain_scale: f64| -> f64 {
            let tol = Gr4PlantTolerance {
                phase_gain_scale,
                ..Gr4PlantTolerance::nominal()
            };
            let (nom_exp, true_exp) = gr4_mode_exposures(
                &cal,
                &spec,
                10.0,
                2.8,
                ReadNoiseMode::OpticalBlack,
                mode,
                tol,
            );
            let pl = Gr4MultiRatePlant::new_engaged(Gr4PlantInit {
                start_optical_pulse: GR4_INF_PULSE + 14,
                start_dir: MotorDir::Far,
                ev: 10.0,
                af_aperture_f: 2.8,
                shooting_aperture_f: 2.8,
                s1_phase_u_ms: 0.0,
                tol,
                l1_unlocked: true,
            });
            let mut scratch = ReadoutScratch::default();
            let fr = sample_gr4_frame_2d(
                &nf,
                &pl,
                &Gr4Readout2dParams {
                    geom: &geom,
                    nominal_exposure: &nom_exp,
                    true_exposure: &true_exp,
                    roi_bbox_norm: [0.44, 0.44, 0.56, 0.56],
                    mode,
                    timestamp_ms: 0.0,
                    coadded_frames: 1,
                    corr_mode: CorrelationMode::Zncc,
                    gyro_rad_s: [0.0, 0.0],
                    is_pre_s1_cached: false,
                    frame_age_ms: 0.0,
                    in_motion_blur_um: 0.0,
                    lens_velocity_pps: 0.0,
                    pan_parallax_bias_um: 0.0,
                    subject_hint: None,
                    raw_pdaf_lr: None,
                },
                &mut scratch,
                &mut SimRng::from_seed(0x2D_5E45),
            );
            fr.obs.pdaf_zones[0].phase_defocus_um
        };
        let dz_lo = sample_with_sens(0.90);
        let dz_hi = sample_with_sens(1.10);
        assert!(
            dz_hi.abs() > dz_lo.abs() * 1.15,
            "2D PDAF sensitivity tolerance must scale |dz_meas|: lo={dz_lo:.2} hi={dz_hi:.2}"
        );

        // P2-2: A 0-pulse `PreS1MotorCmd` gets no free noise resample and leaves extra_pre_s1_mwh == 0.
        struct PreS1Probe {
            noop_cmd: bool,
            seen_cached_dz: f64,
        }
        impl Gr4AfController for PreS1Probe {
            fn name(&self) -> &str {
                "pre_s1_probe"
            }
            fn reset(&mut self, _ctx: &Gr4ControllerContext) {}
            fn observe_pre_s1(&mut self, obs: &AfFrameObs) -> Option<PreS1MotorCmd> {
                self.noop_cmd.then_some(PreS1MotorCmd {
                    target_pulse: obs.obs.commanded_pulse,
                    via_pulse: None,
                    max_pps: 1_500,
                })
            }
            fn on_s1(&mut self, cached_lv: Option<&AfFrameObs>) -> Gr4AfCommand {
                self.seen_cached_dz = cached_lv.unwrap().obs.pdaf_zones[0].phase_defocus_um;
                Gr4AfCommand::Finish(AfStatus::Locked)
            }
            fn step(&mut self, _obs: &AfFrameObs) -> Gr4AfCommand {
                Gr4AfCommand::Finish(AfStatus::Locked)
            }
        }
        let sc = jump_67p_scene(6.0, 0.55);
        let opts = Gr4EpisodeOpts {
            start_optical_pulse: GR4_INF_PULSE + 40,
            start_dir: MotorDir::Far,
            s1_phase_u_ms: 5.0,
            tol: Gr4PlantTolerance::nominal(),
            t_s2_capture_overhead_ms: 0.0,
            max_steps: 8,
        };
        let mut p_none = PreS1Probe {
            noop_cmd: false,
            seen_cached_dz: 0.0,
        };
        let mut p_noop = PreS1Probe {
            noop_cmd: true,
            seen_cached_dz: 0.0,
        };
        let (pl_none, _) =
            run_gr4_regime_episode(&mut p_none, &sc, opts, &mut SimRng::from_seed(0xAA55));
        let (pl_noop, _) =
            run_gr4_regime_episode(&mut p_noop, &sc, opts, &mut SimRng::from_seed(0xAA55));
        assert_eq!(
            p_none.seen_cached_dz.to_bits(),
            p_noop.seen_cached_dz.to_bits()
        );
        assert_eq!(pl_none.extra_pre_s1_mwh, 0.0);
        assert_eq!(pl_noop.extra_pre_s1_mwh, 0.0);

        // P2-3: `WaitFrames { discard_inflight: false }` retains `pre_s1_pan_bias_um` when the
        // frame began before S1, whereas `discard_inflight: true` is strictly post-S1.
        struct WaitProbe {
            discard: bool,
            first_dz: f64,
        }
        impl Gr4AfController for WaitProbe {
            fn name(&self) -> &str {
                "wait_probe"
            }
            fn reset(&mut self, _ctx: &Gr4ControllerContext) {}
            fn on_s1(&mut self, _cached_lv: Option<&AfFrameObs>) -> Gr4AfCommand {
                Gr4AfCommand::WaitFrames {
                    mode_req: None,
                    coadd_frames: 1,
                    discard_inflight: self.discard,
                }
            }
            fn step(&mut self, obs: &AfFrameObs) -> Gr4AfCommand {
                self.first_dz = obs.obs.pdaf_zones[0].phase_defocus_um;
                Gr4AfCommand::Finish(AfStatus::Locked)
            }
        }
        let mut pan_sc = jump_67p_scene(6.0, 0.65);
        pan_sc.pre_s1_pan_bias_um = 280.0;
        let pan_opts = Gr4EpisodeOpts {
            start_optical_pulse: GR4_INF_PULSE,
            start_dir: MotorDir::Near,
            s1_phase_u_ms: 14.0, // frame finishes at +2.675 ms so t_mid = 2.675 - 8.338 = -5.66 ms < 0
            tol: Gr4PlantTolerance::nominal(),
            t_s2_capture_overhead_ms: 0.0,
            max_steps: 8,
        };
        let mut w_keep = WaitProbe {
            discard: false,
            first_dz: 0.0,
        };
        let mut w_disc = WaitProbe {
            discard: true,
            first_dz: 0.0,
        };
        run_gr4_regime_episode(
            &mut w_keep,
            &pan_sc,
            pan_opts,
            &mut SimRng::from_seed(0xBEEF),
        );
        run_gr4_regime_episode(
            &mut w_disc,
            &pan_sc,
            pan_opts,
            &mut SimRng::from_seed(0xBEEF),
        );
        assert!(
            w_keep.first_dz > 200.0 && w_disc.first_dz.abs() < 40.0,
            "inflight pre-S1 frame must carry pan bias while discarded post-S1 frame must not: keep={:.1} disc={:.1}",
            w_keep.first_dz,
            w_disc.first_dz
        );
    }

    #[test]
    fn m2c_p2_2_triangular_ramp_monotone_h8_reversal_settle_and_oracle_lower_bound() {
        use gr_af_core::{Gr4FrontierController, Gr4FrontierParams, Gr4FrontierRung, GR4_RAMP_MS};

        // (a) P2-2 triangular ramp monotonicity: `2500 pps` is globally time-optimal across every
        // `dp` (including `12..=31p`, specifically `19p @ 1949 pps` vs `2500 pps`).
        for dp in 1u32..=220 {
            let t_best = gr4_motor_drive_ms(dp, GR4_ZAF_SLEW_PPS, false);
            for pps in [100u16, 400, 1_000, 1_500, 1_750, 1_949, 1_950, 2_200, 2_499] {
                let t = gr4_motor_drive_ms(dp, pps, false);
                assert!(
                    t + 1e-12 >= t_best,
                    "P2-2 violation at dp={dp}, pps={pps}: {t:.6} < 2500pps {t_best:.6}"
                );
            }
            if dp < 220 {
                let t_next = gr4_motor_drive_ms(dp + 1, GR4_ZAF_SLEW_PPS, false);
                assert!(t_next + 1e-12 >= t_best, "non-monotone in dp={dp}");
            }
        }
        let t19_1949 = gr4_motor_drive_ms(19, 1_949, false);
        let t19_2500 = gr4_motor_drive_ms(19, 2_500, false);
        assert!(
            t19_1949 + 1e-12 >= t19_2500 && (t19_2500 - 11.994).abs() < 0.35,
            "19p triangular profile mismatch: 1949={t19_1949:.4}, 2500={t19_2500:.4}"
        );

        // (b) H8 stop-before-retarget on reversal: same-direction mid-slew
        // continuation skips intermediate 5.0 ms settle + 5.0 ms re-ramp, whereas a reversal pays
        // full stop + 5.0 ms settle + 5.0 ms ramp + hidden directional backlash (`12p`).
        let tol = Gr4PlantTolerance {
            phase_gain_scale: 1.0,
            backlash_delta_pulses: 2, // true backlash = 10 + 2 = 12p
            read_noise_scale: 1.0,
            cal_offset_pulses: 0.0,
        };
        let mk = || {
            Gr4MultiRatePlant::new_engaged(Gr4PlantInit {
                start_optical_pulse: GR4_INF_PULSE,
                start_dir: MotorDir::Near,
                ev: 8.0,
                af_aperture_f: 2.8,
                shooting_aperture_f: 2.8,
                s1_phase_u_ms: 8.338,
                tol,
                l1_unlocked: true,
            })
        };
        let mut p_same = mk();
        p_same.execute(Gr4AfCommand::MoveTo {
            target_pulse: GR4_INF_PULSE + 40,
            max_pps: GR4_ZAF_SLEW_PPS,
            flyby: true,
            mode_req: Some(SensorModeRequest::new(Gr4SensorMode::Sm23Caf200, 0)),
            in_motion_read: true,
        });
        let t_mid_same = p_same.time_ms;
        p_same.execute(Gr4AfCommand::MoveAndFinish {
            via_pulse: None,
            target_pulse: GR4_INF_PULSE + 60,
            max_pps: GR4_ZAF_SLEW_PPS,
            confirm_frame: false,
            status: AfStatus::Locked,
        });
        let dt_same_tail = p_same.time_ms - t_mid_same;
        assert!(
            dt_same_tail < 8.0 + GR4_SETTLE_MS + GR4_RAMP_MS - 1.0,
            "same-dir H8 retarget paid redundant settle+ramp: {dt_same_tail:.3} ms"
        );
        assert_eq!(p_same.optical_pulse, GR4_INF_PULSE + 60);

        let mut p_rev = mk();
        p_rev.execute(Gr4AfCommand::MoveTo {
            target_pulse: GR4_INF_PULSE + 40,
            max_pps: GR4_ZAF_SLEW_PPS,
            flyby: true,
            mode_req: Some(SensorModeRequest::new(Gr4SensorMode::Sm23Caf200, 0)),
            in_motion_read: true,
        });
        let t_mid_rev = p_rev.time_ms;
        p_rev.execute(Gr4AfCommand::MoveAndFinish {
            via_pulse: None,
            target_pulse: GR4_INF_PULSE + 20,
            max_pps: GR4_ZAF_SLEW_PPS,
            confirm_frame: false,
            status: AfStatus::Locked,
        });
        let dt_rev_tail = p_rev.time_ms - t_mid_rev;
        let min_rev_ms =
            GR4_SETTLE_MS + gr4_motor_drive_ms(20, GR4_ZAF_SLEW_PPS, false) + GR4_SETTLE_MS;
        assert!(
            dt_rev_tail + 1e-9 >= min_rev_ms,
            "H8 reversal skipped stop-settle+ramp: {dt_rev_tail:.3} < {min_rev_ms:.3}"
        );
        assert_eq!(p_rev.optical_pulse, GR4_INF_PULSE + 32);

        // (c) Zero-undercut invariant: across all 5 EVs, no 0-mWh `Gr4FrontierController` (F1..F5)
        // may ever lock faster than `PhysicsOracleEnvelope` (with pre-S1 LV).
        for ev in [12.0, 6.0, 2.0, 0.0, -2.0] {
            let sc = jump_67p_scene(ev, 0.55);
            let opts = Gr4EpisodeOpts {
                start_optical_pulse: GR4_INF_PULSE + 67,
                start_dir: MotorDir::Near,
                s1_phase_u_ms: 8.338,
                tol: Gr4PlantTolerance::nominal(),
                t_s2_capture_overhead_ms: 17.0,
                max_steps: 64,
            };
            for alpha in [0.0, 0.55, 1.0] {
                let mut o_ts: Vec<f64> = (0u64..33)
                    .map(|k| {
                        PhysicsOracleEnvelope::from_alpha(alpha)
                            .evaluate(
                                &PhysicsOracleInput {
                                    ev,
                                    af_aperture_f: 2.8,
                                    shooting_aperture_f: 2.8,
                                    start_optical_pulse: opts.start_optical_pulse,
                                    start_dir: opts.start_dir,
                                    true_backlash_pulses: i32::from(GR4_NOMINAL_BACKLASH_PULSES),
                                    subject_ext_um_at_s1: 0.0,
                                    subject_ext_vel_um_per_ms: 0.0,
                                    n_eff_pdaf_px: 432.0,
                                    scene_contrast: 0.55,
                                    read_noise_e: GR4_IMX571_READ_NOISE_E,
                                    pre_s1_mode: OraclePreS1Mode::WithPreS1,
                                },
                                &mut SimRng::from_seed(0x0AC1_0000 ^ k),
                            )
                            .latency_ms
                    })
                    .collect();
                o_ts.sort_by(|a, b| a.total_cmp(b));
                let oracle_p50 = o_ts[o_ts.len() / 2];
                for rung in Gr4FrontierRung::ZERO_PRE_S1_LADDER {
                    let mut ts = Vec::with_capacity(33);
                    for k in 0u64..33 {
                        let mut ctrl =
                            Gr4FrontierController::new(Gr4FrontierParams::from_alpha(rung, alpha));
                        let (pl, _st) = run_gr4_regime_episode(
                            &mut ctrl,
                            &sc,
                            opts,
                            &mut SimRng::from_seed(0x6843_0000 ^ k),
                        );
                        assert!(pl.safety().is_clean());
                        assert_eq!(pl.extra_pre_s1_mwh, 0.0);
                        assert_eq!(pl.pre_s1_duty(), 0.0);
                        // Exact single-trial mechanical causality (full ramp + drive + settle + compute).
                        if pl.total_pulses > 0 {
                            let mech_floor = GR4_MIN_COMPUTE_MS
                                + gr4_motor_drive_ms(pl.total_pulses, GR4_ZAF_SLEW_PPS, false)
                                + GR4_SETTLE_MS;
                            assert!(
                                pl.time_ms + 1e-6 >= mech_floor,
                                "undercut single-move mech floor EV={ev} {rung:?} a={alpha}: {:.3} < {mech_floor:.3}",
                                pl.time_ms
                            );
                        }
                        ts.push(pl.time_ms);
                    }
                    ts.sort_by(|a, b| a.total_cmp(b));
                    let ctrl_p50 = ts[ts.len() / 2];
                    // On exact target pulses, `ctrl_p50 >= oracle_p50`; `a=0` open-loop `0.985`
                    // damping stops `1p` (`0.400 ms`) earlier inside the `4p` critical-CoC zone.
                    let damp_slack_ms = if alpha < 0.25 { 0.4 } else { 0.0 };
                    assert!(
                        ctrl_p50 + 1e-6 >= oracle_p50 - damp_slack_ms,
                        "undercut oracle p50 at EV={ev} rung={rung:?} a={alpha}: {ctrl_p50:.3} < {oracle_p50:.3}"
                    );
                }
            }
        }
    }

    #[test]
    fn m2c_h1_stack8_h6_energy_h9_s2_h11_seqlock_and_aperture_sprt_contracts() {
        use gr_af_core::{
            decode_core3_seqlock_q16, gr4_aperture_stopdown_ms, gr4_frontier_state_bytes,
            gr4_mode0_pre_s1_move_energy, gr4_s2_shutter_open_breakdown, Core3SeqlockBox,
            Core3SeqlockFallback, Core3SeqlockRead, Gr4FrontierController, Gr4FrontierParams,
            Gr4FrontierRung, GR4_CORE3_SEQLOCK_MAGIC, GR4_CORE3_SEQLOCK_MAX_BOXES,
            GR4_CORE3_SEQLOCK_VERSION,
        };

        assert!(gr4_frontier_state_bytes() <= 512);

        // (a) H9 byte-verified GR IV v1.21 S2 shutter-open model.
        let s2_stock_sm23 =
            gr4_s2_shutter_open_breakdown(Gr4SensorMode::Sm23Caf200, 0, 2.8, false, false);
        let s2_h9_sm23 =
            gr4_s2_shutter_open_breakdown(Gr4SensorMode::Sm23Caf200, 0, 2.8, true, false);
        let s2_h9_sm26 =
            gr4_s2_shutter_open_breakdown(Gr4SensorMode::Sm26Caf400, 0, 2.8, true, false);
        let s2_h9_svr1 = gr4_s2_shutter_open_breakdown(Gr4SensorMode::Sm9Lv60, 1, 2.8, true, false);
        assert!(s2_stock_sm23.sm9_revert_ms >= 16.6 && s2_h9_sm23.sm9_revert_ms == 0.0);
        assert!((s2_h9_sm23.break_color_ms - 2.5).abs() < 0.05);
        assert!((s2_h9_sm26.break_color_ms - 1.25).abs() < 0.05);
        assert!((s2_h9_svr1.svr_reset_ms - 18.0).abs() < 1e-6);
        assert_eq!(gr4_aperture_stopdown_ms(2.8), 0.0);
        assert!((gr4_aperture_stopdown_ms(3.2) - 31.9).abs() < 0.2);
        assert!((gr4_aperture_stopdown_ms(16.0) - 73.7).abs() < 0.2);
        assert!(gr4_aperture_stopdown_ms(8.0) > gr4_aperture_stopdown_ms(5.6));

        // (b) H6 SetFocusCtrlMode(0) active-only energy: 0.0058 mWh per 20p @ 2,500 pps move
        // (`20.77 ms` at `1.0 W`, `0 W` hold), and `<= 2.5%` rolling duty cap on F6 pre-S1 tracking.
        let (active_ms, mwh_20p) = gr4_mode0_pre_s1_move_energy(20, GR4_ZAF_SLEW_PPS);
        assert!(
            (active_ms - 20.77).abs() < 0.05 && (mwh_20p - 0.00577).abs() < 0.0001,
            "20p @ 2500pps active_ms={active_ms:.3}, mWh={mwh_20p:.6}"
        );
        assert_eq!(gr4_mode0_pre_s1_move_energy(0, 2_500), (0.0, 0.0));
        let sc = jump_67p_scene(8.0, 0.55);
        let opts = Gr4EpisodeOpts {
            start_optical_pulse: GR4_INF_PULSE + 67,
            start_dir: MotorDir::Near,
            s1_phase_u_ms: 8.338,
            tol: Gr4PlantTolerance::nominal(),
            t_s2_capture_overhead_ms: 17.0,
            max_steps: 64,
        };
        let mut f6 = Gr4FrontierController::new(Gr4FrontierParams::from_alpha(
            Gr4FrontierRung::F6PreS1Mode0,
            0.55,
        ));
        let (pl6, st6) =
            run_gr4_regime_episode(&mut f6, &sc, opts, &mut SimRng::from_seed(0xF600_6843));
        let spec = CameraModel::Kb636.spec();
        assert_eq!(st6, AfStatus::Locked);
        assert!(pl6.extra_pre_s1_mwh > 0.0 && pl6.extra_pre_s1_mwh <= 0.025);
        assert!(pl6.pre_s1_duty() > 0.0 && pl6.pre_s1_duty() <= 0.025 + 1e-9);
        let coc6 = gr4_coc_um(
            pl6.optical_extension_um() - sc.subject_extension_um_at_ms(&spec, pl6.time_ms),
            sc.shooting_aperture_f,
        );
        assert!(pl6.time_ms < 20.0 && coc6 <= 11.4);

        // (c) H1 progressive 1..8-slot ZafWaveData stacking: non-stalling `min(target, valid)`,
        // real post-S1 VD time cost per stacked slot, and ~1/sqrt(K) tap noise reduction.
        struct StackProbe {
            seen_slots: Vec<u8>,
            seen_sd: Vec<f32>,
        }
        impl Gr4AfController for StackProbe {
            fn name(&self) -> &str {
                "stack_probe"
            }
            fn reset(&mut self, _ctx: &Gr4ControllerContext) {}
            fn on_s1(&mut self, _cached: Option<&AfFrameObs>) -> Gr4AfCommand {
                Gr4AfCommand::WaitFrames {
                    mode_req: None,
                    coadd_frames: 1,
                    discard_inflight: true,
                }
            }
            fn step(&mut self, obs: &AfFrameObs) -> Gr4AfCommand {
                let z = obs.zaf_profile.as_ref().expect("zaf profile");
                self.seen_slots.push(z.stacked_slots);
                self.seen_sd.push(z.tap_noise_sigma);
                if self.seen_slots.len() < 4 {
                    Gr4AfCommand::WaitFrames {
                        mode_req: None,
                        coadd_frames: 1,
                        discard_inflight: false,
                    }
                } else {
                    Gr4AfCommand::Finish(AfStatus::Locked)
                }
            }
            fn zaf_wave_stack_cap(&self) -> u8 {
                8
            }
        }
        let mut night_sc = jump_67p_scene(-2.5, 0.30);
        // Fast pre-S1 pan flushes the pre-S1 ring (`0` valid pre-S1 slots), so post-S1 frames
        // accumulate slots `1 -> 2 -> 3 -> 4` strictly one real VD at a time (never stalling).
        night_sc.pre_s1_gyro_rad_s = [2.0, 0.0];
        let mut sp = StackProbe {
            seen_slots: Vec::new(),
            seen_sd: Vec::new(),
        };
        let (spl, _) =
            run_gr4_regime_episode(&mut sp, &night_sc, opts, &mut SimRng::from_seed(0x41_6843));
        assert_eq!(sp.seen_slots, vec![1, 2, 3, 4]);
        assert!(spl.time_ms >= 4.0 * 16.675);
        assert!(
            sp.seen_sd[3] < sp.seen_sd[0] * 0.55,
            "4-frame stack must cut tap noise by ~1/sqrt(4)=0.5: {:?}",
            sp.seen_sd
        );

        // (d) H11 `0x50ac0100` Core 3 seqlock 5-mode zero-wait fallback.
        let mut boxes = [Core3SeqlockBox::ZERO; GR4_CORE3_SEQLOCK_MAX_BOXES];
        boxes[0] = Core3SeqlockBox {
            x0_q16: 24_000,
            y0_q16: 24_000,
            x1_q16: 40_000,
            y1_q16: 40_000,
            score_q15: 25_000,
            cls: 0,
            track_id: 1,
            vx_q15: 0,
            vy_q15: 0,
        };
        let roi = [16_384u16, 16_384, 49_152, 49_152];
        let good = Core3SeqlockRead {
            seq_before: 8,
            seq_after: 8,
            magic: GR4_CORE3_SEQLOCK_MAGIC,
            version: GR4_CORE3_SEQLOCK_VERSION,
            src_frame_id: 50,
            n_boxes: 1,
            flags: 0,
            boxes,
        };
        assert!(decode_core3_seqlock_q16(&[good], 52, 14_746, false, roi).is_ok());
        let mut torn = good;
        torn.seq_before = 9;
        assert_eq!(
            decode_core3_seqlock_q16(&[torn, torn], 52, 14_746, false, roi),
            Err(Core3SeqlockFallback::TornSequence)
        );
        let mut bad_hdr = good;
        bad_hdr.magic = 0;
        assert_eq!(
            decode_core3_seqlock_q16(&[bad_hdr], 52, 14_746, false, roi),
            Err(Core3SeqlockFallback::BadMagicOrVersion)
        );
        assert_eq!(
            decode_core3_seqlock_q16(&[good], 60, 14_746, false, roi),
            Err(Core3SeqlockFallback::StaleFrameAge)
        );
        assert_eq!(
            decode_core3_seqlock_q16(&[good], 52, 30_000, false, roi),
            Err(Core3SeqlockFallback::InvalidOrLowConfidence)
        );
        assert_eq!(
            decode_core3_seqlock_q16(&[good], 52, 14_746, true, roi),
            Err(Core3SeqlockFallback::FastPanInvalidated)
        );
        let hit_mask =
            decode_core3_seqlock_q16(&[good], 52, 14_746, false, [10_000, 10_000, 55_000, 55_000])
                .expect("valid overlapping box")
                .tile_mask;
        assert!(hit_mask != 0 && hit_mask < 0x1ff);
        assert_eq!(
            decode_core3_seqlock_q16(&[good], 52, 14_746, false, [0, 0, 4_000, 4_000])
                .expect("disjoint box gracefully falls back to full 3x3 0x1ff tile mask")
                .tile_mask,
            0x1ff
        );

        // (e) Aperture-aware SPRT: stopped down to f/8 (22p DR move), F5 locks in a single slew
        // faster than wide-open f/2.8 while maintaining critical sharpness (`<= 11.4 um`) at f/8.
        let mut sc28 = jump_67p_scene(8.0, 0.55);
        sc28.shooting_aperture_f = 2.8;
        let mut sc80 = sc28.clone();
        sc80.shooting_aperture_f = 8.0;
        let ap_opts = Gr4EpisodeOpts {
            start_optical_pulse: GR4_INF_PULSE + 22,
            start_dir: MotorDir::Far,
            s1_phase_u_ms: 8.338,
            tol: Gr4PlantTolerance {
                phase_gain_scale: 1.10,
                backlash_delta_pulses: 2,
                read_noise_scale: 1.2,
                cal_offset_pulses: 1.0,
            },
            t_s2_capture_overhead_ms: 17.0,
            max_steps: 32,
        };
        let mut c28 = Gr4FrontierController::new(Gr4FrontierParams::from_alpha(
            Gr4FrontierRung::F5VisionPrior,
            0.85,
        ));
        let mut c80 = Gr4FrontierController::new(Gr4FrontierParams::from_alpha(
            Gr4FrontierRung::F5VisionPrior,
            0.85,
        ));
        let (p28, _) = run_gr4_regime_episode(&mut c28, &sc28, ap_opts, &mut SimRng::from_seed(77));
        let (p80, _) = run_gr4_regime_episode(&mut c80, &sc80, ap_opts, &mut SimRng::from_seed(77));
        let coc80 = gr4_coc_um(
            p80.optical_extension_um() - sc80.subject_extension_um_at_ms(&spec, p80.time_ms),
            sc80.shooting_aperture_f,
        );
        assert!(
            p80.time_ms < p28.time_ms && coc80 <= 11.4,
            "aperture-aware SPRT must lock faster at f/8 ({:.2} ms, {:.2} um) than f/2.8 ({:.2} ms)",
            p80.time_ms,
            coc80,
            p28.time_ms
        );
    }

    #[test]
    fn m2c_r2_regression_parabola_s1_flyby_switch_ring_dir_and_baseline_isolation() {
        use gr_af_core::{
            decode_core3_seqlock_prior, decode_core3_seqlock_q16, gr4_s2_break_color_avg_ms,
            Core3SeqlockBox, Core3SeqlockFallback, Core3SeqlockRead, Gr4FrontierFrame,
            GR4_CORE3_SEQLOCK_MAGIC, GR4_CORE3_SEQLOCK_VERSION,
        };

        // P1-1: signed parabolic sub-tap interpolation on 49-tap ZAF curve.
        let mask_all = (1u64 << GR4_ZAF_CORR_TAPS) - 1;
        let mut asym = [0.0f32; GR4_ZAF_CORR_TAPS];
        asym[23] = 0.0;
        asym[24] = 1.0;
        asym[25] = 0.8;
        let (dz_asym, edge_asym, _, _) = summarize_49tap_profile(&asym, mask_all, 30.0);
        assert!(!edge_asym);
        assert!(
            (dz_asym - 10.0).abs() < 0.05,
            "expected +1/3 * 30 = +10.0 um, got {dz_asym:.4}"
        );
        for &true_shift in &[0.40_f64, -0.40_f64, 0.25_f64, -0.25_f64] {
            let mut gauss = [0.0f32; GR4_ZAF_CORR_TAPS];
            for (i, slot) in gauss.iter_mut().enumerate() {
                let d = (i as f64 - 24.0) - true_shift;
                *slot = (-0.5 * (d / 1.35).powi(2)).exp() as f32;
            }
            let (dz_g, _, _, _) = summarize_49tap_profile(&gauss, mask_all, 37.21);
            let est_shift = f64::from(dz_g) / 37.21;
            assert!(
                (est_shift - true_shift).abs() < 0.03,
                "shift={true_shift:+.2} -> est={est_shift:+.4}"
            );
        }

        // P1-2 + P1-5: non-[0, 1] ROI 3x3 tile mask parity (no double normalization), `cls <= 1`,
        // velocity-projected `Core3PriorQ16.bbox`, and `SM=20 SVR=1` break-color delay.
        let roi = [0.47, 0.47, 0.53, 0.53];
        let q16 = |v: f64| (v * 65_535.0 + 0.5) as u16;
        let roi_q = roi.map(q16);
        let mk_pkt = |b: [f64; 4], cls: u8, vx_q15: i16| Core3SeqlockRead {
            seq_before: 4,
            seq_after: 4,
            magic: GR4_CORE3_SEQLOCK_MAGIC,
            version: GR4_CORE3_SEQLOCK_VERSION,
            src_frame_id: 100,
            n_boxes: 1,
            flags: 0,
            boxes: [
                Core3SeqlockBox {
                    x0_q16: q16(b[0]),
                    y0_q16: q16(b[1]),
                    x1_q16: q16(b[2]),
                    y1_q16: q16(b[3]),
                    score_q15: 26_000,
                    cls,
                    track_id: 1,
                    vx_q15,
                    vy_q15: 0,
                },
                Core3SeqlockBox::ZERO,
                Core3SeqlockBox::ZERO,
                Core3SeqlockBox::ZERO,
            ],
        };
        let sc = jump_67p_scene(8.0, 0.55);
        let pl = Gr4MultiRatePlant::new_engaged(Gr4PlantInit {
            start_optical_pulse: GR4_INF_PULSE,
            start_dir: MotorDir::Near,
            ev: 8.0,
            af_aperture_f: 2.8,
            shooting_aperture_f: 2.8,
            s1_phase_u_ms: 8.338,
            tol: Gr4PlantTolerance::nominal(),
            l1_unlocked: true,
        });
        let base_obs = sample_gr4_frame_regime(
            &sc,
            &pl,
            Gr4RegimeReadReq {
                mode: pl.active_mode(),
                coadd_frames: 1,
                is_pre_s1_cached: false,
                t_mid_ms: 0.0,
                in_motion_blur_um: 0.0,
                obs_in_motion_blur_um: 0.0,
                lens_velocity_pps: 0.0,
            },
            &mut SimRng::from_seed(123),
        );
        for (bbox, expected_mask) in [
            ([0.49, 0.49, 0.51, 0.51], 0x010_u16),
            ([0.47, 0.47, 0.49, 0.49], 0x001_u16),
            ([0.51, 0.51, 0.53, 0.53], 0x100_u16),
        ] {
            let pkt = mk_pkt(bbox, 0, 0);
            let q = decode_core3_seqlock_q16(&[pkt], 101, 12_452, false, roi_q).unwrap();
            assert_eq!(q.tile_mask, expected_mask, "q16 mask for {bbox:?}");
            let sp = decode_core3_seqlock_prior(&[pkt], 101, 12_452, false, roi).unwrap();
            let mut o = base_obs.clone();
            o.subject_prior = Some(sp);
            let fr = Gr4FrontierFrame::from_obs(&o, None);
            assert_eq!(
                fr.subj_tile_mask, expected_mask,
                "from_obs mask for {bbox:?}"
            );
        }
        assert_eq!(
            decode_core3_seqlock_q16(
                &[mk_pkt([0.49, 0.49, 0.51, 0.51], 2, 0)],
                101,
                12_452,
                false,
                roi_q
            ),
            Err(Core3SeqlockFallback::InvalidOrLowConfidence)
        );
        let q_lead = decode_core3_seqlock_q16(
            &[mk_pkt([0.47, 0.49, 0.49, 0.51], 0, 328)],
            102,
            12_452,
            false,
            roi_q,
        )
        .unwrap();
        assert_eq!(q_lead.tile_mask, 0x010);
        assert!(
            q_lead.bbox.x0_q16 > q16(0.485),
            "projected bbox x0={}",
            q_lead.bbox.x0_q16
        );
        assert!(
            (gr4_s2_break_color_avg_ms(Gr4SensorMode::Sm20Caf50, 1)
                - 2.0 * gr4_s2_break_color_avg_ms(Gr4SensorMode::Sm20Caf50, 0))
            .abs()
                < 1e-6
        );

        // P1-3: S1 in-motion fly-by mode switch uses `switch_ready_ms = (T_LV - u) + mask_ms` and
        // clears `cruise_pps` when the motor finishes before post-mask `T_VD` completes.
        let mut p_s1 = pl.clone();
        p_s1.execute(Gr4AfCommand::MoveTo {
            target_pulse: GR4_INF_PULSE + 16,
            max_pps: GR4_ZAF_SLEW_PPS,
            flyby: true,
            in_motion_read: true,
            mode_req: Some(SensorModeRequest::new(Gr4SensorMode::Sm23Caf200, 0)),
        });
        let expected_s1_ms = GR4_ZAF_COMPUTE_MS
            + (Gr4SensorMode::Sm9Lv60.period_ms(0) - 8.338)
            + 2.0 * Gr4SensorMode::Sm23Caf200.period_ms(0);
        assert!(
            (p_s1.time_ms - expected_s1_ms).abs() < 0.02 && p_s1.cruise_pps == 0,
            "t={:.3} vs expected {:.3} ms, cruise_pps={}",
            p_s1.time_ms,
            expected_s1_ms,
            p_s1.cruise_pps
        );

        // P2-4a: `ZafWaveRegimeRing` flushes on `motor_dir` reversal at identical `commanded_pulse`
        // and caps total stacked raw frames at `GR4_ZAF_WAVE_RING_SLOTS` (8).
        let mut ring = ZafWaveRegimeRing::new();
        let taps = [0.5f32; GR4_ZAF_CORR_TAPS];
        let base_meta = ZafWaveSlotMeta {
            commanded_pulse: 100,
            motor_dir: MotorDir::Near,
            mode: SensorModeRequest::new(Gr4SensorMode::Sm9Lv60, 0),
            av_x10: 28,
            exposure_us: 16_000,
            coadd: 4,
            t_mid_ms: 0.0,
        };
        for k in 0..4 {
            let mut m = base_meta.clone();
            m.t_mid_ms = f64::from(k) * 66.7;
            let (_, _, used, _) = ring.push_and_coadd(&m, &taps, true, 8);
            assert!(
                used <= 2,
                "4-frame coadds must cap at 2 slots (8 raw frames), got {used}"
            );
        }
        let mut opp = base_meta;
        opp.motor_dir = MotorDir::Far;
        opp.t_mid_ms = 220.0;
        let (_, valid_opp, used_opp, _) = ring.push_and_coadd(&opp, &taps, true, 8);
        assert_eq!((valid_opp, used_opp), (1, 1));

        // P2-1b: Day-0 baseline output is bit-identical whether `scene.subject_hint` is Some or None.
        let mut sc_with = sc.clone();
        sc_with.subject_hint = Some(
            decode_core3_seqlock_prior(
                &[mk_pkt([0.47, 0.47, 0.49, 0.49], 0, 0)],
                101,
                12_452,
                false,
                roi,
            )
            .unwrap(),
        );
        let opts = Gr4EpisodeOpts {
            start_optical_pulse: GR4_INF_PULSE + 55,
            start_dir: MotorDir::Far,
            s1_phase_u_ms: 8.338,
            tol: Gr4PlantTolerance::nominal(),
            t_s2_capture_overhead_ms: 17.0,
            max_steps: 32,
        };
        let mut d_a =
            Gr4Day0Controller::new(Gr4Day0Params::canonical(Gr4Day0Rung::L4L2L1FastVerify));
        let mut d_b =
            Gr4Day0Controller::new(Gr4Day0Params::canonical(Gr4Day0Rung::L4L2L1FastVerify));
        let (pa, sa) = run_gr4_regime_episode(&mut d_a, &sc, opts, &mut SimRng::from_seed(999));
        let (pb, sb) =
            run_gr4_regime_episode(&mut d_b, &sc_with, opts, &mut SimRng::from_seed(999));
        assert_eq!(
            (sa, pa.optical_pulse, pa.time_ms.to_bits()),
            (sb, pb.optical_pulse, pb.time_ms.to_bits())
        );
    }

    #[test]
    fn m2d_raw_u16_ring_cap8_pulse_dir_flush_pan_shift_clip_and_causal_pre_s1_age() {
        use gr_af_core::gr4::{encode_zaf_strip_u16, GR4_ZAF_U16_CLIP};

        // 1. Canonical 16-bit ZafWaveData saturation code: `encode_zaf_strip_u16(0.98) == 48,497`.
        assert_eq!(encode_zaf_strip_u16(0.98), GR4_ZAF_U16_CLIP);
        assert_eq!(GR4_ZAF_U16_CLIP, 48_497);

        // 2. Stationary stacking caps at `stack_n <= 8`, flushes on `commanded_pulse` or
        //    `motor_dir` change, and invalidates/shifts under fast gyro pan.
        let mut ring = ZafWaveRawU16Ring {
            enabled: true,
            ..Default::default()
        };
        let n = 48usize;
        let mk_meta = |pulse: i32, dir: MotorDir, t_mid: f64| ZafWaveSlotMeta {
            commanded_pulse: pulse,
            motor_dir: dir,
            mode: SensorModeRequest::new(Gr4SensorMode::Sm9Lv60, 0),
            av_x10: 28,
            exposure_us: 16_000,
            coadd: 1,
            t_mid_ms: t_mid,
        };
        let geom = |t_ref: f64| RawStripGeom {
            strip_w: n,
            roi_w: 24,
            half_lag_pad: 12,
            max_lag: 12,
            rpt_full: 1,
            rpt_active: 1,
            in_box_mask: 0x0001,
            k_pd_um_per_px: 24.81,
            eff_age_ref_ms: t_ref,
            min_age_ms: 8.0,
        };
        let mut lu = vec![20_000u16; n];
        let mut ru = vec![20_000u16; n];
        lu[20] = GR4_ZAF_U16_CLIP;
        ru[24] = GR4_ZAF_U16_CLIP + 100;
        let mut last = None;
        for k in 0..10 {
            let t_end = (k as f64 + 1.0) * 16.675;
            let meta = mk_meta(120, MotorDir::Near, t_end - 8.0);
            let dx = ring.prepare_and_cam_dx(&meta, n, true, 0.0, 0.0);
            assert_eq!(dx, 0.0);
            ring.push_one_u16_slot(meta, lu.clone(), ru.clone(), true);
            last = Some(ring.coadd_recent(8, true, geom(t_end)));
        }
        let st8 = last.expect("stationary stack");
        assert_eq!(
            (st8.stack_n, st8.stacked_slots, st8.valid_ring_slots),
            (8, 8, 8)
        );
        assert_eq!(st8.clip_u16, 48_497);
        assert_ne!(st8.left_clip[0][0] & (1u32 << 20), 0);
        assert_ne!(st8.right_clip[0][0] & (1u32 << 24), 0);
        assert_eq!(st8.left_clip[0][0] & (1u32 << 19), 0);

        // `commanded_pulse` change flushes the ring to 1 slot.
        let m_pulse = mk_meta(121, MotorDir::Near, 200.0);
        let _ = ring.prepare_and_cam_dx(&m_pulse, n, true, 0.0, 0.0);
        ring.push_one_u16_slot(m_pulse, lu.clone(), ru.clone(), true);
        let st_p = ring.coadd_recent(8, true, geom(208.0));
        assert_eq!((st_p.stack_n, st_p.valid_ring_slots), (1, 1));

        // `motor_dir` reversal at identical `commanded_pulse` also flushes the ring to 1 slot.
        let m_dir = mk_meta(121, MotorDir::Far, 216.675);
        let _ = ring.prepare_and_cam_dx(&m_dir, n, true, 0.0, 0.0);
        ring.push_one_u16_slot(m_dir, lu.clone(), ru.clone(), true);
        let st_d = ring.coadd_recent(8, true, geom(224.675));
        assert_eq!((st_d.stack_n, st_d.valid_ring_slots), (1, 1));

        // Mild handshake accumulates non-zero horizontal pixel shift; fast pan flushes to 1 slot.
        let m_h = mk_meta(121, MotorDir::Far, 233.350);
        let dx_shake = ring.prepare_and_cam_dx(&m_h, n, true, 0.08, 608.4);
        let want_dx = 0.08 * 0.016_675 * 608.4 * GR4_LV_SR_RESIDUAL_GAIN;
        assert!(
            (dx_shake - want_dx).abs() < 1e-6 && dx_shake > 0.05,
            "handshake must shift raw strips: dx={dx_shake} vs {want_dx}"
        );
        ring.push_one_u16_slot(m_h, lu.clone(), ru.clone(), true);
        let m_pan = mk_meta(121, MotorDir::Far, 250.025);
        let dx_pan = ring.prepare_and_cam_dx(&m_pan, n, false, 0.9, 0.9);
        assert_eq!(dx_pan, 0.0);
        ring.push_one_u16_slot(m_pan, lu, ru, false);
        let st_pan = ring.coadd_recent(8, false, geom(258.025));
        assert_eq!((st_pan.stack_n, st_pan.valid_ring_slots), (1, 1));

        // 3. AC1(b): live pre-S1 `effective_age_ms` at negative timestamp `-u_ms` is strictly
        //    causal (`0.5*exp + 0.5*(K-1)*T_LV`, zero leak of future time-to-S1 `u_ms`).
        let mut reg_ring = ZafWaveRegimeRing::with_raw_strips(true);
        let sc = jump_67p_scene(6.0, 0.72);
        let plant = Gr4MultiRatePlant::new_engaged(Gr4PlantInit {
            start_optical_pulse: GR4_INF_PULSE + 30,
            start_dir: MotorDir::Near,
            ev: 6.0,
            af_aperture_f: 2.8,
            shooting_aperture_f: 2.8,
            s1_phase_u_ms: 9.5,
            tol: Gr4PlantTolerance::nominal(),
            l1_unlocked: true,
        });
        let mut rng = SimRng::from_seed(4242);
        let exp_ms = gr4_exposure_time_s(6.0, 2.8, plant.active_mode()) * 1e3;
        let mk_req = |t_mid_ms: f64| Gr4RegimeReadReq {
            mode: plant.active_mode(),
            t_mid_ms,
            coadd_frames: 1,
            in_motion_blur_um: 0.0,
            obs_in_motion_blur_um: 0.0,
            lens_velocity_pps: 0.0,
            is_pre_s1_cached: false,
        };
        let f1 = sample_gr4_frame_regime_with_ring(
            &sc,
            &plant,
            mk_req(-9.5 - 16.675 - 0.5 * exp_ms),
            Some(&mut reg_ring),
            8,
            &mut rng,
        );
        let zp1 = f1.zaf_profile.expect("zaf1");
        assert!(
            (f64::from(zp1.effective_age_ms) - 0.5 * exp_ms).abs() < 0.05,
            "live pre-S1 K=1 age {} != {}",
            zp1.effective_age_ms,
            0.5 * exp_ms
        );
        let f2 = sample_gr4_frame_regime_with_ring(
            &sc,
            &plant,
            mk_req(-9.5 - 0.5 * exp_ms),
            Some(&mut reg_ring),
            8,
            &mut rng,
        );
        let zp2 = f2.zaf_profile.expect("zaf2");
        let want_k2 = 0.5 * exp_ms + 0.5 * 16.675;
        assert!(
            (f64::from(zp2.effective_age_ms) - want_k2).abs() < 0.1,
            "live pre-S1 K=2 age {} != {}",
            zp2.effective_age_ms,
            want_k2
        );
        assert!(f2.zaf_raw.as_ref().is_some_and(|r| r.stack_n == 2));
    }
}
