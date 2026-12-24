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
    compute_cdaf_2d, correlate_1d_rows, roi_tile_centers_norm, CorrelationMode, PdafZoneInput,
    ReadoutScratch, PDAF_HALF_PUPIL_THROUGHPUT, TILE_WEIGHTS,
};
use gr_af_core::{
    gr4_caf_gain_q13, gr4_exposure_time_s, gr4_idle_lv_mode, gr4_motor_drive_ms,
    gr4_motor_drive_profile, gr4_pdaf_flux_e_per_s, gr4_pdaf_photoelectrons, AfFrameObs,
    AfObservation, AfStatus, CdafDetail, CdafSample, Gr4AfCommand, Gr4AfController,
    Gr4ControllerContext, Gr4PdspClass, MotorDir, PdafCorrCurve, PdafZoneSample, SensorModeRequest,
    SubjectPrior, GR4_CAF_SCAN_PPS, GR4_IMX571_READ_NOISE_E, GR4_INF_PULSE, GR4_MIN_COMPUTE_MS,
    GR4_NOMINAL_BACKLASH_PULSES, GR4_SETTLE_MS, GR4_SOFT_MAX_PULSE, GR4_SOFT_MIN_PULSE,
    GR4_UM_PER_PULSE, GR4_ZAF_COMPUTE_MS, GR4_ZAF_SLEW_PPS, PDAF_CORR_CURVE_BINS,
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
/// BU24038GW focus-stepper active phase drive power (`mW`, 3.3 V microstep coil drive).
pub const BU24038GW_DRIVE_MW: f64 = 180.0;
/// BU24038GW focus-stepper settle/damping hold power (`mW`).
pub const BU24038GW_SETTLE_MW: f64 = 35.0;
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
            subject_prior,
        }
    }

    /// Executes an opt-in pre-S1 background tracking move triggered by the latest completed
    /// pre-S1 LiveView frame at `t = -s1_phase_u_ms`. Accumulates `extra_pre_s1_mwh` and
    /// `pre_s1_pulses`; if the move has not finished by S1 (`t = 0`), carries the remaining
    /// mechanical travel + settle time into post-S1 `time_ms` / `motor_ms` (no instantaneous warp).
    pub fn apply_pre_s1_move(&mut self, target_pulse: i32, max_pps: u16) -> Gr4MoveRecord {
        let rec = self.drive_motor(target_pulse, max_pps, false, true);
        if rec.motor_pulses_moved > 0 {
            self.pre_s1_pulses += rec.motor_pulses_moved;
            self.extra_pre_s1_mwh += rec.energy_mwh;
            let spillover_ms = (GR4_MIN_COMPUTE_MS + rec.elapsed_ms - self.s1_phase_u_ms).max(0.0);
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
        // Skip the high-speed (> 1,500 pps) trapezoidal ramp only when already ramped to at least
        // `applied_pps` in the same direction; starting from rest, reversing, or stepping after a
        // short pull-in move always pays the full ramp.
        let continuous_same_dir = self.unsettled
            && !reversed
            && self.cruise_pps > GR4_CAF_SCAN_PPS
            && self.cruise_pps >= applied_pps;
        let (drive_ms, achieved_pps) =
            gr4_motor_drive_profile(moved, applied_pps, continuous_same_dir);
        let settle_ms = if flyby {
            self.unsettled = true;
            self.cruise_pps = achieved_pps;
            0.0
        } else {
            self.unsettled = false;
            self.cruise_pps = 0;
            GR4_SETTLE_MS
        };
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
                let mask_ms = self.switch_mode(mode_req);
                let t_vd = self.active_mode.period_ms();
                let exp_s = gr4_exposure_time_s(self.ev, self.af_aperture_f, self.active_mode);
                let exp_ms = exp_s * 1e3;
                // 1-VD mode-switch mask overlaps motor slew when issued at slew start.
                let pre_ms = rec.elapsed_ms.max(mask_ms);
                self.motor_ms += rec.elapsed_ms;

                let signed_v = match self.dir {
                    MotorDir::Near => f64::from(rec.applied_pps),
                    MotorDir::Far => -f64::from(rec.applied_pps),
                };
                let (extra_sensor_ms, true_blur_um, obs_blur_um, vel_pps) = if in_motion_read
                    && flyby
                    && rec.motor_pulses_moved > 0
                    && rec.drive_ms > mask_ms
                {
                    let overlap = (rec.drive_ms - mask_ms).min(t_vd);
                    let tail_ms = (t_vd - overlap).max(0.0);
                    let raw_slew_p = f64::from(rec.applied_pps) * exp_s;
                    let true_slew_p =
                        raw_slew_p.min(f64::from(rec.optical_pulses_moved.unsigned_abs()));
                    // Open-loop blur reported in `AfFrameObs` uses commanded motor pulses only
                    // so hidden per-unit `true_backlash_pulses` is never leaked on reversal.
                    let obs_slew_p = raw_slew_p.min(f64::from(rec.motor_pulses_moved));
                    if tail_ms > 0.0 {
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
                let t_vd = self.active_mode.period_ms();
                let exp_ms =
                    gr4_exposure_time_s(self.ev, self.af_aperture_f, self.active_mode) * 1e3;
                let non_overlap = (mask_ms - tot_motor).max(0.0);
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
}

/// Draws calibrated IMX571 shot + read noise over a rendered 2D [`NoiselessFrame`] and builds a
/// strictly camera-observable [`AfFrameObs`] (including the 15-bin [`PdafCorrCurve`], H/V 3×3
/// CDAF, PDSP grid class density, and hidden per-trial manufacturing tolerances).
pub fn sample_gr4_frame_2d(
    frame: &NoiselessFrame,
    plant: &Gr4MultiRatePlant,
    params: &Gr4Readout2dParams<'_>,
    scratch: &mut ReadoutScratch,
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

    if pdaf_on {
        let mut l_ptrs: Vec<&[f32]> = Vec::with_capacity(rpt_active);
        let mut r_ptrs: Vec<&[f32]> = Vec::with_capacity(rpt_active);
        let n_lags = 2 * g.pdaf_max_lag + 1;
        let mut agg_zncc = vec![0.0f64; n_lags];
        let mut agg_w = 0.0f64;
        let mut agg_sec = 0.0f64;

        for ty in 0..3 {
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
                l_ptrs.clear();
                r_ptrs.clear();
                let mut sum_u = 0.0f64;
                let mut cnt_u = 0usize;
                let mut cnt_tot = 0usize;
                for ri in 0..rpt_active {
                    let row_idx = ty * rpt_full + ri;
                    let lr = &scratch.noisy_left[row_idx * pw..(row_idx + 1) * pw];
                    let rr = &scratch.noisy_right[row_idx * pw..(row_idx + 1) * pw];
                    for x in x0..x1 {
                        for v in [lr[x], rr[x]] {
                            cnt_tot += 1;
                            if v < ADC_CLIP_THRESHOLD {
                                sum_u += f64::from(v);
                                cnt_u += 1;
                            }
                        }
                    }
                    l_ptrs.push(lr);
                    r_ptrs.push(rr);
                }
                let mu_pd = if cnt_u > 0 {
                    (sum_u / (cnt_u as f64)).max(0.0)
                } else {
                    1.0
                };
                let unclip_frac = (cnt_u as f64) / (cnt_tot.max(1) as f64);
                let var_pd = (unclip_frac * params.nominal_exposure.pixel_var_norm(mu_pd, k))
                    .max(params.nominal_exposure.read_var_norm / f64::from(k) * 0.25);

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
    plant.make_frame_obs(
        obs,
        Gr4FrameStamp {
            mode,
            is_pre_s1_cached: params.is_pre_s1_cached,
            frame_age_ms: params.frame_age_ms,
            in_motion_blur_um: params.in_motion_blur_um,
            lens_velocity_pps: params.lens_velocity_pps,
        },
        corr_curve,
    )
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

/// Samples a strictly observable [`AfFrameObs`] from [`Gr4RegimeScene`] under exact GR IV
/// `T_exp <= T_VD` exposure capping, IMX571 `1.1 e⁻` HCG shot+read noise, in-motion slew blur,
/// handheld pan smear, and hidden per-trial manufacturing tolerances.
pub fn sample_gr4_frame_regime(
    scene: &Gr4RegimeScene,
    plant: &Gr4MultiRatePlant,
    req: Gr4RegimeReadReq,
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

    if pdaf_on && row_frac > 0.0 {
        let horiz_factor = (2.0 * hv).clamp(0.0, 1.4).sqrt();
        let c_horiz = scene.scene_contrast * horiz_factor;
        let obs_slew_atten = 1.0 / (1.0 + (req.obs_in_motion_blur_um / 52.0).powi(2)).sqrt();
        // Accumulate active in-box tile lobes `(biased_dz, weight, snr_weight)` for the noisy
        // fixed-grid global correlation curve (including distractors and speculars; zero truth leak).
        let mut curve_lobes: [(f64, f64); 9] = [(0.0, 0.0); 9];
        let mut n_lobes = 0usize;
        let mut lobe_w_sum = 0.0;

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
            curve_lobes[n_lobes] = (biased_dz, lw);
            n_lobes += 1;
            lobe_w_sum += lw;

            let n_eff_tile = 48.0 * row_frac * kf;
            // GR IV PDSP H_log2=6 zones maintain correlation across ±1,400 µm (~±190p) ZAF range.
            let blur_atten_true =
                pan_atten * slew_atten / (1.0 + (true_dz.abs() / 1_400.0).powf(1.35));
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
            let snr_roi = gr4_pdaf_snr_at_exp_s(
                scene.ev,
                scene.af_aperture_f,
                exp_s,
                144.0 * (n_lobes as f64 / 9.0) * row_frac * kf,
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
                let vf = (sig + n_sd * rng.standard_normal()).clamp(-1.0, 1.0) as f32;
                *gslot = vf;
                if vf > best_v {
                    best_v = vf;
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
        }
    } else {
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
    plant.make_frame_obs(
        obs,
        Gr4FrameStamp {
            mode: m,
            is_pre_s1_cached,
            frame_age_ms,
            in_motion_blur_um: req.obs_in_motion_blur_um,
            lens_velocity_pps,
        },
        corr_curve,
    )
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

    // Deliver the latest completed pre-S1 idle LiveView frame (integrated at `-frame_age_ms`).
    let pre_req = Gr4RegimeReadReq {
        mode: plant.idle_lv_mode(),
        coadd_frames: 1,
        is_pre_s1_cached: true,
        t_mid_ms: -plant.pre_s1_frame_age_ms(),
        in_motion_blur_um: 0.0,
        obs_in_motion_blur_um: 0.0,
        lens_velocity_pps: 0.0,
    };
    let pre_frame = sample_gr4_frame_regime(scene, &plant, pre_req, rng);
    let on_s1_cache = if let Some(pre_cmd) = controller.observe_pre_s1(&pre_frame) {
        let rec = plant.apply_pre_s1_move(pre_cmd.target_pulse, pre_cmd.max_pps);
        if rec.motor_pulses_moved > 0 {
            // The pre-S1 frame was integrated before the move (now stale for the new lens pose);
            // only deliver a new pre-S1 frame if a full post-move LV period could complete prior
            // to S1 (`t = 0`), and never grant a free second noise draw on a 0-pulse no-op.
            let t_lv = plant.idle_lv_mode().period_ms();
            let rem_before_s1 = plant.s1_phase_u_ms() - (GR4_MIN_COMPUTE_MS + rec.elapsed_ms);
            if rem_before_s1 >= t_lv {
                let exp_ms =
                    gr4_exposure_time_s(scene.ev, scene.af_aperture_f, plant.idle_lv_mode()) * 1e3;
                let post_move_req = Gr4RegimeReadReq {
                    t_mid_ms: -(rem_before_s1 - t_lv + 0.5 * exp_ms),
                    ..pre_req
                };
                Some(sample_gr4_frame_regime(scene, &plant, post_move_req, rng))
            } else {
                None
            }
        } else {
            Some(pre_frame)
        }
    } else {
        Some(pre_frame)
    };

    let mut cmd = controller.on_s1(on_s1_cache.as_ref());
    for _ in 0..opts.max_steps {
        let tr = plant.execute(cmd);
        if let Some(status) = tr.finished {
            return (plant, status);
        }
        let frame = sample_gr4_frame_regime(
            scene,
            &plant,
            Gr4RegimeReadReq {
                mode: plant.active_mode(),
                coadd_frames: tr.coadd_frames,
                is_pre_s1_cached: false,
                t_mid_ms: tr.integration_mid_ms,
                in_motion_blur_um: tr.in_motion_blur_um,
                obs_in_motion_blur_um: tr.obs_in_motion_blur_um,
                lens_velocity_pps: tr.lens_velocity_pps,
            },
            rng,
        );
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
}
