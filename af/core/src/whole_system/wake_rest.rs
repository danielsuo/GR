//! Stage 1 — Camera-agnostic `#![no_std]` zero-heap [`WakeRestGate`]: battery-clean idle/preview
//! power state machines (`ZeroIdleReturnHome`, `RaiseToShoot`, `ContinuousTrack`), reusing
//! [`PreS1ParkMode`], [`PreS1ParkPrior::shrink_scene`], [`expected_laplace_dist_gain_um`],
//! [`AfqwSceneSignature`], [`PreS1Ledger`], and [`KpActuatorPose`] with exact SI-mJ motor + CPU
//! energy and rolling `10 s <= 2.5%` motor-duty accounting.

#![forbid(unsafe_code)]

use crate::bayes::{
    expected_laplace_dist_gain_um, AfqwFusionConfig, AfqwSceneSignature, KpActuatorPose,
    PreS1Ledger, PreS1ParkMode, PreS1ParkPrior, PreS1SceneCandidate, PreS1SceneQuality,
    PreS1ShrinkageConfig, GYRO_PAN_GATE_RAD_S,
};
#[cfg(not(feature = "std"))]
use crate::math::FloatExt;
use crate::profile::{ActuatorKind, CameraProfile, OperatingMode};
use crate::readout::{
    PreTriggerMotorCmd, PRE_TRIGGER_DUTY_WINDOW_MS, PRE_TRIGGER_MAX_DUTY,
    PRE_TRIGGER_MIN_COOLDOWN_MS, PRE_TRIGGER_MIN_PERIOD_MS, PRE_TRIGGER_MIN_STABLE_MS,
};
use crate::types::MotorDir;
use serde::{Deserialize, Serialize};

use super::{
    clamp_ordered, safe_critical_half_dof_um, safe_f_number, safe_normal_stroke_um,
    safe_standard_half_dof_um,
};

/// Battery-clean idle/preview power mode governed by [`WakeRestGate`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IdlePowerMode {
    /// Default street mode: `0.0 mW` idle motor + CPU; executes at most **one** post-shot return
    /// to optics home ([`PreS1ParkMode`]) after a close-up/macro lock and quiet release dwell
    /// (`~2,000 ms`), cancelled immediately on pan/walk or new S1 half-press, then sleeps at `0.0 mW`.
    #[default]
    ZeroIdleReturnHome,
    /// Event-gated lift-to-eye mode: `0.0 mW` while still, walking, or panning; a coherent gyro
    /// lift-and-level + quiet settle gesture arms **one** pre-focus/park update inside a bounded
    /// window (`~1,500 ms`), then sleeps at `0.0 mW` until lowered and raised again.
    RaiseToShoot,
    /// Continuous preview/half-press tracking: active while half-pressed or toggled on, enforcing
    /// a rolling `10 s <= 2.5%` motor-duty cap, Laplace benefit-vs-mJ energy deadband, and instant
    /// gyro/scene-jump pan sleep.
    ContinuousTrack,
}

impl IdlePowerMode {
    /// Stable lowercase identifier for telemetry and scorecards.
    pub const fn slug(self) -> &'static str {
        match self {
            Self::ZeroIdleReturnHome => "zero_idle_return_home",
            Self::RaiseToShoot => "raise_to_shoot",
            Self::ContinuousTrack => "continuous_track",
        }
    }
}

/// Camera-agnostic configuration for [`WakeRestGate`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WakeRestConfig {
    /// Active battery/idle mode.
    pub mode: IdlePowerMode,
    /// Pure-optics resting prior used for post-macro return and raise/preview shrinkage.
    pub home_mode: PreS1ParkMode,
    /// Empirical-Bayes shrinkage used when blending a coarse scene/size preview cue with home.
    pub shrinkage: PreS1ShrinkageConfig,
    /// Quiet post-release dwell before the single post-macro return move (`ms`, default `2_000`).
    pub return_home_dwell_ms: f64,
    /// Minimum extension beyond optics home (in standard half-DoF multiples) to classify a
    /// completed shot as close-up/macro for [`IdlePowerMode::ZeroIdleReturnHome`].
    pub macro_arm_std_dof_mult: f64,
    /// Minimum extension beyond optics home (as a fraction of normal focus stroke) to classify a
    /// completed shot as close-up/macro.
    pub macro_arm_stroke_frac: f64,
    /// Minimum gyro angular speed initiating a lift-to-eye impulse (`rad/s`).
    pub raise_lift_min_rad_s: f64,
    /// Upper gyro angular speed above which motion is treated as whip-pan/shake (`rad/s`).
    pub raise_whip_max_rad_s: f64,
    /// Minimum coherent lift duration (`ms`).
    pub raise_min_lift_ms: f64,
    /// Maximum lift duration before sustained motion is classified as walk/pan (`ms`).
    pub raise_max_lift_ms: f64,
    /// Minimum integrated lift rotation angle (`rad`).
    pub raise_min_angle_rad: f64,
    /// Maximum residual gyro rate during post-lift quiet settle (`rad/s`).
    pub raise_settle_rad_s: f64,
    /// Required quiet settle hold after lift before opening the 1-shot window (`ms`).
    pub raise_settle_hold_ms: f64,
    /// Maximum pitch tilt from horizontal accepted as level (`rad`, ~`26°`).
    pub raise_max_tilt_rad: f64,
    /// Pitch tilt from horizontal indicating the camera was lowered after a raise (`rad`, ~`40°`).
    pub raise_lower_tilt_rad: f64,
    /// Bounded active window for the single raise-to-shoot pre-focus/park update (`ms`, `1_500`).
    pub raise_window_ms: f64,
    /// Optional grace period at the start of the raise window to wait for a tracker target before
    /// falling back to pure optics home (`ms`).
    pub raise_target_grace_ms: f64,
    /// Minimum cooldown before a subsequent lower+raise cycle may re-arm (`ms`).
    pub raise_rearm_cooldown_ms: f64,
    /// Quiet duration required to exit walk/whip-pan motion lockout (`ms`).
    pub motion_lockout_clear_ms: f64,
    /// Gyro pan sleep/cancel threshold (`rad/s`, defaults to `GYRO_PAN_GATE_RAD_S`).
    pub pan_gate_rad_s: f64,
    /// Rolling duty window (`ms`, defaults to `10_000 ms`).
    pub duty_window_ms: f64,
    /// Maximum rolling motor active duty fraction (hard-capped at `PRE_TRIGGER_MAX_DUTY = 0.025`).
    pub max_duty_fraction: f64,
    /// Minimum steady hold before a continuous-track move (`ms`).
    pub min_stable_ms: f64,
    /// Minimum inter-move spacing during toggled pre-S1 continuous preview (`ms`).
    pub preview_min_period_ms: f64,
    /// Minimum inter-move spacing while S1 is actively half-pressed (`ms`).
    pub half_press_min_period_ms: f64,
    /// Minimum critical-DoF deadband multiple for preview moves.
    pub min_deadband_dof: f64,
    /// Minimum displacement-to-dispersion ratio `|dz| / b_eff` for preview moves.
    pub min_snr_dz: f64,
    /// Minimum Laplace expected saved post-S1 time per net extra motor millijoule (`ms / mJ`;
    /// `1.0 ms/mJ == 3_600 ms/mWh`, matching [`AfqwFusionConfig::balanced`]).
    pub min_saved_ms_per_extra_mj: f64,
    /// Maximum target dispersion (in critical half-DoF multiples) warranting anti-backlash pullback.
    pub seat_max_sigma_dof: f64,
    /// Optional ambient temperature (`°C`) for cold-temperature slew derating.
    pub ambient_temp_c: Option<f64>,
}

impl Default for WakeRestConfig {
    fn default() -> Self {
        Self::for_mode(IdlePowerMode::ZeroIdleReturnHome)
    }
}

impl WakeRestConfig {
    /// Canonical configuration for `mode` using `PreS1ParkMode::ExpectedTravel` optics home.
    pub const fn for_mode(mode: IdlePowerMode) -> Self {
        Self {
            mode,
            home_mode: PreS1ParkMode::ExpectedTravel,
            shrinkage: PreS1ShrinkageConfig::balanced(),
            return_home_dwell_ms: 2_000.0,
            macro_arm_std_dof_mult: 2.5,
            macro_arm_stroke_frac: 0.18,
            raise_lift_min_rad_s: 0.45,
            raise_whip_max_rad_s: 3.20,
            raise_min_lift_ms: 80.0,
            raise_max_lift_ms: 1_050.0,
            raise_min_angle_rad: 0.18,
            raise_settle_rad_s: 0.11,
            raise_settle_hold_ms: 150.0,
            raise_max_tilt_rad: 0.45,
            raise_lower_tilt_rad: 0.70,
            raise_window_ms: 1_500.0,
            raise_target_grace_ms: 240.0,
            raise_rearm_cooldown_ms: 1_500.0,
            motion_lockout_clear_ms: 450.0,
            pan_gate_rad_s: GYRO_PAN_GATE_RAD_S,
            duty_window_ms: PRE_TRIGGER_DUTY_WINDOW_MS,
            max_duty_fraction: PRE_TRIGGER_MAX_DUTY,
            min_stable_ms: PRE_TRIGGER_MIN_STABLE_MS,
            preview_min_period_ms: PRE_TRIGGER_MIN_PERIOD_MS,
            half_press_min_period_ms: PRE_TRIGGER_MIN_COOLDOWN_MS,
            min_deadband_dof: 1.50,
            min_snr_dz: 0.90,
            min_saved_ms_per_extra_mj: 1.0,
            seat_max_sigma_dof: 1.50,
            ambient_temp_c: None,
        }
    }

    /// Sanitizes any non-finite or out-of-range fields fail-closed (always enforcing `<= 2.5%` duty).
    pub fn sanitized(mut self) -> Self {
        let pos_or = |v: f64, d: f64, lo: f64, hi: f64| -> f64 {
            if v.is_finite() {
                clamp_ordered(v, lo, hi)
            } else {
                clamp_ordered(d, lo, hi)
            }
        };
        if !self.shrinkage.is_valid() {
            self.shrinkage = PreS1ShrinkageConfig::balanced();
        }
        self.return_home_dwell_ms = pos_or(self.return_home_dwell_ms, 2_000.0, 50.0, 60_000.0);
        self.macro_arm_std_dof_mult = pos_or(self.macro_arm_std_dof_mult, 2.5, 0.5, 50.0);
        self.macro_arm_stroke_frac = pos_or(self.macro_arm_stroke_frac, 0.18, 0.02, 0.95);
        self.raise_lift_min_rad_s = pos_or(self.raise_lift_min_rad_s, 0.45, 0.10, 10.0);
        self.raise_whip_max_rad_s = pos_or(
            self.raise_whip_max_rad_s,
            3.20,
            self.raise_lift_min_rad_s + 0.1,
            30.0,
        );
        self.raise_min_lift_ms = pos_or(self.raise_min_lift_ms, 80.0, 16.0, 5_000.0);
        self.raise_max_lift_ms = pos_or(
            self.raise_max_lift_ms,
            1_050.0,
            self.raise_min_lift_ms + 16.0,
            10_000.0,
        );
        self.raise_min_angle_rad =
            pos_or(self.raise_min_angle_rad, 0.18, 0.05, core::f64::consts::PI);
        self.raise_settle_rad_s = pos_or(
            self.raise_settle_rad_s,
            0.11,
            0.01,
            self.raise_lift_min_rad_s,
        );
        self.raise_settle_hold_ms = pos_or(self.raise_settle_hold_ms, 150.0, 16.0, 5_000.0);
        self.raise_max_tilt_rad = pos_or(self.raise_max_tilt_rad, 0.45, 0.05, 1.50);
        self.raise_lower_tilt_rad = pos_or(
            self.raise_lower_tilt_rad,
            0.70,
            self.raise_max_tilt_rad + 0.05,
            1.57,
        );
        self.raise_window_ms = pos_or(self.raise_window_ms, 1_500.0, 50.0, 15_000.0);
        self.raise_target_grace_ms =
            pos_or(self.raise_target_grace_ms, 240.0, 0.0, self.raise_window_ms);
        self.raise_rearm_cooldown_ms =
            pos_or(self.raise_rearm_cooldown_ms, 1_500.0, 100.0, 60_000.0);
        self.motion_lockout_clear_ms = pos_or(self.motion_lockout_clear_ms, 450.0, 50.0, 10_000.0);
        self.pan_gate_rad_s = pos_or(self.pan_gate_rad_s, GYRO_PAN_GATE_RAD_S, 0.02, 10.0);
        self.duty_window_ms = pos_or(
            self.duty_window_ms,
            PRE_TRIGGER_DUTY_WINDOW_MS,
            1_000.0,
            60_000.0,
        );
        self.max_duty_fraction = pos_or(
            self.max_duty_fraction,
            PRE_TRIGGER_MAX_DUTY,
            0.0,
            PRE_TRIGGER_MAX_DUTY,
        );
        self.min_stable_ms = pos_or(self.min_stable_ms, PRE_TRIGGER_MIN_STABLE_MS, 0.0, 5_000.0);
        self.preview_min_period_ms = pos_or(
            self.preview_min_period_ms,
            PRE_TRIGGER_MIN_PERIOD_MS,
            50.0,
            30_000.0,
        );
        self.half_press_min_period_ms = pos_or(
            self.half_press_min_period_ms,
            PRE_TRIGGER_MIN_COOLDOWN_MS,
            16.0,
            30_000.0,
        );
        self.min_deadband_dof = pos_or(self.min_deadband_dof, 1.50, 0.25, 25.0);
        self.min_snr_dz = pos_or(self.min_snr_dz, 0.90, 0.0, 10.0);
        self.min_saved_ms_per_extra_mj = pos_or(self.min_saved_ms_per_extra_mj, 1.0, 0.0, 100.0);
        self.seat_max_sigma_dof = pos_or(self.seat_max_sigma_dof, 1.50, 0.0, 20.0);
        if self.ambient_temp_c.is_some_and(|t| !t.is_finite()) {
            self.ambient_temp_c = None;
        }
        self
    }
}

/// Optional causal preview/pre-focus target supplied to [`WakeRestGate`] during
/// [`IdlePowerMode::RaiseToShoot`] or [`IdlePowerMode::ContinuousTrack`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WakeRestTarget {
    /// Target focus extension from infinity (`µm`).
    pub target_z_um: f64,
    /// Calibrated 1-sigma / Laplace dispersion (`µm`, strictly positive).
    pub dispersion_um: f64,
    /// Confidence, bimodality, and specular quality factors for optics-prior shrinkage.
    pub quality: PreS1SceneQuality,
    /// `true` when derived from direct/borrowed optical phase or verified contrast; `false` when a
    /// coarse scene/size cue that must be shrunk toward [`PreS1ParkPrior`].
    pub is_direct_optical: bool,
}

impl WakeRestTarget {
    /// Constructs a direct optical (phase/contrast) target candidate.
    pub const fn optical(target_z_um: f64, dispersion_um: f64, confidence: f64) -> Self {
        Self {
            target_z_um,
            dispersion_um,
            quality: PreS1SceneQuality {
                conf: confidence,
                p_bimodal: 0.0,
                p_spec_lowt: 0.0,
            },
            is_direct_optical: true,
        }
    }

    /// Constructs a coarse scene/size candidate shrunk against [`PreS1ParkPrior`].
    pub const fn coarse_scene(
        target_z_um: f64,
        dispersion_um: f64,
        quality: PreS1SceneQuality,
    ) -> Self {
        Self {
            target_z_um,
            dispersion_um,
            quality,
            is_direct_optical: false,
        }
    }
}

/// Per-tick causal inputs for [`WakeRestGate::step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WakeRestObs {
    /// Monotonic frame timestamp (`ms`).
    pub timestamp_ms: f64,
    /// Elapsed inter-frame period (`ms`).
    pub frame_dt_ms: f64,
    /// Current open-loop commanded actuator position (steps).
    pub commanded_pulse: i32,
    /// Most recent actuator travel direction.
    pub motor_dir: MotorDir,
    /// Active shooting aperture f-number.
    pub aperture_f: f64,
    /// Gyro angular rates `[yaw, pitch]` in `rad/s` (ignored when `!profile.imu().present`).
    pub gyro_rad_s: [f64; 2],
    /// Optional camera pitch angle from level horizon (`rad`, `0.0` = level, `> 0.7` = lowered).
    pub pitch_from_horizon_rad: Option<f64>,
    /// Optional gait/accelerometer walking flag (`true` cancels return-home and locks out raise).
    pub walking_detected: bool,
    /// `true` while shutter button S1 is half-pressed.
    pub s1_pressed: bool,
    /// `true` when photographer enabled continuous preview tracking (only consulted in
    /// [`IdlePowerMode::ContinuousTrack`]).
    pub continuous_enabled: bool,
    /// Active ROI overlaps the camera's PDAF region (and camera has PDAF).
    pub in_pdaf_region: bool,
    /// Scene exposure value (`EV100`).
    pub ev: f64,
    /// Mean normalized ROI luma (`[0, 1]`).
    pub mean_luma: f64,
    /// Optional `4×4` low-frequency causal scene signature for pan/cut detection.
    pub scene_sig: Option<AfqwSceneSignature>,
    /// Optional preview/pre-focus target candidate (ignored in `ZeroIdleReturnHome`).
    pub target: Option<WakeRestTarget>,
    /// Optional active AF/vision CPU compute duration executed on this frame (`µs`), billed only
    /// when the gate is awake (`0.0 mJ` when asleep).
    pub active_cpu_us: f64,
    /// Optional active operating mode (`OperatingMode::LowPower` suppresses pre-S1 tracking).
    pub operating_mode: Option<OperatingMode>,
}

impl WakeRestObs {
    /// Minimal idle tick constructor with zero active CPU and no preview target.
    pub const fn idle(
        timestamp_ms: f64,
        frame_dt_ms: f64,
        commanded_pulse: i32,
        motor_dir: MotorDir,
        aperture_f: f64,
        gyro_rad_s: [f64; 2],
    ) -> Self {
        Self {
            timestamp_ms,
            frame_dt_ms,
            commanded_pulse,
            motor_dir,
            aperture_f,
            gyro_rad_s,
            pitch_from_horizon_rad: None,
            walking_detected: false,
            s1_pressed: false,
            continuous_enabled: false,
            in_pdaf_region: true,
            ev: 8.0,
            mean_luma: 0.35,
            scene_sig: None,
            target: None,
            active_cpu_us: 0.0,
            operating_mode: None,
        }
    }
}

/// Typed per-tick decision emitted by [`WakeRestGate::step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WakeRestDecision {
    /// Gate is asleep at `0.0 mW` (`0` motor commands, `0` tracker wakeups).
    Asleep,
    /// Waiting out quiet post-macro dwell before the single return to optics home (`0.0 mW`).
    ReturnHomeDwelling,
    /// Executed the single post-macro return-to-home move; now sleeping at `0.0 mW`.
    ReturnHomeMoved,
    /// Cancelled a pending return-home or raise window due to pan, walk, or scene jump (`0.0 mW`).
    CancelledByMotion,
    /// Cancelled a pending return-home or raise window due to a new S1 half-press.
    CancelledByS1,
    /// Monitoring a gyro lift-to-eye gesture or post-lift settle (`0.0 mW` AF/vision).
    RaiseDetecting,
    /// Inside the bounded `~1,500 ms` raise-to-shoot window awaiting/evaluating the single update.
    RaiseArmedWaiting,
    /// Executed the single raise-to-shoot pre-focus/park move; now sleeping at `0.0 mW`.
    RaisePreFocusMoved,
    /// Bounded raise-to-shoot window elapsed without moving; returned to `0.0 mW` sleep.
    RaiseWindowExpired,
    /// Continuous-track mode instantaneously sleeping due to gyro pan, walk, or scene jump.
    PanSleep,
    /// Continuous-track mode awake and stabilizing or holding after cooldown.
    ContinuousStandby,
    /// Continuous-track mode emitted a duty-capped, energy-justified tracking/park move.
    ContinuousMoved,
    /// Candidate move skipped because displacement or Laplace travel gain was below mJ deadband.
    BelowEnergyDeadband,
    /// Candidate move suppressed to preserve the rolling `10 s <= 2.5%` motor-duty cap.
    DutyBudgetExceeded,
    /// Non-finite or invalid frame observation rejected fail-closed (`0` moves).
    InvalidObservation,
}

/// Output of a single [`WakeRestGate::step`] tick.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WakeRestOutput {
    /// Optional profile-clamped, slew-clamped, backlash-aware motor move.
    pub motor_cmd: Option<PreTriggerMotorCmd>,
    /// Typed state-machine decision for this tick.
    pub decision: WakeRestDecision,
    /// Whether Stage-2 vision tracking / Stage-3 preview readout should run (`false` = `0.0 mW`).
    pub wake_tracker: bool,
    /// `true` when a pan, walk, or scene jump invalidated stale preview belief on this tick.
    pub flushed_belief: bool,
    /// Motor active drive duration billed on this tick (`ms`).
    pub step_motor_active_ms: f64,
    /// Active motor drive electrical energy billed on this tick (`mJ`, SI; excludes any steady
    /// awake holding-coil power accumulated separately in
    /// [`WakeRestEnergyLedger::motor_hold_energy_mj`]).
    pub step_motor_energy_mj: f64,
    /// AF/vision CPU electrical energy billed on this tick (`mJ`, SI).
    pub step_cpu_energy_mj: f64,
    /// Current trailing-window motor duty fraction in `[0.0, 0.025]`.
    pub rolling_duty_fraction: f64,
}

/// Cumulative exact SI-millijoule energy, duty, and event ledger for [`WakeRestGate`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct WakeRestEnergyLedger {
    /// Cumulative active actuator drive energy (`mJ`, `mW * s`).
    pub motor_drive_energy_mj: f64,
    /// Cumulative actuator stationary hold energy while awake (`mJ`; `0.0` on detent steppers/piezo
    /// and `0.0` whenever asleep).
    pub motor_hold_energy_mj: f64,
    /// Cumulative AF/vision CPU energy (`mJ`, `mW * s`).
    pub cpu_energy_mj: f64,
    /// Cumulative active actuator coil-on duration (`ms`).
    pub motor_active_ms: f64,
    /// Cumulative awake duration (`ms`; `0.0` while sleeping at `0.0 mW`).
    pub awake_ms: f64,
    /// Cumulative elapsed session time observed (`ms`).
    pub elapsed_ms: f64,
    /// Peak rolling-window motor duty fraction observed (`<= 0.025`).
    pub peak_rolling_duty: f64,
    /// Total motor commands emitted across all modes.
    pub total_moves: u32,
    /// Post-macro return-to-home moves emitted (`<= 1` per close-up shot release).
    pub return_home_moves: u32,
    /// One-shot raise-to-shoot pre-focus/park moves emitted (`<= 1` per raise gesture).
    pub raise_moves: u32,
    /// Duty-capped continuous-track moves emitted.
    pub continuous_moves: u32,
    /// Moves upgraded by empirical-Bayes scene/size shrinkage over pure optics home.
    pub scene_shrunk_moves: u32,
    /// Candidate moves skipped by DoF or benefit-vs-mJ Laplace deadband.
    pub deadband_skips: u32,
    /// Candidate moves rejected by the rolling `10 s <= 2.5%` duty cap.
    pub duty_skips: u32,
    /// Pending return-home or raise windows cancelled by pan/walk/scene motion.
    pub cancelled_by_motion: u32,
    /// Pending return-home or raise windows cancelled by a new S1 half-press.
    pub cancelled_by_s1: u32,
    /// Continuous-track frames put to sleep by gyro/walk pan.
    pub pan_sleeps: u32,
    /// Scene-jump discontinuities flushed.
    pub scene_jump_flushes: u32,
}

impl WakeRestEnergyLedger {
    /// Total motor electrical energy (`mJ`, drive + hold).
    #[inline]
    pub fn motor_energy_mj(&self) -> f64 {
        self.motor_drive_energy_mj + self.motor_hold_energy_mj
    }

    /// Total combined motor + CPU electrical energy (`mJ`, SI).
    #[inline]
    pub fn total_energy_mj(&self) -> f64 {
        self.motor_energy_mj() + self.cpu_energy_mj
    }

    /// Total combined motor + CPU electrical energy in milliwatt-hours (`1 mWh == 3_600 mJ`).
    #[inline]
    pub fn total_energy_mwh(&self) -> f64 {
        self.total_energy_mj() / 3_600.0
    }

    /// Session-average idle/preview power draw in milliwatts (`mJ / s`).
    #[inline]
    pub fn average_power_mw(&self) -> f64 {
        if self.elapsed_ms > 1e-6 {
            self.total_energy_mj() / (self.elapsed_ms * 1e-3)
        } else {
            0.0
        }
    }
}

/// Explicit state machine for [`IdlePowerMode::ZeroIdleReturnHome`] (zero scattered booleans).
#[derive(Debug, Clone, Copy, PartialEq)]
enum ReturnHomeState {
    Asleep,
    DwellAfterMacro {
        quiet_ms: f64,
        home_prior: PreS1ParkPrior,
    },
    ReturnedOnce,
}

/// Explicit state machine for [`IdlePowerMode::RaiseToShoot`].
#[derive(Debug, Clone, Copy, PartialEq)]
enum RaiseState {
    Asleep,
    Lifting {
        lift_ms: f64,
        integrated_rad: f64,
        integrated_pitch_rad: f64,
        integrated_yaw_rad: f64,
        pitch_reversals: u8,
        last_pitch_sign: i8,
    },
    Settling {
        quiet_ms: f64,
    },
    ArmedWindow {
        elapsed_ms: f64,
    },
    CompletedHold {
        hold_ms: f64,
        saw_lowered: bool,
    },
    MotionLockout {
        quiet_ms: f64,
    },
}

/// Stage-1 `#![no_std]`, zero-heap wake, rest, and preview motor/CPU gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WakeRestGate {
    profile: CameraProfile,
    cfg: WakeRestConfig,
    pose: KpActuatorPose,
    duty: PreS1Ledger,
    return_state: ReturnHomeState,
    raise_state: RaiseState,
    last_lift_sign: i8,
    last_sig: Option<AfqwSceneSignature>,
    last_ev: Option<f64>,
    last_luma: Option<f64>,
    ledger: WakeRestEnergyLedger,
}

impl WakeRestGate {
    /// Creates a new [`WakeRestGate`] bound to `profile` and sanitized `cfg`.
    pub fn new(profile: &CameraProfile, cfg: WakeRestConfig) -> Self {
        Self {
            profile: *profile,
            cfg: cfg.sanitized(),
            pose: KpActuatorPose::from_profile(profile),
            duty: PreS1Ledger::NEW,
            return_state: ReturnHomeState::Asleep,
            raise_state: RaiseState::Asleep,
            last_lift_sign: 1,
            last_sig: None,
            last_ev: None,
            last_luma: None,
            ledger: WakeRestEnergyLedger::default(),
        }
    }

    /// Switches idle power mode cleanly while preserving cumulative energy and rolling duty history.
    pub fn set_mode(&mut self, mode: IdlePowerMode) {
        self.cfg.mode = mode;
        self.return_state = ReturnHomeState::Asleep;
        self.raise_state = RaiseState::Asleep;
        self.last_lift_sign = 1;
        self.duty.stable_ms = 0.0;
        self.clear_scene_anchor();
    }

    #[inline]
    pub const fn mode(&self) -> IdlePowerMode {
        self.cfg.mode
    }

    #[inline]
    pub const fn config(&self) -> &WakeRestConfig {
        &self.cfg
    }

    #[inline]
    pub const fn ledger(&self) -> &WakeRestEnergyLedger {
        &self.ledger
    }

    /// Resets all state and energy/duty counters for a fresh session.
    pub fn reset(&mut self) {
        *self = Self::new(&self.profile, self.cfg);
    }

    /// Current trailing `duty_window_ms` motor active duty fraction (`[0.0, 0.025]`).
    #[inline]
    pub fn rolling_duty_fraction(&self, now_ms: f64) -> f64 {
        let win = self.cfg.duty_window_ms.max(1.0);
        let used = self.duty.used_in_window_ms(now_ms, win);
        (used / win).clamp(0.0, 1.0)
    }

    /// Explicitly accounts for external AF/vision compute energy in microjoules (e.g. Stage-2
    /// `TrackerCost::energy_uj`). Ignored if non-finite or negative.
    #[inline]
    pub fn record_cpu_energy_uj(&mut self, energy_uj: f64) {
        if energy_uj.is_finite() && energy_uj > 0.0 {
            self.ledger.cpu_energy_mj += energy_uj * 1e-3;
        }
    }

    /// Returns `true` when a post-macro return-to-home dwell is currently armed.
    #[inline]
    pub const fn is_return_home_pending(&self) -> bool {
        matches!(self.return_state, ReturnHomeState::DwellAfterMacro { .. })
    }

    /// Returns `true` when the one-shot raise-to-shoot window is currently open.
    #[inline]
    pub const fn is_raise_window_open(&self) -> bool {
        matches!(self.raise_state, RaiseState::ArmedWindow { .. })
    }

    /// Current tracked nominal optical focus extension (`µm` from infinity).
    #[inline]
    pub fn current_opt_z_um(&self) -> f64 {
        self.pose.opt_z_um(0.0)
    }

    /// Synchronizes internal actuator geometry with a controller's calibrated `(inf_pulse, um_per_step)`.
    #[cfg(feature = "alloc")]
    pub(crate) fn sync_geometry(&mut self, inf_pulse: i32, um_per_step: f64) {
        let act = self.profile.actuator();
        self.pose.inf_pulse = KpActuatorPose::clamp_pos(act, inf_pulse);
        if um_per_step.is_finite() && um_per_step > 0.0 {
            self.pose.um_per_step = um_per_step.max(0.05);
        }
    }

    /// Notifies the gate that a shot/AF cycle just released at focus extension `locked_z_um` (`µm`).
    ///
    /// In [`IdlePowerMode::ZeroIdleReturnHome`], arms a single post-shot return to optics home iff
    /// `locked_z_um` is in the close-up/macro range above `home_mode`'s `PreS1ParkPrior`. Returns
    /// `true` iff a post-macro return was armed.
    pub fn notify_shot_release(&mut self, locked_z_um: f64, aperture_f: f64) -> bool {
        self.clear_scene_anchor();
        if self.cfg.mode != IdlePowerMode::ZeroIdleReturnHome || !locked_z_um.is_finite() {
            self.return_state = ReturnHomeState::Asleep;
            return false;
        }
        let n = safe_f_number(&self.profile.lens, aperture_f);
        let stroke = safe_normal_stroke_um(&self.profile.lens);
        let Some(prior) = self
            .cfg
            .home_mode
            .prior_for_lens(&self.profile.lens, n, stroke)
        else {
            self.return_state = ReturnHomeState::Asleep;
            return false;
        };
        let r_std = safe_standard_half_dof_um(&self.profile.lens, n);
        let close_margin = (self.cfg.macro_arm_std_dof_mult * r_std)
            .max(self.cfg.macro_arm_stroke_frac * stroke)
            .max(4.0 * self.pose.um_per_step);
        if locked_z_um >= prior.z_park_um + close_margin {
            self.return_state = ReturnHomeState::DwellAfterMacro {
                quiet_ms: 0.0,
                home_prior: prior,
            };
            true
        } else {
            self.return_state = ReturnHomeState::Asleep;
            false
        }
    }

    /// Convenience wrapper around [`Self::notify_shot_release`] computing `locked_z_um` from the
    /// open-loop `(commanded_pulse, motor_dir)` at shot release.
    pub fn notify_shot_release_at_pulse(
        &mut self,
        commanded_pulse: i32,
        motor_dir: MotorDir,
        aperture_f: f64,
    ) -> bool {
        self.pose
            .sync(self.profile.actuator(), commanded_pulse, motor_dir);
        let z = self.pose.opt_z_um(0.0);
        self.notify_shot_release(z, aperture_f)
    }

    /// Advances the Stage-1 gate by one frame observation, returning an optional motor move and
    /// exact SI-mJ energy + rolling duty telemetry.
    pub fn step(&mut self, obs: &WakeRestObs) -> WakeRestOutput {
        if !obs.timestamp_ms.is_finite() || !obs.frame_dt_ms.is_finite() || obs.frame_dt_ms < 0.0 {
            return self.idle_tick(
                obs.timestamp_ms,
                WakeRestDecision::InvalidObservation,
                false,
            );
        }
        let dt_ms = obs.frame_dt_ms.min(5_000.0);
        self.ledger.elapsed_ms += dt_ms;
        self.pose
            .sync(self.profile.actuator(), obs.commanded_pulse, obs.motor_dir);

        let (yaw, pitch, omega) = self.sanitized_gyro(obs.gyro_rad_s);
        let gyro_pan = omega > self.cfg.pan_gate_rad_s;
        let scene_jump = self.update_scene_continuity(obs);
        let n = safe_f_number(&self.profile.lens, obs.aperture_f);
        let has_pd = self.profile.phase_detect().is_present() && obs.in_pdaf_region;

        match self.cfg.mode {
            IdlePowerMode::ZeroIdleReturnHome => {
                self.step_zero_idle(obs, dt_ms, gyro_pan, scene_jump, n, has_pd)
            }
            IdlePowerMode::RaiseToShoot => {
                self.step_raise_to_shoot(obs, dt_ms, (yaw, pitch, omega), scene_jump, n, has_pd)
            }
            IdlePowerMode::ContinuousTrack => {
                self.step_continuous_track(obs, dt_ms, gyro_pan, scene_jump, n, has_pd)
            }
        }
    }

    fn step_zero_idle(
        &mut self,
        obs: &WakeRestObs,
        dt_ms: f64,
        gyro_pan: bool,
        scene_jump: bool,
        f_number: f64,
        has_pd: bool,
    ) -> WakeRestOutput {
        let ReturnHomeState::DwellAfterMacro {
            mut quiet_ms,
            home_prior,
        } = self.return_state
        else {
            // Strictly 0.0 mW: zero motor energy, zero CPU energy, zero wakeups.
            return self.idle_tick(obs.timestamp_ms, WakeRestDecision::Asleep, false);
        };

        if obs.s1_pressed {
            self.return_state = ReturnHomeState::Asleep;
            self.ledger.cancelled_by_s1 = self.ledger.cancelled_by_s1.saturating_add(1);
            return self.idle_tick(obs.timestamp_ms, WakeRestDecision::CancelledByS1, false);
        }
        if gyro_pan || obs.walking_detected || scene_jump {
            self.return_state = ReturnHomeState::Asleep;
            self.ledger.cancelled_by_motion = self.ledger.cancelled_by_motion.saturating_add(1);
            if scene_jump {
                self.ledger.scene_jump_flushes = self.ledger.scene_jump_flushes.saturating_add(1);
            }
            return self.idle_tick(obs.timestamp_ms, WakeRestDecision::CancelledByMotion, true);
        }

        quiet_ms += dt_ms;
        if quiet_ms + 1e-9 < self.cfg.return_home_dwell_ms {
            self.return_state = ReturnHomeState::DwellAfterMacro {
                quiet_ms,
                home_prior,
            };
            return self.idle_tick(
                obs.timestamp_ms,
                WakeRestDecision::ReturnHomeDwelling,
                false,
            );
        }

        // Single one-time post-macro return: consume state unconditionally before executing so a
        // second idle move can NEVER fire without a new close-up shot lock + quiet release dwell.
        self.return_state = ReturnHomeState::ReturnedOnce;
        let r_crit = safe_critical_half_dof_um(&self.profile.lens, f_number);
        let plan = self.eval_energy_gated_move(MoveEvalReq {
            now_ms: obs.timestamp_ms,
            dt_ms,
            target_z_um: home_prior.z_park_um,
            b_eff_um: home_prior.b_um,
            r_crit_um: r_crit,
            has_pd,
            min_snr_dz: 0.0, // already gated by `macro_arm_*` above optics home
            allow_partial_duty_clamp: true,
        });
        match plan {
            MoveEvalOut::Commit {
                cmd,
                active_ms,
                energy_mj,
            } => {
                self.ledger.return_home_moves = self.ledger.return_home_moves.saturating_add(1);
                self.finish_tick_full(
                    obs.timestamp_ms,
                    WakeRestDecision::ReturnHomeMoved,
                    false,
                    false,
                    Some((cmd, active_ms, energy_mj)),
                    0.0,
                )
            }
            MoveEvalOut::BelowDeadband => {
                self.ledger.deadband_skips = self.ledger.deadband_skips.saturating_add(1);
                self.idle_tick(
                    obs.timestamp_ms,
                    WakeRestDecision::BelowEnergyDeadband,
                    false,
                )
            }
            MoveEvalOut::DutyExceeded => {
                self.ledger.duty_skips = self.ledger.duty_skips.saturating_add(1);
                self.idle_tick(
                    obs.timestamp_ms,
                    WakeRestDecision::DutyBudgetExceeded,
                    false,
                )
            }
        }
    }

    fn step_raise_to_shoot(
        &mut self,
        obs: &WakeRestObs,
        dt_ms: f64,
        (yaw, pitch, omega): (f64, f64, f64),
        scene_jump: bool,
        f_number: f64,
        has_pd: bool,
    ) -> WakeRestOutput {
        // Without an onboard IMU (or in LowPower mode), RaiseToShoot sleeps cleanly at 0.0 mW.
        if !self.profile.imu().present || obs.operating_mode == Some(OperatingMode::LowPower) {
            self.raise_state = RaiseState::Asleep;
            return self.idle_tick(obs.timestamp_ms, WakeRestDecision::Asleep, false);
        }

        let level_ok = obs
            .pitch_from_horizon_rad
            .is_none_or(|p| p.is_finite() && p.abs() <= self.cfg.raise_max_tilt_rad);
        let lowered = obs
            .pitch_from_horizon_rad
            .is_some_and(|p| p.is_finite() && p.abs() >= self.cfg.raise_lower_tilt_rad);
        let dt_s = dt_ms * 1e-3;

        match self.raise_state {
            RaiseState::Asleep => {
                if obs.s1_pressed {
                    return self.idle_tick(obs.timestamp_ms, WakeRestDecision::Asleep, false);
                }
                if obs.walking_detected || omega > self.cfg.raise_whip_max_rad_s {
                    self.raise_state = RaiseState::MotionLockout { quiet_ms: 0.0 };
                } else if omega >= self.cfg.raise_lift_min_rad_s && pitch.abs() >= 0.55 * yaw.abs()
                {
                    let sign = if pitch > 0.20 {
                        1
                    } else if pitch < -0.20 {
                        -1
                    } else {
                        0
                    };
                    if sign != 0 {
                        self.last_lift_sign = sign;
                    }
                    self.raise_state = RaiseState::Lifting {
                        lift_ms: dt_ms,
                        integrated_rad: omega * dt_s,
                        integrated_pitch_rad: pitch.abs() * dt_s,
                        integrated_yaw_rad: yaw.abs() * dt_s,
                        pitch_reversals: 0,
                        last_pitch_sign: sign,
                    };
                    return self.idle_tick(
                        obs.timestamp_ms,
                        WakeRestDecision::RaiseDetecting,
                        false,
                    );
                }
                self.idle_tick(obs.timestamp_ms, WakeRestDecision::Asleep, false)
            }
            RaiseState::Lifting {
                mut lift_ms,
                mut integrated_rad,
                mut integrated_pitch_rad,
                mut integrated_yaw_rad,
                mut pitch_reversals,
                mut last_pitch_sign,
            } => {
                if obs.s1_pressed {
                    self.raise_state = RaiseState::Asleep;
                    self.ledger.cancelled_by_s1 = self.ledger.cancelled_by_s1.saturating_add(1);
                    return self.idle_tick(
                        obs.timestamp_ms,
                        WakeRestDecision::CancelledByS1,
                        false,
                    );
                }
                if obs.walking_detected || omega > self.cfg.raise_whip_max_rad_s {
                    self.raise_state = RaiseState::MotionLockout { quiet_ms: 0.0 };
                    return self.idle_tick(obs.timestamp_ms, WakeRestDecision::Asleep, true);
                }
                if omega <= self.cfg.raise_settle_rad_s {
                    let lift_coherent = lift_ms >= self.cfg.raise_min_lift_ms
                        && lift_ms <= self.cfg.raise_max_lift_ms
                        && integrated_rad >= self.cfg.raise_min_angle_rad
                        && integrated_pitch_rad >= 0.55 * integrated_yaw_rad
                        && pitch_reversals == 0
                        && level_ok;
                    if lift_coherent {
                        self.clear_scene_anchor();
                        let _ = self.update_scene_continuity(obs);
                        self.raise_state = RaiseState::Settling { quiet_ms: dt_ms };
                        return self.idle_tick(
                            obs.timestamp_ms,
                            WakeRestDecision::RaiseDetecting,
                            false,
                        );
                    }
                    self.raise_state = RaiseState::Asleep;
                    return self.idle_tick(obs.timestamp_ms, WakeRestDecision::Asleep, false);
                }

                lift_ms += dt_ms;
                integrated_rad += omega * dt_s;
                integrated_pitch_rad += pitch.abs() * dt_s;
                integrated_yaw_rad += yaw.abs() * dt_s;
                let cur_sign = if pitch > 0.25 {
                    1
                } else if pitch < -0.25 {
                    -1
                } else {
                    0
                };
                if cur_sign != 0 && last_pitch_sign != 0 && cur_sign != last_pitch_sign {
                    pitch_reversals = pitch_reversals.saturating_add(1);
                }
                if cur_sign != 0 {
                    last_pitch_sign = cur_sign;
                }
                // Reject prolonged walking, back-and-forth oscillation, or yaw-dominant panning.
                if lift_ms > self.cfg.raise_max_lift_ms
                    || pitch_reversals >= 1
                    || integrated_yaw_rad > 1.85 * integrated_pitch_rad + 0.05
                {
                    self.raise_state = RaiseState::MotionLockout { quiet_ms: 0.0 };
                    return self.idle_tick(obs.timestamp_ms, WakeRestDecision::Asleep, false);
                }
                self.raise_state = RaiseState::Lifting {
                    lift_ms,
                    integrated_rad,
                    integrated_pitch_rad,
                    integrated_yaw_rad,
                    pitch_reversals,
                    last_pitch_sign,
                };
                self.idle_tick(obs.timestamp_ms, WakeRestDecision::RaiseDetecting, false)
            }
            RaiseState::Settling { mut quiet_ms } => {
                if obs.s1_pressed {
                    self.raise_state = RaiseState::Asleep;
                    self.ledger.cancelled_by_s1 = self.ledger.cancelled_by_s1.saturating_add(1);
                    return self.idle_tick(
                        obs.timestamp_ms,
                        WakeRestDecision::CancelledByS1,
                        false,
                    );
                }
                if obs.walking_detected
                    || omega > self.cfg.raise_settle_rad_s
                    || !level_ok
                    || scene_jump
                {
                    self.raise_state = RaiseState::MotionLockout { quiet_ms: 0.0 };
                    self.ledger.cancelled_by_motion =
                        self.ledger.cancelled_by_motion.saturating_add(1);
                    return self.idle_tick(
                        obs.timestamp_ms,
                        WakeRestDecision::CancelledByMotion,
                        true,
                    );
                }
                quiet_ms += dt_ms;
                if quiet_ms + 1e-9 >= self.cfg.raise_settle_hold_ms {
                    self.raise_state = RaiseState::ArmedWindow { elapsed_ms: 0.0 };
                    // Open the bounded 1-shot window (`wake_tracker = true`). If a target is
                    // already ready on this tick (or grace == 0), process immediately below.
                    return self.eval_raise_armed_tick(obs, dt_ms, 0.0, f_number, has_pd);
                }
                self.raise_state = RaiseState::Settling { quiet_ms };
                self.idle_tick(obs.timestamp_ms, WakeRestDecision::RaiseDetecting, false)
            }
            RaiseState::ArmedWindow { elapsed_ms } => {
                if obs.s1_pressed {
                    self.raise_state = RaiseState::CompletedHold {
                        hold_ms: 0.0,
                        saw_lowered: false,
                    };
                    self.ledger.cancelled_by_s1 = self.ledger.cancelled_by_s1.saturating_add(1);
                    return self.idle_tick(
                        obs.timestamp_ms,
                        WakeRestDecision::CancelledByS1,
                        false,
                    );
                }
                if obs.walking_detected
                    || omega > self.cfg.pan_gate_rad_s
                    || !level_ok
                    || scene_jump
                {
                    self.raise_state = RaiseState::MotionLockout { quiet_ms: 0.0 };
                    self.ledger.cancelled_by_motion =
                        self.ledger.cancelled_by_motion.saturating_add(1);
                    if scene_jump {
                        self.ledger.scene_jump_flushes =
                            self.ledger.scene_jump_flushes.saturating_add(1);
                    }
                    return self.idle_tick(
                        obs.timestamp_ms,
                        WakeRestDecision::CancelledByMotion,
                        true,
                    );
                }
                let next_elapsed = elapsed_ms + dt_ms;
                self.eval_raise_armed_tick(obs, dt_ms, next_elapsed, f_number, has_pd)
            }
            RaiseState::CompletedHold {
                mut hold_ms,
                mut saw_lowered,
            } => {
                // One-shot update already executed (or window closed): sleep strictly at 0.0 mW
                // until the camera is lowered and cooldown elapses.
                hold_ms += dt_ms;
                // Lowering opposes the recorded lift pitch polarity (`+pitch` lift -> `-pitch`
                // lower; `-pitch` inverted-IMU lift -> `+pitch` lower).
                let opposite_pitch = if self.last_lift_sign < 0 {
                    pitch > self.cfg.raise_lift_min_rad_s
                } else {
                    pitch < -self.cfg.raise_lift_min_rad_s
                };
                if lowered || opposite_pitch {
                    saw_lowered = true;
                }
                if saw_lowered
                    && hold_ms >= self.cfg.raise_rearm_cooldown_ms
                    && omega <= self.cfg.raise_settle_rad_s
                    && !obs.walking_detected
                {
                    self.raise_state = RaiseState::Asleep;
                } else {
                    self.raise_state = RaiseState::CompletedHold {
                        hold_ms,
                        saw_lowered,
                    };
                }
                self.idle_tick(obs.timestamp_ms, WakeRestDecision::Asleep, false)
            }
            RaiseState::MotionLockout { mut quiet_ms } => {
                if !obs.walking_detected && omega <= self.cfg.raise_settle_rad_s {
                    quiet_ms += dt_ms;
                    if quiet_ms >= self.cfg.motion_lockout_clear_ms {
                        self.raise_state = RaiseState::Asleep;
                    } else {
                        self.raise_state = RaiseState::MotionLockout { quiet_ms };
                    }
                } else {
                    self.raise_state = RaiseState::MotionLockout { quiet_ms: 0.0 };
                }
                self.idle_tick(obs.timestamp_ms, WakeRestDecision::Asleep, false)
            }
        }
    }

    fn eval_raise_armed_tick(
        &mut self,
        obs: &WakeRestObs,
        dt_ms: f64,
        elapsed_ms: f64,
        f_number: f64,
        has_pd: bool,
    ) -> WakeRestOutput {
        let cpu_mj = self.bill_awake_energy(dt_ms, obs.active_cpu_us);
        if elapsed_ms > self.cfg.raise_window_ms + 1e-9 {
            self.raise_state = RaiseState::CompletedHold {
                hold_ms: 0.0,
                saw_lowered: false,
            };
            return self.awake_tick(
                obs.timestamp_ms,
                WakeRestDecision::RaiseWindowExpired,
                false,
                cpu_mj,
            );
        }

        let r_crit = safe_critical_half_dof_um(&self.profile.lens, f_number);
        let stroke = safe_normal_stroke_um(&self.profile.lens);
        let can_use_home_fallback = elapsed_ms + 1e-9 >= self.cfg.raise_target_grace_ms;
        let resolved = if obs.target.is_some() || can_use_home_fallback {
            self.resolve_target(obs.target, f_number, stroke, r_crit, has_pd)
        } else {
            None
        };

        let Some((tgt_z, b_eff, used_scene, min_snr)) = resolved else {
            self.raise_state = RaiseState::ArmedWindow { elapsed_ms };
            return self.awake_tick(
                obs.timestamp_ms,
                WakeRestDecision::RaiseArmedWaiting,
                true,
                cpu_mj,
            );
        };

        match self.eval_energy_gated_move(MoveEvalReq {
            now_ms: obs.timestamp_ms,
            dt_ms,
            target_z_um: tgt_z,
            b_eff_um: b_eff,
            r_crit_um: r_crit,
            has_pd,
            min_snr_dz: min_snr,
            allow_partial_duty_clamp: true,
        }) {
            MoveEvalOut::Commit {
                cmd,
                active_ms,
                energy_mj,
            } => {
                // Exactly ONE update per raise gesture -> immediately enter 0.0 mW sleep.
                self.raise_state = RaiseState::CompletedHold {
                    hold_ms: 0.0,
                    saw_lowered: false,
                };
                self.ledger.raise_moves = self.ledger.raise_moves.saturating_add(1);
                if used_scene {
                    self.ledger.scene_shrunk_moves =
                        self.ledger.scene_shrunk_moves.saturating_add(1);
                }
                self.finish_tick_full(
                    obs.timestamp_ms,
                    WakeRestDecision::RaisePreFocusMoved,
                    false,
                    false,
                    Some((cmd, active_ms, energy_mj)),
                    cpu_mj,
                )
            }
            MoveEvalOut::BelowDeadband => {
                // Already parked within deadband of target/home: sleep immediately at 0.0 mW.
                self.raise_state = RaiseState::CompletedHold {
                    hold_ms: 0.0,
                    saw_lowered: false,
                };
                self.ledger.deadband_skips = self.ledger.deadband_skips.saturating_add(1);
                self.awake_tick(
                    obs.timestamp_ms,
                    WakeRestDecision::BelowEnergyDeadband,
                    false,
                    cpu_mj,
                )
            }
            MoveEvalOut::DutyExceeded => {
                self.ledger.duty_skips = self.ledger.duty_skips.saturating_add(1);
                if elapsed_ms + 1e-9 >= self.cfg.raise_window_ms {
                    self.raise_state = RaiseState::CompletedHold {
                        hold_ms: 0.0,
                        saw_lowered: false,
                    };
                } else {
                    self.raise_state = RaiseState::ArmedWindow { elapsed_ms };
                }
                self.awake_tick(
                    obs.timestamp_ms,
                    WakeRestDecision::DutyBudgetExceeded,
                    false,
                    cpu_mj,
                )
            }
        }
    }

    fn step_continuous_track(
        &mut self,
        obs: &WakeRestObs,
        dt_ms: f64,
        gyro_pan: bool,
        scene_jump: bool,
        f_number: f64,
        has_pd: bool,
    ) -> WakeRestOutput {
        let low_power_pre_s1 =
            !obs.s1_pressed && obs.operating_mode == Some(OperatingMode::LowPower);
        let active = (obs.s1_pressed || obs.continuous_enabled) && !low_power_pre_s1;
        if !active {
            self.duty.stable_ms = 0.0;
            return self.idle_tick(obs.timestamp_ms, WakeRestDecision::Asleep, false);
        }

        // Instant gyro / walk / scene-jump pan sleep: 0 motor moves, 0 active tracker wakeups.
        if gyro_pan || obs.walking_detected || scene_jump {
            self.duty.stable_ms = 0.0;
            if gyro_pan || obs.walking_detected {
                self.ledger.pan_sleeps = self.ledger.pan_sleeps.saturating_add(1);
            }
            if scene_jump {
                self.ledger.scene_jump_flushes = self.ledger.scene_jump_flushes.saturating_add(1);
            }
            return self.idle_tick(obs.timestamp_ms, WakeRestDecision::PanSleep, true);
        }

        let cpu_mj = self.bill_awake_energy(dt_ms, obs.active_cpu_us);
        self.duty.stable_ms = (self.duty.stable_ms + dt_ms).min(60_000.0);
        if self.duty.stable_ms + 1e-9 < self.cfg.min_stable_ms {
            return self.awake_tick(
                obs.timestamp_ms,
                WakeRestDecision::ContinuousStandby,
                true,
                cpu_mj,
            );
        }

        let min_period = if obs.s1_pressed {
            self.cfg.half_press_min_period_ms
        } else {
            self.cfg.preview_min_period_ms
        };
        if let Some(last_mv) = self.duty.last_move_t_ms {
            let since = obs.timestamp_ms - last_mv;
            if since >= 0.0 && since + 1e-9 < min_period {
                return self.awake_tick(
                    obs.timestamp_ms,
                    WakeRestDecision::ContinuousStandby,
                    true,
                    cpu_mj,
                );
            }
        }

        let r_crit = safe_critical_half_dof_um(&self.profile.lens, f_number);
        let stroke = safe_normal_stroke_um(&self.profile.lens);
        let Some((tgt_z, b_eff, used_scene, min_snr)) =
            self.resolve_target(obs.target, f_number, stroke, r_crit, has_pd)
        else {
            return self.awake_tick(
                obs.timestamp_ms,
                WakeRestDecision::ContinuousStandby,
                true,
                cpu_mj,
            );
        };

        match self.eval_energy_gated_move(MoveEvalReq {
            now_ms: obs.timestamp_ms,
            dt_ms,
            target_z_um: tgt_z,
            b_eff_um: b_eff,
            r_crit_um: r_crit,
            has_pd,
            min_snr_dz: min_snr,
            allow_partial_duty_clamp: false,
        }) {
            MoveEvalOut::Commit {
                cmd,
                active_ms,
                energy_mj,
            } => {
                self.ledger.continuous_moves = self.ledger.continuous_moves.saturating_add(1);
                if used_scene {
                    self.ledger.scene_shrunk_moves =
                        self.ledger.scene_shrunk_moves.saturating_add(1);
                }
                self.finish_tick_full(
                    obs.timestamp_ms,
                    WakeRestDecision::ContinuousMoved,
                    true,
                    false,
                    Some((cmd, active_ms, energy_mj)),
                    cpu_mj,
                )
            }
            MoveEvalOut::BelowDeadband => {
                self.ledger.deadband_skips = self.ledger.deadband_skips.saturating_add(1);
                self.awake_tick(
                    obs.timestamp_ms,
                    WakeRestDecision::BelowEnergyDeadband,
                    true,
                    cpu_mj,
                )
            }
            MoveEvalOut::DutyExceeded => {
                self.ledger.duty_skips = self.ledger.duty_skips.saturating_add(1);
                self.awake_tick(
                    obs.timestamp_ms,
                    WakeRestDecision::DutyBudgetExceeded,
                    true,
                    cpu_mj,
                )
            }
        }
    }

    /// Resolves `(target_z_um, b_eff_um, used_scene_shrink, min_snr_dz)` by combining an optional
    /// [`WakeRestTarget`] with [`PreS1ParkMode::prior_for_lens`] & [`PreS1ParkPrior::shrink_scene`].
    fn resolve_target(
        &self,
        target: Option<WakeRestTarget>,
        f_number: f64,
        stroke_um: f64,
        r_crit_um: f64,
        has_pd: bool,
    ) -> Option<(f64, f64, bool, f64)> {
        let prior = self
            .cfg
            .home_mode
            .prior_for_lens(&self.profile.lens, f_number, stroke_um);
        let lash_sig = self.pose.pose_lash_sigma_um(self.profile.actuator());
        if let Some(t) = target {
            let valid = t.target_z_um.is_finite()
                && t.dispersion_um.is_finite()
                && t.dispersion_um > 0.0
                && t.quality.conf.is_finite()
                && t.quality.conf > 0.05;
            if valid {
                let z_clamped = clamp_ordered(t.target_z_um, 0.0, stroke_um);
                let b_total = t.dispersion_um.hypot(lash_sig).max(1.0);
                if t.is_direct_optical {
                    return Some((z_clamped, b_total, false, self.cfg.min_snr_dz));
                }
                if let Some(p) = prior {
                    let max_sig = (0.75 * stroke_um).max(240.0);
                    let res = p.shrink_scene(
                        &PreS1SceneCandidate {
                            z_scene_um: z_clamped,
                            b_scene_um: b_total,
                            max_scene_sigma_um: max_sig,
                            quality: t.quality,
                            has_pdaf: has_pd,
                            r_crit_um,
                            stroke_um,
                        },
                        &self.cfg.shrinkage,
                    );
                    let snr = if res.used_scene {
                        self.cfg.min_snr_dz
                    } else {
                        self.cfg.min_snr_dz.min(0.85)
                    };
                    return Some((res.target_z_um, res.b_eff_um, res.used_scene, snr));
                }
            }
        }
        prior.map(|p| {
            (
                p.z_park_um,
                p.b_um.hypot(lash_sig).max(1.0),
                false,
                self.cfg.min_snr_dz.min(0.85),
            )
        })
    }

    /// Evaluates the shared Laplace expected-travel-gain vs net-extra-SI-mJ deadband and rolling
    /// `10 s <= 2.5%` duty-cap gate, committing open-loop KP pose iff accepted.
    fn eval_energy_gated_move(&mut self, req: MoveEvalReq) -> MoveEvalOut {
        let cur_z = self.pose.opt_z_um(0.0);
        let d_um = (req.target_z_um - cur_z).abs();
        let b_eff = req.b_eff_um.max(1e-3);
        let min_d = (self.cfg.min_deadband_dof * req.r_crit_um)
            .max(req.min_snr_dz * b_eff)
            .max(2.0 * self.pose.um_per_step);
        if !d_um.is_finite() || d_um < min_d {
            return MoveEvalOut::BelowDeadband;
        }

        let act = *self.profile.actuator();
        let max_pps = KpActuatorPose::max_slew_sps(&act, self.cfg.ambient_temp_c);
        let max_duty_ms = (self.cfg.max_duty_fraction * self.cfg.duty_window_ms).max(0.0);
        let used_ms = self
            .duty
            .used_in_window_ms(req.now_ms, self.cfg.duty_window_ms);
        // Reserve a small strict guard so floating-point sums never exceed `max_duty_fraction`.
        let avail_ms = (max_duty_ms - used_ms - 1e-4).max(0.0);
        if avail_ms <= 0.0 {
            return MoveEvalOut::DutyExceeded;
        }

        let want_seat = act.requires_anti_backlash()
            && req.target_z_um < cur_z
            && b_eff <= self.cfg.seat_max_sigma_dof * req.r_crit_um;
        let (via_cand, tgt_cand) = self
            .pose
            .plan_move_to_z(&act, req.target_z_um, want_seat, 0.0);
        let (mut via, mut tgt, mut active_ms, mut move_mj) = if via_cand.is_some() {
            let (t2, e2) = self
                .pose
                .move_time_and_energy_mj(&act, via_cand, tgt_cand, max_pps);
            if t2 <= avail_ms && t2 <= 95.0 {
                (via_cand, tgt_cand, t2, e2)
            } else {
                let (_, t1_pulse) = self.pose.plan_move_to_z(&act, req.target_z_um, false, 0.0);
                let (t1, e1) = self
                    .pose
                    .move_time_and_energy_mj(&act, None, t1_pulse, max_pps);
                (None, t1_pulse, t1, e1)
            }
        } else {
            let (t1, e1) = self
                .pose
                .move_time_and_energy_mj(&act, None, tgt_cand, max_pps);
            (None, tgt_cand, t1, e1)
        };

        // On slow-slew actuators where a single full-stroke post-macro return exceeds the 250 ms
        // 10 s duty budget, clamp the single-leg displacement cleanly to fit strictly within
        // `avail_ms` so `rolling_duty <= 2.5%` holds on every camera profile.
        if active_ms > avail_ms && req.allow_partial_duty_clamp {
            if let Some(clamped_tgt) = self.clamp_single_leg_to_duty(&act, tgt, max_pps, avail_ms) {
                let (tc, ec) = self
                    .pose
                    .move_time_and_energy_mj(&act, None, clamped_tgt, max_pps);
                via = None;
                tgt = clamped_tgt;
                active_ms = tc;
                move_mj = ec;
            }
        }

        if tgt == self.pose.last_cmd_pulse || active_ms <= 0.0 {
            return MoveEvalOut::BelowDeadband;
        }
        if active_ms > avail_ms {
            return MoveEvalOut::DutyExceeded;
        }

        // Exact Laplace expected travel gain vs net extra SI-mJ gate (reuses
        // `expected_laplace_dist_gain_um` — identical physics to `eval_pre_s1_laplace_move`).
        let landing_opt = self.pose.predict_landing_opt_pulse(&act, via, tgt);
        let landing_z =
            (f64::from(landing_opt) - f64::from(self.pose.inf_pulse)) * self.pose.um_per_step;
        let eff_d_um = (landing_z - cur_z).abs().min(d_um);
        let gain_um = expected_laplace_dist_gain_um(eff_d_um, b_eff);
        let v_um_per_ms = (f64::from(max_pps) * 1e-3 * self.pose.um_per_step).max(0.1);
        let slew_saved_ms = gain_um / v_um_per_ms;
        let scan_saved_ms = if !req.has_pd {
            let stride_um = (2.25 * req.r_crit_um).max(3.5 * self.pose.um_per_step);
            (gain_um / stride_um) * clamp_ordered(req.dt_ms, 2.5, 16.7)
        } else {
            0.0
        };
        let expected_saved_ms = slew_saved_ms + scan_saved_ms;
        let overhead_ms = (act.ramp_ms() + act.settle_ms()).max(0.0);
        let pwr_mw = if act.drive_power_mw.is_finite() && act.drive_power_mw > 0.0 {
            act.drive_power_mw
        } else {
            0.0
        };
        let overhead_mj = pwr_mw * (overhead_ms * 1e-3);
        let waste_frac = (1.0 - gain_um / eff_d_um.max(1e-6)).clamp(0.0, 1.0);
        let expected_extra_mj = (move_mj * waste_frac).max(overhead_mj);
        if expected_extra_mj > 0.0
            && expected_saved_ms < self.cfg.min_saved_ms_per_extra_mj * expected_extra_mj
        {
            return MoveEvalOut::BelowDeadband;
        }

        self.pose.commit_move(&act, via, tgt);
        self.duty
            .record_move(req.now_ms, active_ms, self.cfg.duty_window_ms);
        self.ledger.motor_active_ms += active_ms;
        self.ledger.motor_drive_energy_mj += move_mj;
        self.ledger.total_moves = self.ledger.total_moves.saturating_add(1);
        MoveEvalOut::Commit {
            cmd: PreTriggerMotorCmd {
                via_pulse: via,
                target_pulse: tgt,
                max_pps,
            },
            active_ms,
            energy_mj: move_mj,
        }
    }

    fn clamp_single_leg_to_duty(
        &self,
        act: &crate::profile::ActuatorSpec,
        desired_tgt: i32,
        max_pps: u16,
        avail_ms: f64,
    ) -> Option<i32> {
        let extra = if act.kind == ActuatorKind::Stepper {
            2.8
        } else {
            0.0
        };
        let fixed_ms = act.ramp_ms() + act.settle_ms() + extra;
        let cruise_ms = avail_ms - fixed_ms;
        if !cruise_ms.is_finite() || cruise_ms <= 0.0 {
            return None;
        }
        let max_steps_f = (cruise_ms * f64::from(max_pps) * 1e-3).floor();
        if !max_steps_f.is_finite() || max_steps_f < 4.0 {
            return None;
        }
        let cur = self.pose.last_cmd_pulse;
        let total_dp = cur.abs_diff(desired_tgt);
        let max_dp = (max_steps_f.min(f64::from(total_dp))) as i64;
        if max_dp < 4 {
            return None;
        }
        let signed = if desired_tgt >= cur {
            i64::from(cur) + max_dp
        } else {
            i64::from(cur) - max_dp
        };
        let clamped_i32 = signed
            .max(i64::from(i32::MIN + 1))
            .min(i64::from(i32::MAX - 1)) as i32;
        let cand = KpActuatorPose::clamp_pos(act, clamped_i32);
        let (t, _) = self.pose.move_time_and_energy_mj(act, None, cand, max_pps);
        (cand != cur && t > 0.0 && t <= avail_ms).then_some(cand)
    }

    fn bill_awake_energy(&mut self, dt_ms: f64, active_cpu_us: f64) -> f64 {
        self.ledger.awake_ms += dt_ms;
        let comp = &self.profile.body.compute;
        let act_mw = if comp.active_power_mw.is_finite() && comp.active_power_mw > 0.0 {
            comp.active_power_mw
        } else {
            0.0
        };
        let idle_mw = if comp.idle_power_mw.is_finite() && comp.idle_power_mw > 0.0 {
            comp.idle_power_mw
        } else {
            0.0
        };
        let cpu_us = if active_cpu_us.is_finite() && active_cpu_us > 0.0 {
            active_cpu_us.min(dt_ms.max(50.0) * 1_000.0)
        } else {
            0.0
        };
        let active_ms = cpu_us * 1e-3;
        let bg_ms = (dt_ms - active_ms).max(0.0);
        let cpu_mj = act_mw * (cpu_us * 1e-6) + idle_mw * (bg_ms * 1e-3);
        self.ledger.cpu_energy_mj += cpu_mj;

        let hold_mw = self.profile.actuator().hold_power_mw;
        if hold_mw.is_finite() && hold_mw > 0.0 && dt_ms > 0.0 {
            self.ledger.motor_hold_energy_mj += hold_mw * (dt_ms * 1e-3);
        }
        cpu_mj
    }

    fn sanitized_gyro(&self, gyro_rad_s: [f64; 2]) -> (f64, f64, f64) {
        if !self.profile.imu().present {
            return (0.0, 0.0, 0.0);
        }
        // Fail closed on NaN/Inf IMU sample: exceed BOTH `raise_whip_max_rad_s` and
        // `pan_gate_rad_s` so every mode enters pan/whip inhibition and fires zero moves.
        let invalid_omega = self.cfg.raise_whip_max_rad_s.max(self.cfg.pan_gate_rad_s) + 1.0;
        let yaw = if gyro_rad_s[0].is_finite() {
            clamp_ordered(gyro_rad_s[0], -100.0, 100.0)
        } else {
            return (0.0, 0.0, invalid_omega);
        };
        let pitch = if gyro_rad_s[1].is_finite() {
            clamp_ordered(gyro_rad_s[1], -100.0, 100.0)
        } else {
            return (0.0, 0.0, invalid_omega);
        };
        (yaw, pitch, yaw.hypot(pitch))
    }

    fn update_scene_continuity(&mut self, obs: &WakeRestObs) -> bool {
        let jcfg = AfqwFusionConfig::balanced();
        let mut jumped = false;
        if let Some(cur_sig) = obs.scene_sig {
            if let Some(prev_sig) = self.last_sig {
                jumped = prev_sig.is_scene_jump(&cur_sig, &jcfg);
            }
            if cur_sig.is_finite() {
                self.last_sig = Some(cur_sig);
            }
        } else {
            if let Some(prev_ev) = self.last_ev {
                if obs.ev.is_finite() && (obs.ev - prev_ev).abs() > jcfg.scene_jump_ev {
                    jumped = true;
                }
            }
            if let Some(prev_luma) = self.last_luma {
                if obs.mean_luma.is_finite()
                    && (obs.mean_luma - prev_luma).abs()
                        > jcfg.scene_jump_luma_abs * prev_luma.abs().max(1.0)
                {
                    jumped = true;
                }
            }
        }
        if obs.ev.is_finite() {
            self.last_ev = Some(obs.ev);
        }
        if obs.mean_luma.is_finite() {
            self.last_luma = Some(obs.mean_luma);
        }
        jumped
    }

    fn clear_scene_anchor(&mut self) {
        self.last_sig = None;
        self.last_ev = None;
        self.last_luma = None;
    }

    fn finish_tick_full(
        &mut self,
        now_ms: f64,
        decision: WakeRestDecision,
        wake_tracker: bool,
        flushed_belief: bool,
        motor: Option<(PreTriggerMotorCmd, f64, f64)>,
        step_cpu_energy_mj: f64,
    ) -> WakeRestOutput {
        let (motor_cmd, step_motor_active_ms, step_motor_energy_mj) = match motor {
            Some((cmd, ms, mj)) => (Some(cmd), ms, mj),
            None => (None, 0.0, 0.0),
        };
        let duty = self.rolling_duty_fraction(now_ms);
        if duty > self.ledger.peak_rolling_duty {
            self.ledger.peak_rolling_duty = duty;
        }
        WakeRestOutput {
            motor_cmd,
            decision,
            wake_tracker,
            flushed_belief,
            step_motor_active_ms,
            step_motor_energy_mj,
            step_cpu_energy_mj,
            rolling_duty_fraction: duty,
        }
    }

    #[inline]
    fn idle_tick(
        &mut self,
        now_ms: f64,
        decision: WakeRestDecision,
        flushed_belief: bool,
    ) -> WakeRestOutput {
        self.finish_tick_full(now_ms, decision, false, flushed_belief, None, 0.0)
    }

    #[inline]
    fn awake_tick(
        &mut self,
        now_ms: f64,
        decision: WakeRestDecision,
        wake_tracker: bool,
        cpu_mj: f64,
    ) -> WakeRestOutput {
        self.finish_tick_full(now_ms, decision, wake_tracker, false, None, cpu_mj)
    }
}

#[derive(Debug, Clone, Copy)]
struct MoveEvalReq {
    now_ms: f64,
    dt_ms: f64,
    target_z_um: f64,
    b_eff_um: f64,
    r_crit_um: f64,
    has_pd: bool,
    min_snr_dz: f64,
    allow_partial_duty_clamp: bool,
}

#[derive(Debug, Clone, Copy)]
enum MoveEvalOut {
    Commit {
        cmd: PreTriggerMotorCmd,
        active_ms: f64,
        energy_mj: f64,
    },
    BelowDeadband,
    DutyExceeded,
}
