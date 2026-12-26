//! Explicit upper-bound reference oracles and 3-bucket residual Pareto gap decomposition.
//!
//! Strictly quarantined to `sim/eval` — never linked into `af/core` or `fw/*`, and always tagged
//! `is_oracle: true` so oracle points never enter any deployable Pareto front or hypervolume:
//!
//! 1. **Kinematic / actuator physics oracle** ([`evaluate_kinematic_oracle`],
//!    `kinematic_oracle_s1` / `kinematic_oracle_pre_s1`): knows exact target trajectory `z*(t)`
//!    and exact per-unit backlash `B_true`, bounded strictly by camera actuator mechanics (velocity
//!    cap + cold derating, ramp, settle, 1-step integer quantization, S1 decision floor, and real
//!    actuator coil energy `mWh`).
//! 2. **Noisy-observation Bayesian POMDP oracle** ([`NoisyBayesOracleController`],
//!    `noisy_bayes_oracle_s1` / `noisy_bayes_oracle_pre_s1`): runs inside the exact same noisy
//!    closed-loop plant and pays every real sensor integration, readout, mode-switch, settle, and
//!    actuator ms/mWh, **without** receiving ground-truth `z*` (zero `z*` field by construction),
//!    while evaluating the exact generative observation likelihood `p(y_t | z_t, z_grid, θ_true)`
//!    with exact per-unit plant parameters `θ_true` and foreground/appearance observation parameters,
//!    greedy 1-step Expected Information Gain (EIG) probing, and Bayes-optimal CoC stopping.
//! 3. **3-bucket residual gap decomposition** ([`ThreeBucketGap`]): partitions
//!    `HV_kinematic - HV_classical` into (1) irreducible physical/information gap
//!    `HV_kinematic - HV_noisy_bayes`, (2) perceptual/semantic & uncalibrated-plant observability
//!    gap (ML-addressable: multi-layer foreground semantics, monocular DfD/appearance amplitude,
//!    periodic/specular disambiguation, and single-shot unobservable unit tolerances), and
//!    (3) residual classical filter/control suboptimality.

use gr_af_core::{
    actuator_drive_ms, correlate_raw_phase_strips, pre_trigger_move_energy, AfCommand,
    AfController, AfFrameObs, AfObservation, AfStatus, CameraProfile, ControllerContext,
    FrameAfCommand, FrameAfController, FrameControllerContext, MotorDir, PdafZoneSample,
    PreTriggerMotorCmd, SensorModeRequest, SensorReadoutMode, PRE_TRIGGER_DUTY_WINDOW_MS,
    PRE_TRIGGER_MAX_DUTY, PRE_TRIGGER_MIN_STABLE_MS, RAW_PYR_FULL, RAW_PYR_MULTISCALE,
};
use serde::{Deserialize, Serialize};

/// Fine 1D posterior grid resolution for [`NoisyBayesOracleController`].
const ORACLE_GRID_BINS: usize = 320;
const ORACLE_LOG_FLOOR: f64 = -70.0;
/// Minimum S1 firmware decision floor (`ms`, single register/cache decision latency).
const MIN_S1_DECISION_MS: f64 = 1.0;

/// Input to the camera-agnostic [`evaluate_kinematic_oracle`].
#[derive(Debug, Clone, Copy)]
pub struct KinematicOracleInput<'a> {
    pub profile: &'a CameraProfile,
    /// Initial optical pulse at `t_S1 = 0`.
    pub start_opt_steps: i32,
    /// Initial motor direction at `t_S1 = 0`.
    pub start_dir: MotorDir,
    /// Exact unit backlash in actuator steps (`0` on hysteresis-free VCM).
    pub true_backlash_steps: i32,
    /// Exact target optical extension at `t_S1 = 0` (`µm` from infinity).
    pub target_ext_um_at_s1: f64,
    /// Exact target optical-extension velocity (`µm/ms`).
    pub target_vel_um_per_ms: f64,
    /// Shooting f-number defining the CoC evaluation plane.
    pub shooting_aperture_f: f64,
    /// Critical CoC diameter (`µm`).
    pub coc_crit_um: f64,
    /// Standard DoF CoC diameter (`µm`).
    pub coc_std_um: f64,
    /// Catastrophic false-lock CoC diameter (`µm`).
    pub coc_false_lock_um: f64,
    /// Additional shutter lag after lock (`ms`, `0.0` when evaluated at lock).
    pub shutter_lag_ms: f64,
    /// Optional ambient temperature (`°C`) for cold-temperature velocity derating.
    pub ambient_temp_c: Option<f64>,
    /// Whether opt-in duty-capped (`<= 2.5%`) pre-S1 actuation is permitted.
    pub allow_pre_s1_motor: bool,
    /// Whether the frame-level plant's 6-step trapezoidal stepper ramp helper is used.
    pub frame_plant_kinematics: bool,
}

/// Output of [`evaluate_kinematic_oracle`].
#[derive(Debug, Clone, Copy)]
pub struct KinematicOracleOutcome {
    pub latency_ms: f64,
    pub final_opt_steps: i32,
    pub residual_defocus_um: f64,
    pub coc_um: f64,
    pub hit_crit: bool,
    pub hit_std: bool,
    pub false_lock: bool,
    pub post_s1_mwh: f64,
    pub extra_pre_s1_mwh: f64,
    pub pre_s1_duty_pct: f64,
    pub steps_moved: u32,
    /// Exact physical minimum post-S1 latency (`ms`) to enter `coc <= coc_crit_um` from
    /// `(start_opt_steps, start_dir)` under `true_backlash_steps` and the actuator ramp/settle law.
    pub min_crit_band_ms: f64,
    /// Exact physical minimum post-S1 latency (`ms`) to enter `coc <= coc_false_lock_um`
    /// (non-false-lock band) under the identical per-trial kinematics.
    pub min_fl_band_ms: f64,
}

/// Evaluates the exact kinematic/actuator upper bound for `inp` under fixed-point intercept
/// `p* = round((z*(t_lock + t_shutter)) / u_p)` and exact single-leg backlash play.
pub fn evaluate_kinematic_oracle(inp: &KinematicOracleInput<'_>) -> KinematicOracleOutcome {
    let act = inp.profile.actuator();
    let (inf, u_p) = if inp.frame_plant_kinematics {
        (
            act.infinity_pos_steps,
            inp.profile.lens.image_plane_um_per_step.max(0.05),
        )
    } else {
        (0, inp.profile.nominal_um_per_step().max(0.05))
    };
    let max_sps = act.max_velocity_at_temp_sps(inp.ambient_temp_c).max(1);
    let lash = if act.requires_anti_backlash() {
        inp.true_backlash_steps.max(0)
    } else {
        0
    };
    let min_opt = (act.pos_min_steps + lash).min(inf);
    let max_opt = act.pos_max_steps;
    let settle_ms = act.settle_ms();

    let drive_ms = |steps: u32| -> f64 {
        if steps == 0 {
            0.0
        } else if inp.frame_plant_kinematics {
            actuator_drive_ms(act, steps, max_sps, false) + settle_ms
        } else {
            act.drive_time_ms(steps, max_sps)
        }
    };

    // Initial commanded motor pulse from exact play state.
    let start_cmd = match inp.start_dir {
        MotorDir::Near => inp.start_opt_steps,
        MotorDir::Far => inp.start_opt_steps - lash,
    }
    .clamp(act.pos_min_steps, act.pos_max_steps);

    // Compute exact minimum single-leg commanded pulse to reach `tgt_opt` given `B_true`.
    let motor_steps_to = |from_opt: i32, from_cmd: i32, tgt_opt: i32| -> u32 {
        if tgt_opt == from_opt {
            0
        } else if tgt_opt > from_opt {
            let cmd = tgt_opt.clamp(act.pos_min_steps, act.pos_max_steps);
            (cmd - from_cmd).unsigned_abs()
        } else {
            let cmd = (tgt_opt - lash).clamp(act.pos_min_steps, act.pos_max_steps);
            (cmd - from_cmd).unsigned_abs()
        }
    };

    // Exact per-trial physical infimum of post-S1 latency to land any optical pulse inside
    // `|z_opt - z*(t + shutter_lag)| <= coc_band_um * f_num` under the exact backlash & ramp law.
    let f_eff = inp.shooting_aperture_f.max(0.5);
    let max_duty_ms = PRE_TRIGGER_MAX_DUTY * PRE_TRIGGER_DUTY_WINDOW_MS;
    let min_band_latency_ms = |coc_band_um: f64| -> f64 {
        let r_um = coc_band_um.max(0.0) * f_eff;
        let steps_to_band_at = |t_eval_ms: f64| -> u32 {
            let z_c = inp.target_ext_um_at_s1
                + inp.target_vel_um_per_ms * (t_eval_ms + inp.shutter_lag_ms);
            // Check whether holding `start_opt_steps` (`0` motor steps) already lies in-band.
            let z_start = f64::from(inp.start_opt_steps - inf) * u_p;
            if (z_start - z_c).abs() <= r_um + 1e-9 {
                return 0;
            }
            let lo = (inf + ((z_c - r_um) / u_p).ceil() as i32).clamp(min_opt, max_opt);
            let hi = (inf + ((z_c + r_um) / u_p).floor() as i32).clamp(min_opt, max_opt);
            if lo <= hi {
                if inp.start_opt_steps < lo {
                    motor_steps_to(inp.start_opt_steps, start_cmd, lo)
                } else if inp.start_opt_steps > hi {
                    motor_steps_to(inp.start_opt_steps, start_cmd, hi)
                } else {
                    0
                }
            } else {
                // Sub-step band narrower than `1` pulse: nearest discrete optical step.
                let near = (inf + (z_c / u_p).round() as i32).clamp(min_opt, max_opt);
                motor_steps_to(inp.start_opt_steps, start_cmd, near)
            }
        };
        let s0 = steps_to_band_at(MIN_S1_DECISION_MS);
        if s0 == 0 {
            return MIN_S1_DECISION_MS;
        }
        if inp.allow_pre_s1_motor {
            if pre_trigger_move_energy(act, s0, max_sps).0 <= max_duty_ms {
                return MIN_S1_DECISION_MS;
            }
            // Binary-search max pre-S1 steps fitting within `<= 2.5%` coil duty; remaining steps
            // must be slewed post-S1 (bounded below by continuous same-direction slew).
            let (mut lo_s, mut hi_s) = (0u32, s0);
            while lo_s < hi_s {
                let mid = lo_s + (hi_s - lo_s).div_ceil(2);
                if pre_trigger_move_energy(act, mid, max_sps).0 <= max_duty_ms {
                    lo_s = mid;
                } else {
                    hi_s = mid - 1;
                }
            }
            let mut t_b = MIN_S1_DECISION_MS;
            for _ in 0..4 {
                let rem = steps_to_band_at(t_b).saturating_sub(lo_s);
                t_b = MIN_S1_DECISION_MS + drive_ms(rem);
            }
            return t_b;
        }
        let mut t_b = MIN_S1_DECISION_MS;
        let mut best_ms = f64::INFINITY;
        let mut last_sb = 0u32;
        for _ in 0..5 {
            let sb = steps_to_band_at(t_b);
            last_sb = sb;
            t_b = MIN_S1_DECISION_MS + drive_ms(sb);
            let z_chk =
                inp.target_ext_um_at_s1 + inp.target_vel_um_per_ms * (t_b + inp.shutter_lag_ms);
            let z_start = f64::from(inp.start_opt_steps - inf) * u_p;
            if sb == 0 && (z_start - z_chk).abs() <= r_um + 1e-9 {
                best_ms = best_ms.min(t_b);
            }
        }
        if last_sb > 0 {
            best_ms = best_ms.min(t_b);
        }
        // Moving target drifting into `start_opt_steps` without any motor command (`0` steps):
        if inp.target_vel_um_per_ms.abs() > 1e-12 {
            let z_start = f64::from(inp.start_opt_steps - inf) * u_p;
            let t1 = (z_start - r_um - inp.target_ext_um_at_s1) / inp.target_vel_um_per_ms
                - inp.shutter_lag_ms;
            let t2 = (z_start + r_um - inp.target_ext_um_at_s1) / inp.target_vel_um_per_ms
                - inp.shutter_lag_ms;
            let (ta, tb) = if t1 <= t2 { (t1, t2) } else { (t2, t1) };
            if tb >= MIN_S1_DECISION_MS {
                best_ms = best_ms.min(ta.max(MIN_S1_DECISION_MS));
            }
        }
        best_ms.max(MIN_S1_DECISION_MS)
    };
    let min_crit_band_ms = min_band_latency_ms(inp.coc_crit_um);
    let min_fl_band_ms = min_band_latency_ms(inp.coc_false_lock_um).min(min_crit_band_ms);

    // Optional duty-capped (`<= 2.5%`) pre-S1 prepositioning.
    if inp.allow_pre_s1_motor {
        let z_s1 = inp.target_ext_um_at_s1
            + inp.target_vel_um_per_ms * (MIN_S1_DECISION_MS + inp.shutter_lag_ms);
        let opt_s1 = (inf + (z_s1 / u_p).round() as i32).clamp(min_opt, max_opt);
        let pre_steps = motor_steps_to(inp.start_opt_steps, start_cmd, opt_s1);
        let (active_ms, pre_mwh) = pre_trigger_move_energy(act, pre_steps, max_sps);
        if active_ms <= max_duty_ms {
            let final_z = f64::from(opt_s1 - inf) * u_p;
            let err_um = (final_z - z_s1).abs();
            let coc = err_um / f_eff;
            let duty_pct = 100.0 * (active_ms / PRE_TRIGGER_DUTY_WINDOW_MS);
            return KinematicOracleOutcome {
                latency_ms: MIN_S1_DECISION_MS,
                final_opt_steps: opt_s1,
                residual_defocus_um: err_um,
                coc_um: coc,
                hit_crit: coc <= inp.coc_crit_um,
                hit_std: coc <= inp.coc_std_um,
                false_lock: coc > inp.coc_false_lock_um,
                post_s1_mwh: 0.0,
                extra_pre_s1_mwh: pre_mwh,
                pre_s1_duty_pct: duty_pct,
                steps_moved: pre_steps,
                min_crit_band_ms: MIN_S1_DECISION_MS,
                min_fl_band_ms: MIN_S1_DECISION_MS,
            };
        }
    }

    // S1-only kinematic intercept: 3 fixed-point iterations converge to the exact 1-step pulse.
    let mut t_ms = MIN_S1_DECISION_MS;
    let mut tgt_opt = inp.start_opt_steps;
    let mut steps = 0u32;
    for _ in 0..4 {
        let z_t = inp.target_ext_um_at_s1 + inp.target_vel_um_per_ms * (t_ms + inp.shutter_lag_ms);
        tgt_opt = (inf + (z_t / u_p).round() as i32).clamp(min_opt, max_opt);
        steps = motor_steps_to(inp.start_opt_steps, start_cmd, tgt_opt);
        t_ms = MIN_S1_DECISION_MS + drive_ms(steps);
    }
    let post_mwh = if steps == 0 {
        0.0
    } else if inp.frame_plant_kinematics {
        pre_trigger_move_energy(act, steps, max_sps).1
    } else {
        act.drive_energy_mj(steps, max_sps) / crate::pareto::MWH_TO_MJ
    };
    let z_true = inp.target_ext_um_at_s1 + inp.target_vel_um_per_ms * (t_ms + inp.shutter_lag_ms);
    let z_opt = f64::from(tgt_opt - inf) * u_p;
    let err_um = (z_opt - z_true).abs();
    let coc = err_um / inp.shooting_aperture_f.max(0.5);
    KinematicOracleOutcome {
        latency_ms: t_ms,
        final_opt_steps: tgt_opt,
        residual_defocus_um: err_um,
        coc_um: coc,
        hit_crit: coc <= inp.coc_crit_um,
        hit_std: coc <= inp.coc_std_um,
        false_lock: coc > inp.coc_false_lock_um,
        post_s1_mwh: post_mwh,
        extra_pre_s1_mwh: 0.0,
        pre_s1_duty_pct: 0.0,
        steps_moved: steps,
        min_crit_band_ms: min_crit_band_ms.min(t_ms),
        min_fl_band_ms: min_fl_band_ms.min(t_ms),
    }
}

/// Generative observation & plant nuisance side-information passed to
/// [`NoisyBayesOracleController`].
///
/// **Hard zero-leakage invariant**: contains NO target focus position, NO target distance, and NO
/// target pulse field — the oracle can localize focus *only* through realized noisy phase/contrast
/// observations delivered by the closed-loop camera plant.
#[derive(Debug, Clone, Copy)]
pub struct NoisyBayesSideInfo {
    /// Exact unit backlash in steps (`None` = use nominal profile backlash only).
    pub true_backlash_steps: Option<i32>,
    /// Exact unit multiplicative phase sensitivity scale (`1.0` nominal).
    pub true_phase_gain_scale: f64,
    /// Exact unit additive phase zero-point offset (`µm`, `0.0` nominal).
    pub true_cal_offset_um: f64,
    /// Exact unit multiplicative read-noise scale (`1.0` nominal).
    pub true_read_noise_scale: f64,
    /// Bitmask of 3x3 ROI tiles (`b0..b8`) lying on the foreground target layer (zero `z*` leak;
    /// models an ideal RGB semantic foreground mask). `0x01ff` when uniform or masked out.
    pub subject_tile_mask: u16,
    /// Bitmask of 3x3 specular-clipped tiles (`0` when none or masked out).
    pub specular_tile_mask: u16,
    /// Exact in-focus high-band excess contrast amplitude `A_hi` (`None` = unknown, profile MLE).
    pub true_cdaf_amp_hi: Option<f64>,
    /// Exact in-focus low-band excess contrast amplitude `A_lo` (`None` = unknown, profile MLE).
    pub true_cdaf_amp_lo: Option<f64>,
    /// Base high-band defocus width at reference `f/2.8` (`µm`).
    pub cdaf_w_hi_f28_um: f64,
    /// Ratio `w_lo / w_hi` (or explicit `f/2.8` `w_lo` when `gaussian_cdaf` is true).
    pub cdaf_w_lo_f28_um: f64,
    /// True if CDAF follows Gaussian `exp(-dz^2 / (2 w^2))` rather than Lorentzian `(1+(dz/w)^2)^-1`.
    pub gaussian_cdaf: bool,
    /// Optional known periodic spatial alias pitch (`µm`, still requires CDAF to break symmetry).
    pub periodic_pitch_um: Option<f64>,
    /// Optional known target extension velocity (`µm/ms`; carries no initial position `z*(0)`).
    pub true_vel_um_per_ms: Option<f64>,
    /// Optional pre-S1 aiming pan bias (`µm`) when camera is panning pre-S1.
    pub pre_s1_pan_bias_um: f64,
    /// Optional ambient temperature (`°C`).
    pub ambient_temp_c: Option<f64>,
}

impl NoisyBayesSideInfo {
    /// Blind single-stream configuration (zero hidden tolerances, zero semantic foreground mask,
    /// zero known peak contrast amplitude, zero known target velocity): isolates pure classical
    /// filter/policy suboptimality (Bucket 3) vs semantic & plant observability (Bucket 2).
    pub const fn blind_lorentzian() -> Self {
        Self {
            true_backlash_steps: None,
            true_phase_gain_scale: 1.0,
            true_cal_offset_um: 0.0,
            true_read_noise_scale: 1.0,
            subject_tile_mask: 0x01ff,
            specular_tile_mask: 0,
            true_cdaf_amp_hi: None,
            true_cdaf_amp_lo: None,
            cdaf_w_hi_f28_um: 52.0,
            cdaf_w_lo_f28_um: 52.0 * 2.7,
            gaussian_cdaf: false,
            periodic_pitch_um: None,
            true_vel_um_per_ms: None,
            pre_s1_pan_bias_um: 0.0,
            ambient_temp_c: None,
        }
    }

    /// Blind Gaussian-CDAF configuration for camera-agnostic `profile_eval`.
    pub const fn blind_gaussian() -> Self {
        Self {
            cdaf_w_hi_f28_um: 45.0,
            cdaf_w_lo_f28_um: 140.0,
            gaussian_cdaf: true,
            ..Self::blind_lorentzian()
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct OracleCdafObs {
    z_um: f64,
    sig_hi: f64,
    sd_hi: f64,
    sig_lo: f64,
    sd_lo: f64,
    w_hi: f64,
    w_lo: f64,
}

/// Closed-loop causal noisy-observation Bayesian POMDP oracle (`sim/eval` only, `is_oracle: true`).
#[derive(Debug, Clone)]
pub struct NoisyBayesOracleController {
    profile: CameraProfile,
    alpha: f64,
    allow_pre_s1: bool,
    side: NoisyBayesSideInfo,
    z_min_um: f64,
    z_max_um: f64,
    dz_um: f64,
    log_phase: [f64; ORACLE_GRID_BINS],
    log_cdaf: [f64; ORACLE_GRID_BINS],
    cdaf_obs: Vec<OracleCdafObs>,
    opt_pulse: i32,
    cmd_pulse: i32,
    dir: MotorDir,
    pose_init: bool,
    inf_pulse: i32,
    um_per_step: f64,
    r_crit_um: f64,
    r_fl_um: f64,
    shutter_lag_ms: f64,
    l1_fast: bool,
    last_t_ms: f64,
    pre_stable_ms: f64,
    pre_last_t: Option<f64>,
    pre_moved: bool,
    pre_used_ms: f64,
    sub_mean_um: f64,
    sub_prec: f64,
    step_idx: u16,
    wait_cnt: u8,
    phase_llr: f64,
    cdaf_llr: f64,
    roi_no_pdaf: bool,
}

impl NoisyBayesOracleController {
    pub fn new(
        profile: &CameraProfile,
        alpha: f64,
        allow_pre_s1: bool,
        side: NoisyBayesSideInfo,
    ) -> Self {
        let stroke = profile.lens.normal_stroke_um().max(100.0);
        let coc_std = profile.lens.coc_standard_um.max(4.0);
        let coc_crit = (0.6 * coc_std).max(profile.lens.coc_limit_um);
        let r_c = profile
            .lens
            .half_dof_um(profile.lens.min_f_number, coc_crit);
        Self {
            profile: *profile,
            alpha: alpha.clamp(0.0, 1.0),
            allow_pre_s1,
            side,
            z_min_um: 0.0,
            z_max_um: stroke,
            dz_um: stroke / ((ORACLE_GRID_BINS - 1) as f64),
            log_phase: [0.0; ORACLE_GRID_BINS],
            log_cdaf: [0.0; ORACLE_GRID_BINS],
            cdaf_obs: Vec::with_capacity(24),
            opt_pulse: profile.actuator().home_pos_steps,
            cmd_pulse: profile.actuator().home_pos_steps,
            dir: MotorDir::Near,
            pose_init: false,
            inf_pulse: profile.actuator().infinity_pos_steps,
            um_per_step: profile.nominal_um_per_step().max(0.05),
            r_crit_um: r_c,
            r_fl_um: 1.5 * r_c,
            shutter_lag_ms: 0.0,
            l1_fast: false,
            last_t_ms: 0.0,
            pre_stable_ms: 0.0,
            pre_last_t: None,
            pre_moved: false,
            pre_used_ms: 0.0,
            sub_mean_um: 0.0,
            sub_prec: 0.0,
            step_idx: 0,
            wait_cnt: 0,
            phase_llr: 0.0,
            cdaf_llr: 0.0,
            roi_no_pdaf: !profile.phase_detect().is_present(),
        }
    }

    #[inline]
    fn bin_z(&self, i: usize) -> f64 {
        self.z_min_um + (i as f64) * self.dz_um
    }

    #[inline]
    fn lash(&self) -> i32 {
        if let Some(b) = self.side.true_backlash_steps {
            return b.max(0);
        }
        let act = self.profile.actuator();
        if !act.requires_anti_backlash() {
            0
        } else {
            act.nominal_backlash_steps_i32().max(0)
        }
    }

    #[inline]
    fn max_sps(&self) -> u16 {
        self.profile
            .actuator()
            .max_velocity_at_temp_sps(self.side.ambient_temp_c)
            .max(1)
    }

    fn sync_pose(&mut self, cmd: i32, dir: MotorDir) {
        let lash = self.lash();
        if !self.pose_init {
            self.pose_init = true;
            self.cmd_pulse = cmd;
            self.dir = dir;
            self.opt_pulse = match dir {
                MotorDir::Near => cmd,
                MotorDir::Far => cmd + lash,
            };
            return;
        }
        if cmd != self.cmd_pulse {
            self.dir = if cmd > self.cmd_pulse {
                MotorDir::Near
            } else {
                MotorDir::Far
            };
            self.opt_pulse = match self.dir {
                MotorDir::Near => self.opt_pulse.max(cmd),
                MotorDir::Far => self.opt_pulse.min(cmd + lash),
            };
            self.cmd_pulse = cmd;
        }
    }

    #[inline]
    fn cur_z(&self) -> f64 {
        f64::from(self.opt_pulse - self.inf_pulse) * self.um_per_step
    }

    /// Direct single-leg command to place optical plane at `target_z_um` using exact backlash `B_true`
    /// (zero anti-backlash reversal whenever `true_backlash_steps.is_some()`!).
    fn direct_cmd_for_z(&self, target_z_um: f64) -> i32 {
        let act = self.profile.actuator();
        let lash = self.lash();
        let min_opt = (act.pos_min_steps + lash).min(self.inf_pulse);
        let tgt_opt = (self.inf_pulse + (target_z_um / self.um_per_step).round() as i32)
            .clamp(min_opt, act.pos_max_steps);
        let raw = if tgt_opt > self.opt_pulse {
            tgt_opt
        } else if tgt_opt < self.opt_pulse {
            tgt_opt - lash
        } else {
            self.cmd_pulse
        };
        act.clamp_pos(raw)
    }

    fn normalize_phase(&mut self) {
        let mx = self
            .log_phase
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        if !mx.is_finite() {
            self.log_phase = [0.0; ORACLE_GRID_BINS];
            return;
        }
        for v in &mut self.log_phase {
            *v = (*v - mx).max(ORACLE_LOG_FLOOR);
        }
    }

    fn shift_posterior(&mut self, shift_um: f64) {
        if shift_um.abs() < 0.05 * self.dz_um {
            return;
        }
        let sb = shift_um / self.dz_um;
        let mut next = [ORACLE_LOG_FLOOR; ORACLE_GRID_BINS];
        for (i, slot) in next.iter_mut().enumerate() {
            let src = ((i as f64) - sb).clamp(0.0, (ORACLE_GRID_BINS - 1) as f64);
            let j0 = src.floor() as usize;
            let j1 = (j0 + 1).min(ORACLE_GRID_BINS - 1);
            let t = src - (j0 as f64);
            *slot = (1.0 - t) * self.log_phase[j0] + t * self.log_phase[j1];
        }
        self.log_phase = next;
        for obs in &mut self.cdaf_obs {
            obs.z_um += shift_um;
        }
        self.recompute_cdaf();
    }

    fn update_phase_likelihood(
        &mut self,
        z_lens: f64,
        dz_raw: f64,
        sigma_um: f64,
        snr: f64,
        pan_bias: f64,
    ) {
        let g = self.side.true_phase_gain_scale.clamp(0.5, 2.0);
        let z_center = z_lens + (dz_raw - self.side.true_cal_offset_um - pan_bias) / g;
        let sig = (sigma_um / g).max(1.2);
        let eps = (0.004 + 0.35 * (-0.38 * snr * snr).exp()).clamp(0.002, 0.45);
        let log_eps = eps.ln();
        let mut best_add = 0.0f64;
        for i in 0..ORACLE_GRID_BINS {
            let z = self.bin_z(i);
            let mut core = if let Some(pitch) = self.side.periodic_pitch_um {
                // Exact periodic harmonic comb likelihood (all integer harmonics `z_center + m*pitch`).
                let p = (pitch / g).max(30.0);
                let mut acc = f64::NEG_INFINITY;
                for m in -3i32..=3 {
                    let u = (z - (z_center + f64::from(m) * p)) / sig;
                    let w = if m == 0 {
                        0.0
                    } else {
                        -0.18 * f64::from(m.abs())
                    };
                    acc = lse(acc, w - 2.0 * (1.0 + u * u / 3.0).ln());
                }
                acc
            } else {
                let u = (z - z_center) / sig;
                -2.2 * (1.0 + u * u / 3.5).ln()
            };
            core += (1.0 - eps).ln();
            let ll = lse(core, log_eps) - log_eps;
            if ll > best_add {
                best_add = ll;
            }
            self.log_phase[i] += ll;
        }
        let eff = if self.side.periodic_pitch_um.is_some() {
            0.35 * best_add
        } else {
            best_add
        };
        self.phase_llr = (self.phase_llr + eff.max(0.0)).min(100.0);
        self.normalize_phase();
    }

    fn update_cdaf_obs(&mut self, obs: OracleCdafObs) {
        self.cdaf_obs.push(obs);
        self.recompute_cdaf();
    }

    fn recompute_cdaf(&mut self) {
        self.log_cdaf = [0.0; ORACLE_GRID_BINS];
        self.cdaf_llr = 0.0;
        if self.cdaf_obs.is_empty() {
            return;
        }
        let gauss = self.side.gaussian_cdaf;
        let shape = |dz: f64, w: f64| -> f64 {
            let u = dz / w.max(6.0);
            if gauss {
                (-0.5 * u * u).exp()
            } else {
                1.0 / (1.0 + u * u)
            }
        };

        // Exact known-amplitude generative likelihood when `(true_cdaf_amp_hi, true_cdaf_amp_lo)`
        // are available (collapses 1st CDAF frame to exact symmetric defocus ring `z_0 ± |Δz|`,
        // breaks sign in 1 probe, and jumps straight to `z*`!).
        let mut best_ll = f64::NEG_INFINITY;
        let mut flat_chi2 = 0.0f64;
        if let (Some(a_hi), Some(a_lo)) = (self.side.true_cdaf_amp_hi, self.side.true_cdaf_amp_lo) {
            for r in &self.cdaf_obs {
                flat_chi2 += (r.sig_hi / r.sd_hi).powi(2) + (r.sig_lo / r.sd_lo).powi(2);
            }
            let mut min_chi2 = f64::INFINITY;
            for i in 0..ORACLE_GRID_BINS {
                let z = self.bin_z(i);
                let mut chi2 = 0.0f64;
                let mut raw_c2 = 0.0f64;
                for r in &self.cdaf_obs {
                    let dz = r.z_um - z;
                    let yh = a_hi * shape(dz, r.w_hi);
                    let yl = a_lo * shape(dz, r.w_lo);
                    // Account for flicker/pan/background-lobe contrast modulation (12%) while keeping
                    // exact generative DfD ring localization across all CDAF regimes.
                    let sh = r.sd_hi.hypot(0.12 * yh);
                    let sl = r.sd_lo.hypot(0.12 * yl);
                    let eh = (r.sig_hi - yh) / sh;
                    let el = (r.sig_lo - yl) / sl;
                    chi2 += eh * eh + el * el;
                    raw_c2 +=
                        ((r.sig_hi - yh) / r.sd_hi).powi(2) + ((r.sig_lo - yl) / r.sd_lo).powi(2);
                }
                min_chi2 = min_chi2.min(raw_c2.min(flat_chi2));
                let ll = -0.45 * chi2;
                self.log_cdaf[i] = ll;
                best_ll = best_ll.max(ll);
            }
            let cap = if self.phase_llr >= 3.5 && self.side.periodic_pitch_um.is_none() {
                -6.0
            } else {
                -28.0
            };
            if best_ll.is_finite() {
                for v in &mut self.log_cdaf {
                    *v = (*v - best_ll).clamp(cap, 0.0);
                }
            }
            self.cdaf_llr = (0.40 * (flat_chi2 - min_chi2).max(0.0)).min(80.0);
            return;
        } else if self.cdaf_obs.len() >= 2 {
            // Blind amplitude-marginalized foreground-masked 2D through-focus likelihood with
            // real-image spectrum mismatch tolerance (never biases sub-pixel phase).
            let mut best_k = 0usize;
            let mut min_k = 0usize;
            for (k, r) in self.cdaf_obs.iter().enumerate() {
                if r.sig_hi > self.cdaf_obs[best_k].sig_hi {
                    best_k = k;
                }
                if r.sig_hi < self.cdaf_obs[min_k].sig_hi {
                    min_k = k;
                }
            }
            let bk = &self.cdaf_obs[best_k];
            let diff_snr = (bk.sig_hi - self.cdaf_obs[min_k].sig_hi)
                / bk.sd_hi.hypot(self.cdaf_obs[min_k].sd_hi);
            if diff_snr < 1.8 {
                return;
            }
            let mut l_drop = 0.0f64;
            let mut r_drop = 0.0f64;
            for r in &self.cdaf_obs {
                let d = (bk.sig_hi - r.sig_hi) / bk.sd_hi.hypot(r.sd_hi);
                if r.z_um < bk.z_um - 0.3 * bk.w_hi {
                    l_drop = l_drop.max(d);
                }
                if r.z_um > bk.z_um + 0.3 * bk.w_hi {
                    r_drop = r_drop.max(d);
                }
            }
            let bracketed = l_drop >= 1.8 && r_drop >= 1.8;
            let max_hi = bk.sig_hi.max(0.0);
            let max_lo = self
                .cdaf_obs
                .iter()
                .map(|r| r.sig_lo)
                .fold(0.0f64, f64::max);
            let cap_hi = (5.5 * max_hi).max(4.0 * bk.sd_hi);
            let cap_lo = (5.0 * max_lo).max(4.0 * bk.sd_lo);
            let n_sc = 1.0 / (1.0 + 0.14 * (self.cdaf_obs.len() as f64));
            for i in 0..ORACLE_GRID_BINS {
                let z = self.bin_z(i);
                let (mut ggh, mut gyh, mut ggl, mut gyl) = (0.0, 0.0, 0.0, 0.0);
                for r in &self.cdaf_obs {
                    let gh = shape(r.z_um - z, r.w_hi);
                    let gl = shape(r.z_um - z, r.w_lo);
                    let sh = r.sd_hi.hypot(0.20 * r.sig_hi.abs().max(0.06 * max_hi));
                    let sl = r.sd_lo.hypot(0.18 * r.sig_lo.abs().max(0.06 * max_lo));
                    let wh = 1.0 / sh.powi(2);
                    let wl = 1.0 / sl.powi(2);
                    ggh += wh * gh * gh;
                    gyh += wh * gh * r.sig_hi.max(0.0);
                    ggl += wl * gl * gl;
                    gyl += wl * gl * r.sig_lo.max(0.0);
                }
                let ah = (gyh / (ggh + 1.0 / cap_hi.powi(2))).clamp(0.0, cap_hi);
                let al = (gyl / (ggl + 1.0 / cap_lo.powi(2))).clamp(0.0, cap_lo);
                let mut chi2 = 0.0f64;
                for r in &self.cdaf_obs {
                    let sh = r.sd_hi.hypot(0.20 * r.sig_hi.abs().max(0.06 * max_hi));
                    let sl = r.sd_lo.hypot(0.18 * r.sig_lo.abs().max(0.06 * max_lo));
                    let eh = (r.sig_hi.max(0.0) - ah * shape(r.z_um - z, r.w_hi)) / sh;
                    let el = (r.sig_lo.max(0.0) - al * shape(r.z_um - z, r.w_lo)) / sl;
                    chi2 += eh * eh + 0.55 * el * el;
                }
                let ll = -0.45 * n_sc * chi2;
                self.log_cdaf[i] = ll;
                best_ll = best_ll.max(ll);
            }
            let floor = if bracketed { -12.0 } else { -4.5 };
            if best_ll.is_finite() {
                for i in 0..ORACLE_GRID_BINS {
                    let mut v = (self.log_cdaf[i] - best_ll).clamp(floor, 0.0);
                    if !bracketed && (self.bin_z(i) - bk.z_um).abs() <= 1.2 * bk.w_hi {
                        v = v.max(-0.35);
                    }
                    self.log_cdaf[i] = v;
                }
            }
            let eff = if bracketed {
                l_drop.min(r_drop).max(0.65 * diff_snr)
            } else {
                0.5 * diff_snr
            };
            self.cdaf_llr = (0.50 * (eff - 1.4).max(0.0).powf(1.35)).min(45.0);
            return;
        }
        if best_ll.is_finite() {
            for v in &mut self.log_cdaf {
                *v = (*v - best_ll).clamp(-35.0, 0.0);
            }
        }
    }

    /// Returns `(z_bayes, p_in_crit, p_out_fl, second_mode_opt, llr_total, probs)`.
    fn posterior_stats(&self) -> (f64, f64, f64, Option<f64>, f64) {
        let mut comb = [0.0f64; ORACLE_GRID_BINS];
        let mut mx = f64::NEG_INFINITY;
        let mut mi = 0usize;
        for (i, slot) in comb.iter_mut().enumerate() {
            let v = self.log_phase[i] + self.log_cdaf[i];
            *slot = v;
            if v > mx {
                mx = v;
                mi = i;
            }
        }
        let mut p = [0.0f64; ORACLE_GRID_BINS];
        let mut s = 0.0f64;
        for i in 0..ORACLE_GRID_BINS {
            p[i] = (comb[i] - mx).max(ORACLE_LOG_FLOOR).exp();
            s += p[i];
        }
        let inv = 1.0 / s.max(1e-30);
        for v in &mut p {
            *v *= inv;
        }
        // Sub-bin MAP + local posterior mean inside `1.8 * r_fl`.
        let sub = if mi > 0 && mi + 1 < ORACLE_GRID_BINS {
            let den = comb[mi - 1] - 2.0 * comb[mi] + comb[mi + 1];
            if den < -1e-9 {
                (0.5 * (comb[mi - 1] - comb[mi + 1]) / den).clamp(-0.5, 0.5)
            } else {
                0.0
            }
        } else {
            0.0
        };
        let z_map = (self.bin_z(mi) + sub * self.dz_um).clamp(self.z_min_um, self.z_max_um);
        let (mut lw, mut lmu) = (0.0, 0.0);
        for (i, &pi) in p.iter().enumerate() {
            let z = self.bin_z(i);
            if (z - z_map).abs() <= 1.8 * self.r_fl_um {
                lw += pi;
                lmu += pi * z;
            }
        }
        let z_hat = if lw > 1e-9 {
            0.5 * (z_map + lmu / lw)
        } else {
            z_map
        };
        let hb = 0.5 * self.dz_um;
        let (mut pc, mut pf) = (0.0, 0.0);
        let mut sec_p = 0.0f64;
        let mut sec_z = None;
        let sep = (1.8 * self.r_crit_um).max(2.5 * self.dz_um);
        for (i, &pi) in p.iter().enumerate() {
            let z = self.bin_z(i);
            let ov_c = ((z + hb).min(z_hat + self.r_crit_um)
                - (z - hb).max(z_hat - self.r_crit_um))
            .max(0.0)
                / self.dz_um;
            let ov_f = ((z + hb).min(z_hat + self.r_fl_um) - (z - hb).max(z_hat - self.r_fl_um))
                .max(0.0)
                / self.dz_um;
            pc += pi * ov_c.clamp(0.0, 1.0);
            pf += pi * ov_f.clamp(0.0, 1.0);
            if (z - z_hat).abs() > sep
                && (i == 0 || comb[i] >= comb[i - 1])
                && (i + 1 == ORACLE_GRID_BINS || comb[i] >= comb[i + 1])
                && pi > sec_p
            {
                sec_p = pi;
                sec_z = Some(z);
            }
        }
        let sec = if sec_p > 0.16 * p[mi].max(1e-12) {
            sec_z
        } else {
            None
        };
        (
            z_hat,
            pc.clamp(0.0, 1.0),
            (1.0 - pf).clamp(0.0, 1.0),
            sec,
            self.phase_llr + self.cdaf_llr,
        )
    }

    /// Chooses 1-step maximum-EIG contrast probe (directly probes symmetric DfD ring / secondary
    /// mode to collapse sign ambiguity in a single frame!).
    fn choose_oracle_probe(
        &self,
        cur_z: f64,
        z_hat: f64,
        sec_z: Option<f64>,
        w_hi: f64,
        w_lo: f64,
    ) -> f64 {
        if let Some(z2) = sec_z {
            // Probe whichever of `{z_hat, z2}` requires the shorter slew (breaks front/back DfD
            // or periodic ambiguity in 1 minimum-latency frame!).
            let d1 = (z_hat - cur_z).abs();
            let d2 = (z2 - cur_z).abs();
            let near_1 = self
                .cdaf_obs
                .iter()
                .any(|r| (r.z_um - z_hat).abs() < 0.45 * w_hi);
            let near_2 = self
                .cdaf_obs
                .iter()
                .any(|r| (r.z_um - z2).abs() < 0.45 * w_hi);
            if !near_1 && (near_2 || d1 <= d2) {
                return z_hat;
            }
            if !near_2 {
                return z2;
            }
        }
        if !self
            .cdaf_obs
            .iter()
            .any(|r| (r.z_um - z_hat).abs() < 0.45 * w_hi)
            && self.cdaf_llr >= 1.2
        {
            return z_hat;
        }
        // Maximize Fisher slope `0.8 * w` when posterior is still broad (e.g. far Lorentzian tail).
        let stride = if self.cdaf_obs.len() <= 1 {
            (0.95 * w_lo).max(3.0 * self.um_per_step)
        } else {
            (1.45 * w_lo).max(5.0 * self.um_per_step)
        };
        let mut best_z = z_hat;
        let mut best_sc = -1.0f64;
        for i in (2..ORACLE_GRID_BINS - 2).step_by(3) {
            let z = self.bin_z(i);
            let nearest = self
                .cdaf_obs
                .iter()
                .map(|r| (r.z_um - z).abs())
                .fold(f64::INFINITY, f64::min);
            if nearest < 0.45 * w_hi {
                continue;
            }
            let lp = (self.log_phase[i] + self.log_cdaf[i]).max(-20.0);
            let dist_pen = 1.0 / (1.0 + 0.35 * (z - cur_z).abs() / stride);
            let sc = (0.5 * lp).exp() * (nearest / (nearest + 0.7 * w_lo)) * dist_pen;
            if sc > best_sc {
                best_sc = sc;
                best_z = z;
            }
        }
        best_z.clamp(self.z_min_um, self.z_max_um)
    }

    fn fuse_masked_zones(&self, zones: &[PdafZoneSample], k_pd: f64) -> Option<(f64, f64, f64)> {
        let mut sw = 0.0f64;
        let mut sdz = 0.0f64;
        let mut ssnr2 = 0.0f64;
        let clean_mask = self.side.subject_tile_mask & !self.side.specular_tile_mask;
        let eff_mask = if clean_mask != 0 {
            clean_mask
        } else {
            self.side.subject_tile_mask
        };
        for z in zones {
            if !z.in_pdaf_region || !z.phase_defocus_um.is_finite() || z.sigma_um >= 650.0 {
                continue;
            }
            let bit = (z.zone_id as usize).min(15);
            if ((eff_mask >> bit) & 1) == 0 {
                continue;
            }
            if !self.profile.phase_detect().has_vertical_disparity() && z.hv_ratio < 0.08 {
                continue;
            }
            let c_min = z.contrast_l.min(z.contrast_r);
            if c_min < 1.8 {
                continue;
            }
            let w = 1.0 / (z.sigma_um * z.sigma_um).max(1.5);
            sw += w;
            sdz += w * z.phase_defocus_um;
            let snr = (0.5 * (z.contrast_l + z.contrast_r) / 3.8).max(k_pd / z.sigma_um.max(2.0));
            ssnr2 += snr * snr;
        }
        if sw > 0.0 {
            Some((sdz / sw, (1.0 / sw).sqrt().max(1.2), ssnr2.sqrt()))
        } else {
            None
        }
    }

    fn oracle_thresholds(&self) -> (f64, f64, f64, f64) {
        let a = self.alpha;
        let p_req = 0.14 + 0.75 * a.powf(0.84);
        let p_fl_max = 0.44 * (0.0020_f64 / 0.44).powf(a.powf(0.90));
        let min_llr = 0.85 + 3.60 * a.powf(1.1);
        let max_ms = 95.0 + 625.0 * a;
        (p_req, p_fl_max, min_llr, max_ms)
    }

    fn bracketed_masked_cdaf(&self) -> Option<(f64, f64, f64)> {
        if self.cdaf_obs.len() < 3 {
            return None;
        }
        let mut idx: Vec<usize> = (0..self.cdaf_obs.len()).collect();
        idx.sort_by(|&a, &b| self.cdaf_obs[a].z_um.total_cmp(&self.cdaf_obs[b].z_um));
        let mut bk = 0usize;
        let mut mn = f64::INFINITY;
        for (p, &i) in idx.iter().enumerate() {
            if self.cdaf_obs[i].sig_hi > self.cdaf_obs[idx[bk]].sig_hi {
                bk = p;
            }
            mn = mn.min(self.cdaf_obs[i].sig_hi);
        }
        if bk == 0 || bk + 1 >= idx.len() {
            return None;
        }
        let pk = &self.cdaf_obs[idx[bk]];
        let prom = (pk.sig_hi - mn) / pk.sd_hi.max(1e-12);
        if prom < 3.4 || pk.sig_hi / pk.sd_hi.max(1e-12) < 3.6 {
            return None;
        }
        let max_dl = idx[..bk]
            .iter()
            .map(|&i| {
                (pk.sig_hi - self.cdaf_obs[i].sig_hi) / pk.sd_hi.hypot(self.cdaf_obs[i].sd_hi)
            })
            .fold(0.0f64, f64::max);
        let max_dr = idx[bk + 1..]
            .iter()
            .map(|&i| {
                (pk.sig_hi - self.cdaf_obs[i].sig_hi) / pk.sd_hi.hypot(self.cdaf_obs[i].sd_hi)
            })
            .fold(0.0f64, f64::max);
        if max_dl < 2.2 || max_dr < 2.2 || max_dl + max_dr < 5.2 {
            return None;
        }
        let mut lk = bk - 1;
        while lk > 0 && pk.z_um - self.cdaf_obs[idx[lk]].z_um < 0.28 * pk.w_hi {
            lk -= 1;
        }
        let mut rk = bk + 1;
        while rk + 1 < idx.len() && self.cdaf_obs[idx[rk]].z_um - pk.z_um < 0.28 * pk.w_hi {
            rk += 1;
        }
        let l = &self.cdaf_obs[idx[lk]];
        let r = &self.cdaf_obs[idx[rk]];
        let fl = 1.0 / l.sig_hi.max(1e-6 * pk.sig_hi);
        let f0 = 1.0 / pk.sig_hi.max(1e-12);
        let fr = 1.0 / r.sig_hi.max(1e-6 * pk.sig_hi);
        let h1 = (pk.z_um - l.z_um).max(1.0);
        let h2 = (r.z_um - pk.z_um).max(1.0);
        let g1 = (f0 - fl) / h1;
        let g2 = (fr - f0) / h2;
        let a2 = (g2 - g1) / (h1 + h2);
        let z_est = if a2 > 1e-18 {
            let b1 = (h2 * g1 + h1 * g2) / (h1 + h2);
            pk.z_um + (-b1 / (2.0 * a2)).clamp(-0.7 * h1, 0.7 * h2)
        } else {
            pk.z_um
        };
        let hs = 0.5 * (h1 + h2);
        let sig = (0.45 * hs / max_dl.min(max_dr).sqrt())
            .hypot(0.10 * hs)
            .max(2.0);
        Some((
            z_est.clamp(self.z_min_um, self.z_max_um),
            sig,
            max_dl.min(max_dr) * 1.4,
        ))
    }

    fn select_mode(&self, ev: f64, want_pdaf: bool) -> SensorModeRequest {
        if !want_pdaf {
            if ev >= 3.5 {
                SensorModeRequest::new(SensorReadoutMode::Sm26Caf400, 0)
            } else if ev >= 1.2 {
                SensorModeRequest::new(SensorReadoutMode::Sm23Caf200, 0)
            } else if ev >= -0.4 {
                SensorModeRequest::new(SensorReadoutMode::Sm21Caf100, 0)
            } else if ev >= -2.5 {
                SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 0)
            } else {
                SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 1)
            }
        } else if self.l1_fast {
            if ev >= 3.2 {
                SensorModeRequest::new(SensorReadoutMode::Sm23Caf200, 0)
            } else if ev >= 1.3 {
                SensorModeRequest::new(SensorReadoutMode::Sm21Caf100, 0)
            } else {
                gr_af_core::idle_lv_mode(ev, 2.8)
            }
        } else if ev >= -1.2 {
            SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 0)
        } else if ev >= -3.0 {
            SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 1)
        } else {
            SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 3)
        }
    }

    fn assimilate_frame_obs(&mut self, fobs: &AfFrameObs) -> bool {
        self.sync_pose(fobs.obs.commanded_pulse, fobs.obs.motor_dir);
        if !fobs.is_pre_s1_cached {
            let dt = (fobs.obs.timestamp_ms - self.last_t_ms).clamp(0.0, 250.0);
            if let Some(v) = self.side.true_vel_um_per_ms {
                if dt > 0.0 {
                    self.shift_posterior(v * dt);
                }
            }
            self.last_t_ms = fobs.obs.timestamp_ms;
        }
        let z_lens = self.cur_z();
        let ap_scale = (fobs.af_aperture_f / 2.8).clamp(0.25, 8.0);
        let w_hi = (self.side.cdaf_w_hi_f28_um * ap_scale)
            .hypot(0.45 * fobs.in_motion_blur_um)
            .max(16.0);
        let w_lo = (self.side.cdaf_w_lo_f28_um * ap_scale)
            .hypot(0.45 * fobs.in_motion_blur_um)
            .max(40.0);

        // Ingest foreground-masked, read-noise-calibrated CDAF observation.
        let rn2 = self.side.true_read_noise_scale.powi(2).clamp(0.4, 3.0);
        let clean_mask = (self.side.subject_tile_mask & !self.side.specular_tile_mask) & 0x01ff;
        let use_mask = if clean_mask != 0 {
            clean_mask
        } else {
            self.side.subject_tile_mask & 0x01ff
        };
        if let Some(det) = &fobs.obs.cdaf.detail {
            if use_mask != 0x01ff && use_mask != 0 {
                let (mut sh, mut sl, mut nf_s, mut cnt) = (0.0, 0.0, 0.0, 0usize);
                for ti in 0..9 {
                    if ((use_mask >> ti) & 1) != 0 {
                        let tnf = det.tile_noise_floor[ti] * rn2;
                        sh += det.tile_fv_hi[ti] - tnf;
                        sl += det.tile_fv_lo[ti] - tnf;
                        nf_s += tnf;
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    let sc = (9.0 / (cnt as f64)).sqrt();
                    let sdh = (det.noise_sd_hi_est * sc * rn2.sqrt()).max(1e-12);
                    let sdl = (det.noise_sd_lo_est * sc * rn2.sqrt()).max(1e-12);
                    let _ = nf_s;
                    self.update_cdaf_obs(OracleCdafObs {
                        z_um: z_lens,
                        sig_hi: sh / (cnt as f64),
                        sd_hi: sdh,
                        sig_lo: sl / (cnt as f64),
                        sd_lo: sdl,
                        w_hi,
                        w_lo,
                    });
                }
            } else {
                let nf_h = fobs.obs.cdaf.noise_floor_est;
                let nf_l = det.noise_floor_lo_est;
                self.update_cdaf_obs(OracleCdafObs {
                    z_um: z_lens,
                    sig_hi: fobs.obs.cdaf.fv_hi - nf_h,
                    sd_hi: (det.noise_sd_hi_est * rn2.sqrt()).max(1e-12),
                    sig_lo: fobs.obs.cdaf.fv_lo - nf_l,
                    sd_lo: (det.noise_sd_lo_est * rn2.sqrt()).max(1e-12),
                    w_hi,
                    w_lo,
                });
            }
        }

        // Ingest foreground-masked phase (multi-scale raw `u16` strips + zones).
        let any_in = self.profile.phase_detect().is_present()
            && fobs.obs.pdaf_zones.iter().any(|z| z.in_pdaf_region);
        if fobs.pdaf_enabled && !fobs.obs.pdaf_zones.is_empty() {
            self.roi_no_pdaf = !any_in;
        }
        if !fobs.pdaf_enabled || !any_in {
            return false;
        }
        let pan_bias = if fobs.is_pre_s1_cached {
            self.side.pre_s1_pan_bias_um
        } else {
            0.0
        };
        let k_pd = self
            .profile
            .phase_detect()
            .phase_slope_um_per_px(fobs.af_aperture_f)
            .unwrap_or(24.81);
        let mut got = false;
        if let Some(raw) = fobs.zaf_raw.as_deref() {
            if raw.stack_n > 0 && (raw.in_box_mask & use_mask) != 0 {
                let pyr = if use_mask == 0x01ff {
                    RAW_PYR_FULL
                } else {
                    RAW_PYR_MULTISCALE
                };
                let est = correlate_raw_phase_strips(raw, use_mask, pyr);
                let zp = f64::from(est.z_peak_q5) / 32.0;
                if est.valid()
                    && est.sigma_q2 <= 660
                    && est.sec_q8 < 238
                    && est.pkr_q8 >= 28
                    && est.z_peak_q5 >= 96
                    && est.z_prom_q5 >= 84
                {
                    let dz = 0.25 * f64::from(est.defocus_q2);
                    let sig = (0.25 * f64::from(est.sigma_q2)).max(1.5);
                    self.update_phase_likelihood(z_lens, dz, sig, 0.82 * zp, pan_bias);
                    got = true;
                }
            }
        }
        if !got {
            if let Some((dz, sig, snr)) = self.fuse_masked_zones(&fobs.obs.pdaf_zones, k_pd) {
                self.update_phase_likelihood(z_lens, dz, sig, snr, pan_bias);
                got = true;
            }
        }
        if got {
            if let Some(v) = self.side.true_vel_um_per_ms {
                let age = fobs.frame_age_ms.clamp(0.0, 180.0);
                if age > 0.5 && !fobs.is_pre_s1_cached {
                    self.shift_posterior(v * age);
                }
            }
        }
        got
    }

    fn decide_oracle_frame(
        &mut self,
        fobs: &AfFrameObs,
        got_phase: bool,
        at_s1: bool,
    ) -> FrameAfCommand {
        let (z_hat, p_crit, p_fl, sec_z, llr) = self.posterior_stats();
        let (p_req, p_fl_max, min_llr, max_ms) = self.oracle_thresholds();
        let cur_z = self.cur_z();
        let max_sps = self.max_sps();
        let v = self.side.true_vel_um_per_ms.unwrap_or(0.0);
        let age_lead = if at_s1 {
            v * fobs.frame_age_ms.clamp(0.0, 180.0)
        } else {
            0.0
        };
        let z_now = (z_hat + age_lead).clamp(self.z_min_um, self.z_max_um);
        let elapsed = if at_s1 { 0.0 } else { fobs.obs.timestamp_ms };

        // Project exact motor intercept when `v` is known.
        let mut z_int = z_now;
        for _ in 0..3 {
            let cmd = self.direct_cmd_for_z(z_int);
            let dp = (cmd - self.cmd_pulse).unsigned_abs();
            let dt = if dp == 0 {
                0.0
            } else {
                actuator_drive_ms(self.profile.actuator(), dp, max_sps, false)
                    + self.profile.actuator().settle_ms()
            };
            z_int = (z_now + v * dt).clamp(self.z_min_um, self.z_max_um);
        }

        // Immediate Bayes-optimal lock when posterior mass in CoC and false-lock cap are met!
        if sec_z.is_none() && llr >= min_llr && p_crit >= p_req && p_fl <= p_fl_max {
            let cmd = self.direct_cmd_for_z(z_int);
            if cmd == self.cmd_pulse && (z_int - cur_z).abs() <= 0.65 * self.r_crit_um {
                return FrameAfCommand::Finish(AfStatus::Locked);
            }
            return FrameAfCommand::MoveAndFinish {
                via_pulse: None,
                target_pulse: cmd,
                max_pps: max_sps,
                confirm_frame: false,
                status: AfStatus::Locked,
            };
        }

        if !got_phase && self.phase_llr < 1.0 && self.side.true_cdaf_amp_hi.is_none() {
            if let Some((zp, zsig, prom)) = self.bracketed_masked_cdaf() {
                if prom >= 3.4 + 2.4 * self.alpha
                    && zsig <= (1.15 - 0.45 * self.alpha) * self.r_crit_um
                {
                    let cmd = self.direct_cmd_for_z(zp);
                    if cmd == self.cmd_pulse {
                        return FrameAfCommand::Finish(AfStatus::Locked);
                    }
                    return FrameAfCommand::MoveAndFinish {
                        via_pulse: None,
                        target_pulse: cmd,
                        max_pps: max_sps,
                        confirm_frame: false,
                        status: AfStatus::Locked,
                    };
                }
            }
        }

        // Budget / photon-starvation termination: Bayes decision between green Lock and Fallback.
        if !at_s1 && (elapsed >= max_ms || self.step_idx >= 50) {
            if llr >= min_llr && p_fl <= p_fl_max {
                let cmd = self.direct_cmd_for_z(z_int);
                if cmd == self.cmd_pulse {
                    return FrameAfCommand::Finish(AfStatus::Locked);
                }
                return FrameAfCommand::MoveAndFinish {
                    via_pulse: None,
                    target_pulse: cmd,
                    max_pps: max_sps,
                    confirm_frame: false,
                    status: AfStatus::Locked,
                };
            }
            return FrameAfCommand::Finish(AfStatus::SnapFallback);
        }

        // If phase fired (no periodic alias) and posterior still wider than CoC, either coadd in
        // low light or slew close and take 1 fast verification frame.
        let ev = fobs.obs.ev;
        let cur_m = SensorModeRequest::new(fobs.sensor_mode, fobs.svr).normalized();
        if got_phase && self.side.periodic_pitch_um.is_none() && sec_z.is_none() {
            let cmd = self.direct_cmd_for_z(z_int);
            let mut mreq = self.select_mode(ev, true);
            if ev <= -1.0
                && fobs.sensor_mode == SensorReadoutMode::Sm9Lv60
                && mreq.mode == SensorReadoutMode::Sm9Lv60
                && fobs.svr > mreq.svr
            {
                mreq = SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, fobs.svr);
            }
            let opt_m = (mreq.normalized() != cur_m).then_some(mreq);
            if cmd == self.cmd_pulse || (z_int - cur_z).abs() <= 1.2 * self.r_crit_um {
                self.wait_cnt = self.wait_cnt.saturating_add(1);
                let k = if ev <= -1.5 && fobs.svr < 3 { 2 } else { 1 };
                return FrameAfCommand::WaitFrames {
                    mode_req: opt_m,
                    coadd_frames: k,
                    discard_inflight: false,
                };
            }
            self.wait_cnt = 0;
            return FrameAfCommand::MoveTo {
                target_pulse: cmd,
                max_pps: max_sps,
                flyby: true,
                in_motion_read: false,
                mode_req: opt_m,
            };
        }

        // Non-flushing coherent low-light phase stacking (with `SVR = 7` escalation at `EV <= -1.2`)
        // before CDAF probing when the ROI overlaps the PDAF array.
        let horiz_blind = fobs.obs.cdaf.detail.as_ref().is_some_and(|d| {
            let nf = fobs.obs.cdaf.noise_floor_est;
            (d.fv_hi_v - nf) > 4.5 * (d.fv_hi_h - nf).max(1e-9)
        });
        let raw_st = fobs.zaf_raw.as_deref().map_or(1, |r| r.stack_n);
        if !self.roi_no_pdaf && !horiz_blind && ev <= 0.6 && self.alpha > 0.05 && sec_z.is_none() {
            if ev <= -1.2
                && self.alpha >= 0.30
                && fobs.sensor_mode == SensorReadoutMode::Sm9Lv60
                && fobs.svr < 7
                && raw_st >= 5
                && self.wait_cnt <= 2
            {
                self.wait_cnt = self.wait_cnt.saturating_add(1);
                return FrameAfCommand::WaitFrames {
                    mode_req: Some(SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 7)),
                    coadd_frames: 1,
                    discard_inflight: false,
                };
            }
            let max_w = if ev <= -1.2 && self.alpha >= 0.35 {
                4
            } else {
                2
            };
            let want_st = if fobs.svr >= 7 { 4 } else { 6 };
            if self.wait_cnt < max_w && raw_st < want_st {
                self.wait_cnt = self.wait_cnt.saturating_add(1);
                let opt_m = if fobs.sensor_mode == SensorReadoutMode::Sm9Lv60 {
                    None
                } else {
                    let mreq = self.select_mode(ev, true);
                    (mreq.normalized() != cur_m).then_some(mreq)
                };
                let k = if fobs.svr >= 3 || opt_m.is_some() {
                    1
                } else {
                    2
                };
                return FrameAfCommand::WaitFrames {
                    mode_req: opt_m,
                    coadd_frames: k,
                    discard_inflight: false,
                };
            }
        }

        // 1-step maximum-EIG contrast probe (fast 400/200 Hz continuous flyby readout!).
        let ap_scale = (fobs.af_aperture_f / 2.8).clamp(0.25, 8.0);
        let w_hi = (self.side.cdaf_w_hi_f28_um * ap_scale).max(18.0);
        let w_lo = (self.side.cdaf_w_lo_f28_um * ap_scale).max(45.0);
        let probe_z = self.choose_oracle_probe(cur_z, z_now, sec_z, w_hi, w_lo);
        let cmd = self.direct_cmd_for_z(probe_z);
        let want_pd = !self.roi_no_pdaf
            && !horiz_blind
            && self.side.periodic_pitch_um.is_none()
            && self.step_idx <= 1;
        let mreq = self.select_mode(ev, want_pd);
        let opt_m = (mreq.normalized() != cur_m).then_some(mreq);
        if cmd == self.cmd_pulse {
            if self.wait_cnt < 2 {
                self.wait_cnt = self.wait_cnt.saturating_add(1);
                return FrameAfCommand::WaitFrames {
                    mode_req: opt_m,
                    coadd_frames: 1,
                    discard_inflight: false,
                };
            }
            return FrameAfCommand::Finish(if llr >= min_llr && p_fl <= p_fl_max {
                AfStatus::Locked
            } else {
                AfStatus::SnapFallback
            });
        }
        let in_mot = !want_pd
            && mreq.svr == 0
            && matches!(
                mreq.mode,
                SensorReadoutMode::Sm26Caf400
                    | SensorReadoutMode::Sm23Caf200
                    | SensorReadoutMode::Sm21Caf100
            );
        FrameAfCommand::MoveTo {
            target_pulse: cmd,
            max_pps: max_sps,
            flyby: true,
            in_motion_read: in_mot,
            mode_req: opt_m,
        }
    }
}

impl FrameAfController for NoisyBayesOracleController {
    fn name(&self) -> &str {
        if self.allow_pre_s1 {
            "noisy_bayes_oracle_pre_s1"
        } else {
            "noisy_bayes_oracle_s1"
        }
    }

    fn supports_l1_fast_pdaf(&self) -> bool {
        self.profile.phase_detect().is_present()
    }

    fn phase_strip_stack_cap(&self) -> u8 {
        if self.profile.phase_detect().is_present() {
            8
        } else {
            1
        }
    }

    fn uses_phase_raw_strips(&self) -> bool {
        self.profile.phase_detect().is_present()
    }

    fn supports_direct_s2_handoff(&self) -> bool {
        true
    }

    fn supports_pre_s1_mode0(&self) -> bool {
        self.allow_pre_s1 && self.profile.phase_detect().is_present()
    }

    fn reset(&mut self, ctx: &FrameControllerContext) {
        self.profile = ctx.base.profile;
        self.inf_pulse = ctx.inf_pulse;
        self.um_per_step = ctx.base.um_per_pulse.max(0.05);
        let act = self.profile.actuator();
        let max_ext = f64::from((act.pos_max_steps - self.inf_pulse).max(4)) * self.um_per_step;
        self.z_min_um = 0.0;
        self.z_max_um = self.profile.lens.normal_stroke_um().max(max_ext).max(50.0);
        self.dz_um = (self.z_max_um - self.z_min_um) / ((ORACLE_GRID_BINS - 1) as f64);
        self.log_phase = [0.0; ORACLE_GRID_BINS];
        self.log_cdaf = [0.0; ORACLE_GRID_BINS];
        self.cdaf_obs.clear();
        self.pose_init = false;
        let shoot = self.profile.lens.clamp_f_number(ctx.shooting_aperture_f);
        let coc_std = self.profile.lens.coc_standard_um.max(4.0);
        let coc_crit = (0.6 * coc_std).max(self.profile.lens.coc_limit_um);
        let coc_fl = (30.0 / 19.0) * coc_std;
        self.r_crit_um = self.profile.lens.half_dof_um(shoot, coc_crit);
        self.r_fl_um = self.profile.lens.half_dof_um(shoot, coc_fl);
        self.l1_fast = ctx.l1_fast_pdaf_unlocked;
        self.last_t_ms = 0.0;
        self.pre_stable_ms = 0.0;
        self.pre_last_t = None;
        self.pre_moved = false;
        self.pre_used_ms = 0.0;
        self.step_idx = 0;
        self.wait_cnt = 0;
        self.phase_llr = 0.0;
        self.cdaf_llr = 0.0;
        self.roi_no_pdaf = !self.profile.phase_detect().is_present();
    }

    fn observe_pre_s1(&mut self, fobs: &AfFrameObs) -> Option<PreTriggerMotorCmd> {
        if !self.supports_pre_s1_mode0() || self.pre_moved {
            return None;
        }
        let t = fobs.obs.timestamp_ms;
        let dt = self
            .pre_last_t
            .map_or(fobs.obs.frame_dt_ms, |p| (t - p).clamp(0.0, 200.0));
        self.pre_last_t = Some(t);
        if fobs.gyro_omega_rad_s() > 0.14 {
            self.pre_stable_ms = 0.0;
            return None;
        }
        self.pre_stable_ms += dt;
        if let Some(v) = self.side.true_vel_um_per_ms {
            if self.phase_llr > 0.5 && dt > 0.0 {
                self.shift_posterior(v * dt);
            }
        }
        let got = self.assimilate_frame_obs(fobs);
        if !got || self.pre_stable_ms + 1e-6 < PRE_TRIGGER_MIN_STABLE_MS {
            return None;
        }
        let (z_hat, _, _, sec_z, llr) = self.posterior_stats();
        if sec_z.is_some() || llr < 1.8 {
            return None;
        }
        let v = self.side.true_vel_um_per_ms.unwrap_or(0.0);
        let max_sps = self.max_sps();
        let target = (z_hat + v * (2.5 * fobs.obs.frame_dt_ms)).clamp(self.z_min_um, self.z_max_um);
        if (target - self.cur_z()).abs() <= 0.65 * self.r_crit_um {
            return None;
        }
        let cmd = self.direct_cmd_for_z(target);
        let dp = (cmd - self.cmd_pulse).unsigned_abs();
        let (on_ms, _) = pre_trigger_move_energy(self.profile.actuator(), dp, max_sps);
        let cap_ms = PRE_TRIGGER_MAX_DUTY * PRE_TRIGGER_DUTY_WINDOW_MS - 0.5;
        if dp == 0 || self.pre_used_ms + on_ms > cap_ms {
            return None;
        }
        let d = if cmd >= self.cmd_pulse {
            MotorDir::Near
        } else {
            MotorDir::Far
        };
        self.sync_pose(cmd, d);
        self.cdaf_obs.clear();
        self.pre_used_ms += on_ms;
        self.pre_moved = true;
        Some(PreTriggerMotorCmd {
            via_pulse: None,
            target_pulse: cmd,
            max_pps: max_sps,
        })
    }

    fn on_s1(&mut self, cached_lv: Option<&AfFrameObs>) -> FrameAfCommand {
        let Some(fobs) = cached_lv else {
            return FrameAfCommand::WaitFrames {
                mode_req: None,
                coadd_frames: 1,
                discard_inflight: false,
            };
        };
        let got = self.assimilate_frame_obs(fobs);
        self.decide_oracle_frame(fobs, got, true)
    }

    fn step(&mut self, fobs: &AfFrameObs) -> FrameAfCommand {
        self.step_idx = self.step_idx.saturating_add(1);
        let got = self.assimilate_frame_obs(fobs);
        self.decide_oracle_frame(fobs, got, false)
    }
}

impl AfController for NoisyBayesOracleController {
    fn name(&self) -> &str {
        "noisy_bayes_oracle"
    }

    fn reset(&mut self, ctx: &ControllerContext) {
        self.profile = ctx.profile;
        let act = self.profile.actuator();
        // Generic `AfController` plants (`LeadscrewPlant`) measure optical extension from step 0
        // across `[0, pos_max_steps]` with `um_per_step = nominal_um_per_step()`.
        self.inf_pulse = 0;
        self.um_per_step = ctx.um_per_pulse.max(0.05);
        let max_ext = f64::from(act.pos_max_steps.max(4)) * self.um_per_step;
        self.z_min_um = 0.0;
        self.z_max_um = self.profile.lens.normal_stroke_um().max(max_ext).max(50.0);
        self.dz_um = (self.z_max_um - self.z_min_um) / ((ORACLE_GRID_BINS - 1) as f64);
        self.log_phase = [0.0; ORACLE_GRID_BINS];
        self.log_cdaf = [0.0; ORACLE_GRID_BINS];
        self.cdaf_obs.clear();
        self.pose_init = false;
        let ap = self.profile.lens.clamp_f_number(ctx.aperture_f);
        self.r_crit_um = self.profile.lens.critical_half_dof_um(ap);
        self.r_fl_um = 1.5 * self.r_crit_um;
        self.shutter_lag_ms = ctx.shutter_lag_ms.clamp(0.0, 120.0);
        self.last_t_ms = 0.0;
        self.sub_mean_um = 0.0;
        self.sub_prec = 0.0;
        self.step_idx = 0;
        self.wait_cnt = 0;
        self.phase_llr = 0.0;
        self.cdaf_llr = 0.0;
        self.roi_no_pdaf = !self.profile.phase_detect().is_present();
    }

    fn step(&mut self, obs: &AfObservation) -> AfCommand {
        self.step_idx = self.step_idx.saturating_add(1);
        self.sync_pose(obs.commanded_pulse, obs.motor_dir);
        if self.step_idx > 1 {
            let dt = (obs.timestamp_ms - self.last_t_ms).clamp(0.0, 250.0);
            if let Some(v) = self.side.true_vel_um_per_ms {
                self.shift_posterior(v * dt);
                if self.sub_prec > 0.0 {
                    self.sub_mean_um =
                        (self.sub_mean_um + v * dt).clamp(self.z_min_um, self.z_max_um);
                }
            }
        }
        self.last_t_ms = obs.timestamp_ms;
        let z_lens = self.cur_z();
        let ap_scale = (obs.aperture_f / 2.8).clamp(0.25, 8.0);
        let w_hi = (self.side.cdaf_w_hi_f28_um * ap_scale).max(10.0);
        let w_lo = (self.side.cdaf_w_lo_f28_um * ap_scale).max(32.0);
        let nf = obs.cdaf.noise_floor_est.max(1e-9);
        let ks = f64::from(obs.coadded_frames.max(1)).sqrt();
        let sig_hi = obs.cdaf.fv_hi - nf;
        let sig_lo = obs.cdaf.fv_lo - nf;
        let sd_hi = ((0.08 * nf + 0.02 * sig_hi.max(0.0)) / ks).max(1e-6);
        let sd_lo = ((0.07 * nf + 0.02 * sig_lo.max(0.0)) / ks).max(1e-6);
        self.update_cdaf_obs(OracleCdafObs {
            z_um: z_lens,
            sig_hi,
            sd_hi,
            sig_lo,
            sd_lo,
            w_hi,
            w_lo,
        });

        let k_pd = self
            .profile
            .phase_detect()
            .phase_slope_um_per_px(obs.aperture_f)
            .unwrap_or(24.0);
        let got_pd = if self.profile.phase_detect().is_present() {
            if let Some((dz, sig, snr)) = self.fuse_masked_zones(&obs.pdaf_zones, k_pd) {
                self.update_phase_likelihood(z_lens, dz, sig, snr, 0.0);
                // Remove unit calibration offset and slope tolerance (matching
                // `update_phase_likelihood`) before fusing into the continuous sub-step estimator.
                let g = self.side.true_phase_gain_scale.clamp(0.5, 2.0);
                let dz_cal = (dz - self.side.true_cal_offset_um) / g;
                let sig_cal = (sig / g).max(0.25);
                let z_obs = z_lens + dz_cal;
                let var = sig_cal.powi(2);
                let p_new = self.sub_prec + 1.0 / var;
                self.sub_mean_um = if self.sub_prec > 0.0 {
                    (self.sub_prec * self.sub_mean_um + z_obs / var) / p_new
                } else {
                    z_obs
                }
                .clamp(self.z_min_um, self.z_max_um);
                self.sub_prec = p_new;
                true
            } else {
                false
            }
        } else {
            false
        };

        // Continuous 2-point Pentland Gaussian DfD estimate on pure-CDAF frames.
        let mut cdaf_sub: Option<(f64, f64)> = None;
        if self.sub_prec <= 0.0 && self.cdaf_obs.len() >= 2 {
            let mut best_i = 0usize;
            for i in 1..self.cdaf_obs.len() {
                if self.cdaf_obs[i].sig_hi + 0.5 * self.cdaf_obs[i].sig_lo
                    > self.cdaf_obs[best_i].sig_hi + 0.5 * self.cdaf_obs[best_i].sig_lo
                {
                    best_i = i;
                }
            }
            let b = &self.cdaf_obs[best_i];
            let b_snr_hi = b.sig_hi / b.sd_hi.max(1e-9);
            let b_snr_lo = b.sig_lo / b.sd_lo.max(1e-9);
            let mut best_est: Option<(f64, f64)> = None;
            for (j, o) in self.cdaf_obs.iter().enumerate() {
                if j == best_i {
                    continue;
                }
                let sep = (b.z_um - o.z_um).abs();
                let o_snr_hi = o.sig_hi / o.sd_hi.max(1e-9);
                if b_snr_hi >= 7.0 && o_snr_hi >= 5.0 && sep >= 0.30 * w_hi && sep <= 3.6 * w_hi {
                    let ratio = (b.sig_hi / o.sig_hi).ln();
                    let zh = 0.5 * (b.z_um + o.z_um) + (w_hi * w_hi / (b.z_um - o.z_um)) * ratio;
                    let rel_sd = (1.0 / b_snr_hi).hypot(1.0 / o_snr_hi).hypot(0.028);
                    let zs = ((w_hi * w_hi / sep) * rel_sd).max(0.8);
                    if zh.is_finite() && best_est.is_none_or(|(_, s)| zs < s) {
                        best_est = Some((zh.clamp(self.z_min_um, self.z_max_um), zs));
                    }
                } else if b_snr_lo >= 6.0
                    && o.sig_lo / o.sd_lo.max(1e-9) >= 4.5
                    && sep >= 0.25 * w_lo
                    && sep <= 3.6 * w_lo
                {
                    let o_snr_lo = o.sig_lo / o.sd_lo.max(1e-9);
                    let ratio = (b.sig_lo / o.sig_lo).ln();
                    let zh = 0.5 * (b.z_um + o.z_um) + (w_lo * w_lo / (b.z_um - o.z_um)) * ratio;
                    let rel_sd = (1.0 / b_snr_lo).hypot(1.0 / o_snr_lo).hypot(0.028);
                    let zs = ((w_lo * w_lo / sep) * rel_sd).max(2.0);
                    if zh.is_finite() && best_est.is_none_or(|(_, s)| zs < s) {
                        best_est = Some((zh.clamp(self.z_min_um, self.z_max_um), zs));
                    }
                }
            }
            cdaf_sub = best_est;
        }

        let (grid_z, mut p_crit, mut p_fl, mut sec_z, mut llr) = self.posterior_stats();
        let (p_req, p_fl_max, min_llr, max_ms) = self.oracle_thresholds();
        let z_hat = if self.sub_prec > 0.0 {
            sec_z = None;
            llr = llr.max(12.0);
            self.sub_mean_um
        } else if let Some((cz, csd)) = cdaf_sub {
            if csd <= 2.5 * self.r_crit_um {
                sec_z = None;
                llr = llr.max(8.0);
            }
            cz
        } else {
            grid_z
        };
        let v = self.side.true_vel_um_per_ms.unwrap_or(0.0);
        let max_sps = self.max_sps();
        let mut z_int = (z_hat + v * self.shutter_lag_ms).clamp(self.z_min_um, self.z_max_um);
        for _ in 0..3 {
            let cmd = self.direct_cmd_for_z(z_int);
            let dp = (cmd - self.cmd_pulse).unsigned_abs();
            let dt = if dp == 0 {
                0.0
            } else {
                self.profile.actuator().drive_time_ms(dp, max_sps)
            };
            z_int = (z_hat + v * (dt + self.shutter_lag_ms)).clamp(self.z_min_um, self.z_max_um);
        }
        let sub_sd = if self.sub_prec > 0.0 {
            Some((1.0 / self.sub_prec).sqrt())
        } else {
            cdaf_sub.and_then(|(_, csd)| {
                let hi_confirmed = self
                    .cdaf_obs
                    .iter()
                    .any(|o| o.sig_hi > 0.55 * o.sig_lo && o.sig_hi / o.sd_hi.max(1e-9) >= 8.0);
                hi_confirmed.then_some(csd)
            })
        };
        if let Some(sd) = sub_sd {
            let opt_p = (self.inf_pulse + (z_int / self.um_per_step).round() as i32)
                .clamp(0, self.profile.actuator().pos_max_steps);
            let q_err = (f64::from(opt_p - self.inf_pulse) * self.um_per_step - z_int).abs();
            p_crit = gr_af_core::gauss_band_prob(q_err, self.r_crit_um, sd);
            p_fl = 1.0 - gr_af_core::gauss_band_prob(q_err, self.r_fl_um, sd);
        }

        if sec_z.is_none() && llr >= min_llr && p_crit >= p_req && p_fl <= p_fl_max {
            let cmd = self.direct_cmd_for_z(z_int);
            if cmd == self.cmd_pulse {
                return AfCommand::Finish(AfStatus::Locked);
            }
            return AfCommand::MoveAndFinish {
                via_pulse: None,
                target_pulse: cmd,
                max_pps: max_sps,
                status: AfStatus::Locked,
            };
        }

        let budget = max_ms.max(6.0 * obs.frame_dt_ms).min(780.0);
        if obs.timestamp_ms >= budget || self.step_idx >= 22 {
            if llr >= min_llr && p_fl <= p_fl_max {
                let cmd = self.direct_cmd_for_z(z_int);
                if cmd == self.cmd_pulse {
                    return AfCommand::Finish(AfStatus::Locked);
                }
                return AfCommand::MoveAndFinish {
                    via_pulse: None,
                    target_pulse: cmd,
                    max_pps: max_sps,
                    status: AfStatus::Locked,
                };
            }
            return AfCommand::Finish(AfStatus::SnapFallback);
        }

        if got_pd && sec_z.is_none() {
            let cmd = self.direct_cmd_for_z(z_int);
            if cmd == self.cmd_pulse || (z_int - z_lens).abs() <= 1.2 * self.r_crit_um {
                self.wait_cnt = self.wait_cnt.saturating_add(1);
                return AfCommand::Capture {
                    frames: if obs.ev <= -1.0 { 3 } else { 2 },
                };
            }
            return AfCommand::MoveTo {
                target_pulse: cmd,
                max_pps: max_sps,
                flyby: false,
            };
        }

        let probe = if let Some((cz, _)) = cdaf_sub {
            // Jump directly to the 2-point Gaussian DfD estimate (or offset by `0.75 * w_hi` if
            // already standing on it so the 2nd high-band point confirms and refines to `< 1 µm`).
            if (cz - z_lens).abs() >= 0.45 * w_hi {
                cz
            } else if z_lens + 0.75 * w_hi <= self.z_max_um {
                z_lens + 0.75 * w_hi
            } else {
                (z_lens - 0.75 * w_hi).max(self.z_min_um)
            }
        } else if sig_lo / sd_lo.max(1e-9) >= 6.0 {
            // Inside the wide `w_lo` capture basin on sample 1: take a single `0.85 * w_lo`
            // gradient step to solve `z*` analytically on the next frame!
            if z_lens + 0.85 * w_lo <= self.z_max_um {
                z_lens + 0.85 * w_lo
            } else {
                (z_lens - 0.85 * w_lo).max(self.z_min_um)
            }
        } else {
            self.choose_oracle_probe(z_lens, z_hat, sec_z, w_hi, w_lo)
        };
        let cmd = self.direct_cmd_for_z(probe);
        if cmd == self.cmd_pulse {
            return AfCommand::Capture { frames: 2 };
        }
        AfCommand::MoveTo {
            target_pulse: cmd,
            max_pps: max_sps,
            flyby: true,
        }
    }
}

#[inline]
fn lse(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// Quantitative 3-bucket decomposition of the residual Pareto hypervolume gap
/// `HV_kinematic - HV_classical` on a given split and realism tier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThreeBucketGap {
    /// Metric label (e.g. `hv_2d_p50`, `hv_3d_qle`, `hv_4d_full`, `hv_2d_fl_le_1pct`).
    pub metric: String,
    /// Stock reference hypervolume (`[0, 1]`).
    pub hv_stock: f64,
    /// Prior best S1-only deployable hypervolume (`[0, 1]`).
    pub hv_prior_s1: f64,
    /// Saturated zero-ML classical S1-only hypervolume (`[0, 1]`).
    pub hv_classical_s1: f64,
    /// Unclamped raw finite-sample blind single-stream Bayes oracle hypervolume (`[0, 1]`), or
    /// `None` for metrics (such as `pre_s1_*`) where no separate blind oracle is evaluated.
    pub hv_blind_bayes_raw: Option<f64>,
    /// Unclamped raw finite-sample noisy-observation Bayes oracle hypervolume (`[0, 1]`).
    pub hv_noisy_bayes_raw: f64,
    /// Blind single-stream Bayes oracle envelope hypervolume (`[0, 1]`, no `z*`, no mask/amp/tol).
    pub hv_blind_bayes_s1: f64,
    /// Full noisy-observation Bayes oracle envelope hypervolume (`[0, 1]`, no `z*`, generative likelihood).
    pub hv_noisy_bayes_s1: f64,
    /// Kinematic/actuator oracle hypervolume (`[0, 1]`, exact `z*(t)` + `B_true`, real motor physics).
    pub hv_kinematic_s1: f64,
    /// Classical improvement over prior S1-only frontier (`hv_classical_s1 - hv_prior_s1`).
    pub delta_vs_prior_hv: f64,
    /// Total residual gap to kinematic upper bound (`hv_kinematic_s1 - hv_classical_s1`).
    pub total_gap_to_kinematic_hv: f64,
    /// Bucket 1: irreducible physical/information gap (`hv_kinematic_s1 - hv_noisy_bayes_s1`:
    /// photon/read noise, Cramér-Rao/Barankin cliff, optical CoC, motor slew/settle, sensor cadence).
    pub bucket1_irreducible_physics_hv: f64,
    /// Bucket 2: perceptual/semantic & uncalibrated-plant observability gap
    /// (`hv_noisy_bayes_s1 - hv_blind_bayes_s1`: multi-layer foreground segmentation, monocular
    /// appearance/DfD peak amplitude, periodic/specular semantics, single-shot unit tolerances).
    pub bucket2_observability_ml_hv: f64,
    /// Bucket 3: residual classical filter/control suboptimality on identical observable stream
    /// (`hv_blind_bayes_s1 - hv_classical_s1`).
    pub bucket3_classical_suboptimality_hv: f64,
    /// Percentage of `Stock -> NoisyBayes` achievable gap captured by saturated zero-ML classical.
    pub pct_noisy_bayes_gap_closed: f64,
    /// Percentage of `Stock -> Kinematic` gap captured by saturated zero-ML classical.
    pub pct_kinematic_gap_closed: f64,
}

impl ThreeBucketGap {
    pub fn compute(
        metric: &str,
        hv_stock: f64,
        hv_prior_s1: f64,
        hv_classical_s1: f64,
        hv_blind_raw: Option<f64>,
        hv_noisy_raw: f64,
        hv_kin_raw: f64,
    ) -> Self {
        // Enforce monotone nested information envelopes against finite-sample discretization noise.
        let hv_kin = hv_kin_raw.max(hv_noisy_raw).max(hv_classical_s1);
        let hv_noisy = hv_noisy_raw.clamp(hv_classical_s1, hv_kin);
        let hv_blind = hv_blind_raw.map_or(hv_classical_s1, |b| b.clamp(hv_classical_s1, hv_noisy));
        let total = (hv_kin - hv_classical_s1).max(0.0);
        let b1 = (hv_kin - hv_noisy).max(0.0);
        let b2 = (hv_noisy - hv_blind).max(0.0);
        let b3 = (hv_blind - hv_classical_s1).max(0.0);
        // When `ceiling == stock == 0.0` (e.g. an unattained `FL <= 1%` slice), report `0.0%`
        // rather than a vacuous `100.0%`; only return `100.0%` for zero span when `ceiling > 0`.
        let pct = |num: f64, den: f64, ceiling: f64| -> f64 {
            if den > 1e-9 {
                (100.0 * num / den).clamp(-100.0, 100.0)
            } else if ceiling > 1e-9 && num >= -1e-9 {
                100.0
            } else {
                0.0
            }
        };
        Self {
            metric: metric.to_string(),
            hv_stock,
            hv_prior_s1,
            hv_classical_s1,
            hv_blind_bayes_raw: hv_blind_raw,
            hv_noisy_bayes_raw: hv_noisy_raw,
            hv_blind_bayes_s1: hv_blind,
            hv_noisy_bayes_s1: hv_noisy,
            hv_kinematic_s1: hv_kin,
            delta_vs_prior_hv: hv_classical_s1 - hv_prior_s1,
            total_gap_to_kinematic_hv: total,
            bucket1_irreducible_physics_hv: b1,
            bucket2_observability_ml_hv: b2,
            bucket3_classical_suboptimality_hv: b3,
            pct_noisy_bayes_gap_closed: pct(
                hv_classical_s1 - hv_stock,
                hv_noisy - hv_stock,
                hv_noisy,
            ),
            pct_kinematic_gap_closed: pct(hv_classical_s1 - hv_stock, hv_kin - hv_stock, hv_kin),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pareto::{run_gr4_pareto, ParetoBenchmark, ParetoConfig, ParetoError, ParetoSplit};
    use crate::profile_eval::{benchmark_camera_profile_pareto, ProfileEvalOptions};
    use gr_af_core::profiles::{ALL, REF_COMPACT_CDAF, RICOH_GR4};
    use gr_af_core::{BayesAfConfig, BayesAfController, CdafSample};

    #[test]
    fn kinematic_oracle_respects_actuator_physics_across_all_profiles() {
        for p in ALL {
            let max_s = p.actuator().pos_max_steps;
            let step_um = p.nominal_um_per_step();
            let start = max_s / 6;
            let tgt = (max_s * 2) / 3;
            let tgt_um = f64::from(tgt) * step_um;
            let base_in = KinematicOracleInput {
                profile: p,
                start_opt_steps: start,
                start_dir: MotorDir::Near,
                true_backlash_steps: p.actuator().nominal_backlash_steps_i32(),
                target_ext_um_at_s1: tgt_um,
                target_vel_um_per_ms: 0.0,
                shooting_aperture_f: p.lens.min_f_number,
                coc_crit_um: 11.4,
                coc_std_um: 19.0,
                coc_false_lock_um: 30.0,
                shutter_lag_ms: 0.0,
                ambient_temp_c: None,
                allow_pre_s1_motor: false,
                frame_plant_kinematics: false,
            };
            let warm = evaluate_kinematic_oracle(&base_in);
            let expect_mj = p
                .actuator()
                .drive_energy_mj(warm.steps_moved, p.actuator().max_velocity_sps.max(1));
            assert!(
                warm.latency_ms > p.actuator().settle_ms()
                    && warm.post_s1_mwh > 0.0
                    && (warm.post_s1_mwh * crate::pareto::MWH_TO_MJ - expect_mj).abs() < 1e-9,
                "{}: post_s1_mwh*3600={} != expect_mj={expect_mj} ({warm:?})",
                p.id,
                warm.post_s1_mwh * crate::pareto::MWH_TO_MJ
            );
            assert!(
                warm.residual_defocus_um.abs() <= 0.5 * step_um + 1e-6
                    && warm.hit_crit
                    && !warm.false_lock,
                "{}: 1-step integer quantization exceeded: {warm:?}",
                p.id
            );
            let pre = evaluate_kinematic_oracle(&KinematicOracleInput {
                allow_pre_s1_motor: true,
                ..base_in
            });
            assert!(pre.latency_ms <= warm.latency_ms && pre.pre_s1_duty_pct <= 2.5);
        }
        // Sub-zero ambient strictly slows Ricoh GR IV stepper kinematic bound.
        let base = KinematicOracleInput {
            profile: &RICOH_GR4,
            start_opt_steps: 100,
            start_dir: MotorDir::Near,
            true_backlash_steps: 8,
            target_ext_um_at_s1: 650.0 * RICOH_GR4.nominal_um_per_step(),
            target_vel_um_per_ms: 0.0,
            shooting_aperture_f: 2.8,
            coc_crit_um: 11.4,
            coc_std_um: 19.0,
            coc_false_lock_um: 30.0,
            shutter_lag_ms: 0.0,
            ambient_temp_c: Some(25.0),
            allow_pre_s1_motor: false,
            frame_plant_kinematics: true,
        };
        let warm = evaluate_kinematic_oracle(&base);
        let cold = evaluate_kinematic_oracle(&KinematicOracleInput {
            ambient_temp_c: Some(-10.0),
            ..base
        });
        assert!(cold.latency_ms > warm.latency_ms);
    }

    #[test]
    fn three_bucket_gap_closes_exact_sum_and_preserves_raw_oracles() {
        let g =
            ThreeBucketGap::compute("hv_3d_qle", 0.047, 0.469, 0.494, Some(0.502), 0.521, 0.885);
        let sum = g.bucket1_irreducible_physics_hv
            + g.bucket2_observability_ml_hv
            + g.bucket3_classical_suboptimality_hv;
        assert!((sum - g.total_gap_to_kinematic_hv).abs() < 1e-12);
        assert!(
            (g.total_gap_to_kinematic_hv - (g.hv_kinematic_s1 - g.hv_classical_s1)).abs() < 1e-12
        );
        assert_eq!(g.hv_blind_bayes_raw, Some(0.502));
        assert!((g.hv_noisy_bayes_raw - 0.521).abs() < 1e-12);
        assert!(g.delta_vs_prior_hv > 0.0);

        // Vacuous `0 == stock == classical == o_obs` (e.g. unattained `FL <= 1%`) must report
        // `0.0%` closed rather than `100.0%`, and `None` blind oracle stays `None` (P1-4, P2-5).
        let z = ThreeBucketGap::compute("hv_2d_p50_fl_le_1pct", 0.0, 0.0, 0.0, None, 0.0, 0.90);
        assert_eq!(z.hv_blind_bayes_raw, None);
        assert_eq!(z.pct_noisy_bayes_gap_closed, 0.0);
        assert_eq!(z.pct_kinematic_gap_closed, 0.0);
    }

    #[test]
    fn noisy_bayes_oracle_masks_non9_bg_zones_and_removes_dr_gain_and_offset() {
        // 5-zone `ForegroundBusyBg` layout (`0..3` fg at true dz=+100 um, `3..5` bg at +500 um)
        // with unit DR `gain = 1.04`, `offset = +20.0 um` (P1-3).
        let mut side = NoisyBayesSideInfo::blind_gaussian();
        side.subject_tile_mask = 0b0000_0111;
        side.true_phase_gain_scale = 1.04;
        side.true_cal_offset_um = 20.0;
        side.true_backlash_steps = Some(10);
        let mut o = NoisyBayesOracleController::new(&RICOH_GR4, 0.7, false, side);
        let ctx = ControllerContext::new(&RICOH_GR4);
        AfController::reset(&mut o, &ctx);
        let mk_z = |id: u8, true_dz: f64| PdafZoneSample {
            zone_id: id,
            in_pdaf_region: true,
            phase_defocus_um: true_dz * 1.04 + 20.0,
            confidence: 0.95,
            contrast_l: 25.0,
            contrast_r: 25.0,
            sigma_um: 4.0,
            pkr: 3.5,
            hv_ratio: 0.85,
            clipped_fraction: 0.0,
            roi_weight: 1.0,
        };
        let obs = AfObservation {
            timestamp_ms: 16.0,
            commanded_pulse: 200,
            motor_dir: MotorDir::Near,
            roi_norm: [0.5, 0.5],
            pdaf_zones: vec![
                mk_z(0, 100.0),
                mk_z(1, 100.0),
                mk_z(2, 100.0),
                mk_z(3, 500.0),
                mk_z(4, 500.0),
            ],
            cdaf: CdafSample {
                fv_hi: 0.03,
                fv_lo: 0.05,
                luma: 0.3,
                noise_floor_est: 1e-4,
                detail: None,
            },
            ev: 10.0,
            iso: 100,
            exposure_us: 4_000,
            frame_dt_ms: 16.67,
            coadded_frames: 1,
            gyro_rad_s: [0.0, 0.0],
            aperture_f: 2.8,
            subject_hint: None,
        };
        let _ = AfController::step(&mut o, &obs);
        let expected_z = o.cur_z() + 100.0;
        assert!(
            (o.sub_mean_um - expected_z).abs() < 1e-6,
            "sub_mean_um={} must ignore bg zones 3..5 and invert DR gain/bias (expected {expected_z})",
            o.sub_mean_um
        );
    }

    #[test]
    fn ablate_is_refused_on_sealed_holdout() {
        let cfg = ParetoConfig {
            split: ParetoSplit::Holdout,
            benchmark: ParetoBenchmark::Regimes,
            include_classical_ablation: true,
            ..ParetoConfig::default()
        };
        let err = run_gr4_pareto(&cfg).expect_err("holdout ablation must be rejected");
        assert!(matches!(err, ParetoError::HoldoutSweepForbidden(_)));
    }

    #[test]
    fn causal_isolation_and_per_frame_compute_budget() {
        let obs = AfObservation {
            timestamp_ms: 16.0,
            commanded_pulse: 300,
            motor_dir: MotorDir::Near,
            roi_norm: [0.5, 0.5],
            pdaf_zones: vec![PdafZoneSample {
                zone_id: 4,
                in_pdaf_region: true,
                phase_defocus_um: 112.0,
                confidence: 0.88,
                contrast_l: 14.0,
                contrast_r: 14.0,
                sigma_um: 7.0,
                pkr: 3.1,
                hv_ratio: 0.7,
                clipped_fraction: 0.0,
                roi_weight: 1.0,
            }],
            cdaf: CdafSample {
                fv_hi: 0.03,
                fv_lo: 0.05,
                luma: 0.3,
                noise_floor_est: 1e-4,
                detail: None,
            },
            ev: 8.0,
            iso: 200,
            exposure_us: 8_000,
            frame_dt_ms: 16.67,
            coadded_frames: 1,
            gyro_rad_s: [0.0, 0.0],
            aperture_f: 2.8,
            subject_hint: None,
        };
        let mut o1 = NoisyBayesOracleController::new(
            &RICOH_GR4,
            0.6,
            false,
            NoisyBayesSideInfo::blind_lorentzian(),
        );
        let mut o2 = NoisyBayesOracleController::new(
            &RICOH_GR4,
            0.6,
            false,
            NoisyBayesSideInfo::blind_lorentzian(),
        );
        let ctx = ControllerContext::new(&RICOH_GR4);
        AfController::reset(&mut o1, &ctx);
        AfController::reset(&mut o2, &ctx);
        assert_eq!(
            AfController::step(&mut o1, &obs),
            AfController::step(&mut o2, &obs)
        );

        // Strict causal isolation (Edge Case 1, P2-5):
        // (a) `BayesAfController` is bit-identical regardless of `subject_hint` & `subject_prior`;
        // (b) full `FrameAfController::step` with populated 64-px raw phase strips,
        //     9 PDAF zones, and accumulated multi-frame CDAF history stays strictly < 500 us/frame;
        // (c) adversarial mid-sequence depth-step + gyro whip-pan stays finite and violation-free.
        let fake_prior = gr_af_core::SubjectPrior {
            kind: gr_af_core::SubjectKind::Person,
            bbox_norm: [0.35, 0.35, 0.65, 0.65],
            anchor_norm: [0.5, 0.45],
            confidence: 0.92,
            roi_bbox_norm: [0.35, 0.35, 0.65, 0.65],
        };
        let mut b_clean = BayesAfController::new(&RICOH_GR4, BayesAfConfig::s1_only(0.6));
        let mut b_hint = BayesAfController::new(&RICOH_GR4, BayesAfConfig::s1_only(0.6));
        AfController::reset(&mut b_clean, &ctx);
        AfController::reset(&mut b_hint, &ctx);
        let mut obs_with_hint = obs.clone();
        obs_with_hint.subject_hint = Some(fake_prior);
        assert_eq!(
            AfController::step(&mut b_clean, &obs),
            AfController::step(&mut b_hint, &obs_with_hint),
            "BayesAfController must never read ML subject_hint"
        );

        // Multi-frame `AfController::step` timing with full CDAF history + adversarial depth-step
        // and gyro whip-pan (exercises `cdaf_len` up to 36 + 9 zones).
        let zones9: Vec<PdafZoneSample> = (0u8..9)
            .map(|zid| PdafZoneSample {
                zone_id: zid,
                in_pdaf_region: true,
                phase_defocus_um: 95.0 + f64::from(zid) * 1.5,
                confidence: 0.86,
                contrast_l: 14.0,
                contrast_r: 13.8,
                sigma_um: 8.5,
                pkr: 2.8,
                hv_ratio: 0.72,
                clipped_fraction: 0.0,
                roi_weight: 1.0,
            })
            .collect();
        let mut b = BayesAfController::new(&RICOH_GR4, BayesAfConfig::s1_only(0.6));
        AfController::reset(&mut b, &ctx);
        let mut af_frames = 0usize;
        let t0 = std::time::Instant::now();
        for ep in 0..20usize {
            AfController::reset(&mut b, &ctx);
            for k in 0..36usize {
                let mut o = obs.clone();
                o.timestamp_ms = (k as f64 + 1.0) * 16.67;
                o.commanded_pulse = 80 + ((k * 9 + ep * 3) as i32).min(380);
                o.pdaf_zones = if k % 3 == 0 {
                    zones9.clone()
                } else {
                    Vec::new()
                };
                // Inject adversarial whip-pan on frame 12 and abrupt depth-step on frame 18.
                if k == 12 {
                    o.gyro_rad_s = [1.8, -1.1];
                } else if k >= 18 {
                    for z in &mut o.pdaf_zones {
                        z.phase_defocus_um -= 180.0;
                    }
                }
                let dist = (f64::from(o.commanded_pulse) - 260.0) * 7.32;
                o.cdaf.fv_hi = 0.002 + 0.08 / (1.0 + (dist / 85.0).powi(2));
                o.cdaf.fv_lo = 0.003 + 0.11 / (1.0 + (dist / 240.0).powi(2));
                let cmd = AfController::step(&mut b, &o);
                if let AfCommand::MoveTo { target_pulse, .. }
                | AfCommand::MoveVia { target_pulse, .. }
                | AfCommand::MoveAndFinish { target_pulse, .. } = cmd
                {
                    assert!(
                        target_pulse >= RICOH_GR4.actuator().pos_min_steps
                            && target_pulse <= RICOH_GR4.actuator().pos_max_steps
                    );
                }
                af_frames += 1;
            }
        }
        let af_us_per_frame = t0.elapsed().as_secs_f64() * 1e6 / (af_frames as f64);

        // Full `FrameAfController::step` with 9x64 raw phase strips (`correlate_raw_phase_strips`),
        // 49-tap correlation curve, 9 PDAF zones, and 36-frame accumulated CDAF history +
        // bit-exact `subject_prior` invariance check.
        let mut raw = Box::new(gr_af_core::PhaseRawStrips::EMPTY);
        raw.strip_w = 96;
        raw.roi_w = 48;
        raw.half_lag_pad = 24;
        raw.max_lag = 24;
        raw.rpt_full = 1;
        raw.rpt_active = 1;
        raw.stack_n = 2;
        raw.stacked_slots = 2;
        raw.valid_ring_slots = 2;
        raw.in_box_mask = 0x01ff;
        for row in 0..9usize {
            let base = row * gr_af_core::PHASE_RAW_MAX_W;
            for x in 0..96usize {
                let s_l = (22_000.0 + 11_000.0 * ((x as f64) * 0.31 + row as f64).sin()) as u32;
                let s_r =
                    (22_000.0 + 11_000.0 * (((x as f64) - 3.2) * 0.31 + row as f64).sin()) as u32;
                raw.left_sum[base + x] = s_l * 2;
                raw.right_sum[base + x] = s_r * 2;
            }
        }
        let fctx = gr_af_core::FrameControllerContext::for_profile(&RICOH_GR4, 2.8, 30.0);
        let mk_fobs = |k: usize, with_prior: bool| -> gr_af_core::AfFrameObs {
            let pulse = 70 + (k as i32) * 7;
            let dist = (f64::from(pulse) - 220.0) * 7.32;
            gr_af_core::AfFrameObs {
                obs: AfObservation {
                    timestamp_ms: (k as f64 + 1.0) * 8.33,
                    commanded_pulse: pulse,
                    motor_dir: MotorDir::Near,
                    roi_norm: [0.5, 0.5],
                    pdaf_zones: zones9.clone(),
                    cdaf: CdafSample {
                        fv_hi: 0.002 + 0.09 / (1.0 + (dist / 85.0).powi(2)),
                        fv_lo: 0.003 + 0.12 / (1.0 + (dist / 240.0).powi(2)),
                        luma: 0.32,
                        noise_floor_est: 1e-4,
                        detail: None,
                    },
                    ev: 9.0,
                    iso: 200,
                    exposure_us: 4_000,
                    frame_dt_ms: 8.33,
                    coadded_frames: 1,
                    gyro_rad_s: if k == 10 { [1.5, 0.6] } else { [0.02, 0.01] },
                    aperture_f: 2.8,
                    subject_hint: if with_prior { Some(fake_prior) } else { None },
                },
                sensor_mode: gr_af_core::SensorReadoutMode::Sm9Lv60,
                svr: 0,
                pdaf_enabled: true,
                is_pre_s1_cached: false,
                frame_age_ms: 4.0,
                af_aperture_f: 2.8,
                shooting_aperture_f: 2.8,
                in_motion_blur_um: 0.0,
                lens_velocity_pps: 0.0,
                caf_gain_q13: [8_192; 4],
                corr_curve: None,
                zaf_profile: None,
                zaf_raw: Some(raw.clone()),
                subject_prior: if with_prior { Some(fake_prior) } else { None },
            }
        };
        let mut fc1 = BayesAfController::new(&RICOH_GR4, BayesAfConfig::s1_only(0.6));
        let mut fc2 = BayesAfController::new(&RICOH_GR4, BayesAfConfig::s1_only(0.6));
        gr_af_core::FrameAfController::reset(&mut fc1, &fctx);
        gr_af_core::FrameAfController::reset(&mut fc2, &fctx);
        assert!(!gr_af_core::FrameAfController::uses_core3_subject_prior(
            &fc1
        ));
        for k in 0..8 {
            assert_eq!(
                gr_af_core::FrameAfController::step(&mut fc1, &mk_fobs(k, false)),
                gr_af_core::FrameAfController::step(&mut fc2, &mk_fobs(k, true)),
                "FrameAfController must be bit-identical with/without ML subject_prior at frame {k}"
            );
        }
        let prebuilt: Vec<gr_af_core::AfFrameObs> = (0..36).map(|k| mk_fobs(k, false)).collect();
        let t1 = std::time::Instant::now();
        let mut frame_steps = 0usize;
        for _ in 0..10 {
            gr_af_core::FrameAfController::reset(&mut fc1, &fctx);
            for fo in &prebuilt {
                let _ = std::hint::black_box(gr_af_core::FrameAfController::step(&mut fc1, fo));
                frame_steps += 1;
            }
        }
        let frame_us_per_step = t1.elapsed().as_secs_f64() * 1e6 / (frame_steps as f64);
        let bound_us = if cfg!(debug_assertions) {
            15_000.0
        } else {
            500.0
        };
        assert!(
            af_us_per_frame < bound_us && frame_us_per_step < bound_us,
            "BayesAfController exceeded budget: AfController={af_us_per_frame:.2} us, FrameAfController(raw9x64+cdaf36)={frame_us_per_step:.2} us >= {bound_us:.1} us"
        );
    }

    #[test]
    fn multicam_pareto_cdaf_only_and_gr4_oracle_hierarchy_and_edge_cases() {
        for (p, dr) in [
            (&RICOH_GR4, false),
            (&RICOH_GR4, true),
            (&gr_af_core::profiles::FUJI_X100VI, true),
            (&REF_COMPACT_CDAF, false),
        ] {
            let r = benchmark_camera_profile_pareto(
                p,
                2,
                0x6931_0001,
                &ProfileEvalOptions {
                    domain_randomization: dr,
                    ..ProfileEvalOptions::default()
                },
            );
            assert_eq!(r.total_safety_violations, 0, "{}: safety violation", p.id);
            assert_eq!(r.total_kinematic_undercuts, 0, "{}: oracle undercut", p.id);
            assert!(
                r.kinematic_oracle.hv_3d_qle + 1e-9 >= r.saturated_classical.hv_3d_qle,
                "{}: O_kin={} < classical={}",
                p.id,
                r.kinematic_oracle.hv_3d_qle,
                r.saturated_classical.hv_3d_qle
            );
            assert!(
                r.saturated_classical.hv_3d_qle + 1e-9 >= r.hybrid_classical.hv_3d_qle
                    && r.bayes_classical.canonical.false_lock_pct.is_finite(),
                "{}: saturated classical regressed below hybrid",
                p.id
            );
            if p.id == "fuji_x100vi" && dr {
                assert!(
                    r.noisy_bayes_oracle.hv_3d_qle > r.bayes_classical.hv_3d_qle * 0.90,
                    "fuji_x100vi DR O_obs must receive per-trial DR side-info: o_obs={} vs bayes={}",
                    r.noisy_bayes_oracle.hv_3d_qle,
                    r.bayes_classical.hv_3d_qle
                );
            }
        }
    }

    #[test]
    fn ablation_isolation_full_undercut_audit_and_saturated_three_bucket_invariants() {
        let cfg = ParetoConfig {
            split: ParetoSplit::Train,
            benchmark: ParetoBenchmark::Regimes,
            regime_total_seeds: 10,
            custom_alpha_grid: Some(vec![0.0, 0.7]),
            include_classical_ablation: true,
            threads: 2,
            ..ParetoConfig::default()
        };
        let rep = run_gr4_pareto(&cfg).expect("train ablation run must succeed");
        let reg = rep.regimes_14.expect("regimes_14 populated");
        assert_eq!(reg.total_safety_violations, 0);
        assert_eq!(reg.total_kinematic_undercuts, 0);
        assert_eq!(reg.lever_ablation.len(), 14);
        assert_eq!(reg.negative_ablation.len(), 12);

        // P2-1: zero ablation or negative-probe rows may leak into `points` or `deployable_front_*`.
        for pt in &reg.points {
            assert!(
                !pt.family_id.starts_with("bayes_b") && !pt.family_id.starts_with("neg_n"),
                "ablation point leaked into primary points: {}",
                pt.family_id
            );
        }
        for fm in reg
            .deployable_front_3d_nominal
            .iter()
            .chain(reg.deployable_front_3d_randomized.iter())
        {
            assert!(
                !fm.family_id.starts_with("bayes_b") && !fm.family_id.starts_with("neg_n"),
                "ablation point leaked into deployable front: {}",
                fm.family_id
            );
        }

        // P1-5: every non-oracle point + zero-ML aux + all B0..B6 + all N1..N6 trials were audited.
        let primary_non_oracle = reg.points.iter().filter(|p| !p.is_oracle).count();
        assert!(
            reg.total_non_oracle_trials_audited
                > (primary_non_oracle + 14 * 2) * reg.trials_per_point,
            "audited={} must cover all alpha points + ablation rungs",
            reg.total_non_oracle_trials_audited
        );

        // P1-4: saturated-classical anchoring & exact A+B+C == O_kin - eff(Sat) telescoping.
        for row in &reg.regime_gap_matrix {
            assert!(
                row.sat_s1_hit_pct + 1e-9 >= row.prior_f7_hit_pct.max(row.bayes_s1_hit_pct),
                "{}: sat_s1_hit_pct < max(f7, bayes)",
                row.slice_id
            );
            let eff_sat = row.sat_s1_hit_pct.min(row.o_kin_hit_pct);
            let sum_hit = row.bucket_a_hit_pp + row.bucket_b_hit_pp + row.bucket_c_hit_pp;
            assert!(
                (sum_hit - (row.o_kin_hit_pct - eff_sat)).abs() < 1e-9,
                "{}: A+B+C={sum_hit} != kin-sat={}",
                row.slice_id,
                row.o_kin_hit_pct - eff_sat
            );
            let sum_hv3 = row.bucket_a_hv3 + row.bucket_b_hv3 + row.bucket_c_hv3;
            assert!(
                (sum_hv3 - (row.o_kin_hv3 - row.sat_s1_hv3)).abs() < 1e-9,
                "{}: hv3 A+B+C={sum_hv3} != kin-sat={}",
                row.slice_id,
                row.o_kin_hv3 - row.sat_s1_hv3
            );
        }

        // P2-5: pre_s1_* gaps carry `hv_blind_bayes_raw == None`; S1 gaps carry `Some(_)`.
        for gd in &reg.gap_decomposition {
            for g in &gd.gaps {
                if g.metric.starts_with("pre_s1_") {
                    assert_eq!(g.hv_blind_bayes_raw, None, "{}", g.metric);
                } else {
                    assert!(g.hv_blind_bayes_raw.is_some(), "{}", g.metric);
                }
            }
        }
    }
}
