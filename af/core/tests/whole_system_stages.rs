//! Behavioral, multi-camera, CDAF/hybrid, safety/energy, fuzz, and default-off byte-identity
//! verification for whole-system autofocus Stages 1, 3, and 4 (`gr_af_core::whole_system`).

#![forbid(unsafe_code)]

use gr_af_core::profiles::{
    self, FUJI_X100VI, FUJI_XT30III, FUJI_XT30III_XC15_45, REF_COMPACT_CDAF, REF_FF_DUALPIXEL,
    RICOH_GR3, RICOH_GR3X, RICOH_GR4,
};
use gr_af_core::{
    estimate_two_frame_masked_dfd, fuse_cross_zone_anchors, reduce_masked_contrast,
    reduce_masked_phase, resolve_multi_peak_phase, AfCommand, AfController, AfObservation,
    AfStatus, AfcFrameInput, AfcOpticalObs, AfcState, AfqwSceneSignature, BayesAfConfig,
    BayesAfController, CameraProfile, CdafSample, ContinuousAfConfig, ContinuousAfServo,
    ContrastCellObs, ControllerContext, CooperativeFusionInput, CooperativeOpticalFuser,
    CrossZonePhaseAnchor, FocusLimiter, FrameAfController, FrameControllerContext,
    FullPressSnapConfig, FullPressSnapInput, FullPressSnapResolver, FusionSource, IdlePowerMode,
    MaskSupportStatus, MaskWeights, MotorDir, MultiPeakContext, MultiPeakPhaseObs, OperatingMode,
    PdafZoneSample, PhaseCellObs, PhasePeakCandidate, PreS1ParkMode, PreS1SceneQuality,
    PreTriggerMotorCmd, ReframeMemory, SizeDistanceBackup, SnapDecisionKind, SnapFallbackReason,
    Stage3FusionConfig, TrackStatus, TrackedSnapEstimate, WakeRestConfig, WakeRestDecision,
    WakeRestGate, WakeRestObs, WakeRestTarget, MASK_GRID_MAX_CELLS, PRE_TRIGGER_DUTY_WINDOW_MS,
    PRE_TRIGGER_MAX_DUTY,
};

/// Deterministic SplitMix64 PRNG for reproducible shot noise & 1,500-sequence fuzzing.
struct Rng64(u64);

impl Rng64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Zero-mean unit-variance approximate Gaussian (Irwin-Hall 12-uniform sum).
    fn normal(&mut self) -> f64 {
        let mut s = -6.0;
        for _ in 0..12 {
            s += self.unit();
        }
        s
    }

    /// Heavy-tailed Student-t-like noise (Gaussian with occasional 3.2-sigma tail draws).
    fn shot_noise(&mut self, sigma: f64) -> f64 {
        let g = self.normal();
        let scale = if (self.next_u64() & 31) == 0 {
            1.65
        } else {
            1.0
        };
        (g * scale).clamp(-3.6, 3.6) * sigma
    }

    fn fuzzed_f64(&mut self) -> f64 {
        match self.next_u64() % 20 {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            3 => 0.0,
            4 => -0.0,
            5 => f64::MIN_POSITIVE,
            6 => 1e150,
            7 => -1e150,
            8..=13 => (self.unit() - 0.5) * 8_000.0,
            _ => (self.unit() - 0.2) * 600.0,
        }
    }
}

/// Exact Krasnosel'skii-Pokrovskii physical actuator plant used as causal test oracle.
#[derive(Clone, Copy)]
struct KpPlant {
    cmd_pulse: i32,
    opt_pulse: i32,
    dir: MotorDir,
    inf_pulse: i32,
    play_steps: i32,
    um_per_step: f64,
    pos_min: i32,
    pos_max: i32,
    max_sps: u16,
    reversals: u32,
    last_opt_sign: i8,
}

impl KpPlant {
    fn new(profile: &CameraProfile, start_z_um: f64, dir: MotorDir) -> Self {
        Self::with_lash_scale(profile, start_z_um, dir, 1.0, None)
    }

    fn with_lash_scale(
        profile: &CameraProfile,
        start_z_um: f64,
        dir: MotorDir,
        lash_scale: f64,
        temp_c: Option<f64>,
    ) -> Self {
        let act = profile.actuator();
        let ups = profile.lens.image_plane_um_per_step;
        let play = if act.requires_anti_backlash() {
            ((act.backlash_steps * lash_scale).round() as i32).max(0)
        } else {
            (act.backlash_steps.round() as i32).clamp(0, 1)
        };
        let min_opt = (act.pos_min_steps + play).min(act.infinity_pos_steps);
        let opt = (act.infinity_pos_steps + (start_z_um / ups).round() as i32)
            .clamp(min_opt, act.pos_max_steps);
        let cmd = match dir {
            MotorDir::Near => opt,
            MotorDir::Far => (opt - play).max(act.pos_min_steps),
        };
        Self {
            cmd_pulse: cmd,
            opt_pulse: opt,
            dir,
            inf_pulse: act.infinity_pos_steps,
            play_steps: play,
            um_per_step: ups,
            pos_min: act.pos_min_steps,
            pos_max: act.pos_max_steps,
            max_sps: act.max_velocity_at_temp_sps(temp_c),
            reversals: 0,
            last_opt_sign: 0,
        }
    }

    fn opt_z_um(&self) -> f64 {
        f64::from(self.opt_pulse - self.inf_pulse) * self.um_per_step
    }

    fn assert_and_step_leg(&mut self, target: i32, max_pps: u16) {
        assert!(
            (self.pos_min..=self.pos_max).contains(&target),
            "travel violation: {target} not in [{}, {}]",
            self.pos_min,
            self.pos_max
        );
        assert!(
            (1..=self.max_sps).contains(&max_pps),
            "slew violation: {max_pps} not in [1, {}]",
            self.max_sps
        );
        let prev_opt = self.opt_pulse;
        if target > self.cmd_pulse {
            self.dir = MotorDir::Near;
            self.cmd_pulse = target;
            self.opt_pulse = self.opt_pulse.max(target);
        } else if target < self.cmd_pulse {
            self.dir = MotorDir::Far;
            self.cmd_pulse = target;
            self.opt_pulse = self.opt_pulse.min(target + self.play_steps);
        }
        let sgn = if self.opt_pulse > prev_opt {
            1
        } else if self.opt_pulse < prev_opt {
            -1
        } else {
            0
        };
        if sgn != 0 && self.last_opt_sign != 0 && sgn != self.last_opt_sign {
            self.reversals += 1;
        }
        if sgn != 0 {
            self.last_opt_sign = sgn;
        }
    }

    fn apply_pre_trigger(&mut self, cmd: PreTriggerMotorCmd) {
        if let Some(via) = cmd.via_pulse {
            self.assert_and_step_leg(via, cmd.max_pps);
        }
        self.assert_and_step_leg(cmd.target_pulse, cmd.max_pps);
    }

    fn apply_af_cmd(&mut self, cmd: AfCommand) {
        match cmd {
            AfCommand::MoveTo {
                target_pulse,
                max_pps,
                ..
            } => self.assert_and_step_leg(target_pulse, max_pps),
            AfCommand::MoveVia {
                via_pulse,
                target_pulse,
                max_pps,
            } => {
                self.assert_and_step_leg(via_pulse, max_pps);
                self.assert_and_step_leg(target_pulse, max_pps);
            }
            AfCommand::MoveAndFinish {
                via_pulse,
                target_pulse,
                max_pps,
                ..
            } => {
                if let Some(v) = via_pulse {
                    self.assert_and_step_leg(v, max_pps);
                }
                self.assert_and_step_leg(target_pulse, max_pps);
            }
            AfCommand::Capture { .. } | AfCommand::Finish(_) => {}
        }
    }
}

fn minimal_obs(plant: &KpPlant, t_ms: f64, f_number: f64, ev: f64) -> AfObservation {
    AfObservation {
        timestamp_ms: t_ms,
        commanded_pulse: plant.cmd_pulse,
        motor_dir: plant.dir,
        roi_norm: [0.5, 0.5],
        pdaf_zones: Vec::new(),
        cdaf: CdafSample {
            fv_hi: 0.02,
            fv_lo: 0.04,
            luma: 0.35,
            noise_floor_est: 5e-4,
            detail: None,
        },
        ev,
        iso: 200,
        exposure_us: 8_000,
        frame_dt_ms: 16.67,
        coadded_frames: 1,
        gyro_rad_s: [0.0, 0.0],
        aperture_f: f_number,
        subject_hint: None,
    }
}

fn dual_band_fv(lens_z: f64, true_z: f64, peak_hi: f64, f_number: f64) -> (f64, f64) {
    let scale = (f_number / 2.8).clamp(0.45, 6.0);
    let s_hi = 38.0 * scale;
    let s_lo = 140.0 * scale;
    let dz = lens_z - true_z;
    let hi = peak_hi * (-0.5 * (dz / s_hi).powi(2)).exp();
    let lo = (1.15 * peak_hi) * (-0.5 * (dz / s_lo).powi(2)).exp();
    (hi, lo)
}

// =============================================================================
// (i) Stage 1: WakeRestGate — 3 battery modes, exact SI-mJ & <= 2.5% duty cap
// =============================================================================

#[test]
fn stage1_zero_idle_return_home_across_all_8_profiles_and_apertures() {
    let dt = 20.0;
    for profile in profiles::ALL {
        let min_f = profile.lens.min_f_number;
        let max_f = profile.lens.max_f_number;
        let mid_f = (min_f * max_f).sqrt();
        for &ap in &[min_f, mid_f, max_f] {
            let stroke = profile.lens.normal_stroke_um();
            let prior = PreS1ParkMode::ExpectedTravel
                .prior_for_lens(&profile.lens, ap, stroke)
                .expect("valid optics prior");

            // 1. Non-macro idle & street shot release -> strictly 0 moves, 0.0 mJ motor + CPU.
            let mut gate = WakeRestGate::new(
                profile,
                WakeRestConfig::for_mode(IdlePowerMode::ZeroIdleReturnHome),
            );
            let plant = KpPlant::new(profile, prior.z_park_um * 1.05, MotorDir::Near);
            assert!(
                !gate.notify_shot_release(prior.z_park_um, ap),
                "{} f/{ap:.1}: street lock near home must not arm return",
                profile.id
            );
            assert!(
                !gate.notify_shot_release(0.0, ap),
                "{} f/{ap:.1}: infinity lock must not arm return",
                profile.id
            );
            for i in 0..300 {
                let mut obs = WakeRestObs::idle(
                    i as f64 * dt,
                    dt,
                    plant.cmd_pulse,
                    plant.dir,
                    ap,
                    [0.0, 0.0],
                );
                obs.active_cpu_us = 1_500.0; // must NOT be billed while asleep!
                let out = gate.step(&obs);
                assert!(out.motor_cmd.is_none());
                assert!(!out.wake_tracker);
                assert_eq!(out.decision, WakeRestDecision::Asleep);
            }
            assert_eq!(gate.ledger().total_moves, 0);
            assert_eq!(gate.ledger().total_energy_mj(), 0.0);
            assert_eq!(gate.ledger().average_power_mw(), 0.0);

            // 2. Macro release cancelled by (a) gyro pan (on IMU cameras), (b) walk, (c) new S1,
            //    and (d) scene jump -> 0 moves, 0.0 mJ.
            let macro_z = 0.92 * stroke;
            for cancel_kind in 0..4 {
                if cancel_kind == 0 && !profile.imu().present {
                    continue;
                }
                let mut g = WakeRestGate::new(
                    profile,
                    WakeRestConfig::for_mode(IdlePowerMode::ZeroIdleReturnHome),
                );
                let p = KpPlant::new(profile, macro_z, MotorDir::Near);
                if !g.notify_shot_release(macro_z, ap) {
                    // Only possible at extreme f/22 on ultra-short stroke when DoF spans stroke.
                    continue;
                }
                for i in 0..250 {
                    let t = i as f64 * dt;
                    let mut obs = WakeRestObs::idle(t, dt, p.cmd_pulse, p.dir, ap, [0.0, 0.0]);
                    if i == 50 {
                        // At 1,000 ms (< 2,000 ms dwell), inject cancellation event.
                        match cancel_kind {
                            0 => obs.gyro_rad_s = [0.45, 0.15],
                            1 => obs.walking_detected = true,
                            2 => obs.s1_pressed = true,
                            _ => {
                                obs.scene_sig =
                                    AfqwSceneSignature::from_summary(0.85, 0.2, 13.0, [0.85; 16]);
                            }
                        }
                    } else if cancel_kind == 3 && i < 50 {
                        obs.scene_sig =
                            AfqwSceneSignature::from_summary(0.20, 0.02, 7.0, [0.20; 16]);
                    }
                    let out = g.step(&obs);
                    assert!(
                        out.motor_cmd.is_none(),
                        "{} cancel {cancel_kind}: must emit 0 moves",
                        profile.id
                    );
                }
                assert_eq!(g.ledger().total_moves, 0);
                assert_eq!(g.ledger().total_energy_mj(), 0.0);
                if cancel_kind == 2 {
                    assert_eq!(g.ledger().cancelled_by_s1, 1);
                } else {
                    assert_eq!(g.ledger().cancelled_by_motion, 1);
                }
            }

            // 3. Macro lock + full 2,000 ms quiet release dwell -> EXACTLY 1 return move toward
            //    optics home, then 0.0 mW across 15 s of continued idle (also testing cold derate
            //    and `BayesAfController::step_wake_rest` synchronization).
            let mut cfg = WakeRestConfig::for_mode(IdlePowerMode::ZeroIdleReturnHome);
            if ap == max_f {
                cfg.ambient_temp_c = Some(-10.0);
            }
            let mut gate = WakeRestGate::new(profile, cfg);
            let mut bcfg = BayesAfConfig::s1_only(0.55);
            bcfg.ambient_temp_c = cfg.ambient_temp_c;
            let mut ctrl = BayesAfController::new(profile, bcfg);
            FrameAfController::reset(
                &mut ctrl,
                &FrameControllerContext::for_profile(profile, ap, profile.body.shutter_lag_ms()),
            );
            let mut plant =
                KpPlant::with_lash_scale(profile, macro_z, MotorDir::Near, 1.0, cfg.ambient_temp_c);
            let start_z = plant.opt_z_um();
            if !gate.notify_shot_release_at_pulse(plant.cmd_pulse, plant.dir, ap) {
                continue;
            }
            assert!(gate.is_return_home_pending());

            let mut move_tick = None;
            for i in 0..850 {
                let t = i as f64 * dt;
                let obs = WakeRestObs::idle(t, dt, plant.cmd_pulse, plant.dir, ap, [0.0, 0.0]);
                let out = ctrl.step_wake_rest(&mut gate, &obs);
                assert!(out.rolling_duty_fraction <= PRE_TRIGGER_MAX_DUTY + 1e-9);
                if let Some(cmd) = out.motor_cmd {
                    assert!(
                        move_tick.is_none(),
                        "{} f/{ap:.1}: second return move forbidden!",
                        profile.id
                    );
                    move_tick = Some(t);
                    assert_eq!(out.decision, WakeRestDecision::ReturnHomeMoved);
                    assert!(out.step_motor_energy_mj > 0.0);
                    plant.apply_pre_trigger(cmd);
                }
            }
            let mt = move_tick.unwrap_or_else(|| {
                panic!(
                    "{} f/{ap:.1}: expected 1 post-macro return move",
                    profile.id
                )
            });
            assert!(
                (1_980.0..=2_020.0).contains(&mt),
                "{}: return fired at {mt} ms, expected ~2,000 ms",
                profile.id
            );
            assert_eq!(gate.ledger().total_moves, 1);
            assert_eq!(gate.ledger().return_home_moves, 1);
            assert_eq!(gate.ledger().cpu_energy_mj, 0.0);
            assert!(gate.ledger().motor_drive_energy_mj > 0.0);
            assert!(gate.ledger().peak_rolling_duty <= PRE_TRIGGER_MAX_DUTY);
            let end_err = (plant.opt_z_um() - prior.z_park_um).abs();
            let start_err = (start_z - prior.z_park_um).abs();
            assert!(
                end_err < 0.45 * start_err,
                "{}: post-macro return must approach home (start_err={start_err:.1}, end_err={end_err:.1})",
                profile.id
            );
            let e_after = gate.ledger().total_energy_mj();
            // Extra 5 s idle adds strictly 0.0 mJ.
            for i in 850..1_100 {
                let obs =
                    WakeRestObs::idle(i as f64 * dt, dt, plant.cmd_pulse, plant.dir, ap, [0.0; 2]);
                let out = gate.step(&obs);
                assert!(out.motor_cmd.is_none());
            }
            assert_eq!(gate.ledger().total_energy_mj(), e_after);
        }
    }
}

#[test]
fn stage1_raise_to_shoot_single_shot_vs_walk_pan_and_imu_absent() {
    let dt = 20.0;
    for profile in profiles::ALL {
        let ap = profile.lens.min_f_number;
        let stroke = profile.lens.normal_stroke_um();

        // (a) Walking (oscillating gait), horizontal pan, and whip-pan -> strictly 0 moves, 0 mJ.
        let mut walk_gate = WakeRestGate::new(
            profile,
            WakeRestConfig::for_mode(IdlePowerMode::RaiseToShoot),
        );
        let plant = KpPlant::new(profile, 0.85 * stroke, MotorDir::Near);
        for i in 0..500 {
            let t = i as f64 * dt;
            let (gyro, tilt, walking) = if i < 200 {
                // 1.8 Hz walking arm swing without leveling.
                let phase = (t * 0.001 * 1.8 * core::f64::consts::TAU).sin();
                ([0.25 * phase, 0.95 * phase], Some(0.95), false)
            } else if i < 320 {
                // Pure horizontal yaw pan while level.
                ([1.15, 0.08], Some(0.05), false)
            } else if i < 400 {
                // Fast whip-pan followed by quiet.
                let om = if i < 340 { 4.2 } else { 0.02 };
                ([om, om], Some(0.05), false)
            } else {
                // Explicit gait-detector walk flag.
                ([0.0, 0.85], Some(0.05), true)
            };
            let mut obs = WakeRestObs::idle(t, dt, plant.cmd_pulse, plant.dir, ap, gyro);
            obs.pitch_from_horizon_rad = tilt;
            obs.walking_detected = walking;
            obs.active_cpu_us = 1_200.0;
            let out = walk_gate.step(&obs);
            assert!(
                out.motor_cmd.is_none(),
                "{} tick {i}: walk/pan must emit 0 moves (got {:?})",
                profile.id,
                out.decision
            );
            assert!(!out.wake_tracker);
        }
        assert_eq!(walk_gate.ledger().total_moves, 0);
        assert_eq!(walk_gate.ledger().total_energy_mj(), 0.0);

        // (b) Camera without IMU fails closed with 0 moves and 0.0 mJ.
        let no_imu = profile.without_imu();
        let mut g_no_imu = WakeRestGate::new(
            &no_imu,
            WakeRestConfig::for_mode(IdlePowerMode::RaiseToShoot),
        );
        for i in 0..120 {
            let gyro = if (10..28).contains(&i) {
                [0.0, 1.1]
            } else {
                [0.0, 0.02]
            };
            let obs = WakeRestObs::idle(i as f64 * dt, dt, plant.cmd_pulse, plant.dir, ap, gyro);
            assert!(g_no_imu.step(&obs).motor_cmd.is_none());
        }
        assert_eq!(g_no_imu.ledger().total_energy_mj(), 0.0);

        if !profile.imu().present {
            continue;
        }

        // (c) Coherent gyro lift-and-level + quiet settle -> fires EXACTLY 1 move inside <= 1,500 ms
        //     window, then sleeps strictly at 0.0 mW across 10 s of steady hold, and re-arms once
        //     after lowering + second raise.
        let mut gate = WakeRestGate::new(
            profile,
            WakeRestConfig::for_mode(IdlePowerMode::RaiseToShoot),
        );
        let mut plant = KpPlant::new(profile, 0.88 * stroke, MotorDir::Near);
        let mut move_times = Vec::new();
        for i in 0..600 {
            let t = i as f64 * dt;
            // Lift: 200..560 ms (360 ms @ 1.1 rad/s pitch ≈ 0.40 rad), then level steady hold.
            let (gyro, tilt) = if i < 10 {
                ([0.0, 0.0], Some(1.0))
            } else if i < 28 {
                ([0.05, 1.10], Some(0.35))
            } else {
                ([0.01, 0.02], Some(0.04))
            };
            let mut obs = WakeRestObs::idle(t, dt, plant.cmd_pulse, plant.dir, ap, gyro);
            obs.pitch_from_horizon_rad = tilt;
            obs.active_cpu_us = 900.0;
            let out = gate.step(&obs);
            assert!(out.rolling_duty_fraction <= PRE_TRIGGER_MAX_DUTY);
            if let Some(cmd) = out.motor_cmd {
                assert_eq!(out.decision, WakeRestDecision::RaisePreFocusMoved);
                move_times.push(t);
                plant.apply_pre_trigger(cmd);
            }
        }
        assert_eq!(
            move_times.len(),
            1,
            "{}: RaiseToShoot must execute exactly 1 move, got {move_times:?}",
            profile.id
        );
        // Settle finished near 560 + 150 = 710 ms; move must land well inside 710 + 1,500 = 2,210 ms.
        assert!((680.0..=2_200.0).contains(&move_times[0]));
        assert_eq!(gate.ledger().raise_moves, 1);
        assert!(gate.ledger().motor_drive_energy_mj > 0.0);
        assert!(gate.ledger().cpu_energy_mj > 0.0);
        // After the single move, zero additional energy is spent during remaining ~10 s hold.
        let e_snap = gate.ledger().total_energy_mj();
        for i in 600..750 {
            let mut obs = WakeRestObs::idle(
                i as f64 * dt,
                dt,
                plant.cmd_pulse,
                plant.dir,
                ap,
                [0.01, 0.01],
            );
            obs.pitch_from_horizon_rad = Some(0.04);
            obs.active_cpu_us = 900.0;
            assert!(gate.step(&obs).motor_cmd.is_none());
        }
        assert_eq!(gate.ledger().total_energy_mj(), e_snap);

        // (d) Bounded 1,500 ms window expiry when no home prior & no target arrives.
        let mut cfg_no_home = WakeRestConfig::for_mode(IdlePowerMode::RaiseToShoot);
        cfg_no_home.home_mode = PreS1ParkMode::Off;
        let mut g_exp = WakeRestGate::new(profile, cfg_no_home);
        let mut open_ms = 0.0;
        let mut saw_expired = false;
        for i in 0..250 {
            let t = i as f64 * dt;
            let (gyro, tilt) = if (5..22).contains(&i) {
                ([0.0, 1.1], Some(0.3))
            } else if i >= 22 {
                ([0.01, 0.01], Some(0.02))
            } else {
                ([0.0, 0.0], Some(1.0))
            };
            let mut obs = WakeRestObs::idle(t, dt, plant.cmd_pulse, plant.dir, ap, gyro);
            obs.pitch_from_horizon_rad = tilt;
            let out = g_exp.step(&obs);
            if out.wake_tracker {
                open_ms += dt;
            }
            if out.decision == WakeRestDecision::RaiseWindowExpired {
                saw_expired = true;
            }
        }
        assert!(saw_expired, "{}: raise window must expire", profile.id);
        assert!(
            (1_480.0..=1_540.0).contains(&open_ms),
            "{}: active raise window {open_ms} ms must match ~1,500 ms",
            profile.id
        );
    }
}

#[test]
fn stage1_continuous_track_duty_cap_deadband_pan_sleep_and_si_mj_accounting() {
    let dt = 20.0;
    for profile in profiles::ALL {
        let ap = profile.lens.min_f_number;
        let stroke = profile.lens.normal_stroke_um();
        let mut gate = WakeRestGate::new(
            profile,
            WakeRestConfig::for_mode(IdlePowerMode::ContinuousTrack),
        );
        let mut plant = KpPlant::new(profile, 0.1 * stroke, MotorDir::Near);
        let mut move_events: Vec<(f64, f64)> = Vec::new();
        let mut sum_motor_mj = 0.0;
        let mut sum_cpu_mj = 0.0;

        // 30 s continuous session: alternating aggressive targets (stressing <= 2.5% duty cap),
        // sub-deadband micro-jitters, and a gyro/scene pan burst.
        for i in 0..1_500 {
            let t = i as f64 * dt;
            let in_pan = (500..600).contains(&i);
            let in_sub_db = (650..750).contains(&i);
            let mut obs = WakeRestObs::idle(
                t,
                dt,
                plant.cmd_pulse,
                plant.dir,
                ap,
                if in_pan { [0.85, 0.30] } else { [0.01, 0.01] },
            );
            obs.s1_pressed = i < 1_000;
            obs.continuous_enabled = (1_000..1_400).contains(&i); // inactive 1400..1500 -> 0 mW sleep
            obs.active_cpu_us = 600.0;
            if in_pan && !profile.imu().present {
                // Trigger scene-signature pan sleep on IMU-less cameras.
                let v = if i % 2 == 0 { 0.15 } else { 0.80 };
                obs.scene_sig = AfqwSceneSignature::from_summary(
                    v,
                    0.1,
                    if i % 2 == 0 { 5.0 } else { 11.0 },
                    [v as f32; 16],
                );
            }
            if in_sub_db {
                obs.target = Some(WakeRestTarget::optical(plant.opt_z_um() + 2.0, 12.0, 0.95));
            } else {
                let want_z = if (i / 14) % 2 == 0 {
                    0.82 * stroke
                } else {
                    0.10 * stroke
                };
                obs.target = Some(WakeRestTarget::optical(want_z, 14.0, 0.95));
            }
            // LowPower blocks pre-S1 toggle (ticks 1350..1400).
            if (1_350..1_400).contains(&i) {
                obs.operating_mode = Some(OperatingMode::LowPower);
            }

            let out = gate.step(&obs);
            sum_motor_mj += out.step_motor_energy_mj;
            sum_cpu_mj += out.step_cpu_energy_mj;
            assert!(
                out.rolling_duty_fraction <= PRE_TRIGGER_MAX_DUTY + 1e-12,
                "{} t={t}: rolling duty {:.5} > 0.025",
                profile.id,
                out.rolling_duty_fraction
            );
            if in_pan && (profile.imu().present || i > 500) {
                assert_eq!(out.decision, WakeRestDecision::PanSleep);
                assert!(!out.wake_tracker);
                assert!(out.flushed_belief);
                assert_eq!(out.step_motor_energy_mj, 0.0);
                assert_eq!(out.step_cpu_energy_mj, 0.0);
            }
            if i >= 1_350 {
                assert_eq!(out.decision, WakeRestDecision::Asleep);
                assert_eq!(out.step_cpu_energy_mj, 0.0);
            }
            if let Some(cmd) = out.motor_cmd {
                plant.apply_pre_trigger(cmd);
                move_events.push((t, out.step_motor_active_ms));
                // Independent trailing 10,000 ms sliding-window duty oracle:
                let win_ms: f64 = move_events
                    .iter()
                    .filter(|&&(et, _)| t - et <= PRE_TRIGGER_DUTY_WINDOW_MS)
                    .map(|&(_, ms)| ms)
                    .sum();
                assert!(
                    win_ms <= PRE_TRIGGER_MAX_DUTY * PRE_TRIGGER_DUTY_WINDOW_MS + 1e-6,
                    "{} t={t}: trailing 10s active_ms {win_ms:.3} exceeds 250 ms",
                    profile.id
                );
            }
        }

        let led = gate.ledger();
        assert!(
            led.continuous_moves >= 2,
            "{}: expected continuous moves",
            profile.id
        );
        assert!(
            led.deadband_skips > 0,
            "{}: expected deadband skips",
            profile.id
        );
        assert!(
            led.duty_skips > 0,
            "{}: expected duty-cap enforcement",
            profile.id
        );
        assert!(led.pan_sleeps > 0 || led.scene_jump_flushes > 0);
        assert!(led.peak_rolling_duty <= PRE_TRIGGER_MAX_DUTY);
        assert!((led.motor_drive_energy_mj - sum_motor_mj).abs() < 1e-6);
        assert!((led.cpu_energy_mj - sum_cpu_mj).abs() < 1e-6);
        assert!((led.total_energy_mwh() * 3_600.0 - led.total_energy_mj()).abs() < 1e-6);
        // Verify exact SI-mJ conversion: `drive_power_mw * motor_active_ms * 1e-3`.
        let expected_drive_mj = profile.actuator().drive_power_mw * (led.motor_active_ms * 1e-3);
        assert!(
            (led.motor_drive_energy_mj - expected_drive_mj).abs() < 1e-4,
            "{}: SI-mJ mismatch ({} vs {expected_drive_mj})",
            profile.id,
            led.motor_drive_energy_mj
        );
    }
}

// =============================================================================
// (ii) Stage 3(a): Mask-filtered phase & contrast at 16x16 fine and 4x4 coarse
// =============================================================================

#[test]
fn stage3_masked_phase_and_contrast_reject_70pct_bg_and_fence_at_16x16_and_4x4() {
    let cfg = Stage3FusionConfig::balanced();
    let z_lens = 140.0;
    let z_bg = 30.0; // distant bright wall (70% of ROI, 10x contrast)
    let z_subj = 240.0; // subject eye/face (22% of ROI, normal contrast)
    let z_fence = 560.0; // periodic chain-link fence bars / glasses rim (8% of ROI, 12x contrast)

    // --- 16x16 fine ROI pixel mask ---
    // Subject occupies rows 5..13, cols 5..12 (56/256 = 21.9%); remaining 200/256 = 78.1% is bg.
    // Periodic vertical fence bars cross cols 7 and 10 (16 cells) with `obstacle_ignore = 250`.
    // Also inject 2 residual un-ignored outlier bleed cells inside the subject (`subject=160, o=0`)
    // reading `z_bg` / `z_fence` to verify confidence-weighted outlier trimming!
    let mut sw16 = [0u8; MASK_GRID_MAX_CELLS];
    let mut oi16 = [0u8; MASK_GRID_MAX_CELLS];
    let mut phase16 = [PhaseCellObs::INVALID; MASK_GRID_MAX_CELLS];
    let mut rng = Rng64::new(0xAF_5E_30_16);
    let mut unmasked_sum = 0.0;
    let mut unmasked_w = 0.0;

    for r in 0..16 {
        for c in 0..16 {
            let idx = r * 16 + c;
            let in_subj = (5..13).contains(&r) && (5..12).contains(&c);
            let is_fence = c == 7 || c == 10;
            let is_leaked_outlier = (r == 5 && c == 5) || (r == 12 && c == 11);
            let true_z = if is_fence {
                z_fence
            } else if in_subj && !is_leaked_outlier {
                z_subj
            } else {
                z_bg
            };
            let (conf, sig) = if is_fence {
                (0.98, 5.0)
            } else if !in_subj || is_leaked_outlier {
                (0.96, 5.5)
            } else {
                (0.82, 8.0)
            };
            sw16[idx] = if in_subj {
                if is_leaked_outlier {
                    150
                } else {
                    242
                }
            } else {
                0
            };
            oi16[idx] = if is_fence { 252 } else { 0 };
            let dz = (true_z - z_lens) + rng.normal() * 2.5;
            phase16[idx] = PhaseCellObs::new(dz, sig, conf);
            unmasked_sum += conf * dz;
            unmasked_w += conf;
        }
    }
    let unmasked_z = z_lens + unmasked_sum / unmasked_w;
    assert!(
        (unmasked_z - z_subj).abs() > 110.0,
        "unmasked control must be corrupted by 70% bg + fence, got {unmasked_z}"
    );

    let mask16 = MaskWeights::fine_16x16(sw16, oi16);
    let red16 = reduce_masked_phase(&mask16, &phase16, &cfg);
    assert!(red16.valid && red16.status == MaskSupportStatus::Ok);
    let est16 = z_lens + red16.defocus_um;
    assert!(
        (est16 - z_subj).abs() < 3.0,
        "16x16 masked phase must recover {z_subj} um cleanly, got {est16:.2}"
    );
    assert!(red16.trimmed_cells >= 2, "must trim leaked clutter cells");

    // Verify 16x16 masked through-focus multi-band contrast peaks at `z_subj` (never `z_bg`/`z_fence`).
    let eval_c16 = |lens_z: f64| -> f64 {
        let mut cells = [ContrastCellObs::isotropic(0.0, 0.0, 0.35, 1e-3); MASK_GRID_MAX_CELLS];
        for r in 0..16 {
            for c in 0..16 {
                let idx = r * 16 + c;
                let in_subj = (5..13).contains(&r) && (5..12).contains(&c);
                let is_fence = c == 7 || c == 10;
                let (tz, pk) = if is_fence {
                    (z_fence, 12.0)
                } else if in_subj {
                    (z_subj, 1.2)
                } else {
                    (z_bg, 10.0)
                };
                let (hi, lo) = dual_band_fv(lens_z, tz, pk, 2.8);
                cells[idx] = ContrastCellObs::isotropic(hi + 1e-3, lo + 1e-3, 0.35, 1e-3);
            }
        }
        let cr = reduce_masked_contrast(&mask16, &cells, &cfg);
        assert!(cr.valid);
        cr.sig_hi
    };
    let fv16_subj = eval_c16(z_subj);
    let fv16_bg = eval_c16(z_bg);
    let fv16_fence = eval_c16(z_fence);
    assert!(
        fv16_subj > 8.0 * fv16_bg && fv16_subj > 8.0 * fv16_fence,
        "16x16 masked contrast must reject bg ({fv16_bg:.4}) & fence ({fv16_fence:.4}) vs subj ({fv16_subj:.4})"
    );

    // --- 4x4 coarse hardware ISP sub-tile granularity (70%+ bg/fence + partial border bleed) ---
    // 11 background tiles (9 pure `s=0`, 2 border bleed `s=45, o=150`), 2 fence-crossed subject
    // tiles (`s=210, o=242`), and 3 clean interior subject tiles (`s=240, o=5`).
    let mut sw4 = [0u8; 16];
    let mut oi4 = [0u8; 16];
    let mut phase4 = [PhaseCellObs::INVALID; 16];
    let clean_tiles = [5usize, 9, 10];
    let fence_tiles = [6usize, 11];
    let bleed_tiles = [1usize, 14];
    for i in 0..16 {
        if clean_tiles.contains(&i) {
            sw4[i] = 240;
            oi4[i] = 5;
            phase4[i] = PhaseCellObs::new(z_subj - z_lens + (i as f64 - 8.0) * 0.6, 7.5, 0.85);
        } else if fence_tiles.contains(&i) {
            sw4[i] = 210;
            oi4[i] = 242;
            phase4[i] = PhaseCellObs::new(z_fence - z_lens, 5.0, 0.98);
        } else if bleed_tiles.contains(&i) {
            sw4[i] = 45;
            oi4[i] = 150;
            phase4[i] = PhaseCellObs::new(z_bg - z_lens, 5.0, 0.97);
        } else {
            sw4[i] = 0;
            oi4[i] = 0;
            phase4[i] = PhaseCellObs::new(z_bg - z_lens, 4.5, 0.99);
        }
    }
    let mask4 = MaskWeights::from_grid(4, 4, &sw4, &oi4).expect("valid 4x4 mask");
    let red4 = reduce_masked_phase(&mask4, &phase4, &cfg);
    assert!(red4.valid && red4.status == MaskSupportStatus::Ok);
    let est4 = z_lens + red4.defocus_um;
    assert!(
        (est4 - z_subj).abs() < 3.0,
        "4x4 coarse tile masked phase must recover {z_subj} um, got {est4:.2}"
    );
    assert!(red4.trimmed_cells >= 2);

    let eval_c4 = |lens_z: f64| -> f64 {
        let mut cells = [ContrastCellObs::isotropic(0.0, 0.0, 0.35, 1e-3); 16];
        for (i, slot) in cells.iter_mut().enumerate() {
            let (tz, pk) = if clean_tiles.contains(&i) {
                (z_subj, 1.2)
            } else if fence_tiles.contains(&i) {
                (z_fence, 12.0)
            } else {
                (z_bg, 10.0)
            };
            let (hi, lo) = dual_band_fv(lens_z, tz, pk, 2.8);
            *slot = ContrastCellObs::isotropic(hi + 1e-3, lo + 1e-3, 0.35, 1e-3);
        }
        let cr = reduce_masked_contrast(&mask4, &cells, &cfg);
        assert!(cr.valid);
        cr.sig_hi
    };
    let fv4_subj = eval_c4(z_subj);
    let fv4_bg = eval_c4(z_bg);
    let fv4_fence = eval_c4(z_fence);
    assert!(
        fv4_subj > 8.0 * fv4_bg && fv4_subj > 8.0 * fv4_fence,
        "4x4 coarse masked contrast must reject bg ({fv4_bg:.4}) & fence ({fv4_fence:.4}) vs subj ({fv4_subj:.4})"
    );

    // Projection `16x16 -> 4x4` and `16x16 -> 16x14` preserves clean subject isolation.
    let proj4 = mask16.project_to_tiles(4, 4).expect("16x16 -> 4x4");
    assert_eq!((proj4.rows(), proj4.cols()), (4, 4));
    assert_eq!(proj4.effective_weight(0), 0.0); // pure background corner
    assert!(proj4.effective_weight(5) > 0.25); // interior subject tile
    let proj_pdsp = mask16.project_to_tiles(14, 16).expect("16x16 -> 14x16");
    assert_eq!(proj_pdsp.cell_count(), 224);

    // Pure horizontal stripes (`hv_ratio = 0.02`, zero H-gradient, strong V-gradient):
    // masked phase abstains cleanly while masked contrast retains V-band & 2-frame DfD direction.
    let mut h_phase = [PhaseCellObs::INVALID; 16];
    let mut h_c1 = [ContrastCellObs::isotropic(0.0, 0.0, 0.4, 1e-3); 16];
    let mut h_c2 = [ContrastCellObs::isotropic(0.0, 0.0, 0.4, 1e-3); 16];
    for i in 0..16 {
        let mut p = PhaseCellObs::new(90.0, 10.0, 0.7);
        p.hv_ratio = 0.02;
        h_phase[i] = p;
        let (hi1, lo1) = dual_band_fv(160.0, z_subj, 1.4, 2.8);
        let (hi2, lo2) = dual_band_fv(195.0, z_subj, 1.4, 2.8);
        h_c1[i] = ContrastCellObs {
            fv_hi_h: 5e-4,
            fv_hi_v: hi1 + 5e-4,
            fv_lo_h: 5e-4,
            fv_lo_v: lo1 + 5e-4,
            luma: 0.4,
            noise_floor_hi: 1e-3,
            noise_floor_lo: 1e-3,
            clipped_fraction: 0.0,
        };
        h_c2[i] = ContrastCellObs {
            fv_hi_h: 5e-4,
            fv_hi_v: hi2 + 5e-4,
            fv_lo_h: 5e-4,
            fv_lo_v: lo2 + 5e-4,
            luma: 0.4,
            noise_floor_hi: 1e-3,
            noise_floor_lo: 1e-3,
            clipped_fraction: 0.0,
        };
    }
    let hp = reduce_masked_phase(&mask4, &h_phase, &cfg);
    assert!(!hp.valid && hp.status == MaskSupportStatus::LowSignalQuality);
    let hc1 = reduce_masked_contrast(&mask4, &h_c1, &cfg);
    let hc2 = reduce_masked_contrast(&mask4, &h_c2, &cfg);
    assert!(hc1.valid && hc1.horizontal_dominant && hc2.valid);
    let dfd = estimate_two_frame_masked_dfd(160.0, &hc1, 195.0, &hc2, 2.8, 1_800.0)
        .expect("valid 2-frame masked DfD on horizontal lines");
    assert_eq!(dfd.direction_sign, 1);
    assert!((dfd.z_est_um - z_subj).abs() < 15.0);
}

#[test]
fn stage3_masked_reducers_graceful_low_area_fallback_never_trust_single_pixel() {
    let cfg = Stage3FusionConfig::balanced();
    let p_cells = [PhaseCellObs::new(350.0, 5.0, 0.99); MASK_GRID_MAX_CELLS];
    let c_cells = [ContrastCellObs::isotropic(2.0, 2.5, 0.5, 1e-3); MASK_GRID_MAX_CELLS];

    // Empty 0x0, dimension mismatch, all-zero subject, all-255 obstacle, and 1 noisy pixel (16x16 & 4x4).
    assert_eq!(
        reduce_masked_phase(&MaskWeights::EMPTY, &p_cells, &cfg).status,
        MaskSupportStatus::EmptyGrid
    );
    let all_zero = MaskWeights::fine_16x16([0; 256], [0; 256]);
    assert_eq!(
        reduce_masked_phase(&all_zero, &p_cells[..10], &cfg).status,
        MaskSupportStatus::DimensionMismatch
    );
    for bad_mask in [
        all_zero,
        MaskWeights::fine_16x16([255; 256], [255; 256]),
        {
            let mut one = [0u8; 256];
            one[137] = 255;
            MaskWeights::fine_16x16(one, [0; 256])
        },
        {
            // Two isolated noisy pixels on 16x16 (n_eff = 2.0 < 2.5) must also fall back safely.
            let mut two = [0u8; 256];
            two[12] = 255;
            two[240] = 255;
            MaskWeights::fine_16x16(two, [0; 256])
        },
        {
            let mut one4 = [0u8; 16];
            one4[5] = 255;
            MaskWeights::from_grid(4, 4, &one4, &[0u8; 16]).expect("4x4")
        },
        MaskWeights::from_grid(1, 1, &[255], &[0]).expect("1x1"),
    ] {
        let rp = reduce_masked_phase(&bad_mask, &p_cells, &cfg);
        let rc = reduce_masked_contrast(&bad_mask, &c_cells, &cfg);
        assert!(!rp.valid && rp.status == MaskSupportStatus::InsufficientEffectiveArea);
        assert!(!rc.valid && rc.status == MaskSupportStatus::InsufficientEffectiveArea);
        assert!(
            rp.defocus_um.is_finite() && rp.sigma_um.is_finite() && rp.effective_cells.is_finite()
        );
        assert!(rc.fv_hi.is_finite() && rc.fv_lo.is_finite() && rc.to_cdaf_sample().is_none());
    }
}

// =============================================================================
// (iii) Stage 3(b): Multi-peak stripe disambiguation & macro->infinity 2-move lock
// =============================================================================

#[test]
fn stage3_multi_peak_stripes_never_average_block_false_lock_and_disambiguate() {
    let cfg = Stage3FusionConfig::balanced();

    // 1. Equal-weight 2-peak & 3-peak repeating stripes: NEVER averages peaks, blocks green lock,
    //    requests probe move, then closes the loop via 2-frame masked contrast/blur to lock the
    //    TRUE peak (testing both near peak true and far peak true) across all PDAF profiles!
    let mut sw = [0u8; 16];
    for v in &mut sw[4..12] {
        *v = 240;
    }
    let mask = MaskWeights::from_grid(4, 4, &sw, &[0u8; 16]).expect("4x4");

    for profile in profiles::ALL {
        if !profile.phase_detect().is_present() {
            continue;
        }
        let ap = profile.lens.min_f_number;
        let r_crit = profile.lens.critical_half_dof_um(ap);
        let stroke = profile.lens.normal_stroke_um();
        let z_peak_a = (0.14 * stroke).max(60.0);
        let z_peak_b = (0.42 * stroke)
            .min(stroke - 40.0)
            .max(z_peak_a + 6.0 * r_crit);
        let mid_ab = 0.5 * (z_peak_a + z_peak_b);
        let start_z = (0.25 * stroke).clamp(20.0, stroke - 20.0);

        // Standalone 2-peak & 3-peak non-averaging oracle:
        let two_pk = MultiPeakPhaseObs::from_peaks(
            &[
                PhasePeakCandidate::new(z_peak_a - start_z, 7.0, 0.90, 1.0),
                PhasePeakCandidate::new(z_peak_b - start_z, 7.0, 0.88, 1.0),
            ],
            2.4,
            false,
        );
        let res = resolve_multi_peak_phase(
            &two_pk,
            &MultiPeakContext {
                cur_z_um: start_z,
                z_min_um: 0.0,
                z_max_um: stroke,
                r_crit_um: r_crit,
                um_per_step: profile.nominal_um_per_step(),
                has_backlash: profile.actuator().requires_anti_backlash(),
                seated_flank: 1,
                gain_est: 1.0,
                ..MultiPeakContext::default()
            },
            &cfg,
        );
        assert!(res.valid && res.distinct_peaks == 2);
        assert!(
            !res.allow_green_lock,
            "{}: must block false green lock",
            profile.id
        );
        assert!(res.needs_disambig_probe);
        assert!(res.secondary_peak_mass > 0.40);
        let on_mode = (res.selected_z_um - z_peak_a).abs() < 1e-6
            || (res.selected_z_um - z_peak_b).abs() < 1e-6;
        assert!(
            on_mode,
            "{}: selected_z must be an exact peak, never averaged",
            profile.id
        );
        assert!(
            (res.selected_z_um - mid_ab).abs() > 0.40 * (z_peak_b - z_peak_a),
            "{}: must never average peaks toward {mid_ab}",
            profile.id
        );
        assert!(
            (res.command_z_um - mid_ab).abs() > 0.5 * r_crit,
            "{}: probe must avoid symmetric midpoint",
            profile.id
        );

        // 3-peak subject + foreground + background split disambiguated by mask affinity:
        let z_peak_c = (0.72 * stroke).min(stroke - 10.0);
        let three_pk = MultiPeakPhaseObs::from_peaks(
            &[
                PhasePeakCandidate::new(z_peak_a - start_z, 6.0, 0.95, 0.10), // bg
                PhasePeakCandidate::new(z_peak_b - start_z, 6.5, 0.85, 0.95), // subject
                PhasePeakCandidate::new(z_peak_c - start_z, 6.0, 0.90, 0.08), // fg clutter
            ],
            2.2,
            false,
        );
        let res3 = resolve_multi_peak_phase(
            &three_pk,
            &MultiPeakContext {
                cur_z_um: start_z,
                z_min_um: 0.0,
                z_max_um: stroke,
                r_crit_um: r_crit,
                um_per_step: profile.nominal_um_per_step(),
                has_backlash: profile.actuator().requires_anti_backlash(),
                seated_flank: 1,
                gain_est: 1.0,
                ..MultiPeakContext::default()
            },
            &cfg,
        );
        assert!(res3.valid && res3.distinct_peaks == 3);
        assert!(res3.secondary_peak_mass <= cfg.max_secondary_peak_mass);
        assert!(!res3.needs_disambig_probe);
        assert!(res3.allow_green_lock || res3.damped_huge_defocus);
        assert!((res3.selected_z_um - z_peak_b).abs() < 1e-6);

        // Closed-loop 2-peak periodic-stripe disambiguation via `BayesAfController::step_masked_af_s`:
        for &z_true in &[z_peak_a, z_peak_b] {
            let z_alias = if (z_true - z_peak_a).abs() < 1.0 {
                z_peak_b
            } else {
                z_peak_a
            };
            let mut ctrl = BayesAfController::for_profile_alpha(profile, 0.55);
            FrameAfController::reset(&mut ctrl, &FrameControllerContext::wide_open(profile));
            let mut fuser = CooperativeOpticalFuser::new(profile, cfg);
            fuser.reset_episode(0.0, stroke);
            let mut plant = KpPlant::new(profile, start_z, MotorDir::Near);
            let mut locked = false;

            for step in 0..6 {
                let cur_z = plant.opt_z_um();
                let (hi, lo) = dual_band_fv(cur_z, z_true, 1.5, ap);
                let c_cells = [ContrastCellObs::isotropic(hi + 8e-4, lo + 8e-4, 0.4, 8e-4); 16];
                let mp = MultiPeakPhaseObs::from_peaks(
                    &[
                        PhasePeakCandidate::new(z_true - cur_z, 5.5, 0.88, 1.0),
                        PhasePeakCandidate::new(z_alias - cur_z, 5.5, 0.90, 1.0), // alias slightly taller!
                    ],
                    2.3,
                    false,
                );
                let mut inp = CooperativeFusionInput::empty(step as f64 * 16.7, cur_z, ap);
                inp.multi_peak = Some(mp);
                inp.masked_contrast = Some((&mask, &c_cells));
                let obs = minimal_obs(&plant, step as f64 * 16.7, ap, 9.0);
                let (cmd, fout) = ctrl.step_masked_af_s(&mut fuser, &inp, &obs);
                if step == 0 {
                    assert!(
                        !fout.lock_permitted && fout.needs_disambig_probe,
                        "{}: frame 0 must NEVER green-lock on ambiguous stripes",
                        profile.id
                    );
                    assert!(!matches!(
                        cmd,
                        AfCommand::Finish(AfStatus::Locked)
                            | AfCommand::MoveAndFinish {
                                status: AfStatus::Locked,
                                ..
                            }
                    ));
                }
                plant.apply_af_cmd(cmd);
                if matches!(
                    cmd,
                    AfCommand::Finish(AfStatus::Locked)
                        | AfCommand::MoveAndFinish {
                            status: AfStatus::Locked,
                            ..
                        }
                ) {
                    locked = true;
                    break;
                }
            }
            assert!(locked, "{}: stripe probe must resolve & lock", profile.id);
            let err = (plant.opt_z_um() - z_true).abs();
            let tol = profile.lens.half_dof_um(ap, profile.lens.coc_standard_um);
            assert!(
                err <= tol,
                "{}: stripe resolved wrong peak! landed={:.1}, true={z_true:.1}, alias={z_alias:.1}",
                profile.id,
                plant.opt_z_um()
            );
        }
    }
}

#[test]
fn stage3_macro_to_infinity_wide_bump_damped_two_move_lock_zero_overshoot_reversal() {
    let cfg = Stage3FusionConfig::balanced();
    for profile in profiles::ALL {
        if !profile.phase_detect().is_present() {
            continue;
        }
        let ap = profile.lens.min_f_number;
        let stroke = profile.lens.normal_stroke_um();
        let r_std = profile.lens.half_dof_um(ap, profile.lens.coc_standard_um);
        // Test BOTH macro->distant-street (Far-on-Far) AND infinity->close-up (Near-on-Near),
        // even under an adverse +9% phase-slope over-read that would overshoot without ~88% damping!
        for &(start_z, target_z, slope_bias) in &[
            (0.94 * stroke, 0.04 * stroke, 1.09),
            (0.03 * stroke, 0.90 * stroke, 1.09),
        ] {
            let mut ctrl = BayesAfController::for_profile_alpha(profile, 0.55);
            FrameAfController::reset(&mut ctrl, &FrameControllerContext::wide_open(profile));
            let mut fuser = CooperativeOpticalFuser::new(profile, cfg);
            fuser.reset_episode(0.0, stroke);
            let mut plant = KpPlant::new(profile, start_z, MotorDir::Near);
            let mut moves = 0u32;
            let mut locked = false;

            for frame in 0..4 {
                let cur_z = plant.opt_z_um();
                let true_dz = target_z - cur_z;
                let huge = true_dz.abs() > 0.25 * stroke;
                let mp = if huge {
                    MultiPeakPhaseObs::wide_defocus(true_dz * slope_bias, 28.0, 0.72, 8.5, false)
                } else {
                    MultiPeakPhaseObs::single(true_dz * slope_bias, 3.5, 0.96)
                };
                let mut inp = CooperativeFusionInput::empty(frame as f64 * 16.7, cur_z, ap);
                inp.multi_peak = Some(mp);
                let obs = minimal_obs(&plant, frame as f64 * 16.7, ap, 10.0);
                let (cmd, fout) = ctrl.step_masked_af_s(&mut fuser, &inp, &obs);
                if frame == 0 {
                    assert!(fout.damped_huge_defocus && !fout.lock_permitted);
                    assert!((0.85..=0.90).contains(&fout.multi_peak.applied_damping));
                }
                let moved = matches!(
                    cmd,
                    AfCommand::MoveTo { .. }
                        | AfCommand::MoveVia { .. }
                        | AfCommand::MoveAndFinish { .. }
                );
                if moved {
                    moves += 1;
                }
                plant.apply_af_cmd(cmd);
                if frame == 0 {
                    // Strictly zero overshoot past `target_z` on Move 1!
                    if target_z < start_z {
                        assert!(
                            plant.opt_z_um() > target_z,
                            "{}: overshot Far on move 1 ({:.1} <= {target_z:.1})",
                            profile.id,
                            plant.opt_z_um()
                        );
                    } else {
                        assert!(
                            plant.opt_z_um() < target_z,
                            "{}: overshot Near on move 1 ({:.1} >= {target_z:.1})",
                            profile.id,
                            plant.opt_z_um()
                        );
                    }
                }
                if matches!(
                    cmd,
                    AfCommand::Finish(AfStatus::Locked)
                        | AfCommand::MoveAndFinish {
                            status: AfStatus::Locked,
                            ..
                        }
                ) {
                    locked = true;
                    break;
                }
            }
            assert!(locked, "{}: expected damped 2-move lock", profile.id);
            assert_eq!(
                moves, 2,
                "{}: macro<->street must lock in exactly 2 moves, got {moves}",
                profile.id
            );
            assert_eq!(
                plant.reversals, 0,
                "{}: damped 2-move lock must have 0 overshoot gear reversals",
                profile.id
            );
            assert!(
                (plant.opt_z_um() - target_z).abs() <= r_std,
                "{}: final error {:.1} > r_std {r_std:.1}",
                profile.id,
                (plant.opt_z_um() - target_z).abs()
            );
        }
    }
}

// =============================================================================
// (iv) Stage 3(c): Cross-zone borrow + reframe cosine carry + size-prior backup
// =============================================================================

#[test]
fn stage3_cross_zone_borrow_reframe_cosine_and_size_backup_zero_bias() {
    let cfg = Stage3FusionConfig::balanced();

    // 1. Outer-37% cross-zone borrowed inner phase: fast lock when linked (even with 1 of 4
    //    anchors on distant background), safe rejection when mislinked background on isolated
    //    outer subject, and zero double-counting when direct phase is present.
    for profile in [
        &RICOH_GR4,
        &RICOH_GR3,
        &RICOH_GR3X,
        &FUJI_X100VI,
        &REF_FF_DUALPIXEL,
    ] {
        let ap = profile.lens.min_f_number;
        let stroke = profile.lens.normal_stroke_um();
        let z_lens = 0.08 * stroke;
        let z_person = profile.lens.extension_um(1.6).min(0.75 * stroke);
        let z_bg = profile.lens.extension_um(15.0);

        // 3 torso anchors in inner 63% + 1 mislinked distant-wall anchor:
        let anchors_linked = [
            CrossZonePhaseAnchor::new(z_person - z_lens + 2.0, 6.0, 0.86, 0.98, 0.10),
            CrossZonePhaseAnchor::new(z_person - z_lens - 1.5, 6.5, 0.84, 0.98, 0.12),
            CrossZonePhaseAnchor::new(z_person - z_lens + 0.5, 7.0, 0.80, 0.98, 0.14),
            CrossZonePhaseAnchor::new(z_bg - z_lens, 5.0, 0.45, 1.0, 0.22), // outlier bg!
        ];
        let cz_ok = fuse_cross_zone_anchors(
            &profile.lens,
            z_lens,
            stroke,
            &anchors_linked,
            false,
            None,
            &cfg,
        );
        assert!(cz_ok.valid && cz_ok.inlier_anchors == 3 && cz_ok.rejected_outliers == 1);
        // Expected tilt-projected extension `d_target = 0.98 * d_anchor` -> slightly nearer than `z_person`.
        let expected_proj = profile.lens.extension_um(1.6 * 0.98).min(stroke);
        assert!(
            (cz_ok.z_est_um - expected_proj).abs() < 12.0,
            "{}: borrowed inner phase {:.1} != expected {expected_proj:.1}",
            profile.id,
            cz_ok.z_est_um
        );

        // Isolated outer subject at 1.2 m in front of 18 m wall: mislinked inner background
        // anchors are 100% rejected by heavy-tailed Cauchy gating against size/local prior!
        let z_iso = profile.lens.extension_um(1.2).min(0.85 * stroke);
        let z_wall = profile.lens.extension_um(18.0);
        let mislinked = [
            CrossZonePhaseAnchor::new(z_wall - z_lens, 6.0, 0.62, 1.0, 0.20),
            CrossZonePhaseAnchor::new(z_wall - z_lens + 3.0, 6.5, 0.58, 1.0, 0.24),
        ];
        let size_prior =
            SizeDistanceBackup::from_object_distance_um(&profile.lens, 1_200_000, 220_000, 0.75);
        let mut fuser = CooperativeOpticalFuser::new(profile, cfg);
        fuser.reset_episode(0.0, stroke);
        let mut inp = CooperativeFusionInput::empty(0.0, z_lens, ap);
        inp.cross_zone_anchors = &mislinked;
        inp.size_backup = Some(size_prior);
        let out_iso = fuser.fuse_frame(&inp);
        assert!(!out_iso.cross_zone.valid);
        assert_eq!(out_iso.cross_zone.rejected_outliers, 2);
        assert_eq!(out_iso.source, FusionSource::SizeBackup);
        assert!(!out_iso.lock_permitted);
        assert!(
            (out_iso.target_z_um - z_iso).abs() < 10.0,
            "{}: mislinked bg corrupted isolated outer subject ({:.1} vs {z_iso:.1})",
            profile.id,
            out_iso.target_z_um
        );

        // Zero double-counting: when direct phase is present, cross-zone is skipped and leaves
        // `(target_z_um, sigma_um)` literally bit-identical.
        let mut f_a = CooperativeOpticalFuser::new(profile, cfg);
        let mut f_b = CooperativeOpticalFuser::new(profile, cfg);
        let mut in_a = CooperativeFusionInput::empty(0.0, z_lens, ap);
        in_a.multi_peak = Some(MultiPeakPhaseObs::single(z_person - z_lens, 6.0, 0.92));
        let mut in_b = in_a;
        in_b.cross_zone_anchors = &anchors_linked;
        let oa = f_a.fuse_frame(&in_a);
        let ob = f_b.fuse_frame(&in_b);
        assert!(ob.cross_zone.skipped_direct_phase);
        assert_eq!(oa.target_z_um.to_bits(), ob.target_z_um.to_bits());
        assert_eq!(oa.sigma_um.to_bits(), ob.sigma_um.to_bits());
    }

    // 2. Center -> outer-37% focus-and-reframe cosine projection, time-growing uncertainty, and
    //    instant whip-pan & track-ID-change flush across all 8 profiles.
    let cos_20deg = 20.0_f64.to_radians().cos();
    for profile in profiles::ALL {
        let ap = profile.lens.min_f_number;
        let stroke = profile.lens.normal_stroke_um();
        let d0_m = 1.50_f64.max(profile.lens.min_focus_distance_m() * 1.4);
        let z0 = profile.lens.extension_um(d0_m);
        let z_expected = profile.lens.extension_um(d0_m * cos_20deg).min(stroke);

        let mut mem = ReframeMemory::new();
        assert!(mem.record_anchor(42, z0, 4.0, 100.0));
        let p_fast = mem
            .project(&profile.lens, 42, cos_20deg, 180.0, stroke, &cfg)
            .expect("80 ms reframe");
        let p_mid = mem
            .project(&profile.lens, 42, cos_20deg, 900.0, stroke, &cfg)
            .expect("800 ms reframe");
        let p_old = mem
            .project(&profile.lens, 42, cos_20deg, 3_500.0, stroke, &cfg)
            .expect("3.4 s reframe");
        assert!(
            (p_fast.z_proj_um - z_expected).abs() < 1e-6,
            "{}: reframe cosine projection {:.4} != {z_expected:.4}",
            profile.id,
            p_fast.z_proj_um
        );
        assert!(
            p_fast.z_proj_um >= z0,
            "{}: edge reframe must project nearer",
            profile.id
        );
        assert!(
            p_fast.sigma_um < p_mid.sigma_um && p_mid.sigma_um < p_old.sigma_um,
            "{}: uncertainty must grow strictly with time",
            profile.id
        );
        assert!(
            mem.project(&profile.lens, 42, cos_20deg, 9_000.0, stroke, &cfg)
                .is_none(),
            "stale reframe past max_reframe_age_ms must expire"
        );

        // Track-ID switch flush:
        let mut mem_id = mem;
        assert!(mem_id.observe_track_state(99, TrackStatus::Locked, false, 0.05, &cfg));
        assert!(!mem_id.is_active() && mem_id.track_change_flushes == 1);

        // Whip-pan flush (both explicit flag and gyro rate, plus inside CooperativeOpticalFuser):
        let mut fuser = CooperativeOpticalFuser::new(profile, cfg);
        assert!(fuser.notify_confirmed_lock(42, z0, 4.0, 100.0));
        let mut ref_in = CooperativeFusionInput::empty(220.0, z0, ap);
        ref_in.track_id = 42;
        ref_in.track_status = TrackStatus::Reframed;
        ref_in.reframe_cosine = cos_20deg;
        let ref_out = fuser.fuse_frame(&ref_in);
        assert_eq!(ref_out.source, FusionSource::ReframeMemory);
        assert!(ref_out.reframe_applied);
        assert!((ref_out.target_z_um - z_expected).abs() < 1e-6);

        // Now whip-pan -> instant flush!
        let mut whip_in = ref_in;
        whip_in.timestamp_ms = 260.0;
        whip_in.whip_pan = true;
        whip_in.gyro_omega_rad_s = 2.4;
        let whip_out = fuser.fuse_frame(&whip_in);
        assert!(whip_out.reframe_flushed && !whip_out.has_estimate);
        assert!(!fuser.reframe_memory().is_active());
        assert_eq!(fuser.reframe_memory().whip_pan_flushes, 1);
    }

    // 3. Coarse apparent-size distance backup: guides blind dark/outer/blur jump (never locking,
    //    never shrinking sigma across repeated frames) and exerts 0.000 um bias on crisp phase or
    //    bracketed contrast across all 8 profiles!
    for profile in profiles::ALL {
        let ap = profile.lens.min_f_number;
        let stroke = profile.lens.normal_stroke_um();
        let z_true = profile.lens.extension_um(1.80).min(0.75 * stroke);
        let z_wrong_size = profile.lens.extension_um(1.05).min(0.92 * stroke);
        let size_obs = SizeDistanceBackup::from_extension_um(z_wrong_size, 80.0, 0.80);

        // (a) Blind jump (zero phase, zero contrast):
        let mut fuser = CooperativeOpticalFuser::new(profile, cfg);
        fuser.reset_episode(0.0, stroke);
        let mut blind = CooperativeFusionInput::empty(0.0, 0.05 * stroke, ap);
        blind.size_backup = Some(size_obs);
        let b1 = fuser.fuse_frame(&blind);
        assert_eq!(b1.source, FusionSource::SizeBackup);
        assert!(b1.size_backup_applied && !b1.lock_permitted && !b1.has_optical_support);
        assert!((b1.target_z_um - z_wrong_size).abs() < 1e-6);
        // Repeat 15 frames: zero precision double-counting!
        let mut sig_last = b1.sigma_um;
        for k in 1..15 {
            blind.timestamp_ms = k as f64 * 16.7;
            let bk = fuser.fuse_frame(&blind);
            assert!(!bk.lock_permitted);
            assert_eq!(bk.sigma_um.to_bits(), b1.sigma_um.to_bits());
            sig_last = bk.sigma_um;
        }
        assert_eq!(sig_last.to_bits(), b1.sigma_um.to_bits());

        // (b) Crisp direct phase arrives -> 0.000 um bias from wrong size prior!
        if profile.phase_detect().is_present() {
            let mut f_clean = CooperativeOpticalFuser::new(profile, cfg);
            f_clean.reset_episode(0.0, stroke);
            let mut ph_in = CooperativeFusionInput::empty(300.0, 0.30 * stroke, ap);
            ph_in.multi_peak = Some(MultiPeakPhaseObs::single(z_true - 0.30 * stroke, 5.5, 0.94));
            let clean_out = f_clean.fuse_frame(&ph_in);
            ph_in.size_backup = Some(size_obs);
            let with_size_out = fuser.fuse_frame(&ph_in);
            assert!(!with_size_out.size_backup_applied);
            assert_eq!(
                with_size_out.target_z_um.to_bits(),
                clean_out.target_z_um.to_bits(),
                "{}: coarse size prior must NEVER bias crisp optical phase",
                profile.id
            );

            // (c) Dim-bar (EV -2) 4-frame stationary dark phase stacking cuts sigma by 2x.
            let mut f_dark = CooperativeOpticalFuser::new(profile, cfg);
            f_dark.reset_episode(0.0, stroke);
            let mut sigs = Vec::new();
            for k in 0..4 {
                let mut d_in = CooperativeFusionInput::empty(k as f64 * 33.3, z_true - 15.0, ap);
                d_in.ev = -2.0;
                d_in.gyro_omega_rad_s = 0.03;
                d_in.multi_peak = Some(MultiPeakPhaseObs::single(15.0, 22.0, 0.55));
                let dout = f_dark.fuse_frame(&d_in);
                assert_eq!(dout.dark_stack_frames, (k + 1) as u8);
                sigs.push(dout.sigma_um);
            }
            assert!(
                (sigs[3] - 11.0).abs() < 1e-6,
                "4-frame stack sigma={}",
                sigs[3]
            );
        }

        // (d) CDAF-only / outer-37% 3-point masked contrast peak -> 0.000 um bias from size prior!
        let mut sw = [0u8; 16];
        sw[4..12].fill(240);
        let mask = MaskWeights::from_grid(4, 4, &sw, &[0u8; 16]).expect("4x4");
        let mut f_cdaf = CooperativeOpticalFuser::new(profile, cfg);
        f_cdaf.reset_episode(0.0, stroke);
        let step_b = profile.lens.critical_half_dof_um(ap) * 2.2;
        let mut last_out = None;
        for (k, z_probe) in [z_true - step_b, z_true, z_true + step_b]
            .into_iter()
            .enumerate()
        {
            let (hi, lo) = dual_band_fv(z_probe, z_true, 1.6, ap);
            let cells = [ContrastCellObs::isotropic(hi + 8e-4, lo + 8e-4, 0.4, 8e-4); 16];
            let mut cin = CooperativeFusionInput::empty(k as f64 * 16.7, z_probe, ap);
            cin.masked_contrast = Some((&mask, &cells));
            cin.size_backup = Some(size_obs);
            last_out = Some(f_cdaf.fuse_frame(&cin));
        }
        let cout = last_out.expect("3 frames");
        assert_eq!(cout.source, FusionSource::MaskedContrastPeak);
        assert!(cout.lock_permitted && !cout.size_backup_applied);
        assert!(
            (cout.target_z_um - z_true).abs() < 1.5,
            "{}: masked contrast peak biased ({:.2} vs {z_true:.2})",
            profile.id,
            cout.target_z_um
        );
    }
}

// =============================================================================
// (v) Stage 4(a): Wobble-free AF-C — stationary 0-wobble, 1.2 m/s lead, 350 ms pole
// =============================================================================

#[test]
fn stage4_afc_zero_wobble_on_noisy_stationary_subject_across_all_8_profiles() {
    let dt = 1000.0 / 60.0;
    for (p_idx, profile) in profiles::ALL.iter().copied().enumerate() {
        for &ap in &[
            profile.lens.min_f_number,
            8.0_f64.min(profile.lens.max_f_number),
        ] {
            let z_subj = profile.lens.extension_um(2.0);
            let r_crit = profile.lens.critical_half_dof_um(ap);
            let noise_sd = (0.35 * r_crit).clamp(3.5, 14.0);
            let mut rng = Rng64::new(0xAFC0_0000 + (p_idx as u64) * 97 + (ap * 10.0) as u64);

            // Start out of focus at 0.65 m -> initial lock in 1-2 moves, then 360 frames (6.0 s)
            // of noisy stationary observations with STRICTLY 0 wobble moves and 0 reversals!
            let start_z = profile
                .lens
                .extension_um(0.65_f64.max(profile.lens.min_focus_distance_m() * 1.1));
            let mut servo = ContinuousAfServo::new(profile, ContinuousAfConfig::balanced());
            let mut ctrl = BayesAfController::for_profile_alpha(profile, 0.55);
            FrameAfController::reset(
                &mut ctrl,
                &FrameControllerContext::for_profile(profile, ap, profile.body.shutter_lag_ms()),
            );
            let mut plant = KpPlant::new(profile, start_z, MotorDir::Near);
            let lag_ms = profile.body.shutter_lag_ms();

            let mut post_lock_moves = 0u32;
            let mut settled_pulse = None;
            for i in 0..370 {
                let t = i as f64 * dt;
                let z_meas = (z_subj + rng.shot_noise(noise_sd)).max(0.0);
                let out = ctrl.step_continuous_af(
                    &mut servo,
                    &AfcFrameInput {
                        timestamp_ms: t,
                        commanded_pulse: plant.cmd_pulse,
                        motor_dir: plant.dir,
                        aperture_f: ap,
                        shutter_release_lag_ms: lag_ms,
                        macro_mode: false,
                        track_status: TrackStatus::Locked,
                        track_id: 11,
                        gyro_rad_s: [0.02, -0.01],
                        whip_pan: false,
                        optical: Some(AfcOpticalObs::sharp(z_meas, noise_sd)),
                    },
                );
                let moved = !matches!(out.command, AfCommand::Capture { .. });
                plant.apply_af_cmd(out.command);
                if i >= 6 {
                    let sp = *settled_pulse.get_or_insert(plant.opt_pulse);
                    if moved {
                        post_lock_moves += 1;
                    }
                    assert_eq!(
                        plant.opt_pulse, sp,
                        "{} f/{ap:.1} frame {i}: stationary pulse wobbled!",
                        profile.id
                    );
                    assert_eq!(out.state, AfcState::StationaryHold);
                    assert_eq!(out.vz_est_um_s, 0.0);
                }
            }
            assert_eq!(
                post_lock_moves, 0,
                "{} f/{ap:.1}: expected 0 stationary wobble moves across 6 s",
                profile.id
            );
            assert_eq!(servo.stats().direction_reversals, 0);
            let r_std = profile.lens.half_dof_um(ap, profile.lens.coc_standard_um);
            assert!(
                (plant.opt_z_um() - z_subj).abs() <= r_std,
                "{}: stationary landing error {:.1} > {r_std:.1}",
                profile.id,
                (plant.opt_z_um() - z_subj).abs()
            );
        }
    }
}

#[test]
fn stage4_afc_shutter_lag_lead_tracks_approaching_walker_under_1_dof_all_8_profiles() {
    let dt = 1000.0 / 60.0;
    for (p_idx, profile) in profiles::ALL.iter().copied().enumerate() {
        let ap = profile.lens.min_f_number;
        let r_std = profile.lens.half_dof_um(ap, profile.lens.coc_standard_um);
        let r_crit = profile.lens.critical_half_dof_um(ap);
        let lag_ms = profile.body.shutter_lag_ms().max(50.0);
        let noise_sd = (0.22 * r_crit).clamp(2.5, 9.0);

        // Test 1.2 m/s canonical approaching walker across ALL 8 profiles (including close-range
        // 3.1 m -> 1.18 m nonlinear z(d) acceleration), plus 0.6 m/s and 1.8 m/s!
        for &speed_m_s in &[0.6_f64, 1.2, 1.8] {
            let mut rng = Rng64::new(0x1234_0000 + (p_idx as u64) * 31 + (speed_m_s * 10.0) as u64);
            let d0_m = (1.18 + speed_m_s * 1.4).max(profile.lens.min_focus_distance_m() * 2.4);
            let z0 = profile.lens.extension_um(d0_m);
            let mut servo = ContinuousAfServo::new(profile, ContinuousAfConfig::balanced());
            let mut plant = KpPlant::new(profile, z0, MotorDir::Near);

            let mut max_shutter_err = 0.0_f64;
            let mut sum_shutter_err = 0.0_f64;
            let mut sum_unled_err = 0.0_f64;
            let mut eval_frames = 0u32;

            for i in 0..84 {
                let t_ms = i as f64 * dt;
                let d_now = (d0_m - speed_m_s * (t_ms * 1e-3))
                    .max(profile.lens.min_focus_distance_m() * 1.08);
                let d_shutter = (d0_m - speed_m_s * ((t_ms + lag_ms) * 1e-3))
                    .max(profile.lens.min_focus_distance_m() * 1.05);
                let z_now = profile.lens.extension_um(d_now);
                let z_shutter_true = profile.lens.extension_um(d_shutter);
                let z_meas = (z_now + rng.shot_noise(noise_sd)).max(0.0);

                let out = servo.step(&AfcFrameInput {
                    timestamp_ms: t_ms,
                    commanded_pulse: plant.cmd_pulse,
                    motor_dir: plant.dir,
                    aperture_f: ap,
                    shutter_release_lag_ms: lag_ms,
                    macro_mode: false,
                    track_status: TrackStatus::Locked,
                    track_id: 21,
                    gyro_rad_s: [0.02, 0.01],
                    whip_pan: false,
                    optical: Some(AfcOpticalObs::sharp(z_meas, noise_sd)),
                });
                plant.apply_af_cmd(out.command);

                // Evaluate after brief velocity convergence (t >= 350 ms) all the way to ~1.18 m.
                if i >= 22 {
                    let err = (plant.opt_z_um() - z_shutter_true).abs();
                    let unled = (z_now - z_shutter_true).abs();
                    max_shutter_err = max_shutter_err.max(err);
                    sum_shutter_err += err;
                    sum_unled_err += unled;
                    eval_frames += 1;
                }
            }
            let mean_err = sum_shutter_err / f64::from(eval_frames);
            let mean_unled = sum_unled_err / f64::from(eval_frames);
            assert!(
                mean_err < r_std && ((speed_m_s - 1.2).abs() > 1e-6 || max_shutter_err < r_std),
                "{} v={speed_m_s} m/s: shutter-lag err mean={mean_err:.1} max={max_shutter_err:.1} >= 1 DoF ({r_std:.1}; unled={mean_unled:.1})",
                profile.id
            );
            if mean_unled > 0.6 * r_crit {
                assert!(
                    mean_err < 0.70 * mean_unled,
                    "{} v={speed_m_s}: velocity lead must beat unled ({mean_err:.1} vs {mean_unled:.1})",
                    profile.id
                );
            }
            assert_eq!(
                plant.reversals, 0,
                "{} v={speed_m_s}: monotonic approach must have 0 wobble reversals",
                profile.id
            );
        }
    }
}

#[test]
fn stage4_afc_350ms_foreground_pole_occlusion_coast_relock_and_timeout_all_8_profiles() {
    let dt = 1000.0 / 60.0;
    for profile in profiles::ALL {
        let ap = profile.lens.min_f_number;
        let r_std = profile.lens.half_dof_um(ap, profile.lens.coc_standard_um);
        let lag_ms = profile.body.shutter_lag_ms().max(45.0);
        let d_pole = 0.62_f64.max(profile.lens.min_focus_distance_m() * 1.15);
        let z_pole = profile.lens.extension_um(d_pole);

        // 1. Approaching 1.2 m/s walker crossed by a 350 ms foreground pole (t = 600..950 ms):
        //    0 snap onto pole, smooth forward coast with bounded sigma, seamless same-ID re-lock!
        let d0 = 3.10;
        let v = 1.20;
        let mut servo = ContinuousAfServo::new(profile, ContinuousAfConfig::balanced());
        let mut plant = KpPlant::new(profile, profile.lens.extension_um(d0), MotorDir::Near);
        let mut saw_coast = false;
        let mut saw_relock = false;
        let mut max_coast_sig = 0.0_f64;
        let sig_cap = (3.2 * r_std).max(95.0) + 1e-6;

        for i in 0..84 {
            let t = i as f64 * dt;
            let d_now = (d0 - v * t * 1e-3).max(1.15);
            let d_shut = (d0 - v * (t + lag_ms) * 1e-3).max(1.10);
            let z_now = profile.lens.extension_um(d_now);
            let z_shut = profile.lens.extension_um(d_shut);
            let occluded = (600.0..950.0).contains(&t);
            let (status, z_obs) = if occluded {
                (TrackStatus::CoastingOccluded, z_pole) // intruding foreground pole!
            } else {
                (TrackStatus::Locked, z_now)
            };

            let out = servo.step(&AfcFrameInput {
                timestamp_ms: t,
                commanded_pulse: plant.cmd_pulse,
                motor_dir: plant.dir,
                aperture_f: ap,
                shutter_release_lag_ms: lag_ms,
                macro_mode: false,
                track_status: status,
                track_id: 77,
                gyro_rad_s: [0.01, 0.01],
                whip_pan: false,
                optical: Some(AfcOpticalObs::sharp(z_obs, 4.5)),
            });
            plant.apply_af_cmd(out.command);
            assert_eq!(
                out.active_track_id, 77,
                "track_id must persist across occlusion"
            );

            if occluded {
                saw_coast = true;
                assert_eq!(out.state, AfcState::CoastingOccluded);
                assert!(out.rejected_occluder);
                max_coast_sig = max_coast_sig.max(out.sigma_z_um);
                assert!(
                    out.sigma_z_um <= sig_cap,
                    "{}: coast sigma {:.1} exceeded bound {sig_cap:.1}",
                    profile.id,
                    out.sigma_z_um
                );
                // Must NEVER snap onto the 0.62 m pole!
                assert!(
                    (plant.opt_z_um() - z_pole).abs() > 0.55 * (z_pole - z_shut).abs(),
                    "{} t={t:.0}: snapped toward pole! lens={:.1}, walker={z_shut:.1}, pole={z_pole:.1}",
                    profile.id,
                    plant.opt_z_um()
                );
            }
            if out.relocked_after_occlusion {
                saw_relock = true;
            }
            if i >= 65 {
                let err = (plant.opt_z_um() - z_shut).abs();
                assert!(
                    err < r_std,
                    "{}: post-occlusion re-lock error {err:.1} >= 1 DoF ({r_std:.1})",
                    profile.id
                );
            }
        }
        assert!(saw_coast && saw_relock);
        assert_eq!(servo.stats().occlusion_relocks, 1);
        assert_eq!(servo.stats().occlusion_timeouts, 0);
        assert!(servo.stats().occluder_obs_rejected >= 20);
        assert!(max_coast_sig > 5.0);

        // 2. Stationary subject + 350 ms pole -> 0 moves during occlusion; then a 700 ms (> 500 ms)
        //    permanent occlusion -> clean transition to `OcclusionExpired` (0 false snap, honest
        //    `!is_in_focus`), followed by clean acquisition of new `track_id = 88`.
        let z_still = profile.lens.extension_um(2.4);
        let mut s2 = ContinuousAfServo::new(profile, ContinuousAfConfig::balanced());
        let mut p2 = KpPlant::new(profile, z_still, MotorDir::Near);
        let mut moves_during_occ = 0u32;
        let mut saw_expired = false;
        for i in 0..110 {
            let t = i as f64 * dt;
            let (status, tid, z_obs) =
                if (200.0..550.0).contains(&t) || (750.0..1_450.0).contains(&t) {
                    (TrackStatus::CoastingOccluded, 55, z_pole)
                } else if t >= 1_450.0 {
                    (TrackStatus::Locked, 88, profile.lens.extension_um(1.5))
                } else {
                    (TrackStatus::Locked, 55, z_still)
                };
            let out = s2.step(&AfcFrameInput {
                timestamp_ms: t,
                commanded_pulse: p2.cmd_pulse,
                motor_dir: p2.dir,
                aperture_f: ap,
                shutter_release_lag_ms: lag_ms,
                macro_mode: false,
                track_status: status,
                track_id: tid,
                gyro_rad_s: [0.0; 2],
                whip_pan: false,
                optical: Some(AfcOpticalObs::sharp(z_obs, 4.0)),
            });
            if status == TrackStatus::CoastingOccluded
                && !matches!(out.command, AfCommand::Capture { .. })
            {
                moves_during_occ += 1;
            }
            if out.state == AfcState::OcclusionExpired {
                saw_expired = true;
                assert!(!out.is_in_focus, "expired occlusion must drop green focus");
            }
            p2.apply_af_cmd(out.command);
        }
        assert_eq!(
            moves_during_occ, 0,
            "{}: stationary coast must make 0 moves",
            profile.id
        );
        assert!(saw_expired && s2.stats().occlusion_timeouts == 1);
        assert_eq!(s2.active_track_id(), 88);
        assert!((p2.opt_z_um() - profile.lens.extension_um(1.5)).abs() <= r_std);
    }
}

// =============================================================================
// (vi) Stage 4(b): Smart zero-search-lag FullPressSnapResolver across all 8 profiles
// =============================================================================

#[test]
fn stage4_full_press_snap_tracked_velocity_lead_vs_preset_hyperfocal_and_dark_fallback() {
    let resolver = FullPressSnapResolver::new(FullPressSnapConfig::balanced());
    for profile in profiles::ALL {
        let ap = profile.lens.min_f_number;
        let r_std = profile.lens.half_dof_um(ap, profile.lens.coc_standard_um);
        let lag_ms = profile.body.shutter_lag_ms();
        let snap_m = profile.body.default_snap_distance_m();

        // Warm up an AF-C servo on a 1.2 m/s approaching walker, then fire Full-Press Snap!
        let mut servo = ContinuousAfServo::new(profile, ContinuousAfConfig::balanced());
        let mut ctrl = BayesAfController::for_profile_alpha(profile, 0.55);
        FrameAfController::reset(
            &mut ctrl,
            &FrameControllerContext::for_profile(profile, ap, lag_ms),
        );
        let mut plant = KpPlant::new(profile, profile.lens.extension_um(2.6), MotorDir::Near);
        let dt = 1000.0 / 60.0;
        let mut last_t = 0.0;
        for i in 0..30 {
            let t = i as f64 * dt;
            last_t = t;
            let d = 2.6 - 1.2 * t * 1e-3;
            let out = ctrl.step_continuous_af(
                &mut servo,
                &AfcFrameInput {
                    timestamp_ms: t,
                    commanded_pulse: plant.cmd_pulse,
                    motor_dir: plant.dir,
                    aperture_f: ap,
                    shutter_release_lag_ms: lag_ms,
                    macro_mode: false,
                    track_status: TrackStatus::Locked,
                    track_id: 33,
                    gyro_rad_s: [0.01, 0.01],
                    whip_pan: false,
                    optical: Some(AfcOpticalObs::sharp(profile.lens.extension_um(d), 4.0)),
                },
            );
            plant.apply_af_cmd(out.command);
        }

        // (a) Confident live tracked + velocity-led Full-Press Snap -> single terminal command, Locked!
        let base_inp = FullPressSnapInput {
            timestamp_ms: last_t + 8.0,
            commanded_pulse: plant.cmd_pulse,
            motor_dir: plant.dir,
            aperture_f: ap,
            shutter_release_lag_ms: lag_ms,
            preset_snap_distance_m: Some(snap_m),
            tracked: None, // pulled automatically from `servo`
            ev: 9.0,
            scene_unfocusable: false,
            gyro_rad_s: [0.02, 0.01],
            whip_pan: false,
            macro_mode: false,
            focus_limiter: FocusLimiter::Full,
        };
        let res_ok = ctrl.resolve_full_press_snap(&resolver, Some(&servo), &base_inp);
        assert_eq!(res_ok.kind, SnapDecisionKind::TrackedSubject);
        assert_eq!(res_ok.status, AfStatus::Locked);
        assert!(res_ok.fallback_reason.is_none());
        assert!(res_ok.in_dof_confidence >= 0.72);
        assert!(matches!(
            res_ok.command,
            AfCommand::Finish(AfStatus::Locked)
                | AfCommand::MoveAndFinish {
                    status: AfStatus::Locked,
                    ..
                }
        ));
        let mut p_ok = plant;
        p_ok.apply_af_cmd(res_ok.command);
        let d_at_open = 2.6 - 1.2 * ((last_t + 8.0 + res_ok.drive_time_ms + lag_ms) * 1e-3);
        let z_at_open = profile.lens.extension_um(d_at_open);
        assert!(
            (p_ok.opt_z_um() - z_at_open).abs() <= r_std,
            "{}: tracked snap missed walker ({:.1} vs {z_at_open:.1}, DoF={r_std:.1})",
            profile.id,
            p_ok.opt_z_um()
        );

        // (b) Stale track -> PresetSnap (`AfStatus::SnapFallback`, zero false green lock).
        let mut stale = base_inp;
        stale.timestamp_ms = last_t + 600.0;
        let res_stale = ctrl.resolve_full_press_snap(&resolver, Some(&servo), &stale);
        assert_eq!(res_stale.kind, SnapDecisionKind::PresetSnap);
        assert_eq!(res_stale.status, AfStatus::SnapFallback);
        assert_eq!(
            res_stale.fallback_reason,
            Some(SnapFallbackReason::StaleTrack)
        );
        assert!(
            (res_stale.landing_z_um - profile.lens.extension_um(snap_m)).abs()
                <= profile.lens.image_plane_um_per_step
        );

        // (c) Whip-pan -> PresetSnap (`AfStatus::SnapFallback`).
        let mut whip = base_inp;
        whip.whip_pan = true;
        let res_whip = ctrl.resolve_full_press_snap(&resolver, Some(&servo), &whip);
        assert_eq!(res_whip.kind, SnapDecisionKind::PresetSnap);
        assert_eq!(res_whip.status, AfStatus::SnapFallback);
        assert_eq!(res_whip.fallback_reason, Some(SnapFallbackReason::WhipPan));

        // (d) Low-confidence track with `preset_snap_distance_m = None` -> profile HyperfocalSnap.
        let mut low_c = base_inp;
        low_c.preset_snap_distance_m = None;
        low_c.tracked = Some(TrackedSnapEstimate {
            z_um: profile.lens.extension_um(1.4),
            vz_um_s: 0.0,
            sigma_z_um: 6.0 * r_std,
            sigma_vz_um_s: 0.0,
            in_dof_prob: 0.22,
            secondary_peak_mass: 0.0,
            state_t_ms: last_t,
            last_optical_t_ms: last_t,
            track_status: TrackStatus::Locked,
            track_id: 33,
            has_optical_support: true,
        });
        let res_hyp = resolver.resolve(profile, &low_c);
        let z_hyp = profile
            .lens
            .extension_um(profile.lens.hyperfocal_m(ap, profile.lens.coc_standard_um));
        assert_eq!(res_hyp.kind, SnapDecisionKind::HyperfocalSnap);
        assert_eq!(res_hyp.status, AfStatus::SnapFallback);
        assert_eq!(
            res_hyp.fallback_reason,
            Some(SnapFallbackReason::LowConfidence)
        );
        assert!((res_hyp.landing_z_um - z_hyp).abs() <= profile.lens.image_plane_um_per_step);

        // (e) Size-only estimate (`has_optical_support = false`) -> NEVER green-locks!
        let mut size_only = base_inp;
        size_only.tracked = Some(TrackedSnapEstimate {
            has_optical_support: false,
            in_dof_prob: 0.99,
            sigma_z_um: 2.0,
            ..low_c.tracked.expect("some")
        });
        let res_sz = resolver.resolve(profile, &size_only);
        assert_eq!(res_sz.status, AfStatus::SnapFallback);
        assert_eq!(
            res_sz.fallback_reason,
            Some(SnapFallbackReason::NoActiveTrack)
        );

        // (f) Pitch-black (`EV -6.5`) & explicit unfocusable -> honest `UnfocusableSnapFallback`.
        let mut dark = base_inp;
        dark.ev = -6.5;
        let res_dark = ctrl.resolve_full_press_snap(&resolver, Some(&servo), &dark);
        assert_eq!(res_dark.kind, SnapDecisionKind::UnfocusableSnapFallback);
        assert_eq!(res_dark.status, AfStatus::SnapFallback);
        assert_eq!(
            res_dark.fallback_reason,
            Some(SnapFallbackReason::UnfocusableScene)
        );
    }
}

// =============================================================================
// (vii) Default-off da1bbd41 byte-identity + CDAF-only/coarse-step + 1,500 fuzz
// =============================================================================

fn fnv1a(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Computes exact 64-bit FNV-1a transcript digests over default-off `BayesAfController` commands
/// and `1e-9`-quantized posterior summaries across all 8 camera profiles, operating modes, and
/// `FrameAfController` pre-S1 park (`include_cdaf_only = false` isolates the phase-assisted +
/// pre-S1 park stream verified bit-identical to unpatched `da1bbd41`; `include_cdaf_only = true`
/// additionally covers the CDAF-only outer-zone / `PhaseDetectSpec::None` stream after the `A8`
/// premature-`SnapFallback` and bounded flat-sky probe fixes; portable across `x86_64` glibc,
/// `ubuntu-latest` glibc, `armv7` musl QEMU Cortex-A7, `std` and `no_std` `libm`, debug/release).
fn default_off_da1bbd41_digests(include_cdaf_only: bool) -> (u64, u64) {
    let mut h_cmd: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h_post_q: u64 = 0xcbf2_9ce4_8422_2325;
    let q_1e9 = |v: f64| -> i64 { (v * 1e9).round() as i64 };
    for profile in profiles::ALL {
        for (m_idx, mode) in [
            OperatingMode::Balanced,
            OperatingMode::Strict,
            OperatingMode::LowPower,
        ]
        .into_iter()
        .enumerate()
        {
            let ap = if m_idx == 1 {
                (profile.lens.min_f_number * 2.0).min(profile.lens.max_f_number)
            } else {
                profile.lens.min_f_number
            };
            let stroke = profile.lens.normal_stroke_um();
            let z_true = (0.37 * stroke).max(40.0);
            let mut ctrl = BayesAfController::for_mode(profile, mode);
            let ctx = ControllerContext::new(profile)
                .with_aperture(ap)
                .with_operating_mode(mode);
            AfController::reset(&mut ctrl, &ctx);
            let mut plant = KpPlant::new(profile, 0.82 * stroke, MotorDir::Near);
            let use_pd = profile.phase_detect().is_present() && m_idx != 2;
            if !use_pd && !include_cdaf_only {
                continue;
            }

            for step in 0..12 {
                let cur_z = plant.opt_z_um();
                // Pure IEEE-754 rational Lorentzian (`+ - * /` only, zero host libc `f64::exp`)
                // so the bit-exact `f64::to_bits()` transcript digest against `da1bbd41` is
                // identical across glibc versions, musl, x86_64, armv7 Cortex-A7, and wasm32.
                let dz = cur_z - z_true;
                let s_hi = 14.0 * (ap / 2.8).max(0.7);
                let s_lo = s_hi * 2.45;
                let u_hi = dz / s_hi;
                let u_lo = dz / s_lo;
                let hi = 1.1 / (1.0 + 0.5 * u_hi * u_hi);
                let lo = (1.1 * 0.62) / (1.0 + 0.5 * u_lo * u_lo);
                let pdaf_zones = if use_pd {
                    vec![PdafZoneSample {
                        zone_id: 4,
                        in_pdaf_region: true,
                        phase_defocus_um: z_true - cur_z,
                        confidence: 0.86,
                        contrast_l: 18.0,
                        contrast_r: 17.5,
                        sigma_um: 6.5,
                        pkr: 2.4,
                        hv_ratio: 0.72,
                        clipped_fraction: 0.0,
                        roi_weight: 1.0,
                    }]
                } else {
                    Vec::new()
                };
                let obs = AfObservation {
                    timestamp_ms: step as f64 * 16.67,
                    commanded_pulse: plant.cmd_pulse,
                    motor_dir: plant.dir,
                    roi_norm: if use_pd { [0.5, 0.5] } else { [0.96, 0.92] },
                    pdaf_zones,
                    cdaf: CdafSample {
                        fv_hi: hi + 1e-3,
                        fv_lo: lo + 1e-3,
                        luma: 0.38,
                        noise_floor_est: 1e-3,
                        detail: None,
                    },
                    ev: 8.5 - (m_idx as f64) * 3.0,
                    iso: 400,
                    exposure_us: 10_000,
                    frame_dt_ms: 16.67,
                    coadded_frames: 1,
                    gyro_rad_s: [0.02, -0.01],
                    aperture_f: ap,
                    subject_hint: None,
                };
                let cmd = AfController::step(&mut ctrl, &obs);
                let s = ctrl.posterior_summary();
                for val in [
                    s.map_um,
                    s.local_mean_um,
                    s.local_sigma_um,
                    s.mass_in_crit,
                    s.mass_outside_fl,
                    s.peak_llr_nats,
                ] {
                    h_post_q = fnv1a(h_post_q, &q_1e9(val).to_le_bytes());
                }
                match cmd {
                    AfCommand::MoveTo {
                        target_pulse,
                        max_pps,
                        flyby,
                    } => {
                        h_cmd = fnv1a(h_cmd, &[1, u8::from(flyby)]);
                        h_cmd = fnv1a(h_cmd, &target_pulse.to_le_bytes());
                        h_cmd = fnv1a(h_cmd, &max_pps.to_le_bytes());
                    }
                    AfCommand::MoveVia {
                        via_pulse,
                        target_pulse,
                        max_pps,
                    } => {
                        h_cmd = fnv1a(h_cmd, &[2]);
                        h_cmd = fnv1a(h_cmd, &via_pulse.to_le_bytes());
                        h_cmd = fnv1a(h_cmd, &target_pulse.to_le_bytes());
                        h_cmd = fnv1a(h_cmd, &max_pps.to_le_bytes());
                    }
                    AfCommand::Capture { frames } => h_cmd = fnv1a(h_cmd, &[3, frames]),
                    AfCommand::Finish(st) => h_cmd = fnv1a(h_cmd, &[4, st as u8]),
                    AfCommand::MoveAndFinish {
                        via_pulse,
                        target_pulse,
                        max_pps,
                        status,
                    } => {
                        h_cmd = fnv1a(h_cmd, &[5, status as u8]);
                        h_cmd = fnv1a(h_cmd, &via_pulse.unwrap_or(i32::MIN).to_le_bytes());
                        h_cmd = fnv1a(h_cmd, &target_pulse.to_le_bytes());
                        h_cmd = fnv1a(h_cmd, &max_pps.to_le_bytes());
                    }
                }
                plant.apply_af_cmd(cmd);
                if matches!(cmd, AfCommand::Finish(_) | AfCommand::MoveAndFinish { .. }) {
                    break;
                }
            }
        }

        // Also check FrameAfController reset + pre-S1 park digest unchanged.
        let mut fctrl = BayesAfController::for_profile_alpha(profile, 0.55)
            .with_pre_s1_park(PreS1ParkMode::ExpectedTravel);
        FrameAfController::reset(&mut fctrl, &FrameControllerContext::wide_open(profile));
        let fs = fctrl.posterior_summary();
        h_post_q = fnv1a(h_post_q, &q_1e9(fs.map_um).to_le_bytes());
    }
    (h_cmd, h_post_q)
}

#[test]
fn stage_all_default_off_da1bbd41_byte_identity() {
    // Exact universal 64-bit FNV-1a transcript digests verified identical against unpatched
    // `da1bbd41` across `x86_64` glibc, `ubuntu-latest` glibc, `armv7-unknown-linux-musleabihf`
    // (QEMU Cortex-A7), `std` and `no_std` (`libm`), debug and release:
    // - `EXPECTED_CMD_DIGEST`: exact pulse/pps/flyby/frames/status command stream.
    // - `EXPECTED_POST_Q1E9_DIGEST`: all 6 posterior summary scalars + pre-S1 `map_um` at `1e-9`
    //   precision (immune to `<= 1 ULP` host libc `libm` variance across platforms/glibc versions).
    // 1. Phase-assisted + `FrameAfController` pre-S1 park stream: bit-identical to unpatched
    //    `da1bbd41` / `6c9db4d` (0-bit change across all PDAF profiles, modes, and pre-S1 park).
    const EXPECTED_PHASE_CMD_DIGEST: u64 = 0xdf37_f7d0_176c_e96a;
    const EXPECTED_PHASE_POST_Q1E9_DIGEST: u64 = 0x12af_d8b6_2c89_9244;
    let p1 = default_off_da1bbd41_digests(false);
    let p2 = default_off_da1bbd41_digests(false);
    assert_eq!(
        p1, p2,
        "phase-assisted BayesAfController must be deterministic"
    );
    assert_eq!(
        p1.0, EXPECTED_PHASE_CMD_DIGEST,
        "default-off phase+park BayesAfController command stream diverged from da1bbd41: got 0x{:016x}",
        p1.0
    );
    assert_eq!(
        p1.1, EXPECTED_PHASE_POST_Q1E9_DIGEST,
        "default-off phase+park BayesAfController posterior 1e-9 digest diverged from da1bbd41: got 0x{:016x}",
        p1.1
    );

    // 2. Full 24-episode stream (adding all CDAF-only outer-zone and `REF_COMPACT_CDAF` episodes
    //    after the `A8` premature frame-4/5 CDAF `SnapFallback` & bounded flat-sky probe fixes).
    const EXPECTED_CMD_DIGEST: u64 = 0x1e00_7820_e5de_3f7a;
    const EXPECTED_POST_Q1E9_DIGEST: u64 = 0x05f5_c7eb_6902_267b;

    let d1 = default_off_da1bbd41_digests(true);
    let d2 = default_off_da1bbd41_digests(true);
    assert_eq!(
        d1, d2,
        "default-off BayesAfController must be deterministic"
    );
    assert_eq!(
        d1.0, EXPECTED_CMD_DIGEST,
        "default-off BayesAfController command stream diverged from da1bbd41: got 0x{:016x}",
        d1.0
    );
    assert_eq!(
        d1.1, EXPECTED_POST_Q1E9_DIGEST,
        "default-off BayesAfController posterior 1e-9 digest diverged from da1bbd41: got 0x{:016x}",
        d1.1
    );
}

#[test]
fn stage_all_cdaf_only_zoom_coarse_step_and_1500_fuzzed_degenerate_sequences() {
    // 1. CDAF-only cameras (GR III CDAF-only, GR IIIx CDAF-only, REF_COMPACT_CDAF) + zoomed
    //    XC 15-45mm (15/28/45 mm) + adversarial coarse-step/heavy-backlash camera: closed-loop
    //    size-backup -> 2-frame masked blur -> 3-point masked contrast peak lock!
    let gr3_cdaf = RICOH_GR3.without_phase_detect();
    let gr3x_cdaf = RICOH_GR3X.without_phase_detect();
    let zoom_15 = FUJI_XT30III_XC15_45.with_zoom_mm(15.0).expect("15mm");
    let zoom_45 = FUJI_XT30III_XC15_45.with_zoom_mm(45.0).expect("45mm");
    let mut coarse_adv = REF_COMPACT_CDAF;
    coarse_adv.lens.image_plane_um_per_step = 42.0;
    coarse_adv.lens.actuator.pos_max_steps = 80;
    coarse_adv.lens.actuator.hard_max_steps = 85;
    coarse_adv.lens.actuator.infinity_pos_steps = 5;
    coarse_adv.lens.actuator.home_pos_steps = 10;
    coarse_adv.lens.image_plane_um_per_step = coarse_adv.lens.normal_stroke_um() / 75.0;
    coarse_adv.lens.actuator.backlash_steps = 18.0;
    coarse_adv.lens.actuator.max_velocity_sps = 700;
    coarse_adv.lens.actuator.scan_velocity_sps = 500;
    coarse_adv.lens.actuator.cold_max_velocity_sps = 450;
    for stage in &mut coarse_adv.lens.actuator.ramp_table {
        stage.velocity_sps = stage.velocity_sps.min(700);
    }
    assert!(coarse_adv.validate().is_ok());

    let mut sw = [0u8; 16];
    sw[5..11].fill(238);
    let mask4 = MaskWeights::from_grid(4, 4, &sw, &[0u8; 16]).expect("4x4");

    for prof in [
        &gr3_cdaf,
        &gr3x_cdaf,
        &REF_COMPACT_CDAF,
        &zoom_15,
        &zoom_45,
        &FUJI_XT30III,
        &coarse_adv,
    ] {
        let ap = prof.lens.min_f_number;
        let stroke = prof.lens.normal_stroke_um();
        let z_true = prof.lens.extension_um(1.7).clamp(80.0, 0.75 * stroke);
        let size_hint = SizeDistanceBackup::from_extension_um(z_true + 25.0, 75.0, 0.75);
        let mut ctrl = BayesAfController::for_profile_alpha(prof, 0.55);
        FrameAfController::reset(&mut ctrl, &FrameControllerContext::wide_open(prof));
        let mut fuser = CooperativeOpticalFuser::new(prof, Stage3FusionConfig::balanced());
        fuser.reset_episode(0.0, stroke);
        let mut plant = KpPlant::new(prof, 0.10 * stroke, MotorDir::Near);
        let mut locked = false;

        for step in 0..14 {
            let cur_z = plant.opt_z_um();
            let (hi, lo) = dual_band_fv(cur_z, z_true, 1.5, ap);
            let cells = [ContrastCellObs::isotropic(hi + 8e-4, lo + 8e-4, 0.4, 8e-4); 16];
            let mut inp = CooperativeFusionInput::empty(step as f64 * 16.7, cur_z, ap);
            inp.masked_contrast = Some((&mask4, &cells));
            if step == 0 {
                inp.size_backup = Some(size_hint);
            }
            let obs = minimal_obs(&plant, step as f64 * 16.7, ap, 8.5);
            let (cmd, _) = ctrl.step_masked_af_s(&mut fuser, &inp, &obs);
            plant.apply_af_cmd(cmd);
            if matches!(
                cmd,
                AfCommand::Finish(AfStatus::Locked)
                    | AfCommand::MoveAndFinish {
                        status: AfStatus::Locked,
                        ..
                    }
            ) {
                locked = true;
                break;
            }
        }
        assert!(locked, "{}: CDAF-only masked loop must lock", prof.id);
        let tol = prof
            .lens
            .half_dof_um(ap, prof.lens.coc_standard_um)
            .max(prof.nominal_um_per_step());
        assert!(
            (plant.opt_z_um() - z_true).abs() <= tol,
            "{}: CDAF-only lock err {:.1} > {tol:.1}",
            prof.id,
            (plant.opt_z_um() - z_true).abs()
        );
    }

    // 2. 1,500 deterministic fuzzed / NaN / Inf / inverted-bound / degenerate sequences across
    //    all 8 built-in profiles + coarse adversarial + unvalidated inverted-bound profile:
    //    0 panics, 0 NaN/Inf outputs, 0 travel/slew/duty (> 2.5%) violations!
    let mut inverted = RICOH_GR4;
    inverted.lens.min_f_number = 16.0;
    inverted.lens.max_f_number = 2.8;
    inverted.lens.coc_limit_um = f64::NAN;
    inverted.lens.image_plane_um_per_step = -0.0;
    inverted.lens.actuator.pos_min_steps = 300;
    inverted.lens.actuator.pos_max_steps = -10;

    let pool: [&CameraProfile; 10] = [
        &RICOH_GR4,
        &RICOH_GR3,
        &RICOH_GR3X,
        &FUJI_X100VI,
        &FUJI_XT30III,
        &FUJI_XT30III_XC15_45,
        &REF_FF_DUALPIXEL,
        &REF_COMPACT_CDAF,
        &coarse_adv,
        &inverted,
    ];

    let mut rng = Rng64::new(0xF022_7016_DA1B_BD41);
    for seq in 0..1_500usize {
        let prof = pool[seq % pool.len()];
        let act = prof.actuator();
        let (p_lo, p_hi) = if act.pos_min_steps <= act.pos_max_steps {
            (act.pos_min_steps, act.pos_max_steps)
        } else {
            (act.pos_max_steps, act.pos_min_steps)
        };
        let max_v = act.max_velocity_sps.max(1);

        let mode = match seq % 3 {
            0 => IdlePowerMode::ZeroIdleReturnHome,
            1 => IdlePowerMode::RaiseToShoot,
            _ => IdlePowerMode::ContinuousTrack,
        };
        let mut wcfg = WakeRestConfig::for_mode(mode);
        if seq % 7 == 0 {
            wcfg.max_duty_fraction = rng.fuzzed_f64(); // must still enforce <= 0.025!
            wcfg.return_home_dwell_ms = rng.fuzzed_f64();
            wcfg.raise_window_ms = rng.fuzzed_f64();
            wcfg.ambient_temp_c = Some(rng.fuzzed_f64());
        }
        let mut gate = WakeRestGate::new(prof, wcfg);
        let _ = gate.notify_shot_release(rng.fuzzed_f64(), rng.fuzzed_f64());
        gate.record_cpu_energy_uj(rng.fuzzed_f64());

        let mut scfg = Stage3FusionConfig::balanced();
        if seq % 11 == 0 {
            scfg.wide_bump_damping = rng.fuzzed_f64();
            scfg.max_secondary_peak_mass = rng.fuzzed_f64();
        }
        let mut fuser = CooperativeOpticalFuser::new(prof, scfg);
        fuser.reset_episode(rng.fuzzed_f64(), rng.fuzzed_f64());

        let mut acfg = ContinuousAfConfig::balanced();
        if seq % 9 == 0 {
            acfg.max_coast_ms = rng.fuzzed_f64();
            acfg.focus_limiter = FocusLimiter::CustomNearM(rng.fuzzed_f64());
            acfg.motion_enter_z = rng.fuzzed_f64();
            acfg.motion_exit_z = rng.fuzzed_f64();
        }
        let mut servo = ContinuousAfServo::new(prof, acfg);

        let mut pcfg = FullPressSnapConfig::balanced();
        if seq % 13 == 0 {
            pcfg.min_in_dof_confidence = rng.fuzzed_f64();
            pcfg.max_track_age_ms = rng.fuzzed_f64();
        }
        let snap = FullPressSnapResolver::new(pcfg);

        for step in 0..6 {
            let cmd_p = match rng.next_u64() % 8 {
                0 => i32::MIN,
                1 => i32::MAX,
                _ => p_lo.saturating_add((rng.next_u64() % 500) as i32),
            };
            let dir = if rng.next_u64() & 1 == 0 {
                MotorDir::Near
            } else {
                MotorDir::Far
            };
            let t_ms = if rng.next_u64().is_multiple_of(10) {
                rng.fuzzed_f64()
            } else {
                (step as f64) * 120.0
            };
            let ap = rng.fuzzed_f64();
            let status = match rng.next_u64() % 5 {
                0 => TrackStatus::Searching,
                1 => TrackStatus::Locked,
                2 => TrackStatus::CoastingOccluded,
                3 => TrackStatus::Reframed,
                _ => TrackStatus::Lost,
            };
            let tid = (rng.next_u64() % 4) as u32;

            // Fuzz Stage 1:
            let mut wobs = WakeRestObs::idle(
                t_ms,
                rng.fuzzed_f64(),
                cmd_p,
                dir,
                ap,
                [rng.fuzzed_f64(), rng.fuzzed_f64()],
            );
            wobs.pitch_from_horizon_rad = Some(rng.fuzzed_f64());
            wobs.walking_detected = (rng.next_u64() & 7) == 0;
            wobs.s1_pressed = (rng.next_u64() & 3) == 0;
            wobs.continuous_enabled = (rng.next_u64() & 1) == 0;
            wobs.ev = rng.fuzzed_f64();
            wobs.mean_luma = rng.fuzzed_f64();
            wobs.active_cpu_us = rng.fuzzed_f64();
            wobs.target = Some(WakeRestTarget {
                target_z_um: rng.fuzzed_f64(),
                dispersion_um: rng.fuzzed_f64(),
                quality: PreS1SceneQuality {
                    conf: rng.fuzzed_f64(),
                    p_bimodal: rng.fuzzed_f64(),
                    p_spec_lowt: rng.fuzzed_f64(),
                },
                is_direct_optical: (rng.next_u64() & 1) == 0,
            });
            let wout = gate.step(&wobs);
            assert!(
                wout.rolling_duty_fraction.is_finite()
                    && (0.0..=PRE_TRIGGER_MAX_DUTY + 1e-12).contains(&wout.rolling_duty_fraction)
            );
            assert!(wout.step_motor_energy_mj.is_finite() && wout.step_motor_energy_mj >= 0.0);
            assert!(wout.step_cpu_energy_mj.is_finite() && wout.step_cpu_energy_mj >= 0.0);
            if let Some(mc) = wout.motor_cmd {
                assert!((p_lo..=p_hi).contains(&mc.target_pulse));
                if let Some(v) = mc.via_pulse {
                    assert!((p_lo..=p_hi).contains(&v));
                }
                assert!((1..=max_v).contains(&mc.max_pps));
            }

            // Fuzz Stage 3:
            let rows = (rng.next_u64() % 6) as u8; // includes 0x0 and 1x1..5x5
            let cols = (rng.next_u64() % 6) as u8;
            let mut sw_b = [0u8; 32];
            let mut oi_b = [0u8; 32];
            let mut p_b = [PhaseCellObs::INVALID; 32];
            let mut c_b = [ContrastCellObs::isotropic(0.0, 0.0, 0.0, 0.0); 32];
            let cells_n = (rows as usize * cols as usize).min(25);
            for k in 0..cells_n {
                sw_b[k] = rng.next_u64() as u8;
                oi_b[k] = rng.next_u64() as u8;
                p_b[k] = PhaseCellObs {
                    defocus_um: rng.fuzzed_f64(),
                    sigma_um: rng.fuzzed_f64(),
                    confidence: rng.fuzzed_f64(),
                    pkr: rng.fuzzed_f64(),
                    hv_ratio: rng.fuzzed_f64(),
                    clipped_fraction: rng.fuzzed_f64(),
                    in_pdaf_region: (rng.next_u64() & 1) == 0,
                };
                c_b[k] = ContrastCellObs {
                    fv_hi_h: rng.fuzzed_f64(),
                    fv_hi_v: rng.fuzzed_f64(),
                    fv_lo_h: rng.fuzzed_f64(),
                    fv_lo_v: rng.fuzzed_f64(),
                    luma: rng.fuzzed_f64(),
                    noise_floor_hi: rng.fuzzed_f64(),
                    noise_floor_lo: rng.fuzzed_f64(),
                    clipped_fraction: rng.fuzzed_f64(),
                };
            }
            let mask =
                MaskWeights::from_grid(rows, cols, &sw_b, &oi_b).unwrap_or(MaskWeights::EMPTY);
            let mp = MultiPeakPhaseObs {
                peaks: core::array::from_fn(|_| {
                    PhasePeakCandidate::new(
                        rng.fuzzed_f64(),
                        rng.fuzzed_f64(),
                        rng.fuzzed_f64(),
                        rng.fuzzed_f64(),
                    )
                }),
                peak_count: (rng.next_u64() % 6) as u8, // includes out-of-range 4, 5
                peak_width_px: rng.fuzzed_f64(),
                wide_bump: (rng.next_u64() & 3) == 0,
                saturated: (rng.next_u64() & 3) == 0,
                hv_ratio: rng.fuzzed_f64(),
            };
            let cz: [CrossZonePhaseAnchor; 4] = core::array::from_fn(|_| {
                CrossZonePhaseAnchor::new(
                    rng.fuzzed_f64(),
                    rng.fuzzed_f64(),
                    rng.fuzzed_f64(),
                    rng.fuzzed_f64(),
                    rng.fuzzed_f64(),
                )
            });
            let sb = SizeDistanceBackup::from_extension_um(
                rng.fuzzed_f64(),
                rng.fuzzed_f64(),
                rng.fuzzed_f64(),
            );
            let finp = CooperativeFusionInput {
                timestamp_ms: t_ms,
                cur_z_um: rng.fuzzed_f64(),
                aperture_f: ap,
                seated_flank: ((rng.next_u64() % 3) as i8) - 1,
                gain_est: rng.fuzzed_f64(),
                gyro_omega_rad_s: rng.fuzzed_f64(),
                whip_pan: (rng.next_u64() & 7) == 0,
                track_status: status,
                track_id: tid,
                reframe_cosine: rng.fuzzed_f64(),
                masked_phase: Some((&mask, &p_b[..cells_n])),
                multi_peak: if rng.next_u64() & 1 == 0 {
                    Some(mp)
                } else {
                    None
                },
                masked_contrast: Some((&mask, &c_b[..cells_n])),
                cross_zone_anchors: &cz,
                size_backup: Some(sb),
                ev: rng.fuzzed_f64(),
            };
            let fout = fuser.fuse_frame(&finp);
            assert!(
                fout.target_z_um.is_finite()
                    && fout.command_z_um.is_finite()
                    && fout.sigma_um.is_finite()
                    && fout.in_dof_prob.is_finite()
                    && fout.false_lock_prob.is_finite()
                    && fout.secondary_peak_mass.is_finite()
            );
            if fout.source == FusionSource::SizeBackup || fout.needs_disambig_probe {
                assert!(!fout.lock_permitted);
            }

            // Fuzz Stage 4 AF-C:
            let aout = servo.step(&AfcFrameInput {
                timestamp_ms: t_ms,
                commanded_pulse: cmd_p,
                motor_dir: dir,
                aperture_f: ap,
                shutter_release_lag_ms: rng.fuzzed_f64(),
                macro_mode: (rng.next_u64() & 3) == 0,
                track_status: status,
                track_id: tid,
                gyro_rad_s: [rng.fuzzed_f64(), rng.fuzzed_f64()],
                whip_pan: (rng.next_u64() & 7) == 0,
                optical: Some(AfcOpticalObs {
                    z_meas_um: rng.fuzzed_f64(),
                    sigma_um: rng.fuzzed_f64(),
                    secondary_peak_mass: rng.fuzzed_f64(),
                    has_optical_support: (rng.next_u64() & 1) == 0,
                    wide_bump: (rng.next_u64() & 3) == 0,
                }),
            });
            assert!(
                aout.z_est_um.is_finite()
                    && aout.vz_est_um_s.is_finite()
                    && aout.predicted_shutter_z_um.is_finite()
                    && aout.sigma_z_um.is_finite()
                    && aout.predicted_sigma_um.is_finite()
                    && aout.in_dof_confidence.is_finite()
                    && aout.move_energy_mj.is_finite()
                    && aout.move_energy_mj >= 0.0
            );
            assert_cmd_in_bounds(aout.command, p_lo, p_hi, max_v);

            // Fuzz Stage 4 Full-Press Snap:
            let unfocusable = (rng.next_u64() & 7) == 0;
            let sout = snap.resolve(
                prof,
                &FullPressSnapInput {
                    timestamp_ms: t_ms,
                    commanded_pulse: cmd_p,
                    motor_dir: dir,
                    aperture_f: ap,
                    shutter_release_lag_ms: rng.fuzzed_f64(),
                    preset_snap_distance_m: if rng.next_u64() & 1 == 0 {
                        Some(rng.fuzzed_f64())
                    } else {
                        None
                    },
                    tracked: Some(TrackedSnapEstimate {
                        z_um: rng.fuzzed_f64(),
                        vz_um_s: rng.fuzzed_f64(),
                        sigma_z_um: rng.fuzzed_f64(),
                        sigma_vz_um_s: rng.fuzzed_f64(),
                        in_dof_prob: rng.fuzzed_f64(),
                        secondary_peak_mass: rng.fuzzed_f64(),
                        state_t_ms: rng.fuzzed_f64(),
                        last_optical_t_ms: rng.fuzzed_f64(),
                        track_status: status,
                        track_id: tid,
                        has_optical_support: (rng.next_u64() & 1) == 0,
                    }),
                    ev: rng.fuzzed_f64(),
                    scene_unfocusable: unfocusable,
                    gyro_rad_s: [rng.fuzzed_f64(), rng.fuzzed_f64()],
                    whip_pan: (rng.next_u64() & 7) == 0,
                    macro_mode: (rng.next_u64() & 3) == 0,
                    focus_limiter: FocusLimiter::CustomNearM(rng.fuzzed_f64()),
                },
            );
            assert!(
                sout.target_z_um.is_finite()
                    && sout.landing_z_um.is_finite()
                    && sout.in_dof_confidence.is_finite()
                    && sout.drive_time_ms.is_finite()
                    && sout.drive_time_ms >= 0.0
                    && sout.motor_energy_mj.is_finite()
                    && sout.motor_energy_mj >= 0.0
            );
            if unfocusable {
                assert_eq!(sout.status, AfStatus::SnapFallback);
            }
            assert_cmd_in_bounds(sout.command, p_lo, p_hi, max_v);
        }
        assert!(gate.ledger().total_energy_mj().is_finite());
        assert!(gate.ledger().peak_rolling_duty <= PRE_TRIGGER_MAX_DUTY + 1e-12);
    }
}

fn assert_cmd_in_bounds(cmd: AfCommand, p_lo: i32, p_hi: i32, max_v: u16) {
    match cmd {
        AfCommand::MoveTo {
            target_pulse,
            max_pps,
            ..
        } => {
            assert!((p_lo..=p_hi).contains(&target_pulse));
            assert!((1..=max_v).contains(&max_pps));
        }
        AfCommand::MoveVia {
            via_pulse,
            target_pulse,
            max_pps,
        } => {
            assert!((p_lo..=p_hi).contains(&via_pulse));
            assert!((p_lo..=p_hi).contains(&target_pulse));
            assert!((1..=max_v).contains(&max_pps));
        }
        AfCommand::MoveAndFinish {
            via_pulse,
            target_pulse,
            max_pps,
            ..
        } => {
            if let Some(v) = via_pulse {
                assert!((p_lo..=p_hi).contains(&v));
            }
            assert!((p_lo..=p_hi).contains(&target_pulse));
            assert!((1..=max_v).contains(&max_pps));
        }
        AfCommand::Capture { .. } | AfCommand::Finish(_) => {}
    }
}

#[test]
fn stage3_dim_ev_minus3_minus4_steady_dark_stack_handshake_flush_and_zero_false_lock() {
    let cfg = Stage3FusionConfig::balanced();
    let mut rng = Rng64::new(0xD1A1_E3E4_2026_7016);

    for profile in profiles::ALL {
        if !profile.phase_detect().is_present() {
            continue;
        }
        let stroke = profile.lens.normal_stroke_um();
        let ap = profile.lens.min_f_number;
        let r_crit = profile.lens.half_dof_um(ap, profile.lens.coc_limit_um);
        let z_true = (0.30 * stroke).clamp(80.0, stroke - 80.0);
        let cur_z = z_true - 0.35 * r_crit;

        // 1. Steady-hold EV -3.5: single noisy frame (`sigma = 1.28 * r_crit`) defers lock; 4-frame
        //    dark coadd halves sigma (`~0.64 * r_crit`) and permits green lock; hand-shake flushes.
        let mut fuser = CooperativeOpticalFuser::new(profile, cfg);
        fuser.reset_episode(0.0, stroke);
        let single_sig = (1.28 * r_crit).max(16.0);
        let mut sig1 = 0.0;
        let mut sig4 = 0.0;
        for f in 0..4u8 {
            let mp = MultiPeakPhaseObs::from_peaks(
                &[PhasePeakCandidate::new(
                    (z_true - cur_z) + 0.15 * r_crit * rng.normal(),
                    single_sig,
                    0.72,
                    0.92,
                )],
                2.6,
                false,
            );
            let mut inp = CooperativeFusionInput::empty(f64::from(f) * 33.3, cur_z, ap);
            inp.ev = -3.5;
            inp.gyro_omega_rad_s = 0.015;
            inp.multi_peak = Some(mp);
            inp.track_id = 19;
            inp.track_status = TrackStatus::Locked;
            let out = fuser.fuse_frame(&inp);
            assert_eq!(out.dark_stack_frames, f + 1);
            if f == 0 {
                sig1 = out.sigma_um;
                assert!(
                    !out.lock_permitted,
                    "{}: single noisy EV -3.5 frame should defer to dark stack",
                    profile.id.as_str()
                );
            }
            if f == 3 {
                sig4 = out.sigma_um;
                assert!(
                    out.lock_permitted,
                    "{}: 4-frame steady EV -3.5 stack must unlock green lock",
                    profile.id.as_str()
                );
                assert!((out.target_z_um - z_true).abs() <= r_crit);
            }
        }
        assert!(
            sig4 <= 0.56 * sig1,
            "{}: 4-frame dark stack must ~halve sigma ({sig4:.2} vs {sig1:.2})",
            profile.id.as_str()
        );

        if profile.imu().present {
            let shake_mp = MultiPeakPhaseObs::from_peaks(
                &[PhasePeakCandidate::new(
                    z_true - cur_z,
                    single_sig,
                    0.70,
                    0.90,
                )],
                2.6,
                false,
            );
            let mut inp = CooperativeFusionInput::empty(166.5, cur_z, ap);
            inp.ev = -3.5;
            inp.gyro_omega_rad_s = 0.35;
            inp.multi_peak = Some(shake_mp);
            inp.track_id = 19;
            inp.track_status = TrackStatus::Locked;
            let out_shake = fuser.fuse_frame(&inp);
            assert!(out_shake.dark_stack_frames <= 1);
        }

        // 2. Near-black EV -4.0 wide-uncertainty pure noise: 0 false green locks across 60 trials!
        for _ in 0..60 {
            fuser.reset_episode(0.0, stroke);
            let noisy_sig = (8.0 * r_crit).max(260.0);
            for f in 0..4u8 {
                let mp = MultiPeakPhaseObs::from_peaks(
                    &[PhasePeakCandidate::new(
                        noisy_sig * rng.normal(),
                        noisy_sig,
                        0.32,
                        0.80,
                    )],
                    4.5,
                    false,
                );
                let mut inp = CooperativeFusionInput::empty(f64::from(f) * 40.0, cur_z, ap);
                inp.ev = -4.0;
                inp.gyro_omega_rad_s = 0.01;
                inp.multi_peak = Some(mp);
                let out = fuser.fuse_frame(&inp);
                assert!(!out.lock_permitted);
            }
        }
    }
}

#[test]
fn stage3_outer37_three_tier_closed_loop_and_close_stripe_single_probe() {
    let cfg = Stage3FusionConfig::balanced();
    let mut sw = [0u8; 16];
    sw[5..11].fill(240);
    let mask4 = MaskWeights::from_grid(4, 4, &sw, &[0u8; 16]).expect("4x4");

    for profile in profiles::ALL {
        if !profile.phase_detect().is_present() {
            continue;
        }
        let stroke = profile.lens.normal_stroke_um();
        let ap = profile.lens.min_f_number;
        let r_crit = profile.lens.half_dof_um(ap, profile.lens.coc_limit_um);
        let r_std = profile.lens.half_dof_um(ap, profile.lens.coc_standard_um);
        let z_sub = profile.lens.extension_um(1.6).clamp(80.0, 0.70 * stroke);

        // Tier (a): Outer-37% eye/face borrowing contiguous inner-PDAF torso -> 1-2 move lock!
        let mut ctrl = BayesAfController::for_profile_alpha(profile, 0.55);
        FrameAfController::reset(&mut ctrl, &FrameControllerContext::wide_open(profile));
        let mut fuser = CooperativeOpticalFuser::new(profile, cfg);
        fuser.reset_episode(0.0, stroke);
        let mut plant = KpPlant::new(profile, (0.08 * stroke).max(20.0), MotorDir::Near);
        let mut locked_a = false;
        let mut moves_a = 0u32;
        for step in 0..8 {
            let cur_z = plant.opt_z_um();
            let anchors = [CrossZonePhaseAnchor {
                defocus_um: z_sub - cur_z,
                sigma_um: 4.5,
                same_object_conf: 0.90,
                depth_ratio: 1.0,
                angular_offset_rad: 0.04,
            }];
            let (hi, lo) = dual_band_fv(cur_z, z_sub, 1.5, ap);
            let ccells = [ContrastCellObs::isotropic(hi + 8e-4, lo + 8e-4, 0.4, 8e-4); 16];
            let obs = minimal_obs(&plant, step as f64 * 16.7, ap, 10.0);
            let mut finp = CooperativeFusionInput::empty(step as f64 * 16.7, cur_z, ap);
            finp.ev = 10.0;
            finp.masked_contrast = Some((&mask4, &ccells));
            finp.cross_zone_anchors = &anchors;
            finp.track_id = 55;
            finp.track_status = TrackStatus::Locked;
            let (cmd, _out) = ctrl.step_masked_af_s(&mut fuser, &finp, &obs);
            let st = match cmd {
                AfCommand::Finish(s) | AfCommand::MoveAndFinish { status: s, .. } => Some(s),
                _ => None,
            };
            if !matches!(cmd, AfCommand::Capture { .. } | AfCommand::Finish(_)) {
                moves_a += 1;
            }
            plant.apply_af_cmd(cmd);
            if st == Some(AfStatus::Locked) {
                locked_a = true;
                break;
            }
        }
        assert!(
            locked_a && moves_a <= 3,
            "{}: tier-a outer37 lock",
            profile.id.as_str()
        );
        assert!(
            (plant.opt_z_um() - z_sub).abs() <= r_std.max(profile.lens.image_plane_um_per_step)
        );

        // Tier (b): Center lock -> 16 deg focus-and-reframe into outer 37% -> 1-move cosine lock!
        fuser.reset_episode(0.0, stroke);
        assert!(fuser
            .reframe_memory_mut()
            .record_anchor(88, z_sub, 4.0, 100.0));
        let cos_theta = 16.0_f64.to_radians().cos();
        let f_mm = profile.lens.focal_length_mm;
        let d_sub = 1e-3 * f_mm + (f_mm * f_mm) / z_sub;
        let z_reframed = profile
            .lens
            .extension_um(d_sub * cos_theta)
            .clamp(0.0, stroke);
        FrameAfController::reset(&mut ctrl, &FrameControllerContext::wide_open(profile));
        let mut plant_b = KpPlant::new(profile, z_sub, MotorDir::Near);
        let obs_b = minimal_obs(&plant_b, 140.0, ap, 10.0);
        let mut finp_b = CooperativeFusionInput::empty(140.0, plant_b.opt_z_um(), ap);
        finp_b.ev = 10.0;
        finp_b.track_id = 88;
        finp_b.track_status = TrackStatus::Locked;
        finp_b.reframe_cosine = cos_theta;
        let (cmd_b, out_b) = ctrl.step_masked_af_s(&mut fuser, &finp_b, &obs_b);
        assert!(out_b.reframe_applied && out_b.lock_permitted);
        let st_b = match cmd_b {
            AfCommand::Finish(s) | AfCommand::MoveAndFinish { status: s, .. } => Some(s),
            _ => None,
        };
        plant_b.apply_af_cmd(cmd_b);
        assert_eq!(st_b, Some(AfStatus::Locked));
        assert!(
            (plant_b.opt_z_um() - z_reframed).abs()
                <= r_std.max(profile.lens.image_plane_um_per_step)
        );

        // Close-range 2-peak repeating stripes (inside DfD basin): single probe + direct lock!
        let za = (z_sub - 2.6 * r_crit).max(40.0);
        let zb = (z_sub + 2.6 * r_crit).min(stroke - 40.0);
        if zb - za >= 3.2 * r_crit {
            let mid = 0.5 * (za + zb);
            fuser.reset_episode(0.0, stroke);
            FrameAfController::reset(&mut ctrl, &FrameControllerContext::wide_open(profile));
            let mut plant_s = KpPlant::new(profile, mid, MotorDir::Near);
            let mut locked_s = false;
            let mut moves_s = 0u32;
            for step in 0..8 {
                let cz = plant_s.opt_z_um();
                let mp = MultiPeakPhaseObs::from_peaks(
                    &[
                        PhasePeakCandidate::new(za - cz, 4.5, 0.90, 0.90),
                        PhasePeakCandidate::new(zb - cz, 4.5, 0.89, 0.90),
                    ],
                    2.2,
                    false,
                );
                let (hi, lo) = dual_band_fv(cz, zb, 1.5, ap);
                let cc = [ContrastCellObs::isotropic(hi + 6e-4, lo + 6e-4, 0.4, 6e-4); 16];
                let obs_s = minimal_obs(&plant_s, step as f64 * 16.7, ap, 10.0);
                let mut finp_s = CooperativeFusionInput::empty(step as f64 * 16.7, cz, ap);
                finp_s.ev = 10.0;
                finp_s.masked_contrast = Some((&mask4, &cc));
                finp_s.multi_peak = Some(mp);
                let (cmd_s, out_s) = ctrl.step_masked_af_s(&mut fuser, &finp_s, &obs_s);
                if step == 0 {
                    assert!(out_s.needs_disambig_probe && !out_s.lock_permitted);
                }
                let st_s = match cmd_s {
                    AfCommand::Finish(s) | AfCommand::MoveAndFinish { status: s, .. } => Some(s),
                    _ => None,
                };
                if !matches!(cmd_s, AfCommand::Capture { .. } | AfCommand::Finish(_)) {
                    moves_s += 1;
                }
                plant_s.apply_af_cmd(cmd_s);
                if st_s == Some(AfStatus::Locked) {
                    locked_s = true;
                    break;
                }
            }
            assert!(
                locked_s && moves_s <= 3,
                "{}: close stripe should resolve in 1 probe + 1 lock (got {})",
                profile.id.as_str(),
                moves_s
            );
            assert!((plant_s.opt_z_um() - zb).abs() <= r_std);
        }
    }
}

#[test]
fn stage4_afc_approach_recede_reversal_dual_coords_extreme_bounds_and_stack_sizes() {
    // 1. Fixed-capacity `#![no_std]` zero-heap stack footprint checks.
    assert!(core::mem::size_of::<WakeRestGate>() <= 4_096);
    assert!(core::mem::size_of::<CooperativeOpticalFuser>() <= 4_096);
    assert!(core::mem::size_of::<ContinuousAfServo>() <= 4_096);
    assert!(core::mem::size_of::<FullPressSnapResolver>() <= 512);
    assert!(core::mem::size_of::<MaskWeights>() <= 1_024);

    // 2. Approach (+1.1 m/s) -> turn around -> recede (-1.0 m/s) across ALL 8 profiles, plus
    //    0-based generic `AfController::reset` coordinate binding check.
    let mut rng = Rng64::new(0xA4C1_2E5E_2026_7016);
    for profile in profiles::ALL {
        let ap = profile.lens.min_f_number;
        let lag = profile.body.shutter_lag_ms();
        let r_std = profile.lens.half_dof_um(ap, profile.lens.coc_standard_um);
        let mut servo = ContinuousAfServo::new(profile, ContinuousAfConfig::balanced());
        let mut ctrl = BayesAfController::for_profile_alpha(profile, 0.55);
        FrameAfController::reset(
            &mut ctrl,
            &FrameControllerContext::for_profile(profile, ap, lag),
        );
        let mut plant = KpPlant::new(profile, profile.lens.extension_um(2.5), MotorDir::Near);
        let dt = 1000.0 / 60.0;
        let mut recede_errs = Vec::new();
        for i in 0..96 {
            let t_ms = i as f64 * dt;
            let t_s = t_ms * 1e-3;
            let d_now = if t_s <= 0.8 {
                2.5 - 1.1 * t_s
            } else {
                1.62 + 1.0 * (t_s - 0.8)
            };
            let z_now = profile.lens.extension_um(d_now);
            let out = ctrl.step_continuous_af(
                &mut servo,
                &AfcFrameInput {
                    timestamp_ms: t_ms,
                    commanded_pulse: plant.cmd_pulse,
                    motor_dir: plant.dir,
                    aperture_f: ap,
                    shutter_release_lag_ms: lag,
                    macro_mode: false,
                    track_status: TrackStatus::Locked,
                    track_id: 303,
                    gyro_rad_s: [0.01, -0.01],
                    whip_pan: false,
                    optical: Some(AfcOpticalObs::sharp(z_now + 4.5 * rng.normal(), 6.0)),
                },
            );
            plant.apply_af_cmd(out.command);
            if i >= 66 {
                let t_sh = (t_ms + lag) * 1e-3;
                let z_sh = profile.lens.extension_um(1.62 + 1.0 * (t_sh - 0.8));
                recede_errs.push((plant.opt_z_um() - z_sh).abs());
            }
        }
        recede_errs.sort_by(|a, b| a.total_cmp(b));
        let med_rec = recede_errs[recede_errs.len() / 2];
        assert!(
            med_rec <= 1.25 * r_std,
            "{}: receding post-reversal median err {med_rec:.1} > 1.25*r_std {:.1}",
            profile.id.as_str(),
            1.25 * r_std
        );

        let mut gctrl = BayesAfController::for_profile_alpha(profile, 0.55);
        AfController::reset(&mut gctrl, &ControllerContext::new(profile));
        let mut gservo = ContinuousAfServo::new(profile, ContinuousAfConfig::balanced());
        let z_mid = profile.lens.extension_um(1.8);
        let gout = gctrl.step_continuous_af(
            &mut gservo,
            &AfcFrameInput {
                timestamp_ms: 0.0,
                commanded_pulse: 0,
                motor_dir: MotorDir::Near,
                aperture_f: ap,
                shutter_release_lag_ms: lag,
                macro_mode: false,
                track_status: TrackStatus::Locked,
                track_id: 9,
                gyro_rad_s: [0.0, 0.0],
                whip_pan: false,
                optical: Some(AfcOpticalObs::sharp(z_mid, 5.0)),
            },
        );
        assert!(gout.predicted_shutter_z_um.is_finite());
        if let AfCommand::MoveTo { target_pulse, .. } = gout.command {
            let expected = (z_mid / profile.nominal_um_per_step()).round() as i32;
            assert!(
                (target_pulse - expected).abs() <= 2,
                "{}: generic 0-based coords mismatch ({target_pulse} vs {expected})",
                profile.id.as_str()
            );
        }
    }

    // 3. Adversarial `f64::MAX / -f64::MAX / 1e300 / NaN`-config boundary sweep.
    let nan_cfg = Stage3FusionConfig {
        min_effective_cells_fine: f64::NAN,
        min_effective_cells_coarse: f64::INFINITY,
        min_weight_sum_fine: -1.0,
        min_size_backup_conf: 99.0,
        size_min_sigma_dof: f64::NAN,
        size_min_sigma_um: -50.0,
        max_reframe_age_ms: f64::NAN,
        whip_pan_rad_s: -1.0,
        wide_bump_damping: 999.0,
        max_secondary_peak_mass: -9.0,
        min_lock_in_dof_prob: 9.0,
        ..Stage3FusionConfig::balanced()
    };
    let sz = SizeDistanceBackup::from_extension_um(f64::MAX, f64::MAX, 1.0);
    if let Some((z, s, c)) = sz.effective(f64::MAX, f64::MAX, &nan_cfg) {
        assert!(z.is_finite() && s.is_finite() && c.is_finite());
    }
    let mut rf = ReframeMemory::new();
    assert!(!rf.record_anchor(1, f64::MAX, 5.0, 0.0));
    assert!(rf.record_anchor(1, 300.0, 5.0, 0.0));
    assert!(rf
        .project(&RICOH_GR4.lens, 1, 0.9, f64::MAX, f64::MAX, &nan_cfg)
        .is_none());
    let m4 = MaskWeights::from_grid(4, 4, &[255u8; 16], &[0u8; 16]).expect("m4");
    let huge_ph = [PhaseCellObs {
        defocus_um: 1e250,
        sigma_um: 1e250,
        confidence: 1.0,
        pkr: 1e250,
        hv_ratio: 1.0,
        clipped_fraction: 0.0,
        in_pdaf_region: true,
    }; 16];
    assert!(!reduce_masked_phase(&m4, &huge_ph, &nan_cfg).valid);
    let huge_ct = [ContrastCellObs {
        fv_hi_h: 1e250,
        fv_hi_v: 1e250,
        fv_lo_h: 1e250,
        fv_lo_v: 1e250,
        luma: 1e250,
        noise_floor_hi: 1e250,
        noise_floor_lo: 1e250,
        clipped_fraction: 0.0,
    }; 16];
    let c_bad = reduce_masked_contrast(&m4, &huge_ct, &nan_cfg);
    assert!(!c_bad.valid);
    let mut c_ok = c_bad;
    c_ok.valid = true;
    c_ok.status = MaskSupportStatus::Ok;
    c_ok.sig_hi = 1.0;
    c_ok.sig_lo = 1.0;
    c_ok.noise_sd_hi = 0.01;
    c_ok.noise_sd_lo = 0.01;
    c_ok.effective_cells = 8.0;
    assert!(
        estimate_two_frame_masked_dfd(-1e300, &c_ok, 1e300, &c_ok, f64::NAN, f64::MAX).is_none()
    );
    let cz = fuse_cross_zone_anchors(
        &RICOH_GR4.lens,
        f64::MAX,
        f64::MAX,
        &[CrossZonePhaseAnchor {
            defocus_um: f64::MAX,
            sigma_um: f64::MAX,
            same_object_conf: 1.0,
            depth_ratio: 1.0,
            angular_offset_rad: f64::MAX,
        }],
        false,
        Some((f64::MAX, f64::MAX)),
        &nan_cfg,
    );
    assert!(!cz.valid);
}

#[test]
fn r1_review_regressions_all_p1_p2_p3() {
    // --- P1-1: Close-range receding subject (`d0 = 0.8 m, +1.5 m/s` & `d0 = 1.0 m, +1.2 m/s`)
    //     has `dvz/dt = +2 vz^2 / z > 0` (decelerating toward 0, NEVER accelerating to -inf!)
    //     during both `350 ms` occlusion coast and optical-dropout `kalman_predict`. ---
    for &(d0, v_rec, tol_um) in &[(0.80_f64, 1.50_f64, 24.0_f64), (1.00, 1.20, 18.0)] {
        let profile = &RICOH_GR4;
        let ap = profile.lens.min_f_number;
        let lag = profile.body.shutter_lag_ms();
        let dt = 1000.0 / 60.0;
        let warm_frames = 24usize;
        let coast_frames = 21usize; // 350.0 ms

        for coast_mode in [true, false] {
            let mut servo = ContinuousAfServo::new(profile, ContinuousAfConfig::balanced());
            // Warm up on approaching-distance trajectory ending at `d0` on frame `warm_frames - 1`.
            let t_end_warm = (warm_frames - 1) as f64 * dt;
            let mut plant = KpPlant::new(
                profile,
                profile
                    .lens
                    .extension_um((d0 - v_rec * t_end_warm * 1e-3).max(0.42)),
                MotorDir::Near,
            );
            for i in 0..warm_frames {
                let t = i as f64 * dt;
                let d = (d0 - v_rec * (t_end_warm - t) * 1e-3).max(0.42);
                let z = profile.lens.extension_um(d);
                let out = servo.step(&AfcFrameInput {
                    timestamp_ms: t,
                    commanded_pulse: plant.cmd_pulse,
                    motor_dir: plant.dir,
                    aperture_f: ap,
                    shutter_release_lag_ms: lag,
                    macro_mode: false,
                    track_status: TrackStatus::Locked,
                    track_id: 71,
                    gyro_rad_s: [0.0, 0.0],
                    whip_pan: false,
                    optical: Some(AfcOpticalObs::sharp(z, 3.0)),
                });
                plant.apply_af_cmd(out.command);
            }
            let vz_at_d0 = servo.vz_est_um_s();
            assert!(
                vz_at_d0 < -250.0,
                "expected strong receding vz, got {vz_at_d0}"
            );

            // Propagate 21 frames (`350 ms`) via either `CoastingOccluded` (with intruding pole!)
            // or pure `kalman_predict` (`optical: None`).
            let pole_z = profile.lens.extension_um(0.45);
            for j in 1..=coast_frames {
                let t = t_end_warm + j as f64 * dt;
                let out = servo.step(&AfcFrameInput {
                    timestamp_ms: t,
                    commanded_pulse: plant.cmd_pulse,
                    motor_dir: plant.dir,
                    aperture_f: ap,
                    shutter_release_lag_ms: lag,
                    macro_mode: false,
                    track_status: if coast_mode {
                        TrackStatus::CoastingOccluded
                    } else {
                        TrackStatus::Locked
                    },
                    track_id: 71,
                    gyro_rad_s: [0.0, 0.0],
                    whip_pan: false,
                    optical: if coast_mode {
                        Some(AfcOpticalObs::sharp(pole_z, 3.0))
                    } else {
                        None
                    },
                });
                plant.apply_af_cmd(out.command);
            }
            let d_true = d0 + v_rec * (coast_frames as f64 * dt * 1e-3);
            let z_true = profile.lens.extension_um(d_true);
            let err = (servo.z_est_um() - z_true).abs();
            assert!(
                err <= tol_um,
                "P1-1 d0={d0} v={v_rec} coast={coast_mode}: z_est={:.1} vs z_true={z_true:.1} (err={err:.1} > {tol_um})",
                servo.z_est_um()
            );
            // Receding speed magnitude MUST shrink (`|vz(t+350ms)| < |vz(t0)|`, never accelerate!).
            assert!(
                servo.vz_est_um_s() <= 0.0 && servo.vz_est_um_s() > vz_at_d0,
                "P1-1 receding vz must decelerate toward 0: {} vs {vz_at_d0}",
                servo.vz_est_um_s()
            );
        }
    }

    // --- P1-2: `FullPressSnapResolver` MUST NOT double-apply velocity lead after `150 ms` of
    //     `CoastingOccluded` or `optical: None` frames (`state_t_ms > last_optical_t_ms`). ---
    for coast_mode in [true, false] {
        let profile = &RICOH_GR4;
        let ap = profile.lens.min_f_number;
        let lag = profile.body.shutter_lag_ms();
        let r_std = profile.lens.half_dof_um(ap, profile.lens.coc_standard_um);
        let dt = 1000.0 / 60.0;
        let mut cfg_s = FullPressSnapConfig::balanced();
        cfg_s.min_in_dof_confidence = 0.45; // ensure tracked snap branch is exercised after 150 ms coast
        let resolver = FullPressSnapResolver::new(cfg_s);
        let mut servo = ContinuousAfServo::new(profile, ContinuousAfConfig::balanced());
        let mut ctrl = BayesAfController::for_profile_alpha(profile, 0.55);
        FrameAfController::reset(
            &mut ctrl,
            &FrameControllerContext::for_profile(profile, ap, lag),
        );
        let mut plant = KpPlant::new(profile, profile.lens.extension_um(1.6), MotorDir::Near);
        let t_opt_end = 23.0 * dt;
        // Walker approaches at 1.5 m/s reaching `d = 1.0 m` at `t_opt_end + 150 ms`.
        let d_at = |t_ms: f64| -> f64 { 1.60 - 1.50 * (t_ms * 1e-3) };
        for i in 0..24 {
            let t = i as f64 * dt;
            let out = ctrl.step_continuous_af(
                &mut servo,
                &AfcFrameInput {
                    timestamp_ms: t,
                    commanded_pulse: plant.cmd_pulse,
                    motor_dir: plant.dir,
                    aperture_f: ap,
                    shutter_release_lag_ms: lag,
                    macro_mode: false,
                    track_status: TrackStatus::Locked,
                    track_id: 72,
                    gyro_rad_s: [0.0, 0.0],
                    whip_pan: false,
                    optical: Some(AfcOpticalObs::sharp(
                        profile.lens.extension_um(d_at(t)),
                        3.5,
                    )),
                },
            );
            plant.apply_af_cmd(out.command);
        }
        // 9 frames = 150.0 ms without optical updates (within `max_occluded_snap_ms = 180 ms`).
        let mut t_snap = t_opt_end;
        for j in 1..=9 {
            t_snap = t_opt_end + j as f64 * dt;
            let out = ctrl.step_continuous_af(
                &mut servo,
                &AfcFrameInput {
                    timestamp_ms: t_snap,
                    commanded_pulse: plant.cmd_pulse,
                    motor_dir: plant.dir,
                    aperture_f: ap,
                    shutter_release_lag_ms: lag,
                    macro_mode: false,
                    track_status: if coast_mode {
                        TrackStatus::CoastingOccluded
                    } else {
                        TrackStatus::Locked
                    },
                    track_id: 72,
                    gyro_rad_s: [0.0, 0.0],
                    whip_pan: false,
                    optical: None,
                },
            );
            plant.apply_af_cmd(out.command);
        }
        let est = servo.snap_estimate().expect("snap_estimate");
        assert!((est.state_t_ms - t_snap).abs() < 1e-6);
        assert!((est.last_optical_t_ms - t_opt_end).abs() < 1e-6);
        let snap_inp = FullPressSnapInput {
            timestamp_ms: t_snap,
            commanded_pulse: plant.cmd_pulse,
            motor_dir: plant.dir,
            aperture_f: ap,
            shutter_release_lag_ms: lag,
            preset_snap_distance_m: Some(2.5),
            tracked: Some(est),
            ev: 10.0,
            scene_unfocusable: false,
            gyro_rad_s: [0.0, 0.0],
            whip_pan: false,
            macro_mode: false,
            focus_limiter: FocusLimiter::Full,
        };
        let res = ctrl.resolve_full_press_snap(&resolver, None, &snap_inp);
        assert_eq!(res.kind, SnapDecisionKind::TrackedSubject);
        let z_shutter_true = profile
            .lens
            .extension_um(d_at(t_snap + res.drive_time_ms + lag));
        let snap_err = (res.landing_z_um - z_shutter_true).abs();
        assert!(
            snap_err <= 0.65 * r_std,
            "P1-2 coast={coast_mode}: double lead regression! landing={:.1} vs true={z_shutter_true:.1} (err={snap_err:.1}, r_std={r_std:.1})",
            res.landing_z_um
        );
        // Future `state_t_ms > timestamp_ms` or inverted `state_t_ms < last_optical_t_ms` -> StaleTrack.
        let mut bad_inp = snap_inp;
        bad_inp.tracked = Some(TrackedSnapEstimate {
            state_t_ms: t_snap + 5.0,
            ..est
        });
        assert_eq!(
            resolver.resolve(profile, &bad_inp).fallback_reason,
            Some(SnapFallbackReason::StaleTrack)
        );
        bad_inp.tracked = Some(TrackedSnapEstimate {
            state_t_ms: t_opt_end - 5.0,
            ..est
        });
        assert_eq!(
            resolver.resolve(profile, &bad_inp).fallback_reason,
            Some(SnapFallbackReason::StaleTrack)
        );
    }

    // --- P1-3: Sharp mislinked borrowed background anchor MUST NEVER override a verified local
    //     3-point masked contrast peak (Case C) OR same-track reframe memory (Case D). ---
    {
        let profile = &RICOH_GR4;
        let ap = profile.lens.min_f_number;
        let stroke = profile.lens.normal_stroke_um();
        let cfg = Stage3FusionConfig::balanced();
        let mut sw = [0u8; 16];
        sw[5..11].fill(240);
        let mask4 = MaskWeights::from_grid(4, 4, &sw, &[0u8; 16]).expect("4x4");
        let mut fuser = CooperativeOpticalFuser::new(profile, cfg);
        fuser.reset_episode(0.0, stroke);

        // Frame 0: seed a sharp mislinked background anchor at `z = 50 µm (sigma = 5 µm)` with
        // no contrast/reframe yet.
        let bg_anchor = [CrossZonePhaseAnchor {
            defocus_um: -200.0, // cur_z=250 -> z_bg = 50 µm
            sigma_um: 5.0,
            same_object_conf: 0.88,
            depth_ratio: 1.0,
            angular_offset_rad: 0.02,
        }];
        let mut i0 = CooperativeFusionInput::empty(0.0, 250.0, ap);
        i0.cross_zone_anchors = &bg_anchor;
        let o0 = fuser.fuse_frame(&i0);
        assert_eq!(o0.source, FusionSource::BorrowedInnerPhase);

        // Frames 1..=3: sweep a local 3-point masked contrast peak around `z_subj = 300 µm`
        // (`[260, 300, 340]`) while the sharp mislinked `50 µm` anchor keeps firing!
        let mut last_out = o0;
        for (k, &cz) in [260.0_f64, 300.0, 340.0].iter().enumerate() {
            let (hi, lo) = dual_band_fv(cz, 300.0, 1.5, ap);
            let cc = [ContrastCellObs::isotropic(hi + 6e-4, lo + 6e-4, 0.4, 6e-4); 16];
            let bg_k = [CrossZonePhaseAnchor {
                defocus_um: 50.0 - cz,
                sigma_um: 5.0,
                same_object_conf: 0.88,
                depth_ratio: 1.0,
                angular_offset_rad: 0.02,
            }];
            let mut ik = CooperativeFusionInput::empty((k + 1) as f64 * 16.7, cz, ap);
            ik.masked_contrast = Some((&mask4, &cc));
            ik.cross_zone_anchors = &bg_k;
            last_out = fuser.fuse_frame(&ik);
        }
        assert_eq!(last_out.source, FusionSource::MaskedContrastPeak);
        assert!(
            (last_out.target_z_um - 300.0).abs() <= 6.0,
            "P1-3 Case C: sharp mislinked borrow hijacked cdaf_peak! got {:.1}",
            last_out.target_z_um
        );
        assert!(
            !last_out.cross_zone.valid && last_out.cross_zone.rejected_outliers == 1,
            "P1-3: ref_for_cz must include cdaf_peak and reject background anchor"
        );

        // Case D: `reframe_ch` (`z = 300, sr ≈ 18`) vs sharp borderline/discrepant `borrowed_ch`
        // (`z = 232, sb = 5`, `u ≈ 3.4`): MUST preserve `reframe_ch` (`300 µm`), NEVER jump to `232`!
        fuser.reset_episode(0.0, stroke);
        assert!(fuser
            .reframe_memory_mut()
            .record_anchor(91, 300.0, 16.0, 0.0));
        let mut id = CooperativeFusionInput::empty(100.0, 280.0, ap);
        id.track_id = 91;
        id.track_status = TrackStatus::Locked;
        id.reframe_cosine = 1.0;
        id.cross_zone_anchors = &[CrossZonePhaseAnchor {
            defocus_um: 232.0 - 280.0,
            sigma_um: 5.0,
            same_object_conf: 0.88,
            depth_ratio: 1.0,
            angular_offset_rad: 0.01,
        }];
        let od = fuser.fuse_frame(&id);
        assert_eq!(od.source, FusionSource::ReframeMemory);
        assert!(
            (od.target_z_um - 300.0).abs() <= 2.0,
            "P1-3 Case D: sharp mislinked borrow overrode reframe_ch! got {:.1}",
            od.target_z_um
        );
    }

    // --- P2-1, P2-2, P2-3, P2-4: `ContinuousAfServo` edge cases ---
    {
        let profile = &RICOH_GR4;
        let ap = profile.lens.min_f_number;
        let mut servo = ContinuousAfServo::new(profile, ContinuousAfConfig::balanced());

        // P2-2: `Uninitialized` + `CoastingOccluded` with intruding optical obs MUST reject it!
        let o_uninit = servo.step(&AfcFrameInput {
            timestamp_ms: 0.0,
            commanded_pulse: 0,
            motor_dir: MotorDir::Near,
            aperture_f: ap,
            shutter_release_lag_ms: 20.0,
            macro_mode: false,
            track_status: TrackStatus::CoastingOccluded,
            track_id: 5,
            gyro_rad_s: [0.0, 0.0],
            whip_pan: false,
            optical: Some(AfcOpticalObs::sharp(950.0, 4.0)),
        });
        assert_eq!(o_uninit.state, AfcState::Uninitialized);
        assert_eq!(servo.stats().occluder_obs_rejected, 1);
        assert!(matches!(o_uninit.command, AfCommand::Capture { .. }));

        // P2-1: One-shot `post_coast_guard` rejects frame 1 residual spike, then accepts sustained
        // same-track closer subject on frame 2 (never stuck rejecting forever!).
        let _ = servo.step(&AfcFrameInput {
            timestamp_ms: 16.0,
            commanded_pulse: 0,
            motor_dir: MotorDir::Near,
            aperture_f: ap,
            shutter_release_lag_ms: 20.0,
            macro_mode: false,
            track_status: TrackStatus::Locked,
            track_id: 5,
            gyro_rad_s: [0.0, 0.0],
            whip_pan: false,
            optical: Some(AfcOpticalObs::sharp(200.0, 5.0)),
        });
        let _ = servo.step(&AfcFrameInput {
            timestamp_ms: 32.0,
            commanded_pulse: 0,
            motor_dir: MotorDir::Near,
            aperture_f: ap,
            shutter_release_lag_ms: 20.0,
            macro_mode: false,
            track_status: TrackStatus::CoastingOccluded,
            track_id: 5,
            gyro_rad_s: [0.0, 0.0],
            whip_pan: false,
            optical: Some(AfcOpticalObs::sharp(800.0, 5.0)),
        });
        let exit1 = servo.step(&AfcFrameInput {
            timestamp_ms: 48.0,
            commanded_pulse: 0,
            motor_dir: MotorDir::Near,
            aperture_f: ap,
            shutter_release_lag_ms: 20.0,
            macro_mode: false,
            track_status: TrackStatus::Locked,
            track_id: 5,
            gyro_rad_s: [0.0, 0.0],
            whip_pan: false,
            optical: Some(AfcOpticalObs::sharp(800.0, 5.0)),
        });
        assert!((exit1.z_est_um - 200.0).abs() < 5.0, "frame 1 guarded");
        let exit2 = servo.step(&AfcFrameInput {
            timestamp_ms: 64.0,
            commanded_pulse: 0,
            motor_dir: MotorDir::Near,
            aperture_f: ap,
            shutter_release_lag_ms: 20.0,
            macro_mode: false,
            track_status: TrackStatus::Locked,
            track_id: 5,
            gyro_rad_s: [0.0, 0.0],
            whip_pan: false,
            optical: Some(AfcOpticalObs::sharp(800.0, 5.0)),
        });
        assert_ne!(exit2.state, AfcState::CoastingOccluded);
        assert!(
            exit2.z_est_um > 200.0,
            "frame 2 must NOT stay stuck in guard"
        );

        // P2-3: `switched_track` with `optical: None` then new subject `z = 1200` on next frame
        // initializes directly at `1200` with zero bleed from previous track!
        let _ = servo.step(&AfcFrameInput {
            timestamp_ms: 80.0,
            commanded_pulse: 0,
            motor_dir: MotorDir::Near,
            aperture_f: ap,
            shutter_release_lag_ms: 20.0,
            macro_mode: false,
            track_status: TrackStatus::Locked,
            track_id: 99,
            gyro_rad_s: [0.0, 0.0],
            whip_pan: false,
            optical: None,
        });
        let sw_next = servo.step(&AfcFrameInput {
            timestamp_ms: 96.0,
            commanded_pulse: 0,
            motor_dir: MotorDir::Near,
            aperture_f: ap,
            shutter_release_lag_ms: 20.0,
            macro_mode: false,
            track_status: TrackStatus::Locked,
            track_id: 99,
            gyro_rad_s: [0.0, 0.0],
            whip_pan: false,
            optical: Some(AfcOpticalObs::sharp(1200.0, 5.0)),
        });
        assert!(
            (sw_next.z_est_um - 1200.0).abs() < 1e-6,
            "P2-3: new track bled from old state ({:.1})",
            sw_next.z_est_um
        );

        // P2-4: `focal_length_mm = 1e200` never produces NaN/Inf.
        let mut huge_f = RICOH_GR4;
        huge_f.lens.focal_length_mm = 1e200;
        let mut sf = ContinuousAfServo::new(&huge_f, ContinuousAfConfig::balanced());
        let of = sf.step(&AfcFrameInput {
            timestamp_ms: 0.0,
            commanded_pulse: 0,
            motor_dir: MotorDir::Near,
            aperture_f: 2.8,
            shutter_release_lag_ms: 20.0,
            macro_mode: false,
            track_status: TrackStatus::Locked,
            track_id: 1,
            gyro_rad_s: [0.0, 0.0],
            whip_pan: false,
            optical: Some(AfcOpticalObs::sharp(300.0, 5.0)),
        });
        assert!(of.z_est_um.is_finite() && of.predicted_shutter_z_um.is_finite());
    }

    // --- P2-5 & P3-4: `WakeRestGate` NaN gyro with `raise_whip_max < pan_gate`, partial-NaN cfg,
    //     and inverted-IMU `-pitch` lift -> `+pitch` lower re-arm. ---
    {
        let mut wcfg = WakeRestConfig::for_mode(IdlePowerMode::ContinuousTrack);
        wcfg.raise_whip_max_rad_s = 0.50;
        wcfg.pan_gate_rad_s = 5.0;
        let mut gate = WakeRestGate::new(&RICOH_GR4, wcfg);
        let mut obs = WakeRestObs::idle(100.0, 20.0, 0, MotorDir::Near, 2.8, [f64::NAN, 0.0]);
        obs.s1_pressed = true;
        obs.target = Some(WakeRestTarget::optical(800.0, 8.0, 0.95));
        let out = gate.step(&obs);
        assert_eq!(out.decision, WakeRestDecision::PanSleep);
        assert!(out.motor_cmd.is_none());

        // Partial-NaN config where `raise_lift_min_rad_s = 8.0` and `raise_whip_max_rad_s = NaN`:
        let mut pcfg = WakeRestConfig::for_mode(IdlePowerMode::RaiseToShoot);
        pcfg.raise_lift_min_rad_s = 8.0;
        pcfg.raise_whip_max_rad_s = f64::NAN;
        let scfg = pcfg.sanitized();
        assert!((scfg.raise_whip_max_rad_s - (scfg.raise_lift_min_rad_s + 0.1)).abs() < 1e-12);

        // Inverted-IMU (`-pitch` lift, `+pitch` lower) fires once, sleeps, and re-arms on `+pitch`!
        let mut rgate = WakeRestGate::new(
            &RICOH_GR4,
            WakeRestConfig::for_mode(IdlePowerMode::RaiseToShoot),
        );
        let mut t = 0.0;
        for _ in 0..16 {
            t += 30.0;
            let _ = rgate.step(&WakeRestObs::idle(
                t,
                30.0,
                0,
                MotorDir::Near,
                2.8,
                [0.0, -1.2],
            ));
        }
        let mut fired1 = false;
        for _ in 0..15 {
            t += 40.0;
            let mut ro = WakeRestObs::idle(t, 40.0, 0, MotorDir::Near, 2.8, [0.0, 0.01]);
            ro.target = Some(WakeRestTarget::optical(1_700.0, 6.0, 0.95));
            if rgate.step(&ro).motor_cmd.is_some() {
                fired1 = true;
            }
        }
        assert!(fired1);
        // Same-polarity `-pitch` must NOT set `saw_lowered`; opposite `+pitch` MUST re-arm!
        for _ in 0..6 {
            t += 40.0;
            let _ = rgate.step(&WakeRestObs::idle(
                t,
                40.0,
                0,
                MotorDir::Near,
                2.8,
                [0.0, 1.2],
            ));
        }
        for _ in 0..45 {
            t += 50.0;
            let _ = rgate.step(&WakeRestObs::idle(
                t,
                50.0,
                0,
                MotorDir::Near,
                2.8,
                [0.0, 0.01],
            ));
        }
        for _ in 0..16 {
            t += 30.0;
            let _ = rgate.step(&WakeRestObs::idle(
                t,
                30.0,
                0,
                MotorDir::Near,
                2.8,
                [0.0, -1.2],
            ));
        }
        let mut fired2 = false;
        for _ in 0..15 {
            t += 40.0;
            let mut ro = WakeRestObs::idle(t, 40.0, 0, MotorDir::Near, 2.8, [0.0, 0.01]);
            ro.target = Some(WakeRestTarget::optical(1_700.0, 6.0, 0.95));
            if rgate.step(&ro).motor_cmd.is_some() {
                fired2 = true;
            }
        }
        assert!(
            fired2,
            "P3-4: inverted-IMU +pitch lower must re-arm RaiseToShoot"
        );
    }

    // --- P2-6, P2-7, P2-8, P3-1, P3-2, P3-3: Stage-3 fusion & `step_masked_af_s` edges ---
    {
        let cfg = Stage3FusionConfig::balanced();
        let profile = &RICOH_GR4;
        let ap = profile.lens.min_f_number;
        let stroke = profile.lens.normal_stroke_um();

        // P2-6: Whip-pan flushes `size_ch` (and negative `gyro_omega_rad_s` flushes too), and
        // expired `ReframeMemory` clears `reframe_ch` cleanly!
        let mut fuser = CooperativeOpticalFuser::new(profile, cfg);
        fuser.reset_episode(0.0, stroke);
        let mut isz = CooperativeFusionInput::empty(0.0, 100.0, ap);
        isz.size_backup = Some(SizeDistanceBackup::from_extension_um(600.0, 90.0, 0.85));
        assert_eq!(fuser.fuse_frame(&isz).source, FusionSource::SizeBackup);
        let mut iwhip = CooperativeFusionInput::empty(16.0, 100.0, ap);
        iwhip.gyro_omega_rad_s = -2.5;
        let owhip = fuser.fuse_frame(&iwhip);
        assert_eq!(owhip.source, FusionSource::Uninformative);

        fuser.reset_episode(0.0, stroke);
        assert!(fuser
            .reframe_memory_mut()
            .record_anchor(44, 420.0, 5.0, 0.0));
        let mut ir1 = CooperativeFusionInput::empty(50.0, 100.0, ap);
        ir1.track_id = 44;
        ir1.track_status = TrackStatus::Reframed;
        ir1.reframe_cosine = 0.96;
        assert_eq!(fuser.fuse_frame(&ir1).source, FusionSource::ReframeMemory);
        let mut ir_exp = ir1;
        ir_exp.timestamp_ms = cfg.max_reframe_age_ms + 500.0;
        assert_eq!(
            fuser.fuse_frame(&ir_exp).source,
            FusionSource::Uninformative,
            "P2-6b: expired reframe_ch must clear to None"
        );

        // P2-7: (a) `anchor_sigma_um = f64::MAX`, (b) `noise_floor = f64::MAX`, (c) `sig_hi = NaN`
        // & `stroke_um = NaN/MAX`, (d) `resolve_multi_peak_phase` with huge `cur_z_um` & `NaN` sd.
        let mut rfm = ReframeMemory::new();
        assert!(rfm.record_anchor(7, 350.0, f64::MAX, 0.0));
        let prj = rfm
            .project(&profile.lens, 7, 0.95, 10.0, stroke, &cfg)
            .expect("clamped finite anchor sigma");
        assert!(prj.z_proj_um.is_finite() && prj.sigma_um.is_finite());

        let m4 = MaskWeights::from_grid(4, 4, &[255u8; 16], &[0u8; 16]).expect("m4");
        let max_nf = [ContrastCellObs {
            fv_hi_h: 0.5,
            fv_hi_v: 0.5,
            fv_lo_h: 0.5,
            fv_lo_v: 0.5,
            luma: 0.4,
            noise_floor_hi: f64::MAX,
            noise_floor_lo: f64::MAX,
            clipped_fraction: 0.0,
        }; 16];
        let cr_nf = reduce_masked_contrast(&m4, &max_nf, &cfg);
        assert!(cr_nf.noise_sd_hi.is_finite() && cr_nf.noise_sd_lo.is_finite());

        let mut c_nan1 = cr_nf;
        c_nan1.valid = true;
        c_nan1.sig_hi = f64::NAN;
        c_nan1.sig_lo = f64::NAN;
        c_nan1.noise_sd_hi = 0.01;
        c_nan1.noise_sd_lo = 0.01;
        let mut c_nan2 = c_nan1;
        c_nan2.sig_hi = 2.0;
        assert!(
            estimate_two_frame_masked_dfd(100.0, &c_nan1, 180.0, &c_nan2, 2.8, stroke).is_none()
        );
        c_nan1.sig_hi = 1.0;
        assert!(
            estimate_two_frame_masked_dfd(100.0, &c_nan1, 180.0, &c_nan2, 2.8, f64::INFINITY)
                .is_none()
        );

        // P3-2 + P2-7d + P3-3: `MultiPeakContext::default().gain_est == 0.0` acts as `1.0`,
        // `contrast_trend` with `sd = NaN` is ignored safely, and `cur_z_um = 1e200` is invalid.
        let mp1 = MultiPeakPhaseObs::from_peaks(
            &[PhasePeakCandidate::new(120.0, 5.0, 0.9, 1.0)],
            2.0,
            false,
        );
        let res_def = resolve_multi_peak_phase(
            &mp1,
            &MultiPeakContext {
                cur_z_um: 200.0,
                z_min_um: 0.0,
                z_max_um: 2_000.0,
                r_crit_um: 20.0,
                contrast_trend: Some((150.0, 0.5, 200.0, 0.9, f64::NAN)),
                ..MultiPeakContext::default()
            },
            &cfg,
        );
        assert!(res_def.valid && (res_def.selected_z_um - 320.0).abs() < 1e-9);
        assert!(
            !resolve_multi_peak_phase(
                &mp1,
                &MultiPeakContext {
                    cur_z_um: 1e200,
                    z_min_um: 0.0,
                    z_max_um: 2_000.0,
                    r_crit_um: 20.0,
                    ..MultiPeakContext::default()
                },
                &cfg,
            )
            .valid
        );

        // P3-1: Exact `depth_ratio = 2.0` Jacobian is `~0.50` (NOT `0.25`!).
        let mut rf2 = ReframeMemory::new();
        assert!(rf2.record_anchor(3, 200.0, 20.0, 0.0));
        let mut zero_parallax = cfg;
        zero_parallax.reframe_parallax_frac = 0.001;
        let p2 = rf2
            .project(&profile.lens, 3, 2.0, 0.0, stroke, &zero_parallax)
            .expect("depth_ratio=2");
        assert!(
            (p2.sigma_um - 10.0).abs() <= 0.6,
            "P3-1: expected ~10.0 um (0.50 * 20), got {:.2}",
            p2.sigma_um
        );

        // P3-3: `Uninformative` output unconditionally preserves `cross_zone.rejected_outliers`!
        let mut fuser2 = CooperativeOpticalFuser::new(profile, cfg);
        fuser2.reset_episode(0.0, stroke);
        let bg50 = [CrossZonePhaseAnchor {
            defocus_um: -250.0, // cur_z=300 -> z = 50 µm
            sigma_um: 5.0,
            same_object_conf: 0.85,
            depth_ratio: 1.0,
            angular_offset_rad: 0.0,
        }];
        // Establish 3-point CDAF peak at `300` (`[260, 300, 340]`) with low SNR so `dfd` stays
        // `None`, refuting a seeded `50 µm` borrowed anchor:
        let mut k0 = CooperativeFusionInput::empty(0.0, 300.0, ap);
        k0.cross_zone_anchors = &bg50;
        let _ = fuser2.fuse_frame(&k0);
        for (idx, &(cz, pk)) in [(260.0, 0.0005), (300.0, 0.015), (340.0, 0.0005)]
            .iter()
            .enumerate()
        {
            let cc = [ContrastCellObs::isotropic(pk, pk, 0.35, 0.001); 16];
            let mut ik = CooperativeFusionInput::empty((idx + 1) as f64 * 16.0, cz, ap);
            ik.masked_contrast = Some((&m4, &cc));
            let _ = fuser2.fuse_frame(&ik);
        }
        // Now collapse the `300` node (`cdaf_peak` becomes `None`, `dfd_ch` still `None`,
        // `refuted_borrowed_z == Some(50.0)`) and pass `bg50` -> `Uninformative` with
        // `cross_zone.rejected_outliers == 1` preserved!
        let c_zero = [ContrastCellObs::isotropic(0.0, 0.0, 0.35, 0.01); 16];
        for t_c in [64.0, 80.0, 90.0, 93.0] {
            let mut sc = CooperativeFusionInput::empty(t_c, 300.0, ap);
            sc.masked_contrast = Some((&m4, &c_zero));
            let _ = fuser2.fuse_frame(&sc);
        }
        let mut s_refute = CooperativeFusionInput::empty(96.0, 300.0, ap);
        s_refute.masked_contrast = Some((&m4, &c_zero));
        s_refute.cross_zone_anchors = &bg50;
        let orej = fuser2.fuse_frame(&s_refute);
        assert_eq!(orej.source, FusionSource::Uninformative);
        assert!(!orej.cross_zone.valid);
        assert_eq!(orej.cross_zone.rejected_outliers, 1);

        // P2-8: Dim EV -2.0 + gyro handshake (`0.35 rad/s`) in `step_masked_af_s` MUST NOT spin on
        // `Capture { frames: 1 }` waiting for a dark stack that handshake resets every frame!
        let mut ctrl = BayesAfController::for_profile_alpha(profile, 0.55);
        FrameAfController::reset(&mut ctrl, &FrameControllerContext::wide_open(profile));
        fuser.reset_episode(0.0, stroke);
        let plant = KpPlant::new(profile, 300.0, MotorDir::Near);
        let (hi, lo) = dual_band_fv(300.0, 310.0, 1.0, ap);
        let cc = [ContrastCellObs::isotropic(hi + 8e-4, lo + 8e-4, 0.25, 8e-4); 16];
        let mut idim = CooperativeFusionInput::empty(0.0, plant.opt_z_um(), ap);
        idim.ev = -2.0;
        idim.gyro_omega_rad_s = 0.35; // handshake > GYRO_PAN_GATE_RAD_S
        idim.multi_peak = Some(MultiPeakPhaseObs::from_peaks(
            &[PhasePeakCandidate::new(2.0, 45.0, 0.65, 1.0)],
            2.6,
            false,
        ));
        idim.masked_contrast = Some((&m4, &cc));
        let obs = minimal_obs(&plant, 0.0, ap, -2.0);
        let (cmd_dim, out_dim) = ctrl.step_masked_af_s(&mut fuser, &idim, &obs);
        assert_eq!(out_dim.dark_stack_frames, 1);
        assert!(
            !matches!(cmd_dim, AfCommand::Capture { .. }),
            "P2-8: handshake in dim light must not spin on Capture waiting for dark stack"
        );
    }
}

#[test]
fn thermal_governor_caps_sustained_240hz_slew_duty_and_chunks_cold_hops() {
    use gr_af_core::profiles::PANASONIC_GM1_12_32_TELE;

    let prof = &PANASONIC_GM1_12_32_TELE;
    let ap = prof.lens.min_f_number;
    let dt_ms = 1_000.0 / 240.0;
    let win_frames = 480usize; // 2.0 s at 240 Hz

    for temp_c in [22.0_f64, -5.0_f64] {
        let cfg = ContinuousAfConfig {
            ambient_temp_c: Some(temp_c),
            ..ContinuousAfConfig::default()
        };
        let mut servo = ContinuousAfServo::new(prof, cfg);
        let mut pulse = 0i32;
        let mut dir = MotorDir::Near;
        let mut goal: Option<(i32, u16)> = None;
        let mut via_goal: Option<i32> = None;
        let mut frac = 0.0_f64;
        let mut active_hist = Vec::with_capacity(1_680);
        let mut max_single_cmd_ms = 0.0_f64;
        let mut moves = 0u32;

        // 7.0 s of adversarial full-stroke target flips forcing continuous motor demand.
        for f in 0..1_680usize {
            let t_ms = f as f64 * dt_ms;
            let mut active_ms = 0.0_f64;
            if let Some((tgt, pps)) = goal {
                let stop = via_goal.unwrap_or(tgt);
                if stop != pulse {
                    let rate = f64::from(pps) * 1e-3;
                    let rem_steps = f64::from(stop.abs_diff(pulse)) - frac;
                    let cap_steps = rate * dt_ms;
                    dir = if stop > pulse {
                        MotorDir::Near
                    } else {
                        MotorDir::Far
                    };
                    if cap_steps >= rem_steps {
                        active_ms = (rem_steps / rate).clamp(0.0, dt_ms);
                        pulse = stop;
                        frac = 0.0;
                        if via_goal.take().is_none() {
                            goal = None;
                        }
                    } else {
                        active_ms = dt_ms;
                        let tot = frac + cap_steps;
                        let whole = tot.floor() as i32;
                        frac = tot - f64::from(whole);
                        pulse += if stop > pulse { whole } else { -whole };
                    }
                } else if via_goal.take().is_none() {
                    goal = None;
                }
            }
            active_hist.push(active_ms);

            // Switch track IDs whenever idle to demand another extreme full-stroke slew.
            let tid = if goal.is_none() {
                (f as u32) + 1
            } else {
                servo.active_track_id().max(1)
            };
            let z_want = if pulse < 1_000 { 3_800.0 } else { 50.0 };
            let out = servo.step(&AfcFrameInput {
                timestamp_ms: t_ms,
                commanded_pulse: pulse,
                motor_dir: dir,
                aperture_f: ap,
                shutter_release_lag_ms: dt_ms,
                macro_mode: true,
                track_status: TrackStatus::Locked,
                track_id: tid,
                gyro_rad_s: [0.0, 0.0],
                whip_pan: false,
                optical: goal.is_none().then_some(AfcOpticalObs {
                    z_meas_um: z_want,
                    sigma_um: 3.0,
                    secondary_peak_mass: 0.0,
                    has_optical_support: true,
                    wide_bump: false,
                }),
            });
            match out.command {
                AfCommand::MoveTo {
                    target_pulse,
                    max_pps,
                    ..
                } => {
                    assert!(max_pps <= prof.actuator().max_velocity_at_temp_sps(Some(temp_c)));
                    let cmd_ms =
                        f64::from(target_pulse.abs_diff(pulse)) / (f64::from(max_pps) * 1e-3);
                    max_single_cmd_ms = max_single_cmd_ms.max(cmd_ms);
                    via_goal = None;
                    goal = Some((target_pulse, max_pps));
                    frac = 0.0;
                    moves += 1;
                }
                AfCommand::MoveVia {
                    via_pulse,
                    target_pulse,
                    max_pps,
                } => {
                    assert!(max_pps <= prof.actuator().max_velocity_at_temp_sps(Some(temp_c)));
                    let steps = via_pulse.abs_diff(pulse) + target_pulse.abs_diff(via_pulse);
                    let cmd_ms = f64::from(steps) / (f64::from(max_pps) * 1e-3);
                    max_single_cmd_ms = max_single_cmd_ms.max(cmd_ms);
                    via_goal = Some(via_pulse);
                    goal = Some((target_pulse, max_pps));
                    frac = 0.0;
                    moves += 1;
                }
                _ => {}
            }
        }

        let mut max_duty = 0.0_f64;
        for w in active_hist.windows(win_frames) {
            let sum: f64 = w.iter().sum();
            max_duty = max_duty.max(sum / 2_000.0);
        }
        assert!(
            moves >= 4,
            "temp={temp_c}: servo must keep resuming after cooling (moves={moves})"
        );
        assert!(
            max_duty <= 0.80,
            "temp={temp_c}: rolling 2.0 s thermal duty {max_duty:.3} exceeded 0.80"
        );
        assert!(
            max_single_cmd_ms <= 1_105.0,
            "temp={temp_c}: single move {max_single_cmd_ms:.1} ms exceeded 1100 ms chunk cap"
        );
    }
}

#[test]
fn cdaf_symmetric_straddle_locks_without_ping_pong() {
    use gr_af_core::AfcContrastObs;

    let prof = &REF_COMPACT_CDAF;
    let ap = prof.lens.min_f_number;
    let ups = prof.nominal_um_per_step();
    let mut servo = ContinuousAfServo::new(prof, ContinuousAfConfig::default());
    let r_crit = prof
        .lens
        .half_dof_um(ap, prof.lens.coc_limit_um)
        .max(ups * 2.0);
    let step = (2.0 * r_crit).max(3.0 * ups);
    // Symmetric 4-point straddle around z_true = 200 um: the two inner points sit identically
    // tied at ±0.5 * step (zero adjacent drop between them), flanked by steep outer shoulders.
    let z_true = 200.0;
    let poses_um = [
        z_true - 1.5 * step,
        z_true - 0.5 * step,
        z_true + 0.5 * step,
        z_true + 1.5 * step,
    ];
    let mut locked = false;
    for (i, &z) in poses_um.iter().enumerate() {
        let pulse = (z / ups).round() as i32;
        let dz = z - z_true;
        let fv_hi = 0.002 + 0.50 / (1.0 + (dz / (0.8 * step)).powi(2));
        let fv_lo = 0.002 + 0.60 / (1.0 + (dz / (2.5 * step)).powi(2));
        let out = servo.step_with_contrast(
            &AfcFrameInput {
                timestamp_ms: i as f64 * 20.0,
                commanded_pulse: pulse,
                motor_dir: MotorDir::Near,
                aperture_f: ap,
                shutter_release_lag_ms: 16.0,
                macro_mode: false,
                track_status: TrackStatus::Locked,
                track_id: 1,
                gyro_rad_s: [0.0, 0.0],
                whip_pan: false,
                optical: None,
            },
            Some(AfcContrastObs {
                fv_hi,
                fv_lo,
                noise_floor_hi: 0.002,
                noise_floor_lo: 0.002,
                effective_cells: 16.0,
                disambig_probe_z_um: None,
            }),
        );
        if out.state == AfcState::StationaryHold {
            locked = true;
            assert!(
                (out.z_est_um - z_true).abs() < 25.0,
                "symmetric straddle locked far from crest: z_est={:.1}",
                out.z_est_um
            );
        }
    }
    assert!(
        locked,
        "symmetric 4-point straddle must lock via outer confirmed shoulders"
    );
}

#[test]
fn mask_reweights_spatial_bimodal_peaks_and_preserves_periodic_stripes() {
    let prof = &FUJI_XT30III;
    let ap = prof.lens.min_f_number;
    let cfg = Stage3FusionConfig::default();
    let lens_z = 580.0; // currently sitting on a foreground fence slat at 580 um

    // 4x4 grid: 4 cells on sharp in-focus fence slat (dz=0, sigma=1.5, low mask weight),
    // 12 cells on defocused subject behind fence (dz=-360 -> z=220 um, sigma=12.0, high mask weight).
    let mut cells = [PhaseCellObs::INVALID; 16];
    let mut sw_subj = [242u8; 16];
    let mut sw_near = [12u8; 16];
    let oi = [0u8; 16];
    for i in 0..16 {
        if i < 4 {
            let mut c = PhaseCellObs::new(0.0, 1.5, 0.92);
            c.pkr = 4.0;
            cells[i] = c;
            sw_subj[i] = 12;
            sw_near[i] = 242;
        } else {
            let mut c = PhaseCellObs::new(-360.0, 12.0, 0.80);
            c.pkr = 3.5;
            cells[i] = c;
        }
    }
    let mask_subj = MaskWeights::from_grid(4, 4, &sw_subj, &oi).expect("valid 4x4");
    let mask_near = MaskWeights::from_grid(4, 4, &sw_near, &oi).expect("valid 4x4");
    // Unmasked bimodal input slightly favoring the sharp near fence peak.
    let mp = MultiPeakPhaseObs::from_peaks(
        &[
            PhasePeakCandidate::new(0.0, 2.0, 0.60, 0.8),
            PhasePeakCandidate::new(-360.0, 10.0, 0.40, 0.8),
        ],
        3.5,
        false,
    );

    let mut f_subj = CooperativeOpticalFuser::new(prof, cfg);
    let mut inp = CooperativeFusionInput::empty(0.0, lens_z, ap);
    inp.track_status = TrackStatus::Locked;
    inp.track_id = 1;
    inp.masked_phase = Some((&mask_subj, &cells));
    inp.multi_peak = Some(mp);
    let out_subj = f_subj.fuse_frame(&inp);
    assert!(
        (out_subj.target_z_um - 220.0).abs() < 20.0 && out_subj.secondary_peak_mass < 0.05,
        "masked subject behind fence must win: z={:.1} sec={:.3}",
        out_subj.target_z_um,
        out_subj.secondary_peak_mass
    );

    // Intentional near-foreground mask flips cleanly to the near plane (580 um).
    let mut f_near = CooperativeOpticalFuser::new(prof, cfg);
    inp.masked_phase = Some((&mask_near, &cells));
    let out_near = f_near.fuse_frame(&inp);
    assert!(
        (out_near.target_z_um - 580.0).abs() < 20.0 && out_near.secondary_peak_mass < 0.05,
        "masked near-foreground target must win: z={:.1} sec={:.3}",
        out_near.target_z_um,
        out_near.secondary_peak_mass
    );

    // Low-PKR periodic stripes (pkr < 1.25) must NOT be collapsed by spatial mask reweighting.
    let mut stripe_cells = cells;
    for c in &mut stripe_cells {
        c.pkr = 1.08;
    }
    let mp_eq = MultiPeakPhaseObs::from_peaks(
        &[
            PhasePeakCandidate::new(0.0, 4.0, 0.52, 0.9),
            PhasePeakCandidate::new(-240.0, 4.0, 0.48, 0.9),
        ],
        1.08,
        false,
    );
    let mut f_stripe = CooperativeOpticalFuser::new(prof, cfg);
    inp.masked_phase = Some((&mask_subj, &stripe_cells));
    inp.multi_peak = Some(mp_eq);
    let out_stripe = f_stripe.fuse_frame(&inp);
    assert!(
        out_stripe.secondary_peak_mass > 0.25,
        "low-PKR periodic stripe ambiguity must be preserved: sec={:.3}",
        out_stripe.secondary_peak_mass
    );

    // Unbiased mask-area median: 12 defocused subject cells beat 4 sharp in-focus fence cells
    // even when both share moderate mask weight (no 1/sigma^2 capture trap).
    let sw_eq = [204u8; 16];
    let mask_eq = MaskWeights::from_grid(4, 4, &sw_eq, &oi).expect("valid 4x4");
    let red = reduce_masked_phase(&mask_eq, &cells, &cfg);
    assert!(
        red.valid && (red.defocus_um - (-360.0)).abs() < 15.0,
        "mask-area median must reject minority sharp slat: valid={} d={:.1}",
        red.valid,
        red.defocus_um
    );
}

#[test]
fn track_acquisition_flushes_stale_searching_lock_and_spottap_accepts_defocused_phase() {
    use gr_af_core::RoiPriority;

    // (a) Acquiring tid=1 from untracked Searching (tid=0) flushes a stale fence-plane lock.
    let prof = &FUJI_XT30III;
    let ap = prof.lens.min_f_number;
    let mut fuser = CooperativeOpticalFuser::new(prof, Stage3FusionConfig::default());
    for k in 0..3 {
        let mut s = CooperativeFusionInput::empty(k as f64 * 16.0, 580.0, ap);
        s.track_status = TrackStatus::Searching;
        s.track_id = 0;
        s.multi_peak = Some(MultiPeakPhaseObs::from_peaks(
            &[PhasePeakCandidate::new(0.0, 1.5, 0.9, 1.0)],
            4.0,
            false,
        ));
        let _ = fuser.fuse_frame(&s);
    }
    let mut acq = CooperativeFusionInput::empty(48.0, 580.0, ap);
    acq.track_status = TrackStatus::Locked;
    acq.track_id = 1;
    acq.multi_peak = Some(MultiPeakPhaseObs::from_peaks(
        &[
            PhasePeakCandidate::new(0.0, 2.0, 0.08, 0.08),
            PhasePeakCandidate::new(-360.0, 8.0, 0.92, 0.92),
        ],
        3.5,
        false,
    ));
    let out = fuser.fuse_frame(&acq);
    assert!(
        (out.target_z_um - 220.0).abs() < 20.0,
        "stale Searching tid=0 fence lock must not pin newly acquired tid=1: z={:.1}",
        out.target_z_um
    );

    // (b) SpotTap accepts high-conf, high-PKR, low-contrast defocused phase; AutoArea stays gated,
    //     and SpotTap still rejects low-PKR or low-confidence low-contrast zones.
    let gr3 = &RICOH_GR3;
    let mk_obs = |conf: f64, pkr: f64| AfObservation {
        timestamp_ms: 16.0,
        commanded_pulse: 42,
        motor_dir: MotorDir::Near,
        roi_norm: [0.5, 0.5],
        pdaf_zones: vec![PdafZoneSample {
            zone_id: 4,
            in_pdaf_region: true,
            phase_defocus_um: -360.0,
            confidence: conf,
            contrast_l: 1.0,
            contrast_r: 1.0,
            sigma_um: 3.0,
            pkr,
            hv_ratio: 0.75,
            clipped_fraction: 0.0,
            roi_weight: 1.0,
        }],
        cdaf: CdafSample {
            fv_hi: 0.009,
            fv_lo: 0.080,
            luma: 0.45,
            noise_floor_est: 0.0026,
            detail: None,
        },
        ev: 10.0,
        iso: 200,
        exposure_us: 8_000,
        frame_dt_ms: 16.6,
        coadded_frames: 1,
        gyro_rad_s: [0.0, 0.0],
        aperture_f: gr3.lens.min_f_number,
        subject_hint: None,
    };
    let step_once = |prio: RoiPriority, conf: f64, pkr: f64| {
        let mut c =
            BayesAfController::new(gr3, BayesAfConfig::s1_only(0.55)).with_roi_priority(prio);
        AfController::reset(&mut c, &ControllerContext::new(gr3));
        AfController::step(&mut c, &mk_obs(conf, pkr))
    };
    let tgt_of = |cmd: AfCommand| match cmd {
        AfCommand::MoveTo { target_pulse, .. } | AfCommand::MoveVia { target_pulse, .. } => {
            Some(target_pulse)
        }
        _ => None,
    };
    let spot_good = step_once(RoiPriority::SpotTap, 0.85, 4.5);
    let auto_good = step_once(RoiPriority::AutoArea, 0.85, 4.5);
    let spot_low_pkr = step_once(RoiPriority::SpotTap, 0.85, 1.10);
    let spot_low_conf = step_once(RoiPriority::SpotTap, 0.20, 4.5);
    assert!(
        tgt_of(spot_good).is_some_and(|p| p < 20),
        "SpotTap must jump toward defocused -360 um target: {spot_good:?}"
    );
    assert_ne!(
        spot_good, auto_good,
        "AutoArea must stay on its original contrast gate"
    );
    assert_eq!(
        spot_low_pkr, spot_low_conf,
        "SpotTap must reject both low-PKR and low-conf low-contrast zones identically"
    );
    assert_ne!(spot_good, spot_low_pkr);
}
