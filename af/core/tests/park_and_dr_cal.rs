use gr_af_core::profiles::{
    FUJI_X100VI, FUJI_XT30III, FUJI_XT30III_XC15_45, REF_COMPACT_CDAF, REF_FF_DUALPIXEL, RICOH_GR3,
    RICOH_GR3X, RICOH_GR4,
};
use gr_af_core::{
    AfController, AfqwFusionDecision, AfqwSceneSignature, BayesAfConfig, BayesAfController,
    ControllerContext, MotorDir, OnlineDrCal, OnlineDrCalStep, PreS1ParkMode, PreS1ParkObs,
    PRE_TRIGGER_MIN_STABLE_MS,
};

#[test]
fn park_prior_is_optics_derived_and_ordered_across_all_8_cameras() {
    let cams = [
        &RICOH_GR4,
        &RICOH_GR3,
        &RICOH_GR3X,
        &FUJI_X100VI,
        &FUJI_XT30III,
        &FUJI_XT30III_XC15_45,
        &REF_FF_DUALPIXEL,
        &REF_COMPACT_CDAF,
    ];
    for p in cams {
        let stroke = p.lens.normal_stroke_um();
        let n = p.lens.min_f_number;
        assert!(PreS1ParkMode::Off
            .prior_for_lens(&p.lens, n, stroke)
            .is_none());
        let hyp = PreS1ParkMode::Hyperfocal
            .prior_for_lens(&p.lens, n, stroke)
            .expect("hyperfocal prior");
        let et = PreS1ParkMode::ExpectedTravel
            .prior_for_lens(&p.lens, n, stroke)
            .expect("expected_travel prior");
        let ld = PreS1ParkMode::LogDistance
            .prior_for_lens(&p.lens, n, stroke)
            .expect("log_distance prior");
        let z_h_exp = p
            .lens
            .extension_um(p.lens.hyperfocal_m(n, p.lens.coc_standard_um));
        assert!((hyp.z_park_um - z_h_exp).abs() < 1e-6);
        assert!(hyp.z_park_um < et.z_park_um && et.z_park_um < ld.z_park_um);
        assert!(ld.z_park_um < stroke);
        assert!(hyp.b_um > 0.0 && et.b_um > 0.0 && ld.b_um > 0.0);
        // LogDistance scale matches exact Jeffreys MAD: P(|Z - m| <= d) = 0.5
        // (whenever unfloored above z_H).
        if ld.b_um > ld.z_hyperfocal_um + 1e-9 {
            let d = ld.b_um * core::f64::consts::LN_2;
            let m = ld.z_park_um;
            let prob = ((m + d) / (m - d)).ln() / (ld.z_mfd_um / ld.z_hyperfocal_um).ln();
            assert!((prob - 0.5).abs() < 1e-12, "LogDistance MAD prob={prob}");
        }
        // Stopping down increases hyperfocal extension (N * c_std).
        let n2 = (n * 2.0).min(p.lens.max_f_number);
        let hyp2 = PreS1ParkMode::Hyperfocal
            .prior_for_lens(&p.lens, n2, stroke)
            .expect("stopped-down prior");
        assert!(hyp2.z_park_um > hyp.z_park_um);
        // Non-finite inputs fail closed.
        assert!(PreS1ParkMode::ExpectedTravel
            .prior_for_lens(&p.lens, f64::NAN, stroke)
            .is_none());
        assert!(PreS1ParkMode::ExpectedTravel
            .prior_for_lens(&p.lens, n, 0.0)
            .is_none());
    }
}

#[test]
fn park_obeys_deadband_s1_only_low_power_and_pan_flush() {
    let p = &REF_COMPACT_CDAF;
    let ctx = ControllerContext::new(p).with_aperture(p.lens.min_f_number);
    // S1-only never moves.
    let mut s1 = BayesAfController::new(p, BayesAfConfig::s1_only(0.55))
        .with_pre_s1_park(PreS1ParkMode::ExpectedTravel);
    AfController::reset(&mut s1, &ctx);
    let far_macro = (p.actuator().pos_max_steps * 3) / 4;
    let obs = PreS1ParkObs {
        cur_cmd_pulse: far_macro,
        cur_dir: MotorDir::Near,
        gyro_omega_rad_s: 0.0,
        ev: 6.0,
        mean_luma: 0.4,
        timestamp_ms: -120.0,
        frame_dt_ms: PRE_TRIGGER_MIN_STABLE_MS,
        in_pdaf_region: false,
        scene_sig: None,
    };
    assert_eq!(
        s1.observe_pre_s1_park(&obs),
        (None, AfqwFusionDecision::PreS1Disabled)
    );

    // Pre-S1 from far macro parks toward optics prior (0 FLOPs).
    let mut pre = BayesAfController::new(p, BayesAfConfig::with_pre_s1(0.55))
        .with_pre_s1_park(PreS1ParkMode::ExpectedTravel);
    AfController::reset(&mut pre, &ctx);
    let (cmd, dec) = pre.observe_pre_s1_park(&obs);
    assert_eq!(dec, AfqwFusionDecision::Accepted);
    let c = cmd.expect("park move from macro");
    assert!(c.target_pulse < far_macro);
    assert_eq!(pre.pre_s1_park_stats().expect("stats").park_moves, 1);

    // Already near park target -> deadband skips.
    let mut near = BayesAfController::new(p, BayesAfConfig::with_pre_s1(0.55))
        .with_pre_s1_park(PreS1ParkMode::ExpectedTravel);
    AfController::reset(&mut near, &ctx);
    let near_obs = PreS1ParkObs {
        cur_cmd_pulse: 20,
        ..obs
    };
    assert_eq!(
        near.observe_pre_s1_park(&near_obs),
        (None, AfqwFusionDecision::BelowEnergyDeadband)
    );

    // Gyro pan blocks and records flush.
    let mut pan = BayesAfController::new(p, BayesAfConfig::with_pre_s1(0.55))
        .with_pre_s1_park(PreS1ParkMode::ExpectedTravel);
    AfController::reset(&mut pan, &ctx);
    let pan_obs = PreS1ParkObs {
        gyro_omega_rad_s: 0.9,
        ..obs
    };
    assert_eq!(
        pan.observe_pre_s1_park(&pan_obs),
        (None, AfqwFusionDecision::GyroPan)
    );
    assert_eq!(pan.pre_s1_park_stats().expect("stats").pan_flushes, 1);

    // Silent scene-signature jump blocks and records flush.
    let mut jmp = BayesAfController::new(p, BayesAfConfig::with_pre_s1(0.55))
        .with_pre_s1_park(PreS1ParkMode::ExpectedTravel);
    AfController::reset(&mut jmp, &ctx);
    let sig_a = AfqwSceneSignature::from_luma_u8(&[20u8; 64], 8, 8, 6.0);
    let sig_b = AfqwSceneSignature::from_luma_u8(&[220u8; 64], 8, 8, 6.0);
    let _ = jmp.observe_pre_s1_park(&PreS1ParkObs {
        frame_dt_ms: 16.0,
        scene_sig: sig_a,
        ..obs
    });
    let (jc, jd) = jmp.observe_pre_s1_park(&PreS1ParkObs {
        timestamp_ms: -104.0,
        frame_dt_ms: PRE_TRIGGER_MIN_STABLE_MS,
        scene_sig: sig_b,
        ..obs
    });
    assert_eq!((jc, jd), (None, AfqwFusionDecision::SceneJump));
    assert_eq!(
        jmp.pre_s1_park_stats().expect("stats").scene_jump_flushes,
        1
    );
}

#[test]
fn online_dr_cal_recovers_gain_and_backlash_both_directions() {
    let ups = 7.5;
    let lash_nom = 10;
    let lash_margin = 4;
    let true_g = 1.12;
    let true_delta_lash = 3.0; // true lash = 13

    let mut dc = OnlineDrCal::new(lash_nom, lash_margin, ups);
    // Same-flank Near move: cmd 20 -> 100 (dp = +80), p* = 120.
    let d0 = true_g * (120.0 - 20.0) * ups;
    let d1 = true_g * (120.0 - 100.0) * ups;
    let (ug, ul) = dc.update_step(
        OnlineDrCalStep {
            dp_cmd: 80,
            d_obs_t_um: d0,
            d_obs_t1_um: d1,
            sigma_t_um: 8.0,
            sigma_t1_um: 6.0,
            prev_flank: 1,
            cur_flank: 1,
            reversal: false,
        },
        45.0,
    );
    assert!(ug && !ul);
    assert!(
        (dc.gain_est() - true_g).abs() < 0.025,
        "g={}",
        dc.gain_est()
    );

    // Near -> Far reversal: cmd 100 (opt 100) -> cmd 70 (opt 70 + 13 = 83), p* = 80.
    let dn = true_g * (80.0 - 100.0) * ups;
    let df = true_g * (80.0 - (70.0 + f64::from(lash_nom) + true_delta_lash)) * ups;
    let (ug2, ul2) = dc.update_step(
        OnlineDrCalStep {
            dp_cmd: -30,
            d_obs_t_um: dn,
            d_obs_t1_um: df,
            sigma_t_um: 4.0,
            sigma_t1_um: 4.0,
            prev_flank: 1,
            cur_flank: -1,
            reversal: true,
        },
        45.0,
    );
    assert!(!ug2 && ul2);
    assert!(
        (dc.lash_delta_steps() - true_delta_lash).abs() < 0.9,
        "lash={}",
        dc.lash_delta_steps()
    );

    // Far -> Near reversal confirms same positive delta_lash.
    let (ug3, ul3) = dc.update_step(
        OnlineDrCalStep {
            dp_cmd: 30,
            d_obs_t_um: df,
            d_obs_t1_um: dn,
            sigma_t_um: 4.0,
            sigma_t1_um: 4.0,
            prev_flank: -1,
            cur_flank: 1,
            reversal: true,
        },
        45.0,
    );
    assert!(!ug3 && ul3);
    assert!(
        (dc.lash_delta_steps() - true_delta_lash).abs() < 0.6,
        "lash={}",
        dc.lash_delta_steps()
    );

    // Out-of-range flank `i8::MIN` is ignored without negation overflow.
    assert_eq!(
        dc.update_step(
            OnlineDrCalStep {
                dp_cmd: 30,
                d_obs_t_um: df,
                d_obs_t1_um: dn,
                sigma_t_um: 4.0,
                sigma_t1_um: 4.0,
                prev_flank: i8::MIN,
                cur_flank: i8::MIN,
                reversal: true,
            },
            45.0,
        ),
        (false, false)
    );

    // Zero-backlash actuator never updates lash_delta.
    let mut vcm = OnlineDrCal::new(0, 0, 5.0);
    assert!(!vcm.fuse_external_lash(2.0, 0.4));
    assert_eq!(vcm.lash_delta_steps(), 0.0);
}

#[test]
fn neural_commit_guard_defers_then_abstains_and_is_noop_when_disabled() {
    use gr_af_core::{
        AfStatus, AfqwFusionConfig, FrameAfCommand, FrameAfController, FrameControllerContext,
        NeuralCommitGuard, NeuralPolicyHint,
    };
    let p = &gr_af_core::profiles::RICOH_GR4;
    let ctx = FrameControllerContext::for_profile(p, 2.8, 0.0);
    let mut ctrl = BayesAfController::for_profile_alpha(p, 1.0);
    FrameAfController::reset(&mut ctrl, &ctx);
    let risky = NeuralPolicyHint {
        p_hit_lock: 0.30,
        p_fl_lock: 0.50,
        p_hit_verify: 0.65,
        p_fl_verify: 0.05,
        pred_verify_dt_ms: 20.0,
    };
    let lock = FrameAfCommand::Finish(AfStatus::Locked);
    // Disabled -> exact no-op.
    assert_eq!(ctrl.guard_commit_with_policy(lock, 10.0, risky), lock);

    ctrl.set_afqw_fusion(Some(AfqwFusionConfig::default()));
    ctrl.set_neural_commit_guard(Some(NeuralCommitGuard {
        max_policy_defers: 1,
        policy_fl_veto_alpha0: 0.60,
        policy_fl_veto_alpha1: 0.10,
        policy_abstain_on_veto: true,
        ..NeuralCommitGuard::default()
    }));
    // First risky lock defers to WaitFrames; second abstains to SnapFallback.
    assert!(matches!(
        ctrl.guard_commit_with_policy(lock, 10.0, risky),
        FrameAfCommand::WaitFrames { .. }
    ));
    assert_eq!(
        ctrl.guard_commit_with_policy(lock, 30.0, risky),
        FrameAfCommand::Finish(AfStatus::SnapFallback)
    );
    // Safe lock passes through untouched.
    let safe = NeuralPolicyHint {
        p_hit_lock: 0.90,
        p_fl_lock: 0.01,
        p_hit_verify: 0.90,
        p_fl_verify: 0.01,
        pred_verify_dt_ms: 20.0,
    };
    assert_eq!(ctrl.guard_commit_with_policy(lock, 30.0, safe), lock);
}
