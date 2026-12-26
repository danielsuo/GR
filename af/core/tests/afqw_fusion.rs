//! Behavioral unit tests for optional, fail-closed `AFQW v1` Bayesian fusion
//! in `gr_af_core::BayesAfController`.

#![forbid(unsafe_code)]

use gr_af_core::profiles::{REF_COMPACT_CDAF, RICOH_GR4};
use gr_af_core::{
    expected_laplace_dist_gain_um, pre_trigger_move_energy, AfController, AfqwFusionConfig,
    AfqwFusionDecision, AfqwHeadKind, AfqwLikelihoodKind, AfqwObservation, AfqwSceneSignature,
    BayesAfConfig, BayesAfController, BayesPosterior1D, ControllerContext, FrameAfController,
    HeteroscedasticUpdate, MotorDir, AFQW_ON_S1_SIGMA_HARD_CAP_UM, PRE_TRIGGER_DUTY_WINDOW_MS,
    PRE_TRIGGER_MAX_DUTY, PRE_TRIGGER_MIN_STABLE_MS,
};

fn scene_obs(mu: f64, sigma: f64, t_ms: f64, sig: Option<AfqwSceneSignature>) -> AfqwObservation {
    AfqwObservation {
        head: AfqwHeadKind::Scene,
        mu_defocus_um: mu,
        sigma_cal_um: sigma,
        scale_um: sigma,
        likelihood: AfqwLikelihoodKind::StudentT { df: 4.0 },
        in_pdaf_region: false,
        uses_phase: false,
        timestamp_ms: t_ms,
        scene_sig: sig,
    }
}

fn make_luma(left: u8, right: u8) -> Vec<u8> {
    let mut v = vec![0u8; 16 * 16];
    for y in 0..16 {
        for x in 0..16 {
            v[y * 16 + x] = if x < 8 { left } else { right };
        }
    }
    v
}

#[test]
fn likelihood_densities_integrate_to_one_and_laplace_gain_exact() {
    for lk in [
        AfqwLikelihoodKind::Laplace,
        AfqwLikelihoodKind::StudentT { df: 3.0 },
        AfqwLikelihoodKind::StudentT { df: 4.0 },
        AfqwLikelihoodKind::StudentT { df: 8.0 },
    ] {
        let lz = lk.log_normalizer();
        let dx = 0.02_f64;
        let mut area = 0.0_f64;
        let n = 4_000_i32; // [-80, 80]
        for i in -n..n {
            let u = (f64::from(i) + 0.5) * dx;
            area += (lk.log_kernel(u) - lz).exp() * dx;
        }
        assert!((area - 1.0).abs() < 2e-4, "{lk:?}: area={area}");
    }
    assert_eq!(expected_laplace_dist_gain_um(0.0, 100.0), 0.0);
    assert_eq!(expected_laplace_dist_gain_um(100.0, 0.0), 0.0);
    let g = expected_laplace_dist_gain_um(200.0, 100.0);
    assert!((g - (200.0 - 100.0 * (1.0 - (-2.0_f64).exp()))).abs() < 1e-12);
}

#[test]
fn adaptive_on_s1_gate_strictly_below_160_and_monotone_in_alpha() {
    let mut cfg = AfqwFusionConfig::balanced();
    cfg.on_s1_sigma_cap_um = 999.0; // must still clamp strictly < 160 µm
    for head in [
        AfqwHeadKind::SplitPupil,
        AfqwHeadKind::Defocus,
        AfqwHeadKind::Scene,
    ] {
        for dof in [5.0, 15.0, 31.9, 60.0, 200.0] {
            let g0 = cfg.on_s1_sigma_gate_um(head, dof, 0.0);
            let g5 = cfg.on_s1_sigma_gate_um(head, dof, 0.5);
            let g1 = cfg.on_s1_sigma_gate_um(head, dof, 1.0);
            const { assert!(AFQW_ON_S1_SIGMA_HARD_CAP_UM < 160.0) };
            assert!(g0 <= AFQW_ON_S1_SIGMA_HARD_CAP_UM);
            assert!(g0 >= g5 && g5 >= g1);
        }
    }
    // Tight user cap below floor must not panic in clamp.
    cfg.on_s1_sigma_cap_um = 5.0;
    assert_eq!(cfg.on_s1_sigma_gate_um(AfqwHeadKind::Scene, 32.0, 0.5), 5.0);
}

#[test]
fn disabled_by_default_and_strict_phase_isolation() {
    let mut plain = BayesAfController::new(&RICOH_GR4, BayesAfConfig::with_pre_s1(0.5));
    assert!(plain.afqw_stats().is_none());
    assert_eq!(
        plain.stage_afqw_observation(scene_obs(100.0, 20.0, 0.0, None)),
        AfqwFusionDecision::Disabled
    );
    assert_eq!(
        plain.observe_pre_s1_afqw(
            &scene_obs(400.0, 80.0, -50.0, None),
            20,
            MotorDir::Near,
            0.0,
            200.0
        ),
        (None, AfqwFusionDecision::Disabled)
    );

    // Zero-PDAF camera only enables pre-S1 mode0 when AFQW fusion is attached.
    let cdaf_plain = BayesAfController::new(&REF_COMPACT_CDAF, BayesAfConfig::with_pre_s1(0.5));
    assert!(!cdaf_plain.supports_pre_s1_mode0());
    let mut cdaf_ml = BayesAfController::new(&REF_COMPACT_CDAF, BayesAfConfig::with_pre_s1(0.5))
        .with_afqw_fusion(AfqwFusionConfig::balanced());
    assert!(cdaf_ml.supports_pre_s1_mode0());

    // H1 rejected on zero-PDAF camera and on outer_37 (in_pdaf_region = false).
    let h1 = AfqwObservation {
        head: AfqwHeadKind::SplitPupil,
        mu_defocus_um: 50.0,
        sigma_cal_um: 20.0,
        scale_um: 20.0,
        likelihood: AfqwLikelihoodKind::Laplace,
        in_pdaf_region: true,
        uses_phase: true,
        timestamp_ms: 0.0,
        scene_sig: None,
    };
    assert_eq!(
        cdaf_ml.apply_afqw_on_s1(&h1),
        AfqwFusionDecision::NoPdafCoverage
    );

    let mut gr4_ml = BayesAfController::new(&RICOH_GR4, BayesAfConfig::s1_only(0.5))
        .with_afqw_fusion(AfqwFusionConfig::balanced());
    assert_eq!(
        gr4_ml.apply_afqw_on_s1(&AfqwObservation {
            in_pdaf_region: false,
            ..h1
        }),
        AfqwFusionDecision::NoPdafCoverage
    );
    // H2/H3 with uses_phase=true rejected as PhaseLeakage.
    for head in [AfqwHeadKind::Defocus, AfqwHeadKind::Scene] {
        assert_eq!(
            gr4_ml.apply_afqw_on_s1(&AfqwObservation {
                head,
                uses_phase: true,
                ..h1
            }),
            AfqwFusionDecision::PhaseLeakage
        );
    }
    // Wide sigma (150 µm, previously accepted by 160 µm gate) is rejected and leaves posterior untouched.
    let before = gr4_ml.posterior_summary();
    assert_eq!(
        gr4_ml.apply_afqw_on_s1(&scene_obs(300.0, 150.0, 0.0, None)),
        AfqwFusionDecision::SigmaTooWide
    );
    let after = gr4_ml.posterior_summary();
    assert_eq!(before.map_um.to_bits(), after.map_um.to_bits());
    assert_eq!(before.entropy_nats.to_bits(), after.entropy_nats.to_bits());
}

#[test]
fn pre_s1_energy_deadband_duty_cap_and_whip_pan_scene_jump_flush() {
    let sig_a = AfqwSceneSignature::from_luma_u8(&make_luma(40, 200), 16, 16, 8.0).expect("sig_a");
    let sig_flip =
        AfqwSceneSignature::from_luma_u8(&make_luma(200, 40), 16, 16, 8.0).expect("flip");
    let sig_dark = AfqwSceneSignature::from_luma_u8(&make_luma(10, 80), 16, 16, 8.0).expect("dark");
    let cfg = AfqwFusionConfig::balanced();
    assert!(!sig_a.is_scene_jump(&sig_a, &cfg));
    assert!(sig_a.is_scene_jump(&sig_flip, &cfg)); // same mean luma, inverted structure
    assert!(sig_a.is_scene_jump(&sig_dark, &cfg)); // brightness jump

    let mut ctrl =
        BayesAfController::new(&RICOH_GR4, BayesAfConfig::with_pre_s1(0.5)).with_afqw_fusion(cfg);
    AfController::reset(&mut ctrl, &ControllerContext::new(&RICOH_GR4));
    let dwell = PRE_TRIGGER_MIN_STABLE_MS + 10.0;

    // Small move inside uncertainty ball is skipped by energy deadband.
    let (cmd, dec) = ctrl.observe_pre_s1_afqw(
        &scene_obs(80.0, 100.0, -120.0, Some(sig_a)),
        20,
        MotorDir::Near,
        0.0,
        dwell,
    );
    assert!(cmd.is_none());
    assert_eq!(dec, AfqwFusionDecision::BelowEnergyDeadband);
    assert!(ctrl.has_active_afqw_pre_s1_prior());

    // Structure jump flushes prior immediately even with zero gyro!
    assert_eq!(
        ctrl.check_afqw_scene_continuity(0.0, 8.0, sig_flip.mean_luma, Some(sig_flip)),
        Some(AfqwFusionDecision::SceneJump)
    );
    assert!(!ctrl.has_active_afqw_pre_s1_prior());

    // Long confident move clears energy deadband, skips backlash pullback, stays within 2.5% duty.
    let (cmd, dec) = ctrl.observe_pre_s1_afqw(
        &scene_obs(450.0, 100.0, -60.0, Some(sig_flip)),
        20,
        MotorDir::Near,
        0.0,
        dwell,
    );
    assert_eq!(dec, AfqwFusionDecision::Accepted);
    let mv = cmd.expect("move");
    assert!(mv.via_pulse.is_none());
    let (active_ms, _) = pre_trigger_move_energy(
        RICOH_GR4.actuator(),
        (mv.target_pulse - 20).unsigned_abs(),
        mv.max_pps,
    );
    assert!(active_ms <= PRE_TRIGGER_MAX_DUTY * PRE_TRIGGER_DUTY_WINDOW_MS);

    // Sudden gyro whip-pan flushes prior immediately.
    assert_eq!(
        ctrl.check_afqw_scene_continuity(0.5, 8.0, sig_flip.mean_luma, Some(sig_flip)),
        Some(AfqwFusionDecision::GyroPan)
    );
    assert!(!ctrl.has_active_afqw_pre_s1_prior());
    assert_eq!(ctrl.afqw_stats().expect("stats").pre_s1_flushes, 2);

    // Non-locking heteroscedastic update shifts MAP without inflating peak_llr_nats.
    let mut post = BayesPosterior1D::new(0.0, 1200.0);
    post.update_heteroscedastic(HeteroscedasticUpdate {
        z_meas_um: 600.0,
        scale_um: 60.0,
        likelihood: AfqwLikelihoodKind::StudentT { df: 4.0 },
        outlier_floor: 0.2,
        info_weight: 0.5,
        update_exact_prec: false,
    });
    let s = post.summarize(30.0, 50.0, 80.0);
    assert!((s.map_um - 600.0).abs() < 10.0);
    assert_eq!(s.peak_llr_nats, 0.0);
}
