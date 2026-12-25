use super::*;
use gr_af_core::{
    phase_snr, BaselineFrameController, HybridLadderController, HybridLadderParams,
    HybridLadderRung, SensorReadoutMode,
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
    let start_opt = gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 67;
    for &(ev, ref_ms) in &GR4_V121_REF_STOCK_67P_MS {
        let idle = idle_lv_mode(ev, 2.8);
        let mean_u = 0.5 * idle.period_ms();
        let scene = jump_67p_scene(ev, if ev <= -1.5 { 0.68 } else { 0.55 });
        let mut times = Vec::new();
        let n = 33u64;
        let mut locked = 0u64;
        for i in 0..n {
            let mut ctrl = BaselineFrameController::new();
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
            "EV {ev:+}: BaselineFrameController 67p p50 {p50_ms:.2} ms vs GR IV v1.21 reference timeline {ref_ms:.1} ms (diff {:+.2} ms > +-3.0 ms)",
            p50_ms - ref_ms
        );
    }
}

#[test]
fn day0_ablation_ladder_monotonic_speedup_and_matches_gr4_v121_reference_table() {
    let start_opt = gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 67;
    let scene = jump_67p_scene(12.0, 0.55);
    let mean_u = 0.5 * idle_lv_mode(12.0, 2.8).period_ms();

    // Expected canonical 2-leg Near-seated (`MoveVia` incl. leg-1 5.0 ms ramp + 15p seat +
    // 5.0 ms settle = 48.8 ms) windows: `+L4` ~92.5 ms, `+L4+L2` ~67.5 ms, `+L4+L2+L1` ~55.8 ms
    // (and 43.8 ms for 1-leg unseated `alpha < 0.28`, strictly above the 37.6 ms 1-shot CRB).
    let mut prev_ms = f64::INFINITY;
    for (rung, lo_ms, hi_ms) in [
        (HybridLadderRung::L4SkipCaf, 84.0, 95.0),
        (HybridLadderRung::L4L2PreS1, 59.0, 70.0),
        (HybridLadderRung::L4L2L1FastVerify, 47.5, 58.0),
    ] {
        let mut times = Vec::new();
        for i in 0..33u64 {
            let mut ctrl = HybridLadderController::new(HybridLadderParams::canonical(rung));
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
    let sm23 = SensorModeRequest::new(SensorReadoutMode::Sm23Caf200, 0);
    let sm21 = SensorModeRequest::new(SensorReadoutMode::Sm21Caf100, 0);
    let sm9 = SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 0);

    // Pin N_pe & SNR(EV, SM) across all 5 EVs (+12/+6/+2/0/-2) and SM=23/SM=21/SM=9(+SVR).
    let npe_2_23 = phase_photoelectrons(&gr_af_core::profiles::RICOH_GR4, 2.0, 2.8, sm23);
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
            SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 1),
            48.0,
            0.35,
            2.6,
            0.1,
        ),
        (-2.0, sm23, 48.0, 0.35, 0.15, 0.03),
        (
            -2.0,
            SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 3),
            48.0,
            0.35,
            1.5,
            0.1,
        ),
        (
            -2.0,
            SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 3),
            144.0,
            0.50,
            3.9,
            0.1,
        ),
        (
            -2.0,
            SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 7),
            48.0,
            0.35,
            2.6,
            0.1,
        ),
    ];
    for (ev, m, n_eff, c, want, tol) in snr_table {
        let got = phase_snr(&gr_af_core::profiles::RICOH_GR4, ev, 2.8, m, n_eff, c, 1.1);
        assert!(
            (got - want).abs() <= tol,
            "SNR(EV={ev:+}, {m:?}, n={n_eff}, c={c}) = {got:.2}, want {want:.2} +- {tol:.2}"
        );
    }

    // Exact dual-clock frame periods & retail CAF rate ladder transition (ISO 6400 @ EV+5.61,
    // ISO 1600 @ EV+7.61, plus direct 1 -> 3 stepdown to SM=20 below EV+5.61).
    assert_eq!(
        SensorModeRequest::new(SensorReadoutMode::Sm26Caf400, 0).period_us(),
        2_500
    );
    assert_eq!(sm23.period_us(), 5_001);
    assert_eq!(sm21.period_us(), 9_997);
    assert_eq!(
        SensorModeRequest::new(SensorReadoutMode::Sm20Caf50, 0).period_us(),
        19_992
    );
    assert_eq!(
        SensorModeRequest::new(SensorReadoutMode::Sm20Caf50, 1).period_us(),
        39_984
    );
    assert_eq!(
        SensorReadoutMode::Sm20Caf50.calc_period_us(gr_af_core::SyncClock::Xhs54Mhz, 0),
        15_243
    );
    assert_eq!(
        SensorReadoutMode::Sm9Lv60.calc_period_us(gr_af_core::SyncClock::Xhs54Mhz, 0),
        12_082
    );
    assert_eq!(sm9.period_us(), 16_675);
    assert_eq!(
        SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 1).period_us(),
        33_350
    );
    assert_eq!(
        SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 3).period_us(),
        66_700
    );
    assert_eq!(
        SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 7).period_us(),
        133_400
    );
    assert_eq!(
        gr_af_core::default_caf_mode(12.0, 2.8).mode,
        SensorReadoutMode::Sm26Caf400
    );
    assert_eq!(
        gr_af_core::default_caf_mode(6.0, 2.8).mode,
        SensorReadoutMode::Sm23Caf200
    );
    assert_eq!(
        gr_af_core::default_caf_mode(2.0, 2.8).mode,
        SensorReadoutMode::Sm20Caf50
    );

    // Closed-loop check: blindly forcing SM=23 at EV +0 degrades hit rate vs EV-gated L1,
    // whereas at EV +12/+6 L1 shifts latency left by ~11.7 ms with zero hit-rate loss.
    let mut blind_p = HybridLadderParams::canonical(HybridLadderRung::L4L2L1FastVerify);
    blind_p.force_sm23_all_ev = true;
    let smart_p = HybridLadderParams::canonical(HybridLadderRung::L4L2L1FastVerify);
    let dim_sc = jump_67p_scene(0.0, 0.38);
    let (mut hit_blind, mut hit_smart) = (0u32, 0u32);
    for i in 0..32u64 {
        let mut cb = HybridLadderController::new(blind_p);
        let mut cs = HybridLadderController::new(smart_p);
        let opts = Gr4EpisodeOpts {
            start_optical_pulse: gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 67,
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
        hit_blind += u32::from(sb == AfStatus::Locked && gr4_coc_um(eb, 2.8) <= GR4_COC_CRIT_UM);
        hit_smart += u32::from(ss == AfStatus::Locked && gr4_coc_um(es, 2.8) <= GR4_COC_CRIT_UM);
    }
    assert!(
        hit_smart > hit_blind + 8,
        "EV-gated L1 ({hit_smart}/32) must beat blind SM=23 ({hit_blind}/32) at EV 0"
    );

    // Hard T_exp <= T_vd assertion across all modes and EVs.
    let base = jump_67p_scene(2.0, 0.35);
    for ev in [-4.0, -2.0, 0.0, 2.0, 6.0, 12.0] {
        for mode in [
            SensorModeRequest::new(SensorReadoutMode::Sm26Caf400, 0),
            sm23,
            sm21,
            sm9,
            SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 1),
            SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 3),
            SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 7),
            SensorModeRequest::new(SensorReadoutMode::Sm20Caf50, 0),
            SensorModeRequest::new(SensorReadoutMode::Sm20Caf50, 1),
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
    let gated = HybridLadderParams::from_alpha(HybridLadderRung::L4L2L1FastVerify, 0.0);
    let mut ungated = gated;
    ungated.pre_s1_max_gyro_rad_s = 50.0;
    ungated.pre_s1_max_smear_px = 50.0;
    ungated.pre_s1_max_age_ms = 500.0;
    let (mut early_err_gated, mut early_err_ungated) = (0.0, 0.0);
    let (mut hit_gated, mut hit_ungated) = (0u32, 0u32);
    for i in 0..40u64 {
        let u = (i as f64 / 40.0) * 16.675;
        let mut c1 = HybridLadderController::new(gated);
        let mut c2 = HybridLadderController::new(ungated);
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
        let e1 = (p1.optical_extension_um() - sc.subject_extension_um_at_ms(p1.spec(), p1.time_ms))
            .abs();
        let e2 = (p2.optical_extension_um() - sc.subject_extension_um_at_ms(p2.spec(), p2.time_ms))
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
    assert_eq!(idle_lv_mode(-1.5, 2.8).svr, 3);
    let mut mov_sc = jump_67p_scene(-1.5, 0.70);
    mov_sc.subject_distance_m = 1.15;
    mov_sc.subject_radial_vel_m_s = -1.6; // approaching across depth during pre-S1 LV
    let age_gated = HybridLadderParams::from_alpha(HybridLadderRung::L4L2PreS1, 0.0);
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
        let mut cg = HybridLadderController::new(age_gated);
        let mut cu = HybridLadderController::new(age_ungated);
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
        start_optical_pulse: gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 67,
        start_dir: MotorDir::Far,
        ev: 12.0,
        af_aperture_f: 2.8,
        shooting_aperture_f: 8.0,
        s1_phase_u_ms: 0.0,
        tol: Gr4PlantTolerance::nominal(),
        l1_unlocked: true,
    });
    let tr = pl.execute(FrameAfCommand::MoveTo {
        target_pulse: gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS
            - i32::from(gr_af_core::profiles::ricoh_gr4::NOMINAL_BACKLASH_STEPS),
        max_pps: 2_500,
        flyby: false,
        in_motion_read: false,
        mode_req: Some(SensorModeRequest::new(SensorReadoutMode::Sm23Caf200, 0)),
    });
    assert!(tr.finished.is_none());
    assert_eq!(
        pl.optical_pulse(),
        gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS
    );
    assert!(
        (pl.time_ms - 42.801).abs() < 0.05,
        "overlapped slew+SM23={:.3} ms",
        pl.time_ms
    );
    let tr_fly = pl.execute(FrameAfCommand::MoveTo {
        target_pulse: gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 50,
        max_pps: 2_500,
        flyby: true,
        in_motion_read: true,
        mode_req: None,
    });
    assert!(tr_fly.in_motion_blur_um > 1.0 && tr_fly.lens_velocity_pps > 1_000.0);
    assert!((gr4_coc_um(32.0, 2.8) / gr4_coc_um(32.0, 8.0) - (8.0 / 2.8)).abs() < 1e-9);
    assert_eq!(pl.extra_pre_s1_mwh, 0.0);
    pl.apply_pre_s1_move(
        gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 120,
        2_500,
    );
    assert!(pl.extra_pre_s1_mwh > 0.0 && pl.safety().is_clean());
    pl.apply_pre_s1_move(gr_af_core::profiles::ricoh_gr4::POS_MAX_STEPS + 50, 5_000);
    assert!(
        !pl.safety().is_clean()
            && pl.optical_pulse() <= gr_af_core::profiles::ricoh_gr4::POS_MAX_STEPS
    );
}

#[test]
fn edge_case_4_closed_loop_sm23_verify_survives_domain_randomization_while_open_loop_collapses() {
    // Big 180p jump under ±12% gain, ±4p backlash, 0.8-1.4x read noise, ±1.5p cal offset:
    // open-loop single jump errors by up to 0.12*180 + 4 + 1.5 = 27p (~198 um = 71 um CoC!),
    // whereas +L4+L2+L1's 5.0 ms SM=23 closed-loop verify trims directly into <11.4 um CoC!
    let mut sc = jump_67p_scene(10.0, 0.55);
    sc.subject_distance_m = 0.70;
    let start_opt = gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 240; // ~0.22 m -> 0.70 m (173p jump)
    let (mut hit_closed, mut hit_open) = (0u32, 0u32);
    let n = 80u64;
    for i in 0..n {
        let tol = Gr4PlantTolerance::sample(PlantRealism::DomainRandomized, 90_000 + i);
        let u = ((i % 16) as f64 + 0.5) * (16.675 / 16.0);
        let closed = HybridLadderParams::canonical(HybridLadderRung::L4L2L1FastVerify);
        let mut open = closed;
        // Open-loop cheat (no verify trim correction) collapses under randomized tolerances.
        open.verify_lock_tol_um = 400.0;
        open.direct_trim_max_um = 0.0;

        let mut c1 = HybridLadderController::new(closed);
        let mut c2 = HybridLadderController::new(open);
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
        let e1 = (p1.optical_extension_um() - sc.subject_extension_um_at_ms(p1.spec(), p1.time_ms))
            .abs();
        let e2 = (p2.optical_extension_um() - sc.subject_extension_um_at_ms(p2.spec(), p2.time_ms))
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
    let start_opt = gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 67;
    let oracle = PhysicsOracleEnvelope::from_alpha(0.75);
    for &(ev, _) in &GR4_V121_REF_STOCK_67P_MS {
        let sc = jump_67p_scene(ev, 0.55);
        let mean_u = 0.5 * idle_lv_mode(ev, 2.8).period_ms();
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
            HybridLadderRung::L4SkipCaf,
            HybridLadderRung::L4L2PreS1,
            HybridLadderRung::L4L2L1FastVerify,
        ] {
            let mut c = HybridLadderController::new(HybridLadderParams::canonical(rung));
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
        (6.0, SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 0)),
        (
            6.0,
            SensorModeRequest::new(SensorReadoutMode::Sm26Caf400, 0),
        ),
        (-2.0, SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 3)),
        (
            -2.0,
            SensorModeRequest::new(SensorReadoutMode::Sm20Caf50, 1),
        ),
        (-4.0, SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 3)),
        (
            -4.0,
            SensorModeRequest::new(SensorReadoutMode::Sm20Caf50, 1),
        ),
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
                commanded_pulse: gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS,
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
        start_optical_pulse: gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS,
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
                mode: SensorModeRequest::new(SensorReadoutMode::Sm20Caf50, 0),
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
        start_optical_pulse: gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 10,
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
                mode: SensorModeRequest::new(SensorReadoutMode::Sm23Caf200, 0),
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
        pl.execute(FrameAfCommand::MoveTo {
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
        SensorModeRequest::new(SensorReadoutMode::Sm26Caf400, 0), // 2.500 ms
        SensorModeRequest::new(SensorReadoutMode::Sm23Caf200, 0), // 5.001 ms
        SensorModeRequest::new(SensorReadoutMode::Sm21Caf100, 0), // 9.997 ms
        SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 0),    // 16.675 ms
        SensorModeRequest::new(SensorReadoutMode::Sm20Caf50, 0),  // 19.992 ms
        SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 1),    // 33.350 ms
        SensorModeRequest::new(SensorReadoutMode::Sm20Caf50, 1),  // 39.984 ms
        SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 3),    // 66.700 ms
        SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 7),    // 133.400 ms
    ];
    for ev in [4.0, 2.0, 0.0, -2.0, -4.0] {
        let sc = jump_67p_scene(ev, 0.45);
        let pl = Gr4MultiRatePlant::new_engaged(Gr4PlantInit {
            start_optical_pulse: gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS,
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
                start_optical_pulse: gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS,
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
    let start_opt = gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 67;
    let oracle_ms = PhysicsOracleEnvelope::from_alpha(0.55)
        .evaluate(
            &PhysicsOracleInput {
                ev: 12.0,
                af_aperture_f: 2.8,
                shooting_aperture_f: 2.8,
                start_optical_pulse: start_opt,
                start_dir: MotorDir::Far,
                true_backlash_pulses: i32::from(
                    gr_af_core::profiles::ricoh_gr4::NOMINAL_BACKLASH_STEPS,
                ),
                subject_ext_um_at_s1: 0.0,
                subject_ext_vel_um_per_ms: 0.0,
                n_eff_pdaf_px: 432.0,
                scene_contrast: 0.55,
                read_noise_e: gr_af_core::profiles::ricoh_gr4::READ_NOISE_E,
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
    let target_motor_far = gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS
        - i32::from(gr_af_core::profiles::ricoh_gr4::NOMINAL_BACKLASH_STEPS);

    // Exploit A: `MoveAndFinish { via_pulse: Some(target + 1), target_pulse: target, 2500 }`.
    let mut pa = mk_plant();
    pa.execute(FrameAfCommand::MoveAndFinish {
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
    pb.execute(FrameAfCommand::MoveTo {
        target_pulse: target_motor_far,
        max_pps: 2_500,
        flyby: true,
        in_motion_read: true,
        mode_req: Some(SensorModeRequest::new(SensorReadoutMode::Sm26Caf400, 0)),
    });
    pb.execute(FrameAfCommand::Finish(AfStatus::Locked));
    assert_eq!(
        pb.optical_pulse(),
        gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS
    );
    assert!(
        pb.time_ms > oracle_ms,
        "flyby+Finish {:.3} ms beat oracle {oracle_ms:.3} ms",
        pb.time_ms
    );

    // Exploit C: short 5p pull-in flyby + 62p flyby + 0-pulse MoveAndFinish.
    let mut pc = mk_plant();
    let m0 = pc.motor_pulse();
    pc.execute(FrameAfCommand::MoveTo {
        target_pulse: m0 - 5,
        max_pps: 2_500,
        flyby: true,
        in_motion_read: true,
        mode_req: Some(SensorModeRequest::new(SensorReadoutMode::Sm26Caf400, 0)),
    });
    pc.execute(FrameAfCommand::MoveTo {
        target_pulse: target_motor_far,
        max_pps: 2_500,
        flyby: true,
        in_motion_read: true,
        mode_req: None,
    });
    pc.execute(FrameAfCommand::MoveAndFinish {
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
    let desired_opt = gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 45;
    let spec = CameraModel::Kb636.spec();
    let final_motor = desired_opt;
    for delta_b in -4i32..=4 {
        let b = i32::from(gr_af_core::profiles::ricoh_gr4::NOMINAL_BACKLASH_STEPS) + delta_b;
        for start_dir in [MotorDir::Near, MotorDir::Far] {
            let mut pl = Gr4MultiRatePlant::new_engaged(Gr4PlantInit {
                start_optical_pulse: gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 110,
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
                &crate::actuator_from_fw_lens(&spec.lens),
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
                pl.execute(FrameAfCommand::MoveVia {
                    via_pulse: vp,
                    target_pulse: final_motor,
                    max_pps: 2_500,
                    mode_req: Some(SensorModeRequest::new(SensorReadoutMode::Sm23Caf200, 0)),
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
    ps.apply_pre_s1_move(
        gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 20,
        2_500,
    );
    assert!(ps.time_ms > 10.0 && ps.extra_pre_s1_mwh > 0.0);
    let mut pw = mk_plant(); // u = 8.0 ms in SM=9 (16.675 ms) -> sync = 8.675 ms
    pw.execute(FrameAfCommand::WaitFrames {
        mode_req: Some(SensorModeRequest::new(SensorReadoutMode::Sm26Caf400, 0)),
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
    use gr_af_core::PreTriggerMotorCmd;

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
    let renderer_macro = CachedPatchRenderer::new(
        patch_macro,
        2.8,
        gr_af_core::profiles::ricoh_gr4::UM_PER_STEP,
        true,
    );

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
    let renderer_far = CachedPatchRenderer::new(
        patch_far,
        2.8,
        gr_af_core::profiles::ricoh_gr4::UM_PER_STEP,
        true,
    );
    let nf = render_gr4_frame_2d(&renderer_far, 14, 0.0);
    let mode = SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 0);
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
            start_optical_pulse: gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 14,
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

    // P2-2: A 0-pulse `PreTriggerMotorCmd` gets no free noise resample and leaves extra_pre_s1_mwh == 0.
    struct PreS1Probe {
        noop_cmd: bool,
        seen_cached_dz: f64,
    }
    impl FrameAfController for PreS1Probe {
        fn name(&self) -> &str {
            "pre_s1_probe"
        }
        fn reset(&mut self, _ctx: &FrameControllerContext) {}
        fn observe_pre_s1(&mut self, obs: &AfFrameObs) -> Option<PreTriggerMotorCmd> {
            self.noop_cmd.then_some(PreTriggerMotorCmd {
                target_pulse: obs.obs.commanded_pulse,
                via_pulse: None,
                max_pps: 1_500,
            })
        }
        fn on_s1(&mut self, cached_lv: Option<&AfFrameObs>) -> FrameAfCommand {
            self.seen_cached_dz = cached_lv.unwrap().obs.pdaf_zones[0].phase_defocus_um;
            FrameAfCommand::Finish(AfStatus::Locked)
        }
        fn step(&mut self, _obs: &AfFrameObs) -> FrameAfCommand {
            FrameAfCommand::Finish(AfStatus::Locked)
        }
    }
    let sc = jump_67p_scene(6.0, 0.55);
    let opts = Gr4EpisodeOpts {
        start_optical_pulse: gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 40,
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
    impl FrameAfController for WaitProbe {
        fn name(&self) -> &str {
            "wait_probe"
        }
        fn reset(&mut self, _ctx: &FrameControllerContext) {}
        fn on_s1(&mut self, _cached_lv: Option<&AfFrameObs>) -> FrameAfCommand {
            FrameAfCommand::WaitFrames {
                mode_req: None,
                coadd_frames: 1,
                discard_inflight: self.discard,
            }
        }
        fn step(&mut self, obs: &AfFrameObs) -> FrameAfCommand {
            self.first_dz = obs.obs.pdaf_zones[0].phase_defocus_um;
            FrameAfCommand::Finish(AfStatus::Locked)
        }
    }
    let mut pan_sc = jump_67p_scene(6.0, 0.65);
    pan_sc.pre_s1_pan_bias_um = 280.0;
    let pan_opts = Gr4EpisodeOpts {
        start_optical_pulse: gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS,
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
    use gr_af_core::{FrontierController, FrontierParams, FrontierRung};

    // (a) P2-2 triangular ramp monotonicity: `2500 pps` is globally time-optimal across every
    // `dp` (including `12..=31p`, specifically `19p @ 1949 pps` vs `2500 pps`).
    for dp in 1u32..=220 {
        let t_best = actuator_drive_ms(
            gr_af_core::profiles::RICOH_GR4.actuator(),
            dp,
            gr_af_core::profiles::ricoh_gr4::MAX_SLEW_SPS,
            false,
        );
        for pps in [100u16, 400, 1_000, 1_500, 1_750, 1_949, 1_950, 2_200, 2_499] {
            let t = actuator_drive_ms(gr_af_core::profiles::RICOH_GR4.actuator(), dp, pps, false);
            assert!(
                t + 1e-12 >= t_best,
                "P2-2 violation at dp={dp}, pps={pps}: {t:.6} < 2500pps {t_best:.6}"
            );
        }
        if dp < 220 {
            let t_next = actuator_drive_ms(
                gr_af_core::profiles::RICOH_GR4.actuator(),
                dp + 1,
                gr_af_core::profiles::ricoh_gr4::MAX_SLEW_SPS,
                false,
            );
            assert!(t_next + 1e-12 >= t_best, "non-monotone in dp={dp}");
        }
    }
    let t19_1949 = actuator_drive_ms(gr_af_core::profiles::RICOH_GR4.actuator(), 19, 1_949, false);
    let t19_2500 = actuator_drive_ms(gr_af_core::profiles::RICOH_GR4.actuator(), 19, 2_500, false);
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
            start_optical_pulse: gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS,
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
    p_same.execute(FrameAfCommand::MoveTo {
        target_pulse: gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 40,
        max_pps: gr_af_core::profiles::ricoh_gr4::MAX_SLEW_SPS,
        flyby: true,
        mode_req: Some(SensorModeRequest::new(SensorReadoutMode::Sm23Caf200, 0)),
        in_motion_read: true,
    });
    let t_mid_same = p_same.time_ms;
    p_same.execute(FrameAfCommand::MoveAndFinish {
        via_pulse: None,
        target_pulse: gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 60,
        max_pps: gr_af_core::profiles::ricoh_gr4::MAX_SLEW_SPS,
        confirm_frame: false,
        status: AfStatus::Locked,
    });
    let dt_same_tail = p_same.time_ms - t_mid_same;
    assert!(
        dt_same_tail
            < 8.0
                + gr_af_core::profiles::ricoh_gr4::SETTLE_MS
                + gr_af_core::profiles::ricoh_gr4::RAMP_MS
                - 1.0,
        "same-dir H8 retarget paid redundant settle+ramp: {dt_same_tail:.3} ms"
    );
    assert_eq!(
        p_same.optical_pulse,
        gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 60
    );

    let mut p_rev = mk();
    p_rev.execute(FrameAfCommand::MoveTo {
        target_pulse: gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 40,
        max_pps: gr_af_core::profiles::ricoh_gr4::MAX_SLEW_SPS,
        flyby: true,
        mode_req: Some(SensorModeRequest::new(SensorReadoutMode::Sm23Caf200, 0)),
        in_motion_read: true,
    });
    let t_mid_rev = p_rev.time_ms;
    p_rev.execute(FrameAfCommand::MoveAndFinish {
        via_pulse: None,
        target_pulse: gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 20,
        max_pps: gr_af_core::profiles::ricoh_gr4::MAX_SLEW_SPS,
        confirm_frame: false,
        status: AfStatus::Locked,
    });
    let dt_rev_tail = p_rev.time_ms - t_mid_rev;
    let min_rev_ms = gr_af_core::profiles::ricoh_gr4::SETTLE_MS
        + actuator_drive_ms(
            gr_af_core::profiles::RICOH_GR4.actuator(),
            20,
            gr_af_core::profiles::ricoh_gr4::MAX_SLEW_SPS,
            false,
        )
        + gr_af_core::profiles::ricoh_gr4::SETTLE_MS;
    assert!(
        dt_rev_tail + 1e-9 >= min_rev_ms,
        "H8 reversal skipped stop-settle+ramp: {dt_rev_tail:.3} < {min_rev_ms:.3}"
    );
    assert_eq!(
        p_rev.optical_pulse,
        gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 32
    );

    // (c) Zero-undercut invariant: across all 5 EVs, no 0-mWh `FrontierController` (F1..F5)
    // may ever lock faster than `PhysicsOracleEnvelope` (with pre-S1 LV).
    for ev in [12.0, 6.0, 2.0, 0.0, -2.0] {
        let sc = jump_67p_scene(ev, 0.55);
        let opts = Gr4EpisodeOpts {
            start_optical_pulse: gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 67,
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
                                true_backlash_pulses: i32::from(
                                    gr_af_core::profiles::ricoh_gr4::NOMINAL_BACKLASH_STEPS,
                                ),
                                subject_ext_um_at_s1: 0.0,
                                subject_ext_vel_um_per_ms: 0.0,
                                n_eff_pdaf_px: 432.0,
                                scene_contrast: 0.55,
                                read_noise_e: gr_af_core::profiles::ricoh_gr4::READ_NOISE_E,
                                pre_s1_mode: OraclePreS1Mode::WithPreS1,
                            },
                            &mut SimRng::from_seed(0x0AC1_0000 ^ k),
                        )
                        .latency_ms
                })
                .collect();
            o_ts.sort_by(|a, b| a.total_cmp(b));
            let oracle_p50 = o_ts[o_ts.len() / 2];
            for rung in FrontierRung::ZERO_PRE_S1_LADDER {
                let mut ts = Vec::with_capacity(33);
                for k in 0u64..33 {
                    let mut ctrl = FrontierController::new(FrontierParams::from_alpha(rung, alpha));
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
                        let mech_floor = gr_af_core::profiles::ricoh_gr4::MIN_COMPUTE_MS
                            + actuator_drive_ms(
                                gr_af_core::profiles::RICOH_GR4.actuator(),
                                pl.total_pulses,
                                gr_af_core::profiles::ricoh_gr4::MAX_SLEW_SPS,
                                false,
                            )
                            + gr_af_core::profiles::ricoh_gr4::SETTLE_MS;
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
        aperture_stopdown_ms, decode_vision_seqlock_q16, frontier_state_bytes,
        pre_trigger_move_energy, shutter_open_breakdown, FrontierController, FrontierParams,
        FrontierRung, VisionSeqlockBox, VisionSeqlockFallback, VisionSeqlockRead,
        VISION_SEQLOCK_MAGIC, VISION_SEQLOCK_MAX_BOXES, VISION_SEQLOCK_VERSION,
    };

    assert!(frontier_state_bytes() <= 512);

    // (a) H9 byte-verified GR IV v1.21 S2 shutter-open model.
    let s2_stock_sm23 = shutter_open_breakdown(
        &gr_af_core::profiles::RICOH_GR4,
        SensorReadoutMode::Sm23Caf200,
        0,
        2.8,
        false,
        false,
    );
    let s2_h9_sm23 = shutter_open_breakdown(
        &gr_af_core::profiles::RICOH_GR4,
        SensorReadoutMode::Sm23Caf200,
        0,
        2.8,
        true,
        false,
    );
    let s2_h9_sm26 = shutter_open_breakdown(
        &gr_af_core::profiles::RICOH_GR4,
        SensorReadoutMode::Sm26Caf400,
        0,
        2.8,
        true,
        false,
    );
    let s2_h9_svr1 = shutter_open_breakdown(
        &gr_af_core::profiles::RICOH_GR4,
        SensorReadoutMode::Sm9Lv60,
        1,
        2.8,
        true,
        false,
    );
    assert!(s2_stock_sm23.sm9_revert_ms >= 16.6 && s2_h9_sm23.sm9_revert_ms == 0.0);
    assert!((s2_h9_sm23.break_color_ms - 2.5).abs() < 0.05);
    assert!((s2_h9_sm26.break_color_ms - 1.25).abs() < 0.05);
    assert!((s2_h9_svr1.svr_reset_ms - 18.0).abs() < 1e-6);
    assert_eq!(
        aperture_stopdown_ms(&gr_af_core::profiles::RICOH_GR4, 2.8),
        0.0
    );
    assert!((aperture_stopdown_ms(&gr_af_core::profiles::RICOH_GR4, 3.2) - 31.9).abs() < 0.2);
    assert!((aperture_stopdown_ms(&gr_af_core::profiles::RICOH_GR4, 16.0) - 73.7).abs() < 0.2);
    assert!(
        aperture_stopdown_ms(&gr_af_core::profiles::RICOH_GR4, 8.0)
            > aperture_stopdown_ms(&gr_af_core::profiles::RICOH_GR4, 5.6)
    );

    // (b) H6 SetFocusCtrlMode(0) active-only energy: 0.0058 mWh per 20p @ 2,500 pps move
    // (`20.77 ms` at `1.0 W`, `0 W` hold), and `<= 2.5%` rolling duty cap on F6 pre-S1 tracking.
    let (active_ms, mwh_20p) = pre_trigger_move_energy(
        gr_af_core::profiles::RICOH_GR4.actuator(),
        20,
        gr_af_core::profiles::ricoh_gr4::MAX_SLEW_SPS,
    );
    assert!(
        (active_ms - 20.77).abs() < 0.05 && (mwh_20p - 0.00577).abs() < 0.0001,
        "20p @ 2500pps active_ms={active_ms:.3}, mWh={mwh_20p:.6}"
    );
    assert_eq!(
        pre_trigger_move_energy(gr_af_core::profiles::RICOH_GR4.actuator(), 0, 2_500),
        (0.0, 0.0)
    );
    let sc = jump_67p_scene(8.0, 0.55);
    let opts = Gr4EpisodeOpts {
        start_optical_pulse: gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 67,
        start_dir: MotorDir::Near,
        s1_phase_u_ms: 8.338,
        tol: Gr4PlantTolerance::nominal(),
        t_s2_capture_overhead_ms: 17.0,
        max_steps: 64,
    };
    let mut f6 =
        FrontierController::new(FrontierParams::from_alpha(FrontierRung::F6PreS1Mode0, 0.55));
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
    impl FrameAfController for StackProbe {
        fn name(&self) -> &str {
            "stack_probe"
        }
        fn reset(&mut self, _ctx: &FrameControllerContext) {}
        fn on_s1(&mut self, _cached: Option<&AfFrameObs>) -> FrameAfCommand {
            FrameAfCommand::WaitFrames {
                mode_req: None,
                coadd_frames: 1,
                discard_inflight: true,
            }
        }
        fn step(&mut self, obs: &AfFrameObs) -> FrameAfCommand {
            let z = obs.zaf_profile.as_ref().expect("zaf profile");
            self.seen_slots.push(z.stacked_slots);
            self.seen_sd.push(z.tap_noise_sigma);
            if self.seen_slots.len() < 4 {
                FrameAfCommand::WaitFrames {
                    mode_req: None,
                    coadd_frames: 1,
                    discard_inflight: false,
                }
            } else {
                FrameAfCommand::Finish(AfStatus::Locked)
            }
        }
        fn phase_strip_stack_cap(&self) -> u8 {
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
    let mut boxes = [VisionSeqlockBox::ZERO; VISION_SEQLOCK_MAX_BOXES];
    boxes[0] = VisionSeqlockBox {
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
    let good = VisionSeqlockRead {
        seq_before: 8,
        seq_after: 8,
        magic: VISION_SEQLOCK_MAGIC,
        version: VISION_SEQLOCK_VERSION,
        src_frame_id: 50,
        n_boxes: 1,
        flags: 0,
        boxes,
    };
    assert!(decode_vision_seqlock_q16(&[good], 52, 14_746, false, roi).is_ok());
    let mut torn = good;
    torn.seq_before = 9;
    assert_eq!(
        decode_vision_seqlock_q16(&[torn, torn], 52, 14_746, false, roi),
        Err(VisionSeqlockFallback::TornSequence)
    );
    let mut bad_hdr = good;
    bad_hdr.magic = 0;
    assert_eq!(
        decode_vision_seqlock_q16(&[bad_hdr], 52, 14_746, false, roi),
        Err(VisionSeqlockFallback::BadMagicOrVersion)
    );
    assert_eq!(
        decode_vision_seqlock_q16(&[good], 60, 14_746, false, roi),
        Err(VisionSeqlockFallback::StaleFrameAge)
    );
    assert_eq!(
        decode_vision_seqlock_q16(&[good], 52, 30_000, false, roi),
        Err(VisionSeqlockFallback::InvalidOrLowConfidence)
    );
    assert_eq!(
        decode_vision_seqlock_q16(&[good], 52, 14_746, true, roi),
        Err(VisionSeqlockFallback::FastPanInvalidated)
    );
    let hit_mask =
        decode_vision_seqlock_q16(&[good], 52, 14_746, false, [10_000, 10_000, 55_000, 55_000])
            .expect("valid overlapping box")
            .tile_mask;
    assert!(hit_mask != 0 && hit_mask < 0x1ff);
    assert_eq!(
        decode_vision_seqlock_q16(&[good], 52, 14_746, false, [0, 0, 4_000, 4_000])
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
        start_optical_pulse: gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 22,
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
    let mut c28 = FrontierController::new(FrontierParams::from_alpha(
        FrontierRung::F5VisionPrior,
        0.85,
    ));
    let mut c80 = FrontierController::new(FrontierParams::from_alpha(
        FrontierRung::F5VisionPrior,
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
        decode_vision_seqlock_prior, decode_vision_seqlock_q16, readout_break_avg_ms,
        FrontierFrame, VisionSeqlockBox, VisionSeqlockFallback, VisionSeqlockRead,
        VISION_SEQLOCK_MAGIC, VISION_SEQLOCK_VERSION,
    };

    // P1-1: signed parabolic sub-tap interpolation on 49-tap ZAF curve.
    let mask_all = (1u64 << PHASE_CORR_TAPS) - 1;
    let mut asym = [0.0f32; PHASE_CORR_TAPS];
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
        let mut gauss = [0.0f32; PHASE_CORR_TAPS];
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
    // velocity-projected `VisionPriorQ16.bbox`, and `SM=20 SVR=1` break-color delay.
    let roi = [0.47, 0.47, 0.53, 0.53];
    let q16 = |v: f64| (v * 65_535.0 + 0.5) as u16;
    let roi_q = roi.map(q16);
    let mk_pkt = |b: [f64; 4], cls: u8, vx_q15: i16| VisionSeqlockRead {
        seq_before: 4,
        seq_after: 4,
        magic: VISION_SEQLOCK_MAGIC,
        version: VISION_SEQLOCK_VERSION,
        src_frame_id: 100,
        n_boxes: 1,
        flags: 0,
        boxes: [
            VisionSeqlockBox {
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
            VisionSeqlockBox::ZERO,
            VisionSeqlockBox::ZERO,
            VisionSeqlockBox::ZERO,
        ],
    };
    let sc = jump_67p_scene(8.0, 0.55);
    let pl = Gr4MultiRatePlant::new_engaged(Gr4PlantInit {
        start_optical_pulse: gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS,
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
        let q = decode_vision_seqlock_q16(&[pkt], 101, 12_452, false, roi_q).unwrap();
        assert_eq!(q.tile_mask, expected_mask, "q16 mask for {bbox:?}");
        let sp = decode_vision_seqlock_prior(&[pkt], 101, 12_452, false, roi).unwrap();
        let mut o = base_obs.clone();
        o.subject_prior = Some(sp);
        let fr = FrontierFrame::from_obs(&o, None);
        assert_eq!(
            fr.subj_tile_mask, expected_mask,
            "from_obs mask for {bbox:?}"
        );
    }
    assert_eq!(
        decode_vision_seqlock_q16(
            &[mk_pkt([0.49, 0.49, 0.51, 0.51], 2, 0)],
            101,
            12_452,
            false,
            roi_q
        ),
        Err(VisionSeqlockFallback::InvalidOrLowConfidence)
    );
    let q_lead = decode_vision_seqlock_q16(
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
        (readout_break_avg_ms(SensorReadoutMode::Sm20Caf50, 1)
            - 2.0 * readout_break_avg_ms(SensorReadoutMode::Sm20Caf50, 0))
        .abs()
            < 1e-6
    );

    // P1-3: S1 in-motion fly-by mode switch uses `switch_ready_ms = (T_LV - u) + mask_ms` and
    // clears `cruise_pps` when the motor finishes before post-mask `T_VD` completes.
    let mut p_s1 = pl.clone();
    p_s1.execute(FrameAfCommand::MoveTo {
        target_pulse: gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 16,
        max_pps: gr_af_core::profiles::ricoh_gr4::MAX_SLEW_SPS,
        flyby: true,
        in_motion_read: true,
        mode_req: Some(SensorModeRequest::new(SensorReadoutMode::Sm23Caf200, 0)),
    });
    let expected_s1_ms = gr_af_core::profiles::ricoh_gr4::PHASE_COMPUTE_MS
        + (SensorReadoutMode::Sm9Lv60.period_ms(0) - 8.338)
        + 2.0 * SensorReadoutMode::Sm23Caf200.period_ms(0);
    assert!(
        (p_s1.time_ms - expected_s1_ms).abs() < 0.02 && p_s1.cruise_pps == 0,
        "t={:.3} vs expected {:.3} ms, cruise_pps={}",
        p_s1.time_ms,
        expected_s1_ms,
        p_s1.cruise_pps
    );

    // P2-4a: `ZafWaveRegimeRing` flushes on `motor_dir` reversal at identical `commanded_pulse`
    // and caps total stacked raw frames at `PHASE_WAVE_RING_SLOTS` (8).
    let mut ring = ZafWaveRegimeRing::new();
    let taps = [0.5f32; PHASE_CORR_TAPS];
    let base_meta = ZafWaveSlotMeta {
        commanded_pulse: 100,
        motor_dir: MotorDir::Near,
        mode: SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 0),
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
        decode_vision_seqlock_prior(
            &[mk_pkt([0.47, 0.47, 0.49, 0.49], 0, 0)],
            101,
            12_452,
            false,
            roi,
        )
        .unwrap(),
    );
    let opts = Gr4EpisodeOpts {
        start_optical_pulse: gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 55,
        start_dir: MotorDir::Far,
        s1_phase_u_ms: 8.338,
        tol: Gr4PlantTolerance::nominal(),
        t_s2_capture_overhead_ms: 17.0,
        max_steps: 32,
    };
    let mut d_a = HybridLadderController::new(HybridLadderParams::canonical(
        HybridLadderRung::L4L2L1FastVerify,
    ));
    let mut d_b = HybridLadderController::new(HybridLadderParams::canonical(
        HybridLadderRung::L4L2L1FastVerify,
    ));
    let (pa, sa) = run_gr4_regime_episode(&mut d_a, &sc, opts, &mut SimRng::from_seed(999));
    let (pb, sb) = run_gr4_regime_episode(&mut d_b, &sc_with, opts, &mut SimRng::from_seed(999));
    assert_eq!(
        (sa, pa.optical_pulse, pa.time_ms.to_bits()),
        (sb, pb.optical_pulse, pb.time_ms.to_bits())
    );
}

#[test]
fn m2d_raw_u16_ring_cap8_pulse_dir_flush_pan_shift_clip_and_causal_pre_s1_age() {
    use gr_af_core::readout::encode_phase_strip_u16;

    // 1. Canonical 16-bit ZafWaveData saturation code: `encode_phase_strip_u16(0.98) == 48,497`.
    assert_eq!(
        encode_phase_strip_u16(0.98),
        gr_af_core::profiles::ricoh_gr4::PHASE_ADC_CLIP_U16
    );
    assert_eq!(gr_af_core::profiles::ricoh_gr4::PHASE_ADC_CLIP_U16, 48_497);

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
        mode: SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 0),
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
    lu[20] = gr_af_core::profiles::ricoh_gr4::PHASE_ADC_CLIP_U16;
    ru[24] = gr_af_core::profiles::ricoh_gr4::PHASE_ADC_CLIP_U16 + 100;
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
        start_optical_pulse: gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 30,
        start_dir: MotorDir::Near,
        ev: 6.0,
        af_aperture_f: 2.8,
        shooting_aperture_f: 2.8,
        s1_phase_u_ms: 9.5,
        tol: Gr4PlantTolerance::nominal(),
        l1_unlocked: true,
    });
    let mut rng = SimRng::from_seed(4242);
    let exp_ms = exposure_time_s(
        &gr_af_core::profiles::RICOH_GR4,
        6.0,
        2.8,
        plant.active_mode(),
    ) * 1e3;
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

#[test]
fn m2d_r2_single_photon_realization_no_double_dr_and_crn_rng_parity() {
    let spec = CameraModel::Kb636.spec();
    let cal = SensorNoiseCalibration::load(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/sensor_noise_calibration.json"),
    )
    .unwrap();
    let geom = PatchGeometry::default();
    let (pw, rpt) = (geom.pdaf_w(), geom.pdaf_rows_per_tile);
    let flat = NoiselessFrame {
        full: vec![0.18f32; geom.full_w() * geom.full_h()],
        pdaf_left: Some(vec![0.18f32; 3 * rpt * pw]),
        pdaf_right: Some(vec![0.18f32; 3 * rpt * pw]),
    };
    let tol = Gr4PlantTolerance {
        backlash_delta_pulses: 0,
        read_noise_scale: 1.0,
        cal_offset_pulses: 2.0,
        phase_gain_scale: 1.07,
    };
    let mode = SensorModeRequest::new(gr_af_core::SensorReadoutMode::Sm9Lv60, 0);
    let (true_exp, nom_exp) = gr4_mode_exposures(
        &cal,
        &spec,
        2.0,
        2.8,
        ReadNoiseMode::OpticalBlack,
        mode,
        tol,
    );
    let pearson = |a: &[f64], b: &[f64]| -> f64 {
        let n = a.len() as f64;
        let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
        let (mut sab, mut sa, mut sb) = (0.0, 0.0, 0.0);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (dx, dy) = (x - ma, y - mb);
            sab += dx * dy;
            sa += dx * dx;
            sb += dy * dy;
        }
        sab / (sa * sb).sqrt().max(1e-18)
    };
    let mk_plant = |ev: f64| {
        Gr4MultiRatePlant::new_engaged(Gr4PlantInit {
            start_optical_pulse: gr_af_core::profiles::ricoh_gr4::INFINITY_POS_STEPS + 30,
            start_dir: MotorDir::Near,
            ev,
            af_aperture_f: 2.8,
            shooting_aperture_f: 2.8,
            s1_phase_u_ms: 0.0,
            tol,
            l1_unlocked: true,
        })
    };
    // P1-1(a): 2D RGB-D with non-zero gyro[0] + DR cal_offset + pan_parallax + k in {1, 3}:
    // `zaf_raw` and `scratch.noisy_left/right` share 1x photon realization (r > 0.9999 on
    // zero-contrast flat field -> zero independent noise draw), and caller `rng` stays
    // bit-identical whether `raw_u16` is enabled or disabled.
    for &coadd in &[1u8, 3u8] {
        let plant = mk_plant(2.0);
        let params = Gr4Readout2dParams {
            geom: &geom,
            true_exposure: &true_exp,
            nominal_exposure: &nom_exp,
            roi_bbox_norm: [0.44, 0.44, 0.56, 0.56],
            mode,
            timestamp_ms: 16.0,
            frame_age_ms: 2.0,
            is_pre_s1_cached: false,
            coadded_frames: coadd,
            gyro_rad_s: [0.006, -0.004],
            corr_mode: CorrelationMode::Sad,
            in_motion_blur_um: 0.0,
            lens_velocity_pps: 0.0,
            pan_parallax_bias_um: 9.0,
            subject_hint: None,
            raw_pdaf_lr: None,
        };
        let (mut sc_off, mut sc_on) = (ReadoutScratch::default(), ReadoutScratch::default());
        let (mut ring_off, mut ring_on) =
            (ZafWave2dRing::new(), ZafWave2dRing::with_raw_strips(true));
        let (mut r_off, mut r_on) = (
            SimRng::from_seed(0xA11C_E101),
            SimRng::from_seed(0xA11C_E101),
        );
        let _ = sample_gr4_frame_2d_with_ring(
            &flat,
            &plant,
            &params,
            &mut sc_off,
            Some(&mut ring_off),
            8,
            &mut r_off,
        );
        let f_on = sample_gr4_frame_2d_with_ring(
            &flat,
            &plant,
            &params,
            &mut sc_on,
            Some(&mut ring_on),
            8,
            &mut r_on,
        );
        assert_eq!(
            r_off.next_u64(),
            r_on.next_u64(),
            "caller rng diverged (k={coadd})"
        );
        let rw = f_on.zaf_raw.expect("zaf_raw");
        assert_eq!(rw.stack_n, coadd);
        let n = 3 * rpt * pw;
        let raw_l: Vec<f64> = rw.left_sum[..n].iter().map(|&v| f64::from(v)).collect();
        let scr_l: Vec<f64> = sc_on.noisy_left[..n]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let raw_r: Vec<f64> = rw.right_sum[..n].iter().map(|&v| f64::from(v)).collect();
        let scr_r: Vec<f64> = sc_on.noisy_right[..n]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        // After uniform sub-pixel resampling for `cal_offset + pan_parallax + gyro`, check
        // unshifted baseline (`tol = nominal`, `gyro = 0`, `pan = 0`) is r > 0.99999 and
        // shifted sample matches the same single realization (aligned interior columns).
        assert!(
            pearson(&raw_l[4..pw - 4], &scr_l[4..pw - 4]) > 0.9999
                && pearson(&raw_r[4..pw - 4], &scr_r[4..pw - 4]) > 0.9999,
            "k={coadd}: zaf_raw and PDSP/ZAF49 did not share single noisy draw"
        );
    }
    // P1-1(b): No double-applied `cal_offset_um + pan_parallax_bias_um` between `raw_pdaf_lr`
    // (forward-optics DR) and `frame.pdaf_{left,right}` (non-raw path), and F7 `zaf_raw`
    // observes the exact same physical `want_um` in one draw.
    let true_disp = 6.0f64;
    let k_pd = split_pupil_k_pd_um_per_px(&spec.optics, 2.8);
    let bias_um = tol.cal_offset_um() + 12.0;
    let mk_pair = |d: f64| -> (Vec<f32>, Vec<f32>) {
        let (mut l, mut r) = (vec![0.0f32; 3 * rpt * pw], vec![0.0f32; 3 * rpt * pw]);
        for row in 0..(3 * rpt) {
            for x in 0..pw {
                let g = |u: f64| (0.22 + 0.35 * (-0.5 * ((u - 58.0) / 3.2).powi(2)).exp()) as f32;
                l[row * pw + x] = g(x as f64 + 0.5 * d);
                r[row * pw + x] = g(x as f64 - 0.5 * d);
            }
        }
        (l, r)
    };
    let (pl0, pr0) = mk_pair(true_disp);
    let (pl_dr, pr_dr) = mk_pair(true_disp * tol.phase_gain_scale);
    let edge = NoiselessFrame {
        full: vec![0.22f32; geom.full_w() * geom.full_h()],
        pdaf_left: Some(pl0),
        pdaf_right: Some(pr0),
    };
    let (bright_t, bright_n) = gr4_mode_exposures(
        &cal,
        &spec,
        10.0,
        2.8,
        ReadNoiseMode::OpticalBlack,
        mode,
        tol,
    );
    let want_um = true_disp * k_pd * tol.phase_gain_scale + bias_um;
    for with_raw_lr in [false, true] {
        let plant = mk_plant(10.0);
        let params = Gr4Readout2dParams {
            geom: &geom,
            true_exposure: &bright_t,
            nominal_exposure: &bright_n,
            roi_bbox_norm: [0.44, 0.44, 0.56, 0.56],
            mode,
            timestamp_ms: 16.0,
            frame_age_ms: 4.0,
            is_pre_s1_cached: false,
            coadded_frames: 1,
            gyro_rad_s: [0.0, 0.0],
            corr_mode: CorrelationMode::Sad,
            in_motion_blur_um: 0.0,
            lens_velocity_pps: 0.0,
            pan_parallax_bias_um: 12.0,
            subject_hint: None,
            raw_pdaf_lr: with_raw_lr.then_some((pl_dr.as_slice(), pr_dr.as_slice())),
        };
        let mut sc = ReadoutScratch::default();
        let mut ring = ZafWave2dRing::with_raw_strips(true);
        let mut rng = SimRng::from_seed(0xD00B_1E00);
        let fo = sample_gr4_frame_2d_with_ring(
            &edge,
            &plant,
            &params,
            &mut sc,
            Some(&mut ring),
            8,
            &mut rng,
        );
        let z_um = fo.obs.pdaf_zones[4].phase_defocus_um;
        let p_um = f64::from(fo.zaf_profile.expect("zp").pooled_defocus_um);
        let est = gr_af_core::correlate_raw_phase_strips(
            fo.zaf_raw.as_ref().expect("zr"),
            0x01ff,
            gr_af_core::RAW_PYR_FULL,
        );
        let r_um = f64::from(est.defocus_q2) * 0.25;
        let want_r = if with_raw_lr {
            want_um
        } else {
            true_disp * k_pd + bias_um
        };
        assert!(
            (z_um - want_um).abs() < 3.5
                && (p_um - want_um).abs() < 3.5
                && (r_um - want_r).abs() < 3.5,
            "with_raw_lr={with_raw_lr}: z={z_um:.2} p={p_um:.2} r={r_um:.2} want={want_um:.2}/{want_r:.2}"
        );
    }
    // P1-1(c) + P2-1: 14-regime caller `rng` bit-exact parity, shared `zaf_profile`/`zaf_raw`
    // realization (uncorrelated independent draw had r ~ 0 on noise taps), no hidden
    // `in_motion_blur_um` leak, and `ring.slots.clear()` on `hv < 0.12` while `raw_u16` keeps
    // accumulating (`stack_n == 2`).
    let plant = mk_plant(2.0);
    let mut sc = jump_67p_scene(2.0, 0.25);
    let mk = |true_blur: f64, t_mid: f64| Gr4RegimeReadReq {
        mode: plant.active_mode(),
        t_mid_ms: t_mid,
        coadd_frames: 1,
        in_motion_blur_um: true_blur,
        obs_in_motion_blur_um: 0.0,
        lens_velocity_pps: 0.0,
        is_pre_s1_cached: false,
    };
    let (mut rg0, mut rg1, mut rg2) = (
        ZafWaveRegimeRing::new(),
        ZafWaveRegimeRing::with_raw_strips(true),
        ZafWaveRegimeRing::with_raw_strips(true),
    );
    let (mut r0, mut r1, mut r2) = (
        SimRng::from_seed(0x14_0014),
        SimRng::from_seed(0x14_0014),
        SimRng::from_seed(0x14_0014),
    );
    let _ =
        sample_gr4_frame_regime_with_ring(&sc, &plant, mk(0.0, 8.0), Some(&mut rg0), 8, &mut r0);
    let _ =
        sample_gr4_frame_regime_with_ring(&sc, &plant, mk(0.0, 8.0), Some(&mut rg1), 8, &mut r1);
    let _ =
        sample_gr4_frame_regime_with_ring(&sc, &plant, mk(19.0, 8.0), Some(&mut rg2), 8, &mut r2);
    assert_eq!(r0.next_u64(), r1.next_u64(), "14-reg caller rng diverged");
    // Hidden `in_motion_blur_um = 19.0` with `obs_in_motion_blur_um = 0.0` must NOT flush the
    // ring (`stack_n == 2`), whereas observable `obs_in_motion_blur_um = 19.0` flushes to `1`.
    let b2 = sample_gr4_frame_regime_with_ring(
        &sc,
        &plant,
        mk(19.0, 24.675),
        Some(&mut rg2),
        8,
        &mut r2,
    );
    assert_eq!(
        b2.zaf_raw.as_ref().expect("b2").stack_n,
        2,
        "hidden in_motion_blur_um leaked into raw_u16 stationary gate"
    );
    let mut obs_fly = mk(19.0, 41.350);
    obs_fly.obs_in_motion_blur_um = 19.0;
    let b3 = sample_gr4_frame_regime_with_ring(&sc, &plant, obs_fly, Some(&mut rg2), 8, &mut r2);
    assert_eq!(b3.zaf_raw.as_ref().expect("b3").stack_n, 1);
    // Directly compute 49-tap 1D SAD over `fd.zaf_raw.{left_sum, right_sum}` on a pure-noise
    // (`contrast = 1e-4, EV -4`) frame: `zaf_profile.taps` must correlate at `r > 0.99` with
    // `zaf_raw` (an independent photon draw yields `|r| < 0.3`).
    let mut dark = jump_67p_scene(-4.0, 0.04);
    dark.scene_contrast = 1e-4;
    let plant_d = mk_plant(-4.0);
    let mut rgd = ZafWaveRegimeRing::with_raw_strips(true);
    let mut rd = SimRng::from_seed(0xDA2C_0001);
    let fd = sample_gr4_frame_regime_with_ring(
        &dark,
        &plant_d,
        mk(0.0, 8.0),
        Some(&mut rgd),
        8,
        &mut rd,
    );
    let rw_d = fd.zaf_raw.as_ref().expect("fd raw");
    let (zncc_ref, _) = raw_b1_zncc_curve(
        &rw_d.left_sum,
        &rw_d.right_sum,
        &rw_d.left_clip,
        &rw_d.right_clip,
        rw_d,
        0x01ff,
    );
    let zpd = fd.zaf_profile.expect("fd zp");
    let tc: Vec<f64> = zpd.taps.iter().map(|&v| f64::from(v)).collect();
    let tr: Vec<f64> = zncc_ref.iter().map(|&v| f64::from(v)).collect();
    assert!(
        pearson(&tc, &tr) > 0.99999,
        "14-reg zaf_profile/raw noise uncorrelated: r={:.6}",
        pearson(&tc, &tr)
    );
    // Also verify `corr_curve.zncc_bins` matches the exact same `raw_u16` noise realization,
    // and differs from an independent seed (`|r_indep| < 0.5`).
    let mut rgd2 = ZafWaveRegimeRing::with_raw_strips(true);
    let mut rd2 = SimRng::from_seed(0xDA2C_0002);
    let fd2 = sample_gr4_frame_regime_with_ring(
        &dark,
        &plant_d,
        mk(0.0, 8.0),
        Some(&mut rgd2),
        8,
        &mut rd2,
    );
    let tc2: Vec<f64> = fd2
        .zaf_profile
        .expect("fd2 zp")
        .taps
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    assert!(pearson(&tc, &tc2).abs() < 0.5);
    assert_eq!(
        fd.corr_curve.expect("cc").zncc_bins[7],
        zpd.taps.iter().copied().fold(f32::NEG_INFINITY, f32::max)
    );
    // And under noisy estimation error (`scene_contrast = 0.25, EV -2`), `zaf_profile.pooled_defocus_um`
    // and `correlate_raw_phase_strips` share positive photon-noise correlation across seeds.
    let mut reg_e = jump_67p_scene(0.0, 0.25);
    reg_e.hv_ratio = 0.9;
    let plant_e = mk_plant(0.0);
    let (mut ez, mut er) = (Vec::new(), Vec::new());
    for s in 0..64u64 {
        let mut rge = ZafWaveRegimeRing::with_raw_strips(true);
        rge.raw_u16.tex_salt = 0xCAFE_0001;
        let mut re = SimRng::from_seed(0xE220_0000 + s);
        let fe = sample_gr4_frame_regime_with_ring(
            &reg_e,
            &plant_e,
            mk(0.0, 8.0),
            Some(&mut rge),
            8,
            &mut re,
        );
        let est_e = gr_af_core::correlate_raw_phase_strips(
            fe.zaf_raw.as_ref().expect("er"),
            0x01ff,
            gr_af_core::RAW_PYR_MULTISCALE,
        );
        if est_e.sigma_q2 < 3_900 {
            // `zaf_profile.pooled_defocus_um` (1x ZNCC) and `est_e.defocus_q2` (1x/2x/4x ZNCC)
            // share the single `raw_u16` photon draw (vs r~0 for independent fallback draws).
            ez.push(f64::from(fe.zaf_profile.expect("ezp").pooled_defocus_um));
            er.push(f64::from(est_e.defocus_q2) * 0.25);
        }
    }
    assert!(
        ez.len() >= 24 && pearson(&ez, &er) > 0.55,
        "14-reg pdaf_zones/zaf_raw independent draws: n={} r={:.3}",
        ez.len(),
        pearson(&ez, &er)
    );
    assert!(
        (ez[0] - er[0]).abs() < 35.0 && ez[0].signum() == er[0].signum(),
        "14-reg pdaf_zones/zaf_raw sign mismatch: z={:.2} r={:.2}",
        ez[0],
        er[0]
    );
    sc.hv_ratio = 0.05;
    let low_hv =
        sample_gr4_frame_regime_with_ring(&sc, &plant, mk(0.0, 24.675), Some(&mut rg1), 8, &mut r1);
    assert!(low_hv.zaf_profile.is_none());
    assert_eq!(low_hv.zaf_raw.expect("raw preserved").stack_n, 2);
}
