//! End-to-end multi-camera closed-loop integration & physical sense-check suite:
//! - Ricoh GR IV, GR III, GR IIIx (1D masked PDAF + stepper + IBIS + leaf shutter)
//! - Fujifilm X100VI (40.2 MP 3.04 µm X-Trans 5 HR, fixed 23 mm f/2 unit-focus, 4-stop ND, IBIS)
//! - Fujifilm X-T30 III + XF 23mm f/2 R WR (26.1 MP 3.76 µm X-Trans 4, fast internal-focus, no IBIS)
//! - Fujifilm X-T30 III + XC 15-45mm f/3.5-5.6 OIS PZ (variable-aperture zoom + in-lens OIS)
//! - Reference 50 mm f/1.4 full-frame Dual-Pixel + VCM (0.5-step backlash, 100% coverage)
//! - Reference 23 mm f/2.0 compact CDAF-only (`PhaseDetectSpec::None`, 14-step stepper)

use gr_af_core::{
    profiles, ActuatorKind, AfStatus, CameraProfile, CfaPattern, ComputeIsa, FocusMechanism,
    HybridAfController, MountKind, OperatingMode, PhaseDetectSpec, Stabilization,
};
use gr_sim_camera::{
    load_camera_profile, load_camera_profile_file, parse_camera_profile_toml, profile_toml_stem,
    workspace_profiles_dir, AnalyticDefocusOptics,
};
use gr_sim_eval::{
    benchmark_camera_profile, run_profile_trial, ProfileEvalOptions, ProfileScenarioKind,
};

#[test]
fn all_eight_profiles_load_from_preset_and_toml_and_reject_invalid_specs() {
    let dir = workspace_profiles_dir();
    for expected in profiles::ALL {
        let id = expected.id.as_str();
        let by_preset = load_camera_profile(id).unwrap_or_else(|e| panic!("preset {id}: {e}"));
        assert_eq!(&by_preset, expected, "preset mismatch for {id}");

        let stem = profile_toml_stem(id);
        let by_slug = load_camera_profile(stem).unwrap_or_else(|e| panic!("slug {stem}: {e}"));
        assert_eq!(&by_slug, expected, "slug mismatch for {stem}");

        let path = dir.join(format!("{stem}.toml"));
        let by_file =
            load_camera_profile_file(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert_eq!(
            &by_file,
            expected,
            "TOML != const parity drift for {}",
            path.display()
        );
    }

    assert!(load_camera_profile("nonexistent_camera_xyz").is_err());

    let gr4_toml =
        std::fs::read_to_string(dir.join("ricoh-gr-iv.toml")).expect("read ricoh-gr-iv.toml");
    for (label, bad) in [
        (
            "non_positive_focal",
            gr4_toml.replace("focal_length_mm = 18.3", "focal_length_mm = 0.0"),
        ),
        (
            "inverted_aperture",
            gr4_toml.replace("min_f_number = 2.8", "min_f_number = 22.0"),
        ),
        (
            "inverted_pos_bounds",
            gr4_toml.replace("pos_min_steps = -160", "pos_min_steps = 500"),
        ),
        (
            "negative_backlash",
            gr4_toml.replace("backlash_steps = 10.0", "backlash_steps = -1.0"),
        ),
        (
            "negative_read_noise",
            gr4_toml.replace("read_noise_e = 1.1", "read_noise_e = -0.1"),
        ),
        (
            "unknown_field_denied",
            format!("{gr4_toml}\nextra_unrecognized_key = 42\n"),
        ),
    ] {
        assert!(
            parse_camera_profile_toml(&bad, label).is_err(),
            "expected invalid TOML '{label}' to fail closed"
        );
    }
}

#[test]
fn all_profiles_converge_cleanly_across_regimes_modes_and_domain_randomization() {
    let nominal = ProfileEvalOptions::default();
    let dr = ProfileEvalOptions {
        domain_randomization: true,
        ..nominal
    };

    for profile in profiles::ALL {
        let id = profile.id.as_str();
        let report = benchmark_camera_profile(profile, 12, 10_000, &nominal, true);
        assert_eq!(report.hybrid.safety_violations, 0, "{id} safety");
        assert_eq!(report.baseline.safety_violations, 0, "{id} base safety");
        assert!(
            report.hybrid.false_lock_pct <= 3.0,
            "{id} hybrid FL% too high: {:.2}%",
            report.hybrid.false_lock_pct
        );
        assert!(
            report.hybrid.false_lock_pct < report.baseline.false_lock_pct,
            "{id} hybrid FL% ({:.2}%) should beat baseline ({:.2}%)",
            report.hybrid.false_lock_pct,
            report.baseline.false_lock_pct
        );
        assert!(report.hybrid.p50_lock_ms.is_finite() && report.hybrid.p50_lock_ms > 0.0);
        assert!(report.hybrid.mean_mtf50_ratio.is_finite() && report.hybrid.mean_mtf50_ratio > 0.3);
        assert_eq!(report.operating_modes.len(), OperatingMode::ALL.len());
        for m in &report.operating_modes {
            assert_eq!(m.scorecard.safety_violations, 0, "{id}/{:?}", m.mode);
            assert!(
                m.scorecard.p50_lock_ms.is_finite() && m.scorecard.mean_energy_mj.is_finite(),
                "{id}/{:?} non-finite metrics",
                m.mode
            );
        }

        // Domain randomization tolerance check.
        let dr_rep = benchmark_camera_profile(profile, 8, 20_000, &dr, false);
        assert_eq!(dr_rep.hybrid.safety_violations, 0, "{id} DR safety");
        assert!(
            dr_rep.hybrid.false_lock_pct <= 6.0,
            "{id} DR FL% too high: {:.2}%",
            dr_rep.hybrid.false_lock_pct
        );
    }
}

#[test]
fn dual_pixel_vcm_and_cdaf_only_extremes_behave_physically() {
    let opts = ProfileEvalOptions::default();
    let optics = AnalyticDefocusOptics::default();

    // (a) Full-frame Dual-Pixel + VCM (0.5-step backlash, 100% coverage) vs sparse 1D masked-PDAF:
    // faster P50 lock, fewer reversals, and zero stepper anti-backlash `MoveVia` detours.
    assert_eq!(
        profiles::REF_FF_DUALPIXEL.actuator().kind,
        ActuatorKind::Vcm
    );
    assert!(matches!(
        profiles::REF_FF_DUALPIXEL.phase_detect(),
        PhaseDetectSpec::DualPixel(_)
    ));
    let dp = benchmark_camera_profile(&profiles::REF_FF_DUALPIXEL, 16, 30_000, &opts, false);
    let gr4 = benchmark_camera_profile(&profiles::RICOH_GR4, 16, 30_000, &opts, false);
    assert!(
        dp.hybrid.p50_lock_ms < gr4.hybrid.p50_lock_ms,
        "Dual-Pixel+VCM P50 ({:.1} ms) must beat sparse 1D masked-PDAF+stepper ({:.1} ms)",
        dp.hybrid.p50_lock_ms,
        gr4.hybrid.p50_lock_ms
    );
    assert!(
        dp.hybrid.mean_reversals < gr4.hybrid.mean_reversals,
        "low-lash VCM reversals ({:.2}) must be below 10-step stepper ({:.2})",
        dp.hybrid.mean_reversals,
        gr4.hybrid.mean_reversals
    );
    assert_eq!(
        dp.hybrid.total_via_commands, 0,
        "0.5-step VCM must never emit 2-leg anti-backlash MoveVia commands"
    );
    assert!(dp.hybrid.hit_crit_pct >= 65.0 && dp.hybrid.false_lock_pct <= 2.0);

    // Phase-only precision comparison on bright static targets: Dual-Pixel has far smaller
    // first-frame phase sigma (in CoC-normalized units) than sparse 1D masked-PDAF.
    let mut dp_ctrl = HybridAfController::for_profile(&profiles::REF_FF_DUALPIXEL);
    let mut gr4_ctrl = HybridAfController::for_profile(&profiles::RICOH_GR4);
    let dp_bright = run_profile_trial(
        &profiles::REF_FF_DUALPIXEL,
        ProfileScenarioKind::DaylightStatic,
        42,
        &opts,
        &optics,
        &mut dp_ctrl,
    );
    let gr4_bright = run_profile_trial(
        &profiles::RICOH_GR4,
        ProfileScenarioKind::DaylightStatic,
        42,
        &opts,
        &optics,
        &mut gr4_ctrl,
    );
    let dp_sigma_dof = dp_bright.first_phase_sigma_um.expect("DP phase")
        / profiles::REF_FF_DUALPIXEL.lens.critical_half_dof_um(1.4);
    let gr4_sigma_dof = gr4_bright.first_phase_sigma_um.expect("GR4 phase")
        / profiles::RICOH_GR4.lens.critical_half_dof_um(2.8);
    assert!(
        dp_sigma_dof < gr4_sigma_dof,
        "Dual-Pixel DoF-normalized phase sigma ({dp_sigma_dof:.3}) must beat 1D masked ({gr4_sigma_dof:.3})"
    );

    // (b) CDAF-only (`PhaseDetectSpec::None`): zero phase samples, clean DfD/CDAF lock on
    // bright/horizontal-stripe static scenes, and zero green-box false locks on featureless walls.
    assert!(matches!(
        profiles::REF_COMPACT_CDAF.phase_detect(),
        PhaseDetectSpec::None
    ));
    let mut cdaf_hits = 0usize;
    let n_static = 20usize;
    for seed in 0..n_static as u64 {
        let mut ctrl = HybridAfController::for_profile(&profiles::REF_COMPACT_CDAF);
        let out = run_profile_trial(
            &profiles::REF_COMPACT_CDAF,
            ProfileScenarioKind::DaylightStatic,
            1_000 + seed,
            &opts,
            &optics,
            &mut ctrl,
        );
        assert_eq!(out.first_phase_sigma_um, None);
        assert_eq!(out.safety_violations, 0);
        assert!(out.coc_um.is_finite() && out.latency_ms.is_finite());
        if out.hit_std {
            cdaf_hits += 1;
        }
        assert!(!out.false_lock, "CDAF false lock on bright seed {seed}");
    }
    assert!(
        cdaf_hits >= 14,
        "CDAF-only bright static convergence too low: {cdaf_hits}/{n_static}"
    );

    for seed in 0..12u64 {
        let mut ctrl = HybridAfController::for_profile(&profiles::REF_COMPACT_CDAF);
        let out = run_profile_trial(
            &profiles::REF_COMPACT_CDAF,
            ProfileScenarioKind::HorizontalTexture,
            2_000 + seed,
            &opts,
            &optics,
            &mut ctrl,
        );
        assert_eq!(out.first_phase_sigma_um, None);
        assert_eq!(out.safety_violations, 0);
        assert!(!out.false_lock);
    }

    // Pure-noise dark frames with `PhaseDetectSpec::None` and empty `pdaf_zones` must never
    // false-lock, panic, or divide by zero.
    let mut dark_ctrl = HybridAfController::for_profile(&profiles::REF_COMPACT_CDAF);
    let dark_out = run_profile_trial(
        &profiles::REF_COMPACT_CDAF,
        ProfileScenarioKind::NightLowLight,
        3_000,
        &ProfileEvalOptions {
            nd_engaged: false,
            ..opts
        },
        &optics,
        &mut dark_ctrl,
    );
    assert_eq!(dark_out.first_phase_sigma_um, None);
    assert_eq!(dark_out.safety_violations, 0);
    assert_ne!(dark_out.status, AfStatus::Locked);
    assert!(!dark_out.false_lock);
}

#[test]
fn fujifilm_x100vi_and_xt30iii_physical_and_closed_loop_sense_checks() {
    let x100 = &profiles::FUJI_X100VI;
    let xt30_23 = &profiles::FUJI_XT30III;
    let xt30_zoom15 = &profiles::FUJI_XT30III_XC15_45;
    let gr4 = &profiles::RICOH_GR4;

    // 1. Sensor CFA, compute ISA, mount & pixel-pitch -> CoC proportionality.
    assert_eq!(x100.sensor().cfa, CfaPattern::XTrans6x6);
    assert_eq!(xt30_23.sensor().cfa, CfaPattern::XTrans6x6);
    assert_eq!(gr4.sensor().cfa, CfaPattern::Bayer2x2);
    assert_eq!(x100.compute().isa, ComputeIsa::Arm64Neon);
    assert_eq!(xt30_23.compute().isa, ComputeIsa::Arm64Neon);
    assert_eq!(x100.body.mount, MountKind::Fixed);
    assert_eq!(xt30_23.body.mount, MountKind::Interchangeable);
    assert_eq!(x100.lens.focus_mechanism, FocusMechanism::UnitFocus);
    assert_eq!(xt30_23.lens.focus_mechanism, FocusMechanism::InternalFocus);
    assert!((x100.lens.built_in_nd_stops - 4.0).abs() < 1e-9);

    let pitch_ratio = x100.sensor().pixel_pitch_um / gr4.sensor().pixel_pitch_um; // 3.04 / 3.76
    let coc_ratio = x100.lens.coc_limit_um / gr4.lens.coc_limit_um;
    assert!(
        (coc_ratio - pitch_ratio).abs() < 0.02,
        "X100VI/GR4 CoC ratio {coc_ratio:.3} must track pixel-pitch ratio {pitch_ratio:.3}"
    );
    assert!(
        (x100.lens.coc_limit_um / xt30_23.lens.coc_limit_um - pitch_ratio).abs() < 0.02,
        "X100VI 40.2MP must tighten critical CoC proportionally vs X-T30 III 26.1MP"
    );

    // 2. Composable interchangeable body + lens attachment (`CameraProfile::with_lens`).
    let composed_23 = CameraProfile::with_lens(
        "fuji_xt30iii",
        "Fujifilm X-T30 III + XF 23mm f/2 R WR",
        profiles::bodies::FUJI_XT30III_BODY,
        profiles::lenses::FUJI_XF_23_F2_R_WR,
    )
    .expect("compose X-T30 III + XF 23mm f/2");
    assert_eq!(composed_23.lens.focal_length_mm, 23.0);
    assert_eq!(composed_23.effective_stabilization(), Stabilization::None);

    let composed_zoom = CameraProfile::with_lens(
        "fuji_xt30iii_xc15_45",
        "Fujifilm X-T30 III + XC 15-45mm f/3.5-5.6 OIS PZ",
        profiles::bodies::FUJI_XT30III_BODY,
        profiles::lenses::FUJI_XC_15_45_OIS_PZ,
    )
    .expect("compose X-T30 III + XC 15-45 OIS");
    assert_eq!(
        composed_zoom.effective_stabilization(),
        Stabilization::LensOis
    );
    // Putting an OIS lens onto an IBIS body promotes automatically to CoordinatedIbisOis.
    let mut ibis_x_body = profiles::bodies::FUJI_XT30III_BODY;
    ibis_x_body.stabilization = Stabilization::Ibis;
    ibis_x_body.ibis_max_shift_um = 4_500.0;
    let coord = CameraProfile::with_lens(
        "fuji_ibis_xc15_45",
        "Fujifilm IBIS + XC 15-45 OIS",
        ibis_x_body,
        profiles::lenses::FUJI_XC_15_45_OIS_PZ,
    )
    .expect("compose IBIS + OIS");
    assert_eq!(
        coord.effective_stabilization(),
        Stabilization::CoordinatedIbisOis
    );
    assert!(
        coord.stabilization_residual_factor() < x100.stabilization_residual_factor()
            && x100.stabilization_residual_factor() < composed_zoom.stabilization_residual_factor()
            && composed_zoom.stabilization_residual_factor()
                < xt30_23.stabilization_residual_factor()
    );

    // 3. Same 23 mm f/2.0 optics, fast low-lash internal-focus XF 23mm f/2 on X-T30 III vs
    //    slower higher-lash external unit-focus X100VI: X-T30 III locks markedly faster with
    //    fewer reversals.
    let opts = ProfileEvalOptions::default();
    let r_x100 = benchmark_camera_profile(x100, 18, 40_000, &opts, false);
    let r_xt30 = benchmark_camera_profile(xt30_23, 18, 40_000, &opts, false);
    assert!(
        r_xt30.hybrid.p50_lock_ms < 0.70 * r_x100.hybrid.p50_lock_ms,
        "X-T30 III + XF23 P50 ({:.1} ms) must lock >30% faster than unit-focus X100VI ({:.1} ms)",
        r_xt30.hybrid.p50_lock_ms,
        r_x100.hybrid.p50_lock_ms
    );
    assert!(
        r_xt30.hybrid.mean_reversals < r_x100.hybrid.mean_reversals,
        "X-T30 III + XF23 (3p lash) reversals ({:.2}) must beat X100VI (18p lash, {:.2})",
        r_xt30.hybrid.mean_reversals,
        r_x100.hybrid.mean_reversals
    );

    // 4. Built-in 4-stop ND on X100VI attenuates photon flux (larger first-frame phase sigma)
    //    while keeping zero safety violations and clean false-lock discipline.
    let nd_opts = ProfileEvalOptions {
        nd_engaged: true,
        ..opts
    };
    let r_x100_nd = benchmark_camera_profile(x100, 14, 40_000, &nd_opts, false);
    assert_eq!(r_x100_nd.hybrid.safety_violations, 0);
    assert!(
        r_x100_nd
            .hybrid
            .mean_first_phase_sigma_um
            .expect("nd sigma")
            > r_x100.hybrid.mean_first_phase_sigma_um.expect("open sigma"),
        "X100VI 4-stop ND must raise photon-limited phase sigma"
    );
    assert!(r_x100_nd.hybrid.false_lock_pct <= 4.0);

    // 5. Variable-aperture zoom XC 15-45mm f/3.5-5.6 OIS PZ at 15 mm vs 45 mm.
    assert!(xt30_zoom15.with_zoom_mm(12.0).is_err());
    assert!(xt30_zoom15.with_zoom_mm(60.0).is_err());
    assert!(x100.with_zoom_mm(35.0).is_err());
    let xt30_zoom45 = xt30_zoom15.with_zoom_mm(45.0).expect("zoom to 45 mm");
    assert!((xt30_zoom45.lens.min_f_number - 5.6).abs() < 1e-6);
    // At 1.5 m subject distance, axial image-plane extension scales as f^2 (~9x from 15->45 mm).
    let ext15 = xt30_zoom15.lens.extension_um(1.5);
    let ext45 = xt30_zoom45.lens.extension_um(1.5);
    assert!(
        ext45 > 8.5 * ext15 && ext45 < 9.5 * ext15,
        "45 mm vs 15 mm extension ratio {:.2} must follow f^2 scaling (~9x)",
        ext45 / ext15
    );
    // Narrower tele aperture widens image-plane critical half-DoF (N * c), while f^2 makes
    // object-space hyperfocal distance much longer at 45 mm than at 15 mm.
    assert!(
        xt30_zoom45.lens.critical_half_dof_um(5.6) > xt30_zoom15.lens.critical_half_dof_um(3.5)
    );
    assert!(
        xt30_zoom45
            .lens
            .hyperfocal_m(5.6, xt30_zoom45.lens.coc_limit_um)
            > 5.0
                * xt30_zoom15
                    .lens
                    .hyperfocal_m(3.5, xt30_zoom15.lens.coc_limit_um)
    );
    let r_z15 = benchmark_camera_profile(xt30_zoom15, 14, 45_000, &opts, false);
    let r_z45 = benchmark_camera_profile(&xt30_zoom45, 14, 45_000, &opts, false);
    assert_eq!(r_z15.hybrid.safety_violations, 0);
    assert_eq!(r_z45.hybrid.safety_violations, 0);
    assert!(r_z15.hybrid.false_lock_pct <= 2.0 && r_z45.hybrid.false_lock_pct <= 3.0);
    assert!(r_z45.hybrid.hit_crit_pct >= 40.0);
}

#[test]
fn monotonic_physical_scaling_aperture_zero_lash_cold_derate_and_missing_sensors() {
    let optics = AnalyticDefocusOptics::default();

    // (a) Narrower aperture monotonically widens half-DoF tolerance, shrinks CoC blur for any
    //     fixed defocus error (`b = |dz| / N`), and maintains/improves closed-loop critical-CoC
    //     hit rate while letting the controller confirm lock in <= time on daylight scenes.
    let p = &profiles::FUJI_XT30III;
    let mut prev_dof = 0.0;
    let mut prev_fixed_coc = f64::INFINITY;
    let mut daylight_hits = Vec::new();
    let mut daylight_p50 = Vec::new();
    for f_num in [2.0, 4.0, 8.0, 11.0] {
        let dof = p.lens.critical_half_dof_um(f_num);
        let fixed_coc = p.lens.coc_diameter_um(40.0, f_num);
        assert!(dof > prev_dof, "half-DoF must grow monotonically with N");
        assert!(
            fixed_coc < prev_fixed_coc,
            "CoC blur at fixed defocus must shrink monotonically with N"
        );
        prev_dof = dof;
        prev_fixed_coc = fixed_coc;

        let opts = ProfileEvalOptions {
            aperture_f: Some(f_num),
            ..ProfileEvalOptions::default()
        };
        let mut hits = 0usize;
        let mut times = Vec::new();
        for seed in 0..30u64 {
            let mut ctrl = HybridAfController::for_profile(p);
            let out = run_profile_trial(
                p,
                ProfileScenarioKind::PortraitWideOpen,
                50_000 + seed,
                &opts,
                &optics,
                &mut ctrl,
            );
            assert_eq!(out.safety_violations, 0);
            assert!(!out.false_lock);
            if out.hit_crit {
                hits += 1;
            }
            times.push(out.latency_ms);
        }
        times.sort_by(f64::total_cmp);
        daylight_hits.push(hits);
        daylight_p50.push(times[times.len() / 2]);
    }
    assert!(
        *daylight_hits.last().unwrap() >= daylight_hits[0] && daylight_hits[0] >= 24,
        "stopped-down hit count must be >= wide-open: {daylight_hits:?}"
    );
    assert!(
        daylight_p50[2] <= daylight_p50[0] + 1.0,
        "wider DoF at f/8 ({:.1} ms) should lock no slower than f/2 ({:.1} ms)",
        daylight_p50[2],
        daylight_p50[0]
    );

    // (b) Zero backlash skips 2-leg anti-backlash reversals completely.
    let mut zero_lash = profiles::RICOH_GR4;
    zero_lash.lens.actuator.backlash_steps = 0.0;
    zero_lash.lens.actuator.hysteresis_steps = 0.0;
    zero_lash.validate().expect("zero-lash profile valid");
    let r_zero = benchmark_camera_profile(
        &zero_lash,
        16,
        55_000,
        &ProfileEvalOptions::default(),
        false,
    );
    let r_lash = benchmark_camera_profile(
        &profiles::RICOH_GR4,
        16,
        55_000,
        &ProfileEvalOptions::default(),
        false,
    );
    assert_eq!(r_zero.hybrid.total_via_commands, 0);
    assert!(r_lash.hybrid.total_via_commands > 0);
    assert!(r_zero.hybrid.mean_reversals < r_lash.hybrid.mean_reversals);

    // (c) Cold-temperature derate slows peak actuator velocity without violating bounds.
    let warm = benchmark_camera_profile(
        &profiles::RICOH_GR4,
        14,
        60_000,
        &ProfileEvalOptions {
            ambient_temp_c: 22.0,
            ..ProfileEvalOptions::default()
        },
        false,
    );
    let cold = benchmark_camera_profile(
        &profiles::RICOH_GR4,
        14,
        60_000,
        &ProfileEvalOptions {
            ambient_temp_c: -10.0,
            ..ProfileEvalOptions::default()
        },
        false,
    );
    assert_eq!(cold.hybrid.safety_violations, 0);
    assert!(
        cold.hybrid.p50_lock_ms > warm.hybrid.p50_lock_ms,
        "cold derate at -10C ({:.1} ms) must slew slower than +22C ({:.1} ms)",
        cold.hybrid.p50_lock_ms,
        warm.hybrid.p50_lock_ms
    );

    // (d) Missing IMU and missing phase-detect sensor both degrade gracefully (0 panics/violations).
    let no_imu = profiles::RICOH_GR4.without_imu();
    no_imu.validate().expect("without_imu valid");
    let r_no_imu =
        benchmark_camera_profile(&no_imu, 12, 65_000, &ProfileEvalOptions::default(), false);
    assert_eq!(r_no_imu.hybrid.safety_violations, 0);
    assert!(r_no_imu.hybrid.hit_crit_pct >= 50.0 && r_no_imu.hybrid.false_lock_pct <= 4.0);

    let no_pdaf = profiles::RICOH_GR4.without_phase_detect();
    no_pdaf.validate().expect("without_phase_detect valid");
    let r_no_pdaf =
        benchmark_camera_profile(&no_pdaf, 12, 65_000, &ProfileEvalOptions::default(), false);
    assert_eq!(r_no_pdaf.hybrid.safety_violations, 0);
    assert_eq!(r_no_pdaf.hybrid.mean_first_phase_sigma_um, None);
    assert!(r_no_pdaf.hybrid.hit_crit_pct >= 25.0 && r_no_pdaf.hybrid.false_lock_pct <= 3.0);
}

#[test]
fn profile_frontier_controller_scales_kinematics_velocity_backlash_and_low_power() {
    use gr_af_core::{
        AfFrameObs, AfObservation, CdafSample, ControllerContext, FrameAfCommand,
        FrameAfController, FrameControllerContext, FrontierController, FrontierParams,
        FrontierRung, MotorDir, PdafZoneSample, ProfileFrontierController, SensorReadoutMode,
    };

    let make_pdaf_obs = |cmd_pulse: i32, dir: MotorDir, defocus_um: f64, ap: f64| -> AfFrameObs {
        let zones: Vec<PdafZoneSample> = (0..9u8)
            .map(|id| PdafZoneSample {
                zone_id: id,
                in_pdaf_region: true,
                phase_defocus_um: defocus_um,
                confidence: 0.96,
                contrast_l: 45.0,
                contrast_r: 45.0,
                pkr: 0.92,
                sigma_um: 4.0,
                hv_ratio: 0.85,
                clipped_fraction: 0.0,
                roi_weight: if id == 4 { 1.0 } else { 0.7 },
            })
            .collect();
        AfFrameObs {
            obs: AfObservation {
                timestamp_ms: 10.0,
                frame_dt_ms: 5.0,
                ev: 10.0,
                commanded_pulse: cmd_pulse,
                motor_dir: dir,
                pdaf_zones: zones,
                cdaf: CdafSample {
                    fv_hi: 120.0,
                    fv_lo: 140.0,
                    luma: 1.0,
                    noise_floor_est: 2.0,
                    detail: None,
                },
                gyro_rad_s: [0.0, 0.0],
                exposure_us: 2_000,
                iso: 100,
                aperture_f: ap,
                roi_norm: [0.5, 0.5],
                coadded_frames: 1,
                subject_hint: None,
            },
            sensor_mode: SensorReadoutMode::Sm23Caf200,
            svr: 0,
            pdaf_enabled: true,
            is_pre_s1_cached: false,
            frame_age_ms: 2.5,
            in_motion_blur_um: 0.0,
            lens_velocity_pps: 0.0,
            caf_gain_q13: [8_192; 4],
            af_aperture_f: ap,
            shooting_aperture_f: ap,
            corr_curve: None,
            zaf_profile: None,
            zaf_raw: None,
            subject_prior: None,
        }
    };

    let extract_move = |cmd: FrameAfCommand| -> (Option<i32>, i32, u16) {
        match cmd {
            FrameAfCommand::MoveTo {
                target_pulse,
                max_pps,
                ..
            }
            | FrameAfCommand::SwitchThenMove {
                target_pulse,
                max_pps,
                ..
            } => (None, target_pulse, max_pps),
            FrameAfCommand::MoveVia {
                via_pulse,
                target_pulse,
                max_pps,
                ..
            } => (Some(via_pulse), target_pulse, max_pps),
            FrameAfCommand::MoveAndFinish {
                via_pulse,
                target_pulse,
                max_pps,
                ..
            } => (via_pulse, target_pulse, max_pps),
            other => panic!("expected motor move command, got {other:?}"),
        }
    };

    // 1. LowPower strictly disables opt-in pre-S1 motor drive (`supports_pre_s1_mode0 == false`
    //    and `observe_pre_s1 == None` even across 12 stationary preview frames).
    for p in profiles::ALL {
        let mut lp = ProfileFrontierController::for_mode(p, OperatingMode::LowPower);
        assert!(
            !lp.supports_pre_s1_mode0(),
            "{}: LowPower must never enable pre-S1 drive",
            p.id.as_str()
        );
        let ctx = FrameControllerContext {
            base: ControllerContext::new(p).with_operating_mode(OperatingMode::LowPower),
            inf_pulse: p.actuator().infinity_pos_steps,
            ..FrameControllerContext::wide_open(&profiles::RICOH_GR4)
        };
        lp.reset(&ctx);
        for k in 0..12 {
            let mut fr = make_pdaf_obs(0, MotorDir::Near, 250.0, p.lens.min_f_number);
            fr.sensor_mode = SensorReadoutMode::Sm9Lv60;
            fr.obs.timestamp_ms = f64::from(k) * 200.0;
            assert!(lp.observe_pre_s1(&fr).is_none());
        }
    }
    // Even if constructed with explicit `F6PreS1Mode0`, resetting with `LowPower` suppresses it.
    let mut f6 = ProfileFrontierController::new(
        &profiles::RICOH_GR4,
        FrontierParams::canonical(FrontierRung::F6PreS1Mode0),
    );
    assert!(f6.supports_pre_s1_mode0());
    f6.reset(&FrameControllerContext {
        base: ControllerContext::new(&profiles::RICOH_GR4)
            .with_operating_mode(OperatingMode::LowPower),
        inf_pulse: profiles::RICOH_GR4.actuator().infinity_pos_steps,
        ..FrameControllerContext::wide_open(&profiles::RICOH_GR4)
    });
    assert!(!f6.supports_pre_s1_mode0());

    // 2. `REF_FF_DUALPIXEL` ([-40, 800], 8000 sps, 0.5 lash, 7.8125 um/step):
    //    reaches > 400 steps (~600), commands 8000 sps (> 2500), never emits `via_pulse`, and
    //    has ZERO `NOM_LASH_P = 10` shift on a `Far`-flank retreat.
    let ff = &profiles::REF_FF_DUALPIXEL;
    let mut ff_ctrl = ProfileFrontierController::for_profile(ff);
    let ff_ctx = FrameControllerContext {
        base: ControllerContext::new(ff),
        inf_pulse: ff.actuator().infinity_pos_steps,
        ..FrameControllerContext::wide_open(&profiles::RICOH_GR4)
    };
    ff_ctrl.reset(&ff_ctx);
    let _ = ff_ctrl.on_s1(None);
    let (via, tgt, pps) = extract_move(ff_ctrl.step(&make_pdaf_obs(
        100,
        MotorDir::Near,
        500.0 * ff.nominal_um_per_step(),
        1.4,
    )));
    assert_eq!(via, None, "VCM must skip MoveVia");
    assert!(
        tgt > 400 && (tgt - 600).abs() <= 12,
        "REF_FF_DUALPIXEL first-hop expected ~600 (> 400), got {tgt}"
    );
    assert_eq!(pps, 8_000, "REF_FF_DUALPIXEL expected 8000 sps (> 2500)");
    // Second step closes the remaining <2% damping residual to dead-on 600.
    let mut step2 = make_pdaf_obs(
        tgt,
        MotorDir::Near,
        f64::from(600 - tgt) * ff.nominal_um_per_step(),
        1.4,
    );
    step2.obs.timestamp_ms = 80.0;
    let (via2, tgt2, _) = extract_move(ff_ctrl.step(&step2));
    assert_eq!(via2, None);
    assert!(
        (tgt2 - 600).abs() <= 2,
        "REF_FF_DUALPIXEL second-hop expected 600 +-2, got {tgt2}"
    );

    // Far-flank retreat: at 500 on Far flank with -80 steps (-625 um) defocus -> ~420 (zero 10p lash bias).
    ff_ctrl.reset(&FrameControllerContext {
        base: ControllerContext::new(ff),
        ..ff_ctx
    });
    let _ = ff_ctrl.on_s1(None);
    let (via_far, tgt_far, pps_far) = extract_move(ff_ctrl.step(&make_pdaf_obs(
        500,
        MotorDir::Far,
        -80.0 * ff.nominal_um_per_step(),
        1.4,
    )));
    assert_eq!(via_far, None);
    assert!(
        (tgt_far - 420).abs() <= 3,
        "REF_FF_DUALPIXEL Far-flank expected ~420 (0 NOM_LASH_P bias), got {tgt_far}"
    );
    assert_eq!(pps_far, 8_000);

    // 3. `FUJI_X100VI` ([-60, 520], 1800 sps, 18 lash, 13.21 um/step): +100 steps (+1321 um)
    //    from 0 moves to ~100 (not 180!), and Far retreat applies 18-step lash compensation.
    let x100 = &profiles::FUJI_X100VI;
    let mut x_ctrl = ProfileFrontierController::for_profile(x100);
    let x_ctx = FrameControllerContext {
        base: ControllerContext::new(x100),
        inf_pulse: x100.actuator().infinity_pos_steps,
        ..FrameControllerContext::wide_open(&profiles::RICOH_GR4)
    };
    x_ctrl.reset(&x_ctx);
    let _ = x_ctrl.on_s1(None);
    let (_, x_tgt, x_pps) = extract_move(x_ctrl.step(&make_pdaf_obs(
        0,
        MotorDir::Near,
        100.0 * x100.nominal_um_per_step(),
        2.0,
    )));
    assert!(
        (x_tgt - 100).abs() <= 4,
        "FUJI_X100VI expected ~100 (13.21 um/step), got {x_tgt}"
    );
    assert_eq!(x_pps, x100.actuator().max_velocity_sps); // 1,800 sps external front-group focus
                                                         // Far-flank retreat on FUJI_X100VI (18-step lash): from 200 (Near, opt=200) with -100 steps
                                                         // (-1321 um) -> opt ~100, commanded ~82 (100 - 18 lash), NOT 90 (100 - 10 GR4 lash).
    x_ctrl.reset(&x_ctx);
    let _ = x_ctrl.on_s1(None);
    let (x_via_far, x_tgt_far, _) = extract_move(x_ctrl.step(&make_pdaf_obs(
        200,
        MotorDir::Near,
        -100.0 * x100.nominal_um_per_step(),
        2.0,
    )));
    let expected_far = if x_via_far.is_some() { 100 } else { 82 };
    assert!(
        (x_tgt_far - expected_far).abs() <= 4,
        "FUJI_X100VI Far retreat expected ~{expected_far} (18p lash, via={x_via_far:?}), got {x_tgt_far}"
    );

    // 4. `FUJI_XT30III_XC15_45` ([-40, 480], 3600 sps, 4 lash, 4.08 um/step): scales 4.08 um/step
    //    and reaches > 400 steps along the 480-step stroke.
    let xc = &profiles::FUJI_XT30III_XC15_45;
    let mut xc_ctrl = ProfileFrontierController::for_profile(xc);
    xc_ctrl.reset(&FrameControllerContext {
        base: ControllerContext::new(xc),
        inf_pulse: xc.actuator().infinity_pos_steps,
        ..FrameControllerContext::wide_open(&profiles::RICOH_GR4)
    });
    let _ = xc_ctrl.on_s1(None);
    let (_, xc_tgt, xc_pps) = extract_move(xc_ctrl.step(&make_pdaf_obs(
        200,
        MotorDir::Near,
        100.0 * xc.nominal_um_per_step(),
        3.5,
    )));
    assert!(
        (xc_tgt - 300).abs() <= 5,
        "FUJI_XT30III_XC15_45 expected ~300 (4.08 um/step, not 256), got {xc_tgt}"
    );
    assert_eq!(xc_pps, 3_600);
    // And reach past 400 steps along the [-40, 480] zoom stroke: 200 + 250p -> ~450 (> 400),
    // clamping cleanly at `pos_max_steps = 480` when requesting +400p.
    xc_ctrl.reset(&FrameControllerContext {
        base: ControllerContext::new(xc),
        inf_pulse: xc.actuator().infinity_pos_steps,
        ..FrameControllerContext::wide_open(&profiles::RICOH_GR4)
    });
    let _ = xc_ctrl.on_s1(None);
    let (_, xc_deep, xc_deep_pps) = extract_move(xc_ctrl.step(&make_pdaf_obs(
        200,
        MotorDir::Near,
        250.0 * xc.nominal_um_per_step(),
        3.5,
    )));
    assert!(
        xc_deep > 400 && (xc_deep - 450).abs() <= 6,
        "FUJI_XT30III_XC15_45 expected ~450 (> 400), got {xc_deep}"
    );
    assert_eq!(xc_deep_pps, 3_600);

    // 5. `RICOH_GR4`: exact bit-for-bit pass-through vs raw `FrontierController`.
    let gr4 = &profiles::RICOH_GR4;
    let mut wrapped = ProfileFrontierController::for_profile(gr4);
    let mut raw = FrontierController::new(FrontierParams::from_alpha(
        FrontierRung::F7RawPyramid,
        gr_af_core::OperatingKnob::from_mode(OperatingMode::Balanced).quality_weight,
    ));
    let g_ctx = FrameControllerContext {
        base: ControllerContext::new(gr4),
        inf_pulse: gr4.actuator().infinity_pos_steps,
        ..FrameControllerContext::wide_open(&profiles::RICOH_GR4)
    };
    wrapped.reset(&g_ctx);
    raw.reset(&g_ctx);
    assert_eq!(wrapped.on_s1(None), raw.on_s1(None));
    let g_obs = make_pdaf_obs(0, MotorDir::Far, 350.0, 2.8);
    assert_eq!(wrapped.step(&g_obs), raw.step(&g_obs));
}

#[test]
fn r2_regression_bounds_physics_and_validation_invariants() {
    use gr_af_core::{
        aperture_stopdown_ms, shutter_open_breakdown, AfController, BaselineAfController,
        CameraProfile, ControllerContext, HybridAfController, HybridAfParams, PhaseDetectSpec,
        RampStepSpec, SensorReadoutMode,
    };
    use gr_sim_camera::{
        actuator_from_fw_lens, fw_lens_from_profile, AnalyticDefocusOptics, PlantConfig,
    };
    use gr_sim_eval::profile_eval::{run_profile_trial, ProfileScenarioKind};

    // 1. P1-3: Valid low-velocity (< 500 sps) & short-stroke (< 40 steps) profile never panics.
    let mut slow = profiles::REF_COMPACT_CDAF;
    slow.lens.actuator.pos_min_steps = 0;
    slow.lens.actuator.pos_max_steps = 25;
    slow.lens.actuator.hard_min_steps = -5;
    slow.lens.actuator.hard_max_steps = 30;
    slow.lens.actuator.infinity_pos_steps = 0;
    slow.lens.actuator.home_pos_steps = 5;
    slow.lens.actuator.max_velocity_sps = 320;
    slow.lens.actuator.scan_velocity_sps = 240;
    slow.lens.actuator.cold_max_velocity_sps = 180;
    slow.lens.actuator.ramp_table = [RampStepSpec {
        steps: 0,
        velocity_sps: 320,
    }; 4];
    slow.validate().expect("slow short-stroke profile valid");
    assert!(fw_lens_from_profile(&slow)
        .ramp
        .iter()
        .all(|r| r.pps <= 320));
    let mut h_slow = HybridAfController::for_profile(&slow);
    let mut b_slow = BaselineAfController::new();
    let optics = AnalyticDefocusOptics::default();
    let out_h = run_profile_trial(
        &slow,
        ProfileScenarioKind::IndoorDim,
        101,
        &ProfileEvalOptions::default(),
        &optics,
        &mut h_slow,
    );
    let out_b = run_profile_trial(
        &slow,
        ProfileScenarioKind::IndoorDim,
        101,
        &ProfileEvalOptions::default(),
        &optics,
        &mut b_slow,
    );
    assert_eq!(out_h.safety_violations, 0);
    assert_eq!(out_b.safety_violations, 0);
    assert!(h_slow.params().slew_pps <= 320 && h_slow.params().scan_pps <= 240);

    // 2. P1-3: `seat_margin_pulses == 0` preserved on non-anti-backlash VCM profiles, and
    //    `ControllerContext::operating_knob` takes effect idempotently without double-scaling.
    assert_eq!(
        HybridAfParams::for_profile(&profiles::REF_FF_DUALPIXEL).seat_margin_pulses,
        0
    );
    assert_eq!(
        HybridAfParams::for_mode(&profiles::REF_FF_DUALPIXEL, OperatingMode::Precision)
            .seat_margin_pulses,
        0
    );
    let mut c_from_ctx = HybridAfController::for_profile(&profiles::FUJI_X100VI);
    let mut c_from_mode =
        HybridAfController::for_mode(&profiles::FUJI_X100VI, OperatingMode::Precision);
    let ctx_prec = ControllerContext::new(&profiles::FUJI_X100VI)
        .with_operating_mode(OperatingMode::Precision);
    c_from_ctx.reset(&ctx_prec);
    c_from_mode.reset(&ctx_prec);
    c_from_mode.reset(&ctx_prec); // second reset must remain idempotent
    assert_eq!(c_from_ctx.params(), c_from_mode.params());
    let mut c_speed = HybridAfController::for_profile(&profiles::FUJI_X100VI);
    c_speed.reset(
        &ControllerContext::new(&profiles::FUJI_X100VI).with_operating_mode(OperatingMode::Instant),
    );
    assert!(c_from_ctx.params().budget_ms > c_speed.params().budget_ms);
    assert!(c_from_ctx.params().pdaf_lock_sigma_dof < c_speed.params().pdaf_lock_sigma_dof);

    // 3. P1-4: `shutter_open_breakdown` honors `capture_open_base_ms()`, `aperture_stopdown_ms`
    //    uses `2 * log2(N / N_min)` and returns 0.0 on NaN, `encode_strip_sample_u16` preserves
    //    negative tails, and raising `shot_noise_gain` strictly increases phase noise.
    for p in profiles::ALL {
        let brk = shutter_open_breakdown(
            p,
            SensorReadoutMode::Sm9Lv60,
            0,
            p.lens.min_f_number,
            true,
            false,
        );
        assert!(
            (brk.base_shutter_ms - p.body.capture_open_base_ms()).abs() < 1e-9,
            "{}: expected base {}, got {}",
            p.id.as_str(),
            p.body.capture_open_base_ms(),
            brk.base_shutter_ms
        );
        assert_eq!(aperture_stopdown_ms(p, f64::NAN), 0.0);
    }
    // f/1.4 -> f/2.8 on REF_FF_DUALPIXEL is exactly 2.0 stops (not 1.0).
    let ff_stop = aperture_stopdown_ms(&profiles::REF_FF_DUALPIXEL, 2.8);
    let ff_expected =
        f64::from(profiles::REF_FF_DUALPIXEL.lens.aperture_settle_us) * 1e-3 + 2.0 * 6.5;
    assert!((ff_stop - ff_expected).abs() < 1e-9);

    let gr4_arr = profiles::RICOH_GR4.phase_detect().array().unwrap();
    assert_eq!(gr4_arr.encode_strip_sample_u16(-0.5), 0);
    assert_eq!(gr4_arr.encode_strip_sample_u16(0.0), 16_384);
    assert_eq!(gr4_arr.encode_strip_sample_u16(0.98), 48_497);
    assert_eq!(gr4_arr.encode_strip_sample_u16(1.0), 49_152);

    let mut noisy = profiles::FUJI_X100VI;
    noisy.body.sensor.shot_noise_gain = 4.0;
    let r_clean = benchmark_camera_profile(
        &profiles::FUJI_X100VI,
        12,
        77_000,
        &ProfileEvalOptions::default(),
        false,
    );
    let r_noisy =
        benchmark_camera_profile(&noisy, 12, 77_000, &ProfileEvalOptions::default(), false);
    assert!(
        r_noisy.hybrid.mean_first_phase_sigma_um.unwrap()
            > r_clean.hybrid.mean_first_phase_sigma_um.unwrap(),
        "higher shot_noise_gain must reduce SNR and increase phase sigma"
    );
    // Canonical snake_case enum serialization on `ProfileBenchReport`.
    let json = serde_json::to_value(&r_clean).expect("serialize report");
    assert_eq!(json["cfa"], "xtrans_6x6");
    assert_eq!(json["compute_isa"], "arm64_neon");
    assert_eq!(json["stabilization"], "ibis");

    // 4. P1-5 & P2-5: NaN `coverage_{x1,y1}_norm` rejected, invalid `zoom_mfd_range_mm` rejected,
    //    `with_lens` never loosens `coc_limit_um`, and `without_imu().validate()` passes for all 8
    //    profiles (plus a fixed-lens OIS variant).
    for axis in 0..2 {
        let mut bad = profiles::RICOH_GR4;
        if let PhaseDetectSpec::MaskedPixel1D(ref mut a) = bad.body.phase_detect {
            if axis == 0 {
                a.coverage_x1_norm = f64::NAN;
            } else {
                a.coverage_y1_norm = f64::NAN;
            }
        }
        assert!(
            bad.validate().is_err(),
            "NaN coverage axis {axis} must fail"
        );
    }
    let mut bad_zoom = profiles::FUJI_XT30III_XC15_45;
    bad_zoom.lens.zoom_mfd_range_mm = Some([130.0, 40.0]);
    assert!(bad_zoom.validate().is_err());
    bad_zoom.lens.zoom_mfd_range_mm = Some([15.0, 400.0]); // <= 15.0 * 1.05
    assert!(bad_zoom.validate().is_err());

    let mut tight_lens = profiles::FUJI_XT30III.lens;
    tight_lens.coc_limit_um = 4.0;
    let composed = CameraProfile::with_lens(
        "xt30_tight",
        "XT30 Tight",
        profiles::FUJI_XT30III.body,
        tight_lens,
    )
    .expect("with_lens");
    assert!((composed.lens.coc_limit_um - 4.0).abs() < 1e-9);

    for p in profiles::ALL {
        p.without_imu().validate().expect("without_imu valid");
        p.without_phase_detect()
            .validate()
            .expect("without_phase_detect valid");
    }
    let mut fixed_ois = profiles::REF_COMPACT_CDAF;
    fixed_ois.body.imu = profiles::RICOH_GR4.body.imu;
    fixed_ois.lens.has_ois = true;
    fixed_ois.lens.ois_max_shift_um = 250.0;
    fixed_ois.validate().expect("fixed_ois valid");
    let fixed_ois_no_imu = fixed_ois.without_imu();
    fixed_ois_no_imu
        .validate()
        .expect("fixed_ois.without_imu valid");
    assert!(!fixed_ois_no_imu.lens.has_ois);

    // 5. P2-2 & P2-4: `actuator_from_fw_lens` validates across all 3 Ricoh firmware models,
    //    sub-step VCM lash preserved in `PlantConfig`, and `by_id_or_alias` covers all 8 presets.
    for m in [
        gr_fw::CameraModel::Kb588,
        gr_fw::CameraModel::Kb609,
        gr_fw::CameraModel::Kb636,
    ] {
        let fw_lens = m.spec().lens;
        let act = actuator_from_fw_lens(&fw_lens);
        act.validate().expect("actuator_from_fw_lens valid");
        assert_eq!(act.home_pos_steps, i32::from(fw_lens.hp_pulse));
    }
    assert_eq!(
        PlantConfig::from_profile(&profiles::REF_FF_DUALPIXEL).true_backlash_pulses,
        1
    );
    for (alias, id) in [
        ("gr4", "ricoh_gr4"),
        ("gr3", "ricoh_gr3"),
        ("gr3x", "ricoh_gr3x"),
        ("x100vi", "fuji_x100vi"),
        ("fuji-xt30iii", "fuji_xt30iii"),
        ("xt30iii-zoom", "fuji_xt30iii_xc15_45"),
        ("ff-dp", "ref_ff_dualpixel"),
        ("cdaf", "ref_compact_cdaf"),
    ] {
        assert_eq!(profiles::by_id_or_alias(alias).unwrap().id.as_str(), id);
    }
}
