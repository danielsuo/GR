//! TOML <-> `#![no_std]` `const` profile parity, validation boundary, and multi-camera
//! physical/controller invariant tests for `gr-af-core` and `af/profiles/*.toml`.

use gr_af_core::profiles::{
    self, bodies, lenses, FUJI_X100VI, FUJI_XT30III, FUJI_XT30III_XC15_45, REF_COMPACT_CDAF,
    REF_FF_DUALPIXEL, RICOH_GR3, RICOH_GR3X, RICOH_GR4,
};
use gr_af_core::{
    actuator_drive_ms, aperture_stopdown_ms, camera_id_hash, distance_to_steps_from_inf,
    phase_flux_e_per_s, phase_snr, plan_canonical_near_via, ActuatorKind, AfCommand, AfController,
    AfFrameObs, AfObservation, BaselineAfController, BaselineFrameController, CameraProfile,
    CdafSample, CfaPattern, ComputeIsa, ControllerContext, FocusMechanism, FrameAfCommand,
    FrameAfController, FrameControllerContext, HybridAfController, HybridAfParams,
    HybridLadderController, ImuSpec, MotorDir, MountKind, OperatingKnob, OperatingMode,
    PdafZoneSample, PhaseDetectSpec, ProfileError, ProfileFrontierController, SensorModeRequest,
    SensorReadoutMode, Stabilization,
};
use std::collections::BTreeSet;
use std::path::PathBuf;

fn profiles_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("af/")
        .join("profiles")
}

fn profile_toml_stem(id: &str) -> &str {
    match id {
        "ricoh_gr3" => "ricoh-gr-iii",
        "ricoh_gr3x" => "ricoh-gr-iiix",
        "ricoh_gr4" => "ricoh-gr-iv",
        "fuji_x100vi" => "fujifilm-x100vi",
        "fuji_xt30iii" => "fujifilm-x-t30-iii",
        "fuji_xt30iii_xc15_45" => "fujifilm-x-t30-iii-xc15-45",
        other => other,
    }
}

fn parse_profile_toml(src: &str) -> Result<CameraProfile, String> {
    let p: CameraProfile = toml::from_str(src).map_err(|e| format!("toml: {e}"))?;
    p.validate().map_err(|e| format!("validate: {e}"))?;
    Ok(p)
}

#[test]
fn all_const_profiles_validate_and_match_toml_field_for_field() {
    let dir = profiles_dir();
    let mut seen_files = BTreeSet::new();
    let mut seen_hashes = BTreeSet::new();

    for expected in profiles::ALL {
        expected.validate().expect("const profile must validate");
        let id = expected.id.as_str();
        assert_eq!(profiles::by_id(id), Some(expected));

        let hash = camera_id_hash(id);
        assert_ne!(hash, 0, "camera_id_hash must reserve 0 for generic models");
        assert!(
            seen_hashes.insert(hash),
            "duplicate camera_id_hash for {id}"
        );

        let stem = profile_toml_stem(id);
        let path = dir.join(format!("{stem}.toml"));
        assert!(path.is_file(), "missing TOML preset {}", path.display());
        let raw = std::fs::read_to_string(&path).expect("read toml");
        let parsed: CameraProfile =
            toml::from_str(&raw).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        parsed
            .validate()
            .unwrap_or_else(|e| panic!("{} validate: {e}", path.display()));
        assert_eq!(
            &parsed, expected,
            "af/profiles/{stem}.toml drifted from gr_af_core::profiles::{id}"
        );
        seen_files.insert(format!("{stem}.toml"));
    }

    // Every `.toml` file in `af/profiles/` must correspond to a verified `const` profile.
    let mut disk_files = BTreeSet::new();
    for entry in std::fs::read_dir(&dir).expect("read af/profiles") {
        let entry = entry.expect("dir entry");
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.ends_with(".toml") {
            disk_files.insert(name);
        }
    }
    assert_eq!(disk_files, seen_files, "unmapped TOML file in af/profiles/");
    assert_eq!(disk_files.len(), 8);
}

#[test]
fn invalid_profiles_and_unknown_toml_keys_fail_closed_with_typed_errors() {
    let mut bad = RICOH_GR4;
    bad.lens.focal_length_mm = 0.0;
    assert!(matches!(bad.validate(), Err(ProfileError::InvalidLens(_))));

    let mut bad = RICOH_GR4;
    bad.lens.focal_length_mm = f64::NAN;
    assert!(matches!(bad.validate(), Err(ProfileError::InvalidLens(_))));

    let mut bad = RICOH_GR4;
    bad.lens.min_f_number = 8.0;
    bad.lens.max_f_number = 4.0;
    assert!(matches!(bad.validate(), Err(ProfileError::InvalidLens(_))));

    let mut bad = RICOH_GR4;
    bad.lens.actuator.pos_min_steps = 200;
    bad.lens.actuator.pos_max_steps = 200;
    assert!(matches!(
        bad.validate(),
        Err(ProfileError::InvalidActuator(_))
    ));

    let mut bad = RICOH_GR4;
    bad.lens.actuator.infinity_pos_steps = 999;
    assert!(matches!(
        bad.validate(),
        Err(ProfileError::InvalidActuator(_))
    ));

    let mut bad = RICOH_GR4;
    bad.lens.actuator.backlash_steps = -0.5;
    assert!(matches!(
        bad.validate(),
        Err(ProfileError::InvalidActuator(_))
    ));

    let mut bad = RICOH_GR4;
    bad.body.sensor.read_noise_e = -0.1;
    assert!(matches!(
        bad.validate(),
        Err(ProfileError::InvalidSensor(_))
    ));

    let mut bad = RICOH_GR4;
    if let PhaseDetectSpec::MaskedPixel1D(ref mut arr) = bad.body.phase_detect {
        arr.strip_length_px = 0;
    }
    assert!(matches!(
        bad.validate(),
        Err(ProfileError::InvalidPhaseDetect(_))
    ));

    let mut bad = RICOH_GR4;
    if let PhaseDetectSpec::MaskedPixel1D(ref mut arr) = bad.body.phase_detect {
        arr.coverage_x0_norm = 0.8;
        arr.coverage_x1_norm = 0.2;
    }
    assert!(matches!(
        bad.validate(),
        Err(ProfileError::InvalidPhaseDetect(_))
    ));

    // Unknown TOML key must be rejected (no silent ignore / unwrap_or_default).
    let mut raw =
        std::fs::read_to_string(profiles_dir().join("ricoh-gr-iv.toml")).expect("read ricoh-gr-iv");
    raw.push_str("\nunexpected_extra_key = 42\n");
    assert!(parse_profile_toml(&raw).is_err());

    // Corrupted TOML focal_length_mm <= 0 must be rejected.
    let raw_bad = std::fs::read_to_string(profiles_dir().join("ref_compact_cdaf.toml"))
        .expect("read ref_compact_cdaf")
        .replace("focal_length_mm = 23.0", "focal_length_mm = -5.0");
    assert!(parse_profile_toml(&raw_bad).is_err());
}

#[test]
fn fujifilm_x100vi_xt30iii_and_reference_profiles_satisfy_physical_invariants() {
    // 1. Pixel pitch & CoC: X100VI (40.2 MP, 3.04 um, X-Trans 6x6) has proportionally tighter
    // pixel-level CoC than GR IV & X-T30 III (26 MP, 3.76 um).
    assert_eq!(FUJI_X100VI.body.sensor.cfa, CfaPattern::XTrans6x6);
    assert_eq!(FUJI_XT30III.body.sensor.cfa, CfaPattern::XTrans6x6);
    assert_eq!(RICOH_GR4.body.sensor.cfa, CfaPattern::Bayer2x2);
    assert_eq!(FUJI_X100VI.body.compute.isa, ComputeIsa::Arm64Neon);
    const {
        assert!(FUJI_X100VI.body.compute.has_npu_dsp);
        assert!(FUJI_X100VI.lens.coc_limit_um < FUJI_XT30III.lens.coc_limit_um);
        assert!(FUJI_X100VI.lens.coc_limit_um < RICOH_GR4.lens.coc_limit_um);
    }
    let pitch_ratio =
        FUJI_X100VI.body.sensor.pixel_pitch_um / FUJI_XT30III.body.sensor.pixel_pitch_um;
    let coc_ratio = FUJI_X100VI.lens.coc_limit_um / FUJI_XT30III.lens.coc_limit_um;
    assert!((pitch_ratio - coc_ratio).abs() < 0.03);

    // 2. Same 23 mm f/2 optics, different focus mechanism: X-T30 III + internal-focus linear
    // XF 23mm f/2 has faster slew and skips backlash reversal vs unit-focus X100VI 23mm f/2 II.
    assert_eq!(FUJI_X100VI.lens.focus_mechanism, FocusMechanism::UnitFocus);
    assert_eq!(
        FUJI_XT30III.lens.focus_mechanism,
        FocusMechanism::InternalFocus
    );
    let d_steps_x100 = distance_to_steps_from_inf(&FUJI_X100VI, 0.8) as u32;
    let d_steps_xt30 = distance_to_steps_from_inf(&FUJI_XT30III, 0.8) as u32;
    let ms_x100 = actuator_drive_ms(
        FUJI_X100VI.actuator(),
        d_steps_x100,
        FUJI_X100VI.actuator().max_velocity_sps,
        false,
    ) + FUJI_X100VI.actuator().settle_ms();
    let ms_xt30 = actuator_drive_ms(
        FUJI_XT30III.actuator(),
        d_steps_xt30,
        FUJI_XT30III.actuator().max_velocity_sps,
        false,
    ) + FUJI_XT30III.actuator().settle_ms();
    assert!(
        ms_xt30 < ms_x100 * 0.70,
        "XF 23mm f/2 internal-focus ({ms_xt30:.2} ms) must slew faster than X100VI unit-focus ({ms_x100:.2} ms)"
    );
    assert!(FUJI_X100VI.actuator().requires_anti_backlash());
    assert!(
        FUJI_XT30III.actuator().backlash_steps < FUJI_X100VI.actuator().backlash_steps * 0.30,
        "internal-focus XF 23mm f/2 backlash must be much smaller than unit-focus X100VI"
    );

    // 3. Composable interchangeable body + lens: X-T30 III (no IBIS) + XF 23mm (no OIS) -> None;
    // X-T30 III + XC 15-45mm OIS PZ -> LensOis; X100VI (fixed mount, 5-axis IBIS) -> Ibis & rejects swap.
    assert_eq!(FUJI_X100VI.body.mount, MountKind::Fixed);
    assert_eq!(FUJI_X100VI.effective_stabilization(), Stabilization::Ibis);
    assert!(CameraProfile::with_lens(
        "bad_x100_swap",
        "Invalid fixed swap",
        FUJI_X100VI.body,
        lenses::FUJI_XF_23_F2_R_WR,
    )
    .is_err());
    assert_eq!(FUJI_XT30III.body.mount, MountKind::Interchangeable);
    assert_eq!(FUJI_XT30III.effective_stabilization(), Stabilization::None);
    let swapped = CameraProfile::with_lens(
        "fuji_xt30iii_xc15_45",
        FUJI_XT30III_XC15_45.display_name.as_str(),
        bodies::FUJI_XT30III_BODY,
        lenses::FUJI_XC_15_45_OIS_PZ,
    )
    .expect("compose X-T30 III + XC 15-45");
    assert_eq!(swapped, FUJI_XT30III_XC15_45);
    assert_eq!(swapped.effective_stabilization(), Stabilization::LensOis);

    // 4. Zoom scaling on XC 15-45mm OIS PZ (15 mm f/3.5 vs 45 mm f/5.6):
    let z15 = FUJI_XT30III_XC15_45.with_zoom_mm(15.0).expect("15 mm");
    let z45 = FUJI_XT30III_XC15_45.with_zoom_mm(45.0).expect("45 mm");
    assert!(FUJI_XT30III_XC15_45.with_zoom_mm(12.0).is_err());
    assert!(FUJI_XT30III_XC15_45.with_zoom_mm(60.0).is_err());
    assert!((z15.lens.min_f_number - 3.5).abs() < 1e-6);
    assert!((z45.lens.min_f_number - 5.6).abs() < 1e-6);
    assert!(z45.lens.extension_um(1.5) > 8.0 * z15.lens.extension_um(1.5));
    assert!(
        z45.lens.hyperfocal_m(5.6, z45.lens.coc_limit_um)
            > 8.0 * z15.lens.hyperfocal_m(5.6, z15.lens.coc_limit_um)
    );
    assert!(
        z45.phase_detect()
            .phase_slope_um_per_px(z45.lens.min_f_number)
            .unwrap()
            > z15
                .phase_detect()
                .phase_slope_um_per_px(z15.lens.min_f_number)
                .unwrap()
    );

    // 5. Monotonic aperture -> half-DoF and iris stopdown across every profile.
    for p in profiles::ALL {
        let f_open = p.lens.min_f_number;
        let f_mid = (f_open * 2.0).min(p.lens.max_f_number);
        let f_closed = p.lens.max_f_number;
        assert!(p.lens.critical_half_dof_um(f_mid) > p.lens.critical_half_dof_um(f_open));
        assert!(p.lens.critical_half_dof_um(f_closed) > p.lens.critical_half_dof_um(f_mid));
        assert_eq!(aperture_stopdown_ms(p, f_open), 0.0);
        assert!(aperture_stopdown_ms(p, f_closed) > aperture_stopdown_ms(p, f_mid));
    }

    // 6. Dual-Pixel + VCM vs sparse 1D masked-PDAF vs CDAF-only photon/backlash extremes:
    assert_eq!(REF_FF_DUALPIXEL.actuator().kind, ActuatorKind::Vcm);
    assert!(!REF_FF_DUALPIXEL.actuator().requires_anti_backlash());
    assert_eq!(
        plan_canonical_near_via(REF_FF_DUALPIXEL.actuator(), 300, MotorDir::Far, 120, 6),
        None
    );
    let lv = SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 0);
    let snr_dp = phase_snr(
        &REF_FF_DUALPIXEL,
        2.0,
        REF_FF_DUALPIXEL.lens.min_f_number,
        lv,
        144.0,
        0.5,
        REF_FF_DUALPIXEL.body.sensor.read_noise_e,
    );
    let snr_gr4 = phase_snr(
        &RICOH_GR4,
        2.0,
        RICOH_GR4.lens.min_f_number,
        lv,
        144.0,
        0.5,
        RICOH_GR4.body.sensor.read_noise_e,
    );
    let flux_dp = phase_flux_e_per_s(&REF_FF_DUALPIXEL, 2.0, REF_FF_DUALPIXEL.lens.min_f_number);
    let flux_gr4 = phase_flux_e_per_s(&RICOH_GR4, 2.0, RICOH_GR4.lens.min_f_number);
    assert!(
        flux_dp > 3.0 * flux_gr4,
        "Dual-Pixel f/1.4 flux ({flux_dp:.1}) must exceed 3x masked-PDAF f/2.8 ({flux_gr4:.1})"
    );
    assert!(
        snr_dp > 2.0 * snr_gr4,
        "Dual-Pixel f/1.4 SNR ({snr_dp:.2}) must exceed 2x masked-PDAF f/2.8 ({snr_gr4:.2})"
    );
    assert_eq!(REF_COMPACT_CDAF.phase_detect(), &PhaseDetectSpec::None);
    assert_eq!(phase_flux_e_per_s(&REF_COMPACT_CDAF, 10.0, 2.0), 0.0);
    assert_eq!(
        phase_snr(&REF_COMPACT_CDAF, 10.0, 2.0, lv, 144.0, 0.5, 1.5),
        0.0
    );
    assert!(REF_COMPACT_CDAF
        .phase_detect()
        .phase_slope_um_per_px(2.0)
        .is_none());

    // 7. GR III vs GR IIIx focal length extension ratio (26.1/18.3)^2 ~= 2.03x.
    let ext_ratio = RICOH_GR3X.lens.extension_um(1.0) / RICOH_GR3.lens.extension_um(1.0);
    assert!((ext_ratio - (26.1_f64 / 18.3).powi(2)).abs() < 0.02);
}

#[test]
fn controllers_handle_cdaf_only_dualpixel_vcm_missing_imu_and_operating_modes() {
    // Missing phase sensor (ref_compact_cdaf): zero panic/NaN on empty strips; sweeps contrast cleanly.
    let obs_cdaf = AfObservation {
        timestamp_ms: 0.0,
        frame_dt_ms: 16.7,
        ev: 8.0,
        exposure_us: 4_000,
        iso: 100,
        aperture_f: 2.8,
        roi_norm: [0.5, 0.5],
        gyro_rad_s: [0.0, 0.0],
        commanded_pulse: 40,
        motor_dir: MotorDir::Near,
        coadded_frames: 1,
        pdaf_zones: Vec::new(),
        cdaf: CdafSample {
            fv_hi: 120.0,
            fv_lo: 260.0,
            luma: 0.45,
            noise_floor_est: 8.0,
            detail: None,
        },
        subject_hint: None,
    };
    for p in profiles::ALL {
        let ctx = ControllerContext::new(p);
        let mut base = BaselineAfController::new();
        base.reset(&ctx);
        let _ = base.step(&obs_cdaf);

        for mode in OperatingMode::ALL {
            let mut hyb = HybridAfController::for_mode(p, mode);
            hyb.reset(&ctx.with_operating_mode(mode));
            let cmd = hyb.step(&obs_cdaf);
            if let AfCommand::MoveVia { .. } = cmd {
                assert!(
                    p.actuator().requires_anti_backlash(),
                    "{} emitted anti-lash MoveVia despite low backlash",
                    p.id
                );
            }
        }
    }

    // Dual-Pixel + VCM retreating move skips anti-lash MoveVia completely, while high-lash stepper seats.
    let pdaf_back = vec![
        PdafZoneSample {
            zone_id: 0,
            in_pdaf_region: true,
            phase_defocus_um: -180.0,
            confidence: 0.95,
            contrast_l: 22.0,
            contrast_r: 22.0,
            sigma_um: 3.0,
            pkr: 0.75,
            hv_ratio: 0.65,
            clipped_fraction: 0.0,
            roi_weight: 1.0,
        };
        4
    ];
    let mut obs_dp = obs_cdaf.clone();
    obs_dp.commanded_pulse = 260;
    obs_dp.motor_dir = MotorDir::Far;
    obs_dp.pdaf_zones = pdaf_back;

    let mut dp_ctrl = HybridAfController::for_profile(&REF_FF_DUALPIXEL);
    dp_ctrl.reset(&ControllerContext::new(&REF_FF_DUALPIXEL));
    match dp_ctrl.step(&obs_dp) {
        AfCommand::MoveTo { .. } => {}
        AfCommand::MoveAndFinish {
            via_pulse: None, ..
        } => {}
        other => panic!("expected zero-via VCM move on ref_ff_dualpixel, got {other:?}"),
    }

    let mut x100_ctrl = HybridAfController::for_profile(&FUJI_X100VI);
    x100_ctrl.reset(&ControllerContext::new(&FUJI_X100VI));
    match x100_ctrl.step(&obs_dp) {
        AfCommand::MoveVia { .. }
        | AfCommand::MoveAndFinish {
            via_pulse: Some(_), ..
        } => {}
        other => {
            panic!("expected canonical anti-lash via on unit-focus fuji_x100vi, got {other:?}")
        }
    }

    // Missing IMU (`ImuSpec::NONE`) ignores extreme/NaN gyro without vetoing CDAF samples.
    let mut no_imu = REF_COMPACT_CDAF;
    no_imu.body.imu = ImuSpec::NONE;
    no_imu.validate().expect("no-imu profile valid");
    let mut obs_shake = obs_cdaf.clone();
    obs_shake.gyro_rad_s = [12.0, f64::NAN];
    let mut no_imu_ctrl = HybridAfController::for_profile(&no_imu);
    no_imu_ctrl.reset(&ControllerContext::new(&no_imu));
    let cmd = no_imu_ctrl.step(&obs_shake);
    assert!(
        !matches!(cmd, AfCommand::Capture { .. }),
        "ImuSpec::NONE must not gyro-veto CDAF, got {cmd:?}"
    );

    // Multi-rate frame controllers (BaselineFrameController, HybridLadderController,
    // ProfileFrontierController) execute cleanly across every profile and continuous knob.
    for p in profiles::ALL {
        let fctx = FrameControllerContext::wide_open(p);
        let frame = AfFrameObs {
            obs: obs_cdaf.clone(),
            sensor_mode: SensorReadoutMode::Sm9Lv60,
            svr: 0,
            pdaf_enabled: p.phase_detect().is_present(),
            is_pre_s1_cached: false,
            frame_age_ms: 8.3,
            af_aperture_f: p.lens.min_f_number,
            shooting_aperture_f: p.lens.min_f_number,
            caf_gain_q13: [8192; 4],
            in_motion_blur_um: 0.0,
            lens_velocity_pps: 0.0,
            corr_curve: None,
            zaf_profile: None,
            zaf_raw: None,
            subject_prior: None,
        };
        let mut bf = BaselineFrameController::for_profile(p);
        bf.reset(&fctx);
        let _ = bf.on_s1(None);
        let _ = bf.step(&frame);

        let mut hl = HybridLadderController::for_knob(p, OperatingKnob::continuous(0.35));
        hl.reset(&fctx);
        let _ = hl.on_s1(None);
        let _ = hl.step(&frame);

        let mut pf = ProfileFrontierController::for_mode(p, OperatingMode::Balanced);
        pf.reset(&fctx);
        assert_eq!(pf.uses_phase_raw_strips(), p.phase_detect().is_present());
        let _ = pf.on_s1(None);
        let fcmd = pf.step(&frame);
        if let FrameAfCommand::MoveVia { .. } = fcmd {
            assert!(p.actuator().requires_anti_backlash());
        }
    }

    // Continuous OperatingKnob monotonicity across [0.0, 1.0]:
    let p_fast = HybridAfParams::for_profile(&RICOH_GR4)
        .with_operating_knob(&RICOH_GR4, OperatingKnob::continuous(0.0));
    let p_mid = HybridAfParams::for_profile(&RICOH_GR4)
        .with_operating_knob(&RICOH_GR4, OperatingKnob::continuous(0.5));
    let p_prec = HybridAfParams::for_profile(&RICOH_GR4)
        .with_operating_knob(&RICOH_GR4, OperatingKnob::continuous(1.0));
    assert!(p_fast.pdaf_lock_sigma_dof > p_mid.pdaf_lock_sigma_dof);
    assert!(p_mid.pdaf_lock_sigma_dof > p_prec.pdaf_lock_sigma_dof);
    assert!(p_fast.budget_ms < p_mid.budget_ms && p_mid.budget_ms < p_prec.budget_ms);
}
