//! Hermetic physical-realism, causality, zero-leakage, masking-granularity,
//! and battery-accounting tests for `gr_sim_camera::whole_system`.

use gr_af_core::profiles::{
    self, FUJI_X100VI, FUJI_XT30III, REF_COMPACT_CDAF, REF_FF_DUALPIXEL, RICOH_GR3, RICOH_GR4,
};
use gr_af_core::{CameraProfile, MotorDir, PhaseDetectSpec, PRE_TRIGGER_MAX_DUTY};
use gr_sim_camera::whole_system::{
    ray_cosine_at_norm, BatteryProvenance, BatterySpec, EnergyLedger, EnergyPhase, EpisodePhase,
    FrameRequest, MaskGranularity, ObstacleSpec, PowerMode, ReframeSpec, RoiMask, TextureOverride,
    TexturePatch16, TransientOccluder, VideoSceneSpec, WholeSystemPlant, WholeSystemPlantConfig,
    CIPA_INTER_SHOT_S, MWH_TO_MJ, THUMB_H, THUMB_W,
};

fn base_scene(dist_m: f64, bg_dist_m: f64) -> VideoSceneSpec {
    VideoSceneSpec {
        scene_id: "test_scene".to_owned(),
        ev: 11.0,
        subject_dist_0_m: dist_m,
        subject_vz_mps: 0.0,
        subject_roi_0_norm: [0.42, 0.42, 0.58, 0.58],
        initial_af_roi_norm: [0.42, 0.42, 0.58, 0.58],
        subject_vxy_norm_s: [0.0, 0.0],
        bg_dist_m,
        bg_contrast_mult: 1.0,
        subject_contrast_mult: 1.0,
        obstacle: ObstacleSpec::None,
        texture_override: TextureOverride::Natural,
        subject_extension: None,
        occluder: None,
        reframe: None,
        raise_motion: None,
        carry_motion: None,
        tremor_rad_s: 0.0,
        motion_phase: 0.0,
        is_unfocusable: false,
        is_stationary_wobble_check: false,
        subject_patch: TexturePatch16::uniform([0.45, 0.35, 0.28], 0.60, 0.85, 0.0),
        bg_patch: TexturePatch16::uniform([0.20, 0.25, 0.35], 0.65, 0.85, 0.0),
        canvas_rgb_linear: vec![[0.20, 0.25, 0.35]; THUMB_W * THUMB_H],
    }
}

fn make_plant(
    profile: &CameraProfile,
    gran: MaskGranularity,
    init_opt: i32,
    noise_scale: f64,
    seed: u64,
) -> WholeSystemPlant {
    WholeSystemPlant::new(WholeSystemPlantConfig {
        profile: *profile,
        battery: None,
        granularity: gran,
        power_mode: PowerMode::ZeroIdleReturnHome,
        aperture_f: None,
        ambient_temp_c: 22.0,
        domain_randomization: false,
        initial_optical_pulse: init_opt,
        initial_dir: MotorDir::Near,
        start_time_ms: 0.0,
        seed,
        noise_scale,
    })
}

fn active_req(roi: [f64; 4], mask: RoiMask) -> FrameRequest {
    FrameRequest {
        phase: EpisodePhase::ActiveAf,
        s1_pressed: true,
        s2_pressed: false,
        just_finished_closeup_shot: false,
        ms_since_last_shot: None,
        roi_xyxy_norm: roi,
        mask,
        coadd_frames: 1,
        anchor_points: Vec::new(),
        advance_clock: true,
    }
}

#[test]
fn battery_specs_all_eight_profiles_exact_si_and_cipa() {
    assert_eq!(profiles::ALL.len(), 8);
    for p in profiles::ALL {
        let b = BatterySpec::for_profile(p);
        assert!((b.capacity_mj() - b.capacity_mwh * MWH_TO_MJ).abs() < 1e-9);
        let reconstructed =
            b.live_view_base_power_mw * b.cipa_inter_shot_s + b.capture_write_base_mj;
        assert!(
            (reconstructed - b.cipa_base_mj_per_shot()).abs() < 1e-6,
            "{}: {reconstructed} vs {}",
            p.id,
            b.cipa_base_mj_per_shot()
        );
        assert!((b.cipa_inter_shot_s - CIPA_INTER_SHOT_S).abs() < 1e-12);
        assert!((b.shots_for_added_mj(0.0) - b.cipa_baseline_shots).abs() < 1e-9);
        assert_ne!(b.provenance, BatteryProvenance::DerivedCustom);
    }

    let gr4 = BatterySpec::for_profile(&RICOH_GR4);
    assert!((gr4.capacity_mwh - 6_930.0).abs() < 1e-12);
    assert!((gr4.capacity_mj() - 24_948_000.0).abs() < 1e-6);
    assert!((gr4.cipa_baseline_shots - 250.0).abs() < 1e-12);

    // One-shot PreviewEvent energy is NOT extrapolated across the 30 s carry window;
    // PreviewCarry power IS extrapolated across the remaining interval.
    let mut led_event = EnergyLedger::default();
    led_event.record_duration(EnergyPhase::PreviewEvent, 1_000.0);
    led_event.record_motor(EnergyPhase::PreviewEvent, -1_000.0, 120.0, 1_000.0); // 120 mJ once
    led_event.record_duration(EnergyPhase::PreviewCarry, 1_000.0); // 0 mW carry
    let est_ev = led_event.estimate_shot(&gr4);
    assert!((est_ev.carry_idle_power_mw - 0.0).abs() < 1e-12);
    assert!((est_ev.idle_preview_total_mj - 120.0).abs() < 1e-9);
    assert!(est_ev.shots_lost_vs_cipa < 0.5);

    let mut led_naive = EnergyLedger::default();
    led_naive.record_duration(EnergyPhase::PreviewCarry, 1_000.0);
    led_naive.record_cpu(EnergyPhase::PreviewCarry, 900.0, 380.0); // 342 mW
    led_naive.record_motor(EnergyPhase::PreviewCarry, 0.0, 100.0, 1_000.0); // 100 mW
    let est_naive = led_naive.estimate_shot(&gr4);
    assert!((est_naive.carry_idle_power_mw - 442.0).abs() < 1e-9);
    assert!((est_naive.idle_preview_total_mj - 442.0 * 30.0).abs() < 1e-6);
    assert!(
        (25.0..=35.0).contains(&est_naive.shots_lost_vs_cipa),
        "expected ~29 shots lost, got {}",
        est_naive.shots_lost_vs_cipa
    );
}

#[test]
fn horizontal_lines_zero_lr_phase_shift_but_strong_vertical_cdaf() {
    for prof in [&RICOH_GR4, &REF_FF_DUALPIXEL] {
        let mut scene = base_scene(1.8, 12.0);
        scene.texture_override = TextureOverride::HorizontalOnly { contrast: 0.70 };
        let z_s = VideoSceneSpec::dist_to_ext_um(prof, prof.lens.min_f_number, 1.8);
        let p_s = (z_s / prof.nominal_um_per_step()).round() as i32;

        // Defocused: 1D L/R phase must be identically zero across all 33 taps.
        let mut plant_def = make_plant(prof, MaskGranularity::Fine16x16, p_s + 12, 0.0, 7);
        let (obs_def, _) = plant_def.capture_frame(
            &scene,
            &active_req(scene.initial_af_roi_norm, RoiMask::full_box()),
        );
        assert!(obs_def.unmasked_phase.taps.iter().all(|&v| v == 0.0));
        assert_eq!(obs_def.unmasked_phase.peak_count(), 0);
        assert_eq!(obs_def.unmasked_phase.confidence, 0.0);
        assert!(obs_def.to_af_observation(None).pdaf_zones.is_empty());

        // In focus: vertical-gradient CDAF peaks sharply while horizontal stays at noise floor.
        let mut plant_foc = make_plant(prof, MaskGranularity::Fine16x16, p_s, 0.0, 7);
        let (obs_foc, _) = plant_foc.capture_frame(
            &scene,
            &active_req(scene.initial_af_roi_norm, RoiMask::full_box()),
        );
        let det = obs_foc.unmasked_cdaf.detail.expect("cdaf detail");
        assert!(
            det.fv_hi_v > det.fv_hi_h * 10.0,
            "{}: v={} h={}",
            prof.id,
            det.fv_hi_v,
            det.fv_hi_h
        );
        assert!(obs_foc.unmasked_cdaf.fv_hi > obs_def.unmasked_cdaf.fv_hi * 5.0);
    }

    // Cross-type QuadPd SHOULD still detect horizontal-only lines.
    let mut quad = RICOH_GR4;
    let arr = *quad.phase_detect().array().expect("gr4 pdaf");
    quad.body.phase_detect = PhaseDetectSpec::QuadPd(arr);
    let mut scene = base_scene(1.8, 12.0);
    scene.texture_override = TextureOverride::HorizontalOnly { contrast: 0.70 };
    let z_s = VideoSceneSpec::dist_to_ext_um(&quad, quad.lens.min_f_number, 1.8);
    let p_s = (z_s / quad.nominal_um_per_step()).round() as i32;
    let mut plant_q = make_plant(&quad, MaskGranularity::Fine16x16, p_s + 10, 0.0, 7);
    let (obs_q, _) = plant_q.capture_frame(
        &scene,
        &active_req(scene.initial_af_roi_norm, RoiMask::full_box()),
    );
    assert_eq!(obs_q.unmasked_phase.peak_count(), 1);
}

#[test]
fn repeating_stripes_create_two_distinct_correlation_peaks() {
    let prof = &RICOH_GR4;
    let ap = prof.lens.min_f_number;
    let mut scene = base_scene(1.8, 12.0);
    let alias_px = 10.0;
    scene.texture_override = TextureOverride::RepeatingStripes {
        contrast: 0.70,
        alias_period_px: alias_px,
        alias_sign: 1.0,
        secondary_amp_ratio: 0.95,
    };
    let z_s = VideoSceneSpec::dist_to_ext_um(prof, ap, 1.8);
    let p_s = (z_s / prof.nominal_um_per_step()).round() as i32;
    let mut plant = make_plant(prof, MaskGranularity::Fine16x16, p_s + 6, 0.0, 11);
    let true_dz = z_s - plant.optical_um();
    let (obs, _) = plant.capture_frame(
        &scene,
        &active_req(scene.initial_af_roi_norm, RoiMask::full_box()),
    );
    let curve = obs.unmasked_phase;
    assert_eq!(
        curve.peak_count(),
        2,
        "expected 2 peaks, got {:?}",
        curve.peaks
    );
    let p0 = curve.peaks[0].expect("p0");
    let p1 = curve.peaks[1].expect("p1");
    assert!(
        (p0.defocus_um - true_dz).abs() < 3.0,
        "p0={} true={true_dz}",
        p0.defocus_um
    );
    assert!(((p1.disparity_px - p0.disparity_px).abs() - alias_px).abs() < 0.25);
    assert!((1.0..=1.12).contains(&curve.pkr), "pkr={}", curve.pkr);
}

#[test]
fn extreme_defocus_saturates_then_vanishes_without_hidden_leak() {
    let prof = &RICOH_GR4;
    let ap = prof.lens.min_f_number;
    let scene = base_scene(3.0, 15.0);
    let u_p = prof.nominal_um_per_step();
    let z_s = VideoSceneSpec::dist_to_ext_um(prof, ap, 3.0);

    // 1. Moderate defocus (~200 µm, inside 595 µm search window): crisp, unsaturated.
    let p_mod = ((z_s + 200.0) / u_p).round() as i32;
    let mut pl_mod = make_plant(prof, MaskGranularity::Fine16x16, p_mod, 0.0, 3);
    let (o_mod, _) = pl_mod.capture_frame(
        &scene,
        &active_req(scene.initial_af_roi_norm, RoiMask::full_box()),
    );
    let pk_mod = o_mod.unmasked_phase.primary_peak().expect("moderate peak");
    assert!(!pk_mod.saturated);
    assert!(pk_mod.defocus_um < -150.0);

    // 2. Large defocus (~1,000 µm, ~1.7× max_disp): saturated wide bump with right negative sign.
    let p_sat = ((z_s + 1_000.0) / u_p).round() as i32;
    let mut pl_sat = make_plant(prof, MaskGranularity::Fine16x16, p_sat, 0.0, 3);
    let (o_sat, _) = pl_sat.capture_frame(
        &scene,
        &active_req(scene.initial_af_roi_norm, RoiMask::full_box()),
    );
    let pk_sat = o_sat.unmasked_phase.primary_peak().expect("saturated peak");
    assert!(pk_sat.saturated);
    assert!(pk_sat.defocus_um < -400.0);
    assert!(pk_sat.sigma_um >= 140.0);
    assert!(o_sat.unmasked_phase.confidence <= 0.35);

    // 3. Extreme macro-to-street (~12 cm -> 3 m, > 3.2× max_disp): completely flat, no leak flag.
    let p_macro = (VideoSceneSpec::dist_to_ext_um(prof, ap, 0.12) / u_p).round() as i32;
    let mut pl_ext = make_plant(prof, MaskGranularity::Fine16x16, p_macro, 0.0, 3);
    let (o_ext, _) = pl_ext.capture_frame(
        &scene,
        &active_req(scene.initial_af_roi_norm, RoiMask::full_box()),
    );
    assert_eq!(o_ext.unmasked_phase.peak_count(), 0);
    assert!(!o_ext.unmasked_phase.saturated);
    assert!(o_ext.unmasked_phase.taps.iter().all(|&v| v == 0.0));
}

#[test]
fn glasses_and_fence_corrupt_unmasked_while_mask_isolates_at_16x16_and_4x4() {
    let prof = &RICOH_GR4;
    let ap = prof.lens.min_f_number;
    let u_p = prof.nominal_um_per_step();

    let cases = [
        (
            "glasses",
            0.42,
            0.34,
            ObstacleSpec::GlassesRim {
                depth_m: 0.34,
                contrast_mult: 3.2,
                rgb_linear: [0.04, 0.04, 0.05],
            },
        ),
        (
            "fence",
            1.80,
            0.85,
            ObstacleSpec::PeriodicFence {
                depth_m: 0.85,
                slat_cols_mask: 0b0000_0111_0000_0111,
                contrast_mult: 3.4,
                rgb_linear: [0.10, 0.08, 0.06],
            },
        ),
    ];

    for (name, d_subj, d_obs, obstacle) in cases {
        let mut scene = base_scene(d_subj, 12.0);
        scene.obstacle = obstacle;
        let z_s = VideoSceneSpec::dist_to_ext_um(prof, ap, d_subj);
        let z_o = VideoSceneSpec::dist_to_ext_um(prof, ap, d_obs);
        let p_init = ((0.5 * (z_s + z_o)) / u_p).round() as i32;

        for gran in MaskGranularity::ALL {
            let mut plant = make_plant(prof, gran, p_init, 0.0, 42);
            let z_l = plant.optical_um();
            let (obs, side) = plant.capture_frame(
                &scene,
                &active_req(scene.initial_af_roi_norm, RoiMask::full_box()),
            );
            let unm_pk = obs.unmasked_phase.primary_peak().expect("unmasked peak");
            let unm_z = z_l + unm_pk.defocus_um;
            // Unmasked box is pulled onto the closer high-contrast obstacle.
            assert!(
                (unm_z - z_o).abs() < (unm_z - z_s).abs(),
                "{name} {gran:?}: unmasked z={unm_z} should grab obs={z_o} over subj={z_s}"
            );

            // Masked read isolates the subject cleanly at 16×16, 8×8, AND 4×4.
            let proj = side.subject_mask.conservative_tile_projection(gran);
            let masked = obs.reduce_with_mask(&proj);
            let m_pk = masked.phase.primary_peak().expect("masked peak");
            let m_z = z_l + m_pk.defocus_um;
            assert!(
                (m_z - z_s).abs() < 5.0,
                "{name} {gran:?}: masked z={m_z} should match subj={z_s}"
            );
        }
    }

    // FineBranches crosses every 4×4 tile: 16×16 & 8×8 isolate subject, coarse 4×4 mixes twigs!
    let mut br_scene = base_scene(1.80, 12.0);
    br_scene.obstacle = ObstacleSpec::FineBranches {
        depth_m: 0.85,
        contrast_mult: 3.6,
        rgb_linear: [0.09, 0.14, 0.06],
    };
    let z_s = VideoSceneSpec::dist_to_ext_um(prof, ap, 1.80);
    let z_o = VideoSceneSpec::dist_to_ext_um(prof, ap, 0.85);
    let p_init = ((0.5 * (z_s + z_o)) / u_p).round() as i32;

    for (gran, expect_clean) in [
        (MaskGranularity::Fine16x16, true),
        (MaskGranularity::Tile8x8, true),
        (MaskGranularity::Tile4x4, false),
    ] {
        let mut plant = make_plant(prof, gran, p_init, 0.0, 99);
        let z_l = plant.optical_um();
        let (obs, side) = plant.capture_frame(
            &br_scene,
            &active_req(br_scene.initial_af_roi_norm, RoiMask::full_box()),
        );
        let proj = side.subject_mask.conservative_tile_projection(gran);
        let m_z = z_l
            + obs
                .reduce_with_mask(&proj)
                .phase
                .primary_peak()
                .expect("pk")
                .defocus_um;
        if expect_clean {
            assert!(
                (m_z - z_s).abs() < 5.0,
                "fine branches {gran:?}: {m_z} vs {z_s}"
            );
        } else {
            assert!(
                (m_z - z_o).abs() < (m_z - z_s).abs(),
                "fine branches 4x4 should be contaminated by twigs: {m_z} vs obs={z_o} subj={z_s}"
            );
        }
    }

    // 60% high-contrast background at ROI edge.
    let mut edge = base_scene(1.0, 15.0);
    edge.initial_af_roi_norm = [0.40, 0.42, 0.60, 0.58];
    edge.subject_roi_0_norm = [0.40, 0.42, 0.48, 0.58];
    edge.bg_contrast_mult = 3.6;
    let z_es = VideoSceneSpec::dist_to_ext_um(prof, ap, 1.0);
    let z_eb = VideoSceneSpec::dist_to_ext_um(prof, ap, 15.0);
    let p_e = ((0.5 * (z_es + z_eb)) / u_p).round() as i32;
    for gran in [MaskGranularity::Fine16x16, MaskGranularity::Tile4x4] {
        let mut plant = make_plant(prof, gran, p_e, 0.0, 5);
        let z_l = plant.optical_um();
        let (obs, side) = plant.capture_frame(
            &edge,
            &active_req(edge.initial_af_roi_norm, RoiMask::full_box()),
        );
        let unm_z = z_l + obs.unmasked_phase.primary_peak().expect("unm").defocus_um;
        assert!((unm_z - z_eb).abs() < (unm_z - z_es).abs());
        let proj = side.subject_mask.conservative_tile_projection(gran);
        let m_z = z_l
            + obs
                .reduce_with_mask(&proj)
                .phase
                .primary_peak()
                .expect("m")
                .defocus_um;
        assert!((m_z - z_es).abs() < 5.0);
    }
}

#[test]
fn foreground_pole_occludes_then_clears_cleanly() {
    let prof = &RICOH_GR4;
    let ap = prof.lens.min_f_number;
    let mut scene = base_scene(2.2, 14.0);
    scene.occluder = Some(TransientOccluder {
        start_ms: 300.0,
        end_ms: 650.0,
        depth_m: 0.75,
        contrast: 2.2,
        rgb_linear: [0.8, 0.1, 0.1],
    });
    let z_s = VideoSceneSpec::dist_to_ext_um(prof, ap, 2.2);
    let z_occ = VideoSceneSpec::dist_to_ext_um(prof, ap, 0.75);
    let p_init = ((0.5 * (z_s + z_occ)) / prof.nominal_um_per_step()).round() as i32;

    let sample_at = |t_ms: f64| {
        let mut pl = make_plant(prof, MaskGranularity::Fine16x16, p_init, 0.0, 1);
        pl.advance_time(EnergyPhase::ActiveAf, t_ms, false);
        let z_l = pl.optical_um();
        let (obs, side) = pl.capture_frame(
            &scene,
            &active_req(scene.initial_af_roi_norm, RoiMask::full_box()),
        );
        let z_pk = z_l + obs.unmasked_phase.primary_peak().expect("pk").defocus_um;
        (z_pk, side)
    };

    let (z_pre, s_pre) = sample_at(100.0);
    assert!(!s_pre.is_occluded && s_pre.occluded_fraction == 0.0);
    assert!((z_pre - z_s).abs() < 5.0);

    let (z_mid, s_mid) = sample_at(470.0);
    assert!(s_mid.is_occluded && s_mid.occluded_fraction > 0.9);
    assert!((z_mid - z_occ).abs() < 5.0);

    let (z_post, s_post) = sample_at(700.0);
    assert!(!s_post.is_occluded && s_post.occluded_fraction == 0.0);
    assert!((z_post - z_s).abs() < 5.0);
}

#[test]
fn approaching_walker_shifts_focus_during_shutter_lag_and_reframe_cosine() {
    for prof in profiles::ALL {
        let ap = prof.lens.min_f_number;
        let mut scene = base_scene(2.0, 14.0);
        scene.subject_vz_mps = -1.2;
        let t_rel = 500.0;
        let lag = prof.body.shutter_lag_ms();
        let s_rel = scene.snapshot_at(prof, ap, t_rel);
        let s_cap = scene.snapshot_at(prof, ap, t_rel + lag);
        assert!(s_cap.subject_dist_m < s_rel.subject_dist_m);
        assert!(
            s_cap.subject_ext_um > s_rel.subject_ext_um + 1.0,
            "{}: expected focus shift during {lag} ms lag",
            prof.id
        );
    }

    // Exact pinhole reframe cosine geometry: d_plane = d_0 * cos(theta_now) / cos(theta_0).
    let prof = &RICOH_GR4;
    let ap = prof.lens.min_f_number;
    let mut rf_scene = base_scene(1.2, 12.0);
    rf_scene.reframe = Some(ReframeSpec {
        start_ms: 100.0,
        end_ms: 400.0,
        delta_norm: [-0.25, -0.38],
    });
    let s0 = rf_scene.snapshot_at(prof, ap, 0.0);
    let s1 = rf_scene.snapshot_at(prof, ap, 500.0);
    let expected_cos = ray_cosine_at_norm(prof, 0.25, 0.12) / ray_cosine_at_norm(prof, 0.5, 0.5);
    assert!(expected_cos < 0.95);
    assert!((s1.reframe_cosine_ratio - expected_cos).abs() < 1e-6);
    assert!((s1.subject_dist_m - s0.subject_dist_m * expected_cos).abs() < 1e-6);
    assert!(s1.subject_ext_um > s0.subject_ext_um);
}

#[test]
fn pdaf_coverage_geometry_causal_timestamps_and_no_imu() {
    let scene = base_scene(2.0, 12.0);
    for (prof, outer_roi) in [
        (&RICOH_GR4, [0.42, 0.03, 0.58, 0.11]),
        (&RICOH_GR3, [0.42, 0.05, 0.58, 0.18]),
        (&FUJI_X100VI, [0.42, 0.01, 0.58, 0.06]),
        (&FUJI_XT30III, [0.42, 0.005, 0.58, 0.04]),
        (&REF_COMPACT_CDAF, [0.42, 0.42, 0.58, 0.58]),
    ] {
        let mut pl = make_plant(prof, MaskGranularity::Tile4x4, 20, 1.0, 17);
        let (obs, _) = pl.capture_frame(&scene, &active_req(outer_roi, RoiMask::empty()));
        assert_eq!(obs.unmasked_phase.in_pdaf_fraction, 0.0, "{}", prof.id);
        assert_eq!(obs.unmasked_phase.peak_count(), 0, "{}", prof.id);
        assert!(obs.delivery_ms > obs.exposure_mid_ms + obs.readout_delay_ms - 1e-9);
        assert_eq!(obs.masked_effective_area_frac, 0.0);
        assert!(obs.masked_cdaf.fv_hi.is_finite());
    }

    // Missing IMU produces clean zeros (never NaN).
    let no_imu = RICOH_GR4.without_imu();
    let mut shaky = base_scene(2.0, 12.0);
    shaky.tremor_rad_s = 0.5;
    let mut pl = make_plant(&no_imu, MaskGranularity::Tile4x4, 20, 1.0, 19);
    let (obs, _) = pl.capture_frame(
        &shaky,
        &active_req(shaky.initial_af_roi_norm, RoiMask::full_box()),
    );
    assert_eq!(obs.gyro_rad_s, [0.0, 0.0]);
    assert_eq!(obs.stabilized_gyro_rad_s, [0.0, 0.0]);
    assert_eq!(obs.body_pitch_rad, 0.0);
}

#[test]
fn future_scene_changes_cannot_leak_into_earlier_causal_frame() {
    let s_a = base_scene(2.0, 12.0);
    let mut s_b = s_a.clone();
    // Perturb strictly future events and eval-only flags.
    s_b.occluder = Some(TransientOccluder {
        start_ms: 200.0,
        end_ms: 500.0,
        depth_m: 0.5,
        contrast: 3.0,
        rgb_linear: [1.0, 0.0, 0.0],
    });
    s_b.reframe = Some(ReframeSpec {
        start_ms: 200.0,
        end_ms: 500.0,
        delta_norm: [-0.3, -0.3],
    });
    s_b.is_unfocusable = true;
    s_b.is_stationary_wobble_check = true;

    let mut pa = make_plant(&RICOH_GR4, MaskGranularity::Fine16x16, 35, 1.0, 1234);
    let mut pb = make_plant(&RICOH_GR4, MaskGranularity::Fine16x16, 35, 1.0, 1234);
    let (oa, _) = pa.capture_frame(
        &s_a,
        &active_req(s_a.initial_af_roi_norm, RoiMask::full_box()),
    );
    let (ob, _) = pb.capture_frame(
        &s_b,
        &active_req(s_b.initial_af_roi_norm, RoiMask::full_box()),
    );
    assert_eq!(
        oa, ob,
        "future scene state leaked into earlier CausalFrameObs"
    );
}

#[test]
fn rolling_preview_duty_cap_enforced_and_safety_bounds() {
    let mut pl = WholeSystemPlant::new(WholeSystemPlantConfig {
        profile: RICOH_GR4,
        battery: None,
        granularity: MaskGranularity::Tile4x4,
        power_mode: PowerMode::ContinuousTrack,
        aperture_f: None,
        ambient_temp_c: 22.0,
        domain_randomization: false,
        initial_optical_pulse: 0,
        initial_dir: MotorDir::Near,
        start_time_ms: -5_000.0,
        seed: 9,
        noise_scale: 1.0,
    });
    let max_v = RICOH_GR4.actuator().max_velocity_sps;
    // Try slamming back and forth 10 times during ContinuousTrack preview.
    for i in 0..10 {
        let tgt = if i % 2 == 0 { 9_999 } else { -9_999 };
        let _ = pl.move_to(EpisodePhase::PreviewCarry, tgt, max_v, false);
    }
    let audit = pl.safety_audit();
    assert_eq!(audit.safety_violations, 0);
    assert_eq!(audit.slew_violations, 0);
    assert_eq!(audit.preview_duty_violations, 0);
    assert!(audit.max_preview_duty_10s <= PRE_TRIGGER_MAX_DUTY + 1e-6);
    assert!(audit.preview_moves_duty_clipped > 0);

    // Overspeed request is flagged while applied velocity remains strictly clamped.
    pl.begin_active_af();
    let r = pl.move_to(EpisodePhase::ActiveAf, 100, max_v + 500, false);
    assert!(r.applied_pps <= max_v);
    assert_eq!(pl.safety_audit().slew_violations, 1);
    assert_eq!(pl.safety_audit().safety_violations, 0);
}
