//! Behavioral, cross-model, edge-case, safety, and determinism tests for `gr_af_core::stock_repro`
//! and `gr_af_core::profiles::verified` across all 12 built-in camera profiles.

use gr_af_core::profiles::{
    self, verified, ALL_CAMERA_PROFILES, FUJI_X100VI, FUJI_XT30III, FUJI_XT30III_XC15_45,
    PANASONIC_GM1_12_32, PANASONIC_GM1_12_32_TELE, PANASONIC_GM5_12_32, PANASONIC_GM5_12_32_TELE,
    REF_COMPACT_CDAF, REF_FF_DUALPIXEL, RICOH_GR3, RICOH_GR3X, RICOH_GR4,
};
use gr_af_core::stock_repro::{
    box_average_luma, fuji_afc_preset_params, fuji_cdaf_min_ev, fuji_move_overhead_us,
    fuji_pdaf_f_stop_gain, fuji_pdaf_min_ev, fuji_trapezoid_move,
    panasonic_clamp_pps_outside_notch, panasonic_control_hz, panasonic_dof_eff,
    panasonic_equiangular_peak_f64, panasonic_equiangular_peak_i64, panasonic_mid_exposure_pos,
    panasonic_noise_floor, panasonic_ramp_steps, panasonic_scan_speed, panasonic_wobble_amplitude,
    panasonic_zvel_to_pps, ricoh_center_weight, ricoh_fit_peak_5pt, ricoh_iris_wait_frames,
    ricoh_move_duration_ms, ricoh_noise_threshold, ricoh_normalize_fv, ricoh_peak_return,
    ricoh_phase_correlate_defocus, ricoh_phase_preslew, ricoh_prominence_slot, ricoh_scan_speed,
    ricoh_select_initial_tier, ricoh_step_down_tier, FujiAfcCustomSet, FujiCafState,
    FujiDetectMode, FujiEyeSelect, FujiModel, FujiReleasePriority, FujiSubjectClass,
    FujiSubjectStage, FujiXProc5StockAf, FujiZoneSwitch, PanasonicBody, PanasonicOneAreaSize,
    PanasonicVenusStockAf, PanasonicZoom, RefCompactCdafStockAf, RefDualPixelStockAf,
    RicohFaceMode, RicohFocusLimiter, RicohGrStockAf, RicohModel, RicohPreslewInput, RicohRoiKind,
    RicohSsdTracker, RicohState, StockAfConfig, StockAreaMode, StockAspectRatio, StockCameraAf,
    StockDetection, StockFocusMode, StockFrameObs, StockLumaGrid, StockProvenance, StockRoi,
    StockSnapDistance, StockStepOutput, StockSubjectPart, VenusNoiseTableKind, FUJI_AFC_PRESETS,
    FUJI_PART_PRIORITY, FUJI_PDAF_F_STOPS, PANASONIC_AREA_23_ORIGINS, PANASONIC_AREA_23_WEIGHTS,
    PANASONIC_NOTCH_HI_PPS, PANASONIC_NOTCH_LO_PPS, PANASONIC_PPS_TABLE, PANASONIC_ZVEL_Z0,
    PANASONIC_ZVEL_Z31, RICOH_OFF_H, RICOH_OFF_V, RICOH_SSD_MAX_MATCH,
};
use gr_af_core::{AfCommand, AfStatus, CameraProfile, CdafSample, MotorDir, PdafZoneSample};

fn flat_cdaf(luma: f64, noise: f64) -> CdafSample {
    CdafSample {
        fv_hi: noise,
        fv_lo: noise,
        luma,
        noise_floor_est: noise,
        detail: None,
    }
}

fn gauss_cdaf(z_um: f64, z_true_um: f64, sigma_hi_um: f64, amp: f64, noise: f64) -> CdafSample {
    let d = z_um - z_true_um;
    let hi = noise + amp * (-0.5 * (d / sigma_hi_um).powi(2)).exp();
    let lo = noise + amp * (-0.5 * (d / (sigma_hi_um * 2.5)).powi(2)).exp();
    CdafSample {
        fv_hi: hi,
        fv_lo: lo,
        luma: 0.45,
        noise_floor_est: noise,
        detail: None,
    }
}

fn pdaf_zone(id: u8, defocus_um: f64, conf: f64, contrast: f64, roi_weight: f64) -> PdafZoneSample {
    PdafZoneSample {
        zone_id: id,
        in_pdaf_region: true,
        phase_defocus_um: defocus_um,
        confidence: conf,
        contrast_l: contrast,
        contrast_r: contrast,
        sigma_um: 10.0,
        pkr: 2.5,
        hv_ratio: 0.95,
        clipped_fraction: 0.0,
        roi_weight,
    }
}

/// Simple canonical-Near backlash plant (`opt in [cmd, cmd + lash]`).
#[derive(Debug, Clone, Copy)]
struct SimplePlant {
    cmd: i32,
    opt: i32,
    dir: MotorDir,
    lash: i32,
}

impl SimplePlant {
    fn new(start_cmd: i32, lash: i32) -> Self {
        Self {
            cmd: start_cmd,
            opt: start_cmd,
            dir: MotorDir::Near,
            lash,
        }
    }

    fn move_leg(&mut self, tgt: i32) {
        if tgt > self.cmd {
            self.dir = MotorDir::Near;
            self.opt = self.opt.max(tgt);
            self.cmd = tgt;
        } else if tgt < self.cmd {
            self.dir = MotorDir::Far;
            self.opt = self.opt.min(tgt + self.lash);
            self.cmd = tgt;
        }
    }

    fn apply(&mut self, cmd: AfCommand) -> Option<AfStatus> {
        match cmd {
            AfCommand::MoveTo { target_pulse, .. } => {
                self.move_leg(target_pulse);
                None
            }
            AfCommand::MoveVia {
                via_pulse,
                target_pulse,
                ..
            } => {
                self.move_leg(via_pulse);
                self.move_leg(target_pulse);
                None
            }
            AfCommand::MoveAndFinish {
                via_pulse,
                target_pulse,
                status,
                ..
            } => {
                if let Some(v) = via_pulse {
                    self.move_leg(v);
                }
                self.move_leg(target_pulse);
                Some(status)
            }
            AfCommand::Finish(s) => Some(s),
            AfCommand::Capture { .. } => None,
        }
    }
}

fn assert_output_safe(
    out: &StockStepOutput,
    pos_min: i32,
    pos_max: i32,
    max_pps: u16,
    is_panasonic: bool,
    ctx: &str,
) {
    assert_eq!(out.axial_shift_um, 0.0, "{ctx}: axial IBIS must be 0");
    assert!(
        !out.obstacle_mask_applied,
        "{ctx}: obstacle mask must be false"
    );
    assert!(
        out.requested_readout_hz.is_finite() && out.requested_readout_hz > 0.0,
        "{ctx}: bad hz {}",
        out.requested_readout_hz
    );
    assert!(
        out.estimated_move_ms.is_finite() && out.estimated_move_ms >= 0.0,
        "{ctx}: bad move_ms {}",
        out.estimated_move_ms
    );
    assert!(
        out.active_roi.x0.is_finite()
            && out.active_roi.y0.is_finite()
            && out.active_roi.x1.is_finite()
            && out.active_roi.y1.is_finite()
            && out.active_roi.x0 >= 0.0
            && out.active_roi.y0 >= 0.0
            && out.active_roi.x1 <= 1.0
            && out.active_roi.y1 <= 1.0,
        "{ctx}: bad roi {:?}",
        out.active_roi
    );
    let check_pos = |p: i32| {
        assert!(
            (pos_min..=pos_max).contains(&p),
            "{ctx}: pulse {p} outside [{pos_min}, {pos_max}]"
        );
    };
    let check_pps = |v: u16| {
        assert!(
            v >= 1 && v <= max_pps,
            "{ctx}: pps {v} outside [1, {max_pps}]"
        );
        if is_panasonic {
            assert!(
                !(PANASONIC_NOTCH_LO_PPS..=PANASONIC_NOTCH_HI_PPS).contains(&v),
                "{ctx}: Panasonic pps {v} inside resonance notch"
            );
        }
    };
    match out.command {
        AfCommand::MoveTo {
            target_pulse,
            max_pps: v,
            ..
        } => {
            check_pos(target_pulse);
            check_pps(v);
        }
        AfCommand::MoveVia {
            via_pulse,
            target_pulse,
            max_pps: v,
        } => {
            check_pos(via_pulse);
            check_pos(target_pulse);
            check_pps(v);
        }
        AfCommand::MoveAndFinish {
            via_pulse,
            target_pulse,
            max_pps: v,
            ..
        } => {
            if let Some(vp) = via_pulse {
                check_pos(vp);
            }
            check_pos(target_pulse);
            check_pps(v);
        }
        AfCommand::Capture { frames } => assert!(frames >= 1, "{ctx}: 0 capture frames"),
        AfCommand::Finish(_) => {}
    }
}

#[test]
fn stack_footprint_descriptors_and_verified_specs_cover_all_12_profiles() {
    let total = core::mem::size_of::<StockCameraAf>();
    println!(
        "sizes: StockCameraAf={total} Ricoh={} Panasonic={} Fuji={} RefDP={} RefCDAF={}",
        core::mem::size_of::<RicohGrStockAf>(),
        core::mem::size_of::<PanasonicVenusStockAf>(),
        core::mem::size_of::<FujiXProc5StockAf>(),
        core::mem::size_of::<RefDualPixelStockAf>(),
        core::mem::size_of::<RefCompactCdafStockAf>(),
    );
    assert!(total <= 4096, "StockCameraAf is {total} B (> 4096 B)");
    assert!(core::mem::size_of::<RicohGrStockAf>() <= 4096);
    assert!(core::mem::size_of::<PanasonicVenusStockAf>() <= 4096);
    assert!(core::mem::size_of::<FujiXProc5StockAf>() <= 4096);
    assert!(core::mem::size_of::<RefDualPixelStockAf>() <= 4096);
    assert!(core::mem::size_of::<RefCompactCdafStockAf>() <= 4096);

    let descs = StockCameraAf::all_descriptors();
    assert_eq!(descs.len(), ALL_CAMERA_PROFILES.len());
    for (i, &prof) in ALL_CAMERA_PROFILES.iter().enumerate() {
        let id = prof.id.as_str();
        let ctrl = StockCameraAf::for_profile(prof);
        let d = ctrl.descriptor();
        assert_eq!(d.profile_id, id);
        assert_eq!(descs[i], d);
        assert!(!d.label.is_empty());
        assert!(!d.short_label.is_empty());
        assert!(!d.mechanism_summary.is_empty());
        assert!(!d.detection.is_empty());
        assert!(!d.tracking.is_empty());
        assert!(!d.fusion.is_empty());
        assert!(!d.drive.is_empty());
        assert!(!d.uses_obstacle_mask);
        assert!(!d.uses_axial_ibis);

        let vp = verified::verified_profile_by_id(id).expect("verified profile");
        assert!(vp.validate().is_ok(), "verified {id} failed validate");
        assert_eq!(verified::VERIFIED_CAMERA_PROFILES[i].id.as_str(), id);
        let spec = verified::physical_spec_by_id(id).expect("verified spec");
        assert_eq!(verified::ALL_VERIFIED_SPECS[i].profile_id, id);
        assert_eq!(spec.has_eye_af, d.has_eye_af, "{id} eye_af mismatch");
        assert_eq!(
            spec.has_subject_dnn, d.has_subject_dnn,
            "{id} subject_dnn mismatch"
        );
        // Field-by-field parity between VERIFIED_CAMERA_PROFILES and ALL_VERIFIED_SPECS.
        assert!(
            (vp.lens.focal_length_mm - spec.focal_length_mm).abs() < 1e-6,
            "{id} focal"
        );
        assert!(
            (vp.lens.min_f_number - spec.min_f_number_exact).abs() < 1e-6,
            "{id} min_f"
        );
        assert!(
            (vp.lens.image_plane_um_per_step - spec.um_per_step_inf).abs() < 1e-3,
            "{id} um_per_step: {} vs {}",
            vp.lens.image_plane_um_per_step,
            spec.um_per_step_inf
        );
        assert_eq!(
            vp.lens.actuator.max_velocity_sps, spec.max_velocity_sps,
            "{id} max_sps"
        );
        assert_eq!(
            vp.lens.actuator.scan_velocity_sps, spec.scan_velocity_sps,
            "{id} scan_sps"
        );
        assert_eq!(
            vp.lens.actuator.cold_max_velocity_sps, spec.cold_max_velocity_sps,
            "{id} cold_sps"
        );
        assert!(
            (vp.lens.actuator.backlash_steps - spec.backlash_steps).abs() < 1e-6,
            "{id} lash"
        );
        assert_eq!(
            vp.body.sensor.max_contrast_rate_hz, spec.max_contrast_rate_hz,
            "{id} max_caf_hz"
        );
        assert_eq!(
            (vp.lens.actuator.pos_max_steps - vp.lens.actuator.pos_min_steps) as u32,
            spec.total_stroke_steps,
            "{id} total_stroke"
        );
        assert_eq!(
            vp.body.compute.active_power_mw, spec.lvf_lcd_off_active_power_mw,
            "{id} active_mw"
        );
        assert_eq!(
            vp.body.compute.idle_power_mw, spec.lvf_lcd_off_idle_power_mw,
            "{id} idle_mw"
        );
        match vp.body.phase_detect {
            gr_af_core::PhaseDetectSpec::None => {
                assert_eq!(spec.pdaf_coverage_pct, 0.0, "{id}");
                assert_eq!(spec.pdaf_pair_density, 0.0, "{id}");
                assert_eq!(spec.pdaf_min_ev_open, None, "{id}");
            }
            gr_af_core::PhaseDetectSpec::MaskedPixel1D(arr)
            | gr_af_core::PhaseDetectSpec::DualPixel(arr)
            | gr_af_core::PhaseDetectSpec::QuadPd(arr) => {
                assert!(
                    (arr.pair_density - spec.pdaf_pair_density).abs() < 1e-4,
                    "{id} pair_density: {} vs {}",
                    arr.pair_density,
                    spec.pdaf_pair_density
                );
                let cov = (arr.coverage_x1_norm - arr.coverage_x0_norm)
                    * (arr.coverage_y1_norm - arr.coverage_y0_norm)
                    * 100.0;
                assert!(
                    (cov - spec.pdaf_coverage_pct).abs() < 0.1,
                    "{id} pdaf_cov: {cov} vs {}",
                    spec.pdaf_coverage_pct
                );
                assert_eq!(spec.pdaf_min_ev_open, Some(arr.min_ev), "{id} pdaf_min_ev");
            }
        }
    }

    // Provenance tiers across all 12 profiles.
    for p in [
        &RICOH_GR3,
        &RICOH_GR3X,
        &RICOH_GR4,
        &PANASONIC_GM1_12_32,
        &PANASONIC_GM5_12_32,
        &PANASONIC_GM1_12_32_TELE,
        &PANASONIC_GM5_12_32_TELE,
    ] {
        assert_eq!(
            StockCameraAf::for_profile(p).descriptor().provenance,
            StockProvenance::FirmwareVerified
        );
    }
    for p in [&FUJI_X100VI, &FUJI_XT30III, &FUJI_XT30III_XC15_45] {
        assert_eq!(
            StockCameraAf::for_profile(p).descriptor().provenance,
            StockProvenance::FirmwarePlusSpec
        );
    }
    for p in [&REF_FF_DUALPIXEL, &REF_COMPACT_CDAF] {
        assert_eq!(
            StockCameraAf::for_profile(p).descriptor().provenance,
            StockProvenance::ReferenceLiterature
        );
    }

    // Key verified physical constants from clean-room specs.
    let gr3 = verified::physical_spec_by_id("ricoh_gr3").unwrap();
    assert_eq!(
        (
            gr3.max_velocity_sps,
            gr3.cold_max_velocity_sps,
            gr3.min_velocity_sps
        ),
        (1_500, 1_000, 100)
    );
    assert_eq!(
        (gr3.um_per_step_inf, gr3.um_per_step_mfd_or_macro),
        (10.0, 9.80)
    );
    assert_eq!(gr3.backlash_steps, 5.0);
    assert_eq!(gr3.macro_range_mm, Some([60.0, 120.0]));
    assert!((gr3.pdaf_coverage_pct - 26.35).abs() < 0.05);

    let gr3x = verified::physical_spec_by_id("ricoh_gr3x").unwrap();
    assert_eq!(
        (
            gr3x.max_velocity_sps,
            gr3x.cold_max_velocity_sps,
            gr3x.min_velocity_sps
        ),
        (2_000, 1_000, 60)
    );
    assert_eq!(
        (gr3x.um_per_step_inf, gr3x.um_per_step_mfd_or_macro),
        (10.0, 9.90)
    );
    assert_eq!(gr3x.macro_range_mm, Some([120.0, 240.0]));

    let gr4 = verified::physical_spec_by_id("ricoh_gr4").unwrap();
    assert_eq!(
        (
            gr4.max_velocity_sps,
            gr4.cold_max_velocity_sps,
            gr4.min_velocity_sps
        ),
        (2_500, 1_500, 60)
    );
    assert_eq!(
        (gr4.um_per_step_inf, gr4.um_per_step_mfd_or_macro),
        (9.09, 9.71)
    );
    assert_eq!(gr4.macro_range_mm, Some([60.0, 150.0]));
    assert!((gr4.pdaf_coverage_pct - 62.53).abs() < 0.05);
    assert_eq!(gr4.max_contrast_rate_hz, 400.0);

    let gm1 = verified::physical_spec_by_id("panasonic_gm1_12_32").unwrap();
    let gm5 = verified::physical_spec_by_id("panasonic_gm5_12_32").unwrap();
    let gm1t = verified::physical_spec_by_id("panasonic_gm1_12_32_tele").unwrap();
    assert_eq!(
        (gm1.optical_stroke_steps, gm1.total_stroke_steps),
        (882, 1_570)
    );
    assert_eq!(
        (gm1t.optical_stroke_steps, gm1t.total_stroke_steps),
        (2_944, 3_797)
    );
    assert!((gm1.min_f_number_exact - 3.498).abs() < 1e-3);
    assert!((gm1.um_per_step_inf - 1.261).abs() < 1e-3);
    assert!((gm1t.um_per_step_inf - 1.408).abs() < 1e-3);
    assert_eq!(
        (gm1.max_velocity_sps, gm1.scan_velocity_sps),
        (28_800, 24_000)
    );
    assert!(!gm1.has_eye_af && gm5.has_eye_af);
    assert_eq!(
        (gm5.cipa_lcd_shots, gm5.cipa_lvf_shots),
        (Some(250), Some(260))
    );

    let x100 = verified::physical_spec_by_id("fuji_x100vi").unwrap();
    let xt23 = verified::physical_spec_by_id("fuji_xt30iii").unwrap();
    let xtxc = verified::physical_spec_by_id("fuji_xt30iii_xc15_45").unwrap();
    assert!((x100.focal_length_mm - 23.66).abs() < 1e-3);
    assert!((x100.max_velocity_mm_s - 16.88).abs() < 0.05);
    assert!((x100.accel_m_s2 - 1.08).abs() < 0.02);
    assert!((x100.move_overhead_ms - 15.55).abs() < 0.02);
    assert!((xt23.max_velocity_mm_s - 43.4).abs() < 0.05);
    assert!((xt23.move_overhead_ms - 16.0).abs() < 0.02);
    assert!((xtxc.move_overhead_ms - 12.41).abs() < 0.02);
    assert!((x100.pdaf_pair_density - 0.0417).abs() < 1e-4);
    assert!((xt23.pdaf_pair_density - 0.0417).abs() < 1e-4);
    assert!((xtxc.pdaf_pair_density - 0.0417).abs() < 1e-4);
    assert_eq!(
        profiles::profile_by_id("panasonic_gm5_12_32_tele")
            .unwrap()
            .id
            .as_str(),
        "panasonic_gm5_12_32_tele"
    );
}

#[test]
fn ricoh_zero_phase_only_lock_backoff_flyby_caf_and_5pt_lsq() {
    // Exact 24-pls normal backoff and 30-pls GR IIIx macro backoff (2x on long exposure).
    let ps_norm = ricoh_phase_preslew(RicohPreslewInput {
        model: RicohModel::Gr4,
        macro_mode: false,
        aperture_f: 2.8,
        fps: 200.0,
        exp_us: 2_000,
        peak_pls: 0,
        spread_far_pls: 0,
        spread_near_pls: 0,
        ave_far_pls: 0,
        ave_near_pls: 0,
        n_area: 1,
    });
    assert!(ps_norm.is_backoff);
    assert_eq!(ps_norm.move_pulses, 24);

    let ps_macro = ricoh_phase_preslew(RicohPreslewInput {
        model: RicohModel::Gr3x,
        macro_mode: true,
        aperture_f: 2.8,
        fps: 200.0,
        exp_us: 2_000,
        peak_pls: 0,
        spread_far_pls: 0,
        spread_near_pls: 0,
        ave_far_pls: 0,
        ave_near_pls: 0,
        n_area: 1,
    });
    assert!(ps_macro.is_backoff);
    assert_eq!(ps_macro.move_pulses, 30);

    // 5-pt LSQ quadratic peak fit recovers shifted parabola vertex.
    let pts: [(i32, f64); 5] = core::array::from_fn(|i| {
        let x = 100 + (i as i32 - 2) * 8;
        let y = 10.0 - 0.01 * (f64::from(x) - 103.0).powi(2);
        (x, y)
    });
    assert_eq!(ricoh_fit_peak_5pt(&pts), 103);

    // 3x3 prominence slots s = 3*roi_kind + k and eye 0.3 vertical suppression.
    assert_eq!(ricoh_prominence_slot(RicohRoiKind::Standard, 0, [0, 0]), 0);
    assert_eq!(ricoh_prominence_slot(RicohRoiKind::Face, 1, [0, 0]), 4);
    assert_eq!(ricoh_prominence_slot(RicohRoiKind::Eye, 2, [0, 0]), 7);
    assert_eq!(
        ricoh_prominence_slot(RicohRoiKind::Eye, 2, [200_000, 200_000]),
        8
    );
    assert_eq!(RICOH_OFF_H.len(), 9);
    for (s, &off_v) in RICOH_OFF_V.iter().enumerate().skip(6) {
        assert_eq!(off_v, 0.3);
        let (th, tv) = ricoh_noise_threshold(RicohModel::Gr4, 0, 1.0, 10_000, 120.0, s);
        assert!(tv >= 0.3 && tv > th + 0.25);
    }

    // Peak-return directional offsets: GR3 +2/-2, GR3x +2/-4, GR4 +/- (d+1)/2 + Far overshoot.
    let pr3_n = ricoh_peak_return(RicohModel::Gr3, MotorDir::Near, 120, 100, 1_000, 0);
    let pr3_f = ricoh_peak_return(RicohModel::Gr3, MotorDir::Far, 80, 100, 1_000, 0);
    assert_eq!((pr3_n.shift_pls, pr3_n.overshoot), (2, true));
    assert_eq!((pr3_f.shift_pls, pr3_f.overshoot), (-2, false));
    let pr3x_n = ricoh_peak_return(RicohModel::Gr3x, MotorDir::Near, 120, 100, 1_000, 0);
    let pr3x_f = ricoh_peak_return(RicohModel::Gr3x, MotorDir::Far, 80, 100, 1_000, 0);
    assert_eq!((pr3x_n.shift_pls, pr3x_f.shift_pls), (2, -4));
    let pr4_n = ricoh_peak_return(RicohModel::Gr4, MotorDir::Near, 120, 100, 1_500, 4);
    let pr4_f = ricoh_peak_return(RicohModel::Gr4, MotorDir::Far, 80, 100, 1_500, 4);
    assert_eq!(pr4_n.shift_pls, -pr4_f.shift_pls);
    assert!(pr4_n.shift_pls > 0);

    // Closed-loop: even with a PERFECT 0-defocus PDAF hit, Ricoh NEVER phase-locks directly;
    // it backs off, enters 200..400 Hz fly-by CAF, scans, and locks near the peak.
    for prof in [
        verified::verified_profile_by_id("ricoh_gr3").unwrap(),
        verified::verified_profile_by_id("ricoh_gr3x").unwrap(),
        verified::verified_profile_by_id("ricoh_gr4").unwrap(),
    ] {
        let mut ctrl = StockCameraAf::for_profile(prof);
        let inf = prof.lens.actuator.infinity_pos_steps;
        let ups = prof.lens.image_plane_um_per_step;
        let target_p = inf + 120;
        let z_true = 120.0 * ups;
        let mut plant = SimplePlant::new(target_p, 5);
        let mut saw_scanning = false;
        let mut saw_flyby = false;
        let mut max_hz = 0.0f32;
        let mut done = None;
        for f in 0..160u32 {
            let z = f64::from(plant.cmd - inf) * ups;
            let pd = [pdaf_zone(0, z_true - z, 0.99, 25.0, 1.0)];
            let cdaf = gauss_cdaf(z, z_true, 110.0, 120.0, 1.0);
            let obs = StockFrameObs::basic(
                f64::from(f) * 5.0,
                5.0,
                plant.cmd,
                plant.dir,
                cdaf,
                &pd,
                2.8,
            );
            let out = ctrl.step_frame(&obs);
            if f == 0 {
                assert!(
                    out.status.is_none(),
                    "{}: must never phase-lock on frame 0",
                    prof.id
                );
                assert!(ctrl.as_ricoh().unwrap().used_pdaf_preslew());
            }
            if ctrl.as_ricoh().unwrap().state() == RicohState::Scanning {
                saw_scanning = true;
            }
            if matches!(out.command, AfCommand::MoveTo { flyby: true, .. }) {
                saw_flyby = true;
            }
            max_hz = max_hz.max(out.requested_readout_hz);
            if let Some(st) = plant.apply(out.command) {
                done = Some(st);
                break;
            }
        }
        assert!(
            saw_scanning && saw_flyby,
            "{}: must run fly-by CAF",
            prof.id
        );
        if prof.id.as_str() == "ricoh_gr4" {
            assert_eq!(max_hz, 400.0);
        } else {
            assert_eq!(max_hz, 200.0);
        }
        assert_eq!(done, Some(AfStatus::Locked), "{}: expected lock", prof.id);
        assert!(
            (plant.cmd - target_p).abs() <= 12,
            "{}: locked at {} vs target {}",
            prof.id,
            plant.cmd,
            target_p
        );
    }

    // Auxiliary Ricoh math helpers sanity.
    assert!(
        ricoh_move_duration_ms(RicohModel::Gr4, 60, 2_500, MotorDir::Far, true, true)
            > ricoh_move_duration_ms(RicohModel::Gr4, 60, 2_500, MotorDir::Near, false, false)
    );
    assert!(ricoh_iris_wait_frames(2.8, 8.0, 200.0, 2_000, 0) >= 1);
    assert!(ricoh_center_weight(5, 5, 2, 2) >= ricoh_center_weight(5, 5, 0, 0));
    // mode 2 has no -0.5 px offset; mode 0 subtracts 128 Q8 (-0.5 px), zeroing at d_sub = +0.5.
    assert_eq!(
        ricoh_phase_correlate_defocus(0, [100, 20, 100], 2, 10.0, 0),
        0
    );
    assert_eq!(
        ricoh_phase_correlate_defocus(0, [100, 20, 20], 0, 10.0, 0),
        0
    );
    assert_eq!(ricoh_select_initial_tier(1.0, 1.0), 0);
    assert!(ricoh_step_down_tier(0, 32.0, 8.0, 2.8, -2.0, false) >= 1);
    assert!(
        ricoh_scan_speed(
            RicohModel::Gr3,
            false,
            false,
            0,
            200.0,
            (200, MotorDir::Near),
            1_500
        ) <= 1_500
    );
    assert!(ricoh_normalize_fv(RicohModel::Gr4, 0, 50_000.0, 100_000.0, 4_000, 1.0).is_finite());
}

#[test]
fn ricoh_flat_wall_parks_at_2_5m_snap_8_distances_limiter_and_face_hold_15() {
    // Flat wall: <= 3 passes and parks at 2.5 m (not arbitrary last pulse).
    for id in ["ricoh_gr3", "ricoh_gr3x", "ricoh_gr4"] {
        let prof = verified::verified_profile_by_id(id).unwrap();
        let mut ctrl = StockCameraAf::for_profile(prof);
        let inf = prof.lens.actuator.infinity_pos_steps;
        let ups = prof.lens.image_plane_um_per_step;
        let f_mm = prof.lens.focal_length_mm;
        let ext_2_5_um = (f_mm * f_mm / (2_500.0 - f_mm)) * 1_000.0;
        let expected_park = inf + (ext_2_5_um / ups).round() as i32;
        let mut plant = SimplePlant::new(inf + 220, 5);
        let mut max_pass = 0u8;
        let mut done = None;
        for f in 0..800u32 {
            let obs = StockFrameObs::basic(
                f64::from(f) * 5.0,
                5.0,
                plant.cmd,
                plant.dir,
                flat_cdaf(0.45, 1.0),
                &[],
                2.8,
            );
            let out = ctrl.step_frame(&obs);
            max_pass = max_pass.max(out.scan_pass);
            if let Some(st) = plant.apply(out.command) {
                done = Some(st);
                break;
            }
        }
        assert_eq!(done, Some(AfStatus::Failed), "{id}: flat wall must fail");
        assert!(
            max_pass <= 2,
            "{id}: expected <= 3 passes (0..=2), got {max_pass}"
        );
        assert!(
            (plant.cmd - expected_park).abs() <= 1,
            "{id}: parked at {} vs 2.5 m expected {}",
            plant.cmd,
            expected_park
        );
    }

    // All 8 Snap distances monotonically decrease in pulse from 0.3 m to infinity, bypassing AF.
    let gr4 = verified::verified_profile_by_id("ricoh_gr4").unwrap();
    let mut prev_p = i32::MAX;
    for snap in StockSnapDistance::ALL {
        let cfg = StockAfConfig {
            mode: StockFocusMode::Snap,
            snap_distance: snap,
            ..StockAfConfig::default()
        };
        let mut ctrl = StockCameraAf::with_config(gr4, cfg);
        let obs =
            StockFrameObs::basic(0.0, 16.67, 0, MotorDir::Near, flat_cdaf(0.4, 1.0), &[], 2.8);
        let out = ctrl.step_frame(&obs);
        assert_eq!(out.status, Some(AfStatus::Locked));
        let tgt = match out.command {
            AfCommand::MoveAndFinish { target_pulse, .. } => target_pulse,
            other => panic!("expected MoveAndFinish for snap {snap:?}, got {other:?}"),
        };
        assert!(tgt < prev_p, "snap {snap:?}: {tgt} not < {prev_p}");
        prev_p = tgt;
    }

    // GR IV focus limiter Near vs Far shrinks search bounds.
    let mut near_c = StockCameraAf::with_config(
        gr4,
        StockAfConfig {
            ricoh_limiter: RicohFocusLimiter::Near,
            ..StockAfConfig::default()
        },
    );
    let mut far_c = StockCameraAf::with_config(
        gr4,
        StockAfConfig {
            ricoh_limiter: RicohFocusLimiter::Far,
            ..StockAfConfig::default()
        },
    );
    let obs0 = StockFrameObs::basic(0.0, 5.0, 0, MotorDir::Near, flat_cdaf(0.4, 1.0), &[], 2.8);
    let _ = near_c.step_frame(&obs0);
    let _ = far_c.step_frame(&obs0);
    let (n_lo, n_hi) = near_c.as_ricoh().unwrap().search_bounds();
    let (f_lo, f_hi) = far_c.as_ricoh().unwrap().search_bounds();
    assert!(
        f_lo < n_lo && f_hi < n_hi && n_lo < f_hi,
        "Near=({n_lo},{n_hi}) Far=({f_lo},{f_hi})"
    );

    // 15-frame face hold: holds for 15 missed frames, expires on the 16th; ignores non-human DNN.
    let mut fc = StockCameraAf::with_config(
        gr4,
        StockAfConfig {
            mode: StockFocusMode::AfC,
            ricoh_face_mode: RicohFaceMode::On,
            ..StockAfConfig::default()
        },
    );
    let face = StockDetection::human(
        1,
        StockSubjectPart::Face,
        StockRoi::from_center_size(0.35, 0.40, 0.12, 0.16),
        0.9,
    );
    let mut o = StockFrameObs::basic(0.0, 16.67, 0, MotorDir::Near, flat_cdaf(0.4, 1.0), &[], 2.8);
    o.detections = core::slice::from_ref(&face);
    let out = fc.step_frame(&o);
    assert_eq!(out.selected_part, Some(StockSubjectPart::Face));
    assert!(fc.as_ricoh().unwrap().face_locked());
    for miss in 1..=15u32 {
        let mut om = StockFrameObs::basic(
            f64::from(miss) * 16.67,
            16.67,
            0,
            MotorDir::Near,
            flat_cdaf(0.4, 1.0),
            &[],
            2.8,
        );
        om.detections = &[];
        let _ = fc.step_frame(&om);
        assert!(
            fc.as_ricoh().unwrap().face_locked(),
            "face must remain held on miss {miss}"
        );
    }
    let om16 = StockFrameObs::basic(
        16.0 * 16.67,
        16.67,
        0,
        MotorDir::Near,
        flat_cdaf(0.4, 1.0),
        &[],
        2.8,
    );
    let _ = fc.step_frame(&om16);
    assert!(
        !fc.as_ricoh().unwrap().face_locked(),
        "face must expire after 15 missed frames"
    );
}

#[test]
fn ricoh_frozen_8x8_ssd_tracker_init_shift_frozen_template_and_6th_miss_drop() {
    let (w, h) = (32usize, 24usize);
    let make_grid = |ox: usize, oy: usize, val: u8| -> Vec<u8> {
        let mut g = vec![20u8; w * h];
        for dy in 0..8 {
            for dx in 0..8 {
                g[(oy + dy) * w + (ox + dx)] = val;
            }
        }
        g
    };
    let seed_roi = StockRoi::from_center_size(0.5, 0.5, 8.0 / 32.0, 8.0 / 24.0);
    let mut tr = RicohSsdTracker::new();
    let g0 = make_grid(12, 8, 200);
    // 5-frame initialization.
    for i in 1..=5 {
        let _ = tr.update(
            StockLumaGrid {
                cells: &g0,
                width: w as u16,
                height: h as u16,
            },
            seed_roi,
            StockAspectRatio::ThreeTwo,
        );
        if i < 5 {
            assert!(
                !tr.is_initialized(),
                "should not init before frame 5 (got {i})"
            );
        }
    }
    assert!(tr.is_initialized());
    let frozen = *tr.template();

    // Small shift (+2, -1) within +-4 tracks cleanly and keeps template strictly frozen.
    let g_shift = make_grid(14, 7, 190);
    let _ = tr.update(
        StockLumaGrid {
            cells: &g_shift,
            width: w as u16,
            height: h as u16,
        },
        seed_roi,
        StockAspectRatio::ThreeTwo,
    );
    assert!(!tr.is_lost());
    assert!(tr.last_min_ssd() < RICOH_SSD_MAX_MATCH);
    assert_eq!(tr.top_left(), (14, 7));
    assert_eq!(*tr.template(), frozen, "template must never update");

    // Appearance change: 64 * (200 - 140)^2 = 230,400 >= 150,000 -> drops on 6th consecutive miss.
    let g_bad = vec![140u8; w * h];
    for miss in 1..=5 {
        let _ = tr.update(
            StockLumaGrid {
                cells: &g_bad,
                width: w as u16,
                height: h as u16,
            },
            seed_roi,
            StockAspectRatio::ThreeTwo,
        );
        assert!(!tr.is_lost(), "must not drop on miss {miss}");
        assert_eq!(tr.miss_count(), miss);
    }
    let _ = tr.update(
        StockLumaGrid {
            cells: &g_bad,
            width: w as u16,
            height: h as u16,
        },
        seed_roi,
        StockAspectRatio::ThreeTwo,
    );
    assert!(tr.is_lost(), "must drop on 6th consecutive miss");
    assert_eq!(tr.miss_count(), 5, "miss counter clamps at 5");
    assert_eq!(tr.top_left(), (14, 7), "zero velocity coast on miss");

    // Reappearing outside the +-4 search window stays lost permanently (no global re-ID).
    let g_far = make_grid(20, 12, 200);
    let _ = tr.update(
        StockLumaGrid {
            cells: &g_far,
            width: w as u16,
            height: h as u16,
        },
        seed_roi,
        StockAspectRatio::ThreeTwo,
    );
    assert!(tr.is_lost());
    assert_eq!(tr.miss_count(), 5);

    // Exact <= 150,000 boundary: 60 cells off by 50 -> 60 * 2500 = 150,000 matches; +1 misses.
    let mut g_eq = make_grid(14, 7, 200);
    for i in 0..60usize {
        let (dy, dx) = (i / 8, i % 8);
        g_eq[(7 + dy) * w + (14 + dx)] = 150;
    }
    let mut g_over = g_eq.clone();
    g_over[(7 + 7) * w + (14 + 4)] = 199; // +1^2 = 150,001
    let _ = tr.update(
        StockLumaGrid {
            cells: &g_over,
            width: w as u16,
            height: h as u16,
        },
        seed_roi,
        StockAspectRatio::ThreeTwo,
    );
    assert!(tr.is_lost());
    assert_eq!(tr.last_min_ssd(), 150_001);
    let _ = tr.update(
        StockLumaGrid {
            cells: &g_eq,
            width: w as u16,
            height: h as u16,
        },
        seed_roi,
        StockAspectRatio::ThreeTwo,
    );
    assert!(!tr.is_lost());
    assert_eq!(tr.last_min_ssd(), 150_000);
    assert_eq!(tr.miss_count(), 0);

    // box_average_luma helper.
    let src = [10u8, 20, 30, 40];
    let mut dst = [0u8; 1];
    assert_eq!(box_average_luma(&src, 2, 2, 2, 2, &mut dst), Some((1, 1)));
    assert_eq!(dst[0], 25);
}

#[test]
fn panasonic_notch_wobble_noise_equiangular_and_gm1_vs_gm5_afc() {
    // 1. Resonance notch [6720, 11520] is never emitted by table, zvel mapper, or clamp.
    for &v in &PANASONIC_PPS_TABLE {
        assert!(!(PANASONIC_NOTCH_LO_PPS..=PANASONIC_NOTCH_HI_PPS).contains(&v));
    }
    for zv in 0..=60 {
        for tbl in [&PANASONIC_ZVEL_Z0, &PANASONIC_ZVEL_Z31] {
            let pps = panasonic_zvel_to_pps(zv, tbl);
            assert!(!(PANASONIC_NOTCH_LO_PPS..=PANASONIC_NOTCH_HI_PPS).contains(&pps));
        }
    }
    for raw in (5_000..=13_000).step_by(80) {
        let pps = panasonic_clamp_pps_outside_notch(raw, 28_800);
        assert!(!(PANASONIC_NOTCH_LO_PPS..=PANASONIC_NOTCH_HI_PPS).contains(&pps));
    }
    assert_eq!(panasonic_control_hz(240), 480);
    assert_eq!(panasonic_control_hz(60), 480);
    assert_eq!(panasonic_control_hz(50), 200);
    // Integer-exact floor-then-ceil: 240 Hz dv = ceil(floor(5500/240)/2) = 11; 60 Hz dv = 12.
    let ramp240 = panasonic_ramp_steps(240, 28_800, false);
    assert_eq!(
        (ramp240[0], ramp240[1], ramp240[2], ramp240[3]),
        (27, 38, 49, 60)
    );
    let ramp60 = panasonic_ramp_steps(60, 28_800, false);
    assert_eq!(
        (ramp60[0], ramp60[1], ramp60[2], ramp60[3]),
        (27, 39, 51, 60)
    );

    // 2. Wobble cap: identically 0 at 100..240 Hz, active at <= 60 Hz.
    for zoom in [PanasonicZoom::WideZ0, PanasonicZoom::TeleZ31] {
        let dof = panasonic_dof_eff(zoom, 0.0);
        for hz in [100u16, 120, 180, 200, 240] {
            let w = panasonic_wobble_amplitude(zoom, dof, zoom.fno_open_x100(), hz, 10, 0, true);
            assert_eq!(w.full_amp_steps, 0, "{zoom:?} @ {hz} Hz");
            assert_eq!(w.half_amp_steps, 0, "{zoom:?} @ {hz} Hz");
        }
        for hz in [15u16, 30, 60] {
            let w = panasonic_wobble_amplitude(zoom, dof, zoom.fno_open_x100(), hz, 10, 0, true);
            assert!(w.half_amp_steps > 0, "{zoom:?} @ {hz} Hz");
        }
        let w_lo = panasonic_wobble_amplitude(zoom, dof, zoom.fno_open_x100(), 60, 10, 0, true);
        let w_hi = panasonic_wobble_amplitude(zoom, dof, zoom.fno_open_x100(), 60, 30, 0, true);
        assert!(w_hi.full_amp_steps > w_lo.full_amp_steps);
        let w_tap = panasonic_wobble_amplitude(zoom, dof, zoom.fno_open_x100(), 60, 10, 4, true);
        assert!(w_tap.full_amp_steps < w_lo.full_amp_steps);
    }

    // 3. 2x band-0/1 noise penalty at >= 240 Hz (band 2 unchanged) across all 3 tables.
    for kind in [
        VenusNoiseTableKind::Normal,
        VenusNoiseTableKind::Intermediate,
        VenusNoiseTableKind::Unbinned,
    ] {
        let n60 = panasonic_noise_floor(kind, 0, 250.0, 60);
        let n240 = panasonic_noise_floor(kind, 0, 250.0, 240);
        assert!((n240[0] - 2.0 * n60[0]).abs() < 1e-9);
        assert!((n240[1] - 2.0 * n60[1]).abs() < 1e-9);
        assert!((n240[2] - n60[2]).abs() < 1e-9);
    }

    // 4. 3-pt equiangular peak recovers symmetric & asymmetric sub-step triangle peaks.
    let sym =
        panasonic_equiangular_peak_f64((100.0, 50.0), (110.0, 100.0), (120.0, 50.0), (255, 255));
    assert!((sym - 110.0).abs() < 1e-9);
    // Isosceles triangle y = 100 - 5 * |x - 112.4| sampled non-uniformly at 100, 110, 125.
    let tri = |x: f64| 100.0 - 5.0 * (x - 112.4).abs();
    let asym = panasonic_equiangular_peak_f64(
        (100.0, tri(100.0)),
        (110.0, tri(110.0)),
        (125.0, tri(125.0)),
        (255, 255),
    );
    assert!((asym - 112.4).abs() < 1e-9, "got {asym}");
    assert_eq!(
        panasonic_equiangular_peak_i64((100, 50), (110, 100), (120, 50), (255, 255)),
        110
    );
    assert!((panasonic_mid_exposure_pos(10.0, 20.0, 30.0, 2.0, 4.0) - 15.0).abs() < 1e-9);
    assert_eq!(PANASONIC_AREA_23_ORIGINS.len(), 23);
    assert_eq!(PANASONIC_AREA_23_WEIGHTS[0], 256);
    assert_eq!(PanasonicOneAreaSize::Xl.cells(), 8);

    // 5. GM1 vs GM5 AFC predictor: n>=3 vs n>=4/6, 44 DOF/s clamp, 143 DOF/s outlier drop, stride.
    let cfg = StockAfConfig::default();
    let mut gm1 =
        PanasonicVenusStockAf::standalone(PanasonicBody::Gm1, PanasonicZoom::WideZ0, &cfg);
    let mut gm5 =
        PanasonicVenusStockAf::standalone(PanasonicBody::Gm5, PanasonicZoom::WideZ0, &cfg);
    // dof = 30 steps -> 44 DOF/s = 1320 sps, 143 DOF/s = 4290 sps.
    // Feed 80 DOF/s = 2400 sps (240 steps per 100 ms).
    for k in 0..4 {
        let (v1, _, c1) = gm1.push_afc_sample(k * 240, i64::from(k) * 100, true, false);
        let (v5, _, c5) = gm5.push_afc_sample(k * 240, i64::from(k) * 100, true, false);
        if k == 2 {
            assert_eq!(v1, 2_400, "GM1 predicts at n=3");
            assert_eq!(v5, 0, "GM5 waits for n>=4 in fast mode");
        }
        if k == 3 {
            assert_eq!(v1, 2_400, "GM1 unclamped");
            assert_eq!(v5, 1_320, "GM5 clamps to 44 DOF/s = 1320 sps");
            assert_eq!(c1, 24);
            assert_eq!(c5, 48, "GM5 widens stride to 48 um at >= 12 DOF/s");
        }
    }
    // Extreme spike (> 143 DOF/s = 4290 sps): +2000 steps in 100 ms -> lag-2 = 2240/0.2 = 11,200 sps.
    let (v1_sp, _, _) = gm1.push_afc_sample(2_720, 400, true, false);
    let (v5_sp, _, _) = gm5.push_afc_sample(2_720, 400, true, false);
    assert!(v1_sp > 4_000, "GM1 follows spike unclamped (got {v1_sp})");
    assert_eq!(v5_sp, 1_320, "GM5 drops >143 DOF/s outlier (got {v5_sp})");

    // 6. GM5 selects Eye ROI over Face ROI; GM1 uses Face ROI only.
    let dets = [
        StockDetection::human(
            7,
            StockSubjectPart::Face,
            StockRoi::from_center_size(0.5, 0.5, 0.25, 0.30),
            0.92,
        ),
        StockDetection::human(
            7,
            StockSubjectPart::EyeLeft,
            StockRoi::from_center_size(0.46, 0.44, 0.04, 0.03),
            0.88,
        ),
    ];
    let mut c1 = StockCameraAf::for_profile(&PANASONIC_GM1_12_32);
    let mut c5 = StockCameraAf::for_profile(&PANASONIC_GM5_12_32);
    let mut obs = StockFrameObs::basic(0.0, 4.17, 0, MotorDir::Near, flat_cdaf(0.4, 1.0), &[], 3.5);
    obs.detections = &dets;
    assert_eq!(
        c1.step_frame(&obs).selected_part,
        Some(StockSubjectPart::Face)
    );
    assert_eq!(
        c5.step_frame(&obs).selected_part,
        Some(StockSubjectPart::EyeLeft)
    );

    // 7. Closed-loop GM1 AFS locks (ignoring any injected PDAF), and -4 EV raises integ_frames.
    let prof = verified::verified_profile_by_id("panasonic_gm1_12_32").unwrap();
    let mut afs = StockCameraAf::for_profile(prof);
    let mut plant = SimplePlant::new(0, 6);
    let target_p = 360;
    let ups = prof.lens.image_plane_um_per_step;
    let mut done = None;
    for f in 0..120u32 {
        let z = f64::from(plant.opt) * ups;
        let bogus_pd = [pdaf_zone(0, -9_000.0, 1.0, 50.0, 1.0)];
        let cdaf = gauss_cdaf(z, f64::from(target_p) * ups, 120.0, 80.0, 1.0);
        let o = StockFrameObs::basic(
            f64::from(f) * 4.17,
            4.17,
            plant.cmd,
            plant.dir,
            cdaf,
            &bogus_pd,
            3.54,
        );
        let out = afs.step_frame(&o);
        assert!(!out.pdaf_active);
        assert_output_safe(
            &out,
            prof.lens.actuator.pos_min_steps,
            prof.lens.actuator.pos_max_steps,
            prof.lens.actuator.max_velocity_sps,
            true,
            "gm1_afs",
        );
        if let Some(st) = plant.apply(out.command) {
            done = Some(st);
            break;
        }
    }
    assert_eq!(done, Some(AfStatus::Locked));
    assert!(
        (plant.opt - target_p).abs() <= 25,
        "opt={} vs {target_p}",
        plant.opt
    );

    let mut ll = StockCameraAf::for_profile(prof);
    let mut o_ll = StockFrameObs::basic(
        0.0,
        16.67,
        0,
        MotorDir::Near,
        flat_cdaf(0.1, 1.0),
        &[],
        3.54,
    );
    o_ll.ev = -4.0;
    let out_ll = ll.step_frame(&o_ll);
    assert!(out_ll.low_light_flag);
    assert_eq!(ll.as_panasonic().unwrap().integ_frames(), 8);

    // 8. Scan plan & monochrome tracking revert to 1-Area.
    let plan = panasonic_scan_speed(PanasonicZoom::WideZ0, 48, 240, 1);
    assert!(!(PANASONIC_NOTCH_LO_PPS..=PANASONIC_NOTCH_HI_PPS).contains(&plan.pps_actual));
    let mut mono = StockCameraAf::with_config(
        prof,
        StockAfConfig {
            area: StockAreaMode::Tracking,
            panasonic_monochrome: true,
            ..StockAfConfig::default()
        },
    );
    let _ = mono.step_frame(&o_ll);
    assert!(mono.as_panasonic().unwrap().degraded_to_one_area());
}

#[test]
fn fuji_trapezoid_speed_ordering_sets_1_to_5_subject_hysteresis_and_fstop_cutoff() {
    // 1. P = 0, 1, 3, 10, 100, full: finite, positive for P >= 1, strictly monotone, no div-by-0.
    for model in [
        FujiModel::X100Vi,
        FujiModel::Xt30IiiXf23,
        FujiModel::Xt30IiiXc15_45,
    ] {
        let spec = model.drive_spec(false);
        let t0 = fuji_trapezoid_move(0, &spec, true, true);
        assert_eq!(t0.total_ms, 0.0);
        let mut prev = 0.0;
        for p in [1u32, 2, 3, 4, 10, 50, 200, 1_000, 2_868] {
            let t = fuji_trapezoid_move(p, &spec, true, true);
            assert!(
                t.total_ms.is_finite() && t.motion_ms.is_finite() && t.motion_ms > 0.0,
                "{model:?} P={p}: {t:?}"
            );
            assert!(
                t.total_ms > prev,
                "{model:?} P={p}: {} not > {prev}",
                t.total_ms
            );
            prev = t.total_ms;
        }
    }
    // X100VI P=1 uses 1/v_min_ramp = 1.0 ms floor; P=3 updates v1_slot in place (~1154.7 pps).
    let x_spec = FujiModel::X100Vi.drive_spec(false);
    let t1 = fuji_trapezoid_move(1, &x_spec, true, true);
    assert!((t1.motion_ms - 1.0).abs() < 1e-9);
    assert_eq!(fuji_move_overhead_us(&x_spec, true, true), 15_545);
    let t3 = fuji_trapezoid_move(3, &x_spec, true, true);
    assert!(
        (t3.peak_vel_pps - 1_154.7).abs() < 1.0,
        "got {}",
        t3.peak_vel_pps
    );

    // 2. Same-defocus (2,000 um) settle time: XF23 < X100VI and XC15-45 < X100VI.
    let defocus_um = 2_000.0;
    let time_for = |m: FujiModel, ups: f64| {
        let p = (defocus_um / ups).round() as u32;
        fuji_trapezoid_move(p, &m.drive_spec(false), true, true).total_ms
    };
    let t_x100 = time_for(FujiModel::X100Vi, 2.01);
    let t_xf23 = time_for(FujiModel::Xt30IiiXf23, 3.10);
    let t_xc = time_for(FujiModel::Xt30IiiXc15_45, 2.538);
    assert!(t_xf23 < t_x100, "xf23={t_xf23} vs x100={t_x100}");
    assert!(t_xc < t_x100, "xc={t_xc} vs x100={t_x100}");

    // 3. All 15/15 AF-C Custom Set 1-5 parameters & default Set 1.
    assert_eq!(
        StockAfConfig::default().fuji_custom_set,
        FujiAfcCustomSet::Set1
    );
    let expected = [
        (2, 0, FujiZoneSwitch::Auto),
        (3, 0, FujiZoneSwitch::Center),
        (2, 2, FujiZoneSwitch::Auto),
        (0, 1, FujiZoneSwitch::Front),
        (3, 2, FujiZoneSwitch::Auto),
    ];
    for (i, &(ts, sts, zas)) in expected.iter().enumerate() {
        let p = FUJI_AFC_PRESETS[i];
        assert_eq!(
            (
                p.tracking_sensitivity,
                p.speed_tracking_sensitivity,
                p.zone_area_switching
            ),
            (ts, sts, zas)
        );
    }
    let s1 = fuji_afc_preset_params(FujiAfcCustomSet::Set1);
    let s2 = fuji_afc_preset_params(FujiAfcCustomSet::Set2);
    let s3 = fuji_afc_preset_params(FujiAfcCustomSet::Set3);
    assert!(s2.hold_ms > s1.hold_ms && s2.hold_ms > s3.hold_ms);
    assert!(s3.gamma > s1.gamma && s3.alpha > s1.alpha);

    // Set 2 holds longer across a 450 ms brief occluder (> 12 DoF jump) than Set 1 and Set 3.
    let switch_ms = |set: FujiAfcCustomSet| -> f64 {
        let prof = verified::verified_profile_by_id("fuji_xt30iii").unwrap();
        let mut c = StockCameraAf::with_config(
            prof,
            StockAfConfig {
                mode: StockFocusMode::AfC,
                fuji_custom_set: set,
                ..StockAfConfig::default()
            },
        );
        let pd0 = [pdaf_zone(0, 0.0, 0.9, 20.0, 1.0)];
        let _ = c.step_frame(&StockFrameObs::basic(
            0.0,
            20.0,
            100,
            MotorDir::Near,
            flat_cdaf(0.4, 1.0),
            &pd0,
            2.0,
        ));
        let pd_occ = [pdaf_zone(0, 1_500.0, 0.9, 20.0, 1.0)];
        for k in 1..=60 {
            let t = f64::from(k) * 20.0;
            let out = c.step_frame(&StockFrameObs::basic(
                t,
                20.0,
                100,
                MotorDir::Near,
                flat_cdaf(0.4, 1.0),
                &pd_occ,
                2.0,
            ));
            if !out.waiting_target_switch && matches!(out.command, AfCommand::MoveTo { .. }) {
                return t;
            }
        }
        f64::INFINITY
    };
    let sw1 = switch_ms(FujiAfcCustomSet::Set1);
    let sw2 = switch_ms(FujiAfcCustomSet::Set2);
    let sw3 = switch_ms(FujiAfcCustomSet::Set3);
    let sw4 = switch_ms(FujiAfcCustomSet::Set4);
    assert!(
        sw4 < sw1 && sw2 > sw1 && sw2 > sw3,
        "sw=({sw1},{sw2},{sw3},{sw4})"
    );

    // 4. 5-stage subject hysteresis: deadzone suppresses jitter, WaitingSwitch holds before swap,
    //    and FaceEye vs Subject are mutually exclusive.
    assert_eq!(FUJI_PART_PRIORITY.len(), 3);
    assert_eq!(FUJI_PART_PRIORITY[0].len(), 8);
    let prof = verified::verified_profile_by_id("fuji_x100vi").unwrap();
    let mut sc = StockCameraAf::with_config(
        prof,
        StockAfConfig {
            mode: StockFocusMode::AfC,
            fuji_custom_set: FujiAfcCustomSet::Set2, // 650 ms hold
            fuji_detect_mode: FujiDetectMode::FaceEye(FujiEyeSelect::Auto),
            ..StockAfConfig::default()
        },
    );
    let d1 = StockDetection::human(
        1,
        StockSubjectPart::Face,
        StockRoi::from_center_size(0.40, 0.50, 0.20, 0.20),
        0.70,
    );
    let mut o = StockFrameObs::basic(0.0, 40.0, 0, MotorDir::Near, flat_cdaf(0.4, 1.0), &[], 2.0);
    o.detections = core::slice::from_ref(&d1);
    let r0 = sc.step_frame(&o).active_roi;
    assert_eq!(
        sc.as_fuji().unwrap().subject_stage(),
        FujiSubjectStage::Tracking
    );
    // Sub-deadzone jitter (+0.005 < 0.06 * 0.20 = 0.012) is suppressed.
    let d1_jit = StockDetection::human(
        1,
        StockSubjectPart::Face,
        StockRoi::from_center_size(0.405, 0.505, 0.20, 0.20),
        0.70,
    );
    o.timestamp_ms = 40.0;
    o.detections = core::slice::from_ref(&d1_jit);
    let r1 = sc.step_frame(&o).active_roi;
    assert_eq!(r0, r1, "sub-deadzone jitter must be suppressed");
    // Challenger enters WaitingSwitch and keeps active_id=1 until hold_ms expires.
    let d2 = StockDetection::human(
        2,
        StockSubjectPart::Face,
        StockRoi::from_center_size(0.75, 0.50, 0.20, 0.20),
        0.90,
    );
    let pair = [d1, d2];
    o.timestamp_ms = 80.0;
    o.detections = &pair;
    let out_w = sc.step_frame(&o);
    assert_eq!(
        sc.as_fuji().unwrap().subject_stage(),
        FujiSubjectStage::WaitingSwitch
    );
    assert_eq!(sc.as_fuji().unwrap().active_subject_id(), 1);
    assert!(out_w.waiting_target_switch);
    for k in 3..=25 {
        o.timestamp_ms = f64::from(k) * 40.0;
        let _ = sc.step_frame(&o);
    }
    assert_eq!(sc.as_fuji().unwrap().active_subject_id(), 2);

    // Subject(Bird) ignores human detections.
    let mut bird_c = StockCameraAf::with_config(
        prof,
        StockAfConfig {
            fuji_detect_mode: FujiDetectMode::Subject(FujiSubjectClass::Bird),
            fuji_release_priority: FujiReleasePriority::Release,
            ..StockAfConfig::default()
        },
    );
    o.timestamp_ms = 0.0;
    o.detections = core::slice::from_ref(&d1);
    let out_b = bird_c.step_frame(&o);
    assert_eq!(out_b.selected_part, None);
    assert!(out_b.release_allowed);

    // 5. 11-stop PDAF F-number table disables PDAF cleanly past f/32 into hybrid CAF.
    assert_eq!(FUJI_PDAF_F_STOPS.len(), 11);
    assert!(fuji_pdaf_f_stop_gain(32.0) > 0.0);
    assert_eq!(fuji_pdaf_f_stop_gain(36.0), 0.0);
    assert!((fuji_pdaf_min_ev(2.0, false) - (-5.0)).abs() < 1e-9);
    assert!((fuji_pdaf_min_ev(2.0, true) - (-1.0)).abs() < 1e-9);
    assert!((fuji_cdaf_min_ev(2.0, false) - (-2.0)).abs() < 1e-9);
    let mut fc = StockCameraAf::for_profile(prof);
    let pd = [pdaf_zone(0, 400.0, 0.99, 30.0, 1.0)];
    let out_cut = fc.step_frame(&StockFrameObs::basic(
        0.0,
        16.67,
        0,
        MotorDir::Near,
        flat_cdaf(0.4, 1.0),
        &pd,
        45.0,
    ));
    assert!(!out_cut.pdaf_active);
    assert_eq!(fc.as_fuji().unwrap().caf_state(), FujiCafState::PeakSearch);
}

#[test]
fn reference_dual_pixel_corner_and_compact_cdaf_14st_backlash_clearance() {
    // Dual-Pixel converges in 1-2 phase steps at extreme corner (0.94, 0.94) where GR3 falls back.
    let mut dp = StockCameraAf::for_profile(&REF_FF_DUALPIXEL);
    let ups = REF_FF_DUALPIXEL.lens.image_plane_um_per_step;
    let inf = REF_FF_DUALPIXEL.lens.actuator.infinity_pos_steps;
    let target_p = inf + 180;
    let mut plant = SimplePlant::new(inf + 20, 0);
    let mut done = None;
    for f in 0..8u32 {
        let dz = f64::from(target_p - plant.cmd) * ups;
        let pd = [pdaf_zone(0, dz, 0.95, 25.0, 1.0)];
        let mut o = StockFrameObs::basic(
            f64::from(f) * 8.33,
            8.33,
            plant.cmd,
            plant.dir,
            gauss_cdaf(
                f64::from(plant.cmd - inf) * ups,
                180.0 * ups,
                60.0,
                80.0,
                1.0,
            ),
            &pd,
            1.4,
        );
        o.roi_norm = [0.94, 0.94];
        let out = dp.step_frame(&o);
        assert!(out.pdaf_active);
        if let Some(st) = plant.apply(out.command) {
            done = Some(st);
            break;
        }
    }
    assert_eq!(done, Some(AfStatus::Locked));
    assert!(
        dp.as_ref_dual_pixel().unwrap().phase_steps() <= 2,
        "expected <= 2 phase steps, got {}",
        dp.as_ref_dual_pixel().unwrap().phase_steps()
    );

    // Same extreme corner on GR III bypasses PDAF (outside 26.35% window).
    let mut gr3 = StockCameraAf::for_profile(&RICOH_GR3);
    let pd = [pdaf_zone(0, 500.0, 0.95, 25.0, 1.0)];
    let mut o_corner =
        StockFrameObs::basic(0.0, 5.0, 0, MotorDir::Near, flat_cdaf(0.4, 1.0), &pd, 2.8);
    o_corner.roi_norm = [0.94, 0.94];
    let out_g = gr3.step_frame(&o_corner);
    assert!(!out_g.pdaf_active && !gr3.as_ricoh().unwrap().used_pdaf_preslew());

    // Compact CDAF: +-2 st probe and +-1.5 st AF-C micro-wobble clear 14-step reversal backlash.
    let mut cc = StockCameraAf::with_config(
        &REF_COMPACT_CDAF,
        StockAfConfig {
            mode: StockFocusMode::AfC,
            ..StockAfConfig::default()
        },
    );
    let c_ups = REF_COMPACT_CDAF.lens.image_plane_um_per_step;
    let c_inf = REF_COMPACT_CDAF.lens.actuator.infinity_pos_steps;
    let mut cplant = SimplePlant::new(c_inf + 120, 14);
    let mut saw_14_comp = false;
    let mut saw_locked = false;
    let mut saw_wobble_14 = false;
    for f in 0..200u32 {
        let z_true = if f < 80 { 140.0 * c_ups } else { 155.0 * c_ups };
        let z = f64::from(cplant.opt - c_inf) * c_ups;
        let cdaf = gauss_cdaf(z, z_true, 90.0, 80.0, 1.0);
        let o = StockFrameObs::basic(
            f64::from(f) * 16.67,
            16.67,
            cplant.cmd,
            cplant.dir,
            cdaf,
            &[],
            2.0,
        );
        let out = cc.step_frame(&o);
        let comp = cc.as_ref_compact_cdaf().unwrap().last_backlash_comp_steps();
        if comp.abs() == 14 {
            saw_14_comp = true;
            if out.wobble_half_amp_steps > 0 {
                saw_wobble_14 = true;
            }
        }
        if out.status == Some(AfStatus::Locked) {
            saw_locked = true;
        }
        let _ = cplant.apply(out.command);
    }
    assert!(
        saw_14_comp,
        "Compact CDAF must clear 14-step backlash on reversal"
    );
    assert!(saw_locked, "Compact CDAF must lock on Gaussian peak");
    assert!(
        saw_wobble_14,
        "Compact CDAF AF-C micro-wobble must clear 14-step backlash"
    );
}

#[test]
fn all_12_profiles_safety_cold_derate_nan_immunity_and_bit_exact_determinism() {
    fn run_trace(
        prof: &'static CameraProfile,
        cold: bool,
        zero_based: bool,
    ) -> Vec<StockStepOutput> {
        let act = &prof.lens.actuator;
        let cfg = StockAfConfig {
            mode: StockFocusMode::AfC,
            ambient_temp_c: if cold { Some(-10.0) } else { Some(25.0) },
            pulse_bounds_override: zero_based.then_some((0, act.pos_max_steps)),
            infinity_pulse_override: zero_based.then_some(0),
            ..StockAfConfig::default()
        };
        let (pmin, pmax) = if zero_based {
            (0.max(act.pos_min_steps), act.pos_max_steps)
        } else {
            (act.pos_min_steps, act.pos_max_steps)
        };
        let max_pps = if cold {
            act.cold_max_velocity_sps
        } else {
            act.max_velocity_sps
        };
        let is_pana = prof.id.as_str().starts_with("panasonic_");
        let mut ctrl = StockCameraAf::with_config(prof, cfg);
        let mut plant = SimplePlant::new(pmin.max(0).min(pmax), act.backlash_steps.round() as i32);
        let mut trace = Vec::with_capacity(60);
        for f in 0..60u32 {
            let (cdaf, pd, ev, ap) = if f % 17 == 5 {
                // Inject adversarial NaN / Inf inputs.
                (
                    CdafSample {
                        fv_hi: f64::NAN,
                        fv_lo: f64::INFINITY,
                        luma: f64::NAN,
                        noise_floor_est: -1.0,
                        detail: None,
                    },
                    [pdaf_zone(0, f64::NAN, f64::INFINITY, f64::NAN, f64::NAN)],
                    f64::NAN,
                    f64::NAN,
                )
            } else {
                let z = f64::from(plant.opt - pmin) * prof.lens.image_plane_um_per_step;
                let z_t = 400.0 + f64::from(f) * 8.0;
                (
                    gauss_cdaf(z, z_t, 100.0, 60.0, 1.0),
                    [pdaf_zone(0, z_t - z, 0.85, 18.0, 1.0)],
                    6.0,
                    prof.lens.min_f_number,
                )
            };
            let mut o = StockFrameObs::basic(
                f64::from(f) * 16.67,
                16.67,
                plant.cmd,
                plant.dir,
                cdaf,
                &pd,
                ap,
            );
            o.ev = ev;
            let out = ctrl.step_frame(&o);
            assert_output_safe(&out, pmin, pmax, max_pps, is_pana, prof.id.as_str());
            let _ = plant.apply(out.command);
            trace.push(out);
        }
        trace
    }

    for table in [&ALL_CAMERA_PROFILES, &verified::VERIFIED_CAMERA_PROFILES] {
        for &prof in table {
            for cold in [false, true] {
                for zero_based in [false, true] {
                    let a = run_trace(prof, cold, zero_based);
                    let b = run_trace(prof, cold, zero_based);
                    assert_eq!(a, b, "{}: non-deterministic trace", prof.id);
                    for (x, y) in a.iter().zip(&b) {
                        assert_eq!(
                            x.requested_readout_hz.to_bits(),
                            y.requested_readout_hz.to_bits()
                        );
                        assert_eq!(x.estimated_move_ms.to_bits(), y.estimated_move_ms.to_bits());
                        assert_eq!(x.axial_shift_um.to_bits(), y.axial_shift_um.to_bits());
                        assert_eq!(x.active_roi.x0.to_bits(), y.active_roi.x0.to_bits());
                        assert_eq!(x.active_roi.y0.to_bits(), y.active_roi.y0.to_bits());
                        assert_eq!(x.active_roi.x1.to_bits(), y.active_roi.x1.to_bits());
                        assert_eq!(x.active_roi.y1.to_bits(), y.active_roi.y1.to_bits());
                    }
                }
            }
        }
    }
}

#[test]
fn cross_model_boundaries_aff_hysteresis_240hz_afc_fuji_slots_and_adapter() {
    // 1. GR4 (62.53%) uses PDAF at (0.15, 0.50); GR3 (26.35%) falls back to CDAF.
    let pd = [pdaf_zone(0, 300.0, 0.95, 25.0, 1.0)];
    let mut o_mid =
        StockFrameObs::basic(0.0, 5.0, 0, MotorDir::Near, flat_cdaf(0.4, 1.0), &pd, 2.8);
    o_mid.roi_norm = [0.15, 0.50];
    let mut g3 = StockCameraAf::for_profile(&verified::RICOH_GR3);
    let mut g4 = StockCameraAf::for_profile(&verified::RICOH_GR4);
    assert!(!g3.step_frame(&o_mid).pdaf_active);
    assert!(g4.step_frame(&o_mid).pdaf_active);

    // 2. Ricoh ignores non-human subject detections (no subject DNN) and uses 5-pls Far overshoot.
    let bird = StockDetection {
        candidate_id: 9,
        is_human: false,
        subject_class: Some(FujiSubjectClass::Bird),
        part: StockSubjectPart::EyeLeft,
        roi: StockRoi::from_center_size(0.5, 0.5, 0.1, 0.1),
        score: 0.99,
        measured_defocus_um: None,
        color_similarity: 1.0,
        extent_units: [0, 0],
    };
    let mut g4_bird = StockCameraAf::for_profile(&verified::RICOH_GR4);
    let mut ob = StockFrameObs::basic(0.0, 5.0, 100, MotorDir::Near, flat_cdaf(0.4, 1.0), &[], 2.8);
    ob.detections = core::slice::from_ref(&bird);
    assert_eq!(g4_bird.step_frame(&ob).selected_part, None);

    let mut g4_snap = StockCameraAf::with_config(
        &verified::RICOH_GR4,
        StockAfConfig {
            mode: StockFocusMode::FullPressSnap,
            snap_distance: StockSnapDistance::M2_5,
            ..StockAfConfig::default()
        },
    );
    let out_s = g4_snap.step_frame(&StockFrameObs::basic(
        0.0,
        16.67,
        150,
        MotorDir::Near,
        flat_cdaf(0.4, 1.0),
        &[],
        2.8,
    ));
    match out_s.command {
        AfCommand::MoveAndFinish {
            via_pulse: Some(via),
            target_pulse,
            status: AfStatus::Locked,
            ..
        } => assert_eq!(via, target_pulse - 5, "Far move must overshoot by 5 pls"),
        other => panic!("expected 5-pls Far overshoot MoveAndFinish, got {other:?}"),
    }

    // 3. Ricoh SSD tie-break deterministically picks (-4, -4) on uniform frame.
    let mut tr = RicohSsdTracker::new();
    let flat_g = vec![128u8; 32 * 24];
    let grid = StockLumaGrid {
        cells: &flat_g,
        width: 32,
        height: 24,
    };
    let seed = StockRoi::from_center_size(0.5, 0.5, 0.25, 0.33);
    for _ in 0..5 {
        let _ = tr.update(grid, seed, StockAspectRatio::ThreeTwo);
    }
    assert_eq!(tr.top_left(), (12, 8));
    let _ = tr.update(grid, seed, StockAspectRatio::ThreeTwo);
    assert_eq!(tr.top_left(), (8, 4));

    // 4. Panasonic GM1 10 ms tick quantization, GM5 normal n>=6, and GM5 1,000 ms age filter.
    assert_eq!(PanasonicBody::Gm1.quantize_ms(127), 120);
    assert_eq!(PanasonicBody::Gm5.quantize_ms(127), 127);
    let mut gm5_norm = PanasonicVenusStockAf::standalone(
        PanasonicBody::Gm5,
        PanasonicZoom::WideZ0,
        &StockAfConfig::default(),
    );
    for k in 0..6 {
        let (v, _, _) = gm5_norm.push_afc_sample(k * 60, i64::from(k) * 100, false, false);
        if k < 5 {
            assert_eq!(v, 0, "GM5 normal mode waits for n>=6 (k={k})");
        } else {
            assert_eq!(v, 600);
        }
    }
    let (v_stale, d_stale, _) = gm5_norm.evaluate_afc_predictor(2_000, false, false);
    assert_eq!(
        (v_stale, d_stale),
        (0, 0),
        "samples > 1000 ms old must drop"
    );

    // 5. Panasonic AFF holds when stationary and re-triggers on contrast drop;
    //    AFC with panasonic_wobble_hz = 240 emits strictly 0 wobble on every frame.
    let gm1 = &verified::PANASONIC_GM1_12_32;
    let ups = gm1.lens.image_plane_um_per_step;
    for (mode, wob_hz) in [(StockFocusMode::AfF, 60u16), (StockFocusMode::AfC, 240u16)] {
        let mut c = StockCameraAf::with_config(
            gm1,
            StockAfConfig {
                mode,
                panasonic_wobble_hz: wob_hz,
                ..StockAfConfig::default()
            },
        );
        let mut plant = SimplePlant::new(0, 6);
        let mut locked_once = false;
        let mut retriggered = false;
        for f in 0..160u32 {
            let tgt_p = if f < 60 { 320 } else { 700 };
            let cdaf = gauss_cdaf(
                f64::from(plant.opt) * ups,
                f64::from(tgt_p) * ups,
                120.0,
                80.0,
                1.0,
            );
            let o = StockFrameObs::basic(
                f64::from(f) * 16.67,
                16.67,
                plant.cmd,
                plant.dir,
                cdaf,
                &[],
                3.5,
            );
            let out = c.step_frame(&o);
            if wob_hz == 240 {
                assert_eq!(out.wobble_half_amp_steps, 0, "240 Hz must never wobble");
            }
            if f < 60 && out.status == Some(AfStatus::Locked) {
                locked_once = true;
            }
            if f >= 60 && locked_once && out.status.is_none() {
                retriggered = true;
            }
            let _ = plant.apply(out.command);
        }
        assert!(
            locked_once && retriggered,
            "{mode:?}: locked={locked_once} retrig={retriggered}"
        );
    }

    // 6. Fuji 4-slot phase horizon + flat-wall LowContrastPanFocus + legacy-profile pitch safety.
    let mut fx = StockCameraAf::with_config(
        &verified::FUJI_X100VI,
        StockAfConfig {
            mode: StockFocusMode::AfC,
            ..StockAfConfig::default()
        },
    );
    let pd_fx = [pdaf_zone(0, 200.0, 0.9, 20.0, 1.0)];
    let _ = fx.step_frame(&StockFrameObs::basic(
        0.0,
        16.67,
        0,
        MotorDir::Near,
        flat_cdaf(0.4, 1.0),
        &pd_fx,
        2.0,
    ));
    let slots = fx.as_fuji().unwrap().phase_slots();
    assert!(slots.iter().all(|s| s.valid));
    for w in slots.windows(2) {
        assert!(w[1].lead_ms > w[0].lead_ms);
    }

    let mut fx_leg = StockCameraAf::for_profile(&FUJI_X100VI);
    let out_leg = fx_leg.step_frame(&StockFrameObs::basic(
        0.0,
        16.67,
        0,
        MotorDir::Near,
        flat_cdaf(0.4, 1.0),
        &[pdaf_zone(0, 264.0, 0.95, 25.0, 1.0)],
        2.0,
    ));
    match out_leg.command {
        AfCommand::MoveTo { target_pulse, .. } => {
            // 0.90 * 264 / 13.21 = 18 pulses (not 118 from verified 2.01 um/step).
            assert_eq!(target_pulse, 18);
        }
        other => panic!("expected MoveTo, got {other:?}"),
    }

    let mut fx_flat = StockCameraAf::for_profile(&verified::FUJI_XT30III);
    let mut fp = SimplePlant::new(100, 2);
    let mut flat_done = None;
    for f in 0..400u32 {
        let out = fx_flat.step_frame(&StockFrameObs::basic(
            f64::from(f) * 16.67,
            16.67,
            fp.cmd,
            fp.dir,
            flat_cdaf(0.4, 1.0),
            &[],
            2.0,
        ));
        if let Some(st) = fp.apply(out.command) {
            flat_done = Some(st);
            break;
        }
    }
    assert_eq!(flat_done, Some(AfStatus::Failed));
    assert_eq!(
        fx_flat.as_fuji().unwrap().caf_state(),
        FujiCafState::LowContrastPanFocus
    );

    // 7. AfController trait adapter compiles and preserves verified profile on reset.
    #[cfg(feature = "alloc")]
    {
        use gr_af_core::{AfController, AfObservation, ControllerContext};
        let mut ctrl = StockCameraAf::for_profile(&verified::RICOH_GR4);
        let ctx = ControllerContext::new(&verified::RICOH_GR4);
        ctrl.reset(&ctx);
        assert_eq!(ctrl.profile().lens.image_plane_um_per_step, 9.09);
        assert_eq!(ctrl.name(), "GR IV Hybrid CAF");
        let obs = AfObservation {
            timestamp_ms: 0.0,
            frame_dt_ms: 5.0,
            ev: 8.0,
            exposure_us: 2_000,
            iso: 100,
            aperture_f: 2.8,
            roi_norm: [0.5, 0.5],
            gyro_rad_s: [0.0, 0.0],
            commanded_pulse: 0,
            motor_dir: MotorDir::Near,
            coadded_frames: 1,
            pdaf_zones: vec![pdaf_zone(0, 0.0, 0.95, 20.0, 1.0)],
            cdaf: flat_cdaf(0.4, 1.0),
            subject_hint: None,
        };
        let cmd = ctrl.step(&obs);
        assert!(!matches!(
            cmd,
            AfCommand::Finish(_) | AfCommand::MoveAndFinish { .. }
        ));
    }
}

#[test]
fn ricoh_subtick_vision_cadence_gates_face_hold_and_ssd_misses() {
    let sub_n = 7u32;
    let sub_dt = (1_000.0 / 60.0) / f64::from(sub_n);

    // 1. Face hold counts 15 missed live-view frames (drops on the 16th), NOT 15 400 Hz sub-ticks.
    let mut face_af = StockCameraAf::with_config(
        &verified::RICOH_GR4,
        StockAfConfig {
            mode: StockFocusMode::AfC,
            area: StockAreaMode::AutoArea,
            ricoh_face_mode: RicohFaceMode::On,
            ..StockAfConfig::default()
        },
    );
    let face_det = [StockDetection {
        candidate_id: 1,
        is_human: true,
        subject_class: None,
        part: StockSubjectPart::Face,
        roi: StockRoi::from_center_size(0.5, 0.4, 0.12, 0.16),
        score: 0.95,
        measured_defocus_um: None,
        color_similarity: 1.0,
        extent_units: [120, 160],
    }];
    let mut obs0 = StockFrameObs::basic(
        0.0,
        sub_dt,
        0,
        MotorDir::Near,
        flat_cdaf(0.45, 1.0),
        &[],
        2.8,
    );
    obs0.detections = &face_det;
    let _ = face_af.step_frame(&obs0);
    assert!(face_af.as_ricoh().unwrap().face_locked());
    assert_eq!(face_af.as_ricoh().unwrap().face_miss_frames(), 0);

    for frame in 1..=16u32 {
        for sub in 0..sub_n {
            let t = f64::from(frame * sub_n + sub) * sub_dt;
            let mut obs =
                StockFrameObs::basic(t, sub_dt, 0, MotorDir::Near, flat_cdaf(0.45, 1.0), &[], 2.8);
            obs.vision_updated = sub == 0;
            let _ = face_af.step_frame(&obs);
            let r = face_af.as_ricoh().unwrap();
            if frame <= 15 {
                assert!(
                    r.face_locked(),
                    "face dropped early at live-view frame {frame} sub {sub}"
                );
                assert_eq!(
                    r.face_miss_frames(),
                    frame as u8,
                    "miss_frames must tick once per live-view frame (frame {frame} sub {sub})"
                );
            } else {
                assert!(!r.face_locked(), "face must drop on 16th missed frame");
            }
        }
    }

    // 2. Frozen 8x8 SSD tracker initializes after 5 live-view frames and drops on the 6th
    //    > 150k SSD miss at 60 Hz cadence, NOT at 400 Hz sub-tick cadence.
    let mut ssd_af = StockCameraAf::with_config(
        &verified::RICOH_GR4,
        StockAfConfig {
            mode: StockFocusMode::AfC,
            area: StockAreaMode::Tracking,
            ricoh_face_mode: RicohFaceMode::Off,
            ..StockAfConfig::default()
        },
    );
    let dark = vec![0u8; 32 * 24];
    let bright = vec![255u8; 32 * 24];
    for frame in 0..5u32 {
        for sub in 0..sub_n {
            let mut obs = StockFrameObs::basic(
                f64::from(frame * sub_n + sub) * sub_dt,
                sub_dt,
                0,
                MotorDir::Near,
                flat_cdaf(0.45, 1.0),
                &[],
                2.8,
            );
            obs.vision_updated = sub == 0;
            obs.luma_grid = Some(StockLumaGrid {
                cells: &dark,
                width: 32,
                height: 24,
            });
            let _ = ssd_af.step_frame(&obs);
        }
    }
    assert!(ssd_af.as_ricoh().unwrap().tracker().is_initialized());
    for miss_frame in 1..=6u32 {
        for sub in 0..sub_n {
            let mut obs = StockFrameObs::basic(
                f64::from((5 + miss_frame) * sub_n + sub) * sub_dt,
                sub_dt,
                0,
                MotorDir::Near,
                flat_cdaf(0.45, 1.0),
                &[],
                2.8,
            );
            obs.vision_updated = sub == 0;
            obs.luma_grid = Some(StockLumaGrid {
                cells: &bright,
                width: 32,
                height: 24,
            });
            let _ = ssd_af.step_frame(&obs);
            let tr = ssd_af.as_ricoh().unwrap().tracker();
            if miss_frame <= 5 {
                assert!(
                    !tr.is_lost(),
                    "SSD dropped early at live-view miss {miss_frame} sub {sub}"
                );
                assert_eq!(tr.miss_count(), miss_frame as u8);
            } else {
                assert!(tr.is_lost(), "SSD must drop on 6th >150k live-view miss");
            }
        }
    }
}

#[test]
fn ricoh_afc_fine_stride_peak_confirm_spike_reject_and_monotonic_fall() {
    let prof = &verified::RICOH_GR4;
    let ups = prof.lens.image_plane_um_per_step;
    let cfg = StockAfConfig {
        mode: StockFocusMode::AfC,
        area: StockAreaMode::SinglePoint,
        ricoh_face_mode: RicohFaceMode::Off,
        ..StockAfConfig::default()
    };

    // (a) Half-sample-offset Gaussian peak at fine AF-C stride + 1-sample impulse spike on the
    //     flat run-up plateau: must ignore the 1-sample spike and confirm the real peak without
    //     sweeping to the near endstop.
    let mut af = StockCameraAf::with_config(prof, cfg);
    let mut plant = SimplePlant::new(-40, 0);
    let true_p = -39.1_f64;
    let true_z = true_p * ups;
    let mut max_p = plant.cmd;
    let mut locked = false;
    let mut spike_injected = false;
    for step in 0..80u32 {
        let z = f64::from(plant.cmd) * ups;
        let mut cdaf = gauss_cdaf(z, true_z, 38.0, 260.0, 8.0);
        if !spike_injected && plant.cmd <= -54 && step >= 6 {
            // Single-sample delta spike (e.g. ROI-boundary jump) on the flat backoff plateau.
            cdaf.fv_hi += 120.0;
            spike_injected = true;
        }
        let pd = [pdaf_zone(0, true_z - z, 0.92, 20.0, 1.0)];
        let mut obs = StockFrameObs::basic(
            f64::from(step) * 2.5,
            2.5,
            plant.cmd,
            plant.dir,
            cdaf,
            &pd,
            2.8,
        );
        obs.readout_hz = Some(400.0);
        obs.vision_updated = step % 7 == 0;
        let out = af.step_frame(&obs);
        if let Some(st) = plant.apply(out.command).or(out.status) {
            assert_eq!(st, AfStatus::Locked);
            locked = true;
            break;
        }
        max_p = max_p.max(plant.cmd);
    }
    assert!(spike_injected, "expected to inject 1-sample run-up spike");
    assert!(locked, "GR IV AF-C must confirm half-sample-offset peak");
    assert!(
        (f64::from(plant.cmd) - true_p).abs() <= 6.0,
        "locked at {} instead of near {true_p} (must reject spike)",
        plant.cmd
    );
    assert!(
        max_p < 0,
        "must not run away toward near endstop (max_p={max_p})"
    );

    // (b) Pure-CDAF scan starting right on top of a real peak (peak_idx < 3, no PDAF): must
    //     reverse on monotonic fall well before the near endstop and lock near the peak.
    let mut af_cdaf = StockCameraAf::with_config(prof, cfg);
    let mut plant_cdaf = SimplePlant::new(-40, 0);
    let mut max_cdaf_p = plant_cdaf.cmd;
    let mut locked_cdaf = false;
    for step in 0..80u32 {
        let z = f64::from(plant_cdaf.cmd) * ups;
        let cdaf = gauss_cdaf(z, -40.0 * ups, 38.0, 260.0, 8.0);
        let mut obs = StockFrameObs::basic(
            f64::from(step) * 2.5,
            2.5,
            plant_cdaf.cmd,
            plant_cdaf.dir,
            cdaf,
            &[],
            2.8,
        );
        obs.readout_hz = Some(400.0);
        obs.vision_updated = step % 7 == 0;
        let out = af_cdaf.step_frame(&obs);
        if let Some(st) = plant_cdaf.apply(out.command).or(out.status) {
            assert_eq!(st, AfStatus::Locked);
            locked_cdaf = true;
            break;
        }
        max_cdaf_p = max_cdaf_p.max(plant_cdaf.cmd);
    }
    assert!(
        locked_cdaf,
        "pure-CDAF scan starting on peak must reverse and lock"
    );
    assert!(
        max_cdaf_p < 0,
        "monotonic-fall reversal must prevent near-endstop runaway (max_p={max_cdaf_p})"
    );
    assert!(
        (plant_cdaf.cmd - (-40)).abs() <= 6,
        "expected lock near -40, got {}",
        plant_cdaf.cmd
    );
}

#[test]
fn ref_dual_pixel_center_anchor_post_hold_reseed_and_dropout_grace() {
    let prof = &REF_FF_DUALPIXEL;
    let ups = prof.lens.image_plane_um_per_step;
    let cfg = StockAfConfig {
        mode: StockFocusMode::AfC,
        area: StockAreaMode::Tracking,
        ..StockAfConfig::default()
    };

    // (a) Background-corner zones with low `roi_weight` must not pull the center-weighted
    //     anchor off the subject, while a foreground occluder on the center zone still wins.
    let mut af = StockCameraAf::with_config(prof, cfg);
    let mut plant = SimplePlant::new(150, 0);
    let cdaf = gauss_cdaf(0.0, 0.0, 40.0, 200.0, 4.0);
    let pd_bg_corners = [
        pdaf_zone(0, 0.0, 0.90, 20.0, 1.0),
        pdaf_zone(1, -600.0, 0.95, 20.0, 0.25),
        pdaf_zone(2, -600.0, 0.95, 20.0, 0.25),
        pdaf_zone(3, -600.0, 0.95, 20.0, 0.25),
    ];
    let obs0 = StockFrameObs::basic(0.0, 8.33, plant.cmd, plant.dir, cdaf, &pd_bg_corners, 1.4);
    let out0 = af.step_frame(&obs0);
    let _ = plant.apply(out0.command);
    assert!(
        (plant.cmd - 150).abs() <= 1,
        "background corners pulled Dual-Pixel off subject: cmd={}",
        plant.cmd
    );

    // (c) Single-frame PDAF dropout during active AF-C holds instead of stepping 2*DoF CDAF.
    let obs_drop = StockFrameObs::basic(8.33, 8.33, plant.cmd, plant.dir, cdaf, &[], 1.4);
    let out_drop = af.step_frame(&obs_drop);
    assert!(
        matches!(out_drop.command, AfCommand::Capture { .. }),
        "expected Capture on 1-frame active AF-C dropout, got {:?}",
        out_drop.command
    );

    // Fresh phase-blind target (`!filter_init`) still enters CDAF fallback immediately.
    let mut af_blind = StockCameraAf::with_config(prof, cfg);
    let out_blind = af_blind.step_frame(&StockFrameObs::basic(
        0.0,
        8.33,
        150,
        MotorDir::Near,
        cdaf,
        &[],
        1.4,
    ));
    assert!(
        matches!(out_blind.command, AfCommand::MoveTo { .. }),
        "fresh phase-blind target must step CDAF immediately, got {:?}",
        out_blind.command
    );

    // Unmasked foreground occluder on the center zone still captures the anchor.
    let mut af_fg = StockCameraAf::with_config(prof, cfg);
    let pd_fg = [
        pdaf_zone(0, 400.0, 0.92, 20.0, 1.0),
        pdaf_zone(1, 0.0, 0.90, 20.0, 0.35),
    ];
    let out_fg = af_fg.step_frame(&StockFrameObs::basic(
        0.0,
        8.33,
        150,
        MotorDir::Near,
        cdaf,
        &pd_fg,
        1.4,
    ));
    match out_fg.command {
        AfCommand::MoveTo { target_pulse, .. } => assert!(
            target_pulse > 190,
            "unmasked center occluder should drive near, got {target_pulse}"
        ),
        other => panic!("expected MoveTo toward center occluder, got {other:?}"),
    }

    // (b) Step jump > 14*half_dof holds across DP_HOLD_MS, then re-seeds cleanly with zero
    //     velocity/acceleration overshoot past the new target.
    let target_p = 350;
    let mut max_p = plant.cmd;
    for step in 2..90u32 {
        let dz = f64::from(target_p - plant.cmd) * ups;
        let pd = [pdaf_zone(0, dz, 0.95, 20.0, 1.0)];
        let obs = StockFrameObs::basic(
            f64::from(step) * 8.33,
            8.33,
            plant.cmd,
            plant.dir,
            cdaf,
            &pd,
            1.4,
        );
        let out = af.step_frame(&obs);
        let _ = plant.apply(out.command);
        max_p = max_p.max(plant.cmd);
    }
    assert!(
        (plant.cmd - target_p).abs() <= 3,
        "Dual-Pixel did not settle on step target {target_p}: cmd={}",
        plant.cmd
    );
    assert!(
        max_p <= target_p + 6,
        "post-hold re-seed overshot {target_p}: max_p={max_p}"
    );
}

#[test]
fn panasonic_unbracketed_start_reverses_and_wobble_escalates_on_deep_drop() {
    let prof = verified::verified_profile_by_id("panasonic_gm1_12_32_tele").unwrap();
    let ups = prof.lens.image_plane_um_per_step;
    let cfg = StockAfConfig {
        mode: StockFocusMode::AfC,
        area: StockAreaMode::SinglePoint,
        ..StockAfConfig::default()
    };

    // Start on both sides of the peak so at least one run sweeps immediately downhill from
    // sample 0 and must reverse on pass 0 rather than latching an unbracketed shoulder.
    let true_p = 300;
    for start_p in [180, 420] {
        let mut af = StockCameraAf::with_config(prof, cfg);
        let mut plant = SimplePlant::new(start_p, 0);
        let mut locked = false;
        let mut hold_hz = 0.0_f32;
        let mut step = 0u32;
        while step < 120 {
            let cdaf = gauss_cdaf(
                f64::from(plant.cmd) * ups,
                f64::from(true_p) * ups,
                140.0,
                320.0,
                6.0,
            );
            let mut obs = StockFrameObs::basic(
                f64::from(step) * 4.166,
                4.166,
                plant.cmd,
                plant.dir,
                cdaf,
                &[],
                5.6,
            );
            obs.readout_hz = Some(240.0);
            let out = af.step_frame(&obs);
            let st = plant.apply(out.command).or(out.status);
            step += 1;
            if st == Some(AfStatus::Locked) {
                locked = true;
                hold_hz = out.requested_readout_hz;
                break;
            }
        }
        assert!(locked, "GM1 tele start={start_p} failed to lock");
        assert!(
            (plant.cmd - true_p).abs() <= 45,
            "GM1 tele start={start_p} locked at {} instead of near {true_p}",
            plant.cmd
        );
        assert!(
            hold_hz <= 60.0,
            "GM1 tele hold/wobble must request <= 60 Hz, got {hold_hz}"
        );

        // On the first run, jump the target far away into the flat defocused tail and verify
        // wobble escalates back to a scan and re-locks near the new peak.
        if start_p == 180 {
            let new_p = 800;
            let mut relocked = false;
            let mut req_hz = hold_hz.max(60.0);
            let mut t_ms = f64::from(step) * 4.166;
            for _ in 0..320u32 {
                let dt_ms = 1_000.0 / f64::from(req_hz);
                t_ms += dt_ms;
                let cdaf = gauss_cdaf(
                    f64::from(plant.cmd) * ups,
                    f64::from(new_p) * ups,
                    90.0,
                    320.0,
                    6.0,
                );
                let mut obs =
                    StockFrameObs::basic(t_ms, dt_ms, plant.cmd, plant.dir, cdaf, &[], 5.6);
                obs.readout_hz = Some(f64::from(req_hz));
                let out = af.step_frame(&obs);
                req_hz = out.requested_readout_hz.clamp(60.0, 240.0);
                let st = plant.apply(out.command).or(out.status);
                if st == Some(AfStatus::Locked) && (plant.cmd - new_p).abs() <= 75 {
                    relocked = true;
                    break;
                }
            }
            assert!(
                relocked,
                "GM1 tele failed to escalate from flat tail and re-lock {new_p} (cmd={})",
                plant.cmd
            );
        }
    }
}

#[test]
fn fuji_afc_dropout_gap_damping_and_compact_cdaf_pos_min_escape() {
    // (a) Fuji X100VI Set 5 (STS=2): brief low-confidence dropout with modest target drift
    //     must divide drift by the full gap rather than 1 frame, avoiding a velocity spike.
    let fuji = verified::verified_profile_by_id("fuji_x100vi").unwrap();
    let ups = fuji.lens.image_plane_um_per_step;
    let cfg = StockAfConfig {
        mode: StockFocusMode::AfC,
        area: StockAreaMode::Tracking,
        fuji_custom_set: FujiAfcCustomSet::Set5,
        ..StockAfConfig::default()
    };
    let mut af = StockCameraAf::with_config(fuji, cfg);
    let mut plant = SimplePlant::new(0, 0);
    let cdaf = gauss_cdaf(0.0, 0.0, 40.0, 200.0, 5.0);
    for s in 0..4u32 {
        let pd = [pdaf_zone(0, 0.0, 0.85, 20.0, 1.0)];
        let obs = StockFrameObs::basic(
            f64::from(s) * 16.67,
            16.67,
            plant.cmd,
            plant.dir,
            cdaf,
            &pd,
            2.0,
        );
        let _ = plant.apply(af.step_frame(&obs).command);
    }
    // 10 frames (~167 ms) of PDAF dropout (< Set 5 hold_ms), then target drifted +80 um (~40 p).
    for s in 4..14u32 {
        let obs = StockFrameObs::basic(
            f64::from(s) * 16.67,
            16.67,
            plant.cmd,
            plant.dir,
            cdaf,
            &[],
            2.0,
        );
        let _ = plant.apply(af.step_frame(&obs).command);
    }
    let drift_p = 40;
    let dz = f64::from(drift_p - plant.cmd) * ups;
    let pd = [pdaf_zone(0, dz, 0.85, 20.0, 1.0)];
    let out = af.step_frame(&StockFrameObs::basic(
        14.0 * 16.67,
        16.67,
        plant.cmd,
        plant.dir,
        cdaf,
        &pd,
        2.0,
    ));
    let _ = plant.apply(out.command);
    assert!(
        plant.cmd <= drift_p + 25,
        "Fuji Set 5 spiked past drifted target {drift_p} after dropout: cmd={}",
        plant.cmd
    );

    // (b) Ref Compact Contrast near `pos_min` under negative backlash must reverse instead of
    //     stalling forever commanding `MoveTo(pos_min)`.
    let cc = &REF_COMPACT_CDAF;
    let cc_ups = cc.lens.image_plane_um_per_step;
    let pos_min = cc.actuator().pos_min_steps;
    let lash = cc.actuator().nominal_backlash_steps_i32();
    let mut af_cc = StockCameraAf::with_config(
        cc,
        StockAfConfig {
            mode: StockFocusMode::AfC,
            area: StockAreaMode::SinglePoint,
            ..StockAfConfig::default()
        },
    );
    let mut plant_cc = SimplePlant::new(pos_min + 2, lash);
    let mut rail_streak = 0u32;
    let mut max_rail_streak = 0u32;
    let mut moved_away = false;
    for s in 0..40u32 {
        // Slightly higher contrast on the far probe forces initial sweep toward `pos_min`.
        let cdaf_cc = if s == 2 {
            gauss_cdaf(0.0, 0.0, 40.0, 12.0, 8.0)
        } else {
            gauss_cdaf(f64::from(plant_cc.cmd) * cc_ups, 400.0, 40.0, 8.0, 8.0)
        };
        let obs = StockFrameObs::basic(
            f64::from(s) * 16.67,
            16.67,
            plant_cc.cmd,
            plant_cc.dir,
            cdaf_cc,
            &[],
            2.0,
        );
        let out = af_cc.step_frame(&obs);
        let _ = plant_cc.apply(out.command);
        if plant_cc.cmd == pos_min {
            rail_streak += 1;
            max_rail_streak = max_rail_streak.max(rail_streak);
        } else {
            if max_rail_streak > 0 && plant_cc.cmd > pos_min + lash {
                moved_away = true;
            }
            rail_streak = 0;
        }
    }
    assert!(
        max_rail_streak <= 4,
        "Ref Compact Contrast stalled at pos_min={pos_min} for {max_rail_streak} steps"
    );
    assert!(
        moved_away,
        "Ref Compact Contrast never reversed away from pos_min (cmd={})",
        plant_cc.cmd
    );
}
