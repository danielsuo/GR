//! Firmware-verified Panasonic Lumix DMC-GM1 / DMC-GM5 + H-FS12032 12-32 mm MFT
//! `#![no_std]` `CameraProfile` invariants, `ALL_CAMERA_PROFILES` / `profile_by_id`
//! lookup consistency, thin-lens optical invariants, and 240 Hz contrast-only
//! `BayesAfController` & `ContinuousAfServo::step_with_contrast` lock verification.

use gr_af_core::profiles::{
    self, bodies, lenses, profile_by_id, ALL_CAMERA_PROFILES, PANASONIC_GM1_12_32,
    PANASONIC_GM1_12_32_TELE, PANASONIC_GM5_12_32, PANASONIC_GM5_12_32_TELE, STANDARD_MFT_COC_UM,
};
use gr_af_core::{
    phase_flux_e_per_s, phase_snr, ActuatorKind, AfCommand, AfController, AfObservation,
    AfcContrastObs, AfcFrameInput, BayesAfController, CameraProfile, CdafSample, CfaPattern,
    ContinuousAfConfig, ContinuousAfServo, ControllerContext, FocusMechanism, ImuSpec, MotorDir,
    MountKind, PhaseDetectSpec, SensorModeRequest, SensorReadoutMode, ShutterKind, Stabilization,
    TrackStatus,
};
use std::collections::BTreeSet;

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_gauss(&mut self) -> f64 {
        let u1 = (((self.next_u64() >> 11) as f64) + 1.0) / ((1u64 << 53) as f64 + 1.0);
        let u2 = ((self.next_u64() >> 11) as f64) / (1u64 << 53) as f64;
        (-2.0 * u1.ln()).sqrt() * (2.0 * core::f64::consts::PI * u2).cos()
    }
}

struct MftBacklashPlant {
    cmd: i32,
    opt: f64,
    dir: MotorDir,
    play: f64,
    ups: f64,
    min_p: i32,
    max_p: i32,
    inf: i32,
}

impl MftBacklashPlant {
    fn at_z(profile: &CameraProfile, start_z_um: f64, seated_near: bool) -> Self {
        let act = profile.actuator();
        let ups = profile.lens.image_plane_um_per_step;
        let play = act.backlash_steps;
        let inf = act.infinity_pos_steps;
        let opt_steps = f64::from(inf) + start_z_um / ups;
        let (cmd, dir) = if seated_near {
            (
                (opt_steps.round() as i32).clamp(act.pos_min_steps, act.pos_max_steps),
                MotorDir::Near,
            )
        } else {
            (
                ((opt_steps - play).round() as i32).clamp(act.pos_min_steps, act.pos_max_steps),
                MotorDir::Far,
            )
        };
        let opt = (f64::from(cmd) + if seated_near { 0.0 } else { play })
            .clamp(f64::from(act.pos_min_steps), f64::from(act.pos_max_steps));
        Self {
            cmd,
            opt,
            dir,
            play,
            ups,
            min_p: act.pos_min_steps,
            max_p: act.pos_max_steps,
            inf,
        }
    }

    fn opt_z_um(&self) -> f64 {
        ((self.opt - f64::from(self.inf)) * self.ups).max(0.0)
    }

    fn move_to(&mut self, tgt: i32) -> bool {
        let cl = tgt.clamp(self.min_p, self.max_p);
        if cl == self.cmd {
            return false;
        }
        let d = if cl > self.cmd {
            MotorDir::Near
        } else {
            MotorDir::Far
        };
        if cl > self.cmd {
            self.opt = self.opt.max(f64::from(cl)).min(f64::from(self.max_p));
        } else {
            self.opt = self
                .opt
                .min(f64::from(cl) + self.play)
                .max(f64::from(self.min_p));
        }
        self.cmd = cl;
        self.dir = d;
        true
    }

    fn apply(&mut self, cmd: AfCommand) -> bool {
        let prev = self.cmd;
        match cmd {
            AfCommand::Capture { .. } | AfCommand::Finish(_) => false,
            AfCommand::MoveTo { target_pulse, .. }
            | AfCommand::MoveAndFinish {
                via_pulse: None,
                target_pulse,
                ..
            } => {
                if target_pulse == prev {
                    return false;
                }
                self.move_to(target_pulse)
            }
            AfCommand::MoveVia {
                via_pulse,
                target_pulse,
                ..
            }
            | AfCommand::MoveAndFinish {
                via_pulse: Some(via_pulse),
                target_pulse,
                ..
            } => {
                let m1 = self.move_to(via_pulse);
                let m2 = self.move_to(target_pulse);
                (m1 || m2) && self.cmd != prev
            }
        }
    }
}

fn eval_cdaf_lorentz(cur_z: f64, true_z: f64, r_crit: f64, nf: f64, jitter: f64) -> (f64, f64) {
    let dz = cur_z - true_z;
    let w_hi = (1.55 * r_crit).max(20.0);
    let w_lo = (4.8 * r_crit).max(80.0);
    let fh = (nf + 460.0 / (1.0 + 0.5 * (dz / w_hi).powi(2)) + jitter).max(0.2 * nf);
    let fl = (0.85 * nf + 320.0 / (1.0 + 0.5 * (dz / w_lo).powi(2)) + 0.7 * jitter).max(0.2 * nf);
    (fh, fl)
}

fn eval_cdaf_gauss(cur_z: f64, true_z: f64, f_number: f64, nf: f64) -> (f64, f64) {
    let scale = (f_number / 2.8).clamp(0.45, 6.0);
    let s_hi = 38.0 * scale;
    let s_lo = 140.0 * scale;
    let dz = cur_z - true_z;
    let fh = nf + 460.0 * (-0.5 * (dz / s_hi).powi(2)).exp();
    let fl = 0.85 * nf + 320.0 * (-0.5 * (dz / s_lo).powi(2)).exp();
    (fh, fl)
}

#[test]
fn panasonic_gm_profiles_validate_and_preserve_benchmark_all_array() {
    assert_eq!(profiles::ALL.len(), 8);
    assert_eq!(ALL_CAMERA_PROFILES.len(), 12);
    assert_eq!(gr_af_core::ALL_CAMERA_PROFILES.len(), 12);

    let mut seen_ids = BTreeSet::new();
    for p in profiles::ALL {
        assert_eq!(profile_by_id(p.id.as_str()), Some(p));
        assert_eq!(gr_af_core::profile_by_id(p.id.as_str()), Some(p));
    }

    for p in ALL_CAMERA_PROFILES {
        p.validate().expect("built-in profile must validate");
        assert!(seen_ids.insert(p.id.as_str()), "duplicate id {}", p.id);
        assert_eq!(profile_by_id(p.id.as_str()), Some(p));
        assert_eq!(gr_af_core::profile_by_id(p.id.as_str()), Some(p));
    }
    assert_eq!(profile_by_id("unknown_camera"), None);

    for (alias, expected_id) in [
        ("gm1", "panasonic_gm1_12_32"),
        ("DMC-GM1", "panasonic_gm1_12_32"),
        ("panasonic_gm1", "panasonic_gm1_12_32"),
        ("gm5", "panasonic_gm5_12_32"),
        ("DMC-GM5", "panasonic_gm5_12_32"),
        ("panasonic_gm5", "panasonic_gm5_12_32"),
        ("gm1-tele", "panasonic_gm1_12_32_tele"),
        ("gm5-tele", "panasonic_gm5_12_32_tele"),
    ] {
        assert_eq!(
            profiles::by_id_or_alias(alias).map(|p| p.id.as_str()),
            Some(expected_id),
            "alias={alias}"
        );
    }

    // Body/lens composition matches static wide presets field-for-field.
    let composed_gm1 = CameraProfile::with_lens(
        "panasonic_gm1_12_32",
        "Panasonic Lumix DMC-GM1 + 12-32mm f/3.5-5.6",
        bodies::PANASONIC_GM1_BODY,
        lenses::PANASONIC_H_FS12032,
    )
    .expect("compose GM1 + 12-32");
    assert_eq!(composed_gm1, PANASONIC_GM1_12_32);
    assert_eq!(
        composed_gm1.effective_stabilization(),
        Stabilization::LensOis
    );

    let composed_gm5 = CameraProfile::with_lens(
        "panasonic_gm5_12_32",
        "Panasonic Lumix DMC-GM5 + 12-32mm f/3.5-5.6",
        bodies::PANASONIC_GM5_BODY,
        lenses::PANASONIC_H_FS12032,
    )
    .expect("compose GM5 + 12-32");
    assert_eq!(composed_gm5, PANASONIC_GM5_12_32);
    assert_eq!(
        composed_gm5.effective_stabilization(),
        Stabilization::LensOis
    );
}

#[test]
fn panasonic_gm1_gm5_and_h_fs12032_satisfy_optical_and_firmware_invariants() {
    for prof in [
        &PANASONIC_GM1_12_32,
        &PANASONIC_GM5_12_32,
        &PANASONIC_GM1_12_32_TELE,
        &PANASONIC_GM5_12_32_TELE,
    ] {
        assert_eq!(prof.body.mount, MountKind::Interchangeable);
        assert_eq!(prof.body.shutter, ShutterKind::FocalPlane);
        assert_eq!(prof.body.stabilization, Stabilization::None);
        assert_eq!(prof.body.ibis_max_shift_um, 0.0);
        assert_eq!(prof.effective_stabilization(), Stabilization::LensOis);
        assert_eq!(prof.body.sensor.width_mm, 17.3);
        assert_eq!(prof.body.sensor.height_mm, 13.0);
        assert_eq!(prof.body.sensor.active_width_px, 4592);
        assert_eq!(prof.body.sensor.active_height_px, 3448);
        assert_eq!(prof.body.sensor.pixel_pitch_um, 3.75);
        assert_eq!(prof.body.sensor.cfa, CfaPattern::Bayer2x2);
        assert_eq!(prof.body.sensor.max_contrast_rate_hz, 240.0);
        assert_eq!(prof.body.phase_detect, PhaseDetectSpec::None);
        assert_eq!(prof.body.imu, ImuSpec::NONE);
        assert_eq!(prof.lens.focus_mechanism, FocusMechanism::InternalFocus);
        assert_eq!(prof.lens.coc_limit_um, 7.5);
        assert_eq!(prof.lens.coc_standard_um, STANDARD_MFT_COC_UM);
        assert!(prof.lens.has_ois);
        assert_eq!(prof.lens.actuator.kind, ActuatorKind::Stepper);
        assert_eq!(prof.lens.actuator.pos_min_steps, 0);
        assert_eq!(prof.lens.actuator.infinity_pos_steps, 0);
        assert!(prof.lens.actuator.requires_anti_backlash());

        // Zero phase strips / zero DFD / zero phase flux.
        let lv = SensorModeRequest::new(SensorReadoutMode::Sm9Lv60, 0);
        assert_eq!(phase_flux_e_per_s(prof, 8.0, prof.lens.min_f_number), 0.0);
        assert_eq!(
            phase_snr(
                prof,
                8.0,
                prof.lens.min_f_number,
                lv,
                144.0,
                0.5,
                prof.body.sensor.read_noise_e
            ),
            0.0
        );
        assert!(prof
            .phase_detect()
            .phase_slope_um_per_px(prof.lens.min_f_number)
            .is_none());

        // Exact thin-lens stroke conservation: extension_um(MFD) == stroke_steps * um_per_step.
        let stroke_steps = f64::from(prof.lens.actuator.focus_stroke_from_inf_steps());
        let expected_ext = (prof.lens.focal_length_mm * prof.lens.focal_length_mm
            / (prof.lens.min_focus_distance_mm - prof.lens.focal_length_mm))
            * 1000.0;
        assert!((prof.lens.normal_stroke_um() - expected_ext).abs() < 1e-9);
        assert!(
            (prof.lens.normal_stroke_um() - stroke_steps * prof.lens.image_plane_um_per_step).abs()
                < 1e-6
        );
        assert_eq!(
            prof.lens
                .distance_to_steps_from_inf(prof.lens.min_focus_distance_m()),
            prof.lens.actuator.pos_max_steps
        );
        assert_eq!(
            prof.lens.distance_to_steps_from_inf(1.0e6),
            0,
            "far distance must map to infinity step 0"
        );
    }

    // Wide (Zone 0: 12.02 mm, f/3.54, 0.184 m MFD, 1,570 steps) vs Tele (Zone 31: 32 mm, f/5.6, 0.281 m, 2,591 steps).
    assert_eq!(PANASONIC_GM1_12_32.lens.focal_length_mm, 12.02);
    assert_eq!(PANASONIC_GM1_12_32.lens.min_f_number, 3.54);
    assert_eq!(PANASONIC_GM1_12_32.lens.min_focus_distance_mm, 184.0);
    assert_eq!(PANASONIC_GM1_12_32.lens.actuator.pos_max_steps, 1_570);
    assert_eq!(PANASONIC_GM1_12_32_TELE.lens.focal_length_mm, 32.0);
    assert_eq!(PANASONIC_GM1_12_32_TELE.lens.min_f_number, 5.6);
    assert_eq!(PANASONIC_GM1_12_32_TELE.lens.min_focus_distance_mm, 281.0);
    assert_eq!(PANASONIC_GM1_12_32_TELE.lens.actuator.pos_max_steps, 2_591);

    // GM5 EVF power budget exceeds GM1 body power budget.
    const {
        assert!(
            PANASONIC_GM5_12_32.body.compute.active_power_mw
                > PANASONIC_GM1_12_32.body.compute.active_power_mw
        );
        assert!(
            PANASONIC_GM5_12_32.body.compute.idle_power_mw
                > PANASONIC_GM1_12_32.body.compute.idle_power_mw
        );
    }

    // Zoom interpolation across [12.02, 32.0] succeeds and rejects out-of-range focal lengths.
    let z20 = PANASONIC_GM1_12_32.with_zoom_mm(20.0).expect("20 mm");
    assert!(z20.lens.min_f_number > 3.54 && z20.lens.min_f_number < 5.6);
    assert!(z20.lens.min_focus_distance_mm > 184.0 && z20.lens.min_focus_distance_mm < 281.0);
    assert!(PANASONIC_GM1_12_32.with_zoom_mm(10.0).is_err());
    assert!(PANASONIC_GM1_12_32.with_zoom_mm(35.0).is_err());
}

#[test]
fn bayes_af_and_continuous_af_servo_acquire_and_hold_on_panasonic_gm1_gm5() {
    for (cam, target_m, start_m) in [
        (&PANASONIC_GM1_12_32, 1.5_f64, 0.45_f64),
        (&PANASONIC_GM5_12_32, 0.9_f64, 3.0_f64),
        (&PANASONIC_GM1_12_32_TELE, 1.8_f64, 0.65_f64),
        (&PANASONIC_GM5_12_32_TELE, 1.2_f64, 4.0_f64),
    ] {
        let ap = cam.lens.min_f_number;
        let r_crit = cam.lens.critical_half_dof_um(ap);
        let r_std = 1.875 * r_crit;
        let true_z = cam.lens.extension_um(target_m);

        // 1. 240 Hz (4.17 ms/tick) ContinuousAfServo::step_with_contrast acquisition + noisy hold.
        let mut rng =
            SplitMix64::new(0x5041_4e41 ^ target_m.to_bits() ^ cam.lens.focal_length_mm.to_bits());
        let mut servo = ContinuousAfServo::new(cam, ContinuousAfConfig::default());
        let mut plant = MftBacklashPlant::at_z(cam, cam.lens.extension_um(start_m), true);
        let mut locked_frame = None;
        let mut hold_moves = 0u32;
        for f in 0..90u32 {
            let cur_z = plant.opt_z_um();
            let (fh, fl) = eval_cdaf_lorentz(cur_z, true_z, r_crit, 2.0, 0.35 * rng.next_gauss());
            let inp = AfcFrameInput {
                timestamp_ms: f64::from(f) * (1000.0 / 240.0),
                commanded_pulse: plant.cmd,
                motor_dir: plant.dir,
                aperture_f: ap,
                shutter_release_lag_ms: cam.body.shutter_lag_ms(),
                macro_mode: false,
                track_status: TrackStatus::Locked,
                track_id: 1,
                gyro_rad_s: [0.0, 0.0],
                whip_pan: false,
                optical: None,
            };
            let cdaf = CdafSample {
                fv_hi: fh,
                fv_lo: fl,
                luma: 0.45,
                noise_floor_est: 2.0,
                detail: None,
            };
            let mut c = AfcContrastObs::from_cdaf(&cdaf);
            c.noise_floor_lo = 1.7;
            c.effective_cells = 36.0;
            let out = servo.step_with_contrast(&inp, Some(c));
            let moved = plant.apply(out.command);
            if let Some(lf) = locked_frame {
                if f >= lf + 2 && moved {
                    hold_moves += 1;
                }
            } else if out.is_in_focus {
                locked_frame = Some(f);
            }
        }
        let end_z = plant.opt_z_um();
        assert!(
            locked_frame.is_some(),
            "{} ({}mm) never reached is_in_focus (end_z={end_z:.1}, true_z={true_z:.1})",
            cam.id,
            cam.lens.focal_length_mm
        );
        assert!(
            (end_z - true_z).abs() <= r_std,
            "{} ({}mm) err={:+.1} um > r_std={r_std:.1} um",
            cam.id,
            cam.lens.focal_length_mm,
            end_z - true_z
        );
        assert_eq!(
            hold_moves, 0,
            "{} ({}mm) moved {hold_moves} times after CDAF lock",
            cam.id, cam.lens.focal_length_mm
        );

        // 2. BayesAfController closed-loop CDAF-only acquisition (also check Far-flank start).
        for seated_near in [true, false] {
            let mut ctrl = BayesAfController::for_profile_alpha(cam, 0.55);
            let mut bplant =
                MftBacklashPlant::at_z(cam, cam.lens.extension_um(start_m), seated_near);
            let mut ctx = ControllerContext::new(cam);
            ctx.aperture_f = ap;
            ctrl.reset(&ctx);

            let mut captured = false;
            let mut status = gr_af_core::AfStatus::Failed;
            for f in 0..90u32 {
                let cur_z = bplant.opt_z_um();
                let (fh, fl) = eval_cdaf_gauss(cur_z, true_z, ap, 2.0);
                let obs = AfObservation {
                    timestamp_ms: f64::from(f) * (1000.0 / 240.0),
                    frame_dt_ms: 1000.0 / 240.0,
                    ev: 8.0,
                    exposure_us: 2_000,
                    iso: 200,
                    aperture_f: ap,
                    roi_norm: [0.5, 0.5],
                    gyro_rad_s: [0.0, 0.0],
                    commanded_pulse: bplant.cmd,
                    motor_dir: bplant.dir,
                    coadded_frames: 1,
                    pdaf_zones: Vec::new(),
                    cdaf: CdafSample {
                        fv_hi: fh,
                        fv_lo: fl,
                        luma: 0.45,
                        noise_floor_est: 2.0,
                        detail: None,
                    },
                    subject_hint: None,
                };
                let cmd = ctrl.step(&obs);
                let is_done = match cmd {
                    AfCommand::Finish(s) | AfCommand::MoveAndFinish { status: s, .. } => {
                        status = s;
                        true
                    }
                    _ => false,
                };
                let _ = bplant.apply(cmd);
                if is_done {
                    captured = true;
                    break;
                }
            }
            let bend_z = bplant.opt_z_um();
            assert!(
                captured && status == gr_af_core::AfStatus::Locked,
                "BayesAfController did not lock on {} ({}mm, seated_near={seated_near}) status={status:?} (end_z={bend_z:.1}, true_z={true_z:.1})",
                cam.id,
                cam.lens.focal_length_mm
            );
            assert!(
                (bend_z - true_z).abs() <= r_std,
                "BayesAfController {} ({}mm, seated_near={seated_near}) err={:+.1} um > r_std={r_std:.1} um",
                cam.id,
                cam.lens.focal_length_mm,
                bend_z - true_z
            );
        }
    }
}
