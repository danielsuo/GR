//! Deterministic behavioral regression suite for arbitrary user-tap focus (`A5–A8`):
//! - (i) `A6` + `A8`: 100-seed pure white-noise flat wall/sky -> `0/100` false
//!   `has_optical_support` latch, bounded short probe + dead-still hold / honest abstain,
//!   `0` multi-cycle ping-pong, and bounded `BayesAfController` flat-sky excursion (no
//!   `2,798 µm` full-stroke rack).
//! - (ii) `A6` + `A8`: 7/9 `12.5 m` background tap with 2/9 `1.1 m` foreground edge tiles
//!   (plus 16×16 depth-boundary tap and peripheral-contrast intrusion) -> locks sharply on
//!   `12.5 m` in both `CooperativeOpticalFuser` and `BayesAfController` (`RoiPriority::SpotTap`),
//!   while keeping default `RoiPriority::AutoArea` foreground preference byte-identical.
//! - (iii) `A5`: `12.5 m` phase-blind background tap with misleading `1.5 m` borrowed inner
//!   phase -> `0` premature false green locks at `1.5 m`, refutes mislinked borrow and recovers
//!   via local contrast to `12.5 m`, while genuine contiguous-subject cross-zone borrows still
//!   guide the first jump cleanly.
//! - (iv) `A7`: `ContinuousAfServo` with `0%` phase pixels (`optical == None`: `REF_COMPACT_CDAF`,
//!   `RICOH_GR4` phase-blind outer corner with `infinity_pos_steps = -130`, `FUJI_X100VI`
//!   horizontal blinds, and periodic-stripe multi-peak disambiguation) -> acquires and locks
//!   smoothly on static and slowly moving textured targets with `0` stationary wobble and holds
//!   dead-still (`is_in_focus == false`) on flat zero-texture regions.

use gr_af_core::profiles::{FUJI_X100VI, REF_COMPACT_CDAF, REF_FF_DUALPIXEL, RICOH_GR3, RICOH_GR4};
use gr_af_core::{
    default_caf_mode, reduce_masked_contrast_centered, reduce_masked_phase_centered, AfCommand,
    AfController, AfFrameObs, AfObservation, AfStatus, AfcContrastObs, AfcFrameInput,
    AfcOpticalObs, AfcState, BayesAfConfig, BayesAfController, CameraProfile, CdafDetail,
    CdafSample, ContinuousAfConfig, ContinuousAfServo, ContrastCellObs, ControllerContext,
    CooperativeFusionInput, CooperativeOpticalFuser, CrossZonePhaseAnchor, FrameAfCommand,
    FrameAfController, FrameControllerContext, FusionSource, MaskWeights, MotorDir,
    MultiPeakPhaseObs, OperatingMode, PdafZoneSample, PhaseCellObs, PhasePeakCandidate,
    RoiPriority, SizeDistanceBackup, Stage3FusionConfig, TrackStatus,
};

/// Exact Krasnosel'skii-Pokrovskii backlash-deadband plant (supports both `0`-origin and
/// signed `infinity_pos_steps` actuator coordinates, e.g. `RICOH_GR4` `-130`).
struct BacklashPlant {
    cmd: i32,
    dir: MotorDir,
    opt_steps: f64,
    ups: f64,
    lash: f64,
    inf: i32,
}

impl BacklashPlant {
    fn at_z(profile: &CameraProfile, z_um: f64, signed_coords: bool) -> Self {
        let ups = profile.nominal_um_per_step();
        let lash = profile.lens.actuator.backlash_steps.max(0.0);
        let inf = if signed_coords {
            profile.lens.actuator.infinity_pos_steps
        } else {
            0
        };
        let cmd = inf + (z_um / ups).round() as i32;
        Self {
            cmd,
            dir: MotorDir::Near,
            opt_steps: f64::from(cmd),
            ups,
            lash,
            inf,
        }
    }

    fn cmd_pulse(&self) -> i32 {
        self.cmd
    }

    fn dir(&self) -> MotorDir {
        self.dir
    }

    fn opt_z_um(&self) -> f64 {
        ((self.opt_steps - f64::from(self.inf)) * self.ups).max(0.0)
    }

    fn step_leg(&mut self, target: i32) {
        if target > self.cmd {
            self.dir = MotorDir::Near;
        } else if target < self.cmd {
            self.dir = MotorDir::Far;
        }
        self.cmd = target;
        let c = f64::from(target);
        // Near flank seated at `opt == cmd`; Far flank seated at `opt == cmd + lash`.
        self.opt_steps = self.opt_steps.clamp(c, c + self.lash);
    }

    fn move_to(&mut self, via: Option<i32>, target: i32) {
        if let Some(vp) = via {
            self.step_leg(vp);
        }
        self.step_leg(target);
    }

    fn apply(&mut self, cmd: AfCommand) -> bool {
        let prev = self.cmd;
        match cmd {
            AfCommand::MoveTo { target_pulse, .. }
            | AfCommand::MoveAndFinish {
                via_pulse: None,
                target_pulse,
                ..
            } => {
                if target_pulse == prev {
                    return false;
                }
                self.move_to(None, target_pulse);
                true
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
                let moved = target_pulse != prev || via_pulse != prev;
                self.move_to(Some(via_pulse), target_pulse);
                moved
            }
            AfCommand::Capture { .. } | AfCommand::Finish(_) => false,
        }
    }
}

fn idle_afc_input(
    timestamp_ms: f64,
    commanded_pulse: i32,
    motor_dir: MotorDir,
    aperture_f: f64,
    track_status: TrackStatus,
    track_id: u32,
) -> AfcFrameInput {
    AfcFrameInput {
        timestamp_ms,
        commanded_pulse,
        motor_dir,
        aperture_f,
        shutter_release_lag_ms: 48.0,
        macro_mode: false,
        track_status,
        track_id,
        gyro_rad_s: [0.0, 0.0],
        whip_pan: false,
        optical: None,
    }
}

fn apply_afc_cmd(cmd: AfCommand, pulse: &mut i32, dir: &mut MotorDir) -> bool {
    match cmd {
        AfCommand::MoveTo { target_pulse, .. }
        | AfCommand::MoveAndFinish {
            via_pulse: None,
            target_pulse,
            ..
        } => {
            if target_pulse == *pulse {
                return false;
            }
            *dir = if target_pulse >= *pulse {
                MotorDir::Near
            } else {
                MotorDir::Far
            };
            *pulse = target_pulse;
            true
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
            *dir = if target_pulse >= via_pulse {
                MotorDir::Near
            } else {
                MotorDir::Far
            };
            let moved = target_pulse != *pulse || via_pulse != *pulse;
            *pulse = target_pulse;
            moved
        }
        AfCommand::Capture { .. } | AfCommand::Finish(_) => false,
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Standard-normal draw via Box-Muller (deterministic across x86_64 and ARMv7).
    fn next_gauss(&mut self) -> f64 {
        let u1 = self.next_unit().clamp(1e-12, 1.0 - 1e-12);
        let u2 = self.next_unit();
        (-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * u2).cos()
    }
}

/// (i) A6: 100-seed pure z-independent white-noise flat wall/sky on `CooperativeOpticalFuser`
/// (including spatially correlated floor fluctuation AND active `next_contrast_bracket_z`
/// probing) -> `0/100` false `has_optical_support`, `0/100` false `lock_permitted`, `0`
/// multi-cycle ping-pong, and dead-still hold after a minimal bounded probe.
#[test]
fn a6_flat_wall_100_seeds_zero_false_optical_support_and_zero_ping_pong() {
    let profile = &RICOH_GR4;
    let ap = profile.lens.min_f_number;
    let r_crit = profile.lens.critical_half_dof_um(ap);
    let ups = profile.lens.image_plane_um_per_step;
    let stroke = profile.lens.normal_stroke_um();
    let mask = MaskWeights::fine_16x16([255u8; 256], [0u8; 256]);

    // Case 1: Spatially correlated read-noise / fixed-pattern floor bias (zero scene texture).
    let mut false_support_seeds = 0u32;
    let mut false_lock_seeds = 0u32;
    for seed in 0..100u64 {
        let mut rng = SplitMix64::new(0xCAFE_0000 ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut fuser = CooperativeOpticalFuser::new(profile, Stage3FusionConfig::default());
        fuser.reset_episode(0.0, stroke);
        let start_z = 297.0_f64;
        let mut cur_z = start_z;
        let mut min_z = start_z;
        let mut max_z = start_z;
        let mut had_support = false;
        let mut had_lock = false;
        let mut prev_sign = 0i8;
        let mut reversals = 0u32;
        let mut late_moves = 0u32;

        for k in 0..40u64 {
            let g_hi = rng.next_gauss();
            let g_lo = rng.next_gauss();
            let mut cells = [ContrastCellObs {
                fv_hi_h: 0.0,
                fv_hi_v: 0.0,
                fv_lo_h: 0.0,
                fv_lo_v: 0.0,
                noise_floor_hi: 18.0,
                noise_floor_lo: 14.0,
                luma: 0.47,
                clipped_fraction: 0.0,
            }; 256];
            for c in &mut cells {
                let fh = (46.0 + 18.0 * (0.85 * g_hi + 0.52 * rng.next_gauss())).max(1.0);
                let fl = (36.0 + 14.0 * (0.85 * g_lo + 0.52 * rng.next_gauss())).max(1.0);
                c.fv_hi_h = 0.5 * fh;
                c.fv_hi_v = 0.5 * fh;
                c.fv_lo_h = 0.5 * fl;
                c.fv_lo_v = 0.5 * fl;
            }
            let mut inp = CooperativeFusionInput::empty(k as f64 * 16.67, cur_z, ap);
            inp.track_status = TrackStatus::Locked;
            inp.track_id = 2;
            inp.masked_contrast = Some((&mask, &cells));
            inp.ev = 9.0;
            let out = fuser.fuse_frame(&inp);
            if out.has_optical_support {
                had_support = true;
            }
            if out.lock_permitted {
                had_lock = true;
            }
            let next_z = if out.has_estimate {
                out.command_z_um
            } else {
                fuser.next_contrast_bracket_z(cur_z, r_crit, ups, 1.0)
            };
            let dz = next_z - cur_z;
            let s = if dz > 1.0 {
                1
            } else if dz < -1.0 {
                -1
            } else {
                0
            };
            if s != 0 && prev_sign != 0 && s != prev_sign {
                reversals += 1;
            }
            if s != 0 {
                prev_sign = s;
                if k >= 6 {
                    late_moves += 1;
                }
            }
            cur_z = next_z;
            min_z = min_z.min(cur_z);
            max_z = max_z.max(cur_z);
        }
        if had_support {
            false_support_seeds += 1;
        }
        if had_lock {
            false_lock_seeds += 1;
        }
        assert!(
            reversals <= 1,
            "seed {seed}: flat-wall bracket ping-ponged ({reversals} reversals)"
        );
        assert_eq!(
            late_moves, 0,
            "seed {seed}: flat-wall bracket failed to hold dead-still after probe ({late_moves} late moves)"
        );
        assert!(
            max_z - min_z <= 12.0 * r_crit,
            "seed {seed}: excessive flat-wall bracket excursion {:.1} um",
            max_z - min_z
        );
        assert!(
            fuser.low_contrast_abstain(),
            "seed {seed}: flat wall must latch clean low_contrast_abstain"
        );
        if seed == 0 {
            // Re-panning onto real textured target immediately clears flat-hold abstention.
            let sharp = [ContrastCellObs {
                fv_hi_h: 260.0,
                fv_hi_v: 260.0,
                fv_lo_h: 180.0,
                fv_lo_v: 180.0,
                noise_floor_hi: 18.0,
                noise_floor_lo: 14.0,
                luma: 0.47,
                clipped_fraction: 0.0,
            }; 256];
            let mut wake = CooperativeFusionInput::empty(700.0, cur_z, ap);
            wake.track_status = TrackStatus::Locked;
            wake.track_id = 2;
            wake.masked_contrast = Some((&mask, &sharp));
            wake.ev = 9.0;
            let _ = fuser.fuse_frame(&wake);
            assert!(
                !fuser.low_contrast_abstain(),
                "low_contrast_abstain must clear when real scene texture appears"
            );
        }
    }
    assert_eq!(
        false_support_seeds, 0,
        "expected 0/100 false has_optical_support on flat wall, got {false_support_seeds}/100"
    );
    assert_eq!(
        false_lock_seeds, 0,
        "expected 0/100 false lock_permitted on flat wall, got {false_lock_seeds}/100"
    );
}

/// (iii) A5: `12.5 m` phase-blind background tap with misleading `1.5 m` borrowed inner phase ->
/// `0` premature false green lock at `1.5 m`, recovers cleanly via local contrast to `12.5 m`.
#[test]
fn a5_misleading_borrowed_inner_phase_never_false_locks_and_recovers_to_12m5() {
    let profile = &RICOH_GR4;
    let ap = profile.lens.min_f_number;
    let r_crit = profile.lens.critical_half_dof_um(ap);
    let r_std = profile.lens.half_dof_um(ap, profile.lens.coc_standard_um);
    let ups = profile.lens.image_plane_um_per_step;
    let stroke = profile.lens.normal_stroke_um();
    let mask = MaskWeights::fine_16x16([220u8; 256], [0u8; 256]);
    let z_bg = profile.lens.extension_um(12.5);
    let z_fg = profile.lens.extension_um(1.5);

    for &start_m in &[3.0_f64, 1.5, 0.9, 10.0] {
        let mut fuser = CooperativeOpticalFuser::new(profile, Stage3FusionConfig::balanced());
        fuser.reset_episode(0.0, stroke);
        let mut cur_z = profile.lens.extension_um(start_m);
        let mut locked_z = None;

        for f in 0..16u32 {
            let dz = z_bg - cur_z;
            let g_hi = (-0.5 * (dz / 42.0).powi(2)).exp();
            let g_lo = (-0.5 * (dz / 165.0).powi(2)).exp();
            let cells =
                [ContrastCellObs::isotropic(34.0 * g_hi + 1.2, 38.0 * g_lo + 1.2, 0.5, 1.2); 256];
            let anchors = [CrossZonePhaseAnchor::new(
                z_fg - cur_z,
                8.0,
                0.88,
                1.0,
                0.12,
            )];
            let mut inp = CooperativeFusionInput::empty(f64::from(f) * 16.67, cur_z, ap);
            inp.track_status = TrackStatus::Locked;
            inp.track_id = 7;
            inp.masked_contrast = Some((&mask, &cells));
            inp.cross_zone_anchors = &anchors;
            let fo = fuser.fuse_frame(&inp);
            assert!(
                !(fo.lock_permitted && (fo.target_z_um - z_fg).abs() < 2.0 * r_std),
                "start={start_m}m frame={f}: premature false green lock near 1.5m fg ({:.1} um vs fg={z_fg:.1} um, src={:?})",
                fo.target_z_um,
                fo.source
            );
            if fo.lock_permitted {
                locked_z = Some((fo.target_z_um, fo.source));
                break;
            }
            let next_z = if fo.has_estimate
                && (fo.command_z_um - cur_z).abs() >= (0.65 * r_crit).max(ups)
                && !(fo.source == FusionSource::MaskedDfd
                    && fuser.cdaf_pose_count() >= 2
                    && (fo.command_z_um - cur_z).abs() <= 4.5 * r_crit)
            {
                fo.command_z_um
            } else {
                let dir = fo.dfd.map_or(-1.0, |d| f64::from(d.direction_sign));
                fuser.next_contrast_bracket_z(cur_z, r_crit, ups, dir)
            };
            cur_z = next_z.clamp(0.0, stroke);
        }
        let (lz, src) = locked_z.unwrap_or_else(|| {
            panic!("start={start_m}m: failed to recover local-contrast lock on 12.5m bg")
        });
        assert_eq!(src, FusionSource::MaskedContrastPeak);
        assert!(
            (lz - z_bg).abs() <= r_std,
            "start={start_m}m: locked {:.1} um far from 12.5m bg {z_bg:.1} um (r_std={r_std:.1})",
            lz
        );
    }
}

/// (iv/v) A8: `BayesAfController` CDAF-only taps must not prematurely abort on frame 4/5 and
/// flat noise-only sky must abort cleanly without a `2,798 µm` full-stroke rack.
#[test]
fn a8_bayes_cdaf_only_no_premature_abort_and_bounded_flat_sky_probe() {
    let profile = &RICOH_GR4;
    let ap = profile.lens.min_f_number;
    let ups = profile.nominal_um_per_step();
    let r_std = profile.lens.half_dof_um(ap, profile.lens.coc_standard_um);

    // 1. Textured outer-37% CDAF-only taps across 10 depths from infinity to close macro — tested
    //    BOTH with zero background pedestal (`fh = nf + ...`) AND with a modest pedestal (`+12/+27`)
    //    so neither narrow Gaussian tails at `1,800/3,200 um` nor flat far-tail offsets abort early.
    let depths = [
        10.0_f64, 26.8, 60.0, 120.0, 160.9, 250.0, 450.0, 900.0, 1800.0, 3200.0,
    ];
    for &(ped_hi, ped_lo) in &[(0.0_f64, 0.0_f64), (12.0, 27.0)] {
        for &true_z in &depths {
            let mut ctrl = BayesAfController::new(profile, BayesAfConfig::default());
            let mut ctx = ControllerContext::new(profile)
                .with_aperture(ap)
                .with_operating_mode(OperatingMode::Balanced);
            ctx.macro_mode = true_z > profile.lens.normal_stroke_um();
            AfController::reset(&mut ctrl, &ctx);
            let mut pulse = 29i32;
            let mut dir = MotorDir::Near;
            let mut st = AfStatus::Failed;
            for f in 0..40u32 {
                let z = (f64::from(pulse) * ups).max(0.0);
                let dz = z - true_z;
                let fh = 28.0 + ped_hi + 3600.0 * (-0.5 * (dz / 52.0).powi(2)).exp();
                let fl = 28.0 + ped_lo + 4200.0 * (-0.5 * (dz / 130.0).powi(2)).exp();
                let obs = AfObservation {
                    timestamp_ms: f64::from(f) * 16.67,
                    commanded_pulse: pulse,
                    motor_dir: dir,
                    roi_norm: [0.08, 0.10],
                    pdaf_zones: Vec::new(),
                    cdaf: CdafSample {
                        fv_hi: fh,
                        fv_lo: fl,
                        luma: 130.0,
                        noise_floor_est: 28.0,
                        detail: None,
                    },
                    ev: 11.0,
                    iso: 100,
                    exposure_us: 4_000,
                    frame_dt_ms: 16.67,
                    coadded_frames: 1,
                    gyro_rad_s: [0.0, 0.0],
                    aperture_f: ap,
                    subject_hint: None,
                };
                match AfController::step(&mut ctrl, &obs) {
                    AfCommand::MoveTo { target_pulse, .. } => {
                        dir = if target_pulse >= pulse {
                            MotorDir::Near
                        } else {
                            MotorDir::Far
                        };
                        pulse = target_pulse;
                    }
                    AfCommand::MoveVia {
                        via_pulse,
                        target_pulse,
                        ..
                    } => {
                        dir = if target_pulse >= via_pulse {
                            MotorDir::Near
                        } else {
                            MotorDir::Far
                        };
                        pulse = target_pulse;
                    }
                    AfCommand::MoveAndFinish {
                        target_pulse,
                        status,
                        ..
                    } => {
                        pulse = target_pulse;
                        st = status;
                        break;
                    }
                    AfCommand::Finish(s) => {
                        st = s;
                        break;
                    }
                    AfCommand::Capture { .. } => {}
                }
            }
            let end_z = (f64::from(pulse) * ups).max(0.0);
            assert_eq!(
                st,
                AfStatus::Locked,
                "true_z={true_z:.1} um (ped={ped_hi:.0}/{ped_lo:.0}): premature abort ({st:?}) at end_z={end_z:.1} um"
            );
            assert!(
                (end_z - true_z).abs() <= r_std,
                "true_z={true_z:.1} um (ped={ped_hi:.0}/{ped_lo:.0}): inaccurate CDAF lock end_z={end_z:.1} um (err={:+.1} um)",
                end_z - true_z
            );
        }
    }

    // 2. 100-seed flat noise-only sky -> honest SnapFallback, 0 false locks, bounded probe (<< 2,798 um).
    for seed in 0..100u64 {
        let mut rng = SplitMix64::new(0x51C7_0000 ^ seed.wrapping_mul(0xD1B5_4A32_D192_ED03));
        let mut ctrl = BayesAfController::for_mode(profile, OperatingMode::Balanced);
        let mut ctx = ControllerContext::new(profile)
            .with_aperture(ap)
            .with_operating_mode(OperatingMode::Balanced);
        ctx.macro_mode = false;
        AfController::reset(&mut ctrl, &ctx);
        let mut pulse = (profile.lens.extension_um(2.5) / ups).round() as i32;
        let mut dir = MotorDir::Near;
        let start_z = f64::from(pulse) * ups;
        let mut min_z = start_z;
        let mut max_z = start_z;
        let mut terminal = None;
        for f in 0..40u32 {
            let z = f64::from(pulse) * ups;
            min_z = min_z.min(z);
            max_z = max_z.max(z);
            let nf = 1.5;
            let fv = (nf + 0.18 * rng.next_gauss()).max(0.2);
            let obs = AfObservation {
                timestamp_ms: f64::from(f) * 16.67,
                commanded_pulse: pulse,
                motor_dir: dir,
                roi_norm: [0.15, 0.15],
                pdaf_zones: Vec::new(),
                cdaf: CdafSample {
                    fv_hi: fv,
                    fv_lo: fv * 0.9,
                    luma: 0.55,
                    noise_floor_est: nf,
                    detail: Some(CdafDetail {
                        fv_hi_h: fv * 0.5,
                        fv_hi_v: fv * 0.5,
                        fv_lo_h: fv * 0.45,
                        fv_lo_v: fv * 0.45,
                        noise_floor_lo_est: nf * 0.85,
                        noise_sd_hi_est: nf * 0.25,
                        noise_sd_lo_est: nf * 0.22,
                        tile_fv_hi: [fv; 9],
                        tile_fv_lo: [fv * 0.9; 9],
                        tile_noise_floor: [nf; 9],
                        tile_clipped_frac: [0.0; 9],
                        luma_p99: 0.6,
                        noise_sigma_est: 0.01,
                        clipped_fraction: 0.0,
                    }),
                },
                ev: 10.0,
                iso: 100,
                exposure_us: 8_000,
                frame_dt_ms: 16.67,
                coadded_frames: 1,
                gyro_rad_s: [0.0, 0.0],
                aperture_f: ap,
                subject_hint: None,
            };
            match AfController::step(&mut ctrl, &obs) {
                AfCommand::MoveTo { target_pulse, .. }
                | AfCommand::MoveVia { target_pulse, .. } => {
                    dir = if target_pulse >= pulse {
                        MotorDir::Near
                    } else {
                        MotorDir::Far
                    };
                    pulse = target_pulse;
                }
                AfCommand::MoveAndFinish {
                    target_pulse,
                    status,
                    ..
                } => {
                    pulse = target_pulse;
                    let z2 = f64::from(pulse) * ups;
                    min_z = min_z.min(z2);
                    max_z = max_z.max(z2);
                    terminal = Some(status);
                    break;
                }
                AfCommand::Finish(s) => {
                    terminal = Some(s);
                    break;
                }
                AfCommand::Capture { .. } => {}
            }
        }
        assert_eq!(
            terminal,
            Some(AfStatus::SnapFallback),
            "seed {seed}: flat noise sky must abstain via SnapFallback, got {terminal:?}"
        );
        assert!(
            max_z - min_z <= 650.0,
            "seed {seed}: flat noise sky racked {:.1} um (must be bounded << 2,798 um)",
            max_z - min_z
        );
    }

    // 3. CDAF-only compact (`REF_COMPACT_CDAF`) also converges across depth range without premature abort.
    let cdaf_cam = &REF_COMPACT_CDAF;
    let cdaf_ap = cdaf_cam.lens.min_f_number;
    let cdaf_ups = cdaf_cam.nominal_um_per_step();
    let cdaf_r_std = 1.875 * cdaf_cam.lens.critical_half_dof_um(cdaf_ap);
    for &dist_m in &[12.5_f64, 2.5, 0.9, 0.45] {
        let true_z = cdaf_cam.lens.extension_um(dist_m);
        let mut ctrl = BayesAfController::for_mode(cdaf_cam, OperatingMode::Balanced)
            .with_roi_priority(RoiPriority::SpotTap);
        let ctx = ControllerContext::new(cdaf_cam)
            .with_aperture(cdaf_ap)
            .with_operating_mode(OperatingMode::Balanced);
        AfController::reset(&mut ctrl, &ctx);
        assert_eq!(ctrl.roi_priority(), RoiPriority::SpotTap);
        let mut pulse = (cdaf_cam.lens.extension_um(1.6) / cdaf_ups).round() as i32;
        let mut dir = MotorDir::Near;
        let mut st = AfStatus::Failed;
        for f in 0..28u32 {
            let z = (f64::from(pulse) * cdaf_ups).max(0.0);
            let dz = z - true_z;
            let nf = 1.2;
            let fh = nf + 420.0 * (-0.5 * (dz / 36.0).powi(2)).exp();
            let fl = nf * 0.9 + 290.0 * (-0.5 * (dz / 135.0).powi(2)).exp();
            let obs = AfObservation {
                timestamp_ms: f64::from(f) * 16.67,
                commanded_pulse: pulse,
                motor_dir: dir,
                roi_norm: [0.5, 0.5],
                pdaf_zones: Vec::new(),
                cdaf: CdafSample {
                    fv_hi: fh,
                    fv_lo: fl,
                    luma: 0.45,
                    noise_floor_est: nf,
                    detail: None,
                },
                ev: 9.0,
                iso: 100,
                exposure_us: 8_000,
                frame_dt_ms: 16.67,
                coadded_frames: 1,
                gyro_rad_s: [0.0, 0.0],
                aperture_f: cdaf_ap,
                subject_hint: None,
            };
            match AfController::step(&mut ctrl, &obs) {
                AfCommand::MoveTo { target_pulse, .. } => {
                    dir = if target_pulse >= pulse {
                        MotorDir::Near
                    } else {
                        MotorDir::Far
                    };
                    pulse = target_pulse;
                }
                AfCommand::MoveVia {
                    via_pulse,
                    target_pulse,
                    ..
                } => {
                    dir = if target_pulse >= via_pulse {
                        MotorDir::Near
                    } else {
                        MotorDir::Far
                    };
                    pulse = target_pulse;
                }
                AfCommand::MoveAndFinish {
                    target_pulse,
                    status,
                    ..
                } => {
                    pulse = target_pulse;
                    st = status;
                    break;
                }
                AfCommand::Finish(s) => {
                    st = s;
                    break;
                }
                AfCommand::Capture { .. } => {}
            }
        }
        let end_z = (f64::from(pulse) * cdaf_ups).max(0.0);
        assert_eq!(
            st,
            AfStatus::Locked,
            "REF_COMPACT_CDAF d={dist_m}m got {st:?}"
        );
        assert!(
            (end_z - true_z).abs() <= cdaf_r_std,
            "REF_COMPACT_CDAF d={dist_m}m err={:+.1} um (r_std={cdaf_r_std:.1})",
            end_z - true_z
        );
    }
}

/// (ii) A6 + A8: 7/9 `12.5 m` background tap with 2/9 higher-contrast `1.1 m` foreground corner
/// tiles (plus 16×16 depth-boundary tap and peripheral-contrast intrusion):
/// - `BayesAfController` with `RoiPriority::SpotTap` (both `AfController` and `FrameAfController`)
///   locks sharply on the tapped `12.5 m` center target (`0` hijack to `1.1 m` foreground).
/// - Default `RoiPriority::AutoArea` keeps foreground subject preference 100% bit-for-bit identical.
/// - `CooperativeOpticalFuser::with_user_tap(Some([0.5, 0.5]))` and centered masked reducers lock
///   sharply on `12.5 m` across both phase-assisted and pure-contrast depth-boundary taps.
#[test]
fn a6_a8_background_tap_7_of_9_with_2_fg_edge_tiles_and_autoarea_byte_identity() {
    let build_7bg_2fg_obs =
        |step: u32, pulse: i32, dir: MotorDir, ups: f64, ap: f64, z_bg: f64, z_fg: f64| {
            let cur_z = (f64::from(pulse) * ups).max(0.0);
            // 7/9 tiles (including center tile 4 and all 4 cardinals) on `12.5 m` background;
            // 2 corner tiles (0 and 8) on higher-contrast `1.1 m` foreground intrusion.
            let is_fg = |idx: usize| idx == 0 || idx == 8;
            let mut zones = Vec::with_capacity(9);
            let mut tile_hi = [0.0_f64; 9];
            let mut tile_lo = [0.0_f64; 9];
            let nf = 1.5_f64;
            for i in 0..9usize {
                let (zt, amp, contrast, pkr) = if is_fg(i) {
                    (z_fg, 920.0, 28.0, 2.7)
                } else {
                    (z_bg, 420.0, 16.0, 2.2)
                };
                let dz = cur_z - zt;
                tile_hi[i] = nf + amp * (-0.5 * (dz / 30.0).powi(2)).exp();
                tile_lo[i] = nf * 0.85 + (0.68 * amp) * (-0.5 * (dz / 110.0).powi(2)).exp();
                zones.push(PdafZoneSample {
                    zone_id: i as u8,
                    in_pdaf_region: true,
                    phase_defocus_um: zt - cur_z,
                    confidence: if is_fg(i) { 0.90 } else { 0.82 },
                    contrast_l: contrast,
                    contrast_r: contrast * 0.98,
                    sigma_um: if is_fg(i) { 6.0 } else { 7.5 },
                    pkr,
                    hv_ratio: 0.72,
                    clipped_fraction: 0.0,
                    roi_weight: 1.0,
                });
            }
            let mean_hi = tile_hi.iter().sum::<f64>() / 9.0;
            let mean_lo = tile_lo.iter().sum::<f64>() / 9.0;
            AfObservation {
                timestamp_ms: f64::from(step) * 16.67,
                commanded_pulse: pulse,
                motor_dir: dir,
                roi_norm: [0.5, 0.5],
                pdaf_zones: zones,
                cdaf: CdafSample {
                    fv_hi: mean_hi,
                    fv_lo: mean_lo,
                    luma: 0.44,
                    noise_floor_est: nf,
                    detail: Some(CdafDetail {
                        fv_hi_h: 0.5 * mean_hi,
                        fv_hi_v: 0.5 * mean_hi,
                        fv_lo_h: 0.5 * mean_lo,
                        fv_lo_v: 0.5 * mean_lo,
                        noise_floor_lo_est: nf * 0.85,
                        noise_sd_hi_est: 0.25,
                        noise_sd_lo_est: 0.22,
                        tile_fv_hi: tile_hi,
                        tile_fv_lo: tile_lo,
                        tile_noise_floor: [nf; 9],
                        tile_clipped_frac: [0.0; 9],
                        luma_p99: 0.62,
                        noise_sigma_est: 0.01,
                        clipped_fraction: 0.0,
                    }),
                },
                ev: 9.5,
                iso: 100,
                exposure_us: 8_000,
                frame_dt_ms: 16.67,
                coadded_frames: 1,
                gyro_rad_s: [0.0, 0.0],
                aperture_f: ap,
                subject_hint: None,
            }
        };

    // 1. `AfController` across PDAF bodies (`RICOH_GR4`, `FUJI_X100VI`, `REF_FF_DUALPIXEL`).
    for profile in [&RICOH_GR4, &FUJI_X100VI, &REF_FF_DUALPIXEL] {
        let ap = profile.lens.min_f_number;
        let ups = profile.nominal_um_per_step();
        let r_std = 1.875 * profile.lens.critical_half_dof_um(ap);
        let z_bg = profile.lens.extension_um(12.5);
        let z_fg = profile.lens.extension_um(1.1);
        let start_pulse = (profile.lens.extension_um(2.2) / ups).round() as i32;

        // SpotTap -> locks onto `12.5 m` background (`z_bg`).
        let mut spot = BayesAfController::for_mode(profile, OperatingMode::Balanced)
            .with_roi_priority(RoiPriority::SpotTap);
        let ctx = ControllerContext::new(profile)
            .with_aperture(ap)
            .with_operating_mode(OperatingMode::Balanced);
        AfController::reset(&mut spot, &ctx);
        assert_eq!(spot.roi_priority(), RoiPriority::SpotTap);
        let mut p = start_pulse;
        let mut d = MotorDir::Near;
        let mut st = AfStatus::Failed;
        for step in 0..16u32 {
            let obs = build_7bg_2fg_obs(step, p, d, ups, ap, z_bg, z_fg);
            match AfController::step(&mut spot, &obs) {
                AfCommand::MoveTo { target_pulse, .. } => {
                    d = if target_pulse >= p {
                        MotorDir::Near
                    } else {
                        MotorDir::Far
                    };
                    p = target_pulse;
                }
                AfCommand::MoveVia {
                    via_pulse,
                    target_pulse,
                    ..
                } => {
                    d = if target_pulse >= via_pulse {
                        MotorDir::Near
                    } else {
                        MotorDir::Far
                    };
                    p = target_pulse;
                }
                AfCommand::MoveAndFinish {
                    target_pulse,
                    status,
                    ..
                } => {
                    p = target_pulse;
                    st = status;
                    break;
                }
                AfCommand::Finish(s) => {
                    st = s;
                    break;
                }
                AfCommand::Capture { .. } => {}
            }
        }
        let spot_z = f64::from(p) * ups;
        assert_eq!(
            st,
            AfStatus::Locked,
            "{}: SpotTap status {st:?}",
            profile.id.as_str()
        );
        assert!(
            (spot_z - z_bg).abs() <= r_std,
            "{}: SpotTap hijacked to {spot_z:.1} um (expected 12.5m z_bg={z_bg:.1} um, z_fg={z_fg:.1} um)",
            profile.id.as_str()
        );

        // Default `AutoArea` -> bit-identical to explicit `AutoArea` AND preserves foreground lock.
        let mut def = BayesAfController::for_mode(profile, OperatingMode::Balanced);
        let mut auto = BayesAfController::for_mode(profile, OperatingMode::Balanced);
        auto.set_roi_priority(RoiPriority::SpotTap);
        auto.set_roi_priority(RoiPriority::AutoArea);
        assert_eq!(def.roi_priority(), RoiPriority::AutoArea);
        AfController::reset(&mut def, &ctx);
        AfController::reset(&mut auto, &ctx);
        let mut pa = start_pulse;
        let mut da = MotorDir::Near;
        for step in 0..16u32 {
            let obs = build_7bg_2fg_obs(step, pa, da, ups, ap, z_bg, z_fg);
            let c1 = AfController::step(&mut def, &obs);
            let c2 = AfController::step(&mut auto, &obs);
            assert_eq!(
                c1, c2,
                "default vs AutoArea command mismatch at step {step}"
            );
            let s1 = def.posterior_summary();
            let s2 = auto.posterior_summary();
            assert_eq!(s1.map_um.to_bits(), s2.map_um.to_bits());
            assert_eq!(s1.peak_llr_nats.to_bits(), s2.peak_llr_nats.to_bits());
            match c1 {
                AfCommand::MoveTo { target_pulse, .. } => {
                    da = if target_pulse >= pa {
                        MotorDir::Near
                    } else {
                        MotorDir::Far
                    };
                    pa = target_pulse;
                }
                AfCommand::MoveVia {
                    via_pulse,
                    target_pulse,
                    ..
                } => {
                    da = if target_pulse >= via_pulse {
                        MotorDir::Near
                    } else {
                        MotorDir::Far
                    };
                    pa = target_pulse;
                }
                AfCommand::MoveAndFinish { target_pulse, .. } => {
                    pa = target_pulse;
                    break;
                }
                AfCommand::Finish(_) => break,
                AfCommand::Capture { .. } => {}
            }
        }
        let auto_z = f64::from(pa) * ups;
        assert!(
            (auto_z - z_fg).abs() <= r_std,
            "{}: default AutoArea lost foreground subject preference (got {auto_z:.1} um vs z_fg={z_fg:.1} um)",
            profile.id.as_str()
        );
    }

    // 2. `FrameAfController` (`RICOH_GR4`) with `SpotTap` on 7/9 `12.5 m` + 2/9 `1.1 m` tiles,
    //    AND CDAF-only (0 PDAF zones) with peripheral high-contrast `1.1 m` corner tiles.
    let gr4 = &RICOH_GR4;
    let ap = gr4.lens.min_f_number;
    let ups = gr4.lens.image_plane_um_per_step;
    let r_std = 1.875 * gr4.lens.critical_half_dof_um(ap);
    let z_bg = gr4.lens.extension_um(12.5);
    let z_fg = gr4.lens.extension_um(1.1);
    for use_pdaf in [true, false] {
        let mut fctrl =
            BayesAfController::for_profile_alpha(gr4, 0.55).with_roi_priority(RoiPriority::SpotTap);
        let fctx = FrameControllerContext::wide_open(gr4);
        let use_signed = fctx.inf_pulse != 0;
        FrameAfController::reset(&mut fctrl, &fctx);
        let mut plant = BacklashPlant::at_z(gr4, gr4.lens.extension_um(2.2), use_signed);
        let mut st = AfStatus::Failed;
        for step in 0..32u32 {
            let opt_p = (plant.opt_z_um() / ups).round() as i32;
            let mut obs = build_7bg_2fg_obs(step, opt_p, plant.dir(), ups, ap, z_bg, z_fg);
            obs.commanded_pulse = plant.cmd_pulse();
            if !use_pdaf {
                for z in &mut obs.pdaf_zones {
                    z.in_pdaf_region = false;
                }
                obs.roi_norm = [0.04, 0.04];
                obs.timestamp_ms = f64::from(step) * 5.0;
                obs.frame_dt_ms = 5.0;
            }
            let fobs = AfFrameObs {
                obs,
                sensor_mode: default_caf_mode(9.5, ap).mode,
                svr: 0,
                pdaf_enabled: true,
                is_pre_s1_cached: false,
                frame_age_ms: 4.0,
                af_aperture_f: ap,
                shooting_aperture_f: ap,
                in_motion_blur_um: 0.0,
                lens_velocity_pps: 0.0,
                caf_gain_q13: [8192; 4],
                corr_curve: None,
                zaf_profile: None,
                zaf_raw: None,
                subject_prior: None,
            };
            let cmd = if step == 0 {
                FrameAfController::on_s1(&mut fctrl, Some(&fobs))
            } else {
                FrameAfController::step(&mut fctrl, &fobs)
            };
            match cmd {
                FrameAfCommand::MoveTo { target_pulse, .. }
                | FrameAfCommand::SwitchThenMove { target_pulse, .. } => {
                    plant.move_to(None, target_pulse);
                }
                FrameAfCommand::MoveVia {
                    via_pulse,
                    target_pulse,
                    ..
                } => {
                    plant.move_to(Some(via_pulse), target_pulse);
                }
                FrameAfCommand::MoveAndFinish {
                    via_pulse,
                    target_pulse,
                    status,
                    ..
                } => {
                    plant.move_to(via_pulse, target_pulse);
                    st = status;
                    break;
                }
                FrameAfCommand::Finish(s) => {
                    st = s;
                    break;
                }
                _ => {}
            }
        }
        let end_z = plant.opt_z_um();
        assert_eq!(
            st,
            AfStatus::Locked,
            "FrameAfController use_pdaf={use_pdaf} got {st:?} at end_z={end_z:.1} (z_bg={z_bg:.1}, z_fg={z_fg:.1})"
        );
        assert!(
            (end_z - z_bg).abs() <= r_std,
            "FrameAfController use_pdaf={use_pdaf}: SpotTap hijacked to {end_z:.1} um vs z_bg={z_bg:.1} um"
        );
    }

    // 3. `CooperativeOpticalFuser::with_user_tap` + centered 16×16 phase & contrast reducers on a
    //    depth-boundary tap (outer rim 2/9 = `1.1 m` high-contrast foreground, interior 7/9 = `12.5 m`).
    let cfg = Stage3FusionConfig::default();
    let mask = MaskWeights::fine_16x16([255u8; 256], [0u8; 256]);
    let is_rim_fg = |idx: usize| -> bool {
        let r = idx / 16;
        let c = idx % 16;
        (r < 4 && c < 7) || (r >= 12 && c >= 9) // 56 / 256 = 21.9% (~2/9) sharp fg corners
    };
    let cur0 = gr4.lens.extension_um(2.0);
    let mut pcells = [PhaseCellObs::new(0.0, 10.0, 0.0); 256];
    let empty_c = ContrastCellObs {
        fv_hi_h: 0.0,
        fv_hi_v: 0.0,
        fv_lo_h: 0.0,
        fv_lo_v: 0.0,
        noise_floor_hi: 2.0,
        noise_floor_lo: 1.6,
        luma: 0.45,
        clipped_fraction: 0.0,
    };
    let mut ccells = [empty_c; 256];
    for i in 0..256usize {
        let (zt, conf, sig, amp) = if is_rim_fg(i) {
            (z_fg, 0.95, 5.0, 950.0)
        } else {
            (z_bg, 0.80, 8.0, 360.0)
        };
        pcells[i] = PhaseCellObs {
            in_pdaf_region: true,
            defocus_um: zt - cur0,
            sigma_um: sig,
            confidence: conf,
            pkr: 2.3,
            hv_ratio: 0.72,
            clipped_fraction: 0.0,
        };
        let dz = z_fg - zt; // lens sitting right on the `1.1 m` foreground!
        let fh = 2.0 + amp * (-0.5 * (dz / 28.0).powi(2)).exp();
        let fl = 1.6 + 0.7 * amp * (-0.5 * (dz / 105.0).powi(2)).exp();
        ccells[i] = ContrastCellObs {
            fv_hi_h: 0.5 * fh,
            fv_hi_v: 0.5 * fh,
            fv_lo_h: 0.5 * fl,
            fv_lo_v: 0.5 * fl,
            noise_floor_hi: 2.0,
            noise_floor_lo: 1.6,
            luma: 0.45,
            clipped_fraction: 0.0,
        };
    }
    let pr = reduce_masked_phase_centered(&mask, &pcells, [0.5, 0.5], &cfg);
    assert!(pr.valid);
    assert!(
        ((cur0 + pr.defocus_um) - z_bg).abs() <= 6.0,
        "centered phase reducer pulled toward fg: est={:.1} vs z_bg={z_bg:.1}",
        cur0 + pr.defocus_um
    );
    let cr_at_fg = reduce_masked_contrast_centered(&mask, &ccells, [0.5, 0.5], &cfg);
    for (i, cell) in ccells.iter_mut().enumerate() {
        let (zt, amp) = if is_rim_fg(i) {
            (z_fg, 950.0)
        } else {
            (z_bg, 360.0)
        };
        let dz = z_bg - zt;
        let fh = 2.0 + amp * (-0.5 * (dz / 28.0).powi(2)).exp();
        let fl = 1.6 + 0.7 * amp * (-0.5 * (dz / 105.0).powi(2)).exp();
        cell.fv_hi_h = 0.5 * fh;
        cell.fv_hi_v = 0.5 * fh;
        cell.fv_lo_h = 0.5 * fl;
        cell.fv_lo_v = 0.5 * fl;
    }
    let cr_at_bg = reduce_masked_contrast_centered(&mask, &ccells, [0.5, 0.5], &cfg);
    assert!(
        cr_at_bg.fv_hi > 2.5 * cr_at_fg.fv_hi,
        "centered contrast reducer dominated by rim fg: bg_fv={:.1} vs fg_fv={:.1}",
        cr_at_bg.fv_hi,
        cr_at_fg.fv_hi
    );

    // Closed-loop `CooperativeOpticalFuser::with_user_tap(Some([0.5, 0.5]))` converges on `12.5 m`
    // in pure-contrast outer-zone depth-boundary tap (starting right next to `1.1 m`!).
    let mut fuser = CooperativeOpticalFuser::new(gr4, cfg).with_user_tap(Some([0.5, 0.5]));
    fuser.reset_episode(0.0, gr4.lens.normal_stroke_um());
    assert_eq!(fuser.user_tap(), Some([0.5, 0.5]));
    let r_crit = gr4.lens.critical_half_dof_um(ap);
    let mut cur_z = z_fg;
    let mut locked_bg = false;
    for k in 0..32u32 {
        let mut cells = [empty_c; 256];
        for (i, cell) in cells.iter_mut().enumerate() {
            let (zt, amp) = if is_rim_fg(i) {
                (z_fg, 950.0)
            } else {
                (z_bg, 420.0)
            };
            let dz = cur_z - zt;
            let fh = 2.0 + amp * (-0.5 * (dz / 28.0).powi(2)).exp();
            let fl = 1.6 + 0.7 * amp * (-0.5 * (dz / 110.0).powi(2)).exp();
            *cell = ContrastCellObs {
                fv_hi_h: 0.5 * fh,
                fv_hi_v: 0.5 * fh,
                fv_lo_h: 0.5 * fl,
                fv_lo_v: 0.5 * fl,
                noise_floor_hi: 2.0,
                noise_floor_lo: 1.6,
                luma: 0.45,
                clipped_fraction: 0.0,
            };
        }
        let mut inp = CooperativeFusionInput::empty(f64::from(k) * 16.67, cur_z, ap);
        inp.track_status = TrackStatus::Locked;
        inp.track_id = 11;
        inp.masked_contrast = Some((&mask, &cells));
        inp.ev = 9.5;
        let out = fuser.fuse_frame(&inp);
        assert!(
            !(out.lock_permitted && (out.target_z_um - z_fg).abs() < 80.0),
            "frame {k}: false green lock on 1.1m rim foreground ({:.1} um)",
            out.target_z_um
        );
        if out.lock_permitted && (out.target_z_um - z_bg).abs() <= r_std {
            locked_bg = true;
            cur_z = out.command_z_um;
            break;
        }
        cur_z = if out.has_estimate && (out.command_z_um - cur_z).abs() >= 0.85 * ups {
            out.command_z_um
        } else {
            fuser.next_contrast_bracket_z(cur_z, r_crit, ups, 1.0)
        };
    }
    assert!(
        locked_bg && (cur_z - z_bg).abs() <= r_std,
        "16x16 user-tap contrast loop failed to lock on 12.5m (locked={locked_bg}, cur_z={cur_z:.1}, z_bg={z_bg:.1})"
    );
}

/// (iv) A7: `ContinuousAfServo` with `0%` phase pixels (`optical == None`):
/// - `REF_COMPACT_CDAF` (pure CDAF compact): acquires from large defocus, locks inside DoF, and
///   holds dead-still (`0` wobble / `0` reversals) on noisy stationary target.
/// - `RICOH_GR4` phase-blind outer corner (verifying `infinity_pos_steps = -130` signed actuator
///   pulses!): locks on `12.5 m` and `0.9 m`, rejects misleading `1.5 m` borrowed inner phase
///   without false `is_in_focus`, AND smoothly tracks a slowly approaching subject (`2.6 -> 1.1 m`)
///   and a step target shift without phase.
/// - `FUJI_X100VI` pure 1D horizontal blinds (phase absent, vertical contrast only): acquires and
///   locks inside DoF with `0` stationary wobble.
/// - Periodic-stripe multi-peak disambiguation (`RICOH_GR3`): executes the 1-step disambiguation
///   probe without false lock and locks onto the true depth.
/// - 100-seed flat zero-texture wall (`optical == None`): `0/100` false `is_in_focus`, bounded
///   short probe, `0` hunting ping-pong, and dead-still hold; whip-pan & occlusion coast intact.
#[test]
fn a7_continuous_af_servo_zero_phase_acquisition_tracking_zero_wobble_and_flat_hold() {
    let eval_contrast = |cur_z: f64, true_z: f64, r_crit: f64, nf: f64, jitter: f64| {
        let dz = cur_z - true_z;
        let w_hi = (1.55 * r_crit).max(24.0);
        let w_lo = (4.8 * r_crit).max(95.0);
        let fh = (nf + 460.0 / (1.0 + 0.5 * (dz / w_hi).powi(2)) + jitter).max(0.2 * nf);
        let fl =
            (0.85 * nf + 320.0 / (1.0 + 0.5 * (dz / w_lo).powi(2)) + 0.7 * jitter).max(0.2 * nf);
        (fh, fl)
    };

    // 1. `REF_COMPACT_CDAF` static acquisition (`1.8 m` & `0.9 m`) + 40-frame noisy hold (0 wobble).
    {
        let cam = &REF_COMPACT_CDAF;
        let ap = cam.lens.min_f_number;
        let r_crit = cam.lens.critical_half_dof_um(ap);
        let r_std = 1.875 * cam.lens.critical_half_dof_um(ap);
        for &(target_m, start_m) in &[(1.8_f64, 0.75_f64), (0.9, 3.5)] {
            let true_z = cam.lens.extension_um(target_m);
            let mut rng = SplitMix64::new(0xA7C0_0001 ^ target_m.to_bits());
            let mut servo = ContinuousAfServo::new(cam, ContinuousAfConfig::default());
            let mut plant = BacklashPlant::at_z(cam, cam.lens.extension_um(start_m), true);
            let mut locked_frame = None;
            let mut hold_moves = 0u32;
            for f in 0..75u32 {
                let cur_z = plant.opt_z_um();
                let (fh, fl) = eval_contrast(cur_z, true_z, r_crit, 2.0, 0.35 * rng.next_gauss());
                let inp = idle_afc_input(
                    f64::from(f) * 16.67,
                    plant.cmd_pulse(),
                    plant.dir(),
                    ap,
                    TrackStatus::Locked,
                    1,
                );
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
            assert_eq!(plant.inf, cam.lens.actuator.infinity_pos_steps);
            assert!(
                locked_frame.is_some(),
                "REF_COMPACT_CDAF {target_m}m never reached is_in_focus (end_z={end_z:.1}, true_z={true_z:.1})"
            );
            assert!(
                (end_z - true_z).abs() <= r_std,
                "REF_COMPACT_CDAF {target_m}m err={:+.1} um > r_std={r_std:.1} um",
                end_z - true_z
            );
            assert_eq!(
                hold_moves, 0,
                "REF_COMPACT_CDAF {target_m}m stationary CDAF wobble ({hold_moves} moves after lock)"
            );
        }
    }

    // 2. `RICOH_GR4` (`infinity_pos_steps = -130`) phase-blind outer corner via coupled
    //    `CooperativeOpticalFuser` + `ContinuousAfServo::step_with_fusion`:
    //    (a) `12.5 m` tap with misleading `1.5 m` inner anchor -> 0 false green lock, locks `12.5 m`!
    //    (b) Slowly moving outer-corner subject (`2.6 m -> 1.15 m`) -> acquires & tracks in DoF!
    {
        let cam = &RICOH_GR4;
        assert_eq!(cam.lens.actuator.infinity_pos_steps, -130);
        let ap = cam.lens.min_f_number;
        let r_crit = cam.lens.critical_half_dof_um(ap);
        let r_std = 1.875 * cam.lens.critical_half_dof_um(ap);
        let mask = MaskWeights::fine_16x16([255u8; 256], [0u8; 256]);

        // (a) 12.5 m outer-corner tap + misleading 1.5 m borrowed anchor + signed `-130` pulses.
        let z_true = cam.lens.extension_um(12.5);
        let z_face = cam.lens.extension_um(1.5);
        let mut fuser = CooperativeOpticalFuser::new(cam, Stage3FusionConfig::default());
        fuser.reset_episode(0.0, cam.lens.normal_stroke_um());
        let mut servo = ContinuousAfServo::new(cam, ContinuousAfConfig::default());
        let mut plant = BacklashPlant::at_z(cam, cam.lens.extension_um(2.4), true);
        let mut in_focus_12m5 = false;
        for f in 0..45u32 {
            let t = f64::from(f) * 16.67;
            let cur_z = plant.opt_z_um();
            let (fh, fl) = eval_contrast(cur_z, z_true, r_crit, 2.5, 0.0);
            let cells = [ContrastCellObs {
                fv_hi_h: 0.5 * fh,
                fv_hi_v: 0.5 * fh,
                fv_lo_h: 0.5 * fl,
                fv_lo_v: 0.5 * fl,
                noise_floor_hi: 2.5,
                noise_floor_lo: 2.1,
                luma: 0.48,
                clipped_fraction: 0.0,
            }; 256];
            let anchors = [CrossZonePhaseAnchor {
                defocus_um: z_face - cur_z,
                sigma_um: 8.0,
                same_object_conf: 0.86,
                angular_offset_rad: 0.14,
                depth_ratio: 1.0,
            }];
            let mut finp = CooperativeFusionInput::empty(t, cur_z, ap);
            finp.track_status = TrackStatus::Locked;
            finp.track_id = 42;
            finp.masked_contrast = Some((&mask, &cells));
            finp.cross_zone_anchors = &anchors;
            finp.ev = 9.5;
            let fout = fuser.fuse_frame(&finp);
            let sinp = idle_afc_input(
                t,
                plant.cmd_pulse(),
                plant.dir(),
                ap,
                TrackStatus::Locked,
                42,
            );
            let sout = servo.step_with_fusion(&sinp, &fout);
            assert!(
                !(sout.is_in_focus && (cur_z - z_true).abs() > 1.5 * r_std),
                "frame {f}: false AF-C is_in_focus at cur_z={cur_z:.1} um (z_face={z_face:.1}, z_true={z_true:.1})"
            );
            if sout.is_in_focus && (cur_z - z_true).abs() <= r_std {
                in_focus_12m5 = true;
            }
            plant.apply(sout.command);
            assert!(
                plant.cmd_pulse() >= cam.lens.actuator.pos_min_steps
                    && plant.cmd_pulse() <= cam.lens.actuator.pos_max_steps,
                "pulse {} outside GR4 legal actuator bounds [{}, {}]",
                plant.cmd_pulse(),
                cam.lens.actuator.pos_min_steps,
                cam.lens.actuator.pos_max_steps
            );
        }
        let final_z = plant.opt_z_um();
        let pulse = plant.cmd_pulse();
        assert!(
            pulse < 0,
            "12.5m on GR4 must sit at negative signed pulse (got {pulse})"
        );
        assert!(
            in_focus_12m5 && (final_z - z_true).abs() <= r_std,
            "GR4 outer 12.5m AF-C failed (in_focus={in_focus_12m5}, final_z={final_z:.1}, z_true={z_true:.1})"
        );

        // (b) Slowly moving phase-blind outer-corner target (`2.5 m -> 1.35 m`, then hold at `1.35 m`).
        fuser.reset_episode(0.0, cam.lens.normal_stroke_um());
        servo.reset();
        let mut plant = BacklashPlant::at_z(cam, cam.lens.extension_um(2.5), true);
        let mut settled_in_focus = false;
        for f in 0..120u32 {
            let t_s = f64::from(f) / 60.0;
            let dist_m = (2.5 - 0.85 * t_s.min(1.35)).max(1.35);
            let zt = cam.lens.extension_um(dist_m);
            let cur_z = plant.opt_z_um();
            let (fh, fl) = eval_contrast(cur_z, zt, r_crit, 2.2, 0.0);
            let sinp = idle_afc_input(
                t_s * 1_000.0,
                plant.cmd_pulse(),
                plant.dir(),
                ap,
                TrackStatus::Locked,
                43,
            );
            let mut c = AfcContrastObs::dual_band(fh, fl, 2.2, 1.9);
            c.effective_cells = 48.0;
            let sout = servo.step_with_contrast(&sinp, Some(c));
            if f >= 105 && sout.is_in_focus && sout.state == AfcState::StationaryHold {
                settled_in_focus = true;
            }
            plant.apply(sout.command);
        }
        let z_end = plant.opt_z_um();
        let z_goal = cam.lens.extension_um(1.35);
        assert!(
            settled_in_focus && (z_end - z_goal).abs() <= 1.2 * r_std,
            "GR4 slow-moving CDAF AF-C failed to follow to 1.35m (settled={settled_in_focus}, z_end={z_end:.1}, goal={z_goal:.1})"
        );
    }

    // 3. `FUJI_X100VI` pure 1D horizontal blinds (phase wiped out, vertical contrast intact).
    {
        let cam = &FUJI_X100VI;
        let ap = cam.lens.min_f_number;
        let r_crit = cam.lens.critical_half_dof_um(ap);
        let r_std = 1.875 * cam.lens.critical_half_dof_um(ap);
        let z_true = cam.lens.extension_um(1.6);
        let mask = MaskWeights::fine_16x16([255u8; 256], [0u8; 256]);
        let mut fuser = CooperativeOpticalFuser::new(cam, Stage3FusionConfig::default());
        fuser.reset_episode(0.0, cam.lens.normal_stroke_um());
        let mut servo = ContinuousAfServo::new(cam, ContinuousAfConfig::default());
        let mut plant = BacklashPlant::at_z(cam, cam.lens.extension_um(4.5), true);
        let mut locked = None;
        let mut post_lock_moves = 0u32;
        for f in 0..65u32 {
            let t = f64::from(f) * 16.67;
            let cur_z = plant.opt_z_um();
            let (fh, fl) = eval_contrast(cur_z, z_true, r_crit, 2.0, 0.0);
            // Horizontal blinds: almost all gradient energy is vertical (`fv_*_v`), zero 1D H-phase.
            let cells = [ContrastCellObs {
                fv_hi_h: 0.03 * fh,
                fv_hi_v: 0.97 * fh,
                fv_lo_h: 0.03 * fl,
                fv_lo_v: 0.97 * fl,
                noise_floor_hi: 2.0,
                noise_floor_lo: 1.7,
                luma: 0.45,
                clipped_fraction: 0.0,
            }; 256];
            let mut finp = CooperativeFusionInput::empty(t, cur_z, ap);
            finp.track_status = TrackStatus::Locked;
            finp.track_id = 7;
            finp.masked_contrast = Some((&mask, &cells));
            finp.ev = 9.0;
            let fout = fuser.fuse_frame(&finp);
            let sinp = idle_afc_input(
                t,
                plant.cmd_pulse(),
                plant.dir(),
                ap,
                TrackStatus::Locked,
                7,
            );
            let sout = servo.step_with_fusion(&sinp, &fout);
            let moved = plant.apply(sout.command);
            if let Some(lf) = locked {
                if f >= lf + 2 && moved {
                    post_lock_moves += 1;
                }
            } else if sout.is_in_focus {
                locked = Some(f);
            }
        }
        let end_z = plant.opt_z_um();
        assert!(
            locked.is_some(),
            "X100VI horizontal blinds AF-C failed to lock"
        );
        assert!(
            (end_z - z_true).abs() <= r_std,
            "X100VI horizontal blinds err={:+.1} um > r_std={r_std:.1}",
            end_z - z_true
        );
        assert_eq!(
            post_lock_moves, 0,
            "X100VI horizontal blinds post-lock wobble"
        );
    }

    // 4. Periodic-stripe multi-peak disambiguation (`RICOH_GR3`): `needs_disambig_probe` drives
    //    the 1-step disambiguation move instead of freezing, then locks onto the true `1.7 m` mode.
    {
        let cam = &RICOH_GR3;
        let ap = cam.lens.min_f_number;
        let ups = cam.nominal_um_per_step();
        let r_crit = cam.lens.critical_half_dof_um(ap);
        let r_std = 1.875 * cam.lens.critical_half_dof_um(ap);
        let z_true = cam.lens.extension_um(1.7);
        let z_alias = cam.lens.extension_um(0.95);
        let mask = MaskWeights::fine_16x16([255u8; 256], [0u8; 256]);
        let mut fuser = CooperativeOpticalFuser::new(cam, Stage3FusionConfig::default());
        fuser.reset_episode(0.0, cam.lens.normal_stroke_um());
        let mut servo = ContinuousAfServo::new(cam, ContinuousAfConfig::default());
        let start_pulse = cam.lens.actuator.infinity_pos_steps
            + (cam.lens.extension_um(3.0) / ups).round() as i32;
        let mut pulse = start_pulse;
        let mut dir = MotorDir::Near;
        let mut locked_true = false;
        for f in 0..24u32 {
            let t = f64::from(f) * 16.67;
            let cur_z = (f64::from(pulse - cam.lens.actuator.infinity_pos_steps) * ups).max(0.0);
            let (fh, fl) = eval_contrast(cur_z, z_true, r_crit, 2.0, 0.0);
            let cells = [ContrastCellObs {
                fv_hi_h: 0.5 * fh,
                fv_hi_v: 0.5 * fh,
                fv_lo_h: 0.5 * fl,
                fv_lo_v: 0.5 * fl,
                noise_floor_hi: 2.0,
                noise_floor_lo: 1.7,
                luma: 0.46,
                clipped_fraction: 0.0,
            }; 256];
            let mut finp = CooperativeFusionInput::empty(t, cur_z, ap);
            finp.track_status = TrackStatus::Locked;
            finp.track_id = 9;
            finp.masked_contrast = Some((&mask, &cells));
            // Alias peak has near-equal score far from focus, collapsing once the probe lands near `z_true`.
            let alias_score = if (cur_z - z_true).abs() < 45.0 {
                0.22
            } else {
                0.88
            };
            let mut mp = MultiPeakPhaseObs::EMPTY;
            mp.peaks[0] = PhasePeakCandidate::new(z_true - cur_z, 8.0, 0.92, 1.0);
            mp.peaks[1] = PhasePeakCandidate::new(z_alias - cur_z, 9.0, alias_score, 0.95);
            mp.peak_count = 2;
            mp.hv_ratio = 0.85;
            finp.multi_peak = Some(mp);
            finp.ev = 9.0;
            let fout = fuser.fuse_frame(&finp);
            let sinp = idle_afc_input(t, pulse, dir, ap, TrackStatus::Locked, 9);
            let sout = servo.step_with_fusion(&sinp, &fout);
            let moved = apply_afc_cmd(sout.command, &mut pulse, &mut dir);
            if f == 0 {
                assert!(
                    !sout.is_in_focus,
                    "must not lock on unresolved periodic stripe"
                );
                assert!(
                    moved && pulse != start_pulse,
                    "must issue disambiguation probe"
                );
            }
            assert!(
                !(sout.is_in_focus && (cur_z - z_alias).abs() < 60.0),
                "false lock on stripe alias at {cur_z:.1} um"
            );
            if sout.is_in_focus && (cur_z - z_true).abs() <= r_std {
                locked_true = true;
            }
        }
        assert!(
            locked_true,
            "periodic-stripe AF-C failed to disambiguate and lock true mode"
        );
    }

    // 5. 100-seed flat zero-texture wall on `ContinuousAfServo` (`optical == None`):
    //    `0/100` false `is_in_focus`, bounded short probe, dead-still hold (`0` late moves),
    //    plus whip-pan freeze & occlusion coast never probe blind contrast.
    {
        let cam = &RICOH_GR4;
        let ap = cam.lens.min_f_number;
        let ups = cam.lens.image_plane_um_per_step;
        let r_crit = cam.lens.critical_half_dof_um(ap);
        for seed in 0..100u64 {
            let mut rng = SplitMix64::new(0xF1A7_A700 ^ seed.wrapping_mul(0x94D0_49BB_1331_11EB));
            let mut servo = ContinuousAfServo::new(cam, ContinuousAfConfig::default());
            let start_pulse = cam.lens.actuator.infinity_pos_steps
                + (cam.lens.extension_um(2.0) / ups).round() as i32;
            let mut pulse = start_pulse;
            let mut dir = MotorDir::Near;
            let mut min_p = pulse;
            let mut max_p = pulse;
            let mut reversals = 0u32;
            let mut prev_s = 0i8;
            let mut late_moves = 0u32;
            for f in 0..45u32 {
                let nf = 12.0;
                let fh = (nf + 1.8 * rng.next_gauss()).max(1.0);
                let fl = (9.5 + 1.4 * rng.next_gauss()).max(1.0);
                let sinp = idle_afc_input(
                    f64::from(f) * 16.67,
                    pulse,
                    dir,
                    ap,
                    TrackStatus::Locked,
                    99,
                );
                let mut c = AfcContrastObs::dual_band(fh, fl, nf, 9.5);
                c.effective_cells = 16.0;
                let sout = servo.step_with_contrast(&sinp, Some(c));
                assert!(
                    !sout.is_in_focus,
                    "seed {seed} frame {f}: false AF-C is_in_focus on flat wall"
                );
                let prev_p = pulse;
                let moved = apply_afc_cmd(sout.command, &mut pulse, &mut dir);
                let dp = pulse - prev_p;
                if moved || dp != 0 {
                    let s = if dp >= 0 { 1 } else { -1 };
                    if dp != 0 && prev_s != 0 && s != prev_s {
                        reversals += 1;
                    }
                    if dp != 0 {
                        prev_s = s;
                    }
                    if f >= 10 {
                        late_moves += 1;
                    }
                    min_p = min_p.min(pulse);
                    max_p = max_p.max(pulse);
                }
            }
            let span_um = f64::from(max_p - min_p) * ups;
            assert!(
                reversals <= 2,
                "seed {seed}: flat-wall AF-C ping-ponged ({reversals} reversals)"
            );
            assert_eq!(
                late_moves, 0,
                "seed {seed}: flat-wall AF-C failed to hold dead-still ({late_moves} late moves)"
            );
            assert!(
                span_um <= 12.0 * r_crit,
                "seed {seed}: flat-wall AF-C excessive excursion {span_um:.1} um"
            );
        }

        // Whip-pan & occlusion coast freeze motor even when contrast is supplied with `optical == None`.
        let mut servo = ContinuousAfServo::new(cam, ContinuousAfConfig::default());
        let p0 = cam.lens.actuator.infinity_pos_steps + 90;
        let mut pan = idle_afc_input(0.0, p0, MotorDir::Near, ap, TrackStatus::Locked, 5);
        pan.gyro_rad_s = [2.2, 0.0];
        let pan_out = servo.step_with_contrast(&pan, Some(AfcContrastObs::single_band(80.0, 2.0)));
        assert!(
            matches!(pan_out.command, AfCommand::Capture { .. }),
            "whip-pan must not probe contrast: {:?}",
            pan_out.command
        );
        assert_eq!(pan_out.state, AfcState::PanHold);

        let occ = idle_afc_input(
            16.67,
            p0,
            MotorDir::Near,
            ap,
            TrackStatus::CoastingOccluded,
            5,
        );
        let occ_out = servo.step_with_contrast(&occ, Some(AfcContrastObs::single_band(80.0, 2.0)));
        assert!(
            matches!(occ_out.command, AfCommand::Capture { .. }),
            "occluded target must not probe contrast: {:?}",
            occ_out.command
        );

        // `BayesAfController::step_continuous_af_with_contrast` synchronizes `-130` KP pose.
        let mut host = BayesAfController::for_mode(cam, OperatingMode::Balanced);
        AfController::reset(&mut host, &ControllerContext::new(cam).with_aperture(ap));
        servo.reset();
        let synced = host.step_continuous_af_with_contrast(
            &mut servo,
            &idle_afc_input(0.0, p0, MotorDir::Near, ap, TrackStatus::Locked, 6),
            Some(AfcContrastObs::dual_band(120.0, 95.0, 2.0, 1.7)),
        );
        assert!(!synced.is_in_focus);
        assert!(matches!(
            synced.command,
            AfCommand::MoveTo { .. } | AfCommand::MoveVia { .. }
        ));
    }
}

/// Regression coverage for edge cases across phase-blind AF-C hold/re-probe/unverified priors,
/// genuine contiguous cross-zone borrow starting near `zb`, `SizeBackup` flat-wall abstain,
/// `SpotTap` corner+cardinal `(0, 3)` + single mildly clipped tile continuity, `from_fusion`
/// multi-peak guard, and `TrackingMotion` single-frame phase dropout lead preservation.
#[test]
fn tap_focus_edge_case_regressions() {
    let cam = &RICOH_GR4;
    let ap = cam.lens.min_f_number;
    let ups = cam.lens.image_plane_um_per_step;
    let r_crit = cam.lens.critical_half_dof_um(ap);
    let r_std = 1.875 * r_crit;
    let stroke = cam.lens.normal_stroke_um();
    let mask = MaskWeights::fine_16x16([255u8; 256], [0u8; 256]);
    let eval_c = |cur_z: f64, true_z: f64| {
        let dz = cur_z - true_z;
        let w_hi = (1.55 * r_crit).max(24.0);
        let w_lo = (4.8 * r_crit).max(95.0);
        let fh = 2.0 + 520.0 / (1.0 + 0.5 * (dz / w_hi).powi(2));
        let fl = 1.7 + 360.0 / (1.0 + 0.5 * (dz / w_lo).powi(2));
        (fh, fl)
    };

    // 1. Above-floor z-invariant contrast (`ExhaustedHold`) halts within <= 28 moves with 0
    //    re-wake hunting and 0 false `is_in_focus`; `track_id` switch cleanly wakes & locks.
    {
        let mut servo = ContinuousAfServo::new(cam, ContinuousAfConfig::default());
        let mut plant = BacklashPlant::at_z(cam, 320.0, true);
        let mut total_moves = 0u32;
        let mut late_moves = 0u32;
        for f in 0..140u32 {
            let inp = idle_afc_input(
                f64::from(f) * 16.67,
                plant.cmd_pulse(),
                plant.dir(),
                ap,
                TrackStatus::Locked,
                1,
            );
            let out = servo
                .step_with_contrast(&inp, Some(AfcContrastObs::dual_band(100.0, 80.0, 2.0, 2.0)));
            assert!(
                !out.is_in_focus,
                "frame {f}: z-invariant contrast must never claim is_in_focus"
            );
            if plant.apply(out.command) {
                total_moves += 1;
                if f >= 50 {
                    late_moves += 1;
                }
            }
        }
        assert!(
            total_moves <= 29 && late_moves == 0,
            "z-invariant contrast hunted instead of halting (total_moves={total_moves}, late_moves={late_moves})"
        );
        // Switching `track_id` 1 -> 2 while in `ExhaustedHold` (`state == Uninitialized`) wakes
        // immediately and locks onto a genuine textured target at 260 um.
        let mut relocked = false;
        for f in 140..175u32 {
            let (fh, fl) = eval_c(plant.opt_z_um(), 260.0);
            let inp = idle_afc_input(
                f64::from(f) * 16.67,
                plant.cmd_pulse(),
                plant.dir(),
                ap,
                TrackStatus::Locked,
                2,
            );
            let out =
                servo.step_with_contrast(&inp, Some(AfcContrastObs::dual_band(fh, fl, 2.0, 1.7)));
            plant.apply(out.command);
            if out.is_in_focus && (plant.opt_z_um() - 260.0).abs() <= r_std {
                relocked = true;
            }
        }
        assert!(
            relocked,
            "track_id switch from ExhaustedHold failed to lock target 2"
        );
    }

    // 2. Persistent unverified `optical` (`has_optical_support == false`, e.g. `SizeBackup` at
    //    `200 um`) never yanks CDAF probes back to `200 um`: locks smoothly on a `420 um` target
    //    (and holds dead-still without dragging toward `200 um`), and holds dead-still on a blank wall.
    {
        let unverified = AfcOpticalObs {
            z_meas_um: 200.0,
            sigma_um: 120.0,
            secondary_peak_mass: 0.0,
            has_optical_support: false,
            wide_bump: false,
        };
        let mut servo = ContinuousAfServo::new(cam, ContinuousAfConfig::default());
        let mut plant = BacklashPlant::at_z(cam, 60.0, true);
        let mut locked_at = None;
        let mut hold_moves = 0u32;
        for f in 0..55u32 {
            let (fh, fl) = eval_c(plant.opt_z_um(), 420.0);
            let mut inp = idle_afc_input(
                f64::from(f) * 16.67,
                plant.cmd_pulse(),
                plant.dir(),
                ap,
                TrackStatus::Locked,
                11,
            );
            inp.optical = Some(unverified);
            let out =
                servo.step_with_contrast(&inp, Some(AfcContrastObs::dual_band(fh, fl, 2.0, 1.7)));
            let moved = plant.apply(out.command);
            if let Some(lf) = locked_at {
                if f >= lf + 2 && moved {
                    hold_moves += 1;
                }
            } else if out.is_in_focus {
                locked_at = Some(f);
            }
        }
        assert!(
            locked_at.is_some()
                && (plant.opt_z_um() - 420.0).abs() <= r_std
                && hold_moves == 0,
            "persistent unverified prior disrupted 420 um lock: locked={locked_at:?}, z={:.1}, hold_moves={hold_moves}",
            plant.opt_z_um()
        );

        // Blank wall with persistent unverified prior: 0 false focus, dead-still after flat check.
        servo.reset();
        let mut wall_plant = BacklashPlant::at_z(cam, 60.0, true);
        let mut late_wall_moves = 0u32;
        for f in 0..45u32 {
            let mut inp = idle_afc_input(
                f64::from(f) * 16.67,
                wall_plant.cmd_pulse(),
                wall_plant.dir(),
                ap,
                TrackStatus::Locked,
                12,
            );
            inp.optical = Some(unverified);
            let mut c = AfcContrastObs::dual_band(2.05, 1.75, 0.45, 0.40);
            c.noise_floor_hi = 2.0;
            c.noise_floor_lo = 1.7;
            let out = servo.step_with_contrast(&inp, Some(c));
            assert!(!out.is_in_focus);
            if wall_plant.apply(out.command) && f >= 12 {
                late_wall_moves += 1;
            }
        }
        assert_eq!(
            late_wall_moves, 0,
            "persistent unverified prior broke FlatHold"
        );
    }

    // 3. Genuine contiguous `BorrowedInnerPhase` (starting near `zb - 0.52 * r_crit`,
    //    `zb - 0.80 * r_crit`, AND far at `1,800 um`, with `user_tap = Some` AND `user_tap = None`
    //    at `angular_offset_rad = 0.12`): verifies both shoulders without ping-pong and locks `zb`.
    {
        let zb = 320.0_f64;
        for &(tap, start_off) in &[
            (Some([0.5, 0.5]), -0.52 * r_crit),
            (Some([0.5, 0.5]), -0.80 * r_crit),
            (None, -0.52 * r_crit),
            (Some([0.08, 0.12]), 1480.0),
        ] {
            let mut ctrl = BayesAfController::for_mode(cam, OperatingMode::Balanced);
            AfController::reset(&mut ctrl, &ControllerContext::new(cam).with_aperture(ap));
            let mut fuser =
                CooperativeOpticalFuser::new(cam, Stage3FusionConfig::default()).with_user_tap(tap);
            fuser.reset_episode(0.0, stroke);
            let mut plant = BacklashPlant::at_z(cam, zb + start_off, false);
            let mut st = None;
            for f in 0..16u32 {
                // Idempotent `set_user_tap` call on every frame must never wipe `borrowed_verified`.
                fuser.set_user_tap(tap);
                let cur_z = plant.opt_z_um();
                let (fh, fl) = eval_c(cur_z, zb);
                let cells = [ContrastCellObs {
                    fv_hi_h: 0.5 * fh,
                    fv_hi_v: 0.5 * fh,
                    fv_lo_h: 0.5 * fl,
                    fv_lo_v: 0.5 * fl,
                    noise_floor_hi: 2.0,
                    noise_floor_lo: 1.7,
                    luma: 0.5,
                    clipped_fraction: 0.0,
                }; 256];
                let anchors = [CrossZonePhaseAnchor::new(zb - cur_z, 9.0, 0.88, 1.0, 0.12)];
                let mut finp = CooperativeFusionInput::empty(f64::from(f) * 16.67, cur_z, ap);
                finp.track_status = TrackStatus::Locked;
                finp.track_id = 5;
                finp.masked_contrast = Some((&mask, &cells));
                finp.cross_zone_anchors = &anchors;
                finp.ev = 10.0;
                let obs = AfObservation {
                    timestamp_ms: f64::from(f) * 16.67,
                    commanded_pulse: plant.cmd_pulse(),
                    motor_dir: plant.dir(),
                    roi_norm: tap.unwrap_or([0.5, 0.5]),
                    pdaf_zones: Vec::new(),
                    cdaf: CdafSample {
                        fv_hi: fh,
                        fv_lo: fl,
                        luma: 0.5,
                        noise_floor_est: 2.0,
                        detail: None,
                    },
                    ev: 10.0,
                    iso: 100,
                    exposure_us: 4_000,
                    frame_dt_ms: 16.67,
                    coadded_frames: 1,
                    gyro_rad_s: [0.0, 0.0],
                    aperture_f: ap,
                    subject_hint: None,
                };
                let (cmd, _) = ctrl.step_masked_af_s(&mut fuser, &finp, &obs);
                match cmd {
                    AfCommand::MoveAndFinish { status, .. } => {
                        plant.apply(cmd);
                        st = Some(status);
                        break;
                    }
                    AfCommand::Finish(s) => {
                        st = Some(s);
                        break;
                    }
                    other => {
                        plant.apply(other);
                    }
                }
            }
            assert_eq!(
                st,
                Some(AfStatus::Locked),
                "genuine borrowed anchor failed to lock (tap={tap:?}, off={start_off:.1}): got {st:?}"
            );
            assert!(
                (plant.opt_z_um() - zb).abs() <= r_std,
                "genuine borrowed anchor inaccurate lock z={:.1} vs zb={zb:.1}",
                plant.opt_z_um()
            );
        }

        // Reject outlier anchor from triggering arrival corroboration on a distinct `zb`.
        let mut fuser = CooperativeOpticalFuser::new(cam, Stage3FusionConfig::default());
        fuser.reset_episode(0.0, stroke);
        let a_good = CrossZonePhaseAnchor::new(300.0, 10.0, 0.72, 1.0, 0.16);
        let a_outlier = CrossZonePhaseAnchor::new(1400.0, 9.0, 0.95, 1.0, 0.03);
        let cells_low = [ContrastCellObs {
            fv_hi_h: 4.0,
            fv_hi_v: 4.0,
            fv_lo_h: 8.0,
            fv_lo_v: 8.0,
            noise_floor_hi: 2.0,
            noise_floor_lo: 1.7,
            luma: 0.5,
            clipped_fraction: 0.0,
        }; 256];
        let anchors0 = [a_good, a_outlier];
        let mut i0 = CooperativeFusionInput::empty(0.0, 0.0, ap);
        i0.track_status = TrackStatus::Locked;
        i0.track_id = 9;
        i0.masked_contrast = Some((&mask, &cells_low));
        i0.cross_zone_anchors = &anchors0;
        i0.ev = 10.0;
        let o0 = fuser.fuse_frame(&i0);
        assert!(!o0.lock_permitted);
        let cells_arr = [ContrastCellObs {
            fv_hi_h: 150.0,
            fv_hi_v: 150.0,
            fv_lo_h: 140.0,
            fv_lo_v: 140.0,
            noise_floor_hi: 2.0,
            noise_floor_lo: 1.7,
            luma: 0.5,
            clipped_fraction: 0.0,
        }; 256];
        let anchors1 = [
            CrossZonePhaseAnchor::new(0.0, 10.0, 0.72, 1.0, 0.16),
            CrossZonePhaseAnchor::new(1100.0, 9.0, 0.95, 1.0, 0.03),
        ];
        let mut i1 = CooperativeFusionInput::empty(16.67, 300.0, ap);
        i1.track_status = TrackStatus::Locked;
        i1.track_id = 9;
        i1.masked_contrast = Some((&mask, &cells_arr));
        i1.cross_zone_anchors = &anchors1;
        i1.ev = 10.0;
        let o1 = fuser.fuse_frame(&i1);
        assert!(
            !o1.lock_permitted,
            "outlier high-conf anchor far from zb must not satisfy tight_high_conf arrival lock"
        );

        // `dfd_ch` ages out cleanly across 2 dropped/invalid contrast frames.
        let mut dfd_fuser = CooperativeOpticalFuser::new(cam, Stage3FusionConfig::default());
        dfd_fuser.reset_episode(0.0, stroke);
        for &(k, z) in &[(0u32, 100.0), (1, 220.0)] {
            let (fh, fl) = eval_c(z, 360.0);
            let cs = [ContrastCellObs {
                fv_hi_h: 0.5 * fh,
                fv_hi_v: 0.5 * fh,
                fv_lo_h: 0.5 * fl,
                fv_lo_v: 0.5 * fl,
                noise_floor_hi: 2.0,
                noise_floor_lo: 1.7,
                luma: 0.5,
                clipped_fraction: 0.0,
            }; 256];
            let mut fi = CooperativeFusionInput::empty(f64::from(k) * 16.67, z, ap);
            fi.track_status = TrackStatus::Locked;
            fi.track_id = 3;
            fi.masked_contrast = Some((&mask, &cs));
            fi.ev = 10.0;
            let _ = dfd_fuser.fuse_frame(&fi);
        }
        let mut stale_out = None;
        for k in 2..=3u32 {
            let mut fi = CooperativeFusionInput::empty(f64::from(k) * 16.67, 220.0, ap);
            fi.track_status = TrackStatus::Locked;
            fi.track_id = 3;
            fi.ev = 10.0;
            stale_out = Some(dfd_fuser.fuse_frame(&fi));
        }
        assert_eq!(
            stale_out.map(|o| o.has_estimate),
            Some(false),
            "dfd_ch must age out after 2 dropped contrast frames"
        );
    }

    // 4. CDAF re-probe correctness: (a) step shift `300 -> 80 um` drops `is_in_focus` during active
    //    re-probe (0 false green while > 150 um off-target) and relocks cleanly in `StationaryHold`;
    //    (b) receding `300 -> 200 -> 100 um` preserves `-1` (`Far`) directional memory on 2nd re-probe.
    {
        let mut servo = ContinuousAfServo::new(cam, ContinuousAfConfig::default());
        let mut plant = BacklashPlant::at_z(cam, 260.0, true);
        let mut saw_mid_reprobe = false;
        let mut relocked_80 = false;
        for f in 0..85u32 {
            let true_z = if f < 22 { 300.0 } else { 80.0 };
            let (fh, fl) = eval_c(plant.opt_z_um(), true_z);
            let inp = idle_afc_input(
                f64::from(f) * 16.67,
                plant.cmd_pulse(),
                plant.dir(),
                ap,
                TrackStatus::Locked,
                21,
            );
            let out =
                servo.step_with_contrast(&inp, Some(AfcContrastObs::dual_band(fh, fl, 2.0, 1.7)));
            if f >= 25 && out.state == AfcState::Acquiring {
                saw_mid_reprobe = true;
                assert!(
                    !out.is_in_focus,
                    "frame {f}: active CDAF re-probe must not report false-green is_in_focus"
                );
            }
            plant.apply(out.command);
            if f >= 30
                && out.state == AfcState::StationaryHold
                && out.is_in_focus
                && (plant.opt_z_um() - 80.0).abs() <= r_std
            {
                relocked_80 = true;
            }
        }
        assert!(
            saw_mid_reprobe && relocked_80,
            "step-shift 300->80 um failed (saw_mid_reprobe={saw_mid_reprobe}, relocked_80={relocked_80}, z={:.1})",
            plant.opt_z_um()
        );

        // Receding `300 -> 200 -> 100 um`: second re-probe's very first move must step Far (`< 200`).
        servo.reset();
        let mut rplant = BacklashPlant::at_z(cam, 270.0, true);
        let mut first_second_reprobe_z = None;
        let mut relocked_100 = false;
        for f in 0..105u32 {
            let true_z = if f < 24 {
                300.0
            } else if f < 60 {
                200.0
            } else {
                100.0
            };
            let prev_z = rplant.opt_z_um();
            let (fh, fl) = eval_c(prev_z, true_z);
            let inp = idle_afc_input(
                f64::from(f) * 16.67,
                rplant.cmd_pulse(),
                rplant.dir(),
                ap,
                TrackStatus::Locked,
                22,
            );
            let out =
                servo.step_with_contrast(&inp, Some(AfcContrastObs::dual_band(fh, fl, 2.0, 1.7)));
            let moved = rplant.apply(out.command);
            if f >= 60 && moved && first_second_reprobe_z.is_none() {
                first_second_reprobe_z = Some((prev_z, rplant.opt_z_um()));
            }
            if f >= 65
                && out.state == AfcState::StationaryHold
                && out.is_in_focus
                && (rplant.opt_z_um() - 100.0).abs() <= r_std
            {
                relocked_100 = true;
            }
        }
        let (z_before, z_after) = first_second_reprobe_z.expect("second receding re-probe moved");
        assert!(
            z_after < z_before && relocked_100,
            "second receding re-probe stepped wrong way ({z_before:.1} -> {z_after:.1}, relocked_100={relocked_100})"
        );
    }

    // 5. Boundary peak check rejects bimodal dip (`0->100, r1->50, r2->99`) and accepts infinity `0 um`;
    //    `SizeBackup` + blank wall finishes cleanly via `SnapFallback`; `from_fusion` rejects
    //    `needs_disambig_probe`; `TrackingMotion` preserves lead velocity across a 1-frame phase drop;
    //    `SpotTap` handles corner+cardinal `(0, 3)` + single clipped tile without foreground hijack.
    {
        // Bimodal dip at `z = 0` must never lock at `z = 0` on frame 2.
        let mut servo = ContinuousAfServo::new(cam, ContinuousAfConfig::default());
        let mut plant = BacklashPlant::at_z(cam, 0.0, true);
        for f in 0..3u32 {
            let fh = match f {
                0 => 100.0,
                1 => 50.0,
                _ => 99.0,
            };
            let inp = idle_afc_input(
                f64::from(f) * 16.67,
                plant.cmd_pulse(),
                plant.dir(),
                ap,
                TrackStatus::Locked,
                31,
            );
            let out =
                servo.step_with_contrast(&inp, Some(AfcContrastObs::dual_band(fh, 70.0, 2.0, 2.0)));
            assert!(
                !out.is_in_focus,
                "frame {f}: bimodal dip 100/50/99 must not boundary-lock"
            );
            plant.apply(out.command);
        }

        // `step_masked_af_s` with `SizeBackup` + blank wall emits `Finish(SnapFallback)` (no spin).
        let mut ctrl = BayesAfController::for_mode(cam, OperatingMode::Balanced);
        AfController::reset(&mut ctrl, &ControllerContext::new(cam).with_aperture(ap));
        let mut fuser = CooperativeOpticalFuser::new(cam, Stage3FusionConfig::default());
        fuser.reset_episode(0.0, stroke);
        let mut wplant = BacklashPlant::at_z(cam, 80.0, false);
        let flat_cells = [ContrastCellObs {
            fv_hi_h: 1.01,
            fv_hi_v: 1.01,
            fv_lo_h: 0.86,
            fv_lo_v: 0.86,
            noise_floor_hi: 2.0,
            noise_floor_lo: 1.7,
            luma: 0.5,
            clipped_fraction: 0.0,
        }; 256];
        let mut wall_finish = None;
        for f in 0..14u32 {
            let mut finp =
                CooperativeFusionInput::empty(f64::from(f) * 16.67, wplant.opt_z_um(), ap);
            finp.track_status = TrackStatus::Locked;
            finp.track_id = 32;
            finp.masked_contrast = Some((&mask, &flat_cells));
            finp.size_backup = Some(SizeDistanceBackup {
                z_est_um: 240.0,
                sigma_um: 140.0,
                conf: 0.75,
            });
            finp.ev = 10.0;
            let obs = AfObservation {
                timestamp_ms: f64::from(f) * 16.67,
                commanded_pulse: wplant.cmd_pulse(),
                motor_dir: wplant.dir(),
                roi_norm: [0.5, 0.5],
                pdaf_zones: Vec::new(),
                cdaf: CdafSample {
                    fv_hi: 2.02,
                    fv_lo: 1.72,
                    luma: 0.5,
                    noise_floor_est: 2.0,
                    detail: None,
                },
                ev: 10.0,
                iso: 100,
                exposure_us: 4_000,
                frame_dt_ms: 16.67,
                coadded_frames: 1,
                gyro_rad_s: [0.0, 0.0],
                aperture_f: ap,
                subject_hint: None,
            };
            let (cmd, fout) = ctrl.step_masked_af_s(&mut fuser, &finp, &obs);
            assert!(!fout.lock_permitted);
            if let AfCommand::Finish(s) = cmd {
                wall_finish = Some(s);
                break;
            }
            wplant.apply(cmd);
        }
        assert_eq!(
            wall_finish,
            Some(AfStatus::SnapFallback),
            "SizeBackup + blank wall must abstain via Finish(SnapFallback)"
        );

        // `AfcOpticalObs::from_fusion` drops `needs_disambig_probe` regardless of secondary mass.
        let mut probe_out = fuser.fuse_frame(&CooperativeFusionInput::empty(0.0, 200.0, ap));
        probe_out.has_estimate = true;
        probe_out.has_optical_support = true;
        probe_out.target_z_um = 200.0;
        probe_out.sigma_um = 8.0;
        probe_out.secondary_peak_mass = 0.05;
        probe_out.needs_disambig_probe = true;
        probe_out.command_z_um = 260.0;
        probe_out.source = FusionSource::MultiPeakProbe;
        assert!(AfcOpticalObs::from_fusion(&probe_out).is_none());

        // Single-frame phase dropout during active `TrackingMotion` keeps velocity tracking alive.
        let mut mservo = ContinuousAfServo::new(cam, ContinuousAfConfig::default());
        let mut mplant = BacklashPlant::at_z(cam, 150.0, true);
        for f in 0..8u32 {
            let t = f64::from(f) * 16.67;
            let zt = 150.0 + 420.0 * (t * 1e-3);
            let mut inp = idle_afc_input(
                t,
                mplant.cmd_pulse(),
                mplant.dir(),
                ap,
                TrackStatus::Locked,
                40,
            );
            inp.optical = Some(AfcOpticalObs {
                z_meas_um: zt,
                sigma_um: 6.0,
                secondary_peak_mass: 0.0,
                has_optical_support: true,
                wide_bump: false,
            });
            let out = mservo.step_with_contrast(
                &inp,
                Some(AfcContrastObs::dual_band(260.0, 190.0, 3.0, 2.5)),
            );
            mplant.apply(out.command);
        }
        assert_eq!(mservo.state(), AfcState::TrackingMotion);
        let drop_inp = idle_afc_input(
            8.0 * 16.67,
            mplant.cmd_pulse(),
            mplant.dir(),
            ap,
            TrackStatus::Locked,
            40,
        );
        let drop_out = mservo.step_with_contrast(
            &drop_inp,
            Some(AfcContrastObs::dual_band(240.0, 180.0, 3.0, 2.5)),
        );
        assert!(
            drop_out.vz_est_um_s > 150.0 && drop_out.state == AfcState::TrackingMotion,
            "1-frame phase drop zeroed TrackingMotion velocity: state={:?}, v={:.1}",
            drop_out.state,
            drop_out.vz_est_um_s
        );

        // CDAF-only `SpotTap` with corner+cardinal `(0, 3)` foreground intrusion + 1 mildly clipped
        // tile crossing `SPECULAR_TILE_CLIP_GATE` locks cleanly on `12.5 m` background.
        let z_bg = cam.lens.extension_um(12.5);
        let z_fg = cam.lens.extension_um(1.1);
        let mut sctrl = BayesAfController::for_mode(cam, OperatingMode::Balanced)
            .with_roi_priority(RoiPriority::SpotTap);
        AfController::reset(&mut sctrl, &ControllerContext::new(cam).with_aperture(ap));
        let mut pulse = (cam.lens.extension_um(2.5) / ups).round() as i32;
        let mut dir = MotorDir::Near;
        let mut done = None;
        for f in 0..32u32 {
            let cz = (f64::from(pulse) * ups).max(0.0);
            let mut thi = [0.0_f64; 9];
            let mut tlo = [0.0_f64; 9];
            let mut tclip = [0.0_f64; 9];
            for i in 0..9usize {
                let (zt, amp) = if i == 0 || i == 3 {
                    (z_fg, 880.0)
                } else {
                    (z_bg, 440.0)
                };
                let dz = cz - zt;
                thi[i] = 1.5 + amp * (-0.5 * (dz / 30.0).powi(2)).exp();
                tlo[i] = 1.3 + 0.68 * amp * (-0.5 * (dz / 110.0).powi(2)).exp();
            }
            if (cz - z_bg).abs() < 45.0 {
                tclip[2] = 0.08;
            }
            let mean_hi = thi.iter().sum::<f64>() / 9.0;
            let mean_lo = tlo.iter().sum::<f64>() / 9.0;
            let obs = AfObservation {
                timestamp_ms: f64::from(f) * 16.67,
                commanded_pulse: pulse,
                motor_dir: dir,
                roi_norm: [0.08, 0.12],
                pdaf_zones: Vec::new(),
                cdaf: CdafSample {
                    fv_hi: mean_hi,
                    fv_lo: mean_lo,
                    luma: 0.5,
                    noise_floor_est: 1.5,
                    detail: Some(CdafDetail {
                        fv_hi_h: 0.5 * mean_hi,
                        fv_hi_v: 0.5 * mean_hi,
                        fv_lo_h: 0.5 * mean_lo,
                        fv_lo_v: 0.5 * mean_lo,
                        noise_floor_lo_est: 1.3,
                        noise_sd_hi_est: 0.4,
                        noise_sd_lo_est: 0.35,
                        tile_fv_hi: thi,
                        tile_fv_lo: tlo,
                        tile_noise_floor: [1.5; 9],
                        tile_clipped_frac: tclip,
                        luma_p99: 0.9,
                        noise_sigma_est: 0.01,
                        clipped_fraction: tclip[2] / 9.0,
                    }),
                },
                ev: 10.0,
                iso: 100,
                exposure_us: 4_000,
                frame_dt_ms: 16.67,
                coadded_frames: 1,
                gyro_rad_s: [0.0, 0.0],
                aperture_f: ap,
                subject_hint: None,
            };
            match AfController::step(&mut sctrl, &obs) {
                AfCommand::MoveTo { target_pulse, .. }
                | AfCommand::MoveVia { target_pulse, .. } => {
                    dir = if target_pulse >= pulse {
                        MotorDir::Near
                    } else {
                        MotorDir::Far
                    };
                    pulse = target_pulse;
                }
                AfCommand::MoveAndFinish {
                    target_pulse,
                    status,
                    ..
                } => {
                    pulse = target_pulse;
                    done = Some(status);
                    break;
                }
                AfCommand::Finish(s) => {
                    done = Some(s);
                    break;
                }
                AfCommand::Capture { .. } => {}
            }
        }
        let end_z = (f64::from(pulse) * ups).max(0.0);
        assert_eq!(done, Some(AfStatus::Locked));
        assert!(
            (end_z - z_bg).abs() <= r_std,
            "SpotTap (0, 3) fg intrusion + 1 clipped tile locked at {end_z:.1} vs bg={z_bg:.1} (fg={z_fg:.1})"
        );
    }
}
