//! Deterministic invariant & behavioral unit tests for `gr-af-lab-wasm`:
//! - All 8 built-in camera profiles (+ hardware/DoF/EV overrides)
//! - All 8 real-world scenes (+ custom local photo/webcam RGB24 & `PersonHead`/`MaskEmbedHead`)
//! - All 4 sensor-shift modes (provenance badges, hard stroke/slew/duty invariants, coarse lens
//!   handoff on macro-to-street, wrong-way first-step elimination via `±20 µm` `AxialMicroDither`,
//!   faster fine settle + honest coil mJ billing via `±160 µm` `AxialVernierTrim`, and horizontal-
//!   blinds + dark recovery via `LateralIbis`)
//! - Obstacle rejection (fence ignored by Full 4-Stage while Stock grabs fence; pole occlusion coast)
//! - All 3 shooting modes, all 4 battery modes, and bit-identical A-vs-B causal stimulus parity.

use super::*;
use crate::batch::{run_paired_batch, BatchRequest};
use crate::plant::{compute_dof_band, HardwareOverrides};
use crate::scene::{ObstacleFlags, PatternVariant, SceneKind, LV_HEIGHT, LV_RGB_BYTES, LV_WIDTH};
use crate::sensor_shift::{
    SensorShiftCapability, SensorShiftMode, ShiftProvenance, MAX_MICRO_DITHER_UM,
    MAX_VERNIER_STROKE_UM,
};
use crate::system::{AfPreset, AfSystemConfig, BatteryMode, MaskGridSize, ShootingMode};
use gr_af_core::profiles;
use gr_af_vision::tracker::{write_grmk_header_and_crc, MaskEmbedSpec};
use gr_af_vision::weights::{OwnedPersonHeadWeights, Q7_FILE_BYTES};

fn base_req(camera_idx: usize, scene: SceneKind) -> BatchRequest {
    BatchRequest {
        camera_idx,
        hw: HardwareOverrides::default(),
        base_scene: scene,
        base_pattern: PatternVariant::HorizontalBlinds,
        base_obstacles: scene.default_obstacles(),
        ev_override: None,
        all_scenes: false,
        tracking_stress: false,
        cfg_a: AfSystemConfig::for_preset(AfPreset::SinglePointBaseline),
        cfg_b: AfSystemConfig::for_preset(AfPreset::FullWholeSystem),
        shooting_mode: ShootingMode::SingleShot,
        battery_mode: BatteryMode::ZeroIdleReturnHome,
        trials: 24,
        seed: DEFAULT_LAB_SEED,
    }
}

#[test]
fn all_eight_cameras_and_all_eight_scenes_run_with_zero_violations() {
    assert_eq!(profiles::ALL.len(), 8);
    assert_eq!(SceneKind::ALL.len(), 12);
    assert_eq!(SceneKind::STILL.len(), 6);
    assert_eq!(SceneKind::DYNAMIC.len(), 6);

    let mut lab = DualAfLab::new();
    let catalog = lab.write_catalog_json().to_string();
    for cam in profiles::ALL {
        assert!(
            catalog.contains(cam.id.as_str()),
            "catalog missing {}",
            cam.id.as_str()
        );
    }

    for cam_idx in 0..8 {
        let mut req = base_req(cam_idx, SceneKind::DaylightStreetPortrait);
        req.all_scenes = true;
        req.trials = 32;
        req.cfg_b = AfSystemConfig::for_preset(AfPreset::FullWholeSystemSensorShift);
        let rep = run_paired_batch(&req, None);
        assert_eq!(
            rep.system_a.total_violations(),
            0,
            "cam {cam_idx} A violations"
        );
        assert_eq!(
            rep.system_b.total_violations(),
            0,
            "cam {cam_idx} B violations"
        );
        assert!(
            rep.system_b.sharp_per_100 >= rep.system_a.sharp_per_100,
            "cam {cam_idx} ({}): expected 4-stage+shift ({:.1}) >= stock ({:.1})",
            profiles::ALL[cam_idx].id.as_str(),
            rep.system_b.sharp_per_100,
            rep.system_a.sharp_per_100
        );
        assert!(rep.system_b.peak_axial_shift_um <= MAX_VERNIER_STROKE_UM + 1e-6);
    }
}

#[test]
fn identical_a_and_b_configs_produce_bit_exact_parity() {
    for preset in AfPreset::NAMED {
        let mut lab = DualAfLab::new();
        lab.set_camera(0);
        lab.set_scene(SceneKind::ClutterAndObstacles);
        lab.set_preset(0, preset);
        lab.set_preset(1, preset);
        for _ in 0..25 {
            lab.tick(1000.0 / 60.0);
            let t = lab.telemetry();
            let a = &t[TELEM_GLOBAL_F32S..TELEM_GLOBAL_F32S + TELEM_SYS_F32S];
            let b = &t[TELEM_GLOBAL_F32S + TELEM_SYS_F32S..TELEM_OPTICS_OFFSET];
            for (k, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
                assert_eq!(
                    va.to_bits(),
                    vb.to_bits(),
                    "preset {preset:?} diverged at slot {k}: {va} vs {vb}"
                );
            }
            let m = lab.mask_buffer();
            assert_eq!(
                &m[0..512],
                &m[512..1024],
                "preset {preset:?} masks diverged"
            );
        }
    }
}

#[test]
fn sensor_shift_provenance_and_stroke_slew_energy_laws_hold_across_all_bodies() {
    // IBIS bodies: ricoh_gr4(0), ricoh_gr3(1), ricoh_gr3x(2), fuji_x100vi(3), ref_ff_dualpixel(6).
    // Non-IBIS bodies: fuji_xt30iii(4), fuji_xt30iii_xc15_45(5, lens OIS), ref_compact_cdaf(7).
    for (idx, p) in profiles::ALL.iter().enumerate() {
        let expect_ibis = matches!(idx, 0 | 1 | 2 | 3 | 6);
        let (_, p_off) =
            ShiftProvenance::resolve(p, SensorShiftMode::Off, SensorShiftCapability::AutoFromBody);
        let (_, p_lat) = ShiftProvenance::resolve(
            p,
            SensorShiftMode::LateralIbis,
            SensorShiftCapability::AutoFromBody,
        );
        let (_, p_dit) = ShiftProvenance::resolve(
            p,
            SensorShiftMode::AxialMicroDither,
            SensorShiftCapability::AutoFromBody,
        );
        let (_, p_ver) = ShiftProvenance::resolve(
            p,
            SensorShiftMode::AxialVernierTrim,
            SensorShiftCapability::AutoFromBody,
        );
        assert_eq!(p_off, ShiftProvenance::Inactive);
        if expect_ibis {
            assert_eq!(
                p_lat,
                ShiftProvenance::NativeLateralIbis,
                "{}",
                p.id.as_str()
            );
            assert_eq!(p_dit, ShiftProvenance::ExperimentalAxialOnIbis);
            assert_eq!(p_ver, ShiftProvenance::ExperimentalAxialOnIbis);
        } else {
            assert_eq!(p_lat, ShiftProvenance::SimulatedWhatIf, "{}", p.id.as_str());
            assert_eq!(p_dit, ShiftProvenance::SimulatedWhatIf);
            assert_eq!(p_ver, ShiftProvenance::SimulatedWhatIf);
        }
    }

    // Macro-to-Street exceeds ±160 µm by ~10x: AxialVernierTrim MUST stay <= 160 µm, hand off
    // coarse travel to the main lens motor, and bill strictly positive coil energy.
    let mut req = base_req(0, SceneKind::MacroToStreetJump);
    req.trials = 30;
    req.cfg_a = AfSystemConfig::for_preset(AfPreset::FullWholeSystem);
    let mut cfg_ver = req.cfg_a;
    cfg_ver.sensor_shift = SensorShiftMode::AxialVernierTrim;
    req.cfg_b = cfg_ver;
    let rep = run_paired_batch(&req, None);
    assert_eq!(rep.system_b.total_violations(), 0);
    assert!(rep.system_b.peak_axial_shift_um <= MAX_VERNIER_STROKE_UM + 1e-6);
    assert!(
        rep.system_b.coarse_lens_handoffs >= 25,
        "expected mandatory coarse lens handoffs on macro-to-street, got {}",
        rep.system_b.coarse_lens_handoffs
    );
    assert_eq!(rep.system_a.sensor_shift_coil_mj, 0.0);
    assert!(
        rep.system_b.sensor_shift_coil_mj > 1.0,
        "expected positive voice-coil mJ billing, got {}",
        rep.system_b.sensor_shift_coil_mj
    );
    assert!(rep.system_b.est_shots_per_charge < rep.system_a.est_shots_per_charge);
    assert!(rep.system_b.sharp_per_100 >= 90.0);
}

#[test]
fn axial_micro_dither_eliminates_wrong_way_first_step_on_cdaf_and_outer_zone() {
    // 7 = ref_compact_cdaf (0% phase detect): bidirectional random start distance causes ~50%
    // wrong-way first steps without axial micro-dither, dropping sharply to ~0% with ±20 µm dither!
    let mut req = base_req(7, SceneKind::DaylightStreetPortrait);
    req.trials = 40;
    req.cfg_a = AfSystemConfig::for_preset(AfPreset::ContrastOnly);
    let mut cfg_dither = AfSystemConfig::for_preset(AfPreset::FullWholeSystem);
    cfg_dither.cross_zone_enabled = false;
    cfg_dither.sensor_shift = SensorShiftMode::AxialMicroDither;
    req.cfg_b = cfg_dither;
    let rep = run_paired_batch(&req, None);
    assert_eq!(rep.system_b.total_violations(), 0);
    assert!(rep.system_b.peak_axial_shift_um <= MAX_MICRO_DITHER_UM + 1e-6);
    assert!(rep.system_b.peak_axial_shift_um > 5.0);
    assert!(rep.system_b.sensor_shift_coil_mj > 0.5);
    assert!(
        rep.system_a.wrong_first_step_per_100 >= 20.0
            && rep.system_b.wrong_first_step_per_100 <= 5.0,
        "expected AxialMicroDither to eliminate wrong-way first step: A={:.1}, B={:.1}",
        rep.system_a.wrong_first_step_per_100,
        rep.system_b.wrong_first_step_per_100
    );
    // Under 35 mm-eq. (1.26x) pinhole framing on cam 7, the portrait fills more of A's center zone
    // than at 28 mm, yet AxialMicroDither still reaches >= 95% sharp (>= A + 10 pts) with <= 5%
    // wrong-way first steps.
    assert!(
        rep.system_b.sharp_per_100 >= 95.0
            && rep.system_b.sharp_per_100 >= rep.system_a.sharp_per_100 + 10.0,
        "expected much higher sharp rate on 0%-phase camera: A={:.1}%, B={:.1}%",
        rep.system_a.sharp_per_100,
        rep.system_b.sharp_per_100,
    );

    // Also verify phase-blind outer corner on GR III (26% phase coverage) without cross-zone borrow.
    let mut req_outer = base_req(1, SceneKind::OuterCornerPhaseBlind);
    req_outer.trials = 32;
    req_outer.cfg_b = cfg_dither;
    let rep_outer = run_paired_batch(&req_outer, None);
    assert_eq!(rep_outer.system_b.total_violations(), 0);
    assert!(rep_outer.system_b.wrong_first_step_per_100 <= 6.5);
}

#[test]
fn axial_vernier_trim_speeds_fine_settle_and_bills_coil_energy() {
    let mut req = base_req(0, SceneKind::DaylightStreetPortrait);
    req.trials = 36;
    req.cfg_a = AfSystemConfig::for_preset(AfPreset::FullWholeSystem);
    let mut cfg_ver = req.cfg_a;
    cfg_ver.sensor_shift = SensorShiftMode::AxialVernierTrim;
    req.cfg_b = cfg_ver;
    let rep = run_paired_batch(&req, None);
    assert_eq!(rep.system_b.total_violations(), 0);
    assert!(rep.system_b.peak_axial_shift_um <= MAX_VERNIER_STROKE_UM + 1e-6);
    assert!(
        rep.system_b.median_lock_ms <= rep.system_a.median_lock_ms,
        "expected vernier median lock ({:.1} ms) <= lens-only ({:.1} ms)",
        rep.system_b.median_lock_ms,
        rep.system_a.median_lock_ms
    );
    assert!(rep.system_b.pin_sharp_per_100 >= rep.system_a.pin_sharp_per_100);
    assert!(rep.system_b.sensor_shift_coil_mj > rep.system_a.sensor_shift_coil_mj + 0.5);
}

#[test]
fn lateral_ibis_recovers_horizontal_blinds_and_dim_bar_lock() {
    // Horizontal blinds: 1D masked-pixel phase is blind (hv_ratio ~ 0.03); LateralIbis half-pixel
    // orthogonal quadrature shift restores direct phase lock and beats lens-only speed/sharpness.
    let mut req = base_req(0, SceneKind::FlatBlindsAndStripes);
    req.base_pattern = PatternVariant::HorizontalBlinds;
    req.trials = 32;
    let mut phase_only = AfSystemConfig::for_preset(AfPreset::FullWholeSystem);
    phase_only.contrast_dfd_enabled = false;
    req.cfg_a = phase_only;
    let mut with_ibis = phase_only;
    with_ibis.sensor_shift = SensorShiftMode::LateralIbis;
    req.cfg_b = with_ibis;
    let rep = run_paired_batch(&req, None);
    assert_eq!(rep.system_b.total_violations(), 0);
    assert!(
        rep.system_b.sharp_per_100 > rep.system_a.sharp_per_100 + 40.0,
        "expected LateralIbis to recover horizontal-blinds lock: A={:.1}, B={:.1}",
        rep.system_a.sharp_per_100,
        rep.system_b.sharp_per_100
    );
    assert!(rep.system_b.sensor_shift_coil_mj > 0.5);

    // Dim bar with handheld tremor: 4-Stage + LateralIbis cleanly outperforms Stock.
    let mut req_dim = base_req(0, SceneKind::DimBarAndNight);
    req_dim.trials = 32;
    let mut dim_b = AfSystemConfig::for_preset(AfPreset::FullWholeSystem);
    dim_b.sensor_shift = SensorShiftMode::LateralIbis;
    req_dim.cfg_b = dim_b;
    let rep_dim = run_paired_batch(&req_dim, None);
    assert_eq!(rep_dim.system_b.total_violations(), 0);
    assert!(
        rep_dim.system_b.sharp_per_100 > rep_dim.system_a.sharp_per_100 + 15.0,
        "expected Dim Bar gain: A={:.1}, B={:.1}",
        rep_dim.system_a.sharp_per_100,
        rep_dim.system_b.sharp_per_100
    );
}

#[test]
fn obstacle_mask_ignores_fence_and_coasts_past_walking_pole_occlusion() {
    // Clutter & chain-link fence: Stock grabs fence, Full 4-Stage masks out fence & locks eye/face.
    let mut req = base_req(0, SceneKind::ClutterAndObstacles);
    req.base_obstacles = ObstacleFlags {
        glasses: true,
        fence: true,
        branches: false,
        glare: false,
        pole: false,
    };
    req.trials = 36;
    let rep = run_paired_batch(&req, None);
    assert!(
        rep.system_b.sharp_per_100 > rep.system_a.sharp_per_100 + 25.0,
        "expected obstacle mask to beat stock on fence+glasses: A={:.1}, B={:.1}",
        rep.system_a.sharp_per_100,
        rep.system_b.sharp_per_100
    );
    assert!(rep.system_b.wrong_subject_per_100 < rep.system_a.wrong_subject_per_100);

    // Walking + Passing Pole in Continuous mode: Full 4-Stage rejects pole and leads shutter lag.
    let mut req_walk = base_req(0, SceneKind::WalkingAndPoleOcclusion);
    req_walk.shooting_mode = ShootingMode::Continuous;
    req_walk.trials = 28;
    let rep_walk = run_paired_batch(&req_walk, None);
    assert_eq!(rep_walk.system_b.total_violations(), 0);
    assert!(
        rep_walk.system_b.obstacle_snaps_per_100 < rep_walk.system_a.obstacle_snaps_per_100,
        "expected fewer pole snaps: A={:.1}, B={:.1}",
        rep_walk.system_a.obstacle_snaps_per_100,
        rep_walk.system_b.obstacle_snaps_per_100
    );
}

#[test]
fn shooting_modes_battery_modes_dof_ev_custom_rgb_and_neural_containers_work() {
    // Battery modes order shots/charge monotonically: ZeroIdle >= Raise >= Continuous >> AlwaysOn.
    let mut shots = [0.0_f64; 4];
    for (i, bm) in BatteryMode::ALL.iter().copied().enumerate() {
        let mut req = base_req(0, SceneKind::DaylightStreetPortrait);
        req.battery_mode = bm;
        req.trials = 10;
        let rep = run_paired_batch(&req, None);
        shots[i] = rep.system_b.est_shots_per_charge;
    }
    assert!(
        shots[0] >= shots[1] && shots[1] >= shots[2] && shots[2] > shots[3] + 12.0,
        "{shots:?}"
    );

    // All 3 shooting modes & all 3 mask grids execute cleanly with 0 violations.
    for sm in ShootingMode::ALL {
        for mg in [
            MaskGridSize::Grid16x16,
            MaskGridSize::Grid8x8,
            MaskGridSize::Grid4x4,
        ] {
            let mut req = base_req(3, SceneKind::OuterCornerPhaseBlind); // Fuji X100VI
            req.shooting_mode = sm;
            req.cfg_b.mask_grid = mg;
            req.trials = 8;
            let rep = run_paired_batch(&req, None);
            assert_eq!(rep.system_a.total_violations(), 0);
            assert_eq!(rep.system_b.total_violations(), 0);
        }
    }

    // Thin-lens DoF physics: FF 50mm f/1.4 is dramatically shallower than GR IV 18.3mm f/8, and
    // stopping GR IV down widens DoF monotonically.
    let dof_ff = compute_dof_band(&profiles::REF_FF_DUALPIXEL, 1.4, 2.0);
    let dof_gr_open = compute_dof_band(&profiles::RICOH_GR4, 2.8, 2.0);
    let dof_gr_f8 = compute_dof_band(&profiles::RICOH_GR4, 8.0, 2.0);
    assert!((dof_ff.far_m - dof_ff.near_m) < 0.35);
    assert!((dof_gr_open.far_m - dof_gr_open.near_m) > (dof_ff.far_m - dof_ff.near_m) * 4.0);
    assert!(dof_gr_f8.far_m > dof_gr_open.far_m && dof_gr_f8.near_m < dof_gr_open.near_m);

    // Pitch-dark EV -4 & featureless flat wall abstain honestly (0 false green locks on System B).
    let mut req_flat = base_req(0, SceneKind::FlatBlindsAndStripes);
    req_flat.base_pattern = PatternVariant::FlatWall;
    req_flat.trials = 16;
    let rep_flat = run_paired_batch(&req_flat, None);
    assert_eq!(rep_flat.system_b.false_green_per_100, 0.0);
    assert_eq!(rep_flat.system_b.honest_fallback_per_100, 100.0);

    // EV +15 bright sunny + custom 128×96 RGB upload + validated PersonHead Q7 & MaskEmbedHead GRMK.
    let mut lab = DualAfLab::new();
    let mut w = OwnedPersonHeadWeights::new();
    w.fill_synthetic_seeded(0x6772_5048_0001);
    let mut q7 = vec![0u8; Q7_FILE_BYTES];
    let mut q7_arr = Box::new([0u8; Q7_FILE_BYTES]);
    w.write_q7_bytes(&mut q7_arr);
    q7.copy_from_slice(&q7_arr[..]);
    assert!(lab.weights.load_person_head_q7(&q7));
    assert!(!lab.weights.load_person_head_q7(&q7[..64]));

    let spec = MaskEmbedSpec::NANO;
    let grmk_len = spec.container_bytes().expect("valid nano spec");
    let mut grmk = vec![0u8; grmk_len];
    write_grmk_header_and_crc(&mut grmk, spec).expect("valid grmk header");
    assert!(lab.weights.load_mask_embed_grmk(&grmk));
    assert!(!lab.weights.load_mask_embed_grmk(&grmk[..16]));

    let mut rgb = vec![0u8; LV_RGB_BYTES];
    for y in 0..LV_HEIGHT {
        for x in 0..LV_WIDTH {
            let i = (y * LV_WIDTH + x) * 3;
            let stripe = if (x / 4) % 2 == 0 { 210 } else { 60 };
            rgb[i] = stripe;
            rgb[i + 1] = ((y * 2) & 0xFF) as u8;
            rgb[i + 2] = 120;
        }
    }
    assert!(lab.world.set_custom_rgb(&rgb));
    lab.world.ev_override = Some(15.0);
    lab.tap_focus(0.45, 0.42);
    for _ in 0..10 {
        lab.tick(1000.0 / 60.0);
    }
    assert_eq!(lab.sys_a.total_safety_violations(), 0);
    assert_eq!(lab.sys_b.total_safety_violations(), 0);
}

#[test]
fn ff_f14_eye_vs_shoulder_dof_stripes_blank_wall_whip_pan_and_hw_overrides() {
    use crate::plant::{compute_dof_band, resolve_camera_profile};
    use crate::scene::PatternVariant;

    // 1. Full-Frame 50mm f/1.4: locks pin-sharp on the eye with ~15 cm DoF while shoulder &
    //    background planes exhibit strictly wider physical CoC blur; stopping down to f/11 widens DoF > 7x.
    let mut lab = DualAfLab::new();
    lab.set_camera(6); // REF_FF_DUALPIXEL (50mm f/1.4)
    lab.set_scene(SceneKind::DaylightStreetPortrait);
    for _ in 0..30 {
        lab.tick(1000.0 / 60.0);
    }
    let (ff, ap14) = resolve_camera_profile(6, &lab.hw);
    let focus_m = lab.sys_b.focused_distance_m(&ff, ap14);
    let dof14 = compute_dof_band(&ff, ap14, focus_m);
    let dof11 = compute_dof_band(&ff, 11.0, focus_m);
    let (eye_coc, eye_sharp) =
        lab.sys_b
            .plane_blur_and_sharpness(&ff, ap14, lab.last_scene.subject_distance_m);
    let (shoulder_coc, _) =
        lab.sys_b
            .plane_blur_and_sharpness(&ff, ap14, lab.last_scene.shoulder_distance_m);
    let (bg_coc, _) = lab
        .sys_b
        .plane_blur_and_sharpness(&ff, ap14, lab.last_scene.bg_distance_m);
    assert!(
        eye_sharp >= 0.85,
        "FF 50mm f/1.4 should lock sharply on the iris: focus={focus_m:.3}m eye_coc={eye_coc:.1}um sharp={eye_sharp:.2}"
    );
    assert!(
        shoulder_coc > eye_coc * 1.8 && bg_coc > shoulder_coc * 3.0,
        "per-plane DoF ordering violated: eye={eye_coc:.1} shoulder={shoulder_coc:.1} bg={bg_coc:.1}"
    );
    let thick14 = dof14.far_m - dof14.near_m;
    let thick11 = dof11.far_m - dof11.near_m;
    assert!(
        thick14 < 0.22 && thick11 > thick14 * 7.0,
        "thin-lens DoF scaling violated: f/1.4={thick14:.3}m vs f/11={thick11:.3}m"
    );

    // 2. Repeating vertical stripes: anti-stripe multi-peak beats stock with 0 violations.
    lab.set_camera(0);
    lab.set_scene(SceneKind::FlatBlindsAndStripes);
    lab.world.pattern = PatternVariant::RepeatingStripes;
    lab.set_preset(0, AfPreset::SinglePointBaseline);
    lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
    let rep_stripe = lab.run_batch(24, false, 2026_7701);
    assert!(
        rep_stripe.system_b.sharp_per_100 >= rep_stripe.system_a.sharp_per_100
            && rep_stripe.system_b.safety_violations == 0
    );

    // 3. Featureless blank wall & pitch-black EV -4: zero false green locks on System B.
    lab.world.pattern = PatternVariant::FlatWall;
    lab.set_preset(1, AfPreset::FullWholeSystem);
    let rep_wall = lab.run_batch(16, false, 2026_7702);
    assert_eq!(rep_wall.system_b.false_green_per_100, 0.0);
    assert!(rep_wall.system_b.honest_fallback_per_100 >= 99.0);

    // 4. Whip-pan flush & custom hardware overrides (`0%` phase, `0.5x` motor, `LockedOff` shift).
    lab.set_camera(0);
    lab.set_scene(SceneKind::ReframeAndWhipPan);
    lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
    lab.hw.phase_area_pct = Some(0.0);
    lab.hw.motor_speed_scale = 0.5;
    lab.hw.sensor_shift_capability = SensorShiftCapability::LockedOff;
    lab.rebuild_systems(true);
    for step in 0..24 {
        if step == 10 {
            let now = lab.timestamp_ms;
            lab.world.trigger_whip_pan(now);
        }
        lab.tick(1000.0 / 60.0);
    }
    assert_eq!(lab.sys_b.shift.coil_energy_mj, 0.0);
    assert_eq!(lab.sys_b.total_safety_violations(), 0);
}

#[test]
fn tap_anywhere_stays_anchored_locks_honestly_and_never_bounces_across_all_scenes() {
    use crate::plant::{resolve_camera_profile, standard_coc_um};
    use crate::system::LockBadge;

    fn roi_center(r: [f64; 4]) -> [f64; 2] {
        [0.5 * (r[0] + r[2]), 0.5 * (r[1] + r[3])]
    }

    // 1. Portrait eye, textured café awning (4.8 m), foreground table (1.2 m), and flat sky (11 m)
    //    in both AF-S and AF-C across 90 frames (1.5 s): zero drift, zero bounce, exact plane lock.
    for mode in [ShootingMode::SingleShot, ShootingMode::Continuous] {
        for &(tx, ty, expect_dist_opt, max_drift, label) in &[
            (0.47, 0.36, Some(2.10_f64), 0.11, "portrait_eye"),
            (0.74, 0.44, Some(4.095_f64), 0.09, "cafe_midground"),
            (0.13, 0.88, Some(0.672_f64), 0.09, "fg_cafe_table"),
            (0.12, 0.10, Some(9.50_f64), 0.09, "distant_facade"),
            (0.50, 0.09, None, 0.08, "flat_open_sky"),
        ] {
            let mut lab = DualAfLab::new();
            lab.set_camera(0); // Ricoh GR IV
            lab.set_scene(SceneKind::DaylightStreetPortrait);
            lab.shooting_mode = mode;
            lab.set_preset(0, AfPreset::SinglePointBaseline);
            lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
            lab.tap_focus(tx, ty);

            let mut z_min = f64::INFINITY;
            let mut z_max = f64::NEG_INFINITY;
            let mut anchor_c: Option<[f64; 2]> = None;
            let mut max_seen_drift = 0.0_f64;
            for f in 0..90 {
                lab.tick(1000.0 / 60.0);
                let c = roi_center(lab.sys_b.active_roi);
                if f >= 2 {
                    let ref_c = *anchor_c.get_or_insert(c);
                    max_seen_drift = max_seen_drift.max((c[0] - ref_c[0]).hypot(c[1] - ref_c[1]));
                }
                if f >= 40 {
                    let z = lab.sys_b.effective_z_um();
                    z_min = z_min.min(z);
                    z_max = z_max.max(z);
                }
            }
            let (prof, ap) = resolve_camera_profile(lab.camera_idx, &lab.hw);
            let crit_half = prof.lens.critical_half_dof_um(ap);
            // Active ROI must keep covering the tapped point AND stay rock-solid (zero drift/skating).
            let r = lab.sys_b.active_roi;
            assert!(
                tx >= r[0] - 0.03 && tx <= r[2] + 0.03 && ty >= r[1] - 0.03 && ty <= r[3] + 0.03,
                "{label} ({mode:?}): final roi={r:?} no longer covers tap ({tx},{ty})"
            );
            assert!(
                max_seen_drift <= max_drift,
                "{label} ({mode:?}): tap box drifted {max_seen_drift:.3} > {max_drift:.3} from initial bind; final roi={r:?}",
            );
            let z_span = z_max - z_min;
            assert!(
                z_span <= crit_half * 1.15,
                "{label} ({mode:?}): focus bounced by {z_span:.1} um (crit_half={crit_half:.1} um)"
            );
            if let Some(target_m) = expect_dist_opt {
                let coc = lab.sys_b.plane_blur_and_sharpness(&prof, ap, target_m).0;
                let std_coc = standard_coc_um(&prof);
                assert!(
                    coc <= std_coc * 1.05,
                    "{label} ({mode:?}): expected sharp lock on {target_m}m, got focus={:.2}m coc={coc:.1}um > {std_coc:.1}um badge={:?} src={:?} kind={} roi={:?}",
                    lab.sys_b.focused_distance_m(&prof, ap),
                    lab.sys_b.badge,
                    lab.sys_b.fusion_source,
                    lab.sys_b.target_kind_code,
                    lab.sys_b.active_roi
                );
            } else {
                // Unfocusable flat sky MUST NOT claim a false green lock!
                assert_ne!(
                    lab.sys_b.badge,
                    LockBadge::Locked,
                    "{label} ({mode:?}): false green lock on featureless sky!"
                );
            }
            assert_eq!(lab.sys_b.total_safety_violations(), 0);
        }
    }

    // 2. Behind chain-link fence tap (2.3 m face behind 0.9 m fence), outer phase-blind corner tap,
    //    dim-bar face & dark-wall taps, flat blank wall tap, blinds & stripes taps.
    for &(cam, scene, pat, tx, ty, expect_sharp, label) in &[
        (
            0usize,
            SceneKind::ClutterAndObstacles,
            PatternVariant::HorizontalBlinds,
            0.50,
            0.36,
            true,
            "behind_fence_face",
        ),
        (
            0,
            SceneKind::OuterCornerPhaseBlind,
            PatternVariant::HorizontalBlinds,
            0.84,
            0.14,
            true,
            "outer_corner_eye",
        ),
        (
            0,
            SceneKind::DimBarAndNight,
            PatternVariant::HorizontalBlinds,
            0.50,
            0.36,
            true,
            "dim_bar_face",
        ),
        (
            7,
            SceneKind::DimBarAndNight,
            PatternVariant::HorizontalBlinds,
            0.50,
            0.36,
            true,
            "cdaf_dim_bar_face",
        ),
        (
            0,
            SceneKind::FlatBlindsAndStripes,
            PatternVariant::FlatWall,
            0.32,
            0.42,
            false,
            "flat_blank_wall",
        ),
        (
            0,
            SceneKind::FlatBlindsAndStripes,
            PatternVariant::HorizontalBlinds,
            0.50,
            0.50,
            true,
            "horizontal_blinds_tap",
        ),
        (
            0,
            SceneKind::FlatBlindsAndStripes,
            PatternVariant::RepeatingStripes,
            0.50,
            0.50,
            true,
            "repeating_stripes_tap",
        ),
    ] {
        let mut lab = DualAfLab::new();
        lab.set_camera(cam);
        lab.set_scene(scene);
        lab.world.pattern = pat;
        lab.shooting_mode = ShootingMode::Continuous;
        lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
        lab.tap_focus(tx, ty);
        let mut z_min = f64::INFINITY;
        let mut z_max = f64::NEG_INFINITY;
        let mut ref_c: Option<[f64; 2]> = None;
        let mut max_drift = 0.0_f64;
        for f in 0..120 {
            lab.tick(1000.0 / 60.0);
            if f >= 24 {
                let c = roi_center(lab.sys_b.active_roi);
                let rc = *ref_c.get_or_insert(c);
                max_drift = max_drift.max((c[0] - rc[0]).hypot(c[1] - rc[1]));
            }
            if f >= 60 {
                let z = lab.sys_b.effective_z_um();
                z_min = z_min.min(z);
                z_max = z_max.max(z);
            }
        }
        let (prof, ap) = resolve_camera_profile(lab.camera_idx, &lab.hw);
        let r = lab.sys_b.active_roi;
        // Final ROI must stay on the tapped point (allowing <= 0.04 * fov_scale semantic nose->eye promotion).
        let fov_s = crate::plant::pinhole_fov_scale(&prof).max(1.0);
        let promo_tol = 0.04 * fov_s;
        let drift_tol = if fov_s > 1.15 && matches!(lab.sys_b.target_kind_code, 1 | 2) {
            0.065 * fov_s
        } else {
            0.055
        };
        assert!(
            tx >= r[0] - promo_tol
                && tx <= r[2] + promo_tol
                && ty >= r[1] - promo_tol
                && ty <= r[3] + promo_tol,
            "{label}: final roi {r:?} lost tap ({tx},{ty}) (tol={promo_tol:.3})"
        );
        assert!(
            max_drift <= drift_tol,
            "{label}: tap box drifted {max_drift:.4} from initial bind (tol={drift_tol:.3}, roi={r:?})"
        );
        let crit_half = prof.lens.critical_half_dof_um(ap);
        assert!(
            (z_max - z_min) <= crit_half * 1.4,
            "{label}: continuous-AF focus bounced {:.1} um (crit_half={crit_half:.1})",
            z_max - z_min
        );
        if expect_sharp {
            let (_, sp, _) = lab.last_scene.eval_target();
            let coc = lab
                .sys_b
                .plane_blur_and_sharpness(&prof, ap, sp.distance_m)
                .0;
            assert!(
                coc <= standard_coc_um(&prof) * 1.15,
                "{label}: expected sharp lock on {:.2}m, got {:.2}m (coc={coc:.1}um badge={:?} src={:?} rc={} kind={})",
                sp.distance_m,
                lab.sys_b.focused_distance_m(&prof, ap),
                lab.sys_b.badge,
                lab.sys_b.fusion_source,
                lab.sys_b.xray.reason_code,
                lab.sys_b.target_kind_code
            );
        } else {
            assert!(
                matches!(lab.sys_b.badge, LockBadge::Failed | LockBadge::SnapFallback),
                "{label}: expected honest no-lock fallback, got {:?}",
                lab.sys_b.badge
            );
        }
        assert_eq!(lab.sys_b.total_safety_violations(), 0);
    }

    // 3. Full-Frame 50mm f/1.4 eye tap (2.10 m) vs shoulder tap (2.19 m) + clear tap (-1, -1).
    let mut lab = DualAfLab::new();
    lab.set_camera(6); // ref_ff_dualpixel 50mm f/1.4
    lab.set_scene(SceneKind::DaylightStreetPortrait);
    lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
    lab.tap_focus(0.47, 0.36);
    for _ in 0..36 {
        lab.tick(1000.0 / 60.0);
    }
    let (ff, ap) = resolve_camera_profile(lab.camera_idx, &lab.hw);
    let d_eye = lab.sys_b.focused_distance_m(&ff, ap);
    lab.tap_focus(0.80, 0.90);
    for _ in 0..36 {
        lab.tick(1000.0 / 60.0);
    }
    let d_shoulder = lab.sys_b.focused_distance_m(&ff, ap);
    assert!(
        (d_eye - 2.10).abs() < 0.05 && d_shoulder > d_eye + 0.04,
        "FF 50/1.4 eye vs shoulder tap failed: eye={d_eye:.3}m shoulder={d_shoulder:.3}m"
    );
    lab.tap_focus(-1.0, -1.0);
    assert_eq!(
        lab.telemetry()[42],
        0.0,
        "tap clear should reset global tap_active flag"
    );
}

#[test]
fn aperture_clamping_iso_dof_coupling_scene_ev_reset_and_vendor_catalog() {
    let mut lab = DualAfLab::new();
    let cat = lab.write_catalog_json().to_string();
    for required in [
        "\"vendor\":\"Ricoh\"",
        "\"vendor\":\"Fujifilm\"",
        "\"vendor\":\"Reference\"",
        "\"lensName\":",
        "\"mount\":",
        "\"sensorFormat\":\"APS-C\"",
        "\"sensorFormat\":\"Full-Frame\"",
    ] {
        assert!(cat.contains(required), "catalog missing {required}");
    }
    assert_eq!(
        crate::vendor_from_profile_id("panasonic_gm1_12_32"),
        "Panasonic"
    );
    assert_eq!(crate::vendor_from_profile_id("sony_a7iv_fe50"), "Sony");
    assert_eq!(crate::vendor_from_profile_id("nikon_z6iii"), "Nikon");
    assert_eq!(crate::vendor_from_profile_id("canon_r8"), "Canon");
    assert_eq!(crate::sensor_format_label(21.63), "Micro Four Thirds");

    // GR IV f/2.8..f/16 clamps out-of-range requests strictly to [2.8, 16.0].
    lab.set_camera(0);
    lab.set_aperture_live(Some(1.4));
    assert!((lab.telemetry()[1] - 2.8).abs() < 1e-4);
    lab.set_aperture_live(Some(32.0));
    assert!((lab.telemetry()[1] - 16.0).abs() < 1e-4);

    // XC 15-45mm f/3.5..f/22 clamps to [3.5, 22.0].
    lab.set_camera(5);
    assert!((lab.telemetry()[1] - 3.5).abs() < 1e-4);
    lab.set_aperture_live(Some(2.0));
    assert!((lab.telemetry()[1] - 3.5).abs() < 1e-4);
    lab.set_aperture_live(Some(22.0));
    assert!((lab.telemetry()[1] - 22.0).abs() < 1e-4);

    // Full-Frame 50mm f/1.4: stopping down f/1.4 -> f/5.6 -> f/11 monotonically expands DoF,
    // monotonically reduces background blur px, and monotonically raises Auto-ISO while keeping tap.
    lab.set_camera(6);
    lab.set_scene(SceneKind::DaylightStreetPortrait);
    lab.world.ev_override = Some(8.0); // Indoor café window light: Auto-ISO scales cleanly with f-stop.
    lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
    lab.tap_focus(0.47, 0.36);
    for _ in 0..24 {
        lab.tick(1000.0 / 60.0);
    }
    let t14 = *lab.telemetry();
    let b = crate::TELEM_GLOBAL_F32S + crate::TELEM_SYS_F32S;
    let dof14 = t14[b + 16] - t14[b + 15];
    let bg_blur14 = t14[b + 9];
    let iso14 = t14[b + 76];

    lab.set_aperture_live(Some(5.6));
    for _ in 0..6 {
        lab.tick(1000.0 / 60.0);
    }
    let t56 = *lab.telemetry();
    let dof56 = t56[b + 16] - t56[b + 15];
    let bg_blur56 = t56[b + 9];
    let iso56 = t56[b + 76];
    assert_eq!(
        t56[42], 1.0,
        "live aperture change must preserve active user tap"
    );
    assert!(
        dof56 > dof14 * 3.0,
        "DoF failed to widen: {dof14:.3} -> {dof56:.3}"
    );
    assert!(
        bg_blur56 < bg_blur14 * 0.45,
        "bg blur failed to tighten: {bg_blur14:.2} -> {bg_blur56:.2}"
    );
    assert!(
        iso56 > iso14,
        "ISO/exposure must respond to 4-stop aperture stop-down: {iso14} -> {iso56}"
    );

    // Switching scenes automatically resets custom EV override so dark EV never leaks across scenes.
    lab.world.ev_override = Some(-3.0);
    lab.set_scene(SceneKind::DaylightStreetPortrait);
    assert_eq!(lab.world.ev_override, None);
    assert!(lab.telemetry()[2] > 10.0);
}

#[test]
fn custom_photo_and_webcam_rgb_tap_and_flat_frame_stay_stable() {
    use crate::scene::{LV_HEIGHT, LV_RGB_BYTES, LV_WIDTH};
    use crate::system::LockBadge;

    // 1. Uniform flat-gray uploaded frame: honest LowContrast, 0 false green, 0 tap drift.
    let flat = vec![118u8; LV_RGB_BYTES];
    let mut lab = DualAfLab::new();
    lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
    lab.shooting_mode = ShootingMode::Continuous;
    assert!(lab.world.set_custom_rgb(&flat));
    lab.rebuild_systems(true);
    lab.tap_focus(0.28, 0.34);
    for _ in 0..60 {
        lab.tick(1000.0 / 60.0);
    }
    assert_ne!(
        lab.sys_b.badge,
        LockBadge::Locked,
        "flat custom RGB must never lock false-green"
    );
    let cx = 0.5 * (lab.sys_b.active_roi[0] + lab.sys_b.active_roi[2]);
    let cy = 0.5 * (lab.sys_b.active_roi[1] + lab.sys_b.active_roi[3]);
    assert!(
        (cx - 0.28).hypot(cy - 0.34) <= 0.08,
        "flat custom RGB tap drifted to ({cx:.3},{cy:.3})"
    );

    // 2. Textured custom RGB frame with localized checkerboard target at (0.72, 0.42): locks steady.
    let mut tex = vec![92u8; LV_RGB_BYTES];
    for y in 0..LV_HEIGHT {
        for x in 0..LV_WIDTH {
            let nx = x as f64 / LV_WIDTH as f64;
            let ny = y as f64 / LV_HEIGHT as f64;
            if (nx - 0.72).abs() < 0.12 && (ny - 0.42).abs() < 0.14 {
                // Natural aperiodic portrait-like features (distinct vertical/horizontal edges).
                let wave = ((x as f64 * 0.73).sin()
                    + (y as f64 * 0.61).cos()
                    + ((x * 7 + y * 13) as f64 * 0.19).sin())
                    * 58.0;
                let v = (138.0 + wave).clamp(24.0, 236.0) as u8;
                let idx = (y * LV_WIDTH + x) * 3;
                tex[idx] = v;
                tex[idx + 1] = v.saturating_sub(14);
                tex[idx + 2] = v.saturating_sub(28);
            }
        }
    }
    assert!(lab.world.set_custom_rgb(&tex));
    lab.rebuild_systems(true);
    lab.tap_focus(0.72, 0.42);
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    for f in 0..70 {
        lab.tick(1000.0 / 60.0);
        if f >= 35 {
            let z = lab.sys_b.effective_z_um();
            z_min = z_min.min(z);
            z_max = z_max.max(z);
        }
    }
    assert_eq!(
        lab.sys_b.badge,
        LockBadge::Locked,
        "textured custom RGB tap should lock cleanly"
    );
    let cx2 = 0.5 * (lab.sys_b.active_roi[0] + lab.sys_b.active_roi[2]);
    let cy2 = 0.5 * (lab.sys_b.active_roi[1] + lab.sys_b.active_roi[3]);
    assert!((cx2 - 0.72).hypot(cy2 - 0.42) <= 0.09);
    assert!(
        (z_max - z_min) <= 12.0,
        "custom RGB focus bounced {:.1} um",
        z_max - z_min
    );
    assert_eq!(lab.sys_b.total_safety_violations(), 0);
}

#[test]
fn kp_actuator_pose_parity_afs_freeze_ev_continuity_and_obstacle_bitmask() {
    use crate::plant::{
        distance_m_to_extension_um, extension_um_to_distance_m, resolve_camera_profile, LensPlant,
    };
    use crate::scene::{ObstacleFlags, LV_RGB_BYTES};
    use crate::system::LockBadge;

    // 1. LensPlant <-> KpActuatorPose exact unit parity across all 8 cameras & 0.06 m..inf
    //    (especially RICOH_GR4 inf_pulse=-130, image_plane_um_per_step=7.32 vs nominal=10.248).
    for (cam_idx, _) in profiles::ALL.iter().enumerate() {
        let (prof, ap) = resolve_camera_profile(cam_idx, &Default::default());
        let plant = LensPlant::new(&prof, 0.0, 0x51A7 + cam_idx as u64);
        let act = prof.actuator();
        let pos_min = act.pos_min_steps.min(act.pos_max_steps);
        let pos_max = act.pos_max_steps.max(pos_min + 1);
        let kp_inf = act.infinity_pos_steps.clamp(pos_min, pos_max - 1);
        let kp_ups = if prof.lens.image_plane_um_per_step > 0.0 {
            prof.lens.image_plane_um_per_step
        } else {
            prof.nominal_um_per_step()
        };
        for &d_m in &[0.06_f64, 0.12, 0.35, 0.80, 2.10, 5.00, 12.5, 999.0] {
            let z = distance_m_to_extension_um(&prof, ap, d_m);
            let pulse = plant.z_um_to_pulse(z);
            let z_plant = plant.pulse_to_z_um(pulse as f64);
            let z_kp = ((pulse - kp_inf) as f64 * kp_ups).max(0.0);
            assert!(
                (z_plant - z_kp).abs() <= 1e-6,
                "cam {cam_idx} ({}) d={d_m}: LensPlant {z_plant:.2} um != KpActuatorPose {z_kp:.2} um",
                prof.lens.name
            );
            // Single-rate adapter round-trips into physical KpActuatorPose within 1 step.
            let sr = plant.to_single_rate_pulse(&prof);
            let back = plant.from_single_rate_target(&prof, sr);
            assert!((back - plant.z_um_to_pulse(plant.true_lens_z_um())).abs() <= 1);
            let round_d = extension_um_to_distance_m(&prof, ap, z_plant);
            assert!(round_d.is_finite() && round_d > 0.04);
        }

        // Verify FullWholeSystem + SensorShift AF-C & Snap on every camera never clamp to 999 m.
        for mode in [ShootingMode::Continuous, ShootingMode::FullPressSnap] {
            let mut lab = DualAfLab::new();
            lab.set_camera(cam_idx);
            lab.set_scene(SceneKind::DaylightStreetPortrait);
            lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
            lab.shooting_mode = mode;
            for _ in 0..36 {
                lab.tick(1000.0 / 60.0);
            }
            let focused_m = lab.sys_b.focused_distance_m(&prof, ap);
            assert!(
                (1.4..3.2).contains(&focused_m),
                "cam {cam_idx} ({}) {mode:?}: bad focus distance {focused_m:.2} m (expected ~2.1 m)",
                prof.lens.name
            );
            assert_eq!(lab.sys_b.total_safety_violations(), 0);
        }
    }

    // 2. Obstacle bitmask matches web/af-lab UI contract identically (1=Glasses, 2=Fence, 4=Branches, 8=Glare).
    let g = ObstacleFlags::from_bits(1);
    let f = ObstacleFlags::from_bits(2);
    let b = ObstacleFlags::from_bits(4);
    let w = ObstacleFlags::from_bits(8);
    assert!(g.glasses && !g.fence && !g.branches && !g.glare);
    assert!(f.fence && !f.glasses && !f.branches && !f.glare);
    assert!(b.branches && !b.glasses && !b.fence && !b.glare);
    assert!(w.glare && !w.glasses && !w.fence && !w.branches);

    // 3. AF-S post-lock freezes ROI dead-still (< 0.001 norm == 0.0 px drift over 120 frames)
    //    and clear_tap() restores automatic subject focus immediately.
    let mut lab = DualAfLab::new();
    lab.set_camera(0);
    lab.set_scene(SceneKind::DaylightStreetPortrait);
    lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
    lab.shooting_mode = ShootingMode::SingleShot;
    lab.tap_focus(0.14, 0.18); // 12.5 m distant facade
    for _ in 0..24 {
        lab.tick(1000.0 / 60.0);
    }
    assert_eq!(lab.sys_b.badge, LockBadge::Locked);
    let locked_roi = lab.sys_b.active_roi;
    let locked_z = lab.sys_b.effective_z_um();
    for _ in 0..120 {
        lab.tick(1000.0 / 60.0);
        for (k, &lr) in locked_roi.iter().enumerate() {
            assert!(
                (lab.sys_b.active_roi[k] - lr).abs() < 1e-6,
                "AF-S post-lock ROI moved on edge {k}"
            );
        }
        assert!(
            (lab.sys_b.effective_z_um() - locked_z).abs() < 1e-3,
            "AF-S post-lock focus distance moved"
        );
    }
    lab.tap_focus(-1.0, -1.0);
    for _ in 0..24 {
        lab.tick(1000.0 / 60.0);
    }
    assert_eq!(lab.sys_b.badge, LockBadge::Locked);
    let (gr4, ap28) = resolve_camera_profile(0, &lab.hw);
    let auto_m = lab.sys_b.focused_distance_m(&gr4, ap28);
    assert!(
        (1.85..2.35).contains(&auto_m),
        "clear_tap failed to re-lock on ~2.1 m portrait: got {auto_m:.2} m"
    );

    // 4. Continuous monotonic EV -4..+15 scene luma (no flat +8..+13.5 plateau, no +2.0/+2.5 cliff).
    let evs = [-4.0_f64, -1.5, 1.0, 2.0, 2.5, 5.0, 8.0, 11.0, 13.5, 15.0];
    let mut lumas = Vec::with_capacity(evs.len());
    for &ev in &evs {
        lab.world.ev_override = Some(ev);
        lab.tick(1000.0 / 60.0);
        let rgb = &lab.lv_rgb;
        assert_eq!(rgb.len(), LV_RGB_BYTES);
        let sum: f64 = rgb
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| 0.299 * p[0] as f64 + 0.587 * p[1] as f64 + 0.114 * p[2] as f64)
            .sum();
        lumas.push(sum / (LV_RGB_BYTES / 3) as f64);
    }
    for i in 1..lumas.len() {
        assert!(
            lumas[i] > lumas[i - 1] + 0.8,
            "EV {} -> {} not strictly increasing: {:.2} -> {:.2}",
            evs[i - 1],
            evs[i],
            lumas[i - 1],
            lumas[i]
        );
    }
    // Transition +2.0 -> +2.5 (half stop) must be gentle (< 18 luma units, zero cliff).
    assert!(
        (lumas[4] - lumas[3]) < 18.0,
        "EV +2.0 -> +2.5 cliff detected: {:.2} -> {:.2}",
        lumas[3],
        lumas[4]
    );
}

#[test]
fn post_lock_600f_hold_cdaf_afc_servo_fence_gap_reframe_and_reset_ev() {
    let b = TELEM_GLOBAL_F32S + TELEM_SYS_F32S;

    // 1. P1.1: 600-frame post-lock AF-S hold across ALL 8 scenes (incl. sc=6 Dim Bar with
    //    AxialVernierTrim): zero silent thermal Z drop, zero post-lock coil energy creep, 0.0 mW
    //    instantaneous coil power once locked, and zero stroke/slew/duty violations; plus 600-frame
    //    AF-C across all 8 scenes with zero violations and seamless lens offload under duty cap.
    for sc in 0..8u8 {
        let mut lab = DualAfLab::new();
        lab.set_camera(0);
        lab.set_scene(SceneKind::from_u8(sc));
        lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
        lab.shooting_mode = ShootingMode::SingleShot;
        let mut locked_state: Option<(f32, f32, f32)> = None;
        for _ in 0..600 {
            lab.tick(1000.0 / 60.0);
            let t = lab.telemetry();
            if locked_state.is_none()
                && lab.sys_b.terminal_status.is_some()
                && !lab.sys_b.lens.is_in_transit()
            {
                locked_state = Some((t[b], t[b + 20], t[b + 31]));
            }
            if let Some((d0, z0, mj0)) = locked_state {
                assert!(
                    (t[b] - d0).abs() < 1e-3,
                    "sc={sc}: post-lock AF-S focus drifted {d0:.3}m -> {:.3}m",
                    t[b]
                );
                assert!(
                    (t[b + 20] - z0).abs() < 1e-3,
                    "sc={sc}: post-lock AF-S vernier z dropped {z0:.2} -> {:.2} um",
                    t[b + 20]
                );
                assert!(
                    (t[b + 31] - mj0).abs() < 1e-3,
                    "sc={sc}: post-lock AF-S coil energy crept {mj0:.2} -> {:.2} mJ",
                    t[b + 31]
                );
                assert!(
                    t[b + 25] <= 0.01,
                    "sc={sc}: post-lock AF-S coil power did not drop to 0 mW: {:.2} mW",
                    t[b + 25]
                );
            }
        }
        let tf = lab.telemetry();
        assert_eq!(lab.sys_b.total_safety_violations(), 0, "sc={sc} AF-S viol");
        if sc == 6 {
            assert_eq!(
                tf[b + 18].round() as i32,
                2,
                "sc=6 Dim Bar dropped green Sharp lock after 600f: d={:.2}m sh={:.1}%",
                tf[b],
                tf[b + 3]
            );
            assert!(
                tf[b + 3] >= 90.0,
                "sc=6 Dim Bar sharpness {:.1}% < 90% at f=600 (d={:.2}m)",
                tf[b + 3],
                tf[b]
            );
        }

        // 600-frame AF-C run: 0 violations and finite, bounded power on every scene.
        let mut afc = DualAfLab::new();
        afc.set_camera(0);
        afc.set_scene(SceneKind::from_u8(sc));
        afc.set_preset(1, AfPreset::FullWholeSystemSensorShift);
        afc.shooting_mode = ShootingMode::Continuous;
        for _ in 0..600 {
            afc.tick(1000.0 / 60.0);
        }
        let ta = afc.telemetry();
        assert_eq!(afc.sys_b.total_safety_violations(), 0, "sc={sc} AF-C viol");
        assert!(
            ta[b + 25].is_finite() && ta[b + 25] <= 260.0,
            "sc={sc} AF-C coil power out of physical range: {:.2} mW",
            ta[b + 25]
        );
    }

    // 2. P1.2: MaskGridSize (16 / 8 / 4) wiring, all 4 BatteryMode variants, and EV reset.
    let mut g_lab = DualAfLab::new();
    for raw in [16u8, 8, 4] {
        g_lab.set_b_toggle(1, raw);
        assert_eq!(g_lab.sys_b.cfg.mask_grid as u8, raw);
    }
    assert_eq!(MaskGridSize::from_u8(0), MaskGridSize::Grid16x16);
    let mut est_by_mode = [0.0_f32; 4];
    for bm in 0..4u8 {
        let mut bl = DualAfLab::new();
        bl.battery_mode = BatteryMode::from_u8(bm);
        for _ in 0..12 {
            bl.tick(1000.0 / 60.0);
        }
        est_by_mode[usize::from(bm)] = bl.telemetry()[b + 34];
        assert!(est_by_mode[usize::from(bm)] > 50.0);
    }
    // Strict monotonic battery ordering across all 4 modes:
    // 0 (ZeroIdleReturnHome) > 1 (RaiseToShoot) > 2 (ContinuousTrack) > 3 (AlwaysOn).
    assert!(
        est_by_mode[0] > est_by_mode[1]
            && est_by_mode[1] > est_by_mode[2]
            && est_by_mode[2] > est_by_mode[3],
        "expected strictly decreasing battery shot estimates across 0..=3: {est_by_mode:?}"
    );
    g_lab.set_scene(SceneKind::DaylightStreetPortrait);
    let default_ev = g_lab.world.effective_ev();
    g_lab.world.ev_override = Some(-2.0);
    assert!((g_lab.world.effective_ev() - (-2.0)).abs() < 1e-6);
    g_lab.world.ev_override = None;
    assert!((g_lab.world.effective_ev() - default_ev).abs() < 1e-6);

    // 3. P1.3: 0%-phase camera (`cam=7` REF_COMPACT_CDAF) AF-C wired through real `af/core`
    //    `ContinuousAfServo::step_with_contrast` — acquires midground, distant background, and near
    //    foreground cleanly to green `Sharp` (`ui_badge=2`, `>= 90%`) and holds dead-still (`<= 2 um`).
    for (tx, ty, label) in [
        (0.78, 0.44, "cdaf_midground_r1"),
        (0.14, 0.18, "cdaf_background_r1"),
        (0.11, 0.93, "cdaf_foreground_r1"),
        (0.82, 0.56, "cdaf_midground"),
        (0.84, 0.22, "cdaf_background"),
        (0.13, 0.93, "cdaf_foreground"),
        (0.50, 0.36, "cdaf_portrait_face"),
    ] {
        let mut lab = DualAfLab::new();
        lab.set_camera(7);
        lab.set_scene(SceneKind::DaylightStreetPortrait);
        lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
        lab.shooting_mode = ShootingMode::Continuous;
        lab.tap_focus(tx, ty);
        let mut z_min = f64::INFINITY;
        let mut z_max = f64::NEG_INFINITY;
        for f in 0..180 {
            lab.tick(1000.0 / 60.0);
            if f >= 120 {
                let z = lab.sys_b.effective_z_um();
                z_min = z_min.min(z);
                z_max = z_max.max(z);
            }
        }
        let t = lab.telemetry();
        assert_eq!(
            t[b + 18].round() as i32,
            2,
            "{label}: expected ui_badge=2 (Sharp), got {} focus={:.2}m tgt={:.2}m sharp={:.1}%",
            t[b + 18],
            t[b],
            t[45],
            t[b + 3]
        );
        assert!(
            t[b + 3] >= 90.0,
            "{label}: sharpness {:.1}% < 90% (focus={:.2}m tgt={:.2}m)",
            t[b + 3],
            t[b],
            t[45]
        );
        assert!(
            (z_max - z_min) <= 2.0,
            "{label}: post-settle CDAF AF-C oscillated {:.1} um (expected <= 2.0 um)",
            z_max - z_min
        );
    }

    // 4. P1.3 / P1.4: Narrow fence-gap non-semantic taps in sc=3 preserve obstacle_ignore on both
    //    AF-S and AF-C so System B focuses cleanly through the 0.85 m fence onto background (12.5 m),
    //    midground (3.8 m), and foreground table (0.67 m) with >= 92% sharpness.
    for mode in [ShootingMode::SingleShot, ShootingMode::Continuous] {
        for (tx, ty, label) in [
            (0.25, 0.54, "fence_gap_bg_r1"),
            (0.84, 0.24, "fence_gap_bg"),
            (0.82, 0.56, "fence_gap_mg"),
            (0.14, 0.88, "fence_gap_fg"),
        ] {
            let mut lab = DualAfLab::new();
            lab.set_camera(0);
            lab.set_scene(SceneKind::from_u8(3));
            lab.set_preset(0, AfPreset::SinglePointBaseline);
            lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
            lab.shooting_mode = mode;
            lab.tap_focus(tx, ty);
            for _ in 0..90 {
                lab.tick(1000.0 / 60.0);
            }
            let t = lab.telemetry();
            assert_eq!(
                t[b + 18].round() as i32,
                2,
                "{label} ({mode:?}): expected Sharp, got badge={} focus={:.2}m tgt={:.2}m sh={:.1}%",
                t[b + 18],
                t[b],
                t[45],
                t[b + 3]
            );
            assert!(
                t[b + 3] >= 92.0,
                "{label} ({mode:?}): trapped on fence: focus={:.2}m tgt={:.2}m sh={:.1}%",
                t[b],
                t[45],
                t[b + 3]
            );
        }
    }

    // 5. P1.4: Tap face on sc=5 Reframe & Whip Pan, run 120f AF-C — focus stays pinned on the
    //    moving ~2.15 m face (never dragged to 12.5 m background by stale initial tap coordinates)
    //    and post-hoc eval_target() follows the tapped face (sharpness >= 95%, ui_badge = 2).
    let mut rf = DualAfLab::new();
    rf.set_camera(0);
    rf.set_scene(SceneKind::from_u8(5));
    rf.set_preset(1, AfPreset::FullWholeSystemSensorShift);
    rf.shooting_mode = ShootingMode::Continuous;
    rf.tap_focus(0.50, 0.381);
    for _ in 0..120 {
        rf.tick(1000.0 / 60.0);
    }
    let tr = rf.telemetry();
    assert!(
        (1.85..=2.50).contains(&f64::from(tr[b]))
            && (1.85..=2.50).contains(&f64::from(tr[45]))
            && tr[b + 3] >= 95.0
            && tr[b + 18].round() as i32 == 2,
        "sc=5 reframe tap pulled off face: focus={:.2}m tgt={:.2}m sh={:.1}% badge={}",
        tr[b],
        tr[45],
        tr[b + 3],
        tr[b + 18]
    );

    // 6. GR IV AF-C fresh taps converge all the way to the exact target depth (never parking early
    //    inside the wider stationary anti-wobble deadband) and P2.2 face box stays compact (head-only).
    for (tx, ty, lo_m, hi_m, label) in [
        (0.14, 0.18, 9.5_f64, 18.0_f64, "gr4_afc_bg_r1"),
        (0.78, 0.44, 3.6_f64, 4.7_f64, "gr4_afc_mg_r1"),
        (0.84, 0.22, 9.5_f64, 18.0_f64, "gr4_afc_bg"),
        (0.82, 0.56, 3.6_f64, 4.7_f64, "gr4_afc_mg"),
        (0.14, 0.88, 0.62_f64, 0.73_f64, "gr4_afc_fg"),
    ] {
        let mut lab = DualAfLab::new();
        lab.set_camera(0);
        lab.set_scene(SceneKind::DaylightStreetPortrait);
        lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
        lab.shooting_mode = ShootingMode::Continuous;
        lab.tap_focus(tx, ty);
        for _ in 0..60 {
            lab.tick(1000.0 / 60.0);
        }
        let tc = lab.telemetry();
        assert!(
            (lo_m..=hi_m).contains(&f64::from(tc[b])) && tc[b + 3] >= 95.0,
            "{label}: stayed parked instead of converging: focus={:.2}m tgt={:.2}m sharp={:.1}%",
            tc[b],
            tc[45],
            tc[b + 3]
        );
    }

    // P2.2: Portrait face/head box stays compact around the head (height < 0.34, never 0.65 tall).
    let mut ff = DualAfLab::new();
    ff.set_camera(6);
    ff.set_scene(SceneKind::DaylightStreetPortrait);
    ff.set_preset(1, AfPreset::FullWholeSystemSensorShift);
    for _ in 0..12 {
        ff.tick(1000.0 / 60.0);
    }
    let box_h = ff.sys_b.track_box[3] - ff.sys_b.track_box[1];
    assert!(
        box_h < 0.34,
        "P2.2: portrait face/eye box over-extended onto torso: {:?} (h={box_h:.3})",
        ff.sys_b.track_box
    );

    // 6. R2-P1.2: `AfCommand::MoveAndFinish { status: Locked }` (StockCamera, StockPlusMask, &
    // ContrastOnly) and `FullPressSnap` with `need_lens` advance the lens all the way to
    // `target_pulse` instead of cancelling the pending move inside `finish_single_shot`.
    let a = TELEM_GLOBAL_F32S;
    for (cam, preset, expect_move_and_finish, min_sharp, label) in [
        (
            0usize,
            AfPreset::SinglePointBaseline,
            true,
            90.0,
            "StockCamera GR4",
        ),
        (
            1usize,
            AfPreset::SinglePointBaseline,
            false,
            90.0,
            "StockCamera APSC",
        ),
        (
            0usize,
            AfPreset::UpgradedFocusLoopOnly,
            false,
            92.0,
            "UpgradedFocusLoopOnly GR4",
        ),
        (
            6usize,
            AfPreset::StockPlusMask,
            true,
            90.0,
            "StockPlusMask FF",
        ),
        (
            7usize,
            AfPreset::ContrastOnly,
            true,
            90.0,
            "ContrastOnly CDAF",
        ),
    ] {
        let mut mf = DualAfLab::new();
        mf.set_camera(cam);
        mf.set_scene(SceneKind::DaylightStreetPortrait);
        mf.set_preset(0, preset);
        mf.shooting_mode = ShootingMode::SingleShot;
        if matches!(preset, AfPreset::ContrastOnly) {
            mf.tap_focus(0.50, 0.41);
        }
        let start_pulse = mf.sys_a.lens.commanded_pulse;
        let mut pulse_on_finish_tick = None;
        let mut finished_target_pulse = None;
        for _ in 0..80 {
            mf.tick(1000.0 / 60.0);
            if mf.sys_a.terminal_status == Some(gr_af_core::AfStatus::Locked) {
                if pulse_on_finish_tick.is_none() {
                    pulse_on_finish_tick = Some(mf.sys_a.lens.commanded_pulse);
                }
                if !mf.sys_a.lens.is_in_transit() && finished_target_pulse.is_none() {
                    finished_target_pulse = Some(mf.sys_a.lens.commanded_pulse);
                }
            }
        }
        let ts = mf.telemetry();
        assert_eq!(
            mf.sys_a.terminal_status,
            Some(gr_af_core::AfStatus::Locked),
            "{label}: did not finish Locked"
        );
        if expect_move_and_finish {
            assert_ne!(
                pulse_on_finish_tick, finished_target_pulse,
                "{label}: MoveAndFinish pending move was cancelled before lens.advance"
            );
        }
        assert!(!mf.sys_a.lens.is_in_transit(), "{label}: still in transit");
        assert_ne!(
            mf.sys_a.lens.commanded_pulse, start_pulse,
            "{label}: MoveAndFinish never moved commanded_pulse"
        );
        assert_eq!(
            finished_target_pulse,
            Some(mf.sys_a.lens.commanded_pulse),
            "{label}: drifted after settling at MoveAndFinish target_pulse"
        );
        assert!(
            (1.85..=2.45).contains(&f64::from(ts[a])) && f64::from(ts[a + 3]) >= min_sharp,
            "{label}: failed to execute MoveAndFinish: d={:.2}m sh={:.1}%",
            ts[a],
            ts[a + 3]
        );
    }

    // FullPressSnap with `need_lens`: a live preview frame detects the 0.67 m foreground while
    // the lens is still near ~3 m, then `full_press_shutter()` finishes with `AfStatus::Locked`
    // and a large `> axial_limit_um` pending lens slew that must advance to completion.
    let mut snap_lab = DualAfLab::new();
    snap_lab.set_camera(0);
    snap_lab.set_scene(SceneKind::DaylightStreetPortrait);
    snap_lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
    snap_lab.shooting_mode = ShootingMode::Continuous;
    snap_lab.tap_focus(0.13, 0.88);
    snap_lab.tick(1000.0 / 60.0);
    // Park the lens back at infinity while preserving the live preview estimate at 0.67 m (~520 µm
    // > ±160 µm axial limit) so `FullPressSnap` MUST take `need_lens = true` with `status: Locked`.
    snap_lab
        .sys_b
        .lens
        .command_move(&profiles::RICOH_GR4, None, -130, 10_000);
    snap_lab.sys_b.lens.advance(&profiles::RICOH_GR4, 80.0);
    assert!(!snap_lab.sys_b.lens.is_in_transit());
    let snap_start_pulse = snap_lab.sys_b.lens.commanded_pulse;
    snap_lab.shooting_mode = ShootingMode::FullPressSnap;
    snap_lab.full_press_shutter();
    snap_lab.tick(1000.0 / 60.0);
    assert_eq!(
        snap_lab.sys_b.terminal_status,
        Some(gr_af_core::AfStatus::Locked)
    );
    assert!(
        snap_lab.sys_b.lens.is_in_transit(),
        "FullPressSnap with need_lens cancelled its pending lens slew"
    );
    let snap_pulse_on_finish = snap_lab.sys_b.lens.commanded_pulse;
    for _ in 0..24 {
        snap_lab.tick(1000.0 / 60.0);
    }
    let tsnap = snap_lab.telemetry();
    assert_ne!(
        snap_pulse_on_finish, snap_lab.sys_b.lens.commanded_pulse,
        "FullPressSnap pending lens slew never advanced to target_pulse"
    );
    assert!(!snap_lab.sys_b.lens.is_in_transit());
    assert_ne!(
        snap_lab.sys_b.lens.commanded_pulse, snap_start_pulse,
        "FullPressSnap with need_lens cancelled its pending lens move"
    );
    assert!(
        tsnap[b] < 0.90 && tsnap[b + 3] >= 90.0,
        "FullPressSnap with need_lens cancelled its lens slew: d={:.2}m sh={:.1}%",
        tsnap[b],
        tsnap[b + 3]
    );
}

#[test]
fn panasonic_gm1_gm5_240hz_contrast_profiles_catalog_clamp_energy_and_tap_convergence() {
    assert_eq!(LAB_CAMERA_PROFILES.len(), 11);
    for (i, p) in profiles::ALL.iter().enumerate() {
        assert_eq!(LAB_CAMERA_PROFILES[i].id.as_str(), p.id.as_str());
    }
    assert_eq!(LAB_CAMERA_PROFILES[8].id.as_str(), "panasonic_gm1_12_32");
    assert_eq!(
        LAB_CAMERA_PROFILES[9].id.as_str(),
        "panasonic_gm1_12_32_tele"
    );
    assert_eq!(LAB_CAMERA_PROFILES[10].id.as_str(), "panasonic_gm5_12_32");

    let mut lab = DualAfLab::new();
    let cat = lab.write_catalog_json().to_string();
    for required in [
        "\"id\":\"panasonic_gm1_12_32\"",
        "\"id\":\"panasonic_gm1_12_32_tele\"",
        "\"id\":\"panasonic_gm5_12_32\"",
        "\"vendor\":\"Panasonic\"",
        "\"sensorFormat\":\"Micro Four Thirds\"",
        "\"batteryName\":\"Panasonic DMW-BLH7 (5.0 Wh)\"",
        "\"maxContrastHz\":240",
        "\"hasIbis\":false",
        "\"hasOis\":true",
    ] {
        assert!(cat.contains(required), "catalog missing {required}");
    }

    // Verify 0% phase, no IBIS, and verified lens aperture clamping on GM1 wide (f/3.498..f/22),
    // GM1 tele (f/5.603..f/22), and GM5 wide (f/3.498..f/22, LCD-off LVF 260 shots).
    for (cam_idx, expected_min_f, expect_evf) in
        [(8usize, 3.498, false), (9, 5.603, false), (10, 3.498, true)]
    {
        let p = crate::plant::lab_camera_profile(cam_idx);
        assert_eq!(p.body.phase_detect.coverage_area_fraction(), 0.0);
        assert!(!body_has_native_ibis(p));
        assert!(p.lens.has_ois);
        assert_eq!(crate::plant::body_has_evf(p), expect_evf);

        lab.set_camera(cam_idx);
        assert!(
            (f64::from(lab.telemetry()[1]) - expected_min_f).abs() < 0.02,
            "cam {cam_idx}: initial f-stop {} != {expected_min_f}",
            lab.telemetry()[1]
        );
        assert_eq!(lab.telemetry()[3], 0.0, "cam {cam_idx}: expected 0% phase");
        // Switching from f/1.4 or f/2.8 must clamp cleanly to the lens's true maximum aperture.
        lab.set_aperture_live(Some(1.4));
        assert!(
            f64::from(lab.telemetry()[1]) >= expected_min_f - 1e-3,
            "cam {cam_idx}: f/1.4 leaked below {expected_min_f}: {}",
            lab.telemetry()[1]
        );
        lab.set_aperture_live(Some(2.8));
        assert!(
            f64::from(lab.telemetry()[1]) >= expected_min_f - 1e-3,
            "cam {cam_idx}: f/2.8 leaked below {expected_min_f}: {}",
            lab.telemetry()[1]
        );
        lab.set_aperture_live(Some(32.0));
        assert!((f64::from(lab.telemetry()[1]) - 22.0).abs() < 0.02);

        // 240 Hz contrast-only readout cadence in daylight portrait.
        lab.set_aperture_live(None);
        lab.set_scene(SceneKind::DaylightStreetPortrait);
        lab.tick(1000.0 / 60.0);
        let b_off = TELEM_GLOBAL_F32S + TELEM_SYS_F32S;
        assert!(
            lab.telemetry()[b_off + 78] >= 200.0,
            "cam {cam_idx}: expected ~240 Hz readout cadence, got {}",
            lab.telemetry()[b_off + 78]
        );
    }

    // All 8 scenes + 0 safety violations for GM1 wide (8), GM1 tele (9), and GM5 (10).
    for cam_idx in [8usize, 9, 10] {
        let mut req = base_req(cam_idx, SceneKind::DaylightStreetPortrait);
        req.all_scenes = true;
        req.trials = 32;
        req.cfg_b = AfSystemConfig::for_preset(AfPreset::FullWholeSystem);
        let rep = run_paired_batch(&req, None);
        assert_eq!(
            rep.system_a.total_violations(),
            0,
            "cam {cam_idx} A safety violations"
        );
        assert_eq!(
            rep.system_b.total_violations(),
            0,
            "cam {cam_idx} B safety violations"
        );
        assert!(
            rep.system_b.sharp_per_100 >= rep.system_a.sharp_per_100,
            "cam {cam_idx}: expected Whole-System ({:.1}) >= Stock ({:.1})",
            rep.system_b.sharp_per_100,
            rep.system_a.sharp_per_100
        );
        assert!(
            rep.system_b.sharp_per_100 >= 70.0,
            "cam {cam_idx}: expected strong Whole-System sharp/100, got {:.1}",
            rep.system_b.sharp_per_100
        );
    }

    // Verified GM5 LCD-off LVF energy & CIPA shots-per-charge accounting vs GM1 (no EVF):
    // GM1 = 230 shots, GM5 = 250 LCD / 260 EVF shots (no spurious +60 mW penalty when LCD is off).
    let bat_gm1 = crate::plant::BatteryModel::for_profile(crate::plant::lab_camera_profile(8));
    let bat_gm5 = crate::plant::BatteryModel::for_profile(crate::plant::lab_camera_profile(10));
    assert_eq!(bat_gm1.cipa_baseline_shots, 230.0);
    assert_eq!(bat_gm1.cipa_evf_shots, None);
    assert_eq!(bat_gm5.cipa_baseline_shots, 250.0);
    assert_eq!(bat_gm5.cipa_evf_shots, Some(260.0));
    for bmode in [BatteryMode::ZeroIdleReturnHome, BatteryMode::AlwaysOn] {
        let mut req_gm1 = base_req(8, SceneKind::DaylightStreetPortrait);
        req_gm1.trials = 16;
        req_gm1.battery_mode = bmode;
        req_gm1.cfg_b = AfSystemConfig::for_preset(AfPreset::FullWholeSystem);
        let mut req_gm5 = req_gm1;
        req_gm5.camera_idx = 10;

        let rep_gm1 = run_paired_batch(&req_gm1, None);
        let rep_gm5 = run_paired_batch(&req_gm5, None);
        assert!(
            (rep_gm5.system_b.total_mj_per_photo - rep_gm1.system_b.total_mj_per_photo).abs()
                < 1e-6,
            "GM5 verified 360/0 mW ({:.2} mJ) should match GM1 ({:.2} mJ) in {bmode:?}",
            rep_gm5.system_b.total_mj_per_photo,
            rep_gm1.system_b.total_mj_per_photo
        );
        assert!(
            rep_gm5.system_b.est_shots_per_charge > rep_gm1.system_b.est_shots_per_charge,
            "GM5 ({:.1} shots, 250 LCD) should rate more shots than GM1 ({:.1} shots, 230) in {bmode:?}",
            rep_gm5.system_b.est_shots_per_charge,
            rep_gm1.system_b.est_shots_per_charge
        );
    }

    // Tricky taps + AF-S / AF-C / Snap + flat-wall hold across GM1 wide (8), GM1 tele (9), GM5 (10).
    let b_off = TELEM_GLOBAL_F32S + TELEM_SYS_F32S;
    for cam_idx in [8usize, 9, 10] {
        for mode in [
            ShootingMode::SingleShot,
            ShootingMode::Continuous,
            ShootingMode::FullPressSnap,
        ] {
            let mut tap_lab = DualAfLab::new();
            tap_lab.set_camera(cam_idx);
            tap_lab.set_scene(SceneKind::DaylightStreetPortrait);
            tap_lab.set_preset(1, AfPreset::FullWholeSystem);
            tap_lab.shooting_mode = mode;
            // Textured unobstructed background building tap (~12.5 m inside each lens's FoV)
            let (bg_x, bg_y) = if cam_idx == 9 {
                (0.84, 0.42)
            } else {
                (0.84, 0.24)
            };
            tap_lab.tap_focus(bg_x, bg_y);
            if matches!(mode, ShootingMode::FullPressSnap) {
                tap_lab.full_press_shutter();
                for _ in 0..52 {
                    tap_lab.tick(1000.0 / 60.0);
                }
                let ts = tap_lab.telemetry();
                assert!(
                    ts[b_off + 3] >= 90.0 && ts[b_off] >= 4.0,
                    "cam {cam_idx} FullPressSnap bg tap: dist={:.2}m sharp={:.1}%",
                    ts[b_off],
                    ts[b_off + 3]
                );
            } else {
                for _ in 0..100 {
                    tap_lab.tick(1000.0 / 60.0);
                }
                let t0 = tap_lab.telemetry();
                let z0 = t0[b_off + 1];
                let bx0 = t0[b_off + 40];
                let by0 = t0[b_off + 41];
                assert!(
                    t0[b_off + 3] >= 90.0 && t0[b_off] >= 4.0,
                    "cam {cam_idx} {mode:?} bg tap: dist={:.2}m sharp={:.1}%",
                    t0[b_off],
                    t0[b_off + 3]
                );
                // Stationary post-lock stability: 0.00 µm z-jitter & < 2.5 px box drift over 60 frames.
                let mut max_z = z0;
                let mut min_z = z0;
                let mut max_drift_px = 0.0f32;
                for _ in 0..60 {
                    tap_lab.tick(1000.0 / 60.0);
                    let ti = tap_lab.telemetry();
                    max_z = max_z.max(ti[b_off + 1]);
                    min_z = min_z.min(ti[b_off + 1]);
                    let drift =
                        ((ti[b_off + 40] - bx0) * 640.0).hypot((ti[b_off + 41] - by0) * 480.0);
                    max_drift_px = max_drift_px.max(drift);
                }
                assert!(
                    (max_z - min_z) < 0.01,
                    "cam {cam_idx} {mode:?} post-lock jitter {:.4} µm",
                    max_z - min_z
                );
                assert!(
                    max_drift_px < 2.5,
                    "cam {cam_idx} {mode:?} box drift {max_drift_px:.2} px"
                );
            }
            assert_eq!(tap_lab.sys_b.total_safety_violations(), 0);
        }

        // Foreground (24 mm-eq. cam 8/10 where corner table is in frame; cropped out on 64 mm-eq.
        // cam 9) & portrait taps on GM1/GM5 settle sharply with 0.00 µm jitter.
        let mut fg_lab = DualAfLab::new();
        fg_lab.set_camera(cam_idx);
        fg_lab.set_scene(SceneKind::DaylightStreetPortrait);
        fg_lab.set_preset(1, AfPreset::FullWholeSystem);
        if cam_idx != 9 {
            let fg = fg_lab.last_scene.foreground_rect().unwrap();
            let cup_x = fg[0] + 0.62 * (fg[2] - fg[0]);
            let cup_y = fg[1] + 0.46 * (fg[3] - fg[1]);
            fg_lab.tap_focus(cup_x, cup_y);
            for _ in 0..100 {
                fg_lab.tick(1000.0 / 60.0);
            }
            let tf = fg_lab.telemetry();
            assert!(
                tf[b_off] < 0.90 && tf[b_off + 3] >= 90.0,
                "cam {cam_idx} fg tap: dist={:.2}m sharp={:.1}%",
                tf[b_off],
                tf[b_off + 3]
            );
            let fz0 = tf[b_off + 1];
            for _ in 0..30 {
                fg_lab.tick(1000.0 / 60.0);
                assert!(
                    (fg_lab.telemetry()[b_off + 1] - fz0).abs() < 0.01,
                    "cam {cam_idx} fg tap jitter"
                );
            }
        } else {
            let fg = fg_lab.last_scene.foreground_rect().unwrap();
            assert!(
                fg[2] <= 0.0 || fg[1] >= 1.0,
                "64 mm-eq. cam 9 must crop out wide-angle corner table: {fg:?}"
            );
            // Portrait face tap on 64 mm-eq. tele settles sharply with 0.00 µm jitter.
            fg_lab.tap_focus(0.50, 0.36);
            for _ in 0..100 {
                fg_lab.tick(1000.0 / 60.0);
            }
            let tf = fg_lab.telemetry();
            assert!(
                (tf[b_off] - 2.20).abs() < 0.25 && tf[b_off + 3] >= 90.0,
                "cam 9 portrait tap: dist={:.2}m sharp={:.1}%",
                tf[b_off],
                tf[b_off + 3]
            );
            let fz0 = tf[b_off + 1];
            for _ in 0..30 {
                fg_lab.tick(1000.0 / 60.0);
                assert!(
                    (fg_lab.telemetry()[b_off + 1] - fz0).abs() < 0.01,
                    "cam 9 portrait tap jitter"
                );
            }
        }
        assert_eq!(fg_lab.sys_b.total_safety_violations(), 0);

        // Flat-wall honest hold (never claim false green lock).
        let mut wall_lab = DualAfLab::new();
        wall_lab.set_camera(cam_idx);
        wall_lab.set_scene(SceneKind::FlatBlindsAndStripes);
        wall_lab.world.pattern = PatternVariant::FlatWall;
        wall_lab.rebuild_systems(true);
        wall_lab.set_preset(1, AfPreset::FullWholeSystem);
        for _ in 0..60 {
            wall_lab.tick(1000.0 / 60.0);
        }
        let tw = wall_lab.telemetry();
        let badge = tw[b_off + 18].round() as u32;
        assert_ne!(
            badge, 2,
            "cam {cam_idx}: blank wall must not show green Sharp lock"
        );
        assert_ne!(
            badge, 3,
            "cam {cam_idx}: blank wall must not show FalseGreen lock"
        );
        assert_eq!(wall_lab.sys_b.total_safety_violations(), 0);
    }
}

#[test]
fn split_id_and_physical_settle_ms_invariants_hold_across_all_cameras_and_modes() {
    let a_off = TELEM_GLOBAL_F32S;
    let b_off = TELEM_GLOBAL_F32S + TELEM_SYS_F32S;
    let dt = 1000.0 / 60.0;

    // 1. All 11 cameras (incl. 240 Hz Panasonic GM1/GM5 #7..#10) × all 4 focus modes:
    //    - Stock (no tracker) always reports `id_ms = None` (`NaN` in telem, never `-1` or `0`);
    //    - Whole-System + Shift reports `0 < id_ms <= settle_ms` on every settled lock;
    //    - `settle_ms` never latches while `lens.is_in_transit()` or `shift.is_axial_in_transit()`;
    //    - zero safety/slew/stroke/duty violations.
    for cam_idx in 0..LAB_CAMERA_PROFILES.len() {
        for mode in ShootingMode::ALL {
            let mut lab = DualAfLab::new();
            lab.set_camera(cam_idx);
            lab.set_scene(SceneKind::DaylightStreetPortrait);
            lab.set_preset(0, AfPreset::SinglePointBaseline);
            lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
            lab.set_shooting_mode(mode);

            if matches!(mode, ShootingMode::FullPressSnap) {
                lab.full_press_shutter();
            }
            let mut prev_st_a: Option<f64> = None;
            let mut prev_st_b: Option<f64> = None;
            for fi in 0..96 {
                if fi > 0 || !matches!(mode, ShootingMode::FullPressSnap) {
                    lab.tick(dt);
                }
                let t = lab.telemetry();
                // Stock Camera has no target ID in any mode — strictly None / NaN (never -1 or 0).
                assert!(lab.sys_a.id_ms.is_none(), "cam {cam_idx} {mode:?} A id_ms");
                assert!(t[a_off + 106].is_nan(), "cam {cam_idx} {mode:?} A telem id");
                // Never latch settle_ms on a frame where lens or axial shift is still in transit.
                if matches!(mode, ShootingMode::SingleShot | ShootingMode::FullPressSnap) {
                    if prev_st_a.is_none() && lab.sys_a.settle_ms.is_some() {
                        assert!(
                            lab.sys_a.is_optically_arrived(),
                            "cam {cam_idx} {mode:?} A latched settle_ms while still in transit"
                        );
                    }
                    if prev_st_b.is_none() && lab.sys_b.settle_ms.is_some() {
                        assert!(
                            lab.sys_b.is_optically_arrived(),
                            "cam {cam_idx} {mode:?} B latched settle_ms while still in transit"
                        );
                    }
                }
                prev_st_a = lab.sys_a.settle_ms;
                prev_st_b = lab.sys_b.settle_ms;
                if lab.sys_a.settle_ms.is_none() {
                    assert!(t[a_off + 107].is_nan());
                    assert!(t[a_off + 19].is_nan());
                }
                if lab.sys_b.settle_ms.is_none() {
                    assert!(t[b_off + 107].is_nan());
                    assert!(t[b_off + 19].is_nan());
                }
                // Check zero `-1.0` sentinel leakage across all split-latency & tracking-relock slots:
                // initial acquisition `[19, 106, 107]` is strictly `> 0` (or `NaN`); post-loss recovery
                // `[108, 109, 110, 125, 126]` is `>= 0` (or `NaN`, allowing `0.0 ms` pre-emergence recovery).
                for off in [a_off, b_off] {
                    for slot in [19usize, 106, 107] {
                        let v = t[off + slot];
                        assert!(
                            v.is_nan() || (v.is_finite() && v > 0.0),
                            "cam {cam_idx} {mode:?} slot {slot} invalid acq latency {v}"
                        );
                    }
                    for slot in [108usize, 109, 110, 125, 126] {
                        let v = t[off + slot];
                        assert!(
                            v.is_nan() || (v.is_finite() && v >= 0.0),
                            "cam {cam_idx} {mode:?} slot {slot} invalid relock latency {v}"
                        );
                    }
                }
                if let (Some(id), Some(st)) = (lab.sys_b.id_ms, lab.sys_b.settle_ms) {
                    assert!(
                        id > 0.0 && st >= id && id.is_finite() && st.is_finite(),
                        "cam {cam_idx} {mode:?}: expected 0 < id_ms ({id:.2}) <= settle_ms ({st:.2})"
                    );
                }
            }
            let id_b = lab
                .sys_b
                .id_ms
                .unwrap_or_else(|| panic!("cam {cam_idx} {mode:?}: B never latched id_ms"));
            let st_b = lab
                .sys_b
                .settle_ms
                .unwrap_or_else(|| panic!("cam {cam_idx} {mode:?}: B never latched settle_ms"));
            assert!(
                id_b > 0.0 && id_b < st_b,
                "cam {cam_idx} {mode:?}: expected 0 < id ({id_b:.2}) < settle ({st_b:.2})"
            );
            // 240 Hz Panasonic GM1/GM5 (#7..=10) achieve sub-10 ms target ID + honest physical CDAF settle.
            if (7..=10).contains(&cam_idx) {
                assert!(
                    id_b < 10.0 && id_b > 1.0,
                    "240 Hz Panasonic cam {cam_idx} {mode:?}: expected sub-10 ms id_ms, got {id_b:.2}"
                );
            }
            assert_eq!(lab.sys_a.total_safety_violations(), 0);
            assert_eq!(lab.sys_b.total_safety_violations(), 0);
        }
    }

    // 2. MoveAndFinish (`UpgradedFocusLoopOnly` BayesAfController) and `FullPressSnap` with a long
    //    motor jump MUST hold `settle_ms == None` while `lens.is_in_transit()` and include true
    //    physical motor + backlash pullback transit time.
    let mut mf_lab = DualAfLab::new();
    mf_lab.set_camera(0);
    mf_lab.set_scene(SceneKind::MacroToStreetJump);
    mf_lab.hw.motor_speed_scale = 0.45; // slow actuator so transit spans multiple frames
    mf_lab.set_preset(0, AfPreset::UpgradedFocusLoopOnly);
    mf_lab.set_preset(1, AfPreset::FullWholeSystem);
    mf_lab.set_shooting_mode(ShootingMode::FullPressSnap);
    mf_lab.full_press_shutter();
    assert!(
        mf_lab.sys_b.lens.is_in_transit(),
        "slow-motor macro->snap jump must still be in physical transit after 1 frame"
    );
    assert!(
        mf_lab.sys_b.id_ms.is_some() && mf_lab.sys_b.settle_ms.is_none(),
        "FullPressSnap must NOT latch settle_ms while lens is still in transit: id={:?} settle={:?}",
        mf_lab.sys_b.id_ms,
        mf_lab.sys_b.settle_ms
    );
    let mut transit_frames = 1u32;
    for _ in 0..30 {
        mf_lab.tick(dt);
        transit_frames += 1;
        if !mf_lab.sys_b.lens.is_in_transit() {
            break;
        }
        assert!(
            mf_lab.sys_b.settle_ms.is_none(),
            "settle_ms latched early while lens still slewing at frame {transit_frames}"
        );
    }
    let snap_settle = mf_lab.sys_b.settle_ms.expect("snap settled upon arrival");
    assert!(
        snap_settle >= f64::from(transit_frames - 1) * dt,
        "snap settle_ms ({snap_settle:.1}) shorter than physical motor transit ({} frames)",
        transit_frames
    );

    // BayesAfController MoveAndFinish on slow motor: never latches settle_ms before physical arrival.
    mf_lab.set_shooting_mode(ShootingMode::SingleShot);
    for fi in 0..60 {
        mf_lab.tick(dt);
        if mf_lab.sys_a.lens.is_in_transit() {
            assert!(
                mf_lab.sys_a.settle_ms.is_none(),
                "MoveAndFinish latched settle_ms while in transit on frame {fi}"
            );
        }
    }
    assert!(
        mf_lab.sys_a.settle_ms.unwrap_or(0.0) > 40.0,
        "slow-motor macro->street settle_ms must include true motor transit: {:?}",
        mf_lab.sys_a.settle_ms
    );

    // 3. Honest refusal (`None` / `NaN` -> `—`) on featureless Blank Wall across Single, Continuous, Tracking.
    for mode in [
        ShootingMode::SingleShot,
        ShootingMode::Continuous,
        ShootingMode::Tracking,
    ] {
        let mut wall = DualAfLab::new();
        wall.set_camera(0);
        wall.set_scene(SceneKind::FlatBlindsAndStripes);
        wall.world.pattern = PatternVariant::FlatWall;
        wall.set_preset(0, AfPreset::SinglePointBaseline);
        wall.set_preset(1, AfPreset::FullWholeSystemSensorShift);
        wall.set_shooting_mode(mode);
        for _ in 0..48 {
            wall.tick(dt);
        }
        assert!(wall.sys_a.id_ms.is_none() && wall.sys_a.settle_ms.is_none());
        assert!(
            wall.sys_b.id_ms.is_none() && wall.sys_b.settle_ms.is_none(),
            "FlatWall {mode:?} must report honest None: id={:?} settle={:?}",
            wall.sys_b.id_ms,
            wall.sys_b.settle_ms
        );
    }

    // 4. Tap-anywhere + half-press restart re-zero shared `t = 0` and latch `0 < id_ms <= settle_ms`.
    let mut tap_lab = DualAfLab::new();
    tap_lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
    for _ in 0..20 {
        tap_lab.tick(dt);
    }
    // Tap midground storefront (LandmarkTap) and near bistro cup (LandmarkTap/SpotTap).
    for [tx, ty] in [[0.82, 0.56], [0.14, 0.86]] {
        tap_lab.tap_focus(tx, ty);
        assert!(tap_lab.sys_b.id_ms.is_none() && tap_lab.sys_b.settle_ms.is_none());
        for _ in 0..36 {
            tap_lab.tick(dt);
        }
        let id = tap_lab.sys_b.id_ms.expect("tap id_ms");
        let st = tap_lab.sys_b.settle_ms.expect("tap settle_ms");
        assert!(
            id > 0.0 && id <= st,
            "tap ({tx},{ty}) id={id:.2} st={st:.2}"
        );
    }

    // 5. Default `CameraStock` System A emits real causal `medianIdMs` (face/eye detection), while
    //    untracked `SinglePointBaseline` emits `null` and tracked System B satisfies
    //    `medianIdMs <= medianSettleMs` & `slowIdMs <= slowSettleMs`.
    let rep_stock = tap_lab.run_batch_scoped(24, 1, 20_261_227);
    assert!(
        rep_stock.system_a.median_id_ms.is_some_and(|v| v > 0.0),
        "default CameraStock (GR IV) should report real causal face/eye ID time"
    );
    tap_lab.set_preset(0, AfPreset::SinglePointBaseline);
    let rep = tap_lab.run_batch_scoped(24, 1, 20_261_227);
    assert!(rep.system_a.median_id_ms.is_none() && rep.system_a.slow_p95_id_ms.is_none());
    let b_mid_id = rep.system_b.median_id_ms.expect("B median_id_ms");
    let b_p95_id = rep.system_b.slow_p95_id_ms.expect("B slow_p95_id_ms");
    let b_mid_st = rep.system_b.median_settle_ms.expect("B median_settle_ms");
    let b_p95_st = rep
        .system_b
        .slow_p95_settle_ms
        .expect("B slow_p95_settle_ms");
    assert!(b_mid_id > 0.0 && b_mid_id <= b_mid_st);
    assert!(b_p95_id >= b_mid_id && b_p95_id <= b_p95_st);
    let json = rep.to_json();
    assert!(json.contains("\"medianIdMs\":null") && !json.contains(":-1"));
}

#[test]
fn tracking_mode_six_dynamic_scenes_crossover_person_tap_and_batch_stress() {
    let dt = 1000.0 / 60.0;

    // 1. All 6 dynamic scenes × Tracking mode over 480 frames (8.0 s, >= 1.5 full multi-event loops):
    //    System B (`FullWholeSystemSensorShift`) must materially outperform System A (`StockCamera`)
    //    using 100% causal observations, with 0 safety violations.
    for &kind in &SceneKind::DYNAMIC {
        let mut lab = DualAfLab::new();
        lab.set_camera(0); // Ricoh GR IV 28mm f/2.8
        lab.set_preset(0, AfPreset::SinglePointBaseline);
        lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
        lab.set_scene(kind);
        lab.set_shooting_mode(ShootingMode::Tracking);

        for _ in 0..480 {
            lab.tick(dt);
        }
        let aa = &lab.sys_a.audit;
        let ab = &lab.sys_b.audit;
        let held_a = aa.held_pct().unwrap_or(0.0);
        let held_b = ab.held_pct().unwrap_or(0.0);
        let sharp_a = aa.sharp_pct().unwrap_or(0.0);
        let sharp_b = ab.sharp_pct().unwrap_or(0.0);
        let err_a = aa.rms_err_cm().unwrap_or(999.0);
        let err_b = ab.rms_err_cm().unwrap_or(999.0);
        assert!(
            err_b < err_a,
            "{kind:?}: err_b={err_b:.1} vs err_a={err_a:.1}"
        );
        if let (Some(rid), Some(rst)) = (ab.last_re_id_ms, ab.last_re_settle_ms) {
            assert!(
                rid >= 0.0 && rid <= rst,
                "{kind:?}: expected 0 <= re_id_ms ({rid:.2}) <= re_settle_ms ({rst:.2})"
            );
        }
        assert_eq!(lab.sys_a.total_safety_violations(), 0);
        assert_eq!(lab.sys_b.total_safety_violations(), 0);
        // On wide lateral scenes B beats A's fixed 0.24x0.28 center AF zone by >18 pp in `Held %`;
        // on near-central axial walks (`WalkingAndPoleOcclusion`, where A stays centered at 3.2..3.4 m
        // without any artificial IoU cliff but snaps focus onto the foreground pole), B beats A in
        // `Held %` (+4.6 pp on verified GR IV 5-step lash, 99.0% vs 94.4%) and dominates `Sharp %`
        // by >70 pp (97.9% vs 26.7%).
        let held_margin_ok =
            held_b > held_a + 18.0 || (held_b > held_a + 4.0 && sharp_b > sharp_a + 40.0);
        assert!(
            held_margin_ok && sharp_b > sharp_a + 12.0 && held_b >= 82.0 && sharp_b >= 75.0,
            "{kind:?}: B (held={held_b:.1}%, sharp={sharp_b:.1}%) did not materially beat A (held={held_a:.1}%, sharp={sharp_a:.1}%)"
        );
        if let (Some(rla), Some(rlb)) = (aa.mean_relock_ms(), ab.mean_relock_ms()) {
            assert!(
                rlb < rla,
                "{kind:?}: B mean relock ({rlb:.1} ms) must beat A ({rla:.1} ms)"
            );
        }
        // Note: when A drops onto a foreground fence and never recovers (`is_in_loss() == true` for
        // >5 s), A accumulates fewer discrete drop/swap entries than a system that recovers in
        // ~70 ms; B must still have strictly fewer swaps, >30 pp higher Held %, and lower error.
        let a_stuck_in_loss = aa.is_in_loss() && !ab.is_in_loss();
        assert!(
            ab.swaps <= aa.swaps
                && (ab.drops <= aa.drops || a_stuck_in_loss)
                && (ab.drops + ab.swaps <= aa.drops + aa.swaps
                    || (a_stuck_in_loss && ab.swaps < aa.swaps && held_b > held_a + 30.0))
                && err_b < err_a,
            "{kind:?}: B drops={}/swaps={}/err={err_b:.1} vs A drops={}/swaps={}/err={err_a:.1}",
            ab.drops,
            ab.swaps,
            aa.drops,
            aa.swaps
        );
    }

    // 2. Pillar & Crowd Crossover: tap Person 1 vs tap Person 2 -> B binds via causal SemanticTap
    //    and tracks the EXACT tapped person across crossover & pillar with 0 swaps, then `Auto`
    //    cleanly resets session counters and returns to primary subject.
    let mut xlab = DualAfLab::new();
    xlab.set_camera(0);
    xlab.set_preset(0, AfPreset::SinglePointBaseline);
    xlab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
    xlab.set_scene(SceneKind::PillarAndCrowdCrossover);
    xlab.set_shooting_mode(ShootingMode::Tracking);
    // Advance until Person 2 (burgundy coat, ~1.6 m) has walked smoothly in from the right edge
    // and both walkers are clearly separated (`|x1 - x2| > 0.22`) and unoccluded, then tap Person 2!
    for _ in 0..90 {
        xlab.tick(dt);
        if xlab.last_scene.distractor_present
            && (0.18..=0.82).contains(&xlab.last_scene.distractor_xy[0])
            && !xlab.last_scene.pole_occluding
            && !xlab.last_scene.distractor_occluding_primary
            && (xlab.last_scene.subject_xy[0] - xlab.last_scene.distractor_xy[0]).abs() > 0.22
        {
            break;
        }
    }
    assert!(xlab.last_scene.distractor_present);
    assert!(
        (xlab.last_scene.subject_xy[0] - xlab.last_scene.distractor_xy[0]).abs() > 0.22,
        "Person 2 and Person 1 must be cleanly separated at tap"
    );
    let p2_xy = xlab.last_scene.distractor_xy;
    xlab.tap_focus(p2_xy[0], p2_xy[1]);
    assert_eq!(xlab.sys_b.audit.visible_frames, 0, "tap resets audit");
    assert_eq!(xlab.telemetry()[58].round() as u8, 2, "bound to Person 2");
    for _ in 0..360 {
        xlab.tick(dt);
    }
    let p2_held = xlab.sys_b.audit.held_pct().unwrap_or(0.0);
    let p2_sharp = xlab.sys_b.audit.sharp_pct().unwrap_or(0.0);
    let p2_swaps = xlab.sys_b.audit.swaps;
    assert_eq!(p2_swaps, 0, "B must have 0 swaps tracking tapped Person 2");
    assert!(
        p2_held >= 85.0 && p2_sharp >= 80.0,
        "B must hold tapped Person 2 cleanly: held={p2_held:.1}% sharp={p2_sharp:.1}%"
    );

    // Now wait until Person 1 and Person 2 are well separated and unoccluded, then tap Person 1!
    for _ in 0..90 {
        if !xlab.last_scene.pole_occluding
            && !xlab.last_scene.distractor_occluding_primary
            && (xlab.last_scene.subject_xy[0] - xlab.last_scene.distractor_xy[0]).abs() > 0.22
        {
            break;
        }
        xlab.tick(dt);
    }
    let p1_xy = xlab.last_scene.subject_xy;
    xlab.tap_focus(p1_xy[0], p1_xy[1]);
    assert_eq!(xlab.sys_b.audit.visible_frames, 0, "new tap resets audit");
    assert_eq!(xlab.telemetry()[58].round() as u8, 1, "bound to Person 1");
    for _ in 0..360 {
        xlab.tick(dt);
    }
    let p1_held = xlab.sys_b.audit.held_pct().unwrap_or(0.0);
    let p1_sharp = xlab.sys_b.audit.sharp_pct().unwrap_or(0.0);
    let p1_swaps = xlab.sys_b.audit.swaps;
    assert_eq!(p1_swaps, 0, "B must have 0 swaps tracking tapped Person 1");
    assert!(
        p1_held >= 80.0 && p1_sharp >= 80.0,
        "B must hold tapped Person 1 cleanly: held={p1_held:.1}% sharp={p1_sharp:.1}%"
    );

    // Return cleanly to Auto (clears tap + resets session counters).
    xlab.tap_focus(-1.0, -1.0);
    assert_eq!(xlab.sys_b.audit.visible_frames, 0);
    assert_eq!(xlab.telemetry()[42].round() as u8, 0);
    assert_eq!(xlab.telemetry()[58].round() as u8, 0);
    for _ in 0..60 {
        xlab.tick(dt);
    }
    assert!(xlab.sys_b.id_ms.is_some() && xlab.sys_b.settle_ms.is_some());

    // 3. All 11 cameras × Tracking Stress batch (scope=2, all 6 dynamic scenes): 0 violations, B > A.
    for cam_idx in 0..LAB_CAMERA_PROFILES.len() {
        let mut blab = DualAfLab::new();
        blab.set_camera(cam_idx);
        blab.set_preset(0, AfPreset::SinglePointBaseline);
        blab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
        let trials = if cam_idx == 0 { 18 } else { 6 };
        let rep = blab.run_batch_scoped(trials, 2, 20_261_227);
        assert!(rep.tracking_stress);
        assert_eq!(rep.system_a.total_violations(), 0, "cam {cam_idx} A viol");
        assert_eq!(rep.system_b.total_violations(), 0, "cam {cam_idx} B viol");
        assert!(rep.system_a.median_id_ms.is_none());
        let bid = rep.system_b.median_id_ms.expect("tracking stress B id_ms");
        let bst = rep
            .system_b
            .median_settle_ms
            .expect("tracking stress B settle_ms");
        assert!(bid > 0.0 && bid <= bst, "cam {cam_idx} id={bid} st={bst}");
        let min_sharp_margin = if matches!(cam_idx, 7..=10) { 3.5 } else { 10.0 };
        assert!(
            rep.system_b.mean_tracking_sharp_pct.unwrap_or(0.0)
                > rep.system_a.mean_tracking_sharp_pct.unwrap_or(0.0) + min_sharp_margin
                && (trials < 18
                    || rep.system_b.mean_held_pct.unwrap_or(0.0)
                        > rep.system_a.mean_held_pct.unwrap_or(0.0) + 15.0),
            "cam {cam_idx} Tracking Stress: B held={:?}/sharp={:?} vs A held={:?}/sharp={:?}",
            rep.system_b.mean_held_pct,
            rep.system_b.mean_tracking_sharp_pct,
            rep.system_a.mean_held_pct,
            rep.system_a.mean_tracking_sharp_pct
        );
        // Zero `-1.0`, `NaN`, or `Infinity` anywhere in serialized batch JSON.
        let js = rep.to_json();
        for bad in ["NaN", "Infinity", "-1.0", ":-1"] {
            assert!(
                !js.contains(bad),
                "cam {cam_idx} bad JSON token {bad}: {js}"
            );
        }
    }

    // 4. Session reset invariants: reset, scene switch, camera switch, mode switch, tap & clear_tap
    //    all zero tracking session counters and re-arm split `id_ms` / `settle_ms` from fresh t=0.
    let mut rlab = DualAfLab::new();
    rlab.set_scene(SceneKind::PillarAndCrowdCrossover);
    rlab.set_shooting_mode(ShootingMode::Tracking);
    for _ in 0..90 {
        rlab.tick(dt);
    }
    assert!(rlab.sys_b.audit.visible_frames > 40);
    let assert_zeroed = |l: &DualAfLab, why: &str| {
        for (tag, s) in [("A", &l.sys_a), ("B", &l.sys_b)] {
            assert_eq!(s.audit.visible_frames, 0, "{why} {tag} vis");
            assert_eq!(s.audit.drops, 0, "{why} {tag} drops");
            assert_eq!(s.audit.swaps, 0, "{why} {tag} swaps");
            assert!(s.audit.held_pct().is_none(), "{why} {tag} held");
            assert!(s.audit.last_re_id_ms.is_none(), "{why} {tag} re_id");
            assert!(s.audit.last_re_settle_ms.is_none(), "{why} {tag} re_settle");
            assert!(s.id_ms.is_none(), "{why} {tag} id_ms");
            assert!(s.settle_ms.is_none(), "{why} {tag} settle_ms");
        }
    };
    rlab.tap_focus(0.52, 0.36);
    assert_zeroed(&rlab, "tap_focus");
    for _ in 0..20 {
        rlab.tick(dt);
    }
    rlab.tap_focus(-1.0, -1.0);
    assert_zeroed(&rlab, "clear_tap");
    for _ in 0..20 {
        rlab.tick(dt);
    }
    rlab.rebuild_systems(true);
    assert_zeroed(&rlab, "reset");
    for _ in 0..20 {
        rlab.tick(dt);
    }
    rlab.set_scene(SceneKind::ErraticSprintAndStop);
    assert_zeroed(&rlab, "set_scene");
    for _ in 0..20 {
        rlab.tick(dt);
    }
    rlab.set_camera(9); // Panasonic GM5 240 Hz
    assert_zeroed(&rlab, "set_camera");
    for _ in 0..20 {
        rlab.tick(dt);
    }
    rlab.set_shooting_mode(ShootingMode::Tracking);
    assert_zeroed(&rlab, "set_shooting_mode");

    // 5. 600-frame ErraticSprintAndStop dead-stop accuracy (zero stop-overshoot at 0.95, 2.95, & 4.20 m).
    let mut slab = DualAfLab::new();
    slab.set_scene(SceneKind::ErraticSprintAndStop);
    slab.set_shooting_mode(ShootingMode::Tracking);
    let (prof0, ap0) = crate::plant::resolve_camera_profile(0, &slab.hw);
    for f in 1..=600u32 {
        slab.tick(dt);
        let t_s = f as f64 * dt * 1e-3;
        let phase = t_s.rem_euclid(5.20);
        let fm = slab.sys_b.focused_distance_m(&prof0, ap0);
        if (1.72..2.24).contains(&phase) {
            assert!(
                (fm - 0.95).abs() < 0.12,
                "near 0.95m stop overshoot at f={f} (p={phase:.2}s): focus={fm:.3}m"
            );
        } else if (3.22..3.44).contains(&phase) {
            assert!(
                (fm - 2.95).abs() < 0.42,
                "mid 2.95m stop overshoot at f={f} (p={phase:.2}s): focus={fm:.3}m"
            );
        } else if t_s > 5.0 && (0.14..0.35).contains(&phase) {
            assert!(
                (fm - 4.20).abs() < 0.70,
                "far 4.20m stop overshoot at f={f} (p={phase:.2}s): focus={fm:.3}m"
            );
        }
    }
    assert_tracking_audit_coherent(&slab.sys_b.audit, None, "sprint_600f_B");
    assert!(
        slab.sys_b.audit.drops <= 1
            && !slab.sys_b.audit.is_in_loss()
            && slab.sys_b.audit.held_pct().unwrap_or(0.0) >= 98.0
    );
    assert_eq!(slab.sys_b.audit.swaps, 0);
    assert!(slab.sys_b.audit.sharp_pct().unwrap_or(0.0) >= 95.0);

    // 6. R1 regression checks:
    // (a) Zero-lens-slew axial vernier FullPressSnap includes positive `coil_ms > 0` in `settle_ms`
    //     (strictly `settle_ms > id_ms + stage34_ms`, proving `freeze_post_lock` never erases coil time).
    let mut vlab = DualAfLab::new();
    vlab.set_camera(0);
    vlab.set_scene(SceneKind::DaylightStreetPortrait);
    vlab.set_preset(0, AfPreset::FullWholeSystem);
    vlab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
    vlab.set_shooting_mode(ShootingMode::FullPressSnap);
    vlab.full_press_shutter();
    let v_id = vlab.sys_b.id_ms.expect("vernier snap id_ms");
    let v_st = vlab.sys_b.settle_ms.expect("vernier snap settle_ms");
    let v_stage34 =
        (f64::from(vlab.sys_b.xray.frame_cpu_ms) - vlab.sys_b.stage2_id_cpu_ms).max(0.18);
    assert!(
        vlab.sys_b.shift.z_um.abs() > 5.0,
        "expected vernier trim displacement, got {:.2} um",
        vlab.sys_b.shift.z_um
    );
    assert!(
        v_st > v_id + v_stage34 + 0.05,
        "vernier snap settle ({v_st:.3} ms) must include positive axial coil move beyond id ({v_id:.3}) + stage34 ({v_stage34:.3})"
    );

    // (b) FullPressSnap on WalkBehindFence preserves its locked physical `settle_ms` and never
    //     backfills `id_ms` after the snap has fired (even if a face is identified on tick 0 with
    //     `0 < id_ms <= settle_ms`, or if `id_ms` was still `None` when the snap terminated).
    let mut fsnap = DualAfLab::new();
    fsnap.set_camera(0);
    fsnap.set_scene(SceneKind::WalkBehindFence);
    fsnap.set_shooting_mode(ShootingMode::FullPressSnap);
    fsnap.full_press_shutter();
    fsnap.tick(dt);
    let snap_id = fsnap.sys_b.id_ms;
    for _ in 1..30 {
        fsnap.tick(dt);
    }
    let fst = fsnap
        .sys_b
        .settle_ms
        .expect("WalkBehindFence FullPressSnap must preserve settle_ms across post-snap ticks");
    assert!(fst > 0.0 && fsnap.sys_b.id_ms.is_none_or(|id| id > 0.0 && id <= fst));
    assert_eq!(fsnap.sys_b.id_ms, snap_id);
    // Also verify post-snap non-backfill when no tick-0 ID was recorded before snap termination.
    fsnap.sys_b.id_ms = None;
    for _ in 0..10 {
        fsnap.tick(dt);
    }
    assert_eq!(
        (fsnap.sys_b.id_ms, fsnap.sys_b.settle_ms),
        (None, Some(fst))
    );

    // (c) Static SingleShot batch omits tracking-only retention stats (`mean_held_pct == None`).
    let mut sbatch = DualAfLab::new();
    sbatch.set_scene(SceneKind::DaylightStreetPortrait);
    sbatch.set_shooting_mode(ShootingMode::SingleShot);
    let srep = sbatch.run_batch_scoped(6, 0, 20_261_227);
    assert!(!srep.tracking_stress);
    assert!(srep.system_a.mean_held_pct.is_none() && srep.system_b.mean_held_pct.is_none());
    assert!(srep.system_b.median_id_ms.is_some() && srep.system_b.median_settle_ms.is_some());

    // (d) 240 Hz Panasonic GM5 SingleShot sub-tick precision: when `sub_i == 0` commands a final
    //     `MoveAndFinish` that takes ~5..11 ms, remaining 4.17 ms sub-ticks (`sub_i = 1, 2, 3`)
    //     keep advancing the lens within the SAME 16.67 ms display frame (`settle_ms` latches on
    //     the very same frame `terminal_status` triggers instead of dropping 8.33 ms to next frame).
    let mut gm5 = DualAfLab::new();
    gm5.set_camera(9);
    gm5.set_scene(SceneKind::DaylightStreetPortrait);
    gm5.set_shooting_mode(ShootingMode::SingleShot);
    let mut done_frame: Option<u32> = None;
    let mut settled_frame: Option<u32> = None;
    for f in 1..=60u32 {
        gm5.tick(dt);
        if done_frame.is_none() && gm5.sys_a.lock_time_ms.is_some() {
            done_frame = Some(f);
        }
        if settled_frame.is_none() && gm5.sys_a.settle_ms.is_some() {
            assert!(gm5.sys_a.is_optically_arrived());
            settled_frame = Some(f);
        }
    }
    let gm5_st_a = gm5.sys_a.settle_ms.expect("gm5 A settle_ms");
    let gm5_id_b = gm5.sys_b.id_ms.expect("gm5 B id_ms");
    let gm5_st_b = gm5.sys_b.settle_ms.expect("gm5 B settle_ms");
    assert_eq!(done_frame, settled_frame);
    assert!(gm5_st_a > 0.0 && gm5_id_b > 0.0 && gm5_id_b <= gm5_st_b);
    // Also prove direct sub-tick motor advance after `sub_i == 0` finish finishes a 7 ms move in-frame:
    let (gm5_prof, _) = crate::plant::resolve_camera_profile(9, &gm5.hw);
    let dp_7ms =
        ((f64::from(gm5_prof.lens.actuator.max_velocity_sps) * 0.007).round() as i32).max(2);
    let mut gm5_sub = DualAfLab::new();
    gm5_sub.set_camera(9);
    gm5_sub.set_scene(SceneKind::DaylightStreetPortrait);
    gm5_sub.set_shooting_mode(ShootingMode::SingleShot);
    gm5_sub.sys_a.arm_pending_move_for_test(&gm5_prof, dp_7ms);
    gm5_sub.tick(dt);
    let sub_st = gm5_sub
        .sys_a
        .settle_ms
        .expect("7ms move on 240Hz GM5 must finish inside frame 0");
    assert!(
        (5.5..9.5).contains(&sub_st) && gm5_sub.sys_a.is_optically_arrived(),
        "expected ~7ms sub-frame settle inside frame 0 (not >=16.7ms), got {sub_st:.2}ms"
    );
}

/// Verifies every structural & telemetry coherence invariant on a single [`TrackingAudit`] snapshot.
fn assert_tracking_audit_coherent(
    au: &crate::system::TrackingAudit,
    telem_sys: Option<&[f32]>,
    ctx: &str,
) {
    // 1. Exact disjoint visible + behind-cover frame conservation.
    assert_eq!(
        au.visible_frames + au.occluded_frames,
        au.total_frames,
        "{ctx}: visible + occluded != total"
    );
    assert_eq!(
        au.visible_held_frames + au.occluded_held_frames,
        au.held_frames,
        "{ctx}: visible_held + occluded_held != held"
    );
    assert_eq!(
        au.visible_sharp_frames + au.occluded_sharp_frames,
        au.sharp_frames,
        "{ctx}: visible_sharp + occluded_sharp != sharp"
    );
    assert!(
        au.sharp_frames <= au.held_frames && au.held_frames <= au.total_frames,
        "{ctx}: subset violation sharp={} held={} total={}",
        au.sharp_frames,
        au.held_frames,
        au.total_frames
    );
    if let (Some(h), Some(s)) = (au.held_pct(), au.sharp_pct()) {
        assert!(
            (0.0..=100.0).contains(&s) && (0.0..=100.0).contains(&h) && s <= h + 1e-9,
            "{ctx}: pct subset violation sharp={s} held={h}"
        );
    }

    // 2. Exact Drop / Swap / Re-lock algebraic identity: `relock_count + in_loss == drops`.
    assert_eq!(
        au.relock_count + u32::from(au.is_in_loss()),
        au.drops,
        "{ctx}: relock_count ({}) + in_loss ({}) != drops ({})",
        au.relock_count,
        au.is_in_loss(),
        au.drops
    );
    if au.drops == 0 {
        assert_eq!(au.swaps, 0, "{ctx}: swaps > 0 with drops == 0");
        assert_eq!(
            au.relock_count, 0,
            "{ctx}: relock_count > 0 with drops == 0"
        );
        assert!(!au.is_in_loss(), "{ctx}: in_loss with drops == 0");
        assert!(
            au.last_re_id_ms.is_none()
                && au.last_re_settle_ms.is_none()
                && au.last_relock_ms().is_none()
                && au.mean_relock_ms().is_none()
                && au.pending_relock_ms().is_none()
                && au.pending_re_id_ms().is_none(),
            "{ctx}: finite relock with 0 drops/swaps: {au:?}"
        );
    } else {
        assert!(
            au.held_frames + 2 <= au.total_frames,
            "{ctx}: drops={} yet held={}/{}",
            au.drops,
            au.held_frames,
            au.total_frames
        );
        let h = au.held_pct().expect("held_pct after drop");
        assert!(h < 100.0, "{ctx}: drops={} yet held_pct={h}", au.drops);
    }
    if au.total_frames > 0 && au.held_frames == au.total_frames {
        assert_eq!(au.drops, 0, "{ctx}: 100% held must have 0 drops");
        assert_eq!(au.swaps, 0, "{ctx}: 100% held must have 0 swaps");
        assert!(
            au.mean_relock_ms().is_none(),
            "{ctx}: 100% held must have None relock"
        );
    }
    if au.swaps > 0 {
        assert!(
            au.drops >= 1,
            "{ctx}: swaps={} requires drops >= 1",
            au.swaps
        );
    }
    assert_eq!(
        au.last_re_id_ms.is_some(),
        au.last_re_settle_ms.is_some(),
        "{ctx}: last_re_id_ms / last_re_settle_ms pairing mismatch"
    );
    assert_eq!(
        au.relock_count > 0,
        au.last_re_settle_ms.is_some(),
        "{ctx}: relock_count / last_re_settle_ms mismatch"
    );
    if let (Some(rid), Some(rst)) = (au.last_re_id_ms, au.last_re_settle_ms) {
        assert!(
            rid.is_finite() && rst.is_finite() && rid >= 0.0 && rid <= rst,
            "{ctx}: expected 0 <= re_id ({rid}) <= re_settle ({rst})"
        );
    }
    if let Some(pend) = au.pending_relock_ms() {
        assert!(
            au.is_in_loss() && pend.is_finite() && pend >= 0.0,
            "{ctx}: bad pending {pend}"
        );
        if let Some(prid) = au.pending_re_id_ms() {
            assert!(
                prid.is_finite() && prid >= 0.0 && prid <= pend + 1e-9,
                "{ctx}: bad pending re_id {prid} > pending {pend}"
            );
        }
    } else {
        assert!(
            au.pending_re_id_ms().is_none(),
            "{ctx}: orphan pending_re_id"
        );
    }

    // 3. Packed FFI telemetry coherence (slots 108..128).
    if let Some(ts) = telem_sys {
        let td = ts[113].round() as u32;
        let tsw = ts[114].round() as u32;
        let trc = ts[118].round() as u32;
        let tin = ts[127] >= 0.5;
        assert_eq!(
            (td, tsw, trc, tin),
            (au.drops, au.swaps, au.relock_count, au.is_in_loss())
        );
        if td == 0 && tsw == 0 {
            for slot in [108usize, 109, 110, 125, 126] {
                assert!(
                    ts[slot].is_nan(),
                    "{ctx}: telem[{slot}]={} must be NaN when drops=0 & swaps=0",
                    ts[slot]
                );
            }
        }
        if tin {
            assert!(
                ts[125].is_finite() && ts[125] >= 0.0,
                "{ctx}: missing pending telem[125]"
            );
        } else {
            assert!(
                ts[125].is_nan() && ts[126].is_nan(),
                "{ctx}: stale pending telem"
            );
        }
        if trc > 0 {
            assert!(
                ts[108].is_finite()
                    && ts[109].is_finite()
                    && ts[110].is_finite()
                    && ts[108] >= 0.0
                    && ts[108] <= ts[109] + 1e-4,
                "{ctx}: bad completed relock telem {}/{}/{}",
                ts[108],
                ts[109],
                ts[110]
            );
        }
    }
}

fn synth_person_actor(cx: f64, cy: f64, dist_m: f64) -> crate::scene::GroundTruthActor {
    let scale = (2.10 / dist_m.clamp(0.65, 8.0)).clamp(0.45, 1.65);
    let hw = 0.075 * scale;
    let hh = 0.112 * scale;
    let face_box = [cx - hw, cy - hh, cx + hw, cy + hh];
    let ex = face_box[0] + 0.33 * (2.0 * hw);
    let ey = face_box[1] + 0.45 * (2.0 * hh);
    let eye_box = [
        ex - 0.024 * scale,
        ey - 0.020 * scale,
        ex + 0.024 * scale,
        ey + 0.020 * scale,
    ];
    let torso_box = [
        (cx - 0.155 * scale).max(0.01),
        face_box[3] - 0.01,
        (cx + 0.155 * scale).min(0.99),
        (face_box[3] + 0.34 * scale).min(0.99),
    ];
    let body_box = [
        face_box[0].min(torso_box[0]),
        face_box[1].min(torso_box[1]),
        face_box[2].max(torso_box[2]),
        face_box[3].max(torso_box[3]),
    ];
    crate::scene::GroundTruthActor {
        eye_box,
        face_box,
        torso_box,
        body_box,
        distance_m: dist_m,
    }
}

fn synth_person_gt(
    cx: f64,
    cy: f64,
    dist_m: f64,
    visible_frac: f64,
    other_person: Option<crate::scene::GroundTruthActor>,
    pillar: Option<crate::scene::GroundTruthOccluder>,
) -> crate::scene::AuditTarget {
    let a = synth_person_actor(cx, cy, dist_m);
    let patch_box = [cx - 0.06, cy - 0.06, cx + 0.06, cy + 0.06];
    crate::scene::AuditTarget {
        binding_code: 0,
        is_person: true,
        tapped_body: false,
        target_xy: [cx, cy],
        eye_box: a.eye_box,
        face_box: a.face_box,
        torso_box: a.torso_box,
        body_box: a.body_box,
        patch_box,
        distance_m: dist_m,
        radial_vel_m_s: 0.0,
        in_frame: true,
        visible_frac,
        occluded: visible_frac < crate::scene::GT_VISIBLE_THRESH,
        whip_pan_active: false,
        unfocusable: false,
        other_person,
        occluders: [pillar, None, None, None],
    }
}

#[test]
fn ground_truth_tracking_audit_closed_form_synthetic_oracles() {
    use crate::plant::{distance_m_to_extension_um, standard_coc_um, LAB_CAMERA_PROFILES};
    use crate::scene::{GroundTruthOccluder, GT_VISIBLE_THRESH};
    use crate::system::{PosthocFrameObs, TrackingAudit};

    let prof = LAB_CAMERA_PROFILES[0]; // Ricoh GR IV 18.3mm f/2.8
    let ap = 2.8_f64;
    let std_coc = standard_coc_um(prof);
    let coc_between = |focus_m: f64, plane_m: f64| -> f64 {
        let zf = distance_m_to_extension_um(prof, ap, focus_m);
        let zp = distance_m_to_extension_um(prof, ap, plane_m);
        prof.lens.coc_diameter_um((zf - zp).abs(), ap)
    };
    let pillar = GroundTruthOccluder {
        bbox: [0.252, 0.0, 0.348, 1.0],
        distance_m: 0.98,
        opaque: true,
    };
    let dt_ms = 1_000.0 / 60.0;

    let step_synth = |au: &mut TrackingAudit,
                      gt: &crate::scene::AuditTarget,
                      has_active_roi: bool,
                      track_box: [f64; 4],
                      focus_m: f64,
                      optically_arrived: bool,
                      tag: &str| {
        let obs = PosthocFrameObs {
            dt_ms,
            has_active_roi,
            track_box,
            optical_roi: track_box,
            focus_m,
            target_coc_um: coc_between(focus_m, gt.distance_m),
            std_coc_um: std_coc,
            optically_arrived,
            episode_settled: true,
        };
        au.record_frame(&obs, gt, |d| coc_between(focus_m, d));
        assert_tracking_audit_coherent(au, None, tag);
    };

    // (i) Seamless coast through BOTH behind-closer-crossing-person (`1.6 m` in front of `2.6 m`,
    //     including exact `(x, y)` overlap) AND solid `0.98 m` stone pillar ->
    //     `Held = 100.0%`, `Behind-cover held = 100.0%`, `Sharp = 100.0%`, `Drops = 0`, `Swaps = 0`,
    //     `Re-lock = None` (including for Eye, Face, and full-Person tracking boxes).
    {
        let mut au = TrackingAudit::default();
        let n = 120u32;
        for f in 0..n {
            let u = f64::from(f) / f64::from(n - 1);
            let p1_x = 0.72 - 0.56 * u; // walks 0.72 -> 0.16 across P2 (~0.52) and pillar (0.30)
            let p2_x = 0.32 + 0.56 * u; // opposite closer walker at 1.60 m
            let other = synth_person_actor(p2_x, 0.38, 1.60);
            let behind_person = (28..44).contains(&f); // 16 occluded behind-person frames
            let behind_pillar = (72..88).contains(&f); // 16 occluded behind-pillar frames
            let vf = if behind_person || behind_pillar {
                0.0
            } else {
                1.0
            };
            let gt = synth_person_gt(p1_x, 0.35, 2.60, vf, Some(other), Some(pillar));
            // Exercise Eye box, Face box (coasting through behind-person & behind-pillar), and Person box.
            let tb = if f < 15 {
                gt.eye_box
            } else if f >= 105 {
                gt.body_box
            } else {
                gt.face_box
            };
            step_synth(&mut au, &gt, true, tb, 2.60, true, "case_i_seamless");
        }
        assert_eq!(
            (au.total_frames, au.visible_frames, au.occluded_frames),
            (120, 88, 32)
        );
        assert_eq!(
            (au.held_pct(), au.visible_held_pct(), au.occluded_held_pct()),
            (Some(100.0), Some(100.0), Some(100.0))
        );
        assert_eq!(au.sharp_pct(), Some(100.0));
        assert_eq!((au.drops, au.swaps, au.relock_count), (0, 0, 0));
        assert!(
            au.last_re_id_ms.is_none()
                && au.last_re_settle_ms.is_none()
                && au.mean_relock_ms().is_none()
        );
        assert!(au.rms_err_cm().unwrap() < 1e-6);
    }

    // (ii) Swap onto closer `1.60 m` crossing person during overlap (`M_occ = 12` frames `20..32`),
    //      then recover `K` frames after separation (`t_reemerge = frame 32`):
    //      (a) Simultaneous box+focus recovery at `K = 6` -> exact `Held = 100*(N-18)/N`,
    //          `Drops = 1`, `Swaps = 1`, `Re-ID = Re-settle = Re-lock = 6 * dt_ms`.
    //      (b) Split spatial Re-ID at `K_id = 3` + lens focus settle at `K = 7` -> exact
    //          `Held = 100*(N-15)/N`, `Sharp = 100*(N-19)/N`, `Drops = 1`, `Swaps = 1`,
    //          `Re-ID = 3 * dt_ms`, `Re-settle = Re-lock = 7 * dt_ms`, `0 < Re-ID < Re-settle`.
    //      (c) Pure depth-swap onto `1.60 m` at identical `(x, y)` (incl. deep-DoF GM1 12mm f/3.5).
    for (k_id, k_settle) in [(6u32, 6u32), (3u32, 7u32)] {
        let mut au = TrackingAudit::default();
        let n = 100u32;
        let occ_start = 20u32;
        let reemerge = 32u32; // M_occ = 12
        for f in 0..n {
            let sep = (f64::from(f) - 26.0) * 0.014;
            let p1_x = (0.52 + sep).clamp(0.15, 0.85);
            let p2_x = (0.52 - sep).clamp(0.15, 0.85);
            let other = synth_person_actor(p2_x, 0.42, 1.60);
            let vf = if (occ_start..reemerge).contains(&f) {
                0.05
            } else {
                1.0
            };
            let gt = synth_person_gt(p1_x, 0.35, 2.60, vf, Some(other), None);
            let (tb, foc, arrived) = if f >= occ_start && f < reemerge + k_id {
                // Hijacked onto closer 1.60 m crossing person.
                (other.face_box, 1.60, true)
            } else if f >= reemerge + k_id && f < reemerge + k_settle {
                // Spatially re-identified P1 while lens is still slewing 1.60 m -> 2.60 m.
                (gt.face_box, 1.68, false)
            } else {
                (gt.face_box, 2.60, true)
            };
            step_synth(&mut au, &gt, true, tb, foc, arrived, "case_ii_swap");
        }
        let m_unheld = (reemerge - occ_start) + k_id;
        let m_unsharp = (reemerge - occ_start) + k_settle;
        let exp_held = 100.0 * f64::from(n - m_unheld) / f64::from(n);
        let exp_sharp = 100.0 * f64::from(n - m_unsharp) / f64::from(n);
        let exp_reid = f64::from(k_id) * dt_ms;
        let exp_relock = f64::from(k_settle) * dt_ms;
        assert!(
            (au.held_pct().unwrap() - exp_held).abs() < 1e-9,
            "held {:?} vs {exp_held}",
            au.held_pct()
        );
        assert!(
            (au.sharp_pct().unwrap() - exp_sharp).abs() < 1e-9,
            "sharp {:?} vs {exp_sharp}",
            au.sharp_pct()
        );
        assert_eq!(au.occluded_held_pct(), Some(0.0));
        assert_eq!((au.drops, au.swaps, au.relock_count), (1, 1, 1));
        let rid = au.last_re_id_ms.unwrap();
        let rst = au.last_re_settle_ms.unwrap();
        assert!((rid - exp_reid).abs() < 1e-9, "re_id {rid} vs {exp_reid}");
        assert!(
            (rst - exp_relock).abs() < 1e-9,
            "relock {rst} vs {exp_relock}"
        );
        assert!((au.mean_relock_ms().unwrap() - exp_relock).abs() < 1e-9);
        assert!(rid > 0.0 && rid <= rst);
    }
    // (ii.c) Pure depth hijack at exact `(x_1, y_1) == (x_2, y_2)` even on deep-DoF GM1 12mm f/3.5.
    {
        let gm1 = LAB_CAMERA_PROFILES[8];
        let gm1_ap = gm1.lens.min_f_number;
        let gm1_std = standard_coc_um(gm1);
        let gm1_coc = |f_m: f64, p_m: f64| {
            let zf = distance_m_to_extension_um(gm1, gm1_ap, f_m);
            let zp = distance_m_to_extension_um(gm1, gm1_ap, p_m);
            gm1.lens.coc_diameter_um((zf - zp).abs(), gm1_ap)
        };
        let mut au = TrackingAudit::default();
        for f in 0..60u32 {
            let other = synth_person_actor(0.50, 0.36, 1.60);
            let vf = if (15..25).contains(&f) { 0.0 } else { 1.0 };
            let gt = synth_person_gt(0.50, 0.36, 2.60, vf, Some(other), None);
            let foc = if (15..29).contains(&f) { 1.60 } else { 2.60 };
            let obs = PosthocFrameObs {
                dt_ms,
                has_active_roi: true,
                track_box: gt.face_box,
                optical_roi: gt.face_box,
                focus_m: foc,
                target_coc_um: gm1_coc(foc, 2.60),
                std_coc_um: gm1_std,
                optically_arrived: true,
                episode_settled: true,
            };
            au.record_frame(&obs, &gt, |d| gm1_coc(foc, d));
            assert_tracking_audit_coherent(&au, None, "case_iic_deep_dof_swap");
        }
        assert_eq!((au.drops, au.swaps, au.relock_count), (1, 1, 1));
        assert!((au.held_pct().unwrap() - 100.0 * 46.0 / 60.0).abs() < 1e-9);
        assert!((au.last_relock_ms().unwrap() - 4.0 * dt_ms).abs() < 1e-9);
    }

    // (iii) Drift off target while hidden behind solid pillar (preserving 2.60 m focus, no obstacle
    //       snap) and recover `K = 5` frames after `t_reemerge`: `Re-lock = K * dt_ms` invariant to
    //       pillar hide duration (`M_occ = 8, 24, 50`), while `Held %` drops in exact proportion to
    //       ALL unheld occluded + recovery frames! Plus pre-emergence recovery clamping to `0.0 ms`,
    //       and in-transit fly-through rejected until `optically_arrived == true`.
    for m_occ in [8u32, 24, 50] {
        let mut au = TrackingAudit::default();
        let k = 5u32;
        let occ_start = 15u32;
        let reemerge = occ_start + m_occ;
        let n = reemerge + k + 20;
        let drifted_box = [0.36, 0.30, 0.48, 0.47]; // pinned right of pillar at x=0.42
        for f in 0..n {
            let vf = if (occ_start..reemerge).contains(&f) {
                0.0
            } else {
                1.0
            };
            let gt = synth_person_gt(0.28, 0.35, 2.60, vf, None, Some(pillar));
            let tb = if (occ_start..reemerge + k).contains(&f) {
                drifted_box
            } else {
                gt.face_box
            };
            // On frame `reemerge + 2`, simulate an un-arrived fly-through on target: must NOT stop clock!
            let (tb_eff, arr) = if f == reemerge + 2 {
                (gt.face_box, false)
            } else {
                (tb, true)
            };
            step_synth(
                &mut au,
                &gt,
                true,
                tb_eff,
                2.60,
                arr,
                "case_iii_pillar_drift",
            );
        }
        // `reemerge + 2` was spatially aligned (1 frame), all other `m_occ + k - 1` frames unheld.
        let exp_held = 100.0 * f64::from(n - (m_occ + k - 1)) / f64::from(n);
        assert!((au.held_pct().unwrap() - exp_held).abs() < 1e-9);
        assert_eq!(au.occluded_held_pct(), Some(0.0));
        assert_eq!((au.drops, au.swaps, au.relock_count), (1, 0, 1));
        let exp_rl = f64::from(k) * dt_ms;
        assert!(
            (au.last_relock_ms().unwrap() - exp_rl).abs() < 1e-9,
            "m_occ={m_occ}: relock {:?} must equal K*dt={exp_rl} (never bill pillar hide!)",
            au.last_relock_ms()
        );
    }
    // (iii.b) Drift behind pillar then recover 3 frames BEFORE `t_reemerge` -> exact `0.0 ms` clamp.
    {
        let mut au = TrackingAudit::default();
        let drifted = [0.42, 0.30, 0.54, 0.47];
        for f in 0..60u32 {
            let vf = if (10..22).contains(&f) { 0.10 } else { 1.0 };
            let gt = synth_person_gt(0.28, 0.35, 2.60, vf, None, Some(pillar));
            let tb = if (10..19).contains(&f) {
                drifted
            } else {
                gt.face_box
            };
            step_synth(&mut au, &gt, true, tb, 2.60, true, "case_iiib_pre_emerge");
        }
        assert!((au.held_pct().unwrap() - 100.0 * 51.0 / 60.0).abs() < 1e-9);
        assert!((au.occluded_held_pct().unwrap() - 100.0 * 3.0 / 12.0).abs() < 1e-9);
        assert_eq!((au.drops, au.swaps, au.relock_count), (1, 0, 1));
        assert_eq!(
            (au.last_re_id_ms, au.last_re_settle_ms),
            (Some(0.0), Some(0.0))
        );
    }

    // (iv) Mid-open-frame drop (`visible_frac = 1.0 >= GT_VISIBLE_THRESH`) with `K = 8`-frame recovery
    //      -> `Held = 100*(N-K)/N`, `Drops = 1`, `Swaps = 0`, exact `Re-lock = K * dt_ms` from `t_loss`;
    //      plus isolated 1-frame noise glitch debounced (`Drops = 0`, `Re-lock = None`).
    {
        let mut au = TrackingAudit::default();
        let (n, t_loss_f, k) = (80u32, 25u32, 8u32);
        for f in 0..n {
            let gt = synth_person_gt(0.50, 0.35, 2.40, 1.0, None, None);
            assert!(gt.visible_frac >= GT_VISIBLE_THRESH);
            let lost = (t_loss_f..t_loss_f + k).contains(&f);
            step_synth(
                &mut au,
                &gt,
                !lost,
                gt.face_box,
                2.40,
                true,
                "case_iv_open_drop",
            );
        }
        assert!((au.held_pct().unwrap() - 100.0 * f64::from(n - k) / f64::from(n)).abs() < 1e-9);
        assert_eq!((au.drops, au.swaps, au.relock_count), (1, 0, 1));
        assert!((au.last_relock_ms().unwrap() - f64::from(k) * dt_ms).abs() < 1e-9);

        let mut glitch = TrackingAudit::default();
        for f in 0..50u32 {
            let gt = synth_person_gt(0.50, 0.35, 2.40, 1.0, None, None);
            step_synth(
                &mut glitch,
                &gt,
                f != 20,
                gt.face_box,
                2.40,
                true,
                "case_iv_1f_debounce",
            );
        }
        assert!((glitch.held_pct().unwrap() - 98.0).abs() < 1e-9);
        assert_eq!((glitch.drops, glitch.swaps, glitch.relock_count), (0, 0, 0));
        assert!(glitch.mean_relock_ms().is_none());
    }

    // (v) Permanent drop that never recovers -> `Held %` drops strictly monotonically every frame,
    //     `Drops = 1`, `relock_count = 0`, `last_relock_ms = None`, and live `pending_relock_ms`
    //     grows strictly monotonically (also verified after an earlier brief recovery).
    {
        let mut au = TrackingAudit::default();
        let mut prev_held = 100.0_f64;
        let mut prev_pend = 0.0_f64;
        for f in 0..120u32 {
            let gt = synth_person_gt(0.50, 0.35, 2.40, 1.0, None, None);
            let alive = f < 20;
            step_synth(
                &mut au,
                &gt,
                alive,
                gt.face_box,
                if alive { 2.40 } else { 8.0 },
                true,
                "case_v_perm",
            );
            if f >= 20 {
                let h = au.held_pct().unwrap();
                assert!(
                    h < prev_held,
                    "f={f}: held {h} did not decrease from {prev_held}"
                );
                prev_held = h;
            }
            if f >= 21 {
                assert_eq!((au.drops, au.relock_count, au.is_in_loss()), (1, 0, true));
                assert!(au.last_relock_ms().is_none() && au.mean_relock_ms().is_none());
                let p = au.pending_relock_ms().unwrap();
                assert!(
                    p > prev_pend,
                    "f={f}: pending {p} did not grow from {prev_pend}"
                );
                prev_pend = p;
            }
        }
        assert!((au.held_pct().unwrap() - 100.0 * 20.0 / 120.0).abs() < 1e-9);
        assert!((au.pending_relock_ms().unwrap() - 100.0 * dt_ms).abs() < 1e-6);

        // Prior fast 2-frame relock followed by permanent drop must still flag active unresolved loss.
        let mut au2 = TrackingAudit::default();
        for f in 0..150u32 {
            let gt = synth_person_gt(0.50, 0.35, 2.40, 1.0, None, None);
            let alive = !(10..12).contains(&f) && f < 30;
            step_synth(
                &mut au2,
                &gt,
                alive,
                gt.face_box,
                2.40,
                true,
                "case_v_second_perm",
            );
        }
        assert_eq!(
            (au2.drops, au2.relock_count, au2.is_in_loss()),
            (2, 1, true)
        );
        assert!(au2.pending_relock_ms().unwrap() >= 1_990.0);
    }

    // (vi) Fixed center box `[0.38, 0.21, 0.62, 0.49]` (0.24×0.28 around `(0.50, 0.35)`) on a
    //      linearly moving subject `x in [0.10, 0.90]` at `2.50 m` -> exact analytic fraction
    //      `|x - 0.50| <= hw` (`hw = 0.075 * 2.10 / 2.50 = 0.063`, analytic `2*0.063/0.80 = 15.75%`,
    //      never inflated to 90%!), and oversized `0.60×0.60` box + floating off-face eye box -> `0.0%`.
    {
        let fixed_box = [0.38, 0.21, 0.62, 0.49];
        let huge_box = [0.20, 0.05, 0.80, 0.65];
        let mut au_fixed = TrackingAudit::default();
        let mut au_huge = TrackingAudit::default();
        let mut au_off_eye = TrackingAudit::default();
        let n = 200u32;
        let hw = 0.075 * (2.10 / 2.50); // 0.063
        let mut analytic_hits = 0u32;
        for f in 0..n {
            let x = 0.10 + 0.80 * (f64::from(f) / f64::from(n - 1));
            if (x - 0.50).abs() <= hw {
                analytic_hits += 1;
            }
            let gt = synth_person_gt(x, 0.35, 2.50, 1.0, None, None);
            step_synth(
                &mut au_fixed,
                &gt,
                true,
                fixed_box,
                2.50,
                true,
                "case_vi_fixed",
            );
            step_synth(
                &mut au_huge,
                &gt,
                true,
                huge_box,
                2.50,
                true,
                "case_vi_huge",
            );
            // Tiny eye box floating 0.022 outside right cheek (old +0.032 pad falsely held this!).
            let off_eye = [gt.face_box[2] + 0.012, 0.34, gt.face_box[2] + 0.042, 0.365];
            step_synth(
                &mut au_off_eye,
                &gt,
                true,
                off_eye,
                2.50,
                true,
                "case_vi_off_eye",
            );
        }
        let analytic_pct = 100.0 * f64::from(analytic_hits) / f64::from(n);
        let got_pct = au_fixed.held_pct().unwrap();
        assert!(
            (got_pct - analytic_pct).abs() <= 0.5 && (14.5..=17.0).contains(&got_pct),
            "fixed center box held={got_pct:.2}% must match analytic {analytic_pct:.2}%"
        );
        assert_eq!(au_huge.held_pct(), Some(0.0), "oversized box must score 0%");
        assert_eq!(
            au_off_eye.held_pct(),
            Some(0.0),
            "off-face eye box must score 0%"
        );

        // R1 P1.2 regression: compact standard `0.24×0.28` AF zone dead-center on a distant
        // portrait (`3.16 m`, `3.17 m`, `3.38 m`, `3.40 m`, `4.20 m`) holds `100.0%` with `0` drops
        // (zero `d = 3.166 m` IoU cliff), obeys the exact `1/d` analytic center fraction on a
        // moving `4.20 m` subject (`2 * 0.0375 / 0.80 = 9.375%`), and still rejects `0.35×0.35`
        // (`tb_a = 0.1225 > 0.08`) & `0.60×0.60` unfocused boxes at `0.0%`.
        let mid_wide_box = [0.325, 0.175, 0.675, 0.525];
        for &d_far in &[3.16_f64, 3.17, 3.38, 3.40, 4.20] {
            let mut au_center = TrackingAudit::default();
            let mut au_mid_wide = TrackingAudit::default();
            let mut au_far_huge = TrackingAudit::default();
            let gt = synth_person_gt(0.50, 0.35, d_far, 1.0, None, None);
            for _ in 0..20u32 {
                step_synth(
                    &mut au_center,
                    &gt,
                    true,
                    fixed_box,
                    d_far,
                    true,
                    "far_center",
                );
                step_synth(
                    &mut au_mid_wide,
                    &gt,
                    true,
                    mid_wide_box,
                    d_far,
                    true,
                    "far_mid_wide",
                );
                step_synth(
                    &mut au_far_huge,
                    &gt,
                    true,
                    huge_box,
                    d_far,
                    true,
                    "far_huge",
                );
            }
            assert_eq!(
                (
                    au_center.held_pct(),
                    au_center.sharp_pct(),
                    au_center.drops,
                    au_center.swaps
                ),
                (Some(100.0), Some(100.0), 0, 0),
                "d={d_far}m: centered 0.24x0.28 AF zone must not suffer IoU cliff"
            );
            assert!(au_center.mean_relock_ms().is_none());
            assert_eq!(
                au_mid_wide.held_pct(),
                Some(0.0),
                "d={d_far}m: 0.35x0.35 must score 0%"
            );
            assert_eq!(
                au_far_huge.held_pct(),
                Some(0.0),
                "d={d_far}m: 0.60x0.60 must score 0%"
            );
        }
        let mut au_far_sweep = TrackingAudit::default();
        let hw_far = 0.075 * (2.10 / 4.20); // 0.0375
        let mut far_hits = 0u32;
        for f in 0..n {
            let x = 0.10 + 0.80 * (f64::from(f) / f64::from(n - 1));
            if (x - 0.50).abs() <= hw_far {
                far_hits += 1;
            }
            let gt = synth_person_gt(x, 0.35, 4.20, 1.0, None, None);
            step_synth(
                &mut au_far_sweep,
                &gt,
                true,
                fixed_box,
                4.20,
                true,
                "far_sweep",
            );
        }
        let far_exp = 100.0 * f64::from(far_hits) / f64::from(n);
        let far_got = au_far_sweep.held_pct().unwrap();
        assert!(
            (far_got - far_exp).abs() <= 0.6 && (8.5..=10.5).contains(&far_got),
            "4.2m fixed center box held={far_got:.2}% must match analytic {far_exp:.2}%"
        );

        // R1 P1.1 telemetry contract: unacquired arm past pre-acquisition grace exposes
        // `scored_frames() > 0`, `held_pct() == Some(0.0)`, `drops == 0`, `swaps == 0`, `relock == None`.
        let mut unacq = TrackingAudit::default();
        let ugt0 = synth_person_gt(0.50, 0.35, 2.40, 1.0, None, None);
        for _ in 0..12u32 {
            step_synth(
                &mut unacq,
                &ugt0,
                false,
                fixed_box,
                8.0,
                false,
                "unacq_grace",
            );
        }
        assert_eq!(
            (
                unacq.scored_frames(),
                unacq.held_pct(),
                unacq.drops,
                unacq.swaps,
                unacq.mean_relock_ms()
            ),
            (12, Some(0.0), 0, 0, None)
        );
    }

    // (vi.b) Foreground solid-pillar obstacle snap (`0.98 m` in front of `2.60 m`): counts as
    //        unheld + `Drops = 1`, `Swaps = 1` (foreground obstacle focus hijack), with exact
    //        post-emergence `Re-lock = K * dt_ms` (whereas passive pillar drift in (iii) has
    //        `Swaps = 0`). Unfocusable surface never corrupts audit totals.
    {
        let mut au = TrackingAudit::default();
        let (n, occ_start, reemerge, k) = (80u32, 20u32, 34u32, 4u32);
        let pillar_box = [0.24, 0.27, 0.36, 0.45];
        for f in 0..n {
            let vf = if (occ_start..reemerge).contains(&f) {
                0.0
            } else {
                1.0
            };
            let gt = synth_person_gt(0.28, 0.35, 2.60, vf, None, Some(pillar));
            let snapped = (occ_start..reemerge + k).contains(&f);
            step_synth(
                &mut au,
                &gt,
                true,
                if snapped { pillar_box } else { gt.face_box },
                if snapped { 0.98 } else { 2.60 },
                true,
                "case_vib_pillar_snap",
            );
        }
        assert_eq!((au.drops, au.swaps, au.relock_count), (1, 1, 1));
        assert_eq!(au.occluded_held_pct(), Some(0.0));
        assert!((au.held_pct().unwrap() - 100.0 * f64::from(n - 18) / f64::from(n)).abs() < 1e-9);
        assert!((au.last_relock_ms().unwrap() - f64::from(k) * dt_ms).abs() < 1e-9);

        let mut unfocus = TrackingAudit::default();
        let mut ugt = synth_person_gt(0.50, 0.35, 2.40, 1.0, None, None);
        ugt.unfocusable = true;
        step_synth(
            &mut unfocus,
            &ugt,
            true,
            ugt.face_box,
            2.40,
            true,
            "case_vib_unfocusable",
        );
        assert_eq!(
            (unfocus.total_frames, unfocus.drops, unfocus.swaps),
            (0, 0, 0)
        );

        // Whip-pan loss (`whip_pan_active = true` for 10 frames) + 4-frame post-pan recovery:
        // open-frame target (`visible_frac = 1.0`) clocks full loss-to-recovery `14 * dt_ms`.
        let mut whip = TrackingAudit::default();
        for f in 0..60u32 {
            let mut wgt = synth_person_gt(0.50, 0.35, 2.40, 1.0, None, None);
            wgt.whip_pan_active = (20..30).contains(&f);
            let lost = (20..34).contains(&f);
            step_synth(
                &mut whip,
                &wgt,
                !lost,
                wgt.face_box,
                if lost { 4.5 } else { 2.40 },
                true,
                "case_vib_whip",
            );
        }
        assert_eq!((whip.drops, whip.swaps, whip.relock_count), (1, 0, 1));
        assert!((whip.held_pct().unwrap() - 100.0 * 46.0 / 60.0).abs() < 1e-9);
        assert!((whip.last_relock_ms().unwrap() - 14.0 * dt_ms).abs() < 1e-9);
    }
}

#[test]
fn ground_truth_zbuffer_crossover_taps_and_every_frame_all_cameras_coherence() {
    use crate::plant::LAB_CAMERA_PROFILES;
    use crate::scene::{SceneWorld, GT_VISIBLE_THRESH};

    let dt = 1_000.0 / 60.0;
    let a_off = TELEM_GLOBAL_F32S;
    let b_off = TELEM_GLOBAL_F32S + TELEM_SYS_F32S;

    // (vii.a) Exact z-buffered `visible_frac` on `PillarAndCrowdCrossover`, `WalkBehindFence`,
    //         opaque pillar tap, asymmetric & inverted depth crossover, and out-of-frame pan.
    {
        let mut xlab = DualAfLab::new();
        xlab.set_camera(0);
        xlab.set_preset(0, AfPreset::SinglePointBaseline);
        xlab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
        xlab.set_scene(SceneKind::PillarAndCrowdCrossover);
        xlab.set_shooting_mode(ShootingMode::Tracking);

        let mut min_person_cross_vf = 1.0_f64;
        let mut saw_behind_pillar_occ = false;
        for fi in 0..320u32 {
            xlab.tick(dt);
            let sf = &xlab.last_scene;
            let gt = sf.audit_target();
            assert!(gt.in_frame && (0.0..=1.0).contains(&gt.visible_frac));
            assert_eq!(gt.occluded, gt.visible_frac < GT_VISIBLE_THRESH);
            if sf.distractor_present
                && (sf.subject_xy[0] - sf.distractor_xy[0]).abs() < 0.025
                && sf.distractor_distance_m < sf.subject_distance_m
            {
                assert!(
                    gt.visible_frac < 0.30 && gt.occluded,
                    "f={fi}: back walker P1 ({:.2}m) behind closer P2 ({:.2}m) must be z-occluded, got vf={:.2}",
                    sf.subject_distance_m,
                    sf.distractor_distance_m,
                    gt.visible_frac
                );
                min_person_cross_vf = min_person_cross_vf.min(gt.visible_frac);
            }
            if (sf.subject_xy[0] - sf.pole_x).abs() < 0.015 {
                assert!(
                    gt.visible_frac < 0.30 && gt.occluded,
                    "f={fi}: P1 behind solid 0.98m pillar must be z-occluded, got vf={:.2}",
                    gt.visible_frac
                );
                saw_behind_pillar_occ = true;
            }
            // Over the entire first behind-person occlusion (`f=0..28` on GR IV; also verified
            // through `f=60` on GR III), B coasts dead-on P1's hidden 3D path & 2.72 m depth ->
            // MUST report exact `Held=100%, Drops=0, Swaps=0, Re-lock=None` (regression oracle for
            // the `Re-lock 156 ms` with `Held 100% · Drops 0` bug!).
            if fi == 28 {
                let ab = &xlab.sys_b.audit;
                assert!(
                    ab.occluded_frames >= 8,
                    "first crossover must include occluded frames"
                );
                assert_eq!(ab.held_pct(), Some(100.0));
                assert_eq!(ab.occluded_held_pct(), Some(100.0));
                assert_eq!(ab.sharp_pct(), Some(100.0));
                assert_eq!((ab.drops, ab.swaps, ab.relock_count), (0, 0, 0));
                assert!(ab.last_relock_ms().is_none() && ab.mean_relock_ms().is_none());
                assert!(
                    xlab.telemetry()[b_off + 109].is_nan()
                        && xlab.telemetry()[b_off + 110].is_nan()
                );
            }
        }
        assert!(min_person_cross_vf <= 0.02 && saw_behind_pillar_occ);

        // Verify the full `f=0..60` first behind-person occlusion on GR III (`23.5 mm` sensor,
        // exact `1.000×` reference pinhole scale): B coasts seamlessly across P2 with
        // `Held=100%, OccludedHeld=100%, Sharp=100%, Drops=0, Swaps=0, Re-lock=None`.
        let mut gr3_xlab = DualAfLab::new();
        gr3_xlab.set_camera(1);
        gr3_xlab.set_preset(0, AfPreset::SinglePointBaseline);
        gr3_xlab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
        gr3_xlab.set_scene(SceneKind::PillarAndCrowdCrossover);
        gr3_xlab.set_shooting_mode(ShootingMode::Tracking);
        for fi in 0..=60 {
            gr3_xlab.tick(dt);
            if fi == 60 {
                let ab = &gr3_xlab.sys_b.audit;
                assert!(ab.occluded_frames >= 8);
                assert_eq!(ab.held_pct(), Some(100.0));
                assert_eq!(ab.occluded_held_pct(), Some(100.0));
                assert_eq!(ab.sharp_pct(), Some(100.0));
                assert_eq!((ab.drops, ab.swaps, ab.relock_count), (0, 0, 0));
                assert!(ab.last_relock_ms().is_none() && ab.mean_relock_ms().is_none());
                assert!(
                    gr3_xlab.telemetry()[b_off + 109].is_nan()
                        && gr3_xlab.telemetry()[b_off + 110].is_nan()
                );
            }
        }

        // Diagnostic oracle-mask ceiling across full 360-frame Pillar & Crowd Crossover (both
        // behind-person crossovers AND both solid-pillar passes): exact 100.0% Held, 100.0%
        // Behind-cover Held, 100.0% Sharp, 0 Drops, 0 Swaps, Re-lock = None.
        let mut olab = DualAfLab::new();
        olab.set_camera(0);
        olab.set_preset(1, AfPreset::PerfectMaskCeiling);
        olab.set_scene(SceneKind::PillarAndCrowdCrossover);
        olab.set_shooting_mode(ShootingMode::Tracking);
        for fi in 0..360u32 {
            olab.tick(dt);
            let t = olab.telemetry();
            assert_tracking_audit_coherent(
                &olab.sys_b.audit,
                Some(&t[b_off..b_off + TELEM_SYS_F32S]),
                &format!("oracle_crossover_{fi}"),
            );
        }
        assert!(olab.sys_b.audit.occluded_frames >= 60);
        assert_eq!(olab.sys_b.audit.held_pct(), Some(100.0));
        assert_eq!(olab.sys_b.audit.visible_held_pct(), Some(100.0));
        assert_eq!(olab.sys_b.audit.occluded_held_pct(), Some(100.0));
        assert_eq!(olab.sys_b.audit.sharp_pct(), Some(100.0));
        assert_eq!(
            (
                olab.sys_b.audit.drops,
                olab.sys_b.audit.swaps,
                olab.sys_b.audit.relock_count
            ),
            (0, 0, 0)
        );
        assert!(olab.sys_b.audit.mean_relock_ms().is_none());

        // Partial see-through wire fence has exact intermediate `visible_frac` in `[0.50, 0.80]`.
        let mut fw = SceneWorld::new(SceneKind::WalkBehindFence);
        let sf_fence = fw.evaluate(400.0, dt, 20_261_227);
        let gt_fence = sf_fence.audit_target();
        assert!(
            (0.50..=0.80).contains(&gt_fence.visible_frac) && !gt_fence.occluded,
            "see-through fence visible_frac={:.2}",
            gt_fence.visible_frac
        );

        // Out-of-frame world tap returns `in_frame == false` and `visible_frac == 0.0`, while an
        // unoccluded edge-clipped world tap (`60%` off right edge, `40%` inside `[0, 1]`) stays
        // `in_frame == true` with `visible_frac == 1.0` and `occluded == false` (R1 P2.3).
        let mut pw = SceneWorld::new(SceneKind::DaylightStreetPortrait);
        let sf0 = pw.evaluate(0.0, dt, 1);
        pw.set_tap_on_frame([0.88, 0.50], &sf0);
        pw.set_pan(0.132, 0.0); // raw_xy.x = 1.012 -> ~40% of 0.12 patch inside frame, 0 occluders
        let sf_edge = pw.evaluate(dt, dt, 1);
        let gt_edge = sf_edge.audit_target();
        assert!(
            gt_edge.in_frame && (gt_edge.visible_frac - 1.0).abs() < 1e-9 && !gt_edge.occluded,
            "unoccluded edge-clipped target must have visible_frac=1.0, got in_frame={} vf={:.2}",
            gt_edge.in_frame,
            gt_edge.visible_frac
        );
        pw.set_pan(0.30, 0.0);
        let sf_out = pw.evaluate(2.0 * dt, dt, 1);
        let gt_out = sf_out.audit_target();
        assert!(!gt_out.in_frame && gt_out.visible_frac == 0.0 && !gt_out.occluded);

        // R1 P2.1: touch-AF candidate detection + causal merged-head split bills positive CPU work
        // (strictly greater `active_cpu_mj` on the tap-bind tick than an identical untapped tick).
        let mut tap_bill = DualAfLab::new();
        let mut no_tap = DualAfLab::new();
        for l in [&mut tap_bill, &mut no_tap] {
            l.set_camera(0);
            l.set_preset(1, AfPreset::FullWholeSystemSensorShift);
            l.set_scene(SceneKind::PillarAndCrowdCrossover);
            l.set_shooting_mode(ShootingMode::Tracking);
            for _ in 0..14 {
                l.tick(dt);
            }
        }
        tap_bill.tap_focus(
            tap_bill.last_scene.subject_xy[0],
            tap_bill.last_scene.subject_xy[1],
        );
        let no_tap_before = no_tap.sys_b.active_cpu_mj;
        tap_bill.tick(dt);
        no_tap.tick(dt);
        let tap_tick_mj = tap_bill.sys_b.active_cpu_mj;
        let notap_tick_mj = no_tap.sys_b.active_cpu_mj - no_tap_before;
        assert!(
            tap_tick_mj > notap_tick_mj,
            "tap-bind tick must bill detect_candidates+split cycles: {tap_tick_mj} vs {notap_tick_mj}"
        );

        // Symmetric reversed-depth crossover: if P1 is set closer (`1.25 m`) than tapped P2 (`1.60 m`),
        // P1 occludes P2 (`visible_frac < 0.25`) when their 2D silhouettes overlap!
        let mut rw = SceneWorld::new(SceneKind::PillarAndCrowdCrossover);
        rw.set_subject_distance_m(1.25);
        let sf_sep = rw.evaluate(600.0, dt, 1);
        rw.set_tap_on_frame(sf_sep.distractor_xy, &sf_sep);
        let sf_cross = rw.evaluate(2_600.0, dt, 1);
        rw.set_subject_xy(
            sf_cross.distractor_xy[0] - sf_cross.pan_xy[0],
            sf_cross.distractor_xy[1] - sf_cross.pan_xy[1],
        );
        let sf_rev = rw.evaluate(2_616.7, dt, 1);
        let gt_rev = sf_rev.audit_target();
        assert_eq!(gt_rev.binding_code, 2);
        assert!(
            gt_rev.visible_frac < 0.25 && gt_rev.occluded,
            "closer P1 (1.25m) must z-occlude farther tapped P2 ({:.2}m), got vf={:.2}",
            gt_rev.distance_m,
            gt_rev.visible_frac
        );
    }

    // (vii.b) Tapping Person 2 (face & torso), Person 1 (face & torso), solid pillar, and storefront
    //         on `PillarAndCrowdCrossover` with every-frame coherence assertions.
    {
        // Tap Person 2 face (closer walker, crosses in front of P1 with `visible_frac == 1.0` and
        // passes behind the `0.98 m` pillar with `occluded_frames > 30`) & Person 2 torso:
        for tap_torso in [false, true] {
            let mut lab = DualAfLab::new();
            lab.set_camera(0);
            lab.set_preset(0, AfPreset::SinglePointBaseline);
            lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
            lab.set_scene(SceneKind::PillarAndCrowdCrossover);
            lab.set_shooting_mode(ShootingMode::Tracking);
            for _ in 0..35 {
                lab.tick(dt);
            }
            let xy = if tap_torso {
                [
                    lab.last_scene.distractor_xy[0],
                    0.5 * (lab.last_scene.distractor_torso_box[1]
                        + lab.last_scene.distractor_torso_box[3]),
                ]
            } else {
                lab.last_scene.distractor_xy
            };
            lab.tap_focus(xy[0], xy[1]);
            assert_eq!(lab.last_scene.audit_target().binding_code, 2);
            let mut saw_front_cross = false;
            for fi in 0..320 {
                lab.tick(dt);
                let sf = &lab.last_scene;
                let gt = sf.audit_target();
                if !tap_torso && (sf.subject_xy[0] - sf.distractor_xy[0]).abs() < 0.03 {
                    assert!(
                        (gt.visible_frac - 1.0).abs() < 1e-9 && !gt.occluded,
                        "front walker P2 crossing in front of P1 must have visible_frac=1.0, got {:.2}",
                        gt.visible_frac
                    );
                    saw_front_cross = true;
                }
                let t = lab.telemetry();
                assert_tracking_audit_coherent(
                    &lab.sys_a.audit,
                    Some(&t[a_off..a_off + TELEM_SYS_F32S]),
                    &format!("p2_{tap_torso}_A_{fi}"),
                );
                assert_tracking_audit_coherent(
                    &lab.sys_b.audit,
                    Some(&t[b_off..b_off + TELEM_SYS_F32S]),
                    &format!("p2_{tap_torso}_B_{fi}"),
                );
            }
            assert!(tap_torso || saw_front_cross);
            let ab = &lab.sys_b.audit;
            assert!(ab.occluded_frames >= 30);
            assert_eq!((ab.occluded_held_pct(), ab.swaps), (Some(100.0), 0));
            assert!(
                ab.held_pct().unwrap() >= 98.0 && ab.drops <= 1 && ab.sharp_pct().unwrap() >= 98.0,
                "p2 tap (torso={tap_torso}): held={:?} drops={} sharp={:?}",
                ab.held_pct(),
                ab.drops,
                ab.sharp_pct()
            );
        }

        // Tap Person 1 face & torso (farther walker, crosses behind closer P2 AND behind 0.98 m pillar):
        for tap_torso in [false, true] {
            let mut lab = DualAfLab::new();
            lab.set_camera(0);
            lab.set_preset(0, AfPreset::SinglePointBaseline);
            lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
            lab.set_scene(SceneKind::PillarAndCrowdCrossover);
            lab.set_shooting_mode(ShootingMode::Tracking);
            for _ in 0..240 {
                lab.tick(dt);
            }
            let xy = if tap_torso {
                [
                    lab.last_scene.subject_xy[0],
                    0.5 * (lab.last_scene.torso_box[1] + lab.last_scene.torso_box[3]),
                ]
            } else {
                lab.last_scene.subject_xy
            };
            lab.tap_focus(xy[0], xy[1]);
            assert_eq!(lab.last_scene.audit_target().binding_code, 1);
            for fi in 0..320 {
                lab.tick(dt);
                let t = lab.telemetry();
                assert_tracking_audit_coherent(
                    &lab.sys_a.audit,
                    Some(&t[a_off..a_off + TELEM_SYS_F32S]),
                    &format!("p1_{tap_torso}_A_{fi}"),
                );
                assert_tracking_audit_coherent(
                    &lab.sys_b.audit,
                    Some(&t[b_off..b_off + TELEM_SYS_F32S]),
                    &format!("p1_{tap_torso}_B_{fi}"),
                );
            }
            let ab = &lab.sys_b.audit;
            assert!(ab.occluded_frames >= 50);
            assert_eq!(
                ab.swaps, 0,
                "tap_torso={tap_torso}: B must not swap onto P2"
            );
            assert!(
                ab.held_pct().unwrap() >= 82.0 && ab.sharp_pct().unwrap() >= 80.0,
                "tap_torso={tap_torso}: B held={:?} sharp={:?}",
                ab.held_pct(),
                ab.sharp_pct()
            );
        }

        // Tap opaque foreground pillar `(0.30, 0.50)` & midground storefront `(0.84, 0.58)`:
        for (tx, ty, check_sharp) in [(0.30, 0.50, true), (0.84, 0.58, false)] {
            let mut lab = DualAfLab::new();
            lab.set_camera(0);
            lab.set_preset(0, AfPreset::SinglePointBaseline);
            lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
            lab.set_scene(SceneKind::PillarAndCrowdCrossover);
            lab.set_shooting_mode(ShootingMode::Tracking);
            lab.tick(dt);
            lab.tap_focus(tx, ty);
            assert_eq!(lab.last_scene.audit_target().binding_code, 3);
            for fi in 0..180 {
                lab.tick(dt);
                let t = lab.telemetry();
                assert_tracking_audit_coherent(
                    &lab.sys_a.audit,
                    Some(&t[a_off..a_off + TELEM_SYS_F32S]),
                    &format!("world_{tx}_A_{fi}"),
                );
                assert_tracking_audit_coherent(
                    &lab.sys_b.audit,
                    Some(&t[b_off..b_off + TELEM_SYS_F32S]),
                    &format!("world_{tx}_B_{fi}"),
                );
            }
            let ab = &lab.sys_b.audit;
            assert_eq!((ab.held_pct(), ab.drops, ab.swaps), (Some(100.0), 0, 0));
            assert!(ab.mean_relock_ms().is_none());
            if check_sharp {
                assert!(ab.sharp_pct().unwrap() >= 98.0);
            }
        }
    }

    // (viii) Coherence invariants verified on EVERY SINGLE FRAME across ALL 6 dynamic scenes ×
    //        ALL 11 cameras × BOTH System A and System B (full multi-event horizon on every camera,
    //        covering behind-person crossover, behind-pillar pass, sprint, fence, cafe, pole, and
    //        whip-pan) + mid-drop reset clean-slate check + `100-Shot` Tracking Stress coherence
    //        across all 11 cameras!
    for cam_idx in 0..LAB_CAMERA_PROFILES.len() {
        let horizon = if matches!(cam_idx, 0 | 4 | 8 | 9) {
            330u32
        } else {
            210u32
        };
        for &kind in &SceneKind::DYNAMIC {
            let mut lab = DualAfLab::new();
            lab.set_camera(cam_idx);
            lab.set_preset(0, AfPreset::SinglePointBaseline);
            lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
            lab.set_scene(kind);
            lab.set_shooting_mode(ShootingMode::Tracking);
            for fi in 0..horizon {
                lab.tick(dt);
                let t = lab.telemetry();
                assert_tracking_audit_coherent(
                    &lab.sys_a.audit,
                    Some(&t[a_off..a_off + TELEM_SYS_F32S]),
                    &format!("cam{cam_idx}_{kind:?}_A_f{fi}"),
                );
                assert_tracking_audit_coherent(
                    &lab.sys_b.audit,
                    Some(&t[b_off..b_off + TELEM_SYS_F32S]),
                    &format!("cam{cam_idx}_{kind:?}_B_f{fi}"),
                );
            }
            assert_eq!(lab.sys_a.total_safety_violations(), 0);
            assert_eq!(lab.sys_b.total_safety_violations(), 0);
        }

        // Batch Tracking Stress coherence: `drops == 0 => swaps == 0 && medianRelockMs == None`,
        // `medianRelockMs.is_some() => drops > 0`, and `0 <= trackingSharpPct <= heldPct <= 100`.
        let mut blab = DualAfLab::new();
        blab.set_camera(cam_idx);
        blab.set_preset(0, AfPreset::SinglePointBaseline);
        blab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
        let rep = blab.run_batch_scoped(6, 2, 20_261_227);
        for (arm_tag, arm) in [("A", &rep.system_a), ("B", &rep.system_b)] {
            let h = arm.mean_held_pct.expect("batch held_pct");
            let s = arm.mean_tracking_sharp_pct.expect("batch sharp_pct");
            assert!(
                (0.0..=100.0).contains(&s) && (0.0..=100.0).contains(&h) && s <= h + 1e-9,
                "cam{cam_idx} {arm_tag} batch sharp={s} > held={h}"
            );
            if arm.drops_per_100 == 0.0 {
                assert_eq!(
                    arm.swaps_per_100, 0.0,
                    "cam{cam_idx} {arm_tag} batch swaps w/o drops"
                );
                assert!(
                    arm.median_relock_ms.is_none(),
                    "cam{cam_idx} {arm_tag} batch relock {:?} w/ 0 drops",
                    arm.median_relock_ms
                );
            }
            if let Some(rl) = arm.median_relock_ms {
                assert!(
                    arm.drops_per_100 > 0.0 && rl.is_finite() && rl >= 0.0,
                    "cam{cam_idx} {arm_tag} batch invalid relock {rl} drops={}",
                    arm.drops_per_100
                );
            }
        }
    }

    // Mid-unresolved-drop clean-slate resets: replay, tap-to-retarget, camera switch, scene switch,
    // and mode switch must all wipe every ground-truth counter (including pending loss clock &
    // visible/occluded splits) with zero carry-over.
    for action in 0..5u8 {
        let mut rlab = DualAfLab::new();
        rlab.set_camera(0);
        rlab.set_preset(0, AfPreset::SinglePointBaseline);
        rlab.set_scene(SceneKind::PillarAndCrowdCrossover);
        rlab.set_shooting_mode(ShootingMode::Tracking);
        for _ in 0..90 {
            rlab.tick(dt);
            if rlab.sys_a.audit.drops >= 1 && rlab.sys_a.audit.is_in_loss() {
                break;
            }
        }
        assert!(rlab.sys_a.audit.drops >= 1 && rlab.sys_a.audit.is_in_loss());
        assert!(rlab.sys_a.audit.pending_relock_ms().is_some());
        match action {
            0 => rlab.rebuild_systems(true),
            1 => rlab.tap_focus(0.60, 0.40),
            2 => rlab.set_camera(9),
            3 => rlab.set_scene(SceneKind::WalkingAndPoleOcclusion),
            _ => rlab.set_shooting_mode(ShootingMode::SingleShot),
        }
        let t = rlab.telemetry();
        for (au, off) in [(&rlab.sys_a.audit, a_off), (&rlab.sys_b.audit, b_off)] {
            assert_eq!(
                (
                    au.total_frames,
                    au.visible_frames,
                    au.occluded_frames,
                    au.held_frames,
                    au.sharp_frames,
                ),
                (0, 0, 0, 0, 0),
                "action {action} left stale frame counts"
            );
            assert_eq!(
                (au.drops, au.swaps, au.relock_count, au.is_in_loss()),
                (0, 0, 0, false)
            );
            assert!(
                au.last_re_id_ms.is_none()
                    && au.last_re_settle_ms.is_none()
                    && au.mean_relock_ms().is_none()
                    && au.pending_relock_ms().is_none()
                    && au.pending_re_id_ms().is_none()
            );
            for slot in [108usize, 109, 110, 111, 112, 115, 122, 123, 125, 126] {
                assert!(
                    t[off + slot].is_nan(),
                    "action {action} slot {slot} not NaN"
                );
            }
            assert_eq!(
                (
                    t[off + 113],
                    t[off + 114],
                    t[off + 118],
                    t[off + 124],
                    t[off + 127],
                ),
                (0.0, 0.0, 0.0, 0.0, 0.0)
            );
        }
    }
}

#[test]
fn pinhole_fov_monotonic_scaling_custom_lenses_and_face_track_unmasked_baseline() {
    use crate::plant::{
        equiv35_focal_mm, horizontal_fov_deg, lab_camera_profile, pinhole_fov_scale,
        pinhole_fov_scale_from_fov_x, REF_PINHOLE_FOCAL_MM, REF_PINHOLE_SENSOR_W_MM,
    };

    // 1. Exact monotonic rectilinear pinhole FoV scaling & `2 * atan(sensor_w / (2 * f))` degrees
    //    across GM1 12mm < GR III 18.3/23.5 < GR IV 18.3/23.3 < X100VI 23mm < GR IIIx 26.1mm
    //    < Full-Frame 50mm < GM1 32mm (plus X-T30 III 23mm, Compact 35mm, GM5 12mm).
    let ordered = [
        (8usize, "GM1 12.48mm (25eq)", 0.926, 69.5),
        (1, "GR III 18.3mm (28eq)", 1.000, 65.4),
        (0, "GR IV 18.3mm (28eq)", 1.009, 65.0),
        (3, "X100VI 23.66mm (36eq)", 1.293, 52.8),
        (2, "GR IIIx 26.1mm (40eq)", 1.426, 48.5),
        (6, "FF 50mm f/1.4 (50eq)", 1.784, 39.6),
        (9, "GM1 30.72mm (61eq)", 2.280, 31.5),
    ];
    let mut prev_scale = 0.0_f64;
    let mut prev_face_w = 0.0_f64;
    let mut prev_bg_span = 0.0_f64;
    for (cam_idx, name, exp_scale, exp_hfov) in ordered {
        let p = lab_camera_profile(cam_idx);
        let scale = pinhole_fov_scale(p);
        let exact_scale = (p.lens.focal_length_mm / p.body.sensor.width_mm)
            / (REF_PINHOLE_FOCAL_MM / REF_PINHOLE_SENSOR_W_MM);
        assert!(
            (scale - exact_scale).abs() < 1e-12 && (scale - exp_scale).abs() < 0.012,
            "{name}: scale={scale:.4} exact={exact_scale:.4} exp={exp_scale:.3}"
        );
        let hfov = horizontal_fov_deg(p);
        let exact_hfov = 2.0
            * (p.body.sensor.width_mm / (2.0 * p.lens.focal_length_mm))
                .atan()
                .to_degrees();
        assert!(
            (hfov - exact_hfov).abs() < 1e-12 && (hfov - exp_hfov).abs() < 0.4,
            "{name}: hfov={hfov:.2} exact={exact_hfov:.2} exp={exp_hfov:.1}"
        );

        let mut lab = DualAfLab::new();
        lab.set_camera(cam_idx);
        lab.set_scene(SceneKind::DaylightStreetPortrait);
        let t = lab.telemetry();
        let opt = &t[crate::TELEM_OPTICS_OFFSET..crate::TELEM_TOTAL_F32S];
        assert!((f64::from(opt[0]) - scale).abs() < 1e-4, "{name} opt[0]");
        assert!((f64::from(opt[1]) - p.lens.focal_length_mm).abs() < 1e-3);
        assert!((f64::from(opt[2]) - p.body.sensor.width_mm).abs() < 1e-3);
        assert!((f64::from(opt[3]) - p.body.sensor.height_mm).abs() < 1e-3);
        assert!((f64::from(opt[4]) - equiv35_focal_mm(p)).abs() < 1e-2);
        assert!((f64::from(opt[5]) - hfov).abs() < 1e-2);

        let sf = &lab.last_scene;
        let face_w = sf.face_box[2] - sf.face_box[0];
        let mg = sf.midground_rect().unwrap();
        let bg_span = mg[2] - mg[0];
        assert!(
            scale > prev_scale && face_w > prev_face_w && bg_span > prev_bg_span,
            "{name}: non-monotonic scale={scale:.4}/{prev_scale:.4} face_w={face_w:.4}/{prev_face_w:.4} bg={bg_span:.4}/{prev_bg_span:.4}"
        );
        if prev_scale > 0.0 {
            assert!(
                ((face_w / prev_face_w) - (scale / prev_scale)).abs() < 1e-9,
                "{name}: subject angular width must scale 1:1 with pinhole ratio"
            );
            assert!(
                ((bg_span / prev_bg_span) - (scale / prev_scale)).abs() < 1e-9,
                "{name}: background span must scale 1:1 with pinhole ratio (telephoto compression)"
            );
        }
        // Wide-angle 24 mm must still render full-bleed non-zero pixels on all 4 borders.
        let rgb = &lab.lv_rgb;
        for (px, py) in [
            (0usize, 0usize),
            (127, 0),
            (0, 95),
            (127, 95),
            (0, 48),
            (127, 48),
        ] {
            let k = (py * 128 + px) * 3;
            let sum = u16::from(rgb[k]) + u16::from(rgb[k + 1]) + u16::from(rgb[k + 2]);
            assert!(
                sum > 30,
                "{name}: uncovered dark border pixel at ({px},{py})"
            );
        }
        prev_scale = scale;
        prev_face_w = face_w;
        prev_bg_span = bg_span;
    }

    // Check `cameras_json()` includes exact `hfovDeg`, `fovScale`, & zoom min-F endpoints.
    let cjson = DualAfLab::new().write_catalog_json().to_owned();
    assert_eq!(cjson.matches("\"hfovDeg\":").count(), 11);
    assert_eq!(cjson.matches("\"fovScale\":").count(), 11);
    assert!(cjson.matches("\"zoomMinFT\":").count() >= 4);

    // Structural 1:1 pinhole constant parity between `sim/wasm/src/{plant,scene}.rs` and
    // `web/af-lab/lab.js` (prevents any future axis, reference, or clamp drift).
    let lab_js = include_str!("../../../web/af-lab/lab.js");
    let parse_js_const = |name: &str| -> f64 {
        let needle = format!("const {name} = ");
        let start = lab_js
            .find(&needle)
            .unwrap_or_else(|| panic!("missing `{needle}` in web/af-lab/lab.js"))
            + needle.len();
        let end = start
            + lab_js[start..]
                .find(';')
                .unwrap_or_else(|| panic!("unterminated `{name}` in web/af-lab/lab.js"));
        lab_js[start..end]
            .trim()
            .parse::<f64>()
            .unwrap_or_else(|e| panic!("bad `{name}` float in lab.js: {e}"))
    };
    assert_eq!(
        parse_js_const("REF_PINHOLE_FOCAL_MM"),
        crate::plant::REF_PINHOLE_FOCAL_MM
    );
    assert_eq!(
        parse_js_const("REF_PINHOLE_SENSOR_W_MM"),
        crate::plant::REF_PINHOLE_SENSOR_W_MM
    );
    assert_eq!(
        parse_js_const("PINHOLE_AXIS_X"),
        crate::scene::PINHOLE_AXIS_X
    );
    assert_eq!(
        parse_js_const("PINHOLE_AXIS_Y"),
        crate::scene::PINHOLE_AXIS_Y
    );
    assert_eq!(
        parse_js_const("PINHOLE_FOV_SCALE_MIN"),
        crate::plant::PINHOLE_FOV_SCALE_RANGE[0]
    );
    assert_eq!(
        parse_js_const("PINHOLE_FOV_SCALE_MAX"),
        crate::plant::PINHOLE_FOV_SCALE_RANGE[1]
    );

    // Exact 1:1 vertical/horizontal pinhole plane projection, edge tap hit-testing, and unclamped
    // custom `[10..=135 mm] × [8..=44 mm]` extremes (including GM1 32mm `64 mm eq.`, GM1 + custom
    // `135 mm` [`10.02×`], `8 mm` + `135 mm` [`21.67×`], and `44 mm` + `10 mm` [`0.292×`]) plus
    // zoom min-F interpolation (GM1 `12 -> 22 -> 32 mm`: `f/3.5 -> f/4.55 -> f/5.6`).
    {
        let mut zlab = DualAfLab::new();
        zlab.set_camera(8); // GM1 verified H-FS12032 12.478–30.721 mm f/3.498–5.603
        let f_w = resolve_camera_profile(zlab.camera_idx, &zlab.hw)
            .0
            .lens
            .min_f_number;
        zlab.set_custom_optics(Some(21.6), None);
        let f_mid = resolve_camera_profile(zlab.camera_idx, &zlab.hw)
            .0
            .lens
            .min_f_number;
        zlab.set_custom_optics(Some(30.721), None);
        let f_t = resolve_camera_profile(zlab.camera_idx, &zlab.hw)
            .0
            .lens
            .min_f_number;
        assert!(
            (f_w - 3.498).abs() < 0.01
                && (f_mid - 4.551).abs() < 0.02
                && (f_t - 5.603).abs() < 0.01,
            "GM1 zoom min-F must interpolate cleanly: w={f_w}, mid={f_mid}, t={f_t}"
        );
    }
    for (cam_idx, opt, tag) in [
        (8usize, None, "gm1_12mm_24eq"),
        (2, None, "gr3x_26mm_40eq"),
        (9, None, "gm1_32mm_64eq"),
        (8, Some((135.0_f64, 17.3_f64)), "gm1_135mm"),
        (8, Some((135.0, 8.0)), "s8_135mm"),
        (6, Some((10.0, 44.0)), "s44_10mm"),
    ] {
        let mut elab = DualAfLab::new();
        elab.set_camera(cam_idx);
        if let Some((f_mm, sw_mm)) = opt {
            elab.set_custom_optics(Some(f_mm), Some(sw_mm));
        }
        elab.set_scene(SceneKind::DaylightStreetPortrait);
        elab.tick(1000.0 / 60.0);
        let t = elab.telemetry();
        let m = f64::from(t[crate::TELEM_OPTICS_OFFSET]);
        let f_mm = f64::from(t[crate::TELEM_OPTICS_OFFSET + 1]);
        let sw_mm = f64::from(t[crate::TELEM_OPTICS_OFFSET + 2]);
        let exact_m = (f_mm / sw_mm) / crate::plant::REF_PINHOLE_FOV_X.recip();
        assert!(
            (m - exact_m).abs() < 1e-4,
            "{tag}: fovScale {m:.5} must equal exact unclamped pinhole {exact_m:.5}"
        );
        // Verify non-degenerate vertical & horizontal pinhole projection around `(0.50, 0.40)` on
        // both `foreground_rect()` (`base = [0.04, 0.78, 0.25, 0.99]`) and `midground_rect()`
        // (`base = [0.76, 0.40, 1.00, 0.86]`) plus exact 1:1 top-edge tap parity.
        let sf = &elab.last_scene;
        let fg = sf
            .foreground_rect()
            .expect("DaylightStreetPortrait foreground");
        let exp_fg_y0 = 0.40 + m * ((0.78 + sf.world_pan_xy[1] * 1.15) - 0.40);
        let exp_fg_x1 = 0.50 + m * ((0.25 + sf.world_pan_xy[0] * 1.15) - 0.50);
        assert!(
            (fg[1] - exp_fg_y0).abs() < 1e-6 && (fg[2] - exp_fg_x1).abs() < 1e-6,
            "{tag}: foreground_rect {fg:?} != expected (x1={exp_fg_x1:.5}, y0={exp_fg_y0:.5})"
        );
        if fg[2] > 0.03 && fg[1] > 0.02 && fg[1] < 0.95 {
            let fx = (0.5 * (fg[0].max(0.01) + fg[2].min(0.99))).clamp(0.02, 0.98);
            let above_fg = sf.sample_underlying_point(fx, fg[1] - 0.004);
            let inside_fg = sf.sample_underlying_point(fx, fg[1] + 0.004);
            assert!(
                inside_fg.distance_m < 0.85 && above_fg.distance_m > 9.0,
                "{tag}: foreground top-edge tap parity failed at y={:.4}: above={:.2}m inside={:.2}m",
                fg[1],
                above_fg.distance_m,
                inside_fg.distance_m
            );
        }
        let mg = sf
            .midground_rect()
            .expect("DaylightStreetPortrait midground");
        let exp_mg_y1 = 0.40 + m * ((0.84 + sf.world_pan_xy[1] * 0.88) - 0.40);
        let exp_mg_x0 = 0.50 + m * ((0.70 + sf.world_pan_xy[0] * 0.88) - 0.50);
        assert!(
            (mg[3] - exp_mg_y1).abs() < 1e-6 && (mg[0] - exp_mg_x0).abs() < 1e-6,
            "{tag}: midground_rect {mg:?} != expected (x0={exp_mg_x0:.5}, y1={exp_mg_y1:.5})"
        );
        assert_eq!(elab.sys_a.total_safety_violations(), 0);
        assert_eq!(elab.sys_b.total_safety_violations(), 0);
    }

    // 2. Telephoto (`64 mm eq.` GM1 32mm & custom `85 mm`) and ultra-wide (custom `14 mm`) edge cases:
    //    subjects legitimately exit & re-enter the narrower telephoto frame (`in_frame == false`
    //    unscored while outside), never panic/NaN, and preserve exact GT audit coherence every frame.
    let dt = 1000.0 / 60.0;
    let mut saw_tele_exit = false;
    let mut saw_tele_reentry_lock = false;
    for (cam_idx, custom_opt, tag) in [
        (9usize, None, "gm1_32mm_64eq"),
        (6, Some((14.0_f64, 36.0_f64)), "custom_14mm_ff"),
        (0, Some((14.0, 23.3)), "custom_14mm_apsc"),
        (6, Some((85.0, 36.0)), "custom_85mm_ff"),
        (0, Some((85.0, 23.3)), "custom_85mm_apsc"),
    ] {
        for scene in SceneKind::ALL {
            for mode in [
                ShootingMode::SingleShot,
                ShootingMode::Continuous,
                ShootingMode::FullPressSnap,
                ShootingMode::Tracking,
            ] {
                let mut lab = DualAfLab::new();
                lab.set_camera(cam_idx);
                if let Some((f_mm, sw_mm)) = custom_opt {
                    lab.set_custom_optics(Some(f_mm), Some(sw_mm));
                    let exp_s = pinhole_fov_scale_from_fov_x(sw_mm / f_mm);
                    assert!(
                        (f64::from(lab.telemetry()[crate::TELEM_OPTICS_OFFSET]) - exp_s).abs()
                            < 1e-3,
                        "{tag}: expected fov_scale {exp_s:.3}"
                    );
                }
                lab.set_preset(0, AfPreset::FaceTrackUnmasked);
                lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
                lab.set_scene(scene);
                lab.set_shooting_mode(mode);
                if matches!(mode, ShootingMode::SingleShot) {
                    lab.half_press(true);
                } else if matches!(mode, ShootingMode::FullPressSnap) {
                    lab.full_press_shutter();
                }
                let mut exited_once = false;
                let n_frames = if matches!(mode, ShootingMode::Tracking) {
                    if matches!(
                        scene,
                        SceneKind::PillarAndCrowdCrossover | SceneKind::ErraticSprintAndStop
                    ) {
                        240
                    } else {
                        96
                    }
                } else {
                    24
                };
                for fi in 0..n_frames {
                    let vis_before = lab.sys_b.audit.visible_frames;
                    let occ_before = lab.sys_b.audit.occluded_frames;
                    lab.tick(dt);
                    let t = lab.telemetry();
                    // Check finite optical telemetry & zero safety violations on every frame.
                    for &k in &[
                        0usize,
                        1,
                        2,
                        64,
                        65,
                        67,
                        192,
                        193,
                        195,
                        crate::TELEM_OPTICS_OFFSET,
                        crate::TELEM_OPTICS_OFFSET + 5,
                    ] {
                        assert!(
                            t[k].is_finite(),
                            "{tag} {scene:?} {mode:?} f={fi} t[{k}]={}",
                            t[k]
                        );
                    }
                    assert_eq!(lab.sys_a.total_safety_violations(), 0);
                    assert_eq!(lab.sys_b.total_safety_violations(), 0);
                    if matches!(mode, ShootingMode::Tracking) {
                        let a_off = TELEM_GLOBAL_F32S;
                        let b_off = TELEM_GLOBAL_F32S + TELEM_SYS_F32S;
                        assert_tracking_audit_coherent(
                            &lab.sys_a.audit,
                            Some(&t[a_off..a_off + TELEM_SYS_F32S]),
                            &format!("{tag}_{scene:?}_A_{fi}"),
                        );
                        assert_tracking_audit_coherent(
                            &lab.sys_b.audit,
                            Some(&t[b_off..b_off + TELEM_SYS_F32S]),
                            &format!("{tag}_{scene:?}_B_{fi}"),
                        );
                        let at = lab.last_scene.audit_target();
                        if !at.in_frame && !at.unfocusable {
                            exited_once = true;
                            if cam_idx == 9 {
                                saw_tele_exit = true;
                            }
                            assert_eq!(
                                (
                                    lab.sys_b.audit.visible_frames,
                                    lab.sys_b.audit.occluded_frames,
                                    lab.sys_b.audit.live_frame_state,
                                ),
                                (vis_before, occ_before, 0),
                                "{tag} {scene:?} f={fi}: out-of-frame target must stay unscored"
                            );
                        } else if exited_once
                            && cam_idx == 9
                            && lab.sys_b.audit.live_frame_state == 1
                        {
                            saw_tele_reentry_lock = true;
                        }
                    }
                }
            }
        }
    }
    assert!(
        saw_tele_exit && saw_tele_reentry_lock,
        "64 mm-eq. telephoto must exercise genuine frame exit & clean re-acquisition on re-entry: exit={saw_tele_exit} relock={saw_tele_reentry_lock}"
    );
}

#[test]
fn face_track_unmasked_fair_baseline_and_all_11_cameras_preset_matrix() {
    let dt = 1000.0 / 60.0;

    // 3. Fair `FaceTrackUnmasked` baseline sweep across all 11 cameras & key scenes:
    //    (a) `FaceTrackUnmasked` decisively beats fixed `Center Zone` (`StockCamera`) on open-frame
    //        lateral tracking (`ErraticSprintAndStop` Held % and `ReframeAndWhipPan` Held %);
    //    (b) `Cooperative` (`FullWholeSystemSensorShift`) decisively beats `FaceTrackUnmasked` on:
    //        - `WalkBehindFence` (16×16 obstacle mask suppresses 0.96 m chain-link fence),
    //        - `PillarAndCrowdCrossover` (appearance re-ID + 950 ms pillar coast eliminates swaps),
    //        - `ErraticSprintAndStop` (predictive Kalman velocity lead beats reactive depth lag),
    //        - `OuterCornerPhaseBlind` (cross-zone torso depth borrow beats unassisted outer corner),
    //        - `DimCafeWalk` (dark-frame stack + DfD + lateral shift + mask beats unmasked track),
    //        - `100-Shot` all-scene paired benchmark (higher sharp/100 & zero safety violations).
    let run_track_pair = |cam: usize, sc: SceneKind, pa: AfPreset, pb: AfPreset, frames: usize| {
        let mut lab = DualAfLab::new();
        lab.set_camera(cam);
        lab.set_preset(0, pa);
        lab.set_preset(1, pb);
        lab.set_scene(sc);
        lab.set_shooting_mode(ShootingMode::Tracking);
        for _ in 0..frames {
            lab.tick(dt);
        }
        assert_eq!(lab.sys_a.total_safety_violations(), 0);
        assert_eq!(lab.sys_b.total_safety_violations(), 0);
        (lab.sys_a.audit, lab.sys_b.audit)
    };

    // (a) FaceTrackUnmasked vs Center Zone on open-frame lateral tracking:
    for (sc, min_gain) in [
        (SceneKind::ErraticSprintAndStop, 25.0),
        (SceneKind::ReframeAndWhipPan, 20.0),
    ] {
        let (cz, ft) = run_track_pair(
            0,
            sc,
            AfPreset::SinglePointBaseline,
            AfPreset::FaceTrackUnmasked,
            300,
        );
        let cz_h = cz.held_pct().unwrap_or(0.0);
        let ft_h = ft.held_pct().unwrap_or(0.0);
        assert!(
            ft_h >= cz_h + min_gain,
            "{sc:?}: FaceTrackUnmasked ({ft_h:.1}%) must beat Center Zone ({cz_h:.1}%) by >= {min_gain} pts"
        );
    }

    // (b) Cooperative vs FaceTrackUnmasked across all 5 tracking/obstacle/depth/corner/dim challenges:
    let (ft_fence, co_fence) = run_track_pair(
        0,
        SceneKind::WalkBehindFence,
        AfPreset::FaceTrackUnmasked,
        AfPreset::FullWholeSystemSensorShift,
        300,
    );
    assert!(
        co_fence.sharp_pct().unwrap_or(0.0) >= ft_fence.sharp_pct().unwrap_or(0.0) + 25.0,
        "WalkBehindFence: Cooperative sharp ({:?}) must decisively beat FaceTrackUnmasked ({:?})",
        co_fence.sharp_pct(),
        ft_fence.sharp_pct()
    );

    let (ft_xover, co_xover) = run_track_pair(
        0,
        SceneKind::PillarAndCrowdCrossover,
        AfPreset::FaceTrackUnmasked,
        AfPreset::FullWholeSystemSensorShift,
        360,
    );
    assert!(
        co_xover.swaps == 0
            && ft_xover.swaps >= 1
            && co_xover.sharp_pct().unwrap_or(0.0) >= ft_xover.sharp_pct().unwrap_or(0.0) + 15.0,
        "PillarAndCrowdCrossover: Cooperative (sharp={:?}, swaps={}) must beat FaceTrackUnmasked (sharp={:?}, swaps={})",
        co_xover.sharp_pct(),
        co_xover.swaps,
        ft_xover.sharp_pct(),
        ft_xover.swaps
    );

    let (ft_sprint, co_sprint) = run_track_pair(
        0,
        SceneKind::ErraticSprintAndStop,
        AfPreset::FaceTrackUnmasked,
        AfPreset::FullWholeSystemSensorShift,
        312,
    );
    assert!(
        co_sprint.sharp_pct().unwrap_or(0.0) > ft_sprint.sharp_pct().unwrap_or(0.0) + 5.0,
        "ErraticSprintAndStop: Cooperative sharp ({:?}) must beat reactive FaceTrackUnmasked ({:?}) on rapid axial sprint",
        co_sprint.sharp_pct(),
        ft_sprint.sharp_pct()
    );

    let (ft_dim, co_dim) = run_track_pair(
        0,
        SceneKind::DimCafeWalk,
        AfPreset::FaceTrackUnmasked,
        AfPreset::FullWholeSystemSensorShift,
        300,
    );
    assert!(
        co_dim.sharp_pct().unwrap_or(0.0) >= ft_dim.sharp_pct().unwrap_or(0.0) + 15.0,
        "DimCafeWalk: Cooperative sharp ({:?}) must decisively beat FaceTrackUnmasked ({:?})",
        co_dim.sharp_pct(),
        ft_dim.sharp_pct()
    );

    // OuterCornerPhaseBlind (GR III 26% phase coverage — subject lives in phase-blind corner):
    let mut req_corner = base_req(1, SceneKind::OuterCornerPhaseBlind);
    req_corner.trials = 40;
    req_corner.cfg_a = AfSystemConfig::for_preset(AfPreset::FaceTrackUnmasked);
    req_corner.cfg_b = AfSystemConfig::for_preset(AfPreset::FullWholeSystemSensorShift);
    let rep_corner = run_paired_batch(&req_corner, None);
    assert_eq!(rep_corner.system_a.total_violations(), 0);
    assert_eq!(rep_corner.system_b.total_violations(), 0);
    let set_a = rep_corner.system_a.median_settle_ms.unwrap();
    let set_b = rep_corner.system_b.median_settle_ms.unwrap();
    // Verified GR III has 5-step backlash & 1,500 pps max slew / 1,000 pps scan (vs legacy
    // 28-step / 1,000 pps), so unmasked contrast settles faster (~129 ms); Cooperative still wins
    // sharply (<=0.70x).
    assert!(
        rep_corner.system_b.sharp_per_100 >= 98.0
            && rep_corner.system_b.sharp_per_100 >= rep_corner.system_a.sharp_per_100
            && set_b <= set_a * 0.70,
        "OuterCornerPhaseBlind: Cooperative ({:.1}%/{set_b:.1}ms) must beat FaceTrackUnmasked ({:.1}%/{set_a:.1}ms)",
        rep_corner.system_b.sharp_per_100,
        rep_corner.system_a.sharp_per_100,
    );

    // 4. Exhaustive 11 cameras × 12 scenes × 4 modes × all 8 user-facing causal presets
    //    (including `CameraStock` and `FaceTrackUnmasked`): zero violations, coherent 3D GT audit, finite FoV.
    let preset_pairs = [
        (AfPreset::CameraStock, AfPreset::FullWholeSystemSensorShift),
        (AfPreset::SinglePointBaseline, AfPreset::FaceTrackUnmasked),
        (AfPreset::ContrastOnly, AfPreset::StockPlusMask),
        (AfPreset::UpgradedFocusLoopOnly, AfPreset::FullWholeSystem),
    ];
    let mut matrix_lab = DualAfLab::new();
    for cam_idx in 0..crate::plant::LAB_CAMERA_PROFILES.len() {
        matrix_lab.set_camera(cam_idx);
        for scene in SceneKind::ALL {
            for mode in [
                ShootingMode::SingleShot,
                ShootingMode::Continuous,
                ShootingMode::FullPressSnap,
                ShootingMode::Tracking,
            ] {
                for (pa, pb) in preset_pairs {
                    matrix_lab.set_preset(0, pa);
                    matrix_lab.set_preset(1, pb);
                    matrix_lab.set_scene(scene);
                    matrix_lab.set_shooting_mode(mode);
                    if matches!(mode, ShootingMode::SingleShot) {
                        matrix_lab.half_press(true);
                    } else if matches!(mode, ShootingMode::FullPressSnap) {
                        matrix_lab.full_press_shutter();
                    }
                    matrix_lab.tick(dt);
                    matrix_lab.tick(dt);
                    assert_eq!(matrix_lab.sys_a.total_safety_violations(), 0);
                    assert_eq!(matrix_lab.sys_b.total_safety_violations(), 0);
                    let t = matrix_lab.telemetry();
                    assert!(
                        t[crate::TELEM_OPTICS_OFFSET] > 0.5 && t[crate::TELEM_OPTICS_OFFSET] < 5.0
                    );
                    if matches!(pb, AfPreset::FaceTrackUnmasked) {
                        assert_eq!(
                            t[TELEM_GLOBAL_F32S + TELEM_SYS_F32S + 60],
                            0.0,
                            "FaceTrackUnmasked must emit 0 obstacle-mask side"
                        );
                    }
                    if matches!(mode, ShootingMode::Tracking) {
                        let a_off = TELEM_GLOBAL_F32S;
                        let b_off = TELEM_GLOBAL_F32S + TELEM_SYS_F32S;
                        assert_tracking_audit_coherent(
                            &matrix_lab.sys_a.audit,
                            Some(&t[a_off..a_off + TELEM_SYS_F32S]),
                            "matrix_A",
                        );
                        assert_tracking_audit_coherent(
                            &matrix_lab.sys_b.audit,
                            Some(&t[b_off..b_off + TELEM_SYS_F32S]),
                            "matrix_B",
                        );
                    }
                }
            }
        }
    }

    // 100-Shot all-scene paired benchmark (GR IV & X-T30 III fixed sensor & GM1 24mm 0%-phase):
    for cam in [0usize, 4, 8] {
        let mut req_all = base_req(cam, SceneKind::DaylightStreetPortrait);
        req_all.all_scenes = true;
        req_all.trials = 100;
        req_all.cfg_a = AfSystemConfig::for_preset(AfPreset::FaceTrackUnmasked);
        req_all.cfg_b = AfSystemConfig::for_preset(AfPreset::FullWholeSystemSensorShift);
        let rep_all = run_paired_batch(&req_all, None);
        assert_eq!(rep_all.system_a.total_violations(), 0);
        assert_eq!(rep_all.system_b.total_violations(), 0);
        assert!(
            rep_all.system_b.sharp_per_100 >= rep_all.system_a.sharp_per_100 + 8.0,
            "100-Shot cam {cam}: Cooperative ({:.1}%) must decisively beat FaceTrackUnmasked ({:.1}%)",
            rep_all.system_b.sharp_per_100,
            rep_all.system_a.sharp_per_100,
        );
        // FaceTrackUnmasked has real subject ID (positive `id_ms`) and no wake/rest power gate.
        assert!(rep_all.system_a.median_id_ms.is_some_and(|v| v > 0.0));
        assert_eq!(rep_all.system_a.peak_axial_shift_um, 0.0);
    }
}

#[test]
fn verified_profiles_catalog_descriptors_and_camera_switch_contract() {
    use crate::plant::{lab_camera_profile, lab_physical_spec, BatteryModel, LAB_CAMERA_PROFILES};
    use crate::stock_adapter::{
        is_fuji_stock_profile, stock_pill_labels, stock_provenance_key, stock_provenance_label,
    };
    use gr_af_core::profiles::verified::{physical_spec_by_id, verified_profile_by_id};
    use gr_af_core::stock_repro::{StockCameraAf, StockProvenance, FUJI_AFC_PRESETS};

    assert_eq!(LAB_CAMERA_PROFILES.len(), 11);
    for (idx, p) in LAB_CAMERA_PROFILES.iter().enumerate() {
        let vp = verified_profile_by_id(p.id.as_str()).expect("verified profile");
        assert_eq!(
            **p,
            *vp,
            "cam {idx} ({}) must match verified_profile_by_id",
            p.id.as_str()
        );
        assert!(physical_spec_by_id(p.id.as_str()).is_some());
        assert!(lab_physical_spec(p).is_some());
    }

    // Spot-check key firmware-verified physical constants across all 11 presets.
    let (gr4, gr3, gr3x) = (
        lab_camera_profile(0),
        lab_camera_profile(1),
        lab_camera_profile(2),
    );
    assert_eq!(gr3.lens.actuator.max_velocity_sps, 1_500);
    assert!((gr3.lens.image_plane_um_per_step - 10.0).abs() < 0.05);
    assert!((gr3.lens.actuator.backlash_steps - 5.0).abs() < 1e-6);
    assert!((gr3.body.phase_detect.coverage_area_fraction() * 100.0 - 26.35).abs() < 0.15);
    assert_eq!(gr3x.lens.actuator.max_velocity_sps, 2_000);
    assert!((gr3x.lens.image_plane_um_per_step - 10.0).abs() < 0.05);
    assert!((gr3x.lens.actuator.backlash_steps - 5.0).abs() < 1e-6);
    assert_eq!(gr4.lens.actuator.max_velocity_sps, 2_500);
    assert!((gr4.lens.image_plane_um_per_step - 9.09).abs() < 0.02);
    assert!((gr4.lens.actuator.backlash_steps - 5.0).abs() < 1e-6);
    assert!((gr4.body.phase_detect.coverage_area_fraction() * 100.0 - 62.53).abs() < 0.15);
    assert!((gr4.body.sensor.max_contrast_rate_hz - 400.0).abs() < 1e-6);
    assert_eq!(
        lab_physical_spec(gr4).unwrap().macro_range_mm,
        Some([60.0, 150.0])
    );

    let (x100, xt23, xt15) = (
        lab_camera_profile(3),
        lab_camera_profile(4),
        lab_camera_profile(5),
    );
    let sx100 = lab_physical_spec(x100).unwrap();
    let sxt23 = lab_physical_spec(xt23).unwrap();
    let sxt15 = lab_physical_spec(xt15).unwrap();
    assert!((x100.lens.focal_length_mm - 23.66).abs() < 0.05);
    assert!((sx100.max_velocity_mm_s - 16.88).abs() < 0.1);
    assert!((sx100.accel_m_s2 - 1.08).abs() < 0.05);
    assert!((sxt23.max_velocity_mm_s - 43.4).abs() < 0.1);
    assert!((sxt15.max_velocity_mm_s - 35.52).abs() < 0.1);
    assert!((sxt15.tele_max_velocity_mm_s.unwrap() - 57.44).abs() < 0.1);
    for s in [sx100, sxt23, sxt15] {
        assert!((s.pdaf_pair_density - 0.0417).abs() < 0.0005);
    }

    let (gm1, gm1t, gm5) = (
        lab_camera_profile(8),
        lab_camera_profile(9),
        lab_camera_profile(10),
    );
    for (p, um, mfd) in [
        (gm1, 1.261, 200.0),
        (gm1t, 1.408, 300.0),
        (gm5, 1.261, 200.0),
    ] {
        assert_eq!(p.lens.actuator.max_velocity_sps, 28_800);
        assert_eq!(lab_physical_spec(p).unwrap().scan_velocity_sps, 24_000);
        assert!((p.lens.image_plane_um_per_step - um).abs() < 0.02);
        assert!((p.lens.min_focus_distance_mm - mfd).abs() < 1.0);
        assert!((p.body.sensor.max_contrast_rate_hz - 240.0).abs() < 1e-6);
    }
    assert_eq!(BatteryModel::for_profile(gm1).cipa_baseline_shots, 230.0);
    assert_eq!(BatteryModel::for_profile(gm5).cipa_baseline_shots, 250.0);
    assert_eq!(BatteryModel::for_profile(gm5).cipa_evf_shots, Some(260.0));

    // Default System A is CameraStock; System B is FullWholeSystem in Rust (UI boots preset 6).
    let mut lab = DualAfLab::new();
    assert_eq!(lab.cfg_a.preset, AfPreset::CameraStock);
    assert_eq!(lab.cfg_b.preset, AfPreset::FullWholeSystem);
    let catalog = lab.write_catalog_json().to_string();
    assert!(catalog.contains("\"fujiAfcSets\":["));
    assert!(catalog.contains("bounded XF 23/2 lens motor kinematics"));
    for (i, fp) in FUJI_AFC_PRESETS.iter().enumerate() {
        assert!(catalog.contains(&format!("\"set\":{}", i + 1)));
        assert!(catalog.contains(&format!("\"holdMs\":{:.0}", fp.hold_ms)));
    }

    // Walk all 11 cameras in Edge Case 1 order and verify auto-switch + provenance + catalog.
    let order = [
        (0, StockProvenance::FirmwareVerified, false),
        (1, StockProvenance::FirmwareVerified, false),
        (2, StockProvenance::FirmwareVerified, false),
        (8, StockProvenance::FirmwareVerified, false),
        (9, StockProvenance::FirmwareVerified, false),
        (10, StockProvenance::FirmwareVerified, false),
        (3, StockProvenance::FirmwarePlusSpec, true),
        (4, StockProvenance::FirmwarePlusSpec, true),
        (5, StockProvenance::FirmwarePlusSpec, true),
        (6, StockProvenance::ReferenceLiterature, false),
        (7, StockProvenance::ReferenceLiterature, false),
    ];
    for (cam, want_prov, want_fuji) in order {
        lab.set_camera(cam);
        let p = lab_camera_profile(cam);
        let expected = StockCameraAf::for_profile(p).descriptor();
        let got = lab.sys_a.stock_descriptor().expect("CameraStock active");
        assert_eq!(got.profile_id, expected.profile_id);
        assert_eq!(got.provenance, want_prov);
        assert!(!got.uses_obstacle_mask);
        assert!(!got.uses_axial_ibis);
        assert_eq!(is_fuji_stock_profile(p), want_fuji);
        assert!(lab.sys_b.stock_descriptor().is_none());
        let (pill, compact) = stock_pill_labels(got.profile_id);
        assert!(catalog.contains(&format!("\"profileId\":\"{}\"", got.profile_id)));
        assert!(catalog.contains(&format!("\"pillLabel\":\"{pill}\"")));
        assert!(catalog.contains(&format!("\"compactLabel\":\"{compact}\"")));
        assert!(catalog.contains(&format!(
            "\"provenance\":\"{}\"",
            stock_provenance_key(want_prov)
        )));
        assert!(catalog.contains(&format!(
            "\"provenanceLabel\":\"{}\"",
            stock_provenance_label(want_prov)
        )));
        assert!(catalog.contains(got.detection));
        assert!(catalog.contains(got.tracking));
        assert!(catalog.contains(got.fusion));
        assert!(catalog.contains(got.drive));
        assert!(catalog.contains(got.mechanism_summary));
    }

    // Manual preset overrides (incl. independent Custom switches on A and B) persist across
    // camera changes.
    for manual in [
        AfPreset::SinglePointBaseline,
        AfPreset::FaceTrackUnmasked,
        AfPreset::Custom,
    ] {
        lab.set_preset(0, manual);
        lab.set_camera(3);
        lab.set_camera(8);
        assert_eq!(lab.cfg_a.preset, manual);
        assert!(lab.sys_a.stock_descriptor().is_none());
    }
    lab.set_preset(0, AfPreset::CameraStock);
    lab.set_preset(1, AfPreset::CameraStock);
    assert!(lab.sys_a.stock_descriptor().is_some());
    assert!(lab.sys_b.stock_descriptor().is_some());
    lab.set_toggle(0, 1, 8);
    assert_eq!(lab.cfg_a.preset, AfPreset::Custom);
    assert!(lab.cfg_a.obstacle_mask_enabled);
    assert_eq!(lab.cfg_a.mask_grid, MaskGridSize::Grid8x8);
    assert!(lab.sys_a.stock_descriptor().is_none());
    assert_eq!(lab.cfg_b.preset, AfPreset::CameraStock);
    assert!(lab.sys_b.stock_descriptor().is_some());
    lab.set_toggle(1, 0, 0);
    assert_eq!(lab.cfg_b.preset, AfPreset::Custom);
    assert!(!lab.cfg_b.tracking_enabled);
    assert!(lab.cfg_a.tracking_enabled);
}

#[test]
fn stock_camera_af_authentic_signatures_and_capability_gating() {
    use crate::plant::lab_camera_profile;
    use crate::system::LockBadge;
    use gr_af_core::stock_repro::{
        fuji_pdaf_f_stop_gain, FujiAfcCustomSet, StockAfConfig, StockCameraAf, StockDetection,
        StockFocusMode, StockFrameObs, StockRoi, StockSubjectPart, FUJI_AFC_PRESETS,
    };
    use gr_af_core::{CdafSample, FusionSource, MotorDir};

    let dt = 1000.0 / 60.0;
    let a_off = TELEM_GLOBAL_F32S;
    let b_off = TELEM_GLOBAL_F32S + TELEM_SYS_F32S;

    let run_afs = |cam: usize, sc: SceneKind, pat: Option<PatternVariant>, frames: usize| {
        let mut l = DualAfLab::new();
        l.set_camera(cam);
        l.set_preset(1, AfPreset::FullWholeSystemSensorShift);
        l.set_scene(sc);
        if let Some(pv) = pat {
            l.world.pattern = pv;
            l.rebuild_systems(true);
        }
        l.set_shooting_mode(ShootingMode::SingleShot);
        for _ in 0..frames {
            l.tick(dt);
        }
        assert_eq!(l.sys_a.total_safety_violations(), 0);
        assert_eq!(l.sys_b.total_safety_violations(), 0);
        assert_eq!(l.sys_a.shift.z_um, 0.0);
        assert_eq!(l.telemetry()[a_off + 60], 0.0);
        let au = l.sys_a.stock_obs_audit().unwrap();
        assert!(!au.saw_obstacle_mask);
        l
    };

    // 1. Ricoh GR IV vs GR III/IIIx: faster, 400 vs 200 Hz, wider phase, no phase-only lock,
    //    2.5 m flat-wall fail-park, and frozen 8x8 SSD tap drop on contrast change.
    let gr4_day = run_afs(0, SceneKind::DaylightStreetPortrait, None, 120);
    let gr3_day = run_afs(1, SceneKind::DaylightStreetPortrait, None, 120);
    let gr3x_day = run_afs(2, SceneKind::DaylightStreetPortrait, None, 120);
    let gr4_jmp = run_afs(0, SceneKind::MacroToStreetJump, None, 120);
    let gr3_jmp = run_afs(1, SceneKind::MacroToStreetJump, None, 120);
    assert!(gr4_day.sys_a.settle_ms.unwrap() < gr3_day.sys_a.settle_ms.unwrap());
    assert!(gr4_jmp.sys_a.settle_ms.unwrap() < gr3_jmp.sys_a.settle_ms.unwrap());
    let au4 = gr4_day.sys_a.stock_obs_audit().unwrap();
    let au3 = gr3_day.sys_a.stock_obs_audit().unwrap();
    let au3x = gr3x_day.sys_a.stock_obs_audit().unwrap();
    assert_eq!(au4.max_requested_hz, 400);
    assert!(au4.max_sub_n >= 6);
    assert_eq!(au3.max_requested_hz, 200);
    assert_eq!(au3.max_sub_n, 3);
    assert_eq!(au3x.max_requested_hz, 200);
    assert_eq!(au3x.max_sub_n, 3);
    for l in [&gr4_day, &gr3_day, &gr4_jmp, &gr3_jmp] {
        assert!(l.sys_a.stock_obs_audit().unwrap().saw_pdaf_active);
        assert_eq!(l.sys_a.fusion_source, FusionSource::MaskedContrastPeak);
    }
    // Off-center tap (0.82, 0.50): inside GR IV 62.5% phase (x1=0.939), outside GR III 26.4% (x1=0.751).
    let tap_off = |cam: usize| {
        let mut l = DualAfLab::new();
        l.set_camera(cam);
        l.set_scene(SceneKind::DaylightStreetPortrait);
        l.set_shooting_mode(ShootingMode::SingleShot);
        l.tap_focus(0.82, 0.50);
        for _ in 0..90 {
            l.tick(dt);
        }
        l
    };
    let gr4_off = tap_off(0);
    let gr3_off = tap_off(1);
    assert!(gr4_off.sys_a.stock_obs_audit().unwrap().saw_pdaf_active);
    assert!(!gr3_off.sys_a.stock_obs_audit().unwrap().saw_pdaf_active);
    assert!(gr4_off.sys_a.settle_ms.unwrap() * 2.0 < gr3_off.sys_a.settle_ms.unwrap());
    // 2.5 m flat-wall fail-park on all 3 Ricoh bodies.
    for cam in [0, 1, 2] {
        let w = run_afs(
            cam,
            SceneKind::FlatBlindsAndStripes,
            Some(PatternVariant::FlatWall),
            240,
        );
        let d = w.telemetry()[a_off];
        assert_eq!(w.sys_a.badge, LockBadge::Failed, "cam {cam} flat wall");
        assert!((2.2..=2.8).contains(&d), "cam {cam} fail-park {d:.2} m");
    }
    // Frozen 8x8 SSD tracker feeds luma grid (zero patch_track) and drops when patch washes out.
    {
        let mut l = DualAfLab::new();
        l.set_camera(0);
        l.set_shooting_mode(ShootingMode::Tracking);
        let mut rgb = vec![0u8; LV_RGB_BYTES];
        for y in 0..LV_HEIGHT {
            for x in 0..LV_WIDTH {
                let v = if ((x / 4) + (y / 4)) % 2 == 0 {
                    240
                } else {
                    15
                };
                let i = (y * LV_WIDTH + x) * 3;
                rgb[i..i + 3].fill(v);
            }
        }
        assert!(l.world.set_custom_rgb(&rgb));
        l.rebuild_systems(true);
        l.tap_focus(0.5, 0.5);
        for _ in 0..12 {
            l.tick(dt);
        }
        let before = l.sys_a.stock_obs_audit().unwrap();
        assert!(before.luma_grids_fed > 0 && before.patch_tracks_fed == 0);
        assert!(!before.saw_tracker_lost);
        rgb.fill(255);
        assert!(l.world.set_custom_rgb(&rgb));
        for _ in 0..20 {
            l.tick(dt);
        }
        assert!(l.sys_a.stock_obs_audit().unwrap().saw_tracker_lost);
    }

    // 2. Panasonic GM1/GM5: 0% phase, 240 Hz (sub_n=4), 3-band + 23-area, fast <80 ms AF-S,
    //    unbiased tele peak (exposure_mid_delay_ms: None), GM5 eye vs GM1 face-only, patch tap.
    for cam in [8, 9, 10] {
        let l = run_afs(cam, SceneKind::DaylightStreetPortrait, None, 60);
        let au = l.sys_a.stock_obs_audit().unwrap();
        assert_eq!(au.pdaf_zones_fed, 0);
        assert!(!au.saw_pdaf_active);
        assert_eq!(au.max_sub_n, 4);
        assert_eq!(au.max_requested_hz, 240);
        assert!(au.fv_mid_fed > 0 && au.area_23_fed > 0);
        assert!(l.sys_a.settle_ms.unwrap() < 80.0, "cam {cam} settle");
        if cam == 9 {
            assert!(
                l.telemetry()[a_off + 3] >= 95.0,
                "GM1 tele unbiased 240 Hz fly-by peak: {:.1}%",
                l.telemetry()[a_off + 3]
            );
        }
    }
    let run_trk = |cam: usize, sc: SceneKind, frames: usize| {
        let mut l = DualAfLab::new();
        l.set_camera(cam);
        l.set_preset(1, AfPreset::FullWholeSystemSensorShift);
        l.set_scene(sc);
        l.set_shooting_mode(ShootingMode::Tracking);
        for _ in 0..frames {
            l.tick(dt);
        }
        assert_eq!(l.sys_a.total_safety_violations(), 0);
        assert_eq!(l.sys_b.total_safety_violations(), 0);
        l
    };
    let gm1_sp = run_trk(8, SceneKind::ErraticSprintAndStop, 240);
    let gm5_sp = run_trk(10, SceneKind::ErraticSprintAndStop, 240);
    let au_gm1 = gm1_sp.sys_a.stock_obs_audit().unwrap();
    let au_gm5 = gm5_sp.sys_a.stock_obs_audit().unwrap();
    assert_eq!(au_gm1.eye_detections_fed, 0);
    assert!(!au_gm1.saw_eye_selected && au_gm1.saw_face_selected);
    assert!(au_gm5.eye_detections_fed > 0 && au_gm5.saw_eye_selected);
    assert!(gm5_sp
        .sys_a
        .stock_descriptor()
        .unwrap()
        .fusion
        .contains("44/143"));
    assert!(gm1_sp
        .sys_a
        .stock_descriptor()
        .unwrap()
        .fusion
        .contains("unclamped"));
    {
        let mut l = DualAfLab::new();
        l.set_camera(8);
        l.set_scene(SceneKind::DaylightStreetPortrait);
        l.set_shooting_mode(ShootingMode::Tracking);
        l.tap_focus(0.15, 0.85);
        for _ in 0..30 {
            l.tick(dt);
        }
        let au = l.sys_a.stock_obs_audit().unwrap();
        assert!(au.patch_tracks_fed > 0 && au.luma_grids_fed == 0);
    }

    // 3. Fujifilm X100VI vs X-T30 III: phase active, X-T30 III faster than derated X100VI,
    //    strong unobstructed tracking, loses to B on fence/crossover/dim bar, Sets 1-5 distinct
    //    with Set 2 holding across a brief competing-subject occluder longer than Set 3.
    let x100_day = run_afs(3, SceneKind::DaylightStreetPortrait, None, 120);
    let xt23_day = run_afs(4, SceneKind::DaylightStreetPortrait, None, 120);
    let xt15_day = run_afs(5, SceneKind::DaylightStreetPortrait, None, 120);
    let x100_jmp = run_afs(3, SceneKind::MacroToStreetJump, None, 120);
    let xt23_jmp = run_afs(4, SceneKind::MacroToStreetJump, None, 120);
    let xt15_jmp = run_afs(5, SceneKind::MacroToStreetJump, None, 120);
    for l in [
        &x100_day, &xt23_day, &xt15_day, &x100_jmp, &xt23_jmp, &xt15_jmp,
    ] {
        assert!(l.sys_a.stock_obs_audit().unwrap().saw_pdaf_active);
    }
    assert!(xt23_day.sys_a.settle_ms.unwrap() < x100_day.sys_a.settle_ms.unwrap());
    assert!(xt15_day.sys_a.settle_ms.unwrap() < x100_day.sys_a.settle_ms.unwrap());
    assert!(xt23_jmp.sys_a.settle_ms.unwrap() < x100_jmp.sys_a.settle_ms.unwrap());
    assert!(xt15_jmp.sys_a.settle_ms.unwrap() < x100_jmp.sys_a.settle_ms.unwrap());
    let xt23_sp = run_trk(4, SceneKind::ErraticSprintAndStop, 240);
    assert!(xt23_sp.sys_a.audit.sharp_pct().unwrap() >= 85.0);
    assert!(xt23_sp.sys_a.stock_obs_audit().unwrap().body_detections_fed > 0);
    for sc in [
        SceneKind::WalkBehindFence,
        SceneKind::PillarAndCrowdCrossover,
    ] {
        let l = run_trk(4, sc, 300);
        assert!(
            l.sys_b.audit.sharp_pct().unwrap() > l.sys_a.audit.sharp_pct().unwrap() + 25.0,
            "X-T30 III {sc:?}: B must beat stock on occlusion"
        );
    }
    let x100_dim = run_afs(3, SceneKind::DimBarAndNight, None, 120);
    assert!(
        x100_dim.telemetry()[b_off + 3] > x100_dim.telemetry()[a_off + 3] + 50.0,
        "X100VI DimBar: B={:.1}% ({:?}) vs A={:.1}% ({:?})",
        x100_dim.telemetry()[b_off + 3],
        x100_dim.sys_b.settle_ms,
        x100_dim.telemetry()[a_off + 3],
        x100_dim.sys_a.settle_ms,
    );
    assert!(fuji_pdaf_f_stop_gain(2.0) > fuji_pdaf_f_stop_gain(16.0));
    assert_eq!(fuji_pdaf_f_stop_gain(45.0), 0.0);
    let sets = [
        FujiAfcCustomSet::Set1,
        FujiAfcCustomSet::Set2,
        FujiAfcCustomSet::Set3,
        FujiAfcCustomSet::Set4,
        FujiAfcCustomSet::Set5,
    ];
    for (i, a) in FUJI_AFC_PRESETS.iter().enumerate() {
        for b in &FUJI_AFC_PRESETS[(i + 1)..] {
            assert_ne!(a, b);
        }
    }
    let mut flab = DualAfLab::new();
    flab.set_camera(4);
    for set in sets {
        flab.set_fuji_afc_set(set);
        assert_eq!(
            flab.sys_a
                .stock_camera_af()
                .unwrap()
                .config()
                .fuji_custom_set,
            set
        );
    }
    let switch_ms_for = |set: FujiAfcCustomSet| -> f64 {
        let cfg = StockAfConfig {
            mode: StockFocusMode::AfC,
            fuji_custom_set: set,
            ..StockAfConfig::default()
        };
        let mut af = StockCameraAf::with_config(lab_camera_profile(4), cfg);
        let mk_det = |cid: u16, cx: f32, score: f32| StockDetection {
            candidate_id: cid,
            is_human: true,
            subject_class: None,
            part: StockSubjectPart::Face,
            roi: StockRoi::from_center_size(cx, 0.45, 0.14, 0.18),
            score,
            measured_defocus_um: Some(0.0),
            color_similarity: 0.9,
            extent_units: [0, 0],
        };
        let d1 = [mk_det(1, 0.25, 0.90)];
        let d2 = [mk_det(2, 0.75, 0.96)];
        let cdaf = CdafSample {
            fv_hi: 100.0,
            fv_lo: 100.0,
            luma: 120.0,
            noise_floor_est: 2.0,
            detail: None,
        };
        let step_ms = 16.0;
        let mut t = 0.0;
        for _ in 0..10 {
            let mut obs = StockFrameObs::basic(t, step_ms, 100, MotorDir::Near, cdaf, &[], 2.0);
            obs.detections = &d1;
            let _ = af.step_frame(&obs);
            t += step_ms;
        }
        let t0 = t;
        for _ in 0..80 {
            let mut obs = StockFrameObs::basic(t, step_ms, 100, MotorDir::Near, cdaf, &[], 2.0);
            obs.detections = &d2;
            let out = af.step_frame(&obs);
            if out.active_roi.center().0 > 0.55 {
                return t - t0;
            }
            t += step_ms;
        }
        f64::INFINITY
    };
    let (sw2, sw3, sw4) = (
        switch_ms_for(FujiAfcCustomSet::Set2),
        switch_ms_for(FujiAfcCustomSet::Set3),
        switch_ms_for(FujiAfcCustomSet::Set4),
    );
    assert!(
        sw2 > sw3 && sw3 > sw4,
        "Fuji Set 2 ({sw2} ms) must hold longer than Set 3 ({sw3} ms) > Set 4 ({sw4} ms)"
    );

    // 4. Reference Dual-Pixel (120 Hz, fast full-frame phase) & Reference Compact Contrast
    //    (0% phase, face-only, backlash-compensated hunt).
    let rdp_day = run_afs(6, SceneKind::DaylightStreetPortrait, None, 60);
    let rdp_out = run_afs(6, SceneKind::OuterCornerPhaseBlind, None, 60);
    let au_rdp = rdp_day.sys_a.stock_obs_audit().unwrap();
    assert_eq!(au_rdp.max_sub_n, 2);
    assert_eq!(au_rdp.max_requested_hz, 120);
    assert!(au_rdp.saw_pdaf_active && rdp_out.sys_a.stock_obs_audit().unwrap().saw_pdaf_active);
    assert!(rdp_day.sys_a.settle_ms.unwrap() < 80.0);

    let rcc_day = run_afs(7, SceneKind::DaylightStreetPortrait, None, 120);
    let au_rcc = rcc_day.sys_a.stock_obs_audit().unwrap();
    assert_eq!(au_rcc.pdaf_zones_fed, 0);
    assert_eq!(au_rcc.eye_detections_fed, 0);
    assert_eq!(au_rcc.body_detections_fed, 0);
    assert!(!au_rcc.saw_pdaf_active);
    assert!(rcc_day.sys_a.lens.reversals >= 1);
    assert!(rcc_day.telemetry()[a_off + 3] >= 95.0);
    assert!(rcc_day.sys_a.settle_ms.unwrap() > gr4_day.sys_a.settle_ms.unwrap());
}

#[test]
fn stock_vs_cooperative_all_11_cameras_x_12_scenes_and_custom_overrides() {
    use crate::plant::{
        lab_camera_profile, pinhole_fov_scale, resolve_camera_profile, LAB_CAMERA_PROFILES,
    };

    let dt = 1000.0 / 60.0;
    let a_off = TELEM_GLOBAL_F32S;
    let b_off = TELEM_GLOBAL_F32S + TELEM_SYS_F32S;

    let check_frame = |lab: &DualAfLab, tag: &str| {
        assert_eq!(lab.sys_a.total_safety_violations(), 0, "{tag} A viol");
        assert_eq!(lab.sys_b.total_safety_violations(), 0, "{tag} B viol");
        assert_eq!(lab.sys_a.shift.z_um, 0.0, "{tag} A axial shift");
        let t = lab.telemetry();
        assert_eq!(t[a_off + 60], 0.0, "{tag} A mask must stay off");
        for off in [a_off, b_off] {
            for k in [0, 1, 3, 4, 20, 33, 34, 85] {
                assert!(
                    t[off + k].is_finite(),
                    "{tag} t[{}]={}",
                    off + k,
                    t[off + k]
                );
            }
            let (id_ms, st_ms) = (t[off + 106], t[off + 107]);
            if id_ms.is_finite() && id_ms > 0.0 && st_ms.is_finite() && st_ms > 0.0 {
                assert!(id_ms <= st_ms + 1e-3, "{tag} id={id_ms} > settle={st_ms}");
            }
        }
        assert!(t[crate::TELEM_OPTICS_OFFSET].is_finite(), "{tag} fovScale");
    };

    // Full 11 cameras x 12 scenes x 4 shooting modes (SingleShot, Continuous, FullPressSnap, Tracking).
    for cam in 0..LAB_CAMERA_PROFILES.len() {
        for sc in SceneKind::ALL {
            for mode in ShootingMode::ALL {
                let mut lab = DualAfLab::new();
                lab.set_camera(cam);
                lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
                lab.set_scene(sc);
                lab.set_shooting_mode(mode);
                for _ in 0..10 {
                    lab.tick(dt);
                }
                check_frame(&lab, &format!("cam={cam} {sc:?} {mode:?}"));
            }
        }
    }

    // Custom optics, aperture, motor speed (incl. scaled ramp_table), and phase area overrides.
    for cam in 0..LAB_CAMERA_PROFILES.len() {
        let base = lab_camera_profile(cam);
        let (slow_p, _) = resolve_camera_profile(
            cam,
            &HardwareOverrides {
                motor_speed_scale: 0.25,
                ..Default::default()
            },
        );
        assert!(
            slow_p.lens.actuator.max_velocity_sps < base.lens.actuator.max_velocity_sps,
            "cam {cam} motor_speed_scale=0.25 must scale down max_velocity_sps"
        );
        for (fl, sw, ph, ms, ap) in [
            (
                Some(10.0),
                Some(44.0),
                Some(0.0),
                0.25,
                Some(base.lens.max_f_number),
            ),
            (
                Some(135.0),
                Some(8.0),
                Some(98.0),
                2.50,
                Some(base.lens.min_f_number),
            ),
            (Some(32.0), None, None, 1.0, Some(22.0)),
        ] {
            let mut lab = DualAfLab::new();
            lab.set_camera(cam);
            lab.set_scene(SceneKind::DaylightStreetPortrait);
            lab.hw = HardwareOverrides {
                aperture_f: ap,
                focal_length_mm: fl,
                sensor_width_mm: sw,
                phase_area_pct: ph,
                motor_speed_scale: ms,
                ..Default::default()
            };
            lab.rebuild_systems(true);
            let (rp, _) = resolve_camera_profile(cam, &lab.hw);
            let want_fov = pinhole_fov_scale(&rp);
            for _ in 0..12 {
                lab.tick(dt);
            }
            check_frame(&lab, &format!("ov cam={cam} fl={fl:?} ph={ph:?}"));
            assert!(
                (f64::from(lab.telemetry()[crate::TELEM_OPTICS_OFFSET]) - want_fov).abs() < 1e-4
            );
            if ph == Some(0.0) {
                assert_eq!(lab.sys_a.stock_obs_audit().unwrap().pdaf_zones_fed, 0);
            }
        }
    }

    // Verified GM1 64mm tele (2,944 optical steps, 1.408 um/step, 28,800 pps) must settle cleanly
    // in Tracking without hanging, and paired all-scenes batch runs cleanly on all 11 cameras.
    for (sc, frames, max_ms) in [
        (SceneKind::DaylightStreetPortrait, 120, Some(200.0)),
        (SceneKind::ErraticSprintAndStop, 300, None),
    ] {
        let mut lab = DualAfLab::new();
        lab.set_camera(9);
        lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
        lab.set_scene(sc);
        lab.set_shooting_mode(ShootingMode::Tracking);
        for _ in 0..frames {
            lab.tick(dt);
        }
        let st = lab
            .sys_b
            .settle_ms
            .unwrap_or_else(|| panic!("GM1 tele B must not hang on {sc:?}"));
        if let Some(cap) = max_ms {
            assert!(st < cap, "GM1 tele B {sc:?} settle {st:.1} ms >= {cap}");
        }
        assert_eq!(lab.sys_b.total_safety_violations(), 0);
    }
    for cam in 0..LAB_CAMERA_PROFILES.len() {
        let mut req = base_req(cam, SceneKind::DaylightStreetPortrait);
        req.all_scenes = true;
        req.trials = 24;
        req.cfg_a = AfSystemConfig::for_preset(AfPreset::CameraStock);
        req.cfg_b = AfSystemConfig::for_preset(AfPreset::FullWholeSystemSensorShift);
        let rep = run_paired_batch(&req, None);
        assert_eq!(rep.system_a.total_violations(), 0, "batch cam {cam} A");
        assert_eq!(rep.system_b.total_violations(), 0, "batch cam {cam} B");
        assert_eq!(
            rep.system_a.peak_axial_shift_um, 0.0,
            "batch cam {cam} A shift"
        );
        assert!(
            rep.system_b.sharp_per_100 >= rep.system_a.sharp_per_100,
            "batch cam {cam}: B ({:.1}%) vs A ({:.1}%)",
            rep.system_b.sharp_per_100,
            rep.system_a.sharp_per_100
        );
    }
}

#[test]
fn lens_plant_fractional_step_carry_preserves_400hz_scan_speed() {
    let (prof, _) = resolve_camera_profile(0, &HardwareOverrides::default());
    let mut plant = crate::plant::LensPlant::new(&prof, 0.0, 1);
    let start = plant.commanded_pulse;
    let sub_dt = (1_000.0 / 60.0) / 7.0; // 2.381 ms -> 800 pps = 1.905 pls/sub-tick
    for _ in 0..70 {
        let cur = plant.commanded_pulse;
        plant.command_move(&prof, None, cur + 2, 800);
        plant.advance(&prof, sub_dt);
    }
    let moved = plant.commanded_pulse - start;
    // Exact 800 pps * (70 * 2.381 ms = 166.67 ms) = 133.3 steps (was truncated to 70 = 420 pps).
    assert!(
        (132..=134).contains(&moved),
        "expected ~133 steps at 800 pps over 10 frames, got {moved}"
    );
    assert_eq!(plant.slew_violations, 0);

    // Reversing direction clears the fractional remainder so the first reverse step stays 1.
    let peak = plant.commanded_pulse;
    plant.command_move(&prof, None, peak - 2, 800);
    plant.advance(&prof, sub_dt);
    assert_eq!(peak - plant.commanded_pulse, 1);
}

#[test]
fn ricoh_erratic_sprint_and_stop_tracking_depth_and_transitions() {
    let q7 = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../af/vision/weights/person_head_nano_v1.q7"
    ))
    .expect("read person_head_nano_v1.q7");
    let dt = 1_000.0 / 60.0;
    let frames = 330usize; // Full 5 s sprint/stop/retreat/second-sprint loop + wrap.

    let make_lab = |cam: usize| {
        let mut lab = DualAfLab::new();
        assert!(lab.weights.load_person_head_q7(&q7));
        lab.set_camera(cam);
        lab.set_preset(0, AfPreset::CameraStock);
        lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
        lab.set_scene(SceneKind::ErraticSprintAndStop);
        lab.set_shooting_mode(ShootingMode::Tracking);
        lab
    };

    for (cam, name, min_a_sharp, min_b_sharp) in [
        (0usize, "ricoh_gr4", 60.0_f32, 97.0_f32),
        (1usize, "ricoh_gr3", 48.0_f32, 97.0_f32),
        (2usize, "ricoh_gr3x", 48.0_f32, 93.0_f32),
    ] {
        for tap_kind in ["auto", "face", "torso"] {
            let mut lab = make_lab(cam);
            let mut a_min_foc = f32::INFINITY;
            let mut a_max_foc = 0.0_f32;
            let mut a_stop_err_min = f32::INFINITY;
            let mut b_stop_err_max = 0.0_f32;
            for f in 0..frames {
                if f == 5 && tap_kind != "auto" {
                    let sf = lab.last_scene;
                    let bx = if tap_kind == "face" {
                        sf.face_box
                    } else {
                        sf.torso_box
                    };
                    lab.tap_focus(0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3]));
                }
                lab.tick(dt);
                let t = lab.telemetry();
                let true_d = t[8];
                let afoc = t[64];
                let bfoc = t[192];
                for (lbl, v) in [
                    ("true_d", true_d),
                    ("afoc", afoc),
                    ("bfoc", bfoc),
                    ("ablur", t[64 + 6]),
                    ("bblur", t[192 + 6]),
                    ("a_held", t[64 + 111]),
                    ("a_sharp", t[64 + 112]),
                    ("b_held", t[192 + 111]),
                    ("b_sharp", t[192 + 112]),
                ] {
                    assert!(v.is_finite(), "{name}/{tap_kind} f={f} {lbl} non-finite");
                }
                if f >= 5 {
                    a_min_foc = a_min_foc.min(afoc);
                    a_max_foc = a_max_foc.max(afoc);
                }
                // Abrupt close-up stop at ~0.95 m (f = 120..135).
                if (120..=135).contains(&f) {
                    a_stop_err_min = a_stop_err_min.min((afoc - true_d).abs());
                    b_stop_err_max = b_stop_err_max.max((bfoc - true_d).abs());
                }
            }
            let t = lab.telemetry();
            assert_eq!(
                lab.sys_a.total_safety_violations(),
                0,
                "{name}/{tap_kind} A violations"
            );
            assert_eq!(
                lab.sys_b.total_safety_violations(),
                0,
                "{name}/{tap_kind} B violations"
            );

            // System B must track sharply across auto, face-tap, AND torso-tap with 0 swaps.
            let (b_held, b_sharp, b_swaps) = (t[192 + 111], t[192 + 112], t[192 + 114] as i32);
            assert!(
                b_held >= 95.0,
                "{name}/{tap_kind} B held={b_held:.1}% < 95%"
            );
            assert!(
                b_sharp >= min_b_sharp,
                "{name}/{tap_kind} B sharp={b_sharp:.1}% < {min_b_sharp:.1}%"
            );
            assert_eq!(b_swaps, 0, "{name}/{tap_kind} B swaps={b_swaps}");
            assert!(
                b_stop_err_max < 0.12,
                "{name}/{tap_kind} B abrupt-stop err={b_stop_err_max:.3} m"
            );

            let (a_held, a_sharp) = (t[64 + 111], t[64 + 112]);
            if tap_kind != "torso" {
                assert!(
                    a_held >= 95.0,
                    "{name}/{tap_kind} A held={a_held:.1}% < 95%"
                );
                assert!(
                    a_sharp >= min_a_sharp,
                    "{name}/{tap_kind} A sharp={a_sharp:.1}% < {min_a_sharp:.1}%"
                );
                assert!(
                    a_min_foc > 0.50 && a_min_foc < 1.25 && a_max_foc > 3.0,
                    "{name}/{tap_kind} A focus range [{a_min_foc:.2}, {a_max_foc:.2}] m"
                );
                assert!(
                    a_stop_err_min < 0.35,
                    "{name}/{tap_kind} A failed to settle at 0.95 m stop (min err={a_stop_err_min:.2} m)"
                );
            } else {
                // Non-face torso tap runs Ricoh's frozen 8x8 SSD tracker strictly at 60 Hz cadence.
                let aud = lab.sys_a.stock_obs_audit().expect("stock audit");
                assert!(
                    aud.luma_grids_fed > 0 && aud.luma_grids_fed <= (frames - 4) as u32,
                    "{name}/torso luma_grids_fed={} must stay at 60 Hz (<= {})",
                    aud.luma_grids_fed,
                    frames - 4
                );
            }
        }
    }

    // Mode, camera, mid-sprint tap, background tap, and re-tap transitions stay coherent.
    let mut lab = make_lab(0);
    for cam in [0usize, 1, 2, 0] {
        lab.set_camera(cam);
        for _ in 0..15 {
            lab.tick(dt);
        }
        assert_eq!(lab.sys_a.total_safety_violations(), 0);
        assert_eq!(lab.sys_b.total_safety_violations(), 0);
    }
    lab.set_shooting_mode(ShootingMode::Continuous);
    for _ in 0..15 {
        lab.tick(dt);
    }
    lab.set_shooting_mode(ShootingMode::Tracking);
    for _ in 0..60 {
        lab.tick(dt);
    }
    // Tap runner mid-sprint, then background, then re-tap runner face and verify recovery.
    let sf = lab.last_scene;
    lab.tap_focus(
        0.5 * (sf.face_box[0] + sf.face_box[2]),
        0.5 * (sf.face_box[1] + sf.face_box[3]),
    );
    for _ in 0..20 {
        lab.tick(dt);
    }
    lab.tap_focus(0.05, 0.05);
    for _ in 0..15 {
        lab.tick(dt);
    }
    let sf = lab.last_scene;
    lab.tap_focus(
        0.5 * (sf.face_box[0] + sf.face_box[2]),
        0.5 * (sf.face_box[1] + sf.face_box[3]),
    );
    for _ in 0..25 {
        lab.tick(dt);
    }
    let t = lab.telemetry();
    assert!(t[64].is_finite() && t[192].is_finite());
    assert!(t[64] > 0.50, "A stuck near macro after re-tap: {}", t[64]);
    assert!(
        (t[192] - t[8]).abs() < 0.25,
        "B did not re-lock runner depth after re-tap: foc={} true={}",
        t[192],
        t[8]
    );
    assert_eq!(lab.sys_a.total_safety_violations(), 0);
    assert_eq!(lab.sys_b.total_safety_violations(), 0);
}

#[test]
fn all_non_ricoh_sprint_pursuit_wide_taps_fuji_sets_and_gr3_whip_pan() {
    use gr_af_core::stock_repro::FujiAfcCustomSet;

    // Signed past-infinity extension parity with `KpActuatorPose::opt_z_um`.
    {
        let mut lab = DualAfLab::new();
        lab.set_camera(9); // panasonic_gm1_12_32_tele
        let inf = f64::from(lab.sys_a.lens.inf_pulse);
        let z_past = lab.sys_a.lens.pulse_to_z_um(inf - 10.0);
        assert!(
            (z_past + 10.0 * lab.sys_a.lens.um_per_step).abs() < 1e-9,
            "expected signed past-infinity z_um, got {z_past}"
        );
    }

    let q7 = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../af/vision/weights/person_head_nano_v1.q7"
    ))
    .expect("read person_head_nano_v1.q7");
    let dt = 1_000.0 / 60.0;
    let frames = 330usize;

    let make_lab = |cam: usize, scene: SceneKind, mode: ShootingMode| {
        let mut lab = DualAfLab::new();
        assert!(lab.weights.load_person_head_q7(&q7));
        lab.set_camera(cam);
        lab.set_preset(0, AfPreset::CameraStock);
        lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
        lab.set_scene(scene);
        lab.set_shooting_mode(mode);
        lab
    };

    // All 8 non-Ricoh cameras (23..64 mm eq.) on Erratic Sprint & Stop across auto/face/torso.
    for (cam, name, min_a_auto, min_a_face, min_b_sharp) in [
        (3usize, "fuji_x100vi", 90.0_f32, 90.0_f32, 95.0_f32),
        (4usize, "fuji_xt30iii", 92.0_f32, 92.0_f32, 95.0_f32),
        (5usize, "fuji_xt30iii_xc15_45", 92.0_f32, 88.0_f32, 92.0_f32),
        (6usize, "ref_ff_dualpixel", 80.0_f32, 80.0_f32, 92.0_f32),
        (7usize, "ref_compact_cdaf", 22.0_f32, 20.0_f32, 50.0_f32),
        (8usize, "panasonic_gm1_12_32", 85.0_f32, 85.0_f32, 92.0_f32),
        (
            9usize,
            "panasonic_gm1_12_32_tele",
            60.0_f32,
            40.0_f32,
            92.0_f32,
        ),
        (10usize, "panasonic_gm5_12_32", 85.0_f32, 85.0_f32, 92.0_f32),
    ] {
        for tap_kind in ["auto", "face", "torso"] {
            let mut lab = make_lab(cam, SceneKind::ErraticSprintAndStop, ShootingMode::Tracking);
            let mut a_min_foc = f32::INFINITY;
            let mut a_max_foc = 0.0_f32;
            let mut b_min_foc = f32::INFINITY;
            let mut b_max_foc = 0.0_f32;
            for f in 0..frames {
                if f == 5 && tap_kind != "auto" {
                    let sf = lab.last_scene;
                    let bx = if tap_kind == "face" {
                        sf.face_box
                    } else {
                        sf.torso_box
                    };
                    lab.tap_focus(0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3]));
                }
                lab.tick(dt);
                let t = lab.telemetry();
                let (afoc, bfoc) = (t[64], t[192]);
                assert!(
                    afoc.is_finite()
                        && bfoc.is_finite()
                        && t[64 + 112].is_finite()
                        && t[192 + 112].is_finite(),
                    "{name}/{tap_kind} f={f} non-finite telemetry"
                );
                if f >= 10 {
                    a_min_foc = a_min_foc.min(afoc);
                    a_max_foc = a_max_foc.max(afoc);
                    b_min_foc = b_min_foc.min(bfoc);
                    b_max_foc = b_max_foc.max(bfoc);
                }
            }
            let t = lab.telemetry();
            assert_eq!(
                lab.sys_a.total_safety_violations(),
                0,
                "{name}/{tap_kind} A violations"
            );
            assert_eq!(
                lab.sys_b.total_safety_violations(),
                0,
                "{name}/{tap_kind} B violations"
            );
            let (b_held, b_sharp, b_swaps) = (t[192 + 111], t[192 + 112], t[192 + 114] as i32);
            assert!(
                b_held >= 90.0,
                "{name}/{tap_kind} B held={b_held:.1}% < 90%"
            );
            assert!(
                b_sharp >= min_b_sharp,
                "{name}/{tap_kind} B sharp={b_sharp:.1}% < {min_b_sharp:.1}%"
            );
            assert_eq!(b_swaps, 0, "{name}/{tap_kind} B swaps={b_swaps}");
            assert!(
                b_min_foc > 0.45 && b_min_foc < 1.25 && b_max_foc > 3.0,
                "{name}/{tap_kind} B focus range [{b_min_foc:.2}, {b_max_foc:.2}] m"
            );
            if tap_kind != "torso" {
                let min_a = if tap_kind == "auto" {
                    min_a_auto
                } else {
                    min_a_face
                };
                let a_sharp = t[64 + 112];
                assert!(
                    a_sharp >= min_a,
                    "{name}/{tap_kind} A sharp={a_sharp:.1}% < {min_a:.1}%"
                );
                if cam != 7 {
                    assert!(
                        a_min_foc < 1.40 && a_max_foc > 3.0,
                        "{name}/{tap_kind} A focus range [{a_min_foc:.2}, {a_max_foc:.2}] m"
                    );
                } else {
                    assert!(
                        a_max_foc > a_min_foc + 0.5,
                        "{name}/{tap_kind} A focus stuck in [{a_min_foc:.2}, {a_max_foc:.2}] m"
                    );
                }
            }
        }
    }

    // Static background tap on wide-angle 23/24 mm cameras must never false-promote to Face/Person.
    for cam in [5usize, 8, 10] {
        let mut lab = make_lab(cam, SceneKind::ErraticSprintAndStop, ShootingMode::Tracking);
        for _ in 0..5 {
            lab.tick(dt);
        }
        lab.tap_focus(0.05, 0.05);
        for _ in 0..10 {
            lab.tick(dt);
        }
        assert!(
            !(1..=5).contains(&lab.sys_b.target_kind_code),
            "cam={cam} background tap false-promoted to kind={}",
            lab.sys_b.target_kind_code
        );
    }

    // Fujifilm X100VI & X-T30 III Custom Sets 1..5 stay sharp and preserve X-T30 III >= X100VI.
    for set in [
        FujiAfcCustomSet::Set1,
        FujiAfcCustomSet::Set2,
        FujiAfcCustomSet::Set3,
        FujiAfcCustomSet::Set4,
        FujiAfcCustomSet::Set5,
    ] {
        let mut scores = [0.0_f32; 2];
        for (i, (cam, min_s)) in [(3usize, 80.0_f32), (4usize, 92.0_f32)]
            .into_iter()
            .enumerate()
        {
            let mut lab = make_lab(cam, SceneKind::ErraticSprintAndStop, ShootingMode::Tracking);
            lab.set_fuji_afc_set(set);
            for _ in 0..frames {
                lab.tick(dt);
            }
            scores[i] = lab.telemetry()[64 + 112];
            assert!(
                scores[i] >= min_s,
                "cam={cam} {set:?} A sharp={:.1}% < {min_s:.1}%",
                scores[i]
            );
            assert_eq!(lab.sys_a.total_safety_violations(), 0);
        }
        assert!(
            scores[1] >= scores[0],
            "{set:?} expected X-T30 III ({:.1}%) >= X100VI ({:.1}%)",
            scores[1],
            scores[0]
        );
    }

    // GR III & GR IIIx Whip-Pan & Reframe: ReframeMemory must never compound 1/cos toward macro.
    for (cam, name) in [(1usize, "ricoh_gr3"), (2usize, "ricoh_gr3x")] {
        for (mode, n, min_sharp) in [
            (ShootingMode::Continuous, 240usize, 95.0_f32),
            (ShootingMode::Tracking, 330usize, 85.0_f32),
        ] {
            let mut lab = make_lab(cam, SceneKind::ReframeAndWhipPan, mode);
            let mut b_min_foc = f32::INFINITY;
            for f in 0..n {
                lab.tick(dt);
                if f >= 10 {
                    b_min_foc = b_min_foc.min(lab.telemetry()[192]);
                }
            }
            let b_sharp = lab.telemetry()[192 + 112];
            assert!(
                b_sharp >= min_sharp,
                "{name}/{mode:?} WhipPan B sharp={b_sharp:.1}% < {min_sharp:.1}%"
            );
            if mode == ShootingMode::Continuous {
                assert!(
                    b_min_foc > 1.5,
                    "{name}/Continuous WhipPan B drifted toward macro: min_foc={b_min_foc:.2} m"
                );
            }
            assert_eq!(lab.sys_b.total_safety_violations(), 0);
        }
    }
}

#[test]
fn exhausted_hold_hillclimb_heavy_defocus_no_false_lock_and_climbs_to_peak() {
    use crate::system::LockBadge;

    let dt = 16.67_f64;
    let nf = (1.0_f64, 0.85_f64);
    let make_tele = || {
        let mut lab = DualAfLab::new();
        lab.set_camera(9); // panasonic_gm1_12_32_tele (long-stroke 30.72 mm CDAF)
        lab.set_preset(1, AfPreset::FullWholeSystemSensorShift);
        lab.set_scene(SceneKind::DimCafeWalk);
        lab.set_shooting_mode(ShootingMode::Tracking);
        let prof = *LAB_CAMERA_PROFILES[9];
        let ap = lab.hw.aperture_f.unwrap_or(5.6);
        let scene = lab.last_scene;
        (lab, prof, ap, scene)
    };

    // (a) Constant heavy-defocus plateau (`fv_hi = 1.60 * nf`, `fv_lo = 6.60 * nf`, so blended
    //     `3.91 > 2.5 * nf_hi`): must never flip scale, reverse on step 2, trap around `z0`, or
    //     falsely latch `LockBadge::Locked`.
    {
        let (mut lab, prof, ap, scene) = make_tele();
        let z0 = lab.sys_b.lens.estimated_open_loop_z_um(&prof);
        let mut prev_z = z0;
        let mut first_step_sign = 0.0_f64;
        for s in 0..20u32 {
            let t_ms = f64::from(s + 1) * dt;
            lab.sys_b.step_exhausted_hold_hillclimb(
                &prof,
                ap,
                &scene,
                (1.60, 6.60),
                nf,
                (dt, t_ms),
            );
            for _ in 0..4 {
                lab.sys_b.lens.advance(&prof, dt);
            }
            assert_ne!(
                lab.sys_b.badge,
                LockBadge::Locked,
                "step {s}: false Locked on constant heavy-defocus plateau"
            );
            let z = lab.sys_b.lens.estimated_open_loop_z_um(&prof);
            let dz = z - prev_z;
            if s == 0 {
                assert!(dz.abs() > 1.0, "expected initial probe move from z0={z0}");
                first_step_sign = dz.signum();
            } else if s < 10 {
                assert!(
                    dz * first_step_sign > 1.0,
                    "step {s}: unexpected reversal/stall on flat heavy-defocus plateau (prev={prev_z:.1}, z={z:.1})"
                );
            }
            prev_z = z;
        }
        assert!(
            (prev_z - z0).abs() > 250.0,
            "lens stayed trapped near z0={z0:.1} (final z={prev_z:.1})"
        );
    }

    // (b) Heavy-defocus basin starting near `(1.60, 6.60)` and rising smoothly across
    //     `fv_hi = 1.85 * nf_hi` to a true peak at `z0 + 450 um`: must climb to the peak, lock
    //     near it, and stay locked without cycling into a 3-frame false-lock reset loop.
    {
        let (mut lab, prof, ap, scene) = make_tele();
        let z0 = lab.sys_b.lens.estimated_open_loop_z_um(&prof);
        let z_peak = z0 + 450.0;
        let crit = prof.lens.critical_half_dof_um(ap).max(10.0);
        let mut lock_streak = 0u32;
        let mut max_lock_streak = 0u32;
        let mut locked_z = f64::NAN;
        for s in 0..60u32 {
            let z = lab.sys_b.lens.estimated_open_loop_z_um(&prof);
            let d = z - z_peak;
            let g_lo = (-0.5 * (d / 380.0).powi(2)).exp();
            let g_hi = (-0.5 * (d / 95.0).powi(2)).exp();
            // At d = -450 um: g_lo ≈ 0.496, g_hi ≈ 0.0 -> fv_hi ≈ 1.60, fv_lo ≈ 6.60.
            let fv_hi = 1.0 + 1.2 * g_lo + 14.0 * g_hi;
            let fv_lo = 0.85 + 11.6 * g_lo;
            let t_ms = f64::from(s + 1) * dt;
            lab.sys_b.step_exhausted_hold_hillclimb(
                &prof,
                ap,
                &scene,
                (fv_hi, fv_lo),
                nf,
                (dt, t_ms),
            );
            for _ in 0..4 {
                lab.sys_b.lens.advance(&prof, dt);
            }
            if lab.sys_b.badge == LockBadge::Locked {
                lock_streak += 1;
                if lock_streak > max_lock_streak {
                    max_lock_streak = lock_streak;
                    locked_z = lab.sys_b.lens.estimated_open_loop_z_um(&prof);
                }
            } else {
                lock_streak = 0;
            }
        }
        assert!(
            max_lock_streak >= 10,
            "expected stable lock (>= 10 consecutive frames), got {max_lock_streak} (final z={:.1}, peak={z_peak:.1})",
            lab.sys_b.lens.estimated_open_loop_z_um(&prof)
        );
        assert!(
            (locked_z - z_peak).abs() <= 1.5 * crit,
            "locked at {locked_z:.1} um instead of near peak {z_peak:.1} um (crit={crit:.1})"
        );
    }
}
