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
        cfg_a: AfSystemConfig::for_preset(AfPreset::StockCamera),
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
            let b = &t[TELEM_GLOBAL_F32S + TELEM_SYS_F32S..TELEM_TOTAL_F32S];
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
    assert!(
        rep.system_b.sharp_per_100 > rep.system_a.sharp_per_100 + 15.0,
        "expected much higher sharp rate on 0%-phase camera: A={:.1}, B={:.1}",
        rep.system_a.sharp_per_100,
        rep.system_b.sharp_per_100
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
    lab.set_preset(0, AfPreset::StockCamera);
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
            lab.set_preset(0, AfPreset::StockCamera);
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
            0.24,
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
        let r = lab.sys_b.active_roi;
        // Final ROI must stay on the tapped point (allowing <= 0.04 semantic nose->eye promotion).
        assert!(
            tx >= r[0] - 0.04 && tx <= r[2] + 0.04 && ty >= r[1] - 0.04 && ty <= r[3] + 0.04,
            "{label}: final roi {r:?} lost tap ({tx},{ty})"
        );
        assert!(
            max_drift <= 0.055,
            "{label}: tap box drifted {max_drift:.4} from initial bind (roi={r:?})"
        );
        let (prof, ap) = resolve_camera_profile(lab.camera_idx, &lab.hw);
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
    lab.tap_focus(0.65, 0.78);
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
        (0.13, 0.88, "cdaf_foreground_r1"),
        (0.82, 0.56, "cdaf_midground"),
        (0.84, 0.22, "cdaf_background"),
        (0.14, 0.88, "cdaf_foreground"),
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
            lab.set_preset(0, AfPreset::StockCamera);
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
        (0usize, AfPreset::StockCamera, true, 90.0, "StockCamera GR4"),
        (
            1usize,
            AfPreset::StockCamera,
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

    // Verify 0% phase, no IBIS, and lens aperture clamping on GM1 wide (f/3.54..f/22),
    // GM1 tele (f/5.6..f/22), and GM5 wide (f/3.54..f/22).
    for (cam_idx, expected_min_f, expect_evf) in
        [(8usize, 3.54, false), (9, 5.6, false), (10, 3.54, true)]
    {
        let p = lab_camera_profile(cam_idx);
        assert_eq!(p.body.phase_detect.coverage_area_fraction(), 0.0);
        assert!(!body_has_native_ibis(p));
        assert!(p.lens.has_ois);
        assert_eq!(p.body.compute.idle_power_mw > 0.0, expect_evf);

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

    // GM5 EVF energy & CIPA shots-per-charge accounting vs GM1 (no EVF) on identical stimuli.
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
            rep_gm5.system_b.total_mj_per_photo > rep_gm1.system_b.total_mj_per_photo,
            "GM5 ({:.1} mJ) should bill more energy than GM1 ({:.1} mJ) in {bmode:?}",
            rep_gm5.system_b.total_mj_per_photo,
            rep_gm1.system_b.total_mj_per_photo
        );
        assert!(
            rep_gm5.system_b.est_shots_per_charge < rep_gm1.system_b.est_shots_per_charge,
            "GM5 ({:.1} shots) should rate fewer shots than GM1 ({:.1} shots) in {bmode:?}",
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
            // Textured background tap (~12.2 m)
            tap_lab.tap_focus(0.84, 0.42);
            if matches!(mode, ShootingMode::FullPressSnap) {
                tap_lab.full_press_shutter();
                for _ in 0..40 {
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

        // Foreground & portrait taps on GM1/GM5 settle sharply with 0.00 µm jitter.
        let mut fg_lab = DualAfLab::new();
        fg_lab.set_camera(cam_idx);
        fg_lab.set_scene(SceneKind::DaylightStreetPortrait);
        fg_lab.set_preset(1, AfPreset::FullWholeSystem);
        fg_lab.tap_focus(0.13, 0.88);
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
            lab.set_preset(0, AfPreset::StockCamera);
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
                // Check zero `-1.0` sentinel leakage across all split-latency slots.
                for off in [a_off, b_off] {
                    for slot in [19usize, 106, 107, 108, 109, 110] {
                        let v = t[off + slot];
                        assert!(
                            v.is_nan() || (v.is_finite() && v > 0.0),
                            "cam {cam_idx} {mode:?} slot {slot} invalid latency {v}"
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
        wall.set_preset(0, AfPreset::StockCamera);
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

    // 5. Batch JSON emits `null` for untracked Stock `medianIdMs`/`slowIdMs` and valid positive
    //    `medianIdMs <= medianSettleMs` & `slowIdMs <= slowSettleMs` for tracked System B.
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
        lab.set_preset(0, AfPreset::StockCamera);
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
                rid > 0.0 && rid <= rst,
                "{kind:?}: expected 0 < re_id_ms ({rid:.2}) <= re_settle_ms ({rst:.2})"
            );
        }
        assert_eq!(lab.sys_a.total_safety_violations(), 0);
        assert_eq!(lab.sys_b.total_safety_violations(), 0);
        assert!(
            held_b > held_a && sharp_b > sharp_a + 12.0 && held_b >= 80.0 && sharp_b >= 72.0,
            "{kind:?}: B (held={held_b:.1}%, sharp={sharp_b:.1}%) did not materially beat A (held={held_a:.1}%, sharp={sharp_a:.1}%)"
        );
        if let (Some(rla), Some(rlb)) = (aa.mean_relock_ms(), ab.mean_relock_ms()) {
            assert!(
                rlb < rla,
                "{kind:?}: B mean relock ({rlb:.1} ms) must beat A ({rla:.1} ms)"
            );
        }
        assert!(
            ab.drops <= aa.drops && ab.swaps <= aa.swaps && err_b < err_a,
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
    xlab.set_preset(0, AfPreset::StockCamera);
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
        p1_held >= 85.0 && p1_sharp >= 80.0,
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
        blab.set_preset(0, AfPreset::StockCamera);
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
        } else if (3.20..3.44).contains(&phase) {
            assert!(
                (fm - 2.95).abs() < 0.35,
                "mid 2.95m stop overshoot at f={f} (p={phase:.2}s): focus={fm:.3}m"
            );
        } else if t_s > 5.0 && (0.14..0.35).contains(&phase) {
            assert!(
                (fm - 4.20).abs() < 0.70,
                "far 4.20m stop overshoot at f={f} (p={phase:.2}s): focus={fm:.3}m"
            );
        }
    }
    assert_eq!(slab.sys_b.audit.drops, 0);
    assert_eq!(slab.sys_b.audit.swaps, 0);
    assert!(slab.sys_b.audit.sharp_pct().unwrap_or(0.0) >= 92.0);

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

    // (b) FullPressSnap on WalkBehindFence (where face ID would otherwise take ~55 ms) never has
    //     its locked physical `settle_ms` wiped by a late post-snap tracker ID, and records
    //     `id_ms == None` with valid `settle_ms > 0`.
    let mut fsnap = DualAfLab::new();
    fsnap.set_camera(0);
    fsnap.set_scene(SceneKind::WalkBehindFence);
    fsnap.set_shooting_mode(ShootingMode::FullPressSnap);
    fsnap.full_press_shutter();
    for _ in 0..30 {
        fsnap.tick(dt);
    }
    let fst = fsnap
        .sys_b
        .settle_ms
        .expect("WalkBehindFence FullPressSnap must preserve settle_ms across post-snap ticks");
    assert!(fst > 0.0 && fsnap.sys_b.id_ms.is_none());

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
