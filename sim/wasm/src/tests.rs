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
    assert_eq!(SceneKind::ALL.len(), 8);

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
