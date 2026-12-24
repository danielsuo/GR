//! Offline end-to-end closed-loop tests for `SubjectHint` and `PersonHead-Nano` -> 2D AF coupling.

use gr_af_core::{AfStatus, CandidateController, SubjectHint, SubjectKind};
use gr_af_vision::decode::{AfAnchorKind, AfTarget, DecodeConfig};
use gr_fw::CameraModel;
use gr_sim_camera::{
    CorrelationMode, PatchGeometry, ReadNoiseMode, ReadoutScratch, SensorNoiseCalibration,
};
use gr_sim_eval::{
    default_candidate_params_2d, run_rgbd_trial, run_vision_af_fixture_smoke,
    subject_hint_from_target, PersonHeadDetector, PreparedRgbdScene,
};
use gr_sim_world::{build_planar_patch, PdafZoneTag, PlanarPatchInput};
use std::path::PathBuf;

const EXPECTED_Q7_SHA256: &str = "ac8aaf2a651fbbc3c14522e64a8090656e46408de1f3b36d5504875f4d9d4754";
const EXPECTED_Q7_BYTES: usize = 108_456;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

fn load_cal() -> SensorNoiseCalibration {
    SensorNoiseCalibration::load(repo_root().join("data/sensor_noise_calibration.json"))
        .expect("load sensor_noise_calibration.json")
}

/// Deterministic broadband-textured `640x480` RGB8 frame with a target box at `fg_depth_m` and
/// the rest of the frame at `other_depth_m` (either a busy far background or a closer distractor).
fn make_two_plane_scene(
    w: usize,
    h: usize,
    box_norm: [f64; 4],
    box_depth_m: f32,
    other_depth_m: f32,
) -> (Vec<u8>, Vec<f32>) {
    let mut rgb = vec![0u8; w * h * 3];
    let mut depth = vec![other_depth_m; w * h];
    for y in 0..h {
        let ny = (y as f64 + 0.5) / (h as f64);
        for x in 0..w {
            let nx = (x as f64 + 0.5) / (w as f64);
            let mut v = (x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ (y as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            v = (v ^ (v >> 30)).wrapping_mul(0x94d0_49bb_1331_11eb);
            let noise = ((v >> 56) as f64) / 255.0;
            // Non-periodic multi-frequency vertical + horizontal structure (high PKR & hv_ratio).
            let wave = 0.5
                + 0.25 * (x as f64 * 0.37 + (y as f64 * 0.11).sin()).sin()
                + 0.25 * (x as f64 * 0.89).cos();
            let lum = (25.0 + 200.0 * (0.55 * wave + 0.45 * noise)).clamp(0.0, 255.0) as u8;
            let i = y * w + x;
            rgb[i * 3] = lum;
            rgb[i * 3 + 1] = lum;
            rgb[i * 3 + 2] = lum;
            if nx >= box_norm[0] && nx <= box_norm[2] && ny >= box_norm[1] && ny <= box_norm[3] {
                depth[i] = box_depth_m;
            }
        }
    }
    (rgb, depth)
}

#[test]
fn subject_hint_tile_mask_geometry_and_validation() {
    let roi = [0.3, 0.3, 0.6, 0.6];
    let mk = |bbox: [f64; 4], conf: f64, kind: SubjectKind| SubjectHint {
        kind,
        bbox_norm: bbox,
        anchor_norm: [0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])],
        confidence: conf,
        roi_bbox_norm: roi,
    };

    // Disjoint -> 0, uniform weights.
    let disjoint = mk([0.0, 0.0, 0.2, 0.2], 0.9, SubjectKind::Head);
    assert_eq!(disjoint.tile_mask_3x3(), 0);
    assert_eq!(disjoint.active_partial_mask(), 0);
    assert_eq!(disjoint.tile_weights_3x3(), [1.0; 9]);

    // Full cover -> 0x1ff, inactive partial mask (leaves default clustering unchanged).
    let full = mk([0.1, 0.1, 0.9, 0.9], 0.9, SubjectKind::Person);
    assert_eq!(full.tile_mask_3x3(), SubjectHint::ALL_TILES_MASK);
    assert_eq!(full.active_partial_mask(), 0);
    assert_eq!(full.tile_weights_3x3(), [1.0; 9]);

    // Left column (tiles 0, 3, 6).
    let left = mk([0.3, 0.3, 0.4, 0.6], 0.8, SubjectKind::Head);
    let expected_left = (1 << 0) | (1 << 3) | (1 << 6);
    assert_eq!(left.tile_mask_3x3(), expected_left);
    assert_eq!(left.active_partial_mask(), expected_left);
    let w = left.tile_weights_3x3();
    assert!(w[0] > 2.0 && w[3] > 2.0 && w[6] > 2.0);
    assert!((w[1] - 0.15).abs() < 1e-12 && (w[8] - 0.15).abs() < 1e-12);

    // Tiny sub-tile head (< 25% of center tile 4) still selects tile 4.
    let tiny = mk([0.44, 0.44, 0.46, 0.46], 0.6, SubjectKind::Head);
    assert_eq!(tiny.tile_mask_3x3(), 1 << 4);

    // Below threshold, NaN, and inverted boxes are all rejected.
    assert_eq!(
        mk([0.3, 0.3, 0.4, 0.6], 0.49, SubjectKind::Head).tile_mask_3x3(),
        0
    );
    assert_eq!(
        mk([0.3, 0.3, 0.4, 0.6], f64::NAN, SubjectKind::Head).tile_mask_3x3(),
        0
    );
    assert_eq!(
        mk([0.5, 0.3, 0.4, 0.6], 0.9, SubjectKind::Head).tile_mask_3x3(),
        0
    );
    assert_eq!(
        mk([0.3, 0.3, 0.4, 0.6], 1.1, SubjectKind::Head).tile_mask_3x3(),
        0
    );

    // Q16 conversion from PersonHead-Nano AfTarget preserves class & normalized bounds.
    let t = AfTarget {
        anchor: AfAnchorKind::HeadEyePlane,
        x_q16: 32_768,
        y_q16: 16_384,
        score_q16: 49_151,
        priority_u32: 100,
        box_x0_q16: 0,
        box_y0_q16: 0,
        box_x1_q16: 65_535,
        box_y1_q16: 65_535,
    };
    let h = subject_hint_from_target(&t, roi);
    assert_eq!(h.kind, SubjectKind::Head);
    assert_eq!(h.bbox_norm, [0.0, 0.0, 1.0, 1.0]);
    assert!((h.confidence - 0.75).abs() < 1e-3);
}

#[test]
fn disjoint_and_full_hints_are_bit_identical_to_unhinted() {
    let cal = load_cal();
    let spec = CameraModel::Kb588.spec();
    let (w, h) = (640, 480);
    let (rgb, depth) = make_two_plane_scene(w, h, [0.425, 0.43, 0.475, 0.57], 1.8, 6.5);
    let patch = build_planar_patch(&PlanarPatchInput {
        id: "bit_ident",
        dataset: "synthetic",
        split: None,
        rgb8: &rgb,
        depth_m: &depth,
        width: w,
        height: h,
        center_norm: [0.5, 0.5],
        geom: PatchGeometry::default(),
        pdaf_zone: PdafZoneTag::PdafCenterImx293,
        subject_depth_m: 1.8,
        bg_depth_m: Some(6.5),
        regime_tags: &[],
    });
    let exp = cal.exposure_for(&spec, 12.0, 2.8, ReadNoiseMode::OpticalBlack);
    let params = default_candidate_params_2d(&spec);
    let mut scene = PreparedRgbdScene::new(&patch, &spec, 2.8);
    let mut scratch = ReadoutScratch::default();

    let mut run = |hint: Option<SubjectHint>| {
        scene.subject_hint = hint;
        let mut ctrl = CandidateController::new(params);
        run_rgbd_trial(
            &scene,
            &spec,
            &exp,
            CorrelationMode::Zncc,
            42,
            &mut scratch,
            &mut ctrl,
        )
    };
    let none = run(None);
    let disjoint = run(Some(SubjectHint {
        kind: SubjectKind::Head,
        bbox_norm: [0.02, 0.02, 0.12, 0.12],
        anchor_norm: [0.07, 0.07],
        confidence: 0.95,
        roi_bbox_norm: patch.roi_bbox_norm,
    }));
    let full = run(Some(SubjectHint {
        kind: SubjectKind::Person,
        bbox_norm: [0.0, 0.0, 1.0, 1.0],
        anchor_norm: [0.5, 0.5],
        confidence: 0.95,
        roi_bbox_norm: patch.roi_bbox_norm,
    }));
    assert_eq!(none, disjoint);
    assert_eq!(none, full);
}

#[test]
fn subject_hint_suppresses_busy_bg_and_closer_distractor_in_pdaf_and_cdaf() {
    let cal = load_cal();
    let spec = CameraModel::Kb588.spec();
    let (w, h) = (640, 480);
    let geom = PatchGeometry::default(); // 96x64 -> 0.15 x 0.1333 of 640x480
    let exp = cal.exposure_for(&spec, 12.0, 2.8, ReadNoiseMode::OpticalBlack);
    let params = default_candidate_params_2d(&spec);
    let coc = spec.optics.coc_crit_um;

    // Test both center PDAF ROI (0.5, 0.5) and outer CDAF-only ROI (0.08, 0.08),
    // and both a 1-tile-wide head vs 6.5 m busy BG and a 3-tile head vs 0.8 m closer distractor.
    for (label, center, zone) in [
        ("pdaf", [0.5, 0.5], PdafZoneTag::PdafCenterImx293),
        ("cdaf", [0.075, 0.07], PdafZoneTag::PdafOuterCdafOnly),
    ] {
        let rx0 = center[0] - 0.5 * (geom.roi_w as f64 / w as f64);
        let ry0 = center[1] - 0.5 * (geom.roi_h as f64 / h as f64);
        let rw = geom.roi_w as f64 / w as f64;
        let rh = geom.roi_h as f64 / h as f64;

        // 1) Left-column (3/9 tiles) head at 1.8 m, 6/9 tiles busy closer distractor at 0.8 m.
        let head_box = [rx0, ry0, rx0 + rw / 3.0, ry0 + rh];
        let (rgb, depth) = make_two_plane_scene(w, h, head_box, 1.8, 0.8);
        let patch = build_planar_patch(&PlanarPatchInput {
            id: "closer_distractor",
            dataset: "synthetic",
            split: None,
            rgb8: &rgb,
            depth_m: &depth,
            width: w,
            height: h,
            center_norm: center,
            geom,
            pdaf_zone: zone,
            subject_depth_m: 1.8,
            bg_depth_m: Some(0.8),
            regime_tags: &[],
        });
        let hint = SubjectHint {
            kind: SubjectKind::Head,
            bbox_norm: head_box,
            anchor_norm: [rx0 + rw / 6.0, ry0 + 0.45 * rh],
            confidence: 0.90,
            roi_bbox_norm: patch.roi_bbox_norm,
        };
        assert_eq!(hint.active_partial_mask(), (1 << 0) | (1 << 3) | (1 << 6));
        let mut scene = PreparedRgbdScene::new(&patch, &spec, 2.8);
        let mut scratch = ReadoutScratch::default();
        let mut c_no = CandidateController::new(params);
        let out_no = run_rgbd_trial(
            &scene,
            &spec,
            &exp,
            CorrelationMode::Zncc,
            7,
            &mut scratch,
            &mut c_no,
        );
        scene.subject_hint = Some(hint);
        let mut c_yes = CandidateController::new(params);
        let out_yes = run_rgbd_trial(
            &scene,
            &spec,
            &exp,
            CorrelationMode::Zncc,
            7,
            &mut scratch,
            &mut c_yes,
        );

        assert!(out_yes.outcome.safety_ok);
        assert_eq!(
            out_yes.outcome.status,
            AfStatus::Locked,
            "{label} hinted should lock"
        );
        assert!(
            out_yes.outcome.blur_diameter_um <= coc,
            "{label} hinted blur {:.2} um > {coc} um (unhinted {:.2} um)",
            out_yes.outcome.blur_diameter_um,
            out_no.outcome.blur_diameter_um
        );
        assert!(
            out_no.outcome.closer_to_background,
            "{label} unhinted should have been pulled to the 0.8 m distractor"
        );

        // 2) Top-left 2/9 tiles head at 1.8 m, 7/9 tiles busy background at 6.5 m.
        let small_head = [rx0, ry0, rx0 + rw / 3.0, ry0 + 2.0 * rh / 3.0];
        let (rgb2, depth2) = make_two_plane_scene(w, h, small_head, 1.8, 6.5);
        let patch2 = build_planar_patch(&PlanarPatchInput {
            id: "small_head_busy_bg",
            dataset: "synthetic",
            split: None,
            rgb8: &rgb2,
            depth_m: &depth2,
            width: w,
            height: h,
            center_norm: center,
            geom,
            pdaf_zone: zone,
            subject_depth_m: 1.8,
            bg_depth_m: Some(6.5),
            regime_tags: &[],
        });
        let hint2 = SubjectHint {
            kind: SubjectKind::Head,
            bbox_norm: small_head,
            anchor_norm: [rx0 + rw / 6.0, ry0 + rh / 3.0],
            confidence: 0.85,
            roi_bbox_norm: patch2.roi_bbox_norm,
        };
        let scene2 = PreparedRgbdScene::new(&patch2, &spec, 2.8).with_subject_hint(Some(hint2));
        let mut c2 = CandidateController::new(params);
        let out2 = run_rgbd_trial(
            &scene2,
            &spec,
            &exp,
            CorrelationMode::Zncc,
            11,
            &mut scratch,
            &mut c2,
        );
        assert!(out2.outcome.safety_ok);
        assert_eq!(
            out2.outcome.status,
            AfStatus::Locked,
            "{label} small head should lock"
        );
        assert!(
            out2.outcome.blur_diameter_um <= coc,
            "{label} small head blur {:.2} um > {coc} um",
            out2.outcome.blur_diameter_um
        );
    }
}

#[test]
fn real_q7_weights_and_offline_fixture_smoke_are_deterministic() {
    let root = repo_root();
    let weights = root.join("af/vision/weights/person_head_nano_v1.q7");
    let data_dir = root.join("data");

    let det = PersonHeadDetector::load_q7(&weights).expect("load real person_head_nano_v1.q7");
    assert_eq!(det.weights_bytes(), EXPECTED_Q7_BYTES);
    assert_eq!(det.weights_sha256(), EXPECTED_Q7_SHA256);
    assert_eq!(det.decode_config(), DecodeConfig::DEFAULT);

    // Corrupt magic must be rejected cleanly.
    let mut bad = std::fs::read(&weights).expect("read q7");
    bad[0] ^= 0xff;
    assert!(PersonHeadDetector::from_q7_bytes(&bad, "bad", DecodeConfig::DEFAULT).is_err());

    let s1 = run_vision_af_fixture_smoke(&data_dir, &weights, ReadNoiseMode::OpticalBlack)
        .expect("fixture smoke 1");
    let s2 = run_vision_af_fixture_smoke(&data_dir, &weights, ReadNoiseMode::OpticalBlack)
        .expect("fixture smoke 2");
    assert_eq!(
        serde_json::to_string(&s1).unwrap(),
        serde_json::to_string(&s2).unwrap()
    );
    assert!(
        !s1.fixture_triggered,
        "synthetic non-human smoke fixture must not trigger"
    );
    for b in &s1.bodies {
        assert_eq!(b.fixture_candidate.safety_violations, 0);
        assert_eq!(b.synthetic_center_candidate.safety_violations, 0);
        assert_eq!(b.synthetic_hinted_candidate.safety_violations, 0);
        assert!(
            b.synthetic_hinted_candidate
                .crit_coc
                .locked_hit_rate_1_0_coc
                > b.synthetic_center_candidate
                    .crit_coc
                    .locked_hit_rate_1_0_coc,
            "{}: hinted locked {:.2} should beat center {:.2}",
            b.model.code(),
            b.synthetic_hinted_candidate
                .crit_coc
                .locked_hit_rate_1_0_coc,
            b.synthetic_center_candidate
                .crit_coc
                .locked_hit_rate_1_0_coc
        );
    }
}
