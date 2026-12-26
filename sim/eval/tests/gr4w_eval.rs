//! Hermetic tests for `GR4W` billing invariants, `DB-120` constants, and
//! library-boundary sealed-`holdout` fail-closed guards.

use std::path::PathBuf;

use gr_sim_eval::gr4w_features::{
    bill_gr4w_on_s1_latency, bill_u5_scene_frame, calibrate_scenenet_sigma_fg,
    f7_correlate_call_ms, make_scenenet_input, roi_xyxy_to_xywh, DB120_CAPACITY_MWH,
    F7_NEON_FULL9_MS_800, GR4W_LV_C, GR4W_LV_H, GR4W_LV_W, MJ_TO_MWH,
};
use gr_sim_eval::{
    run_gr4_pareto, AfqwEvalError, AfqwPaths, Gr4wRunPaths, ParetoBenchmark, ParetoConfig,
    ParetoError, ParetoSplit,
};

#[test]
fn pareto_config_refuses_holdout_for_afqw_and_gr4w_without_disk_read() {
    let cfg_afqw = ParetoConfig {
        split: ParetoSplit::Holdout,
        benchmark: ParetoBenchmark::Rgbd2d,
        data_dir: PathBuf::from("/nonexistent/must_not_read"),
        afqw: AfqwPaths {
            scene: Some(PathBuf::from("/nonexistent/model.afqw")),
            ..AfqwPaths::default()
        },
        ..ParetoConfig::default()
    };
    assert!(matches!(
        run_gr4_pareto(&cfg_afqw),
        Err(ParetoError::Afqw(AfqwEvalError::HoldoutForbidden))
    ));

    let cfg_gr4w = ParetoConfig {
        split: ParetoSplit::Holdout,
        benchmark: ParetoBenchmark::Rgbd2d,
        data_dir: PathBuf::from("/nonexistent/must_not_read"),
        gr4w: Gr4wRunPaths {
            manifest: Some(PathBuf::from("/nonexistent/manifest.json")),
            ..Gr4wRunPaths::default()
        },
        ..ParetoConfig::default()
    };
    assert!(matches!(
        run_gr4_pareto(&cfg_gr4w),
        Err(ParetoError::Afqw(AfqwEvalError::HoldoutForbidden))
    ));
}

#[test]
fn scenenet_sigma_calibration_matches_erfinv_and_scale_floor() {
    // conf = 0.7028 -> q18 = erfinv(0.7028)*sqrt(2) ~= 1.04245 -> 18/q18 ~= 17.267 p.
    let conf = 0.7028_f64;
    let logit = (conf / (1.0 - conf)).ln();
    let s = calibrate_scenenet_sigma_fg(29.439, 4.4_f64.ln(), logit);
    assert!((s - 17.267).abs() < 0.01, "got {s}");
    // Thin-lens relative scale floor dominates at large p_fg.
    let s_far = calibrate_scenenet_sigma_fg(300.0, 2.0_f64.ln(), 10.0);
    assert!((s_far - 6.0_f64.hypot(66.0)).abs() < 1e-6, "got {s_far}");
    // Low confidence clamps at 18 / 0.14 = 128.571 p.
    let s_lo = calibrate_scenenet_sigma_fg(20.0, 2.0_f64.ln(), -10.0);
    assert!((s_lo - 18.0 / 0.14).abs() < 1e-6, "got {s_lo}");
    // Non-finite dirty_frac fails closed to cold_switch keyframe.
    assert_eq!(
        bill_u5_scene_frame(false, f64::NAN, 10.0, 40.0, 2.0, 8.0),
        (40.0, 8.0)
    );
}

#[test]
fn u5_and_on_s1_billing_never_refund_and_enforce_keyframes_and_vd_slip() {
    assert!((DB120_CAPACITY_MWH - 6_930.0).abs() < 1e-12);
    assert!((MJ_TO_MWH * 3_600.0 - 1.0).abs() < 1e-12);

    // U5: <= 0.25 warm, (0.25, 0.60) interpolated, >= 0.60 or keyframe cold_switch.
    assert_eq!(
        bill_u5_scene_frame(false, 0.10, 10.0, 40.0, 2.0, 8.0),
        (10.0, 2.0)
    );
    let (ms_mid, mj_mid) = bill_u5_scene_frame(false, 0.50, 10.0, 40.0, 2.0, 8.0);
    assert!((ms_mid - 20.0).abs() < 1e-9);
    assert!((mj_mid - 4.0).abs() < 1e-9);
    assert_eq!(
        bill_u5_scene_frame(false, 0.60, 10.0, 40.0, 2.0, 8.0),
        (40.0, 8.0)
    );
    assert_eq!(
        bill_u5_scene_frame(true, 0.0, 10.0, 40.0, 2.0, 8.0),
        (40.0, 8.0)
    );

    // On-S1: zero negative refund, .ceil() VD slip, step-0 WaitFrames missed VD.
    assert_eq!(
        bill_gr4w_on_s1_latency(0.0, 2.0, 8.0, false, Some(1.0)),
        (0.0, 0.0)
    );
    assert_eq!(
        bill_gr4w_on_s1_latency(-5.0, 2.0, 8.0, false, None),
        (0.0, 0.0)
    );
    let (d, s) = bill_gr4w_on_s1_latency(3.0, 6.0, 8.0, false, None);
    assert!((d - 3.0).abs() < 1e-9);
    assert!((s - 7.0).abs() < 1e-9); // ceil(9/8)*8 - 9 = 7
    let (df, sf) = bill_gr4w_on_s1_latency(3.0, 6.0, 8.0, true, None);
    assert!((df - 3.0).abs() < 1e-9 && sf == 0.0);
    let (dw, sw) = bill_gr4w_on_s1_latency(3.0, 0.0, 8.0, false, Some(1.0));
    assert!((dw + sw - 8.0).abs() < 1e-9);

    // Per-call F7 scales monotonically with active strip count.
    let f0 = f7_correlate_call_ms(0, 0, F7_NEON_FULL9_MS_800);
    let f3 = f7_correlate_call_ms(0b111, 0, F7_NEON_FULL9_MS_800);
    let f9 = f7_correlate_call_ms(0x1FF, 0, F7_NEON_FULL9_MS_800);
    assert!(f0 == 0.0 && f3 > 0.0 && f9 > f3);
}

#[test]
fn roi_xyxy_to_xywh_converts_corners_clamps_min_and_matches_mask_area() {
    // Representative interior & corner `[x0, y0, x1, y1]` boxes.
    let r = roi_xyxy_to_xywh([0.38, 0.26, 0.48, 0.38]);
    assert!((r[0] - 0.38).abs() < 1e-6 && (r[1] - 0.26).abs() < 1e-6);
    assert!((r[2] - 0.10).abs() < 1e-6 && (r[3] - 0.12).abs() < 1e-6);

    let corner = roi_xyxy_to_xywh([0.82, 0.885, 0.92, 0.983]);
    assert!((corner[2] - 0.10).abs() < 1e-6 && (corner[3] - 0.098).abs() < 1e-6);
    assert!(corner[0] + corner[2] <= 1.0 && corner[1] + corner[3] <= 1.0);

    // Degenerate / inverted box clamps width & height to 0.02.
    let deg = roi_xyxy_to_xywh([0.5, 0.5, 0.505, 0.4]);
    assert_eq!((deg[2], deg[3]), (0.02, 0.02));

    // Channel-3 ROI mask in `make_scenenet_input` matches true `[x0..x1, y0..y1]`
    // area (not inflated `[x0..x0+x1, y0..y0+y1]`).
    let rgb = vec![0.5_f32; GR4W_LV_H * GR4W_LV_W * 3];
    let mut x6 = vec![0.0_f32; GR4W_LV_H * GR4W_LV_W * GR4W_LV_C];
    let _ = make_scenenet_input(&rgb, r, 4.0, 100.0, &mut x6);
    let mask_px = (0..GR4W_LV_H * GR4W_LV_W)
        .filter(|&i| x6[i * GR4W_LV_C + 3] > 0.5)
        .count();
    let exp_w = (0.48_f32 * GR4W_LV_W as f32).round() as usize
        - (0.38_f32 * GR4W_LV_W as f32).round() as usize;
    let exp_h = (0.38_f32 * GR4W_LV_H as f32).round() as usize
        - (0.26_f32 * GR4W_LV_H as f32).round() as usize;
    assert_eq!(mask_px, exp_w * exp_h);
}
