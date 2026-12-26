//! Integration tests for live pixel-to-pulse `AFQW v1` feature extraction,
//! strict phase-poisoning invariance, sealed-holdout refusal, exact `.ceil()`
//! VD-slip billing, and camera-agnostic closed-loop `profile_eval` wiring
//! (zero committed `.afqw` binary weights).

use std::fmt::Write as _;
use std::path::PathBuf;

use gr_af_core::{
    profiles, AfFrameObs, AfObservation, CdafSample, MotorDir, PdafZoneSample, PhaseCorrProfile49,
    PhaseRawStrips, SensorReadoutMode, PHASE_CORR_TAPS,
};
use gr_af_vision::afqw::{
    compute_afqw_crc32, AfdsKind, AfqwArch, AfqwArchKind, AfqwFamily, AfqwLossKind, AfqwMoeInit,
    AFQW_ALIGN, AFQW_HEADER_BYTES, AFQW_MAGIC, AFQW_VERSION,
};
use gr_sim_eval::afqw_eval::{bill_ml_step, AfqwEvalError, AfqwHeadBundle, AfqwPaths};
use gr_sim_eval::afqw_features::{
    extract_defocus_physics, extract_scene_physics, extract_split_pupil_physics, CameraFeatureGeom,
    DefocusFrameCausal, SceneCausalInput, SplitPupilFrameCausal, ROI_LUMA_H, ROI_LUMA_W, YCC_LO_H,
    YCC_LO_W,
};
use gr_sim_eval::{
    benchmark_camera_profile_pareto, benchmark_camera_profile_pareto_with_afqw, run_gr4_pareto,
    ParetoBenchmark, ParetoConfig, ParetoError, ParetoSplit, ProfileAfqwOptions,
    ProfileEvalOptions,
};

fn pad8(buf: &mut Vec<u8>) {
    while !buf.len().is_multiple_of(AFQW_ALIGN) {
        buf.push(0);
    }
}

/// Builds a tiny, valid, canonical-schema `physics_res` INT8 `AFQW v1` blob in
/// memory with zeroed weights and controllable `head` `log_b` bias (Q16-ish:
/// `AFQW` bias is `i32` scaled by `1/65536` so `0` preserves `anchor_sig_um`).
fn build_canonical_zero_blob(family: AfqwFamily, kind: AfdsKind, head_logb_q: i32) -> Vec<u8> {
    let (sp, sp_ndim, feat_dim): ([usize; 3], usize, usize) = match kind {
        AfdsKind::SplitPupil => ([116, 20, 0], 2, 39),
        AfdsKind::Defocus2 => ([32, 48, 2], 3, 40),
        AfdsKind::Defocus3 => ([32, 48, 3], 3, 40),
        AfdsKind::SceneNet => ([48, 64, 4], 3, 40),
    };
    let arch = AfqwArch {
        family,
        in_dim: kind.canonical_in_dim(),
        hidden_dim: 4,
        expert_dim: 4,
        out_dim: 2,
        num_experts: 1,
        top_k: 1,
        defocus_scale_um: 210.0,
        arch_kind: AfqwArchKind::PhysicsRes,
        afds_kind: Some(kind),
        spatial_ndim: sp_ndim,
        spatial_shape: sp,
        cond_dim: 6,
        base_c: 2,
        loss_kind: AfqwLossKind::StudentT,
        student_t_df: 4.0,
        residual_anchor: true,
        moe_init: AfqwMoeInit::Cold,
        unit_gate_top1: false,
    };
    let (layers, n_layers) = arch.expected_layers().expect("layers");
    let mut payload = Vec::new();
    let mut t_json = String::from("[");
    let scale_f: f32 = 1.0 / 256.0;
    for (idx, l) in layers[..n_layers].iter().enumerate() {
        let w_off = payload.len();
        payload.resize(w_off + l.rows * l.cols, 0u8);
        let w_bytes = l.rows * l.cols;
        pad8(&mut payload);

        let s_off = payload.len();
        for _ in 0..l.rows {
            payload.extend_from_slice(&scale_f.to_le_bytes());
        }
        let s_bytes = l.rows * 4;
        pad8(&mut payload);

        let b_off = payload.len();
        for r in 0..l.rows {
            let bq = if l.name == "head" && r == 1 {
                head_logb_q
            } else {
                0
            };
            payload.extend_from_slice(&bq.to_le_bytes());
        }
        let b_bytes = l.rows * 4;
        pad8(&mut payload);

        if idx > 0 {
            t_json.push(',');
        }
        write!(
            t_json,
            r#"{{"name":"{}","rows":{},"cols":{},"bits":8,"w_offset":{},"w_bytes":{},"s_offset":{},"s_bytes":{},"b_offset":{},"b_bytes":{}}}"#,
            l.name, l.rows, l.cols, w_off, w_bytes, s_off, s_bytes, b_off, b_bytes
        )
        .expect("fmt");
    }
    t_json.push(']');

    let (ap, tp) = arch.param_counts().expect("params");
    let (am, tm) = arch.mac_counts().expect("macs");
    let sp_str: Vec<String> = arch.spatial_shape().iter().map(usize::to_string).collect();
    let zeros = vec!["0"; arch.in_dim].join(",");
    let ones = vec!["1"; arch.in_dim].join(",");
    let (has_phase, p_len, p_rows) = if kind == AfdsKind::SceneNet {
        (false, 0, 0)
    } else {
        (true, 116, 8)
    };
    let meta = format!(
        r#"{{"schema":"afqw/v1","camera_id":"ricoh_gr4","lens_id":"gr_18_3_f2_8","model_family":"{}","quant_mode":"int8","input_shape":{{"feature_dim":{},"phase_strip_len":{},"phase_strip_rows":{},"lv_width_px":128,"lv_height_px":96,"has_phase":{},"cfa_pattern":"bayer_2x2"}},"arch":{{"in_dim":{},"hidden_dim":4,"expert_dim":4,"out_dim":2,"num_experts":1,"top_k":1,"defocus_scale_um":210.0,"active_params":{},"total_params":{},"active_macs":{},"total_macs":{},"arch_kind":"physics_res","afds_kind":"{}","spatial_shape":[{}],"cond_dim":6,"base_c":2,"loss_kind":"student_t","student_t_df":4.0,"residual_anchor":true,"moe_init":"cold","unit_gate_top1":false}},"tensors":{},"feat_norm":{{"mean":[{}],"std":[{}]}}}}"#,
        family.as_str(),
        feat_dim,
        p_len,
        p_rows,
        has_phase,
        arch.in_dim,
        ap,
        tp,
        am,
        tm,
        kind.as_str(),
        sp_str.join(","),
        t_json,
        zeros,
        ones,
    );
    let mb = meta.as_bytes();
    let pay_off = (AFQW_HEADER_BYTES + mb.len()).div_ceil(AFQW_ALIGN) * AFQW_ALIGN;
    let total = pay_off + payload.len();
    let mut out = vec![0u8; total];
    out[0..4].copy_from_slice(&AFQW_MAGIC);
    out[4..6].copy_from_slice(&AFQW_VERSION.to_le_bytes());
    out[8..12].copy_from_slice(&(total as u32).to_le_bytes());
    out[16..20].copy_from_slice(&(mb.len() as u32).to_le_bytes());
    out[20..24].copy_from_slice(&(pay_off as u32).to_le_bytes());
    out[24..28].copy_from_slice(&(n_layers as u32).to_le_bytes());
    out[AFQW_HEADER_BYTES..AFQW_HEADER_BYTES + mb.len()].copy_from_slice(mb);
    out[pay_off..].copy_from_slice(&payload);
    let crc = compute_afqw_crc32(&out);
    out[12..16].copy_from_slice(&crc.to_le_bytes());
    out
}

fn make_frame_obs(cmd_pulse: i32, dir: MotorDir, t_ms: f64, fv_hi: f64) -> AfFrameObs {
    AfFrameObs {
        obs: AfObservation {
            timestamp_ms: t_ms,
            commanded_pulse: cmd_pulse,
            motor_dir: dir,
            roi_norm: [0.35, 0.62],
            pdaf_zones: Vec::new(),
            cdaf: CdafSample {
                fv_hi,
                fv_lo: fv_hi * 1.8 + 0.02,
                luma: 0.34,
                noise_floor_est: 0.004,
                detail: None,
            },
            ev: 6.0,
            iso: 400,
            exposure_us: 8_000,
            frame_dt_ms: 16.675,
            coadded_frames: 1,
            gyro_rad_s: [0.01, -0.02],
            aperture_f: 2.8,
            subject_hint: None,
        },
        sensor_mode: SensorReadoutMode::Sm9Lv60,
        svr: 0,
        pdaf_enabled: false,
        is_pre_s1_cached: false,
        frame_age_ms: 4.0,
        af_aperture_f: 2.8,
        shooting_aperture_f: 4.0,
        in_motion_blur_um: 0.0,
        lens_velocity_pps: 0.0,
        caf_gain_q13: [8192; 4],
        corr_curve: None,
        zaf_profile: None,
        zaf_raw: None,
        subject_prior: None,
    }
}

fn poison_phase(fo: &mut AfFrameObs, shift: i32) {
    fo.pdaf_enabled = true;
    fo.obs.pdaf_zones = (0..9u8)
        .map(|zi| PdafZoneSample {
            zone_id: zi,
            in_pdaf_region: true,
            phase_defocus_um: if zi == 0 {
                f64::NAN
            } else {
                777.0 + f64::from(shift) * 50.0
            },
            confidence: 0.99,
            contrast_l: 12.0,
            contrast_r: 11.5,
            sigma_um: 3.0,
            pkr: 4.2,
            hv_ratio: 0.95,
            clipped_fraction: 0.12,
            roi_weight: 1.0,
        })
        .collect();
    let mut taps = [0.0f32; PHASE_CORR_TAPS];
    for (i, t) in taps.iter_mut().enumerate() {
        *t = ((i as i32 - 24 - shift) as f32 * 0.25).cos();
    }
    fo.zaf_profile = Some(PhaseCorrProfile49 {
        lag_step_um: 24.8,
        taps,
        valid_mask: (1u64 << PHASE_CORR_TAPS) - 1,
        valid_ring_slots: 4,
        stacked_slots: 4,
        tap_noise_sigma: 0.05,
        lr_asymmetry: 0.25,
        sat_fraction: 0.08,
        secondary_peak_ratio: 0.4,
        pooled_contrast: 8.5,
        pooled_defocus_um: 321.0,
        pooled_sigma_um: 5.0,
        effective_age_ms: 9.0,
        tile_defocus_um: [123.0; 9],
        tile_contrast: [5.0; 9],
        tile_pkr: [0.9; 9],
    });
    let mut raw = PhaseRawStrips::EMPTY;
    raw.in_box_mask = 0x01FF;
    raw.strip_w = 116;
    raw.roi_w = 96;
    raw.half_lag_pad = 10;
    raw.max_lag = 20;
    raw.rpt_full = 3;
    raw.rpt_active = 3;
    raw.stack_n = 2;
    raw.stacked_slots = 2;
    raw.valid_ring_slots = 2;
    for r in 0..9 {
        for x in 0..116 {
            let idx = r * 116 + x;
            let lv = 18_000.0 + 6_000.0 * ((x as f64) * 0.31 + (r as f64)).sin();
            let rv = 18_000.0 + 6_000.0 * (((x as i32 - shift) as f64) * 0.31 + (r as f64)).sin();
            raw.left_sum[idx] = lv as u32;
            raw.right_sum[idx] = rv as u32;
        }
    }
    fo.zaf_raw = Some(Box::new(raw));
}

#[test]
fn h2_and_h3_extractors_are_bit_invariant_to_phase_poisoning_across_all_8_profiles() {
    let mut ycc = vec![0u8; 3 * YCC_LO_W * YCC_LO_H];
    for (i, b) in ycc.iter_mut().enumerate() {
        *b = ((i * 37 + 13) % 251) as u8;
    }
    let mut roi0 = [0u8; ROI_LUMA_W * ROI_LUMA_H];
    let mut roi1 = [0u8; ROI_LUMA_W * ROI_LUMA_H];
    let mut roi2 = [0u8; ROI_LUMA_W * ROI_LUMA_H];
    for i in 0..roi0.len() {
        roi0[i] = ((i * 17 + 5) % 240) as u8;
        roi1[i] = ((i * 29 + 11) % 240) as u8;
        roi2[i] = ((i * 43 + 19) % 240) as u8;
    }

    for profile in profiles::ALL {
        let geom = CameraFeatureGeom::from_profile(profile);
        let f0 = make_frame_obs(10, MotorDir::Far, 0.0, 0.12);
        let f1 = make_frame_obs(30, MotorDir::Near, 20.0, 0.28);
        let f2 = make_frame_obs(50, MotorDir::Near, 40.0, 0.19);
        let (mut p0, mut p1, mut p2) = (f0.clone(), f1.clone(), f2.clone());
        poison_phase(&mut p0, 6);
        poison_phase(&mut p1, -7);
        poison_phase(&mut p2, 11);

        // H3_scene: exact 0.0 bit-diff.
        let s_clean = extract_scene_physics(
            &SceneCausalInput::from_frame_obs(&f0, &ycc, &geom),
            &geom,
            210.0,
        )
        .expect("scene clean");
        let s_pois = extract_scene_physics(
            &SceneCausalInput::from_frame_obs(&p0, &ycc, &geom),
            &geom,
            210.0,
        )
        .expect("scene poisoned");
        assert_eq!(s_clean.x.len(), AfdsKind::SceneNet.canonical_in_dim());
        assert_eq!(s_clean.img.len(), 48 * 64 * 4);
        assert!(s_clean.x.iter().all(|v| v.is_finite()));
        assert_eq!(s_clean, s_pois, "H3 phase bleed on {}", profile.id.as_str());

        // H2_defocus (2-frame and 3-frame): exact 0.0 bit-diff.
        let dc = [
            DefocusFrameCausal::from_frame_obs(&f0, roi0, &geom),
            DefocusFrameCausal::from_frame_obs(&f1, roi1, &geom),
            DefocusFrameCausal::from_frame_obs(&f2, roi2, &geom),
        ];
        let dp = [
            DefocusFrameCausal::from_frame_obs(&p0, roi0, &geom),
            DefocusFrameCausal::from_frame_obs(&p1, roi1, &geom),
            DefocusFrameCausal::from_frame_obs(&p2, roi2, &geom),
        ];
        let d2_c = extract_defocus_physics(&dc[..2], &geom, 210.0).expect("d2 clean");
        let d2_p = extract_defocus_physics(&dp[..2], &geom, 210.0).expect("d2 poisoned");
        assert_eq!(d2_c.x.len(), AfdsKind::Defocus2.canonical_in_dim());
        assert_eq!(d2_c.img.len(), 32 * 48 * 2);
        assert!(d2_c.x.iter().all(|v| v.is_finite()));
        assert_eq!(d2_c, d2_p, "H2(2) phase bleed on {}", profile.id.as_str());

        let d3_c = extract_defocus_physics(&dc, &geom, 210.0).expect("d3 clean");
        let d3_p = extract_defocus_physics(&dp, &geom, 210.0).expect("d3 poisoned");
        assert_eq!(d3_c.x.len(), AfdsKind::Defocus3.canonical_in_dim());
        assert_eq!(d3_c.img.len(), 32 * 48 * 3);
        assert!(d3_c.x.iter().all(|v| v.is_finite()));
        assert_eq!(d3_c, d3_p, "H2(3) phase bleed on {}", profile.id.as_str());

        // H1_split_pupil: responds to phase shift and stays finite even with NaN zone.
        let sp_a = SplitPupilFrameCausal::from_frame_obs(&p0, &geom);
        let sp_b = SplitPupilFrameCausal::from_frame_obs(&p1, &geom);
        let prev = sp_b.make_prev(&sp_a);
        let h1_a = extract_split_pupil_physics(&sp_a, None, None, &geom, 210.0).expect("h1 a");
        let h1_b =
            extract_split_pupil_physics(&sp_b, Some(&prev), None, &geom, 210.0).expect("h1 b");
        assert_eq!(h1_a.x.len(), AfdsKind::SplitPupil.canonical_in_dim());
        assert_eq!(h1_a.img.len(), 116 * 20);
        assert!(h1_a.x.iter().all(|v| v.is_finite()));
        assert!(h1_b.x.iter().all(|v| v.is_finite()));
        assert_ne!(h1_a.x, h1_b.x);
    }
}

#[test]
fn holdout_and_invalid_bundles_fail_closed_before_any_disk_read() {
    let cfg = ParetoConfig {
        split: ParetoSplit::Holdout,
        benchmark: ParetoBenchmark::Rgbd2d,
        data_dir: PathBuf::from("/nonexistent/must/not/be/read"),
        afqw: AfqwPaths {
            scene: Some(PathBuf::from("/nonexistent/scene.afqw")),
            ..AfqwPaths::default()
        },
        ..ParetoConfig::default()
    };
    assert!(matches!(
        run_gr4_pareto(&cfg),
        Err(ParetoError::Afqw(AfqwEvalError::HoldoutForbidden))
    ));

    let reg_cfg = ParetoConfig {
        split: ParetoSplit::Val,
        benchmark: ParetoBenchmark::Regimes,
        afqw: AfqwPaths {
            scene: Some(PathBuf::from("/nonexistent/scene.afqw")),
            ..AfqwPaths::default()
        },
        ..ParetoConfig::default()
    };
    assert!(matches!(
        run_gr4_pareto(&reg_cfg),
        Err(ParetoError::InvalidConfig(_))
    ));

    assert!(matches!(
        AfqwHeadBundle::from_bytes(None, None, None),
        Err(AfqwEvalError::EmptyBundle)
    ));
    assert!(matches!(
        AfqwHeadBundle::from_bytes(Some(("bad", b"NOT_AFQW".to_vec())), None, None),
        Err(AfqwEvalError::InvalidModel { .. })
    ));

    // Role swap: phase-bearing split_pupil rejected in H3_scene slot.
    let sp_blob = build_canonical_zero_blob(AfqwFamily::SplitPupil, AfdsKind::SplitPupil, 0);
    assert!(matches!(
        AfqwHeadBundle::from_bytes(Some(("swap", sp_blob.clone())), None, None),
        Err(AfqwEvalError::InvalidModel { .. })
    ));

    let bundle = AfqwHeadBundle::from_bytes(None, None, Some(("sp", sp_blob))).expect("valid sp");
    let err = benchmark_camera_profile_pareto_with_afqw(
        &profiles::REF_COMPACT_CDAF,
        1,
        10_000,
        &ProfileEvalOptions::default(),
        &ProfileAfqwOptions {
            bundle: &bundle,
            data_dir: Some(std::path::Path::new("/nonexistent/holdout")),
            split: ParetoSplit::Holdout,
            threads: 1,
        },
    );
    assert!(matches!(err, Err(AfqwEvalError::HoldoutForbidden)));
    let err_ext = gr_sim_eval::benchmark_camera_profile_pareto_with_afqw_ext(
        &profiles::REF_COMPACT_CDAF,
        1,
        10_000,
        &ProfileEvalOptions::default(),
        &ProfileAfqwOptions {
            bundle: &bundle,
            data_dir: Some(std::path::Path::new("/nonexistent/holdout")),
            split: ParetoSplit::Holdout,
            threads: 1,
        },
        &[gr_af_core::PreS1ParkMode::ExpectedTravel],
        true,
    );
    assert!(matches!(err_ext, Err(AfqwEvalError::HoldoutForbidden)));
}

#[test]
fn bill_ml_step_applies_full_latency_ceil_vd_slip_and_energy() {
    // Fits within 1 VD (1.0 + 1.5 = 2.5 <= 8.33): zero slip.
    let (ex, slip, mwh) = bill_ml_step(1.5, 1.0, 8.33, false, 380.0);
    assert!((ex - 1.5).abs() < 1e-12);
    assert_eq!(slip, 0.0);
    assert!((mwh - 380.0 * 1.5 / 3.6e6).abs() < 1e-15);

    // Crosses 1 VD (1.0 + 5.0 = 6.0 > 5.0): ceil(6/5)*5 - 6 = 4.0 ms slip.
    let (ex, slip, _) = bill_ml_step(5.0, 1.0, 5.0, false, 380.0);
    assert!((ex - 5.0).abs() < 1e-12);
    assert!((slip - 4.0).abs() < 1e-12);

    // Terminal Finish command pays compute latency without waiting for next VD.
    let (ex, slip, _) = bill_ml_step(5.0, 1.0, 5.0, true, 380.0);
    assert!((ex - 5.0).abs() < 1e-12);
    assert_eq!(slip, 0.0);
}

#[test]
fn live_profile_eval_preserves_zero_ml_json_and_disables_h1_on_cdaf_only() {
    let sc_blob = build_canonical_zero_blob(AfqwFamily::Scene, AfdsKind::SceneNet, -40_000);
    let d2_blob = build_canonical_zero_blob(AfqwFamily::Defocus, AfdsKind::Defocus2, 0);
    let sp_blob = build_canonical_zero_blob(AfqwFamily::SplitPupil, AfdsKind::SplitPupil, 0);
    let bundle = AfqwHeadBundle::from_bytes(
        Some(("sc", sc_blob)),
        Some(("d2", d2_blob)),
        Some(("sp", sp_blob)),
    )
    .expect("bundle");

    let opts = ProfileEvalOptions {
        domain_randomization: true,
        ..ProfileEvalOptions::default()
    };
    let base = benchmark_camera_profile_pareto(&profiles::REF_COMPACT_CDAF, 1, 10_000, &opts);
    let mut live_rep = benchmark_camera_profile_pareto_with_afqw(
        &profiles::REF_COMPACT_CDAF,
        1,
        10_000,
        &opts,
        &ProfileAfqwOptions {
            bundle: &bundle,
            data_dir: None,
            split: ParetoSplit::Val,
            threads: 2,
        },
    )
    .expect("live cdaf");

    let live = live_rep.afqw_live.take().expect("afqw_live attached");
    assert_eq!(
        serde_json::to_string(&base).expect("json"),
        serde_json::to_string(&live_rep).expect("json"),
        "zero-ML ProfileParetoReport JSON must remain byte-identical"
    );
    assert!(live.h1_disabled_no_pdaf);
    assert!(!live.holdout_accessed);
    assert_eq!(live.scenarios_9.total_safety_violations, 0);
    assert_eq!(live.scenarios_9.total_slew_undercuts, 0);
    assert_eq!(live.scenarios_9.total_kinematic_undercuts, 0);

    let h1 = live
        .scenarios_9
        .variants
        .iter()
        .find(|v| v.variant_id == "h1_split_pupil_s1")
        .expect("h1 row");
    assert_eq!(h1.telemetry.h1_calls, 0);
    assert_eq!(h1.delta_hv50_vs_bayes, 0.0);
    assert_eq!(h1.delta_hv95_vs_bayes, 0.0);
    assert!(h1.delta_hv3d_vs_bayes.abs() <= 1e-15);

    let h3_pre = live
        .scenarios_9
        .variants
        .iter()
        .find(|v| v.variant_id == "h3_scene_pre_s1_balanced")
        .expect("h3 pre row");
    assert!(h3_pre.telemetry.h3_pre_calls > 0);
    assert!(h3_pre.telemetry.sig_checks > 0);
    assert!(h3_pre
        .points
        .iter()
        .all(|p| p.max_pre_s1_duty_pct <= 2.5 + 1e-6));

    // Also verify H1 actually fires on PDAF camera (ricoh_gr4) with 0 violations.
    let gr4_rep = benchmark_camera_profile_pareto_with_afqw(
        &profiles::RICOH_GR4,
        1,
        10_000,
        &opts,
        &ProfileAfqwOptions {
            bundle: &bundle,
            data_dir: None,
            split: ParetoSplit::Val,
            threads: 2,
        },
    )
    .expect("live gr4");
    let gr4_live = gr4_rep.afqw_live.expect("afqw_live");
    assert!(!gr4_live.h1_disabled_no_pdaf);
    assert_eq!(gr4_live.scenarios_9.total_safety_violations, 0);
    assert_eq!(gr4_live.scenarios_9.total_slew_undercuts, 0);
    assert_eq!(gr4_live.scenarios_9.total_kinematic_undercuts, 0);
    let gr4_h1 = gr4_live
        .scenarios_9
        .variants
        .iter()
        .find(|v| v.variant_id == "h1_split_pupil_s1")
        .expect("gr4 h1");
    assert!(gr4_h1.telemetry.h1_calls > 0);
}

#[test]
fn camera_feature_geom_matches_multirate_gr4_plant_and_afds_pitch() {
    use gr_sim_camera::gr4_plant::{Gr4MultiRatePlant, Gr4PlantInit, Gr4PlantTolerance};

    let ycc = vec![128u8; 3 * YCC_LO_W * YCC_LO_H];
    let geom = CameraFeatureGeom::from_profile(&profiles::RICOH_GR4);
    assert_eq!(
        geom.um_per_step,
        profiles::RICOH_GR4.lens.image_plane_um_per_step,
        "multi-rate/AFDSHD01 geometry must use image_plane_um_per_step (7.32 um/step), not single-rate nominal_um_per_step"
    );
    assert_eq!(
        geom.infinity_pos_steps,
        profiles::RICOH_GR4.actuator().infinity_pos_steps
    );
    let ext_2m = profiles::RICOH_GR4.lens.extension_um(2.0);
    for opt_p in [-130, -80, 0, 120, 300] {
        for dir in [MotorDir::Near, MotorDir::Far] {
            let plant = Gr4MultiRatePlant::new_engaged(Gr4PlantInit {
                start_optical_pulse: opt_p,
                start_dir: dir,
                ev: 8.0,
                af_aperture_f: 2.8,
                shooting_aperture_f: 2.8,
                s1_phase_u_ms: 4.0,
                tol: Gr4PlantTolerance::default(),
                l1_unlocked: true,
            });
            let fo = make_frame_obs(plant.motor_pulse(), plant.dir(), 0.0, 0.2);
            let feat = extract_scene_physics(
                &SceneCausalInput::from_frame_obs(&fo, &ycc, &geom),
                &geom,
                210.0,
            )
            .expect("scene physics");
            let true_ext = plant.optical_extension_um();
            assert!(
                (f64::from(feat.nom_opt_um) - true_ext).abs() < 1e-2,
                "opt_p={opt_p} dir={dir:?}: nom_opt_um={} != true_ext={true_ext}",
                feat.nom_opt_um
            );
            assert!(
                (f64::from(feat.anchor_mu_um) - (ext_2m - true_ext)).abs() < 1e-2,
                "opt_p={opt_p} dir={dir:?}: anchor_mu_um={} != {}",
                feat.anchor_mu_um,
                ext_2m - true_ext
            );
        }
    }

    // Single-rate `LeadscrewPlant` convention across all 8 camera profiles.
    for profile in profiles::ALL {
        let pcfg = gr_sim_camera::PlantConfig::from_profile(profile);
        let sgeom = CameraFeatureGeom::for_single_rate_plant(profile);
        assert_eq!(sgeom.um_per_step, pcfg.um_per_pulse, "{}", profile.id);
        assert_eq!(sgeom.infinity_pos_steps, 0, "{}", profile.id);
        let ext_2m_p = profile.lens.extension_um(2.0);
        // `LeadscrewPlant` rounds `backlash_steps` to integer pulses (e.g. 0.5 -> 1 on VCM).
        let lash_round_um =
            (profile.actuator().backlash_steps - f64::from(pcfg.true_backlash_pulses)).abs()
                * pcfg.um_per_pulse;
        for opt_p in [60, 200] {
            for dir in [MotorDir::Near, MotorDir::Far] {
                let plant = gr_sim_camera::LeadscrewPlant::new(pcfg, opt_p, dir);
                let fo = make_frame_obs(plant.motor_pulse(), plant.dir(), 0.0, 0.2);
                let feat = extract_scene_physics(
                    &SceneCausalInput::from_frame_obs(&fo, &ycc, &sgeom),
                    &sgeom,
                    210.0,
                )
                .expect("single-rate scene physics");
                let tol = if dir == MotorDir::Far {
                    lash_round_um + 1e-2
                } else {
                    1e-2
                };
                assert!(
                    (f64::from(feat.nom_opt_um) - plant.optical_um()).abs() <= tol,
                    "{} opt_p={opt_p} dir={dir:?}: nom={} != opt={}",
                    profile.id,
                    feat.nom_opt_um,
                    plant.optical_um()
                );
                assert!(
                    (f64::from(feat.anchor_mu_um) - (ext_2m_p - plant.optical_um())).abs() <= tol,
                    "{} opt_p={opt_p} dir={dir:?}: anchor={} != {}",
                    profile.id,
                    feat.anchor_mu_um,
                    ext_2m_p - plant.optical_um()
                );
            }
        }
    }
}
