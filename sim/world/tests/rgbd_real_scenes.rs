use gr_fw::CameraModel;
use gr_sim_camera::{
    compute_cdaf_2d, correlate_1d_rows, roi_tile_centers_norm, sample_observation_2d,
    split_pupil_k_pd_um_per_px, CorrelationMode, LeadscrewPlant, MotorDir, PatchGeometry,
    PdafZoneInput, PlantConfig, ReadNoiseMode, ReadoutParams, ReadoutScratch,
    SensorNoiseCalibration, SimRng,
};
use gr_sim_world::{
    apply_specular_boost, linear_to_srgb_u8, load_ci_fixture_patch, load_rgbd_scene_patch,
    rgbd_cache_present, srgb_u8_to_linear, DataManifest, DatasetSplit, PdafZoneTag,
};
use std::path::PathBuf;

fn data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data")
}

#[test]
fn srgb_round_trip_and_specular_boost_are_exact() {
    for v in 0..=255u8 {
        let lin = srgb_u8_to_linear(v);
        assert_eq!(linear_to_srgb_u8(lin), v);
    }
    let (_, y_lo) = apply_specular_boost([0.5, 0.5, 0.5], 0.88, 10.0);
    assert!((y_lo - 0.5).abs() < 1e-6);
    let (_, y_thr) = apply_specular_boost([0.88, 0.88, 0.88], 0.88, 10.0);
    assert!((y_thr - 0.88).abs() < 1e-6);
    let (_, y_hi) = apply_specular_boost([1.0, 1.0, 1.0], 0.88, 10.0);
    assert!((y_hi - 10.0).abs() < 1e-5);
}

#[test]
fn all_150_manifest_rois_strictly_match_zaf_pdaf_boxes_and_fixture_loads_offline() {
    let dir = data_dir();
    let manifest = DataManifest::load(dir.join("manifest.json")).expect("load manifest");
    assert_eq!(manifest.rgbd_scenes.len(), 150);
    assert_eq!(manifest.required_rgbd_regime_tags.len(), 15);

    let gr3 = CameraModel::Kb588.spec();
    let gr3x = CameraModel::Kb609.spec();
    let gr4 = CameraModel::Kb636.spec();
    let (mut n_c, mut n_m, mut n_o) = (0, 0, 0);
    for s in &manifest.rgbd_scenes {
        let centers = roi_tile_centers_norm(s.target_roi.bbox_xyxy_norm);
        let (w3, w4) = match s.target_roi.pdaf_zone {
            PdafZoneTag::PdafCenterImx293 => {
                n_c += 1;
                (true, true)
            }
            PdafZoneTag::PdafMidImx571Only => {
                n_m += 1;
                (false, true)
            }
            PdafZoneTag::PdafOuterCdafOnly => {
                n_o += 1;
                (false, false)
            }
        };
        for [nx, ny] in centers {
            assert_eq!(gr3.pdaf.contains_normalized(nx, ny), w3, "GR3 {}", s.id);
            assert_eq!(gr3x.pdaf.contains_normalized(nx, ny), w3, "GR3x {}", s.id);
            assert_eq!(gr4.pdaf.contains_normalized(nx, ny), w4, "GR4 {}", s.id);
        }
    }
    assert_eq!((n_c, n_m, n_o), (63, 47, 40));

    // Offline CI fixture loads and renders without data/cache/.
    let geom = PatchGeometry {
        roi_w: 48,
        roi_h: 48,
        max_psf_radius_px: 16,
        ..PatchGeometry::default()
    };
    let fx = load_ci_fixture_patch(&manifest, geom).expect("generate and load smoke_64x64");
    assert!(fx.subject_depth_m > 0.2 && fx.subject_depth_m.is_finite());
    let patch = fx.build_layered_patch(gr3.optics);
    let z0 = gr3.optics.extension_um(fx.subject_depth_m);
    let frame = patch.render_frame(z0, 2.8, true);
    assert!(frame.full.iter().all(|v| v.is_finite() && *v >= 0.0));
    assert!(frame.pdaf_left.is_some() && frame.pdaf_right.is_some());
}

/// Verifies all 5 emergent physical failure modes on real cached RGB-D scenes, reading
/// strictly from `DatasetSplit::Train` so `locked_holdout` remains untouched.
#[test]
fn real_train_rgbd_scenes_exhibit_emergent_failure_modes() {
    let dir = data_dir();
    let manifest = DataManifest::load(dir.join("manifest.json")).expect("load manifest");
    if !rgbd_cache_present(&dir, &manifest) {
        eprintln!("SKIP: data/cache/rgbd not present (offline CI)");
        return;
    }
    let cal = SensorNoiseCalibration::load(dir.join(&manifest.sensor_noise_calibration.path))
        .expect("load calibration");
    let spec = CameraModel::Kb588.spec();
    let geom = PatchGeometry::default();
    let exp = cal.exposure_for(&spec, 12.0, 2.8, ReadNoiseMode::OpticalBlack);
    let plant = LeadscrewPlant::new(PlantConfig::from_spec(&spec), 10, MotorDir::Near);
    let mut scratch = ReadoutScratch::default();
    let mut rng = SimRng::from_seed(2026);
    let k_pd = split_pupil_k_pd_um_per_px(&spec.optics, 2.8);

    let entries: Vec<_> = manifest.rgbd_in_split(DatasetSplit::Train).collect();
    let bounds = manifest.depth_validity_bounds_m;
    let chunk_sz = entries.len().div_ceil(4);
    let mut train = Vec::with_capacity(entries.len());
    std::thread::scope(|scope| {
        let handles: Vec<_> = entries
            .chunks(chunk_sz)
            .map(|ch| {
                let dir = &dir;
                scope.spawn(move || {
                    ch.iter()
                        .map(|e| {
                            load_rgbd_scene_patch(dir, e, bounds, geom, false)
                                .expect("load train RGB-D patch")
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for h in handles {
            train.extend(h.join().expect("loader thread"));
        }
    });
    assert_eq!(train.len(), 45);

    // (1) Real horizontal_dominant scene has fv_hi_v >> fv_hi_h & low hv_ratio; real vertical-rich
    // scene yields monotonic signed PDAF defocus across focus.
    let mut horiz_hits = 0usize;
    let mut vert_mono_hits = 0usize;
    for p in &train {
        let lp = p.build_layered_patch(spec.optics);
        let z0 = spec.optics.extension_um(p.subject_depth_m);
        if p.has_regime("horizontal_dominant") && !p.is_occluded_composite {
            let fr = lp.render_frame(z0, 2.8, true);
            let (cdaf, hv) = compute_cdaf_2d(&fr.full, &geom, &exp, 1);
            let det = cdaf.detail.unwrap();
            let mean_hv = hv.iter().sum::<f64>() / 9.0;
            if det.fv_hi_v > det.fv_hi_h * 2.0 && mean_hv < 0.35 {
                horiz_hits += 1;
            }
        }
        if p.pdaf_zone == PdafZoneTag::PdafCenterImx293 && !p.is_occluded_composite {
            let mut vals = Vec::new();
            let mut ok = true;
            for dz in [-80.0, 0.0, 80.0] {
                let fr = lp.render_frame(z0 - dz, 2.8, true);
                let obs = sample_observation_2d(
                    &fr,
                    &plant,
                    &ReadoutParams {
                        spec: &spec,
                        geom: &geom,
                        exposure: &exp,
                        roi_bbox_norm: p.roi_bbox_norm,
                        timestamp_ms: 16.7,
                        coadded_frames: 1,
                        corr_mode: CorrelationMode::Zncc,
                        gyro_rad_s: [0.0, 0.0],
                    },
                    &mut scratch,
                    &mut rng,
                );
                let good: Vec<_> = obs
                    .pdaf_zones
                    .iter()
                    .filter(|z| z.confidence > 0.5 && z.pkr > 0.25)
                    .collect();
                if good.len() < 3 {
                    ok = false;
                    break;
                }
                let mean_d =
                    good.iter().map(|z| z.phase_defocus_um).sum::<f64>() / good.len() as f64;
                vals.push(mean_d);
            }
            if ok && vals[0] < -30.0 && vals[1].abs() < 25.0 && vals[2] > 30.0 {
                vert_mono_hits += 1;
            }
        }
    }
    assert!(
        horiz_hits >= 1,
        "expected >=1 real horizontal_dominant train scene, got {horiz_hits}"
    );
    assert!(
        vert_mono_hits >= 2,
        "expected >=2 real monotonic PDAF train scenes, got {vert_mono_hits}"
    );

    // (2) Real periodic_aliasing train scene exhibits multi-minima ZSAD/ZNCC aliasing.
    let mut alias_hits = 0usize;
    let pw = geom.pdaf_w();
    let half = geom.pdaf_half_lag();
    for p in train.iter().filter(|p| p.has_regime("periodic_aliasing")) {
        let lp = p.build_layered_patch(spec.optics);
        let z0 = spec.optics.extension_um(p.subject_depth_m);
        let fr = lp.render_frame(z0 - 30.0, 2.8, true);
        let pl = fr.pdaf_left.as_ref().unwrap();
        let pr = fr.pdaf_right.as_ref().unwrap();
        let mut scene_aliased = false;
        for ty in 0..3 {
            let r0 = ty * 3;
            let lr = [
                &pl[r0 * pw..(r0 + 1) * pw],
                &pl[(r0 + 1) * pw..(r0 + 2) * pw],
                &pl[(r0 + 2) * pw..(r0 + 3) * pw],
            ];
            let rr = [
                &pr[r0 * pw..(r0 + 1) * pw],
                &pr[(r0 + 1) * pw..(r0 + 2) * pw],
                &pr[(r0 + 2) * pw..(r0 + 3) * pw],
            ];
            for tx in 0..3 {
                let res = correlate_1d_rows(&PdafZoneInput {
                    left_rows: &lr,
                    right_rows: &rr,
                    x_start: half + tx * 32,
                    x_end: half + (tx + 1) * 32,
                    max_lag: geom.pdaf_max_lag,
                    pixel_var_est: 1e-4,
                    k_pd_um_per_px: k_pd,
                    mode: CorrelationMode::Zncc,
                });
                if res.sad_local_minima >= 2 && res.zncc_local_maxima >= 2 && res.pkr < 0.25 {
                    scene_aliased = true;
                }
            }
        }
        if scene_aliased {
            alias_hits += 1;
        }
    }
    assert!(
        alias_hits >= 2,
        "expected >=2 real periodic_aliasing train scenes, got {alias_hits}"
    );

    // (3) Real hdr_specular / dark_point_specular train scene boosts above 1.0 and widens
    // its bright halo/bokeh area at defocus.
    let mut spec_bloom_hits = 0usize;
    for p in train
        .iter()
        .filter(|p| p.has_regime("dark_point_specular") || p.has_regime("hdr_specular"))
    {
        if p.roi_peak_linear_luma <= 1.5 {
            continue;
        }
        let lp = p.build_layered_patch(spec.optics);
        let z0 = spec.optics.extension_um(p.subject_depth_m);
        let sharp = lp.render_roi_full(z0, 2.8);
        let blur = lp.render_roi_full(z0 + 180.0, 2.8);
        let n_sharp = sharp.iter().filter(|&&v| v >= 0.85).count();
        let n_blur = blur.iter().filter(|&&v| v >= 0.85).count();
        if n_blur > n_sharp {
            spec_bloom_hits += 1;
        }
    }
    assert!(
        spec_bloom_hits >= 1,
        "expected >=1 real specular bloom train scene, got {spec_bloom_hits}"
    );

    // (4) Real fg_busy_bg train scene exhibits two distinct CDAF peaks where naive whole-ROI
    // peak-FV grabs the far background.
    let mut dual_peak_bg_grab = 0usize;
    let gr3x = CameraModel::Kb609.spec(); // 26.1 mm gives crisp separation on 1..5 m gaps
    let exp_x = cal.exposure_for(&gr3x, 12.0, 2.8, ReadNoiseMode::OpticalBlack);
    for p in train.iter().filter(|p| p.has_regime("fg_busy_bg")) {
        let Some(bd) = p.bg_depth_m else { continue };
        let z_fg = gr3x.optics.extension_um(p.subject_depth_m);
        let z_bg = gr3x.optics.extension_um(bd);
        if z_fg - z_bg < 140.0 {
            continue;
        }
        let lp = p.build_layered_patch(gr3x.optics);
        // Fast 3-point pre-filter before running the full 28-step sweep (keeps debug tests snappy).
        let fv_at = |z: f64| -> f64 {
            let fr = lp.render_frame(z, 2.8, false);
            compute_cdaf_2d(&fr.full, &geom, &exp_x, 1).0.fv_hi
        };
        let f_bg = fv_at(z_bg);
        let f_fg = fv_at(z_fg);
        let f_mid = fv_at(0.5 * (z_bg + z_fg));
        if !(f_bg > f_fg && f_fg > f_mid * 1.05) {
            continue;
        }
        let z_lo = (z_bg - 60.0).max(0.0);
        let z_hi = z_fg + 60.0;
        let n_steps = 28usize;
        let step_tol = (1.5 * (z_hi - z_lo) / (n_steps as f64)).max(45.0);
        let mut curve = Vec::with_capacity(n_steps + 1);
        for i in 0..=n_steps {
            let z = z_lo + (z_hi - z_lo) * (i as f64) / (n_steps as f64);
            curve.push((z, fv_at(z)));
        }
        let mut peaks = Vec::new();
        for i in 1..curve.len() - 1 {
            if curve[i].1 > curve[i - 1].1 && curve[i].1 > curve[i + 1].1 {
                peaks.push(curve[i]);
            }
        }
        let has_bg = peaks.iter().any(|&(z, _)| (z - z_bg).abs() <= step_tol);
        let has_fg = peaks.iter().any(|&(z, _)| (z - z_fg).abs() <= step_tol);
        if has_bg && has_fg {
            let (gz, _) = *peaks.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
            if (gz - z_bg).abs() < (gz - z_fg).abs() {
                dual_peak_bg_grab += 1;
            }
        }
    }
    assert!(
        dual_peak_bg_grab >= 1,
        "expected >=1 real fg_busy_bg dual-peak background-grab train scene, got {dual_peak_bg_grab}"
    );

    // (5) Real mid-field train scene: PDAF active on GR IV, CDAF-only on GR III & GR IIIx.
    let mid = train
        .iter()
        .find(|p| p.pdaf_zone == PdafZoneTag::PdafMidImx571Only)
        .expect("mid-field train scene");
    for (model, want) in [
        (CameraModel::Kb588, false),
        (CameraModel::Kb609, false),
        (CameraModel::Kb636, true),
    ] {
        let ms = model.spec();
        let lp = mid.build_layered_patch(ms.optics);
        let fr = lp.render_frame(
            ms.optics.extension_um(mid.subject_depth_m) - 40.0,
            2.8,
            true,
        );
        let me = cal.exposure_for(&ms, 6.0, 2.8, ReadNoiseMode::OpticalBlack);
        let mp = LeadscrewPlant::new(PlantConfig::from_spec(&ms), 10, MotorDir::Near);
        let obs = sample_observation_2d(
            &fr,
            &mp,
            &ReadoutParams {
                spec: &ms,
                geom: &geom,
                exposure: &me,
                roi_bbox_norm: mid.roi_bbox_norm,
                timestamp_ms: 16.7,
                coadded_frames: 1,
                corr_mode: CorrelationMode::Zncc,
                gyro_rad_s: [0.0, 0.0],
            },
            &mut scratch,
            &mut rng,
        );
        assert!(obs.pdaf_zones.iter().all(|z| z.in_pdaf_region == want));
    }

    println!(
        "VERIFIED_REAL_RGBD: train=45 horiz={horiz_hits} vert_mono={vert_mono_hits} alias={alias_hits} spec_bloom={spec_bloom_hits} fg_bg_dual_peak_grab={dual_peak_bg_grab} mid_scene={}",
        mid.id
    );
}
