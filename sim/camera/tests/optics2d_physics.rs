use gr_fw::CameraModel;
use gr_sim_camera::{
    compute_cdaf_2d, correlate_1d_rows, sample_observation_2d, split_pupil_k_pd_um_per_px,
    CachedPatchRenderer, CorrelationMode, ForwardOpticsEvaluator, LayeredScenePatch,
    LeadscrewPlant, MotorDir, OccludedPatchInput, PatchGeometry, PdafZoneInput, PlantConfig,
    ReadNoiseMode, ReadoutParams, ReadoutScratch, RenderedPatchEvaluator, SensorNoiseCalibration,
    SimRng, ADC_CLIP_THRESHOLD,
};
use std::f64::consts::PI;
use std::path::PathBuf;

fn load_cal() -> SensorNoiseCalibration {
    let p =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/sensor_noise_calibration.json");
    SensorNoiseCalibration::load(p).expect("load committed sensor_noise_calibration.json")
}

fn flat_depth(geom: &PatchGeometry, d_m: f32) -> Vec<f32> {
    vec![d_m; geom.canvas_w() * geom.canvas_h()]
}

#[test]
fn split_pupil_psf_centroids_match_exact_semicircle_and_conserve_energy() {
    let spec = CameraModel::Kb588.spec();
    let geom = PatchGeometry {
        base_sigma_px: 0.0,
        ..PatchGeometry::default()
    };
    let cw = geom.canvas_w();
    let ch = geom.canvas_h();
    let mut luma = vec![0.0f32; cw * ch];
    let ix = geom.pad_x() + geom.roi_w / 2;
    let iy = geom.pad_y() + geom.roi_h / 2;
    luma[iy * cw + ix] = 100.0;

    let d_m = 2.0;
    let z0 = spec.optics.extension_um(d_m);
    let patch =
        LayeredScenePatch::from_rgbd(&luma, &flat_depth(&geom, d_m as f32), geom, spec.optics);
    let ap = 2.8;
    let np = ap * spec.optics.pixel_pitch_um;

    // Covers both SmallHalfDisc (r <= 4.0) and ScanlineDisc (r > 4.0) on both sides of focus.
    for &r_px in &[0.5, 2.0, 3.8, 4.2, 10.0, 16.0] {
        for &sign in &[-1.0, 1.0] {
            let dz_um = sign * 2.0 * r_px * np;
            let out = patch.render_full_and_pupils(z0 - dz_um, ap);
            let centroid = |img: &[f32]| -> (f64, f64) {
                let (mut s, mut sx) = (0.0, 0.0);
                for y in 0..out.height {
                    for x in 0..out.width {
                        let v = f64::from(img[y * out.width + x]);
                        s += v;
                        sx += v * (x as f64);
                    }
                }
                (s, sx / s)
            };
            let (sf, cf) = centroid(&out.full);
            let (sl, cl) = centroid(&out.left);
            let (sr, cr) = centroid(&out.right);
            assert!((sf - 100.0).abs() < 0.25, "r={r_px} full energy={sf}");
            assert!((sl - 100.0).abs() < 0.25, "r={r_px} left energy={sl}");
            assert!((sr - 100.0).abs() < 0.25, "r={r_px} right energy={sr}");
            assert!(
                (cf - (geom.roi_w / 2) as f64).abs() < 0.02,
                "r={r_px} cf={cf}"
            );
            // For dz > 0, L gathers I[x+u] so impulse lands at x0 - c, R at x0 + c -> cr - cl = +8r/(3pi).
            let expected = sign * 8.0 * r_px / (3.0 * PI);
            let got = cr - cl;
            assert!(
                (got - expected).abs() < 0.05,
                "r={r_px} sign={sign}: expected {expected:.4}, got {got:.4}"
            );
        }
    }

    // Aperture scaling f/2.8..f/16: blur shrinks inversely with N, diffraction sigma grows.
    let r28 = geom.blur_radius_px(&spec.optics, 2.8, 200.0);
    let r16 = geom.blur_radius_px(&spec.optics, 16.0, 200.0);
    assert!((r28 / r16 - 16.0 / 2.8).abs() < 1e-6);
    assert!(
        geom.system_sigma_px(&spec.optics, 16.0) > geom.system_sigma_px(&spec.optics, 2.8) * 4.0
    );
}

#[test]
fn horizontal_stripe_kills_pdaf_while_vertical_edge_is_accurate_and_monotonic() {
    let cal = load_cal();
    let spec = CameraModel::Kb588.spec();
    let geom = PatchGeometry::default();
    let cw = geom.canvas_w();
    let ch = geom.canvas_h();
    let d_m = 2.0;
    let z0 = spec.optics.extension_um(d_m);
    let depth = flat_depth(&geom, d_m as f32);
    let exp = cal.exposure_for(&spec, 12.0, 2.8, ReadNoiseMode::OpticalBlack);
    let plant = LeadscrewPlant::new(PlantConfig::from_spec(&spec), 10, MotorDir::Near);
    let center_roi = [0.45, 0.45, 0.55, 0.55];
    let mut scratch = ReadoutScratch::default();

    // (1a) Pure horizontal stripes: strong vertical gradient, zero horizontal gradient.
    let mut h_luma = vec![0.0f32; cw * ch];
    for y in 0..ch {
        let v = if (y / 4) % 2 == 0 { 0.85 } else { 0.08 };
        h_luma[y * cw..(y + 1) * cw].fill(v);
    }
    let h_patch = LayeredScenePatch::from_rgbd(&h_luma, &depth, geom, spec.optics);
    let h_frame = h_patch.render_frame(z0 - 80.0, 2.8, true);
    let mut rng = SimRng::from_seed(42);
    let h_obs = sample_observation_2d(
        &h_frame,
        &plant,
        &ReadoutParams {
            spec: &spec,
            geom: &geom,
            exposure: &exp,
            roi_bbox_norm: center_roi,
            timestamp_ms: 16.7,
            coadded_frames: 1,
            corr_mode: CorrelationMode::Zncc,
            gyro_rad_s: [0.0, 0.0],
        },
        &mut scratch,
        &mut rng,
    );
    for z in &h_obs.pdaf_zones {
        assert!(z.in_pdaf_region);
        assert!(
            z.confidence < 0.08,
            "horizontal stripe leaked PDAF confidence {:.3}",
            z.confidence
        );
        assert!(
            z.hv_ratio < 0.02,
            "horizontal stripe hv_ratio={:.4}",
            z.hv_ratio
        );
    }
    let h_det = h_obs.cdaf.detail.expect("2D CDAF detail");
    assert!(h_det.fv_hi_v > h_det.fv_hi_h * 50.0);

    // (1b) Single crisp vertical bar centered in the ROI: accurate, strictly monotonic sign
    // across focus for both ZNCC and SAD.
    let mut v_luma = vec![0.10f32; cw * ch];
    let cx = geom.pad_x() + geom.roi_w / 2;
    for y in 0..ch {
        for x in (cx - 4)..=(cx + 4) {
            v_luma[y * cw + x] = 0.85;
        }
    }
    let v_patch = LayeredScenePatch::from_rgbd(&v_luma, &depth, geom, spec.optics);
    let dz_grid = [-160.0, -80.0, -30.0, 0.0, 30.0, 80.0, 160.0];
    for mode in [CorrelationMode::Zncc, CorrelationMode::Sad] {
        let mut prev = f64::NEG_INFINITY;
        for &dz in &dz_grid {
            let frame = v_patch.render_frame(z0 - dz, 2.8, true);
            let obs = sample_observation_2d(
                &frame,
                &plant,
                &ReadoutParams {
                    spec: &spec,
                    geom: &geom,
                    exposure: &exp,
                    roi_bbox_norm: center_roi,
                    timestamp_ms: 16.7,
                    coadded_frames: 1,
                    corr_mode: mode,
                    gyro_rad_s: [0.0, 0.0],
                },
                &mut scratch,
                &mut rng,
            );
            let mid = &obs.pdaf_zones[4]; // center tile
            assert!(
                mid.confidence > 0.55,
                "{mode:?} dz={dz} low conf={:.3}",
                mid.confidence
            );
            assert!(
                mid.phase_defocus_um > prev,
                "{mode:?} non-monotonic at dz={dz}: {} <= {prev}",
                mid.phase_defocus_um
            );
            if dz != 0.0 {
                assert_eq!(mid.phase_defocus_um.signum(), dz.signum());
            }
            let tol = 8.0 + 0.12 * dz.abs();
            assert!(
                (mid.phase_defocus_um - dz).abs() <= tol,
                "{mode:?} dz={dz} got {:.2} (tol {tol:.1})",
                mid.phase_defocus_um
            );
            prev = mid.phase_defocus_um;
        }
    }
}

#[test]
fn periodic_vertical_bars_exhibit_multi_minima_phase_aliasing() {
    let spec = CameraModel::Kb588.spec();
    let geom = PatchGeometry::default();
    let cw = geom.canvas_w();
    let ch = geom.canvas_h();
    let mut luma = vec![0.0f32; cw * ch];
    // Period = 8 px vertical bars -> ~5 full cycles inside lag window [-20, +20].
    for y in 0..ch {
        for x in 0..cw {
            luma[y * cw + x] = if (x % 8) < 4 { 0.80 } else { 0.12 };
        }
    }
    let d_m = 2.0;
    let z0 = spec.optics.extension_um(d_m);
    let patch =
        LayeredScenePatch::from_rgbd(&luma, &flat_depth(&geom, d_m as f32), geom, spec.optics);
    let frame = patch.render_frame(z0 - 50.0, 2.8, true);
    let pl = frame.pdaf_left.as_ref().unwrap();
    let pr = frame.pdaf_right.as_ref().unwrap();
    let pw = geom.pdaf_w();
    let half = geom.pdaf_half_lag();
    let l_rows = [
        &pl[3 * pw..4 * pw],
        &pl[4 * pw..5 * pw],
        &pl[5 * pw..6 * pw],
    ];
    let r_rows = [
        &pr[3 * pw..4 * pw],
        &pr[4 * pw..5 * pw],
        &pr[5 * pw..6 * pw],
    ];
    let k_pd = split_pupil_k_pd_um_per_px(&spec.optics, 2.8);

    for mode in [CorrelationMode::Zncc, CorrelationMode::Sad] {
        let res = correlate_1d_rows(&PdafZoneInput {
            left_rows: &l_rows,
            right_rows: &r_rows,
            x_start: half + 32,
            x_end: half + 64,
            max_lag: geom.pdaf_max_lag,
            pixel_var_est: 1e-4,
            k_pd_um_per_px: k_pd,
            mode,
        });
        assert!(
            res.sad_local_minima >= 4,
            "expected >=4 ZSAD minima, got {}",
            res.sad_local_minima
        );
        assert!(
            res.zncc_local_maxima >= 4,
            "expected >=4 ZNCC maxima, got {}",
            res.zncc_local_maxima
        );
        assert!(
            res.pkr < 0.08,
            "{mode:?} periodic pkr too high: {:.3}",
            res.pkr
        );
    }
}

#[test]
fn night_point_specular_blooms_into_flat_top_circular_bokeh_disc() {
    let cal = load_cal();
    let spec = CameraModel::Kb588.spec();
    let geom = PatchGeometry::default();
    let cw = geom.canvas_w();
    let ch = geom.canvas_h();
    let mut luma = vec![0.002f32; cw * ch];
    let cx = geom.roi_w / 2;
    let cy = geom.roi_h / 2;
    // HDR point specular (e.g. night streetlight/LED boosted well above diffuse white).
    luma[(geom.pad_y() + cy) * cw + (geom.pad_x() + cx)] = 250.0;

    let d_m = 3.0;
    let z0 = spec.optics.extension_um(d_m);
    let patch =
        LayeredScenePatch::from_rgbd(&luma, &flat_depth(&geom, d_m as f32), geom, spec.optics);
    let r_px = 12.0;
    let dz_um = 2.0 * r_px * 2.8 * spec.optics.pixel_pitch_um;
    let img = patch.render_roi_full(z0 - dz_um, 2.8);
    let at = |dx: isize, dy: isize| -> f64 {
        let x = (cx as isize + dx) as usize;
        let y = (cy as isize + dy) as usize;
        f64::from(img[y * geom.roi_w + x])
    };
    let center = at(0, 0);
    let expected_plateau = 0.002 + 250.0 / (PI * r_px * r_px);
    assert!(
        (center - expected_plateau).abs() / expected_plateau < 0.03,
        "center={center:.4} expected={expected_plateau:.4}"
    );
    // Flat-top pillbox (NOT Gaussian): at 0.67*r along all 4 axes + diagonal, within 3% of center!
    for (dx, dy) in [(8, 0), (-8, 0), (0, 8), (0, -8), (6, 6), (-6, 6)] {
        let v = at(dx, dy);
        assert!(
            (v - center).abs() / center < 0.03,
            "not flat-top at ({dx},{dy}): v={v:.4} center={center:.4}"
        );
    }
    // Sharp circular cutoff outside r + 2.5 px (including diagonal (11,11) -> dist 15.6 px).
    for (dx, dy) in [(15, 0), (-15, 0), (0, 15), (0, -15), (11, 11)] {
        let v = at(dx, dy);
        assert!(
            v < 0.01,
            "bokeh leaked outside circular disc at ({dx},{dy}): {v:.4}"
        );
    }

    // At 3x higher radiance, the entire disc clips to ADC saturation under calibrated readout.
    luma[(geom.pad_y() + cy) * cw + (geom.pad_x() + cx)] = 900.0;
    let bright =
        LayeredScenePatch::from_rgbd(&luma, &flat_depth(&geom, d_m as f32), geom, spec.optics);
    let b_img = bright.render_roi_full(z0 - dz_um, 2.8);
    let exp = cal.exposure_for(&spec, 2.0, 2.8, ReadNoiseMode::OpticalBlack);
    let mut noisy = vec![0.0f32; b_img.len()];
    exp.sample_noisy_into(&b_img, &mut noisy, 1.0, 1, &mut SimRng::from_seed(7));
    let clipped = noisy.iter().filter(|&&v| v >= ADC_CLIP_THRESHOLD).count();
    assert!(
        (300..=520).contains(&clipped),
        "expected ~pi*12^2=452 clipped bokeh pixels, got {clipped}"
    );
}

#[test]
fn fg_busy_bg_has_two_cdaf_peaks_naive_grabs_bg_and_occlusion_is_asymmetric() {
    let cal = load_cal();
    let spec = CameraModel::Kb588.spec();
    let geom = PatchGeometry::default();
    let cw = geom.canvas_w();
    let ch = geom.canvas_h();
    let fg_d = 1.0f32; // z' ≈ 341 um
    let bg_d = 5.0f32; // z' ≈ 67 um (gap = 4.0 m, Δz' ≈ 274 um)
    let z_fg = spec.optics.extension_um(f64::from(fg_d));
    let z_bg = spec.optics.extension_um(f64::from(bg_d));

    // Moderate-contrast foreground (left 40 px) occluding high-contrast busy background (full canvas).
    let mut fg_luma = vec![0.0f32; cw * ch];
    let mut bg_luma = vec![0.0f32; cw * ch];
    let mut fg_mask = vec![false; cw * ch];
    let cut = geom.pad_x() + 40;
    for y in 0..ch {
        for x in 0..cw {
            let i = y * cw + x;
            fg_luma[i] = if ((x / 3) + (y / 3)) % 2 == 0 {
                0.42
            } else {
                0.22
            };
            bg_luma[i] = if ((x / 2) + (y / 2)) % 2 == 0 {
                0.92
            } else {
                0.04
            };
            fg_mask[i] = x < cut;
        }
    }
    let patch = LayeredScenePatch::from_occluded_fg_bg(
        OccludedPatchInput {
            fg_luma: &fg_luma,
            fg_depth_m: &flat_depth(&geom, fg_d),
            fg_mask: &fg_mask,
            bg_luma: &bg_luma,
            bg_depth_m: &flat_depth(&geom, bg_d),
        },
        geom,
        spec.optics,
    );
    let exp = cal.exposure_for(&spec, 12.0, 2.8, ReadNoiseMode::OpticalBlack);
    let mut zs = Vec::new();
    let mut fv_all = Vec::new();
    let mut fv_fg_tile = Vec::new();
    let mut fv_bg_tile = Vec::new();
    for step in 0..=42 {
        let z = (step as f64) * 10.0;
        let fr = patch.render_frame(z, 2.8, false);
        let (cdaf, _) = compute_cdaf_2d(&fr.full, &geom, &exp, 1);
        let det = cdaf.detail.unwrap();
        zs.push(z);
        fv_all.push(cdaf.fv_hi);
        fv_fg_tile.push(det.tile_fv_hi[3]); // left-middle (100% FG)
        fv_bg_tile.push(det.tile_fv_hi[5]); // right-middle (100% BG)
    }

    // Two distinct local maxima in whole-ROI CDAF near z_bg and z_fg.
    let mut peaks = Vec::new();
    for i in 1..zs.len() - 1 {
        if fv_all[i] > fv_all[i - 1] && fv_all[i] > fv_all[i + 1] {
            peaks.push((zs[i], fv_all[i]));
        }
    }
    assert!(
        peaks.iter().any(|&(z, _)| (z - z_bg).abs() <= 20.0),
        "missing BG peak near {z_bg:.1}: {peaks:?}"
    );
    assert!(
        peaks.iter().any(|&(z, _)| (z - z_fg).abs() <= 20.0),
        "missing FG peak near {z_fg:.1}: {peaks:?}"
    );
    let (global_z, _) = *peaks
        .iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .expect("peaks");
    assert!(
        (global_z - z_bg).abs() <= 20.0,
        "naive whole-ROI peak-FV should grab busy BG ({z_bg:.1}), got {global_z:.1}"
    );
    let fg_tile_best = zs[fv_fg_tile
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0];
    let bg_tile_best = zs[fv_bg_tile
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0];
    assert!((fg_tile_best - z_fg).abs() <= 15.0);
    assert!((bg_tile_best - z_bg).abs() <= 15.0);

    // Occlusion asymmetry: flat dark FG (0.0) in front of bright striped BG (1.0/0.0).
    let dark_fg = vec![0.0f32; cw * ch];
    let mut stripe_bg = vec![0.0f32; cw * ch];
    for y in 0..ch {
        for x in 0..cw {
            stripe_bg[y * cw + x] = if (x / 2) % 2 == 0 { 1.0 } else { 0.0 };
        }
    }
    let occ = LayeredScenePatch::from_occluded_fg_bg(
        OccludedPatchInput {
            fg_luma: &dark_fg,
            fg_depth_m: &flat_depth(&geom, fg_d),
            fg_mask: &fg_mask,
            bg_luma: &stripe_bg,
            bg_depth_m: &flat_depth(&geom, bg_d),
        },
        geom,
        spec.optics,
    );
    let sharp_fg = occ.render_roi_full(z_fg, 2.8);
    let sharp_bg = occ.render_roi_full(z_bg, 2.8);
    let row = 32 * geom.roi_w;
    // 5 px inside the FG edge (rx = 35): sharp FG completely blocks blurred BG (zero bleed).
    assert!(
        sharp_fg[row + 35] < 1e-3,
        "blurred BG bled onto sharp FG: {}",
        sharp_fg[row + 35]
    );
    // Same pixel when focused on BG: defocused FG (r ≈ 12.5 px) semi-transparently reveals
    // the sharp alternating BG stripes behind the silhouette edge!
    let bg_slice = &sharp_bg[row + 34..row + 39];
    let s_max = bg_slice.iter().copied().fold(0.0f32, f32::max);
    let s_min = bg_slice.iter().copied().fold(1.0f32, f32::min);
    assert!(
        s_max > 0.15 && (s_max - s_min) > 0.08,
        "defocused FG failed to reveal sharp BG behind edge: {bg_slice:?}"
    );
}

#[test]
fn pdaf_coverage_gates_mid_field_to_gr4_only() {
    let cal = load_cal();
    let geom = PatchGeometry::default();
    let cw = geom.canvas_w();
    let ch = geom.canvas_h();
    let mut luma = vec![0.1f32; cw * ch];
    for y in 0..ch {
        for x in 0..cw {
            if (x % 19) < 7 {
                luma[y * cw + x] = 0.8;
            }
        }
    }
    let depth = flat_depth(&geom, 2.0);
    let center_roi = [0.45, 0.45, 0.55, 0.55];
    let mid_roi = [0.16, 0.45, 0.22, 0.55]; // outside IMX293 (26.35%), inside IMX571 (62.53%)
    let outer_roi = [0.02, 0.02, 0.08, 0.08]; // outside both

    for (model, exp_mid) in [
        (CameraModel::Kb588, false),
        (CameraModel::Kb609, false),
        (CameraModel::Kb636, true),
    ] {
        let spec = model.spec();
        let patch = LayeredScenePatch::from_rgbd(&luma, &depth, geom, spec.optics);
        let z0 = spec.optics.extension_um(2.0);
        let frame = patch.render_frame(z0 - 40.0, 2.8, true);
        let exp = cal.exposure_for(&spec, 6.0, 2.8, ReadNoiseMode::OpticalBlack);
        let plant = LeadscrewPlant::new(PlantConfig::from_spec(&spec), 10, MotorDir::Near);
        let mut scratch = ReadoutScratch::default();
        let mut rng = SimRng::from_seed(99);

        for (roi, want) in [(center_roi, true), (mid_roi, exp_mid), (outer_roi, false)] {
            let obs = sample_observation_2d(
                &frame,
                &plant,
                &ReadoutParams {
                    spec: &spec,
                    geom: &geom,
                    exposure: &exp,
                    roi_bbox_norm: roi,
                    timestamp_ms: 16.7,
                    coadded_frames: 1,
                    corr_mode: CorrelationMode::Zncc,
                    gyro_rad_s: [0.0, 0.0],
                },
                &mut scratch,
                &mut rng,
            );
            assert!(
                obs.pdaf_zones.iter().all(|z| z.in_pdaf_region == want),
                "{model:?} roi={roi:?} expected in_pdaf={want}"
            );
            if !want {
                assert!(obs.pdaf_zones.iter().all(|z| z.confidence == 0.0));
            } else {
                assert!(obs.pdaf_zones.iter().any(|z| z.confidence > 0.4));
            }
        }
    }
}

#[test]
fn cdaf_noise_floor_is_unbiased_mtf50_drops_with_defocus_and_cache_draws_fresh_noise() {
    let cal = load_cal();
    let spec = CameraModel::Kb588.spec();
    let geom = PatchGeometry::default();
    let exp = cal.exposure_for(&spec, 0.0, 2.8, ReadNoiseMode::OpticalBlack);
    let flat = vec![0.18f32; geom.full_w() * geom.full_h()];
    let mut noisy = vec![0.0f32; flat.len()];
    let mut rng = SimRng::from_seed(1234);
    let (mut sum_hi, mut sum_lo, mut sum_nf) = (0.0, 0.0, 0.0);
    for _ in 0..32 {
        exp.sample_noisy_into(&flat, &mut noisy, 1.0, 1, &mut rng);
        let (c, _) = compute_cdaf_2d(&noisy, &geom, &exp, 1);
        sum_hi += c.fv_hi;
        sum_lo += c.fv_lo;
        sum_nf += c.noise_floor_est;
    }
    let r_hi = sum_hi / sum_nf;
    let r_lo = sum_lo / sum_nf;
    assert!((r_hi - 1.0).abs() < 0.05, "fv_hi/nf={r_hi:.4}");
    assert!((r_lo - 1.0).abs() < 0.05, "fv_lo/nf={r_lo:.4}");

    // Broadband random texture MTF50 retention via RenderedPatchEvaluator.
    let n = geom.canvas_w() * geom.canvas_h();
    let tex: Vec<f32> = (0..n).map(|_| rng.uniform(0.05, 0.85) as f32).collect();
    let z0 = spec.optics.extension_um(2.0);
    let patch = LayeredScenePatch::from_rgbd(&tex, &flat_depth(&geom, 2.0), geom, spec.optics);
    let eval = RenderedPatchEvaluator {
        patch: &patch,
        subject_z_um: z0,
        subject_rect_roi: [0, 0, geom.roi_w, geom.roi_h],
    };
    let m0 = eval.evaluate_sharpness(&spec.optics, 2.8, 0.0).mtf50_ratio;
    let m1 = eval.evaluate_sharpness(&spec.optics, 2.8, 30.0).mtf50_ratio;
    let m2 = eval
        .evaluate_sharpness(&spec.optics, 2.8, 100.0)
        .mtf50_ratio;
    let m3 = eval
        .evaluate_sharpness(&spec.optics, 2.8, 250.0)
        .mtf50_ratio;
    assert!(m0 > 0.98, "in-focus mtf50_ratio={m0:.4}");
    assert!(
        m0 > m1 && m1 > m2 && m2 > m3,
        "MTF50 not decreasing: {m0} {m1} {m2} {m3}"
    );
    assert!(m3 < 0.25, "heavy defocus mtf50_ratio={m3:.4}");

    // CachedPatchRenderer shares exact noiseless frame; readout draws fresh noise.
    let cache = CachedPatchRenderer::new(patch, 2.8, spec.nominal_um_per_pulse(), true);
    let f1 = cache.frame_at_pulse(15);
    let f2 = cache.frame_at_pulse(15);
    assert_eq!(f1.full, f2.full);
    let plant = LeadscrewPlant::new(PlantConfig::from_spec(&spec), 15, MotorDir::Near);
    let mut sc = ReadoutScratch::default();
    let rp = ReadoutParams {
        spec: &spec,
        geom: &geom,
        exposure: &exp,
        roi_bbox_norm: [0.45, 0.45, 0.55, 0.55],
        timestamp_ms: 66.7,
        coadded_frames: 1,
        corr_mode: CorrelationMode::Zncc,
        gyro_rad_s: [0.0, 0.0],
    };
    let o1 = sample_observation_2d(&f1, &plant, &rp, &mut sc, &mut rng);
    let o2 = sample_observation_2d(&f2, &plant, &rp, &mut sc, &mut rng);
    assert_ne!(o1.cdaf.fv_hi, o2.cdaf.fv_hi);
}
