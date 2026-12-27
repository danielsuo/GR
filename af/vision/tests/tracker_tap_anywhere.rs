//! Deterministic 180+ frame @ 60 Hz behavioral regression suite for three-regime
//! touch/box-AF tracking (`SemanticTap`, `LandmarkTap`, `SpotTap`) covering every
//! arbitrary-tap failure mode (`A1–A4` and tracker-side `A5`):
//!
//! - (i) Flat wall + 2–4 LSB (and 6-LSB dim) photon/read noise + pure gyro shift
//! - (ii) Smooth sky & chroma gradients (incl. phase-blind outer sky)
//! - (iii) 1D vertical doorframe, horizontal windowsill, and diagonal roofline edges
//! - (iv) 0-noise & noisy periodic repeating building windows, blinds, stripes, tiles
//! - (v) Narrow gap through foreground diamond/picket/rail fence & crossed branches
//! - (vi) True 2D corner & compact 2D landmark stationary (`0.0 px`) + smooth pan/motion
//!   (`<= 4.0 px`) + immutable `tap_anchor_template` drift clamp + Kalman border stability
//! - (vii) Semantic person/face/eye tap alongside higher-confidence distractor face across
//!   motion, brief pole occlusion, and fast whip-pan, plus clean `clear_tap()` release
//! - (viii) Detached same-color foreground rejected by `CrossZoneLink` on outer background
//!   `SpotTap` while genuine contiguous-body and semantic-torso bridges still link

#![forbid(unsafe_code)]

use std::path::PathBuf;

use gr_af_core::profiles::RICOH_GR4;
use gr_af_vision::decode::DecodeConfig;
use gr_af_vision::person_head::PersonHeadArena;
use gr_af_vision::tracker::{
    q16_to_norm_f64, refine_roi_classical, ClassicalMaskBackend, CrossZoneKind, EyeSide, FrameView,
    GyroSample, KalmanBox2D, MaskEmbedOutput, MaskTrackBackend, PointQ16, RectQ16,
    SizeAnchorSource, SubjectCandidate, SubjectTracker, TapRegime, TapRequest, TargetKind,
    TrackState, TrackerConfig, TrackerOptics, MAX_CROSS_ZONE_ANCHORS, Q15_UNIT, Q16_ONE,
};
use gr_af_vision::weights::OwnedPersonHeadWeights;

const DT_60HZ_US: u32 = 16_667;
const FRAMES_3S: usize = 180;
const EVAL_W: f64 = 640.0;
const EVAL_H: f64 = 480.0;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Deterministic zero-mean near-Gaussian perturbation scaled by `sigma_lsb` (12-uniform CLT,
    /// pure integer -> exact repeatability across platforms with no transcendental drift).
    fn noise_lsb(&mut self, sigma_lsb: f64) -> i16 {
        if sigma_lsb <= 0.0 {
            return 0;
        }
        // Sum of 12 independent U(-0.5, 0.5) has mean 0 and variance 1.0.
        let r1 = self.next_u64();
        let r2 = self.next_u64();
        let mut s = 0.0_f64;
        for k in 0..6 {
            s += (((r1 >> (k * 10)) & 0x3FF) as f64) * (1.0 / 1023.0) - 0.5;
            s += (((r2 >> (k * 10)) & 0x3FF) as f64) * (1.0 / 1023.0) - 0.5;
        }
        (s * sigma_lsb).round() as i16
    }
}

#[inline]
fn add_noise_rgb(base: &[u8], sigma_lsb: f64, rng: &mut SplitMix64, out: &mut [u8]) {
    out.copy_from_slice(base);
    if sigma_lsb <= 0.0 {
        return;
    }
    for b in out.iter_mut() {
        *b = (i16::from(*b) + rng.noise_lsb(sigma_lsb)).clamp(0, 255) as u8;
    }
}

#[inline]
fn box_center_size_px(r: RectQ16) -> (f64, f64, f64, f64) {
    let x0 = q16_to_norm_f64(r.x0_q16) * EVAL_W;
    let y0 = q16_to_norm_f64(r.y0_q16) * EVAL_H;
    let x1 = q16_to_norm_f64(r.x1_q16) * EVAL_W;
    let y1 = q16_to_norm_f64(r.y1_q16) * EVAL_H;
    (0.5 * (x0 + x1), 0.5 * (y0 + y1), x1 - x0, y1 - y0)
}

#[inline]
fn point_px(p: PointQ16) -> (f64, f64) {
    (
        q16_to_norm_f64(p.x_q16) * EVAL_W,
        q16_to_norm_f64(p.y_q16) * EVAL_H,
    )
}

fn gr4_optics() -> TrackerOptics {
    TrackerOptics::from_camera_profile(&RICOH_GR4).expect("valid GR IV optics")
}

fn every_frame_cfg() -> TrackerConfig {
    TrackerConfig {
        detect_interval_us: 0,
        event_gated_skip: false,
        ..TrackerConfig::DEFAULT
    }
}

#[derive(Debug)]
struct StaticTapMetrics {
    regime: TapRegime,
    max_drift_px: f64,
    total_path_px: f64,
    max_step_px: f64,
    max_speed_px_s: f64,
    max_size_delta_q16: u16,
    min_reframe_cos_q15: u16,
    max_reframe_ratio_err_q15: u16,
    max_cross_zone: u8,
    id_switches: usize,
    non_locked_frames: usize,
    anchor_template_mutated: bool,
}

fn run_stationary_tap_trace<F: FnMut(usize, &mut [u8])>(
    w: usize,
    h: usize,
    tap_xy: (f64, f64),
    frames: usize,
    cfg: TrackerConfig,
    mut fill_frame: F,
) -> StaticTapMetrics {
    let optics = gr4_optics();
    let mut tracker = SubjectTracker::new(cfg).unwrap();
    let mut backend = ClassicalMaskBackend::new();
    let gyro = GyroSample::stationary(DT_60HZ_US);
    let mut rgb = vec![0u8; w * h * 3];

    fill_frame(0, &mut rgb);
    let fv0 = FrameView::from_rgb(&rgb, w, h).unwrap();
    let tap_pt = PointQ16::from_norm(tap_xy.0, tap_xy.1).unwrap();
    let init = tracker
        .select_tap(&fv0, TapRequest::point(tap_pt), &optics, &mut backend)
        .unwrap();
    assert_eq!(init.state, TrackState::Locked);
    assert!(tracker.is_tap_active());
    assert_eq!(init.tap_regime, tracker.tap_regime());

    let id0 = init.track_id;
    let init_w = init.target_box.width_q16();
    let init_h = init.target_box.height_q16();
    let (cx0, cy0, _, _) = box_center_size_px(init.target_box);
    let init_anchor_tpl = tracker.tap_anchor_template().copied();

    let mut prev_cx = cx0;
    let mut prev_cy = cy0;
    let mut m = StaticTapMetrics {
        regime: init.tap_regime,
        max_drift_px: 0.0,
        total_path_px: 0.0,
        max_step_px: 0.0,
        max_speed_px_s: 0.0,
        max_size_delta_q16: 0,
        min_reframe_cos_q15: init.reframe_cosine_q15,
        max_reframe_ratio_err_q15: init.reframe_depth_ratio_q15.abs_diff(Q15_UNIT),
        max_cross_zone: init.cross_zone.count,
        id_switches: 0,
        non_locked_frames: 0,
        anchor_template_mutated: false,
    };

    for f in 1..frames {
        fill_frame(f, &mut rgb);
        let fv = FrameView::from_rgb(&rgb, w, h).unwrap();
        let out = tracker.step(&fv, &optics, gyro, &mut backend).unwrap();
        assert_eq!(out.tap_regime, m.regime, "frame {f}: tap_regime changed");
        assert!(tracker.is_tap_active(), "frame {f}: tap ownership dropped");
        if out.track_id != id0 {
            m.id_switches += 1;
        }
        if out.state != TrackState::Locked {
            m.non_locked_frames += 1;
        }
        if tracker.tap_anchor_template().copied() != init_anchor_tpl {
            m.anchor_template_mutated = true;
        }
        let (cx, cy, _, _) = box_center_size_px(out.target_box);
        let drift = (cx - cx0).hypot(cy - cy0);
        let step = (cx - prev_cx).hypot(cy - prev_cy);
        prev_cx = cx;
        prev_cy = cy;
        let vx = (out.velocity_q16_per_s[0] as f64 / Q16_ONE as f64) * EVAL_W;
        let vy = (out.velocity_q16_per_s[1] as f64 / Q16_ONE as f64) * EVAL_H;
        let dw = out.target_box.width_q16().abs_diff(init_w);
        let dh = out.target_box.height_q16().abs_diff(init_h);

        m.max_drift_px = m.max_drift_px.max(drift);
        m.total_path_px += step;
        m.max_step_px = m.max_step_px.max(step);
        m.max_speed_px_s = m.max_speed_px_s.max(vx.hypot(vy));
        m.max_size_delta_q16 = m.max_size_delta_q16.max(dw.max(dh));
        m.min_reframe_cos_q15 = m.min_reframe_cos_q15.min(out.reframe_cosine_q15);
        m.max_reframe_ratio_err_q15 = m
            .max_reframe_ratio_err_q15
            .max(out.reframe_depth_ratio_q15.abs_diff(Q15_UNIT));
        m.max_cross_zone = m.max_cross_zone.max(out.cross_zone.count);
    }
    m
}

fn draw_portrait(buf: &mut [u8], dims: (usize, usize), head_cx_cy_w_h: [f64; 4], jacket: [u8; 3]) {
    let (w, h) = dims;
    let [cx, head_cy, head_w, head_h] = head_cx_cy_w_h;
    let mut fill = |x0: f64, y0: f64, x1: f64, y1: f64, rgb: [u8; 3]| {
        let px0 = (x0.clamp(0.0, 1.0) * w as f64).round() as usize;
        let py0 = (y0.clamp(0.0, 1.0) * h as f64).round() as usize;
        let px1 = (x1.clamp(0.0, 1.0) * w as f64).round() as usize;
        let py1 = (y1.clamp(0.0, 1.0) * h as f64).round() as usize;
        for y in py0.min(h)..py1.min(h) {
            for x in px0.min(w)..px1.min(w) {
                let o = (y * w + x) * 3;
                buf[o..o + 3].copy_from_slice(&rgb);
            }
        }
    };
    let tw = head_w * 2.0;
    let ty0 = head_cy + head_h * 0.48;
    let ty1 = (ty0 + head_h * 1.85).min(0.98);
    fill(cx - tw * 0.5, ty0, cx + tw * 0.5, ty1, jacket);
    fill(
        cx - head_w * 0.5,
        head_cy - head_h * 0.5,
        cx + head_w * 0.5,
        head_cy + head_h * 0.5,
        [212, 162, 132],
    );
    let ey = (head_cy - head_h * 0.5) + head_h * 0.40;
    let pw = (head_w * 0.09).max(2.0 / w as f64);
    let ph = (head_h * 0.08).max(2.0 / h as f64);
    for sign in [-1.0, 1.0] {
        let ex = cx + sign * head_w * 0.22;
        fill(
            ex - pw * 0.5,
            ey - ph * 0.5,
            ex + pw * 0.5,
            ey + ph * 0.5,
            [20, 16, 16],
        );
    }
}

// ============================================================================
// (i) Flat wall + 2–4 LSB (and 6-LSB dim) noise + gyro shift compensation
// ============================================================================

#[test]
fn flat_wall_with_photon_noise_stays_spot_pinned_zero_drift_and_compensates_gyro() {
    let (w, h) = (128usize, 96usize);
    // Include cool grey, mid-grey, AND warm skin-like beige wall (must NOT hallucinate Face!).
    let tones: [([u8; 3], f64, (f64, f64)); 5] = [
        ([120, 120, 120], 2.0, (0.50, 0.50)),
        ([128, 128, 128], 3.0, (0.24, 0.54)),
        ([142, 138, 132], 4.0, (0.76, 0.32)),
        ([206, 164, 134], 3.5, (0.45, 0.48)), // warm beige wall inside skin-chroma locus
        ([38, 36, 42], 6.0, (0.24, 0.54)),    // dim EV -1.5 noisy wall
    ];
    for (ti, &(rgb0, sigma, tap_xy)) in tones.iter().enumerate() {
        let mut base = vec![0u8; w * h * 3];
        for px in base.as_chunks_mut::<3>().0 {
            px.copy_from_slice(&rgb0);
        }
        for (ci, cfg) in [TrackerConfig::DEFAULT, every_frame_cfg()]
            .into_iter()
            .enumerate()
        {
            let mut rng = SplitMix64(0xF1A7_0001 ^ ((ti as u64) << 16) ^ (ci as u64));
            let m = run_stationary_tap_trace(w, h, tap_xy, 200, cfg, |_, dst| {
                add_noise_rgb(&base, sigma, &mut rng, dst);
            });
            assert_eq!(m.regime, TapRegime::SpotTap, "case {ti}/{ci}: {m:?}");
            assert!(
                m.max_drift_px <= 1.5 && m.total_path_px <= 4.0,
                "case {ti}/{ci}: flat wall drifted ({m:?})"
            );
            assert_eq!(
                m.max_size_delta_q16, 0,
                "case {ti}/{ci}: 0 scale breathing required ({m:?})"
            );
            assert_eq!(m.max_speed_px_s, 0.0, "case {ti}/{ci}: {m:?}");
            assert_eq!(m.min_reframe_cos_q15, Q15_UNIT, "case {ti}/{ci}: {m:?}");
            assert_eq!(m.max_reframe_ratio_err_q15, 0, "case {ti}/{ci}: {m:?}");
            assert_eq!(m.id_switches, 0, "case {ti}/{ci}: {m:?}");
            assert_eq!(m.non_locked_frames, 0, "case {ti}/{ci}: {m:?}");
            assert!(!m.anchor_template_mutated, "case {ti}/{ci}: {m:?}");
        }
    }

    // Verify pure `GyroSample` pinhole rotational compensation on `SpotTap` (3 s @ 60 Hz):
    // camera pans smoothly left then back right -> box follows the exact tapped world ray with
    // zero world velocity and zero scale breathing, and still coasts across a passing pole.
    let optics = gr4_optics(); // f = 18.3 mm, sensor_w = 23.5 mm
    let f_over_sw = 18.3 / 23.5;
    let mut tracker = SubjectTracker::new(TrackerConfig::DEFAULT).unwrap();
    let mut backend = ClassicalMaskBackend::new();
    let base = vec![126u8; w * h * 3];
    let mut noisy = vec![0u8; w * h * 3];
    let mut rng = SplitMix64(0x6780_CAFE);

    add_noise_rgb(&base, 3.5, &mut rng, &mut noisy);
    let fv0 = FrameView::from_rgb(&noisy, w, h).unwrap();
    let init = tracker
        .select_tap(
            &fv0,
            TapRequest::point(PointQ16::from_norm(0.50, 0.50).unwrap()),
            &optics,
            &mut backend,
        )
        .unwrap();
    assert_eq!(init.tap_regime, TapRegime::SpotTap);
    let w0 = init.target_box.width_q16();
    let h0 = init.target_box.height_q16();
    let id0 = init.track_id;

    let mut theta_yaw = 0.0_f64;
    for f in 1..=FRAMES_3S {
        let omega_yaw: f32 = if f <= 60 {
            -0.24 // pan left -> world point shifts right
        } else if f <= 120 {
            0.24 // pan right -> returns to center
        } else {
            0.0 // hold dead still
        };
        theta_yaw += f64::from(-omega_yaw) * (DT_60HZ_US as f64 * 1e-6);
        let expected_x_px = (0.50 + theta_yaw.tan() * f_over_sw) * EVAL_W;
        let expected_y_px = 0.50 * EVAL_H;

        add_noise_rgb(&base, 3.5, &mut rng, &mut noisy);
        let fv = FrameView::from_rgb(&noisy, w, h).unwrap();
        let gyro = GyroSample::from_pitch_yaw(0.0, omega_yaw, DT_60HZ_US).unwrap();
        let out = tracker.step(&fv, &optics, gyro, &mut backend).unwrap();

        assert_eq!(out.tap_regime, TapRegime::SpotTap);
        assert_eq!(out.track_id, id0);
        assert_eq!(out.velocity_q16_per_s, [0, 0]);
        assert_eq!(out.target_box.width_q16(), w0);
        assert_eq!(out.target_box.height_q16(), h0);
        let (ax, ay) = point_px(out.anchor);
        let err = (ax - expected_x_px).hypot(ay - expected_y_px);
        assert!(
            err <= 2.0,
            "frame {f}: SpotTap gyro ray ({ax:.2},{ay:.2}) drifted {err:.2} px from ({expected_x_px:.2},{expected_y_px:.2})"
        );
        if f == 60 {
            assert_eq!(out.state, TrackState::Reframed);
            assert!(out.reframe_cosine() < 0.995);
        }
    }
}

// ============================================================================
// (ii) Smooth sky & sunset gradients (180 frames @ 60 Hz)
// ============================================================================

#[test]
fn smooth_sky_gradients_stay_spot_pinned_under_1_5px() {
    let (w, h) = (128usize, 96usize);
    let mut horiz_sky = vec![0u8; w * h * 3];
    let mut sunset_sky = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let o = (y * w + x) * 3;
            // Exact `1a` horizontal ramp 40..200.
            let v = (40 + (x * 160) / w) as u8;
            horiz_sky[o] = v;
            horiz_sky[o + 1] = v;
            horiz_sky[o + 2] = v;
            // Vertical+diagonal blue-to-amber sky gradient (also tests S4_Clutter sky `(0.20, 0.14)`).
            let r = (72 + (y * 155) / h + (x * 20) / w).min(255) as u8;
            let g = (118 + (y * 100) / h).min(255) as u8;
            let b = (224usize.saturating_sub((y * 110) / h)) as u8;
            sunset_sky[o] = r;
            sunset_sky[o + 1] = g;
            sunset_sky[o + 2] = b;
        }
    }

    for (name, src, tap_xy, sigma) in [
        ("horiz_0noise", &horiz_sky, (0.50, 0.50), 0.0),
        ("horiz_3lsb", &horiz_sky, (0.50, 0.50), 3.0),
        ("sunset_outer_sky", &sunset_sky, (0.20, 0.14), 2.5),
        ("sunset_mid_4lsb", &sunset_sky, (0.62, 0.28), 4.0),
    ] {
        for cfg in [TrackerConfig::DEFAULT, every_frame_cfg()] {
            let mut rng = SplitMix64(0x5A17_BEEF);
            let m = run_stationary_tap_trace(w, h, tap_xy, FRAMES_3S, cfg, |_, dst| {
                add_noise_rgb(src, sigma, &mut rng, dst);
            });
            assert_eq!(m.regime, TapRegime::SpotTap, "{name}: {m:?}");
            assert!(
                m.max_drift_px <= 1.5 && m.total_path_px <= 4.0,
                "{name}: sky gradient drifted ({m:?})"
            );
            assert_eq!(m.max_size_delta_q16, 0, "{name}: {m:?}");
            assert_eq!(m.max_speed_px_s, 0.0, "{name}: {m:?}");
            assert_eq!(m.min_reframe_cos_q15, Q15_UNIT, "{name}: {m:?}");
            assert_eq!(m.max_cross_zone, 0, "{name}: spurious cross-zone ({m:?})");
            assert_eq!(m.id_switches, 0, "{name}: {m:?}");
            assert_eq!(m.non_locked_frames, 0, "{name}: {m:?}");
        }
    }
}

// ============================================================================
// (iii) 1D vertical doorframe, horizontal windowsill, and diagonal edge
// ============================================================================

#[test]
fn one_dimensional_vertical_horizontal_and_diagonal_edges_never_aperture_slide() {
    let (w, h) = (128usize, 96usize);
    let mut vert_door = vec![0u8; w * h * 3];
    let mut horiz_sill = vec![0u8; w * h * 3];
    let mut diag_roof = vec![0u8; w * h * 3];

    for y in 0..h {
        for x in 0..w {
            let o = (y * w + x) * 3;
            let vd = if x >= 65 {
                [210u8, 198, 178]
            } else {
                [92, 98, 108]
            };
            vert_door[o..o + 3].copy_from_slice(&vd);

            let hs = if y >= 48 {
                [76u8, 72, 68]
            } else {
                [208, 212, 220]
            };
            horiz_sill[o..o + 3].copy_from_slice(&hs);

            // 45-degree diagonal roofline (both `S_xx` and `S_yy` are huge, but `λ_min == 0`!).
            let dr = if (x as i32 - 64) + (y as i32 - 48) >= 0 {
                [64u8, 58, 56]
            } else {
                [214, 222, 235]
            };
            diag_roof[o..o + 3].copy_from_slice(&dr);
        }
    }

    for (name, src, tap_xy, sigma) in [
        ("vert_door_on_edge", &vert_door, (0.505, 0.50), 2.5),
        ("vert_door_near_edge", &vert_door, (0.48, 0.50), 3.0),
        ("horiz_sill_on_edge", &horiz_sill, (0.50, 0.50), 2.5),
        ("horiz_sill_near_edge", &horiz_sill, (0.35, 0.475), 3.5),
        ("diag_roof_45deg", &diag_roof, (0.50, 0.50), 2.5),
    ] {
        for cfg in [TrackerConfig::DEFAULT, every_frame_cfg()] {
            let mut rng = SplitMix64(0x1DED_6E00);
            let m = run_stationary_tap_trace(w, h, tap_xy, FRAMES_3S, cfg, |_, dst| {
                add_noise_rgb(src, sigma, &mut rng, dst);
            });
            assert_eq!(
                m.regime,
                TapRegime::SpotTap,
                "{name}: 1D edge must fail Shi-Tomasi lambda_min ({m:?})"
            );
            assert!(
                m.max_drift_px <= 2.0 && m.total_path_px <= 4.0,
                "{name}: aperture-problem slide ({m:?})"
            );
            assert_eq!(m.max_size_delta_q16, 0, "{name}: {m:?}");
            assert_eq!(m.max_speed_px_s, 0.0, "{name}: {m:?}");
            assert_eq!(m.min_reframe_cos_q15, Q15_UNIT, "{name}: {m:?}");
            assert_eq!(m.id_switches, 0, "{name}: {m:?}");
            assert_eq!(m.non_locked_frames, 0, "{name}: {m:?}");
        }
    }
}

// ============================================================================
// (iv) 0-noise & noisy periodic repeating windows, blinds, stripes & tiles
// ============================================================================

#[test]
fn periodic_repeating_windows_blinds_stripes_and_checkerboard_reject_aliasing() {
    let (w, h) = (128usize, 96usize);
    // Exact `1e` building windows (previously drifted 435.6 px at 749.5 px/s with 0 noise!).
    let mut windows_med = vec![0u8; w * h * 3];
    // Wider repeating facade windows (`period = 20x18 px`, plus centered-on-one-window tap!).
    let mut windows_wide = vec![0u8; w * h * 3];
    // Horizontal venetian blinds (`1f`).
    let mut horiz_blinds = vec![0u8; w * h * 3];
    // Vertical high-contrast barcode/stripes.
    let mut vert_stripes = vec![0u8; w * h * 3];
    // 2D checkerboard tile wall (high `λ_min`, zero uniqueness — pure PSR test!).
    let mut checker = vec![0u8; w * h * 3];

    for y in 0..h {
        for x in 0..w {
            let o = (y * w + x) * 3;
            let wm = (3..=7).contains(&(x % 10)) && (3..=8).contains(&(y % 12));
            let vm: u8 = if wm { 172 } else { 108 };
            windows_med[o..o + 3].copy_from_slice(&[vm, vm - 8, vm - 16]);

            let ww = (4..=14).contains(&(x % 20)) && (4..=13).contains(&(y % 18));
            let vw = if ww { [52u8, 68, 86] } else { [186, 178, 164] };
            windows_wide[o..o + 3].copy_from_slice(&vw);

            let vb: u8 = if (y / 3) % 2 == 0 { 205 } else { 55 };
            horiz_blinds[o..o + 3].copy_from_slice(&[vb, vb, vb]);

            let vs: u8 = if (x / 4) % 2 == 0 { 220 } else { 42 };
            vert_stripes[o..o + 3].copy_from_slice(&[vs, vs, vs]);

            let ck: u8 = if ((x / 6) + (y / 6)) % 2 == 0 {
                196
            } else {
                68
            };
            checker[o..o + 3].copy_from_slice(&[ck, ck, ck]);
        }
    }

    for (name, src, tap_xy, sigma) in [
        ("windows_1e_0noise", &windows_med, (0.24, 0.54), 0.0),
        ("windows_1e_3lsb", &windows_med, (0.24, 0.54), 3.0),
        ("windows_1e_corner_tap", &windows_med, (0.492, 0.50), 2.0),
        ("windows_wide_0noise", &windows_wide, (0.54, 0.47), 0.0),
        ("windows_wide_4lsb", &windows_wide, (0.54, 0.47), 4.0),
        ("horiz_blinds_0noise", &horiz_blinds, (0.50, 0.50), 0.0),
        ("horiz_blinds_3lsb", &horiz_blinds, (0.50, 0.50), 3.0),
        ("vert_stripes_0noise", &vert_stripes, (0.42, 0.52), 0.0),
        ("vert_stripes_3lsb", &vert_stripes, (0.42, 0.52), 3.0),
        ("checkerboard_0noise", &checker, (0.50, 0.50), 0.0),
        ("checkerboard_3lsb", &checker, (0.50, 0.50), 3.0),
    ] {
        for cfg in [TrackerConfig::DEFAULT, every_frame_cfg()] {
            let mut rng = SplitMix64(0xA11A_5000);
            let m = run_stationary_tap_trace(w, h, tap_xy, FRAMES_3S, cfg, |_, dst| {
                add_noise_rgb(src, sigma, &mut rng, dst);
            });
            assert_eq!(
                m.regime,
                TapRegime::SpotTap,
                "{name}: periodic pattern must fail PSR uniqueness ({m:?})"
            );
            assert!(
                m.max_drift_px <= 2.0 && m.total_path_px <= 4.0,
                "{name}: periodic aliasing drift ({m:?})"
            );
            assert_eq!(m.max_size_delta_q16, 0, "{name}: {m:?}");
            assert_eq!(m.max_speed_px_s, 0.0, "{name}: {m:?}");
            assert_eq!(m.min_reframe_cos_q15, Q15_UNIT, "{name}: {m:?}");
            assert_eq!(m.id_switches, 0, "{name}: {m:?}");
            assert_eq!(m.non_locked_frames, 0, "{name}: {m:?}");
        }
    }
}

// ============================================================================
// (v) Narrow gap through foreground fence (diamond, picket, crossed branches)
// ============================================================================

#[test]
fn narrow_gap_through_fence_stays_pinned_on_gap_and_masks_wires() {
    let (w, h) = (160usize, 120usize);
    // Diamond chain-link fence (`V8`, previously drifted 408.5 px, path 1,988 px, 1,107 px/s!).
    let mut diamond_fence = vec![0u8; w * h * 3];
    // Narrow gap between vertical fence bars over smooth distant wall.
    let mut vertical_fence = vec![0u8; w * h * 3];
    // Non-periodic crossed foreground branches flanking a narrow sky gap at `(0.40, 0.45)`.
    let mut branch_gap = vec![0u8; w * h * 3];

    for y in 0..h {
        for x in 0..w {
            let o = (y * w + x) * 3;
            let bg = [138u8, 148, 162];

            let d1 = (x + y) % 16;
            let d2 = (x + h * 4 - y) % 16;
            let on_diamond = d1 < 2 || d2 < 2;
            diamond_fence[o..o + 3].copy_from_slice(if on_diamond { &[36, 38, 40] } else { &bg });

            let on_vbar = (x % 14) < 2;
            vertical_fence[o..o + 3].copy_from_slice(if on_vbar { &[28, 30, 32] } else { &bg });

            // Two asymmetric crossed branches framing a gap around `(64, 54)` = `(0.40, 0.45)`.
            let xf = x as i32;
            let yf = y as i32;
            let br1 = (xf - 56 + (yf - 54) / 2).abs() <= 1;
            let br2 = (xf - 72 - (yf - 54) * 2 / 3).abs() <= 1;
            let br3 = (yf - 46 - (xf - 64) / 4).abs() <= 1;
            branch_gap[o..o + 3].copy_from_slice(if br1 || br2 || br3 {
                &[42, 32, 24]
            } else {
                &[172, 194, 218]
            });
        }
    }

    // Tap directly inside the narrow clean gap of each fence.
    for (name, src, tap_xy) in [
        ("diamond_fence_gap", &diamond_fence, (0.50, 0.475)),
        ("vertical_fence_gap", &vertical_fence, (0.48, 0.50)),
        ("crossed_branch_gap", &branch_gap, (0.40, 0.465)),
    ] {
        for cfg in [TrackerConfig::DEFAULT, every_frame_cfg()] {
            let mut rng = SplitMix64(0xFE4C_E6A9);
            let m = run_stationary_tap_trace(w, h, tap_xy, FRAMES_3S, cfg, |_, dst| {
                add_noise_rgb(src, 3.0, &mut rng, dst);
            });
            assert_eq!(m.regime, TapRegime::SpotTap, "{name}: {m:?}");
            assert!(
                m.max_drift_px <= 2.5 && m.total_path_px <= 4.0,
                "{name}: fence-gap tap skated ({m:?})"
            );
            assert_eq!(m.max_size_delta_q16, 0, "{name}: {m:?}");
            assert_eq!(m.max_speed_px_s, 0.0, "{name}: {m:?}");
            assert_eq!(m.id_switches, 0, "{name}: {m:?}");
            assert_eq!(m.non_locked_frames, 0, "{name}: {m:?}");
        }
    }

    // Confirm foreground fence wires remain suppressed in `obstacle_ignore` while clean gap stays
    // open for downstream masked phase/contrast fusion.
    let optics = gr4_optics();
    let mut tracker = SubjectTracker::new(TrackerConfig::DEFAULT).unwrap();
    let mut backend = ClassicalMaskBackend::new();
    let fv = FrameView::from_rgb(&vertical_fence, w, h).unwrap();
    let out = tracker
        .select_tap(
            &fv,
            TapRequest::point(PointQ16::from_norm(0.48, 0.50).unwrap()),
            &optics,
            &mut backend,
        )
        .unwrap();
    let max_obs = out.mask.obstacle_ignore.iter().copied().max().unwrap_or(0);
    assert!(
        max_obs >= 160 && out.mask.mean_effective_q8() >= 90,
        "expected fence bars masked (max_obs={max_obs}) with open gap (mean_eff={})",
        out.mask.mean_effective_q8()
    );
}

// ============================================================================
// (vi) True 2D corner landmark stationary (0.0 px) + smooth pan/motion (<= 4 px)
//      + immutable tap_anchor_template drift clamp (A3) + Kalman border stability (A2)
// ============================================================================

fn render_corner_landmark_scene(w: usize, h: usize, corner_x: f64, corner_y: f64, dst: &mut [u8]) {
    // Sub-pixel anti-aliased architectural L-corner with small window-trim accent against sky/wall.
    let cx = corner_x * w as f64;
    let cy = corner_y * h as f64;
    for y in 0..h {
        let py = y as f64 + 0.5;
        for x in 0..w {
            let px = x as f64 + 0.5;
            let o = (y * w + x) * 3;
            let fx = (px - cx + 0.5).clamp(0.0, 1.0);
            let fy = (py - cy + 0.5).clamp(0.0, 1.0);
            let in_bldg = fx * fy;
            // Subtle inner dark trim inset 4 px inside corner (unique 2D architectural detail).
            let trim = ((px - (cx + 4.0) + 0.5).clamp(0.0, 1.0))
                * ((py - (cy + 4.0) + 0.5).clamp(0.0, 1.0));
            let bg = [74.0, 92.0, 118.0];
            let wall = [214.0, 198.0, 168.0];
            let inner = [164.0, 142.0, 112.0];
            for ch in 0..3 {
                let bldg = wall[ch] * (1.0 - trim) + inner[ch] * trim;
                let v = bg[ch] * (1.0 - in_bldg) + bldg * in_bldg;
                dst[o + ch] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

#[test]
fn true_2d_corner_landmark_holds_0px_stationary_and_tracks_smooth_pan_within_4px() {
    let (w, h) = (320usize, 240usize);
    let mut static_corner = vec![0u8; w * h * 3];
    render_corner_landmark_scene(w, h, 0.42, 0.46, &mut static_corner);

    // 1. Stationary 2D corner (0-noise AND 3.5-LSB noise, 180 frames @ 60 Hz, default & 60 Hz):
    //    exact `0.0 px` drift, `0.0 px` path, `0` scale breathing, `LandmarkTap`!
    for (sigma, cfg) in [
        (0.0, TrackerConfig::DEFAULT),
        (3.5, TrackerConfig::DEFAULT),
        (0.0, every_frame_cfg()),
        (3.5, every_frame_cfg()),
    ] {
        let mut rng = SplitMix64(0x2DC0_24E2);
        let m = run_stationary_tap_trace(w, h, (0.42, 0.46), FRAMES_3S, cfg, |_, dst| {
            add_noise_rgb(&static_corner, sigma, &mut rng, dst);
        });
        assert_eq!(m.regime, TapRegime::LandmarkTap, "sigma={sigma}: {m:?}");
        assert_eq!(
            m.max_drift_px, 0.0,
            "stationary 2D corner must have exact 0.0 px drift (sigma={sigma}, {m:?})"
        );
        assert_eq!(m.total_path_px, 0.0, "sigma={sigma}: {m:?}");
        assert_eq!(m.max_size_delta_q16, 0, "sigma={sigma}: {m:?}");
        assert_eq!(m.max_speed_px_s, 0.0, "sigma={sigma}: {m:?}");
        assert_eq!(m.min_reframe_cos_q15, Q15_UNIT, "sigma={sigma}: {m:?}");
        assert_eq!(m.id_switches, 0, "sigma={sigma}: {m:?}");
        assert_eq!(m.non_locked_frames, 0, "sigma={sigma}: {m:?}");
        assert!(!m.anchor_template_mutated, "sigma={sigma}: {m:?}");
    }

    // 2a. Smooth camera pan WITH gyro (including deliberate 8% residual gyro under-gain so visual
    //     correlation must actively correct residual drift!) over 180 frames @ 60 Hz + 2.5 LSB noise.
    let optics = gr4_optics();
    let f_over_sw = 18.3 / 23.5;
    let f_over_sh = 18.3 / 15.6;
    for cfg in [TrackerConfig::DEFAULT, every_frame_cfg()] {
        let mut tracker = SubjectTracker::new(cfg).unwrap();
        let mut backend = ClassicalMaskBackend::new();
        let mut clean = vec![0u8; w * h * 3];
        let mut noisy = vec![0u8; w * h * 3];
        let mut rng = SplitMix64(0x9A42_DC01);

        let (x0, y0) = (0.34_f64, 0.42_f64);
        render_corner_landmark_scene(w, h, x0, y0, &mut clean);
        add_noise_rgb(&clean, 2.5, &mut rng, &mut noisy);
        let init = tracker
            .select_tap(
                &FrameView::from_rgb(&noisy, w, h).unwrap(),
                TapRequest::point(PointQ16::from_norm(x0, y0).unwrap()),
                &optics,
                &mut backend,
            )
            .unwrap();
        assert_eq!(init.tap_regime, TapRegime::LandmarkTap);
        let id0 = init.track_id;
        let (bw0, bh0) = (init.target_box.width_q16(), init.target_box.height_q16());
        let anchor_tpl0 = *tracker.tap_anchor_template().unwrap();

        let mut yaw = 0.0_f64;
        let mut pitch = 0.0_f64;
        let mut max_err_px = 0.0_f64;
        for f in 1..=FRAMES_3S {
            let (omega_pitch, omega_yaw): (f32, f32) = if f <= 90 {
                (0.06, -0.22)
            } else if f <= 140 {
                (-0.04, 0.14)
            } else {
                (0.0, 0.0)
            };
            let dt_s = DT_60HZ_US as f64 * 1e-6;
            yaw += f64::from(-omega_yaw) * dt_s;
            pitch += f64::from(omega_pitch) * dt_s;
            let tx = x0 + yaw.tan() * f_over_sw;
            let ty = y0 + pitch.tan() * f_over_sh;

            render_corner_landmark_scene(w, h, tx, ty, &mut clean);
            add_noise_rgb(&clean, 2.5, &mut rng, &mut noisy);
            // Feed 92% gyro (8% scale error) to verify visual + gyro fusion tracks within <= 4 px.
            let gyro = GyroSample::from_pitch_yaw(omega_pitch * 0.92, omega_yaw * 0.92, DT_60HZ_US)
                .unwrap();
            let out = tracker
                .step(
                    &FrameView::from_rgb(&noisy, w, h).unwrap(),
                    &optics,
                    gyro,
                    &mut backend,
                )
                .unwrap();
            assert_eq!(out.tap_regime, TapRegime::LandmarkTap);
            assert_eq!(out.track_id, id0, "frame {f}");
            assert!(matches!(
                out.state,
                TrackState::Locked | TrackState::Reframed
            ));
            assert_eq!(out.target_box.width_q16(), bw0);
            assert_eq!(out.target_box.height_q16(), bh0);
            assert_eq!(*tracker.tap_anchor_template().unwrap(), anchor_tpl0);

            let (ax, ay) = point_px(out.anchor);
            let err = (ax - tx * EVAL_W).hypot(ay - ty * EVAL_H);
            max_err_px = max_err_px.max(err);
        }
        assert!(
            max_err_px <= 4.0,
            "gyro-assisted 2D corner pan max_err={max_err_px:.2} px > 4.0 px (skip={})",
            cfg.event_gated_skip
        );
    }

    // 2b. Pure visual 2D corner motion with ZERO gyro (`GyroSample::stationary`) over 180 frames
    //     @ 60 Hz (smooth C^1 pan of ~152 px diagonally across 2.0 s, then 1.0 s dead stop; plus
    //     un-eased step-velocity ramp at 60 Hz): tracks within `<= 4.0 px`, keeps
    //     `reframe_cosine_q15 == Q15_UNIT` (no fake reframe!), and damps velocity to ~0 on stop.
    for (smooth, cfg) in [
        (true, TrackerConfig::DEFAULT),
        (true, every_frame_cfg()),
        (false, every_frame_cfg()),
    ] {
        let mut tracker = SubjectTracker::new(cfg).unwrap();
        let mut backend = ClassicalMaskBackend::new();
        let mut clean = vec![0u8; w * h * 3];
        let mut noisy = vec![0u8; w * h * 3];
        let mut rng = SplitMix64(0x9A42_DC02);

        let (x0, y0) = (0.30_f64, 0.36_f64);
        render_corner_landmark_scene(w, h, x0, y0, &mut clean);
        add_noise_rgb(&clean, 2.0, &mut rng, &mut noisy);
        let init = tracker
            .select_tap(
                &FrameView::from_rgb(&noisy, w, h).unwrap(),
                TapRequest::point(PointQ16::from_norm(x0, y0).unwrap()),
                &optics,
                &mut backend,
            )
            .unwrap();
        assert_eq!(init.tap_regime, TapRegime::LandmarkTap);
        let id0 = init.track_id;
        let (bw0, bh0) = (init.target_box.width_q16(), init.target_box.height_q16());

        let mut max_err_px = 0.0_f64;
        let mut max_f = 0usize;
        let mut end_speed_px_s = 0.0_f64;
        for f in 1..=FRAMES_3S {
            let u = f.min(120) as f64 / 120.0;
            let t = if smooth {
                0.5 * (1.0 - (core::f64::consts::PI * u).cos())
            } else {
                u
            };
            let tx = x0 + 0.18 * t;
            let ty = y0 + 0.10 * t;
            render_corner_landmark_scene(w, h, tx, ty, &mut clean);
            add_noise_rgb(&clean, 2.0, &mut rng, &mut noisy);
            let out = tracker
                .step(
                    &FrameView::from_rgb(&noisy, w, h).unwrap(),
                    &optics,
                    GyroSample::stationary(DT_60HZ_US),
                    &mut backend,
                )
                .unwrap();
            assert_eq!(out.state, TrackState::Locked, "frame {f}");
            assert_eq!(out.track_id, id0, "frame {f}");
            assert_eq!(out.target_box.width_q16(), bw0);
            assert_eq!(out.target_box.height_q16(), bh0);
            assert_eq!(
                out.reframe_cosine_q15, Q15_UNIT,
                "frame {f}: zero-gyro motion must never fabricate reframe_cosine"
            );
            assert_eq!(out.reframe_depth_ratio_q15, Q15_UNIT, "frame {f}");

            let (ax, ay) = point_px(out.anchor);
            let err = (ax - tx * EVAL_W).hypot(ay - ty * EVAL_H);
            if err > max_err_px {
                max_err_px = err;
                max_f = f;
            }
            let vx = (out.velocity_q16_per_s[0] as f64 / Q16_ONE as f64) * EVAL_W;
            let vy = (out.velocity_q16_per_s[1] as f64 / Q16_ONE as f64) * EVAL_H;
            end_speed_px_s = vx.hypot(vy);
        }
        assert!(
            max_err_px <= 4.0,
            "pure-visual 2D corner motion max_err={max_err_px:.2} px @ f={max_f} > 4.0 px (smooth={smooth}, skip={})",
            cfg.event_gated_skip
        );
        assert!(
            end_speed_px_s <= 3.0,
            "velocity must damp to ~0 after stopping, got {end_speed_px_s:.2} px/s"
        );
    }
}

#[test]
fn immutable_tap_anchor_clamps_template_drift_and_kalman_never_border_ricochets() {
    // (A3) Gradual 180-frame color morph + neighboring lure corner: immutable `tap_anchor_template`
    // never mutates and prevents the tracked box from migrating onto a different surface.
    let (w, h) = (160usize, 120usize);
    let optics = gr4_optics();
    let mut tracker = SubjectTracker::new(every_frame_cfg()).unwrap();
    let mut backend = ClassicalMaskBackend::new();
    let mut buf = vec![0u8; w * h * 3];

    let render_morph = |t: f64, dst: &mut [u8]| {
        for y in 0..h {
            for x in 0..w {
                let o = (y * w + x) * 3;
                let nx = x as f64 / w as f64;
                let ny = y as f64 / h as f64;
                let in_target = (0.36..0.44).contains(&nx) && (0.42..0.52).contains(&ny);
                let in_lure = (0.46..0.54).contains(&nx) && (0.42..0.52).contains(&ny);
                let rgb = if in_target {
                    // Morphs continuously from bright amber `[230, 185, 50]` to magenta `[210, 35, 220]`.
                    [
                        (230.0 * (1.0 - t) + 210.0 * t) as u8,
                        (185.0 * (1.0 - t) + 35.0 * t) as u8,
                        (50.0 * (1.0 - t) + 220.0 * t) as u8,
                    ]
                } else if in_lure {
                    // Adjacent discordant magenta lure object.
                    [210, 35, 220]
                } else {
                    [58, 66, 78]
                };
                dst[o..o + 3].copy_from_slice(&rgb);
            }
        }
    };

    render_morph(0.0, &mut buf);
    let init = tracker
        .select_tap(
            &FrameView::from_rgb(&buf, w, h).unwrap(),
            TapRequest::point(PointQ16::from_norm(0.40, 0.47).unwrap()),
            &optics,
            &mut backend,
        )
        .unwrap();
    assert_eq!(init.tap_regime, TapRegime::LandmarkTap);
    let anchor0 = *tracker.tap_anchor_template().unwrap();

    for f in 1..=FRAMES_3S {
        let t = (f as f64 / 120.0).min(1.0);
        render_morph(t, &mut buf);
        let out = tracker
            .step(
                &FrameView::from_rgb(&buf, w, h).unwrap(),
                &optics,
                GyroSample::stationary(DT_60HZ_US),
                &mut backend,
            )
            .unwrap();
        if let Some(cur_anc) = tracker.tap_anchor_template() {
            assert_eq!(
                *cur_anc, anchor0,
                "frame {f}: tap_anchor_template MUST stay 100% immutable!"
            );
        }
        if out.state.has_active_track() {
            let ax = q16_to_norm_f64(out.anchor.x_q16);
            assert!(
                ax < 0.445,
                "frame {f}: landmark walked onto discordant lure (ax={ax:.3})"
            );
        }
    }

    // (A1 direct) Public `refine_roi_classical` itself never hops or scale-breathes on flat noise
    // or 0-noise periodic building windows.
    let mut win = vec![0u8; 128 * 96 * 3];
    for y in 0..96usize {
        for x in 0..128usize {
            let o = (y * 128 + x) * 3;
            let on = (3..=7).contains(&(x % 10)) && (3..=8).contains(&(y % 12));
            let v: u8 = if on { 172 } else { 108 };
            win[o..o + 3].copy_from_slice(&[v, v - 8, v - 16]);
        }
    }
    let wfv = FrameView::from_rgb(&win, 128, 96).unwrap();
    let roi = RectQ16::from_norm(0.17, 0.47, 0.31, 0.61).unwrap();
    let mut mout = MaskEmbedOutput::EMPTY;
    backend
        .extract_mask_and_embed(&wfv, roi, TargetKind::GenericTap, None, &mut mout)
        .unwrap();
    let (refined, _) = refine_roi_classical(&wfv, roi, &mout.template);
    assert_eq!(
        refined.unwrap().0,
        roi,
        "refine_roi_classical must reject ambiguous periodic-window hops and keep fixed scale"
    );

    // (A2 direct) `KalmanBox2D` sub-pixel deadband + zero border-clamp velocity-reversal ricochet
    // across all four sensor walls (`x = 0`, `x = 1`, `y = 0`, `y = 1`).
    let mut kf = KalmanBox2D::new();
    let cbox = RectQ16::from_center_size_clamped(32_768, 32_768, 9_175, 9_175, 4);
    kf.init(cbox);
    // Sub-pixel jitter (`±40 Q16 ≈ ±0.4 px`) injects zero velocity and zero position drift.
    for k in 0..60 {
        let j = if k % 2 == 0 { 40 } else { -40 };
        let mbox = RectQ16::from_center_size_clamped(32_768 + j, 32_768 - j, 9_175, 9_175, 4);
        let _ = kf.predict(&optics, GyroSample::stationary(DT_60HZ_US), false);
        kf.update(mbox, 60_000, DT_60HZ_US);
        assert_eq!(kf.velocity_q16_per_s(), [0, 0]);
    }
    assert_eq!(kf.current_box(), cbox);

    // Slam HARD into each of the 4 borders at high speed and apply clamped border observations:
    // Verify the box actually contacts each border AND velocity absorbs to 0 with ZERO sign
    // reversal (no inward wall-to-wall ricochet).
    for (vx0, vy0) in [
        (-160_000i32, 0i32),
        (160_000, 0),
        (0, -160_000),
        (0, 160_000),
    ] {
        let mut bkf = KalmanBox2D::new();
        bkf.init(cbox);
        bkf.set_velocity_q16_per_s([vx0, vy0]);
        let mut hit_border = false;
        for _ in 0..40 {
            let p = bkf.predict(&optics, GyroSample::stationary(50_000), false);
            if (vx0 < 0 && p.bbox.x0_q16 <= 1)
                || (vx0 > 0 && p.bbox.x1_q16 >= u16::MAX - 1)
                || (vy0 < 0 && p.bbox.y0_q16 <= 1)
                || (vy0 > 0 && p.bbox.y1_q16 >= u16::MAX - 1)
            {
                hit_border = true;
            }
            // Feed exact border-clamped observation (the classic DVD-screensaver rebound trigger).
            let clamped_obs = match (vx0.signum(), vy0.signum()) {
                (-1, _) if hit_border => {
                    RectQ16::from_center_size_clamped(0, 32_768, 9_175, 9_175, 4)
                }
                (1, _) if hit_border => {
                    RectQ16::from_center_size_clamped(65_535, 32_768, 9_175, 9_175, 4)
                }
                (_, -1) if hit_border => {
                    RectQ16::from_center_size_clamped(32_768, 0, 9_175, 9_175, 4)
                }
                (_, 1) if hit_border => {
                    RectQ16::from_center_size_clamped(32_768, 65_535, 9_175, 9_175, 4)
                }
                _ => p.bbox,
            };
            bkf.update(clamped_obs, 62_000, 50_000);
            let [vx, vy] = bkf.velocity_q16_per_s();
            if vx0 < 0 {
                assert!(vx <= 0, "left-border ricochet: vx={vx}");
            }
            if vx0 > 0 {
                assert!(vx >= 0, "right-border ricochet: vx={vx}");
            }
            if vy0 < 0 {
                assert!(vy <= 0, "top-border ricochet: vy={vy}");
            }
            if vy0 > 0 {
                assert!(vy >= 0, "bottom-border ricochet: vy={vy}");
            }
        }
        assert!(hit_border, "expected border contact for ({vx0}, {vy0})");
        assert_eq!(bkf.velocity_q16_per_s(), [0, 0]);
    }
}

// ============================================================================
// (vii) SemanticTap on person/face alongside higher-confidence distractor face:
//       semantic class + SizeDistancePrior + motion + occlusion + whip-pan + clear_tap()
// ============================================================================

#[test]
fn semantic_tap_tracks_chosen_person_resists_distractor_occlusion_and_whip_pan_until_clear_tap() {
    let (w, h) = (192usize, 144usize);
    let optics = gr4_optics();

    // Scene:
    // - Distractor Person A (larger, higher-confidence `64_000`, centered-right at `x = 0.68`,
    //   red jacket `[182, 48, 52]`) — auto-detect ALWAYS prefers Person A!
    // - Tapped Person B (smaller, lower-confidence `34_000`, starts left at `x = 0.22`, walks
    //   smoothly toward `x = 0.44`, blue jacket `[42, 96, 168]`), suffers a 250 ms (15-frame)
    //   full street-pole occlusion at frames 75..90, resumes walking frames 90..180, then the
    //   camera executes a fast whip-pan (frame 181) followed by 60 calm frames with Person A
    //   still front-and-center at `score = 64_000`, and finally `clear_tap()` returns to auto-AF!
    let person_b_x = |f: usize| -> f64 { 0.22 + (f.min(160) as f64) * (0.22 / 160.0) };
    let distractor_x = 0.68_f64;

    let render_two_people = |f: usize, occlude_b: bool, dst: &mut [u8]| {
        for px in dst.as_chunks_mut::<3>().0 {
            px.copy_from_slice(&[58, 66, 76]);
        }
        draw_portrait(dst, (w, h), [distractor_x, 0.36, 0.17, 0.23], [182, 48, 52]);
        let bx = person_b_x(f);
        draw_portrait(dst, (w, h), [bx, 0.40, 0.13, 0.18], [42, 96, 168]);
        if occlude_b {
            let px0 = ((bx - 0.085).clamp(0.0, 1.0) * w as f64) as usize;
            let px1 = ((bx + 0.085).clamp(0.0, 1.0) * w as f64) as usize;
            for y in 0..h {
                for x in px0..px1.min(w) {
                    let o = (y * w + x) * 3;
                    dst[o..o + 3].copy_from_slice(&[232, 118, 36]);
                }
            }
        }
    };

    let make_cands = |f: usize, occlude_b: bool| -> Vec<SubjectCandidate> {
        let mut v = Vec::new();
        // Higher-confidence, nearer distractor Person A (`score = 64_000`).
        let a_face =
            RectQ16::from_norm(distractor_x - 0.085, 0.245, distractor_x + 0.085, 0.475).unwrap();
        let a_body =
            RectQ16::from_norm(distractor_x - 0.17, 0.245, distractor_x + 0.17, 0.90).unwrap();
        let mut ca = SubjectCandidate::new(TargetKind::Face, a_face, 64_000);
        ca.person_box = Some(a_body);
        v.push(ca);
        v.push(SubjectCandidate::new(TargetKind::Person, a_body, 62_000));

        if !occlude_b {
            // Lower-confidence tapped Person B (`score = 34_000`).
            let bx = person_b_x(f);
            let b_face = RectQ16::from_norm(bx - 0.065, 0.31, bx + 0.065, 0.49).unwrap();
            let b_body = RectQ16::from_norm(bx - 0.13, 0.31, bx + 0.13, 0.84).unwrap();
            let mut cb = SubjectCandidate::new(TargetKind::Face, b_face, 34_000);
            cb.person_box = Some(b_body);
            v.push(cb);
            v.push(SubjectCandidate::new(TargetKind::Person, b_body, 32_000));
        }
        v
    };

    // Test BOTH (A) `select_tap` + `step` (full internal detector + eye promotion) AND
    // (B) `select_tap_with_candidates` + `step_with_candidates` (explicit 64k vs 34k scores).
    for use_explicit_cands in [false, true] {
        let mut tracker = SubjectTracker::new(TrackerConfig::DEFAULT).unwrap();
        let mut backend = ClassicalMaskBackend::new();
        let mut buf = vec![0u8; w * h * 3];

        // Frame 0: tap Person B's face at `(0.22, 0.39)`.
        render_two_people(0, false, &mut buf);
        let fv0 = FrameView::from_rgb(&buf, w, h).unwrap();
        let tap = TapRequest::point(PointQ16::from_norm(0.22, 0.39).unwrap());
        let init = if use_explicit_cands {
            let c0 = make_cands(0, false);
            tracker
                .select_tap_with_candidates(&fv0, tap, &c0, &optics, &mut backend)
                .unwrap()
        } else {
            tracker
                .select_tap(&fv0, tap, &optics, &mut backend)
                .unwrap()
        };

        assert_eq!(init.state, TrackState::Locked);
        assert_eq!(init.tap_regime, TapRegime::SemanticTap);
        assert!(tracker.is_tap_active());
        assert!(
            matches!(
                init.target_kind,
                Some(TargetKind::Eye(EyeSide::Left | EyeSide::Right) | TargetKind::Face)
            ),
            "must bind semantic Eye/Face (never GenericTap), got {:?}",
            init.target_kind
        );
        assert!(init.person_box.is_some(), "must preserve linked person_box");
        assert!(
            init.size_prior.is_active()
                && matches!(
                    init.size_prior.source,
                    SizeAnchorSource::InterPupillary
                        | SizeAnchorSource::EyeWidth
                        | SizeAnchorSource::FaceSize
                ),
            "SemanticTap must activate anthropometric SizeDistancePrior, got {:?}",
            init.size_prior
        );
        let tapped_id = init.track_id;

        // Frames 1..=180 (3.0 s @ 60 Hz): Person B walks with 250 ms full pole occlusion at 75..90.
        let mut saw_coast = false;
        let mut reacquired_after_coast = false;
        for f in 1..=FRAMES_3S {
            let occ = (75..90).contains(&f);
            render_two_people(f, occ, &mut buf);
            let fv = FrameView::from_rgb(&buf, w, h).unwrap();
            let gyro = GyroSample::stationary(DT_60HZ_US);
            let out = if use_explicit_cands {
                let cf = make_cands(f, occ);
                tracker
                    .step_with_candidates(&fv, &cf, &optics, gyro, &mut backend)
                    .unwrap()
            } else {
                tracker.step(&fv, &optics, gyro, &mut backend).unwrap()
            };

            assert_eq!(out.tap_regime, TapRegime::SemanticTap, "frame {f}");
            assert!(tracker.is_tap_active(), "frame {f}");
            assert_eq!(
                out.track_id, tapped_id,
                "frame {f}: track_id changed (explicit={use_explicit_cands})"
            );
            let ax = q16_to_norm_f64(out.anchor.x_q16);
            assert!(
                (ax - distractor_x).abs() > 0.14,
                "frame {f}: hijacked toward distractor (ax={ax:.3})"
            );

            if occ && out.state == TrackState::CoastingOccluded {
                saw_coast = true;
            }
            if !occ {
                if f >= 96 {
                    assert_eq!(out.state, TrackState::Locked, "frame {f}");
                    assert!(out.size_prior.is_active(), "frame {f}");
                    reacquired_after_coast = true;
                }
                if !(75..96).contains(&f) {
                    let true_bx = person_b_x(f);
                    assert!(
                        (ax - true_bx).abs() < 0.065,
                        "frame {f}: anchor {ax:.3} lagged tapped person {true_bx:.3}"
                    );
                }
            }
        }
        assert!(saw_coast, "expected CoastingOccluded during pole pass");
        assert!(reacquired_after_coast, "expected same-ID re-acquisition");

        // Frame 181: Fast whip-pan flushes stale pose to `Lost` WITHOUT clearing tap ownership!
        let whip = GyroSample::from_pitch_yaw(0.3, 4.6, 200_000).unwrap();
        let flushed = if use_explicit_cands {
            let cf = make_cands(180, false);
            tracker
                .step_with_candidates(
                    &FrameView::from_rgb(&buf, w, h).unwrap(),
                    &cf,
                    &optics,
                    whip,
                    &mut backend,
                )
                .unwrap()
        } else {
            tracker
                .step(
                    &FrameView::from_rgb(&buf, w, h).unwrap(),
                    &optics,
                    whip,
                    &mut backend,
                )
                .unwrap()
        };
        assert!(flushed.whip_pan_reset);
        assert_eq!(flushed.state, TrackState::Lost);
        assert_eq!(flushed.track_id, 0);
        assert_eq!(flushed.tap_regime, TapRegime::SemanticTap);
        assert!(tracker.is_tap_active());

        // 60 calm post-whip-pan frames (1.0 s @ 60 Hz) with the 64k distractor standing visible:
        // NEVER auto-locks onto distractor while tap ownership is active!
        for pf in 0..60 {
            render_two_people(180, true, &mut buf); // only distractor A visible!
            let fv = FrameView::from_rgb(&buf, w, h).unwrap();
            let calm = GyroSample::stationary(DT_60HZ_US);
            let out = if use_explicit_cands {
                let cf = make_cands(180, true);
                tracker
                    .step_with_candidates(&fv, &cf, &optics, calm, &mut backend)
                    .unwrap()
            } else {
                tracker.step(&fv, &optics, calm, &mut backend).unwrap()
            };
            assert_eq!(
                out.state,
                TrackState::Lost,
                "post-whip frame {pf}: distractor hijacked active user tap ({out:?})"
            );
            assert_eq!(out.track_id, 0);
            assert_eq!(out.target_kind, None);
            assert_eq!(out.tap_regime, TapRegime::SemanticTap);
            assert!(tracker.is_tap_active());
        }

        // Explicit `clear_tap()` releases tap ownership and immediately restores auto-detect
        // (which now legitimately locks onto the high-confidence Person A with a fresh ID!).
        tracker.clear_tap();
        assert!(!tracker.is_tap_active());
        assert_eq!(tracker.tap_regime(), TapRegime::None);
        assert_eq!(tracker.state(), TrackState::Searching);

        render_two_people(180, false, &mut buf);
        let fv = FrameView::from_rgb(&buf, w, h).unwrap();
        let auto_out = if use_explicit_cands {
            let cf = make_cands(180, false);
            tracker
                .step_with_candidates(
                    &fv,
                    &cf,
                    &optics,
                    GyroSample::stationary(DT_60HZ_US),
                    &mut backend,
                )
                .unwrap()
        } else {
            tracker
                .step(
                    &fv,
                    &optics,
                    GyroSample::stationary(DT_60HZ_US),
                    &mut backend,
                )
                .unwrap()
        };
        assert_eq!(auto_out.state, TrackState::Locked);
        assert_eq!(auto_out.tap_regime, TapRegime::None);
        assert!(auto_out.track_id > tapped_id);
        assert!(auto_out.target_kind.unwrap().is_human_part());
        assert!(auto_out.size_prior.is_active());
        let auto_x = q16_to_norm_f64(auto_out.anchor.x_q16);
        assert!(
            (auto_x - distractor_x).abs() < 0.08,
            "auto-AF after clear_tap() must lock primary subject A at {distractor_x}, got {auto_x:.3}"
        );
    }

    // Also verify `SpotTap` and `LandmarkTap` preserve tap ownership across whip-pan AND across
    // permanent occlusion timeout (`> max_coast_ms`), never snapping onto an un-tapped face,
    // and tapping just outside a face (`2 px` into background) stays `SpotTap` (no snap-to-face!).
    let mut bg_with_face = vec![122u8; w * h * 3];
    draw_portrait(
        &mut bg_with_face,
        (w, h),
        [0.55, 0.38, 0.16, 0.22],
        [60, 100, 150],
    );
    let fv = FrameView::from_rgb(&bg_with_face, w, h).unwrap();
    let face_cand = [SubjectCandidate::new(
        TargetKind::Face,
        RectQ16::from_norm(0.47, 0.27, 0.63, 0.49).unwrap(),
        63_000,
    )];
    let mut tr = SubjectTracker::new(TrackerConfig::DEFAULT).unwrap();
    let mut cb = ClassicalMaskBackend::new();
    // Boundary tap ~3 px left of face (`x = 0.45 < 0.47`) stays `SpotTap` on background.
    let edge_tap = tr
        .select_tap_with_candidates(
            &fv,
            TapRequest::point(PointQ16::from_norm(0.45, 0.38).unwrap()),
            &face_cand,
            &optics,
            &mut cb,
        )
        .unwrap();
    assert_eq!(edge_tap.tap_regime, TapRegime::SpotTap);
    assert_eq!(edge_tap.target_kind, Some(TargetKind::GenericTap));

    // Whip-pan on `SpotTap` -> `Lost`, never hijacked by `face_cand` over 60 calm frames.
    let wp = tr
        .step_with_candidates(
            &fv,
            &face_cand,
            &optics,
            GyroSample::from_pitch_yaw(0.0, 4.2, 220_000).unwrap(),
            &mut cb,
        )
        .unwrap();
    assert!(
        wp.whip_pan_reset && wp.state == TrackState::Lost && wp.tap_regime == TapRegime::SpotTap
    );
    for _ in 0..60 {
        let o = tr
            .step_with_candidates(
                &fv,
                &face_cand,
                &optics,
                GyroSample::stationary(DT_60HZ_US),
                &mut cb,
            )
            .unwrap();
        assert_eq!(o.state, TrackState::Lost);
        assert_eq!(o.track_id, 0);
        assert_eq!(o.tap_regime, TapRegime::SpotTap);
    }

    // Re-tapping directly on a `PersonHead-Nano`-backed tracker also preserves `SemanticTap`!
    let q7_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("weights")
        .join("person_head_nano_v1.q7");
    let raw_q7 = std::fs::read(&q7_path).expect("person_head_nano_v1.q7 present");
    let mut owned = OwnedPersonHeadWeights::new();
    owned.load_from_q7_bytes(&raw_q7).unwrap();
    let bw = owned.as_weights();
    let valid_w = bw.validate().unwrap();
    let mut arena = PersonHeadArena::new();
    let mut ph_backend =
        ClassicalMaskBackend::new().with_person_head(valid_w, &mut arena, DecodeConfig::DEFAULT);
    let sem = tr
        .select_tap(
            &fv,
            TapRequest::point(PointQ16::from_norm(0.55, 0.37).unwrap()),
            &optics,
            &mut ph_backend,
        )
        .unwrap();
    assert_eq!(sem.tap_regime, TapRegime::SemanticTap);
    assert!(sem.target_kind.unwrap().is_human_part());
    assert!(sem.size_prior.is_active());
}

// ============================================================================
// (viii) CrossZoneLink rejects detached same-color foreground on background
//        SpotTap while preserving contiguous-body and semantic-torso bridges
// ============================================================================

#[test]
fn cross_zone_link_rejects_detached_same_color_foreground_on_bg_tap_and_keeps_contiguous_bridges() {
    let (w, h) = (192usize, 144usize);
    let pdaf = RectQ16::from_norm(0.18, 0.12, 0.82, 0.88).unwrap();
    let optics = TrackerOptics::from_mm(18.3, 23.5, 15.6, Some(pdaf))
        .unwrap()
        .with_pdaf_grid(8, 8)
        .unwrap();
    let mut backend = ClassicalMaskBackend::new();

    let fill_rect = |buf: &mut [u8], x0: f64, y0: f64, x1: f64, y1: f64, rgb: [u8; 3]| {
        let px0 = (x0.clamp(0.0, 1.0) * w as f64).round() as usize;
        let py0 = (y0.clamp(0.0, 1.0) * h as f64).round() as usize;
        let px1 = (x1.clamp(0.0, 1.0) * w as f64).round() as usize;
        let py1 = (y1.clamp(0.0, 1.0) * h as f64).round() as usize;
        for y in py0.min(h)..py1.min(h) {
            for x in px0.min(w)..px1.min(w) {
                let o = (y * w + x) * 3;
                buf[o..o + 3].copy_from_slice(&rgb);
            }
        }
    };

    // Case A (`1j` / `V13`): Distant beige background wall tapped at phase-blind `(0.08, 0.10)`
    // and `(0.08, 0.50)` with a detached same-color beige foreground object at `[0.20, 0.18, 0.38, 0.65]`
    // and dark scene structure at bottom-right -> MUST emit 0 CrossZoneLink anchors over 180 frames!
    let mut ambient_same_fg = vec![0u8; w * h * 3];
    fill_rect(&mut ambient_same_fg, 0.0, 0.0, 1.0, 1.0, [148, 140, 128]);
    fill_rect(&mut ambient_same_fg, 0.62, 0.58, 1.0, 1.0, [36, 44, 56]);
    fill_rect(
        &mut ambient_same_fg,
        0.20,
        0.18,
        0.38,
        0.65,
        [150, 142, 130],
    );

    for tap_xy in [(0.08, 0.10), (0.08, 0.50), (0.13, 0.48)] {
        let mut tracker = SubjectTracker::new(TrackerConfig::DEFAULT).unwrap();
        let mut rng = SplitMix64(0xC205_5001);
        let mut noisy = vec![0u8; w * h * 3];
        for f in 0..FRAMES_3S {
            add_noise_rgb(&ambient_same_fg, 2.5, &mut rng, &mut noisy);
            let fv = FrameView::from_rgb(&noisy, w, h).unwrap();
            let out = if f == 0 {
                tracker
                    .select_tap(
                        &fv,
                        TapRequest::point(PointQ16::from_norm(tap_xy.0, tap_xy.1).unwrap()),
                        &optics,
                        &mut backend,
                    )
                    .unwrap()
            } else {
                tracker
                    .step(
                        &fv,
                        &optics,
                        GyroSample::stationary(DT_60HZ_US),
                        &mut backend,
                    )
                    .unwrap()
            };
            assert_eq!(out.tap_regime, TapRegime::SpotTap);
            assert!(!out.in_pdaf_zone);
            assert!(
                out.cross_zone.is_empty(),
                "tap {tap_xy:?} frame {f}: ambient bg tap emitted false foreground link {:?}",
                out.cross_zone.as_slice()
            );
        }
    }

    // Case B: Detached same-color foreground object separated from an outer bounded background
    // panel by a thin 2-px dark occlusion shadow (`x in [0.172, 0.183]`) -> MUST emit 0 links!
    let mut thin_shadow_fg = vec![0u8; w * h * 3];
    fill_rect(&mut thin_shadow_fg, 0.0, 0.0, 1.0, 1.0, [34, 42, 56]);
    fill_rect(
        &mut thin_shadow_fg,
        0.02,
        0.34,
        0.172,
        0.66,
        [156, 168, 148],
    );
    fill_rect(
        &mut thin_shadow_fg,
        0.183,
        0.34,
        0.38,
        0.66,
        [156, 168, 148],
    );
    let mut tr_b = SubjectTracker::new(TrackerConfig::DEFAULT).unwrap();
    let out_b = tr_b
        .select_tap(
            &FrameView::from_rgb(&thin_shadow_fg, w, h).unwrap(),
            TapRequest::point(PointQ16::from_norm(0.09, 0.50).unwrap()),
            &optics,
            &mut backend,
        )
        .unwrap();
    assert_eq!(out_b.tap_regime, TapRegime::SpotTap);
    assert!(
        out_b.cross_zone.is_empty(),
        "thin 2-px occlusion gap must block same-color foreground borrowing: {:?}",
        out_b.cross_zone.as_slice()
    );

    // Case C: Detached foreground object with subtle +22 LSB foreground lighting step in front of
    // outer bounded panel (zero dark gap!) -> MUST emit 0 links!
    let mut step_fg = vec![0u8; w * h * 3];
    fill_rect(&mut step_fg, 0.0, 0.0, 1.0, 1.0, [34, 42, 56]);
    fill_rect(&mut step_fg, 0.02, 0.34, 0.18, 0.66, [138, 150, 134]);
    fill_rect(&mut step_fg, 0.18, 0.34, 0.38, 0.66, [162, 174, 158]);
    let out_c = tr_b
        .select_tap(
            &FrameView::from_rgb(&step_fg, w, h).unwrap(),
            TapRequest::point(PointQ16::from_norm(0.09, 0.50).unwrap()),
            &optics,
            &mut backend,
        )
        .unwrap();
    assert!(
        out_c.cross_zone.is_empty(),
        "24-LSB depth-lighting step must block non-semantic foreground borrowing: {:?}",
        out_c.cross_zone.as_slice()
    );

    // Case D: Genuine unbroken contiguous bounded body/surface extending from outer tap `(0.90, 0.50)`
    // straight into `pdaf_rect` `[0.66..0.98, 0.36..0.64]` against distinct background -> still emits
    // valid conservatively-weighted `ContiguousSurface` links (`0.30 <= conf <= 0.58`)!
    let mut cont_bridge = vec![0u8; w * h * 3];
    fill_rect(&mut cont_bridge, 0.0, 0.0, 1.0, 1.0, [34, 42, 56]);
    fill_rect(&mut cont_bridge, 0.66, 0.36, 0.98, 0.64, [152, 168, 142]);
    let out_d = tr_b
        .select_tap(
            &FrameView::from_rgb(&cont_bridge, w, h).unwrap(),
            TapRequest::point(PointQ16::from_norm(0.90, 0.50).unwrap()),
            &optics,
            &mut backend,
        )
        .unwrap();
    assert!(!out_d.in_pdaf_zone);
    assert!(
        !out_d.cross_zone.is_empty() && out_d.cross_zone.len() <= MAX_CROSS_ZONE_ANCHORS,
        "genuine contiguous bounded subject bridge must emit CrossZoneLink"
    );
    for a in out_d.cross_zone.as_slice() {
        assert_eq!(a.kind, CrossZoneKind::ContiguousSurface);
        assert!(pdaf.contains_point(a.center));
        assert!(
            (0.30..=0.58).contains(&a.same_object_conf()),
            "expected conservative contiguous-surface conf in [0.30, 0.58], got {:.3}",
            a.same_object_conf()
        );
    }

    // Case E: `SemanticTap` on an outer-zone portrait `(0.87, 0.36)` whose attached torso extends
    // into `pdaf_rect` (`[0.71..0.98]`) -> emits high-confidence `SameBodyTorso` links!
    let mut outer_person = vec![0u8; w * h * 3];
    fill_rect(&mut outer_person, 0.0, 0.0, 1.0, 1.0, [40, 48, 60]);
    draw_portrait(
        &mut outer_person,
        (w, h),
        [0.87, 0.36, 0.15, 0.20],
        [48, 116, 172],
    );
    let out_e = tr_b
        .select_tap(
            &FrameView::from_rgb(&outer_person, w, h).unwrap(),
            TapRequest::point(PointQ16::from_norm(0.87, 0.35).unwrap()),
            &optics,
            &mut backend,
        )
        .unwrap();
    assert_eq!(out_e.tap_regime, TapRegime::SemanticTap);
    assert!(!out_e.in_pdaf_zone);
    assert!(
        out_e
            .cross_zone
            .as_slice()
            .iter()
            .any(|a| a.kind == CrossZoneKind::SameBodyTorso && a.same_object_conf() >= 0.55),
        "SemanticTap outer portrait must emit SameBodyTorso cross-zone link, got {:?}",
        out_e.cross_zone.as_slice()
    );
}

// ============================================================================
// Box-tap 3-regime classification, Luma/YCbCr & CDAF-only optics, coast-timeout
// tap ownership, direct re-tap from Lost, and compact zero-heap SRAM footprint
// ============================================================================

#[test]
fn box_tap_luma_cdaf_timeout_ownership_and_compact_sram_invariants() {
    // 1. Exact compact stack footprint (`SubjectTracker` is 100% zero-heap, architecture-invariant).
    let sram = SubjectTracker::state_sram_bytes();
    assert_eq!(sram, core::mem::size_of::<SubjectTracker>() as u32);
    assert!(
        sram <= 2_048,
        "SubjectTracker state footprint {sram} B exceeded 2 KiB embedded cap"
    );

    let (w, h) = (128usize, 96usize);
    let cdaf_optics = TrackerOptics::from_mm(40.0, 23.5, 15.6, None).unwrap();
    let mut backend = ClassicalMaskBackend::new();
    let mut tracker = SubjectTracker::new(TrackerConfig {
        max_coast_ms: 200,
        ..every_frame_cfg()
    })
    .unwrap();

    // 2. `TapRequest::from_box` on noisy `LumaU8` flat wall -> `SpotTap`, 0 drift, 0 scale delta,
    //    0 cross-zone anchors on CDAF-only profile.
    let mut rng = SplitMix64(0xB071_0001);
    let mut luma = vec![132u8; w * h];
    let box_req = TapRequest::from_box(RectQ16::from_norm(0.32, 0.34, 0.52, 0.56).unwrap());
    let b0 = tracker
        .select_tap(
            &FrameView::from_luma(&luma, w, h).unwrap(),
            box_req,
            &cdaf_optics,
            &mut backend,
        )
        .unwrap();
    assert_eq!(b0.tap_regime, TapRegime::SpotTap);
    assert!(!b0.in_pdaf_zone && b0.cross_zone.is_empty());
    for _ in 0..180 {
        for p in &mut luma {
            *p = (132i16 + rng.noise_lsb(3.5)).clamp(0, 255) as u8;
        }
        let o = tracker
            .step(
                &FrameView::from_luma(&luma, w, h).unwrap(),
                &cdaf_optics,
                GyroSample::stationary(DT_60HZ_US),
                &mut backend,
            )
            .unwrap();
        assert_eq!(o.tap_regime, TapRegime::SpotTap);
        assert_eq!(o.target_box, b0.target_box);
        assert_eq!(o.velocity_q16_per_s, [0, 0]);
    }

    // 3. `TapRequest::from_box` tightly framing a face -> `SemanticTap` + active `SizeDistancePrior`;
    //    permanent occlusion beyond `max_coast_ms` (200 ms) drops to `Lost` WITHOUT ever letting a
    //    visible 64k distractor face hijack the user's tap!
    let optics = gr4_optics();
    let mut rgb = vec![64u8; w * h * 3];
    draw_portrait(&mut rgb, (w, h), [0.25, 0.40, 0.16, 0.22], [45, 100, 165]);
    draw_portrait(&mut rgb, (w, h), [0.72, 0.38, 0.18, 0.24], [180, 50, 55]);
    let f_left = RectQ16::from_norm(0.17, 0.29, 0.33, 0.51).unwrap();
    let f_right = RectQ16::from_norm(0.63, 0.26, 0.81, 0.50).unwrap();
    let both = [
        SubjectCandidate::new(TargetKind::Face, f_right, 64_000),
        SubjectCandidate::new(TargetKind::Face, f_left, 36_000),
    ];
    let s0 = tracker
        .select_tap_with_candidates(
            &FrameView::from_rgb(&rgb, w, h).unwrap(),
            TapRequest::from_box(RectQ16::from_norm(0.16, 0.28, 0.34, 0.52).unwrap()),
            &both,
            &optics,
            &mut backend,
        )
        .unwrap();
    assert_eq!(s0.tap_regime, TapRegime::SemanticTap);
    assert!(s0.size_prior.is_active());

    // Permanently remove tapped left person while right 64k distractor stays fully visible.
    rgb.fill(64);
    draw_portrait(&mut rgb, (w, h), [0.72, 0.38, 0.18, 0.24], [180, 50, 55]);
    let only_distractor = [SubjectCandidate::new(TargetKind::Face, f_right, 64_000)];
    let mut reached_lost = false;
    for _ in 0..45 {
        let o = tracker
            .step_with_candidates(
                &FrameView::from_rgb(&rgb, w, h).unwrap(),
                &only_distractor,
                &optics,
                GyroSample::stationary(DT_60HZ_US),
                &mut backend,
            )
            .unwrap();
        assert!(tracker.is_tap_active());
        assert_eq!(o.tap_regime, TapRegime::SemanticTap);
        if o.state == TrackState::Lost {
            reached_lost = true;
            assert_eq!(o.track_id, 0);
            assert_eq!(o.target_kind, None);
        } else {
            assert_eq!(o.state, TrackState::CoastingOccluded);
            assert_eq!(o.track_id, s0.track_id);
        }
    }
    assert!(reached_lost, "expected coast timeout into Lost");

    // 4. `reset()` also releases tap ownership cleanly.
    tracker.reset();
    assert!(!tracker.is_tap_active());
    assert_eq!(tracker.tap_regime(), TapRegime::None);
    assert!(tracker.tap_anchor_template().is_none());
}
