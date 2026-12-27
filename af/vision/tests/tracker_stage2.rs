//! Comprehensive behavioral, edge-case, and 1,200-sequence adversarial fuzz
//! tests for the camera-agnostic `#![no_std]` Stage-2 tracker (`af/vision::tracker`).

#![forbid(unsafe_code)]

use std::path::PathBuf;

use gr_af_core::profiles::ALL as ALL_PROFILES;
use gr_af_vision::afnn::kernels::{pack_dw_weights, pack_k1a_weights};
use gr_af_vision::decode::DecodeConfig;
use gr_af_vision::models::FrameSliceU8;
use gr_af_vision::person_head::PersonHeadArena;
use gr_af_vision::tracker::{
    combine_subject_obstacle_q8, compute_ray_pair, write_grmk_header_and_crc, ClassicalMaskBackend,
    CrossZoneKind, EyeKeypoint, EyeSide, FrameView, GyroSample, MaskEmbedHead, MaskEmbedOutput,
    MaskEmbedSpec, MaskTrackBackend, PixelFormat, PointQ16, RectQ16, SizeAnchorSource,
    SubjectCandidate, SubjectMaskGrid, SubjectTracker, TapRequest, TargetKind, TileMaskProjection,
    TrackState, TrackerConfig, TrackerError, TrackerOptics, EMBED_DIM, MASK_CELLS,
    MASK_HEAD_HEADER_BYTES, MASK_HEAD_MAX_SRAM_BYTES, MASK_HEAD_OUT_CH, MASK_HEAD_STEM_CIN,
    MASK_SIDE, MAX_CROSS_ZONE_ANCHORS, Q15_UNIT, Q16_ONE,
};
use gr_af_vision::weights::OwnedPersonHeadWeights;

// ============================================================================
// Deterministic synthetic scene helpers (zero external blobs)
// ============================================================================

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range_usize(&mut self, lo: usize, hi_incl: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi_incl - lo + 1)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

struct RgbCanvas {
    w: usize,
    h: usize,
    buf: Vec<u8>,
}

impl RgbCanvas {
    fn new(w: usize, h: usize, bg: [u8; 3]) -> Self {
        let mut buf = vec![0u8; w * h * 3];
        for px in buf.as_chunks_mut::<3>().0 {
            px.copy_from_slice(&bg);
        }
        Self { w, h, buf }
    }

    fn set(&mut self, x: usize, y: usize, rgb: [u8; 3]) {
        if x < self.w && y < self.h {
            let i = (y * self.w + x) * 3;
            self.buf[i..i + 3].copy_from_slice(&rgb);
        }
    }

    fn fill_rect_px(&mut self, x0: usize, y0: usize, x1: usize, y1: usize, rgb: [u8; 3]) {
        for y in y0.min(self.h)..y1.min(self.h) {
            for x in x0.min(self.w)..x1.min(self.w) {
                self.set(x, y, rgb);
            }
        }
    }

    fn fill_rect_norm(&mut self, x0: f64, y0: f64, x1: f64, y1: f64, rgb: [u8; 3]) {
        let px0 = (x0.clamp(0.0, 1.0) * self.w as f64).round() as usize;
        let py0 = (y0.clamp(0.0, 1.0) * self.h as f64).round() as usize;
        let px1 = (x1.clamp(0.0, 1.0) * self.w as f64).round() as usize;
        let py1 = (y1.clamp(0.0, 1.0) * self.h as f64).round() as usize;
        self.fill_rect_px(px0, py0, px1, py1, rgb);
    }

    /// Draws a realistic skin-toned face + two dark pupils + colored torso jacket.
    fn draw_portrait(&mut self, cx: f64, head_cy: f64, head_w: f64, head_h: f64, jacket: [u8; 3]) {
        // Torso below head.
        let tw = head_w * 2.1;
        let ty0 = head_cy + head_h * 0.48;
        let ty1 = (ty0 + head_h * 1.9).min(0.98);
        self.fill_rect_norm(cx - tw * 0.5, ty0, cx + tw * 0.5, ty1, jacket);

        // Skin-toned face with subtle natural shading (`R=212, G=162, B=132`).
        let x0 = cx - head_w * 0.5;
        let y0 = head_cy - head_h * 0.5;
        let px0 = (x0.clamp(0.0, 1.0) * self.w as f64) as usize;
        let py0 = (y0.clamp(0.0, 1.0) * self.h as f64) as usize;
        let px1 = ((x0 + head_w).clamp(0.0, 1.0) * self.w as f64) as usize;
        let py1 = ((y0 + head_h).clamp(0.0, 1.0) * self.h as f64) as usize;
        for y in py0..py1.min(self.h) {
            for x in px0..px1.min(self.w) {
                let shade = (((x + y) % 5) as i16) - 2;
                self.set(
                    x,
                    y,
                    [
                        (212 + shade) as u8,
                        (162 + shade) as u8,
                        (132 + shade) as u8,
                    ],
                );
            }
        }

        // Bilateral compact dark pupils at `y = y0 + 0.40 * head_h`, `x = cx +/- 0.21 * head_w`.
        let ey = y0 + head_h * 0.40;
        let pw = (head_w * 0.08).max(1.5 / self.w as f64);
        let ph = (head_h * 0.07).max(1.5 / self.h as f64);
        for sign in [-1.0, 1.0] {
            let ex = cx + sign * head_w * 0.21;
            self.fill_rect_norm(
                ex - pw * 0.5,
                ey - ph * 0.5,
                ex + pw * 0.5,
                ey + ph * 0.5,
                [22, 18, 18],
            );
        }
    }

    /// Draws a distinctive textured non-human object (e.g. patterned teal/amber sign/cup).
    fn draw_textured_object(&mut self, cx: f64, cy: f64, w: f64, h: f64) {
        let px0 = ((cx - w * 0.5).clamp(0.0, 1.0) * self.w as f64).round() as usize;
        let py0 = ((cy - h * 0.5).clamp(0.0, 1.0) * self.h as f64).round() as usize;
        let px1 = ((cx + w * 0.5).clamp(0.0, 1.0) * self.w as f64).round() as usize;
        let py1 = ((cy + h * 0.5).clamp(0.0, 1.0) * self.h as f64).round() as usize;
        let span_x = (px1.saturating_sub(px0)).max(1);
        let span_y = (py1.saturating_sub(py0)).max(1);
        for y in py0..py1.min(self.h) {
            for x in px0..px1.min(self.w) {
                let u = ((x - px0) * 8) / span_x;
                let v = ((y - py0) * 8) / span_y;
                // Coherent teal base with mild oriented diagonal shading.
                let wave = (((u * 2 + v) % 4) as i16) * 8 - 12;
                self.set(
                    x,
                    y,
                    [
                        (44 + wave).clamp(0, 255) as u8,
                        (168 + wave).clamp(0, 255) as u8,
                        (156 + wave).clamp(0, 255) as u8,
                    ],
                );
            }
        }
    }

    fn view(&self) -> FrameView<'_> {
        FrameView::from_rgb(&self.buf, self.w, self.h).expect("valid RGB canvas")
    }
}

fn align8(n: usize) -> usize {
    (n + 7) & !7
}

/// Builds a deterministic, valid, CRC-32-verified signed-`s8` (`zp = 0`) `GRMK v1` container.
fn build_synthetic_grmk(spec: MaskEmbedSpec, seed: u64) -> Vec<u8> {
    let total = spec.container_bytes().expect("valid spec");
    let mut buf = vec![0u8; total];
    let mut rng = SplitMix64(seed);
    let c = spec.channels as usize;
    let mut cur = MASK_HEAD_HEADER_BYTES;

    let write_conv = |buf: &mut [u8],
                      cur: &mut usize,
                      rng: &mut SplitMix64,
                      c_out: usize,
                      k_or_kk: usize,
                      is_dw: bool| {
        let w_len = c_out * k_or_kk;
        let mut raw_w = vec![0i8; w_len];
        for v in &mut raw_w {
            *v = ((rng.next_u64() % 65) as i32 - 32) as i8;
        }
        let mut packed = vec![0i8; w_len];
        if is_dw {
            pack_dw_weights(&raw_w, &mut packed, c_out, 3).expect("pack dw");
        } else {
            pack_k1a_weights(&raw_w, &mut packed, c_out, k_or_kk).expect("pack k1a");
        }
        for (i, &w) in packed.iter().enumerate() {
            buf[*cur + i] = w as u8;
        }
        *cur += align8(w_len);
        for ch in 0..c_out {
            let bias: i32 = ((rng.next_u64() % 513) as i32) - 256;
            let mult: i32 = 0x5000_0000;
            let shift: i32 = -6;
            buf[*cur + ch * 4..*cur + ch * 4 + 4].copy_from_slice(&bias.to_le_bytes());
            buf[*cur + c_out * 4 + ch * 4..*cur + c_out * 4 + ch * 4 + 4]
                .copy_from_slice(&mult.to_le_bytes());
            buf[*cur + c_out * 8 + ch * 4..*cur + c_out * 8 + ch * 4 + 4]
                .copy_from_slice(&shift.to_le_bytes());
        }
        *cur += align8(c_out * 12);
    };

    // Stem K1a(16 -> C)
    write_conv(&mut buf, &mut cur, &mut rng, c, MASK_HEAD_STEM_CIN, false);
    // Residual DW3x3 + PW1x1 blocks
    for _ in 0..spec.num_blocks {
        write_conv(&mut buf, &mut cur, &mut rng, c, 9, true);
        write_conv(&mut buf, &mut cur, &mut rng, c, c, false);
    }
    // Spatial 16x16x4 dual-mask + L/R eye head (bias subject positive, obstacle moderately negative).
    let mask_rq_off = cur + align8(c * MASK_HEAD_OUT_CH);
    write_conv(&mut buf, &mut cur, &mut rng, MASK_HEAD_OUT_CH, c, false);
    let mask_biases = [1_800i32, -1_600i32, 900i32, 700i32];
    for (ch, &b) in mask_biases.iter().enumerate() {
        buf[mask_rq_off + ch * 4..mask_rq_off + ch * 4 + 4].copy_from_slice(&b.to_le_bytes());
    }
    // U5a re-ID embedding head (EMBED_DIM x C) + bias[EMBED_DIM].
    let ew_len = EMBED_DIM * c;
    for i in 0..ew_len {
        let w = ((rng.next_u64() % 81) as i32 - 40) as i8;
        buf[cur + i] = w as u8;
    }
    cur += align8(ew_len);
    for k in 0..EMBED_DIM {
        let b = ((rng.next_u64() % 257) as i32) - 128;
        buf[cur + k * 4..cur + k * 4 + 4].copy_from_slice(&b.to_le_bytes());
    }
    cur += align8(EMBED_DIM * 4);
    assert_eq!(cur, total);

    write_grmk_header_and_crc(&mut buf, spec).expect("write header & crc");
    buf
}

fn apsc_optics(focal_mm: f64, pdaf: Option<RectQ16>) -> TrackerOptics {
    TrackerOptics::from_mm(focal_mm, 23.5, 15.6, pdaf).expect("valid APS-C optics")
}

fn inner_63_pdaf() -> RectQ16 {
    // 0.794 * 0.794 = 0.630 (63% inner area, outer 37% phase-blind).
    RectQ16::from_norm(0.103, 0.103, 0.897, 0.897).expect("inner 63% rect")
}

fn inner_center_pdaf() -> RectQ16 {
    // Common horizontal-limited phase coverage [0.18, 0.12, 0.82, 0.88] (~49% area).
    RectQ16::from_norm(0.18, 0.12, 0.82, 0.88).expect("inner center rect")
}

fn every_frame_cfg() -> TrackerConfig {
    TrackerConfig {
        detect_interval_us: 0,
        event_gated_skip: false,
        ..TrackerConfig::DEFAULT
    }
}

// ============================================================================
// 1. Fail-closed boundary validation & degenerate 1px / NaN / zero inputs
// ============================================================================

#[test]
fn fail_closed_validation_malformed_zero_nan_edge_and_1px() {
    // Config validation.
    assert!(matches!(
        SubjectTracker::new(TrackerConfig {
            core_mhz: 0,
            ..TrackerConfig::DEFAULT
        }),
        Err(TrackerError::InvalidConfig(_))
    ));
    assert!(matches!(
        SubjectTracker::new(TrackerConfig {
            max_coast_ms: 90_000,
            ..TrackerConfig::DEFAULT
        }),
        Err(TrackerError::InvalidConfig(_))
    ));
    assert!(matches!(
        SubjectTracker::new(TrackerConfig {
            eye_switch_hold_ticks: 0,
            ..TrackerConfig::DEFAULT
        }),
        Err(TrackerError::InvalidConfig(_))
    ));
    assert!(matches!(
        SubjectTracker::new(TrackerConfig {
            template_ema_q8: 257,
            ..TrackerConfig::DEFAULT
        }),
        Err(TrackerError::InvalidConfig(_))
    ));
    assert!(matches!(
        SubjectTracker::new(TrackerConfig {
            occlusion_sim_thr_q15: 20_000,
            reacquire_sim_thr_q15: 15_000,
            ..TrackerConfig::DEFAULT
        }),
        Err(TrackerError::InvalidConfig(_))
    ));
    assert!(matches!(
        SubjectTracker::new(TrackerConfig {
            whip_pan_speed_urad_s: 0,
            ..TrackerConfig::DEFAULT
        }),
        Err(TrackerError::InvalidConfig(_))
    ));
    assert!(matches!(
        SubjectTracker::new(TrackerConfig {
            isa_cycle_permille: 0,
            ..TrackerConfig::DEFAULT
        }),
        Err(TrackerError::InvalidConfig(_))
    ));

    // Optics, rect, point, and gyro NaN/Inf/zero validation.
    for bad in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.0,
        -18.0,
        0.1,
        5000.0,
    ] {
        assert!(TrackerOptics::from_mm(bad, 23.5, 15.6, None).is_err());
    }
    for bad in [f64::NAN, f64::INFINITY, 0.0, -1.0, 500.0] {
        assert!(TrackerOptics::from_mm(28.0, bad, 15.6, None).is_err());
        assert!(TrackerOptics::from_mm(28.0, 23.5, bad, None).is_err());
    }
    assert!(TrackerOptics::from_mm(28.0, 23.5, 15.6, Some(RectQ16::EMPTY)).is_err());
    assert!(apsc_optics(28.0, None).with_pdaf_grid(0, 8).is_err());
    assert!(apsc_optics(28.0, None).with_pdaf_grid(8, 17).is_err());
    assert!(apsc_optics(28.0, None).with_aperture(f64::NAN).is_err());
    assert!(apsc_optics(28.0, None).with_aperture(0.0).is_err());
    assert!(apsc_optics(28.0, None).with_aperture(-2.8).is_err());

    assert!(RectQ16::from_norm(f64::NAN, 0.0, 1.0, 1.0).is_err());
    assert!(RectQ16::from_norm(0.5, 0.2, 0.5, 0.8).is_err());
    assert!(RectQ16::from_norm(0.6, 0.2, 0.4, 0.8).is_err());
    assert!(RectQ16::from_norm(-0.01, 0.0, 0.5, 0.5).is_err());
    assert!(RectQ16::from_norm(0.0, 0.0, 1.01, 0.5).is_err());
    // Sub-LSB positive normalized boxes at 0.0, 0.5, and 1.0 all produce valid >= 1-unit rects.
    assert!(RectQ16::from_norm(0.0, 0.0, 1e-9, 1e-9).unwrap().is_valid());
    assert!(RectQ16::from_norm(0.5, 0.5, 0.5 + 1e-9, 0.5 + 1e-9)
        .unwrap()
        .is_valid());
    assert!(RectQ16::from_norm(1.0 - 1e-9, 1.0 - 1e-9, 1.0, 1.0)
        .unwrap()
        .is_valid());
    assert!(PointQ16::from_norm(f64::NAN, 0.5).is_err());
    assert!(PointQ16::from_norm(1.1, 0.5).is_err());

    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            GyroSample::from_rad_s(bad, 0.0, 0.0, 16_667),
            Err(TrackerError::NonFiniteInput)
        );
        assert_eq!(
            GyroSample::from_rad_s(0.0, bad, 0.0, 16_667),
            Err(TrackerError::NonFiniteInput)
        );
        assert_eq!(
            GyroSample::from_rad_s(0.0, 0.0, bad, 16_667),
            Err(TrackerError::NonFiniteInput)
        );
    }
    assert!(GyroSample {
        omega_yaw_urad_s: i64::MAX,
        ..GyroSample::default()
    }
    .validate()
    .is_err());

    // Frame validation.
    assert!(FrameView::from_luma(&[], 0, 0).is_err());
    assert!(FrameView::from_rgb(&[0u8; 10], 0, 4).is_err());
    assert!(FrameView::from_rgb(&[0u8; 10], 4, 0).is_err());
    assert!(FrameView::from_rgb(&[0u8; 11], 2, 2).is_err());
    assert!(FrameView::from_luma(&[0u8; 1], 70_000, 1).is_err());
    assert!(FrameView::from_strided(&[0u8; 16], 4, 2, 3, PixelFormat::LumaU8).is_err());
    assert!(FrameView::from_frame_slice(
        FrameSliceU8 {
            data: &[0u8; 4],
            h: 2,
            w: 2,
            c: 1,
        },
        PixelFormat::RgbU8
    )
    .is_err());

    // Degenerate 1x1, 1x257, 257x1 frames, 1-unit Q16 boxes, dt_us=0 and dt_us=u32::MAX: 0 panics.
    let mut tracker = SubjectTracker::new(every_frame_cfg()).unwrap();
    let mut backend = ClassicalMaskBackend::new();
    let optics = apsc_optics(18.3, Some(RectQ16::new(0, 0, 1, 1).unwrap()));

    for (w, h, fill) in [
        (1, 1, 0u8),
        (1, 1, 128),
        (1, 1, 255),
        (1, 257, 90),
        (257, 1, 200),
    ] {
        let luma = vec![fill; w * h];
        let fv = FrameView::from_luma(&luma, w, h).unwrap();
        let o1 = tracker
            .step(&fv, &optics, GyroSample::stationary(0), &mut backend)
            .unwrap();
        assert!(o1.cost.latency_ms.is_finite());
        let o2 = tracker
            .select_tap(
                &fv,
                TapRequest::from_box(RectQ16::new(65_534, 65_534, 65_535, 65_535).unwrap()),
                &optics,
                &mut backend,
            )
            .unwrap();
        assert_eq!(o2.state, TrackState::Locked);
        assert!(o2.track_id >= 1);
        assert!(!o2.size_prior.is_active());
        let o3 = tracker
            .step(&fv, &optics, GyroSample::stationary(u32::MAX), &mut backend)
            .unwrap();
        assert!(o3.cost.latency_ms.is_finite());
        assert!(o3.reframe_cosine().is_finite());
        let mut proj = TileMaskProjection::default();
        o2.mask
            .project_to_full_frame_tiles(16, 16, &mut proj)
            .unwrap();
        o2.mask.project_to_roi_tiles(1, 1, &mut proj).unwrap();
        tracker.reset();
    }
}

#[test]
fn mask_embed_head_fail_closed_and_s8_contract() {
    // 1. Valid NANO (~42 KiB total SRAM) and STANDARD_512K (~610 KiB SRAM, inside 0.5-5 MiB).
    let nano_bytes = build_synthetic_grmk(MaskEmbedSpec::NANO, 0xA7_0001);
    let nano = MaskEmbedHead::from_bytes(&nano_bytes, MASK_HEAD_MAX_SRAM_BYTES).unwrap();
    assert!(nano.sram_bytes() < 64 * 1024);
    assert!(nano.active_macs() > 0);

    let std_bytes = build_synthetic_grmk(MaskEmbedSpec::STANDARD_512K, 0xA7_0002);
    let std_head = MaskEmbedHead::from_bytes(&std_bytes, MASK_HEAD_MAX_SRAM_BYTES).unwrap();
    assert!(
        std_head.sram_bytes() >= 512 * 1024 && std_head.sram_bytes() <= MASK_HEAD_MAX_SRAM_BYTES,
        "expected 0.5..=5 MiB SRAM, got {} B",
        std_head.sram_bytes()
    );

    // 2. Fail-closed container rejection matrix.
    assert_eq!(
        MaskEmbedHead::from_bytes(&[], MASK_HEAD_MAX_SRAM_BYTES).unwrap_err(),
        TrackerError::MaskHeadTruncated {
            needed: MASK_HEAD_HEADER_BYTES,
            actual: 0,
        }
    );
    assert!(matches!(
        MaskEmbedHead::from_bytes(
            &nano_bytes[..nano_bytes.len() - 8],
            MASK_HEAD_MAX_SRAM_BYTES
        ),
        Err(TrackerError::MaskHeadLengthMismatch { .. })
    ));
    let mut extended = nano_bytes.clone();
    extended.extend_from_slice(&[0u8; 8]);
    assert!(matches!(
        MaskEmbedHead::from_bytes(&extended, MASK_HEAD_MAX_SRAM_BYTES),
        Err(TrackerError::MaskHeadLengthMismatch { .. })
    ));
    assert!(matches!(
        MaskEmbedHead::from_bytes(&nano_bytes, 0),
        Err(TrackerError::MaskHeadSramExceeded { .. })
    ));
    assert!(matches!(
        MaskEmbedHead::from_bytes(&nano_bytes, MASK_HEAD_MAX_SRAM_BYTES + 1),
        Err(TrackerError::MaskHeadSramExceeded { .. })
    ));
    assert!(matches!(
        MaskEmbedHead::from_bytes(&nano_bytes, nano.sram_bytes() - 1),
        Err(TrackerError::MaskHeadSramExceeded { .. })
    ));

    // Bad magic, version, flags, non-zero zero-point, reserved bytes, CRC bit flip.
    let mut bad = nano_bytes.clone();
    bad[0] ^= 0xFF;
    assert_eq!(
        MaskEmbedHead::from_bytes(&bad, MASK_HEAD_MAX_SRAM_BYTES).unwrap_err(),
        TrackerError::BadMaskHeadMagic
    );
    let mut bad = nano_bytes.clone();
    bad[4] = 2;
    assert_eq!(
        MaskEmbedHead::from_bytes(&bad, MASK_HEAD_MAX_SRAM_BYTES).unwrap_err(),
        TrackerError::UnsupportedMaskHeadVersion(2)
    );
    let mut bad = nano_bytes.clone();
    bad[6] = 0x80;
    assert!(matches!(
        MaskEmbedHead::from_bytes(&bad, MASK_HEAD_MAX_SRAM_BYTES),
        Err(TrackerError::InvalidMaskHead(_))
    ));
    let mut bad = nano_bytes.clone();
    bad[11] = 128; // forbidden non-zero zp
    assert!(matches!(
        MaskEmbedHead::from_bytes(&bad, MASK_HEAD_MAX_SRAM_BYTES),
        Err(TrackerError::InvalidMaskHead(_))
    ));
    let mut bad = nano_bytes.clone();
    bad[28] = 1; // non-zero reserved
    assert!(matches!(
        MaskEmbedHead::from_bytes(&bad, MASK_HEAD_MAX_SRAM_BYTES),
        Err(TrackerError::InvalidMaskHead(_))
    ));
    let mut bad = nano_bytes.clone();
    bad[MASK_HEAD_HEADER_BYTES + 5] ^= 0x01; // payload bit flip
    assert!(matches!(
        MaskEmbedHead::from_bytes(&bad, MASK_HEAD_MAX_SRAM_BYTES),
        Err(TrackerError::MaskHeadCrcMismatch { .. })
    ));
    // Forbidden -128 symmetric-s8 weight even with recomputed valid CRC.
    let mut bad_w = nano_bytes.clone();
    bad_w[MASK_HEAD_HEADER_BYTES] = (-128i8) as u8;
    write_grmk_header_and_crc(&mut bad_w, MaskEmbedSpec::NANO).unwrap();
    assert!(matches!(
        MaskEmbedHead::from_bytes(&bad_w, MASK_HEAD_MAX_SRAM_BYTES),
        Err(TrackerError::InvalidMaskHead(_))
    ));
    // Out-of-range requant shift (+20) even with recomputed valid CRC.
    let mut bad_sh = nano_bytes.clone();
    let stem_rq = MASK_HEAD_HEADER_BYTES + align8(MASK_HEAD_STEM_CIN * 32);
    bad_sh[stem_rq + 32 * 8..stem_rq + 32 * 8 + 4].copy_from_slice(&20i32.to_le_bytes());
    write_grmk_header_and_crc(&mut bad_sh, MaskEmbedSpec::NANO).unwrap();
    assert!(matches!(
        MaskEmbedHead::from_bytes(&bad_sh, MASK_HEAD_MAX_SRAM_BYTES),
        Err(TrackerError::InvalidMaskHead(_))
    ));

    // Undersized scratch rejected cleanly.
    let mut tiny_scratch = [0i8; 16];
    let canvas = RgbCanvas::new(96, 72, [60, 70, 80]);
    let mut out = MaskEmbedOutput::EMPTY;
    assert!(matches!(
        nano.infer(
            &canvas.view(),
            RectQ16::from_norm(0.2, 0.2, 0.8, 0.8).unwrap(),
            None,
            &mut tiny_scratch,
            &mut out,
        ),
        Err(TrackerError::ScratchTooSmall { .. })
    ));

    // Full execution + plug-in into SubjectTracker via ClassicalMaskBackend::with_mask_head.
    let mut portrait = RgbCanvas::new(160, 120, [50, 65, 80]);
    portrait.draw_portrait(0.5, 0.38, 0.22, 0.28, [45, 85, 150]);
    let mut scratch = vec![0i8; nano.scratch_len()];
    let roi = RectQ16::from_norm(0.38, 0.22, 0.62, 0.54).unwrap();
    let work = nano
        .infer(&portrait.view(), roi, None, &mut scratch, &mut out)
        .unwrap();
    assert_eq!(work.active_macs, nano.active_macs());
    assert!(out.template.valid);
    let norm_sq: i32 = out
        .template
        .embed_q7
        .iter()
        .map(|&v| i32::from(v) * i32::from(v))
        .sum();
    let norm = (norm_sq as f64).sqrt();
    assert!(
        (120.0..=134.0).contains(&norm),
        "expected unit Q7 norm ~127, got {norm:.2}"
    );
    for i in 0..MASK_CELLS {
        assert!(out.mask.effective_at(i / 16, i % 16) <= out.mask.subject_weight[i]);
    }

    let mut backend = ClassicalMaskBackend::new()
        .with_mask_head(nano, &mut scratch)
        .unwrap();
    let mut tracker = SubjectTracker::new(every_frame_cfg()).unwrap();
    let step = tracker
        .step(
            &portrait.view(),
            &apsc_optics(18.3, Some(inner_63_pdaf())),
            GyroSample::stationary(16_667),
            &mut backend,
        )
        .unwrap();
    assert_eq!(step.state, TrackState::Locked);
    assert!(step.cost.active_macs >= nano.active_macs());
    assert!(step.cost.sram_bytes >= nano.sram_bytes() as u32);
    assert!(step.cost.latency_ms > 0.0 && step.cost.energy_uj > 0.0);
}

// ============================================================================
// 2. Hierarchical priority cascade, sticky L/R eye hysteresis & PersonHead Q7
// ============================================================================

#[test]
fn hierarchical_priority_eye_face_head_person_and_sticky_eye_hysteresis() {
    let mut canvas = RgbCanvas::new(192, 144, [55, 62, 72]);
    // Near subject centered-left (head 0.20x0.26) + distant subject right (head 0.09x0.12).
    canvas.draw_portrait(0.44, 0.36, 0.20, 0.26, [40, 90, 155]);
    canvas.draw_portrait(0.78, 0.42, 0.09, 0.12, [140, 60, 70]);
    let fv = canvas.view();
    let optics = apsc_optics(18.3, Some(inner_63_pdaf()));

    let mut backend = ClassicalMaskBackend::new().with_eye_refinement(false);
    let mut tracker = SubjectTracker::new(every_frame_cfg()).unwrap();

    let person_near = SubjectCandidate::new(
        TargetKind::Person,
        RectQ16::from_norm(0.24, 0.22, 0.64, 0.92).unwrap(),
        52_000,
    );
    let person_far = SubjectCandidate::new(
        TargetKind::Person,
        RectQ16::from_norm(0.68, 0.35, 0.88, 0.78).unwrap(),
        58_000,
    );
    let head_near = SubjectCandidate::new(
        TargetKind::Head,
        RectQ16::from_norm(0.34, 0.23, 0.54, 0.49).unwrap(),
        49_000,
    );
    let face_near = SubjectCandidate::new(
        TargetKind::Face,
        RectQ16::from_norm(0.35, 0.25, 0.53, 0.48).unwrap(),
        48_000,
    );
    let face_far = SubjectCandidate::new(
        TargetKind::Face,
        RectQ16::from_norm(0.735, 0.36, 0.825, 0.48).unwrap(),
        60_000,
    );
    let make_eyes = |l_score: u16, r_score: u16, l_w: f64, r_w: f64| -> SubjectCandidate {
        let mut fc = face_near;
        fc.left_eye = Some(EyeKeypoint {
            side: EyeSide::Left,
            center: PointQ16::from_norm(0.40, 0.33).unwrap(),
            bbox: RectQ16::from_norm(0.40 - l_w * 0.5, 0.31, 0.40 + l_w * 0.5, 0.35).unwrap(),
            score_q16: l_score,
        });
        fc.right_eye = Some(EyeKeypoint {
            side: EyeSide::Right,
            center: PointQ16::from_norm(0.48, 0.33).unwrap(),
            bbox: RectQ16::from_norm(0.48 - r_w * 0.5, 0.31, 0.48 + r_w * 0.5, 0.35).unwrap(),
            score_q16: r_score,
        });
        fc
    };

    // (a) Person-only -> picks nearest Person (larger angular size over higher-score far person).
    let o_p = tracker
        .step_with_candidates(
            &fv,
            &[person_far, person_near],
            &optics,
            GyroSample::stationary(16_667),
            &mut backend,
        )
        .unwrap();
    assert_eq!(o_p.target_kind, Some(TargetKind::Person));
    assert!((o_p.anchor.to_norm_f64()[0] - 0.44).abs() < 0.05);

    // (b) Person + Head -> strictly prefers Head.
    tracker.reset();
    let o_h = tracker
        .step_with_candidates(
            &fv,
            &[person_near, person_far, head_near],
            &optics,
            GyroSample::stationary(16_667),
            &mut backend,
        )
        .unwrap();
    assert_eq!(o_h.target_kind, Some(TargetKind::Head));
    assert!(
        o_h.person_box.is_some(),
        "head must auto-link to enclosing person box"
    );

    // (c) Person + Head + Face (near & far) -> strictly prefers nearest Face.
    tracker.reset();
    let o_f = tracker
        .step_with_candidates(
            &fv,
            &[person_near, head_near, face_far, face_near],
            &optics,
            GyroSample::stationary(16_667),
            &mut backend,
        )
        .unwrap();
    assert_eq!(o_f.target_kind, Some(TargetKind::Face));
    assert!((o_f.anchor.to_norm_f64()[0] - 0.44).abs() < 0.05);

    // (d) Full cascade -> strictly prefers nearer Left Eye (slightly larger apparent eye box).
    tracker.reset();
    let face_with_eyes = make_eyes(52_000, 50_000, 0.052, 0.044);
    let o_e = tracker
        .step_with_candidates(
            &fv,
            &[person_near, head_near, face_far, face_with_eyes],
            &optics,
            GyroSample::stationary(16_667),
            &mut backend,
        )
        .unwrap();
    assert_eq!(o_e.state, TrackState::Locked);
    assert_eq!(o_e.target_kind, Some(TargetKind::Eye(EyeSide::Left)));
    let id0 = o_e.track_id;
    assert!(id0 >= 1);

    // (e) Sticky eye hysteresis: small right-eye advantage (< 0.12 hyst) across 8 ticks NEVER switches.
    let mild_right = make_eyes(48_000, 52_500, 0.046, 0.047);
    for _ in 0..8 {
        let out = tracker
            .step_with_candidates(
                &fv,
                &[person_near, mild_right],
                &optics,
                GyroSample::stationary(16_667),
                &mut backend,
            )
            .unwrap();
        assert_eq!(out.track_id, id0);
        assert_eq!(out.target_kind, Some(TargetKind::Eye(EyeSide::Left)));
    }

    // Transient 2-tick spike (< 3 hold ticks) also holds Left Eye, then 3 consecutive strong ticks
    // switch cleanly to Right Eye while preserving the SAME track_id.
    let strong_right = make_eyes(32_000, 60_000, 0.036, 0.058);
    for tick in 0..2 {
        let out = tracker
            .step_with_candidates(
                &fv,
                &[person_near, strong_right],
                &optics,
                GyroSample::stationary(16_667),
                &mut backend,
            )
            .unwrap();
        assert_eq!(out.track_id, id0);
        assert_eq!(
            out.target_kind,
            Some(TargetKind::Eye(EyeSide::Left)),
            "switched prematurely on tick {tick}"
        );
    }
    let switched = tracker
        .step_with_candidates(
            &fv,
            &[person_near, strong_right],
            &optics,
            GyroSample::stationary(16_667),
            &mut backend,
        )
        .unwrap();
    assert_eq!(switched.track_id, id0);
    assert_eq!(switched.target_kind, Some(TargetKind::Eye(EyeSide::Right)));

    // (f) Graceful head-turn fallback Eye -> Head -> Person -> Eye preserving the same track_id.
    let fb_head = tracker
        .step_with_candidates(
            &fv,
            &[person_near, head_near],
            &optics,
            GyroSample::stationary(16_667),
            &mut backend,
        )
        .unwrap();
    assert_eq!(fb_head.track_id, id0);
    assert_eq!(fb_head.target_kind, Some(TargetKind::Head));

    let fb_person = tracker
        .step_with_candidates(
            &fv,
            &[person_near],
            &optics,
            GyroSample::stationary(16_667),
            &mut backend,
        )
        .unwrap();
    assert_eq!(fb_person.track_id, id0);
    assert_eq!(fb_person.target_kind, Some(TargetKind::Person));

    let back_eye = tracker
        .step_with_candidates(
            &fv,
            &[person_near, face_with_eyes],
            &optics,
            GyroSample::stationary(16_667),
            &mut backend,
        )
        .unwrap();
    assert_eq!(back_eye.track_id, id0);
    assert!(matches!(back_eye.target_kind, Some(TargetKind::Eye(_))));

    // (g) Zero-blob out-of-the-box automatic acquisition promotes straight to Eye on portrait.
    let mut auto_backend = ClassicalMaskBackend::new();
    let mut auto_tracker = SubjectTracker::new(every_frame_cfg()).unwrap();
    let auto_out = auto_tracker
        .step(
            &fv,
            &optics,
            GyroSample::stationary(16_667),
            &mut auto_backend,
        )
        .unwrap();
    assert_eq!(auto_out.state, TrackState::Locked);
    assert!(matches!(auto_out.target_kind, Some(TargetKind::Eye(_))));
    assert!(auto_out.person_box.is_some());
    assert!(
        auto_out.cost.latency_ms < 1.5,
        "classical auto backend must be < 1.5 ms @ 800 MHz, got {:.3} ms",
        auto_out.cost.latency_ms
    );
}

#[test]
fn person_head_nano_q7_integration_with_tracker() {
    let q7_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("weights/person_head_nano_v1.q7");
    let raw = std::fs::read(&q7_path).expect("read self-trained person_head_nano_v1.q7");
    let mut owned = OwnedPersonHeadWeights::new();
    owned.load_from_q7_bytes(&raw).expect("parse GRPHQ7");
    let borrow = owned.as_weights();
    let validated = borrow.validate().expect("validate PersonHead-Nano");
    let mut arena = PersonHeadArena::new();

    let mut canvas = RgbCanvas::new(160, 120, [70, 80, 92]);
    canvas.draw_portrait(0.50, 0.36, 0.22, 0.28, [36, 68, 124]);

    let mut backend =
        ClassicalMaskBackend::new().with_person_head(validated, &mut arena, DecodeConfig::DEFAULT);
    let mut tracker = SubjectTracker::new(TrackerConfig::DEFAULT).unwrap();
    let optics = TrackerOptics::from_camera_profile(ALL_PROFILES[0]).unwrap();
    let out = tracker
        .step(
            &canvas.view(),
            &optics,
            GyroSample::stationary(16_667),
            &mut backend,
        )
        .unwrap();
    assert!(out.ran_detection);
    assert_eq!(
        out.cost.active_macs,
        gr_af_vision::person_head::total_macs()
    );
    assert!(out.cost.sram_bytes > 150_000);
    // Subsequent 60 Hz frame uses < 0.05 ms gyro propagation without re-invoking PersonHead.
    let fast = tracker
        .step(
            &canvas.view(),
            &optics,
            GyroSample::stationary(16_667),
            &mut backend,
        )
        .unwrap();
    assert!(!fast.ran_detection);
    assert_eq!(fast.cost.active_macs, 0);
    assert!(fast.cost.latency_ms < 0.05);
}

// ============================================================================
// 3. Dual mask obstacle exclusion: periodic fence bars, glasses rims, bg bleed
// ============================================================================

#[test]
fn periodic_fence_glasses_rims_and_border_bleed_receive_high_obstacle_ignore() {
    // (a) Face behind high-contrast periodic vertical fence bars.
    let mut fence_scene = RgbCanvas::new(256, 192, [45, 55, 65]);
    fence_scene.draw_portrait(0.50, 0.42, 0.32, 0.42, [40, 80, 130]);
    let face_roi = RectQ16::from_norm(0.34, 0.21, 0.66, 0.63).unwrap();
    // Draw 3 periodic dark-metallic vertical fence bars crossing the face (cols 3, 8, 12 of 16).
    let bar_cols = [3usize, 8, 12];
    for &bc in &bar_cols {
        let fx0 = 0.34 + 0.32 * (bc as f64 + 0.1) / 16.0;
        let fx1 = 0.34 + 0.32 * (bc as f64 + 0.9) / 16.0;
        fence_scene.fill_rect_norm(fx0, 0.05, fx1, 0.95, [18, 22, 24]);
    }

    let mut backend = ClassicalMaskBackend::new();
    let mut fence_out = MaskEmbedOutput::EMPTY;
    backend
        .extract_mask_and_embed(
            &fence_scene.view(),
            face_roi,
            TargetKind::Face,
            None,
            &mut fence_out,
        )
        .unwrap();

    let mut bar_obs_sum = 0u32;
    let mut bar_subj_sum = 0u32;
    let mut bar_n = 0u32;
    let mut skin_obs_sum = 0u32;
    let mut skin_subj_sum = 0u32;
    let mut skin_n = 0u32;
    for r in 3..13usize {
        for &bc in &bar_cols {
            bar_obs_sum += u32::from(fence_out.mask.obstacle_at(r, bc));
            bar_subj_sum += u32::from(fence_out.mask.subject_at(r, bc));
            bar_n += 1;
        }
        for sc in [5usize, 6, 10] {
            skin_obs_sum += u32::from(fence_out.mask.obstacle_at(r, sc));
            skin_subj_sum += u32::from(fence_out.mask.subject_at(r, sc));
            skin_n += 1;
        }
    }
    let mean_bar_obs = bar_obs_sum / bar_n;
    let mean_bar_subj = bar_subj_sum / bar_n;
    let mean_skin_obs = skin_obs_sum / skin_n;
    let mean_skin_subj = skin_subj_sum / skin_n;
    assert!(
        mean_bar_obs >= 190 && mean_bar_subj <= 55,
        "fence bars must get high obstacle_ignore (>=190) & low subject_weight (<=55), got obs={mean_bar_obs}, subj={mean_bar_subj}"
    );
    assert!(
        mean_skin_subj >= 175 && mean_skin_obs <= 40,
        "clean face between bars must keep high subject_weight (>=175) & low obstacle (<=40), got subj={mean_skin_subj}, obs={mean_skin_obs}"
    );

    // (b) Eye region crossed by high-contrast eyeglass frame rims + bright specular glint.
    let mut glasses = RgbCanvas::new(256, 192, [50, 58, 66]);
    glasses.draw_portrait(0.50, 0.45, 0.40, 0.52, [50, 75, 110]);
    // Eye ROI centered on left eye `(0.416, 0.398)`.
    let eye_roi = RectQ16::from_norm(0.34, 0.32, 0.50, 0.48).unwrap();
    // Thin dark top & bottom eyeglass rim strokes across rows 2 and 13 of `eye_roi`, plus side rim.
    for &gr in &[2usize, 13] {
        let gy0 = 0.32 + 0.16 * (gr as f64 + 0.1) / 16.0;
        let gy1 = 0.32 + 0.16 * (gr as f64 + 0.9) / 16.0;
        glasses.fill_rect_norm(0.35, gy0, 0.49, gy1, [15, 15, 18]);
    }
    // Bright specular reflection on top rim.
    let sp_y0 = 0.32 + 0.16 * 2.15 / 16.0;
    let sp_y1 = 0.32 + 0.16 * 2.85 / 16.0;
    glasses.fill_rect_norm(0.39, sp_y0, 0.44, sp_y1, [252, 252, 252]);

    let mut gl_out = MaskEmbedOutput::EMPTY;
    backend
        .extract_mask_and_embed(
            &glasses.view(),
            eye_roi,
            TargetKind::Eye(EyeSide::Left),
            None,
            &mut gl_out,
        )
        .unwrap();
    let rim_obs: u32 = (3..13)
        .map(|c| {
            u32::from(gl_out.mask.obstacle_at(2, c)) + u32::from(gl_out.mask.obstacle_at(13, c))
        })
        .sum::<u32>()
        / 20;
    let rim_subj: u32 = (3..13)
        .map(|c| u32::from(gl_out.mask.subject_at(2, c)) + u32::from(gl_out.mask.subject_at(13, c)))
        .sum::<u32>()
        / 20;
    let inner_eff: u32 = (5..11)
        .flat_map(|r| (5..11).map(move |c| u32::from(gl_out.mask.effective_at(r, c))))
        .sum::<u32>()
        / 36;
    assert!(
        rim_obs >= 180 && rim_subj <= 60,
        "glasses rim must have high obstacle (>=180) & low subject (<=60), got obs={rim_obs}, subj={rim_subj}"
    );
    assert!(
        inner_eff >= 150,
        "open eye interior inside glasses must stay unmasked (>=150), got {inner_eff}"
    );

    // (c) High-contrast bright-window background border bleed inside a loose subject box.
    let mut backlit = RgbCanvas::new(192, 144, [245, 248, 252]);
    backlit.fill_rect_norm(0.38, 0.28, 0.62, 0.72, [85, 65, 55]);
    let loose_roi = RectQ16::from_norm(0.32, 0.22, 0.68, 0.78).unwrap();
    let mut bl_out = MaskEmbedOutput::EMPTY;
    backend
        .extract_mask_and_embed(
            &backlit.view(),
            loose_roi,
            TargetKind::Head,
            None,
            &mut bl_out,
        )
        .unwrap();
    let border_obs: u32 = (0..16)
        .map(|c| {
            u32::from(bl_out.mask.obstacle_at(0, c)) + u32::from(bl_out.mask.obstacle_at(15, c))
        })
        .sum::<u32>()
        / 32;
    let border_eff: u32 = (0..16)
        .map(|c| {
            u32::from(bl_out.mask.effective_at(0, c)) + u32::from(bl_out.mask.effective_at(15, c))
        })
        .sum::<u32>()
        / 32;
    let core_eff: u32 = (5..11)
        .flat_map(|r| (5..11).map(move |c| u32::from(bl_out.mask.effective_at(r, c))))
        .sum::<u32>()
        / 36;
    assert!(
        border_obs >= 165 && border_eff <= 20 && core_eff >= 200,
        "backlit border bleed not rejected: border_obs={border_obs}, border_eff={border_eff}, core_eff={core_eff}"
    );
}

// ============================================================================
// 4. Generic tap / half-press-box tracking + optical phase distance anchoring
// ============================================================================

#[test]
fn tap_and_box_to_track_generic_object_and_phase_scale_anchor() {
    let optics = apsc_optics(26.0, Some(inner_63_pdaf()));
    let mut backend = ClassicalMaskBackend::new();
    let mut tracker = SubjectTracker::new(every_frame_cfg()).unwrap();

    // Frame 0: tap point on generic non-human textured object at (0.30, 0.45).
    let make_scene = |cx: f64, cy: f64, scale: f64| -> RgbCanvas {
        let mut c = RgbCanvas::new(192, 144, [92, 78, 72]);
        // Static background clutter that must not steal the track.
        c.fill_rect_norm(0.10, 0.10, 0.22, 0.30, [210, 195, 60]);
        c.fill_rect_norm(0.72, 0.62, 0.90, 0.85, [190, 60, 80]);
        c.draw_textured_object(cx, cy, 0.14 * scale, 0.18 * scale);
        c
    };

    let f0 = make_scene(0.30, 0.45, 1.0);
    let init = tracker
        .select_tap(
            &f0.view(),
            TapRequest::point(PointQ16::from_norm(0.30, 0.45).unwrap()),
            &optics,
            &mut backend,
        )
        .unwrap();
    assert_eq!(init.state, TrackState::Locked);
    assert_eq!(init.target_kind, Some(TargetKind::GenericTap));
    let tap_id = init.track_id;
    assert!(tap_id >= 1);
    assert!(
        !init.size_prior.is_active() && init.size_prior.confidence_q16 == 0,
        "unanchored generic tap must disable size prior"
    );
    assert!(tracker.appearance_template().valid);
    assert!(tracker.appearance_template().depth_continuity_q8 > 80);

    // Move diagonally across 15 frames without any detector candidates.
    for k in 1..=15 {
        let cx = 0.30 + (k as f64) * 0.022;
        let cy = 0.45 + (k as f64) * 0.008;
        let fk = make_scene(cx, cy, 1.0);
        let out = tracker
            .step(
                &fk.view(),
                &optics,
                GyroSample::stationary(25_000),
                &mut backend,
            )
            .unwrap();
        assert_eq!(out.state, TrackState::Locked, "frame {k}");
        assert_eq!(out.track_id, tap_id, "frame {k}");
        assert_eq!(out.target_kind, Some(TargetKind::GenericTap));
        assert!(!out.size_prior.is_active());
        let [ax, ay] = out.target_box.center().to_norm_f64();
        assert!(
            (ax - cx).abs() < 0.045 && (ay - cy).abs() < 0.045,
            "frame {k}: tracked ({ax:.3}, {ay:.3}) drifted from ({cx:.3}, {cy:.3})"
        );
    }

    // Half-press explicit box mode + optical phase distance anchor -> tracks approaching distance.
    let fb0 = make_scene(0.50, 0.50, 1.0);
    let box_init = tracker
        .select_tap(
            &fb0.view(),
            TapRequest::from_box(RectQ16::from_norm(0.43, 0.41, 0.57, 0.59).unwrap()),
            &optics,
            &mut backend,
        )
        .unwrap();
    assert_eq!(box_init.track_id, tap_id + 1);
    assert!(!box_init.size_prior.is_active());

    assert!(tracker.anchor_target_distance_um(2_000_000, 60_000, &optics));
    let anchored = tracker
        .step(
            &fb0.view(),
            &optics,
            GyroSample::stationary(25_000),
            &mut backend,
        )
        .unwrap();
    assert_eq!(
        anchored.size_prior.source,
        SizeAnchorSource::PhaseAnchoredTap
    );
    assert!(anchored.size_prior.is_coarse_backup);
    assert!((anchored.size_prior.z_est_um as f64 - 2_000_000.0).abs() < 80_000.0);

    // Clear tap restores automatic `Searching` and drops old anchor.
    tracker.clear_tap();
    assert_eq!(tracker.state(), TrackState::Searching);
    assert_eq!(tracker.track_id(), 0);
}

// ============================================================================
// 5. Walking subject + 300 ms pole & passerby occlusion coasting vs. timeout
// ============================================================================

#[test]
fn walking_subject_300ms_occlusion_coasts_freezes_template_and_reacquires_same_id() {
    let optics = apsc_optics(18.3, Some(inner_63_pdaf()));
    let cfg = TrackerConfig {
        detect_interval_us: 0,
        event_gated_skip: false,
        max_coast_ms: 500,
        ..TrackerConfig::DEFAULT
    };
    let mut backend = ClassicalMaskBackend::new();
    let mut tracker = SubjectTracker::new(cfg).unwrap();

    // 50 ms frame step (20 Hz): 6 frames = exactly 300 ms occlusion (< 500 ms max_coast_ms).
    let dt_us = 50_000u32;
    let walker_x = |f: usize| -> f64 { 0.22 + (f as f64) * 0.020 };

    let render_frame = |f: usize, pole_over_walker: bool| -> RgbCanvas {
        let mut c = RgbCanvas::new(192, 144, [62, 70, 80]);
        let wx = walker_x(f);
        c.draw_textured_object(wx, 0.50, 0.12, 0.18);
        if pole_over_walker {
            // High-contrast bright orange/white vertical pole obscuring the walker.
            c.fill_rect_norm(wx - 0.08, 0.0, wx + 0.08, 1.0, [235, 110, 35]);
        }
        c
    };

    // Frame 0: lock onto walking target; Frames 1..=7: steady rightward walk.
    let f0 = render_frame(0, false);
    let init = tracker
        .select_tap(
            &f0.view(),
            TapRequest::from_box(RectQ16::from_norm(0.16, 0.41, 0.28, 0.59).unwrap()),
            &optics,
            &mut backend,
        )
        .unwrap();
    let id0 = init.track_id;
    let mut pre_occ_x = 0.0;
    for f in 1..=7 {
        let frame = render_frame(f, false);
        let out = tracker
            .step(
                &frame.view(),
                &optics,
                GyroSample::stationary(dt_us),
                &mut backend,
            )
            .unwrap();
        assert_eq!(out.state, TrackState::Locked);
        assert_eq!(out.track_id, id0);
        pre_occ_x = out.target_box.center().to_norm_f64()[0];
    }
    assert!(
        tracker.appearance_template().valid,
        "template must be valid before occlusion"
    );
    let frozen_template = *tracker.appearance_template();

    // Frames 8..=13: 6 x 50 ms = 300 ms full occlusion behind the high-contrast pole.
    let mut last_coast_x = pre_occ_x;
    for (k, f) in (8..=13).enumerate() {
        let frame = render_frame(f, true);
        let out = tracker
            .step(
                &frame.view(),
                &optics,
                GyroSample::stationary(dt_us),
                &mut backend,
            )
            .unwrap();
        assert_eq!(
            out.state,
            TrackState::CoastingOccluded,
            "must coast during 300 ms occlusion (step {k})"
        );
        assert_eq!(
            out.track_id, id0,
            "track_id must remain invariant during coast"
        );
        assert_eq!(out.occluded_ms, ((k as u32) + 1) * 50);
        assert_eq!(
            *tracker.appearance_template(),
            frozen_template,
            "AppearanceTemplate MUST stay 100% bitwise frozen during CoastingOccluded!"
        );
        assert!(
            out.mask.mean_obstacle_q8() >= 200 && out.mask.mean_subject_q8() <= 45,
            "blocked ROI must expose high obstacle_ignore so lens servo does not snap to pole"
        );
        assert!(out.cross_zone.is_empty());
        // Phase-anchoring during occlusion must be rejected.
        assert!(!tracker.anchor_target_distance_um(900_000, 60_000, &optics));
        last_coast_x = out.target_box.center().to_norm_f64()[0];
    }
    assert!(
        last_coast_x > pre_occ_x + 0.05,
        "Kalman constant-velocity filter must coast rightward across 300 ms occlusion ({pre_occ_x:.3} -> {last_coast_x:.3})"
    );

    // Frames 14..=17: walker emerges to the right of the pole -> re-acquires EXACT same track_id!
    for f in 14..=17 {
        let frame = render_frame(f, false);
        let out = tracker
            .step(
                &frame.view(),
                &optics,
                GyroSample::stationary(dt_us),
                &mut backend,
            )
            .unwrap();
        assert_eq!(
            out.state,
            TrackState::Locked,
            "failed re-acquisition on frame {f}"
        );
        assert_eq!(out.track_id, id0, "must re-acquire original track_id!");
        assert_eq!(out.occluded_ms, 0);
        let tracked_x = out.target_box.center().to_norm_f64()[0];
        assert!(
            (tracked_x - walker_x(f)).abs() < 0.05,
            "re-acquired x={tracked_x:.3} vs true {:.3}",
            walker_x(f)
        );
    }

    // Permanent occlusion past `max_coast_ms = 500 ms` (11 x 50 ms = 550 ms > 500 ms) -> `Lost`.
    let mut saw_lost = false;
    for k in 1..=12 {
        let frame = render_frame(17, true);
        let out = tracker
            .step(
                &frame.view(),
                &optics,
                GyroSample::stationary(dt_us),
                &mut backend,
            )
            .unwrap();
        if k <= 10 {
            assert_eq!(out.state, TrackState::CoastingOccluded, "coast tick {k}");
            assert_eq!(out.track_id, id0);
        } else {
            assert_eq!(out.state, TrackState::Lost, "must enter Lost after 500 ms");
            assert_eq!(out.track_id, 0);
            assert_eq!(out.target_kind, None);
            saw_lost = true;
        }
    }
    assert!(saw_lost);
}

#[test]
fn higher_contrast_passerby_candidate_does_not_steal_locked_person_track() {
    let optics = apsc_optics(26.0, Some(inner_63_pdaf()));
    let cfg = TrackerConfig {
        detect_interval_us: 0,
        event_gated_skip: false,
        max_coast_ms: 500,
        ..TrackerConfig::DEFAULT
    };
    let mut backend = ClassicalMaskBackend::new().with_eye_refinement(false);
    let mut tracker = SubjectTracker::new(cfg).unwrap();

    let dt_us = 50_000u32;
    // Subject A walks right from x=0.32 to x=0.62 in a royal-blue coat; during frames 5..=10
    // (300 ms), a closer, higher-score passerby B in a bright-crimson coat sweeps left across A,
    // while distractor C stands in green at x=0.80.
    for f in 0..=14usize {
        let ax = 0.32 + (f as f64) * 0.020;
        let occluded = (5..=10).contains(&f);
        let mut canvas = RgbCanvas::new(192, 144, [65, 70, 76]);
        let mut cands = Vec::new();

        // Static distractor C.
        canvas.fill_rect_norm(0.75, 0.30, 0.87, 0.78, [40, 140, 70]);
        cands.push(SubjectCandidate::new(
            TargetKind::Person,
            RectQ16::from_norm(0.75, 0.30, 0.87, 0.78).unwrap(),
            54_000,
        ));

        if !occluded {
            canvas.fill_rect_norm(ax - 0.06, 0.28, ax + 0.06, 0.76, [38, 88, 185]);
            cands.push(SubjectCandidate::new(
                TargetKind::Person,
                RectQ16::from_norm(ax - 0.06, 0.28, ax + 0.06, 0.76).unwrap(),
                56_000,
            ));
        } else {
            // Closer, higher-contrast passerby B directly overlapping A's trajectory!
            let bx = ax + 0.03 - ((f - 5) as f64) * 0.012;
            canvas.fill_rect_norm(bx - 0.11, 0.14, bx + 0.11, 0.94, [225, 42, 48]);
            cands.push(SubjectCandidate::new(
                TargetKind::Person,
                RectQ16::from_norm(bx - 0.11, 0.14, bx + 0.11, 0.94).unwrap(),
                64_800, // 0.99 score!
            ));
        }

        let out = tracker
            .step_with_candidates(
                &canvas.view(),
                &cands,
                &optics,
                GyroSample::stationary(dt_us),
                &mut backend,
            )
            .unwrap();

        if f == 0 {
            assert_eq!(out.state, TrackState::Locked);
            assert_eq!(out.track_id, 1);
        } else if !occluded {
            assert_eq!(out.state, TrackState::Locked, "frame {f}");
            assert_eq!(
                out.track_id, 1,
                "must hold & re-acquire subject A (id=1) on frame {f}"
            );
            assert!((out.target_box.center().to_norm_f64()[0] - ax).abs() < 0.04);
        } else {
            assert_eq!(
                out.state,
                TrackState::CoastingOccluded,
                "must NOT snap to closer crimson passerby on frame {f}"
            );
            assert_eq!(out.track_id, 1);
            // Frozen template remains royal-blue (Cb > 0, Cr < 0), never crimson!
            let tpl = tracker.appearance_template();
            assert!(tpl.mean_ycbcr[1] > 15 && tpl.mean_ycbcr[2] < -10);
        }
    }

    // Now test sustained loss > 500 ms followed by acquiring a brand-new subject -> track_id == 2.
    let empty = RgbCanvas::new(192, 144, [65, 70, 76]);
    for _ in 0..12 {
        let _ = tracker
            .step_with_candidates(
                &empty.view(),
                &[],
                &optics,
                GyroSample::stationary(dt_us),
                &mut backend,
            )
            .unwrap();
    }
    assert_eq!(tracker.state(), TrackState::Lost);
    assert_eq!(tracker.track_id(), 0);

    let mut fresh = RgbCanvas::new(192, 144, [65, 70, 76]);
    fresh.fill_rect_norm(0.42, 0.25, 0.58, 0.80, [195, 165, 45]);
    let new_out = tracker
        .step_with_candidates(
            &fresh.view(),
            &[SubjectCandidate::new(
                TargetKind::Person,
                RectQ16::from_norm(0.42, 0.25, 0.58, 0.80).unwrap(),
                58_000,
            )],
            &optics,
            GyroSample::stationary(dt_us),
            &mut backend,
        )
        .unwrap();
    assert_eq!(new_out.state, TrackState::Locked);
    assert_eq!(
        new_out.track_id, 2,
        "post-timeout acquisition must receive new track_id"
    );
}

// ============================================================================
// 6. Focus-and-reframe center -> outer-37% + CrossZoneLink vs isolated vs whip-pan
// ============================================================================

#[test]
fn focus_and_reframe_to_outer_zone_preserves_id_bridges_torso_and_separates_whip_pan() {
    let pdaf_rect = inner_center_pdaf(); // [0.18, 0.12, 0.82, 0.88]
    let focal_mm = 18.3;
    let sensor_w_mm = 23.5;
    let optics = TrackerOptics::from_mm(focal_mm, sensor_w_mm, 15.6, Some(pdaf_rect))
        .unwrap()
        .with_pdaf_grid(8, 8)
        .unwrap();

    let mut backend = ClassicalMaskBackend::new();
    let mut tracker = SubjectTracker::new(every_frame_cfg()).unwrap();

    // Camera pans left at omega_yaw = -1.15 rad/s across 18 frames @ 20 ms (total -0.414 rad = -23.7°),
    // shifting a stationary portrait from center x=0.50 into the phase-blind outer zone x≈0.85,
    // while her wide torso/shoulder spans into [0.69..0.82] inside `pdaf_rect`!
    let dt_us = 20_000u32;
    let omega_yaw = -1.15_f32;
    let mut theta = 0.0_f64;
    let mut last_out = None;
    let mut init_anchor = [0.5_f64, 0.5_f64];
    let mut id0 = 0u32;

    for f in 0..=18usize {
        let gyro = if f == 0 {
            GyroSample::stationary(dt_us)
        } else {
            theta += f64::from(-omega_yaw) * (dt_us as f64 * 1e-6);
            GyroSample::from_pitch_yaw(0.0, omega_yaw, dt_us).unwrap()
        };
        let cx = 0.50 + theta.tan() * (focal_mm / sensor_w_mm);
        let mut canvas = RgbCanvas::new(224, 168, [48, 56, 66]);
        // Portrait with head width 0.14 and torso width 0.32 (so at cx=0.84, torso reaches 0.68 < 0.82!).
        canvas.draw_portrait(cx, 0.36, 0.14, 0.20, [52, 118, 172]);
        let head_box = RectQ16::from_norm(
            (cx - 0.07).clamp(0.0, 0.98),
            0.26,
            (cx + 0.07).clamp(0.02, 1.0),
            0.46,
        )
        .unwrap();
        let person_box = RectQ16::from_norm(
            (cx - 0.16).clamp(0.0, 0.98),
            0.26,
            (cx + 0.16).clamp(0.02, 1.0),
            0.88,
        )
        .unwrap();
        let mut hc = SubjectCandidate::new(TargetKind::Head, head_box, 58_000);
        hc.person_box = Some(person_box);
        let pc = SubjectCandidate::new(TargetKind::Person, person_box, 56_000);

        let out = tracker
            .step_with_candidates(&canvas.view(), &[pc, hc], &optics, gyro, &mut backend)
            .unwrap();
        assert!(!out.whip_pan_reset);
        if f == 0 {
            id0 = out.track_id;
            init_anchor = out.anchor.to_norm_f64();
            assert_eq!(out.state, TrackState::Locked);
            assert!(out.in_pdaf_zone);
            assert_eq!(out.frames_since_inner_pdaf, 0);
            assert!((out.reframe_cosine() - 1.0).abs() < 1e-3);
            assert!(out.cross_zone.is_empty());
        } else {
            assert_eq!(
                out.track_id, id0,
                "track_id lost during focus-and-reframe at frame {f}"
            );
        }
        last_out = Some(out);
    }

    let reframed = last_out.unwrap();
    assert_eq!(reframed.state, TrackState::Reframed);
    assert_eq!(reframed.track_id, id0);
    assert!(
        !reframed.in_pdaf_zone,
        "reframed head at x~0.85 must be in outer zone"
    );
    assert!(
        reframed.frames_since_inner_pdaf >= 2,
        "frames_since_inner_pdaf must count outer frames, got {}",
        reframed.frames_since_inner_pdaf
    );

    // Verify reframe_cosine & reframe_depth_ratio match exact 3D pinhole ray trigonometry (< 1e-3)!
    let [ax0, ay0] = init_anchor;
    let [ax1, ay1] = reframed.anchor.to_norm_f64();
    let (tx0, ty0) = (
        (ax0 - 0.50) * (sensor_w_mm / focal_mm),
        (ay0 - 0.50) * (15.6 / focal_mm),
    );
    let (tx1, ty1) = (
        (ax1 - 0.50) * (sensor_w_mm / focal_mm),
        (ay1 - 0.50) * (15.6 / focal_mm),
    );
    let n0 = (1.0 + tx0 * tx0 + ty0 * ty0).sqrt();
    let n1 = (1.0 + tx1 * tx1 + ty1 * ty1).sqrt();
    let expected_cos = (1.0 + tx0 * tx1 + ty0 * ty1) / (n0 * n1);
    let expected_depth_ratio = n0 / n1;
    assert!(
        (f64::from(reframed.reframe_cosine()) - expected_cos).abs() < 1e-3,
        "reframe_cosine={:.5} vs exact 3D ray cosine {expected_cos:.5}",
        reframed.reframe_cosine()
    );
    assert!(
        (f64::from(reframed.reframe_depth_ratio()) - expected_depth_ratio).abs() < 1e-3,
        "reframe_depth_ratio={:.5} vs exact cos(theta1)/cos(theta0) {expected_depth_ratio:.5}",
        reframed.reframe_depth_ratio()
    );
    assert!(reframed.reframe_cosine() < 0.95);

    // Gyro compensation must prevent huge spurious world velocity (`|vx| << pan image speed ~58k Q16/s`).
    assert!(
        reframed.velocity_q16_per_s[0].abs() < 12_000,
        "gyro must absorb camera reframe shift; residual vx={}",
        reframed.velocity_q16_per_s[0]
    );

    // Verify CrossZoneLink finds 1..=4 inner-PDAF torso anchors, sorted & strictly inside pdaf_rect!
    let links = reframed.cross_zone.as_slice();
    assert!(
        !links.is_empty() && links.len() <= MAX_CROSS_ZONE_ANCHORS,
        "expected 1..=4 CrossZoneLink torso anchors, got {}",
        links.len()
    );
    for (i, a) in links.iter().enumerate() {
        assert_eq!(a.kind, CrossZoneKind::SameBodyTorso);
        assert!(
            a.rect.x0_q16 >= pdaf_rect.x0_q16
                && a.rect.x1_q16 <= pdaf_rect.x1_q16
                && a.rect.y0_q16 >= pdaf_rect.y0_q16
                && a.rect.y1_q16 <= pdaf_rect.y1_q16,
            "anchor {i} escapes pdaf_coverage_rect"
        );
        assert!(pdaf_rect.contains_point(a.center));
        assert!(a.same_object_conf() >= 0.45 && a.same_object_conf() <= 1.0);
        assert!(a.angular_offset_mrad > 30);
        assert!(a.expected_tilt_cos_q15 < Q15_UNIT);
        assert!(
            a.expected_depth_ratio_q15 < Q15_UNIT,
            "outer target is further off-axis than inner anchor so cos(theta_t)/cos(theta_a) < 1"
        );
        if i > 0 {
            assert!(links[i - 1].same_object_conf_q16 >= a.same_object_conf_q16);
        }
    }

    // Fast whip-pan (`5.2 rad/s` for 20 ms) immediately flushes stale track cleanly!
    let whip_canvas = RgbCanvas::new(224, 168, [48, 56, 66]);
    let flushed = tracker
        .step(
            &whip_canvas.view(),
            &optics,
            GyroSample::from_pitch_yaw(0.4, 5.2, 20_000).unwrap(),
            &mut backend,
        )
        .unwrap();
    assert!(flushed.whip_pan_reset);
    assert_eq!(flushed.state, TrackState::Lost);
    assert_eq!(flushed.track_id, 0);
    assert_eq!(flushed.target_kind, None);
    assert!(flushed.cross_zone.is_empty());
    assert!(!flushed.size_prior.is_active());
    assert!(flushed.cost.latency_ms < 0.01);
}

#[test]
fn cross_zone_link_returns_zero_on_isolated_outer_subject_and_bridges_contiguous_plane() {
    let pdaf_rect = inner_center_pdaf(); // [0.18, 0.12, 0.82, 0.88]
    let optics = apsc_optics(18.3, Some(pdaf_rect))
        .with_pdaf_grid(8, 8)
        .unwrap();
    let mut backend = ClassicalMaskBackend::new();

    // Case 1: Isolated outer subject at x in [0.87, 0.97] separated from contrasting inner background.
    let mut isolated = RgbCanvas::new(224, 168, [35, 48, 72]);
    isolated.fill_rect_norm(0.87, 0.38, 0.97, 0.60, [215, 175, 90]);
    let mut tracker = SubjectTracker::new(every_frame_cfg()).unwrap();
    let iso_out = tracker
        .select_tap(
            &isolated.view(),
            TapRequest::from_box(RectQ16::from_norm(0.87, 0.38, 0.97, 0.60).unwrap()),
            &optics,
            &mut backend,
        )
        .unwrap();
    assert!(!iso_out.in_pdaf_zone);
    assert_eq!(iso_out.frames_since_inner_pdaf, 1);
    assert_eq!(
        iso_out.cross_zone.len(),
        0,
        "isolated outer subject MUST emit 0 CrossZoneLink anchors (no background phase borrowing!)"
    );

    // Case 2: Outer subject with SAME brightness/color as inner background, separated by a sharp
    // dark boundary gap at x in [0.825, 0.865] -> geodesic path barrier MUST STILL return 0 links!
    let mut same_tone_gap = RgbCanvas::new(224, 168, [165, 155, 140]);
    same_tone_gap.fill_rect_norm(0.0, 0.0, 0.25, 0.25, [40, 45, 55]);
    same_tone_gap.fill_rect_norm(0.825, 0.0, 0.865, 1.0, [18, 20, 24]);
    let gap_out = tracker
        .select_tap(
            &same_tone_gap.view(),
            TapRequest::from_box(RectQ16::from_norm(0.875, 0.40, 0.97, 0.60).unwrap()),
            &optics,
            &mut backend,
        )
        .unwrap();
    assert_eq!(
        gap_out.cross_zone.len(),
        0,
        "strong intervening boundary MUST block CrossZoneLink even when inner background matches tone!"
    );

    // Case 3: Contiguous uninterrupted surface/table/wall extending from x=0.65 (inside pdaf_rect)
    // to x=0.98 (outer zone) against distinct ambient background -> emits valid ContiguousSurface links!
    let mut contiguous = RgbCanvas::new(224, 168, [35, 45, 62]);
    contiguous.fill_rect_norm(0.64, 0.34, 0.98, 0.66, [188, 152, 108]);
    let cont_out = tracker
        .select_tap(
            &contiguous.view(),
            TapRequest::from_box(RectQ16::from_norm(0.86, 0.40, 0.96, 0.60).unwrap()),
            &optics,
            &mut backend,
        )
        .unwrap();
    assert!(!cont_out.in_pdaf_zone);
    assert!(
        !cont_out.cross_zone.is_empty() && cont_out.cross_zone.len() <= MAX_CROSS_ZONE_ANCHORS,
        "contiguous surface bridging into pdaf_rect must populate CrossZoneLink"
    );
    for a in cont_out.cross_zone.as_slice() {
        assert_eq!(a.kind, CrossZoneKind::ContiguousSurface);
        assert!(pdaf_rect.contains_point(a.center));
        assert!(a.same_object_conf() >= 0.30);
    }

    // Case 4: CDAF-only camera (`pdaf_coverage_rect = None`) -> never claims in_pdaf_zone, 0 links.
    let cdaf_optics = apsc_optics(26.1, None);
    let cdaf_out = tracker
        .step(
            &contiguous.view(),
            &cdaf_optics,
            GyroSample::stationary(16_667),
            &mut backend,
        )
        .unwrap();
    assert!(!cdaf_out.in_pdaf_zone);
    assert!(cdaf_out.cross_zone.is_empty());
    assert_eq!(cdaf_out.frames_since_inner_pdaf, 2);
}

// ============================================================================
// 7. Pinhole SizeDistancePrior across 18 / 26 / 40 / 50 mm + turned/edge crops
// ============================================================================

#[test]
fn pinhole_size_distance_prior_across_18_26_40_50mm_and_partial_turned_crops() {
    let focal_lengths_mm = [18.0_f64, 26.0, 40.0, 50.0];
    let sensor_w_mm = 23.5_f64;
    let sensor_h_mm = 15.6_f64;
    let canvas = RgbCanvas::new(160, 120, [110, 110, 115]);
    let mut backend = ClassicalMaskBackend::new().with_eye_refinement(false);

    // (a) Fixed normalized head height `h_norm = 0.25`: `z_est - f` scales strictly linearly with `f`.
    let head_box = RectQ16::from_norm(0.42, 0.30, 0.58, 0.55).unwrap(); // h_norm = 0.25, w/h phys = 0.96
    let mut z_minus_f = Vec::new();
    for &f_mm in &focal_lengths_mm {
        let optics = TrackerOptics::from_mm(f_mm, sensor_w_mm, sensor_h_mm, None).unwrap();
        let mut tracker = SubjectTracker::new(every_frame_cfg()).unwrap();
        let out = tracker
            .step_with_candidates(
                &canvas.view(),
                &[SubjectCandidate::new(TargetKind::Head, head_box, 58_000)],
                &optics,
                GyroSample::stationary(16_667),
                &mut backend,
            )
            .unwrap();
        let sp = out.size_prior;
        assert!(sp.is_active() && sp.is_coarse_backup);
        assert_eq!(sp.source, SizeAnchorSource::HeadSize);
        assert!(!sp.is_partial_or_turned);
        // Analytical: z = f * (1 + 225 mm / (0.25 * 15.6 mm)) = f * (1 + 57.6923).
        let expected_um = f_mm * 1_000.0 * (1.0 + 225.0 / (0.25 * sensor_h_mm));
        let rel_err = (sp.z_est_um as f64 - expected_um).abs() / expected_um;
        assert!(
            rel_err < 0.005,
            "f={f_mm}mm: z_est={} um vs expected {expected_um:.0} um (rel_err={rel_err:.4})",
            sp.z_est_um
        );
        assert!(
            sp.sigma_um > sp.z_est_um / 4,
            "coarse backup must carry wide heavy-tailed sigma"
        );
        let (dz, sdz) = sp.newtonian_image_shift_um(f_mm).unwrap();
        assert!(dz.is_finite() && dz > 0.0 && sdz.is_finite() && sdz > 0.0);
        z_minus_f.push((sp.z_est_um as f64 - f_mm * 1_000.0) / f_mm);
    }
    for ratio in &z_minus_f {
        assert!((ratio - z_minus_f[0]).abs() / z_minus_f[0] < 1e-3);
    }

    // (b) True subject at z_true = 2.20 m with 63 mm IPD imaged through 18/26/40/50 mm lenses:
    // every lens recovers z_est ≈ 2.20 m within 1%!
    let z_true_mm = 2_200.0_f64;
    for &f_mm in &focal_lengths_mm {
        let optics = TrackerOptics::from_mm(f_mm, sensor_w_mm, sensor_h_mm, None).unwrap();
        let ipd_norm = (63.0 * f_mm / (z_true_mm - f_mm)) / sensor_w_mm;
        let hw_norm = (155.0 * f_mm / (z_true_mm - f_mm)) / sensor_w_mm;
        let hh_norm = (225.0 * f_mm / (z_true_mm - f_mm)) / sensor_h_mm;
        let mut fc = SubjectCandidate::new(
            TargetKind::Face,
            RectQ16::from_norm(
                0.5 - hw_norm * 0.5,
                0.5 - hh_norm * 0.5,
                0.5 + hw_norm * 0.5,
                0.5 + hh_norm * 0.5,
            )
            .unwrap(),
            60_000,
        );
        fc.left_eye = Some(EyeKeypoint {
            side: EyeSide::Left,
            center: PointQ16::from_norm(0.5 - ipd_norm * 0.5, 0.48).unwrap(),
            bbox: RectQ16::from_norm(
                0.5 - ipd_norm * 0.5 - 0.015,
                0.465,
                0.5 - ipd_norm * 0.5 + 0.015,
                0.495,
            )
            .unwrap(),
            score_q16: 58_000,
        });
        fc.right_eye = Some(EyeKeypoint {
            side: EyeSide::Right,
            center: PointQ16::from_norm(0.5 + ipd_norm * 0.5, 0.48).unwrap(),
            bbox: RectQ16::from_norm(
                0.5 + ipd_norm * 0.5 - 0.015,
                0.465,
                0.5 + ipd_norm * 0.5 + 0.015,
                0.495,
            )
            .unwrap(),
            score_q16: 58_000,
        });
        let mut tracker = SubjectTracker::new(every_frame_cfg()).unwrap();
        let out = tracker
            .step_with_candidates(
                &canvas.view(),
                &[fc],
                &optics,
                GyroSample::stationary(16_667),
                &mut backend,
            )
            .unwrap();
        assert_eq!(out.size_prior.source, SizeAnchorSource::InterPupillary);
        let err =
            (out.size_prior.z_est_um as f64 - z_true_mm * 1_000.0).abs() / (z_true_mm * 1_000.0);
        assert!(
            err < 0.015,
            "f={f_mm}mm IPD z={} um (err={err:.4})",
            out.size_prior.z_est_um
        );
    }

    // (c) Turned profile head & edge-cropped head carry strictly wider sigma_um and lower conf.
    let optics = apsc_optics(26.0, None);
    let eval_cand = |cand: SubjectCandidate| {
        let mut tr = SubjectTracker::new(every_frame_cfg()).unwrap();
        let mut be = ClassicalMaskBackend::new().with_eye_refinement(false);
        tr.step_with_candidates(
            &canvas.view(),
            &[cand],
            &optics,
            GyroSample::stationary(16_667),
            &mut be,
        )
        .unwrap()
        .size_prior
    };
    let frontal = eval_cand(SubjectCandidate::new(
        TargetKind::Head,
        RectQ16::from_norm(0.44, 0.30, 0.56, 0.54).unwrap(),
        58_000,
    ));
    let turned = eval_cand(SubjectCandidate::new(
        TargetKind::Head,
        RectQ16::from_norm(0.47, 0.30, 0.53, 0.54).unwrap(), // narrow turned aspect
        58_000,
    ));
    let edge_crop = eval_cand(SubjectCandidate::new(
        TargetKind::Head,
        RectQ16::from_norm(0.0, 0.30, 0.08, 0.54).unwrap(), // clipped at left border
        58_000,
    ));
    assert!(!frontal.is_partial_or_turned);
    assert!(turned.is_partial_or_turned);
    assert!(edge_crop.is_partial_or_turned);
    assert!(turned.sigma_um > frontal.sigma_um * 14 / 10);
    assert!(edge_crop.sigma_um > frontal.sigma_um * 16 / 10);
    assert!(turned.confidence_q16 < frontal.confidence_q16);
    assert!(edge_crop.confidence_q16 < frontal.confidence_q16);

    // (d) Works across every preset CameraProfile and aperture without hardcoding any single body.
    for profile in ALL_PROFILES {
        let opt = TrackerOptics::from_camera_profile(profile).unwrap();
        let cfg = TrackerConfig::DEFAULT
            .with_compute_envelope(profile.compute())
            .unwrap();
        let mut tr = SubjectTracker::new(cfg).unwrap();
        for f_num in [1.2, 2.8, 5.6, 16.0] {
            let opt_f = opt.with_aperture(f_num).unwrap();
            let o = tr
                .step_with_candidates(
                    &canvas.view(),
                    &[SubjectCandidate::new(TargetKind::Head, head_box, 55_000)],
                    &opt_f,
                    GyroSample::stationary(16_667),
                    &mut backend,
                )
                .unwrap();
            assert!(o.size_prior.is_active());
            assert!(o.cost.latency_ms.is_finite() && o.cost.energy_uj.is_finite());
        }
    }
}

// ============================================================================
// 8. Dual fine-pixel & arbitrary R×C <= 16×16 hardware-tile projection invariants
// ============================================================================

#[test]
fn dual_mask_fine_pixel_and_hardware_tile_projection_invariants() {
    let roi = RectQ16::from_norm(0.25, 0.25, 0.75, 0.75).unwrap();
    let mut mask = SubjectMaskGrid {
        roi,
        subject_weight: [0u8; MASK_CELLS],
        obstacle_ignore: [0u8; MASK_CELLS],
    };
    for r in 0..MASK_SIDE {
        for c in 0..MASK_SIDE {
            let i = SubjectMaskGrid::cell_index(r, c);
            mask.subject_weight[i] = if (2..14).contains(&r) && (2..14).contains(&c) {
                220
            } else {
                30
            };
            // Vertical fence bar on column 7.
            mask.obstacle_ignore[i] = if c == 7 { 240 } else { 10 };
        }
    }

    // Invalid tile grids fail closed.
    let mut proj = TileMaskProjection::default();
    for (r, c) in [(0, 4), (4, 0), (17, 4), (4, 17), (0, 0)] {
        assert_eq!(
            mask.project_to_full_frame_tiles(r, c, &mut proj)
                .unwrap_err(),
            TrackerError::InvalidTileGrid { rows: r, cols: c }
        );
    }
    assert!(mask
        .project_to_tiles(RectQ16::EMPTY, 4, 4, &mut proj)
        .is_err());

    // Fine-pixel sample returns 0 outside ROI and exact cell weights inside ROI.
    let outside = mask.sample_q16(PointQ16::from_norm(0.10, 0.50).unwrap());
    assert_eq!(outside.subject_weight, 0);
    assert_eq!(outside.effective_weight, 0);

    let on_bar = mask.sample_q16(PointQ16::from_norm(0.25 + 0.50 * 7.5 / 16.0, 0.50).unwrap());
    assert_eq!(on_bar.obstacle_ignore, 240);
    assert_eq!(
        on_bar.effective_weight,
        combine_subject_obstacle_q8(220, 240)
    );
    assert!(on_bar.effective_weight <= 15);

    let on_clean = mask.sample_q16(PointQ16::from_norm(0.25 + 0.50 * 5.5 / 16.0, 0.50).unwrap());
    assert_eq!(on_clean.subject_weight, 220);
    assert!(on_clean.effective_weight >= 210);

    // 16x16 ROI identity projection matches every single cell bit-for-bit.
    mask.project_to_roi_tiles(16, 16, &mut proj).unwrap();
    for i in 0..MASK_CELLS {
        assert_eq!(proj.subject_weight[i], mask.subject_weight[i]);
        assert_eq!(proj.obstacle_ignore[i], mask.obstacle_ignore[i]);
        assert_eq!(
            proj.effective_weight[i],
            combine_subject_obstacle_q8(mask.subject_weight[i], mask.obstacle_ignore[i])
        );
        assert_eq!(proj.coverage_q8[i], 255);
    }

    // Area-weighted mass conservation across arbitrary R x C hardware grids (including 14x16, 7x7, 3x3).
    let mean_roi_subj = f64::from(mask.mean_subject_q8());
    let mean_roi_eff = f64::from(mask.mean_effective_q8());
    for (rows, cols) in [
        (1, 1),
        (3, 3),
        (5, 7),
        (7, 7),
        (8, 8),
        (14, 16),
        (16, 16),
        (1, 16),
        (16, 1),
    ] {
        mask.project_to_roi_tiles(rows, cols, &mut proj).unwrap();
        let n = rows * cols;
        let avg_s: f64 = proj
            .subject_slice()
            .iter()
            .map(|&v| f64::from(v))
            .sum::<f64>()
            / n as f64;
        let avg_e: f64 = proj
            .effective_slice()
            .iter()
            .map(|&v| f64::from(v))
            .sum::<f64>()
            / n as f64;
        assert!(
            (avg_s - mean_roi_subj).abs() <= 1.5 && (avg_e - mean_roi_eff).abs() <= 1.5,
            "{rows}x{cols} ROI mass drift: avg_s={avg_s:.2} vs {mean_roi_subj:.2}, avg_e={avg_e:.2} vs {mean_roi_eff:.2}"
        );
        for t in 0..n {
            assert!(proj.effective_slice()[t] <= proj.subject_slice()[t]);
        }

        // Full-frame projection: ROI covers exactly 0.5 * 0.5 = 0.25 of full sensor.
        mask.project_to_full_frame_tiles(rows, cols, &mut proj)
            .unwrap();
        let ff_s: f64 = proj
            .subject_slice()
            .iter()
            .map(|&v| f64::from(v))
            .sum::<f64>()
            / n as f64;
        assert!(
            (ff_s - mean_roi_subj * 0.25).abs() <= 2.0,
            "{rows}x{cols} full-frame mass drift: {ff_s:.2} vs {:.2}",
            mean_roi_subj * 0.25
        );
    }

    // Full obstacle (255) kills effective_weight to 0 on every projection size.
    let mut blocked = mask;
    blocked.obstacle_ignore = [255u8; MASK_CELLS];
    blocked
        .project_to_full_frame_tiles(14, 16, &mut proj)
        .unwrap();
    assert!(proj.effective_slice().iter().all(|&w| w == 0));
}

// ============================================================================
// 9. 60 Hz tracking with 12 Hz detect + < 0.05 ms gyro inter-frame propagation
// ============================================================================

#[test]
fn sixty_hz_tracking_with_twelve_hz_detect_and_sub_50us_gyro_interframes() {
    let optics = apsc_optics(18.3, Some(inner_63_pdaf()));
    let cfg = TrackerConfig {
        detect_interval_us: 83_333, // 12.0 Hz full detect/mask rate
        event_gated_skip: true,
        core_mhz: 800,
        active_power_mw: 350,
        ..TrackerConfig::DEFAULT
    };
    let mut backend = ClassicalMaskBackend::new();
    let mut tracker = SubjectTracker::new(cfg).unwrap();

    let dt_us = 16_667u32; // 60.0 Hz frame rate (every 5th frame = 83,335 us >= 83,333 us)
    let mut detect_count = 0usize;
    let mut gyro_count = 0usize;
    let mut total_energy_uj = 0.0_f64;
    let mut theta_yaw = 0.0_f64;

    for f in 0..60usize {
        // Gentle sinusoidal hand-shake (+/- 0.28 rad/s) while portrait stays centered in world.
        let omega_yaw = if f == 0 {
            0.0_f32
        } else if (f / 15) % 2 == 0 {
            -0.25_f32
        } else {
            0.25_f32
        };
        theta_yaw += f64::from(-omega_yaw) * (dt_us as f64 * 1e-6);
        let cx = 0.50 + theta_yaw.tan() * (18.3 / 23.5);

        let mut canvas = RgbCanvas::new(192, 144, [52, 60, 70]);
        canvas.draw_portrait(cx, 0.40, 0.20, 0.26, [44, 92, 148]);
        let gyro = GyroSample::from_pitch_yaw(0.0, omega_yaw, dt_us).unwrap();

        let out = tracker
            .step(&canvas.view(), &optics, gyro, &mut backend)
            .unwrap();
        assert_eq!(
            out.track_id, 1,
            "frame {f}: track_id must persist across all 60 frames"
        );
        assert!(matches!(
            out.state,
            TrackState::Locked | TrackState::Reframed
        ));
        let hint = out
            .to_subject_hint(RectQ16::FULL)
            .expect("valid SubjectHint");
        assert!(hint.is_valid());

        if out.ran_detection {
            detect_count += 1;
            assert!(
                out.cost.latency_ms < 1.5,
                "full classical detect+mask must be < 1.5 ms @ 800 MHz, got {:.4} ms",
                out.cost.latency_ms
            );
        } else {
            gyro_count += 1;
            assert!(
                out.cost.latency_ms < 0.05,
                "gyro inter-frame propagation must be < 0.05 ms @ 800 MHz, got {:.5} ms",
                out.cost.latency_ms
            );
            // Verify gyro inter-frame prediction tracks the live camera motion tightly.
            let [ax, _] = out.anchor.to_norm_f64();
            assert!(
                (ax - cx).abs() < 0.06,
                "frame {f}: gyro-propagated anchor {ax:.3} drifted from {cx:.3}"
            );
        }

        // Exact energy identity: `energy_uj == latency_ms * active_power_mw`.
        let expected_uj = f64::from(out.cost.latency_ms) * f64::from(cfg.active_power_mw);
        assert!((f64::from(out.cost.energy_uj) - expected_uj).abs() < 0.05);
        total_energy_uj += f64::from(out.cost.energy_uj);
    }

    assert_eq!(
        detect_count, 12,
        "expected 12 Hz detect ticks over 60 frames"
    );
    assert_eq!(
        gyro_count, 48,
        "expected 48 fast gyro inter-frames over 60 frames"
    );
    // 1 s of continuous 60 Hz tracking (12 detect * ~1.15 ms + 48 gyro * ~0.016 ms @ 350 mW)
    // stays strictly < 6.0 mJ/s (~5.09 mW average power, ~4.7x below ungated 60 Hz full detect).
    assert!(
        total_energy_uj < 6_000.0,
        "expected < 6 mJ/s (< 6 mW) active tracker energy, got {total_energy_uj:.1} uJ"
    );

    // Pure 120 Hz `step_gyro_only` also runs in < 0.05 ms without touching frame pixels.
    let g120 = tracker
        .step_gyro_only(
            &optics,
            GyroSample::from_pitch_yaw(0.05, -0.10, 8_333).unwrap(),
        )
        .unwrap();
    assert!(!g120.ran_detection);
    assert_eq!(g120.track_id, 1);
    assert!(g120.cost.latency_ms < 0.05);
}

// ============================================================================
// 10. Ray geometry & 1,200-sequence adversarial fuzzer (0 panics + invariants)
// ============================================================================

#[test]
fn ray_pair_exactness_and_1200_adversarial_fuzzed_sequences() {
    // Spot-check ray pair geometry against f64 trigonometry.
    let opt = apsc_optics(28.0, None);
    let id = compute_ray_pair(PointQ16::CENTER, PointQ16::CENTER, &opt);
    assert_eq!(id.cos_delta_q15, Q15_UNIT);
    assert_eq!(id.depth_ratio_q15, Q15_UNIT);
    assert_eq!(id.angle_mrad, 0);

    let p_edge = PointQ16::from_norm(0.92, 0.18).unwrap();
    let r = compute_ray_pair(PointQ16::CENTER, p_edge, &opt);
    let tx: f64 = (0.92 - 0.5) * 23.5 / 28.0;
    let ty: f64 = (0.18 - 0.5) * 15.6 / 28.0;
    let true_ang = (tx * tx + ty * ty).sqrt().atan();
    assert!((f64::from(r.angle_mrad) * 1e-3 - true_ang).abs() < 0.003);
    assert!((f64::from(r.cos_delta_q15) / 32_768.0 - true_ang.cos()).abs() < 0.001);

    // 1,200 adversarial multi-frame sequences covering extreme ratios, 1px frames, strided
    // buffers, random candidates, occlusions, whip-pans, taps, phase anchors, and tile grids.
    let mut rng = SplitMix64(0x7011_57A6_E2AF_0001);
    let mut scratch_buf = vec![0u8; 96 * 96 * 3 + 64];
    let mut total_steps = 0usize;

    for seq in 0..1_200usize {
        let cfg = TrackerConfig {
            detect_interval_us: (rng.next_u64() % 120_000) as u32,
            event_gated_skip: (rng.next_u64() & 1) != 0,
            max_coast_ms: (rng.next_u64() % 1_200) as u32,
            eye_switch_hyst_q16: (rng.next_u64() % 20_000) as u16,
            eye_switch_hold_ticks: rng.range_usize(1, 5) as u8,
            core_mhz: rng.range_usize(50, 2_400) as u32,
            active_power_mw: (rng.next_u64() % 2_000) as u32,
            ..TrackerConfig::DEFAULT
        };
        let mut tracker = SubjectTracker::new(cfg).unwrap();
        let mut backend = ClassicalMaskBackend::new();

        // Random focal length (0.5..=2000 mm), sensor (0.5..=200 mm), aperture, and PDAF rect.
        let focal = if seq % 17 == 0 {
            0.5
        } else if seq % 19 == 0 {
            2_000.0
        } else {
            8.0 + rng.next_f64() * 192.0
        };
        let sw = if seq % 23 == 0 {
            0.5
        } else if seq % 29 == 0 {
            200.0
        } else {
            4.8 + rng.next_f64() * 40.0
        };
        let sh = if seq % 31 == 0 {
            0.5
        } else {
            3.6 + rng.next_f64() * 30.0
        };
        let pdaf = if rng.next_u64().is_multiple_of(3) {
            None
        } else {
            let x0 = (rng.next_u64() % 65_535) as u16;
            let y0 = (rng.next_u64() % 65_535) as u16;
            let x1 = x0.saturating_add(1 + (rng.next_u64() % u64::from(65_535 - x0)) as u16);
            let y1 = y0.saturating_add(1 + (rng.next_u64() % u64::from(65_535 - y0)) as u16);
            Some(RectQ16::new(x0, y0, x1, y1).unwrap())
        };
        let gr = rng.range_usize(1, 16) as u8;
        let gc = rng.range_usize(1, 16) as u8;
        let optics = TrackerOptics::from_mm(focal, sw, sh, pdaf)
            .unwrap()
            .with_pdaf_grid(gr, gc)
            .unwrap()
            .with_aperture(0.7 + rng.next_f64() * 31.0)
            .unwrap();

        let w = if seq % 13 == 0 {
            1
        } else {
            rng.range_usize(1, 64)
        };
        let h = if seq % 11 == 0 {
            1
        } else {
            rng.range_usize(1, 48)
        };
        let fmt = match seq % 3 {
            0 => PixelFormat::LumaU8,
            1 => PixelFormat::RgbU8,
            _ => PixelFormat::YCbCrU8,
        };
        let pad = rng.range_usize(0, 7);
        let stride = w * fmt.channels() + pad;
        let need = (h - 1) * stride + w * fmt.channels();
        // Fast deterministic pattern mutation per sequence.
        let base_b = (rng.next_u64() & 0xFF) as u8;
        for (i, slot) in scratch_buf[..need].iter_mut().enumerate() {
            *slot = base_b.wrapping_add((i.wrapping_mul(37 + (seq & 15))) as u8);
        }

        let n_frames = rng.range_usize(3, 7);
        let mut anchored_this_track = false;
        let mut prev_id = 0u32;

        for _ in 0..n_frames {
            total_steps += 1;
            // Perturb a random horizontal band to simulate motion/bars/occluders.
            let flip_off = rng.range_usize(0, need - 1);
            let flip_end = (flip_off + rng.range_usize(1, 48)).min(need);
            let val = (rng.next_u64() & 0xFF) as u8;
            scratch_buf[flip_off..flip_end].fill(val);
            let fv = FrameView::from_strided(&scratch_buf[..need], w, h, stride, fmt).unwrap();

            let dt_us = match rng.next_u64() % 8 {
                0 => 0,
                1 => u32::MAX,
                _ => (rng.next_u64() % 250_000) as u32,
            };
            let wp = ((rng.next_f64() - 0.5) * 10.0) as f32;
            let wy = ((rng.next_f64() - 0.5) * 10.0) as f32;
            let wr = ((rng.next_f64() - 0.5) * 4.0) as f32;
            let gyro = GyroSample::from_rad_s(wp, wy, wr, dt_us).unwrap();

            let pre_state = tracker.state();
            let pre_id = tracker.track_id();
            let pre_tpl = *tracker.appearance_template();

            let action = rng.next_u64() % 10;
            let out = if action == 0 {
                let tap = if (rng.next_u64() & 1) == 0 {
                    TapRequest::Point {
                        point: PointQ16::new(rng.next_u64() as u16, rng.next_u64() as u16),
                        initial_side_q16: rng.next_u64() as u16,
                    }
                } else {
                    let x0 = (rng.next_u64() % 65_535) as u16;
                    let y0 = (rng.next_u64() % 65_535) as u16;
                    let x1 = x0 + 1 + (rng.next_u64() % u64::from(65_535 - x0)) as u16;
                    let y1 = y0 + 1 + (rng.next_u64() % u64::from(65_535 - y0)) as u16;
                    TapRequest::from_box(RectQ16::new(x0, y0, x1, y1).unwrap())
                };
                anchored_this_track = false;
                tracker.select_tap(&fv, tap, &optics, &mut backend).unwrap()
            } else if action == 1 {
                tracker.step_gyro_only(&optics, gyro).unwrap()
            } else if action <= 5 {
                let nc = rng.range_usize(0, 6);
                let mut cands = Vec::with_capacity(nc);
                for _ in 0..nc {
                    let x0 = (rng.next_u64() % 65_535) as u16;
                    let y0 = (rng.next_u64() % 65_535) as u16;
                    let x1 = x0 + 1 + (rng.next_u64() % u64::from(65_535 - x0)) as u16;
                    let y1 = y0 + 1 + (rng.next_u64() % u64::from(65_535 - y0)) as u16;
                    let kind = match rng.next_u64() % 5 {
                        0 => TargetKind::Eye(EyeSide::Left),
                        1 => TargetKind::Eye(EyeSide::Right),
                        2 => TargetKind::Face,
                        3 => TargetKind::Head,
                        _ => TargetKind::Person,
                    };
                    cands.push(SubjectCandidate::new(
                        kind,
                        RectQ16::new(x0, y0, x1, y1).unwrap(),
                        rng.next_u64() as u16,
                    ));
                }
                tracker
                    .step_with_candidates(&fv, &cands, &optics, gyro, &mut backend)
                    .unwrap()
            } else {
                tracker.step(&fv, &optics, gyro, &mut backend).unwrap()
            };

            if out.track_id != prev_id {
                if out.track_id != 0 && prev_id != 0 {
                    assert!(
                        out.track_id > prev_id,
                        "track_id must be strictly monotonic"
                    );
                }
                anchored_this_track = false;
                prev_id = out.track_id;
            }

            if rng.next_u64().is_multiple_of(16) {
                let z = rng.next_u64() % 50_000_000;
                if tracker.anchor_target_distance_um(z, rng.next_u64() as u16, &optics) {
                    anchored_this_track = true;
                }
            }

            // Universal structural invariants on EVERY step output.
            assert_eq!(out.state.has_active_track(), out.track_id != 0);
            assert_eq!(out.state.has_active_track(), out.target_kind.is_some());
            assert!(out.cost.latency_ms.is_finite() && out.cost.latency_ms >= 0.0);
            assert!(out.cost.energy_uj.is_finite() && out.cost.energy_uj >= 0.0);
            let rcos = out.reframe_cosine();
            assert!(rcos.is_finite() && (0.0..=1.0).contains(&rcos));
            assert!(out.reframe_depth_ratio().is_finite() && out.reframe_depth_ratio() > 0.0);

            if out.state == TrackState::CoastingOccluded
                && pre_state.has_active_track()
                && out.track_id == pre_id
            {
                assert_eq!(
                    *tracker.appearance_template(),
                    pre_tpl,
                    "seq {seq}: template mutated during CoastingOccluded!"
                );
                assert!(out.cross_zone.is_empty());
            }
            if out.target_kind == Some(TargetKind::GenericTap) && !anchored_this_track {
                assert!(!out.size_prior.is_active());
            }
            if out.size_prior.is_active() {
                assert!(out.size_prior.is_coarse_backup);
                assert!(
                    out.size_prior.z_est_um >= 20_000 && out.size_prior.z_est_um <= 200_000_000
                );
                assert!(out.size_prior.sigma_um >= 1_000 && out.size_prior.sigma_um <= 200_000_000);
                let (dz, sdz) = out.size_prior.newtonian_image_shift_um(focal).unwrap();
                assert!(dz.is_finite() && sdz.is_finite());
            }
            if let Some(pr) = pdaf {
                for a in out.cross_zone.as_slice() {
                    assert!(pr.contains_point(a.center));
                    assert!(
                        a.rect.x0_q16 >= pr.x0_q16
                            && a.rect.x1_q16 <= pr.x1_q16
                            && a.rect.y0_q16 >= pr.y0_q16
                            && a.rect.y1_q16 <= pr.y1_q16
                    );
                    assert!(a.same_object_conf_q16 <= Q16_ONE as u16);
                }
                if out.in_pdaf_zone {
                    assert!(out.cross_zone.is_empty());
                    assert_eq!(out.frames_since_inner_pdaf, 0);
                }
            } else {
                assert!(!out.in_pdaf_zone);
                assert!(out.cross_zone.is_empty());
            }

            if rng.next_u64().is_multiple_of(7) && out.mask.roi.is_valid() {
                let mut proj = TileMaskProjection::default();
                let tr = rng.range_usize(1, 16);
                let tc = rng.range_usize(1, 16);
                out.mask
                    .project_to_full_frame_tiles(tr, tc, &mut proj)
                    .unwrap();
                for i in 0..(tr * tc) {
                    assert!(proj.effective_weight[i] <= proj.subject_weight[i]);
                }
            }
        }
    }
    assert!(total_steps >= 5_000);
}

#[test]
fn extreme_whip_pan_config_and_unvalidated_public_kalman_ray_entrypoints_never_overflow() {
    use gr_af_vision::tracker::{
        compute_ray_pair, estimate_size_distance_prior, point_to_ray_tan_q16,
        predict_gyro_shift_q16, KalmanBox2D, PhaseScaleAnchor, SizeAnchorSource, SizePriorInput,
        WhipPanDetector,
    };

    let optics = TrackerOptics::from_mm(26.0, 23.5, 15.6, None).unwrap();

    // P1-1a: `u64::MAX` whip-pan thresholds must never overflow or falsely flush calm/brisk tracks.
    for (spd, swp) in [
        (u64::MAX, u64::MAX),
        (u64::MAX - 1, 1),
        (u64::MAX / 3 * 2, u64::MAX),
        (1, u64::MAX),
    ] {
        let cfg = TrackerConfig {
            whip_pan_speed_urad_s: spd,
            whip_pan_sweep_urad: swp,
            ..TrackerConfig::DEFAULT
        };
        let mut tr = SubjectTracker::new(cfg).unwrap();
        let o0 = tr
            .step_gyro_only(&optics, GyroSample::stationary(16_000))
            .unwrap();
        assert!(!o0.whip_pan_reset);
        let o1 = tr
            .step_gyro_only(
                &optics,
                GyroSample {
                    omega_pitch_urad_s: 100_000_000,
                    omega_yaw_urad_s: -100_000_000,
                    omega_roll_urad_s: 100_000_000,
                    dt_us: u32::MAX,
                },
            )
            .unwrap();
        if spd == u64::MAX && swp == u64::MAX {
            assert!(!o1.whip_pan_reset);
        }

        let mut wp = WhipPanDetector::new();
        let _ = wp.observe(
            GyroSample {
                omega_pitch_urad_s: i64::MIN,
                omega_yaw_urad_s: i64::MIN,
                omega_roll_urad_s: i64::MIN,
                dt_us: u32::MAX,
            },
            &cfg,
        );
    }

    // P1-1b: Direct public calls on unvalidated extreme `TrackerOptics` & `GyroSample` never panic.
    let bad_optics = [
        TrackerOptics {
            focal_length_um: 0,
            sensor_w_um: u32::MAX,
            sensor_h_um: u32::MAX,
            aperture_x100: 0,
            pdaf_coverage_rect: None,
            pdaf_grid_rows: 0,
            pdaf_grid_cols: 255,
        },
        TrackerOptics {
            focal_length_um: 1,
            sensor_w_um: u32::MAX,
            sensor_h_um: u32::MAX,
            aperture_x100: u32::MAX,
            pdaf_coverage_rect: None,
            pdaf_grid_rows: 8,
            pdaf_grid_cols: 8,
        },
        TrackerOptics {
            focal_length_um: u32::MAX,
            sensor_w_um: 1,
            sensor_h_um: 0,
            aperture_x100: 280,
            pdaf_coverage_rect: None,
            pdaf_grid_rows: 8,
            pdaf_grid_cols: 8,
        },
    ];
    let bad_gyros = [
        GyroSample {
            omega_pitch_urad_s: i64::MIN,
            omega_yaw_urad_s: i64::MIN,
            omega_roll_urad_s: i64::MIN,
            dt_us: u32::MAX,
        },
        GyroSample {
            omega_pitch_urad_s: i64::MAX,
            omega_yaw_urad_s: i64::MAX,
            omega_roll_urad_s: i64::MAX,
            dt_us: 1_000_000,
        },
    ];
    let corners = [
        PointQ16::new(0, 0),
        PointQ16::new(Q16_ONE as u16, Q16_ONE as u16),
        PointQ16::new(0, Q16_ONE as u16),
        PointQ16::CENTER,
    ];
    for bo in &bad_optics {
        for &pa in &corners {
            let _ = point_to_ray_tan_q16(pa, bo);
            for &pb in &corners {
                let r = compute_ray_pair(pa, pb, bo);
                assert!(r.cos_delta_q15 <= Q15_UNIT);
                assert!(r.depth_ratio_q15 >= 1);
                assert!(r.angle_mrad <= 3_142);
            }
            for &bg in &bad_gyros {
                let (dx, dy) = predict_gyro_shift_q16(pa, bo, bg);
                assert!(dx.abs() <= (Q16_ONE as i32) * 4);
                assert!(dy.abs() <= (Q16_ONE as i32) * 4);
            }
        }
        let mut kf = KalmanBox2D::new();
        kf.init(RectQ16::new(100, 100, 65_400, 65_400).unwrap());
        for &bg in &bad_gyros {
            let p = kf.predict(bo, bg, false);
            assert!(p.bbox.is_valid());
            let pc = kf.predict(bo, bg, true);
            assert!(pc.bbox.is_valid());
        }
    }

    // P3-1: Long-lens (`f = 200 mm`) floor `z_est_um >= max(MIN_SIZE_PRIOR_Z_UM, f + f/20)` holds
    // across `PhaseAnchoredTap` and `InterPupillary` as well as standard pinhole paths.
    let tele = TrackerOptics::from_mm(200.0, 36.0, 24.0, None).unwrap();
    let expected_floor_um = 200_000u64 + 10_000u64; // 210 mm > MIN_SIZE_PRIOR_Z_UM (20 mm)
    let tap_prior = estimate_size_distance_prior(
        &SizePriorInput {
            kind: TargetKind::GenericTap,
            target_box: RectQ16::new(0, 0, 65_535, 65_535).unwrap(),
            head_or_face_box: None,
            person_box: None,
            left_eye: None,
            right_eye: None,
            track_conf_q16: 55_000,
            phase_anchor: Some(PhaseScaleAnchor {
                z_anchor_um: 50_000,
                ref_scale_q16: 1_000,
                ref_focal_um: 200_000,
                confidence_q16: 55_000,
                age_frames: 0,
            }),
        },
        &tele,
    );
    assert_eq!(tap_prior.source, SizeAnchorSource::PhaseAnchoredTap);
    assert_eq!(tap_prior.z_est_um, expected_floor_um);

    let wide_tele = TrackerOptics::from_mm(200.0, 200.0, 150.0, None).unwrap();
    let ipd_prior = estimate_size_distance_prior(
        &SizePriorInput {
            kind: TargetKind::Eye(EyeSide::Left),
            target_box: RectQ16::new(10_000, 20_000, 18_000, 26_000).unwrap(),
            head_or_face_box: None,
            person_box: None,
            left_eye: Some(EyeKeypoint {
                side: EyeSide::Left,
                center: PointQ16::new(2_000, 32_768),
                bbox: RectQ16::new(1_000, 30_000, 3_000, 35_000).unwrap(),
                score_q16: 60_000,
            }),
            right_eye: Some(EyeKeypoint {
                side: EyeSide::Right,
                center: PointQ16::new(63_500, 32_768),
                bbox: RectQ16::new(62_500, 30_000, 64_500, 35_000).unwrap(),
                score_q16: 60_000,
            }),
            track_conf_q16: 60_000,
            phase_anchor: None,
        },
        &wide_tele,
    );
    assert_eq!(ipd_prior.source, SizeAnchorSource::InterPupillary);
    assert!(ipd_prior.z_est_um >= expected_floor_um);
}

#[test]
fn external_embed_preserves_track_id_across_eye_face_head_transitions_and_ranks_same_basis() {
    // P1-2 regression: caller-supplied `embed_q7` must stay in its own re-ID basis across
    // `Eye -> Face` (blink), `Face -> Head -> Person -> Eye` hierarchy transitions, `Eye -> Eye`
    // candidate disambiguation, omission fallback (`embed_q7: None`), and impostor rejection.
    let mut canvas = RgbCanvas::new(160, 120, [72, 78, 86]);
    canvas.fill_rect_norm(0.34, 0.55, 0.66, 0.94, [48, 92, 150]);
    canvas.fill_rect_norm(0.39, 0.27, 0.61, 0.57, [215, 170, 145]);
    canvas.fill_rect_norm(0.44, 0.38, 0.46, 0.40, [24, 20, 18]);
    canvas.fill_rect_norm(0.54, 0.38, 0.56, 0.40, [24, 20, 18]);
    let view = canvas.view();
    let optics = TrackerOptics::from_mm(26.0, 23.5, 15.6, None).unwrap();
    let mut backend = ClassicalMaskBackend::new().with_eye_refinement(false);
    let cfg = TrackerConfig {
        detect_interval_us: 0,
        event_gated_skip: false,
        ..TrackerConfig::DEFAULT
    };
    let mut tracker = SubjectTracker::new(cfg).unwrap();

    let mut ext_a = [0i8; EMBED_DIM];
    ext_a[EMBED_DIM - 1] = 127;
    let mut ext_b = [0i8; EMBED_DIM];
    ext_b[0] = 127; // Orthogonal impostor (`cos == 0 < occlusion_sim_thr_q15`).

    let face_box = RectQ16::from_norm(0.39, 0.27, 0.61, 0.57).unwrap();
    let body_box = RectQ16::from_norm(0.34, 0.55, 0.66, 0.94).unwrap();
    let le = EyeKeypoint {
        side: EyeSide::Left,
        center: PointQ16::from_norm(0.45, 0.39).unwrap(),
        bbox: RectQ16::from_norm(0.42, 0.37, 0.48, 0.41).unwrap(),
        score_q16: 58_000,
    };
    let re = EyeKeypoint {
        side: EyeSide::Right,
        center: PointQ16::from_norm(0.55, 0.39).unwrap(),
        bbox: RectQ16::from_norm(0.52, 0.37, 0.58, 0.41).unwrap(),
        score_q16: 56_000,
    };

    // Frame 0: Face with bilateral eyes + caller `ext_a` -> promotes & locks onto `Eye(Left)`.
    let mut c0 = SubjectCandidate::new(TargetKind::Face, face_box, 58_000);
    c0.embed_q7 = Some(ext_a);
    c0.left_eye = Some(le);
    c0.right_eye = Some(re);
    c0.person_box = Some(body_box);
    let o0 = tracker
        .step_with_candidates(
            &view,
            &[c0],
            &optics,
            GyroSample::stationary(16_667),
            &mut backend,
        )
        .unwrap();
    assert_eq!(o0.state, TrackState::Locked);
    assert_eq!(o0.target_kind, Some(TargetKind::Eye(EyeSide::Left)));
    let id0 = o0.track_id;

    // Frame 1: Subject blinks -> same Face without eyes + identical `ext_a` must stay `Locked`!
    let mut c1 = SubjectCandidate::new(TargetKind::Face, face_box, 57_000);
    c1.embed_q7 = Some(ext_a);
    c1.person_box = Some(body_box);
    let o1 = tracker
        .step_with_candidates(
            &view,
            &[c1],
            &optics,
            GyroSample::stationary(16_667),
            &mut backend,
        )
        .unwrap();
    assert_eq!(o1.state, TrackState::Locked);
    assert_eq!(o1.track_id, id0);
    assert_eq!(o1.target_kind, Some(TargetKind::Face));
    assert!(o1.appearance_sim_q15 > 32_000);

    // Frame 2: Eyes re-open + nearby competing Face with `ext_b` -> ranks & locks `ext_a` Eye!
    let mut impostor = SubjectCandidate::new(TargetKind::Face, face_box, 59_000);
    impostor.embed_q7 = Some(ext_b);
    impostor.left_eye = Some(le);
    impostor.right_eye = Some(re);
    let o2 = tracker
        .step_with_candidates(
            &view,
            &[impostor, c0],
            &optics,
            GyroSample::stationary(16_667),
            &mut backend,
        )
        .unwrap();
    assert_eq!(o2.state, TrackState::Locked);
    assert_eq!(o2.track_id, id0);
    assert_eq!(o2.target_kind, Some(TargetKind::Eye(EyeSide::Left)));
    assert!(o2.appearance_sim_q15 > 32_000);

    // Frame 3: Head turn (`TargetKind::Head` + `ext_a`) -> preserves `id0`.
    let mut c3 = SubjectCandidate::new(TargetKind::Head, face_box, 54_000);
    c3.embed_q7 = Some(ext_a);
    c3.person_box = Some(body_box);
    let o3 = tracker
        .step_with_candidates(
            &view,
            &[c3],
            &optics,
            GyroSample::stationary(16_667),
            &mut backend,
        )
        .unwrap();
    assert_eq!(o3.state, TrackState::Locked);
    assert_eq!(o3.track_id, id0);
    assert_eq!(o3.target_kind, Some(TargetKind::Head));

    // Frame 4: Back to `Eye` with `embed_q7` omitted (`None`) -> unclobbered backend fallback works,
    // and Frame 5: sole orthogonal impostor `ext_b` triggers `CoastingOccluded` (frozen `ext_a`),
    // then Frame 6: `ext_a` Face (no eyes) re-acquires the exact same `id0`!
    let mut c4_no_ext = c0;
    c4_no_ext.embed_q7 = None;
    let o4 = tracker
        .step_with_candidates(
            &view,
            &[c4_no_ext],
            &optics,
            GyroSample::stationary(16_667),
            &mut backend,
        )
        .unwrap();
    assert_eq!(o4.state, TrackState::Locked);
    assert_eq!(o4.track_id, id0);

    let o5 = tracker
        .step_with_candidates(
            &view,
            &[impostor],
            &optics,
            GyroSample::stationary(50_000),
            &mut backend,
        )
        .unwrap();
    assert_eq!(o5.state, TrackState::CoastingOccluded);
    assert_eq!(o5.track_id, id0);

    let o6 = tracker
        .step_with_candidates(
            &view,
            &[c1],
            &optics,
            GyroSample::stationary(50_000),
            &mut backend,
        )
        .unwrap();
    assert_eq!(o6.state, TrackState::Locked);
    assert_eq!(o6.track_id, id0);
    assert_eq!(o6.target_kind, Some(TargetKind::Face));
}

#[test]
fn gyro_propagation_translates_reindexes_and_drops_exited_cross_zone_anchors() {
    // P1-3 regression: intermediate `step` / `step_gyro_only` frames must translate cached
    // `CrossZoneLink` anchors with camera ego-motion, re-index onto `pdaf_grid_{rows,cols}` with
    // deduplication, and drop/compact anchors as soon as they pan out of `pdaf_coverage_rect`
    // (never leaving stale inner-zone coordinates pinned over background).
    let pdaf = RectQ16::from_norm(0.18, 0.12, 0.82, 0.88).unwrap();
    let optics = TrackerOptics::from_mm(18.3, 23.5, 15.6, Some(pdaf))
        .unwrap()
        .with_pdaf_grid(8, 8)
        .unwrap();
    let cfg = TrackerConfig {
        detect_interval_us: 200_000,
        event_gated_skip: true,
        ..TrackerConfig::DEFAULT
    };
    let mut tracker = SubjectTracker::new(cfg).unwrap();
    let mut backend = ClassicalMaskBackend::new();

    // Frame 0 (full detect): outer-right head (`x = 0.86 > 0.82`) with attached torso reaching
    // slightly into the right column of `pdaf_coverage_rect` (`x ≈ 0.76..0.82`).
    let mut canvas = RgbCanvas::new(192, 144, [42, 50, 62]);
    // Wide torso `[0.75, 0.97]` so its left edge overlaps `pdaf` (`[0.18, 0.82]`) at `x ≈ 0.78`.
    canvas.fill_rect_norm(0.75, 0.50, 0.97, 0.86, [178, 68, 56]);
    canvas.fill_rect_norm(0.78, 0.23, 0.94, 0.49, [216, 170, 144]);
    let view = canvas.view();

    let head = RectQ16::from_norm(0.78, 0.23, 0.94, 0.49).unwrap();
    let body = RectQ16::from_norm(0.75, 0.23, 0.97, 0.86).unwrap();
    let mut cand = SubjectCandidate::new(TargetKind::Head, head, 58_000);
    cand.person_box = Some(body);

    let o0 = tracker
        .step_with_candidates(
            &view,
            &[cand],
            &optics,
            GyroSample::stationary(16_667),
            &mut backend,
        )
        .unwrap();
    assert!(!o0.in_pdaf_zone);
    assert!(
        !o0.cross_zone.is_empty(),
        "expected initial torso anchor inside right edge of pdaf_coverage_rect"
    );
    let init_x = o0.cross_zone.anchors[0].center.x_q16;
    let init_col = o0.cross_zone.anchors[0].tile_col;
    assert!(pdaf.contains_point(o0.cross_zone.anchors[0].center));

    // Step 1: Small camera pan right (`omega_yaw > 0` -> world shifts LEFT into `pdaf_rect`):
    // cached anchor translates left, stays inside `pdaf_rect`, updates `tile_col`, keeps unique tiles,
    // and runs in < 0.05 ms with 0 pixel reads.
    let pan_right = GyroSample::from_pitch_yaw(0.0, 1.5, 20_000).unwrap();
    let o1 = tracker.step_gyro_only(&optics, pan_right).unwrap();
    assert!(!o1.ran_detection && o1.cost.latency_ms < 0.05);
    assert!(!o1.cross_zone.is_empty());
    let shifted_left_x = o1.cross_zone.anchors[0].center.x_q16;
    assert!(
        shifted_left_x < init_x,
        "panning right must shift cached anchor left ({shifted_left_x} < {init_x})"
    );
    assert!(o1.cross_zone.anchors[0].tile_col <= init_col);
    for (i, a) in o1.cross_zone.as_slice().iter().enumerate() {
        assert!(pdaf.contains_point(a.center));
        assert!(a.rect.contains_point(a.center));
        for b in &o1.cross_zone.as_slice()[i + 1..] {
            assert_ne!((a.tile_row, a.tile_col), (b.tile_row, b.tile_col));
        }
    }

    // Steps 2..5: Camera pans left (`omega_yaw < 0` -> world shifts RIGHT by > 0.12 total) so the
    // entire torso exits `pdaf_coverage_rect` (`x > 0.82`) — even while `target_box` clamps against
    // the right frame border, all exited anchors MUST be dropped (`cross_zone.is_empty()`)!
    let pan_left = GyroSample::from_pitch_yaw(0.0, -1.8, 20_000).unwrap();
    let mut last = o1;
    for _ in 0..4 {
        last = tracker
            .step(&view, &optics, pan_left, &mut backend)
            .unwrap();
        assert!(!last.ran_detection && last.cost.latency_ms < 0.05);
        for a in last.cross_zone.as_slice() {
            assert!(pdaf.contains_point(a.center));
            assert!(a.center.x_q16 < pdaf.x1_q16);
        }
    }
    assert!(
        last.cross_zone.is_empty(),
        "cached cross-zone anchors must be flushed once torso pans past pdaf_coverage_rect, got {:?}",
        last.cross_zone.as_slice()
    );
}

#[test]
fn roi_crop_high_res_mask_syncs_spatial_template_without_drift() {
    // Regression: when a high-resolution `32×32` ISP AF-ROI crop with rich local gradient contrast
    // is paired via `ClassicalMaskBackend::with_roi_crop` with a smoother low-res full-frame
    // viewfinder thumbnail (whose nearby background carries stronger coarse gradients), the
    // tracker must keep the locked box pinned on the stationary subject (`IoU >= 0.90`, 0 drops)
    // while still masking a foreground obstacle strip inside the `32×32` crop.
    const W: usize = 64;
    const H: usize = 48;
    let mut thumb = vec![0u8; W * H * 3];
    for y in 0..H {
        for x in 0..W {
            let o = (y * W + x) * 3;
            let in_subj = (24..40).contains(&x) && (16..32).contains(&y);
            if in_subj {
                // Smooth low-pass subject appearance on coarse thumbnail.
                thumb[o] = 148;
                thumb[o + 1] = 122;
                thumb[o + 2] = 104;
            } else {
                // Spatially varying neighboring background that used to lure crop-domain templates.
                let gx = ((x * 5) % 90) as u8;
                let gy = ((y * 7) % 70) as u8;
                thumb[o] = 85u8.saturating_add(gx);
                thumb[o + 1] = 80u8.saturating_add(gy);
                thumb[o + 2] = 75u8.saturating_add(gx / 2);
            }
        }
    }
    let mut crop32 = vec![0u8; 32 * 32 * 3];
    for y in 0..32usize {
        for x in 0..32usize {
            let o = (y * 32 + x) * 3;
            // Strong local vertical gradient across the 32x32 crop + bright cyan obstacle bar.
            if (14..17).contains(&x) {
                crop32[o] = 30;
                crop32[o + 1] = 240;
                crop32[o + 2] = 245;
            } else {
                let d = if y < 16 { 42i16 } else { -42i16 };
                crop32[o] = (148i16 + d) as u8;
                crop32[o + 1] = (122i16 + d / 2) as u8;
                crop32[o + 2] = (104i16 + d / 2) as u8;
            }
        }
    }

    let roi = RectQ16::from_norm(24.0 / 64.0, 16.0 / 48.0, 40.0 / 64.0, 32.0 / 48.0).unwrap();
    let optics = TrackerOptics::from_camera_profile(&gr_af_core::profiles::RICOH_GR4).unwrap();
    let mut tracker = SubjectTracker::new(TrackerConfig::DEFAULT).unwrap();
    let thumb_view = FrameView::from_rgb(&thumb, W, H).unwrap();
    let crop_view = FrameView::from_rgb(&crop32, 32, 32).unwrap();

    let mut b0 = ClassicalMaskBackend::new().with_roi_crop(roi, crop_view);
    let init = tracker
        .select_tap(&thumb_view, TapRequest::from_box(roi), &optics, &mut b0)
        .unwrap();
    assert_eq!(init.state, TrackState::Locked);
    // Verify high-res crop template sync is billed cleanly (> bare 410k classical-only cycles)
    // and the bright cyan obstacle bar column (col 7 = pixels 14..16) is flagged strongly above
    // surrounding clean subject columns.
    assert!(
        init.cost.cycles_est >= 585_000,
        "with_roi_crop must bill full-frame template sync cycles, got {}",
        init.cost.cycles_est
    );
    let assert_bar_masked = |m: &SubjectMaskGrid, label: &str| {
        let bar_obs: u32 = (2..14)
            .map(|r| u32::from(m.obstacle_ignore[r * 16 + 7]))
            .sum();
        let clean_obs: u32 = (2..14)
            .map(|r| u32::from(m.obstacle_ignore[r * 16 + 3]))
            .sum();
        assert!(
            bar_obs >= 12 * 120 && clean_obs == 0,
            "{label}: expected cyan obstacle bar col 7 masked (bar_obs={bar_obs}, clean_obs={clean_obs})"
        );
    };
    assert_bar_masked(&init.mask, "init");

    let still = GyroSample::stationary(85_000);
    let mut cur_roi = init.target_box;
    for step in 0..12 {
        let mut bi = ClassicalMaskBackend::new().with_roi_crop(cur_roi, crop_view);
        let out = tracker.step(&thumb_view, &optics, still, &mut bi).unwrap();
        assert_eq!(out.state, TrackState::Locked, "dropped at step {step}");
        assert!(
            out.target_box.iou_q16(roi) >= 58_982,
            "stationary ROI drifted at step {step}: iou_q16={}",
            out.target_box.iou_q16(roi)
        );
        assert_bar_masked(&out.mask, "step");
        cur_roi = out.target_box;
    }
}

#[test]
fn mask_embed_head_moe_negative_parse_cases_and_owned_equivalence() {
    use gr_af_vision::afnn::container::compute_afnn_crc32;
    use gr_af_vision::tracker::{
        write_grmk_header_and_crc, OwnedMaskEmbedHead, MASK_HEAD_FLAG_MOE, MASK_HEAD_FLAG_RESIDUAL,
        MASK_HEAD_MAX_SRAM_BYTES, MASK_HEAD_STEM_CIN,
    };

    let resign = |buf: &mut [u8]| {
        buf[12..16].fill(0);
        let crc = compute_afnn_crc32(buf);
        buf[12..16].copy_from_slice(&crc.to_le_bytes());
    };

    // 1. Spec rejects invalid `num_experts` in `{0, 2, 3, 5, 20}`.
    for bad_e in [0u8, 2, 3, 5, 20] {
        let bad = MaskEmbedSpec {
            channels: 16,
            num_blocks: 1,
            num_experts: bad_e,
            residual: true,
            eye_score_thr_q16: 39_321,
        };
        assert!(bad.validate().is_err(), "expected E={bad_e} rejected");
        assert!(bad.container_bytes().is_err());
    }

    // 2. Valid 4-expert container + `OwnedMaskEmbedHead` O(1) borrow equivalence.
    let moe_spec = MaskEmbedSpec {
        channels: 16,
        num_blocks: 1,
        num_experts: 4,
        residual: true,
        eye_score_thr_q16: 39_321,
    };
    let mut valid_moe = vec![0u8; moe_spec.container_bytes().unwrap()];
    write_grmk_header_and_crc(&mut valid_moe, moe_spec).unwrap();
    let parsed = MaskEmbedHead::from_bytes(&valid_moe, MASK_HEAD_MAX_SRAM_BYTES).unwrap();
    let owned =
        OwnedMaskEmbedHead::from_bytes(valid_moe.clone(), MASK_HEAD_MAX_SRAM_BYTES).unwrap();
    assert_eq!(parsed.spec(), owned.as_head().spec());
    assert_eq!(parsed.crc32(), owned.as_head().crc32());
    assert_eq!(parsed.sram_bytes(), owned.as_head().sram_bytes());

    // 3. Header `num_experts` in `{0, 1, 3, 5, 20}` with `MASK_HEAD_FLAG_MOE` set must fail closed.
    for bad_e in [0u8, 1, 3, 5, 20] {
        let mut raw = valid_moe.clone();
        raw[26] = bad_e;
        resign(&mut raw);
        assert!(
            MaskEmbedHead::from_bytes(&raw, MASK_HEAD_MAX_SRAM_BYTES).is_err(),
            "expected MOE header raw[26]={bad_e} rejected"
        );
        assert!(OwnedMaskEmbedHead::from_bytes(raw, MASK_HEAD_MAX_SRAM_BYTES).is_err());
    }

    // 4. `MASK_HEAD_FLAG_MOE` off with `raw[26] != 0` must fail closed.
    let dense_spec = MaskEmbedSpec {
        channels: 16,
        num_blocks: 1,
        num_experts: 1,
        residual: true,
        eye_score_thr_q16: 39_321,
    };
    let mut dense = vec![0u8; dense_spec.container_bytes().unwrap()];
    write_grmk_header_and_crc(&mut dense, dense_spec).unwrap();
    assert_eq!(
        u16::from_le_bytes([dense[6], dense[7]]),
        MASK_HEAD_FLAG_RESIDUAL
    );
    let mut dense_nonzero_e = dense.clone();
    dense_nonzero_e[26] = 4;
    resign(&mut dense_nonzero_e);
    assert!(MaskEmbedHead::from_bytes(&dense_nonzero_e, MASK_HEAD_MAX_SRAM_BYTES).is_err());

    // 5. `MASK_HEAD_FLAG_MOE` on with non-zero reserved `raw[27]` must fail closed.
    let mut moe_bad_rsv = valid_moe.clone();
    assert_ne!(
        u16::from_le_bytes([moe_bad_rsv[6], moe_bad_rsv[7]]) & MASK_HEAD_FLAG_MOE,
        0
    );
    moe_bad_rsv[27] = 1;
    resign(&mut moe_bad_rsv);
    assert!(MaskEmbedHead::from_bytes(&moe_bad_rsv, MASK_HEAD_MAX_SRAM_BYTES).is_err());

    // 6. Router bias `i32` overflow and forbidden `-128` weight inside expert `1` must fail closed.
    let c = usize::from(moe_spec.channels); // 16
    let e = usize::from(moe_spec.num_experts); // 4
    let pad8 = |n: usize| (n + 7) & !7;
    let conv_bytes = |w: usize, cout: usize| pad8(w) + pad8(cout * 12);
    let stem_bytes = conv_bytes(MASK_HEAD_STEM_CIN * c, c);
    let router_w_off = 32 + stem_bytes;
    let router_b_off = router_w_off + pad8(e * c);
    let mut bad_router_bias = valid_moe.clone();
    // Exact boundary: `i32::MAX - 128 * 127 * c` passes; `+ 1` MUST fail closed with overflow.
    let max_ok_bias = (i64::from(i32::MAX) - 128 * 127 * (c as i64)) as i32;
    bad_router_bias[router_b_off..router_b_off + 4].copy_from_slice(&max_ok_bias.to_le_bytes());
    resign(&mut bad_router_bias);
    assert!(MaskEmbedHead::from_bytes(&bad_router_bias, MASK_HEAD_MAX_SRAM_BYTES).is_ok());
    bad_router_bias[router_b_off..router_b_off + 4]
        .copy_from_slice(&(max_ok_bias + 1).to_le_bytes());
    resign(&mut bad_router_bias);
    assert!(MaskEmbedHead::from_bytes(&bad_router_bias, MASK_HEAD_MAX_SRAM_BYTES).is_err());

    let exp0_off = router_b_off + pad8(e * 4);
    let dw_bytes = conv_bytes(9 * c, c);
    let pw_bytes = conv_bytes(c * c, c);
    let mout_bytes = conv_bytes(c * 4, 4);
    let exp1_off = exp0_off + dw_bytes + pw_bytes + mout_bytes;
    // Verify `exp1_off + 3` truly lands inside expert 1's weight slice (`+127` ok, `-128` rejected).
    let mut bad_exp1_w = valid_moe.clone();
    bad_exp1_w[exp1_off + 3] = 127u8;
    resign(&mut bad_exp1_w);
    assert!(MaskEmbedHead::from_bytes(&bad_exp1_w, MASK_HEAD_MAX_SRAM_BYTES).is_ok());
    bad_exp1_w[exp1_off + 3] = (-128i8) as u8;
    resign(&mut bad_exp1_w);
    assert!(MaskEmbedHead::from_bytes(&bad_exp1_w, MASK_HEAD_MAX_SRAM_BYTES).is_err());
    assert!(OwnedMaskEmbedHead::from_bytes(bad_exp1_w, MASK_HEAD_MAX_SRAM_BYTES).is_err());
}

#[test]
fn isoluminant_fence_detection_mask_realignment_and_guard_band() {
    // Periodic isoluminant galvanized vertical slats ([186, 192, 196], |dY| ~ 14 vs fair skin
    // [212, 162, 132], large chroma gap) crossing a moving portrait on a 128x96 live-view frame.
    let render = |cx: f64| {
        let mut c = RgbCanvas::new(128, 96, [82, 92, 104]);
        c.draw_portrait(cx, 0.42, 0.16, 0.18, [38, 62, 108]);
        for x in (4..128).step_by(8) {
            c.fill_rect_px(x, 0, x + 2, 96, [186, 192, 196]);
        }
        for y in (4..96).step_by(8) {
            c.fill_rect_px(0, y, 128, y + 1, [186, 192, 196]);
        }
        c
    };
    let optics = apsc_optics(18.3, Some(inner_63_pdaf()));
    let mut backend = ClassicalMaskBackend::new();
    let mut tracker = SubjectTracker::new(TrackerConfig::DEFAULT).unwrap();

    // Frame-0 detection locks directly onto the face behind the periodic fence mesh.
    let f0 = render(0.40);
    let o0 = tracker
        .step(
            &f0.view(),
            &optics,
            GyroSample::stationary(16_667),
            &mut backend,
        )
        .unwrap();
    assert_eq!(o0.state, TrackState::Locked);
    assert_eq!(o0.target_kind, Some(TargetKind::Face));
    assert!(
        o0.mask.mean_obstacle_q8() >= 48,
        "isoluminant fence slats must be flagged as obstacles, got {}",
        o0.mask.mean_obstacle_q8()
    );

    // Advance the portrait horizontally across several frames so Kalman builds positive velocity,
    // then inspect an inter-detection fast-propagation frame (`!ran_detection`): the mask must
    // stay aligned with the stationary fence bars (zero subject weight on bar cells) under 0.05 ms.
    let mut checked_fast = false;
    for fi in 1..=10 {
        let cx = 0.40 + (fi as f64) * 0.008;
        let frame = render(cx);
        let fv = frame.view();
        let o = tracker
            .step(&fv, &optics, GyroSample::stationary(16_667), &mut backend)
            .unwrap();
        assert!(o.state.has_active_track(), "lost track at frame {fi}");
        if fi >= 5 && !o.ran_detection && o.state == TrackState::Locked {
            assert!(
                o.cost.latency_ms < 0.05,
                "fast realign step exceeded 0.05 ms: {}",
                o.cost.latency_ms
            );
            let roi = o.target_box;
            let mut bar_cells = 0usize;
            for r in 2..14usize {
                let py = (u32::from(roi.y0_q16)
                    + (u32::from(roi.height_q16()) * (2 * r as u32 + 1)) / 32)
                    as u16;
                for col in 2..14usize {
                    let px = (u32::from(roi.x0_q16)
                        + (u32::from(roi.width_q16()) * (2 * col as u32 + 1)) / 32)
                        as u16;
                    let (ix, iy) = fv.q16_to_px(px, py);
                    let on_bar = (ix >= 4 && (ix - 4) % 8 < 2) || (iy >= 4 && (iy - 4) % 8 == 0);
                    if on_bar {
                        bar_cells += 1;
                        assert_eq!(
                            o.mask.subject_at(r, col),
                            0,
                            "stationary bar cell ({r},{col}) leaked subject weight on frame {fi}"
                        );
                    }
                }
            }
            assert!(
                bar_cells > 0,
                "expected fence bar cells inside ROI on frame {fi}"
            );
            checked_fast = true;
        }
    }
    assert!(
        checked_fast,
        "expected at least one fast-propagation frame after velocity ramp"
    );
}

#[test]
fn occlusion_reacquisition_snaps_off_occluder_and_clip_preserves_velocity() {
    let optics = apsc_optics(18.3, Some(inner_63_pdaf()));
    let mut backend = ClassicalMaskBackend::new();
    let mut tracker = SubjectTracker::new(every_frame_cfg()).unwrap();
    let dt = 33_333u32;

    // Walk smoothly rightward toward a vertical pole at x in [0.46, 0.56].
    let mut last_vx = 0i32;
    for fi in 0..6 {
        let cx = 0.30 + (fi as f64) * 0.02;
        let mut c = RgbCanvas::new(128, 96, [75, 85, 95]);
        c.draw_portrait(cx, 0.42, 0.12, 0.14, [40, 68, 120]);
        let bbox = RectQ16::from_norm(cx - 0.06, 0.35, cx + 0.06, 0.49).unwrap();
        let cand = SubjectCandidate::new(TargetKind::Face, bbox, 52_000);
        let o = tracker
            .step_with_candidates(
                &c.view(),
                &[cand],
                &optics,
                GyroSample::stationary(dt),
                &mut backend,
            )
            .unwrap();
        assert_eq!(o.state, TrackState::Locked);
        last_vx = o.velocity_q16_per_s[0];
    }
    assert!(
        last_vx > 10_000,
        "expected positive rightward vx, got {last_vx}"
    );

    // Leading-edge partial clip (width drops 50% while height stays constant, pulling centroid
    // backward) must NOT reverse or collapse the positive pre-occlusion velocity.
    let mut clipped = RgbCanvas::new(128, 96, [75, 85, 95]);
    clipped.draw_portrait(0.42, 0.42, 0.12, 0.14, [40, 68, 120]);
    clipped.fill_rect_norm(0.42, 0.0, 0.56, 1.0, [118, 120, 124]);
    let clip_box = RectQ16::from_norm(0.36, 0.35, 0.42, 0.49).unwrap();
    let clip_out = tracker
        .step_with_candidates(
            &clipped.view(),
            &[SubjectCandidate::new(TargetKind::Face, clip_box, 52_000)],
            &optics,
            GyroSample::stationary(dt),
            &mut backend,
        )
        .unwrap();
    assert_eq!(clip_out.state, TrackState::Locked);
    assert!(
        clip_out.velocity_q16_per_s[0] >= last_vx * 4 / 5,
        "leading-edge clip reversed/dropped vx: before={last_vx}, after={}",
        clip_out.velocity_q16_per_s[0]
    );

    // Full occlusion behind the pole enters `CoastingOccluded`.
    let mut occ = RgbCanvas::new(128, 96, [75, 85, 95]);
    occ.fill_rect_norm(0.34, 0.0, 0.56, 1.0, [118, 120, 124]);
    let occ_out = tracker
        .step_with_candidates(
            &occ.view(),
            &[],
            &optics,
            GyroSample::stationary(dt),
            &mut backend,
        )
        .unwrap();
    assert_eq!(occ_out.state, TrackState::CoastingOccluded);

    // Re-emergence on the right side of the pole must snap `target_box` directly onto the verified
    // observation (never blending back onto the solid pole `[0.34, 0.56]`).
    let mut re = RgbCanvas::new(128, 96, [75, 85, 95]);
    re.draw_portrait(0.60, 0.42, 0.12, 0.14, [40, 68, 120]);
    re.fill_rect_norm(0.34, 0.0, 0.54, 1.0, [118, 120, 124]);
    let re_box = RectQ16::from_norm(0.55, 0.35, 0.65, 0.49).unwrap();
    let re_out = tracker
        .step_with_candidates(
            &re.view(),
            &[SubjectCandidate::new(TargetKind::Face, re_box, 52_000)],
            &optics,
            GyroSample::stationary(dt),
            &mut backend,
        )
        .unwrap();
    assert_eq!(re_out.state, TrackState::Locked);
    assert_eq!(re_out.target_box, re_box);
}

#[test]
fn warm_clutter_rejection_lateral_tail_trim_and_nyquist_eye_gate() {
    let mut backend = ClassicalMaskBackend::new();
    let mut cands = [SubjectCandidate::EMPTY; gr_af_vision::tracker::MAX_CANDIDATES];

    // (a) Warm beige wall with a slightly brighter skin-toned patch over a full-width dark floor
    //     (no laterally-bounded torso, no bilateral eyes) must not emit a false portrait candidate
    //     or false-promote a static tap to `SemanticTap`.
    let mut wall = RgbCanvas::new(128, 96, [188, 152, 124]);
    wall.fill_rect_norm(0.42, 0.30, 0.56, 0.46, [206, 160, 128]);
    wall.fill_rect_norm(0.0, 0.47, 1.0, 1.0, [68, 60, 54]);
    let (n_wall, _) = backend
        .detect_candidates(&wall.view(), None, &mut cands)
        .unwrap();
    assert_eq!(
        n_wall, 0,
        "warm wall over full-width floor must not false-detect"
    );
    let optics = apsc_optics(18.3, Some(inner_63_pdaf()));
    let mut tracker = SubjectTracker::new(TrackerConfig::DEFAULT).unwrap();
    let tap = tracker
        .select_tap(
            &wall.view(),
            TapRequest::point(PointQ16::from_norm(0.49, 0.38).unwrap()),
            &optics,
            &mut backend,
        )
        .unwrap();
    assert_ne!(
        tap.tap_regime,
        gr_af_vision::tracker::TapRegime::SemanticTap
    );

    // (b) Thin horizontal skin-toned appendage (e.g. neighbor's shaded neck/collar) bridged across
    //     a 1-cell gap beside a portrait face is trimmed so the face keeps its tight box & torso.
    let mut side = RgbCanvas::new(128, 96, [108, 118, 128]);
    side.draw_portrait(0.42, 0.44, 0.18, 0.24, [145, 32, 70]);
    side.fill_rect_norm(0.53, 0.42, 0.64, 0.46, [208, 158, 128]);
    let (n_side, _) = backend
        .detect_candidates(&side.view(), None, &mut cands)
        .unwrap();
    assert_eq!(n_side, 1, "expected trimmed portrait with attached torso");
    let b = cands[0].bbox.to_norm_f64();
    assert!(b[2] < 0.54, "lateral thin appendage was not trimmed: {b:?}");
    assert!(cands[0].person_box.is_some());

    // (c) Nyquist 24x20 classical eye gate: compact 18x16 px face suppresses sub-resolution eyes,
    //     while a resolved 32x28 px face detects crisp eyes.
    let mut small = RgbCanvas::new(128, 96, [70, 80, 92]);
    small.draw_portrait(0.50, 0.38, 0.14, 0.16, [36, 68, 124]);
    let (ns, _) = backend
        .detect_candidates(&small.view(), None, &mut cands)
        .unwrap();
    assert_eq!(ns, 1);
    assert!(cands[0].left_eye.is_none() && cands[0].right_eye.is_none());

    let mut large = RgbCanvas::new(160, 120, [70, 80, 92]);
    large.draw_portrait(0.50, 0.36, 0.24, 0.28, [36, 68, 124]);
    let (nl, _) = backend
        .detect_candidates(&large.view(), None, &mut cands)
        .unwrap();
    assert_eq!(nl, 1);
    assert!(cands[0].left_eye.is_some() || cands[0].right_eye.is_some());
}

#[test]
fn occlusion_coast_horizon_is_rate_invariant_30_to_240hz_and_sram_bounded() {
    assert!(SubjectTracker::state_sram_bytes() <= 2_560);
    let optics = apsc_optics(18.3, Some(inner_63_pdaf()));
    let mut vis = RgbCanvas::new(128, 96, [70, 80, 92]);
    vis.draw_portrait(0.50, 0.40, 0.16, 0.18, [36, 68, 124]);
    let blank = RgbCanvas::new(128, 96, [120, 122, 126]);
    let cfg = TrackerConfig::DEFAULT;
    let max_us = u64::from(cfg.max_coast_ms) * 1_000;

    for dt_us in [33_333u32, 16_667, 8_333, 4_167] {
        let mut backend = ClassicalMaskBackend::new();
        let mut tr = SubjectTracker::new(cfg).unwrap();
        let init = tr
            .step(
                &vis.view(),
                &optics,
                GyroSample::stationary(dt_us),
                &mut backend,
            )
            .unwrap();
        assert_eq!(init.state, TrackState::Locked);

        let mut coast_us = 0u64;
        let mut lost = false;
        for _ in 0..400 {
            let o = tr
                .step(
                    &blank.view(),
                    &optics,
                    GyroSample::stationary(dt_us),
                    &mut backend,
                )
                .unwrap();
            if o.state == TrackState::CoastingOccluded {
                coast_us += u64::from(dt_us);
            } else if o.state == TrackState::Lost {
                lost = true;
                break;
            }
        }
        assert!(lost, "dt_us={dt_us} never transitioned to Lost");
        assert!(
            coast_us + u64::from(dt_us) * 2 >= max_us && coast_us <= max_us + u64::from(dt_us),
            "dt_us={dt_us}: coast_us={coast_us} drifted from max_coast_us={max_us}"
        );
    }
}
