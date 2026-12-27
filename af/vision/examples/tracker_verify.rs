//! Cross-architecture bit-exact parity (`x86_64` debug/release == `armv7`
//! `qemu-arm -cpu cortex-a7` debug/release), AAPCS-VFP callee-saved register
//! guard, and isolated single-frame dynamic Cortex-A7 instruction-budget harness
//! for `gr_af_vision::tracker`.
//!
//! Modes:
//! - `tracker_verify parity [--aapcs] [--weights <person_head.q7>]`
//! - `tracker_verify trace-classical --iters <N>`
//! - `tracker_verify trace-gyro --iters <N>`
//! - `tracker_verify trace-mask-head --iters <N>`

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::hint::black_box;
use std::process::ExitCode;

use gr_af_vision::active_backend;
use gr_af_vision::afnn::kernels::{pack_dw_weights, pack_k1a_weights};
use gr_af_vision::afnn::{aapcs_stats, reset_aapcs_stats, set_aapcs_guard};
use gr_af_vision::decode::DecodeConfig;
use gr_af_vision::person_head::PersonHeadArena;
use gr_af_vision::tracker::{
    write_grmk_header_and_crc, ClassicalMaskBackend, EyeSide, FrameView, GyroSample, MaskEmbedHead,
    MaskEmbedOutput, MaskEmbedSpec, PointQ16, RectQ16, SubjectTracker, TapRegime, TapRequest,
    TargetKind, TileMaskProjection, TrackState, TrackerConfig, TrackerOptics, TrackerOutput,
    EMBED_DIM, MASK_HEAD_HEADER_BYTES, MASK_HEAD_MAX_SRAM_BYTES, MASK_HEAD_OUT_CH,
    MASK_HEAD_STEM_CIN,
};
use gr_af_vision::weights::OwnedPersonHeadWeights;

const FNV_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;

struct Fnv64(u64);

impl Fnv64 {
    const fn new() -> Self {
        Self(FNV_OFFSET)
    }
    fn bytes(&mut self, bs: &[u8]) {
        for &b in bs {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(FNV_PRIME);
        }
    }
    fn u8(&mut self, v: u8) {
        self.bytes(&[v]);
    }
    fn u16(&mut self, v: u16) {
        self.bytes(&v.to_le_bytes());
    }
    fn i16(&mut self, v: i16) {
        self.bytes(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.bytes(&v.to_le_bytes());
    }
    fn i32(&mut self, v: i32) {
        self.bytes(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }
    fn f32_bits(&mut self, v: f32) {
        self.u32(v.to_bits());
    }
    fn rect(&mut self, r: RectQ16) {
        self.u16(r.x0_q16);
        self.u16(r.y0_q16);
        self.u16(r.x1_q16);
        self.u16(r.y1_q16);
    }
    fn output(&mut self, o: &TrackerOutput) {
        self.u8(o.state as u8);
        self.u32(o.track_id);
        let ktag: u8 = match o.target_kind {
            None => 0,
            Some(TargetKind::Eye(EyeSide::Left)) => 1,
            Some(TargetKind::Eye(EyeSide::Right)) => 2,
            Some(TargetKind::Face) => 3,
            Some(TargetKind::Head) => 4,
            Some(TargetKind::Person) => 5,
            Some(TargetKind::GenericTap) => 6,
        };
        self.u8(ktag);
        self.rect(o.target_box);
        self.u16(o.anchor.x_q16);
        self.u16(o.anchor.y_q16);
        match o.person_box {
            Some(pb) => {
                self.u8(1);
                self.rect(pb);
            }
            None => self.u8(0),
        }
        self.i32(o.velocity_q16_per_s[0]);
        self.i32(o.velocity_q16_per_s[1]);
        self.u16(o.confidence_q16);
        self.i16(o.appearance_sim_q15);
        self.rect(o.mask.roi);
        self.bytes(&o.mask.subject_weight);
        self.bytes(&o.mask.obstacle_ignore);
        self.u8(o.cross_zone.count);
        for a in o.cross_zone.as_slice() {
            self.rect(a.rect);
            self.u16(a.center.x_q16);
            self.u16(a.center.y_q16);
            self.u8(a.tile_row);
            self.u8(a.tile_col);
            self.u8(a.kind as u8);
            self.u16(a.same_object_conf_q16);
            self.u16(a.angular_offset_mrad);
            self.u16(a.expected_tilt_cos_q15);
            self.u16(a.expected_depth_ratio_q15);
        }
        self.u64(o.size_prior.z_est_um);
        self.u64(o.size_prior.sigma_um);
        self.u16(o.size_prior.log_sigma_q12);
        self.u16(o.size_prior.confidence_q16);
        self.u8(o.size_prior.source as u8);
        self.u8(u8::from(o.size_prior.is_partial_or_turned));
        self.u8(u8::from(o.size_prior.is_coarse_backup));
        self.u16(o.reframe_cosine_q15);
        self.u16(o.reframe_depth_ratio_q15);
        self.u8(u8::from(o.in_pdaf_zone));
        self.u32(o.frames_since_inner_pdaf);
        self.u32(o.occluded_ms);
        self.u8(u8::from(o.whip_pan_reset));
        self.u8(u8::from(o.ran_detection));
        self.u8(o.tap_regime as u8);
        // Hash backend-invariant cycle, MAC, latency, and energy telemetry (note `sram_bytes`
        // excludes `size_of::<SubjectTracker>()` only if pointer sizes differ; we hash both
        // `cycles_est`, `active_macs`, and exact IEEE-754 `latency_ms` & `energy_uj` bits!).
        self.u64(o.cost.cycles_est);
        self.u64(o.cost.active_macs);
        self.f32_bits(o.cost.latency_ms);
        self.f32_bits(o.cost.energy_uj);
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn align8(n: usize) -> usize {
    (n + 7) & !7
}

fn build_grmk(spec: MaskEmbedSpec, seed: u64) -> Vec<u8> {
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
            *v = ((rng.next_u64() % 79) as i32 - 39) as i8;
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
            let bias = ((rng.next_u64() % 1025) as i32) - 512;
            let mult: i32 = 0x5400_0000;
            let shift: i32 = -6;
            buf[*cur + ch * 4..*cur + ch * 4 + 4].copy_from_slice(&bias.to_le_bytes());
            buf[*cur + c_out * 4 + ch * 4..*cur + c_out * 4 + ch * 4 + 4]
                .copy_from_slice(&mult.to_le_bytes());
            buf[*cur + c_out * 8 + ch * 4..*cur + c_out * 8 + ch * 4 + 4]
                .copy_from_slice(&shift.to_le_bytes());
        }
        *cur += align8(c_out * 12);
    };

    write_conv(&mut buf, &mut cur, &mut rng, c, MASK_HEAD_STEM_CIN, false);
    let e = spec.num_experts as usize;
    if e > 1 {
        for i in 0..(e * c) {
            buf[cur + i] = (((rng.next_u64() % 95) as i32) - 47) as i8 as u8;
        }
        cur += align8(e * c);
        for k in 0..e {
            let b = ((rng.next_u64() % 513) as i32) - 256;
            buf[cur + k * 4..cur + k * 4 + 4].copy_from_slice(&b.to_le_bytes());
        }
        cur += align8(e * 4);
    }
    for _ in 0..e {
        for _ in 0..spec.num_blocks {
            write_conv(&mut buf, &mut cur, &mut rng, c, 9, true);
            write_conv(&mut buf, &mut cur, &mut rng, c, c, false);
        }
        write_conv(&mut buf, &mut cur, &mut rng, MASK_HEAD_OUT_CH, c, false);
    }
    for i in 0..(EMBED_DIM * c) {
        buf[cur + i] = (((rng.next_u64() % 95) as i32) - 47) as i8 as u8;
    }
    cur += align8(EMBED_DIM * c);
    for k in 0..EMBED_DIM {
        let b = ((rng.next_u64() % 513) as i32) - 256;
        buf[cur + k * 4..cur + k * 4 + 4].copy_from_slice(&b.to_le_bytes());
    }
    write_grmk_header_and_crc(&mut buf, spec).expect("finalize GRMK");
    buf
}

fn render_portrait_rgb(w: usize, h: usize, cx_q16: u16, fence: bool, occluder: bool) -> Vec<u8> {
    let mut buf = vec![0u8; w * h * 3];
    let cx = (usize::from(cx_q16) * w) >> 16;
    let hw = w / 10;
    let hh = h / 8;
    let hy0 = h / 4;
    let hy1 = hy0 + 2 * hh;
    let ty1 = (hy1 + 3 * hh).min(h);
    let tw = hw * 2;

    for y in 0..h {
        for x in 0..w {
            let mut rgb = [52u8, 60, 70];
            if y >= hy1 && y < ty1 && x >= cx.saturating_sub(tw) && x < (cx + tw).min(w) {
                rgb = [48, 110, 168];
            }
            if y >= hy0 && y < hy1 && x >= cx.saturating_sub(hw) && x < (cx + hw).min(w) {
                let s = ((x + y) % 5) as u8;
                rgb = [210 + s, 160 + s, 130 + s];
                // Bilateral pupils.
                let ey = hy0 + (2 * hh * 2) / 5;
                let lx = cx.saturating_sub((hw * 2) / 5);
                let rx = cx + (hw * 2) / 5;
                if y.abs_diff(ey) <= (h / 96).max(1)
                    && (x.abs_diff(lx) <= (w / 128).max(1) || x.abs_diff(rx) <= (w / 128).max(1))
                {
                    rgb = [20, 16, 16];
                }
            }
            if fence && (x % (w / 12).max(4) == 2) {
                rgb = [18, 20, 22];
            }
            if occluder && x.abs_diff(cx) <= hw + w / 24 {
                rgb = [232, 105, 32];
            }
            let i = (y * w + x) * 3;
            buf[i..i + 3].copy_from_slice(&rgb);
        }
    }
    buf
}

fn run_parity(aapcs: bool, weights_path: Option<&str>) -> Result<(), String> {
    reset_aapcs_stats();
    set_aapcs_guard(aapcs);

    let pdaf = RectQ16::new(11_796, 7_864, 53_739, 57_671).map_err(|e| e.to_string())?;
    let mut classical_h = Fnv64::new();
    let mut proj = TileMaskProjection::default();

    // 1. Classical portrait acquisition + fence masking + 60 Hz/12 Hz gyro cadence + reframe to
    // outer zone with torso CrossZoneLink + 300 ms occlusion coast + same-ID re-acquire + whip-pan.
    for &focal_um in &[18_000u32, 26_000, 40_000, 50_000] {
        let mut optics = TrackerOptics::from_mm(f64::from(focal_um) * 1e-3, 23.5, 15.6, Some(pdaf))
            .map_err(|e| e.to_string())?;
        optics.focal_length_um = focal_um;
        let cfg = TrackerConfig {
            detect_interval_us: 83_333,
            event_gated_skip: true,
            max_coast_ms: 500,
            ..TrackerConfig::DEFAULT
        };
        let mut tracker = SubjectTracker::new(cfg).map_err(|e| e.to_string())?;
        let mut backend = ClassicalMaskBackend::new();

        for f in 0..36u32 {
            let reframing = (10..22).contains(&f);
            let occluded = (22..28).contains(&f); // 6 * 16.67 ms = 100 ms in cadence test
            let whip = f == 34;
            let cx_q16 = if f < 10 {
                32_768
            } else if f < 22 {
                (32_768 + (f - 9) * 1_950).min(58_000) as u16
            } else {
                56_168
            };
            let gyro = if whip {
                GyroSample {
                    omega_pitch_urad_s: 300_000,
                    omega_yaw_urad_s: 5_400_000,
                    omega_roll_urad_s: 0,
                    dt_us: 16_667,
                }
            } else if reframing {
                GyroSample {
                    omega_pitch_urad_s: 0,
                    omega_yaw_urad_s: -1_800_000,
                    omega_roll_urad_s: 25_000,
                    dt_us: 16_667,
                }
            } else {
                GyroSample::stationary(16_667)
            };
            let fence = (4..8).contains(&f);
            let rgb = render_portrait_rgb(160, 120, cx_q16, fence, occluded);
            let fv = FrameView::from_rgb(&rgb, 160, 120).map_err(|e| e.to_string())?;
            let out = tracker
                .step(&fv, &optics, gyro, &mut backend)
                .map_err(|e| e.to_string())?;
            classical_h.output(&out);
            classical_h.bytes(&tracker.appearance_template().embed_q7.map(|v| v as u8));
            if out.mask.roi.is_valid() {
                out.mask
                    .project_to_full_frame_tiles(14, 16, &mut proj)
                    .map_err(|e| e.to_string())?;
                classical_h.bytes(proj.subject_slice());
                classical_h.bytes(proj.obstacle_slice());
                classical_h.bytes(proj.effective_slice());
                classical_h.bytes(proj.coverage_slice());
            }
            if whip && (!out.whip_pan_reset || out.state != TrackState::Lost) {
                return Err("expected whip-pan flush on frame 34".to_string());
            }
        }

        // Generic tap-to-track + 300 ms occlusion + same-ID re-acquire + phase distance anchor.
        tracker.reset();
        let tap_cfg = TrackerConfig {
            detect_interval_us: 0,
            event_gated_skip: false,
            max_coast_ms: 500,
            ..TrackerConfig::DEFAULT
        };
        let mut tap_tr = SubjectTracker::new(tap_cfg).map_err(|e| e.to_string())?;
        let base_rgb = render_portrait_rgb(160, 120, 26_000, false, false);
        let fv0 = FrameView::from_rgb(&base_rgb, 160, 120).map_err(|e| e.to_string())?;
        let tap_out = tap_tr
            .select_tap(
                &fv0,
                TapRequest::from_box(
                    RectQ16::new(21_000, 48_000, 31_000, 62_000).map_err(|e| e.to_string())?,
                ),
                &optics,
                &mut backend,
            )
            .map_err(|e| e.to_string())?;
        let tap_id = tap_out.track_id;
        classical_h.output(&tap_out);
        let _ = tap_tr.anchor_target_distance_um(1_750_000, 58_000, &optics);
        for k in 1..=14u16 {
            let occ = (5..=10).contains(&k);
            let rgb = render_portrait_rgb(160, 120, 26_000 + k * 700, false, occ);
            let fv = FrameView::from_rgb(&rgb, 160, 120).map_err(|e| e.to_string())?;
            let o = tap_tr
                .step(&fv, &optics, GyroSample::stationary(50_000), &mut backend)
                .map_err(|e| e.to_string())?;
            if o.track_id != tap_id {
                return Err(format!(
                    "tap track_id changed at step {k}: {} != {tap_id}",
                    o.track_id
                ));
            }
            classical_h.output(&o);
        }

        // Three-regime point-tap parity (`SpotTap` on noisy wall & periodic windows + outer bg
        // cross-zone guard, `LandmarkTap` on 2D corner, `SemanticTap` + whip-pan ownership).
        if focal_um == 18_000 {
            let mut rng = SplitMix64(0x5441_5033_5245_4701);
            let mut scene = vec![0u8; 128 * 96 * 3];

            // (a) Noisy flat wall + outer detached same-color foreground -> SpotTap, 0 cross-zone.
            tap_tr.reset();
            for step in 0..16u32 {
                for y in 0..96usize {
                    for x in 0..128usize {
                        let n = ((rng.next_u64() % 7) as i16) - 3;
                        let v = (136i16 + n).clamp(0, 255) as u8;
                        let o = (y * 128 + x) * 3;
                        scene[o..o + 3].copy_from_slice(&[v, v - 2, v - 4]);
                    }
                }
                let fv = FrameView::from_rgb(&scene, 128, 96).map_err(|e| e.to_string())?;
                let o = if step == 0 {
                    tap_tr
                        .select_tap(
                            &fv,
                            TapRequest::point(PointQ16::new(5_900, 32_768)),
                            &optics,
                            &mut backend,
                        )
                        .map_err(|e| e.to_string())?
                } else {
                    tap_tr
                        .step(&fv, &optics, GyroSample::stationary(16_667), &mut backend)
                        .map_err(|e| e.to_string())?
                };
                if o.tap_regime != TapRegime::SpotTap || !o.cross_zone.is_empty() {
                    return Err(format!("expected SpotTap with 0 cross_zone at step {step}"));
                }
                classical_h.output(&o);
            }

            // (b) Moving 2D architectural corner -> LandmarkTap.
            tap_tr.reset();
            for step in 0..16usize {
                let cx = 44 + step;
                let cy = 40 + (step / 2);
                for y in 0..96usize {
                    for x in 0..128usize {
                        let rgb = if x >= cx && y >= cy {
                            if x >= cx + 4 && y >= cy + 4 {
                                [162u8, 140, 112]
                            } else {
                                [214, 198, 168]
                            }
                        } else {
                            [72, 90, 116]
                        };
                        let o = (y * 128 + x) * 3;
                        scene[o..o + 3].copy_from_slice(&rgb);
                    }
                }
                let fv = FrameView::from_rgb(&scene, 128, 96).map_err(|e| e.to_string())?;
                let o = if step == 0 {
                    tap_tr
                        .select_tap(
                            &fv,
                            TapRequest::point(PointQ16::new(22_528, 27_306)),
                            &optics,
                            &mut backend,
                        )
                        .map_err(|e| e.to_string())?
                } else {
                    tap_tr
                        .step(&fv, &optics, GyroSample::stationary(16_667), &mut backend)
                        .map_err(|e| e.to_string())?
                };
                if o.tap_regime != TapRegime::LandmarkTap || o.state != TrackState::Locked {
                    return Err(format!("expected Locked LandmarkTap at step {step}"));
                }
                classical_h.output(&o);
            }

            // (c) SemanticTap on portrait + whip-pan stays Lost until clear_tap().
            tap_tr.reset();
            let prgb = render_portrait_rgb(160, 120, 32_768, false, false);
            let pfv = FrameView::from_rgb(&prgb, 160, 120).map_err(|e| e.to_string())?;
            let so = tap_tr
                .select_tap(
                    &pfv,
                    TapRequest::point(PointQ16::new(32_768, 24_000)),
                    &optics,
                    &mut backend,
                )
                .map_err(|e| e.to_string())?;
            if so.tap_regime != TapRegime::SemanticTap || !so.size_prior.is_active() {
                return Err("expected active size_prior on SemanticTap".to_string());
            }
            classical_h.output(&so);
            let wo = tap_tr
                .step(
                    &pfv,
                    &optics,
                    GyroSample {
                        omega_pitch_urad_s: 0,
                        omega_yaw_urad_s: 4_500_000,
                        omega_roll_urad_s: 0,
                        dt_us: 200_000,
                    },
                    &mut backend,
                )
                .map_err(|e| e.to_string())?;
            let hold = tap_tr
                .step(&pfv, &optics, GyroSample::stationary(16_667), &mut backend)
                .map_err(|e| e.to_string())?;
            if hold.state != TrackState::Lost || !tap_tr.is_tap_active() {
                return Err("whip-pan leaked tap ownership to auto-detect".to_string());
            }
            classical_h.output(&wo);
            classical_h.output(&hold);
            tap_tr.clear_tap();
            let rel = tap_tr
                .step(&pfv, &optics, GyroSample::stationary(16_667), &mut backend)
                .map_err(|e| e.to_string())?;
            if rel.tap_regime != TapRegime::None || rel.state != TrackState::Locked {
                return Err("clear_tap failed to resume auto-detect".to_string());
            }
            classical_h.output(&rel);
        }
    }

    // 2. INT8 signed-`s8` (`zp = 0`) `MaskEmbedHead` cross-arch parity (NANO + STANDARD_512K)
    // directly exercising ARMv7 Cortex-A7 NEON `K1a`, `K2a`, and `U5a` with AAPCS-VFP checking!
    let mut mask_head_h = Fnv64::new();
    let specs = [
        MaskEmbedSpec::NANO,
        MaskEmbedSpec {
            channels: 64,
            num_blocks: 6,
            num_experts: 1,
            residual: true,
            eye_score_thr_q16: 36_000,
        },
        MaskEmbedSpec::SMALL_250K,
        MaskEmbedSpec::STANDARD_512K,
        MaskEmbedSpec::MED_1_5M,
    ];
    let optics = TrackerOptics::from_mm(18.3, 23.5, 15.6, Some(pdaf)).map_err(|e| e.to_string())?;
    for (si, &spec) in specs.iter().enumerate() {
        let raw = build_grmk(spec, 0x674D_4B01_u64 + si as u64);
        let head =
            MaskEmbedHead::from_bytes(&raw, MASK_HEAD_MAX_SRAM_BYTES).map_err(|e| e.to_string())?;
        mask_head_h.u32(head.crc32());
        mask_head_h.u64(head.active_macs());
        mask_head_h.u64(head.cycles_est());
        mask_head_h.u32(head.sram_bytes() as u32);
        let mut scratch = vec![0i8; head.scratch_len()];
        let mut out = MaskEmbedOutput::EMPTY;
        for f in 0..4u16 {
            let rgb = render_portrait_rgb(160, 120, 28_000 + f * 3_200, f == 2, false);
            let fv = FrameView::from_rgb(&rgb, 160, 120).map_err(|e| e.to_string())?;
            let roi = RectQ16::new(20_000 + f * 1_000, 14_000, 44_000 + f * 1_000, 46_000)
                .map_err(|e| e.to_string())?;
            head.infer(&fv, roi, None, &mut scratch, &mut out)
                .map_err(|e| e.to_string())?;
            mask_head_h.bytes(&out.mask.subject_weight);
            mask_head_h.bytes(&out.mask.obstacle_ignore);
            mask_head_h.bytes(&out.template.embed_q7.map(|v| v as u8));
            mask_head_h.u8(out.occluded_frac_q8);
        }
        // Also drive SubjectTracker end-to-end with attached NEON MaskEmbedHead.
        let mut backend = ClassicalMaskBackend::new()
            .with_mask_head(head, &mut scratch)
            .map_err(|e| e.to_string())?;
        let mut tr = SubjectTracker::new(TrackerConfig::DEFAULT).map_err(|e| e.to_string())?;
        let rgb = render_portrait_rgb(160, 120, 32_768, false, false);
        let fv = FrameView::from_rgb(&rgb, 160, 120).map_err(|e| e.to_string())?;
        let step_out = tr
            .step(&fv, &optics, GyroSample::stationary(16_667), &mut backend)
            .map_err(|e| e.to_string())?;
        mask_head_h.output(&step_out);
    }

    // 3. PersonHead-Nano Q7 fused cross-arch parity (real `.q7` file or deterministic seeded Q7).
    let mut ph_h = Fnv64::new();
    {
        let mut owned = OwnedPersonHeadWeights::new();
        if let Some(path) = weights_path {
            let q7 = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
            owned
                .load_from_q7_bytes(&q7)
                .map_err(|e| format!("parse {path}: {e}"))?;
        } else {
            owned.fill_synthetic_seeded(0x7011_AF02_2026_1226);
        }
        let bw = owned.as_weights();
        let vw = bw
            .validate()
            .map_err(|e| format!("validate PersonHead: {e}"))?;
        let mut arena = PersonHeadArena::new();
        let mut backend =
            ClassicalMaskBackend::new().with_person_head(vw, &mut arena, DecodeConfig::DEFAULT);
        let mut tr = SubjectTracker::new(TrackerConfig::DEFAULT).map_err(|e| e.to_string())?;
        for f in 0..6u16 {
            let rgb = render_portrait_rgb(160, 120, 32_768 + f * 900, f == 3, false);
            let fv = FrameView::from_rgb(&rgb, 160, 120).map_err(|e| e.to_string())?;
            let o = tr
                .step(&fv, &optics, GyroSample::stationary(20_000), &mut backend)
                .map_err(|e| e.to_string())?;
            ph_h.output(&o);
        }
    }

    let aapcs_st = aapcs_stats();
    set_aapcs_guard(false);
    if aapcs && active_backend() == "armv7-neon" && aapcs_st.calls_checked == 0 {
        return Err("expected non-zero ARMv7 NEON AAPCS-checked calls".to_string());
    }

    println!(
        "TRACKER_PARITY_OK backend={} classical_fnv64=0x{:016x} mask_head_fnv64=0x{:016x} person_head_fnv64=0x{:016x} aapcs_calls={} aapcs_mask=0x{:x} state_bytes={}",
        active_backend(),
        classical_h.0,
        mask_head_h.0,
        ph_h.0,
        aapcs_st.calls_checked,
        aapcs_st.kernel_mask,
        SubjectTracker::state_sram_bytes(),
    );
    Ok(())
}

#[inline(never)]
fn run_trace_classical(iters: usize) -> Result<(), String> {
    let pdaf = RectQ16::new(11_796, 7_864, 53_739, 57_671).map_err(|e| e.to_string())?;
    let optics = TrackerOptics::from_mm(18.3, 23.5, 15.6, Some(pdaf)).map_err(|e| e.to_string())?;
    let rgb = render_portrait_rgb(192, 144, 55_000, true, false);
    let fv = FrameView::from_rgb(&rgb, 192, 144).map_err(|e| e.to_string())?;
    let cfg = TrackerConfig {
        detect_interval_us: 0,
        event_gated_skip: false,
        ..TrackerConfig::DEFAULT
    };
    let mut tracker = SubjectTracker::new(cfg).map_err(|e| e.to_string())?;
    let mut backend = ClassicalMaskBackend::new();
    let mut acc = 0u32;
    let mut last_cost = 0u64;
    for _ in 0..iters {
        let out = tracker
            .step(
                black_box(&fv),
                black_box(&optics),
                black_box(GyroSample {
                    omega_pitch_urad_s: 20_000,
                    omega_yaw_urad_s: -120_000,
                    omega_roll_urad_s: 0,
                    dt_us: 80_000,
                }),
                &mut backend,
            )
            .map_err(|e| e.to_string())?;
        acc = acc
            .wrapping_add(out.track_id)
            .wrapping_add(u32::from(out.anchor.x_q16))
            .wrapping_add(u32::from(out.cross_zone.count));
        last_cost = out.cost.cycles_est;
    }
    println!("TRACE_CLASSICAL_OK iters={iters} acc={acc} cycles_est={last_cost}");
    Ok(())
}

#[inline(never)]
fn run_trace_gyro(iters: usize) -> Result<(), String> {
    let pdaf = RectQ16::new(11_796, 7_864, 53_739, 57_671).map_err(|e| e.to_string())?;
    let optics = TrackerOptics::from_mm(18.3, 23.5, 15.6, Some(pdaf)).map_err(|e| e.to_string())?;
    let rgb = render_portrait_rgb(192, 144, 55_000, false, false);
    let fv = FrameView::from_rgb(&rgb, 192, 144).map_err(|e| e.to_string())?;
    let cfg = TrackerConfig {
        detect_interval_us: 500_000,
        event_gated_skip: true,
        ..TrackerConfig::DEFAULT
    };
    let mut tracker = SubjectTracker::new(cfg).map_err(|e| e.to_string())?;
    let mut backend = ClassicalMaskBackend::new();
    // Prime initial lock (identical constant cost for N=1 and N=2).
    let _ = tracker
        .step(&fv, &optics, GyroSample::stationary(16_667), &mut backend)
        .map_err(|e| e.to_string())?;
    let mut acc = 0u32;
    let mut last_cost = 0u64;
    for _ in 0..iters {
        let out = tracker
            .step(
                black_box(&fv),
                black_box(&optics),
                black_box(GyroSample {
                    omega_pitch_urad_s: 35_000,
                    omega_yaw_urad_s: -180_000,
                    omega_roll_urad_s: 10_000,
                    dt_us: 8_333,
                }),
                &mut backend,
            )
            .map_err(|e| e.to_string())?;
        acc = acc
            .wrapping_add(u32::from(out.anchor.x_q16))
            .wrapping_add(u32::from(out.reframe_cosine_q15));
        last_cost = out.cost.cycles_est;
    }
    println!("TRACE_GYRO_OK iters={iters} acc={acc} cycles_est={last_cost}");
    Ok(())
}

#[inline(never)]
fn run_trace_mask_head(iters: usize) -> Result<(), String> {
    let raw = build_grmk(MaskEmbedSpec::NANO, 0x674D_4B99);
    let head =
        MaskEmbedHead::from_bytes(&raw, MASK_HEAD_MAX_SRAM_BYTES).map_err(|e| e.to_string())?;
    let mut scratch = vec![0i8; head.scratch_len()];
    let rgb = render_portrait_rgb(192, 144, 32_768, false, false);
    let fv = FrameView::from_rgb(&rgb, 192, 144).map_err(|e| e.to_string())?;
    let roi = RectQ16::new(22_000, 14_000, 44_000, 46_000).map_err(|e| e.to_string())?;
    let mut out = MaskEmbedOutput::EMPTY;
    let mut acc = 0u32;
    let mut last_cost = 0u64;
    for _ in 0..iters {
        let w = head
            .infer(black_box(&fv), black_box(roi), None, &mut scratch, &mut out)
            .map_err(|e| e.to_string())?;
        acc = acc
            .wrapping_add(u32::from(out.mask.subject_weight[120]))
            .wrapping_add(out.template.embed_q7[0] as u8 as u32);
        last_cost = w.cycles_est;
    }
    println!(
        "TRACE_MASK_HEAD_OK iters={iters} acc={acc} macs={} cycles_est={last_cost} sram_bytes={}",
        head.active_macs(),
        head.sram_bytes()
    );
    Ok(())
}

fn verify_external_grmk(path: &str, aapcs: bool) -> Result<(), String> {
    if aapcs {
        set_aapcs_guard(true);
        reset_aapcs_stats();
    }
    let raw = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    let head =
        MaskEmbedHead::from_bytes(&raw, MASK_HEAD_MAX_SRAM_BYTES).map_err(|e| e.to_string())?;
    let sp = head.spec();
    let mut scratch = vec![0i8; head.scratch_len()];
    let mut h = Fnv64::new();
    h.u32(head.crc32());
    h.u64(head.weight_bytes() as u64);
    h.u64(head.sram_bytes() as u64);
    h.u64(head.active_macs());
    h.u64(head.cycles_est());

    // 1. Direct 32-patch inference sweep across diverse appearances, fences, rims, glare & noise
    //    (exercises all routed experts as well as dense trunks).
    let mut rng = SplitMix64(0x4752_4D4B_5631_0001);
    let mut prior_tpl = None;
    for case in 0..32u32 {
        let mut crop = vec![0u8; 32 * 32 * 3];
        let base_r = (rng.next_u64() % 200 + 28) as u8;
        let base_g = (rng.next_u64() % 200 + 28) as u8;
        let base_b = (rng.next_u64() % 200 + 28) as u8;
        for v in 0..32usize {
            for u in 0..32usize {
                let r = v / 2;
                let c = u / 2;
                let n = ((rng.next_u64() % 21) as i16) - 10;
                let mut px = [
                    (i16::from(base_r) + n).clamp(0, 255) as u8,
                    (i16::from(base_g) + n).clamp(0, 255) as u8,
                    (i16::from(base_b) + n).clamp(0, 255) as u8,
                ];
                match case % 5 {
                    1 if (1..4).contains(&r)
                        || (12..15).contains(&r)
                        || (1..4).contains(&c)
                        || (12..15).contains(&c) =>
                    {
                        px = [22, 22, 28];
                    }
                    2 if c % 5 < 2 => px = [58, 48, 36],
                    3 if c % 4 == 1 || r % 4 == 1 => px = [46, 72, 34],
                    4 if c < 7 => px = [248, 250, 254],
                    _ => {}
                }
                let o = (v * 32 + u) * 3;
                crop[o..o + 3].copy_from_slice(&px);
            }
        }
        let fv = FrameView::from_rgb(&crop, 32, 32).map_err(|e| e.to_string())?;
        let mut out = MaskEmbedOutput::EMPTY;
        let w = head
            .infer(
                &fv,
                RectQ16::FULL,
                prior_tpl.as_ref(),
                &mut scratch,
                &mut out,
            )
            .map_err(|e| e.to_string())?;
        h.bytes(&out.mask.subject_weight);
        h.bytes(&out.mask.obstacle_ignore);
        for &eb in &out.template.embed_q7 {
            h.u8(eb as u8);
        }
        h.u8(out.occluded_frac_q8);
        h.u64(w.active_macs);
        h.u64(w.cycles_est);
        let mut proj = TileMaskProjection::empty(16, 16);
        for side in [16usize, 8, 4] {
            out.mask
                .project_to_tiles(RectQ16::FULL, side, side, &mut proj)
                .map_err(|e| e.to_string())?;
            h.bytes(proj.subject_slice());
            h.bytes(proj.obstacle_slice());
            h.bytes(proj.effective_slice());
        }
        prior_tpl = if case % 4 == 0 {
            Some(out.template)
        } else {
            None
        };
    }

    // 2. End-to-end 12-frame `SubjectTracker` coupling (tap + crop + gyro reframe + occlusion).
    let profile = gr_af_core::profiles::RICOH_GR4;
    let optics = TrackerOptics::from_camera_profile(&profile).map_err(|e| e.to_string())?;
    let mut tracker = SubjectTracker::new(TrackerConfig::default()).map_err(|e| e.to_string())?;
    let tap_box = RectQ16::new(26_000, 24_000, 40_000, 42_000).map_err(|e| e.to_string())?;
    let mut last_cost_ms = 0.0f32;
    let mut last_energy_uj = 0.0f32;
    for t in 0..12u32 {
        let cx = (33_000i32 + (t as i32) * 350) as u16;
        let occ = (6..9).contains(&t);
        let fence = t % 2 == 0;
        let rgb = render_portrait_rgb(64, 48, cx, fence, occ);
        let fv = FrameView::from_rgb(&rgb, 64, 48).map_err(|e| e.to_string())?;
        let mut backend = ClassicalMaskBackend::new()
            .with_mask_head(head, &mut scratch)
            .map_err(|e| e.to_string())?;
        let out = if t == 0 {
            tracker
                .select_tap(&fv, TapRequest::from_box(tap_box), &optics, &mut backend)
                .map_err(|e| e.to_string())?
        } else {
            let gyro =
                GyroSample::from_rad_s(0.0, -0.018, 0.0, 16_667).map_err(|e| e.to_string())?;
            tracker
                .step(&fv, &optics, gyro, &mut backend)
                .map_err(|e| e.to_string())?
        };
        if out.ran_detection {
            last_cost_ms = out.cost.latency_ms;
            last_energy_uj = out.cost.energy_uj;
        }
        h.output(&out);
    }

    let (aapcs_calls, aapcs_mask) = if aapcs {
        let st = aapcs_stats();
        set_aapcs_guard(false);
        if active_backend() == "armv7-neon" && st.calls_checked == 0 {
            return Err("expected non-zero ARMv7 NEON AAPCS-checked calls".to_owned());
        }
        (st.calls_checked, st.kernel_mask)
    } else {
        (0, 0)
    };
    let head_ms_800mhz = (head.cycles_est() as f64) / 800_000.0;
    let head_mj_gr4 = head_ms_800mhz * profile.compute().active_power_mw * 1e-3;
    println!(
        "GRMK_VERIFY_OK backend={} path={} C={} B={} E={} residual={} crc32=0x{:08x} weight_bytes={} scratch_bytes={} sram_bytes={} active_macs={} cycles_est={} head_ms_800mhz={head_ms_800mhz:.4} head_mj_gr4={head_mj_gr4:.4} tracker_ms={last_cost_ms:.4} tracker_uj={last_energy_uj:.2} aapcs_calls={aapcs_calls} aapcs_mask=0x{aapcs_mask:x} digest=0x{:016x}",
        active_backend(),
        path,
        sp.channels,
        sp.num_blocks,
        sp.num_experts,
        u8::from(sp.residual),
        head.crc32(),
        head.weight_bytes(),
        head.scratch_len(),
        head.sram_bytes(),
        head.active_macs(),
        head.cycles_est(),
        h.0
    );
    Ok(())
}

#[inline(never)]
fn run_trace_external_grmk(path: &str, iters: usize) -> Result<(), String> {
    let raw = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    let head =
        MaskEmbedHead::from_bytes(&raw, MASK_HEAD_MAX_SRAM_BYTES).map_err(|e| e.to_string())?;
    let mut scratch = vec![0i8; head.scratch_len()];
    let rgb = render_portrait_rgb(32, 32, 32_768, true, false);
    let fv = FrameView::from_rgb(&rgb, 32, 32).map_err(|e| e.to_string())?;
    let mut out = MaskEmbedOutput::EMPTY;
    let mut acc = 0u32;
    let mut last_cost = 0u64;
    for _ in 0..iters {
        let w = head
            .infer(
                black_box(&fv),
                black_box(RectQ16::FULL),
                None,
                &mut scratch,
                &mut out,
            )
            .map_err(|e| e.to_string())?;
        acc = acc
            .wrapping_add(u32::from(out.mask.subject_weight[136]))
            .wrapping_add(u32::from(out.mask.obstacle_ignore[18]))
            .wrapping_add(out.template.embed_q7[0] as u8 as u32);
        last_cost = w.cycles_est;
    }
    println!(
        "TRACE_GRMK_OK iters={iters} acc={acc} weight_bytes={} sram_bytes={} macs={} cycles_est={last_cost}",
        head.weight_bytes(),
        head.sram_bytes(),
        head.active_macs()
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mode = args.first().map(String::as_str).unwrap_or("parity");
    let mut aapcs = false;
    let mut iters = 1usize;
    let mut weights: Option<String> = None;
    let mut grmk: Option<String> = None;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--aapcs" => {
                aapcs = true;
                i += 1;
            }
            "--iters" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("missing value for --iters");
                    return ExitCode::FAILURE;
                };
                iters = match v.parse() {
                    Ok(n) if n >= 1 => n,
                    _ => {
                        eprintln!("invalid --iters {v}");
                        return ExitCode::FAILURE;
                    }
                };
                i += 2;
            }
            "--weights" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("missing value for --weights");
                    return ExitCode::FAILURE;
                };
                weights = Some(v.clone());
                i += 2;
            }
            "--grmk" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("missing value for --grmk");
                    return ExitCode::FAILURE;
                };
                grmk = Some(v.clone());
                i += 2;
            }
            other => {
                eprintln!("unknown argument: {other}");
                return ExitCode::FAILURE;
            }
        }
    }

    let res = match mode {
        "parity" => run_parity(aapcs, weights.as_deref()),
        "trace-classical" => run_trace_classical(iters),
        "trace-gyro" => run_trace_gyro(iters),
        "trace-mask-head" => run_trace_mask_head(iters),
        "verify-grmk" => match grmk.as_deref() {
            Some(p) => verify_external_grmk(p, aapcs),
            None => Err("verify-grmk requires --grmk <path>".to_owned()),
        },
        "trace-grmk" => match grmk.as_deref() {
            Some(p) => run_trace_external_grmk(p, iters),
            None => Err("trace-grmk requires --grmk <path>".to_owned()),
        },
        other => Err(format!("unknown mode: {other}")),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ERROR: {e}");
            ExitCode::FAILURE
        }
    }
}
