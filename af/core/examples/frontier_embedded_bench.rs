//! Host vs ARMv7 Cortex-A7 (`qemu-arm -cpu cortex-a7`) bit-exact parity, dynamic instruction
//! trace, and wall-clock step-latency harness for the pure-integer GR IV frontier cave kernel.

use gr_af_core::frontier::{
    FrontierFixedConfig, FrontierPhase49, FrontierTile, FrontierTuneQ, PackedAfCommand,
};
use gr_af_core::{
    decode_vision_seqlock_q16, frontier_state_bytes, FrontierController, FrontierCtx,
    FrontierFrame, FrontierRung, PhaseRawStrips, SensorReadoutMode, VisionSeqlockBox,
    VisionSeqlockFallback, VisionSeqlockRead, PHASE_CORR_TAPS, PHASE_U16_PEDESTAL,
    VISION_SEQLOCK_MAGIC, VISION_SEQLOCK_VERSION,
};
use std::hint::black_box;
use std::time::Instant;

#[inline]
fn xorshift64(s: &mut u64) -> u64 {
    let mut x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    x
}

#[inline]
fn fnv1a(h: &mut u64, v: u64) {
    for b in v.to_le_bytes() {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

#[derive(Clone, Copy)]
struct SynthSpec {
    ts_q2: i32,
    pulse: i16,
    true_p: i16,
    near: bool,
    ev_q4: i16,
    pdaf_on: bool,
    cached: bool,
    subj_mask: u16,
    use_raw: bool,
}

/// Deterministic pure-integer synthetic split-pupil phase-strip raw strip pair (`9 × 120` = `96 px` ROI +
/// `±12 px` lag pad, `k_pd = 24.85 µm/px` -> `k_pd_q6 = 1590`) with true sub-pixel disparity,
/// background disparity in corner tile 8 (exercises `+F7` `3×3` `B = 2` near-cluster `NC`), and
/// EV-scaled read noise (exercises `B = 4/8` `BoxLpRowPool` at `EV -2/-4`).
fn fill_raw_strips(rng: &mut u64, raw: &mut PhaseRawStrips, sp: SynthSpec, err_q2: i32) {
    const SW: usize = 120;
    const RW: usize = 96;
    const PAD: usize = 12;
    let stack_n: u8 = if sp.ev_q4 <= -48 {
        6
    } else if sp.ev_q4 < 0 {
        3
    } else {
        1
    };
    let k = i32::from(stack_n);
    // True disparity in `Q4` (`1/16 px`), `k_pd_q2 ≈ 99.4`.
    let fg_d_q4 = ((err_q2 * 16) / 99).clamp(-18 * 16, 18 * 16);
    let bg_d_q4 = (fg_d_q4 - 9 * 16).clamp(-18 * 16, 18 * 16);
    let amp = if sp.ev_q4 >= 32 {
        3_200i32
    } else if sp.ev_q4 >= 0 {
        900
    } else if sp.ev_q4 >= -32 {
        260
    } else {
        110
    };
    let noise_mask: u64 = if sp.ev_q4 >= 32 { 63 } else { 255 };
    // Build a band-limited 1D scene template (sampled in `Q4` sub-pixel units).
    let mut tpl = [0i32; 256];
    let mut v = 0i32;
    for slot in &mut tpl {
        let step = ((xorshift64(rng) & 511) as i32) - 256;
        v = ((v * 7) >> 3) + step;
        *slot = v;
    }
    let samp = |xq4: i32| -> i32 {
        let c = xq4.clamp(0, 254 * 16);
        let i = (c >> 4) as usize;
        let f = c & 15;
        let s = tpl[i] + (((tpl[i + 1] - tpl[i]) * f) >> 4);
        (s * amp) >> 9
    };
    raw.left_clip = [[0; 4]; 9];
    raw.right_clip = [[0; 4]; 9];
    raw.in_box_mask = 0x01ff;
    raw.k_pd_q6 = 1_590;
    raw.clip_u16 = gr_af_core::profiles::ricoh_gr4::PHASE_ADC_CLIP_U16;
    raw.strip_w = SW as u8;
    raw.roi_w = RW as u8;
    raw.half_lag_pad = PAD as u8;
    raw.rpt_full = 3;
    raw.rpt_active = 3;
    raw.stack_n = stack_n;
    raw.max_lag = 24;
    let base = PHASE_U16_PEDESTAL + amp * 2;
    for r in 0..9usize {
        let ty = r / 3;
        let row_off = (ty as i32) * 28;
        for x in 0..SW {
            let is_bg = ty == 2 && x >= PAD + (2 * RW) / 3;
            let dq4 = if is_bg { bg_d_q4 } else { fg_d_q4 };
            let cx_q4 = ((x as i32) + 20 + row_off) * 16;
            let sl = samp(cx_q4 + (dq4 >> 1));
            let sr = samp(cx_q4 - (dq4 - (dq4 >> 1)));
            let nl = ((xorshift64(rng) & noise_mask) as i32) - ((noise_mask as i32) >> 1);
            let nr = ((xorshift64(rng) & noise_mask) as i32) - ((noise_mask as i32) >> 1);
            let lv = ((base + sl) * k + nl * k).clamp(
                0,
                k * i32::from(gr_af_core::profiles::ricoh_gr4::PHASE_ADC_CLIP_U16),
            ) as u32;
            let rv = ((base + sr) * k + nr * k).clamp(
                0,
                k * i32::from(gr_af_core::profiles::ricoh_gr4::PHASE_ADC_CLIP_U16),
            ) as u32;
            raw.left_sum[r * SW + x] = lv;
            raw.right_sum[r * SW + x] = rv;
        }
    }
}

fn synth_frame<'a>(
    rng: &mut u64,
    zaf_buf: &'a mut FrontierPhase49,
    raw_buf: &mut PhaseRawStrips,
    sp: SynthSpec,
) -> FrontierFrame<'a> {
    let err_q2 = (i32::from(sp.true_p) - i32::from(sp.pulse)) * 29;
    if sp.use_raw && sp.pdaf_on {
        fill_raw_strips(rng, raw_buf, sp, err_q2);
    }
    let mut tiles = [FrontierTile::ZERO; 9];
    for (i, t) in tiles.iter_mut().enumerate() {
        let jit = ((xorshift64(rng) & 31) as i32) - 16;
        let dz = if i == 8 && (rng.wrapping_shr(9) & 3) == 0 {
            err_q2 - 360 + jit
        } else {
            err_q2 + jit
        };
        *t = FrontierTile {
            defocus_q2: dz.clamp(-8_000, 8_000) as i16,
            sigma_q2: if sp.ev_q4 >= 32 { 26 } else { 78 },
            contrast_q6: if sp.pdaf_on {
                if sp.ev_q4 >= 32 {
                    960
                } else {
                    260
                }
            } else {
                0
            },
            pkr_q8: if sp.pdaf_on { 210 } else { 0 },
            conf_q8: if sp.pdaf_on { 215 } else { 0 },
            hv_q8: if sp.pdaf_on { 172 } else { 12 },
            roi_w_q6: if i == 4 { 96 } else { 64 },
            zone_id: i as u8,
            flags: if sp.pdaf_on { 0x03 } else { 0x02 },
        };
    }
    let step_q2 = 112i32;
    for (ti, slot) in zaf_buf.taps_q10.iter_mut().enumerate() {
        let d = ((ti as i32 - 24) * step_q2 - err_q2).abs();
        let peak = (820 - ((d * 5) >> 1)).max(0);
        let noise = ((xorshift64(rng) & 31) as i32) - 16;
        *slot = (peak + noise) as i16;
    }
    zaf_buf.valid_lo = u32::MAX;
    zaf_buf.valid_hi = (1u32 << (PHASE_CORR_TAPS - 32)) - 1;
    zaf_buf.tap_sd_q10 = if sp.ev_q4 >= 32 { 42 } else { 96 };
    zaf_buf.lag_step_q2 = step_q2 as u16;
    zaf_buf.pooled_dz_q2 = err_q2.clamp(-8_000, 8_000) as i16;
    zaf_buf.pooled_sig_q2 = if sp.ev_q4 >= 32 { 24 } else { 68 };
    zaf_buf.pooled_c_q6 = if sp.ev_q4 >= 32 { 880 } else { 280 };
    zaf_buf.sec_q8 = 118;
    zaf_buf.sat_q8 = 12;
    zaf_buf.asym_q8 = 16;
    zaf_buf.stacked_slots = if sp.ev_q4 < 0 { 4 } else { 1 };
    for (i, tile) in tiles.iter().enumerate() {
        zaf_buf.tile_dz_q2[i] = tile.defocus_q2;
        zaf_buf.tile_c_q6[i] = tile.contrast_q6;
        zaf_buf.tile_pkr_q8[i] = tile.pkr_q8;
    }
    let adz = (err_q2.abs() >> 2) as u32;
    let fv_hi = 180_000_000u32 / (1 + (adz * adz) / 2_500) + ((xorshift64(rng) & 2_047) as u32);
    let fv_lo = 120_000_000u32 / (1 + (adz * adz) / 16_000) + 400;
    FrontierFrame {
        timestamp_q2: sp.ts_q2,
        cdaf_hi: fv_hi,
        cdaf_lo: fv_lo,
        cdaf_sd: 320_000,
        cdaf_subj_hi: fv_hi,
        cdaf_subj_sd: 420_000,
        frame_age_q2: if sp.cached { 36 } else { 10 },
        cdaf_luma_q14: 8_192,
        commanded_pulse: if sp.near { sp.pulse } else { sp.pulse - 10 },
        ev_q4: sp.ev_q4,
        gyro_q8: 4,
        blur_q2: 0,
        subj_tile_mask: sp.subj_mask,
        shooting_ap_q4: 45,
        n_tiles: 9,
        motor_near: sp.near,
        sensor_mode: SensorReadoutMode::Sm9Lv60,
        svr: 0,
        pdaf_enabled: sp.pdaf_on,
        is_pre_s1_cached: sp.cached,
        subj_conf_q8: if sp.subj_mask != 0x01ff { 210 } else { 0 },
        subj_height_q8: if sp.subj_mask != 0x01ff { 52 } else { 0 },
        subj_is_head: sp.subj_mask != 0x01ff,
        tiles,
        zaf: sp.pdaf_on.then_some(&*zaf_buf),
    }
}

fn empty_phase49() -> FrontierPhase49 {
    FrontierPhase49 {
        taps_q10: [0; PHASE_CORR_TAPS],
        valid_lo: 0,
        valid_hi: 0,
        tap_sd_q10: 64,
        lag_step_q2: 112,
        pooled_dz_q2: 0,
        pooled_sig_q2: 400,
        pooled_c_q6: 0,
        sec_q8: 0,
        sat_q8: 0,
        asym_q8: 0,
        stacked_slots: 1,
        tile_dz_q2: [0; 9],
        tile_c_q6: [0; 9],
        tile_pkr_q8: [0; 9],
    }
}

fn sample_seqlock_pkt() -> VisionSeqlockRead {
    VisionSeqlockRead {
        seq_before: 12,
        seq_after: 12,
        magic: VISION_SEQLOCK_MAGIC,
        version: VISION_SEQLOCK_VERSION,
        src_frame_id: 200,
        n_boxes: 2,
        flags: 0,
        boxes: [
            VisionSeqlockBox {
                x0_q16: 32_112,
                y0_q16: 32_112,
                x1_q16: 33_423,
                y1_q16: 33_423,
                score_q15: 25_200,
                cls: 0,
                track_id: 3,
                vx_q15: 48,
                vy_q15: -16,
            },
            VisionSeqlockBox {
                x0_q16: 12_000,
                y0_q16: 10_000,
                x1_q16: 22_000,
                y1_q16: 38_000,
                score_q15: 19_000,
                cls: 1,
                track_id: 4,
                vx_q15: 0,
                vy_q15: 0,
            },
            VisionSeqlockBox::ZERO,
            VisionSeqlockBox::ZERO,
        ],
    }
}

#[inline(never)]
fn run_one_traced_step(
    ctrl: &mut FrontierController,
    ctx: FrontierCtx,
    fr: &FrontierFrame<'_>,
    pkts: &[VisionSeqlockRead; 2],
    roi: [u16; 4],
) -> u64 {
    ctrl.reset_with_ctx(ctx);
    let prior = decode_vision_seqlock_q16(pkts, 202, 12_452, false, roi)
        .map(|p| u64::from(p.tile_mask) ^ (u64::from(p.bbox.x0_q16) << 16))
        .unwrap_or(0);
    let c0 = ctrl.on_s1_fixed(Some(fr));
    let c1 = ctrl.step_fixed(fr);
    c0.0 ^ c1.0.rotate_left(17) ^ prior
}

#[inline(never)]
fn run_one_step_only(
    ctrl: &mut FrontierController,
    ctx: FrontierCtx,
    fr: &FrontierFrame<'_>,
    raw: Option<&PhaseRawStrips>,
) -> u64 {
    ctrl.reset_with_ctx(ctx);
    let rz = ctrl.upgrade_phase_with_raw(fr, raw, fr.zaf);
    let fr2 = FrontierFrame {
        zaf: rz.as_ref().or(fr.zaf),
        ..*fr
    };
    ctrl.step_fixed(&fr2).0
}

fn main() {
    let mut args = std::env::args().skip(1);
    if let Some(sub) = args.next() {
        if matches!(
            sub.as_str(),
            "trace" | "trace_step" | "trace_f7_dark" | "trace_f7_full"
        ) {
            let iters: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(1).max(1);
            let is_f7 = sub.starts_with("trace_f7");
            let is_dark = sub == "trace_f7_dark";
            let cfg = FrontierFixedConfig {
                tune: FrontierTuneQ::DEFAULT,
                alpha_q8: 140,
                rung: if is_f7 {
                    FrontierRung::F7RawPyramid
                } else {
                    FrontierRung::F5VisionPrior
                },
                cold_temp: false,
            };
            let ctx = FrontierCtx::DEFAULT;
            let mut ctrl = FrontierController::new_fixed(cfg);
            let mut rng = 0x6360_1210_C0DE_CAFEu64;
            let mut zaf = empty_phase49();
            let mut raw = Box::new(PhaseRawStrips::EMPTY);
            let fr = synth_frame(
                &mut rng,
                &mut zaf,
                &mut raw,
                SynthSpec {
                    ts_q2: 68,
                    pulse: 12,
                    true_p: 79,
                    near: false,
                    ev_q4: if is_dark { -64 } else { 96 },
                    pdaf_on: true,
                    cached: false,
                    subj_mask: if is_f7 { 0x01ff } else { 0x010 },
                    use_raw: is_f7,
                },
            );
            let mut torn = sample_seqlock_pkt();
            torn.seq_before = 11;
            let pkts = [torn, sample_seqlock_pkt()];
            let roi = [30_801u16, 30_801, 34_734, 34_734];
            let mut acc = 0u64;
            for _ in 0..iters {
                acc ^= if sub != "trace" {
                    black_box(run_one_step_only(
                        black_box(&mut ctrl),
                        black_box(ctx),
                        black_box(&fr),
                        black_box(is_f7.then_some(&raw)),
                    ))
                } else {
                    black_box(run_one_traced_step(
                        black_box(&mut ctrl),
                        black_box(ctx),
                        black_box(&fr),
                        black_box(&pkts),
                        black_box(roi),
                    ))
                };
            }
            println!("{acc:#018x}");
            return;
        }
    }

    // 1. 80-episode closed-loop bit-exact parity across F1..=F7+PreS1 + all 5 seqlock fallbacks.
    let rungs = FrontierRung::ALL;
    let evs: [i16; 6] = [192, 96, 32, 0, -32, -64];
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut zaf = empty_phase49();
    let mut raw = Box::new(PhaseRawStrips::EMPTY);
    let mut total_steps = 0u64;
    let ctx = FrontierCtx::DEFAULT;

    let roi = [30_801u16, 30_801, 34_734, 34_734];
    let ok_pkt = sample_seqlock_pkt();
    let mut torn = ok_pkt;
    torn.seq_after = 14;
    let mut bad_mag = ok_pkt;
    bad_mag.magic = 0xDEAD_BEEF;
    let checks: [Result<_, VisionSeqlockFallback>; 6] = [
        decode_vision_seqlock_q16(&[torn, ok_pkt], 202, 12_452, false, roi),
        decode_vision_seqlock_q16(&[torn, torn], 202, 12_452, false, roi),
        decode_vision_seqlock_q16(&[bad_mag], 202, 12_452, false, roi),
        decode_vision_seqlock_q16(&[ok_pkt], 210, 12_452, false, roi),
        decode_vision_seqlock_q16(&[ok_pkt], 202, 31_000, false, roi),
        decode_vision_seqlock_q16(&[ok_pkt], 202, 12_452, true, roi),
    ];
    for c in checks {
        match c {
            Ok(p) => {
                fnv1a(&mut hash, u64::from(p.tile_mask));
                fnv1a(&mut hash, u64::from(p.bbox.x0_q16));
                fnv1a(&mut hash, u64::from(p.age_frames));
            }
            Err(fb) => fnv1a(&mut hash, 0xFB00 | u64::from(fb as u8)),
        }
    }

    for ep in 0..80u64 {
        let mut rng = 0x51A7_6843_0000_0001u64 ^ ep.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let rung = rungs[(ep as usize) % rungs.len()];
        let use_raw = rung.has_f7();
        let ev_q4 = evs[((ep as usize) / 2) % evs.len()];
        let pdaf_on = (ep % 7) != 6;
        let alpha_q8 = (32 + ((ep * 29) % 210)) as u8;
        let cfg = FrontierFixedConfig {
            tune: FrontierTuneQ::DEFAULT,
            alpha_q8,
            rung,
            cold_temp: (ep % 13) == 0,
        };
        let mut ctrl = FrontierController::new_fixed(cfg);
        ctrl.reset_with_ctx(ctx);
        let mut pulse = ((ep * 17) % 110) as i16;
        let true_p = (15 + ((ep * 43) % 120)) as i16;
        let mut near = (ep & 1) == 0;
        let mask = if rung.has_f5() && (ep & 2) == 0 {
            0x010
        } else {
            0x01ff
        };
        if rung.has_f6() && pdaf_on {
            for k in (0..6i32).rev() {
                let ts = -480 - k * 67;
                let fr = synth_frame(
                    &mut rng,
                    &mut zaf,
                    &mut raw,
                    SynthSpec {
                        ts_q2: ts,
                        pulse,
                        true_p,
                        near,
                        ev_q4,
                        pdaf_on: true,
                        cached: false,
                        subj_mask: mask,
                        use_raw,
                    },
                );
                let rz_p = if use_raw {
                    ctrl.upgrade_phase_with_raw(&fr, Some(&raw), fr.zaf)
                } else {
                    None
                };
                let fr_p = FrontierFrame {
                    zaf: rz_p.as_ref().or(fr.zaf),
                    ..fr
                };
                let c = ctrl.observe_pre_s1_fixed(&fr_p);
                fnv1a(&mut hash, c.0);
                if (c.op() & 7) == 1 {
                    let tp = c.target_pulse();
                    near = tp >= pulse;
                    pulse = if near { tp } else { tp + 10 };
                }
            }
        }
        let pre = synth_frame(
            &mut rng,
            &mut zaf,
            &mut raw,
            SynthSpec {
                ts_q2: -28,
                pulse,
                true_p,
                near,
                ev_q4,
                pdaf_on,
                cached: true,
                subj_mask: mask,
                use_raw,
            },
        );
        let rz0 = if pdaf_on && use_raw {
            ctrl.upgrade_phase_with_raw(&pre, Some(&raw), pre.zaf)
        } else {
            None
        };
        let mut cmd = ctrl.on_s1_fixed(Some(&FrontierFrame {
            zaf: rz0.as_ref().or(pre.zaf),
            ..pre
        }));
        fnv1a(&mut hash, cmd.0);
        total_steps += 1;
        let mut ts = 68i32;
        for _ in 0..24 {
            let op = cmd.op() & 7;
            if op == 1 || op == 2 {
                let cm = if near { pulse } else { pulse - 10 };
                let tm = cmd.target_pulse();
                if let Some(vp) = (cmd.via_pulse() != i16::MIN).then_some(cmd.via_pulse()) {
                    near = tm >= vp;
                } else if tm != cm {
                    near = tm > cm;
                }
                pulse = if near { tm } else { tm + 10 };
            }
            if op >= 2 {
                break;
            }
            let fr = synth_frame(
                &mut rng,
                &mut zaf,
                &mut raw,
                SynthSpec {
                    ts_q2: ts,
                    pulse,
                    true_p,
                    near,
                    ev_q4,
                    pdaf_on,
                    cached: false,
                    subj_mask: mask,
                    use_raw,
                },
            );
            let rz = if pdaf_on && use_raw {
                ctrl.upgrade_phase_with_raw(&fr, Some(&raw), fr.zaf)
            } else {
                None
            };
            cmd = ctrl.step_fixed(&FrontierFrame {
                zaf: rz.as_ref().or(fr.zaf),
                ..fr
            });
            fnv1a(&mut hash, cmd.0);
            total_steps += 1;
            ts += 40;
        }
    }

    // 2. 2,000-iteration wall-clock microbenchmark (49-tap ZAF + 3x3 PDAF + Core 3 + Kalman + SPRT).
    let bench_cfg = FrontierFixedConfig {
        tune: FrontierTuneQ::DEFAULT,
        alpha_q8: 140,
        rung: FrontierRung::F5VisionPrior,
        cold_temp: false,
    };
    let mut ctrl = FrontierController::new_fixed(bench_cfg);
    ctrl.reset_with_ctx(ctx);
    let mut rng = 0xBEEF_6843_1234_5678u64;
    let fr = synth_frame(
        &mut rng,
        &mut zaf,
        &mut raw,
        SynthSpec {
            ts_q2: 68,
            pulse: 14,
            true_p: 81,
            near: false,
            ev_q4: 96,
            pdaf_on: true,
            cached: false,
            subj_mask: 0x010,
            use_raw: false,
        },
    );
    let n_bench = 2_000u32;
    let mut sink = 0u64;
    let t0 = Instant::now();
    for _ in 0..n_bench {
        ctrl.reset_with_ctx(ctx);
        sink ^= black_box(ctrl.step_fixed(black_box(&fr))).0;
    }
    let us_per_step = t0.elapsed().as_secs_f64() * 1e6 / f64::from(n_bench);
    // 3. 400-iteration wall-clock microbenchmark for `+F7` full 4-scale raw pyramid + `3x3` NC.
    let f7_cfg = FrontierFixedConfig {
        tune: FrontierTuneQ::DEFAULT,
        alpha_q8: 140,
        rung: FrontierRung::F7RawPyramid,
        cold_temp: false,
    };
    let mut f7_ctrl = FrontierController::new_fixed(f7_cfg);
    f7_ctrl.reset_with_ctx(ctx);
    let fr_f7 = synth_frame(
        &mut rng,
        &mut zaf,
        &mut raw,
        SynthSpec {
            ts_q2: 68,
            pulse: 14,
            true_p: 81,
            near: false,
            ev_q4: 96,
            pdaf_on: true,
            cached: false,
            subj_mask: 0x01ff,
            use_raw: true,
        },
    );
    let n_f7 = 400u32;
    let t1 = Instant::now();
    for _ in 0..n_f7 {
        f7_ctrl.reset_with_ctx(ctx);
        let rz =
            f7_ctrl.upgrade_phase_with_raw(black_box(&fr_f7), black_box(Some(&raw)), fr_f7.zaf);
        let f = FrontierFrame {
            zaf: rz.as_ref().or(fr_f7.zaf),
            ..fr_f7
        };
        sink ^= black_box(f7_ctrl.step_fixed(black_box(&f))).0;
    }
    let f7_us_per_step = t1.elapsed().as_secs_f64() * 1e6 / f64::from(n_f7);
    black_box(sink);

    println!(
        "{{\"arch\":\"{}\",\"state_bytes\":{},\"state_align\":{},\"cmd_bytes\":{},\"episodes\":80,\"total_steps\":{},\"fnv1a64\":\"{:#018x}\",\"bench_iters\":{},\"wall_us_per_step\":{:.3},\"f7_wall_us_per_step\":{:.3}}}",
        std::env::consts::ARCH,
        frontier_state_bytes(),
        core::mem::align_of::<FrontierController>(),
        core::mem::size_of::<PackedAfCommand>(),
        total_steps,
        hash,
        n_bench,
        us_per_step,
        f7_us_per_step
    );
}
