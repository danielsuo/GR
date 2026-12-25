//! Host vs ARMv7 Cortex-A7 (`qemu-arm -cpu cortex-a7`) bit-exact parity, dynamic instruction
//! trace, and wall-clock step-latency harness for the pure-integer GR IV frontier cave kernel.

use gr_af_core::gr4_frontier::{
    Gr4CaveCmd, Gr4FrontierCaveConfig, Gr4FrontierTile, Gr4FrontierTuneQ, Gr4FrontierZaf49,
};
use gr_af_core::{
    decode_core3_seqlock_q16, gr4_frontier_state_bytes, Core3SeqlockBox, Core3SeqlockFallback,
    Core3SeqlockRead, Gr4FrontierController, Gr4FrontierCtx, Gr4FrontierFrame, Gr4FrontierRung,
    Gr4SensorMode, GR4_CORE3_SEQLOCK_MAGIC, GR4_CORE3_SEQLOCK_VERSION, GR4_ZAF_CORR_TAPS,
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
}

fn synth_frame<'a>(
    rng: &mut u64,
    zaf_buf: &'a mut Gr4FrontierZaf49,
    sp: SynthSpec,
) -> Gr4FrontierFrame<'a> {
    let err_q2 = (i32::from(sp.true_p) - i32::from(sp.pulse)) * 29;
    let mut tiles = [Gr4FrontierTile::ZERO; 9];
    for (i, t) in tiles.iter_mut().enumerate() {
        let jit = ((xorshift64(rng) & 31) as i32) - 16;
        let dz = if i == 8 && (rng.wrapping_shr(9) & 3) == 0 {
            err_q2 - 360 + jit
        } else {
            err_q2 + jit
        };
        *t = Gr4FrontierTile {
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
    zaf_buf.valid_hi = (1u32 << (GR4_ZAF_CORR_TAPS - 32)) - 1;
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
    Gr4FrontierFrame {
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
        sensor_mode: Gr4SensorMode::Sm9Lv60,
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

fn empty_zaf() -> Gr4FrontierZaf49 {
    Gr4FrontierZaf49 {
        taps_q10: [0; GR4_ZAF_CORR_TAPS],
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

fn sample_seqlock_pkt() -> Core3SeqlockRead {
    Core3SeqlockRead {
        seq_before: 12,
        seq_after: 12,
        magic: GR4_CORE3_SEQLOCK_MAGIC,
        version: GR4_CORE3_SEQLOCK_VERSION,
        src_frame_id: 200,
        n_boxes: 2,
        flags: 0,
        boxes: [
            Core3SeqlockBox {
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
            Core3SeqlockBox {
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
            Core3SeqlockBox::ZERO,
            Core3SeqlockBox::ZERO,
        ],
    }
}

#[inline(never)]
fn run_one_traced_step(
    ctrl: &mut Gr4FrontierController,
    ctx: Gr4FrontierCtx,
    fr: &Gr4FrontierFrame<'_>,
    pkts: &[Core3SeqlockRead; 2],
    roi: [u16; 4],
) -> u64 {
    ctrl.reset_with_ctx(ctx);
    let prior = decode_core3_seqlock_q16(pkts, 202, 12_452, false, roi)
        .map(|p| u64::from(p.tile_mask) ^ (u64::from(p.bbox.x0_q16) << 16))
        .unwrap_or(0);
    let c0 = ctrl.on_s1_cave(Some(fr));
    let c1 = ctrl.step_cave(fr);
    c0.0 ^ c1.0.rotate_left(17) ^ prior
}

#[inline(never)]
fn run_one_step_only(
    ctrl: &mut Gr4FrontierController,
    ctx: Gr4FrontierCtx,
    fr: &Gr4FrontierFrame<'_>,
) -> u64 {
    ctrl.reset_with_ctx(ctx);
    ctrl.step_cave(fr).0
}

fn main() {
    let mut args = std::env::args().skip(1);
    if let Some(sub) = args.next() {
        if sub == "trace" || sub == "trace_step" {
            let iters: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(1).max(1);
            let cfg = Gr4FrontierCaveConfig {
                tune: Gr4FrontierTuneQ::DEFAULT,
                alpha_q8: 140,
                rung: Gr4FrontierRung::F5VisionPrior,
                cold_temp: false,
            };
            let ctx = Gr4FrontierCtx::DEFAULT_GR4;
            let mut ctrl = Gr4FrontierController::new_cave(cfg);
            let mut rng = 0x6360_1210_C0DE_CAFEu64;
            let mut zaf = empty_zaf();
            let fr = synth_frame(
                &mut rng,
                &mut zaf,
                SynthSpec {
                    ts_q2: 68,
                    pulse: 12,
                    true_p: 79,
                    near: false,
                    ev_q4: 96,
                    pdaf_on: true,
                    cached: false,
                    subj_mask: 0x010,
                },
            );
            let mut torn = sample_seqlock_pkt();
            torn.seq_before = 11;
            let pkts = [torn, sample_seqlock_pkt()];
            let roi = [30_801u16, 30_801, 34_734, 34_734];
            let mut acc = 0u64;
            for _ in 0..iters {
                acc ^= if sub == "trace_step" {
                    black_box(run_one_step_only(
                        black_box(&mut ctrl),
                        black_box(ctx),
                        black_box(&fr),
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

    // 1. 64-episode closed-loop bit-exact parity across F1..=F6 + all 5 seqlock fallback modes.
    let rungs = [
        Gr4FrontierRung::F1BayesSprt,
        Gr4FrontierRung::F2InfoStack,
        Gr4FrontierRung::F3FlybyCdaf,
        Gr4FrontierRung::F4KalmanFlyby,
        Gr4FrontierRung::F5VisionPrior,
        Gr4FrontierRung::F6PreS1Mode0,
    ];
    let evs: [i16; 6] = [192, 96, 32, 0, -32, -64];
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut zaf = empty_zaf();
    let mut total_steps = 0u64;
    let ctx = Gr4FrontierCtx::DEFAULT_GR4;

    let roi = [30_801u16, 30_801, 34_734, 34_734];
    let ok_pkt = sample_seqlock_pkt();
    let mut torn = ok_pkt;
    torn.seq_after = 14;
    let mut bad_mag = ok_pkt;
    bad_mag.magic = 0xDEAD_BEEF;
    let checks: [Result<_, Core3SeqlockFallback>; 6] = [
        decode_core3_seqlock_q16(&[torn, ok_pkt], 202, 12_452, false, roi),
        decode_core3_seqlock_q16(&[torn, torn], 202, 12_452, false, roi),
        decode_core3_seqlock_q16(&[bad_mag], 202, 12_452, false, roi),
        decode_core3_seqlock_q16(&[ok_pkt], 210, 12_452, false, roi),
        decode_core3_seqlock_q16(&[ok_pkt], 202, 31_000, false, roi),
        decode_core3_seqlock_q16(&[ok_pkt], 202, 12_452, true, roi),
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

    for ep in 0..64u64 {
        let mut rng = 0x51A7_6843_0000_0001u64 ^ ep.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let rung = rungs[(ep as usize) % rungs.len()];
        let ev_q4 = evs[((ep as usize) / 2) % evs.len()];
        let pdaf_on = (ep % 7) != 6;
        let alpha_q8 = (32 + ((ep * 29) % 210)) as u8;
        let cfg = Gr4FrontierCaveConfig {
            tune: Gr4FrontierTuneQ::DEFAULT,
            alpha_q8,
            rung,
            cold_temp: (ep % 13) == 0,
        };
        let mut ctrl = Gr4FrontierController::new_cave(cfg);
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
                    SynthSpec {
                        ts_q2: ts,
                        pulse,
                        true_p,
                        near,
                        ev_q4,
                        pdaf_on: true,
                        cached: false,
                        subj_mask: mask,
                    },
                );
                let c = ctrl.observe_pre_s1_cave(&fr);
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
            SynthSpec {
                ts_q2: -28,
                pulse,
                true_p,
                near,
                ev_q4,
                pdaf_on,
                cached: true,
                subj_mask: mask,
            },
        );
        let mut cmd = ctrl.on_s1_cave(Some(&pre));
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
                SynthSpec {
                    ts_q2: ts,
                    pulse,
                    true_p,
                    near,
                    ev_q4,
                    pdaf_on,
                    cached: false,
                    subj_mask: mask,
                },
            );
            cmd = ctrl.step_cave(&fr);
            fnv1a(&mut hash, cmd.0);
            total_steps += 1;
            ts += 40;
        }
    }

    // 2. 2,000-iteration wall-clock microbenchmark (49-tap ZAF + 3x3 PDAF + Core 3 + Kalman + SPRT).
    let bench_cfg = Gr4FrontierCaveConfig {
        tune: Gr4FrontierTuneQ::DEFAULT,
        alpha_q8: 140,
        rung: Gr4FrontierRung::F5VisionPrior,
        cold_temp: false,
    };
    let mut ctrl = Gr4FrontierController::new_cave(bench_cfg);
    ctrl.reset_with_ctx(ctx);
    let mut rng = 0xBEEF_6843_1234_5678u64;
    let fr = synth_frame(
        &mut rng,
        &mut zaf,
        SynthSpec {
            ts_q2: 68,
            pulse: 14,
            true_p: 81,
            near: false,
            ev_q4: 96,
            pdaf_on: true,
            cached: false,
            subj_mask: 0x010,
        },
    );
    let n_bench = 2_000u32;
    let mut sink = 0u64;
    let t0 = Instant::now();
    for _ in 0..n_bench {
        ctrl.reset_with_ctx(ctx);
        sink ^= black_box(ctrl.step_cave(black_box(&fr))).0;
    }
    let us_per_step = t0.elapsed().as_secs_f64() * 1e6 / f64::from(n_bench);
    black_box(sink);

    println!(
        "{{\"arch\":\"{}\",\"state_bytes\":{},\"state_align\":{},\"cmd_bytes\":{},\"episodes\":64,\"total_steps\":{},\"fnv1a64\":\"{:#018x}\",\"bench_iters\":{},\"wall_us_per_step\":{:.3}}}",
        std::env::consts::ARCH,
        gr4_frontier_state_bytes(),
        core::mem::align_of::<Gr4FrontierController>(),
        core::mem::size_of::<Gr4CaveCmd>(),
        total_steps,
        hash,
        n_bench,
        us_per_step
    );
}
