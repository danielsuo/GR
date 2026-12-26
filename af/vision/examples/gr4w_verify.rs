//! Standalone `GR4W v1` / `GR4W v2` inspection and cross-architecture parity
//! runner (`x86_64` vs `qemu-arm -cpu cortex-a7` NEON vs Python QAT reference).
//!
//! Usage:
//!   `gr4w_verify v1 <pack.gr4n.bin> [--m 4] [--aapcs]`
//!   `gr4w_verify v2 <pack.gr4w2.bin> [--aapcs] [--inputs <in.bin>] [--u5]`
//!
//! Binary `in.bin` format (little-endian) for `v2 --inputs`:
//! - `magic`: `b"G4WI"` (4 bytes), `n_samples: u32`
//! - Per sample: `expert_i32: i32` (`-1` = call `route_expert`),
//!   `in_len: u32`, `meta_len: u32`, `rtr_len: u32`,
//!   `roi_xywh: [f32; 4]`, `in_nhwc: [f32; in_len]`,
//!   `meta: [f32; meta_len]`, `rtr: [f32; rtr_len]`.

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::process::ExitCode;
use std::time::Instant;

use gr_af_vision::afnn::{aapcs_stats, reset_aapcs_stats, set_aapcs_guard};
use gr_af_vision::gr4w::{Gr4wDeltaCache, Gr4wModel, Gr4wModelKind, Gr4wV1Pack, Gr4wWorkspace};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_s8(&mut self) -> i8 {
        ((self.next_u64() % 255) as i32 - 127) as i8
    }

    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        lo + (hi - lo) * u
    }
}

fn fnv1a_i8(mut h: u64, data: &[i8]) -> u64 {
    for &v in data {
        h ^= u64::from(v as u8);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn fnv1a_i32(mut h: u64, data: &[i32]) -> u64 {
    for &v in data {
        for b in v.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    h
}

fn fmt_f32s(xs: &[f32]) -> String {
    let mut s = String::new();
    for (i, &v) in xs.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!("{v:.6}"));
    }
    s
}

fn fmt_i32s(xs: &[i32]) -> String {
    let mut s = String::new();
    for (i, &v) in xs.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&v.to_string());
    }
    s
}

fn run_v1(path: &str, m: usize, aapcs: bool) -> Result<(), String> {
    let raw = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    let t0 = Instant::now();
    let pack = Gr4wV1Pack::parse(&raw).map_err(|e| format!("parse v1 {path}: {e}"))?;
    reset_aapcs_stats();
    set_aapcs_guard(aapcs);
    let mut rng = SplitMix64(0x6996_0001_u64 ^ u64::from(pack.crc32()));
    let mut hash = 0xCBF2_9CE4_8422_2325_u64;
    let mut max_diff = 0_i32;
    let mut total_layers = 0_usize;
    let mut total_elems = 0_usize;
    let mut x = Vec::new();
    let mut out_a = Vec::new();
    let mut out_b = Vec::new();
    for e in 0..pack.num_experts() {
        let first = if e == 0 { 0 } else { pack.num_router_layers() };
        for (li, ly) in pack.layers().iter().enumerate().skip(first) {
            let xn = m * (ly.k as usize);
            let on = m * usize::from(ly.oc);
            x.resize(xn, 0);
            for v in &mut x {
                *v = rng.next_s8();
            }
            out_a.resize(on, 0);
            out_b.resize(on, 0);
            pack.exec_layer_s8(e, li, &x, m, &mut out_a)
                .map_err(|err| format!("exec e={e} l={li} ({}): {err}", ly.name))?;
            pack.exec_layer_s8_scalar(e, li, &x, m, &mut out_b)
                .map_err(|err| format!("scalar e={e} l={li} ({}): {err}", ly.name))?;
            for (&a, &b) in out_a.iter().zip(out_b.iter()) {
                let d = (i32::from(a) - i32::from(b)).abs();
                if d > max_diff {
                    max_diff = d;
                }
            }
            hash = fnv1a_i8(hash, &out_a);
            total_layers += 1;
            total_elems += on;
        }
    }
    let st = aapcs_stats();
    set_aapcs_guard(false);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "V1_OK model={} slot={:?} rung={} bytes={} crc=0x{:08x} K={} layers_exec={} elems={} max_neon_scalar_lsb={} fnv64=0x{:016x} aapcs={:?}",
        pack.model_id(),
        pack.slot(),
        pack.rung(),
        pack.raw_len(),
        pack.crc32(),
        pack.num_experts(),
        total_layers,
        total_elems,
        max_diff,
        hash,
        st,
    );
    eprintln!("V1_TIME model={} ms={ms:.2}", pack.model_id());
    if max_diff != 0 {
        return Err(format!("NEON vs scalar mismatch: max_diff={max_diff}"));
    }
    Ok(())
}

struct Sample {
    expert: i32,
    roi: [f32; 4],
    inp: Vec<f32>,
    meta: Vec<f32>,
    rtr: Vec<f32>,
}

fn read_u32(b: &[u8], p: &mut usize) -> Result<u32, String> {
    let s = b.get(*p..*p + 4).ok_or("truncated input bin")?;
    *p += 4;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_f32_vec(b: &[u8], p: &mut usize, n: usize) -> Result<Vec<f32>, String> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(f32::from_bits(read_u32(b, p)?));
    }
    Ok(out)
}

fn load_samples(path: &str) -> Result<Vec<Sample>, String> {
    let b = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    if b.get(0..4) != Some(b"G4WI") {
        return Err("bad G4WI magic".into());
    }
    let mut p = 4usize;
    let n = read_u32(&b, &mut p)? as usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let expert = read_u32(&b, &mut p)? as i32;
        let in_len = read_u32(&b, &mut p)? as usize;
        let meta_len = read_u32(&b, &mut p)? as usize;
        let rtr_len = read_u32(&b, &mut p)? as usize;
        let rv = read_f32_vec(&b, &mut p, 4)?;
        let inp = read_f32_vec(&b, &mut p, in_len)?;
        let meta = read_f32_vec(&b, &mut p, meta_len)?;
        let rtr = read_f32_vec(&b, &mut p, rtr_len)?;
        out.push(Sample {
            expert,
            roi: [rv[0], rv[1], rv[2], rv[3]],
            inp,
            meta,
            rtr,
        });
    }
    Ok(out)
}

fn synth_samples(model: &Gr4wModel<'_>, do_u5: bool) -> Vec<Sample> {
    let mut rng = SplitMix64(0x6996_0002_u64 ^ u64::from(model.crc32()));
    let (h, w, c) = model.in_hwc();
    let in_len = if model.kind() == Gr4wModelKind::Policy {
        0
    } else {
        h * w * c
    };
    let n = if model.num_experts() > 1 { 2 } else { 1 };
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let inp = (0..in_len).map(|_| rng.next_f32(-0.5, 0.8)).collect();
        let meta = (0..model.meta_dim())
            .map(|_| rng.next_f32(-0.6, 0.6))
            .collect();
        let rtr = (0..model.router_dim())
            .map(|_| rng.next_f32(-1.0, 1.0))
            .collect();
        let expert = if i == 0 {
            -1
        } else {
            (model.num_experts() - 1) as i32
        };
        out.push(Sample {
            expert,
            roi: [0.32, 0.30, 0.28, 0.34],
            inp,
            meta,
            rtr,
        });
    }
    // For `--u5` on `SceneNet`, append a same-expert ~25%-dirty frame (top-left
    // quadrant of 16x16 tiles) so the `kf=0` partial-tile `blend_map` path with
    // `0 < dirty_frac < 0.60` and `halo_frac < 1.0` executes on QEMU as well.
    if do_u5 && model.kind() == Gr4wModelKind::SceneNet && h >= 48 && w >= 48 {
        if let Some(prev) = out.last() {
            let mut inp = prev.inp.clone();
            let dy = (h / 32) * 16;
            let dx = (w / 32) * 16;
            for y in 0..dy {
                for x in 0..dx {
                    let base = (y * w + x) * c;
                    for ch in 0..3.min(c) {
                        let v = inp[base + ch];
                        inp[base + ch] = if v > 0.0 { v - 0.6 } else { v + 0.6 };
                    }
                }
            }
            out.push(Sample {
                expert: prev.expert,
                roi: prev.roi,
                inp,
                meta: prev.meta.clone(),
                rtr: prev.rtr.clone(),
            });
        }
    }
    out
}

fn run_v2(path: &str, inputs: Option<&str>, aapcs: bool, do_u5: bool) -> Result<(), String> {
    let raw = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    let model = Gr4wModel::parse(&raw).map_err(|e| format!("parse v2 {path}: {e}"))?;
    let samples = match inputs {
        Some(p) => load_samples(p)?,
        None => synth_samples(&model, do_u5),
    };
    let mut ws = Gr4wWorkspace::for_model(&model);
    let mut delta = if do_u5 && model.kind() == Gr4wModelKind::SceneNet {
        Some(Gr4wDeltaCache::for_model(&model).map_err(|e| format!("delta cache: {e}"))?)
    } else {
        None
    };
    reset_aapcs_stats();
    set_aapcs_guard(aapcs);
    let t0 = Instant::now();
    let mut hash = 0xCBF2_9CE4_8422_2325_u64;
    for (si, s) in samples.iter().enumerate() {
        let exp = if s.expert < 0 {
            model
                .route_expert(&s.rtr)
                .map_err(|e| format!("route s={si}: {e}"))?
        } else {
            s.expert as usize
        };
        match model.kind() {
            Gr4wModelKind::SceneNet => {
                if let Some(dc) = delta.as_mut() {
                    let mut wm = ws.as_mut();
                    let mut db = dc.as_bufs();
                    let (o, ds) = model
                        .infer_scene_u5_step(exp, &s.inp, s.roi, &s.meta, false, (&mut wm, &mut db))
                        .map_err(|e| format!("scene u5 s={si}: {e}"))?;
                    hash = fnv1a_i32(fnv1a_i32(hash, &o.raw_q16), &o.tile_fg_q16);
                    println!(
                        "S {si} exp={exp} kf={} sw={} df={:.4} hf={:.4} raw=[{}] fg=[{}] pred=[{}]",
                        ds.is_keyframe as u8,
                        ds.expert_switched as u8,
                        ds.dirty_frac,
                        ds.halo_frac,
                        fmt_i32s(&o.raw_q16),
                        fmt_i32s(&o.tile_fg_q16),
                        fmt_f32s(&o.pred),
                    );
                } else {
                    let o = model
                        .infer_scene(exp, &s.inp, s.roi, &s.meta, &mut ws.as_mut())
                        .map_err(|e| format!("scene s={si}: {e}"))?;
                    hash = fnv1a_i32(fnv1a_i32(hash, &o.raw_q16), &o.tile_fg_q16);
                    println!(
                        "S {si} exp={exp} raw=[{}] fg=[{}] pred=[{}]",
                        fmt_i32s(&o.raw_q16),
                        fmt_i32s(&o.tile_fg_q16),
                        fmt_f32s(&o.pred),
                    );
                }
            }
            Gr4wModelKind::SplitPupil => {
                let o = model
                    .infer_split_pupil(exp, &s.inp, &s.meta, &mut ws.as_mut())
                    .map_err(|e| format!("sp s={si}: {e}"))?;
                hash = fnv1a_i32(hash, &o.raw_q16);
                println!(
                    "S {si} exp={exp} raw=[{}] pred=[{}]",
                    fmt_i32s(&o.raw_q16),
                    fmt_f32s(&o.pred)
                );
            }
            Gr4wModelKind::Defocus2 | Gr4wModelKind::Defocus3 => {
                let o = model
                    .infer_defocus(exp, &s.inp, &s.meta, &mut ws.as_mut())
                    .map_err(|e| format!("dfd s={si}: {e}"))?;
                hash = fnv1a_i32(hash, &o.raw_q16);
                println!(
                    "S {si} exp={exp} raw=[{}] pred=[{}]",
                    fmt_i32s(&o.raw_q16),
                    fmt_f32s(&o.pred)
                );
            }
            Gr4wModelKind::Policy => {
                let f: [f32; 28] = s
                    .meta
                    .as_slice()
                    .try_into()
                    .map_err(|_| "policy meta != 28")?;
                let o = model
                    .infer_policy(&f)
                    .map_err(|e| format!("pol s={si}: {e}"))?;
                hash = fnv1a_i8(hash, &o.raw_s8);
                let ri: [i32; 6] = o.raw_s8.map(i32::from);
                println!(
                    "S {si} exp=0 raw=[{}] pred=[{}]",
                    fmt_i32s(&ri),
                    fmt_f32s(&o.pred)
                );
            }
        }
    }
    let st = aapcs_stats();
    set_aapcs_guard(false);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "V2_OK kind={:?} bytes={} ram={} crc=0x{:08x} K={} ops={} n={} fnv64=0x{:016x} aapcs={:?}",
        model.kind(),
        model.raw_len(),
        model.total_ram_bytes(),
        model.crc32(),
        model.num_experts(),
        model.num_ops(),
        samples.len(),
        hash,
        st,
    );
    eprintln!("V2_TIME path={path} n={} ms={ms:.2}", samples.len());
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: gr4w_verify <v1|v2> <pack> [--m N] [--inputs FILE] [--aapcs] [--u5]");
        return ExitCode::FAILURE;
    }
    let mode = args[0].as_str();
    let path = args[1].as_str();
    let mut m = 4usize;
    let mut aapcs = false;
    let mut do_u5 = false;
    let mut inputs: Option<&str> = None;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--aapcs" => aapcs = true,
            "--u5" => do_u5 = true,
            "--m" if i + 1 < args.len() => {
                i += 1;
                match args[i].parse() {
                    Ok(v) => m = v,
                    Err(e) => {
                        eprintln!("bad --m: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--inputs" if i + 1 < args.len() => {
                i += 1;
                inputs = Some(args[i].as_str());
            }
            other => {
                eprintln!("unknown arg: {other}");
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }
    let res = match mode {
        "v1" => run_v1(path, m, aapcs),
        "v2" => run_v2(path, inputs, aapcs, do_u5),
        _ => Err(format!("unknown mode {mode}")),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ERROR: {e}");
            ExitCode::FAILURE
        }
    }
}
