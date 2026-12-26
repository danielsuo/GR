//! Standalone `AFQW v1` inspection and cross-architecture parity runner
//! (`x86_64` vs `qemu-arm -cpu cortex-a7` vs `af/scripts/{af_common,train}.py`).
//!
//! Usage:
//!   `afqw_verify eval <model.afqw> <inputs.bin>`
//!   `afqw_verify inspect <model.afqw>`
//!
//! Binary `inputs.bin` format (little-endian):
//! - `magic`: `b"AFQI"` (4 bytes)
//! - `n_samples`: `u32`
//! - `n_cal_probes`: `u32`, followed by `n_cal_probes` `f64` values
//! - For each sample:
//!   - If `mlp`: `x_len: u32`, `x: [f64; x_len]`
//!   - If `physics_res`: `flags: u32` (bit 0 = `apply_feat_norm`, bit 1 = `img` is `u8`),
//!     `x_len: u32`, `img_len: u32`, `cond_len: u32`, `anchor_mu_um: f64`,
//!     `anchor_sig_um: f64`, `x: [f32; x_len]`, `img: [u8|f32; img_len]`,
//!     `cond: [f32; cond_len]`.

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::process::ExitCode;

use gr_af_core::profiles::RICOH_GR4;
use gr_af_vision::afqw::{
    estimate_afqw_cost, AfqwArchKind, AfqwModel, AfqwSpatialInput, PhysicsResInput,
};

struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "input offset overflow".to_string())?;
        if end > self.b.len() {
            return Err(format!("truncated input at {} (need {n})", self.pos));
        }
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32, String> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn f64(&mut self) -> Result<f64, String> {
        let s = self.take(8)?;
        Ok(f64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn f32_vec(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let s = self.take(n.checked_mul(4).ok_or("f32 len overflow")?)?;
        Ok(s.as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect())
    }

    fn f64_vec(&mut self, n: usize) -> Result<Vec<f64>, String> {
        let s = self.take(n.checked_mul(8).ok_or("f64 len overflow")?)?;
        Ok(s.as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(f64::from_le_bytes)
            .collect())
    }
}

fn fnv1a_u64(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn quant_digest(model: &AfqwModel<'_>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for t in model.tensors() {
        h = fnv1a_u64(h, t.name.as_bytes());
        h = fnv1a_u64(h, &[0, t.bits]);
        for r in 0..t.rows {
            h = fnv1a_u64(h, &t.scale_f32(r).to_le_bytes());
            h = fnv1a_u64(h, &t.bias_q16(r).to_le_bytes());
            for c in 0..t.cols {
                let q = t.quant_weight(r, c).unwrap_or(0);
                h = fnv1a_u64(h, &[q as u8]);
            }
        }
    }
    h
}

fn print_meta(model: &AfqwModel<'_>) -> Result<(), String> {
    let a = model.arch();
    let (ap, tp) = a.param_counts().map_err(|e| e.to_string())?;
    let (am, tm) = a.mac_counts().map_err(|e| e.to_string())?;
    let kind = a.afds_kind.map_or("none", |k| k.as_str());
    let cal = model.calibration();
    let arena_elems = match a.arch_kind {
        AfqwArchKind::Mlp => model.mlp_arena_f64_len().map_err(|e| e.to_string())?,
        AfqwArchKind::PhysicsRes => model
            .physics_res_arena_f32_len()
            .map_err(|e| e.to_string())?,
    };
    println!(
        "META camera={} family={} arch={} kind={} quant={} k={} tk={} unit_gate={} in_dim={} out_dim={} ap={} tp={} am={} tm={} bytes={} arena={} uses_phase={} cal_mode={} cal_knots={} cal_split={} has_fnorm={} qhash={:016x}",
        model.camera_id(),
        a.family.as_str(),
        a.arch_kind.as_str(),
        kind,
        model.quant_mode().as_str(),
        a.num_experts,
        a.top_k,
        a.unit_gate_top1,
        a.in_dim,
        a.out_dim,
        ap,
        tp,
        am,
        tm,
        model.raw_bytes_len(),
        arena_elems,
        model.uses_phase(),
        cal.mode.as_str(),
        cal.n_knots,
        cal.fit_split,
        model.feat_norm().is_some(),
        quant_digest(model),
    );
    let cost = estimate_afqw_cost(a, model.quant_mode(), &RICOH_GR4.body.compute)
        .map_err(|e| e.to_string())?;
    println!(
        "COST a7_cyc={} lat_800_ms={:.9} flat_800_ms={:.9} enc_macs={} trunk_macs={} enc_cyc={} enc_nonmac={} trunk_cyc={} trunk_nonmac={} feat_cyc={} energy_mwh={:.12}",
        cost.a7_strict_cycles,
        cost.a7_800mhz_latency_ms,
        cost.flat_ref_800mhz_latency_ms,
        cost.encoder_mac.active_macs,
        cost.trunk_mac.active_macs,
        cost.encoder_mac.cycles,
        cost.encoder_nonmac_cycles,
        cost.trunk_mac.cycles,
        cost.trunk_nonmac_cycles,
        cost.feature_cycles,
        cost.energy_mwh,
    );
    Ok(())
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        return Err("usage: afqw_verify <inspect|eval> <model.afqw> [inputs.bin]".to_string());
    }
    let cmd = args[1].as_str();
    let blob = fs::read(&args[2]).map_err(|e| format!("read {}: {e}", args[2]))?;
    let model = AfqwModel::parse(&blob).map_err(|e| format!("parse failed: {e}"))?;
    print_meta(&model)?;
    if cmd == "inspect" {
        return Ok(());
    }
    if cmd != "eval" || args.len() != 4 {
        return Err("usage: afqw_verify eval <model.afqw> <inputs.bin>".to_string());
    }
    let inp = fs::read(&args[3]).map_err(|e| format!("read {}: {e}", args[3]))?;
    let mut rd = Reader { b: &inp, pos: 0 };
    if rd.take(4)? != b"AFQI" {
        return Err("bad AFQI magic".to_string());
    }
    let n_samples = rd.u32()? as usize;
    let n_cal = rd.u32()? as usize;
    let cal_probes = rd.f64_vec(n_cal)?;
    for (i, &b_um) in cal_probes.iter().enumerate() {
        let out = model
            .calibration()
            .apply_scalar(b_um)
            .map_err(|e| e.to_string())?;
        println!("CAL {i} {b_um:.17e} {out:.17e} {:016x}", out.to_bits());
    }
    match model.arch().arch_kind {
        AfqwArchKind::Mlp => {
            let need = model.mlp_arena_f64_len().map_err(|e| e.to_string())?;
            let mut arena = vec![0.0f64; need];
            for i in 0..n_samples {
                let x_len = rd.u32()? as usize;
                let x = rd.f64_vec(x_len)?;
                let out = model
                    .forward_mlp(&x, &mut arena)
                    .map_err(|e| e.to_string())?;
                let exps: Vec<String> =
                    out.active_experts().iter().map(|e| e.to_string()).collect();
                let raws: Vec<String> = out.outputs.iter().map(|v| format!("{v:.17e}")).collect();
                println!(
                    "SAMPLE {i} mu={:.17e} b_raw={:.17e} b_cal={:.17e} scale={:.17e} experts={} raw={}",
                    out.mu_defocus_um,
                    out.b_raw_um,
                    out.b_cal_um,
                    out.b_cal_um,
                    exps.join(","),
                    raws.join(","),
                );
            }
        }
        AfqwArchKind::PhysicsRes => {
            let need = model
                .physics_res_arena_f32_len()
                .map_err(|e| e.to_string())?;
            let mut arena = vec![0.0f32; need];
            for i in 0..n_samples {
                let flags = rd.u32()?;
                let x_len = rd.u32()? as usize;
                let img_len = rd.u32()? as usize;
                let cond_len = rd.u32()? as usize;
                let anchor_mu_um = rd.f64()?;
                let anchor_sig_um = rd.f64()?;
                let x = rd.f32_vec(x_len)?;
                let img_u8;
                let img_f32;
                let img = if (flags & 2) != 0 {
                    img_u8 = rd.take(img_len)?;
                    AfqwSpatialInput::U8(img_u8)
                } else {
                    img_f32 = rd.f32_vec(img_len)?;
                    AfqwSpatialInput::F32(&img_f32)
                };
                let cond = rd.f32_vec(cond_len)?;
                let out = model
                    .forward_physics_res(
                        &PhysicsResInput {
                            x: &x,
                            apply_feat_norm: (flags & 1) != 0,
                            img,
                            cond: &cond,
                            anchor_mu_um,
                            anchor_sig_um,
                        },
                        &mut arena,
                    )
                    .map_err(|e| e.to_string())?;
                let exps: Vec<String> =
                    out.active_experts().iter().map(|e| e.to_string()).collect();
                let raws: Vec<String> = out.raw().iter().map(|v| format!("{v:.9e}")).collect();
                println!(
                    "SAMPLE {i} mu={:.17e} b_raw={:.17e} b_cal={:.17e} scale={:.17e} experts={} raw={}",
                    out.mu_defocus_um,
                    out.b_raw_um,
                    out.b_cal_um,
                    out.scale_um,
                    exps.join(","),
                    raws.join(","),
                );
            }
        }
    }
    if rd.pos != inp.len() {
        return Err(format!(
            "trailing {} bytes in inputs.bin",
            inp.len() - rd.pos
        ));
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("afqw_verify: {e}");
            ExitCode::FAILURE
        }
    }
}
