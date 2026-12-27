//! Standalone, vendor-agnostic ARMv7-A Linux `PersonHead-Nano` parity, inference,
//! profile, and single-frame instruction-trace runner (compiles natively on
//! `x86_64` and as a static `armv7-unknown-linux-musleabihf` ELF for
//! `qemu-arm -cpu cortex-a7`; binary name preserved from Ricoh GR Core 3).

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Parser, Subcommand};
use gr_af_vision::active_backend;
use gr_af_vision::decode::{
    decode, AfAnchorKind, AfTarget, DecodeConfig, Detection, SubjectClass, MAX_DETECTIONS_PER_CLASS,
};
use gr_af_vision::person_head::{
    forward, forward_observed, total_macs, HeadOutputs, LayerKind, PersonHeadArena,
    ValidatedWeights, ARENA_BYTES, HEAD_OUTPUT_BYTES, INPUT_BYTES, INPUT_H, INPUT_W,
    LAYER_PROFILES, MAX_ARENA_BUDGET_BYTES, MAX_WEIGHT_BUDGET_BYTES, PEAK_RAM_WITH_HEADS_BYTES,
    PEAK_RAM_WITH_INPUT_AND_HEADS_BYTES,
};
use gr_af_vision::preprocess::{letterbox_rgb_to_ycbcr_i8, Letterbox};
use gr_af_vision::weights::{
    OwnedPersonHeadWeights, BIAS_I32_BYTES, DEFAULT_SYNTHETIC_SEED, EXP_LUT_Q10, LUT_BYTES,
    MULT_I32_BYTES, Q7_FILE_BYTES, SHIFT_I8_BYTES, SIGMOID_LUT_Q16, TOTAL_PARAM_AND_LUT_BYTES,
    TOTAL_PARAM_BYTES, WEIGHT_Q7_BYTES,
};
use serde::Serialize;
use sha2::{Digest, Sha256};

#[derive(Parser)]
#[command(name = "gr-core3-vision")]
struct Cli {
    /// Path to a `GRPHQ7` v1 `.q7` weights file (required for `infer` unless
    /// `--synthetic-seed` is explicitly supplied).
    #[arg(long, global = true, conflicts_with = "synthetic_seed")]
    weights: Option<PathBuf>,
    /// Use deterministic seeded synthetic `q7` weights (zero-download CI/parity).
    #[arg(long, global = true, conflicts_with = "weights")]
    synthetic_seed: Option<u64>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run bit-exact layer-by-layer tensor & detection parity (active backend vs scalar).
    Parity {
        #[arg(long)]
        person_thr: Option<f32>,
        #[arg(long)]
        head_thr: Option<f32>,
        #[arg(long)]
        nms_thr: Option<f32>,
        #[arg(long)]
        json_out: Option<PathBuf>,
        /// Optional PNG paths (real images).
        images: Vec<PathBuf>,
    },
    /// Run inference on PNG images and emit exact Q16 detections + AF target JSON.
    Infer {
        #[arg(long)]
        person_thr: Option<f32>,
        #[arg(long)]
        head_thr: Option<f32>,
        #[arg(long)]
        nms_thr: Option<f32>,
        #[arg(long, default_value_t = MAX_DETECTIONS_PER_CLASS)]
        max_per_class: usize,
        #[arg(long)]
        json_out: Option<PathBuf>,
        images: Vec<PathBuf>,
    },
    /// Emit exact MACs, weight/RAM bytes, analytical Cortex-A7 budget, and wall timing.
    Profile {
        #[arg(long, default_value_t = 20)]
        iters: usize,
        #[arg(long)]
        json_out: Option<PathBuf>,
    },
    /// Run `iters` iterations of `forward() + decode()` on the deterministic ramp
    /// input (for `qemu-arm -d in_asm,exec,nochain` differential instruction counting).
    Trace {
        #[arg(long, default_value_t = 1)]
        iters: usize,
    },
}

#[derive(Serialize)]
struct DetJson {
    class: &'static str,
    score_q16: u16,
    cls_q16: u16,
    iou_q16: u16,
    x0_q16: u16,
    y0_q16: u16,
    x1_q16: u16,
    y1_q16: u16,
    stride: u8,
}

impl From<Detection> for DetJson {
    fn from(d: Detection) -> Self {
        Self {
            class: match d.class {
                SubjectClass::Person => "person",
                SubjectClass::Head => "head",
            },
            score_q16: d.score_q16,
            cls_q16: d.cls_q16,
            iou_q16: d.iou_q16,
            x0_q16: d.x0_q16,
            y0_q16: d.y0_q16,
            x1_q16: d.x1_q16,
            y1_q16: d.y1_q16,
            stride: d.stride,
        }
    }
}

#[derive(Serialize)]
struct AfJson {
    anchor: &'static str,
    x_q16: u16,
    y_q16: u16,
    score_q16: u16,
    priority_u32: u32,
    box_x0_q16: u16,
    box_y0_q16: u16,
    box_x1_q16: u16,
    box_y1_q16: u16,
}

impl From<AfTarget> for AfJson {
    fn from(t: AfTarget) -> Self {
        Self {
            anchor: match t.anchor {
                AfAnchorKind::HeadEyePlane => "head_eye_plane",
                AfAnchorKind::PersonUpperTorso => "person_upper_torso",
            },
            x_q16: t.x_q16,
            y_q16: t.y_q16,
            score_q16: t.score_q16,
            priority_u32: t.priority_u32,
            box_x0_q16: t.box_x0_q16,
            box_y0_q16: t.box_y0_q16,
            box_x1_q16: t.box_x1_q16,
            box_y1_q16: t.box_y1_q16,
        }
    }
}

#[derive(Serialize)]
struct ParityCase {
    name: String,
    kind: &'static str,
    input_sha256: String,
    all_38_tensors_sha256: String,
    head_sha256: String,
    matched_local_scalar_tensors: bool,
    matched_local_scalar_detections: bool,
    detections: Vec<DetJson>,
    af_target: Option<AfJson>,
}

#[derive(Serialize)]
struct ParityPayload {
    weights_source: String,
    weights_sha256: String,
    luts_sha256: String,
    person_score_thr_q16: u16,
    head_score_thr_q16: u16,
    nms_iou_thr_q16: u16,
    cases: Vec<ParityCase>,
}

#[derive(Serialize)]
struct ParityReport {
    arch: &'static str,
    backend: &'static str,
    payload_sha256: String,
    payload: ParityPayload,
}

#[derive(Serialize)]
struct InferItem {
    name: String,
    src_w: u32,
    src_h: u32,
    head_sha256: String,
    detections: Vec<DetJson>,
    af_target: Option<AfJson>,
}

#[derive(Serialize)]
struct InferReport {
    arch: &'static str,
    backend: &'static str,
    weights_source: String,
    weights_sha256: String,
    person_score_thr_q16: u16,
    head_score_thr_q16: u16,
    nms_iou_thr_q16: u16,
    items: Vec<InferItem>,
}

#[derive(Serialize)]
struct LayerStat {
    name: &'static str,
    kind: &'static str,
    out_h: usize,
    out_w: usize,
    c_in: usize,
    c_out: usize,
    macs: u64,
    out_elems: u64,
}

#[derive(Serialize)]
struct ProfileReport {
    arch: &'static str,
    backend: &'static str,
    weights_source: String,
    weights_sha256: String,
    luts_sha256: String,
    input_shape_whc: [usize; 3],
    total_macs: u64,
    stem_macs: u64,
    stem_padded_macs: u64,
    dw3_macs: u64,
    pw1_macs: u64,
    total_out_elems: u64,
    weight_q7_bytes: usize,
    bias_i32_bytes: usize,
    mult_i32_bytes: usize,
    shift_i8_bytes: usize,
    lut_bytes: usize,
    q7_file_bytes: usize,
    total_param_bytes: usize,
    total_param_and_lut_bytes: usize,
    max_weight_budget_bytes: usize,
    arena_bytes: usize,
    head_output_bytes: usize,
    input_bytes: usize,
    peak_ram_with_heads_bytes: usize,
    peak_ram_with_input_and_heads_bytes: usize,
    max_arena_budget_bytes: usize,
    analytical_model_note: &'static str,
    analytical_q7x8_cycles: u64,
    analytical_q7x8_ms_600mhz: f64,
    analytical_q7x8_ms_800mhz: f64,
    analytical_q7x8_padded_stem_cycles: u64,
    analytical_q7x8_padded_stem_ms_600mhz: f64,
    analytical_q7x8_padded_stem_ms_800mhz: f64,
    analytical_conservative_q8_cycles: u64,
    analytical_conservative_q8_ms_600mhz: f64,
    analytical_conservative_q8_ms_800mhz: f64,
    bench_iters: usize,
    host_or_qemu_wall_ms_per_frame_not_on_device: f64,
    layers: Vec<LayerStat>,
}

fn i8_as_u8(s: &[i8]) -> &[u8] {
    // SAFETY: `i8` and `u8` share identical size, alignment, and valid bit patterns.
    unsafe { core::slice::from_raw_parts(s.as_ptr().cast::<u8>(), s.len()) }
}

fn sha_i8(s: &[i8]) -> String {
    let mut h = Sha256::new();
    h.update(i8_as_u8(s));
    hex::encode(h.finalize())
}

fn sha_heads(o: &HeadOutputs) -> String {
    let mut h = Sha256::new();
    h.update(i8_as_u8(&o.p2));
    h.update(i8_as_u8(&o.p3));
    h.update(i8_as_u8(&o.p4));
    hex::encode(h.finalize())
}

fn load_png_ycbcr(path: &Path, out: &mut [i8; INPUT_BYTES]) -> Result<Letterbox, String> {
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut decoder = png::Decoder::new(BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|e| format!("png info {}: {e}", path.display()))?;
    let buf_len = reader
        .output_buffer_size()
        .ok_or_else(|| format!("png output buffer size overflow in {}", path.display()))?;
    let mut buf = vec![0_u8; buf_len];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| format!("png frame {}: {e}", path.display()))?;
    let bytes = &buf[..info.buffer_size()];
    let w = info.width as usize;
    let h = info.height as usize;
    let rgb = match info.color_type {
        png::ColorType::Rgb => bytes.to_vec(),
        png::ColorType::Rgba => {
            let mut v = Vec::with_capacity(w * h * 3);
            for px in bytes.as_chunks::<4>().0 {
                v.extend_from_slice(&px[..3]);
            }
            v
        }
        png::ColorType::Grayscale => {
            let mut v = Vec::with_capacity(w * h * 3);
            for &g in bytes {
                v.extend_from_slice(&[g, g, g]);
            }
            v
        }
        png::ColorType::GrayscaleAlpha => {
            let mut v = Vec::with_capacity(w * h * 3);
            for px in bytes.as_chunks::<2>().0 {
                v.extend_from_slice(&[px[0], px[0], px[0]]);
            }
            v
        }
        other => {
            return Err(format!(
                "unsupported PNG color type {other:?} in {}",
                path.display()
            ))
        }
    };
    letterbox_rgb_to_ycbcr_i8(&rgb, w, h, out)
        .map_err(|e| format!("letterbox {}: {e}", path.display()))
}

fn make_ramp() -> Box<[i8; INPUT_BYTES]> {
    let mut r = Box::new([0_i8; INPUT_BYTES]);
    for i in 0..INPUT_BYTES {
        r[i] = (((i * 37 + 13) % 256) as i16 - 128) as i8;
    }
    r
}

fn make_cfg(p: Option<f32>, h: Option<f32>, n: Option<f32>, max_per_class: usize) -> DecodeConfig {
    let d = DecodeConfig::DEFAULT;
    DecodeConfig {
        person_score_thr_q16: p.map_or(d.person_score_thr_q16, DecodeConfig::prob_to_q16),
        head_score_thr_q16: h.map_or(d.head_score_thr_q16, DecodeConfig::prob_to_q16),
        nms_iou_thr_q16: n.map_or(d.nms_iou_thr_q16, DecodeConfig::prob_to_q16),
        max_per_class,
    }
}

fn write_json<T: Serialize>(val: &T, out: Option<&Path>) -> Result<(), String> {
    let text = serde_json::to_string_pretty(val).map_err(|e| e.to_string())?;
    match out {
        Some(p) => {
            std::fs::write(p, text + "\n").map_err(|e| format!("write {}: {e}", p.display()))
        }
        None => {
            use std::io::Write;
            match writeln!(std::io::stdout(), "{text}") {
                Ok(()) => Ok(()),
                Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
                Err(e) => Err(e.to_string()),
            }
        }
    }
}

fn run_parity_case(
    vw: ValidatedWeights<'_>,
    name: String,
    kind: &'static str,
    inp: &[i8; INPUT_BYTES],
    lb: Letterbox,
    cfg: DecodeConfig,
    arena: &mut PersonHeadArena,
) -> ParityCase {
    let mut out_ref = Box::new(HeadOutputs::new());
    let mut out_got = Box::new(HeadOutputs::new());
    let mut h_ref = Sha256::new();
    let mut h_got = Sha256::new();
    let mut cnt_ref = 0_usize;
    let mut cnt_got = 0_usize;
    forward_observed(vw, inp, arena, &mut out_ref, false, |l, t| {
        h_ref.update(l.as_bytes());
        h_ref.update(i8_as_u8(t));
        cnt_ref += 1;
    });
    forward_observed(vw, inp, arena, &mut out_got, true, |l, t| {
        h_got.update(l.as_bytes());
        h_got.update(i8_as_u8(t));
        cnt_got += 1;
    });
    assert_eq!(cnt_ref, 38);
    assert_eq!(cnt_got, 38);
    let d_ref = hex::encode(h_ref.finalize());
    let d_got = hex::encode(h_got.finalize());
    let dec_ref = decode(&out_ref, lb, cfg);
    let dec_got = decode(&out_got, lb, cfg);
    ParityCase {
        name,
        kind,
        input_sha256: sha_i8(inp),
        all_38_tensors_sha256: d_got.clone(),
        head_sha256: sha_heads(&out_got),
        matched_local_scalar_tensors: d_got == d_ref && out_got == out_ref,
        matched_local_scalar_detections: dec_got == dec_ref,
        detections: dec_got
            .detections()
            .iter()
            .copied()
            .map(DetJson::from)
            .collect(),
        af_target: dec_got.af_target.map(AfJson::from),
    }
}

fn file_label(p: &Path) -> String {
    p.file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| p.display().to_string())
}

fn compute_luts_sha256() -> String {
    let mut h = Sha256::new();
    for v in SIGMOID_LUT_Q16 {
        h.update(v.to_le_bytes());
    }
    for v in EXP_LUT_Q10 {
        h.update(v.to_le_bytes());
    }
    hex::encode(h.finalize())
}

fn load_weights(
    weights_path: Option<&Path>,
    synthetic_seed: Option<u64>,
    require_explicit: bool,
) -> Result<(Box<OwnedPersonHeadWeights>, String, String), String> {
    let mut store = Box::new(OwnedPersonHeadWeights::new());
    if let Some(path) = weights_path {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("failed to read weights {}: {e}", path.display()))?;
        store
            .load_from_q7_bytes(&bytes)
            .map_err(|e| format!("invalid .q7 weights {}: {e}", path.display()))?;
        let sha = hex::encode(Sha256::digest(&bytes));
        Ok((store, format!("q7:{}", file_label(path)), sha))
    } else if let Some(seed) =
        synthetic_seed.or((!require_explicit).then_some(DEFAULT_SYNTHETIC_SEED))
    {
        store.fill_synthetic_seeded(seed);
        let mut blob = Box::new([0_u8; Q7_FILE_BYTES]);
        store.write_q7_bytes(&mut blob);
        let sha = hex::encode(Sha256::digest(blob.as_slice()));
        Ok((store, format!("synthetic:0x{seed:016x}"), sha))
    } else {
        Err("`infer` requires --weights <path.q7> (or explicit --synthetic-seed <u64>)".to_owned())
    }
}

fn run() -> Result<(), String> {
    let cli = Cli::parse();
    let require_explicit = matches!(cli.cmd, Cmd::Infer { .. });
    let (store, weights_source, weights_sha256) =
        load_weights(cli.weights.as_deref(), cli.synthetic_seed, require_explicit)?;
    let raw_weights = store.as_weights();
    let vw = raw_weights
        .validate()
        .map_err(|e| format!("weight validation failed: {e}"))?;
    let mut arena = Box::new(PersonHeadArena::new());

    match cli.cmd {
        Cmd::Parity {
            person_thr,
            head_thr,
            nms_thr,
            json_out,
            images,
        } => {
            let cfg = make_cfg(person_thr, head_thr, nms_thr, MAX_DETECTIONS_PER_CLASS);
            let lb_id = Letterbox::compute(INPUT_W, INPUT_H).map_err(|e| e.to_string())?;
            let mut cases = Vec::with_capacity(4 + images.len());
            for (label, inp) in [
                ("all_zero", Box::new([0_i8; INPUT_BYTES])),
                ("all_neg128", Box::new([-128_i8; INPUT_BYTES])),
                ("all_pos127", Box::new([127_i8; INPUT_BYTES])),
                ("ramp", make_ramp()),
            ] {
                cases.push(run_parity_case(
                    vw,
                    label.to_owned(),
                    "synthetic",
                    &inp,
                    lb_id,
                    cfg,
                    &mut arena,
                ));
            }
            let mut inp = Box::new([0_i8; INPUT_BYTES]);
            for path in &images {
                let lb = load_png_ycbcr(path, &mut inp)?;
                cases.push(run_parity_case(
                    vw,
                    file_label(path),
                    "real_image",
                    &inp,
                    lb,
                    cfg,
                    &mut arena,
                ));
            }
            let payload = ParityPayload {
                weights_source,
                weights_sha256,
                luts_sha256: compute_luts_sha256(),
                person_score_thr_q16: cfg.person_score_thr_q16,
                head_score_thr_q16: cfg.head_score_thr_q16,
                nms_iou_thr_q16: cfg.nms_iou_thr_q16,
                cases,
            };
            let pbytes = serde_json::to_vec(&payload).map_err(|e| e.to_string())?;
            let payload_sha256 = hex::encode(Sha256::digest(&pbytes));
            let report = ParityReport {
                arch: std::env::consts::ARCH,
                backend: active_backend(),
                payload_sha256,
                payload,
            };
            write_json(&report, json_out.as_deref())
        }
        Cmd::Infer {
            person_thr,
            head_thr,
            nms_thr,
            max_per_class,
            json_out,
            images,
        } => {
            let cfg = make_cfg(person_thr, head_thr, nms_thr, max_per_class);
            let mut inp = Box::new([0_i8; INPUT_BYTES]);
            let mut out = Box::new(HeadOutputs::new());
            let mut items = Vec::with_capacity(images.len());
            for path in &images {
                let lb = load_png_ycbcr(path, &mut inp)?;
                forward(vw, &inp, &mut arena, &mut out);
                let dec = decode(&out, lb, cfg);
                items.push(InferItem {
                    name: file_label(path),
                    src_w: lb.src_w,
                    src_h: lb.src_h,
                    head_sha256: sha_heads(&out),
                    detections: dec
                        .detections()
                        .iter()
                        .copied()
                        .map(DetJson::from)
                        .collect(),
                    af_target: dec.af_target.map(AfJson::from),
                });
            }
            let report = InferReport {
                arch: std::env::consts::ARCH,
                backend: active_backend(),
                weights_source,
                weights_sha256,
                person_score_thr_q16: cfg.person_score_thr_q16,
                head_score_thr_q16: cfg.head_score_thr_q16,
                nms_iou_thr_q16: cfg.nms_iou_thr_q16,
                items,
            };
            write_json(&report, json_out.as_deref())
        }
        Cmd::Profile { iters, json_out } => {
            let mut stem_macs = 0_u64;
            let mut dw3_macs = 0_u64;
            let mut pw1_macs = 0_u64;
            let mut total_out_elems = 0_u64;
            let mut layers = Vec::with_capacity(LAYER_PROFILES.len());
            for lp in LAYER_PROFILES {
                let m = lp.macs();
                let oe = lp.out_elems();
                let kind_s = match lp.kind {
                    LayerKind::Stem3x3 => {
                        stem_macs += m;
                        "stem3x3"
                    }
                    LayerKind::Dw3x3 => {
                        dw3_macs += m;
                        "dw3x3"
                    }
                    LayerKind::Pw1x1 => {
                        pw1_macs += m;
                        "pw1x1"
                    }
                };
                total_out_elems += oe;
                layers.push(LayerStat {
                    name: lp.name,
                    kind: kind_s,
                    out_h: lp.out_h,
                    out_w: lp.out_w,
                    c_in: lp.c_in,
                    c_out: lp.c_out,
                    macs: m,
                    out_elems: oe,
                });
            }
            let stem_padded_macs = 48_u64 * 64 * 32 * 16;
            let cyc_q7 = 1.12
                * ((stem_macs as f64) / 1.45
                    + (pw1_macs as f64) / 1.45
                    + (dw3_macs as f64) / 0.65
                    + 3.5 * (total_out_elems as f64));
            let cyc_q7_pad = 1.12
                * ((stem_padded_macs as f64) / 1.45
                    + (pw1_macs as f64) / 1.45
                    + (dw3_macs as f64) / 0.65
                    + 3.5 * (total_out_elems as f64));
            let cyc_q8 = 1.15
                * ((stem_macs as f64) / 1.15
                    + (pw1_macs as f64) / 1.15
                    + (dw3_macs as f64) / 0.55
                    + 4.0 * (total_out_elems as f64));

            let inp = make_ramp();
            let mut out = Box::new(HeadOutputs::new());
            let lb = Letterbox::compute(INPUT_W, INPUT_H).map_err(|e| e.to_string())?;
            let cfg = DecodeConfig::DEFAULT;
            // Warmup.
            forward(vw, &inp, &mut arena, &mut out);
            let _ = core::hint::black_box(decode(&out, lb, cfg));
            let n = iters.max(1);
            let t0 = Instant::now();
            for _ in 0..n {
                forward(vw, core::hint::black_box(&inp), &mut arena, &mut out);
                let _ = core::hint::black_box(decode(&out, lb, cfg));
            }
            let ms_per = t0.elapsed().as_secs_f64() * 1000.0 / (n as f64);

            let report = ProfileReport {
                arch: std::env::consts::ARCH,
                backend: active_backend(),
                weights_source,
                weights_sha256,
                luts_sha256: compute_luts_sha256(),
                input_shape_whc: [INPUT_W, INPUT_H, 3],
                total_macs: total_macs(),
                stem_macs,
                stem_padded_macs,
                dw3_macs,
                pw1_macs,
                total_out_elems,
                weight_q7_bytes: WEIGHT_Q7_BYTES,
                bias_i32_bytes: BIAS_I32_BYTES,
                mult_i32_bytes: MULT_I32_BYTES,
                shift_i8_bytes: SHIFT_I8_BYTES,
                lut_bytes: LUT_BYTES,
                q7_file_bytes: Q7_FILE_BYTES,
                total_param_bytes: TOTAL_PARAM_BYTES,
                total_param_and_lut_bytes: TOTAL_PARAM_AND_LUT_BYTES,
                max_weight_budget_bytes: MAX_WEIGHT_BUDGET_BYTES,
                arena_bytes: ARENA_BYTES,
                head_output_bytes: HEAD_OUTPUT_BYTES,
                input_bytes: INPUT_BYTES,
                peak_ram_with_heads_bytes: PEAK_RAM_WITH_HEADS_BYTES,
                peak_ram_with_input_and_heads_bytes: PEAK_RAM_WITH_INPUT_AND_HEADS_BYTES,
                max_arena_budget_bytes: MAX_ARENA_BUDGET_BYTES,
                analytical_model_note:
                    "ANALYTICAL Cortex-A7 single-core estimate (NOT on-device): q7x8 uses 1.45 MAC/cyc PW/stem, 0.65 MAC/cyc DW3, +3.5 cyc/out_elem, x1.12 FPN/NMS/cache margin; conservative q8 uses 1.15/0.55, +4.0, x1.15.",
                analytical_q7x8_cycles: cyc_q7.round() as u64,
                analytical_q7x8_ms_600mhz: (cyc_q7 / 600_000.0 * 1000.0).round() / 1000.0,
                analytical_q7x8_ms_800mhz: (cyc_q7 / 800_000.0 * 1000.0).round() / 1000.0,
                analytical_q7x8_padded_stem_cycles: cyc_q7_pad.round() as u64,
                analytical_q7x8_padded_stem_ms_600mhz: (cyc_q7_pad / 600_000.0 * 1000.0).round()
                    / 1000.0,
                analytical_q7x8_padded_stem_ms_800mhz: (cyc_q7_pad / 800_000.0 * 1000.0).round()
                    / 1000.0,
                analytical_conservative_q8_cycles: cyc_q8.round() as u64,
                analytical_conservative_q8_ms_600mhz: (cyc_q8 / 600_000.0 * 1000.0).round()
                    / 1000.0,
                analytical_conservative_q8_ms_800mhz: (cyc_q8 / 800_000.0 * 1000.0).round()
                    / 1000.0,
                bench_iters: n,
                host_or_qemu_wall_ms_per_frame_not_on_device: (ms_per * 1000.0).round() / 1000.0,
                layers,
            };
            write_json(&report, json_out.as_deref())
        }
        Cmd::Trace { iters } => {
            let inp = make_ramp();
            let mut out = Box::new(HeadOutputs::new());
            let lb = Letterbox::compute(INPUT_W, INPUT_H).map_err(|e| e.to_string())?;
            let cfg = DecodeConfig::DEFAULT;
            let mut acc = 0_usize;
            for _ in 0..iters {
                forward(vw, core::hint::black_box(&inp), &mut arena, &mut out);
                let dec = decode(&out, lb, cfg);
                acc = acc
                    .wrapping_add(dec.len())
                    .wrapping_add(out.p2[0] as u8 as usize);
            }
            core::hint::black_box(acc);
            Ok(())
        }
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
