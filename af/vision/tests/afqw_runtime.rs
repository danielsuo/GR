//! Offline + `af_common.py` golden parity, fail-closed validation, fuzz-no-panic,
//! phase-isolation, and Cortex-A7 cost/VD-slip tests for `gr_af_vision::afqw`.
//!
//! Zero binary `.afqw` weights are committed; all blobs are built in memory or
//! generated ephemerally in a temporary directory via `af/scripts/af_common.py`.

#![forbid(unsafe_code)]

use std::fmt::Write as _;

use gr_af_core::profiles::RICOH_GR4;
use gr_af_core::ComputeIsa;
use gr_af_vision::afqw::{
    bill_inference_step, bits_for_layer, compute_afqw_crc32, estimate_afqw_cost,
    expected_mlp_feature_dim, AfdsKind, AfqwArch, AfqwArchKind, AfqwError, AfqwFamily,
    AfqwHeadRole, AfqwInputShape, AfqwLossKind, AfqwModel, AfqwMoeInit, AfqwQuantMode,
    AfqwSpatialInput, PhysicsResInput, SigmaCalMode, SigmaCalibration, AFQW_ALIGN,
    AFQW_FLAG_HAS_MOE_ROUTER, AFQW_HEADER_BYTES, AFQW_MAGIC, AFQW_VERSION,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_q(&mut self, qmax: i32) -> i32 {
        let span = (2 * qmax + 1) as u64;
        (self.next_u64() % span) as i32 - qmax
    }

    fn next_f32_sym(&mut self, amp: f64) -> f32 {
        let u = ((self.next_u64() >> 40) as f64) / ((1u64 << 24) as f64);
        ((2.0 * u - 1.0) * amp) as f32
    }
}

fn pad8(buf: &mut Vec<u8>) {
    while !buf.len().is_multiple_of(AFQW_ALIGN) {
        buf.push(0);
    }
}

fn stamp_crc(blob: &mut [u8]) {
    let crc = compute_afqw_crc32(blob);
    blob[12..16].copy_from_slice(&crc.to_le_bytes());
}

fn assemble_afqw(meta: &str, payload: &[u8], flags: u16, n_tensors: u32) -> Vec<u8> {
    let meta_bytes = meta.as_bytes();
    let pay_off = (AFQW_HEADER_BYTES + meta_bytes.len()).div_ceil(AFQW_ALIGN) * AFQW_ALIGN;
    let total = pay_off + payload.len();
    let mut out = vec![0u8; total];
    out[0..4].copy_from_slice(&AFQW_MAGIC);
    out[4..6].copy_from_slice(&AFQW_VERSION.to_le_bytes());
    out[6..8].copy_from_slice(&flags.to_le_bytes());
    out[8..12].copy_from_slice(&(total as u32).to_le_bytes());
    out[16..20].copy_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
    out[20..24].copy_from_slice(&(pay_off as u32).to_le_bytes());
    out[24..28].copy_from_slice(&n_tensors.to_le_bytes());
    out[AFQW_HEADER_BYTES..AFQW_HEADER_BYTES + meta_bytes.len()].copy_from_slice(meta_bytes);
    out[pay_off..].copy_from_slice(payload);
    stamp_crc(&mut out);
    out
}

fn cal_json(mode: &str) -> &'static str {
    match mode {
        "none" => "",
        "temp" => {
            r#","calibration":{"mode":"temp","temp":1.37,"log_b_knots":[],"log_b_cal_knots":[],"n_fit":512,"loss_kind":"student_t","student_t_df":4.0,"mad_factor":1.0000000000000004,"fit_split":"val_sel"}"#
        }
        "isotonic" => {
            r#","calibration":{"mode":"isotonic","temp":1.08,"log_b_knots":[2.0,3.2,4.4,5.5],"log_b_cal_knots":[2.25,3.4,4.6,5.9],"n_fit":2048,"loss_kind":"student_t","student_t_df":4.0,"mad_factor":1.0000000000000004,"fit_split":"val_sel"}"#
        }
        "isotonic_df3" => {
            r#","calibration":{"mode":"isotonic","temp":1.12,"log_b_knots":[1.5,2.8,3.9,4.7,5.6],"log_b_cal_knots":[1.8,2.9,2.9,4.95,6.1],"n_fit":1024,"loss_kind":"student_t","student_t_df":3.0,"mad_factor":1.1026577908435844,"fit_split":"val_sel"}"#
        }
        _ => panic!("unknown cal mode {mode}"),
    }
}

fn gr4_shape(family: AfqwFamily) -> AfqwInputShape<'static> {
    let mut s = AfqwInputShape {
        feature_dim: 0,
        phase_strip_len: 116,
        phase_strip_rows: 8,
        lv_width_px: 128,
        lv_height_px: 96,
        has_phase: true,
        cfa_pattern: "bayer_2x2",
    };
    s.feature_dim = expected_mlp_feature_dim(family, &s);
    s
}

struct BuiltBlob {
    bytes: Vec<u8>,
    meta: String,
    payload: Vec<u8>,
    flags: u16,
    n_tensors: u32,
    first_w_off: usize,
    first_s_off: usize,
    first_b_off: usize,
}

fn build_phys_blob(
    arch: &AfqwArch,
    qm: AfqwQuantMode,
    cal_mode: &str,
    rng: &mut SplitMix64,
    zero_head: bool,
) -> BuiltBlob {
    let (layers, n_layers) = arch.expected_layers().expect("expected layers");
    let mut payload = Vec::new();
    let mut t_json = String::from("[");
    let (mut fw, mut fs, mut fb) = (0usize, 0usize, 0usize);
    for (idx, l) in layers[..n_layers].iter().enumerate() {
        let bits = bits_for_layer(l.name, qm);
        let qmax = if bits == 8 { 127 } else { 7 };
        let scale_f: f32 = if l.name.starts_with("enc_film") || l.name == "enc_stem" {
            1.0 / 1024.0
        } else if l.name == "router" {
            1.0 / 128.0
        } else if bits == 8 {
            1.0 / 256.0
        } else {
            1.0 / 16.0
        };
        let mut qs = Vec::with_capacity(l.rows * l.cols);
        let mut bqs = Vec::with_capacity(l.rows);
        for _ in 0..l.rows {
            for _ in 0..l.cols {
                let q = rng.next_q(qmax);
                qs.push(if zero_head && l.name == "head" {
                    0
                } else {
                    q as i8
                });
            }
            let bq = rng.next_q(4000);
            bqs.push(if zero_head && l.name == "head" { 0 } else { bq });
        }
        let w_off = payload.len();
        if bits == 8 {
            for &q in &qs {
                payload.push(q as u8);
            }
        } else {
            let mut i = 0;
            while i < qs.len() {
                let lo = (qs[i] + 8) as u8;
                let hi = if i + 1 < qs.len() {
                    ((qs[i + 1] + 8) as u8) << 4
                } else {
                    0
                };
                payload.push(lo | hi);
                i += 2;
            }
        }
        let w_bytes = payload.len() - w_off;
        pad8(&mut payload);

        let s_off = payload.len();
        for _ in 0..l.rows {
            payload.extend_from_slice(&scale_f.to_le_bytes());
        }
        let s_bytes = payload.len() - s_off;
        pad8(&mut payload);

        let b_off = payload.len();
        for &bq in &bqs {
            payload.extend_from_slice(&bq.to_le_bytes());
        }
        let b_bytes = payload.len() - b_off;
        pad8(&mut payload);

        if idx == 0 {
            fw = w_off;
            fs = s_off;
            fb = b_off;
        } else {
            t_json.push(',');
        }
        write!(
            t_json,
            r#"{{"name":"{}","rows":{},"cols":{},"bits":{},"w_offset":{},"w_bytes":{},"s_offset":{},"s_bytes":{},"b_offset":{},"b_bytes":{}}}"#,
            l.name, l.rows, l.cols, bits, w_off, w_bytes, s_off, s_bytes, b_off, b_bytes
        )
        .expect("fmt");
    }
    t_json.push(']');

    let shape = gr4_shape(arch.family);
    let (ap, tp) = arch.param_counts().expect("params");
    let (am, tm) = arch.mac_counts().expect("macs");
    let sp_str: Vec<String> = arch.spatial_shape().iter().map(usize::to_string).collect();
    let mean_str: Vec<String> = (0..arch.in_dim)
        .map(|i| format!("{}", 0.25 * (((i % 3) as f64) - 1.0)))
        .collect();
    let std_str: Vec<String> = (0..arch.in_dim)
        .map(|i| format!("{}", 0.5 + 0.25 * ((i % 4) as f64)))
        .collect();
    let moe_init = match arch.moe_init {
        AfqwMoeInit::Cold => "cold",
        AfqwMoeInit::WarmResidual => "warm_residual",
    };
    let kind_s = arch.afds_kind.expect("kind").as_str();
    let meta = format!(
        r#"{{"schema":"afqw/v1","camera_id":"ricoh_gr4","lens_id":"gr_18_3_f2_8","model_family":"{}","quant_mode":"{}","input_shape":{{"feature_dim":{},"phase_strip_len":{},"phase_strip_rows":{},"lv_width_px":{},"lv_height_px":{},"has_phase":{},"cfa_pattern":"{}"}},"arch":{{"in_dim":{},"hidden_dim":{},"expert_dim":{},"out_dim":{},"num_experts":{},"top_k":{},"defocus_scale_um":{},"active_params":{},"total_params":{},"active_macs":{},"total_macs":{},"arch_kind":"physics_res","afds_kind":"{}","spatial_shape":[{}],"cond_dim":{},"base_c":{},"loss_kind":"student_t","student_t_df":4.0,"residual_anchor":true,"moe_init":"{}","unit_gate_top1":{}}},"tensors":{}{},"feat_norm":{{"mean":[{}],"std":[{}]}}}}"#,
        arch.family.as_str(),
        qm.as_str(),
        shape.feature_dim,
        shape.phase_strip_len,
        shape.phase_strip_rows,
        shape.lv_width_px,
        shape.lv_height_px,
        shape.has_phase,
        shape.cfa_pattern,
        arch.in_dim,
        arch.hidden_dim,
        arch.expert_dim,
        arch.out_dim,
        arch.num_experts,
        arch.top_k,
        arch.defocus_scale_um,
        ap,
        tp,
        am,
        tm,
        kind_s,
        sp_str.join(","),
        arch.cond_dim,
        arch.base_c,
        moe_init,
        arch.unit_gate_top1,
        t_json,
        cal_json(cal_mode),
        mean_str.join(","),
        std_str.join(","),
    );
    let flags = if arch.is_moe() {
        AFQW_FLAG_HAS_MOE_ROUTER
    } else {
        0
    };
    let bytes = assemble_afqw(&meta, &payload, flags, n_layers as u32);
    BuiltBlob {
        bytes,
        meta,
        payload,
        flags,
        n_tensors: n_layers as u32,
        first_w_off: fw,
        first_s_off: fs,
        first_b_off: fb,
    }
}

fn make_phys_arch(
    family: AfqwFamily,
    kind: AfdsKind,
    in_dim: usize,
    sp: &[usize],
    dims: (usize, usize, usize, usize),
    unit_gate: bool,
) -> AfqwArch {
    let (base_c, hidden_dim, expert_dim, num_experts) = dims;
    let mut spatial_shape = [0usize; 3];
    spatial_shape[..sp.len()].copy_from_slice(sp);
    AfqwArch {
        family,
        in_dim,
        hidden_dim,
        expert_dim,
        out_dim: 2,
        num_experts,
        top_k: 1,
        defocus_scale_um: 210.0,
        arch_kind: AfqwArchKind::PhysicsRes,
        afds_kind: Some(kind),
        spatial_ndim: sp.len(),
        spatial_shape,
        cond_dim: 6,
        base_c,
        loss_kind: AfqwLossKind::StudentT,
        student_t_df: 4.0,
        residual_anchor: true,
        moe_init: if unit_gate {
            AfqwMoeInit::WarmResidual
        } else {
            AfqwMoeInit::Cold
        },
        unit_gate_top1: unit_gate,
    }
}

#[test]
fn physics_res_matches_jax_golden_vectors_all_four_heads() {
    struct Case {
        tag: &'static str,
        arch: AfqwArch,
        qm: AfqwQuantMode,
        cal: &'static str,
        seed: u64,
        exp_raw: (f64, f64),
        exp_mu: f64,
        exp_b_cal: f64,
        exp_scale: f64,
        exp_expert: u8,
    }
    let cases = [
        Case {
            tag: "sp_k1",
            arch: make_phys_arch(
                AfqwFamily::SplitPupil,
                AfdsKind::SplitPupil,
                8,
                &[12, 4],
                (2, 6, 4, 1),
                false,
            ),
            qm: AfqwQuantMode::Int8,
            cal: "isotonic",
            seed: 101,
            exp_raw: (-0.2003908008, -2.9608173370),
            exp_mu: -42.0820681751,
            exp_b_cal: 13.7383991380,
            exp_scale: 13.7383991380,
            exp_expert: 0,
        },
        Case {
            tag: "d2_k1",
            arch: make_phys_arch(
                AfqwFamily::Defocus,
                AfdsKind::Defocus2,
                10,
                &[8, 10, 2],
                (2, 6, 5, 1),
                false,
            ),
            qm: AfqwQuantMode::Int8,
            cal: "temp",
            seed: 202,
            exp_raw: (-0.6935454011, -0.7346894741),
            exp_mu: -145.6445342302,
            exp_b_cal: 137.9965654014,
            exp_scale: 137.9965654014,
            exp_expert: 0,
        },
        Case {
            tag: "d3_k4_moe",
            arch: make_phys_arch(
                AfqwFamily::Moe,
                AfdsKind::Defocus3,
                10,
                &[8, 8, 3],
                (2, 6, 4, 4),
                true,
            ),
            qm: AfqwQuantMode::Mixed,
            cal: "isotonic",
            seed: 303,
            exp_raw: (-0.8280768991, -0.7721309662),
            exp_mu: -173.8961488008,
            exp_b_cal: 122.3383400459,
            exp_scale: 122.3383400459,
            exp_expert: 2,
        },
        Case {
            tag: "sc_k1",
            arch: make_phys_arch(
                AfqwFamily::Scene,
                AfdsKind::SceneNet,
                12,
                &[16, 16, 4],
                (2, 6, 4, 1),
                false,
            ),
            qm: AfqwQuantMode::Int8,
            cal: "isotonic",
            seed: 404,
            exp_raw: (-0.9773941636, -0.6364985704),
            exp_mu: -205.2527743578,
            exp_b_cal: 143.6074185784,
            exp_scale: 143.6074185784,
            exp_expert: 0,
        },
        Case {
            tag: "sc_k8_moe",
            arch: make_phys_arch(
                AfqwFamily::Moe,
                AfdsKind::SceneNet,
                12,
                &[16, 20, 4],
                (2, 6, 4, 8),
                true,
            ),
            qm: AfqwQuantMode::Int8,
            cal: "isotonic_df3",
            seed: 505,
            exp_raw: (-1.2470542192, -0.9057930112),
            exp_mu: -261.8813860416,
            exp_b_cal: 72.7565150718,
            exp_scale: 65.9828603905,
            exp_expert: 6,
        },
    ];
    let cond = [0.35_f32, 0.65, -0.25, 0.5, 0.125, -0.375];
    for c in &cases {
        let mut rng = SplitMix64(c.seed);
        let built = build_phys_blob(&c.arch, c.qm, c.cal, &mut rng, false);
        let model = AfqwModel::parse(&built.bytes).expect(c.tag);
        let x: Vec<f32> = (0..c.arch.in_dim).map(|_| rng.next_f32_sym(2.0)).collect();
        let n_img: usize = c.arch.spatial_shape().iter().product();
        let img_f32: Vec<f32>;
        let img_u8: Vec<u8>;
        let img = if c.arch.afds_kind == Some(AfdsKind::SplitPupil) {
            img_f32 = (0..n_img).map(|_| rng.next_f32_sym(1.0)).collect();
            AfqwSpatialInput::F32(&img_f32)
        } else {
            img_u8 = (0..n_img).map(|_| (rng.next_u64() & 0xFF) as u8).collect();
            AfqwSpatialInput::U8(&img_u8)
        };
        let need = model.physics_res_arena_f32_len().expect("arena len");
        let mut arena = vec![f32::NAN; need];
        let inp = PhysicsResInput {
            x: &x,
            apply_feat_norm: true,
            img,
            cond: &cond,
            anchor_mu_um: -120.0,
            anchor_sig_um: 85.0,
        };
        let out = model.forward_physics_res(&inp, &mut arena).expect(c.tag);
        assert_eq!(out.active_experts(), &[c.exp_expert], "{}", c.tag);
        assert!(
            (f64::from(out.raw[0]) - c.exp_raw.0).abs() <= 1e-4,
            "{}: raw[0] {} vs {}",
            c.tag,
            out.raw[0],
            c.exp_raw.0
        );
        assert!(
            (f64::from(out.raw[1]) - c.exp_raw.1).abs() <= 1e-4,
            "{}: raw[1] {} vs {}",
            c.tag,
            out.raw[1],
            c.exp_raw.1
        );
        assert!((out.mu_defocus_um - c.exp_mu).abs() <= 1e-3, "{}", c.tag);
        assert!((out.b_cal_um - c.exp_b_cal).abs() <= 1e-3, "{}", c.tag);
        assert!((out.scale_um - c.exp_scale).abs() <= 1e-3, "{}", c.tag);

        // Arena too small and NaN input must fail closed.
        assert!(matches!(
            model.forward_physics_res(&inp, &mut arena[..need - 1]),
            Err(AfqwError::ArenaTooSmall { .. })
        ));
        let mut bad_x = x.clone();
        bad_x[0] = f32::NAN;
        let bad_inp = PhysicsResInput { x: &bad_x, ..inp };
        assert_eq!(
            model.forward_physics_res(&bad_inp, &mut arena),
            Err(AfqwError::NonFiniteValue)
        );
    }
}

#[test]
fn zero_head_preserves_physics_anchor_identity() {
    let arch = make_phys_arch(
        AfqwFamily::Scene,
        AfdsKind::SceneNet,
        12,
        &[16, 16, 4],
        (2, 6, 4, 1),
        false,
    );
    let mut rng = SplitMix64(777);
    let built = build_phys_blob(&arch, AfqwQuantMode::Int8, "none", &mut rng, true);
    let model = AfqwModel::parse(&built.bytes).expect("parse");
    let x = vec![1.5_f32; 12];
    let img = vec![128u8; 16 * 16 * 4];
    let cond = [0.5_f32, 0.5, 0.0, 0.0, 0.0, 0.0];
    let mut arena = vec![0.0_f32; model.physics_res_arena_f32_len().expect("arena")];
    let out = model
        .forward_physics_res(
            &PhysicsResInput {
                x: &x,
                apply_feat_norm: true,
                img: AfqwSpatialInput::U8(&img),
                cond: &cond,
                anchor_mu_um: 142.5,
                anchor_sig_um: 63.0,
            },
            &mut arena,
        )
        .expect("forward");
    assert!((out.mu_defocus_um - 142.5).abs() < 1e-4);
    assert!((out.b_raw_um - 63.0).abs() < 1e-4);
    assert!((out.b_cal_um - 63.0).abs() < 1e-4);
}

#[test]
fn fail_closed_validation_and_phase_isolation() {
    let sc_arch = make_phys_arch(
        AfqwFamily::Scene,
        AfdsKind::SceneNet,
        12,
        &[16, 16, 4],
        (2, 6, 4, 1),
        false,
    );
    let built = build_phys_blob(
        &sc_arch,
        AfqwQuantMode::Int8,
        "isotonic",
        &mut SplitMix64(9),
        false,
    );
    let pay_off = u32::from_le_bytes(built.bytes[20..24].try_into().expect("u32")) as usize;

    // Header errors.
    let mut b = built.bytes.clone();
    b[0] = b'X';
    assert_eq!(AfqwModel::parse(&b), Err(AfqwError::BadMagic));

    let mut b = built.bytes.clone();
    b[4..6].copy_from_slice(&2u16.to_le_bytes());
    assert_eq!(AfqwModel::parse(&b), Err(AfqwError::UnsupportedVersion(2)));

    let mut b = built.bytes.clone();
    b[6..8].copy_from_slice(&0x0002u16.to_le_bytes());
    assert_eq!(AfqwModel::parse(&b), Err(AfqwError::InvalidFlags));

    let mut b = built.bytes.clone();
    b[28..32].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(AfqwModel::parse(&b), Err(AfqwError::InvalidFlags));

    let mut b = built.bytes.clone();
    b[8..12].copy_from_slice(&((built.bytes.len() + 8) as u32).to_le_bytes());
    assert_eq!(AfqwModel::parse(&b), Err(AfqwError::TotalBytesMismatch));

    let mut b = built.bytes.clone();
    b[pay_off] ^= 1;
    assert!(matches!(
        AfqwModel::parse(&b),
        Err(AfqwError::CrcMismatch { .. })
    ));

    let mut b = built.bytes.clone();
    b[6..8].copy_from_slice(&AFQW_FLAG_HAS_MOE_ROUTER.to_le_bytes());
    stamp_crc(&mut b);
    assert_eq!(AfqwModel::parse(&b), Err(AfqwError::MoeFlagMismatch));

    // Forbidden -128 weight, i32::MIN bias, invalid scales (0, -1, NaN, Inf).
    let mut b = built.bytes.clone();
    b[pay_off + built.first_w_off] = 0x80;
    stamp_crc(&mut b);
    assert_eq!(AfqwModel::parse(&b), Err(AfqwError::ForbiddenQuantValue));

    let mut b = built.bytes.clone();
    b[pay_off + built.first_b_off..pay_off + built.first_b_off + 4]
        .copy_from_slice(&i32::MIN.to_le_bytes());
    stamp_crc(&mut b);
    assert_eq!(AfqwModel::parse(&b), Err(AfqwError::ForbiddenQuantValue));

    for bad_s in [0.0_f32, -0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut b = built.bytes.clone();
        b[pay_off + built.first_s_off..pay_off + built.first_s_off + 4]
            .copy_from_slice(&bad_s.to_le_bytes());
        stamp_crc(&mut b);
        assert_eq!(AfqwModel::parse(&b), Err(AfqwError::InvalidScale));
    }

    // Forbidden INT4 nibble 0 (-8) and non-zero odd-count high nibble.
    let odd_arch = make_phys_arch(
        AfqwFamily::Moe,
        AfdsKind::Defocus2,
        10,
        &[8, 8, 2],
        (2, 5, 3, 2),
        false,
    );
    let odd_built = build_phys_blob(
        &odd_arch,
        AfqwQuantMode::Mixed,
        "none",
        &mut SplitMix64(11),
        false,
    );
    let odd_model = AfqwModel::parse(&odd_built.bytes).expect("odd mixed valid");
    let e0 = odd_model.tensor("expert_0_fc1").expect("e0");
    assert_eq!((e0.rows, e0.cols, e0.bits), (3, 5, 4));
    // Locate expert_0_fc1 w_offset in JSON (15 weights -> 8 bytes, last high nibble is pad).
    let marker = r#""name":"expert_0_fc1","rows":3,"cols":5,"bits":4,"w_offset":"#;
    let pos = odd_built.meta.find(marker).expect("marker") + marker.len();
    let end = odd_built.meta[pos..].find(',').expect("comma") + pos;
    let e0_off: usize = odd_built.meta[pos..end].parse().expect("off");
    let odd_pay = u32::from_le_bytes(odd_built.bytes[20..24].try_into().expect("u32")) as usize;
    let mut b = odd_built.bytes.clone();
    b[odd_pay + e0_off] &= 0xF0;
    stamp_crc(&mut b);
    assert_eq!(AfqwModel::parse(&b), Err(AfqwError::ForbiddenQuantValue));
    let mut b = odd_built.bytes.clone();
    b[odd_pay + e0_off + 7] |= 0x10;
    stamp_crc(&mut b);
    assert_eq!(AfqwModel::parse(&b), Err(AfqwError::NonZeroPadding));

    // Metadata mutations: schema, expert bounds, holdout leakage, phase leakage, JSON, feat_norm, cal.
    let re = |m: String| assemble_afqw(&m, &built.payload, built.flags, built.n_tensors);
    assert_eq!(
        AfqwModel::parse(&re(built.meta.replace("afqw/v1", "afqw/v2"))),
        Err(AfqwError::UnsupportedSchema)
    );
    assert_eq!(
        AfqwModel::parse(&re(built
            .meta
            .replace(r#""num_experts":1"#, r#""num_experts":9"#))),
        Err(AfqwError::ExpertOutOfRange)
    );
    assert_eq!(
        AfqwModel::parse(&re(built
            .meta
            .replace(r#""num_experts":1"#, r#""num_experts":0"#))),
        Err(AfqwError::ExpertOutOfRange)
    );
    assert_eq!(
        AfqwModel::parse(&re(built.meta.replace(r#""top_k":1"#, r#""top_k":2"#))),
        Err(AfqwError::ExpertOutOfRange)
    );
    for leaked in [
        "holdout",
        "CORPUS_HOLDOUT",
        "test",
        "val_eval",
        "my_holdout_v2",
    ] {
        let m = built.meta.replace(
            r#""fit_split":"val_sel""#,
            &format!(r#""fit_split":"{leaked}""#),
        );
        assert!(
            matches!(AfqwModel::parse(&re(m)), Err(AfqwError::OracleLeakage(_))),
            "expected OracleLeakage for {leaked}"
        );
    }
    assert!(matches!(
        AfqwModel::parse(&re(built
            .meta
            .replace("[2.0,3.2,4.4,5.5]", "[2.0,2.0,4.4,5.5]"))),
        Err(AfqwError::InvalidCalibration(_))
    ));
    assert!(matches!(
        AfqwModel::parse(&re(built
            .meta
            .replace("[2.25,3.4,4.6,5.9]", "[2.25,3.4,3.0,5.9]"))),
        Err(AfqwError::InvalidCalibration(_))
    ));
    assert!(matches!(
        AfqwModel::parse(&re(built.meta.replace(r#""temp":1.08"#, r#""temp":0.0"#))),
        Err(AfqwError::InvalidCalibration(_))
    ));
    assert!(matches!(
        AfqwModel::parse(&re(built.meta.replace(r#""temp":1.08"#, r#""temp":NaN"#))),
        Err(AfqwError::InvalidJson(_))
    ));
    assert!(matches!(
        AfqwModel::parse(&re(built.meta.replace(
            r#""schema":"afqw/v1""#,
            r#""schema":"afqw/v1","schema":"afqw/v1""#
        ))),
        Err(AfqwError::InvalidJson(_))
    ));
    assert!(matches!(
        AfqwModel::parse(&re(built.meta.replace(r#""std":[0.5,"#, r#""std":[0.0,"#))),
        Err(AfqwError::InvalidFeatNorm(_))
    ));
    // Phase-leaking headers on non-phase SceneNet.
    assert!(matches!(
        AfqwModel::parse(&re(built
            .meta
            .replace(r#""has_phase":true"#, r#""has_phase":false"#))),
        Err(AfqwError::PhaseLeakage(_))
    ));
    assert!(matches!(
        AfqwModel::parse(&re(built.meta.replace(
            r#""has_phase":true"#,
            r#""has_phase":true,"uses_phase":true"#
        ))),
        Err(AfqwError::PhaseLeakage(_))
    ));
    assert!(matches!(
        AfqwModel::parse(&re(built
            .meta
            .replace(r#""has_phase":true"#, r#""has_phase":true,"phase_dim":4"#))),
        Err(AfqwError::PhaseLeakage(_))
    ));
    assert!(matches!(
        AfqwModel::parse(&re(built
            .meta
            .replace(r#""feature_dim":40"#, r#""feature_dim":70"#))),
        Err(AfqwError::PhaseLeakage(_))
    ));
    assert!(matches!(
        AfqwModel::parse(&re(built
            .meta
            .replace(r#""afds_kind":"scenenet""#, r#""afds_kind":"split_pupil""#))),
        Err(AfqwError::PhaseLeakage(_))
    ));
    assert!(matches!(
        AfqwModel::parse(&re(built.meta.replace(r#""in_dim":12"#, r#""in_dim":363"#))),
        Err(AfqwError::PhaseLeakage(_))
    ));
    // Overlapping tensor slice & unaligned offset.
    assert_eq!(
        AfqwModel::parse(&re(built.meta.replacen(
            &format!(r#""s_offset":{}"#, built.first_s_off),
            r#""s_offset":0"#,
            1
        ))),
        Err(AfqwError::InvalidTensorSlice)
    );
    assert_eq!(
        AfqwModel::parse(&re(built.meta.replacen(
            r#""w_offset":0"#,
            r#""w_offset":4"#,
            1
        ))),
        Err(AfqwError::InvalidTensorSlice)
    );

    // Role / camera PDAF guards.
    let sc_model = AfqwModel::parse(&built.bytes).expect("sc");
    assert!(!sc_model.uses_phase());
    assert!(sc_model.validate_for_camera(false).is_ok());
    assert!(sc_model
        .validate_for_head(AfqwHeadRole::Scene, false)
        .is_ok());
    assert!(sc_model
        .validate_for_head(AfqwHeadRole::Defocus, false)
        .is_err());

    let sp_arch = make_phys_arch(
        AfqwFamily::SplitPupil,
        AfdsKind::SplitPupil,
        8,
        &[12, 4],
        (2, 6, 4, 1),
        false,
    );
    let sp_built = build_phys_blob(
        &sp_arch,
        AfqwQuantMode::Int8,
        "none",
        &mut SplitMix64(13),
        false,
    );
    let sp_model = AfqwModel::parse(&sp_built.bytes).expect("sp");
    assert!(sp_model.uses_phase());
    assert!(matches!(
        sp_model.validate_for_camera(false),
        Err(AfqwError::PhaseLeakage(_))
    ));
    assert!(matches!(
        sp_model.validate_for_head(AfqwHeadRole::SplitPupil, false),
        Err(AfqwError::PhaseLeakage(_))
    ));
    assert!(matches!(
        sp_model.validate_for_head(AfqwHeadRole::Scene, true),
        Err(AfqwError::PhaseLeakage(_))
    ));
    assert!(matches!(
        sp_model.validate_for_head(AfqwHeadRole::Defocus, true),
        Err(AfqwError::PhaseLeakage(_))
    ));
    assert!(sp_model
        .validate_for_head(AfqwHeadRole::SplitPupil, true)
        .is_ok());
}

#[test]
fn zero_panics_on_all_truncations_and_5000_mutated_buffers() {
    let arch = make_phys_arch(
        AfqwFamily::Defocus,
        AfdsKind::Defocus2,
        10,
        &[8, 8, 2],
        (2, 6, 4, 1),
        false,
    );
    let built = build_phys_blob(
        &arch,
        AfqwQuantMode::Int8,
        "isotonic",
        &mut SplitMix64(42),
        false,
    );
    for len in 0..built.bytes.len() {
        assert!(AfqwModel::parse(&built.bytes[..len]).is_err(), "len={len}");
    }
    let mut rng = SplitMix64(0xDEAD_BEEF_CAFE_2026);
    let mut ok_count = 0usize;
    for i in 0..5_000 {
        let buf = if i < 2_000 {
            let len = (rng.next_u64() % 512) as usize;
            let mut v: Vec<u8> = (0..len).map(|_| (rng.next_u64() & 0xFF) as u8).collect();
            if i % 2 == 0 && v.len() >= 32 {
                v[0..4].copy_from_slice(&AFQW_MAGIC);
                v[4..6].copy_from_slice(&AFQW_VERSION.to_le_bytes());
                let t = v.len() as u32;
                v[8..12].copy_from_slice(&t.to_le_bytes());
                stamp_crc(&mut v);
            }
            v
        } else {
            let mut v = built.bytes.clone();
            let flips = 1 + (rng.next_u64() % 4) as usize;
            for _ in 0..flips {
                let idx = (rng.next_u64() as usize) % v.len();
                v[idx] = (rng.next_u64() & 0xFF) as u8;
            }
            if i % 3 != 0 {
                stamp_crc(&mut v);
            }
            v
        };
        if let Ok(m) = AfqwModel::parse(&buf) {
            ok_count += 1;
            let _ = m.arch().param_counts();
            let _ = m.calibration().apply_scalar(50.0);
        }
    }
    assert!(ok_count < 3_000);
}

#[test]
fn dot_row_i8_cost_model_and_vd_slip_boundaries() {
    let arch = make_phys_arch(
        AfqwFamily::Scene,
        AfdsKind::SceneNet,
        12,
        &[16, 16, 4],
        (2, 6, 4, 1),
        false,
    );
    let built = build_phys_blob(
        &arch,
        AfqwQuantMode::Int8,
        "none",
        &mut SplitMix64(99),
        false,
    );
    let model = AfqwModel::parse(&built.bytes).expect("parse");
    let head = model.tensor("head").expect("head");
    let xq = [12_i8, -7, 100, -127, 0, 43];
    for r in 0..head.rows {
        let got = head.dot_row_i8(r, &xq).expect("dot");
        let exp: i32 = (0..head.cols)
            .map(|c| i32::from(head.quant_weight(r, c).expect("q")) * i32::from(xq[c]))
            .sum();
        assert_eq!(got, exp);
    }

    let mut comp = RICOH_GR4.body.compute;
    let base = estimate_afqw_cost(&arch, AfqwQuantMode::Int8, &comp).expect("cost");
    assert_eq!(
        base.encoder_mac.active_macs + base.trunk_mac.active_macs,
        base.active_macs
    );
    assert!(base.a7_800mhz_latency_ms >= base.flat_ref_800mhz_latency_ms);
    for isa in [
        ComputeIsa::Scalar32,
        ComputeIsa::Armv7Neon,
        ComputeIsa::Arm64Neon,
        ComputeIsa::Arm64DotProd,
        ComputeIsa::RiscvVector,
        ComputeIsa::X86Simd,
    ] {
        comp.isa = isa;
        let c = estimate_afqw_cost(&arch, AfqwQuantMode::Int8, &comp).expect("cost");
        assert!(c.latency_ms > 0.0 && c.energy_mwh > 0.0);
        if isa == ComputeIsa::Scalar32 {
            assert!(c.target_cycles > base.target_cycles);
        }
    }

    // Exact .ceil() VD-slip boundaries.
    let vd = 16.666_666_666_666_668;
    let b_under = bill_inference_step(2.0, 0.5, vd, false, 380.0);
    assert!((b_under.extra_compute_ms - 1.5).abs() < 1e-12);
    assert_eq!(b_under.vd_slip_ms, 0.0);
    assert!((b_under.energy_mwh - 380.0 * 2.0 / 3_600_000.0).abs() < 1e-18);

    let b_eq = bill_inference_step(vd, 0.0, vd, false, 380.0);
    assert_eq!(b_eq.vd_slip_ms, 0.0);

    let b_over = bill_inference_step(17.0, 0.0, vd, false, 380.0);
    assert!((b_over.vd_slip_ms - (2.0 * vd - 17.0)).abs() < 1e-12);

    let b_fin = bill_inference_step(17.0, 0.0, vd, true, 380.0);
    assert_eq!(b_fin.vd_slip_ms, 0.0);

    // SigmaCalibration unit-slope extrapolation & fallback.
    let mut cal = SigmaCalibration {
        mode: SigmaCalMode::Isotonic,
        temp: 1.5,
        n_knots: 2,
        ..SigmaCalibration::default()
    };
    cal.log_b_knots[0] = 2.0;
    cal.log_b_knots[1] = 4.0;
    cal.log_b_cal_knots[0] = 2.5;
    cal.log_b_cal_knots[1] = 4.2;
    cal.validate().expect("valid");
    assert!((cal.apply_scalar(1.0_f64.exp()).expect("lo") - 1.5_f64.exp()).abs() < 1e-12);
    assert!((cal.apply_scalar(3.0_f64.exp()).expect("mid") - 3.35_f64.exp()).abs() < 1e-12);
    assert!((cal.apply_scalar(5.0_f64.exp()).expect("hi") - 5.2_f64.exp()).abs() < 1e-12);
}

#[cfg(not(target_arch = "arm"))]
#[test]
fn live_af_common_and_smoke_blob_parity() {
    use std::path::PathBuf;
    use std::process::Command;

    let scripts_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../scripts");
    if !scripts_dir.join("af_common.py").is_file() {
        return;
    }
    let tmp = std::env::temp_dir().join(format!("gr_afqw_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir");

    let py_code = r#"
import math, random, struct, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import af_common as ac
import test_pipeline_smoke as tps

out_dir = Path(sys.argv[2])
cal_iso = ac.SigmaCalibration(
    mode=ac.SigmaCalMode.ISOTONIC, temp=1.1,
    log_b_knots=(1.8, 3.0, 4.5, 5.8), log_b_cal_knots=(2.0, 3.3, 4.7, 6.0),
    n_fit=256, loss_kind="student_t", student_t_df=4.0,
    mad_factor=ac.student_t_mad_factor(4.0), fit_split="val_sel",
)
cases = [
    ("sp", "ricoh_gr4", ac.ModelFamily.SPLIT_PUPIL, ac.QuantMode.INT8, 1, 1, False, None),
    ("df", "ricoh_gr4", ac.ModelFamily.DEFOCUS, ac.QuantMode.INT8, 1, 1, False, cal_iso),
    ("sc", "ref_compact_cdaf", ac.ModelFamily.SCENE, ac.QuantMode.INT4, 1, 1, False, cal_iso),
    ("moe4", "ricoh_gr4", ac.ModelFamily.MOE, ac.QuantMode.MIXED, 4, 1, False, cal_iso),
    ("moe8", "ricoh_gr4", ac.ModelFamily.MOE, ac.QuantMode.INT8, 8, 1, True, None),
]
for i, (tag, cid, fam, qm, k, tk, ug, cal) in enumerate(cases):
    prof = ac.load_camera_profile(cid)
    arch = ac.size_model_arch(prof, fam, active_params=2048, experts=k, top_k=tk)
    if ug:
        arch = ac.ModelArch(**{**arch.__dict__, "unit_gate_top1": True, "moe_init": "warm_residual"})
    layers = tps._make_random_layers(arch, 500 + i)
    raw, _ = ac.encode_afqw(prof, arch, qm, layers, calibration=cal)
    bp = out_dir / f"{tag}.afqw"
    bp.write_bytes(raw)
    m = ac.load_afqw(bp)
    rng = random.Random(900 + i)
    x = [rng.uniform(-1.5, 1.5) for _ in range(arch.in_dim)]
    y, exps = ac.forward_reference(arch, m.dequantized_layers(), x)
    sc = arch.defocus_scale_um
    b_raw = math.exp(min(max(y[1], ac.LOG_SIGMA_MIN), ac.LOG_SIGMA_MAX)) * sc
    b_cal = m.calibration.apply_scalar(b_raw)
    print(tag, ",".join(repr(v) for v in x), ",".join(repr(v) for v in y), repr(b_cal), ",".join(str(e) for e in exps))
"#;
    let res = Command::new("python3")
        .arg("-B")
        .arg("-c")
        .arg(py_code)
        .arg(&scripts_dir)
        .arg(&tmp)
        .output();
    let Ok(out) = res else {
        let _ = std::fs::remove_dir_all(&tmp);
        return;
    };
    assert!(
        out.status.success(),
        "python3 failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("utf8");
    let mut checked = 0usize;
    for line in stdout.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(parts.len(), 5);
        let tag = parts[0];
        let x: Vec<f64> = parts[1].split(',').map(|s| s.parse().expect("x")).collect();
        let exp_y: Vec<f64> = parts[2].split(',').map(|s| s.parse().expect("y")).collect();
        let exp_bcal: f64 = parts[3].parse().expect("bcal");
        let exp_e: Vec<u8> = parts[4].split(',').map(|s| s.parse().expect("e")).collect();
        let bytes = std::fs::read(tmp.join(format!("{tag}.afqw"))).expect("read");
        let model = AfqwModel::parse(&bytes).expect(tag);
        let mut arena = vec![0.0_f64; model.mlp_arena_f64_len().expect("arena")];
        let got = model.forward_mlp(&x, &mut arena).expect(tag);
        assert_eq!(got.active_experts(), exp_e.as_slice(), "{tag}");
        for (a, b) in got.outputs.iter().zip(exp_y.iter()) {
            assert!((a - b).abs() <= 1e-10, "{tag}: {a} vs {b}");
        }
        assert!((got.b_cal_um - exp_bcal).abs() <= 1e-9, "{tag}");
        checked += 1;
    }
    let _ = std::fs::remove_dir_all(&tmp);
    assert_eq!(checked, 5);
}
