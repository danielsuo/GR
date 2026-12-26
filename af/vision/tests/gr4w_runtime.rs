//! Hermetic unit, fail-closed corruption, and `U5` delta-MoE tests for
//! `gr_af_vision::gr4w` (`GR4W v1` & `GR4W v2`, zero external weight files).

use gr_af_vision::afnn::container::compute_afnn_crc32;
use gr_af_vision::afnn::AFNN_MAX_RAM_BYTES;
use gr_af_vision::gr4w::{
    mul_q31_s32, requant_sym_s8, Gr4wDeltaCache, Gr4wError, Gr4wModel, Gr4wModelKind, Gr4wRqMode,
    Gr4wV1Pack, Gr4wV1Prec, Gr4wV1Slot, Gr4wWeightFmt, Gr4wWorkspace, Gr4wWorkspaceMut,
    GR4W_FLAG_HAS_DELTA, GR4W_FLAG_HAS_MOE, GR4W_HEADER_BYTES, GR4W_MAGIC,
};

fn pad8(buf: &mut Vec<u8>, byte: u8) {
    while !buf.len().is_multiple_of(8) {
        buf.push(byte);
    }
}

fn seal_crc(buf: &mut [u8]) {
    let total = u32::try_from(buf.len()).expect("test blob fits u32");
    buf[16..20].copy_from_slice(&total.to_le_bytes());
    buf[12..16].copy_from_slice(&0u32.to_le_bytes());
    let crc = compute_afnn_crc32(buf);
    buf[12..16].copy_from_slice(&crc.to_le_bytes());
}

fn push_rq(buf: &mut Vec<u8>, bias: &[i32], mult: &[i32], shift: &[i8]) {
    for &b in bias {
        buf.extend_from_slice(&b.to_le_bytes());
    }
    for &m in mult {
        buf.extend_from_slice(&m.to_le_bytes());
    }
    for &s in shift {
        buf.push(s as u8);
    }
}

fn build_v1_pack(
    prec_tag: &str,
    oc: usize,
    k: usize,
    use_bcsr: bool,
    payload: &[u8],
    zp_in: u32,
    all_zp_zero: bool,
) -> Vec<u8> {
    let mut blob = Vec::new();
    let bias = vec![0i32; oc];
    let mult = vec![i32::MAX; oc];
    let shift = vec![0i8; oc]; // exact identity on small i32
    push_rq(&mut blob, &bias, &mult, &shift);
    blob.extend_from_slice(payload);
    pad8(&mut blob, 0);

    let meta_str = format!(
        "{{\"gr4n_compat_version\":1,\"slot\":\"policy\",\"model_id\":\"syn_v1\",\
         \"rung\":\"R1_neon_s8\",\"num_experts\":1,\"signed_s8_zp_free\":true,\
         \"all_zp_zero\":{all_zp_zero},\"num_layers_per_expert\":1,\"router_bytes\":0,\
         \"layers\":[{{\"name\":\"fc0\",\"prec_tag\":\"{prec_tag}\",\"shape\":[{oc},{k}],\
         \"zp_in\":{zp_in},\"zp_w\":0,\"zp_out\":0,\"use_bcsr_1x4\":{use_bcsr},\
         \"actual_sparsity\":0.0,\"packed_bytes\":{},\"offset\":0,\"max_requant_lsb_err\":0}}]}}",
        blob.len()
    );
    let mut meta = meta_str.into_bytes();
    pad8(&mut meta, b' ');

    let payload_off = GR4W_HEADER_BYTES + meta.len();
    let mut out = vec![0u8; GR4W_HEADER_BYTES];
    out[0..4].copy_from_slice(&GR4W_MAGIC);
    out[4..6].copy_from_slice(&1u16.to_le_bytes());
    out[6..8].copy_from_slice(&0u16.to_le_bytes());
    out[8..10].copy_from_slice(&1u16.to_le_bytes());
    out[10..12].copy_from_slice(&1u16.to_le_bytes());
    out[20..24].copy_from_slice(&(payload_off as u32).to_le_bytes());
    out[24..28].copy_from_slice(&(meta.len() as u32).to_le_bytes());
    out[28..32].copy_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&meta);
    out.extend_from_slice(&blob);
    seal_crc(&mut out);
    out
}

fn make_v2_weight(
    fmt: Gr4wWeightFmt,
    rq: Gr4wRqMode,
    shape: (usize, usize),
    q_in: (i32, i8),
    rq_vecs: (&[i32], &[i32], &[i8]),
    payload: &[u8],
) -> Vec<u8> {
    let (oc, k) = shape;
    let (bias, mult, shift) = rq_vecs;
    let mut b = vec![0u8; 16];
    b[0] = fmt as u8;
    b[1] = rq as u8;
    b[4..6].copy_from_slice(&(oc as u16).to_le_bytes());
    b[6..8].copy_from_slice(&(k as u16).to_le_bytes());
    b[8..12].copy_from_slice(&q_in.0.to_le_bytes());
    b[12] = q_in.1 as u8;
    if rq != Gr4wRqMode::Identity {
        push_rq(&mut b, bias, mult, shift);
    }
    b.extend_from_slice(payload);
    pad8(&mut b, 0);
    b
}

fn make_v2_dense_w8_q16(oc: usize, k: usize, w: &[i8], bias_q16: &[i32]) -> Vec<u8> {
    let mult = vec![1i32 << 30; oc];
    let shift = vec![1i8; oc];
    let raw: Vec<u8> = w.iter().map(|&v| v as u8).collect();
    make_v2_weight(
        Gr4wWeightFmt::DenseW8,
        Gr4wRqMode::Q16PostBias,
        (oc, k),
        (1i32 << 30, -15), // Q16.16 -> s8 (approx x / 65536)
        (bias_q16, &mult, &shift),
        &raw,
    )
}

fn build_v2_policy() -> Vec<u8> {
    let mut w0 = vec![0u8; 112 * 28];
    w0[0] = 2; // h0[0] = 2 * x[0]
    let mut w1 = vec![0u8; 112 * 112];
    w1[0] = 1; // h1[0] = h0[0]
    let mut w2 = vec![0u8; 6 * 112];
    w2[0] = 3; // y[0] = 3 * h1[0]
    w2[112] = (-1i8) as u8; // y[1] = -h1[0]

    let mk = |oc: usize, k: usize, raw: &[u8], b0: i32| {
        let mut bias = vec![0i32; oc];
        bias[0] = b0;
        let mult = vec![i32::MAX; oc];
        let shift = vec![0i8; oc];
        make_v2_weight(
            Gr4wWeightFmt::DenseW8,
            Gr4wRqMode::S8PreBias,
            (oc, k),
            (0, 0),
            (&bias, &mult, &shift),
            raw,
        )
    };
    let blobs = [
        mk(112, 28, &w0, 0),
        mk(112, 112, &w1, 0),
        mk(6, 112, &w2, 1),
    ];
    let payload_off = GR4W_HEADER_BYTES + 16 + 3 * 8;
    let mut out = vec![0u8; payload_off];
    out[0..4].copy_from_slice(&GR4W_MAGIC);
    out[4..6].copy_from_slice(&2u16.to_le_bytes());
    out[8..10].copy_from_slice(&1u16.to_le_bytes()); // K=1
    out[20..24].copy_from_slice(&(payload_off as u32).to_le_bytes());
    out[32] = Gr4wModelKind::Policy as u8;
    out[33] = 1;
    out[34] = 1;
    out[35] = 28;
    out[38..40].copy_from_slice(&3u16.to_le_bytes()); // num_weights
    out[40..42].copy_from_slice(&28u16.to_le_bytes()); // meta_dim
                                                       // ep_params: in_scale=1.0, out_scale=0.1
    out[64..68].copy_from_slice(&1.0f32.to_le_bytes());
    out[68..72].copy_from_slice(&0.1f32.to_le_bytes());
    let wi_off = 80;
    for (i, bl) in blobs.iter().enumerate() {
        let off = out.len() as u32;
        let len = bl.len() as u32;
        out[wi_off + i * 8..wi_off + i * 8 + 4].copy_from_slice(&off.to_le_bytes());
        out[wi_off + i * 8 + 4..wi_off + i * 8 + 8].copy_from_slice(&len.to_le_bytes());
        out.extend_from_slice(bl);
    }
    seal_crc(&mut out);
    out
}

/// Builds a minimal `48x48x3` `K=2` MoE `SceneNet` `GR4W v2` container with
/// `HAS_MOE | HAS_DELTA` and 1x1 `Conv2d` (using `BcsrW8x4` on expert 0/1)
/// so `U5` tile-delta (`3x3 = 9` tiles of `16x16`) and MoE routing are tested.
fn build_v2_scene_moe_u5() -> Vec<u8> {
    let (h, w, c) = (48usize, 48usize, 3usize);
    let k_exp = 2usize;
    let meta_dim = 4usize;
    let router_dim = 4usize;
    // Slots: 0 = input (48,48,3), 1 = p2/p4/dm (12,12,3) via stride-4 1x1 conv
    let s0_elems = h * w * c;
    let s1_elems = 12 * 12 * 3;
    let arena_elems = s0_elems + s1_elems;
    let scratch_i8 = s0_elems;

    // Router: [2, 4], picks expert 0 if feat[0] < 0, expert 1 if feat[0] > 0.
    let router_w = [-10i8, 0, 0, 0, 10, 0, 0, 0];
    let router = make_v2_dense_w8_q16(2, 4, &router_w, &[0, 0]);

    // 1 op: Conv2d 1x1 stride 4, slot 0 -> slot 1, wi=0 (BcsrW8x4, oc=3, k=3, nb=1)
    let make_expert = |exp_bias_q16: i32| -> Vec<Vec<u8>> {
        let mut bcsr = Vec::new();
        bcsr.extend_from_slice(&1u32.to_le_bytes()); // nnz=1
        for rp in [0u32, 1, 1, 1] {
            bcsr.extend_from_slice(&rp.to_le_bytes());
        }
        bcsr.extend_from_slice(&0u16.to_le_bytes()); // col_blk=0
        bcsr.extend_from_slice(&[1u8, 0, 0, 0]); // 4 weights (tail 0)
        let w_conv = make_v2_weight(
            Gr4wWeightFmt::BcsrW8x4,
            Gr4wRqMode::Q16PostBias,
            (3, 3),
            (1i32 << 30, -15),
            (&[exp_bias_q16, 0, 0], &[1i32 << 30; 3], &[1i8; 3]),
            &bcsr,
        );
        let tp = make_v2_dense_w8_q16(64, 3, &[0i8; 64 * 3], &[0i32; 64]);
        let tf = make_v2_dense_w8_q16(1, 64, &[0i8; 64], &[0i32]);
        let gp_k = 3 + 64 + 27 + meta_dim;
        let gp = make_v2_dense_w8_q16(8, gp_k, &vec![0i8; 8 * gp_k], &[0i32; 8]);
        let mut oh_b = [0i32; 10];
        oh_b[0] = exp_bias_q16;
        let oh = make_v2_dense_w8_q16(10, 8, &[0i8; 80], &oh_b);
        vec![w_conv, tp, tf, gp, oh]
    };

    let num_slots = 2usize;
    let num_ops = 1usize;
    let num_weights = 5usize;
    let ep_off = GR4W_HEADER_BYTES;
    let sl_off = ep_off + k_exp * 16;
    let op_off = sl_off + num_slots * 16;
    let wi_off = op_off + num_ops * 24;
    let payload_off = wi_off + k_exp * num_weights * 8;

    let mut out = vec![0u8; payload_off];
    out[0..4].copy_from_slice(&GR4W_MAGIC);
    out[4..6].copy_from_slice(&2u16.to_le_bytes());
    out[6..8].copy_from_slice(&(GR4W_FLAG_HAS_MOE | GR4W_FLAG_HAS_DELTA).to_le_bytes());
    out[8..10].copy_from_slice(&(k_exp as u16).to_le_bytes());
    out[10..12].copy_from_slice(&(num_ops as u16).to_le_bytes());
    out[20..24].copy_from_slice(&(payload_off as u32).to_le_bytes());
    out[24..28].copy_from_slice(&(arena_elems as u32).to_le_bytes());
    out[28..32].copy_from_slice(&(scratch_i8 as u32).to_le_bytes());
    out[32] = Gr4wModelKind::SceneNet as u8;
    out[33] = h as u8;
    out[34] = w as u8;
    out[35] = c as u8;
    out[36..38].copy_from_slice(&(num_slots as u16).to_le_bytes());
    out[38..40].copy_from_slice(&(num_weights as u16).to_le_bytes());
    out[40..42].copy_from_slice(&(meta_dim as u16).to_le_bytes());
    out[42..44].copy_from_slice(&(router_dim as u16).to_le_bytes());
    // outs = (1, 1, 1), head_base = 1
    let out_packed = 1u32 | (1u32 << 8) | (1u32 << 16) | (1u32 << 24);
    out[44..48].copy_from_slice(&out_packed.to_le_bytes());

    // Expert params: [sig_t, max_p, lp_scale, 0.0] (strictly positive ep[0], ep[1]).
    for e in 0..k_exp {
        for (j, v) in [1.0f32, 520.0, 6.26, 0.0].into_iter().enumerate() {
            let b = ep_off + e * 16 + j * 4;
            out[b..b + 4].copy_from_slice(&v.to_le_bytes());
        }
    }

    // Slots
    for (i, (off, sh, sw, sc)) in [(0usize, h, w, c), (s0_elems, 12, 12, 3)]
        .into_iter()
        .enumerate()
    {
        let b = sl_off + i * 16;
        out[b..b + 4].copy_from_slice(&(off as u32).to_le_bytes());
        out[b + 4..b + 6].copy_from_slice(&(sh as u16).to_le_bytes());
        out[b + 6..b + 8].copy_from_slice(&(sw as u16).to_le_bytes());
        out[b + 8..b + 10].copy_from_slice(&(sc as u16).to_le_bytes());
    }
    // Op 0: Conv2d 1x1 s=4 p=0, ti=0, to=1, ta=NONE, wi=0
    out[op_off] = 0;
    out[op_off + 4..op_off + 6].copy_from_slice(&0u16.to_le_bytes());
    out[op_off + 6..op_off + 8].copy_from_slice(&1u16.to_le_bytes());
    out[op_off + 8..op_off + 10].copy_from_slice(&0xFFFFu16.to_le_bytes());
    out[op_off + 10..op_off + 12].copy_from_slice(&0u16.to_le_bytes());
    out[op_off + 12] = 1;
    out[op_off + 13] = 1;
    out[op_off + 14] = 4;
    out[op_off + 15] = 4;

    // Router blob
    let r_off = out.len() as u32;
    let r_len = router.len() as u32;
    out[48..52].copy_from_slice(&r_off.to_le_bytes());
    out[52..56].copy_from_slice(&r_len.to_le_bytes());
    out.extend_from_slice(&router);

    // Experts
    for (e, bias_q16) in [10 * 65536, 50 * 65536].into_iter().enumerate() {
        for (wi, bl) in make_expert(bias_q16).into_iter().enumerate() {
            let idx = wi_off + (e * num_weights + wi) * 8;
            let off = out.len() as u32;
            let len = bl.len() as u32;
            out[idx..idx + 4].copy_from_slice(&off.to_le_bytes());
            out[idx + 4..idx + 8].copy_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&bl);
        }
    }
    seal_crc(&mut out);
    out
}

#[test]
fn requant_sym_s8_clamps_to_minus_127_and_mul_q31_is_exact() {
    assert_eq!(requant_sym_s8(-1000, 0, 1 << 30, 1), -127);
    assert_eq!(requant_sym_s8(1000, 0, 1 << 30, 1), 127);
    assert_eq!(requant_sym_s8(12, 3, i32::MAX, 0), 15);
    // ARM vqrdmulh-then-vqrshl order: round(15 * 0.5) = 8, then << 1 = 16.
    assert_eq!(requant_sym_s8(12, 3, 1 << 30, 1), 16);
    assert_eq!(mul_q31_s32(100, 1 << 30, 0), 50);
    assert_eq!(mul_q31_s32(100, -(1 << 30), 0), -50);
    // Out-of-range external shifts saturate cleanly without underflow/panic.
    assert_eq!(mul_q31_s32(i32::MAX, i32::MAX, -32), 0);
    assert_eq!(mul_q31_s32(i32::MIN, i32::MAX, i8::MIN), 0);
    assert_eq!(mul_q31_s32(3, 7, 31), 21);
    assert_eq!(mul_q31_s32(3, 7, 32), 42);
    assert_eq!(mul_q31_s32(0, i32::MAX, i8::MAX), 0);
    assert_eq!(mul_q31_s32(i32::MAX, 2, 31), i32::MAX);
    assert_eq!(mul_q31_s32(-1, 1, 63), i32::MIN);
    assert_eq!(mul_q31_s32(1, 1, i8::MAX), i32::MAX);
}

#[test]
fn v1_dense_and_bcsr_roundtrip_and_fail_closed() {
    // 4x4 identity-ish dense w8
    let mut w = [0u8; 16];
    w[0] = 2;
    w[5] = (-3i8) as u8;
    w[10] = 1;
    w[15] = 4;
    let raw = build_v1_pack("K1a_w8a8", 4, 4, false, &w, 0, true);
    let pack = Gr4wV1Pack::parse(&raw).expect("valid v1 dense");
    assert_eq!(pack.slot(), Gr4wV1Slot::Policy);
    assert_eq!(pack.layers()[0].prec, Gr4wV1Prec::K1aW8A8);
    let x = [5i8, 6, -7, 8, -10, 2, 3, 40];
    let mut o_fast = [0i8; 8];
    let mut o_ref = [0i8; 8];
    pack.exec_layer_s8(0, 0, &x, 2, &mut o_fast).unwrap();
    pack.exec_layer_s8_scalar(0, 0, &x, 2, &mut o_ref).unwrap();
    assert_eq!(o_fast, o_ref);
    assert_eq!(o_ref, [10, -18, -7, 32, -20, -6, 3, 127]);

    // 4x4 BCSR 4x1 output block with 1 non-zero column (col 2)
    let mut bcsr = Vec::new();
    bcsr.extend_from_slice(&2u32.to_le_bytes()); // rp_len = nb+1
    bcsr.extend_from_slice(&1u32.to_le_bytes()); // nnz
    bcsr.extend_from_slice(&0u32.to_le_bytes());
    bcsr.extend_from_slice(&1u32.to_le_bytes());
    bcsr.extend_from_slice(&2u16.to_le_bytes()); // col 2
    bcsr.extend_from_slice(&[1u8, 2, (-1i8) as u8, 3]);
    let raw_b = build_v1_pack("K7a_w8a8_sp50", 4, 4, true, &bcsr, 0, true);
    let pb = Gr4wV1Pack::parse(&raw_b).expect("valid v1 bcsr");
    let mut ob = [0i8; 4];
    pb.exec_layer_s8(0, 0, &[9, 9, 10, 9], 1, &mut ob).unwrap();
    assert_eq!(ob, [10, 20, -10, 30]);

    // Reject huge BCSR nnz = 0x8000_0000 without 32-bit `nnz * 2` overflow panic.
    let mut huge_bcsr = Vec::new();
    huge_bcsr.extend_from_slice(&2u32.to_le_bytes());
    huge_bcsr.extend_from_slice(&0x8000_0000u32.to_le_bytes());
    assert!(Gr4wV1Pack::parse(&build_v1_pack(
        "K7a_w8a8_sp50",
        4,
        0x8000_0000,
        true,
        &huge_bcsr,
        0,
        true,
    ))
    .is_err());

    // Reject zp != 0, all_zp_zero=false, illegal ternary 0b11, bad BCSR col
    assert!(Gr4wV1Pack::parse(&build_v1_pack("K1a_w8a8", 4, 4, false, &w, 1, true)).is_err());
    assert!(Gr4wV1Pack::parse(&build_v1_pack("K1a_w8a8", 4, 4, false, &w, 0, false)).is_err());
    assert_eq!(
        Gr4wV1Pack::parse(&build_v1_pack(
            "U0b_w1p58_tl2",
            1,
            4,
            false,
            &[0b00_00_00_11],
            0,
            true
        ))
        .unwrap_err(),
        Gr4wError::WeightOutOfRange(3)
    );
    let mut bad_bcsr = bcsr.clone();
    bad_bcsr[16..18].copy_from_slice(&4u16.to_le_bytes()); // col >= k
    assert!(matches!(
        Gr4wV1Pack::parse(&build_v1_pack(
            "K7a_w8a8_sp50",
            4,
            4,
            true,
            &bad_bcsr,
            0,
            true
        )),
        Err(Gr4wError::InvalidBcsr(_))
    ));

    // Reject every truncation and single-byte CRC flip without panic
    for len in [0, 1, 63, 64, raw.len() / 2, raw.len() - 1] {
        assert!(Gr4wV1Pack::parse(&raw[..len]).is_err());
    }
    let mut flipped = raw.clone();
    flipped[raw.len() - 1] ^= 1;
    assert!(matches!(
        Gr4wV1Pack::parse(&flipped),
        Err(Gr4wError::CrcMismatch { .. })
    ));
}

#[test]
fn v2_policy_exec_and_corruption_guards() {
    let raw = build_v2_policy();
    let m = Gr4wModel::parse(&raw).expect("valid v2 policy");
    assert_eq!(m.kind(), Gr4wModelKind::Policy);
    let mut x = [0i8; 28];
    x[0] = 5;
    let y = m.infer_policy_s8(&x).unwrap();
    assert_eq!(y.raw_s8[0], 31); // 3 * (2 * 5) + 1
    assert_eq!(y.raw_s8[1], -10);
    assert!((y.pred[0] - 3.1).abs() < 1e-5);

    // Non-finite input refused
    let mut xf = [0.0f32; 28];
    xf[3] = f32::NAN;
    assert_eq!(m.infer_policy(&xf).unwrap_err(), Gr4wError::NonFinite);

    // Bad magic, bad version, non-zero zp byte, RAM cap exceeded, K=17
    let mut bad = raw.clone();
    bad[0] = b'X';
    assert_eq!(Gr4wModel::parse(&bad).unwrap_err(), Gr4wError::BadMagic);

    let mut bad = raw.clone();
    bad[4..6].copy_from_slice(&9u16.to_le_bytes());
    seal_crc(&mut bad);
    assert_eq!(
        Gr4wModel::parse(&bad).unwrap_err(),
        Gr4wError::UnsupportedVersion(9)
    );

    let mut bad = raw.clone();
    let pay_off = u32::from_le_bytes(bad[20..24].try_into().unwrap()) as usize;
    bad[pay_off + 2] = 1; // zp_in != 0
    seal_crc(&mut bad);
    assert_eq!(Gr4wModel::parse(&bad).unwrap_err(), Gr4wError::NonZeroPoint);

    let mut bad = raw.clone();
    let huge_arena = (AFNN_MAX_RAM_BYTES / 4 + 1) as u32;
    bad[24..28].copy_from_slice(&huge_arena.to_le_bytes());
    seal_crc(&mut bad);
    assert!(matches!(
        Gr4wModel::parse(&bad),
        Err(Gr4wError::RamCapExceeded { .. })
    ));

    let mut bad = raw.clone();
    bad[8..10].copy_from_slice(&17u16.to_le_bytes());
    seal_crc(&mut bad);
    assert!(matches!(
        Gr4wModel::parse(&bad),
        Err(Gr4wError::InvalidHeader(_))
    ));

    // Deterministic re-sealed header/table mutation sweep (parse + infer): zero panics.
    let probe_f = [0.25f32; 28];
    for i in 0..pay_off.min(raw.len()) {
        for mask in [0x5Au8, 0x80u8] {
            let mut mut_b = raw.clone();
            mut_b[i] ^= mask;
            seal_crc(&mut mut_b);
            if let Ok(mm) = Gr4wModel::parse(&mut_b) {
                let _ = mm.infer_policy(&probe_f);
                let _ = mm.infer_policy_s8(&x);
            }
        }
    }
}

#[test]
fn v2_scene_moe_routing_and_u5_delta_keyframe_rules() {
    let raw = build_v2_scene_moe_u5();
    let m = Gr4wModel::parse(&raw).expect("valid v2 scene moe u5");
    assert_eq!(m.num_experts(), 2);
    assert!(m.has_delta());
    assert_eq!(m.route_expert(&[-5.0, 0.0, 0.0, 0.0]).unwrap(), 0);
    assert_eq!(m.route_expert(&[5.0, 0.0, 0.0, 0.0]).unwrap(), 1);
    assert_eq!(
        m.infer_policy_s8(&[0i8; 28]).unwrap_err(),
        Gr4wError::KindMismatch
    );

    // Reject non-positive `ep[0]` / `ep[1]` (incl. sign-bit flip `^= 0x80` and 0.0)
    // for every expert so `f32::clamp` in `infer_*` can never panic.
    for e in 0..2usize {
        for j in 0..2usize {
            let off = GR4W_HEADER_BYTES + e * 16 + j * 4;
            let mut neg = raw.clone();
            neg[off + 3] ^= 0x80;
            seal_crc(&mut neg);
            assert!(matches!(
                Gr4wModel::parse(&neg),
                Err(Gr4wError::InvalidLayer(_))
            ));
            let mut zero = raw.clone();
            zero[off..off + 4].copy_from_slice(&0.0f32.to_le_bytes());
            seal_crc(&mut zero);
            assert!(matches!(
                Gr4wModel::parse(&zero),
                Err(Gr4wError::InvalidLayer(_))
            ));
        }
    }

    // Undersized workspace refused fail-closed.
    let img0 = vec![0.2f32; 48 * 48 * 3];
    let roi = [0.25, 0.25, 0.5, 0.5];
    let meta = [0.0f32; 4];
    let mut tiny_a = [0i32; 4];
    let mut tiny_s = [0i8; 4];
    let mut tiny_ws = Gr4wWorkspaceMut {
        arena: &mut tiny_a,
        scratch_i8: &mut tiny_s,
    };
    assert!(matches!(
        m.infer_scene(0, &img0, roi, &meta, &mut tiny_ws),
        Err(Gr4wError::BufferTooSmall { .. })
    ));

    let mut ws = Gr4wWorkspace::for_model(&m);
    let mut cache = Gr4wDeltaCache::for_model(&m).unwrap();

    // Frame 0: mandatory keyframe.
    let (o0, s0) = m
        .infer_scene_u5_step(
            0,
            &img0,
            roi,
            &meta,
            false,
            (&mut ws.as_mut(), &mut cache.as_bufs()),
        )
        .unwrap();
    assert!(s0.is_keyframe);
    assert!(!s0.expert_switched);

    // Frames 1..=9 static: delta (dirty_frac == 0), frame 10: 1-in-10 keyframe.
    for step in 1..=9 {
        let (_, st) = m
            .infer_scene_u5_step(
                0,
                &img0,
                roi,
                &meta,
                false,
                (&mut ws.as_mut(), &mut cache.as_bufs()),
            )
            .unwrap();
        assert!(!st.is_keyframe, "step {step} should be delta");
        assert_eq!(st.dirty_frac, 0.0);
    }
    let (_, s10) = m
        .infer_scene_u5_step(
            0,
            &img0,
            roi,
            &meta,
            false,
            (&mut ws.as_mut(), &mut cache.as_bufs()),
        )
        .unwrap();
    assert!(s10.is_keyframe, "step 10 must be 1-in-10 keyframe");

    // 1 of 9 tiles dirty (11.1% < 60%, 3x3 halo = 4/9 = 44.4% < 1.0): stays delta
    // and exercises the clean-tile `blend_map` path.
    let mut img_q = img0.clone();
    for y in 0..16 {
        for x in 0..16 {
            let idx = (y * 48 + x) * 3;
            img_q[idx] = 0.9;
            img_q[idx + 1] = 0.9;
            img_q[idx + 2] = 0.9;
        }
    }
    let (_, sq) = m
        .infer_scene_u5_step(
            0,
            &img_q,
            roi,
            &meta,
            false,
            (&mut ws.as_mut(), &mut cache.as_bufs()),
        )
        .unwrap();
    assert!(!sq.is_keyframe);
    assert!((sq.dirty_frac - 1.0 / 9.0).abs() < 1e-5);
    assert!((sq.halo_frac - 4.0 / 9.0).abs() < 1e-5);

    // All 9 tiles dirty (100% >= 60%): mandatory keyframe.
    let img_all = vec![0.0f32; 48 * 48 * 3];
    let (_, sa) = m
        .infer_scene_u5_step(
            0,
            &img_all,
            roi,
            &meta,
            false,
            (&mut ws.as_mut(), &mut cache.as_bufs()),
        )
        .unwrap();
    assert!(sa.is_keyframe);
    assert!(sa.dirty_frac >= 0.60);

    // Expert switch 0 -> 1 on identical pixels: mandatory keyframe + distinct output.
    let (o1, sw) = m
        .infer_scene_u5_step(
            1,
            &img_all,
            roi,
            &meta,
            false,
            (&mut ws.as_mut(), &mut cache.as_bufs()),
        )
        .unwrap();
    assert!(sw.is_keyframe);
    assert!(sw.expert_switched);
    assert_ne!(o0.raw_q16[0], o1.raw_q16[0]);

    // Re-sealed header/table mutation sweep on SceneNet (parse + infer): zero panics.
    let pay_off = u32::from_le_bytes(raw[20..24].try_into().unwrap()) as usize;
    for i in 0..pay_off.min(raw.len()) {
        for mask in [0x5Au8, 0x80u8] {
            let mut mut_b = raw.clone();
            mut_b[i] ^= mask;
            seal_crc(&mut mut_b);
            if let Ok(mm) = Gr4wModel::parse(&mut_b) {
                for e in 0..mm.num_experts() {
                    let _ = mm.infer_scene(e, &img0, roi, &meta, &mut ws.as_mut());
                    let _ = mm.infer_split_pupil(e, &img0, &meta, &mut ws.as_mut());
                    let _ = mm.infer_defocus(e, &img0, &meta, &mut ws.as_mut());
                }
            }
        }
    }
}
