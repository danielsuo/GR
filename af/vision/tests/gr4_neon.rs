//! Integration tests for `gr_af_vision::gr4_neon` (CRC-32 parity, delta-MoE
//! atomic expert-switch cache invalidation, `60%` dirty boundary, weight
//! packers, overflow bounds, and malformed `GR4N` v1 rejection).

#![forbid(unsafe_code)]

use gr_af_vision::gr4_neon::container::{
    compute_gr4n_crc32, ParamBlob, GR4N_HEADER_BYTES, GR4N_TENSOR_BYTES,
};
use gr_af_vision::gr4_neon::kernels::{
    self, DwPadShape, GemmShape, GyroWarpCfg, K1Shape, LutGemmShape, Tl2DenseWeights,
};
use gr_af_vision::gr4_neon::{
    align_slice, align_slice_mut, AlignedBuf, AlignedVec, DeltaCacheState, DeltaFrameReq,
    DeltaRunCtx, Gr4NeonError, Gr4nBuilder, Gr4nBuilderConfig, Gr4nModel, KeyframeReason,
    LayerDesc, ModelSlot, OpKind, PrecisionTag, Requant16, Requant32, TensorDtype, GR4N_ALIGN,
    GR4N_MAX_RAM_BYTES, LAYER_FLAG_DELTA_TILE_LOCAL, TENSOR_FLAG_INPUT, TENSOR_FLAG_OUTPUT,
};
use gr_af_vision::weights::crc32_ieee;

fn recrc(buf: &mut [u8]) {
    let c = compute_gr4n_crc32(buf);
    buf[12..16].copy_from_slice(&c.to_le_bytes());
}

#[test]
fn crc32_matches_weights_ieee_reference() {
    let mut data: Vec<u8> = (0..257).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
    let got = compute_gr4n_crc32(&data);
    data[12..16].fill(0);
    assert_eq!(got, crc32_ieee(&data));
}

#[test]
fn aligned_vec_and_slice_helpers_preserve_alignment() {
    let mut raw = [0_u8; 32];
    assert_eq!(align_slice(&raw[1..]).as_ptr().align_offset(GR4N_ALIGN), 0);
    assert_eq!(
        align_slice_mut(&mut raw[3..])
            .as_ptr()
            .align_offset(GR4N_ALIGN),
        0
    );
    let mut v = AlignedVec::from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
    assert_eq!(v.as_slice().as_ptr().align_offset(GR4N_ALIGN), 0);
    let c = v.clone();
    assert_eq!(c.as_slice().as_ptr().align_offset(GR4N_ALIGN), 0);
    assert_eq!(c.as_slice(), v.as_slice());
    v.as_mut_slice()[0] = 99;
    assert_eq!(c.as_slice()[0], 1);
    let buf = AlignedBuf::<64>::zeroed();
    assert_eq!(buf.bytes.as_ptr().align_offset(16), 0);
}

#[test]
fn delta_cache_atomic_expert_switch_and_60pct_boundary() {
    assert!(matches!(
        DeltaCacheState::new(4, 61),
        Err(Gr4NeonError::InvalidDeltaConfig(_))
    ));
    assert!(matches!(
        DeltaCacheState::new(4, 0),
        Err(Gr4NeonError::InvalidDeltaConfig(_))
    ));
    assert!(matches!(
        DeltaCacheState::new(0, 60),
        Err(Gr4NeonError::InvalidDeltaConfig(_))
    ));

    let mut st = DeltaCacheState::new(10, 60).unwrap();
    let mut cache = [0x77_u8; 32];
    let mk = |expert_id, dirty_tiles, total_tiles| DeltaFrameReq {
        expert_id,
        dirty_tiles,
        total_tiles,
        shape: (2, 2, 8),
        cache_bytes: 32,
        force_keyframe: false,
    };

    // Cold start zeroes cache.
    let d0 = st.begin_frame(mk(2, 0, 100), &mut cache).unwrap();
    assert_eq!(d0.reason, KeyframeReason::ColdStart);
    assert!(d0.cache_invalidated && cache == [0; 32]);
    cache.fill(0x33);
    st.commit_keyframe();

    // 59/100 stays delta; 60/100 forces keyframe; 2/5 stays delta; 3/5 forces keyframe.
    let d1 = st.begin_frame(mk(2, 59, 100), &mut cache).unwrap();
    assert!(!d1.is_keyframe && d1.reason == KeyframeReason::None);
    let d2 = st.begin_frame(mk(2, 60, 100), &mut cache).unwrap();
    assert!(d2.is_keyframe && d2.reason == KeyframeReason::DirtyThreshold);
    cache.fill(0x44);
    st.commit_keyframe();

    let d3 = st.begin_frame(mk(2, 2, 5), &mut cache).unwrap();
    assert!(!d3.is_keyframe);
    let d4 = st.begin_frame(mk(2, 3, 5), &mut cache).unwrap();
    assert_eq!(d4.reason, KeyframeReason::DirtyThreshold);
    cache.fill(0x55);
    st.commit_keyframe();

    // Expert switch with 0 dirty tiles atomically zeroes cache & clears valid.
    let d5 = st.begin_frame(mk(5, 0, 100), &mut cache).unwrap();
    assert_eq!(d5.reason, KeyframeReason::ExpertSwitch);
    assert!(d5.is_keyframe && d5.cache_invalidated);
    assert!(!st.is_valid());
    assert_eq!(cache, [0; 32]);
    assert_eq!(st.active_expert_id(), Some(5));

    // If the keyframe fails (no commit_keyframe), the next frame MUST still be a keyframe.
    let d6 = st.begin_frame(mk(5, 0, 100), &mut cache).unwrap();
    assert_eq!(d6.reason, KeyframeReason::ColdStart);
    assert!(d6.is_keyframe);
}

#[test]
fn delta_moe_graph_zero_cross_expert_bleed_and_expert_only_branch() {
    let mut b = Gr4nBuilder::new(Gr4nBuilderConfig {
        model_slot: ModelSlot::SceneNet,
        num_experts: 2,
        delta_tensor: None,
        delta_keyframe_period: 8,
        delta_dirty_pct: 60,
    });
    let tin = b
        .add_tensor((8, 16, 16), TensorDtype::I8, TENSOR_FLAG_INPUT)
        .unwrap();
    let tout = b
        .add_tensor((8, 16, 4), TensorDtype::I8, TENSOR_FLAG_OUTPUT)
        .unwrap();
    b.set_delta_cache(tout, 8, 60);

    // Expert 0 outputs constant +20; expert 1 outputs constant -35 (via expert_only layers).
    for (e, val) in [(0_u16, 20_i32), (1_u16, -35_i32)] {
        let mut l = LayerDesc::new(OpKind::Pointwise, PrecisionTag::K1aW8A8, tin, tout);
        l.expert_only = e;
        l.flags |= LAYER_FLAG_DELTA_TILE_LOCAL;
        let mut pb = ParamBlob::new();
        pb.push_i8(&[0_i8; 4 * 16]).push_rq32(Requant32 {
            bias: &[val * 2; 4],
            mult: &[0x4000_0000; 4],
            shift: &[0; 4],
            zp_out: 0,
        });
        b.add_layer(l, pb.as_bytes()).unwrap();
    }
    let blob = b.build().unwrap();
    let model = Gr4nModel::parse(blob.as_slice()).unwrap();
    let mut arena = AlignedVec::zeroed(model.header().arena_bytes as usize);
    let mut cache = vec![0_u8; model.header().delta_cache_bytes as usize];
    let mut state = model.new_delta_state().unwrap();
    let y = vec![50_u8; 8 * 16];
    let aff = [
        0,
        0,
        1 << 16,
        0,
        0,
        1 << 16,
        8 << 16,
        0,
        1 << 16,
        0,
        0,
        1 << 16,
    ];
    let mut sad = [0_u32; 2];
    let mut dirty = [0_u8; 2];
    let cfg = GyroWarpCfg {
        h: 8,
        w: 16,
        sad_thresh: 0,
    };

    // Run expert 0 -> cache filled with +20.
    let r0 = model
        .run_delta(
            arena.as_mut_slice(),
            DeltaRunCtx {
                feat_cache: &mut cache,
                state: &mut state,
                prev_y: &y,
                curr_y: &y,
                tile_aff: &aff,
                tile_sad: &mut sad,
                dirty: &mut dirty,
                warp_cfg: cfg,
                router_feat: None,
                expert_override: Some(0),
                force_keyframe: false,
            },
        )
        .unwrap();
    assert_eq!(r0.layers_executed, 1);
    assert!(model
        .tensor_slice(arena.as_slice(), tout)
        .unwrap()
        .iter()
        .all(|&v| v as i8 == 20));

    // Switch to expert 1 with identical frame (0 dirty tiles) -> every byte must be -35, zero +20 bleed.
    let r1 = model
        .run_delta(
            arena.as_mut_slice(),
            DeltaRunCtx {
                feat_cache: &mut cache,
                state: &mut state,
                prev_y: &y,
                curr_y: &y,
                tile_aff: &aff,
                tile_sad: &mut sad,
                dirty: &mut dirty,
                warp_cfg: cfg,
                router_feat: None,
                expert_override: Some(1),
                force_keyframe: false,
            },
        )
        .unwrap();
    assert_eq!(r1.delta.unwrap().reason, KeyframeReason::ExpertSwitch);
    assert!(r1.delta.unwrap().cache_invalidated);
    assert_eq!(r1.skipped_tiles, 0);
    assert!(model
        .tensor_slice(arena.as_slice(), tout)
        .unwrap()
        .iter()
        .all(|&v| v as i8 == -35));
}

#[test]
fn packers_and_weight_bounds_match_exact_dot_products() {
    // K1a packer vs naive dot product.
    let (m, n, k) = (3, 4, 16);
    let a: Vec<i8> = (0..m * k).map(|i| (i as i8) - 20).collect();
    let w: Vec<i8> = (0..n * k).map(|i| ((i * 7) % 19) as i8 - 9).collect();
    let mut wp = vec![0_i8; n * k];
    kernels::pack_k1a_weights(&w, &mut wp, n, k).unwrap();
    let mut out = vec![0_i32; m * n];
    kernels::k1a_pw_q7x8_i32(
        &a,
        &wp,
        &mut out,
        K1Shape {
            m,
            n,
            k,
            a_stride: k,
        },
    )
    .unwrap();
    for r in 0..m {
        for c in 0..n {
            let exp: i32 = (0..k)
                .map(|j| i32::from(a[r * k + j]) * i32::from(w[c * k + j]))
                .sum();
            assert_eq!(out[r * n + c], exp);
        }
    }

    // TL2 packer exact when max|a| <= 42 (sh = 0).
    let (tm, tn, tg) = (4, 16, 5);
    let ta: Vec<i8> = (0..tm * tg * 3).map(|i| ((i * 3) % 15) as i8 - 7).collect();
    let tw: Vec<i8> = (0..tn * tg * 3).map(|i| ((i * 5) % 3) as i8 - 1).collect();
    let (mut wi, mut ws, mut sc) = (vec![0_u8; tg * 8], vec![0_u8; tg * 2], vec![0_u16; tn]);
    kernels::pack_tl2_weights(&tw, &mut wi, &mut ws, &mut sc, tn, tg).unwrap();
    let (mut lut, mut sh) = (vec![0_i8; tm * tg * 16], vec![0_u8; tm]);
    kernels::k5b_tl2_lut_build(&ta, &mut lut, &mut sh, tm, tg).unwrap();
    assert_eq!(sh, vec![0; tm]);
    let mut tout = vec![0_i8; tm * tn];
    kernels::u0b_tern_tl2_gemm(
        &lut,
        &sh,
        Tl2DenseWeights {
            w_idx: &wi,
            w_sgn: &ws,
            sgn_cnt: &sc,
        },
        &mut tout,
        LutGemmShape {
            m: tm,
            n: tn,
            g: tg,
        },
        Requant32 {
            bias: &[0; 16],
            mult: &[0x4000_0000; 16],
            shift: &[1; 16],
            zp_out: 0,
        },
    )
    .unwrap();
    for r in 0..tm {
        for c in 0..tn {
            let dot: i32 = (0..tg * 3)
                .map(|j| i32::from(ta[r * tg * 3 + j]) * i32::from(tw[c * tg * 3 + j]))
                .sum();
            let exp = gr_af_vision::gr4_neon::requant_fused_s32(dot, 0, 0x4000_0000, 1, 0);
            assert_eq!(tout[r * tn + c], exp);
        }
    }

    // Weight bound rejections: K4b lut=8, U4d w=29, TL2 idx=14, U4a OOB shift_off.
    let bad_lut = [8_i8; 16];
    let mut o2 = [0_i8; 8];
    assert!(matches!(
        kernels::k4b_w4a8_vtbl(
            &[0; 32],
            &[0; 8],
            &bad_lut,
            &mut o2,
            GemmShape { m: 4, n: 2, k: 8 },
            Requant32 {
                bias: &[0; 2],
                mult: &[0; 2],
                shift: &[0; 2],
                zp_out: 0
            },
        ),
        Err(Gr4NeonError::WeightOutOfRange { value: 8, .. })
    ));
    let mut o16 = [0_i8; 16];
    assert!(matches!(
        kernels::u4d_dw3x3_w5_s16(
            &[0; 3 * 4 * 8],
            &[29; 72],
            &mut o16,
            DwPadShape {
                h: 1,
                w: 2,
                c: 8,
                stride: 1,
                in_w: 4
            },
            Requant16 {
                bias: &[0; 8],
                mult: &[0; 8],
                shift: &[0; 8],
                zp_out: 0
            },
        ),
        Err(Gr4NeonError::WeightOutOfRange { value: 29, .. })
    ));
    assert!(matches!(
        kernels::u4a_shiftconv_s8(
            &[0; 3 * 4 * 8],
            40,
            &[-41],
            &mut o16,
            DwPadShape {
                h: 1,
                w: 2,
                c: 8,
                stride: 1,
                in_w: 4
            },
        ),
        Err(Gr4NeonError::InvalidShiftOffset { offset: -41 })
    ));
}

#[test]
fn gr4n_rejects_hostile_weights_shifts_and_ram_cap() {
    let mut b = Gr4nBuilder::new(Gr4nBuilderConfig::simple(ModelSlot::DefocusNet));
    let t0 = b
        .add_tensor((2, 2, 16), TensorDtype::I8, TENSOR_FLAG_INPUT)
        .unwrap();
    let t1 = b
        .add_tensor((2, 2, 4), TensorDtype::I8, TENSOR_FLAG_OUTPUT)
        .unwrap();
    let mut pb = ParamBlob::new();
    pb.push_i8(&[0_i8; 64]).push_rq32(Requant32 {
        bias: &[0; 4],
        mult: &[0x4000_0000; 4],
        shift: &[0; 4],
        zp_out: 0,
    });
    b.add_layer(
        LayerDesc::new(OpKind::Pointwise, PrecisionTag::K1aW8A8, t0, t1),
        pb.as_bytes(),
    )
    .unwrap();
    let base = b.build().unwrap();
    let po = u32::from_le_bytes(base.as_slice()[56..60].try_into().unwrap()) as usize;

    // K1a w = -128 rejected.
    let mut m = base.clone();
    m.as_mut_slice()[po] = (-128_i8) as u8;
    recrc(m.as_mut_slice());
    assert!(matches!(
        Gr4nModel::parse(m.as_slice()),
        Err(Gr4NeonError::WeightOutOfRange { value: -128, .. })
    ));

    // Shift = -32 rejected (shift array is at po + 64 + 16 + 16 = po + 96).
    let mut m = base.clone();
    m.as_mut_slice()[po + 96..po + 100].copy_from_slice(&(-32_i32).to_le_bytes());
    recrc(m.as_mut_slice());
    assert!(matches!(
        Gr4nModel::parse(m.as_slice()),
        Err(Gr4NeonError::ShiftOutOfRange { value: -32, .. })
    ));

    // Empty scratch_offset=0, scratch_bytes=0 inside t0 still executes cleanly.
    let mut m = base.clone();
    m.as_mut_slice()[20..24].copy_from_slice(&0_u32.to_le_bytes());
    m.as_mut_slice()[24..28].copy_from_slice(&0_u32.to_le_bytes());
    recrc(m.as_mut_slice());
    let model = Gr4nModel::parse(m.as_slice()).unwrap();
    let mut arena = AlignedVec::zeroed(model.header().arena_bytes as usize);
    model.run_expert(arena.as_mut_slice(), 0).unwrap();

    // Non-empty scratch overlapping t0 rejected.
    let mut m = base.clone();
    m.as_mut_slice()[20..24].copy_from_slice(&0_u32.to_le_bytes());
    m.as_mut_slice()[24..28].copy_from_slice(&8_u32.to_le_bytes());
    recrc(m.as_mut_slice());
    assert!(matches!(
        Gr4nModel::parse(m.as_slice()),
        Err(Gr4NeonError::TensorOverlap { .. })
    ));

    // Bad op kind & bad model slot & >80 MiB rejected.
    let l0 = GR4N_HEADER_BYTES + 2 * GR4N_TENSOR_BYTES;
    let mut m = base.clone();
    m.as_mut_slice()[l0] = 200;
    recrc(m.as_mut_slice());
    assert!(matches!(
        Gr4nModel::parse(m.as_slice()),
        Err(Gr4NeonError::InvalidOp(200))
    ));

    let mut m = base.clone();
    m.as_mut_slice()[6] = 9;
    recrc(m.as_mut_slice());
    assert!(matches!(
        Gr4nModel::parse(m.as_slice()),
        Err(Gr4NeonError::InvalidModelSlot(9))
    ));

    let mut m = base.clone();
    m.as_mut_slice()[8..12].copy_from_slice(&((GR4N_MAX_RAM_BYTES + 1) as u32).to_le_bytes());
    assert!(matches!(
        Gr4nModel::parse(m.as_slice()),
        Err(Gr4NeonError::RamCapExceeded { .. })
    ));
}
