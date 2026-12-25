//! Camera-agnostic integration tests for `af/vision` model families
//! (`SplitPupilNet`, `DefocusNet`, `SceneNet`, `SubjectHeadNet`, `FocusMoE`),
//! `AFNN` v1 `camera_id_hash` + `InputShapeDesc` + RAM-cap validation, and
//! arbitrary profile strip lengths & live-view dimensions across all 8 profiles.

use gr_af_core::profiles::{
    self, FUJI_X100VI, FUJI_XT30III, FUJI_XT30III_XC15_45, REF_COMPACT_CDAF, REF_FF_DUALPIXEL,
    RICOH_GR3, RICOH_GR3X, RICOH_GR4,
};
use gr_af_core::CameraProfile;
use gr_af_vision::afnn::container::{AfnnBuilder, AfnnBuilderConfig, ParamBlob};
use gr_af_vision::afnn::Requant32;
use gr_af_vision::afnn::{
    AfnnError, AfnnModel, AlignedVec, LayerDesc, ModelSlot, OpKind, PoolKind, PrecisionTag,
    TensorDtype, AFNN_CAMERA_ID_ANY, AFNN_MAGIC, TENSOR_FLAG_INPUT, TENSOR_FLAG_OUTPUT,
};
use gr_af_vision::decode::DecodeConfig;
use gr_af_vision::person_head::PersonHeadArena;
use gr_af_vision::preprocess::{
    letterbox_rgb_to_ycbcr_i8_sized, normalize_split_pupil_u16_to_i8, ycbcr_u8_slice_to_i8,
    PreprocessError,
};
use gr_af_vision::weights::OwnedPersonHeadWeights;
use gr_af_vision::{
    neon, DefocusNet, FocusMoE, FrameSliceU8, SceneNet, SplitPupilNet, SubjectHeadNet,
    TensorSliceI8, VisionModelError,
};

fn build_linear_head_afnn(
    slot: ModelSlot,
    camera_id_hash: u32,
    input_shape: (u16, u16, u16),
    bias_disp_q8: i32,
    bias_conf_q16: i32,
) -> AlignedVec {
    let cfg = AfnnBuilderConfig::simple(slot).with_camera_id(camera_id_hash);
    let mut b = AfnnBuilder::new(cfg);
    let tin = b
        .add_tensor(input_shape, TensorDtype::I8, TENSOR_FLAG_INPUT)
        .expect("input");
    // Generic stem Conv 1x1 (`c -> 16`, works for any `c`: 1, 2, 3, 6, 16) -> AdaptiveAvg -> K1a LinearHead (16 -> 4).
    let (h, w, c) = input_shape;
    let tstem = b.add_tensor((h, w, 16), TensorDtype::I8, 0).expect("stem");
    let stem = LayerDesc::new(OpKind::Conv, PrecisionTag::W8A8General, tin, tstem);
    let mut sblob = ParamBlob::new();
    sblob
        .push_i8(&vec![0_i8; 16 * usize::from(c)])
        .push_rq32(Requant32 {
            bias: &[0; 16],
            mult: &[0x4000_0000; 16],
            shift: &[0; 16],
            zp_out: 0,
        });
    b.add_layer(stem, sblob.as_bytes()).expect("stem layer");

    let tpool = if h == 1 && w == 1 {
        tstem
    } else {
        let tp = b
            .add_tensor((1, 1, 16), TensorDtype::I8, 0)
            .expect("pooled");
        let mut pool = LayerDesc::new(OpKind::Pool, PrecisionTag::None, tstem, tp);
        pool.aux0 = PoolKind::AdaptiveAvg as u32;
        b.add_layer(pool, &[]).expect("pool layer");
        tp
    };
    let tout = b
        .add_tensor((1, 1, 4), TensorDtype::I32, TENSOR_FLAG_OUTPUT)
        .expect("output");
    let head = LayerDesc::new(OpKind::LinearHead, PrecisionTag::K1aW8A8, tpool, tout);
    let mut blob = ParamBlob::new();
    blob.push_i8(&[0_i8; 16 * 4]).push_rq32(Requant32 {
        bias: &[bias_disp_q8, bias_conf_q16, 0, 0],
        mult: &[0x4000_0000; 4],
        shift: &[1; 4],
        zp_out: 0,
    });
    b.add_layer(head, blob.as_bytes()).expect("linear head");
    b.build().expect("build afnn")
}

fn build_split_pupil_afnn(profile: &CameraProfile, bind_camera_id: bool) -> AlignedVec {
    let strip_w = profile.phase_detect().strip_length_px();
    let cid = if bind_camera_id {
        profile.camera_id_u32()
    } else {
        AFNN_CAMERA_ID_ANY
    };
    build_linear_head_afnn(ModelSlot::SplitPupilNet, cid, (1, strip_w, 2), 384, 52_000)
}

fn build_focus_moe_afnn(input_shape: (u16, u16, u16), camera_id_hash: u32) -> AlignedVec {
    let mut b = AfnnBuilder::new(AfnnBuilderConfig {
        model_slot: ModelSlot::FocusMoE,
        num_experts: 2,
        delta_tensor: None,
        delta_keyframe_period: 0,
        delta_dirty_pct: 0,
        camera_id_hash,
    });
    // Router: 2 experts, dim = 16
    let mut rw = vec![0_i8; 2 * 16];
    rw[0] = 64; // expert 0 prefers +feat[0]
    rw[16] = -64; // expert 1 prefers -feat[0]
    b.set_router(16, &rw, &[0, 0], 16).expect("router");

    let tin = b
        .add_tensor(input_shape, TensorDtype::I8, TENSOR_FLAG_INPUT)
        .expect("in");
    let tmid = b
        .add_tensor((input_shape.0, input_shape.1, 16), TensorDtype::I8, 0)
        .expect("mid");
    let c_in = usize::from(input_shape.2);
    for (expert_id, val) in [(0_u16, 24_i32), (1_u16, -36_i32)] {
        let mut pw = LayerDesc::new(OpKind::Pointwise, PrecisionTag::K1aW8A8, tin, tmid);
        pw.expert_only = expert_id;
        let weights = vec![0_i8; 16 * c_in];
        let biases = [val * 2; 16];
        let mults = [0x4000_0000_i32; 16];
        let shifts = [0_i32; 16];
        let mut pb = ParamBlob::new();
        pb.push_i8(&weights).push_rq32(Requant32 {
            bias: &biases,
            mult: &mults,
            shift: &shifts,
            zp_out: 0,
        });
        b.add_layer(pw, pb.as_bytes()).expect("expert pw");
    }

    let tpool = b.add_tensor((1, 1, 16), TensorDtype::I8, 0).expect("pool");
    let mut pool = LayerDesc::new(OpKind::Pool, PrecisionTag::None, tmid, tpool);
    pool.aux0 = PoolKind::AdaptiveAvg as u32;
    b.add_layer(pool, &[]).expect("pool layer");

    let tout = b
        .add_tensor((1, 1, 4), TensorDtype::I32, TENSOR_FLAG_OUTPUT)
        .expect("out");
    let head = LayerDesc::new(OpKind::LinearHead, PrecisionTag::K1aW8A8, tpool, tout);
    let mut hb = ParamBlob::new();
    let mut hw = [0_i8; 64];
    hw[0] = 8; // out[0] = 8 * pool[0]
    hb.push_i8(&hw).push_rq32(Requant32 {
        bias: &[0, 58_000, 0, 0],
        mult: &[0x4000_0000; 4],
        shift: &[1; 4],
        zp_out: 0,
    });
    b.add_layer(head, hb.as_bytes()).expect("head");
    b.build().expect("build moe")
}

#[test]
fn afnn_header_magic_camera_id_ram_cap_and_neon_alias_work_across_all_profiles() {
    let buf = build_split_pupil_afnn(&FUJI_X100VI, true);
    assert_eq!(&buf.as_slice()[..4], &AFNN_MAGIC);
    let m = neon::cortex_a7::AfnnModel::parse_for_profile(buf.as_slice(), &FUJI_X100VI)
        .expect("parse for X100VI");
    assert_eq!(m.header().camera_id_hash, FUJI_X100VI.camera_id_u32());
    assert_eq!(m.input_count(), 1);
    assert_eq!(m.output_count(), 1);
    let inp = m.input_shape(0).unwrap();
    assert_eq!(
        (inp.h, inp.w, inp.c),
        (1, FUJI_X100VI.phase_detect().strip_length_px(), 2)
    );

    // Rejects wrong camera profile cleanly (never panics).
    assert_eq!(
        AfnnModel::parse_for_profile(buf.as_slice(), &RICOH_GR4).err(),
        Some(AfnnError::CameraIdMismatch {
            expected: FUJI_X100VI.camera_id_u32(),
            actual: RICOH_GR4.camera_id_u32(),
        })
    );
    // Rejects legacy `b"GR4N"` magic cleanly.
    let mut legacy = buf.as_slice().to_vec();
    legacy[..4].copy_from_slice(b"GR4N");
    assert_eq!(AfnnModel::parse(&legacy).err(), Some(AfnnError::BadMagic));

    // Rejects container exceeding profile/explicit RAM budget cleanly.
    assert!(matches!(
        AfnnModel::parse_with_ram_cap(buf.as_slice(), 64),
        Err(AfnnError::RamCapExceeded { .. })
    ));

    // Generic `AFNN_CAMERA_ID_ANY` (0) parses on every single profile.
    let generic = build_linear_head_afnn(
        ModelSlot::DefocusNet,
        AFNN_CAMERA_ID_ANY,
        (24, 32, 2),
        -256,
        48_000,
    );
    for p in profiles::ALL {
        let gm = AfnnModel::parse_for_profile(generic.as_slice(), p).expect("generic parse");
        assert_eq!(gm.header().camera_id_hash, AFNN_CAMERA_ID_ANY);
    }
}

#[test]
fn split_pupil_net_handles_all_pdaf_profiles_and_rejects_cdaf_only_and_wrong_strip_len() {
    for p in [
        &RICOH_GR4,
        &RICOH_GR3,
        &RICOH_GR3X,
        &FUJI_X100VI,
        &FUJI_XT30III,
        &FUJI_XT30III_XC15_45,
        &REF_FF_DUALPIXEL,
    ] {
        let blob = build_split_pupil_afnn(p, true);
        let net = SplitPupilNet::for_profile(blob.as_slice(), p).expect("load SplitPupilNet");
        let len = usize::from(net.strip_length_px());
        let left: Vec<u16> = (0..len).map(|i| 400 + ((i * 23) % 900) as u16).collect();
        let right: Vec<u16> = (0..len)
            .map(|i| 400 + (((i + 2) * 23) % 900) as u16)
            .collect();
        let mut arena = AlignedVec::zeroed(net.model().header().arena_bytes as usize);
        let pred = net
            .infer_strip(p, p.lens.min_f_number, &left, &right, arena.as_mut_slice())
            .expect("infer strip");
        assert_eq!(pred.disparity_q8, 384); // +1.5 px
        let expected_slope = p
            .phase_detect()
            .phase_slope_um_per_px(p.lens.min_f_number)
            .unwrap();
        assert!((pred.defocus_um - 1.5 * expected_slope).abs() < 1e-6);
        assert!(pred.sigma_um > 0.0 && pred.confidence > 0.7 && pred.clipped_fraction == 0.0);

        // Wrong runtime strip length (e.g. non-116 or off-by-1) returns typed Err, never panics.
        let bad_left = vec![500u16; len + 7];
        assert!(matches!(
            net.infer_strip(
                p,
                p.lens.min_f_number,
                &bad_left,
                &right,
                arena.as_mut_slice()
            ),
            Err(VisionModelError::Afnn(AfnnError::InputShapeMismatch { .. }))
        ));
    }

    // `PhaseDetectSpec::None` (`ref_compact_cdaf`) is rejected cleanly without panic.
    let generic_116 = build_linear_head_afnn(
        ModelSlot::SplitPupilNet,
        AFNN_CAMERA_ID_ANY,
        (1, 116, 2),
        0,
        0,
    );
    assert_eq!(
        SplitPupilNet::for_profile(generic_116.as_slice(), &REF_COMPACT_CDAF).err(),
        Some(VisionModelError::PhaseDetectUnavailable)
    );
    // Generic 116-px strip model loaded on a non-116-px profile returns typed InputShapeMismatch.
    assert!(matches!(
        SplitPupilNet::for_profile(generic_116.as_slice(), &REF_FF_DUALPIXEL).err(),
        Some(VisionModelError::Afnn(AfnnError::InputShapeMismatch { .. }))
    ));
}

#[test]
fn defocus_scene_subject_and_focus_moe_run_across_all_8_profiles_and_arbitrary_lv_dims() {
    // 1. DefocusNet works on EVERY profile (including CDAF-only `ref_compact_cdaf`) and scales
    // monotonically with aperture (`f/8` half-DoF > `f/2` half-DoF).
    let dfd_blob = build_linear_head_afnn(
        ModelSlot::DefocusNet,
        AFNN_CAMERA_ID_ANY,
        (20, 28, 2),
        512,
        50_000,
    );
    let patch = vec![0_i8; 20 * 28 * 2];
    for p in profiles::ALL {
        let dfd = DefocusNet::for_profile(dfd_blob.as_slice(), p).expect("DefocusNet");
        let mut arena = AlignedVec::zeroed(16_384);
        let p_open = dfd
            .infer_patch(
                p,
                p.lens.min_f_number,
                TensorSliceI8 {
                    data: &patch,
                    h: 20,
                    w: 28,
                    c: 2,
                },
                arena.as_mut_slice(),
            )
            .expect("infer open");
        let p_stop = dfd
            .infer_patch(
                p,
                (p.lens.min_f_number * 2.0).min(p.lens.max_f_number),
                TensorSliceI8 {
                    data: &patch,
                    h: 20,
                    w: 28,
                    c: 2,
                },
                arena.as_mut_slice(),
            )
            .expect("infer stopped");
        assert!(p_stop.defocus_um > p_open.defocus_um);

        // Mismatched patch dimensions fail closed with InputShapeMismatch.
        assert!(matches!(
            dfd.infer_patch(
                p,
                p.lens.min_f_number,
                TensorSliceI8 {
                    data: &patch,
                    h: 16,
                    w: 16,
                    c: 2,
                },
                arena.as_mut_slice()
            ),
            Err(VisionModelError::Afnn(AfnnError::InputShapeMismatch { .. }))
        ));
    }

    // 2. SceneNet on non-128x96 3:2 live view (108x160x3, matching X100VI & X-T30 III) AND 4:3 GR IV.
    let scene_blob = build_linear_head_afnn(
        ModelSlot::SceneNet,
        AFNN_CAMERA_ID_ANY,
        (108, 160, 3),
        -128,
        45_000,
    );
    let mut lv_scratch = vec![0_i8; 108 * 160 * 3];
    for (p, sw, sh) in [
        (&FUJI_X100VI, 240_u16, 160_u16),
        (&FUJI_XT30III, 240, 160),
        (&RICOH_GR4, 128, 96),
        (&REF_COMPACT_CDAF, 96, 72),
        (&REF_FF_DUALPIXEL, 192, 128),
    ] {
        let snet = SceneNet::for_profile(scene_blob.as_slice(), p).expect("SceneNet");
        let mut arena = AlignedVec::zeroed(108 * 160 * 20 + 4096);
        let rgb = vec![128_u8; usize::from(sw) * usize::from(sh) * 3];
        let prior = snet
            .infer_rgb_letterbox(
                p,
                p.lens.min_f_number,
                FrameSliceU8 {
                    data: &rgb,
                    h: sh,
                    w: sw,
                    c: 3,
                },
                &mut lv_scratch,
                arena.as_mut_slice(),
            )
            .expect("SceneNet letterbox");
        assert!(prior.defocus_prior_um < 0.0 && prior.confidence > 0.6);
    }

    // 3. SubjectHeadNet (both AFNN slot=3 and PersonHead-Nano across 3:2 and 4:3 frames).
    let subj_blob = build_linear_head_afnn(
        ModelSlot::SubjectHeadNet,
        AFNN_CAMERA_ID_ANY,
        (32, 48, 3),
        (32_768 << 16) | 32_768,
        60_000,
    );
    let subj = SubjectHeadNet::from_afnn(subj_blob.as_slice(), &FUJI_XT30III).expect("SubjectHead");
    let mut arena = AlignedVec::zeroed(32 * 48 * 20 + 4096);
    let sp = subj
        .infer_afnn_i8(
            &FUJI_XT30III,
            TensorSliceI8 {
                data: &vec![0_i8; 32 * 48 * 3],
                h: 32,
                w: 48,
                c: 3,
            },
            arena.as_mut_slice(),
        )
        .expect("SubjectHead infer");
    assert_eq!(
        (sp.anchor_x_q16, sp.anchor_y_q16, sp.num_detections),
        (32_768, 32_768, 1)
    );

    let q7_path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("weights/person_head_nano_v1.q7");
    let q7_bytes = std::fs::read(&q7_path).expect("read person_head_nano_v1.q7");
    let mut owned = OwnedPersonHeadWeights::new();
    owned.load_from_q7_bytes(&q7_bytes).expect("q7 weights");
    let w = owned.as_weights();
    let valid = w.validate().expect("validate q7");
    let mut ph_arena = PersonHeadArena::new();
    let fuji_rgb = vec![120_u8; 180 * 120 * 3];
    let det = SubjectHeadNet::detect_rgb(
        valid,
        FrameSliceU8 {
            data: &fuji_rgb,
            h: 120,
            w: 180,
            c: 3,
        },
        DecodeConfig::default(),
        &mut ph_arena,
    )
    .expect("detect 3:2 RGB");
    assert!(det.detections().len() <= 8);

    // 4. FocusMoE 1-of-2 specialist routing runs cleanly across every camera profile.
    let moe_blob = build_focus_moe_afnn((4, 8, 16), AFNN_CAMERA_ID_ANY);
    let feat_in = vec![20_i8; 4 * 8 * 16];
    let mut r_pos = [0_i8; 16];
    r_pos[0] = 60;
    let mut r_neg = [0_i8; 16];
    r_neg[0] = -60;
    for p in profiles::ALL {
        let moe = FocusMoE::for_profile(moe_blob.as_slice(), p).expect("FocusMoE");
        assert_eq!(moe.num_experts(), 2);
        let mut moe_arena = AlignedVec::zeroed(16_384);
        let out0 = moe
            .infer_routed(
                p,
                p.lens.min_f_number,
                &r_pos,
                None,
                TensorSliceI8 {
                    data: &feat_in,
                    h: 4,
                    w: 8,
                    c: 16,
                },
                moe_arena.as_mut_slice(),
            )
            .expect("expert 0");
        let out1 = moe
            .infer_routed(
                p,
                p.lens.min_f_number,
                &r_neg,
                Some(out0.report.active_expert),
                TensorSliceI8 {
                    data: &feat_in,
                    h: 4,
                    w: 8,
                    c: 16,
                },
                moe_arena.as_mut_slice(),
            )
            .expect("expert 1");
        assert_eq!(out0.report.active_expert, 0);
        assert_eq!(out1.report.active_expert, 1);
        assert!(out0.defocus_um > 0.0 && out1.defocus_um < 0.0);
    }

    // 5. Preprocess edge-case rejections (empty strip, zero ADC clip, mismatched YCC dims).
    let mut out = [0_i8; 8];
    assert!(matches!(
        normalize_split_pupil_u16_to_i8(&[], &[], 4095, &mut []),
        Err(PreprocessError::InvalidDimensions { .. })
    ));
    assert!(matches!(
        normalize_split_pupil_u16_to_i8(&[1, 2, 3, 4], &[1, 2, 3, 4], 0, &mut out),
        Err(PreprocessError::InvalidAdcClip { adc_clip_u16: 0 })
    ));
    assert!(ycbcr_u8_slice_to_i8(&[128; 12], 2, 2, 3, &mut [0; 12]).is_ok());
    assert!(ycbcr_u8_slice_to_i8(&[128; 11], 2, 2, 3, &mut [0; 12]).is_err());
    assert!(letterbox_rgb_to_ycbcr_i8_sized(&[0; 12], 2, 2, 0, 4, &mut []).is_err());
}

#[test]
fn split_pupil_normalization_continuous_across_512_513_1024_and_io_bounds() {
    // 1. Exact transfer-curve continuity across the 512 -> 513 -> 1024 chunk boundary:
    //    `left = [10_000; N], right = [10_001; N]` under `adc_clip_u16 = 48_497` must produce
    //    the identical affine-quantized input tensor (`-75` at every element) and hence identical
    //    `SplitPupilNet` predictions at N = 512, 513, and 1024.
    let mut ref_disp = None;
    for &n in &[512_u16, 513_u16, 1024_u16] {
        let mut ref_out = vec![0_i8; usize::from(n) * 2];
        let left = vec![10_000_u16; usize::from(n)];
        let right = vec![10_001_u16; usize::from(n)];
        let clipped = normalize_split_pupil_u16_to_i8(&left, &right, 48_497, &mut ref_out)
            .expect("normalize");
        assert_eq!(clipped, 0);
        assert!(
            ref_out.iter().all(|&v| v == -75),
            "N={n}: expected uniform -75"
        );

        let blob = {
            let mut b = AfnnBuilder::new(
                AfnnBuilderConfig::simple(ModelSlot::SplitPupilNet)
                    .with_camera_id(AFNN_CAMERA_ID_ANY),
            );
            let tin = b
                .add_tensor((1, n, 2), TensorDtype::I8, TENSOR_FLAG_INPUT)
                .expect("in");
            let tpool = b.add_tensor((1, 1, 2), TensorDtype::I8, 0).expect("pool");
            let mut pool = LayerDesc::new(OpKind::Pool, PrecisionTag::None, tin, tpool);
            pool.aux0 = PoolKind::AdaptiveAvg as u32;
            b.add_layer(pool, &[]).expect("add pool");
            let tstem = b.add_tensor((1, 1, 16), TensorDtype::I8, 0).expect("stem");
            let mut sb = ParamBlob::new();
            let mut sw = [0_i8; 32];
            sw[0] = -1; // channel 0 copies `-pooled_L` (`+75`)
            sb.push_i8(&sw).push_rq32(Requant32 {
                bias: &[0; 16],
                mult: &[0x7fff_ffff; 16],
                shift: &[0; 16],
                zp_out: 0,
            });
            b.add_layer(
                LayerDesc::new(OpKind::Conv, PrecisionTag::W8A8General, tpool, tstem),
                sb.as_bytes(),
            )
            .expect("stem");
            let tout = b
                .add_tensor((1, 1, 4), TensorDtype::I32, TENSOR_FLAG_OUTPUT)
                .expect("out");
            let mut pb = ParamBlob::new();
            // LinearHead: `4 * (+75) = +300` iff both L and R normalized identically to `-75`.
            let mut hw = [0_i8; 64];
            hw[0] = 4;
            pb.push_i8(&hw).push_rq32(Requant32 {
                bias: &[0, 50_000, 0, 0],
                mult: &[0x4000_0000; 4],
                shift: &[1; 4],
                zp_out: 0,
            });
            let head = LayerDesc::new(OpKind::LinearHead, PrecisionTag::K1aW8A8, tstem, tout);
            b.add_layer(head, pb.as_bytes()).expect("add head");
            b.build().expect("build")
        };
        let mut prof = RICOH_GR4;
        if let gr_af_core::PhaseDetectSpec::MaskedPixel1D(ref mut a) = prof.body.phase_detect {
            a.strip_length_px = n;
        }
        prof.validate().expect("wide-strip profile valid");
        let net = SplitPupilNet::for_profile(blob.as_slice(), &prof).expect("load");
        let mut arena = AlignedVec::zeroed(usize::from(n) * 4 + 1024);
        let pred = net
            .infer_strip(&prof, 2.8, &left, &right, arena.as_mut_slice())
            .expect("infer");
        // Verify arena input region matches `normalize_split_pupil_u16_to_i8` byte-for-byte.
        for (i, &expected) in ref_out.iter().enumerate() {
            assert_eq!(arena.as_slice()[i] as i8, expected, "N={n} idx={i}");
        }
        assert_eq!(pred.disparity_q8, 300, "N={n}: discontinuity detected");
        assert_eq!(pred.clipped_fraction, 0.0);
        if let Some(d0) = ref_disp {
            assert_eq!(pred.disparity_q8, d0);
        } else {
            ref_disp = Some(pred.disparity_q8);
        }

        // Mismatched `right.len()` when `left.len() == expected_w` must report `aw == right.len()`.
        let err = net
            .infer_strip(
                &prof,
                2.8,
                &left,
                &right[..usize::from(n) - 1],
                arena.as_mut_slice(),
            )
            .expect_err("short right must fail");
        assert!(matches!(
            err,
            VisionModelError::Afnn(AfnnError::InputShapeMismatch { aw, ew, .. })
                if ew == n && aw == n - 1
        ));
    }

    // 2. `InputShapeDesc::elem_count` returns `u64` and never overflows even at `u16::MAX^3`.
    let huge = gr_af_vision::afnn::InputShapeDesc {
        tensor_index: 0,
        h: u16::MAX,
        w: u16::MAX,
        c: u16::MAX,
        dtype: TensorDtype::I8,
        byte_len: u32::MAX,
    };
    assert_eq!(huge.elem_count(), 65_535_u64 * 65_535 * 65_535);

    // 3. `AfnnBuilder::build_for_profile` builds a > 80 MiB container cleanly for 256 MiB
    //    `FUJI_X100VI` while rejecting it for 80 MiB `RICOH_GR4` via `RamCapExceeded`.
    let make_84mib_arena = || {
        let mut b = AfnnBuilder::new(
            AfnnBuilderConfig::simple(ModelSlot::FocusMoE).with_camera_id(AFNN_CAMERA_ID_ANY),
        );
        // Two 42 MiB arena scratch tensors => 84 MiB total RAM (> 80 MiB GR4, <= 256 MiB Fuji).
        let _ = b
            .add_tensor((1024, 1024, 42), TensorDtype::I8, 0)
            .expect("t_big0");
        let _ = b
            .add_tensor((1024, 1024, 42), TensorDtype::I8, 0)
            .expect("t_big1");
        let tin = b
            .add_tensor((1, 1, 16), TensorDtype::I8, TENSOR_FLAG_INPUT)
            .expect("in");
        let tout = b
            .add_tensor((1, 1, 4), TensorDtype::I32, TENSOR_FLAG_OUTPUT)
            .expect("out");
        let mut pb = ParamBlob::new();
        pb.push_i8(&[0_i8; 64]).push_rq32(Requant32 {
            bias: &[128, 40_000, 0, 0],
            mult: &[0x4000_0000; 4],
            shift: &[1; 4],
            zp_out: 0,
        });
        let head = LayerDesc::new(OpKind::LinearHead, PrecisionTag::K1aW8A8, tin, tout);
        b.add_layer(head, pb.as_bytes()).expect("head");
        b
    };
    assert!(matches!(
        make_84mib_arena().build(),
        Err(AfnnError::RamCapExceeded { .. })
    ));
    assert!(matches!(
        make_84mib_arena().build_for_profile(&RICOH_GR4),
        Err(AfnnError::RamCapExceeded { .. })
    ));
    let fuji_big = make_84mib_arena()
        .build_for_profile(&FUJI_X100VI)
        .expect("84 MiB container fits 256 MiB FUJI_X100VI");
    assert!(FocusMoE::for_profile(fuji_big.as_slice(), &FUJI_X100VI).is_ok());

    // 4. `SubjectHeadNet::from_afnn` & `FocusMoE::for_profile` reject non-I8 inputs and
    //    undersized (< 2-element) outputs at load time.
    for slot in [ModelSlot::SubjectHeadNet, ModelSlot::FocusMoE] {
        let mut b =
            AfnnBuilder::new(AfnnBuilderConfig::simple(slot).with_camera_id(AFNN_CAMERA_ID_ANY));
        let _tin = b
            .add_tensor((1, 16, 1), TensorDtype::U16, TENSOR_FLAG_INPUT)
            .expect("u16 in");
        let _tout = b
            .add_tensor((1, 1, 4), TensorDtype::I32, TENSOR_FLAG_OUTPUT)
            .expect("out");
        let blob = b.build().expect("build");
        let bad = match slot {
            ModelSlot::SubjectHeadNet => SubjectHeadNet::from_afnn(blob.as_slice(), &RICOH_GR4)
                .err()
                .expect("reject u16"),
            _ => FocusMoE::for_profile(blob.as_slice(), &RICOH_GR4)
                .err()
                .expect("reject u16"),
        };
        assert!(matches!(
            bad,
            VisionModelError::Afnn(AfnnError::InvalidTensorDtype(_))
        ));

        // 1-element I32 output (4 B < 8 B required for `(estimate, confidence)`) rejected at load.
        let mut b1 =
            AfnnBuilder::new(AfnnBuilderConfig::simple(slot).with_camera_id(AFNN_CAMERA_ID_ANY));
        let _tin = b1
            .add_tensor((1, 1, 4), TensorDtype::I8, TENSOR_FLAG_INPUT)
            .expect("in");
        let _tout = b1
            .add_tensor((1, 1, 1), TensorDtype::I32, TENSOR_FLAG_OUTPUT)
            .expect("1-elem out");
        let blob1 = b1.build().expect("build 1-elem");
        let bad1 = match slot {
            ModelSlot::SubjectHeadNet => SubjectHeadNet::from_afnn(blob1.as_slice(), &RICOH_GR4)
                .err()
                .expect("reject 1-elem"),
            _ => FocusMoE::for_profile(blob1.as_slice(), &RICOH_GR4)
                .err()
                .expect("reject 1-elem"),
        };
        assert!(matches!(
            bad1,
            VisionModelError::Afnn(AfnnError::BufferTooSmall {
                needed: 8,
                actual: 4,
                ..
            })
        ));
    }
}
