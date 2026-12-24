use gr_af_vision::decode::{
    decode, iou_exceeds_q16, select_af_target, AfAnchorKind, DecodeConfig, Detection, SubjectClass,
};
use gr_af_vision::kernels::{
    add_lin6_inplace_dispatch, add_lin6_inplace_scalar, dwconv3x3_dispatch, dwconv3x3_scalar,
    pwconv1x1_dispatch, pwconv1x1_scalar, up2x_add_lin6_dispatch, up2x_add_lin6_scalar,
    vqrdmulh_s32, vqrshl_s32, DwShape, PwShape, Q7_MAX, Q7_MIN,
};
use gr_af_vision::person_head::{
    forward, forward_observed, forward_scalar, total_macs, HeadOutputs, ModelError,
    PersonHeadArena, PersonHeadWeights, QConvParams, QDsParams, ARENA_BYTES, INPUT_BYTES, INPUT_H,
    INPUT_W, MAX_ARENA_BUDGET_BYTES, MAX_WEIGHT_BUDGET_BYTES, PEAK_RAM_WITH_HEADS_BYTES,
    PEAK_RAM_WITH_INPUT_AND_HEADS_BYTES,
};
use gr_af_vision::preprocess::{
    letterbox_rgb_to_ycbcr_i8, rgb_pixel_to_ycbcr_i8, Letterbox, PreprocessError,
};
use gr_af_vision::weights::{
    crc32_ieee, OwnedPersonHeadWeights, Q7LoadError, DEFAULT_SYNTHETIC_SEED, LUT_BYTES,
    Q7_FILE_BYTES, Q7_HEADER_BYTES, TOTAL_PARAM_AND_LUT_BYTES, TOTAL_PARAM_BYTES, WEIGHT_Q7_BYTES,
};

fn seeded_store() -> Box<OwnedPersonHeadWeights> {
    let mut s = Box::new(OwnedPersonHeadWeights::new());
    s.fill_synthetic_seeded(DEFAULT_SYNTHETIC_SEED);
    s
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[test]
fn budgets_and_seeded_weights_validate() {
    let store = seeded_store();
    let raw = store.as_weights();
    let vw = raw.validate().expect("seeded weights must validate");
    assert_eq!(vw.as_raw().total_param_bytes(), TOTAL_PARAM_BYTES);
    assert_eq!(TOTAL_PARAM_BYTES + LUT_BYTES, TOTAL_PARAM_AND_LUT_BYTES);
    const {
        assert!(TOTAL_PARAM_AND_LUT_BYTES <= MAX_WEIGHT_BUDGET_BYTES);
        assert!(Q7_FILE_BYTES + LUT_BYTES <= MAX_WEIGHT_BUDGET_BYTES);
        assert!(ARENA_BYTES < PEAK_RAM_WITH_HEADS_BYTES);
        assert!(PEAK_RAM_WITH_INPUT_AND_HEADS_BYTES <= MAX_ARENA_BUDGET_BYTES);
    }
    let macs = total_macs();
    assert!(
        (8_000_000..=8_500_000).contains(&macs),
        "unexpected MACs: {macs}"
    );
}

#[test]
fn q7_format_roundtrip_unaligned_and_fail_closed() {
    let orig = seeded_store();
    let mut blob = Box::new([0_u8; Q7_FILE_BYTES]);
    orig.write_q7_bytes(&mut blob);

    // Load from a deliberately 1-byte-misaligned slice.
    let mut unaligned = vec![0xaa_u8; Q7_FILE_BYTES + 3];
    unaligned[1..1 + Q7_FILE_BYTES].copy_from_slice(&*blob);
    let mut loaded = Box::new(OwnedPersonHeadWeights::new());
    loaded
        .load_from_q7_bytes(&unaligned[1..1 + Q7_FILE_BYTES])
        .expect("valid unaligned .q7 must load");
    assert!(loaded == orig);
    assert!(loaded.as_weights().validate().is_ok());

    let mut reblob = Box::new([0_u8; Q7_FILE_BYTES]);
    loaded.write_q7_bytes(&mut reblob);
    assert_eq!(&*reblob, &*blob);

    // Standard IEEE CRC-32 check vector.
    assert_eq!(crc32_ieee(b"123456789"), 0xcbf4_3926);

    let re_crc = |b: &mut [u8; Q7_FILE_BYTES]| {
        let c = crc32_ieee(&b[Q7_HEADER_BYTES..]);
        b[28..32].copy_from_slice(&c.to_le_bytes());
    };

    // Every malformed input must fail closed AND leave `loaded` untouched.
    assert!(matches!(
        loaded.load_from_q7_bytes(&blob[..Q7_FILE_BYTES - 1]),
        Err(Q7LoadError::BadLength { .. })
    ));

    let mut bad = *blob;
    bad[0] ^= 1;
    assert_eq!(loaded.load_from_q7_bytes(&bad), Err(Q7LoadError::BadMagic));

    let mut bad = *blob;
    bad[8..12].copy_from_slice(&2_u32.to_le_bytes());
    assert!(matches!(
        loaded.load_from_q7_bytes(&bad),
        Err(Q7LoadError::BadVersion { actual: 2, .. })
    ));

    let mut bad = *blob;
    bad[12..16].copy_from_slice(&0x1234_u32.to_le_bytes());
    assert!(matches!(
        loaded.load_from_q7_bytes(&bad),
        Err(Q7LoadError::BadArchId { actual: 0x1234, .. })
    ));

    let mut bad = *blob;
    bad[Q7_HEADER_BYTES + 10] ^= 1;
    assert!(matches!(
        loaded.load_from_q7_bytes(&bad),
        Err(Q7LoadError::CrcMismatch { .. })
    ));

    let mut bad = *blob;
    bad[Q7_FILE_BYTES - 1] = 0x01;
    re_crc(&mut bad);
    assert_eq!(
        loaded.load_from_q7_bytes(&bad),
        Err(Q7LoadError::NonZeroReserved(0x01))
    );

    let mut bad = *blob;
    bad[Q7_HEADER_BYTES + 5] = (-64_i8) as u8;
    re_crc(&mut bad);
    assert_eq!(
        loaded.load_from_q7_bytes(&bad),
        Err(Q7LoadError::Model(ModelError::WeightOutOfQ7 {
            layer: "stem",
            index: 5,
            value: -64,
        }))
    );

    let mut bad = *blob;
    let b0 = Q7_HEADER_BYTES + WEIGHT_Q7_BYTES;
    bad[b0..b0 + 4].copy_from_slice(&i32::MAX.to_le_bytes());
    re_crc(&mut bad);
    assert!(matches!(
        loaded.load_from_q7_bytes(&bad),
        Err(Q7LoadError::Model(ModelError::AccumulatorOverflow {
            layer: "stem",
            channel: 0,
            ..
        }))
    ));

    assert!(loaded == orig, "failed loads must not mutate destination");
}

#[test]
fn validate_rejects_out_of_range_and_overflow() {
    let store = seeded_store();
    let base = store.as_weights();
    for bad_w in [-128_i8, -64, 64, 127] {
        let mut sw = base.stem.weights.to_vec();
        sw[7] = bad_w;
        let mut w = base;
        w.stem.weights = &sw;
        assert_eq!(
            w.validate().unwrap_err(),
            ModelError::WeightOutOfQ7 {
                layer: "stem",
                index: 7,
                value: bad_w,
            }
        );
    }

    for bad_sh in [-32_i8, 16, 127] {
        let mut sh = base.head_p2.shift.to_vec();
        sh[3] = bad_sh;
        let mut w = base;
        w.head_p2.shift = &sh;
        assert_eq!(
            w.validate().unwrap_err(),
            ModelError::ShiftOutOfRange {
                layer: "head_p2",
                channel: 3,
                value: bad_sh,
            }
        );
    }

    // Bias just past worst-case i32 accumulator bound for s5_1_pw (fan_in = 128).
    let worst = 128_i32 * i32::from(Q7_MAX) * 128;
    let mut b = base.s5_1.pw.bias.to_vec();
    b[0] = i32::MAX - worst;
    let mut w_ok = base;
    w_ok.s5_1.pw.bias = &b;
    assert!(w_ok.validate().is_ok());

    b[0] = i32::MAX - worst + 1;
    let mut w_bad = base;
    w_bad.s5_1.pw.bias = &b;
    assert!(matches!(
        w_bad.validate().unwrap_err(),
        ModelError::AccumulatorOverflow {
            layer: "s5_1_pw",
            channel: 0,
            ..
        }
    ));

    let mut w_zp = base;
    w_zp.lat_p2.zp_out = -128;
    assert_eq!(
        w_zp.validate().unwrap_err(),
        ModelError::ZeroPointMismatch {
            layer: "lat_p2",
            expected: 0,
            actual: -128,
        }
    );

    let mut w_len = base;
    w_len.stem.weights = &base.stem.weights[..10];
    assert!(matches!(
        w_len.validate().unwrap_err(),
        ModelError::WeightLen { layer: "stem", .. }
    ));
}

#[test]
fn add_lin6_exhaustive_all_65536_pairs() {
    let mut base_ref = vec![0_i8; 65_536];
    let mut delta = vec![0_i8; 65_536];
    for b in 0..256 {
        for d in 0..256 {
            let i = b * 256 + d;
            base_ref[i] = (b as i16 - 128) as i8;
            delta[i] = (d as i16 - 128) as i8;
        }
    }
    let mut base_got = base_ref.clone();
    add_lin6_inplace_scalar(&mut base_ref, &delta);
    add_lin6_inplace_dispatch(&mut base_got, &delta);
    assert_eq!(base_got, base_ref);

    // Also test up2x_add_lin6 on C=16 and C=32 with extremal/random values.
    let mut seed = 0x1234_5678_9abc_def0;
    for c in [16, 32] {
        let (h, w) = (3, 4);
        let src: Vec<i8> = (0..h * w * c)
            .map(|_| splitmix64(&mut seed) as i8)
            .collect();
        let dlt: Vec<i8> = (0..4 * h * w * c)
            .map(|_| splitmix64(&mut seed) as i8)
            .collect();
        let mut r = vec![0_i8; 4 * h * w * c];
        let mut g = vec![0_i8; 4 * h * w * c];
        up2x_add_lin6_scalar(&src, &dlt, h, w, c, &mut r);
        up2x_add_lin6_dispatch(&src, &dlt, h, w, c, &mut g);
        assert_eq!(g, r, "up2x_add_lin6 mismatch for c={c}");
    }
}

#[test]
fn scalar_requant_corner_cases() {
    assert_eq!(vqrdmulh_s32(i32::MIN, i32::MIN), i32::MAX);
    assert_eq!(vqrdmulh_s32(0, i32::MAX), 0);
    assert_eq!(vqrshl_s32(1, -1), 1); // ties toward +inf
    assert_eq!(vqrshl_s32(-1, -1), 0); // (-1 + 1) >> 1 == 0
    assert_eq!(vqrshl_s32(-3, -1), -1);
    assert_eq!(vqrshl_s32(i32::MAX, -31), 1);
    assert_eq!(vqrshl_s32(i32::MIN, -31), -1);
    assert_eq!(vqrshl_s32(i32::MAX, 1), i32::MAX);
    assert_eq!(vqrshl_s32(i32::MIN, 15), i32::MIN);
    assert_eq!(vqrshl_s32(5, 3), 40);
}

#[test]
fn pwconv_and_dwconv_extremal_and_random_parity() {
    let shifts = [-31_i8, -14, -9, -1, 0, 1, 7, 15];
    let mults = [
        0_i32,
        1 << 30,
        1_610_612_736,
        i32::MAX,
        1,
        1_073_741_825,
        2_000_000_000,
        i32::MIN,
    ];

    for c_in in [16, 32, 64, 96, 128] {
        let c_out = 12;
        let n_px = 6;
        let worst = 128_i32 * i32::from(Q7_MAX) * (c_in as i32);
        for (a_val, w_val) in [(-128, Q7_MIN), (-128, Q7_MAX), (127, Q7_MIN), (127, Q7_MAX)] {
            for zp_out in [-128_i8, 0, 127] {
                let inp = vec![a_val; n_px * c_in];
                let wt = vec![w_val; c_in * c_out];
                let bias: Vec<i32> = (0..c_out)
                    .map(|i| match i % 4 {
                        0 => 0,
                        1 => i32::MAX - worst,
                        2 => -(i32::MAX - worst),
                        _ => 12_345,
                    })
                    .collect();
                let mult: Vec<i32> = (0..c_out).map(|i| mults[i % mults.len()]).collect();
                let shift: Vec<i8> = (0..c_out).map(|i| shifts[i % shifts.len()]).collect();
                let p = QConvParams {
                    weights: &wt,
                    bias: &bias,
                    mult: &mult,
                    shift: &shift,
                    zp_out,
                };
                let shape = PwShape {
                    n_pixels: n_px,
                    c_in,
                    c_out,
                };
                let mut r = vec![0_i8; n_px * c_out];
                let mut g = vec![0_i8; n_px * c_out];
                pwconv1x1_scalar(&inp, &p, shape, &mut r);
                pwconv1x1_dispatch(&inp, &p, shape, &mut g);
                assert_eq!(
                    g, r,
                    "pw extremal c_in={c_in} a={a_val} w={w_val} zp={zp_out}"
                );
            }
        }
    }

    // DWConv3x3 stride 1 & 2, extremal + random.
    let mut seed = 0xdead_beef_cafe_0001;
    for (h, w, c, stride) in [(6, 8, 16, 1), (6, 8, 16, 2), (4, 6, 32, 1), (8, 10, 24, 2)] {
        let ho = h / stride;
        let wo = w / stride;
        let mut scratch = vec![0_i8; 3 * (w + 2) * 8];
        for pad_val in [-128_i8, 0, 127] {
            let inp: Vec<i8> = (0..h * w * c)
                .map(|_| splitmix64(&mut seed) as i8)
                .collect();
            let wt: Vec<i8> = (0..c * 9)
                .map(|_| ((splitmix64(&mut seed) % 127) as i16 - 63) as i8)
                .collect();
            let bias: Vec<i32> = (0..c)
                .map(|_| (splitmix64(&mut seed) as i16) as i32 * 4)
                .collect();
            let mult: Vec<i32> = (0..c).map(|i| mults[i % mults.len()]).collect();
            let shift: Vec<i8> = (0..c).map(|i| shifts[i % shifts.len()]).collect();
            let p = QConvParams {
                weights: &wt,
                bias: &bias,
                mult: &mult,
                shift: &shift,
                zp_out: -128,
            };
            let shape = DwShape {
                h,
                w,
                c,
                stride,
                pad_val,
            };
            let mut r = vec![0_i8; ho * wo * c];
            let mut g = vec![0_i8; ho * wo * c];
            dwconv3x3_scalar(&inp, &p, shape, &mut r);
            dwconv3x3_dispatch(&inp, &p, shape, &mut scratch, &mut g);
            assert_eq!(g, r, "dw random {h}x{w}x{c} s={stride} pad={pad_val}");
        }
        // Extremal -128 x -63 (4-way i16 = +32256, 511 below i16::MAX).
        let inp = vec![-128_i8; h * w * c];
        let wt = vec![-63_i8; c * 9];
        let bias = vec![0_i32; c];
        let mult = vec![1 << 30; c];
        let shift = vec![-9_i8; c];
        let p = QConvParams {
            weights: &wt,
            bias: &bias,
            mult: &mult,
            shift: &shift,
            zp_out: 0,
        };
        let shape = DwShape {
            h,
            w,
            c,
            stride,
            pad_val: -128,
        };
        let mut r = vec![0_i8; ho * wo * c];
        let mut g = vec![0_i8; ho * wo * c];
        dwconv3x3_scalar(&inp, &p, shape, &mut r);
        dwconv3x3_dispatch(&inp, &p, shape, &mut scratch, &mut g);
        assert_eq!(g, r, "dw extremal -128x-63 {h}x{w}x{c} s={stride}");
    }
}

#[test]
fn full_model_layer_by_layer_parity_and_extremal_weights() {
    let store = seeded_store();
    let raw = store.as_weights();
    let vw = raw.validate().unwrap();
    let mut arena = Box::new(PersonHeadArena::new());
    let mut out_ref = Box::new(HeadOutputs::new());
    let mut out_got = Box::new(HeadOutputs::new());

    let mut cases: Vec<(&str, Box<[i8; INPUT_BYTES]>)> = vec![
        ("all_zero", Box::new([0; INPUT_BYTES])),
        ("all_neg128", Box::new([-128; INPUT_BYTES])),
        ("all_pos127", Box::new([127; INPUT_BYTES])),
    ];
    let mut alt = Box::new([0_i8; INPUT_BYTES]);
    let mut ramp = Box::new([0_i8; INPUT_BYTES]);
    for i in 0..INPUT_BYTES {
        alt[i] = if i % 2 == 0 { -128 } else { 127 };
        ramp[i] = (((i * 37 + 13) % 256) as i16 - 128) as i8;
    }
    cases.push(("alternating", alt));
    cases.push(("ramp", ramp));

    for (name, inp) in &cases {
        let mut trace_ref: Vec<(&'static str, Vec<i8>)> = Vec::new();
        let mut trace_got: Vec<(&'static str, Vec<i8>)> = Vec::new();
        forward_observed(vw, inp, &mut arena, &mut out_ref, false, |l, t| {
            trace_ref.push((l, t.to_vec()));
        });
        forward_observed(vw, inp, &mut arena, &mut out_got, true, |l, t| {
            trace_got.push((l, t.to_vec()));
        });
        assert_eq!(trace_ref.len(), 38);
        assert_eq!(trace_got.len(), 38);
        for ((lr, tr), (lg, tg)) in trace_ref.iter().zip(trace_got.iter()) {
            assert_eq!(lr, lg);
            assert_eq!(tg, tr, "case={name} layer={lr} diverged");
        }
        assert_eq!(out_got, out_ref);
    }

    // Synthetic extremal all-(-63) weights across the entire 35-layer network.
    let w_pool = vec![Q7_MIN; 128 * 128];
    let b_pool = vec![0_i32; 128];
    let m_pool = vec![1_i32 << 30; 128];
    let s_pool = [-12_i8; 128];
    let mk = |wl: usize, co: usize, zp: i8| QConvParams {
        weights: &w_pool[..wl],
        bias: &b_pool[..co],
        mult: &m_pool[..co],
        shift: &s_pool[..co],
        zp_out: zp,
    };
    let mk_ds = |ci: usize, co: usize, res: bool| QDsParams {
        dw: mk(ci * 9, ci, -128),
        pw: mk(ci * co, co, if res { 0 } else { -128 }),
    };
    let ext = PersonHeadWeights {
        stem: mk(16 * 32, 16, -128),
        s2_0: mk_ds(16, 32, false),
        s2_1: mk_ds(32, 32, true),
        lat_p2: mk(32 * 16, 16, 0),
        s3_0: mk_ds(32, 64, false),
        s3_1: mk_ds(64, 64, true),
        lat_p3: mk(64 * 32, 32, 0),
        s4_0: mk_ds(64, 96, false),
        s4_1: mk_ds(96, 96, true),
        s4_2: mk_ds(96, 96, true),
        s4_3: mk_ds(96, 96, true),
        lat_p4: mk(96 * 32, 32, 0),
        s5_0: mk_ds(96, 128, false),
        s5_1: mk_ds(128, 128, true),
        lat_p5: mk(128 * 32, 32, -128),
        fpn4: mk_ds(32, 32, false),
        fpn3: mk_ds(32, 32, false),
        up_p2: mk(32 * 16, 16, -128),
        fpn2: mk_ds(16, 16, false),
        head_p2: mk(16 * 12, 12, 0),
        head_p3: mk(32 * 12, 12, 0),
        head_p4: mk(32 * 12, 12, 0),
    };
    let evw = ext.validate().unwrap();
    let neg = Box::new([-128_i8; INPUT_BYTES]);
    forward_scalar(evw, &neg, &mut arena, &mut out_ref);
    forward(evw, &neg, &mut arena, &mut out_got);
    assert_eq!(out_got, out_ref);
}

#[test]
fn af_target_priority_nms_and_preprocess() {
    assert_eq!(rgb_pixel_to_ycbcr_i8(128, 128, 128), [0, 0, 0]);
    assert_eq!(rgb_pixel_to_ycbcr_i8(0, 0, 0), [-128, 0, 0]);
    assert_eq!(rgb_pixel_to_ycbcr_i8(255, 255, 255), [127, 0, 0]);

    let mut out = [0_i8; INPUT_BYTES];
    assert_eq!(
        letterbox_rgb_to_ycbcr_i8(&[], 0, 10, &mut out),
        Err(PreprocessError::InvalidDimensions {
            width: 0,
            height: 10
        })
    );
    // Portrait 2:3 -> 64x96 centered with pad_x=32, pad_y=0.
    let lb_p = Letterbox::compute(200, 300).unwrap();
    assert_eq!(
        (lb_p.new_w, lb_p.new_h, lb_p.pad_x, lb_p.pad_y),
        (64, 96, 32, 0)
    );
    assert_eq!(lb_p.unmap_x_q16(32 << 8), 0);
    assert_eq!(lb_p.unmap_x_q16(96 << 8), 65_535);

    // Empty -> clean fallback to geometric/near-subject AF.
    assert_eq!(select_af_target(&[]), None);

    let person = Detection {
        class: SubjectClass::Person,
        score_q16: 60_000,
        cls_q16: 60_000,
        iou_q16: 60_000,
        x0_q16: 10_000,
        y0_q16: 10_000,
        x1_q16: 30_000,
        y1_q16: 50_000,
        stride: 16,
    };
    let head = Detection {
        class: SubjectClass::Head,
        score_q16: 35_000, // lower than person, still must win AF priority
        cls_q16: 35_000,
        iou_q16: 35_000,
        x0_q16: 16_000,
        y0_q16: 12_000,
        x1_q16: 24_000,
        y1_q16: 22_000,
        stride: 4,
    };

    let t_both = select_af_target(&[person, head]).unwrap();
    assert_eq!(t_both.anchor, AfAnchorKind::HeadEyePlane);
    assert_eq!(t_both.x_q16, 20_000);
    assert_eq!(t_both.y_q16, 12_000 + 4_500);

    let t_person = select_af_target(&[person]).unwrap();
    assert_eq!(t_person.anchor, AfAnchorKind::PersonUpperTorso);
    assert_eq!(t_person.x_q16, 20_000);
    assert_eq!(t_person.y_q16, 10_000 + 10_000);

    assert!(iou_exceeds_q16(&person, &person, 65_534));
    assert!(!iou_exceeds_q16(&person, &person, 65_535));
    assert!(!iou_exceeds_q16(&person, &head, 32_768));

    let mut degen = head;
    degen.x1_q16 = degen.x0_q16;
    assert_eq!(select_af_target(&[degen]), None);
    assert!(!iou_exceeds_q16(&degen, &person, 0));

    // Synthetic single-cell decode sanity check.
    let mut heads = HeadOutputs::new();
    heads.p2.fill(-128);
    heads.p3.fill(-128);
    heads.p4.fill(-128);
    // Cell (gy=6, gx=8) on P3 (stride 8, center = (68, 52)), head logit +4, iou +4, l=t=r=b=0 (exp=1 -> 8px).
    let base = (6 * 16 + 8) * 12;
    heads.p3[base + 1] = 64;
    heads.p3[base + 3] = 64;
    for k in 8..12 {
        heads.p3[base + k] = 0;
    }
    let lb = Letterbox::compute(INPUT_W, INPUT_H).unwrap();
    let res = decode(&heads, lb, DecodeConfig::DEFAULT);
    assert_eq!(res.len(), 1);
    assert_eq!(res.detections()[0].class, SubjectClass::Head);
    assert_eq!(res.af_target.unwrap().anchor, AfAnchorKind::HeadEyePlane);
}
