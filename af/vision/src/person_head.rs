//! `PersonHead-Nano` (E3) `#![no_std]` zero-allocation INT8 inference engine.
//!
//! Input: `128x96x3` zero-centered BT.601 YCbCr `i8` (`36,864` bytes).
//! Output: 3-scale anchor-free `i8` head maps (`P2` `32x24x12`, `P3` `16x12x12`,
//! `P4` `8x6x12`), zero floating-point operations anywhere in the forward pass.

use crate::kernels::{
    add_lin6_inplace_dispatch, add_lin6_inplace_scalar, dwconv3x3_dispatch, dwconv3x3_scalar,
    pwconv1x1_dispatch, pwconv1x1_scalar, stem_conv3x3_s2_scalar, stem_im2col_row,
    up2x_add_lin6_dispatch, up2x_add_lin6_scalar, DwShape, PwShape, Q7_MAX, Q7_MIN, SHIFT_MAX,
    SHIFT_MIN,
};
use thiserror::Error;

pub const INPUT_W: usize = 128;
pub const INPUT_H: usize = 96;
pub const INPUT_C: usize = 3;
pub const INPUT_BYTES: usize = INPUT_H * INPUT_W * INPUT_C;

pub const HEAD_CH: usize = 12;
pub const P2_H: usize = 24;
pub const P2_W: usize = 32;
pub const P3_H: usize = 12;
pub const P3_W: usize = 16;
pub const P4_H: usize = 6;
pub const P4_W: usize = 8;

pub const P2_HEAD_BYTES: usize = P2_H * P2_W * HEAD_CH; // 9,216
pub const P3_HEAD_BYTES: usize = P3_H * P3_W * HEAD_CH; // 2,304
pub const P4_HEAD_BYTES: usize = P4_H * P4_W * HEAD_CH; //   576
pub const TOTAL_HEAD_BYTES: usize = P2_HEAD_BYTES + P3_HEAD_BYTES + P4_HEAD_BYTES;

pub const MAX_WEIGHT_BUDGET_BYTES: usize = 120 * 1024;
pub const MAX_ARENA_BUDGET_BYTES: usize = 160 * 1024;

const ZP_RELU6: i8 = -128;
const BUF_A_BYTES: usize = 48 * 64 * 16; // 49,152 (also split 24 KiB + 24 KiB after stem)
const BUF_HALF_BYTES: usize = 24 * 32 * 32; // 24,576
const BUF_B_BYTES: usize = 24 * 32 * 32; // 24,576
const LAT_P2_BYTES: usize = 24 * 32 * 16; // 12,288
const LAT_P3_BYTES: usize = 12 * 16 * 32; //  6,144
const LAT_P4_BYTES: usize = 6 * 8 * 32; //  1,536
const ROW_SCRATCH_BYTES: usize = 64 * 32; // 2,048 >= 3 * (64 + 2) * 8 = 1,584

/// Quantized parameters for one convolution layer (symmetric `q7` weights,
/// per-channel `i32` bias with folded input zero-point, per-channel
/// `VQRDMULH.S32` multiplier and `VQRSHL.S32` signed shift).
#[derive(Debug, Clone, Copy)]
pub struct QConvParams<'a> {
    pub weights: &'a [i8],
    pub bias: &'a [i32],
    pub mult: &'a [i32],
    pub shift: &'a [i8],
    pub zp_out: i8,
}

impl QConvParams<'_> {
    pub const fn byte_len(&self) -> usize {
        self.weights.len() + self.bias.len() * 4 + self.mult.len() * 4 + self.shift.len()
    }
}

/// Quantized parameters for one depthwise-separable block.
#[derive(Debug, Clone, Copy)]
pub struct QDsParams<'a> {
    pub dw: QConvParams<'a>,
    pub pw: QConvParams<'a>,
}

/// Complete quantized parameter table for `PersonHead-Nano` (E3).
#[derive(Debug, Clone, Copy)]
pub struct PersonHeadWeights<'a> {
    pub stem: QConvParams<'a>,
    pub s2_0: QDsParams<'a>,
    pub s2_1: QDsParams<'a>,
    pub lat_p2: QConvParams<'a>,
    pub s3_0: QDsParams<'a>,
    pub s3_1: QDsParams<'a>,
    pub lat_p3: QConvParams<'a>,
    pub s4_0: QDsParams<'a>,
    pub s4_1: QDsParams<'a>,
    pub s4_2: QDsParams<'a>,
    pub s4_3: QDsParams<'a>,
    pub lat_p4: QConvParams<'a>,
    pub s5_0: QDsParams<'a>,
    pub s5_1: QDsParams<'a>,
    pub lat_p5: QConvParams<'a>,
    pub fpn4: QDsParams<'a>,
    pub fpn3: QDsParams<'a>,
    pub up_p2: QConvParams<'a>,
    pub fpn2: QDsParams<'a>,
    pub head_p2: QConvParams<'a>,
    pub head_p3: QConvParams<'a>,
    pub head_p4: QConvParams<'a>,
}

/// Validation failure returned by [`PersonHeadWeights::validate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum ModelError {
    #[error("layer {layer}: expected {expected} weights, got {actual}")]
    WeightLen {
        layer: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("layer {layer}: per-channel array length mismatch (expected {expected})")]
    ChannelLen {
        layer: &'static str,
        expected: usize,
    },
    #[error("layer {layer}: weight[{index}]={value} outside q7 [{Q7_MIN}, {Q7_MAX}]")]
    WeightOutOfQ7 {
        layer: &'static str,
        index: usize,
        value: i8,
    },
    #[error("layer {layer}: shift[{channel}]={value} outside [{SHIFT_MIN}, {SHIFT_MAX}]")]
    ShiftOutOfRange {
        layer: &'static str,
        channel: usize,
        value: i8,
    },
    #[error("layer {layer}: channel {channel} worst-case |acc|={bound} exceeds i32::MAX")]
    AccumulatorOverflow {
        layer: &'static str,
        channel: usize,
        bound: i64,
    },
    #[error("layer {layer}: expected zp_out={expected}, got {actual}")]
    ZeroPointMismatch {
        layer: &'static str,
        expected: i8,
        actual: i8,
    },
    #[error("total parameter bytes {actual} exceed budget {MAX_WEIGHT_BUDGET_BYTES}")]
    WeightBudgetExceeded { actual: usize },
}

/// Validated wrapper guaranteeing overflow-free `q7x8` execution and exact
/// buffer lengths for every layer.
#[derive(Debug, Clone, Copy)]
pub struct ValidatedWeights<'a> {
    inner: &'a PersonHeadWeights<'a>,
}

impl<'a> ValidatedWeights<'a> {
    pub const fn as_raw(&self) -> &'a PersonHeadWeights<'a> {
        self.inner
    }
}

struct LayerCheck<'a> {
    name: &'static str,
    p: &'a QConvParams<'a>,
    w_len: usize,
    c_out: usize,
    fan_in: usize,
    zp_out: i8,
}

fn check_layer(c: LayerCheck<'_>) -> Result<(), ModelError> {
    if c.p.weights.len() != c.w_len {
        return Err(ModelError::WeightLen {
            layer: c.name,
            expected: c.w_len,
            actual: c.p.weights.len(),
        });
    }
    if c.p.bias.len() != c.c_out || c.p.mult.len() != c.c_out || c.p.shift.len() != c.c_out {
        return Err(ModelError::ChannelLen {
            layer: c.name,
            expected: c.c_out,
        });
    }
    if c.p.zp_out != c.zp_out {
        return Err(ModelError::ZeroPointMismatch {
            layer: c.name,
            expected: c.zp_out,
            actual: c.p.zp_out,
        });
    }
    for (index, &value) in c.p.weights.iter().enumerate() {
        if !(Q7_MIN..=Q7_MAX).contains(&value) {
            return Err(ModelError::WeightOutOfQ7 {
                layer: c.name,
                index,
                value,
            });
        }
    }
    let worst_mac = 128_i64 * i64::from(Q7_MAX) * (c.fan_in as i64);
    for ch in 0..c.c_out {
        let sh = c.p.shift[ch];
        if !(SHIFT_MIN..=SHIFT_MAX).contains(&sh) {
            return Err(ModelError::ShiftOutOfRange {
                layer: c.name,
                channel: ch,
                value: sh,
            });
        }
        let bound = i64::from(c.p.bias[ch]).abs() + worst_mac;
        if bound > i64::from(i32::MAX) {
            return Err(ModelError::AccumulatorOverflow {
                layer: c.name,
                channel: ch,
                bound,
            });
        }
    }
    Ok(())
}

impl<'a> PersonHeadWeights<'a> {
    fn layer_checks(&'a self) -> [LayerCheck<'a>; 35] {
        let lc = |name, p, w_len, c_out, fan_in, zp_out| LayerCheck {
            name,
            p,
            w_len,
            c_out,
            fan_in,
            zp_out,
        };
        [
            lc("stem", &self.stem, 16 * 32, 16, 27, ZP_RELU6),
            lc("s2_0_dw", &self.s2_0.dw, 16 * 9, 16, 9, ZP_RELU6),
            lc("s2_0_pw", &self.s2_0.pw, 16 * 32, 32, 16, ZP_RELU6),
            lc("s2_1_dw", &self.s2_1.dw, 32 * 9, 32, 9, ZP_RELU6),
            lc("s2_1_pw", &self.s2_1.pw, 32 * 32, 32, 32, 0),
            lc("lat_p2", &self.lat_p2, 32 * 16, 16, 32, 0),
            lc("s3_0_dw", &self.s3_0.dw, 32 * 9, 32, 9, ZP_RELU6),
            lc("s3_0_pw", &self.s3_0.pw, 32 * 64, 64, 32, ZP_RELU6),
            lc("s3_1_dw", &self.s3_1.dw, 64 * 9, 64, 9, ZP_RELU6),
            lc("s3_1_pw", &self.s3_1.pw, 64 * 64, 64, 64, 0),
            lc("lat_p3", &self.lat_p3, 64 * 32, 32, 64, 0),
            lc("s4_0_dw", &self.s4_0.dw, 64 * 9, 64, 9, ZP_RELU6),
            lc("s4_0_pw", &self.s4_0.pw, 64 * 96, 96, 64, ZP_RELU6),
            lc("s4_1_dw", &self.s4_1.dw, 96 * 9, 96, 9, ZP_RELU6),
            lc("s4_1_pw", &self.s4_1.pw, 96 * 96, 96, 96, 0),
            lc("s4_2_dw", &self.s4_2.dw, 96 * 9, 96, 9, ZP_RELU6),
            lc("s4_2_pw", &self.s4_2.pw, 96 * 96, 96, 96, 0),
            lc("s4_3_dw", &self.s4_3.dw, 96 * 9, 96, 9, ZP_RELU6),
            lc("s4_3_pw", &self.s4_3.pw, 96 * 96, 96, 96, 0),
            lc("lat_p4", &self.lat_p4, 96 * 32, 32, 96, 0),
            lc("s5_0_dw", &self.s5_0.dw, 96 * 9, 96, 9, ZP_RELU6),
            lc("s5_0_pw", &self.s5_0.pw, 96 * 128, 128, 96, ZP_RELU6),
            lc("s5_1_dw", &self.s5_1.dw, 128 * 9, 128, 9, ZP_RELU6),
            lc("s5_1_pw", &self.s5_1.pw, 128 * 128, 128, 128, 0),
            lc("lat_p5", &self.lat_p5, 128 * 32, 32, 128, ZP_RELU6),
            lc("fpn4_dw", &self.fpn4.dw, 32 * 9, 32, 9, ZP_RELU6),
            lc("fpn4_pw", &self.fpn4.pw, 32 * 32, 32, 32, ZP_RELU6),
            lc("fpn3_dw", &self.fpn3.dw, 32 * 9, 32, 9, ZP_RELU6),
            lc("fpn3_pw", &self.fpn3.pw, 32 * 32, 32, 32, ZP_RELU6),
            lc("up_p2", &self.up_p2, 32 * 16, 16, 32, ZP_RELU6),
            lc("fpn2_dw", &self.fpn2.dw, 16 * 9, 16, 9, ZP_RELU6),
            lc("fpn2_pw", &self.fpn2.pw, 16 * 16, 16, 16, ZP_RELU6),
            lc("head_p2", &self.head_p2, 16 * 12, 12, 16, 0),
            lc("head_p3", &self.head_p3, 32 * 12, 12, 32, 0),
            lc("head_p4", &self.head_p4, 32 * 12, 12, 32, 0),
        ]
    }

    /// Total quantized parameter bytes (`q7` weights + `i32` bias + `i32` mult + `i8` shift).
    pub fn total_param_bytes(&self) -> usize {
        self.layer_checks().iter().map(|c| c.p.byte_len()).sum()
    }

    /// Validate all 35 conv layers at the boundary before running inference.
    pub fn validate(&'a self) -> Result<ValidatedWeights<'a>, ModelError> {
        let mut total = 0_usize;
        for c in self.layer_checks() {
            total += c.p.byte_len();
            check_layer(c)?;
        }
        if total + crate::weights::LUT_BYTES > MAX_WEIGHT_BUDGET_BYTES {
            return Err(ModelError::WeightBudgetExceeded {
                actual: total + crate::weights::LUT_BYTES,
            });
        }
        Ok(ValidatedWeights { inner: self })
    }
}

/// Raw quantized `i8` anchor-free head outputs (NHWC).
#[repr(C, align(16))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeadOutputs {
    pub p2: [i8; P2_HEAD_BYTES],
    pub p3: [i8; P3_HEAD_BYTES],
    pub p4: [i8; P4_HEAD_BYTES],
}

impl HeadOutputs {
    pub const fn new() -> Self {
        Self {
            p2: [0; P2_HEAD_BYTES],
            p3: [0; P3_HEAD_BYTES],
            p4: [0; P4_HEAD_BYTES],
        }
    }
}

impl Default for HeadOutputs {
    fn default() -> Self {
        Self::new()
    }
}

/// Static 16-byte-aligned activation scratch arena (zero heap allocation).
///
/// Total size is `95,744` bytes (`93.5 KiB`) — `107,840` bytes (`105.3 KiB`)
/// including [`HeadOutputs`], and `144,704` bytes (`141.3 KiB`) even when also
/// counting the caller-owned `36 KiB` input tensor (all `<= 160 KiB`).
#[repr(C, align(16))]
pub struct PersonHeadArena {
    buf_a: [i8; BUF_A_BYTES],
    buf_b: [i8; BUF_B_BYTES],
    lat_p2: [i8; LAT_P2_BYTES],
    lat_p3: [i8; LAT_P3_BYTES],
    lat_p4: [i8; LAT_P4_BYTES],
    row_scratch: [i8; ROW_SCRATCH_BYTES],
}

impl PersonHeadArena {
    pub const fn new() -> Self {
        Self {
            buf_a: [0; BUF_A_BYTES],
            buf_b: [0; BUF_B_BYTES],
            lat_p2: [0; LAT_P2_BYTES],
            lat_p3: [0; LAT_P3_BYTES],
            lat_p4: [0; LAT_P4_BYTES],
            row_scratch: [0; ROW_SCRATCH_BYTES],
        }
    }
}

impl Default for PersonHeadArena {
    fn default() -> Self {
        Self::new()
    }
}

pub const ARENA_BYTES: usize = core::mem::size_of::<PersonHeadArena>();
pub const HEAD_OUTPUT_BYTES: usize = core::mem::size_of::<HeadOutputs>();
pub const PEAK_RAM_WITH_HEADS_BYTES: usize = ARENA_BYTES + HEAD_OUTPUT_BYTES;
pub const PEAK_RAM_WITH_INPUT_AND_HEADS_BYTES: usize =
    ARENA_BYTES + HEAD_OUTPUT_BYTES + INPUT_BYTES;

const _: () = assert!(PEAK_RAM_WITH_INPUT_AND_HEADS_BYTES <= MAX_ARENA_BUDGET_BYTES);
const _: () = assert!(crate::weights::TOTAL_PARAM_AND_LUT_BYTES <= MAX_WEIGHT_BUDGET_BYTES);
const _: () = assert!(ROW_SCRATCH_BYTES >= 3 * (64 + 2) * 8);

/// Run `PersonHead-Nano` using the pure-Rust scalar `i32` reference backend.
pub fn forward_scalar(
    weights: ValidatedWeights<'_>,
    input_ycbcr: &[i8; INPUT_BYTES],
    arena: &mut PersonHeadArena,
    out: &mut HeadOutputs,
) {
    forward_inner(weights.inner, input_ycbcr, arena, out, false, |_, _| {});
}

/// Run `PersonHead-Nano` using the active backend (ARMv7-A NEON on `arm` with
/// `feature = "neon"`, else scalar reference).
#[inline(never)]
pub fn forward(
    weights: ValidatedWeights<'_>,
    input_ycbcr: &[i8; INPUT_BYTES],
    arena: &mut PersonHeadArena,
    out: &mut HeadOutputs,
) {
    forward_inner(weights.inner, input_ycbcr, arena, out, true, |_, _| {});
}

/// Run `PersonHead-Nano` and invoke `observe(layer_name, tensor_i8)` after each
/// intermediate and final tensor (for full layer-by-layer parity auditing).
pub fn forward_observed<F: FnMut(&'static str, &[i8])>(
    weights: ValidatedWeights<'_>,
    input_ycbcr: &[i8; INPUT_BYTES],
    arena: &mut PersonHeadArena,
    out: &mut HeadOutputs,
    use_neon: bool,
    observe: F,
) {
    forward_inner(weights.inner, input_ycbcr, arena, out, use_neon, observe);
}

#[inline]
fn run_pw(inp: &[i8], p: &QConvParams<'_>, shape: PwShape, out: &mut [i8], use_neon: bool) {
    if use_neon {
        pwconv1x1_dispatch(inp, p, shape, out);
    } else {
        pwconv1x1_scalar(inp, p, shape, out);
    }
}

#[inline]
fn run_dw(
    inp: &[i8],
    p: &QConvParams<'_>,
    shape: DwShape,
    scratch: &mut [i8],
    out: &mut [i8],
    use_neon: bool,
) {
    if use_neon {
        dwconv3x3_dispatch(inp, p, shape, scratch, out);
    } else {
        dwconv3x3_scalar(inp, p, shape, out);
    }
}

struct DsResCfg<'a> {
    h: usize,
    w: usize,
    c: usize,
    dw_name: &'static str,
    out_name: &'static str,
    params: &'a QDsParams<'a>,
    use_neon: bool,
}

#[inline]
fn run_ds_res<F: FnMut(&'static str, &[i8])>(
    cfg: DsResCfg<'_>,
    a0: &mut [i8],
    a1: &mut [i8],
    buf_b: &mut [i8],
    scratch: &mut [i8],
    obs: &mut F,
) {
    let n = cfg.h * cfg.w * cfg.c;
    let dw_s = DwShape {
        h: cfg.h,
        w: cfg.w,
        c: cfg.c,
        stride: 1,
        pad_val: ZP_RELU6,
    };
    run_dw(
        &a0[..n],
        &cfg.params.dw,
        dw_s,
        scratch,
        &mut buf_b[..n],
        cfg.use_neon,
    );
    obs(cfg.dw_name, &buf_b[..n]);
    let pw_s = PwShape {
        n_pixels: cfg.h * cfg.w,
        c_in: cfg.c,
        c_out: cfg.c,
    };
    run_pw(
        &buf_b[..n],
        &cfg.params.pw,
        pw_s,
        &mut a1[..n],
        cfg.use_neon,
    );
    if cfg.use_neon {
        add_lin6_inplace_dispatch(&mut a0[..n], &a1[..n]);
    } else {
        add_lin6_inplace_scalar(&mut a0[..n], &a1[..n]);
    }
    obs(cfg.out_name, &a0[..n]);
}

struct DsPlainCfg<'a> {
    h: usize,
    w: usize,
    ci: usize,
    co: usize,
    stride: usize,
    dw_name: &'static str,
    out_name: &'static str,
    params: &'a QDsParams<'a>,
    use_neon: bool,
}

#[inline]
fn run_ds_plain<F: FnMut(&'static str, &[i8])>(
    cfg: DsPlainCfg<'_>,
    a0: &mut [i8],
    buf_b: &mut [i8],
    scratch: &mut [i8],
    obs: &mut F,
) {
    let ho = cfg.h / cfg.stride;
    let wo = cfg.w / cfg.stride;
    let n_in = cfg.h * cfg.w * cfg.ci;
    let n_mid = ho * wo * cfg.ci;
    let n_out = ho * wo * cfg.co;
    let dw_s = DwShape {
        h: cfg.h,
        w: cfg.w,
        c: cfg.ci,
        stride: cfg.stride,
        pad_val: ZP_RELU6,
    };
    run_dw(
        &a0[..n_in],
        &cfg.params.dw,
        dw_s,
        scratch,
        &mut buf_b[..n_mid],
        cfg.use_neon,
    );
    obs(cfg.dw_name, &buf_b[..n_mid]);
    let pw_s = PwShape {
        n_pixels: ho * wo,
        c_in: cfg.ci,
        c_out: cfg.co,
    };
    run_pw(
        &buf_b[..n_mid],
        &cfg.params.pw,
        pw_s,
        &mut a0[..n_out],
        cfg.use_neon,
    );
    obs(cfg.out_name, &a0[..n_out]);
}

fn forward_inner<F: FnMut(&'static str, &[i8])>(
    w: &PersonHeadWeights<'_>,
    input: &[i8; INPUT_BYTES],
    arena: &mut PersonHeadArena,
    out: &mut HeadOutputs,
    use_neon: bool,
    mut obs: F,
) {
    // 1. Stem: 96x128x3 -> 48x64x16 (in full buf_a).
    if use_neon {
        let pw_s = PwShape {
            n_pixels: 64,
            c_in: 32,
            c_out: 16,
        };
        for oy in 0..48 {
            stem_im2col_row(input, INPUT_H, INPUT_W, oy, &mut arena.row_scratch);
            let dst = &mut arena.buf_a[oy * 64 * 16..(oy + 1) * 64 * 16];
            pwconv1x1_dispatch(&arena.row_scratch, &w.stem, pw_s, dst);
        }
    } else {
        stem_conv3x3_s2_scalar(input, &w.stem, INPUT_H, INPUT_W, 16, &mut arena.buf_a);
    }
    obs("stem", &arena.buf_a);

    // 2. s2_0: 48x64x16 -> 24x32x32 (after DW, buf_a shrinks to 24 KiB).
    run_ds_plain(
        DsPlainCfg {
            h: 48,
            w: 64,
            ci: 16,
            co: 32,
            stride: 2,
            dw_name: "s2_0_dw",
            out_name: "s2_0",
            params: &w.s2_0,
            use_neon,
        },
        &mut arena.buf_a,
        &mut arena.buf_b,
        &mut arena.row_scratch,
        &mut obs,
    );

    // Split buf_a into two disjoint 24 KiB halves (a0 = live, a1 = residual/up).
    let (a0, a1) = arena.buf_a.split_at_mut(BUF_HALF_BYTES);
    let bb = &mut arena.buf_b;
    let sc = &mut arena.row_scratch;

    run_ds_res(
        DsResCfg {
            h: 24,
            w: 32,
            c: 32,
            dw_name: "s2_1_dw",
            out_name: "s2_1",
            params: &w.s2_1,
            use_neon,
        },
        a0,
        a1,
        bb,
        sc,
        &mut obs,
    );
    run_pw(
        &a0[..24 * 32 * 32],
        &w.lat_p2,
        PwShape {
            n_pixels: 24 * 32,
            c_in: 32,
            c_out: 16,
        },
        &mut arena.lat_p2,
        use_neon,
    );
    obs("lat_p2", &arena.lat_p2);

    // 3. Stage 3 (12x16x64).
    run_ds_plain(
        DsPlainCfg {
            h: 24,
            w: 32,
            ci: 32,
            co: 64,
            stride: 2,
            dw_name: "s3_0_dw",
            out_name: "s3_0",
            params: &w.s3_0,
            use_neon,
        },
        a0,
        bb,
        sc,
        &mut obs,
    );
    run_ds_res(
        DsResCfg {
            h: 12,
            w: 16,
            c: 64,
            dw_name: "s3_1_dw",
            out_name: "s3_1",
            params: &w.s3_1,
            use_neon,
        },
        a0,
        a1,
        bb,
        sc,
        &mut obs,
    );
    run_pw(
        &a0[..12 * 16 * 64],
        &w.lat_p3,
        PwShape {
            n_pixels: 12 * 16,
            c_in: 64,
            c_out: 32,
        },
        &mut arena.lat_p3,
        use_neon,
    );
    obs("lat_p3", &arena.lat_p3);

    // 4. Stage 4 (6x8x96).
    run_ds_plain(
        DsPlainCfg {
            h: 12,
            w: 16,
            ci: 64,
            co: 96,
            stride: 2,
            dw_name: "s4_0_dw",
            out_name: "s4_0",
            params: &w.s4_0,
            use_neon,
        },
        a0,
        bb,
        sc,
        &mut obs,
    );
    for (dw_name, out_name, params) in [
        ("s4_1_dw", "s4_1", &w.s4_1),
        ("s4_2_dw", "s4_2", &w.s4_2),
        ("s4_3_dw", "s4_3", &w.s4_3),
    ] {
        run_ds_res(
            DsResCfg {
                h: 6,
                w: 8,
                c: 96,
                dw_name,
                out_name,
                params,
                use_neon,
            },
            a0,
            a1,
            bb,
            sc,
            &mut obs,
        );
    }
    run_pw(
        &a0[..6 * 8 * 96],
        &w.lat_p4,
        PwShape {
            n_pixels: 6 * 8,
            c_in: 96,
            c_out: 32,
        },
        &mut arena.lat_p4,
        use_neon,
    );
    obs("lat_p4", &arena.lat_p4);

    // 5. Stage 5 (3x4x128).
    run_ds_plain(
        DsPlainCfg {
            h: 6,
            w: 8,
            ci: 96,
            co: 128,
            stride: 2,
            dw_name: "s5_0_dw",
            out_name: "s5_0",
            params: &w.s5_0,
            use_neon,
        },
        a0,
        bb,
        sc,
        &mut obs,
    );
    run_ds_res(
        DsResCfg {
            h: 3,
            w: 4,
            c: 128,
            dw_name: "s5_1_dw",
            out_name: "s5_1",
            params: &w.s5_1,
            use_neon,
        },
        a0,
        a1,
        bb,
        sc,
        &mut obs,
    );

    // 6. Top-down FPN: P5 -> P4 -> P3 -> P2 + 3-scale heads.
    run_pw(
        &a0[..3 * 4 * 128],
        &w.lat_p5,
        PwShape {
            n_pixels: 3 * 4,
            c_in: 128,
            c_out: 32,
        },
        &mut a1[..3 * 4 * 32],
        use_neon,
    );
    obs("lat_p5", &a1[..3 * 4 * 32]);

    // f4: 6x8x32
    if use_neon {
        up2x_add_lin6_dispatch(
            &a1[..3 * 4 * 32],
            &arena.lat_p4,
            3,
            4,
            32,
            &mut a0[..6 * 8 * 32],
        );
    } else {
        up2x_add_lin6_scalar(
            &a1[..3 * 4 * 32],
            &arena.lat_p4,
            3,
            4,
            32,
            &mut a0[..6 * 8 * 32],
        );
    }
    obs("fpn4_in", &a0[..6 * 8 * 32]);
    run_ds_plain(
        DsPlainCfg {
            h: 6,
            w: 8,
            ci: 32,
            co: 32,
            stride: 1,
            dw_name: "fpn4_dw",
            out_name: "fpn4",
            params: &w.fpn4,
            use_neon,
        },
        a0,
        bb,
        sc,
        &mut obs,
    );
    run_pw(
        &a0[..6 * 8 * 32],
        &w.head_p4,
        PwShape {
            n_pixels: 6 * 8,
            c_in: 32,
            c_out: HEAD_CH,
        },
        &mut out.p4,
        use_neon,
    );
    obs("head_p4", &out.p4);

    // f3: 12x16x32 (upsample a0 -> a1, then run fpn3 in a1)
    if use_neon {
        up2x_add_lin6_dispatch(
            &a0[..6 * 8 * 32],
            &arena.lat_p3,
            6,
            8,
            32,
            &mut a1[..12 * 16 * 32],
        );
    } else {
        up2x_add_lin6_scalar(
            &a0[..6 * 8 * 32],
            &arena.lat_p3,
            6,
            8,
            32,
            &mut a1[..12 * 16 * 32],
        );
    }
    obs("fpn3_in", &a1[..12 * 16 * 32]);
    run_ds_plain(
        DsPlainCfg {
            h: 12,
            w: 16,
            ci: 32,
            co: 32,
            stride: 1,
            dw_name: "fpn3_dw",
            out_name: "fpn3",
            params: &w.fpn3,
            use_neon,
        },
        a1,
        bb,
        sc,
        &mut obs,
    );
    run_pw(
        &a1[..12 * 16 * 32],
        &w.head_p3,
        PwShape {
            n_pixels: 12 * 16,
            c_in: 32,
            c_out: HEAD_CH,
        },
        &mut out.p3,
        use_neon,
    );
    obs("head_p3", &out.p3);

    // up_p2: 12x16x32 -> 12x16x16 (in bb), then upsample -> a0 (24x32x16)
    run_pw(
        &a1[..12 * 16 * 32],
        &w.up_p2,
        PwShape {
            n_pixels: 12 * 16,
            c_in: 32,
            c_out: 16,
        },
        &mut bb[..12 * 16 * 16],
        use_neon,
    );
    obs("up_p2", &bb[..12 * 16 * 16]);
    if use_neon {
        up2x_add_lin6_dispatch(
            &bb[..12 * 16 * 16],
            &arena.lat_p2,
            12,
            16,
            16,
            &mut a0[..24 * 32 * 16],
        );
    } else {
        up2x_add_lin6_scalar(
            &bb[..12 * 16 * 16],
            &arena.lat_p2,
            12,
            16,
            16,
            &mut a0[..24 * 32 * 16],
        );
    }
    obs("fpn2_in", &a0[..24 * 32 * 16]);
    run_ds_plain(
        DsPlainCfg {
            h: 24,
            w: 32,
            ci: 16,
            co: 16,
            stride: 1,
            dw_name: "fpn2_dw",
            out_name: "fpn2",
            params: &w.fpn2,
            use_neon,
        },
        a0,
        bb,
        sc,
        &mut obs,
    );
    run_pw(
        &a0[..24 * 32 * 16],
        &w.head_p2,
        PwShape {
            n_pixels: 24 * 32,
            c_in: 16,
            c_out: HEAD_CH,
        },
        &mut out.p2,
        use_neon,
    );
    obs("head_p2", &out.p2);
}

/// Layer category for analytical Cortex-A7 cycle accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    Stem3x3,
    Dw3x3,
    Pw1x1,
}

/// Exact static per-layer compute descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerProfile {
    pub name: &'static str,
    pub kind: LayerKind,
    pub out_h: usize,
    pub out_w: usize,
    pub c_in: usize,
    pub c_out: usize,
}

impl LayerProfile {
    pub const fn macs(self) -> u64 {
        let hw = (self.out_h * self.out_w) as u64;
        match self.kind {
            LayerKind::Stem3x3 => hw * 27 * (self.c_out as u64),
            LayerKind::Dw3x3 => hw * 9 * (self.c_out as u64),
            LayerKind::Pw1x1 => hw * (self.c_in as u64) * (self.c_out as u64),
        }
    }

    pub const fn out_elems(self) -> u64 {
        (self.out_h * self.out_w * self.c_out) as u64
    }
}

const fn lp(
    name: &'static str,
    kind: LayerKind,
    out_h: usize,
    out_w: usize,
    c_in: usize,
    c_out: usize,
) -> LayerProfile {
    LayerProfile {
        name,
        kind,
        out_h,
        out_w,
        c_in,
        c_out,
    }
}

/// All 35 convolution layers of `PersonHead-Nano` (E3).
pub const LAYER_PROFILES: [LayerProfile; 35] = [
    lp("stem", LayerKind::Stem3x3, 48, 64, 3, 16),
    lp("s2_0_dw", LayerKind::Dw3x3, 24, 32, 16, 16),
    lp("s2_0_pw", LayerKind::Pw1x1, 24, 32, 16, 32),
    lp("s2_1_dw", LayerKind::Dw3x3, 24, 32, 32, 32),
    lp("s2_1_pw", LayerKind::Pw1x1, 24, 32, 32, 32),
    lp("lat_p2", LayerKind::Pw1x1, 24, 32, 32, 16),
    lp("s3_0_dw", LayerKind::Dw3x3, 12, 16, 32, 32),
    lp("s3_0_pw", LayerKind::Pw1x1, 12, 16, 32, 64),
    lp("s3_1_dw", LayerKind::Dw3x3, 12, 16, 64, 64),
    lp("s3_1_pw", LayerKind::Pw1x1, 12, 16, 64, 64),
    lp("lat_p3", LayerKind::Pw1x1, 12, 16, 64, 32),
    lp("s4_0_dw", LayerKind::Dw3x3, 6, 8, 64, 64),
    lp("s4_0_pw", LayerKind::Pw1x1, 6, 8, 64, 96),
    lp("s4_1_dw", LayerKind::Dw3x3, 6, 8, 96, 96),
    lp("s4_1_pw", LayerKind::Pw1x1, 6, 8, 96, 96),
    lp("s4_2_dw", LayerKind::Dw3x3, 6, 8, 96, 96),
    lp("s4_2_pw", LayerKind::Pw1x1, 6, 8, 96, 96),
    lp("s4_3_dw", LayerKind::Dw3x3, 6, 8, 96, 96),
    lp("s4_3_pw", LayerKind::Pw1x1, 6, 8, 96, 96),
    lp("lat_p4", LayerKind::Pw1x1, 6, 8, 96, 32),
    lp("s5_0_dw", LayerKind::Dw3x3, 3, 4, 96, 96),
    lp("s5_0_pw", LayerKind::Pw1x1, 3, 4, 96, 128),
    lp("s5_1_dw", LayerKind::Dw3x3, 3, 4, 128, 128),
    lp("s5_1_pw", LayerKind::Pw1x1, 3, 4, 128, 128),
    lp("lat_p5", LayerKind::Pw1x1, 3, 4, 128, 32),
    lp("fpn4_dw", LayerKind::Dw3x3, 6, 8, 32, 32),
    lp("fpn4_pw", LayerKind::Pw1x1, 6, 8, 32, 32),
    lp("fpn3_dw", LayerKind::Dw3x3, 12, 16, 32, 32),
    lp("fpn3_pw", LayerKind::Pw1x1, 12, 16, 32, 32),
    lp("up_p2", LayerKind::Pw1x1, 12, 16, 32, 16),
    lp("fpn2_dw", LayerKind::Dw3x3, 24, 32, 16, 16),
    lp("fpn2_pw", LayerKind::Pw1x1, 24, 32, 16, 16),
    lp("head_p2", LayerKind::Pw1x1, 24, 32, 16, 12),
    lp("head_p3", LayerKind::Pw1x1, 12, 16, 32, 12),
    lp("head_p4", LayerKind::Pw1x1, 6, 8, 32, 12),
];

/// Exact total MACs across all 35 convolution layers (excluding the 5 zero-pad
/// lanes in the stem's `27 -> 32` im2col packing).
pub const fn total_macs() -> u64 {
    let mut sum = 0_u64;
    let mut i = 0;
    while i < LAYER_PROFILES.len() {
        sum += LAYER_PROFILES[i].macs();
        i += 1;
    }
    sum
}
