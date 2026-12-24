//! `q7x8` INT8 depthwise-separable convolution kernels for `PersonHead-Nano`.
//!
//! Overflow proof for the 4-way `i16` accumulator:
//! - Weights are symmetric `s7` in `[-63, +63]` (enforced by [`Q7Weights`]).
//! - Activations are full `s8` in `[-128, +127]`.
//! - Worst-case single product: `|(-128) * (±63)| = 8064`.
//! - Worst-case sum of 4 products: `4 * 8064 = 32256`, strictly inside `[-32768, +32767]`.
//!   (Note `-64` is deliberately excluded because `4 * (-128) * (-64) = +32768 > i16::MAX`.)

use alloc::{borrow::ToOwned, format, string::String, vec, vec::Vec};
use thiserror::Error;

pub const Q7_MIN: i8 = -63;
pub const Q7_MAX: i8 = 63;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ConvError {
    #[error(
        "weight at index {index} ({value}) is outside symmetric q7 range [{Q7_MIN}, {Q7_MAX}]"
    )]
    WeightOutOfQ7Range { index: usize, value: i8 },
    #[error("invalid requantization right_shift {0} (must be in 0..=31)")]
    InvalidRightShift(u8),
    #[error("invalid activation clamp [{min}, {max}] (min must be <= max)")]
    InvalidClamp { min: i8, max: i8 },
    #[error("invalid shape: {0}")]
    InvalidShape(String),
}

/// Validated symmetric `s7` weight buffer (`[-63, +63]`) guaranteeing overflow-free 4-way
/// `vmull.s8` + 3x `vmlal.s8` accumulation against full `[-128, +127]` `i8` activations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Q7Weights(Vec<i8>);

impl Q7Weights {
    pub fn try_from_slice(values: &[i8]) -> Result<Self, ConvError> {
        for (index, &value) in values.iter().enumerate() {
            if !(Q7_MIN..=Q7_MAX).contains(&value) {
                return Err(ConvError::WeightOutOfQ7Range { index, value });
            }
        }
        Ok(Self(values.to_vec()))
    }

    pub fn as_slice(&self) -> &[i8] {
        &self.0
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Fixed-point requantization matching ARMv7-A `VQRDMULH.S32` -> `VRSHL.S32` -> `VQADD.S32` ->
/// saturating narrow to `i8` -> clamp `[act_min, act_max]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequantParams {
    pub multiplier: i32,
    right_shift: u8,
    pub zero_point: i8,
    act_min: i8,
    act_max: i8,
}

impl RequantParams {
    pub fn new(
        multiplier: i32,
        right_shift: u8,
        zero_point: i8,
        act_min: i8,
        act_max: i8,
    ) -> Result<Self, ConvError> {
        if right_shift > 31 {
            return Err(ConvError::InvalidRightShift(right_shift));
        }
        if act_min > act_max {
            return Err(ConvError::InvalidClamp {
                min: act_min,
                max: act_max,
            });
        }
        Ok(Self {
            multiplier,
            right_shift,
            zero_point,
            act_min,
            act_max,
        })
    }

    pub const fn right_shift(self) -> u8 {
        self.right_shift
    }

    pub const fn act_min(self) -> i8 {
        self.act_min
    }

    pub const fn act_max(self) -> i8 {
        self.act_max
    }
}

/// Active kernel backend label for the current build target.
pub const fn active_backend() -> &'static str {
    if cfg!(all(target_arch = "arm", feature = "neon")) {
        "armv7-neon"
    } else {
        "scalar-ref"
    }
}

/// Exact scalar reference for ARMv7-A `VQRDMULH.S32`:
/// `sat_i32((2 * a * b + (1 << 31)) >> 32)`.
#[inline]
pub fn vqrdmulh_s32_scalar(a: i32, b: i32) -> i32 {
    if a == i32::MIN && b == i32::MIN {
        return i32::MAX;
    }
    let prod = i64::from(a) * i64::from(b);
    let rounded = prod + (1_i64 << 30);
    (rounded >> 31) as i32
}

/// Exact scalar reference for ARMv7-A `VRSHL.S32` with negative shift `-right_shift` (`0..=31`).
#[inline]
pub fn vrshr_s32_scalar(x: i32, right_shift: u8) -> i32 {
    debug_assert!(
        right_shift <= 31,
        "right_shift {right_shift} must be in 0..=31"
    );
    if right_shift == 0 {
        return x;
    }
    let rounded = i64::from(x) + (1_i64 << (right_shift - 1));
    (rounded >> right_shift) as i32
}

/// Scalar reference requantization from `i32` accumulators to clamped `i8`.
pub fn requantize_scalar(
    input: &[i32],
    params: RequantParams,
    out: &mut [i8],
) -> Result<(), ConvError> {
    if input.len() != out.len() {
        return Err(ConvError::InvalidShape(format!(
            "requantize len mismatch: in={} out={}",
            input.len(),
            out.len()
        )));
    }
    for (&acc, dst) in input.iter().zip(out.iter_mut()) {
        let scaled = vqrdmulh_s32_scalar(acc, params.multiplier);
        let shifted = vrshr_s32_scalar(scaled, params.right_shift);
        let with_zp = shifted.saturating_add(i32::from(params.zero_point));
        *dst = with_zp.clamp(i32::from(params.act_min), i32::from(params.act_max)) as i8;
    }
    Ok(())
}

/// Dispatched requantization (ARMv7-A NEON `vqrdmulh.s32`/`vrshl.s32` when compiled for NEON).
pub fn requantize(input: &[i32], params: RequantParams, out: &mut [i8]) -> Result<(), ConvError> {
    if input.len() != out.len() {
        return Err(ConvError::InvalidShape(format!(
            "requantize len mismatch: in={} out={}",
            input.len(),
            out.len()
        )));
    }
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    {
        let chunks = input.len() / 8;
        let vec_len = chunks * 8;
        if chunks > 0 {
            // SAFETY: `input` and `out` both have at least `chunks * 8` elements; `right_shift <= 31`
            // and `act_min <= act_max` are guaranteed by `RequantParams::new`.
            unsafe {
                requantize_x8_neon(input.as_ptr(), out.as_mut_ptr(), chunks, params);
            }
        }
        if vec_len < input.len() {
            requantize_scalar(&input[vec_len..], params, &mut out[vec_len..])?;
        }
        Ok(())
    }
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    {
        requantize_scalar(input, params, out)
    }
}

fn validate_dw_row(
    rows: [&[i8]; 3],
    k9x8: &[i8],
    bias8: &[i32],
    out8: &[i32],
    width: usize,
) -> Result<(), ConvError> {
    let need_row = width
        .checked_add(2)
        .and_then(|w| w.checked_mul(8))
        .ok_or_else(|| ConvError::InvalidShape(format!("dwconv width {width} overflows usize")))?;
    let need_out = width
        .checked_mul(8)
        .ok_or_else(|| ConvError::InvalidShape(format!("dwconv width {width} overflows usize")))?;
    for (idx, r) in rows.iter().enumerate() {
        if r.len() < need_row {
            return Err(ConvError::InvalidShape(format!(
                "dwconv row {idx} len {} < required {need_row}",
                r.len()
            )));
        }
    }
    if k9x8.len() != 72 {
        return Err(ConvError::InvalidShape(format!(
            "dwconv k9x8 len {} != 72",
            k9x8.len()
        )));
    }
    if bias8.len() != 8 {
        return Err(ConvError::InvalidShape(format!(
            "dwconv bias8 len {} != 8",
            bias8.len()
        )));
    }
    if out8.len() != need_out {
        return Err(ConvError::InvalidShape(format!(
            "dwconv out8 len {} != {need_out}",
            out8.len()
        )));
    }
    Ok(())
}

/// Scalar `i32`-accumulated reference for one CHW8 3x3 depthwise conv output row.
///
/// Accumulates directly in `i32` (never via `i16`) so any `i16` overflow in the NEON `4+4+1`
/// path would immediately fail parity.
pub fn dwconv3x3_chw8_row_scalar(
    rows: [&[i8]; 3],
    k9x8: &Q7Weights,
    bias8: &[i32],
    out8: &mut [i32],
    width: usize,
) -> Result<(), ConvError> {
    dwconv3x3_chw8_row_scalar_raw(rows, k9x8.as_slice(), bias8, out8, width)
}

fn dwconv3x3_chw8_row_scalar_raw(
    rows: [&[i8]; 3],
    k9x8: &[i8],
    bias8: &[i32],
    out8: &mut [i32],
    width: usize,
) -> Result<(), ConvError> {
    validate_dw_row(rows, k9x8, bias8, out8, width)?;
    for x in 0..width {
        for c in 0..8 {
            let mut acc = bias8[c];
            for (ky, row) in rows.iter().enumerate() {
                for kx in 0..3 {
                    let a = i32::from(row[(x + kx) * 8 + c]);
                    let w = i32::from(k9x8[(ky * 3 + kx) * 8 + c]);
                    acc = acc.wrapping_add(a * w);
                }
            }
            out8[x * 8 + c] = acc;
        }
    }
    Ok(())
}

/// Dispatched CHW8 3x3 depthwise conv row (`4+4+1` `vmull.s8`/`vmlal.s8`/`vaddw.s16` on NEON).
pub fn dwconv3x3_chw8_row(
    rows: [&[i8]; 3],
    k9x8: &Q7Weights,
    bias8: &[i32],
    out8: &mut [i32],
    width: usize,
) -> Result<(), ConvError> {
    dwconv3x3_chw8_row_dispatch_raw(rows, k9x8.as_slice(), bias8, out8, width)
}

fn dwconv3x3_chw8_row_dispatch_raw(
    rows: [&[i8]; 3],
    k9x8: &[i8],
    bias8: &[i32],
    out8: &mut [i32],
    width: usize,
) -> Result<(), ConvError> {
    validate_dw_row(rows, k9x8, bias8, out8, width)?;
    if width == 0 {
        return Ok(());
    }
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    {
        // SAFETY: `validate_dw_row` verified all buffer lengths and `width > 0`; callers only
        // pass slices sourced from `Q7Weights` (`[-63, +63]`).
        unsafe {
            dwconv3x3_chw8_row_neon(
                rows[0].as_ptr(),
                rows[1].as_ptr(),
                rows[2].as_ptr(),
                k9x8.as_ptr(),
                bias8.as_ptr(),
                out8.as_mut_ptr(),
                width,
            );
        }
        Ok(())
    }
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    {
        dwconv3x3_chw8_row_scalar_raw(rows, k9x8, bias8, out8, width)
    }
}

fn validate_pw_4xk(
    act: &[i8],
    w_packed: &[i8],
    bias: &[i32],
    out: &[i32],
) -> Result<usize, ConvError> {
    let k = act.len();
    if k == 0 || !k.is_multiple_of(32) {
        return Err(ConvError::InvalidShape(format!(
            "pwconv K={k} must be a non-zero multiple of 32"
        )));
    }
    let need_w = k
        .checked_mul(4)
        .ok_or_else(|| ConvError::InvalidShape(format!("pwconv K={k} overflows usize")))?;
    if w_packed.len() != need_w {
        return Err(ConvError::InvalidShape(format!(
            "pwconv w_packed len {} != {need_w}",
            w_packed.len()
        )));
    }
    if bias.len() != 4 || out.len() != 4 {
        return Err(ConvError::InvalidShape(format!(
            "pwconv bias/out must have len 4 (got {}/{})",
            bias.len(),
            out.len()
        )));
    }
    Ok(k / 32)
}

/// Scalar `i32`-accumulated reference for the packed `4 x K` (`K % 32 == 0`) PWConv 1x1 tile.
/// `w_packed` layout: `[K/32][4][32]` (4-output x 32-input-step tile).
pub fn pwconv1x1_gemv_4xk_scalar(
    act: &[i8],
    w_packed: &Q7Weights,
    bias: &[i32],
    out: &mut [i32],
) -> Result<(), ConvError> {
    pwconv1x1_gemv_4xk_scalar_raw(act, w_packed.as_slice(), bias, out)
}

fn pwconv1x1_gemv_4xk_scalar_raw(
    act: &[i8],
    w_packed: &[i8],
    bias: &[i32],
    out: &mut [i32],
) -> Result<(), ConvError> {
    let blocks = validate_pw_4xk(act, w_packed, bias, out)?;
    for oc in 0..4 {
        let mut acc = 0_i32;
        for blk in 0..blocks {
            let a_base = blk * 32;
            let w_base = blk * 128 + oc * 32;
            for i in 0..32 {
                acc =
                    acc.wrapping_add(i32::from(act[a_base + i]) * i32::from(w_packed[w_base + i]));
            }
        }
        out[oc] = acc.wrapping_add(bias[oc]);
    }
    Ok(())
}

/// Dispatched packed `4 x K` PWConv 1x1 tile (`vmull.s8` + 3x `vmlal.s8` + `vpadal.s16` on NEON).
pub fn pwconv1x1_gemv_4xk(
    act: &[i8],
    w_packed: &Q7Weights,
    bias: &[i32],
    out: &mut [i32],
) -> Result<(), ConvError> {
    pwconv1x1_gemv_4xk_dispatch_raw(act, w_packed.as_slice(), bias, out)
}

fn pwconv1x1_gemv_4xk_dispatch_raw(
    act: &[i8],
    w_packed: &[i8],
    bias: &[i32],
    out: &mut [i32],
) -> Result<(), ConvError> {
    let blocks = validate_pw_4xk(act, w_packed, bias, out)?;
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    {
        // SAFETY: `validate_pw_4xk` verified `blocks > 0` and all buffer lengths; `w_packed`
        // originates from `Q7Weights` (`[-63, +63]`).
        unsafe {
            pwconv1x1_gemv_4xk_neon(
                act.as_ptr(),
                w_packed.as_ptr(),
                bias.as_ptr(),
                out.as_mut_ptr(),
                blocks,
            );
        }
        Ok(())
    }
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    {
        let _ = blocks;
        pwconv1x1_gemv_4xk_scalar_raw(act, w_packed, bias, out)
    }
}

/// Packs row-major `[C_out][C_in]` `Q7Weights` into `[C_out/4][C_in/32][4][32]` tiles.
pub fn pack_pw_weights(
    weights: &Q7Weights,
    c_out: usize,
    c_in: usize,
) -> Result<Q7Weights, ConvError> {
    if c_out == 0 || !c_out.is_multiple_of(4) || c_in == 0 || !c_in.is_multiple_of(32) {
        return Err(ConvError::InvalidShape(format!(
            "pack_pw_weights requires c_out%4==0, c_in%32==0 (got {c_out}x{c_in})"
        )));
    }
    let need_w = c_out.checked_mul(c_in).ok_or_else(|| {
        ConvError::InvalidShape(format!("pack_pw_weights {c_out}x{c_in} overflows usize"))
    })?;
    if weights.len() != need_w {
        return Err(ConvError::InvalidShape(format!(
            "pack_pw_weights len {} != {need_w}",
            weights.len()
        )));
    }
    let src = weights.as_slice();
    let mut packed = vec![0_i8; src.len()];
    let k_blocks = c_in / 32;
    for og in 0..(c_out / 4) {
        for blk in 0..k_blocks {
            for r in 0..4 {
                let oc = og * 4 + r;
                let dst_off = og * (c_in * 4) + blk * 128 + r * 32;
                let src_off = oc * c_in + blk * 32;
                packed[dst_off..dst_off + 32].copy_from_slice(&src[src_off..src_off + 32]);
            }
        }
    }
    Ok(Q7Weights(packed))
}

/// Dimensions and parameters for a full `PersonHead-Nano` depthwise-separable `q7x8` block
/// (NHWC input `[H, W, C_in]`, pad=1 zero-padded DWConv 3x3 -> requant -> PWConv 1x1 -> requant).
pub struct DsConvBlock<'a> {
    pub height: usize,
    pub width: usize,
    pub c_in: usize,
    pub c_out: usize,
    /// `[C_in / 8][9][8]` CHW8 depthwise weights.
    pub dw_weights: &'a Q7Weights,
    pub dw_bias: &'a [i32],
    pub dw_requant: RequantParams,
    /// `[C_out / 4][C_in / 32][4][32]` packed pointwise weights.
    pub pw_weights_packed: &'a Q7Weights,
    pub pw_bias: &'a [i32],
    pub pw_requant: RequantParams,
}

/// Intermediate and final tensors produced by [`run_dsconv_block`] / [`run_dsconv_block_scalar`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DsConvOutput {
    pub dw_acc_i32: Vec<i32>,
    pub dw_act_i8: Vec<i8>,
    pub pw_acc_i32: Vec<i32>,
    pub pw_act_i8: Vec<i8>,
}

pub fn run_dsconv_block_scalar(
    block: &DsConvBlock<'_>,
    input_nhwc: &[i8],
) -> Result<DsConvOutput, ConvError> {
    run_dsconv_inner(block, input_nhwc, false)
}

pub fn run_dsconv_block(
    block: &DsConvBlock<'_>,
    input_nhwc: &[i8],
) -> Result<DsConvOutput, ConvError> {
    run_dsconv_inner(block, input_nhwc, true)
}

fn run_dsconv_inner(
    block: &DsConvBlock<'_>,
    input_nhwc: &[i8],
    use_dispatch: bool,
) -> Result<DsConvOutput, ConvError> {
    let (h, w, ci, co) = (block.height, block.width, block.c_in, block.c_out);
    if h == 0 || w == 0 || ci == 0 || !ci.is_multiple_of(32) || co == 0 || !co.is_multiple_of(4) {
        return Err(ConvError::InvalidShape(format!(
            "invalid DsConvBlock dims h={h} w={w} ci={ci} co={co}"
        )));
    }
    let overflow = || {
        ConvError::InvalidShape(format!(
            "DsConvBlock dims overflow usize: h={h} w={w} ci={ci} co={co}"
        ))
    };
    let hw = h.checked_mul(w).ok_or_else(overflow)?;
    let in_len = hw.checked_mul(ci).ok_or_else(overflow)?;
    let out_len = hw.checked_mul(co).ok_or_else(overflow)?;
    let dw_w_len = (ci / 8).checked_mul(72).ok_or_else(overflow)?;
    let pw_w_len = co.checked_mul(ci).ok_or_else(overflow)?;
    let pad_row_len = w
        .checked_add(2)
        .and_then(|n| n.checked_mul(8))
        .ok_or_else(overflow)?;
    let row_out_len = w.checked_mul(8).ok_or_else(overflow)?;
    if input_nhwc.len() != in_len
        || block.dw_weights.len() != dw_w_len
        || block.dw_bias.len() != ci
        || block.pw_weights_packed.len() != pw_w_len
        || block.pw_bias.len() != co
    {
        return Err(ConvError::InvalidShape(
            "DsConvBlock buffer length mismatch".to_owned(),
        ));
    }

    let mut dw_acc_i32 = vec![0_i32; in_len];
    let mut r0 = vec![0_i8; pad_row_len];
    let mut r1 = vec![0_i8; pad_row_len];
    let mut r2 = vec![0_i8; pad_row_len];
    let mut row_out = vec![0_i32; row_out_len];

    let fill_row = |dst: &mut [i8], y_opt: Option<usize>, c0: usize| {
        dst.fill(0);
        if let Some(y) = y_opt {
            for x in 0..w {
                let src = (y * w + x) * ci + c0;
                let d = (x + 1) * 8;
                dst[d..d + 8].copy_from_slice(&input_nhwc[src..src + 8]);
            }
        }
    };

    for cg in 0..(ci / 8) {
        let c0 = cg * 8;
        let k_slice = &block.dw_weights.as_slice()[cg * 72..(cg + 1) * 72];
        let b_slice = &block.dw_bias[c0..c0 + 8];
        for y in 0..h {
            fill_row(&mut r0, y.checked_sub(1), c0);
            fill_row(&mut r1, Some(y), c0);
            fill_row(&mut r2, (y + 1 < h).then_some(y + 1), c0);
            if use_dispatch {
                dwconv3x3_chw8_row_dispatch_raw(
                    [&r0, &r1, &r2],
                    k_slice,
                    b_slice,
                    &mut row_out,
                    w,
                )?;
            } else {
                dwconv3x3_chw8_row_scalar_raw([&r0, &r1, &r2], k_slice, b_slice, &mut row_out, w)?;
            }
            for x in 0..w {
                let dst = (y * w + x) * ci + c0;
                dw_acc_i32[dst..dst + 8].copy_from_slice(&row_out[x * 8..(x + 1) * 8]);
            }
        }
    }

    let mut dw_act_i8 = vec![0_i8; dw_acc_i32.len()];
    if use_dispatch {
        requantize(&dw_acc_i32, block.dw_requant, &mut dw_act_i8)?;
    } else {
        requantize_scalar(&dw_acc_i32, block.dw_requant, &mut dw_act_i8)?;
    }

    let mut pw_acc_i32 = vec![0_i32; out_len];
    let pw_w = block.pw_weights_packed.as_slice();
    for px in 0..hw {
        let act = &dw_act_i8[px * ci..(px + 1) * ci];
        for og in 0..(co / 4) {
            let w_tile = &pw_w[og * ci * 4..(og + 1) * ci * 4];
            let b_tile = &block.pw_bias[og * 4..(og + 1) * 4];
            let o_tile = &mut pw_acc_i32[px * co + og * 4..px * co + (og + 1) * 4];
            if use_dispatch {
                pwconv1x1_gemv_4xk_dispatch_raw(act, w_tile, b_tile, o_tile)?;
            } else {
                pwconv1x1_gemv_4xk_scalar_raw(act, w_tile, b_tile, o_tile)?;
            }
        }
    }

    let mut pw_act_i8 = vec![0_i8; pw_acc_i32.len()];
    if use_dispatch {
        requantize(&pw_acc_i32, block.pw_requant, &mut pw_act_i8)?;
    } else {
        requantize_scalar(&pw_acc_i32, block.pw_requant, &mut pw_act_i8)?;
    }

    Ok(DsConvOutput {
        dw_acc_i32,
        dw_act_i8,
        pw_acc_i32,
        pw_act_i8,
    })
}

#[cfg(all(target_arch = "arm", feature = "neon"))]
#[inline(never)]
unsafe fn dwconv3x3_chw8_row_neon(
    mut r0: *const i8,
    mut r1: *const i8,
    mut r2: *const i8,
    mut k9x8: *const i8,
    bias8: *const i32,
    mut out8: *mut i32,
    mut width: usize,
) {
    // Register map (qN = {d(2N), d(2N+1)}):
    //   d0..d8   (q0..q4): w0..w8 (9 x int8x8_t)
    //   q5, q6   (d10..d13): blo, bhi (int32x4_t)
    //   d14..d16 (q7, q8): 3 loaded row taps (int8x8_t)
    //   q9       (d18, d19): sA (int16x8_t, taps 0..3)
    //   q10      (d20, d21): sB (int16x8_t, taps 4..7)
    //   q11      (d22, d23): sC (int16x8_t, tap 8)
    //   q12, q13 (d24..d27): lo, hi (int32x4_t)
    // Note: clobber d0..d15 explicitly (not q0..q7) so LLVM emits `vpush`/`vpop` for AAPCS-VFP
    // callee-saved d8..d15 even when the base target spec is vfpv3-d16. d16..d31 are caller-saved.
    unsafe {
        core::arch::asm!(
            ".fpu neon-vfpv4",
            "vld1.8 {{d0, d1, d2, d3}}, [{k}]!",
            "vld1.8 {{d4, d5, d6, d7}}, [{k}]!",
            "vld1.8 {{d8}}, [{k}]",
            "vld1.32 {{d10, d11, d12, d13}}, [{bias}]",
            "2:",
            "vld1.8 {{d14, d15, d16}}, [{r0}]",
            "vmull.s8 q9, d14, d0",
            "vmlal.s8 q9, d15, d1",
            "vmlal.s8 q9, d16, d2",
            "vld1.8 {{d14, d15, d16}}, [{r1}]",
            "vmlal.s8 q9, d14, d3",
            "vmull.s8 q10, d15, d4",
            "vmlal.s8 q10, d16, d5",
            "vld1.8 {{d14, d15, d16}}, [{r2}]",
            "vmlal.s8 q10, d14, d6",
            "vmlal.s8 q10, d15, d7",
            "vmull.s8 q11, d16, d8",
            "vaddw.s16 q12, q5, d18",
            "vaddw.s16 q12, q12, d20",
            "vaddw.s16 q12, q12, d22",
            "vaddw.s16 q13, q6, d19",
            "vaddw.s16 q13, q13, d21",
            "vaddw.s16 q13, q13, d23",
            "vst1.32 {{d24, d25, d26, d27}}, [{out}]!",
            "add {r0}, {r0}, #8",
            "add {r1}, {r1}, #8",
            "add {r2}, {r2}, #8",
            "subs {w}, {w}, #1",
            "bne 2b",
            r0 = inout(reg) r0,
            r1 = inout(reg) r1,
            r2 = inout(reg) r2,
            k = inout(reg) k9x8,
            bias = in(reg) bias8,
            out = inout(reg) out8,
            w = inout(reg) width,
            out("d0") _, out("d1") _, out("d2") _, out("d3") _,
            out("d4") _, out("d5") _, out("d6") _, out("d7") _,
            out("d8") _, out("d9") _, out("d10") _, out("d11") _,
            out("d12") _, out("d13") _, out("d14") _, out("d15") _,
            out("q8") _, out("q9") _, out("q10") _, out("q11") _,
            out("q12") _, out("q13") _,
            options(nostack),
        );
    }
    let _ = (r0, r1, r2, k9x8, out8, width);
}

#[cfg(all(target_arch = "arm", feature = "neon"))]
#[inline(never)]
unsafe fn pwconv1x1_gemv_4xk_neon(
    mut act: *const i8,
    mut w_packed: *const i8,
    bias: *const i32,
    out: *mut i32,
    mut blocks: usize,
) {
    // Register map:
    //   q0..q3   (d0..d7):   acc0..acc3 (int32x4_t)
    //   q4, q5   (d8..d11):  a0..a3 (4 x int8x8_t = 32 activations)
    //   q6, q7   (d12..d15): w0..w3 (4 x int8x8_t = 32 weights for current row)
    //   q8       (d16, d17): s (int16x8_t 4-way accumulator)
    //   q9, q10  (d18..d21): horizontal reduce + bias
    unsafe {
        core::arch::asm!(
            ".fpu neon-vfpv4",
            "vmov.i32 q0, #0",
            "vmov.i32 q1, #0",
            "vmov.i32 q2, #0",
            "vmov.i32 q3, #0",
            "2:",
            "vld1.8 {{d8, d9, d10, d11}}, [{act}]!",
            // Row 0
            "vld1.8 {{d12, d13, d14, d15}}, [{wp}]!",
            "vmull.s8 q8, d8, d12",
            "vmlal.s8 q8, d9, d13",
            "vmlal.s8 q8, d10, d14",
            "vmlal.s8 q8, d11, d15",
            "vpadal.s16 q0, q8",
            // Row 1
            "vld1.8 {{d12, d13, d14, d15}}, [{wp}]!",
            "vmull.s8 q8, d8, d12",
            "vmlal.s8 q8, d9, d13",
            "vmlal.s8 q8, d10, d14",
            "vmlal.s8 q8, d11, d15",
            "vpadal.s16 q1, q8",
            // Row 2
            "vld1.8 {{d12, d13, d14, d15}}, [{wp}]!",
            "vmull.s8 q8, d8, d12",
            "vmlal.s8 q8, d9, d13",
            "vmlal.s8 q8, d10, d14",
            "vmlal.s8 q8, d11, d15",
            "vpadal.s16 q2, q8",
            // Row 3
            "vld1.8 {{d12, d13, d14, d15}}, [{wp}]!",
            "vmull.s8 q8, d8, d12",
            "vmlal.s8 q8, d9, d13",
            "vmlal.s8 q8, d10, d14",
            "vmlal.s8 q8, d11, d15",
            "vpadal.s16 q3, q8",
            "subs {blk}, {blk}, #1",
            "bne 2b",
            // Horizontal reduce 4 x int32x4_t -> q9 (int32x4_t) + bias
            "vpadd.i32 d16, d0, d1",
            "vpadd.i32 d17, d2, d3",
            "vpadd.i32 d18, d16, d17",
            "vpadd.i32 d16, d4, d5",
            "vpadd.i32 d17, d6, d7",
            "vpadd.i32 d19, d16, d17",
            "vld1.32 {{d20, d21}}, [{bias}]",
            "vadd.i32 q9, q9, q10",
            "vst1.32 {{d18, d19}}, [{out}]",
            act = inout(reg) act,
            wp = inout(reg) w_packed,
            bias = in(reg) bias,
            out = in(reg) out,
            blk = inout(reg) blocks,
            out("d0") _, out("d1") _, out("d2") _, out("d3") _,
            out("d4") _, out("d5") _, out("d6") _, out("d7") _,
            out("d8") _, out("d9") _, out("d10") _, out("d11") _,
            out("d12") _, out("d13") _, out("d14") _, out("d15") _,
            out("q8") _, out("q9") _, out("q10") _,
            options(nostack),
        );
    }
    let _ = (act, w_packed, blocks);
}

#[cfg(all(target_arch = "arm", feature = "neon"))]
#[inline(never)]
unsafe fn requantize_x8_neon(
    mut input: *const i32,
    mut out: *mut i8,
    mut chunks: usize,
    params: RequantParams,
) {
    let mult = params.multiplier;
    let neg_shift = -i32::from(params.right_shift);
    let zp = i32::from(params.zero_point);
    let amin = i32::from(params.act_min);
    let amax = i32::from(params.act_max);
    // Register map:
    //   q0, q1 (d0..d3): 8 x int32_t input/working
    //   q2:              multiplier (int32x4_t)
    //   q3:              -right_shift (int32x4_t)
    //   q4:              zero_point (int32x4_t)
    //   q5 (d10, d11):   act_min (d10), act_max (d11) (int8x8_t)
    //   q6 (d12, d13):   narrowed int16x8_t -> d12 int8x8_t
    unsafe {
        core::arch::asm!(
            ".fpu neon-vfpv4",
            "vdup.32 q2, {mult}",
            "vdup.32 q3, {sh}",
            "vdup.32 q4, {zp}",
            "vdup.8 d10, {amin}",
            "vdup.8 d11, {amax}",
            "2:",
            "vld1.32 {{d0, d1, d2, d3}}, [{inp}]!",
            "vqrdmulh.s32 q0, q0, q2",
            "vqrdmulh.s32 q1, q1, q2",
            "vrshl.s32 q0, q0, q3",
            "vrshl.s32 q1, q1, q3",
            "vqadd.s32 q0, q0, q4",
            "vqadd.s32 q1, q1, q4",
            "vqmovn.s32 d12, q0",
            "vqmovn.s32 d13, q1",
            "vqmovn.s16 d12, q6",
            "vmax.s8 d12, d12, d10",
            "vmin.s8 d12, d12, d11",
            "vst1.8 {{d12}}, [{out}]!",
            "subs {n}, {n}, #1",
            "bne 2b",
            inp = inout(reg) input,
            out = inout(reg) out,
            n = inout(reg) chunks,
            mult = in(reg) mult,
            sh = in(reg) neg_shift,
            zp = in(reg) zp,
            amin = in(reg) amin,
            amax = in(reg) amax,
            out("d0") _, out("d1") _, out("d2") _, out("d3") _,
            out("d4") _, out("d5") _, out("d6") _, out("d7") _,
            out("d8") _, out("d9") _, out("d10") _, out("d11") _,
            out("d12") _, out("d13") _,
            options(nostack),
        );
    }
    let _ = (input, out, chunks);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q7_weights_reject_overflow_prone_values() {
        for bad in [-128, -64, 64, 127] {
            assert_eq!(
                Q7Weights::try_from_slice(&[0, 63, bad, -63]),
                Err(ConvError::WeightOutOfQ7Range {
                    index: 2,
                    value: bad
                })
            );
        }
        assert!(Q7Weights::try_from_slice(&[-63, -1, 0, 1, 63]).is_ok());
        assert!(RequantParams::new(1, 32, 0, -128, 127).is_err());
        assert!(RequantParams::new(1, 4, 0, 10, 9).is_err());
    }

    #[test]
    fn requantize_extremal_and_rounding_ties_match_scalar() {
        let inputs: Vec<i32> = vec![
            i32::MIN,
            i32::MIN + 1,
            -1_073_741_824,
            -65_536,
            -32_768,
            -256,
            -129,
            -128,
            -127,
            -64,
            -3,
            -2,
            -1,
            0,
            1,
            2,
            3,
            64,
            127,
            128,
            129,
            256,
            32_767,
            65_535,
            1_073_741_824,
            i32::MAX - 1,
            i32::MAX,
            // Non-multiple-of-8 tail (29 elems) + exact tie points.
            -(1 << 14),
            1 << 14,
        ];
        for mult in [i32::MIN, -1, 0, 1, 1 << 30, 1_500_000_001, i32::MAX] {
            for shift in [0, 1, 7, 15, 31] {
                for (zp, amin, amax) in [
                    (-128, -128, 127),
                    (0, -128, 127),
                    (127, 0, 127),
                    (-5, -64, 63),
                ] {
                    let p = RequantParams::new(mult, shift, zp, amin, amax).unwrap();
                    let mut ref_out = vec![0_i8; inputs.len()];
                    let mut got_out = vec![0_i8; inputs.len()];
                    requantize_scalar(&inputs, p, &mut ref_out).unwrap();
                    requantize(&inputs, p, &mut got_out).unwrap();
                    assert_eq!(
                        got_out, ref_out,
                        "mismatch for mult={mult} shift={shift} zp={zp} [{amin},{amax}]"
                    );
                }
            }
        }
    }

    #[test]
    fn dw_and_pw_extremal_4way_i16_boundary_exact() {
        // (-128) * (-63) = +8064; 4-way sum = +32256 (511 below i16::MAX).
        let width = 5;
        let row = vec![-128_i8; (width + 2) * 8];
        let k = Q7Weights::try_from_slice(&[-63_i8; 72]).unwrap();
        let bias = [10_i32; 8];
        let mut ref_out = vec![0_i32; width * 8];
        let mut got_out = vec![0_i32; width * 8];
        dwconv3x3_chw8_row_scalar([&row, &row, &row], &k, &bias, &mut ref_out, width).unwrap();
        dwconv3x3_chw8_row([&row, &row, &row], &k, &bias, &mut got_out, width).unwrap();
        assert_eq!(got_out, ref_out);
        assert!(got_out.iter().all(|&v| v == 9 * 8064 + 10));

        let act = vec![-128_i8; 128];
        let wp = Q7Weights::try_from_slice(&[-63_i8; 128 * 4]).unwrap();
        let pb = [0, 1, -1, 100];
        let mut pr = [0_i32; 4];
        let mut pg = [0_i32; 4];
        pwconv1x1_gemv_4xk_scalar(&act, &wp, &pb, &mut pr).unwrap();
        pwconv1x1_gemv_4xk(&act, &wp, &pb, &mut pg).unwrap();
        assert_eq!(pg, pr);
        assert_eq!(pg[0], 128 * 8064);
    }

    #[test]
    fn shape_validation_rejects_overflowing_dimensions() {
        let row = [0_i8; 16];
        let k = Q7Weights::try_from_slice(&[0_i8; 72]).unwrap();
        let bias = [0_i32; 8];
        for bad_w in [1usize << (usize::BITS - 3), usize::MAX - 1, usize::MAX] {
            assert!(
                matches!(
                    dwconv3x3_chw8_row([&row, &row, &row], &k, &bias, &mut [], bad_w),
                    Err(ConvError::InvalidShape(_))
                ),
                "dwconv3x3_chw8_row accepted overflowing width={bad_w:#x}"
            );
            assert!(
                matches!(
                    dwconv3x3_chw8_row_scalar([&row, &row, &row], &k, &bias, &mut [], bad_w),
                    Err(ConvError::InvalidShape(_))
                ),
                "dwconv3x3_chw8_row_scalar accepted overflowing width={bad_w:#x}"
            );
        }

        let empty_w = Q7Weights::try_from_slice(&[]).unwrap();
        for (co, ci) in [
            (1usize << (usize::BITS - 5), 32),
            (4, 1usize << (usize::BITS - 2)),
        ] {
            assert!(matches!(
                pack_pw_weights(&empty_w, co, ci),
                Err(ConvError::InvalidShape(_))
            ));
        }

        let rq = RequantParams::new(1 << 30, 0, 0, -128, 127).unwrap();
        let dw_w = Q7Weights::try_from_slice(&[0_i8; 4 * 72]).unwrap();
        let dw_b = [0_i32; 32];
        let pw_w = Q7Weights::try_from_slice(&[0_i8; 4 * 32]).unwrap();
        let pw_b = [0_i32; 4];
        for (h, w, ci, co) in [
            (1, 1usize << (usize::BITS - 5), 32, 4),
            (usize::MAX, 1, 32, 4),
            (1, 1, 32, 1usize << (usize::BITS - 2)),
            (1, 1, 1usize << (usize::BITS - 2), 4),
        ] {
            let block = DsConvBlock {
                height: h,
                width: w,
                c_in: ci,
                c_out: co,
                dw_weights: &dw_w,
                dw_bias: &dw_b,
                dw_requant: rq,
                pw_weights_packed: &pw_w,
                pw_bias: &pw_b,
                pw_requant: rq,
            };
            assert!(matches!(
                run_dsconv_block(&block, &[]),
                Err(ConvError::InvalidShape(_))
            ));
        }
    }
}
