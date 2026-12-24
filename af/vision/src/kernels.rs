//! Zero-allocation, integer-only `q7x8` fused-requantization kernels for
//! `PersonHead-Nano` (pure-Rust scalar `i32` reference + strict ARMv7-A
//! Cortex-A7 NEON `core::arch::asm!` fast path).
//!
//! # Overflow proof
//! - Weights are symmetric `s7` in `[-63, +63]` (`Q7_MIN..=Q7_MAX`).
//! - Activations are full `s8` in `[-128, +127]`.
//! - Single product: `|(-128) * (±63)| = 8064`.
//! - 4-way `i16` accumulator (`vmull.s8` + 3x `vmlal.s8`): `4 * 8064 = 32256`,
//!   strictly inside `[-32768, +32767]` (`511` counts headroom).
//! - `i32` accumulator: [`crate::person_head::PersonHeadWeights::validate`]
//!   proves `|bias[oc]| + 128 * 63 * fan_in <= i32::MAX` for every channel.
//! - Residual / FPN add (`base + 2 * delta` clamped to `[-128, 127]`):
//!   `sat(sat(base + delta) + delta) == sat(base + 2 * delta)` for all
//!   `base, delta: i8` because both additions share the sign of `delta`.

use crate::person_head::QConvParams;

pub const Q7_MIN: i8 = -63;
pub const Q7_MAX: i8 = 63;
pub const SHIFT_MIN: i8 = -31;
pub const SHIFT_MAX: i8 = 15;

/// Exact scalar reference for ARMv7-A `VQRDMULH.S32`:
/// `sat_i32((2 * a * b + (1 << 31)) >> 32)`.
#[inline]
pub const fn vqrdmulh_s32(a: i32, b: i32) -> i32 {
    if a == i32::MIN && b == i32::MIN {
        return i32::MAX;
    }
    let prod = (a as i64) * (b as i64);
    ((prod + (1_i64 << 30)) >> 31) as i32
}

/// Exact scalar reference for ARMv7-A `VQRSHL.S32` with `shift` in `[-31, 15]`.
/// Negative `shift` performs rounding right shift (ties toward `+inf`);
/// positive `shift` performs saturating left shift.
#[inline]
pub const fn vqrshl_s32(x: i32, shift: i8) -> i32 {
    debug_assert!(shift >= SHIFT_MIN && shift <= SHIFT_MAX);
    if shift == 0 {
        x
    } else if shift < 0 {
        let r = (-shift) as u32;
        (((x as i64) + (1_i64 << (r - 1))) >> r) as i32
    } else {
        let s = (x as i64) << (shift as u32);
        if s > i32::MAX as i64 {
            i32::MAX
        } else if s < i32::MIN as i64 {
            i32::MIN
        } else {
            s as i32
        }
    }
}

/// Exact scalar per-channel requantization to `i8` (`[-128, 127]`).
#[inline]
pub const fn requant_i8(acc: i32, mult: i32, shift: i8, zp_out: i8) -> i8 {
    let scaled = vqrdmulh_s32(acc, mult);
    let shifted = vqrshl_s32(scaled, shift);
    let with_zp = shifted.saturating_add(zp_out as i32);
    if with_zp < -128 {
        -128
    } else if with_zp > 127 {
        127
    } else {
        with_zp as i8
    }
}

/// Dimensions for a 1x1 pointwise convolution over NHWC `[n_pixels, c_in]`.
#[derive(Debug, Clone, Copy)]
pub struct PwShape {
    pub n_pixels: usize,
    pub c_in: usize,
    pub c_out: usize,
}

/// Dimensions for a 3x3 depthwise convolution over NHWC `[h, w, c]`.
#[derive(Debug, Clone, Copy)]
pub struct DwShape {
    pub h: usize,
    pub w: usize,
    pub c: usize,
    pub stride: usize,
    pub pad_val: i8,
}

/// Scalar `i32`-accumulated 1x1 pointwise conv with fused per-channel requant.
/// `params.weights` is packed as `[c_out/4][c_in/K][4][K]` where `K = 32` if
/// `c_in % 32 == 0` else `16`.
pub fn pwconv1x1_scalar(input: &[i8], params: &QConvParams<'_>, shape: PwShape, out: &mut [i8]) {
    let PwShape {
        n_pixels,
        c_in,
        c_out,
    } = shape;
    debug_assert!(c_out.is_multiple_of(4) && (c_in.is_multiple_of(32) || c_in == 16));
    debug_assert_eq!(input.len(), n_pixels * c_in);
    debug_assert_eq!(out.len(), n_pixels * c_out);
    let k = if c_in.is_multiple_of(32) { 32 } else { 16 };
    let blocks = c_in / k;
    let w = params.weights;
    for px in 0..n_pixels {
        let act = &input[px * c_in..(px + 1) * c_in];
        let o_row = &mut out[px * c_out..(px + 1) * c_out];
        for og in 0..(c_out / 4) {
            let w_base = og * c_in * 4;
            for r in 0..4 {
                let oc = og * 4 + r;
                let mut acc = 0_i32;
                for blk in 0..blocks {
                    let ab = blk * k;
                    let wb = w_base + blk * (4 * k) + r * k;
                    for i in 0..k {
                        acc += i32::from(act[ab + i]) * i32::from(w[wb + i]);
                    }
                }
                acc += params.bias[oc];
                o_row[oc] = requant_i8(acc, params.mult[oc], params.shift[oc], params.zp_out);
            }
        }
    }
}

/// Dispatched 1x1 pointwise conv (`2x4xK` ARMv7 NEON when enabled and
/// `n_pixels` is even, else scalar reference).
pub fn pwconv1x1_dispatch(input: &[i8], params: &QConvParams<'_>, shape: PwShape, out: &mut [i8]) {
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    {
        let PwShape {
            n_pixels,
            c_in,
            c_out,
        } = shape;
        if n_pixels > 0
            && n_pixels.is_multiple_of(2)
            && c_out.is_multiple_of(4)
            && (c_in == 16 || (c_in > 0 && c_in.is_multiple_of(32)))
            && (out.as_ptr() as usize).is_multiple_of(4)
        {
            assert_eq!(Some(input.len()), n_pixels.checked_mul(c_in));
            assert_eq!(Some(out.len()), n_pixels.checked_mul(c_out));
            assert_eq!(Some(params.weights.len()), c_in.checked_mul(c_out));
            let pairs = n_pixels / 2;
            let zp = i32::from(params.zp_out);
            for og in 0..(c_out / 4) {
                let oc0 = og * 4;
                let req = PwReq4 {
                    bias: [
                        params.bias[oc0],
                        params.bias[oc0 + 1],
                        params.bias[oc0 + 2],
                        params.bias[oc0 + 3],
                    ],
                    mult: [
                        params.mult[oc0],
                        params.mult[oc0 + 1],
                        params.mult[oc0 + 2],
                        params.mult[oc0 + 3],
                    ],
                    shift: [
                        i32::from(params.shift[oc0]),
                        i32::from(params.shift[oc0 + 1]),
                        i32::from(params.shift[oc0 + 2]),
                        i32::from(params.shift[oc0 + 3]),
                    ],
                    zp: [zp; 4],
                };
                // SAFETY: caller validated `params` (`q7` in `[-63, 63]`, `shift`
                // in `[-31, 15]`, exact slice lengths) and `n_pixels = 2 * pairs > 0`.
                // Each iteration reads `2 * c_in` bytes from `input` and writes
                // 4 bytes at `out[px * c_out + oc0 .. +4]` for `px in 0..n_pixels`.
                unsafe {
                    let w_ptr = params.weights.as_ptr().add(og * c_in * 4);
                    let o_ptr = out.as_mut_ptr().add(oc0);
                    if c_in == 16 {
                        pwconv1x1_2x4x16_neon(input.as_ptr(), w_ptr, &req, o_ptr, c_out, pairs);
                    } else {
                        pwconv1x1_2x4xk_neon(
                            input.as_ptr(),
                            w_ptr,
                            &req,
                            o_ptr,
                            c_in,
                            c_out,
                            pairs,
                        );
                    }
                }
            }
            return;
        }
    }
    pwconv1x1_scalar(input, params, shape, out);
}

/// Scalar `i32`-accumulated 3x3 depthwise conv (`pad=1`, `stride` in `{1, 2}`)
/// with fused per-channel requant. `params.weights` is `[c/8][9][8]`.
pub fn dwconv3x3_scalar(input: &[i8], params: &QConvParams<'_>, shape: DwShape, out: &mut [i8]) {
    let DwShape {
        h,
        w,
        c,
        stride,
        pad_val,
    } = shape;
    let ho = h / stride;
    let wo = w / stride;
    debug_assert!(c.is_multiple_of(8) && (stride == 1 || stride == 2));
    debug_assert_eq!(input.len(), h * w * c);
    debug_assert_eq!(out.len(), ho * wo * c);
    let wt = params.weights;
    for oy in 0..ho {
        for ox in 0..wo {
            for cg in 0..(c / 8) {
                let c0 = cg * 8;
                let kb = cg * 72;
                for lane in 0..8 {
                    let ch = c0 + lane;
                    let mut acc = params.bias[ch];
                    for ky in 0..3_usize {
                        let iy = (oy * stride + ky) as isize - 1;
                        for kx in 0..3_usize {
                            let ix = (ox * stride + kx) as isize - 1;
                            let a = if iy >= 0 && (iy as usize) < h && ix >= 0 && (ix as usize) < w
                            {
                                input[((iy as usize) * w + (ix as usize)) * c + ch]
                            } else {
                                pad_val
                            };
                            acc += i32::from(a) * i32::from(wt[kb + (ky * 3 + kx) * 8 + lane]);
                        }
                    }
                    out[(oy * wo + ox) * c + ch] =
                        requant_i8(acc, params.mult[ch], params.shift[ch], params.zp_out);
                }
            }
        }
    }
}

/// Dispatched 3x3 depthwise conv using a 3-row CHW8 padded scratch buffer
/// (`row_scratch.len() >= 3 * (w + 2) * 8`).
pub fn dwconv3x3_dispatch(
    input: &[i8],
    params: &QConvParams<'_>,
    shape: DwShape,
    row_scratch: &mut [i8],
    out: &mut [i8],
) {
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    {
        let DwShape {
            h,
            w,
            c,
            stride,
            pad_val,
        } = shape;
        if (stride == 1 || stride == 2) && c.is_multiple_of(8) {
            let ho = h / stride;
            let wo = w / stride;
            let rlen_opt = w.checked_add(2).and_then(|v| v.checked_mul(8));
            let need_opt = rlen_opt.and_then(|v| v.checked_mul(3));
            if let (Some(rlen), Some(need)) = (rlen_opt, need_opt) {
                if ho > 0 && wo > 0 && row_scratch.len() >= need {
                    assert_eq!(
                        Some(input.len()),
                        h.checked_mul(w).and_then(|v| v.checked_mul(c))
                    );
                    assert_eq!(
                        Some(out.len()),
                        ho.checked_mul(wo).and_then(|v| v.checked_mul(c))
                    );
                    assert_eq!(Some(params.weights.len()), c.checked_mul(9));
                    let (s0, rest) = row_scratch[..3 * rlen].split_at_mut(rlen);
                    let (s1, s2) = rest.split_at_mut(rlen);
                    let rows = [s0, s1, s2];
                    let zp = i32::from(params.zp_out);
                    let in_step = stride * 8;

                    for cg in 0..(c / 8) {
                        let c0 = cg * 8;
                        let mut req = DwReq8 {
                            bias: [0; 8],
                            mult: [0; 8],
                            shift: [0; 8],
                            zp: [zp; 2],
                        };
                        req.bias.copy_from_slice(&params.bias[c0..c0 + 8]);
                        req.mult.copy_from_slice(&params.mult[c0..c0 + 8]);
                        for i in 0..8 {
                            req.shift[i] = i32::from(params.shift[c0 + i]);
                        }
                        let k_ptr = &params.weights[cg * 72..(cg + 1) * 72];

                        // Pre-fill ring buffer so stride=1 loads each input row once.
                        fill_dw_row(input, shape, c0, -1, rows[0]);
                        fill_dw_row(input, shape, c0, 0, rows[1]);
                        fill_dw_row(input, shape, c0, 1, rows[2]);
                        let mut idx = [0_usize, 1, 2];

                        for oy in 0..ho {
                            if oy > 0 {
                                let base_y = (oy * stride) as isize;
                                if stride == 1 {
                                    let recycle = idx[0];
                                    fill_dw_row(input, shape, c0, base_y + 1, rows[recycle]);
                                    idx = [idx[1], idx[2], recycle];
                                } else {
                                    let keep = idx[2];
                                    let a = idx[0];
                                    let b = idx[1];
                                    fill_dw_row(input, shape, c0, base_y, rows[a]);
                                    fill_dw_row(input, shape, c0, base_y + 1, rows[b]);
                                    idx = [keep, a, b];
                                }
                            }
                            // SAFETY: each row holds `(w + 2) * 8` bytes; for `ox in 0..wo`,
                            // `ox * stride + 2 <= w + 1` so `vld1.8 {d14,d15,d16}` (24 B)
                            // stays strictly in bounds. `out` has `wo * c` bytes per row
                            // and `c0 + 8 <= c`. `k_ptr` has 72 validated `q7` weights.
                            unsafe {
                                let args = DwRowArgs {
                                    r0: rows[idx[0]].as_ptr(),
                                    r1: rows[idx[1]].as_ptr(),
                                    r2: rows[idx[2]].as_ptr(),
                                    k9x8: k_ptr.as_ptr(),
                                    req: &req,
                                    out: out.as_mut_ptr().add(oy * wo * c + c0),
                                    wo,
                                    in_step,
                                    c_stride: c,
                                };
                                dwconv3x3_chw8_row_req_neon(args);
                            }
                        }
                    }
                    let _ = pad_val;
                    return;
                }
            }
        }
    }
    let _ = row_scratch;
    dwconv3x3_scalar(input, params, shape, out);
}

#[cfg(all(target_arch = "arm", feature = "neon"))]
#[inline]
fn fill_dw_row(input: &[i8], shape: DwShape, c0: usize, iy: isize, dst: &mut [i8]) {
    let w = shape.w;
    let c = shape.c;
    if iy < 0 || (iy as usize) >= shape.h {
        dst.fill(shape.pad_val);
        return;
    }
    dst[..8].fill(shape.pad_val);
    let src_row = (iy as usize) * w * c + c0;
    for x in 0..w {
        let s = src_row + x * c;
        let d = (x + 1) * 8;
        dst[d..d + 8].copy_from_slice(&input[s..s + 8]);
    }
    dst[(w + 1) * 8..(w + 2) * 8].fill(shape.pad_val);
}

/// Pack one output row of the `3x3` stride-2 `pad=1` 3-channel stem into
/// `[w_out, 32]` (27 NHWC taps + 5 zero-pad bytes) for `pwconv1x1` (`K = 32`).
pub fn stem_im2col_row(input: &[i8], h: usize, w: usize, oy: usize, col: &mut [i8]) {
    let wo = w / 2;
    debug_assert_eq!(col.len(), wo * 32);
    let row_bytes = w * 3;
    for ox in 0..wo {
        let dst = &mut col[ox * 32..(ox + 1) * 32];
        dst[27..32].fill(0);
        let x_start = ox * 2;
        for ky in 0..3_usize {
            let iy = (oy * 2 + ky) as isize - 1;
            let d_off = ky * 9;
            if iy < 0 || (iy as usize) >= h {
                dst[d_off..d_off + 9].fill(0);
                continue;
            }
            let rbase = (iy as usize) * row_bytes;
            if x_start >= 1 && x_start + 1 < w {
                let s = rbase + (x_start - 1) * 3;
                dst[d_off..d_off + 9].copy_from_slice(&input[s..s + 9]);
            } else {
                for kx in 0..3_usize {
                    let ix = (x_start + kx) as isize - 1;
                    let p = d_off + kx * 3;
                    if ix >= 0 && (ix as usize) < w {
                        let s = rbase + (ix as usize) * 3;
                        dst[p..p + 3].copy_from_slice(&input[s..s + 3]);
                    } else {
                        dst[p..p + 3].fill(0);
                    }
                }
            }
        }
    }
}

/// Scalar `3x3` stride-2 `pad=1` 3-channel stem (reads `input` directly without
/// im2col, using the packed `[c_out/4][1][4][32]` weights).
pub fn stem_conv3x3_s2_scalar(
    input: &[i8],
    params: &QConvParams<'_>,
    h: usize,
    w: usize,
    c_out: usize,
    out: &mut [i8],
) {
    let ho = h / 2;
    let wo = w / 2;
    debug_assert_eq!(input.len(), h * w * 3);
    debug_assert_eq!(out.len(), ho * wo * c_out);
    for oy in 0..ho {
        for ox in 0..wo {
            for oc in 0..c_out {
                let mut acc = params.bias[oc];
                let wb = oc * 32;
                for ky in 0..3_usize {
                    let iy = (oy * 2 + ky) as isize - 1;
                    if iy < 0 || (iy as usize) >= h {
                        continue;
                    }
                    for kx in 0..3_usize {
                        let ix = (ox * 2 + kx) as isize - 1;
                        if ix < 0 || (ix as usize) >= w {
                            continue;
                        }
                        let s = ((iy as usize) * w + (ix as usize)) * 3;
                        let t = (ky * 3 + kx) * 3;
                        acc += i32::from(input[s]) * i32::from(params.weights[wb + t]);
                        acc += i32::from(input[s + 1]) * i32::from(params.weights[wb + t + 1]);
                        acc += i32::from(input[s + 2]) * i32::from(params.weights[wb + t + 2]);
                    }
                }
                out[(oy * wo + ox) * c_out + oc] =
                    requant_i8(acc, params.mult[oc], params.shift[oc], params.zp_out);
            }
        }
    }
}

/// Scalar `base[i] = clamp(base[i] + 2 * delta[i], -128, 127)` (in `i16`).
pub fn add_lin6_inplace_scalar(base: &mut [i8], delta: &[i8]) {
    debug_assert_eq!(base.len(), delta.len());
    for (b, &d) in base.iter_mut().zip(delta.iter()) {
        let v = i16::from(*b) + 2 * i16::from(d);
        *b = v.clamp(-128, 127) as i8;
    }
}

/// Dispatched `base[i] = clamp(base[i] + 2 * delta[i], -128, 127)`.
pub fn add_lin6_inplace_dispatch(base: &mut [i8], delta: &[i8]) {
    assert_eq!(base.len(), delta.len());
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    {
        let chunks = base.len() / 16;
        let vec_len = chunks * 16;
        if chunks > 0 {
            // SAFETY: `base` and `delta` each contain at least `chunks * 16` bytes.
            unsafe {
                add_lin6_inplace_neon(base.as_mut_ptr(), delta.as_ptr(), chunks);
            }
        }
        if vec_len < base.len() {
            add_lin6_inplace_scalar(&mut base[vec_len..], &delta[vec_len..]);
        }
    }
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    add_lin6_inplace_scalar(base, delta);
}

/// Scalar 2x nearest-neighbor upsample of `src [h, w, c]` fused with
/// `clamp(up + 2 * delta, -128, 127)` into `dst [2h, 2w, c]`.
pub fn up2x_add_lin6_scalar(
    src: &[i8],
    delta: &[i8],
    h: usize,
    w: usize,
    c: usize,
    dst: &mut [i8],
) {
    let wo = w * 2;
    debug_assert_eq!(src.len(), h * w * c);
    debug_assert_eq!(delta.len(), 4 * h * w * c);
    debug_assert_eq!(dst.len(), 4 * h * w * c);
    for oy in 0..(h * 2) {
        let sy = oy / 2;
        for ox in 0..wo {
            let sx = ox / 2;
            let sb = (sy * w + sx) * c;
            let db = (oy * wo + ox) * c;
            for ch in 0..c {
                let v = i16::from(src[sb + ch]) + 2 * i16::from(delta[db + ch]);
                dst[db + ch] = v.clamp(-128, 127) as i8;
            }
        }
    }
}

/// Dispatched 2x nearest-neighbor upsample + `add_lin6`.
pub fn up2x_add_lin6_dispatch(
    src: &[i8],
    delta: &[i8],
    h: usize,
    w: usize,
    c: usize,
    dst: &mut [i8],
) {
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    {
        if c.is_multiple_of(16) {
            let wo = w * 2;
            debug_assert_eq!(src.len(), h * w * c);
            debug_assert_eq!(delta.len(), 4 * h * w * c);
            debug_assert_eq!(dst.len(), 4 * h * w * c);
            for sy in 0..h {
                for dy in 0..2 {
                    let oy = sy * 2 + dy;
                    for sx in 0..w {
                        let s = &src[(sy * w + sx) * c..(sy * w + sx + 1) * c];
                        let d0 = (oy * wo + sx * 2) * c;
                        dst[d0..d0 + c].copy_from_slice(s);
                        dst[d0 + c..d0 + 2 * c].copy_from_slice(s);
                    }
                }
            }
            add_lin6_inplace_dispatch(dst, delta);
            return;
        }
    }
    up2x_add_lin6_scalar(src, delta, h, w, c, dst);
}

#[cfg(all(target_arch = "arm", feature = "neon"))]
#[repr(C, align(16))]
struct PwReq4 {
    bias: [i32; 4],
    mult: [i32; 4],
    shift: [i32; 4],
    zp: [i32; 4],
}

#[cfg(all(target_arch = "arm", feature = "neon"))]
#[repr(C, align(16))]
struct DwReq8 {
    bias: [i32; 8],
    mult: [i32; 8],
    shift: [i32; 8],
    zp: [i32; 2],
}

#[cfg(all(target_arch = "arm", feature = "neon"))]
struct DwRowArgs {
    r0: *const i8,
    r1: *const i8,
    r2: *const i8,
    k9x8: *const i8,
    req: *const DwReq8,
    out: *mut i8,
    wo: usize,
    in_step: usize,
    c_stride: usize,
}

/// Spill-free ARMv7-A NEON `2x4xK` (`K % 32 == 0`) pointwise 1x1 kernel with
/// fused per-channel bias + `vqrdmulh.s32` + `vqrshl.s32` + `vqadd.s32` +
/// saturating narrow to `i8`.
#[cfg(all(target_arch = "arm", feature = "neon"))]
#[inline(never)]
unsafe fn pwconv1x1_2x4xk_neon(
    mut a0: *const i8,
    w_base: *const i8,
    req: *const PwReq4,
    mut out: *mut i8,
    c_in: usize,
    c_out: usize,
    mut pairs: usize,
) {
    // q0..q3   (d0..d7):   pixel 0 acc0..3 (int32x4_t)
    // q4..q7   (d8..d15):  pixel 1 acc0..3 (int32x4_t)
    // q8, q9   (d16..d19): pixel 0 act (32 B)
    // q10, q11 (d20..d23): pixel 1 act (32 B)
    // q12, q13 (d24..d27): weight row (32 B, reused across both pixels)
    // q14, q15 (d28..d31): s0, s1 (int16x8_t 4-way accumulators)
    let mut a1: *const i8;
    let mut wp: *const i8;
    let mut blk: usize;
    unsafe {
        core::arch::asm!(
            ".fpu neon-vfpv4",
            "3:",
            "add {a1}, {a0}, {ci}",
            "mov {wp}, {wb}",
            "lsr {blk}, {ci}, #5",
            "vmov.i32 q0, #0",
            "vmov.i32 q1, #0",
            "vmov.i32 q2, #0",
            "vmov.i32 q3, #0",
            "vmov.i32 q4, #0",
            "vmov.i32 q5, #0",
            "vmov.i32 q6, #0",
            "vmov.i32 q7, #0",
            "2:",
            "vld1.8 {{d16, d17, d18, d19}}, [{a0}]!",
            "vld1.8 {{d20, d21, d22, d23}}, [{a1}]!",
            // Row 0
            "vld1.8 {{d24, d25, d26, d27}}, [{wp}]!",
            "vmull.s8 q14, d16, d24",
            "vmull.s8 q15, d20, d24",
            "vmlal.s8 q14, d17, d25",
            "vmlal.s8 q15, d21, d25",
            "vmlal.s8 q14, d18, d26",
            "vmlal.s8 q15, d22, d26",
            "vmlal.s8 q14, d19, d27",
            "vmlal.s8 q15, d23, d27",
            "vpadal.s16 q0, q14",
            "vpadal.s16 q4, q15",
            // Row 1
            "vld1.8 {{d24, d25, d26, d27}}, [{wp}]!",
            "vmull.s8 q14, d16, d24",
            "vmull.s8 q15, d20, d24",
            "vmlal.s8 q14, d17, d25",
            "vmlal.s8 q15, d21, d25",
            "vmlal.s8 q14, d18, d26",
            "vmlal.s8 q15, d22, d26",
            "vmlal.s8 q14, d19, d27",
            "vmlal.s8 q15, d23, d27",
            "vpadal.s16 q1, q14",
            "vpadal.s16 q5, q15",
            // Row 2
            "vld1.8 {{d24, d25, d26, d27}}, [{wp}]!",
            "vmull.s8 q14, d16, d24",
            "vmull.s8 q15, d20, d24",
            "vmlal.s8 q14, d17, d25",
            "vmlal.s8 q15, d21, d25",
            "vmlal.s8 q14, d18, d26",
            "vmlal.s8 q15, d22, d26",
            "vmlal.s8 q14, d19, d27",
            "vmlal.s8 q15, d23, d27",
            "vpadal.s16 q2, q14",
            "vpadal.s16 q6, q15",
            // Row 3
            "vld1.8 {{d24, d25, d26, d27}}, [{wp}]!",
            "vmull.s8 q14, d16, d24",
            "vmull.s8 q15, d20, d24",
            "vmlal.s8 q14, d17, d25",
            "vmlal.s8 q15, d21, d25",
            "vmlal.s8 q14, d18, d26",
            "vmlal.s8 q15, d22, d26",
            "vmlal.s8 q14, d19, d27",
            "vmlal.s8 q15, d23, d27",
            "vpadal.s16 q3, q14",
            "vpadal.s16 q7, q15",
            "subs {blk}, {blk}, #1",
            "bne 2b",
            // Advance a0 to next pixel pair (a1 already points to a0_orig + 2*c_in).
            "mov {a0}, {a1}",
            // Horizontal reduce pixel 0 (q0..q3 -> q8) and pixel 1 (q4..q7 -> q9).
            "vpadd.i32 d28, d0, d1",
            "vpadd.i32 d29, d2, d3",
            "vpadd.i32 d16, d28, d29",
            "vpadd.i32 d28, d4, d5",
            "vpadd.i32 d29, d6, d7",
            "vpadd.i32 d17, d28, d29",
            "vpadd.i32 d28, d8, d9",
            "vpadd.i32 d29, d10, d11",
            "vpadd.i32 d18, d28, d29",
            "vpadd.i32 d28, d12, d13",
            "vpadd.i32 d29, d14, d15",
            "vpadd.i32 d19, d28, d29",
            // Load bias (q10), mult (q11), shift (q12), zp (q13) and requantize.
            "mov {wp}, {req}",
            "vld1.32 {{d20, d21, d22, d23}}, [{wp}]!",
            "vld1.32 {{d24, d25, d26, d27}}, [{wp}]",
            "vadd.i32 q8, q8, q10",
            "vadd.i32 q9, q9, q10",
            "vqrdmulh.s32 q8, q8, q11",
            "vqrdmulh.s32 q9, q9, q11",
            "vqrshl.s32 q8, q8, q12",
            "vqrshl.s32 q9, q9, q12",
            "vqadd.s32 q8, q8, q13",
            "vqadd.s32 q9, q9, q13",
            "vqmovn.s32 d28, q8",
            "vqmovn.s32 d29, q9",
            "vqmovn.s16 d28, q14",
            "vst1.32 {{d28[0]}}, [{out}], {co}",
            "vst1.32 {{d28[1]}}, [{out}], {co}",
            "subs {pairs}, {pairs}, #1",
            "bne 3b",
            a0 = inout(reg) a0,
            wb = in(reg) w_base,
            req = in(reg) req,
            out = inout(reg) out,
            ci = in(reg) c_in,
            co = in(reg) c_out,
            pairs = inout(reg) pairs,
            a1 = out(reg) a1,
            wp = out(reg) wp,
            blk = out(reg) blk,
            out("d0") _, out("d1") _, out("d2") _, out("d3") _,
            out("d4") _, out("d5") _, out("d6") _, out("d7") _,
            out("d8") _, out("d9") _, out("d10") _, out("d11") _,
            out("d12") _, out("d13") _, out("d14") _, out("d15") _,
            out("q8") _, out("q9") _, out("q10") _, out("q11") _,
            out("q12") _, out("q13") _, out("q14") _, out("q15") _,
            options(nostack),
        );
    }
    let _ = (a0, a1, wp, blk, out, pairs);
}

/// Register-resident ARMv7-A NEON `2x4x16` pointwise 1x1 kernel: all 4 weight
/// rows (64 B) and `bias/mult/shift/zp` stay in `q0..q7` across the entire loop.
#[cfg(all(target_arch = "arm", feature = "neon"))]
#[inline(never)]
unsafe fn pwconv1x1_2x4x16_neon(
    mut act: *const i8,
    mut w_ptr: *const i8,
    mut req: *const PwReq4,
    mut out: *mut i8,
    c_out: usize,
    mut pairs: usize,
) {
    unsafe {
        core::arch::asm!(
            ".fpu neon-vfpv4",
            "vld1.8 {{d0, d1, d2, d3}}, [{wp}]!",
            "vld1.8 {{d4, d5, d6, d7}}, [{wp}]",
            "vld1.32 {{d8, d9, d10, d11}}, [{req}]!",
            "vld1.32 {{d12, d13, d14, d15}}, [{req}]",
            "2:",
            "vld1.8 {{d16, d17, d18, d19}}, [{act}]!",
            // Pixel 0 (d16, d17) -> q14
            "vmull.s8 q10, d16, d0",
            "vmlal.s8 q10, d17, d1",
            "vpaddl.s16 q10, q10",
            "vmull.s8 q11, d16, d2",
            "vmlal.s8 q11, d17, d3",
            "vpaddl.s16 q11, q11",
            "vmull.s8 q12, d16, d4",
            "vmlal.s8 q12, d17, d5",
            "vpaddl.s16 q12, q12",
            "vmull.s8 q13, d16, d6",
            "vmlal.s8 q13, d17, d7",
            "vpaddl.s16 q13, q13",
            "vpadd.i32 d16, d20, d21",
            "vpadd.i32 d17, d22, d23",
            "vpadd.i32 d28, d16, d17",
            "vpadd.i32 d16, d24, d25",
            "vpadd.i32 d17, d26, d27",
            "vpadd.i32 d29, d16, d17",
            // Pixel 1 (d18, d19) -> q15
            "vmull.s8 q10, d18, d0",
            "vmlal.s8 q10, d19, d1",
            "vpaddl.s16 q10, q10",
            "vmull.s8 q11, d18, d2",
            "vmlal.s8 q11, d19, d3",
            "vpaddl.s16 q11, q11",
            "vmull.s8 q12, d18, d4",
            "vmlal.s8 q12, d19, d5",
            "vpaddl.s16 q12, q12",
            "vmull.s8 q13, d18, d6",
            "vmlal.s8 q13, d19, d7",
            "vpaddl.s16 q13, q13",
            "vpadd.i32 d18, d20, d21",
            "vpadd.i32 d19, d22, d23",
            "vpadd.i32 d30, d18, d19",
            "vpadd.i32 d18, d24, d25",
            "vpadd.i32 d19, d26, d27",
            "vpadd.i32 d31, d18, d19",
            // Fused requantize
            "vadd.i32 q14, q14, q4",
            "vadd.i32 q15, q15, q4",
            "vqrdmulh.s32 q14, q14, q5",
            "vqrdmulh.s32 q15, q15, q5",
            "vqrshl.s32 q14, q14, q6",
            "vqrshl.s32 q15, q15, q6",
            "vqadd.s32 q14, q14, q7",
            "vqadd.s32 q15, q15, q7",
            "vqmovn.s32 d20, q14",
            "vqmovn.s32 d21, q15",
            "vqmovn.s16 d20, q10",
            "vst1.32 {{d20[0]}}, [{out}], {co}",
            "vst1.32 {{d20[1]}}, [{out}], {co}",
            "subs {pairs}, {pairs}, #1",
            "bne 2b",
            act = inout(reg) act,
            wp = inout(reg) w_ptr,
            req = inout(reg) req,
            out = inout(reg) out,
            co = in(reg) c_out,
            pairs = inout(reg) pairs,
            out("d0") _, out("d1") _, out("d2") _, out("d3") _,
            out("d4") _, out("d5") _, out("d6") _, out("d7") _,
            out("d8") _, out("d9") _, out("d10") _, out("d11") _,
            out("d12") _, out("d13") _, out("d14") _, out("d15") _,
            out("q8") _, out("q9") _, out("q10") _, out("q11") _,
            out("q12") _, out("q13") _, out("q14") _, out("q15") _,
            options(nostack),
        );
    }
    let _ = (act, w_ptr, req, out, pairs);
}

/// ARMv7-A NEON `3x3` CHW8 depthwise row kernel (`4+4+1` `vmull.s8`/`vmlal.s8`)
/// with fused per-channel requantization and direct strided NHWC `i8` store.
#[cfg(all(target_arch = "arm", feature = "neon"))]
#[inline(never)]
unsafe fn dwconv3x3_chw8_row_req_neon(args: DwRowArgs) {
    let DwRowArgs {
        mut r0,
        mut r1,
        mut r2,
        mut k9x8,
        req,
        mut out,
        mut wo,
        in_step,
        c_stride,
    } = args;
    let mut rp = req as *const i32;
    // d0..d8:   9 x int8x8_t weights
    // d9:       zp (int32x2_t)
    // q5, q6:   bias_lo, bias_hi (d10..d13)
    // d14..d16: 3 loaded row taps
    // q9..q11:  sA, sB, sC (int16x8_t); q9, q10 reused for shift_lo, shift_hi
    // q12, q13: lo, hi (int32x4_t)
    // q14, q15: mult_lo, mult_hi (d28..d31)
    unsafe {
        core::arch::asm!(
            ".fpu neon-vfpv4",
            "vld1.8 {{d0, d1, d2, d3}}, [{k}]!",
            "vld1.8 {{d4, d5, d6, d7}}, [{k}]!",
            "vld1.8 {{d8}}, [{k}]",
            "vld1.32 {{d10, d11, d12, d13}}, [{rp}]!",
            "vld1.32 {{d28, d29, d30, d31}}, [{rp}]!",
            "add {k}, {rp}, #32",
            "vld1.32 {{d9}}, [{k}]",
            "2:",
            "vld1.8 {{d14, d15, d16}}, [{r0}], {step}",
            "vmull.s8 q9, d14, d0",
            "vmlal.s8 q9, d15, d1",
            "vmlal.s8 q9, d16, d2",
            "vld1.8 {{d14, d15, d16}}, [{r1}], {step}",
            "vmlal.s8 q9, d14, d3",
            "vmull.s8 q10, d15, d4",
            "vmlal.s8 q10, d16, d5",
            "vld1.8 {{d14, d15, d16}}, [{r2}], {step}",
            "vmlal.s8 q10, d14, d6",
            "vmlal.s8 q10, d15, d7",
            "vmull.s8 q11, d16, d8",
            "vaddw.s16 q12, q5, d18",
            "vaddw.s16 q12, q12, d20",
            "vaddw.s16 q12, q12, d22",
            "vaddw.s16 q13, q6, d19",
            "vaddw.s16 q13, q13, d21",
            "vaddw.s16 q13, q13, d23",
            "vld1.32 {{d18, d19, d20, d21}}, [{rp}]",
            "vqrdmulh.s32 q12, q12, q14",
            "vqrdmulh.s32 q13, q13, q15",
            "vqrshl.s32 q12, q12, q9",
            "vqrshl.s32 q13, q13, q10",
            "vqadd.s32 d24, d24, d9",
            "vqadd.s32 d25, d25, d9",
            "vqadd.s32 d26, d26, d9",
            "vqadd.s32 d27, d27, d9",
            "vqmovn.s32 d24, q12",
            "vqmovn.s32 d25, q13",
            "vqmovn.s16 d24, q12",
            "vst1.8 {{d24}}, [{out}], {cs}",
            "subs {wo}, {wo}, #1",
            "bne 2b",
            r0 = inout(reg) r0,
            r1 = inout(reg) r1,
            r2 = inout(reg) r2,
            k = inout(reg) k9x8,
            rp = inout(reg) rp,
            out = inout(reg) out,
            wo = inout(reg) wo,
            step = in(reg) in_step,
            cs = in(reg) c_stride,
            out("d0") _, out("d1") _, out("d2") _, out("d3") _,
            out("d4") _, out("d5") _, out("d6") _, out("d7") _,
            out("d8") _, out("d9") _, out("d10") _, out("d11") _,
            out("d12") _, out("d13") _, out("d14") _, out("d15") _,
            out("q8") _, out("q9") _, out("q10") _, out("q11") _,
            out("q12") _, out("q13") _, out("q14") _, out("q15") _,
            options(nostack),
        );
    }
    let _ = (r0, r1, r2, k9x8, rp, out, wo);
}

/// ARMv7-A NEON `base[i] = clamp(base[i] + 2 * delta[i], -128, 127)` via two
/// monotonic saturating `vqadd.s8` instructions (16 bytes/iter).
#[cfg(all(target_arch = "arm", feature = "neon"))]
#[inline(never)]
unsafe fn add_lin6_inplace_neon(mut base: *mut i8, mut delta: *const i8, mut chunks: usize) {
    unsafe {
        core::arch::asm!(
            ".fpu neon-vfpv4",
            "2:",
            "vld1.8 {{d0, d1}}, [{b}]",
            "vld1.8 {{d2, d3}}, [{d}]!",
            "vqadd.s8 q0, q0, q1",
            "vqadd.s8 q0, q0, q1",
            "vst1.8 {{d0, d1}}, [{b}]!",
            "subs {n}, {n}, #1",
            "bne 2b",
            b = inout(reg) base,
            d = inout(reg) delta,
            n = inout(reg) chunks,
            out("d0") _, out("d1") _, out("d2") _, out("d3") _,
            options(nostack),
        );
    }
    let _ = (base, delta, chunks);
}
