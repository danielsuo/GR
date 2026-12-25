//! Exact integer, zero-FP, zero-heap, zero-`unsafe` activations, requantization,
//! general 1D/2D convolution, pooling, upsampling, elementwise/concat ops,
//! linear regression/uncertainty heads, and temporal tile-delta cache state.

#![forbid(unsafe_code)]

use super::{
    check_len, check_mul, clamp_i8, read_i32_le, requant_fused_s32, requant_s32_exact,
    vqrdmulh_s32, vqrshl_s32, write_i32_le, Gr4NeonError, Requant32, DELTA_DIRTY_KEYFRAME_PCT,
    SHIFT32_MAX, SHIFT32_MIN,
};

/// Exact integer activation selector.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActivationKind {
    None = 0,
    Relu = 1,
    Relu6 = 2,
    HardSwish = 3,
    HardSigmoid = 4,
}

impl ActivationKind {
    /// Decodes a raw `u8` tag from `GR4N`.
    pub const fn from_u8(v: u8) -> Result<Self, Gr4NeonError> {
        match v {
            0 => Ok(Self::None),
            1 => Ok(Self::Relu),
            2 => Ok(Self::Relu6),
            3 => Ok(Self::HardSwish),
            4 => Ok(Self::HardSigmoid),
            _ => Err(Gr4NeonError::InvalidActivation(v)),
        }
    }
}

/// Parameterized exact integer activation over `s8`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Activation {
    pub kind: ActivationKind,
    /// Quantized zero-point (`0` for symmetric `s8`).
    pub zp: i8,
    /// Upper clamp for `Relu6` (must satisfy `cap >= zp`).
    pub cap: i8,
    /// Quantized value representing `+3.0` for `HardSwish`/`HardSigmoid` (`> 0`).
    pub three_q: i16,
}

impl Activation {
    pub const NONE: Self = Self {
        kind: ActivationKind::None,
        zp: 0,
        cap: 127,
        three_q: 0,
    };

    pub const RELU: Self = Self {
        kind: ActivationKind::Relu,
        zp: 0,
        cap: 127,
        three_q: 0,
    };

    /// Constructs a `Relu6` activation clamped to `[zp, cap]`.
    pub const fn relu6(zp: i8, cap: i8) -> Self {
        Self {
            kind: ActivationKind::Relu6,
            zp,
            cap,
            three_q: 0,
        }
    }

    /// Constructs a `HardSwish` activation with quantized `3.0 = three_q > 0`.
    pub const fn hard_swish(zp: i8, three_q: i16) -> Self {
        Self {
            kind: ActivationKind::HardSwish,
            zp,
            cap: 127,
            three_q,
        }
    }

    /// Constructs a `HardSigmoid` activation mapping to `[0, 127]`.
    pub const fn hard_sigmoid(zp: i8, three_q: i16) -> Self {
        Self {
            kind: ActivationKind::HardSigmoid,
            zp,
            cap: 127,
            three_q,
        }
    }

    /// Validates activation parameters (no division by zero, ordered bounds).
    pub const fn validate(self) -> Result<(), Gr4NeonError> {
        match self.kind {
            ActivationKind::None | ActivationKind::Relu => Ok(()),
            ActivationKind::Relu6 => {
                if self.cap < self.zp {
                    Err(Gr4NeonError::InvalidActivation(self.kind as u8))
                } else {
                    Ok(())
                }
            }
            ActivationKind::HardSwish | ActivationKind::HardSigmoid => {
                if self.three_q <= 0 {
                    Err(Gr4NeonError::InvalidActivation(self.kind as u8))
                } else {
                    Ok(())
                }
            }
        }
    }

    /// Applies the activation to one `i8` value using exact integer arithmetic.
    #[inline]
    pub const fn apply(self, x: i8) -> i8 {
        match self.kind {
            ActivationKind::None => x,
            ActivationKind::Relu => {
                if x < self.zp {
                    self.zp
                } else {
                    x
                }
            }
            ActivationKind::Relu6 => {
                if x < self.zp {
                    self.zp
                } else if x > self.cap {
                    self.cap
                } else {
                    x
                }
            }
            ActivationKind::HardSwish => {
                let d = (x as i32) - (self.zp as i32);
                let t = self.three_q as i32;
                let six = t * 2;
                let mut g = d + t;
                if g < 0 {
                    g = 0;
                } else if g > six {
                    g = six;
                }
                let y = div_round_half_up((d * g) as i64, six as i64) + (self.zp as i32);
                clamp_i8(y)
            }
            ActivationKind::HardSigmoid => {
                let d = (x as i32) - (self.zp as i32);
                let t = self.three_q as i32;
                let six = t * 2;
                let mut g = d + t;
                if g < 0 {
                    g = 0;
                } else if g > six {
                    g = six;
                }
                clamp_i8((g * 127 + t) / six)
            }
        }
    }
}

/// Exact signed integer rounding division (ties toward `+inf`) for `den > 0`.
#[inline]
pub(crate) const fn div_round_half_up(num: i64, den: i64) -> i32 {
    let n = num + (den >> 1);
    n.div_euclid(den) as i32
}

/// Applies `act` in-place to an `i8` slice.
pub fn activate_s8_in_place(buf: &mut [i8], act: Activation) -> Result<(), Gr4NeonError> {
    act.validate()?;
    if act.kind == ActivationKind::None {
        return Ok(());
    }
    for v in buf {
        *v = act.apply(*v);
    }
    Ok(())
}

/// Applies `act` in-place to raw two's-complement `s8` bytes.
pub(crate) fn activate_bytes_in_place(buf: &mut [u8], act: Activation) {
    if act.kind == ActivationKind::None {
        return;
    }
    for b in buf {
        *b = act.apply(*b as i8) as u8;
    }
}

/// Exact per-channel `s32 -> s8` requantization (`s32`-domain `zp_out`) + activation.
pub fn requant_s32_to_s8(
    input: &[i32],
    out: &mut [i8],
    rows: usize,
    channels: usize,
    rq: Requant32<'_>,
    act: Activation,
) -> Result<(), Gr4NeonError> {
    rq.validate(channels)?;
    act.validate()?;
    let total = check_mul(rows, channels, "requant elems")?;
    check_len("input", input.len(), total)?;
    check_len("out", out.len(), total)?;
    for r in 0..rows {
        let base = r * channels;
        for c in 0..channels {
            let q = requant_s32_exact(
                input[base + c],
                rq.bias[c],
                rq.mult[c],
                rq.shift[c],
                rq.zp_out,
            );
            out[base + c] = act.apply(q);
        }
    }
    Ok(())
}

/// Byte-slice per-channel `s32` requantization view (shared with `container.rs`).
#[derive(Clone, Copy)]
pub(crate) struct Rq32Slice<'a> {
    pub bias: &'a [u8],
    pub mult: &'a [u8],
    pub shift: &'a [u8],
    pub zp_out: i8,
}

impl Rq32Slice<'_> {
    pub(crate) fn validate(self, n: usize) -> Result<(), Gr4NeonError> {
        let need = check_mul(n, 4, "rq32 bytes")?;
        check_len("rq.bias", self.bias.len(), need)?;
        check_len("rq.mult", self.mult.len(), need)?;
        check_len("rq.shift", self.shift.len(), need)?;
        for i in 0..n {
            let s = read_i32_le(self.shift, i * 4);
            if !(SHIFT32_MIN..=SHIFT32_MAX).contains(&s) {
                return Err(Gr4NeonError::ShiftOutOfRange {
                    value: s,
                    min: SHIFT32_MIN,
                    max: SHIFT32_MAX,
                });
            }
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn fused(self, acc: i32, ch: usize) -> i8 {
        let o = ch * 4;
        requant_fused_s32(
            acc,
            read_i32_le(self.bias, o),
            read_i32_le(self.mult, o),
            read_i32_le(self.shift, o),
            self.zp_out,
        )
    }

    #[inline]
    pub(crate) fn exact(self, acc: i32, ch: usize) -> i8 {
        let o = ch * 4;
        requant_s32_exact(
            acc,
            read_i32_le(self.bias, o),
            read_i32_le(self.mult, o),
            read_i32_le(self.shift, o),
            self.zp_out,
        )
    }
}

pub(crate) fn requant_s32_bytes(
    input: &[u8],
    out: &mut [u8],
    rows: usize,
    channels: usize,
    rq: Rq32Slice<'_>,
    act: Activation,
) {
    for r in 0..rows {
        let base = r * channels;
        for c in 0..channels {
            let acc = read_i32_le(input, (base + c) * 4);
            out[base + c] = act.apply(rq.exact(acc, c)) as u8;
        }
    }
}

/// NHWC padding descriptor.
#[derive(Debug, Clone, Copy)]
pub struct PadSpec {
    pub in_h: usize,
    pub in_w: usize,
    pub c: usize,
    pub pad_top: usize,
    pub pad_left: usize,
    pub out_h: usize,
    pub out_w: usize,
    pub pad_val: i8,
}

/// Copies NHWC `[in_h, in_w, c]` into `[out_h, out_w, c]` filled with `pad_val`.
pub fn pad_nhwc_bytes(src: &[u8], dst: &mut [u8], p: PadSpec) -> Result<(), Gr4NeonError> {
    if p.pad_top + p.in_h > p.out_h || p.pad_left + p.in_w > p.out_w {
        return Err(Gr4NeonError::InvalidShape(
            "pad_nhwc output smaller than input+pad",
        ));
    }
    let src_row = check_mul(p.in_w, p.c, "pad src row")?;
    let dst_row = check_mul(p.out_w, p.c, "pad dst row")?;
    check_len("src", src.len(), check_mul(p.in_h, src_row, "pad src")?)?;
    let dst_len = check_mul(p.out_h, dst_row, "pad dst")?;
    check_len("dst", dst.len(), dst_len)?;
    dst[..dst_len].fill(p.pad_val as u8);
    let left_b = p.pad_left * p.c;
    for y in 0..p.in_h {
        let s0 = y * src_row;
        let d0 = (y + p.pad_top) * dst_row + left_b;
        dst[d0..d0 + src_row].copy_from_slice(&src[s0..s0 + src_row]);
    }
    Ok(())
}

/// General 1D/2D NHWC convolution shape (1D uses `in_h = out_h = kh = sh = dh = 1, ph = 0`).
#[derive(Debug, Clone, Copy)]
pub struct Conv2dSpec {
    pub in_h: usize,
    pub in_w: usize,
    pub cin: usize,
    pub out_h: usize,
    pub out_w: usize,
    pub cout: usize,
    pub kh: usize,
    pub kw: usize,
    pub sh: usize,
    pub sw: usize,
    pub ph: usize,
    pub pw: usize,
    pub dh: usize,
    pub dw: usize,
    pub pad_val: i8,
}

impl Conv2dSpec {
    /// Computes expected output dimension for one spatial axis.
    pub fn expected_out(
        in_d: usize,
        k: usize,
        s: usize,
        p: usize,
        d: usize,
    ) -> Result<usize, Gr4NeonError> {
        if in_d == 0 || k == 0 || s == 0 || d == 0 {
            return Err(Gr4NeonError::InvalidShape("conv/pool zero dim"));
        }
        let eff_k = (k - 1)
            .checked_mul(d)
            .and_then(|v| v.checked_add(1))
            .ok_or(Gr4NeonError::InvalidShape("conv eff_k overflow"))?;
        let padded = in_d
            .checked_add(
                p.checked_mul(2)
                    .ok_or(Gr4NeonError::InvalidShape("conv pad"))?,
            )
            .ok_or(Gr4NeonError::InvalidShape("conv pad"))?;
        if padded < eff_k {
            return Err(Gr4NeonError::InvalidShape(
                "conv kernel exceeds padded input",
            ));
        }
        Ok((padded - eff_k) / s + 1)
    }

    /// Validates `out_h` and `out_w` against input, kernel, stride, pad, and dilation.
    pub fn validate(self) -> Result<(), Gr4NeonError> {
        if self.cin == 0 || self.cout == 0 {
            return Err(Gr4NeonError::InvalidShape("conv zero channels"));
        }
        let eh = Self::expected_out(self.in_h, self.kh, self.sh, self.ph, self.dh)?;
        let ew = Self::expected_out(self.in_w, self.kw, self.sw, self.pw, self.dw)?;
        if eh != self.out_h || ew != self.out_w {
            return Err(Gr4NeonError::InvalidShape("conv output shape mismatch"));
        }
        Ok(())
    }
}

/// General exact `s8 × s8 -> i32 -> s8` 1D/2D convolution (`w` layout `[cout, kh, kw, cin]`).
pub(crate) fn conv2d_s8_bytes(
    input: &[u8],
    weights: &[u8],
    out: &mut [u8],
    s: Conv2dSpec,
    rq: Rq32Slice<'_>,
    act: Activation,
) {
    let k_stride = s.kh * s.kw * s.cin;
    let pv = i32::from(s.pad_val);
    for oy in 0..s.out_h {
        for ox in 0..s.out_w {
            let ob = (oy * s.out_w + ox) * s.cout;
            for co in 0..s.cout {
                let wb = co * k_stride;
                let mut acc = 0_i32;
                for ky in 0..s.kh {
                    let iy = (oy * s.sh + ky * s.dh) as isize - s.ph as isize;
                    let y_ok = iy >= 0 && (iy as usize) < s.in_h;
                    for kx in 0..s.kw {
                        let ix = (ox * s.sw + kx * s.dw) as isize - s.pw as isize;
                        let wk = wb + (ky * s.kw + kx) * s.cin;
                        if y_ok && ix >= 0 && (ix as usize) < s.in_w {
                            let ib = ((iy as usize) * s.in_w + (ix as usize)) * s.cin;
                            for ci in 0..s.cin {
                                acc = acc.saturating_add(
                                    i32::from(input[ib + ci] as i8)
                                        * i32::from(weights[wk + ci] as i8),
                                );
                            }
                        } else if pv != 0 {
                            for ci in 0..s.cin {
                                acc = acc.saturating_add(pv * i32::from(weights[wk + ci] as i8));
                            }
                        }
                    }
                }
                out[ob + co] = act.apply(rq.fused(acc, co)) as u8;
            }
        }
    }
}

/// 1D/2D pooling mode.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolKind {
    /// Average pooling (count-include-valid, rounded ties toward `+inf`).
    Avg = 0,
    /// Max pooling over valid in-bounds elements.
    Max = 1,
    /// Adaptive average pooling (covers global `1x1` and `3x3` pooling).
    AdaptiveAvg = 2,
}

impl PoolKind {
    pub const fn from_u32(v: u32) -> Result<Self, Gr4NeonError> {
        match v {
            0 => Ok(Self::Avg),
            1 => Ok(Self::Max),
            2 => Ok(Self::AdaptiveAvg),
            _ => Err(Gr4NeonError::InvalidShape("unknown pool kind")),
        }
    }
}

/// 1D/2D NHWC pooling shape (1D uses `in_h = out_h = kh = sh = 1, ph = 0`).
#[derive(Debug, Clone, Copy)]
pub struct PoolSpec {
    pub kind: PoolKind,
    pub in_h: usize,
    pub in_w: usize,
    pub out_h: usize,
    pub out_w: usize,
    pub c: usize,
    pub kh: usize,
    pub kw: usize,
    pub sh: usize,
    pub sw: usize,
    pub ph: usize,
    pub pw: usize,
}

impl PoolSpec {
    pub fn validate(self) -> Result<(), Gr4NeonError> {
        if self.in_h == 0 || self.in_w == 0 || self.out_h == 0 || self.out_w == 0 || self.c == 0 {
            return Err(Gr4NeonError::InvalidShape("pool zero dim"));
        }
        if self.kind != PoolKind::AdaptiveAvg {
            let eh = Conv2dSpec::expected_out(self.in_h, self.kh, self.sh, self.ph, 1)?;
            let ew = Conv2dSpec::expected_out(self.in_w, self.kw, self.sw, self.pw, 1)?;
            if eh != self.out_h || ew != self.out_w {
                return Err(Gr4NeonError::InvalidShape("pool output shape mismatch"));
            }
            if self.ph >= self.kh || self.pw >= self.kw {
                return Err(Gr4NeonError::InvalidShape("pool pad >= kernel"));
            }
        }
        Ok(())
    }
}

/// Exact integer 1D/2D pooling over raw two's-complement NHWC `s8` bytes.
pub fn pool2d_s8_bytes(input: &[u8], out: &mut [u8], p: PoolSpec) -> Result<(), Gr4NeonError> {
    p.validate()?;
    check_len(
        "input",
        input.len(),
        check_mul(check_mul(p.in_h, p.in_w, "pool")?, p.c, "pool")?,
    )?;
    check_len(
        "out",
        out.len(),
        check_mul(check_mul(p.out_h, p.out_w, "pool")?, p.c, "pool")?,
    )?;
    for oy in 0..p.out_h {
        let (y0, y1) = if p.kind == PoolKind::AdaptiveAvg {
            let s = (oy * p.in_h) / p.out_h;
            let e = ((oy + 1) * p.in_h).div_ceil(p.out_h).max(s + 1).min(p.in_h);
            (s, e)
        } else {
            let s = (oy * p.sh).saturating_sub(p.ph).min(p.in_h);
            let e = (oy * p.sh + p.kh).saturating_sub(p.ph).min(p.in_h);
            (s, e)
        };
        for ox in 0..p.out_w {
            let (x0, x1) = if p.kind == PoolKind::AdaptiveAvg {
                let s = (ox * p.in_w) / p.out_w;
                let e = ((ox + 1) * p.in_w).div_ceil(p.out_w).max(s + 1).min(p.in_w);
                (s, e)
            } else {
                let s = (ox * p.sw).saturating_sub(p.pw).min(p.in_w);
                let e = (ox * p.sw + p.kw).saturating_sub(p.pw).min(p.in_w);
                (s, e)
            };
            let cnt = ((y1 - y0) * (x1 - x0)) as i32;
            let ob = (oy * p.out_w + ox) * p.c;
            for ch in 0..p.c {
                if p.kind == PoolKind::Max {
                    let mut best = i8::MIN;
                    for iy in y0..y1 {
                        for ix in x0..x1 {
                            let v = input[(iy * p.in_w + ix) * p.c + ch] as i8;
                            if v > best {
                                best = v;
                            }
                        }
                    }
                    out[ob + ch] = best as u8;
                } else {
                    let mut sum = 0_i64;
                    for iy in y0..y1 {
                        for ix in x0..x1 {
                            sum += i64::from(input[(iy * p.in_w + ix) * p.c + ch] as i8);
                        }
                    }
                    let q = if cnt > 0 {
                        clamp_i8(div_round_half_up(sum, i64::from(cnt)))
                    } else {
                        0
                    };
                    out[ob + ch] = q as u8;
                }
            }
        }
    }
    Ok(())
}

/// 1D/2D upsampling mode.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpsampleKind {
    Nearest = 0,
    /// Exact integer `Q8` bilinear (`align_corners = false`).
    BilinearQ8 = 1,
}

impl UpsampleKind {
    pub const fn from_u32(v: u32) -> Result<Self, Gr4NeonError> {
        match v {
            0 => Ok(Self::Nearest),
            1 => Ok(Self::BilinearQ8),
            _ => Err(Gr4NeonError::InvalidShape("unknown upsample kind")),
        }
    }
}

/// 1D/2D NHWC upsampling shape.
#[derive(Debug, Clone, Copy)]
pub struct UpsampleSpec {
    pub kind: UpsampleKind,
    pub in_h: usize,
    pub in_w: usize,
    pub out_h: usize,
    pub out_w: usize,
    pub c: usize,
}

#[inline]
fn bilinear_coord_q8(o: usize, in_d: usize, out_d: usize) -> (usize, usize, i32) {
    // ((o + 0.5) * in_d / out_d - 0.5) in Q8, clamped to [0, (in_d - 1) << 8].
    let num = ((2 * o + 1) as i64) * (in_d as i64) * 128;
    let coord = (num / (out_d as i64)) - 128;
    let max_c = ((in_d - 1) as i64) * 256;
    let clamped = coord.clamp(0, max_c);
    let i0 = (clamped >> 8) as usize;
    let f = (clamped & 0xFF) as i32;
    let i1 = if f != 0 && i0 + 1 < in_d { i0 + 1 } else { i0 };
    (i0, i1, f)
}

/// Exact integer 1D/2D NHWC upsampling (`Nearest` or `BilinearQ8`).
pub fn upsample2d_s8_bytes(
    input: &[u8],
    out: &mut [u8],
    u: UpsampleSpec,
) -> Result<(), Gr4NeonError> {
    if u.in_h == 0 || u.in_w == 0 || u.out_h == 0 || u.out_w == 0 || u.c == 0 {
        return Err(Gr4NeonError::InvalidShape("upsample zero dim"));
    }
    check_len(
        "input",
        input.len(),
        check_mul(check_mul(u.in_h, u.in_w, "up")?, u.c, "up")?,
    )?;
    check_len(
        "out",
        out.len(),
        check_mul(check_mul(u.out_h, u.out_w, "up")?, u.c, "up")?,
    )?;
    match u.kind {
        UpsampleKind::Nearest => {
            for oy in 0..u.out_h {
                let iy = (oy * u.in_h) / u.out_h;
                for ox in 0..u.out_w {
                    let ix = (ox * u.in_w) / u.out_w;
                    let sb = (iy * u.in_w + ix) * u.c;
                    let db = (oy * u.out_w + ox) * u.c;
                    out[db..db + u.c].copy_from_slice(&input[sb..sb + u.c]);
                }
            }
        }
        UpsampleKind::BilinearQ8 => {
            for oy in 0..u.out_h {
                let (y0, y1, fy) = bilinear_coord_q8(oy, u.in_h, u.out_h);
                for ox in 0..u.out_w {
                    let (x0, x1, fx) = bilinear_coord_q8(ox, u.in_w, u.out_w);
                    let b00 = (y0 * u.in_w + x0) * u.c;
                    let b01 = (y0 * u.in_w + x1) * u.c;
                    let b10 = (y1 * u.in_w + x0) * u.c;
                    let b11 = (y1 * u.in_w + x1) * u.c;
                    let db = (oy * u.out_w + ox) * u.c;
                    for ch in 0..u.c {
                        let p00 = i32::from(input[b00 + ch] as i8);
                        let p01 = i32::from(input[b01 + ch] as i8);
                        let p10 = i32::from(input[b10 + ch] as i8);
                        let p11 = i32::from(input[b11 + ch] as i8);
                        let top = p00 * (256 - fx) + p01 * fx;
                        let bot = p10 * (256 - fx) + p11 * fx;
                        let val = (top * (256 - fy) + bot * fy + 32_768) >> 16;
                        out[db + ch] = clamp_i8(val) as u8;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Quantized binary elementwise (`Add` / `Mul`) parameters.
#[derive(Debug, Clone, Copy)]
pub struct BinaryQuant {
    pub mult_a: i32,
    pub mult_b: i32,
    pub shift_a: i8,
    pub shift_b: i8,
    pub zp_a: i8,
    pub zp_b: i8,
    pub zp_out: i8,
    pub act: Activation,
}

impl BinaryQuant {
    pub fn validate(self) -> Result<(), Gr4NeonError> {
        for s in [i32::from(self.shift_a), i32::from(self.shift_b)] {
            if !(SHIFT32_MIN..=SHIFT32_MAX).contains(&s) {
                return Err(Gr4NeonError::ShiftOutOfRange {
                    value: s,
                    min: SHIFT32_MIN,
                    max: SHIFT32_MAX,
                });
            }
        }
        self.act.validate()
    }
}

/// Quantized elementwise add (with optional `1x1xC` broadcast of `b`).
pub(crate) fn add_s8_bytes(
    a: &[u8],
    b: &[u8],
    out: &mut [u8],
    pixels: usize,
    c: usize,
    bcast_b: bool,
    q: BinaryQuant,
) {
    for p in 0..pixels {
        let ab = p * c;
        let bb = if bcast_b { 0 } else { ab };
        for ch in 0..c {
            let va = i32::from(a[ab + ch] as i8) - i32::from(q.zp_a);
            let vb = i32::from(b[bb + ch] as i8) - i32::from(q.zp_b);
            let sa = vqrshl_s32(vqrdmulh_s32(va, q.mult_a), q.shift_a);
            let sb = vqrshl_s32(vqrdmulh_s32(vb, q.mult_b), q.shift_b);
            let sum = sa.saturating_add(sb).saturating_add(i32::from(q.zp_out));
            out[ab + ch] = q.act.apply(clamp_i8(sum)) as u8;
        }
    }
}

/// Quantized elementwise multiply / SE channel gating (optional `1x1xC` broadcast of `b`).
pub(crate) fn mul_s8_bytes(
    a: &[u8],
    b: &[u8],
    out: &mut [u8],
    pixels: usize,
    c: usize,
    bcast_b: bool,
    q: BinaryQuant,
) {
    for p in 0..pixels {
        let ab = p * c;
        let bb = if bcast_b { 0 } else { ab };
        for ch in 0..c {
            let va = i32::from(a[ab + ch] as i8) - i32::from(q.zp_a);
            let vb = i32::from(b[bb + ch] as i8) - i32::from(q.zp_b);
            let prod = vqrshl_s32(vqrdmulh_s32(va * vb, q.mult_a), q.shift_a);
            out[ab + ch] = q
                .act
                .apply(clamp_i8(prod.saturating_add(i32::from(q.zp_out))))
                as u8;
        }
    }
}

/// Concatenates two NHWC tensors `[pixels, c0]` and `[pixels, c1]` along `C`.
pub(crate) fn concat_c_bytes(
    a: &[u8],
    b: &[u8],
    out: &mut [u8],
    pixels: usize,
    b0: usize,
    b1: usize,
) {
    let bo = b0 + b1;
    for p in 0..pixels {
        let d = p * bo;
        out[d..d + b0].copy_from_slice(&a[p * b0..(p + 1) * b0]);
        out[d + b0..d + bo].copy_from_slice(&b[p * b1..(p + 1) * b1]);
    }
}

/// Applies per-channel `bias` + `vqrdmulh_s32` + `vqrshl_s32` in-place on `i32`
/// head accumulators (producing fixed-point `Q16` regression/uncertainty outputs).
pub(crate) fn scale_head_i32_bytes(out: &mut [u8], rows: usize, cout: usize, rq: Rq32Slice<'_>) {
    for r in 0..rows {
        let base = r * cout;
        for co in 0..cout {
            let off = (base + co) * 4;
            let ro = co * 4;
            let acc = read_i32_le(out, off).saturating_add(read_i32_le(rq.bias, ro));
            let scaled = vqrdmulh_s32(acc, read_i32_le(rq.mult, ro));
            let shifted = vqrshl_s32(scaled, read_i32_le(rq.shift, ro) as i8);
            write_i32_le(out, off, shifted);
        }
    }
}

/// Decoded fixed-point `Q16` regression + uncertainty head prediction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegUncertaintyQ16 {
    pub mean_q16: i32,
    pub log_sigma_q16: i32,
}

/// Exact integer linear regression/uncertainty head (`s8 -> i32` fixed-point `Q16`).
/// `weights` has layout `[cout, cin]`; `out[r, co] = vqrshl(vqrdmulh(sat_add(dot, bias), mult), shift)`.
pub fn linear_head_i32(
    input: &[i8],
    weights: &[i8],
    out: &mut [i32],
    dims: (usize, usize, usize), // (rows, cin, cout)
    rq: Requant32<'_>,
) -> Result<(), Gr4NeonError> {
    let (rows, cin, cout) = dims;
    if cin == 0 || cout == 0 {
        return Err(Gr4NeonError::InvalidShape("linear_head zero cin/cout"));
    }
    rq.validate(cout)?;
    check_len("input", input.len(), check_mul(rows, cin, "head in")?)?;
    check_len("weights", weights.len(), check_mul(cout, cin, "head w")?)?;
    check_len("out", out.len(), check_mul(rows, cout, "head out")?)?;
    for r in 0..rows {
        let ib = r * cin;
        let ob = r * cout;
        for co in 0..cout {
            let wb = co * cin;
            let mut acc = 0_i32;
            for ci in 0..cin {
                acc = acc.saturating_add(i32::from(input[ib + ci]) * i32::from(weights[wb + ci]));
            }
            let ab = acc.saturating_add(rq.bias[co]);
            out[ob + co] = vqrshl_s32(vqrdmulh_s32(ab, rq.mult[co]), rq.shift[co] as i8);
        }
    }
    Ok(())
}

/// Decodes `(mean_q16, log_sigma_q16)` from a `>= 2`-channel `i32` head row,
/// clamping `log_sigma_q16` to `[min_log_sigma_q16, max_log_sigma_q16]`.
pub fn decode_reg_uncertainty_q16(
    row: &[i32],
    min_log_sigma_q16: i32,
    max_log_sigma_q16: i32,
) -> Result<RegUncertaintyQ16, Gr4NeonError> {
    check_len("head_row", row.len(), 2)?;
    if min_log_sigma_q16 > max_log_sigma_q16 {
        return Err(Gr4NeonError::InvalidShape("log_sigma clamp inverted"));
    }
    Ok(RegUncertaintyQ16 {
        mean_q16: row[0],
        log_sigma_q16: row[1].clamp(min_log_sigma_q16, max_log_sigma_q16),
    })
}

/// Why a temporal tile-delta frame ran as a full-frame keyframe (or reused cache).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyframeReason {
    /// Delta reuse permitted (clean tiles read from `t-1` feature cache).
    None,
    /// First frame or cache was previously invalidated / uncommitted.
    ColdStart,
    /// `active_expert_id` changed; `t-1` cache was atomically zeroed & invalidated.
    ExpertSwitch,
    /// Dirty tile ratio met or exceeded threshold (always `<= 60%`).
    DirtyThreshold,
    /// Periodic keyframe refresh interval elapsed.
    KeyframePeriod,
    /// Caller explicitly requested a full-frame keyframe.
    Forced,
    /// Cached tensor shape changed; `t-1` cache was atomically zeroed & invalidated.
    ShapeMismatch,
}

/// Per-frame request passed to [`DeltaCacheState::begin_frame`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaFrameReq {
    pub expert_id: u16,
    pub dirty_tiles: usize,
    pub total_tiles: usize,
    pub shape: (u16, u16, u16),
    pub cache_bytes: usize,
    pub force_keyframe: bool,
}

/// Result of [`DeltaCacheState::begin_frame`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaDecision {
    pub is_keyframe: bool,
    pub reason: KeyframeReason,
    pub cache_invalidated: bool,
    pub active_expert_id: u16,
    pub dirty_tiles: usize,
    pub total_tiles: usize,
    pub generation: u64,
}

/// Temporal tile-delta `t-1` feature-cache state machine enforcing:
/// 1. Atomic cache invalidation + full-frame keyframe on `active_expert_id` switch
///    (zero cross-expert stale activation bleed, even when `dirty_tiles == 0`).
/// 2. Mandatory full-frame keyframe fallback when `dirty_tiles / total_tiles >= 60%`
///    (exact integer arithmetic; `dirty_thresh_pct` is hard-capped at `60`).
/// 3. Mandatory periodic keyframe every `keyframe_period >= 1` frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaCacheState {
    valid: bool,
    active_expert_id: Option<u16>,
    frames_since_keyframe: u32,
    keyframe_period: u32,
    dirty_thresh_pct: u8,
    cached_shape: (u16, u16, u16),
    cached_bytes: usize,
    generation: u64,
}

impl DeltaCacheState {
    /// Creates a cold cache state. `keyframe_period` must be `>= 1` and
    /// `dirty_thresh_pct` must be in `1..=DELTA_DIRTY_KEYFRAME_PCT` (`60`).
    pub const fn new(keyframe_period: u32, dirty_thresh_pct: u8) -> Result<Self, Gr4NeonError> {
        if keyframe_period == 0 {
            return Err(Gr4NeonError::InvalidDeltaConfig(
                "keyframe_period must be >= 1",
            ));
        }
        if dirty_thresh_pct == 0 || dirty_thresh_pct > DELTA_DIRTY_KEYFRAME_PCT {
            return Err(Gr4NeonError::InvalidDeltaConfig(
                "dirty_thresh_pct must be in 1..=60",
            ));
        }
        Ok(Self {
            valid: false,
            active_expert_id: None,
            frames_since_keyframe: 0,
            keyframe_period,
            dirty_thresh_pct,
            cached_shape: (0, 0, 0),
            cached_bytes: 0,
            generation: 0,
        })
    }

    pub const fn is_valid(&self) -> bool {
        self.valid
    }

    pub const fn active_expert_id(&self) -> Option<u16> {
        self.active_expert_id
    }

    pub const fn frames_since_keyframe(&self) -> u32 {
        self.frames_since_keyframe
    }

    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Atomically marks the cache invalid and zeroes `feat_cache`.
    pub fn invalidate(&mut self, feat_cache: &mut [u8]) {
        feat_cache.fill(0);
        self.valid = false;
        self.frames_since_keyframe = 0;
        self.generation = self.generation.wrapping_add(1);
    }

    /// Evaluates whether the incoming frame must run as a full-frame keyframe.
    /// On an expert switch or shape mismatch, `feat_cache` is atomically zeroed
    /// and `valid` is cleared *before* returning so a failed keyframe can never
    /// leave stale activations marked valid.
    pub fn begin_frame(
        &mut self,
        req: DeltaFrameReq,
        feat_cache: &mut [u8],
    ) -> Result<DeltaDecision, Gr4NeonError> {
        if req.total_tiles == 0 || req.dirty_tiles > req.total_tiles {
            return Err(Gr4NeonError::InvalidDeltaConfig(
                "invalid dirty/total tile count",
            ));
        }
        check_len("feat_cache", feat_cache.len(), req.cache_bytes)?;

        let expert_switched = matches!(self.active_expert_id, Some(prev) if prev != req.expert_id);
        let shape_changed =
            self.valid && (self.cached_shape != req.shape || self.cached_bytes != req.cache_bytes);
        let dirty_u128 = req.dirty_tiles as u128;
        let total_u128 = req.total_tiles as u128;
        let dirty_hit = dirty_u128 * 100 >= total_u128 * u128::from(self.dirty_thresh_pct)
            || dirty_u128 * 5 >= total_u128 * 3;
        let period_hit = self.frames_since_keyframe.saturating_add(1) >= self.keyframe_period;

        let (reason, must_zero) = if expert_switched {
            (KeyframeReason::ExpertSwitch, true)
        } else if shape_changed {
            (KeyframeReason::ShapeMismatch, true)
        } else if !self.valid {
            (KeyframeReason::ColdStart, true)
        } else if req.force_keyframe {
            (KeyframeReason::Forced, false)
        } else if dirty_hit {
            (KeyframeReason::DirtyThreshold, false)
        } else if period_hit {
            (KeyframeReason::KeyframePeriod, false)
        } else {
            (KeyframeReason::None, false)
        };

        let is_keyframe = reason != KeyframeReason::None;
        if must_zero {
            feat_cache[..req.cache_bytes].fill(0);
        }
        if is_keyframe {
            self.valid = false;
            self.active_expert_id = Some(req.expert_id);
            self.cached_shape = req.shape;
            self.cached_bytes = req.cache_bytes;
            self.frames_since_keyframe = 0;
            self.generation = self.generation.wrapping_add(1);
        } else {
            self.frames_since_keyframe = self.frames_since_keyframe.saturating_add(1);
        }

        Ok(DeltaDecision {
            is_keyframe,
            reason,
            cache_invalidated: must_zero,
            active_expert_id: req.expert_id,
            dirty_tiles: req.dirty_tiles,
            total_tiles: req.total_tiles,
            generation: self.generation,
        })
    }

    /// Marks `feat_cache` valid after a full-frame keyframe has been written.
    pub fn commit_keyframe(&mut self) {
        if self.active_expert_id.is_some() {
            self.valid = true;
            self.frames_since_keyframe = 0;
        }
    }
}
