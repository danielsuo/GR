//! Deterministic, zero-heap, caller-arena `#![no_std]` inference for `AFQW v1`
//! `mlp` and `physics_res` models.

use super::{
    add_u, mul_u, physics_res_encoder_spec, AfdsKind, AfqwArch, AfqwArchKind, AfqwError,
    AfqwLossKind, AfqwModel, AfqwTensor, AFQW_LOG_SIGMA_MAX, AFQW_LOG_SIGMA_MIN,
    AFQW_MAX_ARENA_F32, AFQW_MAX_EXPERTS, AFQW_OUT_DIM,
};
use gr_af_core::math::{exp_f32, exp_f64, ln_f32, ln_f64, sqrt_f32, tanh_f32};

/// `sqrt(2 / pi)` in `f32` for JAX's default `gelu(x, approximate=True)`.
const SQRT_2_OVER_PI_F32: f32 = 0.797_884_6;
const GELU_COEFF_F32: f32 = 0.044_715;
const INV_255_F32: f32 = 1.0 / 255.0;

/// Spatial input tensor for `physics_res` inference (row-major NWC/NHWC, `B=1`).
#[derive(Debug, Clone, Copy)]
pub enum AfqwSpatialInput<'a> {
    /// Unsigned 8-bit pixels scaled by `1 / 255.0` for `defocus2`/`defocus3`/`scenenet`
    /// (matching `train.py`'s `img.dtype == jnp.uint8` branch).
    U8(&'a [u8]),
    /// Pre-scaled `f32` values (e.g. `split_pupil` `[W, C]` or float `[H, W, C]`).
    F32(&'a [f32]),
}

impl<'a> AfqwSpatialInput<'a> {
    #[inline]
    pub const fn len(&self) -> usize {
        match self {
            Self::U8(s) => s.len(),
            Self::F32(s) => s.len(),
        }
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn get_scaled(&self, idx: usize) -> f32 {
        match self {
            Self::U8(s) => f32::from(s[idx]) * INV_255_F32,
            Self::F32(s) => s[idx],
        }
    }

    fn check_finite(&self) -> Result<(), AfqwError> {
        if let Self::F32(s) = self {
            if s.iter().any(|v| !v.is_finite()) {
                return Err(AfqwError::NonFiniteValue);
            }
        }
        Ok(())
    }
}

/// Single-sample input bundle for [`AfqwModel::forward_physics_res`].
#[derive(Debug, Clone, Copy)]
pub struct PhysicsResInput<'a> {
    /// Scalar feature vector of length `arch.in_dim`.
    pub x: &'a [f32],
    /// When `true`, applies embedded `feat_norm` (`clip((x - mean) / std, -10, 10)`).
    pub apply_feat_norm: bool,
    /// Spatial tensor matching `arch.spatial_shape()` (NWC for `split_pupil`,
    /// NHWC for `defocus2`/`defocus3`/`scenenet`).
    pub img: AfqwSpatialInput<'a>,
    /// Conditioning vector of length `arch.cond_dim` (`[roi_x, roi_y, ...]`).
    pub cond: &'a [f32],
    /// Causal physics anchor defocus in micrometers (`z_subj - z_opt`).
    pub anchor_mu_um: f64,
    /// Causal physics anchor uncertainty scale in micrometers (`> 0`).
    pub anchor_sig_um: f64,
}

/// Output of [`AfqwModel::forward_mlp`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AfqwMlpOutput {
    pub outputs: [f64; AFQW_OUT_DIM],
    pub active_experts: [u8; AFQW_MAX_EXPERTS],
    pub n_active_experts: usize,
    pub mu_defocus_um: f64,
    pub b_raw_um: f64,
    pub b_cal_um: f64,
}

impl AfqwMlpOutput {
    #[inline]
    pub fn active_experts(&self) -> &[u8] {
        &self.active_experts[..self.n_active_experts]
    }
}

/// Decoded, calibrated output of [`AfqwModel::forward_physics_res`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AfqwPrediction {
    /// Raw normalized outputs (`[mu_norm, log_sigma, ...]`, length `out_dim`).
    pub raw: [f32; AFQW_OUT_DIM],
    pub out_dim: usize,
    /// Predicted signed defocus in micrometers (`mu_norm * defocus_scale_um`).
    pub mu_defocus_um: f64,
    /// Uncalibrated Laplace-MAD-equivalent scale `exp(log_sigma) * defocus_scale_um`.
    pub b_raw_um: f64,
    /// Post-hoc calibrated Laplace-MAD-equivalent scale (`SigmaCalibration::apply_scalar`).
    pub b_cal_um: f64,
    /// Student-t scale parameter `b_cal_um / mad_factor` (equals `b_cal_um` for
    /// Laplace and for Student-t `df = 4`).
    pub scale_um: f64,
    /// Loss family declared by the model's calibration/architecture.
    pub loss_kind: AfqwLossKind,
    /// Student-t degrees of freedom (`> 1.0`).
    pub student_t_df: f64,
    /// Selected expert indices (length `n_active_experts`).
    pub active_experts: [u8; AFQW_MAX_EXPERTS],
    pub n_active_experts: usize,
}

impl AfqwPrediction {
    #[inline]
    pub fn raw(&self) -> &[f32] {
        &self.raw[..self.out_dim]
    }

    #[inline]
    pub fn active_experts(&self) -> &[u8] {
        &self.active_experts[..self.n_active_experts]
    }
}

#[inline]
fn same_pad_lo(in_len: usize, k: usize, stride: usize) -> (usize, usize) {
    let out_len = in_len.div_ceil(stride);
    let needed = (out_len - 1) * stride + k;
    let pad_total = needed.saturating_sub(in_len);
    (out_len, pad_total / 2)
}

#[inline]
fn gelu_approx_f32(x: f32) -> f32 {
    let x3 = x * x * x;
    let inner = SQRT_2_OVER_PI_F32 * (x + GELU_COEFF_F32 * x3);
    0.5 * x * (1.0 + tanh_f32(inner))
}

#[inline]
fn dot_row_f32(t: &AfqwTensor<'_>, row: usize, x: &[f32]) -> f32 {
    let cols = t.cols;
    let base = row * cols;
    let s = t.scale_f32(row);
    let mut acc = 0.0f32;
    if t.bits == 8 {
        let w = &t.raw_weights()[base..base + cols];
        for (&wb, &xv) in w.iter().zip(x.iter()) {
            acc += f32::from(wb as i8) * xv;
        }
    } else {
        for (c, &xv) in x.iter().enumerate() {
            acc += f32::from(t.quant_at_flat(base + c)) * xv;
        }
    }
    acc * s + t.bias_f32(row)
}

fn matvec_f32(t: &AfqwTensor<'_>, x: &[f32], out: &mut [f32], relu: bool) {
    for (r, dst) in out.iter_mut().enumerate().take(t.rows) {
        let v = dot_row_f32(t, r, x);
        *dst = if relu && v <= 0.0 { 0.0 } else { v };
    }
}

fn matvec_f64(t: &AfqwTensor<'_>, x: &[f64], out: &mut [f64], relu: bool) {
    let cols = t.cols;
    for (r, dst) in out.iter_mut().enumerate().take(t.rows) {
        let base = r * cols;
        let s = f64::from(t.scale_f32(r));
        // Neumaier compensated summation closely mirrors Python `math.fsum`.
        let mut sum = 0.0f64;
        let mut comp = 0.0f64;
        if t.bits == 8 {
            let w = &t.raw_weights()[base..base + cols];
            for (&wb, &xv) in w.iter().zip(x.iter()) {
                let term = (f64::from(wb as i8) * s) * xv;
                let next = sum + term;
                if sum.abs() >= term.abs() {
                    comp += (sum - next) + term;
                } else {
                    comp += (term - next) + sum;
                }
                sum = next;
            }
        } else {
            for (c, &xv) in x.iter().enumerate() {
                let term = (f64::from(t.quant_at_flat(base + c)) * s) * xv;
                let next = sum + term;
                if sum.abs() >= term.abs() {
                    comp += (sum - next) + term;
                } else {
                    comp += (term - next) + sum;
                }
                sum = next;
            }
        }
        let v = t.bias_f64(r) + (sum + comp);
        *dst = if relu && v <= 0.0 { 0.0 } else { v };
    }
}

fn select_top_k_f64(probs: &[f64], k: usize, top_k: usize) -> [u8; AFQW_MAX_EXPERTS] {
    let mut order = [0u8; AFQW_MAX_EXPERTS];
    for (i, slot) in order.iter_mut().enumerate().take(k) {
        *slot = i as u8;
    }
    // Stable insertion sort by `(-prob, idx)` for deterministic tie-breaking.
    for i in 1..k {
        let cur = order[i];
        let cp = probs[usize::from(cur)];
        let mut j = i;
        while j > 0 {
            let prev = order[j - 1];
            let pp = probs[usize::from(prev)];
            if cp > pp || (cp == pp && cur < prev) {
                order[j] = prev;
                j -= 1;
            } else {
                break;
            }
        }
        order[j] = cur;
    }
    let mut out = [0u8; AFQW_MAX_EXPERTS];
    out[..top_k].copy_from_slice(&order[..top_k]);
    out
}

pub(super) fn mlp_arena_f64_len(arch: &AfqwArch) -> Result<usize, AfqwError> {
    if arch.arch_kind != AfqwArchKind::Mlp {
        return Err(AfqwError::InvalidArch("expected mlp architecture"));
    }
    let h = arch.hidden_dim;
    let need = if arch.is_moe() {
        // h1 + h2 + mid + e_out
        add_u(mul_u(3, h)?, arch.expert_dim)?
    } else {
        mul_u(2, h)?
    };
    if need > AFQW_MAX_ARENA_F32 {
        return Err(AfqwError::CapacityExceeded("mlp arena"));
    }
    Ok(need)
}

pub(super) fn forward_mlp(
    model: &AfqwModel<'_>,
    x: &[f64],
    arena: &mut [f64],
) -> Result<AfqwMlpOutput, AfqwError> {
    let arch = &model.arch;
    let need = mlp_arena_f64_len(arch)?;
    if arena.len() < need {
        return Err(AfqwError::ArenaTooSmall {
            need,
            got: arena.len(),
        });
    }
    if x.len() != arch.in_dim {
        return Err(AfqwError::InvalidInput("MLP input length != arch.in_dim"));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(AfqwError::NonFiniteValue);
    }

    let h = arch.hidden_dim;
    let mut outputs = [0.0f64; AFQW_OUT_DIM];
    let mut active_experts = [0u8; AFQW_MAX_EXPERTS];
    let n_active_experts;

    if !arch.is_moe() {
        // Canonical tensor order: [stem, body, head].
        let (h1, rest) = arena[..need].split_at_mut(h);
        let h2 = &mut rest[..h];
        matvec_f64(&model.tensors[0], x, h1, true);
        matvec_f64(&model.tensors[1], h1, h2, true);
        matvec_f64(&model.tensors[2], h2, &mut outputs, false);
        active_experts[0] = 0;
        n_active_experts = 1;
    } else {
        // Canonical tensor order: [stem, router, (fc1, fc2)*K, head].
        let k = arch.num_experts;
        let tk = arch.top_k;
        let (h1, rest) = arena[..need].split_at_mut(h);
        let (h2, rest) = rest.split_at_mut(h);
        let (mid, e_out) = rest.split_at_mut(arch.expert_dim);

        matvec_f64(&model.tensors[0], x, h1, true);
        let mut logits = [0.0f64; AFQW_MAX_EXPERTS];
        matvec_f64(&model.tensors[1], h1, &mut logits[..k], false);
        let mut max_l = f64::NEG_INFINITY;
        for &v in &logits[..k] {
            if !v.is_finite() {
                return Err(AfqwError::NonFiniteValue);
            }
            if v > max_l {
                max_l = v;
            }
        }
        let mut probs = [0.0f64; AFQW_MAX_EXPERTS];
        let mut sum_e = 0.0f64;
        for (p, &v) in probs[..k].iter_mut().zip(logits[..k].iter()) {
            let ev = exp_f64(v - max_l);
            *p = ev;
            sum_e += ev;
        }
        if !sum_e.is_finite() || sum_e <= 0.0 {
            return Err(AfqwError::NonFiniteValue);
        }
        let inv = 1.0 / sum_e;
        for p in &mut probs[..k] {
            *p *= inv;
        }
        active_experts = select_top_k_f64(&probs, k, tk);
        n_active_experts = tk;
        let inv_w = if tk == 1 {
            1.0
        } else {
            let w_sum: f64 = active_experts[..tk]
                .iter()
                .map(|&e| probs[usize::from(e)])
                .sum();
            if w_sum > 1e-12 {
                1.0 / w_sum
            } else {
                1.0 / (tk as f64)
            }
        };
        h2.copy_from_slice(h1);
        for &e_u8 in &active_experts[..tk] {
            let e = usize::from(e_u8);
            let gate = if tk == 1 && arch.unit_gate_top1 {
                1.0
            } else {
                probs[e] * inv_w
            };
            matvec_f64(&model.tensors[2 + 2 * e], h1, mid, true);
            matvec_f64(&model.tensors[2 + 2 * e + 1], mid, e_out, false);
            for (dst, &ev) in h2.iter_mut().zip(e_out.iter()) {
                *dst += gate * ev;
            }
        }
        matvec_f64(&model.tensors[2 + 2 * k], h2, &mut outputs, false);
    }

    if outputs.iter().any(|v| !v.is_finite()) {
        return Err(AfqwError::NonFiniteValue);
    }
    let scale = arch.defocus_scale_um;
    let mu_defocus_um = outputs[0] * scale;
    let ls = outputs[1].clamp(AFQW_LOG_SIGMA_MIN, AFQW_LOG_SIGMA_MAX);
    let b_raw_um = exp_f64(ls) * scale;
    let b_cal_um = model.calibration.apply_scalar(b_raw_um)?;
    if !mu_defocus_um.is_finite() || !b_raw_um.is_finite() {
        return Err(AfqwError::NonFiniteValue);
    }
    Ok(AfqwMlpOutput {
        outputs,
        active_experts,
        n_active_experts,
        mu_defocus_um,
        b_raw_um,
        b_cal_um,
    })
}

struct PhysArenaLayout {
    trunk_in: usize,
    enc_out: usize,
    buf_cap: usize,
    aux_cap: usize,
    total: usize,
}

fn physics_res_layout(arch: &AfqwArch) -> Result<PhysArenaLayout, AfqwError> {
    if arch.arch_kind != AfqwArchKind::PhysicsRes {
        return Err(AfqwError::InvalidArch("expected physics_res architecture"));
    }
    let kind = arch
        .afds_kind
        .ok_or(AfqwError::InvalidArch("missing afds_kind"))?;
    let sp = arch.spatial_shape();
    let spec = physics_res_encoder_spec(kind, sp, arch.base_c, arch.cond_dim)?;
    let c0 = arch.base_c;
    let chs = [c0, 2 * c0, 2 * c0];
    let (buf_cap, aux_cap) = match kind {
        AfdsKind::SplitPupil => {
            let mut w_cur = sp[0];
            let mut ci = sp[1];
            let mut max_b = mul_u(w_cur, ci)?;
            for &co in &chs {
                let w_out = w_cur.div_ceil(2);
                max_b = max_b.max(mul_u(w_out, ci)?).max(mul_u(w_out, co)?);
                w_cur = w_out;
                ci = co;
            }
            (max_b, 0usize)
        }
        AfdsKind::Defocus2 | AfdsKind::Defocus3 => {
            let mut h_cur = sp[0] / 2;
            let mut w_cur = sp[1] / 2;
            let t_len = sp[2];
            let mut ci = 1 + t_len + 2 * (t_len - 1) + 3;
            let mut max_b = mul_u(mul_u(h_cur, w_cur)?, ci)?;
            for (&co, &st) in chs.iter().zip([2usize, 2, 1].iter()) {
                let h_out = h_cur.div_ceil(st);
                let w_out = w_cur.div_ceil(st);
                let hw = mul_u(h_out, w_out)?;
                max_b = max_b.max(mul_u(hw, ci)?).max(mul_u(hw, co)?);
                h_cur = h_out;
                w_cur = w_out;
                ci = co;
            }
            (max_b, 0usize)
        }
        AfdsKind::SceneNet => {
            let ci = add_u(sp[2], 7)?;
            let mut h_cur = sp[0].div_ceil(4);
            let mut w_cur = sp[1].div_ceil(4);
            let mut max_b = mul_u(mul_u(h_cur, w_cur)?, chs[0])?;
            for (si, &co) in chs.iter().enumerate() {
                if si > 0 {
                    let prev_c = chs[si - 1];
                    h_cur = h_cur.div_ceil(2);
                    w_cur = w_cur.div_ceil(2);
                    let hw = mul_u(h_cur, w_cur)?;
                    max_b = max_b.max(mul_u(hw, prev_c)?).max(mul_u(hw, co)?);
                }
            }
            let patch = mul_u(16, ci)?;
            // Per-stage aux: film (2*co) + mid (2*co) + ln_px (co) + out_px (co) = 6 * max_co.
            let stage_aux = mul_u(6, chs[2])?;
            (max_b, patch.max(stage_aux))
        }
    };
    let trunk_in = add_u(arch.in_dim, spec.enc_out)?;
    let enc_work = add_u(mul_u(2, buf_cap)?, aux_cap)?;
    // Trunk work reuses the encoder scratch region: h1 + h2 + mid + e_out.
    let trunk_work = add_u(mul_u(3, arch.hidden_dim)?, arch.expert_dim)?;
    let total = add_u(trunk_in, enc_work.max(trunk_work))?;
    if total > AFQW_MAX_ARENA_F32 {
        return Err(AfqwError::CapacityExceeded("physics_res arena"));
    }
    Ok(PhysArenaLayout {
        trunk_in,
        enc_out: spec.enc_out,
        buf_cap,
        aux_cap,
        total,
    })
}

pub(super) fn physics_res_arena_f32_len(arch: &AfqwArch) -> Result<usize, AfqwError> {
    Ok(physics_res_layout(arch)?.total)
}

#[inline]
fn edge_grad_lap_at(
    img: &AfqwSpatialInput<'_>,
    dims: (usize, usize, usize),
    y: usize,
    x: usize,
    c: usize,
) -> (f32, f32, f32) {
    let (h, w, ch) = dims;
    let ym = y.saturating_sub(1);
    let yp = (y + 1).min(h - 1);
    let xm = x.saturating_sub(1);
    let xp = (x + 1).min(w - 1);
    let at = |yy: usize, xx: usize| img.get_scaled((yy * w + xx) * ch + c);
    let zc = at(y, x);
    let zl = at(y, xm);
    let zr = at(y, xp);
    let zu = at(ym, x);
    let zd = at(yp, x);
    let gx = 0.5 * (zr - zl);
    let gy = 0.5 * (zd - zu);
    let lap = zu + zd + zl + zr - 4.0 * zc;
    (zc, gx * gx + gy * gy, lap * lap)
}

fn dw1d_same(
    src: &[f32],
    w_in: usize,
    t: &AfqwTensor<'_>,
    stride: usize,
    dst: &mut [f32],
    relu: bool,
) -> usize {
    let ci = t.rows;
    let kw = t.cols;
    let (w_out, px0) = same_pad_lo(w_in, kw, stride);
    for ox in 0..w_out {
        let out_row = &mut dst[ox * ci..(ox + 1) * ci];
        let base_x = ox * stride;
        for (c, slot) in out_row.iter_mut().enumerate() {
            let s = t.scale_f32(c);
            let wb = c * kw;
            let mut acc = 0.0f32;
            for kx in 0..kw {
                let p = base_x + kx;
                if p >= px0 && p - px0 < w_in {
                    let ix = p - px0;
                    acc += src[ix * ci + c] * f32::from(t.quant_at_flat(wb + kx));
                }
            }
            let v = acc * s + t.bias_f32(c);
            *slot = if relu && v <= 0.0 { 0.0 } else { v };
        }
    }
    w_out
}

struct Dw2dCfg {
    h_in: usize,
    w_in: usize,
    kh: usize,
    stride: usize,
    relu: bool,
}

fn dw2d_same(src: &[f32], t: &AfqwTensor<'_>, cfg: Dw2dCfg, dst: &mut [f32]) -> (usize, usize) {
    let ci = t.rows;
    let kh = cfg.kh;
    let kk = kh * kh;
    let (h_out, py0) = same_pad_lo(cfg.h_in, kh, cfg.stride);
    let (w_out, px0) = same_pad_lo(cfg.w_in, kh, cfg.stride);
    for oy in 0..h_out {
        let by = oy * cfg.stride;
        for ox in 0..w_out {
            let bx = ox * cfg.stride;
            let out_px = &mut dst[(oy * w_out + ox) * ci..(oy * w_out + ox + 1) * ci];
            for (c, slot) in out_px.iter_mut().enumerate() {
                let s = t.scale_f32(c);
                let wb = c * kk;
                let mut acc = 0.0f32;
                for ky in 0..kh {
                    let py = by + ky;
                    if py < py0 || py - py0 >= cfg.h_in {
                        continue;
                    }
                    let iy = py - py0;
                    let row_off = iy * cfg.w_in * ci;
                    let k_off = wb + ky * kh;
                    for kx in 0..kh {
                        let px = bx + kx;
                        if px >= px0 && px - px0 < cfg.w_in {
                            let ix = px - px0;
                            acc +=
                                src[row_off + ix * ci + c] * f32::from(t.quant_at_flat(k_off + kx));
                        }
                    }
                }
                let v = acc * s + t.bias_f32(c);
                *slot = if cfg.relu && v <= 0.0 { 0.0 } else { v };
            }
        }
    }
    (h_out, w_out)
}

fn pw_nhwc(src: &[f32], n_px: usize, t: &AfqwTensor<'_>, dst: &mut [f32], relu: bool) {
    let ci = t.cols;
    let co = t.rows;
    for p in 0..n_px {
        matvec_f32(
            t,
            &src[p * ci..(p + 1) * ci],
            &mut dst[p * co..(p + 1) * co],
            relu,
        );
    }
}

fn pool_mean_max(src: &[f32], n_px: usize, ci: usize, out: &mut [f32]) {
    let (mean_out, max_out) = out.split_at_mut(ci);
    mean_out.fill(0.0);
    max_out.fill(f32::NEG_INFINITY);
    for p in 0..n_px {
        let px = &src[p * ci..(p + 1) * ci];
        for ((m, mx), &v) in mean_out.iter_mut().zip(max_out.iter_mut()).zip(px.iter()) {
            *m += v;
            if v > *mx {
                *mx = v;
            }
        }
    }
    let inv = 1.0 / (n_px as f32);
    for m in mean_out.iter_mut() {
        *m *= inv;
    }
}

fn encode_split_pupil(
    tensors: &[AfqwTensor<'_>],
    sp: &[usize],
    img: &AfqwSpatialInput<'_>,
    buf_a: &mut [f32],
    buf_b: &mut [f32],
    enc_out: &mut [f32],
) {
    let mut w_cur = sp[0];
    let mut ci = sp[1];
    let n0 = w_cur * ci;
    match img {
        AfqwSpatialInput::F32(s) => buf_a[..n0].copy_from_slice(s),
        // `train.py:519` casts `split_pupil` `img.astype(jnp.float32)` without `/ 255.0`.
        AfqwSpatialInput::U8(s) => {
            for (dst, &v) in buf_a[..n0].iter_mut().zip(s.iter()) {
                *dst = f32::from(v);
            }
        }
    }
    for i in 0..3 {
        let dw = &tensors[2 * i];
        let pw = &tensors[2 * i + 1];
        let w_out = dw1d_same(&buf_a[..w_cur * ci], w_cur, dw, 2, buf_b, true);
        pw_nhwc(&buf_b[..w_out * ci], w_out, pw, buf_a, true);
        w_cur = w_out;
        ci = pw.rows;
    }
    pool_mean_max(&buf_a[..w_cur * ci], w_cur, ci, enc_out);
}

#[inline]
fn linspace_m1_p1(i: usize, n: usize) -> f32 {
    if n <= 1 {
        -1.0
    } else {
        -1.0 + 2.0 * (i as f32) / ((n - 1) as f32)
    }
}

fn encode_defocus(
    tensors: &[AfqwTensor<'_>],
    sp: &[usize],
    img: &AfqwSpatialInput<'_>,
    buf_a: &mut [f32],
    buf_b: &mut [f32],
    enc_out: &mut [f32],
) {
    let (hi, wi, t_len) = (sp[0], sp[1], sp[2]);
    let h2 = hi / 2;
    let w2 = wi / 2;
    let ci0 = 1 + t_len + 2 * (t_len - 1) + 3;
    for y2 in 0..h2 {
        let yy = linspace_m1_p1(y2, h2);
        for x2 in 0..w2 {
            let xx = linspace_m1_p1(x2, w2);
            let mut zp_last = 0.0f32;
            let mut lg = [0.0f32; 3];
            let mut ll = [0.0f32; 3];
            for t in 0..t_len {
                let mut sz = 0.0f32;
                let mut sg = 0.0f32;
                let mut sl = 0.0f32;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let (zc, g2, l2) =
                            edge_grad_lap_at(img, (hi, wi, t_len), 2 * y2 + dy, 2 * x2 + dx, t);
                        sz += zc;
                        sg += g2;
                        sl += l2;
                    }
                }
                if t + 1 == t_len {
                    zp_last = 0.25 * sz;
                }
                lg[t] = ln_f32(0.25 * sg + 1e-6);
                ll[t] = ln_f32(0.25 * sl + 1e-6);
            }
            let dst = &mut buf_a[(y2 * w2 + x2) * ci0..(y2 * w2 + x2 + 1) * ci0];
            let mut p = 0usize;
            dst[p] = zp_last - 0.5;
            p += 1;
            for &v in &lg[..t_len] {
                dst[p] = v / 6.0;
                p += 1;
            }
            for t in 0..(t_len - 1) {
                dst[p] = (lg[t + 1] - lg[t]) / 3.0;
                p += 1;
            }
            for t in 0..(t_len - 1) {
                dst[p] = (ll[t + 1] - ll[t]) / 3.0;
                p += 1;
            }
            dst[p] = (ll[t_len - 1] - lg[t_len - 1]) / 4.0;
            dst[p + 1] = xx;
            dst[p + 2] = yy;
        }
    }

    let (mut h_cur, mut w_cur, mut ci) = (h2, w2, ci0);
    for (i, &st) in [2usize, 2, 1].iter().enumerate() {
        let dw = &tensors[2 * i];
        let pw = &tensors[2 * i + 1];
        let (h_out, w_out) = dw2d_same(
            &buf_a[..h_cur * w_cur * ci],
            dw,
            Dw2dCfg {
                h_in: h_cur,
                w_in: w_cur,
                kh: 3,
                stride: st,
                relu: true,
            },
            buf_b,
        );
        let hw = h_out * w_out;
        pw_nhwc(&buf_b[..hw * ci], hw, pw, buf_a, true);
        h_cur = h_out;
        w_cur = w_out;
        ci = pw.rows;
    }
    pool_mean_max(&buf_a[..h_cur * w_cur * ci], h_cur * w_cur, ci, enc_out);
}

fn pool_scene_stage(fm: &[f32], dims: (usize, usize, usize), rx: f32, ry: f32, out: &mut [f32]) {
    let (fh, fw, co) = dims;
    let (mean_out, roi_out) = out.split_at_mut(co);
    mean_out.fill(0.0);
    roi_out.fill(0.0);
    let inv_2s2 = 1.0 / (2.0 * 0.18_f32 * 0.18_f32);
    let mut w_sum = 0.0f32;
    for y in 0..fh {
        let fy = (y as f32 + 0.5) / (fh as f32);
        let dy = fy - ry;
        for x in 0..fw {
            let fx = (x as f32 + 0.5) / (fw as f32);
            let dx = fx - rx;
            let wt = exp_f32(-(dx * dx + dy * dy) * inv_2s2);
            w_sum += wt;
            let px = &fm[(y * fw + x) * co..(y * fw + x + 1) * co];
            for ((m, r), &v) in mean_out.iter_mut().zip(roi_out.iter_mut()).zip(px.iter()) {
                *m += v;
                *r += v * wt;
            }
        }
    }
    let inv_n = 1.0 / ((fh * fw) as f32);
    let inv_w = 1.0 / w_sum.max(1e-8);
    for m in mean_out.iter_mut() {
        *m *= inv_n;
    }
    for r in roi_out.iter_mut() {
        *r *= inv_w;
    }
}

struct SceneWork<'a> {
    buf_a: &'a mut [f32],
    buf_b: &'a mut [f32],
    aux: &'a mut [f32],
    enc_out: &'a mut [f32],
}

fn encode_scenenet(
    tensors: &[AfqwTensor<'_>],
    sp: &[usize],
    img: &AfqwSpatialInput<'_>,
    cond: &[f32],
    work: SceneWork<'_>,
) {
    let (hi, wi, c_raw) = (sp[0], sp[1], sp[2]);
    let ci = c_raw + 7;
    let rx = cond[0];
    let ry = cond[1];
    let inv_2s2 = 1.0 / (2.0 * 0.12_f32 * 0.12_f32);
    let stem = &tensors[0];
    let c1 = stem.rows;
    let (ho, py0) = same_pad_lo(hi, 4, 4);
    let (wo, px0) = same_pad_lo(wi, 4, 4);
    let patch_len = 16 * ci;
    let patch = &mut work.aux[..patch_len];

    // Stream 4x4 stride-4 SAME stem patches directly from `img` (zero full-res
    // `H x W x (C+7)` allocation; exact match to patchify GEMM & SAME conv).
    for oy in 0..ho {
        for ox in 0..wo {
            for ky in 0..4 {
                let py = oy * 4 + ky;
                for kx in 0..4 {
                    let px = ox * 4 + kx;
                    let cell = &mut patch[(ky * 4 + kx) * ci..(ky * 4 + kx + 1) * ci];
                    if py < py0 || py - py0 >= hi || px < px0 || px - px0 >= wi {
                        cell.fill(0.0);
                        continue;
                    }
                    let iy = py - py0;
                    let ix = px - px0;
                    let (z0, g2, l2) = edge_grad_lap_at(img, (hi, wi, c_raw), iy, ix, 0);
                    cell[0] = z0 - 0.5;
                    let base = (iy * wi + ix) * c_raw;
                    for (c, slot) in cell.iter_mut().enumerate().take(c_raw).skip(1) {
                        *slot = img.get_scaled(base + c) - 0.5;
                    }
                    let y01 = (iy as f32 + 0.5) / (hi as f32);
                    let x01 = (ix as f32 + 0.5) / (wi as f32);
                    let dx = x01 - rx;
                    let dy = y01 - ry;
                    cell[c_raw] = ln_f32(g2 + 1e-6) / 6.0;
                    cell[c_raw + 1] = ln_f32(l2 + 1e-6) / 6.0;
                    cell[c_raw + 2] = 2.0 * x01 - 1.0;
                    cell[c_raw + 3] = 2.0 * y01 - 1.0;
                    cell[c_raw + 4] = dx;
                    cell[c_raw + 5] = dy;
                    cell[c_raw + 6] = exp_f32(-(dx * dx + dy * dy) * inv_2s2);
                }
            }
            let out_px = &mut work.buf_a[(oy * wo + ox) * c1..(oy * wo + ox + 1) * c1];
            matvec_f32(stem, patch, out_px, false);
        }
    }

    let (mut h_cur, mut w_cur, mut c_cur) = (ho, wo, c1);
    let mut ti = 1usize;
    let mut pool_off = 0usize;
    for si in 0..3 {
        if si > 0 {
            let ds_dw = &tensors[ti];
            let ds_pw = &tensors[ti + 1];
            ti += 2;
            let (hn, wn) = dw2d_same(
                &work.buf_a[..h_cur * w_cur * c_cur],
                ds_dw,
                Dw2dCfg {
                    h_in: h_cur,
                    w_in: w_cur,
                    kh: 2,
                    stride: 2,
                    relu: false,
                },
                work.buf_b,
            );
            let hw = hn * wn;
            pw_nhwc(&work.buf_b[..hw * c_cur], hw, ds_pw, work.buf_a, false);
            h_cur = hn;
            w_cur = wn;
            c_cur = ds_pw.rows;
        }
        let dw = &tensors[ti];
        let ln = &tensors[ti + 1];
        let pw1 = &tensors[ti + 2];
        let pw2 = &tensors[ti + 3];
        let film_t = &tensors[ti + 4];
        ti += 5;

        let co = c_cur;
        let mid_c = 2 * co;
        let hw = h_cur * w_cur;
        let _ = dw2d_same(
            &work.buf_a[..hw * co],
            dw,
            Dw2dCfg {
                h_in: h_cur,
                w_in: w_cur,
                kh: 5,
                stride: 1,
                relu: false,
            },
            work.buf_b,
        );

        let (film, rest) = work.aux[..6 * co].split_at_mut(mid_c);
        let (mid_px, rest) = rest.split_at_mut(mid_c);
        let (ln_px, out_px) = rest.split_at_mut(co);
        matvec_f32(film_t, cond, film, false);
        let (gam, bet) = film.split_at(co);
        let inv_co = 1.0 / (co as f32);

        for p in 0..hw {
            let u_px = &work.buf_b[p * co..(p + 1) * co];
            let mut sum = 0.0f32;
            for &v in u_px {
                sum += v;
            }
            let um = sum * inv_co;
            let mut vsum = 0.0f32;
            for &v in u_px {
                let d = v - um;
                vsum += d * d;
            }
            let rstd = 1.0 / sqrt_f32(vsum * inv_co + 1e-5);
            for (c, (dst, &v)) in ln_px.iter_mut().zip(u_px.iter()).enumerate() {
                let lw = f32::from(ln.quant_at_flat(c)) * ln.scale_f32(c);
                *dst = (v - um) * rstd * lw + ln.bias_f32(c);
            }
            matvec_f32(pw1, ln_px, mid_px, false);
            for v in mid_px.iter_mut() {
                *v = gelu_approx_f32(*v);
            }
            matvec_f32(pw2, mid_px, out_px, false);
            let z_px = &mut work.buf_a[p * co..(p + 1) * co];
            for ((z, &u), (&g, &b)) in z_px
                .iter_mut()
                .zip(out_px.iter())
                .zip(gam.iter().zip(bet.iter()))
            {
                *z += u * (1.0 + g) + b;
            }
        }

        if si >= 1 {
            pool_scene_stage(
                &work.buf_a[..hw * co],
                (h_cur, w_cur, co),
                rx,
                ry,
                &mut work.enc_out[pool_off..pool_off + 2 * co],
            );
            pool_off += 2 * co;
        }
    }
}

pub(super) fn forward_physics_res(
    model: &AfqwModel<'_>,
    input: &PhysicsResInput<'_>,
    arena: &mut [f32],
) -> Result<AfqwPrediction, AfqwError> {
    let arch = &model.arch;
    let layout = physics_res_layout(arch)?;
    if arena.len() < layout.total {
        return Err(AfqwError::ArenaTooSmall {
            need: layout.total,
            got: arena.len(),
        });
    }
    let kind = arch
        .afds_kind
        .ok_or(AfqwError::InvalidArch("missing afds_kind"))?;
    let sp = arch.spatial_shape();
    let expected_img: usize = sp.iter().product();
    if input.x.len() != arch.in_dim {
        return Err(AfqwError::InvalidInput("x length != arch.in_dim"));
    }
    if input.img.len() != expected_img {
        return Err(AfqwError::InvalidInput("img length != prod(spatial_shape)"));
    }
    if input.cond.len() != arch.cond_dim {
        return Err(AfqwError::InvalidInput("cond length != arch.cond_dim"));
    }
    if !input.anchor_mu_um.is_finite() || !input.anchor_sig_um.is_finite() {
        return Err(AfqwError::NonFiniteValue);
    }
    if input.cond.iter().any(|v| !v.is_finite()) {
        return Err(AfqwError::NonFiniteValue);
    }
    input.img.check_finite()?;

    let (trunk_buf, work) = arena[..layout.total].split_at_mut(layout.trunk_in);
    let (x_dst, enc_dst) = trunk_buf.split_at_mut(arch.in_dim);
    if input.apply_feat_norm {
        model.normalize_features(input.x, x_dst)?;
    } else {
        for (&v, dst) in input.x.iter().zip(x_dst.iter_mut()) {
            if !v.is_finite() {
                return Err(AfqwError::NonFiniteValue);
            }
            *dst = v;
        }
    }

    let n_enc_layers = {
        let (buf_a, rest) = work.split_at_mut(layout.buf_cap);
        let (buf_b, rest) = rest.split_at_mut(layout.buf_cap);
        let aux = &mut rest[..layout.aux_cap];
        match kind {
            AfdsKind::SplitPupil => {
                encode_split_pupil(
                    &model.tensors[..6],
                    sp,
                    &input.img,
                    buf_a,
                    buf_b,
                    &mut enc_dst[..layout.enc_out],
                );
                6usize
            }
            AfdsKind::Defocus2 | AfdsKind::Defocus3 => {
                encode_defocus(
                    &model.tensors[..6],
                    sp,
                    &input.img,
                    buf_a,
                    buf_b,
                    &mut enc_dst[..layout.enc_out],
                );
                6usize
            }
            AfdsKind::SceneNet => {
                encode_scenenet(
                    &model.tensors[..20],
                    sp,
                    &input.img,
                    input.cond,
                    SceneWork {
                        buf_a,
                        buf_b,
                        aux,
                        enc_out: &mut enc_dst[..layout.enc_out],
                    },
                );
                20usize
            }
        }
    };

    let h = arch.hidden_dim;
    let k = arch.num_experts;
    let tk = arch.top_k;
    let (h1, rest) = work.split_at_mut(h);
    let (h2, rest) = rest.split_at_mut(h);
    let (mid, rest) = rest.split_at_mut(arch.expert_dim);
    let e_out = &mut rest[..h];

    let stem_idx = n_enc_layers;
    matvec_f32(&model.tensors[stem_idx], trunk_buf, h1, true);

    let mut active_experts = [0u8; AFQW_MAX_EXPERTS];
    let head_idx = if k == 1 {
        matvec_f32(&model.tensors[stem_idx + 1], h1, mid, true);
        matvec_f32(&model.tensors[stem_idx + 2], mid, e_out, false);
        for ((dst, &a), &b) in h2.iter_mut().zip(h1.iter()).zip(e_out.iter()) {
            *dst = a + b;
        }
        active_experts[0] = 0;
        stem_idx + 3
    } else {
        let router_idx = stem_idx + 1;
        let exp_base = stem_idx + 2;
        let mut logits = [0.0f32; AFQW_MAX_EXPERTS];
        matvec_f32(&model.tensors[router_idx], h1, &mut logits[..k], false);
        let mut max_l = f32::NEG_INFINITY;
        for &v in &logits[..k] {
            if !v.is_finite() {
                return Err(AfqwError::NonFiniteValue);
            }
            if v > max_l {
                max_l = v;
            }
        }
        let mut probs = [0.0f64; AFQW_MAX_EXPERTS];
        let mut sum_e = 0.0f64;
        for (p, &v) in probs[..k].iter_mut().zip(logits[..k].iter()) {
            let ev = f64::from(exp_f32(v - max_l));
            *p = ev;
            sum_e += ev;
        }
        if !sum_e.is_finite() || sum_e <= 0.0 {
            return Err(AfqwError::NonFiniteValue);
        }
        let inv = 1.0 / sum_e;
        for p in &mut probs[..k] {
            *p *= inv;
        }
        active_experts = select_top_k_f64(&probs, k, tk);
        let inv_w = if tk == 1 {
            1.0f32
        } else {
            let w_sum: f64 = active_experts[..tk]
                .iter()
                .map(|&e| probs[usize::from(e)])
                .sum();
            (1.0 / w_sum.max(1e-12)) as f32
        };
        h2.copy_from_slice(h1);
        for &e_u8 in &active_experts[..tk] {
            let e = usize::from(e_u8);
            let gate = if tk == 1 && arch.unit_gate_top1 {
                1.0f32
            } else {
                (probs[e] as f32) * inv_w
            };
            matvec_f32(&model.tensors[exp_base + 2 * e], h1, mid, true);
            matvec_f32(&model.tensors[exp_base + 2 * e + 1], mid, e_out, false);
            for (dst, &ev) in h2.iter_mut().zip(e_out.iter()) {
                *dst += gate * ev;
            }
        }
        exp_base + 2 * k
    };

    let out_dim = arch.out_dim;
    let mut head_raw = [0.0f32; AFQW_OUT_DIM + 1];
    matvec_f32(
        &model.tensors[head_idx],
        h2,
        &mut head_raw[..out_dim + 1],
        false,
    );
    if head_raw[..out_dim + 1].iter().any(|v| !v.is_finite()) {
        return Err(AfqwError::NonFiniteValue);
    }

    let scale = arch.defocus_scale_um;
    let anc_mu_norm = (input.anchor_mu_um / scale) as f32;
    let anc_ls = ln_f64(input.anchor_sig_um.max(1e-3) / scale)
        .clamp(AFQW_LOG_SIGMA_MIN, AFQW_LOG_SIGMA_MAX) as f32;
    let d_mu = head_raw[0];
    let d_ls = head_raw[1];
    let g_raw = head_raw[out_dim];
    let mu_norm = anc_mu_norm * (1.0 - tanh_f32(g_raw)) + d_mu;
    let ls = (anc_ls + d_ls).clamp(AFQW_LOG_SIGMA_MIN as f32, AFQW_LOG_SIGMA_MAX as f32);

    let mut raw = [0.0f32; AFQW_OUT_DIM];
    raw[0] = mu_norm;
    raw[1] = ls;
    if out_dim > 2 {
        raw[2..out_dim].copy_from_slice(&head_raw[2..out_dim]);
    }
    let mu_defocus_um = f64::from(mu_norm) * scale;
    let b_raw_um = exp_f64(f64::from(ls).clamp(AFQW_LOG_SIGMA_MIN, AFQW_LOG_SIGMA_MAX)) * scale;
    let b_cal_um = model.calibration.apply_scalar(b_raw_um)?;
    let loss_kind = model.calibration.loss_kind;
    let student_t_df = model.calibration.student_t_df;
    let scale_um = if loss_kind == AfqwLossKind::StudentT {
        b_cal_um / model.calibration.mad_factor
    } else {
        b_cal_um
    };
    if !mu_defocus_um.is_finite() || !b_raw_um.is_finite() || !scale_um.is_finite() {
        return Err(AfqwError::NonFiniteValue);
    }

    Ok(AfqwPrediction {
        raw,
        out_dim,
        mu_defocus_um,
        b_raw_um,
        b_cal_um,
        scale_um,
        loss_kind,
        student_t_df,
        active_experts,
        n_active_experts: tk,
    })
}
