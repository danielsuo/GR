#!/usr/bin/env python3
"""Observation-only ``AFDSHD02`` physics-informed feature extractors.

Implements:
  * ``H1`` (``split_pupil``): multi-row coherent/FG-selective ZNCC, causal
    low-light ``K in {1, 2, 4, 8}`` dark-stack denoising (obeying gyro-pan
    flush and recording exact extra-frame exposure/VD-slip latency), and
    causal 2-step ``(p_0, p_1)`` online phase-gain/backlash DR cancellation.
  * ``H2`` (``defocus2`` / ``defocus3``): native-resolution ``64x64`` ROI
    4-octave ``4x4`` sub-tile Lorentzian + pillbox-OTF (``jinc``) blur-ratio
    features and ``16x16`` spatial maps (strictly phase-masked).
  * ``H4`` (``subject_occ``): ``4x4`` sub-tile FG-vs-BG selector features
    combining native-ROI DfD cues with optional causal multi-row phase cues
    (phase-masked under ``physics_v2_base`` and on CDAF-only profiles).
"""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from af_common import (  # noqa: E402
    ADC_CLIP_NORM_DEFAULT,
    AFDS_NON_PHASE_SCALAR_COLS,
    DFD_LORENTZ_GRID_UM,
    DFD_OTF_GRID_UM,
    DFD_OTF_MAX_PSF_RADIUS_PX,
    H1_GAIN_GRID,
    PHASE_ADC_CLIP_U16_DEFAULT,
    PHASE_U16_PEDESTAL,
    PHASE_U16_SCALE,
    SUBTILE_FILTER_NORM_SQ,
    ZAF_RING_PAN_INVALIDATE_RAD_S,
    CameraProfile,
    FeatureMode,
    OracleLeakageError,
    PairMode,
    _analyze_corr_curve_np,
    _lorentz_pair_solve_np,
    _lorentz_triple_solve_np,
    _row_zncc_curve_np,
    compute_multiscale_zncc_np,
    extract_afds_physics_batch,
    import_af_dataset,
    nominal_opt_rel_um_np,
)

# ---------------------------------------------------------------------------
# AFDSHD02 physics-informed extractors (H1 multi-row/K<=8/2-step, H2 native
# pillbox-OTF & 4-octave sub-tile DfD, H4 4x4 sub-tile FG-vs-BG selector)
# ---------------------------------------------------------------------------

_JINC_LUT_CACHE: dict[str, Any] = {}
_OTF_PLAN_CACHE: dict[tuple[int, int, int], dict[str, Any]] = {}


def jinc_np(np: Any, x: Any) -> Any:
    """Exact circular-pillbox OTF ``2 * J_1(x) / x`` (``jinc(0) = 1``), pure NumPy."""
    ax = np.abs(np.asarray(x, dtype=np.float64))
    small = ax <= 8.0
    xs = np.where(small, ax, 0.0)
    u = -0.25 * xs * xs
    term = np.ones_like(xs)
    acc = np.ones_like(xs)
    for k in range(1, 22):
        term = term * (u / float(k * (k + 1)))
        acc = acc + term

    xl = np.where(small, 8.0, ax)
    inv_x = 1.0 / xl
    # Hankel asymptotic expansion for J_1(x) (DLMF 10.17.3, 4*nu^2 = 4).
    p_sum = np.ones_like(xl)
    q_sum = np.zeros_like(xl)
    ak = np.ones_like(xl)
    for k in range(1, 8):
        ak = ak * ((4.0 - float((2 * k - 1) ** 2)) / float(8 * k)) * inv_x
        if k % 2 == 1:
            q_sum = q_sum + (ak if ((k - 1) // 2) % 2 == 0 else -ak)
        else:
            p_sum = p_sum + (ak if (k // 2) % 2 == 0 else -ak)
    chi = xl - 0.75 * math.pi
    j1 = np.sqrt(2.0 / (math.pi * xl)) * (p_sum * np.cos(chi) - q_sum * np.sin(chi))
    return np.where(small, acc, 2.0 * j1 * inv_x)


def _jinc_fast_np(np: Any, x: Any) -> Any:
    """Fast 8192-point linear-LUT ``jinc(|x|)`` on ``[0, 128]`` (max err < 1e-5)."""
    lut = _JINC_LUT_CACHE.get("lut")
    if lut is None:
        xg = np.linspace(0.0, 128.0, 8193, dtype=np.float64)
        lut = jinc_np(np, xg).astype(np.float32)
        _JINC_LUT_CACHE["lut"] = lut
    ax = np.clip(np.abs(x), 0.0, 128.0) * np.float32(8192.0 / 128.0)
    i0 = np.minimum(ax.astype(np.int32), 8191)
    frac = ax - i0.astype(np.float32)
    return lut[i0] + frac * (lut[i0 + 1] - lut[i0])


def _weighted_quantiles_np(
    np: Any,
    vals: Any,
    weights: Any,
    *,
    qs: tuple[float, ...] = (0.2, 0.5, 0.8),
    fallback: Any = 0.0,
) -> list[Any]:
    """Row-wise weighted quantiles over ``[N, M]`` with fallback when ``sum(w) == 0``."""
    n, m = vals.shape
    w = np.maximum(np.asarray(weights, dtype=np.float32), 0.0)
    v = np.asarray(vals, dtype=np.float32)
    order = np.argsort(v, axis=1)
    vs = np.take_along_axis(v, order, axis=1)
    ws = np.take_along_axis(w, order, axis=1)
    wsum = ws.sum(axis=1)
    ok = wsum > 1e-9
    cdf = (np.cumsum(ws, axis=1) - 0.5 * ws) / np.maximum(wsum[:, None], 1e-9)
    fb = np.broadcast_to(np.asarray(fallback, dtype=np.float32), (n,))
    ar = np.arange(n)
    out: list[Any] = []
    for q in qs:
        hit = cdf >= np.float32(q)
        idx = np.where(hit.any(axis=1), np.argmax(hit, axis=1), m - 1)
        out.append(np.where(ok, vs[ar, idx], fb).astype(np.float32))
    return out


def _per_row_zncc_np(
    np: Any,
    left: Any,
    right: Any,
    vl: Any,
    vr: Any,
    *,
    max_lag: int,
    var_n: Any,
    sym_pad: int | None = None,
) -> Any:
    """Per-row zero-mean, clip-masked, noise-regularized ZNCC ``[N, R, 2*max_lag+1]``."""
    n, n_rows, width = left.shape
    vn = np.asarray(var_n, dtype=np.float32)
    if vn.ndim == 1:
        vn = vn[:, None]
    use_sym = sym_pad is not None and width >= 2 * sym_pad + 8 and max_lag <= 2 * sym_pad
    out = np.zeros((n, n_rows, 2 * max_lag + 1), dtype=np.float32)
    for li, d in enumerate(range(-max_lag, max_lag + 1)):
        if use_sym and sym_pad is not None:
            dl = d // 2
            dr = d - dl
            zw = width - 2 * sym_pad
            ls, rs = sym_pad - dl, sym_pad + dr
            a, b = left[:, :, ls : ls + zw], right[:, :, rs : rs + zw]
            w = vl[:, :, ls : ls + zw] * vr[:, :, rs : rs + zw]
        elif d >= 0:
            cnt = width - d
            if cnt < 4:
                continue
            a, b = left[:, :, :cnt], right[:, :, d:]
            w = vl[:, :, :cnt] * vr[:, :, d:]
        else:
            cnt = width + d
            if cnt < 4:
                continue
            a, b = left[:, :, -d:], right[:, :, :cnt]
            w = vl[:, :, -d:] * vr[:, :, :cnt]
        ws = w.sum(axis=2)
        inv = 1.0 / np.maximum(ws, 1.0)
        am = (a - ((a * w).sum(axis=2) * inv)[:, :, None]) * w
        bm = (b - ((b * w).sum(axis=2) * inv)[:, :, None]) * w
        num = (am * bm).sum(axis=2)
        den_l = (am * am).sum(axis=2)
        den_r = (bm * bm).sum(axis=2)
        dof = np.maximum(ws - 1.0, 1.0)
        reg = 0.5 * dof * vn
        denom = np.sqrt(np.maximum((den_l + reg) * (den_r + reg), 1e-20))
        out[:, :, li] = np.where(ws >= 4.0, np.clip(num / denom, -1.0, 1.0), 0.0)
    return out


def _sample_lag_curve_np(np: Any, curve: Any, offset_lags: Any) -> tuple[Any, Any]:
    """Sample ``curve[..., d + offset_lags]`` via linear interp with zero-fill & mask."""
    n_lags = int(curve.shape[-1])
    base = np.arange(n_lags, dtype=np.float32)
    off = np.asarray(offset_lags, dtype=np.float32)
    while off.ndim < curve.ndim:
        off = off[..., None]
    pos = base.reshape((1,) * (curve.ndim - 1) + (n_lags,)) + off
    valid = (pos >= 0.0) & (pos <= float(n_lags - 1))
    pc = np.clip(pos, 0.0, float(n_lags - 1))
    i0 = np.minimum(np.floor(pc).astype(np.int32), max(0, n_lags - 2))
    i1 = np.minimum(i0 + 1, n_lags - 1)
    frac = pc - i0.astype(np.float32)
    v0 = np.take_along_axis(curve, i0, axis=-1)
    v1 = np.take_along_axis(curve, i1, axis=-1)
    out = np.where(valid, v0 + frac * (v1 - v0), 0.0).astype(np.float32)
    return out, valid.astype(np.float32)


def _resample_lags_np(np: Any, curve: Any, src_step: float, dst_lags_px: Any) -> Any:
    """Linearly resample ``curve[..., L_src]`` (centered, step ``src_step``) to ``dst_lags_px``."""
    l_src = int(curve.shape[-1])
    c_src = 0.5 * float(l_src - 1)
    pos = c_src + np.asarray(dst_lags_px, dtype=np.float32) / float(src_step)
    valid = (pos >= 0.0) & (pos <= float(l_src - 1))
    pc = np.clip(pos, 0.0, float(l_src - 1))
    i0 = np.minimum(np.floor(pc).astype(np.int32), max(0, l_src - 2))
    i1 = np.minimum(i0 + 1, l_src - 1)
    frac = (pc - i0.astype(np.float32))
    out = curve[..., i0] + frac * (curve[..., i1] - curve[..., i0])
    return np.where(valid, out, 0.0).astype(np.float32)


def _wiener_xcorr_1d_np(
    np: Any,
    ls: Any,
    rs: Any,
    vl: Any,
    vr: Any,
    *,
    var_n: Any,
    max_lag: int = 24,
) -> Any:
    """Band-matched 1D Wiener cross-correlation ``[N, 2*max_lag+1]`` (``R[x+d] ~ L[x]``)."""
    n, _, width = ls.shape
    if width < 8:
        return np.zeros((n, 2 * max_lag + 1), dtype=np.float32)
    win = np.hanning(width).astype(np.float32)
    wl = vl * win[None, None, :]
    wr = vr * win[None, None, :]
    lm = (ls * wl).sum(axis=2, keepdims=True) / np.maximum(wl.sum(axis=2, keepdims=True), 1e-6)
    rm = (rs * wr).sum(axis=2, keepdims=True) / np.maximum(wr.sum(axis=2, keepdims=True), 1e-6)
    xl = (ls - lm) * wl
    xr = (rs - rm) * wr
    nfft = 1 << int(math.ceil(math.log2(max(width + max_lag + 1, 64))))
    fl = np.fft.rfft(xl, n=nfft, axis=2)
    fr = np.fft.rfft(xr, n=nfft, axis=2)
    # R[x+d] ~ L[x] => fr(f) = fl(f) * exp(-i 2pi f d) => irfft(fr * conj(fl)) peaks at +d.
    s_rl = (fr * np.conj(fl)).sum(axis=1)
    s_ll = (fl.real * fl.real + fl.imag * fl.imag).sum(axis=1)
    s_rr = (fr.real * fr.real + fr.imag * fr.imag).sum(axis=1)
    w2 = 0.5 * ((wl * wl).sum(axis=(1, 2)) + (wr * wr).sum(axis=(1, 2)))
    pn = np.maximum(w2 * np.asarray(var_n, dtype=np.float32), 1e-12)[:, None]
    ps = np.maximum(0.5 * (s_ll + s_rr) - pn, 0.0)
    # SCOT/Wiener weight: suppresses pure-noise HF bins while keeping sharp peaks.
    wt = ps / np.maximum((ps + pn) * (ps + pn), 1e-24)
    wt[:, 0] = 0.0
    xc = np.fft.irfft(s_rl * wt, n=nfft, axis=1)
    norm = np.maximum(
        (wt[:, 1:-1] * np.sqrt(np.maximum(s_ll[:, 1:-1] * s_rr[:, 1:-1], 0.0))).sum(axis=1) * 2.0
        + wt[:, -1] * np.sqrt(np.maximum(s_ll[:, -1] * s_rr[:, -1], 0.0)),
        1e-20,
    ) / float(nfft)
    lags = np.arange(-max_lag, max_lag + 1) % nfft
    has_sig = (ps[:, 1:].sum(axis=1) > 0.05 * pn[:, 0])
    out = np.clip(xc[:, lags] / norm[:, None], -1.0, 1.0)
    return np.where(has_sig[:, None], out, 0.0).astype(np.float32)


def _pack_clip_u32_np(np: Any, clip_bool: Any, n_words: int) -> Any:
    """Pack boolean ``[N, R, W]`` mask into little-endian ``uint32`` ``[N, R, n_words]``."""
    n, r, w = clip_bool.shape
    pad = n_words * 32 - w
    cb = clip_bool.astype(np.uint8, copy=False)
    if pad > 0:
        cb = np.pad(cb, ((0, 0), (0, 0), (0, pad)))
    packed = np.packbits(np.ascontiguousarray(cb), axis=-1, bitorder="little")
    return np.ascontiguousarray(packed).view("<u4").astype(np.uint32, copy=False)


def _assemble_dark_stack_v2_np(
    np: Any,
    *,
    left_sum: Any,
    right_sum: Any,
    left_clip: Any,
    right_clip: Any,
    strip_meta: Any,
    left_stack: Any,
    right_stack: Any,
    stack_frame_meta: Any,
    stack_summary: Any,
    has_stack_mask: Any,
    stack_k: int,
) -> dict[str, Any]:
    """Assemble a strictly photon-honest ``K <= stack_k`` dark stack obeying pan flush.

    When ``reuse_slot0 == 1`` (``cur.stack_n == 1``), slot 0 is ``cur``'s exact
    photon draw, so summing slots ``0..k_avail`` uses exactly ``k_avail`` frames.
    When ``reuse_slot0 == 0`` (``cur.stack_n > 1``), we add only
    ``k_avail - cur.stack_n`` fresh slots onto ``cur.left_sum`` so total photons
    never exceed ``k_avail`` (zero free-photon double-counting).
    """
    if not (1 <= stack_k <= 8):
        raise ValueError(f"stack_k must be in 1..=8 (got {stack_k})")
    ls_cur = np.asarray(left_sum, dtype=np.uint32)
    rs_cur = np.asarray(right_sum, dtype=np.uint32)
    lc_cur = np.asarray(left_clip, dtype=np.uint32)
    rc_cur = np.asarray(right_clip, dtype=np.uint32)
    sm_cur = np.asarray(strip_meta, dtype=np.uint16)
    n, n_rows, width = ls_cur.shape
    cur_k = np.maximum(sm_cur[:, 10].astype(np.int32), 1)
    ss = np.nan_to_num(np.asarray(stack_summary, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    fm = np.nan_to_num(np.asarray(stack_frame_meta, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    k_max = int(fm.shape[1])
    k_req = np.clip(np.round(ss[:, 0]).astype(np.int32), 0, k_max)
    k_val_hdr = np.clip(np.round(ss[:, 1]).astype(np.int32), 0, k_max)
    frame_dt_ms = np.maximum(ss[:, 3], 0.0)
    exp_ms = np.maximum(ss[:, 4], 0.0)
    reuse0 = ss[:, 5] > 0.5
    shot_a = np.maximum(ss[:, 6], 0.0)
    read_var = np.maximum(ss[:, 7], 0.0)

    # Re-enforce causal gyro-pan flush on newest-first slots: a pan at slot s
    # invalidates every strictly older slot s' > s.
    omega = np.hypot(fm[:, :, 2], fm[:, :, 3])
    pan_at = omega > np.float32(ZAF_RING_PAN_INVALIDATE_RAD_S)
    pan_newer = np.zeros_like(pan_at)
    if k_max > 1:
        pan_newer[:, 1:] = np.cumsum(pan_at[:, :-1].astype(np.int32), axis=1) > 0
    slot_idx = np.arange(k_max, dtype=np.int32)[None, :]
    slot_ok = (fm[:, :, 0] > 0.5) & (~pan_newer) & (slot_idx < k_val_hdr[:, None]) & (slot_idx < k_req[:, None])
    k_valid = slot_ok.sum(axis=1).astype(np.int32)
    pan_flushed = ((ss[:, 2] > 0.5) | (pan_newer & (slot_idx < k_req[:, None])).any(axis=1)).astype(np.float32)

    has_s = np.asarray(has_stack_mask, dtype=bool) & (k_req > 1)
    k_avail = np.where(has_s, np.minimum(int(stack_k), k_valid), 0)
    expand = (stack_k > 1) & has_s & (k_avail > cur_k)

    ls_out = ls_cur.copy()
    rs_out = rs_cur.copy()
    lc_out = lc_cur.copy()
    rc_out = rc_cur.copy()
    sm_out = sm_cur.copy()
    k_used = cur_k.copy()
    extra_frames = np.zeros((n,), dtype=np.int32)
    temp_var_ratio = np.zeros((n,), dtype=np.float32)

    if np.any(expand):
        idx = np.flatnonzero(expand)
        lst = np.asarray(left_stack)[idx]   # [M, 8, R, W] u16
        rst = np.asarray(right_stack)[idx]
        clip_thr = np.where(
            sm_cur[idx, 1] > 0, sm_cur[idx, 1].astype(np.uint32), np.uint32(PHASE_ADC_CLIP_U16_DEFAULT)
        )[:, None, None, None]
        ck = cur_k[idx]
        ka = k_avail[idx]
        r0 = reuse0[idx]
        # Slots to take from left_stack: [0..ka) if reuse0, else [0..ka-ck) added to cur.
        n_take = np.where(r0, ka, ka - ck)
        take_m = (np.arange(k_max, dtype=np.int32)[None, :] < n_take[:, None]) & slot_ok[idx]
        n_taken = take_m.sum(axis=1).astype(np.int32)
        tm4 = take_m[:, :, None, None]
        l_add = (lst.astype(np.uint32) * tm4).sum(axis=1, dtype=np.uint32)
        r_add = (rst.astype(np.uint32) * tm4).sum(axis=1, dtype=np.uint32)
        lc_add_b = ((lst.astype(np.uint32) >= clip_thr) & tm4).any(axis=1)
        rc_add_b = ((rst.astype(np.uint32) >= clip_thr) & tm4).any(axis=1)
        lc_add = _pack_clip_u32_np(np, lc_add_b, int(lc_cur.shape[2]))
        rc_add = _pack_clip_u32_np(np, rc_add_b, int(rc_cur.shape[2]))

        r0_3 = r0[:, None, None]
        ls_out[idx] = np.where(r0_3, l_add, ls_cur[idx] + l_add)
        rs_out[idx] = np.where(r0_3, r_add, rs_cur[idx] + r_add)
        lc_out[idx] = np.where(r0_3, lc_add, lc_cur[idx] | lc_add)
        rc_out[idx] = np.where(r0_3, rc_add, rc_cur[idx] | rc_add)
        ku = np.where(r0, np.maximum(n_taken, 1), ck + n_taken)
        k_used[idx] = ku
        extra_frames[idx] = np.maximum(ku - ck, 0)
        sm_out[idx, 10] = np.clip(ku, 1, 65535).astype(np.uint16)

        # Empirical cross-frame temporal variance vs nominal single-frame noise (obs-only).
        ge2 = n_taken >= 2
        if np.any(ge2):
            nt_f = np.maximum(n_taken.astype(np.float32), 1.0)[:, None, None]
            lm_s = l_add.astype(np.float32) / nt_f
            diff = (lst.astype(np.float32) - lm_s[:, None, :, :]) * tm4.astype(np.float32)
            tv = (diff * diff).sum(axis=1).mean(axis=(1, 2)) / np.maximum(n_taken.astype(np.float32) - 1.0, 1.0)
            adc_m = np.clip((lm_s.mean(axis=(1, 2)) - PHASE_U16_PEDESTAL) / PHASE_U16_SCALE, 0.0, 1.0)
            nv1 = np.maximum((shot_a[idx] * adc_m + read_var[idx]) * (PHASE_U16_SCALE ** 2), 1.0)
            temp_var_ratio[idx] = np.where(ge2, np.clip(np.log1p(tv / nv1) / 3.0, 0.0, 4.0), 0.0)

    extra_ms = (extra_frames.astype(np.float32) * frame_dt_ms).astype(np.float32)
    return {
        "left_sum": ls_out,
        "right_sum": rs_out,
        "left_clip": lc_out,
        "right_clip": rc_out,
        "strip_meta": sm_out,
        "cur_k": cur_k.astype(np.float32),
        "k_used": k_used.astype(np.float32),
        "k_valid": k_valid.astype(np.float32),
        "k_req": k_req.astype(np.float32),
        "pan_flushed": pan_flushed,
        "frame_dt_ms": frame_dt_ms.astype(np.float32),
        "exp_ms": exp_ms.astype(np.float32),
        "extra_frames": extra_frames.astype(np.float32),
        "extra_ms": extra_ms,
        "shot_a": shot_a.astype(np.float32),
        "read_var": read_var.astype(np.float32),
        "temp_var_ratio": temp_var_ratio,
    }


def _compute_multirow_phase_v2_np(
    np: Any,
    left_sum: Any,
    right_sum: Any,
    left_clip: Any,
    right_clip: Any,
    strip_meta: Any,
    *,
    fallback_k_pd: Any,
    defocus_scale_um: float,
    shot_a: Any | None = None,
    read_var: Any | None = None,
    include_tiles4x4: bool = False,
) -> dict[str, Any]:
    """Per-row (9x49) + 3x4 sub-tile + 1D Wiener coherent & FG-selective ZNCC."""
    ls_raw = np.nan_to_num(np.asarray(left_sum, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    rs_raw = np.nan_to_num(np.asarray(right_sum, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    n, n_rows, width = ls_raw.shape
    sm = np.asarray(strip_meta, dtype=np.int32)
    fb = np.broadcast_to(np.asarray(fallback_k_pd, dtype=np.float32), (n,))
    k_pd = np.where(sm[:, 0] > 0, sm[:, 0].astype(np.float32) / 64.0, np.maximum(fb, 1.0))
    stack_n = np.maximum(sm[:, 10].astype(np.float32), 1.0)
    ls = ls_raw / stack_n[:, None, None]
    rs = rs_raw / stack_n[:, None, None]

    lc_bits = np.unpackbits(
        np.ascontiguousarray(left_clip, dtype="<u4").view(np.uint8), axis=-1, bitorder="little"
    )[..., :width].astype(np.float32)
    rc_bits = np.unpackbits(
        np.ascontiguousarray(right_clip, dtype="<u4").view(np.uint8), axis=-1, bitorder="little"
    )[..., :width].astype(np.float32)
    rpt_full = np.where(sm[:, 8] > 0, np.clip(sm[:, 8], 1, max(1, n_rows)), max(1, n_rows // 3))
    rpt_act = np.where(sm[:, 9] > 0, np.minimum(sm[:, 9], rpt_full), rpt_full)
    r_idx = np.arange(n_rows, dtype=np.int32)[None, :]
    row_ok = (r_idx < 3 * rpt_full[:, None]) & ((r_idx % rpt_full[:, None]) < rpt_act[:, None])
    in_box = sm[:, 3]
    ty = np.minimum(r_idx // rpt_full[:, None], 2)
    ty_ok = np.where(in_box[:, None] > 0, ((in_box[:, None] >> (3 * ty)) & 7) != 0, True)
    sw = np.where(sm[:, 4] > 0, np.minimum(sm[:, 4], width), width)
    col_ok = np.arange(width, dtype=np.int32)[None, :] < sw[:, None]
    geom_f = ((row_ok & ty_ok)[:, :, None] & col_ok[:, None, :]).astype(np.float32)
    vl = (1.0 - lc_bits) * geom_f
    vr = (1.0 - rc_bits) * geom_f

    # Per-row nominal noise variance (u16^2) when nom_exp is provided, else d2 fallback.
    v_cnt_r = np.maximum((vl + vr).sum(axis=2), 1.0)
    mean_r = (ls * vl + rs * vr).sum(axis=2) / v_cnt_r
    var_r = (((ls - mean_r[:, :, None]) ** 2) * vl + ((rs - mean_r[:, :, None]) ** 2) * vr).sum(axis=2) / v_cnt_r
    if shot_a is not None and read_var is not None:
        sa = np.maximum(np.asarray(shot_a, dtype=np.float32), 0.0)[:, None]
        rv = np.maximum(np.asarray(read_var, dtype=np.float32), 0.0)[:, None]
        adc_r = np.clip((mean_r - PHASE_U16_PEDESTAL) / PHASE_U16_SCALE, 0.0, 1.0)
        nom_vn_r = ((sa * adc_r + rv) * np.float32(PHASE_U16_SCALE ** 2)) / stack_n[:, None]
        has_nom = (sa + rv) > 0.0
    else:
        nom_vn_r = np.zeros((n, n_rows), dtype=np.float32)
        has_nom = np.zeros((n, 1), dtype=bool)
    if width >= 5:
        d2 = 0.5 * (
            (ls[:, :, 2:] - 2.0 * ls[:, :, 1:-1] + ls[:, :, :-2]) ** 2
            + (rs[:, :, 2:] - 2.0 * rs[:, :, 1:-1] + rs[:, :, :-2]) ** 2
        )
        v2 = (vl[:, :, 2:] * vl[:, :, 1:-1] * vl[:, :, :-2] * vr[:, :, 2:] * vr[:, :, 1:-1] * vr[:, :, :-2]) > 0.5
        fb_vn = np.maximum((d2 * v2).sum(axis=(1, 2)) / np.maximum(6.0 * v2.sum(axis=(1, 2)), 1.0), 1.0)
    else:
        fb_vn = np.ones((n,), dtype=np.float32)
    var_n_r = np.where(has_nom, np.maximum(nom_vn_r, 1.0), fb_vn[:, None]).astype(np.float32)
    var_n = var_n_r.mean(axis=1).astype(np.float32)
    row_valid = ((row_ok & ty_ok) & ((vl * vr).sum(axis=2) >= 16.0)).astype(np.float32)
    row_snr = np.maximum(var_r / np.maximum(var_n_r, 1.0) - 1.0, 0.0) * row_valid
    row_snr_n = (np.log1p(row_snr) / 5.0 * row_valid).astype(np.float32)

    def _box(arr: Any, mask: Any, bw: int) -> tuple[Any, Any]:
        m = width // bw
        a = arr[:, :, : m * bw].reshape(n, n_rows, m, bw)
        mk = mask[:, :, : m * bw].reshape(n, n_rows, m, bw)
        ms = mk.sum(axis=3)
        return (a * mk).sum(axis=3) / np.maximum(ms, 1.0), (ms >= max(1, bw // 2)).astype(np.float32)

    lags49 = np.arange(-24, 25, dtype=np.float32)
    lags49_wide = np.arange(-48, 49, 2, dtype=np.float32)
    rc1 = _per_row_zncc_np(np, ls, rs, vl, vr, max_lag=24, var_n=var_n_r, sym_pad=12)  # [N, R, 49]
    l2, vl2 = _box(ls, vl, 2)
    r2, vr2 = _box(rs, vr, 2)
    rc2_raw = _per_row_zncc_np(np, l2, r2, vl2, vr2, max_lag=16, var_n=var_n_r * 0.5)
    rc2 = _resample_lags_np(np, rc2_raw, 2.0, lags49)
    l4, vl4 = _box(ls, vl, 4)
    r4, vr4 = _box(rs, vr, 4)
    rc4_raw = _per_row_zncc_np(np, l4, r4, vl4, vr4, max_lag=12, var_n=var_n_r * 0.25)
    rc4 = _resample_lags_np(np, rc4_raw, 4.0, lags49_wide)

    # Bounded SNR-weighted row-coherent ZNCC (prevents 1 bright BG row drowning FG rows).
    rw = row_valid * (row_snr / (row_snr + 2.0) + 0.05)
    rw_n = rw / np.maximum(rw.sum(axis=1, keepdims=True), 1e-6)
    coh1 = (rc1 * rw_n[:, :, None]).sum(axis=1)
    coh2 = (rc2 * rw_n[:, :, None]).sum(axis=1)
    coh4 = (rc4 * rw_n[:, :, None]).sum(axis=1)
    wxc = _wiener_xcorr_1d_np(np, ls, rs, vl, vr, var_n=var_n, max_lag=24)

    ac1 = _analyze_corr_curve_np(np, coh1, lag_step_px=1.0, k_pd=k_pd, defocus_scale_um=defocus_scale_um)
    ac2 = _analyze_corr_curve_np(np, coh2, lag_step_px=1.0, k_pd=k_pd, defocus_scale_um=defocus_scale_um)
    ac4 = _analyze_corr_curve_np(np, coh4, lag_step_px=2.0, k_pd=k_pd, defocus_scale_um=defocus_scale_um)
    awx = _analyze_corr_curve_np(np, wxc, lag_step_px=1.0, k_pd=k_pd, defocus_scale_um=defocus_scale_um)

    # Per-row peak analysis (blend B=1 & B=2 for low-light robustness).
    rc_mix = 0.5 * (rc1 + rc2)
    ar_flat = _analyze_corr_curve_np(
        np, rc_mix.reshape(n * n_rows, 49), lag_step_px=1.0,
        k_pd=np.repeat(k_pd, n_rows), defocus_scale_um=defocus_scale_um,
    )
    r_mu = ar_flat["mu_um"].reshape(n, n_rows)
    r_pk = ar_flat["pk_val"].reshape(n, n_rows) * row_valid
    r_pkr = ar_flat["pkr"].reshape(n, n_rows) * row_valid
    r_edge = ar_flat["at_edge"].reshape(n, n_rows)
    r_conf = np.where((~r_edge) & (r_pk > 0.18), np.maximum(r_pk, 0.0) * (0.25 + r_pkr) * row_valid, 0.0)
    r_p20, r_p50, r_p80 = _weighted_quantiles_np(np, r_mu, r_conf, fallback=ac1["mu_um"])

    # 3x4 (12 sub-tile) B=2 ZNCC across vertical row-groups and horizontal columns.
    m2 = l2.shape[2]
    t_mus, t_pks, t_pkrs, t_confs = [], [], [], []
    for ty_i in range(3):
        ra = (ty_i * n_rows) // 3
        rb = max(ra + 1, ((ty_i + 1) * n_rows) // 3)
        for tx_i in range(4):
            x0 = max(0, (tx_i * m2) // 4 - 5)
            x1 = min(m2, ((tx_i + 1) * m2) // 4 + 5)
            ct = _row_zncc_curve_np(
                np, l2[:, ra:rb, x0:x1], r2[:, ra:rb, x0:x1],
                vl2[:, ra:rb, x0:x1], vr2[:, ra:rb, x0:x1],
                max_lag=12, var_n=var_n * 0.5,
            )
            at = _analyze_corr_curve_np(np, ct, lag_step_px=2.0, k_pd=k_pd, defocus_scale_um=defocus_scale_um)
            cf = np.where((~at["at_edge"]) & (at["pk_val"] > 0.22), at["pk_val"] * (0.25 + at["pkr"]), 0.0)
            t_mus.append(at["mu_um"])
            t_pks.append(at["pk_val"])
            t_pkrs.append(at["pkr"])
            t_confs.append(cf)
    t_mu = np.stack(t_mus, axis=1).astype(np.float32)    # [N, 12]
    t_pk = np.stack(t_pks, axis=1).astype(np.float32)
    t_pkr = np.stack(t_pkrs, axis=1).astype(np.float32)
    t_conf = np.stack(t_confs, axis=1).astype(np.float32)
    t_p20, t_p50, t_p80 = _weighted_quantiles_np(np, t_mu, t_conf, fallback=r_p50)
    n_conf_t = (t_conf > 0.12).sum(axis=1).astype(np.float32)
    n_conf_r = (r_conf > 0.10).sum(axis=1).astype(np.float32)
    t_spread = t_p80 - t_p20
    r_spread = r_p80 - r_p20
    # Nearest-plane FG-selective anchor (p80 when bimodal & >=3 tight, sharp non-edge tiles).
    near_ok = (
        (t_conf > 0.25)
        & (t_pk >= 0.45)
        & (t_pkr >= 0.20)
        & (np.abs(t_mu - t_p80[:, None]) <= 45.0)
    )
    near_cnt = near_ok.sum(axis=1)
    fg_bim = (
        (t_spread >= 85.0)
        & (t_spread <= 900.0)
        & (n_conf_t >= 5.0)
        & (near_cnt >= 3)
        & (np.abs(t_p80) <= 650.0)
    )
    fg_mu = np.where(fg_bim, t_p80, np.where(n_conf_r >= 3.0, r_p50, ac1["mu_um"])).astype(np.float32)

    # Row-level summary [N, 9*4=36] + 3x4 tile summary [N, 12*3=36] + quantiles/Wiener.
    row_feats = np.stack([
        np.clip(r_mu / defocus_scale_um, -10.0, 10.0), r_pk, r_pkr, row_snr_n,
    ], axis=2).reshape(n, n_rows * 4)
    tile_feats = np.stack([
        np.clip(t_mu / defocus_scale_um, -10.0, 10.0), t_pk, t_pkr,
    ], axis=2).reshape(n, 36)
    q_feats = np.stack([
        np.clip(r_p20 / defocus_scale_um, -10.0, 10.0),
        np.clip(r_p50 / defocus_scale_um, -10.0, 10.0),
        np.clip(r_p80 / defocus_scale_um, -10.0, 10.0),
        np.clip(r_spread / defocus_scale_um, 0.0, 10.0),
        np.clip(t_p20 / defocus_scale_um, -10.0, 10.0),
        np.clip(t_p50 / defocus_scale_um, -10.0, 10.0),
        np.clip(t_p80 / defocus_scale_um, -10.0, 10.0),
        np.clip(t_spread / defocus_scale_um, 0.0, 10.0),
        np.clip(fg_mu / defocus_scale_um, -10.0, 10.0),
        fg_bim.astype(np.float32),
        n_conf_r / float(max(1, n_rows)),
        n_conf_t / 12.0,
        np.log1p(np.sqrt(var_n)) / 10.0,
        row_snr_n.mean(axis=1),
        row_snr_n.max(axis=1),
        np.clip((awx["mu_um"] - ac1["mu_um"]) / defocus_scale_um, -8.0, 8.0),
    ], axis=1).astype(np.float32)

    feat = np.concatenate([
        row_feats, tile_feats, q_feats,
        ac1["cues"], ac2["cues"], ac4["cues"], awx["cues"],
        wxc[:, ::2],  # 25-tap downsampled Wiener cross-corr
    ], axis=1).astype(np.float32)

    tiles4x4 = None
    if include_tiles4x4:
        # Map 9 rows -> 4 vertical bands (0..2, 2..4, 4..7, 7..9) x 4 horizontal cols.
        bands = ((0, 2), (2, 4), (4, 7), (7, 9))
        p_mu = np.zeros((n, 4, 4), dtype=np.float32)
        p_pk = np.zeros((n, 4, 4), dtype=np.float32)
        p_pkr = np.zeros((n, 4, 4), dtype=np.float32)
        p_ok = np.zeros((n, 4, 4), dtype=np.float32)
        for ty_i, (ra0, rb0) in enumerate(bands):
            ra = min(ra0, n_rows - 1)
            rb = max(ra + 1, min(rb0, n_rows))
            for tx_i in range(4):
                x0 = max(0, (tx_i * m2) // 4 - 5)
                x1 = min(m2, ((tx_i + 1) * m2) // 4 + 5)
                ct = _row_zncc_curve_np(
                    np, l2[:, ra:rb, x0:x1], r2[:, ra:rb, x0:x1],
                    vl2[:, ra:rb, x0:x1], vr2[:, ra:rb, x0:x1],
                    max_lag=12, var_n=var_n * 0.5,
                )
                at = _analyze_corr_curve_np(np, ct, lag_step_px=2.0, k_pd=k_pd, defocus_scale_um=defocus_scale_um)
                p_mu[:, ty_i, tx_i] = at["mu_um"]
                p_pk[:, ty_i, tx_i] = at["pk_val"]
                p_pkr[:, ty_i, tx_i] = at["pkr"]
                p_ok[:, ty_i, tx_i] = ((~at["at_edge"]) & (at["pk_val"] > 0.15)).astype(np.float32)
        tiles4x4 = (p_mu, p_pk, p_pkr, p_ok)

    return {
        "feat": feat,
        "k_pd": k_pd,
        "rc1": rc1,
        "rc2": rc2,
        "rc4": rc4,
        "coh1": coh1,
        "coh2": coh2,
        "row_snr_n": row_snr_n,
        "fg_mu_um": fg_mu,
        "fg_bim": fg_bim,
        "wx_mu_um": awx["mu_um"],
        "wx_pk": awx["pk_val"],
        "wx_pkr": awx["pkr"],
        "wx_edge": awx["at_edge"],
        "coh1_mu_um": ac1["mu_um"],
        "coh1_pk": ac1["pk_val"],
        "tiles4x4": tiles4x4,
    }


def _compute_subtile_dfd_v2_np(
    np: Any,
    subtile_dfd_seq: Any,
    roi_exp_meta_seq: Any,
    z_rel_um: Any,
    af_f: Any,
    blur_um: Any,
    *,
    pitch_um: float,
    defocus_scale_um: float,
) -> dict[str, Any]:
    """Exact noise-subtracted 4x4 x 4-octave DfD sub-tile solver (full 96x64 ROI)."""
    st = np.nan_to_num(np.asarray(subtile_dfd_seq, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    em = np.nan_to_num(np.asarray(roi_exp_meta_seq, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    n, t_len = st.shape[0], st.shape[1]
    st16 = st.reshape(n, t_len, 16, 16)
    sig_sc = np.maximum(em[:, :, 3], 1e-4)  # [N, T]
    inv_sc2 = (1.0 / (sig_sc * sig_sc))[:, :, None]  # [N, T, 1]

    t_mean = st16[:, :, :, 12]
    t_var = np.maximum(st16[:, :, :, 13], 0.0)
    t_clip = np.clip(st16[:, :, :, 14], 0.0, 1.0)
    pvar = np.maximum(st16[:, :, :, 15], 1e-12)  # nom_exp.pixel_var_norm(mean, 1)

    br_n2, lp_n2, tn_n2 = SUBTILE_FILTER_NORM_SQ
    net_br = np.zeros((n, t_len, 16, 4), dtype=np.float32)
    net_lp = np.zeros((n, t_len, 16, 4), dtype=np.float32)
    net_tn = np.zeros((n, t_len, 16, 4), dtype=np.float32)
    sd_lp = np.zeros((n, t_len, 16, 4), dtype=np.float32)
    sd_tn = np.zeros((n, t_len, 16, 4), dtype=np.float32)
    for o in range(4):
        vo = pvar / float(4 ** o)
        npx = max(4.0, 384.0 / float(4 ** o))
        se_fac = math.sqrt(2.0 / npx)
        raw_b = st16[:, :, :, 3 * o]
        raw_l = st16[:, :, :, 3 * o + 1]
        raw_t = st16[:, :, :, 3 * o + 2]
        nf_b, nf_l, nf_t = br_n2 * vo, lp_n2 * vo, tn_n2 * vo
        nb = (raw_b - nf_b) * inv_sc2
        nl = (raw_l - nf_l) * inv_sc2
        nt = (raw_t - nf_t) * inv_sc2
        net_br[:, :, :, o] = nb
        net_lp[:, :, :, o] = nl
        net_tn[:, :, :, o] = nt
        # Include cross signal-noise variance + 3% model-mismatch floor.
        sl = np.sqrt(np.maximum(nf_l * nf_l + 2.0 * nf_l * np.maximum(raw_l - nf_l, 0.0), 1e-24)) * se_fac * inv_sc2
        stn = np.sqrt(np.maximum(nf_t * nf_t + 2.0 * nf_t * np.maximum(raw_t - nf_t, 0.0), 1e-24)) * se_fac * inv_sc2
        sd_lp[:, :, :, o] = np.maximum(np.hypot(sl, 0.03 * np.abs(nl)), 1e-10)
        sd_tn[:, :, :, o] = np.maximum(np.hypot(stn, 0.03 * np.abs(nt)), 1e-10)

    # Per-tile 4-octave Lorentzian profile likelihood on 33-node grid (chunked for low RAM).
    grid = np.asarray(DFD_LORENTZ_GRID_UM, dtype=np.float32)  # [33]
    ap_sc = np.clip(af_f / 2.8, 0.25, 8.0) * np.float32(pitch_um / 3.76)  # [N, T]
    base_w_lp = (20.0, 40.0, 80.0, 165.0)
    base_w_tn = (30.0, 60.0, 120.0, 240.0)
    tile_mu = np.zeros((n, 16), dtype=np.float32)
    tile_sig = np.full((n, 16), 500.0, dtype=np.float32)
    roi_ll = np.zeros((n, grid.size), dtype=np.float32)
    nu = np.float32(10.0)
    z32 = z_rel_um.astype(np.float32)
    span_z = z32.max(axis=1) - z32.min(axis=1)
    tile_snr = np.maximum((net_lp / sd_lp).max(axis=(1, 3)), (net_tn / sd_tn).max(axis=(1, 3)))
    tile_snr = np.where(t_clip.max(axis=1) < 0.5, np.maximum(tile_snr, 0.0), 0.0)

    for s0 in range(0, n, 256):
        s1 = min(n, s0 + 256)
        zc = z32[s0:s1]      # [C, T]
        apc = ap_sc[s0:s1]
        blc = blur_um[s0:s1].astype(np.float32)
        dz = zc[:, :, None] - grid[None, None, :]  # [C, T, G]
        ll_t = np.zeros((s1 - s0, 16, grid.size), dtype=np.float32)
        for o in range(4):
            for fv_all, sd_all, bw in ((net_lp, sd_lp, base_w_lp[o]), (net_tn, sd_tn, base_w_tn[o])):
                fv = fv_all[s0:s1, :, :, o]  # [C, T, 16]
                sd = sd_all[s0:s1, :, :, o]
                sc = np.maximum(sd.max(axis=1, keepdims=True), 1e-10)
                fn = fv / sc
                iv = 1.0 / np.maximum((sd / sc) ** 2, 1e-6)
                wv = np.maximum(np.hypot(np.float32(bw) * apc, np.float32(0.45) * blc), 8.0)
                k = 1.0 / (1.0 + (dz / wv[:, :, None]) ** 2)  # [C, T, G]
                # Einsum avoids materializing [C, T, 16, G].
                num = np.einsum("ctm,ctg->cmg", iv * fn, k)
                den = np.maximum(np.einsum("ctm,ctg->cmg", iv, k * k), 1e-12)
                tot = (iv * fn * fn).sum(axis=1)[:, :, None]
                a_pos = np.maximum(num, 0.0)
                chi2 = np.maximum(tot - (a_pos * a_pos) / den, 0.0)
                ll_t += -0.5 * (nu + 1.0) * np.log1p(chi2 / nu)
        ll_rel = ll_t - ll_t.max(axis=2, keepdims=True)
        lp = ll_rel - 0.5 * (grid[None, None, :] / 900.0) ** 2
        lp = lp - lp.max(axis=2, keepdims=True)
        post = np.exp(np.clip(lp, -50.0, 0.0))
        post = post / np.maximum(post.sum(axis=2, keepdims=True), 1e-12)
        pm = (post * grid[None, None, :]).sum(axis=2)
        ps = np.sqrt(np.maximum((post * (grid[None, None, :] - pm[:, :, None]) ** 2).sum(axis=2), 0.0) + 64.0)
        ok_t = (span_z[s0:s1, None] >= 4.0) & (tile_snr[s0:s1] > 1.5)
        tile_mu[s0:s1] = np.where(ok_t, pm, 0.0)
        tile_sig[s0:s1] = np.clip(np.where(ok_t, ps, 500.0), 6.0, 1500.0)
        tw = np.where(ok_t, np.minimum(tile_snr[s0:s1], 10.0), 0.0)
        tw = tw / np.maximum(tw.sum(axis=1, keepdims=True), 1.0)
        rl = (ll_rel * tw[:, :, None]).sum(axis=1)
        roi_ll[s0:s1] = rl - rl.max(axis=1, keepdims=True)

    # ROI-level 4-octave pooled log-energies & cross-frame log-ratios.
    r_lp = net_lp.mean(axis=2)  # [N, T, 4]
    r_tn = net_tn.mean(axis=2)
    r_br = net_br.mean(axis=2)
    r_sl = np.maximum(sd_lp.mean(axis=2) * 0.25, 1e-10)
    r_st = np.maximum(sd_tn.mean(axis=2) * 0.25, 1e-10)
    llp_t = np.log(np.maximum(net_lp, np.maximum(0.5 * sd_lp, 1e-10)))
    ltn_t = np.log(np.maximum(net_tn, np.maximum(0.5 * sd_tn, 1e-10)))
    r_llp = np.log(np.maximum(r_lp, np.maximum(0.5 * r_sl, 1e-10)))
    r_ltn = np.log(np.maximum(r_tn, np.maximum(0.5 * r_st, 1e-10)))
    r_lbr = np.log(np.maximum(r_br, np.maximum(0.5 * r_st, 1e-10)))

    # 4-octave closed-form Lorentzian pair/triple solves on pooled ROI.
    oct_solves = []
    for o in range(4):
        wl_o = np.maximum(np.hypot(base_w_lp[o] * ap_sc, 0.45 * blur_um), 8.0)
        oct_solves.append(_lorentz_pair_solve_np(
            np, z32[:, -2], z32[:, -1], r_lp[:, -2, o], r_lp[:, -1, o],
            r_sl[:, -2, o], r_sl[:, -1, o], 0.5 * (wl_o[:, -2] + wl_o[:, -1]), defocus_scale_um,
        ))
        if t_len >= 3:
            oct_solves.append(_lorentz_triple_solve_np(
                np, z32[:, :3], r_lp[:, :3, o], r_sl[:, :3, o], defocus_scale_um,
            ))

    # Confidence-weighted nearest-plane FG-selective quantiles over the 16 sub-tiles.
    t_conf = np.where(
        (span_z[:, None] >= 4.0) & (tile_snr > 2.0),
        np.minimum(tile_snr, 12.0) / np.maximum(tile_sig, 25.0),
        0.0,
    )
    lp_roi = roi_ll - 0.5 * (grid[None, :] / 900.0) ** 2
    lp_roi -= lp_roi.max(axis=1, keepdims=True)
    p_roi = np.exp(np.clip(lp_roi, -50.0, 0.0))
    p_roi /= np.maximum(p_roi.sum(axis=1, keepdims=True), 1e-12)
    roi_mu = (p_roi * grid[None, :]).sum(axis=1).astype(np.float32)
    roi_sig = np.sqrt(np.maximum((p_roi * (grid[None, :] - roi_mu[:, None]) ** 2).sum(axis=1), 0.0) + 100.0).astype(np.float32)

    q20, q50, q80 = _weighted_quantiles_np(np, tile_mu, t_conf, fallback=roi_mu)
    n_conf = (t_conf > 0.0).sum(axis=1).astype(np.float32)
    spread = q80 - q20
    near_cnt = ((t_conf > 0.0) & (tile_mu >= q80[:, None] - 45.0)).sum(axis=1)
    fg_bim = (spread >= 85.0) & (n_conf >= 5.0) & (near_cnt >= 3)
    fg_mu = np.where(fg_bim, q80, np.where(n_conf >= 3.0, q50, roi_mu)).astype(np.float32)
    info_ok = (span_z >= 4.0) & (n_conf >= 1.0)
    anc_mu = np.where(info_ok, fg_mu, 0.0).astype(np.float32)
    anc_sig = np.clip(np.where(info_ok, roi_sig, 500.0), 8.0, 1500.0).astype(np.float32)

    dl_parts = []
    for t in range(1, t_len):
        dl_parts.append(np.clip((r_llp[:, t] - r_llp[:, t - 1]) / 3.0, -4.0, 4.0))
        dl_parts.append(np.clip((r_ltn[:, t] - r_ltn[:, t - 1]) / 3.0, -4.0, 4.0))
        dl_parts.append(np.clip((r_lbr[:, t] - r_lbr[:, t - 1]) / 3.0, -4.0, 4.0))
    summary = np.stack([
        np.clip(q20 / defocus_scale_um, -10.0, 10.0),
        np.clip(q50 / defocus_scale_um, -10.0, 10.0),
        np.clip(q80 / defocus_scale_um, -10.0, 10.0),
        np.clip(spread / defocus_scale_um, 0.0, 10.0),
        np.clip(roi_mu / defocus_scale_um, -10.0, 10.0),
        np.log1p(roi_sig) / 6.0,
        np.clip(anc_mu / defocus_scale_um, -10.0, 10.0),
        fg_bim.astype(np.float32),
        n_conf / 16.0,
        np.log1p(sig_sc[:, -1]) / 2.0,
        np.log1p(np.maximum(em[:, -1, 6], 0.0)),  # system_sigma_px
        np.clip(np.log(np.maximum(sig_sc[:, -1] / sig_sc[:, -2], 1e-3)) / 3.0, -3.0, 3.0),
    ], axis=1).astype(np.float32)

    feat = np.concatenate([
        np.clip(tile_mu / defocus_scale_um, -10.0, 10.0),
        np.log1p(tile_sig) / 6.0,
        np.log1p(tile_snr) / 4.0,
        t_clip[:, -1],
        np.clip(roi_ll / 10.0, -4.0, 0.0),
        np.clip(r_llp[:, -1] / 6.0, -4.0, 4.0),
        np.clip(r_ltn[:, -1] / 6.0, -4.0, 4.0),
        np.clip(r_lbr[:, -1] / 6.0, -4.0, 4.0),
        *dl_parts,
        *oct_solves,
        summary,
    ], axis=1).astype(np.float32)

    # 4x4 x 20 DfD-only per-tile grid for subject_occ (H4).
    grid20 = np.concatenate([
        np.clip(llp_t[:, -1] / 6.0, -4.0, 4.0),
        np.clip((llp_t[:, -1] - llp_t[:, -2]) / 3.0, -4.0, 4.0),
        np.clip((ltn_t[:, -1] - ltn_t[:, -2]) / 3.0, -4.0, 4.0),
        np.stack([
            np.clip(t_mean[:, -1], -0.5, 1.5),
            np.log1p(t_var[:, -1] * 100.0) / 5.0,
            t_clip[:, -1],
            np.log1p(tile_snr) / 4.0,
            np.clip(tile_mu / defocus_scale_um, -10.0, 10.0),
            np.log1p(tile_sig) / 6.0,
            np.clip((tile_mu - q50[:, None]) / defocus_scale_um, -8.0, 8.0),
            np.clip((tile_mu - q80[:, None]) / defocus_scale_um, -8.0, 8.0),
        ], axis=2),
    ], axis=2).reshape(n, 4, 4, 20).astype(np.float32)

    return {
        "feat": feat,
        "tile_mu_um": tile_mu,
        "tile_sig_um": tile_sig,
        "tile_snr": tile_snr,
        "tile_conf": t_conf,
        "grid20": grid20,
        "anchor_mu_um": anc_mu,
        "anchor_sig_um": anc_sig,
        "q20_um": q20,
        "q50_um": q50,
        "q80_um": q80,
        "fg_bim": fg_bim,
    }


def _get_otf_plan(np: Any, h: int, w: int, n_bins: int) -> dict[str, Any]:
    key = (h, w, n_bins)
    plan = _OTF_PLAN_CACHE.get(key)
    if plan is not None:
        return plan
    wy = np.hanning(h).astype(np.float32)
    wx = np.hanning(w).astype(np.float32)
    win = wy[:, None] * wx[None, :]
    w_sum = float(win.sum())
    w2 = float((win * win).sum())
    fy = np.fft.fftfreq(h).astype(np.float32)[:, None]
    fx = np.fft.rfftfreq(w).astype(np.float32)[None, :]
    fr = np.hypot(fy, fx)
    mult = np.full(fr.shape, 2.0, dtype=np.float32)
    mult[:, 0] = 1.0
    if w % 2 == 0:
        mult[:, -1] = 1.0
    f_min = 1.0 / float(max(h, w))
    edges = np.linspace(f_min, 0.50, n_bins + 1, dtype=np.float32)
    # Sparse-like bin matrix [K_flat, B] for fast BLAS radial binning.
    k_flat = fr.size
    fr_f = fr.ravel()
    m_f = mult.ravel()
    bmat = np.zeros((k_flat, n_bins), dtype=np.float32)
    f_ctr = np.zeros((n_bins,), dtype=np.float32)
    m_bin = np.zeros((n_bins,), dtype=np.float32)
    for bi in range(n_bins):
        sel = (fr_f >= edges[bi]) & (fr_f < edges[bi + 1] if bi + 1 < n_bins else fr_f <= edges[bi + 1])
        bmat[sel, bi] = m_f[sel]
        ms = float(m_f[sel].sum())
        m_bin[bi] = max(ms, 1.0)
        f_ctr[bi] = float((fr_f[sel] * m_f[sel]).sum() / ms) if ms > 0.0 else float(0.5 * (edges[bi] + edges[bi + 1]))
    df = float(edges[1] - edges[0]) if n_bins > 0 else 0.02
    plan = {"win": win, "w_sum": w_sum, "w2": w2, "bmat": bmat, "f_ctr": f_ctr, "m_bin": m_bin, "df": df}
    _OTF_PLAN_CACHE[key] = plan
    return plan


def _otf_eval_ll_np(
    np: Any,
    c_mat: Any,
    nv_b: Any,
    s_cap_b: Any,
    plan: Mapping[str, Any],
    z_rel_um: Any,
    af_f: Any,
    blur_um: Any,
    sig_sys: Any,
    pitch_um: Any,
    grid: Any,
) -> Any:
    """Capped empirical-Bayes complex-Gaussian pillbox-OTF marginal log-likelihood ``[C, G]``."""
    f_ctr = plan["f_ctr"]  # [B]
    m_bin = plan["m_bin"]  # [B]
    two_pi_f = (2.0 * math.pi) * f_ctr  # [B]
    two_pi_df = np.float32(2.0 * math.pi * float(plan["df"]))
    denom_r = np.maximum(2.0 * af_f * pitch_um, 0.5)[:, :, None]  # [C, T, 1]
    dz = grid[None, None, :] - z_rel_um[:, :, None]  # [C, T, G]
    r0 = np.minimum(np.abs(dz) / denom_r, np.float32(DFD_OTF_MAX_PSF_RADIUS_PX))
    # 3-point binomial smoothing over the radial bin / Hann-window frequency width.
    x0 = r0[:, :, None, :] * two_pi_f[None, None, :, None]
    dx = r0[:, :, None, :] * two_pi_df
    h = (
        _jinc_fast_np(np, x0 - dx)
        + np.float32(2.0) * _jinc_fast_np(np, x0)
        + _jinc_fast_np(np, x0 + dx)
    ) * np.float32(0.25)  # [C, T, B, G]
    if np.any(blur_um > 3.0):
        db = np.where(blur_um > 3.0, 0.35 * blur_um, 0.0)[:, :, None]
        rm = np.minimum(np.abs(dz - db) / denom_r, np.float32(DFD_OTF_MAX_PSF_RADIUS_PX))
        rp = np.minimum(np.abs(dz + db) / denom_r, np.float32(DFD_OTF_MAX_PSF_RADIUS_PX))
        hm = _jinc_fast_np(np, rm[:, :, None, :] * two_pi_f[None, None, :, None])
        hp = _jinc_fast_np(np, rp[:, :, None, :] * two_pi_f[None, None, :, None])
        h_blur = (hm + h + hp) * np.float32(1.0 / 3.0)
        h = np.where((blur_um > 3.0)[:, :, None, None], h_blur, h)
    g_sys = np.exp(-2.0 * (math.pi ** 2) * (sig_sys[:, :, None] * f_ctr[None, None, :]) ** 2)
    h = h * g_sys[:, :, :, None]

    wt = 1.0 / np.maximum(nv_b, 1e-18)  # [C, T, B]
    wh = wt[:, :, :, None] * h          # [C, T, B, G]
    t_len = int(z_rel_um.shape[1])
    q_tot = np.zeros_like(nv_b[:, 0, :])  # [C, B]
    q_num = np.zeros((z_rel_um.shape[0], f_ctr.size, grid.size), dtype=np.float32)
    for t in range(t_len):
        q_tot = q_tot + wt[:, t, :] * c_mat[:, t, t, :]
        q_num = q_num + (wh[:, t] * wh[:, t]) * c_mat[:, t, t, :][:, :, None]
        for u in range(t + 1, t_len):
            q_num = q_num + 2.0 * (wh[:, t] * wh[:, u]) * c_mat[:, t, u, :][:, :, None]
    # Exact rank-1 complex-Gaussian marginal LL with per-bin empirical-Bayes S_hat in [0, s_cap]:
    # lam = 1 + S_hat * a = clip(r, 1, 1 + s_cap * a). The -log(lam) Occam term cancels
    # noise absorption at |h|=1 (pure-noise bins r <= 1 give gain == 0 for every dz).
    a = (wh * h).sum(axis=1)
    mb = m_bin[None, :, None]
    r_stat = np.maximum(q_num, 0.0) / np.maximum(mb * a, 1e-24)
    lam_max = np.float32(1.0) + np.maximum(s_cap_b, 1e-12)[:, :, None] * a
    lam = np.clip(r_stat, np.float32(1.0), lam_max)
    gain = r_stat * (np.float32(1.0) - np.float32(1.0) / lam) - np.log(lam)
    res_m = np.maximum(q_tot[:, :, None] / mb - gain, 0.0)
    # Robust Student-t-like per-bin damping (M_eff = 0.5*M_b for Hann correlation).
    nu = np.float32(4.0)
    ll_b = -0.5 * nu * mb * np.log1p(res_m / nu)
    return ll_b.sum(axis=1)


def _otf_patch_spectra_np(
    np: Any,
    u_patch: Any,
    var_u: Any,
    plan: Mapping[str, Any],
) -> tuple[Any, Any, Any, Any]:
    """Compute radial auto/cross-spectra ``C[C, T, T, B]``, ``nv_b``, ``s_cap_b``, ``snr``."""
    c_sz, t_len = u_patch.shape[0], u_patch.shape[1]
    win = plan["win"]
    w2 = np.float32(plan["w2"])
    bmat = plan["bmat"]
    m_bin = plan["m_bin"]
    f_ctr = plan["f_ctr"]
    n_bins = int(f_ctr.size)
    mu = (u_patch * win[None, None, :, :]).sum(axis=(2, 3), keepdims=True) / np.float32(plan["w_sum"])
    xw = (u_patch - mu) * win[None, None, :, :]
    ff = np.fft.rfft2(xw, axes=(2, 3)).reshape(c_sz, t_len, -1)
    fr = ff.real.astype(np.float32)
    fi = ff.imag.astype(np.float32)
    c_mat = np.zeros((c_sz, t_len, t_len, n_bins), dtype=np.float32)
    for t in range(t_len):
        c_mat[:, t, t, :] = (fr[:, t] * fr[:, t] + fi[:, t] * fi[:, t]) @ bmat
        for u in range(t + 1, t_len):
            cp = (fr[:, t] * fr[:, u] + fi[:, t] * fi[:, u]) @ bmat
            c_mat[:, t, u, :] = cp
            c_mat[:, u, t, :] = cp
    diag = np.stack([c_mat[:, t, t, :] for t in range(t_len)], axis=1) / m_bin[None, None, :]
    nv0 = np.maximum(var_u[:, :, None] * w2, 1e-16)
    p_sig = np.maximum(diag - nv0, 0.0)
    # 12% cross-frame relative floor absorbs Hann leakage near J_1 zeros, disc AA, and f16 rounding.
    p_max = p_sig.max(axis=1, keepdims=True)
    nv_b = nv0 + np.float32(0.12 * 0.12) * p_max
    var_obs = np.maximum((xw * xw).sum(axis=(2, 3)).max(axis=1) / max(float(w2), 1e-6), 0.0)
    s_cap_b = w2 * np.maximum(0.05, 4.0 * var_obs)[:, None] / (f_ctr[None, :] ** 2 + np.float32(0.002))
    snr = (p_sig / nv0).max(axis=(1, 2))
    return c_mat, nv_b, s_cap_b, snr


def _compute_pillbox_otf_dfd_v2_np(
    np: Any,
    roi_native_seq: Any,
    roi_exp_meta_seq: Any,
    z_rel_um: Any,
    dir_seq: Any,
    af_f: Any,
    blur_um: Any,
    *,
    fallback_pitch_um: float,
    defocus_scale_um: float,
) -> dict[str, Any]:
    """Native-64x64 linear-ADC pillbox-OTF cross-spectrum DfD + 5-patch + reversal DR."""
    rn = np.asarray(roi_native_seq)
    em = np.nan_to_num(np.asarray(roi_exp_meta_seq, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    n, t_len, h, w = rn.shape
    grid = np.asarray(DFD_OTF_GRID_UM, dtype=np.float32)
    n_g = int(grid.size)
    n_bins_full = 24
    n_bins_sub = 12
    plan_f = _get_otf_plan(np, h, w, n_bins_full)
    sh, sw = max(8, h // 2), max(8, w // 2)
    plan_s = _get_otf_plan(np, sh, sw, n_bins_sub)
    patches = (
        (0, sh, 0, sw),
        (0, sh, w - sw, w),
        (h - sh, h, 0, sw),
        (h - sh, h, w - sw, w),
        ((h - sh) // 2, (h - sh) // 2 + sh, (w - sw) // 2, (w - sw) // 2 + sw),
    )

    ll_full_out = np.zeros((n, n_g), dtype=np.float32)
    mu_full = np.zeros((n,), dtype=np.float32)
    map_full = np.zeros((n,), dtype=np.float32)
    sig_full = np.full((n,), 500.0, dtype=np.float32)
    snr_full = np.zeros((n,), dtype=np.float32)
    lash_pref = np.zeros((n, 3), dtype=np.float32)
    p_mu = np.zeros((n, 5), dtype=np.float32)
    p_sig = np.full((n, 5), 500.0, dtype=np.float32)
    p_snr = np.zeros((n, 5), dtype=np.float32)
    # 12-band (2-bin averaged) radial log-power ratio & signed coherence per adjacent pair.
    spec_dim = 12 + 24 * (t_len - 1)
    spec_out = np.zeros((n, spec_dim), dtype=np.float32)

    z32 = z_rel_um.astype(np.float32)
    d32 = dir_seq.astype(np.float32)
    span_z = z32.max(axis=1) - z32.min(axis=1)
    has_rev = np.any(np.abs(d32 - d32[:, -1:]) > 0.5, axis=1)

    def _post_stats(ll: Any) -> tuple[Any, Any, Any, Any]:
        llr = ll - ll.max(axis=1, keepdims=True)
        # Temper across ~2000 correlated FFT modes so sigma stays calibrated under PSF/depth mismatch.
        lp = llr * np.float32(0.05) - 0.5 * (grid[None, :] / 900.0) ** 2
        lp = lp - lp.max(axis=1, keepdims=True)
        pt = np.exp(np.clip(lp, -50.0, 0.0))
        pt = pt / np.maximum(pt.sum(axis=1, keepdims=True), 1e-12)
        pm = (pt * grid[None, :]).sum(axis=1)
        ps = np.sqrt(np.maximum((pt * (grid[None, :] - pm[:, None]) ** 2).sum(axis=1), 0.0) + 16.0)
        mp = grid[np.argmax(lp, axis=1)]
        return llr, pm, mp, ps

    for s0 in range(0, n, 128):
        s1 = min(n, s0 + 128)
        yc = np.nan_to_num(rn[s0:s1].astype(np.float32), nan=0.0, posinf=1.0, neginf=-0.5)
        emc = em[s0:s1]
        sa = np.maximum(emc[:, :, 0], 0.0)
        rv = np.maximum(emc[:, :, 1], 1e-12)
        sc = np.maximum(emc[:, :, 3], 1e-4)
        pitch = np.where(emc[:, :, 4] > 0.0, emc[:, :, 4], np.float32(fallback_pitch_um))
        ssig = np.maximum(emc[:, :, 6], 0.0)
        uc = yc / sc[:, :, None, None]
        ym = np.clip(yc.mean(axis=(2, 3)), 0.0, 1.0)
        var_u = (sa * ym + rv) / (sc * sc)
        zc = z32[s0:s1]
        afc = af_f[s0:s1].astype(np.float32)
        blc = blur_um[s0:s1].astype(np.float32)

        cm, nvb, scap, snr = _otf_patch_spectra_np(np, uc, var_u, plan_f)
        ll0 = _otf_eval_ll_np(np, cm, nvb, scap, plan_f, zc, afc, blc, ssig, pitch, grid)
        # Reversal-DR backlash marginalization over delta_lash in {-20, 0, +20} um.
        revc = has_rev[s0:s1]
        if np.any(revc):
            ri = np.flatnonzero(revc)
            d_sign = np.sign(d32[s0:s1][ri, -1:] - d32[s0:s1][ri])  # 0 on same-dir frames
            llm = _otf_eval_ll_np(
                np, cm[ri], nvb[ri], scap[ri], plan_f,
                zc[ri] - 20.0 * d_sign, afc[ri], blc[ri], ssig[ri], pitch[ri], grid,
            )
            llp = _otf_eval_ll_np(
                np, cm[ri], nvb[ri], scap[ri], plan_f,
                zc[ri] + 20.0 * d_sign, afc[ri], blc[ri], ssig[ri], pitch[ri], grid,
            )
            m0 = ll0[ri].max(axis=1)
            lash_pref[s0 + ri, 0] = 1.0
            lash_pref[s0 + ri, 1] = np.clip((llm.max(axis=1) - m0) / 20.0, -4.0, 4.0)
            lash_pref[s0 + ri, 2] = np.clip((llp.max(axis=1) - m0) / 20.0, -4.0, 4.0)
            stk = np.stack([llm - 0.5, ll0[ri], llp - 0.5], axis=0)
            smx = stk.max(axis=0)
            ll0[ri] = smx + np.log(np.exp(np.clip(stk - smx[None], -40.0, 0.0)).sum(axis=0))

        llr, pm, mp, ps = _post_stats(ll0)
        ll_full_out[s0:s1] = llr
        mu_full[s0:s1] = pm
        map_full[s0:s1] = mp
        sig_full[s0:s1] = ps
        snr_full[s0:s1] = snr

        # Compact 12-band radial spectrum features (log-SNR, log-ratio, signed coherence).
        mb = plan_f["m_bin"]
        nv0 = np.maximum(var_u[:, :, None] * np.float32(plan_f["w2"]), 1e-16)
        p_last = np.maximum(cm[:, -1, -1, :] / mb[None, :] - nv0[:, -1, :], 0.0)
        sp_cols = [np.log1p((p_last / nv0[:, -1, :]).reshape(-1, 12, 2).mean(axis=2)) / 5.0]
        for t in range(1, t_len):
            pa = np.maximum(cm[:, t - 1, t - 1, :] / mb[None, :] - nv0[:, t - 1, :], 0.25 * nv0[:, t - 1, :])
            pb = np.maximum(cm[:, t, t, :] / mb[None, :] - nv0[:, t, :], 0.25 * nv0[:, t, :])
            lr = np.clip(np.log(pb / np.maximum(pa, 1e-18)), -6.0, 6.0).reshape(-1, 12, 2).mean(axis=2) / 3.0
            den = np.sqrt(np.maximum(cm[:, t - 1, t - 1, :] * cm[:, t, t, :], 1e-24))
            coh = np.clip(cm[:, t - 1, t, :] / den, -1.0, 1.0).reshape(-1, 12, 2).mean(axis=2)
            sp_cols.extend([lr, coh])
        spec_out[s0:s1] = np.concatenate(sp_cols, axis=1)

        # 5 overlapping 32x32 patches (4 quadrants + center) for bimodal FG/BG OTF.
        for pi, (y0, y1, x0, x1) in enumerate(patches):
            up = uc[:, :, y0:y1, x0:x1]
            ymp = np.clip(yc[:, :, y0:y1, x0:x1].mean(axis=(2, 3)), 0.0, 1.0)
            vup = (sa * ymp + rv) / (sc * sc)
            cmp, nvbp, scapp, snrp = _otf_patch_spectra_np(np, up, vup, plan_s)
            llp_s = _otf_eval_ll_np(np, cmp, nvbp, scapp, plan_s, zc, afc, blc, ssig, pitch, grid)
            _, pmp, _, psp = _post_stats(llp_s)
            p_mu[s0:s1, pi] = pmp
            p_sig[s0:s1, pi] = psp
            p_snr[s0:s1, pi] = snrp

    ok_f = (span_z >= 4.0) & (snr_full > 0.5)
    p_conf = np.where((span_z[:, None] >= 4.0) & (p_snr > 1.0), np.minimum(p_snr, 20.0) / np.maximum(p_sig, 15.0), 0.0)
    pq20, pq50, pq80 = _weighted_quantiles_np(np, p_mu, p_conf, fallback=mu_full)
    p_spread = pq80 - pq20
    n_pc = (p_conf > 0.0).sum(axis=1)
    p_bim = (p_spread >= 85.0) & (n_pc >= 3)
    anc_mu = np.where(ok_f, np.where(p_bim, pq80, mu_full), 0.0).astype(np.float32)
    anc_sig = np.clip(np.where(ok_f, np.where(p_bim, np.hypot(sig_full, 0.25 * p_spread), sig_full), 500.0), 4.0, 1500.0).astype(np.float32)
    ll_span = np.clip(-ll_full_out.min(axis=1) / 50.0, 0.0, 8.0)

    summary = np.stack([
        np.clip(mu_full / defocus_scale_um, -10.0, 10.0),
        np.clip(map_full / defocus_scale_um, -10.0, 10.0),
        np.log1p(sig_full) / 6.0,
        np.log1p(snr_full) / 5.0,
        ll_span,
        ok_f.astype(np.float32),
        np.clip(pq20 / defocus_scale_um, -10.0, 10.0),
        np.clip(pq50 / defocus_scale_um, -10.0, 10.0),
        np.clip(pq80 / defocus_scale_um, -10.0, 10.0),
        np.clip(p_spread / defocus_scale_um, 0.0, 10.0),
        p_bim.astype(np.float32),
        np.clip(anc_mu / defocus_scale_um, -10.0, 10.0),
    ], axis=1).astype(np.float32)
    feat = np.concatenate([
        np.clip(ll_full_out / 40.0, -5.0, 0.0),
        np.clip(p_mu / defocus_scale_um, -10.0, 10.0),
        np.log1p(p_sig) / 6.0,
        np.log1p(p_snr) / 5.0,
        lash_pref,
        spec_out,
        summary,
    ], axis=1).astype(np.float32)
    return {
        "feat": feat,
        "anchor_mu_um": anc_mu,
        "anchor_sig_um": anc_sig,
        "ok": ok_f,
        "mu_full_um": mu_full,
        "sig_full_um": sig_full,
        "p_mu_um": p_mu,
        "p_sig_um": p_sig,
        "p_snr": p_snr,
    }


def _compute_native_dfd_spatial_v2_np(
    np: Any,
    roi_native_seq: Any,
    roi_exp_meta_seq: Any,
) -> Any:
    """Native-pixel (1-px & 2-px) blur-ratio & signed cross-Laplacian map ``[N, 16, 16, C]`` f16."""
    rn = np.asarray(roi_native_seq)
    em = np.nan_to_num(np.asarray(roi_exp_meta_seq, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    n, t_len, h, w = rn.shape
    gh, gw = 16, 16
    bh, bw = max(1, h // gh), max(1, w // gw)
    n_ch = 5 + 5 * (t_len - 1)
    out = np.zeros((n, gh, gw, n_ch), dtype=np.float16)
    for s0 in range(0, n, 256):
        s1 = min(n, s0 + 256)
        yc = np.nan_to_num(rn[s0:s1].astype(np.float32), nan=0.0, posinf=1.0, neginf=-0.5)
        sc = np.maximum(em[s0:s1, :, 3], 1e-4)
        sa = np.maximum(em[s0:s1, :, 0], 0.0)
        rv = np.maximum(em[s0:s1, :, 1], 1e-12)
        uc = yc / sc[:, :, None, None]
        ym = np.clip(yc.mean(axis=(2, 3)), 0.0, 1.0)
        vu = ((sa * ym + rv) / (sc * sc))[:, :, None, None]

        # Exact 1-px native derivatives BEFORE any pooling (preserves Nyquist HF blur).
        p = np.pad(uc, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
        gx = 0.5 * (p[:, :, 1:-1, 2:] - p[:, :, 1:-1, :-2])
        gy = 0.5 * (p[:, :, 2:, 1:-1] - p[:, :, :-2, 1:-1])
        lap0 = p[:, :, :-2, 1:-1] + p[:, :, 2:, 1:-1] + p[:, :, 1:-1, :-2] + p[:, :, 1:-1, 2:] - 4.0 * uc

        def _pool4(a: Any) -> Any:
            return a[:, :, : gh * bh, : gw * bw].reshape(s1 - s0, a.shape[1], gh, bh, gw, bw).mean(axis=(3, 5))

        g2_0 = _pool4(gx * gx + gy * gy)
        l2_0 = _pool4(lap0 * lap0)
        # 2-px octave Laplacian (2x2 box -> 32x32 -> pool 2x2 to 16x16).
        u2 = uc[:, :, : gh * bh, : gw * bw].reshape(s1 - s0, t_len, gh * 2, max(1, bh // 2), gw * 2, max(1, bw // 2)).mean(axis=(3, 5))
        p2 = np.pad(u2, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
        lap1 = p2[:, :, :-2, 1:-1] + p2[:, :, 2:, 1:-1] + p2[:, :, 1:-1, :-2] + p2[:, :, 1:-1, 2:] - 4.0 * u2
        l2_1 = (lap1 * lap1).reshape(s1 - s0, t_len, gh, 2, gw, 2).mean(axis=(3, 5))

        # Exact white-noise floors: ||gx||^2+||gy||^2 = 1, ||lap0||^2 = 20, ||lap1||^2 = 20/4 = 5.
        nf_g0 = np.maximum(vu, 1e-10)
        nf_l0 = np.maximum(20.0 * vu, 1e-10)
        nf_l1 = np.maximum(5.0 * vu, 1e-10)
        lg0 = np.log(np.maximum(g2_0 - nf_g0, 0.25 * nf_g0))
        ll0 = np.log(np.maximum(l2_0 - nf_l0, 0.25 * nf_l0))
        ll1 = np.log(np.maximum(l2_1 - nf_l1, 0.25 * nf_l1))
        m_last = _pool4(yc[:, -1:])[:, 0]
        clip_last = _pool4((yc[:, -1:] >= np.float32(ADC_CLIP_NORM_DEFAULT)).astype(np.float32))[:, 0]

        chs = [
            np.clip(m_last - 0.5, -1.0, 1.0),
            np.clip(ll0[:, -1] / 6.0, -4.0, 4.0),
            np.clip(lg0[:, -1] / 6.0, -4.0, 4.0),
            np.clip(ll1[:, -1] / 6.0, -4.0, 4.0),
            clip_last,
        ]
        for t in range(1, t_len):
            xl = _pool4(lap0[:, t - 1 : t] * lap0[:, t : t + 1])[:, 0]
            xg = _pool4(gx[:, t - 1 : t] * gx[:, t : t + 1] + gy[:, t - 1 : t] * gy[:, t : t + 1])[:, 0]
            xcl = np.clip(xl / np.sqrt(np.maximum(l2_0[:, t - 1] * l2_0[:, t], 1e-20)), -1.0, 1.0)
            xcg = np.clip(xg / np.sqrt(np.maximum(g2_0[:, t - 1] * g2_0[:, t], 1e-20)), -1.0, 1.0)
            chs.extend([
                np.clip((ll0[:, t] - ll0[:, t - 1]) / 3.0, -4.0, 4.0),
                np.clip((lg0[:, t] - lg0[:, t - 1]) / 3.0, -4.0, 4.0),
                np.clip((ll1[:, t] - ll1[:, t - 1]) / 3.0, -4.0, 4.0),
                xcl,
                xcg,
            ])
        out[s0:s1] = np.stack(chs, axis=-1).astype(np.float16)
    return out


def extract_afds_physics_v2_batch(
    raw_obs: Mapping[str, Any],
    raw_gt: Mapping[str, Any] | None,
    raw_meta: Mapping[str, Any],
    *,
    profile: CameraProfile,
    kind: str,
    defocus_scale_um: float,
    include_spatial: bool = True,
    feature_mode: FeatureMode | str = FeatureMode.PHYSICS_V2,
    stack_k: int = 8,
    pair_mode: PairMode | str = PairMode.PRIOR_ONLY,
    np: Any = None,
) -> dict[str, Any] | None:
    """Extract ``AFDSHD02`` physics-residual features, anchors, and spatial tensors.

    Strictly observation-only for ``x``, ``img``, ``cond``, ``anchor_*``, and
    ``nom_opt_um``. ``defocus2``/``defocus3`` (and ``subject_occ`` under
    ``physics_v2_base``) never read any phase tensor or phase scalar column.
    """
    if np is None:
        import numpy as np  # type: ignore[no-redef]
    fmode = FeatureMode(feature_mode)
    pmode = PairMode(pair_mode)
    if fmode == FeatureMode.PHYSICS:
        raise ValueError("extract_afds_physics_v2_batch requires an AFDSHD02 feature_mode")
    if not (1 <= stack_k <= 8):
        raise ValueError(f"stack_k must be in 1..=8 (got {stack_k})")
    ad = import_af_dataset()
    for obs_name in raw_obs:
        low = str(obs_name).lower()
        if any(tok in low for tok in ad.FORBIDDEN_OBS_TOKENS):
            raise OracleLeakageError(f"forbidden obs tensor {obs_name!r}")
    if defocus_scale_um <= 0.0 or not math.isfinite(defocus_scale_um):
        raise ValueError(f"defocus_scale_um must be positive finite (got {defocus_scale_um})")

    um_step = float(profile.lens.um_per_step)
    lash = float(profile.lens.actuator.backlash_steps)
    pitch_um = float(profile.sensor.pixel_pitch_um)
    vm = np.asarray(raw_meta["valid_mask"], dtype=np.uint32)
    n = int(vm.shape[0])
    if n == 0:
        return None

    if kind == "split_pupil":
        for req_k in (
            "left_stack", "right_stack", "stack_frame_meta", "stack_summary",
            "pair_left_sum", "pair_right_sum", "pair_left_clip", "pair_right_clip",
            "pair_strip_meta", "pair_zones", "pair_meta",
        ):
            if req_k not in raw_obs:
                raise ValueError(f"AFDSHD02 split_pupil missing obs tensor {req_k!r}")
        eff_k = 1 if fmode == FeatureMode.PHYSICS_V2_BASE else int(stack_k)
        want_pair = fmode == FeatureMode.PHYSICS_V2
        has_stack = (vm & np.uint32(int(ad.ValidMask.PHASE_STACK))) != 0
        stk = _assemble_dark_stack_v2_np(
            np,
            left_sum=raw_obs["left_sum"],
            right_sum=raw_obs["right_sum"],
            left_clip=raw_obs["left_clip"],
            right_clip=raw_obs["right_clip"],
            strip_meta=raw_obs["strip_meta"],
            left_stack=raw_obs["left_stack"],
            right_stack=raw_obs["right_stack"],
            stack_frame_meta=raw_obs["stack_frame_meta"],
            stack_summary=raw_obs["stack_summary"],
            has_stack_mask=has_stack,
            stack_k=eff_k,
        )
        # Reuse the v1 base extractor on the photon-honest K-stacked strips (no v1 spatial).
        obs_k = {
            k: raw_obs[k]
            for k in ("zaf_taps49", "zaf_valid_mask", "zones", "prev_taps49", "prev_scalar", "cdaf", "scalar")
        }
        obs_k.update({
            "left_sum": stk["left_sum"],
            "right_sum": stk["right_sum"],
            "left_clip": stk["left_clip"],
            "right_clip": stk["right_clip"],
            "strip_meta": stk["strip_meta"],
        })
        base = extract_afds_physics_batch(
            obs_k, None, raw_meta,
            profile=profile, kind="split_pupil",
            defocus_scale_um=defocus_scale_um, include_spatial=False, np=np,
        )
        assert base is not None
        sc_raw = np.nan_to_num(np.asarray(raw_obs["scalar"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        fb_kpd = np.where(sc_raw[:, 21] > 0.0, sc_raw[:, 21], max(float(profile.k_pd_um_per_px()), 1.0))
        mr = _compute_multirow_phase_v2_np(
            np, stk["left_sum"], stk["right_sum"], stk["left_clip"], stk["right_clip"],
            stk["strip_meta"], fallback_k_pd=fb_kpd, defocus_scale_um=defocus_scale_um,
            shot_a=stk["shot_a"], read_var=stk["read_var"],
        )
        k_pd = mr["k_pd"]
        stk_feats = np.stack([
            stk["k_used"] / 8.0,
            stk["cur_k"] / 8.0,
            stk["extra_frames"] / 8.0,
            stk["pan_flushed"] if eff_k > 1 else np.zeros((n,), np.float32),
            np.log1p(stk["frame_dt_ms"]) / 5.0,
            np.log1p(stk["exp_ms"]) / 5.0,
            stk["temp_var_ratio"],
            (stk["extra_frames"] > 0.0).astype(np.float32),
        ], axis=1).astype(np.float32)

        # Start from multi-scale ZNCC anchor; upgrade with FG-selective nearest-plane on bimodal ROIs.
        anc_mu = base["anchor_mu_um"].copy()
        anc_sig = base["anchor_sig_um"].copy()
        wx_ok = (~mr["wx_edge"]) & (mr["wx_pk"] >= 0.45) & (mr["wx_pkr"] >= 0.30)
        anc_mu = np.where(mr["fg_bim"], mr["fg_mu_um"], np.where((anc_sig > 250.0) & wx_ok, mr["wx_mu_um"], anc_mu))
        anc_sig = np.where(mr["fg_bim"], np.minimum(anc_sig, 180.0), anc_sig)

        # Causal 2-step (p_0, p_1) shift-and-stack + Bayesian online gain-ratio DR cancellation.
        n_rows = int(mr["rc1"].shape[1])
        pair_rc1_sh = np.zeros((n, n_rows, 49), dtype=np.float32)
        pair_rc2_sh = np.zeros((n, n_rows, 49), dtype=np.float32)
        pair_feat_dim = 20 + 2 * len(H1_GAIN_GRID) + 25
        pair_feats = np.zeros((n, pair_feat_dim), dtype=np.float32)
        extra_pair_ms = np.zeros((n,), dtype=np.float32)
        pair_used = np.zeros((n,), dtype=np.uint8)
        if want_pair:
            pm = np.nan_to_num(np.asarray(raw_obs["pair_meta"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            has_p = ((vm & np.uint32(int(ad.ValidMask.PHASE_PAIR_2STEP))) != 0) & (pm[:, 0] > 0.5)
            if pmode == PairMode.PRIOR_ONLY:
                has_p = has_p & (pm[:, 7] > 0.5)
            if np.any(has_p):
                pi = np.flatnonzero(has_p)
                pair_used[pi] = 1
                pmi = pm[pi]
                dp_cmd = pmi[:, 1]
                cur_dir = pmi[:, 3]
                p_dir = pmi[:, 4]
                dir_rev = (pmi[:, 5] > 0.5).astype(np.float32)
                dt_ms = np.maximum(pmi[:, 6], 0.0)
                is_prior = (pmi[:, 7] > 0.5).astype(np.float32)
                extra_pair_ms[pi] = np.where(is_prior < 0.5, dt_ms, 0.0)

                cur_cmd = sc_raw[pi, 8]
                cur_opt = nominal_opt_rel_um_np(np, cur_cmd, cur_dir, um_per_step=um_step, backlash_steps=lash)
                p_opt = nominal_opt_rel_um_np(np, cur_cmd - dp_cmd, p_dir, um_per_step=um_step, backlash_steps=lash)
                d_opt_um = cur_opt - p_opt

                p_zn = compute_multiscale_zncc_np(
                    np,
                    np.asarray(raw_obs["pair_left_sum"])[pi],
                    np.asarray(raw_obs["pair_right_sum"])[pi],
                    np.asarray(raw_obs["pair_left_clip"])[pi],
                    np.asarray(raw_obs["pair_right_clip"])[pi],
                    np.asarray(raw_obs["pair_strip_meta"])[pi],
                    fallback_k_pd=fb_kpd[pi],
                    defocus_scale_um=defocus_scale_um,
                    include_spatial=False,
                )
                p_mr = _compute_multirow_phase_v2_np(
                    np,
                    np.asarray(raw_obs["pair_left_sum"])[pi],
                    np.asarray(raw_obs["pair_right_sum"])[pi],
                    np.asarray(raw_obs["pair_left_clip"])[pi],
                    np.asarray(raw_obs["pair_right_clip"])[pi],
                    np.asarray(raw_obs["pair_strip_meta"])[pi],
                    fallback_k_pd=fb_kpd[pi],
                    defocus_scale_um=defocus_scale_um,
                )
                kp_i = np.maximum(k_pd[pi], 1.0)
                off_px = d_opt_um / kp_i
                sh1, _ = _sample_lag_curve_np(np, p_mr["rc1"], off_px)
                sh2, _ = _sample_lag_curve_np(np, p_mr["rc2"], off_px)
                pair_rc1_sh[pi] = sh1
                pair_rc2_sh[pi] = sh2

                # 5-gain joint shift-and-stack over H1_GAIN_GRID.
                c_cur = 0.5 * (mr["coh1"][pi] + mr["coh2"][pi])
                c_pair = 0.5 * (p_mr["coh1"] + p_mr["coh2"])
                g_cols = []
                g_pks = []
                g_mus = []
                stack_g1 = np.zeros_like(c_cur)
                for gv in H1_GAIN_GRID:
                    ps_c, ps_m = _sample_lag_curve_np(np, c_pair, np.float32(gv) * off_px)
                    comb = (c_cur + ps_c) / (1.0 + ps_m)
                    if abs(gv - 1.0) < 1e-6:
                        stack_g1 = comb
                    ag = _analyze_corr_curve_np(np, comb, lag_step_px=1.0, k_pd=kp_i, defocus_scale_um=defocus_scale_um)
                    mg = ag["mu_um"] / np.float32(gv)
                    g_cols.extend([np.clip(mg / defocus_scale_um, -10.0, 10.0), ag["pk_val"]])
                    g_pks.append(ag["pk_val"])
                    g_mus.append(mg)
                g_pk_arr = np.stack(g_pks, axis=1)
                g_mu_arr = np.stack(g_mus, axis=1)
                bg = np.argmax(g_pk_arr, axis=1)
                ari = np.arange(pi.size)
                g_grid_best = np.asarray(H1_GAIN_GRID, dtype=np.float32)[bg]
                mu_grid_best = g_mu_arr[ari, bg]

                # Online Bayesian gain-ratio posterior (prior N(1.0, 0.10^2), zero hidden tol.*).
                mu_c = anc_mu[pi]
                sig_c = anc_sig[pi]
                mu_p = np.where(p_mr["fg_bim"], p_mr["fg_mu_um"], p_zn["anchor_mu_um"])
                sig_p = p_zn["anchor_sig_um"]
                dd = mu_p - mu_c
                sig_dd = np.sqrt(sig_c * sig_c + sig_p * sig_p + (22.0 * dir_rev) ** 2)
                ok_g = (np.abs(d_opt_um) >= 30.0) & (sig_c < 220.0) & (sig_p < 220.0)
                d_safe = np.where(ok_g, d_opt_um, 1.0)
                g_obs = np.where(ok_g, np.clip(dd / d_safe, 0.5, 1.6), 1.0)
                sig_g_obs = np.where(ok_g, sig_dd / np.abs(d_safe), 10.0)
                w_obs = np.where(ok_g, 0.01 / (0.01 + sig_g_obs * sig_g_obs), 0.0)
                g_hat = np.clip(1.0 + w_obs * (g_obs - 1.0), 0.75, 1.30).astype(np.float32)
                mu_c_gc = mu_c / g_hat
                mu_p_gc = mu_p / g_hat - d_opt_um
                sig_p_prop = np.hypot(sig_p / g_hat, 22.0 * dir_rev + 6.0)
                wc = 1.0 / np.maximum(sig_c * sig_c, 16.0)
                wp = 1.0 / np.maximum(sig_p_prop * sig_p_prop, 16.0)
                # Gate fusion when pair is consistent or strictly more confident than cur.
                agree = np.abs(mu_c_gc - mu_p_gc) <= 3.0 * np.hypot(sig_c, sig_p_prop) + 40.0
                mu_fuse = np.where(
                    agree, (wc * mu_c_gc + wp * mu_p_gc) / (wc + wp),
                    np.where(sig_p_prop < 0.7 * sig_c, mu_p_gc, mu_c_gc),
                ).astype(np.float32)
                sig_fuse = np.where(
                    agree, 1.0 / np.sqrt(wc + wp),
                    np.minimum(sig_c, sig_p_prop) * 1.25,
                ).astype(np.float32)
                anc_mu[pi] = mu_fuse
                anc_sig[pi] = np.clip(sig_fuse, 4.0, 1500.0)

                # Propagated pair zones summary.
                pz = np.nan_to_num(np.asarray(raw_obs["pair_zones"], dtype=np.float32)[pi], nan=0.0, posinf=0.0, neginf=0.0)
                pz_ok = (pz[:, :, 0] > 0.5) & (pz[:, :, 2] > 0.15)
                pz_near = np.where(pz_ok, pz[:, :, 1], -1e9).max(axis=1)
                pz_near = np.where(pz_near > -1e8, pz_near - d_opt_um, 0.0)
                lash_resid = (dd - d_opt_um) * dir_rev

                p_core = np.stack([
                    np.ones((pi.size,), np.float32),
                    is_prior,
                    np.clip(dp_cmd * um_step / defocus_scale_um, -10.0, 10.0),
                    np.clip(d_opt_um / defocus_scale_um, -10.0, 10.0),
                    dir_rev,
                    np.log1p(dt_ms) / 5.0,
                    pmi[:, 9] / 8.0,
                    np.clip(mu_p / defocus_scale_um, -12.0, 12.0),
                    np.log1p(sig_p) / 6.0,
                    np.clip((mu_p - d_opt_um) / defocus_scale_um, -12.0, 12.0),
                    np.clip((g_hat - 1.0) * 5.0, -3.0, 3.0),
                    w_obs.astype(np.float32),
                    np.clip(mu_c_gc / defocus_scale_um, -12.0, 12.0),
                    np.clip(mu_p_gc / defocus_scale_um, -12.0, 12.0),
                    np.clip(mu_fuse / defocus_scale_um, -12.0, 12.0),
                    np.log1p(sig_fuse) / 6.0,
                    np.clip(lash_resid / defocus_scale_um, -5.0, 5.0),
                    np.clip((g_grid_best - 1.0) * 5.0, -2.0, 2.0),
                    np.clip(mu_grid_best / defocus_scale_um, -12.0, 12.0),
                    np.clip(pz_near / defocus_scale_um, -12.0, 12.0),
                ], axis=1).astype(np.float32)
                pair_feats[pi] = np.concatenate([
                    p_core, np.stack(g_cols, axis=1).astype(np.float32), stack_g1[:, ::2],
                ], axis=1)

        feat = np.concatenate([base["x"], mr["feat"], stk_feats, pair_feats], axis=1)
        img_out = None
        if include_spatial:
            snr_ch = np.broadcast_to(mr["row_snr_n"][:, :, None], mr["rc1"].shape)
            img_out = np.stack([
                mr["rc1"], mr["rc2"], mr["rc4"], pair_rc1_sh, pair_rc2_sh, snr_ch,
            ], axis=-1).astype(np.float16)  # [N, 9, 49, 6]
        cond = np.concatenate([
            base["cond"],
            np.stack([stk["k_used"] / 8.0, pair_used.astype(np.float32)], axis=1),
        ], axis=1).astype(np.float32)
        cmd_um = base["cmd_um"]
        nom_opt_um = base["nom_opt_um"]
        ev = base["ev"]
        y_um = np.asarray(raw_gt["target"], dtype=np.float32)[:, 1] if raw_gt is not None else np.zeros((n,), np.float32)
        is_bim = (
            (np.asarray(raw_gt["target"], dtype=np.float32)[:, 7] > 0.5).astype(np.uint8)
            if raw_gt is not None and np.asarray(raw_gt["target"]).shape[1] > 7
            else np.zeros((n,), np.uint8)
        )
        extra: dict[str, Any] = {
            "cls_mu_um": base["cls_mu_um"],
            "cls_sig_um": base["cls_sig_um"],
            "zncc_b1_mu_um": base["zncc_b1_mu_um"],
            "zncc_b1_sig_um": base["zncc_b1_sig_um"],
            "stack_k_used": stk["k_used"],
            "extra_stack_frames": stk["extra_frames"],
            "extra_stack_ms": stk["extra_ms"],
            "extra_pair_ms": extra_pair_ms,
            "pair_used": pair_used,
            "is_bimodal": is_bim,
        }

    elif kind in ("defocus2", "defocus3", "subject_occ"):
        for req_k in ("roi_native_seq", "subtile_dfd_seq", "roi_exp_meta_seq"):
            if req_k not in raw_obs:
                raise ValueError(f"AFDSHD02 {kind} missing obs tensor {req_k!r}")
        t_len = int(np.asarray(raw_obs["roi_native_seq"]).shape[1])
        base_kind = "defocus3" if t_len == 3 else "defocus2"
        # Strict phase isolation for the DfD backbone: pass ONLY non-phase tensors & cols.
        sc_full = np.asarray(raw_obs["scalar_seq"], dtype=np.float32)
        sc_zero = np.zeros((*sc_full.shape[:-1], 26), dtype=np.float32)
        sc_zero[..., list(AFDS_NON_PHASE_SCALAR_COLS)] = np.nan_to_num(
            sc_full[..., list(AFDS_NON_PHASE_SCALAR_COLS)], nan=0.0, posinf=0.0, neginf=0.0
        )
        dfd_obs_only = {
            "cdaf_seq": raw_obs["cdaf_seq"],
            "roi_luma_seq": raw_obs["roi_luma_seq"],
            "scalar_seq": sc_zero,
        }
        base = extract_afds_physics_batch(
            dfd_obs_only, None, raw_meta,
            profile=profile, kind=base_kind,
            defocus_scale_um=defocus_scale_um, include_spatial=False, np=np,
        )
        assert base is not None
        cmd_seq_p = sc_zero[:, :, 8]
        dir_seq = sc_zero[:, :, 9]
        opt_seq_um = nominal_opt_rel_um_np(np, cmd_seq_p, dir_seq, um_per_step=um_step, backlash_steps=lash)
        z_rel_um = opt_seq_um - opt_seq_um[:, -1:]
        af_f = np.maximum(sc_zero[:, :, 5], 0.5)
        blur_um = np.maximum(sc_zero[:, :, 19], 0.0)

        sub = _compute_subtile_dfd_v2_np(
            np, raw_obs["subtile_dfd_seq"], raw_obs["roi_exp_meta_seq"],
            z_rel_um, af_f, blur_um, pitch_um=pitch_um, defocus_scale_um=defocus_scale_um,
        )
        use_otf = (kind == "subject_occ") or (fmode != FeatureMode.PHYSICS_V2_BASE)
        otf = (
            _compute_pillbox_otf_dfd_v2_np(
                np, raw_obs["roi_native_seq"], raw_obs["roi_exp_meta_seq"],
                z_rel_um, dir_seq, af_f, blur_um,
                fallback_pitch_um=pitch_um, defocus_scale_um=defocus_scale_um,
            )
            if use_otf
            else None
        )
        cmd_um = base["cmd_um"]
        nom_opt_um = base["nom_opt_um"]
        ev = base["ev"]
        y_um = np.asarray(raw_gt["target"], dtype=np.float32)[:, 1] if raw_gt is not None else np.zeros((n,), np.float32)
        is_bim = (
            (np.asarray(raw_gt["target"], dtype=np.float32)[:, 7] > 0.5).astype(np.uint8)
            if raw_gt is not None and np.asarray(raw_gt["target"]).shape[1] > 7
            else np.zeros((n,), np.uint8)
        )

        if kind in ("defocus2", "defocus3"):
            if otf is not None:
                feat = np.concatenate([base["x"], sub["feat"], otf["feat"]], axis=1)
                anc_mu = np.where(otf["ok"], otf["anchor_mu_um"], sub["anchor_mu_um"]).astype(np.float32)
                anc_sig = np.where(otf["ok"], otf["anchor_sig_um"], sub["anchor_sig_um"]).astype(np.float32)
            else:
                feat = np.concatenate([base["x"], sub["feat"]], axis=1)
                anc_mu = sub["anchor_mu_um"]
                anc_sig = sub["anchor_sig_um"]
            cond = np.concatenate([
                base["cond"],
                np.stack([
                    np.any(np.abs(dir_seq - dir_seq[:, -1:]) > 0.5, axis=1).astype(np.float32),
                    np.log1p(np.maximum(blur_um[:, -1], 0.0)) / 4.0,
                ], axis=1),
            ], axis=1).astype(np.float32)
            img_out = (
                _compute_native_dfd_spatial_v2_np(np, raw_obs["roi_native_seq"], raw_obs["roi_exp_meta_seq"])
                if include_spatial
                else None
            )
            extra = {"is_bimodal": is_bim}
        else:
            # H4 subject_occ: 4x4 sub-tile FG-vs-BG selector (DfD + optional causal multi-row phase).
            assert otf is not None
            ph_grid = np.zeros((n, 4, 4, 4), dtype=np.float32)
            ph_tile_mu = np.zeros((n, 16), dtype=np.float32)
            ph_tile_ok = np.zeros((n, 16), dtype=np.float32)
            ph_sum_feats = np.zeros((n, 16), dtype=np.float32)
            has_ph_row = np.zeros((n,), dtype=np.float32)
            use_phase = (
                fmode != FeatureMode.PHYSICS_V2_BASE
                and profile.has_phase
                and all(
                    k in raw_obs
                    for k in (
                        "phase_left_last", "phase_right_last",
                        "phase_left_clip_last", "phase_right_clip_last",
                        "phase_strip_meta_last", "phase_step_idx_last",
                    )
                )
            )
            if use_phase:
                pidx = np.asarray(raw_obs["phase_step_idx_last"], dtype=np.int32)
                ok_p = (pidx >= 0) & (pidx < t_len)
                if np.any(ok_p):
                    pi = np.flatnonzero(ok_p)
                    si = pidx[pi]
                    has_ph_row[pi] = 1.0
                    sc_lag = np.nan_to_num(sc_full[pi, si, 21], nan=0.0, posinf=0.0, neginf=0.0)
                    fb_k = np.where(sc_lag > 0.0, sc_lag, max(float(profile.k_pd_um_per_px()), 1.0))
                    pmr = _compute_multirow_phase_v2_np(
                        np,
                        np.asarray(raw_obs["phase_left_last"])[pi],
                        np.asarray(raw_obs["phase_right_last"])[pi],
                        np.asarray(raw_obs["phase_left_clip_last"])[pi],
                        np.asarray(raw_obs["phase_right_clip_last"])[pi],
                        np.asarray(raw_obs["phase_strip_meta_last"])[pi],
                        fallback_k_pd=fb_k,
                        defocus_scale_um=defocus_scale_um,
                        include_tiles4x4=True,
                    )
                    d_opt = opt_seq_um[pi, -1] - opt_seq_um[pi, si]
                    pmu4, ppk4, ppkr4, pok4 = pmr["tiles4x4"]
                    pmu4_prop = pmu4 - d_opt[:, None, None]
                    ph_grid[pi] = np.stack([
                        np.clip(pmu4_prop / defocus_scale_um, -10.0, 10.0),
                        ppk4, ppkr4, pok4,
                    ], axis=-1)
                    ph_tile_mu[pi] = pmu4_prop.reshape(-1, 16)
                    ph_tile_ok[pi] = (pok4 * ppk4).reshape(-1, 16)
                    pq20, pq50, pq80 = _weighted_quantiles_np(
                        np, ph_tile_mu[pi], ph_tile_ok[pi], fallback=pmr["fg_mu_um"] - d_opt,
                    )
                    ph_sum_feats[pi] = np.stack([
                        np.ones((pi.size,), np.float32),
                        (t_len - 1 - si).astype(np.float32) / float(max(1, t_len - 1)),
                        np.clip(d_opt / defocus_scale_um, -10.0, 10.0),
                        np.clip(pq20 / defocus_scale_um, -10.0, 10.0),
                        np.clip(pq50 / defocus_scale_um, -10.0, 10.0),
                        np.clip(pq80 / defocus_scale_um, -10.0, 10.0),
                        np.clip((pq80 - pq20) / defocus_scale_um, 0.0, 10.0),
                        np.clip((pmr["fg_mu_um"] - d_opt) / defocus_scale_um, -10.0, 10.0),
                        pmr["fg_bim"].astype(np.float32),
                        np.clip((pmr["coh1_mu_um"] - d_opt) / defocus_scale_um, -10.0, 10.0),
                        pmr["coh1_pk"],
                        np.clip((pmr["wx_mu_um"] - d_opt) / defocus_scale_um, -10.0, 10.0),
                        pmr["wx_pk"],
                        pmr["wx_pkr"],
                        pok4.mean(axis=(1, 2)),
                        pmr["row_snr_n"].mean(axis=1),
                    ], axis=1).astype(np.float32)

            # Observable per-tile defocus (prefer confident propagated phase, else DfD sub-tile).
            ph_hi = ph_tile_ok > 0.45
            obs_tile_mu = np.where(ph_hi, ph_tile_mu, sub["tile_mu_um"]).astype(np.float32)
            obs_tile_w = np.where(ph_hi, ph_tile_ok * 2.0, sub["tile_conf"] * 5.0)
            oq20, oq50, oq80 = _weighted_quantiles_np(np, obs_tile_mu, obs_tile_w, fallback=sub["anchor_mu_um"])
            ph_strong = (has_ph_row > 0.5) & (ph_hi.sum(axis=1) >= 4)
            ph_near_cnt = (ph_hi & (np.abs(ph_tile_mu - oq80[:, None]) <= 45.0)).sum(axis=1)
            ph_bim = ((oq80 - oq20) >= 85.0) & ((oq80 - oq20) <= 900.0) & (ph_near_cnt >= 3) & (np.abs(oq80) <= 650.0)
            anc_mu = np.where(
                ph_strong,
                np.where(ph_bim, oq80, oq50),
                np.where(otf["ok"], otf["anchor_mu_um"], sub["anchor_mu_um"]),
            ).astype(np.float32)
            anc_sig = np.where(
                ph_strong,
                np.clip(np.maximum(0.5 * (oq80 - oq20), 40.0), 20.0, 600.0),
                np.where(otf["ok"], otf["anchor_sig_um"], sub["anchor_sig_um"]),
            ).astype(np.float32)
            grid24 = np.concatenate([sub["grid20"], ph_grid], axis=-1)  # [N, 4, 4, 24]
            feat = np.concatenate([
                sub["feat"], otf["feat"], ph_grid.reshape(n, 64), ph_sum_feats,
                np.stack([
                    np.clip(nom_opt_um / defocus_scale_um, -15.0, 15.0),
                    ev / 10.0,
                    af_f[:, -1] / 8.0,
                    sc_zero[:, -1, 10],
                    sc_zero[:, -1, 11],
                    np.clip(anc_mu / defocus_scale_um, -10.0, 10.0),
                    np.log1p(anc_sig) / 6.0,
                    has_ph_row,
                ], axis=1).astype(np.float32),
            ], axis=1)
            cond = np.concatenate([
                base["cond"],
                np.stack([has_ph_row, sub["fg_bim"].astype(np.float32)], axis=1),
            ], axis=1).astype(np.float32)
            img_out = grid24.astype(np.float16) if include_spatial else None
            fg16 = (
                np.clip(np.nan_to_num(np.asarray(raw_gt["fg_tiles16"], dtype=np.float32).reshape(n, 16), nan=0.0), 0.0, 1.0)
                if raw_gt is not None and "fg_tiles16" in raw_gt
                else np.ones((n, 16), dtype=np.float32)
            )
            tdef16 = (
                np.nan_to_num(np.asarray(raw_gt["tile_defocus_um16"], dtype=np.float32).reshape(n, 16), nan=0.0)
                if raw_gt is not None and "tile_defocus_um16" in raw_gt
                else np.broadcast_to(y_um[:, None], (n, 16)).astype(np.float32).copy()
            )
            extra = {
                "fg_tiles16": fg16.astype(np.float32),
                "tile_defocus_um16": tdef16.astype(np.float32),
                "obs_tile_mu_um16": obs_tile_mu,
                "is_bimodal": is_bim,
                "has_phase": (has_ph_row > 0.5).astype(np.uint8),
            }
    else:
        raise ValueError(f"unsupported AFDSHD02 kind {kind!r}")

    feat = np.nan_to_num(feat.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    ok = np.isfinite(y_um)
    if not np.any(ok):
        return None
    res: dict[str, Any] = {
        "x": feat[ok],
        "y_um": y_um[ok].astype(np.float32),
        "cmd_um": cmd_um[ok].astype(np.float32),
        "nom_opt_um": nom_opt_um[ok].astype(np.float32),
        "anchor_mu_um": anc_mu[ok].astype(np.float32),
        "anchor_sig_um": anc_sig[ok].astype(np.float32),
        "cond": cond[ok].astype(np.float32),
        "ev": ev[ok].astype(np.float32),
        "valid_mask": vm[ok].copy(),
        "sample_hash": np.asarray(raw_meta["sample_hash"], dtype=np.uint64)[ok].copy(),
        "group_hash": np.asarray(raw_meta["group_hash"], dtype=np.uint64)[ok].copy(),
        "depth_kind": np.asarray(raw_meta["depth_kind"], dtype=np.uint8)[ok].copy(),
    }
    for k, v in extra.items():
        res[k] = v[ok]
    if img_out is not None:
        res["img"] = img_out[ok]
    return res
