"""AF-GATE-4 pure-stdlib/NumPy/JAX extensions for H5_policy, scenenet_spatial2d,
Sat_Pre2 optics anchors, source/log-distance IPW debiasing, exact Cortex-A7
``a7_strict_64b`` billing, causal H1 sliding-ring billing, and side-by-side
``Sat_Pre`` vs ``Sat_Pre2`` 6-gate reporting.

NumPy and JAX are imported lazily so offline CI stays dependency-free.
Never modifies any ``THRESH_*`` gate constant.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Enums & shared constants
# ---------------------------------------------------------------------------


class SceneAnchorMode(StrEnum):
    """Causal pre-S1/S1 anchor for ``scenenet`` (``legacy_2m`` = AF-GATE-2/3)."""

    LEGACY_2M = "legacy_2m"
    HYPERFOCAL = "hyperfocal"
    EXPECTED_TRAVEL = "expected_travel"
    LOG_DISTANCE = "log_distance"


class DebiasMode(StrEnum):
    """Training-time source-stratum / log-distance IPW reweighting mode."""

    NONE = "none"
    SOURCE_IPW = "source_ipw"
    LOGDIST_IPW = "logdist_ipw"
    SOURCE_LOGDIST_IPW = "source_logdist_ipw"


class H1RingBillingMode(StrEnum):
    """Causal acquisition-latency billing policy for H1 ``K <= 8`` dark stacks."""

    PER_STEP = "per_step"
    SLIDING_RING = "sliding_ring"
    SLIDING_RING_ADAPTIVE = "sliding_ring_adaptive"


class PolicyAction(IntEnum):
    """4-class causal closed-loop policy action for ``H5_policy``."""

    COMMIT = 0
    REFINE = 1
    BRACKET = 2
    ABSTAIN = 3


class SourceStratum(IntEnum):
    """Coarse dataset-family stratum for inverse-propensity debiasing."""

    OTHER = 0
    BOP = 1
    TARTANAIR = 2
    TUM = 3
    DPMVD = 4
    COCO = 5


POLICY_ACTION_NAMES: tuple[str, ...] = ("commit", "refine", "bracket", "abstain")
POLICY_NUM_ACTIONS = 4
POLICY_OUT_DIM = 2 + POLICY_NUM_ACTIONS  # (resid_mu, log_sigma) + 4 action logits
POLICY_TRAJ_CH = 12
SPATIAL2D_H = 48
SPATIAL2D_W = 64
SPATIAL2D_CH = 8  # [ctx: Y, Cb, Cr, lap_hi] + [roi: Y, Cb, Cr, blur_ratio]

SOURCE_STRATUM_NAMES: dict[int, str] = {
    int(SourceStratum.OTHER): "other",
    int(SourceStratum.BOP): "bop",
    int(SourceStratum.TARTANAIR): "tartanair",
    int(SourceStratum.TUM): "tum",
    int(SourceStratum.DPMVD): "dpmvd",
    int(SourceStratum.COCO): "coco",
}

DIST_BANDS_M: tuple[tuple[str, float, float], ...] = (
    ("lt_0p8m", 0.0, 0.8),
    ("0p8_1p5m", 0.8, 1.5),
    ("1p5_3p0m", 1.5, 3.0),
    ("3p0_6p0m", 3.0, 6.0),
    ("gt_6p0m", 6.0, math.inf),
)

# Exact Cortex-A7 `a7_strict_64b` constants mirroring `af/vision/src/afqw/cost.rs`.
MCYC_PW_I8 = 506
MCYC_PW_I4 = 500
MCYC_DW3_S1 = 1_088
MCYC_DW_S2 = 1_270
MCYC_DW5_S1 = 907
MCYC_GEMV = 608
CYC_LAYERNORM_ELEM = 12
CYC_GELU_ELEM = 16
CYC_FILM_ELEM = 4
CYC_RELU_ELEM = 1
CYC_POOL_ELEM = 3
CYC_ROI_WEIGHT_PX = 24
CYC_SCENE_STEM_PREP_PX = 24
CYC_FEAT_NORM_ELEM = 4
CYC_SOFTMAX_EXPERT = 24
CYC_HEAD_EPILOGUE = 128
FLAT_REF_CYC_PER_MAC_A7 = 0.485
MW_MS_PER_MWH = 3_600_000.0

FEAT_CYC_SC_PHYS = 560_000      # 0.70 ms @ 800 MHz (matches cost.rs)
FEAT_CYC_SC_SPATIAL2D = 800_000  # 1.00 ms @ 800 MHz (ctx + 192x128 ROI crop + blur ratio)
FEAT_CYC_POL_BASE = 760_000     # 0.95 ms @ 800 MHz (standalone 3-step DfD/subtile/OTF)
FEAT_CYC_POL_V2 = 840_000       # 1.05 ms @ 800 MHz (standalone 3-step DfD/OTF + phase summary)
FEAT_CYC_POL_CL = 40_000        # 0.05 ms @ 800 MHz (cached AfFrameObs telemetry only)

ISA_MAC_SCALE_PERMILLE: dict[str, int] = {
    "scalar32": 4_000,
    "armv7_neon": 1_000,
    "armv7-a-neon": 1_000,
    "armv8-a-neon": 1_000,
    "aarch64-neon-npu": 1_000,
    "arm64_neon": 750,
    "arm64_dot_prod": 500,
    "riscv_vector": 1_000,
    "x86_simd": 500,
}

_LN2 = math.log(2.0)


def _assert_fit_split_allowed(fit_split: str, *, allow_val_sel: bool = True) -> None:
    import af_common as ac

    low = str(fit_split).strip().lower()
    if "holdout" in low or "val_eval" in low or low in ("val", "corpus_val", "test"):
        raise ac.OracleLeakageError(
            f"refusing to fit debiasing/calibration parameters on split {fit_split!r}"
        )
    if not allow_val_sel and "val" in low:
        raise ac.OracleLeakageError(
            f"refusing to fit training IPW weights on non-train split {fit_split!r}"
        )


def source_stratum_from_name(name: str) -> int:
    """Map a dataset source ID, shard prefix, or part name to ``SourceStratum``."""
    low = str(name).strip().lower()
    if low.startswith("bop") or "bop_" in low:
        return int(SourceStratum.BOP)
    if "tartan" in low:
        return int(SourceStratum.TARTANAIR)
    if low.startswith("tum") or "tum_" in low:
        return int(SourceStratum.TUM)
    if "dpmvd" in low:
        return int(SourceStratum.DPMVD)
    if "coco" in low:
        return int(SourceStratum.COCO)
    return int(SourceStratum.OTHER)


def source_stratum_from_header(header: Mapping[str, Any] | None, fallback_name: str = "") -> int:
    """Infer dominant ``SourceStratum`` from an ``AFDSHD`` shard header."""
    if isinstance(header, Mapping):
        sc = header.get("source_counts")
        if isinstance(sc, Mapping) and sc:
            best_k = max(sc.items(), key=lambda kv: int(kv[1]))[0]
            return source_stratum_from_name(str(best_k))
    return source_stratum_from_name(fallback_name)


# ---------------------------------------------------------------------------
# Exact Sat_Pre2 optics-prior anchor (mirrors af/core/src/bayes/park.rs)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PreS1ParkPrior:
    """Optics-derived ``(z_park_um, b_um)`` Laplace resting prior in image-plane um."""

    z_park_um: float
    b_um: float
    z_hyperfocal_um: float
    z_mfd_um: float


def _thin_lens_extension_um(focal_length_mm: float, distance_m: float) -> float:
    if not math.isfinite(distance_m):
        return 0.0
    denom = max(distance_m * 1000.0 - focal_length_mm, 1e-3)
    return (focal_length_mm * focal_length_mm / denom) * 1000.0


def _thin_lens_hyperfocal_m(focal_length_mm: float, f_number: float, coc_um: float) -> float:
    c_mm = coc_um / 1000.0
    return (focal_length_mm * focal_length_mm / (f_number * c_mm) + focal_length_mm) / 1000.0


def profile_park_stroke_um(profile: Any) -> float:
    """Actuator image-plane stroke from infinity matching ``BayesAfController::reset``."""
    act = profile.lens.actuator
    inf_p = int(getattr(act, "infinity_pos_steps", 0))
    max_ext = float(max(4, int(act.pos_max) - inf_p)) * float(profile.lens.um_per_step)
    return max(50.0, max_ext)


def compute_pre_s1_park_prior(
    profile: Any,
    f_number: float,
    mode: SceneAnchorMode | str,
    *,
    stroke_um: float | None = None,
    focal_length_mm: float | None = None,
) -> PreS1ParkPrior:
    """Exact Python mirror of ``af/core/src/bayes/park.rs::PreS1ParkMode::prior_for_lens``."""
    am = SceneAnchorMode(mode)
    if am == SceneAnchorMode.LEGACY_2M:
        raise ValueError("compute_pre_s1_park_prior requires a Sat_Pre2 optics mode, not 'legacy_2m'")
    lens = profile.lens
    fl = float(lens.focal_length_mm if focal_length_mm is None else focal_length_mm)
    coc = float(profile.sensor.coc_std_um)
    mfd_mm = float(lens.min_focus_distance_mm)
    stroke = profile_park_stroke_um(profile) if stroke_um is None else float(stroke_um)
    if (
        not math.isfinite(fl) or fl <= 0.0
        or not math.isfinite(coc) or coc <= 0.0
        or not math.isfinite(mfd_mm) or mfd_mm <= fl
        or not math.isfinite(f_number)
        or not math.isfinite(stroke) or stroke <= 0.0
    ):
        raise ValueError(
            f"degenerate optics for PreS1ParkPrior: fl={fl}, coc={coc}, "
            f"mfd_mm={mfd_mm}, f_number={f_number}, stroke={stroke}"
        )
    n = min(max(float(f_number), float(lens.min_f_number)), float(lens.max_f_number))
    h_m = _thin_lens_hyperfocal_m(fl, n, coc)
    z_h_raw = _thin_lens_extension_um(fl, h_m)
    z_mfd_raw = _thin_lens_extension_um(fl, mfd_mm / 1000.0)
    if not math.isfinite(z_h_raw) or not math.isfinite(z_mfd_raw) or z_h_raw <= 0.0 or z_mfd_raw <= 0.0:
        raise ValueError(f"non-positive park extensions: z_h={z_h_raw}, z_mfd={z_mfd_raw}")
    z_mfd = min(z_mfd_raw, stroke)
    z_h = min(z_h_raw, z_mfd)
    if am == SceneAnchorMode.HYPERFOCAL:
        z_geom = math.sqrt(z_h * z_mfd)
        z_park = z_h
        b_um = max(0.5 * (z_geom - z_h), z_h)
    elif am == SceneAnchorMode.EXPECTED_TRAVEL:
        u0 = 1.0 / math.sqrt(z_h)
        u1 = 1.0 / math.sqrt(z_mfd)
        z25 = 1.0 / ((u0 + 0.25 * (u1 - u0)) ** 2)
        z50 = 1.0 / ((0.5 * (u0 + u1)) ** 2)
        z75 = 1.0 / ((u0 + 0.75 * (u1 - u0)) ** 2)
        z_park = z50
        b_um = max((z75 - z25) / (2.0 * _LN2), z_h)
    else:  # LOG_DISTANCE: exact MAD P(|Z - m| <= d) = 0.5 with r = (z_mfd / z_h)^{1/2}
        z_med = math.sqrt(z_h * z_mfd)
        r = math.sqrt(max(z_mfd / z_h, 1.0))
        mad_med = z_med * (r - 1.0) / (r + 1.0)
        z_park = z_med
        b_um = max(mad_med / _LN2, z_h)
    return PreS1ParkPrior(
        z_park_um=min(max(z_park, 0.0), stroke),
        b_um=max(b_um, 1e-3),
        z_hyperfocal_um=z_h,
        z_mfd_um=z_mfd,
    )


def scene_anchor_arrays_np(
    np: Any,
    profile: Any,
    *,
    shoot_f: Any,
    fl_mm: Any,
    nom_opt_um: Any,
    defocus_scale_um: float,
    anchor_mode: SceneAnchorMode | str,
    stroke_um: float | None = None,
) -> tuple[Any, Any, Any, Any]:
    """Vectorized ``(anchor_mu_um, anchor_sig_um, z_h_um, z_mfd_um)`` in float32."""
    import af_common as ac

    am = SceneAnchorMode(anchor_mode)
    fl = np.maximum(np.asarray(fl_mm, dtype=np.float64), 1.0)
    nom = np.asarray(nom_opt_um, dtype=np.float64)
    lens = profile.lens
    coc = float(profile.sensor.coc_std_um)
    mfd_mm = float(lens.min_focus_distance_mm)
    stroke = profile_park_stroke_um(profile) if stroke_um is None else float(stroke_um)
    n = np.clip(
        np.asarray(shoot_f, dtype=np.float64),
        float(lens.min_f_number),
        float(lens.max_f_number),
    )
    c_mm = coc / 1000.0
    h_m = (fl * fl / (n * c_mm) + fl) / 1000.0
    z_h_raw = (fl * fl / np.maximum(h_m * 1000.0 - fl, 1e-3)) * 1000.0
    z_mfd_raw = (fl * fl / np.maximum(mfd_mm - fl, 1e-3)) * 1000.0
    z_mfd = np.minimum(z_mfd_raw, stroke)
    z_h = np.minimum(z_h_raw, z_mfd)

    if am == SceneAnchorMode.LEGACY_2M:
        ext_2m = (fl * fl * 1000.0) / np.maximum(ac.SCENE_DEFAULT_PRIOR_DEPTH_M * 1000.0 - fl, 100.0)
        anc_mu = (ext_2m - nom).astype(np.float32)
        anc_sig = np.full(fl.shape, float(defocus_scale_um), dtype=np.float32)
        return anc_mu, anc_sig, z_h.astype(np.float32), z_mfd.astype(np.float32)
    if am == SceneAnchorMode.HYPERFOCAL:
        z_park = z_h
        b_um = np.maximum(0.5 * (np.sqrt(z_h * z_mfd) - z_h), z_h)
    elif am == SceneAnchorMode.EXPECTED_TRAVEL:
        u0 = 1.0 / np.sqrt(z_h)
        u1 = 1.0 / np.sqrt(z_mfd)
        z25 = 1.0 / np.square(u0 + 0.25 * (u1 - u0))
        z50 = 1.0 / np.square(0.5 * (u0 + u1))
        z75 = 1.0 / np.square(u0 + 0.75 * (u1 - u0))
        z_park = z50
        b_um = np.maximum((z75 - z25) / (2.0 * _LN2), z_h)
    else:
        z_park = np.sqrt(z_h * z_mfd)
        r = np.sqrt(np.maximum(z_mfd / z_h, 1.0))
        b_um = np.maximum((z_park * (r - 1.0) / (r + 1.0)) / _LN2, z_h)
    z_park = np.clip(z_park, 0.0, stroke)
    b_um = np.maximum(b_um, 1e-3)
    return (
        (z_park - nom).astype(np.float32),
        b_um.astype(np.float32),
        z_h.astype(np.float32),
        z_mfd.astype(np.float32),
    )


# ---------------------------------------------------------------------------
# Encoder specs & pure-JAX forwards: scenenet_spatial2d and H5_policy
# ---------------------------------------------------------------------------


def spatial2d_base_c(target_active: int) -> int:
    """Scale 2D encoder width so ~48-65% of active params stay spatial across 8K..1.5M."""
    if target_active <= 12_000:
        return 3
    if target_active <= 48_000:
        return 8
    if target_active <= 200_000:
        return 16
    if target_active <= 750_000:
        return 32
    if target_active <= 2_600_000:
        return 56
    return 80


def policy_base_c(target_active: int) -> int:
    """Compact temporal-projection width for ``H5_policy``."""
    if target_active <= 12_000:
        return 12
    if target_active <= 48_000:
        return 24
    if target_active <= 200_000:
        return 32
    return 48


def _spatial2d_branch_spec(
    tag: str,
    h_in: int,
    w_in: int,
    ci: int,
    chs: tuple[int, int, int],
    cond_dim: int,
    shapes: dict[str, tuple[int, int]],
) -> int:
    h_cur, w_cur = (h_in + 3) // 4, (w_in + 3) // 4
    c1 = chs[0]
    shapes[f"enc_{tag}_stem"] = (c1, 16 * ci)
    macs = h_cur * w_cur * c1 * 16 * ci
    for si, co in enumerate(chs):
        if si > 0:
            prev_c = chs[si - 1]
            h_cur, w_cur = (h_cur + 1) // 2, (w_cur + 1) // 2
            shapes[f"enc_{tag}_ds_dw{si}"] = (prev_c, 4)
            shapes[f"enc_{tag}_ds_pw{si}"] = (co, prev_c)
            macs += h_cur * w_cur * (prev_c * 4 + co * prev_c)
        k2 = 9 if si == 2 else 25
        mid = 2 * co
        shapes[f"enc_{tag}_dw{si}"] = (co, k2)
        shapes[f"enc_ln_{tag}{si}"] = (co, 1)
        shapes[f"enc_{tag}_pw1_{si}"] = (mid, co)
        shapes[f"enc_{tag}_pw2_{si}"] = (co, mid)
        shapes[f"enc_film_{tag}{si}"] = (2 * co, cond_dim)
        macs += h_cur * w_cur * (co * k2 + 2 * co * mid + 2 * co) + 2 * co * cond_dim
    return macs


def spatial2d_encoder_spec(
    spatial_shape: Sequence[int],
    base_c: int,
    cond_dim: int,
) -> tuple[dict[str, tuple[int, int]], int, int, int]:
    """Dual-stream multi-scale ROI+context 2D DW-sep encoder for ``scenenet_spatial2d``."""
    if (
        len(spatial_shape) != 3
        or int(spatial_shape[0]) < 8
        or int(spatial_shape[1]) < 8
        or int(spatial_shape[2]) != SPATIAL2D_CH
    ):
        raise ValueError(
            f"scenenet spatial2d requires spatial_shape (H>=8, W>=8, {SPATIAL2D_CH}), "
            f"got {spatial_shape!r}"
        )
    if base_c < 1 or cond_dim < 6:
        raise ValueError(f"invalid spatial2d base_c={base_c} or cond_dim={cond_dim}")
    h_in, w_in = int(spatial_shape[0]), int(spatial_shape[1])
    c0 = int(base_c)
    shapes: dict[str, tuple[int, int]] = {}
    ctx_chs = (c0, 2 * c0, 4 * c0)
    roi_chs = (c0, 2 * c0, 2 * c0)
    enc_m = _spatial2d_branch_spec("ctx", h_in, w_in, 11, ctx_chs, cond_dim, shapes)
    enc_m += _spatial2d_branch_spec("roi", h_in, w_in, 9, roi_chs, cond_dim, shapes)
    # ctx: s1(mean,roi)=4c0 + s2(mean,roi)=8c0; roi: s1(ctr,ctr-surr)=4c0 + s2(ctr,mean)=4c0
    raw_pool = 20 * c0
    enc_out = 4 * c0
    shapes["enc_fuse"] = (enc_out, raw_pool)
    enc_m += enc_out * raw_pool
    enc_p = sum(r * c + r for r, c in shapes.values())
    return shapes, enc_out, enc_p, enc_m


def policy_encoder_spec(
    spatial_shape: Sequence[int],
    base_c: int,
    cond_dim: int,
) -> tuple[dict[str, tuple[int, int]], int, int, int]:
    """Compact causal trajectory-history encoder ``(T, C) -> c0`` for ``H5_policy``."""
    if len(spatial_shape) != 2 or int(spatial_shape[0]) < 1 or int(spatial_shape[1]) < 1:
        raise ValueError(f"policy spatial_shape must be (T>=1, C>=1), got {spatial_shape!r}")
    if base_c < 1 or cond_dim < 1:
        raise ValueError(f"invalid policy base_c={base_c} or cond_dim={cond_dim}")
    t_len, c_in = int(spatial_shape[0]), int(spatial_shape[1])
    c0 = int(base_c)
    flat = t_len * c_in
    shapes: dict[str, tuple[int, int]] = {
        "enc_t_proj": (c0, flat),
        "enc_film_t": (2 * c0, cond_dim),
    }
    enc_m = c0 * flat + 2 * c0 * cond_dim + c0
    enc_p = sum(r * c + r for r, c in shapes.values())
    return shapes, c0, enc_p, enc_m


def forward_policy_encoder_jax(
    jax: Any, jnp: Any, img: Any, cond: Any, c0: int, wb_fn: Any,
) -> Any:
    """Pure-JAX causal trajectory encoder forward (2 GEMVs + ReLU + FiLM)."""
    bsz = img.shape[0]
    flat = img.astype(jnp.float32).reshape(bsz, -1)
    tw, tb = wb_fn("enc_t_proj")
    z = jax.nn.relu(flat @ tw.T + tb)
    fw, fb = wb_fn("enc_film_t")
    film = cond @ fw.T + fb
    return z * (1.0 + film[:, :c0]) + film[:, c0:]


def forward_spatial2d_encoder_jax(
    jax: Any,
    jnp: Any,
    lax: Any,
    img: Any,
    cond: Any,
    c0: int,
    *,
    wb_fn: Any,
    pw_fn: Any,
    dw2d_fn: Any,
    edge_grad_lap_fn: Any,
) -> Any:
    """Pure-JAX dual-stream multi-scale ROI+context 2D DW-sep encoder."""
    zf = img.astype(jnp.float32) / 255.0 if img.dtype == jnp.uint8 else img.astype(jnp.float32)
    bsz, hi, wi, _ = zf.shape
    ctx_raw = zf[..., :4]
    roi_raw = zf[..., 4:8]

    y01 = (jnp.arange(hi, dtype=jnp.float32) + 0.5) / float(hi)
    x01 = (jnp.arange(wi, dtype=jnp.float32) + 0.5) / float(wi)
    yy = jnp.broadcast_to((2.0 * y01 - 1.0)[None, :, None, None], (bsz, hi, wi, 1))
    xx = jnp.broadcast_to((2.0 * x01 - 1.0)[None, None, :, None], (bsz, hi, wi, 1))

    rx = cond[:, 0][:, None, None, None]
    ry = cond[:, 1][:, None, None, None]
    dx = jnp.broadcast_to(x01[None, None, :, None], (bsz, hi, wi, 1)) - rx
    dy = jnp.broadcast_to(y01[None, :, None, None], (bsz, hi, wi, 1)) - ry
    rg = jnp.exp(-(dx * dx + dy * dy) / (2.0 * 0.12 * 0.12))
    cg2, cl2 = edge_grad_lap_fn(jnp, ctx_raw[..., :1])
    z_ctx = jnp.concatenate([
        ctx_raw - 0.5,
        jnp.log(cg2 + 1e-6) / 6.0,
        jnp.log(cl2 + 1e-6) / 6.0,
        xx, yy, dx, dy, rg,
    ], axis=-1)

    if cond.shape[1] >= 8:
        rcx = (0.5 + cond[:, 6])[:, None, None, None]
        rcy = (0.5 + cond[:, 7])[:, None, None, None]
    else:
        rcx = jnp.full((bsz, 1, 1, 1), 0.5, dtype=jnp.float32)
        rcy = jnp.full((bsz, 1, 1, 1), 0.5, dtype=jnp.float32)
    rdx = jnp.broadcast_to(x01[None, None, :, None], (bsz, hi, wi, 1)) - rcx
    rdy = jnp.broadcast_to(y01[None, :, None, None], (bsz, hi, wi, 1)) - rcy
    rrg = jnp.exp(-(rdx * rdx + rdy * rdy) / (2.0 * 0.20 * 0.20))
    rg2, rl2 = edge_grad_lap_fn(jnp, roi_raw[..., :1])
    z_roi = jnp.concatenate([
        roi_raw - 0.5,
        jnp.log(rg2 + 1e-6) / 6.0,
        jnp.log(rl2 + 1e-6) / 6.0,
        rdx, rdy, rrg,
    ], axis=-1)

    def _gauss_pool(fm: Any, cx: Any, cy: Any, sigma: float) -> Any:
        fh, fw = fm.shape[1], fm.shape[2]
        fy = (jnp.arange(fh, dtype=jnp.float32) + 0.5) / float(fh)
        fx = (jnp.arange(fw, dtype=jnp.float32) + 0.5) / float(fw)
        d2 = (fx[None, None, :, None] - cx) ** 2 + (fy[None, :, None, None] - cy) ** 2
        wt = jnp.exp(-d2 / (2.0 * sigma * sigma))
        wt = wt / jnp.maximum(jnp.sum(wt, axis=(1, 2), keepdims=True), 1e-8)
        return jnp.sum(fm * wt, axis=(1, 2))

    def _run_branch(
        tag: str, z: Any, chs: tuple[int, int, int], cx: Any, cy: Any, is_roi: bool,
    ) -> list[Any]:
        ci = z.shape[-1]
        c1 = chs[0]
        stw, stb = wb_fn(f"enc_{tag}_stem")
        if hi % 4 == 0 and wi % 4 == 0:
            ho, wo = hi // 4, wi // 4
            zp = jnp.transpose(z.reshape(bsz, ho, 4, wo, 4, ci), (0, 1, 3, 2, 4, 5)).reshape(
                bsz * ho * wo, 16 * ci
            )
            z = (zp @ stw.T + stb).reshape(bsz, ho, wo, c1)
        else:
            ker = jnp.transpose(stw.reshape(c1, 4, 4, ci), (1, 2, 3, 0))
            z = lax.conv_general_dilated(
                z, ker, window_strides=(4, 4), padding="SAME",
                dimension_numbers=("NHWC", "HWIO", "NHWC"),
            ) + stb
        out_p: list[Any] = []
        for si, co in enumerate(chs):
            if si > 0:
                ddw, ddb = wb_fn(f"enc_{tag}_ds_dw{si}")
                dpw, dpb = wb_fn(f"enc_{tag}_ds_pw{si}")
                z = pw_fn(dw2d_fn(z, ddw, ddb, 2, 2), dpw, dpb)
            kh = 3 if si == 2 else 5
            dw, db = wb_fn(f"enc_{tag}_dw{si}")
            lnw, lnb = wb_fn(f"enc_ln_{tag}{si}")
            p1w, p1b = wb_fn(f"enc_{tag}_pw1_{si}")
            p2w, p2b = wb_fn(f"enc_{tag}_pw2_{si}")
            fw_m, fb_m = wb_fn(f"enc_film_{tag}{si}")
            u = dw2d_fn(z, dw, db, kh, 1)
            um = jnp.mean(u, axis=-1, keepdims=True)
            uv = jnp.mean((u - um) ** 2, axis=-1, keepdims=True)
            u = (u - um) * lax.rsqrt(uv + 1e-5) * lnw[:, 0] + lnb
            ush = u.shape
            uf = jax.nn.relu(u.reshape(-1, co) @ p1w.T + p1b)
            u = (uf @ p2w.T + p2b).reshape(ush)
            film = cond @ fw_m.T + fb_m
            z = z + u * (1.0 + film[:, :co][:, None, None, :]) + film[:, co:][:, None, None, :]
            if si >= 1:
                gm = jnp.mean(z, axis=(1, 2))
                gp = _gauss_pool(z, cx, cy, 0.22 if is_roi else 0.16)
                if is_roi and si == 1:
                    out_p.extend((gp, gp - gm))
                elif is_roi:
                    out_p.extend((gp, gm))
                else:
                    out_p.extend((gm, gp))
        return out_p

    pooled = _run_branch("ctx", z_ctx, (c0, 2 * c0, 4 * c0), rx, ry, False)
    pooled.extend(_run_branch("roi", z_roi, (c0, 2 * c0, 2 * c0), rcx, rcy, True))
    cat = jnp.concatenate(pooled, axis=-1)
    fuw, fub = wb_fn("enc_fuse")
    return jax.nn.relu(cat @ fuw.T + fub)


def policy_action_ce_jax(
    jnp: Any,
    logits: Any,
    actions: Any,
    *,
    valid: Any | None = None,
    weights: Any | None = None,
) -> Any:
    """Numerically stable 4-class cross-entropy for ``H5_policy`` action logits."""
    lmax = jnp.max(logits, axis=-1, keepdims=True)
    lse = lmax[:, 0] + jnp.log(jnp.sum(jnp.exp(logits - lmax), axis=-1) + 1e-12)
    act = jnp.clip(actions.astype(jnp.int32), 0, POLICY_NUM_ACTIONS - 1)
    picked = jnp.take_along_axis(logits, act[:, None], axis=-1)[:, 0]
    ce = lse - picked
    w = jnp.ones_like(ce) if valid is None else valid.astype(jnp.float32)
    if weights is not None:
        w = w * weights.astype(jnp.float32)
    ws = jnp.sum(w)
    return jnp.where(ws > 0.0, jnp.sum(ce * w) / jnp.maximum(ws, 1e-6), jnp.float32(0.0))


# ---------------------------------------------------------------------------
# Exact Cortex-A7 `a7_strict_64b` cycle / latency / SRAM / SI-mJ billing
# ---------------------------------------------------------------------------


def _ceil_mcyc(macs: int, mcyc: int) -> int:
    return (int(macs) * int(mcyc) + 999) // 1_000


def _vd_slip_ms(lat_ms: float, t_vd_ms: float) -> float:
    if lat_ms <= t_vd_ms or t_vd_ms <= 0.0:
        return 0.0
    return math.ceil(lat_ms / t_vd_ms) * t_vd_ms - lat_ms


def estimate_a7_strict_cost(
    profile: Any,
    dims: Mapping[str, Any],
    *,
    quant_mode: str = "int8",
    feature_cycles_override: int | None = None,
) -> dict[str, Any]:
    """Exact layer-by-layer ``a7_strict_64b`` integer cycle/SRAM/energy bound.

    Mirrors ``af/vision/src/afqw/cost.rs`` for ``scenenet`` (``physics`` and
    ``spatial2d``) and ``policy``.
    """
    import af_common as ac

    kind = str(dims["kind"])
    if kind in ("cross_zone_rel", "sem_target_2d"):
        from af_sem1 import estimate_sem_a7_strict_cost
        return estimate_sem_a7_strict_cost(
            profile, dims, quant_mode=quant_mode,
            feature_cycles_override=feature_cycles_override,
        )
    fmode = str(dims.get("feature_mode", "physics"))
    sp = tuple(int(v) for v in dims["spatial_shape"])
    c0 = int(dims["base_c"])
    cond_dim = int(dims["cond_dim"])
    in_dim = int(dims["in_dim"])
    h = int(dims["hidden"])
    d_ff = int(dims["d_ff"])
    out_dim = int(dims["out_dim"])
    k_exp = int(dims["num_experts"])
    top_k = int(dims.get("top_k", 1))
    head_rows = out_dim + 1
    qm = ac.QuantMode(quant_mode)
    pw_rate = MCYC_PW_I4 if ac.bits_for_layer("enc_stem", qm) == 4 else MCYC_PW_I8

    enc_shapes, enc_out, _, _ = ac.physics_res_encoder_spec(
        kind, sp, c0, cond_dim, feature_mode=fmode
    )
    enc_mac_cyc = 0
    enc_nonmac = 0
    peak_act_elems = 0

    if kind == "policy":
        t_len, c_in = sp
        flat = t_len * c_in
        enc_mac_cyc = _ceil_mcyc(c0 * flat, MCYC_GEMV) + _ceil_mcyc(2 * c0 * cond_dim, MCYC_GEMV)
        enc_nonmac = c0 * CYC_RELU_ELEM + c0 * CYC_FILM_ELEM
        peak_act_elems = flat + 3 * c0
        feat_cyc = (
            FEAT_CYC_POL_BASE
            if fmode == ac.FeatureMode.PHYSICS_V2_BASE.value
            else FEAT_CYC_POL_V2
        )
    elif kind == "scenenet" and fmode == ac.FeatureMode.SPATIAL2D.value:
        hi, wi, _ = sp
        enc_nonmac += 2 * hi * wi * CYC_SCENE_STEM_PREP_PX
        for ci, chs in ((11, (c0, 2 * c0, 4 * c0)), (9, (c0, 2 * c0, 2 * c0))):
            hc, wc = (hi + 3) // 4, (wi + 3) // 4
            enc_mac_cyc += _ceil_mcyc(hc * wc * chs[0] * 16 * ci, pw_rate)
            peak_act_elems = max(peak_act_elems, hi * wi * ci + hc * wc * chs[0])
            for si, co in enumerate(chs):
                if si > 0:
                    pc = chs[si - 1]
                    hc, wc = (hc + 1) // 2, (wc + 1) // 2
                    hw = hc * wc
                    enc_mac_cyc += _ceil_mcyc(hw * pc * 4, MCYC_DW_S2) + _ceil_mcyc(hw * co * pc, pw_rate)
                hw = hc * wc
                k2, kr = (9, MCYC_DW3_S1) if si == 2 else (25, MCYC_DW5_S1)
                mid = 2 * co
                enc_mac_cyc += (
                    _ceil_mcyc(hw * co * k2, kr)
                    + _ceil_mcyc(hw * 2 * co * mid, pw_rate)
                    + _ceil_mcyc(2 * co * cond_dim, MCYC_GEMV)
                )
                enc_nonmac += hw * (co * CYC_LAYERNORM_ELEM + mid * CYC_RELU_ELEM + co * CYC_FILM_ELEM)
                if si >= 1:
                    enc_nonmac += hw * CYC_ROI_WEIGHT_PX + hw * co * 2 * CYC_POOL_ELEM
                peak_act_elems = max(peak_act_elems, hw * (2 * co + mid))
        raw_pool = 20 * c0
        enc_mac_cyc += _ceil_mcyc(enc_out * raw_pool, MCYC_GEMV)
        enc_nonmac += enc_out * CYC_RELU_ELEM
        peak_act_elems += raw_pool + enc_out
        feat_cyc = FEAT_CYC_SC_SPATIAL2D
    elif kind == "scenenet":
        hi, wi, c_raw = sp
        ci = c_raw + 7
        chs = (c0, 2 * c0, 2 * c0)
        enc_nonmac += hi * wi * CYC_SCENE_STEM_PREP_PX
        hc, wc = (hi + 3) // 4, (wi + 3) // 4
        enc_mac_cyc += _ceil_mcyc(hc * wc * chs[0] * 16 * ci, pw_rate)
        peak_act_elems = max(peak_act_elems, hi * wi * ci + hc * wc * chs[0])
        for si, co in enumerate(chs):
            if si > 0:
                pc = chs[si - 1]
                hc, wc = (hc + 1) // 2, (wc + 1) // 2
                hw = hc * wc
                enc_mac_cyc += _ceil_mcyc(hw * pc * 4, MCYC_DW_S2) + _ceil_mcyc(hw * co * pc, pw_rate)
            hw = hc * wc
            mid = 2 * co
            enc_mac_cyc += (
                _ceil_mcyc(hw * co * 25, MCYC_DW5_S1)
                + _ceil_mcyc(hw * 2 * co * mid, pw_rate)
                + _ceil_mcyc(2 * co * cond_dim, MCYC_GEMV)
            )
            enc_nonmac += hw * (co * CYC_LAYERNORM_ELEM + mid * CYC_GELU_ELEM + co * CYC_FILM_ELEM)
            if si >= 1:
                enc_nonmac += hw * CYC_ROI_WEIGHT_PX + hw * co * 2 * CYC_POOL_ELEM
            peak_act_elems = max(peak_act_elems, hw * (2 * co + mid))
        peak_act_elems += enc_out
        feat_cyc = FEAT_CYC_SC_PHYS
    else:
        raise ValueError(f"estimate_a7_strict_cost unsupported (kind={kind!r}, feature_mode={fmode!r})")

    if feature_cycles_override is not None:
        if feature_cycles_override < 0:
            raise ValueError(f"feature_cycles_override must be >= 0 (got {feature_cycles_override})")
        feat_cyc = int(feature_cycles_override)

    trunk_in = in_dim + enc_out
    stem_m = h * trunk_in
    rtr_m = (k_exp * h) if k_exp > 1 else 0
    mid_m = top_k * 2 * h * d_ff
    head_m = head_rows * h
    trunk_mac_cyc = (
        _ceil_mcyc(stem_m, MCYC_GEMV)
        + _ceil_mcyc(rtr_m, MCYC_GEMV)
        + _ceil_mcyc(mid_m, MCYC_GEMV)
        + _ceil_mcyc(head_m, MCYC_GEMV)
    )
    trunk_nonmac = (
        in_dim * CYC_FEAT_NORM_ELEM
        + h * CYC_RELU_ELEM
        + top_k * (d_ff + h) * CYC_RELU_ELEM
        + (k_exp * CYC_SOFTMAX_EXPERT if k_exp > 1 else 0)
        + CYC_HEAD_EPILOGUE
    )
    if kind == "policy":
        trunk_nonmac += POLICY_NUM_ACTIONS * CYC_SOFTMAX_EXPERT

    a7_mac_cyc = enc_mac_cyc + trunk_mac_cyc
    nonmac_cyc = enc_nonmac + trunk_nonmac
    a7_total_cyc = feat_cyc + a7_mac_cyc + nonmac_cyc

    isa_key = str(profile.compute.isa).strip().lower()
    # Unknown ISA strings fall back conservatively to Scalar32 (4x) to avoid under-billing.
    isa_pm = ISA_MAC_SCALE_PERMILLE.get(isa_key, 4_000)
    tgt_mac_cyc = _ceil_mcyc(a7_mac_cyc, isa_pm)
    tgt_total_cyc = feat_cyc + tgt_mac_cyc + nonmac_cyc

    clk_mhz = max(1.0, float(profile.compute.clock_mhz))
    pwr_mw = max(0.0, float(profile.compute.active_power_mw))
    lat_ms = tgt_total_cyc / (clk_mhz * 1e3)
    a7_800_ms = a7_total_cyc / 800_000.0
    act_macs = int(dims["active_macs"])
    flat_800_ms = (act_macs * FLAT_REF_CYC_PER_MAC_A7 + feat_cyc) / 800_000.0

    # Exact AFQW v1 weight + per-row f32 scale + i32 Q16.16 bias bytes (8-byte aligned).
    all_shapes = dict(enc_shapes)
    all_shapes["stem"] = (h, trunk_in)
    if k_exp > 1:
        all_shapes["router"] = (k_exp, h)
    for e in range(k_exp):
        all_shapes[f"expert_{e}_fc1"] = (d_ff, h)
        all_shapes[f"expert_{e}_fc2"] = (h, d_ff)
    all_shapes["head"] = (head_rows, h)
    w_bytes = 0
    sb_bytes = 0
    for lname, (rows, cols) in all_shapes.items():
        bits = ac.bits_for_layer(lname, qm)
        nw = rows * cols
        raw_w = nw if bits == 8 else (nw + 1) // 2
        w_bytes += ac.align_up8(raw_w)
        sb_bytes += ac.align_up8(rows * 4) + ac.align_up8(rows * 4)
    trunk_act_elems = in_dim + enc_out + 2 * h + d_ff + k_exp + head_rows
    peak_act_sram_bytes = ac.align_up8((peak_act_elems + trunk_act_elems) * 4)
    total_ram_bytes = w_bytes + sb_bytes + peak_act_sram_bytes

    return {
        "model": "a7_strict_64b",
        "isa": isa_key,
        "isa_mac_scale_permille": isa_pm,
        "clock_mhz": clk_mhz,
        "quant_mode": str(qm),
        "feature_cycles": feat_cyc,
        "enc_mac_cycles": enc_mac_cyc,
        "enc_nonmac_cycles": enc_nonmac,
        "trunk_mac_cycles": trunk_mac_cyc,
        "trunk_nonmac_cycles": trunk_nonmac,
        "a7_total_cycles": a7_total_cyc,
        "target_total_cycles": tgt_total_cyc,
        "latency_ms": lat_ms,
        "a7_800mhz_latency_ms": a7_800_ms,
        "flat_ref_800mhz_latency_ms": flat_800_ms,
        "weight_bytes": w_bytes,
        "scale_bias_bytes": sb_bytes,
        "peak_act_sram_bytes": peak_act_sram_bytes,
        "total_ram_bytes": total_ram_bytes,
        "energy_mj": pwr_mw * lat_ms * 1e-3,
        "energy_mwh": pwr_mw * lat_ms / MW_MS_PER_MWH,
        "vd_slip_60hz_ms": _vd_slip_ms(lat_ms, 1000.0 / 60.0),
        "vd_slip_200hz_ms": _vd_slip_ms(lat_ms, 5.0),
    }


# ---------------------------------------------------------------------------
# Feature extraction: scenenet_spatial2d & H5_policy
# ---------------------------------------------------------------------------


def extract_scenenet_spatial2d_batch(
    raw_obs: Mapping[str, Any],
    raw_gt: Mapping[str, Any] | None,
    raw_meta: Mapping[str, Any],
    *,
    profile: Any,
    defocus_scale_um: float,
    include_spatial: bool = True,
    anchor_mode: SceneAnchorMode | str = SceneAnchorMode.EXPECTED_TRAVEL,
    np: Any = None,
) -> dict[str, Any] | None:
    """Extract strictly phase-free dual-stream ROI+context ``scenenet_spatial2d`` batch.

    Reads ONLY ``ycc_128x96``, ``ycc_192x128``, and ``scalar[:, :12]``. Never
    touches any phase tensor or ``gt.*`` when forming ``x``, ``img``, ``cond``,
    or ``anchor_*``.
    """
    import af_common as ac

    if np is None:
        import numpy as np  # type: ignore[no-redef]
    ad = ac.import_af_dataset()
    for obs_name in raw_obs:
        low = str(obs_name).lower()
        if any(tok in low for tok in ad.FORBIDDEN_OBS_TOKENS):
            raise ac.OracleLeakageError(f"forbidden obs tensor {obs_name!r}")
    if "ycc_192x128" not in raw_obs:
        raise ValueError("scenenet spatial2d requires obs tensor 'ycc_192x128'")
    if "ycc_128x96" not in raw_obs or "scalar" not in raw_obs:
        raise ValueError("scenenet spatial2d requires obs tensors 'ycc_128x96' and 'scalar'")

    # Pass ONLY the two phase-free legacy tensors into the base extractor.
    base_obs = {"ycc_128x96": raw_obs["ycc_128x96"], "scalar": raw_obs["scalar"]}
    base = ac.extract_afds_physics_batch(
        base_obs, None, raw_meta,
        profile=profile, kind="scenenet",
        defocus_scale_um=defocus_scale_um,
        include_spatial=include_spatial,
        feature_mode=ac.FeatureMode.PHYSICS,
        np=np,
    )
    if base is None:
        return None
    sc_raw = np.nan_to_num(
        np.asarray(raw_obs["scalar"], dtype=np.float32)[:, :12],
        nan=0.0, posinf=0.0, neginf=0.0,
    )
    n = int(sc_raw.shape[0])
    shoot_f = np.maximum(sc_raw[:, 4], 0.5)
    fl_mm = np.maximum(sc_raw[:, 5], 1.0)
    roi_nx = np.clip(sc_raw[:, 8], 0.0, 1.0)
    roi_ny = np.clip(sc_raw[:, 9], 0.0, 1.0)
    nom_opt_um = base["nom_opt_um"]

    anc_mu, anc_sig, z_h_um, z_mfd_um = scene_anchor_arrays_np(
        np, profile,
        shoot_f=shoot_f, fl_mm=fl_mm, nom_opt_um=nom_opt_um,
        defocus_scale_um=defocus_scale_um, anchor_mode=anchor_mode,
    )
    z_park_um = anc_mu + nom_opt_um

    yhi_u8 = np.asarray(raw_obs["ycc_192x128"], dtype=np.uint8)
    if yhi_u8.ndim != 4 or yhi_u8.shape[1] != 3 or yhi_u8.shape[2] < SPATIAL2D_H or yhi_u8.shape[3] < SPATIAL2D_W:
        raise ValueError(f"unexpected ycc_192x128 shape {yhi_u8.shape!r}")
    hh, hw = int(yhi_u8.shape[2]), int(yhi_u8.shape[3])
    ch, cw = SPATIAL2D_H, SPATIAL2D_W
    x0 = np.clip(np.rint(roi_nx * hw - 0.5 * cw).astype(np.int32), 0, hw - cw)
    y0 = np.clip(np.rint(roi_ny * hh - 0.5 * ch).astype(np.int32), 0, hh - ch)
    crop_off_x = np.clip((roi_nx * hw - (x0 + 0.5 * cw)) / float(cw), -0.5, 0.5).astype(np.float32)
    crop_off_y = np.clip((roi_ny * hh - (y0 + 0.5 * ch)) / float(ch), -0.5, 0.5).astype(np.float32)

    extra_x = np.stack([
        np.clip(z_park_um / defocus_scale_um, 0.0, 15.0),
        np.log1p(np.maximum(anc_sig, 0.0)) / 6.0,
        np.clip(z_h_um / defocus_scale_um, 0.0, 10.0),
        np.clip(z_mfd_um / defocus_scale_um, 0.0, 30.0),
        crop_off_x,
        crop_off_y,
    ], axis=1).astype(np.float32)
    feat = np.nan_to_num(np.concatenate([base["x"], extra_x], axis=1), nan=0.0, posinf=0.0, neginf=0.0)
    cond = np.concatenate([base["cond"], np.stack([crop_off_x, crop_off_y], axis=1)], axis=1).astype(np.float32)

    img_out = None
    if include_spatial:
        roi_u8 = np.empty((n, ch, cw, 3), dtype=np.uint8)
        for i in range(n):
            yi, xi = int(y0[i]), int(x0[i])
            roi_u8[i] = np.transpose(yhi_u8[i, :, yi : yi + ch, xi : xi + cw], (1, 2, 0))
        ry = roi_u8[:, :, :, 0].astype(np.float32) / 255.0
        _, _, _, rl1 = ac._edge_grad_lap_sq_np(np, ry)  # noqa: SLF001
        ry2 = ry.reshape(n, ch // 2, 2, cw // 2, 2).mean(axis=(2, 4))
        _, _, _, rl2 = ac._edge_grad_lap_sq_np(np, ry2)  # noqa: SLF001
        rl2_up = np.repeat(np.repeat(rl2, 2, axis=1), 2, axis=2)
        br = np.log(rl1 + 1e-6) - np.log(rl2_up + 1e-6)
        br_u8 = np.clip((br + 6.0) * (255.0 / 12.0), 0.0, 255.0).astype(np.uint8)
        img_out = np.concatenate([base["img"], roi_u8, br_u8[:, :, :, None]], axis=3)

    um_step = float(profile.lens.um_per_step)
    if raw_gt is not None:
        rt = np.asarray(raw_gt["roi_target"], dtype=np.float32)
        y_um = rt[:, 3] * np.float32(um_step)
        subj_d = rt[:, 0].astype(np.float32)
    else:
        y_um = np.zeros((n,), dtype=np.float32)
        subj_d = np.zeros((n,), dtype=np.float32)
    ok = np.isfinite(y_um)
    if not np.any(ok):
        return None
    res: dict[str, Any] = {
        "x": feat[ok].astype(np.float32),
        "y_um": y_um[ok].astype(np.float32),
        "cmd_um": base["cmd_um"][ok],
        "nom_opt_um": nom_opt_um[ok],
        "anchor_mu_um": anc_mu[ok],
        "anchor_sig_um": anc_sig[ok],
        "cond": cond[ok],
        "ev": base["ev"][ok],
        "valid_mask": base["valid_mask"][ok],
        "sample_hash": base["sample_hash"][ok],
        "group_hash": base["group_hash"][ok],
        "depth_kind": base["depth_kind"][ok],
        "subj_depth_m": subj_d[ok],
        "shoot_f": shoot_f[ok].astype(np.float32),
        "fl_mm": fl_mm[ok].astype(np.float32),
    }
    if "source_stratum" in raw_meta:
        res["source_stratum"] = np.asarray(raw_meta["source_stratum"], dtype=np.uint8)[ok].copy()
    if img_out is not None:
        res["img"] = img_out[ok]
    return res


def _laplace_cdf_np(np: Any, x: Any, mu: Any, b: Any) -> Any:
    z = (x - mu) / np.maximum(b, 1e-3)
    return np.where(z <= 0.0, 0.5 * np.exp(np.clip(z, -40.0, 0.0)), 1.0 - 0.5 * np.exp(np.clip(-z, -40.0, 0.0)))


def policy_oracle_actions_np(
    np: Any,
    resid_um: Any,
    half_dof_um: Any,
    fl_def_um: Any,
    *,
    low_snr: Any,
    budget_exhausted: Any | None = None,
) -> Any:
    """Deterministic 4-class oracle action label ``{commit, refine, bracket, abstain}``."""
    r = np.abs(np.asarray(resid_um, dtype=np.float64))
    hd = np.maximum(np.asarray(half_dof_um, dtype=np.float64), 1e-3)
    fl = np.maximum(np.asarray(fl_def_um, dtype=np.float64), hd)
    ref_hi = np.maximum(2.0 * fl, 4.0 * hd)
    ls = np.asarray(low_snr, dtype=bool)
    be = np.zeros(r.shape, dtype=bool) if budget_exhausted is None else np.asarray(budget_exhausted, dtype=bool)
    act = np.full(r.shape, int(PolicyAction.BRACKET), dtype=np.uint8)
    act[r <= ref_hi] = int(PolicyAction.REFINE)
    act[(r > fl) & (ls | be)] = int(PolicyAction.ABSTAIN)
    act[r <= hd] = int(PolicyAction.COMMIT)
    return act


def extract_policy_batch(
    raw_obs: Mapping[str, Any],
    raw_gt: Mapping[str, Any] | None,
    raw_meta: Mapping[str, Any],
    *,
    profile: Any,
    defocus_scale_um: float,
    include_spatial: bool = True,
    feature_mode: Any = "physics_v2",
    np: Any = None,
) -> dict[str, Any] | None:
    """Extract causal ``H5_policy`` trajectory features from ``AFDSHD02`` ``defocus2/3``.

    Target ``y_um = |gt.target[:, 1]|`` is unsigned residual defocus (matching
    the closed-loop ``H5_policy`` sensitivity contract) paired with 4-class
    ``policy_action`` (``commit/refine/bracket/abstain``). Phase tensors are
    strictly gated off when ``feature_mode == 'physics_v2_base'``, on CDAF-only
    profiles, or when ``phase_step_idx_last`` is invalid (e.g. ``outer_37``).
    """
    import af_common as ac
    import af_features_v2 as fv2

    if np is None:
        import numpy as np  # type: ignore[no-redef]
    fmode = ac.FeatureMode(feature_mode)
    if fmode not in (ac.FeatureMode.PHYSICS_V2_BASE, ac.FeatureMode.PHYSICS_V2_STACK, ac.FeatureMode.PHYSICS_V2):
        raise ValueError(f"kind='policy' requires physics_v2_base or physics_v2, got {fmode!s}")
    ad = ac.import_af_dataset()
    for obs_name in raw_obs:
        low = str(obs_name).lower()
        if any(tok in low for tok in ad.FORBIDDEN_OBS_TOKENS):
            raise ac.OracleLeakageError(f"forbidden obs tensor {obs_name!r}")
    for req_k in ("cdaf_seq", "roi_luma_seq", "scalar_seq", "roi_native_seq", "subtile_dfd_seq", "roi_exp_meta_seq"):
        if req_k not in raw_obs:
            raise ValueError(f"AFDSHD02 policy missing obs tensor {req_k!r}")

    vm = np.asarray(raw_meta["valid_mask"], dtype=np.uint32)
    n = int(vm.shape[0])
    if n == 0:
        return None
    um_step = float(profile.lens.um_per_step)
    lash = float(profile.lens.actuator.backlash_steps)
    pitch_um = float(profile.sensor.pixel_pitch_um)
    stroke_um = profile_park_stroke_um(profile)

    sc_full = np.asarray(raw_obs["scalar_seq"], dtype=np.float32)
    t_len = int(sc_full.shape[1])
    if t_len < 2:
        raise ValueError(f"policy requires T >= 2 trajectory steps, got {t_len}")
    sc_zero = np.zeros((*sc_full.shape[:-1], 26), dtype=np.float32)
    sc_zero[..., list(ac.AFDS_NON_PHASE_SCALAR_COLS)] = np.nan_to_num(
        sc_full[..., list(ac.AFDS_NON_PHASE_SCALAR_COLS)], nan=0.0, posinf=0.0, neginf=0.0
    )
    cd_seq = np.nan_to_num(np.asarray(raw_obs["cdaf_seq"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    cdp = ac._cdaf_physics_cols_np(np, cd_seq)  # noqa: SLF001

    cmd_seq_p = sc_zero[:, :, 8]
    dir_seq = sc_zero[:, :, 9]
    opt_seq_um = ac.nominal_opt_rel_um_np(np, cmd_seq_p, dir_seq, um_per_step=um_step, backlash_steps=lash)
    z_rel_um = opt_seq_um - opt_seq_um[:, -1:]
    nom_opt_um = opt_seq_um[:, -1].astype(np.float32)
    cmd_um = (cmd_seq_p[:, -1] * np.float32(um_step)).astype(np.float32)
    af_f = np.maximum(sc_zero[:, :, 5], 0.5)
    shoot_f = np.maximum(sc_zero[:, -1, 6], 0.5)
    fl_mm = np.maximum(sc_zero[:, -1, 7], 1.0)
    blur_um = np.maximum(sc_zero[:, :, 19], 0.0)
    ev = sc_zero[:, -1, 0].astype(np.float32)

    # Pure-DfD causal Lorentzian + 4x4 sub-tile + (when v2) pillbox-OTF anchors.
    base_kind = "defocus3" if t_len == 3 else "defocus2"
    dfd_obs = {"cdaf_seq": cd_seq, "roi_luma_seq": raw_obs["roi_luma_seq"], "scalar_seq": sc_zero}
    base = ac.extract_afds_physics_batch(
        dfd_obs, None, raw_meta,
        profile=profile, kind=base_kind,
        defocus_scale_um=defocus_scale_um, include_spatial=False, np=np,
    )
    assert base is not None
    sub = fv2._compute_subtile_dfd_v2_np(  # noqa: SLF001
        np, raw_obs["subtile_dfd_seq"], raw_obs["roi_exp_meta_seq"],
        z_rel_um, af_f, blur_um, pitch_um=pitch_um, defocus_scale_um=defocus_scale_um,
    )
    otf = fv2._compute_pillbox_otf_dfd_v2_np(  # noqa: SLF001
        np, raw_obs["roi_native_seq"], raw_obs["roi_exp_meta_seq"],
        z_rel_um, dir_seq, af_f, blur_um,
        fallback_pitch_um=pitch_um, defocus_scale_um=defocus_scale_um,
    )
    mu_lor = base["anchor_mu_um"].astype(np.float32)
    sig_lor = np.maximum(base["anchor_sig_um"].astype(np.float32), 2.0)
    mu_dfd = np.where(otf["ok"], otf["anchor_mu_um"], sub["anchor_mu_um"]).astype(np.float32)
    sig_dfd = np.maximum(np.where(otf["ok"], otf["anchor_sig_um"], sub["anchor_sig_um"]).astype(np.float32), 2.0)

    # Phase-gated causal ZNCC summary (strictly 0 on physics_v2_base, CDAF, and outer_37).
    ph_feats = np.zeros((n, 10), dtype=np.float32)
    has_ph = np.zeros((n,), dtype=np.float32)
    ph_strong = np.zeros((n,), dtype=bool)
    mu_ph = np.zeros((n,), dtype=np.float32)
    sig_ph = np.full((n,), 1e4, dtype=np.float32)
    use_phase = (
        fmode != ac.FeatureMode.PHYSICS_V2_BASE
        and bool(profile.has_phase)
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
            pi0 = np.flatnonzero(ok_p)
            si0 = pidx[pi0]
            pd_en = np.nan_to_num(sc_full[pi0, si0, 17], nan=0.0) > 0.5
            pi = pi0[pd_en]
            si = si0[pd_en]
            if pi.size > 0:
                sc_lag = np.nan_to_num(sc_full[pi, si, 21], nan=0.0, posinf=0.0, neginf=0.0)
                fb_k = np.where(sc_lag > 0.0, sc_lag, max(float(profile.k_pd_um_per_px()), 1.0))
                pmr = fv2._compute_multirow_phase_v2_np(  # noqa: SLF001
                    np,
                    np.asarray(raw_obs["phase_left_last"])[pi],
                    np.asarray(raw_obs["phase_right_last"])[pi],
                    np.asarray(raw_obs["phase_left_clip_last"])[pi],
                    np.asarray(raw_obs["phase_right_clip_last"])[pi],
                    np.asarray(raw_obs["phase_strip_meta_last"])[pi],
                    fallback_k_pd=fb_k,
                    defocus_scale_um=defocus_scale_um,
                    include_tiles4x4=False,
                )
                d_opt = opt_seq_um[pi, -1] - opt_seq_um[pi, si]
                pmu = (pmr["wx_mu_um"] - d_opt).astype(np.float32)
                ppk = np.clip(pmr["wx_pk"].astype(np.float32), -1.0, 1.0)
                ppkr = np.clip(pmr["wx_pkr"].astype(np.float32), 0.0, 5.0)
                psnr = pmr["row_snr_n"].mean(axis=1).astype(np.float32)
                psig = np.clip(
                    np.where(ppk > 0.25, 25.0 / np.maximum(ppk, 0.25) + 0.15 * np.abs(d_opt), 350.0),
                    15.0, 600.0,
                ).astype(np.float32)
                has_ph[pi] = 1.0
                ph_strong[pi] = (ppk > 0.45) & (ppkr > 0.15)
                mu_ph[pi] = pmu
                sig_ph[pi] = psig
                ph_feats[pi] = np.stack([
                    np.ones((pi.size,), np.float32),
                    (t_len - 1 - si).astype(np.float32) / float(max(1, t_len - 1)),
                    np.clip(d_opt / defocus_scale_um, -10.0, 10.0),
                    np.clip(pmu / defocus_scale_um, -10.0, 10.0),
                    np.log1p(psig) / 6.0,
                    ppk,
                    ppkr / 2.0,
                    psnr,
                    pmr["fg_bim"].astype(np.float32),
                    np.clip(np.abs(pmu - mu_dfd[pi]) / defocus_scale_um, 0.0, 10.0),
                ], axis=1).astype(np.float32)

    # Precision-fused causal posterior & DoF-normalized Laplace probabilities.
    w_dfd = 1.0 / np.square(sig_dfd)
    w_ph = np.where(ph_strong, 1.0 / np.square(sig_ph), 0.0)
    w_tot = w_dfd + w_ph
    mu_post = ((w_dfd * mu_dfd + w_ph * mu_ph) / w_tot).astype(np.float32)
    sig_post = np.clip(1.0 / np.sqrt(w_tot), 2.0, 800.0).astype(np.float32)

    coc_crit_um = float(profile.sensor.coc_crit_um)
    coc_fl_um = max(30.0, 2.5 * coc_crit_um)
    half_dof_um = np.maximum(coc_crit_um * shoot_f, 1.0).astype(np.float32)
    fl_def_um = np.maximum(coc_fl_um * shoot_f, half_dof_um).astype(np.float32)
    p_in_dof = (_laplace_cdf_np(np, half_dof_um, mu_post, sig_post) - _laplace_cdf_np(np, -half_dof_um, mu_post, sig_post)).astype(np.float32)
    p_in_fl = (_laplace_cdf_np(np, fl_def_um, mu_post, sig_post) - _laplace_cdf_np(np, -fl_def_um, mu_post, sig_post)).astype(np.float32)
    p_fl = np.clip(1.0 - p_in_fl, 0.0, 1.0).astype(np.float32)

    # Per-step causal trajectory sequence [N, T, 12].
    snr_hi = cdp["net_hi"] / np.maximum(cdp["sd_hi"], 1e-12)
    snr_lo = cdp["net_lo"] / np.maximum(cdp["sd_lo"], 1e-12)
    rev = np.zeros((n, t_len), dtype=np.float32)
    rev[:, 1:] = (np.abs(dir_seq[:, 1:] - dir_seq[:, :-1]) > 0.5).astype(np.float32)
    gyro_mag = np.hypot(sc_zero[:, :, 12], sc_zero[:, :, 13])
    dt_ms = np.maximum(sc_zero[:, :, 3], 0.0)
    clip_f = np.clip(cd_seq[:, :, 13], 0.0, 1.0)
    traj = np.stack([
        np.clip(z_rel_um / defocus_scale_um, -10.0, 10.0),
        dir_seq,
        rev,
        cdp["log_hi"] / 10.0,
        cdp["log_lo"] / 10.0,
        np.clip(np.arcsinh(snr_hi) / 5.0, -4.0, 4.0),
        np.clip(np.arcsinh(snr_lo) / 5.0, -4.0, 4.0),
        np.clip((cdp["log_hi"] - cdp["log_lo"]) / 4.0, -4.0, 4.0),
        clip_f,
        np.clip(gyro_mag / ac.ZAF_RING_PAN_INVALIDATE_RAD_S, 0.0, 5.0),
        np.log1p(dt_ms) / 5.0,
        np.log1p(blur_um) / 4.0,
    ], axis=-1).astype(np.float32)

    # 3-step CDAF bracket / curvature / prominence geometry (sorted by z_rel_um).
    ord_z = np.argsort(z_rel_um, axis=1)
    ar = np.arange(n)[:, None]
    zs = z_rel_um[ar, ord_z]
    hs = cdp["log_hi"][ar, ord_z]
    ls = cdp["log_lo"][ar, ord_z]
    span_um = np.maximum(zs[:, -1] - zs[:, 0], 0.0)
    pk_i = np.argmax(hs, axis=1)
    is_brack = ((t_len >= 3) & (pk_i > 0) & (pk_i < t_len - 1)).astype(np.float32)
    mono_up = np.all(hs[:, 1:] >= hs[:, :-1], axis=1).astype(np.float32)
    mono_dn = np.all(hs[:, 1:] <= hs[:, :-1], axis=1).astype(np.float32)
    prom_hi = np.clip((hs.max(axis=1) - hs.min(axis=1)) / 4.0, 0.0, 5.0)
    prom_lo = np.clip((ls.max(axis=1) - ls.min(axis=1)) / 4.0, 0.0, 5.0)
    cur_drop_hi = np.clip((hs.max(axis=1) - cdp["log_hi"][:, -1]) / 4.0, 0.0, 5.0)
    cur_drop_lo = np.clip((ls.max(axis=1) - cdp["log_lo"][:, -1]) / 4.0, 0.0, 5.0)
    if t_len >= 3:
        dx1 = np.maximum(zs[:, 1] - zs[:, 0], 1e-3)
        dx2 = np.maximum(zs[:, 2] - zs[:, 1], 1e-3)
        s1 = (hs[:, 1] - hs[:, 0]) / dx1
        s2 = (hs[:, 2] - hs[:, 1]) / dx2
        a_quad = (s2 - s1) / np.maximum(zs[:, 2] - zs[:, 0], 1e-3)
        vtx = np.where(
            a_quad < -1e-7,
            0.5 * (zs[:, 0] + zs[:, 1]) - s1 / (2.0 * np.minimum(a_quad, -1e-7)),
            zs[np.arange(n), pk_i],
        )
        curv_n = np.clip(a_quad * (defocus_scale_um ** 2), -10.0, 10.0)
        vtx_n = np.clip(vtx / defocus_scale_um, -10.0, 10.0)
    else:
        curv_n = np.zeros((n,), dtype=np.float32)
        vtx_n = np.clip(zs[np.arange(n), pk_i] / defocus_scale_um, -10.0, 10.0)

    n_rev = rev.sum(axis=1)
    last_dp_um = opt_seq_um[:, -1] - opt_seq_um[:, -2]
    lash_unc_um = np.where(dir_seq[:, -1] < 0.0, lash * um_step, 0.0)
    max_snr_hi = snr_hi.max(axis=1)
    max_snr_lo = snr_lo.max(axis=1)
    max_snr = np.maximum(max_snr_hi, max_snr_lo)
    tq20, tq50, tq80 = fv2._weighted_quantiles_np(  # noqa: SLF001
        np, sub["tile_mu_um"], sub["tile_conf"], fallback=sub["anchor_mu_um"],
    )
    tconf = sub["tile_conf"]
    focus_diop = np.clip(nom_opt_um / (fl_mm * fl_mm), -2.0, 20.0)
    elapsed_ms = dt_ms.sum(axis=1)

    core = np.stack([
        # Fused posterior & DoF-normalized risk (10)
        np.clip(mu_post / defocus_scale_um, -12.0, 12.0),
        np.clip(np.abs(mu_post) / defocus_scale_um, 0.0, 12.0),
        np.log1p(sig_post) / 6.0,
        np.clip(np.abs(mu_post) / half_dof_um, 0.0, 25.0) / 5.0,
        np.clip(sig_post / half_dof_um, 0.0, 25.0) / 5.0,
        np.clip(np.abs(mu_post) / fl_def_um, 0.0, 15.0) / 5.0,
        np.clip(sig_post / fl_def_um, 0.0, 15.0) / 5.0,
        p_in_dof,
        p_in_fl,
        p_fl,
        # DfD / OTF / Lorentzian anchors & disagreement (8)
        np.clip(mu_dfd / defocus_scale_um, -12.0, 12.0),
        np.log1p(sig_dfd) / 6.0,
        otf["ok"].astype(np.float32),
        np.clip(mu_lor / defocus_scale_um, -12.0, 12.0),
        np.log1p(sig_lor) / 6.0,
        np.clip(np.abs(mu_dfd - mu_lor) / defocus_scale_um, 0.0, 10.0),
        np.clip(sub["anchor_mu_um"] / defocus_scale_um, -12.0, 12.0),
        np.log1p(np.maximum(sub["anchor_sig_um"], 0.0)) / 6.0,
        # Trajectory geometry & CDAF bracket (16)
        np.clip(span_um / defocus_scale_um, 0.0, 10.0),
        pk_i.astype(np.float32) / float(max(1, t_len - 1)),
        is_brack,
        mono_up,
        mono_dn,
        prom_hi,
        prom_lo,
        cur_drop_hi,
        cur_drop_lo,
        curv_n,
        vtx_n,
        n_rev / float(max(1, t_len - 1)),
        np.clip(last_dp_um / defocus_scale_um, -10.0, 10.0),
        np.clip(lash_unc_um / defocus_scale_um, 0.0, 2.0),
        (nom_opt_um <= 2.0 * half_dof_um).astype(np.float32),
        (nom_opt_um >= stroke_um - 2.0 * half_dof_um).astype(np.float32),
        # Nominal optics, exposure, IMU, ROI, budget (16)
        np.clip(half_dof_um / defocus_scale_um, 0.0, 5.0),
        np.clip(fl_def_um / defocus_scale_um, 0.0, 5.0),
        af_f[:, -1] / 8.0,
        shoot_f / 8.0,
        fl_mm / 50.0,
        ev / 10.0,
        sc_zero[:, -1, 1] / 10.0,
        np.log1p(np.maximum(sc_zero[:, -1, 2], 0.0)) / 12.0,
        np.clip(sc_zero[:, -1, 12], -5.0, 5.0),
        np.clip(sc_zero[:, -1, 13], -5.0, 5.0),
        sc_zero[:, -1, 10] - 0.5,
        sc_zero[:, -1, 11] - 0.5,
        np.log1p(elapsed_ms) / 6.0,
        np.clip(nom_opt_um / defocus_scale_um, -15.0, 15.0),
        np.log1p(np.maximum(focus_diop, 0.0)) / 3.0,
        np.clip(sc_zero[:, -1, 16], 1.0, 8.0) / 8.0,
        # Sub-tile & SNR summary (8)
        np.clip(tq20 / defocus_scale_um, -10.0, 10.0),
        np.clip(tq50 / defocus_scale_um, -10.0, 10.0),
        np.clip(tq80 / defocus_scale_um, -10.0, 10.0),
        np.clip((tq80 - tq20) / defocus_scale_um, 0.0, 10.0),
        sub["fg_bim"].astype(np.float32),
        tconf.mean(axis=1),
        np.clip(np.arcsinh(max_snr_hi) / 5.0, -4.0, 4.0),
        np.clip(np.arcsinh(max_snr_lo) / 5.0, -4.0, 4.0),
    ], axis=1).astype(np.float32)

    feat = np.concatenate([core, ph_feats, cdp["cols"][:, -1, :], cdp["cols"][:, -1, :] - cdp["cols"][:, -2, :]], axis=1)
    feat = np.nan_to_num(feat.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    cond = np.stack([
        ev / 10.0,
        shoot_f / 8.0,
        np.clip(half_dof_um / defocus_scale_um, 0.0, 5.0),
        has_ph,
        is_brack,
        np.clip(np.arcsinh(max_snr) / 5.0, -4.0, 4.0),
    ], axis=1).astype(np.float32)

    anc_mu = np.abs(mu_post).astype(np.float32)
    anc_sig = sig_post.astype(np.float32)
    low_snr = (max_snr < 2.5) & (~ph_strong)

    if raw_gt is not None:
        gt_t = np.asarray(raw_gt["target"], dtype=np.float32)
        y_signed = gt_t[:, 1]
        y_um = np.abs(y_signed).astype(np.float32)
        act = policy_oracle_actions_np(np, y_um, half_dof_um, fl_def_um, low_snr=low_snr)
        is_bim = (gt_t[:, 7] > 0.5).astype(np.uint8) if gt_t.shape[1] > 7 else np.zeros((n,), np.uint8)
    else:
        y_um = np.zeros((n,), dtype=np.float32)
        act = np.zeros((n,), dtype=np.uint8)
        is_bim = np.zeros((n,), dtype=np.uint8)

    ok = np.isfinite(y_um)
    if not np.any(ok):
        return None
    res: dict[str, Any] = {
        "x": feat[ok],
        "y_um": y_um[ok],
        "cmd_um": cmd_um[ok],
        "nom_opt_um": nom_opt_um[ok],
        "anchor_mu_um": anc_mu[ok],
        "anchor_sig_um": anc_sig[ok],
        "cond": cond[ok],
        "ev": ev[ok],
        "valid_mask": vm[ok].copy(),
        "sample_hash": np.asarray(raw_meta["sample_hash"], dtype=np.uint64)[ok].copy(),
        "group_hash": np.asarray(raw_meta["group_hash"], dtype=np.uint64)[ok].copy(),
        "depth_kind": np.asarray(raw_meta["depth_kind"], dtype=np.uint8)[ok].copy(),
        "policy_action": act[ok],
        "policy_half_dof_um": half_dof_um[ok],
        "policy_fl_def_um": fl_def_um[ok],
        "has_phase_obs": (has_ph[ok] > 0.5).astype(np.uint8),
        "is_bimodal": is_bim[ok],
    }
    if include_spatial:
        res["img"] = np.nan_to_num(traj[ok], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)
    return res


# ---------------------------------------------------------------------------
# Source-stratum / log-distance IPW debiasing & scene-grouped bootstrap CIs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DebiasWeightSpec:
    """Frozen train-fit inverse-propensity weighting specification."""

    mode: str
    target_prior: str
    fit_split: str
    bin_edges_m: tuple[float, ...]
    source_mult: dict[int, float]
    bin_mult: tuple[float, ...]
    w_min: float
    w_max: float
    norm_scale: float
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "target_prior": self.target_prior,
            "fit_split": self.fit_split,
            "bin_edges_m": list(self.bin_edges_m),
            "source_mult": {SOURCE_STRATUM_NAMES.get(k, str(k)): v for k, v in sorted(self.source_mult.items())},
            "bin_mult": list(self.bin_mult),
            "w_min": self.w_min,
            "w_max": self.w_max,
            "norm_scale": self.norm_scale,
            **self.summary,
        }


def weighted_median_np(np: Any, values: Any, weights: Any) -> float:
    v = np.asarray(values, dtype=np.float64).ravel()
    w = np.maximum(np.asarray(weights, dtype=np.float64).ravel(), 0.0)
    if v.size == 0:
        return 0.0
    ws = float(np.sum(w))
    if ws <= 0.0:
        return float(np.median(v))
    order = np.argsort(v)
    vs = v[order]
    cdf = np.cumsum(w[order]) / ws
    idx = int(np.searchsorted(cdf, 0.5, side="left"))
    return float(vs[min(idx, vs.size - 1)])


def _optics_logdist_bins(
    profile: Any, *, n_bins: int, target_prior: str,
) -> tuple[list[float], list[float]]:
    fl = float(profile.lens.focal_length_mm)
    mfd_m = max(float(profile.lens.min_focus_distance_mm) / 1000.0, fl / 1000.0 + 0.02)
    h_m = _thin_lens_hyperfocal_m(fl, float(profile.lens.min_f_number), float(profile.sensor.coc_std_um))
    d_hi = max(2.0 * h_m, 12.0, mfd_m * 4.0)
    lo_l, hi_l = math.log(mfd_m), math.log(d_hi)
    edges = [math.exp(lo_l + (hi_l - lo_l) * i / n_bins) for i in range(n_bins + 1)]
    if target_prior == "log_distance":
        q = [1.0 / n_bins] * n_bins
    elif target_prior == "expected_travel":
        # Exact p(z) proportional to z^{-3/2} => integral_{z_b}^{z_a} z^{-3/2} dz = 2*(z_b^{-1/2} - z_a^{-1/2}).
        raw = []
        for i in range(n_bins):
            z_near = max(_thin_lens_extension_um(fl, edges[i]), 1e-3)
            z_far = max(_thin_lens_extension_um(fl, edges[i + 1]), 1e-3)
            raw.append(max(1e-6, (1.0 / math.sqrt(z_far)) - (1.0 / math.sqrt(z_near))))
        s = sum(raw)
        q = [v / s for v in raw]
    else:
        raise ValueError(f"unknown target_prior {target_prior!r}; expected 'expected_travel' or 'log_distance'")
    return edges, q


def _bin_depths_np(np: Any, depth_m: Any, edges: Sequence[float]) -> Any:
    d = np.asarray(depth_m, dtype=np.float64)
    d_safe = np.where(np.isposinf(d), edges[-1], np.where(np.isfinite(d) & (d > 0.0), d, edges[0]))
    inner = np.asarray(edges[1:-1], dtype=np.float64)
    return np.clip(np.searchsorted(inner, d_safe, side="right"), 0, len(edges) - 2).astype(np.int32)


def _clip_mean1_np(np: Any, raw: Any, w_min: float, w_max: float) -> Any:
    """Scale and clip ``raw`` so ``w in [w_min, w_max]`` strictly with ``mean(w) == 1``."""
    r = np.maximum(np.asarray(raw, dtype=np.float64), 0.0)
    if r.size == 0 or not (w_min <= 1.0 <= w_max):
        c = np.clip(r, w_min, w_max)
        return c / max(float(np.mean(c)), 1e-12) if c.size else c
    c = np.clip(r, w_min, w_max)
    m = float(np.mean(c))
    if abs(m - 1.0) <= 1e-12 or float(np.max(r)) <= 0.0:
        return c if float(np.max(r)) > 0.0 else np.ones_like(r)
    pos = r[r > 0.0]
    lo, hi = 0.0, max(1.0, w_max / max(float(np.min(pos)), 1e-12))
    if m < 1.0:
        lo = 1.0
    else:
        hi = 1.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        cm = float(np.mean(np.clip(r * mid, w_min, w_max)))
        if cm < 1.0:
            lo = mid
        else:
            hi = mid
    return np.clip(r * (0.5 * (lo + hi)), w_min, w_max)


def fit_debias_weights(
    np: Any,
    *,
    mode: DebiasMode | str,
    source_stratum: Any | None,
    depth_m: Any | None,
    metric_mask: Any,
    profile: Any,
    target_prior: str = "expected_travel",
    n_bins: int = 8,
    w_min: float = 0.1,
    w_max: float = 6.0,
    smooth: float = 0.01,
    fit_split: str = "corpus_train",
) -> DebiasWeightSpec:
    """Fit bounded, zero-drop IPW weights strictly on training metric samples."""
    _assert_fit_split_allowed(fit_split, allow_val_sel=False)
    dm = DebiasMode(mode)
    if n_bins < 2 or not (0.0 < w_min <= 1.0 <= w_max) or smooth < 0.0:
        raise ValueError(f"invalid IPW params: n_bins={n_bins}, w_min={w_min}, w_max={w_max}, smooth={smooth}")
    mm = np.asarray(metric_mask, dtype=bool).ravel()
    n_met = int(np.sum(mm))
    if n_met == 0:
        raise ValueError("fit_debias_weights requires >= 1 metric sample")
    edges, q_target = _optics_logdist_bins(profile, n_bins=n_bins, target_prior=target_prior)

    src_m = (
        np.zeros((n_met,), dtype=np.int32)
        if source_stratum is None
        else np.asarray(source_stratum, dtype=np.int32).ravel()[mm]
    )
    dep_m = (
        np.full((n_met,), 2.0, dtype=np.float64)
        if depth_m is None
        else np.asarray(depth_m, dtype=np.float64).ravel()[mm]
    )
    if dm in (DebiasMode.SOURCE_IPW, DebiasMode.SOURCE_LOGDIST_IPW) and source_stratum is None:
        raise ValueError(f"debias_mode={dm!s} requires source_stratum array")
    if dm in (DebiasMode.LOGDIST_IPW, DebiasMode.SOURCE_LOGDIST_IPW) and depth_m is None:
        raise ValueError(f"debias_mode={dm!s} requires subj_depth_m array")

    uniq_s, cnt_s = np.unique(src_m, return_counts=True)
    raw_src_share = {SOURCE_STRATUM_NAMES.get(int(s), str(int(s))): float(c) / n_met for s, c in zip(uniq_s, cnt_s)}
    src_mult: dict[int, float] = {int(s): 1.0 for s in uniq_s}
    if dm in (DebiasMode.SOURCE_IPW, DebiasMode.SOURCE_LOGDIST_IPW):
        tgt_s = 1.0 / float(uniq_s.size)
        for s, c in zip(uniq_s, cnt_s):
            ps = float(c) / n_met
            src_mult[int(s)] = tgt_s / (ps + smooth)
    w_src = np.array([src_mult.get(int(s), 1.0) for s in src_m], dtype=np.float64)

    bins_m = _bin_depths_np(np, dep_m, edges)
    raw_bin_cnt = np.bincount(bins_m, minlength=n_bins).astype(np.float64)
    raw_bin_share = (raw_bin_cnt / n_met).tolist()
    bin_mult = [1.0] * n_bins
    if dm in (DebiasMode.LOGDIST_IPW, DebiasMode.SOURCE_LOGDIST_IPW):
        w_bin = np.bincount(bins_m, weights=w_src, minlength=n_bins).astype(np.float64)
        p_bin = w_bin / max(float(np.sum(w_bin)), 1e-12)
        nonempty = raw_bin_cnt > 0
        q_arr = np.asarray(q_target, dtype=np.float64)
        q_sum = float(np.sum(q_arr[nonempty]))
        q_ren = np.where(nonempty, q_arr / max(q_sum, 1e-12), 0.0)
        for b in range(n_bins):
            if nonempty[b]:
                bin_mult[b] = float(q_ren[b]) / (float(p_bin[b]) + smooth)

    if dm == DebiasMode.NONE:
        w_eff = np.ones((n_met,), dtype=np.float64)
        norm_scale = 1.0
    else:
        raw_prod = w_src * np.asarray(bin_mult, dtype=np.float64)[bins_m]
        pre_mean = float(np.mean(raw_prod))
        raw_w = raw_prod / max(pre_mean, 1e-12)
        w_eff = _clip_mean1_np(np, raw_w, w_min, w_max)
        norm_scale = pre_mean

    ws = float(np.sum(w_eff))
    ess = (ws * ws) / max(float(np.sum(w_eff * w_eff)), 1e-12)
    w_src_share = {
        SOURCE_STRATUM_NAMES.get(int(s), str(int(s))): float(np.sum(w_eff[src_m == s])) / ws
        for s in uniq_s
    }
    w_bin_share = (np.bincount(bins_m, weights=w_eff, minlength=n_bins) / ws).tolist()
    pos_d = np.isfinite(dep_m) & (dep_m > 0.0)
    summary = {
        "n_metric": n_met,
        "n_dropped": int(np.sum(w_eff <= 0.0)),
        "ess": ess,
        "ess_frac": ess / n_met,
        "w_min_eff": float(np.min(w_eff)),
        "w_max_eff": float(np.max(w_eff)),
        "raw_source_share": raw_src_share,
        "weighted_source_share": w_src_share,
        "raw_bin_share": raw_bin_share,
        "weighted_bin_share": w_bin_share,
        "target_bin_share": q_target,
        "raw_depth_med_m": float(np.median(dep_m[pos_d])) if np.any(pos_d) else None,
        "weighted_depth_med_m": weighted_median_np(np, dep_m[pos_d], w_eff[pos_d]) if np.any(pos_d) else None,
    }
    return DebiasWeightSpec(
        mode=str(dm),
        target_prior=target_prior,
        fit_split=str(fit_split),
        bin_edges_m=tuple(edges),
        source_mult=src_mult,
        bin_mult=tuple(bin_mult),
        w_min=float(w_min),
        w_max=float(w_max),
        norm_scale=float(norm_scale),
        summary=summary,
    )


def apply_debias_weights(
    np: Any,
    spec: DebiasWeightSpec,
    *,
    source_stratum: Any | None,
    depth_m: Any | None,
    metric_mask: Any | None = None,
    n_rows: int | None = None,
) -> Any:
    """Apply a frozen ``DebiasWeightSpec`` (zero refitting on target split)."""
    if metric_mask is not None:
        mm = np.asarray(metric_mask, dtype=bool).ravel()
        n = int(mm.size)
    elif source_stratum is not None:
        n = int(np.asarray(source_stratum).size)
        mm = np.ones((n,), dtype=bool)
    elif depth_m is not None:
        n = int(np.asarray(depth_m).size)
        mm = np.ones((n,), dtype=bool)
    elif n_rows is not None:
        n = int(n_rows)
        mm = np.ones((n,), dtype=bool)
    else:
        raise ValueError("apply_debias_weights needs metric_mask, source_stratum, depth_m, or n_rows")
    if spec.mode == DebiasMode.NONE.value or n == 0 or not np.any(mm):
        return np.ones((n,), dtype=np.float32)
    out = np.ones((n,), dtype=np.float64)
    if source_stratum is not None:
        src = np.asarray(source_stratum, dtype=np.int32).ravel()[mm]
        ws = np.array([spec.source_mult.get(int(s), 1.0) for s in src], dtype=np.float64)
    else:
        ws = np.ones((int(np.sum(mm)),), dtype=np.float64)
    if depth_m is not None:
        bins = _bin_depths_np(np, np.asarray(depth_m, dtype=np.float64).ravel()[mm], spec.bin_edges_m)
        wb = np.asarray(spec.bin_mult, dtype=np.float64)[bins]
    else:
        wb = np.ones_like(ws)
    raw = (ws * wb) / max(spec.norm_scale, 1e-12)
    out[mm] = _clip_mean1_np(np, raw, spec.w_min, spec.w_max)
    return out.astype(np.float32)


def fit_val_sel_bias_shift(
    np: Any,
    mu_sel_um: Any,
    y_sel_um: Any,
    weights: Any | None = None,
    *,
    mask: Any | None = None,
    max_shift_um: float = 150.0,
    shrink_n: float = 256.0,
    fit_split: str = "val_sel",
) -> float:
    """Shrinkage-regularized weighted median residual shift ``y - mu`` on ``val_sel``."""
    _assert_fit_split_allowed(fit_split, allow_val_sel=True)
    mu = np.asarray(mu_sel_um, dtype=np.float64).ravel()
    y = np.asarray(y_sel_um, dtype=np.float64).ravel()
    w = np.ones_like(mu) if weights is None else np.maximum(np.asarray(weights, dtype=np.float64).ravel(), 0.0)
    if mask is not None:
        m = np.asarray(mask, dtype=bool).ravel()
        mu, y, w = mu[m], y[m], w[m]
    if mu.size < 8:
        return 0.0
    ws = float(np.sum(w))
    if ws <= 0.0:
        return 0.0
    ess = (ws * ws) / max(float(np.sum(w * w)), 1e-12)
    med = weighted_median_np(np, y - mu, w)
    shrunk = med * (ess / (ess + max(0.0, float(shrink_n))))
    return float(min(max(shrunk, -abs(max_shift_um)), abs(max_shift_um)))


def scene_grouped_bootstrap_ci(
    np: Any,
    err_um: Any,
    signed_um: Any,
    group_hash: Any,
    *,
    weights: Any | None = None,
    n_boot: int = 400,
    seed: int = 20261225,
) -> dict[str, Any]:
    """Fast exact cluster-resampled (by ``group_hash``) bootstrap 95% CIs."""
    e = np.asarray(err_um, dtype=np.float64).ravel()
    s = np.asarray(signed_um, dtype=np.float64).ravel()
    g = np.asarray(group_hash).ravel()
    if e.size == 0 or n_boot <= 0:
        return {"n_groups": 0, "n_boot": 0, "mae_ci95": None, "bias_ci95": None}
    _, inv = np.unique(g, return_inverse=True)
    ng = int(inv.max()) + 1
    w = np.ones_like(e) if weights is None else np.maximum(np.asarray(weights, dtype=np.float64).ravel(), 0.0)
    ge = np.bincount(inv, weights=e * w, minlength=ng)
    gs = np.bincount(inv, weights=s * w, minlength=ng)
    gw = np.bincount(inv, weights=w, minlength=ng)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, ng, size=(n_boot, ng))
    dw = np.maximum(gw[draws].sum(axis=1), 1e-12)
    b_mae = ge[draws].sum(axis=1) / dw
    b_bias = gs[draws].sum(axis=1) / dw
    return {
        "n_groups": ng,
        "n_boot": int(n_boot),
        "mae_ci95": [float(np.percentile(b_mae, 2.5)), float(np.percentile(b_mae, 97.5))],
        "bias_ci95": [float(np.percentile(b_bias, 2.5)), float(np.percentile(b_bias, 97.5))],
    }


def compute_scene_debias_diagnostics(
    np: Any,
    mu_um: Any,
    b_cal_um: Any,
    y_um: Any,
    *,
    source_stratum: Any | None,
    depth_m: Any | None,
    weights: Any | None,
    group_hash: Any | None = None,
    n_boot: int = 400,
    seed: int = 20261225,
) -> dict[str, Any]:
    """Unweighted, IPW-weighted, per-source, and per-distance-band H3 diagnostics."""
    import af_common as ac

    mu = np.asarray(mu_um, dtype=np.float64).ravel()
    y = np.asarray(y_um, dtype=np.float64).ravel()
    b = np.maximum(np.asarray(b_cal_um, dtype=np.float64).ravel(), 1e-3)
    signed = mu - y
    err = np.abs(signed)
    w = np.ones_like(err) if weights is None else np.maximum(np.asarray(weights, dtype=np.float64).ravel(), 0.0)
    ws = max(float(np.sum(w)), 1e-12)
    z = err / b
    w_ece = float(sum(
        abs(float(np.sum(w[z <= -math.log(1.0 - q)])) / ws - q) for q in ac.ECE_QUANTILES
    ) / len(ac.ECE_QUANTILES))
    out: dict[str, Any] = {
        "n": int(err.size),
        "signed_bias_um": float(np.mean(signed)) if err.size else 0.0,
        "median_bias_um": float(np.median(signed)) if err.size else 0.0,
        "weighted_mae_um": float(np.sum(w * err) / ws) if err.size else 0.0,
        "weighted_medae_um": weighted_median_np(np, err, w),
        "weighted_bias_um": float(np.sum(w * signed) / ws) if err.size else 0.0,
        "weighted_ece_cal": w_ece,
    }
    if source_stratum is not None:
        src = np.asarray(source_stratum, dtype=np.int32).ravel()
        ps: dict[str, Any] = {}
        for sv in sorted(int(v) for v in np.unique(src)):
            m = src == sv
            if int(np.sum(m)) >= 4:
                ps[SOURCE_STRATUM_NAMES.get(sv, str(sv))] = {
                    "n": int(np.sum(m)),
                    "mae_um": float(np.mean(err[m])),
                    "medae_um": float(np.median(err[m])),
                    "bias_um": float(np.mean(signed[m])),
                }
        out["per_source"] = ps
        out["macro_source_mae_um"] = float(np.mean([v["mae_um"] for v in ps.values()])) if ps else None
        out["macro_source_bias_um"] = float(np.mean([v["bias_um"] for v in ps.values()])) if ps else None
    if depth_m is not None:
        dep = np.asarray(depth_m, dtype=np.float64).ravel()
        pb: dict[str, Any] = {}
        for lbl, lo, hi in DIST_BANDS_M:
            m = np.isfinite(dep) & (dep > lo) & (dep <= hi)
            if int(np.sum(m)) >= 4:
                pb[lbl] = {
                    "n": int(np.sum(m)),
                    "mae_um": float(np.mean(err[m])),
                    "medae_um": float(np.median(err[m])),
                    "bias_um": float(np.mean(signed[m])),
                }
        out["per_dist_band"] = pb
        out["macro_band_mae_um"] = float(np.mean([v["mae_um"] for v in pb.values()])) if pb else None
        out["macro_band_bias_um"] = float(np.mean([v["bias_um"] for v in pb.values()])) if pb else None
    if group_hash is not None and n_boot > 0 and err.size > 0:
        out["weighted_boot"] = scene_grouped_bootstrap_ci(
            np, err, signed, group_hash, weights=w, n_boot=n_boot, seed=seed
        )
    return out


# ---------------------------------------------------------------------------
# H5_policy calibration (temperature + isotonic + group-OOF) & metrics
# ---------------------------------------------------------------------------


def _softmax_np(np: Any, logits: Any, temp: float = 1.0) -> Any:
    z = np.asarray(logits, dtype=np.float64) / max(float(temp), 1e-3)
    z = z - np.max(z, axis=-1, keepdims=True)
    ez = np.exp(np.clip(z, -60.0, 0.0))
    return ez / np.maximum(np.sum(ez, axis=-1, keepdims=True), 1e-12)


def _multiclass_nll_np(np: Any, probs: Any, y: Any) -> float:
    p = np.clip(probs[np.arange(y.size), y], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def _binned_ece_np(np: Any, conf: Any, corr: Any, n_bins: int = 15) -> float:
    c = np.clip(np.asarray(conf, dtype=np.float64).ravel(), 0.0, 1.0)
    r = np.asarray(corr, dtype=np.float64).ravel()
    if c.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    tot = 0.0
    for i in range(n_bins):
        m = (c >= edges[i]) & (c <= edges[i + 1] if i + 1 == n_bins else c < edges[i + 1])
        cnt = int(np.sum(m))
        if cnt > 0:
            tot += (cnt / c.size) * abs(float(np.mean(r[m])) - float(np.mean(c[m])))
    return float(tot)


def fit_logit_temperature(
    np: Any, logits: Any, labels: Any, *, fit_split: str = "val_sel",
) -> float:
    """Fit scalar multiclass softmax temperature ``T in [0.1, 10.0]`` via golden search."""
    _assert_fit_split_allowed(fit_split, allow_val_sel=True)
    lg = np.asarray(logits, dtype=np.float64)
    y = np.clip(np.asarray(labels, dtype=np.int64).ravel(), 0, lg.shape[1] - 1)
    if y.size < 8:
        return 1.0

    def _obj(log_t: float) -> float:
        return _multiclass_nll_np(np, _softmax_np(np, lg, math.exp(log_t)), y)

    a, b = math.log(0.1), math.log(10.0)
    phi = (math.sqrt(5.0) - 1.0) * 0.5
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, fd = _obj(c), _obj(d)
    for _ in range(36):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = _obj(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = _obj(d)
    return float(math.exp(0.5 * (a + b)))


def fit_binary_isotonic(
    np: Any,
    probs: Any,
    labels_bin: Any,
    *,
    max_knots: int = 32,
    fit_split: str = "val_sel",
) -> tuple[list[float], list[float]]:
    """Fit monotone PAVA isotonic map for binary ``commit`` probability."""
    import af_common as ac

    _assert_fit_split_allowed(fit_split, allow_val_sel=True)
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, 1.0)
    y = np.asarray(labels_bin, dtype=np.float64).ravel()
    if p.size < 16:
        return [0.0, 1.0], [0.0, 1.0]
    order = np.argsort(p)
    ps, ys = p[order], y[order]
    nb = min(max_knots, max(2, int(ps.size) // 8))
    chunks = np.array_split(np.arange(ps.size), nb)
    xs = [float(np.mean(ps[ch])) for ch in chunks]
    vs = [float(np.mean(ys[ch])) for ch in chunks]
    ws = [float(ch.size) for ch in chunks]
    iso = [min(max(v, 0.0), 1.0) for v in ac.pava_isotonic(vs, ws)]
    # Collapse duplicate x knots via chunk-size-weighted mean.
    kx: list[float] = []
    ky: list[float] = []
    kw: list[float] = []
    for xv, yv, wv in zip(xs, iso, ws):
        if kx and abs(xv - kx[-1]) <= 1e-12:
            tw = kw[-1] + wv
            ky[-1] = (ky[-1] * kw[-1] + yv * wv) / max(tw, 1e-12)
            kw[-1] = tw
        else:
            kx.append(xv)
            ky.append(yv)
            kw.append(wv)
    return kx, ky


def apply_binary_isotonic(np: Any, probs: Any, knots: tuple[Sequence[float], Sequence[float]]) -> Any:
    kx, ky = knots
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    if len(kx) < 2:
        return np.full_like(p, float(ky[0]) if ky else 0.5)
    return np.clip(np.interp(p, np.asarray(kx, np.float64), np.asarray(ky, np.float64)), 0.0, 1.0)


def _auroc_np(np: Any, scores: Any, labels_bin: Any) -> float | None:
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels_bin, dtype=bool).ravel()
    np_c, nn_c = int(np.sum(y)), int(y.size - np.sum(y))
    if np_c == 0 or nn_c == 0:
        return None
    ss = np.sort(s)
    sp = s[y]
    pos_sum = float(np.sum(0.5 * (np.searchsorted(ss, sp, "left") + np.searchsorted(ss, sp, "right") - 1.0) + 1.0))
    return float((pos_sum - np_c * (np_c + 1) * 0.5) / (np_c * nn_c))


def compute_policy_metrics(
    np: Any,
    *,
    logits_sel: Any,
    actions_sel: Any,
    logits_ev: Any,
    actions_ev: Any,
    y_ev_um: Any,
    fl_def_ev_um: Any,
    groups_sel: Any | None = None,
    has_phase_ev: Any | None = None,
    mu_ev_um: Any | None = None,
    pre_fit_temp: float | None = None,
    pre_fit_iso: tuple[list[float], list[float]] | None = None,
) -> dict[str, Any]:
    """Fit action calibrators strictly on ``val_sel`` (plus 5-fold group-OOF) and score ``val_eval``."""
    ls = np.asarray(logits_sel, dtype=np.float64)
    ys = np.clip(np.asarray(actions_sel, dtype=np.int64).ravel(), 0, POLICY_NUM_ACTIONS - 1)
    le = np.asarray(logits_ev, dtype=np.float64)
    ye = np.clip(np.asarray(actions_ev, dtype=np.int64).ravel(), 0, POLICY_NUM_ACTIONS - 1)
    yr = np.abs(np.asarray(y_ev_um, dtype=np.float64).ravel())
    fl = np.asarray(fl_def_ev_um, dtype=np.float64)

    temp = (
        float(pre_fit_temp)
        if pre_fit_temp is not None
        else fit_logit_temperature(np, ls, ys, fit_split="val_sel")
    )
    ps_t = _softmax_np(np, ls, temp)
    iso = (
        pre_fit_iso
        if pre_fit_iso is not None
        else fit_binary_isotonic(np, ps_t[:, 0], ys == 0, fit_split="val_sel")
    )

    # 5-fold group-disjoint OOF calibration check strictly inside val_sel.
    oof_act_ece: float | None = None
    oof_com_ece: float | None = None
    if pre_fit_temp is None and ys.size >= 40:
        gs = np.arange(ys.size, dtype=np.uint64) if groups_sel is None else np.asarray(groups_sel)
        ug = np.unique(gs)
        if ug.size >= 3:
            nf = min(5, int(ug.size))
            oof_p = np.zeros_like(ps_t)
            oof_ci = np.zeros((ys.size,), dtype=np.float64)
            oof_ok = np.zeros((ys.size,), dtype=bool)
            for fi in range(nf):
                vg = ug[fi::nf]
                vm = np.isin(gs, vg)
                tm = ~vm
                if int(np.sum(tm)) < 8 or not np.any(vm):
                    continue
                tf = fit_logit_temperature(np, ls[tm], ys[tm], fit_split="val_sel_oof")
                pt_tr = _softmax_np(np, ls[tm], tf)
                pt_va = _softmax_np(np, ls[vm], tf)
                isof = fit_binary_isotonic(np, pt_tr[:, 0], ys[tm] == 0, fit_split="val_sel_oof")
                oof_p[vm] = pt_va
                oof_ci[vm] = apply_binary_isotonic(np, pt_va[:, 0], isof)
                oof_ok[vm] = True
            if np.any(oof_ok):
                oof_pred = np.argmax(oof_p[oof_ok], axis=1)
                oof_act_ece = _binned_ece_np(np, np.max(oof_p[oof_ok], axis=1), (oof_pred == ys[oof_ok]).astype(np.float64))
                oof_com_ece = _binned_ece_np(np, oof_ci[oof_ok], (ys[oof_ok] == 0).astype(np.float64))

    pe_raw = _softmax_np(np, le, 1.0)
    pe_t = _softmax_np(np, le, temp)
    pred = np.argmax(pe_t, axis=1)
    is_com = ye == 0
    pc_raw = pe_raw[:, 0]
    pc_t = pe_t[:, 0]
    pc_iso = apply_binary_isotonic(np, pc_t, iso)

    per_f1: dict[str, float] = {}
    counts: dict[str, int] = {}
    pred_counts: dict[str, int] = {}
    present_f1: list[float] = []
    for ci, name in enumerate(POLICY_ACTION_NAMES):
        tp = int(np.sum((ye == ci) & (pred == ci)))
        fp = int(np.sum((ye != ci) & (pred == ci)))
        fn = int(np.sum((ye == ci) & (pred != ci)))
        f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        per_f1[name] = float(f1)
        counts[name] = int(np.sum(ye == ci))
        pred_counts[name] = int(np.sum(pred == ci))
        if counts[name] > 0:
            present_f1.append(f1)

    pred_com = pred == 0
    n_com_pred = int(np.sum(pred_com))
    n_com_true = int(np.sum(is_com))
    fl_com = pred_com & (yr > fl)
    out: dict[str, Any] = {
        "n_eval": int(ye.size),
        "n_sel": int(ys.size),
        "cal_fit_split": "val_sel",
        "logit_temp": temp,
        "commit_iso_knots_x": list(iso[0]),
        "commit_iso_knots_y": list(iso[1]),
        "class_counts": counts,
        "pred_counts": pred_counts,
        "action_acc": float(np.mean(pred == ye)) if ye.size else 0.0,
        "macro_f1": float(np.mean(present_f1)) if present_f1 else 0.0,
        "per_class_f1": per_f1,
        "action_nll_raw": _multiclass_nll_np(np, pe_raw, ye) if ye.size else 0.0,
        "action_nll_temp": _multiclass_nll_np(np, pe_t, ye) if ye.size else 0.0,
        "action_ece_raw": _binned_ece_np(np, np.max(pe_raw, axis=1), (np.argmax(pe_raw, axis=1) == ye).astype(np.float64)),
        "action_ece_temp": _binned_ece_np(np, np.max(pe_t, axis=1), (pred == ye).astype(np.float64)),
        "commit_auroc": _auroc_np(np, pc_t, is_com),
        "commit_brier_raw": float(np.mean((pc_raw - is_com) ** 2)) if ye.size else 0.0,
        "commit_brier_temp": float(np.mean((pc_t - is_com) ** 2)) if ye.size else 0.0,
        "commit_brier_iso": float(np.mean((pc_iso - is_com) ** 2)) if ye.size else 0.0,
        "commit_ece_raw": _binned_ece_np(np, pc_raw, is_com.astype(np.float64)),
        "commit_ece_temp": _binned_ece_np(np, pc_t, is_com.astype(np.float64)),
        "commit_ece_iso": _binned_ece_np(np, pc_iso, is_com.astype(np.float64)),
        "false_commit_rate": float(np.mean(fl_com)) if ye.size else 0.0,
        "false_commit_given_commit": float(np.sum(fl_com) / n_com_pred) if n_com_pred > 0 else 0.0,
        "commit_recall": float(np.sum(pred_com & is_com) / n_com_true) if n_com_true > 0 else None,
        "abstain_rate": float(np.mean(pred == int(PolicyAction.ABSTAIN))) if ye.size else 0.0,
        "oof_val_sel_action_ece_temp": oof_act_ece,
        "oof_val_sel_commit_ece_iso": oof_com_ece,
    }
    if has_phase_ev is not None and mu_ev_um is not None:
        hp = np.asarray(has_phase_ev, dtype=np.uint8).ravel() > 0
        err = np.abs(np.asarray(mu_ev_um, dtype=np.float64).ravel() - yr)
        out["phase_present_frac"] = float(np.mean(hp)) if hp.size else 0.0
        out["mae_with_phase_um"] = float(np.mean(err[hp])) if int(np.sum(hp)) >= 8 else None
        out["mae_no_phase_um"] = float(np.mean(err[~hp])) if int(np.sum(~hp)) >= 8 else None
    return out


# ---------------------------------------------------------------------------
# Causal H1 K<=8 stationary sliding-window dark-stack ring billing
# ---------------------------------------------------------------------------


class H1SlidingRingBiller:
    """Causal stationary ``ZafWave`` dark-stack ring biller (``K <= 8``).

    Flushes retained frames whenever ``cmd_pulse``, ``motor_dir``, or
    ``mode_id`` changes, or when ``gyro_omega_rad_s > pan_thresh_rad_s``.
    """

    def __init__(
        self,
        *,
        k_cap: int,
        mode: H1RingBillingMode | str = H1RingBillingMode.PER_STEP,
        pre_warm_frames: int = 0,
        pan_thresh_rad_s: float = 0.14,
    ) -> None:
        if not (1 <= int(k_cap) <= 8):
            raise ValueError(f"k_cap must be in [1, 8], got {k_cap}")
        self.k_cap = int(k_cap)
        self.mode = H1RingBillingMode(mode)
        self.pan_thresh_rad_s = float(pan_thresh_rad_s)
        self.ring_len = max(0, min(self.k_cap, int(pre_warm_frames)))
        self._key: tuple[int, int, int] | None = None
        self.flushes = 0

    def step(
        self,
        *,
        ev: float,
        cmd_pulse: int,
        motor_dir: int,
        mode_id: int,
        gyro_omega_rad_s: float,
        t_vd_ms: float,
        per_frame_ms: float = 0.0,
        dark_extra_ms_full: float = 0.0,
        dark_extra_frames_full: float | None = None,
        mae_by_k: Mapping[int, float] | None = None,
    ) -> dict[str, Any]:
        key = (int(cmd_pulse), int(motor_dir), int(mode_id))
        flushed = False
        if (self._key is not None and key != self._key) or gyro_omega_rad_s > self.pan_thresh_rad_s:
            self.ring_len = 0
            self.flushes += 1
            flushed = True
        self._key = key
        # Current step already captured 1 fresh exposure at this pose.
        self.ring_len = min(self.k_cap, self.ring_len + 1)
        if ev > 0.0 or self.k_cap == 1:
            return {
                "k_used": 1, "extra_frames": 0.0, "extra_acq_ms": 0.0,
                "flushed": flushed, "eff_mae_um": mae_by_k.get(1) if mae_by_k else None,
            }
        frame_ms = max(float(t_vd_ms), float(per_frame_ms), 0.0)
        if self.mode == H1RingBillingMode.PER_STEP:
            ef = float(self.k_cap - 1 if dark_extra_frames_full is None else dark_extra_frames_full)
            acq = max(float(dark_extra_ms_full), ef * frame_ms, 0.0)
            k_used = self.k_cap
        elif self.mode == H1RingBillingMode.SLIDING_RING:
            need = max(0, self.k_cap - self.ring_len)
            ef = float(need)
            acq = ef * frame_ms
            self.ring_len = self.k_cap
            k_used = self.k_cap
        else:  # SLIDING_RING_ADAPTIVE: zero wait, use only already-retained frames
            ef = 0.0
            acq = 0.0
            k_used = self.ring_len
        eff_mae = None
        if mae_by_k:
            ks = sorted(int(k) for k in mae_by_k)
            if k_used <= ks[0]:
                eff_mae = float(mae_by_k[ks[0]])
            elif k_used >= ks[-1]:
                eff_mae = float(mae_by_k[ks[-1]])
            else:
                for k0, k1 in zip(ks, ks[1:]):
                    if k0 <= k_used <= k1:
                        t = (math.log(k_used) - math.log(k0)) / max(math.log(k1) - math.log(k0), 1e-12)
                        eff_mae = float(mae_by_k[k0]) * (1.0 - t) + float(mae_by_k[k1]) * t
                        break
        return {
            "k_used": k_used, "extra_frames": ef, "extra_acq_ms": acq,
            "flushed": flushed, "eff_mae_um": eff_mae,
        }


def simulate_h1_ring_billing(
    steps: Sequence[Mapping[str, Any]],
    *,
    k_cap: int,
    mode: H1RingBillingMode | str,
    pre_warm_frames: int = 0,
    mae_by_k: Mapping[int, float] | None = None,
    pan_thresh_rad_s: float = 0.14,
) -> dict[str, Any]:
    """Run ``H1SlidingRingBiller`` over a sequence of causal step dicts."""
    biller = H1SlidingRingBiller(
        k_cap=k_cap, mode=mode, pre_warm_frames=pre_warm_frames, pan_thresh_rad_s=pan_thresh_rad_s
    )
    rows = [biller.step(mae_by_k=mae_by_k, **st) for st in steps]
    n = max(1, len(rows))
    return {
        "mode": str(biller.mode),
        "k_cap": biller.k_cap,
        "n_steps": len(rows),
        "flushes": biller.flushes,
        "total_extra_frames": sum(float(r["extra_frames"]) for r in rows),
        "total_extra_acq_ms": sum(float(r["extra_acq_ms"]) for r in rows),
        "mean_extra_acq_ms": sum(float(r["extra_acq_ms"]) for r in rows) / n,
        "mean_k_used": sum(float(r["k_used"]) for r in rows) / n,
        "steps": rows,
    }


# ---------------------------------------------------------------------------
# Sat_Pre vs Sat_Pre2 re-anchoring & side-by-side 6-gate comparison
# ---------------------------------------------------------------------------


def reanchor_coalitions_pre_s1(
    coalitions: Sequence[Mapping[str, Any]],
    baseline_pre_s1: Mapping[str, Any],
    *,
    union_hv_fn: Any = None,
) -> list[dict[str, Any]]:
    """Re-anchor ``*_pre_s1`` coalition empty-set floor to ``baseline_pre_s1`` (``Sat_Pre2``).

    When ``union_hv_fn`` and per-alpha ``points`` are present, also appends a
    ``<suite>_over_sat_pre2`` suite evaluating ``HV(S union Sat_Pre2)`` so
    zero-FLOP ``Sat_Pre2`` credit is never double-counted inside Shapley/LOO.
    """
    out: list[dict[str, Any]] = []
    b_pts = baseline_pre_s1.get("points")
    for c in coalitions:
        row = dict(c)
        suite = str(row.get("suite", ""))
        if suite.endswith("_pre_s1") and int(row.get("mask", -1)) == 0:
            for mk in ("hv50", "hv50_fl5", "hv95"):
                if mk in baseline_pre_s1:
                    row[mk] = max(float(row[mk]), float(baseline_pre_s1[mk]))
        out.append(row)
        if suite.endswith("_pre_s1") and union_hv_fn is not None and b_pts and row.get("points"):
            urow = {k: v for k, v in c.items() if k != "points"}
            urow["suite"] = f"{suite}_over_sat_pre2"
            urow["hv50"] = float(union_hv_fn(b_pts, c["points"], metric="hv50"))
            urow["hv50_fl5"] = float(union_hv_fn(b_pts, c["points"], metric="hv50", fl_cap=5.0))
            urow["hv95"] = float(union_hv_fn(b_pts, c["points"], metric="hv95"))
            out.append(urow)
    return out


def compare_gates_side_by_side(
    gate_sat_pre: Mapping[str, Any],
    gate_sat_pre2: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a side-by-side ``Sat_Pre`` vs ``Sat_Pre2`` 6-gate delta summary."""
    vp = gate_sat_pre.get("verdicts", {})
    v2 = gate_sat_pre2.get("verdicts", {})
    rows: dict[str, Any] = {}
    for hm in dict.fromkeys((*vp.keys(), *v2.keys())):
        a = vp.get(hm, {})
        b = v2.get(hm, {})
        ga = a.get("gates", {})
        gb = b.get("gates", {})
        flipped = [
            gid for gid in dict.fromkeys((*ga.keys(), *gb.keys()))
            if (ga.get(gid) or {}).get("status") != (gb.get(gid) or {}).get("status")
        ]
        rows[hm] = {
            "frontier_partition": b.get("frontier_partition", a.get("frontier_partition")),
            "sat_pre_fit_key": a.get("fit_key"),
            "sat_pre2_fit_key": b.get("fit_key"),
            "sat_pre_verdict": a.get("verdict"),
            "sat_pre2_verdict": b.get("verdict"),
            "sat_pre_disposition": a.get("disposition"),
            "sat_pre2_disposition": b.get("disposition"),
            "sat_pre_passed": a.get("passed_count"),
            "sat_pre2_passed": b.get("passed_count"),
            "flipped_gates": flipped,
        }
    return {
        "sat_pre_n_go": int(gate_sat_pre.get("n_go", 0)),
        "sat_pre2_n_go": int(gate_sat_pre2.get("n_go", 0)),
        "sat_pre_n_measured": sum(1 for v in vp.values() if v.get("disposition") != "UNMEASURED"),
        "sat_pre2_n_measured": sum(1 for v in v2.values() if v.get("disposition") != "UNMEASURED"),
        "sat_pre2_n_unmeasured": sum(1 for v in v2.values() if v.get("disposition") == "UNMEASURED"),
        "n_total": len(rows),
        "heads": rows,
    }


def format_gate_side_by_side_markdown(sbs: Mapping[str, Any]) -> str:
    lines = [
        "",
        "## Side-by-Side: `Sat_Pre` (AF-PARETO-1) vs `Sat_Pre2` (optics `PreS1ParkMode`)",
        "",
        (
            f"- Measured: `{sbs['sat_pre2_n_measured']}/{sbs['n_total']}` "
            f"(`{sbs['sat_pre2_n_unmeasured']}` `UNMEASURED`) · "
            f"GO: `Sat_Pre {sbs['sat_pre_n_go']}/{sbs['n_total']}` vs "
            f"`Sat_Pre2 {sbs['sat_pre2_n_go']}/{sbs['n_total']}`"
        ),
        "",
        "| Head | Part | `Sat_Pre` | `Sat_Pre2` | Flipped gates |",
        "|---|---|---|---|---|",
    ]
    for hm, r in sbs.get("heads", {}).items():
        fl = ", ".join(r["flipped_gates"]) if r["flipped_gates"] else "—"
        lines.append(
            f"| `{hm}` | {r['frontier_partition']} | "
            f"{r['sat_pre_verdict']} ({r['sat_pre_disposition']}, {r['sat_pre_passed']}/6) | "
            f"{r['sat_pre2_verdict']} ({r['sat_pre2_disposition']}, {r['sat_pre2_passed']}/6) | {fl} |"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# AFQW v1 export helper (preserves exact d947453 gr-sim schema for physics H3)
# ---------------------------------------------------------------------------


def export_physics_res_afqw(
    *,
    np: Any,
    profile: Any,
    dims: Mapping[str, Any],
    params_np: Mapping[str, Any],
    feat_mean: Any,
    feat_std: Any,
    calibration: Any,
    defocus_scale_um: float,
    loss_kind: str,
    student_t_df: float,
    moe_init: str,
    unit_gate_top1: bool,
    anchor_mode: str,
    out_dir: Path,
    run_id: str,
    bias_shift_um: float = 0.0,
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Export a ``physics_res`` model as ``AFQW v1`` and verify exact reload SHA/weights."""
    import af_common as ac
    import train as af_train

    ac.assert_not_holdout_path(out_dir)
    kind = str(dims["kind"])
    k_exp = int(dims["num_experts"])
    if k_exp > 1:
        family = ac.ModelFamily.MOE
    elif kind == "split_pupil":
        family = ac.ModelFamily.SPLIT_PUPIL
    elif kind in ("scenenet", "cross_zone_rel", "sem_target_2d"):
        family = ac.ModelFamily.SCENE
    else:
        family = ac.ModelFamily.DEFOCUS

    p_copy = {k: np.array(v, dtype=np.float32, copy=True) for k, v in params_np.items()}
    if bias_shift_um != 0.0:
        # Fold val_sel-calibrated bias shift directly into head_b[0] (zero extra AFQW keys).
        p_copy["head_b"][0] = np.float32(float(p_copy["head_b"][0]) + bias_shift_um / defocus_scale_um)

    arch = ac.ModelArch(
        family=family,
        in_dim=int(dims["in_dim"]),
        hidden_dim=int(dims["hidden"]),
        expert_dim=int(dims["d_ff"]),
        out_dim=int(dims["out_dim"]),
        num_experts=k_exp,
        top_k=int(dims.get("top_k", 1)),
        defocus_scale_um=float(defocus_scale_um),
        arch_kind=ac.ArchKind.PHYSICS_RES,
        afds_kind=kind,
        spatial_shape=tuple(int(v) for v in dims["spatial_shape"]),
        cond_dim=int(dims["cond_dim"]),
        base_c=int(dims["base_c"]),
        loss_kind=str(loss_kind),
        student_t_df=float(student_t_df),
        residual_anchor=True,
        moe_init=str(moe_init) if k_exp > 1 else "cold",
        unit_gate_top1=bool(unit_gate_top1),
        feature_mode=str(dims.get("feature_mode", ac.FeatureMode.PHYSICS.value)),
        anchor_mode=str(anchor_mode),
    )
    fp_layers = af_train.physics_res_params_to_layers(np, arch, p_copy)
    fnorm = {
        "mean": np.asarray(feat_mean, dtype=np.float32).ravel().tolist(),
        "std": np.asarray(feat_std, dtype=np.float32).ravel().tolist(),
    }
    raw_bytes, ql_mem = ac.encode_afqw(
        profile, arch, ac.QuantMode.INT8, fp_layers,
        calibration=calibration, feat_norm=fnorm,
    )
    dst = Path(out_dir) / run_id
    dst.mkdir(parents=True, exist_ok=True)
    w_path = dst / "model.afqw"
    ac.atomic_write_bytes(w_path, raw_bytes)
    sha = hashlib.sha256(raw_bytes).hexdigest()
    reloaded = ac.load_afqw(w_path)
    if reloaded.sha256 != sha:
        raise ac.ContainerError(f"reloaded AFQW SHA-256 mismatch for {w_path}")
    for lname, qm in ql_mem.items():
        qr = reloaded.quant_layers[lname]
        if qm.q != qr.q or qm.bias_q != qr.bias_q or qm.scales != qr.scales:
            raise ac.ContainerError(f"reloaded AFQW tensor mismatch on {lname}")
    info: dict[str, Any] = {
        "run_id": run_id,
        "path": str(w_path),
        "bytes": len(raw_bytes),
        "sha256": sha,
        "reload_tensors_exact": True,
        "bias_shift_um_folded": float(bias_shift_um),
        "arch": arch.to_dict(),
        "calibration": calibration.to_dict() if calibration is not None else None,
        "gr_sim_v1_canonical": (
            kind in ac.AFDS_KINDS
            and arch.feature_mode == ac.FeatureMode.PHYSICS.value
            and arch.anchor_mode == SceneAnchorMode.LEGACY_2M.value
            and arch.out_dim in (2, ac.OUT_DIM)
            and arch.num_experts <= 8
        ),
    }
    if extra_meta:
        info.update(dict(extra_meta))
    ac.atomic_write_json(dst / "export_meta.json", info)
    return info


def aligned_take_jax(jax: Any, jnp: Any, np: Any, src: Any, idx: Any) -> Any:
    """Gather ``src[idx]`` into a 64-byte-aligned buffer and hand to JAX CPU zero-copy.

    Avoids JAX CPU's transient 2x copy inside ``jnp.asarray`` on unaligned
    multi-GiB ``uint8`` spatial caches (preserving exact ``src[idx]`` values).
    """
    arr = np.asarray(src)
    out_shape = (int(idx.shape[0]), *arr.shape[1:])
    nbytes = int(np.prod(out_shape, dtype=np.int64)) * int(arr.dtype.itemsize)
    if nbytes == 0 or jax.default_backend() != "cpu" or not hasattr(jax, "dlpack"):
        return jnp.asarray(arr[idx])
    raw = np.empty(nbytes + 64, dtype=np.uint8)
    off = (-int(raw.__array_interface__["data"][0])) % 64
    dst = raw[off : off + nbytes].view(arr.dtype).reshape(out_shape)
    # Copy in <= 16 MiB row chunks: NumPy's np.take(..., out=dst) materializes a
    # full-size temporary buffer, which would double the transient peak RSS.
    n_out = int(idx.shape[0])
    row_bytes = max(1, nbytes // max(1, n_out))
    chunk = max(1, (16 << 20) // row_bytes)
    for s0 in range(0, n_out, chunk):
        s1 = min(n_out, s0 + chunk)
        dst[s0:s1] = arr[idx[s0:s1]]
    try:
        return jax.dlpack.from_dlpack(dst, copy=False)
    except (TypeError, ValueError, RuntimeError, BufferError):
        return jnp.asarray(dst)
