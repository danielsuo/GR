#!/usr/bin/env python3
"""Camera-agnostic pure-functional JAX AF trainer, QAT & `AFQW` v1 exporter.

JAX is the single canonical training framework for `af/` (only `jax` and
`numpy` are required; see `af/scripts/requirements.txt`). Supports four model
families (`split_pupil`, `defocus`, `scene`, `moe`) across any `CameraProfile`
preset or `.toml` file:

  * Pure-functional `jax.jit` + `jax.value_and_grad` training step with
    explicit deterministic `jax.random.key` PRNG splitting.
  * `jax.custom_vjp` straight-through estimator (STE) QAT for symmetric
    per-channel `int8` (`[-127, 127]`), packed `int4` (`[-7, 7]`), and `mixed`
    (INT8 stem/router/head, INT4 body/experts) quantization.
  * Single-to-multi-device CPU/GPU/TPU data parallelism via `jax.sharding`
    (`Mesh`, `NamedSharding`, `PartitionSpec("data")`) with static padded
    mini-batches and `sample_valid` masking (zero tail-batch recompilation).
  * Pure-JAX AdamW with cosine learning-rate decay and global-norm gradient
    clipping (decoupled weight decay on weights only, never biases).
  * Per-sample `valid_mask`-masked multi-task loss: heteroscedastic Laplace NLL
    for signed defocus, uncertainty-weighted teacher distillation, metric
    inverse depth, foreground occupancy, reliability, and subject box.
  * Active-parameter-matched Sparse-MoE (`--active-params`, `--experts`,
    `--top-k`) via `jax.lax.top_k`, Switch-style load-balancing loss, and a
    `< 10,000` examples-per-expert floor warning.
  * Fail-closed `obs`-vs-`gt` anti-oracle-leakage and holdout-split rejection,
    plus deterministic `AFQW` v1 export with immediate reload parity check.

License: MIT OR Apache-2.0.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import functools
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from af_common import (  # noqa: E402
    AFDS_KINDS,
    AFDS_MODEL_KINDS,
    AFQW_BIAS_SCALE,
    DEFAULT_SEED,
    ECE_QUANTILES,
    I32_MAX_SYM,
    I32_MIN_SYM,
    LOG_SIGMA_MAX,
    LOG_SIGMA_MIN,
    MOE_MIN_EXAMPLES_PER_EXPERT,
    OUT_DIM,
    POLICY_NUM_ACTIONS,
    POLICY_OUT_DIM,
    SUBJECT_OCC_OUT_DIM,
    SUBJECT_OCC_TILES,
    AfSample,
    ArchKind,
    CameraProfile,
    ContainerError,
    DepthKind,
    DepthPolicy,
    FeatureMode,
    LinearLayer,
    LossKind,
    ModelArch,
    ModelFamily,
    MoeInitMode,
    OracleLeakageError,
    PairMode,
    ProfileError,
    QuantMode,
    SigmaCalMode,
    SigmaCalibration,
    ValidMask,
    assert_not_holdout_path,
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
    bits_for_layer,
    default_afds_kind_for_family,
    depth_kind_masks_np,
    encode_afqw,
    fit_sigma_calibration,
    forward_reference,
    has_afds_shards,
    input_shape_descriptor,
    iter_afds_batches,
    layer_names_for,
    load_afqw,
    load_camera_profile,
    load_shards,
    physics_res_dims,
    physics_res_encoder_spec,
    size_model_arch,
    student_t_log_norm,
    student_t_mad_factor,
)

SCHEMA_VERSION = "af-train-report/v1"
MAX_FP32_JSON_PARAMS = 200_000
LAPLACE_EPS = 1e-6
LOSS_WEIGHTS = {
    "defocus": 1.0,
    "teacher": 0.35,
    "depth": 0.30,
    "fg": 0.25,
    "confidence": 0.25,
    "subject_box": 0.20,
}
JAX_INSTALL_HINT = (
    "JAX and NumPy are required for training. Install with: "
    "pip install -r af/scripts/requirements.txt "
    "(or 'pip install jax numpy'; use 'jax[cuda12]' or 'jax[tpu]' for accelerators)."
)


@dataclass(frozen=True)
class JaxRuntime:
    jax: Any
    jnp: Any
    lax: Any
    np: Any
    jax_version: str
    platform: str
    devices: list[Any]


def _import_jax_runtime(device_req: str, num_devices: int) -> JaxRuntime:
    try:
        import jax
        from jax import lax
        import jax.numpy as jnp
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(f"missing training dependency ({exc}). {JAX_INSTALL_HINT}") from exc
    if not hasattr(jax, "__version__") or not hasattr(jax, "jit"):
        raise RuntimeError(
            f"imported 'jax' is not a valid JAX installation (check cwd shadowing). {JAX_INSTALL_HINT}"
        )

    platform_req = "gpu" if device_req == "cuda" else device_req
    try:
        devices = list(jax.devices() if platform_req == "auto" else jax.devices(platform_req))
    except RuntimeError as exc:
        raise RuntimeError(
            f"requested JAX device platform '{device_req}' is unavailable: {exc}"
        ) from exc
    if not devices:
        raise RuntimeError(f"no JAX devices found for platform '{device_req}'")
    if num_devices < 0 or num_devices > len(devices):
        raise ValueError(
            f"--num-devices ({num_devices}) must be 0 (all) or in [1, {len(devices)}]"
        )
    if num_devices > 0:
        devices = devices[:num_devices]
    return JaxRuntime(
        jax=jax,
        jnp=jnp,
        lax=lax,
        np=np,
        jax_version=str(jax.__version__),
        platform=str(devices[0].platform),
        devices=devices,
    )


def make_ste_quantizers(jax: Any, jnp: Any) -> tuple[Any, Any]:
    """Build `jax.custom_vjp` straight-through fake-quantizers for weights and biases."""

    def _quant_w(w: Any, qmax: float) -> Any:
        scale = jnp.maximum(jnp.max(jnp.abs(w), axis=-1, keepdims=True) / qmax, 1e-8).astype(jnp.float32)
        scaled = w / scale
        q = jnp.clip(jnp.sign(scaled) * jnp.floor(jnp.abs(scaled) + 0.5), -qmax, qmax)
        return (q * scale).astype(w.dtype)

    @functools.partial(jax.custom_vjp, nondiff_argnums=(1,))
    def ste_fake_quant_weight(w: Any, qmax: float) -> Any:
        return _quant_w(w, qmax)

    def _fq_w_fwd(w: Any, qmax: float) -> tuple[Any, None]:
        return _quant_w(w, qmax), None

    def _fq_w_bwd(_qmax: float, _res: None, g: Any) -> tuple[Any]:
        return (g,)

    ste_fake_quant_weight.defvjp(_fq_w_fwd, _fq_w_bwd)

    def _quant_b(b: Any) -> Any:
        scaled = b * AFQW_BIAS_SCALE
        bq = jnp.clip(
            jnp.sign(scaled) * jnp.floor(jnp.abs(scaled) + 0.5),
            float(I32_MIN_SYM),
            float(I32_MAX_SYM),
        )
        return (bq / AFQW_BIAS_SCALE).astype(b.dtype)

    @jax.custom_vjp
    def ste_fake_quant_bias(b: Any) -> Any:
        return _quant_b(b)

    def _fq_b_fwd(b: Any) -> tuple[Any, None]:
        return _quant_b(b), None

    def _fq_b_bwd(_res: None, g: Any) -> tuple[Any]:
        return (g,)

    ste_fake_quant_bias.defvjp(_fq_b_fwd, _fq_b_bwd)
    return ste_fake_quant_weight, ste_fake_quant_bias


def heteroscedastic_nll_jax(
    jnp: Any,
    mu: Any,
    ls: Any,
    target: Any,
    *,
    loss_kind: LossKind | str = LossKind.LAPLACE,
    student_t_df: float = 4.0,
) -> Any:
    """Per-sample Laplace or Student-t NLL where ``exp(ls)`` is MAD-equivalent scale ``b``."""
    lk = LossKind(loss_kind)
    diff = mu - target
    if lk == LossKind.LAPLACE:
        r = jnp.sqrt(diff * diff + LAPLACE_EPS)
        return r / jnp.exp(ls) + ls
    df = float(student_t_df)
    mad_f = student_t_mad_factor(df)
    log_c = student_t_log_norm(df)
    s = jnp.exp(ls) / mad_f
    return (
        log_c
        + (ls - math.log(mad_f))
        + 0.5 * (df + 1.0) * jnp.log1p((diff * diff) / (df * s * s + 1e-12))
    )


def scale_shift_aligned_loss_jax(
    jnp: Any,
    pred_ext: Any,
    tgt_ext: Any,
    mask: Any,
    *,
    beta: float = 0.25,
    min_count: float = 4.0,
) -> Any:
    """Positive-scale-and-shift-invariant auxiliary loss for ``dk2 RelativeOnly`` samples.

    Aligns both predicted and target subject extensions (``mu + nom_opt``) over
    the masked subset to zero mean and unit variance, preventing arbitrary
    relative-depth scale/offset from distorting metric regression while still
    penalizing constant collapse and sign inversion.
    """
    m = mask.astype(jnp.float32)
    cnt = jnp.sum(m)
    inv = 1.0 / jnp.maximum(cnt, 1.0)
    pm = jnp.sum(pred_ext * m) * inv
    tm = jnp.sum(tgt_ext * m) * inv
    pc = (pred_ext - pm) * m
    tc = (tgt_ext - tm) * m
    p_var = jnp.sum(pc * pc) * inv
    t_var = jnp.sum(tc * tc) * inv
    p_hat = pc / jnp.sqrt(p_var + 1e-6)
    t_hat = tc / jnp.sqrt(t_var + 1e-6)
    ad = jnp.abs(p_hat - t_hat)
    sl1 = jnp.where(ad < beta, 0.5 * ad * ad / beta, ad - 0.5 * beta)
    active = (cnt >= min_count) & (t_var > 1e-6)
    return jnp.where(active, jnp.sum(sl1 * m) * inv, jnp.float32(0.0))


def moe_anchor_l2_jax(
    jnp: Any,
    e1w: Any,
    e1b: Any,
    e2w: Any,
    e2b: Any,
    anchor: Mapping[str, Any],
    weight: Any,
) -> Any:
    """Mean-over-experts residual L2 penalty anchoring upcycled experts to dense init."""
    k_exp = float(e1w.shape[0])
    sq = (
        jnp.sum((e1w - anchor["e1w"][None, ...]) ** 2)
        + jnp.sum((e1b - anchor["e1b"][None, ...]) ** 2)
        + jnp.sum((e2w - anchor["e2w"][None, ...]) ** 2)
        + jnp.sum((e2b - anchor["e2b"][None, ...]) ** 2)
    )
    return 0.5 * weight * (sq / max(k_exp, 1.0))


def upcycle_dense_to_moe_jax(
    jax: Any,
    jnp: Any,
    e1w: Any,
    e1b: Any,
    e2w: Any,
    e2b: Any,
    *,
    num_experts: int,
    key: Any | None = None,
    noise_std: float = 0.0,
) -> tuple[tuple[Any, Any, Any, Any], dict[str, Any]]:
    """Clone dense expert 0 into all ``K`` experts and return its frozen anchor."""
    anchor = {
        "e1w": jax.lax.stop_gradient(e1w[0]),
        "e1b": jax.lax.stop_gradient(e1b[0]),
        "e2w": jax.lax.stop_gradient(e2w[0]),
        "e2b": jax.lax.stop_gradient(e2b[0]),
    }
    n1w = jnp.broadcast_to(anchor["e1w"][None, ...], (num_experts, *anchor["e1w"].shape)).copy()
    n1b = jnp.broadcast_to(anchor["e1b"][None, ...], (num_experts, *anchor["e1b"].shape)).copy()
    n2w = jnp.broadcast_to(anchor["e2w"][None, ...], (num_experts, *anchor["e2w"].shape)).copy()
    n2b = jnp.broadcast_to(anchor["e2b"][None, ...], (num_experts, *anchor["e2b"].shape)).copy()
    if noise_std > 0.0 and key is not None:
        k1, k2 = jax.random.split(key)
        n1w = n1w + noise_std * jax.random.normal(k1, n1w.shape, dtype=n1w.dtype)
        n2w = n2w + noise_std * jax.random.normal(k2, n2w.shape, dtype=n2w.dtype)
    return (n1w, n1b, n2w, n2b), anchor


def fg_tile_bce_jax(
    jnp: Any,
    logits: Any,
    targets: Any,
    *,
    is_bimodal: Any | None = None,
    valid: Any | None = None,
) -> Any:
    """Numerically stable soft-target BCE over 4x4 FG tile logits (2x bimodal weight)."""
    y = jnp.clip(targets.astype(jnp.float32), 0.0, 1.0)
    bce = jnp.maximum(logits, 0.0) - logits * y + jnp.log1p(jnp.exp(-jnp.abs(logits)))
    per_row = jnp.mean(bce, axis=-1)
    w = jnp.ones_like(per_row) if valid is None else valid.astype(jnp.float32)
    if is_bimodal is not None:
        w = w * (1.0 + is_bimodal.astype(jnp.float32))
    ws = jnp.sum(w)
    return jnp.where(ws > 0.0, jnp.sum(per_row * w) / jnp.maximum(ws, 1.0), jnp.float32(0.0))


def init_physics_res_params_jax(
    jax: Any,
    jnp: Any,
    dims: Mapping[str, Any],
    key: Any,
) -> tuple[dict[str, Any], dict[str, bool]]:
    """Initialize flat ``physics_res`` params with exact zero-residual output head."""
    kind = str(dims["kind"])
    fmode = FeatureMode(str(dims.get("feature_mode", FeatureMode.PHYSICS.value)))
    sp = tuple(int(v) for v in dims["spatial_shape"])
    base_c = int(dims["base_c"])
    cond_dim = int(dims["cond_dim"])
    enc_shapes, enc_out, _, _ = physics_res_encoder_spec(
        kind, sp, base_c, cond_dim, feature_mode=fmode
    )
    trunk_in = int(dims["in_dim"]) + enc_out
    h = int(dims["hidden"])
    d_ff = int(dims["d_ff"])
    k_exp = int(dims["num_experts"])
    out_dim = int(dims["out_dim"])

    def _glorot(k: Any, shape: tuple[int, ...], fo: int, fi: int, scale: float = 1.0) -> Any:
        lim = scale * math.sqrt(6.0 / max(1, fo + fi))
        return jax.random.uniform(k, shape, dtype=jnp.float32, minval=-lim, maxval=lim)

    n_keys = len(enc_shapes) + 5
    keys = iter(jax.random.split(key, n_keys))
    params: dict[str, Any] = {}
    decay: dict[str, bool] = {}
    for name, (rows, cols) in enc_shapes.items():
        kk = next(keys)
        if name.startswith("enc_ln"):
            params[f"{name}_w"] = jnp.ones((rows, cols), dtype=jnp.float32)
            decay[f"{name}_w"] = False
        elif name.startswith("enc_film"):
            params[f"{name}_w"] = jnp.zeros((rows, cols), dtype=jnp.float32)
            decay[f"{name}_w"] = True
        else:
            params[f"{name}_w"] = _glorot(kk, (rows, cols), rows, cols)
            decay[f"{name}_w"] = True
        params[f"{name}_b"] = jnp.zeros((rows,), dtype=jnp.float32)
        decay[f"{name}_b"] = False

    params["stem_w"] = _glorot(next(keys), (h, trunk_in), h, trunk_in)
    params["stem_b"] = jnp.zeros((h,), dtype=jnp.float32)
    decay["stem_w"], decay["stem_b"] = True, False
    k_rtr = next(keys)
    if k_exp > 1:
        params["router_w"] = _glorot(k_rtr, (k_exp, h), k_exp, h, scale=0.25)
        params["router_b"] = jnp.zeros((k_exp,), dtype=jnp.float32)
        decay["router_w"], decay["router_b"] = True, False
    params["e1_w"] = _glorot(next(keys), (k_exp, d_ff, h), d_ff, h)
    params["e1_b"] = jnp.zeros((k_exp, d_ff), dtype=jnp.float32)
    params["e2_w"] = _glorot(next(keys), (k_exp, h, d_ff), h, d_ff)
    params["e2_b"] = jnp.zeros((k_exp, h), dtype=jnp.float32)
    decay["e1_w"], decay["e1_b"] = True, False
    decay["e2_w"], decay["e2_b"] = True, False
    # Exact zero-residual init: at step 0, (mu, log_sigma) == (anchor_mu, anchor_ls).
    params["head_w"] = jnp.zeros((out_dim + 1, h), dtype=jnp.float32)
    params["head_b"] = jnp.zeros((out_dim + 1,), dtype=jnp.float32)
    decay["head_w"], decay["head_b"] = True, False
    return params, decay


def physics_res_params_to_layers(
    np: Any, arch: ModelArch, params: Mapping[str, Any]
) -> dict[str, LinearLayer]:
    """Convert flat ``physics_res`` JAX/NumPy params into ``AFQW v1`` ``LinearLayer``s."""
    enc_shapes, _, _, _ = physics_res_encoder_spec(
        arch.afds_kind, arch.spatial_shape, arch.base_c, arch.cond_dim,
        feature_mode=arch.feature_mode,
    )

    def _lin(w: Any, b: Any) -> LinearLayer:
        return LinearLayer(
            np.asarray(w, dtype=np.float32).tolist(),
            np.asarray(b, dtype=np.float32).tolist(),
        )

    layers: dict[str, LinearLayer] = {}
    for name in enc_shapes:
        layers[name] = _lin(params[f"{name}_w"], params[f"{name}_b"])
    layers["stem"] = _lin(params["stem_w"], params["stem_b"])
    if arch.num_experts > 1:
        layers["router"] = _lin(params["router_w"], params["router_b"])
    e1w, e1b = np.asarray(params["e1_w"], np.float32), np.asarray(params["e1_b"], np.float32)
    e2w, e2b = np.asarray(params["e2_w"], np.float32), np.asarray(params["e2_b"], np.float32)
    for e in range(arch.num_experts):
        layers[f"expert_{e}_fc1"] = LinearLayer(e1w[e].tolist(), e1b[e].tolist())
        layers[f"expert_{e}_fc2"] = LinearLayer(e2w[e].tolist(), e2b[e].tolist())
    layers["head"] = _lin(params["head_w"], params["head_b"])
    return layers


def layers_to_physics_res_params(
    np: Any, arch: ModelArch, layers: Mapping[str, LinearLayer]
) -> dict[str, Any]:
    """Reconstruct flat ``physics_res`` float32 arrays from ``AFQW v1`` ``LinearLayer``s."""
    enc_shapes, _, _, _ = physics_res_encoder_spec(
        arch.afds_kind, arch.spatial_shape, arch.base_c, arch.cond_dim,
        feature_mode=arch.feature_mode,
    )
    params: dict[str, Any] = {}
    for name in enc_shapes:
        params[f"{name}_w"] = np.asarray(layers[name].w, dtype=np.float32)
        params[f"{name}_b"] = np.asarray(layers[name].b, dtype=np.float32)
    params["stem_w"] = np.asarray(layers["stem"].w, dtype=np.float32)
    params["stem_b"] = np.asarray(layers["stem"].b, dtype=np.float32)
    if arch.num_experts > 1:
        params["router_w"] = np.asarray(layers["router"].w, dtype=np.float32)
        params["router_b"] = np.asarray(layers["router"].b, dtype=np.float32)
    params["e1_w"] = np.stack([np.asarray(layers[f"expert_{e}_fc1"].w, np.float32) for e in range(arch.num_experts)])
    params["e1_b"] = np.stack([np.asarray(layers[f"expert_{e}_fc1"].b, np.float32) for e in range(arch.num_experts)])
    params["e2_w"] = np.stack([np.asarray(layers[f"expert_{e}_fc2"].w, np.float32) for e in range(arch.num_experts)])
    params["e2_b"] = np.stack([np.asarray(layers[f"expert_{e}_fc2"].b, np.float32) for e in range(arch.num_experts)])
    params["head_w"] = np.asarray(layers["head"].w, dtype=np.float32)
    params["head_b"] = np.asarray(layers["head"].b, dtype=np.float32)
    return params


def _edge_grad_lap_jax(jnp: Any, z: Any) -> tuple[Any, Any]:
    """Edge-padded ``(g2, lap2)`` over spatial axes (1, 2) of an NHWC tensor."""
    p = jnp.pad(z, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    gx = 0.5 * (p[:, 1:-1, 2:, :] - p[:, 1:-1, :-2, :])
    gy = 0.5 * (p[:, 2:, 1:-1, :] - p[:, :-2, 1:-1, :])
    lap = p[:, :-2, 1:-1, :] + p[:, 2:, 1:-1, :] + p[:, 1:-1, :-2, :] + p[:, 1:-1, 2:, :] - 4.0 * z
    return gx * gx + gy * gy, lap * lap


def forward_physics_res_jax(
    jax: Any,
    jnp: Any,
    lax: Any,
    params: Mapping[str, Any],
    dims: Mapping[str, Any],
    x: Any,
    img: Any,
    cond: Any,
    anchor_mu_norm: Any,
    anchor_ls: Any,
    *,
    use_qat: bool = False,
    quant_mode: QuantMode = QuantMode.INT8,
    fq_w: Any = None,
    fq_b: Any = None,
    moe_aux_weight: Any = 0.02,
    sample_valid: Any = None,
    dense_warmup: bool = False,
    unit_gate_top1: bool = False,
) -> tuple[Any, Any, Any]:
    """Pure-JAX forward pass for ``physics_res`` (returns ``(out, aux_loss, top_i)``).

    ``top_i`` has shape ``[B, top_k]`` (int32) so callers can mask padded tail
    rows exactly. At zero-initialized ``head_w``/``head_b``, ``out[:, 0]`` equals
    ``anchor_mu_norm`` and ``out[:, 1]`` equals clipped ``anchor_ls`` identically.
    """
    kind = str(dims["kind"])
    c0 = int(dims["base_c"])
    chs = (c0, 2 * c0, 2 * c0)
    k_exp = int(dims["num_experts"])
    top_k = int(dims.get("top_k", 1))
    out_dim = int(dims["out_dim"])
    bsz = x.shape[0]
    sv = jnp.ones((bsz,), dtype=jnp.float32) if sample_valid is None else sample_valid.astype(jnp.float32)

    def _wb(name: str, q_name: str | None = None) -> tuple[Any, Any]:
        w, b = params[f"{name}_w"], params[f"{name}_b"]
        if not use_qat:
            return w, b
        qmax = 127.0 if bits_for_layer(q_name or name, quant_mode) == 8 else 7.0
        return fq_w(w, qmax), fq_b(b)

    def _pw(z: Any, w: Any, b: Any) -> Any:
        sh = z.shape
        return (z.reshape(-1, sh[-1]) @ w.T + b).reshape(*sh[:-1], w.shape[0])

    def _dw1d(z: Any, w: Any, b: Any, stride: int) -> Any:
        # Exact SAME-padded depthwise 1D conv via shifted slices (avoids slow
        # grouped-conv lowering on XLA:CPU while matching conv_general_dilated).
        zw = z.shape[1]
        kw_len = w.shape[1]
        ((px0, px1),) = lax.padtype_to_pads((zw,), (kw_len,), (stride,), "SAME")
        zp = jnp.pad(z, ((0, 0), (px0, px1), (0, 0))) if (px0 or px1) else z
        ow = (zw + stride - 1) // stride
        acc = zp[:, 0 : ow * stride : stride, :] * w[:, 0]
        for kx in range(1, kw_len):
            acc = acc + zp[:, kx : kx + ow * stride : stride, :] * w[:, kx]
        return acc + b

    def _dw2d(z: Any, w: Any, b: Any, kh: int, stride: int | tuple[int, int]) -> Any:
        # Exact SAME-padded depthwise 2D conv via shifted slices (matches
        # NHWC/HWIO conv_general_dilated with feature_group_count=ci).
        sy, sx = stride if isinstance(stride, tuple) else (stride, stride)
        zh, zw, ci = z.shape[1], z.shape[2], z.shape[3]
        (py0, py1), (px0, px1) = lax.padtype_to_pads((zh, zw), (kh, kh), (sy, sx), "SAME")
        zp = jnp.pad(z, ((0, 0), (py0, py1), (px0, px1), (0, 0))) if (py0 or py1 or px0 or px1) else z
        oh, ow = (zh + sy - 1) // sy, (zw + sx - 1) // sx
        kw = w.reshape(ci, kh, kh)
        acc = None
        for ky in range(kh):
            for kx in range(kh):
                term = zp[:, ky : ky + oh * sy : sy, kx : kx + ow * sx : sx, :] * kw[:, ky, kx]
                acc = term if acc is None else acc + term
        return acc + b

    fmode = FeatureMode(str(dims.get("feature_mode", FeatureMode.PHYSICS.value)))
    if fmode == FeatureMode.SPATIAL2D:
        if kind == "cross_zone_rel":
            from af_sem1 import forward_cross_zone_encoder_jax as _enc_fn
        elif kind == "sem_target_2d":
            from af_sem1 import forward_sem_target_encoder_jax as _enc_fn
        else:
            from af_gate4 import forward_spatial2d_encoder_jax as _enc_fn
        enc = _enc_fn(
            jax, jnp, lax, img, cond, c0,
            wb_fn=_wb, pw_fn=_pw, dw2d_fn=_dw2d, edge_grad_lap_fn=_edge_grad_lap_jax,
        )
    elif kind == "policy":
        from af_gate4 import forward_policy_encoder_jax
        enc = forward_policy_encoder_jax(jax, jnp, img, cond, c0, _wb)
    elif fmode != FeatureMode.PHYSICS and kind != "scenenet":
        zf = img.astype(jnp.float32)
        hi, wi = zf.shape[1], zf.shape[2]
        yy = jnp.broadcast_to(jnp.linspace(-1.0, 1.0, hi, dtype=jnp.float32)[None, :, None, None], (bsz, hi, wi, 1))
        xx = jnp.broadcast_to(jnp.linspace(-1.0, 1.0, wi, dtype=jnp.float32)[None, None, :, None], (bsz, hi, wi, 1))
        z = jnp.concatenate([zf, xx, yy], axis=-1)
        if kind == "split_pupil":
            strides = ((1, 2), (2, 2), (2, 2))
        elif kind in ("defocus2", "defocus3"):
            strides = ((2, 2), (2, 2), (1, 1))
        else:  # subject_occ
            strides = ((1, 1), (1, 1), (1, 1))
        for i, st in enumerate(strides):
            dw, db = _wb(f"enc_dw{i}")
            pw, pb = _wb(f"enc_pw{i}")
            z = jax.nn.relu(_dw2d(z, dw, db, 3, st))
            z = jax.nn.relu(_pw(z, pw, pb))
        co = z.shape[-1]
        fw_m, fb_m = _wb("enc_film2")
        film = cond @ fw_m.T + fb_m
        z = z * (1.0 + film[:, :co][:, None, None, :]) + film[:, co:][:, None, None, :]
        zm = jnp.mean(z, axis=(1, 2))
        zx = jnp.max(z, axis=(1, 2))
        if kind == "split_pupil":
            # Signed lag-coordinate-weighted pooling preserves exact lag direction/centroid.
            lc = jnp.linspace(-1.0, 1.0, z.shape[2], dtype=jnp.float32)[None, None, :, None]
            zl = jnp.mean(z * lc, axis=(1, 2))
            enc = jnp.concatenate([zm, zx, zl], axis=-1)
        elif kind in ("defocus2", "defocus3"):
            fh, fw = z.shape[1], z.shape[2]
            y0, y1 = fh // 4, max(fh // 4 + 1, fh - fh // 4)
            x0, x1 = fw // 4, max(fw // 4 + 1, fw - fw // 4)
            zc = jnp.mean(z[:, y0:y1, x0:x1, :], axis=(1, 2))
            enc = jnp.concatenate([zm, zx, zc], axis=-1)
        else:
            tw, tb = _wb("enc_tile_pw")
            zt = _pw(z, tw, tb).reshape(bsz, -1)
            enc = jnp.concatenate([zm, zx, zt], axis=-1)
    elif kind == "split_pupil":
        z = img.astype(jnp.float32)
        for i in range(3):
            dw, db = _wb(f"enc_dw{i}")
            pw, pb = _wb(f"enc_pw{i}")
            z = jax.nn.relu(_dw1d(z, dw, db, 2))
            z = jax.nn.relu(_pw(z, pw, pb))
        enc = jnp.concatenate([jnp.mean(z, axis=1), jnp.max(z, axis=1)], axis=-1)
    elif kind in ("defocus2", "defocus3"):
        zf = img.astype(jnp.float32) / 255.0 if img.dtype == jnp.uint8 else img.astype(jnp.float32)
        g2, l2 = _edge_grad_lap_jax(jnp, zf)
        h2, w2, t_len = zf.shape[1] // 2, zf.shape[2] // 2, zf.shape[3]
        zp = zf[:, : 2 * h2, : 2 * w2, :].reshape(bsz, h2, 2, w2, 2, t_len).mean(axis=(2, 4))
        lg = jnp.log(g2[:, : 2 * h2, : 2 * w2, :].reshape(bsz, h2, 2, w2, 2, t_len).mean(axis=(2, 4)) + 1e-6)
        ll = jnp.log(l2[:, : 2 * h2, : 2 * w2, :].reshape(bsz, h2, 2, w2, 2, t_len).mean(axis=(2, 4)) + 1e-6)
        dlg = (lg[..., 1:] - lg[..., :-1]) / 3.0
        dll = (ll[..., 1:] - ll[..., :-1]) / 3.0
        br = (ll[..., -1:] - lg[..., -1:]) / 4.0
        yy = jnp.broadcast_to(jnp.linspace(-1.0, 1.0, h2, dtype=jnp.float32)[None, :, None, None], (bsz, h2, w2, 1))
        xx = jnp.broadcast_to(jnp.linspace(-1.0, 1.0, w2, dtype=jnp.float32)[None, None, :, None], (bsz, h2, w2, 1))
        z = jnp.concatenate([zp[..., -1:] - 0.5, lg / 6.0, dlg, dll, br, xx, yy], axis=-1)
        for i, st in enumerate((2, 2, 1)):
            dw, db = _wb(f"enc_dw{i}")
            pw, pb = _wb(f"enc_pw{i}")
            z = jax.nn.relu(_dw2d(z, dw, db, 3, st))
            z = jax.nn.relu(_pw(z, pw, pb))
        enc = jnp.concatenate([jnp.mean(z, axis=(1, 2)), jnp.max(z, axis=(1, 2))], axis=-1)
    else:  # scenenet: multi-scale 2D DW-sep ConvNeXt-lite + optics FiLM + ROI pool
        zf = img.astype(jnp.float32) / 255.0 if img.dtype == jnp.uint8 else img.astype(jnp.float32)
        hi, wi = zf.shape[1], zf.shape[2]
        g2, l2 = _edge_grad_lap_jax(jnp, zf[..., :1])
        lg = jnp.log(g2 + 1e-6) / 6.0
        ll = jnp.log(l2 + 1e-6) / 6.0
        y01 = (jnp.arange(hi, dtype=jnp.float32) + 0.5) / float(hi)
        x01 = (jnp.arange(wi, dtype=jnp.float32) + 0.5) / float(wi)
        yy = jnp.broadcast_to((2.0 * y01 - 1.0)[None, :, None, None], (bsz, hi, wi, 1))
        xx = jnp.broadcast_to((2.0 * x01 - 1.0)[None, None, :, None], (bsz, hi, wi, 1))
        rx = cond[:, 0][:, None, None, None]
        ry = cond[:, 1][:, None, None, None]
        dx = jnp.broadcast_to(x01[None, None, :, None], (bsz, hi, wi, 1)) - rx
        dy = jnp.broadcast_to(y01[None, :, None, None], (bsz, hi, wi, 1)) - ry
        rg = jnp.exp(-(dx * dx + dy * dy) / (2.0 * 0.12 * 0.12))
        z = jnp.concatenate([zf - 0.5, lg, ll, xx, yy, dx, dy, rg], axis=-1)
        ci = z.shape[-1]
        c1 = chs[0]
        stw, stb = _wb("enc_stem")
        if hi % 4 == 0 and wi % 4 == 0:
            # Exact patchify GEMM (matches 4x4 stride-4 SAME conv without CPU conv overhead).
            ho, wo = hi // 4, wi // 4
            zp = jnp.transpose(z.reshape(bsz, ho, 4, wo, 4, ci), (0, 1, 3, 2, 4, 5)).reshape(bsz * ho * wo, 16 * ci)
            z = (zp @ stw.T + stb).reshape(bsz, ho, wo, c1)
        else:
            st_ker = jnp.transpose(stw.reshape(c1, 4, 4, ci), (1, 2, 3, 0))
            z = lax.conv_general_dilated(
                z, st_ker, window_strides=(4, 4), padding="SAME",
                dimension_numbers=("NHWC", "HWIO", "NHWC"),
            ) + stb

        def _roi_pool(fm: Any) -> Any:
            fh, fw = fm.shape[1], fm.shape[2]
            fy = (jnp.arange(fh, dtype=jnp.float32) + 0.5) / float(fh)
            fx = (jnp.arange(fw, dtype=jnp.float32) + 0.5) / float(fw)
            d2 = (fx[None, None, :, None] - rx) ** 2 + (fy[None, :, None, None] - ry) ** 2
            wt = jnp.exp(-d2 / (2.0 * 0.18 * 0.18))
            wt = wt / jnp.maximum(jnp.sum(wt, axis=(1, 2), keepdims=True), 1e-8)
            return jnp.sum(fm * wt, axis=(1, 2))

        pooled: list[Any] = []
        for si, co in enumerate(chs):
            if si > 0:
                ddw, ddb = _wb(f"enc_ds_dw{si}")
                dpw, dpb = _wb(f"enc_ds_pw{si}")
                z = _pw(_dw2d(z, ddw, ddb, 2, 2), dpw, dpb)
            dw, db = _wb(f"enc_dw{si}")
            lnw, lnb = _wb(f"enc_ln{si}")
            p1w, p1b = _wb(f"enc_pw1_{si}")
            p2w, p2b = _wb(f"enc_pw2_{si}")
            fw_m, fb_m = _wb(f"enc_film{si}")
            u = _dw2d(z, dw, db, 5, 1)
            um = jnp.mean(u, axis=-1, keepdims=True)
            uv = jnp.mean((u - um) ** 2, axis=-1, keepdims=True)
            u = (u - um) * lax.rsqrt(uv + 1e-5) * lnw[:, 0] + lnb
            ush = u.shape
            uf = jax.nn.gelu(u.reshape(-1, co) @ p1w.T + p1b)
            u = (uf @ p2w.T + p2b).reshape(ush)
            film = cond @ fw_m.T + fb_m
            gam = film[:, :co][:, None, None, :]
            bet = film[:, co:][:, None, None, :]
            z = z + u * (1.0 + gam) + bet
            if si >= 1:
                pooled.append(jnp.mean(z, axis=(1, 2)))
                pooled.append(_roi_pool(z))
        enc = jnp.concatenate(pooled, axis=-1)

    sw, sb = _wb("stem")
    h1 = jax.nn.relu(jnp.concatenate([x, enc], axis=-1) @ sw.T + sb)
    e1w, e1b = _wb("e1", "expert_0_fc1")
    e2w, e2b = _wb("e2", "expert_0_fc2")
    if k_exp == 1 or dense_warmup:
        mid = jax.nn.relu(h1 @ e1w[0].T + e1b[0])
        h2 = h1 + (mid @ e2w[0].T + e2b[0])
        aux = jnp.float32(0.0)
        top_i = jnp.zeros((bsz, top_k), dtype=jnp.int32)
    else:
        rw, rb = _wb("router")
        probs = jax.nn.softmax(h1 @ rw.T + rb, axis=-1)
        top_v, top_i = lax.top_k(probs, top_k)
        if top_k == 1:
            gates = (1.0 + (top_v - lax.stop_gradient(top_v))) if unit_gate_top1 else top_v
        else:
            gates = top_v / jnp.maximum(jnp.sum(top_v, axis=-1, keepdims=True), 1e-12)
        oh = jax.nn.one_hot(top_i, k_exp, dtype=jnp.float32)
        if k_exp <= 16:
            # Exact top-k sparse output & zero gradient to unselected experts,
            # avoiding B x H x H gather/scatter copies on CPU BLAS.
            eh = jax.nn.relu(jnp.einsum("bh,kdh->bkd", h1, e1w) + e1b[None, :, :])
            eo = jnp.einsum("bkd,khd->bkh", eh, e2w) + e2b[None, :, :]
            w_mat = jnp.sum(oh * gates[:, :, None], axis=1)
            h2 = h1 + jnp.einsum("bkh,bk->bh", eo, w_mat)
        else:
            mid = jax.nn.relu(jnp.einsum("bh,bkeh->bke", h1, e1w[top_i]) + e1b[top_i])
            eo = jnp.einsum("bke,bkhe->bkh", mid, e2w[top_i]) + e2b[top_i]
            h2 = h1 + jnp.einsum("bk,bkh->bh", gates, eo)
        slot_counts = jnp.sum(oh * sv[:, None, None], axis=(0, 1))
        valid_n = jnp.maximum(jnp.sum(sv), 1.0)
        f_frac = lax.stop_gradient(slot_counts / (valid_n * float(top_k)))
        p_mean = jnp.sum(probs * sv[:, None], axis=0) / valid_n
        aux = moe_aux_weight * float(k_exp) * jnp.sum(f_frac * p_mean)

    hw, hb = _wb("head")
    raw = h2 @ hw.T + hb
    d_mu = raw[:, 0]
    d_ls = raw[:, 1]
    g_raw = raw[:, out_dim]
    mu_norm = anchor_mu_norm * (1.0 - jnp.tanh(g_raw)) + d_mu
    ls = jnp.clip(anchor_ls + d_ls, LOG_SIGMA_MIN, LOG_SIGMA_MAX)
    if out_dim == 2:
        out = jnp.stack([mu_norm, ls], axis=-1)
    else:
        out = jnp.concatenate([mu_norm[:, None], ls[:, None], raw[:, 2:out_dim]], axis=-1)
    return out, aux, top_i


def _init_params_jax(rt: JaxRuntime, arch: ModelArch, key: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Initialize pure-JAX parameter pytree and matching weight-decay mask."""
    jax, jnp = rt.jax, rt.jnp

    def glorot(k: Any, shape: tuple[int, ...], fan_out: int, fan_in: int, scale: float = 1.0) -> Any:
        lim = scale * math.sqrt(6.0 / (fan_out + fan_in))
        return jax.random.uniform(k, shape, dtype=jnp.float32, minval=-lim, maxval=lim)

    if not arch.is_moe:
        k_stem, k_body, k_head = jax.random.split(key, 3)
        head_b = jnp.zeros((arch.out_dim,), dtype=jnp.float32).at[1].set(-0.5)
        params = {
            "stem": {"w": glorot(k_stem, (arch.hidden_dim, arch.in_dim), arch.hidden_dim, arch.in_dim), "b": jnp.zeros((arch.hidden_dim,), jnp.float32)},
            "body": {"w": glorot(k_body, (arch.hidden_dim, arch.hidden_dim), arch.hidden_dim, arch.hidden_dim), "b": jnp.zeros((arch.hidden_dim,), jnp.float32)},
            "head": {"w": glorot(k_head, (arch.out_dim, arch.hidden_dim), arch.out_dim, arch.hidden_dim), "b": head_b},
        }
    else:
        k_stem, k_rtr, k_e1, k_e2, k_head = jax.random.split(key, 5)
        e, h, he = arch.num_experts, arch.hidden_dim, arch.expert_dim
        head_b = jnp.zeros((arch.out_dim,), dtype=jnp.float32).at[1].set(-0.5)
        params = {
            "stem": {"w": glorot(k_stem, (h, arch.in_dim), h, arch.in_dim), "b": jnp.zeros((h,), jnp.float32)},
            "router": {"w": glorot(k_rtr, (e, h), e, h, scale=0.25), "b": jnp.zeros((e,), jnp.float32)},
            "experts_fc1": {"w": glorot(k_e1, (e, he, h), he, h), "b": jnp.zeros((e, he), jnp.float32)},
            "experts_fc2": {"w": glorot(k_e2, (e, h, he), h, he), "b": jnp.zeros((e, h), jnp.float32)},
            "head": {"w": glorot(k_head, (arch.out_dim, h), arch.out_dim, h), "b": head_b},
        }
    decay_mask = {k: {"w": True, "b": False} for k in params}
    return params, decay_mask


def _pack_dataset_np(
    np: Any,
    samples: Sequence[AfSample],
    in_dim: int,
    *,
    depth_policy: DepthPolicy | str = DepthPolicy.METRIC_ONLY,
) -> dict[str, Any]:
    n = len(samples)
    masks = np.array([int(s.valid_mask) for s in samples], dtype=np.int32)
    dks = np.array([int(s.depth_kind) for s in samples], dtype=np.int32)
    dk_met, dk_rel = depth_kind_masks_np(np, dks, depth_policy)
    has_def = (masks & int(ValidMask.DEFOCUS)) != 0
    return {
        "x": np.array([s.features for s in samples], dtype=np.float32).reshape(n, in_dim),
        "sample_valid": np.ones((n,), dtype=np.float32),
        "m_def": (has_def & dk_met).astype(np.float32),
        "m_rel": (has_def & dk_rel).astype(np.float32),
        "m_tch": (((masks & int(ValidMask.TEACHER_PRIOR)) != 0) & dk_met).astype(np.float32),
        "m_dep": (((masks & int(ValidMask.DEPTH_METRIC)) != 0) & dk_met).astype(np.float32),
        "m_fg": ((masks & int(ValidMask.FG_MASK)) != 0).astype(np.float32),
        "m_cnf": ((masks & int(ValidMask.CONFIDENCE)) != 0).astype(np.float32),
        "m_box": ((masks & int(ValidMask.SUBJECT_BOX)) != 0).astype(np.float32),
        "t_def": np.array([s.defocus_norm for s in samples], dtype=np.float32),
        "nom_opt": np.array([s.nom_opt_norm for s in samples], dtype=np.float32),
        "t_tch_mu": np.array([s.teacher_defocus_norm for s in samples], dtype=np.float32),
        "t_tch_sig": np.array([s.teacher_sigma_norm for s in samples], dtype=np.float32),
        "t_dep": np.array([s.inv_depth_m for s in samples], dtype=np.float32),
        "t_fg": np.array([s.fg_prob for s in samples], dtype=np.float32),
        "t_cnf": np.array([s.reliable for s in samples], dtype=np.float32),
        "t_box": np.array([s.subj_box for s in samples], dtype=np.float32).reshape(n, 4),
    }


def _slice_padded_batch(np: Any, packed: Mapping[str, Any], idx: Any, padded_bs: int) -> dict[str, Any]:
    pad = padded_bs - len(idx)
    out: dict[str, Any] = {}
    for k, arr in packed.items():
        sl = arr[idx]
        if pad > 0:
            fill = 1.0 if k == "t_tch_sig" else 0.0
            tail = np.full((pad, *sl.shape[1:]), fill, dtype=sl.dtype)
            sl = np.concatenate([sl, tail], axis=0)
        out[k] = sl
    return out


def _params_to_layers(np: Any, arch: ModelArch, params: Mapping[str, Any]) -> dict[str, LinearLayer]:
    def to_lin(w: Any, b: Any) -> LinearLayer:
        return LinearLayer(np.asarray(w, dtype=np.float32).tolist(), np.asarray(b, dtype=np.float32).tolist())

    if not arch.is_moe:
        return {n: to_lin(params[n]["w"], params[n]["b"]) for n in ("stem", "body", "head")}
    layers: dict[str, LinearLayer] = {
        "stem": to_lin(params["stem"]["w"], params["stem"]["b"]),
        "router": to_lin(params["router"]["w"], params["router"]["b"]),
    }
    e1w, e1b = np.asarray(params["experts_fc1"]["w"], np.float32), np.asarray(params["experts_fc1"]["b"], np.float32)
    e2w, e2b = np.asarray(params["experts_fc2"]["w"], np.float32), np.asarray(params["experts_fc2"]["b"], np.float32)
    for e in range(arch.num_experts):
        layers[f"expert_{e}_fc1"] = LinearLayer(e1w[e].tolist(), e1b[e].tolist())
        layers[f"expert_{e}_fc2"] = LinearLayer(e2w[e].tolist(), e2b[e].tolist())
    layers["head"] = to_lin(params["head"]["w"], params["head"]["b"])
    return layers


_TRAIN_STEP_CACHE: dict[tuple[Any, ...], Any] = {}


def _get_train_step(
    rt: JaxRuntime,
    *,
    is_moe: bool,
    num_experts: int,
    top_k: int,
    quant_mode: QuantMode,
    decay_mask: Mapping[str, Any],
    replicated: Any,
    loss_kind: LossKind = LossKind.LAPLACE,
    student_t_df: float = 4.0,
    unit_gate_top1: bool = False,
) -> Any:
    """Return a cached `jax.jit` training step for a given topology, quant mode, and device set."""
    cache_key = (
        is_moe, num_experts, top_k, quant_mode, str(loss_kind),
        float(student_t_df), bool(unit_gate_top1), tuple(rt.devices),
    )
    cached = _TRAIN_STEP_CACHE.get(cache_key)
    if cached is not None:
        return cached

    jax, jnp, lax = rt.jax, rt.jnp, rt.lax
    fq_w, fq_b = make_ste_quantizers(jax, jnp)

    def qmax_for(layer_name: str) -> float:
        return 127.0 if bits_for_layer(layer_name, quant_mode) == 8 else 7.0

    def maybe_fq(layer: Mapping[str, Any], name: str, use_qat: bool) -> tuple[Any, Any]:
        w, b = layer["w"], layer["b"]
        if not use_qat:
            return w, b
        return fq_w(w, qmax_for(name)), fq_b(b)

    def smooth_l1(diff: Any, beta: float) -> Any:
        ad = jnp.abs(diff)
        return jnp.where(ad < beta, 0.5 * diff * diff / beta, ad - 0.5 * beta)

    def bce_with_logits(logit: Any, target: Any) -> Any:
        return jax.nn.softplus(logit) - logit * target

    def masked_mean(vals: Any, mask: Any) -> Any:
        cnt = jnp.sum(mask)
        return jnp.where(cnt > 0.0, jnp.sum(vals * mask) / jnp.maximum(cnt, 1.0), 0.0)

    def forward_and_loss(
        p: Mapping[str, Any],
        batch: Mapping[str, Any],
        anchor: Mapping[str, Any],
        moe_aux_w: Any,
        rel_aux_w: Any,
        anchor_l2_w: Any,
        use_qat: bool,
        dense_warmup: bool,
    ) -> tuple[Any, Any]:
        sw, sb = maybe_fq(p["stem"], "stem", use_qat)
        h1 = jax.nn.relu(batch["x"] @ sw.T + sb)
        sv = batch["sample_valid"]
        if not is_moe:
            bw, bb = maybe_fq(p["body"], "body", use_qat)
            h2 = jax.nn.relu(h1 @ bw.T + bb)
            aux = jnp.array(0.0, dtype=jnp.float32)
            slot_counts = jnp.array([jnp.sum(sv)], dtype=jnp.float32)
        elif dense_warmup:
            e1w, e1b = maybe_fq(p["experts_fc1"], "expert_0_fc1", use_qat)
            e2w, e2b = maybe_fq(p["experts_fc2"], "expert_0_fc2", use_qat)
            mid = jax.nn.relu(h1 @ e1w[0].T + e1b[0])
            h2 = h1 + (mid @ e2w[0].T + e2b[0])
            aux = jnp.array(0.0, dtype=jnp.float32)
            slot_counts = jnp.zeros((num_experts,), dtype=jnp.float32).at[0].set(jnp.sum(sv))
        else:
            rw, rb = maybe_fq(p["router"], "router", use_qat)
            probs = jax.nn.softmax(h1 @ rw.T + rb, axis=-1)
            top_v, top_i = lax.top_k(probs, top_k)
            # Keep top_k=1 router differentiable (unit-preserving STE for warm-upcycled MoE).
            if top_k == 1:
                gates = (1.0 + (top_v - lax.stop_gradient(top_v))) if unit_gate_top1 else top_v
            else:
                gates = top_v / jnp.maximum(jnp.sum(top_v, axis=-1, keepdims=True), 1e-12)
            e1w, e1b = maybe_fq(p["experts_fc1"], "expert_0_fc1", use_qat)
            e2w, e2b = maybe_fq(p["experts_fc2"], "expert_0_fc2", use_qat)
            # Sparse dispatch: execute only the selected top-k experts per sample.
            mid = jax.nn.relu(jnp.einsum("bh,bkeh->bke", h1, e1w[top_i]) + e1b[top_i])
            eo = jnp.einsum("bke,bkhe->bkh", mid, e2w[top_i]) + e2b[top_i]
            h2 = h1 + jnp.einsum("bk,bkh->bh", gates, eo)
            one_hot = jax.nn.one_hot(top_i, num_experts, dtype=jnp.float32)
            slot_counts = jnp.sum(one_hot * sv[:, None, None], axis=(0, 1))
            valid_n = jnp.maximum(jnp.sum(sv), 1.0)
            f_frac = lax.stop_gradient(slot_counts / (valid_n * float(top_k)))
            p_mean = jnp.sum(probs * sv[:, None], axis=0) / valid_n
            aux = moe_aux_w * float(num_experts) * jnp.sum(f_frac * p_mean)
            aux = aux + moe_anchor_l2_jax(
                jnp,
                p["experts_fc1"]["w"], p["experts_fc1"]["b"],
                p["experts_fc2"]["w"], p["experts_fc2"]["b"],
                anchor, anchor_l2_w,
            )

        hw, hb = maybe_fq(p["head"], "head", use_qat)
        y = h2 @ hw.T + hb
        ls = jnp.clip(y[:, 1], LOG_SIGMA_MIN, LOG_SIGMA_MAX)

        nll_def = heteroscedastic_nll_jax(
            jnp, y[:, 0], ls, batch["t_def"],
            loss_kind=loss_kind, student_t_df=student_t_df,
        )
        l_def = masked_mean(nll_def, batch["m_def"])
        l_rel = rel_aux_w * scale_shift_aligned_loss_jax(
            jnp, y[:, 0] + batch["nom_opt"], batch["t_def"] + batch["nom_opt"], batch["m_rel"],
        )

        t_sig = jnp.maximum(batch["t_tch_sig"], 0.05)
        t_ls = jnp.clip(jnp.log(t_sig), LOG_SIGMA_MIN, LOG_SIGMA_MAX)
        r_tch = jnp.sqrt((y[:, 0] - batch["t_tch_mu"]) ** 2 + LAPLACE_EPS)
        l_tch = masked_mean(r_tch / t_sig + 0.25 * (ls - t_ls) ** 2, batch["m_tch"])

        l_dep = masked_mean(smooth_l1(y[:, 2] - batch["t_dep"], 0.25), batch["m_dep"])
        l_fg = masked_mean(bce_with_logits(y[:, 3], batch["t_fg"]), batch["m_fg"])
        l_cnf = masked_mean(bce_with_logits(y[:, 4], batch["t_cnf"]), batch["m_cnf"])
        l_box = masked_mean(jnp.mean(smooth_l1(y[:, 5:OUT_DIM] - batch["t_box"], 0.1), axis=-1), batch["m_box"])

        loss = (
            LOSS_WEIGHTS["defocus"] * l_def
            + l_rel
            + LOSS_WEIGHTS["teacher"] * l_tch
            + LOSS_WEIGHTS["depth"] * l_dep
            + LOSS_WEIGHTS["fg"] * l_fg
            + LOSS_WEIGHTS["confidence"] * l_cnf
            + LOSS_WEIGHTS["subject_box"] * l_box
            + aux
        )
        return loss, slot_counts

    def adamw_step(
        p: Any, grads: Any, state: tuple[Any, Any, Any], hparams: tuple[Any, ...]
    ) -> tuple[Any, tuple[Any, Any, Any]]:
        lr_max, lr_min, wd_val, g_clip, _aux_w, step_denom, _rel_w, _anc_w = hparams
        step, m, v = state
        b1, b2, eps = 0.9, 0.999, 1e-8
        sq_norm = sum(jnp.sum(g * g) for g in jax.tree.leaves(grads))
        clip = jnp.minimum(1.0, g_clip / jnp.sqrt(sq_norm + 1e-12))
        grads = jax.tree.map(lambda g: g * clip, grads)
        t = step + 1
        tf = t.astype(jnp.float32)
        prog = jnp.clip(step.astype(jnp.float32) / step_denom, 0.0, 1.0)
        lr_t = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + jnp.cos(math.pi * prog))
        m_new = jax.tree.map(lambda mi, gi: b1 * mi + (1.0 - b1) * gi, m, grads)
        v_new = jax.tree.map(lambda vi, gi: b2 * vi + (1.0 - b2) * (gi * gi), v, grads)
        bc1, bc2 = 1.0 - b1 ** tf, 1.0 - b2 ** tf
        p_new = jax.tree.map(
            lambda pi, mi, vi, wd: pi - lr_t * (
                (mi / bc1) / (jnp.sqrt(vi / bc2) + eps) + (wd_val * pi if wd else 0.0)
            ),
            p, m_new, v_new, decay_mask,
        )
        return p_new, (t, m_new, v_new)

    @functools.partial(jax.jit, static_argnames=("use_qat", "dense_warmup"), out_shardings=replicated)
    def train_step(
        p: Any,
        state: Any,
        batch: Any,
        anchor: Any,
        hparams: tuple[Any, ...],
        use_qat: bool,
        dense_warmup: bool,
    ) -> tuple[Any, Any, Any, Any]:
        (loss, counts), grads = jax.value_and_grad(forward_and_loss, has_aux=True)(
            p, batch, anchor, hparams[4], hparams[6], hparams[7], use_qat, dense_warmup
        )
        p_new, state_new = adamw_step(p, grads, state, hparams)
        return p_new, state_new, loss, counts

    _TRAIN_STEP_CACHE[cache_key] = train_step
    return train_step


def train_jax(
    rt: JaxRuntime,
    arch: ModelArch,
    train_data: Sequence[AfSample],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    min_lr_ratio: float,
    weight_decay: float,
    grad_clip: float,
    qat_start_epoch: int,
    quant_mode: QuantMode,
    moe_aux_weight: float,
    seed: int,
    depth_policy: DepthPolicy | str = DepthPolicy.METRIC_ONLY,
    rel_aux_weight: float = 0.25,
    loss_kind: LossKind | str = LossKind.LAPLACE,
    student_t_df: float = 4.0,
    moe_init: MoeInitMode | str = MoeInitMode.COLD,
    moe_warmup_frac: float = 0.5,
    moe_anchor_l2: float = 1e-2,
) -> tuple[dict[str, LinearLayer], list[float], list[int], int]:
    """Run deterministic `jax.jit` + `jax.sharding` data-parallel QAT training."""
    jax, jnp, np = rt.jax, rt.jnp, rt.np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    lk = LossKind(loss_kind)
    mi = MoeInitMode(moe_init)
    use_warm = arch.is_moe and arch.num_experts > 1 and mi == MoeInitMode.WARM_RESIDUAL
    n_dev = len(rt.devices)
    mesh = Mesh(np.asarray(rt.devices), axis_names=("data",))
    replicated = NamedSharding(mesh, P())
    data_sharding = NamedSharding(mesh, P("data"))
    padded_bs = ((batch_size + n_dev - 1) // n_dev) * n_dev
    steps_per_epoch = (len(train_data) + padded_bs - 1) // padded_bs
    total_steps = max(1, epochs * steps_per_epoch)
    min_lr = lr * min_lr_ratio
    warmup_epochs = (
        max(1, min(epochs - 1, int(round(epochs * moe_warmup_frac))))
        if (use_warm and epochs >= 2 and moe_warmup_frac > 0.0)
        else 0
    )

    root_key = jax.random.key(seed)
    init_key, shuffle_key = jax.random.split(root_key)
    params, decay_mask = _init_params_jax(rt, arch, init_key)
    if arch.is_moe:
        anchor: dict[str, Any] = {
            "e1w": jnp.zeros_like(params["experts_fc1"]["w"][0]),
            "e1b": jnp.zeros_like(params["experts_fc1"]["b"][0]),
            "e2w": jnp.zeros_like(params["experts_fc2"]["w"][0]),
            "e2b": jnp.zeros_like(params["experts_fc2"]["b"][0]),
        }
    else:
        anchor = {}
    opt_state = (
        jnp.array(0, dtype=jnp.int32),
        jax.tree.map(jnp.zeros_like, params),
        jax.tree.map(jnp.zeros_like, params),
    )
    params = jax.device_put(params, replicated)
    anchor = jax.device_put(anchor, replicated)
    opt_state = jax.device_put(opt_state, replicated)
    eff_anc_l2 = float(moe_anchor_l2) if use_warm else 0.0
    hparams = jax.device_put(
        tuple(
            np.float32(v)
            for v in (
                lr, min_lr, weight_decay, grad_clip, moe_aux_weight,
                float(max(total_steps - 1, 1)), rel_aux_weight, eff_anc_l2,
            )
        ),
        replicated,
    )
    train_step = _get_train_step(
        rt,
        is_moe=arch.is_moe,
        num_experts=arch.num_experts,
        top_k=arch.top_k,
        quant_mode=quant_mode,
        decay_mask=decay_mask,
        replicated=replicated,
        loss_kind=lk,
        student_t_df=student_t_df,
        unit_gate_top1=arch.unit_gate_top1,
    )

    packed = _pack_dataset_np(np, train_data, arch.in_dim, depth_policy=depth_policy)
    history: list[float] = []
    expert_counts = [0] * arch.num_experts
    upcycled = False

    for ep in range(epochs):
        dense_warmup = use_warm and ep < warmup_epochs
        if use_warm and not dense_warmup and not upcycled:
            (n1w, n1b, n2w, n2b), anchor = upcycle_dense_to_moe_jax(
                jax, jnp,
                params["experts_fc1"]["w"], params["experts_fc1"]["b"],
                params["experts_fc2"]["w"], params["experts_fc2"]["b"],
                num_experts=arch.num_experts,
            )
            params = dict(params)
            params["experts_fc1"] = {"w": n1w, "b": n1b}
            params["experts_fc2"] = {"w": n2w, "b": n2b}
            st_i, om, ov = opt_state
            om, ov = dict(om), dict(ov)
            for ek in ("experts_fc1", "experts_fc2"):
                om[ek] = {k: jnp.zeros_like(v) for k, v in om[ek].items()}
                ov[ek] = {
                    k: jnp.broadcast_to(v[0:1], v.shape).copy() for k, v in ov[ek].items()
                }
            om["router"] = {k: jnp.zeros_like(v) for k, v in om["router"].items()}
            ov["router"] = {k: jnp.zeros_like(v) for k, v in ov["router"].items()}
            params = jax.device_put(params, replicated)
            anchor = jax.device_put(anchor, replicated)
            opt_state = jax.device_put((st_i, om, ov), replicated)
            upcycled = True
        use_qat = ep >= qat_start_epoch
        shuffle_key, ep_key = jax.random.split(shuffle_key)
        order = np.asarray(jax.random.permutation(ep_key, len(train_data)))
        ep_loss = 0.0
        for b_idx in range(steps_per_epoch):
            sl = order[b_idx * padded_bs : (b_idx + 1) * padded_bs]
            batch_np = _slice_padded_batch(np, packed, sl, padded_bs)
            batch_dev = jax.tree.map(lambda a: jax.device_put(a, data_sharding), batch_np)
            params, opt_state, loss_val, counts_val = train_step(
                params, opt_state, batch_dev, anchor, hparams, use_qat, dense_warmup
            )
            ep_loss += float(loss_val)
            if ep == epochs - 1:
                for e, c in enumerate(np.asarray(counts_val).tolist()):
                    expert_counts[e] += int(round(c))
        history.append(round(ep_loss / steps_per_epoch, 6))

    host_params = jax.device_get(params)
    return _params_to_layers(np, arch, host_params), history, expert_counts, padded_bs


def _eval_masked_loss(preds: Sequence[Sequence[float]], samples: Sequence[AfSample]) -> float:
    sums = {k: 0.0 for k in LOSS_WEIGHTS}
    cnts = {k: 0 for k in LOSS_WEIGHTS}

    def sl1(d: float, beta: float) -> float:
        ad = abs(d)
        return 0.5 * d * d / beta if ad < beta else ad - 0.5 * beta

    def bce(z: float, t: float) -> float:
        return (z * (1.0 - t) + math.log1p(math.exp(-z))) if z >= 0.0 else (-z * t + math.log1p(math.exp(z)))

    for y, s in zip(preds, samples):
        ls = max(LOG_SIGMA_MIN, min(LOG_SIGMA_MAX, y[1]))
        if s.valid_mask & ValidMask.DEFOCUS:
            r = math.sqrt((y[0] - s.defocus_norm) ** 2 + LAPLACE_EPS)
            sums["defocus"] += r / math.exp(ls) + ls
            cnts["defocus"] += 1
        if s.valid_mask & ValidMask.TEACHER_PRIOR:
            r = math.sqrt((y[0] - s.teacher_defocus_norm) ** 2 + LAPLACE_EPS)
            tls = max(LOG_SIGMA_MIN, min(LOG_SIGMA_MAX, math.log(s.teacher_sigma_norm)))
            sums["teacher"] += r / s.teacher_sigma_norm + 0.25 * (ls - tls) ** 2
            cnts["teacher"] += 1
        if s.valid_mask & ValidMask.DEPTH_METRIC:
            sums["depth"] += sl1(y[2] - s.inv_depth_m, 0.25)
            cnts["depth"] += 1
        if s.valid_mask & ValidMask.FG_MASK:
            sums["fg"] += bce(y[3], s.fg_prob)
            cnts["fg"] += 1
        if s.valid_mask & ValidMask.CONFIDENCE:
            sums["confidence"] += bce(y[4], s.reliable)
            cnts["confidence"] += 1
        if s.valid_mask & ValidMask.SUBJECT_BOX:
            sums["subject_box"] += 0.25 * sum(sl1(y[5 + k] - s.subj_box[k], 0.1) for k in range(4))
            cnts["subject_box"] += 1
    return sum(LOSS_WEIGHTS[k] * (sums[k] / cnts[k]) for k in LOSS_WEIGHTS if cnts[k] > 0)


def _laplace_ece_scalar(errs: Sequence[float], sigs: Sequence[float]) -> float | None:
    if not errs:
        return None
    zs = [e / max(s, 1e-3) for e, s in zip(errs, sigs)]
    n = float(len(zs))
    return round(
        sum(abs(sum(1 for z in zs if z <= -math.log(1.0 - q)) / n - q) for q in ECE_QUANTILES)
        / len(ECE_QUANTILES),
        6,
    )


def _median_scalar(xs: Sequence[float]) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    m = len(s) // 2
    return round(s[m] if len(s) % 2 == 1 else 0.5 * (s[m - 1] + s[m]), 4)


def split_val_by_group(
    samples: Sequence[AfSample],
) -> tuple[list[AfSample], list[AfSample]]:
    """Deterministically partition validation samples into group-disjoint ``(val_sel, val_eval)``."""
    groups = sorted({int(s.group_hash) for s in samples})
    if len(groups) < 2:
        return [], list(samples)
    sel_groups = set(groups[: len(groups) // 2])
    val_sel = [s for s in samples if int(s.group_hash) in sel_groups]
    val_eval = [s for s in samples if int(s.group_hash) not in sel_groups]
    return val_sel, val_eval


def evaluate_layers(
    arch: ModelArch,
    layers: Mapping[str, LinearLayer],
    samples: Sequence[AfSample],
    *,
    calibration: SigmaCalibration | None = None,
) -> tuple[dict[str, Any], list[list[float]]]:
    if not samples:
        return {
            "n_samples": 0, "loss": None, "defocus_mae_um": None,
            "defocus_medae_um": None, "defocus_nll": None,
            "defocus_ece": None, "mean_sigma_um": None,
        }, []
    preds = [forward_reference(arch, layers, s.features)[0] for s in samples]
    errs, nlls, sigs = [], [], []
    for y, s in zip(preds, samples):
        if s.valid_mask & ValidMask.DEFOCUS:
            ls = max(LOG_SIGMA_MIN, min(LOG_SIGMA_MAX, y[1]))
            b_um = math.exp(ls) * arch.defocus_scale_um
            if calibration is not None:
                b_um = calibration.apply_scalar(b_um)
            b = max(b_um / arch.defocus_scale_um, 1e-6)
            e = abs(y[0] - s.defocus_norm)
            errs.append(e * arch.defocus_scale_um)
            nlls.append(e / b + math.log(b))
            sigs.append(b_um)
    return {
        "n_samples": len(samples),
        "loss": round(_eval_masked_loss(preds, samples), 6),
        "defocus_mae_um": round(sum(errs) / len(errs), 4) if errs else None,
        "defocus_medae_um": _median_scalar(errs),
        "defocus_nll": round(sum(nlls) / len(nlls), 6) if nlls else None,
        "defocus_ece": _laplace_ece_scalar(errs, sigs),
        "mean_sigma_um": round(sum(sigs) / len(sigs), 4) if sigs else None,
    }, preds


def _eval_pred_arrays_np(
    np: Any,
    mu_um: Any,
    b_um: Any,
    y_um: Any,
    *,
    defocus_scale_um: float,
    fl_def_um: float,
    calibration: SigmaCalibration | None = None,
) -> dict[str, Any]:
    n = int(y_um.shape[0])
    if n == 0:
        return {
            "n_samples": 0, "loss": None, "defocus_mae_um": None,
            "defocus_medae_um": None, "defocus_nll": None,
            "defocus_ece": None, "outlier_rate": None,
            "confident_outlier_rate": None, "mean_sigma_um": None,
        }
    err = np.abs(np.asarray(mu_um, np.float64) - np.asarray(y_um, np.float64))
    b = calibration.apply_np(np, b_um) if calibration is not None else np.maximum(np.asarray(b_um, np.float64), 1e-3)
    bn = np.maximum(b / float(defocus_scale_um), 1e-6)
    rn = np.sqrt((err / float(defocus_scale_um)) ** 2 + LAPLACE_EPS)
    nll = float(np.mean(rn / bn + np.log(bn)))
    z = err / b
    ece = float(sum(abs(float(np.mean(z <= -math.log(1.0 - q))) - q) for q in ECE_QUANTILES) / len(ECE_QUANTILES))
    out_m = err > float(fl_def_um)
    return {
        "n_samples": n,
        "loss": round(nll, 6),
        "defocus_mae_um": round(float(np.mean(err)), 4),
        "defocus_medae_um": round(float(np.median(err)), 4),
        "defocus_nll": round(nll, 6),
        "defocus_ece": round(ece, 6),
        "outlier_rate": round(float(np.mean(out_m)), 6),
        "confident_outlier_rate": round(float(np.mean(out_m & (z > 3.0))), 6),
        "mean_sigma_um": round(float(np.mean(b)), 4),
    }


def _run_physics_res_streaming(
    *,
    args: argparse.Namespace,
    profile: CameraProfile,
    family: ModelFamily,
    quant_mode: QuantMode,
    afds_kind: str,
    json_out: Path,
    md_out: Path,
) -> int:
    """Stream ``AFDSHD01`` shards natively to train, calibrate, and export ``physics_res``."""
    assert_not_holdout_path(args.data_dir, split="corpus_train")
    val_root = args.val_dir if args.val_dir is not None else args.data_dir
    assert_not_holdout_path(val_root, split="corpus_val")
    if not has_afds_shards(args.data_dir):
        msg = f"--arch physics_res requires AFDSHD01 shards in {args.data_dir}"
        if args.allow_empty:
            _write_skipped_report(profile, family, quant_mode, args.device, args.seed, msg, {}, json_out, md_out, args.quiet)
            return 0
        raise ValueError(msg)

    rt = _import_jax_runtime(args.device, args.num_devices)
    jax, jnp, lax, np = rt.jax, rt.jnp, rt.lax, rt.np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    scale = float(profile.defocus_scale_um())
    coc_fl_um = max(30.0, 2.5 * float(profile.sensor.coc_crit_um))
    fl_def_um = float(profile.half_dof_um(coc_um=coc_fl_um))
    depth_pol = DepthPolicy(args.depth_policy)
    fmode = FeatureMode(args.feature_mode)
    pair_mode = PairMode(args.pair_mode)
    stack_k = int(args.stack_k)
    anchor_mode = str(args.scene_anchor)
    if anchor_mode == "auto":
        anchor_mode = "expected_travel" if (afds_kind == "scenenet" and fmode == FeatureMode.SPATIAL2D) else "legacy_2m"
    if afds_kind != "scenenet":
        anchor_mode = "legacy_2m"
    if afds_kind in ("subject_occ", "policy") and fmode in (FeatureMode.PHYSICS, FeatureMode.SPATIAL2D):
        raise ValueError(f"--afds-kind {afds_kind} requires an AFDSHD02 --feature-mode (physics_v2_*)")
    if fmode == FeatureMode.SPATIAL2D and afds_kind != "scenenet":
        raise ValueError("--feature-mode spatial2d requires --afds-kind scenenet")
    lk = LossKind(args.loss)
    mi = MoeInitMode(args.moe_init)
    cal_mode = SigmaCalMode(args.sigma_cal)
    k_exp = int(args.experts) if family == ModelFamily.MOE else 1
    top_k = int(args.top_k) if family == ModelFamily.MOE else 1
    use_warm = k_exp > 1 and mi == MoeInitMode.WARM_RESIDUAL

    # Pass 1: streaming Welford mean/var + sample/DepthKind audit (bounded RAM).
    n_train = 0
    n_metric_tr = 0
    n_rel_tr = 0
    n_batches_est = 0
    dk_counts_tr: dict[str, int] = {}
    tr_groups: set[int] = set()
    x_mean: Any = None
    x_m2: Any = None
    spatial_shape: tuple[int, ...] | None = None
    cond_dim = 6
    fallback_batches: list[dict[str, Any]] = []
    for b in iter_afds_batches(
        args.data_dir, profile, kind=afds_kind, split="corpus_train",
        batch_size=args.batch_size, defocus_scale_um=scale,
        include_spatial=True, depth_policy=depth_pol,
        feature_mode=fmode, stack_k=stack_k, pair_mode=pair_mode,
        anchor_mode=anchor_mode,
        shuffle=False, seed=args.seed, max_samples=args.max_train_samples,
        strict=args.strict, allow_empty=True,
    ):
        xb = b["x"].astype(np.float64)
        nb = int(xb.shape[0])
        if x_mean is None:
            x_mean = np.zeros((xb.shape[1],), dtype=np.float64)
            x_m2 = np.zeros((xb.shape[1],), dtype=np.float64)
            spatial_shape = tuple(int(v) for v in b["img"].shape[1:])
            cond_dim = int(b["cond"].shape[1])
        bm = xb.mean(axis=0)
        bm2 = ((xb - bm) ** 2).sum(axis=0)
        delta = bm - x_mean
        tot = n_train + nb
        x_mean = x_mean + delta * (nb / tot)
        x_m2 = x_m2 + bm2 + delta * delta * (n_train * nb / tot)
        n_train = tot
        n_batches_est += 1
        n_metric_tr += int(b["metric_mask"].sum())
        n_rel_tr += int(b["rel_aux_mask"].sum())
        for dkv, cnt in zip(*np.unique(b["depth_kind"], return_counts=True)):
            ks = str(int(dkv))
            dk_counts_tr[ks] = dk_counts_tr.get(ks, 0) + int(cnt)
        tr_groups.update(int(g) for g in np.unique(b["group_hash"]))
        if sum(int(fb["x"].shape[0]) for fb in fallback_batches) < 256:
            fallback_batches.append(b)

    if n_train == 0 or n_metric_tr == 0 or x_mean is None or spatial_shape is None:
        msg = (
            f"0 usable metric training samples in {args.data_dir} "
            f"(kind={afds_kind}, depth_policy={depth_pol}, n_total={n_train}, dk={dk_counts_tr})"
        )
        if args.allow_empty:
            _write_skipped_report(profile, family, quant_mode, args.device, args.seed, msg, {}, json_out, md_out, args.quiet)
            return 0
        raise ValueError(msg)

    x_std = np.sqrt(np.maximum(x_m2 / max(1, n_train), 0.0))
    x_std = np.where(x_std > 1e-5, x_std, 1.0).astype(np.float32)
    x_mu = x_mean.astype(np.float32)

    out_dim = (
        SUBJECT_OCC_OUT_DIM if afds_kind == "subject_occ"
        else (POLICY_OUT_DIM if afds_kind == "policy" else 2)
    )
    dims = physics_res_dims(
        afds_kind, int(x_mu.shape[0]), spatial_shape, int(args.active_params),
        num_experts=k_exp, top_k=top_k, out_dim=out_dim, cond_dim=cond_dim,
        feature_mode=fmode, base_c_override=args.base_c,
    )
    arch = ModelArch(
        family=family,
        in_dim=int(x_mu.shape[0]),
        hidden_dim=int(dims["hidden"]),
        expert_dim=int(dims["d_ff"]),
        out_dim=out_dim,
        num_experts=k_exp,
        top_k=top_k,
        defocus_scale_um=scale,
        arch_kind=ArchKind.PHYSICS_RES,
        afds_kind=afds_kind,
        spatial_shape=spatial_shape,
        cond_dim=cond_dim,
        base_c=int(dims["base_c"]),
        loss_kind=str(lk),
        student_t_df=float(args.student_t_df),
        residual_anchor=True,
        moe_init=str(mi) if k_exp > 1 else "cold",
        unit_gate_top1=bool(use_warm and top_k == 1),
        feature_mode=str(fmode),
        anchor_mode=anchor_mode,
    )

    n_dev = len(rt.devices)
    mesh = Mesh(np.asarray(rt.devices), axis_names=("data",))
    replicated = NamedSharding(mesh, P())
    data_sharding = NamedSharding(mesh, P("data"))
    padded_bs = ((args.batch_size + n_dev - 1) // n_dev) * n_dev
    total_steps = max(1, args.epochs * max(1, n_batches_est))
    qat_start = (args.epochs // 2) if args.qat_start_epoch < 0 else args.qat_start_epoch
    warmup_epochs = (
        max(1, min(args.epochs - 1, int(round(args.epochs * args.moe_warmup_frac))))
        if (use_warm and args.epochs >= 2 and args.moe_warmup_frac > 0.0)
        else 0
    )

    fq_w, fq_b = make_ste_quantizers(jax, jnp)
    params, decay = init_physics_res_params_jax(jax, jnp, dims, jax.random.key(args.seed))
    anchor = {
        "e1w": jnp.zeros_like(params["e1_w"][0]),
        "e1b": jnp.zeros_like(params["e1_b"][0]),
        "e2w": jnp.zeros_like(params["e2_w"][0]),
        "e2b": jnp.zeros_like(params["e2_b"][0]),
    }
    opt_state = (
        jnp.int32(0),
        {k: jnp.zeros_like(v) for k, v in params.items()},
        {k: jnp.zeros_like(v) for k, v in params.items()},
    )
    params = jax.device_put(params, replicated)
    anchor = jax.device_put(anchor, replicated)
    opt_state = jax.device_put(opt_state, replicated)
    eff_anc_l2 = float(args.moe_anchor_l2) if use_warm else 0.0
    step_denom = float(max(total_steps - 1, 1))
    min_lr = float(args.lr * args.min_lr_ratio)

    def _pad_batch(b: Mapping[str, Any]) -> dict[str, Any]:
        nb = int(b["x"].shape[0])
        pad = padded_bs - nb
        xn = np.clip((b["x"] - x_mu) / x_std, -10.0, 10.0).astype(np.float32)
        d = {
            "x": xn,
            "img": b["img"],
            "cond": b["cond"].astype(np.float32),
            "anc_mu": (b["anchor_mu_um"] / scale).astype(np.float32),
            "anc_ls": np.clip(
                np.log(np.maximum(b["anchor_sig_um"], 1e-3) / scale),
                LOG_SIGMA_MIN, LOG_SIGMA_MAX,
            ).astype(np.float32),
            "y": (b["y_um"] / scale).astype(np.float32),
            "nom_opt": (b["nom_opt_um"] / scale).astype(np.float32),
            "m_met": b["metric_mask"].astype(np.float32),
            "m_rel": b["rel_aux_mask"].astype(np.float32),
            "sv": np.ones((nb,), dtype=np.float32),
        }
        if afds_kind == "subject_occ":
            d["fg_tiles16"] = b["fg_tiles16"].astype(np.float32)
            d["is_bimodal"] = b["is_bimodal"].astype(np.float32)
        elif afds_kind == "policy":
            d["policy_action"] = b["policy_action"].astype(np.int32)
        if pad > 0:
            for k, arr in list(d.items()):
                d[k] = np.concatenate([arr, np.zeros((pad, *arr.shape[1:]), dtype=arr.dtype)], axis=0)
        return d

    @functools.partial(jax.jit, static_argnames=("use_qat", "dense_warmup"), out_shardings=replicated)
    def _step(p: Any, st: Any, bd: Any, anc: Any, use_qat: bool, dense_warmup: bool) -> Any:
        def _loss_fn(pp: Any) -> tuple[Any, Any]:
            out, aux, top_i = forward_physics_res_jax(
                jax, jnp, lax, pp, dims,
                bd["x"], bd["img"], bd["cond"], bd["anc_mu"], bd["anc_ls"],
                use_qat=use_qat, quant_mode=quant_mode, fq_w=fq_w, fq_b=fq_b,
                moe_aux_weight=float(args.moe_aux_weight), sample_valid=bd["sv"],
                dense_warmup=dense_warmup, unit_gate_top1=arch.unit_gate_top1,
            )
            nll_v = heteroscedastic_nll_jax(
                jnp, out[:, 0], out[:, 1], bd["y"],
                loss_kind=lk, student_t_df=float(args.student_t_df),
            )
            mc = jnp.sum(bd["m_met"])
            l_met = jnp.where(mc > 0.0, jnp.sum(nll_v * bd["m_met"]) / jnp.maximum(mc, 1.0), 0.0)
            l_rel = (
                float(args.rel_aux_weight) * scale_shift_aligned_loss_jax(
                    jnp, out[:, 0] + bd["nom_opt"], bd["y"] + bd["nom_opt"], bd["m_rel"],
                )
                if afds_kind != "policy"
                else jnp.float32(0.0)
            )
            l_anc = (
                moe_anchor_l2_jax(jnp, pp["e1_w"], pp["e1_b"], pp["e2_w"], pp["e2_b"], anc, eff_anc_l2)
                if (k_exp > 1 and not dense_warmup and eff_anc_l2 > 0.0)
                else jnp.float32(0.0)
            )
            l_fg = (
                0.5 * fg_tile_bce_jax(
                    jnp, out[:, 2 : 2 + SUBJECT_OCC_TILES], bd["fg_tiles16"],
                    is_bimodal=bd["is_bimodal"], valid=bd["m_met"],
                )
                if afds_kind == "subject_occ"
                else jnp.float32(0.0)
            )
            if afds_kind == "policy":
                from af_gate4 import policy_action_ce_jax
                l_pol = float(args.policy_ce_weight) * policy_action_ce_jax(
                    jnp, out[:, 2 : 2 + POLICY_NUM_ACTIONS], bd["policy_action"],
                    valid=bd["m_met"],
                )
            else:
                l_pol = jnp.float32(0.0)
            oh = jax.nn.one_hot(top_i, k_exp, dtype=jnp.float32)
            cnts = jnp.sum(oh * bd["sv"][:, None, None], axis=(0, 1))
            return l_met + l_rel + l_fg + l_pol + aux + l_anc, cnts

        (lv, cnts), grads = jax.value_and_grad(_loss_fn, has_aux=True)(p)
        si, om, ov = st
        sq = sum(jnp.sum(g * g) for g in grads.values())
        clip = jnp.minimum(1.0, float(args.grad_clip) / jnp.sqrt(sq + 1e-12))
        t = si + 1
        tf = t.astype(jnp.float32)
        prog = jnp.clip(si.astype(jnp.float32) / step_denom, 0.0, 1.0)
        lr_t = min_lr + 0.5 * (float(args.lr) - min_lr) * (1.0 + jnp.cos(math.pi * prog))
        bc1, bc2 = 1.0 - 0.9 ** tf, 1.0 - 0.999 ** tf
        nm = {k: 0.9 * om[k] + 0.1 * (grads[k] * clip) for k in p}
        nv = {k: 0.999 * ov[k] + 0.001 * (grads[k] * clip) ** 2 for k in p}
        np_d = {
            k: p[k] - lr_t * (
                (nm[k] / bc1) / (jnp.sqrt(nv[k] / bc2) + 1e-8)
                + (float(args.weight_decay) * p[k] if decay[k] else 0.0)
            )
            for k in p
        }
        return np_d, (t, nm, nv), lv, cnts

    @jax.jit
    def _pred(p: Any, bd: Any) -> Any:
        out, _, _ = forward_physics_res_jax(
            jax, jnp, lax, p, dims,
            bd["x"], bd["img"], bd["cond"], bd["anc_mu"], bd["anc_ls"],
            use_qat=False, dense_warmup=False, unit_gate_top1=arch.unit_gate_top1,
        )
        return out

    history: list[float] = []
    exp_counts = [0] * k_exp
    upcycled = False
    for ep in range(args.epochs):
        dw = use_warm and ep < warmup_epochs
        if use_warm and not dw and not upcycled:
            (n1w, n1b, n2w, n2b), anchor = upcycle_dense_to_moe_jax(
                jax, jnp, params["e1_w"], params["e1_b"], params["e2_w"], params["e2_b"],
                num_experts=k_exp,
            )
            params = {**params, "e1_w": n1w, "e1_b": n1b, "e2_w": n2w, "e2_b": n2b}
            si, om, ov = opt_state
            om, ov = dict(om), dict(ov)
            for ek in ("e1_w", "e1_b", "e2_w", "e2_b"):
                om[ek] = jnp.zeros_like(om[ek])
                ov[ek] = jnp.broadcast_to(ov[ek][0:1], ov[ek].shape).copy()
            for rk in ("router_w", "router_b"):
                om[rk] = jnp.zeros_like(om[rk])
                ov[rk] = jnp.zeros_like(ov[rk])
            params = jax.device_put(params, replicated)
            anchor = jax.device_put(anchor, replicated)
            opt_state = jax.device_put((si, om, ov), replicated)
            upcycled = True
        use_qat = ep >= qat_start
        ep_loss = 0.0
        ep_steps = 0
        for b in iter_afds_batches(
            args.data_dir, profile, kind=afds_kind, split="corpus_train",
            batch_size=args.batch_size, defocus_scale_um=scale,
            include_spatial=True, depth_policy=depth_pol,
            feature_mode=fmode, stack_k=stack_k, pair_mode=pair_mode,
            anchor_mode=anchor_mode,
            shuffle=True, seed=args.seed + ep + 1, max_samples=args.max_train_samples,
            strict=args.strict, allow_empty=True,
        ):
            bd = jax.tree.map(lambda a: jax.device_put(a, data_sharding), _pad_batch(b))
            params, opt_state, lv, cnts = _step(params, opt_state, bd, anchor, use_qat, dw)
            ep_loss += float(lv)
            ep_steps += 1
            if ep == args.epochs - 1:
                for e, c in enumerate(np.asarray(cnts).tolist()):
                    exp_counts[e] += int(round(c))
        history.append(round(ep_loss / max(1, ep_steps), 6))

    host_p = jax.device_get(params)
    fp_layers = physics_res_params_to_layers(np, arch, host_p)
    feat_norm = {"mean": x_mu.tolist(), "std": x_std.tolist()}
    _, qlayers_pre = encode_afqw(profile, arch, quant_mode, fp_layers, feat_norm=feat_norm)
    q_layers_mem = {k: v.dequantize() for k, v in qlayers_pre.items()}
    qp_mem = {k: jnp.asarray(v) for k, v in layers_to_physics_res_params(np, arch, q_layers_mem).items()}
    fp_j = {k: jnp.asarray(v) for k, v in host_p.items()}

    # Stream corpus_val once (bounded RAM) to collect predictions for val_sel/val_eval.
    val_batches = list(iter_afds_batches(
        val_root, profile, kind=afds_kind, split="corpus_val",
        batch_size=args.batch_size, defocus_scale_um=scale,
        include_spatial=True, depth_policy=depth_pol,
        feature_mode=fmode, stack_k=stack_k, pair_mode=pair_mode,
        anchor_mode=anchor_mode,
        shuffle=False, seed=args.seed, max_samples=args.max_val_samples,
        strict=args.strict, allow_empty=True,
    ))
    warnings: list[str] = []
    if not profile.has_phase:
        warnings.append(f"phase channel absent on '{profile.camera_id}' (CDAF-only); trained on LV/CDAF/telemetry only")
    if val_batches:
        eval_batches = val_batches
        eval_split = "val"
    else:
        eval_batches = fallback_batches
        eval_split = "train_fallback"
        warnings.append("no corpus_val shards found; reporting train_fallback metrics (calibration disabled)")

    def _collect_preds(pj: Mapping[str, Any], batches: Sequence[Mapping[str, Any]]) -> Any:
        outs = []
        for b in batches:
            nb = int(b["x"].shape[0])
            bd = {k: jnp.asarray(v) for k, v in _pad_batch(b).items()}
            outs.append(np.asarray(_pred(pj, bd))[:nb])
        return np.concatenate(outs, axis=0)

    fp_out = _collect_preds(fp_j, eval_batches)
    q_out = _collect_preds(qp_mem, eval_batches)
    y_all = np.concatenate([b["y_um"] for b in eval_batches], axis=0)
    dk_all = np.concatenate([b["depth_kind"] for b in eval_batches], axis=0)
    gh_all = np.concatenate([b["group_hash"] for b in eval_batches], axis=0)
    n_val = int(y_all.shape[0]) if val_batches else 0
    if val_batches:
        ov_g = len(tr_groups & {int(g) for g in np.unique(gh_all)})
        if ov_g > 0:
            raise OracleLeakageError(f"train/val group_hash overlap detected: {ov_g} groups")

    # Group-disjoint val_sel / val_eval split when calibrating on corpus_val.
    cal = SigmaCalibration(
        mode=SigmaCalMode.NONE,
        loss_kind=str(lk),
        student_t_df=float(args.student_t_df),
        mad_factor=student_t_mad_factor(float(args.student_t_df)) if lk == LossKind.STUDENT_T else 1.0,
    )
    ev_mask = np.ones((y_all.shape[0],), dtype=bool)
    if val_batches and cal_mode != SigmaCalMode.NONE:
        ug = np.sort(np.unique(gh_all))
        if ug.size >= 2:
            sel_g = ug[: ug.size // 2]
            sel_mask = np.isin(gh_all, sel_g)
            ev_mask = ~sel_mask
            fit_mask = sel_mask
            if depth_pol != DepthPolicy.ALL:
                met_sel = sel_mask & np.isin(dk_all, [int(DepthKind.METRIC_NATIVE), int(DepthKind.TEACHER_METRIC)])
                if int(met_sel.sum()) >= 8:
                    fit_mask = met_sel
            q_mu_s = q_out[fit_mask, 0] * scale
            q_b_s = np.exp(np.clip(q_out[fit_mask, 1], LOG_SIGMA_MIN, LOG_SIGMA_MAX)) * scale
            cal = fit_sigma_calibration(
                np.abs(q_mu_s - y_all[fit_mask]).tolist(), q_b_s.tolist(),
                mode=cal_mode, loss_kind=lk, student_t_df=float(args.student_t_df),
                fit_split="val_sel",
            )
            eval_split = "val_eval"
        else:
            warnings.append("fewer than 2 val groups; skipping sigma calibration to keep val_eval untouched")

    raw_afqw, _ = encode_afqw(
        profile, arch, quant_mode, fp_layers, calibration=cal, feat_norm=feat_norm,
    )
    weights_path = args.out_dir / "model.afqw"
    atomic_write_bytes(weights_path, raw_afqw)
    weights_sha = hashlib.sha256(raw_afqw).hexdigest()
    reloaded = load_afqw(weights_path)
    if reloaded.sha256 != weights_sha:
        raise ContainerError("reloaded AFQW SHA-256 mismatch")
    q_layers_disk = reloaded.dequantized_layers()
    qp_disk = {k: jnp.asarray(v) for k, v in layers_to_physics_res_params(np, arch, q_layers_disk).items()}
    disk_out = _collect_preds(qp_disk, eval_batches[:1])
    parity_max = float(np.max(np.abs(q_out[: disk_out.shape[0]] - disk_out))) if disk_out.size else 0.0
    if parity_max != 0.0:
        raise ContainerError(f"AFQW reload parity check failed: max_abs_diff={parity_max}")

    fp_mu = fp_out[ev_mask, 0] * scale
    fp_b = np.exp(np.clip(fp_out[ev_mask, 1], LOG_SIGMA_MIN, LOG_SIGMA_MAX)) * scale
    q_mu = q_out[ev_mask, 0] * scale
    q_b = np.exp(np.clip(q_out[ev_mask, 1], LOG_SIGMA_MIN, LOG_SIGMA_MAX)) * scale
    y_ev = y_all[ev_mask]
    met_ev = dk_all[ev_mask] == int(DepthKind.METRIC_NATIVE)
    metrics_fp = _eval_pred_arrays_np(np, fp_mu, fp_b, y_ev, defocus_scale_um=scale, fl_def_um=fl_def_um)
    metrics_q = _eval_pred_arrays_np(np, q_mu, q_b, y_ev, defocus_scale_um=scale, fl_def_um=fl_def_um)
    metrics_q_cal = _eval_pred_arrays_np(np, q_mu, q_b, y_ev, defocus_scale_um=scale, fl_def_um=fl_def_um, calibration=reloaded.calibration)
    metrics_fp_dk1 = _eval_pred_arrays_np(np, fp_mu[met_ev], fp_b[met_ev], y_ev[met_ev], defocus_scale_um=scale, fl_def_um=fl_def_um)
    metrics_q_dk1 = _eval_pred_arrays_np(np, q_mu[met_ev], q_b[met_ev], y_ev[met_ev], defocus_scale_um=scale, fl_def_um=fl_def_um, calibration=reloaded.calibration)

    q_err = compute_quant_error(fp_layers, q_layers_disk, fp_out[ev_mask].tolist(), q_out[ev_mask].tolist())
    active_p, total_p = arch.param_counts()
    active_m, total_m = arch.mac_counts()
    ex_per_exp = (n_metric_tr * top_k) / k_exp if k_exp > 1 else float(n_metric_tr)
    if k_exp > 1 and ex_per_exp < MOE_MIN_EXAMPLES_PER_EXPERT:
        warnings.append(
            f"MoE data-per-expert floor warning: {ex_per_exp:.1f} examples/expert "
            f"< {MOE_MIN_EXAMPLES_PER_EXPERT} (experts may underfit vs active-param-matched dense)"
        )
    ckpt: dict[str, Any] = {
        "schema_version": "af-checkpoint/v1",
        "camera_id": profile.camera_id,
        "lens_id": profile.lens.lens_id,
        "family": str(family),
        "quant_mode": str(quant_mode),
        "backend": "jax",
        "seed": args.seed,
        "arch": arch.to_dict(),
        "input_shape": input_shape_descriptor(profile, family),
        "calibration": cal.to_dict(),
        "feat_norm": feat_norm,
        "weights_sha256": weights_sha,
        "quant_error": q_err,
    }
    if total_p <= MAX_FP32_JSON_PARAMS or args.save_fp32_json:
        ckpt["fp32_layers"] = {n: {"w": fp_layers[n].w, "b": fp_layers[n].b} for n in layer_names_for(arch)}
    ckpt_path = args.out_dir / "checkpoint.json"
    atomic_write_json(ckpt_path, ckpt)
    tot_slots = max(1, sum(exp_counts))
    rep = {
        "schema_version": SCHEMA_VERSION,
        "status": "ok",
        "camera_id": profile.camera_id,
        "lens_id": profile.lens.lens_id,
        "profile_source": profile.source,
        "cfa_pattern": str(profile.sensor.cfa_pattern),
        "stabilization": str(profile.stabilization),
        "phase_channel_present": profile.has_phase and (
            afds_kind == "split_pupil"
            or (afds_kind in ("subject_occ", "policy") and fmode != FeatureMode.PHYSICS_V2_BASE)
        ),
        "family": str(family),
        "arch_kind": str(ArchKind.PHYSICS_RES),
        "afds_kind": afds_kind,
        "feature_mode": str(fmode),
        "depth_policy": str(depth_pol),
        "loss_kind": str(lk),
        "student_t_df": float(args.student_t_df),
        "moe_init": str(mi) if k_exp > 1 else "dense",
        "quant_mode": str(quant_mode),
        "backend": "jax",
        "jax_version": rt.jax_version,
        "device": rt.platform,
        "num_devices": len(rt.devices),
        "sharding": {"mesh_axis": "data", "num_devices": len(rt.devices), "padded_batch_size": padded_bs},
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "min_lr_ratio": args.min_lr_ratio,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "qat_start_epoch": qat_start,
        "input_shape": input_shape_descriptor(profile, family),
        "arch": arch.to_dict(),
        "active_params": active_p,
        "total_params": total_p,
        "active_macs": active_m,
        "total_macs": total_m,
        "examples_per_expert": round(ex_per_exp, 2),
        "expert_utilization": [round(c / tot_slots, 4) for c in exp_counts],
        "train_samples": n_train,
        "train_metric_samples": n_metric_tr,
        "train_rel_aux_samples": n_rel_tr,
        "train_depth_kind_counts": dk_counts_tr,
        "val_samples": n_val,
        "eval_split": eval_split,
        "obs_leakage_checked": n_train + n_val,
        "holdout_accessed": False,
        "calibration": cal.to_dict(),
        "loss_history": history,
        "metrics_fp32": metrics_fp,
        "metrics_quant": metrics_q,
        "metrics_quant_cal": metrics_q_cal,
        "metrics_fp32_metric_dk1": metrics_fp_dk1,
        "metrics_quant_cal_metric_dk1": metrics_q_dk1,
        "quant_error": q_err,
        "reload_parity_max_abs_diff": parity_max,
        "weights_path": str(weights_path),
        "checkpoint_path": str(ckpt_path),
        "weights_bytes": len(raw_afqw),
        "weights_sha256": weights_sha,
        "warnings": warnings,
    }
    atomic_write_json(json_out, rep)
    md = format_train_markdown(rep)
    atomic_write_text(md_out, md)
    if not args.quiet:
        print(md, end="")
    return 0


def compute_quant_error(
    fp_layers: Mapping[str, LinearLayer],
    q_layers: Mapping[str, LinearLayer],
    fp_preds: Sequence[Sequence[float]],
    q_preds: Sequence[Sequence[float]],
) -> dict[str, float]:
    w_diffs = [
        abs(a - b)
        for n in fp_layers
        for ra, rb in zip(fp_layers[n].w, q_layers[n].w)
        for a, b in zip(ra, rb)
    ]
    o_diffs = [abs(a - b) for pa, pb in zip(fp_preds, q_preds) for a, b in zip(pa, pb)]

    def stats(xs: Sequence[float]) -> tuple[float, float, float]:
        if not xs:
            return 0.0, 0.0, 0.0
        return (
            round(sum(xs) / len(xs), 8),
            round(math.sqrt(sum(v * v for v in xs) / len(xs)), 8),
            round(max(xs), 8),
        )

    w_mae, w_rmse, w_max = stats(w_diffs)
    o_mae, o_rmse, o_max = stats(o_diffs)
    return {
        "weight_mae": w_mae,
        "weight_rmse": w_rmse,
        "weight_max_abs": w_max,
        "output_mae": o_mae,
        "output_rmse": o_rmse,
        "output_max_abs": o_max,
    }


def format_train_markdown(rep: Mapping[str, Any]) -> str:
    lines = [
        f"# AF Training Report (`{rep['camera_id']}` / `{rep['family']}`)",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Status | `{rep['status']}` |",
        f"| Camera / Lens | `{rep['camera_id']}` / `{rep['lens_id']}` (`{rep['profile_source']}`) |",
        f"| Phase channel | `{rep['phase_channel_present']}` |",
        f"| Backend / Device | `{rep['backend']}` ({rep.get('jax_version') or '-'}) / `{rep['device']}` x `{rep.get('num_devices', 0)}` |",
        f"| Quant mode | `{rep['quant_mode']}` |",
        f"| Active / Total params | `{rep.get('active_params', 0)}` / `{rep.get('total_params', 0)}` |",
        f"| Active / Total MACs | `{rep.get('active_macs', 0)}` / `{rep.get('total_macs', 0)}` |",
        f"| Train / Val samples | `{rep['train_samples']}` / `{rep['val_samples']}` |",
        f"| `obs` leakage checked | `{rep['obs_leakage_checked']}` records (`holdout_accessed={rep['holdout_accessed']}`) |",
        f"| Reload parity max diff | `{rep.get('reload_parity_max_abs_diff')}` |",
        f"| Weights SHA-256 | `{rep.get('weights_sha256') or '-'}` ({rep.get('weights_bytes', 0)} B) |",
        "",
    ]
    if rep.get("metrics_fp32") and rep.get("metrics_quant"):
        mf, mq = rep["metrics_fp32"], rep["metrics_quant"]
        lines.extend([
            "## Evaluation Metrics (FP32 vs Quantized)",
            "",
            "| Precision | N | Loss | Defocus MAE (um) | Laplace NLL | Mean Sigma (um) |",
            "|---|---:|---:|---:|---:|---:|",
            f"| FP32 | {mf['n_samples']} | {mf['loss']} | {mf['defocus_mae_um']} | {mf['defocus_nll']} | {mf['mean_sigma_um']} |",
            f"| `{rep['quant_mode']}` | {mq['n_samples']} | {mq['loss']} | {mq['defocus_mae_um']} | {mq['defocus_nll']} | {mq['mean_sigma_um']} |",
            "",
        ])
    nonzero_skips = {k: v for k, v in rep.get("skip_counts", {}).items() if v > 0}
    if nonzero_skips:
        lines.extend(["## Skipped Records / Shards", "", "| Reason | Count |", "|---|---:|"])
        for k, v in sorted(nonzero_skips.items()):
            lines.append(f"| `{k}` | {v} |")
        lines.append("")
    if rep.get("warnings"):
        lines.extend(["## Warnings", ""])
        for w in rep["warnings"]:
            lines.append(f"- {w}")
        lines.append("")
    return "\n".join(lines)


def _write_skipped_report(
    profile: CameraProfile,
    family: ModelFamily,
    quant_mode: QuantMode,
    device_req: str,
    seed: int,
    reason: str,
    skip_counts: dict[str, int],
    json_out: Path,
    md_out: Path,
    quiet: bool,
) -> None:
    rep = {
        "schema_version": SCHEMA_VERSION,
        "status": "skipped",
        "skip_reason": reason,
        "camera_id": profile.camera_id,
        "lens_id": profile.lens.lens_id,
        "profile_source": profile.source,
        "phase_channel_present": profile.has_phase,
        "family": str(family),
        "quant_mode": str(quant_mode),
        "backend": "jax",
        "jax_version": None,
        "device": device_req,
        "num_devices": 0,
        "seed": seed,
        "train_samples": 0,
        "val_samples": 0,
        "skip_counts": skip_counts,
        "obs_leakage_checked": 0,
        "holdout_accessed": False,
        "weights_path": None,
        "weights_bytes": 0,
        "weights_sha256": None,
        "warnings": [reason],
    }
    atomic_write_json(json_out, rep)
    md = format_train_markdown(rep)
    atomic_write_text(md_out, md)
    if not quiet:
        print(md, end="")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Train, QAT-quantize, and export camera-agnostic AF models in JAX (AFQW v1)."
    )
    ap.add_argument("--camera", default="ricoh_gr4", help="Camera preset or .toml path (default: ricoh_gr4).")
    ap.add_argument("--lens", default=None, help="Optional interchangeable lens preset or .toml path.")
    ap.add_argument("--focal-length-mm", type=float, default=None, help="Optional zoom focal length in mm.")
    ap.add_argument(
        "--family",
        choices=[m.value for m in ModelFamily] + ["auto"],
        default="auto",
        help="Model family (auto selects split_pupil on PDAF, defocus on CDAF-only).",
    )
    ap.add_argument("--data-dir", type=Path, default=None, help="Directory with corpus_manifest.json or .jsonl/.npz shards.")
    ap.add_argument("--val-dir", type=Path, default=None, help="Optional separate validation shard directory.")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for model.afqw, checkpoint, and reports.")
    ap.add_argument("--json-out", type=Path, default=None, help="Override train_report.json path.")
    ap.add_argument("--md-out", type=Path, default=None, help="Override train_report.md path.")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic jax.random.key seed.")
    ap.add_argument("--epochs", type=int, default=12, help="Training epochs (default: 12).")
    ap.add_argument("--batch-size", type=int, default=16, help="Global mini-batch size (padded to multiple of num_devices).")
    ap.add_argument("--lr", type=float, default=3e-3, help="Peak AdamW learning rate (default: 3e-3).")
    ap.add_argument("--min-lr-ratio", type=float, default=0.1, help="Cosine decay floor as fraction of --lr (default: 0.1).")
    ap.add_argument("--weight-decay", type=float, default=1e-4, help="Decoupled AdamW weight decay (default: 1e-4).")
    ap.add_argument("--grad-clip", type=float, default=5.0, help="Global-norm gradient clip (default: 5.0).")
    ap.add_argument("--qat-start-epoch", type=int, default=-1, help="0-based epoch to enable STE QAT (-1 = epochs // 2).")
    ap.add_argument("--quant", choices=[q.value for q in QuantMode], default="int8", help="Quantization mode.")
    ap.add_argument("--active-params", type=int, default=4096, help="Target active parameter count.")
    ap.add_argument("--experts", type=int, default=4, help="Number of experts for --family moe.")
    ap.add_argument("--top-k", type=int, default=1, help="Active experts per sample for --family moe.")
    ap.add_argument("--moe-aux-weight", type=float, default=0.02, help="Switch load-balancing loss weight.")
    ap.add_argument(
        "--arch",
        choices=[a.value for a in ArchKind],
        default="mlp",
        help="Architecture family: mlp (default, legacy AFQW v1) or physics_res (streaming AFDSHD01).",
    )
    ap.add_argument(
        "--afds-kind",
        choices=["auto", *AFDS_MODEL_KINDS],
        default="auto",
        help="AFDSHD01/02 shard kind when reading .afds shards (auto maps from --family).",
    )
    ap.add_argument(
        "--feature-mode",
        choices=[m.value for m in FeatureMode],
        default=FeatureMode.PHYSICS.value,
        help="AFDS feature mode: physics (v1 default) or AFDSHD02 physics_v2_base/physics_v2_stack/physics_v2.",
    )
    ap.add_argument("--stack-k", type=int, choices=[1, 2, 4, 8], default=8, help="AFDSHD02 causal dark-stack depth K (1, 2, 4, 8).")
    ap.add_argument(
        "--pair-mode",
        choices=[m.value for m in PairMode],
        default=PairMode.PRIOR_ONLY.value,
        help="AFDSHD02 causal 2-step split_pupil pairing policy: prior_only or all.",
    )
    ap.add_argument(
        "--scene-anchor",
        choices=("auto", "legacy_2m", "hyperfocal", "expected_travel", "log_distance"),
        default="auto",
        help="Scenenet anchor mode (auto: expected_travel for spatial2d, legacy_2m otherwise).",
    )
    ap.add_argument("--base-c", type=int, default=None, help="Optional physics_res encoder base_c override.")
    ap.add_argument("--policy-ce-weight", type=float, default=0.5, help="4-class action CE weight for policy head.")
    ap.add_argument(
        "--depth-policy",
        choices=[p.value for p in DepthPolicy],
        default="metric_only",
        help="Training DepthKind supervision policy (default: metric_only; excludes dk0 from metric loss).",
    )
    ap.add_argument("--rel-aux-weight", type=float, default=0.25, help="Weight on scale-shift-aligned dk2 aux loss.")
    ap.add_argument(
        "--loss",
        choices=[lk.value for lk in LossKind],
        default="laplace",
        help="Heteroscedastic defocus NLL family (laplace or student_t).",
    )
    ap.add_argument("--student-t-df", type=float, default=4.0, help="Degrees of freedom (> 1) for --loss student_t.")
    ap.add_argument(
        "--sigma-cal",
        choices=[c.value for c in SigmaCalMode],
        default="none",
        help="Post-hoc uncertainty calibration fit strictly on group-disjoint val_sel.",
    )
    ap.add_argument(
        "--moe-init",
        choices=[m.value for m in MoeInitMode],
        default="cold",
        help="Sparse-MoE init: cold or warm_residual (dense warm-start -> anchor-L2 upcycling).",
    )
    ap.add_argument("--moe-warmup-frac", type=float, default=0.5, help="Dense warm-start fraction for warm_residual MoE.")
    ap.add_argument("--moe-anchor-l2", type=float, default=1e-2, help="Residual anchor-L2 weight for warm_residual MoE.")
    ap.add_argument("--max-train-samples", type=int, default=None, help="Optional cap on streamed/loaded train samples.")
    ap.add_argument("--max-val-samples", type=int, default=None, help="Optional cap on streamed/loaded val samples.")
    ap.add_argument("--backend", choices=["jax"], default="jax", help="Canonical training backend (jax).")
    ap.add_argument("--device", choices=["auto", "cpu", "gpu", "cuda", "tpu"], default="auto", help="JAX device platform.")
    ap.add_argument("--num-devices", type=int, default=0, help="Devices for data-parallel Mesh (0 = all visible).")
    ap.add_argument("--save-fp32-json", action="store_true", help="Always embed FP32 layers in checkpoint.json.")
    ap.add_argument("--strict", action="store_true", help="Fail if any shard or record is skipped.")
    ap.add_argument("--allow-empty", action="store_true", help="Exit 0 with status=skipped on 0 usable samples or missing phase.")
    ap.add_argument("--verify-export", type=Path, default=None, help="Validate an existing AFQW v1 file and exit (no JAX needed).")
    ap.add_argument("--quiet", action="store_true", help="Suppress Markdown summary on stdout.")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        profile = load_camera_profile(args.camera, lens=args.lens, focal_length_mm=args.focal_length_mm)
        if args.verify_export is not None:
            model = load_afqw(args.verify_export)
            if model.camera_id != profile.camera_id:
                raise ContainerError(
                    f"weights camera_id '{model.camera_id}' != --camera '{profile.camera_id}'"
                )
            print(json.dumps({
                "status": "ok",
                "camera_id": model.camera_id,
                "family": str(model.arch.family),
                "quant_mode": str(model.quant_mode),
                "bytes": model.raw_bytes_len,
                "sha256": model.sha256,
                "arch": model.arch.to_dict(),
            }, indent=2, sort_keys=True))
            return 0

        if args.data_dir is None or args.out_dir is None:
            raise ValueError("--data-dir and --out-dir are required unless --verify-export is set")
        if not all(
            math.isfinite(v)
            for v in (
                args.lr, args.min_lr_ratio, args.weight_decay, args.grad_clip,
                args.moe_aux_weight, args.rel_aux_weight, args.student_t_df,
                args.moe_warmup_frac, args.moe_anchor_l2,
            )
        ):
            raise ValueError("all numeric optimization/loss/MoE hyperparameters must be finite")
        if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0.0 or args.weight_decay < 0.0:
            raise ValueError("--epochs >= 1, --batch-size >= 1, --lr > 0, --weight-decay >= 0 required")
        if not (0.0 <= args.min_lr_ratio <= 1.0) or args.grad_clip <= 0.0 or args.moe_aux_weight < 0.0:
            raise ValueError("--min-lr-ratio in [0, 1], --grad-clip > 0, --moe-aux-weight >= 0 required")
        if args.rel_aux_weight < 0.0 or args.student_t_df <= 1.0:
            raise ValueError("--rel-aux-weight >= 0 and --student-t-df > 1 required")
        if not (0.0 <= args.moe_warmup_frac < 1.0) or args.moe_anchor_l2 < 0.0:
            raise ValueError("--moe-warmup-frac in [0, 1) and --moe-anchor-l2 >= 0 required")
        if args.max_train_samples is not None and args.max_train_samples < 1:
            raise ValueError("--max-train-samples must be >= 1")
        if args.max_val_samples is not None and args.max_val_samples < 1:
            raise ValueError("--max-val-samples must be >= 1")

        family = (
            (ModelFamily.SPLIT_PUPIL if profile.has_phase else ModelFamily.DEFOCUS)
            if args.family == "auto"
            else ModelFamily(args.family)
        )
        quant_mode = QuantMode(args.quant)
        arch_kind = ArchKind(args.arch)
        afds_kind = (
            default_afds_kind_for_family(family, profile)
            if args.afds_kind == "auto"
            else str(args.afds_kind)
        )
        json_out = args.json_out or (args.out_dir / "train_report.json")
        md_out = args.md_out or (args.out_dir / "train_report.md")

        if (family == ModelFamily.SPLIT_PUPIL or (arch_kind == ArchKind.PHYSICS_RES and afds_kind == "split_pupil")) and not profile.has_phase:
            msg = (
                f"camera '{profile.camera_id}' has phase_detect.kind='none' (no split-pupil channel); "
                "use --family defocus, scene, moe, or auto (or pass --allow-empty to skip)"
            )
            if args.allow_empty:
                _write_skipped_report(profile, family, quant_mode, args.device, args.seed, msg, {}, json_out, md_out, args.quiet)
                return 0
            raise ValueError(msg)

        if arch_kind == ArchKind.PHYSICS_RES:
            return _run_physics_res_streaming(
                args=args, profile=profile, family=family, quant_mode=quant_mode,
                afds_kind=afds_kind, json_out=json_out, md_out=md_out,
            )

        lk = LossKind(args.loss)
        mi = MoeInitMode(args.moe_init)
        cal_mode = SigmaCalMode(args.sigma_cal)
        depth_pol = DepthPolicy(args.depth_policy)
        arch = size_model_arch(
            profile, family,
            active_params=args.active_params,
            experts=args.experts,
            top_k=args.top_k,
        )
        use_warm = arch.is_moe and arch.num_experts > 1 and mi == MoeInitMode.WARM_RESIDUAL
        if lk != LossKind.LAPLACE or use_warm:
            arch = replace(
                arch,
                loss_kind=str(lk),
                student_t_df=float(args.student_t_df),
                moe_init=str(mi) if use_warm else "cold",
                unit_gate_top1=bool(use_warm and arch.top_k == 1),
            )
        ds = load_shards(
            args.data_dir, profile, family, allow_holdout=False, strict=args.strict,
            afds_kind=afds_kind, max_samples=args.max_train_samples,
        )
        val_samples = list(ds.val)
        skip_counts = dict(ds.skip_counts)
        coverage = dict(ds.valid_mask_coverage)
        warnings = list(ds.warnings)
        checked = ds.obs_leakage_checked
        shards_read = ds.shards_read
        shards_missing = ds.shards_missing

        if args.val_dir is not None:
            vds = load_shards(
                args.val_dir, profile, family,
                allow_holdout=False, strict=args.strict, force_split="val",
                afds_kind=afds_kind, max_samples=args.max_val_samples,
            )
            val_samples.extend(vds.val)
            for k, v in vds.skip_counts.items():
                skip_counts[k] = skip_counts.get(k, 0) + v
            for k, v in vds.valid_mask_coverage.items():
                coverage[k] = coverage.get(k, 0) + v
            warnings.extend(vds.warnings)
            checked += vds.obs_leakage_checked
            shards_read += vds.shards_read
            shards_missing += vds.shards_missing

        if not profile.has_phase:
            warnings.append(
                f"phase channel absent on '{profile.camera_id}' (CDAF-only); trained on LV/CDAF/telemetry only"
            )
        if not ds.train:
            msg = f"0 usable training samples loaded from {args.data_dir} (skips={skip_counts})"
            if args.allow_empty:
                _write_skipped_report(profile, family, quant_mode, args.device, args.seed, msg, skip_counts, json_out, md_out, args.quiet)
                return 0
            raise ValueError(msg)

        examples_per_expert = (
            (len(ds.train) * arch.top_k) / arch.num_experts if arch.is_moe else float(len(ds.train))
        )
        if arch.is_moe and examples_per_expert < MOE_MIN_EXAMPLES_PER_EXPERT:
            warnings.append(
                f"MoE data-per-expert floor warning: {examples_per_expert:.1f} examples/expert "
                f"< {MOE_MIN_EXAMPLES_PER_EXPERT} (experts may underfit vs active-param-matched dense)"
            )

        rt = _import_jax_runtime(args.device, args.num_devices)
        qat_start = (args.epochs // 2) if args.qat_start_epoch < 0 else args.qat_start_epoch
        fp_layers, history, exp_counts, padded_bs = train_jax(
            rt, arch, ds.train,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            min_lr_ratio=args.min_lr_ratio,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            qat_start_epoch=qat_start,
            quant_mode=quant_mode,
            moe_aux_weight=args.moe_aux_weight,
            seed=args.seed,
            depth_policy=depth_pol,
            rel_aux_weight=args.rel_aux_weight,
            loss_kind=lk,
            student_t_df=args.student_t_df,
            moe_init=mi,
            moe_warmup_frac=args.moe_warmup_frac,
            moe_anchor_l2=args.moe_anchor_l2,
        )

        cal = SigmaCalibration(
        mode=SigmaCalMode.NONE,
        loss_kind=str(lk),
        student_t_df=float(args.student_t_df),
        mad_factor=student_t_mad_factor(float(args.student_t_df)) if lk == LossKind.STUDENT_T else 1.0,
    )
        eval_set = val_samples if val_samples else ds.train
        eval_split = "val" if val_samples else "train_fallback"
        if val_samples and cal_mode != SigmaCalMode.NONE:
            val_sel, val_eval = split_val_by_group(val_samples)
            if val_sel and val_eval:
                _, ql_pre = encode_afqw(profile, arch, quant_mode, fp_layers)
                q_pre = {k: v.dequantize() for k, v in ql_pre.items()}
                fit_pool = val_sel
                if depth_pol != DepthPolicy.ALL:
                    met_pool = [
                        s for s in val_sel
                        if s.depth_kind in (int(DepthKind.METRIC_NATIVE), int(DepthKind.TEACHER_METRIC))
                    ]
                    if len(met_pool) >= 8:
                        fit_pool = met_pool
                sel_errs, sel_bs = [], []
                for s in fit_pool:
                    if s.valid_mask & ValidMask.DEFOCUS:
                        yp = forward_reference(arch, q_pre, s.features)[0]
                        ls = max(LOG_SIGMA_MIN, min(LOG_SIGMA_MAX, yp[1]))
                        sel_errs.append(abs(yp[0] - s.defocus_norm) * arch.defocus_scale_um)
                        sel_bs.append(math.exp(ls) * arch.defocus_scale_um)
                cal = fit_sigma_calibration(
                    sel_errs, sel_bs, mode=cal_mode, loss_kind=lk,
                    student_t_df=args.student_t_df, fit_split="val_sel",
                )
                eval_set = val_eval
                eval_split = "val_eval"
            else:
                warnings.append("fewer than 2 val groups; skipping sigma calibration to keep val_eval untouched")

        raw_afqw, qlayers = encode_afqw(profile, arch, quant_mode, fp_layers, calibration=cal)
        weights_path = args.out_dir / "model.afqw"
        atomic_write_bytes(weights_path, raw_afqw)
        weights_sha = hashlib.sha256(raw_afqw).hexdigest()

        reloaded = load_afqw(weights_path)
        if reloaded.sha256 != weights_sha:
            raise ContainerError("reloaded AFQW SHA-256 mismatch")
        q_layers_mem = {k: v.dequantize() for k, v in qlayers.items()}
        q_layers_disk = reloaded.dequantized_layers()

        metrics_fp, fp_preds = evaluate_layers(arch, fp_layers, eval_set)
        metrics_q, q_preds = evaluate_layers(arch, q_layers_mem, eval_set)
        metrics_q_cal, _ = evaluate_layers(arch, q_layers_mem, eval_set, calibration=reloaded.calibration)
        eval_dk1 = [s for s in eval_set if s.depth_kind == int(DepthKind.METRIC_NATIVE)]
        metrics_fp_dk1, _ = evaluate_layers(arch, fp_layers, eval_dk1)
        metrics_q_dk1, _ = evaluate_layers(arch, q_layers_mem, eval_dk1, calibration=reloaded.calibration)
        _, disk_preds = evaluate_layers(arch, q_layers_disk, eval_set[: min(16, len(eval_set))])
        parity_max = max(
            (abs(a - b) for pa, pb in zip(q_preds[: len(disk_preds)], disk_preds) for a, b in zip(pa, pb)),
            default=0.0,
        )
        if parity_max != 0.0:
            raise ContainerError(f"AFQW reload parity check failed: max_abs_diff={parity_max}")

        q_err = compute_quant_error(fp_layers, q_layers_disk, fp_preds, q_preds)
        active_p, total_p = arch.param_counts()
        active_m, total_m = arch.mac_counts()
        ckpt: dict[str, Any] = {
            "schema_version": "af-checkpoint/v1",
            "camera_id": profile.camera_id,
            "lens_id": profile.lens.lens_id,
            "family": str(family),
            "quant_mode": str(quant_mode),
            "backend": "jax",
            "seed": args.seed,
            "arch": arch.to_dict(),
            "input_shape": input_shape_descriptor(profile, family),
            "calibration": cal.to_dict(),
            "weights_sha256": weights_sha,
            "quant_error": q_err,
        }
        if total_p <= MAX_FP32_JSON_PARAMS or args.save_fp32_json:
            ckpt["fp32_layers"] = {
                n: {"w": fp_layers[n].w, "b": fp_layers[n].b} for n in layer_names_for(arch)
            }
        ckpt_path = args.out_dir / "checkpoint.json"
        atomic_write_json(ckpt_path, ckpt)

        tot_slots = max(1, sum(exp_counts))
        rep = {
            "schema_version": SCHEMA_VERSION,
            "status": "ok",
            "camera_id": profile.camera_id,
            "lens_id": profile.lens.lens_id,
            "profile_source": profile.source,
            "cfa_pattern": str(profile.sensor.cfa_pattern),
            "stabilization": str(profile.stabilization),
            "phase_channel_present": profile.has_phase,
            "family": str(family),
            "quant_mode": str(quant_mode),
            "backend": "jax",
            "jax_version": rt.jax_version,
            "device": rt.platform,
            "num_devices": len(rt.devices),
            "sharding": {"mesh_axis": "data", "num_devices": len(rt.devices), "padded_batch_size": padded_bs},
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "min_lr_ratio": args.min_lr_ratio,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
            "qat_start_epoch": qat_start,
            "input_shape": input_shape_descriptor(profile, family),
            "arch": arch.to_dict(),
            "active_params": active_p,
            "total_params": total_p,
            "active_macs": active_m,
            "total_macs": total_m,
            "examples_per_expert": round(examples_per_expert, 2),
            "expert_utilization": [round(c / tot_slots, 4) for c in exp_counts],
            "train_samples": len(ds.train),
            "val_samples": len(val_samples),
            "eval_split": eval_split,
            "shards_read": shards_read,
            "shards_missing": shards_missing,
            "skip_counts": skip_counts,
            "valid_mask_coverage": coverage,
            "obs_leakage_checked": checked,
            "holdout_accessed": False,
            "loss_history": history,
            "depth_policy": str(depth_pol),
            "loss_kind": str(lk),
            "moe_init": str(mi) if arch.is_moe else "dense",
            "calibration": cal.to_dict(),
            "metrics_fp32": metrics_fp,
            "metrics_quant": metrics_q,
            "metrics_quant_cal": metrics_q_cal,
            "metrics_fp32_metric_dk1": metrics_fp_dk1,
            "metrics_quant_cal_metric_dk1": metrics_q_dk1,
            "quant_error": q_err,
            "reload_parity_max_abs_diff": parity_max,
            "weights_path": str(weights_path),
            "checkpoint_path": str(ckpt_path),
            "weights_bytes": len(raw_afqw),
            "weights_sha256": weights_sha,
            "warnings": warnings,
        }
        atomic_write_json(json_out, rep)
        md = format_train_markdown(rep)
        atomic_write_text(md_out, md)
        if not args.quiet:
            print(md, end="")
        return 0
    except OracleLeakageError as exc:
        print(f"error [oracle-leakage]: {exc}", file=sys.stderr)
        return 3
    except (ProfileError, ContainerError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
