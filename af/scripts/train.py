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
from dataclasses import dataclass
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
    AFQW_BIAS_SCALE,
    DEFAULT_SEED,
    I32_MAX_SYM,
    I32_MIN_SYM,
    LOG_SIGMA_MAX,
    LOG_SIGMA_MIN,
    MOE_MIN_EXAMPLES_PER_EXPERT,
    OUT_DIM,
    AfSample,
    CameraProfile,
    ContainerError,
    LinearLayer,
    ModelArch,
    ModelFamily,
    OracleLeakageError,
    ProfileError,
    QuantMode,
    ValidMask,
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
    bits_for_layer,
    encode_afqw,
    forward_reference,
    input_shape_descriptor,
    layer_names_for,
    load_afqw,
    load_camera_profile,
    load_shards,
    size_model_arch,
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


def _pack_dataset_np(np: Any, samples: Sequence[AfSample], in_dim: int) -> dict[str, Any]:
    n = len(samples)
    masks = np.array([int(s.valid_mask) for s in samples], dtype=np.int32)
    return {
        "x": np.array([s.features for s in samples], dtype=np.float32).reshape(n, in_dim),
        "sample_valid": np.ones((n,), dtype=np.float32),
        "m_def": ((masks & int(ValidMask.DEFOCUS)) != 0).astype(np.float32),
        "m_tch": ((masks & int(ValidMask.TEACHER_PRIOR)) != 0).astype(np.float32),
        "m_dep": ((masks & int(ValidMask.DEPTH_METRIC)) != 0).astype(np.float32),
        "m_fg": ((masks & int(ValidMask.FG_MASK)) != 0).astype(np.float32),
        "m_cnf": ((masks & int(ValidMask.CONFIDENCE)) != 0).astype(np.float32),
        "m_box": ((masks & int(ValidMask.SUBJECT_BOX)) != 0).astype(np.float32),
        "t_def": np.array([s.defocus_norm for s in samples], dtype=np.float32),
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
) -> Any:
    """Return a cached `jax.jit` training step for a given topology, quant mode, and device set."""
    cache_key = (is_moe, num_experts, top_k, quant_mode, tuple(rt.devices))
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
        p: Mapping[str, Any], batch: Mapping[str, Any], moe_aux_w: Any, use_qat: bool
    ) -> tuple[Any, Any]:
        sw, sb = maybe_fq(p["stem"], "stem", use_qat)
        h1 = jax.nn.relu(batch["x"] @ sw.T + sb)
        sv = batch["sample_valid"]
        if not is_moe:
            bw, bb = maybe_fq(p["body"], "body", use_qat)
            h2 = jax.nn.relu(h1 @ bw.T + bb)
            aux = jnp.array(0.0, dtype=jnp.float32)
            slot_counts = jnp.array([jnp.sum(sv)], dtype=jnp.float32)
        else:
            rw, rb = maybe_fq(p["router"], "router", use_qat)
            probs = jax.nn.softmax(h1 @ rw.T + rb, axis=-1)
            top_v, top_i = lax.top_k(probs, top_k)
            # Keep Switch-Transformer unnormalized gate at top_k=1 so d(gates)/d(router) != 0.
            gates = (
                top_v
                if top_k == 1
                else top_v / jnp.maximum(jnp.sum(top_v, axis=-1, keepdims=True), 1e-12)
            )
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

        hw, hb = maybe_fq(p["head"], "head", use_qat)
        y = h2 @ hw.T + hb
        ls = jnp.clip(y[:, 1], LOG_SIGMA_MIN, LOG_SIGMA_MAX)

        r_def = jnp.sqrt((y[:, 0] - batch["t_def"]) ** 2 + LAPLACE_EPS)
        l_def = masked_mean(r_def / jnp.exp(ls) + ls, batch["m_def"])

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
        lr_max, lr_min, wd_val, g_clip, _aux_w, step_denom = hparams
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

    @functools.partial(jax.jit, static_argnames=("use_qat",), out_shardings=replicated)
    def train_step(
        p: Any, state: Any, batch: Any, hparams: tuple[Any, ...], use_qat: bool
    ) -> tuple[Any, Any, Any, Any]:
        (loss, counts), grads = jax.value_and_grad(forward_and_loss, has_aux=True)(
            p, batch, hparams[4], use_qat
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
) -> tuple[dict[str, LinearLayer], list[float], list[int], int]:
    """Run deterministic `jax.jit` + `jax.sharding` data-parallel QAT training."""
    jax, jnp, np = rt.jax, rt.jnp, rt.np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    n_dev = len(rt.devices)
    mesh = Mesh(np.asarray(rt.devices), axis_names=("data",))
    replicated = NamedSharding(mesh, P())
    data_sharding = NamedSharding(mesh, P("data"))
    padded_bs = ((batch_size + n_dev - 1) // n_dev) * n_dev
    steps_per_epoch = (len(train_data) + padded_bs - 1) // padded_bs
    total_steps = max(1, epochs * steps_per_epoch)
    min_lr = lr * min_lr_ratio

    root_key = jax.random.key(seed)
    init_key, shuffle_key = jax.random.split(root_key)
    params, decay_mask = _init_params_jax(rt, arch, init_key)
    opt_state = (
        jnp.array(0, dtype=jnp.int32),
        jax.tree.map(jnp.zeros_like, params),
        jax.tree.map(jnp.zeros_like, params),
    )
    params = jax.device_put(params, replicated)
    opt_state = jax.device_put(opt_state, replicated)
    hparams = jax.device_put(
        tuple(
            np.float32(v)
            for v in (lr, min_lr, weight_decay, grad_clip, moe_aux_weight, float(max(total_steps - 1, 1)))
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
    )

    packed = _pack_dataset_np(np, train_data, arch.in_dim)
    n_train = len(train_data)
    history: list[float] = []
    expert_counts = [0] * arch.num_experts

    for ep in range(epochs):
        use_qat = ep >= qat_start_epoch
        shuffle_key, ep_key = jax.random.split(shuffle_key)
        order = np.asarray(jax.random.permutation(ep_key, n_train))
        ep_loss = 0.0
        for b_idx in range(steps_per_epoch):
            sl = order[b_idx * padded_bs : (b_idx + 1) * padded_bs]
            batch_np = _slice_padded_batch(np, packed, sl, padded_bs)
            batch_dev = jax.tree.map(lambda a: jax.device_put(a, data_sharding), batch_np)
            params, opt_state, loss_val, counts_val = train_step(params, opt_state, batch_dev, hparams, use_qat)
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


def evaluate_layers(
    arch: ModelArch,
    layers: Mapping[str, LinearLayer],
    samples: Sequence[AfSample],
) -> tuple[dict[str, Any], list[list[float]]]:
    if not samples:
        return {"n_samples": 0, "loss": None, "defocus_mae_um": None, "defocus_nll": None, "mean_sigma_um": None}, []
    preds = [forward_reference(arch, layers, s.features)[0] for s in samples]
    errs, nlls, sigs = [], [], []
    for y, s in zip(preds, samples):
        if s.valid_mask & ValidMask.DEFOCUS:
            ls = max(LOG_SIGMA_MIN, min(LOG_SIGMA_MAX, y[1]))
            b = math.exp(ls)
            e = abs(y[0] - s.defocus_norm)
            errs.append(e * arch.defocus_scale_um)
            nlls.append(e / b + ls)
            sigs.append(b * arch.defocus_scale_um)
    return {
        "n_samples": len(samples),
        "loss": round(_eval_masked_loss(preds, samples), 6),
        "defocus_mae_um": round(sum(errs) / len(errs), 4) if errs else None,
        "defocus_nll": round(sum(nlls) / len(nlls), 6) if nlls else None,
        "mean_sigma_um": round(sum(sigs) / len(sigs), 4) if sigs else None,
    }, preds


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
            for v in (args.lr, args.min_lr_ratio, args.weight_decay, args.grad_clip, args.moe_aux_weight)
        ):
            raise ValueError("--lr, --min-lr-ratio, --weight-decay, --grad-clip, --moe-aux-weight must be finite")
        if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0.0 or args.weight_decay < 0.0:
            raise ValueError("--epochs >= 1, --batch-size >= 1, --lr > 0, --weight-decay >= 0 required")
        if not (0.0 <= args.min_lr_ratio <= 1.0) or args.grad_clip <= 0.0 or args.moe_aux_weight < 0.0:
            raise ValueError("--min-lr-ratio in [0, 1], --grad-clip > 0, --moe-aux-weight >= 0 required")

        family = (
            (ModelFamily.SPLIT_PUPIL if profile.has_phase else ModelFamily.DEFOCUS)
            if args.family == "auto"
            else ModelFamily(args.family)
        )
        quant_mode = QuantMode(args.quant)
        json_out = args.json_out or (args.out_dir / "train_report.json")
        md_out = args.md_out or (args.out_dir / "train_report.md")

        if family == ModelFamily.SPLIT_PUPIL and not profile.has_phase:
            msg = (
                f"camera '{profile.camera_id}' has phase_detect.kind='none' (no split-pupil channel); "
                "use --family defocus, scene, moe, or auto (or pass --allow-empty to skip)"
            )
            if args.allow_empty:
                _write_skipped_report(profile, family, quant_mode, args.device, args.seed, msg, {}, json_out, md_out, args.quiet)
                return 0
            raise ValueError(msg)

        arch = size_model_arch(
            profile, family,
            active_params=args.active_params,
            experts=args.experts,
            top_k=args.top_k,
        )
        ds = load_shards(args.data_dir, profile, family, allow_holdout=False, strict=args.strict)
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
        )

        raw_afqw, qlayers = encode_afqw(profile, arch, quant_mode, fp_layers)
        weights_path = args.out_dir / "model.afqw"
        atomic_write_bytes(weights_path, raw_afqw)
        weights_sha = hashlib.sha256(raw_afqw).hexdigest()

        reloaded = load_afqw(weights_path)
        if reloaded.sha256 != weights_sha:
            raise ContainerError("reloaded AFQW SHA-256 mismatch")
        q_layers_mem = {k: v.dequantize() for k, v in qlayers.items()}
        q_layers_disk = reloaded.dequantized_layers()

        eval_set = val_samples if val_samples else ds.train
        eval_split = "val" if val_samples else "train_fallback"
        metrics_fp, fp_preds = evaluate_layers(arch, fp_layers, eval_set)
        metrics_q, q_preds = evaluate_layers(arch, q_layers_mem, eval_set)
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
            "metrics_fp32": metrics_fp,
            "metrics_quant": metrics_q,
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
