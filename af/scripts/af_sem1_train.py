#!/usr/bin/env python3
"""Pure-JAX low-RSS trainer & zero-ML baseline runner for AF-SEM-1.

Supports ``cross_zone_rel``, ``scene_abs_2d``, ``sem_target_2d``,
``sem_tabular_h4``, and ``dark_lowtex_2d`` across ``32K..4.5M`` dense and
warm-start ``K=4,8`` sparse MoE (up to ``~12M``) with INT8 fake-quant QAT,
strict ``val_sel`` calibration -> 1-shot ``val_eval``, exact ``a7_strict_64b``
billing, and ``AFQW v1`` export.

Uses ``os.pread`` streaming from optional uncompressed ``*.img.npy`` sidecars
so ``N=131,072`` spatial caches stay well under ``~1.5 GiB`` ``VmRSS`` per job.
Pure JAX/NumPy only; never modifies any ``THRESH_*`` gate constant.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))


class PreadImageArray:
    """Low-RSS random-row reader over an uncompressed C-contiguous ``.npy`` file."""

    def __init__(self, path: str | Path, np: Any) -> None:
        import af_common as ac

        self.path = Path(path)
        ac.assert_not_holdout_path(self.path)
        self._np = np
        with self.path.open("rb") as fh:
            ver = np.lib.format.read_magic(fh)
            if ver == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(fh)
            elif ver == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(fh)
            else:
                shape, fortran, dtype = np.lib.format._read_array_header(fh, ver)  # noqa: SLF001
            self._offset = fh.tell()
        if fortran or len(shape) < 2 or dtype != np.dtype("uint8"):
            raise ValueError(f"{self.path}: expected C-contiguous uint8 >=2D .npy, got {shape} {dtype} F={fortran}")
        self.shape: tuple[int, ...] = tuple(int(d) for d in shape)
        self.dtype = dtype
        self._row_bytes = int(math.prod(self.shape[1:]))
        expected = self._offset + self.shape[0] * self._row_bytes
        actual = self.path.stat().st_size
        if actual != expected:
            raise ValueError(f"{self.path}: size mismatch (expected {expected}, got {actual})")
        self._fd = os.open(self.path, os.O_RDONLY)

    def close(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def take_into(self, idx: Any, out: Any) -> Any:
        """Read rows ``idx`` into pre-allocated C-contiguous uint8 ``out``."""
        rb = self._row_bytes
        off0 = self._offset
        fd = self._fd
        mv = memoryview(out).cast("B")
        for i, ri in enumerate(idx.tolist()):
            pos = off0 + int(ri) * rb
            dst = i * rb
            chunk = os.pread(fd, rb, pos)
            if len(chunk) != rb:
                raise IOError(f"short pread on {self.path} row {ri}: {len(chunk)} != {rb}")
            mv[dst : dst + rb] = chunk
        return out

    def take(self, idx: Any) -> Any:
        arr = self._np.asarray(idx, dtype=self._np.int64).ravel()
        out = self._np.empty((int(arr.size), *self.shape[1:]), dtype=self.dtype)
        return self.take_into(arr, out)


def _alloc_aligned_u8(np: Any, shape: tuple[int, ...]) -> Any:
    nb = int(math.prod(shape))
    raw = np.empty(nb + 64, dtype=np.uint8)
    off = (-int(raw.__array_interface__["data"][0])) % 64
    return raw[off : off + nb].reshape(shape)


def load_sem_cache(
    path: str | Path, *, expected_split_prefix: str, np: Any,
    img_npy: str | Path | None = None, need_img: bool = True,
) -> tuple[dict[str, Any], Any | None]:
    """Load an AF-SEM-1 ``.npz`` metadata/feature cache plus optional ``img.npy``."""
    import af_common as ac

    p = Path(path)
    ac.assert_not_holdout_path(p)
    with np.load(p, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files if need_img or k != "img"}
    sp = str(d.get("meta_split", ""))
    ac.assert_not_holdout_path(p, split=sp)
    if expected_split_prefix and expected_split_prefix not in sp:
        raise ValueError(f"cache {p} has split {sp!r}, expected prefix {expected_split_prefix!r}")
    img_src: Any | None = None
    if need_img:
        if img_npy is not None:
            img_src = PreadImageArray(img_npy, np)
        elif "img" in d:
            img_src = d.pop("img")
        else:
            side = Path(str(p) + ".img.npy")
            if side.is_file():
                img_src = PreadImageArray(side, np)
            else:
                raise ValueError(f"cache {p} has no 'img' array and no sidecar {side}")
        if img_src.shape[0] != d["x"].shape[0]:
            raise ValueError(f"img rows {img_src.shape[0]} != x rows {d['x'].shape[0]}")
    else:
        d.pop("img", None)
    return d, img_src


def _slice_buf(buf: Mapping[str, Any], idx: Any) -> dict[str, Any]:
    n = int(buf["x"].shape[0])
    out: dict[str, Any] = {}
    for k, v in buf.items():
        if k.startswith("meta_"):
            out[k] = v
        elif hasattr(v, "shape") and len(v.shape) >= 1 and v.shape[0] == n:
            out[k] = v[idx]
    return out


def _take_img(img_src: Any, idx: Any, out: Any | None = None) -> Any:
    if isinstance(img_src, PreadImageArray):
        return img_src.take_into(idx, out) if out is not None else img_src.take(idx)
    if out is not None:
        out[:] = img_src[idx]
        return out
    return img_src[idx]


def _tabular_dims(in_dim: int, target_active: int, out_dim: int) -> dict[str, Any]:
    hr = out_dim + 1
    b = float(in_dim + hr + 3)
    h = max(16, int(round((-b + math.sqrt(max(1.0, b * b + 8.0 * target_active))) / 4.0)))
    fixed = h * in_dim + h + hr * h + hr + h
    d_ff = max(16, int(round((target_active - fixed) / max(1, 2 * h + 1))))
    act_p = fixed + d_ff * (2 * h + 1)
    act_m = h * in_dim + 2 * h * d_ff + hr * h
    return {
        "kind": "sem_tabular_h4",
        "feature_mode": "tabular",
        "in_dim": in_dim,
        "hidden": h,
        "d_ff": d_ff,
        "out_dim": out_dim,
        "num_experts": 1,
        "top_k": 1,
        "base_c": 0,
        "enc_params": 0,
        "enc_macs": 0,
        "active_params": act_p,
        "total_params": act_p,
        "active_macs": act_m,
        "total_macs": act_m,
    }


def _init_tabular_jax(jax: Any, jnp: Any, dims: Mapping[str, Any], key: Any) -> tuple[dict[str, Any], dict[str, bool]]:
    in_d, h, d_ff, od = dims["in_dim"], dims["hidden"], dims["d_ff"], dims["out_dim"]
    k1, k2, k3 = jax.random.split(key, 3)

    def _gl(k: Any, r: int, c: int) -> Any:
        lim = math.sqrt(6.0 / (r + c))
        return jax.random.uniform(k, (r, c), dtype=jnp.float32, minval=-lim, maxval=lim)

    p = {
        "stem_w": _gl(k1, h, in_d), "stem_b": jnp.zeros((h,), jnp.float32),
        "fc1_w": _gl(k2, d_ff, h), "fc1_b": jnp.zeros((d_ff,), jnp.float32),
        "fc2_w": _gl(k3, h, d_ff), "fc2_b": jnp.zeros((h,), jnp.float32),
        "head_w": jnp.zeros((od + 1, h), jnp.float32), "head_b": jnp.zeros((od + 1,), jnp.float32),
    }
    dec = {k: k.endswith("_w") for k in p}
    return p, dec


def _forward_tabular_jax(
    jax: Any, jnp: Any, p: Mapping[str, Any], xb: Any, am: Any, al: Any,
    out_dim: int, use_qat: bool, fq_w: Any, fq_b: Any,
) -> tuple[Any, Any, Any]:
    import af_common as ac

    qw = (lambda w: fq_w(w, 127.0)) if use_qat else (lambda w: w)
    qb = fq_b if use_qat else (lambda b: b)
    h1 = jax.nn.relu(xb @ qw(p["stem_w"]).T + qb(p["stem_b"]))
    mid = jax.nn.relu(h1 @ qw(p["fc1_w"]).T + qb(p["fc1_b"]))
    h2 = h1 + (mid @ qw(p["fc2_w"]).T + qb(p["fc2_b"]))
    raw = h2 @ qw(p["head_w"]).T + qb(p["head_b"])
    mu = am * (1.0 - jnp.tanh(raw[:, out_dim])) + raw[:, 0]
    ls = jnp.clip(al + raw[:, 1], ac.LOG_SIGMA_MIN, ac.LOG_SIGMA_MAX)
    out = jnp.concatenate([mu[:, None], ls[:, None], raw[:, 2:out_dim]], axis=-1)
    return out, jnp.float32(0.0), jnp.zeros((xb.shape[0], 1), dtype=jnp.int32)


def _tile_ce_jax(jnp: Any, logits_flat: Any, cls16: Any, valid16: Any, row_w: Any) -> Any:
    lg = logits_flat.reshape(logits_flat.shape[0], 16, 3)
    lm = jnp.max(lg, axis=-1, keepdims=True)
    lse = lm[..., 0] + jnp.log(jnp.sum(jnp.exp(lg - lm), axis=-1) + 1e-12)
    yc = jnp.clip(cls16, 0, 2)
    picked = jnp.take_along_axis(lg, yc[..., None], axis=-1)[..., 0]
    ce = lse - picked
    w = valid16.astype(jnp.float32) * row_w[:, None]
    ws = jnp.sum(w)
    return jnp.where(ws > 0.0, jnp.sum(ce * w) / jnp.maximum(ws, 1.0), jnp.float32(0.0))


def _bce_logits_jax(jnp: Any, logits: Any, targets: Any, w: Any) -> Any:
    # Numerically stable max(x, 0) - x*z + log1p(exp(-|x|)).
    loss = jnp.maximum(logits, 0.0) - logits * targets + jnp.log1p(jnp.exp(-jnp.abs(logits)))
    ws = jnp.sum(w)
    return jnp.where(ws > 0.0, jnp.sum(loss * w) / jnp.maximum(ws, 1.0), jnp.float32(0.0))


def _student_t_or_laplace_nll_np(
    np: Any, mu_um: Any, b_um: Any, y_um: Any, scale: float, lk: Any, df: float,
) -> float:
    import af_common as ac
    import train as af_train

    d = (np.asarray(mu_um, dtype=np.float64) - np.asarray(y_um, dtype=np.float64)) / scale
    bn = np.maximum(np.asarray(b_um, dtype=np.float64) / scale, 1e-6)
    if lk == ac.LossKind.LAPLACE:
        return float(np.mean(np.sqrt(d * d + af_train.LAPLACE_EPS) / bn + np.log(bn)))
    mad_f = ac.student_t_mad_factor(df)
    log_c = ac.student_t_log_norm(df)
    s = bn / mad_f
    return float(np.mean(log_c + np.log(s) + 0.5 * (df + 1.0) * np.log1p((d * d) / (df * s * s + 1e-12))))


def _tile_ce_np(np: Any, logits_flat: Any, cls16: Any, valid16: Any) -> float:
    lg = np.asarray(logits_flat, dtype=np.float64).reshape(-1, 3)
    v = (np.asarray(valid16, dtype=np.int32) > 0).ravel()
    if not np.any(v):
        return 0.0
    lg = lg[v]
    y = np.clip(np.asarray(cls16, dtype=np.int64).ravel()[v], 0, 2)
    lm = np.max(lg, axis=-1, keepdims=True)
    lse = lm[:, 0] + np.log(np.sum(np.exp(lg - lm), axis=-1) + 1e-12)
    return float(np.mean(lse - lg[np.arange(y.size), y]))


def _fl_def_um_for_profile(profile: Any, coc_fl_um: float | None = None) -> float:
    import motivate_training as mt

    _, coc_fl = mt._camera_coc_thresholds(profile, None, coc_fl_um)  # noqa: SLF001
    return float(coc_fl) * float(profile.lens.min_f_number)


def _split_val_cache(
    np: Any, va: Mapping[str, Any], *, mode: str, seed: int,
    dedup_indexes: Sequence[str | Path] | None = None,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    import af_sem1 as as1

    sgh = va.get("subgroup_hash")
    sgr = va.get("subgroup_granularity")
    ford = va.get("frame_order")
    if dedup_indexes:
        lut = as1.derive_subgroups_from_dedup_index(dedup_indexes, split_filter="corpus_val")
        sgh, sgr, ford, _ = as1.attach_subgroups_np(np, va["sample_hash"], va["group_hash"], lut)
    vsr = as1.split_val_sel_eval(
        np, va["group_hash"], mode=mode,
        source_stratum=va.get("source_stratum"), sample_hash=va.get("sample_hash"),
        subgroup_hash=sgh, subgroup_granularity=sgr, frame_order=ford,
        depth_kind=va.get("depth_kind"), seed=seed,
    )
    return np.flatnonzero(vsr.sel_mask), np.flatnonzero(vsr.ev_mask), vsr.eff_group_hash, vsr.audit


def _fit_and_apply_cal(
    np: Any, mu_s: Any, b_s: Any, y_s: Any, b_e: Any,
    *, cal_mode: Any, lk: Any, df: float,
) -> tuple[Any, Any, Any]:
    import af_common as ac

    err_s = np.abs(np.asarray(mu_s, dtype=np.float64) - np.asarray(y_s, dtype=np.float64))
    cal = ac.fit_sigma_calibration(
        err_s.tolist(), np.asarray(b_s, dtype=np.float64).tolist(),
        mode=cal_mode, loss_kind=lk, student_t_df=df, fit_split="val_sel",
    )
    cal_t = (
        cal if cal_mode == ac.SigmaCalMode.TEMP
        else ac.fit_sigma_calibration(
            err_s.tolist(), np.asarray(b_s, dtype=np.float64).tolist(),
            mode=ac.SigmaCalMode.TEMP, loss_kind=lk, student_t_df=df, fit_split="val_sel",
        )
    )
    return cal, cal_t, cal.apply_np(np, np.asarray(b_e, dtype=np.float32))


def train_sem_run(
    *,
    profile: Any,
    regime: str,
    tr_full: Mapping[str, Any],
    tr_img: Any | None,
    va_full: Mapping[str, Any],
    va_img: Any | None,
    target_active: int,
    num_experts: int = 1,
    quant: str = "int8",
    moe_init: str = "warm_residual",
    moe_warmup_frac: float = 0.5,
    moe_anchor_l2: float = 1e-2,
    moe_aux_weight: float = 0.01,
    base_c_override: int | None = None,
    n_train: int | None = None,
    steps: int | None = None,
    step_scale: float = 1.0,
    batch_size: int = 128,
    micro_steps: int = 16,
    seed: int = 20_261_225,
    val_split_mode: str = "stratified_source",
    val_dedup_indexes: Sequence[str | Path] | None = None,
    defocus_scale_um: float = 210.0,
    loss_kind: str = "student_t",
    student_t_df: float = 4.0,
    sigma_cal: str = "isotonic",
    debias_mode: str = "none",
    debias_max_weight: float = 6.0,
    dark_weight: float = 1.0,
    early_stop_slice: str = "all",
    tile_ce_weight: float = 1.0,
    rel_loss_weight: float = 0.35,
    same_bce_weight: float = 0.50,
    weight_decay: float = 1e-2,
    anchor_mode: str = "expected_travel",
    n_boot: int = 400,
    run_id: str | None = None,
    export_afqw_dir: str | Path | None = None,
    save_preds_path: str | Path | None = None,
    extra_val: tuple[str, Mapping[str, Any], Any | None] | None = None,
    extra_vals: Sequence[tuple[str, Mapping[str, Any], Any | None]] | None = None,
) -> dict[str, Any]:
    """Train one AF-SEM-1 model with strict ``val_sel`` cal -> 1-shot ``val_eval``."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    import af_common as ac
    import af_gate4 as ag4
    import af_sem1 as as1
    import motivate_training as mt
    import train as af_train

    t0 = time.perf_counter()
    reg = as1.SemRegime(regime)
    is_cz = reg == as1.SemRegime.CROSS_ZONE_REL
    is_abs = reg == as1.SemRegime.SCENE_ABS_2D
    is_sem = reg == as1.SemRegime.SEM_TARGET_2D
    is_tab = reg == as1.SemRegime.SEM_TABULAR_H4
    is_dark = reg == as1.SemRegime.DARK_LOWTEX_2D
    use_img = not is_tab
    if use_img and (tr_img is None or va_img is None):
        raise ValueError(f"regime {reg} requires spatial image arrays")
    if quant not in ("fp32", "int8"):
        raise ValueError(f"unsupported quant {quant!r}")
    if is_tab and num_experts != 1:
        raise ValueError("sem_tabular_h4 supports num_experts=1 only")

    # Fail-closed train/val raw group_hash disjointness check.
    tr_gh_u = np.unique(np.asarray(tr_full["group_hash"], dtype=np.uint64))
    va_gh_u = np.unique(np.asarray(va_full["group_hash"], dtype=np.uint64))
    tv_ov = int(np.intersect1d(tr_gh_u, va_gh_u).size)
    if tv_ov > 0:
        raise ValueError(f"detected {tv_ov} overlapping group_hash entries between train and val")

    sel_idx, ev_idx, eff_va_gh, split_audit = _split_val_cache(
        np, va_full, mode=val_split_mode, seed=seed, dedup_indexes=val_dedup_indexes,
    )
    va_sel = _slice_buf(va_full, sel_idx)
    va_ev = _slice_buf(va_full, ev_idx)
    gh_ev = eff_va_gh[ev_idx]

    n_pool = int(tr_full["x"].shape[0])
    perm = np.random.default_rng(seed).permutation(n_pool)
    n_tr = n_pool if n_train is None else int(n_train)
    if n_tr <= 0 or n_tr > n_pool:
        raise ValueError(f"n_train={n_tr} out of range (1..{n_pool})")
    tr_rows = perm[:n_tr].astype(np.int64)
    tr = _slice_buf(tr_full, tr_rows)

    def _feat_view(buf: Mapping[str, Any]) -> tuple[Any, Any, Any, Any]:
        x = np.asarray(buf["x"], dtype=np.float32)
        c = np.asarray(buf["cond"], dtype=np.float32)
        if is_abs:
            # Strictly strip all inner-anchor / phase columns for single-box control.
            adim = int(buf["meta_x_abs_dim"])
            x = x[:, :adim]
            c = c[:, :8]
        if is_cz:
            am = np.zeros((x.shape[0],), dtype=np.float32)
            asg = np.full((x.shape[0],), 120.0, dtype=np.float32)
        elif "anchor_mu_um" in buf:
            am = np.asarray(buf["anchor_mu_um"], dtype=np.float32)
            asg = np.asarray(buf["anchor_sig_um"], dtype=np.float32)
        else:
            am = np.asarray(buf["park_mu_um"], dtype=np.float32)
            asg = np.asarray(buf["park_sig_um"], dtype=np.float32)
        return x, c, am, asg

    x_tr, c_tr, am_tr, as_tr = _feat_view(tr)
    x_sel, c_sel, am_sel, as_sel = _feat_view(va_sel)
    x_ev, c_ev, am_ev, as_ev = _feat_view(va_ev)

    # Standardize strictly on the training subset.
    f_mean = x_tr.mean(axis=0, keepdims=True)
    f_std = np.maximum(x_tr.std(axis=0, keepdims=True), 1e-4)
    x_tr_n = np.clip((x_tr - f_mean) / f_std, -10.0, 10.0).astype(np.float32)
    x_sel_n = np.clip((x_sel - f_mean) / f_std, -10.0, 10.0).astype(np.float32)
    x_ev_n = np.clip((x_ev - f_mean) / f_std, -10.0, 10.0).astype(np.float32)

    sc = float(defocus_scale_um)
    fl_def_um = _fl_def_um_for_profile(profile)
    lk = ac.LossKind(loss_kind)
    cal_mode = ac.SigmaCalMode(sigma_cal)
    df = float(student_t_df)

    def _anc_norm(am: Any, asg: Any) -> tuple[Any, Any]:
        return (
            (am / sc).astype(np.float32),
            np.clip(np.log(np.maximum(asg, 1e-3) / sc), ac.LOG_SIGMA_MIN, ac.LOG_SIGMA_MAX).astype(np.float32),
        )

    am_tr_n, al_tr_n = _anc_norm(am_tr, as_tr)
    am_sel_n, al_sel_n = _anc_norm(am_sel, as_sel)
    am_ev_n, al_ev_n = _anc_norm(am_ev, as_ev)

    y_tr_n = (np.asarray(tr["y_um"], dtype=np.float32) / sc).astype(np.float32)
    y_sel_um = np.asarray(va_sel["y_um"], dtype=np.float32)
    y_ev_um = np.asarray(va_ev["y_um"], dtype=np.float32)
    dk_tr = np.asarray(tr["depth_kind"], dtype=np.int32)
    dk_sel = np.asarray(va_sel["depth_kind"], dtype=np.int32)
    m_met = np.isin(dk_tr, [int(ac.DepthKind.METRIC_NATIVE), int(ac.DepthKind.TEACHER_METRIC)]).astype(np.float32)
    if float(m_met.sum()) < 1.0:
        raise ValueError("0 metric training rows")
    row_w = np.ones((n_tr,), dtype=np.float32)
    debias_info: dict[str, Any] | None = None
    if debias_mode != "none":
        dspec = ag4.fit_debias_weights(
            np, mode=debias_mode,
            source_stratum=tr.get("source_stratum"), depth_m=tr.get("subj_depth_m"),
            metric_mask=(m_met > 0.5), profile=profile,
            w_max=debias_max_weight, fit_split="corpus_train",
        )
        row_w *= ag4.apply_debias_weights(
            np, dspec, source_stratum=tr.get("source_stratum"), depth_m=tr.get("subj_depth_m"),
            metric_mask=(m_met > 0.5), n_rows=n_tr,
        ).astype(np.float32)
        debias_info = dspec.to_dict()
    if is_dark and dark_weight != 1.0:
        p25_tr = float(np.percentile(tr["roi_log_grad"], 25.0))
        is_dl = (np.asarray(tr["ev"]) <= -2.0) | (np.asarray(tr["roi_log_grad"]) <= p25_tr)
        row_w *= np.where(is_dl, float(dark_weight), 1.0).astype(np.float32)
    row_w = (row_w / max(float(np.mean(row_w[m_met > 0.5])), 1e-6)).astype(np.float32)
    w_met = (m_met * row_w).astype(np.float32)
    w_tile = row_w if (is_sem or is_tab) else w_met
    active_local = np.flatnonzero((w_tile > 0.0) if (is_sem or is_tab) else (m_met > 0.5)).astype(np.int64)

    # Model sizing, init, & exact a7_strict_64b cost.
    key = jax.random.key(seed)
    fq_w, fq_b = af_train.make_ste_quantizers(jax, jnp)
    mi = ac.MoeInitMode(moe_init) if num_experts > 1 else ac.MoeInitMode.COLD
    use_warm = (not is_tab) and num_experts > 1 and mi == ac.MoeInitMode.WARM_RESIDUAL
    unit_gate = bool(use_warm)

    if is_tab:
        dims = _tabular_dims(int(x_tr_n.shape[1]), target_active, as1.SEM_TARGET_OUT_DIM)
        params, decay_mask = _init_tabular_jax(jax, jnp, dims, key)
        a7_cost = as1.estimate_tabular_a7_strict_cost(
            profile, in_dim=dims["in_dim"], hidden=dims["hidden"],
            d_ff=dims["d_ff"], out_dim=dims["out_dim"], quant_mode="int8",
        )
        kind = "sem_tabular_h4"

        def _fwd(p: Any, xb: Any, _ib: Any, _cb: Any, am: Any, al: Any, uq: bool, _dw: bool) -> Any:
            return _forward_tabular_jax(jax, jnp, p, xb, am, al, as1.SEM_TARGET_OUT_DIM, uq, fq_w, fq_b)
    else:
        kind = "cross_zone_rel" if is_cz else ("sem_target_2d" if is_sem else "scenenet")
        out_dim = as1.CROSS_ZONE_OUT_DIM if is_cz else (as1.SEM_TARGET_OUT_DIM if is_sem else 2)
        sp_shape = tuple(int(d) for d in tr_img.shape[1:])
        dims = ac.physics_res_dims(
            kind, int(x_tr_n.shape[1]), sp_shape, target_active,
            num_experts=num_experts, top_k=1, out_dim=out_dim,
            cond_dim=int(c_tr.shape[1]), feature_mode=ac.FeatureMode.SPATIAL2D,
            base_c_override=base_c_override,
        )
        params, decay_mask = af_train.init_physics_res_params_jax(jax, jnp, dims, key)
        a7_cost = ag4.estimate_a7_strict_cost(profile, dims, quant_mode="int8")

        def _fwd(p: Any, xb: Any, ib: Any, cb: Any, am: Any, al: Any, uq: bool, dw: bool) -> Any:
            return af_train.forward_physics_res_jax(
                jax, jnp, jax.lax, p, dims, xb, ib, cb, am, al,
                use_qat=uq, quant_mode=ac.QuantMode.INT8, fq_w=fq_w, fq_b=fq_b,
                moe_aux_weight=moe_aux_weight, dense_warmup=dw, unit_gate_top1=unit_gate,
            )

    k_exp = int(dims["num_experts"])
    rid = run_id or f"{reg.value}_N{n_tr}_P{target_active}_K{k_exp}_{quant}_s{seed}"
    raw_steps = (
        int(steps) if steps is not None
        else mt.default_steps_for_n(n_tr, arch="mlp" if is_tab else "physics_res", step_scale=step_scale)
    )
    n_chunks = 16
    chunk_steps = max(1, raw_steps // n_chunks)
    ms = max(1, min(int(micro_steps), chunk_steps))
    while chunk_steps % ms != 0 and ms > 1:
        ms -= 1
    total_steps = chunk_steps * n_chunks
    qat_start = (total_steps // 2) if quant == "int8" else (total_steps + 1)
    if use_warm and moe_warmup_frac > 0.0:
        wm_c = max(1, min(n_chunks - 2, int(round(n_chunks * moe_warmup_frac))))
        if quant == "int8":
            wm_c = min(wm_c, n_chunks // 2)
        moe_warmup_steps = wm_c * chunk_steps
    else:
        moe_warmup_steps = 0

    base_lr = 2.0e-3 * ((32000.0 / max(4000.0, float(dims["active_params"]))) ** 0.20)
    warmup = max(20, total_steps // 20)
    min_lr_ratio = 0.05
    eff_anc_l2 = float(moe_anchor_l2) if use_warm else 0.0
    moe_anchor: dict[str, Any] = (
        {
            "e1w": jnp.zeros_like(params["e1_w"][0]), "e1b": jnp.zeros_like(params["e1_b"][0]),
            "e2w": jnp.zeros_like(params["e2_w"][0]), "e2b": jnp.zeros_like(params["e2_b"][0]),
        }
        if (k_exp > 1 and "e1_w" in params) else {}
    )

    # Pre-pack regime-specific training arrays in normalized units (tiny RAM).
    if is_cz:
        cz_sh_n = (np.asarray(tr["anc_shift_um"], dtype=np.float32) / sc)
        cz_sg_n = (np.maximum(np.asarray(tr["anc_sig_um"], dtype=np.float32), 1.0) / sc)
        cz_val = (np.asarray(tr["anc_valid"], dtype=np.float32) > 0.5).astype(np.float32)
        cz_pm_n = (np.asarray(tr["park_mu_um"], dtype=np.float32) / sc)
        cz_ps_n = (np.maximum(np.asarray(tr["park_sig_um"], dtype=np.float32), 1.0) / sc)
        gta = np.asarray(tr["gt_anchors"], dtype=np.float32)
        cz_gt_n = gta[:, :, 0] / sc
        cz_gt_ok = (gta[:, :, 1] > 0.5).astype(np.float32)
        cz_same = (np.abs(np.asarray(tr["y_um"], dtype=np.float32) - gta[:, 0, 0]) <= as1.SAME_SURFACE_TOL_UM).astype(np.float32)
        # Pack (N, 23): sh(4), sg(4), val(4), pm(1), ps(1), gt_def(4), gt_ok(4), same(1)
        aux_tr = np.concatenate([
            cz_sh_n, cz_sg_n, cz_val, cz_pm_n[:, None], cz_ps_n[:, None],
            cz_gt_n, cz_gt_ok, cz_same[:, None],
        ], axis=1).astype(np.float32)
        aux_i_tr = np.zeros((n_tr, 1), dtype=np.int32)
    elif is_sem or is_tab:
        aux_tr = np.asarray(tr["tile_valid16"], dtype=np.float32)
        aux_i_tr = np.asarray(tr["tile_cls16"], dtype=np.int32)
    else:
        aux_tr = np.zeros((n_tr, 1), dtype=np.float32)
        aux_i_tr = np.zeros((n_tr, 1), dtype=np.int32)

    def _make_micro_fn(use_qat: bool, dense_warmup: bool) -> Any:
        def _loss(
            p: Any, xb: Any, ib: Any, cb: Any, am: Any, al: Any,
            yb: Any, wm: Any, wt: Any, af: Any, ai: Any, anc: Mapping[str, Any],
        ) -> tuple[Any, Any]:
            out, m_aux, _ = _fwd(p, xb, ib, cb, am, al, use_qat, dense_warmup)
            if is_cz:
                fu = as1.fuse_cross_zone_jax(
                    jax, jnp, out, af[:, 0:4], af[:, 4:8], af[:, 8:12], af[:, 12], af[:, 13],
                )
                ls_f = jnp.clip(jnp.log(jnp.maximum(fu["sig_norm"], 1e-6)), ac.LOG_SIGMA_MIN, ac.LOG_SIGMA_MAX)
                nll_v = af_train.heteroscedastic_nll_jax(jnp, fu["mu_norm"], ls_f, yb, loss_kind=lk, student_t_df=df)
                ws = jnp.sum(wm)
                nll = jnp.where(ws > 0.0, jnp.sum(nll_v * wm) / jnp.maximum(ws, 1.0), jnp.float32(0.0))
                # Pure geometric relative-depth supervision against selected inner anchor GT.
                al_sg = jax.lax.stop_gradient(fu["alpha"]) * af[:, 18:22]
                al_s = jnp.sum(al_sg, axis=-1)
                z_rt = jnp.sum(al_sg * af[:, 14:18], axis=-1) / jnp.maximum(al_s, 1e-6)
                ls_r = jnp.clip(out[:, 1], ac.LOG_SIGMA_MIN, ac.LOG_SIGMA_MAX)
                rn_v = af_train.heteroscedastic_nll_jax(jnp, fu["dz_norm"], ls_r, yb - z_rt, loss_kind=lk, student_t_df=df)
                rw = wm * (al_s > 0.5).astype(jnp.float32)
                rws = jnp.sum(rw)
                l_rel = jnp.where(rws > 0.0, jnp.sum(rn_v * rw) / jnp.maximum(rws, 1.0), jnp.float32(0.0))
                l_same = _bce_logits_jax(jnp, fu["same_logit"], af[:, 22], wm * af[:, 18])
                tot = nll + jnp.float32(rel_loss_weight) * l_rel + jnp.float32(same_bce_weight) * l_same + m_aux
            else:
                ls = jnp.clip(out[:, 1], ac.LOG_SIGMA_MIN, ac.LOG_SIGMA_MAX)
                nll_v = af_train.heteroscedastic_nll_jax(jnp, out[:, 0], ls, yb, loss_kind=lk, student_t_df=df)
                ws = jnp.sum(wm)
                nll = jnp.where(ws > 0.0, jnp.sum(nll_v * wm) / jnp.maximum(ws, 1.0), jnp.float32(0.0))
                tot = nll + m_aux
                if is_sem or is_tab:
                    tot = tot + jnp.float32(tile_ce_weight) * _tile_ce_jax(jnp, out[:, 2:], ai, af, wt)
            if use_warm and not dense_warmup and eff_anc_l2 > 0.0:
                tot = tot + af_train.moe_anchor_l2_jax(
                    jnp, p["e1_w"], p["e1_b"], p["e2_w"], p["e2_b"], anc, jnp.float32(eff_anc_l2),
                )
            return tot, nll

        vg = jax.value_and_grad(_loss, has_aux=True)

        @jax.jit
        def _run_micro(p: Any, m: Any, v: Any, step0: Any, anc: Any, mb: Any) -> Any:
            mx, mi_b, mc_b, mam, mal, my, mwm, mwt, maf, mai = mb

            def _body(i: Any, carry: Any) -> Any:
                pc, mc, vc, acc = carry
                st = step0 + i
                (_, nll), grads = vg(
                    pc, mx[i], mi_b[i] if use_img else mi_b, mc_b[i],
                    mam[i], mal[i], my[i], mwm[i], mwt[i], maf[i], mai[i], anc,
                )
                gn = jnp.sqrt(sum(jnp.sum(g * g) for g in jax.tree_util.tree_leaves(grads)) + 1e-12)
                gs = jnp.minimum(1.0, 2.0 / gn)
                st_f = st.astype(jnp.float32) + 1.0
                w_lr = base_lr * (st_f / float(warmup))
                prog = jnp.clip((st_f - float(warmup)) / max(1.0, float(total_steps - warmup)), 0.0, 1.0)
                c_lr = base_lr * (min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + jnp.cos(math.pi * prog)))
                lr = jnp.where(st_f < float(warmup), w_lr, c_lr)
                bc1 = 1.0 - jnp.power(0.9, st_f)
                bc2 = 1.0 - jnp.power(0.999, st_f)
                np_d, nm_d, nv_d = {}, {}, {}
                for nm in pc:
                    g = grads[nm] * gs
                    mn = 0.9 * mc[nm] + 0.1 * g
                    vn = 0.999 * vc[nm] + 0.001 * (g * g)
                    upd = (mn / bc1) / (jnp.sqrt(vn / bc2) + 1e-8)
                    wd = weight_decay if decay_mask[nm] else 0.0
                    np_d[nm] = pc[nm] * (1.0 - lr * wd) - lr * upd
                    nm_d[nm] = mn
                    nv_d[nm] = vn
                return np_d, nm_d, nv_d, acc + nll

            return jax.lax.fori_loop(0, ms, _body, (p, m, v, jnp.float32(0.0)))

        return _run_micro

    eval_qat = quant == "int8"
    pred_fns: dict[bool, Any] = {}

    def _predict_raw(
        p: Any, xn: Any, img_src: Any | None, img_rows: Any, cn: Any, amn: Any, aln: Any, *, dw: bool,
    ) -> tuple[Any, Any]:
        if dw not in pred_fns:
            @jax.jit
            def _pb(pp: Any, xb: Any, ib: Any, cb: Any, am: Any, al: Any) -> tuple[Any, Any]:
                o, _, ti = _fwd(pp, xb, ib, cb, am, al, eval_qat, dw)
                return o, ti
            pred_fns[dw] = _pb
        pfn = pred_fns[dw]
        bs = min(2048 if is_tab else 256, max(1, int(max(sel_idx.size, ev_idx.size))))
        n = int(xn.shape[0])
        outs = []
        cnt = np.zeros((k_exp,), dtype=np.float64)
        dum = jnp.zeros((1,), dtype=jnp.uint8)
        for s0 in range(0, n, bs):
            s1 = min(n, s0 + bs)
            nb = s1 - s0
            pad = bs - nb

            def _p0(a: Any) -> Any:
                return a if pad == 0 else np.pad(a, [(0, pad)] + [(0, 0)] * (a.ndim - 1))

            if use_img:
                ib = _take_img(img_src, img_rows[s0:s1])
                ib_j = jnp.asarray(_p0(ib))
            else:
                ib_j = dum
            ob, ti = pfn(p, jnp.asarray(_p0(xn[s0:s1])), ib_j, jnp.asarray(_p0(cn[s0:s1])),
                         jnp.asarray(_p0(amn[s0:s1])), jnp.asarray(_p0(aln[s0:s1])))
            outs.append(np.asarray(ob)[:nb])
            cnt += np.bincount(np.asarray(ti[:nb], dtype=np.int64).ravel(), minlength=k_exp)[:k_exp]
        return np.concatenate(outs, axis=0), cnt

    def _decode_mu_b(raw: Any, buf: Mapping[str, Any], same_temp: float = 1.0) -> tuple[Any, Any, dict[str, Any] | None]:
        if is_cz:
            fu = as1.fuse_cross_zone_np(
                np, raw, buf["anc_shift_um"], buf["anc_sig_um"], buf["anc_valid"],
                buf["park_mu_um"], buf["park_sig_um"],
                defocus_scale_um=sc, same_temp=same_temp,
            )
            return fu["mu_um"], fu["sig_um"], fu
        mu = (raw[:, 0] * sc).astype(np.float32)
        b = (np.exp(np.clip(raw[:, 1], ac.LOG_SIGMA_MIN, ac.LOG_SIGMA_MAX)) * sc).astype(np.float32)
        return mu, b, None

    # Early-stop mask strictly on val_sel.
    sel_met = np.isin(dk_sel, [int(ac.DepthKind.METRIC_NATIVE), int(ac.DepthKind.TEACHER_METRIC)])
    if int(sel_met.sum()) < 8:
        sel_met = np.ones_like(sel_met, dtype=bool)
    if is_dark and early_stop_slice == "dark_or_low_tex":
        p25_s = float(np.percentile(va_sel["roi_log_grad"], 25.0))
        dl_s = sel_met & ((np.asarray(va_sel["ev"]) <= -2.0) | (np.asarray(va_sel["roi_log_grad"]) <= p25_s))
        if int(dl_s.sum()) >= 16:
            sel_met = dl_s

    def _sel_obj(raw_s: Any) -> float:
        mu_s, b_s, _ = _decode_mu_b(raw_s, va_sel)
        err_s = np.abs(mu_s[sel_met] - y_sel_um[sel_met])
        cal_es = ac.fit_sigma_calibration(
            err_s.tolist(), np.maximum(b_s[sel_met], 1e-3).tolist(),
            mode=ac.SigmaCalMode.TEMP, loss_kind=lk, student_t_df=df, fit_split="val_sel",
        )
        bc = cal_es.apply_np(np, b_s[sel_met])
        val = _student_t_or_laplace_nll_np(np, mu_s[sel_met], bc, y_sel_um[sel_met], sc, lk, df)
        if is_sem or is_tab:
            val += float(tile_ce_weight) * _tile_ce_np(np, raw_s[:, 2:], va_sel["tile_cls16"], va_sel["tile_valid16"])
        return val

    # Training loop with bounded micro-chunk buffer (low VmRSS).
    img_buf = _alloc_aligned_u8(np, (ms * batch_size, *tr_img.shape[1:])) if use_img else None
    dum_img = jnp.zeros((1,), dtype=jnp.uint8)
    opt_m = {k: jnp.zeros_like(v) for k, v in params.items()}
    opt_v = {k: jnp.zeros_like(v) for k, v in params.items()}
    rng_np = np.random.default_rng(seed + 999)
    micro_fns: dict[tuple[bool, bool], Any] = {}
    best_sel = float("inf")
    best_step = 0
    best_params = {k: np.array(v, copy=True) for k, v in params.items()}
    sel_curve: list[float] = []
    tr_curve: list[float] = []
    upcycled = False

    for ci in range(n_chunks):
        st0 = ci * chunk_steps
        use_qat = st0 >= qat_start
        dw = use_warm and st0 < moe_warmup_steps
        if use_warm and not dw and not upcycled:
            (n1w, n1b, n2w, n2b), moe_anchor = af_train.upcycle_dense_to_moe_jax(
                jax, jnp, params["e1_w"], params["e1_b"], params["e2_w"], params["e2_b"],
                num_experts=k_exp,
            )
            params = {**params, "e1_w": n1w, "e1_b": n1b, "e2_w": n2w, "e2_b": n2b}
            opt_m, opt_v = dict(opt_m), dict(opt_v)
            for ek in ("e1_w", "e1_b", "e2_w", "e2_b"):
                opt_m[ek] = jnp.zeros_like(opt_m[ek])
                opt_v[ek] = jnp.broadcast_to(opt_v[ek][0:1], opt_v[ek].shape).copy()
            for rk in ("router_w", "router_b"):
                opt_m[rk] = jnp.zeros_like(opt_m[rk])
                opt_v[rk] = jnp.zeros_like(opt_v[rk])
            upcycled = True
            if quant != "int8" or use_qat:
                ru, _ = _predict_raw(params, x_sel_n, va_img, sel_idx, c_sel, am_sel_n, al_sel_n, dw=False)
                uo = _sel_obj(ru)
                if uo < best_sel:
                    best_sel, best_step = uo, st0
                    best_params = {k: np.array(v, copy=True) for k, v in params.items()}
        mfn = micro_fns.get((use_qat, dw))
        if mfn is None:
            mfn = _make_micro_fn(use_qat, dw)
            micro_fns[(use_qat, dw)] = mfn
        tr_sum = 0.0
        for mo in range(0, chunk_steps, ms):
            loc = active_local[rng_np.integers(0, active_local.size, size=ms * batch_size)]
            if use_img:
                _take_img(tr_img, tr_rows[loc], out=img_buf)
                mi_j = jnp.asarray(img_buf.reshape(ms, batch_size, *tr_img.shape[1:]))
            else:
                mi_j = dum_img
            mb = (
                jnp.asarray(x_tr_n[loc].reshape(ms, batch_size, -1)),
                mi_j,
                jnp.asarray(c_tr[loc].reshape(ms, batch_size, -1)),
                jnp.asarray(am_tr_n[loc].reshape(ms, batch_size)),
                jnp.asarray(al_tr_n[loc].reshape(ms, batch_size)),
                jnp.asarray(y_tr_n[loc].reshape(ms, batch_size)),
                jnp.asarray(w_met[loc].reshape(ms, batch_size)),
                jnp.asarray(w_tile[loc].reshape(ms, batch_size)),
                jnp.asarray(aux_tr[loc].reshape(ms, batch_size, -1)),
                jnp.asarray(aux_i_tr[loc].reshape(ms, batch_size, -1)),
            )
            params, opt_m, opt_v, acc = mfn(params, opt_m, opt_v, jnp.int32(st0 + mo), moe_anchor, mb)
            tr_sum += float(acc)
        st_end = st0 + chunk_steps
        tr_curve.append(tr_sum / chunk_steps)
        rs, _ = _predict_raw(params, x_sel_n, va_img, sel_idx, c_sel, am_sel_n, al_sel_n, dw=dw)
        so = _sel_obj(rs)
        sel_curve.append(so)
        if (quant != "int8" or use_qat) and (not dw) and so < best_sel:
            best_sel, best_step = so, st_end
            best_params = {k: np.array(v, copy=True) for k, v in params.items()}

    # Strict val_sel calibration -> 1-shot val_eval.
    bp_j = {k: jnp.asarray(v) for k, v in best_params.items()}
    raw_s, _ = _predict_raw(bp_j, x_sel_n, va_img, sel_idx, c_sel, am_sel_n, al_sel_n, dw=False)
    raw_e, cnt_e = _predict_raw(bp_j, x_ev_n, va_img, ev_idx, c_ev, am_ev_n, al_ev_n, dw=False)

    same_temp = 1.0
    if is_cz:
        gts = np.asarray(va_sel["gt_anchors"], dtype=np.float32)
        sm_s = (dk_sel == 1) & (gts[:, 0, 1] > 0.5)
        if int(sm_s.sum()) >= 8:
            ys_s = (np.abs(y_sel_um[sm_s] - gts[sm_s, 0, 0]) <= as1.SAME_SURFACE_TOL_UM).astype(np.int32)
            lg2 = np.stack([np.zeros_like(raw_s[sm_s, 2]), raw_s[sm_s, 2]], axis=1)
            same_temp = ag4.fit_logit_temperature(np, lg2, ys_s, fit_split="val_sel")

    mu_s, b_s, fu_s = _decode_mu_b(raw_s, va_sel, same_temp=same_temp)
    mu_e, b_e, fu_e = _decode_mu_b(raw_e, va_ev, same_temp=same_temp)
    # Fit exported calibration on native-metric (depth_kind == 1) val_sel rows when present.
    cal_m = dk_sel == int(ac.DepthKind.METRIC_NATIVE)
    if not np.any(cal_m):
        cal_m = np.ones(dk_sel.shape, dtype=bool)
    cal_all, cal_temp, b_e_cal = _fit_and_apply_cal(
        np, mu_s[cal_m], b_s[cal_m], y_sel_um[cal_m], b_e, cal_mode=cal_mode, lk=lk, df=df,
    )
    m_raw = mt._compute_laplace_metrics(  # noqa: SLF001
        np, mu_e, b_e, y_ev_um, defocus_scale_um=sc, fl_def_um=fl_def_um,
    )
    m_cal = mt._compute_laplace_metrics(  # noqa: SLF001
        np, mu_e, b_e_cal, y_ev_um, defocus_scale_um=sc, fl_def_um=fl_def_um,
    )

    metrics: dict[str, Any]
    preds_out: dict[str, Any] = {
        "sample_hash": va_ev["sample_hash"],
        "eff_group_hash": gh_ev,
        "y_um": y_ev_um,
        "mu_um": mu_e,
        "sig_raw_um": b_e,
        "sig_cal_um": b_e_cal,
    }
    if is_cz or is_abs:
        metrics = as1.compute_cross_zone_metrics_np(
            np, mu_e, b_e_cal, y_ev_um, va_ev,
            profile=profile, defocus_scale_um=sc, fl_def_um=fl_def_um,
            p_same=fu_e["p_same"] if fu_e is not None else None,
            gate=fu_e["gate"] if fu_e is not None else None,
            dz_rel_um=fu_e["dz_rel_um"] if fu_e is not None else None,
            group_hash=gh_ev, n_boot=n_boot, seed=seed,
        )
        if fu_e is not None and fu_s is not None:
            metrics["same_temp_val_sel"] = float(same_temp)
            # Also audit a val_sel-selected hard p_same fallback threshold to optics park.
            pm_s = np.asarray(va_sel["park_mu_um"], dtype=np.float64)
            best_thr, best_tm = 0.0, float(np.mean(np.abs(mu_s - y_sel_um)))
            for thr in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
                cand = np.where(fu_s["p_same"] >= thr, mu_s, pm_s)
                tm = float(np.mean(np.abs(cand - y_sel_um)))
                if tm < best_tm:
                    best_tm, best_thr = tm, thr
            pm_e = np.asarray(va_ev["park_mu_um"], dtype=np.float32)
            ps_e = np.asarray(va_ev["park_sig_um"], dtype=np.float32)
            mu_pg = np.where(fu_e["p_same"] >= best_thr, mu_e, pm_e)
            sg_pg = np.where(fu_e["p_same"] >= best_thr, b_e_cal, ps_e)
            pg_m = as1.compute_cross_zone_metrics_np(
                np, mu_pg, sg_pg, y_ev_um, va_ev,
                profile=profile, defocus_scale_um=sc, fl_def_um=fl_def_um,
                group_hash=gh_ev, n_boot=0, seed=seed,
            )
            metrics["psame_hard_gate_val_sel"] = {
                "thr": best_thr,
                "dk1_mae_um": pg_m["slices"]["metric_dk1"].get("mae_um"),
                "detached_mae_um": pg_m["slices"]["detached_all"].get("mae_um"),
                "detached_false_transfer_rate": pg_m["detached_false_transfer_rate"],
            }
            preds_out.update({
                "p_same": fu_e["p_same"], "gate": fu_e["gate"],
                "dz_rel_um": fu_e["dz_rel_um"], "sig_rel_um": fu_e["sig_rel_um"],
                "z_xfer_um": fu_e["z_xfer_um"], "z_ref_um": fu_e["z_ref_um"],
            })
    elif is_sem or is_tab:
        metrics = as1.compute_sem_target_metrics_np(
            np, raw_s[:, 2:], va_sel, raw_e[:, 2:], va_ev, mu_e, b_e_cal,
            defocus_scale_um=sc, fl_def_um=fl_def_um,
            group_hash_ev=gh_ev, n_boot=n_boot, seed=seed,
        )
        tt = float(metrics["tile_temp_val_sel"])
        pe = ag4._softmax_np(np, raw_e[:, 2:].reshape(-1, 3), temp=tt).reshape(-1, 16, 3)  # noqa: SLF001
        preds_out["tile_probs_16x3"] = pe.astype(np.float16)
    else:
        metrics = as1.compute_dark_lowtex_metrics_np(
            np, mu_e, b_e_cal, y_ev_um, va_ev,
            roi_log_grad_sel=va_sel["roi_log_grad"],
            profile=profile, defocus_scale_um=sc, fl_def_um=fl_def_um,
            group_hash_ev=gh_ev, n_boot=n_boot, seed=seed,
        )
        dm_s = dk_sel == 1
        bshift = ag4.fit_val_sel_bias_shift(
            np, mu_s, y_sel_um, mask=dm_s if np.any(dm_s) else None, fit_split="val_sel",
        )
        metrics["val_sel_bias_shift_um"] = float(bshift)

    extra_out: dict[str, Any] | None = None
    extra_map: dict[str, Any] = {}
    ev_list: list[tuple[str, Mapping[str, Any], Any | None]] = []
    if extra_val is not None:
        ev_list.append(extra_val)
    if extra_vals:
        ev_list.extend(extra_vals)
    if ev_list and (is_cz or is_abs):
        for etag, ev_full, ev_img_src in ev_list:
            _, x_ev_idx, x_eff_gh, _ = _split_val_cache(
                np, ev_full, mode=val_split_mode, seed=seed, dedup_indexes=val_dedup_indexes,
            )
            # Enforce exact zero overlap with primary val_sel groups & train groups.
            x_gh_u = np.unique(np.asarray(ev_full["group_hash"], dtype=np.uint64))
            if int(np.intersect1d(tr_gh_u, x_gh_u).size) > 0:
                raise ValueError(f"extra_val {etag!r} overlaps train group_hash")
            sel_eff_u = np.unique(eff_va_gh[sel_idx])
            x_ev_idx = x_ev_idx[~np.isin(x_eff_gh[x_ev_idx], sel_eff_u)]
            x_buf = _slice_buf(ev_full, x_ev_idx)
            xx, xc, xam, xas = _feat_view(x_buf)
            xx_n = np.clip((xx - f_mean) / f_std, -10.0, 10.0).astype(np.float32)
            xam_n, xal_n = _anc_norm(xam, xas)
            xr, _ = _predict_raw(bp_j, xx_n, ev_img_src, x_ev_idx, xc, xam_n, xal_n, dw=False)
            xmu, xb, xfu = _decode_mu_b(xr, x_buf, same_temp=same_temp)
            xb_cal = cal_all.apply_np(np, xb)
            xm = as1.compute_cross_zone_metrics_np(
                np, xmu, xb_cal, x_buf["y_um"], x_buf,
                profile=profile, defocus_scale_um=sc, fl_def_um=fl_def_um,
                p_same=xfu["p_same"] if xfu is not None else None,
                gate=xfu["gate"] if xfu is not None else None,
                group_hash=x_eff_gh[x_ev_idx], n_boot=n_boot, seed=seed,
            )
            extra_map[etag] = xm
            if extra_out is None:
                extra_out = {"tag": etag, "metrics": xm}

    tail_rel = (
        abs(sel_curve[-1] - sel_curve[-3]) / max(abs(sel_curve[-1]), 1.0)
        if len(sel_curve) >= 3 else 0.0
    )
    undertrained = bool(
        len(sel_curve) >= 3
        and best_step == total_steps
        and (sel_curve[-3] - sel_curve[-1]) / max(abs(sel_curve[-1]), 1.0) > mt.THRESH_TAIL_REL_DELTA
    )
    if k_exp > 1 and cnt_e.sum() > 0:
        pf = cnt_e / cnt_e.sum()
        ent = float(-sum(float(v) * math.log(float(v)) for v in pf if v > 0.0) / math.log(k_exp))
    else:
        ent = 1.0

    afqw_info: dict[str, Any] | None = None
    if export_afqw_dir is not None and (not is_tab) and quant == "int8":
        afqw_info = ag4.export_physics_res_afqw(
            np=np, profile=profile, dims=dims, params_np=best_params,
            feat_mean=f_mean, feat_std=f_std, calibration=cal_all,
            defocus_scale_um=sc, loss_kind=str(lk), student_t_df=df,
            moe_init=str(mi), unit_gate_top1=unit_gate, anchor_mode=anchor_mode,
            out_dir=Path(export_afqw_dir), run_id=rid,
            extra_meta={"regime": reg.value, "val_split_mode": val_split_mode, "same_temp_val_sel": same_temp},
        )

    if save_preds_path is not None:
        pp = Path(save_preds_path)
        ac.assert_not_holdout_path(pp)
        pp.parent.mkdir(parents=True, exist_ok=True)
        np.savez(pp, **preds_out)

    elapsed = time.perf_counter() - t0
    return {
        "run_id": rid,
        "regime": reg.value,
        "kind": kind,
        "camera_id": profile.camera_id,
        "jax_version": str(jax.__version__),
        "holdout_accessed": False,
        "seed": int(seed),
        "n_train": int(n_tr),
        "n_train_metric": int(m_met.sum()),
        "n_val_sel": int(sel_idx.size),
        "n_val_eval": int(ev_idx.size),
        "train_val_group_overlap": tv_ov,
        "val_split_mode": val_split_mode,
        "val_split_audit": split_audit,
        "target_active": int(target_active),
        "active_params": int(dims["active_params"]),
        "total_params": int(dims["total_params"]),
        "num_experts": k_exp,
        "quant": quant,
        "moe_init": str(mi),
        "dims": dims,
        "a7_cost": a7_cost,
        "batch_size": int(batch_size),
        "total_steps": int(total_steps),
        "best_step": int(best_step),
        "val_sel_best_obj": float(best_sel),
        "val_sel_final_obj": float(sel_curve[-1]),
        "tail_rel_delta": float(tail_rel),
        "undertrained_flag": undertrained,
        "expert_counts_val_eval": [int(v) for v in cnt_e.tolist()],
        "expert_entropy_norm": ent,
        "loss_kind": str(lk),
        "student_t_df": df,
        "sigma_cal": str(cal_mode),
        "cal_temp": float(cal_temp.temp),
        "debias_mode": debias_mode,
        "debias_spec": debias_info,
        "dark_weight": float(dark_weight),
        "early_stop_slice": early_stop_slice,
        "val_raw": m_raw,
        "val_cal": m_cal,
        "metrics": metrics,
        "extra_val": extra_out,
        "extra_vals": extra_map or None,
        "afqw_export": afqw_info,
        "val_sel_curve": [round(v, 5) for v in sel_curve],
        "train_curve": [round(v, 5) for v in tr_curve],
        "elapsed_s": round(elapsed, 2),
    }


def run_baselines(
    *,
    profile: Any,
    regime: str,
    va_full: Mapping[str, Any],
    val_split_mode: str = "stratified_source",
    val_dedup_indexes: Sequence[str | Path] | None = None,
    seed: int = 20_261_225,
    defocus_scale_um: float = 210.0,
    n_boot: int = 400,
) -> dict[str, Any]:
    """Compute saturated zero-ML baselines (tuned/calibrated strictly on ``val_sel``)."""
    import numpy as np
    import af_common as ac
    import af_gate4 as ag4
    import af_sem1 as as1

    sel_idx, ev_idx, eff_gh, split_audit = _split_val_cache(
        np, va_full, mode=val_split_mode, seed=seed, dedup_indexes=val_dedup_indexes,
    )
    vs = _slice_buf(va_full, sel_idx)
    ve = _slice_buf(va_full, ev_idx)
    gh_e = eff_gh[ev_idx]
    fl_def = _fl_def_um_for_profile(profile)
    lk = ac.LossKind.STUDENT_T
    out: dict[str, Any] = {
        "regime": regime,
        "camera_id": profile.camera_id,
        "holdout_accessed": False,
        "val_split_mode": val_split_mode,
        "val_split_audit": split_audit,
        "baselines": {},
    }
    if regime == "cross_zone_rel":
        def _score_cz(mu_s: Any, sg_s: Any, mu_e: Any, sg_e: Any, ps: Any = None, gt: Any = None) -> dict[str, Any]:
            _, _, sgc = _fit_and_apply_cal(np, mu_s, sg_s, vs["y_um"], sg_e, cal_mode=ac.SigmaCalMode.ISOTONIC, lk=lk, df=4.0)
            return as1.compute_cross_zone_metrics_np(
                np, mu_e, sgc, ve["y_um"], ve, profile=profile,
                defocus_scale_um=defocus_scale_um, fl_def_um=fl_def,
                p_same=ps, gate=gt, group_hash=gh_e, n_boot=n_boot, seed=seed,
            )

        for amode in ("expected_travel", "hyperfocal", "log_distance"):
            ms, ss, _, _ = ag4.scene_anchor_arrays_np(
                np, profile, shoot_f=vs["shoot_f"], fl_mm=vs["fl_mm"],
                nom_opt_um=vs["nom_opt_um"], defocus_scale_um=defocus_scale_um, anchor_mode=amode,
            )
            me, se, _, _ = ag4.scene_anchor_arrays_np(
                np, profile, shoot_f=ve["shoot_f"], fl_mm=ve["fl_mm"],
                nom_opt_um=ve["nom_opt_um"], defocus_scale_um=defocus_scale_um, anchor_mode=amode,
            )
            out["baselines"][f"zml_park_{amode}"] = _score_cz(ms, ss, me, se)

        def _naive(b: Mapping[str, Any]) -> tuple[Any, Any, Any]:
            v = b["anc_valid"] > 0.5
            any_v = np.any(v, axis=1)
            fi = np.argmax(v, axis=1)
            ri = np.arange(v.shape[0])
            mu = np.where(any_v, b["anc_shift_um"][ri, fi], b["park_mu_um"])
            sg = np.where(any_v, np.maximum(b["anc_sig_um"][ri, fi], 10.0), b["park_sig_um"])
            return mu, sg, any_v.astype(np.float32)

        nms, nss, _ = _naive(vs)
        nme, nse, nge = _naive(ve)
        out["baselines"]["zml_naive_nearest_copy"] = _score_cz(nms, nss, nme, nse, gt=nge)

        for tag, use_pl in (("zml_color_edge_copy", False), ("zml_color_edge_plane", True)):
            pr = as1.fit_zero_ml_cross_zone_np(np, vs, vs["y_um"], use_plane=use_pl, fit_split="val_sel")
            ps_o = as1.zero_ml_cross_zone_predict_np(
                np, vs["anc_shift_um"], vs["anc_sig_um"], vs["anc_valid"], vs["anc_conf"],
                vs["anc_pkr"], vs["anc_at_bnd"], vs["anc_cues"], vs["park_mu_um"], vs["park_sig_um"], pr,
            )
            pe_o = as1.zero_ml_cross_zone_predict_np(
                np, ve["anc_shift_um"], ve["anc_sig_um"], ve["anc_valid"], ve["anc_conf"],
                ve["anc_pkr"], ve["anc_at_bnd"], ve["anc_cues"], ve["park_mu_um"], ve["park_sig_um"], pr,
            )
            rec = _score_cz(ps_o["mu_um"], ps_o["sig_um"], pe_o["mu_um"], pe_o["sig_um"], pe_o["p_same"], pe_o["gate"])
            rec["tuned_params_val_sel"] = pr.to_dict()
            out["baselines"][tag] = rec

        # Diagnostic-only noiseless inner-anchor oracle ceilings (clearly labeled).
        for otag, best_of_4 in (("oracle_diag_noiseless_a0", False), ("oracle_diag_noiseless_best4", True)):
            def _orc(b: Mapping[str, Any]) -> tuple[Any, Any]:
                ga = b["gt_anchors"]
                ok = ga[:, :, 1] > 0.5
                if not best_of_4:
                    mu = np.where(ok[:, 0], ga[:, 0, 0], b["park_mu_um"])
                else:
                    d = np.where(ok, np.abs(ga[:, :, 0] - b["y_um"][:, None]), np.inf)
                    bi = np.argmin(d, axis=1)
                    mu = np.where(np.any(ok, axis=1), ga[np.arange(ok.shape[0]), bi, 0], b["park_mu_um"])
                return mu.astype(np.float32), np.full_like(mu, 40.0, dtype=np.float32)

            oms, oss = _orc(vs)
            ome, ose = _orc(ve)
            out["baselines"][otag] = _score_cz(oms, oss, ome, ose)
    elif regime == "sem_target_2d":
        out["baselines"] = as1.compute_sem_target_baselines_np(
            np, ve, defocus_scale_um=defocus_scale_um, fl_def_um=fl_def,
            group_hash_ev=gh_e, n_boot=n_boot, seed=seed,
        )
    elif regime == "dark_lowtex_2d":
        for amode in ("expected_travel", "hyperfocal", "log_distance"):
            ms, ss, _, _ = ag4.scene_anchor_arrays_np(
                np, profile, shoot_f=vs["shoot_f"], fl_mm=vs["fl_mm"],
                nom_opt_um=vs["nom_opt_um"], defocus_scale_um=defocus_scale_um, anchor_mode=amode,
            )
            me, se, _, _ = ag4.scene_anchor_arrays_np(
                np, profile, shoot_f=ve["shoot_f"], fl_mm=ve["fl_mm"],
                nom_opt_um=ve["nom_opt_um"], defocus_scale_um=defocus_scale_um, anchor_mode=amode,
            )
            _, _, sgc = _fit_and_apply_cal(np, ms, ss, vs["y_um"], se, cal_mode=ac.SigmaCalMode.ISOTONIC, lk=lk, df=4.0)
            out["baselines"][f"zml_park_{amode}"] = as1.compute_dark_lowtex_metrics_np(
                np, me, sgc, ve["y_um"], ve, roi_log_grad_sel=vs["roi_log_grad"],
                profile=profile, defocus_scale_um=defocus_scale_um, fl_def_um=fl_def,
                group_hash_ev=gh_e, n_boot=n_boot, seed=seed,
            )
    else:
        raise ValueError(f"unsupported baselines regime {regime!r}")
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AF-SEM-1 pure-JAX trainer & zero-ML baselines")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("baselines", help="Evaluate zero-ML baselines on a val cache")
    pb.add_argument("--camera", default="ricoh_gr4")
    pb.add_argument("--regime", required=True, choices=("cross_zone_rel", "sem_target_2d", "dark_lowtex_2d"))
    pb.add_argument("--val-cache", required=True)
    pb.add_argument("--val-split-mode", default="stratified_source", choices=("legacy_hash5", "stratified_source"))
    pb.add_argument("--val-dedup-index", action="append", default=None)
    pb.add_argument("--seed", type=int, default=20_261_225)
    pb.add_argument("--bootstrap", type=int, default=400)
    pb.add_argument("--out-json", required=True)

    pt = sub.add_parser("train", help="Train and 1-shot evaluate one AF-SEM-1 run")
    pt.add_argument("--camera", default="ricoh_gr4")
    pt.add_argument("--regime", required=True, choices=(
        "cross_zone_rel", "scene_abs_2d", "sem_target_2d", "sem_tabular_h4", "dark_lowtex_2d",
    ))
    pt.add_argument("--train-cache", required=True)
    pt.add_argument("--train-img-npy", default=None)
    pt.add_argument("--val-cache", required=True)
    pt.add_argument("--val-img-npy", default=None)
    pt.add_argument("--extra-val-tag", default=None)
    pt.add_argument("--extra-val-cache", default=None)
    pt.add_argument("--extra-val-img-npy", default=None)
    pt.add_argument("--extra-val-spec", action="append", default=None, help="Repeatable tag:cache.npz[:img.npy]")
    pt.add_argument("--val-split-mode", default="stratified_source", choices=("legacy_hash5", "stratified_source"))
    pt.add_argument("--val-dedup-index", action="append", default=None)
    pt.add_argument("--params", type=int, required=True)
    pt.add_argument("--experts", type=int, default=1)
    pt.add_argument("--base-c", type=int, default=None)
    pt.add_argument("--quant", default="int8", choices=("fp32", "int8"))
    pt.add_argument("--moe-init", default="warm_residual", choices=("cold", "warm_residual"))
    pt.add_argument("--n-train", type=int, default=None)
    pt.add_argument("--steps", type=int, default=None)
    pt.add_argument("--step-scale", type=float, default=1.0)
    pt.add_argument("--batch-size", type=int, default=128)
    pt.add_argument("--micro-steps", type=int, default=16)
    pt.add_argument("--seed", type=int, default=20_261_225)
    pt.add_argument("--loss", default="student_t", choices=("laplace", "student_t"))
    pt.add_argument("--sigma-cal", default="isotonic", choices=("temp", "isotonic"))
    pt.add_argument("--debias-mode", default="none", choices=("none", "source_ipw", "logdist_ipw", "source_logdist_ipw"))
    pt.add_argument("--debias-max-weight", type=float, default=6.0)
    pt.add_argument("--dark-weight", type=float, default=1.0)
    pt.add_argument("--early-stop-slice", default="all", choices=("all", "dark_or_low_tex"))
    pt.add_argument("--tile-ce-weight", type=float, default=1.0)
    pt.add_argument("--rel-loss-weight", type=float, default=0.35)
    pt.add_argument("--same-bce-weight", type=float, default=0.50)
    pt.add_argument("--bootstrap", type=int, default=400)
    pt.add_argument("--run-id", default=None)
    pt.add_argument("--export-afqw-dir", default=None)
    pt.add_argument("--save-preds", default=None)
    pt.add_argument("--out-json", required=True)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    import numpy as np
    import af_common as ac

    args = build_parser().parse_args(argv)
    prof = ac.load_camera_profile(args.camera)
    if args.cmd == "baselines":
        va, _ = load_sem_cache(args.val_cache, expected_split_prefix="val", np=np, need_img=False)
        res = run_baselines(
            profile=prof, regime=args.regime, va_full=va,
            val_split_mode=args.val_split_mode, val_dedup_indexes=args.val_dedup_index,
            seed=args.seed, n_boot=args.bootstrap,
        )
        ac.atomic_write_json(Path(args.out_json), res)
        print(f"[baselines] {args.regime} -> {args.out_json} ({len(res['baselines'])} arms)")
        return 0

    need_img = args.regime != "sem_tabular_h4"
    tr, tr_img = load_sem_cache(args.train_cache, expected_split_prefix="train", np=np, img_npy=args.train_img_npy, need_img=need_img)
    va, va_img = load_sem_cache(args.val_cache, expected_split_prefix="val", np=np, img_npy=args.val_img_npy, need_img=need_img)
    ex = None
    ex_list: list[tuple[str, Mapping[str, Any], Any | None]] = []
    ex_imgs: list[Any] = []
    try:
        if args.extra_val_cache:
            ev_b, ex_img = load_sem_cache(
                args.extra_val_cache, expected_split_prefix="val", np=np,
                img_npy=args.extra_val_img_npy, need_img=need_img,
            )
            ex_imgs.append(ex_img)
            ex = (args.extra_val_tag or "extra", ev_b, ex_img)
        for spec in (args.extra_val_spec or ()):
            parts = spec.split(":")
            if len(parts) not in (2, 3):
                raise ValueError(f"invalid --extra-val-spec {spec!r}, expected tag:npz[:img.npy]")
            ev_b, ei = load_sem_cache(
                parts[1], expected_split_prefix="val", np=np,
                img_npy=parts[2] if len(parts) == 3 else None, need_img=need_img,
            )
            ex_imgs.append(ei)
            ex_list.append((parts[0], ev_b, ei))
        res = train_sem_run(
            profile=prof, regime=args.regime, tr_full=tr, tr_img=tr_img,
            va_full=va, va_img=va_img, target_active=args.params,
            num_experts=args.experts, quant=args.quant, moe_init=args.moe_init,
            base_c_override=args.base_c, n_train=args.n_train, steps=args.steps,
            step_scale=args.step_scale, batch_size=args.batch_size,
            micro_steps=args.micro_steps, seed=args.seed,
            val_split_mode=args.val_split_mode, val_dedup_indexes=args.val_dedup_index,
            loss_kind=args.loss, sigma_cal=args.sigma_cal,
            debias_mode=args.debias_mode, debias_max_weight=args.debias_max_weight,
            dark_weight=args.dark_weight, early_stop_slice=args.early_stop_slice,
            tile_ce_weight=args.tile_ce_weight, rel_loss_weight=args.rel_loss_weight,
            same_bce_weight=args.same_bce_weight, n_boot=args.bootstrap,
            run_id=args.run_id, export_afqw_dir=args.export_afqw_dir,
            save_preds_path=args.save_preds, extra_val=ex, extra_vals=ex_list or None,
        )
        ac.atomic_write_json(Path(args.out_json), res)
        vc = res["val_cal"]
        print(
            f"[run] {res['run_id']} act={res['active_params']} tot={res['total_params']} "
            f"lat={res['a7_cost']['latency_ms']:.2f}ms mae={vc['mae_um']:.2f}um "
            f"ece={res['val_raw']['ece']:.3f}->{vc['ece']:.3f} "
            f"best={res['best_step']}/{res['total_steps']} ut={res['undertrained_flag']} "
            f"{res['elapsed_s']:.1f}s"
        )
    finally:
        for obj in (tr_img, va_img, *ex_imgs):
            if isinstance(obj, PreadImageArray):
                obj.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

