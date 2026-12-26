#!/usr/bin/env python3
"""Pre-scale autofocus training motivation, sensitivity, scaling-law, and gate CLI.

Implements a strict saturate-then-justify protocol before committing compute to
large-scale training runs (pure Python 3.11+ stdlib at import time; JAX and
NumPy are imported lazily only when ``--mode scaling`` reads ``AFDSHD01`` shards
or trains models):

- ``--mode sensitivity``: Sweeps parameterized predictor quality
  ``(mae_um, outlier_rate, ece)`` and on-camera ``latency_ms`` (with exact
  ``ceil()`` VD-slip billing and strict S1-only vs. pre-S1 separation) across
  the five candidate learned heads (H1..H5), either via an external closed-loop
  evaluator (``--eval-cmd`` / ``--grid-json``) or the built-in camera-agnostic
  analytic reference loop (``--backend analytic``). Computes asymptotic ceiling
  ``Delta HV_max``, break-even ``(MAE*, ECE*, outlier_rate*, latency_max*)``,
  partial derivatives and exchange rates, open-loop mirage probes, and exact
  ``2^5 = 32``-coalition Shapley, leave-one-out, and pairwise synergy values.
- ``--mode scaling``: Streams ``AFDSHD01`` shards read-only (``train``/``val``
  only; ``holdout`` is unconditionally blocked), trains matched-schedule
  pure-functional JAX grids across ``(N, P_active, K, quant)`` (reusing
  ``train.make_ste_quantizers`` for symmetric INT8 STE-QAT and supporting
  active-parameter-matched top-1 Sparse-MoE), fits
  ``L(N, P) = E_inf + A * N^(-alpha) + B * P^(-beta)`` via exact variable
  projection NNLS with bootstrap 95% CIs, maps points into closed-loop
  ``Delta HV``, and diagnoses each head's bottleneck.
- ``--mode gate``: Evaluates the 6-gate GO / NO-GO rubric per head (fail-closed)
  and emits JSON and Markdown decision reports.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import itertools
import json
import math
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import af_common as ac  # noqa: E402
import af_gate4 as ag4  # noqa: E402
import bench  # noqa: E402
import train as af_train  # noqa: E402

SCHEMA_VERSION = "af.motivate_training.v1"

# Candidate learned heads (H3 has strictly separated S1-only and pre-S1 modes).
CORE_HEADS: tuple[str, ...] = (
    "H1_split_pupil",
    "H2_defocus",
    "H3_scene",
    "H4_subject_occlusion",
    "H5_policy",
)
HEAD_MODES: tuple[str, ...] = (
    "H1_split_pupil",
    "H2_defocus",
    "H3_scene_s1",
    "H3_scene_pre_s1",
    "H4_subject_occlusion",
    "H5_policy",
)
HEAD_LABELS: dict[str, str] = {
    "H1_split_pupil": "H1 SplitPupilNet (phase + sigma)",
    "H2_defocus": "H2 DefocusNet (2/3-frame DfD)",
    "H3_scene": "H3 SceneNet (monocular prior)",
    "H3_scene_s1": "H3 SceneNet (S1-only, 0 pre-S1 move)",
    "H3_scene_pre_s1": "H3 SceneNet (pre-S1, duty-capped)",
    "H4_subject_occlusion": "H4 SubjectOcclusionNet (multi-plane)",
    "H5_policy": "H5 PolicyNet (probe/lock/abort)",
}
KIND_TO_HEAD: dict[str, str] = {
    "split_pupil": "H1_split_pupil",
    "defocus2": "H2_defocus",
    "defocus3": "H2_defocus",
    "scenenet": "H3_scene_s1",
    "subject_occ": "H4_subject_occlusion",
    "policy": "H5_policy",
}

# Default sweep grids & pre-registered gate thresholds.
DEFAULT_LATENCIES_MS: tuple[float, ...] = (0.5, 1.5, 4.0, 12.0, 30.0)
DEFAULT_MAES_UM: tuple[float, ...] = (0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0)
DEFAULT_SLICE_MAES_UM: tuple[float, ...] = (5.0, 10.0, 20.0, 40.0, 80.0, 160.0)
DEFAULT_OUTLIERS: tuple[float, ...] = (0.0, 0.02, 0.05, 0.10, 0.20, 0.35)
DEFAULT_ECES: tuple[float, ...] = (0.0, 0.05, 0.10, 0.20, 0.30, 0.40)
DEFAULT_ALPHAS: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.55, 0.65, 0.75, 0.85, 0.93, 1.0)

REF_LATENCY_MS = 1.5
REF_OUTLIER_RATE = 0.02
REF_ECE = 0.05
REF_MAE_UM = 20.0
PRE_S1_MAX_DUTY = 0.025
PRE_S1_PREVIEW_WINDOW_MS = 5000.0
PRE_S1_PAN_LIMIT_RAD_S = 0.35

# Pre-registered Go / No-Go thresholds.
THRESH_DHV50 = 0.010
THRESH_DHV95 = 0.015
THRESH_DHV50_INCR = 0.005
THRESH_DHV95_INCR = 0.008
THRESH_SHAPLEY_HV50 = 0.005
THRESH_LOO_HV95 = 0.010
THRESH_CLASSICAL_MARGINAL_HV = 0.002
THRESH_QAT_REL_MAE_GAP = 0.10
THRESH_QAT_DHV50_DROP = 0.005
THRESH_FIT_R2 = 0.80
THRESH_REDUCIBLE_FRAC = 0.05
THRESH_TAIL_REL_DELTA = 0.05
THRESH_MIRAGE_MAE_DROP = 0.15
THRESH_MIRAGE_DHV_FLAT = 0.003

DEFAULT_SIZES: tuple[int, ...] = (512, 2048, 8192, 32768, 131072)
DEFAULT_PARAMS: tuple[int, ...] = (8000, 32000, 128000, 512000)
DEFAULT_DEFOCUS_SCALE_UM = 210.0
ECE_QUANTILES: tuple[float, ...] = tuple(i / 20.0 for i in range(1, 20))

# Realistic deployable operating points for the second 2^5 Shapley pass.
REALISTIC_COALITION_SPEC: dict[str, tuple[float, float, float, float]] = {
    "H1_split_pupil": (15.0, 0.03, 0.05, 1.5),
    "H2_defocus": (25.0, 0.05, 0.05, 1.5),
    "H3_scene": (60.0, 0.08, 0.05, 4.0),
    "H4_subject_occlusion": (15.0, 0.05, 0.05, 1.5),
    "H5_policy": (10.0, 0.02, 0.05, 0.5),
}

# Non-phase columns of AFDSHD01 scalar[0..26] (drops pdaf_enabled=17,
# lag_step=21, tap_sig=22, lr_asym=23, sat_frac=24, valid_slots=25).
NON_PHASE_SCALAR_COLS: tuple[int, ...] = (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20,
)

# Feature-extraction overhead (ms) on an ~800 MHz ARMv7 NEON core, scaled by
# 800 / clock_mhz when estimating end-to-end on-camera latency.
FEATURE_OVERHEAD_MS_800MHZ: dict[tuple[str, str], float] = {
    ("split_pupil", "rich"): 0.25,
    ("split_pupil", "canonical"): 0.05,
    ("split_pupil", "physics"): 0.45,
    ("split_pupil", "physics_v2_base"): 0.60,
    ("split_pupil", "physics_v2_stack"): 0.70,
    ("split_pupil", "physics_v2"): 0.85,
    ("defocus2", "rich"): 0.30,
    ("defocus2", "canonical"): 0.06,
    ("defocus2", "physics"): 0.35,
    ("defocus2", "physics_v2_base"): 0.50,
    ("defocus2", "physics_v2_stack"): 0.75,
    ("defocus2", "physics_v2"): 0.75,
    ("defocus3", "rich"): 0.40,
    ("defocus3", "canonical"): 0.08,
    ("defocus3", "physics"): 0.45,
    ("defocus3", "physics_v2_base"): 0.65,
    ("defocus3", "physics_v2_stack"): 0.95,
    ("defocus3", "physics_v2"): 0.95,
    ("scenenet", "rich"): 0.60,
    ("scenenet", "canonical"): 0.08,
    ("scenenet", "physics"): 0.70,
    ("scenenet", "spatial2d"): 1.00,
    ("subject_occ", "physics_v2_base"): 0.75,
    ("subject_occ", "physics_v2_stack"): 0.95,
    ("subject_occ", "physics_v2"): 0.95,
    ("policy", "physics_v2_base"): 0.95,
    ("policy", "physics_v2_stack"): 1.05,
    ("policy", "physics_v2"): 1.05,
}

# Exact bottleneck diagnosis labels.
DIAG_SATURATED = "SATURATED"
DIAG_DATA_BOUND = "DATA-BOUND"
DIAG_CAPACITY_BOUND = "CAPACITY-BOUND"
DIAG_OBJECTIVE_CAL_BOUND = "OBJECTIVE/CALIBRATION-BOUND"
DIAG_LATENCY_BOUND = "LATENCY-BOUND"

MULTI_PLANE_REGIMES: frozenset[str] = frozenset({
    "foreground_busy_background",
    "night_street_speculars",
    "strong_backlight_flare",
})


# ---------------------------------------------------------------------------
# Split hygiene, normalized HV, billing, and Laplace calibration math
# ---------------------------------------------------------------------------


def assert_not_holdout(
    *,
    split: str | None = None,
    paths: Sequence[str | Path | None] = (),
) -> None:
    """Unconditionally block any holdout split or path (no override flag)."""
    if split is not None and "holdout" in split.strip().lower():
        raise bench.SplitHygieneError(
            f"holdout split {split!r} is strictly sealed for training motivation and scaling"
        )
    for raw in paths:
        if raw is None:
            continue
        p = Path(raw)
        resolved = p.resolve(strict=False)
        if (
            any("holdout" in part.lower() for part in p.parts)
            or any("holdout" in part.lower() for part in resolved.parts)
            or "holdout" in str(raw).lower()
        ):
            raise bench.SplitHygieneError(
                f"path {str(raw)!r} references sealed holdout data and is blocked"
            )


def _check_input_doc(
    doc: Mapping[str, Any],
    label: str,
    *,
    expected_camera: str | None = None,
    default_split: str | None = None,
) -> None:
    """Enforce fail-closed holdout, split, and camera_id parity on loaded JSON."""
    if default_split is not None or "split" in doc:
        assert_not_holdout(split=str(doc.get("split", default_split)))
    if doc.get("holdout_accessed"):
        raise bench.SplitHygieneError(f"{label} reports holdout_accessed=true")
    cam = doc.get("camera_id")
    if expected_camera is not None and cam is not None and str(cam) != expected_camera:
        raise ValueError(
            f"{label} camera_id={cam!r} does not match --camera {expected_camera!r}"
        )


def hv2d_norm(coords: Sequence[tuple[float, float]], ref_x: float, ref_y: float) -> float:
    if not coords or ref_x <= 0.0 or ref_y <= 0.0:
        return 0.0
    return bench.hypervolume_2d(coords, ref_x, ref_y) / (ref_x * ref_y)


def hv3d_norm(
    coords: Sequence[tuple[float, float, float]],
    ref_x: float,
    ref_y: float,
    ref_z: float,
) -> float:
    if not coords or ref_x <= 0.0 or ref_y <= 0.0 or ref_z <= 0.0:
        return 0.0
    return bench.hypervolume_3d(coords, ref_x, ref_y, ref_z) / (ref_x * ref_y * ref_z)


def ece_to_laplace_scale(ece: float, direction: str = "over") -> float:
    """Invert exact Laplace quantile-ECE ``|1 - s| / (2 * (s + 1))`` for ``s``.

    For ``e ~ Laplace(0, b)`` and reported scale ``b_hat = s * b``, nominal
    coverage ``q`` has empirical coverage ``1 - (1 - q)^s``, so
    ``int_0^1 |cov(q) - q| dq = |1 - s| / (2 * (s + 1))``.
    ``direction='over'`` returns ``s in (0, 1]`` (overconfident);
    ``direction='under'`` returns ``s >= 1`` (underconfident).
    """
    if not (0.0 <= ece < 0.495):
        raise ValueError(f"ece must be in [0, 0.495), got {ece}")
    if direction == "over":
        return (1.0 - 2.0 * ece) / (1.0 + 2.0 * ece)
    if direction == "under":
        return (1.0 + 2.0 * ece) / (1.0 - 2.0 * ece)
    raise ValueError(f"unknown ece direction {direction!r}; expected 'over' or 'under'")


def laplace_scale_to_ece(scale: float) -> float:
    if scale <= 0.0:
        raise ValueError(f"scale must be positive, got {scale}")
    return abs(1.0 - scale) / (2.0 * (scale + 1.0))


def compute_ml_billing_ms(
    latency_ms: float,
    *,
    already_billed_ms: float,
    frame_period_ms: float,
    is_finish: bool,
    active_power_mw: float = 0.0,
) -> tuple[float, float, float]:
    """Return ``(extra_compute_ms, vd_slip_ms, compute_energy_mj)``.

    Applies exact ``ceil(latency_ms / frame_period_ms)`` VD-slip on non-finish
    post-S1 commands whenever inference exceeds one frame period.
    """
    if latency_ms < 0.0 or frame_period_ms <= 0.0:
        raise ValueError(f"invalid billing inputs: latency_ms={latency_ms}, frame_period_ms={frame_period_ms}")
    extra_ms = max(0.0, latency_ms - max(0.0, already_billed_ms))
    vd_slip_ms = 0.0
    if not is_finish and latency_ms > frame_period_ms:
        vd_slip_ms = math.ceil(latency_ms / frame_period_ms) * frame_period_ms - latency_ms
    energy_mj = max(0.0, active_power_mw) * latency_ms * 1e-3
    return extra_ms, vd_slip_ms, energy_mj


def estimate_on_camera_latency_ms(
    profile: ac.CameraProfile,
    active_macs: int,
    *,
    kind: str,
    features: str,
    arch: str = "mlp",
    quant: str = "int8",
) -> float:
    """Estimate single-core on-camera inference latency (ms) from ``ComputeEnvelope``."""
    clk_mhz = max(1.0, float(profile.compute.clock_mhz))
    cpm = max(1e-3, float(profile.compute.cycles_per_mac_int8))
    quant_mult = 1.0 if quant == "int8" else 2.5
    mac_ms = (float(active_macs) * cpm * quant_mult) / (clk_mhz * 1e3)
    if arch == "conv":
        overhead_800 = 0.10
    else:
        overhead_800 = FEATURE_OVERHEAD_MS_800MHZ.get((kind, features), 0.15)
    return mac_ms + overhead_800 * (800.0 / clk_mhz)


def estimate_ram_bytes(total_params: int, *, quant: str, hidden_dim: int, num_layers: int = 4) -> int:
    bytes_per_w = 1 if quant == "int8" else 4
    scale_bytes = hidden_dim * num_layers * 8
    act_bytes = hidden_dim * 16
    return int(total_params) * bytes_per_w + scale_bytes + act_bytes


def _sample_laplace(rng: random.Random, scale: float) -> float:
    if scale <= 0.0:
        return 0.0
    u = rng.random() - 0.5
    u = max(-0.499999999, min(0.499999999, u))
    return -scale * math.copysign(1.0, u) * math.log1p(-2.0 * abs(u))


def _extension_um(profile: ac.CameraProfile, dist_m: float) -> float:
    f_mm = profile.lens.focal_length_mm
    d_mm = max(dist_m * 1000.0, max(profile.lens.min_focus_distance_mm, f_mm * 1.5))
    return (f_mm * f_mm / (d_mm - f_mm)) * 1000.0


def _stab_residual(profile: ac.CameraProfile) -> float:
    has_ibis = profile.imu.has_ibis
    has_ois = profile.lens.has_ois
    if has_ibis and has_ois:
        kind = ac.StabilizationKind.IBIS_PLUS_OIS
    elif has_ibis:
        kind = ac.StabilizationKind.IBIS
    elif has_ois:
        kind = ac.StabilizationKind.LENS_OIS
    else:
        kind = ac.StabilizationKind.NONE
    return float(bench.STAB_GYRO_RESIDUAL.get(kind, 1.0))


def _camera_coc_thresholds(
    profile: ac.CameraProfile,
    coc_crit_override: float | None,
    coc_fl_override: float | None,
) -> tuple[float, float]:
    coc_crit = coc_crit_override if coc_crit_override is not None else profile.sensor.coc_crit_um
    coc_fl = coc_fl_override if coc_fl_override is not None else max(30.0, 2.5 * coc_crit)
    return float(coc_crit), float(coc_fl)


# ---------------------------------------------------------------------------
# Sensitivity grid specification & camera-agnostic analytic reference loop
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HeadSpec:
    mae_um: float
    outlier_rate: float
    ece: float
    latency_ms: float
    ece_dir: str = "over"
    pre_s1: bool = False


def build_sensitivity_grid(*, smoke: bool = False) -> list[dict[str, Any]]:
    """Build deduplicated per-head sweep configs covering all 1D/2D slices."""
    if smoke:
        lats = (0.5, 1.5, 12.0, 30.0)
        maes = (0.0, 10.0, 20.0, 40.0, 120.0)
        slice_maes = (10.0, 20.0, 40.0)
        outs = (0.0, 0.02, 0.10, 0.30)
        eces = (0.0, 0.05, 0.20, 0.35)
    else:
        lats = DEFAULT_LATENCIES_MS
        maes = DEFAULT_MAES_UM
        slice_maes = DEFAULT_SLICE_MAES_UM
        outs = DEFAULT_OUTLIERS
        eces = DEFAULT_ECES

    configs: list[dict[str, Any]] = []
    for hm in HEAD_MODES:
        seen: set[tuple[float, float, float, float, str]] = set()

        def _add(mae: float, out: float, ece: float, lat: float, edir: str = "over", tag: str = "") -> None:
            key = (round(mae, 6), round(out, 6), round(ece, 6), round(lat, 6), edir)
            if key in seen:
                return
            seen.add(key)
            configs.append({
                "head_mode": hm,
                "mae_um": float(mae),
                "outlier_rate": float(out),
                "ece": float(ece),
                "latency_ms": float(lat),
                "ece_dir": edir,
                "pre_s1": hm == "H3_scene_pre_s1",
                "slice": tag,
            })

        # Asymptotic 0-error ceiling across all latencies.
        for lat in lats:
            _add(0.0, 0.0, 0.0, lat, "over", "ceiling")
        # MAE x latency 2D slice at nominal (out_ref, ece_ref).
        for mae in maes:
            for lat in lats:
                _add(mae, REF_OUTLIER_RATE, REF_ECE, lat, "over", "mae_x_lat")
        # MAE x ECE 2D slice at (lat_ref, out_ref) + underconfident check.
        for mae in slice_maes:
            for ece in eces:
                _add(mae, REF_OUTLIER_RATE, ece, REF_LATENCY_MS, "over", "mae_x_ece")
            if mae in (10.0, 20.0, 40.0):
                _add(mae, REF_OUTLIER_RATE, 0.20, REF_LATENCY_MS, "under", "mae_x_ece_under")
        # MAE x outlier_rate 2D slice at (lat_ref, ece_ref).
        for mae in slice_maes:
            for out in outs:
                _add(mae, out, REF_ECE, REF_LATENCY_MS, "over", "mae_x_out")
        # Explicit open-loop mirage cross-probes (MAE halved, ECE + outlier worse).
        for mae in (10.0, 20.0):
            for out, ece in ((0.10, 0.20), (0.20, 0.30), (0.30, 0.35)):
                _add(mae, out, ece, REF_LATENCY_MS, "over", "mirage")
        # Latency-erasure probe at slightly higher outlier rate.
        for mae in (10.0, 20.0, 40.0):
            for lat in lats:
                _add(mae, 0.05, REF_ECE, lat, "over", "lat_probe")
    return configs


def build_coalition_specs() -> list[dict[str, Any]]:
    """Build exact ``2^5 = 32`` coalitions for ceiling (S1), ceiling (pre-S1), and realistic (S1)."""
    out: list[dict[str, Any]] = []
    for profile_name in ("ceiling_s1", "ceiling_pre_s1", "realistic_s1"):
        for mask in range(1 << len(CORE_HEADS)):
            members = [CORE_HEADS[i] for i in range(len(CORE_HEADS)) if (mask >> i) & 1]
            heads: dict[str, dict[str, Any]] = {}
            for h in members:
                if profile_name == "realistic_s1":
                    mae, o_rate, ece, lat = REALISTIC_COALITION_SPEC[h]
                else:
                    mae, o_rate, ece, lat = (0.0, 0.0, 0.0, REF_LATENCY_MS)
                heads[h] = asdict(HeadSpec(
                    mae_um=mae,
                    outlier_rate=o_rate,
                    ece=ece,
                    latency_ms=lat,
                    ece_dir="over",
                    pre_s1=(h == "H3_scene" and profile_name == "ceiling_pre_s1"),
                ))
            out.append({
                "suite": profile_name,
                "mask": mask,
                "members": members,
                "pre_s1": profile_name == "ceiling_pre_s1" and "H3_scene" in members,
                "heads": heads,
            })
    return out


def _draw_head_pred(
    rng: random.Random,
    true_def_um: float,
    spec: HeadSpec,
    fl_def_um: float,
    bg_def_um: float | None,
) -> tuple[float, float, bool]:
    """Draw ``(pred_def_um, reported_sigma_um, is_outlier)`` from Laplace + tail."""
    s = ece_to_laplace_scale(spec.ece, spec.ece_dir)
    base_b = max(spec.mae_um, 1.5)
    is_out = spec.outlier_rate > 0.0 and rng.random() < spec.outlier_rate
    if is_out:
        if bg_def_um is not None and abs(bg_def_um - true_def_um) > 1.2 * fl_def_um:
            pred = bg_def_um + _sample_laplace(rng, max(spec.mae_um, 4.0))
        else:
            mag = rng.uniform(1.5, 5.5) * fl_def_um
            sign = -1.0 if rng.random() < 0.5 else 1.0
            pred = true_def_um + sign * mag
    else:
        pred = true_def_um + _sample_laplace(rng, spec.mae_um)
    # Convert Laplace scale b to Gaussian-equivalent sigma = sqrt(2) * b.
    rep_sigma = max(1.0, math.sqrt(2.0) * base_b * s)
    return pred, rep_sigma, is_out


def _summarize_alpha_points(points: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    c50 = [(100.0 - float(p["hit_crit_pct"]), float(p["p50_ms"])) for p in points]
    c95 = [(100.0 - float(p["hit_crit_pct"]), float(p["p95_ms"])) for p in points]
    c3d = [
        (100.0 - float(p["hit_crit_pct"]), float(p["p50_ms"]), float(p["energy_mj"]))
        for p in points
    ]
    c50_fl5 = [
        (100.0 - float(p["hit_crit_pct"]), float(p["p50_ms"]))
        for p in points
        if float(p["false_lock_pct"]) <= 5.0
    ]
    c50_fl2 = [
        (100.0 - float(p["hit_crit_pct"]), float(p["p50_ms"]))
        for p in points
        if float(p["false_lock_pct"]) <= 2.0
    ]
    c50_fl1 = [
        (100.0 - float(p["hit_crit_pct"]), float(p["p50_ms"]))
        for p in points
        if float(p["false_lock_pct"]) <= 1.0
    ]
    canon = min(points, key=lambda p: abs(float(p["alpha"]) - 0.55))
    return {
        "hv50": hv2d_norm(c50, bench.HV_REF_MISS_PCT, bench.HV_REF_LOCK_MS),
        "hv50_fl5": hv2d_norm(c50_fl5, bench.HV_REF_MISS_PCT, bench.HV_REF_LOCK_MS),
        "hv50_fl2": hv2d_norm(c50_fl2, bench.HV_REF_MISS_PCT, bench.HV_REF_LOCK_MS),
        "hv50_fl1": hv2d_norm(c50_fl1, bench.HV_REF_MISS_PCT, bench.HV_REF_LOCK_MS),
        "hv95": hv2d_norm(c95, bench.HV_REF_MISS_PCT, bench.HV_REF_P95_MS),
        "hv3d_energy": hv3d_norm(
            c3d, bench.HV_REF_MISS_PCT, bench.HV_REF_LOCK_MS, bench.HV_REF_ENERGY_MJ
        ),
        "canonical": dict(canon),
        "points": [dict(p) for p in points],
    }


def _eval_analytic_config(
    profile: ac.CameraProfile,
    heads: Mapping[str, HeadSpec],
    *,
    seed: int,
    trials_per_regime: int,
    alphas: Sequence[float],
    coc_crit_um: float,
    coc_fl_um: float,
) -> dict[str, Any]:
    """Camera-agnostic analytic closed-loop reference evaluator (stdlib only)."""
    f_num = profile.lens.min_f_number
    um_step = profile.lens.um_per_step
    act = profile.lens.actuator
    half_dof_um = coc_crit_um * f_num
    fl_def_um = coc_fl_um * f_num
    t_vd = 1000.0 / max(10.0, profile.sensor.lv_rate_hz)
    has_pd_hw = profile.phase_detect.kind != ac.PhaseDetectKind.NONE
    pd_is_1d = profile.phase_detect.kind == ac.PhaseDetectKind.MASKED_PIXEL_1D
    pd_cov = profile.phase_detect.coverage_frac if has_pd_hw else 0.0
    stab = _stab_residual(profile)
    base_compute_ms = 0.5
    max_stroke_um = max(200.0, (act.pos_max - max(0, act.pos_min)) * um_step)
    power_mw = profile.compute.active_power_mw

    def _move_cost(delta_um: float, reversing: bool) -> tuple[float, float]:
        steps = abs(delta_um) / um_step + (act.backlash_steps if reversing and act.backlash_steps > 0 else 0.0)
        if steps < 0.5:
            return 0.0, 0.0
        ms = bench._slew_ms(steps, act.max_velocity_sps, act.accel_sps2, act.settle_us)
        return ms, act.drive_power_mw * ms * 1e-3

    alpha_points: list[dict[str, Any]] = []
    for alpha in alphas:
        # alpha=0 -> fast/aggressive; alpha=1 -> accurate/conservative.
        z_lock = 0.55 + 2.35 * alpha
        max_steps = int(round(3 + 8 * alpha))
        lats: list[float] = []
        energies: list[float] = []
        pre_energies: list[float] = []
        ml_ms_list: list[float] = []
        slip_ms_list: list[float] = []
        hits = 0
        fls = 0
        safety_viol = 0
        slew_undercuts = 0
        n_total = 0

        for r_idx, reg in enumerate(bench.REGIMES_14):
            for t_idx in range(trials_per_regime):
                n_total += 1
                tr_seed = (seed * 1000003 + r_idx * 9973 + t_idx * 131) & ((1 << 63) - 1)
                rng = random.Random(tr_seed)
                dist_m = rng.uniform(reg.dist_lo_m, reg.dist_hi_m)
                subj_z0 = min(max_stroke_um * 0.95, max(0.0, _extension_um(profile, dist_m)))
                is_multi = reg.regime_id in MULTI_PLANE_REGIMES or reg.outlier_prob >= 0.12
                bg_z = _extension_um(profile, 12.0) if is_multi else None
                if reg.start_near_peak:
                    pos_z = max(0.0, min(max_stroke_um, subj_z0 + rng.uniform(-35.0, 35.0)))
                else:
                    pos_z = rng.uniform(0.05, 0.78) * max_stroke_um
                pos_s1_start = pos_z
                last_dir = 1 if (t_idx % 2 == 0) else -1
                read_scale = rng.uniform(0.85, 1.35)
                gain_err = rng.uniform(0.90, 1.10)
                lash_resid_um = rng.uniform(-0.15, 0.15) * act.backlash_steps * um_step
                exp_s = min(0.06, max(0.001, 0.016 * (2.0 ** max(0.0, (2.0 - reg.ev) * 0.45))))
                frame_ms = max(t_vd, exp_s * 1000.0)
                gyro_px = reg.gyro_rad_s * stab * exp_s * (profile.lens.focal_length_mm * 1000.0) / profile.sensor.pixel_pitch_um
                in_pd_roi = has_pd_hw and (
                    (reg.regime_id != "off_center_roi" and rng.random() < min(1.0, pd_cov / 0.65))
                    or (reg.regime_id == "off_center_roi" and rng.random() < max(0.0, (pd_cov - 0.63) / 0.37))
                )
                pd_usable = in_pd_roi and not (pd_is_1d and reg.horiz_only)

                t_ms = 0.0
                e_mj = 0.0
                pre_e_mj = 0.0
                ml_ms_tot = 0.0
                slip_ms_tot = 0.0

                # Optional pre-S1 SceneNet pre-positioning (strictly duty-capped & pan-gated).
                h3 = heads.get("H3_scene")
                pre_s1_prior: tuple[float, float] | None = None
                if h3 is not None and h3.pre_s1 and reg.gyro_rad_s <= PRE_S1_PAN_LIMIT_RAD_S:
                    bg_def = (bg_z - pos_z) if bg_z is not None else None
                    pred, pre_rsig, _ = _draw_head_pred(rng, subj_z0 - pos_z, h3, fl_def_um, bg_def)
                    pre_s1_prior = (pos_z + pred, pre_rsig)
                    max_pre_ms = PRE_S1_MAX_DUTY * PRE_S1_PREVIEW_WINDOW_MS
                    target = max(0.0, min(max_stroke_um, pos_z + pred))
                    delta = target - pos_z
                    rev = (delta > 0 and last_dir < 0) or (delta < 0 and last_dir > 0)
                    mv_ms, mv_mj = _move_cost(delta, rev)
                    if mv_ms > max_pre_ms and mv_ms > 0.0:
                        lo_f, hi_f = 0.0, 1.0
                        for _ in range(10):
                            mid_f = 0.5 * (lo_f + hi_f)
                            if _move_cost(delta * mid_f, rev)[0] <= max_pre_ms:
                                lo_f = mid_f
                            else:
                                hi_f = mid_f
                        delta *= lo_f
                        mv_ms, mv_mj = _move_cost(delta, rev)
                        if mv_ms > max_pre_ms:
                            delta, mv_ms, mv_mj = 0.0, 0.0, 0.0
                    if abs(delta) >= 0.5 * um_step:
                        pos_z += delta + (lash_resid_um if rev else 0.0)
                        last_dir = 1 if delta > 0 else -1
                        if mv_ms / PRE_S1_PREVIEW_WINDOW_MS > PRE_S1_MAX_DUTY + 1e-6:
                            safety_viol += 1
                    pre_e_mj += mv_mj + power_mw * h3.latency_ms * 1e-3 * 4.0
                    pos_s1_start = pos_z

                # Gaussian posterior over subject position z (um).
                mu_z = pos_z
                var_z = (0.45 * max_stroke_um) ** 2
                visited_positions: list[float] = []
                locked = False
                used_h3_s1 = False

                def _fuse(obs_z: float, obs_sig: float) -> None:
                    nonlocal mu_z, var_z
                    ov = max(1.0, obs_sig) ** 2
                    p0 = 1.0 / var_z
                    p1 = 1.0 / ov
                    var_z = 1.0 / (p0 + p1)
                    mu_z = var_z * (p0 * mu_z + p1 * obs_z)

                for step in range(max_steps):
                    d_now = max(profile.lens.min_focus_distance_mm * 1e-3, dist_m + reg.vel_m_s * (t_ms * 1e-3))
                    subj_z = min(max_stroke_um * 0.95, max(0.0, _extension_um(profile, d_now)))
                    true_def = subj_z - pos_z
                    bg_def = (bg_z - pos_z) if bg_z is not None else None
                    # First frame uses cached pre-S1 live-view frame (half-frame phase wait for CDAF).
                    if step > 0:
                        t_ms += frame_ms
                    else:
                        t_ms += 0.25 * t_vd if pd_usable else 0.5 * t_vd
                    t_ms += base_compute_ms
                    visited_positions.append(pos_z)
                    step_ml_lat = 0.0

                    # H4: multi-plane foreground/specular disambiguation modifies outlier/bg leak.
                    eff_out_prob = reg.outlier_prob + (0.14 if is_multi else 0.0)
                    h4_sig_scale = 1.0
                    h4 = heads.get("H4_subject_occlusion")
                    if h4 is not None and is_multi:
                        step_ml_lat = max(step_ml_lat, h4.latency_ms)
                        leak = 1.0 - math.exp(-h4.mae_um / 40.0)
                        eff_out_prob = min(0.95, eff_out_prob * leak + h4.outlier_rate)
                        h4_sig_scale = ece_to_laplace_scale(h4.ece, h4.ece_dir)

                    # H3: single-frame monocular prior on step 0 (pre-S1 reuses cached prior
                    # with zero post-S1 compute wait; S1-only bills inference latency).
                    if h3 is not None and not used_h3_s1:
                        used_h3_s1 = True
                        if h3.pre_s1 and pre_s1_prior is not None:
                            _fuse(pre_s1_prior[0], pre_s1_prior[1])
                        elif not h3.pre_s1:
                            step_ml_lat += h3.latency_ms
                            pred, rsig, _ = _draw_head_pred(rng, true_def, h3, fl_def_um, bg_def)
                            _fuse(pos_z + pred, rsig)

                    # H1 vs classical phase observation.
                    h1 = heads.get("H1_split_pupil")
                    if pd_usable:
                        if h1 is not None:
                            step_ml_lat += h1.latency_ms
                            pred, rsig, _ = _draw_head_pred(rng, true_def, h1, fl_def_um, bg_def)
                            _fuse(pos_z + pred, rsig * h4_sig_scale)
                        else:
                            csig = bench._phase_sigma_um(
                                profile, reg.ev, reg.contrast, exp_s, read_scale, gyro_px
                            )
                            csig = max(4.0, csig * (1.0 + 0.35 * (1.0 if reg.ev <= 0 else 0.0)))
                            if rng.random() < eff_out_prob:
                                if bg_def is not None and abs(bg_def - true_def) > fl_def_um:
                                    obs_def = bg_def + rng.gauss(0.0, csig)
                                else:
                                    obs_def = true_def + (1.0 if rng.random() < 0.5 else -1.0) * 2.5 * fl_def_um
                                _fuse(pos_z + obs_def, max(8.0, csig * 1.15 * h4_sig_scale))
                            else:
                                obs_def = true_def * gain_err + rng.gauss(0.0, csig)
                                _fuse(pos_z + obs_def, csig * 1.2 * h4_sig_scale)
                    else:
                        # Classical CDAF needs multi-frame scan / contrast bracketing.
                        n_vis = len(visited_positions)
                        if n_vis >= 2:
                            span = max(visited_positions) - min(visited_positions)
                            cdaf_sig = max(
                                10.0,
                                (190.0 / math.sqrt(n_vis - 0.5))
                                * (0.45 / max(0.08, reg.contrast))
                                * (1.0 + max(0.0, (2.0 - reg.ev) * 0.25))
                                * (1.0 if span >= 25.0 else 1.8),
                            )
                            if rng.random() < eff_out_prob * 0.6 and bg_def is not None:
                                _fuse(pos_z + bg_def + rng.gauss(0.0, cdaf_sig * 0.5), cdaf_sig * 0.7 * h4_sig_scale)
                            else:
                                _fuse(subj_z + rng.gauss(0.0, cdaf_sig), cdaf_sig * h4_sig_scale)

                    # H2: 2/3-frame DfD (active after >= 2 distinct lens positions).
                    h2 = heads.get("H2_defocus")
                    if h2 is not None and len(visited_positions) >= 2:
                        if abs(visited_positions[-1] - visited_positions[-2]) >= 0.5 * um_step:
                            if (not pd_usable) or math.sqrt(var_z) > 1.2 * half_dof_um:
                                step_ml_lat += h2.latency_ms
                                pred, rsig, _ = _draw_head_pred(rng, true_def, h2, fl_def_um, bg_def)
                                _fuse(pos_z + pred, rsig * h4_sig_scale)

                    # H5: closed-loop probe/lock/abort policy.
                    h5 = heads.get("H5_policy")
                    sig_z = math.sqrt(var_z)
                    want_lock = False
                    want_abort = False
                    if h5 is not None:
                        step_ml_lat += h5.latency_ms
                        est_resid, rsig, is_out = _draw_head_pred(
                            rng, abs(mu_z - subj_z), h5, fl_def_um, None
                        )
                        if is_out:
                            want_lock = True
                        else:
                            pol_z = 0.35 + 1.35 * alpha
                            if max(0.0, est_resid) + 0.35 * pol_z * rsig <= half_dof_um:
                                want_lock = True
                            elif step == max_steps - 1 and max(0.0, est_resid) > fl_def_um * 0.9:
                                want_abort = True
                    else:
                        if z_lock * sig_z <= half_dof_um:
                            want_lock = True
                        elif step == max_steps - 1 and sig_z > 2.2 * fl_def_um * (1.2 - 0.5 * alpha):
                            want_abort = True

                    is_finish = want_lock or want_abort or (step == max_steps - 1)
                    if step_ml_lat > 0.0:
                        ex_ms, slip_ms, cm_mj = compute_ml_billing_ms(
                            step_ml_lat,
                            already_billed_ms=base_compute_ms if h1 is not None and pd_usable else 0.0,
                            frame_period_ms=t_vd,
                            is_finish=is_finish,
                            active_power_mw=power_mw,
                        )
                        t_ms += ex_ms + slip_ms
                        e_mj += cm_mj
                        ml_ms_tot += ex_ms
                        slip_ms_tot += slip_ms

                    if want_abort:
                        break

                    if want_lock or step == max_steps - 1:
                        target = max(0.0, min(max_stroke_um, mu_z))
                        delta = target - pos_z
                        rev = (delta > 0 and last_dir < 0) or (delta < 0 and last_dir > 0)
                        mv_ms, mv_mj = _move_cost(delta, rev)
                        t_ms += mv_ms
                        e_mj += mv_mj
                        if abs(delta) >= 0.5 * um_step:
                            pos_z += delta + (lash_resid_um if rev else 0.0)
                            last_dir = 1 if delta > 0 else -1
                        locked = want_lock or (sig_z <= 1.8 * fl_def_um * (1.15 - 0.45 * alpha))
                        break

                    # Otherwise move toward posterior mean (or probe step for CDAF/DfD).
                    if not pd_usable and step == 0 and not used_h3_s1:
                        probe = 45.0 if h2 is not None else 110.0
                        if pos_z + probe > max_stroke_um:
                            probe = -probe
                        target = max(0.0, min(max_stroke_um, pos_z + probe))
                    else:
                        target = max(0.0, min(max_stroke_um, mu_z))
                        if h2 is not None and abs(target - pos_z) < 2.0 * um_step and not pd_usable:
                            target = max(0.0, min(max_stroke_um, pos_z + 25.0 * last_dir))
                    delta = target - pos_z
                    rev = (delta > 0 and last_dir < 0) or (delta < 0 and last_dir > 0)
                    mv_ms, mv_mj = _move_cost(delta, rev)
                    t_ms += mv_ms
                    e_mj += mv_mj
                    if abs(delta) >= 0.5 * um_step:
                        pos_z += delta + (lash_resid_um if rev else 0.0)
                        last_dir = 1 if delta > 0 else -1
                    # Motion process noise for moving subjects.
                    if abs(reg.vel_m_s) > 0.0:
                        var_z += (12.0 * abs(reg.vel_m_s)) ** 2

                d_fin = max(profile.lens.min_focus_distance_mm * 1e-3, dist_m + reg.vel_m_s * (t_ms * 1e-3))
                subj_fin = min(max_stroke_um * 0.95, max(0.0, _extension_um(profile, d_fin)))
                coc_um = abs(pos_z - subj_fin) / f_num
                if locked and coc_um <= coc_crit_um:
                    hits += 1
                    min_slew, _ = _move_cost(max(0.0, abs(pos_z - pos_s1_start) - abs(lash_resid_um) - um_step), False)
                    if t_ms + 1e-6 < min_slew:
                        slew_undercuts += 1
                elif locked and coc_um > coc_fl_um:
                    fls += 1
                lats.append(t_ms)
                energies.append(e_mj + pre_e_mj)
                pre_energies.append(pre_e_mj)
                ml_ms_list.append(ml_ms_tot)
                slip_ms_list.append(slip_ms_tot)

        alpha_points.append({
            "alpha": float(alpha),
            "n_trials": n_total,
            "hit_crit_pct": 100.0 * hits / max(1, n_total),
            "false_lock_pct": 100.0 * fls / max(1, n_total),
            "p50_ms": bench._percentile(lats, 0.50),
            "p95_ms": bench._percentile(lats, 0.95),
            "energy_mj": sum(energies) / max(1, n_total),
            "extra_pre_s1_mj": sum(pre_energies) / max(1, n_total),
            "extra_pre_s1_mwh": (sum(pre_energies) / max(1, n_total)) / ac.MWH_TO_MJ,
            "mean_ml_ms": sum(ml_ms_list) / max(1, n_total),
            "mean_vd_slip_ms": sum(slip_ms_list) / max(1, n_total),
            "safety_violations": safety_viol,
            "slew_undercuts": slew_undercuts,
        })
    return _summarize_alpha_points(alpha_points)


# ---------------------------------------------------------------------------
# Sensitivity analysis: break-even, derivatives, Shapley/LOO, interpolation
# ---------------------------------------------------------------------------


def _find_breakeven_upper(
    pairs: Sequence[tuple[float, float]],
    threshold: float,
) -> dict[str, Any]:
    """Find largest ``x`` where piecewise-linear ``y(x) >= threshold`` (starting from smallest ``x``)."""
    pts = sorted(pairs, key=lambda kv: kv[0])
    if not pts:
        return {"value": None, "status": "no_data"}
    if all(y < threshold for _, y in pts):
        return {"value": None, "status": "unreachable"}
    if all(y >= threshold for _, y in pts):
        return {"value": pts[-1][0], "status": "above_max_grid"}
    # Walk from best (smallest x) to first downward crossing after clearing threshold.
    first_ok = next((i for i, (_, y) in enumerate(pts) if y >= threshold), None)
    if first_ok is None:
        return {"value": None, "status": "unreachable"}
    for i in range(first_ok, len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if y0 >= threshold and y1 < threshold:
            frac = (y0 - threshold) / max(1e-12, y0 - y1)
            return {"value": x0 + frac * (x1 - x0), "status": "crossed"}
    return {"value": pts[-1][0], "status": "above_max_grid"}


def _ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) < 2:
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    if denom <= 1e-15:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom


def _interp_1d(pts: Sequence[tuple[float, float]], x: float) -> tuple[float, bool]:
    s = sorted(pts, key=lambda kv: kv[0])
    if len(s) == 1:
        return s[0][1], abs(x - s[0][0]) > 1e-9
    if x <= s[0][0]:
        return s[0][1], x < s[0][0] - 1e-9
    if x >= s[-1][0]:
        return s[-1][1], x > s[-1][0] + 1e-9
    for (x0, y0), (x1, y1) in zip(s, s[1:]):
        if x0 <= x <= x1:
            t = (x - x0) / max(1e-12, x1 - x0)
            return y0 + t * (y1 - y0), False
    return s[-1][1], True


def _interp_2d(
    rows: Sequence[tuple[float, float, float]],
    x: float,
    y: float,
) -> tuple[float, bool]:
    by_x: dict[float, list[tuple[float, float]]] = {}
    for rx, ry, rv in rows:
        by_x.setdefault(round(rx, 8), []).append((ry, rv))
    if not by_x:
        return 0.0, True
    x_vals: list[tuple[float, float]] = []
    ext_y = False
    for rx in sorted(by_x):
        vy, ey = _interp_1d(by_x[rx], y)
        x_vals.append((rx, vy))
        ext_y = ext_y or ey
    val, ext_x = _interp_1d(x_vals, x)
    return val, (ext_x or ext_y)


def _union_hv(
    base_pts: Sequence[Mapping[str, Any]],
    head_pts: Sequence[Mapping[str, Any]],
    *,
    metric: str,
    fl_cap: float | None = None,
) -> float:
    both = list(base_pts) + list(head_pts)
    if fl_cap is not None:
        both = [p for p in both if float(p["false_lock_pct"]) <= fl_cap]
    if metric == "hv95":
        return hv2d_norm(
            [(100.0 - float(p["hit_crit_pct"]), float(p["p95_ms"])) for p in both],
            bench.HV_REF_MISS_PCT,
            bench.HV_REF_P95_MS,
        )
    return hv2d_norm(
        [(100.0 - float(p["hit_crit_pct"]), float(p["p50_ms"])) for p in both],
        bench.HV_REF_MISS_PCT,
        bench.HV_REF_LOCK_MS,
    )


def compute_shapley_and_loo(
    coalition_values: Mapping[int, float],
    head_names: Sequence[str] = CORE_HEADS,
) -> dict[str, Any]:
    """Exact Shapley, leave-one-out, solo, and pairwise synergy over ``2^n`` masks."""
    n = len(head_names)
    full = (1 << n) - 1
    if len(coalition_values) < (1 << n):
        raise ValueError(f"expected all {1 << n} coalitions, got {len(coalition_values)}")
    fact = [math.factorial(k) for k in range(n + 1)]
    v0 = float(coalition_values[0])
    v_full = float(coalition_values[full])
    shapley: dict[str, float] = {}
    loo: dict[str, float] = {}
    solo: dict[str, float] = {}
    for i, name in enumerate(head_names):
        bit = 1 << i
        phi = 0.0
        for mask in range(1 << n):
            if mask & bit:
                continue
            s = mask.bit_count()
            w = (fact[s] * fact[n - s - 1]) / fact[n]
            phi += w * (float(coalition_values[mask | bit]) - float(coalition_values[mask]))
        shapley[name] = phi
        loo[name] = v_full - float(coalition_values[full ^ bit])
        solo[name] = float(coalition_values[bit]) - v0
    eff_err = abs(sum(shapley.values()) - (v_full - v0))
    if eff_err > 1e-9:
        raise AssertionError(f"Shapley efficiency violated: err={eff_err}")
    pairwise: dict[str, float] = {}
    for i, j in itertools.combinations(range(n), 2):
        bi, bj = 1 << i, 1 << j
        inter = (
            float(coalition_values[bi | bj])
            - float(coalition_values[bi])
            - float(coalition_values[bj])
            + v0
        )
        pairwise[f"{head_names[i]}+{head_names[j]}"] = inter
    return {
        "v_empty": v0,
        "v_full": v_full,
        "total_gain": v_full - v0,
        "shapley": shapley,
        "leave_one_out": loo,
        "solo": solo,
        "pairwise_interaction": pairwise,
        "efficiency_error": eff_err,
    }


def _close(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(a - b) <= tol


def analyze_sensitivity_records(
    *,
    profile: ac.CameraProfile,
    benchmark_id: str,
    backend: str,
    split: str,
    baseline_s1: Mapping[str, Any],
    baseline_pre_s1: Mapping[str, Any] | None,
    records: Sequence[Mapping[str, Any]],
    coalitions: Sequence[Mapping[str, Any]],
    coc_crit_um: float,
    coc_fl_um: float,
    baseline_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute ceilings, break-evens, partial derivatives, mirages, and Shapley."""
    assert_not_holdout(split=split)
    um_step = profile.lens.um_per_step
    half_dof_um = coc_crit_um * profile.lens.min_f_number
    b_pre = baseline_pre_s1 if baseline_pre_s1 is not None else baseline_s1

    by_head: dict[str, list[dict[str, Any]]] = {}
    total_safety = 0
    total_undercuts = 0
    total_o_kin = 0
    for b_doc in (baseline_s1,) if baseline_pre_s1 is None else (baseline_s1, b_pre):
        for p in b_doc.get("points", ()):
            total_safety += int(p.get("safety_violations", 0))
            total_undercuts += int(p.get("slew_undercuts", 0))
            total_o_kin += int(p.get("o_kin_undercuts", 0))
    for rec in records:
        hm = str(rec["head_mode"])
        is_pre = bool(rec.get("pre_s1", hm == "H3_scene_pre_s1"))
        base = b_pre if is_pre else baseline_s1
        row = dict(rec)
        row["delta_hv50"] = float(rec["hv50"]) - float(base["hv50"])
        row["delta_hv50_fl5"] = float(rec["hv50_fl5"]) - float(base["hv50_fl5"])
        row["delta_hv50_fl2"] = float(rec.get("hv50_fl2", 0.0)) - float(base.get("hv50_fl2", 0.0))
        row["delta_hv95"] = float(rec["hv95"]) - float(base["hv95"])
        row["delta_hv3d_energy"] = float(rec.get("hv3d_energy", 0.0)) - float(base.get("hv3d_energy", 0.0))
        if is_pre:
            row["delta_hv50_vs_s1"] = float(rec["hv50"]) - float(baseline_s1["hv50"])
        if rec.get("points") and base.get("points"):
            row["delta_hv50_union"] = _union_hv(base["points"], rec["points"], metric="hv50") - float(base["hv50"])
            row["delta_hv50_fl5_union"] = (
                _union_hv(base["points"], rec["points"], metric="hv50", fl_cap=5.0) - float(base["hv50_fl5"])
            )
            row["delta_hv50_fl2_union"] = (
                _union_hv(base["points"], rec["points"], metric="hv50", fl_cap=2.0) - float(base.get("hv50_fl2", 0.0))
            )
            row["delta_hv95_union"] = _union_hv(base["points"], rec["points"], metric="hv95") - float(base["hv95"])
        for p in rec.get("points", ()):
            total_safety += int(p.get("safety_violations", 0))
            total_undercuts += int(p.get("slew_undercuts", 0))
            total_o_kin += int(p.get("o_kin_undercuts", 0))
        by_head.setdefault(hm, []).append(row)

    head_summaries: dict[str, Any] = {}
    for hm in HEAD_MODES:
        rows = by_head.get(hm, [])
        if not rows:
            continue
        is_pre = hm == "H3_scene_pre_s1"
        base = b_pre if is_pre else baseline_s1

        def _pick(mae: float, out: float, ece: float, lat: float, edir: str = "over") -> dict[str, Any] | None:
            for r in rows:
                if (
                    _close(float(r["mae_um"]), mae)
                    and _close(float(r["outlier_rate"]), out)
                    and _close(float(r["ece"]), ece)
                    and _close(float(r["latency_ms"]), lat)
                    and str(r.get("ece_dir", "over")) == edir
                ):
                    return r
            return None

        ceil_15 = _pick(0.0, 0.0, 0.0, REF_LATENCY_MS)
        ceil_05 = _pick(0.0, 0.0, 0.0, 0.5)
        ceil_by_lat = sorted(
            [
                r for r in rows
                if _close(float(r["mae_um"]), 0.0)
                and _close(float(r["outlier_rate"]), 0.0)
                and _close(float(r["ece"]), 0.0)
            ],
            key=lambda r: float(r["latency_ms"]),
        )

        # 1D slices for break-even and partial derivatives.
        mae_slice = sorted(
            [
                r for r in rows
                if _close(float(r["latency_ms"]), REF_LATENCY_MS)
                and _close(float(r["outlier_rate"]), REF_OUTLIER_RATE)
                and _close(float(r["ece"]), REF_ECE)
                and str(r.get("ece_dir", "over")) == "over"
            ],
            key=lambda r: float(r["mae_um"]),
        )
        ece_slice = sorted(
            [
                r for r in rows
                if _close(float(r["mae_um"]), REF_MAE_UM)
                and _close(float(r["latency_ms"]), REF_LATENCY_MS)
                and _close(float(r["outlier_rate"]), REF_OUTLIER_RATE)
                and str(r.get("ece_dir", "over")) == "over"
            ],
            key=lambda r: float(r["ece"]),
        )
        out_slice = sorted(
            [
                r for r in rows
                if _close(float(r["mae_um"]), REF_MAE_UM)
                and _close(float(r["latency_ms"]), REF_LATENCY_MS)
                and _close(float(r["ece"]), REF_ECE)
                and str(r.get("ece_dir", "over")) == "over"
            ],
            key=lambda r: float(r["outlier_rate"]),
        )
        lat_slice_ref = sorted(
            [
                r for r in rows
                if _close(float(r["mae_um"]), REF_MAE_UM)
                and _close(float(r["outlier_rate"]), REF_OUTLIER_RATE)
                and _close(float(r["ece"]), REF_ECE)
                and str(r.get("ece_dir", "over")) == "over"
            ],
            key=lambda r: float(r["latency_ms"]),
        )

        def _joint_be(sl: Sequence[Mapping[str, Any]], key: str) -> dict[str, Any]:
            be50 = _find_breakeven_upper([(float(r[key]), float(r["delta_hv50"])) for r in sl], THRESH_DHV50)
            be95 = _find_breakeven_upper([(float(r[key]), float(r["delta_hv95"])) for r in sl], THRESH_DHV95)
            be_fl5 = _find_breakeven_upper([(float(r[key]), float(r["delta_hv50_fl5"])) for r in sl], THRESH_DHV50)
            if be50["value"] is None or be95["value"] is None:
                joint = {"value": None, "status": "unreachable"}
            else:
                v = min(float(be50["value"]), float(be95["value"]))
                st = (
                    "above_max_grid"
                    if be50["status"] == "above_max_grid" and be95["status"] == "above_max_grid"
                    else "crossed"
                )
                joint = {"value": v, "status": st}
            return {"hv50": be50, "hv95": be95, "hv50_fl5": be_fl5, "joint": joint}

        be_mae = _joint_be(mae_slice, "mae_um")
        # Also record break-even MAE in pulses and half-DoF units.
        for sub in be_mae.values():
            if sub["value"] is not None:
                sub["pulses"] = float(sub["value"]) / um_step
                sub["half_dof"] = float(sub["value"]) / max(1e-6, half_dof_um)
        be_ece = _joint_be(ece_slice, "ece")
        be_out = _joint_be(out_slice, "outlier_rate")
        be_lat_ref = _joint_be(lat_slice_ref, "latency_ms")
        be_lat_ceil = _joint_be(ceil_by_lat, "latency_ms")

        # Partial derivatives (OLS over local interior around reference point).
        mae_pos = [r for r in mae_slice if 5.0 <= float(r["mae_um"]) <= 160.0]
        derivs: dict[str, dict[str, float | None]] = {}
        for m in ("hv50", "hv50_fl5", "hv95"):
            d_log_mae = _ols_slope(
                [math.log(float(r["mae_um"])) for r in mae_pos],
                [float(r[m]) for r in mae_pos],
            )
            d_ece = _ols_slope([float(r["ece"]) for r in ece_slice], [float(r[m]) for r in ece_slice])
            d_out = _ols_slope([float(r["outlier_rate"]) for r in out_slice], [float(r[m]) for r in out_slice])
            d_lat = _ols_slope([float(r["latency_ms"]) for r in lat_slice_ref], [float(r[m]) for r in lat_slice_ref])
            gain_per_halving = (-d_log_mae * math.log(2.0)) if d_log_mae is not None else None
            derivs[m] = {
                "d_hv_d_log_mae": d_log_mae,
                "d_hv_per_2x_mae_halving": gain_per_halving,
                "d_hv_d_ece": d_ece,
                "d_hv_d_outlier_rate": d_out,
                "d_hv_d_latency_ms": d_lat,
                "ece_equiv_to_2x_mae": (
                    gain_per_halving / (-d_ece)
                    if gain_per_halving is not None and gain_per_halving > 0 and d_ece is not None and d_ece < -1e-6
                    else None
                ),
                "latency_ms_equiv_to_2x_mae": (
                    gain_per_halving / (-d_lat)
                    if gain_per_halving is not None and gain_per_halving > 0 and d_lat is not None and d_lat < -1e-6
                    else None
                ),
            }

        # Open-loop mirage probes: (1) MAE 20->10 with worse ECE/outliers; (2) MAE 20->10 with 1.5->30 ms.
        ref_20 = _pick(20.0, REF_OUTLIER_RATE, REF_ECE, REF_LATENCY_MS)
        bad_cal_10 = _pick(10.0, 0.20, 0.30, REF_LATENCY_MS) or _pick(10.0, 0.30, 0.35, REF_LATENCY_MS)
        slow_10_30 = _pick(10.0, REF_OUTLIER_RATE, REF_ECE, 30.0)
        slow_10_12 = _pick(10.0, REF_OUTLIER_RATE, REF_ECE, 12.0)
        mirages: dict[str, Any] = {}
        if ref_20 and bad_cal_10:
            diff_fl5 = float(bad_cal_10["hv50_fl5"]) - float(ref_20["hv50_fl5"])
            mirages["calibration_outlier_2x_mae"] = {
                "from": {"mae_um": 20.0, "outlier_rate": REF_OUTLIER_RATE, "ece": REF_ECE, "hv50_fl5": ref_20["hv50_fl5"], "hv50": ref_20["hv50"]},
                "to": {"mae_um": 10.0, "outlier_rate": bad_cal_10["outlier_rate"], "ece": bad_cal_10["ece"], "hv50_fl5": bad_cal_10["hv50_fl5"], "hv50": bad_cal_10["hv50"]},
                "delta_hv50_fl5": diff_fl5,
                "delta_hv50": float(bad_cal_10["hv50"]) - float(ref_20["hv50"]),
                "mirage_triggered": diff_fl5 <= 0.0,
            }
        for label, slow in (("latency_12ms_2x_mae", slow_10_12), ("latency_30ms_2x_mae", slow_10_30)):
            if ref_20 and slow:
                diff50 = float(slow["hv50"]) - float(ref_20["hv50"])
                mirages[label] = {
                    "from": {"mae_um": 20.0, "latency_ms": REF_LATENCY_MS, "hv50": ref_20["hv50"]},
                    "to": {"mae_um": 10.0, "latency_ms": slow["latency_ms"], "hv50": slow["hv50"]},
                    "delta_hv50": diff50,
                    "mirage_triggered": diff50 <= 0.0,
                }

        # Strip per-alpha point arrays from compact grid records to keep JSON readable.
        compact_rows = [{k: v for k, v in r.items() if k != "points"} for r in rows]
        head_summaries[hm] = {
            "label": HEAD_LABELS[hm],
            "frontier_partition": "pre_s1" if is_pre else "s1_only",
            "baseline_hv50": float(base["hv50"]),
            "baseline_hv50_fl5": float(base["hv50_fl5"]),
            "baseline_hv95": float(base["hv95"]),
            "ceiling_1_5ms": {k: v for k, v in ceil_15.items() if k != "points"} if ceil_15 else None,
            "ceiling_0_5ms": {k: v for k, v in ceil_05.items() if k != "points"} if ceil_05 else None,
            "breakeven": {
                "mae_um": be_mae,
                "ece": be_ece,
                "outlier_rate": be_out,
                "latency_ms_at_ref_mae": be_lat_ref,
                "latency_ms_at_ceiling": be_lat_ceil,
            },
            "derivatives": derivs,
            "mirages": mirages,
            "grid": compact_rows,
        }

    shapley_out: dict[str, Any] = {}
    by_suite: dict[str, dict[int, Mapping[str, Any]]] = {}
    for c in coalitions:
        by_suite.setdefault(str(c["suite"]), {})[int(c["mask"])] = c
        for p in c.get("points", ()):
            total_safety += int(p.get("safety_violations", 0))
            total_undercuts += int(p.get("slew_undercuts", 0))
            total_o_kin += int(p.get("o_kin_undercuts", 0))
    for suite, cmap in sorted(by_suite.items()):
        if len(cmap) == (1 << len(CORE_HEADS)):
            shapley_out[suite] = {
                m: compute_shapley_and_loo({k: float(v[m]) for k, v in cmap.items()})
                for m in ("hv50", "hv50_fl5", "hv95")
            }

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "sensitivity",
        "camera_id": profile.camera_id,
        "benchmark_id": benchmark_id,
        "backend": backend,
        "split": split,
        "holdout_accessed": False,
        "coc_crit_um": coc_crit_um,
        "coc_false_lock_um": coc_fl_um,
        "half_dof_um": half_dof_um,
        "um_per_step": um_step,
        "thresholds": {"delta_hv50": THRESH_DHV50, "delta_hv95": THRESH_DHV95},
        "baseline_meta": dict(baseline_meta or {
            "label": "classical_baseline",
            "saturated": False,
            "marginal_delta_hv": None,
        }),
        "baseline_s1": {k: v for k, v in baseline_s1.items() if k != "points"},
        "baseline_pre_s1": {k: v for k, v in b_pre.items() if k != "points"},
        "safety_violations": total_safety,
        "slew_undercuts": total_undercuts,
        "o_kin_undercuts": total_o_kin,
        "heads": head_summaries,
        "shapley": shapley_out,
    }


def interpolate_closed_loop(
    head_summary: Mapping[str, Any],
    *,
    mae_um: float,
    outlier_rate: float,
    ece: float,
    latency_ms: float,
    ece_dir: str = "over",
) -> dict[str, Any]:
    """Map open-loop ``(mae_um, outlier_rate, ece, latency_ms)`` onto closed-loop HV."""
    grid = head_summary.get("grid", ())
    for r in grid:
        if (
            _close(float(r["mae_um"]), mae_um, 1e-4)
            and _close(float(r["outlier_rate"]), outlier_rate, 1e-4)
            and _close(float(r["ece"]), ece, 1e-4)
            and _close(float(r["latency_ms"]), latency_ms, 1e-4)
            and str(r.get("ece_dir", "over")) == ece_dir
        ):
            return {
                "hv50": float(r["hv50"]),
                "hv50_fl5": float(r["hv50_fl5"]),
                "hv95": float(r["hv95"]),
                "delta_hv50": float(r["delta_hv50"]),
                "delta_hv50_fl5": float(r["delta_hv50_fl5"]),
                "delta_hv95": float(r["delta_hv95"]),
                "extrapolated": False,
                "source": "exact_grid",
            }

    lm = math.log1p(max(0.0, mae_um))
    out: dict[str, Any] = {"source": "interpolated_surface"}
    ext_any = False
    for m, bkey in (("hv50", "baseline_hv50"), ("hv50_fl5", "baseline_hv50_fl5"), ("hv95", "baseline_hv95")):
        ml_rows = [
            (math.log1p(float(r["mae_um"])), float(r["latency_ms"]), float(r[m]))
            for r in grid
            if _close(float(r["outlier_rate"]), REF_OUTLIER_RATE)
            and _close(float(r["ece"]), REF_ECE)
            and str(r.get("ece_dir", "over")) == "over"
        ]
        v_base, e1 = _interp_2d(ml_rows, lm, latency_ms)

        if ece_dir == "under":
            me_rows = [
                (math.log1p(float(r["mae_um"])), float(r["ece"]), float(r[m]))
                for r in grid
                if _close(float(r["latency_ms"]), REF_LATENCY_MS)
                and _close(float(r["outlier_rate"]), REF_OUTLIER_RATE)
                and (str(r.get("ece_dir", "over")) == "under" or _close(float(r["ece"]), 0.0))
            ]
            me_ref_rows = [
                (math.log1p(float(r["mae_um"])), float(r["ece"]), float(r[m]))
                for r in grid
                if _close(float(r["latency_ms"]), REF_LATENCY_MS)
                and _close(float(r["outlier_rate"]), REF_OUTLIER_RATE)
                and str(r.get("ece_dir", "over")) == "over"
            ]
            v_e, e2 = _interp_2d(me_rows, lm, ece) if me_rows else (v_base, True)
            v_e0, _ = _interp_2d(me_ref_rows, lm, REF_ECE) if me_ref_rows else (v_base, True)
        else:
            me_rows = [
                (math.log1p(float(r["mae_um"])), float(r["ece"]), float(r[m]))
                for r in grid
                if _close(float(r["latency_ms"]), REF_LATENCY_MS)
                and _close(float(r["outlier_rate"]), REF_OUTLIER_RATE)
                and str(r.get("ece_dir", "over")) == "over"
            ]
            v_e, e2 = _interp_2d(me_rows, lm, ece) if me_rows else (0.0, True)
            v_e0, _ = _interp_2d(me_rows, lm, REF_ECE) if me_rows else (0.0, True)

        mo_rows = [
            (math.log1p(float(r["mae_um"])), float(r["outlier_rate"]), float(r[m]))
            for r in grid
            if _close(float(r["latency_ms"]), REF_LATENCY_MS)
            and _close(float(r["ece"]), REF_ECE)
            and str(r.get("ece_dir", "over")) == "over"
        ]
        v_o, e3 = _interp_2d(mo_rows, lm, outlier_rate) if mo_rows else (0.0, True)
        v_o0, _ = _interp_2d(mo_rows, lm, REF_OUTLIER_RATE) if mo_rows else (0.0, True)

        hv = max(0.0, min(1.0, v_base + (v_e - v_e0) + (v_o - v_o0)))
        out[m] = hv
        out[f"delta_{m}"] = hv - float(head_summary[bkey])
        ext_any = ext_any or e1 or e2 or e3
    out["extrapolated"] = ext_any
    return out


# ---------------------------------------------------------------------------
# Pure-stdlib scaling-law fitter: L(N, P) = E_inf + A * N^(-a) + B * P^(-b)
# ---------------------------------------------------------------------------


def _solve_small(mat: list[list[float]], rhs: list[float]) -> list[float] | None:
    k = len(rhs)
    a = [row[:] + [rhs[i]] for i, row in enumerate(mat)]
    for col in range(k):
        piv = max(range(col, k), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-18:
            return None
        a[col], a[piv] = a[piv], a[col]
        inv = 1.0 / a[col][col]
        for j in range(col, k + 1):
            a[col][j] *= inv
        for r in range(k):
            if r == col:
                continue
            f = a[r][col]
            for j in range(col, k + 1):
                a[r][j] -= f * a[col][j]
    return [a[i][k] for i in range(k)]


def _nnls_3(
    c1: Sequence[float],
    c2: Sequence[float],
    y: Sequence[float],
    w: Sequence[float],
    *,
    allow_neg_e: bool = False,
) -> tuple[float, float, float, float]:
    """Exact global weighted least squares for ``e + a*c1 + b*c2`` with ``a,b >= 0`` (and ``e >= 0`` unless allowed)."""
    # Precompute 3x3 Gram matrix G and rhs g for columns [1, c1, c2].
    g00 = g01 = g02 = g11 = g12 = g22 = 0.0
    r0 = r1 = r2 = yy = 0.0
    for x1, x2, yi, wi in zip(c1, c2, y, w):
        g00 += wi
        g01 += wi * x1
        g02 += wi * x2
        g11 += wi * x1 * x1
        g12 += wi * x1 * x2
        g22 += wi * x2 * x2
        r0 += wi * yi
        r1 += wi * x1 * yi
        r2 += wi * x2 * yi
        yy += wi * yi * yi
    gram = ((g00, g01, g02), (g01, g11, g12), (g02, g12, g22))
    rhs = (r0, r1, r2)

    best_sse = float("inf")
    best = (0.0, 0.0, 0.0)
    for mask in range(8):
        idx = [i for i in range(3) if (mask >> i) & 1]
        coef = [0.0, 0.0, 0.0]
        if idx:
            sub_m = [[gram[i][j] for j in idx] for i in idx]
            sub_r = [rhs[i] for i in idx]
            sol = _solve_small(sub_m, sub_r)
            if sol is None:
                continue
            ok = True
            for i, v in zip(idx, sol):
                if i == 0 and allow_neg_e:
                    coef[i] = v
                elif v < -1e-12:
                    ok = False
                    break
                else:
                    coef[i] = max(0.0, v)
            if not ok:
                continue
        e, a, b = coef
        sse = (
            yy
            - 2.0 * (e * r0 + a * r1 + b * r2)
            + e * (e * g00 + 2.0 * a * g01 + 2.0 * b * g02)
            + a * (a * g11 + 2.0 * b * g12)
            + b * b * g22
        )
        if sse < best_sse:
            best_sse = sse
            best = (e, a, b)
    return best[0], best[1], best[2], max(0.0, best_sse)


def _fit_power_law_once(
    ns: Sequence[float],
    ps: Sequence[float],
    ys: Sequence[float],
    *,
    relative_weight: bool,
    allow_neg_e: bool,
    grid_steps: int = 21,
) -> dict[str, float]:
    n0 = min(ns)
    p0 = min(ps)
    ln_n = [math.log(n / n0) for n in ns]
    ln_p = [math.log(p / p0) for p in ps]
    if relative_weight and all(y > 0.0 for y in ys):
        ws = [1.0 / (y * y) for y in ys]
    else:
        ws = [1.0 for _ in ys]

    lo, hi = math.log(0.03), math.log(2.5)
    exps = [math.exp(lo + (hi - lo) * i / (grid_steps - 1)) for i in range(grid_steps)]
    n_cols = [[math.exp(-a * x) for x in ln_n] for a in exps]
    p_cols = [[math.exp(-b * x) for x in ln_p] for b in exps]

    best_sse = float("inf")
    best_ab = (0.3, 0.3)
    best_eab = (0.0, 0.0, 0.0)
    for ai, a in enumerate(exps):
        c1 = n_cols[ai]
        for bi, b in enumerate(exps):
            e, ca, cb, sse = _nnls_3(c1, p_cols[bi], ys, ws, allow_neg_e=allow_neg_e)
            if sse < best_sse:
                best_sse = sse
                best_ab = (a, b)
                best_eab = (e, ca, cb)

    # Coordinate refinement in log-exponent space.
    la, lb = math.log(best_ab[0]), math.log(best_ab[1])
    step = (hi - lo) / max(4, grid_steps - 1)
    for _ in range(18):
        improved = False
        for dla, dlb in ((step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step), (step, step), (-step, -step)):
            nla = min(hi, max(lo, la + dla))
            nlb = min(hi, max(lo, lb + dlb))
            a, b = math.exp(nla), math.exp(nlb)
            c1 = [math.exp(-a * x) for x in ln_n]
            c2 = [math.exp(-b * x) for x in ln_p]
            e, ca, cb, sse = _nnls_3(c1, c2, ys, ws, allow_neg_e=allow_neg_e)
            if sse + 1e-15 < best_sse:
                best_sse = sse
                la, lb = nla, nlb
                best_eab = (e, ca, cb)
                improved = True
        if not improved:
            step *= 0.5
            if step < 1e-4:
                break

    alpha, beta = math.exp(la), math.exp(lb)
    e_inf, a_scaled, b_scaled = best_eab
    # Convert from normalized (N/n0)^(-alpha) to raw N^(-alpha).
    a_raw = a_scaled * (n0 ** alpha)
    b_raw = b_scaled * (p0 ** beta)
    return {
        "e_inf": e_inf,
        "a": a_raw,
        "b": b_raw,
        "a_at_nmin": a_scaled,
        "b_at_pmin": b_scaled,
        "alpha": alpha,
        "beta": beta,
        "sse": best_sse,
    }


def _eval_law(f: Mapping[str, float], n: float, p: float) -> float:
    return f["e_inf"] + f["a"] * (n ** (-f["alpha"])) + f["b"] * (p ** (-f["beta"]))


def fit_scaling_law(
    points: Sequence[tuple[float, float, float]],
    *,
    n_bootstrap: int = 400,
    seed: int = ac.DEFAULT_SEED,
    relative_weight: bool = True,
    allow_neg_e: bool = False,
    target_n: float | None = None,
    target_p: float | None = None,
) -> dict[str, Any]:
    """Fit ``L(N, P) = E_inf + A * N^(-alpha) + B * P^(-beta)`` with bootstrap 95% CIs."""
    if len(points) < 5:
        raise ValueError(f"need at least 5 (N, P, L) points to fit scaling law, got {len(points)}")
    ns = [float(x[0]) for x in points]
    ps = [float(x[1]) for x in points]
    ys = [float(x[2]) for x in points]
    if any(n <= 0.0 or p <= 0.0 or not math.isfinite(y) for n, p, y in zip(ns, ps, ys)):
        raise ValueError("scaling points must have positive N, P and finite L")

    fit = _fit_power_law_once(ns, ps, ys, relative_weight=relative_weight, allow_neg_e=allow_neg_e, grid_steps=23)
    preds = [_eval_law(fit, n, p) for n, p in zip(ns, ps)]
    resids = [y - ph for y, ph in zip(ys, preds)]
    mean_y = sum(ys) / len(ys)
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    ss_res = sum(r * r for r in resids)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else 1.0
    r2_log: float | None = None
    if all(y > 0.0 and ph > 0.0 for y, ph in zip(ys, preds)):
        ly = [math.log(y) for y in ys]
        lp = [math.log(ph) for ph in preds]
        mly = sum(ly) / len(ly)
        st = sum((v - mly) ** 2 for v in ly)
        sr = sum((v - u) ** 2 for v, u in zip(ly, lp))
        r2_log = 1.0 - sr / st if st > 1e-15 else 1.0

    n_max, p_max = max(ns), max(ps)
    t_n = float(target_n) if target_n is not None else 10.0 * n_max
    t_p = float(target_p) if target_p is not None else p_max
    l_max = _eval_law(fit, n_max, p_max)
    scale_y = max(abs(mean_y), 1e-9)
    data_active = fit["a_at_nmin"] > 1e-4 * scale_y
    cap_active = fit["b_at_pmin"] > 1e-4 * scale_y
    rem_data = fit["a"] * (n_max ** (-fit["alpha"]))
    rem_cap = fit["b"] * (p_max ** (-fit["beta"]))
    denom = max(abs(l_max), 1e-9)

    # Wild (Rademacher) residual bootstrap preserves full-rank (N, P) design
    # and heteroscedasticity across small-N vs large-N residuals.
    rng = random.Random(seed)
    boot: dict[str, list[float]] = {
        k: [] for k in (
            "e_inf", "e_inf_at_pmax", "alpha", "beta", "rem_data", "rem_cap",
            "rem_total_frac", "proj_10x_n", "proj_4x_p", "proj_target",
        )
    }
    for _ in range(max(0, n_bootstrap)):
        yb = [
            ph + (r if rng.random() < 0.5 else -r)
            for ph, r in zip(preds, resids)
        ]
        if not allow_neg_e:
            yb = [max(1e-6, v) for v in yb]
        bf = _fit_power_law_once(ns, ps, yb, relative_weight=relative_weight, allow_neg_e=allow_neg_e, grid_steps=13)
        blm = _eval_law(bf, n_max, p_max)
        brd = bf["a"] * (n_max ** (-bf["alpha"]))
        brc = bf["b"] * (p_max ** (-bf["beta"]))
        boot["e_inf"].append(bf["e_inf"])
        boot["e_inf_at_pmax"].append(bf["e_inf"] + brc)
        boot["alpha"].append(bf["alpha"] if bf["a_at_nmin"] > 1e-4 * scale_y else 0.0)
        boot["beta"].append(bf["beta"] if bf["b_at_pmin"] > 1e-4 * scale_y else 0.0)
        boot["rem_data"].append(brd)
        boot["rem_cap"].append(brc)
        boot["rem_total_frac"].append((brd + brc) / max(abs(blm), 1e-9))
        boot["proj_10x_n"].append(_eval_law(bf, 10.0 * n_max, p_max))
        boot["proj_4x_p"].append(_eval_law(bf, n_max, 4.0 * p_max))
        boot["proj_target"].append(_eval_law(bf, t_n, t_p))

    ci95 = {
        k: ([bench._percentile(vs, 0.025), bench._percentile(vs, 0.975)] if vs else None)
        for k, vs in boot.items()
    }
    return {
        "n_points": len(points),
        "n_min": min(ns),
        "n_max": n_max,
        "p_min": min(ps),
        "p_max": p_max,
        "target_n": t_n,
        "target_p": t_p,
        "e_inf": fit["e_inf"],
        "e_inf_at_pmax": fit["e_inf"] + rem_cap,
        "a": fit["a"],
        "b": fit["b"],
        "alpha": fit["alpha"] if data_active else 0.0,
        "beta": fit["beta"] if cap_active else 0.0,
        "data_term_active": data_active,
        "capacity_term_active": cap_active,
        "r2": r2,
        "r2_log": r2_log,
        "rmse": math.sqrt(ss_res / len(ys)),
        "l_hat_at_max": l_max,
        "rem_data_at_max": rem_data,
        "rem_cap_at_max": rem_cap,
        "rem_data_frac": rem_data / denom,
        "rem_cap_frac": rem_cap / denom,
        "rem_total_frac": (rem_data + rem_cap) / denom,
        "e_inf_share": fit["e_inf"] / denom if not allow_neg_e else None,
        "proj_10x_n": _eval_law(fit, 10.0 * n_max, p_max),
        "proj_4x_p": _eval_law(fit, n_max, 4.0 * p_max),
        "proj_target": _eval_law(fit, t_n, t_p),
        "n_bootstrap": n_bootstrap,
        "ci95": ci95,
    }


def diagnose_bottleneck(
    *,
    mae_fit: Mapping[str, Any],
    best_run: Mapping[str, Any],
    smallest_n_run: Mapping[str, Any] | None,
    head_sens: Mapping[str, Any] | None,
    proj_10x_cl: Mapping[str, Any] | None,
    proj_4x_cl: Mapping[str, Any] | None,
    best_cl: Mapping[str, Any] | None,
    best_cal_cl: Mapping[str, Any] | None,
    smallest_cl: Mapping[str, Any] | None,
) -> tuple[str, list[str]]:
    """Classify a head into one of the five canonical bottleneck diagnoses."""
    reasons: list[str] = []
    rem_d = float(mae_fit["rem_data_frac"])
    rem_c = float(mae_fit["rem_cap_frac"])
    rem_tot = float(mae_fit["rem_total_frac"])
    e_inf = float(mae_fit["e_inf"])
    lat_ms = float(best_run.get("latency_int8_ms", best_run.get("latency_ms", 0.0)))

    if head_sens is not None:
        ceil = head_sens.get("ceiling_1_5ms") or {}
        dhv50_max = float(ceil.get("delta_hv50", 0.0))
        dhv95_max = float(ceil.get("delta_hv95", 0.0))
        be = head_sens["breakeven"]
        lat_max_ceil = be["latency_ms_at_ceiling"]["joint"]["value"]
        lat_max_ref = be["latency_ms_at_ref_mae"]["joint"]["value"]
        mae_star = be["mae_um"]["joint"]["value"]
        ece_star = be["ece"]["hv50_fl5"]["value"]
        out_star = be["outlier_rate"]["hv50_fl5"]["value"]

        if dhv50_max < THRESH_DHV50 and dhv95_max < THRESH_DHV95:
            reasons.append(
                f"closed-loop 0-error ceiling too small (dHV50_max={dhv50_max:+.4f}, dHV95_max={dhv95_max:+.4f})"
            )
            return DIAG_SATURATED, reasons

        lat_cap = lat_max_ref if lat_max_ref is not None else lat_max_ceil
        if lat_cap is not None and lat_ms > float(lat_cap):
            reasons.append(f"on-camera latency {lat_ms:.2f} ms exceeds break-even {float(lat_cap):.2f} ms")
            return DIAG_LATENCY_BOUND, reasons

        # Check calibration/objective mirage before claiming data/capacity gains.
        if best_cl is not None and best_cal_cl is not None:
            cal_gain = float(best_cal_cl["delta_hv50_fl5"]) - float(best_cl["delta_hv50_fl5"])
            if cal_gain >= THRESH_DHV50 and (
                ece_star is not None and float(best_run.get("val_ece", 0.0)) > float(ece_star)
            ):
                reasons.append(
                    f"raw ECE={best_run.get('val_ece', 0.0):.3f} > ECE*={float(ece_star):.3f}; "
                    f"temp-scaling alone gains {cal_gain:+.4f} HV50(FL<=5%)"
                )
                return DIAG_OBJECTIVE_CAL_BOUND, reasons

        if smallest_n_run is not None and best_cl is not None and smallest_cl is not None:
            m0 = float(smallest_n_run["val_mae_um"])
            m1 = float(best_run["val_mae_um"])
            rel_drop = (m0 - m1) / max(m0, 1e-9)
            dhv_gain = float(best_cl["delta_hv50"]) - float(smallest_cl["delta_hv50"])
            dhv_fl5_gain = float(best_cl["delta_hv50_fl5"]) - float(smallest_cl["delta_hv50_fl5"])
            if rel_drop >= THRESH_MIRAGE_MAE_DROP and dhv_gain < THRESH_MIRAGE_DHV_FLAT and dhv_fl5_gain < THRESH_MIRAGE_DHV_FLAT:
                if mae_star is not None and e_inf <= float(mae_star) and float(mae_fit["proj_10x_n"]) <= float(mae_star):
                    reasons.append(
                        f"open-loop MAE dropped {100*rel_drop:.1f}% ({m0:.1f}->{m1:.1f} um) "
                        f"but closed-loop dHV50={dhv_gain:+.4f}, dHV50(FL<=5%)={dhv_fl5_gain:+.4f}"
                    )
                    mapped_out = float(best_run.get("val_mapped_outlier_rate", best_run.get("val_outlier_rate", 0.0)))
                    if out_star is not None and mapped_out > float(out_star):
                        reasons.append(
                            f"outlier_rate={mapped_out:.3f} > outlier*={float(out_star):.3f}"
                        )
                    return DIAG_OBJECTIVE_CAL_BOUND, reasons

        if mae_star is not None and e_inf > float(mae_star):
            reasons.append(
                f"irreducible floor E_inf={e_inf:.1f} um exceeds break-even MAE*={float(mae_star):.1f} um "
                "under this representation/architecture"
            )
            return DIAG_SATURATED, reasons

        if best_cl is not None and proj_10x_cl is not None and proj_4x_cl is not None:
            inc_n50 = float(proj_10x_cl["delta_hv50"]) - float(best_cl["delta_hv50"])
            inc_p50 = float(proj_4x_cl["delta_hv50"]) - float(best_cl["delta_hv50"])
            inc_n95 = float(proj_10x_cl["delta_hv95"]) - float(best_cl["delta_hv95"])
            inc_p95 = float(proj_4x_cl["delta_hv95"]) - float(best_cl["delta_hv95"])
            if (
                max(inc_n50, inc_p50) < THRESH_DHV50_INCR
                and max(inc_n95, inc_p95) < THRESH_DHV95_INCR
            ):
                mapped_out = float(best_run.get("val_mapped_outlier_rate", best_run.get("val_outlier_rate", 0.0)))
                if rem_tot >= THRESH_REDUCIBLE_FRAC and (
                    (out_star is not None and mapped_out > float(out_star))
                    or (ece_star is not None and float(best_run.get("val_ece_cal", best_run.get("val_ece", 0.0))) > float(ece_star))
                ):
                    reasons.append(
                        f"reducible MAE={100*rem_tot:.1f}% remains, yet 10xN/4xP yield only "
                        f"dHV50={max(inc_n50, inc_p50):+.4f} due to tail outliers/calibration"
                    )
                    return DIAG_OBJECTIVE_CAL_BOUND, reasons
                reasons.append(
                    f"projected 10xN ({inc_n50:+.4f} HV50, {inc_n95:+.4f} HV95) and "
                    f"4xP ({inc_p50:+.4f} HV50, {inc_p95:+.4f} HV95) below incremental threshold"
                )
                return DIAG_SATURATED, reasons

    if rem_tot < THRESH_REDUCIBLE_FRAC:
        reasons.append(f"near E_inf: remaining reducible fraction {100*rem_tot:.1f}% < {100*THRESH_REDUCIBLE_FRAC:.0f}%")
        return DIAG_SATURATED, reasons
    if rem_d >= rem_c and rem_d >= 0.02:
        reasons.append(
            f"data term dominates (rem_data={100*rem_d:.1f}% >= rem_cap={100*rem_c:.1f}%, alpha={mae_fit['alpha']:.3f})"
        )
        return DIAG_DATA_BOUND, reasons
    reasons.append(
        f"capacity term dominates (rem_cap={100*rem_c:.1f}% > rem_data={100*rem_d:.1f}%, beta={mae_fit['beta']:.3f})"
    )
    return DIAG_CAPACITY_BOUND, reasons


# ---------------------------------------------------------------------------
# Lazy AFDSHD01 feature extraction & pure-functional JAX scaling trainer
# ---------------------------------------------------------------------------


def _import_af_dataset() -> Any:
    ds_dir = ac.REPO_ROOT / "af" / "data" / "python"
    if str(ds_dir) not in sys.path:
        sys.path.insert(0, str(ds_dir))
    import af_dataset  # type: ignore[import-not-found]
    return af_dataset


def _import_jax_np() -> tuple[Any, Any, Any]:
    try:
        import jax
        import jax.numpy as jnp
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(f"missing training dependency ({exc}). {af_train.JAX_INSTALL_HINT}") from exc
    if not hasattr(jax, "jit") or not hasattr(jax, "__version__"):
        raise RuntimeError(f"invalid JAX import. {af_train.JAX_INSTALL_HINT}")
    return jax, jnp, np


def _slog1p(np: Any, x: Any) -> Any:
    xf = np.nan_to_num(x.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    return np.sign(xf) * np.log1p(np.abs(xf))


def _scale_scalar26(np: Any, s: Any, *, phase_ok: bool) -> Any:
    sf = np.nan_to_num(s.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    out = np.empty_like(sf)
    out[..., 0] = sf[..., 0] / 10.0
    out[..., 1] = sf[..., 1] / 10.0
    out[..., 2] = np.log1p(np.maximum(sf[..., 2], 0.0)) / 10.0
    out[..., 3] = np.log1p(np.maximum(sf[..., 3], 0.0)) / 5.0
    out[..., 4] = np.log1p(np.maximum(sf[..., 4], 0.0)) / 5.0
    out[..., 5] = sf[..., 5] / 8.0
    out[..., 6] = sf[..., 6] / 8.0
    out[..., 7] = sf[..., 7] / 50.0
    out[..., 8] = sf[..., 8] / 200.0
    out[..., 9] = sf[..., 9]
    out[..., 10] = sf[..., 10] - 0.5
    out[..., 11] = sf[..., 11] - 0.5
    out[..., 12] = np.clip(sf[..., 12], -5.0, 5.0)
    out[..., 13] = np.clip(sf[..., 13], -5.0, 5.0)
    out[..., 14] = sf[..., 14] / 30.0
    out[..., 15] = np.log1p(np.maximum(sf[..., 15], 0.0)) / 3.0
    out[..., 16] = sf[..., 16] / 8.0
    out[..., 17] = sf[..., 17]
    out[..., 18] = sf[..., 18]
    out[..., 19] = np.log1p(np.maximum(sf[..., 19], 0.0)) / 5.0
    out[..., 20] = sf[..., 20] / 2500.0
    out[..., 21] = sf[..., 21] / 50.0
    out[..., 22] = np.log1p(np.maximum(sf[..., 22], 0.0))
    out[..., 23] = np.clip(sf[..., 23], -2.0, 2.0)
    out[..., 24] = np.clip(sf[..., 24], 0.0, 1.0)
    out[..., 25] = sf[..., 25] / 8.0
    if phase_ok:
        return out
    return out[..., list(NON_PHASE_SCALAR_COLS)]


def _zncc_lags(np: Any, left: Any, right: Any, bin_w: int, max_lag: int) -> Any:
    """Compute binned 1D ZNCC across ``[-max_lag, max_lag]`` on ``[N, L]`` strips."""
    n, length = left.shape
    m = length // bin_w
    lb = left[:, : m * bin_w].reshape(n, m, bin_w).mean(axis=2)
    rb = right[:, : m * bin_w].reshape(n, m, bin_w).mean(axis=2)
    cols = []
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a, b = lb[:, lag:], rb[:, : m - lag]
        else:
            a, b = lb[:, : m + lag], rb[:, -lag:]
        if a.shape[1] < 3:
            cols.append(np.zeros((n, 1), dtype=np.float32))
            continue
        am = a - a.mean(axis=1, keepdims=True)
        bm = b - b.mean(axis=1, keepdims=True)
        den = np.sqrt((am * am).sum(axis=1) * (bm * bm).sum(axis=1)) + 1e-6
        cols.append(((am * bm).sum(axis=1) / den)[:, None].astype(np.float32))
    return np.concatenate(cols, axis=1)


def _popcount_u32_frac(np: Any, arr: Any, denom: float) -> Any:
    u8 = np.ascontiguousarray(arr, dtype=np.uint32).view(np.uint8)
    bits = np.unpackbits(u8, axis=-1).sum(axis=-1, dtype=np.float32)
    return bits / denom


def _extract_shard_features(
    shard_path: Path,
    *,
    kind: str,
    features: str,
    um_per_step: float,
    defocus_scale_um: float,
    include_images: bool,
    ad: Any,
    np: Any,
    profile: ac.CameraProfile | None = None,
    stack_k: int = 8,
    pair_mode: str = ac.PairMode.PRIOR_ONLY.value,
    anchor_mode: str = "legacy_2m",
) -> dict[str, Any] | None:
    """Read one ``AFDSHD01``/``AFDSHD02`` shard read-only and copy all derived arrays before closing mmap."""
    assert_not_holdout(paths=[shard_path])
    is_v2 = features in ac.AFDS_V2_FEATURE_MODES
    is_phys = features in ac.AFDS_PHYSICS_FEATURE_MODES
    if kind in ("subject_occ", "policy") and not is_v2:
        raise ValueError(f"kind={kind!r} requires an AFDSHD02 feature mode (physics_v2_base or physics_v2)")
    if features == ac.FeatureMode.SPATIAL2D.value and kind != "scenenet":
        raise ValueError(f"features='spatial2d' requires kind='scenenet', got {kind!r}")

    def _read_copies(reader: Any) -> dict[str, Any] | None:
        assert_not_holdout(split=reader.split)
        obs_hdr = reader.header.get("obs_tensors", {})
        gt_hdr = reader.header.get("gt_tensors", {})
        for obs_name in obs_hdr:
            low = obs_name.lower()
            if any(tok in low for tok in ad.FORBIDDEN_OBS_TOKENS):
                raise ac.OracleLeakageError(f"forbidden obs tensor {obs_name!r} in {shard_path}")
        vm = np.array(reader.tensor("meta", "valid_mask"), copy=True)
        req = int(ad.ValidMask.DEFOCUS_TARGET)
        if kind == "split_pupil":
            req |= int(ad.ValidMask.PHASE_STRIPS)
        elif is_v2 and kind in ("defocus2", "defocus3", "subject_occ", "policy"):
            req |= int(ad.ValidMask.NATIVE_ROI_DFD)
        idx = np.flatnonzero((vm & req) == req)
        if idx.size == 0:
            return None
        raw: dict[str, Any] = {
            "valid_mask": vm[idx].copy(),
            "sample_hash": np.array(reader.tensor("meta", "sample_hash")[idx], copy=True),
            "group_hash": np.array(reader.tensor("meta", "group_hash")[idx], copy=True),
            "depth_kind": np.array(reader.tensor("meta", "depth_kind")[idx], copy=True),
        }
        if kind == "split_pupil":
            for k in (
                "zaf_taps49", "zaf_valid_mask", "zones", "prev_taps49",
                "prev_scalar", "cdaf", "scalar", "strip_meta",
            ):
                raw[k] = np.array(reader.tensor("obs", k)[idx], copy=True)
            if features == "rich" or is_phys:
                for k in ("left_sum", "right_sum", "left_clip", "right_clip"):
                    raw[k] = np.array(reader.tensor("obs", k)[idx], copy=True)
            if is_v2:
                for k in (
                    "left_stack", "right_stack", "stack_frame_meta", "stack_summary",
                    "pair_left_sum", "pair_right_sum", "pair_left_clip", "pair_right_clip",
                    "pair_strip_meta", "pair_zones", "pair_meta",
                ):
                    if k not in obs_hdr:
                        raise ValueError(f"AFDSHD02 split_pupil shard {shard_path} missing obs/{k}")
                    raw[k] = np.array(reader.tensor("obs", k)[idx], copy=True)
            raw["gt_target"] = np.array(reader.tensor("gt", "target")[idx], copy=True)
        elif kind in ("defocus2", "defocus3", "subject_occ", "policy"):
            # Strictly exclude zaf_taps49_seq and zones_seq (pure-DfD backbone).
            for k in ("cdaf_seq", "roi_luma_seq", "scalar_seq"):
                raw[k] = np.array(reader.tensor("obs", k)[idx], copy=True)
            if is_v2:
                for k in ("roi_native_seq", "subtile_dfd_seq", "roi_exp_meta_seq"):
                    if k not in obs_hdr:
                        raise ValueError(f"AFDSHD02 {kind} shard {shard_path} missing obs/{k}")
                    raw[k] = np.array(reader.tensor("obs", k)[idx], copy=True)
                if (
                    kind in ("subject_occ", "policy")
                    and features != ac.FeatureMode.PHYSICS_V2_BASE.value
                    and profile is not None
                    and profile.has_phase
                ):
                    for k in (
                        "phase_left_last", "phase_right_last",
                        "phase_left_clip_last", "phase_right_clip_last",
                        "phase_strip_meta_last", "phase_step_idx_last",
                    ):
                        if k in obs_hdr:
                            raw[k] = np.array(reader.tensor("obs", k)[idx], copy=True)
            raw["gt_target"] = np.array(reader.tensor("gt", "target")[idx], copy=True)
            if kind in ("subject_occ", "policy"):
                for gk in ("fg_tiles16", "tile_defocus_um16"):
                    if gk in gt_hdr:
                        raw[f"gt_{gk}"] = np.array(reader.tensor("gt", gk)[idx], copy=True)
        elif kind == "scenenet":
            raw["scalar"] = np.array(reader.tensor("obs", "scalar")[idx], copy=True)
            raw["ycc_128x96"] = np.array(reader.tensor("obs", "ycc_128x96")[idx], copy=True)
            if features == ac.FeatureMode.SPATIAL2D.value:
                if "ycc_192x128" not in obs_hdr:
                    raise ValueError(f"scenenet shard {shard_path} missing obs/ycc_192x128")
                raw["ycc_192x128"] = np.array(reader.tensor("obs", "ycc_192x128")[idx], copy=True)
            raw["gt_roi_target"] = np.array(reader.tensor("gt", "roi_target")[idx], copy=True)
        else:
            raise ValueError(f"unsupported kind {kind!r}")
        return raw

    reader = ad.AfShardReader(shard_path)
    hdr_src = None
    try:
        hdr_src = dict(reader.header) if kind == "scenenet" else None
        raw = _read_copies(reader)
    finally:
        reader.close()
    if raw is None:
        return None

    if is_phys:
        if profile is None:
            raise ValueError(f"features={features!r} requires a CameraProfile")
        meta_keys = ("valid_mask", "sample_hash", "group_hash", "depth_kind")
        raw_meta = {k: raw[k] for k in meta_keys}
        if kind == "scenenet":
            raw_gt: dict[str, Any] = {"roi_target": raw["gt_roi_target"]}
        else:
            raw_gt = {"target": raw["gt_target"]}
            for gk in ("fg_tiles16", "tile_defocus_um16"):
                if f"gt_{gk}" in raw:
                    raw_gt[gk] = raw[f"gt_{gk}"]
        raw_obs = {k: v for k, v in raw.items() if k not in meta_keys and not k.startswith("gt_")}
        if kind == "scenenet" and (features == ac.FeatureMode.SPATIAL2D.value or anchor_mode != "legacy_2m"):
            ss = ag4.source_stratum_from_header(hdr_src, str(shard_path))
            raw_meta["source_stratum"] = np.full((raw["valid_mask"].shape[0],), ss, dtype=np.uint8)
        out_b = ac.extract_afds_physics_batch(
            raw_obs, raw_gt, raw_meta,
            profile=profile, kind=kind,
            defocus_scale_um=defocus_scale_um,
            include_spatial=include_images,
            np=np,
            feature_mode=features,
            stack_k=stack_k,
            pair_mode=pair_mode,
            anchor_mode=anchor_mode,
        )
        if out_b is not None and kind == "scenenet" and "source_stratum" in raw_meta and "source_stratum" not in out_b:
            out_b["source_stratum"] = np.full((out_b["x"].shape[0],), int(raw_meta["source_stratum"][0]), dtype=np.uint8)
        return out_b

    img_out = None
    if kind == "split_pupil":
        taps = np.nan_to_num(raw["zaf_taps49"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        zvm = raw["zaf_valid_mask"].astype(np.uint64)
        mask64 = zvm[:, 0] | (zvm[:, 1] << np.uint64(32))
        bits = ((mask64[:, None] >> np.arange(49, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.float32)
        taps_m = taps * bits
        valid_frac = bits.mean(axis=1, keepdims=True)
        pk_idx = np.argmax(np.where(bits > 0.5, taps_m, -1e9), axis=1)
        pk_val = taps_m[np.arange(taps.shape[0]), pk_idx]
        # Suppress +-2 taps around peak to estimate 2nd peak & PKR.
        sup = np.where(np.abs(np.arange(49)[None, :] - pk_idx[:, None]) <= 2, -1e9, np.where(bits > 0.5, taps_m, -1e9))
        pk2_val = np.maximum(sup.max(axis=1), 0.0)
        pkr = np.clip((pk_val - pk2_val) / (np.abs(pk_val) + 1e-3), -2.0, 2.0)
        pk_stats = np.stack([
            (pk_idx.astype(np.float32) - 24.0) / 24.0,
            np.clip(pk_val, -2.0, 2.0),
            np.clip(pk2_val, -2.0, 2.0),
            pkr,
            taps_m.mean(axis=1),
            taps_m.std(axis=1),
        ], axis=1)
        zones = np.nan_to_num(raw["zones"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        # Classical best-zone baseline (obs-only).
        in_pd = zones[:, :, 0] > 0.5
        z_conf = np.where(in_pd, zones[:, :, 2], -1.0)
        bz = np.argmax(z_conf, axis=1)
        ar = np.arange(zones.shape[0])
        cls_mu = np.where(z_conf[ar, bz] > 0.0, zones[ar, bz, 1], 0.0).astype(np.float32)
        cls_sig = np.where(z_conf[ar, bz] > 0.0, np.maximum(zones[ar, bz, 5], 1.0), 500.0).astype(np.float32)

        sc = _scale_scalar26(np, raw["scalar"], phase_ok=True)
        cd = _slog1p(np, raw["cdaf"]) / 10.0
        ps = np.nan_to_num(raw["prev_scalar"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        ps_s = np.stack([
            ps[:, :, 0] / 100.0,
            ps[:, :, 1],
            ps[:, :, 2] / defocus_scale_um,
            ps[:, :, 3],
            _slog1p(np, ps[:, :, 4]) / 10.0,
            _slog1p(np, ps[:, :, 5]) / 10.0,
            _slog1p(np, ps[:, :, 6]) / 10.0,
            np.log1p(np.maximum(ps[:, :, 7], 0.0)) / 5.0,
            ps[:, :, 8] / 30.0,
            ps[:, :, 9] / 8.0,
        ], axis=2).reshape(taps.shape[0], 20)
        if features == "canonical":
            # Compact 39-d summary matching train.py's compact split_pupil budget.
            taps_ds = taps_m[:, ::3][:, :17]
            feat = np.concatenate([
                taps_ds,
                pk_stats,
                (cls_mu / defocus_scale_um)[:, None],
                (np.log1p(cls_sig) / 6.0)[:, None],
                np.clip(z_conf[ar, bz], 0.0, 1.0)[:, None],
                valid_frac,
                sc[:, [0, 1, 2, 5, 8, 9, 10, 11, 16, 21, 23, 24]],
            ], axis=1)
        else:
            z_s = np.stack([
                zones[:, :, 0],
                np.clip(zones[:, :, 1] / defocus_scale_um, -15.0, 15.0),
                np.clip(zones[:, :, 2], -1.0, 2.0),
                np.log1p(np.maximum(zones[:, :, 5], 0.0)) / 6.0,
                np.clip(zones[:, :, 6], 0.0, 5.0) / 5.0,
                np.clip(zones[:, :, 8], 0.0, 1.0),
            ], axis=2).reshape(taps.shape[0], 54)
            pt1 = np.nan_to_num(raw["prev_taps49"][:, 0, :].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            ls = raw["left_sum"].astype(np.float32).mean(axis=1)
            rs = raw["right_sum"].astype(np.float32).mean(axis=1)
            z2 = _zncc_lags(np, ls, rs, 2, 8)   # 17
            z4 = _zncc_lags(np, ls, rs, 4, 4)   # 9
            z8 = _zncc_lags(np, ls, rs, 8, 3)   # 7
            lc = _popcount_u32_frac(np, raw["left_clip"].reshape(taps.shape[0], -1), 9.0 * 116.0)[:, None]
            rc = _popcount_u32_frac(np, raw["right_clip"].reshape(taps.shape[0], -1), 9.0 * 116.0)[:, None]
            le = np.log1p(ls.std(axis=1, keepdims=True)) / 10.0
            re_ = np.log1p(rs.std(axis=1, keepdims=True)) / 10.0
            asym = (ls.mean(axis=1, keepdims=True) - rs.mean(axis=1, keepdims=True)) / (
                ls.mean(axis=1, keepdims=True) + rs.mean(axis=1, keepdims=True) + 1e-3
            )
            sm = np.log1p(raw["strip_meta"].astype(np.float32)) / 10.0
            feat = np.concatenate([
                taps_m, valid_frac, pk_stats, pt1, ps_s, z_s,
                sc, cd[:, :14], z2, z4, z8, lc, rc, le, re_, asym, sm,
            ], axis=1)
        y_um = raw["gt_target"][:, 1].astype(np.float32)
        cmd_um = raw["scalar"][:, 8].astype(np.float32) * float(um_per_step)
        ev = raw["scalar"][:, 0].astype(np.float32)
        extra = {"cls_mu_um": cls_mu, "cls_sig_um": cls_sig}

    elif kind in ("defocus2", "defocus3"):
        cd_seq = np.nan_to_num(raw["cdaf_seq"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        sc_raw = np.nan_to_num(raw["scalar_seq"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        sc_seq = _scale_scalar26(np, sc_raw, phase_ok=False)  # [N, T, 20]
        luma = raw["roi_luma_seq"].astype(np.float32) / 255.0  # [N, T, 32, 48]
        n, t_len, _, _ = luma.shape
        cd_log = _slog1p(np, cd_seq) / 10.0
        d_cmd = [(sc_raw[:, t, 8] - sc_raw[:, t - 1, 8])[:, None] / 100.0 for t in range(1, t_len)]
        # Multi-scale spatial gradient & Laplacian energy maps on 4x6 tiles.
        gx = np.diff(luma, axis=3, prepend=luma[:, :, :, :1])
        gy = np.diff(luma, axis=2, prepend=luma[:, :, :1, :])
        g2 = gx * gx + gy * gy
        lap = (
            np.roll(luma, 1, axis=2) + np.roll(luma, -1, axis=2)
            + np.roll(luma, 1, axis=3) + np.roll(luma, -1, axis=3)
            - 4.0 * luma
        )
        l2 = lap * lap
        luma2 = luma.reshape(n, t_len, 16, 2, 24, 2).mean(axis=(3, 5))
        lap2 = (
            np.roll(luma2, 1, axis=2) + np.roll(luma2, -1, axis=2)
            + np.roll(luma2, 1, axis=3) + np.roll(luma2, -1, axis=3)
            - 4.0 * luma2
        ) ** 2
        tile_g = np.log1p(g2.reshape(n, t_len, 4, 8, 6, 8).mean(axis=(3, 5)) * 1000.0).reshape(n, t_len, 24)
        tile_l = np.log1p(l2.reshape(n, t_len, 4, 8, 6, 8).mean(axis=(3, 5)) * 1000.0).reshape(n, t_len, 24)
        tile_l2 = np.log1p(lap2.reshape(n, t_len, 4, 4, 6, 4).mean(axis=(3, 5)) * 1000.0).reshape(n, t_len, 24)
        tile_m = luma[:, -1].reshape(n, 4, 8, 6, 8).mean(axis=(2, 4)).reshape(n, 24)
        if features == "canonical":
            # Compact 40-d pure-DfD summary.
            g_mean = tile_g.mean(axis=2)
            l_mean = tile_l.mean(axis=2)
            l2_mean = tile_l2.mean(axis=2)
            parts = [
                cd_log[:, -1, :14],
                cd_log[:, -1, :8] - cd_log[:, -2, :8],
                sc_seq[:, -1, [0, 1, 2, 5, 6, 8, 9, 10, 11, 12, 13, 16]],
                d_cmd[-1],
                (g_mean[:, -1] - g_mean[:, -2])[:, None],
                (l_mean[:, -1] - l_mean[:, -2])[:, None],
                (l2_mean[:, -1] - l2_mean[:, -2])[:, None],
                (l_mean[:, -1] - l2_mean[:, -1])[:, None],
                luma[:, -1].mean(axis=(1, 2))[:, None],
            ]
            feat = np.concatenate(parts, axis=1)
        else:
            parts = [
                cd_log[:, :, :14].reshape(n, t_len * 14),
                cd_log[:, -1, 14:32] - cd_log[:, -2, 14:32],  # 9 hi + 9 lo tile deltas
                sc_seq.reshape(n, t_len * 20),
                *d_cmd,
                tile_m,
                tile_g[:, -1],
                tile_l[:, -1],
                tile_l[:, -1] - tile_l2[:, -1],
            ]
            for t in range(1, t_len):
                parts.append(tile_g[:, t] - tile_g[:, t - 1])
                parts.append(tile_l[:, t] - tile_l[:, t - 1])
                parts.append(tile_l2[:, t] - tile_l2[:, t - 1])
            feat = np.concatenate(parts, axis=1)
        if include_images:
            # NHWC uint8 [N, 32, 48, T]
            img_out = np.transpose(raw["roi_luma_seq"], (0, 2, 3, 1)).copy()
        y_um = raw["gt_target"][:, 1].astype(np.float32)
        cmd_um = sc_raw[:, -1, 8].astype(np.float32) * float(um_per_step)
        ev = sc_raw[:, -1, 0].astype(np.float32)
        extra = {}

    else:  # scenenet
        sc_raw = np.nan_to_num(raw["scalar"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        sc = np.stack([
            sc_raw[:, 0] / 10.0,
            sc_raw[:, 1] / 10.0,
            np.log1p(np.maximum(sc_raw[:, 2], 0.0)) / 5.0,
            sc_raw[:, 3] / 8.0,
            sc_raw[:, 4] / 8.0,
            sc_raw[:, 5] / 50.0,
            sc_raw[:, 6] / 200.0,
            sc_raw[:, 7],
            sc_raw[:, 8] - 0.5,
            sc_raw[:, 9] - 0.5,
            np.clip(sc_raw[:, 10], -5.0, 5.0),
            np.clip(sc_raw[:, 11], -5.0, 5.0),
        ], axis=1)
        ycc = raw["ycc_128x96"].astype(np.float32) / 255.0  # [N, 3, 96, 128]
        n = ycc.shape[0]
        yy, cb, cr = ycc[:, 0], ycc[:, 1] - 0.5, ycc[:, 2] - 0.5
        gx = np.diff(yy, axis=2, prepend=yy[:, :, :1])
        gy = np.diff(yy, axis=1, prepend=yy[:, :1, :])
        g2 = gx * gx + gy * gy
        lap = (
            np.roll(yy, 1, axis=1) + np.roll(yy, -1, axis=1)
            + np.roll(yy, 1, axis=2) + np.roll(yy, -1, axis=2)
            - 4.0 * yy
        ) ** 2
        if features == "canonical":
            ym = yy.reshape(n, 3, 32, 4, 32).mean(axis=(2, 4)).reshape(n, 12)
            yg = np.log1p(g2.reshape(n, 3, 32, 4, 32).mean(axis=(2, 4)) * 1000.0).reshape(n, 12)
            cc = np.stack([
                cb.mean(axis=(1, 2)), cr.mean(axis=(1, 2)),
                cb.std(axis=(1, 2)), cr.std(axis=(1, 2)),
            ], axis=1)
            feat = np.concatenate([sc, ym, yg, cc], axis=1)  # 40-d
        else:
            ym = yy.reshape(n, 6, 16, 8, 16).mean(axis=(2, 4)).reshape(n, 48)
            yg = np.log1p(g2.reshape(n, 6, 16, 8, 16).mean(axis=(2, 4)) * 1000.0).reshape(n, 48)
            yl = np.log1p(lap.reshape(n, 6, 16, 8, 16).mean(axis=(2, 4)) * 1000.0).reshape(n, 48)
            cbm = cb[:, :, :126].reshape(n, 4, 24, 6, 21).mean(axis=(2, 4)).reshape(n, 24)
            crm = cr[:, :, :126].reshape(n, 4, 24, 6, 21).mean(axis=(2, 4)).reshape(n, 24)
            vprof = np.log1p(g2.reshape(n, 8, 12, 128).mean(axis=(2, 3)) * 1000.0)
            # ROI-centered 16x16 and 32x32 local crops (4x4 pooled on 32x32 + 16x16 stats).
            roi_feats = np.empty((n, 72), dtype=np.float32)
            cx = np.clip((sc_raw[:, 8] * 128.0).astype(np.int32), 16, 112)
            cy = np.clip((sc_raw[:, 9] * 96.0).astype(np.int32), 16, 80)
            for i in range(n):
                x0, y0 = int(cx[i]) - 16, int(cy[i]) - 16
                py = yy[i, y0 : y0 + 32, x0 : x0 + 32]
                pg = g2[i, y0 : y0 + 32, x0 : x0 + 32]
                pl = lap[i, y0 : y0 + 32, x0 : x0 + 32]
                roi_feats[i, 0:16] = py.reshape(4, 8, 4, 8).mean(axis=(1, 3)).ravel()
                roi_feats[i, 16:32] = np.log1p(pg.reshape(4, 8, 4, 8).mean(axis=(1, 3)) * 1000.0).ravel()
                roi_feats[i, 32:48] = np.log1p(pl.reshape(4, 8, 4, 8).mean(axis=(1, 3)) * 1000.0).ravel()
                roi_feats[i, 48:64] = roi_feats[i, 32:48] - roi_feats[i, 16:32]
                iy = py[8:24, 8:24]
                ig = pg[8:24, 8:24]
                il = pl[8:24, 8:24]
                icb = cb[i, y0 + 8 : y0 + 24, x0 + 8 : x0 + 24]
                icr = cr[i, y0 + 8 : y0 + 24, x0 + 8 : x0 + 24]
                roi_feats[i, 64:72] = (
                    float(iy.mean()), float(iy.std()),
                    float(math.log1p(float(ig.mean()) * 1000.0)),
                    float(math.log1p(float(il.mean()) * 1000.0)),
                    float((iy > 0.95).mean()),
                    float((iy < 0.05).mean()),
                    float(icb.mean()), float(icr.mean()),
                )
            feat = np.concatenate([sc, ym, yg, yl, cbm, crm, vprof, roi_feats], axis=1)  # 284-d
        if include_images:
            # Downsample 96x128 -> 48x64 NHWC uint8 (2x2 box average).
            ds = raw["ycc_128x96"].reshape(n, 3, 48, 2, 64, 2).mean(axis=(3, 5)).astype(np.uint8)
            img_out = np.transpose(ds, (0, 2, 3, 1)).copy()
        y_um = raw["gt_roi_target"][:, 3].astype(np.float32) * float(um_per_step)
        cmd_um = sc_raw[:, 6].astype(np.float32) * float(um_per_step)
        ev = sc_raw[:, 0].astype(np.float32)
        extra = {}

    feat = np.nan_to_num(feat.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    ok = np.isfinite(y_um)
    res: dict[str, Any] = {
        "x": feat[ok],
        "y_um": y_um[ok],
        "cmd_um": cmd_um[ok],
        "ev": ev[ok],
        "sample_hash": raw["sample_hash"][ok],
        "group_hash": raw["group_hash"][ok],
        "depth_kind": raw["depth_kind"][ok],
    }
    for k, v in extra.items():
        res[k] = v[ok]
    if img_out is not None:
        res["img"] = img_out[ok]
    return res


def extract_corpus_cache(
    roots: Sequence[str | Path],
    *,
    kind: str,
    split: str,
    camera_id: str,
    features: str,
    um_per_step: float,
    defocus_scale_um: float,
    include_images: bool,
    workers: int,
    max_samples: int | None,
    seed: int,
    profile: ac.CameraProfile | None = None,
    stack_k: int = 8,
    pair_mode: str = ac.PairMode.PRIOR_ONLY.value,
    shard_kind: str | None = None,
    anchor_mode: str = "legacy_2m",
) -> dict[str, Any]:
    """Stream ``AFDSHD01``/``AFDSHD02`` shards read-only and return concatenated feature arrays."""
    assert_not_holdout(split=split, paths=roots)
    import numpy as np
    ad = _import_af_dataset()
    sk = shard_kind if shard_kind is not None else ac.afds_shard_kind(kind)
    ds = ad.AfShardDataset(
        roots=[Path(r) for r in roots],
        kind=sk,
        split=split,
        camera_id=camera_id,
        obs_only=False,
        strict=False,
    )
    shard_paths = [ref.path for ref in ds._shards]  # noqa: SLF001
    if not shard_paths:
        raise RuntimeError(f"no AFDS shards found for kind={kind!r} (shard_kind={sk!r}) split={split!r} in {list(roots)}")
    assert_not_holdout(paths=shard_paths)

    def _work(p: Path) -> dict[str, Any] | None:
        return _extract_shard_features(
            p,
            kind=kind,
            features=features,
            um_per_step=um_per_step,
            defocus_scale_um=defocus_scale_um,
            include_images=include_images,
            ad=ad,
            np=np,
            profile=profile,
            stack_k=stack_k,
            pair_mode=pair_mode,
            anchor_mode=anchor_mode,
        )

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        chunks = [c for c in ex.map(_work, shard_paths) if c is not None and c["x"].shape[0] > 0]
    if not chunks:
        raise RuntimeError(f"zero valid samples extracted for kind={kind!r} split={split!r}")
    keys = list(chunks[0].keys())
    merged = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in keys}
    # Deterministic deduplication by sample_hash (per-source-image ID in AFDSHD01,
    # so multi-draw kinds keep 1 i.i.d. tuple per unique source image).
    _, uniq_idx = np.unique(merged["sample_hash"], return_index=True)
    uniq_idx.sort()
    if uniq_idx.size < merged["x"].shape[0]:
        merged = {k: v[uniq_idx] for k, v in merged.items()}
    if max_samples is not None and merged["x"].shape[0] > max_samples:
        rng = np.random.default_rng(seed)
        sel = rng.choice(merged["x"].shape[0], size=max_samples, replace=False)
        sel.sort()
        merged = {k: v[sel] for k, v in merged.items()}
    merged["meta_split"] = np.array(split)
    merged["meta_kind"] = np.array(kind)
    merged["meta_features"] = np.array(features)
    if kind == "scenenet" and str(anchor_mode) != "legacy_2m":
        merged["meta_anchor_mode"] = np.array(str(anchor_mode))
    return merged


def _load_and_merge_caches(paths: Sequence[str | Path], *, expected_split_prefix: str) -> dict[str, Any]:
    assert_not_holdout(paths=paths)
    import numpy as np
    parts: list[dict[str, Any]] = []
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        sp = str(d.get("meta_split", ""))
        assert_not_holdout(split=sp)
        if expected_split_prefix and expected_split_prefix not in sp:
            raise bench.SplitHygieneError(f"cache {p} has split {sp!r}, expected {expected_split_prefix!r}")
        parts.append(d)
    arr_keys = [k for k in parts[0] if not k.startswith("meta_")]
    if len(parts) == 1:
        merged = {k: parts[0][k] for k in arr_keys}
    else:
        merged = {k: np.concatenate([d[k] for d in parts], axis=0) for k in arr_keys}
    anc_modes = {str(d["meta_anchor_mode"]) for d in parts if "meta_anchor_mode" in d}
    has_all_anc = len(anc_modes) == 1 and all("meta_anchor_mode" in d for d in parts)
    parts.clear()
    _, uniq_idx = np.unique(merged["sample_hash"], return_index=True)
    uniq_idx.sort()
    n_dups = int(merged["x"].shape[0] - uniq_idx.size)
    if n_dups > 0:
        merged = {k: v[uniq_idx] for k, v in merged.items()}
    merged["_dedup_dropped"] = n_dups
    if has_all_anc:
        merged["_meta_anchor_mode"] = next(iter(anc_modes))
    return merged


def mlp_moe_dims(in_dim: int, target_active: int, num_experts: int) -> dict[str, int]:
    """Solve hidden width ``h`` so active params closely match ``target_active``."""
    k = max(1, int(num_experts))
    rk = k if k > 1 else 0
    # active = 4*h^2 + (in_dim + 6 + rk)*h + 2 + rk
    b = in_dim + 6 + rk
    c = 2 + rk - target_active
    disc = max(0.0, b * b - 16.0 * c)
    h = max(8, int(round((-b + math.sqrt(disc)) / 8.0)))
    d_ff = 2 * h
    stem_p = in_dim * h + h
    router_p = (h * k + k) if k > 1 else 0
    one_exp_p = h * d_ff + d_ff + d_ff * h + h
    head_p = 2 * h + 2
    active_p = stem_p + router_p + one_exp_p + head_p
    total_p = stem_p + router_p + k * one_exp_p + head_p
    active_macs = in_dim * h + (h * k if k > 1 else 0) + 2 * h * d_ff + 2 * h
    return {
        "in_dim": in_dim,
        "hidden": h,
        "d_ff": d_ff,
        "num_experts": k,
        "active_params": active_p,
        "total_params": total_p,
        "active_macs": active_macs,
    }


def conv_dims(img_shape: tuple[int, int, int], aux_dim: int, target_active: int) -> dict[str, int]:
    """Solve base channel width ``c`` for a 4-stage stride-2 3x3 ConvNet."""
    h0, w0, c0 = img_shape

    def _count(c: int) -> tuple[int, int]:
        chs = (c, 2 * c, 4 * c, 4 * c)
        ci, hh, ww = c0, h0, w0
        params = 0
        macs = 0
        for co in chs:
            hh = (hh + 1) // 2
            ww = (ww + 1) // 2
            params += 9 * ci * co + co
            macs += hh * ww * 9 * ci * co
            ci = co
        fc_in = ci + aux_dim
        fc_h = max(16, 2 * c)
        params += fc_in * fc_h + fc_h + fc_h * 2 + 2
        macs += fc_in * fc_h + fc_h * 2
        return params, macs

    best_c = 4
    best_err = float("inf")
    for c in range(4, 96, 2):
        p, _ = _count(c)
        err = abs(p - target_active)
        if err < best_err:
            best_err = err
            best_c = c
    p, m = _count(best_c)
    return {
        "base_c": best_c,
        "hidden": 4 * best_c,
        "fc_h": max(16, 2 * best_c),
        "num_experts": 1,
        "active_params": p,
        "total_params": p,
        "active_macs": m,
    }


def default_steps_for_n(n_train: int, *, arch: str = "mlp", step_scale: float = 1.0) -> int:
    """Matched-convergence step schedule (avoids under-training small or large N)."""
    if n_train <= 512:
        base = 1600
    elif n_train <= 2048:
        base = 2400
    elif n_train <= 8192:
        base = 3200
    elif n_train <= 32768:
        base = 5120
    else:
        base = 10240
    if arch in ("conv", "physics_res"):
        base = max(800, base // 2)
    return max(80, int(round(base * step_scale)))


def _compute_laplace_metrics(
    np: Any,
    mu_um: Any,
    b_um: Any,
    y_um: Any,
    *,
    defocus_scale_um: float,
    fl_def_um: float,
    ev: Any | None = None,
    depth_kind: Any | None = None,
) -> dict[str, Any]:
    err = np.abs(mu_um - y_um).astype(np.float64)
    b = np.maximum(b_um.astype(np.float64), 1e-3)
    r_norm = np.sqrt((err / defocus_scale_um) ** 2 + af_train.LAPLACE_EPS)
    b_norm = b / defocus_scale_um
    nll = float(np.mean(r_norm / b_norm + np.log(b_norm)))
    z = err / b
    diffs = []
    signed = []
    for q in ECE_QUANTILES:
        thr = -math.log(1.0 - q)
        cov = float(np.mean(z <= thr))
        diffs.append(abs(cov - q))
        signed.append(q - cov)  # > 0 => overconfident, < 0 => underconfident
    ece = float(sum(diffs) / len(diffs))
    bias = float(sum(signed) / len(signed))
    out_mask = err > fl_def_um
    conf_out_mask = out_mask & (z > 3.0)
    res: dict[str, Any] = {
        "mae_um": float(np.mean(err)),
        "medae_um": float(np.median(err)),
        "p90_ae_um": float(np.percentile(err, 90.0)),
        "nll": nll,
        "ece": ece,
        "ece_signed_bias": bias,
        "ece_dir": "over" if bias >= 0.0 else "under",
        "mean_z": float(np.mean(z)),
        "cov_3b": float(np.mean(z <= 3.0)),
        "outlier_rate": float(np.mean(out_mask)),
        "confident_outlier_rate": float(np.mean(conf_out_mask)),
    }
    if ev is not None:
        slices: dict[str, float | None] = {}
        for name, m in (
            ("ev_le_m2", ev <= -2.0),
            ("ev_mid", (ev > -2.0) & (ev <= 4.0)),
            ("ev_gt_4", ev > 4.0),
            ("near_200um", np.abs(y_um) <= 200.0),
            ("far_200um", np.abs(y_um) > 200.0),
        ):
            slices[name] = float(np.mean(err[m])) if np.any(m) else None
        if depth_kind is not None:
            for dk in sorted(int(v) for v in np.unique(depth_kind)):
                m = depth_kind == dk
                if int(np.sum(m)) >= 16:
                    slices[f"depth_kind_{dk}"] = float(np.mean(err[m]))
        res["slice_mae_um"] = slices
    return res


def _binary_auroc_np(np: Any, scores: Any, labels_bin: Any) -> float | None:
    """Exact tie-aware Mann-Whitney AUROC; returns None if degenerate."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels_bin, dtype=bool).ravel()
    n_pos = int(np.sum(y))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    ss = np.sort(s)
    sp = s[y]
    left = np.searchsorted(ss, sp, side="left")
    right = np.searchsorted(ss, sp, side="right")
    pos_sum = float(np.sum(0.5 * (left + right - 1.0) + 1.0))
    return float((pos_sum - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg))


def _compute_subject_occ_metrics(
    np: Any,
    mu_um: Any,
    b_um: Any,
    b_cal_um: Any,
    y_um: Any,
    *,
    fg_logits: Any | None,
    fg_tiles16: Any | None,
    tile_defocus_um16: Any | None,
    obs_tile_mu_um16: Any | None,
    is_bimodal: Any,
    defocus_scale_um: float,
    fl_def_um: float,
) -> dict[str, Any]:
    """Compute H4 4x4 FG-tile selection and bimodal/unimodal defocus metrics."""
    bim = np.asarray(is_bimodal, dtype=np.uint8) > 0
    n_tot = int(bim.size)
    n_bim = int(np.sum(bim))
    out: dict[str, Any] = {
        "n_total": n_tot,
        "n_bimodal": n_bim,
        "bimodal_frac": float(n_bim / max(1, n_tot)),
    }
    if n_bim >= 8:
        mb_raw = _compute_laplace_metrics(
            np, mu_um[bim], b_um[bim], y_um[bim],
            defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um,
        )
        mb_cal = _compute_laplace_metrics(
            np, mu_um[bim], b_cal_um[bim], y_um[bim],
            defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um,
        )
        out.update({
            "bimodal_mae_um": mb_raw["mae_um"],
            "bimodal_medae_um": mb_raw["medae_um"],
            "bimodal_p90_ae_um": mb_raw["p90_ae_um"],
            "bimodal_nll": mb_raw["nll"],
            "bimodal_ece": mb_raw["ece"],
            "bimodal_outlier_rate": mb_raw["outlier_rate"],
            "bimodal_confident_outlier_rate": mb_raw["confident_outlier_rate"],
            "bimodal_nll_cal": mb_cal["nll"],
            "bimodal_ece_cal": mb_cal["ece"],
            "bimodal_ece_cal_dir": mb_cal["ece_dir"],
            "bimodal_confident_outlier_rate_cal": mb_cal["confident_outlier_rate"],
        })
    uni = ~bim
    if int(np.sum(uni)) >= 8:
        out["unimodal_mae_um"] = float(np.mean(np.abs(mu_um[uni] - y_um[uni])))
    if fg_tiles16 is not None and tile_defocus_um16 is not None and n_bim >= 8:
        fg_b = np.clip(np.asarray(fg_tiles16[bim], dtype=np.float64), 0.0, 1.0)
        td_b = np.asarray(tile_defocus_um16[bim], dtype=np.float64)
        bg_w = 1.0 - fg_b
        bg_s = np.sum(bg_w, axis=1)
        has_bg = bg_s > 0.25
        if np.any(has_bg):
            bg_mu = np.sum(bg_w[has_bg] * td_b[has_bg], axis=1) / bg_s[has_bg]
            mu_h = np.asarray(mu_um[bim][has_bg], dtype=np.float64)
            y_h = np.asarray(y_um[bim][has_bg], dtype=np.float64)
            out["bimodal_bg_lock_rate"] = float(np.mean(np.abs(mu_h - bg_mu) < np.abs(mu_h - y_h)))
            out["bimodal_mean_fg_bg_sep_um"] = float(np.mean(np.abs(y_h - bg_mu)))
    if fg_logits is not None and fg_tiles16 is not None:
        z = np.asarray(fg_logits, dtype=np.float64)
        yt = np.clip(np.asarray(fg_tiles16, dtype=np.float64), 0.0, 1.0)
        bce = np.maximum(z, 0.0) - z * yt + np.log1p(np.exp(-np.abs(z)))
        prob = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
        pred_b = prob >= 0.5
        true_b = yt >= 0.5
        inter = float(np.sum(pred_b & true_b))
        union = float(np.sum(pred_b | true_b))
        out["fg_bce"] = float(np.mean(bce))
        out["fg_iou"] = float(inter / union) if union > 0.0 else 1.0
        out["fg_auroc"] = _binary_auroc_np(np, prob, true_b)
        if n_bim >= 8:
            ib = float(np.sum(pred_b[bim] & true_b[bim]))
            ub = float(np.sum(pred_b[bim] | true_b[bim]))
            out["bimodal_fg_bce"] = float(np.mean(bce[bim]))
            out["bimodal_fg_iou"] = float(ib / ub) if ub > 0.0 else 1.0
            out["bimodal_fg_auroc"] = _binary_auroc_np(np, prob[bim], true_b[bim])
            if obs_tile_mu_um16 is not None:
                ot = np.asarray(obs_tile_mu_um16[bim], dtype=np.float64)
                pw = prob[bim]
                ps = np.sum(pw, axis=1)
                sel_mu = np.where(ps > 1e-6, np.sum(pw * ot, axis=1) / np.maximum(ps, 1e-6), np.mean(ot, axis=1))
                out["bimodal_tile_weighted_mae_um"] = float(np.mean(np.abs(sel_mu - y_um[bim])))
                out["bimodal_tile_uniform_mae_um"] = float(np.mean(np.abs(np.mean(ot, axis=1) - y_um[bim])))
            if tile_defocus_um16 is not None:
                td = np.asarray(tile_defocus_um16[bim], dtype=np.float64)
                pw = prob[bim]
                ps = np.sum(pw, axis=1)
                sel_td = np.where(ps > 1e-6, np.sum(pw * td, axis=1) / np.maximum(ps, 1e-6), np.mean(td, axis=1))
                out["bimodal_mask_on_gt_tiles_mae_um"] = float(np.mean(np.abs(sel_td - y_um[bim])))
                out["bimodal_uniform_on_gt_tiles_mae_um"] = float(np.mean(np.abs(np.mean(td, axis=1) - y_um[bim])))
    return out


def _format_recipe_key(
    depth_policy: str,
    loss_kind: str,
    sigma_cal: str,
    student_t_df: float = 4.0,
    recipe_tag: str = "",
    early_stop: str = "nll",
) -> str:
    if recipe_tag:
        return recipe_tag
    if depth_policy == "all" and loss_kind == "laplace" and sigma_cal == "temp" and early_stop == "nll":
        return "default"
    lk = loss_kind if (loss_kind != "student_t" or abs(student_t_df - 4.0) < 1e-6) else f"student_t{student_t_df:g}"
    base = f"{depth_policy}+{lk}+{sigma_cal}"
    return base if early_stop == "nll" else f"{base}+es_{early_stop}"


def _train_one_jax(
    *,
    jax: Any,
    jnp: Any,
    np: Any,
    profile: ac.CameraProfile,
    kind: str,
    features: str,
    arch: str,
    x_tr: Any,
    y_tr_um: Any,
    x_sel: Any,
    y_sel_um: Any,
    x_ev: Any,
    y_ev_um: Any,
    ev_ev: Any,
    dk_ev: Any,
    img_tr: Any | None,
    img_sel: Any | None,
    img_ev: Any | None,
    target_active: int,
    num_experts: int,
    quant: str,
    seed: int,
    batch_size: int,
    total_steps: int,
    defocus_scale_um: float,
    fl_def_um: float,
    weight_decay: float = 1e-2,
    moe_aux_weight: float = 0.02,
    dk_tr: Any | None = None,
    dk_sel: Any | None = None,
    nom_opt_tr_um: Any | None = None,
    anc_mu_tr_um: Any | None = None,
    anc_sig_tr_um: Any | None = None,
    cond_tr: Any | None = None,
    anc_mu_sel_um: Any | None = None,
    anc_sig_sel_um: Any | None = None,
    cond_sel: Any | None = None,
    anc_mu_ev_um: Any | None = None,
    anc_sig_ev_um: Any | None = None,
    cond_ev: Any | None = None,
    depth_policy: str = "all",
    rel_aux_weight: float = 0.25,
    loss_kind: str = "laplace",
    student_t_df: float = 4.0,
    sigma_cal: str = "temp",
    moe_init: str = "cold",
    moe_warmup_frac: float = 0.5,
    moe_anchor_l2: float = 1e-2,
    recipe_tag: str = "",
    early_stop: str = "nll",
    fg_tiles_tr: Any | None = None,
    fg_tiles_ev: Any | None = None,
    is_bimodal_tr: Any | None = None,
    is_bimodal_ev: Any | None = None,
    tile_defocus_ev: Any | None = None,
    obs_tile_mu_ev: Any | None = None,
    fg_bce_weight: float = 0.5,
    stack_k_used_ev: Any | None = None,
    extra_stack_frames_ev: Any | None = None,
    extra_stack_ms_ev: Any | None = None,
    extra_pair_ms_ev: Any | None = None,
    pair_used_ev: Any | None = None,
    stack_k_cap: int = 1,
    pair_mode: str = ac.PairMode.PRIOR_ONLY.value,
    base_c_override: int | None = None,
    anchor_mode: str = "legacy_2m",
    debias_mode: str = "none",
    debias_spec: ag4.DebiasWeightSpec | None = None,
    sample_weights_tr: Any | None = None,
    sample_weights_sel: Any | None = None,
    sample_weights_ev: Any | None = None,
    source_stratum_ev: Any | None = None,
    subj_depth_ev: Any | None = None,
    group_hash_sel: Any | None = None,
    group_hash_ev: Any | None = None,
    policy_action_tr: Any | None = None,
    policy_action_sel: Any | None = None,
    policy_action_ev: Any | None = None,
    policy_fl_def_ev: Any | None = None,
    has_phase_ev: Any | None = None,
    policy_ce_weight: float = 0.5,
    cost_model: str = "legacy",
    export_afqw_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train one ``(N, P_active, K, quant)`` model to convergence in pure JAX."""
    t0 = time.perf_counter()
    n_tr = int(x_tr.shape[0])
    dpol = ac.DepthPolicy(depth_policy)
    lk = ac.LossKind(loss_kind)
    cal_mode = ac.SigmaCalMode(sigma_cal)
    es_mode = ac.EarlyStopMetric(early_stop)
    mi = ac.MoeInitMode(moe_init)
    is_subj_occ = kind == "subject_occ"
    is_policy = kind == "policy"
    recipe = _format_recipe_key(str(dpol), str(lk), str(cal_mode), student_t_df, recipe_tag, str(es_mode))

    # Standardize strictly on this N-subset's training features (zero val leakage).
    mean = x_tr.mean(axis=0, keepdims=True)
    std = np.maximum(x_tr.std(axis=0, keepdims=True), 1e-4)
    x_tr_n = np.clip((x_tr - mean) / std, -10.0, 10.0).astype(np.float32)
    x_sel_n = np.clip((x_sel - mean) / std, -10.0, 10.0).astype(np.float32)
    x_ev_n = np.clip((x_ev - mean) / std, -10.0, 10.0).astype(np.float32)
    y_tr_n = (y_tr_um / defocus_scale_um).astype(np.float32)

    dk_tr_arr = np.ones((n_tr,), dtype=np.int32) if dk_tr is None else np.asarray(dk_tr, dtype=np.int32)
    m_met_b, m_rel_b = ac.depth_kind_masks_np(np, dk_tr_arr, dpol)
    n_tr_metric = int(m_met_b.sum())
    n_tr_rel = int(m_rel_b.sum())
    if n_tr_metric == 0:
        raise ValueError(f"0 metric training samples under depth_policy={dpol!s} (n_tr={n_tr})")
    m_met_tr = m_met_b.astype(np.float32)
    has_sw = sample_weights_tr is not None and str(debias_mode) != "none"
    if has_sw:
        m_met_tr = (m_met_tr * np.asarray(sample_weights_tr, dtype=np.float32)).astype(np.float32)
    m_rel_tr = m_rel_b.astype(np.float32)
    nom_opt_tr_n = (
        np.zeros((n_tr,), dtype=np.float32)
        if nom_opt_tr_um is None
        else (np.asarray(nom_opt_tr_um, dtype=np.float32) / defocus_scale_um)
    )

    fq_w, fq_b = af_train.make_ste_quantizers(jax, jnp)
    key = jax.random.key(seed)
    use_spatial = arch in ("conv", "physics_res")
    use_warm = arch in ("mlp", "physics_res") and num_experts > 1 and mi == ac.MoeInitMode.WARM_RESIDUAL
    unit_gate = bool(use_warm)

    def _he(k: Any, shape: tuple[int, ...], fan_in: int) -> Any:
        return jax.random.normal(k, shape, dtype=jnp.float32) * math.sqrt(2.0 / max(1, fan_in))

    if arch == "mlp":
        dims: dict[str, Any] = mlp_moe_dims(int(x_tr_n.shape[1]), target_active, num_experts)
        h, d_ff, k_exp = dims["hidden"], dims["d_ff"], dims["num_experts"]
        ks = jax.random.split(key, 6)
        params: dict[str, Any] = {
            "stem_w": _he(ks[0], (h, dims["in_dim"]), dims["in_dim"]),
            "stem_b": jnp.zeros((h,), dtype=jnp.float32),
            "e1_w": _he(ks[1], (k_exp, d_ff, h), h),
            "e1_b": jnp.zeros((k_exp, d_ff), dtype=jnp.float32),
            "e2_w": _he(ks[2], (k_exp, h, d_ff), d_ff) * 0.5,
            "e2_b": jnp.zeros((k_exp, h), dtype=jnp.float32),
            "head_w": _he(ks[3], (2, h), h) * 0.1,
            "head_b": jnp.array([0.0, 0.0], dtype=jnp.float32),
        }
        if k_exp > 1:
            params["router_w"] = _he(ks[4], (k_exp, h), h) * 0.1
            params["router_b"] = jnp.zeros((k_exp,), dtype=jnp.float32)
        decay_mask = {name: name.endswith("_w") for name in params}

        def _forward(
            p: Mapping[str, Any], xb: Any, _ib: Any, _cb: Any, _am: Any, _al: Any,
            use_qat: bool, dense_warmup: bool,
        ) -> tuple[Any, Any, Any]:
            qw = (lambda w: fq_w(w, 127.0)) if use_qat else (lambda w: w)
            qb = fq_b if use_qat else (lambda b: b)
            h1 = jax.nn.relu(xb @ qw(p["stem_w"]).T + qb(p["stem_b"]))
            e1w, e1b = qw(p["e1_w"]), qb(p["e1_b"])
            e2w, e2b = qw(p["e2_w"]), qb(p["e2_b"])
            if k_exp == 1 or dense_warmup:
                eh = jax.nn.relu(h1 @ e1w[0].T + e1b[0])
                h2 = h1 + (eh @ e2w[0].T + e2b[0])
                aux = jnp.float32(0.0)
                top_i = jnp.zeros((xb.shape[0], 1), dtype=jnp.int32)
            else:
                logits = h1 @ qw(p["router_w"]).T + qb(p["router_b"])
                probs = jax.nn.softmax(logits, axis=-1)
                top_v, top_i = jax.lax.top_k(probs, 1)
                gate = (1.0 + (top_v - jax.lax.stop_gradient(top_v))) if unit_gate else top_v
                oh = jax.nn.one_hot(top_i[:, 0], k_exp, dtype=jnp.float32)
                # Exact top-1 sparse output & zero gradient to unselected experts,
                # avoiding B x H x H gather copies on CPU BLAS.
                eh = jax.nn.relu(jnp.einsum("bh,kdh->bkd", h1, e1w) + e1b[None, :, :])
                eo = jnp.einsum("bkd,khd->bkh", eh, e2w) + e2b[None, :, :]
                sel = jnp.einsum("bkh,bk->bh", eo, oh)
                h2 = h1 + gate * sel
                f_e = jax.lax.stop_gradient(jnp.mean(oh, axis=0))
                p_e = jnp.mean(probs, axis=0)
                aux = jnp.float32(moe_aux_weight * k_exp) * jnp.sum(f_e * p_e)
            out = h2 @ qw(p["head_w"]).T + qb(p["head_b"])
            return out, aux, top_i
    elif arch == "conv":
        if img_tr is None or img_sel is None or img_ev is None:
            raise ValueError("--arch conv requires cached images (--include-images)")
        if num_experts != 1:
            raise ValueError("--arch conv only supports K=1")
        aux_dim = int(x_tr_n.shape[1])
        dims = conv_dims(tuple(int(d) for d in img_tr.shape[1:]), aux_dim, target_active)
        c = dims["base_c"]
        chs = (c, 2 * c, 4 * c, 4 * c)
        ks = jax.random.split(key, 8)
        params = {}
        ci = int(img_tr.shape[3])
        for si, co in enumerate(chs):
            params[f"c{si}_w"] = _he(ks[si], (co, 3, 3, ci), 9 * ci)
            params[f"c{si}_b"] = jnp.zeros((co,), dtype=jnp.float32)
            ci = co
        fc_h = dims["fc_h"]
        params["fc_w"] = _he(ks[4], (fc_h, ci + aux_dim), ci + aux_dim)
        params["fc_b"] = jnp.zeros((fc_h,), dtype=jnp.float32)
        params["head_w"] = _he(ks[5], (2, fc_h), fc_h) * 0.1
        params["head_b"] = jnp.zeros((2,), dtype=jnp.float32)
        decay_mask = {name: name.endswith("_w") for name in params}
        k_exp = 1

        def _forward(
            p: Mapping[str, Any], xb: Any, ib: Any, _cb: Any, _am: Any, _al: Any,
            use_qat: bool, _dense_warmup: bool,
        ) -> tuple[Any, Any, Any]:
            qb = fq_b if use_qat else (lambda b: b)
            z = ib.astype(jnp.float32) / 255.0 - 0.5
            for si in range(4):
                w = p[f"c{si}_w"]
                if use_qat:
                    w = fq_w(w.reshape(w.shape[0], -1), 127.0).reshape(w.shape)
                z = jax.lax.conv_general_dilated(
                    z, w, window_strides=(2, 2), padding="SAME",
                    dimension_numbers=("NHWC", "OHWI", "NHWC"),
                )
                z = jax.nn.relu(z + qb(p[f"c{si}_b"])[None, None, None, :])
            pooled = jnp.mean(z, axis=(1, 2))
            cat = jnp.concatenate([pooled, xb], axis=-1)
            fc_w = fq_w(p["fc_w"], 127.0) if use_qat else p["fc_w"]
            hd_w = fq_w(p["head_w"], 127.0) if use_qat else p["head_w"]
            hf = jax.nn.relu(cat @ fc_w.T + qb(p["fc_b"]))
            out = hf @ hd_w.T + qb(p["head_b"])
            return out, jnp.float32(0.0), jnp.zeros((xb.shape[0], 1), dtype=jnp.int32)
    elif arch == "physics_res":
        if (
            img_tr is None or img_sel is None or img_ev is None
            or anc_mu_tr_um is None or anc_sig_tr_um is None or cond_tr is None
            or anc_mu_sel_um is None or anc_sig_sel_um is None or cond_sel is None
            or anc_mu_ev_um is None or anc_sig_ev_um is None or cond_ev is None
        ):
            raise ValueError("--arch physics_res requires --features physics* and cached spatial tensors (--include-images)")
        if features not in ac.AFDS_PHYSICS_FEATURE_MODES:
            raise ValueError(f"--arch physics_res requires physics feature mode, got {features!r}")
        out_dim_pr = (
            ac.SUBJECT_OCC_OUT_DIM if is_subj_occ
            else (ac.POLICY_OUT_DIM if is_policy else 2)
        )
        dims = ac.physics_res_dims(
            kind, int(x_tr_n.shape[1]), tuple(int(d) for d in img_tr.shape[1:]),
            target_active, num_experts=num_experts, top_k=1, out_dim=out_dim_pr,
            cond_dim=int(cond_tr.shape[1]), feature_mode=features,
            base_c_override=base_c_override,
        )
        k_exp = int(dims["num_experts"])
        params, decay_mask = af_train.init_physics_res_params_jax(jax, jnp, dims, key)

        def _forward(
            p: Mapping[str, Any], xb: Any, ib: Any, cb: Any, am: Any, al: Any,
            use_qat: bool, dense_warmup: bool,
        ) -> tuple[Any, Any, Any]:
            return af_train.forward_physics_res_jax(
                jax, jnp, jax.lax, p, dims, xb, ib, cb, am, al,
                use_qat=use_qat, quant_mode=ac.QuantMode.INT8, fq_w=fq_w, fq_b=fq_b,
                moe_aux_weight=moe_aux_weight, dense_warmup=dense_warmup,
                unit_gate_top1=unit_gate,
            )
    else:
        raise ValueError(f"unsupported arch {arch!r}")

    base_lr = 2.0e-3 * ((32000.0 / max(4000.0, float(dims["active_params"]))) ** 0.20)
    warmup = max(20, total_steps // 20)
    min_lr_ratio = 0.05
    n_chunks = 16
    chunk_steps = max(1, total_steps // n_chunks)
    total_steps = chunk_steps * n_chunks
    qat_start = (total_steps // 2) if quant == "int8" else (total_steps + 1)
    if use_warm and moe_warmup_frac > 0.0:
        wm_chunks = max(1, min(n_chunks - 2, int(round(n_chunks * moe_warmup_frac))))
        if quant == "int8":
            wm_chunks = min(wm_chunks, n_chunks // 2)
        moe_warmup_steps = wm_chunks * chunk_steps
    else:
        moe_warmup_steps = 0

    def _prep_anc(mu_a: Any | None, sig_a: Any | None) -> tuple[Any | None, Any | None]:
        if mu_a is None or sig_a is None:
            return None, None
        return (
            (np.asarray(mu_a, dtype=np.float32) / defocus_scale_um),
            np.clip(
                np.log(np.maximum(np.asarray(sig_a, dtype=np.float32), 1e-3) / defocus_scale_um),
                ac.LOG_SIGMA_MIN, ac.LOG_SIGMA_MAX,
            ).astype(np.float32),
        )

    am_tr_n, al_tr_n = _prep_anc(anc_mu_tr_um, anc_sig_tr_um)
    am_sel_n, al_sel_n = _prep_anc(anc_mu_sel_um, anc_sig_sel_um)
    am_ev_n, al_ev_n = _prep_anc(anc_mu_ev_um, anc_sig_ev_um)
    dummy_f = jnp.zeros((1,), dtype=jnp.float32)

    x_tr_j = jnp.asarray(x_tr_n)
    y_tr_j = jnp.asarray(y_tr_n)
    m_met_j = jnp.asarray(m_met_tr)
    m_rel_j = jnp.asarray(m_rel_tr)
    nom_opt_j = jnp.asarray(nom_opt_tr_n)
    img_tr_j = jnp.asarray(img_tr) if (use_spatial and img_tr is not None) else jnp.zeros((1,), dtype=jnp.uint8)
    cond_tr_j = jnp.asarray(cond_tr, dtype=jnp.float32) if (arch == "physics_res" and cond_tr is not None) else dummy_f
    am_tr_j = jnp.asarray(am_tr_n) if (arch == "physics_res" and am_tr_n is not None) else dummy_f
    al_tr_j = jnp.asarray(al_tr_n) if (arch == "physics_res" and al_tr_n is not None) else dummy_f
    if is_subj_occ and arch == "physics_res" and fg_bce_weight > 0.0 and fg_tiles_tr is None:
        raise ValueError("subject_occ physics_res with fg_bce_weight > 0 requires fg_tiles_tr")
    has_fg = bool(is_subj_occ and arch == "physics_res" and fg_tiles_tr is not None and fg_bce_weight > 0.0)
    fg_tr_j = jnp.asarray(fg_tiles_tr, dtype=jnp.float32) if has_fg else dummy_f
    bim_tr_j = (
        jnp.asarray(is_bimodal_tr, dtype=jnp.float32)
        if (has_fg and is_bimodal_tr is not None)
        else (jnp.zeros((n_tr,), dtype=jnp.float32) if has_fg else dummy_f)
    )
    if is_policy and arch == "physics_res" and policy_ce_weight > 0.0 and policy_action_tr is None:
        raise ValueError("kind='policy' with policy_ce_weight > 0 requires policy_action_tr")
    has_pol = is_policy and arch == "physics_res" and policy_action_tr is not None and policy_ce_weight > 0.0
    pol_tr_j = jnp.asarray(policy_action_tr, dtype=jnp.int32) if has_pol else jnp.zeros((1,), dtype=jnp.int32)
    # policy predicts unsigned |defocus|, so signed (mu + nom_opt) relative-depth aux does not apply.
    has_rel = n_tr_rel > 0 and rel_aux_weight > 0.0 and not is_policy
    all_metric = (n_tr_metric == n_tr) and not has_sw
    active_mask_b = m_met_b | m_rel_b if has_rel else m_met_b
    active_idx_np = np.flatnonzero(active_mask_b).astype(np.int32)
    n_active = int(active_idx_np.size)
    all_active = n_active == n_tr
    active_idx_j = jnp.asarray(active_idx_np) if not all_active else jnp.zeros((1,), dtype=jnp.int32)
    eff_anc_l2 = float(moe_anchor_l2) if use_warm else 0.0
    moe_anchor: dict[str, Any] = (
        {
            "e1w": jnp.zeros_like(params["e1_w"][0]),
            "e1b": jnp.zeros_like(params["e1_b"][0]),
            "e2w": jnp.zeros_like(params["e2_w"][0]),
            "e2b": jnp.zeros_like(params["e2_b"][0]),
        }
        if (k_exp > 1 and "e1_w" in params)
        else {}
    )

    def _make_chunk_fn(use_qat: bool, dense_warmup: bool) -> Any:
        def _loss(
            p: Mapping[str, Any], xb: Any, ib: Any, cb: Any, am: Any, al: Any,
            yb: Any, mm: Any, mr: Any, no: Any, fgb: Any, bimb: Any, polb: Any, anc: Mapping[str, Any],
        ) -> tuple[Any, Any]:
            out, aux, _ = _forward(p, xb, ib, cb, am, al, use_qat, dense_warmup)
            s = jnp.clip(out[:, 1], ac.LOG_SIGMA_MIN, ac.LOG_SIGMA_MAX)
            nll_v = af_train.heteroscedastic_nll_jax(
                jnp, out[:, 0], s, yb, loss_kind=lk, student_t_df=student_t_df,
            )
            if all_metric:
                nll = jnp.mean(nll_v)
            else:
                mc = jnp.sum(mm)
                nll = jnp.where(mc > 0.0, jnp.sum(nll_v * mm) / jnp.maximum(mc, 1.0), jnp.float32(0.0))
            tot = nll + aux
            if has_rel:
                tot = tot + jnp.float32(rel_aux_weight) * af_train.scale_shift_aligned_loss_jax(
                    jnp, out[:, 0] + no, yb + no, mr,
                )
            if has_fg:
                tot = tot + jnp.float32(fg_bce_weight) * af_train.fg_tile_bce_jax(
                    jnp, out[:, 2 : 2 + ac.SUBJECT_OCC_TILES], fgb,
                    is_bimodal=bimb, valid=None if all_metric else mm,
                )
            if has_pol:
                tot = tot + jnp.float32(policy_ce_weight) * ag4.policy_action_ce_jax(
                    jnp, out[:, 2 : 2 + ac.POLICY_NUM_ACTIONS], polb,
                    valid=None if all_metric else mm,
                )
            if use_warm and not dense_warmup and eff_anc_l2 > 0.0:
                tot = tot + af_train.moe_anchor_l2_jax(
                    jnp, p["e1_w"], p["e1_b"], p["e2_w"], p["e2_b"], anc, jnp.float32(eff_anc_l2),
                )
            return tot, nll

        vg = jax.value_and_grad(_loss, has_aux=True)

        @jax.jit
        def _run_chunk(p: Any, m: Any, v: Any, step0: Any, rng_k: Any, anc: Any, bufs: Any) -> Any:
            bx, by, bi, bc, bam, bal, bmm, bmr, bno, baidx, bfg, bbim, bpol = bufs

            def _body(i: Any, carry: Any) -> Any:
                pc, mc, vc, rk, acc = carry
                st = step0 + i
                rk, sk = jax.random.split(rk)
                if all_active:
                    idx = jax.random.randint(sk, (batch_size,), 0, n_tr)
                else:
                    idx = baidx[jax.random.randint(sk, (batch_size,), 0, n_active)]
                xb = bx[idx]
                yb = by[idx]
                ib = bi[idx] if use_spatial else bi
                cb = bc[idx] if arch == "physics_res" else dummy_f
                am = bam[idx] if arch == "physics_res" else dummy_f
                al = bal[idx] if arch == "physics_res" else dummy_f
                mm = dummy_f if all_metric else bmm[idx]
                mr = bmr[idx] if has_rel else dummy_f
                no = bno[idx] if has_rel else dummy_f
                fgb = bfg[idx] if has_fg else dummy_f
                bimb = bbim[idx] if has_fg else dummy_f
                polb = bpol[idx] if has_pol else bpol
                (_, nll), grads = vg(pc, xb, ib, cb, am, al, yb, mm, mr, no, fgb, bimb, polb, anc)
                gnorm = jnp.sqrt(sum(jnp.sum(g * g) for g in jax.tree_util.tree_leaves(grads)) + 1e-12)
                gscale = jnp.minimum(1.0, 2.0 / gnorm)
                st_f = st.astype(jnp.float32) + 1.0
                warm_lr = base_lr * (st_f / float(warmup))
                prog = jnp.clip((st_f - float(warmup)) / max(1.0, float(total_steps - warmup)), 0.0, 1.0)
                cos_lr = base_lr * (min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + jnp.cos(math.pi * prog)))
                lr = jnp.where(st_f < float(warmup), warm_lr, cos_lr)
                bc1 = 1.0 - jnp.power(0.9, st_f)
                bc2 = 1.0 - jnp.power(0.999, st_f)
                new_p, new_m, new_v = {}, {}, {}
                for name in pc:
                    g = grads[name] * gscale
                    mn = 0.9 * mc[name] + 0.1 * g
                    vn = 0.999 * vc[name] + 0.001 * (g * g)
                    upd = (mn / bc1) / (jnp.sqrt(vn / bc2) + 1e-8)
                    wd = weight_decay if decay_mask[name] else 0.0
                    new_p[name] = pc[name] * (1.0 - lr * wd) - lr * upd
                    new_m[name] = mn
                    new_v[name] = vn
                return new_p, new_m, new_v, rk, acc + nll

            return jax.lax.fori_loop(0, chunk_steps, _body, (p, m, v, rng_k, jnp.float32(0.0)))

        return _run_chunk

    chunk_fns: dict[tuple[bool, bool], Any] = {}
    eval_qat = quant == "int8"

    def _make_pred_fn(dense_warmup: bool) -> Any:
        @jax.jit
        def _pred_batch(p: Any, xb: Any, ib: Any, cb: Any, am: Any, al: Any) -> tuple[Any, Any]:
            out, _, top_i = _forward(p, xb, ib, cb, am, al, eval_qat, dense_warmup)
            return out, top_i
        return _pred_batch

    pred_fns: dict[bool, Any] = {}

    def _pad0(arr: Any, pad: int) -> Any:
        if pad <= 0:
            return arr
        return np.pad(arr, [(0, pad)] + [(0, 0)] * (arr.ndim - 1))

    def _predict_all(
        p: Any, xa: Any, ia: Any | None,
        ca: Any | None = None, ama: Any | None = None, ala: Any | None = None,
        *, dense_warmup: bool = False, return_extra: bool = False,
    ) -> Any:
        pfn = pred_fns.get(dense_warmup)
        if pfn is None:
            pfn = _make_pred_fn(dense_warmup)
            pred_fns[dense_warmup] = pfn
        bs = 2048 if arch == "mlp" else 512
        outs = []
        cnt_tot = np.zeros((k_exp,), dtype=np.float64)
        n = int(xa.shape[0])
        for s0 in range(0, n, bs):
            s1 = min(n, s0 + bs)
            nb = s1 - s0
            pad = bs - nb
            xb = _pad0(xa[s0:s1], pad)
            ib_j = jnp.asarray(_pad0(ia[s0:s1], pad)) if (use_spatial and ia is not None) else img_tr_j
            if arch == "physics_res" and ca is not None and ama is not None and ala is not None:
                cb_j = jnp.asarray(_pad0(ca[s0:s1], pad), dtype=jnp.float32)
                am_j = jnp.asarray(_pad0(ama[s0:s1], pad), dtype=jnp.float32)
                al_j = jnp.asarray(_pad0(ala[s0:s1], pad), dtype=jnp.float32)
            else:
                cb_j = am_j = al_j = dummy_f
            ob, ti = pfn(p, jnp.asarray(xb), ib_j, cb_j, am_j, al_j)
            outs.append(np.asarray(ob)[:nb])
            # Mask out padded tail rows before tallying expert counts (exact routing audit).
            ti_valid = np.asarray(ti[:nb], dtype=np.int64).ravel()
            cnt_tot += np.bincount(ti_valid, minlength=k_exp)[:k_exp]
        cat = np.concatenate(outs, axis=0)
        mu_um = cat[:, 0] * defocus_scale_um
        ls = np.clip(cat[:, 1], ac.LOG_SIGMA_MIN, ac.LOG_SIGMA_MAX)
        b_um = np.exp(ls) * defocus_scale_um
        if return_extra:
            return mu_um, b_um, cnt_tot, (cat[:, 2:] if cat.shape[1] > 2 else None)
        return mu_um, b_um, cnt_tot

    zero_init_diff_um: float | None = None
    if arch == "physics_res" and anc_mu_ev_um is not None:
        zc = min(int(x_ev_n.shape[0]), 512)
        mu0, _, _ = _predict_all(
            params, x_ev_n[:zc], img_ev[:zc] if img_ev is not None else None,
            cond_ev[:zc] if cond_ev is not None else None,
            am_ev_n[:zc] if am_ev_n is not None else None,
            al_ev_n[:zc] if al_ev_n is not None else None,
            dense_warmup=use_warm,
        )
        zero_init_diff_um = float(np.max(np.abs(mu0 - np.asarray(anc_mu_ev_um[:zc], dtype=np.float32))))

    dk_sel_arr = np.ones((y_sel_um.shape[0],), dtype=np.int32) if dk_sel is None else np.asarray(dk_sel, dtype=np.int32)
    sel_dk1_mask = dk_sel_arr == int(ac.DepthKind.METRIC_NATIVE)
    sel_met_mask = np.isin(dk_sel_arr, [int(ac.DepthKind.METRIC_NATIVE), int(ac.DepthKind.TEACHER_METRIC)])
    sel_es_mask = sel_met_mask if (dpol != ac.DepthPolicy.ALL and int(sel_met_mask.sum()) >= 32) else np.ones_like(sel_met_mask, dtype=bool)
    ev_dk1_mask = np.asarray(dk_ev, dtype=np.int32) == int(ac.DepthKind.METRIC_NATIVE)

    def _sel_objective(mu_s: Any, b_s: Any) -> float:
        err_um = np.abs(mu_s[sel_es_mask] - y_sel_um[sel_es_mask])
        if es_mode == ac.EarlyStopMetric.MAE:
            return float(np.mean(err_um))
        d_s = (mu_s[sel_es_mask] - y_sel_um[sel_es_mask]) / defocus_scale_um
        b_es_um = np.maximum(b_s[sel_es_mask], 1e-6 * defocus_scale_um)
        if es_mode == ac.EarlyStopMetric.CAL_NLL:
            # Single-scalar temperature fitted strictly on val_sel removes raw-NLL
            # sigma-shrinkage bimodality while keeping val_eval completely untouched.
            cal_es = ac.fit_sigma_calibration(
                err_um.tolist(), b_es_um.tolist(), mode=ac.SigmaCalMode.TEMP,
                loss_kind=lk, student_t_df=student_t_df, fit_split="val_sel",
            )
            b_es_um = cal_es.apply_np(np, b_es_um)
        bn_s = np.maximum(b_es_um / defocus_scale_um, 1e-6)
        if lk == ac.LossKind.LAPLACE:
            r_s = np.sqrt(d_s * d_s + af_train.LAPLACE_EPS)
            return float(np.mean(r_s / bn_s + np.log(bn_s)))
        df = float(student_t_df)
        mad_f = ac.student_t_mad_factor(df)
        log_c = ac.student_t_log_norm(df)
        s_s = bn_s / mad_f
        return float(np.mean(log_c + np.log(s_s) + 0.5 * (df + 1.0) * np.log1p((d_s * d_s) / (df * s_s * s_s + 1e-12))))

    opt_m = {k: jnp.zeros_like(v) for k, v in params.items()}
    opt_v = {k: jnp.zeros_like(v) for k, v in params.items()}
    rng_k = jax.random.fold_in(key, 999)
    best_sel_nll = float("inf")
    best_step = 0
    best_params = params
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
            opt_m = dict(opt_m)
            opt_v = dict(opt_v)
            for ek in ("e1_w", "e1_b", "e2_w", "e2_b"):
                opt_m[ek] = jnp.zeros_like(opt_m[ek])
                opt_v[ek] = jnp.broadcast_to(opt_v[ek][0:1], opt_v[ek].shape).copy()
            for rk in ("router_w", "router_b"):
                opt_m[rk] = jnp.zeros_like(opt_m[rk])
                opt_v[rk] = jnp.zeros_like(opt_v[rk])
            upcycled = True
            if quant != "int8" or use_qat:
                mu_u, b_u, _ = _predict_all(params, x_sel_n, img_sel, cond_sel, am_sel_n, al_sel_n, dense_warmup=False)
                u_nll = _sel_objective(mu_u, b_u)
                if u_nll < best_sel_nll:
                    best_sel_nll = u_nll
                    best_step = st0
                    best_params = {k: np.array(v, copy=True) for k, v in params.items()}
        fn = chunk_fns.get((use_qat, dw))
        if fn is None:
            fn = _make_chunk_fn(use_qat, dw)
            chunk_fns[(use_qat, dw)] = fn
        params, opt_m, opt_v, rng_k, tr_acc = fn(
            params, opt_m, opt_v, jnp.int32(st0), rng_k, moe_anchor,
            (x_tr_j, y_tr_j, img_tr_j, cond_tr_j, am_tr_j, al_tr_j, m_met_j, m_rel_j, nom_opt_j, active_idx_j, fg_tr_j, bim_tr_j, pol_tr_j),
        )
        st_end = st0 + chunk_steps
        tr_curve.append(float(tr_acc) / chunk_steps)
        mu_s, b_s, _ = _predict_all(params, x_sel_n, img_sel, cond_sel, am_sel_n, al_sel_n, dense_warmup=dw)
        sel_nll = _sel_objective(mu_s, b_s)
        sel_curve.append(sel_nll)
        # Checkpoint only once QAT has started (for INT8) and after MoE upcycling (for warm_residual).
        if (quant != "int8" or use_qat) and (not dw) and sel_nll < best_sel_nll:
            best_sel_nll = sel_nll
            best_step = st_end
            best_params = {k: np.array(v, copy=True) for k, v in params.items()}

    best_p_j = {k: jnp.asarray(v) for k, v in best_params.items()}
    # Fit post-hoc sigma calibration strictly on val_sel (never touching val_eval).
    mu_s, b_s, _, extra_s = _predict_all(
        best_p_j, x_sel_n, img_sel, cond_sel, am_sel_n, al_sel_n,
        dense_warmup=False, return_extra=True,
    )
    sel_err = np.abs(mu_s - y_sel_um)
    cal_all = ac.fit_sigma_calibration(
        sel_err.tolist(), b_s.tolist(), mode=cal_mode,
        loss_kind=lk, student_t_df=student_t_df, fit_split="val_sel",
    )
    temp = float(cal_all.temp)
    cal_temp_all = (
        cal_all if cal_mode == ac.SigmaCalMode.TEMP
        else ac.fit_sigma_calibration(
            sel_err.tolist(), b_s.tolist(), mode=ac.SigmaCalMode.TEMP,
            loss_kind=lk, student_t_df=student_t_df, fit_split="val_sel",
        )
    )
    cal_iso_all = (
        cal_all if cal_mode == ac.SigmaCalMode.ISOTONIC
        else ac.fit_sigma_calibration(
            sel_err.tolist(), b_s.tolist(), mode=ac.SigmaCalMode.ISOTONIC,
            loss_kind=lk, student_t_df=student_t_df, fit_split="val_sel",
        )
    )

    # Evaluate on unbiased val_eval (raw + calibrated) and a capped train slice.
    mu_e, b_e, cnt_e, extra_e = _predict_all(
        best_p_j, x_ev_n, img_ev, cond_ev, am_ev_n, al_ev_n,
        dense_warmup=False, return_extra=True,
    )
    b_e_cal = cal_all.apply_np(np, b_e)
    m_raw = _compute_laplace_metrics(
        np, mu_e, b_e, y_ev_um,
        defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um, ev=ev_ev, depth_kind=dk_ev,
    )
    m_cal = _compute_laplace_metrics(
        np, mu_e, b_e_cal, y_ev_um,
        defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um,
    )
    m_cal_temp = (
        m_cal if cal_mode == ac.SigmaCalMode.TEMP
        else _compute_laplace_metrics(
            np, mu_e, cal_temp_all.apply_np(np, b_e), y_ev_um,
            defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um,
        )
    )
    m_cal_iso = (
        m_cal if cal_mode == ac.SigmaCalMode.ISOTONIC
        else _compute_laplace_metrics(
            np, mu_e, cal_iso_all.apply_np(np, b_e), y_ev_um,
            defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um,
        )
    )

    # Always report metric-dk1 val_eval slice alongside all-valid val_eval (zero cherry-picking).
    val_metric_dk1: dict[str, Any] | None = None
    if int(ev_dk1_mask.sum()) >= 16:
        dk1_fit_m = sel_dk1_mask if int(sel_dk1_mask.sum()) >= 16 else np.ones_like(sel_dk1_mask, dtype=bool)
        cal_dk1 = ac.fit_sigma_calibration(
            sel_err[dk1_fit_m].tolist(), b_s[dk1_fit_m].tolist(), mode=cal_mode,
            loss_kind=lk, student_t_df=student_t_df, fit_split="val_sel",
        )
        cal_dk1_t = (
            cal_dk1 if cal_mode == ac.SigmaCalMode.TEMP
            else ac.fit_sigma_calibration(
                sel_err[dk1_fit_m].tolist(), b_s[dk1_fit_m].tolist(), mode=ac.SigmaCalMode.TEMP,
                loss_kind=lk, student_t_df=student_t_df, fit_split="val_sel",
            )
        )
        cal_dk1_i = (
            cal_dk1 if cal_mode == ac.SigmaCalMode.ISOTONIC
            else ac.fit_sigma_calibration(
                sel_err[dk1_fit_m].tolist(), b_s[dk1_fit_m].tolist(), mode=ac.SigmaCalMode.ISOTONIC,
                loss_kind=lk, student_t_df=student_t_df, fit_split="val_sel",
            )
        )
        md_raw = _compute_laplace_metrics(
            np, mu_e[ev_dk1_mask], b_e[ev_dk1_mask], y_ev_um[ev_dk1_mask],
            defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um, ev=ev_ev[ev_dk1_mask],
        )
        md_cal = _compute_laplace_metrics(
            np, mu_e[ev_dk1_mask], cal_dk1.apply_np(np, b_e[ev_dk1_mask]), y_ev_um[ev_dk1_mask],
            defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um,
        )
        md_t = md_cal if cal_mode == ac.SigmaCalMode.TEMP else _compute_laplace_metrics(
            np, mu_e[ev_dk1_mask], cal_dk1_t.apply_np(np, b_e[ev_dk1_mask]), y_ev_um[ev_dk1_mask],
            defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um,
        )
        md_i = md_cal if cal_mode == ac.SigmaCalMode.ISOTONIC else _compute_laplace_metrics(
            np, mu_e[ev_dk1_mask], cal_dk1_i.apply_np(np, b_e[ev_dk1_mask]), y_ev_um[ev_dk1_mask],
            defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um,
        )
        val_metric_dk1 = {
            "n_samples": int(ev_dk1_mask.sum()),
            "n_cal_fit": int(dk1_fit_m.sum()),
            "val_nll": md_raw["nll"],
            "val_mae_um": md_raw["mae_um"],
            "val_medae_um": md_raw["medae_um"],
            "val_p90_ae_um": md_raw["p90_ae_um"],
            "val_ece": md_raw["ece"],
            "val_ece_dir": md_raw["ece_dir"],
            "val_outlier_rate": md_raw["outlier_rate"],
            "val_confident_outlier_rate": md_raw["confident_outlier_rate"],
            "temp_scale": float(cal_dk1_t.temp),
            "val_nll_cal": md_cal["nll"],
            "val_ece_cal": md_cal["ece"],
            "val_ece_cal_dir": md_cal["ece_dir"],
            "val_confident_outlier_rate_cal": md_cal["confident_outlier_rate"],
            "val_ece_cal_temp": md_t["ece"],
            "val_nll_cal_temp": md_t["nll"],
            "val_confident_outlier_rate_cal_temp": md_t["confident_outlier_rate"],
            "val_ece_cal_iso": md_i["ece"],
            "val_nll_cal_iso": md_i["nll"],
            "val_confident_outlier_rate_cal_iso": md_i["confident_outlier_rate"],
            "slice_mae_um": md_raw.get("slice_mae_um", {}),
        }

    # Extra diagnostic slices (near-focus 20-80 um, EV<=0 / EV>0, bimodal, H4 FG tiles).
    err_e = np.abs(mu_e - y_ev_um)
    ay_e = np.abs(y_ev_um)
    sl_extra = m_raw.setdefault("slice_mae_um", {})
    for sname, smask in (
        ("near_20_80um", (ay_e >= 20.0) & (ay_e <= 80.0)),
        ("near_le_80um", ay_e <= 80.0),
        ("ev_le_0", ev_ev <= 0.0),
        ("ev_gt_0", ev_ev > 0.0),
        ("ev_le_m2", ev_ev <= -2.0),
    ):
        if int(np.sum(smask)) >= 16:
            sl_extra[sname] = float(np.mean(err_e[smask]))
    if is_bimodal_ev is not None:
        bm_e = np.asarray(is_bimodal_ev, dtype=np.uint8) > 0
        if int(np.sum(bm_e)) >= 16:
            sl_extra["bimodal"] = float(np.mean(err_e[bm_e]))
        if int(np.sum(~bm_e)) >= 16:
            sl_extra["unimodal"] = float(np.mean(err_e[~bm_e]))
    if pair_used_ev is not None:
        pu_e = np.asarray(pair_used_ev, dtype=np.uint8) > 0
        if int(np.sum(pu_e)) >= 16:
            sl_extra["pair_used"] = float(np.mean(err_e[pu_e]))
        if int(np.sum(~pu_e)) >= 16:
            sl_extra["pair_absent"] = float(np.mean(err_e[~pu_e]))
    val_subject_occ: dict[str, Any] | None = None
    if is_subj_occ and is_bimodal_ev is not None:
        fg_log_e = extra_e[:, : ac.SUBJECT_OCC_TILES] if (extra_e is not None and extra_e.shape[1] >= ac.SUBJECT_OCC_TILES) else None
        val_subject_occ = _compute_subject_occ_metrics(
            np, mu_e, b_e, b_e_cal, y_ev_um,
            fg_logits=fg_log_e, fg_tiles16=fg_tiles_ev,
            tile_defocus_um16=tile_defocus_ev, obs_tile_mu_um16=obs_tile_mu_ev,
            is_bimodal=is_bimodal_ev, defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um,
        )
        if val_metric_dk1 is not None:
            val_metric_dk1["val_subject_occ"] = _compute_subject_occ_metrics(
                np, mu_e[ev_dk1_mask], b_e[ev_dk1_mask], cal_dk1.apply_np(np, b_e[ev_dk1_mask]), y_ev_um[ev_dk1_mask],
                fg_logits=fg_log_e[ev_dk1_mask] if fg_log_e is not None else None,
                fg_tiles16=fg_tiles_ev[ev_dk1_mask] if fg_tiles_ev is not None else None,
                tile_defocus_um16=tile_defocus_ev[ev_dk1_mask] if tile_defocus_ev is not None else None,
                obs_tile_mu_um16=obs_tile_mu_ev[ev_dk1_mask] if obs_tile_mu_ev is not None else None,
                is_bimodal=is_bimodal_ev[ev_dk1_mask], defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um,
            )

    tr_cap = min(n_tr, 8192)
    mu_t, b_t, _ = _predict_all(
        best_p_j, x_tr_n[:tr_cap],
        np.asarray(img_tr[:tr_cap]) if img_tr is not None else None,
        cond_tr[:tr_cap] if cond_tr is not None else None,
        am_tr_n[:tr_cap] if am_tr_n is not None else None,
        al_tr_n[:tr_cap] if al_tr_n is not None else None,
        dense_warmup=False,
    )
    m_tr = _compute_laplace_metrics(
        np, mu_t, b_t, y_tr_um[:tr_cap],
        defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um,
    )

    tail_rel = (
        abs(sel_curve[-1] - sel_curve[-3]) / max(abs(sel_curve[-1]), 1.0)
        if len(sel_curve) >= 3
        else 0.0
    )
    still_dropping = (
        len(sel_curve) >= 3
        and best_step == total_steps
        and (sel_curve[-3] - sel_curve[-1]) / max(abs(sel_curve[-1]), 1.0) > THRESH_TAIL_REL_DELTA
    )
    if k_exp > 1 and cnt_e.sum() > 0:
        pf = cnt_e / cnt_e.sum()
        ent = float(-sum(float(p) * math.log(float(p)) for p in pf if p > 0.0) / math.log(k_exp))
    else:
        ent = 1.0
    comp_lat_ms = estimate_on_camera_latency_ms(
        profile, dims["active_macs"], kind=kind, features=features, arch=arch, quant=quant
    )
    comp_lat_int8_ms = estimate_on_camera_latency_ms(
        profile, dims["active_macs"], kind=kind, features=features, arch=arch, quant="int8"
    )
    comp_lat_legacy_int8_ms = comp_lat_int8_ms
    a7_cost: dict[str, Any] | None = None
    if arch == "physics_res" and (
        features == ac.FeatureMode.SPATIAL2D.value or is_policy or cost_model == "a7_strict_64b"
    ):
        a7_cost = ag4.estimate_a7_strict_cost(profile, dims, quant_mode="int8")
        comp_lat_int8_ms = float(a7_cost["latency_ms"])
        if quant == "int8":
            comp_lat_ms = comp_lat_int8_ms
    val_policy: dict[str, Any] | None = None
    if (
        is_policy and extra_s is not None and extra_e is not None
        and policy_action_sel is not None and policy_action_ev is not None
    ):
        fl_ev_arr = (
            np.full_like(y_ev_um, float(fl_def_um), dtype=np.float32)
            if policy_fl_def_ev is None else np.asarray(policy_fl_def_ev, dtype=np.float32)
        )
        val_policy = ag4.compute_policy_metrics(
            np,
            logits_sel=extra_s[:, : ac.POLICY_NUM_ACTIONS],
            actions_sel=policy_action_sel,
            logits_ev=extra_e[:, : ac.POLICY_NUM_ACTIONS],
            actions_ev=policy_action_ev,
            y_ev_um=y_ev_um,
            fl_def_ev_um=fl_ev_arr,
            groups_sel=group_hash_sel,
            has_phase_ev=has_phase_ev,
            mu_ev_um=mu_e,
        )
    val_scene_debias: dict[str, Any] | None = None
    bias_shift_um = 0.0
    if kind == "scenenet" and subj_depth_ev is not None:
        dm_ev = ev_dk1_mask if int(ev_dk1_mask.sum()) >= 16 else np.ones_like(ev_dk1_mask, dtype=bool)
        dm_sel = sel_dk1_mask if int(sel_dk1_mask.sum()) >= 16 else np.ones_like(sel_dk1_mask, dtype=bool)
        bias_shift_um = ag4.fit_val_sel_bias_shift(
            np, mu_s, y_sel_um, weights=sample_weights_sel, mask=dm_sel, fit_split="val_sel",
        )
        diag_raw = ag4.compute_scene_debias_diagnostics(
            np, mu_e[dm_ev], b_e_cal[dm_ev], y_ev_um[dm_ev],
            source_stratum=source_stratum_ev[dm_ev] if source_stratum_ev is not None else None,
            depth_m=subj_depth_ev[dm_ev],
            weights=sample_weights_ev[dm_ev] if sample_weights_ev is not None else None,
            group_hash=group_hash_ev[dm_ev] if group_hash_ev is not None else None,
            n_boot=400, seed=seed,
        )
        diag_sh = ag4.compute_scene_debias_diagnostics(
            np, mu_e[dm_ev] + bias_shift_um, b_e_cal[dm_ev], y_ev_um[dm_ev],
            source_stratum=source_stratum_ev[dm_ev] if source_stratum_ev is not None else None,
            depth_m=subj_depth_ev[dm_ev],
            weights=sample_weights_ev[dm_ev] if sample_weights_ev is not None else None,
            group_hash=group_hash_ev[dm_ev] if group_hash_ev is not None else None,
            n_boot=400, seed=seed + 1,
        )
        val_scene_debias = {
            "anchor_mode": str(anchor_mode),
            "debias_mode": str(debias_mode),
            "debias_spec": debias_spec.to_dict() if debias_spec is not None else None,
            "val_sel_bias_shift_um": float(bias_shift_um),
            "dk1_raw": diag_raw,
            "dk1_bias_shifted": diag_sh,
        }
    dark_m = ev_ev <= 0.0
    m2_m = ev_ev <= -2.0
    mean_stack_k = float(np.mean(stack_k_used_ev)) if stack_k_used_ev is not None else 1.0
    mean_stack_k_dark = (
        float(np.mean(stack_k_used_ev[dark_m]))
        if (stack_k_used_ev is not None and np.any(dark_m))
        else 1.0
    )
    mean_extra_frames_dark = (
        float(np.mean(extra_stack_frames_ev[dark_m]))
        if (extra_stack_frames_ev is not None and np.any(dark_m))
        else 0.0
    )
    mean_extra_stack_ms = float(np.mean(extra_stack_ms_ev)) if extra_stack_ms_ev is not None else 0.0
    mean_extra_stack_ms_dark = (
        float(np.mean(extra_stack_ms_ev[dark_m]))
        if (extra_stack_ms_ev is not None and np.any(dark_m))
        else 0.0
    )
    mean_extra_stack_ms_m2 = (
        float(np.mean(extra_stack_ms_ev[m2_m]))
        if (extra_stack_ms_ev is not None and np.any(m2_m))
        else 0.0
    )
    mean_extra_pair_ms = float(np.mean(extra_pair_ms_ev)) if extra_pair_ms_ev is not None else 0.0
    pair_used_frac = float(np.mean(pair_used_ev)) if pair_used_ev is not None else 0.0
    extra_acq_ms = mean_extra_stack_ms + mean_extra_pair_ms
    # Never grant K>1 dark stacks or dedicated forward 2-step probes free 1-frame latency.
    lat_ms = comp_lat_ms + extra_acq_ms
    lat_int8_ms = comp_lat_int8_ms + extra_acq_ms
    ram_b = estimate_ram_bytes(dims["total_params"], quant=quant, hidden_dim=dims["hidden"])
    ex_per_exp = float(n_tr_metric) / float(k_exp)
    chunk_fns.clear()
    jax.clear_caches()
    elapsed = time.perf_counter() - t0
    rid_suffix = ""
    if recipe != "default":
        rid_suffix += f"_{recipe}"
    if use_warm:
        rid_suffix += "_warm"
    if base_c_override is not None:
        rid_suffix += f"_c{int(base_c_override)}"
    run_id = f"{kind}_{arch}_{features}{rid_suffix}_N{n_tr}_P{target_active}_K{k_exp}_{quant}_s{seed}"
    afqw_export: dict[str, Any] | None = None
    if export_afqw_dir is not None and arch == "physics_res" and quant == "int8":
        bp_np = {k: np.asarray(v, dtype=np.float32) for k, v in best_params.items()}
        fit_m_exp = sel_dk1_mask if (dpol != ac.DepthPolicy.ALL and int(sel_dk1_mask.sum()) >= 16) else np.ones_like(sel_dk1_mask, dtype=bool)
        cal_exp = (
            cal_all if bool(np.all(fit_m_exp))
            else ac.fit_sigma_calibration(
                sel_err[fit_m_exp].tolist(), b_s[fit_m_exp].tolist(), mode=cal_mode,
                loss_kind=lk, student_t_df=student_t_df, fit_split="val_sel",
            )
        )
        emeta = {
            "debias_mode": str(debias_mode),
            "policy_logit_temp": val_policy.get("logit_temp") if val_policy else None,
            "policy_commit_iso_x": val_policy.get("commit_iso_knots_x") if val_policy else None,
            "policy_commit_iso_y": val_policy.get("commit_iso_knots_y") if val_policy else None,
        }
        afqw_export = ag4.export_physics_res_afqw(
            np=np, profile=profile, dims=dims, params_np=bp_np,
            feat_mean=mean.reshape(-1), feat_std=std.reshape(-1),
            calibration=cal_exp, defocus_scale_um=defocus_scale_um,
            loss_kind=str(lk), student_t_df=float(student_t_df),
            moe_init=str(mi) if k_exp > 1 else "cold",
            unit_gate_top1=bool(unit_gate), anchor_mode=str(anchor_mode),
            out_dir=Path(export_afqw_dir), run_id=run_id,
            bias_shift_um=0.0, extra_meta=emeta,
        )
        if abs(bias_shift_um) > 0.1:
            cal_sh = ac.fit_sigma_calibration(
                np.abs(mu_s[fit_m_exp] + bias_shift_um - y_sel_um[fit_m_exp]).tolist(),
                b_s[fit_m_exp].tolist(), mode=cal_mode,
                loss_kind=lk, student_t_df=student_t_df, fit_split="val_sel",
            )
            afqw_export["bias_shifted"] = ag4.export_physics_res_afqw(
                np=np, profile=profile, dims=dims, params_np=bp_np,
                feat_mean=mean.reshape(-1), feat_std=std.reshape(-1),
                calibration=cal_sh, defocus_scale_um=defocus_scale_um,
                loss_kind=str(lk), student_t_df=float(student_t_df),
                moe_init=str(mi) if k_exp > 1 else "cold",
                unit_gate_top1=bool(unit_gate), anchor_mode=str(anchor_mode),
                out_dir=Path(export_afqw_dir), run_id=f"{run_id}_bshift",
                bias_shift_um=float(bias_shift_um), extra_meta=emeta,
            )
    if a7_cost is not None and quant == "int8":
        ram_b = int(a7_cost["total_ram_bytes"])
    return {
        "run_id": run_id,
        "kind": kind,
        "head_mode": KIND_TO_HEAD[kind],
        "arch": arch,
        "features": features,
        "recipe": recipe,
        "depth_policy": str(dpol),
        "loss_kind": str(lk),
        "student_t_df": float(student_t_df),
        "sigma_cal": str(cal_mode),
        "early_stop": str(es_mode),
        "stack_k_cap": int(stack_k_cap),
        "pair_mode": str(pair_mode),
        "moe_init": str(mi) if k_exp > 1 else "dense",
        "moe_anchor_l2": eff_anc_l2,
        "n_train": n_tr,
        "n_train_metric": n_tr_metric,
        "n_train_rel_aux": n_tr_rel,
        "n_train_dk0": int((dk_tr_arr == 0).sum()),
        "target_active_params": target_active,
        "active_params": dims["active_params"],
        "total_params": dims["total_params"],
        "active_macs": dims["active_macs"],
        "num_experts": k_exp,
        "quant": quant,
        "seed": seed,
        "base_lr": base_lr,
        "batch_size": batch_size,
        "total_steps": total_steps,
        "best_step": best_step,
        "epochs_seen": (total_steps * batch_size) / max(1, n_tr),
        "tail_rel_delta": tail_rel,
        "undertrained_flag": bool(still_dropping),
        "zero_init_anchor_max_diff_um": zero_init_diff_um,
        "train_nll": m_tr["nll"],
        "train_mae_um": m_tr["mae_um"],
        "val_sel_best_nll": best_sel_nll,
        "val_sel_final_nll": sel_curve[-1],
        "val_nll": m_raw["nll"],
        "val_mae_um": m_raw["mae_um"],
        "val_medae_um": m_raw["medae_um"],
        "val_p90_ae_um": m_raw["p90_ae_um"],
        "val_ece": m_raw["ece"],
        "val_ece_dir": m_raw["ece_dir"],
        "val_ece_signed_bias": m_raw["ece_signed_bias"],
        "val_mean_z": m_raw["mean_z"],
        "val_cov_3b": m_raw["cov_3b"],
        "val_outlier_rate": m_raw["outlier_rate"],
        "val_confident_outlier_rate": m_raw["confident_outlier_rate"],
        "temp_scale": temp,
        "val_nll_cal": m_cal["nll"],
        "val_ece_cal": m_cal["ece"],
        "val_ece_cal_dir": m_cal["ece_dir"],
        "val_confident_outlier_rate_cal": m_cal["confident_outlier_rate"],
        "val_ece_cal_temp": m_cal_temp["ece"],
        "val_nll_cal_temp": m_cal_temp["nll"],
        "val_confident_outlier_rate_cal_temp": m_cal_temp["confident_outlier_rate"],
        "val_ece_cal_iso": m_cal_iso["ece"],
        "val_nll_cal_iso": m_cal_iso["nll"],
        "val_confident_outlier_rate_cal_iso": m_cal_iso["confident_outlier_rate"],
        "val_metric_dk1": val_metric_dk1,
        "val_subject_occ": val_subject_occ,
        "gen_gap_nll": m_raw["nll"] - m_tr["nll"],
        "slice_mae_um": m_raw.get("slice_mae_um", {}),
        "expert_counts": [int(round(float(c))) for c in cnt_e],
        "routing_entropy_norm": ent,
        "examples_per_expert": ex_per_exp,
        "below_10k_floor": k_exp > 1 and ex_per_exp < ac.MOE_MIN_EXAMPLES_PER_EXPERT,
        "latency_ms": lat_ms,
        "latency_int8_ms": lat_int8_ms,
        "compute_latency_ms": comp_lat_ms,
        "compute_latency_int8_ms": comp_lat_int8_ms,
        "mean_stack_k_used": mean_stack_k,
        "mean_stack_k_dark": mean_stack_k_dark,
        "mean_extra_stack_frames_dark": mean_extra_frames_dark,
        "mean_extra_stack_ms": mean_extra_stack_ms,
        "mean_extra_stack_ms_dark": mean_extra_stack_ms_dark,
        "mean_extra_stack_ms_ev_le_m2": mean_extra_stack_ms_m2,
        "mean_extra_pair_ms": mean_extra_pair_ms,
        "pair_used_frac": pair_used_frac,
        "latency_int8_billed_dark_ms": comp_lat_int8_ms + mean_extra_stack_ms_dark + mean_extra_pair_ms,
        "ram_bytes": ram_b,
        "compute_latency_legacy_int8_ms": comp_lat_legacy_int8_ms,
        **({"anchor_mode": str(anchor_mode)} if anchor_mode != "legacy_2m" else {}),
        **({"debias_mode": str(debias_mode)} if debias_mode != "none" else {}),
        **({"a7_strict_64b": a7_cost, "arch_dims": dict(dims)} if a7_cost is not None else {}),
        **({"val_policy": val_policy} if val_policy is not None else {}),
        **({"val_scene_debias": val_scene_debias} if val_scene_debias is not None else {}),
        **({"afqw_export": afqw_export} if afqw_export is not None else {}),
        "wall_s": round(elapsed, 3),
        "val_sel_curve": [round(v, 5) for v in sel_curve],
        "train_curve": [round(v, 5) for v in tr_curve],
    }


def _compute_zero_ml_baselines(
    np: Any,
    tr: Mapping[str, Any],
    ev: Mapping[str, Any],
    *,
    defocus_scale_um: float,
    fl_def_um: float,
) -> dict[str, Any]:
    y_tr, y_ev = tr["y_um"], ev["y_um"]
    med = float(np.median(y_tr))
    b_med = float(np.mean(np.abs(y_tr - med)))
    out: dict[str, Any] = {
        "const_median": _compute_laplace_metrics(
            np, np.full_like(y_ev, med), np.full_like(y_ev, b_med), y_ev,
            defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um,
        )
    }
    subj_med = float(np.median(y_tr + tr["cmd_um"]))
    pred_tr = subj_med - tr["cmd_um"]
    b_cmd = float(np.mean(np.abs(y_tr - pred_tr)))
    out["cmd_pulse_prior"] = _compute_laplace_metrics(
        np, subj_med - ev["cmd_um"], np.full_like(y_ev, b_cmd), y_ev,
        defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um,
    )
    if "cls_mu_um" in ev and "cls_sig_um" in ev:
        out["classical_best_zone_phase"] = _compute_laplace_metrics(
            np, ev["cls_mu_um"], ev["cls_sig_um"] / math.sqrt(2.0), y_ev,
            defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um,
        )
    if "anchor_mu_um" in ev and "anchor_sig_um" in ev:
        out["physics_anchor"] = _compute_laplace_metrics(
            np, ev["anchor_mu_um"], ev["anchor_sig_um"], y_ev,
            defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um,
        )
        if "is_bimodal" in ev:
            out["physics_anchor_subject_occ"] = _compute_subject_occ_metrics(
                np, ev["anchor_mu_um"], ev["anchor_sig_um"], ev["anchor_sig_um"], y_ev,
                fg_logits=None, fg_tiles16=ev.get("fg_tiles16"),
                tile_defocus_um16=ev.get("tile_defocus_um16"),
                obs_tile_mu_um16=ev.get("obs_tile_mu_um16"),
                is_bimodal=ev["is_bimodal"], defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um,
            )
    if "depth_kind" in ev:
        dm = np.asarray(ev["depth_kind"], dtype=np.int32) == int(ac.DepthKind.METRIC_NATIVE)
        if int(dm.sum()) >= 16:
            dk1: dict[str, Any] = {
                "const_median": _compute_laplace_metrics(
                    np, np.full_like(y_ev[dm], med), np.full_like(y_ev[dm], b_med), y_ev[dm],
                    defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um,
                ),
                "cmd_pulse_prior": _compute_laplace_metrics(
                    np, subj_med - ev["cmd_um"][dm], np.full_like(y_ev[dm], b_cmd), y_ev[dm],
                    defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um,
                ),
            }
            if "cls_mu_um" in ev and "cls_sig_um" in ev:
                dk1["classical_best_zone_phase"] = _compute_laplace_metrics(
                    np, ev["cls_mu_um"][dm], ev["cls_sig_um"][dm] / math.sqrt(2.0), y_ev[dm],
                    defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um,
                )
            if "anchor_mu_um" in ev and "anchor_sig_um" in ev:
                dk1["physics_anchor"] = _compute_laplace_metrics(
                    np, ev["anchor_mu_um"][dm], ev["anchor_sig_um"][dm], y_ev[dm],
                    defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um,
                )
            out["metric_dk1"] = dk1
    return out


def analyze_scaling_runs(
    *,
    profile: ac.CameraProfile,
    runs: Sequence[Mapping[str, Any]],
    sensitivity: Mapping[str, Any] | None,
    closed_loop_overrides: Mapping[str, Mapping[str, Any]] | None,
    n_bootstrap: int,
    seed: int,
    target_n: float | None,
    target_p: float | None,
    zero_ml_baselines: Mapping[str, Any] | None = None,
    data_audit: Mapping[str, Any] | None = None,
    outlier_metric: str = "confident",
    oracle_leakage_violations: int = 0,
    eval_slice: str = "all",
) -> dict[str, Any]:
    """Fit scaling laws, compare MoE & INT8 QAT, map to closed-loop HV, and diagnose.

    ``outlier_metric='confident'`` (default) maps ``val_confident_outlier_rate``
    (``|e| > fl_def_um`` and ``|e| > 3*b_hat``) to the sensitivity surface's
    silent-outlier axis so the Laplace inlier tail is not double-counted;
    ``'raw'`` maps total ``val_outlier_rate`` as a conservative upper bound.
    ``eval_slice`` selects ``'all'`` (all-valid ``val_eval``, apples-to-apples)
    or ``'metric_dk1'`` (``DepthKind.METRIC_NATIVE`` ``val_eval`` subset).
    """
    if outlier_metric not in ("confident", "raw"):
        raise ValueError(f"unknown outlier_metric {outlier_metric!r}; expected 'confident' or 'raw'")
    if eval_slice not in ("all", "metric_dk1"):
        raise ValueError(f"unknown eval_slice {eval_slice!r}; expected 'all' or 'metric_dk1'")
    sens_heads = (sensitivity or {}).get("heads", {})
    overrides = closed_loop_overrides or {}

    def _pick_out(row: Mapping[str, Any], *, cal: bool = False) -> float:
        if outlier_metric == "confident":
            if cal and "val_confident_outlier_rate_cal" in row:
                return float(row["val_confident_outlier_rate_cal"])
            if "val_confident_outlier_rate" in row:
                return float(row["val_confident_outlier_rate"])
        return float(row["val_outlier_rate"])

    enriched: list[dict[str, Any]] = []
    for r in runs:
        row = dict(r)
        if eval_slice == "metric_dk1":
            md = r.get("val_metric_dk1")
            if not isinstance(md, Mapping):
                continue
            row["val_all_mae_um"] = r.get("val_mae_um")
            for mk_k, mk_v in md.items():
                if mk_k.startswith("val_") or mk_k in ("temp_scale", "slice_mae_um"):
                    row[mk_k] = mk_v
        hm = str(row.get("head_mode") or KIND_TO_HEAD.get(str(row["kind"]), ""))
        row["head_mode"] = hm
        row["val_mapped_outlier_rate"] = _pick_out(row, cal=True)
        hs = sens_heads.get(hm)
        rid = str(row.get("run_id", ""))
        if rid in overrides:
            row["closed_loop"] = dict(overrides[rid])
            row["closed_loop"]["source"] = "exact_closed_loop"
        elif hs is not None:
            row["closed_loop"] = interpolate_closed_loop(
                hs,
                mae_um=float(row["val_mae_um"]),
                outlier_rate=_pick_out(row, cal=False),
                ece=float(row["val_ece"]),
                latency_ms=float(row.get("latency_int8_ms", row["latency_ms"])),
                ece_dir=str(row.get("val_ece_dir", "over")),
            )
        if f"{rid}__cal" in overrides:
            row["closed_loop_cal"] = dict(overrides[f"{rid}__cal"])
            row["closed_loop_cal"]["source"] = "exact_closed_loop"
        elif hs is not None and "val_ece_cal" in row:
            row["closed_loop_cal"] = interpolate_closed_loop(
                hs,
                mae_um=float(row["val_mae_um"]),
                outlier_rate=_pick_out(row, cal=True),
                ece=float(row["val_ece_cal"]),
                latency_ms=float(row.get("latency_int8_ms", row["latency_ms"])),
                ece_dir=str(row.get("val_ece_cal_dir", "over")),
            )
        if f"{rid}__pre_s1_cal" in overrides:
            row["closed_loop_pre_s1_cal"] = dict(overrides[f"{rid}__pre_s1_cal"])
            row["closed_loop_pre_s1_cal"]["source"] = "exact_closed_loop"
        enriched.append(row)
    if runs and eval_slice == "metric_dk1" and not enriched:
        raise ValueError("eval_slice='metric_dk1' requested, but no run carries 'val_metric_dk1'")

    # Group dense FP32 (K=1) grids by (kind, arch, features, recipe) for scaling-law fits.
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for r in enriched:
        if int(r.get("num_experts", 1)) == 1 and str(r.get("quant", "fp32")) == "fp32":
            key = (
                str(r["kind"]),
                str(r.get("arch", "mlp")),
                str(r.get("features", "rich")),
                str(r.get("recipe", "default")),
            )
            groups.setdefault(key, []).append(r)

    fits_out: dict[str, Any] = {}
    for (kind, arch, feat, recipe), grows in sorted(groups.items()):
        gkey = f"{kind}:{arch}:{feat}" if recipe == "default" else f"{kind}:{arch}:{feat}:{recipe}"
        # Average duplicate seeds at identical (n_train, active_params).
        buckets: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for r in grows:
            buckets.setdefault((int(r["n_train"]), int(r["active_params"])), []).append(r)
        if len(buckets) < 5:
            continue
        mae_pts = [
            (float(n), float(p), sum(float(x["val_mae_um"]) for x in xs) / len(xs))
            for (n, p), xs in sorted(buckets.items())
        ]
        nll_pts = [
            (float(n), float(p), sum(float(x["val_nll"]) for x in xs) / len(xs))
            for (n, p), xs in sorted(buckets.items())
        ]
        mae_fit = fit_scaling_law(
            mae_pts, n_bootstrap=n_bootstrap, seed=seed,
            relative_weight=True, allow_neg_e=False, target_n=target_n, target_p=target_p,
        )
        nll_fit = fit_scaling_law(
            nll_pts, n_bootstrap=n_bootstrap, seed=seed + 17,
            relative_weight=False, allow_neg_e=True, target_n=target_n, target_p=target_p,
        )
        best_run = min(grows, key=lambda r: float(r["val_mae_um"]))
        min_n = min(int(r["n_train"]) for r in grows)
        same_p_small = [
            r for r in grows
            if int(r["n_train"]) == min_n
            and int(r.get("target_active_params", r["active_params"]))
            == int(best_run.get("target_active_params", best_run["active_params"]))
        ]
        small_run = min(same_p_small or [r for r in grows if int(r["n_train"]) == min_n], key=lambda r: float(r["val_mae_um"]))
        hm = KIND_TO_HEAD.get(kind, str(best_run["head_mode"]))
        hs = sens_heads.get(hm)
        lat_b = float(best_run.get("latency_int8_ms", best_run["latency_ms"]))
        extra_acq_b = float(best_run.get("mean_extra_stack_ms", 0.0)) + float(best_run.get("mean_extra_pair_ms", 0.0))
        best_p = max(1.0, float(best_run["active_params"]))
        best_macs = float(best_run.get("active_macs", best_run["active_params"]))
        b_dims = best_run.get("arch_dims") if best_run.get("a7_strict_64b") else None

        def _proj_lat(tgt_p: float) -> float:
            if isinstance(b_dims, Mapping) and arch == "physics_res":
                pd = ac.physics_res_dims(
                    kind, int(b_dims["in_dim"]), tuple(int(v) for v in b_dims["spatial_shape"]),
                    max(1000, int(round(tgt_p))), num_experts=1, top_k=1,
                    out_dim=int(b_dims.get("out_dim", 2)), cond_dim=int(b_dims.get("cond_dim", 6)),
                    feature_mode=feat,
                )
                return float(ag4.estimate_a7_strict_cost(profile, pd, quant_mode="int8")["latency_ms"]) + extra_acq_b
            return estimate_on_camera_latency_ms(
                profile, int(round(best_macs * (tgt_p / best_p))),
                kind=kind, features=feat, arch=arch, quant="int8",
            ) + extra_acq_b

        lat_4x = max(lat_b, _proj_lat(best_p * 4.0))
        t_p_val = float(mae_fit["target_p"])
        lat_tgt = max(lat_b, _proj_lat(t_p_val)) if t_p_val > best_p * (1.0 + 1e-6) else lat_b
        edir_c = str(best_run.get("val_ece_cal_dir", best_run.get("val_ece_dir", "over")))
        proj_10x_cl = proj_4x_cl = proj_tgt_cl = None
        proj_tgt_ci_dhv50 = None
        if hs is not None:
            out_r = _pick_out(best_run, cal=True)
            ece_c = float(best_run.get("val_ece_cal", best_run["val_ece"]))
            proj_10x_cl = interpolate_closed_loop(
                hs, mae_um=mae_fit["proj_10x_n"], outlier_rate=out_r, ece=ece_c, latency_ms=lat_b, ece_dir=edir_c
            )
            proj_4x_cl = interpolate_closed_loop(
                hs, mae_um=mae_fit["proj_4x_p"], outlier_rate=out_r, ece=ece_c, latency_ms=lat_4x, ece_dir=edir_c
            )
            if f"{gkey}__proj_target" in overrides:
                proj_tgt_cl = dict(overrides[f"{gkey}__proj_target"])
                proj_tgt_cl["source"] = "exact_closed_loop"
            else:
                proj_tgt_cl = interpolate_closed_loop(
                    hs, mae_um=mae_fit["proj_target"], outlier_rate=out_r, ece=ece_c, latency_ms=lat_tgt, ece_dir=edir_c
                )
            ci_m = (mae_fit.get("ci95") or {}).get("proj_target")
            if ci_m:
                c_lo = (
                    float(overrides[f"{gkey}__proj_target_ci_lo"]["delta_hv50"])
                    if f"{gkey}__proj_target_ci_lo" in overrides
                    else interpolate_closed_loop(
                        hs, mae_um=float(ci_m[1]), outlier_rate=out_r, ece=ece_c, latency_ms=lat_tgt, ece_dir=edir_c
                    )["delta_hv50"]
                )
                c_hi = (
                    float(overrides[f"{gkey}__proj_target_ci_hi"]["delta_hv50"])
                    if f"{gkey}__proj_target_ci_hi" in overrides
                    else interpolate_closed_loop(
                        hs, mae_um=float(ci_m[0]), outlier_rate=out_r, ece=ece_c, latency_ms=lat_tgt, ece_dir=edir_c
                    )["delta_hv50"]
                )
                c_mid = float(proj_tgt_cl["delta_hv50"])
                proj_tgt_ci_dhv50 = [min(c_lo, c_hi, c_mid), max(c_lo, c_hi, c_mid)]
        proj_tgt_pre_cl = None
        proj_tgt_pre_ci_dhv50 = None
        if f"{gkey}__proj_target_pre_s1" in overrides:
            proj_tgt_pre_cl = dict(overrides[f"{gkey}__proj_target_pre_s1"])
            proj_tgt_pre_cl["source"] = "exact_closed_loop"
            if (
                f"{gkey}__proj_target_pre_s1_ci_lo" in overrides
                and f"{gkey}__proj_target_pre_s1_ci_hi" in overrides
            ):
                p_lo = float(overrides[f"{gkey}__proj_target_pre_s1_ci_lo"]["delta_hv50"])
                p_hi = float(overrides[f"{gkey}__proj_target_pre_s1_ci_hi"]["delta_hv50"])
                p_mid = float(proj_tgt_pre_cl["delta_hv50"])
                proj_tgt_pre_ci_dhv50 = [min(p_lo, p_hi, p_mid), max(p_lo, p_hi, p_mid)]

        diag, reasons = diagnose_bottleneck(
            mae_fit=mae_fit,
            best_run=best_run,
            smallest_n_run=small_run,
            head_sens=hs,
            proj_10x_cl=proj_10x_cl,
            proj_4x_cl=proj_4x_cl,
            best_cl=best_run.get("closed_loop"),
            best_cal_cl=best_run.get("closed_loop_cal"),
            smallest_cl=small_run.get("closed_loop"),
        )
        undertrained = [r["run_id"] for r in grows if r.get("undertrained_flag")]
        fits_out[gkey] = {
            "kind": kind,
            "head_mode": hm,
            "arch": arch,
            "features": feat,
            "recipe": recipe,
            "mae_fit": mae_fit,
            "nll_fit": nll_fit,
            "best_run_id": best_run["run_id"],
            "best_val_mae_um": best_run["val_mae_um"],
            "best_val_nll": best_run["val_nll"],
            "best_val_ece": best_run["val_ece"],
            "best_val_ece_cal": best_run.get("val_ece_cal", best_run["val_ece"]),
            "best_val_ece_cal_dir": edir_c,
            "best_val_outlier_rate": best_run["val_outlier_rate"],
            "best_val_confident_outlier_rate": best_run.get("val_confident_outlier_rate"),
            "best_val_mapped_outlier_rate": _pick_out(best_run, cal=True),
            "best_latency_int8_ms": lat_b,
            "proj_4x_p_latency_int8_ms": lat_4x,
            "target_latency_int8_ms": lat_tgt,
            "best_closed_loop": best_run.get("closed_loop"),
            "best_closed_loop_cal": best_run.get("closed_loop_cal"),
            "best_closed_loop_pre_s1_cal": best_run.get("closed_loop_pre_s1_cal"),
            "proj_10x_n_closed_loop": proj_10x_cl,
            "proj_4x_p_closed_loop": proj_4x_cl,
            "proj_target_closed_loop": proj_tgt_cl,
            "proj_target_closed_loop_pre_s1": proj_tgt_pre_cl,
            "proj_target_pre_s1_delta_hv50_ci95": proj_tgt_pre_ci_dhv50,
            "proj_target_delta_hv50_ci95": proj_tgt_ci_dhv50,
            "undertrained_runs": undertrained,
            "diagnosis": diag,
            "diagnosis_reasons": reasons,
        }

    # Matched INT8 STE-QAT vs FP32 pairs.
    by_cfg: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
    for r in enriched:
        rk = int(r.get("num_experts", 1))
        rmi = str(r.get("moe_init", "cold" if rk > 1 else "dense"))
        ck = (
            r["kind"], r.get("arch", "mlp"), r.get("features", "rich"),
            str(r.get("recipe", "default")),
            int(r["n_train"]), int(r.get("target_active_params", r["active_params"])),
            rk, rmi, int(r.get("seed", 0)),
        )
        by_cfg.setdefault(ck, {})[str(r.get("quant", "fp32"))] = r
    qat_gaps: list[dict[str, Any]] = []
    for ck, qmap in sorted(by_cfg.items()):
        if "fp32" in qmap and "int8" in qmap:
            fp, q8 = qmap["fp32"], qmap["int8"]
            rel_gap = (float(q8["val_mae_um"]) - float(fp["val_mae_um"])) / max(float(fp["val_mae_um"]), 1e-9)
            dhv_drop = None
            if fp.get("closed_loop") and q8.get("closed_loop"):
                dhv_drop = float(fp["closed_loop"]["delta_hv50"]) - float(q8["closed_loop"]["delta_hv50"])
            dhv_drop_cal = None
            if fp.get("closed_loop_cal") and q8.get("closed_loop_cal"):
                dhv_drop_cal = float(fp["closed_loop_cal"]["delta_hv50"]) - float(q8["closed_loop_cal"]["delta_hv50"])
            dhv_drop_pre_s1_cal = None
            if fp.get("closed_loop_pre_s1_cal") and q8.get("closed_loop_pre_s1_cal"):
                dhv_drop_pre_s1_cal = (
                    float(fp["closed_loop_pre_s1_cal"]["delta_hv50"])
                    - float(q8["closed_loop_pre_s1_cal"]["delta_hv50"])
                )
            dnll_cal = None
            if "val_nll_cal" in fp and "val_nll_cal" in q8:
                dnll_cal = float(q8["val_nll_cal"]) - float(fp["val_nll_cal"])
            qat_gaps.append({
                "kind": ck[0], "arch": ck[1], "features": ck[2], "recipe": ck[3],
                "n_train": ck[4], "target_active_params": ck[5], "num_experts": ck[6],
                "moe_init": ck[7], "seed": ck[8],
                "fp32_mae_um": fp["val_mae_um"], "int8_mae_um": q8["val_mae_um"],
                "rel_mae_gap": rel_gap,
                "fp32_nll": fp["val_nll"], "int8_nll": q8["val_nll"],
                "delta_nll": float(q8["val_nll"]) - float(fp["val_nll"]),
                "delta_nll_cal": dnll_cal,
                "delta_ece": float(q8["val_ece"]) - float(fp["val_ece"]),
                "delta_hv50_drop": dhv_drop,
                "delta_hv50_drop_cal": dhv_drop_cal,
                "delta_hv50_drop_pre_s1_cal": dhv_drop_pre_s1_cal,
                "fp32_best_step": fp.get("best_step"),
                "int8_best_step": q8.get("best_step"),
            })

    # Matched Sparse-MoE K > 1 vs K = 1 comparisons (preserving cold vs warm_residual).
    by_moe: dict[tuple[Any, ...], dict[tuple[int, str], dict[str, Any]]] = {}
    for r in enriched:
        rk = int(r.get("num_experts", 1))
        rmi = "dense" if rk == 1 else str(r.get("moe_init", "cold"))
        mk = (
            r["kind"], r.get("arch", "mlp"), r.get("features", "rich"),
            str(r.get("recipe", "default")),
            int(r["n_train"]), int(r.get("target_active_params", r["active_params"])),
            str(r.get("quant", "fp32")), int(r.get("seed", 0)),
        )
        by_moe.setdefault(mk, {})[(rk, rmi)] = r
    moe_cmp: list[dict[str, Any]] = []
    for mk, kmap in sorted(by_moe.items()):
        base = kmap.get((1, "dense"))
        if base is None or len(kmap) < 2:
            continue
        for (k, rmi) in sorted(kmap):
            if k == 1:
                continue
            mr = kmap[(k, rmi)]
            moe_cmp.append({
                "kind": mk[0], "arch": mk[1], "features": mk[2], "recipe": mk[3],
                "n_train": mk[4], "target_active_params": mk[5], "quant": mk[6], "seed": mk[7],
                "num_experts": k,
                "moe_init": rmi,
                "k1_mae_um": base["val_mae_um"], "moe_mae_um": mr["val_mae_um"],
                "rel_mae_delta": (float(mr["val_mae_um"]) - float(base["val_mae_um"])) / max(float(base["val_mae_um"]), 1e-9),
                "k1_nll": base["val_nll"], "moe_nll": mr["val_nll"],
                "k1_nll_cal": base.get("val_nll_cal"), "moe_nll_cal": mr.get("val_nll_cal"),
                "routing_entropy_norm": mr.get("routing_entropy_norm"),
                "examples_per_expert": mr.get("examples_per_expert"),
                "below_10k_floor": mr.get("below_10k_floor"),
                "active_params_k1": base["active_params"],
                "active_params_moe": mr["active_params"],
                "total_params_moe": mr.get("total_params"),
            })

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "scaling",
        "camera_id": profile.camera_id,
        "eval_slice": eval_slice,
        "outlier_metric": outlier_metric,
        "holdout_accessed": False,
        "oracle_leakage_violations": int(oracle_leakage_violations),
        "data_audit": dict(data_audit or {}),
        "zero_ml_baselines": dict(zero_ml_baselines or {}),
        "n_runs": len(enriched),
        "fits": fits_out,
        "qat_gaps": qat_gaps,
        "moe_comparisons": moe_cmp,
        "runs": enriched,
    }


# ---------------------------------------------------------------------------
# Strict 6-gate GO / NO-GO evaluator
# ---------------------------------------------------------------------------


REQUIRED_PREREG_FIELDS: tuple[str, ...] = (
    "failure_regime",
    "target_mae_um",
    "target_ece",
    "target_latency_ms",
    "falsification_run",
    "compute_budget",
)


def evaluate_six_gates(
    *,
    profile: ac.CameraProfile,
    sensitivity: Mapping[str, Any],
    scaling: Mapping[str, Any] | None,
    prereg: Mapping[str, Mapping[str, Any]] | None = None,
    fit_selection: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Evaluate the strict 6-gate GO / NO-GO rubric per candidate head (fail-closed)."""
    assert_not_holdout(split=str(sensitivity.get("split", "val")))
    sens_holdout = bool(sensitivity.get("holdout_accessed", True))
    scal_holdout = bool(scaling.get("holdout_accessed", True)) if scaling else False
    oracle_viol = int(scaling.get("oracle_leakage_violations", 0)) if scaling else 0
    safety_viol = int(sensitivity.get("safety_violations", 0))
    slew_viol = int(sensitivity.get("slew_undercuts", 0))
    o_kin_viol = int(sensitivity.get("o_kin_undercuts", 0))

    bmeta = sensitivity.get("baseline_meta") or {}
    cls_sat = bool(bmeta.get("saturated", False))
    cls_marg = bmeta.get("marginal_delta_hv")
    if cls_marg is not None and float(cls_marg) >= THRESH_CLASSICAL_MARGINAL_HV:
        cls_sat = False

    fits = (scaling or {}).get("fits", {})
    qat_gaps = (scaling or {}).get("qat_gaps", ())
    shap_s1 = (sensitivity.get("shapley") or {}).get("ceiling_s1") or {}
    shap_pre = (sensitivity.get("shapley") or {}).get("ceiling_pre_s1") or shap_s1
    prereg_map = prereg or {}
    sel_map = fit_selection or {}

    def _pick_fit(hm: str) -> tuple[str | None, Mapping[str, Any] | None]:
        if hm in sel_map and sel_map[hm] in fits:
            return sel_map[hm], fits[sel_map[hm]]
        lookup_hm = "H3_scene_s1" if hm == "H3_scene_pre_s1" else hm
        cands = [
            (k, v) for k, v in fits.items()
            if v.get("head_mode") == lookup_hm
        ]
        if not cands:
            return None, None
        # Prefer rich/lowest best_val_mae_um fit.
        cands.sort(key=lambda kv: float(kv[1]["best_val_mae_um"]))
        return cands[0]

    verdicts: dict[str, Any] = {}
    for hm in HEAD_MODES:
        hs = sensitivity.get("heads", {}).get(hm)
        if hs is None:
            continue
        core_h = "H3_scene" if hm.startswith("H3_scene") else hm
        ceil = hs.get("ceiling_1_5ms") or {}
        dhv50_max = float(ceil.get("delta_hv50", 0.0))
        dhv95_max = float(ceil.get("delta_hv95", 0.0))
        be = hs["breakeven"]
        mae_star = be["mae_um"]["joint"]["value"]
        ece_star = be["ece"]["hv50_fl5"]["value"]
        lat_star = be["latency_ms_at_ref_mae"]["joint"]["value"]
        if lat_star is None:
            lat_star = be["latency_ms_at_ceiling"]["joint"]["value"]

        fit_key, fit_entry = _pick_fit(hm)
        gates: dict[str, dict[str, Any]] = {}

        # G1: Classical saturation & non-trivial closed-loop ceiling.
        ceil_ok = dhv50_max >= THRESH_DHV50 and dhv95_max >= THRESH_DHV95
        g1_ok = cls_sat and ceil_ok
        g1_status = "PASS" if g1_ok else ("PENDING_CLASSICAL_SATURATION" if (ceil_ok and not cls_sat) else "FAIL")
        gates["G1_ceiling_and_saturation"] = {
            "pass": g1_ok,
            "status": g1_status,
            "detail": (
                f"classical_saturated={cls_sat} (marginal={cls_marg}), "
                f"dHV50_max={dhv50_max:+.4f} (>={THRESH_DHV50}), dHV95_max={dhv95_max:+.4f} (>={THRESH_DHV95})"
            ),
        }

        # G2: Non-redundant marginal value (Shapley / LOO).
        sh = shap_pre if hm == "H3_scene_pre_s1" else shap_s1
        phi50 = (sh.get("hv50") or {}).get("shapley", {}).get(core_h)
        loo50 = (sh.get("hv50") or {}).get("leave_one_out", {}).get(core_h)
        loo95 = (sh.get("hv95") or {}).get("leave_one_out", {}).get(core_h)
        g2_ok = (
            (phi50 is not None and float(phi50) >= THRESH_SHAPLEY_HV50)
            or (loo50 is not None and float(loo50) >= THRESH_SHAPLEY_HV50)
            or (loo95 is not None and float(loo95) >= THRESH_LOO_HV95)
        )
        gates["G2_marginal_shapley"] = {
            "pass": g2_ok,
            "status": "PASS" if g2_ok else ("UNMEASURED" if phi50 is None else "FAIL"),
            "detail": f"shapley_hv50={phi50}, loo_hv50={loo50}, loo_hv95={loo95}",
        }

        best_cl: Mapping[str, Any] | None = None
        if fit_entry is None:
            for gid, msg in (
                ("G3_latency_and_qat", "no local scaling/QAT grid measured for this head"),
                ("G4_scaling_slope", "no local (N, P) scaling-law fit measured for this head"),
                ("G5_closed_loop_translation", "no empirical scaling point mapped to closed-loop HV"),
            ):
                gates[gid] = {"pass": False, "status": "UNMEASURED", "detail": msg}
        else:
            mf = fit_entry["mae_fit"]
            kind = str(fit_entry["kind"])
            arch = str(fit_entry["arch"])
            feat = str(fit_entry["features"])
            fit_recipe = str(fit_entry.get("recipe", "default"))
            best_lat_ms = float(fit_entry["best_latency_int8_ms"])
            lat_ms = float(fit_entry.get("target_latency_int8_ms", best_lat_ms))
            lat_4x_ms = float(fit_entry.get("proj_4x_p_latency_int8_ms", lat_ms))
            pr_h = prereg_map.get(hm) or {}
            pr_k = max(1, int(pr_h.get("num_experts", 1)))
            pr_mi = pr_h.get("moe_init")
            ram_est = estimate_ram_bytes(int(mf["target_p"]) * pr_k, quant="int8", hidden_dim=512)
            rel_qats = [
                q for q in qat_gaps
                if q["kind"] == kind
                and q["arch"] == arch
                and q["features"] == feat
                and str(q.get("recipe", "default")) == fit_recipe
                and int(q.get("num_experts", 1)) == pr_k
                and (pr_k == 1 or pr_mi is None or str(q.get("moe_init", "cold")) == str(pr_mi))
            ]
            if rel_qats:
                max_n_q = max(int(q["n_train"]) for q in rel_qats)
                all_top_q = [q for q in rel_qats if int(q["n_train"]) == max_n_q]
                tp_int = int(round(float(mf["target_p"])))
                tp_tol = max(1, int(round(0.05 * tp_int)))
                scoped_q = [
                    q for q in all_top_q
                    if q.get("target_active_params") is not None
                    and abs(int(q["target_active_params"]) - tp_int) <= tp_tol
                ]
                if scoped_q:
                    top_q = scoped_q
                    p_scope = f"target_p={tp_int}"
                else:
                    top_q = all_top_q
                    p_scope = "all_p"
                worst_rel = max(float(q["rel_mae_gap"]) for q in top_q)
                pre_drops = (
                    [float(q["delta_hv50_drop_pre_s1_cal"]) for q in top_q if q.get("delta_hv50_drop_pre_s1_cal") is not None]
                    if hm == "H3_scene_pre_s1"
                    else []
                )
                cal_drops = [float(q["delta_hv50_drop_cal"]) for q in top_q if q.get("delta_hv50_drop_cal") is not None]
                raw_drops = [float(q["delta_hv50_drop"]) for q in top_q if q.get("delta_hv50_drop") is not None]
                if pre_drops:
                    worst_drop = max(pre_drops)
                    drop_lbl = "dhv50_drop_pre_s1_cal"
                elif cal_drops:
                    worst_drop = max(cal_drops)
                    drop_lbl = "dhv50_drop_cal"
                else:
                    worst_drop = max(raw_drops) if raw_drops else 0.0
                    drop_lbl = "dhv50_drop"
                qat_ok = worst_rel <= THRESH_QAT_REL_MAE_GAP and worst_drop <= THRESH_QAT_DHV50_DROP
                qat_msg = (
                    f"K={pr_k}, scope={p_scope} (n={len(top_q)}/{len(all_top_q)}), "
                    f"int8_rel_mae_gap={worst_rel:+.3f}, {drop_lbl}={worst_drop:+.4f}"
                )
            else:
                qat_ok = False
                qat_msg = f"no matched INT8 STE-QAT pair (K={pr_k})"
            lat_ok = lat_star is not None and lat_ms <= float(lat_star)
            ram_ok = ram_est <= int(profile.compute.ram_budget_bytes)
            g3_ok = lat_ok and ram_ok and qat_ok
            gates["G3_latency_and_qat"] = {
                "pass": g3_ok,
                "status": "PASS" if g3_ok else "FAIL",
                "detail": f"lat_int8={lat_ms:.2f} ms (max*={lat_star}), ram={ram_est} B (ok={ram_ok}), {qat_msg}",
            }

            # Map onto hm's own surface (and re-diagnose) for H3_scene_pre_s1 so it
            # is judged against the pre-S1 partition rather than inheriting H3_scene_s1.
            if hm == "H3_scene_pre_s1":
                mapped_out = float(
                    fit_entry.get("best_val_mapped_outlier_rate", fit_entry["best_val_outlier_rate"])
                )
                edir_pre = str(fit_entry.get("best_val_ece_cal_dir", "over"))
                best_cl = fit_entry.get("best_closed_loop_pre_s1_cal") or interpolate_closed_loop(
                    hs,
                    mae_um=float(fit_entry["best_val_mae_um"]),
                    outlier_rate=mapped_out,
                    ece=float(fit_entry["best_val_ece_cal"]),
                    latency_ms=best_lat_ms,
                    ece_dir=edir_pre,
                )
                proj_10x_pre = interpolate_closed_loop(
                    hs,
                    mae_um=float(mf["proj_10x_n"]),
                    outlier_rate=mapped_out,
                    ece=float(fit_entry["best_val_ece_cal"]),
                    latency_ms=best_lat_ms,
                    ece_dir=edir_pre,
                )
                proj_4x_pre = interpolate_closed_loop(
                    hs,
                    mae_um=float(mf["proj_4x_p"]),
                    outlier_rate=mapped_out,
                    ece=float(fit_entry["best_val_ece_cal"]),
                    latency_ms=lat_4x_ms,
                    ece_dir=edir_pre,
                )
                proj_cl = fit_entry.get("proj_target_closed_loop_pre_s1") or interpolate_closed_loop(
                    hs,
                    mae_um=float(mf["proj_target"]),
                    outlier_rate=mapped_out,
                    ece=float(fit_entry["best_val_ece_cal"]),
                    latency_ms=lat_ms,
                    ece_dir=edir_pre,
                )
                ci_m = (mf.get("ci95") or {}).get("proj_target")
                if fit_entry.get("proj_target_pre_s1_delta_hv50_ci95") is not None:
                    proj_ci = list(fit_entry["proj_target_pre_s1_delta_hv50_ci95"])
                elif ci_m:
                    v_a = interpolate_closed_loop(
                        hs, mae_um=float(ci_m[1]), outlier_rate=mapped_out,
                        ece=float(fit_entry["best_val_ece_cal"]), latency_ms=lat_ms,
                        ece_dir=edir_pre,
                    )["delta_hv50"]
                    v_b = interpolate_closed_loop(
                        hs, mae_um=float(ci_m[0]), outlier_rate=mapped_out,
                        ece=float(fit_entry["best_val_ece_cal"]), latency_ms=lat_ms,
                        ece_dir=edir_pre,
                    )["delta_hv50"]
                    v_mid = float(proj_cl["delta_hv50"])
                    proj_ci = [min(v_a, v_b, v_mid), max(v_a, v_b, v_mid)]
                else:
                    proj_ci = None
                diag, _ = diagnose_bottleneck(
                    mae_fit=mf,
                    best_run={
                        "val_mae_um": fit_entry["best_val_mae_um"],
                        "val_ece": fit_entry["best_val_ece"],
                        "val_ece_cal": fit_entry["best_val_ece_cal"],
                        "val_outlier_rate": mapped_out,
                        "latency_int8_ms": best_lat_ms,
                    },
                    smallest_n_run=None,
                    head_sens=hs,
                    proj_10x_cl=proj_10x_pre,
                    proj_4x_cl=proj_4x_pre,
                    best_cl=best_cl,
                    best_cal_cl=best_cl,
                    smallest_cl=None,
                )
            else:
                best_cl = fit_entry.get("best_closed_loop_cal") or fit_entry.get("best_closed_loop")
                proj_cl = fit_entry.get("proj_target_closed_loop")
                proj_ci = fit_entry.get("proj_target_delta_hv50_ci95")
                diag = str(fit_entry["diagnosis"])

            # G4: Non-saturated scaling slope & reachable break-even.
            ci_rem = (mf.get("ci95") or {}).get("rem_total_frac")
            ci_pos = ci_rem is not None and float(ci_rem[0]) > 0.0
            r2_ok = float(mf["r2"]) >= THRESH_FIT_R2
            conv_ok = len(fit_entry.get("undertrained_runs", ())) == 0
            diag_ok = diag in (DIAG_DATA_BOUND, DIAG_CAPACITY_BOUND)
            rem_ok = float(mf["rem_total_frac"]) >= THRESH_REDUCIBLE_FRAC and ci_pos
            reach_ok = (
                mae_star is not None
                and float(mf["e_inf"]) < float(mae_star)
                and float(mf["proj_target"]) <= float(mae_star)
            )
            g4_ok = r2_ok and conv_ok and diag_ok and rem_ok and reach_ok
            gates["G4_scaling_slope"] = {
                "pass": g4_ok,
                "status": "PASS" if g4_ok else "FAIL",
                "detail": (
                    f"R2={mf['r2']:.3f}, converged={conv_ok}, diag={diag}, "
                    f"rem_frac={mf['rem_total_frac']:.3f} (ci95={ci_rem}), "
                    f"E_inf={mf['e_inf']:.1f}, proj_target={mf['proj_target']:.1f}, MAE*={mae_star}"
                ),
            }

            # G5: Closed-loop translation.

            if best_cl is None or proj_cl is None:
                gates["G5_closed_loop_translation"] = {
                    "pass": False, "status": "UNMEASURED", "detail": "missing closed-loop projection",
                }
            else:
                p50 = float(proj_cl["delta_hv50"])
                p95 = float(proj_cl["delta_hv95"])
                pfl5 = float(proj_cl["delta_hv50_fl5"])
                incr50 = p50 - float(best_cl["delta_hv50"])
                ece_cal = float(fit_entry["best_val_ece_cal"])
                ece_ok = ece_star is not None and ece_cal <= float(ece_star)
                ci_ok = proj_ci is not None and float(proj_ci[0]) > 0.0
                g5_ok = (
                    p50 >= THRESH_DHV50
                    and p95 >= THRESH_DHV95
                    and incr50 >= THRESH_DHV50_INCR
                    and pfl5 >= 0.0
                    and ece_ok
                    and ci_ok
                    and diag != DIAG_OBJECTIVE_CAL_BOUND
                )
                gates["G5_closed_loop_translation"] = {
                    "pass": g5_ok,
                    "status": "PASS" if g5_ok else "FAIL",
                    "detail": (
                        f"proj_dHV50={p50:+.4f} (ci95={proj_ci}, incr={incr50:+.4f}), "
                        f"proj_dHV95={p95:+.4f}, proj_dHV50_fl5={pfl5:+.4f}, "
                        f"ece_cal={ece_cal:.3f} (ECE*={ece_star})"
                    ),
                }

        # G6: Hygiene & pre-registration readiness.
        pr = prereg_map.get(hm) or {}
        missing_pr = [f for f in REQUIRED_PREREG_FIELDS if pr.get(f) in (None, "")]
        moe_k = int(pr.get("num_experts", 1))
        moe_topk = int(pr.get("top_k", 1))
        moe_n = float(pr.get("target_n", (fit_entry["mae_fit"]["target_n"] if fit_entry else 0.0)))
        moe_ok = moe_k <= 1 or (moe_n * moe_topk / moe_k) >= ac.MOE_MIN_EXAMPLES_PER_EXPERT
        hyg_ok = (
            (not sens_holdout)
            and (not scal_holdout)
            and oracle_viol == 0
            and safety_viol == 0
            and slew_viol == 0
            and o_kin_viol == 0
        )
        g6_ok = hyg_ok and moe_ok and not missing_pr
        gates["G6_hygiene_and_prereg"] = {
            "pass": g6_ok,
            "status": "PASS" if g6_ok else "FAIL",
            "detail": (
                f"hygiene_ok={hyg_ok} (holdout={sens_holdout or scal_holdout}, oracle={oracle_viol}, "
                f"safety={safety_viol}, slew={slew_viol}, o_kin={o_kin_viol}), moe_floor_ok={moe_ok}, "
                f"missing_prereg={missing_pr}"
            ),
        }

        failing = [gid for gid, g in gates.items() if not g["pass"]]
        if not failing:
            verdict = "GO"
            disposition = "MOTIVATED_FOR_OWNER_REVIEW"
        elif fit_entry is None:
            verdict = "NO-GO (UNMEASURED)"
            disposition = "UNMEASURED"
        else:
            verdict = "NO-GO"
            local_win = (
                best_cl is not None
                and hyg_ok
                and float(best_cl.get("delta_hv50", 0.0)) >= THRESH_DHV50
                and float(best_cl.get("delta_hv95", 0.0)) >= THRESH_DHV95
                and float(best_cl.get("delta_hv50_fl5", -1.0)) >= 0.0
                and gates["G3_latency_and_qat"]["pass"]
                and not (
                    gates["G4_scaling_slope"]["pass"]
                    and gates["G5_closed_loop_translation"]["pass"]
                )
            )
            disposition = "LOCAL_WIN_SCALING_SATURATED" if local_win else "NO_GO"
        verdicts[hm] = {
            "label": HEAD_LABELS[hm],
            "frontier_partition": hs["frontier_partition"],
            "fit_key": fit_key,
            "verdict": verdict,
            "disposition": disposition,
            "passed_count": 6 - len(failing),
            "failing_gates": failing,
            "gates": gates,
            "preregistration": dict(pr) if verdict == "GO" else None,
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "gate",
        "camera_id": profile.camera_id,
        "benchmark_id": sensitivity.get("benchmark_id"),
        "holdout_accessed": sens_holdout or scal_holdout,
        "n_go": sum(1 for v in verdicts.values() if v["verdict"] == "GO"),
        "n_total": len(verdicts),
        "verdicts": verdicts,
    }


# ---------------------------------------------------------------------------
# Markdown formatters
# ---------------------------------------------------------------------------


def _fmt_be(entry: Mapping[str, Any], unit: str = "", prec: int = 1) -> str:
    st = entry.get("status")
    v = entry.get("value")
    if v is None:
        return "unreachable"
    prefix = ">" if st == "above_max_grid" else ""
    return f"{prefix}{float(v):.{prec}f}{unit}"


def _fmt_opt(v: float | None, fmt: str = "+.4f") -> str:
    return "n/a" if v is None else format(float(v), fmt)


def format_sensitivity_markdown(rep: Mapping[str, Any]) -> str:
    bs = rep["baseline_s1"]
    bp = rep["baseline_pre_s1"]
    lines = [
        f"# Closed-Loop AF Head Sensitivity — `{rep['camera_id']}` (`{rep['benchmark_id']}`)",
        "",
        f"- Backend: `{rep['backend']}` | Split: `{rep['split']}` | `holdout_accessed={rep['holdout_accessed']}`",
        f"- CoC crit / false-lock: `{rep['coc_crit_um']:.1f}` / `{rep['coc_false_lock_um']:.1f}` um (half-DoF `{rep['half_dof_um']:.1f}` um, `{rep['um_per_step']:.2f}` um/step)",
        f"- Baseline S1-only: `HV50={bs['hv50']:.4f}`, `HV50(FL<=5%)={bs['hv50_fl5']:.4f}`, `HV95={bs['hv95']:.4f}`",
        f"- Baseline pre-S1 (separate partition): `HV50={bp['hv50']:.4f}`, `HV50(FL<=5%)={bp['hv50_fl5']:.4f}`, `HV95={bp['hv95']:.4f}`",
        f"- Safety violations: `{rep['safety_violations']}` | Slew undercuts: `{rep['slew_undercuts']}`",
        "",
        "## Ceilings (0-error @ 1.5 ms) & Joint Break-Even (`+0.010 HV50` & `+0.015 HV95`)",
        "",
        "| Head | Partition | dHV50_max | dHV50_fl5_max | dHV95_max | MAE* (joint) | ECE* (FL<=5%) | Out* (FL<=5%) | lat_max* (ref / ceil) |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for hm, hs in rep["heads"].items():
        c = hs.get("ceiling_1_5ms") or {}
        be = hs["breakeven"]
        lines.append(
            f"| `{hm}` | {hs['frontier_partition']} | "
            f"{_fmt_opt(c.get('delta_hv50'))} | {_fmt_opt(c.get('delta_hv50_fl5'))} | {_fmt_opt(c.get('delta_hv95'))} | "
            f"{_fmt_be(be['mae_um']['joint'], ' um', 1)} | "
            f"{_fmt_be(be['ece']['hv50_fl5'], '', 3)} | "
            f"{_fmt_be(be['outlier_rate']['hv50_fl5'], '', 3)} | "
            f"{_fmt_be(be['latency_ms_at_ref_mae']['joint'], ' ms', 1)} / {_fmt_be(be['latency_ms_at_ceiling']['joint'], ' ms', 1)} |"
        )
    lines += [
        "",
        "## Partial Derivatives (around `MAE=20 um, out=0.02, ECE=0.05, lat=1.5 ms`)",
        "",
        "| Head | dHV50/d(ln MAE) | +HV50 / 2x MAE | dHV50_fl5/d(ECE) | dHV50_fl5/d(out) | dHV50/d(lat ms) | ms eq. 2x MAE |",
        "|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for hm, hs in rep["heads"].items():
        d50 = hs["derivatives"]["hv50"]
        dfl = hs["derivatives"]["hv50_fl5"]
        lines.append(
            f"| `{hm}` | {_fmt_opt(d50['d_hv_d_log_mae'])} | {_fmt_opt(d50['d_hv_per_2x_mae_halving'])} | "
            f"{_fmt_opt(dfl['d_hv_d_ece'])} | {_fmt_opt(dfl['d_hv_d_outlier_rate'])} | "
            f"{_fmt_opt(d50['d_hv_d_latency_ms'], '+.5f')} | {_fmt_opt(d50['latency_ms_equiv_to_2x_mae'], '.2f')} |"
        )
    for suite, smap in rep.get("shapley", {}).items():
        s50 = smap["hv50"]
        s95 = smap["hv95"]
        lines += [
            "",
            f"## Exact Shapley & Leave-One-Out (`{suite}`, `v0={s50['v_empty']:.4f} -> v_full={s50['v_full']:.4f}`)",
            "",
            "| Head | Solo dHV50 | Shapley HV50 | LOO HV50 | Shapley HV95 | LOO HV95 |",
            "|:---|---:|---:|---:|---:|---:|",
        ]
        for h in CORE_HEADS:
            lines.append(
                f"| `{h}` | {s50['solo'][h]:+.4f} | {s50['shapley'][h]:+.4f} | {s50['leave_one_out'][h]:+.4f} | "
                f"{s95['shapley'][h]:+.4f} | {s95['leave_one_out'][h]:+.4f} |"
            )
    return "\n".join(lines) + "\n"


def format_scaling_markdown(rep: Mapping[str, Any]) -> str:
    lines = [
        f"# Local AF Scaling-Law Report — `{rep['camera_id']}`",
        "",
        f"- Runs: `{rep['n_runs']}` | `holdout_accessed={rep['holdout_accessed']}` | `oracle_leakage_violations={rep['oracle_leakage_violations']}`",
        "",
        "## Power-Law Fits: `MAE(N, P) = E_inf + A * N^(-alpha) + B * P^(-beta)`",
        "",
        "| Group | Best MAE (um) | E_inf (um) | alpha | beta | R2 | rem_data | rem_cap | Diagnosis |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|:---|",
    ]
    for gk, fe in rep["fits"].items():
        mf = fe["mae_fit"]
        lines.append(
            f"| `{gk}` | {fe['best_val_mae_um']:.2f} | {mf['e_inf']:.2f} | "
            f"{mf['alpha']:.3f} | {mf['beta']:.3f} | {mf['r2']:.3f} | "
            f"{100*mf['rem_data_frac']:.1f}% | {100*mf['rem_cap_frac']:.1f}% | `{fe['diagnosis']}` |"
        )
    if rep["qat_gaps"]:
        lines += [
            "",
            "## INT8 STE-QAT vs FP32 Gap",
            "",
            "| Kind | Arch/Feat | N | P_active | K | FP32 MAE | INT8 MAE | Rel Gap | dNLL |",
            "|:---|:---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for q in rep["qat_gaps"]:
            lines.append(
                f"| `{q['kind']}` | {q['arch']}/{q['features']} | {q['n_train']} | {q['target_active_params']} | "
                f"{q['num_experts']} | {q['fp32_mae_um']:.2f} | {q['int8_mae_um']:.2f} | "
                f"{100*q['rel_mae_gap']:+.2f}% | {q['delta_nll']:+.4f} |"
            )
    return "\n".join(lines) + "\n"


def format_gate_markdown(rep: Mapping[str, Any]) -> str:
    lines = [
        f"# Pre-Scale 6-Gate Motivation Verdict — `{rep['camera_id']}` (`{rep.get('benchmark_id')}`)",
        "",
        f"- GO heads: `{rep['n_go']} / {rep['n_total']}` | `holdout_accessed={rep['holdout_accessed']}`",
        "",
        "| Head | Partition | Fit | Verdict | Passed | Failing Gates |",
        "|:---|:---|:---|:---|---:|:---|",
    ]
    for hm, v in rep["verdicts"].items():
        fg = ", ".join(f"`{g}`" for g in v["failing_gates"]) or "none"
        lines.append(
            f"| `{hm}` | {v['frontier_partition']} | `{v['fit_key'] or '-'}` | "
            f"**{v['verdict']}** | {v['passed_count']}/6 | {fg} |"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI entry points
# ---------------------------------------------------------------------------


def _parse_csv_ints(s: str) -> list[int]:
    return [int(x.strip().replace("_", "")) for x in s.split(",") if x.strip()]


def _parse_csv_strs(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def _write_outputs(rep: Mapping[str, Any], md: str, out_json: Path, out_md: Path | None) -> None:
    assert_not_holdout(paths=[out_json, out_md])
    ac.atomic_write_json(out_json, rep)
    if out_md is not None:
        ac.atomic_write_text(out_md, md)


def _run_sensitivity(args: argparse.Namespace, profile: ac.CameraProfile) -> int:
    assert_not_holdout(split=args.split, paths=[args.grid_json, args.baseline_json, args.out_json, args.out_md])
    coc_crit, coc_fl = _camera_coc_thresholds(profile, args.coc_crit_um, args.coc_fl_um)

    if args.grid_json:
        raw = json.loads(Path(args.grid_json).read_text(encoding="utf-8"))
        _check_input_doc(raw, "grid_json", expected_camera=profile.camera_id, default_split=args.split)
        baseline_s1 = raw["baseline_s1"]
        baseline_pre = raw.get("baseline_pre_s1")
        records = raw["records"]
        coalitions = raw.get("coalitions", [])
        backend = str(raw.get("backend", "external_grid"))
        bench_id = str(raw.get("benchmark_id", args.benchmark_id))
        coc_crit = float(raw.get("coc_crit_um", coc_crit))
        coc_fl = float(raw.get("coc_false_lock_um", coc_fl))
        bmeta = raw.get("baseline_meta")
    elif args.eval_cmd:
        req = {
            "camera_id": profile.camera_id,
            "split": args.split,
            "seed": args.seed,
            "benchmark_id": args.benchmark_id,
            "grid": build_sensitivity_grid(smoke=args.smoke),
            "coalitions": build_coalition_specs(),
        }
        proc = subprocess.run(
            shlex.split(args.eval_cmd),
            input=json.dumps(req),
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"eval-cmd failed (rc={proc.returncode}): {proc.stderr[-1000:]}")
        raw = json.loads(proc.stdout)
        _check_input_doc(raw, "eval-cmd stdout", expected_camera=profile.camera_id, default_split=args.split)
        baseline_s1 = raw["baseline_s1"]
        baseline_pre = raw.get("baseline_pre_s1")
        records = raw["records"]
        coalitions = raw.get("coalitions", [])
        backend = str(raw.get("backend", "external_cmd"))
        bench_id = str(raw.get("benchmark_id", args.benchmark_id))
        coc_crit = float(raw.get("coc_crit_um", coc_crit))
        coc_fl = float(raw.get("coc_false_lock_um", coc_fl))
        bmeta = raw.get("baseline_meta")
    else:
        alphas = (0.0, 0.25, 0.55, 0.8, 1.0) if args.smoke else DEFAULT_ALPHAS
        tpr = args.trials_per_regime if args.trials_per_regime is not None else (3 if args.smoke else 40)
        baseline_s1 = _eval_analytic_config(
            profile, {}, seed=args.seed, trials_per_regime=tpr,
            alphas=alphas, coc_crit_um=coc_crit, coc_fl_um=coc_fl,
        )
        baseline_pre = baseline_s1
        records = []
        for cfg in build_sensitivity_grid(smoke=args.smoke):
            hm = cfg["head_mode"]
            core_h = "H3_scene" if hm.startswith("H3_scene") else hm
            spec = HeadSpec(
                mae_um=cfg["mae_um"], outlier_rate=cfg["outlier_rate"],
                ece=cfg["ece"], latency_ms=cfg["latency_ms"],
                ece_dir=cfg["ece_dir"], pre_s1=cfg["pre_s1"],
            )
            res = _eval_analytic_config(
                profile, {core_h: spec}, seed=args.seed, trials_per_regime=tpr,
                alphas=alphas, coc_crit_um=coc_crit, coc_fl_um=coc_fl,
            )
            records.append({**cfg, **res})
        coalitions = []
        for cspec in build_coalition_specs():
            if args.smoke and cspec["suite"] != "ceiling_s1":
                continue
            hmap = {k: HeadSpec(**v) for k, v in cspec["heads"].items()}
            res = _eval_analytic_config(
                profile, hmap, seed=args.seed, trials_per_regime=tpr,
                alphas=alphas, coc_crit_um=coc_crit, coc_fl_um=coc_fl,
            )
            coalitions.append({**cspec, **res})
        backend = "analytic_reference"
        bench_id = args.benchmark_id
        bmeta = {"label": "analytic_classical", "saturated": False, "marginal_delta_hv": None}

    if args.baseline_json:
        bo = json.loads(Path(args.baseline_json).read_text(encoding="utf-8"))
        _check_input_doc(bo, str(args.baseline_json), expected_camera=profile.camera_id, default_split="val")
        if "baseline_s1" in bo:
            baseline_s1 = bo["baseline_s1"]
        if "baseline_pre_s1" in bo:
            baseline_pre = bo["baseline_pre_s1"]
        if "baseline_meta" in bo:
            bmeta = bo["baseline_meta"]

    rep = analyze_sensitivity_records(
        profile=profile,
        benchmark_id=bench_id,
        backend=backend,
        split=args.split,
        baseline_s1=baseline_s1,
        baseline_pre_s1=baseline_pre,
        records=records,
        coalitions=coalitions,
        coc_crit_um=coc_crit,
        coc_fl_um=coc_fl,
        baseline_meta=bmeta,
    )
    _write_outputs(rep, format_sensitivity_markdown(rep), Path(args.out_json), Path(args.out_md) if args.out_md else None)
    return 0


def _run_scaling(args: argparse.Namespace, profile: ac.CameraProfile) -> int:
    assert_not_holdout(
        split=args.split,
        paths=[
            *(args.data_dir or ()),
            *(args.train_cache or ()),
            *(args.val_cache or ()),
            *(args.runs_json or ()),
            args.save_cache,
            args.sensitivity_json,
            args.closed_loop_json,
            args.out_json,
            args.out_md,
        ],
    )
    assert_not_holdout(split=args.train_split)
    assert_not_holdout(split=args.val_split)
    _, coc_fl = _camera_coc_thresholds(profile, args.coc_crit_um, args.coc_fl_um)
    fl_def_um = coc_fl * profile.lens.min_f_number

    if args.extract_only:
        if not args.data_dir or not args.save_cache:
            raise ValueError("--extract-only requires --data-dir and --save-cache")
        import numpy as np
        cache = extract_corpus_cache(
            args.data_dir,
            kind=args.kind,
            split=args.split,
            camera_id=profile.camera_id,
            features=args.features,
            um_per_step=profile.lens.um_per_step,
            defocus_scale_um=args.defocus_scale_um,
            include_images=args.include_images,
            workers=args.workers,
            max_samples=args.max_samples,
            seed=args.seed,
            profile=profile,
            stack_k=args.stack_k,
            pair_mode=args.pair_mode,
            shard_kind=args.shard_kind,
            anchor_mode=(
                ("expected_travel" if args.features == ac.FeatureMode.SPATIAL2D.value else "legacy_2m")
                if args.scene_anchor == "auto" else args.scene_anchor
            ) if args.kind == "scenenet" else "legacy_2m",
        )
        out_p = Path(args.save_cache)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(".part.npz")
        np.savez(tmp_p, **cache)
        os.replace(tmp_p, out_p)
        print(json.dumps({
            "saved": str(out_p),
            "kind": args.kind,
            "split": args.split,
            "features": args.features,
            "n_samples": int(cache["x"].shape[0]),
            "feat_dim": int(cache["x"].shape[1]),
            "n_groups": int(np.unique(cache["group_hash"]).size),
            "has_img": "img" in cache,
            "holdout_accessed": False,
        }))
        return 0

    runs: list[dict[str, Any]] = []
    zero_ml: dict[str, Any] = {}
    data_audit: dict[str, Any] = {}
    oracle_viol = 0

    if args.runs_json:
        by_rid: dict[str, int] = {}
        for rp in args.runs_json:
            doc = json.loads(Path(rp).read_text(encoding="utf-8"))
            _check_input_doc(doc, str(rp), expected_camera=profile.camera_id)
            oracle_viol += int(doc.get("oracle_leakage_violations", 0))
            for rec in doc.get("runs", []):
                rid = str(rec.get("run_id", ""))
                if rid and rid in by_rid:
                    runs[by_rid[rid]] = rec
                else:
                    if rid:
                        by_rid[rid] = len(runs)
                    runs.append(rec)
            for k, v in (doc.get("zero_ml_baselines") or {}).items():
                if k in zero_ml and isinstance(zero_ml[k], dict) and isinstance(v, Mapping):
                    for sk, sv in v.items():
                        if sk in zero_ml[k] and isinstance(zero_ml[k][sk], dict) and isinstance(sv, Mapping):
                            for ssk, ssv in sv.items():
                                zero_ml[k][sk].setdefault(ssk, ssv)
                        else:
                            zero_ml[k].setdefault(sk, sv)
                else:
                    zero_ml.setdefault(k, v)
            for k, v in (doc.get("data_audit") or {}).items():
                data_audit.setdefault(k, v)
    else:
        jax, jnp, np = _import_jax_np()
        need_spatial = args.arch in ("conv", "physics_res")
        if args.train_cache and args.val_cache:
            tr = _load_and_merge_caches(args.train_cache, expected_split_prefix="train")
            va = _load_and_merge_caches(args.val_cache, expected_split_prefix="val")
        elif args.data_dir:
            tr = extract_corpus_cache(
                args.data_dir, kind=args.kind, split=args.train_split,
                camera_id=profile.camera_id, features=args.features,
                um_per_step=profile.lens.um_per_step, defocus_scale_um=args.defocus_scale_um,
                include_images=need_spatial, workers=args.workers,
                max_samples=args.max_samples, seed=args.seed,
                profile=profile, stack_k=args.stack_k,
                pair_mode=args.pair_mode, shard_kind=args.shard_kind,
            )
            va = extract_corpus_cache(
                args.data_dir, kind=args.kind, split=args.val_split,
                camera_id=profile.camera_id, features=args.features,
                um_per_step=profile.lens.um_per_step, defocus_scale_um=args.defocus_scale_um,
                include_images=need_spatial, workers=args.workers,
                max_samples=args.max_val_samples, seed=args.seed + 1,
                profile=profile, stack_k=args.stack_k,
                pair_mode=args.pair_mode, shard_kind=args.shard_kind,
            )
        else:
            raise ValueError("--mode scaling requires --runs-json, --train-cache/--val-cache, or --data-dir")

        # Verify zero train/val group_hash overlap (fail-closed on leakage).
        tr_groups = np.unique(tr["group_hash"])
        va_groups = np.unique(va["group_hash"])
        overlap = int(np.intersect1d(tr_groups, va_groups).size)
        if overlap > 0:
            raise bench.SplitHygieneError(
                f"detected {overlap} overlapping group_hash entries between train and val"
            )

        eff_anchor = (
            ("expected_travel" if args.features == ac.FeatureMode.SPATIAL2D.value else "legacy_2m")
            if args.scene_anchor == "auto" else str(args.scene_anchor)
        ) if args.kind == "scenenet" else "legacy_2m"
        tr_anc_meta = str(tr.pop("_meta_anchor_mode", tr.get("meta_anchor_mode", "")))
        va_anc_meta = str(va.pop("_meta_anchor_mode", va.get("meta_anchor_mode", "")))
        if args.kind == "scenenet" and "shoot_f" in tr and "fl_mm" in tr and "nom_opt_um" in tr:
            for buf in (tr, va):
                am_u, as_u, _, _ = ag4.scene_anchor_arrays_np(
                    np, profile, shoot_f=buf["shoot_f"], fl_mm=buf["fl_mm"],
                    nom_opt_um=buf["nom_opt_um"], defocus_scale_um=args.defocus_scale_um,
                    anchor_mode=eff_anchor,
                )
                buf["anchor_mu_um"] = am_u
                buf["anchor_sig_um"] = as_u
                if args.features == ac.FeatureMode.SPATIAL2D.value and buf["x"].shape[1] >= 6:
                    zp_u = am_u.astype(np.float64) + buf["nom_opt_um"].astype(np.float64)
                    buf["x"][:, -6] = np.clip(zp_u / float(args.defocus_scale_um), 0.0, 15.0).astype(np.float32)
                    buf["x"][:, -5] = (np.log1p(np.maximum(as_u, 0.0)) / 6.0).astype(np.float32)
        elif args.kind == "scenenet" and eff_anchor != "legacy_2m" and "nom_opt_um" in tr:
            for buf, b_anc in ((tr, tr_anc_meta), (va, va_anc_meta)):
                if b_anc == eff_anchor:
                    continue
                sf = np.full_like(buf["nom_opt_um"], float(profile.lens.min_f_number), dtype=np.float32)
                fl = np.full_like(buf["nom_opt_um"], float(profile.lens.focal_length_mm), dtype=np.float32)
                am_u, as_u, _, _ = ag4.scene_anchor_arrays_np(
                    np, profile, shoot_f=sf, fl_mm=fl,
                    nom_opt_um=buf["nom_opt_um"], defocus_scale_um=args.defocus_scale_um,
                    anchor_mode=eff_anchor,
                )
                buf["anchor_mu_um"] = am_u
                buf["anchor_sig_um"] = as_u
        # Group-disjoint val_sel (early-stop + temperature T) vs val_eval (unbiased metrics).
        vsplit_mode = str(getattr(args, "val_split_mode", "legacy_hash5"))
        vsplit_audit: dict[str, Any] | None = None
        if vsplit_mode == "legacy_hash5":
            sel_mask = (va["group_hash"] % np.uint64(5)) == np.uint64(0)
            if not np.any(sel_mask) or np.all(sel_mask):
                raise RuntimeError("val_sel / val_eval group split is empty")
            ev_mask = ~sel_mask
            eff_va_gh = va["group_hash"]
            if args.max_val_samples is not None:
                rng_v = np.random.default_rng(args.seed + 7)
                sel_idx = np.flatnonzero(sel_mask)
                ev_idx = np.flatnonzero(ev_mask)
                cap_s = max(128, args.max_val_samples // 5)
                cap_e = max(512, args.max_val_samples - cap_s)
                if sel_idx.size > cap_s:
                    sel_idx = np.sort(rng_v.choice(sel_idx, size=cap_s, replace=False))
                if ev_idx.size > cap_e:
                    ev_idx = np.sort(rng_v.choice(ev_idx, size=cap_e, replace=False))
            else:
                sel_idx = np.flatnonzero(sel_mask)
                ev_idx = np.flatnonzero(ev_mask)
        else:
            import af_sem1 as as1
            sgh_v, sgr_v, ford_v = va.get("subgroup_hash"), va.get("subgroup_granularity"), va.get("frame_order")
            if getattr(args, "val_dedup_index", None):
                lut = as1.derive_subgroups_from_dedup_index(args.val_dedup_index, split_filter=args.val_split)
                sgh_v, sgr_v, ford_v, _ = as1.attach_subgroups_np(np, va["sample_hash"], va["group_hash"], lut)
            vsr = as1.split_val_sel_eval(
                np, va["group_hash"], mode=vsplit_mode,
                source_stratum=va.get("source_stratum"), sample_hash=va.get("sample_hash"),
                subgroup_hash=sgh_v, subgroup_granularity=sgr_v, frame_order=ford_v,
                depth_kind=va.get("depth_kind"), seed=args.seed,
            )
            eff_va_gh = vsr.eff_group_hash
            vsplit_audit = vsr.audit
            sel_idx = np.flatnonzero(vsr.sel_mask)
            ev_idx = np.flatnonzero(vsr.ev_mask)
            if args.max_val_samples is not None:
                rng_v = np.random.default_rng(args.seed + 7)
                cap_s = max(128, args.max_val_samples // 5)
                cap_e = max(512, args.max_val_samples - cap_s)
                sel_idx = as1.cap_stratified_indices(np, sel_idx, cap_s, va.get("source_stratum"), rng_v)
                ev_idx = as1.cap_stratified_indices(np, ev_idx, cap_e, va.get("source_stratum"), rng_v)

        sel_ev_overlap = int(
            np.intersect1d(np.unique(eff_va_gh[sel_idx]), np.unique(eff_va_gh[ev_idx])).size
        )
        if sel_ev_overlap > 0:
            raise bench.SplitHygieneError(
                f"detected {sel_ev_overlap} overlapping group_hash entries between val_sel and val_eval"
            )

        def _dk_counts(arr: Any) -> dict[str, int]:
            vals, cnts = np.unique(np.asarray(arr, dtype=np.int32), return_counts=True)
            return {f"dk{int(v)}": int(c) for v, c in zip(vals, cnts)}

        ev_sub = {k: va[k][ev_idx] for k in ("y_um", "cmd_um", "ev", "depth_kind")}
        if "cls_mu_um" in va:
            ev_sub["cls_mu_um"] = va["cls_mu_um"][ev_idx]
            ev_sub["cls_sig_um"] = va["cls_sig_um"][ev_idx]
        if "anchor_mu_um" in va and "anchor_sig_um" in va:
            ev_sub["anchor_mu_um"] = va["anchor_mu_um"][ev_idx]
            ev_sub["anchor_sig_um"] = va["anchor_sig_um"][ev_idx]
        for ok_k in ("is_bimodal", "fg_tiles16", "tile_defocus_um16", "obs_tile_mu_um16"):
            if ok_k in va:
                ev_sub[ok_k] = va[ok_k][ev_idx]
        zml = _compute_zero_ml_baselines(
            np, tr, ev_sub, defocus_scale_um=args.defocus_scale_um, fl_def_um=fl_def_um
        )
        zero_ml[args.kind] = zml
        if args.features in ac.AFDS_PHYSICS_FEATURE_MODES:
            zero_ml[f"{args.kind}:{args.features}"] = zml
            if args.recipe_tag:
                zero_ml[f"{args.kind}:{args.features}:{args.recipe_tag}"] = zml
        data_audit[f"{args.kind}:{args.features}"] = {
            "n_train_pool": int(tr["x"].shape[0]),
            "n_train_groups": int(tr_groups.size),
            "n_val_sel": int(sel_idx.size),
            "n_val_eval": int(ev_idx.size),
            "n_val_groups": int(va_groups.size),
            "train_val_group_overlap": overlap,
            "val_sel_eval_group_overlap": sel_ev_overlap,
            "train_dedup_dropped": int(tr.get("_dedup_dropped", 0)),
            "feat_dim": int(tr["x"].shape[1]),
            "depth_kind_train": _dk_counts(tr["depth_kind"]),
            "depth_kind_val_sel": _dk_counts(va["depth_kind"][sel_idx]),
            "depth_kind_val_eval": _dk_counts(va["depth_kind"][ev_idx]),
            "y_um_p5": float(np.percentile(tr["y_um"], 5.0)),
            "y_um_p50": float(np.percentile(tr["y_um"], 50.0)),
            "y_um_p95": float(np.percentile(tr["y_um"], 95.0)),
            "fl_def_um": fl_def_um,
            "jax_version": str(jax.__version__),
        }
        if vsplit_audit is not None:
            data_audit[f"{args.kind}:{args.features}"]["val_split_audit"] = vsplit_audit

        # Deterministic nested permutation across all shards/sources.
        perm = np.random.default_rng(args.seed).permutation(tr["x"].shape[0])
        sizes = _parse_csv_ints(args.sizes)
        params_list = _parse_csv_ints(args.params)
        experts_list = _parse_csv_ints(args.experts)
        quants = _parse_csv_strs(args.quants)
        seeds = _parse_csv_ints(args.seeds) if args.seeds else [args.seed]
        is_phys = args.arch == "physics_res"
        max_n = max(sizes) if sizes else 0
        if max_n > perm.size:
            raise ValueError(f"requested N={max_n} exceeds available train pool {perm.size}")
        # Trim the train pool once to the nested prefix perm[:max_n] (after data_audit/zero_ml)
        # so subsequent [:n_req] slices are zero-copy views and unused spatial rows are freed.
        keep = perm[:max_n]
        tr_nom_opt = (tr["nom_opt_um"] if "nom_opt_um" in tr else tr["cmd_um"])[keep]
        keep_keys = (
            "x", "y_um", "depth_kind", "anchor_mu_um", "anchor_sig_um", "cond",
            "fg_tiles16", "is_bimodal", "policy_action", "source_stratum", "subj_depth_m",
        )
        tr_trim: dict[str, Any] = {k: tr[k][keep] for k in keep_keys if k in tr}
        if "img" in tr and need_spatial:
            if len(sizes) == 1:
                img_keep = ag4.aligned_take_jax(jax, jnp, np, tr["img"], keep)
                tr.clear()
                tr_trim["img"] = img_keep
            else:
                img_keep = tr["img"][keep]
                tr.clear()
                tr_trim["img"] = img_keep
            del img_keep
        else:
            tr.clear()
        tr = tr_trim

        debias_mode = str(args.debias_mode)
        debias_spec_ev: ag4.DebiasWeightSpec | None = None
        sw_sel = sw_ev = None
        if args.kind == "scenenet" and "subj_depth_m" in tr:
            mm_full, _ = ac.depth_kind_masks_np(np, tr["depth_kind"], ac.DepthPolicy(args.depth_policy))
            default_ev_dm = (
                ag4.DebiasMode.SOURCE_LOGDIST_IPW.value
                if "source_stratum" in tr else ag4.DebiasMode.LOGDIST_IPW.value
            )
            ev_dm = debias_mode if debias_mode != "none" else default_ev_dm
            debias_spec_ev = ag4.fit_debias_weights(
                np, mode=ev_dm,
                source_stratum=tr.get("source_stratum"), depth_m=tr.get("subj_depth_m"),
                metric_mask=mm_full, profile=profile,
                target_prior=eff_anchor if eff_anchor in ("expected_travel", "log_distance") else "expected_travel",
                w_max=float(args.debias_max_weight), fit_split="corpus_train",
            )
            sw_sel = ag4.apply_debias_weights(
                np, debias_spec_ev,
                source_stratum=va["source_stratum"][sel_idx] if "source_stratum" in va else None,
                depth_m=va["subj_depth_m"][sel_idx] if "subj_depth_m" in va else None,
                n_rows=int(sel_idx.size),
            )
            sw_ev = ag4.apply_debias_weights(
                np, debias_spec_ev,
                source_stratum=va["source_stratum"][ev_idx] if "source_stratum" in va else None,
                depth_m=va["subj_depth_m"][ev_idx] if "subj_depth_m" in va else None,
                n_rows=int(ev_idx.size),
            )
        for n_req in sizes:
            sub = slice(0, n_req)
            steps = default_steps_for_n(n_req, arch=args.arch, step_scale=args.step_scale)
            sw_tr_sub = None
            db_spec_sub = debias_spec_ev
            if debias_mode != "none" and args.kind == "scenenet":
                mm_sub, _ = ac.depth_kind_masks_np(np, tr["depth_kind"][sub], ac.DepthPolicy(args.depth_policy))
                db_spec_sub = ag4.fit_debias_weights(
                    np, mode=debias_mode,
                    source_stratum=tr["source_stratum"][sub] if "source_stratum" in tr else None,
                    depth_m=tr["subj_depth_m"][sub] if "subj_depth_m" in tr else None,
                    metric_mask=mm_sub, profile=profile,
                    target_prior=eff_anchor if eff_anchor in ("expected_travel", "log_distance") else "expected_travel",
                    w_max=float(args.debias_max_weight), fit_split="corpus_train",
                )
                sw_tr_sub = ag4.apply_debias_weights(
                    np, db_spec_sub,
                    source_stratum=tr["source_stratum"][sub] if "source_stratum" in tr else None,
                    depth_m=tr["subj_depth_m"][sub] if "subj_depth_m" in tr else None,
                    metric_mask=mm_sub, n_rows=int(n_req),
                )
            for p_req in params_list:
                for k_exp in experts_list:
                    for q in quants:
                        for sd in seeds:
                            rec = _train_one_jax(
                                jax=jax, jnp=jnp, np=np, profile=profile,
                                kind=args.kind, features=args.features, arch=args.arch,
                                x_tr=tr["x"][sub], y_tr_um=tr["y_um"][sub],
                                x_sel=va["x"][sel_idx], y_sel_um=va["y_um"][sel_idx],
                                x_ev=va["x"][ev_idx], y_ev_um=va["y_um"][ev_idx],
                                ev_ev=va["ev"][ev_idx], dk_ev=va["depth_kind"][ev_idx],
                                img_tr=tr["img"][sub] if "img" in tr and need_spatial else None,
                                img_sel=va["img"][sel_idx] if "img" in va and need_spatial else None,
                                img_ev=va["img"][ev_idx] if "img" in va and need_spatial else None,
                                target_active=p_req, num_experts=k_exp, quant=q,
                                seed=sd, batch_size=args.batch_size, total_steps=steps,
                                defocus_scale_um=args.defocus_scale_um, fl_def_um=fl_def_um,
                                dk_tr=tr["depth_kind"][sub],
                                dk_sel=va["depth_kind"][sel_idx],
                                nom_opt_tr_um=tr_nom_opt[sub],
                                anc_mu_tr_um=tr["anchor_mu_um"][sub] if is_phys and "anchor_mu_um" in tr else None,
                                anc_sig_tr_um=tr["anchor_sig_um"][sub] if is_phys and "anchor_sig_um" in tr else None,
                                cond_tr=tr["cond"][sub] if is_phys and "cond" in tr else None,
                                anc_mu_sel_um=va["anchor_mu_um"][sel_idx] if is_phys and "anchor_mu_um" in va else None,
                                anc_sig_sel_um=va["anchor_sig_um"][sel_idx] if is_phys and "anchor_sig_um" in va else None,
                                cond_sel=va["cond"][sel_idx] if is_phys and "cond" in va else None,
                                anc_mu_ev_um=va["anchor_mu_um"][ev_idx] if is_phys and "anchor_mu_um" in va else None,
                                anc_sig_ev_um=va["anchor_sig_um"][ev_idx] if is_phys and "anchor_sig_um" in va else None,
                                cond_ev=va["cond"][ev_idx] if is_phys and "cond" in va else None,
                                depth_policy=args.depth_policy,
                                rel_aux_weight=args.rel_aux_weight,
                                loss_kind=args.loss,
                                student_t_df=args.student_t_df,
                                sigma_cal=args.sigma_cal,
                                moe_init=args.moe_init,
                                moe_warmup_frac=args.moe_warmup_frac,
                                moe_anchor_l2=args.moe_anchor_l2,
                                recipe_tag=args.recipe_tag,
                                early_stop=args.early_stop,
                                fg_tiles_tr=tr["fg_tiles16"][sub] if "fg_tiles16" in tr else None,
                                fg_tiles_ev=va["fg_tiles16"][ev_idx] if "fg_tiles16" in va else None,
                                is_bimodal_tr=tr["is_bimodal"][sub] if "is_bimodal" in tr else None,
                                is_bimodal_ev=va["is_bimodal"][ev_idx] if "is_bimodal" in va else None,
                                tile_defocus_ev=va["tile_defocus_um16"][ev_idx] if "tile_defocus_um16" in va else None,
                                obs_tile_mu_ev=va["obs_tile_mu_um16"][ev_idx] if "obs_tile_mu_um16" in va else None,
                                fg_bce_weight=args.fg_bce_weight,
                                stack_k_used_ev=va["stack_k_used"][ev_idx] if "stack_k_used" in va else None,
                                extra_stack_frames_ev=va["extra_stack_frames"][ev_idx] if "extra_stack_frames" in va else None,
                                extra_stack_ms_ev=va["extra_stack_ms"][ev_idx] if "extra_stack_ms" in va else None,
                                extra_pair_ms_ev=va["extra_pair_ms"][ev_idx] if "extra_pair_ms" in va else None,
                                pair_used_ev=va["pair_used"][ev_idx] if "pair_used" in va else None,
                                stack_k_cap=(
                                    1
                                    if (
                                        args.kind != "split_pupil"
                                        or args.features in ("rich", "canonical", "physics", "physics_v2_base")
                                    )
                                    else args.stack_k
                                ),
                                pair_mode=args.pair_mode,
                                base_c_override=args.base_c,
                                anchor_mode=eff_anchor,
                                debias_mode=debias_mode,
                                debias_spec=db_spec_sub,
                                sample_weights_tr=sw_tr_sub,
                                sample_weights_sel=sw_sel if debias_mode != "none" else None,
                                sample_weights_ev=sw_ev,
                                source_stratum_ev=va["source_stratum"][ev_idx] if "source_stratum" in va else None,
                                subj_depth_ev=va["subj_depth_m"][ev_idx] if "subj_depth_m" in va else None,
                                group_hash_sel=eff_va_gh[sel_idx],
                                group_hash_ev=eff_va_gh[ev_idx],
                                policy_action_tr=tr["policy_action"][sub] if "policy_action" in tr else None,
                                policy_action_sel=va["policy_action"][sel_idx] if "policy_action" in va else None,
                                policy_action_ev=va["policy_action"][ev_idx] if "policy_action" in va else None,
                                policy_fl_def_ev=va["policy_fl_def_um"][ev_idx] if "policy_fl_def_um" in va else None,
                                has_phase_ev=va["has_phase_obs"][ev_idx] if "has_phase_obs" in va else None,
                                policy_ce_weight=args.policy_ce_weight,
                                cost_model=args.cost_model,
                                export_afqw_dir=args.export_afqw_dir,
                            )
                            runs.append(rec)
                            dk1_s = ""
                            if rec.get("val_metric_dk1"):
                                dk1_s = f" dk1={rec['val_metric_dk1']['val_mae_um']:.2f}um"
                            print(
                                f"[run] {rec['run_id']} mae={rec['val_mae_um']:.2f}um{dk1_s} "
                                f"nll={rec['val_nll']:.4f} ece={rec['val_ece']:.3f}->{rec['val_ece_cal']:.3f} "
                                f"out={100*rec['val_outlier_rate']:.1f}% best={rec['best_step']}/{rec['total_steps']} "
                                f"ut={rec['undertrained_flag']} {rec['wall_s']:.1f}s",
                                flush=True,
                            )

    sens = json.loads(Path(args.sensitivity_json).read_text(encoding="utf-8")) if args.sensitivity_json else None
    if sens is not None:
        _check_input_doc(sens, str(args.sensitivity_json), expected_camera=profile.camera_id, default_split="val")
    cl_ov = json.loads(Path(args.closed_loop_json).read_text(encoding="utf-8")) if args.closed_loop_json else None
    if cl_ov is not None:
        _check_input_doc(cl_ov, str(args.closed_loop_json), expected_camera=profile.camera_id)
    rep = analyze_scaling_runs(
        profile=profile,
        runs=runs,
        sensitivity=sens,
        closed_loop_overrides=cl_ov,
        n_bootstrap=args.bootstrap,
        seed=args.seed,
        target_n=args.target_n,
        target_p=args.target_p,
        zero_ml_baselines=zero_ml,
        data_audit=data_audit,
        outlier_metric=args.outlier_metric,
        oracle_leakage_violations=oracle_viol,
        eval_slice=args.eval_slice,
    )
    _write_outputs(rep, format_scaling_markdown(rep), Path(args.out_json), Path(args.out_md) if args.out_md else None)
    return 0


def _run_gate(args: argparse.Namespace, profile: ac.CameraProfile) -> int:
    assert_not_holdout(
        paths=[
            args.sensitivity_json, args.baseline_sensitivity_json,
            args.scaling_json, args.baseline_scaling_json,
            args.prereg_json, args.fit_selection_json, args.out_json, args.out_md,
        ]
    )
    if not args.sensitivity_json:
        raise ValueError("--mode gate requires --sensitivity-json")
    sens = json.loads(Path(args.sensitivity_json).read_text(encoding="utf-8"))
    _check_input_doc(sens, str(args.sensitivity_json), expected_camera=profile.camera_id, default_split="val")
    scal = json.loads(Path(args.scaling_json).read_text(encoding="utf-8")) if args.scaling_json else None
    if scal is not None:
        _check_input_doc(scal, str(args.scaling_json), expected_camera=profile.camera_id)
    prereg = json.loads(Path(args.prereg_json).read_text(encoding="utf-8")) if args.prereg_json else None
    fit_sel = json.loads(Path(args.fit_selection_json).read_text(encoding="utf-8")) if args.fit_selection_json else None
    rep = evaluate_six_gates(profile=profile, sensitivity=sens, scaling=scal, prereg=prereg, fit_selection=fit_sel)
    md = format_gate_markdown(rep)
    if args.baseline_sensitivity_json:
        bsens = json.loads(Path(args.baseline_sensitivity_json).read_text(encoding="utf-8"))
        _check_input_doc(bsens, str(args.baseline_sensitivity_json), expected_camera=profile.camera_id, default_split="val")
        bscal = scal
        if args.baseline_scaling_json:
            bscal = json.loads(Path(args.baseline_scaling_json).read_text(encoding="utf-8"))
            _check_input_doc(bscal, str(args.baseline_scaling_json), expected_camera=profile.camera_id)
        brep = evaluate_six_gates(profile=profile, sensitivity=bsens, scaling=bscal, prereg=prereg, fit_selection=fit_sel)
        sbs = ag4.compare_gates_side_by_side(brep, rep)
        rep["side_by_side_gates"] = sbs
        md = md.rstrip() + "\n\n" + ag4.format_gate_side_by_side_markdown(sbs) + "\n"
    _write_outputs(rep, md, Path(args.out_json), Path(args.out_md) if args.out_md else None)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--camera", required=True, help="Camera profile ID (e.g. ricoh_gr4, ref_compact_cdaf)")
    p.add_argument("--mode", required=True, choices=("sensitivity", "scaling", "gate"))
    p.add_argument(
        "--outlier-metric",
        default="confident",
        choices=("confident", "raw"),
        help="Outlier rate mapped onto the sensitivity surface (default: confident, avoiding Laplace tail double-count)",
    )
    p.add_argument("--seed", type=int, default=ac.DEFAULT_SEED)
    p.add_argument("--split", default="val", help="Split name (train/val only; holdout is blocked)")
    p.add_argument("--out-json", default="", help="Output JSON report path")
    p.add_argument("--out-md", default=None, help="Optional output Markdown report path")
    p.add_argument("--coc-crit-um", type=float, default=None, help="Override critical CoC (um)")
    p.add_argument("--coc-fl-um", type=float, default=None, help="Override false-lock CoC (um)")

    # Sensitivity options.
    p.add_argument("--backend", default="analytic", choices=("analytic",))
    p.add_argument("--benchmark-id", default="regimes_14_analytic")
    p.add_argument("--grid-json", default=None, help="Pre-evaluated external closed-loop sweep JSON")
    p.add_argument("--eval-cmd", default=None, help="External closed-loop evaluator command (JSON stdin/stdout)")
    p.add_argument("--baseline-json", default=None, help="Override classical baseline & saturation metadata")
    p.add_argument("--trials-per-regime", type=int, default=None)
    p.add_argument("--smoke", action="store_true", help="Compact fast grid for smoke tests")

    # Scaling options.
    p.add_argument("--kind", default="split_pupil", choices=ac.AFDS_MODEL_KINDS)
    p.add_argument("--features", default="rich", choices=("rich", "canonical", *ac.AFDS_PHYSICS_FEATURE_MODES))
    p.add_argument("--stack-k", type=int, default=8, choices=(1, 2, 4, 8), help="AFDSHD02 causal dark-stack cap K")
    p.add_argument("--pair-mode", default=ac.PairMode.PRIOR_ONLY.value, choices=tuple(str(x) for x in ac.PairMode))
    p.add_argument("--shard-kind", default=None, choices=ac.AFDS_KINDS, help="Optional shard kind override (e.g. defocus3 for subject_occ)")
    p.add_argument("--early-stop", default="nll", choices=tuple(str(x) for x in ac.EarlyStopMetric), help="val_sel checkpoint metric")
    p.add_argument("--fg-bce-weight", type=float, default=0.5, help="Weight on 4x4 FG tile BCE loss for subject_occ")
    p.add_argument("--policy-ce-weight", type=float, default=0.5, help="Weight on 4-class action CE loss for policy")
    p.add_argument("--scene-anchor", default="auto", choices=("auto", *(str(x) for x in ag4.SceneAnchorMode)))
    p.add_argument(
        "--debias-mode", default="none", choices=tuple(str(x) for x in ag4.DebiasMode),
        help=(
            "Scenenet IPW debiasing mode (requires source_stratum/subj_depth_m in cache; "
            "--features physics --scene-anchor legacy_2m CLI caches omit them for legacy SHA parity "
            "and must be augmented, or use --features spatial2d)."
        ),
    )
    p.add_argument("--debias-max-weight", type=float, default=6.0, help="Upper clip on corpus_train IPW weights")
    p.add_argument("--base-c", type=int, default=None, help="Optional physics_res encoder base_c override")
    p.add_argument("--cost-model", default="legacy", choices=("legacy", "a7_strict_64b"))
    p.add_argument("--export-afqw-dir", default=None, help="Optional dir to export INT8 QAT AFQW v1 weights")
    p.add_argument("--arch", default="mlp", choices=("mlp", "conv", "physics_res"))
    p.add_argument(
        "--depth-policy",
        default="all",
        choices=tuple(str(x) for x in ac.DepthPolicy),
        help="Training DepthKind supervision policy (default: all for legacy parity)",
    )
    p.add_argument("--rel-aux-weight", type=float, default=0.25, help="Weight on scale-shift-aligned dk2 aux loss")
    p.add_argument("--loss", default="laplace", choices=tuple(str(x) for x in ac.LossKind))
    p.add_argument("--student-t-df", type=float, default=4.0, help="Degrees of freedom (>1) for Student-t NLL")
    p.add_argument("--sigma-cal", default="temp", choices=tuple(str(x) for x in ac.SigmaCalMode))
    p.add_argument("--moe-init", default="cold", choices=tuple(str(x) for x in ac.MoeInitMode))
    p.add_argument("--moe-warmup-frac", type=float, default=0.5, help="Dense warm-start fraction before MoE upcycling")
    p.add_argument("--moe-anchor-l2", type=float, default=1e-2, help="Anchor-L2 penalty to dense parent after upcycling")
    p.add_argument("--recipe-tag", default="", help="Optional explicit recipe group label")
    p.add_argument(
        "--eval-slice",
        default="all",
        choices=("all", "metric_dk1"),
        help="Validation slice used when fitting/mapping scaling runs (all or metric_dk1)",
    )
    p.add_argument("--data-dir", action="append", default=None, help="AFDSHD01 corpus root (repeatable, read-only)")
    p.add_argument("--train-split", default="corpus_train")
    p.add_argument("--val-split", default="corpus_val")
    p.add_argument(
        "--val-split-mode", default="legacy_hash5", choices=("legacy_hash5", "stratified_source"),
        help="val_sel/val_eval splitter (default legacy_hash5 is byte-identical to group_hash %% 5 == 0)",
    )
    p.add_argument("--val-dedup-index", action="append", default=None, help="Optional dedup_index.jsonl for stratified_source sub-groups")
    p.add_argument("--extract-only", action="store_true", help="Extract & save .npz feature cache then exit")
    p.add_argument("--include-images", action="store_true", help="Also store uint8 images in extracted cache")
    p.add_argument("--save-cache", default=None, help="Destination .npz path for --extract-only")
    p.add_argument("--train-cache", action="append", default=None, help="Pre-extracted train .npz (repeatable)")
    p.add_argument("--val-cache", action="append", default=None, help="Pre-extracted val .npz (repeatable)")
    p.add_argument("--runs-json", action="append", default=None, help="Existing scaling JSON(s) to merge & fit")
    p.add_argument("--closed-loop-json", default=None, help="Exact per-run closed-loop HV overrides JSON")
    p.add_argument("--sizes", default=",".join(str(x) for x in DEFAULT_SIZES))
    p.add_argument("--params", default=",".join(str(x) for x in DEFAULT_PARAMS))
    p.add_argument("--experts", default="1")
    p.add_argument("--quants", default="fp32")
    p.add_argument("--seeds", default=None, help="Optional comma-separated training seeds")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--step-scale", type=float, default=1.0)
    p.add_argument("--defocus-scale-um", type=float, default=DEFAULT_DEFOCUS_SCALE_UM)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--max-val-samples", type=int, default=20000)
    p.add_argument("--bootstrap", type=int, default=400)
    p.add_argument("--target-n", type=float, default=None)
    p.add_argument("--target-p", type=float, default=None)

    # Gate options.
    p.add_argument("--sensitivity-json", default=None)
    p.add_argument("--baseline-sensitivity-json", default=None, help="Optional Sat_Pre sensitivity JSON for side-by-side gate diff")
    p.add_argument("--scaling-json", default=None)
    p.add_argument("--baseline-scaling-json", default=None, help="Optional Sat_Pre scaling JSON for side-by-side gate diff")
    p.add_argument("--prereg-json", default=None)
    p.add_argument("--fit-selection-json", default=None, help="Optional JSON mapping head_mode -> fit_key")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if not args.extract_only and not args.out_json:
            raise ValueError("--out-json is required unless --extract-only is set")
        profile = ac.load_camera_profile(args.camera)
        if args.mode == "sensitivity":
            return _run_sensitivity(args, profile)
        if args.mode == "scaling":
            return _run_scaling(args, profile)
        return _run_gate(args, profile)
    except (bench.SplitHygieneError, ac.OracleLeakageError, ac.ProfileError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
