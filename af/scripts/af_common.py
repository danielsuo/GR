#!/usr/bin/env python3
"""Shared camera-agnostic contracts for `af/scripts/`.

Provides:
  * Typed `CameraProfile` (`BodySpec` + `LensSpec` + `ActuatorSpec`) with
    strict `tomllib` loading/validation, auto-discovery of
    `af/profiles/<camera>.toml`, 7 clean-room built-in camera presets
    (`ricoh_gr4`, `ricoh_gr3`, `ricoh_gr3x`, `fuji_x100vi`, `fuji_xt30iii`,
    `ref_ff_dualpixel`, `ref_compact_cdaf`), and composable interchangeable
    lenses (`xf_23mm_f2`, `xc_15_45mm_ois`) with variable-aperture zoom scaling.
  * `ValidMask` bitmask (overridable via `corpus_manifest.json`) and typed
    `SkipReason` counters for missing-data-tolerant shard ingestion.
  * Fail-closed `obs`-vs-`gt` anti-oracle-leakage and holdout-split guards.
  * Deterministic, profile-sized observation-only feature extraction for
    `split_pupil`, `defocus`, `scene`, and `moe` model families.
  * `AFQW` v1 little-endian, 8-byte-aligned, IEEE 802.3 CRC-32 quantized binary
    weight container (`int8`, `int4`, `mixed`) and reference forward pass.
    (Distinct from `af/vision`'s `#![no_std]` runtime DAG container.)
  * Deterministic offline synthetic fixture shard generator (used by
    `fetch_data.sh --smoke` and `test_pipeline_smoke.py`).

Pure Python 3.11+ standard library (optional `numpy` only for `.npz` shards).
License: MIT OR Apache-2.0.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field, replace
from enum import IntEnum, IntFlag, StrEnum
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import sys
import tomllib
from typing import Any, Iterator, Mapping, Sequence
import zlib

sys.dont_write_bytecode = True

DEFAULT_SEED = 20261224
REPO_ROOT = Path(__file__).resolve().parent.parent.parent

AFQW_MAGIC = b"AFQW"
AFQW_VERSION = 1
AFQW_HEADER_BYTES = 32
AFQW_ALIGN = 8
AFQW_FLAG_HAS_MOE_ROUTER = 1 << 0
AFQW_BIAS_SCALE = 65536.0
AFQW_MAX_BYTES = 512 * 1024 * 1024
I32_MIN_SYM = -(1 << 31) + 1
I32_MAX_SYM = (1 << 31) - 1

OUT_DIM = 9
OUTPUT_NAMES = (
    "mu_defocus_norm",
    "log_sigma_defocus",
    "inv_depth_m",
    "fg_logit",
    "reliable_logit",
    "subj_cx",
    "subj_cy",
    "subj_w",
    "subj_h",
)
LOG_SIGMA_MIN = -4.0
LOG_SIGMA_MAX = 2.5
MOE_MIN_EXAMPLES_PER_EXPERT = 10_000
MWH_TO_MJ = 3600.0  # 1 mW * 3600 s = 3600 mJ


class ProfileError(ValueError):
    """Invalid or missing camera/lens profile configuration."""


class OracleLeakageError(ValueError):
    """Forbidden ground-truth/oracle field found in `obs` or holdout leak."""


class ContainerError(ValueError):
    """Malformed, corrupted, or incompatible `AFQW` v1 weight container."""


class CfaPattern(StrEnum):
    BAYER_2X2 = "bayer_2x2"
    XTRANS_6X6 = "xtrans_6x6"
    QUAD_BAYER_4X4 = "quad_bayer_4x4"
    MONOCHROME = "monochrome"


class MountKind(StrEnum):
    FIXED = "fixed"
    INTERCHANGEABLE = "interchangeable"


class FocusGroupKind(StrEnum):
    UNIT_FOCUS = "unit_focus"
    INTERNAL_FOCUS = "internal_focus"
    REAR_FOCUS = "rear_focus"


class StabilizationKind(StrEnum):
    NONE = "none"
    IBIS = "ibis"
    LENS_OIS = "lens_ois"
    IBIS_PLUS_OIS = "ibis_plus_ois"


class PhaseDetectKind(StrEnum):
    NONE = "none"
    MASKED_PIXEL_1D = "masked_pixel_1d"
    DUAL_PIXEL = "dual_pixel"
    QUAD_PD = "quad_pd"


class ActuatorKind(StrEnum):
    STEPPER = "stepper"
    VCM = "vcm"
    LINEAR = "linear"
    PIEZO = "piezo"


class ModelFamily(StrEnum):
    SPLIT_PUPIL = "split_pupil"
    DEFOCUS = "defocus"
    SCENE = "scene"
    MOE = "moe"


class QuantMode(StrEnum):
    INT8 = "int8"
    INT4 = "int4"
    MIXED = "mixed"


class ValidMask(IntFlag):
    """Per-sample availability bitmask for partial/missing annotations."""

    NONE = 0
    DEFOCUS = 1 << 0
    PHASE_OBS = 1 << 1
    DEPTH_METRIC = 1 << 2
    FG_MASK = 1 << 3
    SUBJECT_BOX = 1 << 4
    TEACHER_PRIOR = 1 << 5
    EXIF_META = 1 << 6
    NATIVE_RAW = 1 << 7
    CONFIDENCE = 1 << 8
    DFD_PAIR = 1 << 9


DEFAULT_VALID_MASK_BITS: dict[str, int] = {
    "defocus": int(ValidMask.DEFOCUS),
    "phase_obs": int(ValidMask.PHASE_OBS),
    "depth_metric": int(ValidMask.DEPTH_METRIC),
    "fg_mask": int(ValidMask.FG_MASK),
    "subject_box": int(ValidMask.SUBJECT_BOX),
    "teacher_prior": int(ValidMask.TEACHER_PRIOR),
    "exif_meta": int(ValidMask.EXIF_META),
    "native_raw": int(ValidMask.NATIVE_RAW),
    "confidence": int(ValidMask.CONFIDENCE),
    "dfd_pair": int(ValidMask.DFD_PAIR),
}


class SkipReason(StrEnum):
    MISSING_SHARD = "missing_shard"
    PARTIAL_SHARD_IGNORED = "partial_shard_ignored"
    CORRUPT_SHARD = "corrupt_shard"
    CORRUPT_JSON = "corrupt_json"
    TRUNCATED_RECORD = "truncated_record"
    INVALID_SCHEMA = "invalid_schema"
    NAN_OR_INF = "nan_or_inf"
    MISSING_REQUIRED_LABEL = "missing_required_label"
    MISSING_PHASE_CHANNEL = "missing_phase_channel"
    CAMERA_MISMATCH = "camera_mismatch"
    SPLIT_FILTERED = "split_filtered"
    SHAPE_MISMATCH = "shape_mismatch"


class DepthKind(IntEnum):
    """Per-sample depth provenance matching ``af/data/src/types.rs::DepthKind``."""

    NONE = 0
    METRIC_NATIVE = 1
    RELATIVE_ONLY = 2
    TEACHER_METRIC = 3


class DepthPolicy(StrEnum):
    """Training-time ``DepthKind`` supervision policy (never drops eval slices)."""

    ALL = "all"
    METRIC_ONLY = "metric_only"
    METRIC_PLUS_REL_AUX = "metric_plus_rel_aux"


class LossKind(StrEnum):
    """Heteroscedastic defocus regression loss family."""

    LAPLACE = "laplace"
    STUDENT_T = "student_t"


class SigmaCalMode(StrEnum):
    """Post-hoc ``val_sel`` uncertainty calibration mode."""

    NONE = "none"
    TEMP = "temp"
    ISOTONIC = "isotonic"


class MoeInitMode(StrEnum):
    """Sparse-MoE initialization and training schedule."""

    COLD = "cold"
    WARM_RESIDUAL = "warm_residual"


class ArchKind(StrEnum):
    """Model architecture family for ``train.py`` and ``AFQW v1``."""

    MLP = "mlp"
    PHYSICS_RES = "physics_res"


class FeatureMode(StrEnum):
    """Physics feature-extraction mode (``physics`` = legacy ``AFDSHD01``)."""

    PHYSICS = "physics"
    PHYSICS_V2_BASE = "physics_v2_base"
    PHYSICS_V2_STACK = "physics_v2_stack"
    PHYSICS_V2 = "physics_v2"
    SPATIAL2D = "spatial2d"


class EarlyStopMetric(StrEnum):
    """``val_sel`` checkpoint-selection metric (``nll`` preserves legacy behavior)."""

    NLL = "nll"
    CAL_NLL = "cal_nll"
    MAE = "mae"


class PairMode(StrEnum):
    """Causal 2-step ``split_pupil`` pairing policy for ``AFDSHD02``."""

    PRIOR_ONLY = "prior_only"
    ALL = "all"


# Non-phase columns of AFDSHD01 scalar[0..26]; strictly drops pdaf_enabled=17,
# lag_step_um=21, tap_noise_sigma=22, lr_asymmetry=23, sat_fraction=24,
# valid_ring_slots=25.
AFDS_NON_PHASE_SCALAR_COLS: tuple[int, ...] = (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20,
)
AFDS_PHASE_SCALAR_COLS: tuple[int, ...] = (17, 21, 22, 23, 24, 25)
AFDS_KINDS: tuple[str, ...] = ("split_pupil", "defocus2", "defocus3", "scenenet")
AFDS_MODEL_KINDS: tuple[str, ...] = (
    *AFDS_KINDS, "subject_occ", "policy", "cross_zone_rel", "sem_target_2d",
)
AFDS_V2_FEATURE_MODES: tuple[str, ...] = (
    FeatureMode.PHYSICS_V2_BASE.value,
    FeatureMode.PHYSICS_V2_STACK.value,
    FeatureMode.PHYSICS_V2.value,
)
AFDS_PHYSICS_FEATURE_MODES: tuple[str, ...] = (
    FeatureMode.PHYSICS.value,
    *AFDS_V2_FEATURE_MODES,
    FeatureMode.SPATIAL2D.value,
)
SUBJECT_OCC_TILES = 16
SUBJECT_OCC_OUT_DIM = 2 + SUBJECT_OCC_TILES  # (mu, log_sigma) + 4x4 FG tile logits
POLICY_NUM_ACTIONS = 4
POLICY_OUT_DIM = 2 + POLICY_NUM_ACTIONS  # (resid_mu, log_sigma) + 4 action logits
CROSS_ZONE_OUT_DIM = 8  # (dz_rel, log_sigma_rel, same_logit, gate_logit, attn_0..3)
SEM_TARGET_OUT_DIM = 50  # (mu_subj, log_sigma_subj) + 4x4x3 {bg, subj, occ} logits
PHASE_U16_PEDESTAL = 16_384.0
PHASE_U16_SCALE = 32_768.0
PHASE_ADC_CLIP_U16_DEFAULT = 48_497
ADC_CLIP_NORM_DEFAULT = 0.98
ZAF_RING_PAN_INVALIDATE_RAD_S = 0.14
DFD_OTF_MAX_PSF_RADIUS_PX = 28.0
SUBTILE_FILTER_NORM_SQ: tuple[float, float, float] = (4.0, 20.0, 1.5)  # Brenner, Lap, Tenengrad
H1_GAIN_GRID: tuple[float, ...] = (0.88, 0.94, 1.0, 1.06, 1.12)
DFD_OTF_GRID_UM: tuple[float, ...] = (
    -1200.0, -900.0, -700.0, -580.0, -500.0, -430.0, -370.0, -315.0,
    -265.0, -220.0, -180.0, -145.0, -115.0, -90.0, -70.0, -54.0,
    -40.0, -29.0, -20.0, -13.0, -8.0, -4.0, -2.0, -0.5, 0.0,
    0.5, 2.0, 4.0, 8.0, 13.0, 20.0, 29.0, 40.0,
    54.0, 70.0, 90.0, 115.0, 145.0, 180.0, 220.0, 265.0,
    315.0, 370.0, 430.0, 500.0, 580.0, 700.0, 900.0, 1200.0,
)
ECE_QUANTILES: tuple[float, ...] = tuple(i / 20.0 for i in range(1, 20))
SIGMA_CAL_MIN_SCALE = 0.1
SIGMA_CAL_MAX_SCALE = 10.0


def afds_shard_kind(kind: str) -> str:
    """Map a logical model kind to its underlying ``AFDSHD01``/``AFDSHD02`` shard kind."""
    if kind == "subject_occ":
        return "defocus2"
    if kind == "policy":
        return "defocus3"
    if kind in ("cross_zone_rel", "sem_target_2d"):
        return "scenenet"
    if kind in AFDS_KINDS:
        return kind
    raise ValueError(f"unsupported AFDS kind {kind!r}")


def depth_kind_masks_scalar(
    depth_kind: int,
    policy: DepthPolicy | str,
    *,
    include_teacher: bool = True,
) -> tuple[bool, bool]:
    """Return ``(metric_ok, rel_aux_ok)`` for one sample's ``DepthKind``."""
    pol = DepthPolicy(policy)
    if pol == DepthPolicy.ALL:
        return True, False
    is_metric = depth_kind == int(DepthKind.METRIC_NATIVE) or (
        include_teacher and depth_kind == int(DepthKind.TEACHER_METRIC)
    )
    if pol == DepthPolicy.METRIC_ONLY:
        return is_metric, False
    return is_metric, depth_kind == int(DepthKind.RELATIVE_ONLY)


def depth_kind_masks_np(
    np: Any,
    depth_kind: Any,
    policy: DepthPolicy | str,
    *,
    include_teacher: bool = True,
) -> tuple[Any, Any]:
    """Vectorized ``(metric_mask, rel_aux_mask)`` boolean arrays for ``DepthKind``."""
    pol = DepthPolicy(policy)
    dk = np.asarray(depth_kind, dtype=np.int32)
    if pol == DepthPolicy.ALL:
        return np.ones(dk.shape, dtype=bool), np.zeros(dk.shape, dtype=bool)
    is_metric = dk == int(DepthKind.METRIC_NATIVE)
    if include_teacher:
        is_metric = is_metric | (dk == int(DepthKind.TEACHER_METRIC))
    if pol == DepthPolicy.METRIC_ONLY:
        return is_metric, np.zeros(dk.shape, dtype=bool)
    return is_metric, dk == int(DepthKind.RELATIVE_ONLY)


def student_t_log_norm(df: float) -> float:
    """Exact additive normalizing constant ``-log C(df)`` of Student-t(df, 0, 1)."""
    if not math.isfinite(df) or df <= 1.0:
        raise ValueError(f"student_t df must be finite and > 1.0 (got {df})")
    return (
        math.lgamma(0.5 * df)
        - math.lgamma(0.5 * (df + 1.0))
        + 0.5 * math.log(df * math.pi)
    )


def student_t_mad_factor(df: float) -> float:
    """Exact ``E[|T|]`` for ``T ~ Student-t(df, 0, 1)`` (``df > 1``; equals 1 at ``df=4``)."""
    if not math.isfinite(df) or df <= 1.0:
        raise ValueError(f"student_t df must be finite and > 1.0 (got {df})")
    log_f = (
        math.log(2.0)
        + 0.5 * math.log(df / math.pi)
        + math.lgamma(0.5 * (df + 1.0))
        - math.log(df - 1.0)
        - math.lgamma(0.5 * df)
    )
    return math.exp(log_f)


def pava_isotonic(values: Sequence[float], weights: Sequence[float] | None = None) -> list[float]:
    """Exact weighted Pool-Adjacent-Violators non-decreasing regression (stdlib)."""
    n = len(values)
    if n == 0:
        return []
    ws = [1.0] * n if weights is None else [max(float(w), 1e-12) for w in weights]
    if len(ws) != n:
        raise ValueError(f"weights len {len(ws)} != values len {n}")
    blocks: list[list[float]] = []  # [weighted_sum, weight_sum, count]
    for v, w in zip(values, ws):
        fv = float(v)
        if not math.isfinite(fv) or not math.isfinite(w):
            raise ValueError("pava_isotonic requires finite values and weights")
        blocks.append([fv * w, w, 1.0])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b = blocks.pop()
            blocks[-1][0] += b[0]
            blocks[-1][1] += b[1]
            blocks[-1][2] += b[2]
    out: list[float] = []
    for sw, w, cnt in blocks:
        out.extend([sw / w] * int(cnt))
    return out


@dataclass(frozen=True)
class SigmaCalibration:
    """Monotone post-hoc uncertainty calibrator fit strictly on ``val_sel``."""

    mode: SigmaCalMode = SigmaCalMode.NONE
    temp: float = 1.0
    log_b_knots: tuple[float, ...] = ()
    log_b_cal_knots: tuple[float, ...] = ()
    n_fit: int = 0
    loss_kind: str = "laplace"
    student_t_df: float = 4.0
    mad_factor: float = 1.0
    fit_split: str = "val_sel"

    def validate(self) -> None:
        if not isinstance(self.mode, SigmaCalMode):
            raise ValueError(f"invalid calibration mode: {self.mode!r}")
        LossKind(self.loss_kind)
        low_sp = self.fit_split.strip().lower()
        if "holdout" in low_sp or low_sp in ("test", "val_eval", "corpus_holdout"):
            raise OracleLeakageError(f"calibration must not be fit on split {self.fit_split!r}")
        if not math.isfinite(self.temp) or self.temp <= 0.0:
            raise ValueError(f"calibration temp must be finite and > 0 (got {self.temp})")
        if not math.isfinite(self.mad_factor) or self.mad_factor <= 0.0:
            raise ValueError(f"calibration mad_factor must be finite and > 0 (got {self.mad_factor})")
        if not math.isfinite(self.student_t_df) or self.student_t_df <= 1.0:
            raise ValueError(f"calibration student_t_df must be > 1 (got {self.student_t_df})")
        if self.n_fit < 0:
            raise ValueError(f"calibration n_fit must be >= 0 (got {self.n_fit})")
        if len(self.log_b_knots) != len(self.log_b_cal_knots):
            raise ValueError("calibration knot arrays must have equal length")
        if self.mode == SigmaCalMode.ISOTONIC and self.log_b_knots:
            if len(self.log_b_knots) < 2:
                raise ValueError("isotonic calibration requires >= 2 knots when present")
            for i in range(len(self.log_b_knots)):
                if not (math.isfinite(self.log_b_knots[i]) and math.isfinite(self.log_b_cal_knots[i])):
                    raise ValueError("isotonic calibration knots must be finite")
                if i > 0 and self.log_b_knots[i] <= self.log_b_knots[i - 1]:
                    raise ValueError("isotonic log_b_knots must be strictly increasing")
                if i > 0 and self.log_b_cal_knots[i] + 1e-12 < self.log_b_cal_knots[i - 1]:
                    raise ValueError("isotonic log_b_cal_knots must be non-decreasing")

    def apply_scalar(self, b_um: float) -> float:
        """Map a positive Laplace-MAD-equivalent scale ``b_um`` to calibrated ``b_cal_um``."""
        b = max(float(b_um), 1e-3)
        if self.mode == SigmaCalMode.NONE:
            return b
        if self.mode == SigmaCalMode.TEMP or len(self.log_b_knots) < 2:
            return max(b * self.temp, 1e-3)
        x = math.log(b)
        xs, ys = self.log_b_knots, self.log_b_cal_knots
        if x <= xs[0]:
            y = ys[0] + (x - xs[0])
        elif x >= xs[-1]:
            y = ys[-1] + (x - xs[-1])
        else:
            lo, hi = 0, len(xs) - 1
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if xs[mid] <= x:
                    lo = mid
                else:
                    hi = mid
            t = (x - xs[lo]) / (xs[hi] - xs[lo])
            y = ys[lo] + t * (ys[hi] - ys[lo])
        return max(math.exp(y), 1e-3)

    def apply_np(self, np: Any, b_um: Any) -> Any:
        """Vectorized monotone calibration of ``b_um`` (matches ``apply_scalar``)."""
        b = np.maximum(np.asarray(b_um, dtype=np.float64), 1e-3)
        if self.mode == SigmaCalMode.NONE:
            return b
        if self.mode == SigmaCalMode.TEMP or len(self.log_b_knots) < 2:
            return np.maximum(b * float(self.temp), 1e-3)
        x = np.log(b)
        xs = np.asarray(self.log_b_knots, dtype=np.float64)
        ys = np.asarray(self.log_b_cal_knots, dtype=np.float64)
        y = np.interp(x, xs, ys)
        y = np.where(x < xs[0], ys[0] + (x - xs[0]), y)
        y = np.where(x > xs[-1], ys[-1] + (x - xs[-1]), y)
        return np.maximum(np.exp(y), 1e-3)

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "mode": str(self.mode),
            "temp": float(self.temp),
            "log_b_knots": [float(v) for v in self.log_b_knots],
            "log_b_cal_knots": [float(v) for v in self.log_b_cal_knots],
            "n_fit": int(self.n_fit),
            "loss_kind": str(self.loss_kind),
            "student_t_df": float(self.student_t_df),
            "mad_factor": float(self.mad_factor),
            "fit_split": str(self.fit_split),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SigmaCalibration:
        if not isinstance(data, Mapping):
            raise ValueError("calibration metadata must be a JSON object")
        cal = cls(
            mode=SigmaCalMode(str(data.get("mode", "none"))),
            temp=float(data.get("temp", 1.0)),
            log_b_knots=tuple(float(v) for v in data.get("log_b_knots", ())),
            log_b_cal_knots=tuple(float(v) for v in data.get("log_b_cal_knots", ())),
            n_fit=int(data.get("n_fit", 0)),
            loss_kind=str(data.get("loss_kind", "laplace")),
            student_t_df=float(data.get("student_t_df", 4.0)),
            mad_factor=float(data.get("mad_factor", 1.0)),
            fit_split=str(data.get("fit_split", "val_sel")),
        )
        cal.validate()
        return cal


def fit_sigma_calibration(
    abs_err_um: Sequence[float],
    b_raw_um: Sequence[float],
    *,
    mode: SigmaCalMode | str = SigmaCalMode.TEMP,
    loss_kind: LossKind | str = LossKind.LAPLACE,
    student_t_df: float = 4.0,
    max_bins: int = 16,
    prior_weight: float = 16.0,
    fit_split: str = "val_sel",
) -> SigmaCalibration:
    """Fit 1-param Laplace temperature or PAVA-isotonic ``b_cal(b_raw)`` on ``val_sel``."""
    cmode = SigmaCalMode(mode)
    lk = str(LossKind(loss_kind))
    mad_f = student_t_mad_factor(student_t_df) if lk == str(LossKind.STUDENT_T) else 1.0
    pairs = [
        (max(float(b), 1e-3), max(float(e), 0.0))
        for e, b in zip(abs_err_um, b_raw_um)
        if math.isfinite(float(e)) and math.isfinite(float(b))
    ]
    n = len(pairs)
    if cmode == SigmaCalMode.NONE or n == 0:
        cal = SigmaCalibration(
            mode=cmode if n > 0 else SigmaCalMode.NONE,
            temp=1.0,
            n_fit=n,
            loss_kind=lk,
            student_t_df=float(student_t_df),
            mad_factor=mad_f,
            fit_split=fit_split,
        )
        cal.validate()
        return cal

    mean_z = math.fsum(e / b for b, e in pairs) / n
    temp = max(SIGMA_CAL_MIN_SCALE, min(SIGMA_CAL_MAX_SCALE, mean_z))
    if cmode == SigmaCalMode.TEMP or n < 32:
        cal = SigmaCalibration(
            mode=cmode,
            temp=temp,
            n_fit=n,
            loss_kind=lk,
            student_t_df=float(student_t_df),
            mad_factor=mad_f,
            fit_split=fit_split,
        )
        cal.validate()
        return cal

    pairs.sort(key=lambda be: be[0])
    n_bins = min(max(2, int(max_bins)), max(4, n // 64))
    xs_raw: list[float] = []
    ys_raw: list[float] = []
    ws_raw: list[float] = []
    for bi in range(n_bins):
        s0 = (bi * n) // n_bins
        s1 = ((bi + 1) * n) // n_bins
        if s1 <= s0:
            continue
        chunk = pairs[s0:s1]
        cnt = float(len(chunk))
        mean_lb = math.fsum(math.log(b) for b, _ in chunk) / cnt
        mean_b = math.exp(mean_lb)
        # Empirical-Bayes shrinkage toward global Laplace MLE temp * b_bin.
        sum_e = math.fsum(e for _, e in chunk)
        shrunk_b = (sum_e + prior_weight * temp * mean_b) / (cnt + prior_weight)
        xs_raw.append(mean_lb)
        ys_raw.append(max(shrunk_b, 1e-3))
        ws_raw.append(cnt)

    # Merge near-duplicate log_b centers so knots are strictly increasing.
    xs: list[float] = []
    ys: list[float] = []
    ws: list[float] = []
    for x, y, w in zip(xs_raw, ys_raw, ws_raw):
        if xs and x - xs[-1] < 1e-4:
            tw = ws[-1] + w
            xs[-1] = (xs[-1] * ws[-1] + x * w) / tw
            ys[-1] = (ys[-1] * ws[-1] + y * w) / tw
            ws[-1] = tw
        else:
            xs.append(x)
            ys.append(y)
            ws.append(w)

    if len(xs) < 2:
        cal = SigmaCalibration(
            mode=SigmaCalMode.ISOTONIC,
            temp=temp,
            n_fit=n,
            loss_kind=lk,
            student_t_df=float(student_t_df),
            mad_factor=mad_f,
            fit_split=fit_split,
        )
        cal.validate()
        return cal

    lo_d = math.log(SIGMA_CAL_MIN_SCALE)
    hi_d = math.log(SIGMA_CAL_MAX_SCALE)
    iso_b = pava_isotonic(ys, ws)
    clamped_ly = [max(x + lo_d, min(x + hi_d, math.log(max(yb, 1e-3)))) for x, yb in zip(xs, iso_b)]
    iso_ly = pava_isotonic(clamped_ly, ws)
    # Enforce exact non-decreasing float64 monotonicity (guard 1-ULP division rounding).
    for i in range(1, len(iso_ly)):
        if iso_ly[i] < iso_ly[i - 1]:
            iso_ly[i] = iso_ly[i - 1]
    cal = SigmaCalibration(
        mode=SigmaCalMode.ISOTONIC,
        temp=temp,
        log_b_knots=tuple(xs),
        log_b_cal_knots=tuple(iso_ly),
        n_fit=n,
        loss_kind=lk,
        student_t_df=float(student_t_df),
        mad_factor=mad_f,
        fit_split=fit_split,
    )
    cal.validate()
    return cal


ALLOWED_OBS_KEYS = frozenset({
    "phase_l",
    "phase_r",
    "lv_frames",
    "lv_luma",
    "cdaf_fv_hi",
    "cdaf_fv_lo",
    "cdaf_luma",
    "cdaf_noise_floor",
    "delta_step",
    "commanded_step",
    "commanded_pulse",
    "motor_dir",
    "ev",
    "iso",
    "exposure_us",
    "aperture_f",
    "focal_length_mm",
    "nd_stops_ev",
    "frame_dt_ms",
    "coadded_frames",
    "gyro_rad_s",
    "roi_norm",
    "clipped_fraction",
    "timestamp_ms",
})

FORBIDDEN_ORACLE_RE = re.compile(
    r"(?:^|_)(?:gt|ground_truth|oracle|target|label|true|subj_p|subject_pulse|"
    r"subject_depth|subject_box|bg_depth|defocus_um|defocus_steps|depth_m|"
    r"inv_depth|tol|tolerance|phase_gain|backlash_delta|cal_offset|"
    r"read_noise_scale|regime|scenario|teacher|fg_mask|fg_prob|fg9|reliable|"
    r"is_in_focus|split|holdout|optical_pulse|optical_step)(?:_|$)",
    re.IGNORECASE,
)

HOLDOUT_SPLIT_NAMES = frozenset({"holdout", "corpus_holdout", "locked_holdout", "test_holdout"})
TRAIN_SPLIT_NAMES = frozenset({"train", "corpus_train"})
VAL_SPLIT_NAMES = frozenset({"val", "corpus_val", "validation"})


# ---------------------------------------------------------------------------
# Camera & lens profile schema
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ActuatorSpec:
    kind: ActuatorKind
    pos_min: int
    pos_max: int
    max_velocity_sps: float
    accel_sps2: float
    settle_us: float
    backlash_steps: float
    hysteresis_steps: float
    cold_temp_derate: float
    drive_power_mw: float
    hold_power_mw: float
    is_estimated: bool = False
    infinity_pos_steps: int = 0


@dataclass(frozen=True)
class LensSpec:
    lens_id: str
    display_name: str
    mount_name: str
    focus_group: FocusGroupKind
    focal_length_mm: float
    focal_range_mm: tuple[float, float]
    min_f_number: float
    min_f_number_tele: float
    max_f_number: float
    min_focus_distance_mm: float
    min_focus_distance_tele_mm: float
    um_per_step: float
    focus_shift_um_per_stop: float
    breathing_frac: float
    nd_filter_stops_ev: float
    has_ois: bool
    actuator: ActuatorSpec
    min_f_number_wide: float | None = None
    min_focus_distance_wide_mm: float | None = None

    @property
    def is_zoom(self) -> bool:
        return self.focal_range_mm[1] > self.focal_range_mm[0] + 1e-6

    def at_focal_length(self, focal_mm: float) -> LensSpec:
        f_lo, f_hi = self.focal_range_mm
        if not math.isfinite(focal_mm) or focal_mm < f_lo - 1e-6 or focal_mm > f_hi + 1e-6:
            raise ProfileError(
                f"focal length {focal_mm} mm is outside lens '{self.lens_id}' "
                f"range [{f_lo}, {f_hi}] mm"
            )
        if not self.is_zoom:
            return self
        t = (focal_mm - f_lo) / (f_hi - f_lo)
        f_wide = self.min_f_number if self.min_f_number_wide is None else self.min_f_number_wide
        mfd_wide = (
            self.min_focus_distance_mm
            if self.min_focus_distance_wide_mm is None
            else self.min_focus_distance_wide_mm
        )
        min_f = f_wide + t * (self.min_f_number_tele - f_wide)
        mfd = mfd_wide + t * (self.min_focus_distance_tele_mm - mfd_wide)
        return replace(
            self,
            focal_length_mm=round(focal_mm, 4),
            min_f_number=round(min_f, 4),
            min_focus_distance_mm=round(mfd, 2),
            min_f_number_wide=f_wide,
            min_focus_distance_wide_mm=mfd_wide,
        )


@dataclass(frozen=True)
class SensorSpec:
    width_mm: float
    height_mm: float
    active_width_px: int
    active_height_px: int
    pixel_pitch_um: float
    cfa_pattern: CfaPattern
    coc_crit_um: float
    coc_std_um: float
    quantum_efficiency: float
    read_noise_e: float
    dark_current_e_per_s: float
    row_noise_e: float
    saturation_e: float
    lv_width_px: int
    lv_height_px: int
    lv_rate_hz: float


@dataclass(frozen=True)
class PhaseDetectSpec:
    kind: PhaseDetectKind
    strip_len: int
    strip_rows: int
    pair_density: float
    coverage_frac: float
    baseline_factor: float
    tick_rate_hz: float
    adc_clip: int
    zones: int


@dataclass(frozen=True)
class ImuSpec:
    present: bool
    rate_hz: float
    noise_rad_s: float
    has_ibis: bool
    latency_us: float


@dataclass(frozen=True)
class ComputeEnvelope:
    isa: str
    clock_mhz: float
    cycles_per_mac_int8: float
    latency_budget_us: float
    ram_budget_bytes: int
    storage_budget_bytes: int
    active_power_mw: float
    idle_power_mw: float


@dataclass(frozen=True)
class CameraProfile:
    camera_id: str
    display_name: str
    mount_kind: MountKind
    mount_name: str
    sensor: SensorSpec
    phase_detect: PhaseDetectSpec
    imu: ImuSpec
    compute: ComputeEnvelope
    lens: LensSpec
    shutter_lag_us: float = 35_000.0
    source: str = "builtin"
    notes: str = ""

    @property
    def has_phase(self) -> bool:
        return self.phase_detect.kind != PhaseDetectKind.NONE

    @property
    def stabilization(self) -> StabilizationKind:
        if self.imu.has_ibis and self.lens.has_ois:
            return StabilizationKind.IBIS_PLUS_OIS
        if self.imu.has_ibis:
            return StabilizationKind.IBIS
        if self.lens.has_ois:
            return StabilizationKind.LENS_OIS
        return StabilizationKind.NONE

    def k_pd_um_per_px(self, aperture_f: float | None = None) -> float:
        """Split-pupil defocus-to-disparity slope K_pd = (3*pi/4) * N * p / b."""
        if not self.has_phase:
            return 0.0
        n = self.lens.min_f_number if aperture_f is None else aperture_f
        n = max(self.lens.min_f_number, min(self.lens.max_f_number, n))
        return (0.75 * math.pi * n * self.sensor.pixel_pitch_um) / self.phase_detect.baseline_factor

    def half_dof_um(self, aperture_f: float | None = None, coc_um: float | None = None) -> float:
        n = self.lens.min_f_number if aperture_f is None else aperture_f
        c = self.sensor.coc_crit_um if coc_um is None else coc_um
        return n * c

    def extension_um(self, distance_m: float) -> float:
        """Thin-lens axial image-plane extension z_ext = f^2 / (s - f) in um."""
        s_mm = distance_m * 1000.0
        f_mm = self.lens.focal_length_mm
        if s_mm <= f_mm:
            raise ProfileError(f"subject distance {distance_m} m must exceed focal length {f_mm} mm")
        return (f_mm * f_mm / (s_mm - f_mm)) * 1000.0

    def defocus_scale_um(self) -> float:
        return max(self.half_dof_um() * 10.0, 100.0)

    def with_lens(self, lens: LensSpec) -> CameraProfile:
        if self.mount_kind != MountKind.INTERCHANGEABLE:
            raise ProfileError(
                f"camera '{self.camera_id}' has a fixed mount and cannot attach lens '{lens.lens_id}'"
            )
        if lens.mount_name != self.mount_name:
            raise ProfileError(
                f"lens '{lens.lens_id}' mount '{lens.mount_name}' does not match "
                f"camera '{self.camera_id}' mount '{self.mount_name}'"
            )
        updated = replace(self, lens=lens)
        validate_profile(updated)
        return updated

    def at_focal_length(self, focal_mm: float) -> CameraProfile:
        updated = replace(self, lens=self.lens.at_focal_length(focal_mm))
        validate_profile(updated)
        return updated

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["stabilization"] = str(self.stabilization)
        data["has_phase"] = self.has_phase
        data["k_pd_um_per_px"] = round(self.k_pd_um_per_px(), 4)
        data["half_dof_crit_um"] = round(self.half_dof_um(), 4)
        return data


def _req_pos(name: str, val: float) -> None:
    if not math.isfinite(val) or val <= 0.0:
        raise ProfileError(f"{name} must be finite and > 0 (got {val!r})")


def _req_nonneg(name: str, val: float) -> None:
    if not math.isfinite(val) or val < 0.0:
        raise ProfileError(f"{name} must be finite and >= 0 (got {val!r})")


def validate_profile(p: CameraProfile) -> None:
    if not p.camera_id.strip():
        raise ProfileError("camera_id must be non-empty")
    s, pd, ln, act, imu, c = p.sensor, p.phase_detect, p.lens, p.lens.actuator, p.imu, p.compute
    for name, val in (
        ("sensor.width_mm", s.width_mm),
        ("sensor.height_mm", s.height_mm),
        ("sensor.pixel_pitch_um", s.pixel_pitch_um),
        ("sensor.coc_crit_um", s.coc_crit_um),
        ("sensor.coc_std_um", s.coc_std_um),
        ("sensor.saturation_e", s.saturation_e),
        ("sensor.lv_rate_hz", s.lv_rate_hz),
        ("lens.focal_length_mm", ln.focal_length_mm),
        ("lens.min_f_number", ln.min_f_number),
        ("lens.min_f_number_tele", ln.min_f_number_tele),
        ("lens.max_f_number", ln.max_f_number),
        ("lens.min_focus_distance_mm", ln.min_focus_distance_mm),
        ("lens.um_per_step", ln.um_per_step),
        ("actuator.max_velocity_sps", act.max_velocity_sps),
        ("actuator.accel_sps2", act.accel_sps2),
        ("compute.clock_mhz", c.clock_mhz),
        ("compute.cycles_per_mac_int8", c.cycles_per_mac_int8),
        ("compute.latency_budget_us", c.latency_budget_us),
    ):
        _req_pos(name, val)
    for name, val in (
        ("sensor.read_noise_e", s.read_noise_e),
        ("sensor.dark_current_e_per_s", s.dark_current_e_per_s),
        ("sensor.row_noise_e", s.row_noise_e),
        ("lens.nd_filter_stops_ev", ln.nd_filter_stops_ev),
        ("lens.breathing_frac", ln.breathing_frac),
        ("actuator.settle_us", act.settle_us),
        ("actuator.backlash_steps", act.backlash_steps),
        ("actuator.hysteresis_steps", act.hysteresis_steps),
        ("actuator.drive_power_mw", act.drive_power_mw),
        ("actuator.hold_power_mw", act.hold_power_mw),
        ("imu.noise_rad_s", imu.noise_rad_s),
        ("imu.latency_us", imu.latency_us),
        ("compute.active_power_mw", c.active_power_mw),
        ("compute.idle_power_mw", c.idle_power_mw),
        ("shutter_lag_us", p.shutter_lag_us),
    ):
        _req_nonneg(name, val)
    if not (0.0 < s.quantum_efficiency <= 1.0):
        raise ProfileError(f"sensor.quantum_efficiency must be in (0, 1] (got {s.quantum_efficiency})")
    if s.active_width_px <= 0 or s.active_height_px <= 0 or s.lv_width_px < 8 or s.lv_height_px < 8:
        raise ProfileError("sensor active dimensions must be > 0 and live-view >= 8x8")
    if s.coc_crit_um > s.coc_std_um:
        raise ProfileError("sensor.coc_crit_um must be <= sensor.coc_std_um")
    if ln.min_f_number > ln.max_f_number or ln.min_f_number_tele > ln.max_f_number:
        raise ProfileError(
            f"lens.min_f_number ({ln.min_f_number}) / tele ({ln.min_f_number_tele}) "
            f"must be <= max_f_number ({ln.max_f_number})"
        )
    f_lo, f_hi = ln.focal_range_mm
    if f_lo <= 0.0 or f_lo > f_hi or not (f_lo - 1e-6 <= ln.focal_length_mm <= f_hi + 1e-6):
        raise ProfileError(
            f"lens.focal_length_mm ({ln.focal_length_mm}) must lie inside focal_range_mm [{f_lo}, {f_hi}]"
        )
    if ln.min_focus_distance_mm <= ln.focal_length_mm:
        raise ProfileError("lens.min_focus_distance_mm must exceed focal_length_mm")
    if act.pos_min >= act.pos_max:
        raise ProfileError(f"actuator.pos_min ({act.pos_min}) must be < pos_max ({act.pos_max})")
    if not (0.0 < act.cold_temp_derate <= 1.0):
        raise ProfileError(f"actuator.cold_temp_derate must be in (0, 1] (got {act.cold_temp_derate})")
    if c.ram_budget_bytes <= 0 or c.storage_budget_bytes <= 0:
        raise ProfileError("compute RAM and storage budgets must be > 0")
    if pd.kind == PhaseDetectKind.NONE:
        if pd.strip_len != 0 or pd.strip_rows != 0 or pd.pair_density != 0.0 or pd.coverage_frac != 0.0:
            raise ProfileError(
                "phase_detect.kind='none' requires strip_len=0, strip_rows=0, "
                "pair_density=0, coverage_frac=0"
            )
    else:
        if pd.strip_len < 16 or pd.strip_rows < 1 or pd.adc_clip < 255 or pd.zones < 1:
            raise ProfileError(
                "active phase_detect requires strip_len>=16, strip_rows>=1, adc_clip>=255, zones>=1"
            )
        if not (0.0 < pd.pair_density <= 1.0) or not (0.0 < pd.coverage_frac <= 1.0):
            raise ProfileError("phase_detect pair_density and coverage_frac must be in (0, 1]")
        _req_pos("phase_detect.baseline_factor", pd.baseline_factor)
        _req_pos("phase_detect.tick_rate_hz", pd.tick_rate_hz)


def _builtin_lenses() -> dict[str, LensSpec]:
    return {
        "xf_23mm_f2": LensSpec(
            lens_id="xf_23mm_f2",
            display_name="XF 23mm f/2 R WR (internal-focus prime, estimated actuator)",
            mount_name="x_mount",
            focus_group=FocusGroupKind.INTERNAL_FOCUS,
            focal_length_mm=23.0,
            focal_range_mm=(23.0, 23.0),
            min_f_number=2.0,
            min_f_number_tele=2.0,
            max_f_number=16.0,
            min_focus_distance_mm=220.0,
            min_focus_distance_tele_mm=220.0,
            um_per_step=6.0,
            focus_shift_um_per_stop=1.5,
            breathing_frac=0.04,
            nd_filter_stops_ev=0.0,
            has_ois=False,
            actuator=ActuatorSpec(
                kind=ActuatorKind.STEPPER,
                pos_min=-80,
                pos_max=500,
                max_velocity_sps=6000.0,
                accel_sps2=1_200_000.0,
                settle_us=3000.0,
                backlash_steps=3.0,
                hysteresis_steps=0.5,
                cold_temp_derate=0.80,
                drive_power_mw=750.0,
                hold_power_mw=0.0,
                is_estimated=True,
            ),
        ),
        "xc_15_45mm_ois": LensSpec(
            lens_id="xc_15_45mm_ois",
            display_name="XC 15-45mm f/3.5-5.6 OIS PZ (zoom, estimated actuator)",
            mount_name="x_mount",
            focus_group=FocusGroupKind.INTERNAL_FOCUS,
            focal_length_mm=15.0,
            focal_range_mm=(15.0, 45.0),
            min_f_number=3.5,
            min_f_number_tele=5.6,
            max_f_number=22.0,
            min_focus_distance_mm=130.0,
            min_focus_distance_tele_mm=350.0,
            um_per_step=7.5,
            focus_shift_um_per_stop=1.0,
            breathing_frac=0.07,
            nd_filter_stops_ev=0.0,
            has_ois=True,
            actuator=ActuatorSpec(
                kind=ActuatorKind.STEPPER,
                pos_min=-80,
                pos_max=920,
                max_velocity_sps=3800.0,
                accel_sps2=700_000.0,
                settle_us=4000.0,
                backlash_steps=5.0,
                hysteresis_steps=0.8,
                cold_temp_derate=0.75,
                drive_power_mw=800.0,
                hold_power_mw=0.0,
                is_estimated=True,
            ),
        ),
    }


BUILTIN_LENSES: dict[str, LensSpec] = _builtin_lenses()


def _builtin_profiles() -> dict[str, CameraProfile]:
    gr_compute = ComputeEnvelope(
        isa="armv7-a-neon",
        clock_mhz=800.0,
        cycles_per_mac_int8=0.485,
        latency_budget_us=15_000.0,
        ram_budget_bytes=80 * 1024 * 1024,
        storage_budget_bytes=16 * 1024 * 1024,
        active_power_mw=150.0,
        idle_power_mw=0.0,
    )
    xproc5_compute = ComputeEnvelope(
        isa="aarch64-neon-npu",
        clock_mhz=1200.0,
        cycles_per_mac_int8=0.12,
        latency_budget_us=6000.0,
        ram_budget_bytes=256 * 1024 * 1024,
        storage_budget_bytes=64 * 1024 * 1024,
        active_power_mw=400.0,
        idle_power_mw=0.0,
    )
    profiles = {
        "ricoh_gr4": CameraProfile(
            camera_id="ricoh_gr4",
            display_name="Ricoh GR IV (18.3 mm f/2.8, masked-1D PDAF, IBIS)",
            mount_kind=MountKind.FIXED,
            mount_name="fixed",
            sensor=SensorSpec(
                23.3, 15.5, 6192, 4128, 3.76, CfaPattern.BAYER_2X2,
                7.5, 19.0, 0.65, 1.1, 0.05, 0.18, 45_000.0, 128, 96, 60.0,
            ),
            phase_detect=PhaseDetectSpec(
                PhaseDetectKind.MASKED_PIXEL_1D, 116, 9, 0.015, 0.6253, 1.0, 200.0, 48497, 240,
            ),
            imu=ImuSpec(True, 500.0, 0.004, True, 1500.0),
            compute=gr_compute,
            lens=LensSpec(
                "gr4_18_3mm_f2_8", "GR Lens 18.3mm f/2.8", "fixed",
                FocusGroupKind.UNIT_FOCUS, 18.3, (18.3, 18.3), 2.8, 2.8, 16.0,
                100.0, 100.0, 7.320, 1.2, 0.03, 2.0, False,
                ActuatorSpec(
                    ActuatorKind.STEPPER, -160, 400, 2500.0, 500_000.0, 5000.0,
                    10.0, 1.0, 0.75, 1000.0, 0.0, False, -130,
                ),
            ),
            shutter_lag_us=30_000.0,
            source="builtin:ricoh_gr4",
            notes="2-px critical CoC 7.5 um (3-px Pareto tier 11.4 um); 2-stop built-in ND.",
        ),
        "ricoh_gr3": CameraProfile(
            camera_id="ricoh_gr3",
            display_name="Ricoh GR III (18.3 mm f/2.8, masked-1D PDAF, IBIS)",
            mount_kind=MountKind.FIXED,
            mount_name="fixed",
            sensor=SensorSpec(
                23.5, 15.6, 6000, 4000, 3.91, CfaPattern.BAYER_2X2,
                8.0, 19.0, 0.50, 1.5, 0.08, 0.25, 42_000.0, 128, 96, 60.0,
            ),
            phase_detect=PhaseDetectSpec(
                PhaseDetectKind.MASKED_PIXEL_1D, 116, 9, 0.008, 0.2635, 1.0, 120.0, 48497, 176,
            ),
            imu=ImuSpec(True, 500.0, 0.005, True, 2000.0),
            compute=gr_compute,
            lens=LensSpec(
                "gr3_18_3mm_f2_8", "GR Lens 18.3mm f/2.8", "fixed",
                FocusGroupKind.UNIT_FOCUS, 18.3, (18.3, 18.3), 2.8, 2.8, 16.0,
                100.0, 100.0, 11.612, 1.5, 0.03, 2.0, False,
                ActuatorSpec(
                    ActuatorKind.STEPPER, -127, 353, 2000.0, 400_000.0, 8000.0,
                    28.0, 1.5, 0.70, 1000.0, 0.0, False,
                ),
            ),
            shutter_lag_us=35_000.0,
            source="builtin:ricoh_gr3",
            notes="26.35% central masked-1D PDAF coverage; 2-stop built-in ND.",
        ),
        "ricoh_gr3x": CameraProfile(
            camera_id="ricoh_gr3x",
            display_name="Ricoh GR IIIx (26.1 mm f/2.8, masked-1D PDAF, IBIS)",
            mount_kind=MountKind.FIXED,
            mount_name="fixed",
            sensor=SensorSpec(
                23.5, 15.6, 6000, 4000, 3.91, CfaPattern.BAYER_2X2,
                8.0, 19.0, 0.50, 1.5, 0.08, 0.25, 42_000.0, 128, 96, 60.0,
            ),
            phase_detect=PhaseDetectSpec(
                PhaseDetectKind.MASKED_PIXEL_1D, 116, 9, 0.008, 0.2635, 1.0, 120.0, 48497, 176,
            ),
            imu=ImuSpec(True, 500.0, 0.005, True, 2000.0),
            compute=gr_compute,
            lens=LensSpec(
                "gr3x_26_1mm_f2_8", "GR Lens 26.1mm f/2.8", "fixed",
                FocusGroupKind.UNIT_FOCUS, 26.1, (26.1, 26.1), 2.8, 2.8, 16.0,
                200.0, 200.0, 10.912, 1.5, 0.04, 2.0, False,
                ActuatorSpec(
                    ActuatorKind.STEPPER, -100, 359, 1500.0, 350_000.0, 8000.0,
                    28.0, 1.5, 0.70, 1000.0, 0.0, False,
                ),
            ),
            shutter_lag_us=35_000.0,
            source="builtin:ricoh_gr3x",
            notes="26.1 mm (40 mm eq.) fixed prime; 2-stop built-in ND.",
        ),
        "fuji_x100vi": CameraProfile(
            camera_id="fuji_x100vi",
            display_name="Fujifilm X100VI (40.2 MP X-Trans 6x6, 23 mm f/2 unit-focus, IBIS)",
            mount_kind=MountKind.FIXED,
            mount_name="fixed",
            sensor=SensorSpec(
                23.5, 15.7, 7728, 5152, 3.04, CfaPattern.XTRANS_6X6,
                6.1, 19.0, 0.65, 1.2, 0.05, 0.16, 30_000.0, 192, 128, 60.0,
            ),
            phase_detect=PhaseDetectSpec(
                PhaseDetectKind.MASKED_PIXEL_1D, 144, 12, 0.04, 0.99, 1.0, 120.0, 16383, 425,
            ),
            imu=ImuSpec(True, 500.0, 0.004, True, 1500.0),
            compute=xproc5_compute,
            lens=LensSpec(
                "x100vi_23mm_f2_ii", "Fujinon 23mm f/2 II (unit-focus, 4-stop ND)", "fixed",
                FocusGroupKind.UNIT_FOCUS, 23.0, (23.0, 23.0), 2.0, 2.0, 16.0,
                100.0, 100.0, 8.0, 2.0, 0.05, 4.0, False,
                ActuatorSpec(
                    ActuatorKind.STEPPER, -100, 900, 1800.0, 320_000.0, 7000.0,
                    16.0, 1.2, 0.75, 1100.0, 0.0, True,
                ),
            ),
            shutter_lag_us=25_000.0,
            source="builtin:fuji_x100vi",
            notes=(
                "Public optical/sensor specs (X-Trans CMOS 5 HR, 4-stop ND, leaf shutter, "
                "5-axis IBIS, X-Processor 5 tier); actuator/noise/power values are physical estimates."
            ),
        ),
        "fuji_xt30iii": CameraProfile(
            camera_id="fuji_xt30iii",
            display_name="Fujifilm X-T30 III (26.1 MP X-Trans 6x6, X-mount, no IBIS)",
            mount_kind=MountKind.INTERCHANGEABLE,
            mount_name="x_mount",
            sensor=SensorSpec(
                23.5, 15.6, 6240, 4160, 3.76, CfaPattern.XTRANS_6X6,
                7.5, 19.0, 0.65, 1.1, 0.05, 0.18, 45_000.0, 192, 128, 60.0,
            ),
            phase_detect=PhaseDetectSpec(
                PhaseDetectKind.MASKED_PIXEL_1D, 128, 12, 0.035, 0.99, 1.0, 120.0, 16383, 425,
            ),
            imu=ImuSpec(True, 500.0, 0.004, False, 1500.0),
            compute=xproc5_compute,
            lens=BUILTIN_LENSES["xf_23mm_f2"],
            shutter_lag_us=35_000.0,
            source="builtin:fuji_xt30iii",
            notes=(
                "Public body specs (X-Trans CMOS 4, no IBIS, interchangeable X-mount, "
                "X-Processor 5 tier); defaults to xf_23mm_f2, also accepts xc_15_45mm_ois. "
                "Actuator/noise/power values are physical estimates."
            ),
        ),
        "ref_ff_dualpixel": CameraProfile(
            camera_id="ref_ff_dualpixel",
            display_name="Reference Full-Frame Dual-Pixel + VCM (50 mm f/1.4)",
            mount_kind=MountKind.INTERCHANGEABLE,
            mount_name="ref_ff",
            sensor=SensorSpec(
                36.0, 24.0, 6000, 4000, 6.00, CfaPattern.BAYER_2X2,
                12.0, 30.0, 0.70, 1.2, 0.04, 0.15, 80_000.0, 192, 128, 120.0,
            ),
            phase_detect=PhaseDetectSpec(
                PhaseDetectKind.DUAL_PIXEL, 160, 16, 1.0, 0.90, 1.0, 240.0, 16383, 1053,
            ),
            imu=ImuSpec(True, 1000.0, 0.003, True, 1000.0),
            compute=ComputeEnvelope(
                "aarch64-neon-npu", 1500.0, 0.08, 5000.0,
                256 * 1024 * 1024, 128 * 1024 * 1024, 450.0, 0.0,
            ),
            lens=LensSpec(
                "ref_50mm_f1_4_vcm", "Reference 50mm f/1.4 VCM", "ref_ff",
                FocusGroupKind.INTERNAL_FOCUS, 50.0, (50.0, 50.0), 1.4, 1.4, 16.0,
                400.0, 400.0, 5.0, 3.0, 0.02, 0.0, False,
                ActuatorSpec(
                    ActuatorKind.VCM, -200, 1500, 12_000.0, 3_000_000.0, 2000.0,
                    0.5, 1.0, 0.90, 650.0, 120.0, True,
                ),
            ),
            shutter_lag_us=25_000.0,
            source="builtin:ref_ff_dualpixel",
            notes="Generic reference mirrorless: 100% Dual-Pixel fill, low-lash VCM (0.5 step).",
        ),
        "ref_compact_cdaf": CameraProfile(
            camera_id="ref_compact_cdaf",
            display_name="Reference Compact CDAF-Only (23 mm f/2.0, stepper)",
            mount_kind=MountKind.FIXED,
            mount_name="fixed",
            sensor=SensorSpec(
                23.5, 15.6, 6000, 4000, 3.91, CfaPattern.BAYER_2X2,
                7.8, 19.0, 0.58, 1.4, 0.06, 0.20, 44_000.0, 160, 120, 120.0,
            ),
            phase_detect=PhaseDetectSpec(
                PhaseDetectKind.NONE, 0, 0, 0.0, 0.0, 0.0, 0.0, 0, 0,
            ),
            imu=ImuSpec(True, 400.0, 0.005, False, 2000.0),
            compute=ComputeEnvelope(
                "armv8-a-neon", 1000.0, 0.25, 8000.0,
                64 * 1024 * 1024, 16 * 1024 * 1024, 200.0, 0.0,
            ),
            lens=LensSpec(
                "ref_23mm_f2_cdaf", "Reference 23mm f/2.0", "fixed",
                FocusGroupKind.INTERNAL_FOCUS, 23.0, (23.0, 23.0), 2.0, 2.0, 16.0,
                150.0, 150.0, 8.5, 1.5, 0.03, 0.0, False,
                ActuatorSpec(
                    ActuatorKind.STEPPER, -120, 520, 3000.0, 600_000.0, 5000.0,
                    12.0, 1.0, 0.80, 850.0, 0.0, True,
                ),
            ),
            shutter_lag_us=35_000.0,
            source="builtin:ref_compact_cdaf",
            notes="Generic reference CDAF/DfD-only camera with zero phase-detect pixels.",
        ),
    }
    for prof in profiles.values():
        validate_profile(prof)
    return profiles


BUILTIN_PROFILES: dict[str, CameraProfile] = _builtin_profiles()


def _snake(value: str) -> str:
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", value.strip())
    return s.replace("-", "_").lower()


def _parse_enum(enum_cls: type[StrEnum], raw: Any, field_name: str) -> Any:
    if not isinstance(raw, str):
        raise ProfileError(f"{field_name} must be a string (got {raw!r})")
    norm = _snake(raw)
    if norm in ("x_trans6x6", "x_trans_6x6", "xtrans6x6"):
        norm = "xtrans_6x6"
    elif norm in ("bayer", "bayer2x2", "rggb"):
        norm = "bayer_2x2"
    elif norm in ("masked_pixel1_d", "masked_pixel1d", "masked_1d"):
        norm = "masked_pixel_1d"
    elif norm == "quad_bayer4x4":
        norm = "quad_bayer_4x4"
    try:
        return enum_cls(norm)
    except ValueError as exc:
        valid = ", ".join(m.value for m in enum_cls)
        raise ProfileError(f"invalid {field_name}={raw!r} (valid: {valid})") from exc


def _pick(tbl: Mapping[str, Any], keys: Sequence[str], default: Any, field_name: str) -> Any:
    for k in keys:
        if k in tbl:
            return tbl[k]
    if default is _MISSING:
        raise ProfileError(f"missing required TOML field '{field_name}' (tried {list(keys)})")
    return default


_MISSING = object()


def _as_float(val: Any, field_name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ProfileError(f"{field_name} must be numeric (got {val!r})")
    return float(val)


def _as_int(val: Any, field_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ProfileError(f"{field_name} must be an integer (got {val!r})")
    return val


def _subtable(root: Mapping[str, Any], *paths: tuple[str, ...]) -> Mapping[str, Any]:
    for path in paths:
        cur: Any = root
        ok = True
        for part in path:
            if isinstance(cur, Mapping) and part in cur:
                cur = cur[part]
            else:
                ok = False
                break
        if ok:
            if not isinstance(cur, Mapping):
                raise ProfileError(f"TOML section {'.'.join(path)} must be a table")
            return cur
    return {}


def _parse_lens_toml(
    ln_t: Mapping[str, Any],
    act_t: Mapping[str, Any],
    base: LensSpec | None,
    default_mount: str,
) -> LensSpec:
    if not ln_t and base is None:
        raise ProfileError("missing required [lens] table in profile TOML")
    if not act_t and base is None:
        raise ProfileError("missing required [lens.actuator] or [actuator] table in profile TOML")
    ba = base.actuator if base else None
    f_mm = _as_float(
        _pick(ln_t, ("focal_length_mm",), base.focal_length_mm if base else _MISSING, "lens.focal_length_mm"),
        "lens.focal_length_mm",
    )
    fr_raw = _pick(ln_t, ("focal_range_mm",), base.focal_range_mm if base else (f_mm, f_mm), "lens.focal_range_mm")
    if not isinstance(fr_raw, (list, tuple)) or len(fr_raw) != 2:
        raise ProfileError(f"lens.focal_range_mm must be a 2-element array (got {fr_raw!r})")
    f_range = (_as_float(fr_raw[0], "focal_range_mm[0]"), _as_float(fr_raw[1], "focal_range_mm[1]"))
    min_f = _as_float(
        _pick(ln_t, ("min_f_number", "max_aperture_f"), base.min_f_number if base else _MISSING, "lens.min_f_number"),
        "lens.min_f_number",
    )
    min_f_tele = _as_float(
        _pick(ln_t, ("min_f_number_tele",), min_f if base is None else (base.min_f_number_tele if "min_f_number" not in ln_t else min_f), "lens.min_f_number_tele"),
        "lens.min_f_number_tele",
    )
    max_f = _as_float(
        _pick(ln_t, ("max_f_number",), base.max_f_number if base else 16.0, "lens.max_f_number"),
        "lens.max_f_number",
    )
    if "min_focus_distance_mm" in ln_t:
        mfd_mm = _as_float(ln_t["min_focus_distance_mm"], "lens.min_focus_distance_mm")
    elif "mfd_normal_m" in ln_t:
        mfd_mm = _as_float(ln_t["mfd_normal_m"], "lens.mfd_normal_m") * 1000.0
    elif base is not None:
        mfd_mm = base.min_focus_distance_mm
    else:
        raise ProfileError("missing required TOML field 'lens.min_focus_distance_mm'")
    mfd_tele = _as_float(
        _pick(ln_t, ("min_focus_distance_tele_mm",), mfd_mm, "lens.min_focus_distance_tele_mm"),
        "lens.min_focus_distance_tele_mm",
    )
    act = ActuatorSpec(
        kind=_parse_enum(ActuatorKind, _pick(act_t, ("kind",), ba.kind.value if ba else _MISSING, "actuator.kind"), "actuator.kind"),
        pos_min=_as_int(_pick(act_t, ("pos_min", "soft_min_pulse", "soft_min_step"), ba.pos_min if ba else _MISSING, "actuator.pos_min"), "actuator.pos_min"),
        pos_max=_as_int(_pick(act_t, ("pos_max", "soft_max_pulse", "soft_max_step"), ba.pos_max if ba else _MISSING, "actuator.pos_max"), "actuator.pos_max"),
        max_velocity_sps=_as_float(_pick(act_t, ("max_velocity_sps", "max_velocity_steps_per_s", "max_slew_pps"), ba.max_velocity_sps if ba else _MISSING, "actuator.max_velocity_sps"), "actuator.max_velocity_sps"),
        accel_sps2=_as_float(_pick(act_t, ("accel_sps2", "accel_steps_per_s2"), ba.accel_sps2 if ba else 500_000.0, "actuator.accel_sps2"), "actuator.accel_sps2"),
        settle_us=_as_float(_pick(act_t, ("settle_us", "settling_us"), ba.settle_us if ba else 5000.0, "actuator.settle_us"), "actuator.settle_us"),
        backlash_steps=_as_float(_pick(act_t, ("backlash_steps", "backlash_pulses"), ba.backlash_steps if ba else _MISSING, "actuator.backlash_steps"), "actuator.backlash_steps"),
        hysteresis_steps=_as_float(_pick(act_t, ("hysteresis_steps",), ba.hysteresis_steps if ba else 0.0, "actuator.hysteresis_steps"), "actuator.hysteresis_steps"),
        cold_temp_derate=_as_float(_pick(act_t, ("cold_temp_derate",), ba.cold_temp_derate if ba else 0.8, "actuator.cold_temp_derate"), "actuator.cold_temp_derate"),
        drive_power_mw=_as_float(_pick(act_t, ("drive_power_mw",), ba.drive_power_mw if ba else 800.0, "actuator.drive_power_mw"), "actuator.drive_power_mw"),
        hold_power_mw=_as_float(_pick(act_t, ("hold_power_mw",), ba.hold_power_mw if ba else 0.0, "actuator.hold_power_mw"), "actuator.hold_power_mw"),
        is_estimated=bool(_pick(act_t, ("is_estimated",), ba.is_estimated if ba else False, "actuator.is_estimated")),
        infinity_pos_steps=_as_int(_pick(act_t, ("infinity_pos_steps", "inf_pulse"), ba.infinity_pos_steps if ba else 0, "actuator.infinity_pos_steps"), "actuator.infinity_pos_steps"),
    )
    return LensSpec(
        lens_id=str(_pick(ln_t, ("lens_id", "id"), base.lens_id if base else "custom_lens", "lens.lens_id")),
        display_name=str(_pick(ln_t, ("display_name", "name"), base.display_name if base else "Custom Lens", "lens.display_name")),
        mount_name=str(_pick(ln_t, ("mount_name", "mount"), base.mount_name if base else default_mount, "lens.mount_name")),
        focus_group=_parse_enum(FocusGroupKind, _pick(ln_t, ("focus_group",), base.focus_group.value if base else "internal_focus", "lens.focus_group"), "lens.focus_group"),
        focal_length_mm=f_mm,
        focal_range_mm=f_range,
        min_f_number=min_f,
        min_f_number_tele=min_f_tele,
        max_f_number=max_f,
        min_focus_distance_mm=mfd_mm,
        min_focus_distance_tele_mm=mfd_tele,
        um_per_step=_as_float(_pick(ln_t, ("um_per_step", "um_per_pulse"), base.um_per_step if base else _MISSING, "lens.um_per_step"), "lens.um_per_step"),
        focus_shift_um_per_stop=_as_float(_pick(ln_t, ("focus_shift_um_per_stop",), base.focus_shift_um_per_stop if base else 0.0, "lens.focus_shift_um_per_stop"), "lens.focus_shift_um_per_stop"),
        breathing_frac=_as_float(_pick(ln_t, ("breathing_frac",), base.breathing_frac if base else 0.0, "lens.breathing_frac"), "lens.breathing_frac"),
        nd_filter_stops_ev=_as_float(_pick(ln_t, ("nd_filter_stops_ev",), base.nd_filter_stops_ev if base else 0.0, "lens.nd_filter_stops_ev"), "lens.nd_filter_stops_ev"),
        has_ois=bool(_pick(ln_t, ("has_ois",), base.has_ois if base else False, "lens.has_ois")),
        actuator=act,
    )


def parse_profile_toml(path: Path, fallback_id: str | None = None) -> CameraProfile:
    if not path.is_file():
        raise ProfileError(f"camera profile TOML not found: {path}")
    try:
        raw = tomllib.loads(path.read_text("utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ProfileError(f"failed to parse camera profile TOML {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ProfileError(f"camera profile TOML {path} must decode to a table")

    body_t = _subtable(raw, ("body",))
    cam_id = str(_pick(raw, ("camera_id", "id"), _pick(body_t, ("camera_id", "id"), fallback_id or path.stem, "camera_id"), "camera_id"))
    base = BUILTIN_PROFILES.get(cam_id)
    s_t = _subtable(raw, ("body", "sensor"), ("sensor",))
    pd_t = _subtable(raw, ("body", "phase_detect"), ("phase_detect",))
    imu_t = _subtable(raw, ("body", "imu"), ("imu",))
    c_t = _subtable(raw, ("body", "compute"), ("compute",))
    ln_t = _subtable(raw, ("lens",))
    act_t = _subtable(raw, ("lens", "actuator"), ("actuator",))

    bs = base.sensor if base else None
    bpd = base.phase_detect if base else None
    bimu = base.imu if base else None
    bc = base.compute if base else None

    if not s_t and bs is None:
        raise ProfileError(f"missing required [sensor] table in {path}")
    if not pd_t and bpd is None:
        raise ProfileError(f"missing required [phase_detect] table in {path}")

    pitch = _as_float(_pick(s_t, ("pixel_pitch_um",), bs.pixel_pitch_um if bs else _MISSING, "sensor.pixel_pitch_um"), "sensor.pixel_pitch_um")
    coc_crit_raw = _pick(s_t, ("coc_crit_um", "coc_limit_um"), _pick(ln_t, ("coc_crit_um", "coc_limit_um"), bs.coc_crit_um if bs else 2.0 * pitch, "coc_crit_um"), "sensor.coc_crit_um")
    sensor = SensorSpec(
        width_mm=_as_float(_pick(s_t, ("width_mm", "sensor_width_mm"), bs.width_mm if bs else _MISSING, "sensor.width_mm"), "sensor.width_mm"),
        height_mm=_as_float(_pick(s_t, ("height_mm", "sensor_height_mm"), bs.height_mm if bs else _MISSING, "sensor.height_mm"), "sensor.height_mm"),
        active_width_px=_as_int(_pick(s_t, ("active_width_px",), bs.active_width_px if bs else _MISSING, "sensor.active_width_px"), "sensor.active_width_px"),
        active_height_px=_as_int(_pick(s_t, ("active_height_px",), bs.active_height_px if bs else _MISSING, "sensor.active_height_px"), "sensor.active_height_px"),
        pixel_pitch_um=pitch,
        cfa_pattern=_parse_enum(CfaPattern, _pick(s_t, ("cfa_pattern", "cfa"), bs.cfa_pattern.value if bs else "bayer_2x2", "sensor.cfa_pattern"), "sensor.cfa_pattern"),
        coc_crit_um=_as_float(coc_crit_raw, "sensor.coc_crit_um"),
        coc_std_um=_as_float(_pick(s_t, ("coc_std_um",), bs.coc_std_um if bs else 19.0, "sensor.coc_std_um"), "sensor.coc_std_um"),
        quantum_efficiency=_as_float(_pick(s_t, ("quantum_efficiency", "qe"), bs.quantum_efficiency if bs else 0.6, "sensor.quantum_efficiency"), "sensor.quantum_efficiency"),
        read_noise_e=_as_float(_pick(s_t, ("read_noise_e",), bs.read_noise_e if bs else _MISSING, "sensor.read_noise_e"), "sensor.read_noise_e"),
        dark_current_e_per_s=_as_float(_pick(s_t, ("dark_current_e_per_s",), bs.dark_current_e_per_s if bs else 0.05, "sensor.dark_current_e_per_s"), "sensor.dark_current_e_per_s"),
        row_noise_e=_as_float(_pick(s_t, ("row_noise_e",), bs.row_noise_e if bs else 0.18, "sensor.row_noise_e"), "sensor.row_noise_e"),
        saturation_e=_as_float(_pick(s_t, ("saturation_e", "full_well_e"), bs.saturation_e if bs else 45_000.0, "sensor.saturation_e"), "sensor.saturation_e"),
        lv_width_px=_as_int(_pick(s_t, ("lv_width_px", "live_view_width_px"), bs.lv_width_px if bs else 128, "sensor.lv_width_px"), "sensor.lv_width_px"),
        lv_height_px=_as_int(_pick(s_t, ("lv_height_px", "live_view_height_px"), bs.lv_height_px if bs else 96, "sensor.lv_height_px"), "sensor.lv_height_px"),
        lv_rate_hz=_as_float(_pick(s_t, ("lv_rate_hz", "live_view_hz", "live_view_fps"), bs.lv_rate_hz if bs else 60.0, "sensor.lv_rate_hz"), "sensor.lv_rate_hz"),
    )
    pd_kind = _parse_enum(PhaseDetectKind, _pick(pd_t, ("kind",), bpd.kind.value if bpd else _MISSING, "phase_detect.kind"), "phase_detect.kind")
    is_none = pd_kind == PhaseDetectKind.NONE
    phase_detect = PhaseDetectSpec(
        kind=pd_kind,
        strip_len=_as_int(_pick(pd_t, ("strip_len", "strip_length"), 0 if is_none else (bpd.strip_len if bpd and bpd.strip_len else _MISSING), "phase_detect.strip_len"), "phase_detect.strip_len"),
        strip_rows=_as_int(_pick(pd_t, ("strip_rows", "rows"), 0 if is_none else (bpd.strip_rows if bpd and bpd.strip_rows else 9), "phase_detect.strip_rows"), "phase_detect.strip_rows"),
        pair_density=_as_float(_pick(pd_t, ("pair_density",), 0.0 if is_none else (bpd.pair_density if bpd and bpd.pair_density else 0.02), "phase_detect.pair_density"), "phase_detect.pair_density"),
        coverage_frac=_as_float(_pick(pd_t, ("coverage_frac", "coverage"), 0.0 if is_none else (bpd.coverage_frac if bpd and bpd.coverage_frac else 0.5), "phase_detect.coverage_frac"), "phase_detect.coverage_frac"),
        baseline_factor=_as_float(_pick(pd_t, ("baseline_factor",), 0.0 if is_none else (bpd.baseline_factor if bpd and bpd.baseline_factor else 1.0), "phase_detect.baseline_factor"), "phase_detect.baseline_factor"),
        tick_rate_hz=_as_float(_pick(pd_t, ("tick_rate_hz", "rate_hz"), 0.0 if is_none else (bpd.tick_rate_hz if bpd and bpd.tick_rate_hz else 120.0), "phase_detect.tick_rate_hz"), "phase_detect.tick_rate_hz"),
        adc_clip=_as_int(_pick(pd_t, ("adc_clip",), 0 if is_none else (bpd.adc_clip if bpd and bpd.adc_clip else 16383), "phase_detect.adc_clip"), "phase_detect.adc_clip"),
        zones=_as_int(_pick(pd_t, ("zones",), 0 if is_none else (bpd.zones if bpd and bpd.zones else 128), "phase_detect.zones"), "phase_detect.zones"),
    )
    stab_raw = _pick(imu_t, ("stabilization",), _pick(body_t, ("stabilization",), None, "stabilization"), "imu.stabilization")
    default_ibis = bimu.has_ibis if bimu else False
    if stab_raw is not None:
        stab_enum = _parse_enum(StabilizationKind, stab_raw, "stabilization")
        default_ibis = stab_enum in (StabilizationKind.IBIS, StabilizationKind.IBIS_PLUS_OIS)
    imu = ImuSpec(
        present=bool(_pick(imu_t, ("present", "enabled"), bimu.present if bimu else True, "imu.present")),
        rate_hz=_as_float(_pick(imu_t, ("rate_hz",), bimu.rate_hz if bimu else 500.0, "imu.rate_hz"), "imu.rate_hz"),
        noise_rad_s=_as_float(_pick(imu_t, ("noise_rad_s",), bimu.noise_rad_s if bimu else 0.004, "imu.noise_rad_s"), "imu.noise_rad_s"),
        has_ibis=bool(_pick(imu_t, ("has_ibis",), default_ibis, "imu.has_ibis")),
        latency_us=_as_float(_pick(imu_t, ("latency_us",), bimu.latency_us if bimu else 1500.0, "imu.latency_us"), "imu.latency_us"),
    )
    compute = ComputeEnvelope(
        isa=str(_pick(c_t, ("isa",), bc.isa if bc else "generic-cpu", "compute.isa")),
        clock_mhz=_as_float(_pick(c_t, ("clock_mhz",), bc.clock_mhz if bc else 1000.0, "compute.clock_mhz"), "compute.clock_mhz"),
        cycles_per_mac_int8=_as_float(_pick(c_t, ("cycles_per_mac_int8",), bc.cycles_per_mac_int8 if bc else 0.5, "compute.cycles_per_mac_int8"), "compute.cycles_per_mac_int8"),
        latency_budget_us=_as_float(_pick(c_t, ("latency_budget_us", "active_latency_budget_us"), bc.latency_budget_us if bc else 10_000.0, "compute.latency_budget_us"), "compute.latency_budget_us"),
        ram_budget_bytes=_as_int(_pick(c_t, ("ram_budget_bytes", "ram_cap_bytes"), bc.ram_budget_bytes if bc else 64 * 1024 * 1024, "compute.ram_budget_bytes"), "compute.ram_budget_bytes"),
        storage_budget_bytes=_as_int(_pick(c_t, ("storage_budget_bytes", "storage_cap_bytes"), bc.storage_budget_bytes if bc else 16 * 1024 * 1024, "compute.storage_budget_bytes"), "compute.storage_budget_bytes"),
        active_power_mw=_as_float(_pick(c_t, ("active_power_mw", "power_budget_mw"), bc.active_power_mw if bc else 200.0, "compute.active_power_mw"), "compute.active_power_mw"),
        idle_power_mw=_as_float(_pick(c_t, ("idle_power_mw",), bc.idle_power_mw if bc else 0.0, "compute.idle_power_mw"), "compute.idle_power_mw"),
    )
    mount_kind = _parse_enum(
        MountKind,
        _pick(raw, ("mount_kind",), _pick(body_t, ("mount_kind", "mount"), base.mount_kind.value if base else "fixed", "mount_kind"), "mount_kind"),
        "mount_kind",
    )
    mount_name = str(_pick(raw, ("mount_name",), _pick(body_t, ("mount_name",), base.mount_name if base else "fixed", "mount_name"), "mount_name"))
    lens = _parse_lens_toml(ln_t, act_t, base.lens if base else None, mount_name)
    profile = CameraProfile(
        camera_id=cam_id,
        display_name=str(_pick(raw, ("display_name", "name"), base.display_name if base else cam_id, "display_name")),
        mount_kind=mount_kind,
        mount_name=mount_name,
        sensor=sensor,
        phase_detect=phase_detect,
        imu=imu,
        compute=compute,
        lens=lens,
        shutter_lag_us=_as_float(_pick(raw, ("shutter_lag_us",), base.shutter_lag_us if base else 35_000.0, "shutter_lag_us"), "shutter_lag_us"),
        source=f"toml:{path}",
        notes=str(_pick(raw, ("notes",), base.notes if base else "", "notes")),
    )
    validate_profile(profile)
    return profile


# Canonical Apotelyt-style `<manufacturer>-<model>` TOML filename stems for
# built-in camera profile IDs in `af/profiles/` (generic `ref_*` keep their ID).
PROFILE_TOML_STEMS: dict[str, str] = {
    "ricoh_gr3": "ricoh-gr-iii",
    "ricoh_gr3x": "ricoh-gr-iiix",
    "ricoh_gr4": "ricoh-gr-iv",
    "fuji_x100vi": "fujifilm-x100vi",
    "fuji_xt30iii": "fujifilm-x-t30-iii",
    "fuji_xt30iii_xc15_45": "fujifilm-x-t30-iii-xc15-45",
}
PROFILE_SLUG_TO_ID: dict[str, str] = {v: k for k, v in PROFILE_TOML_STEMS.items()}


def profile_toml_stem(camera_id_or_slug: str) -> str:
    """Return the canonical `af/profiles/` TOML stem for a preset ID or slug."""
    return PROFILE_TOML_STEMS.get(camera_id_or_slug, camera_id_or_slug)


def load_camera_profile(
    spec: str,
    *,
    repo_root: Path = REPO_ROOT,
    lens: str | None = None,
    focal_length_mm: float | None = None,
) -> CameraProfile:
    """Resolve a camera preset, Apotelyt slug, or `.toml` path, preferring `af/profiles/<slug>.toml`."""
    if not spec or not spec.strip():
        raise ProfileError("--camera must be non-empty")
    spec = spec.strip()
    if spec.endswith(".toml") or "/" in spec or "\\" in spec:
        profile = parse_profile_toml(Path(spec))
    else:
        canonical_id = PROFILE_SLUG_TO_ID.get(spec, spec)
        stem = profile_toml_stem(canonical_id)
        toml_path = repo_root / "af" / "profiles" / f"{stem}.toml"
        if toml_path.is_file():
            profile = parse_profile_toml(toml_path, fallback_id=canonical_id)
        elif canonical_id in BUILTIN_PROFILES:
            profile = BUILTIN_PROFILES[canonical_id]
        else:
            valid = ", ".join(sorted(BUILTIN_PROFILES))
            raise ProfileError(
                f"unknown camera profile '{spec}' (no {toml_path}; built-ins: {valid})"
            )
    if lens is not None:
        lens_key = lens.strip()
        if lens_key.endswith(".toml") or "/" in lens_key or "\\" in lens_key:
            lp = Path(lens_key)
            if not lp.is_file():
                raise ProfileError(f"lens TOML not found: {lp}")
            try:
                lraw = tomllib.loads(lp.read_text("utf-8"))
            except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
                raise ProfileError(f"failed to parse lens TOML {lp}: {exc}") from exc
            ln_t = _subtable(lraw, ("lens",)) or lraw
            act_t = _subtable(lraw, ("lens", "actuator"), ("actuator",))
            lens_spec = _parse_lens_toml(ln_t, act_t, None, profile.mount_name)
        elif lens_key in BUILTIN_LENSES:
            lens_spec = BUILTIN_LENSES[lens_key]
        else:
            valid_l = ", ".join(sorted(BUILTIN_LENSES))
            raise ProfileError(f"unknown lens preset '{lens_key}' (built-ins: {valid_l})")
        profile = profile.with_lens(lens_spec)
    if focal_length_mm is not None:
        profile = profile.at_focal_length(focal_length_mm)
    return profile


# ---------------------------------------------------------------------------
# Anti-oracle-leakage guard & observation-only feature extraction
# ---------------------------------------------------------------------------


def assert_no_oracle_leakage(
    obs: Mapping[str, Any], *, context: str = "obs", top_level: bool = True
) -> None:
    """Fail closed if any oracle/ground-truth or unapproved key appears in `obs`."""
    for key, val in obs.items():
        if not isinstance(key, str):
            raise OracleLeakageError(f"{context}: non-string key {key!r}")
        if FORBIDDEN_ORACLE_RE.search(key):
            raise OracleLeakageError(f"{context}: forbidden oracle/GT field '{key}' in obs")
        if top_level and key not in ALLOWED_OBS_KEYS:
            raise OracleLeakageError(
                f"{context}: unapproved key '{key}' in obs (move labels/metadata to 'gt' or top-level)"
            )
        if isinstance(val, Mapping):
            assert_no_oracle_leakage(val, context=f"{context}.{key}", top_level=False)


def _phase_max_lag(profile: CameraProfile) -> int:
    if not profile.has_phase:
        return 0
    return min(16, max(4, profile.phase_detect.strip_len // 12))


def _lv_grid(profile: CameraProfile) -> tuple[int, int]:
    gx = min(6, max(3, profile.sensor.lv_width_px // 32))
    gy = min(4, max(3, profile.sensor.lv_height_px // 32))
    return gx, gy


def _phase_dim(profile: CameraProfile) -> int:
    return 0 if not profile.has_phase else (2 * _phase_max_lag(profile) + 11)


def _telemetry_dim() -> int:
    return 10


def feature_dim_for(profile: CameraProfile, family: ModelFamily) -> int:
    gx, gy = _lv_grid(profile)
    tiles = gx * gy
    tel = _telemetry_dim()
    if family == ModelFamily.SPLIT_PUPIL:
        if not profile.has_phase:
            return 0
        return _phase_dim(profile) + tel
    if family == ModelFamily.DEFOCUS:
        return 2 * tiles + 6 + tel
    if family == ModelFamily.SCENE:
        return 2 * tiles + 6 + tel
    if family == ModelFamily.MOE:
        return _phase_dim(profile) + 1 + 2 * tiles + 6 + tel
    raise ValueError(f"unsupported family: {family}")


def input_shape_descriptor(profile: CameraProfile, family: ModelFamily) -> dict[str, Any]:
    return {
        "feature_dim": feature_dim_for(profile, family),
        "phase_strip_len": profile.phase_detect.strip_len,
        "phase_strip_rows": profile.phase_detect.strip_rows,
        "lv_width_px": profile.sensor.lv_width_px,
        "lv_height_px": profile.sensor.lv_height_px,
        "has_phase": profile.has_phase,
        "cfa_pattern": str(profile.sensor.cfa_pattern),
    }


def _finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _collapse_strip(raw: Any, expected_len: int, adc_clip: int) -> tuple[list[float], float] | SkipReason:
    if not isinstance(raw, list) or not raw:
        return SkipReason.SHAPE_MISMATCH
    rows: list[list[Any]] = raw if isinstance(raw[0], list) else [raw]
    acc = [0.0] * expected_len
    max_v = 0.0
    n_rows = len(rows)
    for row in rows:
        if not isinstance(row, list) or len(row) != expected_len:
            return SkipReason.SHAPE_MISMATCH
        for i, item in enumerate(row):
            fv = _finite_float(item)
            if fv is None:
                return SkipReason.NAN_OR_INF
            acc[i] += fv
            if fv > max_v:
                max_v = fv
    inv_r = 1.0 / n_rows
    mean_row = [v * inv_r for v in acc]
    scale = float(adc_clip) if (max_v > 2.0 and adc_clip > 0) else 1.0
    clip_thr = 0.99 * scale
    clipped = sum(1 for v in mean_row if v >= clip_thr) / expected_len
    return [v / scale for v in mean_row], clipped


def _extract_phase_features(obs: Mapping[str, Any], profile: CameraProfile) -> list[float] | SkipReason:
    sl = profile.phase_detect.strip_len
    clip = profile.phase_detect.adc_clip
    if "phase_l" not in obs or "phase_r" not in obs:
        return SkipReason.MISSING_PHASE_CHANNEL
    res_l = _collapse_strip(obs["phase_l"], sl, clip)
    if isinstance(res_l, SkipReason):
        return res_l
    res_r = _collapse_strip(obs["phase_r"], sl, clip)
    if isinstance(res_r, SkipReason):
        return res_r
    pl, clip_l = res_l
    pr, clip_r = res_r
    max_lag = _phase_max_lag(profile)
    lo, hi = max_lag, sl - max_lag
    n = hi - lo
    if n < 4:
        return SkipReason.SHAPE_MISMATCH

    ml = sum(pl[lo:hi]) / n
    vl = sum((pl[i] - ml) ** 2 for i in range(lo, hi))
    zncc: list[float] = []
    for lag in range(-max_lag, max_lag + 1):
        mr = sum(pr[lo + lag : hi + lag]) / n
        vr = 0.0
        cov = 0.0
        for i in range(lo, hi):
            dl = pl[i] - ml
            dr = pr[i + lag] - mr
            vr += dr * dr
            cov += dl * dr
        denom = math.sqrt(vl * vr)
        zncc.append(cov / denom if denom > 1e-10 else 0.0)

    best_i = max(range(len(zncc)), key=lambda idx: zncc[idx])
    sub = 0.0
    if 0 < best_i < len(zncc) - 1:
        y0, y1, y2 = zncc[best_i - 1], zncc[best_i], zncc[best_i + 1]
        d = y0 - 2.0 * y1 + y2
        if abs(d) > 1e-9:
            sub = max(-0.5, min(0.5, 0.5 * (y0 - y2) / d))
    peak_lag_norm = ((best_i - max_lag) + sub) / max_lag
    second = max((zncc[i] for i in range(len(zncc)) if abs(i - best_i) >= 2), default=0.0)
    pkr = max(0.0, min(2.0, (zncc[best_i] - second)))

    pools: list[float] = []
    for q in range(4):
        a = (q * sl) // 4
        b = max(a + 2, ((q + 1) * sl) // 4)
        gl = sum(abs(pl[i] - pl[i - 1]) for i in range(a + 1, b)) / (b - a - 1)
        gr = sum(abs(pr[i] - pr[i - 1]) for i in range(a + 1, b)) / (b - a - 1)
        pools.append((gl - gr) / (gl + gr + 1e-4))

    std_l = math.sqrt(vl / n)
    mr_all = sum(pr[lo:hi]) / n
    std_r = math.sqrt(sum((pr[i] - mr_all) ** 2 for i in range(lo, hi)) / n)
    gain_asym = (ml - mr_all) / (abs(ml) + abs(mr_all) + 1e-4)
    clip_frac = 0.5 * (clip_l + clip_r)
    if "clipped_fraction" in obs:
        cf = _finite_float(obs["clipped_fraction"])
        if cf is None:
            return SkipReason.NAN_OR_INF
        clip_frac = max(0.0, min(1.0, cf))
    return zncc + pools + [std_l, std_r, gain_asym, clip_frac, peak_lag_norm, pkr]


def _parse_frame_2d(raw: Any) -> list[list[float]] | SkipReason:
    if not isinstance(raw, list) or len(raw) < 2 or not isinstance(raw[0], list):
        return SkipReason.SHAPE_MISMATCH
    w = len(raw[0])
    if w < 2:
        return SkipReason.SHAPE_MISMATCH
    out: list[list[float]] = []
    max_v = 0.0
    for row in raw:
        if not isinstance(row, list) or len(row) != w:
            return SkipReason.SHAPE_MISMATCH
        r: list[float] = []
        for item in row:
            fv = _finite_float(item)
            if fv is None:
                return SkipReason.NAN_OR_INF
            r.append(fv)
            if fv > max_v:
                max_v = fv
        out.append(r)
    if max_v > 2.0:
        inv = 1.0 / 255.0 if max_v <= 255.0 else 1.0 / 65535.0
        out = [[v * inv for v in row] for row in out]
    return out


def _tile_stats(frame: list[list[float]], gx: int, gy: int) -> tuple[list[float], list[float], float, float, list[float]]:
    h, w = len(frame), len(frame[0])
    means: list[float] = []
    sharps: list[float] = []
    for ty in range(gy):
        y0 = (ty * h) // gy
        y1 = max(y0 + 1, ((ty + 1) * h) // gy)
        for tx in range(gx):
            x0 = (tx * w) // gx
            x1 = max(x0 + 1, ((tx + 1) * w) // gx)
            s = 0.0
            g = 0.0
            cnt = 0
            for y in range(y0, min(y1, h)):
                row = frame[y]
                for x in range(x0, min(x1, w)):
                    v = row[x]
                    s += v
                    if x + 1 < w:
                        g += abs(row[x + 1] - v)
                    if y + 1 < h:
                        g += abs(frame[y + 1][x] - v)
                    cnt += 1
            means.append(s / max(cnt, 1))
            sharps.append(g / max(cnt, 1))
    hg = sum(abs(frame[y][x + 1] - frame[y][x]) for y in range(h) for x in range(w - 1)) / (h * (w - 1))
    vg = sum(abs(frame[y + 1][x] - frame[y][x]) for y in range(h - 1) for x in range(w)) / ((h - 1) * w)
    hist = [0.0, 0.0, 0.0, 0.0]
    inv_hw = 1.0 / (h * w)
    for row in frame:
        for v in row:
            b = 0 if v < 0.25 else (1 if v < 0.5 else (2 if v < 0.75 else 3))
            hist[b] += inv_hw
    return means, sharps, hg, vg, hist


def _extract_telemetry(obs: Mapping[str, Any], profile: CameraProfile) -> list[float] | SkipReason:
    def opt(key: str, default: float) -> float | None:
        if key not in obs:
            return default
        return _finite_float(obs[key])

    ev = opt("ev", 6.0)
    iso = opt("iso", 100.0)
    exp_us = opt("exposure_us", 10_000.0)
    ap = opt("aperture_f", profile.lens.min_f_number)
    step = (
        _finite_float(obs["commanded_step"])
        if "commanded_step" in obs
        else opt("commanded_pulse", 0.0)
    )
    mdir = opt("motor_dir", 0.0)
    gyro = opt("gyro_rad_s", 0.0)
    coadd = opt("coadded_frames", 1.0)
    if any(v is None for v in (ev, iso, exp_us, ap, step, mdir, gyro, coadd)):
        return SkipReason.NAN_OR_INF
    roi = obs.get("roi_norm", [0.5, 0.5])
    if not isinstance(roi, list) or len(roi) < 2:
        return SkipReason.SHAPE_MISMATCH
    rx, ry = _finite_float(roi[0]), _finite_float(roi[1])
    if rx is None or ry is None:
        return SkipReason.NAN_OR_INF
    act = profile.lens.actuator
    span = max(1, act.pos_max - act.pos_min)
    step_norm = 2.0 * ((step - act.pos_min) / span) - 1.0  # type: ignore[operator]
    return [
        max(-1.0, min(1.5, ev / 12.0)),  # type: ignore[operator]
        max(0.0, min(1.5, math.log2(max(iso, 25.0) / 100.0) / 10.0)),  # type: ignore[arg-type]
        max(0.0, min(1.5, math.log10(max(exp_us, 1.0)) / 5.0)),  # type: ignore[arg-type]
        max(0.0, min(2.0, ap / 16.0)),  # type: ignore[operator]
        max(-1.5, min(1.5, step_norm)),
        max(-1.0, min(1.0, mdir)),  # type: ignore[type-var]
        max(-2.0, min(2.0, gyro)),  # type: ignore[type-var]
        max(0.0, min(1.0, rx)),
        max(0.0, min(1.0, ry)),
        max(0.0, min(2.0, coadd / 8.0)),  # type: ignore[operator]
    ]


def _extract_defocus_features(obs: Mapping[str, Any], profile: CameraProfile) -> list[float] | SkipReason:
    gx, gy = _lv_grid(profile)
    raw_frames = obs.get("lv_frames")
    if raw_frames is None and "lv_luma" in obs:
        raw_frames = [obs["lv_luma"]]
    if not isinstance(raw_frames, list) or not (1 <= len(raw_frames) <= 3):
        return SkipReason.SHAPE_MISMATCH
    f0 = _parse_frame_2d(raw_frames[0])
    if isinstance(f0, SkipReason):
        return f0
    fl = _parse_frame_2d(raw_frames[-1]) if len(raw_frames) > 1 else f0
    if isinstance(fl, SkipReason):
        return fl
    _, s0, _, _, _ = _tile_stats(f0, gx, gy)
    _, sl, _, _, _ = _tile_stats(fl, gx, gy)
    ds = [sl[i] - s0[i] for i in range(len(s0))]

    vals = []
    for k, d in (
        ("cdaf_fv_hi", sum(s0) / len(s0)),
        ("cdaf_fv_lo", 0.5 * sum(s0) / len(s0)),
        ("cdaf_luma", 0.5),
        ("cdaf_noise_floor", 0.01),
        ("delta_step", 0.0),
    ):
        fv = _finite_float(obs[k]) if k in obs else d
        if fv is None:
            return SkipReason.NAN_OR_INF
        vals.append(fv)
    fv_hi, fv_lo, luma, nf, dstep = vals
    tel = _extract_telemetry(obs, profile)
    if isinstance(tel, SkipReason):
        return tel
    dstep_norm = max(-2.0, min(2.0, (dstep * profile.lens.um_per_step) / profile.defocus_scale_um()))
    cdaf = [
        math.log1p(max(0.0, fv_hi)),
        math.log1p(max(0.0, fv_lo)),
        max(0.0, fv_hi) / (max(0.0, fv_lo) + 1e-4),
        max(0.0, min(2.0, luma)),
        max(0.0, min(2.0, nf)),
        dstep_norm,
    ]
    return s0 + ds + cdaf + tel


def _extract_scene_features(obs: Mapping[str, Any], profile: CameraProfile) -> list[float] | SkipReason:
    gx, gy = _lv_grid(profile)
    raw = obs.get("lv_luma")
    if raw is None:
        frames = obs.get("lv_frames")
        if isinstance(frames, list) and frames:
            raw = frames[0]
    f0 = _parse_frame_2d(raw)
    if isinstance(f0, SkipReason):
        return f0
    means, sharps, hg, vg, hist = _tile_stats(f0, gx, gy)
    tel = _extract_telemetry(obs, profile)
    if isinstance(tel, SkipReason):
        return tel
    return means + sharps + hist + [hg, vg] + tel


def extract_features(
    obs: Mapping[str, Any],
    profile: CameraProfile,
    family: ModelFamily,
    valid_mask: ValidMask,
) -> list[float] | SkipReason:
    """Extract deterministic float features strictly from validated `obs`."""
    assert_no_oracle_leakage(obs)
    if family == ModelFamily.SPLIT_PUPIL:
        if not profile.has_phase or not (valid_mask & ValidMask.PHASE_OBS):
            return SkipReason.MISSING_PHASE_CHANNEL
        pf = _extract_phase_features(obs, profile)
        if isinstance(pf, SkipReason):
            return pf
        tel = _extract_telemetry(obs, profile)
        if isinstance(tel, SkipReason):
            return tel
        return pf + tel
    if family == ModelFamily.DEFOCUS:
        return _extract_defocus_features(obs, profile)
    if family == ModelFamily.SCENE:
        return _extract_scene_features(obs, profile)
    if family == ModelFamily.MOE:
        df = _extract_defocus_features(obs, profile)
        if isinstance(df, SkipReason):
            return df
        if not profile.has_phase:
            return [0.0] + df
        if valid_mask & ValidMask.PHASE_OBS and "phase_l" in obs and "phase_r" in obs:
            pf = _extract_phase_features(obs, profile)
            if isinstance(pf, SkipReason):
                return pf
            return pf + [1.0] + df
        return ([0.0] * _phase_dim(profile)) + [0.0] + df
    raise ValueError(f"unsupported family: {family}")


# ---------------------------------------------------------------------------
# Missing-data-tolerant shard loader
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AfSample:
    sample_id: str
    split: str
    valid_mask: ValidMask
    features: list[float]
    defocus_norm: float
    inv_depth_m: float
    fg_prob: float
    reliable: float
    subj_box: tuple[float, float, float, float]
    teacher_defocus_norm: float
    teacher_sigma_norm: float
    depth_kind: int = int(DepthKind.METRIC_NATIVE)
    group_hash: int = 0
    nom_opt_norm: float = 0.0


@dataclass
class LoadedDataset:
    train: list[AfSample]
    val: list[AfSample]
    skip_counts: dict[str, int]
    valid_mask_coverage: dict[str, int]
    shards_read: int
    shards_missing: int
    obs_leakage_checked: int
    warnings: list[str]


def _remap_valid_mask(raw_mask: int, bit_map: Mapping[str, int]) -> ValidMask:
    out = ValidMask.NONE
    for name, canonical in DEFAULT_VALID_MASK_BITS.items():
        bit = bit_map.get(name, canonical)
        if bit and (raw_mask & bit):
            out |= ValidMask(canonical)
    return out


def _parse_record(
    rec: Any,
    profile: CameraProfile,
    family: ModelFamily,
    bit_map: Mapping[str, int],
    *,
    allow_holdout: bool,
) -> AfSample | SkipReason:
    if not isinstance(rec, dict):
        return SkipReason.INVALID_SCHEMA
    split = str(rec.get("split", "train")).strip().lower()
    if split in HOLDOUT_SPLIT_NAMES and not allow_holdout:
        raise OracleLeakageError(
            f"sample {rec.get('sample_id', '<unknown>')!r} belongs to sealed split '{split}'"
        )
    if split not in TRAIN_SPLIT_NAMES and split not in VAL_SPLIT_NAMES and not allow_holdout:
        return SkipReason.SPLIT_FILTERED
    cam = rec.get("camera_id")
    if cam is not None and str(cam) != profile.camera_id:
        return SkipReason.CAMERA_MISMATCH
    obs = rec.get("obs")
    gt = rec.get("gt")
    if not isinstance(obs, dict) or not isinstance(gt, dict):
        return SkipReason.TRUNCATED_RECORD
    assert_no_oracle_leakage(obs)

    raw_mask = rec.get("valid_mask")
    if isinstance(raw_mask, bool) or not isinstance(raw_mask, int) or raw_mask < 0:
        return SkipReason.INVALID_SCHEMA
    mask = _remap_valid_mask(raw_mask, bit_map)
    if not profile.has_phase:
        mask &= ~ValidMask.PHASE_OBS

    feats = extract_features(obs, profile, family, mask)
    if isinstance(feats, SkipReason):
        return feats

    scale = profile.defocus_scale_um()
    defocus_norm = 0.0
    if mask & ValidMask.DEFOCUS:
        if "defocus_um" in gt:
            dv = _finite_float(gt["defocus_um"])
        elif "defocus_steps" in gt:
            ds = _finite_float(gt["defocus_steps"])
            dv = None if ds is None else ds * profile.lens.um_per_step
        else:
            dv = None
        if dv is None:
            return SkipReason.NAN_OR_INF
        defocus_norm = dv / scale

    inv_depth = 0.0
    if mask & ValidMask.DEPTH_METRIC:
        if "inv_depth_m" in gt:
            iv = _finite_float(gt["inv_depth_m"])
            if iv is None or iv < 0.0:
                return SkipReason.NAN_OR_INF
            inv_depth = iv
        elif "depth_m" in gt:
            dm = _finite_float(gt["depth_m"])
            if dm is None or dm <= 0.0:
                return SkipReason.NAN_OR_INF
            inv_depth = 1.0 / dm
        else:
            mask &= ~ValidMask.DEPTH_METRIC

    fg_prob = 0.0
    if mask & ValidMask.FG_MASK:
        if "fg_prob" in gt:
            fp = _finite_float(gt["fg_prob"])
            if fp is None:
                return SkipReason.NAN_OR_INF
            fg_prob = max(0.0, min(1.0, fp))
        else:
            mask &= ~ValidMask.FG_MASK

    reliable = 1.0
    if mask & ValidMask.CONFIDENCE:
        if "reliable" in gt:
            rv = _finite_float(gt["reliable"])
            if rv is None:
                return SkipReason.NAN_OR_INF
            reliable = max(0.0, min(1.0, rv))
        else:
            mask &= ~ValidMask.CONFIDENCE

    subj_box = (0.5, 0.5, 0.0, 0.0)
    if mask & ValidMask.SUBJECT_BOX:
        if "subject_box" in gt:
            sb = gt["subject_box"]
            if not isinstance(sb, list) or len(sb) != 4:
                return SkipReason.SHAPE_MISMATCH
            parsed = [_finite_float(v) for v in sb]
            if any(v is None for v in parsed):
                return SkipReason.NAN_OR_INF
            subj_box = (parsed[0], parsed[1], parsed[2], parsed[3])  # type: ignore[assignment]
        else:
            mask &= ~ValidMask.SUBJECT_BOX

    t_def, t_sig = 0.0, 1.0
    if mask & ValidMask.TEACHER_PRIOR:
        if "teacher_defocus_um" in gt:
            td = _finite_float(gt["teacher_defocus_um"])
            ts = _finite_float(gt.get("teacher_sigma_um", profile.half_dof_um()))
            if td is None or ts is None or ts <= 0.0:
                return SkipReason.NAN_OR_INF
            t_def = td / scale
            t_sig = max(0.05, ts / scale)
        else:
            mask &= ~ValidMask.TEACHER_PRIOR

    supervised = (
        ValidMask.DEFOCUS
        | ValidMask.DEPTH_METRIC
        | ValidMask.FG_MASK
        | ValidMask.SUBJECT_BOX
        | ValidMask.TEACHER_PRIOR
        | ValidMask.CONFIDENCE
    )
    if not (mask & supervised):
        return SkipReason.MISSING_REQUIRED_LABEL

    norm_split = "train" if split in TRAIN_SPLIT_NAMES else ("val" if split in VAL_SPLIT_NAMES else split)
    meta_obj = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
    raw_dk = rec.get("depth_kind", meta_obj.get("depth_kind", int(DepthKind.METRIC_NATIVE)))
    if isinstance(raw_dk, bool) or not isinstance(raw_dk, int) or raw_dk not in (0, 1, 2, 3):
        return SkipReason.INVALID_SCHEMA
    sid = str(rec.get("sample_id", ""))
    raw_gh = rec.get("group_hash", meta_obj.get("group_hash"))
    if isinstance(raw_gh, int) and not isinstance(raw_gh, bool) and raw_gh >= 0:
        gh = raw_gh & ((1 << 64) - 1)
    else:
        gid = str(rec.get("group_id", meta_obj.get("group_id", sid)))
        gh = int.from_bytes(hashlib.sha256(gid.encode("utf-8")).digest()[:8], "little")
    cmd_v = _finite_float(obs.get("commanded_step", obs.get("commanded_pulse", 0.0))) or 0.0
    mdir_v = _finite_float(obs.get("motor_dir", 1.0))
    lash_off = 0.0 if (mdir_v is None or mdir_v >= 0.0) else float(profile.lens.actuator.backlash_steps)
    nom_opt_norm = ((cmd_v + lash_off) * profile.lens.um_per_step) / scale
    return AfSample(
        sample_id=sid,
        split=norm_split,
        valid_mask=mask,
        features=feats,
        defocus_norm=defocus_norm,
        inv_depth_m=inv_depth,
        fg_prob=fg_prob,
        reliable=reliable,
        subj_box=subj_box,
        teacher_defocus_norm=t_def,
        teacher_sigma_norm=t_sig,
        depth_kind=int(raw_dk),
        group_hash=gh,
        nom_opt_norm=float(nom_opt_norm),
    )


def _iter_npz_records(path: Path) -> list[dict[str, Any]]:
    import numpy as np  # optional dependency

    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)
        if "valid_mask" not in keys:
            raise ValueError("npz shard missing 'valid_mask' array")
        n = int(z["valid_mask"].shape[0])
        obs_keys = [k for k in keys if k.startswith("obs_")]
        gt_keys = [k for k in keys if k.startswith("gt_")]
        splits = z["split"].tolist() if "split" in keys else ["train"] * n
        cams = z["camera_id"].tolist() if "camera_id" in keys else [None] * n
        masks = z["valid_mask"].tolist()
        obs_arrays = {k[4:]: z[k].tolist() for k in obs_keys}
        gt_arrays = {k[3:]: z[k].tolist() for k in gt_keys}
        def _as_str(val: Any) -> str:
            return val.decode("utf-8") if isinstance(val, (bytes, bytearray)) else str(val)

        out: list[dict[str, Any]] = []
        for i in range(n):
            out.append({
                "sample_id": f"{path.stem}:{i}",
                "split": _as_str(splits[i]),
                "camera_id": None if cams[i] is None else _as_str(cams[i]),
                "valid_mask": int(masks[i]),
                "obs": {k: v[i] for k, v in obs_arrays.items()},
                "gt": {k: v[i] for k, v in gt_arrays.items()},
            })
        return out


def load_shards(
    data_dir: Path,
    profile: CameraProfile,
    family: ModelFamily,
    *,
    allow_holdout: bool = False,
    strict: bool = False,
    force_split: str | None = None,
    afds_kind: str | None = None,
    max_samples: int | None = None,
) -> LoadedDataset:
    """Load ``.jsonl``, ``.npz``, and ``AFDSHD01`` (``.afds``) shards with typed ``SkipReason`` logging."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"data directory not found: {data_dir}")

    skips: dict[str, int] = {r.value: 0 for r in SkipReason}
    coverage: dict[str, int] = {k: 0 for k in DEFAULT_VALID_MASK_BITS}
    warnings: list[str] = []
    bit_map = dict(DEFAULT_VALID_MASK_BITS)
    shard_paths: list[Path] = []
    shards_missing = 0

    for part in sorted(data_dir.rglob("*.part")):
        skips[SkipReason.PARTIAL_SHARD_IGNORED.value] += 1
        warnings.append(f"ignored incomplete .part shard: {part.name}")

    manifest_path = data_dir / "corpus_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"corrupt corpus_manifest.json at {manifest_path}: {exc}") from exc
        if not isinstance(manifest, dict):
            raise ValueError(f"corpus_manifest.json must be a JSON object: {manifest_path}")
        if isinstance(manifest.get("valid_mask_bits"), dict):
            for k, v in manifest["valid_mask_bits"].items():
                if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool):
                    bit_map[k.lower()] = v
        entries = manifest.get("shards", [])
        if not isinstance(entries, list):
            raise ValueError("corpus_manifest.json 'shards' must be a list")
        for entry in entries:
            rel = (
                (entry.get("path") or entry.get("file") or entry.get("rel_path"))
                if isinstance(entry, dict)
                else entry
            )
            if not isinstance(rel, str):
                skips[SkipReason.INVALID_SCHEMA.value] += 1
                continue
            sp = (data_dir / rel).resolve()
            if not sp.is_relative_to(data_dir.resolve()):
                skips[SkipReason.INVALID_SCHEMA.value] += 1
                warnings.append(f"rejected manifest shard escaping data_dir: {rel}")
                continue
            if sp.name.endswith(".part"):
                skips[SkipReason.PARTIAL_SHARD_IGNORED.value] += 1
                continue
            if not sp.is_file():
                skips[SkipReason.MISSING_SHARD.value] += 1
                shards_missing += 1
                warnings.append(f"skipped missing shard listed in manifest: {rel}")
                continue
            shard_paths.append(sp)
    else:
        shard_paths = sorted(
            p for p in data_dir.rglob("*")
            if p.is_file() and p.suffix in (".jsonl", ".npz", ".afds")
        )

    train: list[AfSample] = []
    val: list[AfSample] = []
    shards_read = 0
    checked = 0

    def ingest(rec: Any, *, rec_bit_map: Mapping[str, int] | None = None) -> None:
        nonlocal checked
        if isinstance(rec, dict) and isinstance(rec.get("obs"), dict):
            checked += 1
        res = _parse_record(
            rec, profile, family, rec_bit_map if rec_bit_map is not None else bit_map,
            allow_holdout=allow_holdout,
        )
        if isinstance(res, SkipReason):
            skips[res.value] += 1
            return
        for name, bit in DEFAULT_VALID_MASK_BITS.items():
            if int(res.valid_mask) & bit:
                coverage[name] += 1
        target_split = force_split or res.split
        if target_split == "val":
            val.append(res)
        else:
            train.append(res)

    want_afds_kind = afds_kind or default_afds_kind_for_family(family, profile)
    for sp in shard_paths:
        if max_samples is not None and (len(train) + len(val)) >= max_samples:
            break
        if sp.suffix == ".afds":
            if not allow_holdout:
                assert_not_holdout_path(sp)
            try:
                rem = None if max_samples is None else max(0, max_samples - (len(train) + len(val)))
                recs, matched = _iter_afds_records(
                    sp, profile, family, want_kind=want_afds_kind,
                    allow_holdout=allow_holdout, max_records=rem,
                )
            except OracleLeakageError:
                raise
            except ImportError:
                skips[SkipReason.CORRUPT_SHARD.value] += 1
                warnings.append(f"skipped .afds shard {sp.name}: optional dependency 'numpy' not installed")
                continue
            except (OSError, ValueError, KeyError, struct.error, json.JSONDecodeError) as exc:
                skips[SkipReason.CORRUPT_SHARD.value] += 1
                warnings.append(f"skipped corrupt .afds shard {sp.name}: {exc}")
                continue
            if not matched:
                continue
            shards_read += 1
            for rec in recs:
                ingest(rec, rec_bit_map=DEFAULT_VALID_MASK_BITS)
            continue

        if sp.suffix == ".npz":
            try:
                recs = _iter_npz_records(sp)
            except ImportError:
                skips[SkipReason.CORRUPT_SHARD.value] += 1
                warnings.append(f"skipped .npz shard {sp.name}: optional dependency 'numpy' not installed")
                continue
            except Exception as exc:  # noqa: BLE001 - untrusted shard boundary
                skips[SkipReason.CORRUPT_SHARD.value] += 1
                warnings.append(f"skipped corrupt .npz shard {sp.name}: {exc}")
                continue
            shards_read += 1
            for rec in recs:
                ingest(rec)
            continue

        try:
            raw_bytes = sp.read_bytes()
        except OSError as exc:
            skips[SkipReason.CORRUPT_SHARD.value] += 1
            warnings.append(f"skipped unreadable shard {sp.name}: {exc}")
            continue
        shards_read += 1
        for raw_line in raw_bytes.splitlines():
            if not raw_line.strip():
                continue
            try:
                line = raw_line.decode("utf-8")
            except UnicodeDecodeError:
                skips[SkipReason.CORRUPT_JSON.value] += 1
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                skips[SkipReason.CORRUPT_JSON.value] += 1
                continue
            ingest(rec)

    if strict:
        bad = {k: v for k, v in skips.items() if v > 0 and k != SkipReason.SPLIT_FILTERED.value}
        if bad:
            raise ValueError(f"--strict rejected skipped records/shards: {bad}")

    return LoadedDataset(
        train=train,
        val=val,
        skip_counts=skips,
        valid_mask_coverage=coverage,
        shards_read=shards_read,
        shards_missing=shards_missing,
        obs_leakage_checked=checked,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Native AFDSHD01 streaming & physics-informed residual feature extraction
# ---------------------------------------------------------------------------

# 33-node symmetric non-uniform defocus grid (um) for amplitude-marginalized
# dual-band Lorentzian DfD profile likelihood (dense near 0, wide to +-1200 um).
DFD_LORENTZ_GRID_UM: tuple[float, ...] = (
    -1200.0, -900.0, -680.0, -520.0, -400.0, -310.0, -240.0, -185.0,
    -140.0, -105.0, -75.0, -52.0, -34.0, -20.0, -10.0, -4.0, 0.0,
    4.0, 10.0, 20.0, 34.0, 52.0, 75.0, 105.0, 140.0, 185.0,
    240.0, 310.0, 400.0, 520.0, 680.0, 900.0, 1200.0,
)
SCENE_DEFAULT_PRIOR_DEPTH_M = 2.0


def import_af_dataset() -> Any:
    """Lazily import ``af/data/python/af_dataset.py`` (requires ``numpy`` only)."""
    py_dir = str(REPO_ROOT / "af" / "data" / "python")
    if py_dir not in sys.path:
        sys.path.insert(0, py_dir)
    import af_dataset  # type: ignore[import-not-found]
    return af_dataset


def assert_not_holdout_path(path: str | Path, *, split: str | None = None) -> None:
    """Fail closed if a split name or raw/resolved path touches sealed holdout."""
    if split is not None:
        low = split.strip().lower()
        if low in HOLDOUT_SPLIT_NAMES or "holdout" in low:
            raise OracleLeakageError(f"refusing to access sealed split {split!r}")
    p = Path(path)
    for part in (*p.parts, *p.resolve(strict=False).parts):
        lp = part.lower()
        if lp in HOLDOUT_SPLIT_NAMES or "holdout" in lp:
            raise OracleLeakageError(f"refusing to access sealed holdout path: {path}")


def default_afds_kind_for_family(family: ModelFamily, profile: CameraProfile) -> str:
    """Map a canonical ``ModelFamily`` to its default ``AFDSHD01`` shard kind."""
    if family == ModelFamily.SPLIT_PUPIL:
        return "split_pupil"
    if family == ModelFamily.DEFOCUS:
        return "defocus3"
    if family == ModelFamily.SCENE:
        return "scenenet"
    return "split_pupil" if profile.has_phase else "defocus3"


def has_afds_shards(data_dir: Path) -> bool:
    """Return True if ``data_dir`` contains an ``AFDSHD01`` manifest or ``.afds`` shard."""
    if not data_dir.is_dir():
        return False
    mp = data_dir / "corpus_manifest.json"
    if mp.is_file():
        try:
            doc = json.loads(mp.read_text("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return False
        if isinstance(doc, dict):
            if doc.get("schema") == "af_data_corpus_manifest_v1":
                return True
            for e in doc.get("shards", ()) if isinstance(doc.get("shards"), list) else ():
                rel = (e.get("rel_path") or e.get("path") or e.get("file")) if isinstance(e, dict) else e
                if isinstance(rel, str) and rel.endswith(".afds"):
                    return True
            return False
    return next(data_dir.rglob("*.afds"), None) is not None


def _iter_afds_records(
    shard_path: Path,
    profile: CameraProfile,
    family: ModelFamily,
    *,
    want_kind: str,
    allow_holdout: bool,
    max_records: int | None,
) -> tuple[list[dict[str, Any]], bool]:
    """Adapt one ``AFDSHD01`` shard into canonical ``_parse_record`` dicts for ``load_shards``."""
    import numpy as np
    ad = import_af_dataset()
    reader = ad.AfShardReader(shard_path)
    try:
        sp_name = str(reader.split).strip().lower()
        if not allow_holdout:
            assert_not_holdout_path(shard_path, split=sp_name)
        for obs_name in reader.header.get("obs_tensors", {}):
            low = obs_name.lower()
            if any(tok in low for tok in ad.FORBIDDEN_OBS_TOKENS):
                raise OracleLeakageError(f"forbidden obs tensor {obs_name!r} in {shard_path}")
        kind = str(reader.header.get("kind", ""))
        if kind != want_kind:
            return [], False
        cam_id = str(reader.header.get("camera_id", profile.camera_id))
        vm = np.array(reader.tensor("meta", "valid_mask"), copy=True)
        dk = np.array(reader.tensor("meta", "depth_kind"), copy=True)
        sh = np.array(reader.tensor("meta", "sample_hash"), copy=True)
        gh = np.array(reader.tensor("meta", "group_hash"), copy=True)
        n = int(vm.shape[0])
        if max_records is not None:
            n = min(n, max_records)
        if n <= 0:
            return [], True

        recs: list[dict[str, Any]] = []
        if kind == "split_pupil":
            sc = np.array(reader.tensor("obs", "scalar")[:n], copy=True)
            ls = np.array(reader.tensor("obs", "left_sum")[:n], copy=True)
            rs = np.array(reader.tensor("obs", "right_sum")[:n], copy=True)
            sm = np.array(reader.tensor("obs", "strip_meta")[:n], copy=True)
            cd = np.array(reader.tensor("obs", "cdaf")[:n], copy=True)
            gt = np.array(reader.tensor("gt", "target")[:n], copy=True)
            for i in range(n):
                vmi = int(vm[i])
                if not (vmi & int(ad.ValidMask.DEFOCUS_TARGET)):
                    continue
                has_ph = bool(vmi & int(ad.ValidMask.PHASE_STRIPS))
                stk = max(float(sm[i, 10]), 1.0)
                clip_v = max(float(sm[i, 1]), 1.0)
                inv = 1.0 / (stk * clip_v)
                cmask = int(ValidMask.DEFOCUS)
                if has_ph:
                    cmask |= int(ValidMask.PHASE_OBS)
                if vmi & int(ad.ValidMask.METRIC_DEPTH):
                    cmask |= int(ValidMask.DEPTH_METRIC)
                obs: dict[str, Any] = {
                    "ev": float(sc[i, 0]),
                    "iso": float(2.0 ** max(-4.0, min(20.0, float(sc[i, 1])))),
                    "exposure_us": float(sc[i, 2]),
                    "aperture_f": float(sc[i, 5]),
                    "commanded_step": float(sc[i, 8]),
                    "motor_dir": float(sc[i, 9]),
                    "roi_norm": [float(sc[i, 10]), float(sc[i, 11])],
                    "gyro_rad_s": float(math.hypot(float(sc[i, 12]), float(sc[i, 13]))),
                    "coadded_frames": float(sc[i, 16]),
                }
                if has_ph:
                    obs["phase_l"] = (ls[i].astype(np.float32).mean(axis=0) * inv).tolist()
                    obs["phase_r"] = (rs[i].astype(np.float32).mean(axis=0) * inv).tolist()
                if family == ModelFamily.MOE:
                    obs["lv_luma"] = [[float(cd[i, 2])] * 4 for _ in range(4)]
                    obs["cdaf_fv_hi"] = float(cd[i, 0])
                    obs["cdaf_fv_lo"] = float(cd[i, 1])
                    obs["cdaf_luma"] = float(cd[i, 2])
                    obs["cdaf_noise_floor"] = float(cd[i, 3])
                gt_d: dict[str, Any] = {"defocus_um": float(gt[i, 1])}
                if cmask & int(ValidMask.DEPTH_METRIC):
                    gt_d["depth_m"] = float(gt[i, 3])
                recs.append({
                    "sample_id": str(int(sh[i])), "split": sp_name, "camera_id": cam_id,
                    "valid_mask": cmask, "depth_kind": int(dk[i]), "group_hash": int(gh[i]),
                    "obs": obs, "gt": gt_d,
                })
        elif kind in ("defocus2", "defocus3"):
            sc = np.array(reader.tensor("obs", "scalar_seq")[:n], copy=True)
            cd = np.array(reader.tensor("obs", "cdaf_seq")[:n], copy=True)
            lu = np.array(reader.tensor("obs", "roi_luma_seq")[:n], copy=True)
            gt = np.array(reader.tensor("gt", "target")[:n], copy=True)
            for i in range(n):
                vmi = int(vm[i])
                if not (vmi & int(ad.ValidMask.DEFOCUS_TARGET)):
                    continue
                cmask = int(ValidMask.DEFOCUS | ValidMask.DFD_PAIR)
                if vmi & int(ad.ValidMask.METRIC_DEPTH):
                    cmask |= int(ValidMask.DEPTH_METRIC)
                frames = [(lu[i, t, ::4, ::6].astype(np.float32) / 255.0).tolist() for t in range(lu.shape[1])]
                obs = {
                    "lv_frames": frames,
                    "cdaf_fv_hi": float(cd[i, -1, 0]),
                    "cdaf_fv_lo": float(cd[i, -1, 1]),
                    "cdaf_luma": float(cd[i, -1, 2]),
                    "cdaf_noise_floor": float(cd[i, -1, 3]),
                    "delta_step": float(sc[i, -1, 8] - sc[i, 0, 8]),
                    "ev": float(sc[i, -1, 0]),
                    "iso": float(2.0 ** max(-4.0, min(20.0, float(sc[i, -1, 1])))),
                    "exposure_us": float(sc[i, -1, 2]),
                    "aperture_f": float(sc[i, -1, 5]),
                    "commanded_step": float(sc[i, -1, 8]),
                    "motor_dir": float(sc[i, -1, 9]),
                    "roi_norm": [float(sc[i, -1, 10]), float(sc[i, -1, 11])],
                    "gyro_rad_s": float(math.hypot(float(sc[i, -1, 12]), float(sc[i, -1, 13]))),
                    "coadded_frames": float(sc[i, -1, 16]),
                }
                gt_d = {"defocus_um": float(gt[i, 1])}
                if cmask & int(ValidMask.DEPTH_METRIC):
                    gt_d["depth_m"] = float(gt[i, 3])
                recs.append({
                    "sample_id": str(int(sh[i])), "split": sp_name, "camera_id": cam_id,
                    "valid_mask": cmask, "depth_kind": int(dk[i]), "group_hash": int(gh[i]),
                    "obs": obs, "gt": gt_d,
                })
        elif kind == "scenenet":
            sc = np.array(reader.tensor("obs", "scalar")[:n], copy=True)
            ycc = np.array(reader.tensor("obs", "ycc_128x96")[:n], copy=True)
            rt = np.array(reader.tensor("gt", "roi_target")[:n], copy=True)
            for i in range(n):
                vmi = int(vm[i])
                if not (vmi & int(ad.ValidMask.DEFOCUS_TARGET)):
                    continue
                cmask = int(ValidMask.DEFOCUS)
                if vmi & int(ad.ValidMask.METRIC_DEPTH):
                    cmask |= int(ValidMask.DEPTH_METRIC)
                obs = {
                    "lv_luma": (ycc[i, 0, ::12, ::16].astype(np.float32) / 255.0).tolist(),
                    "ev": float(sc[i, 0]),
                    "iso": float(2.0 ** max(-4.0, min(20.0, float(sc[i, 1])))),
                    "exposure_us": float(sc[i, 2]) * 1000.0,
                    "aperture_f": float(sc[i, 3]),
                    "commanded_step": float(sc[i, 6]),
                    "motor_dir": float(sc[i, 7]),
                    "roi_norm": [float(sc[i, 8]), float(sc[i, 9])],
                    "gyro_rad_s": float(math.hypot(float(sc[i, 10]), float(sc[i, 11]))),
                    "coadded_frames": 1.0,
                }
                gt_d = {"defocus_um": float(rt[i, 3]) * float(profile.lens.um_per_step)}
                if cmask & int(ValidMask.DEPTH_METRIC):
                    gt_d["depth_m"] = float(rt[i, 0])
                recs.append({
                    "sample_id": str(int(sh[i])), "split": sp_name, "camera_id": cam_id,
                    "valid_mask": cmask, "depth_kind": int(dk[i]), "group_hash": int(gh[i]),
                    "obs": obs, "gt": gt_d,
                })
        return recs, True
    finally:
        reader.close()


def _scale_afds_scalar26(np: Any, s: Any, *, phase_ok: bool) -> Any:
    """Normalize ``AFDSHD01`` ``scalar[0..26]``; drops phase cols when ``not phase_ok``."""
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
    return out[..., list(AFDS_NON_PHASE_SCALAR_COLS)]


def nominal_opt_rel_um_np(
    np: Any,
    cmd_rel_p: Any,
    motor_dir: Any,
    *,
    um_per_step: float,
    backlash_steps: float,
) -> Any:
    """Nominal optical extension (um) from causal ``(cmd, dir)`` + public profile lash.

    Matches ``MotorDir::Near (+1) -> cmd``, ``MotorDir::Far (-1) -> cmd + lash``,
    and applies exact leadscrew deadband ``clip(opt_{t-1}, cmd_t, cmd_t + lash)``
    across ``[N, T]`` sequences (never reads per-sample plant tolerance).
    """
    cmd = cmd_rel_p.astype(np.float32, copy=False)
    mdir = motor_dir.astype(np.float32, copy=False)
    lash = max(0.0, float(backlash_steps))
    if cmd.ndim == 1:
        opt = cmd + np.where(mdir < 0.0, lash, 0.0).astype(np.float32)
        return opt * np.float32(um_per_step)
    out = np.empty_like(cmd, dtype=np.float32)
    out[:, 0] = cmd[:, 0] + np.where(mdir[:, 0] < 0.0, lash, 0.0).astype(np.float32)
    for t in range(1, cmd.shape[1]):
        out[:, t] = np.clip(out[:, t - 1], cmd[:, t], cmd[:, t] + lash)
    return out * np.float32(um_per_step)


def _edge_grad_lap_sq_np(np: Any, img: Any) -> tuple[Any, Any, Any, Any]:
    """Edge-padded (zero wraparound) ``(gx2, gy2, g2, lap2)`` over last two axes."""
    pad_w = [(0, 0)] * (img.ndim - 2) + [(1, 1), (1, 1)]
    p = np.pad(img, pad_w, mode="edge")
    gx = 0.5 * (p[..., 1:-1, 2:] - p[..., 1:-1, :-2])
    gy = 0.5 * (p[..., 2:, 1:-1] - p[..., :-2, 1:-1])
    lap = p[..., :-2, 1:-1] + p[..., 2:, 1:-1] + p[..., 1:-1, :-2] + p[..., 1:-1, 2:] - 4.0 * img
    gx2 = gx * gx
    gy2 = gy * gy
    return gx2, gy2, gx2 + gy2, lap * lap


def _row_zncc_curve_np(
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
    """Per-row zero-mean, clip-masked, noise-regularized ZNCC (``L[x-dl]`` vs ``R[x+dr]``).

    Positive lag ``d`` means ``R`` is shifted right of ``L`` (``R[x+d] ~ L[x]``),
    matching ``sim/camera/src/stats2d.rs`` and ``af/core/src/frontier.rs``.
    """
    n, _, width = left.shape
    use_sym = sym_pad is not None and width >= 2 * sym_pad + 8 and max_lag <= 2 * sym_pad
    out = np.zeros((n, 2 * max_lag + 1), dtype=np.float32)
    for li, d in enumerate(range(-max_lag, max_lag + 1)):
        if use_sym and sym_pad is not None:
            dl = d // 2
            dr = d - dl
            zw = width - 2 * sym_pad
            ls, rs = sym_pad - dl, sym_pad + dr
            a, b = left[:, :, ls : ls + zw], right[:, :, rs : rs + zw]
            w = vl[:, :, ls : ls + zw] * vr[:, :, rs : rs + zw]
        else:
            if d >= 0:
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
        ws = w.sum(axis=2, keepdims=True)
        inv = 1.0 / np.maximum(ws, 1.0)
        am = (a - (a * w).sum(axis=2, keepdims=True) * inv) * w
        bm = (b - (b * w).sum(axis=2, keepdims=True) * inv) * w
        num = (am * bm).sum(axis=(1, 2))
        den_l = (am * am).sum(axis=(1, 2))
        den_r = (bm * bm).sum(axis=(1, 2))
        dof = np.maximum(ws.sum(axis=(1, 2)) - (ws[:, :, 0] > 0.5).sum(axis=1), 1.0)
        reg = 0.5 * dof * var_n
        denom = np.sqrt(np.maximum((den_l + reg) * (den_r + reg), 1e-20))
        out[:, li] = np.clip(num / denom, -1.0, 1.0)
    return out


def _analyze_corr_curve_np(
    np: Any,
    curve: Any,
    *,
    lag_step_px: float,
    k_pd: Any,
    defocus_scale_um: float,
    valid_mask: Any | None = None,
) -> dict[str, Any]:
    """Sub-pixel parabolic peak, curvature, PKR, periodicity, and soft-argmax cues."""
    n, n_lags = curve.shape
    center = (n_lags - 1) // 2
    ar = np.arange(n)
    vm = np.ones_like(curve, dtype=bool) if valid_mask is None else (valid_mask > 0.5)
    any_v = vm.any(axis=1)
    c_hi = np.where(vm, curve, -1e9)
    c_lo = np.where(vm, curve, 1e9)
    pk_i = np.argmax(c_hi, axis=1)
    y0 = np.where(any_v, curve[ar, pk_i], 0.0).astype(np.float32)
    min_y = np.where(any_v, c_lo.min(axis=1), 0.0).astype(np.float32)
    im = np.maximum(pk_i - 1, 0)
    ip = np.minimum(pk_i + 1, n_lags - 1)
    at_edge = (pk_i == 0) | (pk_i == n_lags - 1) | (~vm[ar, im]) | (~vm[ar, ip])
    ym = curve[ar, im]
    yp = curve[ar, ip]
    denom = ym - 2.0 * y0 + yp
    ok_par = any_v & (~at_edge) & (denom < -1e-6)
    sub = np.where(ok_par, np.clip(0.5 * (ym - yp) / np.where(ok_par, denom, -1.0), -0.5, 0.5), 0.0)
    curv = np.where(ok_par, np.maximum(-denom, 0.0), 0.0).astype(np.float32)
    disp_px = np.where(any_v, (pk_i.astype(np.float32) - float(center) + sub) * float(lag_step_px), 0.0)
    mu_um = (disp_px * k_pd).astype(np.float32)

    idx_grid = np.arange(n_lags)[None, :]
    sup = np.where((np.abs(idx_grid - pk_i[:, None]) <= 2) | (~vm), -1e9, curve)
    pk2_i = np.argmax(sup, axis=1)
    pk2_raw = sup[ar, pk2_i]
    has_pk2 = pk2_raw > -1e8
    pk2_val = np.where(has_pk2, pk2_raw, min_y).astype(np.float32)
    pk2_mu_um = np.where(
        has_pk2, (pk2_i.astype(np.float32) - float(center)) * float(lag_step_px) * k_pd, mu_um
    ).astype(np.float32)
    span = np.maximum(y0 - min_y, 0.25)
    pkr = np.where(any_v, np.clip((y0 - pk2_val) / span, 0.0, 1.0), 0.0).astype(np.float32)
    pk2_ratio = np.clip(np.maximum(pk2_val, 0.0) / np.maximum(y0, 0.05), 0.0, 1.0).astype(np.float32)

    if n_lags >= 3:
        mid = curve[:, 1:-1]
        thr = (min_y + 0.35 * np.maximum(y0 - min_y, 0.15))[:, None]
        is_loc = (
            vm[:, 1:-1]
            & (mid >= curve[:, :-2])
            & (mid >= curve[:, 2:])
            & ((mid > curve[:, :-2]) | (mid > curve[:, 2:]))
            & (mid > thr)
        )
        n_peaks = is_loc.sum(axis=1).astype(np.float32)
    else:
        n_peaks = np.zeros((n,), dtype=np.float32)

    # Soft-argmax summary (beta = 10 on ZNCC in [-1, 1]).
    logits = np.where(vm, 10.0 * (curve - y0[:, None]), -1e9)
    ex = np.exp(np.clip(logits, -60.0, 0.0)) * vm.astype(np.float32)
    probs = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
    lags_px = (np.arange(n_lags, dtype=np.float32) - float(center)) * float(lag_step_px)
    soft_px = (probs * lags_px[None, :]).sum(axis=1)
    soft_var = np.maximum((probs * (lags_px[None, :] - soft_px[:, None]) ** 2).sum(axis=1), 0.0)
    soft_mu_um = (soft_px * k_pd).astype(np.float32)
    soft_std_um = (np.sqrt(soft_var) * k_pd).astype(np.float32)

    cues = np.stack([
        np.clip(mu_um / defocus_scale_um, -12.0, 12.0),
        np.clip(y0, -1.0, 1.0),
        np.clip(pk2_val, -1.0, 1.0),
        np.clip(pk2_mu_um / defocus_scale_um, -12.0, 12.0),
        pkr,
        pk2_ratio,
        np.clip(n_peaks / 8.0, 0.0, 2.0),
        np.clip(curv, 0.0, 4.0),
        at_edge.astype(np.float32),
        np.clip(soft_mu_um / defocus_scale_um, -12.0, 12.0),
        np.log1p(np.maximum(soft_std_um, 0.0)) / 6.0,
        np.clip(sub, -0.5, 0.5),
    ], axis=1).astype(np.float32)
    return {
        "mu_um": mu_um, "disp_px": disp_px, "pk_val": y0, "pkr": pkr,
        "curv": curv, "at_edge": at_edge, "soft_std_um": soft_std_um,
        "n_peaks": n_peaks, "cues": cues,
    }


def compute_multiscale_zncc_np(
    np: Any,
    left_sum: Any,
    right_sum: Any,
    left_clip: Any,
    right_clip: Any,
    strip_meta: Any,
    *,
    fallback_k_pd: Any,
    defocus_scale_um: float,
    include_spatial: bool = False,
) -> dict[str, Any]:
    """Multi-scale (B=1,2,4,8) per-row ZNCC cost volume, sub-tile cues, and anchor."""
    ls_raw = np.nan_to_num(left_sum.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    rs_raw = np.nan_to_num(right_sum.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    n, n_rows, width = ls_raw.shape
    sm = strip_meta.astype(np.int32, copy=False)
    fb = np.broadcast_to(np.asarray(fallback_k_pd, dtype=np.float32), (n,))
    k_pd = np.where(sm[:, 0] > 0, sm[:, 0].astype(np.float32) / 64.0, np.maximum(fb, 1.0))
    stack_n = np.maximum(sm[:, 10].astype(np.float32), 1.0)
    ls = ls_raw / stack_n[:, None, None]
    rs = rs_raw / stack_n[:, None, None]

    # Unpack little-endian u32 clip bitmasks [N, R, words] -> [N, R, W].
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
    geom_ok = (row_ok & ty_ok)[:, :, None] & col_ok[:, None, :]
    geom_f = geom_ok.astype(np.float32)
    vl = (1.0 - lc_bits) * geom_f
    vr = (1.0 - rc_bits) * geom_f

    # Robust obs-only white-noise variance estimate from 2nd horizontal difference.
    if width >= 5:
        d2_l = ls[:, :, 2:] - 2.0 * ls[:, :, 1:-1] + ls[:, :, :-2]
        d2_r = rs[:, :, 2:] - 2.0 * rs[:, :, 1:-1] + rs[:, :, :-2]
        v2 = (vl[:, :, 2:] * vl[:, :, 1:-1] * vl[:, :, :-2] * vr[:, :, 2:] * vr[:, :, 1:-1] * vr[:, :, :-2]) > 0.5
        d2_sq = 0.5 * (d2_l * d2_l + d2_r * d2_r)
        # Median of chi2(2)/2 = ln(2) ~= 0.6931; Var(d2) = 6 * var_n.
        d2_masked = np.where(v2, d2_sq, np.nan)
        any_v2 = v2.any(axis=(1, 2))
        med = np.zeros((n,), dtype=np.float32)
        if np.any(any_v2):
            med[any_v2] = np.nanmedian(d2_masked[any_v2], axis=(1, 2)).astype(np.float32)
        var_n = np.maximum(med / (6.0 * 0.6931472), 1e-10).astype(np.float32)
        gx = 0.5 * (ls[:, :, 2:] - ls[:, :, :-2])
        gx_cnt = np.maximum(v2.sum(axis=(1, 2)).astype(np.float32), 1.0)
        net_gx2 = np.maximum((gx * gx * v2).sum(axis=(1, 2)) - 0.5 * var_n * gx_cnt, 0.0)
    else:
        var_n = np.full((n,), 1e-6, dtype=np.float32)
        net_gx2 = np.zeros((n,), dtype=np.float32)

    def _box(arr: Any, mask: Any, bw: int) -> tuple[Any, Any]:
        if bw == 1:
            return arr, mask
        m = width // bw
        a = arr[:, :, : m * bw].reshape(n, n_rows, m, bw)
        mk = mask[:, :, : m * bw].reshape(n, n_rows, m, bw)
        ms = mk.sum(axis=3)
        return (a * mk).sum(axis=3) / np.maximum(ms, 1.0), (ms >= max(1, bw // 2)).astype(np.float32)

    # 4-scale cost volume: B=1 (+-24 px), B=2 (+-32 px), B=4 (+-48 px), B=8 (+-64 px).
    l1, vl1, r1, vr1 = ls, vl, rs, vr
    c1 = _row_zncc_curve_np(np, l1, r1, vl1, vr1, max_lag=24, var_n=var_n, sym_pad=12)
    l2, vl2 = _box(ls, vl, 2)
    r2, vr2 = _box(rs, vr, 2)
    c2 = _row_zncc_curve_np(np, l2, r2, vl2, vr2, max_lag=16, var_n=var_n * 0.5)
    l4, vl4 = _box(ls, vl, 4)
    r4, vr4 = _box(rs, vr, 4)
    c4 = _row_zncc_curve_np(np, l4, r4, vl4, vr4, max_lag=12, var_n=var_n * 0.25)
    l8, vl8 = _box(ls, vl, 8)
    r8, vr8 = _box(rs, vr, 8)
    c8 = _row_zncc_curve_np(np, l8, r8, vl8, vr8, max_lag=8, var_n=var_n * 0.125)

    a1 = _analyze_corr_curve_np(np, c1, lag_step_px=1.0, k_pd=k_pd, defocus_scale_um=defocus_scale_um)
    a2 = _analyze_corr_curve_np(np, c2, lag_step_px=2.0, k_pd=k_pd, defocus_scale_um=defocus_scale_um)
    a4 = _analyze_corr_curve_np(np, c4, lag_step_px=4.0, k_pd=k_pd, defocus_scale_um=defocus_scale_um)
    a8 = _analyze_corr_curve_np(np, c8, lag_step_px=8.0, k_pd=k_pd, defocus_scale_um=defocus_scale_um)

    # 3 horizontal & 3 vertical sub-tile B=2 ZNCC peaks (2-layer FG/BG disambiguation).
    sub_feats: list[Any] = []
    m2 = l2.shape[2]
    for tx in range(3):
        x0 = max(0, (tx * m2) // 3 - 4)
        x1 = min(m2, ((tx + 1) * m2) // 3 + 4)
        ct = _row_zncc_curve_np(np, l2[:, :, x0:x1], r2[:, :, x0:x1], vl2[:, :, x0:x1], vr2[:, :, x0:x1], max_lag=8, var_n=var_n * 0.5)
        at = _analyze_corr_curve_np(np, ct, lag_step_px=2.0, k_pd=k_pd, defocus_scale_um=defocus_scale_um)
        sub_feats.extend([np.clip(at["mu_um"] / defocus_scale_um, -10.0, 10.0), at["pk_val"], at["pkr"]])
    for ty_i in range(3):
        r0 = (ty_i * n_rows) // 3
        r1_i = max(r0 + 1, ((ty_i + 1) * n_rows) // 3)
        ct = _row_zncc_curve_np(np, l2[:, r0:r1_i, :], r2[:, r0:r1_i, :], vl2[:, r0:r1_i, :], vr2[:, r0:r1_i, :], max_lag=10, var_n=var_n * 0.5)
        at = _analyze_corr_curve_np(np, ct, lag_step_px=2.0, k_pd=k_pd, defocus_scale_um=defocus_scale_um)
        sub_feats.extend([np.clip(at["mu_um"] / defocus_scale_um, -10.0, 10.0), at["pk_val"], at["pkr"]])
    sub_arr = np.stack(sub_feats, axis=1).astype(np.float32)  # [N, 18]

    # Cramer-Rao lower bound + asymmetry floor for B=1 and multi-scale anchor.
    crb_px = np.where(net_gx2 > 1e-9, np.sqrt(2.0 * var_n / np.maximum(net_gx2, 1e-9)), 40.0)
    crb_px = np.minimum(crb_px, 40.0).astype(np.float32)

    def _scale_sig(an: Mapping[str, Any], bw: float) -> Any:
        mis = np.clip(1.0 - an["pk_val"], 0.0, 1.5)
        base_px = np.hypot(crb_px, 0.14 * bw + 0.06 * np.abs(an["disp_px"]) + 0.5 * bw * mis)
        sig = base_px * k_pd
        amb = np.where(an["pkr"] < 0.25, 1.0 + 3.0 * (0.25 - an["pkr"]), 1.0)
        sig = np.where(an["at_edge"], np.maximum(sig * 2.5, 250.0), sig * amb)
        return np.clip(sig, 4.0, 1500.0).astype(np.float32)

    sig1 = _scale_sig(a1, 1.0)
    sig2 = _scale_sig(a2, 2.0)
    sig4 = _scale_sig(a4, 4.0)
    sig8 = _scale_sig(a8, 8.0)

    # Classical multi-scale ZNCC anchor: fine B=1 when confident & interior,
    # otherwise highest-score interior coarse scale (B=2/4/8), else B=1 if any peak.
    ok1 = (a1["pk_val"] >= 0.25) & (~a1["at_edge"]) & (a1["pkr"] >= 0.15)
    sc_stack = np.stack([
        np.where(~an["at_edge"], np.maximum(an["pk_val"], 0.0) * (0.3 + an["pkr"]) * wt, -0.1)
        for an, wt in ((a1, 1.15), (a2, 1.05), (a4, 0.95), (a8, 0.85))
    ], axis=1)
    mu_stack = np.stack([a1["mu_um"], a2["mu_um"], a4["mu_um"], a8["mu_um"]], axis=1)
    sig_stack = np.stack([sig1, sig2, sig4, sig8], axis=1)
    bi = np.argmax(sc_stack, axis=1)
    ar = np.arange(n)
    best_sc = sc_stack[ar, bi]
    anc_mu = np.where(ok1, a1["mu_um"], np.where(best_sc > 0.08, mu_stack[ar, bi], 0.0)).astype(np.float32)
    anc_sig = np.where(ok1, sig1, np.where(best_sc > 0.08, sig_stack[ar, bi], 500.0)).astype(np.float32)
    anc_scale = np.where(ok1, 0.0, np.where(best_sc > 0.08, bi.astype(np.float32) / 3.0, -1.0)).astype(np.float32)

    g_cnt = np.maximum(geom_f.sum(axis=(1, 2)), 1.0)
    lc_frac = (lc_bits * geom_f).sum(axis=(1, 2)) / g_cnt
    rc_frac = (rc_bits * geom_f).sum(axis=(1, 2)) / g_cnt
    l_cnt = np.maximum(vl.sum(axis=(1, 2)), 1.0)
    r_cnt = np.maximum(vr.sum(axis=(1, 2)), 1.0)
    l_mean = (ls * vl).sum(axis=(1, 2)) / l_cnt
    r_mean = (rs * vr).sum(axis=(1, 2)) / r_cnt
    l_var = (((ls - l_mean[:, None, None]) ** 2) * vl).sum(axis=(1, 2)) / l_cnt
    r_var = (((rs - r_mean[:, None, None]) ** 2) * vr).sum(axis=(1, 2)) / r_cnt
    snr_l = np.log1p(np.maximum(l_var / var_n - 1.0, 0.0)) / 5.0
    snr_r = np.log1p(np.maximum(r_var / var_n - 1.0, 0.0)) / 5.0
    asym = (l_mean - r_mean) / (np.abs(l_mean) + np.abs(r_mean) + 1e-3)
    # Cross-scale agreement cues (fine vs coarse).
    stats = np.stack([
        lc_frac, rc_frac, asym, snr_l, snr_r,
        np.log1p(np.sqrt(np.maximum(l_var, 0.0))) / 10.0,
        np.log1p(np.sqrt(np.maximum(r_var, 0.0))) / 10.0,
        np.log1p(np.sqrt(var_n)) / 10.0,
        np.log1p(crb_px * k_pd) / 6.0,
        k_pd / 30.0,
        np.clip(anc_mu / defocus_scale_um, -12.0, 12.0),
        np.log1p(anc_sig) / 6.0,
        anc_scale,
        np.clip((a1["mu_um"] - a2["mu_um"]) / defocus_scale_um, -8.0, 8.0),
        np.clip((a2["mu_um"] - a4["mu_um"]) / defocus_scale_um, -8.0, 8.0),
        np.clip((a4["mu_um"] - a8["mu_um"]) / defocus_scale_um, -8.0, 8.0),
    ], axis=1).astype(np.float32)

    feat = np.concatenate([
        c1, c2, c4, c8,
        a1["cues"], a2["cues"], a4["cues"], a8["cues"],
        sub_arr, stats,
    ], axis=1).astype(np.float32)

    spatial = None
    if include_spatial:
        # Per-row zero-mean normalized by shared L/R std (preserves contrast asymmetry).
        wlr = vl + vr
        lm_r = (ls * vl).sum(axis=2, keepdims=True) / np.maximum(vl.sum(axis=2, keepdims=True), 1.0)
        rm_r = (rs * vr).sum(axis=2, keepdims=True) / np.maximum(vr.sum(axis=2, keepdims=True), 1.0)
        lc_r = (ls - lm_r) * vl
        rc_r = (rs - rm_r) * vr
        s_var = (lc_r * lc_r + rc_r * rc_r).sum(axis=2, keepdims=True) / np.maximum(wlr.sum(axis=2, keepdims=True), 1.0)
        s_std = np.sqrt(s_var + var_n[:, None, None] + 1e-6)
        ln = np.clip(lc_r / s_std, -6.0, 6.0)
        rn = np.clip(rc_r / s_std, -6.0, 6.0)
        cl_col = (lc_bits * geom_f).mean(axis=1, keepdims=True)
        cr_col = (rc_bits * geom_f).mean(axis=1, keepdims=True)
        # NWC [N, W, 2*R + 2] float16 (for R=9, W=116 -> [N, 116, 20]).
        spatial = np.transpose(np.concatenate([ln, rn, cl_col, cr_col], axis=1), (0, 2, 1)).astype(np.float16)

    return {
        "feat": feat,
        "k_pd": k_pd,
        "anchor_mu_um": anc_mu,
        "anchor_sig_um": anc_sig,
        "zncc_b1_mu_um": a1["mu_um"],
        "zncc_b1_sig_um": sig1,
        "spatial": spatial,
    }


def _lorentz_pair_solve_np(
    np: Any,
    z0: Any,
    z1: Any,
    f0: Any,
    f1: Any,
    sd0: Any,
    sd1: Any,
    w: Any,
    defocus_scale_um: float,
) -> Any:
    """Closed-form 2-frame Lorentzian (both roots + disc) & Gaussian log-ratio solve."""
    dz = z1 - z0
    mid = 0.5 * (z0 + z1)
    fp0 = np.maximum(f0, np.maximum(0.5 * sd0, 1e-9))
    fp1 = np.maximum(f1, np.maximum(0.5 * sd1, 1e-9))
    log_r = np.clip(np.log(fp1 / fp0), -6.0, 6.0)
    r = np.exp(log_r)
    valid_dz = np.abs(dz) >= 2.0
    valid_snr = (f0 > 1.5 * sd0) & (f1 > 1.5 * sd1)
    valid = valid_dz & valid_snr
    dz_safe = np.where(valid_dz, dz, 1.0)
    slope = np.where(valid_dz, log_r / dz_safe, 0.0)
    # Exact 2-frame Gaussian (log-parabola) solution: z* = mid + (w^2 / dz) * log(F1/F0).
    z_gauss = np.where(valid_dz, mid + (w * w) * slope, mid)
    # Exact 2-frame Lorentzian quadratic: (1-r) z^2 - 2(z0 - r z1) z + ... = 0.
    a = 1.0 - r
    hb = z0 - r * z1
    disc = r * dz * dz - a * a * w * w
    disc_norm = np.clip(disc / np.maximum(dz * dz + w * w, 1.0), -4.0, 4.0)
    near_eq = np.abs(a) < 1e-3
    a_safe = np.where(near_eq, 1.0, a)
    sq = np.sqrt(np.maximum(disc, 0.0))
    r_p = np.where(near_eq, mid, (hb + sq) / a_safe)
    r_m = np.where(near_eq, mid, (hb - sq) / a_safe)
    pick_p = np.abs(r_p - mid) <= np.abs(r_m - mid)
    z_near = np.where(valid, np.where(pick_p, r_p, r_m), 0.0)
    z_far = np.where(valid, np.where(pick_p, r_m, r_p), 0.0)
    z_gauss = np.where(valid, z_gauss, 0.0)
    # Propagated slope uncertainty (delta method on log(F1/F0)).
    sig_lr = np.sqrt((sd0 / fp0) ** 2 + (sd1 / fp1) ** 2)
    sig_z = np.where(valid, np.clip((w * w / np.abs(dz_safe)) * sig_lr, 4.0, 2000.0), 1000.0)
    return np.stack([
        log_r / 3.0,
        np.clip(slope * 100.0, -8.0, 8.0),
        np.clip(z_near / defocus_scale_um, -10.0, 10.0),
        np.clip(z_far / defocus_scale_um, -10.0, 10.0),
        np.clip(z_gauss / defocus_scale_um, -10.0, 10.0),
        disc_norm,
        (valid & (disc >= 0.0)).astype(np.float32),
        np.log1p(sig_z) / 6.0,
    ], axis=1).astype(np.float32)


def _lorentz_triple_solve_np(
    np: Any,
    z: Any,
    f: Any,
    sd: Any,
    defocus_scale_um: float,
) -> Any:
    """Exact 3-frame ``1/F`` Lorentzian & ``log F`` parabola vertex, curvature, width."""
    z0, z1, z2 = z[:, 0], z[:, 1], z[:, 2]
    fp = np.maximum(f, np.maximum(0.5 * sd, 1e-9))
    d01, d12, d02 = z1 - z0, z2 - z1, z2 - z0
    ok_z = (np.abs(d01) >= 2.0) & (np.abs(d12) >= 2.0) & (np.abs(d02) >= 2.0)
    ok_s = (f[:, 0] > 1.5 * sd[:, 0]) & (f[:, 1] > 1.5 * sd[:, 1]) & (f[:, 2] > 1.5 * sd[:, 2])
    ok = ok_z & ok_s
    s01 = np.where(ok_z, d01, 1.0)
    s12 = np.where(ok_z, d12, 1.0)
    s02 = np.where(ok_z, d02, 1.0)

    # Normalize F by max so 1/F is O(1) and well-conditioned.
    fmax = np.maximum(fp.max(axis=1, keepdims=True), 1e-9)
    u = fmax / fp
    m01 = (u[:, 1] - u[:, 0]) / s01
    m12 = (u[:, 2] - u[:, 1]) / s12
    a_inv = (m12 - m01) / s02
    b_inv = m01 - a_inv * (z0 + z1)
    c_inv = u[:, 0] - a_inv * z0 * z0 - b_inv * z0
    ok_inv = ok & (a_inv > 1e-7)
    ai_s = np.where(ok_inv, a_inv, 1.0)
    v_inv = np.where(ok_inv, -0.5 * b_inv / ai_s, 0.0)
    u_min = c_inv - 0.25 * b_inv * b_inv / ai_s
    w_hat = np.where(ok_inv & (u_min > 0.0), np.sqrt(np.maximum(u_min, 0.0) / ai_s), 0.0)

    lf = np.log(fp / fmax)
    lm01 = (lf[:, 1] - lf[:, 0]) / s01
    lm12 = (lf[:, 2] - lf[:, 1]) / s12
    a_log = (lm12 - lm01) / s02
    b_log = lm01 - a_log * (z0 + z1)
    ok_log = ok & (a_log < -1e-7)
    al_s = np.where(ok_log, a_log, -1.0)
    v_log = np.where(ok_log, -0.5 * b_log / al_s, 0.0)

    # Bracketed peak indicator after sorting the 3 poses by z.
    order = np.argsort(z, axis=1)
    fs = np.take_along_axis(f, order, axis=1)
    bracket = (ok_z & (fs[:, 1] > fs[:, 0]) & (fs[:, 1] > fs[:, 2])).astype(np.float32)
    return np.stack([
        np.clip(v_inv / defocus_scale_um, -10.0, 10.0),
        np.clip(np.arcsinh(a_inv * 1e4), -8.0, 8.0),
        np.log1p(np.clip(w_hat, 0.0, 2000.0)) / 6.0,
        ok_inv.astype(np.float32),
        np.clip(v_log / defocus_scale_um, -10.0, 10.0),
        np.clip(np.arcsinh(-a_log * 1e4), -8.0, 8.0),
        ok_log.astype(np.float32),
        bracket,
    ], axis=1).astype(np.float32)


def solve_lorentzian_dfd_np(
    np: Any,
    z_rel_um: Any,
    net_hi: Any,
    sd_hi: Any,
    net_lo: Any,
    sd_lo: Any,
    w_hi_um: Any,
    w_lo_um: Any,
    *,
    defocus_scale_um: float,
) -> dict[str, Any]:
    """Closed-form 2/3-frame Lorentzian DfD pre-solve + dual-band profile likelihood."""
    n, t_len = z_rel_um.shape
    z = z_rel_um.astype(np.float64)
    fh = net_hi.astype(np.float64)
    fl = net_lo.astype(np.float64)
    sh = np.maximum(np.hypot(sd_hi.astype(np.float64), 0.02 * np.abs(fh)), 1e-12)
    sl = np.maximum(np.hypot(sd_lo.astype(np.float64), 0.02 * np.abs(fl)), 1e-12)
    wh = np.maximum(w_hi_um.astype(np.float64), 8.0)
    wl = np.maximum(w_lo_um.astype(np.float64), 20.0)

    parts: list[Any] = []
    if t_len >= 2:
        parts.append(_lorentz_pair_solve_np(np, z[:, -2], z[:, -1], fh[:, -2], fh[:, -1], sh[:, -2], sh[:, -1], 0.5 * (wh[:, -2] + wh[:, -1]), defocus_scale_um))
        parts.append(_lorentz_pair_solve_np(np, z[:, -2], z[:, -1], fl[:, -2], fl[:, -1], sl[:, -2], sl[:, -1], 0.5 * (wl[:, -2] + wl[:, -1]), defocus_scale_um))
    if t_len >= 3:
        parts.append(_lorentz_pair_solve_np(np, z[:, 0], z[:, 1], fh[:, 0], fh[:, 1], sh[:, 0], sh[:, 1], 0.5 * (wh[:, 0] + wh[:, 1]), defocus_scale_um))
        parts.append(_lorentz_pair_solve_np(np, z[:, 0], z[:, 1], fl[:, 0], fl[:, 1], sl[:, 0], sl[:, 1], 0.5 * (wl[:, 0] + wl[:, 1]), defocus_scale_um))
        parts.append(_lorentz_pair_solve_np(np, z[:, 0], z[:, 2], fh[:, 0], fh[:, 2], sh[:, 0], sh[:, 2], 0.5 * (wh[:, 0] + wh[:, 2]), defocus_scale_um))
        parts.append(_lorentz_pair_solve_np(np, z[:, 0], z[:, 2], fl[:, 0], fl[:, 2], sl[:, 0], sl[:, 2], 0.5 * (wl[:, 0] + wl[:, 2]), defocus_scale_um))
        parts.append(_lorentz_triple_solve_np(np, z[:, :3], fh[:, :3], sh[:, :3], defocus_scale_um))
        parts.append(_lorentz_triple_solve_np(np, z[:, :3], fl[:, :3], sl[:, :3], defocus_scale_um))

    # 33-node amplitude-marginalized dual-band Lorentzian profile likelihood.
    grid = np.asarray(DFD_LORENTZ_GRID_UM, dtype=np.float64)  # [G]
    nu = 12.0

    def _band_ll(fv: Any, sd: Any, wv: Any) -> Any:
        # Scale by per-sample max sd to avoid float64 overflow in 1/sd^2.
        sc = np.maximum(sd.max(axis=1, keepdims=True), 1e-12)
        fn = fv / sc
        iv = 1.0 / np.maximum((sd / sc) ** 2, 1e-6)
        k = 1.0 / (1.0 + ((z[:, :, None] - grid[None, None, :]) / wv[:, :, None]) ** 2)
        num = (iv[:, :, None] * fn[:, :, None] * k).sum(axis=1)
        den = np.maximum((iv[:, :, None] * k * k).sum(axis=1), 1e-18)
        a_hat = np.maximum(num / den, 0.0)
        resid = fn[:, :, None] - a_hat[:, None, :] * k
        chi2 = (iv[:, :, None] * resid * resid).sum(axis=1)
        return -0.5 * (nu + 1.0) * np.log1p(chi2 / nu)

    ll = _band_ll(fh, sh, wh) + _band_ll(fl, sl, wl)
    ll_rel = ll - ll.max(axis=1, keepdims=True)
    # Weak wide prior (sigma = 900 um) prevents flat zero-SNR likelihoods drifting to edges.
    lp = ll_rel - 0.5 * (grid[None, :] / 900.0) ** 2
    lp = lp - lp.max(axis=1, keepdims=True)
    post = np.exp(np.clip(lp, -60.0, 0.0))
    post = post / np.maximum(post.sum(axis=1, keepdims=True), 1e-12)
    post_mu = (post * grid[None, :]).sum(axis=1)
    post_std = np.sqrt(np.maximum((post * (grid[None, :] - post_mu[:, None]) ** 2).sum(axis=1), 0.0) + 144.0)
    pk_i = np.argmax(lp, axis=1)
    map_mu = grid[pk_i]
    # Use posterior mean when informative (distinct poses & SNR > 2), else 0 with wide sigma.
    span_z = z.max(axis=1) - z.min(axis=1)
    max_snr = np.maximum((fh / sh).max(axis=1), (fl / sl).max(axis=1))
    info_ok = (span_z >= 4.0) & (max_snr > 2.0)
    anc_mu = np.where(info_ok, post_mu, 0.0).astype(np.float32)
    anc_sig = np.clip(np.where(info_ok, post_std, 500.0), 8.0, 1500.0).astype(np.float32)
    ll_span = np.clip(-ll_rel.min(axis=1) / 20.0, 0.0, 5.0)
    parts.append(np.clip(ll_rel / 10.0, -4.0, 0.0).astype(np.float32))
    parts.append(np.stack([
        np.clip(anc_mu / defocus_scale_um, -10.0, 10.0),
        np.clip(map_mu / defocus_scale_um, -10.0, 10.0),
        np.log1p(anc_sig) / 6.0,
        ll_span,
        info_ok.astype(np.float32),
        np.clip(span_z / defocus_scale_um, 0.0, 10.0),
    ], axis=1).astype(np.float32))
    return {
        "feat": np.concatenate(parts, axis=1).astype(np.float32),
        "anchor_mu_um": anc_mu,
        "anchor_sig_um": anc_sig,
        "map_mu_um": map_mu.astype(np.float32),
    }


def _cdaf_physics_cols_np(np: Any, cd: Any) -> dict[str, Any]:
    """Noise-floor-subtracted, exposure-normalized log-contrast CDAF features."""
    nf_hi = np.maximum(cd[..., 3], 0.0)
    nf_lo = np.where(cd[..., 8] > 0.0, cd[..., 8], nf_hi)
    sd_hi = np.maximum(cd[..., 9], 1e-9)
    sd_lo = np.maximum(cd[..., 10], 1e-9)
    net_hi = cd[..., 0] - nf_hi
    net_lo = cd[..., 1] - nf_lo
    net_hh = cd[..., 4] - nf_hi
    net_hv = cd[..., 5] - nf_hi
    net_lh = cd[..., 6] - nf_lo
    net_lv = cd[..., 7] - nf_lo
    luma = np.maximum(cd[..., 2], 1e-4)
    luma_sq = luma * luma
    log_hi = np.log(np.maximum(net_hi, np.maximum(0.5 * sd_hi, 1e-9)))
    log_lo = np.log(np.maximum(net_lo, np.maximum(0.5 * sd_lo, 1e-9)))
    log_hh = np.log(np.maximum(net_hh, np.maximum(0.5 * sd_hi, 1e-9)))
    log_hv = np.log(np.maximum(net_hv, np.maximum(0.5 * sd_hi, 1e-9)))
    log_lh = np.log(np.maximum(net_lh, np.maximum(0.5 * sd_lo, 1e-9)))
    log_lv = np.log(np.maximum(net_lv, np.maximum(0.5 * sd_lo, 1e-9)))
    log_luma = np.log(luma)
    cols = np.stack([
        log_hi / 10.0,
        log_lo / 10.0,
        np.clip((log_hi - log_lo) / 4.0, -4.0, 4.0),
        (log_hi - 2.0 * log_luma) / 10.0,
        (log_lo - 2.0 * log_luma) / 10.0,
        np.clip(np.arcsinh(net_hi / sd_hi) / 5.0, -4.0, 4.0),
        np.clip(np.arcsinh(net_lo / sd_lo) / 5.0, -4.0, 4.0),
        np.clip((log_hh - log_hv) / 4.0, -4.0, 4.0),
        np.clip((log_lh - log_lv) / 4.0, -4.0, 4.0),
        log_luma / 5.0,
        np.log(np.maximum(nf_hi, 1e-10)) / 10.0,
        np.log(np.maximum(sd_hi, 1e-10)) / 10.0,
        np.log(np.maximum(cd[..., 11], 1e-4)) / 5.0,
        np.clip(cd[..., 13], 0.0, 1.0),
    ], axis=-1).astype(np.float32)
    return {
        "cols": cols, "net_hi": net_hi / luma_sq, "net_lo": net_lo / luma_sq,
        "sd_hi": sd_hi / luma_sq, "sd_lo": sd_lo / luma_sq,
        "log_hi": log_hi, "log_lo": log_lo,
    }


def extract_afds_physics_batch(
    raw_obs: Mapping[str, Any],
    raw_gt: Mapping[str, Any] | None,
    raw_meta: Mapping[str, Any],
    *,
    profile: CameraProfile,
    kind: str,
    defocus_scale_um: float,
    include_spatial: bool = True,
    np: Any = None,
    feature_mode: FeatureMode | str = FeatureMode.PHYSICS,
    stack_k: int = 8,
    pair_mode: PairMode | str = PairMode.PRIOR_ONLY,
    anchor_mode: str = "legacy_2m",
) -> dict[str, Any] | None:
    """Extract physics-informed residual features, anchors, and spatial tensors.

    Strictly observation-only for ``x``, ``anchor_*``, ``nom_opt_um``, ``cond``,
    and ``img``. ``defocus2``/``defocus3`` and ``scenenet`` never access any
    phase tensor or phase scalar column (``AFDS_PHASE_SCALAR_COLS``).
    """
    fmode = FeatureMode(feature_mode)
    if fmode == FeatureMode.SPATIAL2D:
        if kind != "scenenet":
            raise ValueError(f"feature_mode='spatial2d' is only supported for kind='scenenet', got {kind!r}")
        from af_gate4 import extract_scenenet_spatial2d_batch
        return extract_scenenet_spatial2d_batch(
            raw_obs, raw_gt, raw_meta,
            profile=profile, defocus_scale_um=defocus_scale_um,
            include_spatial=include_spatial, anchor_mode=anchor_mode, np=np,
        )
    if kind == "policy":
        from af_gate4 import extract_policy_batch
        return extract_policy_batch(
            raw_obs, raw_gt, raw_meta,
            profile=profile, defocus_scale_um=defocus_scale_um,
            include_spatial=include_spatial, feature_mode=fmode, np=np,
        )
    if kind == "subject_occ" and fmode == FeatureMode.PHYSICS:
        raise ValueError("kind='subject_occ' requires an AFDSHD02 feature_mode (physics_v2_base or physics_v2)")
    if fmode != FeatureMode.PHYSICS and kind != "scenenet":
        return extract_afds_physics_v2_batch(
            raw_obs, raw_gt, raw_meta,
            profile=profile, kind=kind,
            defocus_scale_um=defocus_scale_um,
            include_spatial=include_spatial,
            feature_mode=fmode,
            stack_k=stack_k,
            pair_mode=pair_mode,
            np=np,
        )
    if np is None:
        import numpy as np  # type: ignore[no-redef]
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

    img_out = None
    extra: dict[str, Any] = {}

    if kind == "split_pupil":
        sc_raw = np.nan_to_num(np.asarray(raw_obs["scalar"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        sc = _scale_afds_scalar26(np, sc_raw, phase_ok=True)
        fb_kpd = np.where(sc_raw[:, 21] > 0.0, sc_raw[:, 21], max(float(profile.k_pd_um_per_px()), 1.0))
        zn = compute_multiscale_zncc_np(
            np,
            np.asarray(raw_obs["left_sum"]),
            np.asarray(raw_obs["right_sum"]),
            np.asarray(raw_obs["left_clip"]),
            np.asarray(raw_obs["right_clip"]),
            np.asarray(raw_obs["strip_meta"]),
            fallback_k_pd=fb_kpd,
            defocus_scale_um=defocus_scale_um,
            include_spatial=include_spatial,
        )
        taps = np.nan_to_num(np.asarray(raw_obs["zaf_taps49"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        zvm = np.asarray(raw_obs["zaf_valid_mask"], dtype=np.uint64)
        mask64 = zvm[:, 0] | (zvm[:, 1] << np.uint64(32))
        bits = ((mask64[:, None] >> np.arange(49, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.float32)
        taps_m = taps * bits
        lag_um = np.where(sc_raw[:, 21] > 0.0, sc_raw[:, 21], zn["k_pd"])
        at_zaf = _analyze_corr_curve_np(np, taps_m, lag_step_px=1.0, k_pd=lag_um, defocus_scale_um=defocus_scale_um, valid_mask=bits)
        valid_frac = bits.mean(axis=1, keepdims=True)

        zones = np.nan_to_num(np.asarray(raw_obs["zones"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        in_pd = zones[:, :, 0] > 0.5
        z_conf = np.where(in_pd, zones[:, :, 2], -1.0)
        bz = np.argmax(z_conf, axis=1)
        ar = np.arange(n)
        cls_mu = np.where(z_conf[ar, bz] > 0.0, zones[ar, bz, 1], 0.0).astype(np.float32)
        cls_sig = np.where(z_conf[ar, bz] > 0.0, np.maximum(zones[ar, bz, 5], 1.0), 500.0).astype(np.float32)
        # Nearest-plane (largest positive defocus) & precision-weighted zone summary.
        zw = np.where(in_pd & (zones[:, :, 2] > 0.1), zones[:, :, 2] / np.maximum(zones[:, :, 5], 5.0) ** 2, 0.0)
        zw_sum = zw.sum(axis=1)
        z_wmu = np.where(zw_sum > 0.0, (zw * zones[:, :, 1]).sum(axis=1) / np.maximum(zw_sum, 1e-12), 0.0)
        z_near = np.where(in_pd & (zones[:, :, 2] > 0.2), zones[:, :, 1], -1e9).max(axis=1)
        z_near = np.where(z_near > -1e8, z_near, cls_mu)
        z_s = np.stack([
            zones[:, :, 0],
            np.clip(zones[:, :, 1] / defocus_scale_um, -12.0, 12.0),
            np.clip(zones[:, :, 2], -1.0, 2.0),
            np.log1p(np.maximum(zones[:, :, 3], 0.0)) / 5.0,
            np.log1p(np.maximum(zones[:, :, 5], 0.0)) / 6.0,
            np.clip(zones[:, :, 6], 0.0, 5.0) / 5.0,
            np.clip(zones[:, :, 8], 0.0, 1.0),
            np.clip(zones[:, :, 9], 0.0, 1.0),
        ], axis=2).reshape(n, 72)

        cd_raw = np.nan_to_num(np.asarray(raw_obs["cdaf"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        cdp = _cdaf_physics_cols_np(np, cd_raw)
        cmd_um = sc_raw[:, 8] * np.float32(um_step)
        nom_opt_um = nominal_opt_rel_um_np(np, sc_raw[:, 8], sc_raw[:, 9], um_per_step=um_step, backlash_steps=lash)

        # Causal multi-frame phase-shifted propagation: def_now ~= def_prev - d_opt_nom.
        ps = np.nan_to_num(np.asarray(raw_obs["prev_scalar"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        prev_feats = []
        for pi, bit in ((0, int(ad.ValidMask.HAS_STEP_PREV1)), (1, int(ad.ValidMask.HAS_STEP_PREV2))):
            has_p = ((vm & np.uint32(bit)) != 0).astype(np.float32)
            dp_cmd = ps[:, pi, 0]
            prev_cmd = sc_raw[:, 8] - dp_cmd
            prev_opt = nominal_opt_rel_um_np(np, prev_cmd, ps[:, pi, 1], um_per_step=um_step, backlash_steps=lash)
            d_opt_um = nom_opt_um - prev_opt
            prop_um = np.where(has_p > 0.5, ps[:, pi, 2] - d_opt_um, 0.0)
            p_net_hi = np.maximum(ps[:, pi, 4] - np.maximum(ps[:, pi, 6], 0.0), 1e-9)
            p_net_lo = np.maximum(ps[:, pi, 5] - np.maximum(ps[:, pi, 6], 0.0), 1e-9)
            dl_hi = np.where(has_p > 0.5, np.clip((cdp["log_hi"] - np.log(p_net_hi)) / 4.0, -4.0, 4.0), 0.0)
            dl_lo = np.where(has_p > 0.5, np.clip((cdp["log_lo"] - np.log(p_net_lo)) / 4.0, -4.0, 4.0), 0.0)
            prev_feats.append(np.stack([
                has_p,
                np.clip(dp_cmd * um_step / defocus_scale_um, -10.0, 10.0),
                np.clip(d_opt_um / defocus_scale_um, -10.0, 10.0),
                ps[:, pi, 1],
                np.clip(prop_um / defocus_scale_um, -12.0, 12.0),
                np.clip(ps[:, pi, 3], 0.0, 1.0),
                dl_hi, dl_lo,
                np.log1p(np.maximum(ps[:, pi, 7], 0.0)) / 5.0,
                ps[:, pi, 9] / 8.0,
            ], axis=1))
        pt1 = np.nan_to_num(np.asarray(raw_obs["prev_taps49"], dtype=np.float32)[:, 0, :], nan=0.0, posinf=0.0, neginf=0.0)
        fl_mm = np.maximum(sc_raw[:, 7], 1.0)
        af_f = np.maximum(sc_raw[:, 5], 0.5)
        focus_diop = np.clip(nom_opt_um / (fl_mm * fl_mm), -2.0, 20.0)
        opt_cues = np.stack([
            np.clip(nom_opt_um / defocus_scale_um, -15.0, 15.0),
            np.clip((nom_opt_um + zn["anchor_mu_um"]) / defocus_scale_um, -15.0, 15.0),
            np.clip(cls_mu / defocus_scale_um, -12.0, 12.0),
            np.log1p(cls_sig) / 6.0,
            np.clip(z_wmu / defocus_scale_um, -12.0, 12.0),
            np.clip(z_near / defocus_scale_um, -12.0, 12.0),
            np.clip(1.0 / af_f, 0.0, 2.0),
            np.log1p(np.maximum(focus_diop, 0.0)) / 3.0,
        ], axis=1).astype(np.float32)
        sm_f = np.log1p(np.asarray(raw_obs["strip_meta"], dtype=np.float32)) / 10.0
        feat = np.concatenate([
            zn["feat"], taps_m, valid_frac, at_zaf["cues"], pt1,
            *prev_feats, z_s, sc, cdp["cols"], opt_cues, sm_f,
        ], axis=1)
        anchor_mu_um = zn["anchor_mu_um"]
        anchor_sig_um = zn["anchor_sig_um"]
        cond = np.stack([sc_raw[:, 10], sc_raw[:, 11], sc[:, 0], sc[:, 5], sc[:, 7], zn["k_pd"] / 30.0], axis=1).astype(np.float32)
        ev = sc_raw[:, 0]
        img_out = zn["spatial"]
        extra = {
            "cls_mu_um": cls_mu, "cls_sig_um": cls_sig,
            "zncc_b1_mu_um": zn["zncc_b1_mu_um"], "zncc_b1_sig_um": zn["zncc_b1_sig_um"],
        }
        y_um = np.asarray(raw_gt["target"], dtype=np.float32)[:, 1] if raw_gt is not None else np.zeros((n,), np.float32)

    elif kind in ("defocus2", "defocus3"):
        # Strict phase isolation: read ONLY cdaf_seq, roi_luma_seq, and non-phase scalar cols.
        cd_seq = np.nan_to_num(np.asarray(raw_obs["cdaf_seq"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        sc_full = np.asarray(raw_obs["scalar_seq"], dtype=np.float32)
        sc_np = np.nan_to_num(sc_full[..., list(AFDS_NON_PHASE_SCALAR_COLS)], nan=0.0, posinf=0.0, neginf=0.0)
        # Re-index safely via a zeroed-phase buffer so phase cols can never leak.
        sc_zero = np.zeros((*sc_np.shape[:-1], 26), dtype=np.float32)
        sc_zero[..., list(AFDS_NON_PHASE_SCALAR_COLS)] = sc_np
        sc_seq = _scale_afds_scalar26(np, sc_zero, phase_ok=False)  # [N, T, 20]
        luma_u8 = np.asarray(raw_obs["roi_luma_seq"], dtype=np.uint8)
        luma = luma_u8.astype(np.float32) / 255.0  # [N, T, 32, 48]
        _, t_len, h_l, w_l = luma.shape

        cdp = _cdaf_physics_cols_np(np, cd_seq)
        cmd_seq_p = sc_zero[:, :, 8]
        dir_seq = sc_zero[:, :, 9]
        opt_seq_um = nominal_opt_rel_um_np(np, cmd_seq_p, dir_seq, um_per_step=um_step, backlash_steps=lash)
        z_rel_um = opt_seq_um - opt_seq_um[:, -1:]
        cmd_um = cmd_seq_p[:, -1] * np.float32(um_step)
        nom_opt_um = opt_seq_um[:, -1]

        af_f = np.maximum(sc_zero[:, :, 5], 0.5)
        ap_scale = np.clip(af_f / 2.8, 0.25, 8.0) * (pitch_um / 3.76)
        blur_um = np.maximum(sc_zero[:, :, 19], 0.0)
        w_hi_um = np.maximum(np.hypot(50.0 * ap_scale, 0.45 * blur_um), 12.0)
        w_lo_um = np.maximum(2.7 * w_hi_um, 40.0)

        dfd = solve_lorentzian_dfd_np(
            np, z_rel_um, cdp["net_hi"], cdp["sd_hi"], cdp["net_lo"], cdp["sd_lo"],
            w_hi_um, w_lo_um, defocus_scale_um=defocus_scale_um,
        )

        # 3x3 tile noise-subtracted log-contrast & per-tile 2-frame Gaussian DfD.
        t_nf = np.maximum(cd_seq[:, :, 32:41], 0.0)
        t_sd_hi = np.maximum(cd_seq[:, :, 9:10] * 3.0, 1e-9)
        t_sd_lo = np.maximum(cd_seq[:, :, 10:11] * 3.0, 1e-9)
        t_nh = cd_seq[:, :, 14:23] - t_nf
        t_nl = cd_seq[:, :, 23:32] - t_nf
        t_lhi = np.log(np.maximum(t_nh, np.maximum(0.5 * t_sd_hi, 1e-9)))
        t_llo = np.log(np.maximum(t_nl, np.maximum(0.5 * t_sd_lo, 1e-9)))
        t_clip = np.clip(cd_seq[:, -1, 41:50], 0.0, 1.0)
        dz_last = z_rel_um[:, -1:] - z_rel_um[:, -2:-1]
        ok_dz = np.abs(dz_last) >= 2.0
        dz_s = np.where(ok_dz, dz_last, 1.0)
        t_dl_hi = np.clip(t_lhi[:, -1] - t_lhi[:, -2], -6.0, 6.0)
        t_dl_lo = np.clip(t_llo[:, -1] - t_llo[:, -2], -6.0, 6.0)
        t_zg_hi = np.where(
            ok_dz & (t_nh[:, -1] > 1.5 * t_sd_hi[:, -1]) & (t_nh[:, -2] > 1.5 * t_sd_hi[:, -2]),
            -0.5 * dz_last + (w_hi_um[:, -1:] ** 2) * (t_dl_hi / dz_s),
            0.0,
        )

        # Edge-padded (zero-wraparound) 3-scale spatial gradient & Laplacian on 4x6 tiles.
        _, _, g2, l1 = _edge_grad_lap_sq_np(np, luma)
        luma2 = luma.reshape(n, t_len, h_l // 2, 2, w_l // 2, 2).mean(axis=(3, 5))
        _, _, _, l2 = _edge_grad_lap_sq_np(np, luma2)
        luma4 = luma2.reshape(n, t_len, h_l // 4, 2, w_l // 4, 2).mean(axis=(3, 5))
        _, _, _, l4 = _edge_grad_lap_sq_np(np, luma4)
        tg = np.log(g2.reshape(n, t_len, 4, h_l // 4, 6, w_l // 6).mean(axis=(3, 5)) + 1e-6).reshape(n, t_len, 24)
        tl1 = np.log(l1.reshape(n, t_len, 4, h_l // 4, 6, w_l // 6).mean(axis=(3, 5)) + 1e-6).reshape(n, t_len, 24)
        tl2 = np.log(l2.reshape(n, t_len, 4, h_l // 8, 6, w_l // 12).mean(axis=(3, 5)) + 1e-6).reshape(n, t_len, 24)
        tl4 = np.log(l4.reshape(n, t_len, 2, h_l // 8, 3, w_l // 12).mean(axis=(3, 5)) + 1e-6).reshape(n, t_len, 6)
        tm = luma[:, -1].reshape(n, 4, h_l // 4, 6, w_l // 6).mean(axis=(2, 4)).reshape(n, 24)

        step_cues = []
        for t in range(1, t_len):
            dp_c = (cmd_seq_p[:, t] - cmd_seq_p[:, t - 1]) * um_step
            dp_o = opt_seq_um[:, t] - opt_seq_um[:, t - 1]
            rev = (dir_seq[:, t] * dir_seq[:, t - 1] < 0.0).astype(np.float32)
            step_cues.append(np.stack([
                np.clip(dp_c / defocus_scale_um, -10.0, 10.0),
                np.clip(dp_o / defocus_scale_um, -10.0, 10.0),
                np.sign(dp_o),
                rev,
            ], axis=1))
        fl_mm = np.maximum(sc_zero[:, -1, 7], 1.0)
        focus_diop = np.clip(nom_opt_um / (fl_mm * fl_mm), -2.0, 20.0)
        opt_cues = np.stack([
            np.clip(nom_opt_um / defocus_scale_um, -15.0, 15.0),
            np.clip((nom_opt_um + dfd["anchor_mu_um"]) / defocus_scale_um, -15.0, 15.0),
            w_hi_um[:, -1] / 100.0,
            w_lo_um[:, -1] / 200.0,
            np.clip(1.0 / af_f[:, -1], 0.0, 2.0),
            np.log1p(np.maximum(focus_diop, 0.0)) / 3.0,
        ], axis=1).astype(np.float32)

        parts = [
            dfd["feat"],
            cdp["cols"].reshape(n, t_len * 14),
            t_dl_hi / 3.0, t_dl_lo / 3.0,
            np.clip((t_lhi[:, -1] - t_llo[:, -1]) / 4.0, -4.0, 4.0),
            np.clip(t_zg_hi / defocus_scale_um, -10.0, 10.0),
            t_clip,
            sc_seq.reshape(n, t_len * 20),
            *step_cues, opt_cues,
            tm, tg[:, -1] / 6.0, (tl1[:, -1] - tl2[:, -1]) / 4.0,
        ]
        if t_len >= 3:
            parts.append(np.clip(t_lhi[:, 1] - t_lhi[:, 0], -6.0, 6.0) / 3.0)
            parts.append(np.clip(t_llo[:, 1] - t_llo[:, 0], -6.0, 6.0) / 3.0)
        for t in range(1, t_len):
            parts.extend([
                (tg[:, t] - tg[:, t - 1]) / 3.0,
                (tl1[:, t] - tl1[:, t - 1]) / 3.0,
                (tl2[:, t] - tl2[:, t - 1]) / 3.0,
                (tl4[:, t] - tl4[:, t - 1]) / 3.0,
            ])
        feat = np.concatenate(parts, axis=1)
        anchor_mu_um = dfd["anchor_mu_um"]
        anchor_sig_um = dfd["anchor_sig_um"]
        cond = np.stack([
            sc_zero[:, -1, 10], sc_zero[:, -1, 11],
            sc_zero[:, -1, 0] / 10.0, af_f[:, -1] / 8.0,
            np.clip((opt_seq_um[:, -1] - opt_seq_um[:, -2]) / defocus_scale_um, -5.0, 5.0),
            w_hi_um[:, -1] / 100.0,
        ], axis=1).astype(np.float32)
        ev = sc_zero[:, -1, 0]
        if include_spatial:
            img_out = np.transpose(luma_u8, (0, 2, 3, 1)).copy()  # NHWC uint8 [N, 32, 48, T]
        y_um = np.asarray(raw_gt["target"], dtype=np.float32)[:, 1] if raw_gt is not None else np.zeros((n,), np.float32)

    elif kind == "scenenet":
        # Strict phase isolation: read ONLY ycc_128x96 and scalar[0..12].
        sc_raw = np.nan_to_num(np.asarray(raw_obs["scalar"], dtype=np.float32)[:, :12], nan=0.0, posinf=0.0, neginf=0.0)
        af_f = np.maximum(sc_raw[:, 3], 0.5)
        fl_mm = np.maximum(sc_raw[:, 5], 1.0)
        cmd_um = sc_raw[:, 6] * np.float32(um_step)
        nom_opt_um = nominal_opt_rel_um_np(np, sc_raw[:, 6], sc_raw[:, 7], um_per_step=um_step, backlash_steps=lash)
        # Thin-lens 2.0 m prior extension (um): f^2 / (d - f) with f in mm, d in mm -> *1000.
        ext_2m_um = (fl_mm * fl_mm * 1000.0) / np.maximum(SCENE_DEFAULT_PRIOR_DEPTH_M * 1000.0 - fl_mm, 100.0)
        focus_diop = np.clip(nom_opt_um / (fl_mm * fl_mm), -2.0, 20.0)
        roi_nx = np.clip(sc_raw[:, 8], 0.0, 1.0)
        roi_ny = np.clip(sc_raw[:, 9], 0.0, 1.0)
        sc = np.stack([
            sc_raw[:, 0] / 10.0, sc_raw[:, 1] / 10.0,
            np.log1p(np.maximum(sc_raw[:, 2], 0.0)) / 5.0,
            sc_raw[:, 3] / 8.0, sc_raw[:, 4] / 8.0, sc_raw[:, 5] / 50.0,
            sc_raw[:, 6] / 200.0, sc_raw[:, 7],
            roi_nx - 0.5, roi_ny - 0.5,
            np.clip(sc_raw[:, 10], -5.0, 5.0), np.clip(sc_raw[:, 11], -5.0, 5.0),
            np.clip(nom_opt_um / defocus_scale_um, -15.0, 15.0),
            np.log1p(np.maximum(focus_diop, 0.0)) / 3.0,
            np.clip(1.0 / af_f, 0.0, 2.0),
            np.clip(ext_2m_um / defocus_scale_um, 0.0, 10.0),
            np.hypot(roi_nx - 0.5, roi_ny - 0.5),
            (roi_ny - 0.5) ** 2,
        ], axis=1).astype(np.float32)

        ycc_u8 = np.asarray(raw_obs["ycc_128x96"], dtype=np.uint8)  # [N, 3, 96, 128]
        ycc = ycc_u8.astype(np.float32) / 255.0
        yy, cb, cr = ycc[:, 0], ycc[:, 1] - 0.5, ycc[:, 2] - 0.5
        gx2, gy2, g2, l1 = _edge_grad_lap_sq_np(np, yy)
        y2 = yy.reshape(n, 48, 2, 64, 2).mean(axis=(2, 4))
        _, _, _, l2 = _edge_grad_lap_sq_np(np, y2)
        y4 = y2.reshape(n, 24, 2, 32, 2).mean(axis=(2, 4))
        _, _, _, l4 = _edge_grad_lap_sq_np(np, y4)

        ym = yy.reshape(n, 6, 16, 8, 16).mean(axis=(2, 4)).reshape(n, 48)
        yg = np.log(g2.reshape(n, 6, 16, 8, 16).mean(axis=(2, 4)) + 1e-6).reshape(n, 48)
        yl1 = np.log(l1.reshape(n, 6, 16, 8, 16).mean(axis=(2, 4)) + 1e-6).reshape(n, 48)
        yl2 = np.log(l2.reshape(n, 6, 8, 8, 8).mean(axis=(2, 4)) + 1e-6).reshape(n, 48)
        yl4 = np.log(l4.reshape(n, 6, 4, 8, 4).mean(axis=(2, 4)) + 1e-6).reshape(n, 48)
        br12 = (yl1 - yl2) / 4.0
        br24 = (yl2 - yl4) / 4.0
        cbm = cb[:, :, :126].reshape(n, 4, 24, 6, 21).mean(axis=(2, 4)).reshape(n, 24)
        crm = cr[:, :, :126].reshape(n, 4, 24, 6, 21).mean(axis=(2, 4)).reshape(n, 24)
        # Vertical horizon profiles (luma, grad, blur-ratio across 8 elevation bands).
        v_y = yy.reshape(n, 8, 12, 128).mean(axis=(2, 3))
        v_g = np.log(g2.reshape(n, 8, 12, 128).mean(axis=(2, 3)) + 1e-6) / 6.0
        v_br = (
            np.log(l1.reshape(n, 8, 12, 128).mean(axis=(2, 3)) + 1e-6)
            - np.log(l2.reshape(n, 8, 6, 64).mean(axis=(2, 3)) + 1e-6)
        ) / 4.0
        g_l1 = np.log(l1.mean(axis=(1, 2)) + 1e-6)
        g_l2 = np.log(l2.mean(axis=(1, 2)) + 1e-6)

        # ROI-centered 32x32, 16x16, and 8x8 multi-scale defocus-blur & chroma stats.
        roi_feats = np.empty((n, 80), dtype=np.float32)
        cx = np.clip((roi_nx * 128.0).astype(np.int32), 16, 112)
        cy = np.clip((roi_ny * 96.0).astype(np.int32), 16, 80)
        for i in range(n):
            x0, y0 = int(cx[i]) - 16, int(cy[i]) - 16
            py = yy[i, y0 : y0 + 32, x0 : x0 + 32]
            pg = g2[i, y0 : y0 + 32, x0 : x0 + 32]
            pl1 = l1[i, y0 : y0 + 32, x0 : x0 + 32]
            pl2 = l2[i, y0 // 2 : y0 // 2 + 16, x0 // 2 : x0 // 2 + 16]
            roi_feats[i, 0:16] = py.reshape(4, 8, 4, 8).mean(axis=(1, 3)).ravel()
            rg = np.log(pg.reshape(4, 8, 4, 8).mean(axis=(1, 3)) + 1e-6).ravel()
            rl1 = np.log(pl1.reshape(4, 8, 4, 8).mean(axis=(1, 3)) + 1e-6).ravel()
            rl2 = np.log(pl2.reshape(4, 4, 4, 4).mean(axis=(1, 3)) + 1e-6).ravel()
            roi_feats[i, 16:32] = rg / 6.0
            roi_feats[i, 32:48] = (rl1 - rl2) / 4.0
            roi_feats[i, 48:64] = (rl1 - float(g_l1[i])) / 4.0
            iy = py[8:24, 8:24]
            cy8 = py[12:20, 12:20]
            il1 = math.log(float(pl1[8:24, 8:24].mean()) + 1e-6)
            il2 = math.log(float(pl2[4:12, 4:12].mean()) + 1e-6)
            cl1 = math.log(float(pl1[12:20, 12:20].mean()) + 1e-6)
            igx = math.log(float(gx2[i, y0 + 8 : y0 + 24, x0 + 8 : x0 + 24].mean()) + 1e-6)
            igy = math.log(float(gy2[i, y0 + 8 : y0 + 24, x0 + 8 : x0 + 24].mean()) + 1e-6)
            icb = cb[i, y0 + 8 : y0 + 24, x0 + 8 : x0 + 24]
            icr = cr[i, y0 + 8 : y0 + 24, x0 + 8 : x0 + 24]
            roi_feats[i, 64:80] = (
                float(iy.mean()), float(iy.std()),
                float(cy8.mean()), float(cy8.std()),
                il1 / 6.0, (il1 - il2) / 4.0,
                (il1 - float(g_l1[i])) / 4.0, (il2 - float(g_l2[i])) / 4.0,
                (cl1 - il1) / 4.0, (igx - igy) / 4.0,
                float((iy > 0.95).mean()), float((iy < 0.05).mean()),
                float(icb.mean()), float(icr.mean()),
                float(icb.std()), float(icr.std()),
            )
        feat = np.concatenate([sc, ym, yg / 6.0, br12, br24, cbm, crm, v_y, v_g, v_br, roi_feats], axis=1)
        if str(anchor_mode) == "legacy_2m":
            anchor_mu_um = (ext_2m_um - nom_opt_um).astype(np.float32)
            anchor_sig_um = np.full((n,), float(defocus_scale_um), dtype=np.float32)
        else:
            from af_gate4 import scene_anchor_arrays_np
            anchor_mu_um, anchor_sig_um, _, _ = scene_anchor_arrays_np(
                np, profile,
                shoot_f=np.maximum(sc_raw[:, 4], 0.5), fl_mm=fl_mm,
                nom_opt_um=nom_opt_um, defocus_scale_um=defocus_scale_um,
                anchor_mode=anchor_mode,
            )
        cond = np.stack([
            roi_nx, roi_ny,
            sc_raw[:, 0] / 10.0, af_f / 8.0,
            np.log1p(np.maximum(focus_diop, 0.0)) / 3.0,
            fl_mm / 50.0,
        ], axis=1).astype(np.float32)
        ev = sc_raw[:, 0]
        if include_spatial:
            # 48x64 NHWC uint8: [Y, Cb, Cr, full-res 96x128 log-Laplacian sharpness].
            ds = ycc_u8.reshape(n, 3, 48, 2, 64, 2).mean(axis=(3, 5)).astype(np.uint8)
            hi_l = np.log(l1.reshape(n, 48, 2, 64, 2).mean(axis=(2, 4)) + 1e-6)
            hi_u8 = np.clip((hi_l + 13.8) * (255.0 / 15.0), 0.0, 255.0).astype(np.uint8)
            img_out = np.concatenate([np.transpose(ds, (0, 2, 3, 1)), hi_u8[:, :, :, None]], axis=3)
        y_um = (
            np.asarray(raw_gt["roi_target"], dtype=np.float32)[:, 3] * np.float32(um_step)
            if raw_gt is not None
            else np.zeros((n,), np.float32)
        )
    else:
        raise ValueError(f"unsupported AFDSHD01 kind {kind!r}")

    feat = np.nan_to_num(feat.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    ok = np.isfinite(y_um)
    if not np.any(ok):
        return None
    res: dict[str, Any] = {
        "x": feat[ok],
        "y_um": y_um[ok].astype(np.float32),
        "cmd_um": cmd_um[ok].astype(np.float32),
        "nom_opt_um": nom_opt_um[ok].astype(np.float32),
        "anchor_mu_um": anchor_mu_um[ok].astype(np.float32),
        "anchor_sig_um": anchor_sig_um[ok].astype(np.float32),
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


def jinc_np(np: Any, x: Any) -> Any:
    """Delegate to af_features_v2.jinc_np (avoids circular import)."""
    from af_features_v2 import jinc_np as _impl

    return _impl(np, x)


def extract_afds_physics_v2_batch(*args: Any, **kwargs: Any) -> dict[str, Any] | None:
    """Delegate to af_features_v2.extract_afds_physics_v2_batch."""
    from af_features_v2 import extract_afds_physics_v2_batch as _impl

    return _impl(*args, **kwargs)


def iter_afds_batches(
    roots: str | Path | Sequence[str | Path],
    profile: CameraProfile,
    *,
    kind: str,
    split: str = "corpus_train",
    batch_size: int = 256,
    defocus_scale_um: float | None = None,
    include_spatial: bool = True,
    depth_policy: DepthPolicy | str = DepthPolicy.ALL,
    shuffle: bool = False,
    seed: int = DEFAULT_SEED,
    max_samples: int | None = None,
    strict: bool = False,
    allow_empty: bool = False,
    drop_last: bool = False,
    feature_mode: FeatureMode | str = FeatureMode.PHYSICS,
    stack_k: int = 8,
    pair_mode: PairMode | str = PairMode.PRIOR_ONLY,
    anchor_mode: str = "legacy_2m",
) -> Iterator[dict[str, Any]]:
    """Stream physics-residual mini-batches directly from ``AFDSHD01``/``AFDSHD02`` shards."""
    root_list = [Path(roots)] if isinstance(roots, (str, Path)) else [Path(r) for r in roots]
    for r in root_list:
        assert_not_holdout_path(r, split=split)
    if kind not in AFDS_MODEL_KINDS:
        raise ValueError(f"unsupported AFDS kind {kind!r}")
    fmode = FeatureMode(feature_mode)
    pmode = PairMode(pair_mode)
    if kind in ("subject_occ", "policy") and fmode.value not in AFDS_V2_FEATURE_MODES:
        raise ValueError(f"kind={kind!r} requires an AFDSHD02 feature_mode (physics_v2_*)")
    if fmode == FeatureMode.SPATIAL2D and kind != "scenenet":
        raise ValueError(f"feature_mode='spatial2d' requires kind='scenenet', got {kind!r}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1 (got {batch_size})")
    import numpy as np
    ad = import_af_dataset()
    shard_kind = afds_shard_kind(kind)
    req = int(ad.ValidMask.DEFOCUS_TARGET)
    if kind == "split_pupil":
        req |= int(ad.ValidMask.PHASE_STRIPS)
    elif fmode.value in AFDS_V2_FEATURE_MODES and kind in ("defocus2", "defocus3", "subject_occ", "policy"):
        req |= int(ad.ValidMask.NATIVE_ROI_DFD)
    ds = ad.AfShardDataset(
        roots=root_list,
        kind=shard_kind,
        split=split,
        camera_id=profile.camera_id,
        obs_only=False,
        strict=strict,
        required_valid_bits=req,
    )
    for ref in ds._shards:  # noqa: SLF001
        assert_not_holdout_path(ref.path, split=split)
    scale = float(defocus_scale_um) if defocus_scale_um is not None else float(profile.defocus_scale_um())
    pol = DepthPolicy(depth_policy)
    if max_samples is not None and max_samples <= 0:
        return
    if not ds._shards:  # noqa: SLF001
        if allow_empty:
            return
        raise RuntimeError(
            f"no usable shards for kind={kind!r} split={split!r} "
            f"(skipped={len(ds.skipped_shards)})"
        )

    def _emit_raw(raw: Mapping[str, Any], emitted_so_far: int) -> dict[str, Any] | None:
        bm = np.asarray(raw["batch_mask"], dtype=bool)
        vm = np.asarray(raw["meta"]["valid_mask"], dtype=np.uint32)
        keep = np.flatnonzero(bm & ((vm & np.uint32(req)) == np.uint32(req)))
        if keep.size == 0:
            return None
        if max_samples is not None:
            rem = max_samples - emitted_so_far
            if rem <= 0:
                return None
            if keep.size > rem:
                keep = keep[:rem]
        obs_s = {k: np.asarray(v)[keep] for k, v in raw["obs"].items()}
        gt_s = {k: np.asarray(v)[keep] for k, v in raw["gt"].items()}
        meta_s = {k: np.asarray(v)[keep] for k, v in raw["meta"].items()}
        out = extract_afds_physics_batch(
            obs_s, gt_s, meta_s,
            profile=profile, kind=kind,
            defocus_scale_um=scale, include_spatial=include_spatial, np=np,
            feature_mode=fmode, stack_k=stack_k, pair_mode=pmode,
            anchor_mode=anchor_mode,
        )
        if out is None:
            return None
        m_met, m_rel = depth_kind_masks_np(np, out["depth_kind"], pol)
        out["metric_mask"] = m_met.astype(np.float32)
        out["rel_aux_mask"] = m_rel.astype(np.float32)
        return out

    # Stream via AfShardDataset's validated shard list + AfShardReader, clearing
    # mmap-backed tensor views inside `finally` before `reader.close()` so early
    # `break` / `GeneratorExit` (e.g. `max_samples` or step-capped training)
    # never triggers `BufferError: cannot close exported pointers exist`.
    rng = np.random.default_rng(seed)
    order = np.arange(len(ds._shards))  # noqa: SLF001
    if shuffle:
        rng.shuffle(order)
    groups = tuple(ds.schema.keys())
    cur = ds._alloc_batch(batch_size)  # noqa: SLF001
    fill = 0
    emitted = 0
    yielded_batches = 0
    for si in order:
        ref = ds._shards[int(si)]  # noqa: SLF001
        try:
            reader = ad.AfShardReader(ref.path)
        except Exception as exc:  # noqa: BLE001
            ds._record_skip(ref.path, "open_failed", str(exc))  # noqa: SLF001
            continue
        views: dict[str, dict[str, Any]] = {}
        g_src: Any = None
        src_arr: Any = None
        vm_view: Any = None
        try:
            if req and reader.has_tensor("meta", "valid_mask"):
                vm_view = reader.tensor("meta", "valid_mask")
                req_u32 = np.uint32(req)
                idx = np.flatnonzero((vm_view & req_u32) == req_u32)
                vm_view = None
            else:
                idx = np.arange(reader.num_samples, dtype=np.int64)
            if idx.size == 0:
                continue
            if shuffle:
                rng.shuffle(idx)
            views = {
                g: {
                    name: reader.tensor(g, name)
                    for name in ds.schema[g]
                    if reader.has_tensor(g, name)
                }
                for g in groups
            }
            pos = 0
            while pos < idx.size:
                take = min(batch_size - fill, int(idx.size) - pos)
                sel = idx[pos : pos + take]
                for g in groups:
                    g_dst = cur[g]
                    g_src = views[g]
                    for name, src_arr in g_src.items():
                        g_dst[name][fill : fill + take] = src_arr[sel]
                src_arr = None
                g_src = None
                cur["batch_mask"][fill : fill + take] = True
                fill += take
                pos += take
                if fill == batch_size:
                    out = _emit_raw(cur, emitted)
                    cur = ds._alloc_batch(batch_size)  # noqa: SLF001
                    fill = 0
                    if out is not None:
                        emitted += int(out["x"].shape[0])
                        yielded_batches += 1
                        yield out
                        if max_samples is not None and emitted >= max_samples:
                            return
        finally:
            vm_view = None
            src_arr = None
            g_src = None
            views.clear()
            reader.close()
    if fill > 0 and not drop_last:
        out = _emit_raw(cur, emitted)
        if out is not None:
            yielded_batches += 1
            yield out
    if yielded_batches == 0 and not allow_empty:
        raise RuntimeError(f"0 batches yielded for kind={kind!r} split={split!r}")


def physics_res_dims(
    kind: str,
    in_dim: int,
    spatial_shape: tuple[int, ...],
    target_active: int,
    num_experts: int = 1,
    *,
    top_k: int = 1,
    out_dim: int = 2,
    cond_dim: int = 6,
    feature_mode: FeatureMode | str = FeatureMode.PHYSICS,
    base_c_override: int | None = None,
) -> dict[str, Any]:
    """Exact active/total param & MAC sizing for ``physics_res`` architectures.

    Keeps the spatial DW-sep encoder compact and matched across ``K`` so
    ``K in {1, 4, 8}`` Sparse-MoE shares the exact same spatial encoder and
    matches ``target_active`` honestly (including router & residual gate).
    """
    fmode = FeatureMode(feature_mode)
    if kind not in AFDS_MODEL_KINDS:
        raise ValueError(f"unsupported kind {kind!r}")
    if num_experts < 1 or not (1 <= top_k <= num_experts):
        raise ValueError(f"invalid (num_experts={num_experts}, top_k={top_k})")
    if base_c_override is not None:
        if int(base_c_override) < 1:
            raise ValueError(f"base_c_override must be >= 1, got {base_c_override}")
        c0 = int(base_c_override)
    elif fmode == FeatureMode.SPATIAL2D:
        from af_gate4 import spatial2d_base_c
        c0 = spatial2d_base_c(target_active)
    elif kind == "policy":
        from af_gate4 import policy_base_c
        c0 = policy_base_c(target_active)
    elif target_active <= 12_000:
        c0 = 6 if kind == "scenenet" else 8
    elif target_active <= 48_000:
        c0 = 12
    elif target_active <= 200_000:
        c0 = 16
    else:
        c0 = 24

    chs = (c0, 2 * c0, 2 * c0)
    _, enc_out, enc_p, enc_m = physics_res_encoder_spec(
        kind, spatial_shape, c0, cond_dim, feature_mode=fmode
    )

    trunk_in = in_dim + enc_out
    head_rows = out_dim + 1  # out_dim + 1 residual gate scalar

    def _counts(h: int, d_ff: int) -> tuple[int, int, int]:
        stem_p = h * trunk_in + h
        stem_m = h * trunk_in
        rtr_p = (num_experts * h + num_experts) if num_experts > 1 else 0
        rtr_m = (num_experts * h) if num_experts > 1 else 0
        exp_p = (d_ff * h + d_ff) + (h * d_ff + h)
        exp_m = 2 * h * d_ff
        hd_p = head_rows * h + head_rows
        hd_m = head_rows * h
        act_p = enc_p + stem_p + rtr_p + top_k * exp_p + hd_p
        tot_p = enc_p + stem_p + rtr_p + num_experts * exp_p + hd_p
        act_m = enc_m + stem_m + rtr_m + top_k * exp_m + hd_m
        return act_p, tot_p, act_m

    # Solve for h with d_ff ~= h, then fine-tune d_ff to hit target_active closely.
    budget = max(256, target_active - enc_p)
    a = float(2 * top_k)
    b = float(trunk_in + head_rows + 1 + 2 * top_k + (num_experts if num_experts > 1 else 0))
    h = max(8, int(round((-b + math.sqrt(b * b + 4.0 * a * budget)) / (2.0 * a))))
    # Keep h identical to K=1 when possible and adjust d_ff for exact router offset.
    b_k1 = float(trunk_in + head_rows + 3)
    if top_k == 1:
        h = max(8, int(round((-b_k1 + math.sqrt(b_k1 * b_k1 + 8.0 * budget)) / 4.0)))
    fixed = _counts(h, 0)[0]
    per_d = top_k * (2 * h + 1)
    d_ff = max(8, int(round((target_active - fixed) / max(1, per_d))))
    act_p, tot_p, act_m = _counts(h, d_ff)
    return {
        "kind": kind,
        "feature_mode": str(fmode),
        "in_dim": in_dim,
        "spatial_shape": [int(v) for v in spatial_shape],
        "cond_dim": cond_dim,
        "base_c": c0,
        "channels": list(chs),
        "enc_out": enc_out,
        "trunk_in": trunk_in,
        "hidden": h,
        "d_ff": d_ff,
        "out_dim": out_dim,
        "num_experts": num_experts,
        "top_k": top_k,
        "enc_params": enc_p,
        "enc_macs": enc_m,
        "active_params": act_p,
        "total_params": tot_p,
        "active_macs": act_m,
        "total_macs": act_m + (num_experts - top_k) * 2 * h * d_ff,
    }


# ---------------------------------------------------------------------------
# Model architecture sizing, quantization, AFQW v1 container & forward pass
# ---------------------------------------------------------------------------


def physics_res_encoder_spec(
    kind: str,
    spatial_shape: Sequence[int],
    base_c: int,
    cond_dim: int = 6,
    *,
    feature_mode: FeatureMode | str = FeatureMode.PHYSICS,
) -> tuple[dict[str, tuple[int, int]], int, int, int]:
    """Return ``(enc_layer_shapes, enc_out, enc_params, enc_macs)`` for ``physics_res``."""
    fmode = FeatureMode(feature_mode)
    if kind not in AFDS_MODEL_KINDS:
        raise ValueError(f"unsupported kind {kind!r}")
    if fmode == FeatureMode.SPATIAL2D:
        if kind == "scenenet":
            from af_gate4 import spatial2d_encoder_spec
            return spatial2d_encoder_spec(spatial_shape, base_c, cond_dim)
        if kind == "cross_zone_rel":
            from af_sem1 import cross_zone_encoder_spec
            return cross_zone_encoder_spec(spatial_shape, base_c, cond_dim)
        if kind == "sem_target_2d":
            from af_sem1 import sem_target_encoder_spec
            return sem_target_encoder_spec(spatial_shape, base_c, cond_dim)
        raise ValueError(
            f"feature_mode='spatial2d' requires kind='scenenet', 'cross_zone_rel', "
            f"or 'sem_target_2d', got {kind!r}"
        )
    if kind in ("cross_zone_rel", "sem_target_2d"):
        raise ValueError(f"kind={kind!r} requires feature_mode='spatial2d'")
    if kind == "policy":
        if fmode.value not in AFDS_V2_FEATURE_MODES:
            raise ValueError("kind='policy' requires an AFDSHD02 feature_mode (physics_v2_*)")
        from af_gate4 import policy_encoder_spec
        return policy_encoder_spec(spatial_shape, base_c, cond_dim)
    if kind == "subject_occ" and fmode == FeatureMode.PHYSICS:
        raise ValueError("kind='subject_occ' requires an AFDSHD02 feature_mode")
    if base_c < 1 or cond_dim < 1:
        raise ValueError(f"invalid base_c={base_c} or cond_dim={cond_dim}")
    c0 = int(base_c)
    chs = (c0, 2 * c0, 2 * c0)
    shapes: dict[str, tuple[int, int]] = {}
    enc_m = 0
    if fmode != FeatureMode.PHYSICS and kind != "scenenet":
        if len(spatial_shape) != 3 or min(spatial_shape) < 1:
            raise ValueError(f"AFDSHD02 {kind} spatial_shape must be (H, W, C), got {spatial_shape!r}")
        h_cur, w_cur, c_raw = int(spatial_shape[0]), int(spatial_shape[1]), int(spatial_shape[2])
        ci = c_raw + 2  # append normalized (x, y) or (lag, row) coords
        if kind == "split_pupil":
            strides = ((1, 2), (2, 2), (2, 2))
        elif kind in ("defocus2", "defocus3"):
            strides = ((2, 2), (2, 2), (1, 1))
        else:  # subject_occ (4x4 sub-tile grid)
            strides = ((1, 1), (1, 1), (1, 1))
        for i, (co, (sy, sx)) in enumerate(zip(chs, strides)):
            h_out = (h_cur + sy - 1) // sy
            w_out = (w_cur + sx - 1) // sx
            shapes[f"enc_dw{i}"] = (ci, 9)
            shapes[f"enc_pw{i}"] = (co, ci)
            enc_m += h_out * w_out * (ci * 9 + co * ci)
            h_cur, w_cur, ci = h_out, w_out, co
        shapes["enc_film2"] = (2 * ci, cond_dim)
        enc_m += 2 * ci * cond_dim + h_cur * w_cur * ci
        if kind == "subject_occ":
            shapes["enc_tile_pw"] = (4, ci)
            enc_m += h_cur * w_cur * 4 * ci
            enc_out = 2 * ci + 4 * h_cur * w_cur
        else:
            enc_out = 3 * ci
    elif kind == "split_pupil":
        if len(spatial_shape) != 2 or min(spatial_shape) < 1:
            raise ValueError(f"split_pupil spatial_shape must be (W, C), got {spatial_shape!r}")
        w_cur, ci = int(spatial_shape[0]), int(spatial_shape[1])
        for i, co in enumerate(chs):
            w_out = (w_cur + 1) // 2
            shapes[f"enc_dw{i}"] = (ci, 5)
            shapes[f"enc_pw{i}"] = (co, ci)
            enc_m += w_out * (ci * 5 + co * ci)
            w_cur, ci = w_out, co
        enc_out = 2 * ci
    elif kind in ("defocus2", "defocus3"):
        if len(spatial_shape) != 3 or spatial_shape[0] < 2 or spatial_shape[1] < 2 or spatial_shape[2] < 2:
            raise ValueError(f"{kind} spatial_shape must be (H, W, T>=2), got {spatial_shape!r}")
        h_cur, w_cur = int(spatial_shape[0]) // 2, int(spatial_shape[1]) // 2
        t_len = int(spatial_shape[2])
        ci = 1 + t_len + 2 * (t_len - 1) + 1 + 2
        for i, (co, st) in enumerate(zip(chs, (2, 2, 1))):
            h_out = (h_cur + st - 1) // st
            w_out = (w_cur + st - 1) // st
            shapes[f"enc_dw{i}"] = (ci, 9)
            shapes[f"enc_pw{i}"] = (co, ci)
            enc_m += h_out * w_out * (ci * 9 + co * ci)
            h_cur, w_cur, ci = h_out, w_out, co
        enc_out = 2 * ci
    else:
        if len(spatial_shape) != 3 or spatial_shape[0] < 4 or spatial_shape[1] < 4 or spatial_shape[2] < 1:
            raise ValueError(f"scenenet spatial_shape must be (H, W, C), got {spatial_shape!r}")
        h_in, w_in, c_raw = int(spatial_shape[0]), int(spatial_shape[1]), int(spatial_shape[2])
        ci = c_raw + 7
        c1, c2, c3 = chs
        h_cur, w_cur = (h_in + 3) // 4, (w_in + 3) // 4
        shapes["enc_stem"] = (c1, 16 * ci)
        enc_m += h_cur * w_cur * c1 * 16 * ci
        for si, co in enumerate(chs):
            if si > 0:
                prev_c = chs[si - 1]
                h_cur, w_cur = (h_cur + 1) // 2, (w_cur + 1) // 2
                shapes[f"enc_ds_dw{si}"] = (prev_c, 4)
                shapes[f"enc_ds_pw{si}"] = (co, prev_c)
                enc_m += h_cur * w_cur * (prev_c * 4 + co * prev_c)
            mid = 2 * co
            shapes[f"enc_dw{si}"] = (co, 25)
            shapes[f"enc_ln{si}"] = (co, 1)
            shapes[f"enc_pw1_{si}"] = (mid, co)
            shapes[f"enc_pw2_{si}"] = (co, mid)
            shapes[f"enc_film{si}"] = (2 * co, cond_dim)
            enc_m += h_cur * w_cur * (co * 25 + 2 * co * mid + 2 * co) + 2 * co * cond_dim
        enc_out = 2 * c2 + 2 * c3
    enc_p = sum(r * c + r for r, c in shapes.values())
    return shapes, enc_out, enc_p, enc_m


@dataclass(frozen=True)
class ModelArch:
    family: ModelFamily
    in_dim: int
    hidden_dim: int
    expert_dim: int
    out_dim: int
    num_experts: int
    top_k: int
    defocus_scale_um: float
    arch_kind: ArchKind = ArchKind.MLP
    afds_kind: str = ""
    spatial_shape: tuple[int, ...] = ()
    cond_dim: int = 6
    base_c: int = 0
    loss_kind: str = "laplace"
    student_t_df: float = 4.0
    residual_anchor: bool = False
    moe_init: str = "cold"
    unit_gate_top1: bool = False
    feature_mode: str = "physics"
    anchor_mode: str = "legacy_2m"

    @property
    def is_moe(self) -> bool:
        if self.arch_kind == ArchKind.PHYSICS_RES:
            return self.num_experts > 1
        return self.family == ModelFamily.MOE

    def param_counts(self) -> tuple[int, int]:
        """Return (active_params, total_params)."""
        if self.arch_kind == ArchKind.PHYSICS_RES:
            _, enc_out, enc_p, _ = physics_res_encoder_spec(
                self.afds_kind, self.spatial_shape, self.base_c, self.cond_dim,
                feature_mode=self.feature_mode,
            )
            trunk_in = self.in_dim + enc_out
            head_rows = self.out_dim + 1
            stem = trunk_in * self.hidden_dim + self.hidden_dim
            router = (self.hidden_dim * self.num_experts + self.num_experts) if self.num_experts > 1 else 0
            per_exp = (self.hidden_dim * self.expert_dim + self.expert_dim) + (
                self.expert_dim * self.hidden_dim + self.hidden_dim
            )
            head = self.hidden_dim * head_rows + head_rows
            return (
                enc_p + stem + router + self.top_k * per_exp + head,
                enc_p + stem + router + self.num_experts * per_exp + head,
            )
        stem = self.in_dim * self.hidden_dim + self.hidden_dim
        head = self.hidden_dim * self.out_dim + self.out_dim
        if not self.is_moe:
            body = self.hidden_dim * self.hidden_dim + self.hidden_dim
            total = stem + body + head
            return total, total
        router = self.hidden_dim * self.num_experts + self.num_experts
        per_exp = (self.hidden_dim * self.expert_dim + self.expert_dim) + (
            self.expert_dim * self.hidden_dim + self.hidden_dim
        )
        return stem + router + self.top_k * per_exp + head, stem + router + self.num_experts * per_exp + head

    def mac_counts(self) -> tuple[int, int]:
        """Return (active_macs, total_macs) per single sample."""
        if self.arch_kind == ArchKind.PHYSICS_RES:
            _, enc_out, _, enc_m = physics_res_encoder_spec(
                self.afds_kind, self.spatial_shape, self.base_c, self.cond_dim,
                feature_mode=self.feature_mode,
            )
            trunk_in = self.in_dim + enc_out
            head_rows = self.out_dim + 1
            stem = trunk_in * self.hidden_dim
            router = (self.hidden_dim * self.num_experts) if self.num_experts > 1 else 0
            per_exp = 2 * self.hidden_dim * self.expert_dim
            head = self.hidden_dim * head_rows
            return (
                enc_m + stem + router + self.top_k * per_exp + head,
                enc_m + stem + router + self.num_experts * per_exp + head,
            )
        stem = self.in_dim * self.hidden_dim
        head = self.hidden_dim * self.out_dim
        if not self.is_moe:
            body = self.hidden_dim * self.hidden_dim
            return stem + body + head, stem + body + head
        router = self.hidden_dim * self.num_experts
        per_exp = 2 * self.hidden_dim * self.expert_dim
        return stem + router + self.top_k * per_exp + head, stem + router + self.num_experts * per_exp + head

    def arena_bytes_est(self) -> int:
        """Peak INT8/INT32 single-sample activation scratch arena estimate."""
        slots = self.in_dim + 2 * self.hidden_dim + self.expert_dim + self.num_experts + self.out_dim
        if self.arch_kind == ArchKind.PHYSICS_RES and self.spatial_shape:
            sp_elems = 1
            for d in self.spatial_shape:
                sp_elems *= int(d)
            slots += sp_elems + 4 * max(1, self.base_c) * 192
        return align_up8(slots * 4)

    def to_dict(self) -> dict[str, Any]:
        ap, tp = self.param_counts()
        am, tm = self.mac_counts()
        d: dict[str, Any] = {
            "in_dim": self.in_dim,
            "hidden_dim": self.hidden_dim,
            "expert_dim": self.expert_dim,
            "out_dim": self.out_dim,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "defocus_scale_um": self.defocus_scale_um,
            "active_params": ap,
            "total_params": tp,
            "active_macs": am,
            "total_macs": tm,
        }
        # Omit optional extension keys for default MLP to keep legacy AFQW v1 byte-identical.
        if self.arch_kind != ArchKind.MLP:
            d.update({
                "arch_kind": str(self.arch_kind),
                "afds_kind": self.afds_kind,
                "spatial_shape": [int(v) for v in self.spatial_shape],
                "cond_dim": self.cond_dim,
                "base_c": self.base_c,
                "residual_anchor": bool(self.residual_anchor),
            })
            if self.feature_mode != FeatureMode.PHYSICS.value:
                d["feature_mode"] = self.feature_mode
            if self.anchor_mode != "legacy_2m":
                d["anchor_mode"] = self.anchor_mode
        if self.loss_kind != "laplace":
            d["loss_kind"] = self.loss_kind
            d["student_t_df"] = float(self.student_t_df)
        if self.moe_init != "cold":
            d["moe_init"] = self.moe_init
        if self.unit_gate_top1:
            d["unit_gate_top1"] = True
        return d


def size_model_arch(
    profile: CameraProfile,
    family: ModelFamily,
    *,
    active_params: int = 4096,
    experts: int = 4,
    top_k: int = 1,
) -> ModelArch:
    if active_params < 128:
        raise ValueError(f"--active-params must be >= 128 (got {active_params})")
    in_dim = feature_dim_for(profile, family)
    if in_dim <= 0:
        raise ValueError(f"family '{family}' has 0 input dims on camera '{profile.camera_id}'")
    if family != ModelFamily.MOE:
        # h^2 + (in_dim + out_dim + 2) * h + out_dim ~= active_params
        b = in_dim + OUT_DIM + 2
        disc = b * b + 4.0 * max(0, active_params - OUT_DIM)
        h = max(8, int(round((-b + math.sqrt(disc)) / 2.0)))
        return ModelArch(family, in_dim, h, 0, OUT_DIM, 1, 1, profile.defocus_scale_um())

    if experts < 1:
        raise ValueError(f"--experts must be >= 1 (got {experts})")
    if not (1 <= top_k <= experts):
        raise ValueError(f"--top-k ({top_k}) must be in [1, --experts ({experts})]")
    # With expert_dim = h: (2*top_k)*h^2 + (in_dim + experts + 2*top_k + out_dim + 1)*h ~= active_params
    a = 2.0 * top_k
    b = in_dim + experts + 2 * top_k + OUT_DIM + 1
    c = max(0, active_params - OUT_DIM - experts)
    h = max(8, int(round((-b + math.sqrt(b * b + 4.0 * a * c)) / (2.0 * a))))
    return ModelArch(family, in_dim, h, h, OUT_DIM, experts, top_k, profile.defocus_scale_um())


def layer_shapes_for(arch: ModelArch) -> dict[str, tuple[int, int]]:
    if arch.arch_kind == ArchKind.PHYSICS_RES:
        enc_shapes, enc_out, _, _ = physics_res_encoder_spec(
            arch.afds_kind, arch.spatial_shape, arch.base_c, arch.cond_dim,
            feature_mode=arch.feature_mode,
        )
        shapes = dict(enc_shapes)
        shapes["stem"] = (arch.hidden_dim, arch.in_dim + enc_out)
        if arch.num_experts > 1:
            shapes["router"] = (arch.num_experts, arch.hidden_dim)
        for e in range(arch.num_experts):
            shapes[f"expert_{e}_fc1"] = (arch.expert_dim, arch.hidden_dim)
            shapes[f"expert_{e}_fc2"] = (arch.hidden_dim, arch.expert_dim)
        shapes["head"] = (arch.out_dim + 1, arch.hidden_dim)
        return shapes
    if not arch.is_moe:
        return {
            "stem": (arch.hidden_dim, arch.in_dim),
            "body": (arch.hidden_dim, arch.hidden_dim),
            "head": (arch.out_dim, arch.hidden_dim),
        }
    shapes = {
        "stem": (arch.hidden_dim, arch.in_dim),
        "router": (arch.num_experts, arch.hidden_dim),
    }
    for e in range(arch.num_experts):
        shapes[f"expert_{e}_fc1"] = (arch.expert_dim, arch.hidden_dim)
        shapes[f"expert_{e}_fc2"] = (arch.hidden_dim, arch.expert_dim)
    shapes["head"] = (arch.out_dim, arch.hidden_dim)
    return shapes


def layer_names_for(arch: ModelArch) -> list[str]:
    return list(layer_shapes_for(arch))


def bits_for_layer(name: str, quant_mode: QuantMode) -> int:
    if quant_mode == QuantMode.INT8:
        return 8
    if quant_mode == QuantMode.INT4:
        return 4
    # Mixed precision keeps stem, router, output head, and compact spatial encoder in signed INT8.
    return 8 if (name in ("stem", "router", "head") or name.startswith("enc_")) else 4


@dataclass(frozen=True)
class LinearLayer:
    w: list[list[float]]  # [rows][cols]
    b: list[float]        # [rows]


@dataclass(frozen=True)
class QuantLinear:
    name: str
    rows: int
    cols: int
    bits: int
    q: list[int]          # flat row-major, [-127, 127] or [-7, 7]
    scales: list[float]   # float32-rounded per-row scales
    bias_q: list[int]     # int32 Q16.16

    def dequantize(self) -> LinearLayer:
        w: list[list[float]] = []
        for r in range(self.rows):
            s = self.scales[r]
            base = r * self.cols
            w.append([self.q[base + c] * s for c in range(self.cols)])
        b = [bq / AFQW_BIAS_SCALE for bq in self.bias_q]
        return LinearLayer(w, b)


@dataclass(frozen=True)
class AfqwModel:
    camera_id: str
    lens_id: str
    quant_mode: QuantMode
    input_shape: dict[str, Any]
    arch: ModelArch
    quant_layers: dict[str, QuantLinear]
    raw_bytes_len: int
    sha256: str
    calibration: SigmaCalibration = field(default_factory=SigmaCalibration)
    feat_norm: dict[str, list[float]] | None = None

    def dequantized_layers(self) -> dict[str, LinearLayer]:
        return {k: v.dequantize() for k, v in self.quant_layers.items()}


def align_up8(n: int) -> int:
    return (n + (AFQW_ALIGN - 1)) & ~(AFQW_ALIGN - 1)


def _round_half_away(v: float) -> int:
    return int(math.floor(v + 0.5)) if v >= 0.0 else -int(math.floor(-v + 0.5))


def _to_f32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", v))[0]


def quantize_linear(name: str, layer: LinearLayer, bits: int) -> QuantLinear:
    if bits not in (4, 8):
        raise ContainerError(f"unsupported bitwidth {bits} for layer '{name}'")
    qmax = 127 if bits == 8 else 7
    rows = len(layer.w)
    cols = len(layer.w[0]) if rows else 0
    q_flat: list[int] = []
    scales: list[float] = []
    for row in layer.w:
        if not all(math.isfinite(v) for v in row):
            raise ContainerError(f"non-finite weight in layer '{name}'")
        max_abs = max((abs(v) for v in row), default=0.0)
        s = _to_f32(max(max_abs / qmax, 1e-8))
        scales.append(s)
        for v in row:
            qv = _round_half_away(v / s)
            q_flat.append(-qmax if qv < -qmax else (qmax if qv > qmax else qv))
    bias_q: list[int] = []
    for bv in layer.b:
        if not math.isfinite(bv):
            raise ContainerError(f"non-finite bias in layer '{name}'")
        bq = _round_half_away(bv * AFQW_BIAS_SCALE)
        bias_q.append(I32_MIN_SYM if bq < I32_MIN_SYM else (I32_MAX_SYM if bq > I32_MAX_SYM else bq))
    return QuantLinear(name, rows, cols, bits, q_flat, scales, bias_q)


def compute_afqw_crc32(buf: bytes) -> int:
    if len(buf) < 16:
        return zlib.crc32(buf) & 0xFFFFFFFF
    c = zlib.crc32(buf[:12])
    c = zlib.crc32(b"\x00\x00\x00\x00", c)
    return zlib.crc32(buf[16:], c) & 0xFFFFFFFF


def _pack_weights(ql: QuantLinear) -> bytes:
    if ql.bits == 8:
        return struct.pack(f"<{len(ql.q)}b", *ql.q)
    out = bytearray((len(ql.q) + 1) // 2)
    for i, qv in enumerate(ql.q):
        nib = (qv + 8) & 0x0F  # [-7, 7] -> [1, 15]; 0 is forbidden (-8)
        if i & 1:
            out[i >> 1] |= nib << 4
        else:
            out[i >> 1] = nib
    return bytes(out)


def _unpack_weights(raw: bytes, count: int, bits: int, name: str) -> list[int]:
    if bits == 8:
        if len(raw) != count:
            raise ContainerError(f"layer '{name}': expected {count} int8 bytes, got {len(raw)}")
        vals = list(struct.unpack(f"<{count}b", raw))
        if any(v == -128 for v in vals):
            raise ContainerError(f"layer '{name}': forbidden asymmetric int8 value -128")
        return vals
    expected = (count + 1) // 2
    if len(raw) != expected:
        raise ContainerError(f"layer '{name}': expected {expected} int4 bytes, got {len(raw)}")
    vals = []
    for i in range(count):
        nib = (raw[i >> 1] >> 4) & 0x0F if (i & 1) else (raw[i >> 1] & 0x0F)
        if nib == 0:
            raise ContainerError(f"layer '{name}': forbidden asymmetric int4 value -8")
        vals.append(nib - 8)
    return vals


def encode_afqw(
    profile: CameraProfile,
    arch: ModelArch,
    quant_mode: QuantMode,
    layers: Mapping[str, LinearLayer],
    *,
    calibration: SigmaCalibration | None = None,
    feat_norm: Mapping[str, Sequence[float]] | None = None,
) -> tuple[bytes, dict[str, QuantLinear]]:
    if calibration is not None:
        calibration.validate()
    if feat_norm is not None:
        fm = [float(v) for v in feat_norm.get("mean", ())]
        fs = [float(v) for v in feat_norm.get("std", ())]
        if len(fm) != arch.in_dim or len(fs) != arch.in_dim:
            raise ContainerError(f"feat_norm length must match arch.in_dim={arch.in_dim}")
        if any(not math.isfinite(v) for v in fm) or any(not math.isfinite(v) or v <= 0.0 for v in fs):
            raise ContainerError("feat_norm requires finite mean and strictly positive finite std")
    payload = bytearray()
    descs: list[dict[str, Any]] = []
    qlayers: dict[str, QuantLinear] = {}

    def append_aligned(blob: bytes) -> tuple[int, int]:
        off = len(payload)
        payload.extend(blob)
        pad = align_up8(len(payload)) - len(payload)
        if pad:
            payload.extend(b"\x00" * pad)
        return off, len(blob)

    for name in layer_names_for(arch):
        ql = quantize_linear(name, layers[name], bits_for_layer(name, quant_mode))
        qlayers[name] = ql
        w_off, w_len = append_aligned(_pack_weights(ql))
        s_off, s_len = append_aligned(struct.pack(f"<{ql.rows}f", *ql.scales))
        b_off, b_len = append_aligned(struct.pack(f"<{ql.rows}i", *ql.bias_q))
        descs.append({
            "name": name,
            "rows": ql.rows,
            "cols": ql.cols,
            "bits": ql.bits,
            "w_offset": w_off,
            "w_bytes": w_len,
            "s_offset": s_off,
            "s_bytes": s_len,
            "b_offset": b_off,
            "b_bytes": b_len,
        })

    meta: dict[str, Any] = {
        "schema": "afqw/v1",
        "camera_id": profile.camera_id,
        "lens_id": profile.lens.lens_id,
        "model_family": str(arch.family),
        "quant_mode": str(quant_mode),
        "input_shape": input_shape_descriptor(profile, arch.family),
        "arch": arch.to_dict(),
        "tensors": descs,
    }
    if calibration is not None and (
        calibration.mode != SigmaCalMode.NONE or calibration.loss_kind != "laplace"
    ):
        meta["calibration"] = calibration.to_dict()
    if feat_norm is not None:
        meta["feat_norm"] = {
            "mean": [float(v) for v in feat_norm["mean"]],
            "std": [float(v) for v in feat_norm["std"]],
        }
    meta_bytes = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload_offset = align_up8(AFQW_HEADER_BYTES + len(meta_bytes))
    meta_pad = b"\x00" * (payload_offset - (AFQW_HEADER_BYTES + len(meta_bytes)))
    total_bytes = payload_offset + len(payload)
    if total_bytes > AFQW_MAX_BYTES:
        raise ContainerError(f"AFQW container exceeds {AFQW_MAX_BYTES} bytes ({total_bytes})")
    flags = AFQW_FLAG_HAS_MOE_ROUTER if arch.is_moe else 0
    header = struct.pack(
        "<4sHHIIIIII",
        AFQW_MAGIC, AFQW_VERSION, flags, total_bytes, 0,
        len(meta_bytes), payload_offset, len(descs), 0,
    )
    raw = bytearray(header + meta_bytes + meta_pad + bytes(payload))
    crc = compute_afqw_crc32(bytes(raw))
    struct.pack_into("<I", raw, 12, crc)
    return bytes(raw), qlayers


def load_afqw(path: Path) -> AfqwModel:
    if not path.is_file():
        raise FileNotFoundError(f"weights file not found: {path}")
    st_size = path.stat().st_size
    if st_size < AFQW_HEADER_BYTES or st_size > AFQW_MAX_BYTES:
        raise ContainerError(f"{path}: invalid AFQW byte length {st_size}")
    raw = path.read_bytes()
    if len(raw) < AFQW_HEADER_BYTES or len(raw) > AFQW_MAX_BYTES:
        raise ContainerError(f"{path}: invalid AFQW byte length {len(raw)}")
    magic, ver, flags, total, crc, meta_len, pay_off, n_tensors, reserved = struct.unpack_from(
        "<4sHHIIIIII", raw, 0
    )
    if magic != AFQW_MAGIC:
        raise ContainerError(f"{path}: bad magic {magic!r} (expected {AFQW_MAGIC!r})")
    if ver != AFQW_VERSION:
        raise ContainerError(f"{path}: unsupported AFQW version {ver}")
    if reserved != 0 or (flags & ~AFQW_FLAG_HAS_MOE_ROUTER) != 0:
        raise ContainerError(f"{path}: invalid flags={flags} or reserved={reserved}")
    if total != len(raw) or total % AFQW_ALIGN != 0:
        raise ContainerError(f"{path}: total_bytes={total} mismatch/unaligned vs len={len(raw)}")
    actual_crc = compute_afqw_crc32(raw)
    if actual_crc != crc:
        raise ContainerError(f"{path}: CRC-32 mismatch (header={crc:#010x}, actual={actual_crc:#010x})")
    if pay_off != align_up8(AFQW_HEADER_BYTES + meta_len) or pay_off > total:
        raise ContainerError(f"{path}: invalid payload_offset={pay_off} for meta_len={meta_len}")
    if any(raw[AFQW_HEADER_BYTES + meta_len : pay_off]):
        raise ContainerError(f"{path}: non-zero metadata padding bytes")
    try:
        meta = json.loads(raw[AFQW_HEADER_BYTES : AFQW_HEADER_BYTES + meta_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ContainerError(f"{path}: invalid metadata JSON: {exc}") from exc
    if not isinstance(meta, dict) or meta.get("schema") != "afqw/v1":
        got = meta.get("schema") if isinstance(meta, dict) else type(meta).__name__
        raise ContainerError(f"{path}: unexpected metadata schema {got!r}")

    try:
        family = ModelFamily(meta["model_family"])
        quant_mode = QuantMode(meta["quant_mode"])
        ad = meta["arch"]
        arch_kind = ArchKind(str(ad.get("arch_kind", "mlp")))
        loss_kind = str(LossKind(str(ad.get("loss_kind", "laplace"))))
        moe_init = str(MoeInitMode(str(ad.get("moe_init", "cold"))))
        feature_mode = str(FeatureMode(str(ad.get("feature_mode", "physics"))))
        anchor_mode = str(ad.get("anchor_mode", "legacy_2m"))
        if anchor_mode != "legacy_2m":
            from af_gate4 import SceneAnchorMode
            anchor_mode = str(SceneAnchorMode(anchor_mode))
        arch = ModelArch(
            family=family,
            in_dim=int(ad["in_dim"]),
            hidden_dim=int(ad["hidden_dim"]),
            expert_dim=int(ad["expert_dim"]),
            out_dim=int(ad["out_dim"]),
            num_experts=int(ad["num_experts"]),
            top_k=int(ad["top_k"]),
            defocus_scale_um=float(ad["defocus_scale_um"]),
            arch_kind=arch_kind,
            afds_kind=str(ad.get("afds_kind", "")),
            spatial_shape=tuple(int(v) for v in ad.get("spatial_shape", ())),
            cond_dim=int(ad.get("cond_dim", 6)),
            base_c=int(ad.get("base_c", 0)),
            loss_kind=loss_kind,
            student_t_df=float(ad.get("student_t_df", 4.0)),
            residual_anchor=bool(ad.get("residual_anchor", False)),
            moe_init=moe_init,
            unit_gate_top1=bool(ad.get("unit_gate_top1", False)),
            feature_mode=feature_mode,
            anchor_mode=anchor_mode,
        )
        if arch.arch_kind == ArchKind.PHYSICS_RES:
            physics_res_encoder_spec(
                arch.afds_kind, arch.spatial_shape, arch.base_c, arch.cond_dim,
                feature_mode=arch.feature_mode,
            )
    except (KeyError, TypeError, ValueError) as exc:
        raise ContainerError(f"{path}: malformed arch metadata: {exc}") from exc
    out_ok = (
        (arch.out_dim == OUT_DIM)
        if arch.arch_kind == ArchKind.MLP
        else (
            arch.out_dim in (2, OUT_DIM)
            or (arch.afds_kind == "subject_occ" and arch.out_dim == SUBJECT_OCC_OUT_DIM)
            or (arch.afds_kind == "policy" and arch.out_dim == POLICY_OUT_DIM)
            or (arch.afds_kind == "cross_zone_rel" and arch.out_dim == CROSS_ZONE_OUT_DIM)
            or (arch.afds_kind == "sem_target_2d" and arch.out_dim == SEM_TARGET_OUT_DIM)
        )
    )
    exp_ok = arch.expert_dim > 0 if (arch.is_moe or arch.arch_kind == ArchKind.PHYSICS_RES) else True
    if (
        arch.in_dim <= 0
        or arch.hidden_dim <= 0
        or not out_ok
        or arch.num_experts < 1
        or not (1 <= arch.top_k <= arch.num_experts)
        or not exp_ok
        or not math.isfinite(arch.defocus_scale_um)
        or arch.defocus_scale_um <= 0.0
        or not math.isfinite(arch.student_t_df)
        or arch.student_t_df <= 1.0
    ):
        raise ContainerError(f"{path}: invalid arch dimensions {arch!r}")
    if bool(flags & AFQW_FLAG_HAS_MOE_ROUTER) != arch.is_moe:
        raise ContainerError(f"{path}: HAS_MOE_ROUTER flag disagrees with family '{arch.family}'")

    descs = meta.get("tensors")
    if not isinstance(descs, list) or len(descs) != n_tensors:
        raise ContainerError(f"{path}: tensor count mismatch")
    payload = raw[pay_off:]
    qlayers: dict[str, QuantLinear] = {}

    def slice_checked(off: int, length: int, label: str) -> bytes:
        if off < 0 or length < 0 or off % AFQW_ALIGN != 0 or off + length > len(payload):
            raise ContainerError(f"{path}: OOB/unaligned {label} slice ({off}, {length})")
        return payload[off : off + length]

    for d in descs:
        if not isinstance(d, dict):
            raise ContainerError(f"{path}: tensor descriptor must be an object")
        try:
            name = str(d["name"])
            rows, cols, bits = int(d["rows"]), int(d["cols"]), int(d["bits"])
            w_off, w_len = int(d["w_offset"]), int(d["w_bytes"])
            s_off, s_len = int(d["s_offset"]), int(d["s_bytes"])
            b_off, b_len = int(d["b_offset"]), int(d["b_bytes"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ContainerError(f"{path}: malformed tensor descriptor: {exc}") from exc
        if name in qlayers:
            raise ContainerError(f"{path}: duplicate tensor '{name}'")
        if rows <= 0 or cols <= 0 or bits not in (4, 8):
            raise ContainerError(f"{path}: invalid tensor shape/bits for '{name}'")
        wb = slice_checked(w_off, w_len, f"{name}.w")
        sb = slice_checked(s_off, s_len, f"{name}.s")
        bb = slice_checked(b_off, b_len, f"{name}.b")
        if len(sb) != rows * 4 or len(bb) != rows * 4:
            raise ContainerError(f"{path}: scale/bias byte length mismatch for '{name}'")
        scales = list(struct.unpack(f"<{rows}f", sb))
        if any(not math.isfinite(s) or s <= 0.0 for s in scales):
            raise ContainerError(f"{path}: non-positive or non-finite scale in '{name}'")
        bias_q = list(struct.unpack(f"<{rows}i", bb))
        q = _unpack_weights(wb, rows * cols, bits, name)
        qlayers[name] = QuantLinear(name, rows, cols, bits, q, scales, bias_q)

    expected_shapes = layer_shapes_for(arch)
    if set(qlayers) != set(expected_shapes):
        raise ContainerError(f"{path}: tensor names {sorted(qlayers)} != {sorted(expected_shapes)}")
    for name, (er, ec) in expected_shapes.items():
        ql = qlayers[name]
        if (ql.rows, ql.cols) != (er, ec):
            raise ContainerError(
                f"{path}: tensor '{name}' shape ({ql.rows}, {ql.cols}) != expected ({er}, {ec})"
            )
    if not isinstance(meta.get("camera_id"), str) or not isinstance(meta.get("input_shape"), dict):
        raise ContainerError(f"{path}: missing camera_id or input_shape in metadata")
    cal = SigmaCalibration()
    if "calibration" in meta:
        try:
            cal = SigmaCalibration.from_dict(meta["calibration"])
        except OracleLeakageError:
            raise
        except (TypeError, ValueError) as exc:
            raise ContainerError(f"{path}: malformed calibration metadata: {exc}") from exc
    fnorm: dict[str, list[float]] | None = None
    if "feat_norm" in meta:
        raw_fn = meta["feat_norm"]
        if not isinstance(raw_fn, dict):
            raise ContainerError(f"{path}: feat_norm must be a JSON object")
        try:
            fm = [float(v) for v in raw_fn["mean"]]
            fs = [float(v) for v in raw_fn["std"]]
        except (KeyError, TypeError, ValueError) as exc:
            raise ContainerError(f"{path}: malformed feat_norm: {exc}") from exc
        if (
            len(fm) != arch.in_dim
            or len(fs) != arch.in_dim
            or any(not math.isfinite(v) for v in fm)
            or any(not math.isfinite(v) or v <= 0.0 for v in fs)
        ):
            raise ContainerError(f"{path}: invalid feat_norm values/length")
        fnorm = {"mean": fm, "std": fs}
    return AfqwModel(
        camera_id=str(meta["camera_id"]),
        lens_id=str(meta.get("lens_id", "")),
        quant_mode=quant_mode,
        input_shape=dict(meta["input_shape"]),
        arch=arch,
        quant_layers=qlayers,
        raw_bytes_len=len(raw),
        sha256=hashlib.sha256(raw).hexdigest(),
        calibration=cal,
        feat_norm=fnorm,
    )


def _matvec(layer: LinearLayer, x: Sequence[float], relu: bool = False) -> list[float]:
    out: list[float] = []
    for row, bv in zip(layer.w, layer.b):
        acc = bv + math.fsum(a * b for a, b in zip(row, x))
        out.append(acc if (not relu or acc > 0.0) else 0.0)
    return out


def softmax(logits: Sequence[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    inv = 1.0 / sum(exps)
    return [e * inv for e in exps]


def forward_reference(
    arch: ModelArch,
    layers: Mapping[str, LinearLayer],
    x: Sequence[float],
) -> tuple[list[float], list[int]]:
    """Deterministic reference forward pass returning (outputs, active_experts)."""
    if arch.arch_kind != ArchKind.MLP:
        raise ValueError(
            f"forward_reference expects arch_kind='mlp' (got '{arch.arch_kind}'); "
            "use train.forward_physics_res_jax for spatial physics-residual models"
        )
    if len(x) != arch.in_dim:
        raise ValueError(f"input length {len(x)} != arch.in_dim {arch.in_dim}")
    h1 = _matvec(layers["stem"], x, relu=True)
    if not arch.is_moe:
        h2 = _matvec(layers["body"], h1, relu=True)
        return _matvec(layers["head"], h2, relu=False), [0]
    probs = softmax(_matvec(layers["router"], h1, relu=False))
    ranked = sorted(range(arch.num_experts), key=lambda i: (-probs[i], i))[: arch.top_k]
    if arch.top_k == 1:
        # Switch-Transformer unnormalized gate (or unit gate for warm-upcycled MoE).
        inv_w = 1.0
    else:
        w_sum = sum(probs[i] for i in ranked)
        inv_w = 1.0 / w_sum if w_sum > 1e-12 else 1.0 / len(ranked)
    h2 = list(h1)  # residual skip stabilizes sparse expert routing
    for e in ranked:
        gate = 1.0 if (arch.top_k == 1 and arch.unit_gate_top1) else (probs[e] * inv_w)
        mid = _matvec(layers[f"expert_{e}_fc1"], h1, relu=True)
        e_out = _matvec(layers[f"expert_{e}_fc2"], mid, relu=False)
        for j in range(arch.hidden_dim):
            h2[j] += gate * e_out[j]
    return _matvec(layers["head"], h2, relu=False), ranked


# ---------------------------------------------------------------------------
# Atomic I/O & deterministic offline smoke-fixture shard generator
# ---------------------------------------------------------------------------


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True) + "\n")


def _render_smoke_frame(
    rng: random.Random,
    w: int,
    h: int,
    blur_px: float,
    freq: float,
    phase: float,
    noise_std: float,
    cx: float,
    cy: float,
) -> list[list[float]]:
    atten = math.exp(-0.35 * blur_px * blur_px)
    frame: list[list[float]] = []
    for y in range(h):
        ny = (y + 0.5) / h
        row: list[float] = []
        for x in range(w):
            nx = (x + 0.5) / w
            edge = 0.5 + 0.35 * math.tanh((nx - cx) * (8.0 / (1.0 + blur_px)))
            tex = 0.25 * atten * math.sin(2.0 * math.pi * freq * nx + phase) * math.cos(
                math.pi * (ny - cy)
            )
            v = max(0.0, min(1.0, edge + tex + rng.gauss(0.0, noise_std)))
            row.append(round(v, 4))
        frame.append(row)
    return frame


def generate_smoke_shards(
    profile: CameraProfile,
    out_dir: Path,
    *,
    seed: int = DEFAULT_SEED,
    num_samples: int = 64,
    include_partial_masks: bool = True,
    sources_label: str = "synthetic_smoke",
) -> dict[str, Any]:
    """Generate deterministic, offline, physically grounded JSONL fixture shards."""
    if num_samples < 4:
        raise ValueError(f"--samples must be >= 4 (got {num_samples})")
    rng = random.Random(seed)
    n_val = max(2, num_samples // 4)
    n_train = num_samples - n_val
    ev_ladder = (12.0, 6.0, 2.0, 0.0, -2.0, -4.0)
    gx, gy = _lv_grid(profile)
    fw, fh = gx * 2, gy * 2
    k_pd = profile.k_pd_um_per_px()
    half_dof = profile.half_dof_um()
    act = profile.lens.actuator
    scale = profile.defocus_scale_um()

    def make_record(idx: int, split: str) -> dict[str, Any]:
        ev = ev_ladder[idx % len(ev_ladder)]
        ap = profile.lens.min_f_number
        iso = min(25600.0, max(100.0, 100.0 * (2.0 ** max(0.0, 6.0 - ev))))
        exp_us = min(40_000.0, max(500.0, 2000.0 * (2.0 ** max(0.0, (4.0 - ev) * 0.5))))
        defocus_um = rng.uniform(-0.8 * scale, 0.8 * scale)
        depth_m = max(profile.lens.min_focus_distance_mm / 1000.0 + 0.05, rng.uniform(0.35, 8.0))
        noise_std = min(0.18, 0.008 + 0.012 * profile.sensor.read_noise_e * (2.0 ** max(0.0, (2.0 - ev) * 0.45)))
        cx = rng.uniform(0.25, 0.75)
        cy = rng.uniform(0.25, 0.75)
        freq = rng.uniform(1.5, 3.5)
        ph = rng.uniform(0.0, 2.0 * math.pi)
        delta_step = 4.0 if (idx % 2 == 0) else -4.0
        coc0_px = abs(defocus_um) / (ap * profile.sensor.pixel_pitch_um)
        coc1_px = abs(defocus_um - delta_step * profile.lens.um_per_step) / (ap * profile.sensor.pixel_pitch_um)
        f0 = _render_smoke_frame(rng, fw, fh, min(4.0, coc0_px * 0.25), freq, ph, noise_std, cx, cy)
        f1 = _render_smoke_frame(rng, fw, fh, min(4.0, coc1_px * 0.25), freq, ph, noise_std, cx, cy)
        margin = 5 if (act.pos_max - act.pos_min) >= 10 else 0
        cmd_step = rng.randint(act.pos_min + margin, act.pos_max - margin)
        gyro = rng.uniform(0.0, 0.08)

        obs: dict[str, Any] = {
            "lv_frames": [f0, f1],
            "delta_step": delta_step,
            "cdaf_fv_hi": round(math.exp(-0.25 * min(6.0, coc0_px)) + noise_std, 4),
            "cdaf_fv_lo": round(math.exp(-0.08 * min(6.0, coc0_px)) + noise_std, 4),
            "cdaf_luma": 0.5,
            "cdaf_noise_floor": round(noise_std, 4),
            "commanded_step": cmd_step,
            "motor_dir": 1 if delta_step > 0 else -1,
            "ev": ev,
            "iso": round(iso, 1),
            "exposure_us": round(exp_us, 1),
            "aperture_f": ap,
            "focal_length_mm": profile.lens.focal_length_mm,
            "coadded_frames": 1,
            "gyro_rad_s": round(gyro, 4),
            "roi_norm": [round(cx, 3), round(cy, 3)],
        }
        mask = ValidMask.DEFOCUS | ValidMask.DFD_PAIR | ValidMask.EXIF_META

        if profile.has_phase:
            # Omit phase on occasional off-PDAF-ROI samples when partial masks enabled.
            has_pd = not (include_partial_masks and profile.phase_detect.coverage_frac < 0.8 and idx % 11 == 10)
            if has_pd:
                sl = profile.phase_detect.strip_len
                clip = profile.phase_detect.adc_clip
                disp_px = max(-6.0, min(6.0, defocus_um / max(k_pd, 1e-6)))
                pd_noise = noise_std / math.sqrt(max(0.25, profile.phase_detect.pair_density * 16.0))
                base_l: list[int] = []
                base_r: list[int] = []
                for i in range(sl):
                    xl = (i - 0.5 * sl) / 8.0
                    xr = (i - disp_px - 0.5 * sl) / 8.0
                    sl_v = 0.45 + 0.25 * math.tanh(xl) + 0.15 * math.sin(1.7 * xl + ph) + rng.gauss(0.0, pd_noise)
                    sr_v = 0.45 + 0.25 * math.tanh(xr) + 0.15 * math.sin(1.7 * xr + ph) + rng.gauss(0.0, pd_noise)
                    base_l.append(max(0, min(clip, int(round(sl_v * clip)))))
                    base_r.append(max(0, min(clip, int(round(sr_v * clip)))))
                obs["phase_l"] = base_l
                obs["phase_r"] = base_r
                mask |= ValidMask.PHASE_OBS

        gt: dict[str, Any] = {"defocus_um": round(defocus_um, 4)}
        if not include_partial_masks or idx % 3 != 0:
            gt["depth_m"] = round(depth_m, 4)
            mask |= ValidMask.DEPTH_METRIC
        if not include_partial_masks or idx % 4 != 1:
            gt["fg_prob"] = 1.0 if abs(cx - 0.5) < 0.18 else 0.0
            mask |= ValidMask.FG_MASK
        if not include_partial_masks or idx % 5 != 2:
            gt["subject_box"] = [round(cx, 3), round(cy, 3), 0.2, 0.3]
            mask |= ValidMask.SUBJECT_BOX
        if not include_partial_masks or idx % 2 == 0:
            gt["teacher_defocus_um"] = round(defocus_um + rng.gauss(0.0, 0.25 * half_dof), 4)
            gt["teacher_sigma_um"] = round(max(1.0, 0.5 * half_dof * (1.0 + 3.0 * noise_std)), 4)
            mask |= ValidMask.TEACHER_PRIOR
        if not include_partial_masks or idx % 3 != 2:
            gt["reliable"] = 1.0 if noise_std < 0.10 else 0.0
            mask |= ValidMask.CONFIDENCE
        if idx % 4 == 0:
            mask |= ValidMask.NATIVE_RAW

        return {
            "sample_id": f"smoke_{profile.camera_id}_{split}_{idx:05d}",
            "camera_id": profile.camera_id,
            "split": split,
            "valid_mask": int(mask),
            "obs": obs,
            "gt": gt,
        }

    shards_meta: list[dict[str, Any]] = []
    for split, count in (("corpus_train", n_train), ("corpus_val", n_val)):
        fname = f"{split}_0000.jsonl"
        lines = [
            json.dumps(make_record(i, split), sort_keys=True, separators=(",", ":"))
            for i in range(count)
        ]
        blob = ("\n".join(lines) + "\n").encode("utf-8")
        atomic_write_bytes(out_dir / fname, blob)
        shards_meta.append({
            "path": fname,
            "split": split,
            "num_samples": count,
            "byte_len": len(blob),
            "sha256": hashlib.sha256(blob).hexdigest(),
        })

    manifest = {
        "schema_version": "af-corpus-manifest/v1",
        "camera_id": profile.camera_id,
        "lens_id": profile.lens.lens_id,
        "profile_source": profile.source,
        "seed": seed,
        "is_synthetic_smoke": True,
        "sources": sources_label,
        "valid_mask_bits": DEFAULT_VALID_MASK_BITS,
        "shards": shards_meta,
    }
    atomic_write_json(out_dir / "corpus_manifest.json", manifest)
    report = {
        "schema_version": "af-fetch-report/v1",
        "mode": "synthetic_smoke",
        "camera_id": profile.camera_id,
        "lens_id": profile.lens.lens_id,
        "profile_source": profile.source,
        "has_phase": profile.has_phase,
        "cfa_pattern": str(profile.sensor.cfa_pattern),
        "stabilization": str(profile.stabilization),
        "seed": seed,
        "sources": sources_label,
        "out_dir": str(out_dir),
        "train_samples": n_train,
        "val_samples": n_val,
        "total_samples": num_samples,
        "skip_counts": {r.value: 0 for r in SkipReason},
        "shards": shards_meta,
    }
    atomic_write_json(out_dir / "pipeline_report.json", report)
    return report


def format_fetch_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        f"# AF Data Fetch Report (`{report['camera_id']}`)",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Mode | `{report['mode']}` |",
        f"| Camera / Lens | `{report['camera_id']}` / `{report.get('lens_id', '-')}` |",
        f"| Profile source | `{report.get('profile_source', '-')}` |",
        f"| Phase channel | `{report.get('has_phase', '-')}` |",
        f"| CFA / Stabilization | `{report.get('cfa_pattern', '-')}` / `{report.get('stabilization', '-')}` |",
        f"| Seed | `{report['seed']}` |",
        f"| Sources | `{report['sources']}` |",
        f"| Train / Val / Total | `{report.get('train_samples', '-')}` / `{report.get('val_samples', '-')}` / `{report.get('total_samples', '-')}` |",
        f"| Output dir | `{report['out_dir']}` |",
        "",
    ]
    return "\n".join(lines)


def _cli(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(description="Shared AF profile & offline smoke-shard helper.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_smoke = sub.add_parser("generate-smoke", help="Write deterministic offline JSONL fixture shards.")
    p_smoke.add_argument("--camera", default="ricoh_gr4")
    p_smoke.add_argument("--lens", default=None)
    p_smoke.add_argument("--focal-length-mm", type=float, default=None)
    p_smoke.add_argument("--out-dir", required=True, type=Path)
    p_smoke.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_smoke.add_argument("--samples", type=int, default=64)
    p_smoke.add_argument("--sources", default="synthetic_smoke")
    p_smoke.add_argument("--json-out", type=Path, default=None)
    p_smoke.add_argument("--md-out", type=Path, default=None)

    p_wrap = sub.add_parser("summarize-fetch", help="Emit fetch_report.{json,md} after gr-af-data run.")
    p_wrap.add_argument("--camera", required=True)
    p_wrap.add_argument("--out-dir", required=True, type=Path)
    p_wrap.add_argument("--seed", type=int, required=True)
    p_wrap.add_argument("--sources", default="default")
    p_wrap.add_argument("--purge-raw", action="store_true")
    p_wrap.add_argument("--json-out", type=Path, required=True)
    p_wrap.add_argument("--md-out", type=Path, required=True)

    p_list = sub.add_parser("list-cameras", help="Print available camera and lens presets as JSON.")
    p_list.add_argument("--camera", default=None)

    args = ap.parse_args(list(argv))
    try:
        if args.cmd == "generate-smoke":
            prof = load_camera_profile(args.camera, lens=args.lens, focal_length_mm=args.focal_length_mm)
            rep = generate_smoke_shards(
                prof, args.out_dir, seed=args.seed, num_samples=args.samples, sources_label=args.sources
            )
            j_out = args.json_out or (args.out_dir / "fetch_report.json")
            m_out = args.md_out or (args.out_dir / "fetch_report.md")
            atomic_write_json(j_out, rep)
            md = format_fetch_markdown(rep)
            atomic_write_text(m_out, md)
            print(md, end="")
            return 0
        if args.cmd == "summarize-fetch":
            prof = load_camera_profile(args.camera)
            pr_path = args.out_dir / "pipeline_report.json"
            pr = json.loads(pr_path.read_text("utf-8")) if pr_path.is_file() else {}
            rep = {
                "schema_version": "af-fetch-report/v1",
                "mode": "gr-af-data",
                "camera_id": prof.camera_id,
                "lens_id": prof.lens.lens_id,
                "profile_source": prof.source,
                "has_phase": prof.has_phase,
                "cfa_pattern": str(prof.sensor.cfa_pattern),
                "stabilization": str(prof.stabilization),
                "seed": args.seed,
                "sources": args.sources,
                "purge_raw": bool(args.purge_raw),
                "out_dir": str(args.out_dir),
                "train_samples": pr.get("train_samples"),
                "val_samples": pr.get("val_samples"),
                "total_samples": pr.get("total_samples"),
                "skip_counts": pr.get("skip_counts", {}),
                "pipeline_report": str(pr_path) if pr_path.is_file() else None,
            }
            atomic_write_json(args.json_out, rep)
            md = format_fetch_markdown(rep)
            atomic_write_text(args.md_out, md)
            print(md, end="")
            return 0
        if args.camera:
            print(json.dumps(load_camera_profile(args.camera).to_dict(), indent=2, sort_keys=True))
        else:
            print(json.dumps({
                "cameras": sorted(BUILTIN_PROFILES),
                "lenses": sorted(BUILTIN_LENSES),
            }, indent=2, sort_keys=True))
        return 0
    except (ProfileError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(_cli(sys.argv[1:]))
