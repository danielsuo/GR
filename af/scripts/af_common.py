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
from dataclasses import asdict, dataclass, replace
from enum import IntFlag, StrEnum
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
from typing import Any, Mapping, Sequence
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

HOLDOUT_SPLIT_NAMES = frozenset({"holdout", "locked_holdout", "test_holdout"})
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
                    10.0, 1.0, 0.75, 1000.0, 0.0, False,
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


def load_camera_profile(
    spec: str,
    *,
    repo_root: Path = REPO_ROOT,
    lens: str | None = None,
    focal_length_mm: float | None = None,
) -> CameraProfile:
    """Resolve a camera preset or `.toml` path, preferring `af/profiles/<id>.toml`."""
    if not spec or not spec.strip():
        raise ProfileError("--camera must be non-empty")
    spec = spec.strip()
    if spec.endswith(".toml") or "/" in spec or "\\" in spec:
        profile = parse_profile_toml(Path(spec))
    else:
        toml_path = repo_root / "af" / "profiles" / f"{spec}.toml"
        if toml_path.is_file():
            profile = parse_profile_toml(toml_path, fallback_id=spec)
        elif spec in BUILTIN_PROFILES:
            profile = BUILTIN_PROFILES[spec]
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
    return AfSample(
        sample_id=str(rec.get("sample_id", "")),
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
) -> LoadedDataset:
    """Load `.jsonl` (and optional `.npz`) shards with typed `SkipReason` logging."""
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
            rel = entry.get("path") or entry.get("file") if isinstance(entry, dict) else entry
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
            if p.is_file() and p.suffix in (".jsonl", ".npz")
        )

    train: list[AfSample] = []
    val: list[AfSample] = []
    shards_read = 0
    checked = 0

    def ingest(rec: Any) -> None:
        nonlocal checked
        if isinstance(rec, dict) and isinstance(rec.get("obs"), dict):
            checked += 1
        res = _parse_record(rec, profile, family, bit_map, allow_holdout=allow_holdout)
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

    for sp in shard_paths:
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
# Model architecture sizing, quantization, AFQW v1 container & forward pass
# ---------------------------------------------------------------------------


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

    @property
    def is_moe(self) -> bool:
        return self.family == ModelFamily.MOE

    def param_counts(self) -> tuple[int, int]:
        """Return (active_params, total_params)."""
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
        return align_up8(slots * 4)

    def to_dict(self) -> dict[str, Any]:
        ap, tp = self.param_counts()
        am, tm = self.mac_counts()
        return {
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
    if not arch.is_moe:
        return {
            "stem": (arch.hidden_dim, arch.in_dim),
            "body": (arch.hidden_dim, arch.hidden_dim),
            "head": (arch.out_dim, arch.hidden_dim),
        }
    shapes: dict[str, tuple[int, int]] = {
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
    # Mixed precision keeps stem, router, and output head in signed INT8.
    return 8 if name in ("stem", "router", "head") else 4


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
) -> tuple[bytes, dict[str, QuantLinear]]:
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

    meta = {
        "schema": "afqw/v1",
        "camera_id": profile.camera_id,
        "lens_id": profile.lens.lens_id,
        "model_family": str(arch.family),
        "quant_mode": str(quant_mode),
        "input_shape": input_shape_descriptor(profile, arch.family),
        "arch": arch.to_dict(),
        "tensors": descs,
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
        arch = ModelArch(
            family=family,
            in_dim=int(ad["in_dim"]),
            hidden_dim=int(ad["hidden_dim"]),
            expert_dim=int(ad["expert_dim"]),
            out_dim=int(ad["out_dim"]),
            num_experts=int(ad["num_experts"]),
            top_k=int(ad["top_k"]),
            defocus_scale_um=float(ad["defocus_scale_um"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ContainerError(f"{path}: malformed arch metadata: {exc}") from exc
    if (
        arch.in_dim <= 0
        or arch.hidden_dim <= 0
        or arch.out_dim != OUT_DIM
        or arch.num_experts < 1
        or not (1 <= arch.top_k <= arch.num_experts)
        or (arch.is_moe and arch.expert_dim <= 0)
        or not math.isfinite(arch.defocus_scale_um)
        or arch.defocus_scale_um <= 0.0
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
    return AfqwModel(
        camera_id=str(meta["camera_id"]),
        lens_id=str(meta.get("lens_id", "")),
        quant_mode=quant_mode,
        input_shape=dict(meta["input_shape"]),
        arch=arch,
        quant_layers=qlayers,
        raw_bytes_len=len(raw),
        sha256=hashlib.sha256(raw).hexdigest(),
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
    if len(x) != arch.in_dim:
        raise ValueError(f"input length {len(x)} != arch.in_dim {arch.in_dim}")
    h1 = _matvec(layers["stem"], x, relu=True)
    if not arch.is_moe:
        h2 = _matvec(layers["body"], h1, relu=True)
        return _matvec(layers["head"], h2, relu=False), [0]
    probs = softmax(_matvec(layers["router"], h1, relu=False))
    ranked = sorted(range(arch.num_experts), key=lambda i: (-probs[i], i))[: arch.top_k]
    if arch.top_k == 1:
        # Switch-Transformer unnormalized gate keeps top-1 router differentiable.
        inv_w = 1.0
    else:
        w_sum = sum(probs[i] for i in ranked)
        inv_w = 1.0 / w_sum if w_sum > 1e-12 else 1.0 / len(ranked)
    h2 = list(h1)  # residual skip stabilizes sparse expert routing
    for e in ranked:
        gate = probs[e] * inv_w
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
