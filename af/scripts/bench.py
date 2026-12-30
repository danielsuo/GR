#!/usr/bin/env python3
"""Camera-agnostic AF closed-loop, Pareto-frontier & model benchmarking suite.

Features:
  * Auto-discovers `af/profiles/<camera>.toml` (or explicit `.toml`), falling
    back cleanly to the 7 built-in camera presets (+ optional `--lens` and
    `--focal-length-mm` for interchangeable-lens & zoom bodies).
  * Strict 3-way split hygiene (`--split train|val|holdout`): refuses `holdout`
    unless `--confirm-holdout-audit` is passed, and unconditionally refuses
    `--tune` or `--alpha-grid` on `holdout` (and `--tune` on `val`).
  * Closed-loop multi-regime evaluation (nominal + domain-randomized tolerance
    sweep): invokes the real workspace `gr-sim` binary (`gr-sim-eval`) when
    available/supported (probing `--camera` support and converting
    `mWh -> mJ` via `1 mWh = 3,600 mJ`), with a clearly tagged deterministic
    `analytic_reference` physics simulator for offline `--no-build` runs or
    camera profiles not yet wired into `gr-sim`.
  * Exact 2D `(quality, lock_ms)` (unconstrained & false-lock-capped) and 3D
    `(quality, lock_ms, energy_mj)` Pareto frontiers and dominated hypervolume.
  * Optional `AFQW` v1 model inference microbenchmark: throughput, latency,
    active/total MACs, memory/RAM-budget fit, estimated target cycles/energy,
    and FP32-vs-quantized error (when `--checkpoint` is provided).
  * Baseline-vs-candidate regression diff table (intra-run and/or against a
    saved `--baseline bench_report.json`) with optional `--fail-on-regression`.

Pure Python 3.11+ standard library. License: MIT OR Apache-2.0.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from af_common import (  # noqa: E402
    DEFAULT_SEED,
    MWH_TO_MJ,
    REPO_ROOT,
    CameraProfile,
    ContainerError,
    LinearLayer,
    OracleLeakageError,
    PhaseDetectKind,
    ProfileError,
    StabilizationKind,
    atomic_write_json,
    atomic_write_text,
    forward_reference,
    load_afqw,
    load_camera_profile,
    load_shards,
    profile_toml_stem,
)

SCHEMA_VERSION = "af-bench-report/v1"
HV_REF_MISS_PCT = 100.0
HV_REF_LOCK_MS = 500.0
HV_REF_P95_MS = 1000.0
HV_REF_ENERGY_MJ = 500.0
DEFAULT_FALSE_LOCK_CAP_PCT = 1.0
ANTI_LASH_THRESHOLD_STEPS = 1.0

FROZEN_PRESETS: tuple[tuple[str, float], ...] = (
    ("rapid", 0.00),
    ("fast", 0.18),
    ("snappy", 0.36),
    ("canonical", 0.55),
    ("strict", 0.72),
    ("accurate", 0.86),
    ("precision", 1.00),
)

SPLIT_SEED_OFFSETS = {
    "train": 0,
    "val": 10_000_000,
    "holdout": 20_000_000,
}

STAB_GYRO_RESIDUAL = {
    StabilizationKind.NONE: 1.00,
    StabilizationKind.LENS_OIS: 0.25,
    StabilizationKind.IBIS: 0.20,
    StabilizationKind.IBIS_PLUS_OIS: 0.12,
}


@dataclass(frozen=True)
class RegimeSpec:
    regime_id: str
    ev: float
    contrast: float
    dist_lo_m: float
    dist_hi_m: float
    gyro_rad_s: float
    vel_m_s: float
    outlier_prob: float
    horiz_only: bool
    roi_area_frac: float
    start_near_peak: bool = False


REGIMES_14: tuple[RegimeSpec, ...] = (
    RegimeSpec("bright_daylight", 12.0, 0.75, 0.8, 12.0, 0.02, 0.0, 0.00, False, 0.10),
    RegimeSpec("shaded_overcast", 6.0, 0.55, 0.7, 8.0, 0.03, 0.0, 0.01, False, 0.15),
    RegimeSpec("dim_indoor", 0.0, 0.40, 0.6, 5.0, 0.04, 0.0, 0.03, False, 0.15),
    RegimeSpec("night_street_speculars", -3.0, 0.35, 1.0, 10.0, 0.05, 0.0, 0.12, False, 0.20),
    RegimeSpec("strong_backlight_flare", 8.0, 0.22, 0.8, 6.0, 0.03, 0.0, 0.10, False, 0.15),
    RegimeSpec("macro_infinity_jump", 6.0, 0.60, 0.25, 0.6, 0.03, 0.0, 0.02, False, 0.10),
    RegimeSpec("foreground_busy_background", 6.0, 0.50, 0.6, 3.0, 0.03, 0.0, 0.14, False, 0.20),
    RegimeSpec("horizontal_blinds", 6.0, 0.65, 0.8, 5.0, 0.02, 0.0, 0.04, True, 0.15),
    RegimeSpec("periodic_brick_aliasing", 6.0, 0.60, 1.2, 8.0, 0.02, 0.0, 0.15, False, 0.15),
    RegimeSpec("low_contrast_skin_concrete", 2.0, 0.14, 0.6, 4.0, 0.03, 0.0, 0.06, False, 0.15),
    RegimeSpec("off_center_roi", 6.0, 0.55, 0.8, 6.0, 0.03, 0.0, 0.02, False, 0.55),
    RegimeSpec("approaching_walker", 6.0, 0.55, 1.2, 4.5, 0.05, -1.2, 0.02, False, 0.20),
    RegimeSpec("pan_and_gyro_shake", 2.0, 0.50, 0.8, 6.0, 0.22, 0.0, 0.04, False, 0.20),
    RegimeSpec("near_peak_backlash_reversal", 6.0, 0.65, 0.7, 3.5, 0.02, 0.0, 0.00, False, 0.10, True),
)


class SplitHygieneError(ValueError):
    """Attempted unauthorized holdout access or tuning/sweep on sealed split."""


# ---------------------------------------------------------------------------
# Exact 2D & 3D Pareto frontier and dominated hypervolume (minimization)
# ---------------------------------------------------------------------------


def _percentile(xs: Sequence[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    pos = (len(s) - 1) * max(0.0, min(1.0, q))
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


def _dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def non_dominated_indices(coords: Sequence[tuple[float, ...]]) -> list[int]:
    keep: list[int] = []
    seen: set[tuple[float, ...]] = set()
    for i, ci in enumerate(coords):
        if ci in seen:
            continue
        if any(_dominates(coords[j], ci) for j in range(len(coords)) if j != i):
            continue
        seen.add(ci)
        keep.append(i)
    return keep


def hypervolume_2d(coords: Sequence[tuple[float, float]], ref_x: float, ref_y: float) -> float:
    """Exact 2D dominated hypervolume (minimizing x, y) bounded by (ref_x, ref_y)."""
    if ref_x <= 0.0 or ref_y <= 0.0:
        return 0.0
    pts = sorted(
        ((max(0.0, x), max(0.0, y)) for x, y in coords if x < ref_x and y < ref_y),
        key=lambda p: (p[0], p[1]),
    )
    if not pts:
        return 0.0
    front: list[tuple[float, float]] = []
    best_y = ref_y
    for x, y in pts:
        if y < best_y:
            front.append((x, y))
            best_y = y
    area = 0.0
    for i, (x, y) in enumerate(front):
        x_next = front[i + 1][0] if i + 1 < len(front) else ref_x
        area += (x_next - x) * (ref_y - y)
    return area


def hypervolume_3d(
    coords: Sequence[tuple[float, float, float]],
    ref_x: float,
    ref_y: float,
    ref_z: float,
) -> float:
    """Exact 3D dominated hypervolume (minimizing x, y, z) via z-slice sweep."""
    if ref_x <= 0.0 or ref_y <= 0.0 or ref_z <= 0.0:
        return 0.0
    pts = sorted(
        (
            (max(0.0, x), max(0.0, y), max(0.0, z))
            for x, y, z in coords
            if x < ref_x and y < ref_y and z < ref_z
        ),
        key=lambda p: p[2],
    )
    if not pts:
        return 0.0
    vol = 0.0
    active_xy: list[tuple[float, float]] = []
    i = 0
    n = len(pts)
    while i < n:
        z_cur = pts[i][2]
        while i < n and pts[i][2] == z_cur:
            active_xy.append((pts[i][0], pts[i][1]))
            i += 1
        z_next = pts[i][2] if i < n else ref_z
        if z_next > z_cur:
            vol += hypervolume_2d(active_xy, ref_x, ref_y) * (z_next - z_cur)
    return vol


def _member_view(pt: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "family_id": pt["family_id"],
        "config_name": pt["config_name"],
        "alpha": pt["alpha"],
        "hit_crit_pct": pt["hit_crit_pct"],
        "false_lock_pct": pt["false_lock_pct"],
        "p50_lock_ms": pt["p50_lock_ms"],
        "p95_lock_ms": pt["p95_lock_ms"],
        "energy_mj": pt["energy_mj"],
    }


def summarize_pareto(
    points: Sequence[Mapping[str, Any]],
    *,
    false_lock_cap_pct: float,
    ref_miss_pct: float = HV_REF_MISS_PCT,
    ref_lock_ms: float = HV_REF_LOCK_MS,
    ref_energy_mj: float = HV_REF_ENERGY_MJ,
) -> dict[str, Any]:
    """Compute deployable (non-oracle, 0-mWh non-pre-S1-motor) 2D & 3D Pareto fronts and HV.

    Opt-in `uses_pre_s1_motor` points are strictly partitioned into `pre_s1_motor`
    and never merged into the primary 0-mWh deployable fronts or HV.
    """
    non_oracle = [p for p in points if not p.get("is_oracle", False)]
    dep = [p for p in non_oracle if not p.get("uses_pre_s1_motor", False)]
    pre_s1 = [p for p in non_oracle if p.get("uses_pre_s1_motor", False)]
    capped = [p for p in dep if p["false_lock_pct"] <= false_lock_cap_pct]

    def build_2d(pool: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], float, float]:
        coords = [(100.0 - p["hit_crit_pct"], p["p50_lock_ms"]) for p in pool]
        idx = sorted(non_dominated_indices(coords), key=lambda k: (pool[k]["p50_lock_ms"], -pool[k]["hit_crit_pct"]))
        raw = hypervolume_2d(coords, ref_miss_pct, ref_lock_ms)
        norm = raw / (ref_miss_pct * ref_lock_ms)
        return [_member_view(pool[k]) for k in idx], round(raw, 4), round(norm, 6)

    f2_all, hv2_raw, hv2_norm = build_2d(dep)
    f2_cap, hv2c_raw, hv2c_norm = build_2d(capped)

    coords_3d = [(100.0 - p["hit_crit_pct"], p["p50_lock_ms"], p["energy_mj"]) for p in dep]
    idx3 = sorted(
        non_dominated_indices(coords_3d),
        key=lambda k: (dep[k]["p50_lock_ms"], dep[k]["energy_mj"], -dep[k]["hit_crit_pct"]),
    )
    hv3_raw = hypervolume_3d(coords_3d, ref_miss_pct, ref_lock_ms, ref_energy_mj)
    hv3_norm = hv3_raw / (ref_miss_pct * ref_lock_ms * ref_energy_mj)
    coords_3d_cap = [(100.0 - p["hit_crit_pct"], p["p50_lock_ms"], p["energy_mj"]) for p in capped]
    hv3c_raw = hypervolume_3d(coords_3d_cap, ref_miss_pct, ref_lock_ms, ref_energy_mj)
    hv3c_norm = hv3c_raw / (ref_miss_pct * ref_lock_ms * ref_energy_mj)

    coords_p95 = [(100.0 - p["hit_crit_pct"], p["p95_lock_ms"]) for p in dep]
    hv_p95_norm = hypervolume_2d(coords_p95, ref_miss_pct, HV_REF_P95_MS) / (ref_miss_pct * HV_REF_P95_MS)

    pre_s1_summary: dict[str, Any] | None = None
    if pre_s1:
        pre_cap = [p for p in pre_s1 if p["false_lock_pct"] <= false_lock_cap_pct]
        pf2, _, phv2 = build_2d(pre_s1)
        pf2c, _, phv2c = build_2d(pre_cap)
        p3 = [(100.0 - p["hit_crit_pct"], p["p50_lock_ms"], p["energy_mj"]) for p in pre_s1]
        phv3 = hypervolume_3d(p3, ref_miss_pct, ref_lock_ms, ref_energy_mj) / (
            ref_miss_pct * ref_lock_ms * ref_energy_mj
        )
        pre_s1_summary = {
            "n_points": len(pre_s1),
            "n_capped_points": len(pre_cap),
            "hv_2d_norm": phv2,
            "hv_2d_capped_norm": phv2c,
            "hv_3d_norm": round(phv3, 6),
            "front_2d": pf2,
            "front_2d_capped": pf2c,
        }

    return {
        "n_deployable_points": len(dep),
        "n_capped_points": len(capped),
        "n_oracle_excluded": len(points) - len(non_oracle),
        "n_pre_s1_excluded": len(pre_s1),
        "false_lock_cap_pct": false_lock_cap_pct,
        "hv_2d_raw": hv2_raw,
        "hv_2d_norm": hv2_norm,
        "hv_2d_capped_raw": hv2c_raw,
        "hv_2d_capped_norm": hv2c_norm,
        "hv_2d_p95_norm": round(hv_p95_norm, 6),
        "hv_3d_raw": round(hv3_raw, 4),
        "hv_3d_norm": round(hv3_norm, 6),
        "hv_3d_capped_raw": round(hv3c_raw, 4),
        "hv_3d_capped_norm": round(hv3c_norm, 6),
        "front_2d": f2_all,
        "front_2d_capped": f2_cap,
        "front_3d": [_member_view(dep[k]) for k in idx3],
        "pre_s1_motor": pre_s1_summary,
    }


# ---------------------------------------------------------------------------
# Deterministic camera-agnostic analytic reference closed-loop simulator
# ---------------------------------------------------------------------------


def _slew_ms(steps: float, v_max: float, accel: float, settle_us: float) -> float:
    d = abs(steps)
    if d < 1e-6:
        return 0.0
    d_ramp = (v_max * v_max) / accel
    if d >= d_ramp:
        t_s = (d / v_max) + (v_max / accel)
    else:
        t_s = 2.0 * math.sqrt(d / accel)
    return t_s * 1000.0 + settle_us / 1000.0


def _phase_sigma_um(
    profile: CameraProfile,
    ev_eff: float,
    contrast: float,
    exp_s: float,
    read_scale: float,
    gyro_px: float,
) -> float:
    pd = profile.phase_detect
    s = profile.sensor
    n = profile.lens.min_f_number
    # Relative photoelectron flux anchored to 18% grey at EV +2, f/2.8, 3.76 um, QE 0.65.
    area_ratio = (s.pixel_pitch_um / 3.76) ** 2
    ap_ratio = (2.8 / n) ** 2
    qe_ratio = s.quantum_efficiency / 0.65
    flux = 226.5 * (2.0 ** (ev_eff - 2.0)) * area_ratio * ap_ratio * qe_ratio
    n_pe = max(1e-3, flux * exp_s)
    sigma_r = s.read_noise_e * read_scale
    n_eff = max(8.0, pd.strip_len * pd.strip_rows * min(1.0, pd.pair_density * 8.0))
    snr = math.sqrt(n_eff) * contrast * n_pe / math.sqrt(n_pe + sigma_r * sigma_r + s.row_noise_e ** 2)
    disp_sigma_px = math.hypot(0.06, 2.4 / max(snr, 0.25))
    disp_sigma_px = math.hypot(disp_sigma_px, 0.35 * gyro_px)
    return disp_sigma_px * profile.k_pd_um_per_px(n)


def _run_analytic_episode(
    profile: CameraProfile,
    regime: RegimeSpec,
    *,
    family_id: str,
    alpha: float,
    is_dr: bool,
    capture_aperture_f: float,
    nd_ev: float,
    seed: int,
) -> dict[str, float]:
    rng = random.Random(seed)
    act = profile.lens.actuator
    ln = profile.lens
    s = profile.sensor
    pd = profile.phase_detect

    if is_dr:
        # Isolated PRNG stream so DR never perturbs scene/noise draws.
        dr_rng = random.Random(seed ^ 2654435761)
        gain = dr_rng.uniform(0.88, 1.12)
        lash = max(0.0, act.backlash_steps * dr_rng.uniform(0.60, 1.40))
        read_scale = dr_rng.uniform(0.80, 1.40)
        cal_offset_steps = dr_rng.uniform(-1.5, 1.5)
    else:
        gain, lash, read_scale, cal_offset_steps = 1.0, act.backlash_steps, 1.0, 0.0

    mfd_m = ln.min_focus_distance_mm / 1000.0 + 0.02
    d_lo = max(mfd_m, regime.dist_lo_m)
    d_hi = max(d_lo + 0.15, regime.dist_hi_m)
    dist_m = rng.uniform(d_lo, d_hi)
    inf_step = act.pos_min + 20.0

    def dist_to_step(dm: float) -> float:
        ext = profile.extension_um(max(mfd_m, dm))
        return max(float(act.pos_min), min(float(act.pos_max), inf_step + ext / ln.um_per_step))

    target_step = dist_to_step(dist_m)
    if regime.start_near_peak:
        opt_step = max(float(act.pos_min), min(float(act.pos_max), target_step + rng.choice((-1.0, 1.0)) * rng.uniform(4.0, 18.0)))
    else:
        start_d = rng.uniform(max(mfd_m, 0.5), 15.0)
        opt_step = dist_to_step(start_d)
    cmd_step = opt_step
    last_dir = 1

    ev_eff = regime.ev - nd_ev
    stab_res = STAB_GYRO_RESIDUAL[profile.stabilization]
    ois_bus_ms = 1.5 if profile.stabilization in (StabilizationKind.LENS_OIS, StabilizationKind.IBIS_PLUS_OIS) else 0.0

    total_ms = 0.0
    move_ms = 0.0
    compute_ms = 0.0
    total_steps = 0.0
    reversals = 0
    anti_lash_moves = 0
    safety_violations = 0

    def move_to(raw_target: float, use_anti_lash: bool) -> None:
        nonlocal cmd_step, opt_step, last_dir, total_ms, move_ms, total_steps, reversals, anti_lash_moves, safety_violations
        if not math.isfinite(raw_target):
            safety_violations += 1
            return
        # Enforce actuator soft-stop bounds before issuing any leg.
        tgt = max(float(act.pos_min), min(float(act.pos_max), raw_target))
        legs = [tgt]
        # Canonical positive-flank seat only when nominal backlash exceeds threshold.
        if use_anti_lash and act.backlash_steps > ANTI_LASH_THRESHOLD_STEPS and tgt < cmd_step - 0.5:
            via = max(float(act.pos_min), tgt - (act.backlash_steps + 2.0))
            if via < tgt - 0.5:
                legs = [via, tgt]
                anti_lash_moves += 1
        for leg in legs:
            delta = leg - cmd_step
            if abs(delta) < 0.25:
                continue
            ndir = 1 if delta > 0 else -1
            if ndir != last_dir:
                reversals += 1
                eff = ndir * max(0.0, abs(delta) - lash)
            else:
                eff = delta
            last_dir = ndir
            cmd_step = leg
            opt_step = max(float(act.pos_min), min(float(act.pos_max), opt_step + eff))
            dt = _slew_ms(delta, act.max_velocity_sps, act.accel_sps2, act.settle_us)
            move_ms += dt
            total_ms += dt
            total_steps += abs(delta)

    phase_usable = (
        profile.has_phase
        and regime.roi_area_frac <= pd.coverage_frac
        and (not regime.horiz_only or pd.kind == PhaseDetectKind.QUAD_PD)
    )
    half_dof_steps = profile.half_dof_um(capture_aperture_f) / ln.um_per_step
    is_cand = family_id == "candidate"
    locked = True

    if phase_usable:
        frame_ms = max(1000.0 / pd.tick_rate_hz, min(40.0, 2.5 * (2.0 ** max(0.0, (2.0 - ev_eff) * 0.65))))
        exp_s = frame_ms / 1000.0
        gyro_px = (ln.focal_length_mm * 1000.0 / s.pixel_pitch_um) * regime.gyro_rad_s * stab_res * exp_s
        sigma_um = _phase_sigma_um(profile, ev_eff, regime.contrast, exp_s, read_scale, gyro_px)
        sigma_est_um = _phase_sigma_um(profile, ev_eff, regime.contrast, exp_s, 1.0, gyro_px)
        max_iters = (1 + int(round(alpha * 3))) if is_cand else (2 + int(round(alpha * 3)))
        coadd = 1 + (int(round(alpha * 2)) if (is_cand and ev_eff < 1.0) else 0)
        tol_steps = max(0.5, half_dof_steps * (1.25 - 0.70 * alpha))
        comp_per_iter = (1.2 if is_cand else 1.5) + ois_bus_ms
        prev_tgt_est: tuple[float, float] | None = None
        for it in range(max_iters):
            cur_tgt = dist_to_step(dist_m + regime.vel_m_s * (total_ms / 1000.0))
            total_ms += frame_ms * coadd + comp_per_iter
            compute_ms += comp_per_iter
            sig_steps = (sigma_um / math.sqrt(coadd)) / ln.um_per_step
            true_err = cur_tgt - opt_step
            is_outlier = rng.random() < (regime.outlier_prob * (0.45 if is_cand else 1.0))
            if is_outlier:
                meas = true_err + rng.choice((-1.0, 1.0)) * rng.uniform(4.0, 12.0) * max(1.0, half_dof_steps)
                # Candidate rejects low-confidence outlier and re-reads.
                if is_cand and alpha >= 0.35 and (it + 1 < max_iters):
                    continue
            else:
                meas = true_err * gain + cal_offset_steps + rng.gauss(0.0, sig_steps)
            cur_tgt_est = cmd_step + meas
            if is_cand and prev_tgt_est is not None:
                dt_ms = max(1.0, total_ms - prev_tgt_est[0])
                v_est = (cur_tgt_est - prev_tgt_est[1]) / dt_ms
                lead = max(-4.0 * half_dof_steps, min(4.0 * half_dof_steps, 0.35 * v_est * (profile.shutter_lag_us / 1000.0)))
                meas += lead
            prev_tgt_est = (total_ms, cur_tgt_est)
            if abs(meas) <= tol_steps and (is_cand or it >= 1):
                break
            # Compensate nominal backlash on candidate; baseline skips canonical-flank seating.
            move_to(cmd_step + meas, use_anti_lash=is_cand)
        # Baseline always appends a fine contrast confirm; candidate confirms only when uncertain or high-alpha.
        need_confirm = (not is_cand) or alpha >= 0.85 or (alpha >= 0.70 and sigma_est_um > profile.half_dof_um() * 0.6)
        if need_confirm:
            lv_ms = max(1000.0 / s.lv_rate_hz, frame_ms)
            step_sz = max(1.5, half_dof_steps * 0.9)
            cur_tgt = dist_to_step(dist_m + regime.vel_m_s * (total_ms / 1000.0))
            move_to(cmd_step + step_sz, use_anti_lash=False)
            total_ms += lv_ms + 1.0
            compute_ms += 1.0
            cdaf_sig = max(0.35, 0.8 / max(regime.contrast, 0.12)) * read_scale * (1.0 + 0.25 * max(0.0, -ev_eff))
            est_tgt = cur_tgt + rng.gauss(0.0, cdaf_sig)
            move_to(cmd_step + (est_tgt - opt_step), use_anti_lash=is_cand)
            total_ms += lv_ms * 0.5
        if is_cand and alpha >= 0.55 and sigma_est_um > 6.0 * profile.half_dof_um():
            locked = False  # honest fallback instead of false green-box lock
    else:
        # CDAF / 2-frame DfD path (no phase pixels, off-PDAF ROI, or horizontal-only target).
        lv_ms = max(1000.0 / s.lv_rate_hz, min(50.0, 4.0 * (2.0 ** max(0.0, (2.0 - ev_eff) * 0.6))))
        n_probes = (3 + int(round(alpha * 3))) if is_cand else (6 + int(round(alpha * 4)))
        probe_step = max(2.0, half_dof_steps * (1.8 if is_cand else 2.5))
        cdaf_sig_est = (
            max(0.4, (1.1 if is_cand else 1.7) / max(regime.contrast, 0.12))
            * (1.0 + 0.35 * max(0.0, -ev_eff))
            * (1.0 + 0.6 * regime.gyro_rad_s * stab_res)
        )
        cdaf_sig = cdaf_sig_est * read_scale
        for p_idx in range(n_probes):
            cur_tgt = dist_to_step(dist_m + regime.vel_m_s * (total_ms / 1000.0))
            total_ms += lv_ms + 1.8 + ois_bus_ms
            compute_ms += 1.8
            if p_idx == 0:
                move_to(cmd_step + probe_step, use_anti_lash=False)
            else:
                frac = 0.78 if is_cand else 0.55
                err = (cur_tgt - opt_step) + rng.gauss(0.0, cdaf_sig / math.sqrt(p_idx))
                if abs(err) <= max(0.6, half_dof_steps * (1.1 - 0.5 * alpha)):
                    break
                move_to(cmd_step + frac * err, use_anti_lash=(is_cand and p_idx == n_probes - 1))
        if is_cand and alpha >= 0.65 and cdaf_sig_est > 4.0 * half_dof_steps:
            locked = False

    # Evaluate oracle blur at exposure midpoint (t_finish + shutter_lag).
    final_tgt = dist_to_step(dist_m + regime.vel_m_s * ((total_ms + profile.shutter_lag_us / 1000.0) / 1000.0))
    defocus_um = abs(final_tgt - opt_step) * ln.um_per_step
    coc_um = defocus_um / max(ln.min_f_number, min(ln.max_f_number, capture_aperture_f))
    mtf50 = 1.0 / (1.0 + (coc_um / (1.5 * s.coc_crit_um)) ** 2)
    hold_ms = max(0.0, total_ms - move_ms)
    energy_mj = (
        act.drive_power_mw * move_ms
        + act.hold_power_mw * hold_ms
        + profile.compute.active_power_mw * compute_ms
    ) / 1000.0
    return {
        "lock_ms": total_ms,
        "coc_um": coc_um,
        "hit_crit": 1.0 if (locked and coc_um <= s.coc_crit_um) else 0.0,
        "hit_std": 1.0 if (locked and coc_um <= s.coc_std_um) else 0.0,
        "false_lock": 1.0 if (locked and coc_um > 1.5 * s.coc_std_um) else 0.0,
        "locked": 1.0 if locked else 0.0,
        "mtf50": mtf50,
        "reversals": float(reversals),
        "anti_lash": float(anti_lash_moves),
        "steps": total_steps,
        "energy_mj": energy_mj,
        "safety_violations": float(safety_violations),
    }


def _paired_bootstrap_ci(
    deltas: Sequence[float], seed: int, n_boot: int = 400
) -> dict[str, float]:
    if not deltas:
        return {"mean": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    rng = random.Random(seed)
    n = len(deltas)
    means = [sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    return {
        "mean": round(sum(deltas) / n, 4),
        "ci95_lo": round(_percentile(means, 0.025), 4),
        "ci95_hi": round(_percentile(means, 0.975), 4),
    }


def run_analytic_closed_loop(
    profile: CameraProfile,
    *,
    split: str,
    seed: int,
    trials_per_regime: int,
    presets: Sequence[tuple[str, float]],
    capture_aperture_f: float,
    nd_ev: float,
) -> dict[str, Any]:
    split_off = SPLIT_SEED_OFFSETS[split]
    points: list[dict[str, Any]] = []
    per_regime: list[dict[str, Any]] = []
    paired_dr: dict[str, list[dict[str, float]]] = {}
    total_violations = 0

    for realism, is_dr in (("nominal", False), ("domain_randomized", True)):
        for family_id, grid in (("baseline", (("canonical", 0.55),)), ("candidate", presets)):
            for cfg_name, alpha in grid:
                eps: list[dict[str, float]] = []
                for r_idx, reg in enumerate(REGIMES_14):
                    reg_eps: list[dict[str, float]] = []
                    for t in range(trials_per_regime):
                        ep_seed = seed * 100_000_007 + split_off + r_idx * 100_000 + t
                        res = _run_analytic_episode(
                            profile, reg,
                            family_id=family_id, alpha=alpha, is_dr=is_dr,
                            capture_aperture_f=capture_aperture_f, nd_ev=nd_ev,
                            seed=ep_seed,
                        )
                        reg_eps.append(res)
                        eps.append(res)
                    if cfg_name == "canonical" or (family_id == "candidate" and len(grid) == 1):
                        rn = len(reg_eps)
                        per_regime.append({
                            "regime_id": reg.regime_id,
                            "realism": realism,
                            "family_id": family_id,
                            "config_name": cfg_name,
                            "n_trials": rn,
                            "hit_crit_pct": round(100.0 * sum(e["hit_crit"] for e in reg_eps) / rn, 2),
                            "false_lock_pct": round(100.0 * sum(e["false_lock"] for e in reg_eps) / rn, 2),
                            "p50_lock_ms": round(_percentile([e["lock_ms"] for e in reg_eps], 0.50), 2),
                            "p95_lock_ms": round(_percentile([e["lock_ms"] for e in reg_eps], 0.95), 2),
                            "energy_mj": round(sum(e["energy_mj"] for e in reg_eps) / rn, 3),
                        })
                n = len(eps)
                viol = int(sum(e["safety_violations"] for e in eps))
                total_violations += viol
                if is_dr and cfg_name == "canonical":
                    paired_dr[family_id] = eps
                points.append({
                    "family_id": family_id,
                    "config_name": cfg_name,
                    "alpha": round(alpha, 4),
                    "realism": realism,
                    "is_oracle": False,
                    "n_trials": n,
                    "hit_crit_pct": round(100.0 * sum(e["hit_crit"] for e in eps) / n, 3),
                    "hit_std_pct": round(100.0 * sum(e["hit_std"] for e in eps) / n, 3),
                    "false_lock_pct": round(100.0 * sum(e["false_lock"] for e in eps) / n, 3),
                    "lock_rate_pct": round(100.0 * sum(e["locked"] for e in eps) / n, 3),
                    "median_coc_um": round(_percentile([e["coc_um"] for e in eps], 0.50), 3),
                    "mtf50_ratio": round(sum(e["mtf50"] for e in eps) / n, 4),
                    "p50_lock_ms": round(_percentile([e["lock_ms"] for e in eps], 0.50), 3),
                    "p95_lock_ms": round(_percentile([e["lock_ms"] for e in eps], 0.95), 3),
                    "mean_reversals": round(sum(e["reversals"] for e in eps) / n, 3),
                    "mean_anti_lash_moves": round(sum(e["anti_lash"] for e in eps) / n, 3),
                    "mean_steps": round(sum(e["steps"] for e in eps) / n, 2),
                    "energy_mj": round(sum(e["energy_mj"] for e in eps) / n, 3),
                    "safety_violations": viol,
                })

    bootstrap = None
    if "baseline" in paired_dr and "candidate" in paired_dr:
        be, ce = paired_dr["baseline"], paired_dr["candidate"]
        bootstrap = {
            "realism": "domain_randomized",
            "comparison": "candidate:canonical - baseline:canonical",
            "n_pairs": len(be),
            "delta_hit_crit_pp": _paired_bootstrap_ci([100.0 * (c["hit_crit"] - b["hit_crit"]) for b, c in zip(be, ce)], seed + 7),
            "delta_lock_ms": _paired_bootstrap_ci([c["lock_ms"] - b["lock_ms"] for b, c in zip(be, ce)], seed + 11),
            "delta_false_lock_pp": _paired_bootstrap_ci([100.0 * (c["false_lock"] - b["false_lock"]) for b, c in zip(be, ce)], seed + 13),
            "delta_energy_mj": _paired_bootstrap_ci([c["energy_mj"] - b["energy_mj"] for b, c in zip(be, ce)], seed + 17),
        }

    return {
        "backend": "analytic_reference",
        "is_rust_workspace_sim": False,
        "command": None,
        "nd_attenuation_ev": nd_ev,
        "capture_aperture_f": capture_aperture_f,
        "points": points,
        "per_regime": per_regime,
        "paired_bootstrap_dr": bootstrap,
        "total_safety_violations": total_violations,
    }


# ---------------------------------------------------------------------------
# Real workspace `gr-sim` (`gr-sim-eval`) adapter
# ---------------------------------------------------------------------------


def _resolve_gr_sim_cmd(
    explicit_bin: Path | None, repo_root: Path, no_build: bool
) -> list[str] | None:
    if explicit_bin is not None:
        if not explicit_bin.is_file():
            raise FileNotFoundError(f"--gr-sim-bin not found: {explicit_bin}")
        if not os.access(explicit_bin, os.X_OK):
            raise ValueError(f"--gr-sim-bin is not executable: {explicit_bin}")
        return [str(explicit_bin.resolve())]
    for cand in (repo_root / "target" / "release" / "gr-sim", repo_root / "target" / "debug" / "gr-sim"):
        if cand.is_file() and os.access(cand, os.X_OK):
            return [str(cand.resolve())]
    found = shutil.which("gr-sim")
    if found:
        return [found]
    if not no_build and shutil.which("cargo") and (repo_root / "sim" / "eval" / "Cargo.toml").is_file():
        return [
            "cargo", "run", "--release", "--quiet",
            "--manifest-path", str(repo_root / "Cargo.toml"),
            "-p", "gr-sim-eval", "--bin", "gr-sim", "--",
        ]
    return None


def _gr_sim_supports_camera(base_cmd: Sequence[str], repo_root: Path) -> bool:
    proc = subprocess.run(
        [*base_cmd, "pareto", "--help"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and "--camera" in proc.stdout


def _parse_gr_sim_pareto_json(
    raw: Mapping[str, Any], benchmark: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, Any, dict[str, Any]]:
    parse_warnings: list[str] = []
    if benchmark == "2d":
        sec_name, sec = "rgbd_2d", raw.get("rgbd_2d")
    elif benchmark == "regimes":
        sec_name, sec = "regimes_14", raw.get("regimes_14")
    elif isinstance(raw.get("rgbd_2d"), Mapping):
        sec_name, sec = "rgbd_2d", raw["rgbd_2d"]
        if isinstance(raw.get("regimes_14"), Mapping):
            parse_warnings.append(
                "--benchmark both returned rgbd_2d and regimes_14; primary Pareto uses rgbd_2d "
                "(regimes_14 preserved in closed_loop.secondary_regimes_14)"
            )
    else:
        sec_name, sec = "regimes_14", raw.get("regimes_14")
    if not isinstance(sec, Mapping):
        raise ValueError(f"gr-sim pareto JSON missing expected section for benchmark='{benchmark}'")

    points: list[dict[str, Any]] = []
    used_legacy_11_4 = False
    for pt in sec.get("points", []):
        if "energy_mj" in pt:
            energy_mj = float(pt["energy_mj"])
        else:
            mwh = float(pt.get("post_s1_mwh_per_shot", 0.0)) + float(pt.get("extra_mwh_per_shot", 0.0))
            energy_mj = mwh * MWH_TO_MJ
        if "hit_crit_pct" in pt:
            hit_crit = pt["hit_crit_pct"]
        else:
            hit_crit = pt["hit_crit_11_4um_pct"]
            used_legacy_11_4 = True
        hit_std = pt["hit_std_pct"] if "hit_std_pct" in pt else pt["hit_dof_19um_pct"]
        fl = pt["false_lock_pct"] if "false_lock_pct" in pt else pt["false_lock_30um_pct"]
        points.append({
            "family_id": str(pt["family_id"]),
            "config_name": str(pt["config_name"]),
            "alpha": float(pt["alpha"]),
            "realism": str(pt["realism"]),
            "is_oracle": bool(pt.get("is_oracle", False)),
            "uses_pre_s1_motor": bool(pt.get("uses_pre_s1_motor", False)),
            "n_trials": int(pt["n_trials"]),
            "hit_crit_pct": round(float(hit_crit), 3),
            "hit_std_pct": round(float(hit_std), 3),
            "false_lock_pct": round(float(fl), 3),
            "lock_rate_pct": round(float(pt.get("lock_rate_pct", 100.0)), 3),
            "median_coc_um": round(float(pt.get("median_coc_um", 0.0)), 3),
            "mtf50_ratio": round(float(pt.get("median_mtf50_ratio", pt.get("mtf50_ratio", 0.0))), 4),
            "p50_lock_ms": round(float(pt["p50_ms"]), 3),
            "p95_lock_ms": round(float(pt["p95_ms"]), 3),
            "mean_reversals": round(float(pt.get("mean_reversals", 0.0)), 3),
            "mean_steps": round(float(pt.get("mean_steps", pt.get("mean_pulses", 0.0))), 2),
            "energy_mj": round(energy_mj, 3),
            "safety_violations": int(pt.get("safety_violations", 0)),
        })

    per_regime: list[dict[str, Any]] = []
    for row in sec.get("regime_leaderboard", []):
        per_regime.append({
            "regime_id": str(row.get("slice_id", "")),
            "realism": str(row.get("realism", "")),
            "family_id": "frontier",
            "config_name": "canonical",
            "n_trials": int(row.get("n_trials", 0)),
            "hit_crit_pct": round(float(row.get("frontier_f7_hit_crit_pct", row.get("frontier_f5_hit_crit_pct", 0.0))), 2),
            "false_lock_pct": round(float(row.get("frontier_f7_false_lock_pct", row.get("frontier_f5_false_lock_pct", 0.0))), 2),
            "p50_lock_ms": round(float(row.get("frontier_f7_p50_ms", row.get("frontier_f5_p50_ms", 0.0))), 2),
            "p95_lock_ms": round(float(row.get("frontier_f7_p95_ms", row.get("frontier_f5_p95_ms", 0.0))), 2),
            "stock_p50_ms": round(float(row.get("stock_p50_ms", 0.0)), 2),
            "stock_hit_crit_pct": round(float(row.get("stock_hit_crit_pct", 0.0)), 2),
        })
    viol = int(sec.get("total_safety_violations", sum(p["safety_violations"] for p in points)))
    meta = {
        "section": sec_name,
        "hit_crit_coc_um": 11.4 if used_legacy_11_4 else None,
        "warnings": parse_warnings,
    }
    return points, per_regime, viol, sec.get("paired_bootstrap_dr"), meta


def run_gr_sim_closed_loop(
    base_cmd: Sequence[str],
    profile: CameraProfile,
    camera_arg: str,
    *,
    repo_root: Path,
    split: str,
    benchmark: str,
    data_dir: Path,
    seed: int,
    trials_per_regime: int,
    threads: int,
    capture_aperture_f: float,
    false_lock_cap_pct: float,
    alpha_grid_csv: str | None,
    presets_csv: str | None,
    tune: bool,
    supports_camera: bool,
) -> dict[str, Any]:
    # gr-sim partitions regime_seeds 30/20/50 across train/val/holdout.
    regime_total = max(10, trials_per_regime * 5)
    with tempfile.TemporaryDirectory(prefix="af_bench_grsim_") as td:
        out_json = Path(td) / "pareto.json"
        cmd = [
            *base_cmd,
            "pareto",
            "--split", split,
            "--benchmark", benchmark,
            "--data-dir", str(data_dir.resolve()),
            "--aperture", str(capture_aperture_f),
            "--false-lock-cap-pct", str(false_lock_cap_pct),
            "--regime-seeds", str(regime_total),
            "--base-seed", str(seed),
            "--threads", str(threads),
            "--out-json", str(out_json),
        ]
        if supports_camera:
            cam_spec = camera_arg.strip()
            if cam_spec.endswith(".toml") or "/" in cam_spec or "\\" in cam_spec:
                cam_spec = str(Path(cam_spec).resolve())
            cmd.extend(["--camera", cam_spec])
        if alpha_grid_csv:
            cmd.extend(["--alpha-grid", alpha_grid_csv])
        if presets_csv:
            cmd.extend(["--presets", presets_csv])
        if tune:
            cmd.append("--tune")
        proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"gr-sim pareto failed (exit {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
            )
        if not out_json.is_file():
            raise RuntimeError("gr-sim pareto succeeded without writing --out-json")
        raw = json.loads(out_json.read_text("utf-8"))

    points, per_regime, viol, bootstrap, meta = _parse_gr_sim_pareto_json(raw, benchmark)
    out: dict[str, Any] = {
        "backend": "gr-sim",
        "is_rust_workspace_sim": True,
        "command": " ".join(cmd),
        "gr_sim_schema_version": raw.get("schema_version"),
        "gr_sim_camera_model": raw.get("camera_model", profile.camera_id),
        "gr_sim_section": meta["section"],
        "hit_crit_coc_um": meta["hit_crit_coc_um"] if meta["hit_crit_coc_um"] is not None else profile.sensor.coc_crit_um,
        "capture_aperture_f": capture_aperture_f,
        "points": points,
        "per_regime": per_regime,
        "paired_bootstrap_dr": bootstrap,
        "total_safety_violations": viol,
    }
    if meta["warnings"]:
        out["parse_warnings"] = meta["warnings"]
    if benchmark == "both" and meta["section"] == "rgbd_2d" and isinstance(raw.get("regimes_14"), Mapping):
        s_pts, s_reg, s_viol, _, _ = _parse_gr_sim_pareto_json(raw, "regimes")
        out["secondary_regimes_14"] = {
            "points": s_pts,
            "per_regime": s_reg,
            "total_safety_violations": s_viol,
        }
    return out


# ---------------------------------------------------------------------------
# Model inference microbenchmark
# ---------------------------------------------------------------------------


def benchmark_model(
    weights_path: Path,
    profile: CameraProfile,
    *,
    checkpoint_path: Path | None,
    eval_shards: Path | None,
    seed: int,
    warmup_iters: int,
    bench_iters: int,
    allow_camera_mismatch: bool,
    allow_holdout: bool,
) -> dict[str, Any]:
    model = load_afqw(weights_path)
    if model.camera_id != profile.camera_id and not allow_camera_mismatch:
        raise ContainerError(
            f"weights camera_id '{model.camera_id}' does not match --camera '{profile.camera_id}' "
            "(pass --allow-camera-mismatch to override)"
        )
    q_layers = model.dequantized_layers()
    arch = model.arch

    inputs: list[list[float]] = []
    input_source = "synthetic_deterministic"
    if eval_shards is not None:
        ds = load_shards(eval_shards, profile, arch.family, allow_holdout=allow_holdout)
        pool = ds.val or ds.train
        inputs = [s.features for s in pool[:64]]
        if inputs:
            input_source = f"shards:{eval_shards}"
    if not inputs:
        rng = random.Random(seed + 313)
        inputs = [[rng.uniform(-1.0, 1.0) for _ in range(arch.in_dim)] for _ in range(16)]

    for i in range(warmup_iters):
        forward_reference(arch, q_layers, inputs[i % len(inputs)])

    lat_us: list[float] = []
    for i in range(bench_iters):
        x = inputs[i % len(inputs)]
        t0 = time.perf_counter()
        forward_reference(arch, q_layers, x)
        lat_us.append((time.perf_counter() - t0) * 1e6)

    total_s = max(1e-9, sum(lat_us) / 1e6)
    active_p, total_p = arch.param_counts()
    active_m, total_m = arch.mac_counts()
    arena_b = arch.arena_bytes_est()
    total_ram_b = model.raw_bytes_len + arena_b
    comp = profile.compute
    est_cycles = int(math.ceil(active_m * comp.cycles_per_mac_int8))
    est_lat_us = est_cycles / comp.clock_mhz
    est_energy_mj = comp.active_power_mw * (est_lat_us / 1e6)

    quant_error: dict[str, Any] | None = None
    if checkpoint_path is not None:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"checkpoint file not found: {checkpoint_path}")
        ckpt = json.loads(checkpoint_path.read_text("utf-8"))
        if not isinstance(ckpt, dict):
            raise ValueError(f"checkpoint must be a JSON object: {checkpoint_path}")
        ckpt_sha = ckpt.get("weights_sha256")
        if ckpt_sha is not None and ckpt_sha != model.sha256:
            raise ValueError(
                f"checkpoint weights_sha256 '{ckpt_sha}' != {weights_path} '{model.sha256}'"
            )
        if isinstance(ckpt.get("fp32_layers"), dict):
            fp_raw = ckpt["fp32_layers"]
            if set(fp_raw.keys()) != set(q_layers.keys()):
                raise ValueError(
                    f"checkpoint fp32_layers keys {sorted(fp_raw)} != model layers {sorted(q_layers)}"
                )
            fp_layers: dict[str, LinearLayer] = {}
            for n, v in fp_raw.items():
                if not isinstance(v, dict) or not isinstance(v.get("w"), list) or not isinstance(v.get("b"), list):
                    raise ValueError(f"checkpoint layer '{n}' must be an object with 'w' and 'b' lists")
                ql = q_layers[n]
                if len(v["w"]) != len(ql.w) or len(v["b"]) != len(ql.b) or any(
                    not isinstance(ra, list) or len(ra) != len(rb) for ra, rb in zip(v["w"], ql.w)
                ):
                    raise ValueError(f"checkpoint layer '{n}' shape does not match model weights")
                fp_layers[n] = LinearLayer(v["w"], v["b"])
            w_diffs = [
                abs(a - b)
                for n in fp_layers
                for ra, rb in zip(fp_layers[n].w, q_layers[n].w)
                for a, b in zip(ra, rb)
            ]
            o_diffs = [
                abs(a - b)
                for x in inputs
                for a, b in zip(
                    forward_reference(arch, fp_layers, x)[0],
                    forward_reference(arch, q_layers, x)[0],
                )
            ]
            quant_error = {
                "source": "recomputed_from_checkpoint_fp32",
                "weight_mae": round(sum(w_diffs) / max(len(w_diffs), 1), 8),
                "weight_max_abs": round(max(w_diffs, default=0.0), 8),
                "output_mae": round(sum(o_diffs) / max(len(o_diffs), 1), 8),
                "output_rmse": round(math.sqrt(sum(v * v for v in o_diffs) / max(len(o_diffs), 1)), 8),
                "output_max_abs": round(max(o_diffs, default=0.0), 8),
            }
        elif isinstance(ckpt.get("quant_error"), dict):
            quant_error = {"source": "checkpoint_summary", **ckpt["quant_error"]}

    # Verify reload parity against a fresh decode of the same file.
    q_layers_2 = load_afqw(weights_path).dequantized_layers()
    reload_diff = max(
        (
            abs(a - b)
            for x in inputs[:4]
            for a, b in zip(
                forward_reference(arch, q_layers, x)[0],
                forward_reference(arch, q_layers_2, x)[0],
            )
        ),
        default=0.0,
    )

    return {
        "weights_path": str(weights_path),
        "weights_sha256": model.sha256,
        "camera_id": model.camera_id,
        "family": str(arch.family),
        "quant_mode": str(model.quant_mode),
        "input_source": input_source,
        "bench_iters": bench_iters,
        "host_throughput_samples_per_s": round(bench_iters / total_s, 2),
        "host_latency_p50_us": round(_percentile(lat_us, 0.50), 2),
        "host_latency_p95_us": round(_percentile(lat_us, 0.95), 2),
        "active_params": active_p,
        "total_params": total_p,
        "active_macs": active_m,
        "total_macs": total_m,
        "weight_bytes": model.raw_bytes_len,
        "arena_bytes_est": arena_b,
        "total_ram_bytes_est": total_ram_b,
        "ram_budget_bytes": comp.ram_budget_bytes,
        "fits_ram_budget": total_ram_b <= comp.ram_budget_bytes,
        "storage_budget_bytes": comp.storage_budget_bytes,
        "fits_storage_budget": model.raw_bytes_len <= comp.storage_budget_bytes,
        "target_isa": comp.isa,
        "est_target_cycles": est_cycles,
        "est_target_latency_us": round(est_lat_us, 3),
        "fits_latency_budget": est_lat_us <= comp.latency_budget_us,
        "est_target_energy_mj": round(est_energy_mj, 6),
        "reload_parity_max_abs_diff": reload_diff,
        "quantization_error": quant_error,
    }


# ---------------------------------------------------------------------------
# Baseline-vs-candidate regression diff & Markdown formatting
# ---------------------------------------------------------------------------


def _pick_canonical(points: Sequence[Mapping[str, Any]], realism: str, want_baseline: bool) -> Mapping[str, Any] | None:
    pool = [
        p for p in points
        if p["realism"] == realism
        and not p.get("is_oracle", False)
        and not p.get("uses_pre_s1_motor", False)
    ]
    if not pool:
        return None
    if want_baseline:
        for p in pool:
            if p["family_id"] == "baseline" or p["family_id"].startswith("stock"):
                if p["config_name"] == "canonical":
                    return p
        for p in pool:
            if p["family_id"] == "baseline" or p["family_id"].startswith("stock"):
                return p
        return pool[0]
    cands = [p for p in pool if p["family_id"] != "baseline" and not p["family_id"].startswith("stock")]
    canon = [p for p in cands if p["config_name"] == "canonical"]
    if canon:
        return max(canon, key=lambda p: (p["hit_crit_pct"] - 0.05 * p["p50_lock_ms"]))
    return cands[0] if cands else pool[-1]


def build_regression_diff(
    points: Sequence[Mapping[str, Any]],
    pareto: Mapping[str, Any],
    baseline_report: Mapping[str, Any] | None,
    *,
    max_hv_regression: float,
    max_fl_regression_pp: float,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    regressions: list[str] = []

    for realism in ("nominal", "domain_randomized"):
        if baseline_report is not None:
            b_par = (baseline_report.get("pareto") or {}).get(realism)
            c_par = pareto.get(realism)
            if b_par and c_par:
                for metric in ("hv_2d_norm", "hv_2d_capped_norm", "hv_3d_norm", "hv_3d_capped_norm"):
                    bv, cv = float(b_par[metric]), float(c_par[metric])
                    delta = round(cv - bv, 6)
                    reg = delta < -max_hv_regression
                    if reg:
                        regressions.append(f"{realism}.{metric}: {delta:+.6f} < -{max_hv_regression}")
                    rows.append({
                        "scope": f"report:{realism}",
                        "metric": metric,
                        "baseline": bv,
                        "candidate": cv,
                        "delta": delta,
                        "status": "REGRESSION" if reg else ("IMPROVED" if delta > 1e-6 else "OK"),
                    })
            b_pts = ((baseline_report.get("closed_loop") or {}).get("points")) or []
            bp = _pick_canonical(b_pts, realism, want_baseline=False)
            cp = _pick_canonical(points, realism, want_baseline=False)
            scope = f"report:{realism}"
        else:
            bp = _pick_canonical(points, realism, want_baseline=True)
            cp = _pick_canonical(points, realism, want_baseline=False)
            scope = f"intra:{realism}"

        if bp and cp:
            for metric, higher_better in (
                ("hit_crit_pct", True),
                ("false_lock_pct", False),
                ("p50_lock_ms", False),
                ("p95_lock_ms", False),
                ("energy_mj", False),
            ):
                bv, cv = float(bp[metric]), float(cp[metric])
                delta = round(cv - bv, 4)
                reg = metric == "false_lock_pct" and delta > max_fl_regression_pp
                if reg:
                    regressions.append(f"{scope}.false_lock_pct: {delta:+.4f} pp > +{max_fl_regression_pp}")
                improved = (delta > 1e-4) if higher_better else (delta < -1e-4)
                rows.append({
                    "scope": scope,
                    "metric": metric,
                    "baseline": bv,
                    "candidate": cv,
                    "delta": delta,
                    "status": "REGRESSION" if reg else ("IMPROVED" if improved else "OK"),
                })

    return {
        "mode": "external_baseline_report" if baseline_report is not None else "intra_run_baseline_vs_candidate",
        "max_hv_regression": max_hv_regression,
        "max_fl_regression_pp": max_fl_regression_pp,
        "rows": rows,
        "regressions": regressions,
        "passed": len(regressions) == 0,
    }


def format_bench_markdown(rep: Mapping[str, Any]) -> str:
    cam = rep["camera"]
    lines = [
        f"# AF Benchmark Report (`{cam['camera_id']}` / `{rep['split']}`)",
        "",
        f"- **Lens:** `{cam['lens_id']}` ({cam['focal_length_mm']} mm, f/{cam['min_f_number']}–f/{cam['max_f_number']})",
        f"- **Profile source:** `{cam['source']}` · **Phase:** `{cam['phase_kind']}` · **CFA:** `{cam['cfa_pattern']}` · **Stabilization:** `{cam['stabilization']}`",
        f"- **Split:** `{rep['split']}` (`holdout_audit_confirmed={rep['holdout_audit_confirmed']}`) · **Seed:** `{rep['seed']}`",
    ]
    cl = rep.get("closed_loop")
    if cl:
        lines.append(
            f"- **Closed-loop backend:** `{cl['backend']}` (`is_rust_workspace_sim={cl['is_rust_workspace_sim']}`) · "
            f"**Safety violations:** `{cl['total_safety_violations']}`"
        )
    lines.append("")

    pareto = rep.get("pareto") or {}
    if pareto:
        lines.extend([
            "## Pareto Frontier & Dominated Hypervolume",
            "",
            "| Realism | Deployable | Capped (FL<=cap) | HV 2D (norm) | HV 2D Capped | HV 2D P95 | HV 3D +mJ (norm) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for realism in ("nominal", "domain_randomized"):
            p = pareto.get(realism)
            if p:
                lines.append(
                    f"| `{realism}` | {p['n_deployable_points']} | {p['n_capped_points']} | "
                    f"{p['hv_2d_norm']:.4f} | {p['hv_2d_capped_norm']:.4f} | "
                    f"{p['hv_2d_p95_norm']:.4f} | {p['hv_3d_norm']:.4f} |"
                )
        pre_notes = [
            f"`{r}`: {pareto[r]['n_pre_s1_excluded']} pts (HV 2D capped `{pareto[r]['pre_s1_motor']['hv_2d_capped_norm']:.4f}`)"
            for r in ("nominal", "domain_randomized")
            if pareto.get(r) and pareto[r].get("pre_s1_motor")
        ]
        if pre_notes:
            lines.append("")
            lines.append(
                "*(Opt-in `uses_pre_s1_motor` points excluded from 0-mWh fronts above — "
                + "; ".join(pre_notes) + ".)*"
            )
        lines.append("")

    diff = rep.get("regression_diff")
    if diff and diff.get("rows"):
        lines.extend([
            f"## Baseline vs Candidate Diff (`{diff['mode']}`)",
            "",
            "| Scope | Metric | Baseline | Candidate | Delta | Status |",
            "|---|---|---:|---:|---:|---|",
        ])
        for r in diff["rows"]:
            lines.append(
                f"| `{r['scope']}` | `{r['metric']}` | {r['baseline']:.4f} | "
                f"{r['candidate']:.4f} | {r['delta']:+.4f} | `{r['status']}` |"
            )
        lines.append("")

    mb = rep.get("model_bench")
    if mb:
        lines.extend([
            "## Model Inference Microbenchmark",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Family / Quant | `{mb['family']}` / `{mb['quant_mode']}` |",
            f"| Active / Total params | `{mb['active_params']}` / `{mb['total_params']}` |",
            f"| Active / Total MACs | `{mb['active_macs']}` / `{mb['total_macs']}` |",
            f"| Weights / Arena / Total RAM | `{mb['weight_bytes']}` B / `{mb['arena_bytes_est']}` B / `{mb['total_ram_bytes_est']}` B (fits=`{mb['fits_ram_budget']}`) |",
            f"| Host throughput (p50 / p95) | `{mb['host_throughput_samples_per_s']}` samp/s (`{mb['host_latency_p50_us']}` / `{mb['host_latency_p95_us']}` us) |",
            f"| Est. target (`{mb['target_isa']}`) | `{mb['est_target_cycles']}` cyc · `{mb['est_target_latency_us']}` us · `{mb['est_target_energy_mj']}` mJ |",
            f"| Reload parity max diff | `{mb['reload_parity_max_abs_diff']}` |",
        ])
        qe = mb.get("quantization_error")
        if qe:
            lines.append(
                f"| Quant error (out MAE / max) | `{qe.get('output_mae')}` / `{qe.get('output_max_abs')}` (`{qe.get('source')}`) |"
            )
        lines.append("")

    if rep.get("warnings"):
        lines.extend(["## Warnings", ""])
        for w in rep["warnings"]:
            lines.append(f"- {w}")
        lines.append("")
    return "\n".join(lines)


def _parse_presets(alpha_grid_csv: str | None, presets_csv: str | None) -> list[tuple[str, float]]:
    if alpha_grid_csv is not None:
        out: list[tuple[str, float]] = []
        for tok in alpha_grid_csv.split(","):
            tok = tok.strip()
            if not tok:
                continue
            val = float(tok)
            if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ValueError(f"--alpha-grid values must be in [0, 1] (got {val!r})")
            name = "canonical" if abs(val - 0.55) < 1e-6 else f"alpha_{val:.2f}"
            out.append((name, val))
        if not out:
            raise ValueError("--alpha-grid must contain at least one value")
        return out
    if presets_csv is not None:
        lookup = dict(FROZEN_PRESETS)
        out = []
        for tok in presets_csv.split(","):
            name = tok.strip()
            if name not in lookup:
                raise ValueError(f"unknown preset '{name}' (valid: {', '.join(lookup)})")
            out.append((name, lookup[name]))
        if not out:
            raise ValueError("--presets must contain at least one preset name")
        return out
    return list(FROZEN_PRESETS)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Camera-agnostic AF closed-loop, 2D/3D Pareto HV & model benchmark."
    )
    ap.add_argument("--camera", default="ricoh_gr4", help="Camera preset or .toml path (default: ricoh_gr4).")
    ap.add_argument("--lens", default=None, help="Optional interchangeable lens preset or .toml path.")
    ap.add_argument("--focal-length-mm", type=float, default=None, help="Optional zoom focal length in mm.")
    ap.add_argument("--aperture", type=float, default=None, help="Capture aperture f-number (default: lens min_f_number).")
    ap.add_argument("--nd-engaged", action="store_true", help="Engage lens built-in ND filter (analytic backend).")
    ap.add_argument("--split", choices=["train", "val", "holdout"], default="val", help="Evaluation split (default: val).")
    ap.add_argument("--confirm-holdout-audit", action="store_true", help="Required guard to evaluate --split holdout.")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic PRNG seed.")
    ap.add_argument("--sim-backend", choices=["auto", "gr-sim", "analytic", "none"], default="auto")
    ap.add_argument("--gr-sim-bin", type=Path, default=None, help="Explicit path to compiled gr-sim binary.")
    ap.add_argument("--no-build", action="store_true", help="Do not invoke cargo build when gr-sim is not prebuilt.")
    ap.add_argument("--benchmark", choices=["regimes", "2d", "both"], default="regimes", help="gr-sim pareto benchmark.")
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data", help="Dataset dir for gr-sim 2d benchmark.")
    ap.add_argument("--trials-per-regime", type=int, default=20, help="Trials per regime per split (default: 20).")
    ap.add_argument("--threads", type=int, default=4, help="Worker threads passed to gr-sim.")
    ap.add_argument("--alpha-grid", default=None, help="Comma-separated alpha sweep in [0, 1] (train/val only).")
    ap.add_argument("--presets", default=None, help="Comma-separated frozen preset names.")
    ap.add_argument("--tune", action="store_true", help="Enable gr-sim hypervolume tuning (--split train only).")
    ap.add_argument("--false-lock-cap-pct", type=float, default=DEFAULT_FALSE_LOCK_CAP_PCT)
    ap.add_argument("--weights", type=Path, default=None, help="Optional AFQW v1 model to microbenchmark.")
    ap.add_argument("--checkpoint", type=Path, default=None, help="Optional checkpoint.json for FP32 quant-error.")
    ap.add_argument("--eval-shards", type=Path, default=None, help="Optional shard dir for model microbenchmark inputs.")
    ap.add_argument("--warmup-iters", type=int, default=10)
    ap.add_argument("--bench-iters", type=int, default=100)
    ap.add_argument("--allow-camera-mismatch", action="store_true")
    ap.add_argument("--baseline", type=Path, default=None, help="Optional prior bench_report.json for diffing.")
    ap.add_argument("--max-hv-regression", type=float, default=0.005)
    ap.add_argument("--max-fl-regression-pp", type=float, default=0.5)
    ap.add_argument("--fail-on-regression", action="store_true", help="Exit 1 if any regression exceeds threshold.")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output dir for bench_report.{json,md}.")
    ap.add_argument("--json-out", type=Path, default=None, help="Explicit bench_report.json path.")
    ap.add_argument("--md-out", type=Path, default=None, help="Explicit bench_report.md path.")
    ap.add_argument("--quiet", action="store_true", help="Suppress Markdown summary on stdout.")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        # Strict split hygiene enforced before any file read or subprocess call.
        if args.split == "holdout":
            if not args.confirm_holdout_audit:
                raise SplitHygieneError(
                    "--split holdout is sealed; pass --confirm-holdout-audit for a one-shot frozen audit"
                )
            if args.tune or args.alpha_grid is not None:
                raise SplitHygieneError(
                    "--tune and --alpha-grid are forbidden on --split holdout (evaluate frozen presets only)"
                )
        if args.tune and args.split != "train":
            raise SplitHygieneError("--tune is permitted only on --split train")

        if args.trials_per_regime < 1 or args.bench_iters < 1 or args.warmup_iters < 0 or args.threads < 1:
            raise ValueError("--trials-per-regime, --bench-iters, --threads must be >= 1; --warmup-iters >= 0")
        if args.false_lock_cap_pct < 0.0:
            raise ValueError("--false-lock-cap-pct must be >= 0")
        if args.sim_backend == "none" and args.weights is None:
            raise ValueError("--sim-backend none requires --weights")

        profile = load_camera_profile(args.camera, lens=args.lens, focal_length_mm=args.focal_length_mm)
        cap_ap = profile.lens.min_f_number if args.aperture is None else args.aperture
        if not (profile.lens.min_f_number - 1e-6 <= cap_ap <= profile.lens.max_f_number + 1e-6):
            raise ValueError(
                f"--aperture {cap_ap} outside lens range [{profile.lens.min_f_number}, {profile.lens.max_f_number}]"
            )
        presets = _parse_presets(args.alpha_grid, args.presets)
        nd_ev = profile.lens.nd_filter_stops_ev if args.nd_engaged else 0.0

        baseline_report: dict[str, Any] | None = None
        if args.baseline is not None:
            if not args.baseline.is_file():
                raise FileNotFoundError(f"baseline report not found: {args.baseline}")
            baseline_report = json.loads(args.baseline.read_text("utf-8"))
            if not isinstance(baseline_report, dict):
                raise ValueError(f"baseline report must be a JSON object: {args.baseline}")

        warnings: list[str] = []
        if profile.source.startswith("builtin:"):
            stem = profile_toml_stem(profile.camera_id)
            warnings.append(
                f"af/profiles/{stem}.toml not present; using built-in profile '{profile.camera_id}'"
            )

        closed_loop: dict[str, Any] | None = None
        if args.sim_backend in ("auto", "gr-sim"):
            has_override = args.nd_engaged or args.lens is not None or args.focal_length_mm is not None
            if has_override:
                if args.sim_backend == "gr-sim":
                    raise RuntimeError(
                        f"gr-sim pareto does not support lens/focal-length/ND overrides "
                        f"(lens={args.lens}, focal_length_mm={args.focal_length_mm}, nd_engaged={args.nd_engaged})"
                    )
                warnings.append(
                    f"gr-sim pareto lacks lens/focal-length/ND override support for '{profile.camera_id}'; "
                    "using analytic_reference closed-loop simulator"
                )
            else:
                base_cmd = _resolve_gr_sim_cmd(args.gr_sim_bin, REPO_ROOT, args.no_build)
                if base_cmd is not None:
                    supports_cam = _gr_sim_supports_camera(base_cmd, REPO_ROOT)
                    can_run = supports_cam or args.camera.strip() == "ricoh_gr4"
                    if can_run:
                        closed_loop = run_gr_sim_closed_loop(
                            base_cmd, profile, args.camera,
                            repo_root=REPO_ROOT,
                            split=args.split,
                            benchmark=args.benchmark,
                            data_dir=args.data_dir,
                            seed=args.seed,
                            trials_per_regime=args.trials_per_regime,
                            threads=args.threads,
                            capture_aperture_f=cap_ap,
                            false_lock_cap_pct=args.false_lock_cap_pct,
                            alpha_grid_csv=args.alpha_grid,
                            presets_csv=args.presets,
                            tune=args.tune,
                            supports_camera=supports_cam,
                        )
                        warnings.extend(closed_loop.pop("parse_warnings", []))
                    elif args.sim_backend == "gr-sim":
                        raise RuntimeError(
                            f"gr-sim pareto does not support --camera '{args.camera}' "
                            f"(supports_camera={supports_cam})"
                        )
                    else:
                        warnings.append(
                            f"gr-sim pareto lacks --camera support for '{args.camera}'; "
                            "using analytic_reference closed-loop simulator"
                        )
                elif args.sim_backend == "gr-sim":
                    raise RuntimeError("gr-sim binary not found (and cargo unavailable or --no-build set)")
                else:
                    warnings.append(
                        "prebuilt gr-sim unavailable (--no-build or cargo absent); "
                        "using analytic_reference closed-loop simulator"
                    )

        if closed_loop is None and args.sim_backend in ("auto", "analytic"):
            if args.tune:
                raise ValueError("--tune requires --sim-backend gr-sim")
            closed_loop = run_analytic_closed_loop(
                profile,
                split=args.split,
                seed=args.seed,
                trials_per_regime=args.trials_per_regime,
                presets=presets,
                capture_aperture_f=cap_ap,
                nd_ev=nd_ev,
            )

        pareto: dict[str, Any] = {}
        regression_diff: dict[str, Any] | None = None
        if closed_loop is not None:
            pts = closed_loop["points"]
            for realism in ("nominal", "domain_randomized"):
                r_pts = [p for p in pts if p["realism"] == realism]
                pareto[realism] = summarize_pareto(r_pts, false_lock_cap_pct=args.false_lock_cap_pct)
            if baseline_report is not None:
                b_cam = (baseline_report.get("camera") or {}).get("camera_id")
                b_be = (baseline_report.get("closed_loop") or {}).get("backend")
                if b_cam and b_cam != profile.camera_id:
                    warnings.append(f"baseline camera_id '{b_cam}' != candidate '{profile.camera_id}'")
                if b_be and b_be != closed_loop["backend"]:
                    warnings.append(f"baseline backend '{b_be}' != candidate '{closed_loop['backend']}'")
            regression_diff = build_regression_diff(
                pts, pareto, baseline_report,
                max_hv_regression=args.max_hv_regression,
                max_fl_regression_pp=args.max_fl_regression_pp,
            )

        model_bench: dict[str, Any] | None = None
        if args.weights is not None:
            model_bench = benchmark_model(
                args.weights, profile,
                checkpoint_path=args.checkpoint,
                eval_shards=args.eval_shards,
                seed=args.seed,
                warmup_iters=args.warmup_iters,
                bench_iters=args.bench_iters,
                allow_camera_mismatch=args.allow_camera_mismatch,
                allow_holdout=(args.split == "holdout" and args.confirm_holdout_audit),
            )

        rep = {
            "schema_version": SCHEMA_VERSION,
            "split": args.split,
            "holdout_audit_confirmed": bool(args.split == "holdout" and args.confirm_holdout_audit),
            "seed": args.seed,
            "camera": {
                "camera_id": profile.camera_id,
                "lens_id": profile.lens.lens_id,
                "source": profile.source,
                "mount_kind": str(profile.mount_kind),
                "focal_length_mm": profile.lens.focal_length_mm,
                "min_f_number": profile.lens.min_f_number,
                "max_f_number": profile.lens.max_f_number,
                "capture_aperture_f": cap_ap,
                "pixel_pitch_um": profile.sensor.pixel_pitch_um,
                "coc_crit_um": profile.sensor.coc_crit_um,
                "coc_std_um": profile.sensor.coc_std_um,
                "k_pd_um_per_px": round(profile.k_pd_um_per_px(), 4),
                "half_dof_crit_um": round(profile.half_dof_um(cap_ap), 4),
                "phase_kind": str(profile.phase_detect.kind),
                "cfa_pattern": str(profile.sensor.cfa_pattern),
                "stabilization": str(profile.stabilization),
                "actuator_kind": str(profile.lens.actuator.kind),
                "backlash_steps": profile.lens.actuator.backlash_steps,
                "nd_filter_stops_ev": profile.lens.nd_filter_stops_ev,
            },
            "hypervolume_reference": {
                "ref_miss_crit_pct": HV_REF_MISS_PCT,
                "ref_lock_ms": HV_REF_LOCK_MS,
                "ref_p95_lock_ms": HV_REF_P95_MS,
                "ref_energy_mj": HV_REF_ENERGY_MJ,
            },
            "closed_loop": closed_loop,
            "pareto": pareto,
            "regression_diff": regression_diff,
            "model_bench": model_bench,
            "warnings": warnings,
        }

        json_out = args.json_out or (args.out_dir / "bench_report.json" if args.out_dir else None)
        md_out = args.md_out or (args.out_dir / "bench_report.md" if args.out_dir else None)
        if json_out is not None:
            atomic_write_json(json_out, rep)
        md = format_bench_markdown(rep)
        if md_out is not None:
            atomic_write_text(md_out, md)
        if not args.quiet:
            print(md, end="")
        if args.fail_on_regression and regression_diff is not None and not regression_diff["passed"]:
            print(f"error: regression gate failed: {regression_diff['regressions']}", file=sys.stderr)
            return 1
        return 0
    except (SplitHygieneError, OracleLeakageError) as exc:
        print(f"error [split-hygiene]: {exc}", file=sys.stderr)
        return 3
    except (ProfileError, ContainerError, FileNotFoundError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
