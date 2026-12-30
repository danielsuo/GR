"""AF-SEM-1 pure-stdlib/NumPy/JAX module for optically-blind AF scaling.

Provides:
1. Opt-in source-stratified scene-grouped ``val_sel`` / ``val_eval`` splitting
   (``--val-split-mode stratified_source``; ``legacy_hash5`` stays byte-exact).
2. ``AFDCZR01`` / ``AFDCZP01`` sidecar I/O and strict inner-PDAF containment
   checks matching ``af/data/src/cross_zone.rs``.
3. Pure-JAX 2D encoders and exact ``a7_strict_64b`` Cortex-A7 INT8 billing for
   ``cross_zone_rel`` and ``sem_target_2d`` (plus ``sem_tabular_h4``).
4. Strictly causal (``obs``-only) feature extractors, gated fusion, strong
   zero-ML baselines, and calibrated metrics for ``cross_zone_rel``,
   ``sem_target_2d``, and ``dark_lowtex_2d``.
5. ``DB-120`` ``6,930 mWh`` battery accounting and plain-English per-100-photos
   shooter scorecard helpers.

NumPy and JAX are imported lazily so offline CI stays dependency-free.
Pure JAX/NumPy only; never modifies any ``THRESH_*`` gate constant.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import tomllib
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Any, Mapping, Sequence


class ValSplitMode(StrEnum):
    """Validation ``val_sel`` / ``val_eval`` partitioning policy."""

    LEGACY_HASH5 = "legacy_hash5"
    STRATIFIED_SOURCE = "stratified_source"


class SubgroupGranularity(IntEnum):
    """Granularity of a disjoint ``val_sel`` / ``val_eval`` split unit."""

    GROUP = 0
    TRAJECTORY = 1
    TEMPORAL_BLOCK = 2
    SAMPLE_HASH_BUCKET = 3


class SemTileClass(IntEnum):
    """3-class per-sub-tile label for ``sem_target_2d`` (4x4 focus box)."""

    BACKGROUND = 0
    SUBJECT = 1
    OCCLUDER = 2


class SemRegime(StrEnum):
    """Controlled AF-SEM-1 training/evaluation regime."""

    CROSS_ZONE_REL = "cross_zone_rel"
    SEM_TARGET_2D = "sem_target_2d"
    DARK_LOWTEX_2D = "dark_lowtex_2d"
    SCENE_ABS_2D = "scene_abs_2d"
    SEM_TABULAR_H4 = "sem_tabular_h4"


GRANULARITY_NAMES: dict[int, str] = {
    int(SubgroupGranularity.GROUP): "group",
    int(SubgroupGranularity.TRAJECTORY): "trajectory",
    int(SubgroupGranularity.TEMPORAL_BLOCK): "temporal_block",
    int(SubgroupGranularity.SAMPLE_HASH_BUCKET): "sample_hash_bucket",
}

CZ_REQ_MAGIC = b"AFDCZR01"
CZ_OUT_MAGIC = b"AFDCZP01"
CZ_SCHEMA = "af_data_cross_zone_phase_v1"
CZ_REQ_ROW_BYTES = 32
NUM_INNER_ANCHORS = 4
ANCHOR_OBS_COLS = 12
ANCHOR_GT_COLS = 2
OUTER_GT_COLS = 3
ANCHOR_MARGIN_NORM = 0.025
ANCHOR_STEP_NORM = 0.10

ANCHOR_OBS_NAMES: tuple[str, ...] = (
    "anchor_nx",
    "anchor_ny",
    "valid",
    "phase_shift_um",
    "phase_sigma_um",
    "confidence",
    "pkr",
    "contrast_l",
    "contrast_r",
    "clipped_frac",
    "at_boundary",
    "best_zncc",
)

# cross_zone_rel outputs: [dz_rel_norm, log_sigma_rel, same_logit, gate_logit, attn_0..3]
CROSS_ZONE_OUT_DIM = 8
CROSS_ZONE_COND_DIM = 16  # 8 spatial2d cond + 4 * (ax, ay)
CROSS_ZONE_GATE_BIAS = -1.5  # conservative near-park init at zero-init head
CROSS_ZONE_CUES_COLS = 8  # [dx, dy, dist, d_ycc, d_blur, edge_max, edge_mean, d_grad]

# sem_target_2d outputs: [mu_subj_norm, log_sigma_subj, 16 * 3 tile logits]
SEM_TARGET_GRID = 4
SEM_TARGET_TILES = 16
SEM_TARGET_CLASSES = 3
SEM_TARGET_OUT_DIM = 2 + SEM_TARGET_TILES * SEM_TARGET_CLASSES  # 50
SEM_TARGET_COND_DIM = 8
SEM_BOX_GT_CELLS = 8  # 8x8 in 32x48 GT grid -> 4x4 tiles of 2x2 cells (32x32 in 192x128)
SEM_BOX_HI_PX = 32

# Pre-registered physical & AF-GATE-4 reference thresholds (never alters THRESH_*).
MAE_STAR_SAT_PRE2_UM = 66.69730536323712
SAME_SURFACE_TOL_UM = 66.7
DETACHED_TOL_UM = 150.0
DETACHED_HARD_TOL_UM = 250.0
BIMODAL_MIN_SEP_UM = 53.2  # f/2.8 * 19.0 um standard CoC

# Feature-extraction cycle budgets @ 800 MHz Cortex-A7 (mirrors af_gate4.py).
FEAT_CYC_CROSS_ZONE = 920_000   # 1.15 ms: spatial2d (800k) + 4-anchor cues & 3x3 plane fit
FEAT_CYC_SEM_TARGET = 880_000   # 1.10 ms: spatial2d (800k) + 4x4 sub-tile stats
FEAT_CYC_SEM_TABULAR = 240_000  # 0.30 ms: 4x4 sub-tile tabular stats only

# Ricoh GR IV DB-120 battery constants (matches sim/eval/src/gr4w_features.rs).
DB120_CAPACITY_MWH = 6_930.0
MJ_PER_MWH = 3_600.0
DB120_CAPACITY_MJ = DB120_CAPACITY_MWH * MJ_PER_MWH  # 24,948,000 mJ
DB120_BASE_SHOTS_PER_CHARGE = 250.0
ON_CHIP_SRAM_BUDGET_BYTES = 5 * 1024 * 1024  # 5 MiB conservative on-chip SRAM tier

_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)")
_FNV_OFFSET = 0xCBF2_9CE4_8422_2325
_FNV_PRIME = 0x0100_0000_01B3
_U64_MASK = 0xFFFF_FFFF_FFFF_FFFF


# ---------------------------------------------------------------------------
# 1. Source-stratified scene-grouped val_sel / val_eval splitter
# ---------------------------------------------------------------------------


def fnv1a_64(text: str) -> int:
    """Exact 64-bit FNV-1a matching ``sim/world/src/rgbd.rs::fnv1a_64``."""
    h = _FNV_OFFSET
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * _FNV_PRIME) & _U64_MASK
    return h


def _stable_u64(tag: str, key: int, seed: int) -> int:
    dig = hashlib.sha256(f"{tag}\0{seed}\0{key}".encode("ascii")).digest()
    return struct.unpack("<Q", dig[:8])[0]


def parse_trajectory_and_order(
    source_id: str, group_id: str, sample_id: str,
) -> tuple[str, float | None, str]:
    """Extract ``(trajectory_key, numeric_frame_order, stem)`` from ``sample_id``.

    Examples:
    - ``tartanair_v2:ModernCityDowntown/Data_easy/P003/image_lcam_front/000096_lcam_front``
      -> ``("tartanair_v2\\0moderncitydowntown/data_easy/p003", 96.0, "000096_lcam_front")``
    - ``tum_rgbd:rgbd_dataset_freiburg2_desk/1311868164.363181``
      -> ``("tum_rgbd\\0rgbd_dataset_freiburg2_desk", 1311868164.363181, "1311868164.363181")``
    """
    prefix = f"{source_id}:"
    rel = sample_id[len(prefix):] if sample_id.startswith(prefix) else sample_id
    parts = [p for p in rel.replace("\\", "/").split("/") if p]
    stem = parts[-1] if parts else rel
    dirs = parts[:-1]
    if dirs and dirs[-1].lower() in ("image_lcam_front", "rgb", "images", "color", "left"):
        dirs = dirs[:-1]
    if dirs:
        traj = f"{source_id}\0{'/'.join(dirs).lower()}"
    else:
        traj = f"{source_id}\0{group_id.strip().lower()}"
    m = _NUM_RE.search(stem)
    num: float | None = None
    if m is not None:
        try:
            v = float(m.group(1))
            if math.isfinite(v):
                num = v
        except ValueError:
            num = None
    return traj, num, stem


def derive_subgroups_from_dedup_index(
    paths: Sequence[str | Path],
    *,
    split_filter: str | None = "corpus_val",
    temporal_blocks: int = 10,
) -> dict[int, tuple[int, int, int]]:
    """Build ``sample_hash -> (subgroup_hash, granularity_code, frame_order)``.

    For each ``(source_id, group_id)``:
    - If ``>= 2`` distinct trajectory directories exist, each trajectory becomes
      a disjoint ``TRAJECTORY`` sub-group (zero cross-trajectory leakage).
    - Otherwise, frames are ordered by parsed timestamp/frame index (fallback
      lexicographic stem) and binned into ``temporal_blocks`` contiguous
      ``TEMPORAL_BLOCK`` sub-groups with sequential ``frame_order`` ``0..M-1``.
    """
    import af_common as ac

    if temporal_blocks < 2:
        raise ValueError(f"temporal_blocks must be >= 2, got {temporal_blocks}")
    if split_filter is not None:
        ac.assert_not_holdout_path("dedup_index", split=split_filter)
    by_group: dict[tuple[str, str], list[tuple[int, str, float | None, str]]] = {}
    for p in paths:
        pp = Path(p)
        ac.assert_not_holdout_path(pp)
        with pp.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                sp = str(row.get("split", ""))
                if sp:
                    ac.assert_not_holdout_path(pp, split=sp)
                if split_filter is not None and sp != split_filter:
                    continue
                sid = str(row["sample_id"])
                src = str(row["source_id"])
                gid = str(row["group_id"]).strip().lower()
                sh = fnv1a_64(sid)
                traj, num, stem = parse_trajectory_and_order(src, gid, sid)
                by_group.setdefault((src, gid), []).append((sh, traj, num, stem))

    out: dict[int, tuple[int, int, int]] = {}
    for (src, gid), items in sorted(by_group.items()):
        # Deduplicate by sample_hash deterministically.
        uniq: dict[int, tuple[str, float | None, str]] = {}
        for sh, traj, num, stem in items:
            uniq.setdefault(sh, (traj, num, stem))
        trajs = {v[0] for v in uniq.values()}
        if len(trajs) >= 2:
            for sh, (traj, _, _) in uniq.items():
                out[sh] = (fnv1a_64(f"traj\0{traj}"), int(SubgroupGranularity.TRAJECTORY), -1)
        else:
            ordered = sorted(
                uniq.items(),
                key=lambda kv: (0 if kv[1][1] is not None else 1, kv[1][1] or 0.0, kv[1][2], kv[0]),
            )
            m = len(ordered)
            nb = min(temporal_blocks, max(1, m))
            for idx, (sh, _) in enumerate(ordered):
                bid = (idx * nb) // max(1, m)
                sgh = fnv1a_64(f"tblock\0{src}\0{gid}\0{bid}")
                out[sh] = (sgh, int(SubgroupGranularity.TEMPORAL_BLOCK), idx)
    return out


def attach_subgroups_np(
    np: Any,
    sample_hash: Any,
    group_hash: Any,
    lookup: Mapping[int, tuple[int, int, int]],
) -> tuple[Any, Any, Any, int]:
    """Map ``sample_hash`` rows into ``(subgroup_hash, granularity, frame_order, n_hit)``."""
    sh = np.asarray(sample_hash, dtype=np.uint64)
    gh = np.asarray(group_hash, dtype=np.uint64)
    n = int(sh.size)
    sgh = gh.copy()
    gran = np.full((n,), int(SubgroupGranularity.GROUP), dtype=np.uint8)
    f_ord = np.full((n,), -1, dtype=np.int32)
    hits = 0
    for i in range(n):
        rec = lookup.get(int(sh[i]))
        if rec is not None:
            sgh[i] = np.uint64(rec[0])
            gran[i] = np.uint8(rec[1])
            f_ord[i] = np.int32(rec[2])
            hits += 1
    return sgh, gran, f_ord, hits


def _select_balanced_units(
    units: Sequence[tuple[int, int]], target_rows: float, seed: int,
) -> set[int]:
    """Deterministically pick a non-empty proper subset minimizing ``|sum - target|``."""
    if len(units) < 2:
        raise ValueError("need at least 2 units to split into val_sel and val_eval")
    ordered = sorted(units, key=lambda u: (_stable_u64("af_sem1_unit", u[0], seed), u[0]))
    counts = {u: int(c) for u, c in ordered}
    # Greedy pass in deterministic hash order, then 1-add/1-drop/1-swap refinement.
    sel: set[int] = set()
    cur = 0
    for u, c in ordered:
        if len(sel) >= len(ordered) - 1:
            break
        if abs((cur + c) - target_rows) < abs(cur - target_rows):
            sel.add(u)
            cur += c
    if not sel:
        best_u = min(ordered, key=lambda u: (abs(u[1] - target_rows), _stable_u64("af_sem1_unit", u[0], seed)))[0]
        sel.add(best_u)
        cur = counts[best_u]
    if len(sel) == len(ordered):
        drop_u = min(ordered, key=lambda u: (abs((cur - u[1]) - target_rows), u[0]))[0]
        sel.remove(drop_u)
        cur -= counts[drop_u]

    for _ in range(64):
        best_err = abs(cur - target_rows)
        move: tuple[int | None, int | None] | None = None
        sel_list = [u for u, _ in ordered if u in sel]
        rem_list = [u for u, _ in ordered if u not in sel]
        if len(rem_list) > 1:
            for u in rem_list:
                e = abs(cur + counts[u] - target_rows)
                if e + 1e-9 < best_err:
                    best_err = e
                    move = (u, None)
        if len(sel_list) > 1:
            for u in sel_list:
                e = abs(cur - counts[u] - target_rows)
                if e + 1e-9 < best_err:
                    best_err = e
                    move = (None, u)
        for u_in in rem_list:
            for u_out in sel_list:
                e = abs(cur + counts[u_in] - counts[u_out] - target_rows)
                if e + 1e-9 < best_err:
                    best_err = e
                    move = (u_in, u_out)
        if move is None:
            break
        u_in, u_out = move
        if u_out is not None:
            sel.remove(u_out)
            cur -= counts[u_out]
        if u_in is not None:
            sel.add(u_in)
            cur += counts[u_in]
    return sel


@dataclass(frozen=True)
class ValSplitResult:
    """Output of :func:`split_val_sel_eval`."""

    sel_mask: Any
    ev_mask: Any
    guard_mask: Any
    eff_group_hash: Any
    audit: dict[str, Any]


def split_val_sel_eval(
    np: Any,
    group_hash: Any,
    *,
    mode: ValSplitMode | str = ValSplitMode.LEGACY_HASH5,
    source_stratum: Any | None = None,
    sample_hash: Any | None = None,
    subgroup_hash: Any | None = None,
    subgroup_granularity: Any | None = None,
    frame_order: Any | None = None,
    depth_kind: Any | None = None,
    sel_frac: float = 0.20,
    temporal_guard_frames: int = 16,
    fallback_buckets: int = 10,
    seed: int = 20_261_225,
) -> ValSplitResult:
    """Partition ``corpus_val`` into disjoint ``val_sel`` and ``val_eval``.

    - ``legacy_hash5``: exact ``(group_hash % 5) == 0`` (100% AF-GATE-2/3/4 parity).
    - ``stratified_source``: balances each source stratum to ``sel_frac`` (20%)
      / ``1 - sel_frac`` (80%). Multi-group sources keep every ``group_hash``
      intact (0 cross-scene overlap). Single-group sources (e.g. ``tartanair``
      single-env ``ModernCityDowntown`` or ``tum`` single-seq ``freiburg2_desk``)
      split into disjoint ``subgroup_hash`` units (trajectories, or contiguous
      temporal blocks with ``temporal_guard_frames`` dropped at the boundary),
      falling back to deterministic ``sample_hash`` buckets when no sub-group
      metadata is supplied (so multiple tuples of one frame never straddle).
    """
    import af_gate4 as ag4

    vmode = ValSplitMode(str(mode))
    gh = np.asarray(group_hash, dtype=np.uint64)
    n = int(gh.size)
    if n == 0:
        raise ValueError("cannot split empty validation array")
    if vmode == ValSplitMode.LEGACY_HASH5:
        sel = (gh % np.uint64(5)) == np.uint64(0)
        if not np.any(sel) or np.all(sel):
            raise RuntimeError("val_sel / val_eval group split is empty")
        ev = ~sel
        guard = np.zeros((n,), dtype=bool)
        return ValSplitResult(sel, ev, guard, gh.copy(), {"mode": str(vmode)})

    if not (0.0 < sel_frac < 1.0):
        raise ValueError(f"sel_frac must be in (0, 1), got {sel_frac}")
    if temporal_guard_frames < 0 or fallback_buckets < 2:
        raise ValueError("invalid temporal_guard_frames or fallback_buckets")

    ss = (
        np.zeros((n,), dtype=np.int32)
        if source_stratum is None
        else np.asarray(source_stratum, dtype=np.int32)
    )
    sh = None if sample_hash is None else np.asarray(sample_hash, dtype=np.uint64)
    sgh = None if subgroup_hash is None else np.asarray(subgroup_hash, dtype=np.uint64)
    sgr = None if subgroup_granularity is None else np.asarray(subgroup_granularity, dtype=np.int32)
    ford = None if frame_order is None else np.asarray(frame_order, dtype=np.int32)
    dk = None if depth_kind is None else np.asarray(depth_kind, dtype=np.int32)

    sel_mask = np.zeros((n,), dtype=bool)
    ev_mask = np.zeros((n,), dtype=bool)
    guard_mask = np.zeros((n,), dtype=bool)
    eff_gh = gh.copy()
    by_source: dict[str, dict[str, Any]] = {}
    subsplit_sources: list[str] = []

    for sv in sorted(int(v) for v in np.unique(ss)):
        sname = ag4.SOURCE_STRATUM_NAMES.get(sv, f"src_{sv}")
        idx = np.flatnonzero(ss == sv)
        ns = int(idx.size)
        g_vals, g_cnts = np.unique(gh[idx], return_counts=True)
        target = sel_frac * float(ns)
        min_gap: int | None = None

        if g_vals.size >= 2:
            units = [(int(g), int(c)) for g, c in zip(g_vals, g_cnts)]
            chosen = _select_balanced_units(units, target, seed + sv * 31)
            chosen_arr = np.array(sorted(chosen), dtype=np.uint64)
            is_sel = np.isin(gh[idx], chosen_arr)
            sel_mask[idx[is_sel]] = True
            ev_mask[idx[~is_sel]] = True
            gran_name = "group"
        else:
            # Single top-level group: split into disjoint sub-groups and disclose.
            subsplit_sources.append(sname)
            use_sgh = sgh is not None and np.unique(sgh[idx]).size >= 2
            if use_sgh:
                assert sgh is not None
                u_arr = sgh[idx]
                if sh is not None:
                    seen_u: dict[int, int] = {}
                    for s_i, u_i in zip(sh[idx].tolist(), u_arr.tolist()):
                        prev = seen_u.get(s_i)
                        if prev is not None and prev != u_i:
                            raise ValueError(
                                f"sample_hash {s_i} straddles multiple subgroup_hash values in {sname}"
                            )
                        seen_u[s_i] = u_i
                is_temp = (
                    sgr is not None
                    and ford is not None
                    and bool(np.all(sgr[idx] == int(SubgroupGranularity.TEMPORAL_BLOCK)))
                    and bool(np.all(ford[idx] >= 0))
                )
                if is_temp:
                    assert ford is not None
                    fo = ford[idx]
                    # Pick a contiguous prefix of temporal blocks (or suffix by seed)
                    # so only one boundary exists, then drop temporal_guard_frames around it.
                    u_vals = np.unique(u_arr)
                    blk_info = sorted(
                        (int(fo[u_arr == u].min()), int(fo[u_arr == u].max()), int(u), int((u_arr == u).sum()))
                        for u in u_vals
                    )
                    if (_stable_u64("af_sem1_tdir", int(g_vals[0]), seed) & 1) == 1:
                        blk_info = list(reversed(blk_info))
                    best_k, best_e, acc = 1, float("inf"), 0
                    for k in range(1, len(blk_info)):
                        acc += blk_info[k - 1][3]
                        e = abs(acc - target)
                        if e < best_e:
                            best_e, best_k = e, k
                    chosen_arr = np.array(sorted(b[2] for b in blk_info[:best_k]), dtype=np.uint64)
                    is_sel = np.isin(u_arr, chosen_arr)
                    is_ev = ~is_sel
                    if temporal_guard_frames > 0 and np.any(is_sel) and np.any(is_ev):
                        s_max, s_min = int(fo[is_sel].max()), int(fo[is_sel].min())
                        e_max, e_min = int(fo[is_ev].max()), int(fo[is_ev].min())
                        half_l = temporal_guard_frames // 2
                        half_r = temporal_guard_frames - half_l
                        if s_max < e_min:
                            drop_s = is_sel & (fo > s_max - half_l)
                            drop_e = is_ev & (fo < e_min + half_r)
                        else:
                            drop_e = is_ev & (fo > e_max - half_l)
                            drop_s = is_sel & (fo < s_min + half_r)
                        if np.any(is_sel & ~drop_s) and np.any(is_ev & ~drop_e):
                            is_g = drop_s | drop_e
                            is_sel = is_sel & ~is_g
                            is_ev = is_ev & ~is_g
                            guard_mask[idx[is_g]] = True
                    # Verify actual minimum frame-order gap between sel and eval.
                    fs, fe = fo[is_sel], fo[is_ev]
                    if int(fs.max()) < int(fe.min()):
                        min_gap = int(fe.min()) - int(fs.max())
                    else:
                        min_gap = int(fs.min()) - int(fe.max())
                    sel_mask[idx[is_sel]] = True
                    ev_mask[idx[is_ev]] = True
                    eff_gh[idx] = u_arr
                    gran_name = "temporal_block"
                else:
                    u_vals, u_cnts = np.unique(u_arr, return_counts=True)
                    units = [(int(u), int(c)) for u, c in zip(u_vals, u_cnts)]
                    chosen = _select_balanced_units(units, target, seed + sv * 31)
                    chosen_arr = np.array(sorted(chosen), dtype=np.uint64)
                    is_sel = np.isin(u_arr, chosen_arr)
                    sel_mask[idx[is_sel]] = True
                    ev_mask[idx[~is_sel]] = True
                    eff_gh[idx] = u_arr
                    gran_name = (
                        GRANULARITY_NAMES.get(int(sgr[idx[0]]), "trajectory")
                        if sgr is not None else "trajectory"
                    )
            elif sh is not None and np.unique(sh[idx]).size >= 2:
                ush = np.unique(sh[idx])
                nb = min(fallback_buckets, int(ush.size))
                bmap = {
                    int(h): fnv1a_64(f"sbkt\0{sv}\0{int(g_vals[0])}\0{_stable_u64('af_sem1_sb', int(h), seed) % nb}")
                    for h in ush
                }
                u_arr = np.array([bmap[int(h)] for h in sh[idx]], dtype=np.uint64)
                if np.unique(u_arr).size < 2:
                    # Guarantee >= 2 distinct buckets when nb is tiny and hashes collide.
                    bmap = {
                        int(h): fnv1a_64(f"sbkt\0{sv}\0{int(g_vals[0])}\0{i % 2}")
                        for i, h in enumerate(sorted(int(x) for x in ush))
                    }
                    u_arr = np.array([bmap[int(h)] for h in sh[idx]], dtype=np.uint64)
                u_vals, u_cnts = np.unique(u_arr, return_counts=True)
                chosen = _select_balanced_units(
                    [(int(u), int(c)) for u, c in zip(u_vals, u_cnts)], target, seed + sv * 31,
                )
                is_sel = np.isin(u_arr, np.array(sorted(chosen), dtype=np.uint64))
                sel_mask[idx[is_sel]] = True
                ev_mask[idx[~is_sel]] = True
                eff_gh[idx] = u_arr
                gran_name = "sample_hash_bucket"
            else:
                raise ValueError(
                    f"source {sname!r} has only 1 group and <2 distinct sub-groups/samples; "
                    "cannot split without cross-sample leakage"
                )

        si = idx[sel_mask[idx]]
        ei = idx[ev_mask[idx]]
        gi = idx[guard_mask[idx]]
        raw_ov = int(np.intersect1d(np.unique(gh[si]), np.unique(gh[ei])).size)
        eff_ov = int(np.intersect1d(np.unique(eff_gh[si]), np.unique(eff_gh[ei])).size)
        smp_ov = (
            int(np.intersect1d(np.unique(sh[si]), np.unique(sh[ei])).size)
            if sh is not None else 0
        )
        if eff_ov > 0 or smp_ov > 0 or (g_vals.size >= 2 and raw_ov > 0):
            raise RuntimeError(
                f"stratified_source leakage in {sname}: raw_ov={raw_ov} eff_ov={eff_ov} smp_ov={smp_ov}"
            )
        rec: dict[str, Any] = {
            "stratum_id": sv,
            "granularity": gran_name,
            "total_rows": ns,
            "raw_groups": int(g_vals.size),
            "eff_groups": int(np.unique(eff_gh[idx]).size),
            "val_sel_rows": int(si.size),
            "val_sel_eff_groups": int(np.unique(eff_gh[si]).size),
            "val_eval_rows": int(ei.size),
            "val_eval_eff_groups": int(np.unique(eff_gh[ei]).size),
            "guard_dropped_rows": int(gi.size),
            "val_sel_frac": float(si.size) / max(1.0, float(si.size + ei.size)),
            "raw_group_overlap": raw_ov,
            "eff_group_overlap": eff_ov,
            "sample_hash_overlap": smp_ov,
        }
        if min_gap is not None:
            rec["min_temporal_frame_gap"] = min_gap
        by_source[sname] = rec

    tot_eff_ov = int(np.intersect1d(np.unique(eff_gh[sel_mask]), np.unique(eff_gh[ev_mask])).size)
    tot_raw_ov = int(np.intersect1d(np.unique(gh[sel_mask]), np.unique(gh[ev_mask])).size)
    tot_smp_ov = (
        int(np.intersect1d(np.unique(sh[sel_mask]), np.unique(sh[ev_mask])).size)
        if sh is not None else 0
    )
    if tot_eff_ov > 0 or tot_smp_ov > 0:
        raise RuntimeError(
            f"global stratified_source overlap: eff={tot_eff_ov}, sample={tot_smp_ov}"
        )

    audit: dict[str, Any] = {
        "mode": str(vmode),
        "target_sel_frac": float(sel_frac),
        "temporal_guard_frames": int(temporal_guard_frames),
        "n_total": n,
        "n_val_sel": int(sel_mask.sum()),
        "n_val_eval": int(ev_mask.sum()),
        "n_guard_dropped": int(guard_mask.sum()),
        "val_sel_eval_eff_group_overlap": tot_eff_ov,
        "val_sel_eval_raw_group_overlap": tot_raw_ov,
        "val_sel_eval_sample_overlap": tot_smp_ov,
        "single_group_sources_subsplit": subsplit_sources,
        "by_source": by_source,
    }
    if dk is not None:
        for tag, msk in (("val_sel", sel_mask), ("val_eval", ev_mask)):
            dm = msk & (dk == 1)
            dn = int(dm.sum())
            if dn > 0:
                audit[f"{tag}_dk1_source_frac"] = {
                    ag4.SOURCE_STRATUM_NAMES.get(int(v), f"src_{int(v)}"): float((dm & (ss == v)).sum()) / dn
                    for v in sorted(int(x) for x in np.unique(ss[dm]))
                }
    return ValSplitResult(sel_mask, ev_mask, guard_mask, eff_gh, audit)


def cap_stratified_indices(
    np: Any, idx: Any, cap: int, source_stratum: Any | None, rng: Any,
) -> Any:
    """Cap ``idx`` to ``<= cap`` rows proportionally across source strata."""
    if idx.size <= cap:
        return idx
    if source_stratum is None:
        return np.sort(rng.choice(idx, size=cap, replace=False))
    ss = np.asarray(source_stratum, dtype=np.int32)[idx]
    vals = sorted(int(v) for v in np.unique(ss))
    parts = [idx[ss == v] for v in vals]
    quotas = [max(1, int(round(cap * p.size / float(idx.size)))) for p in parts]
    quotas = [min(q, int(p.size)) for q, p in zip(quotas, parts)]
    while sum(quotas) > cap:
        bi = max(range(len(quotas)), key=lambda i: (quotas[i], -i))
        if quotas[bi] <= 1:
            break
        quotas[bi] -= 1
    while sum(quotas) < cap:
        cands = [i for i in range(len(quotas)) if quotas[i] < parts[i].size]
        if not cands:
            break
        bi = max(cands, key=lambda i: (parts[i].size - quotas[i], -i))
        quotas[bi] += 1
    kept = [
        p if q >= p.size else rng.choice(p, size=q, replace=False)
        for p, q in zip(parts, quotas)
    ]
    return np.sort(np.concatenate(kept))


# ---------------------------------------------------------------------------
# 2. Profile PDAF geometry, inner-anchor selection, & AFDCZR01/AFDCZP01 I/O
# ---------------------------------------------------------------------------


def _load_profile_toml_raw(profile: Any) -> dict[str, Any]:
    src = str(getattr(profile, "source", ""))
    if src.startswith("toml:"):
        p = Path(src[5:])
        if p.is_file():
            return tomllib.loads(p.read_text(encoding="utf-8"))
    import af_common as ac

    stem = ac.profile_toml_stem(profile.camera_id)
    cand = Path(__file__).resolve().parent.parent / "profiles" / f"{stem}.toml"
    if cand.is_file():
        return tomllib.loads(cand.read_text(encoding="utf-8"))
    return {}


def pdaf_box_for_profile(profile: Any) -> tuple[float, float, float, float]:
    """Return ``(x0, y0, x1, y1)`` normalized PDAF coverage box from profile TOML."""
    if not profile.has_phase:
        return (0.0, 0.0, 0.0, 0.0)
    raw = _load_profile_toml_raw(profile)
    pd = raw.get("body", {}).get("phase_detect", {})
    keys = ("coverage_x0_norm", "coverage_y0_norm", "coverage_x1_norm", "coverage_y1_norm")
    if all(k in pd for k in keys):
        return (float(pd[keys[0]]), float(pd[keys[1]]), float(pd[keys[2]]), float(pd[keys[3]]))
    # Centered square fallback matching coverage_frac for custom inline profiles.
    cf = max(0.01, min(1.0, float(profile.phase_detect.coverage_frac)))
    side = math.sqrt(cf)
    m = 0.5 * (1.0 - side)
    return (m, m, 1.0 - m, 1.0 - m)


def scan_step_um_for_profile(profile: Any) -> tuple[float, float]:
    """Return ``(fine_step_um, coarse_step_um)`` from profile TOML (1-step lock range)."""
    raw = _load_profile_toml_raw(profile)
    cs = raw.get("body", {}).get("contrast_scan", {})
    um = float(profile.lens.um_per_step)
    fine = float(cs.get("fine_step_steps", 16)) * um
    coarse = float(cs.get("coarse_step_steps", 60)) * um
    return fine, coarse


def select_inner_anchors(
    pdaf_box: Sequence[float], outer_nx: float, outer_ny: float,
) -> list[tuple[float, float]]:
    """Exact Python mirror of Rust ``cross_zone::select_inner_anchors``."""
    x0, y0, x1, y1 = (float(v) for v in pdaf_box)
    if not (math.isfinite(outer_nx) and math.isfinite(outer_ny)):
        raise ValueError("non-finite outer ROI coordinate")
    if x0 <= outer_nx <= x1 and y0 <= outer_ny <= y1:
        raise ValueError(
            f"outer ROI ({outer_nx:.4f}, {outer_ny:.4f}) lies inside pdaf_box_norm {tuple(pdaf_box)}"
        )
    mx = min(ANCHOR_MARGIN_NORM, 0.15 * (x1 - x0))
    my = min(ANCHOR_MARGIN_NORM, 0.15 * (y1 - y0))
    lx, hx = x0 + mx, x1 - mx
    ly, hy = y0 + my, y1 - my
    a0x = min(max(outer_nx, lx), hx)
    a0y = min(max(outer_ny, ly), hy)
    dx, dy = a0x - outer_nx, a0y - outer_ny
    norm = max(math.hypot(dx, dy), 1e-9)
    ux, uy = dx / norm, dy / norm
    tx, ty = -uy, ux
    step_n = min(ANCHOR_STEP_NORM, 0.45 * max(min(hx - lx, hy - ly), 0.02))
    step_t = ANCHOR_STEP_NORM

    def _cl(x: float, y: float) -> tuple[float, float]:
        return (min(max(x, lx), hx), min(max(y, ly), hy))

    return [
        (a0x, a0y),
        _cl(a0x + ux * step_n, a0y + uy * step_n),
        _cl(a0x - tx * step_t, a0y - ty * step_t),
        _cl(a0x + tx * step_t, a0y + ty * step_t),
    ]


def validate_inner_anchors_obs_np(
    np: Any, outer_nx: Any, outer_ny: Any, obs_anchors: Any, pdaf_box: Sequence[float],
) -> None:
    """Fail-closed guard: outer ROIs strictly outside, valid anchors strictly inside."""
    x0, y0, x1, y1 = (float(v) for v in pdaf_box)
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError(f"invalid pdaf_box_norm {tuple(pdaf_box)}")
    ox = np.asarray(outer_nx, dtype=np.float64)
    oy = np.asarray(outer_ny, dtype=np.float64)
    oa = np.asarray(obs_anchors, dtype=np.float64)
    if oa.ndim != 3 or oa.shape != (ox.size, NUM_INNER_ANCHORS, ANCHOR_OBS_COLS):
        raise ValueError(
            f"obs_anchors must have shape ({ox.size}, {NUM_INNER_ANCHORS}, {ANCHOR_OBS_COLS}), got {oa.shape}"
        )
    if not (np.all(np.isfinite(ox)) and np.all(np.isfinite(oy)) and np.all(np.isfinite(oa))):
        raise ValueError("non-finite value in outer ROI or obs_anchors")
    in_outer = (ox >= x0) & (ox <= x1) & (oy >= y0) & (oy <= y1)
    if np.any(in_outer):
        raise ValueError(
            f"{int(in_outer.sum())} outer ROI(s) lie inside pdaf_box_norm (outer phase forbidden)"
        )
    ax, ay = oa[:, :, 0], oa[:, :, 1]
    bad_anc = ~((ax > x0) & (ax < x1) & (ay > y0) & (ay < y1))
    if np.any(bad_anc):
        raise ValueError(
            f"{int(bad_anc.sum())} inner anchor(s) fall outside strict pdaf_box_norm {tuple(pdaf_box)}"
        )


def write_inner_phase_requests(
    path: str | Path,
    rows: Sequence[tuple[int, float, float, float, float, float, float]],
) -> Path:
    """Atomically write an ``AFDCZR01`` request table for ``gr-af-data inner-phase``.

    Each row tuple must match ``af/data/src/cross_zone.rs`` (``<Q6f``):
    ``(sample_hash, ev, af_f, fl_mm, opt_rel_pulse, outer_nx, outer_ny)``.
    """
    import af_common as ac

    p = Path(path)
    ac.assert_not_holdout_path(p)
    buf = bytearray(16 + len(rows) * CZ_REQ_ROW_BYTES)
    buf[:8] = CZ_REQ_MAGIC
    struct.pack_into("<Q", buf, 8, len(rows))
    for i, r in enumerate(rows):
        struct.pack_into("<Q6f", buf, 16 + i * CZ_REQ_ROW_BYTES, int(r[0]), *r[1:])
    ac.atomic_write_bytes(p, bytes(buf))
    return p


def read_inner_phase_sidecar(
    path: str | Path, *, obs_only: bool = False, np: Any = None,
) -> dict[str, Any]:
    """Read and validate an ``AFDCZP01`` sidecar (``obs_only=True`` omits ``gt``)."""
    import af_common as ac

    if np is None:
        import numpy as np  # type: ignore[no-redef]
    p = Path(path)
    ac.assert_not_holdout_path(p)
    raw = p.read_bytes()
    if len(raw) < 16 or raw[:8] != CZ_OUT_MAGIC:
        raise ValueError(f"{p}: invalid AFDCZP01 magic or truncated header")
    (hlen,) = struct.unpack("<Q", raw[8:16])
    if hlen == 0 or 16 + hlen > len(raw):
        raise ValueError(f"{p}: invalid AFDCZP01 header length {hlen}")
    hdr = json.loads(raw[16 : 16 + hlen].decode("utf-8"))
    if hdr.get("schema") != CZ_SCHEMA:
        raise ValueError(f"{p}: unexpected schema {hdr.get('schema')!r}")
    ad = ac.import_af_dataset()
    for col in hdr.get("obs_feature_names", ()):
        lc = str(col).lower()
        if lc in ("tol", "defocus_pulses", "defocus_um", "coc_um") or any(
            tok in lc for tok in ad.FORBIDDEN_OBS_TOKENS
        ):
            raise ac.OracleLeakageError(f"{p}: forbidden oracle obs column {col!r}")
    n = int(hdr["num_rows"])
    na = int(hdr["num_anchors"])
    oc = int(hdr["obs_cols"])
    gc = int(hdr["gt_cols"])
    ogc = int(hdr["outer_gt_cols"])
    off = int(hdr["data_offset"])
    if (na, oc, gc, ogc) != (NUM_INNER_ANCHORS, ANCHOR_OBS_COLS, ANCHOR_GT_COLS, OUTER_GT_COLS):
        raise ValueError(f"{p}: unexpected anchor dims {(na, oc, gc, ogc)}")
    sz_sh = n * 8
    sz_roi = n * 2 * 4
    sz_obs = n * na * oc * 4
    sz_gt = n * na * gc * 4
    sz_ogt = n * ogc * 4
    if off < 16 + hlen or off + sz_sh + sz_roi + sz_obs + sz_gt + sz_ogt != len(raw):
        raise ValueError(f"{p}: AFDCZP01 payload byte length mismatch")
    mv = memoryview(raw)
    c = off
    sh = np.frombuffer(mv[c : c + sz_sh], dtype="<u8").copy()
    c += sz_sh
    roi = np.frombuffer(mv[c : c + sz_roi], dtype="<f4").reshape(n, 2).copy()
    c += sz_roi
    obs = np.frombuffer(mv[c : c + sz_obs], dtype="<f4").reshape(n, na, oc).copy()
    c += sz_obs
    out: dict[str, Any] = {
        "header": hdr,
        "sample_hash": sh,
        "outer_roi": roi,
        "obs_anchors": obs,
    }
    if not obs_only:
        out["gt_anchors"] = np.frombuffer(mv[c : c + sz_gt], dtype="<f4").reshape(n, na, gc).copy()
        c += sz_gt
        out["gt_outer"] = np.frombuffer(mv[c : c + sz_ogt], dtype="<f4").reshape(n, ogc).copy()
    return out


# ---------------------------------------------------------------------------
# 3. Pure-JAX 2D encoders & exact a7_strict_64b Cortex-A7 INT8 billing
# ---------------------------------------------------------------------------


def _sem_tile_c(base_c: int) -> int:
    return max(4, int(base_c) // 2)


def cross_zone_encoder_spec(
    spatial_shape: Sequence[int], base_c: int, cond_dim: int,
) -> tuple[dict[str, tuple[int, int]], int, int, int]:
    """Dual-stream 2D DW-sep encoder with outer-ROI + inner-anchor + bridge pooling."""
    import af_gate4 as ag4

    if (
        len(spatial_shape) != 3
        or int(spatial_shape[0]) < 8
        or int(spatial_shape[1]) < 8
        or int(spatial_shape[2]) != ag4.SPATIAL2D_CH
    ):
        raise ValueError(
            f"cross_zone_rel requires spatial_shape (H>=8, W>=8, {ag4.SPATIAL2D_CH}), got {spatial_shape!r}"
        )
    if base_c < 1 or cond_dim < CROSS_ZONE_COND_DIM:
        raise ValueError(f"invalid cross_zone_rel base_c={base_c} or cond_dim={cond_dim}")
    hi, wi = int(spatial_shape[0]), int(spatial_shape[1])
    c0 = int(base_c)
    shapes: dict[str, tuple[int, int]] = {}
    # ctx: 11 spatial2d + (dx_a0, dy_a0, rg_anc_sum) = 14; roi: 9 + rg_a0_roi = 10.
    enc_m = ag4._spatial2d_branch_spec("ctx", hi, wi, 14, (c0, 2 * c0, 4 * c0), cond_dim, shapes)  # noqa: SLF001
    enc_m += ag4._spatial2d_branch_spec("roi", hi, wi, 10, (c0, 2 * c0, 2 * c0), cond_dim, shapes)  # noqa: SLF001
    # ctx s1: (mean, out, out-a0, mid)=8c0; s2: (mean, out, out-a0)=12c0
    # roi s1: (out, out-mean, out-a0)=6c0;  s2: (out, mean)=4c0
    raw_pool = 30 * c0
    enc_out = 4 * c0
    shapes["enc_fuse"] = (enc_out, raw_pool)
    enc_m += enc_out * raw_pool
    enc_p = sum(r * c + r for r, c in shapes.values())
    return shapes, enc_out, enc_p, enc_m


def sem_target_encoder_spec(
    spatial_shape: Sequence[int], base_c: int, cond_dim: int,
) -> tuple[dict[str, tuple[int, int]], int, int, int]:
    """Dual-stream 2D DW-sep encoder preserving the 4x4 focus-box sub-tile grid."""
    import af_gate4 as ag4

    if (
        len(spatial_shape) != 3
        or int(spatial_shape[0]) < 8
        or int(spatial_shape[1]) < 8
        or int(spatial_shape[2]) != ag4.SPATIAL2D_CH
    ):
        raise ValueError(
            f"sem_target_2d requires spatial_shape (H>=8, W>=8, {ag4.SPATIAL2D_CH}), got {spatial_shape!r}"
        )
    if base_c < 1 or cond_dim < 6:
        raise ValueError(f"invalid sem_target_2d base_c={base_c} or cond_dim={cond_dim}")
    hi, wi = int(spatial_shape[0]), int(spatial_shape[1])
    c0 = int(base_c)
    ct = _sem_tile_c(c0)
    shapes: dict[str, tuple[int, int]] = {}
    enc_m = ag4._spatial2d_branch_spec("ctx", hi, wi, 11, (c0, 2 * c0, 4 * c0), cond_dim, shapes)  # noqa: SLF001
    enc_m += ag4._spatial2d_branch_spec("roi", hi, wi, 9, (c0, 2 * c0, 2 * c0), cond_dim, shapes)  # noqa: SLF001
    shapes["enc_tile_proj"] = (ct, 3 * c0)
    enc_m += SEM_TARGET_TILES * ct * (3 * c0)
    raw_pool = 20 * c0 + SEM_TARGET_TILES * ct
    enc_out = 4 * c0
    shapes["enc_fuse"] = (enc_out, raw_pool)
    enc_m += enc_out * raw_pool
    enc_p = sum(r * c + r for r, c in shapes.values())
    return shapes, enc_out, enc_p, enc_m


def _run_dw_branch_stages_jax(
    jax: Any, jnp: Any, lax: Any,
    tag: str, z: Any, chs: tuple[int, int, int], cond: Any,
    wb_fn: Any, pw_fn: Any, dw2d_fn: Any,
) -> list[Any]:
    bsz, hi, wi, ci = z.shape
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
    stages: list[Any] = []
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
        stages.append(z)
    return stages


def _gpool_jax(jnp: Any, fm: Any, cx: Any, cy: Any, sigma: float) -> Any:
    fh, fw = fm.shape[1], fm.shape[2]
    fy = (jnp.arange(fh, dtype=jnp.float32) + 0.5) / float(fh)
    fx = (jnp.arange(fw, dtype=jnp.float32) + 0.5) / float(fw)
    d2 = (fx[None, None, :, None] - cx) ** 2 + (fy[None, :, None, None] - cy) ** 2
    wt = jnp.exp(-d2 / (2.0 * sigma * sigma))
    wt = wt / jnp.maximum(jnp.sum(wt, axis=(1, 2), keepdims=True), 1e-8)
    return jnp.sum(fm * wt, axis=(1, 2))


def _prep_spatial_inputs_jax(jnp: Any, img: Any, cond: Any, edge_grad_lap_fn: Any) -> tuple[Any, ...]:
    zf = img.astype(jnp.float32) / 255.0 if img.dtype == jnp.uint8 else img.astype(jnp.float32)
    bsz, hi, wi, _ = zf.shape
    ctx_raw, roi_raw = zf[..., :4], zf[..., 4:8]
    y01 = (jnp.arange(hi, dtype=jnp.float32) + 0.5) / float(hi)
    x01 = (jnp.arange(wi, dtype=jnp.float32) + 0.5) / float(wi)
    yy = jnp.broadcast_to((2.0 * y01 - 1.0)[None, :, None, None], (bsz, hi, wi, 1))
    xx = jnp.broadcast_to((2.0 * x01 - 1.0)[None, None, :, None], (bsz, hi, wi, 1))
    rx, ry = cond[:, 0][:, None, None, None], cond[:, 1][:, None, None, None]
    dx = jnp.broadcast_to(x01[None, None, :, None], (bsz, hi, wi, 1)) - rx
    dy = jnp.broadcast_to(y01[None, :, None, None], (bsz, hi, wi, 1)) - ry
    rg = jnp.exp(-(dx * dx + dy * dy) / (2.0 * 0.12 * 0.12))
    cg2, cl2 = edge_grad_lap_fn(jnp, ctx_raw[..., :1])
    z_ctx = jnp.concatenate(
        [ctx_raw - 0.5, jnp.log(cg2 + 1e-6) / 6.0, jnp.log(cl2 + 1e-6) / 6.0, xx, yy, dx, dy, rg],
        axis=-1,
    )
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
    z_roi = jnp.concatenate(
        [roi_raw - 0.5, jnp.log(rg2 + 1e-6) / 6.0, jnp.log(rl2 + 1e-6) / 6.0, rdx, rdy, rrg],
        axis=-1,
    )
    return z_ctx, z_roi, x01, y01, rx, ry, rcx, rcy


def forward_cross_zone_encoder_jax(
    jax: Any, jnp: Any, lax: Any, img: Any, cond: Any, c0: int,
    *, wb_fn: Any, pw_fn: Any, dw2d_fn: Any, edge_grad_lap_fn: Any,
) -> Any:
    """Pure-JAX ``cross_zone_rel`` encoder (outer ROI, inner anchors, and bridge)."""
    z_ctx, z_roi, x01, y01, rx, ry, rcx, rcy = _prep_spatial_inputs_jax(
        jnp, img, cond, edge_grad_lap_fn,
    )
    bsz, hi, wi, _ = z_ctx.shape
    a0x, a0y = cond[:, 8][:, None, None, None], cond[:, 9][:, None, None, None]
    dax = jnp.broadcast_to(x01[None, None, :, None], (bsz, hi, wi, 1)) - a0x
    day = jnp.broadcast_to(y01[None, :, None, None], (bsz, hi, wi, 1)) - a0y
    rg_sum = jnp.zeros((bsz, hi, wi, 1), dtype=jnp.float32)
    for m in range(NUM_INNER_ANCHORS):
        amx = cond[:, 8 + 2 * m][:, None, None, None]
        amy = cond[:, 9 + 2 * m][:, None, None, None]
        d2 = (x01[None, None, :, None] - amx) ** 2 + (y01[None, :, None, None] - amy) ** 2
        rg_sum = rg_sum + jnp.exp(-d2 / (2.0 * 0.08 * 0.08))
    z_ctx = jnp.concatenate([z_ctx, dax, day, jnp.clip(rg_sum, 0.0, 2.0)], axis=-1)

    # Map A0 into the 64x48 crop of the 192x128 live-view (3x width, 128/48 height).
    ra0x = jnp.clip(rcx + (a0x - rx) * (192.0 / 64.0), 0.0, 1.0)
    ra0y = jnp.clip(rcy + (a0y - ry) * (128.0 / 48.0), 0.0, 1.0)
    rd2 = (x01[None, None, :, None] - ra0x) ** 2 + (y01[None, :, None, None] - ra0y) ** 2
    z_roi = jnp.concatenate([z_roi, jnp.exp(-rd2 / (2.0 * 0.16 * 0.16))], axis=-1)

    cs = _run_dw_branch_stages_jax(jax, jnp, lax, "ctx", z_ctx, (c0, 2 * c0, 4 * c0), cond, wb_fn, pw_fn, dw2d_fn)
    rs = _run_dw_branch_stages_jax(jax, jnp, lax, "roi", z_roi, (c0, 2 * c0, 2 * c0), cond, wb_fn, pw_fn, dw2d_fn)
    mx, my = 0.5 * (rx + a0x), 0.5 * (ry + a0y)

    c1_m = jnp.mean(cs[1], axis=(1, 2))
    c1_o = _gpool_jax(jnp, cs[1], rx, ry, 0.12)
    c1_a = _gpool_jax(jnp, cs[1], a0x, a0y, 0.12)
    c1_b = _gpool_jax(jnp, cs[1], mx, my, 0.10)
    c2_m = jnp.mean(cs[2], axis=(1, 2))
    c2_o = _gpool_jax(jnp, cs[2], rx, ry, 0.16)
    c2_a = _gpool_jax(jnp, cs[2], a0x, a0y, 0.16)

    r1_m = jnp.mean(rs[1], axis=(1, 2))
    r1_o = _gpool_jax(jnp, rs[1], rcx, rcy, 0.18)
    r1_a = _gpool_jax(jnp, rs[1], ra0x, ra0y, 0.18)
    r2_m = jnp.mean(rs[2], axis=(1, 2))
    r2_o = _gpool_jax(jnp, rs[2], rcx, rcy, 0.22)

    cat = jnp.concatenate(
        [c1_m, c1_o, c1_o - c1_a, c1_b, c2_m, c2_o, c2_o - c2_a, r1_o, r1_o - r1_m, r1_o - r1_a, r2_o, r2_m],
        axis=-1,
    )
    fuw, fub = wb_fn("enc_fuse")
    return jax.nn.relu(cat @ fuw.T + fub)


def _grid_pool_4x4_jax(jnp: Any, fm: Any, rcx: Any, rcy: Any, sigma: float) -> Any:
    """Sample 16 sub-tile centers of the 32x32 focus box inside the 64x48 ROI crop."""
    bsz, fh, fw, _ = fm.shape
    offs = (jnp.arange(4, dtype=jnp.float32) - 1.5) * 0.25  # [-0.375, -0.125, 0.125, 0.375]
    # 32x32 px occupies 32/64 = 0.50 of crop width and 32/48 = 0.6667 of crop height.
    tx = jnp.clip(rcx[:, 0, 0, 0][:, None] + offs[None, :] * (32.0 / 64.0), 0.0, 1.0)
    ty = jnp.clip(rcy[:, 0, 0, 0][:, None] + offs[None, :] * (32.0 / 48.0), 0.0, 1.0)
    fx = (jnp.arange(fw, dtype=jnp.float32) + 0.5) / float(fw)
    fy = (jnp.arange(fh, dtype=jnp.float32) + 0.5) / float(fh)
    wx = jnp.exp(-((fx[None, None, :] - tx[:, :, None]) ** 2) / (2.0 * sigma * sigma))
    wy = jnp.exp(-((fy[None, None, :] - ty[:, :, None]) ** 2) / (2.0 * sigma * sigma))
    wx = wx / jnp.maximum(jnp.sum(wx, axis=-1, keepdims=True), 1e-8)
    wy = wy / jnp.maximum(jnp.sum(wy, axis=-1, keepdims=True), 1e-8)
    # Separable 1D pooling: (B, 4, H) x (B, H, W, C) -> (B, 4, W, C) -> (B, 4, 4, C).
    py = jnp.einsum("byh,bhwc->bywc", wy, fm)
    px = jnp.einsum("bxw,bywc->byxc", wx, py)
    return px.reshape(bsz, SEM_TARGET_TILES, fm.shape[-1])


def forward_sem_target_encoder_jax(
    jax: Any, jnp: Any, lax: Any, img: Any, cond: Any, c0: int,
    *, wb_fn: Any, pw_fn: Any, dw2d_fn: Any, edge_grad_lap_fn: Any,
) -> Any:
    """Pure-JAX ``sem_target_2d`` encoder preserving 4x4 sub-tile spatial identity."""
    z_ctx, z_roi, _, _, rx, ry, rcx, rcy = _prep_spatial_inputs_jax(
        jnp, img, cond, edge_grad_lap_fn,
    )
    bsz = z_ctx.shape[0]
    cs = _run_dw_branch_stages_jax(jax, jnp, lax, "ctx", z_ctx, (c0, 2 * c0, 4 * c0), cond, wb_fn, pw_fn, dw2d_fn)
    rs = _run_dw_branch_stages_jax(jax, jnp, lax, "roi", z_roi, (c0, 2 * c0, 2 * c0), cond, wb_fn, pw_fn, dw2d_fn)
    c1_m, c1_p = jnp.mean(cs[1], axis=(1, 2)), _gpool_jax(jnp, cs[1], rx, ry, 0.16)
    c2_m, c2_p = jnp.mean(cs[2], axis=(1, 2)), _gpool_jax(jnp, cs[2], rx, ry, 0.16)
    r1_m, r1_p = jnp.mean(rs[1], axis=(1, 2)), _gpool_jax(jnp, rs[1], rcx, rcy, 0.22)
    r2_m, r2_p = jnp.mean(rs[2], axis=(1, 2)), _gpool_jax(jnp, rs[2], rcx, rcy, 0.22)

    t0 = _grid_pool_4x4_jax(jnp, rs[0], rcx, rcy, 0.08)
    t1 = _grid_pool_4x4_jax(jnp, rs[1], rcx, rcy, 0.12)
    tw, tb = wb_fn("enc_tile_proj")
    tp = jax.nn.relu(jnp.concatenate([t0, t1], axis=-1) @ tw.T + tb).reshape(bsz, -1)

    cat = jnp.concatenate([c1_m, c1_p, c2_m, c2_p, r1_p, r1_p - r1_m, r2_p, r2_m, tp], axis=-1)
    fuw, fub = wb_fn("enc_fuse")
    return jax.nn.relu(cat @ fuw.T + fub)


def estimate_sem_a7_strict_cost(
    profile: Any,
    dims: Mapping[str, Any],
    *,
    quant_mode: str = "int8",
    feature_cycles_override: int | None = None,
) -> dict[str, Any]:
    """Exact layer-by-layer ``a7_strict_64b`` billing for ``cross_zone_rel`` / ``sem_target_2d``."""
    import af_common as ac
    import af_gate4 as ag4

    cm = ag4._ceil_mcyc  # noqa: SLF001
    kind = str(dims["kind"])
    fmode = str(dims.get("feature_mode", ac.FeatureMode.SPATIAL2D.value))
    hi, wi, _ = (int(v) for v in dims["spatial_shape"])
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
    pw_rate = ag4.MCYC_PW_I4 if ac.bits_for_layer("enc_stem", qm) == 4 else ag4.MCYC_PW_I8

    enc_shapes, enc_out, _, _ = ac.physics_res_encoder_spec(kind, (hi, wi, 8), c0, cond_dim, feature_mode=fmode)
    if kind == "cross_zone_rel":
        branches = ((14, (c0, 2 * c0, 4 * c0), (0, 3, 2)), (10, (c0, 2 * c0, 2 * c0), (0, 2, 1)))
        raw_pool = 30 * c0
        feat_cyc = FEAT_CYC_CROSS_ZONE
        extra_head_nonmac = (NUM_INNER_ANCHORS + 2) * ag4.CYC_SOFTMAX_EXPERT
    elif kind == "sem_target_2d":
        ct = _sem_tile_c(c0)
        branches = ((11, (c0, 2 * c0, 4 * c0), (0, 1, 1)), (9, (c0, 2 * c0, 2 * c0), (0, 1, 1)))
        raw_pool = 20 * c0 + SEM_TARGET_TILES * ct
        feat_cyc = FEAT_CYC_SEM_TARGET
        extra_head_nonmac = SEM_TARGET_TILES * SEM_TARGET_CLASSES * ag4.CYC_SOFTMAX_EXPERT
    else:
        raise ValueError(f"unsupported sem kind {kind!r}")

    enc_mac_cyc = 0
    enc_nonmac = 2 * hi * wi * ag4.CYC_SCENE_STEM_PREP_PX
    if kind == "cross_zone_rel":
        # 4 inner-anchor Gaussian markers on ctx + 1 on roi.
        enc_nonmac += (NUM_INNER_ANCHORS + 1) * hi * wi * 8
    peak_act_elems = 0
    for ci, chs, npools in branches:
        hc, wc = (hi + 3) // 4, (wi + 3) // 4
        enc_mac_cyc += cm(hc * wc * chs[0] * 16 * ci, pw_rate)
        peak_act_elems = max(peak_act_elems, hi * wi * ci + hc * wc * chs[0])
        for si, co in enumerate(chs):
            if si > 0:
                pc = chs[si - 1]
                hc, wc = (hc + 1) // 2, (wc + 1) // 2
                hw = hc * wc
                enc_mac_cyc += cm(hw * pc * 4, ag4.MCYC_DW_S2) + cm(hw * co * pc, pw_rate)
            hw = hc * wc
            k2, kr = (9, ag4.MCYC_DW3_S1) if si == 2 else (25, ag4.MCYC_DW5_S1)
            mid = 2 * co
            enc_mac_cyc += cm(hw * co * k2, kr) + cm(hw * 2 * co * mid, pw_rate) + cm(2 * co * cond_dim, ag4.MCYC_GEMV)
            enc_nonmac += hw * (co * ag4.CYC_LAYERNORM_ELEM + mid * ag4.CYC_RELU_ELEM + co * ag4.CYC_FILM_ELEM)
            if npools[si] > 0:
                enc_nonmac += npools[si] * hw * ag4.CYC_ROI_WEIGHT_PX + (npools[si] + 1) * hw * co * ag4.CYC_POOL_ELEM
            peak_act_elems = max(peak_act_elems, hw * (2 * co + mid))
    if kind == "sem_target_2d":
        ct = _sem_tile_c(c0)
        h0, w0 = (hi + 3) // 4, (wi + 3) // 4
        h1, w1 = (h0 + 1) // 2, (w0 + 1) // 2
        # Separable 4x4 pooling on roi s0 (c0) and s1 (2*c0) + enc_tile_proj.
        enc_nonmac += (4 * (h0 * w0 + 4 * w0) * c0 + 4 * (h1 * w1 + 4 * w1) * 2 * c0) * ag4.CYC_POOL_ELEM
        enc_nonmac += 4 * (h0 + w0 + h1 + w1) * ag4.CYC_ROI_WEIGHT_PX
        enc_mac_cyc += cm(SEM_TARGET_TILES * ct * 3 * c0, ag4.MCYC_GEMV)
        enc_nonmac += SEM_TARGET_TILES * ct * ag4.CYC_RELU_ELEM
        peak_act_elems += SEM_TARGET_TILES * (3 * c0 + ct)

    enc_mac_cyc += cm(enc_out * raw_pool, ag4.MCYC_GEMV)
    enc_nonmac += enc_out * ag4.CYC_RELU_ELEM
    peak_act_elems += raw_pool + enc_out
    if feature_cycles_override is not None:
        if feature_cycles_override < 0:
            raise ValueError("feature_cycles_override must be >= 0")
        feat_cyc = int(feature_cycles_override)

    return _finalize_a7_cost(
        profile, qm, enc_shapes, enc_out, enc_mac_cyc, enc_nonmac, peak_act_elems,
        feat_cyc, in_dim, h, d_ff, head_rows, k_exp, top_k, int(dims["active_macs"]),
        extra_head_nonmac,
    )


def estimate_tabular_a7_strict_cost(
    profile: Any, *, in_dim: int, hidden: int, d_ff: int, out_dim: int, quant_mode: str = "int8",
) -> dict[str, Any]:
    """Exact ``a7_strict_64b`` billing for the tabular-only ``H4`` MLP baseline."""
    import af_common as ac
    import af_gate4 as ag4

    qm = ac.QuantMode(quant_mode)
    head_rows = out_dim + 1
    act_macs = hidden * in_dim + 2 * hidden * d_ff + head_rows * hidden
    return _finalize_a7_cost(
        profile, qm, {}, 0, 0, 0, 0, FEAT_CYC_SEM_TABULAR,
        in_dim, hidden, d_ff, head_rows, 1, 1, act_macs,
        SEM_TARGET_TILES * SEM_TARGET_CLASSES * ag4.CYC_SOFTMAX_EXPERT,
    )


def _finalize_a7_cost(
    profile: Any, qm: Any, enc_shapes: Mapping[str, tuple[int, int]], enc_out: int,
    enc_mac_cyc: int, enc_nonmac: int, peak_act_elems: int, feat_cyc: int,
    in_dim: int, h: int, d_ff: int, head_rows: int, k_exp: int, top_k: int,
    act_macs: int, extra_head_nonmac: int,
) -> dict[str, Any]:
    import af_common as ac
    import af_gate4 as ag4

    cm = ag4._ceil_mcyc  # noqa: SLF001
    trunk_in = in_dim + enc_out
    trunk_mac_cyc = (
        cm(h * trunk_in, ag4.MCYC_GEMV)
        + cm((k_exp * h) if k_exp > 1 else 0, ag4.MCYC_GEMV)
        + cm(top_k * 2 * h * d_ff, ag4.MCYC_GEMV)
        + cm(head_rows * h, ag4.MCYC_GEMV)
    )
    trunk_nonmac = (
        in_dim * ag4.CYC_FEAT_NORM_ELEM
        + h * ag4.CYC_RELU_ELEM
        + top_k * (d_ff + h) * ag4.CYC_RELU_ELEM
        + (k_exp * ag4.CYC_SOFTMAX_EXPERT if k_exp > 1 else 0)
        + ag4.CYC_HEAD_EPILOGUE
        + extra_head_nonmac
    )
    a7_mac_cyc = enc_mac_cyc + trunk_mac_cyc
    nonmac_cyc = enc_nonmac + trunk_nonmac
    a7_total_cyc = feat_cyc + a7_mac_cyc + nonmac_cyc
    isa_key = str(profile.compute.isa).strip().lower()
    isa_pm = ag4.ISA_MAC_SCALE_PERMILLE.get(isa_key, 4_000)
    tgt_total_cyc = feat_cyc + cm(a7_mac_cyc, isa_pm) + nonmac_cyc
    clk_mhz = max(1.0, float(profile.compute.clock_mhz))
    pwr_mw = max(0.0, float(profile.compute.active_power_mw))
    lat_ms = tgt_total_cyc / (clk_mhz * 1e3)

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
        w_bytes += ac.align_up8(nw if bits == 8 else (nw + 1) // 2)
        sb_bytes += ac.align_up8(rows * 4) + ac.align_up8(rows * 4)
    trunk_act_elems = in_dim + enc_out + 2 * h + d_ff + k_exp + head_rows
    peak_act_sram_bytes = ac.align_up8((peak_act_elems + trunk_act_elems) * 4)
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
        "a7_800mhz_latency_ms": a7_total_cyc / 800_000.0,
        "flat_ref_800mhz_latency_ms": (act_macs * ag4.FLAT_REF_CYC_PER_MAC_A7 + feat_cyc) / 800_000.0,
        "weight_bytes": w_bytes,
        "scale_bias_bytes": sb_bytes,
        "peak_act_sram_bytes": peak_act_sram_bytes,
        "total_ram_bytes": w_bytes + sb_bytes + peak_act_sram_bytes,
        "energy_mj": pwr_mw * lat_ms * 1e-3,
        "energy_mwh": pwr_mw * lat_ms / ag4.MW_MS_PER_MWH,
        "vd_slip_60hz_ms": ag4._vd_slip_ms(lat_ms, 1000.0 / 60.0),  # noqa: SLF001
        "vd_slip_200hz_ms": ag4._vd_slip_ms(lat_ms, 5.0),  # noqa: SLF001
    }


# ---------------------------------------------------------------------------
# 4. cross_zone_rel: causal features, zero-ML plane transfer, fusion & metrics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ZeroMlCrossZoneParams:
    """Scalar bandwidths for the zero-ML color/edge/plane cross-zone heuristic."""

    s_color: float = 0.14
    s_edge: float = 0.16
    s_blur: float = 1.50
    s_dist: float = 0.22
    ridge: float = 0.02
    max_slope_um: float = 2_500.0
    conf_pow: float = 1.5
    gate_gain: float = 1.2
    gate_bias: float = -0.3
    use_plane: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "s_color": self.s_color,
            "s_edge": self.s_edge,
            "s_blur": self.s_blur,
            "s_dist": self.s_dist,
            "ridge": self.ridge,
            "max_slope_um": self.max_slope_um,
            "conf_pow": self.conf_pow,
            "gate_gain": self.gate_gain,
            "gate_bias": self.gate_bias,
            "use_plane": self.use_plane,
        }


def zero_ml_cross_zone_predict_np(
    np: Any,
    anc_shift_um: Any,
    anc_sig_um: Any,
    anc_valid: Any,
    anc_conf: Any,
    anc_pkr: Any,
    anc_at_bnd: Any,
    anc_cues: Any,
    park_mu_um: Any,
    park_sig_um: Any,
    params: ZeroMlCrossZoneParams | None = None,
) -> dict[str, Any]:
    """Vectorized zero-ML color/edge/blur/2D-plane cross-zone phase transfer.

    ``anc_cues`` has shape ``(N, 4, 8)``:
    ``[dx, dy, dist, d_ycc, d_blur, edge_max, edge_mean, d_grad]`` where
    ``(dx, dy) = (outer - anchor)`` in normalized frame coordinates.
    In thin-lens optics ``z_ext = f^2 / (d - f)`` is proportional to inverse
    depth, so a 3D planar surface is linear in ``(x, y)`` in ``z_ext`` / defocus.
    """
    p = params if params is not None else ZeroMlCrossZoneParams()
    z = np.asarray(anc_shift_um, dtype=np.float64)
    sig = np.maximum(np.asarray(anc_sig_um, dtype=np.float64), 1.0)
    val = (np.asarray(anc_valid, dtype=np.float64) > 0.5).astype(np.float64)
    conf = np.clip(np.asarray(anc_conf, dtype=np.float64), 0.0, 1.0)
    pkr = np.clip(np.asarray(anc_pkr, dtype=np.float64), 0.0, 1.0)
    bnd = (np.asarray(anc_at_bnd, dtype=np.float64) > 0.5).astype(np.float64)
    cues = np.asarray(anc_cues, dtype=np.float64)
    pmu = np.asarray(park_mu_um, dtype=np.float64)
    psig = np.maximum(np.asarray(park_sig_um, dtype=np.float64), 1.0)

    dx, dy, dist = cues[:, :, 0], cues[:, :, 1], cues[:, :, 2]
    d_ycc, d_blur, edge_max = cues[:, :, 3], cues[:, :, 4], cues[:, :, 5]

    aff_vis = (
        np.exp(-0.5 * (d_ycc / max(p.s_color, 1e-3)) ** 2)
        * np.exp(-0.5 * (edge_max / max(p.s_edge, 1e-3)) ** 2)
        * np.exp(-0.5 * (d_blur / max(p.s_blur, 1e-3)) ** 2)
        * np.exp(-0.5 * (dist / max(p.s_dist, 1e-3)) ** 2)
    )
    # Downweight saturated/boundary and low-PKR aliased phase peaks.
    rel_ph = val * (conf ** p.conf_pow) * (0.25 + 0.75 * pkr) * (1.0 - 0.85 * bnd)
    prec = 1.0 / (sig * sig + 25.0 * 25.0)
    w_raw = aff_vis * rel_ph * prec
    w_sum = np.sum(w_raw, axis=1)
    has_w = w_sum > 1e-12
    wn = np.where(has_w[:, None], w_raw / np.maximum(w_sum[:, None], 1e-12), 0.0)

    z_copy = np.where(has_w, np.sum(wn * z, axis=1), pmu)
    sig_copy = np.where(has_w, np.sqrt(np.sum(wn * sig * sig, axis=1)), psig)
    z_var = np.sum(wn * (z - z_copy[:, None]) ** 2, axis=1)
    z_spread = np.sqrt(np.maximum(z_var, 0.0))

    # Weighted 2D ridge plane centered at weighted anchor centroid (ux, uy = anchor - outer = -dx, -dy).
    ux, uy = -dx, -dy
    ux_m = np.sum(wn * ux, axis=1)
    uy_m = np.sum(wn * uy, axis=1)
    cx = ux - ux_m[:, None]
    cy = uy - uy_m[:, None]
    cz = z - z_copy[:, None]
    sxx = np.sum(wn * cx * cx, axis=1) + p.ridge
    syy = np.sum(wn * cy * cy, axis=1) + p.ridge
    sxy = np.sum(wn * cx * cy, axis=1)
    sxz = np.sum(wn * cx * cz, axis=1)
    syz = np.sum(wn * cy * cz, axis=1)
    det = np.maximum(sxx * syy - sxy * sxy, 1e-12)
    bx = np.clip((syy * sxz - sxy * syz) / det, -p.max_slope_um, p.max_slope_um)
    by = np.clip((sxx * syz - sxy * sxz) / det, -p.max_slope_um, p.max_slope_um)
    n_val = np.sum(val * (conf >= 0.08) * (1.0 - bnd), axis=1)
    use_sl = has_w & (n_val >= 2.0)
    bx = np.where(use_sl, bx, 0.0)
    by = np.where(use_sl, by, 0.0)
    # Extrapolate to outer ROI at (ux, uy) = (0, 0).
    dz_plane = np.clip(-bx * ux_m - by * uy_m, -600.0, 600.0)
    z_plane = np.where(has_w, z_copy + dz_plane, pmu)
    resid = np.sqrt(np.maximum(np.sum(wn * (cz - bx[:, None] * cx - by[:, None] * cy) ** 2, axis=1), 0.0))

    z_xfer = z_plane if p.use_plane else z_copy
    best_vis = np.sum(wn * aff_vis, axis=1)
    best_rel = np.sum(wn * rel_ph, axis=1)
    p_same = np.clip(best_vis, 0.0, 1.0)
    score = p.gate_gain * (best_vis * best_rel) + p.gate_bias
    g_sig = 1.0 / (1.0 + np.exp(-np.clip(4.0 * score, -30.0, 30.0)))
    sig_xfer = np.sqrt(sig_copy * sig_copy + resid * resid + (1.0 - best_vis) ** 2 * 180.0 ** 2 + 20.0 ** 2)
    prec_gate = (psig * psig) / np.maximum(psig * psig + sig_xfer * sig_xfer, 1e-6)
    gate = np.where(has_w, np.clip(g_sig * prec_gate, 0.0, 1.0), 0.0)
    mu_f = gate * z_xfer + (1.0 - gate) * pmu
    sig_f = np.sqrt(
        np.maximum(
            gate * sig_xfer ** 2 + (1.0 - gate) * psig ** 2 + gate * (1.0 - gate) * (z_xfer - pmu) ** 2,
            1.0,
        )
    )
    return {
        "mu_um": mu_f.astype(np.float32),
        "sig_um": sig_f.astype(np.float32),
        "z_copy_um": z_copy.astype(np.float32),
        "z_plane_um": z_plane.astype(np.float32),
        "slope_x": bx.astype(np.float32),
        "slope_y": by.astype(np.float32),
        "resid_um": resid.astype(np.float32),
        "z_spread_um": z_spread.astype(np.float32),
        "p_same": p_same.astype(np.float32),
        "gate": gate.astype(np.float32),
    }


def fit_zero_ml_cross_zone_np(
    np: Any,
    buf: Mapping[str, Any],
    y_um: Any,
    *,
    use_plane: bool,
    fit_split: str = "val_sel",
) -> ZeroMlCrossZoneParams:
    """Saturate zero-ML cross-zone bandwidths strictly on ``train``/``val_sel``."""
    import af_gate4 as ag4

    ag4._assert_fit_split_allowed(fit_split, allow_val_sel=True)  # noqa: SLF001
    y = np.asarray(y_um, dtype=np.float64)
    cur = ZeroMlCrossZoneParams(use_plane=use_plane)

    def _mae(pr: ZeroMlCrossZoneParams) -> float:
        out = zero_ml_cross_zone_predict_np(
            np, buf["anc_shift_um"], buf["anc_sig_um"], buf["anc_valid"],
            buf["anc_conf"], buf["anc_pkr"], buf["anc_at_bnd"], buf["anc_cues"],
            buf["park_mu_um"], buf["park_sig_um"], pr,
        )
        return float(np.mean(np.abs(out["mu_um"].astype(np.float64) - y)))

    best_m = _mae(cur)
    grids: list[tuple[str, tuple[float, ...]]] = [
        ("s_color", (0.06, 0.10, 0.14, 0.22, 0.35, 0.80, 2.0)),
        ("s_edge", (0.06, 0.10, 0.16, 0.28, 0.50, 1.5)),
        ("s_blur", (0.6, 1.0, 1.5, 2.5, 6.0)),
        ("s_dist", (0.10, 0.16, 0.22, 0.35, 0.80)),
        ("conf_pow", (0.5, 1.0, 1.5, 2.5)),
        ("gate_gain", (0.5, 1.0, 1.5, 2.5, 4.0, 8.0)),
        ("gate_bias", (-0.8, -0.5, -0.3, -0.1, 0.0, 0.2, 0.5, 1.0)),
    ]
    if use_plane:
        grids.append(("ridge", (0.002, 0.005, 0.01, 0.02, 0.05, 0.15, 0.5)))
        grids.append(("max_slope_um", (800.0, 1500.0, 2500.0, 4000.0)))
    for _ in range(2):
        for field_name, vals in grids:
            d = cur.to_dict()
            for v in vals:
                d[field_name] = v
                cand = ZeroMlCrossZoneParams(**d)
                m = _mae(cand)
                if m + 1e-6 < best_m:
                    best_m = m
                    cur = cand
    return cur


def extract_cross_zone_features_np(
    ycc_hi: Any,
    ycc_lo: Any,
    scalar: Any,
    obs_anchors: Any,
    raw_meta: Mapping[str, Any],
    *,
    profile: Any,
    pdaf_box: Sequence[float],
    defocus_scale_um: float,
    anchor_mode: str = "expected_travel",
    include_spatial: bool = True,
    np: Any = None,
) -> dict[str, Any]:
    """Strictly ``obs``-only feature extractor for ``cross_zone_rel`` (zero GT arg)."""
    import af_common as ac
    import af_gate4 as ag4

    if np is None:
        import numpy as np  # type: ignore[no-redef]
    sc = np.nan_to_num(np.asarray(scalar, dtype=np.float32)[:, :12], nan=0.0, posinf=0.0, neginf=0.0)
    ox = np.clip(sc[:, 8], 0.0, 1.0)
    oy = np.clip(sc[:, 9], 0.0, 1.0)
    oa = np.asarray(obs_anchors, dtype=np.float32)
    validate_inner_anchors_obs_np(np, ox, oy, oa, pdaf_box)

    base = ag4.extract_scenenet_spatial2d_batch(
        {"ycc_192x128": ycc_hi, "ycc_128x96": ycc_lo, "scalar": sc},
        None,
        raw_meta,
        profile=profile,
        defocus_scale_um=defocus_scale_um,
        include_spatial=include_spatial,
        anchor_mode=anchor_mode,
        np=np,
    )
    if base is None:
        raise ValueError("empty batch in extract_cross_zone_features_np")

    yh = np.asarray(ycc_hi, dtype=np.float32) / 255.0  # (N, 3, H, W)
    n, _, hh, hw = yh.shape
    yy = yh[:, 0]
    _, _, g2, l1 = ac._edge_grad_lap_sq_np(np, yy)  # noqa: SLF001
    gmag = np.sqrt(np.maximum(g2, 0.0))
    yy2 = yy.reshape(n, hh // 2, 2, hw // 2, 2).mean(axis=(2, 4))
    _, _, _, l2 = ac._edge_grad_lap_sq_np(np, yy2)  # noqa: SLF001
    l2_up = np.repeat(np.repeat(l2, 2, axis=1), 2, axis=2)
    br = np.log(l1 + 1e-6) - np.log(l2_up + 1e-6)
    lg = np.log(g2 + 1e-6)

    def _patch_stats(nx_a: Any, ny_a: Any) -> tuple[Any, Any, Any, Any]:
        cx = np.clip(np.rint(nx_a * (hw - 1)).astype(np.int32), 4, hw - 5)
        cy = np.clip(np.rint(ny_a * (hh - 1)).astype(np.int32), 4, hh - 5)
        mean_c = np.empty((n, 3), dtype=np.float32)
        ystd = np.empty((n,), dtype=np.float32)
        g_m = np.empty((n,), dtype=np.float32)
        b_m = np.empty((n,), dtype=np.float32)
        for i in range(n):
            xi, yi = int(cx[i]), int(cy[i])
            pc = yh[i, :, yi - 4 : yi + 5, xi - 4 : xi + 5]
            mean_c[i] = pc.mean(axis=(1, 2))
            ystd[i] = pc[0].std()
            g_m[i] = lg[i, yi - 4 : yi + 5, xi - 4 : xi + 5].mean()
            b_m[i] = br[i, yi - 4 : yi + 5, xi - 4 : xi + 5].mean()
        return mean_c, ystd, g_m, b_m

    o_c, o_s, o_g, o_b = _patch_stats(ox, oy)
    ts = np.linspace(0.08, 0.92, 12, dtype=np.float32)[None, :]
    row_i = np.arange(n, dtype=np.int32)[:, None]

    ax = oa[:, :, 0]
    ay = oa[:, :, 1]
    val = (oa[:, :, 2] > 0.5).astype(np.float32)
    shift = np.where(val > 0.5, oa[:, :, 3], 0.0).astype(np.float32)
    sig = np.where(val > 0.5, np.clip(oa[:, :, 4], 1.0, 2_000.0), 2_000.0).astype(np.float32)
    conf = np.where(val > 0.5, np.clip(oa[:, :, 5], 0.0, 1.0), 0.0).astype(np.float32)
    pkr = np.where(val > 0.5, np.clip(oa[:, :, 6], 0.0, 1.0), 0.0).astype(np.float32)
    ctr = np.where(val > 0.5, 0.5 * (np.maximum(oa[:, :, 7], 0.0) + np.maximum(oa[:, :, 8], 0.0)), 0.0)
    clip_f = np.where(val > 0.5, np.clip(oa[:, :, 9], 0.0, 1.0), 0.0).astype(np.float32)
    at_bnd = np.where(val > 0.5, (oa[:, :, 10] > 0.5).astype(np.float32), 0.0).astype(np.float32)
    bzncc = np.where(val > 0.5, np.clip(oa[:, :, 11], -1.0, 1.0), 0.0).astype(np.float32)

    nom_opt = base["nom_opt_um"]
    cues = np.empty((n, NUM_INNER_ANCHORS, CROSS_ZONE_CUES_COLS), dtype=np.float32)
    per_anc: list[Any] = []
    for m in range(NUM_INNER_ANCHORS):
        amx, amy = ax[:, m], ay[:, m]
        a_c, a_s, a_g, a_b = _patch_stats(amx, amy)
        dx = ox - amx
        dy = oy - amy
        dist = np.hypot(dx, dy)
        dc = o_c - a_c
        d_ycc = np.sqrt(dc[:, 0] ** 2 + 2.0 * (dc[:, 1] ** 2 + dc[:, 2] ** 2))
        d_std = o_s - a_s
        d_gr = (o_g - a_g) / 4.0
        d_br = o_b - a_b
        sx = np.clip(np.rint((ox[:, None] * (1.0 - ts) + amx[:, None] * ts) * (hw - 1)).astype(np.int32), 0, hw - 1)
        sy = np.clip(np.rint((oy[:, None] * (1.0 - ts) + amy[:, None] * ts) * (hh - 1)).astype(np.int32), 0, hh - 1)
        prof_g = gmag[row_i, sy, sx]
        e_max = prof_g.max(axis=1)
        e_mean = prof_g.mean(axis=1)
        e_p90 = np.percentile(prof_g, 90.0, axis=1).astype(np.float32)
        cues[:, m, :] = np.stack([dx, dy, dist, d_ycc, np.abs(d_br), e_max, e_mean, np.abs(d_gr)], axis=1)
        z_ext_n = np.where(val[:, m] > 0.5, np.clip((nom_opt + shift[:, m]) / defocus_scale_um, -5.0, 25.0), 0.0)
        sh_n = np.clip(shift[:, m] / defocus_scale_um, -10.0, 10.0)
        per_anc.append(np.stack([
            dx, dy, dist,
            dc[:, 0], dc[:, 1], dc[:, 2], d_ycc,
            d_std, d_gr, d_br / 4.0,
            e_max, e_mean, e_p90,
            val[:, m], z_ext_n, sh_n,
            np.log1p(sig[:, m]) / 6.0, conf[:, m], pkr[:, m],
            np.log1p(ctr[:, m]) / 5.0, clip_f[:, m], at_bnd[:, m], bzncc[:, m],
        ], axis=1))

    park_mu = base["anchor_mu_um"]
    park_sig = base["anchor_sig_um"]
    zml = zero_ml_cross_zone_predict_np(
        np, shift, sig, val, conf, pkr, at_bnd, cues, park_mu, park_sig,
    )
    zml_feat = np.stack([
        np.clip(zml["z_copy_um"] / defocus_scale_um, -15.0, 15.0),
        np.clip(zml["z_plane_um"] / defocus_scale_um, -15.0, 15.0),
        np.clip(zml["slope_x"] / 1000.0, -5.0, 5.0),
        np.clip(zml["slope_y"] / 1000.0, -5.0, 5.0),
        np.log1p(np.maximum(zml["resid_um"], 0.0)) / 6.0,
        zml["p_same"],
        val.sum(axis=1) / float(NUM_INNER_ANCHORS),
        conf.max(axis=1),
        np.log1p(np.maximum(zml["z_spread_um"], 0.0)) / 6.0,
        np.clip(zml["mu_um"] / defocus_scale_um, -15.0, 15.0),
    ], axis=1).astype(np.float32)

    x_cz = np.nan_to_num(np.concatenate([base["x"], *per_anc, zml_feat], axis=1), nan=0.0, posinf=0.0, neginf=0.0)
    anc_xy = np.stack([ax, ay], axis=-1).reshape(n, 2 * NUM_INNER_ANCHORS).astype(np.float32)
    cond_cz = np.concatenate([base["cond"], anc_xy], axis=1).astype(np.float32)
    out: dict[str, Any] = {
        "x": x_cz.astype(np.float32),
        "x_abs_dim": int(base["x"].shape[1]),
        "cond": cond_cz,
        "park_mu_um": park_mu.astype(np.float32),
        "park_sig_um": park_sig.astype(np.float32),
        "nom_opt_um": nom_opt.astype(np.float32),
        "cmd_um": base["cmd_um"].astype(np.float32),
        "ev": base["ev"].astype(np.float32),
        "shoot_f": base["shoot_f"].astype(np.float32),
        "fl_mm": base["fl_mm"].astype(np.float32),
        "outer_nx": ox.astype(np.float32),
        "outer_ny": oy.astype(np.float32),
        "roi_log_grad": o_g.astype(np.float32),
        "anc_shift_um": shift,
        "anc_sig_um": sig,
        "anc_valid": val,
        "anc_conf": conf,
        "anc_pkr": pkr,
        "anc_at_bnd": at_bnd,
        "anc_cues": cues,
        "valid_mask": base["valid_mask"],
        "sample_hash": base["sample_hash"],
        "group_hash": base["group_hash"],
        "depth_kind": base["depth_kind"],
    }
    if "source_stratum" in base:
        out["source_stratum"] = base["source_stratum"]
    if include_spatial and "img" in base:
        out["img"] = base["img"]
    return out


def fuse_cross_zone_jax(
    jax: Any, jnp: Any, out: Any,
    anc_shift_n: Any, anc_sig_n: Any, anc_valid: Any,
    park_mu_n: Any, park_sig_n: Any,
) -> dict[str, Any]:
    """Differentiable gated fusion of ``(z_ref + dz_rel, sig_rel)`` with optics park."""
    dz_n = out[:, 0]
    sig_rel_n = jnp.exp(out[:, 1])
    same_logit = out[:, 2]
    gate_logit = out[:, 3]
    attn_logits = out[:, 4 : 4 + NUM_INNER_ANCHORS]

    vm = anc_valid > 0.5
    any_v = jnp.any(vm, axis=-1)
    safe_logits = jnp.where(vm, attn_logits, jnp.where(any_v[:, None], -1e9, 0.0))
    alpha = jnp.where(any_v[:, None], jax.nn.softmax(safe_logits, axis=-1), 0.0)
    z_ref_n = jnp.sum(alpha * anc_shift_n, axis=-1)
    sig_ref_sq = jnp.sum(alpha * (anc_sig_n * anc_sig_n), axis=-1)
    z_xfer_n = z_ref_n + dz_n
    sig_xfer_sq = sig_rel_n * sig_rel_n + sig_ref_sq
    p_same = jax.nn.sigmoid(same_logit)
    gate = jnp.where(any_v, jax.nn.sigmoid(gate_logit + CROSS_ZONE_GATE_BIAS), 0.0)
    mu_f = gate * z_xfer_n + (1.0 - gate) * park_mu_n
    var_f = (
        gate * sig_xfer_sq
        + (1.0 - gate) * (park_sig_n * park_sig_n)
        + gate * (1.0 - gate) * ((z_xfer_n - park_mu_n) ** 2)
    )
    sig_f = jnp.sqrt(jnp.maximum(var_f, 1e-8))
    return {
        "mu_norm": mu_f,
        "sig_norm": sig_f,
        "dz_norm": dz_n,
        "sig_rel_norm": sig_rel_n,
        "z_ref_norm": z_ref_n,
        "z_xfer_norm": z_xfer_n,
        "p_same": p_same,
        "same_logit": same_logit,
        "gate": gate,
        "alpha": alpha,
        "any_valid": any_v,
    }


def fuse_cross_zone_np(
    np: Any, out_raw: Any,
    anc_shift_um: Any, anc_sig_um: Any, anc_valid: Any,
    park_mu_um: Any, park_sig_um: Any,
    *, defocus_scale_um: float, same_temp: float = 1.0,
) -> dict[str, Any]:
    """Exact NumPy mirror of :func:`fuse_cross_zone_jax` returning values in ``um``."""
    import af_common as ac

    o = np.asarray(out_raw, dtype=np.float64)
    sc = float(defocus_scale_um)
    dz_um = o[:, 0] * sc
    ls = np.clip(o[:, 1], ac.LOG_SIGMA_MIN, ac.LOG_SIGMA_MAX)
    sig_rel_um = np.exp(ls) * sc
    same_logit = o[:, 2]
    gate_logit = o[:, 3]
    attn = o[:, 4 : 4 + NUM_INNER_ANCHORS]

    vm = np.asarray(anc_valid, dtype=np.float64) > 0.5
    any_v = np.any(vm, axis=-1)
    safe = np.where(vm, attn, np.where(any_v[:, None], -1e9, 0.0))
    safe = safe - np.max(safe, axis=-1, keepdims=True)
    ex = np.where(vm, np.exp(np.clip(safe, -60.0, 0.0)), 0.0)
    alpha = np.where(any_v[:, None], ex / np.maximum(np.sum(ex, axis=-1, keepdims=True), 1e-12), 0.0)

    sh = np.asarray(anc_shift_um, dtype=np.float64)
    sg = np.maximum(np.asarray(anc_sig_um, dtype=np.float64), 1.0)
    pmu = np.asarray(park_mu_um, dtype=np.float64)
    psg = np.maximum(np.asarray(park_sig_um, dtype=np.float64), 1.0)
    z_ref = np.sum(alpha * sh, axis=-1)
    sig_ref_sq = np.sum(alpha * sg * sg, axis=-1)
    z_xfer = z_ref + dz_um
    sig_xfer_sq = sig_rel_um * sig_rel_um + sig_ref_sq
    p_same = 1.0 / (1.0 + np.exp(-np.clip(same_logit / max(same_temp, 1e-3), -40.0, 40.0)))
    gate = np.where(any_v, 1.0 / (1.0 + np.exp(-np.clip(gate_logit + CROSS_ZONE_GATE_BIAS, -40.0, 40.0))), 0.0)
    mu_f = gate * z_xfer + (1.0 - gate) * pmu
    var_f = gate * sig_xfer_sq + (1.0 - gate) * psg * psg + gate * (1.0 - gate) * (z_xfer - pmu) ** 2
    sig_f = np.sqrt(np.maximum(var_f, 1.0))
    return {
        "mu_um": mu_f.astype(np.float32),
        "sig_um": sig_f.astype(np.float32),
        "dz_rel_um": dz_um.astype(np.float32),
        "sig_rel_um": sig_rel_um.astype(np.float32),
        "z_ref_um": z_ref.astype(np.float32),
        "z_xfer_um": z_xfer.astype(np.float32),
        "p_same": p_same.astype(np.float32),
        "same_logit": same_logit.astype(np.float32),
        "gate": gate.astype(np.float32),
        "alpha": alpha.astype(np.float32),
    }


def _depth_slice_summary_np(
    np: Any, mu_um: Any, b_um: Any, y_um: Any, mask: Any,
    *, defocus_scale_um: float, fl_def_um: float,
    crit_def_um: float, std_def_um: float, fine_step_um: float, coarse_step_um: float,
    mae_star_um: float = MAE_STAR_SAT_PRE2_UM,
    group_hash: Any | None = None, n_boot: int = 0, seed: int = 20_261_225,
) -> dict[str, Any]:
    import af_gate4 as ag4
    import motivate_training as mt

    m = np.asarray(mask, dtype=bool)
    cnt = int(m.sum())
    if cnt == 0:
        return {"n": 0}
    mu = np.asarray(mu_um, dtype=np.float64)[m]
    b = np.maximum(np.asarray(b_um, dtype=np.float64)[m], 1e-3)
    y = np.asarray(y_um, dtype=np.float64)[m]
    err = np.abs(mu - y)
    lm = mt._compute_laplace_metrics(  # noqa: SLF001
        np, mu, b, y, defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um,
    )
    out: dict[str, Any] = {
        "n": cnt,
        "mae_um": float(np.mean(err)),
        "medae_um": float(np.median(err)),
        "p90_ae_um": float(np.percentile(err, 90.0)),
        "bias_mean_um": float(np.mean(mu - y)),
        "bias_med_um": float(np.median(mu - y)),
        "nll": float(lm["nll"]),
        "ece": float(lm["ece"]),
        "outlier_rate": float(lm["outlier_rate"]),
        "confident_outlier_rate": float(lm["confident_outlier_rate"]),
        "frac_le_crit_coc": float(np.mean(err <= crit_def_um)),
        "frac_le_std_coc": float(np.mean(err <= std_def_um)),
        "frac_le_mae_star": float(np.mean(err <= mae_star_um)),
        "frac_1step_lock": float(np.mean(err <= fine_step_um)),
        "frac_coarse_hunt": float(np.mean(err > coarse_step_um)),
        "crosses_mae_star": bool(float(np.mean(err)) <= mae_star_um),
    }
    if n_boot > 0 and group_hash is not None and cnt >= 8:
        ci = ag4.scene_grouped_bootstrap_ci(
            np, err, mu - y, np.asarray(group_hash)[m], n_boot=n_boot, seed=seed,
        )
        out["mae_ci95_um"] = ci["mae_ci95"]
        out["bias_ci95_um"] = ci["bias_ci95"]
        out["n_boot_groups"] = ci["n_groups"]
    return out


def compute_cross_zone_metrics_np(
    np: Any,
    mu_um: Any,
    sig_cal_um: Any,
    y_um: Any,
    buf: Mapping[str, Any],
    *,
    profile: Any,
    defocus_scale_um: float,
    fl_def_um: float,
    p_same: Any | None = None,
    gate: Any | None = None,
    dz_rel_um: Any | None = None,
    group_hash: Any | None = None,
    n_boot: int = 400,
    seed: int = 20_261_225,
) -> dict[str, Any]:
    """Full stratified ``cross_zone_rel`` evaluation including detached & dark slices."""
    import af_gate4 as ag4

    y = np.asarray(y_um, dtype=np.float64)
    n = int(y.size)
    f_min = float(profile.lens.min_f_number)
    crit_def = f_min * float(profile.sensor.coc_crit_um)
    std_def = f_min * float(profile.sensor.coc_std_um)
    fine_um, coarse_um = scan_step_um_for_profile(profile)
    kw = dict(
        defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um,
        crit_def_um=crit_def, std_def_um=std_def,
        fine_step_um=fine_um, coarse_step_um=coarse_um,
        group_hash=group_hash,
    )

    ev = np.asarray(buf["ev"], dtype=np.float64)
    dk = np.asarray(buf["depth_kind"], dtype=np.int32)
    gt_a = np.asarray(buf["gt_anchors"], dtype=np.float64)  # (N, 4, 2): [def_um, valid]
    a_def = gt_a[:, :, 0]
    a_ok = gt_a[:, :, 1] > 0.5
    any_a = np.any(a_ok, axis=1)
    a0_ok = a_ok[:, 0]
    abs_d = np.where(a_ok, np.abs(y[:, None] - a_def), np.inf)
    min_abs_d = np.min(abs_d, axis=1)
    max_a = np.max(np.where(a_ok, a_def, -np.inf), axis=1)
    min_a = np.min(np.where(a_ok, a_def, np.inf), axis=1)

    same_a0 = a0_ok & (np.abs(y - a_def[:, 0]) <= SAME_SURFACE_TOL_UM)
    tilted = any_a & (min_abs_d > SAME_SURFACE_TOL_UM) & (min_abs_d <= DETACHED_TOL_UM)
    det_all = any_a & (min_abs_d > DETACHED_TOL_UM)
    det_hard = any_a & (min_abs_d > DETACHED_HARD_TOL_UM)
    det_fg = any_a & ((y - max_a) > DETACHED_TOL_UM)  # outer strictly closer than every inner anchor
    det_bg = any_a & ((min_a - y) > DETACHED_TOL_UM)  # outer strictly farther than every inner anchor

    val = np.asarray(buf["anc_valid"], dtype=np.float64) > 0.5
    conf = np.asarray(buf["anc_conf"], dtype=np.float64)
    pkr = np.asarray(buf["anc_pkr"], dtype=np.float64)
    bnd = np.asarray(buf["anc_at_bnd"], dtype=np.float64) > 0.5
    best_conf = np.max(np.where(val, conf, 0.0), axis=1)
    best_pkr = np.max(np.where(val, pkr, 0.0), axis=1)
    aliased_or_sat = (~np.any(val, axis=1)) | (best_conf < 0.25) | (best_pkr < 0.25) | np.all(bnd | ~val, axis=1)
    good_phase = np.any(val & (conf >= 0.25) & (pkr >= 0.25) & ~bnd, axis=1)
    dk1 = dk == 1

    slices_spec = [
        ("all", np.ones(n, dtype=bool), n_boot),
        ("metric_dk1", dk1, n_boot),
        ("same_surface", dk1 & same_a0, n_boot),
        ("tilted_mid", dk1 & tilted, 0),
        ("detached_all", dk1 & det_all, n_boot),
        ("detached_hard_250", dk1 & det_hard, 0),
        ("detached_fg", dk1 & det_fg, 0),
        ("detached_bg", dk1 & det_bg, 0),
        ("ev_le_m2", dk1 & (ev <= -2.0), n_boot),
        ("ev_ge_2", dk1 & (ev >= 2.0), 0),
        ("good_inner_phase", dk1 & good_phase, n_boot),
        ("aliased_or_sat", dk1 & aliased_or_sat, 0),
        ("no_valid_anchor", dk1 & ~np.any(val, axis=1), 0),
    ]
    if "source_stratum" in buf:
        ss = np.asarray(buf["source_stratum"], dtype=np.int32)
        for sv in sorted(int(v) for v in np.unique(ss)):
            sn = ag4.SOURCE_STRATUM_NAMES.get(sv, f"src_{sv}")
            slices_spec.append((f"src_{sn}", ss == sv, 0))

    slices = {
        name: _depth_slice_summary_np(np, mu_um, sig_cal_um, y, msk, n_boot=nb, seed=seed, **kw)
        for name, msk, nb in slices_spec
    }
    # False inner-background transfer rate on detached_all: prediction closer to A0 than to outer AND worse than park.
    mu = np.asarray(mu_um, dtype=np.float64)
    pmu = np.asarray(buf["park_mu_um"], dtype=np.float64)
    dm = dk1 & det_all & a0_ok
    if np.any(dm):
        closer_to_inner = np.abs(mu[dm] - a_def[dm, 0]) < np.abs(mu[dm] - y[dm])
        worse_than_park = np.abs(mu[dm] - y[dm]) > np.abs(pmu[dm] - y[dm]) + 10.0
        false_xfer = float(np.mean(closer_to_inner & worse_than_park))
        inner_pull = float(np.mean(closer_to_inner))
    else:
        false_xfer, inner_pull = 0.0, 0.0

    # Inner-anchor phase observation quality diagnostic (causal noise/aliasing proof).
    v0 = dk1 & val[:, 0] & a0_ok
    sh0 = np.asarray(buf["anc_shift_um"], dtype=np.float64)[:, 0]
    inner_diag = {
        "frac_any_valid": float(np.mean(np.any(val[dk1], axis=1))) if np.any(dk1) else 0.0,
        "frac_good_phase": float(np.mean(good_phase[dk1])) if np.any(dk1) else 0.0,
        "a0_obs_mae_um": float(np.mean(np.abs(sh0[v0] - a_def[v0, 0]))) if np.any(v0) else None,
        "a0_obs_mae_bright_um": (
            float(np.mean(np.abs(sh0[v0 & (ev >= 2.0)] - a_def[v0 & (ev >= 2.0), 0])))
            if np.any(v0 & (ev >= 2.0)) else None
        ),
        "a0_obs_mae_dark_um": (
            float(np.mean(np.abs(sh0[v0 & (ev <= -2.0)] - a_def[v0 & (ev <= -2.0), 0])))
            if np.any(v0 & (ev <= -2.0)) else None
        ),
    }

    out: dict[str, Any] = {
        "slices": slices,
        "detached_false_transfer_rate": false_xfer,
        "detached_closer_to_inner_rate": inner_pull,
        "inner_phase_diag": inner_diag,
        "thresholds_um": {
            "crit_coc": crit_def, "std_coc": std_def, "mae_star": MAE_STAR_SAT_PRE2_UM,
            "fine_step_1step": fine_um, "coarse_step": coarse_um,
            "same_surface": SAME_SURFACE_TOL_UM, "detached": DETACHED_TOL_UM,
        },
    }
    if p_same is not None and np.any(dk1 & a0_ok):
        sm = dk1 & a0_ok
        ps = np.clip(np.asarray(p_same, dtype=np.float64)[sm], 1e-6, 1.0 - 1e-6)
        ys = same_a0[sm].astype(np.int32)
        pred_c = (ps >= 0.5).astype(np.int32)
        conf_c = np.where(pred_c == 1, ps, 1.0 - ps)
        out["same_surface_head"] = {
            "n": int(sm.sum()),
            "pos_rate": float(np.mean(ys)),
            "auroc": ag4._auroc_np(np, ps, ys),  # noqa: SLF001
            "ece": float(ag4._binned_ece_np(np, conf_c, (pred_c == ys).astype(np.float64))),  # noqa: SLF001
            "brier": float(np.mean((ps - ys) ** 2)),
            "acc": float(np.mean(pred_c == ys)),
        }
    if gate is not None:
        g = np.asarray(gate, dtype=np.float64)
        out["gate_mean"] = {
            "all": float(np.mean(g)),
            "same_surface": float(np.mean(g[dk1 & same_a0])) if np.any(dk1 & same_a0) else None,
            "detached_all": float(np.mean(g[dk1 & det_all])) if np.any(dk1 & det_all) else None,
            "ev_le_m2": float(np.mean(g[dk1 & (ev <= -2.0)])) if np.any(dk1 & (ev <= -2.0)) else None,
            "aliased_or_sat": float(np.mean(g[dk1 & aliased_or_sat])) if np.any(dk1 & aliased_or_sat) else None,
        }
    if dz_rel_um is not None and np.any(dk1 & a0_ok):
        sm = dk1 & a0_ok
        dz_t = y[sm] - a_def[sm, 0]
        out["dz_rel_vs_a0_mae_um"] = float(np.mean(np.abs(np.asarray(dz_rel_um, dtype=np.float64)[sm] - dz_t)))
    return out


# ---------------------------------------------------------------------------
# 5. sem_target_2d: box selection, causal fence occluder, features & metrics
# ---------------------------------------------------------------------------


def _apply_fence_overlay_inplace(
    np: Any, yhi: Any, ylo: Any,
    bx0_hi: int, by0_hi: int, tile_cls: Any, tile_def_um: Any, tile_valid: Any,
    subj_def_um: float, ev: float, rng: Any,
) -> float:
    """Causally overlay 1-2 thin sharp closer fence/bar occluders into YCbCr."""
    # Choose vertical (1 col), horizontal (1 row), or diagonal (4 tiles) bar across 4x4 box.
    orient = int(rng.integers(0, 3))
    bar_luma = float(rng.choice([28.0, 48.0, 205.0, 228.0]))
    bar_cb = float(rng.uniform(118.0, 138.0))
    bar_cr = float(rng.uniform(118.0, 138.0))
    fence_off = float(rng.uniform(160.0, 520.0))
    fence_def = subj_def_um + fence_off  # strictly closer (larger image-plane extension)
    # Slightly softer bar when far from current focus plane; still high-contrast near focus.
    half_w = 2 if abs(fence_def) < 250.0 else 3
    alpha = 0.90 if abs(fence_def) < 250.0 else 0.72
    noise_sd = 10.0 if ev <= -2.0 else (4.0 if ev <= 0.0 else 1.5)
    hh, hw = yhi.shape[1], yhi.shape[2]
    lh, lw = ylo.shape[1], ylo.shape[2]

    def _paint(img: Any, mask: Any) -> None:
        if not np.any(mask):
            return
        cnt = int(mask.sum())
        for ci, val in enumerate((bar_luma, bar_cb, bar_cr)):
            nz = rng.normal(0.0, noise_sd if ci == 0 else 0.5 * noise_sd, size=cnt)
            cur = img[ci][mask].astype(np.float32)
            img[ci][mask] = np.clip((1.0 - alpha) * cur + alpha * val + nz, 0.0, 255.0).astype(np.uint8)

    if orient == 0:
        col = int(rng.integers(0, 4))
        cx_hi = bx0_hi + col * 8 + 4
        # Repeating fence bars spanning full vertical frame height (realistic context cue!).
        spacing = int(rng.integers(26, 40))
        xs_hi = np.arange(hw)
        mh = np.broadcast_to((np.abs(((xs_hi - cx_hi + spacing // 2) % spacing) - spacing // 2) <= half_w)[None, :], (hh, hw))
        xs_lo = np.arange(lw) * (hw / float(lw))
        ml = np.broadcast_to((np.abs(((xs_lo - cx_hi + spacing // 2) % spacing) - spacing // 2) <= half_w)[None, :], (lh, lw))
        _paint(yhi, mh)
        _paint(ylo, ml)
        hit = [r * 4 + col for r in range(4)]
    elif orient == 1:
        row = int(rng.integers(0, 4))
        cy_hi = by0_hi + row * 8 + 4
        spacing = int(rng.integers(26, 40))
        ys_hi = np.arange(hh)
        mh = np.broadcast_to((np.abs(((ys_hi - cy_hi + spacing // 2) % spacing) - spacing // 2) <= half_w)[:, None], (hh, hw))
        ys_lo = np.arange(lh) * (hh / float(lh))
        ml = np.broadcast_to((np.abs(((ys_lo - cy_hi + spacing // 2) % spacing) - spacing // 2) <= half_w)[:, None], (lh, lw))
        _paint(yhi, mh)
        _paint(ylo, ml)
        hit = [row * 4 + c for c in range(4)]
    else:
        ys_hi, xs_hi = np.ogrid[:hh, :hw]
        mh = np.abs((xs_hi - bx0_hi) - (ys_hi - by0_hi)) <= half_w
        ys_lo = (np.arange(lh) * (hh / float(lh)))[:, None]
        xs_lo = (np.arange(lw) * (hw / float(lw)))[None, :]
        ml = np.abs((xs_lo - bx0_hi) - (ys_lo - by0_hi)) <= half_w
        _paint(yhi, mh)
        _paint(ylo, ml)
        hit = [k * 4 + k for k in range(4)]

    for ti in hit:
        tile_cls[ti] = int(SemTileClass.OCCLUDER)
        tile_def_um[ti] = fence_def
        tile_valid[ti] = 1
    return fence_def


def select_and_label_sem_box_np(
    np: Any,
    yhi_row: Any,
    ylo_row: Any,
    rel_pulse_32x48: Any,
    depth_valid_32x48: Any,
    fg_mask_32x48: Any,
    has_fg_mask: bool,
    opt_rel_pulse: float,
    um_per_step: float,
    ev: float,
    pdaf_box: Sequence[float],
    rng: Any,
    *,
    fence_prob: float = 0.20,
    min_sep_um: float = BIMODAL_MIN_SEP_UM,
) -> dict[str, Any] | None:
    """Pick a bimodal/occluded 8x8 GT focus box (4x4 tiles) and label ``{bg, subj, occ}``."""
    gh, gw = rel_pulse_32x48.shape  # 32, 48
    bs = SEM_BOX_GT_CELLS
    if gh < bs or gw < bs:
        return None
    rp = np.asarray(rel_pulse_32x48, dtype=np.float32)
    dv = (np.asarray(depth_valid_32x48) > 0) & np.isfinite(rp)
    fg = (np.asarray(fg_mask_32x48, dtype=np.float32) / 255.0) if has_fg_mask else None
    def_map = (rp - float(opt_rel_pulse)) * float(um_per_step)
    center_ids = {5, 6, 9, 10}

    # Try up to 24 deterministic candidate boxes (mix of full-frame & off-center/outer).
    best: dict[str, Any] | None = None
    best_score = -1.0
    for ci in range(24):
        if ci < 8:
            # Bias 1/3 of candidates toward off-center / outer borders.
            if rng.random() < 0.5:
                by = int(rng.choice([0, 1, 2, gh - bs - 2, gh - bs - 1, gh - bs]))
                bx = int(rng.integers(0, gw - bs + 1))
            else:
                bx = int(rng.choice([0, 1, 2, gw - bs - 2, gw - bs - 1, gw - bs]))
                by = int(rng.integers(0, gh - bs + 1))
        else:
            bx = int(rng.integers(0, gw - bs + 1))
            by = int(rng.integers(0, gh - bs + 1))
        sub_d = def_map[by : by + bs, bx : bx + bs].reshape(4, 2, 4, 2)
        sub_v = dv[by : by + bs, bx : bx + bs].reshape(4, 2, 4, 2)
        tv = np.zeros((16,), dtype=np.uint8)
        td = np.zeros((16,), dtype=np.float32)
        tf = np.zeros((16,), dtype=np.float32)
        sub_f = fg[by : by + bs, bx : bx + bs].reshape(4, 2, 4, 2) if fg is not None else None
        for r in range(4):
            for c in range(4):
                ti = r * 4 + c
                vm = sub_v[r, :, c, :]
                if np.any(vm):
                    tv[ti] = 1
                    td[ti] = float(np.median(sub_d[r, :, c, :][vm]))
                    if sub_f is not None:
                        tf[ti] = float(np.mean(sub_f[r, :, c, :]))
        if int(tv.sum()) < 12:
            continue
        v_mask = tv > 0
        vals = td[v_mask]
        span = float(np.percentile(vals, 85.0) - np.percentile(vals, 15.0))

        tcls = np.zeros((16,), dtype=np.uint8)
        used_fg = False
        if sub_f is not None:
            sm = v_mask & (tf >= 0.5)
            nm = v_mask & (tf < 0.5)
            if 2 <= int(sm.sum()) <= 12 and int(nm.sum()) >= 2:
                zs = float(np.median(td[sm]))
                zn = float(np.median(td[nm]))
                if abs(zs - zn) >= min_sep_um:
                    tcls[sm] = int(SemTileClass.SUBJECT)
                    occ_m = nm & (td > zs + min_sep_um)
                    tcls[occ_m] = int(SemTileClass.OCCLUDER)
                    used_fg = True
                    score = 2.0 + min(abs(zs - zn) / 300.0, 2.0) + (0.5 if np.any(occ_m) else 0.0)
                    if score > best_score:
                        best_score = score
                        best = {"bx": bx, "by": by, "td": td, "tv": tv, "tcls": tcls, "used_fg": True}
                    continue
        if span < min_sep_um:
            continue
        # 1D Otsu split on valid tile defocus.
        sv = np.sort(vals)
        best_thr, best_bv = float(sv[len(sv) // 2]), -1.0
        for k in range(2, len(sv) - 1):
            w0, w1 = k / len(sv), (len(sv) - k) / len(sv)
            m0, m1 = float(sv[:k].mean()), float(sv[k:].mean())
            bv = w0 * w1 * (m1 - m0) ** 2
            if bv > best_bv:
                best_bv = bv
                best_thr = 0.5 * float(sv[k - 1] + sv[k])
        near_m = v_mask & (td >= best_thr)
        far_m = v_mask & (td < best_thr)
        if int(near_m.sum()) < 2 or int(far_m.sum()) < 2:
            continue
        sep = float(np.median(td[near_m]) - np.median(td[far_m]))
        if sep < min_sep_um:
            continue
        near_ids = set(np.flatnonzero(near_m).tolist())
        # Thin peripheral closer strip (<=3 border tiles, zero center overlap) acts as edge occluder.
        if len(near_ids) <= 3 and not (near_ids & center_ids) and sep >= 80.0:
            tcls[near_m] = int(SemTileClass.OCCLUDER)
            tcls[far_m] = int(SemTileClass.SUBJECT)
        else:
            tcls[near_m] = int(SemTileClass.SUBJECT)
            tcls[far_m] = int(SemTileClass.BACKGROUND)
        score = min(sep / 300.0, 2.0) + (0.3 if not used_fg and ci < 8 else 0.0)
        if score > best_score:
            best_score = score
            best = {"bx": bx, "by": by, "td": td, "tv": tv, "tcls": tcls, "used_fg": False}

    if best is None:
        return None
    bx, by = best["bx"], best["by"]
    td, tv, tcls = best["td"], best["tv"], best["tcls"]
    sm = (tv > 0) & (tcls == int(SemTileClass.SUBJECT))
    if int(sm.sum()) < 2:
        return None
    subj_def = float(np.median(td[sm]))
    yhi_out = np.array(yhi_row, dtype=np.uint8, copy=True)
    ylo_out = np.array(ylo_row, dtype=np.uint8, copy=True)
    is_fence = False
    if fence_prob > 0.0 and int(sm.sum()) >= 5 and rng.random() < fence_prob:
        tc_try, td_try, tv_try = tcls.copy(), td.copy(), tv.copy()
        yh_try, yl_try = yhi_out.copy(), ylo_out.copy()
        _apply_fence_overlay_inplace(
            np, yh_try, yl_try, bx * 4, by * 4, tc_try, td_try, tv_try, subj_def, ev, rng,
        )
        if int(((tv_try > 0) & (tc_try == int(SemTileClass.SUBJECT))).sum()) >= 2:
            tcls, td, tv, yhi_out, ylo_out = tc_try, td_try, tv_try, yh_try, yl_try
            subj_def = float(np.median(td[(tv > 0) & (tcls == int(SemTileClass.SUBJECT))]))
            is_fence = True

    roi_nx = (bx + 0.5 * bs) / float(gw)
    roi_ny = (by + 0.5 * bs) / float(gh)
    x0, y0, x1, y1 = (float(v) for v in pdaf_box)
    is_outer = not (x0 <= roi_nx <= x1 and y0 <= roi_ny <= y1)
    # Also mark real occluder presence and background median.
    bm = (tv > 0) & (tcls == int(SemTileClass.BACKGROUND))
    om = (tv > 0) & (tcls == int(SemTileClass.OCCLUDER))
    bg_def = float(np.median(td[bm])) if np.any(bm) else subj_def
    occ_def = float(np.median(td[om])) if np.any(om) else subj_def
    return {
        "yhi": yhi_out,
        "ylo": ylo_out,
        "roi_nx": float(roi_nx),
        "roi_ny": float(roi_ny),
        "tile_cls16": tcls,
        "tile_def_um16": td,
        "tile_valid16": tv,
        "subj_def_um": subj_def,
        "bg_def_um": bg_def,
        "occ_def_um": occ_def,
        "has_bg": int(np.any(bm)),
        "has_occ": int(np.any(om)),
        "is_bop_fgmask": int(best["used_fg"]),
        "is_synth_fence": int(is_fence),
        "is_outer": int(is_outer),
    }


def extract_sem_target_features_np(
    ycc_hi: Any,
    ycc_lo: Any,
    scalar: Any,
    raw_meta: Mapping[str, Any],
    *,
    profile: Any,
    defocus_scale_um: float,
    anchor_mode: str = "expected_travel",
    include_spatial: bool = True,
    np: Any = None,
) -> dict[str, Any]:
    """Strictly ``obs``-only feature extractor for ``sem_target_2d`` (zero GT arg)."""
    import af_common as ac
    import af_gate4 as ag4

    if np is None:
        import numpy as np  # type: ignore[no-redef]
    sc = np.nan_to_num(np.asarray(scalar, dtype=np.float32)[:, :12], nan=0.0, posinf=0.0, neginf=0.0)
    base = ag4.extract_scenenet_spatial2d_batch(
        {"ycc_192x128": ycc_hi, "ycc_128x96": ycc_lo, "scalar": sc},
        None,
        raw_meta,
        profile=profile,
        defocus_scale_um=defocus_scale_um,
        include_spatial=include_spatial,
        anchor_mode=anchor_mode,
        np=np,
    )
    if base is None:
        raise ValueError("empty batch in extract_sem_target_features_np")

    yh = np.asarray(ycc_hi, dtype=np.float32) / 255.0
    n, _, hh, hw = yh.shape
    yy = yh[:, 0]
    _, _, g2, l1 = ac._edge_grad_lap_sq_np(np, yy)  # noqa: SLF001
    yy2 = yy.reshape(n, hh // 2, 2, hw // 2, 2).mean(axis=(2, 4))
    _, _, _, l2 = ac._edge_grad_lap_sq_np(np, yy2)  # noqa: SLF001
    l2_up = np.repeat(np.repeat(l2, 2, axis=1), 2, axis=2)
    br = np.log(l1 + 1e-6) - np.log(l2_up + 1e-6)

    rx = np.clip(sc[:, 8], 0.0, 1.0)
    ry = np.clip(sc[:, 9], 0.0, 1.0)
    bx0 = np.clip(np.rint(rx * hw - 0.5 * SEM_BOX_HI_PX).astype(np.int32), 0, hw - SEM_BOX_HI_PX)
    by0 = np.clip(np.rint(ry * hh - 0.5 * SEM_BOX_HI_PX).astype(np.int32), 0, hh - SEM_BOX_HI_PX)
    grid_d = np.array(
        [math.hypot(r - 1.5, c - 1.5) / 2.12132 for r in range(4) for c in range(4)],
        dtype=np.float32,
    )
    tile_feat = np.empty((n, SEM_TARGET_TILES * 6), dtype=np.float32)
    tile_ctr = np.empty((n, SEM_TARGET_TILES), dtype=np.float32)
    for i in range(n):
        x0, y0 = int(bx0[i]), int(by0[i])
        pc = yh[i, :, y0 : y0 + 32, x0 : x0 + 32].reshape(3, 4, 8, 4, 8)
        pg = g2[i, y0 : y0 + 32, x0 : x0 + 32].reshape(4, 8, 4, 8)
        pb = br[i, y0 : y0 + 32, x0 : x0 + 32].reshape(4, 8, 4, 8)
        ym = pc[0].mean(axis=(1, 3)).ravel()
        ys = pc[0].std(axis=(1, 3)).ravel()
        cbm = pc[1].mean(axis=(1, 3)).ravel()
        crm = pc[2].mean(axis=(1, 3)).ravel()
        gm = pg.mean(axis=(1, 3)).ravel()
        bm = pb.mean(axis=(1, 3)).ravel()
        cb_c = float(cbm[[5, 6, 9, 10]].mean())
        cr_c = float(crm[[5, 6, 9, 10]].mean())
        dch = np.hypot(cbm - cb_c, crm - cr_c)
        tile_ctr[i] = gm
        tile_feat[i] = np.stack(
            [ym, ys, np.log(gm + 1e-6) / 6.0, bm / 4.0, dch, grid_d], axis=1,
        ).ravel()

    x_full = np.nan_to_num(np.concatenate([base["x"], tile_feat], axis=1), nan=0.0, posinf=0.0, neginf=0.0)
    out: dict[str, Any] = {
        "x": x_full.astype(np.float32),
        "cond": base["cond"].astype(np.float32),
        "anchor_mu_um": base["anchor_mu_um"].astype(np.float32),
        "anchor_sig_um": base["anchor_sig_um"].astype(np.float32),
        "nom_opt_um": base["nom_opt_um"].astype(np.float32),
        "cmd_um": base["cmd_um"].astype(np.float32),
        "ev": base["ev"].astype(np.float32),
        "tile_contrast16": tile_ctr.astype(np.float32),
        "valid_mask": base["valid_mask"],
        "sample_hash": base["sample_hash"],
        "group_hash": base["group_hash"],
        "depth_kind": base["depth_kind"],
    }
    if "source_stratum" in base:
        out["source_stratum"] = base["source_stratum"]
    if include_spatial and "img" in base:
        out["img"] = base["img"]
    return out


def _sem_slice_masks_np(np: Any, buf: Mapping[str, Any]) -> list[tuple[str, Any, bool]]:
    n = int(np.asarray(buf["y_um"]).size)
    dk1 = np.asarray(buf["depth_kind"], dtype=np.int32) == 1
    ev = np.asarray(buf["ev"], dtype=np.float64)
    fence = np.asarray(buf["is_synth_fence"], dtype=np.int32) > 0
    bop_fg = np.asarray(buf["is_bop_fgmask"], dtype=np.int32) > 0
    has_occ = np.asarray(buf["has_occ"], dtype=np.int32) > 0
    outer = np.asarray(buf["is_outer"], dtype=np.int32) > 0
    tcls = np.asarray(buf["tile_cls16"], dtype=np.int32)
    tv = np.asarray(buf["tile_valid16"], dtype=np.int32) > 0
    ctr = np.asarray(buf["tile_contrast16"], dtype=np.float64)
    sm = tv & (tcls == int(SemTileClass.SUBJECT))
    bm = tv & (tcls == int(SemTileClass.BACKGROUND))
    s_max = np.max(np.where(sm, ctr, -1.0), axis=1)
    b_max = np.max(np.where(bm, ctr, -1.0), axis=1)
    sharp_bg = (~fence) & np.any(bm, axis=1) & (b_max > s_max)
    return [
        ("all", np.ones(n, dtype=bool), True),
        ("metric_dk1", dk1, True),
        ("real_only", dk1 & (~fence), True),
        ("real_bop_fgmask", dk1 & (~fence) & bop_fg, True),
        ("real_depth_bimodal", dk1 & (~fence) & (~bop_fg), False),
        ("real_sharp_bg", dk1 & sharp_bg, True),
        ("real_occ", dk1 & (~fence) & has_occ, False),
        ("synth_fence_occ", dk1 & fence, True),
        ("off_center_outer", dk1 & outer, False),
        ("ev_le_m2", dk1 & (ev <= -2.0), False),
    ]


def _eval_tile_selection_np(
    np: Any, probs_16x3: Any, buf: Mapping[str, Any], mask: Any,
    *, mu_um: Any | None = None, sig_cal_um: Any | None = None,
    defocus_scale_um: float = 210.0, fl_def_um: float = 84.0,
    group_hash: Any | None = None, n_boot: int = 0, seed: int = 20_261_225,
) -> dict[str, Any]:
    import af_gate4 as ag4
    import motivate_training as mt

    m = np.asarray(mask, dtype=bool)
    cnt = int(m.sum())
    if cnt == 0:
        return {"n": 0}
    pr = np.asarray(probs_16x3, dtype=np.float64)[m]  # (M, 16, 3)
    tcls = np.asarray(buf["tile_cls16"], dtype=np.int32)[m]
    td = np.asarray(buf["tile_def_um16"], dtype=np.float64)[m]
    tv = np.asarray(buf["tile_valid16"], dtype=np.int32)[m] > 0
    y = np.asarray(buf["y_um"], dtype=np.float64)[m]

    p_subj = pr[:, :, int(SemTileClass.SUBJECT)]
    p_occ = pr[:, :, int(SemTileClass.OCCLUDER)]
    pick = np.argmax(np.where(tv, p_subj, -1.0), axis=1)
    ri = np.arange(cnt)
    pick_cls = tcls[ri, pick]
    pick_def = td[ri, pick]
    is_bg = (pick_cls == int(SemTileClass.BACKGROUND)).astype(np.float64)
    is_occ = (pick_cls == int(SemTileClass.OCCLUDER)).astype(np.float64)
    is_wrong = (pick_cls != int(SemTileClass.SUBJECT)).astype(np.float64)
    sel_err = np.abs(pick_def - y)

    wt = np.where(tv, np.maximum(p_subj, 0.0), 0.0)
    ws = np.sum(wt, axis=1)
    wn = np.where(ws[:, None] > 1e-9, wt / np.maximum(ws[:, None], 1e-9), tv / np.maximum(tv.sum(axis=1, keepdims=True), 1))
    mask_def = np.sum(wn * td, axis=1)
    mask_err = np.abs(mask_def - y)

    # Tile-level 3-class accuracy, ECE, subject/occluder AUROC, and subject IoU.
    vf = tv.ravel()
    cf = tcls.ravel()[vf]
    pf = pr.reshape(-1, 3)[vf]
    pred_c = np.argmax(pf, axis=1)
    conf_c = np.max(pf, axis=1)
    ys = (cf == int(SemTileClass.SUBJECT)).astype(np.int32)
    yo = (cf == int(SemTileClass.OCCLUDER)).astype(np.int32)
    ps_f = p_subj.ravel()[vf]
    po_f = p_occ.ravel()[vf]
    ps_bin = pred_c == int(SemTileClass.SUBJECT)
    inter = int(np.sum(ps_bin & (ys == 1)))
    union = int(np.sum(ps_bin | (ys == 1)))

    out: dict[str, Any] = {
        "n": cnt,
        "wrong_subject_lock_rate": float(np.mean(is_wrong)),
        "bg_lock_rate": float(np.mean(is_bg)),
        "occ_lock_rate": float(np.mean(is_occ)),
        "tile_select_mae_um": float(np.mean(sel_err)),
        "tile_select_medae_um": float(np.median(sel_err)),
        "tile_select_outlier_rate": float(np.mean(sel_err > fl_def_um)),
        "mask_weighted_mae_um": float(np.mean(mask_err)),
        "tile_3cls_acc": float(np.mean(pred_c == cf)),
        "tile_ece": float(ag4._binned_ece_np(np, conf_c, (pred_c == cf).astype(np.float64))),  # noqa: SLF001
        "subj_iou": float(inter) / max(1.0, float(union)),
        "subj_auroc": ag4._auroc_np(np, ps_f, ys),  # noqa: SLF001
        "occ_auroc": ag4._auroc_np(np, po_f, yo),  # noqa: SLF001
    }
    if n_boot > 0 and group_hash is not None and cnt >= 8:
        gh_m = np.asarray(group_hash)[m]
        wci = ag4.scene_grouped_bootstrap_ci(np, is_wrong, is_wrong, gh_m, n_boot=n_boot, seed=seed)
        out["wrong_lock_ci95"] = wci["mae_ci95"]
        mci = ag4.scene_grouped_bootstrap_ci(np, sel_err, pick_def - y, gh_m, n_boot=n_boot, seed=seed + 1)
        out["tile_select_mae_ci95_um"] = mci["mae_ci95"]
        out["n_boot_groups"] = wci["n_groups"]
    if mu_um is not None and sig_cal_um is not None:
        mu_m = np.asarray(mu_um, dtype=np.float64)[m]
        sg_m = np.maximum(np.asarray(sig_cal_um, dtype=np.float64)[m], 1e-3)
        lm = mt._compute_laplace_metrics(  # noqa: SLF001
            np, mu_m, sg_m, y, defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um,
        )
        out["depth_mae_um"] = float(lm["mae_um"])
        out["depth_medae_um"] = float(lm["medae_um"])
        out["depth_ece"] = float(lm["ece"])
        out["depth_nll"] = float(lm["nll"])
        out["depth_outlier_rate"] = float(lm["outlier_rate"])
        out["depth_confident_outlier_rate"] = float(lm["confident_outlier_rate"])
        if "bg_def_um" in buf and "has_bg" in buf:
            hb = np.asarray(buf["has_bg"], dtype=np.int32)[m] > 0
            if np.any(hb):
                bgd = np.asarray(buf["bg_def_um"], dtype=np.float64)[m][hb]
                out["depth_bg_lock_rate"] = float(
                    np.mean(np.abs(mu_m[hb] - bgd) < np.abs(mu_m[hb] - y[hb]))
                )
    return out


def compute_sem_target_metrics_np(
    np: Any,
    logits_sel: Any,
    buf_sel: Mapping[str, Any],
    logits_ev: Any,
    buf_ev: Mapping[str, Any],
    mu_ev_um: Any,
    sig_ev_cal_um: Any,
    *,
    defocus_scale_um: float,
    fl_def_um: float,
    group_hash_ev: Any | None = None,
    n_boot: int = 400,
    seed: int = 20_261_225,
) -> dict[str, Any]:
    """Calibrate 3-class tile temperature strictly on ``val_sel`` and score ``val_eval``."""
    import af_gate4 as ag4

    ls = np.asarray(logits_sel, dtype=np.float64).reshape(-1, 3)
    vs = (np.asarray(buf_sel["tile_valid16"], dtype=np.int32) > 0).ravel()
    ys = np.asarray(buf_sel["tile_cls16"], dtype=np.int32).ravel()
    temp = ag4.fit_logit_temperature(np, ls[vs], ys[vs], fit_split="val_sel") if np.any(vs) else 1.0
    le = np.asarray(logits_ev, dtype=np.float64).reshape(-1, 16, 3)
    pe = ag4._softmax_np(np, le.reshape(-1, 3), temp=temp).reshape(-1, 16, 3)  # noqa: SLF001
    slices = {
        name: _eval_tile_selection_np(
            np, pe, buf_ev, msk, mu_um=mu_ev_um, sig_cal_um=sig_ev_cal_um,
            defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um,
            group_hash=group_hash_ev, n_boot=n_boot if do_b else 0, seed=seed,
        )
        for name, msk, do_b in _sem_slice_masks_np(np, buf_ev)
    }
    return {"tile_temp_val_sel": float(temp), "slices": slices}


def compute_sem_target_baselines_np(
    np: Any, buf_ev: Mapping[str, Any],
    *, defocus_scale_um: float, fl_def_um: float,
    group_hash_ev: Any | None = None, n_boot: int = 400, seed: int = 20_261_225,
) -> dict[str, Any]:
    """Strong zero-ML target-selection baselines on the exact same 4x4 focus boxes."""
    tv = np.asarray(buf_ev["tile_valid16"], dtype=np.int32) > 0
    td = np.asarray(buf_ev["tile_def_um16"], dtype=np.float64)
    ctr = np.asarray(buf_ev["tile_contrast16"], dtype=np.float64)
    n = int(tv.shape[0])
    rng = np.random.default_rng(seed + 17)
    td_noisy = td + rng.normal(0.0, 25.0, size=td.shape)
    grid_d = np.array([math.hypot(r - 1.5, c - 1.5) for r in range(4) for c in range(4)], dtype=np.float64)

    def _score_to_probs(sc: Any) -> Any:
        s = np.where(tv, sc, -1e9)
        s = s - np.max(s, axis=1, keepdims=True)
        w = np.where(tv, np.exp(np.clip(s, -40.0, 0.0)), 0.0)
        p = w / np.maximum(np.sum(w, axis=1, keepdims=True), 1e-12)
        return np.stack([1.0 - p, p, np.zeros_like(p)], axis=-1)

    def _onehot_probs(idx: Any) -> Any:
        p = np.zeros((n, 16), dtype=np.float64)
        p[np.arange(n), idx] = 1.0
        return np.stack([1.0 - p, p, np.zeros_like(p)], axis=-1)

    # Sharp-tile gate for closest-contrast-peak: tiles at >= 25% of box peak contrast.
    c_max = np.max(np.where(tv, ctr, 0.0), axis=1, keepdims=True)
    sharp = tv & (ctr >= 0.25 * np.maximum(c_max, 1e-9))
    sharp = np.where(np.any(sharp, axis=1, keepdims=True), sharp, tv)
    # Closest = largest image-plane extension / defocus.
    idx_max_c = np.argmax(np.where(tv, ctr, -1.0), axis=1)
    idx_close_exact = np.argmax(np.where(sharp, td, -1e9), axis=1)
    idx_close_noisy = np.argmax(np.where(sharp, td_noisy, -1e9), axis=1)
    idx_close_cw = np.argmax(np.where(sharp, td_noisy - 60.0 * grid_d[None, :], -1e9), axis=1)
    ctr_w = np.where(tv, np.exp(-2.0 * grid_d[None, :] ** 2), 0.0)
    ctr_w = ctr_w / np.maximum(ctr_w.sum(axis=1, keepdims=True), 1e-12)
    uni_w = tv.astype(np.float64) / np.maximum(tv.sum(axis=1, keepdims=True), 1.0)

    cands = {
        "zml_max_contrast": _onehot_probs(idx_max_c),
        "zml_closest_contrast_peak_exact_scan": _onehot_probs(idx_close_exact),
        "zml_closest_contrast_peak_noisy_scan": _onehot_probs(idx_close_noisy),
        "zml_center_weighted_closest_peak": _onehot_probs(idx_close_cw),
        "zml_center_spot": np.stack([1.0 - ctr_w, ctr_w, np.zeros_like(ctr_w)], axis=-1),
        "zml_uniform_box": np.stack([1.0 - uni_w, uni_w, np.zeros_like(uni_w)], axis=-1),
        "zml_contrast_soft": _score_to_probs(np.log(np.maximum(ctr, 1e-9))),
    }
    specs = _sem_slice_masks_np(np, buf_ev)
    out: dict[str, Any] = {}
    for bname, pr in cands.items():
        out[bname] = {
            "slices": {
                sn: _eval_tile_selection_np(
                    np, pr, buf_ev, msk, defocus_scale_um=defocus_scale_um,
                    fl_def_um=fl_def_um, group_hash=group_hash_ev,
                    n_boot=n_boot if do_b else 0, seed=seed,
                )
                for sn, msk, do_b in specs
            }
        }
    return out


# ---------------------------------------------------------------------------
# 6. dark_lowtex_2d metrics & DB-120 6,930 mWh battery / 100-shot scorecard
# ---------------------------------------------------------------------------


def compute_dark_lowtex_metrics_np(
    np: Any,
    mu_um: Any,
    sig_cal_um: Any,
    y_um: Any,
    buf_ev: Mapping[str, Any],
    *,
    roi_log_grad_sel: Any,
    profile: Any,
    defocus_scale_um: float,
    fl_def_um: float,
    group_hash_ev: Any | None = None,
    n_boot: int = 400,
    seed: int = 20_261_225,
) -> dict[str, Any]:
    """Evaluate dark (``EV <= -2``) & low-texture no-hunt first-jump metrics.

    Low-texture quantiles (``p25``, ``p10``) are fit strictly on ``val_sel``.
    """
    import af_gate4 as ag4

    gs = np.asarray(roi_log_grad_sel, dtype=np.float64)
    p25 = float(np.percentile(gs, 25.0))
    p10 = float(np.percentile(gs, 10.0))
    ge = np.asarray(buf_ev["roi_log_grad"], dtype=np.float64)
    ev = np.asarray(buf_ev["ev"], dtype=np.float64)
    dk1 = np.asarray(buf_ev["depth_kind"], dtype=np.int32) == 1
    outer = (
        np.asarray(buf_ev["is_outer"], dtype=np.int32) > 0
        if "is_outer" in buf_ev else np.zeros_like(dk1)
    )
    n = int(dk1.size)
    f_min = float(profile.lens.min_f_number)
    crit_def = f_min * float(profile.sensor.coc_crit_um)
    std_def = f_min * float(profile.sensor.coc_std_um)
    fine_um, coarse_um = scan_step_um_for_profile(profile)
    kw = dict(
        defocus_scale_um=defocus_scale_um, fl_def_um=fl_def_um,
        crit_def_um=crit_def, std_def_um=std_def,
        fine_step_um=fine_um, coarse_step_um=coarse_um,
        group_hash=group_hash_ev,
    )
    specs = [
        ("all", np.ones(n, dtype=bool), n_boot),
        ("metric_dk1", dk1, n_boot),
        ("ev_le_m2", dk1 & (ev <= -2.0), n_boot),
        ("ev_m2", dk1 & (np.abs(ev + 2.0) < 0.5), 0),
        ("ev_m4", dk1 & (ev <= -3.5), n_boot),
        ("ev_ge_2", dk1 & (ev >= 2.0), 0),
        ("low_tex_p25", dk1 & (ge <= p25), n_boot),
        ("low_tex_p10", dk1 & (ge <= p10), 0),
        ("dark_and_low_tex", dk1 & (ev <= -2.0) & (ge <= p25), n_boot),
        ("dark_or_low_tex", dk1 & ((ev <= -2.0) | (ge <= p25)), n_boot),
        ("outer_37", dk1 & outer, 0),
        ("dark_outer_37", dk1 & (ev <= -2.0) & outer, 0),
    ]
    if "source_stratum" in buf_ev:
        ss = np.asarray(buf_ev["source_stratum"], dtype=np.int32)
        for sv in sorted(int(v) for v in np.unique(ss)):
            sn = ag4.SOURCE_STRATUM_NAMES.get(sv, f"src_{sv}")
            specs.append((f"src_{sn}", ss == sv, 0))
            specs.append((f"src_{sn}_dark", (ss == sv) & (ev <= -2.0), 0))
    return {
        "low_tex_p25_val_sel": p25,
        "low_tex_p10_val_sel": p10,
        "thresholds_um": {
            "crit_coc": crit_def, "std_coc": std_def,
            "mae_star": MAE_STAR_SAT_PRE2_UM,
            "fine_step_1step": fine_um, "coarse_step": coarse_um,
        },
        "slices": {
            name: _depth_slice_summary_np(np, mu_um, sig_cal_um, y_um, msk, n_boot=nb, seed=seed, **kw)
            for name, msk, nb in specs
        },
    }


def compute_db120_battery_accounting(
    *,
    ml_energy_mj_per_call: float,
    motor_mj_per_shot_s1: float,
    base_af_mj_per_shot: float,
    motor_mj_per_shot_pre: float | None = None,
    s1_calls_per_shot: float = 1.0,
    reframes_per_shot: float = 4.0,
    unshot_reframe_motor_mj: float = 0.0,
    sig_guard_mw: float = 0.5,
    compose_s_per_shot: float = 30.0,
    capacity_mwh: float = DB120_CAPACITY_MWH,
    base_shots_per_charge: float = DB120_BASE_SHOTS_PER_CHARGE,
    active_power_mw: float = 380.0,
    latency_ms: float = 0.0,
) -> dict[str, Any]:
    """Exact GR IV ``DB-120`` (``6,930 mWh``, 250 shots/charge) battery accounting.

    Compares:
    - ``half_press_only``: ``0.0 mW`` idle, ``s1_calls_per_shot`` at shutter half-press.
    - ``event_gated_preview``: 1-shot on settle after each reframe (default 4
      reframes/shot = 1,000 per 250-shot charge) + ``sig_guard_mw`` gyro/scene
      gate over ``compose_s_per_shot`` + closed-loop motor energy.
    - ``continuous_1hz_ref`` & ``continuous_60hz_ref``: un-gated preview
      reference bounds (showing why nonstop polling is avoided).
    """
    if capacity_mwh <= 0.0 or base_shots_per_charge <= 0.0:
        raise ValueError("capacity_mwh and base_shots_per_charge must be > 0")
    if ml_energy_mj_per_call < 0.0 or motor_mj_per_shot_s1 < 0.0 or base_af_mj_per_shot < 0.0:
        raise ValueError("energy terms must be >= 0")
    cap_mj = capacity_mwh * MJ_PER_MWH
    base_shot_mj = cap_mj / base_shots_per_charge  # 99,792 mJ/shot on DB-120
    mot_pre = motor_mj_per_shot_s1 if motor_mj_per_shot_pre is None else motor_mj_per_shot_pre

    def _pack(ml_mj: float, guard_mj: float, mot_mj: float, idle_mw: float) -> dict[str, float]:
        af_tot = ml_mj + guard_mj + mot_mj
        delta = af_tot - base_af_mj_per_shot
        eff_shot_mj = max(1.0, base_shot_mj + delta)
        shots = cap_mj / eff_shot_mj
        return {
            "ml_cpu_mj_per_shot": ml_mj,
            "guard_mj_per_shot": guard_mj,
            "motor_mj_per_shot": mot_mj,
            "af_total_mj_per_shot": af_tot,
            "delta_mj_vs_base": delta,
            "avg_preview_mw": idle_mw,
            "db120_pct_per_shot": 100.0 * af_tot / cap_mj,
            "ml_pct_of_charge_250": 100.0 * (base_shots_per_charge * (ml_mj + guard_mj)) / cap_mj,
            "net_shots_per_charge": shots,
            "delta_shots_per_charge": shots - base_shots_per_charge,
        }

    s1_ml = s1_calls_per_shot * ml_energy_mj_per_call
    ev_ml = reframes_per_shot * ml_energy_mj_per_call
    ev_guard = sig_guard_mw * compose_s_per_shot if ml_energy_mj_per_call > 0.0 else 0.0
    ev_mot = mot_pre + max(0.0, reframes_per_shot - 1.0) * max(0.0, unshot_reframe_motor_mj)
    ev_mw = (ev_ml + ev_guard) / max(compose_s_per_shot, 1e-6)
    c1_ml = compose_s_per_shot * ml_energy_mj_per_call
    c1_mw = ml_energy_mj_per_call  # 1 call/s -> mJ/s == mW
    # 60 Hz continuous bills the larger of single-head duty cycle and per-call
    # energy rate (e.g. multi-head combos), capped at 100% of 1 core.
    duty_60 = min(1.0, max(0.0, latency_ms) * 60.0 / 1000.0) if latency_ms > 0.0 else 0.0
    c60_mw = min(
        active_power_mw,
        max(duty_60 * active_power_mw, 60.0 * ml_energy_mj_per_call),
    )
    c60_ml = c60_mw * compose_s_per_shot
    return {
        "capacity_mwh": capacity_mwh,
        "capacity_mj": cap_mj,
        "base_shots_per_charge": base_shots_per_charge,
        "base_mj_per_shot": base_shot_mj,
        "base_af_mj_per_shot": base_af_mj_per_shot,
        "active_power_mw": active_power_mw,
        "reframes_per_shot": reframes_per_shot,
        "compose_s_per_shot": compose_s_per_shot,
        "half_press_only": _pack(s1_ml, 0.0, motor_mj_per_shot_s1, 0.0),
        "event_gated_preview": _pack(ev_ml, ev_guard, ev_mot, ev_mw),
        "continuous_1hz_ref": _pack(c1_ml, 0.0, mot_pre, c1_mw),
        "continuous_60hz_ref": _pack(c60_ml, 0.0, mot_pre, c60_mw),
    }


def build_shooter_scorecard_row(
    *,
    tier_label: str,
    model_bytes: int,
    peak_sram_bytes: int,
    latency_int8_ms: float,
    p50_ms: float,
    p95_ms: float,
    sharp_rate: float,
    false_lock_rate: float,
    visible_hunt_rate: float,
    wrong_subject_rate: float,
    battery: Mapping[str, Any],
    hv50: float | None = None,
    hv95: float | None = None,
    hv_fl5: float | None = None,
    mae_um: float | None = None,
) -> dict[str, Any]:
    """Format one plain-English per-100-photos shooter & battery row (rates in ``[0, 1]``)."""
    for nm, rv in (
        ("sharp_rate", sharp_rate),
        ("false_lock_rate", false_lock_rate),
        ("visible_hunt_rate", visible_hunt_rate),
        ("wrong_subject_rate", wrong_subject_rate),
    ):
        if not (0.0 <= rv <= 1.0):
            raise ValueError(f"{nm} must be in [0, 1], got {rv}")
    hp = battery["half_press_only"]
    eg = battery["event_gated_preview"]
    return {
        "tier": tier_label,
        "model_bytes": int(model_bytes),
        "model_mb": float(model_bytes) / 1e6,
        "peak_sram_kb": float(peak_sram_bytes) / 1e3,
        "fits_on_chip_5mib": bool(model_bytes + peak_sram_bytes <= ON_CHIP_SRAM_BUDGET_BYTES),
        "latency_int8_ms": float(latency_int8_ms),
        "p50_ms": float(p50_ms),
        "p95_ms": float(p95_ms),
        "sharp_per_100": 100.0 * float(sharp_rate),
        "false_beeps_per_100": 100.0 * float(false_lock_rate),
        "visible_hunts_per_100": 100.0 * float(visible_hunt_rate),
        "wrong_subject_locks_per_100": 100.0 * float(wrong_subject_rate),
        "mj_per_photo_s1": float(hp["af_total_mj_per_shot"]),
        "ml_mj_per_photo_s1": float(hp["ml_cpu_mj_per_shot"]),
        "shots_per_charge_s1": float(hp["net_shots_per_charge"]),
        "delta_shots_s1": float(hp["delta_shots_per_charge"]),
        "mj_per_photo_event_gated": float(eg["af_total_mj_per_shot"]),
        "ml_mj_per_photo_event_gated": float(eg["ml_cpu_mj_per_shot"] + eg["guard_mj_per_shot"]),
        "shots_per_charge_event_gated": float(eg["net_shots_per_charge"]),
        "delta_shots_event_gated": float(eg["delta_shots_per_charge"]),
        "hv50": hv50,
        "hv95": hv95,
        "hv_fl5": hv_fl5,
        "mae_um": mae_um,
    }


def compute_marginal_gain_per_mb(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compute step-to-step diminishing returns per extra MB across ordered tiers."""
    out: list[dict[str, Any]] = []
    for i in range(1, len(rows)):
        a, b = rows[i - 1], rows[i]
        dmb = float(b["model_mb"]) - float(a["model_mb"])
        if dmb <= 1e-9:
            continue
        rec: dict[str, Any] = {
            "from_tier": a["tier"],
            "to_tier": b["tier"],
            "delta_mb": dmb,
            "delta_sharp_per_100": float(b["sharp_per_100"]) - float(a["sharp_per_100"]),
            "sharp_per_100_per_mb": (float(b["sharp_per_100"]) - float(a["sharp_per_100"])) / dmb,
            "delta_false_beeps_per_100": float(b["false_beeps_per_100"]) - float(a["false_beeps_per_100"]),
            "delta_hunts_per_100": float(b["visible_hunts_per_100"]) - float(a["visible_hunts_per_100"]),
            "delta_wrong_subj_per_100": (
                float(b["wrong_subject_locks_per_100"]) - float(a["wrong_subject_locks_per_100"])
            ),
            "delta_p50_ms": float(b["p50_ms"]) - float(a["p50_ms"]),
            "delta_p95_ms": float(b["p95_ms"]) - float(a["p95_ms"]),
        }
        if a.get("mae_um") is not None and b.get("mae_um") is not None:
            dm = float(a["mae_um"]) - float(b["mae_um"])  # positive = improvement
            rec["mae_gain_um"] = dm
            rec["mae_gain_um_per_mb"] = dm / dmb
        if a.get("hv50") is not None and b.get("hv50") is not None:
            dh = float(b["hv50"]) - float(a["hv50"])
            rec["delta_hv50"] = dh
            rec["delta_hv50_per_mb"] = dh / dmb
        out.append(rec)
    return out

