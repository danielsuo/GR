"""Zero-copy, fault-tolerant NumPy / JAX streaming loader for `AFDSHD01` shards.

Dependencies: `numpy` only (plus optional `jax` when `to_jax=True` or
`device=...` is passed). Strictly zero PyTorch dependency.

Key properties:
- **Zero-copy `mmap` reads** of 64-byte-aligned little-endian `AFDSHD01`
  (`.afds`) shards written by `gr-af-data build`.
- **Static-shape batches for `jax.jit`**: every yielded batch has exact leading
  dimension `batch_size` (either zero-padded on the tail with
  `batch["batch_mask"] = False` and `batch["meta"]["valid_mask"] = 0`, or
  dropped via `drop_last=True`), so `jax.jit` never recompiles across batches
  or partial shards.
- **Strict `obs` / `gt` / `meta` separation**: `obs_only=True` omits `gt`
  completely for inference/evaluation; `FORBIDDEN_OBS_TOKENS` are rejected on
  open as defense-in-depth against oracle leakage.
- **Camera-agnostic & missing-data tolerant**: supports any `camera_id`
  (including CDAF-only bodies without phase-strip tensors), skips missing,
  truncated, `.part`, or SHA-256-mismatched shards cleanly (recording counts in
  `dataset.skipped_shards`) unless `strict=True`, and zero-fills optional
  tensors absent from a subset of shards while preserving explicit per-sample
  `valid_mask` bits.
- **Optional background prefetch & `jax.device_put`** via `iter_batches(...,
  prefetch=2, to_jax=True, device=...)`.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import mmap
from pathlib import Path
import queue
import struct
import threading
from typing import Any

import numpy as np

SHARD_MAGIC = b"AFDSHD01"
SHARD_SCHEMA = "af_data_shard_v1"
SHARD_MAGIC_V2 = b"AFDSHD02"
SHARD_SCHEMA_V2 = "af_data_shard_v2"
SHARD_MAGIC_TO_SCHEMA: dict[bytes, str] = {
    SHARD_MAGIC: SHARD_SCHEMA,
    SHARD_MAGIC_V2: SHARD_SCHEMA_V2,
}
MANIFEST_SCHEMA = "af_data_corpus_manifest_v1"

DTYPE_MAP: dict[str, np.dtype[Any]] = {
    "u8": np.dtype("<u1"),
    "u16": np.dtype("<u2"),
    "u32": np.dtype("<u4"),
    "u64": np.dtype("<u8"),
    "i32": np.dtype("<i4"),
    "f16": np.dtype("<f2"),
    "f32": np.dtype("<f4"),
}

PHASE_OBS_TENSORS: frozenset[str] = frozenset({
    "left_sum",
    "right_sum",
    "left_clip",
    "right_clip",
    "zaf_taps49",
    "zaf_taps49_seq",
    "zones",
    "zones_seq",
    "strip_meta",
    "left_stack",
    "right_stack",
    "stack_frame_meta",
    "stack_summary",
    "pair_left_sum",
    "pair_right_sum",
    "pair_left_clip",
    "pair_right_clip",
    "pair_strip_meta",
    "pair_zones",
    "pair_meta",
    "phase_left_last",
    "phase_right_last",
    "phase_left_clip_last",
    "phase_right_clip_last",
    "phase_strip_meta_last",
    "phase_step_idx_last",
})

FORBIDDEN_OBS_TOKENS: tuple[str, ...] = (
    "true_opt",
    "optical_pulse",
    "subject_depth",
    "subject_rel",
    "subj_p",
    "z_subj",
    "bg_rel",
    "phase_gain",
    "cal_offset",
    "backlash",
    "read_noise_scale",
    "tol_",
    "fg_tiles",
    "fg_mask",
    "row_fg",
    "tile_defocus",
    "actual_dp",
    "true_dp",
    "true_p1",
    "pair_opt",
    "face_mask",
    "eye_mask",
    "occlusion_mask",
    "regime",
    "is_bimodal",
    "oracle",
    "target",
    "gt_",
)


class ValidMask:
    """Per-sample `meta["valid_mask"]` bitflags (matches Rust `ValidMask`)."""

    IMAGE = 1 << 0
    METRIC_DEPTH = 1 << 1
    REL_DEPTH = 1 << 2
    TEACHER_DEPTH = 1 << 3
    SYNTH_SURFACE_DEPTH = 1 << 4
    FG_MASK = 1 << 5
    FACE_MASK = 1 << 6
    EYE_MASK = 1 << 7
    OCCLUSION_MASK = 1 << 8
    SPECULAR_MASK = 1 << 9
    NATIVE_RAW = 1 << 10
    EXIF = 1 << 11
    PHASE_STRIPS = 1 << 12
    DUAL_PIXEL = 1 << 13
    TEACHER_SEMANTICS = 1 << 14
    HAS_STEP_PREV1 = 1 << 15
    HAS_STEP_PREV2 = 1 << 16
    DEFOCUS_TARGET = 1 << 17
    NATIVE_ROI_DFD = 1 << 18
    PHASE_STACK = 1 << 19
    PHASE_PAIR_2STEP = 1 << 20
    SUBTILE_FG_GT = 1 << 21

    @staticmethod
    def has(mask: Any, bit: int) -> Any:
        """Returns a boolean mask array (works on both NumPy and JAX arrays)."""
        return (mask & np.uint32(bit)) == np.uint32(bit)


@dataclass(frozen=True)
class SkippedShard:
    path: str
    reason: str
    detail: str


@dataclass(frozen=True)
class TensorSpec:
    dtype: np.dtype[Any]
    tail_shape: tuple[int, ...]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _validate_obs_names(header: Mapping[str, Any]) -> None:
    for name in header.get("obs_tensors", {}):
        lc = name.lower()
        for tok in FORBIDDEN_OBS_TOKENS:
            if tok in lc:
                raise ValueError(f"forbidden oracle token {tok!r} in obs tensor {name!r}")
    for key, cols in header.get("feature_names", {}).items():
        if not key.startswith("obs."):
            continue
        for col in cols:
            lc = str(col).lower()
            for tok in FORBIDDEN_OBS_TOKENS:
                if tok in lc:
                    raise ValueError(
                        f"forbidden oracle token {tok!r} in {key} column {col!r}"
                    )
    if header.get("has_phase_sensor") is False:
        for name in header.get("obs_tensors", {}):
            if name in PHASE_OBS_TENSORS:
                raise ValueError(
                    f"CDAF-only camera {header.get('camera_id')!r} carries phase tensor {name!r}"
                )
        phase_bits = ValidMask.PHASE_STRIPS | ValidMask.PHASE_STACK | ValidMask.PHASE_PAIR_2STEP
        vm_or = int(header.get("valid_mask_or", 0))
        if vm_or & phase_bits:
            raise ValueError(
                f"CDAF-only camera {header.get('camera_id')!r} sets phase bits "
                f"0x{vm_or & phase_bits:x} in valid_mask_or"
            )


def read_shard_header(path: Path) -> tuple[dict[str, Any], int]:
    """Reads and structurally validates an `AFDSHD01`/`AFDSHD02` header and file bounds."""
    size = path.stat().st_size
    if size < 16:
        raise ValueError(f"truncated shard ({size} bytes)")
    with path.open("rb") as fh:
        magic = fh.read(8)
        expected_schema = SHARD_MAGIC_TO_SCHEMA.get(magic)
        if expected_schema is None:
            raise ValueError(f"bad magic {magic!r}")
        (hlen,) = struct.unpack("<Q", fh.read(8))
        if hlen == 0 or hlen > (16 << 20) or 16 + hlen > size:
            raise ValueError(f"invalid header length {hlen} for size {size}")
        header = json.loads(fh.read(hlen).decode("utf-8"))
    if header.get("schema") != expected_schema:
        raise ValueError(
            f"unsupported or mismatched schema {header.get('schema')!r} "
            f"(expected {expected_schema!r} for magic {magic!r})"
        )
    data_offset = int(header["data_offset"])
    if data_offset < 16 + hlen or data_offset > size:
        raise ValueError(f"invalid data_offset {data_offset} for size {size}")
    n = int(header["num_samples"])
    if n < 0:
        raise ValueError(f"negative num_samples {n}")
    _validate_obs_names(header)
    for group in ("obs_tensors", "gt_tensors", "meta_tensors"):
        for name, desc in header.get(group, {}).items():
            dt_key = desc["dtype"]
            if dt_key not in DTYPE_MAP:
                raise ValueError(f"unknown dtype {dt_key!r} for {group}.{name}")
            dt = DTYPE_MAP[dt_key]
            shape = tuple(int(d) for d in desc["shape"])
            if not shape or shape[0] != n or any(d < 0 for d in shape):
                raise ValueError(f"bad shape {shape} (expected leading {n}) for {group}.{name}")
            expected = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
            off = int(desc["offset"])
            nbytes = int(desc["nbytes"])
            if nbytes != expected or off < 0 or data_offset + off + nbytes > size:
                raise ValueError(
                    f"tensor {group}.{name} out of bounds (off={off}, nbytes={nbytes}, "
                    f"expected={expected}, size={size})"
                )
    return header, size


class AfShardReader:
    """Zero-copy read-only `mmap` view over a single `AFDSHD01` shard."""

    def __init__(self, path: str | Path, *, verify_sha256: str | None = None) -> None:
        self.path = Path(path)
        if verify_sha256 is not None:
            got = _sha256_file(self.path)
            if got != verify_sha256.lower():
                raise ValueError(f"sha256 mismatch: got {got}, expected {verify_sha256}")
        self.header, self.file_size = read_shard_header(self.path)
        self.schema_version: str = str(self.header["schema"])
        self.num_samples: int = int(self.header["num_samples"])
        self.camera_id: str = str(self.header["camera_id"])
        self.kind: str = str(self.header["kind"])
        self.split: str = str(self.header["split"])
        self._data_offset: int = int(self.header["data_offset"])
        self._fh = self.path.open("rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)

    def tensor(self, group: str, name: str) -> np.ndarray:
        """Returns a read-only zero-copy NumPy view for `group` in `{obs,gt,meta}`."""
        desc = self.header[f"{group}_tensors"][name]
        dt = DTYPE_MAP[desc["dtype"]]
        shape = tuple(int(d) for d in desc["shape"])
        count = int(np.prod(shape, dtype=np.int64))
        off = self._data_offset + int(desc["offset"])
        arr = np.frombuffer(self._mm, dtype=dt, count=count, offset=off).reshape(shape)
        arr.setflags(write=False)
        return arr

    def has_tensor(self, group: str, name: str) -> bool:
        return name in self.header.get(f"{group}_tensors", {})

    def close(self) -> None:
        if not self._mm.closed:
            self._mm.close()
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> AfShardReader:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


@dataclass
class _ShardRef:
    path: Path
    header: dict[str, Any]
    expected_sha256: str | None = None


@dataclass
class AfShardDataset:
    """Fault-tolerant, static-shape NumPy/JAX streaming dataset over `.afds` shards.

    Accepts one or more corpus root directories (each containing
    `corpus_manifest.json` and/or `shards/**/*.afds`) or a direct list of
    `.afds` paths.
    """

    roots: Sequence[str | Path]
    kind: str
    split: str = "corpus_train"
    camera_id: str | None = None
    obs_only: bool = False
    verify_sha256: bool = False
    strict: bool = False
    required_valid_bits: int = 0
    _shards: list[_ShardRef] = field(default_factory=list, init=False, repr=False)
    skipped_shards: list[SkippedShard] = field(default_factory=list, init=False)
    schema: dict[str, dict[str, TensorSpec]] = field(default_factory=dict, init=False)
    valid_mask_legend: dict[str, int] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if isinstance(self.roots, (str, Path)):
            self.roots = [self.roots]
        self._discover()

    def _record_skip(self, path: Path, reason: str, detail: str) -> None:
        if self.strict:
            raise RuntimeError(f"shard {path}: {reason}: {detail}")
        self.skipped_shards.append(SkippedShard(str(path), reason, detail))

    def _discover(self) -> None:
        candidates: list[tuple[Path, str | None]] = []
        for raw_root in self.roots:
            root = Path(raw_root)
            if not root.exists():
                self._record_skip(root, "missing_root", "path does not exist")
                continue
            if root.is_file():
                if root.name.endswith(".part"):
                    self._record_skip(root, "partial_shard", "ignoring .part file")
                else:
                    candidates.append((root, None))
                continue
            manifest = root / "corpus_manifest.json"
            if manifest.is_file():
                try:
                    m = json.loads(manifest.read_text(encoding="utf-8"))
                    if m.get("schema") != MANIFEST_SCHEMA:
                        raise ValueError(f"bad manifest schema {m.get('schema')!r}")
                    for entry in m.get("shards", []):
                        if entry.get("kind") != self.kind or entry.get("split") != self.split:
                            continue
                        if self.camera_id and entry.get("camera_id") != self.camera_id:
                            continue
                        rel = entry.get("rel_path") or entry.get("path")
                        if not rel:
                            continue
                        candidates.append((root / rel, entry.get("sha256")))
                    continue
                except Exception as exc:  # noqa: BLE001
                    self._record_skip(manifest, "corrupt_manifest", str(exc))
            # Fallback: scan directory tree directly (handles partial/manifest-less subsets).
            scan_dir = root / "shards" if (root / "shards").is_dir() else root
            for p in sorted(scan_dir.rglob("*")):
                if not p.is_file():
                    continue
                if p.name.endswith(".part"):
                    self._record_skip(p, "partial_shard", "ignoring .part file")
                elif p.suffix == ".afds":
                    candidates.append((p, None))

        groups = ("obs", "meta") if self.obs_only else ("obs", "gt", "meta")
        self.schema = {g: {} for g in groups}
        for path, exp_sha in candidates:
            if not path.is_file():
                self._record_skip(path, "missing_shard", "file absent on disk")
                continue
            if self.verify_sha256 and exp_sha:
                try:
                    got = _sha256_file(path)
                except OSError as exc:
                    self._record_skip(path, "io_error", str(exc))
                    continue
                if got != exp_sha.lower():
                    self._record_skip(
                        path, "sha256_mismatch", f"got {got}, expected {exp_sha}"
                    )
                    continue
            try:
                hdr, _ = read_shard_header(path)
            except Exception as exc:  # noqa: BLE001
                self._record_skip(path, "corrupt_shard", str(exc))
                continue
            if hdr.get("kind") != self.kind or hdr.get("split") != self.split:
                continue
            if self.camera_id and hdr.get("camera_id") != self.camera_id:
                continue
            if int(hdr["num_samples"]) == 0:
                continue
            # Merge union schema; reject shape/dtype conflicts on a single tensor name.
            conflict: str | None = None
            for g in groups:
                for name, desc in hdr.get(f"{g}_tensors", {}).items():
                    spec = TensorSpec(
                        dtype=DTYPE_MAP[desc["dtype"]],
                        tail_shape=tuple(int(d) for d in desc["shape"][1:]),
                    )
                    prev = self.schema[g].get(name)
                    if prev is not None and prev != spec:
                        conflict = f"{g}.{name}: {spec} != {prev}"
                        break
                if conflict:
                    break
            if conflict:
                self._record_skip(path, "schema_mismatch", conflict)
                continue
            for g in groups:
                for name, desc in hdr.get(f"{g}_tensors", {}).items():
                    self.schema[g].setdefault(
                        name,
                        TensorSpec(
                            dtype=DTYPE_MAP[desc["dtype"]],
                            tail_shape=tuple(int(d) for d in desc["shape"][1:]),
                        ),
                    )
            for k, v in hdr.get("valid_mask_legend", {}).items():
                self.valid_mask_legend.setdefault(str(k), int(v))
            self._shards.append(_ShardRef(path=path, header=hdr, expected_sha256=exp_sha))

    @property
    def num_shards(self) -> int:
        return len(self._shards)

    @property
    def total_samples(self) -> int:
        """Total sample count across discovered shards (before `required_valid_bits`)."""
        return sum(int(s.header["num_samples"]) for s in self._shards)

    @property
    def camera_ids(self) -> tuple[str, ...]:
        return tuple(sorted({str(s.header["camera_id"]) for s in self._shards}))

    def _alloc_batch(self, batch_size: int) -> dict[str, Any]:
        batch: dict[str, Any] = {
            g: {
                name: np.zeros((batch_size, *spec.tail_shape), dtype=spec.dtype)
                for name, spec in specs.items()
            }
            for g, specs in self.schema.items()
        }
        batch["batch_mask"] = np.zeros((batch_size,), dtype=np.bool_)
        return batch

    def _iter_numpy_batches(
        self,
        *,
        batch_size: int,
        shuffle: bool,
        seed: int,
        drop_last: bool,
        shard_index: int,
        num_workers: int,
        allow_empty: bool,
    ) -> Iterator[dict[str, Any]]:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        if num_workers <= 0 or not (0 <= shard_index < num_workers):
            raise ValueError(f"invalid shard_index={shard_index}/num_workers={num_workers}")
        if not self._shards:
            if allow_empty:
                return
            raise RuntimeError(
                f"no usable shards for kind={self.kind!r} split={self.split!r} "
                f"(skipped={len(self.skipped_shards)})"
            )

        rng = np.random.default_rng(seed)
        order = np.arange(len(self._shards))
        if shuffle:
            rng.shuffle(order)
        order = order[shard_index::num_workers]

        groups = tuple(self.schema.keys())
        cur = self._alloc_batch(batch_size)
        fill = 0
        yielded = 0

        for si in order:
            ref = self._shards[int(si)]
            try:
                reader = AfShardReader(ref.path)
            except Exception as exc:  # noqa: BLE001
                self._record_skip(ref.path, "open_failed", str(exc))
                continue
            try:
                n = reader.num_samples
                if self.required_valid_bits and reader.has_tensor("meta", "valid_mask"):
                    vm = reader.tensor("meta", "valid_mask")
                    req = np.uint32(self.required_valid_bits)
                    idx = np.flatnonzero((vm & req) == req)
                    del vm
                else:
                    idx = np.arange(n, dtype=np.int64)
                if idx.size == 0:
                    continue
                if shuffle:
                    rng.shuffle(idx)

                views = {
                    g: {
                        name: reader.tensor(g, name)
                        for name in self.schema[g]
                        if reader.has_tensor(g, name)
                    }
                    for g in groups
                }
                pos = 0
                while pos < idx.size:
                    take = min(batch_size - fill, idx.size - pos)
                    sel = idx[pos : pos + take]
                    for g in groups:
                        g_dst = cur[g]
                        g_src = views[g]
                        for name, src_arr in g_src.items():
                            g_dst[name][fill : fill + take] = src_arr[sel]
                    cur["batch_mask"][fill : fill + take] = True
                    fill += take
                    pos += take
                    if fill == batch_size:
                        cur["valid_mask"] = cur["meta"].get(
                            "valid_mask", np.zeros((batch_size,), dtype=np.uint32)
                        )
                        yield cur
                        yielded += 1
                        cur = self._alloc_batch(batch_size)
                        fill = 0
                views.clear()
                del views
                if "src_arr" in locals():
                    del src_arr
                if "g_src" in locals():
                    del g_src
            finally:
                reader.close()

        if fill > 0 and not drop_last:
            # Padded tail rows remain zeroed with batch_mask=False and valid_mask=0.
            cur["valid_mask"] = cur["meta"].get(
                "valid_mask", np.zeros((batch_size,), dtype=np.uint32)
            )
            yield cur
            yielded += 1

        if yielded == 0 and not allow_empty:
            raise RuntimeError(
                f"0 batches yielded for kind={self.kind!r} split={self.split!r}"
            )

    def iter_batches(
        self,
        batch_size: int = 64,
        *,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
        shard_index: int = 0,
        num_workers: int = 1,
        prefetch: int = 0,
        to_jax: bool = False,
        device: Any = None,
        allow_empty: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Yields static-shape batch dicts `{obs, [gt], meta, valid_mask, batch_mask}`.

        When `to_jax=True` (or `device is not None`), converts each batch tree
        via `jax.device_put(batch, device)` (or `jax.tree.map(jnp.asarray, ...)`).
        When JAX runs in default 32-bit mode (`jax_enable_x64=False`), any
        `uint64` leaf (e.g. `meta.sample_hash`, `meta.group_hash`) is split
        losslessly into `[..., 2] uint32` (`[lo, hi]`) instead of being silently
        truncated to 32 bits.
        When `prefetch > 0`, produces (and optionally transfers) up to
        `prefetch` batches ahead on a daemon worker thread.
        """
        use_jax = to_jax or (device is not None)
        jax_mod = None
        if use_jax:
            import jax  # type: ignore[import-not-found]

            jax_mod = jax

        def _split_u64_for_x32(leaf: Any) -> Any:
            if isinstance(leaf, np.ndarray) and leaf.dtype == np.uint64:
                lo = (leaf & np.uint64(0xFFFF_FFFF)).astype(np.uint32)
                hi = (leaf >> np.uint64(32)).astype(np.uint32)
                return np.stack((lo, hi), axis=-1)
            return leaf

        def _convert(batch: dict[str, Any]) -> dict[str, Any]:
            if jax_mod is None:
                return batch
            if not bool(jax_mod.config.read("jax_enable_x64")):
                batch = jax_mod.tree.map(_split_u64_for_x32, batch)
            if device is not None:
                return jax_mod.device_put(batch, device)
            return jax_mod.tree.map(jax_mod.numpy.asarray, batch)

        base = self._iter_numpy_batches(
            batch_size=batch_size,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last,
            shard_index=shard_index,
            num_workers=num_workers,
            allow_empty=allow_empty,
        )
        if prefetch <= 0:
            for b in base:
                yield _convert(b)
            return

        q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=prefetch)
        stop = threading.Event()

        def _producer() -> None:
            try:
                for b in base:
                    if stop.is_set():
                        break
                    item = _convert(b)
                    while not stop.is_set():
                        try:
                            q.put(("ok", item), timeout=0.1)
                            break
                        except queue.Full:
                            continue
            except BaseException as exc:  # noqa: BLE001
                q.put(("err", exc))
            finally:
                while not stop.is_set():
                    try:
                        q.put(("done", None), timeout=0.1)
                        break
                    except queue.Full:
                        continue

        t = threading.Thread(target=_producer, name="af-data-prefetch", daemon=True)
        t.start()
        try:
            while True:
                tag, payload = q.get()
                if tag == "done":
                    return
                if tag == "err":
                    raise payload
                yield payload
        finally:
            stop.set()
            t.join(timeout=2.0)
