#!/usr/bin/env python3
"""Offline unit tests for `af_dataset.py` (NumPy + optional JAX, zero PyTorch)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tools"))

import af_dataset  # noqa: E402
from af_dataset import AfShardDataset, AfShardReader, ValidMask  # noqa: E402
import label_teachers  # noqa: E402


def _align64(n: int) -> int:
    return (n + 63) & ~63


def _write_shard(
    path: Path,
    *,
    kind: str = "scenenet",
    split: str = "corpus_train",
    camera_id: str = "ricoh_gr4",
    magic: bytes = af_dataset.SHARD_MAGIC,
    schema: str = af_dataset.SHARD_SCHEMA,
    has_phase_sensor: bool | None = None,
    valid_mask_or: int | None = None,
    obs: dict[str, np.ndarray],
    gt: dict[str, np.ndarray],
    meta: dict[str, np.ndarray],
) -> str:
    rev = {v: k for k, v in af_dataset.DTYPE_MAP.items()}
    n = next(iter(meta.values())).shape[0]
    descs: dict[str, dict[str, dict[str, object]]] = {
        "obs_tensors": {},
        "gt_tensors": {},
        "meta_tensors": {},
    }
    blobs: list[tuple[int, bytes]] = []
    cursor = 0
    for gkey, mapping in (("obs_tensors", obs), ("gt_tensors", gt), ("meta_tensors", meta)):
        for name, arr in mapping.items():
            raw = np.ascontiguousarray(arr).tobytes()
            descs[gkey][name] = {
                "dtype": rev[arr.dtype],
                "shape": list(arr.shape),
                "offset": cursor,
                "nbytes": len(raw),
            }
            blobs.append((cursor, raw))
            cursor = _align64(cursor + len(raw))

    hdr: dict[str, object] = {
        "schema": schema,
        "shard_id": path.stem,
        "kind": kind,
        "split": split,
        "camera_id": camera_id,
        "num_samples": n,
        "data_offset": 0,
        "valid_mask_legend": {"image": ValidMask.IMAGE, "metric_depth": ValidMask.METRIC_DEPTH},
        "feature_names": {},
        **descs,
    }
    if has_phase_sensor is not None:
        hdr["has_phase_sensor"] = has_phase_sensor
    if valid_mask_or is not None:
        hdr["valid_mask_or"] = int(valid_mask_or)
    # Fixed-point header length for 64-byte alignment.
    for _ in range(4):
        hb = json.dumps(hdr).encode("utf-8")
        hdr["data_offset"] = _align64(16 + len(hb))
    hb = json.dumps(hdr).encode("utf-8")
    data_off = int(hdr["data_offset"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(magic)
        fh.write(struct.pack("<Q", len(hb)))
        fh.write(hb)
        fh.write(b"\x00" * (data_off - 16 - len(hb)))
        pos = 0
        for off, raw in blobs:
            if off > pos:
                fh.write(b"\x00" * (off - pos))
            fh.write(raw)
            pos = off + len(raw)
        if cursor > pos:
            fh.write(b"\x00" * (cursor - pos))
    return hashlib.sha256(path.read_bytes()).hexdigest()


class AfDatasetTest(unittest.TestCase):
    def test_zero_torch_dependency(self) -> None:
        self.assertNotIn("torch", sys.modules)
        src = (HERE / "af_dataset.py").read_text(encoding="utf-8")
        self.assertNotIn("import torch", src)

    def test_static_shape_padding_partial_shards_and_prefetch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s1 = root / "shards/s1.afds"
            s2 = root / "shards/s2.afds"
            s_bad = root / "shards/corrupt.afds"
            s_part = root / "shards/incomplete.afds.part"
            s_sha = root / "shards/badsha.afds"

            sha1 = _write_shard(
                s1,
                obs={
                    "ycc": np.ones((3, 2, 4), dtype="<u1"),
                    "opt_phase": np.full((3, 4), 7.0, dtype="<f4"),
                },
                gt={"depth": np.array([1.0, 2.0, 3.0], dtype="<f4")},
                meta={
                    "valid_mask": np.array(
                        [
                            ValidMask.IMAGE | ValidMask.METRIC_DEPTH | ValidMask.PHASE_STRIPS,
                            ValidMask.IMAGE,
                            ValidMask.IMAGE | ValidMask.METRIC_DEPTH,
                        ],
                        dtype="<u4",
                    ),
                    "sample_hash": np.array(
                        [
                            0x0001_FFFF_DEAD_BEEF,
                            0x8000_0000_0000_0001,
                            0x1234_5678_9ABC_DEF0,
                        ],
                        dtype="<u8",
                    ),
                },
            )
            # s2 omits optional `opt_phase` tensor -> must be zero-filled with static shape.
            sha2 = _write_shard(
                s2,
                obs={"ycc": np.full((2, 2, 4), 5, dtype="<u1")},
                gt={"depth": np.array([4.0, 5.0], dtype="<f4")},
                meta={
                    "valid_mask": np.array(
                        [ValidMask.IMAGE | ValidMask.METRIC_DEPTH, ValidMask.IMAGE],
                        dtype="<u4",
                    ),
                    "sample_hash": np.array(
                        [0x0001_0000_0000_0002, 0x0000_0003_0000_0004],
                        dtype="<u8",
                    ),
                },
            )
            _write_shard(
                s_sha,
                obs={"ycc": np.zeros((1, 2, 4), dtype="<u1")},
                gt={"depth": np.zeros((1,), dtype="<f4")},
                meta={"valid_mask": np.array([ValidMask.IMAGE], dtype="<u4")},
            )
            s_bad.write_bytes(b"AFDSHD01trunc")
            s_part.write_bytes(b"partial")

            manifest = {
                "schema": af_dataset.MANIFEST_SCHEMA,
                "shards": [
                    {"kind": "scenenet", "split": "corpus_train", "camera_id": "ricoh_gr4", "rel_path": "shards/s1.afds", "sha256": sha1},
                    {"kind": "scenenet", "split": "corpus_train", "camera_id": "ricoh_gr4", "rel_path": "shards/s2.afds", "sha256": sha2},
                    {"kind": "scenenet", "split": "corpus_train", "camera_id": "ricoh_gr4", "rel_path": "shards/missing.afds", "sha256": "0" * 64},
                    {"kind": "scenenet", "split": "corpus_train", "camera_id": "ricoh_gr4", "rel_path": "shards/corrupt.afds"},
                    {"kind": "scenenet", "split": "corpus_train", "camera_id": "ricoh_gr4", "rel_path": "shards/badsha.afds", "sha256": "f" * 64},
                ],
            }
            (root / "corpus_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            ds = AfShardDataset(root, kind="scenenet", verify_sha256=True)
            self.assertEqual(ds.num_shards, 2)
            self.assertEqual(ds.total_samples, 5)
            reasons = {sk.reason for sk in ds.skipped_shards}
            self.assertEqual(reasons, {"missing_shard", "corrupt_shard", "sha256_mismatch"})

            with self.assertRaises(RuntimeError):
                AfShardDataset(root, kind="scenenet", verify_sha256=True, strict=True)

            batches = list(ds.iter_batches(batch_size=4, shuffle=False, prefetch=2))
            self.assertEqual(len(batches), 2)
            for b in batches:
                self.assertEqual(b["obs"]["ycc"].shape, (4, 2, 4))
                self.assertEqual(b["obs"]["opt_phase"].shape, (4, 4))
                self.assertEqual(b["gt"]["depth"].shape, (4,))
                self.assertEqual(b["valid_mask"].shape, (4,))
                self.assertEqual(b["batch_mask"].shape, (4,))
            self.assertTrue(np.all(batches[0]["batch_mask"]))
            # Row 3 of batch 0 came from s2 -> opt_phase zero-filled.
            self.assertTrue(np.all(batches[0]["obs"]["opt_phase"][3] == 0.0))
            # Tail batch: 1 real row + 3 padded rows with batch_mask=False & valid_mask=0.
            self.assertEqual(batches[1]["batch_mask"].tolist(), [True, False, False, False])
            self.assertEqual(batches[1]["valid_mask"][1:].tolist(), [0, 0, 0])

            # drop_last
            self.assertEqual(len(list(ds.iter_batches(batch_size=4, drop_last=True))), 1)

            # obs_only & required_valid_bits
            ds_obs = AfShardDataset(
                [s1, s2, s_part],
                kind="scenenet",
                obs_only=True,
                required_valid_bits=ValidMask.METRIC_DEPTH,
            )
            self.assertEqual({sk.reason for sk in ds_obs.skipped_shards}, {"partial_shard"})
            ob = list(ds_obs.iter_batches(batch_size=4, shuffle=False))
            self.assertEqual(len(ob), 1)
            self.assertNotIn("gt", ob[0])
            self.assertEqual(int(ob[0]["batch_mask"].sum()), 3)
            self.assertTrue(
                np.all(ValidMask.has(ob[0]["valid_mask"][:3], ValidMask.METRIC_DEPTH))
            )

            # Optional JAX single-compile check (no recompilation on padded tail batch).
            try:
                import jax
                import jax.numpy as jnp
            except ImportError:
                jax = None
            if jax is not None:
                traces = 0

                @jax.jit
                def masked_mean(batch):
                    nonlocal traces
                    traces += 1
                    m = ValidMask.has(batch["valid_mask"], ValidMask.METRIC_DEPTH) & batch["batch_mask"]
                    mf = m.astype(jnp.float32)
                    return jnp.sum(batch["gt"]["depth"] * mf) / jnp.maximum(jnp.sum(mf), 1.0)

                dev = jax.devices()[0]
                jbatches = list(
                    ds.iter_batches(
                        batch_size=4, shuffle=False, prefetch=2, to_jax=True, device=dev
                    )
                )
                outs = [float(masked_mean(b)) for b in jbatches]
                self.assertEqual(traces, 1, "jax.jit must compile exactly once across batches")
                self.assertAlmostEqual(outs[0], (1.0 + 3.0 + 4.0) / 3.0, places=5)
                self.assertAlmostEqual(outs[1], 0.0, places=5)
                sh0 = np.asarray(jbatches[0]["meta"]["sample_hash"])
                if not bool(jax.config.read("jax_enable_x64")):
                    self.assertEqual(sh0.shape, (4, 2))
                    self.assertEqual(sh0.dtype, np.uint32)
                    self.assertEqual(int(sh0[0, 0]), 0xDEAD_BEEF)
                    self.assertEqual(int(sh0[0, 1]), 0x0001_FFFF)
                    self.assertEqual(int(sh0[1, 1]), 0x8000_0000)
                else:
                    self.assertEqual(sh0.shape, (4,))
                    self.assertEqual(sh0.dtype, np.uint64)
                    self.assertEqual(int(sh0[0]), 0x0001_FFFF_DEAD_BEEF)

    def test_oracle_token_and_teacher_spdx_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "leak.afds"
            _write_shard(
                p,
                obs={"true_opt_pulse": np.zeros((1, 1), dtype="<f4")},
                gt={},
                meta={"valid_mask": np.array([1], dtype="<u4")},
            )
            with self.assertRaises(ValueError):
                AfShardReader(p)

        label_teachers.validate_teacher_license("depth_anything_v2_vits.onnx", "Apache-2.0")
        with self.assertRaises(ValueError):
            label_teachers.validate_teacher_license("model.onnx", "CC-BY-NC-4.0")
        with self.assertRaises(ValueError):
            label_teachers.validate_teacher_license("depth_anything_v2_vitl.onnx", "Apache-2.0")

    def test_afdshd02_roundtrip_mixed_v1_and_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_v1 = root / "shards/v1.afds"
            p_v2 = root / "shards/v2.afds"
            roi = np.linspace(-0.05, 0.8, 2 * 2 * 64 * 64, dtype="<f2").reshape(2, 2, 64, 64)
            stg = np.ones((2, 2, 4, 4, 16), dtype="<f4") * 0.25
            _write_shard(
                p_v1,
                kind="defocus2",
                obs={"cdaf_seq": np.ones((2, 2, 4), dtype="<f4")},
                gt={"target": np.zeros((2, 8), dtype="<f4")},
                meta={"valid_mask": np.array([ValidMask.IMAGE, ValidMask.IMAGE], dtype="<u4")},
            )
            vm2 = ValidMask.IMAGE | ValidMask.NATIVE_ROI_DFD | ValidMask.SUBTILE_FG_GT
            sha2 = _write_shard(
                p_v2,
                kind="defocus2",
                camera_id="ref_compact_cdaf",
                magic=af_dataset.SHARD_MAGIC_V2,
                schema=af_dataset.SHARD_SCHEMA_V2,
                has_phase_sensor=False,
                valid_mask_or=vm2,
                obs={
                    "cdaf_seq": np.full((2, 2, 4), 2.0, dtype="<f4"),
                    "roi_native_seq": roi,
                    "subtile_dfd_seq": stg,
                },
                gt={
                    "target": np.ones((2, 8), dtype="<f4"),
                    "fg_tiles16": np.ones((2, 4, 4), dtype="<f2"),
                },
                meta={"valid_mask": np.array([vm2, vm2], dtype="<u4")},
            )
            with AfShardReader(p_v2, verify_sha256=sha2) as r2:
                self.assertEqual(r2.schema_version, af_dataset.SHARD_SCHEMA_V2)
                np.testing.assert_array_equal(r2.tensor("obs", "roi_native_seq"), roi)
                np.testing.assert_array_equal(r2.tensor("obs", "subtile_dfd_seq"), stg)

            # Mixed v1 + v2 dataset zero-pads absent v2 tensors on v1 rows.
            ds = AfShardDataset(root, kind="defocus2", split="corpus_train")
            self.assertEqual(ds.num_shards, 2)
            batches = list(ds.iter_batches(batch_size=4, shuffle=False))
            self.assertEqual(len(batches), 1)
            self.assertEqual(batches[0]["obs"]["roi_native_seq"].shape, (4, 2, 64, 64))
            np.testing.assert_array_equal(batches[0]["obs"]["roi_native_seq"][:2], 0.0)
            np.testing.assert_array_equal(batches[0]["obs"]["roi_native_seq"][2:], roi)

            # Magic/schema mismatch rejected.
            p_mis = root / "mismatch.afds"
            _write_shard(
                p_mis,
                magic=af_dataset.SHARD_MAGIC_V2,
                schema=af_dataset.SHARD_SCHEMA,
                obs={"x": np.zeros((1, 1), dtype="<f4")},
                gt={},
                meta={"valid_mask": np.array([1], dtype="<u4")},
            )
            with self.assertRaises(ValueError):
                AfShardReader(p_mis)

            # CDAF-only shard carrying v2 phase tensor or v2 phase valid_mask bit rejected.
            p_cdaf_t = root / "cdaf_phase_tensor.afds"
            _write_shard(
                p_cdaf_t,
                camera_id="ref_compact_cdaf",
                magic=af_dataset.SHARD_MAGIC_V2,
                schema=af_dataset.SHARD_SCHEMA_V2,
                has_phase_sensor=False,
                obs={"phase_left_last": np.zeros((1, 9, 116), dtype="<u4")},
                gt={},
                meta={"valid_mask": np.array([1], dtype="<u4")},
            )
            with self.assertRaises(ValueError):
                AfShardReader(p_cdaf_t)

            p_cdaf_b = root / "cdaf_phase_bit.afds"
            _write_shard(
                p_cdaf_b,
                camera_id="ref_compact_cdaf",
                magic=af_dataset.SHARD_MAGIC_V2,
                schema=af_dataset.SHARD_SCHEMA_V2,
                has_phase_sensor=False,
                valid_mask_or=ValidMask.PHASE_STACK,
                obs={"x": np.zeros((1, 1), dtype="<f4")},
                gt={},
                meta={"valid_mask": np.array([ValidMask.PHASE_STACK], dtype="<u4")},
            )
            with self.assertRaises(ValueError):
                AfShardReader(p_cdaf_b)

            # New v2 oracle tokens rejected in obs.
            for tok in ("z_subj", "row_fg9", "tile_defocus_um16", "pair_opt_rel_pulse", "actual_dp"):
                p_leak = root / f"leak_{tok}.afds"
                _write_shard(
                    p_leak,
                    magic=af_dataset.SHARD_MAGIC_V2,
                    schema=af_dataset.SHARD_SCHEMA_V2,
                    obs={tok: np.zeros((1, 1), dtype="<f4")},
                    gt={},
                    meta={"valid_mask": np.array([1], dtype="<u4")},
                )
                with self.assertRaises(ValueError, msg=tok):
                    AfShardReader(p_leak)


if __name__ == "__main__":
    unittest.main()
