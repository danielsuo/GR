#!/usr/bin/env python3
"""Fast offline verification suite for af/skills/, af/scripts/, and af/README.md.

Exercises:
  1. Frontmatter, required sections, relative links, <=200-line budget, and
     OSS/clean-room hygiene across all 6 af/skills/*/SKILL.md, af/README.md,
     and af/scripts/* (zero internal paths/hosts, zero 32-bit firmware VAs,
     zero non-JAX training framework imports).
  2. CameraProfile contract across all 7 built-in presets, X-Trans 6x6 CFA,
     interchangeable lens swaps, variable-aperture zoom, fixed-mount rejection,
     and af/profiles/<camera>.toml auto-discovery + strict TOML validation.
  3. fetch_data.sh offline --smoke generation, mock gr-af-data forwarding
     (--sources/--purge-raw), and clear non-zero exit on invalid args.
  4. Shard loader missing-data tolerance (partial valid_mask, custom
     valid_mask_bits, missing shard, .part ignored, corrupt JSON, truncated
     record, NaN/Inf, path traversal, --strict) and fail-closed oracle-leakage
     & holdout-split fences.
  5. AFQW v1 encode/decode (int8/int4/mixed), 8-byte alignment, reload parity,
     CRC-32 bit-flip rejection, and train.py --verify-export (no JAX needed).
  6. Real JAX train.py end-to-end across ricoh_gr4, fuji_x100vi, fuji_xt30iii
     (with xc_15_45mm_ois @ 45 mm), ref_ff_dualpixel, and ref_compact_cdaf,
     covering split_pupil/defocus/scene/moe/auto, int8/int4/mixed STE QAT,
     custom_vjp identity gradient, masked-head zero-gradient invariance,
     deterministic SHA-256, MoE data-per-expert floor warning, and
     multi-device jax.sharding when >= 2 devices are visible.
     (Pass --require-jax to fail instead of skipping when JAX is absent.)
  7. Exact 2D/3D Pareto hypervolume and bench.py / bench.sh end-to-end across
     cameras, ND filter, model microbenchmark, baseline regression diff gate,
     holdout --confirm-holdout-audit guard, and invalid-arg rejections.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import random
import re
import stat
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import af_common as ac  # noqa: E402
import bench  # noqa: E402
import motivate_training as mt  # noqa: E402
import train  # noqa: E402

EXPECTED_SKILLS = (
    "source-data",
    "model-lens-and-camera",
    "build-world",
    "discover-models",
    "train-models",
    "evaluate-and-hillclimb",
)
REQUIRED_SECTIONS = (
    "## Core Formulas & Invariants",
    "## Workflow & Commands",
    "## Worked Examples",
    "## Verification Checklist",
    "## Anti-Patterns",
)
MAX_SKILL_LINES = 200

EXPECTED_CAMERAS = {
    "ricoh_gr4",
    "ricoh_gr3",
    "ricoh_gr3x",
    "fuji_x100vi",
    "fuji_xt30iii",
    "ref_ff_dualpixel",
    "ref_compact_cdaf",
}

MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
HEX_VA_RE = re.compile(r"\b0x[0-9a-fA-F]{8}\b")
HEX_VA_ALLOW = {"0x00000000", "0xffffffff"}
HEX_DUMP_RE = re.compile(r"(?:0x[0-9a-fA-F]{2}\s*,\s*){16,}")
LONG_HEX_RE = re.compile(r"[0-9a-fA-F]{128,}")

# Structural OSS & clean-room hygiene patterns (avoids embedding private literals).
HYGIENE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("internal-corp-domain", re.compile(r"\.(?:corp|internal)\.[a-z]{2,}\b", re.I)),
    ("internal-home-path", re.compile(r"/usr/local/[^/\s]+/home/")),
    ("internal-depot-path", re.compile(r"/(?:/depot)/|/[a-z0-9_-]+/(?:src/files/head|src/cloud|bin/releases|data/r[ow])/")),
    ("internal-workstation-host", re.compile(r"\.c\.[a-z]{3,}\.com\b", re.I)),
    ("internal-shortlink", re.compile(r"\b(?:cl|b)/\d{4,}\b|\bgo/[a-z0-9_-]+")),
    ("internal-uri", re.compile(r"\baux:(?://)|\bartifact:(?://)")),
    ("internal-ticket-id", re.compile(r"\b(?:task|post|kn|goal)-\d{4,}\b")),
    ("internal-bot-host", re.compile(r"\b[a-z]{2,}bot\d+\b", re.I)),
    ("internal-board-name", re.compile(r"\b(?!on-|white-|key-|dash-|mother-|clip-|leader-)[a-z0-9]+-board\b", re.I)),
    ("firmware-token", re.compile(r"\bload_va\b|\bfwdc[0-9a-z_]*\b", re.I)),
    ("legacy-hooks-path", re.compile(r"\baf/hooks\b")),
    ("non-jax-framework", re.compile(r"\b(?:py)?torch\b", re.I)),
)


def _has_jax() -> bool:
    try:
        import jax  # noqa: F401
        import jax.numpy  # noqa: F401
        import numpy  # noqa: F401
    except ImportError:
        return False
    return hasattr(jax, "__version__") and hasattr(jax, "jit")


HAS_JAX = _has_jax()
REQUIRE_JAX = False


def _run_cmd(cmd: list[str], *, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    merged = os.environ.copy()
    merged["PYTHON"] = sys.executable
    if env:
        merged.update(env)
    return subprocess.run(cmd, cwd=REPO_ROOT, env=merged, capture_output=True, text=True, check=False)


def _make_random_layers(arch: ac.ModelArch, seed: int) -> dict[str, ac.LinearLayer]:
    rng = random.Random(seed)
    layers: dict[str, ac.LinearLayer] = {}
    for name, (out_d, in_d) in ac.layer_shapes_for(arch).items():
        lim = math.sqrt(6.0 / (out_d + in_d))
        w = [[rng.uniform(-lim, lim) for _ in range(in_d)] for _ in range(out_d)]
        b = [rng.uniform(-0.05, 0.05) for _ in range(out_d)]
        layers[name] = ac.LinearLayer(w=w, b=b)
    return layers


def _parse_frontmatter(text: str) -> dict[str, str]:
    lines = text.splitlines()
    if len(lines) < 4 or lines[0].strip() != "---":
        raise AssertionError("missing opening YAML frontmatter '---'")
    end = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end = idx
            break
    if end is None:
        raise AssertionError("missing closing YAML frontmatter '---'")
    meta: dict[str, str] = {}
    for line in lines[1:end]:
        if ":" not in line:
            raise AssertionError(f"malformed frontmatter line: {line!r}")
        k, v = line.split(":", 1)
        meta[k.strip()] = v.strip().strip('"').strip("'")
    return meta


def _check_markdown_links(path: Path, text: str) -> None:
    for match in MD_LINK_RE.finditer(text):
        target = match.group(1).strip()
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        rel = target.split("#", 1)[0]
        resolved = (path.parent / rel).resolve()
        if not resolved.exists():
            raise AssertionError(f"broken relative link in {path.relative_to(REPO_ROOT)}: {target}")


def _call_main(fn, argv: list[str]) -> tuple[int, str, str]:
    out_buf, err_buf = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        rc = fn(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


class TestSkillsAndHygiene(unittest.TestCase):
    def test_six_skills_structure_and_links(self) -> None:
        skills_dir = REPO_ROOT / "af" / "skills"
        for name in EXPECTED_SKILLS:
            path = skills_dir / name / "SKILL.md"
            self.assertTrue(path.is_file(), f"missing {path}")
            text = path.read_text("utf-8")
            n_lines = len(text.splitlines())
            self.assertLessEqual(n_lines, MAX_SKILL_LINES, f"{name}: {n_lines} > {MAX_SKILL_LINES} lines")
            meta = _parse_frontmatter(text)
            self.assertEqual(meta.get("name"), name)
            desc = meta.get("description", "")
            self.assertGreaterEqual(len(desc), 80, f"{name}: description too short")
            self.assertIn("Use when", desc, f"{name}: description missing trigger clause")
            self.assertIn("Don't use for", desc, f"{name}: description missing negative trigger")
            for sec in REQUIRED_SECTIONS:
                self.assertIn(sec, text, f"{name}: missing section {sec!r}")
            # Every skill must include worked examples across all 3 camera archetypes.
            for cam in ("ricoh_gr4", "ref_ff_dualpixel", "ref_compact_cdaf"):
                self.assertIn(cam, text, f"{name}: missing worked example for {cam}")
            _check_markdown_links(path, text)

        readme = REPO_ROOT / "af" / "README.md"
        self.assertTrue(readme.is_file())
        rtext = readme.read_text("utf-8")
        _check_markdown_links(readme, rtext)
        for token in (
            "af/core/", "af/vision/", "af/profiles/", "af/data/", "af/hil/",
            "af/scripts/", "af/skills/", "fw/hooks/", "fw/hil/",
            "tether-and-calibrate", "JAX", "fuji_x100vi", "fuji_xt30iii",
        ):
            self.assertIn(token, rtext, f"af/README.md missing {token!r}")

    def test_oss_and_cleanroom_hygiene(self) -> None:
        targets: list[Path] = [REPO_ROOT / "af" / "README.md"]
        for name in EXPECTED_SKILLS:
            targets.append(REPO_ROOT / "af" / "skills" / name / "SKILL.md")
        for p in sorted(SCRIPT_DIR.iterdir()):
            if p.is_file() and p.name != Path(__file__).name and p.suffix not in (".pyc", ".afqw"):
                targets.append(p)

        for path in targets:
            rel = path.relative_to(REPO_ROOT)
            raw = path.read_bytes()
            self.assertNotIn(b"\x00", raw, f"NUL byte in {rel}")
            text = raw.decode("utf-8")
            self.assertIsNone(HEX_DUMP_RE.search(text), f"hex byte dump in {rel}")
            self.assertIsNone(LONG_HEX_RE.search(text), f"long hex blob in {rel}")
            for m in HEX_VA_RE.finditer(text):
                self.assertIn(m.group(0).lower(), HEX_VA_ALLOW, f"32-bit hex VA {m.group(0)} in {rel}")
            for label, pat in HYGIENE_PATTERNS:
                hit = pat.search(text)
                self.assertIsNone(hit, f"hygiene violation [{label}] in {rel}: {hit.group(0) if hit else ''}")


class TestProfilesAndShards(unittest.TestCase):
    def test_builtin_profiles_lenses_and_zoom(self) -> None:
        self.assertEqual(set(ac.BUILTIN_PROFILES), EXPECTED_CAMERAS)
        x100 = ac.load_camera_profile("fuji_x100vi")
        self.assertEqual(x100.sensor.cfa_pattern, ac.CfaPattern.XTRANS_6X6)
        self.assertEqual(x100.stabilization, ac.StabilizationKind.IBIS)
        self.assertAlmostEqual(x100.lens.nd_filter_stops_ev, 4.0)
        self.assertTrue(x100.lens.actuator.is_estimated)
        with self.assertRaises(ac.ProfileError):
            ac.load_camera_profile("fuji_x100vi", lens="xf_23mm_f2")
        with self.assertRaises(ac.ProfileError):
            ac.load_camera_profile("ref_ff_dualpixel", lens="xf_23mm_f2")  # mount mismatch

        xt_prime = ac.load_camera_profile("fuji_xt30iii", lens="xf_23mm_f2")
        self.assertEqual(xt_prime.sensor.cfa_pattern, ac.CfaPattern.XTRANS_6X6)
        self.assertEqual(xt_prime.stabilization, ac.StabilizationKind.NONE)
        xt_15 = ac.load_camera_profile("fuji_xt30iii", lens="xc_15_45mm_ois", focal_length_mm=15.0)
        xt_45 = ac.load_camera_profile("fuji_xt30iii", lens="xc_15_45mm_ois", focal_length_mm=45.0)
        self.assertEqual(xt_15.stabilization, ac.StabilizationKind.LENS_OIS)
        self.assertAlmostEqual(xt_15.lens.min_f_number, 3.5)
        self.assertAlmostEqual(xt_45.lens.min_f_number, 5.6)
        self.assertGreater(xt_45.k_pd_um_per_px(), xt_15.k_pd_um_per_px())
        self.assertGreater(xt_45.half_dof_um(), xt_15.half_dof_um())
        self.assertAlmostEqual(xt_45.at_focal_length(15.0).lens.min_f_number, 3.5)
        with self.assertRaises(ac.ProfileError):
            ac.load_camera_profile("fuji_xt30iii", lens="xc_15_45mm_ois", focal_length_mm=70.0)

        cdaf = ac.load_camera_profile("ref_compact_cdaf")
        self.assertFalse(cdaf.has_phase)
        self.assertEqual(cdaf.k_pd_um_per_px(), 0.0)

    def test_toml_autodiscovery_and_validation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="af_prof_") as td:
            root = Path(td)
            pdir = root / "af" / "profiles"
            pdir.mkdir(parents=True)
            (pdir / "ricoh-gr-iv.toml").write_text(
                'camera_id = "ricoh_gr4"\n[lens]\nfocal_length_mm = 18.5\nfocal_range_mm = [18.5, 18.5]\n',
                "utf-8",
            )
            for key in ("ricoh_gr4", "ricoh-gr-iv"):
                prof = ac.load_camera_profile(key, repo_root=root)
                self.assertAlmostEqual(prof.lens.focal_length_mm, 18.5)
                self.assertFalse(prof.source.startswith("builtin:"))

            bad = pdir / "bad.toml"
            bad.write_text('camera_id = "ricoh_gr4"\n[lens]\nfocal_length_mm = -5.0\n', "utf-8")
            with self.assertRaises(ac.ProfileError):
                ac.load_camera_profile(str(bad))

    def test_fetch_data_smoke_and_wrapper(self) -> None:
        script = str(SCRIPT_DIR / "fetch_data.sh")
        with tempfile.TemporaryDirectory(prefix="af_fetch_") as td:
            out = Path(td) / "smoke"
            res = _run_cmd([
                script, "--camera", "fuji_xt30iii", "--lens", "xc_15_45mm_ois",
                "--focal-length-mm", "45", "--out-dir", str(out),
                "--seed", "7", "--samples", "16", "--smoke", "--purge-raw",
            ])
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertTrue((out / "corpus_manifest.json").is_file())
            self.assertTrue((out / "fetch_report.json").is_file())
            self.assertTrue((out / "fetch_report.md").is_file())
            rep = json.loads((out / "fetch_report.json").read_text("utf-8"))
            self.assertEqual(rep["camera_id"], "fuji_xt30iii")

            # Mock gr-af-data binary verifies exact CLI forwarding & --purge-raw.
            mock = Path(td) / "mock_gr_af_data.sh"
            args_log = Path(td) / "args.txt"
            mock.write_text(
                f"#!/usr/bin/env bash\nprintf '%s\\n' \"$@\" > '{args_log}'\n",
                "utf-8",
            )
            mock.chmod(mock.stat().st_mode | stat.S_IXUSR)
            out2 = Path(td) / "wrapped"
            res2 = _run_cmd([
                script, "--camera", "ricoh_gr4", "--sources", "m1,m2",
                "--out-dir", str(out2), "--seed", "99", "--purge-raw",
                "--gr-af-data-bin", str(mock),
            ])
            self.assertEqual(res2.returncode, 0, res2.stderr)
            got = args_log.read_text("utf-8").splitlines()
            self.assertEqual(
                got,
                ["run", "--camera", "ricoh_gr4", "--out-dir", str(out2),
                 "--seed", "99", "--sources", "m1,m2", "--purge-raw"],
            )

            # Missing --out-dir and unknown camera fail cleanly.
            self.assertNotEqual(_run_cmd([script, "--smoke"]).returncode, 0)
            self.assertNotEqual(
                _run_cmd([script, "--camera", "no_such_cam", "--out-dir", str(out), "--smoke"]).returncode, 0
            )

    def test_missing_data_skips_and_leakage_fences(self) -> None:
        prof = ac.load_camera_profile("ricoh_gr4")
        with tempfile.TemporaryDirectory(prefix="af_shards_") as td:
            d = Path(td) / "data"
            ac.generate_smoke_shards(prof, d, seed=11, num_samples=20, include_partial_masks=True)
            manifest_p = d / "corpus_manifest.json"
            manifest = json.loads(manifest_p.read_text("utf-8"))
            first_rel = manifest["shards"][0]["path"]
            shard_p = d / first_rel
            valid_rec = json.loads(shard_p.read_text("utf-8").splitlines()[0])

            # Inject corrupt JSON, truncated record, NaN defocus, missing shard, .part, and traversal.
            nan_rec = json.loads(json.dumps(valid_rec))
            nan_rec["sample_id"] = "nan_sample"
            nan_rec["gt"]["defocus_um"] = float("nan")
            nan_rec["gt"]["defocus_steps"] = 5.0  # must not mask NaN defocus_um
            nan_rec["valid_mask"] = int(ac.ValidMask.DEFOCUS | ac.ValidMask.PHASE_OBS)
            with shard_p.open("a", encoding="utf-8") as fh:
                fh.write("{not valid json\n")
                fh.write(json.dumps({"sample_id": "trunc", "split": "train"}) + "\n")
                fh.write(json.dumps(nan_rec, allow_nan=True) + "\n")
            (d / "incomplete.jsonl.part").write_text("{}\n", "utf-8")
            manifest["shards"].append({"path": "missing_optional.jsonl"})
            manifest["shards"].append({"path": "../escape.jsonl"})
            manifest_p.write_text(json.dumps(manifest), "utf-8")

            ds = ac.load_shards(d, prof, ac.ModelFamily.MOE, allow_holdout=False, strict=False)
            self.assertGreater(len(ds.train), 0)
            self.assertEqual(ds.shards_missing, 1)
            self.assertGreaterEqual(ds.skip_counts[ac.SkipReason.CORRUPT_JSON.value], 1)
            self.assertGreaterEqual(ds.skip_counts[ac.SkipReason.TRUNCATED_RECORD.value], 1)
            self.assertGreaterEqual(ds.skip_counts[ac.SkipReason.NAN_OR_INF.value], 1)
            self.assertGreaterEqual(ds.skip_counts[ac.SkipReason.MISSING_SHARD.value], 1)
            self.assertGreaterEqual(ds.skip_counts[ac.SkipReason.PARTIAL_SHARD_IGNORED.value], 1)
            self.assertGreaterEqual(ds.skip_counts[ac.SkipReason.INVALID_SCHEMA.value], 1)
            # Partial valid_mask: some optional labels absent across the fixture.
            total_loaded = len(ds.train) + len(ds.val)
            self.assertLess(min(ds.valid_mask_coverage.values()), total_loaded)

            with self.assertRaises(ValueError):
                ac.load_shards(d, prof, ac.ModelFamily.MOE, allow_holdout=False, strict=True)

            # Custom valid_mask_bits remapping.
            rd = Path(td) / "remap"
            rd.mkdir()
            rrec = json.loads(json.dumps(valid_rec))
            rrec["valid_mask"] = (1 << 12) | (1 << 13)
            (rd / "s.jsonl").write_text(json.dumps(rrec) + "\n", "utf-8")
            (rd / "corpus_manifest.json").write_text(json.dumps({
                "valid_mask_bits": {"defocus": 1 << 12, "phase_obs": 1 << 13},
                "shards": [{"path": "s.jsonl"}],
            }), "utf-8")
            rds = ac.load_shards(rd, prof, ac.ModelFamily.SPLIT_PUPIL)
            self.assertEqual(len(rds.train) + len(rds.val), 1)

            # Oracle key inside obs -> exit 3 from train.py.
            ld = Path(td) / "leak"
            ld.mkdir()
            lrec = json.loads(json.dumps(valid_rec))
            lrec["obs"]["true_defocus_um"] = 12.0
            (ld / "s.jsonl").write_text(json.dumps(lrec) + "\n", "utf-8")
            rc, _, err = _call_main(train.main, [
                "--camera", "ricoh_gr4", "--data-dir", str(ld),
                "--out-dir", str(Path(td) / "o1"), "--quiet",
            ])
            self.assertEqual(rc, 3, err)
            self.assertIn("oracle-leakage", err)

            # Holdout record in training dir -> exit 3.
            hd = Path(td) / "hold"
            hd.mkdir()
            hrec = json.loads(json.dumps(valid_rec))
            hrec["split"] = "locked_holdout"
            (hd / "s.jsonl").write_text(json.dumps(hrec) + "\n", "utf-8")
            rc, _, err = _call_main(train.main, [
                "--camera", "ricoh_gr4", "--data-dir", str(hd),
                "--out-dir", str(Path(td) / "o2"), "--quiet",
            ])
            self.assertEqual(rc, 3, err)

            # CDAF-only split_pupil rejected cleanly, or skipped with --allow-empty.
            rc, _, err = _call_main(train.main, [
                "--camera", "ref_compact_cdaf", "--family", "split_pupil",
                "--data-dir", str(d), "--out-dir", str(Path(td) / "o3"), "--quiet",
            ])
            self.assertEqual(rc, 2)
            self.assertIn("phase_detect.kind='none'", err)
            o4 = Path(td) / "o4"
            rc, _, err = _call_main(train.main, [
                "--camera", "ref_compact_cdaf", "--family", "split_pupil",
                "--allow-empty", "--data-dir", str(d), "--out-dir", str(o4), "--quiet",
            ])
            self.assertEqual(rc, 0, err)
            self.assertEqual(json.loads((o4 / "train_report.json").read_text("utf-8"))["status"], "skipped")

            # Custom context still enforces top-level allowlist & phase_gain; NaN --lr rejected.
            with self.assertRaises(ac.OracleLeakageError):
                ac.assert_no_oracle_leakage({"unapproved_field": 1.0}, context="custom")
            with self.assertRaises(ac.OracleLeakageError):
                ac.assert_no_oracle_leakage({"phase_gain": 1.0}, context="nested", top_level=False)
            rc_nan, _, err_nan = _call_main(train.main, [
                "--camera", "ricoh_gr4", "--lr", "nan",
                "--data-dir", str(d), "--out-dir", str(Path(td) / "o5"), "--quiet",
            ])
            self.assertEqual(rc_nan, 2, err_nan)

    def test_afqw_codec_parity_and_crc_rejection(self) -> None:
        prof = ac.load_camera_profile("ricoh_gr4")
        arch = ac.size_model_arch(prof, ac.ModelFamily.MOE, active_params=2000, experts=3, top_k=1)
        fp = _make_random_layers(arch, seed=42)
        x = [math.sin(i * 0.3) for i in range(arch.in_dim)]
        # top_k=1 uses unnormalized Switch gate (router confidence scales output).
        y_base, [e_top] = ac.forward_reference(arch, fp, x)
        fp_boost = dict(fp)
        rb = list(fp["router"].b)
        rb[e_top] += 2.0
        fp_boost["router"] = ac.LinearLayer(w=fp["router"].w, b=rb)
        y_boost, [e_top2] = ac.forward_reference(arch, fp_boost, x)
        self.assertEqual(e_top, e_top2)
        self.assertNotEqual(y_base, y_boost)
        with tempfile.TemporaryDirectory(prefix="af_afqw_") as td:
            for qm in (ac.QuantMode.INT8, ac.QuantMode.INT4, ac.QuantMode.MIXED):
                raw, ql = ac.encode_afqw(prof, arch, qm, fp)
                self.assertEqual(len(raw) % 8, 0)
                self.assertTrue(raw.startswith(ac.AFQW_MAGIC))
                p = Path(td) / f"m_{qm.value}.afqw"
                p.write_bytes(raw)
                loaded = ac.load_afqw(p)
                self.assertEqual(loaded.sha256, hashlib.sha256(raw).hexdigest())
                y_mem = ac.forward_reference(arch, {k: v.dequantize() for k, v in ql.items()}, x)
                y_disk = ac.forward_reference(arch, loaded.dequantized_layers(), x)
                self.assertEqual(y_mem, y_disk)
                if qm == ac.QuantMode.MIXED:
                    self.assertEqual(loaded.quant_layers["stem"].bits, 8)
                    self.assertEqual(loaded.quant_layers["router"].bits, 8)
                    self.assertEqual(loaded.quant_layers["head"].bits, 8)
                    self.assertEqual(loaded.quant_layers["expert_0_fc1"].bits, 4)

                rc, _, err = _call_main(train.main, ["--camera", "ricoh_gr4", "--verify-export", str(p)])
                self.assertEqual(rc, 0, err)
                rc_bad, _, _ = _call_main(train.main, ["--camera", "fuji_x100vi", "--verify-export", str(p)])
                self.assertEqual(rc_bad, 2)

                corrupt = bytearray(raw)
                corrupt[-1] ^= 0x01
                cp = Path(td) / f"bad_{qm.value}.afqw"
                cp.write_bytes(bytes(corrupt))
                with self.assertRaises(ac.ContainerError):
                    ac.load_afqw(cp)


class TestJaxTraining(unittest.TestCase):
    @unittest.skipIf(HAS_JAX, "verifies clean install hint when JAX is absent")
    def test_missing_jax_reports_install_hint(self) -> None:
        if REQUIRE_JAX:
            self.fail("JAX is required (--require-jax) but could not be imported")
        prof = ac.load_camera_profile("ricoh_gr4")
        with tempfile.TemporaryDirectory(prefix="af_nojax_") as td:
            d = Path(td) / "data"
            ac.generate_smoke_shards(prof, d, seed=1, num_samples=12)
            rc, _, err = _call_main(train.main, [
                "--camera", "ricoh_gr4", "--data-dir", str(d),
                "--out-dir", str(Path(td) / "out"), "--epochs", "1", "--quiet",
            ])
            self.assertEqual(rc, 2)
            self.assertIn("af/scripts/requirements.txt", err)

    @unittest.skipUnless(HAS_JAX, "JAX not installed (pass --require-jax to enforce)")
    def test_ste_custom_vjp_identity_gradient(self) -> None:
        import jax
        import jax.numpy as jnp
        import numpy as np

        fq_w, fq_b = train.make_ste_quantizers(jax, jnp)
        w = jnp.array([[0.1, -0.35, 0.7], [-0.2, 0.0, 0.4]], dtype=jnp.float32)
        b = jnp.array([0.123456, -0.5], dtype=jnp.float32)
        gw = jax.grad(lambda t: jnp.sum(fq_w(t, 7.0)))(w)
        gb = jax.grad(lambda t: jnp.sum(fq_b(t)))(b)
        np.testing.assert_allclose(np.asarray(gw), np.ones_like(np.asarray(w)))
        np.testing.assert_allclose(np.asarray(gb), np.ones_like(np.asarray(b)))

    @unittest.skipUnless(HAS_JAX, "JAX not installed (pass --require-jax to enforce)")
    def test_train_e2e_five_cameras_and_determinism(self) -> None:
        import jax

        n_vis = len(jax.devices())
        cases = (
            ("ricoh_gr4", [], "moe", "mixed", ["--experts", "3", "--top-k", "1", "--active-params", "1800"]),
            ("fuji_x100vi", [], "split_pupil", "int8", ["--active-params", "1200", "--qat-start-epoch", "0"]),
            ("fuji_xt30iii", ["--lens", "xc_15_45mm_ois", "--focal-length-mm", "45"], "scene", "int4", ["--active-params", "1200", "--qat-start-epoch", "0"]),
            ("ref_ff_dualpixel", [], "split_pupil", "mixed", ["--active-params", "1200"]),
            ("ref_compact_cdaf", [], "auto", "int8", ["--active-params", "1200", "--qat-start-epoch", "0"]),
        )
        with tempfile.TemporaryDirectory(prefix="af_jax_") as td:
            root = Path(td)
            for idx, (cam, lens_args, fam, quant, extra) in enumerate(cases):
                lens = lens_args[1] if lens_args else None
                f_mm = float(lens_args[3]) if len(lens_args) >= 4 else None
                prof = ac.load_camera_profile(cam, lens=lens, focal_length_mm=f_mm)
                ddir = root / f"data_{cam}"
                ac.generate_smoke_shards(prof, ddir, seed=100 + idx, num_samples=20, include_partial_masks=True)
                if cam == "ricoh_gr4":
                    # Inject a corrupt line and a NaN target into the live training shard.
                    man = json.loads((ddir / "corpus_manifest.json").read_text("utf-8"))
                    sp = ddir / man["shards"][0]["path"]
                    rec = json.loads(sp.read_text("utf-8").splitlines()[0])
                    rec["gt"]["defocus_um"] = float("nan")
                    with sp.open("a", encoding="utf-8") as fh:
                        fh.write("{broken\n")
                        fh.write(json.dumps(rec, allow_nan=True) + "\n")

                odir = root / f"out_{cam}"
                argv = [
                    "--camera", cam, *lens_args, "--family", fam, "--quant", quant,
                    "--data-dir", str(ddir), "--out-dir", str(odir),
                    "--epochs", "4", "--batch-size", "8", "--seed", "20261224",
                    "--quiet", *extra,
                ]
                if cam == "fuji_x100vi":
                    # Exercise the real CLI subprocess entrypoint on one full JAX run.
                    proc = _run_cmd([sys.executable, "-B", str(SCRIPT_DIR / "train.py"), *argv])
                    rc, err = proc.returncode, proc.stderr
                else:
                    rc, _, err = _call_main(train.main, argv)
                self.assertEqual(rc, 0, f"{cam} failed: {err}")
                rep = json.loads((odir / "train_report.json").read_text("utf-8"))
                self.assertEqual(rep["schema_version"], "af-train-report/v1")
                self.assertEqual(rep["status"], "ok")
                self.assertEqual(rep["backend"], "jax")
                self.assertEqual(rep["camera_id"], cam)
                self.assertEqual(rep["num_devices"], n_vis)
                self.assertEqual(rep["sharding"]["num_devices"], n_vis)
                self.assertEqual(rep["sharding"]["padded_batch_size"] % n_vis, 0)
                self.assertFalse(rep["holdout_accessed"])
                self.assertEqual(rep["reload_parity_max_abs_diff"], 0.0)
                self.assertTrue(all(math.isfinite(v) for v in rep["loss_history"]))
                self.assertTrue((odir / "train_report.md").is_file())
                self.assertTrue((odir / "checkpoint.json").is_file())
                loaded = ac.load_afqw(odir / "model.afqw")
                self.assertEqual(loaded.sha256, rep["weights_sha256"])

                if cam == "ricoh_gr4":
                    self.assertGreaterEqual(rep["skip_counts"]["corrupt_json"], 1)
                    self.assertGreaterEqual(rep["skip_counts"]["nan_or_inf"], 1)
                    self.assertGreater(rep["total_params"], rep["active_params"])
                    self.assertTrue(any("data-per-expert floor" in w for w in rep["warnings"]))
                    # Determinism: identical seed yields byte-identical AFQW SHA-256.
                    odir2 = root / "out_gr4_repeat"
                    argv2 = [str(odir2) if a == str(odir) else a for a in argv]
                    rc2, _, err2 = _call_main(train.main, argv2)
                    self.assertEqual(rc2, 0, err2)
                    rep2 = json.loads((odir2 / "train_report.json").read_text("utf-8"))
                    self.assertEqual(rep2["weights_sha256"], rep["weights_sha256"])
                    # top_k=1 router must receive non-zero task-loss gradient
                    # even with zero Switch aux loss and zero weight decay.
                    odir3 = root / "out_gr4_noaux"
                    argv3 = [
                        *(str(odir3) if a == str(odir) else a for a in argv),
                        "--moe-aux-weight", "0", "--weight-decay", "0",
                    ]
                    rc3, _, err3 = _call_main(train.main, argv3)
                    self.assertEqual(rc3, 0, err3)
                    ckpt3 = json.loads((odir3 / "checkpoint.json").read_text("utf-8"))
                    self.assertGreater(max(abs(v) for v in ckpt3["fp32_layers"]["router"]["b"]), 0.0)
                if cam == "ref_compact_cdaf":
                    self.assertEqual(rep["family"], "defocus")
                    self.assertFalse(rep["phase_channel_present"])
                if cam == "fuji_xt30iii":
                    self.assertEqual(rep["lens_id"], "xc_15_45mm_ois")
                    self.assertEqual(rep["stabilization"], "lens_ois")
                    self.assertEqual(rep["cfa_pattern"], "xtrans_6x6")

            # Masked-out head (depth_metric bit cleared) ignores perturbed depth targets.
            prof_g = ac.load_camera_profile("ricoh_gr4")
            base_dir = root / "data_mask_a"
            pert_dir = root / "data_mask_b"
            ac.generate_smoke_shards(prof_g, base_dir, seed=77, num_samples=12)
            pert_dir.mkdir()
            man = json.loads((base_dir / "corpus_manifest.json").read_text("utf-8"))
            sp = base_dir / man["shards"][0]["path"]
            rows_a, rows_b = [], []
            for line in sp.read_text("utf-8").splitlines():
                ra = json.loads(line)
                ra["valid_mask"] &= ~int(ac.ValidMask.DEPTH_METRIC)
                rb = json.loads(json.dumps(ra))
                rb["gt"]["depth_m"] = 999.0
                rows_a.append(json.dumps(ra))
                rows_b.append(json.dumps(rb))
            self.assertGreater(len(rows_a), 0)
            (base_dir / "corpus_manifest.json").unlink()
            for old in base_dir.rglob("*.jsonl"):
                old.unlink()
            (base_dir / "s.jsonl").write_text("\n".join(rows_a) + "\n", "utf-8")
            (pert_dir / "s.jsonl").write_text("\n".join(rows_b) + "\n", "utf-8")
            oa, ob = root / "oa", root / "ob"
            for dd, oo in ((base_dir, oa), (pert_dir, ob)):
                rc, _, err = _call_main(train.main, [
                    "--camera", "ricoh_gr4", "--family", "defocus", "--active-params", "600",
                    "--data-dir", str(dd), "--out-dir", str(oo), "--epochs", "2",
                    "--qat-start-epoch", "0", "--batch-size", "8", "--seed", "3", "--quiet",
                ])
                self.assertEqual(rc, 0, err)
            self.assertEqual((oa / "model.afqw").read_bytes(), (ob / "model.afqw").read_bytes())
            ckpt_a = json.loads((oa / "checkpoint.json").read_text("utf-8"))
            self.assertEqual(ckpt_a["fp32_layers"]["head"]["b"][2], 0.0)


class TestParetoAndBench(unittest.TestCase):
    def test_exact_hypervolume_2d_and_3d(self) -> None:
        # Points (2, 6), (5, 3), dominated (6, 7), outside (12, 1) vs ref (10, 10):
        # [2,5]x[6,10]=12 + [5,10]x[3,10]=35 = 47.
        self.assertAlmostEqual(
            bench.hypervolume_2d([(2.0, 6.0), (5.0, 3.0), (6.0, 7.0), (12.0, 1.0)], 10.0, 10.0),
            47.0,
        )
        # 3D: (2, 6, 4) and (5, 3, 7) vs ref (10, 10, 10):
        # z in [4,7]: 8*4=32 -> 96; z in [7,10]: 47 -> 141; total = 237.
        self.assertAlmostEqual(
            bench.hypervolume_3d([(2.0, 6.0, 4.0), (5.0, 3.0, 7.0), (6.0, 7.0, 8.0)], 10.0, 10.0, 10.0),
            237.0,
        )
        self.assertEqual(bench.hypervolume_2d([], 10.0, 10.0), 0.0)
        self.assertEqual(bench.hypervolume_3d([(10.0, 1.0, 1.0)], 10.0, 10.0, 10.0), 0.0)

    def test_pre_s1_partition_and_lock_gated_hits(self) -> None:
        # uses_pre_s1_motor points stay strictly out of 0-mWh fronts & _pick_canonical.
        raw = {
            "rgbd_2d": {
                "points": [
                    {
                        "family_id": "stock", "config_name": "canonical", "alpha": 0.5,
                        "realism": "nominal", "is_oracle": False, "uses_pre_s1_motor": False,
                        "n_trials": 100, "hit_crit_11_4um_pct": 70.0, "hit_dof_19um_pct": 85.0,
                        "false_lock_30um_pct": 2.0, "p50_ms": 200.0, "p95_ms": 400.0,
                        "post_s1_mwh_per_shot": 0.03, "extra_mwh_per_shot": 0.0,
                    },
                    {
                        "family_id": "frontier_f5", "config_name": "canonical", "alpha": 0.5,
                        "realism": "nominal", "is_oracle": False, "uses_pre_s1_motor": False,
                        "n_trials": 100, "hit_crit_11_4um_pct": 90.0, "hit_dof_19um_pct": 96.0,
                        "false_lock_30um_pct": 0.5, "p50_ms": 100.0, "p95_ms": 250.0,
                        "post_s1_mwh_per_shot": 0.02, "extra_mwh_per_shot": 0.0,
                    },
                    {
                        "family_id": "frontier_f6", "config_name": "canonical", "alpha": 0.5,
                        "realism": "nominal", "is_oracle": False, "uses_pre_s1_motor": True,
                        "n_trials": 100, "hit_crit_11_4um_pct": 99.0, "hit_dof_19um_pct": 99.5,
                        "false_lock_30um_pct": 0.0, "p50_ms": 10.0, "p95_ms": 30.0,
                        "post_s1_mwh_per_shot": 0.01, "extra_mwh_per_shot": 0.05,
                    },
                ],
            },
            "regimes_14": {"points": []},
        }
        pts, _, _, _, meta = bench._parse_gr_sim_pareto_json(raw, "both")
        self.assertEqual(meta["section"], "rgbd_2d")
        self.assertEqual(meta["hit_crit_coc_um"], 11.4)
        self.assertTrue(meta["warnings"])
        par = bench.summarize_pareto(pts, false_lock_cap_pct=1.0)
        self.assertEqual(par["n_deployable_points"], 2)
        self.assertEqual(par["n_pre_s1_excluded"], 1)
        self.assertEqual([m["family_id"] for m in par["front_2d"]], ["frontier_f5"])
        self.assertAlmostEqual(par["hv_2d_norm"], (90.0 * 400.0) / (100.0 * 500.0))
        self.assertEqual(par["pre_s1_motor"]["n_points"], 1)
        self.assertEqual(par["pre_s1_motor"]["front_2d"][0]["family_id"], "frontier_f6")
        picked = bench._pick_canonical(pts, "nominal", want_baseline=False)
        self.assertIsNotNone(picked)
        self.assertEqual(picked["family_id"], "frontier_f5")

        # Unlocked (abstained) analytic episodes never earn hit_crit/hit_std/false_lock.
        for cam, nd_ev in (("ref_compact_cdaf", 0.0), ("fuji_x100vi", 4.0)):
            prof = ac.load_camera_profile(cam)
            unlocked = 0
            for reg in bench.REGIMES_14:
                for sd in range(1000, 1020):
                    ep = bench._run_analytic_episode(
                        prof, reg, family_id="candidate", alpha=0.86, is_dr=True,
                        capture_aperture_f=prof.lens.min_f_number, nd_ev=nd_ev, seed=sd,
                    )
                    if ep["locked"] == 0.0:
                        unlocked += 1
                        self.assertEqual(ep["hit_crit"], 0.0)
                        self.assertEqual(ep["hit_std"], 0.0)
                        self.assertEqual(ep["false_lock"], 0.0)
            self.assertGreater(unlocked, 0, f"expected abstentions on {cam}")

    def test_bench_e2e_and_guards(self) -> None:
        bench_sh = str(SCRIPT_DIR / "bench.sh")
        prof = ac.load_camera_profile("ricoh_gr4")
        arch = ac.size_model_arch(prof, ac.ModelFamily.SPLIT_PUPIL, active_params=1000)
        fp = _make_random_layers(arch, seed=9)
        raw, _ = ac.encode_afqw(prof, arch, ac.QuantMode.MIXED, fp)

        with tempfile.TemporaryDirectory(prefix="af_bench_") as td:
            root = Path(td)
            wp = root / "model.afqw"
            wp.write_bytes(raw)
            cp = root / "checkpoint.json"
            cp.write_text(json.dumps({
                "schema_version": "af-checkpoint/v1",
                "camera_id": "ricoh_gr4",
                "weights_sha256": hashlib.sha256(raw).hexdigest(),
                "fp32_layers": {n: {"w": l.w, "b": l.b} for n, l in fp.items()},
            }), "utf-8")

            b1 = root / "b_gr4"
            res = _run_cmd([
                bench_sh, "--smoke", "--camera", "ricoh_gr4", "--sim-backend", "analytic",
                "--trials-per-regime", "3", "--weights", str(wp), "--checkpoint", str(cp),
                "--out-dir", str(b1), "--seed", "20261224", "--quiet",
            ])
            self.assertEqual(res.returncode, 0, res.stderr)
            rep = json.loads((b1 / "bench_report.json").read_text("utf-8"))
            self.assertEqual(rep["schema_version"], "af-bench-report/v1")
            self.assertEqual(rep["split"], "val")
            self.assertFalse(rep["holdout_audit_confirmed"])
            self.assertEqual(rep["closed_loop"]["backend"], "analytic_reference")
            for realism in ("nominal", "domain_randomized"):
                par = rep["pareto"][realism]
                self.assertGreater(par["hv_2d_norm"], 0.0)
                self.assertLessEqual(par["hv_2d_norm"], 1.0)
                self.assertGreater(par["hv_3d_norm"], 0.0)
                self.assertLessEqual(par["hv_3d_norm"], 1.0)
                self.assertLessEqual(par["hv_2d_capped_norm"], par["hv_2d_norm"])
                self.assertLessEqual(par["hv_3d_capped_norm"], par["hv_3d_norm"])
            mb = rep["model_bench"]
            self.assertIsNotNone(mb)
            self.assertGreater(mb["active_macs"], 0)
            self.assertTrue(mb["fits_ram_budget"])
            self.assertTrue(mb["fits_storage_budget"])
            self.assertTrue(mb["fits_latency_budget"])
            self.assertEqual(mb["reload_parity_max_abs_diff"], 0.0)
            self.assertIsNotNone(mb["quantization_error"])
            md = (b1 / "bench_report.md").read_text("utf-8")
            self.assertIn("|", md)
            self.assertIn("ricoh_gr4", md)

            # Same-seed baseline passes regression gate; artificially inflated baseline triggers exit 1.
            b2 = root / "b_diff_ok"
            rc, _, err = _call_main(bench.main, [
                "--camera", "ricoh_gr4", "--sim-backend", "analytic", "--trials-per-regime", "3",
                "--baseline", str(b1 / "bench_report.json"), "--fail-on-regression",
                "--out-dir", str(b2), "--seed", "20261224", "--quiet",
            ])
            self.assertEqual(rc, 0, err)
            fake_base = json.loads(json.dumps(rep))
            fake_base["pareto"]["nominal"]["hv_2d_norm"] = 0.9999
            fbp = root / "fake_base.json"
            fbp.write_text(json.dumps(fake_base), "utf-8")
            rc_reg, _, err_reg = _call_main(bench.main, [
                "--camera", "ricoh_gr4", "--sim-backend", "analytic", "--trials-per-regime", "3",
                "--baseline", str(fbp), "--max-hv-regression", "0.001", "--fail-on-regression",
                "--out-dir", str(root / "b_diff_fail"), "--seed", "20261224", "--quiet",
            ])
            self.assertEqual(rc_reg, 1, err_reg)

            # Exercise Fuji X100VI (ND), X-T30 III (zoom), FF Dual-Pixel, and CDAF-only.
            for cam_args in (
                ["--camera", "fuji_x100vi", "--nd-engaged"],
                ["--camera", "fuji_xt30iii", "--lens", "xc_15_45mm_ois", "--focal-length-mm", "45"],
                ["--camera", "ref_ff_dualpixel"],
                ["--camera", "ref_compact_cdaf"],
            ):
                od = root / f"b_{cam_args[1]}"
                rc, _, err = _call_main(bench.main, [
                    *cam_args, "--sim-backend", "analytic", "--trials-per-regime", "2",
                    "--presets", "rapid,canonical,precision", "--out-dir", str(od), "--quiet",
                ])
                self.assertEqual(rc, 0, f"{cam_args}: {err}")
                crep = json.loads((od / "bench_report.json").read_text("utf-8"))
                if cam_args[1] == "fuji_x100vi":
                    self.assertAlmostEqual(crep["closed_loop"]["nd_attenuation_ev"], 4.0)
                if cam_args[1] == "fuji_xt30iii":
                    self.assertAlmostEqual(crep["camera"]["min_f_number"], 5.6)
                    self.assertEqual(crep["camera"]["stabilization"], "lens_ois")

            # Holdout & split-hygiene guards.
            rc, _, err = _call_main(bench.main, ["--split", "holdout", "--sim-backend", "analytic"])
            self.assertEqual(rc, 3)
            self.assertIn("--confirm-holdout-audit", err)
            rc, _, _ = _call_main(bench.main, [
                "--split", "holdout", "--confirm-holdout-audit", "--alpha-grid", "0,0.5,1",
                "--sim-backend", "analytic",
            ])
            self.assertEqual(rc, 3)
            rc, _, _ = _call_main(bench.main, ["--split", "val", "--tune", "--sim-backend", "analytic"])
            self.assertEqual(rc, 3)
            rc, _, err = _call_main(bench.main, [
                "--split", "holdout", "--confirm-holdout-audit", "--sim-backend", "analytic",
                "--trials-per-regime", "1", "--presets", "canonical",
                "--out-dir", str(root / "b_hold"), "--quiet",
            ])
            self.assertEqual(rc, 0, err)

            # Invalid args / missing files fail non-zero with clear message.
            rc, _, err = _call_main(bench.main, ["--weights", str(root / "nope.afqw"), "--sim-backend", "none"])
            self.assertEqual(rc, 2)
            self.assertTrue(err.strip())
            rc, _, _ = _call_main(bench.main, ["--sim-backend", "none"])
            self.assertEqual(rc, 2)
            rc, _, _ = _call_main(bench.main, ["--camera", "fuji_x100vi", "--weights", str(wp), "--sim-backend", "none"])
            self.assertEqual(rc, 2)  # camera mismatch
            bad_cp = root / "bad_ckpt.json"
            bad_cp.write_text(json.dumps({"weights_sha256": "0" * 64, "quant_error": {}}), "utf-8")
            rc, _, err = _call_main(bench.main, [
                "--camera", "ricoh_gr4", "--weights", str(wp),
                "--checkpoint", str(bad_cp), "--sim-backend", "none",
            ])
            self.assertEqual(rc, 2)
            self.assertIn("weights_sha256", err)
            rc, _, err = _call_main(bench.main, [
                "--camera", "fuji_x100vi", "--nd-engaged", "--sim-backend", "gr-sim",
                "--gr-sim-bin", str(root / "must_not_probe"),
            ])
            self.assertEqual(rc, 2)
            self.assertIn("overrides", err)
            self.assertEqual(_run_cmd([bench_sh, "--smoke"]).returncode, 2)  # missing --out-dir


class TestMotivateTraining(unittest.TestCase):
    """Offline tests for af/scripts/motivate_training.py (sensitivity, scaling, 6-gate)."""

    def test_laplace_ece_and_vd_slip_billing(self) -> None:
        self.assertEqual(mt.ece_to_laplace_scale(0.0, "over"), 1.0)
        for target in (0.05, 0.15, 0.30):
            s_over = mt.ece_to_laplace_scale(target, "over")
            s_under = mt.ece_to_laplace_scale(target, "under")
            self.assertLess(s_over, 1.0)
            self.assertGreater(s_under, 1.0)
            self.assertAlmostEqual(mt.laplace_scale_to_ece(s_over), target, places=6)
            self.assertAlmostEqual(mt.laplace_scale_to_ece(s_under), target, places=6)
        with self.assertRaises(ValueError):
            mt.ece_to_laplace_scale(0.1, "sideways")

        # Exact ceil() VD-slip billing matching sim/eval/src/pareto.rs.
        t_vd = 16.667
        self.assertEqual(
            mt.compute_ml_billing_ms(0.5, already_billed_ms=0.5, frame_period_ms=t_vd, is_finish=False),
            (0.0, 0.0, 0.0),
        )
        extra, slip, e_mj = mt.compute_ml_billing_ms(
            12.0, already_billed_ms=0.5, frame_period_ms=t_vd, is_finish=False, active_power_mw=400.0
        )
        self.assertAlmostEqual(extra, 11.5)
        self.assertEqual(slip, 0.0)
        self.assertAlmostEqual(e_mj, 4.8)
        extra, slip, _ = mt.compute_ml_billing_ms(
            30.0, already_billed_ms=0.5, frame_period_ms=t_vd, is_finish=False
        )
        self.assertAlmostEqual(extra, 29.5)
        self.assertAlmostEqual(slip, 2.0 * t_vd - 30.0, places=6)
        # Finish tick pays inline extra latency but no next-VD slip.
        extra_f, slip_f, _ = mt.compute_ml_billing_ms(
            30.0, already_billed_ms=0.5, frame_period_ms=t_vd, is_finish=True
        )
        self.assertAlmostEqual(extra_f, 29.5)
        self.assertEqual(slip_f, 0.0)
        # Boundary: just above 2*t_vd slips to 3*t_vd.
        _, slip_2, _ = mt.compute_ml_billing_ms(
            2.0 * t_vd + 0.01, already_billed_ms=0.5, frame_period_ms=t_vd, is_finish=False
        )
        self.assertAlmostEqual(slip_2, t_vd - 0.01, places=6)

    def test_holdout_unconditionally_blocked(self) -> None:
        with tempfile.TemporaryDirectory(prefix="af_mt_guard_") as td:
            root = Path(td)
            for bad_args in (
                ["--camera", "ricoh_gr4", "--mode", "sensitivity", "--split", "holdout", "--out-json", str(root / "o.json")],
                ["--camera", "ricoh_gr4", "--mode", "sensitivity", "--split", "locked_holdout", "--out-json", str(root / "o.json")],
                ["--camera", "ricoh_gr4", "--mode", "sensitivity", "--smoke", "--out-json", str(root / "holdout_out.json")],
                ["--camera", "ricoh_gr4", "--mode", "scaling", "--data-dir", str(root / "holdout"), "--out-json", str(root / "o.json")],
            ):
                rc, _, err = _call_main(mt.main, bad_args)
                self.assertEqual(rc, 2, f"expected exit 2 for {bad_args}, got {rc}")
                self.assertIn("holdout", err.lower())
            # Also reject a precomputed grid JSON that claims holdout_accessed=True.
            bad_grid = root / "bad_grid.json"
            bad_grid.write_text(json.dumps({"split": "val", "holdout_accessed": True}), "utf-8")
            rc, _, err = _call_main(
                mt.main,
                ["--camera", "ricoh_gr4", "--mode", "sensitivity", "--grid-json", str(bad_grid), "--out-json", str(root / "o.json")],
            )
            self.assertEqual(rc, 2)
            self.assertIn("holdout", err.lower())
            # Reject symlink targeting a holdout directory.
            ho_dir = root / "holdout"
            ho_dir.mkdir()
            sym = root / "innocent_alias"
            sym.symlink_to(ho_dir)
            rc, _, err = _call_main(
                mt.main,
                ["--camera", "ricoh_gr4", "--mode", "scaling", "--data-dir", str(sym), "--out-json", str(root / "o.json")],
            )
            self.assertEqual(rc, 2)
            self.assertIn("holdout", err.lower())
            # Reject holdout_accessed on secondary JSONs and cross-camera camera_id mismatches.
            ok_runs = root / "ok_runs.json"
            ok_runs.write_text(json.dumps({"camera_id": "ricoh_gr4", "holdout_accessed": False, "oracle_leakage_violations": 2, "runs": []}), "utf-8")
            ok_runs2 = root / "ok_runs2.json"
            ok_runs2.write_text(json.dumps({"camera_id": "ricoh_gr4", "holdout_accessed": False, "oracle_leakage_violations": 3, "runs": []}), "utf-8")
            wrong_cam = root / "wrong_cam.json"
            wrong_cam.write_text(json.dumps({"camera_id": "ref_compact_cdaf", "split": "val", "holdout_accessed": False, "runs": []}), "utf-8")
            for bad_args, needle in (
                (["--camera", "ricoh_gr4", "--mode", "scaling", "--runs-json", str(ok_runs), "--sensitivity-json", str(bad_grid), "--out-json", str(root / "o.json")], "holdout"),
                (["--camera", "ricoh_gr4", "--mode", "scaling", "--runs-json", str(ok_runs), "--closed-loop-json", str(bad_grid), "--out-json", str(root / "o.json")], "holdout"),
                (["--camera", "ricoh_gr4", "--mode", "scaling", "--runs-json", str(wrong_cam), "--out-json", str(root / "o.json")], "camera_id"),
                (["--camera", "ricoh_gr4", "--mode", "gate", "--sensitivity-json", str(wrong_cam), "--out-json", str(root / "o.json")], "camera_id"),
            ):
                rc, _, err = _call_main(mt.main, bad_args)
                self.assertEqual(rc, 2, f"expected exit 2 for {bad_args}, got {rc}")
                self.assertIn(needle, err.lower())
            # Preserve summed oracle_leakage_violations when merging --runs-json.
            merged_p = root / "merged.json"
            rc, _, err = _call_main(
                mt.main,
                ["--camera", "ricoh_gr4", "--mode", "scaling", "--runs-json", str(ok_runs), "--runs-json", str(ok_runs2), "--bootstrap", "0", "--out-json", str(merged_p)],
            )
            self.assertEqual(rc, 0, err)
            self.assertEqual(json.loads(merged_p.read_text("utf-8"))["oracle_leakage_violations"], 5)
            # No override flag exists on the parser.
            parser = mt.build_parser()
            opts = {opt for act in parser._actions for opt in act.option_strings}
            self.assertFalse(any("holdout" in o for o in opts))

    def test_shapley_exact_efficiency_and_interactions(self) -> None:
        # Synthetic 5-head game: H1 (bit 0) and H2 (bit 1) redundant (-0.04);
        # H2 (bit 1) and H5 (bit 4) synergistic (+0.03).
        base = 0.50
        w = (0.10, 0.08, 0.02, 0.05, 0.04)
        vals: dict[int, float] = {}
        for mask in range(32):
            v = base + sum(w[i] for i in range(5) if (mask >> i) & 1)
            if (mask & 0b00011) == 0b00011:
                v -= 0.04
            if (mask & 0b10010) == 0b10010:
                v += 0.03
            vals[mask] = v
        res = mt.compute_shapley_and_loo(vals)
        self.assertLess(res["efficiency_error"], 1e-12)
        self.assertAlmostEqual(res["shapley"]["H1_split_pupil"], 0.10 - 0.02, places=10)
        self.assertAlmostEqual(res["shapley"]["H2_defocus"], 0.08 - 0.02 + 0.015, places=10)
        self.assertAlmostEqual(res["shapley"]["H5_policy"], 0.04 + 0.015, places=10)
        self.assertAlmostEqual(res["leave_one_out"]["H1_split_pupil"], 0.06, places=10)
        self.assertAlmostEqual(res["pairwise_interaction"]["H1_split_pupil+H2_defocus"], -0.04, places=10)
        self.assertAlmostEqual(res["pairwise_interaction"]["H2_defocus+H5_policy"], 0.03, places=10)

    def test_scaling_law_fit_and_all_five_diagnoses(self) -> None:
        # Exact recovery on L(N, P) = 12 + 400*N^(-0.35) + 600*P^(-0.40).
        ns = (2048, 8192, 32768, 131072)
        ps = (8000, 32000, 128000, 512000)
        pts = [(n, p, 12.0 + 400.0 * (n ** -0.35) + 600.0 * (p ** -0.40)) for n in ns for p in ps]
        fit = mt.fit_scaling_law(pts, n_bootstrap=40, seed=7)
        self.assertGreater(fit["r2"], 0.9999)
        self.assertAlmostEqual(fit["e_inf"], 12.0, delta=0.5)
        self.assertAlmostEqual(fit["alpha"], 0.35, delta=0.03)
        self.assertAlmostEqual(fit["beta"], 0.40, delta=0.03)
        self.assertTrue(fit["data_term_active"])
        self.assertTrue(fit["capacity_term_active"])
        self.assertLessEqual(fit["ci95"]["alpha"][0], fit["ci95"]["alpha"][1])
        self.assertLess(fit["proj_10x_n"], fit["l_hat_at_max"])

        # Flat curve -> alpha=0, beta=0, inactive terms, SATURATED.
        flat_pts = [(n, p, 50.0) for n in ns for p in ps]
        flat = mt.fit_scaling_law(flat_pts, n_bootstrap=20, seed=7)
        self.assertFalse(flat["data_term_active"])
        self.assertFalse(flat["capacity_term_active"])
        self.assertEqual(flat["alpha"], 0.0)
        self.assertEqual(flat["beta"], 0.0)

        hs = {
            "ceiling_1_5ms": {"delta_hv50": 0.08, "delta_hv95": 0.12},
            "breakeven": {
                "mae_um": {"joint": {"value": 25.0}},
                "outlier_rate": {"hv50_fl5": {"value": 0.05}},
                "ece": {"hv50_fl5": {"value": 0.10}},
                "latency_ms_at_ref_mae": {"joint": {"value": 6.0}},
                "latency_ms_at_ceiling": {"joint": {"value": 10.0}},
            },
            "grid": [],
        }
        best_ok = {"val_mae_um": 20.0, "val_ece": 0.03, "val_ece_cal": 0.02, "val_outlier_rate": 0.01, "latency_int8_ms": 1.5}
        small_ok = {"val_mae_um": 45.0, "closed_loop": {"delta_hv50": 0.005}}
        # 1. DATA-BOUND
        d, _ = mt.diagnose_bottleneck(
            mae_fit=fit, best_run=best_ok, smallest_n_run=small_ok, head_sens=hs,
            proj_10x_cl={"delta_hv50": 0.040, "delta_hv50_fl5": 0.040, "delta_hv95": 0.050},
            proj_4x_cl={"delta_hv50": 0.030, "delta_hv50_fl5": 0.030, "delta_hv95": 0.040},
            best_cl={"delta_hv50": 0.025, "delta_hv50_fl5": 0.025, "delta_hv95": 0.030},
            best_cal_cl={"delta_hv50": 0.026, "delta_hv50_fl5": 0.026, "delta_hv95": 0.031},
            smallest_cl={"delta_hv50": 0.005, "delta_hv50_fl5": 0.005, "delta_hv95": 0.005},
        )
        self.assertEqual(d, "DATA-BOUND")
        # 2. CAPACITY-BOUND (capacity term dominates and 4x P stays positive)
        cap_pts = [(n, p, 10.0 + 10.0 * (n ** -0.50) + 5000.0 * (p ** -0.35)) for n in ns for p in ps]
        cap_fit = mt.fit_scaling_law(cap_pts, n_bootstrap=0, seed=7)
        d, _ = mt.diagnose_bottleneck(
            mae_fit=cap_fit, best_run=best_ok, smallest_n_run=small_ok, head_sens=hs,
            proj_10x_cl={"delta_hv50": 0.026, "delta_hv50_fl5": 0.026, "delta_hv95": 0.030},
            proj_4x_cl={"delta_hv50": 0.045, "delta_hv50_fl5": 0.045, "delta_hv95": 0.055},
            best_cl={"delta_hv50": 0.025, "delta_hv50_fl5": 0.025, "delta_hv95": 0.030},
            best_cal_cl={"delta_hv50": 0.025, "delta_hv50_fl5": 0.025, "delta_hv95": 0.030},
            smallest_cl={"delta_hv50": 0.005, "delta_hv50_fl5": 0.005, "delta_hv95": 0.005},
        )
        self.assertEqual(d, "CAPACITY-BOUND")
        # 3. SATURATED
        zcl = {"delta_hv50": 0.0, "delta_hv50_fl5": 0.0, "delta_hv95": 0.0}
        d, _ = mt.diagnose_bottleneck(
            mae_fit=flat, best_run={**best_ok, "val_mae_um": 50.0}, smallest_n_run={**small_ok, "val_mae_um": 50.0},
            head_sens=hs, proj_10x_cl=zcl, proj_4x_cl=zcl,
            best_cl=zcl, best_cal_cl=zcl, smallest_cl=zcl,
        )
        self.assertEqual(d, "SATURATED")
        # 4. OBJECTIVE/CALIBRATION-BOUND (MAE drops >15% while HV stalls & ECE > ECE*)
        d, _ = mt.diagnose_bottleneck(
            mae_fit=fit, best_run={**best_ok, "val_ece": 0.25}, smallest_n_run=small_ok, head_sens=hs,
            proj_10x_cl={"delta_hv50": 0.005, "delta_hv50_fl5": 0.005, "delta_hv95": 0.005},
            proj_4x_cl={"delta_hv50": 0.005, "delta_hv50_fl5": 0.005, "delta_hv95": 0.005},
            best_cl={"delta_hv50": 0.004, "delta_hv50_fl5": -0.020, "delta_hv95": 0.004},
            best_cal_cl={"delta_hv50": 0.020, "delta_hv50_fl5": 0.020, "delta_hv95": 0.025},
            smallest_cl={"delta_hv50": 0.005, "delta_hv50_fl5": 0.005, "delta_hv95": 0.005},
        )
        self.assertEqual(d, "OBJECTIVE/CALIBRATION-BOUND")
        # 5. LATENCY-BOUND (latency exceeds latency_max*)
        d, _ = mt.diagnose_bottleneck(
            mae_fit=fit, best_run={**best_ok, "latency_int8_ms": 18.0}, smallest_n_run=small_ok, head_sens=hs,
            proj_10x_cl={"delta_hv50": -0.02, "delta_hv50_fl5": -0.02, "delta_hv95": -0.02},
            proj_4x_cl={"delta_hv50": -0.05, "delta_hv50_fl5": -0.05, "delta_hv95": -0.05},
            best_cl={"delta_hv50": -0.02, "delta_hv50_fl5": -0.02, "delta_hv95": -0.02},
            best_cal_cl={"delta_hv50": -0.02, "delta_hv50_fl5": -0.02, "delta_hv95": -0.02},
            smallest_cl={"delta_hv50": 0.005, "delta_hv50_fl5": 0.005, "delta_hv95": 0.005},
        )
        self.assertEqual(d, "LATENCY-BOUND")

    def test_mirage_and_six_gate_fail_closed(self) -> None:
        prof = ac.load_camera_profile("ricoh_gr4")
        # Synthetic sensitivity grid exercising calibration & latency mirages + GO/NO-GO gates.
        base = {"hv50": 0.50, "hv50_fl5": 0.45, "hv95": 0.40, "hv3d": 0.30, "canonical": {"false_lock_pct": 2.0, "p50_ms": 120.0}}
        recs = [
            {"head_mode": "H1_split_pupil", "mae_um": 0.0, "outlier_rate": 0.0, "ece": 0.0, "ece_dir": "over", "latency_ms": 1.5,
             "hv50": 0.60, "hv50_fl5": 0.58, "hv95": 0.55, "hv3d": 0.40, "canonical": {"false_lock_pct": 0.5, "p50_ms": 80.0}},
            {"head_mode": "H1_split_pupil", "mae_um": 20.0, "outlier_rate": 0.02, "ece": 0.05, "ece_dir": "over", "latency_ms": 1.5,
             "hv50": 0.56, "hv50_fl5": 0.52, "hv95": 0.48, "hv3d": 0.36, "canonical": {"false_lock_pct": 1.5, "p50_ms": 95.0}},
            {"head_mode": "H1_split_pupil", "mae_um": 40.0, "outlier_rate": 0.02, "ece": 0.05, "ece_dir": "over", "latency_ms": 1.5,
             "hv50": 0.53, "hv50_fl5": 0.49, "hv95": 0.44, "hv3d": 0.33, "canonical": {"false_lock_pct": 2.0, "p50_ms": 105.0}},
            {"head_mode": "H1_split_pupil", "mae_um": 80.0, "outlier_rate": 0.02, "ece": 0.05, "ece_dir": "over", "latency_ms": 1.5,
             "hv50": 0.49, "hv50_fl5": 0.44, "hv95": 0.39, "hv3d": 0.29, "canonical": {"false_lock_pct": 3.0, "p50_ms": 125.0}},
            # 2x better MAE (20->10) with bad ECE/outliers -> calibration mirage!
            {"head_mode": "H1_split_pupil", "mae_um": 10.0, "outlier_rate": 0.20, "ece": 0.30, "ece_dir": "over", "latency_ms": 1.5,
             "hv50": 0.51, "hv50_fl5": 0.30, "hv95": 0.41, "hv3d": 0.31, "canonical": {"false_lock_pct": 12.0, "p50_ms": 92.0}},
            # 2x better MAE (20->10) at 30 ms -> latency mirage!
            {"head_mode": "H1_split_pupil", "mae_um": 10.0, "outlier_rate": 0.02, "ece": 0.05, "ece_dir": "over", "latency_ms": 30.0,
             "hv50": 0.42, "hv50_fl5": 0.38, "hv95": 0.32, "hv3d": 0.24, "canonical": {"false_lock_pct": 1.5, "p50_ms": 180.0}},
            # Reference latency slice point at MAE=20, 30 ms so latency_max* is finite.
            {"head_mode": "H1_split_pupil", "mae_um": 20.0, "outlier_rate": 0.02, "ece": 0.05, "ece_dir": "over", "latency_ms": 30.0,
             "hv50": 0.40, "hv50_fl5": 0.36, "hv95": 0.30, "hv3d": 0.22, "canonical": {"false_lock_pct": 1.5, "p50_ms": 185.0}},
        ]
        coals = []
        for mask in range(32):
            v = 0.50 + (0.08 if (mask & 1) else 0.0)
            coals.append({"suite": "ceiling_s1", "mask": mask, "hv50": v, "hv50_fl5": v, "hv95": v, "hv3d": v})
        sens = mt.analyze_sensitivity_records(
            profile=prof, benchmark_id="synth", backend="synth", split="val",
            baseline_s1=base, baseline_pre_s1=base, records=recs, coalitions=coals,
            coc_crit_um=11.0, coc_fl_um=30.0,
            baseline_meta={"label": "synth", "saturated": True, "marginal_delta_hv": 0.001},
        )
        mtypes = sens["heads"]["H1_split_pupil"]["mirages"]
        self.assertTrue(mtypes["calibration_outlier_2x_mae"]["mirage_triggered"])
        self.assertTrue(mtypes["latency_30ms_2x_mae"]["mirage_triggered"])

        # Synthetic scaling runs + QAT pair for H1.
        runs = []
        for n in (2048, 8192, 32768, 131072):
            for p in (8000, 32000, 128000):
                mae = 15.0 + 1000.0 * (n ** -0.32) + 200.0 * (p ** -0.40)
                runs.append({
                    "run_id": f"sp_{n}_{p}_fp32", "kind": "split_pupil", "arch": "mlp", "features": "rich",
                    "n_train": n, "target_active_params": p, "active_params": p, "total_params": p,
                    "active_macs": p, "num_experts": 1, "top_k": 1, "quant": "fp32", "seed": 1,
                    "val_mae_um": mae, "val_nll": math.log(mae), "val_ece": 0.04, "val_ece_cal": 0.03,
                    "val_outlier_rate": 0.25, "val_confident_outlier_rate": 0.02,
                    "val_confident_outlier_rate_cal": 0.02,
                    "latency_ms": 1.5, "latency_int8_ms": 1.5, "undertrained_flag": False,
                })
        best_fp = runs[-1]
        runs.append({**best_fp, "run_id": "sp_qat", "quant": "int8", "val_mae_um": best_fp["val_mae_um"] * 1.02})
        scal = mt.analyze_scaling_runs(
            profile=prof, runs=runs, sensitivity=sens, closed_loop_overrides=None,
            n_bootstrap=30, seed=1, target_n=2_000_000, target_p=128_000,
        )
        self.assertEqual(scal["outlier_metric"], "confident")
        # Without pre-registration -> NO-GO (G6 fails).
        g_no = mt.evaluate_six_gates(profile=prof, sensitivity=sens, scaling=scal)
        self.assertEqual(g_no["verdicts"]["H1_split_pupil"]["verdict"], "NO-GO")
        self.assertEqual(g_no["verdicts"]["H1_split_pupil"]["gates"]["G6_hygiene_and_prereg"]["status"], "FAIL")
        # With complete pre-registration -> GO.
        prereg = {
            "H1_split_pupil": {
                "failure_regime": "ev_minus3_low_light",
                "target_mae_um": 26.0, "target_ece": 0.03, "target_latency_ms": 1.5,
                "falsification_run": "N=524K single-seed 15 min",
                "compute_budget": "1 accelerator-hour",
                "target_n": 2_000_000, "num_experts": 1, "top_k": 1,
            }
        }
        g_go = mt.evaluate_six_gates(profile=prof, sensitivity=sens, scaling=scal, prereg=prereg)
        self.assertEqual(g_go["verdicts"]["H1_split_pupil"]["verdict"], "GO", g_go["verdicts"]["H1_split_pupil"]["gates"])
        # Unsaturated classical baseline -> G1 PENDING -> NO-GO.
        sens_pend = json.loads(json.dumps(sens))
        sens_pend["baseline_meta"]["saturated"] = False
        g_pend = mt.evaluate_six_gates(profile=prof, sensitivity=sens_pend, scaling=scal, prereg=prereg)
        self.assertEqual(g_pend["verdicts"]["H1_split_pupil"]["verdict"], "NO-GO")
        self.assertEqual(g_pend["verdicts"]["H1_split_pupil"]["gates"]["G1_ceiling_and_saturation"]["status"], "PENDING_CLASSICAL_SATURATION")
        # MoE below 10K/expert -> G6 FAIL -> NO-GO.
        pr_moe = json.loads(json.dumps(prereg))
        pr_moe["H1_split_pupil"].update({"target_n": 32_000, "num_experts": 8})
        g_moe = mt.evaluate_six_gates(profile=prof, sensitivity=sens, scaling=scal, prereg=pr_moe)
        self.assertEqual(g_moe["verdicts"]["H1_split_pupil"]["verdict"], "NO-GO")
        # QAT gap > 10% -> G3 FAIL -> NO-GO.
        scal_bad_q = json.loads(json.dumps(scal))
        scal_bad_q["qat_gaps"][0]["rel_mae_gap"] = 0.18
        g_q = mt.evaluate_six_gates(profile=prof, sensitivity=sens, scaling=scal_bad_q, prereg=prereg)
        self.assertEqual(g_q["verdicts"]["H1_split_pupil"]["verdict"], "NO-GO")
        self.assertEqual(g_q["verdicts"]["H1_split_pupil"]["gates"]["G3_latency_and_qat"]["status"], "FAIL")
        # Missing holdout_accessed on scaling fails closed -> G6 FAIL -> NO-GO.
        scal_no_ho = json.loads(json.dumps(scal))
        del scal_no_ho["holdout_accessed"]
        g_no_ho = mt.evaluate_six_gates(profile=prof, sensitivity=sens, scaling=scal_no_ho, prereg=prereg)
        self.assertEqual(g_no_ho["verdicts"]["H1_split_pupil"]["verdict"], "NO-GO")
        self.assertEqual(g_no_ho["verdicts"]["H1_split_pupil"]["gates"]["G6_hygiene_and_prereg"]["status"], "FAIL")
        # Oversized target_p bills scaled latency/RAM -> G3 FAIL -> NO-GO.
        scal_big_p = mt.analyze_scaling_runs(
            profile=prof, runs=runs, sensitivity=sens, closed_loop_overrides=None,
            n_bootstrap=0, seed=1, target_n=2_000_000, target_p=100_000_000,
        )
        self.assertGreater(
            scal_big_p["fits"]["split_pupil:mlp:rich"]["target_latency_int8_ms"],
            scal_big_p["fits"]["split_pupil:mlp:rich"]["best_latency_int8_ms"],
        )
        g_big_p = mt.evaluate_six_gates(profile=prof, sensitivity=sens, scaling=scal_big_p, prereg=prereg)
        self.assertEqual(g_big_p["verdicts"]["H1_split_pupil"]["gates"]["G3_latency_and_qat"]["status"], "FAIL")
        # Undertrained run -> G4 FAIL -> NO-GO; e_inf_at_pmax CI present.
        fk = "split_pupil:mlp:rich"
        self.assertIn("e_inf_at_pmax", scal["fits"][fk]["mae_fit"]["ci95"])
        scal_ut = json.loads(json.dumps(scal))
        scal_ut["fits"][fk]["undertrained_runs"] = ["sp_131072_128000_fp32"]
        g_ut = mt.evaluate_six_gates(profile=prof, sensitivity=sens, scaling=scal_ut, prereg=prereg)
        self.assertEqual(g_ut["verdicts"]["H1_split_pupil"]["verdict"], "NO-GO")
        self.assertEqual(g_ut["verdicts"]["H1_split_pupil"]["gates"]["G4_scaling_slope"]["status"], "FAIL")

        # G3 filters QAT pairs by num_experts == pr_k & recipe, and prefers delta_hv50_drop_cal.
        self.assertEqual(g_go["verdicts"]["H1_split_pupil"]["disposition"], "MOTIVATED_FOR_OWNER_REVIEW")
        self.assertEqual(g_ut["verdicts"]["H1_split_pupil"]["disposition"], "LOCAL_WIN_SCALING_SATURATED")
        scal_k4_bad = json.loads(json.dumps(scal))
        scal_k4_bad["qat_gaps"].append({
            **scal_k4_bad["qat_gaps"][0],
            "num_experts": 4, "moe_init": "cold", "rel_mae_gap": 0.45,
            "delta_hv50_drop": 0.08, "delta_hv50_drop_cal": 0.08,
        })
        g_k1_ok = mt.evaluate_six_gates(profile=prof, sensitivity=sens, scaling=scal_k4_bad, prereg=prereg)
        self.assertEqual(g_k1_ok["verdicts"]["H1_split_pupil"]["gates"]["G3_latency_and_qat"]["status"], "PASS")
        pr_k4 = json.loads(json.dumps(prereg))
        pr_k4["H1_split_pupil"]["num_experts"] = 4
        g_k4_miss = mt.evaluate_six_gates(profile=prof, sensitivity=sens, scaling=scal, prereg=pr_k4)
        self.assertEqual(g_k4_miss["verdicts"]["H1_split_pupil"]["gates"]["G3_latency_and_qat"]["status"], "FAIL")
        scal_cal_ok = json.loads(json.dumps(scal))
        scal_cal_ok["qat_gaps"][0]["delta_hv50_drop"] = 0.05
        scal_cal_ok["qat_gaps"][0]["delta_hv50_drop_cal"] = 0.001
        g_cal_ok = mt.evaluate_six_gates(profile=prof, sensitivity=sens, scaling=scal_cal_ok, prereg=prereg)
        self.assertEqual(g_cal_ok["verdicts"]["H1_split_pupil"]["gates"]["G3_latency_and_qat"]["status"], "PASS")
        self.assertIn("dhv50_drop_cal", g_cal_ok["verdicts"]["H1_split_pupil"]["gates"]["G3_latency_and_qat"]["detail"])
        scal_cal_ok["qat_gaps"][0]["delta_hv50_drop"] = 0.001
        scal_cal_ok["qat_gaps"][0]["delta_hv50_drop_cal"] = 0.05
        g_cal_bad = mt.evaluate_six_gates(profile=prof, sensitivity=sens, scaling=scal_cal_ok, prereg=prereg)
        self.assertEqual(g_cal_bad["verdicts"]["H1_split_pupil"]["gates"]["G3_latency_and_qat"]["status"], "FAIL")

        # G3 target_p scoping + H3_scene_pre_s1 prefers delta_hv50_drop_pre_s1_cal.
        tp_h1 = int(round(float(scal["fits"][fk]["mae_fit"]["target_p"])))
        scal_ps = json.loads(json.dumps(scal))
        scal_ps["qat_gaps"][0]["target_active_params"] = tp_h1
        scal_ps["qat_gaps"].append({
            **scal_ps["qat_gaps"][0],
            "target_active_params": 8000,
            "delta_hv50_drop_cal": 0.025,
            "rel_mae_gap": 0.02,
        })
        g_ps_ok = mt.evaluate_six_gates(profile=prof, sensitivity=sens, scaling=scal_ps, prereg=prereg)
        self.assertEqual(g_ps_ok["verdicts"]["H1_split_pupil"]["gates"]["G3_latency_and_qat"]["status"], "PASS")
        self.assertIn(f"scope=target_p={tp_h1}", g_ps_ok["verdicts"]["H1_split_pupil"]["gates"]["G3_latency_and_qat"]["detail"])
        # When target_p has no matched QAT pair, fall back to all_p at max_n.
        scal_ps_fb = json.loads(json.dumps(scal_ps))
        scal_ps_fb["qat_gaps"][0]["target_active_params"] = 32000
        g_ps_fb = mt.evaluate_six_gates(profile=prof, sensitivity=sens, scaling=scal_ps_fb, prereg=prereg)
        self.assertEqual(g_ps_fb["verdicts"]["H1_split_pupil"]["gates"]["G3_latency_and_qat"]["status"], "FAIL")
        self.assertIn("scope=all_p", g_ps_fb["verdicts"]["H1_split_pupil"]["gates"]["G3_latency_and_qat"]["detail"])
        # H3_scene_pre_s1 uses delta_hv50_drop_pre_s1_cal from closed_loop_pre_s1_cal overrides.
        sc_runs = [
            {**r, "run_id": r["run_id"].replace("sp_", "sc_"), "kind": "scenenet", "head_mode": "H3_scene_s1"}
            for r in runs
        ]
        sc_fp_id = best_fp["run_id"].replace("sp_", "sc_")
        sc_q8_id = [r["run_id"] for r in sc_runs if r.get("quant") == "int8"][0]
        sc_ov_bad = {
            f"{sc_fp_id}__cal": {"delta_hv50": 0.01, "delta_hv95": 0.02, "delta_hv50_fl5": 0.01},
            f"{sc_q8_id}__cal": {"delta_hv50": 0.01, "delta_hv95": 0.02, "delta_hv50_fl5": 0.01},
            f"{sc_fp_id}__pre_s1_cal": {"delta_hv50": 0.030, "delta_hv95": 0.025, "delta_hv50_fl5": 0.02},
            f"{sc_q8_id}__pre_s1_cal": {"delta_hv50": 0.018, "delta_hv95": 0.020, "delta_hv50_fl5": 0.02},
        }
        sc_sens = json.loads(json.dumps(sens))
        sc_sens["heads"]["H3_scene_s1"] = {**sc_sens["heads"]["H1_split_pupil"], "frontier_partition": "s1_only"}
        sc_sens["heads"]["H3_scene_pre_s1"] = {**sc_sens["heads"]["H1_split_pupil"], "frontier_partition": "pre_s1"}
        sc_scal = mt.analyze_scaling_runs(
            profile=prof, runs=sc_runs, sensitivity=sc_sens, closed_loop_overrides=sc_ov_bad,
            n_bootstrap=0, seed=1, target_n=None, target_p=None,
        )
        self.assertAlmostEqual(sc_scal["qat_gaps"][0]["delta_hv50_drop_pre_s1_cal"], 0.012, places=9)
        g_sc_bad = mt.evaluate_six_gates(profile=prof, sensitivity=sc_sens, scaling=sc_scal, prereg=prereg)
        self.assertEqual(g_sc_bad["verdicts"]["H3_scene_pre_s1"]["gates"]["G3_latency_and_qat"]["status"], "FAIL")
        self.assertIn("dhv50_drop_pre_s1_cal", g_sc_bad["verdicts"]["H3_scene_pre_s1"]["gates"]["G3_latency_and_qat"]["detail"])
        self.assertIn("dhv50_drop_cal", g_sc_bad["verdicts"]["H3_scene_s1"]["gates"]["G3_latency_and_qat"]["detail"])
        sc_scal["qat_gaps"][0]["delta_hv50_drop_pre_s1_cal"] = 0.002
        sc_scal["qat_gaps"][0]["delta_hv50_drop_cal"] = 0.05
        g_sc_ok = mt.evaluate_six_gates(profile=prof, sensitivity=sc_sens, scaling=sc_scal, prereg=prereg)
        self.assertEqual(g_sc_ok["verdicts"]["H3_scene_pre_s1"]["gates"]["G3_latency_and_qat"]["status"], "PASS")
        self.assertIn("dhv50_drop_pre_s1_cal=+0.0020", g_sc_ok["verdicts"]["H3_scene_pre_s1"]["gates"]["G3_latency_and_qat"]["detail"])
        self.assertEqual(g_sc_ok["verdicts"]["H3_scene_s1"]["gates"]["G3_latency_and_qat"]["status"], "FAIL")
        # Extra acquisition latency (K>1 dark stack / forward 2-step pair) carries into 4x-P / target-P.
        acq_runs = [
            {**r, "latency_int8_ms": float(r["latency_int8_ms"]) + 20.0, "mean_extra_stack_ms": 15.0, "mean_extra_pair_ms": 5.0}
            for r in runs
        ]
        scal_acq = mt.analyze_scaling_runs(
            profile=prof, runs=acq_runs, sensitivity=sens, closed_loop_overrides=None,
            n_bootstrap=0, seed=1, target_n=None, target_p=None,
        )
        self.assertGreaterEqual(scal_acq["fits"][fk]["proj_4x_p_latency_int8_ms"], 20.0)
        self.assertGreaterEqual(scal_acq["fits"][fk]["target_latency_int8_ms"], 20.0)

        # eval_slice='metric_dk1', recipe-keyed fits, and cold vs warm_residual MoE coexistence.
        with self.assertRaises(ValueError):
            mt.analyze_scaling_runs(
                profile=prof, runs=runs, sensitivity=sens, closed_loop_overrides=None,
                n_bootstrap=0, seed=1, target_n=None, target_p=None, eval_slice="metric_dk1",
            )
        runs_ext = [
            {
                **r,
                "recipe": "metric_only+student_t+isotonic",
                "val_metric_dk1": {
                    "val_mae_um": r["val_mae_um"] * 0.5,
                    "val_nll": r["val_nll"] - 0.5,
                    "val_ece": 0.05, "val_ece_cal": 0.01,
                    "val_outlier_rate": 0.10,
                    "val_confident_outlier_rate": 0.01,
                    "val_confident_outlier_rate_cal": 0.01,
                },
            }
            for r in runs
        ]
        b_ext = [r for r in runs_ext if r["run_id"] == best_fp["run_id"]][0]
        runs_ext.append({**b_ext, "run_id": "sp_k4_cold", "num_experts": 4, "moe_init": "cold", "total_params": 400_000})
        runs_ext.append({**b_ext, "run_id": "sp_k4_warm", "num_experts": 4, "moe_init": "warm_residual", "total_params": 400_000})
        scal_dk1 = mt.analyze_scaling_runs(
            profile=prof, runs=runs_ext, sensitivity=sens, closed_loop_overrides=None,
            n_bootstrap=0, seed=1, target_n=None, target_p=None, eval_slice="metric_dk1",
        )
        self.assertEqual(scal_dk1["eval_slice"], "metric_dk1")
        fk_ext = "split_pupil:mlp:rich:metric_only+student_t+isotonic"
        self.assertIn(fk_ext, scal_dk1["fits"])
        self.assertAlmostEqual(
            scal_dk1["fits"][fk_ext]["best_val_mae_um"], best_fp["val_mae_um"] * 0.5, places=6
        )
        self.assertEqual(
            sorted((m["num_experts"], m["moe_init"]) for m in scal_dk1["moe_comparisons"]),
            [(4, "cold"), (4, "warm_residual")],
        )

    def test_sigma_calibration_and_afqw_v1_compat(self) -> None:
        self.assertAlmostEqual(ac.student_t_mad_factor(4.0), 1.0, places=12)
        self.assertAlmostEqual(ac.student_t_mad_factor(2.0), math.sqrt(2.0), places=12)
        self.assertLess(ac.student_t_mad_factor(100.0), 1.0)
        with self.assertRaises(ValueError):
            ac.student_t_mad_factor(1.0)
        self.assertEqual(
            [ac.depth_kind_masks_scalar(d, "metric_plus_rel_aux") for d in (0, 1, 2, 3)],
            [(False, False), (True, False), (False, True), (True, False)],
        )
        self.assertEqual(
            [ac.depth_kind_masks_scalar(d, "metric_only", include_teacher=False) for d in (0, 1, 2, 3)],
            [(False, False), (True, False), (False, False), (False, False)],
        )
        # Non-monotone empirical errors -> PAVA isotonic knots must be non-decreasing.
        b_raw = [5.0 + 0.5 * i for i in range(160)]
        errs = [2.0 * b if (i // 20) % 2 == 0 else 0.8 * b for i, b in enumerate(b_raw)]
        cal_t = ac.fit_sigma_calibration(errs, b_raw, mode="temp", fit_split="val_sel")
        self.assertGreater(cal_t.temp, 1.0)
        self.assertLess(cal_t.temp, 2.0)
        cal_i = ac.fit_sigma_calibration(
            errs, b_raw, mode="isotonic", loss_kind="student_t", student_t_df=4.0, fit_split="val_sel"
        )
        self.assertGreaterEqual(len(cal_i.log_b_knots), 2)
        for a, b in zip(cal_i.log_b_cal_knots, cal_i.log_b_cal_knots[1:]):
            self.assertLessEqual(a, b + 1e-12)
        self.assertEqual(ac.SigmaCalibration.from_dict(cal_i.to_dict()).to_dict(), cal_i.to_dict())

        prof = ac.load_camera_profile("ricoh_gr4")
        arch = ac.size_model_arch(prof, ac.ModelFamily.SPLIT_PUPIL, active_params=1024)
        layers = _make_random_layers(arch, seed=19)
        raw_legacy, _ = ac.encode_afqw(prof, arch, ac.QuantMode.INT8, layers)
        raw_default, _ = ac.encode_afqw(prof, arch, ac.QuantMode.INT8, layers, calibration=ac.SigmaCalibration())
        self.assertEqual(raw_legacy, raw_default)
        with self.assertRaises(ac.ContainerError):
            ac.encode_afqw(prof, arch, ac.QuantMode.INT8, layers, feat_norm={"mean": [0.0], "std": [1.0]})
        with self.assertRaises(ac.ContainerError):
            ac.encode_afqw(
                prof, arch, ac.QuantMode.INT8, layers,
                feat_norm={"mean": [0.0] * arch.in_dim, "std": [0.0] * arch.in_dim},
            )
        fnorm = {"mean": [0.1 * i for i in range(arch.in_dim)], "std": [1.0 + 0.01 * i for i in range(arch.in_dim)]}
        raw_cal, _ = ac.encode_afqw(prof, arch, ac.QuantMode.INT8, layers, calibration=cal_i, feat_norm=fnorm)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cal.afqw"
            p.write_bytes(raw_cal)
            loaded = ac.load_afqw(p)
            self.assertEqual(loaded.calibration.to_dict(), cal_i.to_dict())
            self.assertEqual(loaded.feat_norm, fnorm)
            rc, _, err = _call_main(train.main, ["--verify-export", str(p), "--quiet"])
            self.assertEqual(rc, 0, err)

    def test_cli_smoke_gr4_and_cdaf_and_skill_gate(self) -> None:
        skill = (REPO_ROOT / "af" / "skills" / "train-models" / "SKILL.md").read_text("utf-8")
        self.assertIn("## Pre-Scale Saturation & Motivation Gate", skill)
        self.assertIn("motivate_training.py", skill)
        self.assertLessEqual(len(skill.splitlines()), 200)

        with tempfile.TemporaryDirectory(prefix="af_mt_cli_") as td:
            root = Path(td)
            s_gr4 = root / "gr4_sens.json"
            s_md = root / "gr4_sens.md"
            rc, _, err = _call_main(mt.main, [
                "--camera", "ricoh_gr4", "--mode", "sensitivity", "--smoke",
                "--trials-per-regime", "2", "--seed", "11",
                "--out-json", str(s_gr4), "--out-md", str(s_md),
            ])
            self.assertEqual(rc, 0, err)
            d = json.loads(s_gr4.read_text("utf-8"))
            self.assertFalse(d["holdout_accessed"])
            self.assertEqual(d["safety_violations"], 0)
            self.assertEqual(d["slew_undercuts"], 0)
            self.assertEqual(d["heads"]["H3_scene_pre_s1"]["frontier_partition"], "pre_s1")
            self.assertEqual(d["heads"]["H1_split_pupil"]["frontier_partition"], "s1_only")
            self.assertLess(d["heads"]["H1_split_pupil"]["derivatives"]["hv50"]["d_hv_d_latency_ms"], 0.0)
            self.assertIn("Shapley", s_md.read_text("utf-8"))

            # Gate CLI without scaling -> every head NO-GO (UNMEASURED).
            g_out = root / "gate.json"
            rc, _, err = _call_main(mt.main, [
                "--camera", "ricoh_gr4", "--mode", "gate",
                "--sensitivity-json", str(s_gr4), "--out-json", str(g_out),
            ])
            self.assertEqual(rc, 0, err)
            gd = json.loads(g_out.read_text("utf-8"))
            self.assertTrue(all(v["verdict"] == "NO-GO (UNMEASURED)" for v in gd["verdicts"].values()))

            # CDAF-only camera: H1_split_pupil is physically unavailable (0 gain, 0 latency).
            s_cdaf = root / "cdaf_sens.json"
            rc, _, err = _call_main(mt.main, [
                "--camera", "ref_compact_cdaf", "--mode", "sensitivity", "--smoke",
                "--trials-per-regime", "2", "--seed", "11", "--out-json", str(s_cdaf),
            ])
            self.assertEqual(rc, 0, err)
            dc = json.loads(s_cdaf.read_text("utf-8"))
            self.assertEqual(dc["heads"]["H1_split_pupil"]["ceiling_1_5ms"]["delta_hv50"], 0.0)
            self.assertEqual(dc["safety_violations"], 0)

    def test_jax_moe_equivalence_and_qat_smoke(self) -> None:
        if not HAS_JAX:
            if REQUIRE_JAX:
                self.fail("JAX required but not installed")
            self.skipTest("JAX/NumPy not installed")
        import jax
        import jax.numpy as jnp
        import numpy as np

        rng = np.random.default_rng(42)
        d_in = 16
        n_tr, n_va = 64, 32
        x_tr = rng.normal(size=(n_tr, d_in)).astype(np.float32)
        y_tr = (80.0 * x_tr[:, 0] - 40.0 * x_tr[:, 1] + rng.normal(scale=5.0, size=n_tr)).astype(np.float32)
        x_va = rng.normal(size=(n_va, d_in)).astype(np.float32)
        y_va = (80.0 * x_va[:, 0] - 40.0 * x_va[:, 1] + rng.normal(scale=5.0, size=n_va)).astype(np.float32)

        # Verify one-hot einsum top-1 MoE matches exact gather and zeroes unselected expert grads.
        b, k, h = 8, 4, 12
        hs = jnp.asarray(rng.normal(size=(b, h)), dtype=jnp.float32)
        ew = jnp.asarray(rng.normal(size=(k, h, h)), dtype=jnp.float32)
        eb = jnp.asarray(rng.normal(size=(k, h)), dtype=jnp.float32)
        top_i = jnp.asarray([0, 1, 0, 2, 1, 2, 0, 1], dtype=jnp.int32)  # expert 3 unused
        oh = jax.nn.one_hot(top_i, k, dtype=jnp.float32)

        def f_ein(w: Any) -> Any:
            return jnp.einsum("bk,bkh->bh", oh, jnp.einsum("bi,kih->bkh", hs, w) + eb[None, :, :]).sum()

        def f_gat(w: Any) -> Any:
            return (jnp.einsum("bi,bih->bh", hs, w[top_i]) + eb[top_i]).sum()

        ve, ge = jax.value_and_grad(f_ein)(ew)
        vg, gg = jax.value_and_grad(f_gat)(ew)
        np.testing.assert_allclose(np.asarray(ve), np.asarray(vg), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(ge), np.asarray(gg), rtol=1e-5, atol=1e-5)
        self.assertEqual(float(jnp.max(jnp.abs(ge[3]))), 0.0)

        prof = ac.load_camera_profile("ricoh_gr4")
        for k_exp, quant in ((1, "fp32"), (4, "fp32"), (1, "int8")):
            rec = mt._train_one_jax(
                jax=jax, jnp=jnp, np=np, profile=prof,
                kind="split_pupil", features="rich", arch="mlp",
                x_tr=x_tr, y_tr_um=y_tr,
                x_sel=x_va[:16], y_sel_um=y_va[:16],
                x_ev=x_va[16:], y_ev_um=y_va[16:],
                ev_ev=np.zeros(16, dtype=np.float32),
                dk_ev=np.zeros(16, dtype=np.int32),
                img_tr=None, img_sel=None, img_ev=None,
                target_active=1024, num_experts=k_exp, quant=quant,
                seed=7, batch_size=16, total_steps=16,
                defocus_scale_um=100.0, fl_def_um=84.0,
            )
            self.assertTrue(math.isfinite(rec["val_mae_um"]))
            self.assertTrue(math.isfinite(rec["val_nll"]))
            self.assertEqual(rec["quant"], quant)
            self.assertEqual(rec["num_experts"], k_exp)
            self.assertEqual(sum(rec["expert_counts"]), 16)

        # Padded-tail exact expert mask (n_ev=17 != 2048) + warm_residual MoE + val_metric_dk1.
        x_ev17 = rng.normal(size=(17, d_in)).astype(np.float32)
        y_ev17 = (80.0 * x_ev17[:, 0] - 40.0 * x_ev17[:, 1]).astype(np.float32)
        dk_tr = np.array([i % 3 for i in range(n_tr)], dtype=np.int32)
        rec_w = mt._train_one_jax(
            jax=jax, jnp=jnp, np=np, profile=prof,
            kind="split_pupil", features="rich", arch="mlp",
            x_tr=x_tr, y_tr_um=y_tr,
            x_sel=x_va[:16], y_sel_um=y_va[:16],
            x_ev=x_ev17, y_ev_um=y_ev17,
            ev_ev=np.zeros(17, dtype=np.float32),
            dk_ev=np.ones(17, dtype=np.int32),
            img_tr=None, img_sel=None, img_ev=None,
            target_active=1024, num_experts=4, quant="fp32",
            seed=7, batch_size=16, total_steps=16,
            defocus_scale_um=100.0, fl_def_um=84.0,
            dk_tr=dk_tr, dk_sel=np.ones(16, dtype=np.int32),
            depth_policy="metric_plus_rel_aux", loss_kind="student_t",
            sigma_cal="isotonic", moe_init="warm_residual",
        )
        self.assertEqual(sum(rec_w["expert_counts"]), 17)
        self.assertEqual(rec_w["n_train_metric"], int((dk_tr == 1).sum()))
        self.assertEqual(rec_w["n_train_rel_aux"], int((dk_tr == 2).sum()))
        self.assertIsNotNone(rec_w["val_metric_dk1"])
        self.assertEqual(rec_w["val_metric_dk1"]["n_samples"], 17)

    def test_jax_physics_res_and_afds_streaming(self) -> None:
        if not HAS_JAX:
            if REQUIRE_JAX:
                self.fail("JAX required but not installed")
            self.skipTest("JAX/NumPy not installed")
        import jax
        import jax.numpy as jnp
        import numpy as np

        ad = ac.import_af_dataset()
        prof = ac.load_camera_profile("ricoh_gr4")
        rng = np.random.default_rng(123)

        # 1. DepthKind masks + scale-shift-aligned dk2 loss + Student-t outlier robustness.
        dk = np.array([0, 1, 2, 3, 0], dtype=np.int32)
        mm, mr = ac.depth_kind_masks_np(np, dk, "metric_only")
        self.assertEqual(mm.tolist(), [False, True, False, True, False])
        self.assertEqual(mr.tolist(), [False, False, False, False, False])
        mm2, mr2 = ac.depth_kind_masks_np(np, dk, "metric_plus_rel_aux")
        self.assertEqual(mm2.tolist(), [False, True, False, True, False])
        self.assertEqual(mr2.tolist(), [False, False, True, False, False])

        yt = jnp.array([-2.0, -0.5, 0.3, 1.4, 2.8], dtype=jnp.float32)
        pr_aff = 3.5 * yt - 2.0
        l_aff = float(train.scale_shift_aligned_loss_jax(jnp, pr_aff, yt, jnp.ones_like(yt)))
        self.assertLess(l_aff, 1e-2)
        l_one, g_one = jax.value_and_grad(
            lambda p: train.scale_shift_aligned_loss_jax(jnp, p, yt, jnp.array([1.0, 0.0, 0.0, 0.0, 0.0]))
        )(pr_aff)
        self.assertEqual(float(l_one), 0.0)
        self.assertTrue(bool(jnp.all(jnp.isfinite(g_one))))

        g_lap = abs(float(jax.grad(
            lambda m: train.heteroscedastic_nll_jax(jnp, m, jnp.float32(0.0), jnp.float32(0.0), loss_kind="laplace")
        )(jnp.float32(50.0))))
        g_st = abs(float(jax.grad(
            lambda m: train.heteroscedastic_nll_jax(
                jnp, m, jnp.float32(0.0), jnp.float32(0.0), loss_kind="student_t", student_t_df=4.0
            )
        )(jnp.float32(50.0))))
        self.assertLess(g_st, 0.25 * g_lap)

        # 2. Multi-scale ZNCC recovers known sub-pixel shift (R[x+d] ~ L[x]).
        w = 116
        xs = np.arange(w, dtype=np.float64)
        base_sig = lambda t: 500.0 + 180.0 * np.sin(0.23 * t) + 120.0 * np.cos(0.51 * t + 0.7) + 90.0 * np.sin(0.11 * t)
        k_pd = 32.0
        for d_true in (3.25, -2.5):
            ls = np.broadcast_to(base_sig(xs)[None, None, :], (1, 9, w)).astype(np.uint32)
            rs = np.broadcast_to(base_sig(xs - d_true)[None, None, :], (1, 9, w)).astype(np.uint32)
            sm = np.array([[int(k_pd * 64), 1023, 0, 0x1FF, w, 96, 10, 20, 3, 3, 1, 1]], dtype=np.uint16)
            zn = ac.compute_multiscale_zncc_np(
                np, ls, rs, np.zeros((1, 9, 4), np.uint32), np.zeros((1, 9, 4), np.uint32), sm,
                fallback_k_pd=k_pd, defocus_scale_um=100.0, include_spatial=True,
            )
            self.assertLess(abs(float(zn["zncc_b1_mu_um"][0]) - d_true * k_pd), 0.35 * k_pd)
            self.assertEqual(zn["spatial"].shape, (1, w, 20))

        # 3. Closed-form 3-frame Lorentzian DfD recovers synthetic peak.
        for z_star in (45.0, -60.0):
            zr = np.array([[-80.0, -40.0, 0.0]], dtype=np.float64)
            wh = np.full((1, 3), 40.0)
            wl = np.full((1, 3), 100.0)
            fh = 1.0 / (1.0 + ((zr - z_star) / wh) ** 2)
            fl = 1.0 / (1.0 + ((zr - z_star) / wl) ** 2)
            dfd = ac.solve_lorentzian_dfd_np(
                np, zr, fh, np.full((1, 3), 1e-4), fl, np.full((1, 3), 1e-4), wh, wl,
                defocus_scale_um=100.0,
            )
            self.assertLess(abs(float(dfd["anchor_mu_um"][0]) - z_star), 15.0)

        # 4. Strict phase-zeroing invariance for defocus2, defocus3, scenenet + zero-init parity.
        n = 6
        meta_n = {
            "valid_mask": np.full(n, int(ad.ValidMask.DEFOCUS_TARGET | ad.ValidMask.PHASE_STRIPS), np.uint32),
            "sample_hash": np.arange(1, n + 1, dtype=np.uint64),
            "group_hash": np.arange(1, n + 1, dtype=np.uint64),
            "depth_kind": np.array([1, 0, 2, 1, 1, 2], dtype=np.uint8),
        }
        fq_w, fq_b = train.make_ste_quantizers(jax, jnp)
        batches_for_init: list[tuple[str, dict[str, Any]]] = []
        for t_len, kind in ((2, "defocus2"), (3, "defocus3")):
            sc0 = rng.uniform(0.5, 4.0, size=(n, t_len, 26)).astype(np.float32)
            sc0[..., list(ac.AFDS_PHASE_SCALAR_COLS)] = 0.0
            sc1 = sc0.copy()
            sc1[..., list(ac.AFDS_PHASE_SCALAR_COLS)] = rng.normal(scale=1e6, size=(n, t_len, len(ac.AFDS_PHASE_SCALAR_COLS)))
            sc1[0, 0, ac.AFDS_PHASE_SCALAR_COLS[0]] = np.nan
            cd = rng.uniform(0.1, 2.0, size=(n, t_len, 50)).astype(np.float32)
            lu = rng.integers(0, 256, size=(n, t_len, 32, 48), dtype=np.uint8)
            gt = {"target": rng.normal(scale=50.0, size=(n, 8)).astype(np.float32)}
            b0 = ac.extract_afds_physics_batch(
                {"cdaf_seq": cd, "scalar_seq": sc0, "roi_luma_seq": lu},
                gt, meta_n, profile=prof, kind=kind, defocus_scale_um=100.0, include_spatial=True, np=np,
            )
            b1 = ac.extract_afds_physics_batch(
                {
                    "cdaf_seq": cd, "scalar_seq": sc1, "roi_luma_seq": lu,
                    "zaf_taps49_seq": rng.normal(size=(n, t_len, 49)).astype(np.float16),
                    "zones_seq": rng.normal(size=(n, t_len, 9, 10)).astype(np.float16),
                    "left_sum": rng.integers(0, 999, size=(n, 9, w), dtype=np.uint32),
                },
                gt, meta_n, profile=prof, kind=kind, defocus_scale_um=100.0, include_spatial=True, np=np,
            )
            assert b0 is not None and b1 is not None
            for k in ("x", "anchor_mu_um", "anchor_sig_um", "nom_opt_um", "cond", "img"):
                self.assertTrue(np.array_equal(b0[k], b1[k]), f"{kind} leaked phase into {k}")
            batches_for_init.append((kind, b0))

        sc_s = rng.uniform(0.5, 4.0, size=(n, 12)).astype(np.float32)
        ycc = rng.integers(0, 256, size=(n, 3, 96, 128), dtype=np.uint8)
        gt_s = {"roi_target": rng.uniform(0.5, 5.0, size=(n, 4)).astype(np.float32)}
        bs0 = ac.extract_afds_physics_batch(
            {"scalar": sc_s, "ycc_128x96": ycc},
            gt_s, meta_n, profile=prof, kind="scenenet", defocus_scale_um=100.0, include_spatial=True, np=np,
        )
        bs1 = ac.extract_afds_physics_batch(
            {"scalar": sc_s, "ycc_128x96": ycc, "left_sum": rng.integers(0, 999, size=(n, 9, w), dtype=np.uint32),
             "zones": rng.normal(size=(n, 9, 10)).astype(np.float16)},
            gt_s, meta_n, profile=prof, kind="scenenet", defocus_scale_um=100.0, include_spatial=True, np=np,
        )
        assert bs0 is not None and bs1 is not None
        for k in ("x", "anchor_mu_um", "anchor_sig_um", "nom_opt_um", "cond", "img"):
            self.assertTrue(np.array_equal(bs0[k], bs1[k]), f"scenenet leaked phase into {k}")
        batches_for_init.append(("scenenet", bs0))

        def _make_sp(cnt: int, g_off: int, dks: Any) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
            obs = {
                "left_sum": rng.integers(100, 900, size=(cnt, 9, w), dtype=np.uint32),
                "right_sum": rng.integers(100, 900, size=(cnt, 9, w), dtype=np.uint32),
                "left_clip": np.zeros((cnt, 9, 4), dtype=np.uint32),
                "right_clip": np.zeros((cnt, 9, 4), dtype=np.uint32),
                "strip_meta": np.tile(np.array([[2048, 1023, 0, 0x1FF, w, 96, 10, 20, 3, 3, 1, 1]], np.uint16), (cnt, 1)),
                "zaf_taps49": rng.normal(size=(cnt, 49)).astype(np.float16),
                "zaf_valid_mask": np.tile(np.array([[0xFFFFFFFF, 0x1FFFF]], np.uint32), (cnt, 1)),
                "zones": rng.uniform(0.0, 1.0, size=(cnt, 9, 10)).astype(np.float16),
                "cdaf": rng.uniform(0.1, 2.0, size=(cnt, 50)).astype(np.float32),
                "scalar": rng.uniform(0.5, 4.0, size=(cnt, 26)).astype(np.float32),
                "prev_taps49": rng.normal(size=(cnt, 2, 49)).astype(np.float16),
                "prev_scalar": rng.normal(size=(cnt, 2, 10)).astype(np.float32),
            }
            gt_d = {"target": rng.normal(scale=60.0, size=(cnt, 8)).astype(np.float32)}
            mt_d = {
                "valid_mask": np.full(cnt, int(ad.ValidMask.DEFOCUS_TARGET | ad.ValidMask.PHASE_STRIPS), np.uint32),
                "sample_hash": np.arange(g_off, g_off + cnt, dtype=np.uint64),
                "group_hash": np.arange(g_off, g_off + cnt, dtype=np.uint64),
                "depth_kind": np.asarray(dks, dtype=np.uint8),
            }
            return obs, gt_d, mt_d

        o_sp, g_sp, m_sp = _make_sp(n, 1, meta_n["depth_kind"])
        bsp = ac.extract_afds_physics_batch(
            o_sp, g_sp, m_sp, profile=prof, kind="split_pupil", defocus_scale_um=100.0, include_spatial=True, np=np,
        )
        assert bsp is not None
        batches_for_init.append(("split_pupil", bsp))

        for kind, bb in batches_for_init:
            k_e = 4 if kind == "split_pupil" else 1
            dims = ac.physics_res_dims(
                kind, int(bb["x"].shape[1]), tuple(int(d) for d in bb["img"].shape[1:]),
                2048, num_experts=k_e, top_k=1, out_dim=2, cond_dim=int(bb["cond"].shape[1]),
            )
            ps, _ = train.init_physics_res_params_jax(jax, jnp, dims, jax.random.key(5))
            am = jnp.asarray(bb["anchor_mu_um"] / 100.0, dtype=jnp.float32)
            al = jnp.clip(jnp.log(jnp.maximum(jnp.asarray(bb["anchor_sig_um"]), 1e-3) / 100.0), ac.LOG_SIGMA_MIN, ac.LOG_SIGMA_MAX)
            out0, _, _ = train.forward_physics_res_jax(
                jax, jnp, jax.lax, ps, dims, jnp.asarray(bb["x"]), jnp.asarray(bb["img"]),
                jnp.asarray(bb["cond"]), am, al, use_qat=False, quant_mode=ac.QuantMode.INT8,
                fq_w=fq_w, fq_b=fq_b, moe_aux_weight=0.02, dense_warmup=(k_e > 1), unit_gate_top1=(k_e > 1),
            )
            np.testing.assert_allclose(np.asarray(out0[:, 0]), np.asarray(am), atol=1e-5, rtol=1e-5)
            if k_e > 1:
                # Non-zero head to verify exact dense -> upcycled MoE output equivalence.
                ps_nz = {**ps, "head_w": ps["head_w"] + 0.05}
                od, _, _ = train.forward_physics_res_jax(
                    jax, jnp, jax.lax, ps_nz, dims, jnp.asarray(bb["x"]), jnp.asarray(bb["img"]),
                    jnp.asarray(bb["cond"]), am, al, use_qat=False, quant_mode=ac.QuantMode.INT8,
                    fq_w=fq_w, fq_b=fq_b, moe_aux_weight=0.02, dense_warmup=True, unit_gate_top1=True,
                )
                (n1w, n1b, n2w, n2b), anc = train.upcycle_dense_to_moe_jax(
                    jax, jnp, ps_nz["e1_w"], ps_nz["e1_b"], ps_nz["e2_w"], ps_nz["e2_b"], num_experts=k_e,
                )
                ps_up = {**ps_nz, "e1_w": n1w, "e1_b": n1b, "e2_w": n2w, "e2_b": n2b}
                ou, _, _ = train.forward_physics_res_jax(
                    jax, jnp, jax.lax, ps_up, dims, jnp.asarray(bb["x"]), jnp.asarray(bb["img"]),
                    jnp.asarray(bb["cond"]), am, al, use_qat=False, quant_mode=ac.QuantMode.INT8,
                    fq_w=fq_w, fq_b=fq_b, moe_aux_weight=0.02, dense_warmup=False, unit_gate_top1=True,
                )
                np.testing.assert_allclose(np.asarray(ou), np.asarray(od), atol=1e-4, rtol=1e-4)
                self.assertEqual(float(train.moe_anchor_l2_jax(jnp, n1w, n1b, n2w, n2b, anc, jnp.float32(0.1))), 0.0)
                self.assertGreater(float(train.moe_anchor_l2_jax(jnp, n1w + 0.1, n1b, n2w, n2b, anc, jnp.float32(0.1))), 0.0)

        # 5. End-to-end streaming AFDSHD01 train.py -> AFQW v1 export + isotonic cal + verify.
        def _write_afds(path: Path, split: str, obs: dict[str, Any], gt_d: dict[str, Any], mt_d: dict[str, Any]) -> None:
            rev = {v: k for k, v in ad.DTYPE_MAP.items()}
            cnt = int(mt_d["valid_mask"].shape[0])
            descs: dict[str, dict[str, Any]] = {"obs_tensors": {}, "gt_tensors": {}, "meta_tensors": {}}
            blobs: list[tuple[int, bytes]] = []
            cur = 0
            for gk, mp in (("obs_tensors", obs), ("gt_tensors", gt_d), ("meta_tensors", mt_d)):
                for nm, arr in mp.items():
                    raw = np.ascontiguousarray(arr).tobytes()
                    descs[gk][nm] = {"dtype": rev[arr.dtype], "shape": list(arr.shape), "offset": cur, "nbytes": len(raw)}
                    blobs.append((cur, raw))
                    cur = (cur + len(raw) + 63) & ~63
            hdr = {
                "schema": ad.SHARD_SCHEMA, "shard_id": path.stem, "kind": "split_pupil",
                "split": split, "camera_id": "ricoh_gr4", "num_samples": cnt,
                "data_offset": 0, "valid_mask_legend": {}, "feature_names": {}, **descs,
            }
            for _ in range(4):
                hb = json.dumps(hdr).encode("utf-8")
                hdr["data_offset"] = (16 + len(hb) + 63) & ~63
            hb = json.dumps(hdr).encode("utf-8")
            doff = int(hdr["data_offset"])
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as fh:
                fh.write(ad.SHARD_MAGIC + struct.pack("<Q", len(hb)) + hb + b"\x00" * (doff - 16 - len(hb)))
                pos = 0
                for off, raw in blobs:
                    if off > pos:
                        fh.write(b"\x00" * (off - pos))
                    fh.write(raw)
                    pos = off + len(raw)
                if cur > pos:
                    fh.write(b"\x00" * (cur - pos))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dd = root / "corpus"
            _write_afds(dd / "shards/tr.afds", "corpus_train", *_make_sp(24, 100, [i % 3 for i in range(24)]))
            _write_afds(dd / "shards/va.afds", "corpus_val", *_make_sp(25, 1000, [1 if i % 4 else 2 for i in range(25)]))
            odir = root / "out"
            rc, _, err = _call_main(train.main, [
                "--camera", "ricoh_gr4", "--family", "moe", "--arch", "physics_res",
                "--afds-kind", "split_pupil", "--data-dir", str(dd), "--out-dir", str(odir),
                "--epochs", "4", "--batch-size", "8", "--active-params", "2048",
                "--experts", "4", "--top-k", "1", "--moe-init", "warm_residual",
                "--depth-policy", "metric_plus_rel_aux", "--loss", "student_t",
                "--sigma-cal", "isotonic", "--quant", "int8", "--seed", "11", "--quiet",
            ])
            self.assertEqual(rc, 0, err)
            rep = json.loads((odir / "train_report.json").read_text("utf-8"))
            self.assertEqual(rep["train_samples"], 24)
            self.assertEqual(rep["train_metric_samples"], 8)
            self.assertEqual(rep["train_rel_aux_samples"], 8)
            self.assertFalse(rep["holdout_accessed"])
            self.assertLess(rep["reload_parity_max_abs_diff"], 1e-4)
            self.assertEqual(rep["calibration"]["mode"], "isotonic")
            self.assertIsNotNone(rep["metrics_quant_cal_metric_dk1"])
            wpath = Path(rep["weights_path"])
            loaded = ac.load_afqw(wpath)
            self.assertEqual(loaded.calibration.mode, ac.SigmaCalMode.ISOTONIC)
            self.assertIsNotNone(loaded.feat_norm)
            rc_v, _, err_v = _call_main(train.main, ["--verify-export", str(wpath), "--quiet"])
            self.assertEqual(rc_v, 0, err_v)

    def test_afdshd02_afqw_v1_offline_compat(self) -> None:
        prof = ac.load_camera_profile("ricoh_gr4")
        with self.assertRaises(ValueError):
            ac.physics_res_encoder_spec("subject_occ", (4, 4, 24), 4, 8, feature_mode="physics")
        self.assertEqual(ac.afds_shard_kind("subject_occ"), "defocus2")
        self.assertEqual(mt.KIND_TO_HEAD["subject_occ"], "H4_subject_occlusion")
        # Legacy physics_res (feature_mode='physics') omits feature_mode in AFQW arch JSON.
        d_v1 = ac.physics_res_dims("split_pupil", 16, (49, 4), 1024, cond_dim=6)
        a_v1 = ac.ModelArch(
            ac.ModelFamily.SPLIT_PUPIL, 16, int(d_v1["hidden"]), int(d_v1["d_ff"]), 2, 1, 1, 100.0,
            arch_kind=ac.ArchKind.PHYSICS_RES, afds_kind="split_pupil", spatial_shape=(49, 4),
            cond_dim=6, base_c=int(d_v1["base_c"]), residual_anchor=True,
        )
        self.assertNotIn("feature_mode", a_v1.to_dict())
        with tempfile.TemporaryDirectory() as td:
            for kind, sp, od, cd in (
                ("split_pupil", (9, 49, 6), 2, 8),
                ("defocus2", (16, 16, 10), 2, 6),
                ("defocus3", (16, 16, 15), 2, 6),
                ("subject_occ", (4, 4, 24), ac.SUBJECT_OCC_OUT_DIM, 8),
            ):
                dm = ac.physics_res_dims(
                    kind, 20, sp, 2048, out_dim=od, cond_dim=cd, feature_mode="physics_v2",
                )
                ar = ac.ModelArch(
                    ac.ModelFamily.SPLIT_PUPIL if kind == "split_pupil" else ac.ModelFamily.DEFOCUS,
                    20, int(dm["hidden"]), int(dm["d_ff"]), od, 1, 1, 100.0,
                    arch_kind=ac.ArchKind.PHYSICS_RES, afds_kind=kind, spatial_shape=sp,
                    cond_dim=cd, base_c=int(dm["base_c"]), residual_anchor=True,
                    feature_mode="physics_v2",
                )
                self.assertEqual(ar.param_counts(), (dm["active_params"], dm["total_params"]))
                self.assertEqual(ar.mac_counts()[0], dm["active_macs"])
                raw, _ = ac.encode_afqw(prof, ar, ac.QuantMode.INT8, _make_random_layers(ar, seed=7))
                wp = Path(td) / f"{kind}.afqw"
                wp.write_bytes(raw)
                ld = ac.load_afqw(wp)
                self.assertEqual(ld.arch.feature_mode, "physics_v2")
                self.assertEqual(ld.arch.out_dim, od)

    def test_jax_afdshd02_physics_v2_and_subject_occ_smoke(self) -> None:
        if not HAS_JAX:
            if REQUIRE_JAX:
                self.fail("JAX required but not installed")
            self.skipTest("JAX/NumPy not installed")
        import jax
        import jax.numpy as jnp
        import numpy as np

        ad = ac.import_af_dataset()
        prof = ac.load_camera_profile("ricoh_gr4")
        prof_cdaf = ac.load_camera_profile("ref_compact_cdaf")
        rng = np.random.default_rng(2026)

        # 1. jinc_np exactness (2*J1(x)/x) & tie-aware AUROC.
        xs = np.array([0.0, 1.0, 3.8317059702075125, 7.015586669815619, 20.0], dtype=np.float64)
        jv = ac.jinc_np(np, xs)
        np.testing.assert_allclose(
            jv, [1.0, 0.880101171489867, 0.0, 0.0, 2.0 * 0.06683312417585004 / 20.0], atol=1e-6
        )
        self.assertAlmostEqual(mt._binary_auroc_np(np, [0, 0, 1, 1], [0, 1, 0, 1]), 0.5, places=12)
        self.assertAlmostEqual(mt._binary_auroc_np(np, [0, 1, 1, 2], [0, 0, 1, 1]), 0.875, places=12)
        self.assertIsNone(mt._binary_auroc_np(np, [0, 1], [1, 1]))

        # 1b. Empirical-Bayes OTF Occam invariance: pure-noise spectra (r <= 1) yield
        #     flat log-likelihood across dz (no noise-absorption collapse to dz = 0).
        import af_features_v2 as fv2
        plan_n = fv2._get_otf_plan(np, 64, 64, 24)
        nv_n = np.full((1, 2, 24), 0.05, dtype=np.float32)
        cm_n = np.zeros((1, 2, 2, 24), dtype=np.float32)
        cm_n[0, 0, 0] = 0.05 * plan_n["m_bin"]
        cm_n[0, 1, 1] = 0.05 * plan_n["m_bin"]
        ll_n = fv2._otf_eval_ll_np(
            np, cm_n, nv_n, np.full((1, 24), 10.0, dtype=np.float32), plan_n,
            np.array([[-80.0, 0.0]], dtype=np.float32),
            np.full((1, 2), 2.8, dtype=np.float32),
            np.zeros((1, 2), dtype=np.float32),
            np.full((1, 2), 0.48, dtype=np.float32),
            np.full((1, 2), 3.76, dtype=np.float32),
            np.asarray(ac.DFD_OTF_GRID_UM, dtype=np.float32),
        )
        self.assertLess(float(ll_n.max() - ll_n.min()), 1e-4)

        w = 116
        sm_row = np.array([[2048, 48497, 0, 0x1FF, w, 96, 10, 20, 3, 3, 1, 1]], np.uint16)

        def _make_sp_v2(cnt: int, g_off: int) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
            sc = rng.uniform(0.5, 4.0, size=(cnt, 26)).astype(np.float32)
            sc[:, 0] = -2.5  # dark EV <= 0
            sc[:, 8] = 120.0
            sc[:, 9] = 1.0
            sc[:, 21] = 15.0
            sfm = np.zeros((cnt, 8, 5), dtype=np.float32)
            sfm[:, :, 0] = 1.0
            sfm[:, :, 1] = 16.67
            sfm[:, :, 2] = 0.01  # below pan-flush threshold
            ss = np.zeros((cnt, 8), dtype=np.float32)
            ss[:, 0] = 8.0
            ss[:, 1] = 8.0
            ss[:, 3] = 16.67
            ss[:, 4] = 16.0
            ss[:, 5] = 1.0
            ss[:, 6] = 1e-4
            ss[:, 7] = 1e-5
            pm = np.zeros((cnt, 12), dtype=np.float32)
            pm[:, 0] = 1.0
            pm[:, 1] = 100.0
            pm[:, 2] = 20.0
            pm[:, 3] = 1.0
            pm[:, 4] = 1.0
            pm[:, 6] = 33.34
            pm[0::2, 7] = 1.0  # prior step (0 extra ms)
            pm[1::2, 7] = 0.0  # dedicated forward probe (bills dt_ms)
            obs = {
                "left_sum": rng.integers(18000, 30000, size=(cnt, 9, w), dtype=np.uint32),
                "right_sum": rng.integers(18000, 30000, size=(cnt, 9, w), dtype=np.uint32),
                "left_clip": np.zeros((cnt, 9, 4), dtype=np.uint32),
                "right_clip": np.zeros((cnt, 9, 4), dtype=np.uint32),
                "strip_meta": np.tile(sm_row, (cnt, 1)),
                "zaf_taps49": rng.normal(size=(cnt, 49)).astype(np.float16),
                "zaf_valid_mask": np.tile(np.array([[0xFFFFFFFF, 0x1FFFF]], np.uint32), (cnt, 1)),
                "zones": rng.uniform(0.0, 1.0, size=(cnt, 9, 10)).astype(np.float16),
                "cdaf": rng.uniform(0.1, 2.0, size=(cnt, 50)).astype(np.float32),
                "scalar": sc,
                "prev_taps49": rng.normal(size=(cnt, 2, 49)).astype(np.float16),
                "prev_scalar": rng.normal(size=(cnt, 2, 10)).astype(np.float32),
                "left_stack": rng.integers(18000, 30000, size=(cnt, 8, 9, w), dtype=np.uint16),
                "right_stack": rng.integers(18000, 30000, size=(cnt, 8, 9, w), dtype=np.uint16),
                "stack_frame_meta": sfm,
                "stack_summary": ss,
                "pair_left_sum": rng.integers(18000, 30000, size=(cnt, 9, w), dtype=np.uint32),
                "pair_right_sum": rng.integers(18000, 30000, size=(cnt, 9, w), dtype=np.uint32),
                "pair_left_clip": np.zeros((cnt, 9, 4), dtype=np.uint32),
                "pair_right_clip": np.zeros((cnt, 9, 4), dtype=np.uint32),
                "pair_strip_meta": np.tile(sm_row, (cnt, 1)),
                "pair_zones": rng.uniform(0.0, 1.0, size=(cnt, 9, 10)).astype(np.float16),
                "pair_meta": pm,
            }
            tgt = rng.normal(scale=50.0, size=(cnt, 8)).astype(np.float32)
            tgt[:, 7] = np.arange(cnt) % 2
            gt_d = {"target": tgt, "fg_tiles16": rng.uniform(0.0, 1.0, size=(cnt, 4, 4)).astype(np.float16)}
            vm = int(
                ad.ValidMask.DEFOCUS_TARGET | ad.ValidMask.PHASE_STRIPS
                | ad.ValidMask.PHASE_STACK | ad.ValidMask.PHASE_PAIR_2STEP
            )
            mt_d = {
                "valid_mask": np.full(cnt, vm, np.uint32),
                "sample_hash": np.arange(g_off, g_off + cnt, dtype=np.uint64),
                "group_hash": np.arange(g_off, g_off + cnt, dtype=np.uint64),
                "depth_kind": np.ones(cnt, dtype=np.uint8),
            }
            return obs, gt_d, mt_d

        def _make_dfd_v2(cnt: int, t_len: int, g_off: int) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
            sc = rng.uniform(0.5, 4.0, size=(cnt, t_len, 26)).astype(np.float32)
            sc[:, :, 5] = 2.8
            for ti in range(t_len):
                sc[:, ti, 8] = 100.0 + 15.0 * ti
            sc[:, :, 9] = 1.0
            sc[:, :, 19] = 1.0
            sc[:, :, 21] = 15.0
            em = np.zeros((cnt, t_len, 8), dtype=np.float32)
            em[:, :, 0] = 1e-4
            em[:, :, 1] = 1e-5
            em[:, :, 2] = 0.0
            em[:, :, 3] = 1.0
            em[:, :, 4] = 1.0
            em[:, :, 5] = float(prof.sensor.pixel_pitch_um)
            em[:, :, 6] = 0.5
            em[:, :, 7] = 0.0
            obs = {
                "cdaf_seq": rng.uniform(0.1, 2.0, size=(cnt, t_len, 50)).astype(np.float32),
                "roi_luma_seq": rng.integers(10, 240, size=(cnt, t_len, 32, 48), dtype=np.uint8),
                "scalar_seq": sc,
                "roi_native_seq": rng.uniform(0.05, 0.9, size=(cnt, t_len, 64, 64)).astype(np.float16),
                "subtile_dfd_seq": rng.uniform(0.01, 1.0, size=(cnt, t_len, 4, 4, 16)).astype(np.float32),
                "roi_exp_meta_seq": em,
                "phase_left_last": rng.integers(18000, 30000, size=(cnt, 9, w), dtype=np.uint32),
                "phase_right_last": rng.integers(18000, 30000, size=(cnt, 9, w), dtype=np.uint32),
                "phase_left_clip_last": np.zeros((cnt, 9, 4), dtype=np.uint32),
                "phase_right_clip_last": np.zeros((cnt, 9, 4), dtype=np.uint32),
                "phase_strip_meta_last": np.tile(sm_row, (cnt, 1)),
                "phase_step_idx_last": np.full(cnt, t_len - 1, dtype=np.uint8),
            }
            tgt = rng.normal(scale=40.0, size=(cnt, 8)).astype(np.float32)
            tgt[:, 7] = (np.arange(cnt) % 2).astype(np.float32)
            fg = np.zeros((cnt, 4, 4), dtype=np.float16)
            fg[:, :2, :] = 1.0
            td = np.full((cnt, 4, 4), 200.0, dtype=np.float32)
            td[:, :2, :] = tgt[:, 1][:, None, None]
            gt_d = {"target": tgt, "fg_tiles16": fg, "tile_defocus_um16": td}
            vm = int(ad.ValidMask.DEFOCUS_TARGET | ad.ValidMask.NATIVE_ROI_DFD | ad.ValidMask.SUBTILE_FG_GT)
            mt_d = {
                "valid_mask": np.full(cnt, vm, np.uint32),
                "sample_hash": np.arange(g_off, g_off + cnt, dtype=np.uint64),
                "group_hash": np.arange(g_off, g_off + cnt, dtype=np.uint64),
                "depth_kind": np.ones(cnt, dtype=np.uint8),
            }
            return obs, gt_d, mt_d

        # 2. H1 split_pupil v2: GT-poison invariance, stack/pair latency billing, forbidden obs guard.
        osp, gsp, msp = _make_sp_v2(8, 1)
        with self.assertRaises(ac.OracleLeakageError):
            ac.extract_afds_physics_batch(
                {**osp, "gt_leak": np.zeros((8,), np.float32)}, gsp, msp,
                profile=prof, kind="split_pupil", defocus_scale_um=100.0, feature_mode="physics_v2", np=np,
            )
        b_base = ac.extract_afds_physics_batch(
            osp, gsp, msp, profile=prof, kind="split_pupil", defocus_scale_um=100.0,
            feature_mode="physics_v2_base", stack_k=8, np=np,
        )
        b_pr = ac.extract_afds_physics_batch(
            osp, gsp, msp, profile=prof, kind="split_pupil", defocus_scale_um=100.0,
            feature_mode="physics_v2", stack_k=8, pair_mode="prior_only", np=np,
        )
        b_all = ac.extract_afds_physics_batch(
            osp, gsp, msp, profile=prof, kind="split_pupil", defocus_scale_um=100.0,
            feature_mode="physics_v2", stack_k=8, pair_mode="all", np=np,
        )
        gsp_p = {"target": gsp["target"] + 9999.0, "fg_tiles16": 1.0 - gsp["fg_tiles16"]}
        b_all_p = ac.extract_afds_physics_batch(
            osp, gsp_p, msp, profile=prof, kind="split_pupil", defocus_scale_um=100.0,
            feature_mode="physics_v2", stack_k=8, pair_mode="all", np=np,
        )
        assert b_base is not None and b_pr is not None and b_all is not None and b_all_p is not None
        self.assertEqual(float(np.max(b_base["extra_stack_ms"])), 0.0)
        self.assertGreater(float(np.mean(b_pr["extra_stack_ms"])), 0.0)
        self.assertEqual(float(np.max(b_pr["extra_pair_ms"])), 0.0)
        self.assertGreater(float(np.mean(b_all["extra_pair_ms"])), 0.0)
        for k in ("x", "anchor_mu_um", "anchor_sig_um", "nom_opt_um", "cond", "img"):
            self.assertTrue(np.array_equal(b_all[k], b_all_p[k]), f"split_pupil v2 leaked GT into {k}")

        # 3. H2 defocus2/3 & H4 subject_occ: exact GT-poison + phase-poison invariance.
        def _poison_phase(o: dict[str, Any]) -> dict[str, Any]:
            op = dict(o)
            scp = o["scalar_seq"].copy()
            scp[..., list(ac.AFDS_PHASE_SCALAR_COLS)] = 1e6
            op["scalar_seq"] = scp
            op["phase_left_last"] = o["phase_left_last"] + 5000
            op["phase_right_last"] = o["phase_right_last"] + 7000
            op["zaf_taps49_seq"] = np.full((o["scalar_seq"].shape[0], o["scalar_seq"].shape[1], 49), 99.0, np.float16)
            return op

        for kind, tl, fm, prf in (
            ("defocus2", 2, "physics_v2", prof),
            ("defocus3", 3, "physics_v2", prof),
            ("subject_occ", 2, "physics_v2_base", prof),
            ("subject_occ", 2, "physics_v2", prof_cdaf),
        ):
            od, gd, md = _make_dfd_v2(6, tl, 10)
            gd_p = {"target": gd["target"] + 5000.0, "fg_tiles16": 1.0 - gd["fg_tiles16"], "tile_defocus_um16": gd["tile_defocus_um16"] - 999.0}
            r0 = ac.extract_afds_physics_batch(od, gd, md, profile=prf, kind=kind, defocus_scale_um=100.0, feature_mode=fm, np=np)
            r1 = ac.extract_afds_physics_batch(_poison_phase(od), gd_p, md, profile=prf, kind=kind, defocus_scale_um=100.0, feature_mode=fm, np=np)
            assert r0 is not None and r1 is not None
            for k in ("x", "anchor_mu_um", "anchor_sig_um", "nom_opt_um", "cond", "img"):
                self.assertTrue(np.array_equal(r0[k], r1[k]), f"{kind}/{fm}/{prf.camera_id} leaked into {k}")

        # 4. Zero-init anchor parity & end-to-end streaming AFDSHD02 train.py -> AFQW v1 -> verify.
        def _write_afds_v2(path: Path, skind: str, split: str, obs: dict[str, Any], gt_d: dict[str, Any], mt_d: dict[str, Any]) -> None:
            rev = {v: k for k, v in ad.DTYPE_MAP.items()}
            cnt = int(mt_d["valid_mask"].shape[0])
            descs: dict[str, dict[str, Any]] = {"obs_tensors": {}, "gt_tensors": {}, "meta_tensors": {}}
            blobs: list[tuple[int, bytes]] = []
            cur = 0
            for gk, mp in (("obs_tensors", obs), ("gt_tensors", gt_d), ("meta_tensors", mt_d)):
                for nm, arr in mp.items():
                    raw = np.ascontiguousarray(arr).tobytes()
                    descs[gk][nm] = {"dtype": rev[arr.dtype], "shape": list(arr.shape), "offset": cur, "nbytes": len(raw)}
                    blobs.append((cur, raw))
                    cur = (cur + len(raw) + 63) & ~63
            hdr = {
                "schema": ad.SHARD_SCHEMA_V2, "shard_id": path.stem, "kind": skind,
                "split": split, "camera_id": "ricoh_gr4", "num_samples": cnt,
                "data_offset": 0, "valid_mask_legend": {}, "feature_names": {}, **descs,
            }
            for _ in range(4):
                hb = json.dumps(hdr).encode("utf-8")
                hdr["data_offset"] = (16 + len(hb) + 63) & ~63
            hb = json.dumps(hdr).encode("utf-8")
            doff = int(hdr["data_offset"])
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as fh:
                fh.write(ad.SHARD_MAGIC_V2 + struct.pack("<Q", len(hb)) + hb + b"\x00" * (doff - 16 - len(hb)))
                pos = 0
                for off, raw in blobs:
                    if off > pos:
                        fh.write(b"\x00" * (off - pos))
                    fh.write(raw)
                    pos = off + len(raw)
                if cur > pos:
                    fh.write(b"\x00" * (cur - pos))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dd = root / "corpus"
            _write_afds_v2(dd / "shards/sp_tr.afds", "split_pupil", "corpus_train", *_make_sp_v2(16, 100))
            _write_afds_v2(dd / "shards/sp_va.afds", "split_pupil", "corpus_val", *_make_sp_v2(16, 1000))
            _write_afds_v2(dd / "shards/d2_tr.afds", "defocus2", "corpus_train", *_make_dfd_v2(16, 2, 200))
            _write_afds_v2(dd / "shards/d2_va.afds", "defocus2", "corpus_val", *_make_dfd_v2(20, 2, 2000))
            for fam, akind in (("split_pupil", "split_pupil"), ("defocus", "subject_occ")):
                odir = root / f"out_{akind}"
                rc, _, err = _call_main(train.main, [
                    "--camera", "ricoh_gr4", "--family", fam, "--arch", "physics_res",
                    "--afds-kind", akind, "--feature-mode", "physics_v2", "--stack-k", "8",
                    "--data-dir", str(dd), "--out-dir", str(odir),
                    "--epochs", "2", "--batch-size", "8", "--active-params", "2048",
                    "--loss", "student_t", "--sigma-cal", "temp", "--quant", "int8",
                    "--seed", "7", "--quiet",
                ])
                self.assertEqual(rc, 0, err)
                rep = json.loads((odir / "train_report.json").read_text("utf-8"))
                self.assertEqual(rep["feature_mode"], "physics_v2")
                self.assertLess(rep["reload_parity_max_abs_diff"], 1e-4)
                rc_v, _, err_v = _call_main(train.main, ["--verify-export", rep["weights_path"], "--quiet"])
                self.assertEqual(rc_v, 0, err_v)

            # 5. motivate_training: early_stop (cal_nll/mae), K-frame latency billing, subject_occ metrics.
            c_sp = mt.extract_corpus_cache(
                [dd], kind="split_pupil", split="corpus_train", camera_id="ricoh_gr4",
                features="physics_v2", um_per_step=prof.lens.um_per_step, defocus_scale_um=100.0,
                include_images=True, workers=1, max_samples=None, seed=1, profile=prof, stack_k=8,
            )
            c_sp_v = mt.extract_corpus_cache(
                [dd], kind="split_pupil", split="corpus_val", camera_id="ricoh_gr4",
                features="physics_v2", um_per_step=prof.lens.um_per_step, defocus_scale_um=100.0,
                include_images=True, workers=1, max_samples=None, seed=1, profile=prof, stack_k=8,
            )
            for es in ("cal_nll", "mae"):
                rec = mt._train_one_jax(
                    jax=jax, jnp=jnp, np=np, profile=prof,
                    kind="split_pupil", features="physics_v2", arch="physics_res",
                    x_tr=c_sp["x"], y_tr_um=c_sp["y_um"],
                    x_sel=c_sp_v["x"][:6], y_sel_um=c_sp_v["y_um"][:6],
                    x_ev=c_sp_v["x"][6:], y_ev_um=c_sp_v["y_um"][6:],
                    ev_ev=c_sp_v["ev"][6:], dk_ev=c_sp_v["depth_kind"][6:],
                    img_tr=c_sp["img"], img_sel=c_sp_v["img"][:6], img_ev=c_sp_v["img"][6:],
                    target_active=2048, num_experts=1, quant="fp32", seed=3,
                    batch_size=8, total_steps=16, defocus_scale_um=100.0, fl_def_um=84.0,
                    anc_mu_tr_um=c_sp["anchor_mu_um"], anc_sig_tr_um=c_sp["anchor_sig_um"], cond_tr=c_sp["cond"],
                    anc_mu_sel_um=c_sp_v["anchor_mu_um"][:6], anc_sig_sel_um=c_sp_v["anchor_sig_um"][:6], cond_sel=c_sp_v["cond"][:6],
                    anc_mu_ev_um=c_sp_v["anchor_mu_um"][6:], anc_sig_ev_um=c_sp_v["anchor_sig_um"][6:], cond_ev=c_sp_v["cond"][6:],
                    loss_kind="student_t", early_stop=es,
                    stack_k_used_ev=c_sp_v["stack_k_used"][6:],
                    extra_stack_frames_ev=c_sp_v["extra_stack_frames"][6:],
                    extra_stack_ms_ev=c_sp_v["extra_stack_ms"][6:],
                    extra_pair_ms_ev=c_sp_v["extra_pair_ms"][6:],
                    stack_k_cap=8,
                )
                self.assertEqual(rec["early_stop"], es)
                self.assertLess(rec["zero_init_anchor_max_diff_um"], 1e-3)
                self.assertGreater(rec["latency_int8_ms"], rec["compute_latency_int8_ms"])

            c_so = mt.extract_corpus_cache(
                [dd], kind="subject_occ", split="corpus_train", camera_id="ricoh_gr4",
                features="physics_v2", um_per_step=prof.lens.um_per_step, defocus_scale_um=100.0,
                include_images=True, workers=1, max_samples=None, seed=1, profile=prof,
            )
            c_so_v = mt.extract_corpus_cache(
                [dd], kind="subject_occ", split="corpus_val", camera_id="ricoh_gr4",
                features="physics_v2", um_per_step=prof.lens.um_per_step, defocus_scale_um=100.0,
                include_images=True, workers=1, max_samples=None, seed=1, profile=prof,
            )
            rec_so = mt._train_one_jax(
                jax=jax, jnp=jnp, np=np, profile=prof,
                kind="subject_occ", features="physics_v2", arch="physics_res",
                x_tr=c_so["x"], y_tr_um=c_so["y_um"],
                x_sel=c_so_v["x"][:4], y_sel_um=c_so_v["y_um"][:4],
                x_ev=c_so_v["x"][4:], y_ev_um=c_so_v["y_um"][4:],
                ev_ev=c_so_v["ev"][4:], dk_ev=c_so_v["depth_kind"][4:],
                img_tr=c_so["img"], img_sel=c_so_v["img"][:4], img_ev=c_so_v["img"][4:],
                target_active=2048, num_experts=1, quant="fp32", seed=3,
                batch_size=8, total_steps=16, defocus_scale_um=100.0, fl_def_um=84.0,
                anc_mu_tr_um=c_so["anchor_mu_um"], anc_sig_tr_um=c_so["anchor_sig_um"], cond_tr=c_so["cond"],
                anc_mu_sel_um=c_so_v["anchor_mu_um"][:4], anc_sig_sel_um=c_so_v["anchor_sig_um"][:4], cond_sel=c_so_v["cond"][:4],
                anc_mu_ev_um=c_so_v["anchor_mu_um"][4:], anc_sig_ev_um=c_so_v["anchor_sig_um"][4:], cond_ev=c_so_v["cond"][4:],
                fg_tiles_tr=c_so["fg_tiles16"], fg_tiles_ev=c_so_v["fg_tiles16"][4:],
                is_bimodal_tr=c_so["is_bimodal"], is_bimodal_ev=c_so_v["is_bimodal"][4:],
                tile_defocus_ev=c_so_v["tile_defocus_um16"][4:],
                obs_tile_mu_ev=c_so_v["obs_tile_mu_um16"][4:],
                loss_kind="student_t", early_stop="cal_nll",
            )
            self.assertEqual(rec_so["head_mode"], "H4_subject_occlusion")
            self.assertLess(rec_so["zero_init_anchor_max_diff_um"], 1e-3)
            self.assertIn("bimodal_fg_auroc", rec_so["val_subject_occ"])
            self.assertIn("bimodal_bg_lock_rate", rec_so["val_subject_occ"])
            # Fail-closed guard: missing fg_tiles_tr must never silently skip FG BCE.
            with self.assertRaises(ValueError):
                mt._train_one_jax(
                    jax=jax, jnp=jnp, np=np, profile=prof,
                    kind="subject_occ", features="physics_v2", arch="physics_res",
                    x_tr=c_so["x"], y_tr_um=c_so["y_um"],
                    x_sel=c_so_v["x"][:4], y_sel_um=c_so_v["y_um"][:4],
                    x_ev=c_so_v["x"][4:], y_ev_um=c_so_v["y_um"][4:],
                    ev_ev=c_so_v["ev"][4:], dk_ev=c_so_v["depth_kind"][4:],
                    img_tr=c_so["img"], img_sel=c_so_v["img"][:4], img_ev=c_so_v["img"][4:],
                    target_active=2048, num_experts=1, quant="fp32", seed=3,
                    batch_size=8, total_steps=4, defocus_scale_um=100.0, fl_def_um=84.0,
                    anc_mu_tr_um=c_so["anchor_mu_um"], anc_sig_tr_um=c_so["anchor_sig_um"], cond_tr=c_so["cond"],
                    anc_mu_sel_um=c_so_v["anchor_mu_um"][:4], anc_sig_sel_um=c_so_v["anchor_sig_um"][:4], cond_sel=c_so_v["cond"][:4],
                    anc_mu_ev_um=c_so_v["anchor_mu_um"][4:], anc_sig_ev_um=c_so_v["anchor_sig_um"][4:], cond_ev=c_so_v["cond"][4:],
                    fg_tiles_tr=None, fg_bce_weight=0.5,
                )
            # End-to-end --train-cache/--val-cache scaling must keep fg_tiles16/is_bimodal
            # across train-pool trimming, move fg_bce off ln(2), and record stack_k_cap=1.
            tr_npz = dd / "so_tr.npz"
            va_npz = dd / "so_va.npz"
            so_out = dd / "so_cli.json"
            tr_save = {k: v for k, v in c_so.items() if not k.startswith("_")}
            tr_save["meta_split"] = np.array("corpus_train")
            va_save = {k: v for k, v in c_so_v.items() if not k.startswith("_")}
            va_save["meta_split"] = np.array("corpus_val")
            nv_so = int(va_save["x"].shape[0])
            va_save["group_hash"] = np.array([90000 + i for i in range(nv_so)], dtype=np.uint64)
            np.savez(tr_npz, **tr_save)
            np.savez(va_npz, **va_save)
            rc_so = mt.main([
                "--camera", "ricoh_gr4", "--mode", "scaling", "--seed", "3",
                "--kind", "subject_occ", "--features", "physics_v2", "--arch", "physics_res",
                "--train-cache", str(tr_npz), "--val-cache", str(va_npz),
                "--sizes", str(max(4, int(c_so["x"].shape[0]) - 2)), "--params", "2048",
                "--batch-size", "8", "--step-scale", "0.02", "--bootstrap", "0",
                "--loss", "student_t", "--early-stop", "cal_nll",
                "--recipe-tag", "v2_smoke", "--out-json", str(so_out),
            ])
            self.assertEqual(rc_so, 0)
            so_doc = json.loads(so_out.read_text("utf-8"))
            so_cli = so_doc["runs"][0]
            self.assertEqual(so_cli["stack_k_cap"], 1)
            self.assertGreater(abs(float(so_cli["val_subject_occ"]["fg_bce"]) - math.log(2.0)), 1e-4)
            self.assertIn("subject_occ:physics_v2:v2_smoke", so_doc["zero_ml_baselines"])

    def test_af_gate4_offline_anchors_cost_ring_and_sat_pre2(self) -> None:
        import af_gate4 as ag4

        # 1. Pre-S1 optics park priors match af/core/src/bayes/park.rs (incl. GR IV -130 inf pulse).
        gr4 = ac.load_camera_profile("ricoh_gr4")
        self.assertEqual(gr4.lens.actuator.infinity_pos_steps, -130)
        ph = ag4.compute_pre_s1_park_prior(gr4, 2.8, "hyperfocal")
        pe = ag4.compute_pre_s1_park_prior(gr4, 2.8, "expected_travel")
        pl = ag4.compute_pre_s1_park_prior(gr4, 2.8, "log_distance")
        self.assertAlmostEqual(ph.z_park_um, 53.2, places=3)
        self.assertAlmostEqual(ph.z_mfd_um, 3879.6, places=3)
        self.assertAlmostEqual(pl.z_park_um, math.sqrt(ph.z_hyperfocal_um * ph.z_mfd_um), places=6)
        self.assertLess(ph.z_park_um, pe.z_park_um)
        self.assertLess(pe.z_park_um, pl.z_park_um)
        for cid in ("fuji_x100vi", "ref_compact_cdaf"):
            cp = ac.load_camera_profile(cid)
            ch = ag4.compute_pre_s1_park_prior(cp, cp.lens.min_f_number, "hyperfocal")
            ce = ag4.compute_pre_s1_park_prior(cp, cp.lens.min_f_number, "expected_travel")
            cl = ag4.compute_pre_s1_park_prior(cp, cp.lens.min_f_number, "log_distance")
            self.assertTrue(0.0 < ch.z_park_um <= ce.z_park_um <= cl.z_park_um <= ch.z_mfd_um)

        # 2. Exact Cortex-A7 a7_strict_64b billing & .ceil() VD slip + SI energy.
        prev_lat = 0.0
        for tp in (8000, 32000, 128000, 512000, 1500000):
            d = ac.physics_res_dims(
                "scenenet", 476, (48, 64, 8), tp,
                num_experts=1, out_dim=2, cond_dim=8, feature_mode="spatial2d",
            )
            c = ag4.estimate_a7_strict_cost(gr4, d, quant_mode="int8")
            self.assertGreater(c["latency_ms"], prev_lat)
            self.assertGreaterEqual(c["a7_800mhz_latency_ms"], c["flat_ref_800mhz_latency_ms"])
            self.assertAlmostEqual(c["energy_mwh"], c["energy_mj"] / 3600.0, places=12)
            self.assertEqual(
                c["total_ram_bytes"],
                c["weight_bytes"] + c["scale_bias_bytes"] + c["peak_act_sram_bytes"],
            )
            if c["latency_ms"] > 5.0:
                exp_slip = math.ceil(c["latency_ms"] / 5.0) * 5.0 - c["latency_ms"]
                self.assertAlmostEqual(c["vd_slip_200hz_ms"], exp_slip, places=9)
            prev_lat = c["latency_ms"]
        dp = ac.physics_res_dims(
            "policy", 96, (3, 12), 8000,
            num_experts=1, out_dim=ac.POLICY_OUT_DIM, cond_dim=6, feature_mode="physics_v2",
        )
        cp_cost = ag4.estimate_a7_strict_cost(gr4, dp, quant_mode="int8")
        self.assertGreater(cp_cost["latency_ms"], 1.05)

        # 3. AFQW v1 backward-compat: legacy_2m omits anchor_mode; spatial2d & policy round-trip.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d_leg = ac.physics_res_dims("scenenet", 16, (8, 8, 4), 2048, out_dim=2, cond_dim=6)
            a_leg = ac.ModelArch(
                family=ac.ModelFamily.SCENE, in_dim=16, hidden_dim=d_leg["hidden"],
                expert_dim=d_leg["d_ff"], out_dim=2, num_experts=1, top_k=1,
                defocus_scale_um=210.0, arch_kind=ac.ArchKind.PHYSICS_RES,
                afds_kind="scenenet", spatial_shape=(8, 8, 4), cond_dim=6,
                base_c=d_leg["base_c"], residual_anchor=True,
            )
            self.assertNotIn("anchor_mode", a_leg.to_dict())
            self.assertNotIn("feature_mode", a_leg.to_dict())
            d_sp = ac.physics_res_dims(
                "scenenet", 16, (8, 8, 8), 2048, out_dim=2, cond_dim=6, feature_mode="spatial2d",
            )
            a_sp = ac.ModelArch(
                family=ac.ModelFamily.SCENE, in_dim=16, hidden_dim=d_sp["hidden"],
                expert_dim=d_sp["d_ff"], out_dim=2, num_experts=1, top_k=1,
                defocus_scale_um=210.0, arch_kind=ac.ArchKind.PHYSICS_RES,
                afds_kind="scenenet", spatial_shape=(8, 8, 8), cond_dim=6,
                base_c=d_sp["base_c"], residual_anchor=True,
                feature_mode="spatial2d", anchor_mode="expected_travel",
            )
            a_pol = ac.ModelArch(
                family=ac.ModelFamily.DEFOCUS, in_dim=96, hidden_dim=dp["hidden"],
                expert_dim=dp["d_ff"], out_dim=ac.POLICY_OUT_DIM, num_experts=1, top_k=1,
                defocus_scale_um=210.0, arch_kind=ac.ArchKind.PHYSICS_RES,
                afds_kind="policy", spatial_shape=(3, 12), cond_dim=6,
                base_c=dp["base_c"], residual_anchor=True, feature_mode="physics_v2",
            )
            for tag, arch in (("leg", a_leg), ("sp2d", a_sp), ("pol", a_pol)):
                z_layers = {
                    nm: ac.LinearLayer([[0.0] * c for _ in range(r)], [0.0] * r)
                    for nm, (r, c) in ac.layer_shapes_for(arch).items()
                }
                raw, _ = ac.encode_afqw(gr4, arch, ac.QuantMode.INT8, z_layers)
                wp = root / f"{tag}.afqw"
                wp.write_bytes(raw)
                rl = ac.load_afqw(wp)
                self.assertEqual(rl.arch.anchor_mode, arch.anchor_mode)
                self.assertEqual(rl.arch.out_dim, arch.out_dim)
                self.assertEqual(rl.arch.feature_mode, arch.feature_mode)
            with self.assertRaises(ValueError):
                ac.physics_res_dims("defocus2", 16, (8, 8, 8), 2048, feature_mode="spatial2d")
            with self.assertRaises(ValueError):
                ac.physics_res_dims("policy", 16, (3, 12), 2048, feature_mode="physics")

            # 4. Causal H1 sliding-window dark-stack ring billing (flushes & modes).
            seq = [
                {"ev": -2.0, "cmd_pulse": 100, "motor_dir": 1, "mode_id": 0, "gyro_omega_rad_s": 0.02, "t_vd_ms": 20.0},
                {"ev": -2.0, "cmd_pulse": 100, "motor_dir": 1, "mode_id": 0, "gyro_omega_rad_s": 0.02, "t_vd_ms": 20.0},
                {"ev": -2.0, "cmd_pulse": 110, "motor_dir": 1, "mode_id": 0, "gyro_omega_rad_s": 0.02, "t_vd_ms": 20.0},
                {"ev": -2.0, "cmd_pulse": 110, "motor_dir": -1, "mode_id": 0, "gyro_omega_rad_s": 0.02, "t_vd_ms": 20.0},
                {"ev": -2.0, "cmd_pulse": 110, "motor_dir": -1, "mode_id": 1, "gyro_omega_rad_s": 0.02, "t_vd_ms": 20.0},
                {"ev": -2.0, "cmd_pulse": 110, "motor_dir": -1, "mode_id": 1, "gyro_omega_rad_s": 0.25, "t_vd_ms": 20.0},
                {"ev": 4.0, "cmd_pulse": 110, "motor_dir": -1, "mode_id": 1, "gyro_omega_rad_s": 0.01, "t_vd_ms": 20.0},
            ]
            r_ps = ag4.simulate_h1_ring_billing(seq, k_cap=4, mode="per_step")
            r_sr = ag4.simulate_h1_ring_billing(seq, k_cap=4, mode="sliding_ring")
            r_ad = ag4.simulate_h1_ring_billing(
                seq, k_cap=4, mode="sliding_ring_adaptive", mae_by_k={1: 100.0, 4: 50.0},
            )
            self.assertEqual(r_ps["total_extra_frames"], 18.0)
            self.assertEqual(r_sr["total_extra_frames"], 15.0)  # step 1 reuses retained K=4
            self.assertEqual(r_sr["steps"][1]["extra_frames"], 0.0)
            self.assertEqual(r_sr["flushes"], 4)  # pulse, dir, mode, gyro
            self.assertEqual(r_ad["total_extra_acq_ms"], 0.0)
            self.assertEqual([s["k_used"] for s in r_ad["steps"]], [1, 2, 1, 1, 1, 1, 1])
            self.assertAlmostEqual(r_ad["steps"][1]["eff_mae_um"], 75.0, places=6)

            # 5. Sat_Pre vs Sat_Pre2 side-by-side gate CLI + unmodified THRESH_* constants.
            self.assertEqual(
                (mt.THRESH_DHV50, mt.THRESH_DHV95, mt.THRESH_DHV50_INCR, mt.THRESH_DHV95_INCR,
                 mt.THRESH_SHAPLEY_HV50, mt.THRESH_LOO_HV95, mt.THRESH_FIT_R2, mt.THRESH_REDUCIBLE_FRAC),
                (0.010, 0.015, 0.005, 0.008, 0.005, 0.010, 0.80, 0.05),
            )
            self.assertEqual(mt.KIND_TO_HEAD["policy"], "H5_policy")
            s1_p = root / "sens_pre.json"
            s2_p = root / "sens_pre2.json"
            g_p = root / "gate.json"
            g_md = root / "gate.md"
            self.assertEqual(mt.main([
                "--camera", "ricoh_gr4", "--mode", "sensitivity", "--smoke",
                "--out-json", str(s1_p),
            ]), 0)
            s2_doc = json.loads(s1_p.read_text("utf-8"))
            s2_doc["baseline_pre_s1"]["hv50"] = float(s2_doc["baseline_pre_s1"]["hv50"]) + 0.02
            s2_doc["heads"]["H3_scene_pre_s1"]["ceiling_1_5ms"]["delta_hv50"] = 0.001
            s2_p.write_text(json.dumps(s2_doc), encoding="utf-8")
            self.assertEqual(mt.main([
                "--camera", "ricoh_gr4", "--mode", "gate",
                "--sensitivity-json", str(s2_p),
                "--baseline-sensitivity-json", str(s1_p),
                "--out-json", str(g_p), "--out-md", str(g_md),
            ]), 0)
            g_doc = json.loads(g_p.read_text("utf-8"))
            self.assertIn("side_by_side_gates", g_doc)
            self.assertEqual(g_doc["side_by_side_gates"]["n_total"], 6)
            self.assertIn("Sat_Pre2", g_md.read_text("utf-8"))
            # Holdout blocked on --baseline-sensitivity-json as well.
            self.assertEqual(mt.main([
                "--camera", "ricoh_gr4", "--mode", "gate",
                "--sensitivity-json", str(s2_p),
                "--baseline-sensitivity-json", str(root / "holdout_sens.json"),
                "--out-json", str(g_p),
            ]), 2)

    def test_jax_af_gate4_spatial2d_debias_and_h5_policy_smoke(self) -> None:
        if not HAS_JAX:
            if REQUIRE_JAX:
                self.fail("JAX required but not installed")
            self.skipTest("JAX/NumPy not installed")
        import jax
        import jax.numpy as jnp
        import numpy as np
        import af_gate4 as ag4

        ad = ac.import_af_dataset()
        prof = ac.load_camera_profile("ricoh_gr4")
        prof_cdaf = ac.load_camera_profile("ref_compact_cdaf")
        rng = np.random.default_rng(20261226)

        def _write_v2(path: Path, skind: str, split: str, obs: dict[str, Any], gt_d: dict[str, Any], mt_d: dict[str, Any]) -> None:
            rev = {v: k for k, v in ad.DTYPE_MAP.items()}
            cnt = int(mt_d["valid_mask"].shape[0])
            descs: dict[str, dict[str, Any]] = {"obs_tensors": {}, "gt_tensors": {}, "meta_tensors": {}}
            blobs: list[tuple[int, bytes]] = []
            cur = 0
            for gk, mp in (("obs_tensors", obs), ("gt_tensors", gt_d), ("meta_tensors", mt_d)):
                for nm, arr in mp.items():
                    raw = np.ascontiguousarray(arr).tobytes()
                    descs[gk][nm] = {"dtype": rev[arr.dtype], "shape": list(arr.shape), "offset": cur, "nbytes": len(raw)}
                    blobs.append((cur, raw))
                    cur = (cur + len(raw) + 63) & ~63
            hdr = {
                "schema": ad.SHARD_SCHEMA_V2, "shard_id": path.stem, "kind": skind,
                "split": split, "camera_id": "ricoh_gr4", "num_samples": cnt,
                "data_offset": 0, "valid_mask_legend": {}, "feature_names": {}, **descs,
            }
            for _ in range(4):
                hb = json.dumps(hdr).encode("utf-8")
                hdr["data_offset"] = (16 + len(hb) + 63) & ~63
            hb = json.dumps(hdr).encode("utf-8")
            doff = int(hdr["data_offset"])
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as fh:
                fh.write(ad.SHARD_MAGIC_V2 + struct.pack("<Q", len(hb)) + hb + b"\x00" * (doff - 16 - len(hb)))
                pos = 0
                for off, raw in blobs:
                    if off > pos:
                        fh.write(b"\x00" * (off - pos))
                    fh.write(raw)
                    pos = off + len(raw)
                if cur > pos:
                    fh.write(b"\x00" * (cur - pos))

        def _make_sc(cnt: int, g_off: int, d_lo: float, d_hi: float) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
            sc = np.zeros((cnt, 12), dtype=np.float32)
            sc[:, 0] = rng.uniform(-2.0, 8.0, size=cnt)
            sc[:, 1] = 20.0
            sc[:, 2] = 1.0
            sc[:, 3] = 2.8
            sc[:, 4] = 2.8
            sc[:, 5] = 18.3
            sc[:, 6] = 0.5
            sc[:, 7] = rng.uniform(0.2, 0.8, size=cnt)
            sc[:, 8] = rng.uniform(0.2, 0.8, size=cnt)
            sc[:, 9] = 0.15
            sc[:, 10] = 0.15
            sc[:, 11] = 1.0
            obs = {
                "scalar": sc,
                "ycc_128x96": rng.integers(10, 240, size=(cnt, 3, 96, 128), dtype=np.uint8),
                "ycc_192x128": rng.integers(10, 240, size=(cnt, 3, 128, 192), dtype=np.uint8),
            }
            dep = rng.uniform(d_lo, d_hi, size=cnt).astype(np.float32)
            rt = np.zeros((cnt, 4), dtype=np.float32)
            rt[:, 0] = dep
            rt[:, 3] = rng.normal(scale=12.0, size=cnt).astype(np.float32)
            mt_d = {
                "valid_mask": np.full(cnt, int(ad.ValidMask.DEFOCUS_TARGET), np.uint32),
                "sample_hash": np.arange(g_off, g_off + cnt, dtype=np.uint64),
                "group_hash": np.arange(g_off, g_off + cnt, dtype=np.uint64),
                "depth_kind": np.ones(cnt, dtype=np.uint8),
            }
            return obs, {"roi_target": rt}, mt_d

        # 1. BOP/log-distance IPW debiasing + split-hygiene refusal + val_sel bias shift.
        src = np.array([int(ag4.SourceStratum.BOP)] * 70 + [int(ag4.SourceStratum.TARTANAIR)] * 30, dtype=np.uint8)
        dep = np.concatenate([rng.uniform(0.45, 0.9, 70), rng.uniform(2.0, 12.0, 30)]).astype(np.float32)
        mm = np.ones(100, dtype=bool)
        for bad in ("val_eval", "corpus_val", "holdout", "val_sel"):
            with self.assertRaises((ValueError, ac.OracleLeakageError, bench.SplitHygieneError)):
                ag4.fit_debias_weights(
                    np, mode="source_logdist_ipw", source_stratum=src, depth_m=dep,
                    metric_mask=mm, profile=prof, fit_split=bad,
                )
        with self.assertRaises((ValueError, ac.OracleLeakageError, bench.SplitHygieneError)):
            ag4.fit_val_sel_bias_shift(np, np.zeros(10), np.ones(10), fit_split="val_eval")
        spec = ag4.fit_debias_weights(
            np, mode="source_logdist_ipw", source_stratum=src, depth_m=dep,
            metric_mask=mm, profile=prof, w_min=0.1, w_max=6.0, fit_split="corpus_train",
        )
        ws = ag4.apply_debias_weights(np, spec, source_stratum=src, depth_m=dep, metric_mask=mm)
        self.assertAlmostEqual(float(ws.mean()), 1.0, places=4)
        self.assertTrue(bool(np.all((ws >= 0.1 - 1e-6) & (ws <= 6.0 + 1e-6))))
        self.assertLess(float(ws[:70].sum() / ws.sum()), 0.55)  # down from 0.70 BOP dominance
        # +inf depth routes to the farthest bin (not MFD), and skewed weights stay strictly in [w_min, w_max].
        self.assertEqual(int(ag4._bin_depths_np(np, [np.inf], spec.bin_edges_m)[0]), len(spec.bin_edges_m) - 2)
        self.assertEqual(int(ag4._bin_depths_np(np, [np.nan, -1.0], spec.bin_edges_m).max()), 0)
        w_skew = ag4._clip_mean1_np(np, np.array([0.2] * 9 + [50.0]), 0.1, 6.0)
        self.assertAlmostEqual(float(w_skew.mean()), 1.0, places=6)
        self.assertLessEqual(float(w_skew.max()), 6.0)
        self.assertGreaterEqual(float(w_skew.min()), 0.1)
        # Tied isotonic x knots collapse by weighted mean, and reanchor_coalitions_pre_s1 lifts only *_pre_s1 mask=0.
        kx, ky = ag4.fit_binary_isotonic(
            np, np.full(60, 0.5), np.array([0] * 40 + [1] * 20), fit_split="val_sel",
        )
        self.assertEqual(len(kx), 1)
        self.assertAlmostEqual(ky[0], 1.0 / 3.0, places=6)
        rc = ag4.reanchor_coalitions_pre_s1(
            [
                {"suite": "oracle_pre_s1", "mask": 0, "hv50": 0.52, "hv50_fl5": 0.45, "hv95": 0.44, "points": [1]},
                {"suite": "oracle_s1", "mask": 0, "hv50": 0.50, "hv50_fl5": 0.40, "hv95": 0.40},
            ],
            {"hv50": 0.54, "hv50_fl5": 0.46, "hv95": 0.47, "points": [2]},
            union_hv_fn=lambda a, b, metric, fl_cap=None: 0.55 if fl_cap is None else 0.48,
        )
        self.assertEqual(len(rc), 3)
        self.assertEqual((rc[0]["hv50"], rc[0]["hv50_fl5"], rc[0]["hv95"]), (0.54, 0.46, 0.47))
        self.assertEqual((rc[1]["suite"], rc[1]["hv50"], rc[1]["hv50_fl5"]), ("oracle_pre_s1_over_sat_pre2", 0.55, 0.48))
        self.assertEqual(rc[2]["hv50"], 0.50)
        sh = ag4.fit_val_sel_bias_shift(np, np.full(300, 100.0), np.zeros(300), fit_split="val_sel")
        self.assertLess(sh, -40.0)
        diag = ag4.compute_scene_debias_diagnostics(
            np, np.full(100, 100.0), np.full(100, 50.0), np.zeros(100),
            source_stratum=src, depth_m=dep, weights=ws,
            group_hash=np.arange(100, dtype=np.uint64), n_boot=40, seed=1,
        )
        self.assertAlmostEqual(diag["signed_bias_um"], 100.0, places=5)
        self.assertIn("weighted_boot", diag)

        # 2. scenenet_spatial2d phase/GT invariance & forbidden-obs guard.
        so, sg, sm = _make_sc(12, 10, 0.5, 5.0)
        so_p = {**so, "zaf_taps49": np.full((12, 49), 9e6, np.float32)}
        sg_p = {"roi_target": sg["roi_target"] + 9999.0}
        b0 = ac.extract_afds_physics_batch(so, sg, sm, profile=prof, kind="scenenet", defocus_scale_um=210.0, feature_mode="spatial2d", anchor_mode="expected_travel", np=np)
        b1 = ac.extract_afds_physics_batch(so_p, sg_p, sm, profile=prof, kind="scenenet", defocus_scale_um=210.0, feature_mode="spatial2d", anchor_mode="expected_travel", np=np)
        assert b0 is not None and b1 is not None
        self.assertEqual(b0["img"].shape, (12, 48, 64, 8))
        for k in ("x", "img", "cond", "anchor_mu_um", "anchor_sig_um", "nom_opt_um"):
            self.assertTrue(np.array_equal(b0[k], b1[k]), f"spatial2d leaked into {k}")
        with self.assertRaises(ac.OracleLeakageError):
            ac.extract_afds_physics_batch({**so, "gt_depth": np.zeros(12)}, sg, sm, profile=prof, kind="scenenet", defocus_scale_um=210.0, feature_mode="spatial2d", np=np)

        # 3. H5_policy phase invariance on physics_v2_base, CDAF, and outer_37 (pd_en=0).
        w = 116
        sm_row = np.array([[2048, 48497, 0, 0x1FF, w, 96, 10, 20, 3, 3, 1, 1]], np.uint16)

        def _make_d3(cnt: int, g_off: int, pd_en: float = 1.0) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
            sc = rng.uniform(0.5, 4.0, size=(cnt, 3, 26)).astype(np.float32)
            sc[:, :, 5] = 2.8
            for ti in range(3):
                sc[:, ti, 8] = 100.0 + 15.0 * ti
            sc[:, :, 9] = 1.0
            sc[:, :, 17] = pd_en
            sc[:, :, 19] = 1.0
            sc[:, :, 21] = 15.0
            em = np.zeros((cnt, 3, 8), dtype=np.float32)
            em[:, :, 0], em[:, :, 1], em[:, :, 3], em[:, :, 4] = 1e-4, 1e-5, 1.0, 1.0
            em[:, :, 5], em[:, :, 6] = float(prof.sensor.pixel_pitch_um), 0.5
            obs = {
                "cdaf_seq": rng.uniform(0.1, 2.0, size=(cnt, 3, 50)).astype(np.float32),
                "roi_luma_seq": rng.integers(10, 240, size=(cnt, 3, 32, 48), dtype=np.uint8),
                "scalar_seq": sc,
                "roi_native_seq": rng.uniform(0.05, 0.9, size=(cnt, 3, 64, 64)).astype(np.float16),
                "subtile_dfd_seq": rng.uniform(0.01, 1.0, size=(cnt, 3, 4, 4, 16)).astype(np.float32),
                "roi_exp_meta_seq": em,
                "phase_left_last": rng.integers(18000, 30000, size=(cnt, 9, w), dtype=np.uint32),
                "phase_right_last": rng.integers(18000, 30000, size=(cnt, 9, w), dtype=np.uint32),
                "phase_left_clip_last": np.zeros((cnt, 9, 4), dtype=np.uint32),
                "phase_right_clip_last": np.zeros((cnt, 9, 4), dtype=np.uint32),
                "phase_strip_meta_last": np.tile(sm_row, (cnt, 1)),
                "phase_step_idx_last": np.full(cnt, 2, dtype=np.uint8),
            }
            tgt = np.zeros((cnt, 8), dtype=np.float32)
            tgt[:, 1] = np.array([5.0, 45.0, 180.0, 420.0] * ((cnt + 3) // 4), dtype=np.float32)[:cnt]
            tgt[:, 7] = (np.arange(cnt) % 2).astype(np.float32)
            vm = int(ad.ValidMask.DEFOCUS_TARGET | ad.ValidMask.NATIVE_ROI_DFD)
            mt_d = {
                "valid_mask": np.full(cnt, vm, np.uint32),
                "sample_hash": np.arange(g_off, g_off + cnt, dtype=np.uint64),
                "group_hash": np.arange(g_off, g_off + cnt, dtype=np.uint64),
                "depth_kind": np.ones(cnt, dtype=np.uint8),
            }
            return obs, {"target": tgt}, mt_d

        for prf, fm, pde in (
            (prof, "physics_v2_base", 1.0),
            (prof_cdaf, "physics_v2", 1.0),
            (prof, "physics_v2", 0.0),
        ):
            do, dg, dm = _make_d3(8, 50, pd_en=pde)
            do_p = {k: v.copy() for k, v in do.items()}
            do_p["phase_left_last"][:] = 45000
            do_p["phase_right_last"][:] = 100
            for col in ac.AFDS_PHASE_SCALAR_COLS:
                if col != 17 or pde > 0.5:
                    do_p["scalar_seq"][:, :, col] = 9999.0
            dg_p = {"target": dg["target"] + 5000.0}
            p0 = ac.extract_afds_physics_batch(do, dg, dm, profile=prf, kind="policy", defocus_scale_um=210.0, feature_mode=fm, np=np)
            p1 = ac.extract_afds_physics_batch(do_p, dg_p, dm, profile=prf, kind="policy", defocus_scale_um=210.0, feature_mode=fm, np=np)
            assert p0 is not None and p1 is not None
            self.assertEqual(int(p0["has_phase_obs"].sum()), 0)
            for k in ("x", "img", "cond", "anchor_mu_um", "anchor_sig_um", "nom_opt_um"):
                self.assertTrue(np.array_equal(p0[k], p1[k]), f"policy/{fm}/{prf.camera_id}/pd={pde} leaked {k}")

        # 4. End-to-end streaming train.py + motivate_training.py (spatial2d + policy K=1 & K=4 MoE).
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dd = root / "corpus"
            _write_v2(dd / "shards/bop1_sc_tr.afds", "scenenet", "corpus_train", *_make_sc(12, 100, 0.5, 0.9))
            _write_v2(dd / "shards/tartan10_sc_tr.afds", "scenenet", "corpus_train", *_make_sc(8, 200, 2.0, 8.0))
            _write_v2(dd / "shards/bop1_sc_va.afds", "scenenet", "corpus_val", *_make_sc(20, 1000, 0.5, 6.0))
            _write_v2(dd / "shards/d3_tr.afds", "defocus3", "corpus_train", *_make_d3(16, 300, 1.0))
            _write_v2(dd / "shards/d3_va.afds", "defocus3", "corpus_val", *_make_d3(20, 2000, 1.0))

            for fam, ak, fm in (("scene", "scenenet", "spatial2d"), ("defocus", "policy", "physics_v2")):
                od = root / f"tr_{ak}"
                rc, _, err = _call_main(train.main, [
                    "--camera", "ricoh_gr4", "--family", fam, "--arch", "physics_res",
                    "--afds-kind", ak, "--feature-mode", fm,
                    "--data-dir", str(dd), "--out-dir", str(od),
                    "--epochs", "2", "--batch-size", "8", "--active-params", "2048",
                    "--loss", "student_t", "--sigma-cal", "temp", "--quant", "int8",
                    "--seed", "9", "--quiet",
                ])
                self.assertEqual(rc, 0, err)
                rep = json.loads((od / "train_report.json").read_text("utf-8"))
                self.assertLess(rep["reload_parity_max_abs_diff"], 1e-4)
                rc_v, _, err_v = _call_main(train.main, ["--verify-export", rep["weights_path"], "--quiet"])
                self.assertEqual(rc_v, 0, err_v)

            sc_out = root / "sc_scal.json"
            exp_dir = root / "exports"
            self.assertEqual(mt.main([
                "--camera", "ricoh_gr4", "--mode", "scaling", "--seed", "5",
                "--kind", "scenenet", "--features", "spatial2d", "--arch", "physics_res",
                "--scene-anchor", "expected_travel", "--debias-mode", "source_logdist_ipw",
                "--data-dir", str(dd), "--sizes", "16", "--params", "4096",
                "--quants", "int8", "--batch-size", "8", "--step-scale", "0.02",
                "--bootstrap", "0", "--loss", "student_t", "--early-stop", "cal_nll",
                "--export-afqw-dir", str(exp_dir), "--out-json", str(sc_out),
            ]), 0)
            sc_r = json.loads(sc_out.read_text("utf-8"))["runs"][0]
            self.assertLess(float(sc_r["zero_init_anchor_max_diff_um"]), 1e-3)
            self.assertEqual(sc_r["anchor_mode"], "expected_travel")
            self.assertEqual(sc_r["a7_strict_64b"]["model"], "a7_strict_64b")
            self.assertIn("val_scene_debias", sc_r)
            self.assertTrue(Path(sc_r["afqw_export"]["path"]).is_file())

            pol_out = root / "pol_scal.json"
            self.assertEqual(mt.main([
                "--camera", "ricoh_gr4", "--mode", "scaling", "--seed", "5",
                "--kind", "policy", "--features", "physics_v2", "--arch", "physics_res",
                "--data-dir", str(dd), "--sizes", "16", "--params", "4096",
                "--experts", "1,4", "--moe-init", "warm_residual",
                "--quants", "int8", "--batch-size", "8", "--step-scale", "0.03",
                "--bootstrap", "0", "--loss", "student_t", "--early-stop", "cal_nll",
                "--export-afqw-dir", str(exp_dir), "--out-json", str(pol_out),
            ]), 0)
            pol_runs = json.loads(pol_out.read_text("utf-8"))["runs"]
            self.assertEqual(len(pol_runs), 2)
            for pr in pol_runs:
                self.assertEqual(pr["head_mode"], "H5_policy")
                self.assertEqual(pr["a7_strict_64b"]["model"], "a7_strict_64b")
                self.assertGreater(abs(float(pr["val_policy"]["action_nll_raw"]) - math.log(4.0)), 1e-4)
                self.assertIsNotNone(pr["afqw_export"]["policy_logit_temp"])
                self.assertTrue(Path(pr["afqw_export"]["path"]).is_file())

            # Fail-closed when policy_action_tr is missing with policy_ce_weight > 0.
            c_p = mt.extract_corpus_cache(
                [dd], kind="policy", split="corpus_train", camera_id="ricoh_gr4",
                features="physics_v2", um_per_step=prof.lens.um_per_step,
                defocus_scale_um=210.0, include_images=True, workers=1,
                max_samples=None, seed=1, profile=prof,
            )
            with self.assertRaises(ValueError):
                mt._train_one_jax(
                    jax=jax, jnp=jnp, np=np, profile=prof,
                    kind="policy", features="physics_v2", arch="physics_res",
                    x_tr=c_p["x"], y_tr_um=c_p["y_um"],
                    x_sel=c_p["x"][:4], y_sel_um=c_p["y_um"][:4],
                    x_ev=c_p["x"][4:], y_ev_um=c_p["y_um"][4:],
                    ev_ev=c_p["ev"][4:], dk_ev=c_p["depth_kind"][4:],
                    img_tr=c_p["img"], img_sel=c_p["img"][:4], img_ev=c_p["img"][4:],
                    target_active=2048, num_experts=1, quant="fp32", seed=1,
                    batch_size=8, total_steps=4, defocus_scale_um=210.0, fl_def_um=84.0,
                    anc_mu_tr_um=c_p["anchor_mu_um"], anc_sig_tr_um=c_p["anchor_sig_um"], cond_tr=c_p["cond"],
                    anc_mu_sel_um=c_p["anchor_mu_um"][:4], anc_sig_sel_um=c_p["anchor_sig_um"][:4], cond_sel=c_p["cond"][:4],
                    anc_mu_ev_um=c_p["anchor_mu_um"][4:], anc_sig_ev_um=c_p["anchor_sig_um"][4:], cond_ev=c_p["cond"][4:],
                    policy_action_tr=None, policy_ce_weight=0.5,
                )
            # Zero-copy 64-byte-aligned CPU gather matches exact NumPy fancy indexing.
            src_u8 = np.arange(17 * 6 * 8 * 4, dtype=np.uint8).reshape(17, 6, 8, 4)
            idx_u8 = np.array([15, 0, 7, 3, 16], dtype=np.int64)
            got_u8 = ag4.aligned_take_jax(jax, jnp, np, src_u8, idx_u8)
            np.testing.assert_array_equal(np.asarray(got_u8), src_u8[idx_u8])

    def test_af_sem1_offline_battery_shooter_anchors_and_cost(self) -> None:
        import af_gate4 as ag4
        import af_sem1 as as1

        prof = ac.load_camera_profile("ricoh_gr4")
        box = as1.pdaf_box_for_profile(prof)
        x0, y0, x1, y1 = box
        self.assertAlmostEqual((x1 - x0) * (y1 - y0), 0.625, delta=0.02)
        gr3_box = as1.pdaf_box_for_profile(ac.load_camera_profile("ricoh_gr3"))
        self.assertLess((gr3_box[2] - gr3_box[0]) * (gr3_box[3] - gr3_box[1]), 0.30)

        # Every outer ROI maps to 4 anchors strictly inside the inner PDAF box.
        for ox, oy in ((0.02, 0.05), (0.98, 0.50), (0.50, 0.04), (0.50, 0.96), (0.01, 0.99)):
            ancs = as1.select_inner_anchors(box, ox, oy)
            self.assertEqual(len(ancs), as1.NUM_INNER_ANCHORS)
            for ax, ay in ancs:
                self.assertGreater(ax, x0)
                self.assertLess(ax, x1)
                self.assertGreater(ay, y0)
                self.assertLess(ay, y1)
        # Inner ROI must be rejected (strict outer-only cross-zone contract).
        with self.assertRaises(ValueError):
            as1.select_inner_anchors(box, 0.50, 0.50)

        # Trajectory parser & FNV-1a determinism (offline stdlib).
        self.assertEqual(as1.fnv1a_64("abc"), as1.fnv1a_64("abc"))
        self.assertNotEqual(as1.fnv1a_64("abc"), as1.fnv1a_64("abd"))
        t1, o1, _ = as1.parse_trajectory_and_order(
            "tartanair_v2", "ModernCity", "tartanair_v2:ModernCity/Data_easy/P003/image_lcam_front/000042_lcam_front",
        )
        t2, o2, _ = as1.parse_trajectory_and_order(
            "tartanair_v2", "ModernCity", "tartanair_v2:ModernCity/Data_easy/P004/image_lcam_front/000001_lcam_front",
        )
        self.assertNotEqual(t1, t2)
        self.assertEqual((o1, o2), (42.0, 1.0))

        # AFDCZR01 request writer round-trip (exact cross_zone.rs <Q6f order) & holdout refusal.
        with tempfile.TemporaryDirectory() as td:
            rp = Path(td) / "req.bin"
            # (sample_hash, ev, af_f, fl_mm, opt_rel_pulse, outer_nx, outer_ny)
            req_row = (12345, 10.0, 2.8, 18.3, 0.0, 0.02, 0.5)
            as1.write_inner_phase_requests(rp, [req_row])
            raw = rp.read_bytes()
            self.assertEqual(raw[:8], as1.CZ_REQ_MAGIC)
            self.assertEqual(struct.unpack_from("<Q", raw, 8)[0], 1)
            self.assertEqual(len(raw), 16 + as1.CZ_REQ_ROW_BYTES)
            got = struct.unpack_from("<Q6f", raw, 16)
            self.assertEqual(got[0], req_row[0])
            for gv, ev in zip(got[1:], req_row[1:]):
                self.assertAlmostEqual(gv, ev, places=5)
            with self.assertRaises(Exception):
                as1.write_inner_phase_requests(Path(td) / "holdout_req.bin", [])

        # Exact a7_strict_64b sizing across 32K -> 4.5M -> ~12M MoE (equal-latency K=1 vs K=4,8).
        sp = (ag4.SPATIAL2D_H, ag4.SPATIAL2D_W, ag4.SPATIAL2D_CH)
        d_k1 = ac.physics_res_dims(
            "cross_zone_rel", 140, sp, 2_500_000, num_experts=1, top_k=1,
            out_dim=as1.CROSS_ZONE_OUT_DIM, cond_dim=as1.CROSS_ZONE_COND_DIM,
            feature_mode=ac.FeatureMode.SPATIAL2D, base_c_override=56,
        )
        d_k8 = ac.physics_res_dims(
            "cross_zone_rel", 140, sp, 2_500_000, num_experts=8, top_k=1,
            out_dim=as1.CROSS_ZONE_OUT_DIM, cond_dim=as1.CROSS_ZONE_COND_DIM,
            feature_mode=ac.FeatureMode.SPATIAL2D, base_c_override=56,
        )
        c_k1 = ag4.estimate_a7_strict_cost(prof, d_k1, quant_mode="int8")
        c_k8 = ag4.estimate_a7_strict_cost(prof, d_k8, quant_mode="int8")
        self.assertAlmostEqual(c_k1["latency_ms"], c_k8["latency_ms"], delta=0.05)
        self.assertGreater(d_k8["total_params"], 11_000_000)
        self.assertLess(d_k8["total_params"], 13_500_000)
        d_45 = ac.physics_res_dims(
            "sem_target_2d", 140, sp, 4_500_000, num_experts=1, top_k=1,
            out_dim=as1.SEM_TARGET_OUT_DIM, cond_dim=as1.SEM_TARGET_COND_DIM,
            feature_mode=ac.FeatureMode.SPATIAL2D,
        )
        c_45 = ag4.estimate_a7_strict_cost(prof, d_45, quant_mode="int8")
        self.assertLessEqual(c_45["total_ram_bytes"], as1.ON_CHIP_SRAM_BUDGET_BYTES)
        self.assertGreater(c_45["latency_ms"], 16.67)
        c_tab = as1.estimate_tabular_a7_strict_cost(prof, in_dim=140, hidden=64, d_ff=64, out_dim=50)
        self.assertGreater(c_tab["latency_ms"], 0.25)

        # DB-120 (6,930 mWh = 24,948,000 mJ, 250 shots = 99,792 mJ/shot) battery & shooter scorecard.
        b0 = as1.compute_db120_battery_accounting(
            ml_energy_mj_per_call=0.0, motor_mj_per_shot_s1=120.0, base_af_mj_per_shot=120.0,
        )
        self.assertAlmostEqual(b0["capacity_mj"], 24_948_000.0, places=3)
        self.assertAlmostEqual(b0["half_press_only"]["net_shots_per_charge"], 250.0, places=6)
        self.assertAlmostEqual(b0["event_gated_preview"]["net_shots_per_charge"], 250.0, places=6)
        self.assertEqual(b0["half_press_only"]["avg_preview_mw"], 0.0)
        b_save = as1.compute_db120_battery_accounting(
            ml_energy_mj_per_call=5.9, motor_mj_per_shot_s1=90.0, base_af_mj_per_shot=120.0,
            motor_mj_per_shot_pre=80.0, reframes_per_shot=4.0, unshot_reframe_motor_mj=20.0,
            latency_ms=15.5,
        )
        self.assertGreater(b_save["half_press_only"]["delta_shots_per_charge"], 0.0)
        self.assertLess(
            b_save["continuous_60hz_ref"]["net_shots_per_charge"],
            b_save["event_gated_preview"]["net_shots_per_charge"],
        )
        # Multi-head 60 Hz ref respects ml_energy_mj_per_call when > latency_ms * active_power, capped at 1 core.
        b_combo = as1.compute_db120_battery_accounting(
            ml_energy_mj_per_call=3.72, motor_mj_per_shot_s1=60.0, base_af_mj_per_shot=60.0,
            latency_ms=7.24, active_power_mw=380.0,
        )
        self.assertAlmostEqual(b_combo["continuous_60hz_ref"]["avg_preview_mw"], 60.0 * 3.72, places=6)
        r0 = as1.build_shooter_scorecard_row(
            tier_label="0MB", model_bytes=0, peak_sram_bytes=0, latency_int8_ms=0.0,
            p50_ms=180.0, p95_ms=420.0, sharp_rate=0.72, false_lock_rate=0.03,
            visible_hunt_rate=0.25, wrong_subject_rate=0.18, battery=b0, hv50=0.58, mae_um=140.0,
        )
        r1 = as1.build_shooter_scorecard_row(
            tier_label="1.5MB", model_bytes=1_500_000, peak_sram_bytes=230_000, latency_int8_ms=15.5,
            p50_ms=150.0, p95_ms=360.0, sharp_rate=0.78, false_lock_rate=0.025,
            visible_hunt_rate=0.15, wrong_subject_rate=0.10, battery=b_save, hv50=0.61, mae_um=80.0,
        )
        mg = as1.compute_marginal_gain_per_mb([r0, r1])
        self.assertEqual(len(mg), 1)
        self.assertAlmostEqual(mg[0]["sharp_per_100_per_mb"], 4.0, places=5)
        self.assertAlmostEqual(mg[0]["mae_gain_um_per_mb"], 40.0, places=5)
        with self.assertRaises(ValueError):
            as1.build_shooter_scorecard_row(
                tier_label="bad", model_bytes=0, peak_sram_bytes=0, latency_int8_ms=0.0,
                p50_ms=1.0, p95_ms=2.0, sharp_rate=1.2, false_lock_rate=0.0,
                visible_hunt_rate=0.0, wrong_subject_rate=0.0, battery=b0,
            )

    def test_jax_af_sem1_split_cross_zone_sem_target_and_dark_smoke(self) -> None:
        if not HAS_JAX:
            if REQUIRE_JAX:
                self.fail("JAX required but not installed")
            self.skipTest("JAX/NumPy not installed")
        import jax
        import jax.numpy as jnp
        import numpy as np
        import af_gate4 as ag4
        import af_sem1 as as1
        import af_sem1_train as ast1

        prof = ac.load_camera_profile("ricoh_gr4")
        box = as1.pdaf_box_for_profile(prof)
        rng = np.random.default_rng(7008)

        # 1. Stratified splitter fixes single-group tartanair skew while preserving legacy_hash5.
        n_t, n_b = 200, 100
        gh = np.concatenate([
            np.full(n_t, 10, dtype=np.uint64),  # 10 % 5 == 0 -> 100% val_sel in legacy!
            np.repeat(np.arange(101, 111, dtype=np.uint64), 10),
        ])
        ss = np.concatenate([np.full(n_t, 2, dtype=np.int32), np.full(n_b, 0, dtype=np.int32)])
        sh = np.arange(1, n_t + n_b + 1, dtype=np.uint64) * np.uint64(131)
        sg = np.concatenate([
            np.repeat(np.arange(1, 11, dtype=np.uint64), 20),  # 10 disjoint trajectories
            np.repeat(np.arange(101, 111, dtype=np.uint64), 10),
        ])
        sgr = np.concatenate([
            np.full(n_t, int(as1.SubgroupGranularity.TRAJECTORY), dtype=np.int32),
            np.full(n_b, int(as1.SubgroupGranularity.GROUP), dtype=np.int32),
        ])
        fo = np.concatenate([np.tile(np.arange(20, dtype=np.int32), 10), np.zeros(n_b, dtype=np.int32)])
        dk = np.ones(n_t + n_b, dtype=np.int32)
        leg = as1.split_val_sel_eval(np, gh, mode="legacy_hash5", source_stratum=ss, depth_kind=dk)
        np.testing.assert_array_equal(leg.sel_mask, (gh % 5) == 0)
        self.assertEqual(int(np.sum(ss[leg.ev_mask] == 2)), 0)
        st = as1.split_val_sel_eval(
            np, gh, mode="stratified_source", source_stratum=ss, sample_hash=sh,
            subgroup_hash=sg, subgroup_granularity=sgr, frame_order=fo, depth_kind=dk,
        )
        self.assertFalse(bool(np.any(st.sel_mask & st.ev_mask)))
        self.assertEqual(np.intersect1d(st.eff_group_hash[st.sel_mask], st.eff_group_hash[st.ev_mask]).size, 0)
        self.assertEqual(np.intersect1d(sg[st.sel_mask], sg[st.ev_mask]).size, 0)
        t_sel = int(np.sum(ss[st.sel_mask] == 2))
        t_ev = int(np.sum(ss[st.ev_mask] == 2))
        self.assertEqual((t_sel, t_ev), (40, 160))

        # 2. Cross-zone zero-outer-PDAF / zero-leakage validation + JAX/NumPy fusion parity.
        def _mk_cz(n: int, gh_base: int) -> dict[str, object]:
            yhi = rng.integers(0, 255, size=(n, 3, 128, 192), dtype=np.uint8)
            ylo = rng.integers(0, 255, size=(n, 3, 96, 128), dtype=np.uint8)
            sc = np.zeros((n, 12), dtype=np.float32)
            sc[:, 0] = rng.uniform(-4.0, 10.0, size=n)  # ev
            sc[:, 3] = 2.8
            sc[:, 4] = 2.8
            sc[:, 5] = 18.3
            sc[:, 8] = np.where(np.arange(n) % 2 == 0, 0.02, 0.98)  # strictly outer
            sc[:, 9] = rng.uniform(0.05, 0.95, size=n)
            oa = np.zeros((n, 4, as1.ANCHOR_OBS_COLS), dtype=np.float32)
            for i in range(n):
                for j, (ax, ay) in enumerate(as1.select_inner_anchors(box, float(sc[i, 8]), float(sc[i, 9]))):
                    oa[i, j] = [ax, ay, 1.0, float(rng.normal(20.0, 30.0)), 25.0, 0.7, 1.8, 0.3, 0.3, 0.0, 0.0, 0.8]
            oa[0, :, 2] = 0.0  # all-invalid anchor row
            meta = {
                "valid_mask": np.full(n, 0xFF, dtype=np.uint32),
                "sample_hash": np.arange(gh_base * 100, gh_base * 100 + n, dtype=np.uint64),
                "group_hash": (gh_base + (np.arange(n) // 2)).astype(np.uint64),
                "depth_kind": np.ones(n, dtype=np.uint8),
                "source_stratum": ((np.arange(n) // 2) % 2).astype(np.uint8),
            }
            feat = as1.extract_cross_zone_features_np(
                yhi, ylo, sc, oa, meta, profile=prof, pdaf_box=box, defocus_scale_um=210.0, np=np,
            )
            feat["meta_x_abs_dim"] = np.int32(feat.pop("x_abs_dim"))
            feat["y_um"] = rng.normal(30.0, 120.0, size=n).astype(np.float32)
            gta = np.zeros((n, 4, 2), dtype=np.float32)
            gta[:, :, 0] = rng.normal(20.0, 40.0, size=(n, 4))
            gta[:, :, 1] = 1.0
            feat["gt_anchors"] = gta
            feat["is_outer"] = np.ones(n, dtype=np.int32)
            # Reject outer anchor & inner ROI.
            bad_oa = oa.copy()
            bad_oa[0, 0, 0] = 0.01
            with self.assertRaises(Exception):
                as1.validate_inner_anchors_obs_np(np, sc[:, 8], sc[:, 9], bad_oa, box)
            bad_ox = sc[:, 8].copy()
            bad_ox[0] = 0.5
            bad_oy = sc[:, 9].copy()
            bad_oy[0] = 0.5
            with self.assertRaises(Exception):
                as1.validate_inner_anchors_obs_np(np, bad_ox, bad_oy, oa, box)
            return feat

        tr_cz = _mk_cz(24, 1000)
        va_cz = _mk_cz(40, 2000)
        raw_h = rng.normal(0.0, 0.5, size=(6, as1.CROSS_ZONE_OUT_DIM)).astype(np.float32)
        fn = as1.fuse_cross_zone_np(
            np, raw_h, tr_cz["anc_shift_um"][:6], tr_cz["anc_sig_um"][:6], tr_cz["anc_valid"][:6],
            tr_cz["park_mu_um"][:6], tr_cz["park_sig_um"][:6], defocus_scale_um=210.0,
        )
        fj = as1.fuse_cross_zone_jax(
            jax, jnp, jnp.asarray(raw_h),
            jnp.asarray(tr_cz["anc_shift_um"][:6] / 210.0), jnp.asarray(tr_cz["anc_sig_um"][:6] / 210.0),
            jnp.asarray(tr_cz["anc_valid"][:6]),
            jnp.asarray(tr_cz["park_mu_um"][:6] / 210.0), jnp.asarray(tr_cz["park_sig_um"][:6] / 210.0),
        )
        np.testing.assert_allclose(fn["mu_um"], np.asarray(fj["mu_norm"]) * 210.0, atol=1e-3, rtol=1e-4)
        # Row 0 has zero valid anchors -> exact fallback to optics park!
        self.assertEqual(float(fn["gate"][0]), 0.0)
        self.assertAlmostEqual(float(fn["mu_um"][0]), float(tr_cz["park_mu_um"][0]), places=4)
        self.assertAlmostEqual(float(fn["sig_um"][0]), float(tr_cz["park_sig_um"][0]), places=4)
        # Zero-ML tuning refuses val_eval and holdout.
        for bad_sp in ("val_eval", "holdout"):
            with self.assertRaises(ac.OracleLeakageError):
                as1.fit_zero_ml_cross_zone_np(np, va_cz, va_cz["y_um"], use_plane=True, fit_split=bad_sp)

        # 3. PreadImageArray parity + end-to-end tiny JAX training + AFQW v1 export.
        with tempfile.TemporaryDirectory() as td:
            tr_img = tr_cz.pop("img")
            va_img = va_cz.pop("img")
            ip = Path(td) / "tr_img.npy"
            np.save(ip, tr_img)
            pa = ast1.PreadImageArray(ip, np)
            try:
                ix = np.array([23, 0, 7, 3, 12], dtype=np.int64)
                np.testing.assert_array_equal(pa.take(ix), tr_img[ix])
                # Train/val group overlap must fail closed.
                with self.assertRaises(ValueError):
                    ast1.train_sem_run(
                        profile=prof, regime="cross_zone_rel",
                        tr_full=tr_cz, tr_img=pa, va_full=tr_cz, va_img=tr_img,
                        target_active=16_000, steps=16, batch_size=4, n_boot=0,
                    )
                r_cz = ast1.train_sem_run(
                    profile=prof, regime="cross_zone_rel",
                    tr_full=tr_cz, tr_img=pa, va_full=va_cz, va_img=va_img,
                    target_active=16_000, num_experts=1, quant="int8",
                    steps=16, batch_size=4, n_boot=10, export_afqw_dir=Path(td) / "ck",
                )
                self.assertIsNotNone(r_cz["afqw_export"])
                self.assertTrue(math.isfinite(r_cz["val_cal"]["mae_um"]))
                self.assertEqual(r_cz["train_val_group_overlap"], 0)
                r_moe = ast1.train_sem_run(
                    profile=prof, regime="cross_zone_rel",
                    tr_full=tr_cz, tr_img=pa, va_full=va_cz, va_img=va_img,
                    target_active=16_000, num_experts=2, quant="int8",
                    moe_init="warm_residual", steps=16, batch_size=4, n_boot=0,
                )
                self.assertEqual(r_moe["num_experts"], 2)
                r_abs = ast1.train_sem_run(
                    profile=prof, regime="scene_abs_2d",
                    tr_full=tr_cz, tr_img=pa, va_full=va_cz, va_img=va_img,
                    target_active=16_000, steps=16, batch_size=4, n_boot=0,
                )
                self.assertEqual(r_abs["dims"]["in_dim"], int(tr_cz["meta_x_abs_dim"]))
                self.assertEqual(r_abs["dims"]["cond_dim"], 8)
                bl_cz = ast1.run_baselines(profile=prof, regime="cross_zone_rel", va_full=va_cz, n_boot=0)
                self.assertIn("zml_color_edge_plane", bl_cz["baselines"])
            finally:
                pa.close()

            # 4. sem_target_2d + sem_tabular_h4 + dark_lowtex_2d smoke.
            def _mk_sem(n: int, gh_base: int) -> tuple[dict[str, object], object]:
                yhi = rng.integers(0, 255, size=(n, 3, 128, 192), dtype=np.uint8)
                ylo = rng.integers(0, 255, size=(n, 3, 96, 128), dtype=np.uint8)
                sc = np.zeros((n, 12), dtype=np.float32)
                sc[:, 0] = np.where(np.arange(n) % 2 == 0, -3.0, 6.0)
                sc[:, 3] = 2.8
                sc[:, 4] = 2.8
                sc[:, 5] = 18.3
                sc[:, 8] = 0.5
                sc[:, 9] = 0.5
                meta = {
                    "valid_mask": np.full(n, 0xFF, dtype=np.uint32),
                    "sample_hash": np.arange(gh_base * 100, gh_base * 100 + n, dtype=np.uint64),
                    "group_hash": (gh_base + (np.arange(n) // 2)).astype(np.uint64),
                    "depth_kind": np.ones(n, dtype=np.uint8),
                    "source_stratum": np.zeros(n, dtype=np.uint8),
                }
                f = as1.extract_sem_target_features_np(
                    yhi, ylo, sc, meta, profile=prof, defocus_scale_um=210.0, np=np,
                )
                tc = np.zeros((n, 16), dtype=np.int32)
                tc[:, [5, 6, 9, 10]] = int(as1.SemTileClass.SUBJECT)
                tc[:, [0, 4]] = int(as1.SemTileClass.OCCLUDER)
                td16 = np.where(tc == 0, -150.0, np.where(tc == 1, 10.0, 220.0)).astype(np.float32)
                f["tile_cls16"] = tc
                f["tile_def_um16"] = td16
                f["tile_valid16"] = np.ones((n, 16), dtype=np.uint8)
                f["y_um"] = np.full(n, 10.0, dtype=np.float32)
                f["bg_def_um"] = np.full(n, -150.0, dtype=np.float32)
                f["occ_def_um"] = np.full(n, 220.0, dtype=np.float32)
                f["has_bg"] = np.ones(n, dtype=np.uint8)
                f["has_occ"] = np.ones(n, dtype=np.uint8)
                f["is_bop_fgmask"] = np.ones(n, dtype=np.uint8)
                f["is_synth_fence"] = (np.arange(n) % 3 == 0).astype(np.uint8)
                f["is_outer"] = (np.arange(n) % 4 == 0).astype(np.uint8)
                f["roi_log_grad"] = rng.uniform(-3.0, 1.0, size=n).astype(np.float32)
                f["shoot_f"] = np.full(n, 2.8, dtype=np.float32)
                f["fl_mm"] = np.full(n, 18.3, dtype=np.float32)
                return f, f.pop("img")

            tr_s, tr_si = _mk_sem(24, 3000)
            va_s, va_si = _mk_sem(40, 4000)
            r_sem = ast1.train_sem_run(
                profile=prof, regime="sem_target_2d",
                tr_full=tr_s, tr_img=tr_si, va_full=va_s, va_img=va_si,
                target_active=16_000, quant="int8", steps=16, batch_size=4, n_boot=0,
                export_afqw_dir=Path(td) / "ck",
            )
            self.assertIn("all", r_sem["metrics"]["slices"])
            r_tab = ast1.train_sem_run(
                profile=prof, regime="sem_tabular_h4",
                tr_full=tr_s, tr_img=None, va_full=va_s, va_img=None,
                target_active=16_000, quant="int8", steps=16, batch_size=4, n_boot=0,
            )
            self.assertIn("all", r_tab["metrics"]["slices"])
            r_dk = ast1.train_sem_run(
                profile=prof, regime="dark_lowtex_2d",
                tr_full=tr_s, tr_img=tr_si, va_full=va_s, va_img=va_si,
                target_active=16_000, quant="int8", steps=16, batch_size=4, n_boot=0,
                dark_weight=2.0, early_stop_slice="dark_or_low_tex",
            )
            self.assertIn("ev_le_m2", r_dk["metrics"]["slices"])
            bl_s = ast1.run_baselines(profile=prof, regime="sem_target_2d", va_full=va_s, n_boot=0)
            self.assertGreaterEqual(len(bl_s["baselines"]), 2)
            bl_d = ast1.run_baselines(profile=prof, regime="dark_lowtex_2d", va_full=va_s, n_boot=0)
            self.assertIn("zml_park_expected_travel", bl_d["baselines"])


def main(argv: list[str] | None = None) -> int:
    global REQUIRE_JAX
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-jax", action="store_true", help="Fail if JAX/NumPy are not installed.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose unittest output.")
    args = parser.parse_args(argv)
    REQUIRE_JAX = args.require_jax

    t0 = time.monotonic()
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2 if args.verbose else 1).run(suite)
    elapsed = time.monotonic() - t0
    print(f"af/scripts/test_pipeline_smoke.py finished in {elapsed:.2f}s (jax_available={HAS_JAX})")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
