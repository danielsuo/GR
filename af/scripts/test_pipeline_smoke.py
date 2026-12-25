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
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import af_common as ac  # noqa: E402
import bench  # noqa: E402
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
            (pdir / "ricoh_gr4.toml").write_text(
                'camera_id = "ricoh_gr4"\n[lens]\nfocal_length_mm = 18.5\nfocal_range_mm = [18.5, 18.5]\n',
                "utf-8",
            )
            prof = ac.load_camera_profile("ricoh_gr4", repo_root=root)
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
