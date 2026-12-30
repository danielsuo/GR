# `af/` — Camera-Agnostic Autofocus Research & Runtime

`af/` is a clean-room, camera-general autofocus workspace covering optics/plant
profiles, data synthesis, JAX model training and QAT export, closed-loop
Pareto benchmarking, and `#![no_std]` integer-only runtime crates.

- **Language split:** **Rust** for `af/{core,vision,data,hil}`, `sim/*`, and
  `fw/*`; **JAX** (canonical, single training framework) for training and QAT
  -> quantized binary weights -> Rust `af/vision` with LSB parity checks.
- **Clean boundary:** `af/` contains zero firmware addresses, register offsets,
  proprietary bytes, or stored training datasets. Camera-specific firmware
  integration lives strictly under `fw/hooks/` and `fw/hil/` (e.g.
  `fw/hil/ricoh-gr-iv/`).

## Directory Index

| Path | Role |
|---|---|
| [`af/core/`](core/) | `#![no_std]` Rust AF control, phase/contrast fusion, tracking, and anti-backlash policy |
| [`af/vision/`](vision/) | `#![no_std]` Rust integer-only neural inference runtime & SIMD/NEON kernels |
| `af/profiles/` | Declarative `CameraProfile` & interchangeable-lens TOML specs (auto-discovered by `af/scripts/`) |
| `af/data/` | `gr-af-data` Rust raw-to-final, zero-stored-data, missing-data-tolerant shard pipeline |
| `af/hil/` | Camera-agnostic tethered hardware-in-the-loop (HIL) transport, sys-ID, and safe A/B runner |
| [`af/scripts/`](scripts/) | Reproducible CLI scripts for data fetching, JAX training/QAT export, benchmarking, and smoke tests |
| [`af/skills/`](skills/) | Modular, OSS-clean agent playbooks (`SKILL.md`) for every stage of AF research |
| `fw/hooks/`, `fw/hil/` | *(Outside `af/`)* Camera-specific firmware hooks and device-side HIL shims |

## Research Skills (`af/skills/`)

| Skill | Focus |
|---|---|
| [`source-data`](skills/source-data/SKILL.md) | Permissive SPDX curation, zero-stored-data pipeline, `valid_mask`, multi-layer leakage gate |
| [`model-lens-and-camera`](skills/model-lens-and-camera/SKILL.md) | `CameraProfile` optics, CFA (Bayer/X-Trans), PDAF/CDAF, actuators, body/lens/zoom, IBIS/OIS, sys-ID |
| [`build-world`](skills/build-world/SKILL.md) | Layered depth/alpha occlusion, linear HDR speculars, motion/gyro, 14 regimes, DR, 3-way splits |
| [`discover-models`](skills/discover-models/SKILL.md) | Sub-problem split, classical/neural/Sparse-MoE search, MAC/RAM/mJ roofline, scaling laws |
| [`train-models`](skills/train-models/SKILL.md) | Pure-JAX heteroscedastic + `valid_mask` loss, distillation, MoE balance, STE QAT, `AFQW` v1 export |
| [`evaluate-and-hillclimb`](skills/evaluate-and-hillclimb/SKILL.md) | Closed-loop metrics, 2D/3D Pareto HV, nominal+DR, paired A/B gates, val-only tuning & holdout audit |
| `tether-and-calibrate` | Tethered camera-in-the-loop calibration & safe live A/B (`af/skills/tether-and-calibrate/`, paired with `af/hil/`) |

## Camera & Lens Presets

Every script accepts `--camera <preset|path.toml>`. It loads
`af/profiles/<camera>.toml` when present and otherwise falls back to validated
built-in presets in [`af/scripts/af_common.py`](scripts/af_common.py):

| Preset | Sensor / CFA | Lens / Mount | Phase Detect | Stabilization |
|---|---|---|---|---|
| `ricoh_gr4` | `3.76 µm` Bayer 2×2 | `18.3 mm f/2.8` fixed, 2-stop ND | Masked 1D (`62.53%`) | IBIS |
| `ricoh_gr3` | `3.91 µm` Bayer 2×2 | `18.3 mm f/2.8` fixed, 2-stop ND | Masked 1D (`26.35%`) | IBIS |
| `ricoh_gr3x` | `3.91 µm` Bayer 2×2 | `26.1 mm f/2.8` fixed, 2-stop ND | Masked 1D (`26.35%`) | IBIS |
| `fuji_x100vi` | `3.04 µm` X-Trans 6×6 | `23 mm f/2.0` fixed unit-focus, 4-stop ND | Masked 1D (`99%`) | IBIS |
| `fuji_xt30iii` | `3.76 µm` X-Trans 6×6 | X-mount (`xf_23mm_f2`, `xc_15_45mm_ois`) | Masked 1D (`99%`) | None / Lens OIS |
| `ref_ff_dualpixel` | `6.00 µm` Bayer 2×2 | `50 mm f/1.4` (`ref_ff` mount), VCM | Dual-Pixel (`90%`) | IBIS |
| `ref_compact_cdaf` | `3.91 µm` Bayer 2×2 | `23 mm f/2.0` fixed, stepper | None (CDAF-only) | None |

*(Public clean-room specs; uncalibrated actuators carry
`actuator.is_estimated = true` until replaced by per-body sys-ID.)*

## End-to-End Quickstart

```bash
# 0. Install canonical JAX training deps (CPU; or jax[cuda12] / jax[tpu])
pip install -r af/scripts/requirements.txt

# 1. Generate deterministic offline smoke shards (or drop --smoke to run gr-af-data)
./af/scripts/fetch_data.sh --camera ricoh_gr4 --out-dir /tmp/af_data --seed 20261224 --smoke

# 2. Train in JAX with STE QAT and export CRC-32-checked AFQW v1 weights
python3 -B af/scripts/train.py --camera ricoh_gr4 --family moe \
  --active-params 8000 --experts 4 --top-k 1 --quant mixed \
  --data-dir /tmp/af_data --out-dir /tmp/af_run --seed 20261224

# 3. Benchmark closed-loop (nominal + DR), 2D/3D Pareto HV, and model microbench
./af/scripts/bench.sh --smoke --camera ricoh_gr4 --split val \
  --weights /tmp/af_run/model.afqw --checkpoint /tmp/af_run/checkpoint.json \
  --out-dir /tmp/af_bench

# 4. Try an interchangeable-lens X-Trans zoom or a CDAF-only camera
./af/scripts/bench.sh --smoke --camera fuji_xt30iii --lens xc_15_45mm_ois \
  --focal-length-mm 45 --out-dir /tmp/af_bench_xt30
./af/scripts/fetch_data.sh --camera ref_compact_cdaf --out-dir /tmp/af_cdaf --smoke
python3 -B af/scripts/train.py --camera ref_compact_cdaf --family auto \
  --data-dir /tmp/af_cdaf --out-dir /tmp/af_cdaf_run

# 5. Run the fast offline verification suite and repo cleanliness gate
python3 -B af/scripts/test_pipeline_smoke.py
python3 -B scripts/check_clean.py
```

## Scripts Reference

- [`af/scripts/fetch_data.sh`](scripts/fetch_data.sh) — Wraps
  `gr-af-data run --camera ... --out-dir ... --purge-raw` and provides offline
  `--smoke` fixture shards with JSON + Markdown summaries.
- [`af/scripts/train.py`](scripts/train.py) — Pure-JAX trainer across
  `split_pupil`, `defocus`, `scene`, and `moe` (`--family auto` routes
  CDAF-only bodies to `defocus`), `valid_mask` loss masking, `jax.custom_vjp`
  STE QAT (`int8`/`int4`/`mixed`), `jax.sharding` data parallelism,
  fail-closed `obs`-vs-`gt` and holdout checks, and `AFQW` v1 export
  (`--verify-export` works without JAX).
- [`af/scripts/bench.py`](scripts/bench.py) &
  [`af/scripts/bench.sh`](scripts/bench.sh) — Runs `gr-sim-eval` (`gr-sim
  pareto`) when available or a clearly tagged `analytic_reference` backend,
  nominal + DR sweeps, exact 2D/3D Pareto HV, `AFQW` v1 microbenchmarks,
  baseline-vs-candidate regression diffs, and `--confirm-holdout-audit` gating.
- [`af/scripts/af_common.py`](scripts/af_common.py) — Shared typed
  `CameraProfile`, `ValidMask`, `SkipReason`, shard loader, feature extractor,
  and `AFQW` v1 codec/reference evaluator.
- [`af/scripts/test_pipeline_smoke.py`](scripts/test_pipeline_smoke.py) — Fast
  offline (`< 20s`) lint, JAX training/export/parity, and benchmark smoke suite.
