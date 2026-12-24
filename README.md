# GR
Explorations in Ricoh GR firmware

Clean-room, device-free Rust workspace for firmware validation, closed-loop autofocus simulation,
and Core 3 Linux ARMv7-A/NEON parity testing across:

- **KB588** — Ricoh GR III `v2.21` (18.3 mm f/2.8, IMX293 26.35% 1D PDAF, BU24026GU, 2000 pps, lash = 28)
- **KB609** — Ricoh GR IIIx `v1.71` (26.1 mm f/2.8, IMX293 26.35% 1D PDAF, BU24026GU, 1500 pps, lash = 28)
- **KB636** — Ricoh GR IV `v1.21` (18.3 mm f/2.8, IMX571 62.53% 1D PDAF, BU24038GW, 2500 pps, lash = 10)

See [`SPEC.md`](SPEC.md) for the architecture, `AfObservation -> AfCommand` contract, 3-way
evaluation protocol, and hard firmware safety fence. No proprietary firmware bytes, flashable
payloads, or debug unlock tokens are stored in this repository.

## Layout

- **`fw/` (`gr-fw`)** — Read-only 16-byte tagged partition parser (`RES` archive + trailing
  `sum_u32_le == 0`), SHA-256 verifier, `PartitionSafetyPolicy` / `PatchSpec` safety fence,
  `no_std` clean-room `CameraSpec` tables, and AF/CAF/ZAF/Lens/Snap extractors (binary-backed
  tests skip when `GR_FW_DIR` is unset).
- **`af/core/` (`gr-af-core`)** — `#![no_std]` (`+ alloc`) `AfController` interface, stock-modeled
  baseline, and candidate hybrid AF controller. Zero dependency on `sim/*`.
- **`af/vision/` (`gr-af-vision`)** — ARMv7-A Cortex-A7 NEON `q7x8` INT8 depthwise 3×3 (`4+4+1`
  CHW8) + pointwise 1×1 (`4×32`) + `vqrdmulh.s32`/`vrshl.s32` requantization kernels and scalar
  `i32` reference.
- **`sim/camera/` (`gr-sim-camera`)** — Optics/MTF50, leadscrew stepper + backlash hysteresis
  plant, IMX293/IMX571 noise model, 1D L/R PDAF + dual-band CDAF `STAT`, 4-tier LV FPS, SR gyro.
- **`sim/world/` (`gr-sim-world`)** — 14-regime exhaustive scene generator,
  `ForwardOpticsEvaluator` / `FocusBracketReplay`, `AfTraceRecord` & `DngBracketSweep` JSONL
  replay/calibration, and `data/manifest.json` loader seam.
- **`sim/eval/` (`gr-sim-eval`)** — Locked 3-way (`train` / `val` / `locked_holdout`) scorer,
  deterministic hill-climber, and `gr-sim` CLI.
- **`sim/cpu/core3/` (`gr-core3-qemu`)** — Core 3 Linux ARMv7-A NEON parity runner and HTTP
  `Range`/`206`/`416` framing smoke test (`qemu-arm -cpu cortex-a7`).
- **`data/`** — Dataset metadata and gitignored `data/cache/` (see [`data/README.md`](data/README.md)).

## Quick Start

```bash
# Optional: check/install user-space qemu-arm and armv7-unknown-linux-musleabihf (no sudo)
./scripts/bootstrap_qemu.sh

# Offline tests & cleanliness check (no firmware binaries needed)
env -u GR_FW_DIR cargo test --workspace
python3 scripts/check_clean.py

# Per-regime 14-regime locked-holdout scoreboard (14,000 trials/camera)
cargo run --release --bin gr-sim -- --per-regime --json-out /tmp/gr_bench.json

# Full 7-stage verification gate (includes GR_FW_DIR check + ARMv7 NEON QEMU parity)
GR_FW_VERIFY_DIR=/path/to/unpacked ./scripts/verify.sh
```
