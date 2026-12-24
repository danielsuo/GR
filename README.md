# GR
Explorations in Ricoh GR firmware

**Web app:** [https://danielsuo.com/GR](https://danielsuo.com/GR) — 100% client-side, offline-ready
3-step WebAssembly PWA (adapted from [`danielsuo/x.5`](https://github.com/danielsuo/x.5)) to verify
your own official Ricoh firmware download (`.zip` or `fwdc*.bin`), save a checked stock backup,
stage/verify/clean a non-destructive Stage A SD trial pack, run safety-fenced in-RAM patch-manifest
dry-runs, and stage unmodified official stock firmware for factory restore. On-camera flash writes
remain gated off (`flashInstallEnabled: false` / `FLASH_INSTALL_ENABLED = false`) pending
physical-hardware sign-off.

Clean-room, device-free Rust workspace for firmware validation, local SD staging, closed-loop
autofocus simulation, and Core 3 Linux ARMv7-A/NEON parity testing across:

- **KB588** — Ricoh GR III `v2.21` (18.3 mm f/2.8, IMX293 26.35% 1D PDAF, BU24026GU, 2000 pps, lash = 28)
- **KB609** — Ricoh GR IIIx `v1.71` (26.1 mm f/2.8, IMX293 26.35% 1D PDAF, BU24026GU, 1500 pps, lash = 28)
- **KB636** — Ricoh GR IV `v1.21` (18.3 mm f/2.8, IMX571 62.53% 1D PDAF, BU24038GW, 2500 pps, lash = 10)

See [`SPEC.md`](SPEC.md) for the architecture, `AfObservation -> AfCommand` contract, 3-way
evaluation protocol, and hard firmware safety fence. No proprietary firmware bytes, flashable
payloads, or debug unlock tokens are stored in this repository.

## Layout

- **`fw/` (`gr-fw`)** — Official `.zip` & Ricoh Type-2 LZSS `fwdc*.bin` unpacker/verifier,
  read-only 16-byte tagged partition parser (`RES` archive + trailing `sum_u32_le == 0`), SHA-256
  verifier, `PartitionSafetyPolicy` / `PatchSpec` 8-partition safety fence, stock backup `.zip`,
  non-destructive Stage A SD pack & `DCIM`-safe cleanup, in-RAM patch-manifest dry-run builder,
  `no_std` clean-room `CameraSpec` tables, and AF/CAF/ZAF/Lens/Snap extractors (binary-backed
  tests skip when `GR_FW_DIR` is unset).
- **`wasm/` (`gr-wasm`)** — Thin `#![forbid(unsafe_code)]` `wasm-bindgen` bridge over `gr-fw`
  compiled to `wasm32-unknown-unknown` at build/deploy time (never checked into git).
- **`cli/` (`gr-cli`, binary `gr`)** — Matching local CLI (`list-supported`, `verify`, `backup`,
  `verify-backup`, `stage-trial`, `verify-sd`, `patch-dry-run`, `build-flash`, `restore-stage`,
  `clean-sd`) sharing 100% of its logic with `gr-fw` and `gr-wasm`.
- **`web/`** — Static 3-step PWA deployed to [https://danielsuo.com/GR](https://danielsuo.com/GR)
  via `.github/workflows/pages.yml` (`./web/build.sh` builds `.wasm` and PNG icons into gitignored
  `web/dist/`).
- **`af/core/` (`gr-af-core`)** — `#![no_std]` (`+ alloc`) `AfController` interface, stock-modeled
  baseline, and candidate hybrid AF controller. Zero dependency on `sim/*`.
- **`af/vision/` (`gr-af-vision`)** — ARMv7-A Cortex-A7 NEON `q7x8` INT8 depthwise 3×3 (`4+4+1`
  CHW8) + pointwise 1×1 (`4×32`) + `vqrdmulh.s32`/`vrshl.s32` requantization kernels and scalar
  `i32` reference.
- **`sim/camera/` (`gr-sim-camera`)** — Optics/MTF50, leadscrew stepper + backlash hysteresis
  plant, DNG-calibrated IMX293/IMX571 noise model (`ob` raw optical-black & `active` post-NR),
  2D depth-layered front-to-back occluded circular pillbox & horizontal split-pupil half-disc
  forward optics, pixel-derived 1D PDAF (ZNCC/SAD) + 2D directional/3×3-tile CDAF `STAT`,
  rendered-image subject MTF50, 4-tier LV FPS, and SR gyro.
- **`sim/world/` (`gr-sim-world`)** — 14-regime parametric scene generator, real linearized RGB-D
  patch loader with specular inverse-tonemap boost, `ForwardOpticsEvaluator` /
  `FocusBracketReplay`, `AfTraceRecord` & `DngBracketSweep` JSONL replay/calibration, and
  `data/manifest.json` v1.0.0 loader (with `split_lock_sha256` verification).
- **`sim/eval/` (`gr-sim-eval`)** — Locked 3-way (`train` / `val` / `locked_holdout`) scorer,
  deterministic hill-climber, 2D real-image RGB-D benchmark (`gr-sim rgbd`), and `gr-sim` CLI.
- **`sim/cpu/core3/` (`gr-core3-qemu`)** — Core 3 Linux ARMv7-A NEON parity runner and HTTP
  `Range`/`206`/`416` framing smoke test (`qemu-arm -cpu cortex-a7`).
- **`data/`** — Dataset metadata and gitignored `data/cache/` (see [`data/README.md`](data/README.md)).

## Quick Start

```bash
# Optional: check/install user-space qemu-arm and armv7-unknown-linux-musleabihf (no sudo)
./scripts/bootstrap_qemu.sh

# Offline tests, fixture-only 2D optics smoke & cleanliness check (no firmware or cache needed)
python3 -B data/fetch_and_verify.py --fixture-only --cache-dir /nonexistent
env -u GR_FW_DIR cargo test --workspace
cargo run --bin gr-sim -- rgbd --fixture-only
python3 scripts/check_clean.py

# Per-regime 14-regime parametric locked-holdout scoreboard (14,000 trials/camera)
cargo run --release --bin gr-sim -- --per-regime --json-out /tmp/gr_bench.json

# Real-image 2D RGB-D benchmark & hill-climb (150 scenes x 6 EV x 3 bodies; requires data/cache/)
cargo run --release --bin gr-sim -- rgbd --hill-climb-iters 32 --noise-mode ob \
  --json-out /tmp/gr_rgbd_ob.json --md-out /tmp/gr_rgbd_ob.md

# Local firmware verifier, backup & SD stager CLI (supply your own official Ricoh download)
cargo run --release -p gr-cli -- list-supported
cargo run --release -p gr-cli -- verify gr3_v221.zip
cargo run --release -p gr-cli -- backup gr3_v221.zip --out gr-backup-gr3-v2.21.zip
cargo run --release -p gr-cli -- stage-trial gr3_v221.zip --sd /path/to/card
cargo run --release -p gr-cli -- verify-sd /path/to/card
cargo run --release -p gr-cli -- patch-dry-run gr3_v221.zip --fence-self-test
cargo run --release -p gr-cli -- restore-stage gr-backup-gr3-v2.21.zip --sd /path/to/card
cargo run --release -p gr-cli -- clean-sd /path/to/card

# Build the static WebAssembly PWA into gitignored web/dist/
./web/build.sh

# Full 8-stage verification gate (includes GR_FW_DIR check, ARMv7 NEON QEMU parity & 2D RGB-D)
GR_FW_VERIFY_DIR=/path/to/unpacked ./scripts/verify.sh
```
