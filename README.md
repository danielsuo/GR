# GR

Clean-room multi-camera firmware tooling, tethered testing, and whole-system autofocus in Rust.

- **Web app:** [https://libimg.github.io/camera/](https://libimg.github.io/camera/) — 100% client-side,
  offline-ready WebAssembly PWA for multi-camera firmware inspection (read-only Panasonic Lumix
  `.bin`/`.lin`, Fujifilm X `.DAT`, and Fujifilm X half `.DAT` reports) plus Ricoh GR III/IIIx/IV
  pinned verification, checked stock backups, reversible Stage A SD trial packs, and safety-fenced
  in-RAM patch-manifest dry-runs.
- **`x.5` (Fujifilm X half):** [https://libimg.github.io/camera/x.5/](https://libimg.github.io/camera/x.5/) —
  standalone, 100% client-side WebUSB/WebAssembly PWA for Fujifilm X half (`X-HF1`, `Ver. 2.00` →
  `v2.0.0-x.5.1`) native in-camera uncompressed DNG 1.4 + JPEG setup (mandatory verified backup,
  `G1`–`G8` safety gates, one-step restore, emergency `firmware.brn` recovery) and offline
  `.RAW` → DNG 1.4 conversion. See [`docs/fujifilm_xhalf.md`](docs/fujifilm_xhalf.md).
- **Autofocus Lab:** [https://libimg.github.io/camera/af-lab/](https://libimg.github.io/camera/af-lab/) —
  interactive 60 fps browser lab running the production `#![no_std]` Rust/WASM autofocus stack.
- **Repository:** [https://github.com/libimg/camera](https://github.com/libimg/camera) (existing
  `gr-*` and `x5-*` Cargo package names are preserved for stability).

Every layer separates a shared, vendor-agnostic core (`fw`, `fw/hooks`, `af`, `sim`, `cli`,
`wasm`, `web`) from strictly isolated per-vendor and per-body targets. No proprietary firmware
bytes, binary dumps, decryption keys, unverified header guesses, or debug unlock tokens exist in
this repository. The shared `gr`/`gr-wasm` dispatcher, Ricoh GR III/IIIx/IV, Panasonic Lumix, and
Fujifilm X targets keep persistent flash writes unconditionally disabled
(`FLASH_INSTALL_ENABLED = false`, `flash_write_allowed = false`); the Fujifilm X half
`v2.0.0-x.5.1` `DRAM CODE`-only reversible patcher is strictly isolated to
`fw/src/targets/fujifilm_xhalf`, `cli/x5` (`x5`), and `wasm/x5` (`web/x.5/`) behind exact stock
SHA-256 verification and mandatory `G1`–`G8` gates (MIT-licensed; see
[`fw/src/targets/fujifilm_xhalf/LICENSE`](fw/src/targets/fujifilm_xhalf/LICENSE)).

## Registered Camera & Lens Targets

Run `cargo run -p gr-cli -- targets` (or `--json`) to inspect the live catalog (`gr_fw::CAMERA_TARGETS`).

| Canonical Target | Legacy Aliases | Vendor | Kind | Support Tier | Enabled Capabilities | Flash Write |
|---|---|---|---|---|---|---|
| `ricoh-gr3` | `gr3`, `kb588` | Ricoh | Fixed-lens body (GR III, 18.3 mm f/2.8, pinned `v2.21`) | `container_verify_and_ram_trial` | Inspect, pinned verify, stock backup, reversible SD trial, in-RAM patch dry-run, AF sim | Never |
| `ricoh-gr3x` | `gr3x`, `kb609` | Ricoh | Fixed-lens body (GR IIIx, 26.1 mm f/2.8, pinned `v1.71`) | `container_verify_and_ram_trial` | Inspect, pinned verify, stock backup, reversible SD trial, in-RAM patch dry-run, AF sim | Never |
| `ricoh-gr4` | `gr4`, `kb636` | Ricoh | Fixed-lens body (GR IV, 18.3 mm f/2.8, pinned `v1.21`) | `container_verify_and_ram_trial` | Inspect, pinned verify, stock backup, reversible SD trial, in-RAM patch dry-run, stock tether HIL, AF sim | Never |
| `panasonic-gm1` | `gm1`, `dmc-gm1` | Panasonic Lumix | Interchangeable MFT body (DMC-GM1, 16 MP, 240 fps CDAF) | `container_inspect_read_only` | Read-only `.bin` inspect (`UPD\0`/`panasonic\0` header, IEEE CRC-32, crypto/hash mode, section count, ECDSA-signed status, zero keys); `af/hil` `panasonic_gm1_12_32` profile + trait-based `cam.cgi` protocol adapter | Never |
| `panasonic-gm5` | `gm5`, `dmc-gm5` | Panasonic Lumix | Interchangeable MFT body (DMC-GM5, 16 MP, EVF, 240 fps CDAF) | `container_inspect_read_only` | Read-only `.bin` inspect (`UPD\0`/`panasonic\0` header, IEEE CRC-32, crypto/hash mode, section count, ECDSA-signed status, zero keys); `af/hil` `panasonic_gm5_12_32` profile + trait-based `cam.cgi` protocol adapter | Never |
| `panasonic-h-fs12032` | `h-fs12032`, `lumix-12-32` | Panasonic Lumix | Interchangeable MFT lens (12–32 mm f/3.5–5.6 ASPH. MEGA O.I.S.) | `container_inspect_read_only` | Read-only `.lin` inspect (32-B `PL` header/trailer, `sum_all_u32_le == 0`, device ID `0x1020`, load addr, payload size, version); `af/hil` 32-zone MFT lens safety table (`1,570–3,797` steps, `0.20/0.30 m` MFD) | Never |
| `fujifilm-x100vi` | `x100vi`, `fuji_x100vi` | Fujifilm | Fixed-lens body (X100VI, 40.2 MP X-Trans, 23 mm f/2 II) | `tether_and_sim_only` | AF sim, read-only `FPUPDATE.DAT` inspect | Never |
| `fujifilm-xt30iii` | `xt30iii`, `fuji_xt30iii` | Fujifilm | Interchangeable X-mount body (X-T30 III, 26.1 MP X-Trans) | `tether_and_sim_only` | AF sim, read-only `FPUPDATE.DAT` inspect | Never |
| `fujifilm-xf23f2` | `xf23f2` | Fujifilm | Interchangeable X-mount lens (XF 23 mm f/2 R WR) | `tether_and_sim_only` | AF sim (with X-T30 III), read-only `XF*.DAT` inspect | Never |
| `fujifilm-xc15-45` | `xc15-45`, `fuji_xt30iii_xc15_45` | Fujifilm | Interchangeable X-mount lens (XC 15–45 mm f/3.5–5.6 OIS PZ) | `tether_and_sim_only` | AF sim (with X-T30 III), read-only `XC*.DAT` inspect | Never |
| `fujifilm-xhalf` | `xhalf`, `x-half`, `x-hf1`, `x.5`, `x5`, `kc36d10` | Fujifilm | Fixed-lens body (X half / `X-HF1`, 17.7 MP 1" IMX283, 10.8 mm f/2.8, iCatch `SPCA6500`, pinned `Ver. 2.00` / `2.00.06`) | `isolated_gated_patcher` | Read-only `SUNP BURN FILE` inspect in `gr`; isolated `x.5` (`v2.0.0-x.5.1`) Tier-0 RAM trial, mandatory verified backup, `DRAM CODE`-only DNG 1.4 patch/stage/install, R1/R2/R3 restore, offline `raw2dng` | Never in `gr`; isolated `x.5` only (`G1`–`G8` gated) |

In addition to registered hardware targets, `af/profiles/` includes vendor-neutral reference
profiles (`ref_ff_dualpixel`, `ref_compact_cdaf`) for cross-sensor autofocus benchmarking.

## Non-Bypassable Zero-Flash Safety Fence

Every vendor carries a compile-time-verified `FlashSafetyPolicy` with no runtime `--force` or
JavaScript override:

- **Zero flash or NVRAM writes:** `/dev/mtd*`, `/dev/nand*`, `/dev/mmcblk0*`, `/dev/ubi*`,
  `/dev/spidev*`, `/sys/class/mtd*`, `/proc/mtd`, and flash utilities (`nandwrite`, `flashcp`,
  `flash_erase`, `fw_setenv`, `mtd_debug`, `ubiupdatevol`, `ubiformat`) are hard-blocked.
- **Blocked SD-root updater globs:** case-insensitive blocks across Ricoh (`fwdc*.bin`,
  `gr*_fw.bin`, `firmware.bin`), Panasonic Lumix (`*.bin` body, `*.lin` lens), and Fujifilm
  (`FPUPDATE.DAT`, `XF*.DAT`, `GF*.DAT`, `XC*.DAT`, `FWUP*.DAT`, plus X half `firmware.brn` /
  `*.brn` in the shared `gr` dispatcher).
- **Fail-closed capability gating:** attempting SD trial staging, container verification, stock
  backup creation, or in-RAM patch dry-runs on any `container_inspect_read_only`,
  `tether_and_sim_only`, or `isolated_gated_patcher` target in `gr` fails closed with
  `UnsupportedForTarget` (`[E_TARGET_UNSUPPORTED]`).
- **Partition & service-mode protection:** Ricoh's 8 boot/MCU/calibration partitions (`BOOTPARA`,
  `DRAMPARA`, `PARTPARA`, `M0`, `BOOT`, `CPU`, `SRIC`, `FDRVPARA`), 100% of Panasonic/Fujifilm X
  body, lens MCU, and EEPROM regions, and Fujifilm X half's Stage-1 `ISP`, `DRAMPAR`, Linux,
  `RES A/B`, and 21 `HDR3` calibration files are write-fenced.
- **Power-cycle to 100% stock:** in the shared `gr` workflow (and `x.5` Tier-0 RAM trial), removing
  the SD/microSD card and power-cycling leaves every body and lens running unmodified stock
  firmware. `DCIM/` photos are never touched. (Persistent X half `v2.0.0-x.5.1` installs are
  performed only via `x5` / `web/x.5/` with mandatory backup and R1/R2/R3 return to stock.)

## Workspace Layout

- **`fw/` (`gr-fw`)** — `#![forbid(unsafe_code)]` (`#![no_std]` core + `std` inspection/staging)
  multi-camera `catalog` (`VendorId`, `TargetKind`, `CpuArch`, `OsKind`, `SupportTier`,
  `CapabilitySet`, `FlashSafetyPolicy`, `CAMERA_TARGETS`), unified read-only
  `inspect_firmware_bytes` and fail-closed `stage_trial_pack_for_target`, and isolated vendor
  modules under `fw/src/targets/{ricoh_gr,panasonic_lumix,fujifilm_x,fujifilm_xhalf}.rs`.
- **`fw/hooks/` (`gr-fw-hooks`)** — `#![forbid(unsafe_code)]` camera-agnostic `#![no_std]` AF hook,
  code-cave layout, actuator safety envelope, and volatile shared-RAM mailbox/seqlock/CRC-32
  telemetry contract (`contract.rs`), isolated Ricoh targets (`targets::{ricoh_gr3,ricoh_gr4}`),
  and `std`-gated freestanding ARMv7 C++17 cave builder (zero GPL dependency).
- **`fw/hil/ricoh_gr4/` (`gr-fw-hil-ricoh-gr4`)** — Isolated zero-flash Ricoh GR IV stock-tether
  and volatile RAM-daemon HIL target implementing `gr-af-hil` transports.
- **`cli/` (`gr-cli`, binary `gr`)** — Multi-camera CLI (`targets`, `inspect`, `profiles`,
  `list-supported`, `verify`, `backup`, `verify-backup`, `stage-trial`, `verify-sd`,
  `patch-dry-run`, `build-flash`, `restore-stage`, `clean-sd`) backed 100% by `gr-fw` and
  `gr-af-core`.
- **`cli/x5/` (`x5-cli`, binary `x5`)** — Isolated Fujifilm X half (`X-HF1`) native CLI (`probe`,
  `identify-fw`, `verify-fw`, `trial`, `backup`, `stage`, `install`, `revert-stage`, `raw2dng`)
  over `gr_fw::targets::fujifilm_xhalf`, keeping vendored `rusb`/libusb and Tier-2 USB install out
  of zero-flash `gr-cli`.
- **`wasm/` (`gr-wasm`)** — Thin `#![forbid(unsafe_code)]` `wasm-bindgen` bridge over `gr-fw` and
  `gr-af-core::profiles`, exposing multi-camera `list_camera_targets` and `inspect_firmware_any`
  alongside the existing web worker entry points.
- **`wasm/x5/` (`x5-wasm`)** — Isolated `#![forbid(unsafe_code)]` `wasm-bindgen` bridge over
  `gr_fw::targets::fujifilm_xhalf` for the `web/x.5/` WebUSB/DNG Web Worker.
- **`web/`** — Self-hosted offline multi-camera firmware verifier & read-only inspector PWA
  (consuming `list_camera_targets` and `inspect_firmware_any` under strict CSP with zero inline
  styles), standalone Fujifilm X half PWA (`web/x.5/`), and interactive Autofocus Lab
  (`web/af-lab/`), built into gitignored `web/dist/` by `./web/build.sh`.
- **`af/` (`gr-af-core`, `gr-af-vision`, `gr-af-hil`, `gr-af-data`, `af/profiles/`)** —
  Firmware-free, camera-agnostic `#![no_std]` autofocus controllers, quantized INT8 vision
  runtimes (scalar + Cortex-A7 NEON), declarative camera/lens TOML profiles, zero-flash tethered
  calibration/evaluation protocol (including `GuardedTransport`, `panasonic_gm1_12_32` /
  `panasonic_gm5_12_32` MFT safety profiles, and the trait-based `panasonic_wifi` `cam.cgi` codec
  and `TetherTransport` adapter with zero raw sockets), and training/dataset pipeline.
- **`sim/` (`gr-sim-camera`, `gr-sim-world`, `gr-sim-eval`, `gr-af-lab-wasm`, `gr-core3-qemu`,
  `gr-sim-cpu-rtos`)** — Closed-loop 2D forward optics, actuator/backlash/battery physics,
  14-regime and real RGB-D locked 3-way evaluation (`gr-sim`), browser lab WASM engine, and
  vendor-agnostic ARM CPU harness infrastructure: `sim/cpu/core3` (ARMv7-A Linux Cortex-A7
  NEON/VFPv4 QEMU parity runner) and `sim/cpu/rtos` (GPL-isolated Unicorn ARM32 RTOS harness with
  Ricoh GR target fixtures under `targets::ricoh_gr`).
- **`docs/`** — [`SPEC.md`](SPEC.md) (architecture, safety & evaluation spec),
  [`docs/adding_a_camera.md`](docs/adding_a_camera.md) (new vendor/body/lens onboarding guide),
  [`docs/fujifilm_xhalf.md`](docs/fujifilm_xhalf.md) (Fujifilm X half `x.5` specification,
  `I1`–`I6`/`G1`–`G8` safety proof, and DNG 1.4 pipeline), and
  [`docs/harnessed_functions.md`](docs/harnessed_functions.md) (Ricoh GR family RTOS & cave
  reference).

## Quick Start

```bash
# List all registered camera bodies, lenses, capability tiers, and zero-flash safety policies
cargo run -p gr-cli -- targets
cargo run -p gr-cli -- targets --json

# Read-only firmware inspection across Ricoh GR, Panasonic Lumix (.bin/.lin), and Fujifilm (.DAT)
# (supply your own official vendor download; auto-detects or accepts --target <slug>)
cargo run -p gr-cli -- inspect path/to/gr4_v121.zip
cargo run -p gr-cli -- inspect path/to/GM1__V11.bin --target panasonic-gm1
cargo run -p gr-cli -- inspect path/to/ES102012.lin --target panasonic-h-fs12032
cargo run -p gr-cli -- inspect path/to/FPUPDATE.DAT --target fujifilm-x100vi

# Inspect built-in camera-agnostic AF simulation profiles (bodies, lenses, and zoom settings)
cargo run -p gr-cli -- profiles
cargo run -p gr-cli -- profiles --camera fuji_xt30iii_xc15_45 --zoom-mm 35

# Ricoh GR III / IIIx / IV pinned verification, stock backup & reversible SD trial workflow
# (accepts canonical `ricoh-gr3`/`ricoh-gr3x`/`ricoh-gr4` or legacy `gr3`/`gr3x`/`gr4`)
cargo run --release -p gr-cli -- list-supported
cargo run --release -p gr-cli -- verify gr3_v221.zip --target ricoh-gr3
cargo run --release -p gr-cli -- backup gr3_v221.zip --out gr-backup-gr3-v2.21.zip
cargo run --release -p gr-cli -- stage-trial gr3_v221.zip --sd /path/to/card
cargo run --release -p gr-cli -- verify-sd /path/to/card
cargo run --release -p gr-cli -- patch-dry-run gr3_v221.zip --fence-self-test
cargo run --release -p gr-cli -- restore-stage gr-backup-gr3-v2.21.zip --sd /path/to/card
cargo run --release -p gr-cli -- clean-sd /path/to/card

# Fujifilm X half (X-HF1, x.5) isolated CLI & offline RAW -> DNG 1.4 converter
cargo run --release -p x5-cli -- identify-fw --list-supported
cargo run --release -p x5-cli -- raw2dng DSCF0001.RAW

# Offline workspace tests, multi-camera AF simulation smoke & multi-vendor hygiene check
python3 -B data/fetch_and_verify.py --fixture-only --cache-dir /nonexistent
env -u GR_FW_DIR -u X5_TEST_FPUPDATE_DAT cargo test --locked --workspace
cargo run --bin gr-sim -- profile --camera all --trials 90
cargo run --bin gr-sim -- rgbd --fixture-only
python3 -B scripts/check_clean.py

# Build the static WebAssembly PWA + Autofocus Lab into gitignored web/dist/
./web/build.sh
```

