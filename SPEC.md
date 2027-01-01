# Architecture, Safety & Evaluation Specification

Multi-camera open firmware tooling, tethered hardware-in-the-loop (HIL) testing,
and whole-system autofocus workspace spanning multiple vendors, camera bodies, and interchangeable
lenses — currently Ricoh GR (`ricoh-gr-iii`, `ricoh-gr-iiix`, `ricoh-gr-iv`), Panasonic Lumix
(`panasonic-gm1`, `panasonic-gm5`, `panasonic-h-fs12032` 12–32 mm f/3.5–5.6 MEGA O.I.S.),
Fujifilm X (`fujifilm-x100vi`, `fujifilm-x-t30-iii`, `fujifilm-xf23f2`, `fujifilm-xc15-45`),
Fujifilm X half (`fujifilm-x-half`, `X-HF1` / `x.5`), and
reference optical profiles (`ref_ff_dualpixel`, `ref_compact_cdaf`).

The repository lives at [`github.com/libimg/camera`](https://github.com/libimg/camera)
([`libimg.github.io/camera/`](https://libimg.github.io/camera/)) and keeps existing `gr-*` Cargo package names while
enforcing strict vendor-agnostic interfaces at every layer. Every camera-specific directory,
Pages route, catalog slug, doc, changelog, and AF profile TOML follows canonical Apotelyt-style
lowercase hyphenated `<manufacturer>-<model>` naming (e.g. `ricoh-gr-iv`, `fujifilm-x-half`,
`fujifilm-x-t30-iii`, `panasonic-gm1`). See [`docs/adding_a_camera.md`](docs/adding_a_camera.md)
for the target onboarding workflow and naming convention.

## 1. Repository Layout & Dependency Boundaries

```text
fw/                  gr-fw               #![no_std] (+ std) multi-camera target catalog, SupportTier, CapabilitySet,
                                         non-bypassable FlashSafetyPolicy, read-only inspect_firmware_bytes dispatch,
                                         and isolated fw/src/targets/{ricoh-gr,ricoh-gr-iv,panasonic-lumix,fujifilm-x,fujifilm-x-half}/
fw/hooks/            gr-fw-hooks         #![no_std] (+ std) vendor-agnostic AF hook, cave, actuator-fence & shared-RAM
                                         mailbox/telemetry contract (contract.rs) + isolated targets::{ricoh_gr3,ricoh_gr4}
                                         + fw/hooks/ricoh-gr-iv/ & freestanding ARMv7 C++17 cave builder (zero GPL dependency)
fw/hil/ricoh-gr-iv/  gr-fw-hil-ricoh-gr4 Isolated zero-flash Ricoh GR IV v1.21 stock tether & volatile RAM daemon target
cli/                 gr-cli              Multi-camera `gr` CLI (targets, inspect, profiles, verify, backup, stage-trial, ...)
cli/ricoh-gr-iv/     ricoh-gr-iv-cli     Isolated Ricoh GR IV `ricoh-gr-iv` CLI (v1.21-gr4.3 build, verify, diff, changelog, ...)
cli/fujifilm-x-half/ fujifilm-x-half-cli Isolated Fujifilm X half `fujifilm-x-half` CLI (probe, identify-fw, verify-fw, trial,
                                         backup, stage, install, revert-stage, raw2dng, changelog; confines vendored rusb/libusb)
wasm/                gr-wasm             #![forbid(unsafe_code)] wasm-bindgen bridge (list_camera_targets, inspect_firmware_any,
                                         plus preserved Ricoh GR verification/staging and AF profile exports)
wasm/ricoh-gr-iv/    ricoh-gr-iv-wasm    Isolated #![forbid(unsafe_code)] wasm-bindgen bridge for web/ricoh-gr-iv/ patcher worker
wasm/fujifilm-x-half/ fujifilm-x-half-wasm Isolated #![forbid(unsafe_code)] wasm-bindgen bridge for web/fujifilm-x-half/ worker
web/                                     Self-hosted offline multi-camera verifier/inspector PWA, standalone patcher PWAs
                                         (web/ricoh-gr-iv/, web/fujifilm-x-half/), and Autofocus Lab (web/af-lab/)
af/core/             gr-af-core          #![no_std] (+ alloc/std/embedded-abi) CameraProfile, AfController, whole-system AF
af/vision/           gr-af-vision        #![no_std] (+ alloc/std/neon) quantized INT8 AF/subject networks (scalar + ARMv7 NEON)
af/hil/              gr-af-hil           Vendor-agnostic zero-flash tethered transport, sysid, bracket & A/B engine
                                         (+ GM1/GM5 H-FS12032 MFT safety profiles & trait-based panasonic_wifi cam.cgi adapter)
af/data/             gr-af-data          Leakage-fenced optical/RGB-D dataset builder & shard verifier
af/profiles/                             Apotelyt-named CameraProfile TOML presets (<manufacturer>-<model>.toml + ref_*.toml)
af/skills/ & af/scripts/                 Vendor-agnostic research playbooks, training, and benchmark drivers
sim/camera/          gr-sim-camera       2D split-pupil/defocus forward optics, backlash/hysteresis plant, noise, battery, IMU
sim/world/           gr-sim-world        14-regime scenes, real linearized RGB-D loader, focus-bracket/JSONL trace replay
sim/eval/            gr-sim-eval         Locked 3-way (train/val/locked_holdout) scorer, Pareto evaluator, `gr-sim` CLI
sim/wasm/            gr-af-lab-wasm      #![no_std] + alloc real-time dual-instance Autofocus Lab WASM engine (no fw/sim deps)
sim/cpu/core3/       gr-core3-qemu       Vendor-agnostic ARMv7-A Linux (Cortex-A7 NEON/VFPv4) QEMU parity & HTTP Range/206 harness
sim/cpu/rtos/        gr-sim-cpu-rtos     Vendor-agnostic Unicorn ARM32 RTOS harness (GPL-isolated) + Ricoh GR target fixtures
scripts/                                 Multi-vendor cleanliness/isolation fence (check_clean.py) & ARMv7 QEMU verifiers
changelogs/                              Stored versioned changelogs (<manufacturer>-<model>.md; indexed by CHANGELOG.md)
data/ & docs/                            Dataset manifest/calibration metadata (cache gitignored) & target documentation
```

**Compile-time isolation rules (enforced by `scripts/check_clean.py` and CI):**

1. **Firmware-free & oracle-free `af/`:** `gr-af-core` depends only on `libm` and `serde`;
   `gr-af-vision` depends only on `gr-af-core` and `no_std` `thiserror`. Neither may depend on
   `fw/*` or `sim/*` or reference any vendor's firmware virtual addresses, partition tags, updater
   filenames, or register offsets.
2. **Per-vendor isolation inside `fw/` and `fw/hooks/`:** All Ricoh Type-2 LZSS container, tagged
   partition, stock backup, Stage A SD trial-pack, and `A7RTOS` extractor code lives strictly
   inside `fw/src/targets/ricoh-gr/`, while the isolated Ricoh GR IV `v1.21-gr4.3` clean-room
   patcher (`CFW_FLASH_STAGE_ENABLED = false`) lives in `fw/src/targets/ricoh-gr-iv/` (see
   [`docs/ricoh-gr-iv.md`](docs/ricoh-gr-iv.md)). Panasonic Lumix `.bin`/`.lin` inspection lives
   in `fw/src/targets/panasonic-lumix/`; Fujifilm X `.DAT` inspection lives in
   `fw/src/targets/fujifilm-x/`; Fujifilm X half (`X-HF1`, `x.5`) `SUNP BURN FILE` verification,
   `G1`–`G8`-gated `v2.0.0-x.5.2` patching, SD staging/recovery, and offline `raw2dng` live in
   `fw/src/targets/fujifilm-x-half/` (all wired via `#[path = "<dir>/mod.rs"]` in
   `fw/src/targets/mod.rs`). Camera-agnostic hook and mailbox contracts live in
   `fw/hooks/src/contract.rs`, free of Ricoh virtual addresses or partition names, while Ricoh
   hook targets live under `fw/hooks/src/targets/{ricoh_gr3,ricoh_gr4}.rs` and tethered hardware
   adapters under `fw/hil/<target>/`.
3. **Simulation & GPL confinement:** `gr-fw`, `gr-fw-hooks`, `gr-fw-hil-ricoh-gr4`, `gr-cli`,
   `ricoh-gr-iv-cli`, `fujifilm-x-half-cli`, `gr-wasm`, `ricoh-gr-iv-wasm`,
   `fujifilm-x-half-wasm`, `gr-af-lab-wasm`, `gr-af-core`, and `gr-af-vision` have zero
   dependency on `sim/*` or Unicorn. `unicorn-engine` is confined exclusively to `gr-sim-cpu-rtos`.

## 2. Multi-Camera Target Catalog & Capability Tiers

`gr_fw::catalog` (available in `#![no_std]` and `std`) defines the single source of truth for
registered hardware in `CAMERA_TARGETS`:

- **`VendorId`:** `Ricoh`, `Panasonic`, `Fujifilm`.
- **`TargetKind`:** `FixedLensBody`, `InterchangeableBody`, `InterchangeableLens`.
- **`CpuArch` & `OsKind`:** `Armv7aCortexA7 | UnverifiedBodySoc | UnverifiedLensMcu` and
  `HybridRtosLinux | ProprietaryRtos | BareMetalMcu`. Targets without clean-room binary ISA
  verification use `Unverified*` rather than guessing proprietary internals.
- **`SupportTier`:**
  - `ContainerVerifyAndRamTrial` — pinned official container unpack, full SHA-256 and partition
    checksum verification, verified off-card stock backup `.zip`, reversible zero-flash Stage A SD
    trial pack, and safety-fenced in-RAM patch-manifest dry-run (`ricoh-gr-iii`, `ricoh-gr-iiix`,
    `ricoh-gr-iv`; legacy aliases `ricoh-gr3`/`ricoh-gr3x`/`ricoh-gr4` and `gr3`/`gr3x`/`gr4`
    remain accepted). The Ricoh GR IV `v1.21-gr4.3` clean-room local patcher is isolated outside
    the shared dispatcher in `fw/src/targets/ricoh-gr-iv/`, `cli/ricoh-gr-iv`,
    `wasm/ricoh-gr-iv`, and `web/ricoh-gr-iv/` (`FLASH_INSTALL_ENABLED = false`,
    `CFW_FLASH_STAGE_ENABLED = false`; see [`docs/ricoh-gr-iv.md`](docs/ricoh-gr-iv.md)).
  - `ContainerInspectReadOnly` — read-only in-memory structural, SHA-256, alignment, printable
    ASCII preview, and 4,096-byte windowed Shannon entropy inspection plus byte-verified public
    container checks with zero embedded decryption keys and zero flash/trial writes:
    - Panasonic Lumix body `.bin` (`panasonic-gm1`, `panasonic-gm5`): `UPD\0` + `panasonic\0`
      header layout, IEEE CRC-32 validation, encryption/hash mode and section-count reporting, and
      ECDSA-signed read-only safety status (never decrypted or repacked).
    - Panasonic Lumix MFT lens `.lin` (`panasonic-h-fs12032`): 32-byte `PL` header + 32-byte
      trailer, exact 32-bit LE negated word-sum (`sum_all_u32_le == 0`) integrity check, device ID
      (e.g. `0x1020` = `H-FS12032` 12–32 mm), load address, payload size, and version reporting.
  - `TetherAndSimOnly` — closed-loop `af/` physics/controller evaluation, stock-protocol tether
    testing, and read-only file-level `.DAT` SHA-256/entropy/safety inspection with zero container
    unpacking (`fujifilm-x100vi`, `fujifilm-x-t30-iii`, `fujifilm-xf23f2`, `fujifilm-xc15-45`).
  - `IsolatedGatedPatcher` — read-only pinned `SUNP BURN FILE` inspection inside the shared
    zero-flash `gr`/`gr-wasm` dispatcher (`flash_write == false`, `flash_write_allowed == false`,
    `allows_trial_staging() == false`), paired with a strictly isolated, mandatory-backup
    reversible patcher/installer governed by its own `I1`–`I6` / `G1`–`G8` contract
    (`fujifilm-x-half` via `fw/src/targets/fujifilm-x-half/`, `cli/fujifilm-x-half`,
    `wasm/fujifilm-x-half`, and `web/fujifilm-x-half/`; see
    [`docs/fujifilm-x-half.md`](docs/fujifilm-x-half.md)).
- **`TargetCapability` & `CapabilitySet`:** `ContainerInspect`, `ContainerVerify`,
  `StockBackupArchive`, `SdRamTrialPack`, `InRamPatchDryRun`, `StockTetherHil`, `AfSimulation`, and
  `FlashWrite`. A compile-time assertion verifies across all entries in `CAMERA_TARGETS` that
  `flash_write == false`, slugs/aliases are globally unique, and verification/backup/trial/patch
  capabilities are `false` on every non-`ContainerVerifyAndRamTrial` target.
- **Fail-closed dispatch:** `inspect_firmware_bytes(target_hint, file_name, bytes)` performs
  read-only inspection across all registered vendors (auto-detecting or validating an explicit
  target slug, rejecting empty, truncated `< 16 B`, oversized, path-traversal, and cross-vendor or
  body/lens mismatched inputs). `ensure_target_capability`, `stage_trial_pack_for_target`,
  `gr stage-trial` (and `verify`/`backup`/`patch-dry-run`/`restore-stage`/`build-flash`), and
  `gr-wasm` fail closed with `InstallerError::UnsupportedForTarget { target, tier, capability }`
  (`E_TARGET_UNSUPPORTED`) whenever a caller requests an operation outside the target's tier.

## 3. Unified Non-Bypassable Zero-Flash Safety Fence & Clean-Room Policy

Every vendor defines a constant `FlashSafetyPolicy` verified at compile time:

| Vendor | `flash_write_allowed` | Blocked SD Updater Globs (case-insensitive) | Fenced Regions | Blocked Factory/Service Modes |
|---|---|---|---|---|
| Ricoh (`RICOH_FLASH_SAFETY_POLICY`) | `false` | `fwdc*.bin`, `gr*_fw.bin`, `firmware.bin` | `BOOTPARA`, `DRAMPARA`, `PARTPARA`, `M0`, `BOOT`, `CPU`, `SRIC`, `FDRVPARA` (enforced by `PatchSpec`) | `sd_root_firmware_updater`, `unadvertised_vendor_factory_ptp`, `persistent_mtd_or_emmc_flash`, `debug_unlock_token` |
| Panasonic Lumix (`PANASONIC_FLASH_SAFETY_POLICY`) | `false` | `*.bin` (body), `*.lin` (MFT lens) | `ALL_BODY_FLASH`, `ALL_LENS_MCU_FLASH`, `ALL_EEPROM_CAL` (`fence_all_partitions = true`) | `sd_root_body_bin_updater`, `sd_root_lens_lin_updater`, `rom_backup_service_mode`, `factory_eeprom_adjustment` |
| Fujifilm (`FUJIFILM_FLASH_SAFETY_POLICY`) | `false` | `FPUPDATE.DAT`, `XF*.DAT`, `GF*.DAT`, `XC*.DAT`, `FWUP*.DAT` | `ALL_BODY_FLASH`, `ALL_LENS_MCU_FLASH`, `ALL_EEPROM_CAL` (`fence_all_partitions = true`) | `sd_root_fpupdate_dat_updater`, `sd_root_lens_dat_updater`, `disp_back_firmware_update_mode`, `factory_service_calibration` |
| Fujifilm X half (`FUJIFILM_XHALF_FLASH_SAFETY_POLICY`, shared `gr` dispatcher) | `false` | `FPUPDATE.DAT`, `firmware.brn`, `*.brn` | `ISP`, `DRAMPAR`, `LINUX`, `RES_A`, `RES_B`, `HDR3_CAL` | `sd_root_fpupdate_dat_updater`, `sd_root_firmware_brn_isp_recovery`, `ungated_clbt_service_mode`, `direct_stage1_isp_or_hdr3_write` |

- **Blocked non-volatile paths (all vendors):** `/dev/mtd*`, `/dev/nand*`, `/dev/mmcblk0*`,
  `/dev/ubi*`, `/dev/spidev*`, `/dev/block/mtd*`, `/dev/block/mmcblk0*`, `/sys/class/mtd*`,
  `/sys/block/mmcblk0*`, `/proc/mtd`, and raw flash tools (`nandwrite`, `flashcp`, `flash_erase`,
  `flash_eraseall`, `fw_setenv`, `mtd_debug`, `ubiupdatevol`, `ubiformat`), evaluated after lexical
  `.`/`..` normalization and failing closed on control/NUL bytes.
- **Power-cycle & media safety:** `power_cycle_restores_stock == true` across every target. SD
  trial staging never places an updater file at the card root, never modifies `DCIM/`, and never
  emits auto-flashing scripts or modified vendor firmware images.
- **Actuator, thermal & battery limits:** Stock focus stroke limits, stepping rates (including
  cold-temperature derating), duty-cycle caps, battery gates, and thermal cutouts are preserved or
  tightened — never relaxed.
- **Clean-room & zero-fabrication rule:** Zero proprietary firmware bytes (`.bin`, `.lin`, `.DAT`,
  `.fw`, `.rom`, `.elf`), raw captures, or unverified binary offset claims may be committed.
  Self-trained quantized weights are permitted solely under `af/*/weights/*.q7` with pinned SHA-256
  and `self_trained_from_scratch: true`. Binary-backed tests read user-supplied files via
  `GR_FW_DIR` / `GR_FW_ROOT` and skip cleanly when unset.

## 4. Hook/Mailbox, `AfObservation -> AfCommand`, and Tethered HIL Contracts

- **`#![no_std]` hook & mailbox contract (`gr_fw_hooks::contract`):** Defines vendor-agnostic
  `CaveIsa`, `CaveProfile`, `CaveRegionDescriptor` (`W^X` read-only executable bounds and overlap
  checks), `HookSiteSpec` (4-byte stock instruction SHA-256 only), `HookActuatorFence` (in-hook
  stroke, cold-derated velocity, and pre-trigger duty clamping), `HookMailboxSpec`, fixed 16-byte
  `TelemetryRingHeader`, tear-free seqlock helpers, table-free IEEE 802.3 CRC-32, and the 6-symbol
  `FRONTIER_CONTROLLER_ABI_EXPORTS` contract linked against `gr-af-core` (`embedded-abi`). Only
  verified RAM-trial targets register in `HOOK_TARGET_CONTRACTS` (`ricoh-gr-iii`,
  `ricoh-gr-iiix`, `ricoh-gr-iv`); read-only and tether-only targets return `None`.
- **`CameraProfile` & `AfController` (`gr_af_core`):** `CameraProfile` composes `BodySpec`
  (`MountKind`, `ShutterKind`, `Stabilization`, `SensorSpec` incl. Bayer/X-Trans CFA,
  `PhaseDetectSpec::{None, MaskedPixel1D, DualPixel, QuadPd}`, `ImuSpec`, `ComputeEnvelope`) with
  `LensSpec` (`FocusMechanism`, optional variable-aperture zoom, focus shift, breathing, CoC,
  built-in ND, lens OIS, and `ActuatorSpec` for `Stepper | Vcm | Linear | Piezo`). Controllers
  implement `reset(&ControllerContext)`, `observe_preview(&AfObservation)`, and
  `step(&AfObservation) -> AfCommand` (`MoveTo`, `MoveVia`, `Capture`, `Finish`, `MoveAndFinish`)
  using strictly camera-observable signals (never oracle focal plane, true backlash, depth, or
  regime labels), reporting `AfStatus::{Locked, SnapFallback, Failed}`.
- **Tethered HIL (`gr_af_hil` + `fw/hil/<target>`):** Defines camera-agnostic `TetherTransport`,
  `GuardedTransport`, capability negotiation, system identification, focus-bracket ground truth,
  and stock-vs-candidate A/B evaluation with dead-man watchdog revert and zero persistent flash
  writes. Built-in `CameraHilProfile` / `SafetyLimits` cover Ricoh GR III/IIIx/IV, Fujifilm X100VI
  and X-T30 III, reference profiles, and Panasonic Lumix `panasonic_gm1_12_32` /
  `panasonic_gm5_12_32` (interchangeable MFT `H-FS12032` 32-zone table: `1,570–3,797`-step stroke,
  `0.20 m` MFD at `12–20 mm` / `0.30 m` at `21–32 mm`, `f/3.5–5.6`, `allow_flash_writes = false`).
  `gr_af_hil::panasonic_wifi` provides a protocol-level, zero-flash `Tier0Stock` `cam.cgi` codec,
  12-field `getinfo&type=lens` CSV parser, UDP MJPEG frame-header parser, and `TetherTransport`
  adapter (with initial 1-step `normal` MF position sync) abstracted behind `CamCgiClient` with
  zero raw sockets or hand-rolled HTTP framing.
- **CPU execution harnesses (`sim/cpu/{core3,rtos}`):** Both crates keep their stable `Cargo.toml`
  package names and workspace paths while separating vendor-agnostic ARM infrastructure from
  target fixtures. `sim/cpu/core3` (`gr-core3-qemu`) is a firmware-free ARMv7-A Linux
  (Cortex-A7 + NEON/VFPv4) QEMU parity and HTTP `Range`/`206` harness. `sim/cpu/rtos`
  (`gr-sim-cpu-rtos`, the sole crate permitted to depend on GPL `unicorn-engine`) provides the
  ARM32 `W^X` / AAPCS-sentinel / redzone execution harness, in-RAM `PatchOverlay`, and `RtosAfStep`
  bridge, with Ricoh GR `A7RTOS` fixtures scoped under `gr_sim_cpu_rtos::targets::ricoh_gr`.

## 5. Locked 3-Way Evaluation & Verification Protocol

- **Disjoint splits:** `SeedSplit` and dataset manifests enforce non-empty, disjoint `train`,
  `val`, and `locked_holdout` partitions with pinned `split_lock_sha256` verification. Candidate
  tuning and model training touch only `train`, checkpoint selection uses only `val`, and
  `locked_holdout` is reserved strictly for final reporting.
- **Scenario & oracle metrics:** Evaluated across the 14-regime lighting/optical/motion matrix and
  real 2D linearized RGB-D scenes at exposure midpoint (`t_finish + shutter_lag_ms`): pixel-critical
  and format-standard CoC hit rates (`<= 0.5x` and `<= 1.0x CoC`), false-lock rate (`> 1.5x CoC`,
  decomposed into background grab and noise false lock), subject MTF50 ratio, P50/P95 lock time,
  reversal count, actuator travel/energy, and safety violations (must be `0`).
- **Cross-target verification ladder:** Formatting, `clippy --workspace --all-targets -D warnings`,
  `#![no_std]` checks across `gr-fw`, `gr-fw-hooks`, `gr-af-core`, and `gr-af-vision` (including
  `thumbv7em-none-eabihf` and `armv7-unknown-linux-musleabihf`), `wasm32-unknown-unknown` builds
  (`gr-wasm`, `ricoh-gr-iv-wasm`, `fujifilm-x-half-wasm`, `gr-af-lab-wasm`, and `./web/build.sh`), offline workspace unit/integration/doc
  tests, ARMv7 Cortex-A7 QEMU parity and cave-budget gates, GPL-free `cargo tree` checks, and
  `python3 -B scripts/check_clean.py`.

