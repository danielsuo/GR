# Adding a Camera Body or Lens Target

This guide walks through onboarding a new camera vendor, fixed-lens body, interchangeable-lens
body, or interchangeable lens without weakening zero-flash safety or leaking vendor specifics into
shared crates.

## Ground Rules

1. **Zero flash, always:** `flash_write` and `flash_write_allowed` must be `false`,
   `persistent_nvram_write_allowed` must be `false`, and `power_cycle_restores_stock` must be
   `true`. Never add a `--force` flag, flashable container writer, or hidden factory/service-mode
   trigger.
2. **Start at the lowest honest `SupportTier`:**
   - `SupportTier::TetherAndSimOnly` — optical/actuator AF simulation, stock-firmware tether
     protocols (USB PTP, official Wi-Fi HTTP/WebSocket), and read-only file-level inspection.
   - `SupportTier::ContainerInspectReadOnly` — read-only container inspection. Report only
     byte-verified properties (size, alignment, SHA-256, printable ASCII preview, windowed Shannon
     entropy, and fields directly verified from official firmware headers). Never guess proprietary
     field offsets or cipher layouts.
   - `SupportTier::ContainerVerifyAndRamTrial` — promote only after official container framing,
     checksums, partition write fences, verified off-card backup, and reversible SD/RAM-only trial
     behavior (remove card + power-cycle = 100% stock) are clean-room proven and covered by tests.
   - `SupportTier::IsolatedGatedPatcher` — reserved for targets with a separately audited,
     mandatory-backup, reversible patcher isolated in its own target module, CLI, and WASM/PWA
     (e.g. `fujifilm-x-half` / `x.5`, [`docs/fujifilm-x-half.md`](fujifilm-x-half.md)); the shared
     `gr`/`gr-wasm` dispatcher still keeps `flash_write = false`, `flash_write_allowed = false`,
     and `allows_trial_staging() = false`.
3. **Zero proprietary bytes or keys in git:** Never commit vendor firmware images (`.bin`, `.lin`,
   `.DAT`, `.fw`, `.rom`, `.elf`), extracted sections, hex dumps, decryption keys, or debug unlock
   tokens. Optional real-firmware tests must read user-supplied paths from environment variables and
   skip when unset.
4. **Strict layer isolation:** Keep `af/core`, `af/vision`, and `af/profiles` 100% free of
   firmware addresses, partition tags, and updater filenames. Keep each vendor's container logic in
   its own `fw/src/targets/<manufacturer>-<family-or-model>/` directory (wired via `#[path]` in
   `fw/src/targets/mod.rs`) and keep GPL dependencies out of `fw/*`, `af/*`,
   `cli`, and `wasm`.

5. **Canonical Apotelyt `<manufacturer>-<model>` naming:** Use lowercase hyphenated
   Apotelyt-style `<manufacturer>-<model>` slugs uniformly for every camera-specific directory,
   GitHub Pages route, catalog `slug`, doc, changelog, and AF profile TOML (keeping Roman
   numerals lowercase and hyphen-separated where Apotelyt does, e.g. `ricoh-gr-iii`,
   `ricoh-gr-iiix`, `ricoh-gr-iv`, `fujifilm-x-half`, `fujifilm-x100vi`, `fujifilm-x-t30-iii`,
   `panasonic-gm1`, `panasonic-gm5`, and for future catalog additions `fujifilm-x-t5`,
   `fujifilm-x-t50`, `fujifilm-x-s20`, `fujifilm-x-m5`). Apply the same slug across
   `fw/src/targets/<slug>/` (via `#[path = "<slug>/mod.rs"]` with a valid snake_case Rust
   module identifier), `fw/hooks/<slug>/`, `fw/hil/<slug>/`, `cli/<slug>/`, `wasm/<slug>/`,
   `web/<slug>/`, `docs/<slug>.md`, `changelogs/<slug>.md`, and `af/profiles/<slug>.toml`.

## Step-by-Step Checklist

### 1. Register the Target and `FlashSafetyPolicy` (`fw/src/catalog.rs`)

- If adding a new manufacturer, add a variant to `VendorId` and define a `const
  <VENDOR>_FLASH_SAFETY_POLICY: FlashSafetyPolicy` listing:
  - `blocked_device_nodes` and `blocked_flash_tools` (start from `COMMON_BLOCKED_FLASH_DEVICES` and
    `COMMON_BLOCKED_FLASH_TOOLS`),
  - case-insensitive `blocked_updater_globs` covering both body and lens update filenames,
  - `blocked_service_modes` (SD-root auto-flashers, factory calibration/EEPROM write menus),
  - `fenced_partitions` (use `fence_all_partitions: true` for read-only and tether-only targets),
  - a clear `power_cycle_invariant`.
- Add a canonical Apotelyt `<manufacturer>-<model>` variant to `CameraTargetId` (for example
  `ricoh-gr-iv`, `panasonic-gm1`, `panasonic-h-fs12032`, `fujifilm-x100vi`, `fujifilm-x-t30-iii`,
  `fujifilm-x-half`, using `#[serde(rename = "...")]` when kebab-case differs from the slug) and append its `CameraTargetDescriptor` to
  `CAMERA_TARGETS` with honest `TargetKind`, `CpuArch`, `OsKind`, `SupportTier`, and
  `CapabilitySet`. The compile-time `verify_catalog_invariants()` assertion checks zero-flash
  invariants, tier monotonicity, and global slug/alias uniqueness automatically.
- Update `classify_updater_filename` if adding new vendor updater globs.

### 2. Add Isolated Read-Only Inspection (`fw/src/targets/<manufacturer>-<family-or-model>/`)

- Create or extend `fw/src/targets/<manufacturer>-<family-or-model>/mod.rs` (wired via `#[path]` in
  `fw/src/targets/mod.rs`) with zero imports from sibling vendor modules.
- Classify body vs. interchangeable-lens package extensions/filenames and reject mismatched
  `(target, filename)` pairs with `InstallerError::TargetMismatch`.
- Use `compute_structural_summary` in `fw/src/targets/mod.rs` for byte-exact size, alignment,
  SHA-256, leading bytes, printable ASCII preview, and 4,096-byte Shannon entropy sections; add
  container-specific fields only after byte-level verification against official releases.
- Wire the vendor branch in `fw/src/targets/mod.rs` (`inspect_firmware_bytes` and
  `gate_target_capability_for_input`). Verify that `stage_trial_pack_for_target` returns
  `Err(InstallerError::UnsupportedForTarget { target, tier, capability: SdRamTrialPack })` for any
  non-`ContainerVerifyAndRamTrial` target.
- `gr targets`, `gr inspect`, `gr stage-trial` (in `cli/`), `list_camera_targets` /
  `inspect_firmware_any` (in `wasm/`), and the multi-camera inspector in `web/` pick up the new
  target from `CAMERA_TARGETS` and `inspect_firmware_bytes` (add a compact rendering branch in
  `web/app.js` only if your vendor adds structured `VendorInspectionDetail` fields, keeping strict
  CSP and zero inline styles).

### 3. Add an Autofocus Simulation Profile (`af/profiles/` & `af/core/`)

- Author `af/profiles/<manufacturer>-<model>.toml` (or add verified `#![no_std]` `CameraProfile`
  constants directly in `af/core/src/profiles.rs`, exposed via `ALL_CAMERA_PROFILES` and
  `profile_by_id`, separating `BodySpec` and `LensSpec` so interchangeable bodies and lenses compose
  via `CameraProfile::with_lens` and `with_zoom_mm`; keep `profiles::ALL` reserved for TOML-backed
  benchmark presets).
- Label public-datasheet quantities vs. physical estimates vs. tethered system-ID measurements;
  never include firmware addresses or symbols. Link `af_profile_id` in `CAMERA_TARGETS` and set
  `capabilities.af_simulation = true` (and `capabilities.stock_tether_hil = true` once an `af/hil`
  profile and `TetherTransport` adapter exist).

### 4. Add Tethered HIL or Volatile RAM Hooks (Optional)

- **Zero-flash stock tether (`af/hil/` & `fw/hil/<manufacturer>-<model>/`):** Register `CameraHilProfile` and
  `SafetyLimits` (with `[lenses.<id>]` entries for interchangeable mounts or zoom stops) in
  `af/hil/src/safety.rs`. Implement `gr_af_hil::TetherTransport` using only safe stock camera
  interfaces (live view, focus trigger/step, still capture, EXIF/MakerNote readout) behind injected
  transport traits with zero raw sockets or hand-rolled HTTP stacks (see
  `af/hil/src/panasonic_wifi.rs` for a firmware-free `CamCgiClient` protocol adapter, or
  `fw/hil/<manufacturer>-<model>/` when binding to target-specific firmware/mailbox code), tested through
  `GuardedTransport<T>` and guarded against the vendor's `FlashSafetyPolicy`.
- **Volatile RAM hook contract (`fw/hooks/src/targets/<target>.rs`):** Only after a target earns
  `ContainerVerifyAndRamTrial`, bind its `#![no_std]` `TargetHookContract` (`CaveRegionDescriptor`,
  4-byte SHA-256-only `HookSiteSpec`, `HookActuatorFence`, and `HookMailboxSpec`) to
  `gr_fw_hooks::contract` and register it in `fw/hooks/src/targets/mod.rs`. Keep all host
  cross-compiler drivers behind `#[cfg(feature = "std")]`.
- **CPU harness fixtures (`sim/cpu/{core3,rtos}/`):** Reuse `sim/cpu/core3` (`gr-core3-qemu`)
  directly for any ARMv7-A Linux/NEON kernel parity check. For verified ARM32 RTOS targets, add
  SHA-256-gated fixture modules scoped under `gr_sim_cpu_rtos::targets::<vendor>` (matching
  `targets::ricoh_gr`) while keeping `unicorn-engine` isolated to `sim/cpu/rtos` and preserving
  existing `Cargo.toml` package/member paths.

### 5. Extend Repo Hygiene & Run Verification

- Add the vendor's firmware file extensions and updater filename patterns to `FORBIDDEN_EXT` and
  `FORBIDDEN_FW_NAME_RES` in `scripts/check_clean.py`, and list the new
  `fw/src/targets/<manufacturer>-<family-or-model>/` directory in its cross-vendor symbol-isolation check.
- Add behavioral unit and CLI integration tests covering target lookup, updater/device blocking,
  read-only `inspect` (raw + `.zip`), empty/truncated/oversized/path-traversal/mismatch rejection,
  and fail-closed `stage-trial`.
- Run the verification gate before opening a PR:

```bash
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo clippy --locked -p gr-fw -p gr-fw-hooks -p gr-af-core -p gr-af-vision \
  --no-default-features --target thumbv7em-none-eabihf -- -D warnings
cargo clippy --locked -p gr-wasm -p fujifilm-x-half-wasm -p ricoh-gr-iv-wasm -p gr-af-lab-wasm --target wasm32-unknown-unknown -- -D warnings
env -u GR_FW_DIR cargo test --locked --workspace
env -u GR_FW_DIR cargo test --locked --workspace --doc
cargo run -p gr-cli -- targets
./web/build.sh
python3 -B scripts/check_clean.py
```
