# Ricoh GR IV (`ricoh-gr-iv`) — `v1.21-gr4.1` Clean-Room Reference

| Field | Value |
|---|---|
| **Canonical slug** | `ricoh-gr-iv` (legacy aliases: `ricoh-gr4`, `gr4`, `gr-iv`, `kb636`) |
| **Target hardware** | Ricoh GR IV (`KB636`, `model_id = 0x027c`) and GR IV HDF (**excludes** GR IV Monochrome) |
| **Latest revision** | `v1.21-gr4.1` (`2026-12-29`, pre-hardware release) |
| **Pinned stock base** | Official `v1.21` (`1.21.10.12`, `fwdc248b.bin`, `38,917,288` B, SHA-256 `bf4d6c35f6da1c16ed5f2943af570eab8fef326f7501a2b3ce5413fa55ec5c99`) |
| **Official stock ZIP** | `gr4_v121.zip` (`34,697,047` B, SHA-256 `ace9fc65f6e4fa3b1096d590ba4bddad4f4814e075a4d85a973cb943f166da73`) |
| **Patched `fwdc248b.bin`** | `41,274,024` B (`comp_len = 41,273,486` B), SHA-256 `913661a61322b0b0a45859ca964f5f9ebeb53b0074630b121148cfce94c77d5f` |
| **Patched unpacked stream** | `70,791,396` B, SHA-256 `a833001b7162595b3285042c108b9f92d852963c006d4a61a43b3c4c37805be9` |
| **Repository paths** | `fw/src/targets/ricoh-gr-iv/`, `fw/hooks/ricoh-gr-iv/`, `fw/hil/ricoh-gr-iv/`, `cli/ricoh-gr-iv/`, `wasm/ricoh-gr-iv/`, `web/ricoh-gr-iv/` |
| **Web App (PWA)** | <https://libimg.github.io/camera/ricoh-gr-iv/> |
| **Changelog** | [`changelogs/ricoh-gr-iv.md`](../changelogs/ricoh-gr-iv.md) (index: [`CHANGELOG.md`](../CHANGELOG.md)) |

No proprietary Ricoh firmware bytes are committed, hosted, uploaded, or redistributed in this
repository. Users supply their own official `fwdc248b.bin` (or `gr4_v121.zip`), which is verified
and patched 100% locally in WebAssembly or via the native CLI to the exact same SHA-256.

> **Pre-hardware status:** `v1.21-gr4.1` is verified by lossless round-trip, `I1`–`I6` safety audit,
> stock `FwDecoder`/`Relc::Decode` ARM32 emulation (strict `RELC` Type-2 LZSS MMIO model),
> independent `unsquashfs 4.7.5` audit, unified 4-pillar Unicorn ARM32 and QEMU ARMv7 emulation, and
> byte-exact browser-WASM vs. native-CLI SHA-256 parity. On-camera Tier-0 silicon `SYS_relc`
> validation (`G3`) and physical-camera battery/latency measurements remain pending; start with a
> Stage-0 dry-run (no `GR/ENABLE.CFG` or `enable=0`) on first boot.

## 1. Architecture & Isolation

The Ricoh GR IV patcher is strictly isolated from the shared zero-flash `gr` / `gr-wasm`
dispatcher (`fw/src/targets/ricoh-gr/`, `FLASH_INSTALL_ENABLED = false`):

- **`fw/src/targets/ricoh-gr-iv/`** (`gr_fw::targets::ricoh_gr4_cfw`, `#![forbid(unsafe_code)]`) —
  Single source of truth for deterministic silicon-`RELC`-safe Type-2 LZSS repacking (`repack.rs`),
  SquashFS 4.0 LZ4 `INITFS` overlay composition (`squashfs.rs`), `I1`–`I6` / `G1`–`G8` safety
  auditing (`safety.rs`), strict CRC-32-protected `C:\GR\ENABLE.CFG` parsing/rendering
  (`killswitch.rs`), and the unified `v1.21-gr4.1` release pipeline (`release_v1.rs`). Holds the
  inspectable zero-Ricoh-byte `artifacts/ricoh-gr-iv-v1.21-gr4.1.patch.json` manifest and the
  reproducible clean-room `GR4AFP1` bundle `artifacts/ricoh-gr-iv-v1.21-gr4.1.afpack` (`673,677` B,
  SHA-256 `c2358c949ddde7e6613680dd9b8fb96024cccf15c686dbeae8257d6d55e10b61`, rebuilt/checked from
  source via `scripts/build_gr4_cfw_afpack.py`).
- **`fw/hooks/ricoh-gr-iv/`** — Clean-room freestanding ARMv7 assembly, C/C++17, Rust shim, linker
  scripts, and deterministic builders for `boot_gate/`, `af/`, `ui/`, `batt/`, and `wifi/`.
- **`fw/hil/ricoh-gr-iv/`** (`gr-fw-hil-ricoh-gr4`) — Zero-flash stock-tether HIL target and static
  ARMv7 NEON Core 3 Linux `af-camd` daemon (paired with self-trained
  `af/vision/weights/person_head_nano_v1.q7`, `108,456` B, SHA-256
  `ac8aaf2a651fbbc3c14522e64a8090656e46408de1f3b36d5504875f4d9d4754`).
- **`cli/ricoh-gr-iv/`** (`ricoh-gr-iv-cli`, binary `ricoh-gr-iv`) & **`wasm/ricoh-gr-iv/`**
  (`ricoh-gr-iv-wasm`) — Thin `#![forbid(unsafe_code)]` frontends over `release_v1`, powering the
  native CLI and the offline-ready, strict-CSP (`connect-src 'self'`) Web Worker PWA at
  **`web/ricoh-gr-iv/`**.

Across `v1.21-gr4.1`, `RTOS` receives **63** pairwise-disjoint 4-byte hook hunks (`252` B
`.text`/vtable span) and **7** clean-room cave blobs (`cave_b`, `cave_a`, `boot_gate`, `af_ro_ext`,
`instant_ui`, `battery`, `wifi`), growing by `341,504` B (`21,024,256` → `21,365,760` B, 512-byte
aligned). `INITFS` is composed in canonical `UI -> BATT -> AF -> WIFI` order (`18` overlays: `5`
stock scripts replaced, `13` added files, `5` added parent directories; `916` inodes;
`22,786,048` B total with `9,719,808` B free under the `31 MiB` `slram0` cap). Zero stock
`/usr/bin` ELFs are modified in place.

## 2. Four Independently Toggled Pillars

Each pillar is toggled at boot via `C:\GR\ENABLE.CFG` on the removable microSD card (`enable`,
`af`, `instant_ui`, `battery`, `wifi`) with **no re-flash** required. Full per-pillar details and
the complete 13-partition diff table live in
[`changelogs/ricoh-gr-iv.md`](../changelogs/ricoh-gr-iv.md).

1. **Updated Autofocus (`af=1`, 23 `A7RTOS` hunks + Core 3 `af-camd`, `[emulation-verified]`):**
   `PhaseConf-MLP` phase-confidence gating, pure-integer Q16 `af_frontier` controller (`< 150 µs`
   budget at 400 Hz, zero VFP/NEON in `A7RTOS` caves), `+F7` dark-scene pyramid support, 3-regime
   `SubjectTracker` on dedicated `96 KiB` pivot stacks, `af-camd --tier-b` + `PersonHead-Nano` v1
   Q7 over CRC-32 seqlock IPC (exits when `af=0`/`enable=0`, 0% NEON when idle, zero PL0 `CNTPCT`,
   `<= 2`-tick Tier-A fallback), Full-Press Snap fast slew, and mandatory `b11` actuator/thermal
   fence (`>= 42.0 °C` latch; all 31 non-AF lens-command callers untouched).
2. **Instant UI On (`instant_ui=1`, 22 `A7RTOS` hunks, `1,120` B cave + `INITFS`, `[binary-verified]`):**
   Overlaps `LiveViewController` HUD and dial/`MENU`/`ADJ` entry with lens/sensor/ISP readiness,
   uses backlight-only `DISPOFF`/`DISPON` standby wake (`~133.3 ms` saved at 60 Hz), skips the
   `1,000 ms` normal goodbye JPEG hold (keeping `2,000 ms` error warnings and the 5-way flush gate
   intact), compresses the first-boot/reset welcome splash (`6,000` → `5 ms`), removes playback and
   overlay slide animations, tightens input/scroll responsiveness and startup sub-polling within
   stock worst-case timeouts, and applies `G4LX`-gated `etc/rc.local` and `usr/bin/shutdown.sh`
   edits.
3. **Extended Battery Life (`battery=1`, 13 `A7RTOS` hunks, `980` B cave + `INITFS`, `[binary-verified]`):**
   Fixes the `±0.5°` IMU `MonPS` deadband and `ExitMonPS`-during-sleep bugs, applies Eco-Instant
   idle policy (`3 s` `MonPS`, `13 nt` floor, `10 s` sleep cap, `20 s` deep-sleep demotion, idle
   `WFI`, printf gating, lazy wireless init), defers `webapid` and NXP IW612 `mlan.ko`/`moal.ko`
   loading (`/usr/bin/gr4_load_iw612.sh`), and installs side-by-side `/usr/lib/gr4-eco/*`
   `500 ms`-poll binaries. Projected DB-120 shot-count gains are `[datasheet-estimate]` only
   (pending on-camera measurement; see [`changelogs/ricoh-gr-iv.md`](../changelogs/ricoh-gr-iv.md)).
4. **Wi-Fi & GR World Fixes (`wifi=1`, 4 `A7RTOS` hunks, `676` B cave + `2,280` B shim + `INITFS`, `[binary-verified]`):**
   16-bug camera-side pack for the unmodified Ricoh GR World app: waits for `hostapd`
   `state=ENABLED`, pre-creates `/tmp/wlan_mode`, serializes `start_wlan.sh` / `stop_wlan.sh` /
   `ble_enable.sh` / `gr4_load_iw612.sh` with an atomic lockdir, sanitizes runtime `/tmp`
   `hostapd` WPA2/WPA3/5 GHz/ch165 config, expands runtime DHCP from `9` to `99` IPs with a
   RAM-backed `/tmp/udhcpd.leases` (omitting `router`/`dns`), adds `libgr4_wifi_sock.so`
   (`TCP_NODELAY`, keepalive, `TCP_USER_TIMEOUT=25000`), 14 `/proc/sys` TCP tunables, side-by-side
   `/usr/lib/gr4-wifi/webapid` (`5 s` → `15 s` keep-alive), and a mid-handoff `Sleep`/`APO` guard.

## 3. Safety Fence & Invariants (`I1`–`I6`)

- **`11/13` partitions untouched (`0` diff bytes):** `BOOTPARA`, `DRAMPARA`, `PARTPARA`, `M0`,
  `BOOT`, `LINUX`, `SRIC`, `CPU`, `SHELLCMD`, `ICONBIN`, and `RES` are byte-identical to stock
  `v1.21` (`FDRVPARA` is absent and fenced by name). Only `RTOS` and `INITFS` change.
- **`0/25` regulatory/radio files touched:** Every `lib/firmware/*` file is byte-identical; country
  codes, DFS, TX power, and radio crypto remain 100% stock.
- **`68` forbidden `RTOS` VA ranges:** `0` bytes touched in the updater/recovery cone,
  PMIC/power/thermal, lens/shutter/IBIS, storage/FS flush, or version/drive-format tables.
- **Container & `RELC` envelope:** All 4 additive-zero checksums verified non-sentinel,
  `comp_len < uncomp_len`, zero `ext == 0x00` tokens, and `INITFS` strictly within the `31 MiB`
  `slram0` cap.
- **Un-bumped version & compile-time gates:** Numeric firmware version stays `1.21.10.12` so the
  stock updater's `new >= cur` check accepts official stock `v1.21` directly. Both
  `FLASH_INSTALL_ENABLED = false` (shared `ricoh_gr`) and `CFW_FLASH_STAGE_ENABLED = false`
  (automated SD-root custom firmware staging) remain hard-disabled pending on-camera Tier-0
  `SYS_relc` validation. Mandatory stock backup creation precedes every build, with zero `--force`
  or `--skip-backup` bypass.

## 4. Three-Layer Kill-Switch & One-Step Stock `v1.21` Restore

The shared `boot_gate` (`1` `A7RTOS` hunk, `1,924` B cave) relies on the stock CRT `.data` copy to
zero the 12-byte kill-switch slot on every cold and warm boot before releasing Cores 1 and 2. It
runs only when `boot_mode == 0`, refuses `MENU`+Power, playback/special modes, and recovery modes
(`{5, 6, 7, 8, 10}`), reads strictly `C:\GR\ENABLE.CFG` (`<= 1,024` B, read-only; never `I:\`,
`H:\`, or `DCIM/`), verifies strict schema + IEEE CRC-32, and mirrors flags to Core 3 Linux over
non-cached `G4LX` IPC.

1. **Layer 1 — Instant stock boot (no re-flash):** Power off and eject the removable microSD card,
   delete `GR/ENABLE.CFG`, or replace it with a Stage-0 `enable=0` file.
2. **Layer 2 — Button bypass (no re-flash):** Boot into playback mode (`PLAY`+Power;
   `boot_mode != 0` refuses arming) or hold `MENU`+Power with no `fwdc248b.bin` on the microSD card.
3. **Layer 3 — One-step stock `v1.21` restore:** With a DB-120 battery at `>= 80%`, use the
   **Restore** tab on <https://libimg.github.io/camera/ricoh-gr-iv/> or `ricoh-gr-iv restore-stock`
   to verify SHA-256 `bf4d6c35f6da1c16ed5f2943af570eab8fef326f7501a2b3ce5413fa55ec5c99`, write
   official stock `fwdc248b.bin` to the microSD root, and remove `GR/ENABLE.CFG` (`DCIM/` stays
   untouched). Insert the card, power on holding `MENU`+Power, confirm the update, and delete
   `fwdc248b.bin` once complete.

## 5. Clean-Room Patcher & CLI Workflow

- **Browser PWA:** Open <https://libimg.github.io/camera/ricoh-gr-iv/>, drop your official
  `fwdc248b.bin` or `gr4_v121.zip`, download the mandatory verified
  `ricoh-gr-iv-v1.21-stock-backup.zip`, complete the safety checklist (`>= 80%` battery, confirm
  GR IV / HDF — not Monochrome), build locally in WebAssembly, and verify the output SHA-256 and
  `I1`–`I6` audit. Dedicated tabs also cover standalone `GR/ENABLE.CFG` toggling, one-step stock
  restore, partition/hunk audit, and the stored changelog.
- **Native CLI (`cli/ricoh-gr-iv`):**

```bash
# Offline metadata, changelog & patch-manifest inspection
cargo run --release -p ricoh-gr-iv-cli -- inspect --list-supported
cargo run --release -p ricoh-gr-iv-cli -- changelog --summary
cargo run --release -p ricoh-gr-iv-cli -- export-patch --out ricoh-gr-iv-v1.21-gr4.1.patch.json
cargo run --release -p ricoh-gr-iv-cli -- verify --patch-bundle ricoh-gr-iv-v1.21-gr4.1.patch.json

# Verify stock v1.21, save mandatory backup ZIP, and build with Stage-0 dry-run ENABLE.CFG
cargo run --release -p ricoh-gr-iv-cli -- build --stock path/to/fwdc248b.bin --out-dir ./out --dry-run-cfg
cargo run --release -p ricoh-gr-iv-cli -- verify --stock path/to/fwdc248b.bin --patched ./out/fwdc248b.bin
cargo run --release -p ricoh-gr-iv-cli -- diff --stock path/to/fwdc248b.bin --patched ./out/fwdc248b.bin

# Stage/update GR/ENABLE.CFG toggles only, or prepare one-step stock v1.21 restore (DCIM/ untouched)
cargo run --release -p ricoh-gr-iv-cli -- stage-sd --sd /path/to/card --af true --instant-ui true --battery true --wifi true
cargo run --release -p ricoh-gr-iv-cli -- restore-stock --stock ./out/ricoh-gr-iv-v1.21-stock-backup.zip --sd /path/to/card
```

For full end-to-end deterministic verification (reproducible `.afpack` rebuild, CLI, Unicorn ARM32,
`unsquashfs`, QEMU ARMv7, headless Chrome WASM E2E, and `check_clean.py`), run
`GR_FW_DIR=/path/to/ricoh_gr_fw ./scripts/verify_gr4_cfw_release.sh`.
