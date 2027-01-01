# Ricoh GR IV (`ricoh-gr-iv`) — `v1.21-gr4.2` Clean-Room Reference

| Field | Value |
|---|---|
| **Canonical slug** | `ricoh-gr-iv` (legacy aliases: `ricoh-gr4`, `gr4`, `gr-iv`, `kb636`) |
| **Target hardware** | Ricoh GR IV (`KB636`, `model_id = 0x027c`) and GR IV HDF (`0x028a`; **excludes & blocks** GR IV Monochrome `0x0289` in firmware) |
| **Latest revision** | `v1.21-gr4.2` (`2026-12-31`, safety-hardened pre-hardware release) |
| **Pinned stock base** | Official `v1.21` (`1.21.10.12`, `fwdc248b.bin`, `38,917,288` B / `37.11 MiB`, SHA-256 `bf4d6c35f6da1c16ed5f2943af570eab8fef326f7501a2b3ce5413fa55ec5c99`) |
| **Official stock ZIP** | `gr4_v121.zip` (`34,697,047` B, SHA-256 `ace9fc65f6e4fa3b1096d590ba4bddad4f4814e075a4d85a973cb943f166da73`) |
| **Patched `fwdc248b.bin`** | `41,264,508` B (`39.35 MiB` / `41.26 MB`, `comp_len = 41,263,971` B), SHA-256 `93b30c44be1cf649bbfa3fadcab8103206e2dae820992aba608a04bc265c79e4` |
| **Patched unpacked stream** | `70,799,588` B, SHA-256 `ebee928ea6b2862d8aa655c26f50a2fd14c0eb25eb47b282934a68a5f479910b` |
| **Repository paths** | `fw/src/targets/ricoh-gr-iv/`, `fw/hooks/ricoh-gr-iv/`, `fw/hil/ricoh-gr-iv/`, `cli/ricoh-gr-iv/`, `wasm/ricoh-gr-iv/`, `web/ricoh-gr-iv/` |
| **Web App (PWA)** | <https://libimg.github.io/camera/ricoh-gr-iv/> |
| **Changelog** | [`changelogs/ricoh-gr-iv.md`](../changelogs/ricoh-gr-iv.md) (index: [`CHANGELOG.md`](../CHANGELOG.md)) |

No proprietary Ricoh firmware bytes are committed, hosted, uploaded, or redistributed in this
repository. Users supply their own official `fwdc248b.bin` (or `gr4_v121.zip`), which is verified
and patched 100% locally in WebAssembly or via the native CLI to the exact same SHA-256.

> **Pre-hardware status:** `v1.21-gr4.2` is verified by lossless round-trip, `I1`–`I6` safety audit,
> stock `FwDecoder`/`Relc::Decode` ARM32 emulation (strict `RELC` Type-2 LZSS MMIO model),
> independent `unsquashfs 4.7.5` audit, unified 4-pillar Unicorn ARM32 (testing all `22`
> Mode-6-reachable sites through `20` in-stock-span recovery veneers with the appended `RTOS` tail
> `[0x5440d000, 0x55000000)` unmapped, separately from the mapped `61`-hook disarmed off-path and
> `16`-subset tests) and QEMU ARMv7 emulation (`af-camd` `strace` + `libgr4_wifi_sock.so` +
> real-rootfs-PATH launcher), and byte-exact browser-WASM vs. native-CLI SHA-256 parity. On-camera
> Tier-0 silicon `SYS_relc` validation (`G3`) and physical-camera battery/latency measurements
> remain pending; both CLI and browser PWA default to Stage-0 (`enable=0`) on first boot.

## 1. Architecture & Isolation

The Ricoh GR IV patcher is strictly isolated from the shared zero-flash `gr` / `gr-wasm`
dispatcher (`fw/src/targets/ricoh-gr/`, `FLASH_INSTALL_ENABLED = false`):

- **`fw/src/targets/ricoh-gr-iv/`** (`gr_fw::targets::ricoh_gr4_cfw`, `#![forbid(unsafe_code)]`) —
  Single source of truth for deterministic silicon-`RELC`-safe Type-2 LZSS repacking (`repack.rs`,
  stock-matched `32,768`-byte first block), SquashFS 4.0 LZ4 `INITFS` overlay composition
  (`squashfs.rs`), `I1`–`I6` / `G1`–`G8` safety auditing (`safety.rs`), strict CRC-32-protected
  `C:\GR\ENABLE.CFG` parsing/rendering (`killswitch.rs`), and the unified `v1.21-gr4.2` release
  pipeline (`release_v1.rs`). Holds the inspectable zero-Ricoh-byte
  `artifacts/ricoh-gr-iv-v1.21-gr4.2.patch.json` manifest and the reproducible clean-room
  `GR4AFP1` bundle `artifacts/ricoh-gr-iv-v1.21-gr4.1.afpack` (`675,704` B, SHA-256
  `a9b67c1455772aa2782917747d2b4d5cf8b7ed8970b2d774eee26f538aaf3647`, rebuilt/checked byte-for-byte
  across independent checkout directories via `scripts/build_gr4_cfw_afpack.py`).
- **`fw/hooks/ricoh-gr-iv/`** — Clean-room freestanding ARMv7 assembly, C/C++17, Rust shim, linker
  scripts, and deterministic builders for `boot_gate/` (including `gr4_recovery_veneers.S`), `af/`,
  `ui/`, `batt/`, and `wifi/`.
- **`fw/hil/ricoh-gr-iv/`** (`gr-fw-hil-ricoh-gr4`) — Zero-flash stock-tether HIL target and static
  ARMv7 NEON Core 3 Linux `af-camd` daemon (with `O_RDONLY | O_SYNC` gate-first check, paired with
  self-trained `af/vision/weights/person_head_nano_v1.q7`, `108,456` B, SHA-256
  `ac8aaf2a651fbbc3c14522e64a8090656e46408de1f3b36d5504875f4d9d4754`).
- **`cli/ricoh-gr-iv/`** (`ricoh-gr-iv-cli`, binary `ricoh-gr-iv`) & **`wasm/ricoh-gr-iv/`**
  (`ricoh-gr-iv-wasm`) — Thin `#![forbid(unsafe_code)]` frontends over `release_v1`, powering the
  native CLI and the offline-ready, strict-CSP (`connect-src 'self'`) Web Worker PWA at
  **`web/ricoh-gr-iv/`**.

Across `v1.21-gr4.2`, `RTOS` receives **61** pairwise-disjoint 4-byte hook hunks (`244` B
`.text`/vtable span) and **8** clean-room cave blobs (`cave_b`, `cave_a`, `recovery_veneers`,
`boot_gate`, `af_ro_ext`, `instant_ui`, `battery`, `wifi`), growing by `341,504` B
(`21,024,256` → `21,365,760` B, 512-byte aligned). `INITFS` is composed in canonical
`UI -> BATT -> AF -> WIFI` order (`18` overlays: `5` stock scripts replaced, `13` added files, `5`
added parent directories; `916` inodes; `22,794,240` B / `21.74 MiB` / `22.79 MB` total with
`9,711,616` B / `9.26 MiB` free under the `31 MiB` `slram0` cap). Zero stock `/usr/bin` ELFs are
modified in place.

## 2. Four Independently Toggled Pillars

Each pillar is toggled at boot via `C:\GR\ENABLE.CFG` on the removable microSD card (`enable`,
`af`, `instant_ui`, `battery`, `wifi`) with **no re-flash** required. Full per-pillar details and
the complete 13-partition diff table live in
[`changelogs/ricoh-gr-iv.md`](../changelogs/ricoh-gr-iv.md).

1. **Updated Autofocus (`af=1`, 23 `A7RTOS` hunks + Core 3 `af-camd`, `[emulation-verified]`):**
   `PhaseConf-MLP` phase-confidence gating, pure-integer Q16 `af_frontier` controller (`< 150 µs`
   budget at 400 Hz, zero VFP/NEON in `A7RTOS` caves), `+F7` dark-scene pyramid support, 3-regime
   `SubjectTracker` on dedicated `96 KiB` pivot stacks, `af-camd --tier-b` + `PersonHead-Nano` v1
   Q7 over CRC-32 seqlock IPC (fail-closed `/usr/bin/devmem2` + `O_RDONLY | O_SYNC` gate-first
   check, 0% NEON when idle, zero PL0 `CNTPCT`, exact `>= 200,000`-tick `5.0 ms` Tier-A fallback),
   Full-Press Snap fast slew, and mandatory `b11` actuator/thermal fence (`>= 42.0 °C` latch
   clamping speed to `<= 1,200 pps`; all 31 non-AF lens-command callers untouched).
2. **Instant UI On (`instant_ui=1`, 22 `A7RTOS` hunks, `1,120` B cave + `INITFS`, `[binary-verified]`):**
   Overlaps `LiveViewController` HUD and dial/`MENU`/`ADJ` entry with lens/sensor/ISP readiness
   (routing early-boot hooks through in-stock-span Mode-6 recovery veneers), uses backlight-only
   `DISPOFF`/`DISPON` standby wake (`~133.3 ms` saved at 60 Hz), skips the `1,000 ms` normal
   goodbye JPEG hold (keeping `2,000 ms` error warnings and the 5-way flush gate intact),
   compresses the first-boot/reset welcome splash (`6,000` → `5 ms`), removes playback and overlay
   slide animations, tightens input/scroll responsiveness and startup sub-polling within stock
   worst-case timeouts, and applies `G4LX`+`~flags`-gated `etc/rc.local` and `usr/bin/shutdown.sh`
   edits (`0` `/dev/mem` writes on Stage-0).
3. **Extended Battery Life (`battery=1`, 11 `A7RTOS` hunks, `916` B cave + `INITFS`, `[binary-verified]`):**
   Fixes the `±0.5°` IMU `MonPS` deadband and `ExitMonPS`-during-sleep bugs, applies Eco-Instant
   idle policy (`3 s` `MonPS`, `13 nt` floor, `10 s` sleep cap, `20 s` deep-sleep demotion, lazy
   wireless init; stock 3-core SMP `idle_thread` and `VA_PRINTF` remain 100% unmodified), defers
   `webapid` and NXP IW612 `mlan.ko`/`moal.ko` loading (`/usr/bin/gr4_load_iw612.sh`) strictly when
   `battery=1` is armed (preserving stock synchronous `rc.local` when disabled), and installs
   side-by-side `/usr/lib/gr4-eco/*` `500 ms`-poll binaries. Projected DB-120 shot-count gains are
   `[datasheet-estimate]` only (pending on-camera measurement; see
   [`changelogs/ricoh-gr-iv.md`](../changelogs/ricoh-gr-iv.md)).
4. **Wi-Fi & GR World Fixes (`wifi=1`, 4 `A7RTOS` hunks, `676` B cave + `3,372` B `RTLD_NEXT` shim + `INITFS`, `[binary-verified]`):**
   16-bug camera-side pack for the unmodified Ricoh GR World app: waits for `hostapd`
   `state=ENABLED`, pre-creates `/tmp/wlan_mode`, serializes `start_wlan.sh` / `stop_wlan.sh` /
   `ble_enable.sh` / `gr4_load_iw612.sh` with an atomic lockdir (with stale-PID reclaim), sanitizes
   runtime `/tmp` `hostapd` WPA2/WPA3/5 GHz/ch165 config, expands runtime DHCP from `9` to `99` IPs
   with a RAM-backed `/tmp/udhcpd.leases` (omitting `router`/`dns`), adds `dlsym(RTLD_NEXT, ...)`
   `libgr4_wifi_sock.so` scoped strictly to `webapid` via `/usr/bin/run_app /bin/busybox env LD_PRELOAD=...`
   (`TCP_NODELAY`, `SO_KEEPALIVE`, `TCP_KEEPIDLE=10`, `TCP_KEEPINTVL=3`, `TCP_KEEPCNT=5`,
   `TCP_USER_TIMEOUT=25000` on TCP sockets only), 14 `/proc/sys` TCP
   tunables, side-by-side `/usr/lib/gr4-wifi/webapid` (`5 s` → `15 s` keep-alive), and a
   mid-handoff `Sleep`/`APO` guard.

## 3. Safety Fence & Invariants (`I1`–`I6`)

- **`11/13` partitions untouched (`0` diff bytes):** `BOOTPARA`, `DRAMPARA`, `PARTPARA`, `M0`,
  `BOOT`, `LINUX`, `SRIC`, `CPU`, `SHELLCMD`, `ICONBIN`, and `RES` are byte-identical to stock
  `v1.21` (`FDRVPARA` is absent and fenced by name). Only `RTOS` and `INITFS` change.
- **`0/25` regulatory/radio files touched:** Every `lib/firmware/*` file is byte-identical; country
  codes, DFS, TX power, and radio crypto remain 100% stock.
- **`68` forbidden `RTOS` VA ranges & Mode-6 recovery veneers:** `0` bytes touched in the
  updater/recovery cone, PMIC/power/thermal, lens/shutter/IBIS, storage/FS flush, or
  version/drive-format tables; all `22` Mode-6-reachable hunks (`9` UI + `10` BATT + `3` WIFI)
  route through `20` in-stock-span veneers at `0x53003db0..0x53003ff0` without ever touching the
  appended `RTOS` tail (`>= 0x5440ce00`, verified in Unicorn with `[0x5440d000, 0x55000000)`
  unmapped; the remaining `39` non-Mode-6 hunks are exercised in the mapped `61`-hook disarmed
  off-path test).
- **Container & `RELC` envelope:** All 4 additive-zero checksums verified non-sentinel,
  `comp_len < uncomp_len`, stock-matched `32,768`-byte first `RELC` block, `raw_0x8000_count == 0`,
  zero `ext == 0x00` tokens, and `INITFS` strictly within the `31 MiB` `slram0` cap.
- **Un-bumped version & compile-time gates:** Numeric firmware version stays `1.21.10.12` so the
  stock updater's `new >= cur` check accepts official stock `v1.21` directly. Both
  `FLASH_INSTALL_ENABLED = false` (shared `ricoh_gr`) and `CFW_FLASH_STAGE_ENABLED = false`
  (automated SD-root custom firmware staging) remain hard-disabled pending on-camera Tier-0
  `SYS_relc` validation. Stock `v1.21` SHA-256 verification, Stage-0 (`enable=0`) default, and
  same-dir stock-overlap rejection (`R6`) are always enforced (with zero `--force` bypass; CLI
  `build` emits a verified stock backup ZIP by default or accepts `--skip-backup` since `--stock`
  is never modified).

## 4. Three-Layer Kill-Switch, Single-Bank Caveats & One-Step Stock `v1.21` Restore

The shared `boot_gate` (`1` `A7RTOS` hunk, `2,100` B cave + `576` B in-stock-span recovery veneers)
relies on the stock CRT `.data` copy to zero the 12-byte kill-switch slot on every cold and warm
boot before releasing Cores 1 and 2. It runs only when `boot_mode == 0` on GR IV (`0x027c`) or GR
IV HDF (`0x028a`, via `SystemConfig.project_number` at `[[0x553a2558] + 0x04]`), refuses Monochrome
(`0x0289`), `MENU`+Power, playback/special modes, and recovery modes (`{5, 6, 7, 8, 10}`), uses
non-blocking `TMO_POL=0` polling on cached-SD boots (`[bu+0x7a] != 0`, failing closed to stock
`enable=0` if async SD mount is still in flight), reads strictly `C:\GR\ENABLE.CFG` (`<= 1,024` B,
read-only; never `I:\`, `H:\`, or `DCIM/`), verifies strict schema + IEEE CRC-32, and mirrors
`G4LX` magic, `flags`, and bitwise complement `~flags` to Core 3 Linux over non-cached IPC (cleared
on clean shutdown by `shutdown.sh`, on normal boot by `boot_gate`, and on `restrict` mode by
`rc.local` after `camctld` starts).

1. **Layer 1 — Instant stock boot (no re-flash):** Power off and eject the removable microSD card,
   delete `GR/ENABLE.CFG`, or keep the default Stage-0 `enable=0` file. *(Note: while disarmed, the
   patched `RTOS` and `INITFS` partitions remain in flash and every RTOS hook / Linux wrapper exits
   on its disarmed fast path to stock code with zero `/dev/mem` writes; re-flash stock `v1.21` to
   restore flash bytes.)*
2. **Layer 2 — Button bypass (no re-flash):** Boot into playback mode (`PLAY`+Power;
   `boot_mode != 0` refuses arming) or hold `MENU`+Power with no `fwdc248b.bin` on the microSD card.
3. **Layer 3 — One-step stock `v1.21` restore:** With a DB-120 battery at `>= 80%`, use the
   **Restore** tab on <https://libimg.github.io/camera/ricoh-gr-iv/> or `ricoh-gr-iv restore-stock`
   to verify SHA-256 `bf4d6c35f6da1c16ed5f2943af570eab8fef326f7501a2b3ce5413fa55ec5c99`, write
   official stock `fwdc248b.bin` to the microSD root, and remove `GR/ENABLE.CFG` (`DCIM/` stays
   untouched). Insert the card, power on holding `MENU`+Power, confirm the update, and delete
   `fwdc248b.bin` once complete. *(Note: like an official Ricoh update, flashing rewrites the
   single on-board `RTOS` and `INITFS` banks sequentially — losing power mid-flash can leave the
   camera unbootable, so always use `>= 80%` battery. Stock `v1.21` overwrites its full
   `41,063`-sector `RTOS` and `42,920`-sector `INITFS` in place, leaving any unread slack sectors
   beyond stock length and incrementing the normal firmware update counter.)*

## 5. Clean-Room Patcher & CLI Workflow

- **Browser PWA:** Open <https://libimg.github.io/camera/ricoh-gr-iv/> and follow the 4-step
  single-panel wizard (`Back` / `Next →`): (1) select your official `fwdc248b.bin` or `gr4_v121.zip`
  (never modified — keep your original `v1.21` file for 1-step `MENU`+Power restore), (2) complete
  the safety preflight (`>= 80%` battery, confirm GR IV / HDF — not Monochrome) and configure
  pillar toggles (Stage-0 `enable=0` by default), (3) build locally in WebAssembly, write
  `fwdc248b.bin` + `GR/ENABLE.CFG` + `GR/README.txt` directly to your microSD card via
  `showDirectoryPicker` (never touching `DCIM/`) with automatic post-write read-back SHA-256 and
  `ENABLE.CFG` CRC-32 verification (plus a manual download + read-back fallback for Safari/Firefox),
  and (4) safely eject and flash on-camera with the 3-layer rollback guide. Dedicated top-level
  tabs also cover direct-SD `GR/ENABLE.CFG` toggling, one-step direct-SD stock restore (with
  optional stock recovery ZIP export), partition/hunk audit, and the stored changelog.
- **Native CLI (`cli/ricoh-gr-iv`):**

```bash
# Offline metadata, changelog & patch-manifest inspection
cargo run --release -p ricoh-gr-iv-cli -- inspect --list-supported
cargo run --release -p ricoh-gr-iv-cli -- changelog --summary
cargo run --release -p ricoh-gr-iv-cli -- export-patch --out ricoh-gr-iv-v1.21-gr4.2.patch.json
cargo run --release -p ricoh-gr-iv-cli -- verify --patch-bundle ricoh-gr-iv-v1.21-gr4.2.patch.json

# Verify stock v1.21 and build (Stage-0 enable=0 by default; pass --enable true to arm;
# emits a verified stock backup ZIP by default, or pass --skip-backup to skip redundant ZIP copy)
cargo run --release -p ricoh-gr-iv-cli -- build --stock path/to/fwdc248b.bin --out-dir ./out
cargo run --release -p ricoh-gr-iv-cli -- build --skip-backup --stock path/to/fwdc248b.bin --out-dir ./out-fast
cargo run --release -p ricoh-gr-iv-cli -- verify --stock path/to/fwdc248b.bin --patched ./out/fwdc248b.bin
cargo run --release -p ricoh-gr-iv-cli -- diff --stock path/to/fwdc248b.bin --patched ./out/fwdc248b.bin

# Stage/update GR/ENABLE.CFG toggles only, or prepare one-step stock v1.21 restore (DCIM/ untouched)
cargo run --release -p ricoh-gr-iv-cli -- stage-sd --sd /path/to/card --af true --instant-ui true --battery true --wifi true
cargo run --release -p ricoh-gr-iv-cli -- restore-stock --stock path/to/fwdc248b.bin --sd /path/to/card
```

For full end-to-end deterministic verification (reproducible `.afpack` rebuild, CLI, Unicorn ARM32,
`unsquashfs`, QEMU ARMv7, headless Chrome WASM E2E, and `check_clean.py`), run
`GR_FW_DIR=/path/to/ricoh_gr_fw ./scripts/verify_gr4_cfw_release.sh`.
