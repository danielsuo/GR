# Ricoh GR IV (`ricoh-gr-iv`) Changelog

All notable clean-room custom-firmware revisions for the Ricoh GR IV (`KB636`, including GR IV HDF; excluding GR IV Monochrome) are recorded here. No proprietary Ricoh firmware bytes are ever committed, hosted, or uploaded; users supply their own official `fwdc248b.bin` (or `gr4_v121.zip`), verified and patched 100% locally in the browser WebAssembly patcher (`https://libimg.github.io/camera/ricoh-gr-iv/`) or via the matching native CLI (`cli/ricoh-gr-iv`).

## `v1.21-gr4.1` — 2026-12-29

- **Status:** Clean-room, pre-hardware release — verified against official stock `v1.21` by lossless round-trip, `I1`–`I6` safety audit, stock `FwDecoder`/`Relc::Decode` ARM32 emulation with a strict `RELC` Type-2 LZSS MMIO model (plus independent C decode), independent `unsquashfs 4.7.5` audit, unified 4-pillar Unicorn ARM32 and QEMU ARMv7 cold emulation, and byte-exact browser-WASM vs native-CLI SHA-256 parity. On-camera Tier-0 silicon `SYS_relc` verification (`G3`) and physical-camera battery/latency measurements remain pending; start with a Stage-0 dry-run (no `GR/ENABLE.CFG` or `enable=0`) on first boot.
- **Target camera:** Ricoh GR IV (`KB636`, `model_id = 0x027c`) and GR IV HDF. GR IV Monochrome is **not** supported by this build.
- **Pinned stock firmware:** Official Ricoh GR IV `v1.21` (`1.21.10.12`, `fwdc248b.bin`, `38,917,288` bytes; official `gr4_v121.zip` `34,697,047` bytes, SHA-256 `ace9fc65f6e4fa3b1096d590ba4bddad4f4814e075a4d85a973cb943f166da73`).
- **Pinned stock `fwdc248b.bin` SHA-256:** `bf4d6c35f6da1c16ed5f2943af570eab8fef326f7501a2b3ce5413fa55ec5c99`
- **Pinned stock unpacked stream SHA-256 (`69,638,884` bytes):** `38352e38a626e14f599cb3df740b115b515a05a3c6bf45de55fb70b06bdd0bdf`
- **Deterministic patched `fwdc248b.bin` size:** `41,270,288` bytes (`39.36 MiB`, `comp_len = 41,269,752` B)
- **Deterministic patched `fwdc248b.bin` SHA-256:** `deae208c64cf25d3b436cc4dcb6ff893359c64422b83667f9eac47c4dc77b649`
- **Deterministic patched unpacked stream SHA-256 (`70,791,396` bytes):** `7f4d776ec42f866269eb052f69311b7190c71cc0499b2ced96a1702624d60407`
- **Numeric firmware version:** Un-bumped `1.21.10.12` (so the stock updater's `new >= cur` check continues to accept official stock `v1.21` directly for one-step restore).
- **Clean-room patch manifest:** `ricoh-gr-iv-v1.21-gr4.1.patch.json` (0 proprietary Ricoh bytes; 63 disjoint 4-byte `A7RTOS` hook hunks = `252` B `.text`/vtable span; `INITFS` composed in canonical `UI -> BATT -> AF -> WIFI` order).

### Changes by Pillar

Every pillar is independently toggled at boot via CRC-32-protected `C:\GR\ENABLE.CFG` on the removable microSD card (`enable`, `af`, `instant_ui`, `battery`, `wifi`) with **no re-flash** required to change features.

#### 1. Updated Autofocus (`af=1` — 23 `A7RTOS` hunks + Core 3 NEON `af-camd`)
- **Hybrid PDAF & controller (`[emulation-verified]`):** Integrates `PhaseConf-MLP` phase-confidence gating and the pure-integer Q16 `af_frontier` controller (`< 150 µs` budget at 400 Hz in ARM32 emulation, zero VFP/NEON instructions in `A7RTOS` caves, 3-core SMP-safe atomics/barriers), plus `+F7` dark-scene pyramid support (`<= 3.0 ms` budget; optional sub-flags `b15..b19` stay off by default under `CFW_FLAG_AF_DEFAULT = 0x0000_7fff`).
- **Subject tracking & Core 3 vision (`[emulation-verified]`):** Adds 3-regime tap/face/eye `SubjectTracker` running on a dedicated `96 KiB` pivot stack (and `96 KiB` pyramid pivot stack), paired with the clean-room static ARMv7 NEON `af-camd --tier-b` daemon and self-trained `PersonHead-Nano` v1 Q7 weights (`108,456` B, SHA-256 `ac8aaf2a651fbbc3c14522e64a8090656e46408de1f3b36d5504875f4d9d4754`) over CRC-32-checked shared-memory seqlock IPC. `af-camd` exits immediately when `af=0` or `enable=0`, sleeps at 0% NEON CPU when `wake_demand == 0`, uses zero PL0 `CNTPCT` reads, and falls back to Tier-A within `<= 2` ticks on disconnect.
- **Full-Press Snap & actuator safety fence (`[emulation-verified]`):** Adds Full-Press Snap fast slew with early-exit cache clearing and a mandatory opcode-split actuator fence (`b11`) enforcing calibrated stroke limits, slew-rate caps, cold-temperature caps, a `>= 42.0 °C` (`420 dC`) thermal latch, and zero-syscall hot-path cached temperature polling (`<= 10 Hz`, `1.0 s` TTL). All 31 non-AF lens-command callers (boot, power-off retract, homing, factory) remain untouched stock.
- **Simulation context:** Prior offline tracking benchmark measured `95.0%` sharp frames across 12 synthetic tracking scenes (`[simulation-measured]`, not yet measured on a physical GR IV body).

#### 2. Instant UI On (`instant_ui=1` — 22 `A7RTOS` hunks, `1,120` B cave + `INITFS`)
- **Early interactive shooting HUD (`[binary-verified]`):** Overlaps `LiveViewController` HUD and dial/`MENU`/`ADJ` entry with lens-extend/sensor/ISP readiness instead of waiting in the startup placeholder controller (eliminates the ready-event wait + 1 dummy canvas frame, `~16.7 ms` at 60 Hz; mechanical lens extension remains hardware-bound).
- **Fast standby wake (`[binary-verified]`):** Uses backlight-only standby (`DISPOFF`/`DISPON`) instead of full panel `SLPIN`/`SLPOUT`, removing 8 Vsyncs (`~133.3 ms` at 60 Hz) on wake and `~100–117 ms` (6 Vsyncs + `17 ms`) on standby entry.
- **Faster power-off & welcome splash (`[binary-verified]`):** Skips the `1,000 ms` normal goodbye JPEG hold (`+0–100 ms` retry) while keeping `2,000 ms` error warnings and the full 5-way filesystem/lens/subsystem flush gate 100% intact. Compresses the first-boot/reset welcome splash from `6,000 ms` to `5 ms` (`5,995 ms` saved; normal cold boot already skips it).
- **Snappier transitions, inputs & Linux scripts (`[binary-verified]`):** Removes the `176 ms` playback single-image slide animation (when enabled in menu) and `48 ms` overlay slide animation, tightens discrete menu scrolling, D-pad/repeat/touch/quick-view responsiveness, and sub-polls startup waits while preserving exact stock worst-case timeout caps (`2,100 ms`, `512 ms`, `10,000 ms`). Includes `G4LX`-gated `etc/rc.local` and `usr/bin/shutdown.sh` fast boot/shutdown edits.

#### 3. Extended Battery Life (`battery=1` — 13 `A7RTOS` hunks, `980` B cave + `INITFS`)
- **Two stock power-saving bugs fixed (`[binary-verified]`):** Widens the `±0.5°` (1 LSB) IMU deadband that let ordinary hand tremor defeat Monitor Power Saving (`MonPS`) every `1 s` tick, and guards `ExitMonPS` while `in_sleep == 1` so tilting a sleeping camera no longer churns LCD brightness or re-arms the `40 ms` (`25 Hz`) auto-brightness timer.
- **Eco-Instant idle policy (`[binary-verified]`):** Tightens `MonPS` entry (`3 s`), dims `MonPS` LCD floor (`13 nt`), caps default sleep to `10 s` (paired with Instant UI fast wake and automatic `20 s` demotion to deep panel sleep), scales auto-brightness and its poll timer, and adds Tier-2 idle `WFI`, printf gating, and lazy wireless init.
- **Core 3 Linux lazy/eco cuts (`[binary-verified]`):** Launches `webapid` lazily on SoftAP start, lowers daemon log levels from `info` to `warn`, defers NXP IW612 `mlan.ko`/`moal.ko` loading into `/usr/bin/gr4_load_iw612.sh`, and adds side-by-side `/usr/lib/gr4-eco/*` binaries (`100 ms -> 500 ms` poll coalescing for `sysmgrd`/`netmgrd`/`bled`/`webapid`, plus `760.0/1022.5 ms` power-off BLE advertising for `sysmgrd`). Zero stock `/usr/bin` ELFs are modified in place.
- **Projected DB-120 gains (`[datasheet-estimate]` — NOT yet measured on camera, `6.40 Wh` usable model):**
  - CIPA-style `30 s`/shot (`285 nt`, `Sleep = 30 s`): stock handheld `252` shots → Tier 1 `329` shots (`+30.2%`); vs bench-still stock `315` shots: `+14` shots (`+4.2%`).
  - CIPA-style `30 s`/shot with `Sleep = 10 s`: stock manual `Sleep = 10 s` `475` shots → Tier 1 `537` shots (`+13.1%`, sensitivity `427–616`) → combined T1+T2+AF+UI `556` shots (`+17.0%` beyond manual `Sleep = 10 s`).
  - Street Walk (`2 h`, `150` shots, outdoor Auto `~550 nt`, `APO = 60 s`): stock `324` shots (`4.32 h`) → combined T1+T2+AF+UI `529` shots (`7.05 h`, `+63.2%` vs factory default `Sleep = 30 s`; `+12.8%` beyond manual `Sleep = 10 s` `469` shots).

#### 4. Wi-Fi & GR World Fixes (`wifi=1` — 4 `A7RTOS` hunks, `676` B cave + `2,280` B shim + 16-bug `INITFS` pack)
- **Reliable first-try SoftAP join & BLE→Wi-Fi handoff (`[binary-verified]`):** Waits for `hostapd` `state=ENABLED` (not just `PONG`) before returning, orders `uap0`/`udhcpd`/`hostapd` and `netmgrd` startup cleanly, pre-creates `/tmp/wlan_mode` so `bled`'s one-shot `inotify_add_watch` never permanently misses `ENOENT`, and serializes `start_wlan.sh`, `stop_wlan.sh`, `ble_enable.sh`, and `gr4_load_iw612.sh` with an atomic lockdir while cleaning stale PID files and stopping `hostapd` before downing `uap0`.
- **WPA2/WPA3, 5 GHz & DHCP fixes (`[binary-verified]`):** Sanitizes runtime `/tmp` `hostapd` config (fixes `sae_require_mfp`, `sae_pwe=2`, `rsn_pairwise=CCMP`, 64-hex PSK conversion, `acs_exclude_dfs=1`, channel 165 width, and inactivity/rekey tuning). Expands runtime `/tmp/udhcpd.wifi.conf` from `9` IPs (`192.168.0.2..10`) to `99` IPs (`192.168.0.2..100`) with a RAM-backed `/tmp/udhcpd.leases` file (fixing the read-only SquashFS lease path and rotating private MAC exhaustion) and omits `router`/`dns` so phones retain cellular data.
- **Faster, stall-free `/v1/*` transfers (`[binary-verified]`):** Adds the freestanding `2,280` B `LD_PRELOAD` shim `/usr/lib/gr4-wifi/libgr4_wifi_sock.so` (`TCP_NODELAY`, `SO_KEEPALIVE`, `TCP_KEEPIDLE`/`TCP_KEEPCNT=5`, `TCP_USER_TIMEOUT=25000`) so half-open `/v1/changes` WebSockets cannot permanently exhaust `webapid`'s 16-slot worker pool, applies 14 `/proc/sys` TCP/socket buffer tunables (`rmem_max = 1 MiB`, `wmem_max = 2 MiB`, `tcp_slow_start_after_idle = 0`, `tcp_notsent_lowat = 256 KiB`), and installs a side-by-side `/usr/lib/gr4-wifi/webapid` raising HTTP keep-alive timer step from `5 s` to `15 s`.
- **No mid-handoff sleep & clean Battery coexistence (`[binary-verified]`):** Prevents `Sleep`/`APO` during the phone "Join?" prompt, brief `2→1` reconnects, and `MobileAppGuideController` sessions. When both `battery=1` and `wifi=1`, keeps fast BLE advertising (selecting `/usr/lib/gr4-eco/poll/sysmgrd`), stock `bled`, and `/usr/lib/gr4-wifi/webapid`. 100% compatible with the unmodified Ricoh GR World app; **0/25** `lib/firmware/*` regulatory/radio files are touched (country codes, DFS, TX power, and crypto stay stock).

#### 5. Safety, Kill-Switch & Recovery (`boot_gate` — 1 `A7RTOS` hunk, `1,924` B cave)
- **Auto-zeroed opt-in kill-switch:** Stock CRT `.data` copy resets the 12-byte kill-switch slot to zero on every cold and warm boot before releasing Cores 1 and 2. `boot_gate` runs only in normal boot (`boot_mode == 0`), refuses `MENU`+Power, playback/special boot modes, and recovery modes (`{5, 6, 7, 8, 10}`), reads strictly `C:\GR\ENABLE.CFG` (`<= 1,024` B, read-only, never `I:\`, `H:\`, or `DCIM/`), checks strict schema + IEEE CRC-32, and mirrors flags to Core 3 Linux over non-cached `G4LX` IPC.
- **Hard fences & invariants (`I1`–`I6`):** `11/13` partitions stay byte-identical (`0` diff bytes); `0` bytes touched in all `68` forbidden `RTOS` VA ranges (updater/recovery cone, PMIC/power/thermal, lens/shutter/IBIS, storage/FS flush, version/drive-format tables); `0/25` `lib/firmware/*` regulatory and radio firmware files touched; all 4 additive-zero checksums verified non-sentinel; `comp_len < uncomp_len` and `ext == 0x00` count `0` for the silicon `RELC` envelope; `INITFS` strictly within the `31 MiB` `slram0` cap; shared `gr_fw::targets::ricoh_gr::FLASH_INSTALL_ENABLED = false` and `CFW_FLASH_STAGE_ENABLED = false` (automated SD-root firmware staging remains gated pending on-camera Tier-0 `SYS_relc` validation).

### Partition & Byte Diff Table (`v1.21` → `v1.21-gr4.1`)

| Partition | Fenced | Stock Size (B) | Patched Size (B) | Diff Bytes | Patched SHA-256 |
|---|---|---:|---:|---:|---|
| `BOOTPARA` | Yes | 72 | 72 | 0 | `e6ab13ff2147fa912214de58f9e8f60001aeeaf08865921399cc842ed88e742c` |
| `DRAMPARA` | Yes | 556 | 556 | 0 | `a8cb59de25e213235d1ad695d569aef3ccf459f650be00fcf019886b837d5a2c` |
| `PARTPARA` | Yes | 516 | 516 | 0 | `8b313e57c4a7599978e518b09b77e57f2331092bf4637b5134c194989d8ec4a8` |
| `M0` | Yes | 74,072 | 74,072 | 0 | `291f66e6ee0fb68dd4093af9c332139d9f67ebba9520b770deae86313dde80ad` |
| `BOOT` | Yes | 22,264 | 22,264 | 0 | `406f8efa8cfb1ab55486efb5df3bbee0d8ad1b0a0c57e4475fc4145c5b211d55` |
| `RTOS` | No | 21,024,256 | 21,365,760 | 352,627 | `177b20245e1369020e021187808feea914e8010dfefccfce7d75170d99c414e1` |
| `LINUX` | Yes | 5,781,504 | 5,781,504 | 0 | `748caf5c3202effdbc6f593956f8b11c6aa6975960fc0de4832455ab0e71a0f9` |
| `INITFS` | No | 21,975,040 | 22,786,048 | 22,443,910 | `7b3471f5945ac84af2f9e3d8ee60c27cd667518c08a9cba6fa14a6e4b0edec99` |
| `SRIC` | Yes | 155,648 | 155,648 | 0 | `788d985db7e728faf50a6b394df5b3a1ac5999a6f1a4881acbc7ffa4395bba4e` |
| `CPU` | Yes | 131,072 | 131,072 | 0 | `b24cf604ad0f72fad8706470ca11393d6d8fe5113ab5f0270e18a206b875d1a3` |
| `SHELLCMD` | Yes | 42,240 | 42,240 | 0 | `5d91513d7fefd9be86919113f137c94f9df53efab9794a71253ab446867c0e83` |
| `ICONBIN` | Yes | 15,790,304 | 15,790,304 | 0 | `3c4d2fed24859a96dc2fde5b2a51c27926867d3119db6367722719a202f73d04` |
| `RES` | Yes | 4,641,128 | 4,641,128 | 0 | `59a77df14ec3aad9b88c76c92e69c482cf821659b5698008ba4817a94b5d2178` |

- **Summary:** `11/13` partitions have `0` diff bytes (`FDRVPARA` absent and fenced by name). `RTOS` grows by `341,504` bytes (512-byte aligned, `41,730` sectors, `63` disjoint 4-byte hunks = `252` B `.text`/vtable span, `152,795` B changed/non-zero). `INITFS` has `916` inodes (`898` stock + `13` added files + `5` added parent directories; `5` stock scripts replaced, `18` total overlays; `22,783,864` B `bytes_used`, `9,719,808` B free under the `31 MiB` `slram0` cap), and **`0/25` `lib/firmware/*` regulatory/radio files touched**.

### Kill-Switch & One-Step Stock `v1.21` Restore

1. **Layer 1 — Instant stock boot (no re-flash):** Power off and eject the removable microSD card, delete `GR/ENABLE.CFG`, or replace it with a Stage-0 `enable=0` file. Every hook stays 100% stock on the next boot.
2. **Layer 2 — Button bypass (no re-flash):** Boot into playback mode (`PLAY`+Power; `boot_mode != 0` refuses arming) or hold `MENU`+Power with no `fwdc248b.bin` on the microSD card.
3. **Layer 3 — One-step stock `v1.21` restore:** With a DB-120 battery at `>= 80%`, use the **Restore** tab on `https://libimg.github.io/camera/ricoh-gr-iv/` or `ricoh-gr-iv restore-stock --stock <backup-or-fwdc248b.bin> --sd <mount>` to verify SHA-256 `bf4d6c35f6da1c16ed5f2943af570eab8fef326f7501a2b3ce5413fa55ec5c99`, write official stock `fwdc248b.bin` to the microSD root, and remove `GR/ENABLE.CFG` (`DCIM/` stays untouched). Insert the card, power on holding `MENU`+Power, confirm the update, and delete `fwdc248b.bin` once finished.
