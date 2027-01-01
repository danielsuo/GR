# Fujifilm X half (`fujifilm-x-half`) Changelog

All notable clean-room custom-firmware revisions for the Fujifilm X half (`FINEPIX X-HF1`, `KC36D10`, `x.5`) are recorded here. No proprietary Fujifilm, Ability Enterprise, or iCatchtek firmware bytes are distributed; users supply their own official `FPUPDATE.DAT`, verified and patched locally in the browser WebAssembly patcher (`https://libimg.github.io/camera/fujifilm-x-half/`) or via the matching native CLI (`cli/fujifilm-x-half`).

## `v2.0.0-x.5.2` — 2026-12-31

- **Status:** Pre-hardware validation — first-flash safety & reversibility hardening (`X1`–`X6`, grounded in static `Ver. 2.00` binary analysis, real-firmware round-trip verification, and ARMv7-A instruction emulation of all hardened caves/hooks).
- **Target camera:** Fujifilm X half (`FINEPIX X-HF1`, ODM board `KC36D10` / `HW_KC36D10_B0`).
- **Pinned stock firmware:** Official Fujifilm `Ver. 2.00` (internal `2.00.06`, released `2026-09-30`, `FPUPDATE.DAT`, `165,795,434` bytes).
- **Pinned stock `FPUPDATE.DAT` SHA-256:** `3c1c662957003e5bab4f2a8fcb184180d72a92dbdec4fbeea030dac0df755d68`
- **Pinned stock `SUNP BURN FILE` (`.brn`, `165,794,154` bytes) SHA-256:** `8ccf347810832a1ea9c8785768a0a234c19de21081f987c7dfb04b6a37eca6bb`
- **Pinned stock `DRAM CODE` (`14,910,464` bytes) SHA-256:** `80350bd2bc37b4ce985742ff85a747f7c7ad1ed9be401534ba57ac3262f1d923`
- **Deterministic patched `FPUPDATE.DAT` SHA-256 (un-bumped `2.00.06`):** `998754c14eb354a4b74cf5ef84c4aaf8a03170a55afb278a8d66a86d3b637b0e`
- **Deterministic patched `FPUPDATE.DAT` SHA-256 (sub-version `2.00.07`):** `62a8d893f3e0159f19aecc7b423a02bb98c546ccbf320de5fdbe203f5c5a7cbf`
- **Deterministic patched `.brn` SHA-256 (`2.00.06` / `2.00.07`):** `ae12b6cd670a28ac10d751a1a9cf8908f16dd9b916d810275d63cd1d6cdc8f01` / `af65e25e5edf86705127a86421718097c2c3deb4deae037a34c5a502def0a6d5`
- **Deterministic patched `DRAM CODE` SHA-256 (`2.00.06` / `2.00.07`):** `434971d8fb43808ab5ef5d7ea3fec1246f0f72285c4db2c28ee10ee83e0e04a9` / `dbad1a98d49f8e3f7c1285cdab62792dd6676b8af950a2828bafb310aeb6e5f8`

### Changes (`v2.0.0-x.5.1` → `v2.0.0-x.5.2`)

#### First-Flash Safety & Reversibility Hardening (`X1`–`X6`)
- **`X1` — SD runtime kill-switch (`D:\XHALF.OFF`):** Added a 1-shot lazy SD probe (`x5_kill_switch_active`, cached in `C3` RAM word `0x40ad8db8` as `0 = unprobed / 1 = absent / 2 = present` once SD root is mounted; unmounted pre-SD boot returns `0` without caching, absent caches `1` and returns `0`, present caches `2` and returns `1`) checked across all `C3` menu/HUD/saveRaw hooks and `C1` `x5_dng14_write`. Creating `XHALF.OFF` at SD root reverts the camera to stock 3-row `L`/`M`/`S` JPEG-only behavior without re-flashing. **Power-cycle required:** because the probe result is cached once per boot, power-cycle the camera after adding or removing `D:\XHALF.OFF` or swapping SD cards.
- **`X2` — OOM `.DNG` → `.RAW` filename fallback:** When `sp5kMallocCache(0x14000)` returns `NULL` in `C1`, `x5_dng14_write` rewrites a trailing uppercase `.DNG` extension (`0x2e, 0x44, 0x4e, 0x47`, matching `H03`–`H05`) in place to `.RAW` before delegating to stock `cdspWriteRawFile` (`.DAK` and short paths stay untouched), preventing raw Bayer bytes from ever being written under a `.DNG` extension.
- **`X3` — Transactional DNG header/pixel/close error checking & partial-file cleanup:** `C1` checks `vfsFileOpen` (`== 0`, since stock `0x4013f4ac -> 0x4001019c` normalizes all open failures to `0`), header `vfsFileWrite` (`!= 0x14000`, skipping the 35.5 MB pixel write immediately on short header write), pixel `vfsFileWrite` (`!= rawBytes`), and `vfsFileClose` (`!= 0`); on any write or close error, `C1` closes the handle if opened, unlinks the partial `.DNG` via `vfsFileDelete` (`0x40140948`), posts the semaphore and frees the `81,920`-B heap header on every exit path, and returns `1` (`0` only when all three succeed).
- **`X4` — Dual-read SHA-256 verification on every present `HDR3` file + exact inventory counts:** All 21 `HDR3_SPECS` entries require dual-read (`pass1` + `pass2`) SHA-256 verification whenever present on the camera (mandatory and optional alike). CLI, WASM, and Web UI report exact counts (`N present (M mandatory + K optional), A optional absent / 21 HDR3 records`) instead of conflating absent optional records with saved/verified files.
- **`X5` — Hardened 4-field `LSCIQ1.BIN` `OpcodeList2` header guard:** `C3B` (`x5_dng14_enrich` @ `0x40ad9400`) now validates all four structural header fields relative to `r7 = 0x40a640c0` (`BOOTLIQ:LSCIQ1.BIN + 0x40`) before decoding into `OpcodeList2`: `PAR0` magic (`[r7-0x28] == 0x30524150` LE), dimensions `80×60` (`[r7-0x20] == 0x003c0050` LE), `DAT0` magic (`[r7-0x08] == 0x30544144` LE), and exact payload length (`[r7-0x04] == 0x00009600` LE). Any mismatch leaves `OpcodeList2` cleanly omitted (tag `0xC741` count `0`) with zero out-of-bounds reads.
- **`X6` — Honest pre-hardware safety disclosures & exact hook-site equivalence:** Explicitly documents that patched `.06`/`.07` images are unsigned (rejected with `0` NAND writes by normal stock OTA), Tier-0 RAM-only probe is the mandatory first hardware step, Path 2B requires a fresh cold boot without opening `MENU → FIRMWARE` first (stock `cmd>` exposes `dcachewb`/`dcacheinv` only, no I-cache invalidate command), `L+RAW` persists in `B:\USER_RES\UISETUPO.BIN (+0x11e)` (cleared by switching to `L`/`M`/`S` or running `SET UP → USER SETTING → RESET`), and `PLAY`+Power / Stage-1 `ISP` `D:\firmware.brn` recovery are statically verified (pre-hardware). Verified and hardened exact stock hook-site equivalence for `H07` (`0x4020e36c -> 0x40ad8eec`, replacing `str r0, [r4, #0x340]` ahead of `memset` `0x4000cdf0`, storing `0x40ad9314` with `r1=0, r2=0x20` when armed and restoring `str r0, [r4, #0x340]` with `r1=0, r2=0x18` when `XHALF.OFF` is active) and `H08` (`0x4021b398 -> 0x40ad8f4c`, replacing the 9-insn `[r2+8]` + `8 × 0x74` `0x40e65950` commit sequence `0x4021b398..0x4021b3bc` — 1 primary byte + 8 table bytes at stride `0x74`, `cmp r3, #928` — and replaying all 9 stock writes verbatim on `L`/`M`/`S` and when `XHALF.OFF` is active).

### Partition & Byte Diff Table (`Ver. 2.00` → `v2.0.0-x.5.2`)

| Section | Stock Size (B) | Fenced | Changed Bytes (`2.00.06`) | Notes |
|---|---:|---|---:|---|
| Master Header (`SUNP BURN FILE`) | 512 | Header (except checksum) | 4 | Balancing 32-bit `brn_checksum` at `+0x1fc` (`0xA7C2964C` for `.06`, `0xA7C2964B` for `.07`) |
| Stage-1 `ISP` bootloader | 666,112 | Yes | 0 | Byte-identical; retains unsigned `D:\firmware.brn` recovery (statically verified pre-hardware) |
| `SUNP BURN HDR 1` | 4,096 | Yes | 0 | Byte-identical |
| `SUNP BURN HDR 2` | 288 | Yes | 0 | Byte-identical |
| `RES A` (`A:\RO_RES`) | 125,829,120 | Yes | 0 | Byte-identical (16 per-unit files preserved by `HDR3`) |
| `RES B` (`B:\USER_RES`) | 10,485,760 | Yes | 0 | Byte-identical (5 user files preserved by `HDR3`) |
| `firstburn` (Linux `zImage` + gzip SquashFS) | 13,893,632 | Yes | 0 | Byte-identical (`4,325,376` B `zImage` + `9,568,256` B SquashFS) |
| `DRAM CODE` (`FW1`) | 14,910,464 | No | 3,531 | 17 disjoint hunks (`4,588` B span: `C1` `816` B, `C2` `1,120` B, `C3` `1,588` B, `C3B` `1,012` B + 13 × 4-B hooks); `+1` B if optional `2.00.07` sub-version bump selected |
| `SUNP BURN HDR 3` | 2,384 | Yes | 0 | Byte-identical (21 preserved per-camera file records) |
| `DRAMPAR3` | 1,786 | Yes | 0 | Byte-identical |
| RSA Signature + IAB OTA Footer | 1,280 | Trailer | 0 (or stripped in `.brn`) | Preserved/re-wrapped in `FPUPDATE.DAT` (unsigned; requires Path 2B RAM unlock); stripped in raw `.brn` |

---

## `v2.0.0-x.5.1` — 2026-12-29

- **Status:** Pre-hardware validation (clean-room patch grounded in static `Ver. 2.00` binary analysis and deterministic round-trip verification; migrated into `libimg/camera` on 2026-12-29).
- **Target camera:** Fujifilm X half (`FINEPIX X-HF1`, ODM board `KC36D10` / `HW_KC36D10_B0`).
- **Pinned stock firmware:** Official Fujifilm `Ver. 2.00` (internal `2.00.06`, released `2026-09-30`, `FPUPDATE.DAT`, `165,795,434` bytes).
- **Pinned stock `FPUPDATE.DAT` SHA-256:** `3c1c662957003e5bab4f2a8fcb184180d72a92dbdec4fbeea030dac0df755d68`
- **Pinned stock `SUNP BURN FILE` (`.brn`, `165,794,154` bytes) SHA-256:** `8ccf347810832a1ea9c8785768a0a234c19de21081f987c7dfb04b6a37eca6bb`
- **Pinned stock `DRAM CODE` (`14,910,464` bytes) SHA-256:** `80350bd2bc37b4ce985742ff85a747f7c7ad1ed9be401534ba57ac3262f1d923`
- **Deterministic patched `FPUPDATE.DAT` SHA-256 (un-bumped `2.00.06`):** `73b88bb20d50d9d0a4202bdd035b5b1a5ec6952860e88ecf7a86905151c4e16a`
- **Deterministic patched `FPUPDATE.DAT` SHA-256 (sub-version `2.00.07`):** `2591fad61815c727271c3cbf0b7ed6d17580f163c3271a8e990a317bbde30bb5`
- **Deterministic patched `.brn` SHA-256 (`2.00.06` / `2.00.07`):** `996cc1a7ff8197fa88758a0de305338f085bd5d20f33bb68b5008ae945fefadf` / `2aab7a69c69951e2918c13b85a7eecff4eb05eb5a6a2f6d2b94e47ed797d82d0`
- **Deterministic patched `DRAM CODE` SHA-256 (`2.00.06` / `2.00.07`):** `a52861db5815e0c81b480d69958f61f3477e8389062aee4fb8360f915d7c1821` / `7d38bbaf67423b92f727e83d0489b0470221dd29f8b0d5957f5f5b0375dda2e5`

### Changes

#### Native In-Camera DNG 1.4.0.0 Capture
- Writes `DSCFxxxx.JPG` alongside untouched, uncompressed 16-bit linear Bayer `DSCFxxxx.DNG` (`4864×3648`, `RGGB`, `BlackLevel = [3200, 3200, 3200, 3200]`, `WhiteLevel = 65520`, `35,569,664` bytes total) via a single zero-copy file write (4 `storeSaveRawFile` hooks + clean-room caves `C1` `712` B, `C2` `1,120` B, and `C3B` `968` B).
- Allocates the `81,920`-byte DNG 1.4.0.0 header dynamically on the RTOS heap, flushes D-cache before SD DMA, frees on every exit path, and falls back to the stock write path if allocation fails (`120` B peak stack, zero VFP).
- Embeds non-destructive lens and color metadata: `OpcodeList2` (`77,172` B, four `80×60` lens-shading `GainMap` planes decoded live from resident `LSCIQ1.BIN` and scaled by aperture `f/2.8..f/11`), `OpcodeList3` (`184` B, 3-plane `WarpRectilinear` distortion and lateral CA model for the FUJINON 10.8 mm f/2.8), dual-illuminant (`StdA`/`D65`) `ColorMatrix1`/`ColorMatrix2` and D50 `ForwardMatrix1`/`ForwardMatrix2`, live `AsShotNeutral` white balance, exposure/ISO/aperture/orientation/RTC EXIF, and `AsShotProfileName` across all 13 Film Simulations.
- Leaves Long Exposure NR `.DAK` dark frames on the unmodified stock path.

#### Menu & Live-View UI
- Adds a 4-row `IMAGE SIZE` menu (`L`, `M`, `S`, `L+RAW`) and a live-view `RAW` badge beneath `[L]` on the main 3:4 LCD (9 hooks + clean-room cave `C3` `1,192` B).
- Persists `L+RAW` across power cycles in an unused `UISETUPO.BIN` byte; `L`, `M`, `S`, Film Camera Mode, and 2-in-1 diptych capture stay 100% stock.

#### Offline Tooling & Safety
- Includes a temporary RAM-only Tier-0 RAW trial (resets on power-off) and an offline `RAW → DNG` converter in both the browser PWA and `fujifilm-x-half` CLI.
- Enforces mandatory verified off-camera backup (`x.5-backup-xhalf-*.zip`, including all 21 `HDR3` per-camera calibration/user files, flash partitions, and emergency recovery `firmware.brn`), `>= 80%` battery, and `G1`–`G8` preflight gates.
- Uses 17 pairwise-disjoint, 4-byte-aligned hunks (`4,044` B total span, `3,097` B differing from stock in `DRAM CODE` for `2.00.06`, `0.027%` of `DRAM CODE`) strictly inside 3 pre-verified all-zero `DRAM CODE` caves and hook words.

### Partition & Byte Diff Table (`Ver. 2.00` → `v2.0.0-x.5.1`)

| Section | Stock Size (B) | Fenced | Changed Bytes (`2.00.06`) | Notes |
|---|---:|---|---:|---|
| Master Header (`SUNP BURN FILE`) | 512 | Header (except checksum) | 4 | Balancing 32-bit `brn_checksum` at `+0x1fc` only (Path 2B) |
| Stage-1 `ISP` bootloader | 666,112 | Yes | 0 | Byte-identical; retains unsigned `D:\firmware.brn` recovery |
| `SUNP BURN HDR 1` | 4,096 | Yes | 0 | Byte-identical |
| `SUNP BURN HDR 2` | 288 | Yes | 0 | Byte-identical |
| `RES A` (`A:\RO_RES`) | 125,829,120 | Yes | 0 | Byte-identical (16 per-unit files preserved by `HDR3`) |
| `RES B` (`B:\USER_RES`) | 10,485,760 | Yes | 0 | Byte-identical (5 user files preserved by `HDR3`) |
| `firstburn` (Linux `zImage` + gzip SquashFS) | 13,893,632 | Yes | 0 | Byte-identical (`4,325,376` B `zImage` + `9,568,256` B SquashFS) |
| `DRAM CODE` (`FW1`) | 14,910,464 | No | 3,097 | 17 disjoint hunks (`4,044` B span); `+1` B if optional `2.00.07` sub-version bump selected |
| `SUNP BURN HDR 3` | 2,384 | Yes | 0 | Byte-identical (21 preserved per-camera file records) |
| `DRAMPAR3` | 1,786 | Yes | 0 | Byte-identical |
| RSA Signature + IAB OTA Footer | 1,280 | Trailer | 0 (or stripped in `.brn`) | Preserved/re-wrapped in `FPUPDATE.DAT`; stripped in raw `.brn` |

### Disable & Stock Restore

1. **Disable RAW immediately (no re-flash):** Switch `IMAGE SIZE` back to `L`, `M`, or `S` (or power off if running the temporary RAM-only Tier-0 trial).
2. **One-step factory firmware restore (no USB cable):** Copy official unmodified Fujifilm `Ver. 2.00` `FPUPDATE.DAT` (SHA-256 `3c1c662957003e5bab4f2a8fcb184180d72a92dbdec4fbeea030dac0df755d68`) to the root of a formatted SD card with `>= 80%` battery, and boot holding `PLAY` + Power On to run the stock updater.
3. **Emergency SD recovery:** Extract the verified stock `firmware.brn` (SHA-256 `8ccf347810832a1ea9c8785768a0a234c19de21081f987c7dfb04b6a37eca6bb`) from your `x.5-backup-xhalf-*.zip` to the SD card root and follow the Stage-1 `ISP` recovery procedure in [`docs/fujifilm-x-half.md`](../docs/fujifilm-x-half.md).
