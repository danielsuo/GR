# Fujifilm X half (`fujifilm-x-half`) Changelog

All notable clean-room custom-firmware revisions for the Fujifilm X half (`FINEPIX X-HF1`, `KC36D10`, `x.5`) are recorded here. No proprietary Fujifilm, Ability Enterprise, or iCatchtek firmware bytes are distributed; users supply their own official `FPUPDATE.DAT`, verified and patched locally in the browser WebAssembly patcher (`https://libimg.github.io/camera/fujifilm-x-half/`) or via the matching native CLI (`cli/fujifilm-x-half`).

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
| `firstburn` (Linux `zImage` + XZ SquashFS) | 13,893,632 | Yes | 0 | Byte-identical (`4,325,376` B `zImage` + `9,568,256` B SquashFS) |
| `DRAM CODE` (`FW1`) | 14,910,464 | No | 3,097 | 17 disjoint hunks (`4,044` B span); `+1` B if optional `2.00.07` sub-version bump selected |
| `SUNP BURN HDR 3` | 2,384 | Yes | 0 | Byte-identical (21 preserved per-camera file records) |
| `DRAMPAR3` | 1,786 | Yes | 0 | Byte-identical |
| RSA Signature + IAB OTA Footer | 1,280 | Trailer | 0 (or stripped in `.brn`) | Preserved/re-wrapped in `FPUPDATE.DAT`; stripped in raw `.brn` |

### Disable & Stock Restore

1. **Disable RAW immediately (no re-flash):** Switch `IMAGE SIZE` back to `L`, `M`, or `S` (or power off if running the temporary RAM-only Tier-0 trial).
2. **One-step factory firmware restore (no USB cable):** Copy official unmodified Fujifilm `Ver. 2.00` `FPUPDATE.DAT` (SHA-256 `3c1c662957003e5bab4f2a8fcb184180d72a92dbdec4fbeea030dac0df755d68`) to the root of a formatted SD card with `>= 80%` battery, and boot holding `PLAY` + Power On to run the stock updater.
3. **Emergency SD recovery:** Extract the verified stock `firmware.brn` (SHA-256 `8ccf347810832a1ea9c8785768a0a234c19de21081f987c7dfb04b6a37eca6bb`) from your `x.5-backup-xhalf-*.zip` to the SD card root and follow the Stage-1 `ISP` recovery procedure in [`docs/fujifilm-x-half.md`](../docs/fujifilm-x-half.md).
