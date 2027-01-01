# `x.5` — Technical Specification, Safety Proof & Reversibility Contract

**Zero-Teardown Sidecar `.RAW` Capture and Offline Adobe DNG 1.4 Pipeline for the Fujifilm X half (`X-HF1`)**

| Field | Value |
|---|---|
| **Status** | Draft v1.0 (pre-hardware validation; 100% grounded in static `Ver.2.00` binary analysis) |
| **Repository** | `https://github.com/libimg/camera` (`fw/src/targets/fujifilm-x-half`, `cli/fujifilm-x-half`, `wasm/fujifilm-x-half`, `web/fujifilm-x-half`) |
| **Web App (PWA)** | `https://libimg.github.io/camera/fujifilm-x-half/` |
| **Target camera** | Fujifilm X half (`FINEPIX X-HF1`, ODM board `KC36D10` / `HW_KC36D10_B0`) |
| **Target firmware** | Official Fujifilm `X-HF1` `Ver.2.00` (`FPUPDATE.DAT`, released `2026-09-30`, internal banner `FFSD_BRN:KC36D10 v2.0x00.0x06@HW_KC36D10_B0`) |
| **Target `FPUPDATE.DAT` size** | `165,795,434` bytes (`0x09e1d66a`, 158.12 MiB) |
| **Target `FPUPDATE.DAT` SHA-256** | `3c1c662957003e5bab4f2a8fcb184180d72a92dbdec4fbeea030dac0df755d68` |
| **License & redistribution** | MIT License ([`fw/src/targets/fujifilm-x-half/LICENSE`](../fw/src/targets/fujifilm-x-half/LICENSE)) — clean-room specification and host tooling only. No Fujifilm, Ability Enterprise, or iCatchtek firmware binaries or assets are redistributed; users supply their own official `FPUPDATE.DAT`. |


> **Notice:** `x.5` is an independent, unofficial open-source project and is not affiliated with, endorsed by, or sponsored by FUJIFILM Corporation or Adobe Inc. FUJIFILM and X half are trademarks of FUJIFILM Corporation; Adobe, DNG, Lightroom, and Camera Raw are registered trademarks or trademarks of Adobe Inc. No proprietary firmware or copyrighted assets are distributed here — you supply your own official `FPUPDATE.DAT` from [Fujifilm Support](https://www.fujifilm-x.com/global/support/download/firmware/cameras/x-hf1/), verified and patched 100% locally with zero uploads, cookies, analytics, or telemetry. Provided **"AS IS"** without warranty; modifying firmware is at your own risk and may void your manufacturer warranty.

## Quick Start (`v2.0.0-x.5.2`)

| Camera | Official Fujifilm Firmware | Matching `x.5` Release | Status |
|---|---|---|---|
| FUJIFILM X half (`X-HF1`) | `Ver. 2.00` (internal `2.00.06`) | `v2.0.0-x.5.2` | Supported (pre-hardware) |

Open **<https://libimg.github.io/camera/fujifilm-x-half/>** in **Google Chrome** or **Microsoft Edge** on macOS, Linux, ChromeOS, or Android (with a USB-C data cable):

1. **Prepare:** Drop your official X half `Ver. 2.00` `FPUPDATE.DAT` to confirm the `Ver. 2.00 → v2.0.0-x.5.2` match, then select an in-camera-formatted SD card (`>= 2 GB` free) to stage and read-back-verify `EnableTest.txt`, `X5_BACKUP/dump_mtd.sh`, and patched `FPUPDATE.DAT`. *(Disclosure: patched `.06`/`.07` `FPUPDATE.DAT` images are **unsigned** and are rejected with `0` NAND writes by normal stock OTA without the volatile Path 2B RAM unlock.)*
2. **Tier-0 RAM-Only Probe (Mandatory First Hardware Step):** Before any NAND flash, run **Tools → Try RAW in memory first (Tier-0)** (`0` NAND writes; resets on power-off) to verify USB-C `2aad:6500` control and live Bayer `.RAW` capture on your camera body.
3. **Back Up & Install:** Boot into Service Mode (`STILL/MOVIE → MOVIE`, `FLASH → ON`, hold `PLAY` + `POWER ON`), connect USB-C, save your verified `x.5-backup-xhalf-*.zip` (dual-read SHA-256 verification on **every present** `HDR3` calibration/user file with exact present/absent counts, firmware snapshot, flash partitions, and emergency recovery `firmware.brn`, with `LSCIQ.BIN` cached locally), confirm `>= 80%` battery and the pre-install risk acknowledgement, unlock over USB-C from a **fresh cold boot without opening `MENU → FIRMWARE` first** (stock `cmd>` exposes `dcachewb`/`dcacheinv` only — no I-cache invalidate command), then unplug USB-C while ON, run `MENU → SET UP → USER SETTING → FIRMWARE` (~90 s–2 min), and clean temporary files off the SD card.
4. **You're Ready & Runtime Kill-Switch:** Select `IMAGE SIZE → L+RAW` (persisted in `B:\USER_RES\UISETUPO.BIN +0x11e`; switch back to `L`/`M`/`S` or run `SET UP → USER SETTING → RESET` to clear; RAW stays automatically off in Film Camera Mode and 2-in-1), confirm the live-view `RAW` badge beneath `[L]`, and shoot `DSCFxxxx.JPG` + native uncompressed 16-bit `DSCFxxxx.DNG` (`4864×3648`). Creating `XHALF.OFF` at SD root (`D:\XHALF.OFF`) disables all `x.5` menu/HUD/DNG hooks without re-flashing; because `D:\XHALF.OFF` is cached once per boot, power-cycle the camera after adding/removing the file or swapping SD cards.

Optional tools on the page: temporary RAM-only RAW trial (resets on power-off), offline `RAW → DNG` converter for Tier-0 `.RAW` frames (any modern browser, including Safari, Firefox, and Windows), one-step factory firmware restore (`PLAY` + Power On, no USB cable; statically verified pre-hardware), and emergency SD recovery (`firmware.brn`; statically verified pre-hardware). Native CLI: `cargo run --release -p fujifilm-x-half-cli -- identify-fw --list-supported` and `cargo run --release -p fujifilm-x-half-cli -- raw2dng DSCF0001.RAW`.

---

## Table of Contents

- [Address-Mapping & Notation Conventions](#address-mapping--notation-conventions)
- [1. Overview, Design Goals & Non-Goals](#1-overview-design-goals--non-goals)
- [2. Hardware & Firmware Architecture](#2-hardware--firmware-architecture)
- [3. Zero-Teardown Control Plane](#3-zero-teardown-control-plane)
- [4. Three-Tier Installer Architecture](#4-three-tier-installer-architecture)
- [5. Safety & Reversibility Proof](#5-safety--reversibility-proof)
- [6. Offline `raw2dng` Conversion Specification (Adobe DNG 1.4)](#6-offline-raw2dng-conversion-specification-adobe-dng-14)
- [7. Non-Destructive Hardware Validation Checklist & Roadmap](#7-non-destructive-hardware-validation-checklist--roadmap)
- [8. Consumer Distribution, Web App (PWA) & UX Architecture](#8-consumer-distribution-web-app-pwa--ux-architecture)
  - [8.1 Single-Core Architecture (`x5-core` -> Static WASM PWA + CLI)](#81-single-core-architecture-x5-core---static-wasm-pwa--cli)
  - [8.2 Browser APIs & v1 OS / Browser Support Matrix](#82-browser-apis--v1-os--browser-support-matrix)
  - [8.3 Windows Policy: Unsupported in v1 & Future v2 Architecture](#83-windows-policy-unsupported-in-v1--future-v2-architecture)
  - [8.4 Five-Step Non-Technical Guided Wizard & Offline `RAW -> DNG` PWA](#84-five-step-non-technical-guided-wizard--offline-raw---dng-pwa)
  - [8.5 Copyright, Privacy & Client-Side Security Boundaries](#85-copyright-privacy--client-side-security-boundaries)
  - [8.6 Always-Available Feedback Button & Issue-Filing Contract](#86-always-available-feedback-button--issue-filing-contract)
- [Appendix A. Reproducible Clean-Room Verification Against Official `Ver.2.00`](#appendix-a-reproducible-clean-room-verification-against-official-ver200)

---

## Address-Mapping & Notation Conventions

All addresses, instruction words, and structure offsets in this specification refer strictly to the official Fujifilm `X-HF1` `Ver.2.00` image identified above (`SHA-256: 3c1c6629...df755d68`). Every multi-byte integer and ARM32 instruction word is **little-endian** unless stated otherwise (DNG/TIFF opcode streams in §6 use big-endian fields where required by the Adobe DNG 1.4 specification).

| Binary Component | Container Range in `FPUPDATE.DAT` | Size (Bytes) | Load Base VA | Address-to-File Formula | SHA-256 |
|---|---|---|---|---|---|
| `FPUPDATE.DAT` (signed OTA) | `0x00000000..0x09e1d66a` | `165,795,434` (`0x09e1d66a`) | n/a | `fw+offset` | `3c1c662957003e5bab4f2a8fcb184180d72a92dbdec4fbeea030dac0df755d68` |
| `SUNP BURN FILE` (truncated `.brn`) | `0x00000000..0x09e1d16a` | `165,794,154` (`0x09e1d16a`) | n/a | `fw+offset` | `8ccf347810832a1ea9c8785768a0a234c19de21081f987c7dfb04b6a37eca6bb` |
| Stage-1 `ISP` bootloader | `0x00000200..0x000a2c00` | `666,112` (`0x000a2a00`) | `0x40000000` | `fw_off = 0x00000200 + (VA - 0x40000000)` | `4bdcdb060c89dcaa18b77d9d7b5f1a4e337627137f0b7c8d9a79a9dcf4048976` |
| Linux `zImage` partition | `0x082a3d20..0x086c3d20` | `4,325,376` (`0x00420000`) | n/a | `fw_off = 0x082a3d20 + part_off` | `32a5cf3bee4de7a0f11341292adc23e774d92c5697f875f591588b82462c86b9` |
| Linux SquashFS 4.0 (`hsqs`, gzip) | `0x086c3d20..0x08fe3d20` | `9,568,256` (`0x00920000`) | n/a | `fw_off = 0x086c3d20 + part_off` | `c912090d708550290b2e26e8deda54579fd02ec2e60eb7bc59b29c2af0ef2ba6` |
| `DRAM CODE` (ThreadX + `sp5k` + UI) | `0x08fe3d20..0x09e1c120` | `14,910,464` (`0x00e38400`) | `0x40000000` | `fw_off = 0x08fe3d20 + (VA - 0x40000000)` | `80350bd2bc37b4ce985742ff85a747f7c7ad1ed9be401534ba57ac3262f1d923` |
| `/etc/.bpub.pem` (in SquashFS) | rootfs file | `451` | n/a | PEM SubjectPublicKeyInfo (RSA-2048) | `515276866bceaaf6a225fd8b649e5d08323fe699245e235c76a4f19f6bcc9c22` |
| `/usr/sbin/AbilityWiFi` (in SquashFS) | rootfs file | `1,718,936` | `0x00010000` | `elf_off = VA - 0x00010000` (`.text`/`.rodata`; `- 0x00020000` `.data`) | `d9770f5c8142a539f5c9f7311f09f871c76696335b570883d008816117219dbf` |
| `/usr/bin/systemipcd` (in SquashFS) | rootfs file | `8,220` | `0x00010000` | `elf_off = VA - 0x00010000` (ARM32 `ET_EXEC`) | `87881f377a349c0a7b2ab41b3566b0dc052d7ffdb067d1ad02c66f7a1d728a82` |

To avoid ambiguity between Stage-1 `ISP` and `DRAM CODE` (both linked at `0x40000000`), Stage-1 addresses are prefixed `ISP VA` and always paired with `fw+0x000...`, while ThreadX/application addresses are written `VA` and paired with `fw+0x09...` (or `fw+0x08fe...`).

---

## 1. Overview, Design Goals & Non-Goals

### 1.1 Problem & Core Mechanism

The Fujifilm X half (`X-HF1`) ships as a JPEG-only compact camera: stock `Ver.2.00` firmware contains zero Fujifilm `.RAF` encoders, zero `FUJIFILMCCD-RAW` headers, zero Adobe `.DNG` encoders, zero `RAW+FINE`/`RAW_ONLY` settings, and zero in-camera playback `RAW CONVERSION` paths across all `14,910,464` bytes of `DRAM CODE` and `A:\RO_RES\TXT\ENG.txt`.

However, the X half is not a Fujifilm X-Processor / X-Trans platform. It is an Ability Enterprise (`KC36D10`) camera built on an **iCatchtek `SPCA6500` (`CA6500A`)** Cortex-A7 SoC with a vertically mounted **Sony `IMX283`** 1-inch Bayer CMOS sensor, and its stock iCatch `sp5k` capture middleware **already contains a complete, filename-matched DCF sidecar `.RAW` recorder**:

1. **Zero-teardown control plane (§3):** Placing a non-empty (`>= 1` byte) `EnableTest.txt` file on the SD card, booting with three external physical controls (`STILL/MOVIE = MOVIE`, `FLASH = ON`, hold `[PLAY]` -> `BootKey` mask `0x00300002`), and connecting a standard USB-C cable enters Ability's factory calibration (`Clbt`) mode and exposes USB interface `2aad:6500` (`SP5K_USB_MODE_APITEST`). An unauthenticated USB EP0 vendor control transfer (`bRequest = 0xC2`, `wIndex = 0x100D`) dispatches directly to both the ThreadX `cmd>` RTOS command monitor (`wValue = 0`) and Linux `uid=0` `root` shell execution (`wValue = 1`), with a standard UVC Extension Unit (`CS = 0x1C`) fallback. No disassembly, soldering, UART attach, or memory-corruption exploit is used.
2. **Stock sidecar `.RAW` capture (§2.5, §4):** Setting a single 32-bit configuration field — `snapCfg.saveRaw` (struct offset `+0xec`, toggled at runtime by `cmd> raw 1` via `sp5kStillCapCfgSet(0, 14, 1)` or defaulted on at boot by a single 4-byte instruction change in `snapCfgInit` at `VA 0x4012c31c`, `fw+0x0911003c`) — instructs the stock capture pipeline to force unpacked 16-bit Bayer DMA (`BAYER_16_BIT`) and invoke `storeSaveRawFile` (`VA 0x4016b344`) on every still capture. The camera writes `D:\DCIM\NNN_FUJI\DSCFxxxx.RAW` (and `DSCFxxxx.DAK` when Long Exposure NR captures a dark frame) directly alongside the untouched `D:\DCIM\NNN_FUJI\DSCFxxxx.JPG`, appending a self-describing 512-byte `{iCatCh}` trailer with exact CFA phase and dimensions.
3. **3-tier safety-first installation & full reversibility (§4, §5):**
   - **Tier 0 (RAM-only, 0 NAND writes):** Send `raw 1` over USB-C and shoot real sidecar `.RAW` files; power-cycling returns the camera to 100% stock state.
   - **Tier 1 (Mandatory read-only backup, 0 NAND writes):** Archive and hash-verify all 21 `SUNP BURN HDR 3` per-camera factory calibration and user files (`16` on `A:\RO_RES\*` + `5` on `B:\USER_RES\*`), `A:\RO_RES\COLDDATA.BIN`, live NAND `FW1` (`DRAM CODE`), and Linux `/dev/mtd*` partitions to SD and off-camera storage.
   - **Tier 2 (Persistent `DRAM CODE`-only patch, one-step stock Ver. 2.00 restore, pre-hardware):** Apply the unified `v2.0.0-x.5.2` `DRAM CODE`-only patch (`17` disjoint 4-byte-aligned hunks, `4,588` B span / `3,531` B differing inside 3 verified all-zero caves + 13 hook words; or `4` bytes for legacy diagnostic `P1`/`P2`) — preferably via **Path 2B** (a fresh cold-boot in-RAM patch of `VerifyOtaFw` at `VA 0x40583fc0..0x40583fc4` followed by an in-session `SET UP -> VERSION UP` invoking stock transactional `CardUpdate` at `VA 0x405efddc`), or via **Path 2A** (`cmd> rsvfww` single-slot `FW1` write at `VA 0x40300814`). Stage-1 `ISP`, `DRAMPAR3`, Linux kernel/rootfs, `/etc/.bpub.pem`, `VerifyOtaFw` in flash, and all 21 per-camera calibration files remain intact. Creating `D:\XHALF.OFF` disables all hooks without re-flashing; restoring 100% factory firmware is a single normal `[PLAY] + Power` update with the unmodified official `FPUPDATE.DAT` (statically verified pre-hardware); mid-write power loss automatically enters Stage-1 `ISP`'s unsigned `D:\firmware.brn` SD recovery (statically verified pre-hardware).
4. **Offline `raw2dng` converter (§6):** Converts `DSCFxxxx.RAW` (+ optional `DSCFxxxx.DAK`) + paired `DSCFxxxx.JPG` EXIF + backed-up per-camera `A:\RO_RES\IQ\LSCIQ.BIN` shading tables (and optional `LENIQ.BIN` rectilinear/CA warp metadata) into standards-compliant Adobe DNG 1.4 files that open natively in Lightroom, Adobe Camera Raw, Capture One, darktable, and RawTherapee.

### 1.2 Design Goals

1. **Zero hardware modification:** Operate strictly through a standard SD card, external physical switches/buttons, and a USB-C data cable.
2. **Minimal `DRAM CODE`-only diff & strict partition fences:** Zero bytes modified for Tier 0; `17` disjoint hunks (`4,588` B span / `3,531` B differing) strictly inside `DRAM CODE` for unified `v2.0.0-x.5.2` (`4` bytes for legacy diagnostic `P1`/`P2`). Never modify Stage-1 `ISP`, DDR training data, Linux rootfs, `RES A/B`, `HDR3`, or the RSA-2048 OTA verification chain in flash.
3. **Zero JPEG/UI regression:** Leave stock Fujifilm JPEG encoding, Film Simulations, Grain Effect, EXIF, Film Camera Roll mode, XApp pairing, and Instax printing untouched.
4. **Provable safety & one-step reversibility:** Enforce deterministic pre-flight gates in software, preserve every per-unit factory calibration file in two independent ways (off-camera Tier-1 backup + in-updater `HDR3` `?:/IBACKUP`), preserve one-step official `FPUPDATE.DAT` restore without host tools, and preserve zero-teardown `D:\firmware.brn` SD unbrick recovery across every single-fault scenario.
5. **Open, vendor-neutral output:** Emit standard Adobe DNG 1.4 files with documented color, black/white-level, shading (`OpcodeList2` `GainMap`), and optional geometric distortion (`OpcodeList3` `WarpRectilinear`) metadata — no proprietary raw editor lock-in.

### 1.3 Non-Goals

- **No in-camera `.DNG` or Fujifilm `.RAF` encoding in v1:** Writing a minimal container wrapper stays on desk (not injected into ThreadX), and Fujifilm X RAW Studio requires a tethered X-Processor body and refuses `X-HF1` regardless.
- **No in-camera playback `RAW CONVERSION` or custom OSD/menu modifications in v1:** Avoids binary-size expansion, code-cave allocation, and `RES A` UI asset repacking.
- **No modification of Stage-1 `ISP`, `/etc/.bpub.pem`, or persistent `VerifyOtaFw`:** Stock cryptographic verification of user-initiated firmware updates remains active on flash at all times.
- **No memory-corruption or wireless exploits:** Although `/usr/sbin/AbilityWiFi` contains exploitable PTP-IP overflows on TCP port `55740` (§3.5), `x.5` never uses them; deterministic USB-C `Clbt` transport is strictly safer and more reliable.
- **No redistribution of proprietary firmware or calibration data:** The repository never stores `FPUPDATE.DAT`, extracted partitions, or copyrighted assets.
- **No automatic support for firmware versions other than `Ver.2.00` (`v2.0x00.0x06`):** Any image failing exact `SHA-256` verification is hard-rejected until explicitly audited and added to the version manifest.

### 1.4 Safety & Trust Model

`x.5` is designed for camera owners intentionally enabling sidecar `.RAW` on their own hardware:

- **In scope (defended against):** Corrupt/wrong-version firmware files, host/SD bit flips, bad checksums, missing or incomplete calibration backups, sudden battery depletion or power loss during flash, USB cable disconnect mid-command, accidental re-execution of any installer step, and physical slide-switch polarity mismatch.
- **Out of scope:** Protecting against an untrusted attacker with physical possession of both the camera and SD card, or surviving simultaneous physical destruction of the internal NAND Stage-1 `ISP` partition (which `x.5` never writes; recovering a physically damaged NAND `ISP` block would require iCatch `SPCA6500` MaskROM USB ISP).
- **Security hygiene note:** While `COLDDATA[0x6a]` `USB MODE` is toggled for normal-mode `APITEST` convenience (§3.3.3), plugging into an untrusted USB host exposes unauthenticated `bRequest = 0xC2` execution. The Tier-2 installer MUST restore `COLDDATA[0x6a]` to its stock value (`low nibble == 8`) once persistent patching completes, and Tier-0 users SHOULD delete `D:\EnableTest.txt` and keep stock `USB MODE` when connecting to untrusted hosts.

---

## 2. Hardware & Firmware Architecture

### 2.1 SoC, Asymmetric DualOS & Sensor Platform

| Subsystem | Verified `Ver.2.00` Binary Ground Truth |
|---|---|
| **SoC** | **iCatchtek (formerly Sunplus) `SPCA6500` (`CA6500A`)** — dual-core ARMv7-A Cortex-A7 (`spca6500_init_early`, `spca6500_init_smp`, `icatchtek-uart`, `icatchtek_platform_poweroff` in `vmlinux`), marketed by iCatchtek as the V39M family. Zero shared silicon, firmware, or file formats with Fujifilm X-Processor or X-Trans cameras. |
| **ODM & board ID** | **Ability Enterprise Co., Ltd.** — project `KC36D10`, hardware `HW_KC36D10_B0`, build string `FFSD_BRN:KC36D10 v2.0x00.0x06@HW_KC36D10_B0` (`VA 0x40000984`, `fw+0x08fe46a4`), camera ID `FUJIFILM DIGITAL CAMERA FINEPIX X-HF1` (`VA 0x40b929b8`, `fw+0x09b766d8`). |
| **Primary OS (camera core)** | **Express Logic ThreadX `G5.7.5.2`** (`Copyright (c) 1996-2015 Express Logic Inc. * ThreadX Cortex-A7/GNU Version G5.7.5.2 SN: 4142-271-1301 *` @ `VA 0x40d5dc5c`, `fw+0x09d4197c`) + iCatch `sp5k` ISP/capture/USB/VFS middleware + Ability/Fujifilm UI (`DRAM CODE`, loaded 1:1 at `VA 0x40000000`). MMU maps all DRAM with 1 MiB sections `PA \| 0x15406` (`VA 0x40001268..0x40001274`, `fw+0x08fe4f88..0x08fe4f94`: `AP=0b001` PL1 RW, `XN=0` executable, Outer/Inner Write-Back Write-Allocate cacheable). |
| **Companion OS (connectivity core)** | **Linux `3.18.11`** (`gcc 4.8.3 OpenWrt/Linaro, #638 PREEMPT Fri Aug 14 10:47:30 CST 2026`) + gzip SquashFS 4.0 rootfs. Booted on demand (e.g., Wi-Fi/BLE/XApp/Instax/OTA verification, or `cmd> wifi linux 1` @ `VA 0x406180f4`). Communicates with ThreadX via DualOS `cpucomm` IPC and shared AMP filesystem client `/usr/sbin/ampmount`. |
| **Storage topology** | Internal **NAND flash** (`HDR1` `storageType = 5` @ `fw+0x000a2c20`, boot-media strap `(*(u16*)0x10000058) & 0xe0 == 0x40`, single-slot `FW1` with `FW2_offset == 0` @ `fw+0x02c`). ThreadX VFS drives: `A:` (read-only/calibration FAT16 `RO_RES`), `B:` (writable FAT16 `USER_RES`), `D:` (removable SD/SDHC/SDXC card), `H:` (internal OTA/temp staging volume). Linux AMP mounts in `/etc/preinit`: `/media/diskc` (`C:`), `/media/diskb` (`B:`), `/media/diskh` (`H:`); `/media/diskd` (`D:`) is commented out and mounted on demand. |
| **Image sensor & lens** | **Sony `IMX283`** 1-inch (13.2 × 8.8 mm) stacked BSI Bayer MIPI CMOS (`$unp_tg_sonyimx283_mipi-00.01.40` @ `VA 0x40af67dc`, `fw+0x09ada4fc`; `$unp_afe_sonyimx283_mipi-00.00.07` @ `VA 0x40af6867`, `fw+0x09ada587`; full 3:2 native timing `5472 × 3648` @ `VA 0x40af48a0`). Mounted vertically behind the fixed Fujinon 10.8 mm f/2.8 (32 mm equiv.) lens; normal 3:4 still readout is `4864 × 3648` landscape sensor coordinates rotated 90° to **`3648 × 4864`** (`17,743,872` px, 17.74 MP). |
| **Optical calibration** | Plaintext `FIF1` archives in `A:\RO_RES\IQ\`: `LSCIQ.BIN` (`615,744` B, 16 × `38,464`-B `80×60×4` per-channel lens-shading grids; preserved per camera by `HDR3[14]`), `BOOTLSC.BIN` (per-camera boot LSC; preserved by `HDR3[15]`), and `LENIQ.BIN` (`104,768` B, 12 subfiles: `CA1..3.BIN`, `CFC1.BIN`, `LDC1..3.BIN`, `LDCW1..3.BIN`, `LSCIQ2..3.BIN`). |

```text
+-----------------------------------------------------------------------------------+
|                        iCatchtek SPCA6500 (CA6500A / V39M)                        |
|                                                                                   |
|  +-------------------------------------+    DualOS     +-----------------------+  |
|  | Core 0: ThreadX G5.7.5.2 (DRAM CODE)|  cpucomm IPC  | Core 1: Linux 3.18.11 |  |
|  | VA 0x40000000 (14,910,464 B, RWX)   |<------------->| zImage + SquashFS 4.0 |  |
|  |  - sp5k ISP/CDSP + Sony IMX283 MIPI |   & ampmount  |  - /usr/bin/systemipcd|  |
|  |  - snapCfg.saveRaw -> storeSaveRaw  |               |  - /usr/sbin/Ability  |  |
|  |  - Fujifilm X-HF1 UI + JPEG/FilmSim |               |    WiFi (AP, PTP-IP,  |  |
|  |  - Clbt + USB EP0 0xC2 + cmdParse   |               |    RSA-2048 OTA check)|  |
|  |  - CardUpdate (0x405efddc) + rsvfww |               |  - /etc/.bpub.pem     |  |
|  +------------------+------------------+               +-----------+-----------+  |
|                     |                                              |              |
+---------------------|----------------------------------------------|--------------+
                      v                                              v
   +-------------------------------------+        +---------------------------------+
   | Internal NAND (storageType = 5)     |        | External Interfaces (0 teardown)|
   |  - Stage-1 ISP (UNTOUCHED by x.5)   |        |  - SD Card D:\ (EnableTest.txt, |
   |  - DRAMPAR3 / HDR1 (UNTOUCHED)      |        |    DCIM\NNN_FUJI\DSCFxxxx.{JPG, |
   |  - FW1: DRAM CODE (single-slot;     |        |    RAW,DAK}, BACKUP\, FPUPDATE) |
   |         4-byte Tier-2 edit only)    |        |  - USB-C (2aad:6500 APITEST EP0 |
   |  - RES A (A:\RO_RES) + 16 HDR3 cal  |        |    0xC2/0xC0; UVC CS=0x1C)      |
   |  - RES B (B:\USER_RES) + 5 HDR3 usr |        |  - Switches: STILL/MOVIE, FLASH |
   |  - firstburn (zImage + SquashFS)    |        |    + [PLAY] + POWER             |
   +-------------------------------------+        +---------------------------------+
```

### 2.2 `FPUPDATE.DAT` & `SUNP BURN FILE` Container Layout

`FPUPDATE.DAT` (`165,795,434` B, whole-file entropy `6.86` bits/byte) is a completely **unencrypted** iCatch `SUNP BURN FILE` (`.brn`, `0x00000000..0x09e1d16a`, `165,794,154` B) followed by a `256`-byte RSASSA-PKCS1-v1_5-SHA256 signature and a `1,024`-byte Ability IAB OTA footer (`1,280` trailing bytes total).

#### Master Header (`0x00000000..0x00000200`, 512 bytes)

Only twelve 32-bit words in the 512-byte master header are non-zero:

| Header Offset | Value (`u32` LE / ASCII) | Field Meaning |
|---|---|---|
| `0x000..0x00f` | `"SUNP BURN FILE\0\0"` (`53 55 4e 50 20 42 55 52 4e 20 46 49 4c 45 00 00`) | 16-byte magic checked by `CardUpdate` and Stage-1 `ISP` |
| `0x010` | `0x09e1d16a` (`165,794,154`) | `total_brn_size` — exact byte length of the `SUNP BURN FILE` (note `0x09e1d16a % 4 == 2`; trailing 2 bytes at `0x09e1d168..0x09e1d169` are `ff ff`) |
| `0x014` | `0x000a2c00` | Offset of `SUNP BURN HDR 1` (immediately follows Stage-1 `ISP`) |
| `0x018` | `0x000a3c00` | Offset of `SUNP BURN HDR 2` (FAT16 partition descriptors) |
| `0x01c` | `0x08fe3d20` | `FW1_offset` — offset of `DRAM CODE` (`FW1` / `fw[0]`) |
| `0x020` | `0x082a3d20` | `firstburn_offset` — offset of Linux `zImage` + SquashFS (`rawC`) |
| `0x024` | `0x09e1c120` | Offset of `SUNP BURN HDR 3` (21 preserved per-camera files) |
| `0x028` | `0x09e1ca70` | Offset of `DRAMPAR3` (DDR/DRAM parameter block, `1,786` B) |
| `0x02c` | `0x00000000` | `FW2_offset` — **zero** (no secondary `FW2` image on `X-HF1`) |
| `0x030..0x1f8` | `0x00000000` (all zero) | Reserved / `bootparam` fields (including card-ISP GPIO bytes) |
| `0x1fc` | `0x03b263c0` | `brn_checksum` — balancing `u32` so 32-bit word sum over `[0..total_brn_size)` equals `0x00000000` (§4.4) |

#### Complete Partition Map

| Start (`fw+`) | End (`fw+`) | Size (Bytes) | Section | Format & Role | Modified by `x.5`? |
|---|---|---|---|---|---|
| `0x00000000` | `0x00000200` | `512` (`0x200`) | Master Header | `SUNP BURN FILE` offset table + `brn_checksum` @ `0x1fc` | Path 2B: `0x1fc` only; Path 2A: n/a |
| `0x00000200` | `0x000a2c00` | `666,112` (`0x0a2a00`) | Stage-1 `ISP` | Raw ARM32 LE bootloader (`ISP VA 0x40000000`, entry word `0xea0000ce`); includes unsigned `D:\firmware.brn` unbrick burner | **Never** (neither Path 2B nor Path 2A writes `ISP`) |
| `0x000a2c00` | `0x000a3c00` | `4,096` (`0x1000`) | `SUNP BURN HDR 1` | Flash geometry (`u32 @ +0x20 = 5`, NAND) | **Never** |
| `0x000a3c00` | `0x000a3d20` | `288` (`0x120`) | `SUNP BURN HDR 2` | `0x20`-B header (`"SUNP BURN HDR 2\0"`, `count = 2`) + 2 × `0x80`-B XOR-`0x7a` records: `060916:build<sign>a?` (`+0x70 = 0x000a3d20`, `+0x74 = 0x07800000`) and `060916:build<sign>b?` (`+0x70 = 0x078a3d20`, `+0x74 = 0x00a00000`) | **Never** |
| `0x000a3d20` | `0x078a3d20` | `125,829,120` (`0x7800000`) | `RES A` (`A:`) | Plaintext FAT16 (`OEM "ICATCH  "`, 120.0 MiB): `A:\RO_RES\{IQ,TXT,ICON,PNG,JPG,FONT,DISP,WAV,...}` | **Never** (16 per-unit files preserved by `HDR3`) |
| `0x078a3d20` | `0x082a3d20` | `10,485,760` (`0x0a00000`) | `RES B` (`B:`) | Plaintext FAT16 (`OEM "ICATCH  "`, 10.0 MiB): `B:\USER_RES\` | **Never** (5 user files preserved by `HDR3`) |
| `0x082a3d20` | `0x08fe3d20` | `13,893,632` (`0x0d40000`) | `firstburn` (`rawC`) | Linux ARM `zImage` (`0x082a3d20..0x086c3d20`, `4,325,376` B; gzip @ `0x082c6eb3` -> `3,486,368`-B `vmlinux`) + gzip SquashFS 4.0 (`0x086c3d20..0x08fe3d20`, `9,568,256` B, magic `hsqs`) | **Never** |
| `0x08fe3d20` | `0x09e1c120` | `14,910,464` (`0x0e38400`) | `DRAM CODE` (`FW1`) | Plaintext ARM32 LE main image (`VA 0x40000000`): ThreadX + `sp5k` + Ability/Fujifilm X-HF1 app | **Tier 2 only: `v2.0.0-x.5.2` 17 hunks (`4,588` B span / `3,531` B differing; legacy `P1`/`P2` 4 B)** (+ optional 1-B `.07` bump) |
| `0x09e1c120` | `0x09e1ca70` | `2,384` (`0x0950`) | `SUNP BURN HDR 3` | `0x20`-B header (`"SUNP BURN HDR 3\0"`, `u32 count = 0x15` = 21) + 21 × `0x70`-B preserved file paths (§2.3) | **Never** |
| `0x09e1ca70` | `0x09e1d16a` | `1,786` (`0x06fa`) | `DRAMPAR3` | Magic `"DRAMPAR3"`, DDR controller initialization parameters | **Never** |
| `0x09e1d16a` | `0x09e1d26a` | `256` (`0x0100`) | RSA Signature | RSASSA-PKCS1-v1_5-SHA256 signature (`b5 91 b2 cd 89 4c 1b bf ...`) | Stripped in Path 2B `.brn` |
| `0x09e1d26a` | `0x09e1d66a` | `1,024` (`0x0400`) | IAB OTA Footer | 32-B descending magic `20 1f 1e ... 02 01`, schema `"0.001.000"` @ `+0x20`, `brn_len = 0x09e1d16a` @ `+0x34`/`+0x50`, `sig_len = 0x100` @ `+0x54` | Stripped in Path 2B `.brn` |

### 2.3 Per-Camera Preserved Files (`SUNP BURN HDR 3` + `COLDDATA.BIN`)

`SUNP BURN HDR 3` (`fw+0x09e1c120..0x09e1ca70`) contains a 32-byte header (`"SUNP BURN HDR 3\0"` at `+0x00`, `u32 count = 21` (`0x15`) at `+0x10`, 12 zero bytes at `+0x14..0x1f`) followed by `21` fixed-width `112`-byte (`0x70`) NUL-padded ASCII VFS paths (`16` on `A:\RO_RES\` and `5` on `B:\USER_RES\`). During any `CardUpdate` flash, the updater copies every existing file in this list to `?:/IBACKUP` (`VA 0x405f0034`) with read-back verification before rewriting `RES A`/`RES B`, and restores and verifies all 21 files afterward (`VA 0x405f1690..0x405f1794`).

| Index | `FPUPDATE.DAT` Offset | Verbatim VFS Path | Volume | Purpose |
|---|---|---|---|---|
| `00` | `fw+0x09e1c140` | `A:\RO_RES\COLD.BIN` | `A:` | Per-unit factory cold calibration `FIF1` archive (`1,216`-B 3-member template @ `fw+0x0015bf20`: `CLBTAF.BIN` `64` B @ `+0x40`, `COLDDATA.BIN` `1,024` B @ `+0x80`, `COLDDATF.BIN` `1` B @ `+0x480`) |
| `01` | `fw+0x09e1c1b0` | `A:\RO_RES\DEFTPXL0.BIN` | `A:` | Factory defect-pixel map bank 0 (3,800-B template) |
| `02` | `fw+0x09e1c220` | `A:\RO_RES\DEFTPXL1.BIN` | `A:` | Factory defect-pixel map bank 1 (153,600-B template) |
| `03` | `fw+0x09e1c290` | `A:\RO_RES\BPCAP.BIN` | `A:` | Still-capture bad-pixel map |
| `04` | `fw+0x09e1c300` | `A:\RO_RES\BPVIDEO0.BIN` | `A:` | Video bad-pixel map mode 0 |
| `05` | `fw+0x09e1c370` | `A:\RO_RES\BPVIDEO1.BIN` | `A:` | Video bad-pixel map mode 1 |
| `06` | `fw+0x09e1c3e0` | `A:\RO_RES\BPVIDEO2.BIN` | `A:` | Video bad-pixel map mode 2 |
| `07` | `fw+0x09e1c450` | `A:\RO_RES\BPVIDEO3.BIN` | `A:` | Video bad-pixel map mode 3 |
| `08` | `fw+0x09e1c4c0` | `A:\RO_RES\BPVIDEO4.BIN` | `A:` | Video bad-pixel map mode 4 |
| `09` | `fw+0x09e1c530` | `A:\RO_RES\VIDEOPIX0.BIN` | `A:` | Video pixel compensation table 0 |
| `10` | `fw+0x09e1c5a0` | `A:\RO_RES\VIDEOPIX1.BIN` | `A:` | Video pixel compensation table 1 |
| `11` | `fw+0x09e1c610` | `A:\RO_RES\VIDEOPIX2.BIN` | `A:` | Video pixel compensation table 2 |
| `12` | `fw+0x09e1c680` | `A:\RO_RES\VIDEOPIX3.BIN` | `A:` | Video pixel compensation table 3 |
| `13` | `fw+0x09e1c6f0` | `A:\RO_RES\VIDEOPIX4.BIN` | `A:` | Video pixel compensation table 4 |
| `14` | `fw+0x09e1c760` | `A:\RO_RES\IQ\LSCIQ.BIN` | `A:` | Per-camera `FIF1` lens-shading calibration (`615,744` B; §6.3) |
| `15` | `fw+0x09e1c7d0` | `A:\RO_RES\IQ\BOOTLSC.BIN` | `A:` | Per-camera boot lens-shading table (created on-unit; absent from stock `RES A` template) |
| `16` | `fw+0x09e1c840` | `B:\USER_RES\UIBTGPS.BIN` | `B:` | BLE / smartphone GPS pairing state |
| `17` | `fw+0x09e1c8b0` | `B:\USER_RES\UIBTRES.BIN` | `B:` | Bluetooth pairing / Instax & XApp state |
| `18` | `fw+0x09e1c920` | `B:\USER_RES\UIDATA.BIN` | `B:` | User menu settings, frame counter, Film Roll state |
| `19` | `fw+0x09e1c990` | `B:\USER_RES\LOG_DSC0.BIN` | `B:` | Camera diagnostic event log |
| `20` | `fw+0x09e1ca00` | `B:\USER_RES\LOG_FMT0.BIN` | `B:` | Storage format history log |

`COLDDATA.BIN` (`1,024` B, holding factory/retail mode byte `+0x0a` and USB mode halfword `+0x6a`; pre-calibration template defaults `[0x0a] = 0x00`, `u16[0x6a] = 0x0014`, transitioned at factory ship-out to `[0x0a] != 0` and `(u16[0x6a] & 0x0f) == 8`) is stored inside `HDR3[00]` **`A:\RO_RES\COLD.BIN`** (`FIF1` offset `+0x80`), opened via `VA 0x40125d94 -> 0x4015ba48` (`0x4015b5f8` `hUIFif`) and saved with `FIF1` checksum recomputation at `VA 0x40125e4c..0x40125edc` (`0x4015b928`), so `CardUpdate` preserves it automatically via `HDR3[00]` (a standalone `A:\RO_RES\COLDDATA.BIN` VFS path also exists in `.rodata` @ `VA 0x40b000b5`, alongside `A:\RO_RES\BADPIX.BIN`). Tier 1 (§4.2) backs up all 21 `HDR3` paths (with `A:\RO_RES\COLD.BIN` mandatory), `A:\RO_RES\IQ\LENIQ.BIN`, and copy-if-present standalone `A:\RO_RES\COLDDATA.BIN` and `A:\RO_RES\BADPIX.BIN` (restoring any standalone VFS override from the Tier-1 backup if present; `BOOTLSC.BIN` or individual `B:\USER_RES\LOG_*.BIN` files may legitimately be absent on a given unit, so the backup manifest records exact presence, byte size, and SHA-256 for every path).

### 2.4 Stock Firmware-Update & RSA-2048 Signature Architecture

Stock `DRAM CODE` exposes exactly **three** firmware-update entry points, all calling `VerifyOtaFw` (`VA 0x40583fc0`, `fw+0x09567ce0`):

1. **`[PLAY] + Power` boot updater** (`VA 0x405ae068`, `fw+0x09591d88`): copies `D:\FPUPDATE.DAT` -> `H:\FW_TEMP.DAT`, calls `VerifyOtaFw`, and invokes `DoFwBurn` (`VA 0x405aedac` -> `VA 0x405aee14`) -> `sp5kDscFirmwareUpdate` (`VA 0x405ade18`). Enforces **no firmware version floor** (`VA 0x405ae054..0x405ae2ec`), allowing same-version reflashes and downgrades to any Fujifilm-signed `FPUPDATE.DAT`.
2. **`SET UP -> VERSION UP` in-menu updater** (`SetupMenuVersionUpHandler` `VA 0x40498e48..0x40498ed4`, call @ `VA 0x40498ea8`): checks USB-unplugged state (`VA 0x40486310`), copies `D:\FPUPDATE.DAT` -> `H:\FW_TEMP.DAT` (`VA 0x40498e8c..0x40498e98`), calls `VerifyOtaFw` (`VA 0x40498ea8`), runs `SetupMenuVersionUpCheck` (`VA 0x40498ed0 -> 0x40485f08`, version gate `VA 0x40486204..0x4048622c` requiring target `FFSD_BRN` version tuple `> (2, 0, 6)`), and invokes `Setup_FwUpgradeProcess` (`VA 0x40485e70`) -> `sp5kDscFirmwareUpdate` (`VA 0x405ade18`) **within the same running ThreadX session** (no intermediate reboot).
3. **XApp Wi-Fi OTA updater** (`VA 0x40486b24`, `fw+0x0946a844`): verifies `H:\FPUPDATE.DAT` transferred over PTP-IP via `VerifyOtaFw`.

`VerifyOtaFw` delegates over DualOS IPC to `/usr/sbin/AbilityWiFi` (`HceWiFi_OTA_FW_SignatureVerify_Start` @ ELF VA `0x07637c` -> `OTA_FW_SignatureVerifyThreadEntry` @ `0x0761c0` -> `iab_check_ota_file` @ `0x075bac`):

- `iab_get_ota_header_from_ota_file` (`0x074dc8`) validates the 32-byte footer magic `20 1f ... 01`.
- `iab_check_version` (`0x074f7c`) parses `%u.%u.%u` with zero anti-rollback enforcement.
- `iab_generate_signature_check_data` (`0x075008`) computes `SHA-256(file[0 : 0x09e1d16a] || file[0x09e1d26a : 0x09e1d66a])` (excluding the 256-byte signature slice).
- `iab_signature_verify` (`0x075540`) calls OpenSSL `RSA_verify(NID_sha256, ...)` (`0x0757f4`) against `/etc/.bpub.pem` (2048-bit RSA public key) and requires return value `== 1`. (Verified directly against `Ver.2.00` `FPUPDATE.DAT`: `openssl pkeyutl -verify` succeeds.)
- `iab_truncate_file` (`0x0759bc`, `bl truncate` @ `0x075a24`) strips the 1,280-byte signature + IAB footer in place, reducing the file to the `0x09e1d16a`-byte raw `SUNP BURN FILE`, closes the descriptor, and returns `0` to ThreadX.

**Architectural separation of verification and burning:** Neither `sp5kDscFirmwareUpdate` (`VA 0x405ade18`, `fw+0x09591b38`) -> `CardUpdate` (`VA 0x405f9b04 -> 0x405f9794 -> 0x405efddc`, `iCatch Card ISP Version [6500.0001]`), nor `cmd> rsvfww` (`VA 0x40300814`, `fw+0x092e4534`), nor Stage-1 `ISP`'s `cardUpdate` (`ISP VA 0x4000fc70`, `fw+0x0000fe70`) contains any RSA or cryptographic signature check. `CardUpdate` and Stage-1 `ISP` validate only the `"SUNP BURN FILE"` magic, storage type (`5` = `Nand` @ `VA 0x405eff50..0x405eff94`), and the unkeyed 32-bit additive-zero word checksum (`brn_checksum` at `fw+0x1fc`). Similarly, the `SPCA6500` boot chain loads Stage-1 `ISP` and `DRAM CODE` (`FW1`) without SoC eFuse/TrustZone code-signing enforcement (checking only `FW1`'s 16-bit header `checksum1`).

### 2.5 Built-In iCatch Sidecar `.RAW` Pipeline & `{iCatCh}` File Format

#### `snapCfg` Configuration & Exhaustive Access Audit

The `sp5k` still-capture subsystem maintains four 680-byte (`0x2a8`) per-sensor configuration structures in `.bss`, accessed via `snapCfgUserGet(id)` (`VA 0x4012c7c8`, pointer table @ `VA 0x40b02154`: slot 0 `0x40e817f4`, slots 1..3 `0x40e81a9c`, `0x40e81d44`, `0x40e81fec`) and `snapCfgActiveGet(id)` (`VA 0x4012c7d8`, pointer table @ `VA 0x40b02164`: slot 0 `0x40e82298`, slots 1..3 `0x40e82540`, `0x40e827e8`, `0x40e82a90`). At boot (`snapCfgInit`, `VA 0x4012c238..0x4012c4f0`) and at capture latch (`VA 0x4015f364`, `VA 0x401609d8`), `snapCfgUser[id]` is copied into `snapCfgActive[id]` via 680-byte `memcpy` (`VA 0x40008b8c`).

An exhaustive scan across all `101` callers of `snapCfgUserGet` and all `143` callers of `snapCfgActiveGet` in `DRAM CODE` shows that `u32 saveRaw` at struct offset **`+0xec`** (slot 0 user `0x40e818e0`, slot 0 active `0x40e82384`) has exactly **two writers** and **four readers** in the entire firmware:

| Role | Function & Address (`fw+` offset) | Instruction(s) | Exact Semantics |
|---|---|---|---|
| **Writer 1 (boot init)** | `snapCfgInit` `VA 0x4012c31c` (`fw+0x0911003c`) | `e58130ec` (`str r3, [r1, #0xec]`, `r3 = 0` set @ `0x4012c2ec`) | Initializes `snapCfgUser[0..3].saveRaw = 0`, then copies to `snapCfgActive[0..3]` @ `0x4012c488`. |
| **Writer 2 (runtime API)** | `snapSaveRawSet` `VA 0x40195418..0x40195428` (`fw+0x09179138`), store @ `0x40195424` | `e58040ec` (`str r4, [r0, #0xec]`) | Reached from `sp5kStillCapCfgSet(id, 14, val)` (`VA 0x40185854` -> `0x401ad6c4` -> `0x40195418`; only 4 callers: `cmd> raw` @ `0x406769bc`, `cmd> rcaraw` @ `0x4031a99c`, factory `DPCCalib` @ `0x40520e18`/`0x4052134c`) and `sp5kCalibrationCfgSet` (`0x4060a928`/`0x4060a944`). Zero normal retail UI/shooting paths clear `+0xec`. |
| **Reader 1 (format force)** | `snapRawFormatGet` `VA 0x4015ee20..0x4015ee3c` (`fw+0x09142b40`), load @ `0x4015ee2c` | `ldr r3,[r0,#0x1f0]; ldr r0,[r0,#0xec]; cmp r0,#0; moveq r0,r3; movne r0,#4` | Called at `32` CDSP allocation, stride, and callback sites (including right after `rawFmt` updates at `0x401649e8..0x401649f4`). When `saveRaw != 0`, overrides `rawFmt` (`+0x1f0`) and forces format **`4` = `BAYER_16_BIT`** (enum strings @ `VA 0x40b02490`: `BAYER_8_BIT`, `BAYER_10_BIT`, `BAYER_12_BIT`, `BAYER_16_BIT`) so the CDSP buffer is unpacked 16-bit LE. |
| **Reader 2 (main `.RAW`)** | `cdspSnapRawCbProcess` `VA 0x40193ff8`, hook `0x40194ffc..0x40195018` (`fw+0x09178d1c..0x09178d38`) | `ldr r3,[r5,#0xec]; cmp r3,#0; beq 0x4019501c; ... mov r3,#0; bl 0x4016b344` | Main still-exposure sidecar save: when `saveRaw != 0`, calls `storeSaveRawFile(rawVa, rawW, rawH, isDark=0)` prior to downstream YUV/Film-Sim/JPEG encoding -> writes `D:\DCIM\NNN_FUJI\DSCFxxxx.RAW`. |
| **Reader 3 (dark `.DAK`)** | Dark-frame subtraction path `VA 0x401618b4..0x401618d8` (`fw+0x091455d4..0x091455f8`) | `ldr r2,[r0,#0xec]; cmp r2,#0; beq 0x401618dc; ... bl 0x4016b344` | Reached when Long Exposure NR dark subtraction is active (`r3 = 1`): when `saveRaw != 0`, extracts CDSP DMA VA `((*(u32*)0x10007180) << 1) \| 0x40000000` and calls `storeSaveRawFile(rawVa, rawW, rawH, isDark=1)` -> writes `D:\DCIM\NNN_FUJI\DSCFxxxx.DAK`. |
| **Reader 4 (calib save/restore)** | `sp5kCalibrationCfgSet` `VA 0x4060a918` (`fw+0x095ee638`) | `ldr r5, [r0, #0xec]` | Saves prior `saveRaw` `u32` in `r5` and restores it verbatim on exit. |

*(Contrast with factory `Clbt_SaveCapRaw` @ `VA 0x40521614`, `fw+0x09505334`: that calibration-only helper writes trailerless buffers to `D:\DCIM\RAW_V_%d.RAW` without a paired DCF JPEG or `{iCatCh}` footer. And contrast with `ViewCB_RawData` @ `VA 0x4049f0d0`, `fw+0x09482df0`, which receives the same linear Bayer frame in application space but would require injected code to save a file. Stock `storeSaveRawFile` requires zero new code and gives exact 1:1 `DSCFxxxx.RAW` <-> `DSCFxxxx.JPG` pairing.)*

#### `DSCFxxxx.RAW` / `DSCFxxxx.DAK` Binary Layout

`storeSaveRawFile(rawVa, rawW, rawH, isDark)` (`VA 0x4016b344..0x4016b538`, `fw+0x0914f064..0x0914f258`) fetches the active DCF JPEG pathname (`bl 0x4019ebd0`, e.g., `D:\DCIM\100_FUJI\DSCF0001.JPG`), replaces its 3-character extension with `RAW` (`isDark == 0`) or `DAK` (`isDark != 0`, `VA 0x4016b484..0x4016b4fc`), queries the effective Bayer first-pixel phase (`bl 0x4017f3fc` at `VA 0x4016b51c`, accounting for sensor mirror/flip and crop parity at `VA 0x4017f480..0x4017f49c`), and calls `cdspWriteRawFile` (`VA 0x401a2384`, `fw+0x091860a4`, serialized by `semaIcatImgFile`) -> `icatImgFileWrite` (`VA 0x401a21d4`, `fw+0x09185ef4`).

Each output file consists of two contiguous regions (zero header, zero compression):

```text
Offset 0x00000000 .. P-1        : Unpacked 16-bit LE linear Bayer pixels
                                  even_w = (rawW + 1) & ~1          (VA 0x401a23cc..0x401a23d0)
                                  P      = even_w * rawH * 2 bytes  (VA 0x401a23d4..0x401a23d8)
Offset P          .. P + 0x1ff  : 512-byte {iCatCh} trailer         (VA 0x401a2274..0x401a2280,
                                                                     template @ VA 0x40d73f60)
Total file size                 : P + 512 bytes
  - 3:4 still crop (4864 x 3648): P = 35,487,744 B (33.84 MiB) -> total = 35,488,256 B
  - 3:2 full array (5472 x 3648): P = 39,923,712 B (38.07 MiB) -> total = 39,924,224 B
```

At UHS-I SD write speeds (~45–80 MB/s), each sidecar adds ~0.45–0.85 s of card I/O per still exposure.

#### 512-Byte `{iCatCh}` Trailer Schema (`file[EOF - 512 : EOF]`)

| Trailer Offset | Type | Value Written (`VA 0x401a2204..0x401a225c`) | Meaning |
|---|---|---|---|
| `+0x00..+0x07` | `char[8]` | `"{iCatCh}"` (`7b 69 43 61 74 43 68 7d`) | Fixed 8-byte ASCII magic (template `VA 0x40d73f60`, `fw+0x09d57c80`) |
| `+0x08` | `u8` | `0x00` | Format subtype / reserved (`0` from `0x401a23e4`) |
| `+0x09` | `u8` | `cfa_id` (`0..3`) | Bayer 2×2 first-pixel phase (`VA 0x40af2234`, `0x4017f3fc`, `0x4049f16c..0x4049f1b4`): `0` = `GRBG`, `1` = `RGGB`, `2` = `BGGR`, `3` = `GBRG` |
| `+0x0a` | `u8` | `0x10` (`16`) | Bits per pixel container width (`mov r3, #16` @ `0x401a2400`) |
| `+0x0b` | `u8` | `0x12` (`18`) | iCatch image type = linear Bayer RAW (`mov r2, #18` @ `0x401a23dc`) |
| `+0x0c..+0x0f` | `u32` LE | `0x00000000` | Reserved / auxiliary attribute |
| `+0x10..+0x11` | `u16` LE | `byte_stride = even_w * 2` | Row pitch in bytes (`lsl r3, r3, #1; strh r3, [r4, #16]` @ `0x401a2224..0x401a2228`; `9,728` for `rawW = 4864`, `10,944` for `rawW = 5472`) |
| `+0x12..+0x13` | `u16` LE | `buf_h = rawH` | Buffer row count (`3,648` for full-height IMX283 capture) |
| `+0x14..+0x15` | `u16` LE | `active_w = rawW` | Active horizontal pixel count (`<= even_w`; ignore pad column `even_w - 1` if `rawW` is odd) |
| `+0x16..+0x17` | `u16` LE | `active_h = rawH` | Active vertical pixel count (`<= buf_h`) |
| `+0x18` | `u8` | `0x00` | Optional comment NUL terminator (`strb r11, [r4, #0x18]` @ `0x401a225c`) |
| `+0x19..+0x1ff` | `u8[487]` | `0x00` | Zero padding to 512 bytes |

---

## 3. Zero-Teardown Control Plane

### 3.1 SD Sentinel (`D:\EnableTest.txt`) — Must Be `>= 1` Byte

When the calibration boot-key mask matches (§3.2), `appBoot` mounts the SD card (`VA 0x40517530..0x40517534`) and checks factory flag `COLDDATA[0x0a]` (`VA 0x4051755c -> 0x405219a0`, loaded into `0x40e4df02`). On retail bodies (`COLDDATA[0x0a] != 0`), control reaches `VA 0x405175cc`:

```text
405175cc (fw+0x094fb2ec): eb0028ec  bl    0x40521984       ; CheckEnableTestTxt()
405175d0 (fw+0x094fb2f0): e3500000  cmp   r0, #0
405175d4 (fw+0x094fb2f4): 1affffed  bne   0x40517590       ; enter Clbt ("***** Start Clbt mode ******")

40521984 (fw+0x095056a4): e92d4008  push  {r3, lr}
40521988 (fw+0x095056a8): e59f000c  ldr   r0, [pc, #0xc]   ; =0x40bc87dc "D:\\EnableTest.txt"
4052198c (fw+0x095056ac): ebf0eae6  bl    0x4015c52c       ; open -> FileSizeGet -> close; returns byte size
40521990 (fw+0x095056b0): e2900000  adds  r0, r0, #0
40521994 (fw+0x095056b4): 13a00001  movne r0, #1
40521998 (fw+0x095056b8): e8bd8008  pop   {r3, pc}
```

**Sentinel contract:** `VA 0x4015c52c..0x4015c554` (`fw+0x0914024c..0x09140274`) opens `"D:\\EnableTest.txt"` (`bl 0x4013f4ac`), reads its byte size (`bl 0x4013f500`), closes it (`bl 0x4013f604`), and returns the size without reading any payload bytes. There is no password, token, signature, or serial binding, **but a 0-byte file (`touch EnableTest.txt`) returns `0` and fails the gate**. Host tooling MUST write at least 1 byte (canonical content: 2-byte ASCII `"1\n"`) to `EnableTest.txt` in the root of an in-camera-formatted FAT32/exFAT SD card.

### 3.2 Physical Control Combo (`BootKey & 0x00300002 == 0x00300002`)

At power-on, `appBoot` (`VA 0x405174e0..0x405174fc`, `fw+0x094fb200..0x094fb21c`) loads `BootKey = (*(u32**)0x40d6d014)[2]` and tests `(BootKey & 0x00300002) == 0x00300002` (ignoring all other bits; on mismatch it branches to `0x4051756c` to check normal `[PLAY]`-only `0x00000002` Version Up). `BootKey` is assembled at `VA 0x400df3f0..0x400df438` (`fw+0x090c3110..0x090c3158`) from `gpioKeyScanRead` (`VA 0x40122ef4`, `fw+0x09106c14`):

| `BootKey` Bit | Raw Bitmap Bit (`0x400df424..0x400df438`) | Hardware GPIO Expression (`0x40122f20..0x40122f8c`) | Runtime Message & Evidence | External X half Control |
|---|---|---|---|---|
| `0x00000002` | `0x4000` (bit 14) | `((*(u8*)0x1000903c ^ 0x20) >> 5) & 1` (active-low) | `0xf000000f` `[MSG_KEY_PLAYBACK]` (`VA 0x40b93521`); normal `[PLAY]+Power` update key | **Hold `[PLAY]`** (rear lower-left momentary button) |
| `0x00100000` | `0x0010` (bit 4) | `!sp5kGpioRead(grp=4, pin=14)` (active-low) | `0xf0000012` `## send MSG_KEY_SWITCH_VIDEO ##\n` (`VA 0x40ba4fa6`, ref `0x4046e540`) | **`STILL / MOVIE` switch -> `MOVIE`** (latching 2-position) |
| `0x00200000` | `0x0080` (bit 7) | `(*(u8*)0x1000a10d >> 5) & 1` (active-high) | `0xf0000014` `MSG_KEY_SWITCH_FLASH` (paired with release `0xf0000034`) | **`FLASH` switch -> `ON`** (left barrel/body latching 2-position) |

Because both `STILL/MOVIE` and `FLASH` are 2-position latching slide switches, the user sets both switches in advance and holds only `[PLAY]` while turning `POWER` on. If hardware PCB wiring inverts either slide switch relative to silkscreen labels, testing the remaining combinations of `(STILL/MOVIE) × (FLASH)` requires at most 4 read-only boots (§7.1).

### 3.3 USB-C Control Transport (`Path 1A` Primary + `Path 1B` UVC Fallback)

#### 3.3.1 `Path 1A` — USB EP0 Vendor OUT `0xC2` & Vendor IN `0xC0` (`2aad:6500`)

On every cold boot, `VA 0x40158dc8` (`fw+0x0913cae8`) invokes `VendorCommandInit` (`VA 0x405dfc44`, `fw+0x095c3964`), registering `bRequest = 0xC0` (IN -> `Ven_MftClbtRead` `VA 0x405df840`), `0xC1` (OUT -> `VA 0x405df640`), and `0xC2` (OUT -> `Ven_MftClbtDbgMsg` `VA 0x405df684`, `fw+0x095c33a4`) in `g_vendorOut[]` (`VA 0x401c16b8`, table `0x40fc84c0`). Retail USB Card Reader (`sp5kUsbModeSet(2)` @ `VA 0x405c8980`) and PTP (`sp5kUsbModeSet(3)` @ `VA 0x405c9128`) never call `usbVendorReqDispatch` (`VA 0x401c16cc`). In `Clbt` mode, however, plugging in USB-C fires `MSG_USB_IN` (`0xf0000044`) at `VA 0x404d4fb4..0x404d4fec` (`fw+0x094b8cd4..0x094b8d0c`), immediately calling `sp5kUsbModeSet(4 /* SP5K_USB_MODE_APITEST */)` with zero touchscreen navigation:

- **USB identity:** VID `0x2AAD`, PID `0x6500` (device descriptor @ `VA 0x40d77e14`).
- **EP0 vendor routing:** `vndr/usb_vndr.c` (`VA 0x401e1280`, range check `0x401e1e68..0x401e1eb8`) forwards all Vendor OUT `bRequest` in `0x90..0xDF` to `usbVendorReqDispatch(1, bRequest, wIndex, wValue, data, wLength)` (`VA 0x401c16cc`) with no authentication.

**Command submission packet (EP0 Vendor OUT):**

| Setup / Data Field | ThreadX `cmd>` (`wValue = 0`) | Linux `root` via `AbilityWiFi` (`wValue = 1`) |
|---|---|---|
| `bmRequestType` | `0x40` (Host-to-Device, Vendor, Device) | `0x40` (Host-to-Device, Vendor, Device) |
| `bRequest` | `0xC2` (`Ven_MftClbtDbgMsg`, `VA 0x405df684`) | `0xC2` (`Ven_MftClbtDbgMsg`, `VA 0x405df684`) |
| `wValue` | `0x0000` | `0x0001` |
| `wIndex` | `0x100D` | `0x100D` |
| `data[0..63]` | `64` zero bytes (`0x00 * 64`; first 32 B copied to `g_dbg+0x14..0x33`) | `64` zero bytes (`0x00 * 64`) |
| `data[64..64+L-1]` | Raw ASCII command `cmd` (**no trailing NUL**, no embedded `0x00`) | Raw ASCII shell command `sh_cmd` (**no trailing NUL**, no embedded `0x00` or `"` quote) |
| `wLength` | `64 + L`, with **`1 <= L <= 127`** | `64 + L`, with **`1 <= L <= 58`** |

**Exact buffer & length invariants (from `VA 0x405df728..0x405df804`, `VA 0x405e4c2c..0x405e4d30`, and `VA 0x406185f0..0x406186d0`):**

1. `Ven_MftClbtDbgMsg` sets `g_dbg.msg = wIndex` (`[0x40f12590]`), `g_dbg.para = wValue` (`[0x40f12594]`), zeroes the 940-byte buffer `g_dbg.buf` at `0x40f125e4` (`0x40f12590 + 0x54`), copies `Inputlen = min(wLength - 64, 940)` bytes from `data + 64`, stores `Inputlen` at `[0x40f12598]`, and posts `0xf100000f` (`VA 0x405df7f8..0x405df800`), handled asynchronously by `appHostMsgProc` (`VA 0x40400d50` -> `0x40400f28` -> `0x404024a4`) -> `HCEDebugMsg` (`VA 0x405e2a44` -> `0x405e2b30` -> `0x405e4c2c`).
2. **No-trailing-NUL rule:** `HCEDebugMsg` computes `n = strlen(g_dbg.buf)` (`VA 0x405e4c4c` / `0x405e4cd8`) and rejects the packet with `g_dbg.status = 2` (`bhi` @ `VA 0x405e4c54` / `0x405e4ce0`) if `Inputlen > n`. Including a trailing `\0` makes `Inputlen == n + 1` and silently aborts execution. Omitting `\0` yields `Inputlen == n` because `g_dbg.buf` is pre-zeroed.
3. **127-byte (`wValue = 0`) and 58-byte (`wValue = 1` / `wifi cmd`) ThreadX stack ceilings:**
   - For `wValue = 0`, `cmdLineExec` (`VA 0x401efd50..0x401efd70`, `fw+0x091d3a70..0x091d3a90`) allocates a `132`-byte stack buffer (`sub sp, sp, #132` @ `0x401efd54`) and calls unbounded `strcpy(sp, r0)` (`bl 0x40008d10` @ `0x401efd60`) before `cmdParse(sp)` (`bl 0x401efacc` @ `0x401efd68`), requiring **`1 <= L <= 127`** (`128` B with NUL `<= 132` B). (When invoking `wifi cmd <sh>` or `wifi linux 5 <tok>` via `wValue = 0`, the tighter `WiFiMonitor` dispatcher bounds below also apply.)
   - For `wValue = 1` (and `cmd> wifi cmd <sh>`), `HCEDebugMsg` (`VA 0x405e4d10..0x405e4d28`) formats `wifi cmd "<sh>"` -> `cmdLineExec` -> `cmdTokenize` (strips quotes into `argv[2] = <sh>`) -> `VA 0x4067d380` -> `0x4067d30c` (writes `"cmd " || <sh> || " "` of length `L + 5` into 128-byte `.bss` `0x414da849`) -> `0x406187ac` -> `VA 0x406185f0..0x406186d0` (`fw+0x095fc310..0x095fc3f0`). `0x406185f0` executes `push {r4-r7, lr}; sub sp, sp, #0x54`, placing `char tok[16]` at `sp+0x00` and zeroed **`char param[64]`** (`mov r2, #0x40` @ `0x40618614`) at `sp+0x10..0x4f` (with saved `{r4-r7, lr}` at `sp+0x54..0x67`, `lr` at `sp+0x64`). Because `"cmd"` falls through `{"linux", "ipctest", "btgp"}` (`0x40c0de48`) to the `NULL`-sentinel entry, `0x406186a0..0x406186b4` runs unbounded `memcpy(sp + 0x10, r4, L + 5)` and passes `sp + 0x10` to `WiFiMonitor_PassToLinux` (`0x406184b0`, calling `strlen` @ `0x406184f8`): `L >= 59` (`L + 5 >= 64`) loses NUL termination, `L >= 64` corrupts saved `r4..r7`, and `L >= 80` overwrites saved `lr`. The host CLI MUST therefore hard-enforce **`1 <= L <= 58`** (`L + 5 <= 63`, keeping `param[63] == 0x00`) on every `wValue = 1` / `wifi cmd` packet, and execute multi-step Linux workflows by invoking a pre-staged SD script (`sh /media/diskd/x5.sh`, `21` B).

**Synchronous completion readback (EP0 Vendor IN):**

- `bmRequestType = 0xC0` (Device-to-Host, Vendor, Device), `bRequest = 0xC0` (`Ven_MftClbtRead`, `VA 0x405df840`, `fw+0x095c3560`), `wValue = 0x0000`, `wIndex = 0x0049`, **`wLength = 1024`** (mandatory: `VA 0x405df8b8` executes `memcpy(out, 0x40f12590, 1024)`).
- Reads back `g_dbg` (`0x40f12590..0x40f1298f`): `Inputlen` at `+0x08` is set synchronously to `L > 0` during EP0 OUT (`VA 0x405df744`), while `u32 status` at `+0x10` is reset to `0` at `HCEDebugMsg` entry (`VA 0x405e2a64`) and transitions to `1` on completion (`VA 0x405e4c9c..0x405e4ca0` for `wValue = 0`, `VA 0x405e4d4c` for `wValue = 1`, immediately after clearing `Inputlen` at `+0x08` to `0` at `0x405e4c94` / `0x405e4d44`), `2` on length/NUL error (`0x405e4ca8` / `0x405e4d54`), and `5` on invalid `wValue` (`0x405e4cb8`). Polling for `(Inputlen == 0 && status == 1)` (or terminal error `status in {2, 5}`) is therefore race-free across back-to-back `0xC2` packets and MUST complete before pipelining the next command. Because `cmd>` textual output is routed to UART rather than EP0, any command whose data output is needed is verified via SD-card file artifacts (`write`, `copy`, or Linux shell redirection `> /media/diskd/...`).

#### 3.3.2 `Path 1B` — Driverless UVC Extension Unit Fallback (`CS = 0x1C`)

If a host platform blocks raw WinUSB/libusb vendor device claims on `2aad:6500`, switching the camera into `SP5K_USB_MODE_PCCAM` (`sp5kUsbModeSet(1)` via `cmd> clbt usb 1` @ `VA 0x40523500`, `bRequest = 0xC2` `wIndex = 0x10E8` @ `VA 0x405e2e18`, or `Clbt` touchscreen menu) exposes a standard USB Video Class Extension Unit handled at `VA 0x4061b004` (`fw+0x095fed24`, registered @ `0x4061b144`):

- Sending a UVC `SET_CUR` on selector `CS = 0x1C` with payload `[0x03, 0xFF, 0x00, 0x00] || cmd_ascii || [0x00]` invokes `VA 0x40645900` (`fw+0x09629620`, `EUC_SERVNO_FWD_CMD` @ `0x4064595c..0x40645970`) -> `cmdParse(data + 4)` (`bl 0x401efacc` @ `0x40645970`). (Because this enters `cmdParse` directly without `cmdLineExec`, keep total UVC payload within the XU control length and `cmd_ascii <= 120` B, NUL-terminated.)
- UVC mode also forwards EP0 Vendor OUT requests with `(wIndex >> 8) == 5` to `usbVendorReqDispatch(1, ...)` (`VA 0x401bccf8..0x401bcd14`).

#### 3.3.3 Normal-Mode `APITEST` Toggle (`COLDDATA[0x6a]`)

At boot (`VA 0x405174a8 -> 0x40125284`), firmware loads `u16 COLDDATA[0x6a]` (RAM `0x40e4df6c`), controlled by entry **`[14] USB MODE`** (`VA 0x40e147c0`) of the 30-item `Clbt` menu table (`VA 0x40e13de8..0x40e1524c`, stride `0xb4`). When `(COLDDATA[0x6a] & 0x0f) != 8` (stock value has low nibble `8`), plugging USB-C during normal retail shooting mode selects `SP5K_USB_MODE_APITEST` (`VA 0x404d61fc: mov r0, #4; bl 0x4038d6d0`), exposing `2aad:6500` and `bRequest = 0xC2` in the standard retail UI without `EnableTest.txt` or `BootKey 0x00300002`. This toggle is required temporarily for normal-UI Tier-0 testing and for Path 2B's in-session `SET UP -> VERSION UP`, and is reverted to stock (`low nibble == 8`) immediately afterward.

### 3.4 Verified ThreadX `cmd>` Commands & Dual Linux `uid=0` `root` Bridges

`cmdParse` (`VA 0x401efacc`, `fw+0x091d37ec`) dispatches across `323` 16-byte iCatch SDK command entries and `135` 12-byte Ability/Fujifilm customer command entries (`VA 0x40e17ac4..0x40e18118`). `x.5` uses only the following verified subset:

| Command | Table VA | Handler VA (`fw+` offset) | Role in `x.5` & Critical Argument Rules |
|---|---|---|---|
| `raw 1` / `raw 0` | `0x40e17c98` | `0x406769a0` (`fw+0x0965a6c0`) | Tier 0: calls `sp5kStillCapCfgSet(0, 14, arg != 0)` (`0x40185854`); enables/disables live `DSCFxxxx.RAW` (and `.DAK`) sidecars in RAM. |
| `snap` / `mode 0x21` | `0x40df977c` / `0x40e17d70` | `0x4030a144` / `0x406734bc` | Tier 0 smoke test: enter still capture (`SP5K_MODE_STILL_SNAP = 0x21`) / trigger capture directly from `Clbt`. |
| `copy <src> <dst>` | `0x40df8ccc` | `0x402fa95c` | Tier 1: read-only copy of all 21 `HDR3` files + `COLDDATA.BIN` + `BADPIX.BIN` + `LENIQ.BIN` from `A:`/`B:` to `D:\X5_BACKUP\`. |
| `rsvhdr` / `rsvrd` | `0x40df90b4` / `0x40df9074` | `0x402ffcb0` / `0x403009f8` | Tier 1: inspect/dump NAND reserve headers and blocks. |
| `rsvfwr <addr> <size>` | `0x40df9094` | `0x402ffcdc` (`fw+0x092e39fc`) | Tier 1: reads live NAND `FW1` (`size = 0x0e38400`) into free scratch DRAM (`bl 0x40184828`). Pair with `mem` (`0x402fa294`) and `write`. |
| `write <dst> <addr> <size>` | `0x40df8cac` | `0x402fafbc` | Tier 1: writes `<size>` DRAM bytes at `<addr>` to SD file `<dst>` (e.g., `D:\X5_BACKUP\FW1.BIN`). |
| `w l <addr> <u32>` / `r` | `0x40df8b1c` / `0x40df8afc` | `0x402f9b40` / `0x402f9de8` | Tier 2 (Path 2B): 32-bit RAM write. **The `l` width token is mandatory** — omitting it defaults to 1-byte write width (`VA 0x402f99e4`). |
| `dcachewb <addr> <size>` | `0x40df8d7c` | `0x402facb8` | Tier 2 (Path 2B): cleans D-cache lines covering RAM-patched instructions to PoU/DRAM. |
| `rsvfww <file>` | `0x40df9084` | `0x40300814` (`fw+0x092e4534`) | Tier 2 (Path 2A): writes unsigned `14,910,464`-B `DRAM CODE` file from SD into single-slot NAND `FW1` (`VA 0x40300970..0x403009c0 -> nandFwWrite 0x400c704c`); logs `ISP OK\n`. |
| `wifi linux 1` | `0x40e18028` | `0x406180f4` (`bl 0x405e6304`) | Tier 1: boots companion Linux 3.18.11 core on demand and brings up DualOS `cpucomm` channels. |
| `wifi cmd <sh>` | `0x40e18028` | `0x4067d380` (`fw+0x096610a0`) | **Linux `root` bridge #1** (also invoked by `0xC2` `wValue = 1`, **`1 <= len(<sh>) <= 58`** per `VA 0x406185f0..0x406186d0`): sends `"cmd <sh> "` over `cpucomm (1, 5)` (`0x406187ac -> 0x406185f0 -> 0x406184b0`) to `/usr/sbin/AbilityWiFi` (`ELF VA 0x05d480 -> 0x021c5c -> cmd` entry `0x14fa40 -> WiFiMonitor_LinuxCommand 0x01f0bc`) -> `popen(<sh>, "r")` as `uid=0` `root`. |
| `wifi linux 5 <tok>` | `0x40e18028` | `0x40618190..0x406181c4` | **Linux `root` bridge #2** (independent backup, **`1 <= len(<tok>) <= 61`** since `0x40618660..0x40618684` copies `"5 " \|\| <tok>` of length `len(<tok>) + 2` into the same 64-byte `param[64]` at `sp+0x10`): scans one **whitespace-free** token (`sscanf("%x %s ")` @ `0x406181a0`, e.g., `sh</media/diskd/x5.sh`, `21` B) and forwards via `HceWiFi_LinuxCommand` (`0x405e5eac -> 0x40617bb8`) to `/usr/bin/systemipcd` (`LinuxSystemipcd_CmdChannelServerCB` `ELF VA 0x010bfc -> popen` @ `0x010e14`) as `uid=0` `root`. |
| `clbt usb 1` | `0x40e18094` | `0x40522ba8` -> `0x40523500` | Path 1B: switch USB controller into UVC `PCCAM` mode. |

**Mandatory Linux SD mount step (`/media/diskd`):** Linux `/etc/preinit` (`icatchtek_optimize_boot=1`, `PATH=/bin:/sbin:/usr/bin:/usr/sbin`) starts `/usr/bin/systemipcd` and `/usr/sbin/AbilityWiFi` as `uid=0` `root` and mounts only `/media/diskc`, `/media/diskb`, and `/media/diskh` — the `disk=D` line is commented out. Therefore, once per Linux boot session (after `wifi linux 1` and a 5 s boot settle), send two sequential `wValue = 1` packets (each strictly `<= 58` B, awaiting `0xC0`/`0x0049` completion between them and settling `1 s` after backgrounding `ampmount`):

```sh
# Packet 1 (wValue = 1, L = 21 <= 58, L + 5 = 26 <= 63):
mkdir -p /media/diskd
# Packet 2 (wValue = 1, L = 56 <= 58, L + 5 = 61 <= 63; matches /etc/preinit disk=C/B/H flags):
/usr/sbin/ampmount -o direct_rw -o disk=D /media/diskd &
```

### 3.5 Ruled-Out / Rejected Surfaces (Summary)

To keep implementation focused and safe, the following surfaces were audited in `Ver.2.00` and explicitly rejected:

- **No SD autorun or stock network shells:** Zero `autoexec.ash` / `autorun.sh` / `CMD_LIST.TXT` hooks exist in ThreadX or Linux; `D:\EnablePTPAP.txt` (`VA 0x405219cc`) toggles PTP-AP logging only; `/etc/preinit` exits before OpenWrt failsafe; `telnetd`, `dropbear`, `sshd`, `ftpd`, `httpd`, and `adb` are absent from SquashFS.
- **No cryptographic bypass of `iab_signature_verify`:** OpenSSL `RSA_verify(NID_sha256, ...)` (`ELF VA 0x0757f4`) is properly checked for `== 1`.
- **Post-verify TOCTOU rejected:** Although `iab_truncate_file` closes the verified file before `sp5kDscFirmwareUpdate` re-opens it, racing the file requires an SD interposer or PTP-IP timing race; Path 2B enters the exact same `CardUpdate` cleanly with zero race.
- **Wireless `AbilityWiFi` bugs rejected:** Unbounded `.bss` `memcpy` in `PTPIP_FujiFilm_RecvDataProcess` (`ELF VA 0x0728cc..0x072904`, `0x1d0eac` immediately below `0x1d2f44` `"/etc/.bpub.pem"`), 4 MiB heap overflow in `Network_TCPServer_PartialData_Process` (`0x071a74`, `memcpy` @ `0x071c68`) on TCP port `55740`, and WEP key shell injection in `NetworkWiFi_Station_Connect` (`0x07ad80 -> 0x081ad4`, unreachable in AP-only stock UI) are unnecessary and strictly riskier than Path 1A.
- **Cold-boot `D:\firmware.brn` is recovery-only on stock units:** Stage-1 `ISP` disables the `bootparam` card-ISP GPIO pin (`0x00` -> `group = 0xffff` @ `ISP VA 0x40000dec`), so `D:\firmware.brn` triggers automatically only when `FW1` is absent or fails `checksum1` (§5.5).

---

## 4. Three-Tier Installer Architecture

`x.5` enforces a strict, monotonic three-tier progression (`Tier 0 -> Tier 1 -> Tier 2`). Every user can stop at Tier 0 (zero flash writes ever); Tier 2 is cryptographically gated on a complete, verified Tier-1 backup bundle from the connected camera.

```text
  [Tier 0: RAM-Only Trial]          0 NAND writes | Power-off = 100% stock
    Clbt + USB 0xC2 -> "raw 1"      Validates DSCFxxxx.RAW + raw2dng end-to-end
               |
               v  (required before any flash write)
  [Tier 1: Read-Only Backup]        0 NAND writes | Produces verified backup manifest
    21 HDR3 + COLDDATA/BADPIX/LENIQ + NAND FW1 (SHA-256 == stock dram_code) + /dev/mtd*
               |
               v  (optional; hard-gated on G1..G8 pre-flight checks)
  [Tier 2: Persistent 4-Byte Patch] DRAM CODE only | Stage-1 ISP & 21 HDR3 untouched
    Primary Path 2B: RAM-stub VerifyOtaFw + in-session VERSION UP -> transactional CardUpdate
    Alt     Path 2A: cmd> rsvfww D:\X5_DRAM.BIN -> single-slot FW1 (zero A:/B:/rawC writes)
               |
               v  (anytime, 1 step, no computer/USB required)
  [Stock Revert]                    Official signed FPUPDATE.DAT + [PLAY]+Power -> 100% factory
```

### 4.1 Tier 0 — Zero-Flash RAM-Only Sidecar `.RAW` (`x5 try-raw`)

- **NAND writes:** `0` (pure `.bss` write `*(u32*)0x40e818e0 = 1`).
- **Brick risk:** `0.0%`. Turning `POWER` off clears DRAM and restores 100% factory behavior.
- **Sub-mode 0A (Pure zero-write `Clbt` capture):**
  1. Write 2-byte `"1\n"` to `D:\EnableTest.txt` on an in-camera-formatted SD card with `>= 2 GiB` free space.
  2. Set `STILL/MOVIE = MOVIE`, `FLASH = ON`, hold `[PLAY]`, power on into `Clbt`, and connect USB-C (`2aad:6500`).
  3. Send `0xC2` (`wIndex = 0x100D, wValue = 0`) with payload `"raw 1"` (`L = 5`, `wLength = 69`), poll `0xC0` (`wIndex = 0x0049, wLength = 1024`) until `status == 1`.
  4. Trigger still capture via `mode 0x21` / `snap` (or shutter), power off, and inspect `D:\DCIM\NNN_FUJI\DSCFxxxx.RAW` + `DSCFxxxx.JPG`.
- **Sub-mode 0B (Full retail shooting UI, session-scoped):**
  1. After backing up `A:\RO_RES\COLD.BIN` and `A:\RO_RES\COLDDATA.BIN`, toggle `Clbt` item `[14] USB MODE` (`VA 0x40e147c0`, setting `(COLDDATA[0x6a] & 0x0f) != 8`), delete `D:\EnableTest.txt`, and reboot normally into the retail Fujifilm UI.
  2. Connect USB-C (`2aad:6500` via `VA 0x404d61fc`), send `"raw 1"`, poll `status == 1`, and unplug USB-C.
  3. Shoot normally across single-frame, all Film Simulations, Grain/Filter modes, Long Exposure NR, Film Camera Roll, and 2-in-1 diptych modes; every session stays enabled until power-off (or `"raw 0"`).

### 4.2 Tier 1 — Mandatory Read-Only Calibration & NAND Backup (`x5 backup`)

- **NAND writes:** `0`.
- **Procedure:**
  1. Enter `Clbt` + USB-C (`2aad:6500`) with `>= 1 GiB` free on SD card `D:`.
  2. **Per-camera VFS backup (ThreadX `cmd> copy`):** Copy all 21 `HDR3` files (§2.3, with `A:\RO_RES\COLD.BIN` mandatory — including its embedded `1,024`-B `COLDDATA.BIN` member at `+0x80`), `A:\RO_RES\IQ\LENIQ.BIN`, and copy-if-present standalone `A:\RO_RES\COLDDATA.BIN` and `A:\RO_RES\BADPIX.BIN` into `D:\X5_BACKUP\VFS\{A,B}\...` (each command fits easily within `L <= 127`). Perform a **two-pass independent read** of every critical per-camera file (`COLD.BIN`, standalone `COLDDATA.BIN` if present, `DEFTPXL0/1.BIN`, `BPCAP.BIN`, `LSCIQ.BIN`, `BOOTLSC.BIN` if present, `UIDATA.BIN`, `UIBTRES.BIN`, `UIBTGPS.BIN`) and require identical byte sizes and SHA-256 digests across both passes.
  3. **NAND reserve & live `FW1` dump (ThreadX `cmd>`):** Dump reserve blocks via `rsvrd` and read live `FW1` (`0x00e38400` = `14,910,464` B) via `rsvfwr <scratch_va> 0x0e38400` (`VA 0x402ffcdc`, using an unallocated high-DRAM buffer confirmed via `mem` / Linux memory map) followed by `write D:\X5_BACKUP\NAND\FW1.BIN <scratch_va> 0x0e38400` (`VA 0x402fafbc`). Confirm `SHA-256(FW1.BIN) == 80350bd2bc37b4ce985742ff85a747f7c7ad1ed9be401534ba57ac3262f1d923` (exact match to stock `Ver.2.00` `DRAM CODE`).
  4. **Full Linux MTD snapshot (`uid=0` `root`):** Place a deterministic, read-only backup script `D:\X5_BACKUP\dump_mtd.sh` on SD, send `wifi linux 1` (`wValue = 0`), wait 5 s, mount `/media/diskd` (`wValue = 1`, §3.4), and run `sh /media/diskd/X5_BACKUP/dump_mtd.sh` (`wValue = 1`). The script captures `/proc/mtd`, `/proc/cmdline`, `/proc/cpuinfo`, `/proc/meminfo`, `mount`, every `/dev/mtdblock*` / `nanddump` read-only partition image (including Stage-1 `ISP` and `bootparam` for forensic verification), and on-device `sha256sum` receipts, then runs `sync` and unmounts `/media/diskd` cleanly.
  5. **Off-camera archival & `manifest.json`:** On the host computer, `x5 backup verify` copies `D:\X5_BACKUP\` to persistent host storage, verifies every SHA-256 against the on-camera digest log, confirms `LSCIQ.BIN` `FIF1` structural integrity (non-placeholder per-unit shading table vs template `0x6FFE`), confirms `FW1.BIN` matches stock `Ver.2.00` `DRAM CODE`, writes a signed-by-hash `backup-manifest.json` binding camera serial/fingerprint (from `COLD.BIN`/`COLDDATA.BIN` hash) + timestamp + all file digests, and pre-generates a ready-to-use stock recovery `firmware.brn` (`165,794,154` B, `SHA-256: 8ccf3478...37eca6bb`) alongside the backup.

### 4.3 Tier 2 — Persistent 4-Byte `DRAM CODE` Patch (`x5 build-image` + `x5 install`)

#### 4.3.1 Unified `v2.0.0-x.5.2` Release Patch (`V1` Default; Legacy `P1` / `P2` Diagnostic)

The production `v2.0.0-x.5.2` release (`PatchProfile::v1()`, `fw/src/targets/fujifilm-x-half/patch_v1.rs`) applies **17 pairwise-disjoint, 4-byte-aligned `DRAM CODE` hunks** (`4,588` B span, `3,531` B differing from stock; `0` B in Stage-1 `ISP`, `DRAMPAR3`, Linux, `RES A/B`, or any of the 21 `HDR3` files) using exclusively the 3 verified zero-filled `DRAM CODE` caves (`C1` `0x4093db20..0x4093e000` `816/1,248` B; `C2` `0x40c11480..0x40c118e0` `1,120/1,120` B; `C3` `0x40ad8d00..0x40ada280` `1,588 + 1,012 = 2,600/5,504` B) plus 13 × 4-B hook words:

1. **4-row `IMAGE SIZE` (`L`, `M`, `S`, `L+RAW`), `D:\XHALF.OFF` runtime kill-switch, persistent `UISETUPO` state & Main-LCD `RAW` badge (`C3` @ `0x40ad8d00`, `1,588` B, + 9 hooks):** Extends `IMAGE SIZE` from 3 to 4 rows (`L`, `M`, `S`, `L+RAW`), persists `L+RAW` in unused `sSetupPara[+0x11e]` (`UISETUPO.BIN`), renders `[L] +RAW` on the `SHOOTING SETTING` parent row and a crisp `RAW` badge at `(287, 46, 44, 17)` beneath `[L]` on the Main 3:4 LCD, dynamically gates `saveRaw` so `L`, `M`, `S`, Film Camera Mode, and 2-in-1 diptych behave 100% identically to stock, and checks a 1-shot lazy SD kill-switch (`D:\XHALF.OFF`, unmounted pre-SD boot returns `0` without caching) across all hooks so dropping `XHALF.OFF` on SD reverts all behavior to stock without re-flashing. `H07` (`0x4020e36c -> 0x40ad8eec`) replaces `str r0, [r4, #0x340]` ahead of `memset` (`0x4000cdf0`), storing `0x40ad9314` with `r1=0, r2=0x20` when armed and restoring stock `str r0, [r4, #0x340]` with `r1=0, r2=0x18` when `XHALF.OFF` is active; `H08` (`0x4021b398 -> 0x40ad8f4c`) replaces the 9-insn `[r2+8]` + `8 × 0x74` `0x40e65950` commit sequence (`0x4021b398..0x4021b3bc` — 1 primary byte + 8 table bytes at stride `0x74`, `cmp r3, #928`) and replays all 9 stock writes verbatim on `L`/`M`/`S` and when `XHALF.OFF` is active.
2. **Heap-only transactional zero-copy native in-camera DNG 1.4.0.0 (`C1` @ `0x4093db20` `816` B + `C2` @ `0x40c11480` `1,120` B + `C3B` `x5_dng14_enrich` @ `0x40ad9400` `1,012` B + 4 `storeSaveRawFile` hooks):** Pure-integer 32-bit ARMv7-A (zero VFP/Thumb, `<= 128` B peak stack). Allocates the `81,920`-B (`0x14000`, 160-sector) DNG 1.4.0.0 header on the main RTOS heap via `sp5kMallocCache` (`0x40020ea4`); if `D:\XHALF.OFF` is active, `.DAK` dark frame is requested, or allocation returns `NULL` (rewriting trailing uppercase `.DNG` → `.RAW` in place so raw Bayer data is never written under `.DNG`), falls back cleanly to stock `cdspWriteRawFile` (`0x401a2384`). Fills live CFA/orientation/exposure/ISO/aperture/WB/RTC EXIF, active Film Simulation `AsShotProfileName` (`0xC6F6`), `184`-B big-endian 3-plane `OpcodeList3` (`0xC74E`) `WarpRectilinear`, and 4-field header-guarded (`PAR0` `[r7-0x28]`, `80×60` `[r7-0x20]`, `DAT0` `[r7-0x08]`, `len == 0x9600` `[r7-0x04]`) `77,172`-B big-endian `80×60×4` `OpcodeList2` (`0xC741`) `GainMap` decoded from resident `BOOTLIQ:LSCIQ1.BIN` (`0x40a640c0`) with live aperture attenuation `LSC_GAIN = (85 - curAvEntry)%` (`0x40d648d4`), calls `cpuDCacheWb` (`0x400029c8`, `DCCMVAC` + `DSB`), transactionally checks `vfsFileOpen` (`== 0`), header `vfsFileWrite` (`== 0x14000`), pixel `vfsFileWrite` (`== rawBytes`), and `vfsFileClose` (`== 0`), unlinks any partial `.DNG` via `vfsFileDelete` (`0x40140948`) on any write/close error, posts the semaphore and frees the heap header via `sp5kFree` (`0x40020ecc`) on every exit path, and returns `1` on error / `0` on full success.

For isolated single-word diagnostics, the two earlier minimal `.RAW` enablement profiles remain available in `x5-core` and `fujifilm-x-half-cli` (`--profile p1` / `--profile p2`):

| Patch ID | Target Function | VA (`fw+` / `dram+`) | Stock Word (Disassembly) | Patched Word (Disassembly) | Bytes Changed | Runtime Behavior |
|---|---|---|---|---|---|---|
| **`P1` (Recommended)** | `snapCfgInit` (`0x4012c238`) | `0x4012c31c` (`fw+0x0911003c`, `dram+0x0012c31c`) | `0xe58130ec` (`str r3, [r1, #0xec]`; `r3 = 0` @ `0x4012c2ec`) | **`0xe581c0ec`** (`str r12, [r1, #0xec]`; `r12 = 3` @ `0x4012c28c`) | **1 byte** (1 nibble, `0x30 -> 0xc0` @ `fw+0x0911003d`) in 1 `u32` | Default-on `snapCfgUser[0..3].saveRaw = 3` (copied to `snapCfgActive[0..3]` @ `0x4012c488`). Identical to `cmd> raw 1`: forces `BAYER_16_BIT` (`4`) at all 32 `snapRawFormatGet` callers, saves `DSCFxxxx.RAW` (`isDark=0`) on every still capture, saves `DSCFxxxx.DAK` (`isDark=1`) on Long Exposure NR shots, and remains runtime-toggleable via `raw 0` / `raw 1`. |
| **`P2` (Main-`.RAW`-only alt)** | `cdspSnapRawCbProcess` (`0x40193ff8`) | `0x40195004` (`fw+0x09178d24`, `dram+0x00195004`) | `0x0a000004` (`beq 0x4019501c`) | **`0xe1a00000`** (`nop` / `mov r0, r0`) | 4 bytes in 1 `u32` | Unconditionally calls `storeSaveRawFile(rawVa, rawW, rawH, isDark=0)` (`0x40195008..0x40195018`) for `DSCFxxxx.RAW` while suppressing `.DAK` dark-frame sidecars. Use only if Tier-0 validation confirms active still modes keep `snapCfg.rawFmt == 4` (`BAYER_16_BIT`, boot default @ `0x4012c36c..0x4012c370`) without `snapRawFormatGet`'s override; otherwise pair with `0x4015ee34` (`fw+0x09142b54`: `0x01a00003 -> 0xe3a00004`, `mov r0, #4`). |

Exact disassembly context of recommended **`Patch P1`** (`snapCfgInit`, looping `r4 = 0..3` over `r1 = snapCfgUser[r4]`):

```text
4012c28c (fw+0x0910ffac): e3a0c003  mov  r12, #3             ; r12 = 3 (live through 0x4012c324)
...
4012c2ec (fw+0x0911000c): e3a03000  mov  r3,  #0             ; r3  = 0
...
4012c318 (fw+0x09110038): e58130e4  str  r3,  [r1, #0xe4]
4012c31c (fw+0x0911003c): e58130ec  str  r3,  [r1, #0xec]    ; STOCK:   saveRaw = 0
                        -> e581c0ec  str  r12, [r1, #0xec]   ; PATCHED: saveRaw = 3 (!= 0)
4012c320 (fw+0x09110040): e58170a8  str  r7,  [r1, #0xa8]
4012c324 (fw+0x09110044): e581c0a4  str  r12, [r1, #0xa4]
...
4012c488 (fw+0x091101a8): ebfb71bf  bl   0x40008b8c          ; memcpy(snapCfgActive[r4], snapCfgUser[r4], 680)
```

Safety of `saveRaw = 3` (vs `1`): as proven in §2.5, all three behavioral readers (`0x4015ee30`, `0x40195000`, `0x401618b8`) execute strictly `cmp rX, #0` (pure zero/non-zero boolean), the fourth reader (`0x4060a918`) saves and restores the 32-bit word unchanged, `r12` is not modified by storing it, and zero stack, register, or branch state changes.

#### 4.3.2 Disqualified / Restricted Candidate Sites (Do Not Use Alone)

Two nearby `+0xec` instructions can be mistaken for primary single-shot patch targets and MUST be guarded against in code review and tooling:

1. **`VA 0x401618bc` (`fw+0x091455dc`, `0x0a000006` `beq 0x401618dc` -> `0xe1a00000` `nop`) — Dark-frame `.DAK` only:** Genuine `snapCfgActive->saveRaw` check, but gated by the Long Exposure NR dark-frame subtraction predicates (`[r0, #0xd8] == 1` and `[r7, #0x8c] == 1`), calling `storeSaveRawFile` with `r3 = 1` (`.DAK`). NOPing `0x401618bc` alone does **not** fire `cdspSnapRawCbProcess`'s main-exposure `.RAW` save (`0x40195004`) on ordinary single shots. (`Patch P1` enables both `0x40195004` and `0x401618bc` automatically.)
2. **`VA 0x40196044` (`fw+0x09179d64`, `0xe594200c` `ldr r2, [r4, #0xc]` -> `0xe3a02001` `mov r2, #1`) — DISQUALIFIED (wrong struct):** Although followed by `str r2, [r3, #0xec]` at `0x40196048`, `r4 = 0x40f81cb0` and `r3 = *(void**)(r4 + 0x34)` belong to `cdsp_snapredo.c` (`VA 0x40195ff8`), copying 4-word CDSP redo buffer metadata into offset `+0xe0..+0xec` of a redo descriptor — **not** `snapCfgUser[0]`. Modifying `0x40196044` would corrupt CDSP redo geometry and MUST NEVER be applied.

#### 4.3.3 Path 2B (Primary Recommended) — RAM-Patched `VerifyOtaFw` + Transactional Stock `CardUpdate`

Path 2B delegates all NAND writing to iCatch's own production firmware updater (`CardUpdate` @ `VA 0x405efddc`), without permanently altering `VerifyOtaFw` or `/etc/.bpub.pem` in flash:

1. **Offline image build (`x5 build-image --mode 2b --patch p1`):**
   - Verify input `FPUPDATE.DAT` length (`165,795,434` B) and SHA-256 (`3c1c6629...df755d68`).
   - Truncate to `0x09e1d16a` (`165,794,154`) bytes (pre-performing `iab_truncate_file`'s 1,280-byte strip, since the RAM-stubbed `VerifyOtaFw` returns `0` immediately).
   - Verify stock word `0xe58130ec` at `fw+0x0911003c` and write `0xe581c0ec`.
   - *(Version-gate option)* Either keep `FFSD_BRN:KC36D10 v2.0x00.0x06@HW_KC36D10_B0` untouched (recommended default, paired with the 3rd RAM poke at `0x4048622c` below; `fw+0x1fc = 0x03b1d3c0`) **or**, with `--bump-subversion`, increment `'6' -> '7'` at `fw+0x08fe46c0` (`0x57484036 -> 0x57484037`, `v2.0x00.0x07`; `fw+0x1fc = 0x03b1d3bf`) so `SetupMenuVersionUpCheck` passes natively and the modded build is visually distinguishable.
   - Recompute `brn_checksum` at `fw+0x1fc` (§4.4) and assert: (a) 32-bit zero-padded word sum over all `0x09e1d16a` bytes equals `0x00000000`, (b) total byte diff against stock truncated `.brn` is strictly limited to `{0x000001fc, 0x0911003c}` (plus `0x08fe46c0` if `--bump-subversion`), and (c) `fw[0x00000200..0x000a2c00]` equals stock `ISP` SHA-256 (`4bdcdb06...f4048976`).
   - Write to SD root as `D:\FPUPDATE.DAT`, flush (`fsync`), re-read from the physical SD block/file, and verify exact output SHA-256 before ejecting.
2. **In-RAM `VerifyOtaFw` & version-gate stub (fresh boot, zero flash writes yet):**
   - Require valid Tier-1 `backup-manifest.json` for this body, normal-mode `APITEST` active (`(COLDDATA[0x6a] & 0x0f) != 8`), and camera battery **`>= 80%`** (full 3-bar/fresh NP-W126S).
   - Cold-boot normally into retail UI with the prepared SD card inserted (so `VerifyOtaFw` at `0x40583fc0` and `SetupMenuVersionUpCheck` at `0x4048622c` have never executed this boot and are I-cache-cold), connect USB-C (`2aad:6500`), and send these five `wValue = 0` commands (polling `0xC0`/`0x0049` `status == 1` after each):
     ```text
     w l 0x40583fc0 0xe3a00000      # VerifyOtaFw+0: e92d4037 -> mov r0, #0 (return OK)
     w l 0x40583fc4 0xe12fff1e      # VerifyOtaFw+4: e1a04000 -> bx  lr
     dcachewb 0x40583fc0 0x40       # Clean D-cache line covering 0x40583fc0..0x40583fff
     w l 0x4048622c 0xe1a00000      # SetupMenuVersionUpCheck: 9a000006 (bls reject) -> nop
     dcachewb 0x40486220 0x40       # Clean D-cache line covering 0x40486220..0x4048625f
     ```
     *(Why this is MMU/cache-safe: DRAM is mapped PL1 RWX Write-Back at `VA 0x40001268` (`PA | 0x15406`), every command carries the mandatory `l` 32-bit width token, `dcachewb` pushes both dirty lines from D-cache to L2/DRAM, and neither target function has been fetched into I-cache since power-on. If the user already entered the Version Up menu before connecting USB-C, simply power-cycle and repeat.)*
3. **In-session transactional burn:**
   - Unplug USB-C (satisfying `SetupMenuVersionUpCheck`'s USB-detached check at `VA 0x40486310`) **without power-cycling** (unlike `[PLAY] + Power`, which would reboot and clear the RAM patch).
   - Navigate on-camera to `SET UP -> USER SETTING -> FIRMWARE / VERSION UP` and confirm. `SetupMenuVersionUpHandler` (`VA 0x40498ea8`) calls the RAM-stubbed `VerifyOtaFw` (returns `0`) and launches `Setup_FwUpgradeProcess` (`VA 0x40485e70`) -> `sp5kDscFirmwareUpdate` (`VA 0x405ade18`) -> `CardUpdate` (`VA 0x405efddc`).
   - `CardUpdate` validates the full-file `brn_checksum`, saves and verifies all 21 `HDR3` files in `?:/IBACKUP`, intentionally invalidates `FW1` `checksum1` (`damage FW1 checksum1 %04x -> %04x`, `VA 0x405f01cc..0x405f01d8`), writes and read-back-verifies every updated partition (with up to 3 retries, `***** Card ISP Retry! *****`), restores and verifies all 21 `HDR3` files, commits `restore FW1 checksum1 %04x` (`VA 0x405f1810`), and logs `***** Card ISP complete! *****` — **never writing Stage-1 `ISP`**.
4. **Post-install lock-down & verification:**
   - Delete `D:\FPUPDATE.DAT`, restore `COLDDATA[0x6a]` `USB MODE` to stock (`low nibble == 8`) via `Clbt [14] USB MODE`, delete `D:\EnableTest.txt`, reboot normally (now 100% cable-free and combo-free; RAM stubs are gone and stock `VerifyOtaFw` is active again), take a test photo, and verify `DSCFxxxx.RAW` + `DSCFxxxx.JPG` pair cleanly on SD.

#### 4.3.4 Path 2A (Minimal-Write-Scope Alternative) — Direct `rsvfww` of Single-Slot `FW1`

Path 2A writes only the `14,910,464`-byte `DRAM CODE` partition (`FW1`), leaving `RES A`, `RES B`, and `firstburn` (`zImage` + SquashFS) completely un-erased:

1. Build `D:\X5_DRAM.BIN` (`14,910,464` B, `SHA-256: 2c02b713...07d805d` for `Patch P1`) by patching only the 4 bytes at `dram+0x0012c31c` (`0xe58130ec -> 0xe581c0ec`) and verifying on-SD SHA-256.
2. Require complete Tier-1 backup with exact bit-for-bit proof that `FW1.BIN` dumped via `rsvfwr` + `write` has size `14,910,464` B and SHA-256 `80350bd2...2f1d923`, plus battery `>= 80%`.
3. In `Clbt` + USB-C (`2aad:6500`), execute `rsvfww D:\X5_DRAM.BIN` (`VA 0x40300814`, `fw+0x092e4534` -> `VA 0x40300970..0x403009c0` -> `nandFwWrite` `VA 0x400c704c`), wait for completion (`status == 1`), then immediately read back NAND `FW1` via `rsvfwr` + `write D:\X5_VERIFY.BIN` before powering off and verify `SHA-256(X5_VERIFY.BIN) == 2c02b713...07d805d` (if mismatch, re-run `rsvfww` with stock `FW1.BIN` while still booted).

**Single-slot `FW1` precision & Path 2B vs 2A trade-off:** `rsvfww` executes its dual-slot `fw[0]` + `fw[1]` path (`VA 0x403008ec..0x4030095c`) only when `strncmp(buf + 0xa0, "Sunplus nand loader II", 22) == 0` (`VA 0x403008c8..0x403008e4`). On `X-HF1`, `dram_code.bin[0xa0..0xb5]` is all `0x00` and `fw[0x02c]` (`FW2_offset`) is `0`, so `rsvfww` writes single-slot `FW1` (`fw[0]`) only and does not apply `CardUpdate`'s transactional `damage/restore FW1 checksum1` bracket or built-in retry loop. **Warning — RSV header checksum zeroing:** `rsvfww` also zeroes `fw1.checksum1` and `fw1.checksum2` in the NAND RSV headers instead of computing and committing valid checksums like `CardUpdate`, so a subsequent Stage-1 `ISP` boot or partial write cannot rely on `CardUpdate`'s checksum-guarded rollback semantics; accordingly, `x.5 stage` and `x.5 install` gate `--mode path2a` behind the explicit hidden `--unsafe-expert-rsvfww` flag (and the Web app never exposes Path 2A). Conversely, Path 2A touches ~14.2 MiB of NAND instead of ~158 MiB and never rewrites `A:`/`B:`. **Path 2B is the default recommended persistent path** because its transactional checksum invalidation guarantees clean entry into Stage-1 `ISP` `D:\firmware.brn` recovery on any mid-write power loss; both paths keep Stage-1 `ISP` 100% untouched.

### 4.4 Exact `SUNP BURN FILE` `fw+0x1fc` Checksum Proof

`CardUpdate` (`VA 0x405efdf0..0x405efed8`, `fw+0x095d3b10..0x095d3bf8`) and Stage-1 `ISP` (`ISP VA 0x40018400..0x40018418`, `fw+0x00018600..0x00018618`; error string `"BRN file chksum err:%08x\n"` @ `ISP VA 0x4009482c`, `fw+0x00094a2c`, referenced @ `0x40019314`) sum the entire `.brn` image (`[0 .. total_brn_size)`, `total_brn_size = *(u32*)(fw + 0x10) = 0x09e1d16a`) in chunks using `VA 0x40057d68..0x40057dc8` (`fw+0x0903ba88..0x0903bae8`):

- Full 32-bit words `i = 0 .. floor(N / 4) - 1` (`0 .. 41,448,537`, covering `0x00000000..0x09e1d168`) are accumulated modulo `2^32` as little-endian `u32` (`ldr r5, [r12], #4; add r0, r0, r5` @ `0x40057d88..0x40057d8c`).
- Remaining tail bytes `b = 4 * floor(N / 4) .. N - 1` (`0x09e1d168..0x09e1d169`, bytes `ff ff` -> `0x0000ffff`, equivalent to zero-padding `buf` to a 4-byte multiple) are accumulated as `byte[b] << (8 * (b & 3))` (`0x40057dac..0x40057dc4`).
- At `VA 0x405efec0`: `cmp r8, #0; beq ok` — otherwise logs `"BRN file chksum err:%08x\n"` (`0x405efec8`) and aborts with error `9` (`0x405efed8`) before touching NAND.

For any set of 4-byte-aligned word replacements `(off_k: old_k -> new_k)` in `[0 .. 0x09e1d168)` (disjoint from `0x1fc`), the exact new checksum word is:

```text
new_ck = (old_ck - sum_k (new_k - old_k)) mod 2^32
```

All verified `Ver.2.00` configurations (every row sums to exact `0x00000000` over `0x09e1d16a` bytes):

| Variant | Word Edits (`fw+off: old -> new`) | `fw+0x1fc` (`u32` LE) | Zero-Padded `u32` Sum | `DRAM CODE` (`14,910,464` B) SHA-256 |
|---|---|---|---|---|
| **Stock `.brn`** (also `D:\firmware.brn` unbrick image) | *(none — stock `FPUPDATE.DAT[0:0x09e1d16a]`)* | `0x03b263c0` | `0x00000000` | `80350bd2bc37b4ce985742ff85a747f7c7ad1ed9be401534ba57ac3262f1d923` |
| **`V1` (`v2.0.0-x.5.2` unified default, `v2.0x00.0x06`)** | 17 disjoint `DRAM CODE` hunks (`4,588` B span / `3,531` B non-equal, `0` B in `ISP`/`DRAMPAR`/`HDR3`/`RES`): 13 × 4-B hooks + `C1` `816/1,248` B @ `0x4093db20` (`fw+0x09921840`) + `C2` `1,120/1,120` B @ `0x40c11480` (`fw+0x09bf51a0`) + `C3` `1,588` B @ `0x40ad8d00` (`fw+0x09abca20`) & `C3B` `1,012` B @ `0x40ad9400` (`fw+0x09abd120`); full `.brn` `ae12b6cd670a28ac10d751a1a9cf8908f16dd9b916d810275d63cd1d6cdc8f01` | **`0xa7c2964c`** | `0x00000000` | `434971d8fb43808ab5ef5d7ea3fec1246f0f72285c4db2c28ee10ee83e0e04a9` |
| **`V1` (`--bump-subversion`, `v2.0x00.0x07`)** | `V1` + `0x08fe46c0: 0x57484036 -> 0x57484037`; full `.brn` `af65e25e5edf86705127a86421718097c2c3deb4deae037a34c5a502def0a6d5` | **`0xa7c2964b`** | `0x00000000` | `dbad1a98d49f8e3f7c1285cdab62792dd6676b8af950a2828bafb310aeb6e5f8` |
| **`P1` (legacy diagnostic, `v2.0x00.0x06`)** | `0x0911003c: 0xe58130ec -> 0xe581c0ec` | **`0x03b1d3c0`** | `0x00000000` | `2c02b71322be2f1dd147ae74b07af05d2b4ba162b417c446a5798532e07d805d` |
| **`P1` (`--bump-subversion`, `v2.0x00.0x07`)** | `0x0911003c: 0xe58130ec -> 0xe581c0ec`, `0x08fe46c0: 0x57484036 -> 0x57484037` | **`0x03b1d3bf`** | `0x00000000` | `9a45f34e0615dd8e645b9edd745d718b2a103b0503cc2e8a9671f65890a2f424` |
| **`P2` (alt main-`.RAW`, `v2.0x00.0x06`)** | `0x09178d24: 0x0a000004 -> 0xe1a00000` | **`0x2c1263c4`** | `0x00000000` | `f1d10f83eb49ec60197d1043e31df710879a581dd114978514d4033c94b36a30` |
| **`P2` (`--bump-subversion`, `v2.0x00.0x07`)** | `0x09178d24: 0x0a000004 -> 0xe1a00000`, `0x08fe46c0: 0x57484036 -> 0x57484037` | **`0x2c1263c3`** | `0x00000000` | `9fe415ca49855ba75011d8ad8696a295dcfed80356965ec85897ed2d1dfceb11` |

*(Note: `fw[0x00000000..0x09e1d168]` sums to `0xffff0001` mod `2^32`, and adding the 2-byte tail `0x0000ffff` at `0x09e1d168..0x09e1d169` yields exact `0x00000000`.)*

### 4.5 Planned Host CLI Interface Contract (`x5` & `raw2dng`)

```text
x5 verify-fw   <FPUPDATE.DAT>
x5 prepare-sd  --sd <mount> [--enable-test] [--recovery-brn <FPUPDATE.DAT>]
x5 try-raw     [--enable | --disable] [--transport apitest|uvc]
x5 backup      --sd <mount> --out <host_dir> [--verify-only]
x5 build-image --fw <FPUPDATE.DAT> --backup <manifest.json> --mode 2b|2a \
               [--patch p1|p2] [--bump-subversion] --out <path>
x5 install     --mode 2b|2a --backup <manifest.json> --sd <mount>
x5 raw2dng     <DSCFxxxx.RAW | dir> [--jpg <DSCFxxxx.JPG>] [--dak <DSCFxxxx.DAK>] \
               [--lsc <LSCIQ.BIN>] [--leniq <LENIQ.BIN>] [--warp] [--compress] [-o <out>]
```

All subcommands MUST be idempotent: re-running `try-raw`, `backup`, `build-image`, or `raw2dng` produces identical state/artifacts; `build-image` and `install` refuse to run without a passing `backup-manifest.json` (no `--skip-backup` or `--force` flag exists).

---

## 5. Safety & Reversibility Proof

### 5.1 Formal Safety Invariants

Every tier and subcommand of `x.5` preserves six hard invariants:

- **`I1` — Stage-1 `ISP` & `DRAMPAR3` Integrity:** Neither Tier 0, Tier 1, Path 2B (`CardUpdate` @ `VA 0x405efddc`), nor Path 2A (`rsvfww` @ `VA 0x40300814`) ever erases or writes the NAND Stage-1 `ISP` bootloader or boot-strap blocks; `DRAMPAR3` is untouched on NAND by Path 2A and rewritten (with read-back verification) using identical stock-verified bytes by Path 2B (`VA 0x405f13ec..0x405f15f4`); and `x5 build-image` asserts byte-for-byte identity of Stage-1 `ISP` (`fw+0x00000200..0x000a2c00`), `HDR1`, `HDR2`, `RES A`, `RES B`, `firstburn`, `HDR3`, and `DRAMPAR3`. Consequently, the camera's immutable root-of-recovery (`ISP VA 0x40000d04 -> 0x40000eb8 -> 0x4000fc70`) is always intact.
- **`I2` — Dual-Redundant Per-Camera Calibration Preservation:** Every per-unit factory file (`21` `HDR3` paths — including `COLDDATA.BIN` inside `HDR3[00]` `A:\RO_RES\COLD.BIN` — plus copy-if-present standalone `COLDDATA.BIN` and `BADPIX.BIN`) is (1) copied twice and SHA-256-verified to off-camera storage in Tier 1 before any Tier-2 image can be built or installed, and (2) preserved untouched on NAND (Path 2A) or backed up and read-back-verified via `?:/IBACKUP` by stock `CardUpdate` (Path 2B, with any standalone VFS override restorable from Tier 1).
- **`I3` — Persistent Cryptographic Update Chain Integrity:** `/etc/.bpub.pem` (in SquashFS) and `VerifyOtaFw` (`VA 0x40583fc0` in flash `DRAM CODE`) are never modified on NAND. Path 2B's 2-instruction `VerifyOtaFw` bypass lives solely in volatile DRAM for a single session and vanishes on reboot, ensuring any standard official Fujifilm-signed `FPUPDATE.DAT` verifies and installs identically to a factory camera.
- **`I4` — Exact Diff & Checksum Closure:** `x5 build-image` enforces an exact single-version allowlist (`SHA-256 == 3c1c6629...df755d68`), modifies at most one 4-byte instruction word in `DRAM CODE` (plus optional 1-byte `'6'->'7'` at `fw+0x08fe46c0` and 4-byte `brn_checksum` at `fw+0x1fc`), verifies every remaining byte out of `165,794,154` is identical to stock, and proves `sum_u32_padded == 0x00000000` plus post-copy SD read-back SHA-256 equality.
- **`I5` — Transactional Flash Commit (Path 2B):** `CardUpdate` checks `brn_checksum` (`VA 0x405efec0`) before any erase, marks `FW1` invalid (`damage FW1 checksum1 %04x -> %04x`, `VA 0x405f01d0`, adding `+2` to `checksum1` at `0x405f01cc`) before modifying `FW1`, read-back-verifies every written partition (`disk image`, `rawC`, `fw1`, `dram param`) and every restored `HDR3` file, keeps the damaged checksum on unrecoverable failure (`keep damaged FW1 checksum`), and writes `restore FW1 checksum1 %04x` (`VA 0x405f1810`) only after all stages pass. No partial `FW1` image can ever have a valid `checksum1` and be booted.
- **`I6` — Zero Shellcode / Bounded Protocol Inputs:** Zero injected code or binary trampolines execute in capture or boot paths; all USB EP0 packets strictly obey `1 <= L <= 127` (`wValue = 0`), `1 <= L <= 58` (`wValue = 1` / `wifi cmd`, respecting the 64-byte `param[64]` stack buffer at `VA 0x406185f0..0x406186d0`), and `1 <= len(<tok>) <= 61` (`wifi linux 5 <tok>`), zero trailing NUL, synchronous `0xC0`/`0x0049` `(Inputlen == 0 && status == 1)` gating, and explicit `l` width + `dcachewb` on Path 2B RAM writes.

### 5.2 Mandatory Installer Pre-Flight Gates (`G1`–`G8`)

`x5 install` MUST abort before issuing any state-changing command if any gate fails:

| Gate | Check | Verification Oracle |
|---|---|---|
| **`G1` Stock Firmware Match** | User-supplied `FPUPDATE.DAT` is exact `X-HF1` `Ver.2.00` | `size == 165,795,434` and `SHA-256 == 3c1c6629...df755d68` |
| **`G2` Live Camera Version Match** | Connected camera's NAND `FW1` equals stock `Ver.2.00` `DRAM CODE` | `SHA-256(FW1.BIN) == 80350bd2...2f1d923` (`14,910,464` B) |
| **`G3` Tier-0 Validation Passed** | At least one valid `DSCFxxxx.RAW` captured on this body in Tier 0 | `EOF[-512:-504] == "{iCatCh}"`, `size == even_w * buf_h * 2 + 512`, `raw2dng` exit `0` |
| **`G4` Tier-1 Backup Verified** | Off-camera `backup-manifest.json` present, camera-bound, two-pass hash-clean | Mandatory `A:\RO_RES\COLD.BIN` (containing valid `1,024`-B `COLDDATA.BIN` @ `+0x80`) + all other present `HDR3` files + copy-if-present standalone `COLDDATA.BIN`/`BADPIX.BIN` + `FW1.BIN` + `mtd*` digests match; recovery `firmware.brn` (`8ccf3478...37eca6bb`) staged on host |
| **`G5` Diff & Stage-1 Audit** | Patched output differs from stock exclusively at allowlisted offsets | Byte-by-byte diff set `== {0x1fc, patch_off[, 0x08fe46c0]}`; `ISP` SHA-256 `== 4bdcdb06...f4048976` |
| **`G6` Checksum & SD Read-Back** | Full `.brn` checksum is zero and physical SD file survived write/flush | `sum_u32_padded(brn) == 0x00000000`; `fsync` + cache-dropped SD read-back SHA-256 `== expected` |
| **`G7` Power & Storage Headroom** | Battery `>= 80%` (user-confirmed + telemetry where readable) and SD free space `>= 512 MiB` beyond image | Abort on `< 80%` battery or low free space |
| **`G8` Protocol & Cache Readiness** | Path 2B started from fresh boot (target code I-cache-cold); each EP0 write acked | `0xC0`/`0x0049` `status == 1 && Inputlen == 0` after each `w l` and `dcachewb` |

### 5.3 Failure-Mode, Brick-Risk & Recovery Matrix

| Stage / Fault Scenario | What Happens in Firmware | Brick Risk | Recovery Procedure (Zero Teardown) |
|---|---|---|---|
| **Slide-switch polarity mismatch** at `BootKey` power-on | `(BootKey & 0x00300002) != 0x00300002`; boots normal `[PLAY]` check or normal UI (`0x405174fc`) | **None (0%)** | Power off; test remaining `(STILL/MOVIE) × (FLASH)` position pair (§7.1). |
| **0-byte or missing `EnableTest.txt`** | `CheckEnableTestTxt` (`0x40521984`) returns `0`; enters normal `[PLAY]` mode | **None (0%)** | Write `>= 1`-byte `"1\n"` to `D:\EnableTest.txt` and retry. |
| **USB disconnect or malformed `0xC2` packet** in Tier 0 / Tier 1 / pre-burn Path 2B | `HCEDebugMsg` sets `status = 2` or leaves volatile RAM partially poked; 0 NAND writes occurred | **None (0%)** | Power-cycle camera -> volatile DRAM resets cleanly to stock. |
| **SD card full or removed during `DSCFxxxx.RAW` capture** | `icatImgFileWrite` (`0x401a21f4..0x401a2288`) fails open/short-writes on `D:`; releases `semaIcatImgFile` (`0x401a2418`); NAND untouched | **None (0%)** | Insert/free SD card; `raw2dng` rejects truncated `.RAW` via exact size + `{iCatCh}` check. |
| **Wrong firmware version on camera** (e.g., `Ver.1.20`, `Ver.1.30`, or future `Ver.2.10`) | Hard-blocked at gates `G1` & `G2` before any RAM poke or flash write (different VAs would otherwise misfire) | **None (0%)** | Update camera to official `Ver.2.00` first, then run Tier 0 -> Tier 1 -> Tier 2. |
| **Corrupted SD card / bit flip in Path 2B `D:\FPUPDATE.DAT`** | Caught pre-eject by `G6`; if corrupted later on card, `CardUpdate` full-file `brn_checksum` (`0x405efec0`) fails with `"BRN file chksum err"` **before** any erase/write | **None (0%)** | Re-write `D:\FPUPDATE.DAT` onto a healthy in-camera-formatted SD card. |
| **Bad `fw+0x1fc` checksum** | Blocked by `G6`; also rejected read-only by `CardUpdate` (`0x405efec0`) and Stage-1 `ISP` (`0x40018400..0x40018418`) | **None (0%)** | Rebuild image with `x5 build-image` (recomputes `fw+0x1fc`). |
| **Reboot before triggering `SET UP -> VERSION UP`** in Path 2B | Volatile RAM stubs at `0x40583fc0` and `0x4048622c` reset; stock `VerifyOtaFw` rejects unsigned `D:\FPUPDATE.DAT` with update error, 0 NAND writes | **None (0%)** | Re-apply the 5 Path 2B RAM commands and trigger `SET UP -> VERSION UP` without rebooting. |
| **I-cache stale line on `VerifyOtaFw`** (user ran Version Up check earlier in same boot) | Stale stock `VerifyOtaFw` runs and cleanly rejects unsigned `D:\FPUPDATE.DAT`; 0 NAND writes | **None (0%)** | Cold power-cycle (`G8`), re-send the 5 RAM commands, run `SET UP -> VERSION UP`. |
| **Power loss or NAND error mid-write during Path 2B `CardUpdate`** | `FW1` `checksum1` is in damaged state (`0x405f01d0` / `keep damaged FW1 checksum`); Stage-1 `ISP` is untouched (`I1`). Next boot logs `"no FW\n"` (`ISP VA 0x40000d04`) and enters automatic `D:\firmware.brn` recovery (`ISP VA 0x40000eb8 -> 0x4000fc70`) | **Recoverable via SD (no teardown)** | Run §5.5 `D:\firmware.brn` SD recovery with charged battery; then verify/restore any `HDR3` files from Tier-1 backup if `?:/IBACKUP` was interrupted mid-`RES A`/`B` write. |
| **Power loss mid-write during Path 2A `rsvfww`** | Single-slot `FW1` partially written (fails `FW1` `checksum1` at Stage-1 `ISP` boot); Stage-1 `ISP`, `RES A`, `RES B`, and all 21 `HDR3` files remain 100% untouched | **Recoverable via SD (no teardown)** | Run §5.5 `D:\firmware.brn` SD recovery (`A:`/`B:` calibration already intact + backed up in Tier 1). |
| **Read-back mismatch after Path 2A `rsvfww` (camera still powered)** | Detected immediately by `rsvfwr` + `write` verification while ThreadX is still running in DRAM | **Recoverable in-session** | Re-flash stock `D:\X5_BACKUP\NAND\FW1.BIN` via `rsvfww` before powering off; fallback is §5.5. |
| **Runtime bug after boot on patched `DRAM CODE`** | `Patch P1` changes only `saveRaw`'s initial scalar value (`0 -> 3`), already exercised in Tier 0 (`G3`); stock `[PLAY] + Power` updater runs prior to any still capture | **None (0%)** | Run 1-step stock `FPUPDATE.DAT` `[PLAY] + Power` revert (§5.4), or send `raw 0` via `Clbt`. |
| **Accidental official Fujifilm firmware upgrade over `x.5`** | Stock `VerifyOtaFw` + `/etc/.bpub.pem` verifies official `FPUPDATE.DAT` and cleanly overwrites `FW1` with stock firmware while preserving all 21 `HDR3` files | **None (0%)** | Camera is cleanly reverted to official stock firmware with zero conflict. |

### 5.4 One-Step Reversibility to 100% Factory Stock (No Computer Software Required; Statically Verified Pre-Hardware)

Because `I1`, `I2`, and `I3` leave Stage-1 `ISP`, `/etc/.bpub.pem`, flash `VerifyOtaFw`, all 21 `HDR3` calibration/user files, and `COLDDATA[0x6a]` in their exact factory state *(and `D:\XHALF.OFF` already disables all hooks without re-flashing)*:

1. Copy the unmodified official Fujifilm `Ver.2.00` `FPUPDATE.DAT` (`165,795,434` B, `SHA-256: 3c1c6629...df755d68`) to the root of an in-camera-formatted SD card (ensure `EnableTest.txt` and `firmware.brn` are absent, `STILL/MOVIE = STILL`, `FLASH = OFF`, battery `>= 80%`).
2. Hold **`[PLAY]`** while powering on and confirm the standard Fujifilm firmware update prompt. (Always use **`[PLAY] + POWER ON`** — not the in-menu `FIRMWARE` updater — when reverting from a `V0` `--bump-subversion` `v2.0x00.0x07` install, because the in-menu path skips lower sub-versions whereas `[PLAY] + Power` at `VA 0x405ae054..0x405ae2ec` enforces no version floor, restoring stock `v2.0x00.0x06` cleanly whether Tier 2 used `v2.0x00.0x06` or `V0` `v2.0x00.0x07`, and even allowing downgrades to official signed `Ver.1.30` / `Ver.1.20` because `iab_check_version` @ `ELF VA 0x074f7c` has zero anti-rollback.)
3. After reboot, `FW1` SHA-256 is once again bit-for-bit identical to factory `80350bd2...2f1d923` and every present `HDR3` file plus recorded optional absences remains intact. **Note on persisted `L+RAW`:** `L+RAW` menu selection is stored in `B:\USER_RES\UISETUPO.BIN (+0x11e)` (not one of the 21 `HDR3` records, though user settings can persist across updates); switch `IMAGE SIZE` to `L`/`M`/`S` before reverting or run `SET UP -> USER SETTING -> RESET` afterward to clear the persisted byte cleanly. (If `COLDDATA[0x6a]` was ever left in `APITEST` mode from Tier 0, toggle `Clbt [14] USB MODE` back to stock or restore via hardened Path `R3` from `D:\X5_BACKUP\VFS\`.)

### 5.5 Automatic Stage-1 `ISP` `D:\firmware.brn` SD-Card Unbrick Recovery (Statically Verified Pre-Hardware)

If single-slot NAND `FW1` is ever left unbootable (for example, the battery is pulled mid-flash during Path 2B or Path 2A), untouched Stage-1 `ISP` (`fw+0x00000200..0x000a2c00`, `ISP VA 0x40000000`) executes an automatic, unsigned, zero-teardown recovery directly from the SD card:

1. **Trigger mechanism (`isp.bin` disassembly):**
   - `ISP VA 0x40000c84..0x40000ce8` (`fw+0x00000e84..0x00000ee8`) reads NAND boot strap `(*(u16*)0x10000058) & 0xe0 == 0x40` and attempts to load and verify NAND `FW1` (`ISP VA 0x4002bde8`, `0x4001be6c`).
   - When `FW1` fails `checksum1` (guaranteed on interrupted Path 2B by `damage FW1 checksum1` @ `VA 0x405f01d0`, and on incomplete Path 2A by partial payload), Stage-1 `ISP` emits `"no FW\n"` (`ISP VA 0x40000d04`, `fw+0x00000f04`) and falls through `ISP VA 0x40000d0c..0x40000d18` (copying `"D:\\firmware.brn"` from `ISP VA 0x4008f105`, `fw+0x0008f305`) into `ISP VA 0x40000eb8..0x40001060`.
   - It mounts SD1 (`ISP VA 0x40000ed8: bl 0x4000e5a4`), verifies `D:\firmware.brn` exists (`ISP VA 0x40000fec`) with `.brn` suffix (`0x40001010..0x40001038`), verifies the `"SUNP BURN FILE"` magic and `fw+0x1fc` additive-zero `u32` checksum (`ISP VA 0x40018400..0x40018418`, `fw+0x00018600..0x00018618`, logging `"BRN file chksum err:%08x\n"` @ `ISP VA 0x4009482c` on non-zero sum — zero RSA check), burns the full `.brn` image via `cardUpdate` (`ISP VA 0x4000fc70`, `fw+0x0000fe70`, call @ `0x40001048`), preserves `HDR3` files, and reboots (`ISP VA 0x40001054..0x40001060`).
2. **User recovery steps (zero tools beyond `head` / `x5 prepare-sd`):**
   - Prepare a **FAT32** SD card (`<= 32 GiB` MBR/FAT32 recommended for maximal early-bootloader compatibility) containing the exact truncated stock `Ver.2.00` `SUNP BURN FILE` at root as `firmware.brn`:
     ```sh
     head -c 165794154 FPUPDATE.DAT > firmware.brn
     sha256sum firmware.brn
     # Expected: 8ccf347810832a1ea9c8785768a0a234c19de21081f987c7dfb04b6a37eca6bb
     ```
     (Stock `fw+0x1fc = 0x03b263c0` already sums to `0x00000000`; zero patching is needed.)
   - Insert a fully charged NP-W126S battery and the FAT32 SD card, switch `POWER` on, and allow Stage-1 `ISP` to burn `firmware.brn` and reboot (allow 3–5 minutes without interrupting power).
   - Remove `firmware.brn` from the card, then optionally enter `Clbt` + USB-C (read-only) and verify every present `HDR3` file plus recorded optional absences (and `COLDDATA.BIN`) match the Tier-1 `backup-manifest.json` SHA-256s (restoring any mismatched file from `D:\X5_BACKUP\VFS\` via `cmd> copy`).

---

## 6. Offline `raw2dng` Conversion Specification (Adobe DNG 1.4)

### 6.1 Inputs & Validation

For each capture `DSCFxxxx.RAW`, `x5 raw2dng` consumes:

1. **Required — `DSCFxxxx.RAW`:**
   - Parse `trailer = file[len - 512 : len]`. Require `len > 512`, `trailer[0:8] == b"{iCatCh}"`, `trailer[0x0a] == 16` (16 bpp), `trailer[0x0b] == 0x12` (RAW), `trailer[0x09] in {0, 1, 2, 3}`, `byte_stride >= active_w * 2`, `byte_stride % 2 == 0`, `active_w > 0`, `active_h > 0`, `buf_h >= active_h`, and exact file length `len == byte_stride * buf_h + 512`. Reject on any violation.
   - Interpret `file[0 : byte_stride * buf_h]` as row-major little-endian `u16` grid of shape `(buf_h, byte_stride / 2)`, with active window `[0..active_h, 0..active_w)`.
2. **Optional — `DSCFxxxx.DAK` (Long Exposure NR dark frame):**
   - When present next to `DSCFxxxx.RAW` (or supplied via `--dak`) with identical `(byte_stride, buf_h, active_w, active_h, cfa_id)`, optionally subtract pixel-wise `max(0, raw[y,x] - dak[y,x] + black_pedestal)` prior to DNG write (controlled by `--subtract-dak`; default applies when `.DAK` matches and records provenance in `ImageHistory`).
3. **Optional (auto-discovered sibling) — `DSCFxxxx.JPG`:**
   - Extract EXIF/MakerNote fields: `DateTimeOriginal`, `SubSecTimeOriginal`, `OffsetTimeOriginal`, `ExposureTime`, `FNumber`, `ISOSpeedRatings` / `PhotographicSensitivity`, `ExposureBiasValue`, `ExposureProgram`, `MeteringMode`, `Flash`, `FocalLength` (`10.8 mm`), `FocalLengthIn35mmFilm` (`32 mm`), `LensModel`, `BodySerialNumber`, `Orientation`, `WhiteBalance`, Fujifilm Film Simulation / Grain tags (preserved in XMP sidecar/embedded XMP packet for non-destructive reference), and GPS IFD if tagged via XApp.
4. **Optional — Per-camera `LSCIQ.BIN` (from Tier-1 backup) & `LENIQ.BIN`:**
   - Encoded as non-destructive DNG 1.4 `OpcodeList2` (`GainMap`) and opt-in `OpcodeList3` (`WarpRectilinear`) so raw pixel values remain 100% untouched.

### 6.2 Bayer CFA, Orientation, Sample Scaling & Colorimetry

| DNG 1.4 Tag (Number) | Specified Value | Source & Notes |
|---|---|---|
| `DNGVersion` (`50706`) / `DNGBackwardVersion` (`50707`) | `[1, 4, 0, 0]` / `[1, 3, 0, 0]` | Baseline DNG 1.4 with `OpcodeList2`/`OpcodeList3` support |
| `Make` (`271`) / `Model` (`272`) / `UniqueCameraModel` (`50708`) | `"FUJIFILM"` / `"X-HF1"` / `"Fujifilm X-HF1"` | Matches stock EXIF and standard DCP profile lookup |
| `ImageWidth` (`256`) / `ImageLength` (`257`) | `even_w` / `buf_h` (e.g., `4864` / `3648`) | Stored un-rotated in native sensor row order to preserve 2×2 CFA alignment and zero pixel resampling |
| `DefaultCropOrigin` (`50719`) / `DefaultCropSize` (`50720`) | `[0, 0]` (or post-OB origin) / `[active_w, active_h]` | Excludes odd-width padding and any optical-black border measured in §7.1 (V3) |
| `Orientation` (`274`) | Propagated from paired `DSCFxxxx.JPG` rotated into portrait (`6` = 90° CW or `8` = 270° CCW for default vertical hold; verified in §7.1 (V3) against IMX283 vertical mount) | Displays natively as **`3648 × 4864`** 3:4 portrait without touching Bayer pixels |
| `PhotometricInterpretation` (`262`) | `32803` (CFA) | Single-plane linear Bayer mosaic |
| `SamplesPerPixel` (`277`) / `BitsPerSample` (`258`) | `1` / `16` | Uncompressed (`Compression = 1`) or lossless JPEG (`Compression = 7`, SOF3 16-bit 2-component predictor 1, `--compress`, ~45–55% size reduction, bit-exact) |
| `CFARepeatPatternDim` (`33421`) / `CFAPattern` (`33422`) | `[2, 2]` / mapped from `trailer[0x09]`: `0` (`GRBG`) -> `[1,0,2,1]`; `1` (`RGGB`) -> `[0,1,1,2]`; `2` (`BGGR`) -> `[2,1,1,0]`; `3` (`GBRG`) -> `[1,2,0,1]` | Verified from `VA 0x40af2234`, `0x4017f3fc`, and `ViewCB_RawData` switch `0x4049f16c..0x4049f1b4` (`0=R, 1=G, 2=B` per TIFF/EP) |
| `BlackLevelRepeatDim` (`50714`) / `BlackLevel` (`50715`) / `WhiteLevel` (`50717`) | Auto-detected from verified bit alignment, checking 16-bit MSB (`low4_or == 0` on native `4864×3648` 16-bpp frames or `low4_or == 0 && max_val > 4095`) **before** `max_val <= 4095` / `16383` so dark/lens-cap 16-bit MSB frames never misclassify as 12-bit or 14-bit. Defaults match X-HF1 factory OB (`200` @ `0x402cd9a0` / `0x4060f688`): 16-bit MSB `BlackLevel = [3200; 4]` (`200 << 4`), `WhiteLevel = 65520` (`65535` if `low4_or != 0`); 14-bit LSB `[800; 4]` / `16383`; 12-bit LSB `[200; 4]` / `4095` (overridable via `--black-level`/`--white-level`) | Matches native in-camera `v2.0.0-x.5.2` `C2` (`[3200; 4]` / `65520`); cross-checked against live Tier-0 dark + clipped frames in §7.1 (V3) |
| `CalibrationIlluminant1` (`50778`) / `2` (`50779`) | `17` (StdA, 2856 K) / `21` (D65, 6504 K) | Dual-illuminant DNG color model |
| `ColorMatrix1` (`50721`) / `ColorMatrix2` (`50722`) / `ForwardMatrix1/2` (`50964`/`50965`) | X-HF1 `Ver.2.00` ISP linear color characterization: StdA `CM1` `[0.9534,-0.2571,-0.2395; -0.7079,1.7626,0.0422; -0.1655,0.2797,0.5655]`, D65 `CM2` `[0.6110,-0.0749,-0.1132; -0.5919,1.5361,0.0243; -0.3582,0.5374,0.3915]`, D50 `FM1 = FM2` `[0.7372,-0.0421,0.2691; 0.2832,0.6350,0.0818; 0.2085,-0.7058,1.3222]` (`M_sRGB->D50 * CCM_PROVIA`, row sums `[0.9642, 1.0000, 0.8249] = D50`, median `ΔE00 = 0.0032`), plus `ProfileName` (`50936`) `"Fujifilm X half"`, `ProfileEmbedPolicy` (`50941`) `0`, and active Film Simulation `AsShotProfileName` (`50934`) across all 13 X half Film Simulations (live RAM `0x40e65930` / `+3` in-camera, MakerNote `0x1401` color + `0x1003` monochrome/sepia offline) | Non-destructive in both native in-camera `DSCFxxxx.DNG` (`StripOffsets = 81,920`, `35,569,664` B, `BlackLevel = [3200×4]`, `WhiteLevel = 65520`) and offline `raw2dng` |
| `AsShotNeutral` (`50728`) | Live still ISP WB gains in-camera (`0x40d65480` via `[0x40d65424]`); paired `DSCFxxxx.JPG` Fujifilm WB metadata offline; fallback D65 neutral `[0.3825, 1.0000, 0.6232]` | Per-shot white balance preservation |
| `OpcodeList1` (`51008`) | Optional `FixBadPixelsList` (Opcode ID `5`) from backed-up `A:\RO_RES\DEFTPXL0.BIN` / `BPCAP.BIN` | Non-destructive factory hot/dead pixel masking |
| `OpcodeList2` (`51009` / `0xC741`) | Four per-CFA-phase `80 × 60` big-endian `GainMap` opcodes (Opcode ID `9`, `77,172` B): decoded live from resident `BOOTLIQ:LSCIQ1.BIN` (`VA 0x40a64080`, `DAT0` @ `0x40a640c0`, `fw+0x09a47da0`) with per-shot aperture scaling `LSC_GAIN = (85 - curAvEntry)%` (`0x40d648d4`, `f/2.8..f/11`) in-camera, or from `LSCIQ.BIN` / `BOOTLIQ:LSCIQ1.BIN` offline (§6.3) | Applied after linearization/black subtraction, before demosaicing |
| `OpcodeList3` (`51022` / `0xC74E`) | Three-plane big-endian `WarpRectilinear` (Opcode ID `1`, `184` B) encoding the FUJINON 10.8mm f/2.8 rectilinear distortion and lateral chromatic aberration model (`LDC0+CA0` in-camera and `--warp` default offline, or fitted from `A:\RO_RES\IQ\LENIQ.BIN`, §6.4) | Applied post-demosaic; matches stock JPEG distortion & lateral CA while keeping uncropped linear Bayer pixels untouched |

### 6.3 `FIF1` & `LSCIQ.BIN` -> DNG `OpcodeList2` `GainMap` Specification

Both `A:\RO_RES\IQ\LSCIQ.BIN` (`615,744` B, stock template `SHA-256: b37e0fc1b68cb8cc18d7b76fd17e651161632af1727609d5320998c879ac6c64`) and `A:\RO_RES\IQ\LENIQ.BIN` (`104,768` B, `SHA-256: 4e309b56022e0217832d6943ec375006a4a3c79541faaed6eed6bc0588ed465a`) use iCatch's `FIF1` archive format:

- **Header (`0x00..0x0f`):** `00 00 f6 13 00 00 ff ff` + ASCII `"FIF1"` (`+0x08..+0x0b`) + `u32 entry_count` (`+0x0c`; `16` in `LSCIQ.BIN`, `12` in `LENIQ.BIN`).
- **Directory (`0x10 .. 0x10 + 16 * entry_count`):** `16`-byte records `{ char name[12]; u32 size; }`, zero-padded to a 64-byte (`0x40`) boundary (`0x140` in `LSCIQ.BIN`, `0x100` in `LENIQ.BIN`). Consecutive member payloads are each padded/aligned to `0x40` bytes (`(size + 0x3f) & ~0x3f`).
- **`LSCIQ.BIN` members (16 × `0x9640` = `38,464` B each):** `LSCAAN0.BIN`..`LSCAAN12.BIN` (`13` per-unit shading tables, `4864 × 3648` domain; filled with uniform placeholder `0x6FFE` in the stock `FPUPDATE.DAT` template and populated per camera during factory calibration, preserved by `HDR3[14]`) plus `LSCIQN1.BIN`..`LSCIQN3.BIN` (`3` nominal aperture-indexed optical shading tables, `4608 × 3456` domain).
- **Member structure (`6500` block `0x0020`, `38,464` B):**
  - `+0x00..+0x17`: `"6500"`, `u16 block_id = 0x0020`, `u16 ver = 0x0001`, flags, `u32 body_len = 0x9628` (`38,440`), `u32 checksum`.
  - `+0x18..+0x37`: `"PAR0"`, `u32 par_len = 0x18` (`24`), `u16 grid_w = 80` (`0x50`), `u16 grid_h = 60` (`0x3c`), `u16 ref_w`, `u16 ref_h`, `u8 = 1`, `u8 = 1`, `u16 mantissa_bits = 12` (`0x0c`), `u16 act_w`, `u16 act_h`, 8 zero bytes.
  - `+0x38..+0x963f`: `"DAT0"`, `u32 dat_len = 0x9600` (`38,400`), followed by `80 × 60 × 4 = 19,200` little-endian `u16` gain samples (4 interleaved Bayer-channel gains `[c0, c1, c2, c3]` per `(col, row)` node, with `c1 ≈ c3` green pair and `c0`/`c2` red/blue).
  - **16-bit unsigned `(4e, 12m)` bias-7 minifloat encoding:**
    ```text
    gain(v) = (1.0 + (v & 0x0FFF) / 4096.0) * 2.0^(((v >> 12) & 0x0F) - 7)
    ```
    Unity `1.0000×` is `0x7000` (`28,672`); template placeholder `0x6FFE` (`28,670`) decodes to `0.99976×` (detected and skipped automatically so uncalibrated template files are never misapplied); `LSCIQN3.BIN` spans `0x7000..0x79A9` (`1.0000×..1.6038×`), while wide-open `LSCIQN1.BIN`/`LSCIQN2.BIN` span `0x7000..0xAFFF` (`1.0000×..15.9980×`, smooth across `0x7xxx -> 0x8xxx -> 0x9xxx -> 0xAxxx`, clamping extreme pre-LDC corners — capped by a configurable `--max-lsc-gain`, default `4.0`, to avoid amplifying corner noise outside the corrected image circle).

**Translation to DNG 1.4 `OpcodeList2`:** Emit 4 `GainMap` opcodes (Opcode ID `9`, DNG spec version `1.3.0.0`, `flags = 1` optional), one per 2×2 Bayer phase `(Top, Left) in {(0,0), (0,1), (1,0), (1,1)}` with `RowPitch = 2, ColPitch = 2, Planes = 1, MapPointsV = 60, MapPointsH = 80`, `MapSpacingV = 1 / 59, MapSpacingH = 1 / 79`, mapping `(ref_w, ref_h)` centered onto `(active_w, active_h)` and writing big-endian IEEE-754 `f32` gains (selecting the per-unit `LSCAAN*` table matched by EXIF aperture/CCT when calibrated — whose `5472 × 3648` reference frame covers any `<= 5472 × 3648` active crop — else falling back to `LSCIQN1..3.BIN` matched by EXIF `FNumber`, resampled with edge-clamped border extension across the full `[0, 0, active_h, active_w]` box when `ref_w < active_w` or `ref_h < active_h`, e.g., `4608 × 3456 < 4864 × 3648`, so outer pixels never drop to an abrupt `1.0×` step per DNG 1.4 §7). Confirm exact `[c0..c3]` <-> `(R, Gr, B, Gb)` channel permutation against a flat-field Tier-0 frame in §7.1 (V3).

### 6.4 `LENIQ.BIN` -> Optional DNG `OpcodeList3` `WarpRectilinear`

Because `storeSaveRawFile` captures the linear Bayer frame prior to `sp5k` geometric lens-distortion correction (LDC) and lateral chromatic aberration (CA) compensation, raw images preserve the full native field of view of the 10.8 mm f/2.8 lens (including barrel distortion at the corners). `A:\RO_RES\IQ\LENIQ.BIN` packs 12 `6500`-format tables: `CA1..3.BIN` (block `0x0021`, `1,280` B each, `4608 × 3456`), `CFC1.BIN` (`288` B), `LDC1..3.BIN` (block `0x0037`, `4,544` B each, `40 × 28` 2D displacement grid over `4608 × 3456`, `DAT0 = 0x1180` = `4,480` B), `LDCW1..3.BIN` (`2,624` / `3,584` / `3,584` B), and `LSCIQ2..3.BIN` (`38,464` B each). When `--warp` is passed, `raw2dng` fits a 3-plane radial polynomial `(k_r0..k_r3)` per RGB plane from the focus/aperture-matched `LDC` + `CA` tables and embeds a non-destructive `OpcodeList3` `WarpRectilinear` (Opcode ID `1`, `flags = 1` optional) that DNG processors can toggle between 0% (full sensor) and 100% (matching stock JPEG geometry).

### 6.5 Embedded Metadata & Integrity Self-Check

Before finalizing each `.dng`, `raw2dng` verifies: (1) valid TIFF header, sorted IFD tags, and in-bounds strip offsets/byte counts; (2) bit-exact pixel round-trip when decoding the written strip(s) back to `(active_h, active_w)` `u16` (unless `--subtract-dak` was applied, in which case it matches the dark-subtracted buffer); and (3) `RawDataUniqueID` (`50781`) set to the truncated SHA-256 of the source `.RAW` file and `OriginalRawFileName` (`50827`) set to `DSCFxxxx.RAW`.

---

## 7. Non-Destructive Hardware Validation Checklist & Roadmap

### 7.1 Staged On-Camera Validation Protocol (Strictly Ordered)

Every check in Phases V1–V4 performs **zero code-flash writes** and must pass before Phase V5 is attempted:

- [ ] **V1 — Read-only `Clbt` entry & switch polarity (0 NAND writes):** Format a dedicated SD card in-camera; confirm stock firmware version reports `Ver.2.00`; write 2-byte `"1\n"` to `D:\EnableTest.txt`; set `STILL/MOVIE = MOVIE` and `FLASH = ON`, hold `[PLAY]`, and power on. Confirm `Clbt` screen appears (if not, test the remaining 3 `(STILL/MOVIE, FLASH)` pairs and record the exact physical label polarity in this spec). Verify that deleting `EnableTest.txt` and rebooting enters normal retail mode identically to stock.
- [ ] **V2 — USB-C `2aad:6500` EP0 `0xC2`/`0xC0` & Linux `root` read-only proof (0 NAND writes):** In `Clbt`, plug USB-C; confirm `2aad:6500` enumeration (and record descriptor dump); send `0xC2` (`wIndex = 0x100D, wValue = 0`) `"wifi linux 1"`, verify `0xC0` (`wIndex = 0x0049, wLength = 1024`) transitions to `Inputlen == 0 && status == 1`; wait 5 s; send the two `<= 58`-B `wValue = 1` `/media/diskd` mount packets (`"mkdir -p /media/diskd"` `21` B, then `"/usr/sbin/ampmount -o direct_rw -o disk=D /media/diskd &"` `56` B, §3.4) and wait 1 s; send two `<= 58`-B `wValue = 1` probe packets: `"id >/media/diskd/v2.txt"` (`23` B `<= 58` B) and `"cat /proc/mtd /proc/meminfo >>/media/diskd/v2.txt;sync"` (`54` B `<= 58` B); confirm `uid=0(root)`, exact MTD partition map, and exact free physical DRAM address window for `rsvfwr`. Also validate `Path 1B` UVC `CS = 0x1C` fallback and Linux bridge #2 (`wifi linux 5`).
- [ ] **V3 — Tier-0 RAM-only sidecar `.RAW` across all shooting modes (0 code-flash writes):**
  - First in pure `Clbt` (0 writes anywhere): send `"raw 1"` -> trigger capture -> confirm `DSCFxxxx.RAW` + 512-byte `{iCatCh}` trailer on SD; confirm power-cycle clears `saveRaw` to `0`.
  - Next in retail UI (after backing up `COLD.BIN` + `COLDDATA.BIN` and toggling `Clbt [14] USB MODE`): send `"raw 1"`, unplug USB-C, and capture: (a) standard 3:4 still across multiple Film Simulations, ISOs (base..max), and apertures; (b) lens-cap dark frame (for per-CFA `BlackLevel`); (c) clipped highlight frame (for exact `WhiteLevel` and 12-bit LSB vs MSB alignment in `BAYER_16_BIT`); (d) evenly lit flat-field frame (for `LSCIQ.BIN` per-unit vs `LSCIQN1..3` channel permutation and `GainMap` accuracy); (e) architectural grid target (for `LENIQ.BIN` `WarpRectilinear` fit); (f) Long Exposure NR frame (confirming paired `DSCFxxxx.RAW` + `DSCFxxxx.DAK`); (g) Film Camera Roll mode; (h) 2-in-1 diptych mode; (i) rapid back-to-back shots (measuring UHS-I write latency and buffer behavior); and (j) `"raw 0"` live disable. Confirm paired `DSCFxxxx.JPG` files and camera playback are 100% unaffected.
- [ ] **V4 — Full Tier-1 backup & stock identity verification (0 NAND writes):** Run `x5 backup` (two-pass VFS backup of all 21 `HDR3` files + `COLDDATA.BIN` + `BADPIX.BIN` + `LENIQ.BIN`, live NAND `FW1.BIN` via `rsvfwr` + `write`, full `/dev/mtd*` images, and staged `165,794,154`-B `firmware.brn` on a separate FAT32 recovery SD card). Confirm `SHA-256(FW1.BIN) == 80350bd2...2f1d923`, confirm on-camera Stage-1 `ISP` MTD image matches `4bdcdb06...f4048976` (and inspect live `bootparam` bytes `0xb7..0xc0`), and inspect live per-camera `LSCIQ.BIN` `LSCAAN0..12.BIN` gains. Validate `raw2dng` DNGs in Adobe Camera Raw/Lightroom, darktable, and RawTherapee.
- [ ] **V5 — Optional Tier-2 persistent install (`Patch P1`, Path 2B) & full round-trip stock revert:** With all `G1`–`G8` green and battery `>= 80%`, build and SD-verify Path 2B `FPUPDATE.DAT` (`fw+0x1fc = 0x03b1d3c0`), apply the 5 RAM commands on a cold boot, unplug USB-C, execute `SET UP -> VERSION UP`, restore `COLDDATA[0x6a]` to stock (`low nibble == 8`), delete `EnableTest.txt` and `FPUPDATE.DAT`, and verify persistent cold-boot `DSCFxxxx.RAW` capture and `HDR3` calibration identity. Finally, run the 1-step official signed `FPUPDATE.DAT` `[PLAY] + Power` restore (§5.4) and re-dump `FW1.BIN` to prove bit-exact factory restoration (`80350bd2...2f1d923`).

### 7.2 Implementation Roadmap

| Milestone | Scope | Exit Gate |
|---|---|---|
| **M0 — Specification (`SPEC.md`)** | Architecture, zero-teardown protocol, 4-byte `Patch P1`/`P2` derivation, safety invariants, reversibility & unbrick proof, `raw2dng` DNG 1.4 contract | 100% of binary constants mechanically verified against `Ver.2.00` `FPUPDATE.DAT` (`0` discrepancies) |
| **M1 — Read-Only Host Core (`verify-fw`, `prepare-sd`, `try-raw`, `backup`)** | Cross-platform Rust CLI (`rusb`/libusb EP0 `0xC2`/`0xC0` + UVC `CS=0x1C`), strict length/NUL/status guards, Tier-0 toggle, two-pass Tier-1 backup + `backup-manifest.json` + recovery `firmware.brn` staging | Passes unit tests + synthetic/loopback transport tests + on-camera V1–V4 with `0` NAND writes |
| **M2 — Offline `raw2dng` Pipeline** | `{iCatCh}` parser, `.DAK` dark-frame subtraction, JPEG EXIF/XMP/AWB transfer, `FIF1` `LSCIQ.BIN` minifloat decoder -> `OpcodeList2` `GainMap`, optional `LENIQ.BIN` -> `OpcodeList3` `WarpRectilinear`, lossless JPEG DNG 1.4 compression, ColorChecker dual-illuminant matrices | Round-trip pixel-exact test suite + `dng_validate` clean + clean opens in Lightroom, darktable, and RawTherapee on V3 captures |
| **M3 — Gated Tier-2 Persistence (`build-image`, `install`)** | Deterministic Path 2B & Path 2A builder with `G1`–`G8` enforcement, `fw+0x1fc` checksum prover, SD cache-dropped read-back verifier, guided Path 2B RAM-stub installer, and documented 1-step revert test | Bit-exact image build tests + on-camera V5 install and verified bit-exact `[PLAY] + Power` revert to stock `Ver.2.00` |
| **M4 — Consumer Web App (PWA) & Feedback UX (§8)** | Pure-Rust `x5-core` (`#![forbid(unsafe_code)]`, shared 1:1 with `fujifilm-x-half-cli`) compiled to `wasm32-unknown-unknown` (`fujifilm-x-half-wasm` Web Worker); zero-install static HTTPS Web App / offline PWA (GitHub Pages / custom domain) with 5-step guided wizard, WebUSB (`2aad:6500` EP0 `0xC2`/`0xC0`) + File System Access API on macOS/Linux/ChromeOS/Android Chrome, Safari/Firefox offline `raw2dng` fallback, Windows v1 unsupported banner + issue templates, IndexedDB `LSCIQ.BIN` cache, and always-available Feedback button (pre-filled GitHub Issue + zero-account fallback) | Bit-exact native/WASM parity tests across `I1`–`I6`, `G1`–`G8`, `<= 127` B / `<= 58` B EP0 bounds, patched `.brn` checksums, and DNG 1.4 outputs; automated matrix tests (macOS/Linux/ChromeOS/Android Chrome, Safari/Firefox fallback, Windows banner, offline Service Worker, CSP zero-egress, zero-PII diagnostic allowlist); end-to-end non-technical walkthrough on physical `X-HF1` |
| **M5 — Windows Desktop Wrapper (Post-v1, Demand-Gated, §8.3)** | Code-signed native Tauri v2 / Rust desktop installer (`x5-desktop`) wrapping `x5-core` and the `web/` UI, using driverless UVC Extension Unit `CS = 0x1C` (`IKsControl` over inbox `usbvideo.sys`) or a bundled signed WinUSB `.inf`/`.cat` for `USB\VID_2AAD&PID_6500` (zero Zadig) | Triggered by community demand on the `windows` GitHub Issue tracker; passes clean-machine Windows 11 zero-Zadig install, Authenticode/SmartScreen verification, and full V1–V5 + `G1`–`G8` parity with `fujifilm-x-half-cli` |

---

## 8. Consumer Distribution, Web App (PWA) & UX Architecture

For a typical X half photographer — for whom navigating a GitHub repository, installing a desktop app, bypassing OS Gatekeeper warnings, or opening a terminal is already a barrier — the primary `x.5` product surface is a **zero-install, 100% client-side static Web App and offline Progressive Web App (PWA)** built from the exact same pure-Rust core as the `x5` CLI. The user opens a single HTTPS link in Chrome, completes one guided camera setup in plain English, and thereafter converts SD-card `.RAW` shots to Adobe DNG 1.4 completely offline by drag-and-drop.

### 8.1 Single-Core Architecture (`x5-core` -> Static WASM PWA + CLI)

All firmware verification, binary patching, `fw+0x1fc` checksum computation, USB EP0 packet framing, Tier-1 backup validation, pre-flight safety gating (`G1`–`G8`), DNG 1.4 encoding (`raw2dng`), and diagnostic-snapshot sanitization live once in a single pure-Rust library crate (`x5-core`). Thin platform shells supply only USB control-transfer execution, file/directory byte streams, and UI presentation — never protocol or safety logic.

```text
  +-------------------------------------------------------------------------------+
  |       fw/src/targets/fujifilm-x-half  (pure Rust, #![forbid(unsafe_code)])    |
  |  - Firmware verifier (G1), Patch P1/P2 builder, fw+0x1fc brn_checksum (G5,G6) |
  |  - EP0 0xC2/0xC0 framer (no NUL; 1<=L<=127 wValue=0; 1<=L<=58 wValue=1; I6)   |
  |  - Tier-0/1/2 state machine, two-pass HDR3/FW1/mtd verifier (G2-G4, G7-G8)    |
  |  - raw2dng DNG 1.4 encoder ({iCatCh}, .DAK, EXIF/XMP, FIF1 LSCIQ/LENIQ, LJPEG)|
  |  - Allowlist-only non-PII diagnostic snapshot & GitHub Issue URL builder      |
  |  - Narrow host traits: UsbControlTransport + ByteSource / ByteSink            |
  +----------------------+-------------------------------+------------------------+
                         |                               |
          wasm32-unknown-unknown                  native targets
                         |                               |
                         v                               v
  +--------------------------------------+  +-------------------------------------+
  | wasm + web/fujifilm-x-half/ (v1)     |  | cli/fujifilm-x-half (v1 Dev / CI)   |
  | - Static HTTPS site & offline PWA    |  | - Native macOS / Linux CLI (§4.5)   |
  |   (GitHub Pages or custom domain)    |  | - nusb/rusb EP0 0xC2/0xC0 + UVC     |
  | - Dedicated Web Worker (streaming)   |  |   CS=0x1C + POSIX fsync/cache-drop  |
  | - WebUSB (2aad:6500 EP0 0xC2/0xC0)   |  +-------------------------------------+
  | - File System Access API + fallback  |  +-------------------------------------+
  | - IndexedDB (LSCIQ.BIN + manifest)   |  | crates/x5-desktop (Post-v1 Windows) |
  | - Zero backend, zero uploads, 0 keys |  | - Signed Tauri v2 + web/ UI (§8.3)  |
  +--------------------------------------+  | - Stock UVC CS=0x1C or signed WinUSB|
                                            +-------------------------------------+
```

| Workspace Component | Target & Hosting | Responsibilities & Hard Boundaries |
|---|---|---|
| **`fw/src/targets/fujifilm-x-half`** (in `gr-fw`) | Platform-agnostic (`no_std`-compatible core + `alloc`/streaming traits; zero OS, DOM, or `unsafe` deps) | Single source of truth for invariants `I1`–`I6` (§5.1), gates `G1`–`G8` (§5.2), EP0 packet framing (§3.3.1), `SUNP BURN FILE` patching/checksums (§4.3–§4.4), two-pass backup verification & `backup-manifest.json` (§4.2), DNG 1.4 encoding (§6), and diagnostic allowlist serialization (§8.6). Exposes zero `--force` or `--skip-backup` escape hatches to any caller. |
| **`wasm/fujifilm-x-half`** (`fujifilm-x-half-wasm`) | `wasm32-unknown-unknown` via `wasm-bindgen`, executed inside a dedicated **Web Worker** | Mechanical async bridge from `x5-core` traits to browser `USBDevice`, `FileSystemDirectoryHandle` / `File` `ReadableStream` + `FileSystemWritableFileStream`, ZIP stream writer, and IndexedDB. Runs off the main thread so 158 MiB firmware verification and batch DNG conversion never block UI rendering. |
| **`web/fujifilm-x-half/`** | Static HTML/CSS/TypeScript + Web App Manifest + Service Worker on **GitHub Pages** (`https://libimg.github.io/camera/fujifilm-x-half/`) and/or a short custom HTTPS domain | Zero-install consumer frontend: OS/capability detection, Windows v1 unsupported banner (§8.3), 5-step wizard + standalone offline `RAW -> DNG` converter (§8.4), and global Feedback modal (§8.6). Contains zero backend calls, zero cookies, zero third-party scripts/CDNs, and zero copyrighted firmware assets. |
| **`cli/fujifilm-x-half`** (`fujifilm-x-half-cli`, bin `fujifilm-x-half`) | Native macOS & Linux binaries (`cargo install` / GitHub Releases) | Implements the §4.5 CLI contract over the identical `x5-core` state machine for automated validation, headless batch conversion, and developer workflows (including Path 1B UVC `CS = 0x1C` and Path 2A `rsvfww`). |
| **`crates/x5-desktop`** *(post-v1)* | Code-signed Windows 10/11 (x64/ARM64) Tauri v2 installer (§8.3) | Deferred from v1; wraps native `x5-core` + the unchanged `web/` frontend with a zero-Zadig Windows USB transport (`IKsControl` UVC XU `CS = 0x1C` or bundled signed WinUSB `.inf`/`.cat`). |

**Streaming memory & offline PWA execution invariants:**

- **Bounded Web Worker heap:** `FPUPDATE.DAT` (`165,795,434` B) and `firmware.brn` (`165,794,154` B) are processed in streaming `4 MiB` chunks for SHA-256 (`G1`, `G6`), allowlisted patching (`V1_PATCH_HUNKS` + `0x000001fc`[, `0x08fe46c0` with `V0`], or legacy diagnostic `P1`/`P2` + `0x000001fc`, `G5`), additive-zero `u32` verification (`G6`), and SD/ZIP writes, keeping peak worker memory `< 32 MiB` during firmware operations. `raw2dng` processes one capture (`~35.5 MiB` uncompressed for `4864 × 3648 × 2 + 512` B, plus optional `.DAK` and `.JPG`) at a time per worker in `< 128 MiB` peak memory, scaling cleanly to multi-hundred-shot SD cards on laptops, Chromebooks, and Android phones.
- **Installable offline-first PWA:** `manifest.webmanifest` (`display: "standalone"`, app icons, local scope) enables 1-click install to the macOS Dock/`~/Applications`, ChromeOS Shelf, Linux desktop launcher, or Android Home Screen. The Service Worker precaches the entire versioned static bundle (HTML, CSS, JS, SVG illustrations, and content-hashed `x5_bg.wasm`) on first visit so both camera setup (using a locally saved `FPUPDATE.DAT`) and daily `RAW -> DNG` conversion run with zero network connectivity.
- **No mid-session upgrades:** Newly fetched Service Worker revisions wait in `installed` state (never forcing `skipWaiting()` + page reload while a WebUSB handle, SD write stream, or DNG batch is active) and activate only on the next idle app launch or user-confirmed `"Update ready — reload"` prompt.

### 8.2 Browser APIs & v1 OS / Browser Support Matrix

#### 8.2.1 Browser API Contracts

1. **Secure context (mandatory):** The site MUST be served strictly over HTTPS (HSTS enabled on custom domain; enforced on GitHub Pages; `http://localhost` permitted solely for local development) so `window.isSecureContext === true` is guaranteed for WebUSB, File System Access API, Service Workers, and Web Crypto.
2. **WebUSB (`navigator.usb`) -> Path 1A (`2aad:6500`, §3.3.1):**
   - **Binary descriptor fit:** In `SP5K_USB_MODE_APITEST` (`sp5kUsbModeSet(4)` -> descriptor index `0` @ `VA 0x40b74837`, `fw+0x09b58557`), the camera presents device descriptor `VA 0x40d77e14` (`fw+0x09d5bb34`: `bcdUSB = 0x0200`, `bDeviceClass = 0x00`, `idVendor = 0x2AAD`, `idProduct = 0x6500`, `iSerialNumber = 0`, `bNumConfigurations = 1`) and configuration descriptor `VA 0x40d77e26` (`fw+0x09d5bb46`: `bConfigurationValue = 1`, `wTotalLength = 167`, `bNumInterfaces = 3`) whose active interfaces (`0`, `2`, `5`) all declare `bInterfaceClass = 0xFF` (Vendor-Specific). None fall under Chromium's WebUSB protected-interface-class blocklist (`0x06` Still Image/PTP, `0x08` Mass Storage, `0x0E` Video/UVC, etc.).
   - **Device acquisition:** Triggered from an explicit button click via `navigator.usb.requestDevice({ filters: [{ vendorId: 0x2aad, productId: 0x6500 }] })`, followed by `await device.open()`, `if (!device.configuration) await device.selectConfiguration(1)`, and (for exclusive session ownership, though W3C WebUSB already permits `recipient: "device"` EP0 transfers once opened) claiming vendor interface `0` (`bInterfaceClass === 0xff`), releasing and closing cleanly on completion or `navigator.usb` `disconnect` events. The filter never matches retail Card Reader (`MSDC`), PTP, or UVC modes.
   - **EP0 control transfers (framed solely by `x5-core`):**
     - *Submit (`0xC2`):* `device.controlTransferOut({ requestType: "vendor", recipient: "device", request: 0xC2, value: 0x0000 /* ThreadX cmd> */ | 0x0001 /* Linux root */, index: 0x100D }, packet)` where `x5-core` constructs `packet` (`Uint8Array` of length `64 + L`: 64 zero bytes followed by raw ASCII with zero `0x00` bytes, no trailing NUL, zero `"` quotes for `value = 1`, and hard-checked **`1 <= L <= 127`** for `value = 0`, **`1 <= L <= 58`** for `value = 1` / `wifi cmd`, and **`1 <= len(<tok>) <= 61`** for `wifi linux 5 <tok>` per §3.3.1 & `I6`).
     - *Completion poll (`0xC0`):* `device.controlTransferIn({ requestType: "vendor", recipient: "device", request: 0xC0, value: 0x0000, index: 0x0049 }, 1024)`, requiring `result.status === "ok"` and `result.data.byteLength === 1024`, parsed by `x5-core` until `(Inputlen == 0 && status == 1)` (or hard-aborting on `status in {2, 5}`, USB stall, disconnect, or per-command timeout). An in-worker mutex serializes every `0xC2 -> 0xC0` round-trip; concurrent EP0 commands are unrepresentable.
3. **File System Access API (`window.showDirectoryPicker`) & Universal File-Picker Fallback:**
   - **Primary (Chromium desktop & supported Android Chrome):** One user-granted `FileSystemDirectoryHandle` (`mode: "readwrite"`) to the mounted SD-card root enables direct staging of `EnableTest.txt` (`2` B, `"1\n"`), read-only `X5_BACKUP/dump_mtd.sh`, Path 2B patched `FPUPDATE.DAT` (`165,794,154` B), factory-restore stock `FPUPDATE.DAT` (`165,795,434` B), or emergency `firmware.brn` (`165,794,154` B); read-only ingestion and cleanup of `X5_BACKUP/`; and direct batch reading of `DCIM/NNN_FUJI/` plus writing `.DNG` files into any user-selected destination folder.
   - **Browser `G6` SD read-back discipline:** After `await writable.close()` completes (Chromium flush-and-commit), the worker re-opens a fresh `File` via `await fileHandle.getFile()`, checks exact byte length, streams all bytes back through `x5-core` to assert exact SHA-256 and `sum_u32_padded == 0x00000000` (`G6`), and then displays an explicit OS-specific **"Eject / Safely Remove SD card before pulling it out"** step (because browsers cannot issue privileged POSIX `ioctl`/`F_NOCACHE` page-cache drops; OS eject flushes all remaining FAT32/exFAT dirty buffers, and on-camera `CardUpdate` @ `VA 0x405efec0` plus Stage-1 `ISP` @ `ISP VA 0x40018400..0x40018418` independently re-verify the full-file `fw+0x1fc` checksum prior to any NAND erase per `I5`).
   - **Fallback (Safari, Firefox, older Android Chrome, or restricted Android SAF roots):** Uses standard `<input type="file" multiple>` / drag-and-drop (`DataTransferItem`) for input and streamed Blob downloads (individual `.DNG` / `.zip` / staged SD files) for output. Whenever a fallback download produces a Tier-2 or recovery SD image, `G6` still requires the user to copy the file to the SD root and re-select the on-SD file once for full SHA-256 read-back before unlocking the next step.
4. **IndexedDB (on-device calibration & manifest cache):**
   - Stores per-camera records keyed by a non-reversible camera fingerprint (`SHA-256(COLD.BIN)`): verified `LSCIQ.BIN` (`615,744` B, §6.3), optional `LENIQ.BIN` (`104,768` B, §6.4) and defect-pixel maps (`DEFTPXL0/1.BIN`, `BPCAP.BIN`), and `backup-manifest.json` (plus `navigator.storage.persist()` best-effort request so browser cache pressure does not evict calibration).
   - IndexedDB is strictly a **convenience cache**, never the sole Tier-1 backup: `G4` unlocks only after the full Tier-1 backup `.zip` download completes (and re-importing a previously saved backup `.zip` restores IndexedDB state identically in any browser profile or after clearing site data). A 1-click `"Remove saved camera data"` action in Settings wipes IndexedDB cleanly.

#### 8.2.2 v1 OS & Browser Support Matrix

| Platform | Browser | v1 Status | Camera Setup & Backup (WebUSB `2aad:6500`) | SD Staging & Batch I/O | Offline `RAW -> DNG` PWA | Platform-Specific Boundary Notes |
|---|---|---|---|---|---|---|
| **macOS** (Apple Silicon & Intel, 12+) | Chrome, Edge, Chromium (89+) | **Supported (Tier-1 target)** | **Out of the box** (zero drivers, zero Terminal, zero admin prompt) | `showDirectoryPicker` on `/Volumes/<CARD>` | Full (installable PWA, offline) | No Apple `IOKit` driver claims vendor-class `0xFF` on `2aad:6500`. On Apple Silicon macOS 13+, wizard calls out the one-time system *"Allow accessory to connect?"* dialog. |
| **ChromeOS** | Built-in Chrome | **Supported** | **Out of the box** via `permission_broker` on unclaimed vendor-class `2aad:6500` | `showDirectoryPicker` on removable SD in Files app | Full (installable PWA, offline) | Zero setup on unmanaged Chromebooks (note if enterprise policy blocks WebUSB). |
| **Linux** (x86_64 & ARM64) | Chrome, Edge, Chromium (89+) | **Supported** | WebUSB after one-time `udev` seat-access rule (below) | `showDirectoryPicker` on mounted SD volume | Full (installable PWA, offline) | Default `/dev/bus/usb/*` mode rejects non-root `device.open()` with `SecurityError`; on detection, wizard shows the 1-line `TAG+="uaccess"` `udev` snippet (plus Snap `snap connect chromium:raw-usb` / Flatpak `--device=all` note). |
| **Android** (10+, USB-C OTG host) | Chrome for Android | **Supported** | **Out of the box** via Android USB host permission sheet (USB-C data cable; zero root/app) | `showDirectoryPicker` (Chrome 132+ SAF) with automatic file-picker + download + re-verify fallback | Full (installable PWA, offline) | Requires USB-C OTG host support and a USB-C SD card reader for card staging/import; streaming worker keeps memory within mobile limits. |
| **macOS / Linux / iOS / iPadOS / Android** | **Safari, Firefox** (and all iOS/iPadOS browsers) | **Graceful fallback (`raw2dng` only)** | Disabled — clean prompt: *"Open this page in Google Chrome or Microsoft Edge to connect your camera over USB"* + 1-click Copy Link | Standard `<input type="file">` / drag-and-drop + Blob download (OPFS internal staging where helpful) | **Full offline `RAW -> DNG`** (import `.RAW` + `.JPG` + optional `.DAK` and backup `.zip`/`LSCIQ.BIN`; download `.DNG`) | Safari, Firefox, and all WebKit-mandated iOS/iPadOS browsers do not implement WebUSB. Users can still convert photos (and install the Home Screen PWA) on an iPad, iPhone, or Safari/Firefox desktop. |
| **Windows** (10 / 11, x64 & ARM64) | **All browsers** (Chrome, Edge, Firefox, etc.) | **Unsupported in v1 (§8.3)** | **Blocked with clear banner:** `"Windows is not supported yet — request Windows support"` -> pre-filled GitHub Issue | Not offered for camera setup in v1 | Not advertised for v1 (client-side converter remains driver-free if linked from existing-RAW users, but Windows is unsupported until §8.3 ships) | Stock `2aad:6500` lacks MS OS 1.0/2.0 WinUSB descriptors; manual Zadig driver replacement is rejected for non-technical users (§8.3). |

**Canonical Linux `udev` rule (surfaced inline only when `device.open()` fails with `SecurityError` on Linux):**

```udev
# /etc/udev/rules.d/70-x5-xhalf.rules — grants active local desktop session access to X-HF1 Clbt APITEST (2aad:6500) only
SUBSYSTEM=="usb", ATTR{idVendor}=="2aad", ATTR{idProduct}=="6500", MODE="0660", TAG+="uaccess"
```

Reload with `sudo udevadm control --reload-rules && sudo udevadm trigger` and reconnect USB-C (`TAG+="uaccess"` uses `systemd-logind` dynamic ACLs, avoiding world-writable `0666` permissions and matching only `2aad:6500`).

### 8.3 Windows Policy: Unsupported in v1 & Future v2 Architecture

#### 8.3.1 Why Windows Is Explicitly Unsupported in v1

Static audit of `Ver.2.00` `DRAM CODE` confirms that `SP5K_USB_MODE_APITEST` (`2aad:6500` @ `VA 0x40d77e14`, `fw+0x09d5bb34`; vendor-class `0xFF` interfaces @ `VA 0x40d77e26`, `fw+0x09d5bb46`) sets `bcdUSB = 0x0200` (`< 0x0201`, so Windows never issues a USB Binary Object Store `0x0F` request for Microsoft OS 2.0 descriptors) and contains **zero** Microsoft OS 1.0 (`0xEE` / `MSFT100`) or Extended Compat ID `WINUSB` descriptors, **zero** Microsoft OS 2.0 platform capability descriptors (GUID `d8dd60df-4589-4cc7-9cd2-659d9e648a9f`), and **zero** WebUSB BOS descriptors (GUID `3408b638-09a9-47a0-8bfd-a0768815b665`). Whereas macOS, ChromeOS, Android, and Linux (with `uaccess`) permit Chromium WebUSB to open an unclaimed `0xFF` device directly via the OS's generic user-space USB stack, Windows requires `winusb.sys` to be bound to `USB\VID_2AAD&PID_6500` before Chromium's WebUSB backend can open it. A static webpage cannot bind a Windows driver, and asking non-technical photographers to run third-party driver-replacement tools (such as Zadig) is error-prone and unacceptable. (Nor can browsers send UVC Extension Unit `CS = 0x1C` control requests through WebRTC/`getUserMedia`, while WebUSB explicitly blocks claiming UVC `0x0E` interfaces.)

#### 8.3.2 v1 Automatic OS Detection & Banner Contract

- **Detection rule:** Evaluate `navigator.userAgentData?.platform === "Windows"` first (Chromium User-Agent Client Hints), falling back to `/\bWindows\b/i.test(navigator.userAgent)` when `userAgentData` is absent. Never rely on screen size or missing `navigator.usb` (Chrome/Edge on Windows define `navigator.usb` even though `2aad:6500` cannot be opened without WinUSB).
- **Non-technical banner UX:** Render a prominent top-level notice before Step 1 — with zero mention of WinUSB, INF files, or Zadig:
  - **Primary message & CTA:** **`"Windows is not supported yet — request Windows support"`**, linking directly to a pre-filled GitHub Issue (`https://github.com/libimg/camera/issues/new?template=windows-support.yml&labels=windows%2Cenhancement&title=Request%3A+Windows+support` with coarse Windows/browser diagnostics per §8.6.2–§8.6.3), accompanied by a 1-click link to upvote the pinned Windows support tracking issue and the zero-account feedback option (§8.6.4).
  - **Secondary helper:** Plain-English note that setup currently works in Chrome on a Mac, Chromebook, Android phone/tablet (with USB-C cable), or Linux computer — and that once `"Keep RAW Always On"` is set up from any of those devices, the camera saves `.RAW` files on its own without needing a computer attached. Camera WebUSB actions stay cleanly disabled on Windows in v1.

#### 8.3.3 Future Windows Support Architecture (Post-v1 `crates/x5-desktop`, Zero Zadig)

When Windows support is built (Milestone `M5`, prioritized by issue demand), it MUST deliver a one-click, zero-Zadig consumer experience by wrapping the **unchanged `x5-core` Rust crate** (compiled natively) and the **unchanged `web/` wizard UI** inside an Authenticode-signed **Tauri v2** desktop application (`.msi`/`.exe` installer on GitHub Releases or Microsoft Store MSIX, avoiding SmartScreen warnings). The Tauri Rust host implements `x5-core`'s `UsbControlTransport` and `ByteSource`/`ByteSink` traits (using native Win32 `FlushFileBuffers` + unbuffered read-back for `G6`) via one of two verified zero-Zadig USB strategies:

| Strategy | Windows Kernel Driver | Mechanism Against Stock `Ver.2.00` | Trade-Offs & Selection Criteria |
|---|---|---|---|
| **`W1` — Driverless Stock UVC Extension Unit (`Path 1B`, §3.3.2)** | Inbox Microsoft `usbvideo.sys` (**zero driver install, zero UAC prompt**) | With camera in `SP5K_USB_MODE_PCCAM` (`sp5kUsbModeSet(1)` -> `2aad:6503` IAD `ef/02/01` @ `VA 0x40d78257`, `fw+0x09d5bf77`), Windows auto-binds `usbvideo.sys`. `x5-desktop` enumerates the camera via Windows Media Foundation (`MFEnumDeviceSources` -> `IMFMediaSource`), walks `IKsTopologyInfo` to the Extension Unit node (`KSNODETYPE_DEV_SPECIFIC`), acquires `IKsControl`, and issues `IKsControl::KsProperty` (`KSPROPSETID_VidCapExtensionUnit`, control `CS = 0x1C`, `KSPROPERTY_TYPE_SET \| KSPROPERTY_TYPE_TOPOLOGY`) with payload `[0x03, 0xFF, 0x00, 0x00] \|\| cmd_ascii \|\| [0x00]` (`cmd_ascii <= 120` B), invoking `EUC_SERVNO_FWD_CMD` -> `cmdParse` (`VA 0x40645900..0x40645970`). Runs identically as a portable, non-elevated `.exe` or Store MSIX. | **Pros:** Zero kernel/INF packaging, zero admin elevation, no driver signing beyond standard Authenticode. **Gates to verify in V2:** (a) switching `Clbt` (and Path 2B retail mode) into `PCCAM` via a single documented touchscreen tap without prior `0xC2` contact, (b) exact UVC XU GUID + `CS = 0x1C` descriptor length accepted by `usbvideo.sys`, and (c) deterministic command-completion synchronization (via XU `GET_CUR` status or SD receipt files, since EP0 `0xC0`/`0x0049` is not exposed through `IKsControl`). |
| **`W2` — Bundled Signed WinUSB INF (`Path 1A`, §3.3.1)** | Inbox Microsoft `winusb.sys` via bundled WHQL/attestation-signed declarative `.inf` + `.cat` (**zero custom kernel code, zero Zadig**) | The signed `x5-desktop` `.msi` installer bundles a minimal Microsoft-standard WinUSB directive INF scoped strictly to `USB\VID_2AAD&PID_6500` (`Include = winusb.inf`, `Needs = WINUSB.NT`, plus a dedicated `DeviceInterfaceGUIDs` registry entry) and registers it automatically via `pnputil /add-driver ... /install` during the single normal installer UAC prompt (and cleanly removes it on uninstall). `x5-desktop` then opens `2aad:6500` via native WinUSB/`nusb` and runs the exact Path 1A EP0 `0xC2` OUT + `1,024`-B `0xC0`/`0x0049` IN protocol (§3.3.1) — also making `2aad:6500` immediately accessible to Chromium WebUSB on that PC. | **Pros:** 100% protocol and UX parity with macOS/ChromeOS/Android/Linux (zero `Clbt` touchscreen navigation, synchronous `0xC0`/`0x0049` `g_dbg` readback, identical Path 2B cold-boot flow); strictly isolated to `2aad:6500` so retail USB Card Reader (`MSDC`), PTP, and UVC modes are completely unaffected. **Cost:** Requires one standard installer UAC prompt and Microsoft Hardware Dev Center attestation signing of the `.cat` catalog. |

**Selection rule:** Prefer **`W1`** if V2 on-camera testing confirms zero-friction `PCCAM` entry and race-free `CS = 0x1C` completion across Tier 0, Tier 1, and Path 2B; otherwise ship **`W2`** (or `W2` default in the `.msi` installer + `W1` in a non-admin portable build), keeping 100% of `x5-core` and `web/` shared.

### 8.4 Five-Step Non-Technical Guided Wizard & Offline `RAW -> DNG` PWA

**UX design rules:** (1) Plain photographer language throughout — no hex addresses, register names, CLI flags, or GitHub jargon in primary UI (optional collapsible *"Technical details"* disclosures link to the matching `SPEC.md` section for curious users); (2) one primary action per step with deterministic, resumable progress; (3) two top-level tabs — **`Set Up Camera`** (one-time Steps 1–4) and **`Convert Photos (RAW -> DNG)`** (everyday Step 5, auto-selected for returning users with cached calibration and for Safari/Firefox visitors); (4) every state transition is driven by `x5-core`'s typed state machine, so the UI cannot advance past any failed `I1`–`I6` invariant or `G1`–`G8` gate.

| Step | User-Facing Action (Plain English) | Client-Side `x5-core` / Browser Execution | Enforced Gates & Error Recovery |
|---|---|---|---|
| **1. Add Official Firmware & Prepare SD Card** | Click direct link to download official Fujifilm X half `Ver.2.00` `FPUPDATE.DAT` from Fujifilm's support page, drop `FPUPDATE.DAT` onto the page, insert an in-camera-formatted SD card (`>= 2 GiB` free), and click **"Prepare SD Card"** (then safely eject). | **Zero hosted firmware:** streams user's local `FPUPDATE.DAT` in `4 MiB` chunks inside the Web Worker to verify exact `165,795,434`-B size and SHA-256 `3c1c6629...df755d68`; retains the verified local `File` reference in memory for Steps 3–4 (no upload). Via `showDirectoryPicker` (or download fallback), writes `2`-byte `"1\n"` `EnableTest.txt` (§3.1) and the deterministic read-only Tier-1 MTD helper script `X5_BACKUP/dump_mtd.sh` (§4.2) to the SD root, re-reads both to verify non-zero exact digests, and checks no stale `FPUPDATE.DAT` or `firmware.brn` is sitting on the card. | Enforces **`G1`** (and non-zero `EnableTest.txt` rule). Wrong firmware version (e.g., `Ver.1.20`/`Ver.1.30`/`Ver.2.10`), renamed file, or truncated download produces a clear message naming what was wrong and instructing the user to update the camera to official `Ver.2.00` first. |
| **2. Boot Camera into Service Mode** | Re-insert the SD card into the X half, follow a labeled 3-callout SVG diagram of the camera body (**`STILL/MOVIE` -> `MOVIE`**, **`FLASH` -> `ON`**, hold **`[PLAY]`** while switching **`POWER` on**), then plug a USB-C data cable into the computer/phone. | Pure illustrated checklist with battery reminder (full/fresh `NP-W126S`) and zero jargon (`BootKey 0x00300002` -> `Clbt` -> automatic `sp5kUsbModeSet(4)` on USB-C plug-in with zero camera touchscreen taps, §3.2–§3.3.1). Includes an interactive *"My camera started normally instead"* helper covering (a) charge-only USB-C cables, (b) `EnableTest.txt` not at card root, and (c) stepping through the remaining `(STILL/MOVIE) × (FLASH)` switch positions (§3.2, §5.3). | `0` NAND writes, `0%` brick risk on any mis-key. On Linux, pre-checks gracefully only if `device.open()` later throws `SecurityError` (§8.2.2). |
| **3. Connect Camera & Download Safety Backup** | Click **"Connect Camera"**, pick the X half in Chrome's USB popup, wait while the camera writes its read-only calibration & firmware snapshot to the SD card, insert the SD card when prompted, and save the mandatory **`x5-backup-<YYYYMMDD>-<fp8>.zip`** (plus optional recovery `firmware.brn`) to a safe folder. | Opens `2aad:6500` via WebUSB and runs the full read-only Tier-1 sequence (§4.2) with serialized `0xC2`/`0xC0` packets (`I6`): two-pass `cmd> copy` of all 21 `HDR3` files (mandatory `A:\RO_RES\COLD.BIN` including embedded `COLDDATA.BIN` @ `+0x80`), `A:\RO_RES\IQ\LENIQ.BIN`, and copy-if-present standalone `COLDDATA.BIN`/`BADPIX.BIN`; live NAND `FW1.BIN` (`14,910,464` B) via `rsvfwr` + `write`; and Linux read-only `/dev/mtd*` snapshot via `wifi linux 1` (`wValue = 0`), the two `<= 58`-B `/media/diskd` mount packets (`21` B and `56` B, §3.4), and `sh /media/diskd/X5_BACKUP/dump_mtd.sh` (`37` B `<= 58` B, `wValue = 1`). When the user mounts the SD card, `x5-core` verifies every two-pass and on-device SHA-256, asserts `SHA-256(FW1.BIN) == 80350bd2...2f1d923`, checks `LSCIQ.BIN` `FIF1` integrity, generates `backup-manifest.json`, triggers mandatory download of the backup `.zip` (and offers 1-click generation of stock `165,794,154`-B `firmware.brn`, `SHA-256: 8ccf3478...37eca6bb`, from the Step-1 `FPUPDATE.DAT`), and caches verified `LSCIQ.BIN`, optional `LENIQ.BIN`/defect-pixel maps, and `backup-manifest.json` in local IndexedDB (§8.2.1). | Enforces **`G2`**, **`G4`**, **`I2`**, **`I6`** (`0` NAND writes). Returning users can also drop an existing `x5-backup-*.zip` to re-verify against the connected body instead of re-dumping. Persistent install in Step 4 stays hard-locked until the backup `.zip` is verified and saved. |
| **4. Choose Mode: Try Once, Always On, or Factory Restore** | Pick one of three plain-English cards:<br>1. **"Try RAW Once (Temporary)"** — zero permanent changes; resets when powered off.<br>2. **"Keep RAW Always On"** — saves a `.RAW` alongside every `.JPG` automatically, even after power-off.<br>3. **"Restore Factory Firmware"** — 1-click return to 100% original Fujifilm firmware (plus an *"Emergency SD Recovery"* drawer). | **1. Trial (Tier 0, §4.1):** Sends `raw 1` (`L = 5`, `wValue = 0`, `0` NAND writes) for immediate `Clbt` test capture (Sub-mode 0A) or guided session-scoped retail UI shooting (Sub-mode 0B, restoring stock `COLDDATA[0x6a]` `low nibble == 8` when exiting Trial); validates first captured `DSCFxxxx.RAW` through `x5-core` `raw2dng` to satisfy `G3`.<br>**2. Always-On (Tier 2 `Patch P1`, default Path 2B, §4.3.3):** Requires green `G1`–`G4` + confirmed battery `>= 80%` (`G7`). Patches the Step-1 `FPUPDATE.DAT` in-worker to `165,794,154` B (`fw+0x0911003c: 0xe58130ec -> 0xe581c0ec`, `fw+0x1fc = 0x03b1d3c0`, `DRAM CODE` SHA-256 `2c02b713...07d805d`), asserts exact diff set & stock Stage-1 `ISP` SHA-256 (`G5`, `I1`, `I4`), writes `FPUPDATE.DAT` to SD root, re-reads the entire SD file to verify SHA-256 and `sum_u32_padded == 0x00000000` (`G6`), and prompts safe eject. Guides temporary `Clbt [14] USB MODE` activation (§3.3.3), a fresh normal cold boot (`G8`), and WebUSB delivery of the 5 RAM-stub + `dcachewb` commands (§4.3.3, `I3`), then instructs the user to unplug USB-C (without powering off) and confirm `SET UP -> USER SETTING -> FIRMWARE` (stock transactional `CardUpdate`, `I5`). Finishes with a guided cleanup step that restores `COLDDATA[0x6a]` to stock (`low nibble == 8`) and deletes `FPUPDATE.DAT` and `EnableTest.txt` so normal shooting, USB card reader/PTP, and XApp work identically to factory.<br>**3. Factory Restore (§5.4) & Emergency Recovery (§5.5):** Writes unmodified official `Ver.2.00` `FPUPDATE.DAT` (`3c1c6629...df755d68`) to SD root, removes `EnableTest.txt`/`firmware.brn`, verifies SD read-back SHA-256, and shows the 1-step `[PLAY] + Power` walkthrough (and offers `COLDDATA[0x6a]` reset if left toggled from Trial). The collapsible *"Camera won't turn on after interrupted update"* drawer writes and read-back-verifies unsigned stock `firmware.brn` (`165,794,154` B, `8ccf3478...37eca6bb`) onto a FAT32 card for automatic Stage-1 `ISP` recovery (§5.5). *(Path 2A and `Patch P2` remain CLI-only to keep consumer UX single-path.)* | Enforces **`G1`–`G8`** and **`I1`–`I6`**. Zero override button exists for a missing backup (`G4`), untested Tier-0 capture (`G3`), mismatched firmware (`G1`/`G2`), failed SD read-back (`G6`), or `< 80%` battery (`G7`). Interrupted USB prior to `FIRMWARE` confirm writes `0` NAND bytes (clean reboot); interrupted burn recovers via `firmware.brn` (§5.3, §5.5). |
| **5. Everyday Offline `RAW -> DNG` Converter (PWA)** | Drag-and-drop photos (or click **"Select SD Card / Folder"** to open `DCIM/NNN_FUJI`), pick an output folder, and click **"Convert to DNG"** — works 100% offline anywhere, including after clicking **"Install App"**. | Runs `x5-core` `raw2dng` (§6) in the Web Worker: validates every 512-byte `{iCatCh}` trailer and exact file size (§6.1), auto-pairs sibling `DSCFxxxx.JPG` (preserving EXIF, portrait `Orientation`, AWB `AsShotNeutral`, GPS, and Fujifilm Film Simulation/Grain XMP reference tags) and matching `DSCFxxxx.DAK` (Long Exposure NR subtraction), and auto-applies the camera's cached `LSCIQ.BIN` from IndexedDB as non-destructive DNG 1.4 `OpcodeList2` `GainMap` (§6.3; auto-selects when one camera is cached, lets multi-camera owners pick between user-labeled camera profiles, allows dropping any `x5-backup-*.zip` or `LSCIQ.BIN` on a new device, and proceeds with a gentle notice if no `LSCIQ.BIN` is loaded so raw pixels remain convertible anywhere). Exposes only two clean consumer toggles: *"Lossless compression (~50% smaller)"* (DNG `Compression = 7`, default **on**) and *"Apply built-in lens distortion profile"* (`LENIQ.BIN` `OpcodeList3` `WarpRectilinear`, default **off**, non-destructive). Writes `.DNG` files straight to the chosen folder (`showDirectoryPicker`, skipping already-converted files idempotently) or triggers browser download (Safari/Firefox), never modifying or deleting originals on the SD card. | Read-only on SD source files; per-file integrity check (§6.5) before marking complete; corrupt/truncated `.RAW` files are flagged individually with plain-English reason without aborting the rest of the batch. |

### 8.5 Copyright, Privacy & Client-Side Security Boundaries

| Boundary | Enforcement Mechanism |
|---|---|
| **Zero firmware hosting or redistribution** | Neither `github.com/libimg/camera`, its CI artifacts, nor the deployed static site/Service Worker ever stores, mirrors, or serves `FPUPDATE.DAT`, `firmware.brn`, extracted partitions, or camera calibration files. Users drop their own official Fujifilm `FPUPDATE.DAT`, which is verified and transformed purely in local browser memory and written directly to their local SD card. |
| **100% local processing & zero network egress** | All firmware hashing/patching, WebUSB communication, backup ZIP creation, IndexedDB caching, and `RAW -> DNG` conversion execute locally in `fujifilm-x-half-wasm`. The site enforces a strict Content Security Policy (`default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; img-src 'self' blob: data:; connect-src 'self'; worker-src 'self'; manifest-src 'self'; object-src 'none'; base-uri 'self'; form-action 'none'`), connects to zero analytics, telemetry, font, or CDN origins, and runs on a static-only host with zero upload endpoints. (External links to Fujifilm's official firmware page, GitHub Issues, and any configured fallback form open strictly as user-clicked top-level `<a target="_blank" rel="noopener noreferrer">` navigations.) |
| **Identical CLI/WASM safety guarantees** | `web/` and `fujifilm-x-half-wasm` cannot craft raw `0xC2` packets or raw patched images directly; they invoke only high-level `x5-core` workflow methods that enforce `I1`–`I6` (including the `1 <= L <= 127` `wValue = 0` and `1 <= L <= 58` `wValue = 1` ThreadX stack bounds, §3.3.1) and `G1`–`G8` (§5.2) identically to `fujifilm-x-half-cli`. |
| **Verifiable static deployment** | Published from tagged commits via a pinned GitHub Actions workflow (`cargo test --workspace` + wasm-pack/wasm-bindgen build + automated audit checks) with GitHub artifact build-provenance attestations and published SHA-256 digests of `x5_bg.wasm`, allowing independent verification that the hosted PWA matches the audited open-source repository. |
| **Post-setup USB attack-surface hygiene** | Consistent with §1.4, Step 4's completion checklist enforces restoring `COLDDATA[0x6a]` to stock (`low nibble == 8`) and deleting `D:\EnableTest.txt` and `D:\FPUPDATE.DAT` (and notifies Trial users whenever `EnableTest.txt` or non-stock `USB MODE` is active). WebUSB origin-scoping additionally prevents arbitrary webpages from accessing `2aad:6500` without an explicit per-origin user chooser grant. |

### 8.6 Always-Available Feedback Button & Issue-Filing Contract

Because the Web App runs with zero backend telemetry, users need an effortless, transparent way to report bugs, ask for help, share feedback, or request Windows support from any screen — alongside an honest explanation of GitHub's account requirement and a fallback for users without one.

#### 8.6.1 Placement & Entry Points

- **Global `"Feedback"` button:** Persistently accessible in the top header / footer bar across every wizard step, the offline `RAW -> DNG` converter, and every OS/browser state (keyboard-accessible, works without closing or resetting an in-progress step).
- **Contextual triggers (same contract, pre-selected category):**
  1. **Windows v1 unsupported banner (§8.3.2):** `"Windows is not supported yet — request Windows support"` opens/targets the **Windows Support Request** template directly.
  2. **Gate or transport error cards:** Any failed `G1`–`G8` gate, `device.open()` failure, switch-combo stall, or `raw2dng` parse rejection includes a secondary `"Report this issue"` button pre-selecting **Bug / Setup Help** with the typed gate ID and error code filled in.
  3. **Offline awareness:** If `navigator.onLine === false` (e.g., using the installed PWA in the field), the modal keeps `"Copy Diagnostics"` active and notes that opening GitHub or the fallback link requires reconnecting to the internet.

#### 8.6.2 Primary Path — Pre-Filled GitHub Issue URL (Requires GitHub Account)

GitHub requires signing into a free GitHub account to submit (or `+1` react to) an issue on a public repository; the Feedback modal states this explicitly on the primary button sublabel (*"Opens a pre-filled issue on GitHub — free GitHub account required"*). Clicking the primary action opens `https://github.com/libimg/camera/issues/new` in a new tab (`rel="noopener noreferrer"`) mapped to checked-in GitHub Issue Forms under `.github/ISSUE_TEMPLATE/`:

| Category in Modal | Target URL Parameters (`https://github.com/libimg/camera/issues/new?...`) | Purpose |
|---|---|---|
| **Request Windows Support** | `template=windows-support.yml&labels=windows%2Cenhancement&title=Request%3A+Windows+support&diagnostics=<encoded>` *(plus sibling link to upvote the pinned canonical Windows tracking issue)* | Measures real Windows demand (Windows 10 vs 11, x64 vs ARM64) without requiring technical detail; wired directly to the §8.3.2 banner. |
| **Report a Bug / Setup Problem** | `template=bug-report.yml&labels=bug%2Cweb&diagnostics=<encoded>` | Captures user description plus the allowlisted step/gate/capability diagnostic block for fast reproduction. |
| **General Feedback / Idea** | `template=feedback.yml&labels=feedback%2Cweb&diagnostics=<encoded>` | Friction reports, confusing wizard wording, RAW editor compatibility notes, and feature suggestions. |

Each Issue Form YAML declares matching frontmatter `labels:` (so labels apply automatically for non-collaborator GitHub accounts) and a read-only-hinted textarea with `id: diagnostics` (matching GitHub's Issue Forms query-parameter pre-fill contract). All parameter values are URL-encoded by `x5-core` with the final URL hard-capped at **`<= 4,096` ASCII bytes** (well below GitHub and browser query-string limits). Before opening GitHub, the modal displays the exact diagnostic block in a readable preview with an **"Include non-personal setup diagnostics"** checkbox (default on; unchecking omits `diagnostics` completely).

#### 8.6.3 Strict Non-PII Diagnostic Snapshot Schema

The diagnostic block is produced exclusively by a typed, fixed-field serializer in `x5-core` (never from raw exception stacks, DOM dumps, or arbitrary logs):

| Policy | Fields |
|---|---|
| **Allowlisted (included when opted in)** | `app_version` (release tag + short git SHA), `os` (coarse family + major version from UA-CH/UA: e.g., `macOS 15`, `Windows 11`, `Linux`, `ChromeOS`, `Android 15`, `iOS 18`), `arch` (`arm64 \| x86_64 \| unknown`, when exposed by UA-CH), `browser` (coarse family + major version, e.g., `Chrome 134`, `Safari 18`, `Firefox 136`), `capabilities` (`secure_context`, `webusb`, `fsaa_dir_picker`, `service_worker`, `indexeddb`, `wasm`, `pwa_standalone` — booleans only), `fw_version` (`X-HF1 Ver.2.00 (verified) \| mismatch \| not_loaded`), `active_view` (`wizard_step_1..5 \| converter \| restore \| recovery`), `selected_mode` (`none \| tier0_a \| tier0_b \| tier1 \| tier2_2b \| factory_restore \| isp_recovery`), `last_gate` (`none \| G1..G8` + `pass \| fail`), `last_error_code` (closed `x5-core` enum code, e.g., `NONE`, `E_FW_SIZE_MISMATCH`, `E_FW_SHA256_MISMATCH`, `E_USB_NO_DEVICE`, `E_USB_SECURITY_ERROR`, `E_USB_EP0_STATUS_2`, `E_BACKUP_HASH_MISMATCH`, `E_SD_READBACK_MISMATCH`, `E_RAW_TRAILER_INVALID`), and `lsc_cached` (boolean). |
| **Strictly forbidden (never collected, stored in logs, or placed in URLs)** | User photos or thumbnails (`.RAW`, `.DAK`, `.JPG`, `.DNG`); EXIF/MakerNote/XMP metadata, GPS coordinates, or capture timestamps; camera body serial numbers, Bluetooth/Wi-Fi MACs or pairing keys, and `backup-manifest.json` camera fingerprint hashes; per-camera calibration, user-settings, or NAND files/hashes (`COLD.BIN`, `COLDDATA.BIN`, `LSCIQ.BIN`, `LENIQ.BIN`, `DEFTPXL*.BIN`, `BPCAP.BIN`, `UIDATA.BIN`, `UIBTRES.BIN`, `UIBTGPS.BIN`, `FW1.BIN`, `mtd*`); `FPUPDATE.DAT` bytes or SHA-256 digests of unrecognized user files; local filesystem paths, SD volume labels, filenames, or OS usernames; unredacted raw `User-Agent` strings or free-form JS error messages containing paths; and cookies, IPs, or persistent client IDs. |

#### 8.6.4 Zero-Account Fallback & Optional Post-v1 Relay

For non-technical users who do not have (and do not want to create) a GitHub account, the Feedback modal and the Windows-unsupported banner always provide a sibling **"No GitHub account?"** path:

1. **1-click `"Copy Diagnostics"` button:** Copies the exact allowlisted plain-text diagnostic block to the clipboard (`navigator.clipboard.writeText`, with a read-only select-all `<textarea>` fallback if clipboard permission is denied) so it can be pasted into any message in one step.
2. **Configurable zero-account destination (`feedback.fallbackUrl`):** Static build configuration in `web/` accepts either (a) an external zero-login feedback form URL (e.g., a hosted form with optional pre-filled category and diagnostic query fields, including a 1-click `"Request Windows support"` submission) or (b) a pre-filled `mailto:` link (pre-populating category subject + the allowlisted diagnostic block, also capped at `<= 2,000` bytes for universal mail-client compatibility). Switching or disabling the fallback target requires only a static config edit with zero `x5-core` changes.
3. **Optional post-v1 upgrade (zero-account direct-to-GitHub relay):** If no-account submission volume warrants automatic GitHub Issue creation without leaving the page, a minimal stateless **Cloudflare Worker** gated by **Cloudflare Turnstile** + per-IP rate limiting and authenticating as a least-privilege **GitHub App** (scoped solely to `libimg/camera` with `issues: write` only — zero code, contents, or Actions permissions) can accept a JSON POST validated server-side against the exact §8.6.3 diagnostic schema (plus bounded plain-text title/description, rejecting attachments and scrubbing accidental emails/paths) and open a `[via-web]` issue directly (with `connect-src` widened exclusively to that single Worker origin). This relay is intentionally omitted in v1 so the initial release remains 100% static and zero-infrastructure.

---

## Appendix A. Reproducible Clean-Room Verification Against Official `Ver.2.00`

Anyone holding their own copy of official Fujifilm `X-HF1` `Ver.2.00` `FPUPDATE.DAT` can independently verify the cryptographic identity, partition boundaries, RSA-2048 OTA signature, `SUNP BURN FILE` `fw+0x1fc` checksums, all 21 `HDR3` paths, `{iCatCh}` template, `FIF1` IQ archives, and `Patch P1`/`P2` instruction words with Python 3 standard library alone:

```python
#!/usr/bin/env python3
"""Verify x.5 SPEC.md constants against official X-HF1 Ver.2.00 FPUPDATE.DAT."""
import array, hashlib, struct, sys

fw = open(sys.argv[1], "rb").read()
assert len(fw) == 0x09E1D66A
assert hashlib.sha256(fw).hexdigest() == (
    "3c1c662957003e5bab4f2a8fcb184180d72a92dbdec4fbeea030dac0df755d68"
)
assert fw[:16] == b"SUNP BURN FILE\x00\x00"

brn_len, hdr1, hdr2, dram_off, fb_off, hdr3_off, dpar_off, fw2_off = (
    struct.unpack_from("<8I", fw, 0x10)
)
assert (brn_len, hdr1, hdr2, dram_off, fb_off, hdr3_off, dpar_off, fw2_off) == (
    0x09E1D16A, 0x000A2C00, 0x000A3C00, 0x08FE3D20,
    0x082A3D20, 0x09E1C120, 0x09E1CA70, 0x00000000,
)

def brn_sum32(buf: bytes) -> int:
    n4 = (len(buf) // 4) * 4
    words = array.array("I")
    words.frombytes(buf[:n4])
    if sys.byteorder != "little":
        words.byteswap()
    tail = int.from_bytes(buf[n4:], "little")
    return (sum(words) + tail) & 0xFFFFFFFF

brn = fw[:brn_len]
assert hashlib.sha256(brn).hexdigest() == (
    "8ccf347810832a1ea9c8785768a0a234c19de21081f987c7dfb04b6a37eca6bb"
)
assert struct.unpack_from("<I", brn, 0x1FC)[0] == 0x03B263C0
assert brn_sum32(brn) == 0

assert hashlib.sha256(fw[0x200:hdr1]).hexdigest() == (
    "4bdcdb060c89dcaa18b77d9d7b5f1a4e337627137f0b7c8d9a79a9dcf4048976"
)
assert hashlib.sha256(fw[dram_off:hdr3_off]).hexdigest() == (
    "80350bd2bc37b4ce985742ff85a747f7c7ad1ed9be401534ba57ac3262f1d923"
)
assert fw[0x09E1C120:0x09E1C130] == b"SUNP BURN HDR 3\x00"
assert struct.unpack_from("<I", fw, 0x09E1C130)[0] == 21

# Verify Patch P1 (recommended) and Patch P2 (alternative) + recomputed fw+0x1fc
for name, edits, exp_ck, exp_dram_sha in [
    ("P1_v6", [(0x0911003C, 0xE58130EC, 0xE581C0EC)], 0x03B1D3C0,
     "2c02b71322be2f1dd147ae74b07af05d2b4ba162b417c446a5798532e07d805d"),
    ("P1_v7", [(0x0911003C, 0xE58130EC, 0xE581C0EC),
               (0x08FE46C0, 0x57484036, 0x57484037)], 0x03B1D3BF,
     "9a45f34e0615dd8e645b9edd745d718b2a103b0503cc2e8a9671f65890a2f424"),
    ("P2_v6", [(0x09178D24, 0x0A000004, 0xE1A00000)], 0x2C1263C4,
     "f1d10f83eb49ec60197d1043e31df710879a581dd114978514d4033c94b36a30"),
    ("P2_v7", [(0x09178D24, 0x0A000004, 0xE1A00000),
               (0x08FE46C0, 0x57484036, 0x57484037)], 0x2C1263C3,
     "9fe415ca49855ba75011d8ad8696a295dcfed80356965ec85897ed2d1dfceb11"),
]:
    img = bytearray(brn)
    for off, old, new in edits:
        assert struct.unpack_from("<I", img, off)[0] == old
        struct.pack_into("<I", img, off, new)
    struct.pack_into("<I", img, 0x1FC, exp_ck)
    assert brn_sum32(img) == 0, name
    assert hashlib.sha256(img[dram_off:hdr3_off]).hexdigest() == exp_dram_sha, name

print("OK: all x.5 Ver.2.00 invariants, patch words, and checksums verified.")
```
