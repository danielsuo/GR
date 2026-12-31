# Changelog

Versioned release index for clean-room, deterministic custom-firmware patches and local patchers in `libimg/camera`. Per-camera changelogs live under `changelogs/<manufacturer>-<model>.md` using canonical lowercase hyphenated camera slugs.

No proprietary camera firmware bytes are ever committed, uploaded, or redistributed in this repository. Every revision pins the exact official stock firmware SHA-256 and deterministic patched output SHA-256 so users can verify local WebAssembly and native CLI builds independently.

## Current Camera Revisions

| Camera | Slug | Latest Revision | Date | Pinned Stock Base | Stock SHA-256 | Patched SHA-256 | Details |
|---|---|---|---|---|---|---|---|
| Ricoh GR IV (incl. HDF) | `ricoh-gr-iv` | `v1.21-gr4.1` | 2026-12-29 | `v1.21` (`1.21.10.12`, `fwdc248b.bin`) | `bf4d6c35f6da1c16ed5f2943af570eab8fef326f7501a2b3ce5413fa55ec5c99` | `913661a61322b0b0a45859ca964f5f9ebeb53b0074630b121148cfce94c77d5f` | [`changelogs/ricoh-gr-iv.md`](changelogs/ricoh-gr-iv.md) |
| Fujifilm X half (`X-HF1`) | `fujifilm-x-half` | `v2.0.0-x.5.2` | 2026-12-31 | `Ver. 2.00` (`2.00.06`, `FPUPDATE.DAT`) | `3c1c662957003e5bab4f2a8fcb184180d72a92dbdec4fbeea030dac0df755d68` | `998754c14eb354a4b74cf5ef84c4aaf8a03170a55afb278a8d66a86d3b637b0e` | [`changelogs/fujifilm-x-half.md`](changelogs/fujifilm-x-half.md) |

## 2026-12-31

- **Fujifilm X half — `v2.0.0-x.5.2`** ([`changelogs/fujifilm-x-half.md`](changelogs/fujifilm-x-half.md)): First-flash safety & reversibility hardening (`X1`–`X6`): adds `D:\XHALF.OFF` 1-shot lazy SD runtime kill-switch, transactional DNG header/pixel/close error checking with partial-file `vfsFileDelete` unlink, OOM `.DNG` → `.RAW` filename fallback, 4-field `PAR0`/`80×60`/`DAT0`/`==0x9600` `LSCIQ1.BIN` `OpcodeList2` header guard, dual-read SHA-256 verification on every present `HDR3` record with exact present/absent counts, exact `H07`/`H08` stock instruction equivalence, and explicit pre-hardware safety disclosures (unsigned OTA, mandatory Tier-0 RAM-only first step, Path 2B fresh cold-boot I-cache gate, `UISETUPO.BIN +0x11e` persistence & reset, and pre-hardware status of `PLAY`+Power / `D:\firmware.brn` recovery). `3,531` B differing in `DRAM CODE` (`4,588` B span), `0` B outside `DRAM CODE`, verified by real-firmware round-trip tests and ARMv7-A instruction emulation.

## 2026-12-29

- **Ricoh GR IV — `v1.21-gr4.1`** ([`changelogs/ricoh-gr-iv.md`](changelogs/ricoh-gr-iv.md)): Initial unified 4-pillar clean-room custom-firmware patch (Updated Autofocus, Instant UI On, Extended Battery Life, Wi-Fi & GR World Fixes) with shared `boot_gate` opt-in `C:\GR\ENABLE.CFG` kill-switch, `11/13` partitions byte-identical, `0/25` `lib/firmware/*` regulatory files touched, inspectable `ricoh-gr-iv-v1.21-gr4.1.patch.json` manifest, `cli/ricoh-gr-iv`, `wasm/ricoh-gr-iv`, and offline-ready WebAssembly patcher at `https://libimg.github.io/camera/ricoh-gr-iv/`. Pre-hardware release (battery figures are component-datasheet estimates pending on-camera measurement; Stage-0 `enable=0` first-boot dry-run recommended).
- **Fujifilm X half — `v2.0.0-x.5.1`** ([`changelogs/fujifilm-x-half.md`](changelogs/fujifilm-x-half.md)): Recorded `v2.0.0-x.5.1` (migrated into `libimg/camera` under canonical `cli/fujifilm-x-half`, `wasm/fujifilm-x-half`, and `https://libimg.github.io/camera/fujifilm-x-half/`) with 4-row `IMAGE SIZE → L+RAW`, live-view `RAW` badge, zero-copy native in-camera 16-bit Adobe DNG 1.4.0.0 capture (`3,097` B differing in `DRAM CODE`, `0` B in `ISP`/`DRAMPAR3`/Linux/`RES A`/`RES B`/`HDR3`), mandatory verified backup, and one-step stock `Ver. 2.00` restore.
