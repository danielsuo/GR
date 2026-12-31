//! Isolated Ricoh GR IV (`ricoh-gr-iv`, `KB636`, `v1.21`) Instant UI On
//! (`v1.21-gr4.1`) `#![no_std]` patch descriptor, reproducible `AP=6` RO ARM32
//! code cave, and `std`-gated Core 3 Linux `INITFS` script transforms.
//!
//! Contains zero proprietary firmware dumps, zero debug tokens, and zero
//! Unicorn/GPL dependencies: only the clean-room ARM32 shim pack built from
//! `fw/hooks/ricoh-gr-iv/ui/gr4_ui_cave.S` (pinned by exact SHA-256 in
//! `scripts/check_clean.py` and verified by `scripts/verify_gr4_cfw_ui.sh`),
//! 22 single-word 4-byte `A7RTOS` patch-hunk guards (`15` Tier 1 + `7` Tier 2,
//! sorted by VA), and fail-closed `etc/rc.local` / `usr/bin/shutdown.sh`
//! transforms (`LX-T2-01` / `LX-T2-02`).
//!
//! ## Kill-switch & warm-reboot safety
//!
//! Every shim checks the shared auto-zeroed `.data`-tail `CFW_KILLSW` slot
//! (`0x5505_84f4..0x5505_8500`, LMA `0x5440_cdf4..0x5440_ce00` = 12 zero bytes,
//! copied by stock reset `0x5300_038c..0x5300_03a4` on every cold and warm
//! reboot) **before** reading `GR4_UI_STATE` (`0x58fe_2000..0x58fe_2010`):
//! - `0x5505_84f4` must equal [`CFW_BOOT_MAGIC`] (`0x4752_3431`, `"GR41"`).
//! - `active = cfw_enable_flags & !cfw_fault_flags` must have both
//!   [`CFW_FLAG_MASTER_ARMED`] (`b31`) and [`CFW_FLAG_INSTANT_UI`] (`b20`) set;
//!   Tier 2 sub-flags additionally require [`CFW_FLAG_INSTANT_UI_T2`] (`b21`).
//! - `0x58fe_2000` must equal [`GR4_UI_STATE_MAGIC`] (`0x5549_3447`, `"G4IU"` LE),
//!   paired with `dmb ish` acquire barriers for 3-core SMP `A7RTOS`.
//!
//! When any check fails, every shim executes 100% stock behavior with zero
//! writes to `GR4_UI_STATE` or target UI objects — even if `0x58fe_2000` holds
//! stale warm-reboot bytes (including in `boot_mode in {5, 6, 7, 10}`).
//!
//! ## `boot_mode == 6/10` updater reachability
//!
//! Seven shared-`APP` hunks (`UI-T1-03`, `UI-T1-06`, `UI-T1-07`, `UI-T2-01`,
//! `UI-T2-02`, `UI-T2-03a`, `UI-T2-03b`) are marked
//! `boot_mode6_reachable = true` and require verified `BOOT` dynamic RO-tail
//! loading past `0x5440_ce00` before flashing. `UI-T1-02a/b` are verified
//! unreachable from the updater controllers: `Controller::Controller`
//! (`0x5318_3fd8`), `FactoryFwUpdateController` (`0x531b_5f34`), and
//! `UserFwUpdateController` (`0x531b_6954`) all set `cfg.sleep_enable = 0`
//! (`[this+0x129]`), which the sole `SetSleepEnable` caller (`0x5318_5100` ->
//! `0x5326_0c90`) copies into `AppShutDownModel[+0xa]`, causing
//! `CanEnterSleep` (`0x5326_06e0`) to return `0`.

/// Pinned stock Ricoh GR IV `v1.21` `fwdc248b.bin` SHA-256 (`38,917,288` B).
pub const GR4_V121_FWDC248B_SHA256: &str =
    "bf4d6c35f6da1c16ed5f2943af570eab8fef326f7501a2b3ce5413fa55ec5c99";
/// Pinned stock unpacked `gr4_full.bin` SHA-256 (`69,638,884` B).
pub const GR4_V121_FULL_SHA256: &str =
    "38352e38a626e14f599cb3df740b115b515a05a3c6bf45de55fb70b06bdd0bdf";
/// Pinned stock `A7RTOS` payload SHA-256 (`21,024,256` B).
pub const GR4_V121_RTOS_SHA256: &str =
    "23b992203f1afe23b7deebcec97a076a58714be5ea13143f74ff96c20851ef11";
/// Stock `A7RTOS` load base VA.
pub const GR4_V121_RTOS_BASE_VA: u32 = 0x5300_0000;
/// Stock `A7RTOS` payload byte length (`0x0140_ce00`).
pub const GR4_V121_RTOS_SIZE: u32 = 0x0140_ce00;
/// Stock `A7RTOS` payload offset inside unpacked `gr4_full.bin`.
pub const GR4_V121_RTOS_FULL_OFFSET: u32 = 0x0001_7d28;
/// Pinned stock `INITFS` `etc/rc.local` SHA-256 (`7,341` B, 201 lines).
pub const STOCK_RC_LOCAL_SHA256: &str =
    "a5aac2ecb626d2acebbf5189f0752ba2eddd30381560e31a506ee41d93900da2";
/// Pinned stock `INITFS` `usr/bin/shutdown.sh` SHA-256 (`472` B, 25 lines).
pub const STOCK_SHUTDOWN_SH_SHA256: &str =
    "7a5f7263965d48175a3b2c4432cc1492b3bd48e8e847ff6c8a896a4cd82f6e2d";
/// Number of `insmod .../moal.ko ... &` branches in stock `etc/rc.local` (2 fabs x 6 regions).
pub const STOCK_RC_LOCAL_MOAL_BRANCHES: usize = 12;

// --- Shared cross-pillar auto-zeroed kill-switch (`0x5505_84f4..0x5505_8500`) ---

/// VA of `cfw_boot_magic` (`u32`, auto-zeroed on every cold/warm reboot).
pub const CFW_KILLSW_MAGIC_VA: u32 = 0x5505_84f4;
/// VA of `cfw_enable_flags` (`u32`).
pub const CFW_KILLSW_FLAGS_VA: u32 = 0x5505_84f8;
/// VA of `cfw_fault_flags` (`u32`, sticky fault latch).
pub const CFW_KILLSW_FAULT_VA: u32 = 0x5505_84fc;
/// Byte length of the shared `CFW_KILLSW` slot.
pub const CFW_KILLSW_LEN: usize = 12;
/// Read-only `.data` LMA backing `CFW_KILLSW` (12 zero bytes at `RTOS` EOF).
pub const CFW_KILLSW_LMA_VA: u32 = 0x5440_cdf4;
/// Canonical `cfw_boot_magic` (`"GR41"`).
pub const CFW_BOOT_MAGIC: u32 = 0x4752_3431;

/// Autofocus bit 0 in `cfw_enable_flags` / Core 3 Linux IPC.
pub const CFW_FLAG_AF: u32 = 1 << 0;
/// Instant UI Tier 1 master enable bit (`b20`) in `cfw_enable_flags`.
pub const CFW_FLAG_INSTANT_UI: u32 = 1 << 20;
/// Instant UI Tier 2 extras enable bit (`b21`) in `cfw_enable_flags`.
pub const CFW_FLAG_INSTANT_UI_T2: u32 = 1 << 21;
/// Battery Tier 1 enable bit (`b24`) in `cfw_enable_flags`.
pub const CFW_FLAG_BATTERY: u32 = 1 << 24;
/// Battery Tier 2 enable bit (`b25`) in `cfw_enable_flags`.
pub const CFW_FLAG_BATTERY_T2: u32 = 1 << 25;
/// Master armed bit (`b31`) in `cfw_enable_flags`.
pub const CFW_FLAG_MASTER_ARMED: u32 = 1 << 31;

/// Sticky fault bit (`b20`) disabling Instant UI back to 100% stock.
pub const CFW_FAULT_INSTANT_UI: u32 = 1 << 20;
/// Sticky fault bit (`b21`) disabling Instant UI Tier 2 extras.
pub const CFW_FAULT_INSTANT_UI_T2: u32 = 1 << 21;

/// Required `cfw_enable_flags` bits for Instant UI Tier 1 (`b31 | b20`).
pub const CFW_UI_T1_REQUIRED_MASK: u32 = CFW_FLAG_MASTER_ARMED | CFW_FLAG_INSTANT_UI;
/// Required `cfw_enable_flags` bits for Instant UI Tier 2 (`b31 | b20 | b21`).
pub const CFW_UI_T2_REQUIRED_MASK: u32 =
    CFW_FLAG_MASTER_ARMED | CFW_FLAG_INSTANT_UI | CFW_FLAG_INSTANT_UI_T2;

// --- Instant UI RW state (`0x58fe_2000..0x58fe_2010`, outside `.bss` & `IMAGE1`) ---

/// Base VA of `GR4_UI_STATE` (`16 B`, `AP=3` RW, L1 MMU `0x58f = 0x58f1_4c26`).
pub const GR4_UI_STATE_VA: u32 = 0x58fe_2000;
/// Byte length of `GR4_UI_STATE`.
pub const GR4_UI_STATE_LEN: usize = 16;
/// `GR4_UI_STATE.magic` (`"G4IU"` little-endian).
pub const GR4_UI_STATE_MAGIC: u32 = 0x5549_3447;
/// VA of `GR4_UI_STATE.flags` (`u32`, `+0x04`).
pub const GR4_UI_STATE_FLAGS_VA: u32 = GR4_UI_STATE_VA + 0x04;
/// VA of `GR4_UI_STATE.lpm_bl_only` (`u8`, `+0x08`; shared with battery LPM demotion via `dmb ish`).
pub const GR4_UI_STATE_LPM_BL_ONLY_VA: u32 = GR4_UI_STATE_VA + 0x08;
/// VA of `GR4_UI_STATE.ul_queued` (`u8`, `+0x09`).
pub const GR4_UI_STATE_UL_QUEUED_VA: u32 = GR4_UI_STATE_VA + 0x09;
/// VA of `GR4_UI_STATE.slv_dirty` (`u8`, `+0x0a`).
pub const GR4_UI_STATE_SLV_DIRTY_VA: u32 = GR4_UI_STATE_VA + 0x0a;

// --- `GR4_UI_STATE.flags` sub-feature bitmask ---

pub const UI_F_EARLY_HUD: u32 = 1 << 0;
pub const UI_F_FAST_LPM_WAKE: u32 = 1 << 1;
pub const UI_F_SKIP_GOODBYE: u32 = 1 << 2;
pub const UI_F_SKIP_WELCOME: u32 = 1 << 3;
pub const UI_F_ZERO_ANIM: u32 = 1 << 4;
pub const UI_F_FAST_POLL: u32 = 1 << 5;
pub const UI_F_TIER1_MASK: u32 = 0x003f;

pub const UI_F_FAST_DPAD: u32 = 1 << 6;
pub const UI_F_FAST_REPEAT: u32 = 1 << 7;
pub const UI_F_FAST_TOUCH: u32 = 1 << 8;
pub const UI_F_FAST_POLL_T2: u32 = 1 << 9;
pub const UI_F_FAST_QV: u32 = 1 << 10;
pub const UI_F_TIER2_MASK: u32 = 0x07c0;

pub const UI_F_ALL_MASK: u32 = UI_F_TIER1_MASK | UI_F_TIER2_MASK;
/// Internal sentinel returned in `r12[31]` by `ui_read_flags` when both
/// `CFW_KILLSW` and `GR4_UI_STATE.magic` are armed.
pub const UI_F_STATE_ARMED: u32 = 1 << 31;

// --- Core 3 Linux non-cached IPC (`0x50ac_1000..0x50ac_1010`) ---

/// Base VA of the Core 3 Linux non-cached IPC flag block (L1 MMU `0x50a = 0x50a1_4c22`).
pub const GR4_LINUX_IPC_VA: u32 = 0x50ac_1000;
/// Byte length of the Core 3 Linux IPC flag block (disjoint from `0x50ac_1020`).
pub const GR4_LINUX_IPC_LEN: usize = 16;
/// Core 3 Linux IPC magic at `0x50ac_1000` (`"G4LX"` little-endian).
pub const GR4_LINUX_IPC_MAGIC: u32 = 0x584c_3447;
/// Core 3 Linux IPC `cfw_enable_flags` mirror VA (`+0x04`, same bit positions as `0x5505_84f8`).
pub const GR4_LINUX_IPC_FLAGS_VA: u32 = GR4_LINUX_IPC_VA + 0x04;

// --- `AP=6` RO executable code cave (`0x5444_0000..0x5444_0800`) ---

/// Base VA of the Instant UI On `AP=6` RO (`XN=0`) code cave.
pub const GR4_UI_CAVE_VA: u32 = 0x5444_0000;
/// Reserved byte budget for `GR4_UI_RO_EXT` (`0x5444_0000..0x5444_0800`).
pub const GR4_UI_CAVE_RESERVED_BYTES: usize = 2048;
/// Exact byte length of [`GR4_UI_CAVE_BYTES`] (`0x460`, 276 A32 insns + 4 litpool words).
pub const GR4_UI_CAVE_LEN: usize = 1120;
/// Exclusive end VA of [`GR4_UI_CAVE_BYTES`].
pub const GR4_UI_CAVE_END_VA: u32 = GR4_UI_CAVE_VA + GR4_UI_CAVE_LEN as u32;
/// VA of `ui_tier1_end` (end of Tier 1 code before Tier 2 shims).
pub const GR4_UI_CAVE_TIER1_END_VA: u32 = 0x5444_0314;
/// VA of `ui_litpool_start` (4 trailing 32-bit literal-pool words).
pub const GR4_UI_CAVE_LITPOOL_VA: u32 = 0x5444_0450;
/// Exact SHA-256 of [`GR4_UI_CAVE_BYTES`] built from `fw/hooks/ricoh-gr-iv/ui/gr4_ui_cave.S`.
pub const GR4_UI_CAVE_SHA256: &str =
    "da76cf2761a8dbfff747dc65feadcd7d0da87405f632011862912d8a32119bdf";

/// Clean-room ARM32 (A32, soft-float, zero VFP/NEON) Instant UI On code cave
/// assembled and linked reproducibly from `fw/hooks/ricoh-gr-iv/ui/gr4_ui_cave.{S,ld}`.
///
/// Delta vs the 960 B pre-cross-gate layout is `+160 B` (`1,120 / 2,048 B`,
/// `928 B` spare): `ui_read_flags` `CFW_KILLSW` cross-gate + `b21` Tier 2 mask
/// (`+72 B`), `dmb ish` release barriers & `CFW_KILLSW`-gated skip-if-zero
/// latch updates (`+48 B` net across `ul`/`lpm`/`slv`), unconditional `lr`
/// preservation on the 4 `B` hooks (`+32 B`), and 2 literal-pool words (`+8 B`).
pub const GR4_UI_CAVE_BYTES: [u8; 1120] = [
    0x0e, 0x40, 0x2d, 0xe9, 0x44, 0xc4, 0x9f, 0xe5, 0x00, 0x20, 0x9c, 0xe5, 0x40, 0x34, 0x9f, 0xe5,
    0x03, 0x00, 0x52, 0xe1, 0x14, 0x00, 0x00, 0x1a, 0x5b, 0xf0, 0x7f, 0xf5, 0x04, 0x10, 0x9c, 0xe5,
    0x08, 0x20, 0x9c, 0xe5, 0x02, 0x10, 0xc1, 0xe1, 0x02, 0x01, 0x11, 0xe3, 0x0e, 0x00, 0x00, 0x0a,
    0x01, 0x06, 0x11, 0xe3, 0x0c, 0x00, 0x00, 0x0a, 0x18, 0xc4, 0x9f, 0xe5, 0x00, 0x20, 0x9c, 0xe5,
    0x14, 0x34, 0x9f, 0xe5, 0x03, 0x00, 0x52, 0xe1, 0x07, 0x00, 0x00, 0x1a, 0x5b, 0xf0, 0x7f, 0xf5,
    0x04, 0xc0, 0x9c, 0xe5, 0x02, 0x06, 0x11, 0xe3, 0xff, 0x27, 0x00, 0x13, 0x3f, 0x20, 0xa0, 0x03,
    0x02, 0xc0, 0x0c, 0xe0, 0x02, 0xc1, 0x8c, 0xe3, 0x0e, 0x80, 0xbd, 0xe8, 0x00, 0xc0, 0xa0, 0xe3,
    0x0e, 0x80, 0xbd, 0xe8, 0x10, 0x40, 0x2d, 0xe9, 0x00, 0x40, 0xa0, 0xe1, 0x18, 0x41, 0xb5, 0xeb,
    0xde, 0xff, 0xff, 0xeb, 0x01, 0x00, 0x1c, 0xe3, 0x08, 0x00, 0x00, 0x0a, 0xc4, 0x33, 0x9f, 0xe5,
    0x01, 0x10, 0xa0, 0xe3, 0x09, 0x10, 0xc3, 0xe5, 0x5b, 0xf0, 0x7f, 0xf5, 0x04, 0x00, 0xa0, 0xe1,
    0x02, 0x13, 0xa0, 0xe3, 0x01, 0x22, 0xa0, 0xe3, 0x10, 0x40, 0xbd, 0xe8, 0xf6, 0x0f, 0xb5, 0xea,
    0x02, 0x01, 0x1c, 0xe3, 0x10, 0x80, 0xbd, 0x08, 0x98, 0x33, 0x9f, 0xe5, 0x09, 0xc0, 0xd3, 0xe5,
    0x00, 0x00, 0x5c, 0xe3, 0x10, 0x80, 0xbd, 0x08, 0x00, 0xc0, 0xa0, 0xe3, 0x09, 0xc0, 0xc3, 0xe5,
    0x5b, 0xf0, 0x7f, 0xf5, 0x10, 0x80, 0xbd, 0xe8, 0x08, 0x40, 0x2d, 0xe9, 0xc7, 0xff, 0xff, 0xeb,
    0x02, 0x01, 0x1c, 0xe3, 0x05, 0x00, 0x00, 0x0a, 0x68, 0x33, 0x9f, 0xe5, 0x09, 0xc0, 0xd3, 0xe5,
    0x00, 0x00, 0x5c, 0xe3, 0x01, 0x00, 0x00, 0x0a, 0x00, 0x00, 0xa0, 0xe3, 0x08, 0x80, 0xbd, 0xe8,
    0x08, 0x40, 0xbd, 0xe8, 0x2b, 0x41, 0xb5, 0xea, 0x08, 0x40, 0x2d, 0xe9, 0xbb, 0xff, 0xff, 0xeb,
    0x02, 0x00, 0x1c, 0xe3, 0x06, 0x00, 0x00, 0x0a, 0x38, 0x33, 0x9f, 0xe5, 0x01, 0x10, 0xa0, 0xe3,
    0x08, 0x10, 0xc3, 0xe5, 0x5b, 0xf0, 0x7f, 0xf5, 0x00, 0x10, 0xa0, 0xe3, 0x08, 0x40, 0xbd, 0xe8,
    0xbd, 0xad, 0xb8, 0xea, 0x02, 0x01, 0x1c, 0xe3, 0x06, 0x00, 0x00, 0x0a, 0x14, 0x33, 0x9f, 0xe5,
    0x08, 0xc0, 0xd3, 0xe5, 0x00, 0x00, 0x5c, 0xe3, 0x02, 0x00, 0x00, 0x0a, 0x00, 0xc0, 0xa0, 0xe3,
    0x08, 0xc0, 0xc3, 0xe5, 0x5b, 0xf0, 0x7f, 0xf5, 0x08, 0x40, 0xbd, 0xe8, 0x9c, 0xad, 0xb8, 0xea,
    0x08, 0x40, 0x2d, 0xe9, 0xa5, 0xff, 0xff, 0xeb, 0x02, 0x01, 0x1c, 0xe3, 0x08, 0x00, 0x00, 0x0a,
    0xe0, 0x32, 0x9f, 0xe5, 0x08, 0xc0, 0xd3, 0xe5, 0x00, 0x00, 0x5c, 0xe3, 0x04, 0x00, 0x00, 0x0a,
    0x00, 0x10, 0xa0, 0xe3, 0x08, 0x10, 0xc3, 0xe5, 0x5b, 0xf0, 0x7f, 0xf5, 0x08, 0x40, 0xbd, 0xe8,
    0x99, 0xad, 0xb8, 0xea, 0x08, 0x40, 0xbd, 0xe8, 0x83, 0xad, 0xb8, 0xea, 0x08, 0x40, 0x2d, 0xe9,
    0x96, 0xff, 0xff, 0xeb, 0x08, 0x40, 0xbd, 0xe8, 0x04, 0x00, 0x1c, 0xe3, 0xfd, 0xeb, 0xb5, 0x1a,
    0x01, 0x30, 0xa0, 0xe3, 0x1c, 0xec, 0xb5, 0xea, 0x08, 0x40, 0x2d, 0xe9, 0x8f, 0xff, 0xff, 0xeb,
    0x08, 0x00, 0x1c, 0xe3, 0x01, 0x10, 0xa0, 0x13, 0x08, 0x40, 0xbd, 0xe8, 0x1e, 0x86, 0xb8, 0xea,
    0x08, 0x40, 0x2d, 0xe9, 0x89, 0xff, 0xff, 0xeb, 0x10, 0x00, 0x1c, 0xe3, 0x01, 0x00, 0xa0, 0x13,
    0x08, 0x80, 0xbd, 0x18, 0x08, 0x40, 0xbd, 0xe8, 0x1e, 0x7d, 0xb9, 0xea, 0x08, 0x40, 0x2d, 0xe9,
    0x82, 0xff, 0xff, 0xeb, 0x08, 0x40, 0xbd, 0xe8, 0x10, 0x00, 0x1c, 0xe3, 0x00, 0x20, 0xa0, 0x13,
    0xac, 0x20, 0x90, 0x05, 0xe1, 0xb2, 0xc5, 0xea, 0x08, 0x40, 0x2d, 0xe9, 0x7b, 0xff, 0xff, 0xeb,
    0x10, 0x00, 0x1c, 0xe3, 0x07, 0x00, 0x00, 0x0a, 0x38, 0x32, 0x9f, 0xe5, 0x01, 0x10, 0xa0, 0xe3,
    0x0a, 0x10, 0xc3, 0xe5, 0x5b, 0xf0, 0x7f, 0xf5, 0x4c, 0x11, 0x82, 0xe5, 0xac, 0x10, 0x82, 0xe5,
    0x08, 0x40, 0xbd, 0xe8, 0x04, 0x86, 0xb8, 0xea, 0x02, 0x01, 0x1c, 0xe3, 0x07, 0x00, 0x00, 0x0a,
    0x10, 0x32, 0x9f, 0xe5, 0x0a, 0xc0, 0xd3, 0xe5, 0x00, 0x00, 0x5c, 0xe3, 0x03, 0x00, 0x00, 0x0a,
    0x18, 0x30, 0xa0, 0xe3, 0x4c, 0x31, 0x82, 0xe5, 0x30, 0x30, 0xa0, 0xe3, 0xac, 0x30, 0x82, 0xe5,
    0x08, 0x40, 0xbd, 0xe8, 0xf8, 0x85, 0xb8, 0xea, 0x10, 0x40, 0x2d, 0xe9, 0x63, 0xff, 0xff, 0xeb,
    0x20, 0x00, 0x1c, 0xe3, 0x08, 0x00, 0x00, 0x0a, 0x14, 0x40, 0xa0, 0xe3, 0x05, 0x00, 0xa0, 0xe3,
    0xa6, 0x29, 0xd3, 0xeb, 0x5e, 0x30, 0xd5, 0xe5, 0x00, 0x00, 0x53, 0xe3, 0x10, 0x80, 0xbd, 0x08,
    0x01, 0x40, 0x54, 0xe2, 0xf8, 0xff, 0xff, 0x1a, 0x10, 0x80, 0xbd, 0xe8, 0x10, 0x40, 0xbd, 0xe8,
    0x9e, 0x29, 0xd3, 0xea, 0x08, 0x40, 0x2d, 0xe9, 0x54, 0xff, 0xff, 0xeb, 0x20, 0x00, 0x1c, 0xe3,
    0x05, 0x00, 0xa0, 0x13, 0x08, 0x40, 0xbd, 0xe8, 0x98, 0x29, 0xd3, 0xea, 0x10, 0x40, 0x2d, 0xe9,
    0x4e, 0xff, 0xff, 0xeb, 0x20, 0x00, 0x1c, 0xe3, 0x09, 0x00, 0x00, 0x0a, 0x14, 0x40, 0xa0, 0xe3,
    0x05, 0x00, 0xa0, 0xe3, 0x91, 0x29, 0xd3, 0xeb, 0x06, 0x00, 0xa0, 0xe1, 0xb5, 0x4a, 0xcc, 0xeb,
    0x00, 0x00, 0x50, 0xe3, 0x10, 0x80, 0xbd, 0x18, 0x01, 0x40, 0x54, 0xe2, 0xf7, 0xff, 0xff, 0x1a,
    0x10, 0x80, 0xbd, 0xe8, 0x10, 0x40, 0xbd, 0xe8, 0x88, 0x29, 0xd3, 0xea, 0x08, 0x40, 0x2d, 0xe9,
    0x3e, 0xff, 0xff, 0xeb, 0x20, 0x00, 0x1c, 0xe3, 0x0a, 0x00, 0xa0, 0x13, 0x08, 0x40, 0xbd, 0xe8,
    0x82, 0x29, 0xd3, 0xea, 0x08, 0x40, 0x2d, 0xe9, 0x38, 0xff, 0xff, 0xeb, 0x40, 0x00, 0x1c, 0xe3,
    0x14, 0x10, 0xa0, 0x13, 0x08, 0x40, 0xbd, 0xe8, 0xc7, 0x85, 0xb8, 0xea, 0x08, 0x40, 0x2d, 0xe9,
    0x32, 0xff, 0xff, 0xeb, 0x08, 0x40, 0xbd, 0xe8, 0x80, 0x00, 0x1c, 0xe3, 0xb4, 0xc0, 0xa0, 0x13,
    0x32, 0x00, 0xa0, 0x13, 0x46, 0xcf, 0xa0, 0x03, 0x64, 0x00, 0xa0, 0x03, 0xaf, 0xce, 0xb8, 0xea,
    0x08, 0x40, 0x2d, 0xe9, 0x29, 0xff, 0xff, 0xeb, 0x08, 0x40, 0xbd, 0xe8, 0x01, 0x0c, 0x1c, 0xe3,
    0xb3, 0x00, 0x00, 0x13, 0x2b, 0x01, 0x00, 0x03, 0x4f, 0xdb, 0xb8, 0xea, 0x08, 0x40, 0x2d, 0xe9,
    0x22, 0xff, 0xff, 0xeb, 0x01, 0x0c, 0x1c, 0xe3, 0xb4, 0x10, 0xa0, 0x13, 0x08, 0x40, 0xbd, 0xe8,
    0xb1, 0x85, 0xb8, 0xea, 0x10, 0x40, 0x2d, 0xe9, 0x1c, 0xff, 0xff, 0xeb, 0x02, 0x0c, 0x1c, 0xe3,
    0x0d, 0x00, 0x00, 0x0a, 0x04, 0x40, 0xa0, 0xe3, 0x04, 0x00, 0xa0, 0xe3, 0x5f, 0x29, 0xd3, 0xeb,
    0x07, 0x00, 0xa0, 0xe1, 0x06, 0x10, 0xa0, 0xe1, 0x09, 0x20, 0xa0, 0xe1, 0x03, 0x30, 0xa0, 0xe3,
    0x51, 0x89, 0xd3, 0xeb, 0x00, 0x00, 0x50, 0xe3, 0x05, 0x00, 0x00, 0x1a, 0x01, 0x40, 0x54, 0xe2,
    0xf4, 0xff, 0xff, 0x1a, 0x10, 0x40, 0xbd, 0xe8, 0x9b, 0x0b, 0xca, 0xea, 0x10, 0x40, 0xbd, 0xe8,
    0x52, 0x29, 0xd3, 0xea, 0x10, 0x40, 0xbd, 0xe8, 0xa3, 0x0b, 0xca, 0xea, 0x10, 0x40, 0x2d, 0xe9,
    0x06, 0xff, 0xff, 0xeb, 0x02, 0x0c, 0x1c, 0xe3, 0x0c, 0x00, 0x00, 0x0a, 0x32, 0x40, 0xa0, 0xe3,
    0x14, 0x00, 0xa0, 0xe3, 0x49, 0x29, 0xd3, 0xeb, 0x07, 0x00, 0xa0, 0xe1, 0x05, 0x10, 0xa0, 0xe1,
    0x80, 0x20, 0x0c, 0xe3, 0x0d, 0x26, 0x41, 0xe3, 0xa4, 0x2e, 0xcc, 0xeb, 0x00, 0x60, 0x50, 0xe2,
    0x04, 0x00, 0x00, 0x1a, 0x01, 0x40, 0x54, 0xe2, 0xf4, 0xff, 0xff, 0x1a, 0x10, 0x80, 0xbd, 0xe8,
    0x10, 0x40, 0xbd, 0xe8, 0x3d, 0x29, 0xd3, 0xea, 0x10, 0x40, 0xbd, 0xe8, 0x1f, 0x11, 0xcc, 0xea,
    0x08, 0x40, 0x2d, 0xe9, 0xf1, 0xfe, 0xff, 0xeb, 0x01, 0x0b, 0x1c, 0xe3, 0x01, 0x00, 0x00, 0x0a,
    0xfa, 0x00, 0x51, 0xe3, 0xfa, 0x10, 0xa0, 0x83, 0x08, 0x40, 0xbd, 0xe8, 0x7e, 0x85, 0xb8, 0xea,
    0xf4, 0x84, 0x05, 0x55, 0x31, 0x34, 0x52, 0x47, 0x00, 0x20, 0xfe, 0x58, 0x47, 0x34, 0x49, 0x55,
];

/// Exported `.text` symbol map of [`GR4_UI_CAVE_BYTES`] (sorted by VA, then name).
pub const GR4_UI_CAVE_SYMBOLS: [(&str, u32); 24] = [
    ("ui_read_flags", 0x5444_0000),
    ("ui_ul_onstart", 0x5444_0074),
    ("ui_ul_onevent", 0x5444_00d8),
    ("ui_lpm_enter", 0x5444_0108),
    ("ui_lpm_wake", 0x5444_0160),
    ("ui_goodbye_entry", 0x5444_019c),
    ("ui_welcome_timer", 0x5444_01b8),
    ("ui_get_setup_anim", 0x5444_01d0),
    ("ui_view_anim_dur", 0x5444_01ec),
    ("ui_slv_start", 0x5444_0208),
    ("ui_lvc_poll_delay", 0x5444_0268),
    ("ui_delay_5ms", 0x5444_02a4),
    ("ui_dpc_poll_delay", 0x5444_02bc),
    ("ui_delay_10ms", 0x5444_02fc),
    ("ui_dpad_timer", 0x5444_0314),
    ("ui_tier1_end", 0x5444_0314),
    ("ui_repeat_init", 0x5444_032c),
    ("ui_touch_cmp", 0x5444_0350),
    ("ui_touch_timer", 0x5444_036c),
    ("ui_psm_poll_delay", 0x5444_0384),
    ("ui_bestill_poll_delay", 0x5444_03dc),
    ("ui_qv_timer", 0x5444_0430),
    ("ui_litpool_start", 0x5444_0450),
    ("ui_cave_end", 0x5444_0460),
];

/// Typed 16-byte representation of `GR4_UI_STATE` at [`GR4_UI_STATE_VA`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gr4UiState {
    pub magic: u32,
    pub flags: u32,
    pub lpm_bl_only: u8,
    pub ul_queued: u8,
    pub slv_dirty: u8,
    pub reserved: [u8; 5],
}

impl Gr4UiState {
    /// All-zero un-armed state (100% stock).
    pub const ZEROED: Self = Self {
        magic: 0,
        flags: 0,
        lpm_bl_only: 0,
        ul_queued: 0,
        slv_dirty: 0,
        reserved: [0; 5],
    };

    /// Constructs an armed state with the given sub-feature `flags` and cleared latches.
    pub const fn armed(flags: u32) -> Self {
        Self {
            magic: GR4_UI_STATE_MAGIC,
            flags,
            lpm_bl_only: 0,
            ul_queued: 0,
            slv_dirty: 0,
            reserved: [0; 5],
        }
    }

    /// Serializes to the exact 16-byte little-endian `A7RTOS` layout.
    pub const fn to_le_bytes(self) -> [u8; GR4_UI_STATE_LEN] {
        let m = self.magic.to_le_bytes();
        let f = self.flags.to_le_bytes();
        [
            m[0],
            m[1],
            m[2],
            m[3],
            f[0],
            f[1],
            f[2],
            f[3],
            self.lpm_bl_only,
            self.ul_queued,
            self.slv_dirty,
            self.reserved[0],
            self.reserved[1],
            self.reserved[2],
            self.reserved[3],
            self.reserved[4],
        ]
    }

    /// Deserializes from the exact 16-byte little-endian `A7RTOS` layout.
    pub const fn from_le_bytes(b: [u8; GR4_UI_STATE_LEN]) -> Self {
        Self {
            magic: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            flags: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            lpm_bl_only: b[8],
            ul_queued: b[9],
            slv_dirty: b[10],
            reserved: [b[11], b[12], b[13], b[14], b[15]],
        }
    }
}

/// Instant UI On rollout tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum UiTier {
    /// Core `RTOS`-only Tier 1 wins (gated on `CFW_FLAG_INSTANT_UI`, `b20`).
    Tier1 = 1,
    /// Optional Tier 2 input/poll/quick-view extras (gated on `b20 | b21`).
    Tier2 = 2,
}

/// Encoding kind of a 4-byte `A7RTOS` Instant UI hunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UiHunkKind {
    /// Unconditional ARM32 `BL <shim_va>` (`0xebxxxxxx`).
    BranchLink,
    /// Unconditional ARM32 `B <shim_va>` (`0xeaxxxxxx`).
    Branch,
    /// Little-endian 32-bit `.rodata` vtable function pointer.
    VtableWord,
}

/// One 4-byte-aligned `A7RTOS` patch hunk in the Instant UI On pack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UiRtosHunk {
    pub id: &'static str,
    pub tier: UiTier,
    pub kind: UiHunkKind,
    pub va: u32,
    pub shim_symbol: &'static str,
    pub shim_va: u32,
    /// Optional in-stock-span Mode-6 recovery veneer VA (`0x5300_3db0..0x5300_3ff0`,
    /// `R1`). When `Some`, `replacement` branches to this veneer instead of directly
    /// into the appended tail (`>= 0x5440_ce00`).
    pub veneer_va: Option<u32>,
    pub flag_mask: u32,
    pub boot_mode6_reachable: bool,
    pub expected_stock: [u8; 4],
    pub expected_stock_sha256: &'static str,
    pub replacement: [u8; 4],
    pub description: &'static str,
}

impl UiRtosHunk {
    /// Direct branch/BL/vtable target encoded in `replacement` (recovery veneer
    /// when present, otherwise `shim_va`).
    pub const fn branch_target_va(self) -> u32 {
        match self.veneer_va {
            Some(v) => v,
            None => self.shim_va,
        }
    }

    /// Byte offset of this hunk inside the `A7RTOS` partition payload.
    pub const fn rtos_offset(self) -> usize {
        (self.va - GR4_V121_RTOS_BASE_VA) as usize
    }

    /// Byte offset of this hunk inside unpacked `gr4_full.bin`.
    pub const fn full_offset(self) -> usize {
        (GR4_V121_RTOS_FULL_OFFSET + (self.va - GR4_V121_RTOS_BASE_VA)) as usize
    }
}

/// All 22 Instant UI On `A7RTOS` 4-byte patch hunks (`15` Tier 1 + `7` Tier 2),
/// strictly sorted by ascending VA and pairwise disjoint.
pub const GR4_UI_HUNKS: [UiRtosHunk; 22] = [
    UiRtosHunk {
        id: "UI-T1-05",
        tier: UiTier::Tier1,
        kind: UiHunkKind::BranchLink,
        va: 0x5319_5aa0,
        shim_symbol: "ui_get_setup_anim",
        shim_va: 0x5444_01d0,
        veneer_va: None,
        flag_mask: UI_F_ZERO_ANIM,
        boot_mode6_reachable: false,
        expected_stock: [0xf0, 0x26, 0x04, 0xeb],
        expected_stock_sha256: "b831c06d8438b8e8f87763879ecb8017bbb85566dfe2db8b9bb0099df2fa9420",
        replacement: [0xca, 0xa9, 0x4a, 0xeb],
        description: "PlaybackSingleController override SetupAnimation to Off (no NVRAM write)",
    },
    UiRtosHunk {
        id: "UI-T1-03",
        tier: UiTier::Tier1,
        kind: UiHunkKind::Branch,
        va: 0x531b_b228,
        shim_symbol: "ui_goodbye_entry",
        shim_va: 0x5444_019c,
        veneer_va: Some(super::ricoh_gr4_cfw_gate::SYM_RV_UI_GOODBYE_ENTRY),
        flag_mask: UI_F_SKIP_GOODBYE,
        boot_mode6_reachable: true,
        expected_stock: [0x01, 0x30, 0xa0, 0xe3],
        expected_stock_sha256: "87ac4d96795e01007091eeb0094ceceb3645eeeab89dda23cc41a1135447a820",
        replacement: [0xe0, 0x22, 0xf9, 0xea],
        description: "GoodByeController::OnStart normal cases 0/1/10 skip 1000 ms logo hold",
    },
    UiRtosHunk {
        id: "UI-T1-02b",
        tier: UiTier::Tier1,
        kind: UiHunkKind::BranchLink,
        va: 0x531b_b63c,
        shim_symbol: "ui_lpm_wake",
        shim_va: 0x5444_0160,
        veneer_va: None,
        flag_mask: UI_F_FAST_LPM_WAKE,
        boot_mode6_reachable: false,
        expected_stock: [0x5a, 0xc0, 0x02, 0xeb],
        expected_stock_sha256: "18bead4d5091857acc83edf97b2f55839b06cafa703d487876412f3cbb8df6b1",
        replacement: [0xc7, 0x12, 0x4a, 0xeb],
        description: "LowPowerModeController::OnEvent 0x17f latched DISPON wake",
    },
    UiRtosHunk {
        id: "UI-T1-02a",
        tier: UiTier::Tier1,
        kind: UiHunkKind::BranchLink,
        va: 0x531b_b704,
        shim_symbol: "ui_lpm_enter",
        shim_va: 0x5444_0108,
        veneer_va: None,
        flag_mask: UI_F_FAST_LPM_WAKE,
        boot_mode6_reachable: false,
        expected_stock: [0x32, 0xc0, 0x02, 0xeb],
        expected_stock_sha256: "77c1e29b15790555687e10454df1f3bf30e4e6b78926d9e343d707ca10547c1e",
        replacement: [0x7f, 0x12, 0x4a, 0xeb],
        description: "LowPowerModeController::OnStart warm-panel DISPOFF instead of SLPIN",
    },
    UiRtosHunk {
        id: "UI-T2-06",
        tier: UiTier::Tier2,
        kind: UiHunkKind::BranchLink,
        va: 0x531e_b7c8,
        shim_symbol: "ui_qv_timer",
        shim_va: 0x5444_0430,
        veneer_va: None,
        flag_mask: UI_F_FAST_QV,
        boot_mode6_reachable: false,
        expected_stock: [0x9f, 0xd8, 0x01, 0xeb],
        expected_stock_sha256: "43278083ddd4f7449dbdd62651b8fbb57c11c3732959a11a0d8f2b9f2bfde39c",
        replacement: [0x18, 0x53, 0x49, 0xeb],
        description: "QuickViewController clamp hold timer > 250 ms to 250 ms",
    },
    UiRtosHunk {
        id: "UI-T1-04",
        tier: UiTier::Tier1,
        kind: UiHunkKind::BranchLink,
        va: 0x5323_7024,
        shim_symbol: "ui_welcome_timer",
        shim_va: 0x5444_01b8,
        veneer_va: None,
        flag_mask: UI_F_SKIP_WELCOME,
        boot_mode6_reachable: false,
        expected_stock: [0x88, 0xaa, 0x00, 0xeb],
        expected_stock_sha256: "69e8d258f5ce414a415d28623e608b5f9937b5f6228346160ca1189720ee13bc",
        replacement: [0x63, 0x24, 0x48, 0xeb],
        description: "WelcomeController::StartTimer clamp OOBE stage timer to 1 ms",
    },
    UiRtosHunk {
        id: "UI-T2-01",
        tier: UiTier::Tier2,
        kind: UiHunkKind::BranchLink,
        va: 0x5327_3254,
        shim_symbol: "ui_dpad_timer",
        shim_va: 0x5444_0314,
        veneer_va: Some(super::ricoh_gr4_cfw_gate::SYM_RV_UI_DPAD_TIMER),
        flag_mask: UI_F_FAST_DPAD,
        boot_mode6_reachable: true,
        expected_stock: [0xfc, 0xb9, 0xff, 0xeb],
        expected_stock_sha256: "32841d8cb0bb24120da60fcf6433bdf9dd7e8a55eabe6c7a8722b971b231680f",
        replacement: [0xdd, 0x42, 0xf6, 0xeb],
        description: "SwitchModel diagonal-chord hold 50 ms -> 20 ms",
    },
    UiRtosHunk {
        id: "UI-T2-02",
        tier: UiTier::Tier2,
        kind: UiHunkKind::Branch,
        va: 0x5327_3e08,
        shim_symbol: "ui_repeat_init",
        shim_va: 0x5444_032c,
        veneer_va: Some(super::ricoh_gr4_cfw_gate::SYM_RV_UI_REPEAT_INIT),
        flag_mask: UI_F_FAST_REPEAT,
        boot_mode6_reachable: true,
        expected_stock: [0x46, 0xcf, 0xa0, 0xe3],
        expected_stock_sha256: "19d4dbc6ed1b7755a78613b15ca7514f40ccdb4366b541ce5825a79242ae87d7",
        replacement: [0xf7, 0x3f, 0xf6, 0xea],
        description: "SwitchModel default key repeat 280/100 ms -> 180/50 ms",
    },
    UiRtosHunk {
        id: "UI-T2-03a",
        tier: UiTier::Tier2,
        kind: UiHunkKind::Branch,
        va: 0x5327_70a8,
        shim_symbol: "ui_touch_cmp",
        shim_va: 0x5444_0350,
        veneer_va: Some(super::ricoh_gr4_cfw_gate::SYM_RV_UI_TOUCH_CMP),
        flag_mask: UI_F_FAST_TOUCH,
        boot_mode6_reachable: true,
        expected_stock: [0x2b, 0x01, 0x00, 0xe3],
        expected_stock_sha256: "8b0d2ca994e0b8b5f6acefd74a14411de5bcc24fe050a62e814a4c764ae94ebd",
        replacement: [0x57, 0x33, 0xf6, 0xea],
        description: "TouchModel double-tap compare threshold 299 -> 179 ms",
    },
    UiRtosHunk {
        id: "UI-T2-03b",
        tier: UiTier::Tier2,
        kind: UiHunkKind::BranchLink,
        va: 0x5327_70e8,
        shim_symbol: "ui_touch_timer",
        shim_va: 0x5444_036c,
        veneer_va: Some(super::ricoh_gr4_cfw_gate::SYM_RV_UI_TOUCH_TIMER),
        flag_mask: UI_F_FAST_TOUCH,
        boot_mode6_reachable: true,
        expected_stock: [0x57, 0xaa, 0xff, 0xeb],
        expected_stock_sha256: "53c9546a6c770bbf713ddecbc385e8af7c81e2a74bd2658e8447a3580521c0ff",
        replacement: [0x4f, 0x33, 0xf6, 0xeb],
        description: "TouchModel double-tap timer 300 -> 180 ms",
    },
    UiRtosHunk {
        id: "UI-T1-07",
        tier: UiTier::Tier1,
        kind: UiHunkKind::BranchLink,
        va: 0x5359_5160,
        shim_symbol: "ui_slv_start",
        shim_va: 0x5444_0208,
        veneer_va: Some(super::ricoh_gr4_cfw_gate::SYM_RV_UI_SLV_START),
        flag_mask: UI_F_ZERO_ANIM,
        boot_mode6_reachable: true,
        expected_stock: [0x39, 0x32, 0xf3, 0xeb],
        expected_stock_sha256: "3f21d051b2b86f4ec19874e0d1379667944d600b8ed8ce37b1d62304db62c6a4",
        replacement: [0x38, 0xbb, 0xe9, 0xeb],
        description: "ScrollListView::ScrollTo 1 ms step with slv_dirty-gated 24/48 restore",
    },
    UiRtosHunk {
        id: "UI-T1-06",
        tier: UiTier::Tier1,
        kind: UiHunkKind::Branch,
        va: 0x535a_cd8c,
        shim_symbol: "ui_view_anim_dur",
        shim_va: 0x5444_01ec,
        veneer_va: Some(super::ricoh_gr4_cfw_gate::SYM_RV_UI_VIEW_ANIM_DUR),
        flag_mask: UI_F_ZERO_ANIM,
        boot_mode6_reachable: true,
        expected_stock: [0xac, 0x20, 0x90, 0xe5],
        expected_stock_sha256: "69906a1dd91c7484de734ea8709459efac96ad8e8e90ab4877eaa45c56c17b07",
        replacement: [0x34, 0x5c, 0xe9, 0xea],
        description: "View::MoveWithAnimation zero duration for instant SetFrame",
    },
    UiRtosHunk {
        id: "UI-T1-11a",
        tier: UiTier::Tier1,
        kind: UiHunkKind::BranchLink,
        va: 0x535b_2718,
        shim_symbol: "ui_delay_10ms",
        shim_va: 0x5444_02fc,
        veneer_va: Some(super::ricoh_gr4_cfw_gate::SYM_RV_UI_DELAY_10MS),
        flag_mask: UI_F_FAST_POLL,
        boot_mode6_reachable: true,
        expected_stock: [0x80, 0x60, 0x0d, 0xeb],
        expected_stock_sha256: "cc019f3108ae390b83d763450d4b45857bb76d2e43932d43f5dc80b850629fa5",
        replacement: [0xd9, 0x45, 0xe9, 0xeb],
        description: "HTShutdownControl Linux-wait poll A 100 ms -> 10 ms",
    },
    UiRtosHunk {
        id: "UI-T1-11b",
        tier: UiTier::Tier1,
        kind: UiHunkKind::BranchLink,
        va: 0x535b_2a80,
        shim_symbol: "ui_delay_10ms",
        shim_va: 0x5444_02fc,
        veneer_va: Some(super::ricoh_gr4_cfw_gate::SYM_RV_UI_DELAY_10MS),
        flag_mask: UI_F_FAST_POLL,
        boot_mode6_reachable: true,
        expected_stock: [0xa6, 0x5f, 0x0d, 0xeb],
        expected_stock_sha256: "0dd23bd1ec19365a2aad3a7fa66783af1876fda2f7cac20b820d6cf46eb45c64",
        replacement: [0xff, 0x44, 0xe9, 0xeb],
        description: "HTShutdownControl Linux-wait poll B 100 ms -> 10 ms",
    },
    UiRtosHunk {
        id: "UI-T1-08a",
        tier: UiTier::Tier1,
        kind: UiHunkKind::BranchLink,
        va: 0x5365_32e0,
        shim_symbol: "ui_lvc_poll_delay",
        shim_va: 0x5444_0268,
        veneer_va: None,
        flag_mask: UI_F_FAST_POLL,
        boot_mode6_reachable: false,
        expected_stock: [0x8e, 0xdd, 0x0a, 0xeb],
        expected_stock_sha256: "50f5b0b29c8c0f314e4e71b67ffedc70c8677e19888b966b3c5c9b865cee998d",
        replacement: [0xe0, 0xb3, 0x37, 0xeb],
        description: "LiveViewControl poll A 20x5 ms sub-poll (2100 ms cap preserved)",
    },
    UiRtosHunk {
        id: "UI-T1-08b",
        tier: UiTier::Tier1,
        kind: UiHunkKind::BranchLink,
        va: 0x5365_3f44,
        shim_symbol: "ui_lvc_poll_delay",
        shim_va: 0x5444_0268,
        veneer_va: None,
        flag_mask: UI_F_FAST_POLL,
        boot_mode6_reachable: false,
        expected_stock: [0x75, 0xda, 0x0a, 0xeb],
        expected_stock_sha256: "1c7db9c22a3456828ff3aca605c21f8c963bd53ee1f417089c4bc35127c38229",
        replacement: [0xc7, 0xb0, 0x37, 0xeb],
        description: "LiveViewControl poll B 20x5 ms sub-poll (2100 ms cap preserved)",
    },
    UiRtosHunk {
        id: "UI-T1-09",
        tier: UiTier::Tier1,
        kind: UiHunkKind::BranchLink,
        va: 0x5366_48b8,
        shim_symbol: "ui_delay_5ms",
        shim_va: 0x5444_02a4,
        veneer_va: None,
        flag_mask: UI_F_FAST_POLL,
        boot_mode6_reachable: false,
        expected_stock: [0x18, 0x98, 0x0a, 0xeb],
        expected_stock_sha256: "b8c05cc0d407b9c2d0326f460786c510e4d19d9169ed03730f4bc8ad65d09f01",
        replacement: [0x79, 0x6e, 0x37, 0xeb],
        description: "LiveViewProcess buffer retry delay 100 ms -> 5 ms",
    },
    UiRtosHunk {
        id: "UI-T2-04",
        tier: UiTier::Tier2,
        kind: UiHunkKind::BranchLink,
        va: 0x536c_324c,
        shim_symbol: "ui_psm_poll_delay",
        shim_va: 0x5444_0384,
        veneer_va: None,
        flag_mask: UI_F_FAST_POLL_T2,
        boot_mode6_reachable: false,
        expected_stock: [0xb3, 0x1d, 0x09, 0xeb],
        expected_stock_sha256: "db8d17f66df338afc8283e8a4ca42daada977704083556d0aec7af168df5806b",
        replacement: [0x4c, 0xf4, 0x35, 0xeb],
        description: "PlaybackScreenManager 4x4 ms sub-poll (512 ms cap, no double call)",
    },
    UiRtosHunk {
        id: "UI-T2-05",
        tier: UiTier::Tier2,
        kind: UiHunkKind::BranchLink,
        va: 0x5374_48a4,
        shim_symbol: "ui_bestill_poll_delay",
        shim_va: 0x5444_03dc,
        veneer_va: None,
        flag_mask: UI_F_FAST_POLL_T2,
        boot_mode6_reachable: false,
        expected_stock: [0x1d, 0x18, 0x07, 0xeb],
        expected_stock_sha256: "df9e292ec80fb9f5392ca115aaf25e80e2c015e644817b6f0a293bc749e25d2b",
        replacement: [0xcc, 0xee, 0x33, 0xeb],
        description: "BEStillImageProcess 50x20 ms sub-poll (10000 ms cap, no double alloc)",
    },
    UiRtosHunk {
        id: "UI-T1-10",
        tier: UiTier::Tier1,
        kind: UiHunkKind::BranchLink,
        va: 0x538f_241c,
        shim_symbol: "ui_dpc_poll_delay",
        shim_va: 0x5444_02bc,
        veneer_va: None,
        flag_mask: UI_F_FAST_POLL,
        boot_mode6_reachable: false,
        expected_stock: [0x3f, 0x61, 0x00, 0xeb],
        expected_stock_sha256: "6fcdd9744bf08491f66b44a99497f6d983b2a953c11308bdd17c49548c465af9",
        replacement: [0xa6, 0x37, 0x2d, 0xeb],
        description: "DefectPixelCorrectHardwareKb636 20x5 ms sub-poll (100 ms/log preserved)",
    },
    UiRtosHunk {
        id: "UI-T1-01a",
        tier: UiTier::Tier1,
        kind: UiHunkKind::VtableWord,
        va: 0x53dc_1fcc,
        shim_symbol: "ui_ul_onstart",
        shim_va: 0x5444_0074,
        veneer_va: None,
        flag_mask: UI_F_EARLY_HUD,
        boot_mode6_reachable: false,
        expected_stock: [0xe4, 0x04, 0x19, 0x53],
        expected_stock_sha256: "68e225af05c2dc4e9c31555f66bb17c3b5b6d95f14d1d42fe6d92df9f2e39526",
        replacement: [0x74, 0x00, 0x44, 0x54],
        description: "UltraLeggeraLiveViewController vtable[+0x1c] OnStart early HUD transition",
    },
    UiRtosHunk {
        id: "UI-T1-01b",
        tier: UiTier::Tier1,
        kind: UiHunkKind::VtableWord,
        va: 0x53dc_1fd8,
        shim_symbol: "ui_ul_onevent",
        shim_va: 0x5444_00d8,
        veneer_va: None,
        flag_mask: UI_F_EARLY_HUD,
        boot_mode6_reachable: false,
        expected_stock: [0xb8, 0x05, 0x19, 0x53],
        expected_stock_sha256: "55272cc40479cd5021dfa1c5aa0615c90a37871d483a583c8111850fa21d83cb",
        replacement: [0xd8, 0x00, 0x44, 0x54],
        description: "UltraLeggeraLiveViewController vtable[+0x28] OnEvent suppress racing 0x12b",
    },
];

/// All 44 hard-fenced `A7RTOS` / DRAM `[start, end)` VA ranges that Instant UI
/// hunks, `GR4_UI_RO_EXT`, `GR4_UI_STATE`, and `GR4_LINUX_IPC` must never
/// overlap (note `CFW_KILLSW` at `0x5505_84f4` is strictly read-only by UI).
pub const GR4_UI_FENCED_VA_RANGES: [(&str, u32, u32); 44] = [
    ("vectors_reset_l1_mmu", 0x5300_0000, 0x5300_8000),
    ("c_entry_boot_dispatch", 0x53aa_1f00, 0x53aa_2500),
    ("boot_utility_bootstrap_poll", 0x53aa_3124, 0x53aa_3198),
    ("boot_utility_fwupdate_modeset", 0x53aa_40b0, 0x53aa_4850),
    ("mode_set_operation", 0x5391_af00, 0x5391_b400),
    ("factory_fw_update_ctrl", 0x531b_5e00, 0x531b_6700),
    ("user_fw_update_ctrl", 0x531b_6c00, 0x531b_7500),
    ("fw_update_model", 0x533f_2c00, 0x533f_3600),
    ("fw_update_services", 0x5385_8000, 0x5386_1000),
    ("power_management", 0x5391_c600, 0x5391_d400),
    ("cpu_power_off_instruction", 0x537a_b100, 0x537a_b500),
    ("system_control", 0x53ab_5400, 0x53ab_ac00),
    ("goodbye_view_error", 0x531b_af54, 0x531b_b05c),
    ("goodbye_error_timer", 0x531b_b1d0, 0x531b_b228),
    ("app_shutdown_5way_gate", 0x5326_03c4, 0x5326_0670),
    ("image_clock_supplier", 0x5388_7700, 0x5388_8500),
    ("cnr_clock_service", 0x539c_5f00, 0x539c_6100),
    ("image_clock_service_driver", 0x539e_d200, 0x539f_4200),
    ("dram_controller", 0x5391_8c00, 0x5391_9000),
    ("pro_input_dram_sync", 0x53a1_b600, 0x53a1_b800),
    ("rtos_data_bss_heap_tkernel", 0x5500_0000, 0x5883_9080),
    ("mailbox_to_image1_pools", 0x5900_0000, 0x8000_0000),
    ("cmos_sensor_imx", 0x5397_3000, 0x5397_e600),
    ("sr_message", 0x536a_d000, 0x536b_0000),
    ("sric_m343", 0x537a_dd00, 0x537b_c000),
    ("sric_comm_packet_client", 0x5398_8c00, 0x5398_be00),
    ("boot_utility_sric_boot", 0x53aa_36c8, 0x53aa_38b8),
    ("mecha_sequence_control", 0x536b_3e00, 0x536b_6c00),
    ("lens_focus_control", 0x5395_2600, 0x5395_6900),
    ("shutter_control", 0x5395_7e00, 0x5395_8500),
    ("zoom_control", 0x5395_8500, 0x5395_a000),
    ("temperature", 0x5396_9000, 0x5396_a200),
    ("screen_lcd", 0x5393_0500, 0x5393_2500),
    ("lpm030m453c_panel", 0x5399_1600, 0x5399_3000),
    ("touch_panel_lcd", 0x5393_8400, 0x5393_9000),
    ("lcd_dma_driver", 0x539c_d300, 0x539c_d500),
    ("anx_dp_if", 0x5396_ca00, 0x5396_d100),
    ("anx_dp_drv", 0x5399_5000, 0x5399_c900),
    ("s1_s2_switch_chatter", 0x5390_08e0, 0x5390_0b00),
    ("store_image_process", 0x5373_0800, 0x5373_2800),
    ("store_image_queue", 0x537d_4000, 0x537d_5000),
    ("store_image_pipe_service", 0x538e_2d00, 0x538e_7c00),
    ("exfat_fat_filesystem", 0x537c_4000, 0x537d_1000),
    ("media_driver_emmc", 0x53a7_4800, 0x53a7_7000),
];

/// Returns `true` for service/recovery/updater boot modes where CFW must never arm.
pub const fn is_recovery_boot_mode(boot_mode: u32) -> bool {
    matches!(boot_mode, 5 | 6 | 7 | 10)
}

/// Encodes the 4-byte little-endian replacement word for an A32 hunk.
pub const fn encode_a32_replacement(va: u32, target: u32, kind: UiHunkKind) -> Option<[u8; 4]> {
    if !va.is_multiple_of(4) || !target.is_multiple_of(4) {
        return None;
    }
    match kind {
        UiHunkKind::VtableWord => Some(target.to_le_bytes()),
        UiHunkKind::Branch | UiHunkKind::BranchLink => {
            let delta = (target as i64) - ((va as i64) + 8);
            let imm = delta >> 2;
            if imm < -(1 << 23) || imm >= (1 << 23) {
                return None;
            }
            let op = match kind {
                UiHunkKind::Branch => 0xea00_0000u32,
                UiHunkKind::BranchLink => 0xeb00_0000u32,
                UiHunkKind::VtableWord => unreachable!(),
            };
            Some((op | ((imm as u32) & 0x00ff_ffff)).to_le_bytes())
        }
    }
}

/// Looks up a hunk in [`GR4_UI_HUNKS`] by its canonical ID (e.g. `"UI-T1-03"`).
pub fn hunk_by_id(id: &str) -> Option<&'static UiRtosHunk> {
    GR4_UI_HUNKS.iter().find(|h| h.id == id)
}

/// Iterates over all hunks belonging to `tier` (in ascending VA order).
pub fn hunks_for_tier(tier: UiTier) -> impl Iterator<Item = &'static UiRtosHunk> {
    GR4_UI_HUNKS.iter().filter(move |h| h.tier == tier)
}

/// Iterates over hunks that are unreachable in `boot_mode == 6/10` (15 of 22).
pub fn hunks_boot_mode6_unreachable() -> impl Iterator<Item = &'static UiRtosHunk> {
    GR4_UI_HUNKS.iter().filter(|h| !h.boot_mode6_reachable)
}

/// Error returned by [`apply_ui_hunks`] before mutating the target buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiPatchError {
    OutOfBounds {
        id: &'static str,
        va: u32,
        rtos_len: usize,
    },
    StockMismatch {
        id: &'static str,
        va: u32,
        expected: [u8; 4],
        actual: [u8; 4],
    },
}

/// Atomically verifies every hunk's 4-byte stock pre-image and then writes its
/// replacement word into `rtos` (leaves `rtos` untouched on any error).
pub fn apply_ui_hunks(rtos: &mut [u8], hunks: &[UiRtosHunk]) -> Result<(), UiPatchError> {
    for h in hunks {
        if h.va < GR4_V121_RTOS_BASE_VA {
            return Err(UiPatchError::OutOfBounds {
                id: h.id,
                va: h.va,
                rtos_len: rtos.len(),
            });
        }
        let off = h.rtos_offset();
        let Some(slice) = off.checked_add(4).and_then(|end| rtos.get(off..end)) else {
            return Err(UiPatchError::OutOfBounds {
                id: h.id,
                va: h.va,
                rtos_len: rtos.len(),
            });
        };
        let actual = [slice[0], slice[1], slice[2], slice[3]];
        if actual != h.expected_stock {
            return Err(UiPatchError::StockMismatch {
                id: h.id,
                va: h.va,
                expected: h.expected_stock,
                actual,
            });
        }
    }
    for h in hunks {
        let off = h.rtos_offset();
        rtos[off..off + 4].copy_from_slice(&h.replacement);
    }
    Ok(())
}

#[cfg(feature = "std")]
mod host {
    use super::*;
    use std::path::PathBuf;

    use thiserror::Error;

    use crate::{hex_sha256, hooks_root_dir};

    /// Marker comment embedded by [`transform_rc_local`] (`LX-T2-01`).
    pub const RC_LOCAL_MARKER: &str = "# gr4-cfw-ui: lx-t2-01";
    /// Marker comment embedded by [`transform_shutdown_sh`] (`LX-T2-02`).
    pub const SHUTDOWN_SH_MARKER: &str = "# gr4-cfw-ui: lx-t2-02";

    const REVISIONS_LOOP: &str = "\
MOD_REVISIONS=/etc/revisions
for f in `ls $MOD_REVISIONS`; do
    logger -t version `cat $MOD_REVISIONS/$f`
done";

    const CAMCTLD_READY_POLL: &str = "until [ -f \"/tmp/camctld_ready\" ]; do usleep 100000; done";
    const MOUNTED_POLL: &str = "until [ -f \"/tmp/mounted\" ]; do usleep 100000; done";
    const MTP_USB_POLL: &str = "until [ -e \"/dev/mtp_usb\" ]; do usleep 100000; done";
    const BLED_SHUTDOWN_POLL: &str = "until [ -f \"/tmp/bled_shutdown\" ]; do usleep 100000; done";
    const BLED_KILL_LINE: &str = "kill `pidof bled`";
    const KERNEL_VERSION_ANCHOR: &str = "KERNEL_VERSION=$(uname -r)";
    const MOAL_INSMOD_PREFIX: &str = "insmod /lib/modules/$KERNEL_VERSION/extra/moal.ko ";
    const CAMCTLD_SUFFIX: &str = " /usr/bin/run_app /usr/bin/camctld -w &";
    const LAZY_IW612_HELPER: &str = "gr4_load_iw612.sh";
    const MOAL_WAIT_GUARD: &str = "if [ -n \"$MOAL_PID\" ]; then wait \"$MOAL_PID\"; fi";

    /// Pure-POSIX `case`-based `G4LX` IPC gate snippet.
    ///
    /// Matches `0x50ac1000 == 0x584C3447` (case-insensitive) and
    /// `0x50ac1004` having `b31` (nibble 7 in `[8-9a-f]`) plus `b20 | b21`
    /// (nibble 5 in `[37bf]`). Avoids `$((...))` so 32-bit signed `ash`
    /// arithmetic cannot overflow on `0x80000000` and malformed/empty
    /// `devmem2` output always fails closed to `GR4_UI_T2=0` under `sh -e`.
    fn g4lx_gate_snippet(marker: &str) -> String {
        format!(
            "\
{marker} (fail-closed to stock unless G4LX b31|b20|b21 + ~flags guard + non-restrict)
GR4_UI_T2=0
GR4_LX_MAGIC=\"\"
if [ ! -f /tmp/startup_mode ] || [ \"$(cat /tmp/startup_mode 2>/dev/null || true)\" != \"restrict\" ]; then
    GR4_LX_MAGIC=$({{ devmem2 0x50ac1000 w 2>/dev/null || true; }} | sed -n 's/.*: \\(0x[0-9A-Fa-f]\\{{8\\}}\\)$/\\1/p' || true)
    case \"$GR4_LX_MAGIC\" in
        0x584[Cc]3447)
            GR4_LX_FLAGS=$({{ devmem2 0x50ac1004 w 2>/dev/null || true; }} | sed -n 's/.*: \\(0x[0-9A-Fa-f]\\{{8\\}}\\)$/\\1/p' || true)
            GR4_LX_GUARD=$({{ devmem2 0x50ac1008 w 2>/dev/null || true; }} | sed -n 's/.*: \\(0x[0-9A-Fa-f]\\{{8\\}}\\)$/\\1/p' || true)
            case \"$GR4_LX_FLAGS:$GR4_LX_GUARD\" in
                0x[89AaBbCcDdEeFf][0-9AaBbCcDdEeFf][37BbFf][0-9AaBbCcDdEeFf][0-9AaBbCcDdEeFf][0-9AaBbCcDdEeFf][0-9AaBbCcDdEeFf][0-9AaBbCcDdEeFf]:0x[0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f])
                    _gr4_fh=\"0x${{GR4_LX_FLAGS#0x}}\"; _gr4_fh=\"${{_gr4_fh%????}}\"; _gr4_fl=\"0x${{GR4_LX_FLAGS#0x????}}\"
                    _gr4_gh=\"0x${{GR4_LX_GUARD#0x}}\"; _gr4_gh=\"${{_gr4_gh%????}}\"; _gr4_gl=\"0x${{GR4_LX_GUARD#0x????}}\"
                    if [ $((_gr4_fh ^ _gr4_gh)) -eq 65535 ] && [ $((_gr4_fl ^ _gr4_gl)) -eq 65535 ]; then
                        GR4_UI_T2=1
                    fi
                    ;;
            esac
            ;;
    esac
fi"
        )
    }

    /// Errors returned when an `INITFS` script fails strict anchor or SHA-256 checks.
    #[derive(Debug, Clone, PartialEq, Eq, Error)]
    pub enum InitfsTransformError {
        #[error("{script}: stock SHA-256 mismatch (expected {expected}, got {actual})")]
        Sha256Mismatch {
            script: &'static str,
            expected: &'static str,
            actual: String,
        },
        #[error("{script}: transform already applied ({marker})")]
        AlreadyTransformed {
            script: &'static str,
            marker: &'static str,
        },
        #[error("{script}: unexpected shebang (expected `{expected}`)")]
        BadShebang {
            script: &'static str,
            expected: &'static str,
        },
        #[error("{script}: expected `{anchor}` exactly once (found {found})")]
        AnchorCount {
            script: &'static str,
            anchor: &'static str,
            found: usize,
        },
        #[error("{script}: unexpected `moal.ko` background insmod count {found} (expected {expected} or lazy {helper})")]
        UnexpectedMoalCount {
            script: &'static str,
            found: usize,
            expected: usize,
            helper: &'static str,
        },
        #[error("{script}: required safety invariant missing: `{invariant}`")]
        MissingInvariant {
            script: &'static str,
            invariant: &'static str,
        },
    }

    /// Returns the path to `fw/hooks/ricoh-gr-iv/ui/`.
    pub fn gr4_ui_cave_dir() -> PathBuf {
        hooks_root_dir().join("ricoh-gr-iv").join("ui")
    }

    /// Returns the path to `fw/hooks/ricoh-gr-iv/ui/manifest.json`.
    pub fn gr4_ui_manifest_path() -> PathBuf {
        gr4_ui_cave_dir().join("manifest.json")
    }

    /// Verifies that [`GR4_UI_CAVE_BYTES`] hashes to [`GR4_UI_CAVE_SHA256`].
    pub fn verify_cave_bytes_sha256() -> bool {
        hex_sha256(&GR4_UI_CAVE_BYTES) == GR4_UI_CAVE_SHA256
    }

    fn replace_once(
        script: &'static str,
        text: &str,
        anchor: &'static str,
        replacement: &str,
    ) -> Result<String, InitfsTransformError> {
        let found = text.matches(anchor).count();
        if found != 1 {
            return Err(InitfsTransformError::AnchorCount {
                script,
                anchor,
                found,
            });
        }
        Ok(text.replacen(anchor, replacement, 1))
    }

    fn is_camctld_launch_line(line: &str) -> bool {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("CAMCTLD_LOG=") else {
            return false;
        };
        let Some(val) = rest.strip_suffix(CAMCTLD_SUFFIX) else {
            return false;
        };
        !val.is_empty() && !val.chars().any(char::is_whitespace)
    }

    fn leading_ws(line: &str) -> &str {
        let trimmed_len = line.trim_start().len();
        &line[..line.len() - trimmed_len]
    }

    /// Applies `LX-T2-01` to stock `etc/rc.local` after verifying [`STOCK_RC_LOCAL_SHA256`].
    pub fn transform_stock_rc_local(input: &str) -> Result<String, InitfsTransformError> {
        let actual = hex_sha256(input.as_bytes());
        if actual != STOCK_RC_LOCAL_SHA256 {
            return Err(InitfsTransformError::Sha256Mismatch {
                script: "etc/rc.local",
                expected: STOCK_RC_LOCAL_SHA256,
                actual,
            });
        }
        transform_rc_local(input)
    }

    /// Applies the clean-room `LX-T2-01` fast-boot transform to `etc/rc.local`.
    ///
    /// Composes cleanly with the battery pillar's `INITFS` transforms in either
    /// order:
    /// - Keeps the single `CAMCTLD_LOG=... /usr/bin/run_app /usr/bin/camctld -w &`
    ///   line verbatim at column 0 inside `gr4_ui_start_camctld()` (accepting
    ///   `info`, `warn`, `$BT_LOG`, or `${BT_LOG:-info}`), and hoists an
    ///   immediately preceding `BT_FLAGS=`/`BT_LOG=` assignment when safe.
    /// - Leaves `WEBAPID_LOG_LEVEL=...` (lazy `webapid`), `SYSMGRD_LOG`,
    ///   `NETMGRD_LOG`, `BLESRVD_LOG`, `MTPD_LOG_LEVEL`, `/dev/mtp_usb`
    ///   (`usleep 100000`), and GPIO `425` (`ENABLE_GET_BT_MODULE_SLEEPING=1`)
    ///   completely untouched.
    /// - Captures `MOAL_PID=$!` on all 12 `moal.ko` background `insmod` lines
    ///   (or on a backgrounded `gr4_load_iw612.sh` when lazy Wi-Fi loading has
    ///   factored them out) and replaces `wait %1` with
    ///   `if [ -n "$MOAL_PID" ]; then wait "$MOAL_PID"; fi`.
    /// - Keeps `/tmp/{tsmc,umc,support_5g}` creation strictly before `bled`.
    pub fn transform_rc_local(input: &str) -> Result<String, InitfsTransformError> {
        const SCRIPT: &str = "etc/rc.local";
        if input.contains(RC_LOCAL_MARKER) {
            return Err(InitfsTransformError::AlreadyTransformed {
                script: SCRIPT,
                marker: RC_LOCAL_MARKER,
            });
        }
        if !input.starts_with("#!/bin/sh -e\n") {
            return Err(InitfsTransformError::BadShebang {
                script: SCRIPT,
                expected: "#!/bin/sh -e",
            });
        }
        for invariant in [
            "ENABLE_GET_BT_MODULE_SLEEPING=1",
            "echo 425 > /sys/class/gpio/export",
            MTP_USB_POLL,
        ] {
            if !input.contains(invariant) {
                return Err(InitfsTransformError::MissingInvariant {
                    script: SCRIPT,
                    invariant,
                });
            }
        }

        let gate = g4lx_gate_snippet(RC_LOCAL_MARKER);
        let rev_repl = format!(
            "\
{gate}

MOD_REVISIONS=/etc/revisions
if [ \"$GR4_UI_T2\" = \"1\" ]; then
    (
        for f in `ls $MOD_REVISIONS`; do
            logger -t version `cat $MOD_REVISIONS/$f`
        done
    ) &
else
    for f in `ls $MOD_REVISIONS`; do
        logger -t version `cat $MOD_REVISIONS/$f`
    done
fi"
        );
        let text = replace_once(SCRIPT, input, REVISIONS_LOOP, &rev_repl)?;

        let lines: Vec<&str> = text.lines().collect();
        let trailing_nl = text.ends_with('\n');

        let kv_indices: Vec<usize> = lines
            .iter()
            .enumerate()
            .filter_map(|(i, l)| (*l == KERNEL_VERSION_ANCHOR).then_some(i))
            .collect();
        if kv_indices.len() != 1 {
            return Err(InitfsTransformError::AnchorCount {
                script: SCRIPT,
                anchor: KERNEL_VERSION_ANCHOR,
                found: kv_indices.len(),
            });
        }
        let kv_idx = kv_indices[0];

        let cam_indices: Vec<usize> = lines
            .iter()
            .enumerate()
            .filter_map(|(i, l)| is_camctld_launch_line(l).then_some(i))
            .collect();
        if cam_indices.len() != 1 {
            return Err(InitfsTransformError::AnchorCount {
                script: SCRIPT,
                anchor: "CAMCTLD_LOG=<level> /usr/bin/run_app /usr/bin/camctld -w &",
                found: cam_indices.len(),
            });
        }
        let cam_idx = cam_indices[0];
        if cam_idx <= kv_idx {
            return Err(InitfsTransformError::MissingInvariant {
                script: SCRIPT,
                invariant: "camctld launch follows KERNEL_VERSION",
            });
        }
        let cam_line = lines[cam_idx].trim().to_string();

        // If a prior battery transform placed `BT_FLAGS=` / `BT_LOG=` right
        // before `camctld` (and its helper isn't defined inside the Wi-Fi
        // block), hoist those lines into `gr4_ui_start_camctld()` so `BT_LOG`
        // is already initialized when `camctld` starts early.
        let mut hoist_start = cam_idx;
        if cam_line.contains("BT_LOG") {
            let helper_between = lines[kv_idx + 1..cam_idx]
                .iter()
                .any(|l| l.trim_start().starts_with("gr4_bt_flags()"));
            if !helper_between {
                while hoist_start > kv_idx + 1 {
                    let prev = lines[hoist_start - 1].trim();
                    if prev.starts_with("BT_FLAGS=") || prev.starts_with("BT_LOG=") {
                        hoist_start -= 1;
                    } else {
                        break;
                    }
                }
            }
        }
        let hoisted_bt: Vec<&str> = lines[hoist_start..cam_idx].to_vec();

        let has_lazy_helper = text.contains(LAZY_IW612_HELPER);
        let mut moal_count = 0usize;
        let mut wait_pct1_count = 0usize;
        let mut existing_moal_wait = false;
        let mut out_lines: Vec<String> = Vec::with_capacity(lines.len() + 32);

        for (i, &line) in lines.iter().enumerate() {
            if i >= hoist_start && i < cam_idx {
                continue;
            }
            if i == kv_idx {
                out_lines.push(line.to_string());
                out_lines.push(String::new());
                out_lines.push("MOAL_PID=\"\"".to_string());
                out_lines.push("gr4_ui_start_camctld() {".to_string());
                for bt_line in &hoisted_bt {
                    out_lines.push((*bt_line).to_string());
                }
                if cam_line.contains("BT_LOG") && hoisted_bt.is_empty() {
                    out_lines.push(": \"${BT_LOG:=info}\"".to_string());
                }
                out_lines.push(cam_line.clone());
                out_lines.push("}".to_string());
                out_lines.push("if [ \"$GR4_UI_T2\" = \"1\" ]; then".to_string());
                out_lines.push("    gr4_ui_start_camctld".to_string());
                out_lines.push("fi".to_string());
                continue;
            }
            if i == cam_idx {
                out_lines.push("if [ \"$GR4_UI_T2\" != \"1\" ]; then".to_string());
                out_lines.push("    gr4_ui_start_camctld".to_string());
                out_lines.push("fi".to_string());
                continue;
            }

            let trimmed = line.trim();
            let next_is_capture = lines.get(i + 1).is_some_and(|n| n.trim() == "MOAL_PID=$!");

            if trimmed.starts_with(MOAL_INSMOD_PREFIX) && trimmed.ends_with(" &") {
                moal_count += 1;
                out_lines.push(line.to_string());
                if !next_is_capture {
                    out_lines.push(format!("{}MOAL_PID=$!", leading_ws(line)));
                }
                continue;
            }
            if has_lazy_helper
                && !trimmed.starts_with('#')
                && trimmed.contains(LAZY_IW612_HELPER)
                && trimmed.ends_with(" &")
            {
                out_lines.push(line.to_string());
                if !next_is_capture {
                    out_lines.push(format!("{}MOAL_PID=$!", leading_ws(line)));
                }
                continue;
            }
            if trimmed == "wait %1" {
                wait_pct1_count += 1;
                out_lines.push(format!("{}{MOAL_WAIT_GUARD}", leading_ws(line)));
                continue;
            }
            if trimmed.contains("wait \"$MOAL_PID\"") {
                existing_moal_wait = true;
            }
            out_lines.push(line.to_string());
        }

        if moal_count != STOCK_RC_LOCAL_MOAL_BRANCHES && !(moal_count == 0 && has_lazy_helper) {
            return Err(InitfsTransformError::UnexpectedMoalCount {
                script: SCRIPT,
                found: moal_count,
                expected: STOCK_RC_LOCAL_MOAL_BRANCHES,
                helper: LAZY_IW612_HELPER,
            });
        }
        if wait_pct1_count != 1 && !(wait_pct1_count == 0 && existing_moal_wait) {
            return Err(InitfsTransformError::AnchorCount {
                script: SCRIPT,
                anchor: "wait %1",
                found: wait_pct1_count,
            });
        }

        let mut out = out_lines.join("\n");
        if trailing_nl {
            out.push('\n');
        }

        let cam_poll_repl = "\
if [ \"$GR4_UI_T2\" = \"1\" ]; then
    until [ -f \"/tmp/camctld_ready\" ]; do usleep 10000; done
else
    until [ -f \"/tmp/camctld_ready\" ]; do usleep 100000; done
fi";
        out = replace_once(SCRIPT, &out, CAMCTLD_READY_POLL, cam_poll_repl)?;

        let mounted_poll_repl = "\
if [ \"$GR4_UI_T2\" = \"1\" ]; then
    until [ -f \"/tmp/mounted\" ]; do usleep 10000; done
else
    until [ -f \"/tmp/mounted\" ]; do usleep 100000; done
fi";
        out = replace_once(SCRIPT, &out, MOUNTED_POLL, mounted_poll_repl)?;

        // Verify post-conditions: /dev/mtp_usb stays at 100 ms, GPIO 425 stays,
        // and any /tmp/{tsmc,umc,support_5g} touch precedes bled launch.
        if out.matches(MTP_USB_POLL).count() != 1 {
            return Err(InitfsTransformError::MissingInvariant {
                script: SCRIPT,
                invariant: MTP_USB_POLL,
            });
        }
        if let Some(bled_pos) = out.find("/usr/bin/bled") {
            for marker in ["touch /tmp/tsmc", "touch /tmp/umc", "touch /tmp/support_5g"] {
                if let Some(pos) = out.rfind(marker) {
                    if pos >= bled_pos {
                        return Err(InitfsTransformError::MissingInvariant {
                            script: SCRIPT,
                            invariant: "fab/5g marker touch precedes bled",
                        });
                    }
                }
            }
        }
        Ok(out)
    }

    /// Applies `LX-T2-02` to stock `usr/bin/shutdown.sh` after verifying [`STOCK_SHUTDOWN_SH_SHA256`].
    pub fn transform_stock_shutdown_sh(input: &str) -> Result<String, InitfsTransformError> {
        let actual = hex_sha256(input.as_bytes());
        if actual != STOCK_SHUTDOWN_SH_SHA256 {
            return Err(InitfsTransformError::Sha256Mismatch {
                script: "usr/bin/shutdown.sh",
                expected: STOCK_SHUTDOWN_SH_SHA256,
                actual,
            });
        }
        transform_shutdown_sh(input)
    }

    /// Applies the clean-room `LX-T2-02` fast-shutdown transform to `usr/bin/shutdown.sh`.
    ///
    /// Leaves the `webapid` line (stock or battery-guarded), `netmgrd`,
    /// `syslogd`, `klogd`, and `umount /media/storage*` completely untouched.
    pub fn transform_shutdown_sh(input: &str) -> Result<String, InitfsTransformError> {
        const SCRIPT: &str = "usr/bin/shutdown.sh";
        if input.contains(SHUTDOWN_SH_MARKER) {
            return Err(InitfsTransformError::AlreadyTransformed {
                script: SCRIPT,
                marker: SHUTDOWN_SH_MARKER,
            });
        }
        if !input.starts_with("#!/bin/sh\n") {
            return Err(InitfsTransformError::BadShebang {
                script: SCRIPT,
                expected: "#!/bin/sh",
            });
        }
        for invariant in [
            "pidof webapid",
            "kill `pidof netmgrd`",
            "kill `pidof syslogd`",
            "kill `pidof klogd`",
            "umount /media/storage*",
        ] {
            if !input.contains(invariant) {
                return Err(InitfsTransformError::MissingInvariant {
                    script: SCRIPT,
                    invariant,
                });
            }
        }

        let gate = g4lx_gate_snippet(SHUTDOWN_SH_MARKER);
        // F4: Clear G4LX header on shutdown ONLY when G4LX holds magic 0x584C3447
        // (checked directly even if /tmp/startup_mode is `restrict`), so Stage-0
        // Linux performs 0 /dev/mem writes and clean warm reboots never leave stale G4LX.
        let rev_repl = format!(
            "\
{gate}
_sd_lx=\"$GR4_LX_MAGIC\"
if [ -z \"$_sd_lx\" ]; then
    _sd_lx=$({{ devmem2 0x50ac1000 w 2>/dev/null || true; }} | sed -n 's/.*: \\(0x[0-9A-Fa-f]\\{{8\\}}\\)$/\\1/p' || true)
fi
case \"$_sd_lx\" in
    0x584[Cc]3447)
        devmem2 0x50ac1000 w 0 >/dev/null 2>&1 || true
        devmem2 0x50ac1004 w 0 >/dev/null 2>&1 || true
        devmem2 0x50ac1008 w 0 >/dev/null 2>&1 || true
        devmem2 0x50ac100c w 0 >/dev/null 2>&1 || true
        ;;
esac

if [ \"$GR4_UI_T2\" != \"1\" ]; then
    MOD_REVISIONS=/etc/revisions
    for f in `ls $MOD_REVISIONS`; do
        logger -t version `cat $MOD_REVISIONS/$f`
    done
fi"
        );
        let mut out = replace_once(SCRIPT, input, REVISIONS_LOOP, &rev_repl)?;

        let bled_kill_repl = "\
if [ \"$GR4_UI_T2\" = \"1\" ]; then
    BLED_PID=$(pidof bled 2>/dev/null || true)
    [ -n \"$BLED_PID\" ] && kill $BLED_PID
else
    kill `pidof bled`
fi";
        out = replace_once(SCRIPT, &out, BLED_KILL_LINE, bled_kill_repl)?;

        let bled_poll_repl = "\
if [ \"$GR4_UI_T2\" = \"1\" ]; then
    if [ -n \"$BLED_PID\" ]; then
        until [ -f \"/tmp/bled_shutdown\" ]; do usleep 10000; done
    fi
else
    until [ -f \"/tmp/bled_shutdown\" ]; do usleep 100000; done
fi";
        out = replace_once(SCRIPT, &out, BLED_SHUTDOWN_POLL, bled_poll_repl)?;
        Ok(out)
    }
}

#[cfg(feature = "std")]
pub use host::{
    gr4_ui_cave_dir, gr4_ui_manifest_path, transform_rc_local, transform_shutdown_sh,
    transform_stock_rc_local, transform_stock_shutdown_sh, verify_cave_bytes_sha256,
    InitfsTransformError, RC_LOCAL_MARKER, SHUTDOWN_SH_MARKER,
};

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use crate::hex_sha256;
    use crate::targets::ricoh_gr4::{
        GR4_CAVE_A_MAX, GR4_CAVE_A_VA, GR4_CAVE_B_MAX, GR4_CAVE_B_VA, GR4_CORE3_IPC_PAGE_VA,
        GR4_HOOKS_RO_EXT_MAX, GR4_HOOKS_RO_EXT_VA, GR4_PYRAMID_RO_EXT_MAX, GR4_PYRAMID_RO_EXT_VA,
        GR4_V121_HOOK_SITES,
    };

    fn overlaps(a0: u32, a1: u32, b0: u32, b1: u32) -> bool {
        a0 < b1 && b0 < a1
    }

    #[test]
    fn cave_and_hunks_match_manifest_and_encodings() {
        assert_eq!(GR4_UI_CAVE_BYTES.len(), GR4_UI_CAVE_LEN);
        const { assert!(GR4_UI_CAVE_LEN <= GR4_UI_CAVE_RESERVED_BYTES) };
        assert!(verify_cave_bytes_sha256());

        // Literal pool words at tail match canonical ABI constants.
        let lit_off = (GR4_UI_CAVE_LITPOOL_VA - GR4_UI_CAVE_VA) as usize;
        let read_w =
            |o: usize| u32::from_le_bytes(GR4_UI_CAVE_BYTES[o..o + 4].try_into().expect("4 bytes"));
        assert_eq!(read_w(lit_off), CFW_KILLSW_MAGIC_VA);
        assert_eq!(read_w(lit_off + 4), CFW_BOOT_MAGIC);
        assert_eq!(read_w(lit_off + 8), GR4_UI_STATE_VA);
        assert_eq!(read_w(lit_off + 12), GR4_UI_STATE_MAGIC);

        assert_eq!(hunks_for_tier(UiTier::Tier1).count(), 15);
        assert_eq!(hunks_for_tier(UiTier::Tier2).count(), 7);
        assert_eq!(hunks_boot_mode6_unreachable().count(), 13);
        assert_eq!(
            GR4_UI_HUNKS
                .iter()
                .filter(|h| h.boot_mode6_reachable)
                .count(),
            9
        );

        let mut prev_end = 0u32;
        for h in GR4_UI_HUNKS {
            assert!(h.va.is_multiple_of(4), "{} unaligned", h.id);
            assert!(h.va >= GR4_V121_RTOS_BASE_VA);
            assert!(h.va + 4 <= GR4_V121_RTOS_BASE_VA + GR4_V121_RTOS_SIZE);
            assert!(h.va >= prev_end, "{} not strictly sorted/disjoint", h.id);
            prev_end = h.va + 4;

            assert_eq!(
                hex_sha256(&h.expected_stock),
                h.expected_stock_sha256,
                "{} stock sha256",
                h.id
            );
            assert_eq!(
                encode_a32_replacement(h.va, h.branch_target_va(), h.kind),
                Some(h.replacement),
                "{} replacement encoding",
                h.id
            );
            if h.boot_mode6_reachable {
                assert!(
                    h.veneer_va
                        .is_some_and(|v| (0x5300_3db0..0x5300_4000).contains(&v)),
                    "mode-6-reachable {} must use in-stock-span recovery veneer",
                    h.id
                );
            }
            assert_eq!(
                GR4_UI_CAVE_SYMBOLS
                    .iter()
                    .find(|(n, _)| *n == h.shim_symbol)
                    .map(|(_, v)| *v),
                Some(h.shim_va),
                "{} shim symbol",
                h.id
            );
            match h.tier {
                UiTier::Tier1 => assert_ne!(h.flag_mask & UI_F_TIER1_MASK, 0),
                UiTier::Tier2 => assert_ne!(h.flag_mask & UI_F_TIER2_MASK, 0),
            }
            assert_eq!(hunk_by_id(h.id), Some(&h));
        }

        // 1:1 parity against manifest.json.
        let manifest: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(gr4_ui_manifest_path()).expect("read manifest.json"),
        )
        .expect("parse manifest.json");
        assert_eq!(manifest["cave"]["sha256"], GR4_UI_CAVE_SHA256);
        assert_eq!(manifest["cave"]["byte_len"], GR4_UI_CAVE_LEN);
        assert_eq!(manifest["abi"]["cfw_boot_magic"], "0x47523431");
        assert_eq!(manifest["abi"]["cfw_flag_instant_ui_t1"], "0x00100000");
        assert_eq!(manifest["abi"]["cfw_flag_instant_ui_t2"], "0x00200000");
        assert_eq!(manifest["abi"]["linux_ipc_magic"], "0x584c3447");
        let m_syms = manifest["cave"]["symbols"]
            .as_object()
            .expect("symbols obj");
        assert_eq!(m_syms.len(), GR4_UI_CAVE_SYMBOLS.len());
        for (name, va) in GR4_UI_CAVE_SYMBOLS {
            assert_eq!(m_syms[name], format!("0x{va:08x}"));
        }
        let m_hunks = manifest["hunks"].as_array().expect("hunks array");
        assert_eq!(m_hunks.len(), GR4_UI_HUNKS.len());
        for (mh, h) in m_hunks.iter().zip(GR4_UI_HUNKS.iter()) {
            assert_eq!(mh["id"], h.id);
            assert_eq!(mh["va"], format!("0x{:08x}", h.va));
            assert_eq!(mh["shim_va"], format!("0x{:08x}", h.shim_va));
            assert_eq!(mh["boot_mode6_reachable"], h.boot_mode6_reachable);
            assert_eq!(mh["expected_stock_sha256"], h.expected_stock_sha256);
            let repl_hex: String = h.replacement.iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(mh["replacement_hex"], repl_hex);
            let stock_hex: String = h
                .expected_stock
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            assert_eq!(mh["expected_stock_hex"], stock_hex);
        }
    }

    #[test]
    fn zero_overlaps_with_fences_and_sibling_pillars() {
        let mut owned: Vec<(&str, u32, u32)> = GR4_UI_HUNKS
            .iter()
            .map(|h| (h.id, h.va, h.va + 4))
            .collect();
        owned.push((
            "GR4_UI_RO_EXT",
            GR4_UI_CAVE_VA,
            GR4_UI_CAVE_VA + GR4_UI_CAVE_RESERVED_BYTES as u32,
        ));
        owned.push((
            "GR4_UI_STATE",
            GR4_UI_STATE_VA,
            GR4_UI_STATE_VA + GR4_UI_STATE_LEN as u32,
        ));
        owned.push((
            "GR4_LINUX_IPC",
            GR4_LINUX_IPC_VA,
            GR4_LINUX_IPC_VA + GR4_LINUX_IPC_LEN as u32,
        ));

        for (on, os, oe) in &owned {
            for (fnm, fs_, fe) in GR4_UI_FENCED_VA_RANGES {
                assert!(
                    !overlaps(*os, *oe, fs_, fe),
                    "{on} [{os:#x}..{oe:#x}) overlaps fence {fnm} [{fs_:#x}..{fe:#x})"
                );
            }
        }

        // Sibling unified-map reservations (FW, AF, BATT).
        let sibling_regions: &[(&str, u32, u32)] = &[
            ("CAVE_B", GR4_CAVE_B_VA, GR4_CAVE_B_VA + GR4_CAVE_B_MAX),
            ("CAVE_A", GR4_CAVE_A_VA, GR4_CAVE_A_VA + GR4_CAVE_A_MAX),
            ("shared_ui_init_bm6", 0x5318_3a70, 0x5318_3a9c),
            ("CFW_KILLSW_LMA", CFW_KILLSW_LMA_VA, 0x5440_ce00),
            ("RO_EXT_PAD", 0x5440_ce00, 0x5440_f000),
            ("CFW_HDR_FW1", 0x5440_f000, 0x5441_0000),
            (
                "HOOKS_RO_EXT",
                GR4_HOOKS_RO_EXT_VA,
                GR4_HOOKS_RO_EXT_VA + GR4_HOOKS_RO_EXT_MAX,
            ),
            (
                "PYRAMID_RO_EXT",
                GR4_PYRAMID_RO_EXT_VA,
                GR4_PYRAMID_RO_EXT_VA + GR4_PYRAMID_RO_EXT_MAX,
            ),
            ("AF_RO_EXT_ALL", 0x5441_0000, 0x5444_0000),
            ("BATT_RO_EXT_RSV", 0x5445_0000, 0x5446_0000),
            ("CFW_KILLSW", CFW_KILLSW_MAGIC_VA, 0x5505_8500),
            ("TRK_PIVOT_STK", 0x58f5_8000, 0x58f7_0000),
            ("AF_STATE_STAGE", 0x58fe_0000, 0x58fe_2000),
            ("AF_CORE3_IPC", GR4_CORE3_IPC_PAGE_VA, 0x50ac_1000),
            ("GR4_BATT_STATE", 0x50ac_1020, 0x50ac_1040),
        ];
        // AF P01..P23 + R01..R07 and BATT 13 hunks (4 B each).
        let sibling_hunks: &[u32] = &[
            0x5363_f6ec,
            0x5363_e1f0,
            0x5363_e730,
            0x5362_3338,
            0x5362_68f4,
            0x5362_6974,
            0x5362_68e8,
            0x5362_6cd8,
            0x5362_6a44,
            0x5362_2a0c,
            0x5363_3fc4,
            0x5360_e330,
            0x5360_e390,
            0x5360_e3fc,
            0x5360_e4a4,
            0x5360_e6e8,
            0x5360_e4d8,
            0x5366_57c4,
            0x538e_91f8,
            0x5389_6f94,
            0x5367_4ff8,
            0x5365_bf48,
            0x5365_3ea8,
            0x5363_4290,
            0x5388_55a8,
            0x5388_561c,
            0x5388_5694,
            0x5388_5708,
            0x5363_3a08,
            0x5361_a1a4,
            // BATT BT-T1-01..08 + BT-T2-01..03
            0x5326_1248,
            0x5326_1218,
            0x5326_1648,
            0x5326_1308,
            0x5326_1354,
            0x5326_b614,
            0x5326_b674,
            0x5326_b464,
            0x5326_b6a0,
            0x5326_1254,
            0x53ad_3c74,
            0x5391_5024,
            0x535b_0d18,
        ];
        for (on, os, oe) in &owned {
            for (sn, ss, se) in sibling_regions {
                assert!(!overlaps(*os, *oe, *ss, *se), "{on} overlaps {sn}");
            }
            for &va in sibling_hunks {
                assert!(!overlaps(*os, *oe, va, va + 4), "{on} overlaps {va:#x}");
            }
            for site in GR4_V121_HOOK_SITES {
                assert!(
                    !overlaps(*os, *oe, site.va, site.va + 4),
                    "{on} overlaps GR4_V121_HOOK_SITES {}",
                    site.name
                );
            }
        }
    }

    #[test]
    fn state_roundtrip_and_atomic_apply() {
        let mut st = Gr4UiState::armed(UI_F_ALL_MASK);
        st.lpm_bl_only = 1;
        st.ul_queued = 1;
        st.slv_dirty = 1;
        let bytes = st.to_le_bytes();
        assert_eq!(bytes[8], 1);
        assert_eq!(bytes[9], 1);
        assert_eq!(bytes[10], 1);
        assert_eq!(Gr4UiState::from_le_bytes(bytes), st);
        assert_eq!(Gr4UiState::ZEROED.to_le_bytes(), [0u8; 16]);

        for m in [5, 6, 7, 10] {
            assert!(is_recovery_boot_mode(m));
        }
        for m in [0, 1, 2, 3, 4, 8, 9] {
            assert!(!is_recovery_boot_mode(m));
        }

        let mut tiny = [0u8; 16];
        assert!(matches!(
            apply_ui_hunks(&mut tiny, &GR4_UI_HUNKS[..1]),
            Err(UiPatchError::OutOfBounds { .. })
        ));

        let mut buf = vec![0u8; GR4_V121_RTOS_SIZE as usize];
        for h in &GR4_UI_HUNKS[..21] {
            let o = h.rtos_offset();
            buf[o..o + 4].copy_from_slice(&h.expected_stock);
        }
        // Last hunk intentionally mismatched -> first 21 must remain untouched.
        assert!(matches!(
            apply_ui_hunks(&mut buf, &GR4_UI_HUNKS),
            Err(UiPatchError::StockMismatch {
                id: "UI-T1-01b",
                ..
            })
        ));
        let first = GR4_UI_HUNKS[0];
        assert_eq!(
            &buf[first.rtos_offset()..first.rtos_offset() + 4],
            &first.expected_stock
        );
        let last = GR4_UI_HUNKS[21];
        buf[last.rtos_offset()..last.rtos_offset() + 4].copy_from_slice(&last.expected_stock);
        apply_ui_hunks(&mut buf, &GR4_UI_HUNKS).expect("apply all 22");
        for h in GR4_UI_HUNKS {
            assert_eq!(&buf[h.rtos_offset()..h.rtos_offset() + 4], &h.replacement);
        }
    }

    fn synthetic_rc_local() -> String {
        let mut s = String::from(
            "\
#!/bin/sh -e
ENABLE_GET_BT_MODULE_SLEEPING=1
stty -F /dev/ttyUSI1 115200
syslogd -s 200 -b 4
klogd

MOD_REVISIONS=/etc/revisions
for f in `ls $MOD_REVISIONS`; do
    logger -t version `cat $MOD_REVISIONS/$f`
done

stty -F /dev/ttyUSI1 crtscts
if [ \"${ENABLE_GET_BT_MODULE_SLEEPING}\" = \"1\" ]; then
\techo 425 > /sys/class/gpio/export
fi
REGION_CODE=$(devmem2 0x4fe90100 w | sed -n 's/.*: \\(0x[0-9A-Fa-f]\\{8\\}\\)$/\\1/p')
export FAB_CODE=$(devmem2 0x4fe90110 w | sed -n 's/.*: \\(0x[0-9A-Fa-f]\\{8\\}\\)$/\\1/p')
KERNEL_VERSION=$(uname -r)
if [ \"$FAB_CODE\" = \"0x00000001\" ]; then
    touch /tmp/tsmc
",
        );
        let regions = [
            "0x00000000",
            "0x00000001",
            "0x00000100",
            "0x00001000",
            "0x00010000",
            "0x00100000",
        ];
        for (fab_idx, fab_name) in ["tsmc", "umc"].iter().enumerate() {
            if fab_idx == 1 {
                s.push_str("elif [ \"$FAB_CODE\" = \"0x00000010\" ]; then\n    touch /tmp/umc\n");
            }
            for (ri, rc) in regions.iter().enumerate() {
                let kw = if ri == 0 { "if" } else { "elif" };
                s.push_str(&format!("    {kw} [ \"$REGION_CODE\" = \"{rc}\" ]; then\n"));
                if ri < 5 {
                    s.push_str("        touch /tmp/support_5g\n");
                }
                s.push_str("        iw reg set GB\n");
                s.push_str("        insmod /lib/modules/$KERNEL_VERSION/extra/mlan.ko\n");
                s.push_str(&format!(
                    "        insmod /lib/modules/$KERNEL_VERSION/extra/moal.ko cfg={fab_name}_{ri} &\n"
                ));
            }
            s.push_str("    fi\n");
        }
        s.push_str(
            "fi\n\
\n\
CAMCTLD_LOG=info /usr/bin/run_app /usr/bin/camctld -w &\n\
\n\
until [ -f \"/tmp/camctld_ready\" ]; do usleep 100000; done\n\
\n\
/usr/bin/run_app /usr/bin/usbd &\n\
SYSMGRD_LOG=info sysmgrd &\n\
\n\
MODE=`cat /tmp/startup_mode`\n\
if [ \"$MODE\" = \"restrict\" ]; then\n\
    echo \"rc.local(restrict) complete\"\n\
    exit 0\n\
fi\n\
\n\
NETMGRD_LOG=info netmgrd &\n\
\n\
wait %1\n\
\n\
BLESRVD_LOG=info /usr/bin/run_app /usr/bin/bled &\n\
\n\
until [ -f \"/tmp/mounted\" ]; do usleep 100000; done\n\
WEBAPID_LOG_LEVEL=info /usr/bin/run_app /usr/bin/webapid &\n\
\n\
until [ -e \"/dev/mtp_usb\" ]; do usleep 100000; done\n\
MTPD_LOG_LEVEL=info /usr/bin/run_app /usr/bin/mtpd &\n\
\n\
echo \"rc.local(normal) complete\"\n\
exit 0\n",
        );
        s
    }

    fn synthetic_shutdown_sh() -> &'static str {
        "\
#!/bin/sh

MOD_REVISIONS=/etc/revisions
for f in `ls $MOD_REVISIONS`; do
    logger -t version `cat $MOD_REVISIONS/$f`
done

MODE=`cat /tmp/startup_mode`
if [ \"$MODE\" = \"restrict\" ]; then
    kill `pidof syslogd`
    kill `pidof klogd`
    exit 0
fi

kill -USR1 `pidof webapid`
kill `pidof bled`
kill `pidof netmgrd`
kill `pidof syslogd`
kill `pidof klogd`
umount /media/storage*

until [ -f \"/tmp/bled_shutdown\" ]; do usleep 100000; done

exit 0
"
    }

    fn available_shells() -> Vec<(String, Vec<String>)> {
        let mut shells = vec![("/bin/sh".to_string(), Vec::new())];
        if Path::new("/usr/bin/dash").is_file() {
            shells.push(("/usr/bin/dash".to_string(), Vec::new()));
        }
        if Path::new("/usr/bin/busybox").is_file() {
            shells.push(("/usr/bin/busybox".to_string(), vec!["ash".to_string()]));
        }
        shells
    }

    fn check_shell_syntax(script: &str) {
        let dir = tempfile::tempdir().expect("tempdir");
        let p = dir.path().join("script.sh");
        fs::write(&p, script).expect("write script");
        for (bin, args) in available_shells() {
            let out = Command::new(&bin)
                .args(&args)
                .arg("-n")
                .arg(&p)
                .output()
                .expect("spawn shell -n");
            assert!(
                out.status.success(),
                "{bin} {args:?} -n failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    fn write_exec(path: &Path, body: &str) {
        fs::write(path, body).expect("write mock");
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).expect("chmod mock");
    }

    fn setup_mock_root(
        dir: &Path,
        magic: &str,
        flags: &str,
        mode: &str,
        bled_pid: &str,
    ) -> PathBuf {
        let root = dir.join("root");
        let bin = dir.join("bin");
        for sub in [
            "tmp",
            "etc/revisions",
            "sys/class/gpio",
            "dev",
            "usr/bin",
            "media/storage0",
        ] {
            fs::create_dir_all(root.join(sub)).expect("mkdir");
        }
        fs::create_dir_all(&bin).expect("mkdir bin");
        fs::write(root.join("etc/revisions/a"), "rev-a\n").expect("rev a");
        fs::write(root.join("etc/revisions/b"), "rev-b\n").expect("rev b");
        fs::write(root.join("tmp/startup_mode"), format!("{mode}\n")).expect("mode");
        let log = dir.join("trace.log");
        fs::write(&log, "").expect("init log");

        let log_s = log.display();
        let root_s = root.display();
        let guard = flags
            .strip_prefix("0x")
            .or_else(|| flags.strip_prefix("0X"))
            .and_then(|h| u32::from_str_radix(h, 16).ok())
            .map(|v| format!("0x{:08x}", !v))
            .unwrap_or_else(|| "0x00000000".to_string());
        write_exec(
            &bin.join("devmem2"),
            &format!(
                "#!/bin/sh\n\
if [ -n \"$3\" ]; then\n\
  echo \"devmem2_write $1 $3\" >> '{log_s}'\n\
  exit 0\n\
fi\n\
case \"$1\" in\n\
  0x4fe90100) echo 'Read at address  0x4FE90100 (0x0): 0x00000001' ;;\n\
  0x4fe90110) echo 'Read at address  0x4FE90110 (0x0): 0x00000001' ;;\n\
  0x50ac1000)\n\
    if [ '{magic}' = 'FAIL' ]; then echo 'bus err' >&2; exit 1; fi\n\
    echo 'Read at address  0x50AC1000 (0x0): {magic}' ;;\n\
  0x50ac1004)\n\
    if [ '{flags}' = 'FAIL' ]; then echo 'bus err' >&2; exit 1; fi\n\
    echo 'Read at address  0x50AC1004 (0x0): {flags}' ;;\n\
  0x50ac1008)\n\
    if [ '{flags}' = 'FAIL' ]; then echo 'bus err' >&2; exit 1; fi\n\
    echo 'Read at address  0x50AC1008 (0x0): {guard}' ;;\n\
  *) exit 1 ;;\n\
esac\n"
            ),
        );
        for noop in [
            "stty", "syslogd", "klogd", "mount", "iw", "sysmgrd", "netmgrd",
        ] {
            write_exec(
                &bin.join(noop),
                &format!("#!/bin/sh\necho \"{noop} $*\" >> '{log_s}'\n"),
            );
        }
        write_exec(
            &bin.join("logger"),
            &format!("#!/bin/sh\necho \"logger $*\" >> '{log_s}'\n"),
        );
        write_exec(
            &bin.join("insmod"),
            &format!(
                "#!/bin/sh\n\
case \"$1\" in\n\
  *mlan.ko) echo 'insmod_mlan' >> '{log_s}' ;;\n\
  *moal.ko)\n\
    echo 'insmod_moal_start' >> '{log_s}'\n\
    sleep 0.02\n\
    : > '{root_s}/tmp/moal_done'\n\
    echo 'insmod_moal_done' >> '{log_s}' ;;\n\
esac\n"
            ),
        );
        write_exec(
            &root.join("usr/bin/run_app"),
            &format!(
                "#!/bin/sh\n\
case \"$1\" in\n\
  *camctld)\n\
    echo \"camctld_start log=${{CAMCTLD_LOG:-}}\" >> '{log_s}'\n\
    # Stay alive until bled starts (capped) to prove wait does not block on camctld.\n\
    i=0\n\
    while [ '{mode}' = 'normal' ] && [ ! -f '{root_s}/tmp/bled_done' ] && [ \"$i\" -lt 200 ]; do\n\
      sleep 0.01; i=$((i + 1))\n\
    done\n\
    echo 'camctld_exit' >> '{log_s}' ;;\n\
  *bled)\n\
    m=0; [ -f '{root_s}/tmp/moal_done' ] && m=1\n\
    t=0; [ -f '{root_s}/tmp/tsmc' ] && t=1\n\
    g=0; [ -f '{root_s}/tmp/support_5g' ] && g=1\n\
    echo \"bled_start moal_done=$m tsmc=$t g5=$g\" >> '{log_s}'\n\
    : > '{root_s}/tmp/bled_done' ;;\n\
  *webapid) echo \"webapid_start log=${{WEBAPID_LOG_LEVEL:-}}\" >> '{log_s}' ;;\n\
  *mtpd) echo 'mtpd_start' >> '{log_s}' ;;\n\
  *usbd) echo 'usbd_start' >> '{log_s}' ;;\n\
esac\n"
            ),
        );
        write_exec(
            &bin.join("usleep"),
            &format!(
                "#!/bin/sh\n\
echo \"usleep $1\" >> '{log_s}'\n\
if [ ! -f '{root_s}/tmp/camctld_ready' ] && [ \"${{MOCK_KIND:-}}\" = 'rc' ]; then\n\
  : > '{root_s}/tmp/camctld_ready'\n\
elif [ ! -f '{root_s}/tmp/mounted' ] && [ \"${{MOCK_KIND:-}}\" = 'rc' ]; then\n\
  : > '{root_s}/tmp/mounted'\n\
elif [ ! -e '{root_s}/dev/mtp_usb' ] && [ \"${{MOCK_KIND:-}}\" = 'rc' ]; then\n\
  : > '{root_s}/dev/mtp_usb'\n\
elif [ \"${{MOCK_KIND:-}}\" = 'shutdown' ]; then\n\
  : > '{root_s}/tmp/bled_shutdown'\n\
fi\n"
            ),
        );
        write_exec(
            &bin.join("pidof"),
            &format!(
                "#!/bin/sh\n\
case \"$1\" in\n\
  bled) [ -n '{bled_pid}' ] && echo '{bled_pid}' || exit 1 ;;\n\
  webapid) echo '401' ;;\n\
  netmgrd) echo '402' ;;\n\
  syslogd) echo '403' ;;\n\
  klogd) echo '404' ;;\n\
esac\n"
            ),
        );
        write_exec(
            &bin.join("umount"),
            &format!("#!/bin/sh\necho \"umount $*\" >> '{log_s}'\n"),
        );
        write_exec(
            &root.join("usr/bin/gr4_load_iw612.sh"),
            &format!(
                "#!/bin/sh\n\
: > '{root_s}/tmp/tsmc'\n\
: > '{root_s}/tmp/support_5g'\n\
: > '{root_s}/tmp/moal_done'\n\
echo 'lazy_iw612' >> '{log_s}'\n"
            ),
        );
        bin
    }

    fn rewrite_paths_for_sandbox(script: &str, root: &Path, bin: &Path, log: &Path) -> String {
        const MOCK_CMDS: &[&str] = &[
            "devmem2", "stty", "syslogd", "klogd", "mount", "iw", "sysmgrd", "netmgrd", "logger",
            "insmod", "usleep", "pidof", "umount",
        ];
        let r = root.display().to_string();
        let mut s = script
            .replace("/tmp/", &format!("{r}/tmp/"))
            .replace("/etc/revisions", &format!("{r}/etc/revisions"))
            .replace(
                "/sys/class/gpio/export",
                &format!("{r}/sys/class/gpio/export"),
            )
            .replace("/dev/mtp_usb", &format!("{r}/dev/mtp_usb"))
            .replace("/usr/bin/run_app", &format!("{r}/usr/bin/run_app"))
            .replace(
                "/usr/bin/gr4_load_iw612.sh",
                &format!("{r}/usr/bin/gr4_load_iw612.sh"),
            )
            .replace("/media/storage*", &format!("{r}/media/storage*"));
        // Shadow shell builtin `kill` and every mocked command as POSIX shell
        // functions (invoking `/bin/sh <abs-path>`) so `busybox ash` compiled
        // with `CONFIG_FEATURE_SH_STANDALONE=y` cannot bypass `PATH` and run
        // built-in applets (e.g. `stty`, `insmod`, `logger`, `usleep`, `pidof`,
        // `mount`, `umount`) against the host.
        let mut shims = format!(
            "kill() {{ printf 'kill %s\\nkill_argc=%d %s\\n' \"$*\" \"$#\" \"$*\" >> '{}'; }}\n",
            log.display()
        );
        let b = bin.display();
        for cmd in MOCK_CMDS {
            shims.push_str(&format!("{cmd}() {{ /bin/sh '{b}/{cmd}' \"$@\"; }}\n"));
        }
        let nl = s.find('\n').expect("shebang newline");
        s.insert_str(nl + 1, &shims);
        s
    }

    fn run_sandboxed(
        shell: &(String, Vec<String>),
        script: &str,
        kind: &str,
        magic: &str,
        flags: &str,
        mode: &str,
        bled_pid: &str,
    ) -> (String, String) {
        let dir = tempfile::tempdir().expect("tempdir");
        let bin = setup_mock_root(dir.path(), magic, flags, mode, bled_pid);
        let root = dir.path().join("root");
        let log = dir.path().join("trace.log");
        let rewritten = rewrite_paths_for_sandbox(script, &root, &bin, &log);
        let sp = dir.path().join("run.sh");
        fs::write(&sp, rewritten).expect("write run.sh");

        let mut cmd = Command::new(&shell.0);
        cmd.args(&shell.1);
        if kind == "rc" {
            cmd.arg("-e");
        }
        // Intentionally omit `bin` from `PATH` so any mock missing from
        // `MOCK_CMDS` fails on every shell, not only standalone `busybox ash`.
        let path_env = std::env::var("PATH").unwrap_or_else(|_| "/usr/bin:/bin".to_string());
        let out = cmd
            .arg(&sp)
            .env("PATH", path_env)
            .env("MOCK_KIND", kind)
            .output()
            .expect("run shell");
        assert!(
            out.status.success(),
            "{shell:?} {kind} ({magic}/{flags}/{mode}) failed: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        // Let short-lived backgrounded `bled` and `camctld` finish logging before reading trace.
        if kind == "rc" && mode == "normal" {
            for _ in 0..100 {
                let t = fs::read_to_string(&log).expect("read log");
                if t.contains("bled_start") && t.contains("camctld_start") {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        }
        let trace = fs::read_to_string(&log).expect("read trace");
        let gpio = fs::read_to_string(root.join("sys/class/gpio/export"))
            .unwrap_or_else(|_| String::new());
        (trace, gpio)
    }

    fn exercise_initfs_pair(rc_src: &str, sh_src: &str) {
        let rc = transform_rc_local(rc_src).expect("transform rc.local");
        let sh = transform_shutdown_sh(sh_src).expect("transform shutdown.sh");
        check_shell_syntax(&rc);
        check_shell_syntax(&sh);
        assert!(rc.contains("if [ -n \"$MOAL_PID\" ]; then wait \"$MOAL_PID\"; fi"));
        assert!(!rc.contains("wait %1"));
        assert!(rc.contains("until [ -e \"/dev/mtp_usb\" ]; do usleep 100000; done"));
        assert!(sh.contains("[ -n \"$BLED_PID\" ] && kill $BLED_PID"));

        for shell in available_shells() {
            // Enabled (uppercase & lowercase, with extra AF/BATT bits set).
            for (magic, flags) in [("0x584C3447", "0x80300000"), ("0x584c3447", "0x83307fff")] {
                let (trace, gpio) = run_sandboxed(&shell, &rc, "rc", magic, flags, "normal", "450");
                assert_eq!(gpio.trim(), "425", "GPIO 425 must stay exported");
                let usleeps: Vec<&str> =
                    trace.lines().filter(|l| l.starts_with("usleep ")).collect();
                assert_eq!(
                    usleeps,
                    vec!["usleep 10000", "usleep 10000", "usleep 100000"],
                    "trace: {trace}"
                );
                assert!(
                    trace.contains("bled_start moal_done=1 tsmc=1 g5=1"),
                    "bled must start after moal_done and fab/5g markers: {trace}"
                );
                assert!(trace.contains("camctld_start log=info"), "trace: {trace}");
                // `camctld` sleeps 150 ms while `moal.ko` sleeps 50 ms; `bled` must not wait for `camctld_exit`.
                if let Some(exit_pos) = trace.find("camctld_exit") {
                    let bled_pos = trace.find("bled_start").expect("bled_start");
                    assert!(bled_pos < exit_pos, "waited on camctld: {trace}");
                }
            }

            // Restrict mode exits early without starting bled/webapid.
            let (rtrace, rgpio) = run_sandboxed(
                &shell,
                &rc,
                "rc",
                "0x584C3447",
                "0x80300000",
                "restrict",
                "450",
            );
            assert_eq!(rgpio.trim(), "425");
            assert!(!rtrace.contains("bled_start"));
            assert!(!rtrace.contains("webapid_start"));

            // Fail-closed matrix -> exact stock 100 ms polls & synchronous logger, no sh -e abort.
            for (magic, flags) in [
                ("0x00000000", "0x00000000"),
                ("0x47523431", "0x80300000"),
                ("0x584C3447", "0x00300000"), // missing b31
                ("0x584C3447", "0x80100000"), // T1 only (missing b21)
                ("0x584C3447", "0x80200000"), // T2 only (missing b20)
                ("0x584C3447", "garbage"),
                ("FAIL", "0x80300000"),
                ("0x584C3447", "FAIL"),
            ] {
                let (trace, gpio) = run_sandboxed(&shell, &rc, "rc", magic, flags, "normal", "450");
                assert_eq!(gpio.trim(), "425");
                let usleeps: Vec<&str> =
                    trace.lines().filter(|l| l.starts_with("usleep ")).collect();
                assert_eq!(
                    usleeps,
                    vec!["usleep 100000", "usleep 100000", "usleep 100000"],
                    "fail-closed {magic}/{flags}: {trace}"
                );
                let log_pos = trace.find("logger -t version rev-b").expect("sync logger");
                let stty_pos = trace.find("stty -F /dev/ttyUSI1 crtscts").expect("stty");
                assert!(log_pos < stty_pos, "logger must be sync when off: {trace}");
                let mlan_pos = trace.find("insmod_mlan").expect("mlan");
                let cam_pos = trace.find("camctld_start").expect("camctld");
                assert!(
                    mlan_pos < cam_pos,
                    "camctld must follow mlan when off: {trace}"
                );
            }

            // shutdown.sh enabled, bled running -> skip logger, kill 450, umount, 10 ms poll.
            let (st_on, _) = run_sandboxed(
                &shell,
                &sh,
                "shutdown",
                "0x584C3447",
                "0x80300000",
                "normal",
                "450",
            );
            assert!(!st_on.contains("logger "), "trace: {st_on}");
            assert!(st_on.contains("kill -USR1 401"), "trace: {st_on}");
            assert!(st_on.contains("kill 450"), "trace: {st_on}");
            assert!(st_on.contains("kill 402"), "trace: {st_on}");
            assert!(st_on.contains("kill 403"), "trace: {st_on}");
            assert!(st_on.contains("kill 404"), "trace: {st_on}");
            assert!(st_on.contains("umount "), "trace: {st_on}");
            assert!(st_on.contains("usleep 10000"), "trace: {st_on}");
            assert!(!st_on.contains("usleep 100000"), "trace: {st_on}");

            // shutdown.sh enabled, multiple bled PIDs -> passed as separate argv tokens.
            let (st_multi, _) = run_sandboxed(
                &shell,
                &sh,
                "shutdown",
                "0x584C3447",
                "0x80300000",
                "normal",
                "450 451",
            );
            assert!(
                st_multi.contains("kill_argc=2 450 451"),
                "trace: {st_multi}"
            );

            // shutdown.sh enabled, bled absent -> no empty kill, no hang/poll, umount still runs.
            let (st_nobled, _) = run_sandboxed(
                &shell,
                &sh,
                "shutdown",
                "0x584C3447",
                "0x80300000",
                "normal",
                "",
            );
            assert!(!st_nobled.contains("logger "));
            assert!(!st_nobled.lines().any(|l| l == "kill "));
            assert!(!st_nobled.contains("usleep "));
            assert!(st_nobled.contains("umount "));

            // shutdown.sh disabled / failing devmem2 -> exact stock logger + 100 ms poll + umount.
            for (magic, flags) in [("0x00000000", "0x00000000"), ("FAIL", "FAIL")] {
                let (st_off, _) =
                    run_sandboxed(&shell, &sh, "shutdown", magic, flags, "normal", "450");
                assert!(st_off.contains("logger -t version rev-a"));
                assert!(st_off.contains("kill 450"));
                assert!(st_off.contains("umount "));
                assert!(st_off.contains("usleep 100000"));
            }
        }
    }

    #[test]
    fn qm_ui_01_synthetic_initfs_transforms_and_batt_composition() {
        let rc_src = synthetic_rc_local();
        let sh_src = synthetic_shutdown_sh();
        exercise_initfs_pair(&rc_src, sh_src);

        // Negative checks.
        assert!(matches!(
            transform_stock_rc_local(&rc_src),
            Err(InitfsTransformError::Sha256Mismatch { .. })
        ));
        assert!(matches!(
            transform_stock_shutdown_sh(sh_src),
            Err(InitfsTransformError::Sha256Mismatch { .. })
        ));
        let rc_once = transform_rc_local(&rc_src).expect("once");
        assert!(matches!(
            transform_rc_local(&rc_once),
            Err(InitfsTransformError::AlreadyTransformed { .. })
        ));
        let sh_once = transform_shutdown_sh(sh_src).expect("once");
        assert!(matches!(
            transform_shutdown_sh(&sh_once),
            Err(InitfsTransformError::AlreadyTransformed { .. })
        ));
        assert!(matches!(
            transform_rc_local(&rc_src.replace("echo 425 > /sys/class/gpio/export", ":")),
            Err(InitfsTransformError::MissingInvariant { .. })
        ));
        assert!(matches!(
            transform_rc_local(&rc_src.replacen("extra/moal.ko", "extra/other.ko", 1)),
            Err(InitfsTransformError::UnexpectedMoalCount { found: 11, .. })
        ));
        assert!(matches!(
            transform_shutdown_sh(&sh_src.replace("umount /media/storage*", ":")),
            Err(InitfsTransformError::MissingInvariant { .. })
        ));

        // Composition A: UI -> BATT (warn loglevel + lazy webapid + guarded webapid shutdown).
        assert_eq!(
            rc_once
                .matches("CAMCTLD_LOG=info /usr/bin/run_app /usr/bin/camctld -w &")
                .count(),
            1
        );
        let ui_then_batt = rc_once
            .replacen(
                "CAMCTLD_LOG=info /usr/bin/run_app /usr/bin/camctld -w &",
                "BT_LOG=warn\nCAMCTLD_LOG=$BT_LOG /usr/bin/run_app /usr/bin/camctld -w &",
                1,
            )
            .replacen(
                "WEBAPID_LOG_LEVEL=info /usr/bin/run_app /usr/bin/webapid &",
                "echo \"$BT_LOG\" > /tmp/gr4_webapid_lazy",
                1,
            );
        check_shell_syntax(&ui_then_batt);
        let shell = &available_shells()[0];
        let (t_ab, _) = run_sandboxed(
            shell,
            &ui_then_batt,
            "rc",
            "0x584C3447",
            "0x83300000",
            "normal",
            "450",
        );
        assert!(t_ab.contains("camctld_start log=warn"), "trace: {t_ab}");
        assert!(!t_ab.contains("webapid_start"), "trace: {t_ab}");

        // Composition B: BATT -> UI (BT_LOG hoisted + lazy webapid + lazy gr4_load_iw612.sh).
        let batt_first = rc_src
            .lines()
            .filter(|l| !l.contains("extra/moal.ko") && !l.contains("extra/mlan.ko"))
            .collect::<Vec<_>>()
            .join("\n")
            .replacen(
                "CAMCTLD_LOG=info /usr/bin/run_app /usr/bin/camctld -w &",
                "if [ \"${BATT_T2:-0}\" = \"0\" ]; then\n    /usr/bin/gr4_load_iw612.sh &\nfi\nBT_LOG=warn\nCAMCTLD_LOG=$BT_LOG /usr/bin/run_app /usr/bin/camctld -w &",
                1,
            )
            .replacen(
                "WEBAPID_LOG_LEVEL=info /usr/bin/run_app /usr/bin/webapid &",
                "echo \"$BT_LOG\" > /tmp/gr4_webapid_lazy",
                1,
            )
            + "\n";
        let batt_then_ui = transform_rc_local(&batt_first).expect("batt then ui");
        check_shell_syntax(&batt_then_ui);
        let (t_ba, _) = run_sandboxed(
            shell,
            &batt_then_ui,
            "rc",
            "0x584C3447",
            "0x83300000",
            "normal",
            "450",
        );
        assert!(t_ba.contains("camctld_start log=warn"), "trace: {t_ba}");
        assert!(
            t_ba.contains("bled_start moal_done=1 tsmc=1 g5=1"),
            "trace: {t_ba}"
        );

        // Composition C: BATT_T2=1 skips lazy gr4_load_iw612.sh -> MOAL_PID="" does not fail/hang.
        let batt_t2_skip = batt_then_ui.replace("${BATT_T2:-0}", "1");
        let (t_bc, _) = run_sandboxed(
            shell,
            &batt_t2_skip,
            "rc",
            "0x584C3447",
            "0x83300000",
            "normal",
            "450",
        );
        assert!(!t_bc.contains("lazy_iw612"), "trace: {t_bc}");
        assert!(
            t_bc.contains("bled_start moal_done=0 tsmc=1 g5=1"),
            "trace: {t_bc}"
        );

        let sh_batt_first = sh_src.replace(
            "kill -USR1 `pidof webapid`",
            "WP=`pidof webapid`; [ -n \"$WP\" ] && kill -USR1 $WP",
        );
        let sh_batt_then_ui = transform_shutdown_sh(&sh_batt_first).expect("sh batt then ui");
        check_shell_syntax(&sh_batt_then_ui);
    }

    #[test]
    fn qm_ui_01_real_stock_rootfs_if_present() {
        let rootfs = std::env::var_os("GR4_ROOTFS_DIR")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("GR_FW_DIR").and_then(|d| {
                    let p = PathBuf::from(d);
                    let direct = p.join("gr4_rootfs");
                    if direct.is_dir() {
                        return Some(direct);
                    }
                    let cand = p.parent()?.join("gr4_rootfs");
                    cand.is_dir().then_some(cand)
                })
            });
        let Some(rootfs) = rootfs else {
            assert_ne!(
                std::env::var("GR4_REQUIRE_FW").as_deref(),
                Ok("1"),
                "GR4_REQUIRE_FW=1 but neither GR4_ROOTFS_DIR nor GR_FW_DIR/gr4_rootfs is present"
            );
            return;
        };
        let rc_src = fs::read_to_string(rootfs.join("etc/rc.local")).expect("read stock rc.local");
        let sh_src =
            fs::read_to_string(rootfs.join("usr/bin/shutdown.sh")).expect("read stock shutdown.sh");
        let _ = transform_stock_rc_local(&rc_src).expect("stock rc.local sha256 + transform");
        let _ = transform_stock_shutdown_sh(&sh_src).expect("stock shutdown.sh sha256 + transform");
        exercise_initfs_pair(&rc_src, &sh_src);
    }
}
