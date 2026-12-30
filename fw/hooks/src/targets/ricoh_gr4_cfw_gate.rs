//! Isolated Ricoh GR IV (`ricoh-gr-iv`, `KB636`, `v1.21`) shared normal-boot
//! `C:\GR\ENABLE.CFG` opt-in loader (`boot_gate`, `v1.21-gr4.1`) `#![no_std]`
//! patch descriptor, canonical cross-pillar kill-switch/IPC ABI constants, and
//! reproducible `AP=6` RO ARM32 code cave (`0x5440_f000..0x5441_0000`).
//!
//! Contains zero proprietary firmware dumps, zero debug tokens, and zero
//! Unicorn/GPL dependencies: only the clean-room ARM32 loader built from
//! `fw/hooks/ricoh-gr-iv/boot_gate/gr4_boot_gate.S` (pinned by exact SHA-256 in
//! `scripts/check_clean.py` and verified by `scripts/verify_gr4_cfw_batt.sh`)
//! and a single 4-byte `A7RTOS` hook guard at `0x53aa_3cac`.
//!
//! ## Hook placement & recovery-cone isolation
//!
//! `0x53aa_3cac` (`mov r12, sp` -> `b gr4_boot_gate_entry`, replaying
//! `mov r12, sp; b 0x53aa_3cb0` on exit) has a single caller in `v1.21`:
//! `0x53aa_2290` inside `MainTask` normal boot (`0x53aa_2254..0x53aa_2400`),
//! strictly downstream of the `boot_mode` dispatch at `0x53aa_1ffc` (which
//! excludes `{5, 6, 7, 8, 10}`), after stock storage mount waits, and before
//! `APP` (`0x5318_3a70`), `FE` (`0x5360_84f4`), and `BE` (`0x536b_73a8`) spawn.
//!
//! ## Fail-closed arming sequence
//!
//! 1. Unconditionally zeroes `0x5505_84f4..0x5505_8500` (`flags` first),
//!    `0x58fe_0000..0x58fe_3000`, and `0x50ac_0000..0x50ac_1060` (superset of
//!    `0x50ac_1000..0x50ac_1040`, also clearing stale AF H11/HIL IPC and
//!    `GR4_WIFI_STATE` at `0x50ac_1040..0x50ac_1060`) + `dsb sy`.
//! 2. Requires `boot_mode == 0` (refusing `{5, 6, 7, 8, 10}` and playback /
//!    special modes `{1, 2, 3, 4, 9}`), `MENU`+Power not held
//!    (`0x5391_1478() == 0`, `*(u32*)0x5080_000c != 0x5aa5_a55a`), boot reason
//!    `0x5391_1450()` not in `{8, 9}`, and microSD physically present
//!    (`0x53ab_6088([boot_util+0x18]) == 1`). If cached-SD async-mount flag
//!    `[boot_util+0x7a] != 0`, calls `0x53aa_3a14` once and fails closed on `0`.
//! 3. Reads strictly `C:\GR\ENABLE.CFG` (never `I:\`, `H:\`, or `DCIM/`) via
//!    stock `FileSystem` (`[[boot_util+0x3c]+0x38]`, vtable `0x53fd_39f0`):
//!    `GetFileInfo` (`+0x54`, rejects dir/volume attr `0x18`, `size_hi != 0`,
//!    `size_lo == 0`, `size_lo > 1024`), `Open` (`+0x20`, `mode = 1` read-only:
//!    FAT `0x0000`, exFAT `0x0000_0001`), `Read` (`+0x28`) into pre-zeroed
//!    64-byte-aligned scratch `0x58fe_2800..0x58fe_2c00`, and unconditional
//!    `Close` (`+0x24`) before inspecting `read_ok` or parsing.
//! 4. Parses strict ASCII `<= 1024 B` matching `gr_fw`'s
//!    `parse_enable_cfg_strict` (plus optional unique 7th key `wifi=0|1`
//!    before `crc32=`, defaulting to `0` when omitted) and wipes scratch
//!    `0x58fe_2800..0x58fe_2c80`.
//! 5. On `enable=1`, populates `G4IU` (`0x58fe_2000`), `G4BT` (`0x50ac_1020`),
//!    and `G4LX` (`0x50ac_1000`, exact mirror of `cfw_enable_flags`), leaving
//!    `AF_STATE_4K`/`AF_STAGE_4K` (`0x58fe_0000..0x58fe_2000`) zeroed for
//!    SMP-safe AF first-entry self-init, issues `dsb sy`, then publishes
//!    `cfw_boot_magic = 0x4752_3431` -> `dsb sy` -> `cfw_enable_flags` ->
//!    `dsb sy` so no peer core can observe `flags != 0` before `magic`.

use crate::contract::ieee_crc32;
use serde::Serialize;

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

// --- Canonical cross-pillar kill-switch (`0x5505_84f4..0x5505_8500`) ---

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

/// Autofocus bitmask (`b00..=b19`) in `cfw_enable_flags`.
pub const CFW_FLAG_AF_MASK: u32 = 0x000f_ffff;
/// Mandatory autofocus actuator-fence bit (`b11`).
pub const CFW_FLAG_AF_ACTUATOR_FENCE: u32 = 1 << 11;
/// Default autofocus bits armed when `af=1` (`b00..=b14`, incl. `b11` fence).
pub const CFW_FLAG_AF_DEFAULT: u32 = 0x0000_7fff;
/// Instant UI Tier 1 enable bit (`b20`).
pub const CFW_FLAG_INSTANT_UI: u32 = 1 << 20;
/// Instant UI Tier 2 enable bit (`b21`).
pub const CFW_FLAG_INSTANT_UI_T2: u32 = 1 << 21;
/// Default Instant UI bits armed when `instant_ui=1` (`b20 | b21`).
pub const CFW_FLAG_INSTANT_UI_DEFAULT: u32 = CFW_FLAG_INSTANT_UI | CFW_FLAG_INSTANT_UI_T2;
/// Battery Tier 1 enable bit (`b24`).
pub const CFW_FLAG_BATTERY: u32 = 1 << 24;
/// Battery Tier 2 enable bit (`b25`).
pub const CFW_FLAG_BATTERY_T2: u32 = 1 << 25;
/// Default Battery bits armed when `battery=1` (`b24 | b25`).
pub const CFW_FLAG_BATTERY_DEFAULT: u32 = CFW_FLAG_BATTERY | CFW_FLAG_BATTERY_T2;
/// Wi-Fi Tier 1 enable bit (`b26`).
pub const CFW_FLAG_WIFI: u32 = 1 << 26;
/// Wi-Fi Tier 2 enable bit (`b27`).
pub const CFW_FLAG_WIFI_T2: u32 = 1 << 27;
/// Default Wi-Fi bits armed when optional `wifi=1` (`b26 | b27`).
pub const CFW_FLAG_WIFI_DEFAULT: u32 = CFW_FLAG_WIFI | CFW_FLAG_WIFI_T2;
/// Master armed bit (`b31`).
pub const CFW_FLAG_MASTER_ARMED: u32 = 1 << 31;

// --- Shared RW & Core 3 non-cached IPC regions ---

/// Start of cached RW state wiped on every `boot_gate` entry.
pub const GR4_RW_WIPE_START_VA: u32 = 0x58fe_0000;
/// Exclusive end of cached RW state wiped on every `boot_gate` entry (`12 KiB`).
pub const GR4_RW_WIPE_END_VA: u32 = 0x58fe_3000;
/// Start of non-cached IPC state wiped on every `boot_gate` entry.
pub const GR4_IPC_WIPE_START_VA: u32 = 0x50ac_0000;
/// Exclusive end of non-cached IPC state wiped on every `boot_gate` entry
/// (covers AF IPC, `G4LX`, `GR4_BATT_STATE`, and `GR4_WIFI_STATE`).
pub const GR4_IPC_WIPE_END_VA: u32 = 0x50ac_1060;
/// Reserved non-cached `GR4_WIFI_STATE` base VA (`32 B`, `0x50ac_1040..0x50ac_1060`).
pub const GR4_WIFI_STATE_VA: u32 = 0x50ac_1040;
/// Exclusive end VA of reserved `GR4_WIFI_STATE`.
pub const GR4_WIFI_STATE_END_VA: u32 = 0x50ac_1060;

/// Core 3 Linux non-cached IPC block base VA (`16 B`, `0x50ac_1000..0x50ac_1010`).
pub const GR4_LINUX_IPC_VA: u32 = 0x50ac_1000;
/// Core 3 Linux IPC flags mirror VA (exact copy of `cfw_enable_flags`).
pub const GR4_LINUX_IPC_FLAGS_VA: u32 = 0x50ac_1004;
/// Core 3 Linux IPC magic (`"G4LX"` LE).
pub const GR4_LINUX_IPC_MAGIC: u32 = 0x584c_3447;

/// Instant UI cached RW state base VA (`16 B`, `0x58fe_2000..0x58fe_2010`).
pub const GR4_UI_STATE_VA: u32 = 0x58fe_2000;
/// Instant UI state magic (`"G4IU"` LE).
pub const GR4_UI_STATE_MAGIC: u32 = 0x5549_3447;
/// Instant UI default sub-feature mask (`T1 0x03f | T2 0x7c0`).
pub const GR4_UI_FLAGS_DEFAULT: u32 = 0x0000_07ff;
/// Instant UI `lpm_bl_only` latch byte VA (`GR4_UI_STATE_VA + 0x08`).
pub const GR4_UI_LPM_BL_ONLY_VA: u32 = 0x58fe_2008;

/// Transient 64-byte-aligned `boot_gate` scratch base VA (wiped after use).
pub const GR4_BOOT_GATE_SCRATCH_VA: u32 = 0x58fe_2800;
/// Exclusive end of transient `boot_gate` scratch (`1,152 B`).
pub const GR4_BOOT_GATE_SCRATCH_END_VA: u32 = 0x58fe_2c80;
/// 8-byte-aligned `FileInfo` POD offset inside `GR4_BOOT_GATE_SCRATCH_VA`.
pub const GR4_BOOT_GATE_FILE_INFO_VA: u32 = 0x58fe_2c00;

// --- Stock v1.21 boot & FileSystem VAs ---

/// Boot-flag mailbox base VA (written by `M0`/`BOOT`).
pub const STOCK_BOOT_MAILBOX_VA: u32 = 0x5080_0000;
/// Boot-reason byte VA (`8` = Remote FW Update, `9` = BLE Recovery).
pub const STOCK_BOOT_REASON_VA: u32 = 0x5080_0004;
/// `MENU`+Power boot-bypass mailbox word VA (zero writers in `A7RTOS`).
pub const STOCK_MENU_POWER_FLAG_VA: u32 = 0x5080_000c;
/// `MENU`+Power asserted magic word.
pub const STOCK_MENU_POWER_FLAG_MAGIC: u32 = 0x5aa5_a55a;

/// Stock `GetBootReason()` (`*(u8*)0x5080_0004`).
pub const STOCK_VA_GET_BOOT_REASON: u32 = 0x5391_1450;
/// Stock `IsMenuPower()` (`*(u32*)0x5080_000c == 0x5aa5_a55a`).
pub const STOCK_VA_IS_MENU_POWER: u32 = 0x5391_1478;
/// Stock `MainTask` `boot_mode` dispatch fork VA.
pub const STOCK_VA_BOOT_MODE_FORK: u32 = 0x53aa_1ffc;
/// Stock `MainTask` normal-boot entry VA.
pub const STOCK_VA_NORMAL_BOOT: u32 = 0x53aa_2254;
/// Sole caller of `0x53aa_3cac` inside `MainTask` normal boot.
pub const STOCK_VA_BOOT_GATE_CALLER: u32 = 0x53aa_2290;
/// Stock `BootUtility::WaitToMountExternalDrive(BootUtility*)`.
pub const STOCK_VA_WAIT_SD_MOUNT: u32 = 0x53aa_3a14;
/// Stock `StorageMgr::WaitToMount(mgr, drive_idx, timeout_ms)`.
pub const STOCK_VA_STORAGE_WAIT_MOUNT: u32 = 0x53ab_39e4;
/// Stock continuation instruction immediately after the `0x53aa_3cac` hook.
pub const STOCK_VA_BOOT_GATE_CONT: u32 = 0x53aa_3cb0;
/// Stock `SystemControl::IsSdPresent(SystemControl*)`.
pub const STOCK_VA_IS_SD_PRESENT: u32 = 0x53ab_6088;
/// Stock `FileSystem` vtable VA (`m_fileSystem` = `[[boot_util+0x3c]+0x38]`).
pub const STOCK_VA_FILESYSTEM_VTBL: u32 = 0x53fd_39f0;
/// Stock `FileInfo` vtable VA (`0x38`-byte POD, trivial `bx lr` dtor).
pub const STOCK_VA_FILE_INFO_VTBL: u32 = 0x53fd_3b40;
/// Stock `FileSystem::Open` (`vtable + 0x20`).
pub const STOCK_VA_FS_OPEN: u32 = 0x537c_f70c;
/// Stock `FileSystem::Close` (`vtable + 0x24`).
pub const STOCK_VA_FS_CLOSE: u32 = 0x537c_f568;
/// Stock `FileSystem::Read` (`vtable + 0x28`).
pub const STOCK_VA_FS_READ: u32 = 0x537c_df98;
/// Stock `FileSystem::GetFileInfo` (`vtable + 0x54`).
pub const STOCK_VA_FS_GET_FILE_INFO: u32 = 0x537c_e84c;
/// Read-only `FileSystem::Open` mode (FAT `0x0000`, exFAT `0x0000_0001`).
pub const FS_OPEN_MODE_RDONLY: u32 = 1;
/// FAT/exFAT attribute bits rejected by `boot_gate` (`VOLUME_ID | DIRECTORY`).
pub const FS_ATTR_DIR_OR_VOL: u8 = 0x18;

// --- `C:\GR\ENABLE.CFG` contract ---

/// Camera-side path read by `boot_gate` (removable microSD only).
pub const ENABLE_CFG_CAMERA_PATH: &str = r"C:\GR\ENABLE.CFG";
/// Required `schema=` value.
pub const ENABLE_CFG_SCHEMA: &str = "gr4-cfw-enable/v1";
/// Required `target=` value.
pub const ENABLE_CFG_TARGET: &str = "gr4-v1.21";
/// Hard byte-length ceiling for `C:\GR\ENABLE.CFG`.
pub const ENABLE_CFG_MAX_BYTES: usize = 1024;

/// Parsed bitmask returned by `bg_parse_enable_cfg` and [`parse_enable_cfg_mask`].
pub const GATE_VAL_ENABLE: u32 = 1 << 0;
pub const GATE_VAL_AF: u32 = 1 << 1;
pub const GATE_VAL_INSTANT_UI: u32 = 1 << 2;
pub const GATE_VAL_BATTERY: u32 = 1 << 3;
pub const GATE_VAL_WIFI: u32 = 1 << 4;

// --- `boot_gate` cave layout & exported symbols ---

/// Base VA of the `boot_gate` `AP=6` RO+X cave.
pub const GR4_BOOT_GATE_RO_EXT_VA: u32 = 0x5440_f000;
/// Reserved byte budget for `boot_gate` (`4,096 B`).
pub const GR4_BOOT_GATE_RO_EXT_MAX: u32 = 0x1000;
/// Exclusive end VA of the reserved `boot_gate` window.
pub const GR4_BOOT_GATE_RO_EXT_END_VA: u32 = GR4_BOOT_GATE_RO_EXT_VA + GR4_BOOT_GATE_RO_EXT_MAX;
/// Pinned SHA-256 of [`GR4_BOOT_GATE_CAVE_BYTES`].
pub const GR4_BOOT_GATE_CAVE_SHA256: &str =
    "16316c335d53f4a7cf4731d09e09dcf371976d2bc2c16f9c498a362595ee8a91";

/// Exported symbol VAs inside `gr4_boot_gate.elf`.
pub const SYM_GR4_BOOT_GATE_ENTRY: u32 = 0x5440_f000;
pub const SYM_BG_ZERO_RANGE: u32 = 0x5440_f334;
pub const SYM_BG_CRC32_IEEE: u32 = 0x5440_f384;
pub const SYM_BG_PARSE_ENABLE_CFG: u32 = 0x5440_f3c8;
pub const SYM_BG_CODE_END: u32 = 0x5440_f720;
pub const SYM_BG_CAVE_END: u32 = 0x5440_f784;

/// All exported `(name, va)` symbols expected in a rebuilt `gr4_boot_gate.elf`.
pub const GR4_BOOT_GATE_SYMBOLS: [(&str, u32); 6] = [
    ("gr4_boot_gate_entry", SYM_GR4_BOOT_GATE_ENTRY),
    ("bg_zero_range", SYM_BG_ZERO_RANGE),
    ("bg_crc32_ieee", SYM_BG_CRC32_IEEE),
    ("bg_parse_enable_cfg", SYM_BG_PARSE_ENABLE_CFG),
    ("bg_code_end", SYM_BG_CODE_END),
    ("bg_cave_end", SYM_BG_CAVE_END),
];

/// Single-word 4-byte ARM32 `A7RTOS` patch hunk descriptor for `boot_gate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct GateRtosHunk {
    pub id: &'static str,
    pub va: u32,
    pub expected_stock: [u8; 4],
    pub expected_stock_sha256: &'static str,
    pub replacement: [u8; 4],
    pub target_symbol: &'static str,
    pub target_va: u32,
    pub is_branch_link: bool,
    pub boot_mode6_reachable: bool,
    pub summary: &'static str,
}

impl GateRtosHunk {
    /// Byte offset inside the `A7RTOS` partition payload.
    pub const fn rtos_offset(&self) -> usize {
        (self.va - GR4_V121_RTOS_BASE_VA) as usize
    }

    /// Byte offset inside unpacked `gr4_full.bin`.
    pub const fn full_offset(&self) -> usize {
        GR4_V121_RTOS_FULL_OFFSET as usize + self.rtos_offset()
    }
}

/// The single normal-boot `A7RTOS` hook hunk installing `gr4_boot_gate_entry`.
pub const GR4_BOOT_GATE_HUNK: GateRtosHunk = GateRtosHunk {
    id: "BG-01",
    va: 0x53aa_3cac,
    expected_stock: [0x0d, 0xc0, 0xa0, 0xe1],
    expected_stock_sha256: "1113e21301d2283cbb294a220e5b95bd1c1d20963cfd186715ae2df01645bda6",
    replacement: [0xd3, 0xac, 0x25, 0xea],
    target_symbol: "gr4_boot_gate_entry",
    target_va: SYM_GR4_BOOT_GATE_ENTRY,
    is_branch_link: false,
    boot_mode6_reachable: false,
    summary: "Normal-boot post-SD-mount C:\\GR\\ENABLE.CFG opt-in loader (sole caller 0x53aa2290)",
};

/// Encodes an unconditional ARM32 `B` (`link = false`) or `BL` (`link = true`)
/// from `src_va` to `dst_va`, returning `None` if unaligned or outside `±32 MiB`.
pub const fn encode_arm_branch(src_va: u32, dst_va: u32, link: bool) -> Option<[u8; 4]> {
    if (src_va & 3) != 0 || (dst_va & 3) != 0 {
        return None;
    }
    let diff = (dst_va as i64) - (src_va as i64 + 8);
    let imm = diff >> 2;
    if imm < -(1 << 23) || imm >= (1 << 23) {
        return None;
    }
    let op = if link { 0xeb00_0000u32 } else { 0xea00_0000u32 };
    Some((op | ((imm as u32) & 0x00ff_ffff)).to_le_bytes())
}

/// Converts a validated `GATE_VAL_*` mask into the canonical `cfw_enable_flags`
/// word (`0` whenever `GATE_VAL_ENABLE` is clear).
pub const fn cfw_enable_flags_from_mask(mask: u32) -> u32 {
    if (mask & GATE_VAL_ENABLE) == 0 {
        return 0;
    }
    let mut flags = CFW_FLAG_MASTER_ARMED;
    if (mask & GATE_VAL_AF) != 0 {
        flags |= CFW_FLAG_AF_DEFAULT;
    }
    if (mask & GATE_VAL_INSTANT_UI) != 0 {
        flags |= CFW_FLAG_INSTANT_UI_DEFAULT;
    }
    if (mask & GATE_VAL_BATTERY) != 0 {
        flags |= CFW_FLAG_BATTERY_DEFAULT;
    }
    if (mask & GATE_VAL_WIFI) != 0 {
        flags |= CFW_FLAG_WIFI_DEFAULT;
    }
    flags
}

/// Pure `#![no_std]` reference parser mirroring `bg_parse_enable_cfg` and
/// `gr_fw::targets::ricoh_gr4_cfw::killswitch::parse_enable_cfg_strict`.
///
/// Returns `0` on any malformed input, CRC mismatch, or `enable=0`; otherwise
/// returns `GATE_VAL_ENABLE` OR'd with the enabled pillar bits.
pub fn parse_enable_cfg_mask(bytes: &[u8]) -> u32 {
    if bytes.is_empty() || bytes.len() > ENABLE_CFG_MAX_BYTES {
        return 0;
    }
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'\n' {
            continue;
        }
        if b == b'\r' {
            if bytes.get(i + 1) != Some(&b'\n') {
                return 0;
            }
            continue;
        }
        if !(0x20..=0x7e).contains(&b) {
            return 0;
        }
    }

    let mut seen: u8 = 0;
    let mut vals: u32 = 0;
    let mut crc_off: usize = 0;
    let mut crc_exp: u32 = 0;
    let mut pos: usize = 0;

    while pos < bytes.len() {
        let start = pos;
        let end = match bytes[pos..].iter().position(|&b| b == b'\n') {
            Some(rel) => {
                pos += rel + 1;
                start + rel
            }
            None => {
                pos = bytes.len();
                bytes.len()
            }
        };
        let mut line = &bytes[start..end];
        if line.last() == Some(&b'\r') {
            line = &line[..line.len() - 1];
        }
        if line.is_empty() {
            continue;
        }
        if (seen & (1 << 6)) != 0 {
            return 0;
        }
        if line[0] == b'#' {
            continue;
        }
        let (bit, val_bit) = match line {
            b"schema=gr4-cfw-enable/v1" => (1u8 << 0, 0u32),
            b"target=gr4-v1.21" => (1u8 << 1, 0u32),
            b"enable=0" => (1u8 << 2, 0u32),
            b"enable=1" => (1u8 << 2, GATE_VAL_ENABLE),
            b"af=0" => (1u8 << 3, 0u32),
            b"af=1" => (1u8 << 3, GATE_VAL_AF),
            b"instant_ui=0" => (1u8 << 4, 0u32),
            b"instant_ui=1" => (1u8 << 4, GATE_VAL_INSTANT_UI),
            b"battery=0" => (1u8 << 5, 0u32),
            b"battery=1" => (1u8 << 5, GATE_VAL_BATTERY),
            b"wifi=0" => (1u8 << 7, 0u32),
            b"wifi=1" => (1u8 << 7, GATE_VAL_WIFI),
            _ if line.len() == 14 && line.starts_with(b"crc32=") => {
                let mut acc = 0u32;
                for &ch in &line[6..] {
                    let nib = match ch {
                        b'0'..=b'9' => (ch - b'0') as u32,
                        b'a'..=b'f' => (ch - b'a' + 10) as u32,
                        _ => return 0,
                    };
                    acc = (acc << 4) | nib;
                }
                crc_off = start;
                crc_exp = acc;
                (1u8 << 6, 0u32)
            }
            _ => return 0,
        };
        if (seen & bit) != 0 {
            return 0;
        }
        seen |= bit;
        vals |= val_bit;
    }

    if (seen & 0x7f) != 0x7f
        || ieee_crc32(&bytes[..crc_off]) != crc_exp
        || (vals & GATE_VAL_ENABLE) == 0
    {
        return 0;
    }
    vals
}

/// Clean-room ARM32 `boot_gate` cave binary assembled from
/// `fw/hooks/ricoh-gr-iv/boot_gate/gr4_boot_gate.S` and linked at `0x5440_f000`.
/// Pinned by exact byte length and SHA-256 in `scripts/check_clean.py`.
#[rustfmt::skip]
pub const GR4_BOOT_GATE_CAVE_BYTES: [u8; 1924] = [
    0xf0, 0x47, 0x2d, 0xe9, 0x08, 0xd0, 0x4d, 0xe2, 0x00, 0x40, 0xa0, 0xe1, 0xf4, 0x04, 0x08, 0xe3,
    0x05, 0x05, 0x45, 0xe3, 0x00, 0x10, 0xa0, 0xe3, 0x04, 0x10, 0x80, 0xe5, 0x00, 0x10, 0x80, 0xe5,
    0x08, 0x10, 0x80, 0xe5, 0x4f, 0xf0, 0x7f, 0xf5, 0x00, 0x00, 0x00, 0xe3, 0xfe, 0x08, 0x45, 0xe3,
    0x00, 0x10, 0x03, 0xe3, 0xfe, 0x18, 0x45, 0xe3, 0xbd, 0x00, 0x00, 0xeb, 0x00, 0x00, 0x00, 0xe3,
    0xac, 0x00, 0x45, 0xe3, 0x60, 0x10, 0x01, 0xe3, 0xac, 0x10, 0x45, 0xe3, 0xb8, 0x00, 0x00, 0xeb,
    0x4f, 0xf0, 0x7f, 0xf5, 0x00, 0x00, 0x54, 0xe3, 0xb0, 0x00, 0x00, 0x0a, 0x78, 0x00, 0xd4, 0xe5,
    0x00, 0x00, 0x50, 0xe3, 0xad, 0x00, 0x00, 0x1a, 0x02, 0x09, 0xd4, 0xeb, 0x00, 0x00, 0x50, 0xe3,
    0xaa, 0x00, 0x00, 0x1a, 0xf5, 0x08, 0xd4, 0xeb, 0x08, 0x00, 0x50, 0xe3, 0xa7, 0x00, 0x00, 0x0a,
    0x09, 0x00, 0x50, 0xe3, 0xa5, 0x00, 0x00, 0x0a, 0x18, 0x00, 0x94, 0xe5, 0x00, 0x00, 0x50, 0xe3,
    0xa2, 0x00, 0x00, 0x0a, 0xbc, 0x10, 0x90, 0xe5, 0x00, 0x00, 0x51, 0xe3, 0x9f, 0x00, 0x00, 0x0a,
    0xf8, 0x9b, 0xda, 0xeb, 0x01, 0x00, 0x50, 0xe3, 0x9c, 0x00, 0x00, 0x1a, 0x7a, 0x00, 0xd4, 0xe5,
    0x00, 0x00, 0x50, 0xe3, 0x06, 0x00, 0x00, 0x0a, 0x1c, 0x00, 0x94, 0xe5, 0x00, 0x00, 0x50, 0xe3,
    0x96, 0x00, 0x00, 0x0a, 0x04, 0x00, 0xa0, 0xe1, 0x51, 0x52, 0xda, 0xeb, 0x00, 0x00, 0x50, 0xe3,
    0x92, 0x00, 0x00, 0x0a, 0x3c, 0x00, 0x94, 0xe5, 0x00, 0x00, 0x50, 0xe3, 0x8f, 0x00, 0x00, 0x0a,
    0x38, 0x50, 0x90, 0xe5, 0x00, 0x00, 0x55, 0xe3, 0x8c, 0x00, 0x00, 0x0a, 0x00, 0x60, 0x95, 0xe5,
    0x00, 0x00, 0x56, 0xe3, 0x89, 0x00, 0x00, 0x0a, 0x00, 0x78, 0x02, 0xe3, 0xfe, 0x78, 0x45, 0xe3,
    0x40, 0x0b, 0x03, 0xe3, 0xfd, 0x03, 0x45, 0xe3, 0x00, 0x04, 0x87, 0xe5, 0x54, 0xc0, 0x96, 0xe5,
    0x00, 0x00, 0x5c, 0xe3, 0x7d, 0x00, 0x00, 0x0a, 0x05, 0x00, 0xa0, 0xe1, 0x20, 0x17, 0x0f, 0xe3,
    0x40, 0x14, 0x45, 0xe3, 0x01, 0x2b, 0x87, 0xe2, 0x44, 0x30, 0x82, 0xe2, 0x3c, 0xff, 0x2f, 0xe1,
    0x00, 0x00, 0x50, 0xe3, 0x75, 0x00, 0x00, 0x0a, 0x11, 0x04, 0xd7, 0xe5, 0x18, 0x00, 0x10, 0xe3,
    0x72, 0x00, 0x00, 0x1a, 0x1c, 0x04, 0x97, 0xe5, 0x00, 0x00, 0x50, 0xe3, 0x6f, 0x00, 0x00, 0x1a,
    0x18, 0x84, 0x97, 0xe5, 0x00, 0x00, 0x58, 0xe3, 0x6c, 0x00, 0x00, 0x0a, 0x01, 0x0b, 0x58, 0xe3,
    0x6a, 0x00, 0x00, 0x8a, 0x20, 0xc0, 0x96, 0xe5, 0x00, 0x00, 0x5c, 0xe3, 0x67, 0x00, 0x00, 0x0a,
    0x24, 0x00, 0x96, 0xe5, 0x00, 0x00, 0x50, 0xe3, 0x64, 0x00, 0x00, 0x0a, 0x28, 0x00, 0x96, 0xe5,
    0x00, 0x00, 0x50, 0xe3, 0x61, 0x00, 0x00, 0x0a, 0x01, 0x3b, 0x87, 0xe2, 0x44, 0x00, 0x83, 0xe2,
    0x00, 0x00, 0x8d, 0xe5, 0x40, 0x30, 0x83, 0xe2, 0x05, 0x00, 0xa0, 0xe1, 0x20, 0x17, 0x0f, 0xe3,
    0x40, 0x14, 0x45, 0xe3, 0x01, 0x20, 0xa0, 0xe3, 0x3c, 0xff, 0x2f, 0xe1, 0x00, 0x00, 0x50, 0xe3,
    0x56, 0x00, 0x00, 0x0a, 0x40, 0x94, 0x97, 0xe5, 0x00, 0x00, 0x59, 0xe3, 0x53, 0x00, 0x00, 0x0a,
    0x01, 0x0b, 0x87, 0xe2, 0x44, 0x00, 0x80, 0xe2, 0x00, 0x00, 0x8d, 0xe5, 0x05, 0x00, 0xa0, 0xe1,
    0x09, 0x10, 0xa0, 0xe1, 0x07, 0x20, 0xa0, 0xe1, 0x08, 0x30, 0xa0, 0xe1, 0x28, 0xc0, 0x96, 0xe5,
    0x3c, 0xff, 0x2f, 0xe1, 0x00, 0xa0, 0xa0, 0xe1, 0x05, 0x00, 0xa0, 0xe1, 0x09, 0x10, 0xa0, 0xe1,
    0x01, 0x2b, 0x87, 0xe2, 0x44, 0x20, 0x82, 0xe2, 0x24, 0xc0, 0x96, 0xe5, 0x3c, 0xff, 0x2f, 0xe1,
    0x00, 0x00, 0x5a, 0xe3, 0x41, 0x00, 0x00, 0x0a, 0x07, 0x00, 0xa0, 0xe1, 0x08, 0x10, 0xa0, 0xe1,
    0x6c, 0x00, 0x00, 0xeb, 0x00, 0x50, 0xa0, 0xe1, 0x07, 0x00, 0xa0, 0xe1, 0x80, 0x1c, 0x02, 0xe3,
    0xfe, 0x18, 0x45, 0xe3, 0x42, 0x00, 0x00, 0xeb, 0x01, 0x00, 0x15, 0xe3, 0x3b, 0x00, 0x00, 0x0a,
    0x02, 0x61, 0xa0, 0xe3, 0x02, 0x00, 0x15, 0xe3, 0x01, 0x00, 0x00, 0x0a, 0xff, 0x0f, 0x07, 0xe3,
    0x00, 0x60, 0x86, 0xe1, 0x04, 0x00, 0x15, 0xe3, 0x08, 0x00, 0x00, 0x0a, 0x03, 0x66, 0x86, 0xe3,
    0x00, 0x00, 0x02, 0xe3, 0xfe, 0x08, 0x45, 0xe3, 0xff, 0x17, 0x00, 0xe3, 0x04, 0x10, 0x80, 0xe5,
    0x5b, 0xf0, 0x7f, 0xf5, 0x47, 0x14, 0x03, 0xe3, 0x49, 0x15, 0x45, 0xe3, 0x00, 0x10, 0x80, 0xe5,
    0x08, 0x00, 0x15, 0xe3, 0x10, 0x00, 0x00, 0x0a, 0x03, 0x64, 0x86, 0xe3, 0x20, 0x00, 0x01, 0xe3,
    0xac, 0x00, 0x45, 0xe3, 0xff, 0x1f, 0x07, 0xe3, 0x04, 0x10, 0x80, 0xe5, 0x1e, 0x10, 0x00, 0xe3,
    0xb8, 0x1b, 0x40, 0xe3, 0x08, 0x10, 0x80, 0xe5, 0x0a, 0x10, 0x00, 0xe3, 0x14, 0x10, 0x40, 0xe3,
    0x0c, 0x10, 0x80, 0xe5, 0x0d, 0x10, 0xa0, 0xe3, 0x17, 0x10, 0xc0, 0xe5, 0x4f, 0xf0, 0x7f, 0xf5,
    0x47, 0x14, 0x03, 0xe3, 0x42, 0x14, 0x45, 0xe3, 0x00, 0x10, 0x80, 0xe5, 0x10, 0x00, 0x15, 0xe3,
    0x03, 0x63, 0x86, 0x13, 0x00, 0x00, 0x01, 0xe3, 0xac, 0x00, 0x45, 0xe3, 0x04, 0x60, 0x80, 0xe5,
    0x4f, 0xf0, 0x7f, 0xf5, 0x47, 0x14, 0x03, 0xe3, 0x4c, 0x18, 0x45, 0xe3, 0x00, 0x10, 0x80, 0xe5,
    0x4f, 0xf0, 0x7f, 0xf5, 0xf4, 0x04, 0x08, 0xe3, 0x05, 0x05, 0x45, 0xe3, 0x00, 0x10, 0xa0, 0xe3,
    0x08, 0x10, 0x80, 0xe5, 0x31, 0x14, 0x03, 0xe3, 0x52, 0x17, 0x44, 0xe3, 0x00, 0x10, 0x80, 0xe5,
    0x4f, 0xf0, 0x7f, 0xf5, 0x04, 0x60, 0x80, 0xe5, 0x4f, 0xf0, 0x7f, 0xf5, 0x03, 0x00, 0x00, 0xea,
    0x07, 0x00, 0xa0, 0xe1, 0x80, 0x1c, 0x02, 0xe3, 0xfe, 0x18, 0x45, 0xe3, 0x04, 0x00, 0x00, 0xeb,
    0x04, 0x00, 0xa0, 0xe1, 0x08, 0xd0, 0x8d, 0xe2, 0xf0, 0x47, 0xbd, 0xe8, 0x0d, 0xc0, 0xa0, 0xe1,
    0x5e, 0x52, 0xda, 0xea, 0x00, 0x20, 0xa0, 0xe3, 0x00, 0x30, 0xa0, 0xe3, 0x00, 0xc0, 0xa0, 0xe3,
    0x01, 0x00, 0x50, 0xe1, 0x1e, 0xff, 0x2f, 0x21, 0x0c, 0x10, 0xa0, 0xe8, 0x04, 0x20, 0x80, 0xe4,
    0xfa, 0xff, 0xff, 0xea, 0x00, 0x00, 0x52, 0xe3, 0x01, 0x00, 0xa0, 0x03, 0x1e, 0xff, 0x2f, 0x01,
    0x01, 0x30, 0xd0, 0xe4, 0x01, 0xc0, 0xd1, 0xe4, 0x0c, 0x00, 0x53, 0xe1, 0x00, 0x00, 0xa0, 0x13,
    0x1e, 0xff, 0x2f, 0x11, 0x01, 0x20, 0x52, 0xe2, 0xf8, 0xff, 0xff, 0x1a, 0x01, 0x00, 0xa0, 0xe3,
    0x1e, 0xff, 0x2f, 0xe1, 0x10, 0x40, 0x2d, 0xe9, 0x00, 0x20, 0xe0, 0xe3, 0x20, 0x43, 0x08, 0xe3,
    0xb8, 0x4d, 0x4e, 0xe3, 0x01, 0x10, 0x80, 0xe0, 0x01, 0x00, 0x50, 0xe1, 0x07, 0x00, 0x00, 0x2a,
    0x01, 0x30, 0xd0, 0xe4, 0x03, 0x20, 0x22, 0xe0, 0x08, 0xc0, 0xa0, 0xe3, 0xa2, 0x20, 0xb0, 0xe1,
    0x04, 0x20, 0x22, 0x20, 0x01, 0xc0, 0x5c, 0xe2, 0xfb, 0xff, 0xff, 0x1a, 0xf5, 0xff, 0xff, 0xea,
    0x02, 0x00, 0xe0, 0xe1, 0x10, 0x80, 0xbd, 0xe8, 0xf0, 0x47, 0x2d, 0xe9, 0x08, 0xd0, 0x4d, 0xe2,
    0x00, 0x00, 0x50, 0xe3, 0xce, 0x00, 0x00, 0x0a, 0x00, 0x00, 0x51, 0xe3, 0xcc, 0x00, 0x00, 0x0a,
    0x01, 0x0b, 0x51, 0xe3, 0xca, 0x00, 0x00, 0x8a, 0x00, 0x40, 0xa0, 0xe1, 0x01, 0x50, 0xa0, 0xe1,
    0x00, 0x60, 0xa0, 0xe3, 0x05, 0x00, 0x56, 0xe1, 0x11, 0x00, 0x00, 0x2a, 0x06, 0x00, 0xd4, 0xe7,
    0x0a, 0x00, 0x50, 0xe3, 0x0c, 0x00, 0x00, 0x0a, 0x0d, 0x00, 0x50, 0xe3, 0x04, 0x00, 0x00, 0x0a,
    0x20, 0x00, 0x50, 0xe3, 0xbe, 0x00, 0x00, 0x3a, 0x7e, 0x00, 0x50, 0xe3, 0xbc, 0x00, 0x00, 0x8a,
    0x05, 0x00, 0x00, 0xea, 0x01, 0x10, 0x86, 0xe2, 0x05, 0x00, 0x51, 0xe1, 0xb8, 0x00, 0x00, 0x2a,
    0x01, 0x00, 0xd4, 0xe7, 0x0a, 0x00, 0x50, 0xe3, 0xb5, 0x00, 0x00, 0x1a, 0x01, 0x60, 0x86, 0xe2,
    0xeb, 0xff, 0xff, 0xea, 0x00, 0x60, 0xa0, 0xe3, 0x00, 0x70, 0xa0, 0xe3, 0x00, 0x80, 0xa0, 0xe3,
    0x00, 0x60, 0x8d, 0xe5, 0x04, 0x60, 0x8d, 0xe5, 0x05, 0x00, 0x56, 0xe1, 0x9e, 0x00, 0x00, 0x2a,
    0x06, 0x90, 0xa0, 0xe1, 0x05, 0x00, 0x56, 0xe1, 0x07, 0x00, 0x00, 0x2a, 0x06, 0x00, 0xd4, 0xe7,
    0x0a, 0x00, 0x50, 0xe3, 0x01, 0x00, 0x00, 0x0a, 0x01, 0x60, 0x86, 0xe2, 0xf8, 0xff, 0xff, 0xea,
    0x09, 0xa0, 0x46, 0xe0, 0x01, 0x60, 0x86, 0xe2, 0x00, 0x00, 0x00, 0xea, 0x09, 0xa0, 0x46, 0xe0,
    0x00, 0x00, 0x5a, 0xe3, 0xef, 0xff, 0xff, 0x0a, 0x0a, 0x00, 0x89, 0xe0, 0x01, 0x00, 0x40, 0xe2,
    0x00, 0x10, 0xd4, 0xe7, 0x0d, 0x00, 0x51, 0xe3, 0x01, 0xa0, 0x4a, 0x02, 0x00, 0x00, 0x5a, 0xe3,
    0xe8, 0xff, 0xff, 0x0a, 0x40, 0x00, 0x17, 0xe3, 0x95, 0x00, 0x00, 0x1a, 0x09, 0x00, 0xd4, 0xe7,
    0x23, 0x00, 0x50, 0xe3, 0xe3, 0xff, 0xff, 0x0a, 0x18, 0x00, 0x5a, 0xe3, 0x0e, 0x00, 0x00, 0x0a,
    0x10, 0x00, 0x5a, 0xe3, 0x17, 0x00, 0x00, 0x0a, 0x08, 0x00, 0x5a, 0xe3, 0x20, 0x00, 0x00, 0x0a,
    0x04, 0x00, 0x5a, 0xe3, 0x2a, 0x00, 0x00, 0x0a, 0x0c, 0x00, 0x5a, 0xe3, 0x34, 0x00, 0x00, 0x0a,
    0x09, 0x00, 0x5a, 0xe3, 0x3e, 0x00, 0x00, 0x0a, 0x06, 0x00, 0x5a, 0xe3, 0x48, 0x00, 0x00, 0x0a,
    0x0e, 0x00, 0x5a, 0xe3, 0x5a, 0x00, 0x00, 0x0a, 0x81, 0x00, 0x00, 0xea, 0x01, 0x00, 0x17, 0xe3,
    0x7f, 0x00, 0x00, 0x1a, 0x09, 0x00, 0x84, 0xe0, 0x31, 0x17, 0x0f, 0xe3, 0x40, 0x14, 0x45, 0xe3,
    0x18, 0x20, 0xa0, 0xe3, 0x8a, 0xff, 0xff, 0xeb, 0x01, 0x00, 0x50, 0xe3, 0x78, 0x00, 0x00, 0x1a,
    0x01, 0x70, 0x87, 0xe3, 0xc7, 0xff, 0xff, 0xea, 0x02, 0x00, 0x17, 0xe3, 0x74, 0x00, 0x00, 0x1a,
    0x09, 0x00, 0x84, 0xe0, 0x49, 0x17, 0x0f, 0xe3, 0x40, 0x14, 0x45, 0xe3, 0x10, 0x20, 0xa0, 0xe3,
    0x7f, 0xff, 0xff, 0xeb, 0x01, 0x00, 0x50, 0xe3, 0x6d, 0x00, 0x00, 0x1a, 0x02, 0x70, 0x87, 0xe3,
    0xbc, 0xff, 0xff, 0xea, 0x04, 0x00, 0x17, 0xe3, 0x69, 0x00, 0x00, 0x1a, 0x09, 0x00, 0x84, 0xe0,
    0x59, 0x17, 0x0f, 0xe3, 0x40, 0x14, 0x45, 0xe3, 0x07, 0x20, 0xa0, 0xe3, 0x74, 0xff, 0xff, 0xeb,
    0x01, 0x00, 0x50, 0xe3, 0x62, 0x00, 0x00, 0x1a, 0x04, 0x70, 0x87, 0xe3, 0x01, 0x20, 0xa0, 0xe3,
    0x2e, 0x00, 0x00, 0xea, 0x08, 0x00, 0x17, 0xe3, 0x5d, 0x00, 0x00, 0x1a, 0x09, 0x00, 0x84, 0xe0,
    0x60, 0x17, 0x0f, 0xe3, 0x40, 0x14, 0x45, 0xe3, 0x03, 0x20, 0xa0, 0xe3, 0x68, 0xff, 0xff, 0xeb,
    0x01, 0x00, 0x50, 0xe3, 0x56, 0x00, 0x00, 0x1a, 0x08, 0x70, 0x87, 0xe3, 0x02, 0x20, 0xa0, 0xe3,
    0x22, 0x00, 0x00, 0xea, 0x10, 0x00, 0x17, 0xe3, 0x51, 0x00, 0x00, 0x1a, 0x09, 0x00, 0x84, 0xe0,
    0x63, 0x17, 0x0f, 0xe3, 0x40, 0x14, 0x45, 0xe3, 0x0b, 0x20, 0xa0, 0xe3, 0x5c, 0xff, 0xff, 0xeb,
    0x01, 0x00, 0x50, 0xe3, 0x4a, 0x00, 0x00, 0x1a, 0x10, 0x70, 0x87, 0xe3, 0x04, 0x20, 0xa0, 0xe3,
    0x16, 0x00, 0x00, 0xea, 0x20, 0x00, 0x17, 0xe3, 0x45, 0x00, 0x00, 0x1a, 0x09, 0x00, 0x84, 0xe0,
    0x6e, 0x17, 0x0f, 0xe3, 0x40, 0x14, 0x45, 0xe3, 0x08, 0x20, 0xa0, 0xe3, 0x50, 0xff, 0xff, 0xeb,
    0x01, 0x00, 0x50, 0xe3, 0x3e, 0x00, 0x00, 0x1a, 0x20, 0x70, 0x87, 0xe3, 0x08, 0x20, 0xa0, 0xe3,
    0x0a, 0x00, 0x00, 0xea, 0x80, 0x00, 0x17, 0xe3, 0x39, 0x00, 0x00, 0x1a, 0x09, 0x00, 0x84, 0xe0,
    0x76, 0x17, 0x0f, 0xe3, 0x40, 0x14, 0x45, 0xe3, 0x05, 0x20, 0xa0, 0xe3, 0x44, 0xff, 0xff, 0xeb,
    0x01, 0x00, 0x50, 0xe3, 0x32, 0x00, 0x00, 0x1a, 0x80, 0x70, 0x87, 0xe3, 0x10, 0x20, 0xa0, 0xe3,
    0x0a, 0x00, 0x89, 0xe0, 0x01, 0x00, 0x40, 0xe2, 0x00, 0x10, 0xd4, 0xe7, 0x30, 0x00, 0x51, 0xe3,
    0x7c, 0xff, 0xff, 0x0a, 0x31, 0x00, 0x51, 0xe3, 0x29, 0x00, 0x00, 0x1a, 0x02, 0x80, 0x88, 0xe1,
    0x78, 0xff, 0xff, 0xea, 0x09, 0x00, 0x84, 0xe0, 0x7b, 0x17, 0x0f, 0xe3, 0x40, 0x14, 0x45, 0xe3,
    0x06, 0x20, 0xa0, 0xe3, 0x32, 0xff, 0xff, 0xeb, 0x01, 0x00, 0x50, 0xe3, 0x20, 0x00, 0x00, 0x1a,
    0x09, 0x00, 0x84, 0xe0, 0x06, 0x00, 0x80, 0xe2, 0x00, 0x10, 0xa0, 0xe3, 0x08, 0x20, 0xa0, 0xe3,
    0x01, 0x30, 0xd0, 0xe4, 0x30, 0xc0, 0x43, 0xe2, 0x09, 0x00, 0x5c, 0xe3, 0x03, 0x00, 0x00, 0x9a,
    0x61, 0xc0, 0x43, 0xe2, 0x05, 0x00, 0x5c, 0xe3, 0x15, 0x00, 0x00, 0x8a, 0x0a, 0xc0, 0x8c, 0xe2,
    0x01, 0x12, 0x8c, 0xe1, 0x01, 0x20, 0x52, 0xe2, 0xf4, 0xff, 0xff, 0x1a, 0x00, 0x90, 0x8d, 0xe5,
    0x04, 0x10, 0x8d, 0xe5, 0x40, 0x70, 0x87, 0xe3, 0x5e, 0xff, 0xff, 0xea, 0x7f, 0x00, 0x07, 0xe2,
    0x7f, 0x00, 0x50, 0xe3, 0x0a, 0x00, 0x00, 0x1a, 0x04, 0x00, 0xa0, 0xe1, 0x00, 0x10, 0x9d, 0xe5,
    0x23, 0xff, 0xff, 0xeb, 0x04, 0x10, 0x9d, 0xe5, 0x01, 0x00, 0x50, 0xe1, 0x04, 0x00, 0x00, 0x1a,
    0x01, 0x00, 0x18, 0xe3, 0x00, 0x00, 0xa0, 0x03, 0x08, 0x00, 0xa0, 0x11, 0x08, 0xd0, 0x8d, 0xe2,
    0xf0, 0x87, 0xbd, 0xe8, 0x00, 0x00, 0xa0, 0xe3, 0x08, 0xd0, 0x8d, 0xe2, 0xf0, 0x87, 0xbd, 0xe8,
    0x43, 0x3a, 0x5c, 0x47, 0x52, 0x5c, 0x45, 0x4e, 0x41, 0x42, 0x4c, 0x45, 0x2e, 0x43, 0x46, 0x47,
    0x00, 0x73, 0x63, 0x68, 0x65, 0x6d, 0x61, 0x3d, 0x67, 0x72, 0x34, 0x2d, 0x63, 0x66, 0x77, 0x2d,
    0x65, 0x6e, 0x61, 0x62, 0x6c, 0x65, 0x2f, 0x76, 0x31, 0x74, 0x61, 0x72, 0x67, 0x65, 0x74, 0x3d,
    0x67, 0x72, 0x34, 0x2d, 0x76, 0x31, 0x2e, 0x32, 0x31, 0x65, 0x6e, 0x61, 0x62, 0x6c, 0x65, 0x3d,
    0x61, 0x66, 0x3d, 0x69, 0x6e, 0x73, 0x74, 0x61, 0x6e, 0x74, 0x5f, 0x75, 0x69, 0x3d, 0x62, 0x61,
    0x74, 0x74, 0x65, 0x72, 0x79, 0x3d, 0x77, 0x69, 0x66, 0x69, 0x3d, 0x63, 0x72, 0x63, 0x33, 0x32,
    0x3d, 0x00, 0x00, 0x00,
];

#[cfg(feature = "std")]
mod host {
    use super::*;
    use crate::{hooks_root_dir, CaveBuildError, CaveToolchain};
    use sha2::{Digest, Sha256};
    use std::collections::BTreeMap;
    use std::fmt::Write as _;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    pub(crate) fn sha256_hex(data: &[u8]) -> String {
        let digest = Sha256::digest(data);
        let mut out = String::with_capacity(64);
        for b in digest {
            let _ = write!(out, "{b:02x}");
        }
        out
    }

    pub(crate) fn parse_nm_symbols(stdout: &str) -> BTreeMap<String, u32> {
        let mut map = BTreeMap::new();
        for line in stdout.lines() {
            let mut parts = line.split_whitespace();
            if let (Some(addr), Some(_kind), Some(name), None) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            {
                if let Ok(va) = u32::from_str_radix(addr, 16) {
                    map.insert(name.to_owned(), va);
                }
            }
        }
        map
    }

    pub(crate) fn run_asm_cave_build(
        tc: &CaveToolchain,
        script: &Path,
        out_dir: &Path,
        stem: &str,
        expected_sha256: &str,
        expected_symbols: &[(&str, u32)],
    ) -> Result<RebuiltAsmCave, CaveBuildError> {
        let mut cmd = Command::new("bash");
        cmd.arg(script).arg(out_dir);
        cmd.env("OBJCOPY", &tc.objcopy);
        let lld_env = if tc.lld_flavor_gnu {
            format!("{} -flavor gnu", tc.lld.display())
        } else {
            tc.lld.display().to_string()
        };
        cmd.env("LLD", lld_env);
        let output = cmd.output().map_err(|source| CaveBuildError::Io {
            program: script.display().to_string(),
            source,
        })?;
        if !output.status.success() {
            return Err(CaveBuildError::ToolFailed {
                stage: "build.sh",
                status: output.status.to_string(),
                stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
            });
        }

        let elf_path = out_dir.join(format!("{stem}.elf"));
        let bin_path = out_dir.join(format!("{stem}.bin"));
        let bytes = fs::read(&bin_path).map_err(|source| CaveBuildError::Io {
            program: bin_path.display().to_string(),
            source,
        })?;
        let sha256 = sha256_hex(&bytes);
        if sha256 != expected_sha256 {
            return Err(CaveBuildError::AuditFailed {
                artifact: format!("{stem}.bin"),
                reason: format!(
                    "rebuilt SHA-256 {sha256} ({} B) != pinned {expected_sha256}",
                    bytes.len()
                ),
            });
        }

        let nm_out = Command::new(&tc.nm)
            .arg("-n")
            .arg(&elf_path)
            .output()
            .map_err(|source| CaveBuildError::Io {
                program: tc.nm.display().to_string(),
                source,
            })?;
        if !nm_out.status.success() {
            return Err(CaveBuildError::ToolFailed {
                stage: "llvm-nm",
                status: nm_out.status.to_string(),
                stderr: String::from_utf8_lossy(&nm_out.stderr).into_owned(),
            });
        }
        let symbols = parse_nm_symbols(&String::from_utf8_lossy(&nm_out.stdout));
        for &(name, exp_va) in expected_symbols {
            match symbols.get(name).copied() {
                Some(got) if got == exp_va => {}
                Some(got) => {
                    return Err(CaveBuildError::AuditFailed {
                        artifact: format!("{stem}.elf"),
                        reason: format!(
                            "symbol `{name}` at {got:#010x} != expected {exp_va:#010x}"
                        ),
                    });
                }
                None => {
                    return Err(CaveBuildError::MissingEntrySymbol {
                        entry: name.to_owned(),
                    });
                }
            }
        }

        Ok(RebuiltAsmCave {
            bytes,
            sha256,
            symbols,
            elf_path,
            bin_path,
        })
    }

    /// Output of rebuilding and verifying a clean-room ARM32 assembly cave.
    #[derive(Debug, Clone)]
    pub struct RebuiltAsmCave {
        pub bytes: Vec<u8>,
        pub sha256: String,
        pub symbols: BTreeMap<String, u32>,
        pub elf_path: PathBuf,
        pub bin_path: PathBuf,
    }

    /// Directory containing `gr4_boot_gate.{S,ld}` and `build.sh`.
    pub fn boot_gate_source_dir() -> PathBuf {
        hooks_root_dir().join("ricoh-gr-iv").join("boot_gate")
    }

    /// Rebuilds `gr4_boot_gate.bin` from source into `out_dir` using the host
    /// LLVM toolchain and asserts exact SHA-256 and symbol parity with the
    /// pinned [`GR4_BOOT_GATE_CAVE_BYTES`].
    pub fn build_gr4_boot_gate_cave(
        tc: &CaveToolchain,
        out_dir: &Path,
    ) -> Result<RebuiltAsmCave, CaveBuildError> {
        let script = boot_gate_source_dir().join("build.sh");
        run_asm_cave_build(
            tc,
            &script,
            out_dir,
            "gr4_boot_gate",
            GR4_BOOT_GATE_CAVE_SHA256,
            &GR4_BOOT_GATE_SYMBOLS,
        )
    }

    /// Formats a canonical 6-key LF `C:\GR\ENABLE.CFG` with trailing lowercase IEEE CRC-32.
    pub fn encode_enable_cfg(enable: bool, af: bool, instant_ui: bool, battery: bool) -> String {
        encode_enable_cfg_with_wifi(enable, af, instant_ui, battery, None)
    }

    /// Formats a canonical LF `C:\GR\ENABLE.CFG` with an optional 7th `wifi=0|1`
    /// key before the trailing lowercase IEEE CRC-32.
    pub fn encode_enable_cfg_with_wifi(
        enable: bool,
        af: bool,
        instant_ui: bool,
        battery: bool,
        wifi: Option<bool>,
    ) -> String {
        let b = |v: bool| if v { '1' } else { '0' };
        let mut body = format!(
            "schema={ENABLE_CFG_SCHEMA}\n\
             target={ENABLE_CFG_TARGET}\n\
             enable={}\n\
             af={}\n\
             instant_ui={}\n\
             battery={}\n",
            b(enable),
            b(af),
            b(instant_ui),
            b(battery),
        );
        if let Some(w) = wifi {
            let _ = writeln!(body, "wifi={}", b(w));
        }
        let crc = ieee_crc32(body.as_bytes());
        format!("{body}crc32={crc:08x}\n")
    }

    /// Verifies that the embedded [`GR4_BOOT_GATE_CAVE_BYTES`] matches its
    /// pinned SHA-256 and fits inside `0x5440_f000..0x5441_0000`.
    pub fn verify_pinned_boot_gate_cave() -> Result<(), CaveBuildError> {
        if GR4_BOOT_GATE_CAVE_BYTES.is_empty()
            || GR4_BOOT_GATE_CAVE_BYTES.len() > GR4_BOOT_GATE_RO_EXT_MAX as usize
        {
            return Err(CaveBuildError::SizeOutOfBounds {
                entry: "gr4_boot_gate_entry".to_owned(),
                size: GR4_BOOT_GATE_CAVE_BYTES.len(),
                max_size: GR4_BOOT_GATE_RO_EXT_MAX,
            });
        }
        let got = sha256_hex(&GR4_BOOT_GATE_CAVE_BYTES);
        if got != GR4_BOOT_GATE_CAVE_SHA256 {
            return Err(CaveBuildError::AuditFailed {
                artifact: "GR4_BOOT_GATE_CAVE_BYTES".to_owned(),
                reason: format!("SHA-256 {got} != {GR4_BOOT_GATE_CAVE_SHA256}"),
            });
        }
        Ok(())
    }
}

#[cfg(feature = "std")]
pub use host::{
    boot_gate_source_dir, build_gr4_boot_gate_cave, encode_enable_cfg, encode_enable_cfg_with_wifi,
    verify_pinned_boot_gate_cave, RebuiltAsmCave,
};
#[cfg(feature = "std")]
pub(crate) use host::{run_asm_cave_build, sha256_hex};

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    #[test]
    fn pinned_boot_gate_hunk_and_cave_invariants() {
        verify_pinned_boot_gate_cave().expect("pinned boot_gate SHA-256");
        assert_eq!(
            GR4_BOOT_GATE_CAVE_BYTES.len() as u32,
            SYM_BG_CAVE_END - GR4_BOOT_GATE_RO_EXT_VA
        );
        assert_eq!(
            sha256_hex(&GR4_BOOT_GATE_HUNK.expected_stock),
            GR4_BOOT_GATE_HUNK.expected_stock_sha256
        );
        assert_eq!(
            encode_arm_branch(
                GR4_BOOT_GATE_HUNK.va,
                GR4_BOOT_GATE_HUNK.target_va,
                GR4_BOOT_GATE_HUNK.is_branch_link,
            ),
            Some(GR4_BOOT_GATE_HUNK.replacement)
        );
        const {
            assert!(GR4_BOOT_GATE_HUNK.va >= STOCK_VA_NORMAL_BOOT);
            assert!(!GR4_BOOT_GATE_HUNK.boot_mode6_reachable);
        }
        assert_eq!(GR4_BOOT_GATE_HUNK.full_offset(), 0x0001_7d28 + 0x00aa_3cac);
        // Embedded ASCII tail must contain C:\GR\ENABLE.CFG and never I:\, H:\, or DCIM.
        let tail =
            &GR4_BOOT_GATE_CAVE_BYTES[(SYM_BG_CODE_END - GR4_BOOT_GATE_RO_EXT_VA) as usize..];
        assert!(tail.starts_with(b"C:\\GR\\ENABLE.CFG\0"));
        for forbidden in [b"I:\\".as_slice(), b"H:\\".as_slice(), b"DCIM".as_slice()] {
            assert!(!tail.windows(forbidden.len()).any(|w| w == forbidden));
        }
    }

    #[test]
    fn reference_enable_cfg_parser_and_flags() {
        for bits in 0u32..16 {
            let en = (bits & 1) != 0;
            let af = (bits & 2) != 0;
            let ui = (bits & 4) != 0;
            let bt = (bits & 8) != 0;
            let text = encode_enable_cfg(en, af, ui, bt);
            let got = parse_enable_cfg_mask(text.as_bytes());
            assert_eq!(got, if en { bits } else { 0 });
            let flags = cfw_enable_flags_from_mask(got);
            if !en {
                assert_eq!(flags, 0);
            } else {
                assert_ne!(flags & CFW_FLAG_MASTER_ARMED, 0);
                assert_eq!(
                    flags & CFW_FLAG_AF_MASK,
                    if af { CFW_FLAG_AF_DEFAULT } else { 0 }
                );
                assert_eq!(
                    flags & CFW_FLAG_INSTANT_UI_DEFAULT,
                    if ui { CFW_FLAG_INSTANT_UI_DEFAULT } else { 0 }
                );
                assert_eq!(
                    flags & CFW_FLAG_BATTERY_DEFAULT,
                    if bt { CFW_FLAG_BATTERY_DEFAULT } else { 0 }
                );
            }
        }
        for wifi in [None, Some(false), Some(true)] {
            for bits in 0u32..16 {
                let en = (bits & 1) != 0;
                let af = (bits & 2) != 0;
                let ui = (bits & 4) != 0;
                let bt = (bits & 8) != 0;
                let text = encode_enable_cfg_with_wifi(en, af, ui, bt, wifi);
                let got = parse_enable_cfg_mask(text.as_bytes());
                let exp_bits = bits | if wifi == Some(true) { GATE_VAL_WIFI } else { 0 };
                assert_eq!(got, if en { exp_bits } else { 0 });
                let flags = cfw_enable_flags_from_mask(got);
                if !en {
                    assert_eq!(flags, 0);
                } else {
                    assert_eq!(
                        flags & CFW_FLAG_WIFI_DEFAULT,
                        if wifi == Some(true) {
                            CFW_FLAG_WIFI_DEFAULT
                        } else {
                            0
                        }
                    );
                }
            }
        }
        let dup_body = "schema=gr4-cfw-enable/v1\ntarget=gr4-v1.21\nenable=1\naf=0\ninstant_ui=0\nbattery=0\nwifi=1\nwifi=0\n";
        let dup = format!("{dup_body}crc32={:08x}\n", ieee_crc32(dup_body.as_bytes()));
        assert_eq!(parse_enable_cfg_mask(dup.as_bytes()), 0);
        let bad_body = "schema=gr4-cfw-enable/v1\ntarget=gr4-v1.21\nenable=1\naf=0\ninstant_ui=0\nbattery=0\nwifi=2\n";
        let bad = format!("{bad_body}crc32={:08x}\n", ieee_crc32(bad_body.as_bytes()));
        assert_eq!(parse_enable_cfg_mask(bad.as_bytes()), 0);
        assert_eq!(parse_enable_cfg_mask(b""), 0);
        assert_eq!(parse_enable_cfg_mask(&[b'#'; 1025]), 0);
    }

    #[test]
    fn rebuild_boot_gate_matches_pinned_bytes() {
        let tc = crate::CaveToolchain::discover().expect("discover LLVM toolchain");
        let tmp = tempfile::tempdir().expect("tempdir");
        let rebuilt = build_gr4_boot_gate_cave(&tc, tmp.path()).expect("rebuild boot_gate");
        assert_eq!(
            rebuilt.bytes.as_slice(),
            GR4_BOOT_GATE_CAVE_BYTES.as_slice()
        );
    }
}
