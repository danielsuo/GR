//! Isolated Ricoh GR IV (`ricoh-gr-iv`, `KB636`, `v1.21`) Extended Battery Life
//! ("Eco-Instant", `v1.21-gr4.1`) `#![no_std]` patch descriptor, reproducible
//! `AP=6` RO ARM32 code cave (`0x5445_0000..0x5445_0800`), 56-range hardware
//! safety fence, and `std`-gated Core 3 Linux `INITFS` transforms.
//!
//! Contains zero proprietary firmware dumps, zero debug tokens, and zero
//! Unicorn/GPL dependencies: only the clean-room ARM32 shim pack built from
//! `fw/hooks/ricoh-gr-iv/batt/gr4_batt_cave.S` (pinned by exact SHA-256 in
//! `scripts/check_clean.py` and verified by `scripts/verify_gr4_cfw_batt.sh`),
//! 13 single-word 4-byte `A7RTOS` patch-hunk guards (`10` Tier 1 + `3` Tier 2,
//! sorted by VA), and fail-closed `INITFS` transforms (`BT-LX-T1-01/02` and
//! `BT-LX-T2-01..03`).
//!
//! ## `BT-T1-08` wake safety & idempotence
//!
//! Stock `LowPowerModeController` (`0x53dc_b000`, RTTI `0x53dc_afd0`) already
//! invokes `ScreenModel::PowerOff` (`0x5326_b7d4`) in `onEnter`
//! (`0x531b_b6dc -> 0x531b_b704`) and unconditionally invokes
//! `ScreenModel::PowerOn` (`0x5326_b7ac`) in `onExit`
//! (`0x531b_b574 -> 0x531b_b63c`) once `lpm_bl_only` (`0x58fe_2008`) is `0`.
//! `bt_lpm_tick_and_demote` clears `lpm_bl_only` with `dmb ish` before its
//! one-shot `ScreenModel::PowerOff` call; when stock `onEnter` already ran, it
//! is a safe, idempotent panel-off re-assert (and a no-op while
//! `lpm_bl_only == 0`). Incremental deep-sleep savings beyond panel-off depend
//! on Stage-2 silicon clock/LPM sub-state measurement.

use serde::Serialize;

pub use super::ricoh_gr4_cfw_gate::{
    CFW_BOOT_MAGIC, CFW_FLAG_BATTERY, CFW_FLAG_BATTERY_DEFAULT, CFW_FLAG_BATTERY_T2,
    CFW_FLAG_MASTER_ARMED, CFW_KILLSW_FAULT_VA, CFW_KILLSW_FLAGS_VA, CFW_KILLSW_LEN,
    CFW_KILLSW_LMA_VA, CFW_KILLSW_MAGIC_VA, GR4_LINUX_IPC_FLAGS_VA, GR4_LINUX_IPC_MAGIC,
    GR4_LINUX_IPC_VA, GR4_UI_LPM_BL_ONLY_VA, GR4_UI_STATE_MAGIC, GR4_UI_STATE_VA,
    GR4_V121_FULL_SHA256, GR4_V121_FWDC248B_SHA256, GR4_V121_RTOS_BASE_VA,
    GR4_V121_RTOS_FULL_OFFSET, GR4_V121_RTOS_SHA256, GR4_V121_RTOS_SIZE,
};

// --- Pinned stock INITFS file SHA-256s ---

/// Pinned stock `INITFS` full 4 KiB-padded partition SHA-256 (`21,975,040` B).
pub const GR4_V121_INITFS_SHA256: &str =
    "2abd30be2abcc62248bb5cbb5757bb7541ea2287e757619b76bbf605e536058d";
pub const STOCK_RC_LOCAL_SHA256: &str =
    "a5aac2ecb626d2acebbf5189f0752ba2eddd30381560e31a506ee41d93900da2";
pub const STOCK_START_WLAN_SH_SHA256: &str =
    "a96a37ef8918a3ee7aec9d61b41e2c5535ffbeac9e62ec9bcce13ada81c234e4";
pub const STOCK_STOP_WLAN_SH_SHA256: &str =
    "97ac5ff44936842028b460d3e82fa96f3becfc4d1c698dcd506ad59a7ca9e3f4";
pub const STOCK_SHUTDOWN_SH_SHA256: &str =
    "7a5f7263965d48175a3b2c4432cc1492b3bd48e8e847ff6c8a896a4cd82f6e2d";
pub const STOCK_BLE_ENABLE_SH_SHA256: &str =
    "c043b2103f2cdc0ff539f7829ce6366a7dacf20a732751ac64f65314ef331819";
pub const STOCK_SYSMGRD_SHA256: &str =
    "be95797377ff2aeb0616ae24ac95e26b216982d16c6ea8887ccf5f692867ea7c";
pub const STOCK_NETMGRD_SHA256: &str =
    "33dc04843893256e4d7137bd2661b1e9702253c53eb09ff8700a0ae4581bcd40";
pub const STOCK_BLED_SHA256: &str =
    "cace4337af0dd4b9dcf2a8078a4efedb585da9318bbfb1a30fe296c956ec35df";
pub const STOCK_WEBAPID_SHA256: &str =
    "27d3d36fbb8d6d5681f6901beb901600ab0a6bae34b51f3103d5e553717f8dd2";

// --- Cave & non-cached state layout ---

/// Base VA of the battery `AP=6` RO+X cave (`0x5445_0000..0x5445_0800`).
pub const GR4_BATT_RO_EXT_VA: u32 = 0x5445_0000;
/// Reserved byte budget for the battery cave (`2,048 B`).
pub const GR4_BATT_RO_EXT_MAX: u32 = 0x0800;
/// Exclusive end VA of the reserved battery cave window.
pub const GR4_BATT_RO_EXT_END_VA: u32 = GR4_BATT_RO_EXT_VA + GR4_BATT_RO_EXT_MAX;
/// Standalone battery-only `CAVE_B` fallback base VA (not concurrent with AF).
pub const GR4_BATT_FALLBACK_CAVE_B_VA: u32 = 0x5300_1c00;
/// Standalone battery-only `CAVE_B` fallback cap (`1,024 B`).
pub const GR4_BATT_FALLBACK_CAVE_B_MAX: u32 = 0x0400;
/// Pinned SHA-256 of [`GR4_BATT_CAVE_BYTES`].
pub const GR4_BATT_CAVE_SHA256: &str =
    "4244fd38ac73e6f22b048b70e54b1ba702c117d0856437e1655c8bb2c6bc3bf0";

/// Non-cached shareable `GR4_BATT_STATE` base VA (`32 B`, L1 `0x50a1_4c22`).
pub const GR4_BATT_STATE_VA: u32 = 0x50ac_1020;
/// Byte length of `GR4_BATT_STATE`.
pub const GR4_BATT_STATE_LEN: usize = 32;
/// Exclusive end VA of `GR4_BATT_STATE`.
pub const GR4_BATT_STATE_END_VA: u32 = GR4_BATT_STATE_VA + GR4_BATT_STATE_LEN as u32;
/// `GR4_BATT_STATE` magic (`"G4BT"` LE).
pub const GR4_BATT_STATE_MAGIC: u32 = 0x5442_3447;

// --- `GR4_BATT_STATE.flags` sub-feature bitmask ---

pub const BT_F_MONPS_SLEEP_FIX: u32 = 0x0001;
pub const BT_F_IMU_DEADBAND: u32 = 0x0002;
pub const BT_F_MONPS_FAST: u32 = 0x0004;
pub const BT_F_SLEEP_CAP: u32 = 0x0008;
pub const BT_F_MONPS_DIM13: u32 = 0x0010;
pub const BT_F_AUTOBRIGHT_ECO: u32 = 0x0020;
pub const BT_F_AUTOBRIGHT_PAUSE: u32 = 0x0040;
pub const BT_F_LPM_DEMOTE: u32 = 0x0080;
pub const BT_F_LX_WEBAPID_LAZY: u32 = 0x0100;
pub const BT_F_LX_QUIET_LOG: u32 = 0x0200;
/// Tier 1 default mask (`0x03ff`).
pub const BT_F_T1_MASK: u32 = 0x03ff;

/// Retired bits `0x0400` (`BT-T2-01` SMP idle WFE->WFI) and `0x0800` (`BT-T2-02`
/// printf gate) were removed in `v1.21-gr4.2` (`F9` / `R1`) so stock 3-core SMP
/// `IDLE` and `printf` remain 100% unmodified.
pub const BT_F_WL_LAZY_BOOT: u32 = 0x1000;
pub const BT_F_LX_POLL_COALESCE: u32 = 0x2000;
pub const BT_F_LX_BLE_ADV_SLOW: u32 = 0x4000;
/// Deferred pending Tier-0 `SYS_exspdclkt` silicon probe (never armed by default).
pub const BT_F_EXS_GATE: u32 = 0x8000;
/// Active Tier 2 mask excluding retired `0x0400`/`0x0800` and deferred `BT_F_EXS_GATE` (`0x7000`).
pub const BT_F_T2_MASK: u32 = 0x7000;
/// Default `GR4_BATT_STATE.flags` populated by `boot_gate` when `battery=1`
/// (`T1 | T2`, `0x73ff`, excluding retired `0x0c00` and deferred `BT_F_EXS_GATE`).
pub const BT_F_DEFAULT_MASK: u32 = BT_F_T1_MASK | BT_F_T2_MASK;

// --- Default & clamp constants for `GR4_BATT_STATE` tunables ---

pub const BT_DEFAULT_IMU_THRESH_HALFDEG: u16 = 30;
pub const BT_DEFAULT_MONPS_MS: u16 = 3000;
pub const BT_DEFAULT_SLEEP_CAP_S: u16 = 10;
pub const BT_DEFAULT_LPM_DEMOTE_S: u16 = 20;
pub const BT_DEFAULT_DIM_NT: u8 = 13;

// --- Exported symbol VAs inside `gr4_batt_cave.elf` ---

pub const SYM_BT_READ_FLAGS: u32 = 0x5445_0000;
pub const SYM_BT_READ_T2_FLAGS: u32 = 0x5445_0008;
pub const SYM_BT_EXIT_MONPS_GUARD: u32 = 0x5445_0078;
pub const SYM_BT_IMU_MOVED: u32 = 0x5445_009c;
pub const SYM_BT_IMU_ANCHOR: u32 = 0x5445_00a4;
pub const SYM_BT_GET_MONPS_MS: u32 = 0x5445_0168;
pub const SYM_BT_GET_SLEEP_SEC: u32 = 0x5445_01ac;
pub const SYM_BT_SET_LCD_BRIGHTNESS: u32 = 0x5445_01f4;
pub const SYM_BT_AUTOBRIGHT_SCALE: u32 = 0x5445_023c;
pub const SYM_BT_AUTOBRIGHT_TIMER: u32 = 0x5445_0270;
pub const SYM_BT_LPM_TICK_AND_DEMOTE: u32 = 0x5445_029c;
pub const SYM_BT_T1_END: u32 = 0x5445_0358;
pub const SYM_BT_WL_INIT_LAZY: u32 = 0x5445_0358;
pub const SYM_BT_T2_END: u32 = 0x5445_0394;

/// All exported `(name, va)` symbols expected in a rebuilt `gr4_batt_cave.elf`.
pub const GR4_BATT_SYMBOLS: [(&str, u32); 14] = [
    ("bt_read_flags", SYM_BT_READ_FLAGS),
    ("bt_read_t2_flags", SYM_BT_READ_T2_FLAGS),
    ("bt_exit_monps_guard", SYM_BT_EXIT_MONPS_GUARD),
    ("bt_imu_moved", SYM_BT_IMU_MOVED),
    ("bt_imu_anchor", SYM_BT_IMU_ANCHOR),
    ("bt_get_monps_ms", SYM_BT_GET_MONPS_MS),
    ("bt_get_sleep_sec", SYM_BT_GET_SLEEP_SEC),
    ("bt_set_lcd_brightness", SYM_BT_SET_LCD_BRIGHTNESS),
    ("bt_autobright_scale", SYM_BT_AUTOBRIGHT_SCALE),
    ("bt_autobright_timer", SYM_BT_AUTOBRIGHT_TIMER),
    ("bt_lpm_tick_and_demote", SYM_BT_LPM_TICK_AND_DEMOTE),
    ("bt_t1_end", SYM_BT_T1_END),
    ("bt_wl_init_lazy", SYM_BT_WL_INIT_LAZY),
    ("bt_t2_end", SYM_BT_T2_END),
];

/// 32-byte `GR4_BATT_STATE` wire layout at `0x50ac_1020..0x50ac_1040`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct Gr4BattState {
    pub magic: u32,
    pub flags: u32,
    pub imu_thresh_halfdeg: u16,
    pub monps_ms: u16,
    pub sleep_cap_s: u16,
    pub lpm_demote_s: u16,
    pub last_roll: i16,
    pub last_pitch: i16,
    pub sleep_ticks: u16,
    pub imu_init: u8,
    pub dim_nt: u8,
    pub reserved: [u8; 8],
}

impl Gr4BattState {
    /// Default armed state populated by `gr4_boot_gate` when `battery=1`.
    pub const fn armed_default(flags: u32) -> Self {
        Self {
            magic: GR4_BATT_STATE_MAGIC,
            flags,
            imu_thresh_halfdeg: BT_DEFAULT_IMU_THRESH_HALFDEG,
            monps_ms: BT_DEFAULT_MONPS_MS,
            sleep_cap_s: BT_DEFAULT_SLEEP_CAP_S,
            lpm_demote_s: BT_DEFAULT_LPM_DEMOTE_S,
            last_roll: 0,
            last_pitch: 0,
            sleep_ticks: 0,
            imu_init: 0,
            dim_nt: BT_DEFAULT_DIM_NT,
            reserved: [0; 8],
        }
    }

    /// Encodes `GR4_BATT_STATE` as 32 little-endian bytes.
    pub fn to_le_bytes(self) -> [u8; GR4_BATT_STATE_LEN] {
        let mut out = [0u8; GR4_BATT_STATE_LEN];
        out[0x00..0x04].copy_from_slice(&self.magic.to_le_bytes());
        out[0x04..0x08].copy_from_slice(&self.flags.to_le_bytes());
        out[0x08..0x0a].copy_from_slice(&self.imu_thresh_halfdeg.to_le_bytes());
        out[0x0a..0x0c].copy_from_slice(&self.monps_ms.to_le_bytes());
        out[0x0c..0x0e].copy_from_slice(&self.sleep_cap_s.to_le_bytes());
        out[0x0e..0x10].copy_from_slice(&self.lpm_demote_s.to_le_bytes());
        out[0x10..0x12].copy_from_slice(&self.last_roll.to_le_bytes());
        out[0x12..0x14].copy_from_slice(&self.last_pitch.to_le_bytes());
        out[0x14..0x16].copy_from_slice(&self.sleep_ticks.to_le_bytes());
        out[0x16] = self.imu_init;
        out[0x17] = self.dim_nt;
        out[0x18..0x20].copy_from_slice(&self.reserved);
        out
    }

    /// Decodes `GR4_BATT_STATE` from 32 little-endian bytes.
    pub fn from_le_bytes(b: [u8; GR4_BATT_STATE_LEN]) -> Self {
        let mut reserved = [0u8; 8];
        reserved.copy_from_slice(&b[0x18..0x20]);
        Self {
            magic: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            flags: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            imu_thresh_halfdeg: u16::from_le_bytes([b[8], b[9]]),
            monps_ms: u16::from_le_bytes([b[10], b[11]]),
            sleep_cap_s: u16::from_le_bytes([b[12], b[13]]),
            lpm_demote_s: u16::from_le_bytes([b[14], b[15]]),
            last_roll: i16::from_le_bytes([b[16], b[17]]),
            last_pitch: i16::from_le_bytes([b[18], b[19]]),
            sleep_ticks: u16::from_le_bytes([b[20], b[21]]),
            imu_init: b[22],
            dim_nt: b[23],
            reserved,
        }
    }
}

/// Battery patch rollout tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BattTier {
    /// Core low-risk Tier 1 (`b31 | b24`).
    Tier1,
    /// Follow-on Tier 2 (`b31 | b24 | b25`).
    Tier2,
}

/// Single-word 4-byte ARM32 `A7RTOS` battery patch-hunk descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct BattRtosHunk {
    pub id: &'static str,
    pub tier: BattTier,
    pub flag_bit: u32,
    pub va: u32,
    pub expected_stock: [u8; 4],
    pub expected_stock_sha256: &'static str,
    pub replacement: [u8; 4],
    pub shim_symbol: &'static str,
    pub shim_va: u32,
    /// Optional in-stock-span Mode-6 recovery veneer VA (`0x5300_3db0..0x5300_3ff0`,
    /// `R1`). When `Some`, `replacement` branches to this veneer instead of directly
    /// into the appended tail (`>= 0x5440_ce00`).
    pub veneer_va: Option<u32>,
    pub is_branch_link: bool,
    pub boot_mode6_reachable: bool,
    pub summary: &'static str,
}

impl BattRtosHunk {
    /// Direct branch/BL target encoded in `replacement` (recovery veneer when
    /// present, otherwise `shim_va`).
    pub const fn branch_target_va(&self) -> u32 {
        match self.veneer_va {
            Some(v) => v,
            None => self.shim_va,
        }
    }

    /// Byte offset inside the `A7RTOS` partition payload.
    pub const fn rtos_offset(&self) -> usize {
        (self.va - GR4_V121_RTOS_BASE_VA) as usize
    }

    /// Byte offset inside unpacked `gr4_full.bin`.
    pub const fn full_offset(&self) -> usize {
        GR4_V121_RTOS_FULL_OFFSET as usize + self.rtos_offset()
    }
}

/// All 11 `A7RTOS` battery patch hunks (`10` Tier 1 + `1` Tier 2), strictly
/// sorted by ascending VA (`BT-T2-01` and `BT-T2-02` removed in `v1.21-gr4.2`).
pub const GR4_BATT_HUNKS: [BattRtosHunk; 11] = [
    BattRtosHunk {
        id: "BT-T1-02a",
        tier: BattTier::Tier1,
        flag_bit: BT_F_IMU_DEADBAND,
        va: 0x5326_1218,
        expected_stock: [0xab, 0xfe, 0xff, 0xeb],
        expected_stock_sha256: "b18a421c09ce2e10b9a04845b6c3c80657675261bf99a5a14e6c87265e2dbbe6",
        replacement: [0x20, 0x8b, 0xf6, 0xeb],
        shim_symbol: "bt_imu_moved",
        shim_va: SYM_BT_IMU_MOVED,
        veneer_va: Some(super::ricoh_gr4_cfw_gate::SYM_RV_BT_IMU_MOVED),
        is_branch_link: true,
        boot_mode6_reachable: true,
        summary: "Defect B1: integer IMU deadband (default 15.0 deg, 0xffff button-only)",
    },
    BattRtosHunk {
        id: "BT-T1-01",
        tier: BattTier::Tier1,
        flag_bit: BT_F_MONPS_SLEEP_FIX,
        va: 0x5326_1248,
        expected_stock: [0x5d, 0xfe, 0xff, 0xeb],
        expected_stock_sha256: "3d7bb64ae7d2919188aa5cecff4b0873fa53f38f50fe745abfb73ce0a97ab043",
        replacement: [0x1b, 0x8b, 0xf6, 0xeb],
        shim_symbol: "bt_exit_monps_guard",
        shim_va: SYM_BT_EXIT_MONPS_GUARD,
        veneer_va: Some(super::ricoh_gr4_cfw_gate::SYM_RV_BT_EXIT_MONPS_GUARD),
        is_branch_link: true,
        boot_mode6_reachable: true,
        summary: "Defect B2: skip IMU-triggered ExitMonPS while in_sleep != 0",
    },
    BattRtosHunk {
        id: "BT-T1-08",
        tier: BattTier::Tier1,
        flag_bit: BT_F_LPM_DEMOTE,
        va: 0x5326_1254,
        expected_stock: [0xc8, 0xfe, 0xff, 0xeb],
        expected_stock_sha256: "ff68111567adeb82f21e05549af124c0af4d8834f4e85c3b15263725b92cfb2a",
        replacement: [0x1f, 0x8b, 0xf6, 0xeb],
        shim_symbol: "bt_lpm_tick_and_demote",
        shim_va: SYM_BT_LPM_TICK_AND_DEMOTE,
        veneer_va: Some(super::ricoh_gr4_cfw_gate::SYM_RV_BT_LPM_TICK_AND_DEMOTE),
        is_branch_link: true,
        boot_mode6_reachable: true,
        summary: "One-shot DISPOFF -> SLPIN demotion clearing 0x58fe2008 with dmb ish",
    },
    BattRtosHunk {
        id: "BT-T1-03",
        tier: BattTier::Tier1,
        flag_bit: BT_F_MONPS_FAST,
        va: 0x5326_1308,
        expected_stock: [0xf6, 0xfd, 0xff, 0xeb],
        expected_stock_sha256: "fd9cb8da488f6ac9a4126be3c9a8557710491d75d5987fa0d2980ea2a64af4ce",
        replacement: [0xf9, 0x8a, 0xf6, 0xeb],
        shim_symbol: "bt_get_monps_ms",
        shim_va: SYM_BT_GET_MONPS_MS,
        veneer_va: Some(super::ricoh_gr4_cfw_gate::SYM_RV_BT_GET_MONPS_MS),
        is_branch_link: true,
        boot_mode6_reachable: true,
        summary: "MonPS timeout 5000 -> 3000 ms (clamped [1000, 30000], preserves 0 & u64)",
    },
    BattRtosHunk {
        id: "BT-T1-04",
        tier: BattTier::Tier1,
        flag_bit: BT_F_SLEEP_CAP,
        va: 0x5326_1354,
        expected_stock: [0x0b, 0xf9, 0x00, 0xeb],
        expected_stock_sha256: "249b919d43dc21acc0ed47762cd246c10273aea56f6d3d277e47e3de4945e20c",
        replacement: [0xed, 0x8a, 0xf6, 0xeb],
        shim_symbol: "bt_get_sleep_sec",
        shim_va: SYM_BT_GET_SLEEP_SEC,
        veneer_va: Some(super::ricoh_gr4_cfw_gate::SYM_RV_BT_GET_SLEEP_SEC),
        is_branch_link: true,
        boot_mode6_reachable: true,
        summary: "Cap Sleep timeout to 10 s (clamped [3, 1800], preserves -1/0 Off & <= cap)",
    },
    BattRtosHunk {
        id: "BT-T1-02b",
        tier: BattTier::Tier1,
        flag_bit: BT_F_IMU_DEADBAND,
        va: 0x5326_1648,
        expected_stock: [0x9f, 0xfd, 0xff, 0xeb],
        expected_stock_sha256: "1172492509a0b1ef4009b6cf5c969e6e079160a8e3213226b1d90e610d28c4c0",
        replacement: [0x37, 0x8a, 0xf6, 0xeb],
        shim_symbol: "bt_imu_anchor",
        shim_va: SYM_BT_IMU_ANCHOR,
        veneer_va: Some(super::ricoh_gr4_cfw_gate::SYM_RV_BT_IMU_ANCHOR),
        is_branch_link: true,
        boot_mode6_reachable: true,
        summary: "Re-anchor IMU roll/pitch baseline on user-input event",
    },
    BattRtosHunk {
        id: "BT-T1-06",
        tier: BattTier::Tier1,
        flag_bit: BT_F_AUTOBRIGHT_ECO,
        va: 0x5326_b464,
        expected_stock: [0xd6, 0xfc, 0xff, 0xeb],
        expected_stock_sha256: "bd61d267cbb45e1eac212a1ec3e2a65e1402eeb182e1df84d11adf6aa3f9ea19",
        replacement: [0xb7, 0x62, 0xf6, 0xeb],
        shim_symbol: "bt_autobright_scale",
        shim_va: SYM_BT_AUTOBRIGHT_SCALE,
        veneer_va: Some(super::ricoh_gr4_cfw_gate::SYM_RV_BT_AUTOBRIGHT_SCALE),
        is_branch_link: true,
        boot_mode6_reachable: true,
        summary: "Scale Auto-Brightness luminance by 0.80x (floor 53 nt)",
    },
    BattRtosHunk {
        id: "BT-T1-05a",
        tier: BattTier::Tier1,
        flag_bit: BT_F_MONPS_DIM13,
        va: 0x5326_b614,
        expected_stock: [0x40, 0xe0, 0x1a, 0xeb],
        expected_stock_sha256: "c681ecb2f42bc2301dda208655d71082bbf58e425b9f28231450a8d2e292877a",
        replacement: [0x52, 0x62, 0xf6, 0xeb],
        shim_symbol: "bt_set_lcd_brightness",
        shim_va: SYM_BT_SET_LCD_BRIGHTNESS,
        veneer_va: Some(super::ricoh_gr4_cfw_gate::SYM_RV_BT_SET_LCD_BRIGHTNESS),
        is_branch_link: true,
        boot_mode6_reachable: true,
        summary: "MonPS dim 41 -> 13 nt (manual path; 0 B in fenced ScreenLcd)",
    },
    BattRtosHunk {
        id: "BT-T1-05b",
        tier: BattTier::Tier1,
        flag_bit: BT_F_MONPS_DIM13,
        va: 0x5326_b674,
        expected_stock: [0x28, 0xe0, 0x1a, 0xeb],
        expected_stock_sha256: "d5289203074a42cebea580b9434090bd5bfa81a8db10ae93076b8b3ba6c33d63",
        replacement: [0x3a, 0x62, 0xf6, 0xeb],
        shim_symbol: "bt_set_lcd_brightness",
        shim_va: SYM_BT_SET_LCD_BRIGHTNESS,
        veneer_va: Some(super::ricoh_gr4_cfw_gate::SYM_RV_BT_SET_LCD_BRIGHTNESS),
        is_branch_link: true,
        boot_mode6_reachable: true,
        summary: "MonPS dim 41 -> 13 nt (auto path; 0 B in fenced ScreenLcd)",
    },
    BattRtosHunk {
        id: "BT-T1-07",
        tier: BattTier::Tier1,
        flag_bit: BT_F_AUTOBRIGHT_PAUSE,
        va: 0x5326_b6a0,
        expected_stock: [0xe9, 0xd8, 0xff, 0xeb],
        expected_stock_sha256: "7dbc303c711fe0dc0075f372b5906e41fe5c404649bbe5ebff1487f19383cd10",
        replacement: [0x36, 0x62, 0xf6, 0xeb],
        shim_symbol: "bt_autobright_timer",
        shim_va: SYM_BT_AUTOBRIGHT_TIMER,
        veneer_va: Some(super::ricoh_gr4_cfw_gate::SYM_RV_BT_AUTOBRIGHT_TIMER),
        is_branch_link: true,
        boot_mode6_reachable: true,
        summary: "Pause 25 Hz (40 ms) Auto-Brightness timer during MonPS",
    },
    BattRtosHunk {
        id: "BT-T2-03",
        tier: BattTier::Tier2,
        flag_bit: BT_F_WL_LAZY_BOOT,
        va: 0x535b_0d18,
        expected_stock: [0x64, 0x22, 0x01, 0xeb],
        expected_stock_sha256: "c78acb3c71d2df600b0a6ca5937e3d103d71ce51ca56ceabff718f2a7012fba1",
        replacement: [0x8e, 0x7d, 0x3a, 0xeb],
        shim_symbol: "bt_wl_init_lazy",
        shim_va: SYM_BT_WL_INIT_LAZY,
        veneer_va: None,
        is_branch_link: true,
        boot_mode6_reachable: false,
        summary: "Lazy IW612 boot: SetBlePower(0) + WirelessController::Init(0)",
    },
];

/// Returns an iterator over the battery hunks matching the requested tier policy.
pub fn batt_hunks_for_tier(include_tier2: bool) -> impl Iterator<Item = &'static BattRtosHunk> {
    GR4_BATT_HUNKS
        .iter()
        .filter(move |h| include_tier2 || h.tier == BattTier::Tier1)
}

/// All 11 permanently fenced/untouched partitions present in stock GR IV `v1.21`
/// (only `RTOS` and `INITFS` are patch-eligible).
pub const GR4_BATT_FENCED_PARTITIONS: [&str; 11] = [
    "BOOTPARA", "DRAMPARA", "PARTPARA", "M0", "BOOT", "LINUX", "SRIC", "CPU", "SHELLCMD",
    "ICONBIN", "RES",
];
/// Additional partition name fenced if ever encountered (absent in `v1.21`).
pub const GR4_BATT_FENCED_ABSENT_PARTITION: &str = "FDRVPARA";

/// Complete 56-range `[start, end)` `A7RTOS`/DRAM hard safety fence (0 bytes modified).
pub const GR4_BATT_FENCED_VA_RANGES: [(&str, u32, u32); 56] = [
    // Boot / MMU / Recovery cone (12)
    ("Vectors_Reset_L1MMU", 0x5300_0000, 0x5300_8000),
    ("C_Entry", 0x53aa_1f00, 0x53aa_2500),
    ("BootUtil", 0x53aa_40b0, 0x53aa_4850),
    ("ModeSetOperation", 0x5391_af00, 0x5391_cc20),
    ("FileDecoder", 0x5391_2800, 0x5391_29ac),
    ("RELC_1", 0x53a7_4300, 0x53a7_452c),
    ("RELC_2", 0x53ad_a680, 0x53ad_ad2c),
    ("FactoryFwUpdateCtrl", 0x531b_5e00, 0x531b_6700),
    ("UserFwUpdateCtrl", 0x531b_6c00, 0x531b_7500),
    ("FwUpdateModel", 0x533f_2c00, 0x533f_3600),
    ("FwUpdate_all", 0x5385_8000, 0x5386_5000),
    ("SharedUI_init", 0x5318_3a70, 0x5318_3b00),
    // Battery / Power / Thermal / Shutdown (16)
    ("EnableThermalShutDown", 0x5338_dc10, 0x5338_dc90),
    ("Power_Batt_Temp_getters", 0x5377_bb00, 0x5377_c700),
    ("PowerSource_raw", 0x5378_26d0, 0x5378_2720),
    ("SetSd33_Wifi_BlePower", 0x537a_96e0, 0x537a_99c0),
    ("CpuPowerOffInstruction", 0x537a_b100, 0x537a_b500),
    ("SensorTempGuardService", 0x538d_b800, 0x538d_c100),
    ("PowerManagement", 0x5391_c600, 0x5391_d400),
    ("Temperature_all", 0x5396_9000, 0x5396_a200),
    ("CpuComm_PowerOff", 0x5398_d300, 0x5398_d900),
    ("ADR_guard", 0x53a9_eb00, 0x53a9_ec00),
    ("ADR_table", 0x5421_370c, 0x5421_372c),
    ("TempHigh_reasons", 0x5433_7b54, 0x5433_7b58),
    ("SystemControl_BattEmpty", 0x53ab_5400, 0x53ab_ac00),
    ("GoodBye_ViewError", 0x531b_af54, 0x531b_b05c),
    ("GoodBye_err_timer", 0x531b_b1d0, 0x531b_b228),
    ("AppShutDown_5way_gate", 0x5326_03c4, 0x5326_0670),
    // Clocks / DRAM / Sensor / SRIC / Lens (15)
    ("ImageClockSupplier", 0x5388_7700, 0x5388_8500),
    ("CnrClockService", 0x539c_5f00, 0x539c_6100),
    ("ImageClockService", 0x539e_d200, 0x539f_4200),
    ("DramController", 0x5391_8c00, 0x5391_9000),
    ("ProInputDramSync", 0x53a1_b600, 0x53a1_b800),
    ("IMX571", 0x5397_3000, 0x5397_e600),
    ("SrMessage", 0x536a_d000, 0x536b_0000),
    ("SricM343", 0x537a_dd00, 0x537b_c000),
    ("SricComm", 0x5398_8c00, 0x5398_be00),
    ("BootUtil_SRIC", 0x53aa_36c8, 0x53aa_38b8),
    ("MechaSequenceControl", 0x536b_3e00, 0x536b_6c00),
    ("LensFocusControl", 0x5395_2600, 0x5395_6900),
    ("ShutterControl", 0x5395_7e00, 0x5395_8500),
    ("ZoomControl", 0x5395_8500, 0x5395_a000),
    ("MotorDriverBU24038GW", 0x539a_2800, 0x539a_3000),
    // Display HW / DP / Switch / Storage / Arena (13)
    ("ScreenLcd_HW", 0x5393_0500, 0x5393_2500),
    ("Lpm030m453c_HW", 0x5399_1600, 0x5399_3000),
    ("TouchPanelLcd", 0x5393_8400, 0x5393_9000),
    ("LcdDmaDriver", 0x539c_d300, 0x539c_d500),
    ("ANX_DP_if", 0x5396_ca00, 0x5396_d100),
    ("ANX_DP_drv", 0x5399_5000, 0x5399_c900),
    ("S1S2_debounce", 0x5390_08e0, 0x5390_0b00),
    ("StoreImageProcess", 0x5373_0800, 0x5373_2800),
    ("StoreImageQueue", 0x537d_4000, 0x537d_5000),
    ("StoreImagePipe", 0x538e_2d00, 0x538e_7c00),
    ("ExFat_Fat_FS", 0x537c_4000, 0x537d_1000),
    ("Media_CpuMediaPwr_Emmc", 0x53a7_4800, 0x53a7_7000),
    ("IMAGE1_arena", 0x5d8a_0000, 0x8000_0000),
];

/// Returns the first entry in [`GR4_BATT_FENCED_VA_RANGES`] overlapping `[start, end)`.
pub fn find_batt_fence_overlap(start: u32, end: u32) -> Option<(&'static str, u32, u32)> {
    if start >= end {
        return None;
    }
    GR4_BATT_FENCED_VA_RANGES
        .iter()
        .copied()
        .find(|&(_, fs, fe)| start < fe && fs < end)
}

/// Thumb-2 patch site for a side-by-side Core 3 Linux eco daemon binary
/// (`BT-LX-T2-02` / `BT-LX-T2-03`). Stock ELFs in `/usr/bin` are never modified.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ElfPatchSite {
    pub offset: usize,
    pub expected_stock: &'static [u8],
    pub expected_stock_sha256: &'static str,
    pub replacement: &'static [u8],
    pub summary: &'static str,
}

/// Side-by-side `INITFS` paths (preserving stock basenames so `pidof.sysvinit`
/// continues to match `sysmgrd`, `netmgrd`, `bled`, and `webapid` natively).
pub const ECO_BIN_DIR: &str = "usr/lib/gr4-eco";
pub const ECO_SYSMGRD_BOTH_PATH: &str = "usr/lib/gr4-eco/sysmgrd";
pub const ECO_SYSMGRD_POLL_PATH: &str = "usr/lib/gr4-eco/poll/sysmgrd";
pub const ECO_SYSMGRD_BLE_PATH: &str = "usr/lib/gr4-eco/ble/sysmgrd";
pub const ECO_NETMGRD_PATH: &str = "usr/lib/gr4-eco/netmgrd";
pub const ECO_BLED_PATH: &str = "usr/lib/gr4-eco/bled";
pub const ECO_WEBAPID_PATH: &str = "usr/lib/gr4-eco/webapid";
pub const LAZY_IW612_HELPER_PATH: &str = "usr/bin/gr4_load_iw612.sh";

/// `BT-LX-T2-02`: `sysmgrd` `100 ms` (`0x05f5e100`) -> `500 ms` (`0x1dcd6500`).
pub const SYSMGRD_POLL_SITES: [ElfPatchSite; 1] = [ElfPatchSite {
    offset: 0x0_cdf4,
    expected_stock: &[0x4f, 0xf4, 0x61, 0x45, 0xc0, 0xf2, 0xf5, 0x55],
    expected_stock_sha256: "f82d3f8e8845b698480039c12401993420ed75ed367832da4fb5f96d1d3a4cac",
    replacement: &[0x46, 0xf2, 0x00, 0x55, 0xc1, 0xf6, 0xcd, 0x55],
    summary: "r5 nanosleep 100 ms -> 500 ms",
}];

/// `BT-LX-T2-02`: `netmgrd` `100 ms` -> `500 ms` (`WlanMonitor` `1 s` @ `0x17f48` untouched).
pub const NETMGRD_POLL_SITES: [ElfPatchSite; 1] = [ElfPatchSite {
    offset: 0x0_ba2c,
    expected_stock: &[0x4f, 0xf4, 0x61, 0x46, 0xc0, 0xf2, 0xf5, 0x56],
    expected_stock_sha256: "c1cc824c40e3643152fed530ca853bda5a89a013b4bf6107b5754b787c0d0286",
    replacement: &[0x46, 0xf2, 0x00, 0x56, 0xc1, 0xf6, 0xcd, 0x56],
    summary: "r6 nanosleep 100 ms -> 500 ms",
}];

/// `BT-LX-T2-02`: `bled` `100 ms` -> `500 ms` (3 sites).
pub const BLED_POLL_SITES: [ElfPatchSite; 3] = [
    ElfPatchSite {
        offset: 0x2_7c0c,
        expected_stock: &[0x4f, 0xf4, 0x61, 0x47, 0xc0, 0xf2, 0xf5, 0x57],
        expected_stock_sha256: "438fe1fc4ca2e3390fbbc84eaa03e457c6a580bc6ceb255a0cbd4fd84c262843",
        replacement: &[0x46, 0xf2, 0x00, 0x57, 0xc1, 0xf6, 0xcd, 0x57],
        summary: "r7 nanosleep 100 ms -> 500 ms",
    },
    ElfPatchSite {
        offset: 0x2_99d6,
        expected_stock: &[0x4f, 0xf4, 0x61, 0x4a, 0xc0, 0xf2, 0xf5, 0x5a],
        expected_stock_sha256: "213d8e5e8a13b2be0da02534d2c6f4fac4fea9c5838ebf21c62e83c90af6bd64",
        replacement: &[0x46, 0xf2, 0x00, 0x5a, 0xc1, 0xf6, 0xcd, 0x5a],
        summary: "r10 nanosleep 100 ms -> 500 ms",
    },
    ElfPatchSite {
        offset: 0x2_fe58,
        expected_stock: &[0x4f, 0xf4, 0x61, 0x43, 0xc0, 0xf2, 0xf5, 0x53],
        expected_stock_sha256: "6685d93f28d25ae4b4e3f17bb197c5d811216a5e8e05503ce28fd777cc06c7a2",
        replacement: &[0x46, 0xf2, 0x00, 0x53, 0xc1, 0xf6, 0xcd, 0x53],
        summary: "r3 nanosleep 100 ms -> 500 ms",
    },
];

/// `BT-LX-T2-02`: `webapid` `100 ms` -> `500 ms`.
pub const WEBAPID_POLL_SITES: [ElfPatchSite; 1] = [ElfPatchSite {
    offset: 0x4_f028,
    expected_stock: &[0x4f, 0xf4, 0x61, 0x4b, 0xc0, 0xf2, 0xf5, 0x5b],
    expected_stock_sha256: "1275132cdaef9e1a3682f3211be8ca6fd3d040da3a1b3098872d69a57114f877",
    replacement: &[0x46, 0xf2, 0x00, 0x5b, 0xc1, 0xf6, 0xcd, 0x5b],
    summary: "r11 nanosleep 100 ms -> 500 ms",
}];

/// `BT-LX-T2-03`: `sysmgrd` power-off BLE advertising interval
/// `0x0152/0x01fe` (`211.25/318.75 ms`) -> `0x04c0/0x0664` (`760.0/1022.5 ms`).
pub const SYSMGRD_BLE_ADV_SITES: [ElfPatchSite; 6] = [
    ElfPatchSite {
        offset: 0x1_d59a,
        expected_stock: &[0x4f, 0xf4, 0xff, 0x73],
        expected_stock_sha256: "ac7e5072cd2c1ea4a123a27d0a50aaaef5978dbb88ba3b3ddc88fa3c2995a61e",
        replacement: &[0x40, 0xf2, 0x64, 0x63],
        summary: "movw r3, #0x0664 (max 1022.5 ms)",
    },
    ElfPatchSite {
        offset: 0x1_d5a0,
        expected_stock: &[0x4f, 0xf0, 0xa9, 0x71],
        expected_stock_sha256: "7fda52649bac7bfdf064aee8e366cb38e3c95586c0399583109a4f388c418b9f",
        replacement: &[0x4f, 0xf0, 0x98, 0x61],
        summary: "mov.w r1, #0x04c00000 (min 760.0 ms)",
    },
    ElfPatchSite {
        offset: 0x1_d5aa,
        expected_stock: &[0x4f, 0xf4, 0xa9, 0x73, 0xc0, 0xf2, 0xfe, 0x13],
        expected_stock_sha256: "b7bf6542b5fe196ad3be30e7a9d2891c6da78fa19fa39bfa39cb6b58e40875b2",
        replacement: &[0x40, 0xf2, 0xc0, 0x43, 0xc0, 0xf2, 0x64, 0x63],
        summary: "movw r3, #0x04c0; movt r3, #0x0664",
    },
    ElfPatchSite {
        offset: 0x1_e12e,
        expected_stock: &[0x4f, 0xf0, 0xa9, 0x72],
        expected_stock_sha256: "b8c1d4152f81c324b2f86e3a72d0248e8799a73a1315ecb651c87811604263f0",
        replacement: &[0x4f, 0xf0, 0x98, 0x62],
        summary: "mov.w r2, #0x04c00000 (min 760.0 ms)",
    },
    ElfPatchSite {
        offset: 0x1_e136,
        expected_stock: &[0x4f, 0xf4, 0xff, 0x72],
        expected_stock_sha256: "20a02b5eb8baf2b12faaf7fc09668e84ef0c5a4da6917cf1439639b5bec64b21",
        replacement: &[0x40, 0xf2, 0x64, 0x62],
        summary: "movw r2, #0x0664 (max 1022.5 ms)",
    },
    ElfPatchSite {
        offset: 0x1_e13c,
        expected_stock: &[0x4f, 0xf4, 0xa9, 0x73, 0xc0, 0xf2, 0xfe, 0x13],
        expected_stock_sha256: "b7bf6542b5fe196ad3be30e7a9d2891c6da78fa19fa39bfa39cb6b58e40875b2",
        replacement: &[0x40, 0xf2, 0xc0, 0x43, 0xc0, 0xf2, 0x64, 0x63],
        summary: "movw r3, #0x04c0; movt r3, #0x0664",
    },
];

/// Clean-room ARM32 Eco-Instant battery cave binary assembled from
/// `fw/hooks/ricoh-gr-iv/batt/gr4_batt_cave.S` and linked at `0x5445_0000`
/// (`ui_state_va = 0x58fe_2000`). Pinned by exact byte length and SHA-256 in
/// `scripts/check_clean.py`.
#[rustfmt::skip]
pub const GR4_BATT_CAVE_BYTES: [u8; 916] = [
    0x81, 0x24, 0xa0, 0xe3, 0x00, 0x00, 0x00, 0xea, 0x83, 0x24, 0xa0, 0xe3, 0xf4, 0x34, 0x08, 0xe3,
    0x05, 0x35, 0x45, 0xe3, 0x04, 0xc0, 0x93, 0xe5, 0x02, 0xc0, 0x0c, 0xe0, 0x02, 0x00, 0x5c, 0xe1,
    0x12, 0x00, 0x00, 0x1a, 0x08, 0xc0, 0x93, 0xe5, 0x02, 0x00, 0x1c, 0xe1, 0x0f, 0x00, 0x00, 0x1a,
    0x00, 0xc0, 0x93, 0xe5, 0x31, 0x24, 0x03, 0xe3, 0x52, 0x27, 0x44, 0xe3, 0x02, 0x00, 0x5c, 0xe1,
    0x0a, 0x00, 0x00, 0x1a, 0x5b, 0xf0, 0x7f, 0xf5, 0x20, 0x30, 0x01, 0xe3, 0xac, 0x30, 0x45, 0xe3,
    0x00, 0xc0, 0x93, 0xe5, 0x47, 0x24, 0x03, 0xe3, 0x42, 0x24, 0x45, 0xe3, 0x02, 0x00, 0x5c, 0xe1,
    0x02, 0x00, 0x00, 0x1a, 0x5b, 0xf0, 0x7f, 0xf5, 0x04, 0xc0, 0x93, 0xe5, 0x1e, 0xff, 0x2f, 0xe1,
    0x00, 0xc0, 0xa0, 0xe3, 0x1e, 0xff, 0x2f, 0xe1, 0x0e, 0x10, 0xa0, 0xe1, 0xdf, 0xff, 0xff, 0xeb,
    0x01, 0xe0, 0xa0, 0xe1, 0x01, 0x00, 0x1c, 0xe3, 0xcd, 0x42, 0xb8, 0x0a, 0x40, 0x20, 0xd0, 0xe5,
    0x00, 0x00, 0x52, 0xe3, 0x1e, 0xff, 0x2f, 0x11, 0xc9, 0x42, 0xb8, 0xea, 0x00, 0x10, 0xa0, 0xe3,
    0x00, 0x00, 0x00, 0xea, 0x01, 0x10, 0xa0, 0xe3, 0xf0, 0x41, 0x2d, 0xe9, 0x00, 0x40, 0xa0, 0xe1,
    0x01, 0x80, 0xa0, 0xe1, 0xd1, 0xff, 0xff, 0xeb, 0x02, 0x00, 0x1c, 0xe3, 0x26, 0x00, 0x00, 0x0a,
    0x03, 0x60, 0xa0, 0xe1, 0x63, 0x02, 0xcc, 0xeb, 0x04, 0x50, 0x90, 0xe5, 0x05, 0x00, 0xa0, 0xe1,
    0x6b, 0xaf, 0xcc, 0xeb, 0x00, 0x70, 0xa0, 0xe1, 0x05, 0x00, 0xa0, 0xe1, 0x79, 0xaf, 0xcc, 0xeb,
    0x00, 0x50, 0xa0, 0xe1, 0x16, 0x20, 0xd6, 0xe5, 0x00, 0x00, 0x52, 0xe3, 0x14, 0x00, 0x00, 0x0a,
    0x00, 0x00, 0x58, 0xe3, 0x12, 0x00, 0x00, 0x1a, 0xb8, 0x30, 0xd6, 0xe1, 0x00, 0x00, 0x53, 0xe3,
    0x1e, 0x30, 0xa0, 0x03, 0xf0, 0x01, 0xd6, 0xe1, 0x07, 0x00, 0x50, 0xe0, 0x00, 0x00, 0x60, 0x42,
    0x03, 0x00, 0x50, 0xe1, 0x06, 0x00, 0x00, 0x8a, 0xf2, 0x01, 0xd6, 0xe1, 0x05, 0x00, 0x50, 0xe0,
    0x00, 0x00, 0x60, 0x42, 0x03, 0x00, 0x50, 0xe1, 0x01, 0x00, 0x00, 0x8a, 0x00, 0x00, 0xa0, 0xe3,
    0xf0, 0x81, 0xbd, 0xe8, 0xb0, 0x71, 0xc6, 0xe1, 0xb2, 0x51, 0xc6, 0xe1, 0x01, 0x00, 0xa0, 0xe3,
    0xf0, 0x81, 0xbd, 0xe8, 0x01, 0x20, 0xa0, 0xe3, 0xb0, 0x71, 0xc6, 0xe1, 0xb2, 0x51, 0xc6, 0xe1,
    0x16, 0x20, 0xc6, 0xe5, 0x00, 0x00, 0xa0, 0xe3, 0xf0, 0x81, 0xbd, 0xe8, 0x04, 0x00, 0xa0, 0xe1,
    0xf0, 0x41, 0xbd, 0xe8, 0xd8, 0x42, 0xb8, 0xea, 0x10, 0x40, 0x2d, 0xe9, 0x5d, 0x42, 0xb8, 0xeb,
    0x01, 0x40, 0x90, 0xe1, 0x10, 0x80, 0xbd, 0x08, 0xa0, 0xff, 0xff, 0xeb, 0x04, 0x00, 0x1c, 0xe3,
    0x10, 0x80, 0xbd, 0x08, 0xba, 0x00, 0xd3, 0xe1, 0x00, 0x00, 0x50, 0xe3, 0xb8, 0x0b, 0x00, 0x03,
    0xfa, 0x0f, 0x50, 0xe3, 0xfa, 0x0f, 0xa0, 0x33, 0x30, 0x25, 0x07, 0xe3, 0x02, 0x00, 0x50, 0xe1,
    0x02, 0x00, 0xa0, 0x81, 0x00, 0x10, 0xa0, 0xe3, 0x10, 0x80, 0xbd, 0xe8, 0x10, 0x40, 0x2d, 0xe9,
    0x74, 0x3d, 0xb9, 0xeb, 0x00, 0x00, 0x50, 0xe3, 0x10, 0x80, 0xbd, 0xd8, 0x8f, 0xff, 0xff, 0xeb,
    0x08, 0x00, 0x1c, 0xe3, 0x10, 0x80, 0xbd, 0x08, 0xbc, 0x10, 0xd3, 0xe1, 0x00, 0x00, 0x51, 0xe3,
    0x0a, 0x10, 0xa0, 0x03, 0x03, 0x00, 0x51, 0xe3, 0x03, 0x10, 0xa0, 0x33, 0x08, 0x27, 0x00, 0xe3,
    0x02, 0x00, 0x51, 0xe1, 0x02, 0x10, 0xa0, 0x81, 0x01, 0x00, 0x50, 0xe1, 0x01, 0x00, 0xa0, 0xc1,
    0x10, 0x80, 0xbd, 0xe8, 0x00, 0x00, 0x53, 0xe3, 0x47, 0x4d, 0xd3, 0x0a, 0x02, 0x00, 0x52, 0xe3,
    0x45, 0x4d, 0xd3, 0x0a, 0x1c, 0x40, 0x2d, 0xe9, 0x7c, 0xff, 0xff, 0xeb, 0x10, 0x00, 0x1c, 0xe3,
    0x07, 0x00, 0x00, 0x0a, 0x17, 0x40, 0xd3, 0xe5, 0x0d, 0x00, 0x54, 0xe3, 0x0d, 0x40, 0xa0, 0x33,
    0x29, 0x00, 0x54, 0xe3, 0x29, 0x40, 0xa0, 0x83, 0x00, 0x20, 0xa0, 0xe3, 0x00, 0x20, 0x8d, 0xe5,
    0x14, 0x40, 0x8d, 0xe5, 0x1c, 0x40, 0xbd, 0xe8, 0x37, 0x4d, 0xd3, 0xea, 0x10, 0x40, 0x2d, 0xe9,
    0x5f, 0x69, 0xb8, 0xeb, 0x6d, 0xff, 0xff, 0xeb, 0x20, 0x00, 0x1c, 0xe3, 0x10, 0x80, 0xbd, 0x08,
    0x80, 0x01, 0xa0, 0xe1, 0xcd, 0x2c, 0x0c, 0xe3, 0xcc, 0x2c, 0x4c, 0xe3, 0x90, 0x42, 0x81, 0xe0,
    0xa1, 0x01, 0xa0, 0xe1, 0x35, 0x00, 0x50, 0xe3, 0x35, 0x00, 0xa0, 0x33, 0x10, 0x80, 0xbd, 0xe8,
    0x07, 0x30, 0xd2, 0xe5, 0x00, 0x00, 0x53, 0xe3, 0xf3, 0x45, 0xb8, 0x0a, 0x04, 0x40, 0x2d, 0xe9,
    0x5e, 0xff, 0xff, 0xeb, 0x04, 0x40, 0xbd, 0xe8, 0x40, 0x00, 0x1c, 0xe3, 0xee, 0x45, 0xb8, 0x0a,
    0x00, 0x00, 0xa0, 0xe3, 0x21, 0x00, 0xc2, 0xe5, 0x1e, 0xff, 0x2f, 0xe1, 0x70, 0x40, 0x2d, 0xe9,
    0x00, 0x40, 0xa0, 0xe1, 0x01, 0x50, 0xa0, 0xe1, 0x54, 0xff, 0xff, 0xeb, 0x80, 0x00, 0x1c, 0xe3,
    0x24, 0x00, 0x00, 0x0a, 0x03, 0x60, 0xa0, 0xe1, 0x40, 0x20, 0xd4, 0xe5, 0x00, 0x00, 0x52, 0xe3,
    0x1e, 0x00, 0x00, 0x0a, 0x00, 0x00, 0x02, 0xe3, 0xfe, 0x08, 0x45, 0xe3, 0x00, 0x10, 0x90, 0xe5,
    0x47, 0x24, 0x03, 0xe3, 0x49, 0x25, 0x45, 0xe3, 0x02, 0x00, 0x51, 0xe1, 0x19, 0x00, 0x00, 0x1a,
    0x5b, 0xf0, 0x7f, 0xf5, 0x08, 0x10, 0xd0, 0xe5, 0x00, 0x00, 0x51, 0xe3, 0x15, 0x00, 0x00, 0x0a,
    0xb4, 0x11, 0xd6, 0xe1, 0x01, 0x10, 0x81, 0xe2, 0xb4, 0x11, 0xc6, 0xe1, 0xbe, 0x20, 0xd6, 0xe1,
    0x00, 0x00, 0x52, 0xe3, 0x14, 0x20, 0xa0, 0x03, 0x05, 0x00, 0x52, 0xe3, 0x05, 0x20, 0xa0, 0x33,
    0x58, 0x32, 0x00, 0xe3, 0x03, 0x00, 0x52, 0xe1, 0x03, 0x20, 0xa0, 0x81, 0x02, 0x00, 0x51, 0xe1,
    0x08, 0x00, 0x00, 0x3a, 0x00, 0x10, 0xa0, 0xe3, 0x08, 0x10, 0xc0, 0xe5, 0x5b, 0xf0, 0x7f, 0xf5,
    0x5d, 0xc2, 0xb7, 0xeb, 0x49, 0xc3, 0xb7, 0xeb, 0x25, 0x6d, 0xb8, 0xeb, 0x01, 0x00, 0x00, 0xea,
    0x00, 0x20, 0xa0, 0xe3, 0xb4, 0x21, 0xc6, 0xe1, 0x04, 0x00, 0xa0, 0xe1, 0x05, 0x10, 0xa0, 0xe1,
    0x70, 0x40, 0xbd, 0xe8, 0x88, 0x42, 0xb8, 0xea, 0x10, 0x40, 0x2d, 0xe9, 0x00, 0x40, 0xa0, 0xe1,
    0x28, 0xff, 0xff, 0xeb, 0x01, 0x0a, 0x1c, 0xe3, 0x06, 0x00, 0x00, 0x0a, 0x04, 0x00, 0xa0, 0xe1,
    0x00, 0x10, 0xa0, 0xe3, 0x21, 0xa5, 0xc6, 0xeb, 0x04, 0x00, 0xa0, 0xe1, 0x00, 0x10, 0xa0, 0xe3,
    0x10, 0x40, 0xbd, 0xe8, 0xc9, 0xa4, 0xc6, 0xea, 0x04, 0x00, 0xa0, 0xe1, 0x10, 0x40, 0xbd, 0xe8,
    0xc6, 0xa4, 0xc6, 0xea,
];

#[cfg(feature = "std")]
mod host {
    use super::super::ricoh_gr4_cfw_gate::{run_asm_cave_build, sha256_hex, RebuiltAsmCave};
    use super::*;
    use crate::{hooks_root_dir, CaveBuildError, CaveToolchain};
    use std::path::{Path, PathBuf};
    use thiserror::Error;

    /// Errors returned by Core 3 Linux `INITFS` battery transforms.
    #[derive(Debug, Error, PartialEq, Eq)]
    pub enum BattInitfsError {
        #[error("{file}: input is not valid UTF-8")]
        InvalidUtf8 { file: &'static str },
        #[error("{file}: SHA-256 mismatch (got {actual}, expected {expected})")]
        DigestMismatch {
            file: &'static str,
            actual: String,
            expected: &'static str,
        },
        #[error("{file}: expected exactly 1 occurrence of anchor `{anchor}`, found {count}")]
        AnchorCount {
            file: &'static str,
            anchor: &'static str,
            count: usize,
        },
        #[error("{file}: transform `{marker}` already applied")]
        AlreadyApplied {
            file: &'static str,
            marker: &'static str,
        },
        #[error("{file}: missing required safety invariant `{invariant}`")]
        MissingInvariant {
            file: &'static str,
            invariant: &'static str,
        },
        #[error("{file}: patch site at {offset:#x} out of bounds or pre-image mismatch")]
        ElfSiteMismatch { file: &'static str, offset: usize },
    }

    /// Options controlling `etc/rc.local` and companion script transforms.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct BattInitfsOptions {
        /// `BT-LX-T1-01`: lazy `webapid` launch on SoftAP start (`0x0100`).
        pub lazy_webapid: bool,
        /// `BT-LX-T1-02`: `info` -> `warn` daemon logs (`0x0200`).
        pub quiet_logs: bool,
        /// `BT-LX-T2-01`: factor IW612 `mlan.ko`/`moal.ko` into `gr4_load_iw612.sh` (`0x1000`).
        pub lazy_iw612: bool,
        /// `BT-LX-T2-02`: select side-by-side `500 ms` poll-coalesced daemons (`0x2000`).
        pub poll_coalesce: bool,
        /// `BT-LX-T2-03`: select side-by-side slow BLE-adv `sysmgrd` (`0x4000`).
        pub ble_adv_slow: bool,
    }

    impl BattInitfsOptions {
        /// Tier 1 only (`BT-LX-T1-01` + `BT-LX-T1-02`).
        pub const TIER1: Self = Self {
            lazy_webapid: true,
            quiet_logs: true,
            lazy_iw612: false,
            poll_coalesce: false,
            ble_adv_slow: false,
        };

        /// Tier 1 + Tier 2 (`BT-LX-T1-01/02` + `BT-LX-T2-01..03`).
        pub const TIER1_AND_TIER2: Self = Self {
            lazy_webapid: true,
            quiet_logs: true,
            lazy_iw612: true,
            poll_coalesce: true,
            ble_adv_slow: true,
        };
    }

    /// Result of transforming `etc/rc.local` (plus optional `gr4_load_iw612.sh`).
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct TransformedRcLocal {
        pub rc_local: String,
        /// Present when `opts.lazy_iw612` (`BT-LX-T2-01`) is enabled; install at
        /// [`LAZY_IW612_HELPER_PATH`] with mode `0o755`.
        pub load_iw612_sh: Option<String>,
    }

    /// Directory containing `gr4_batt_cave.{S,ld}` and `build.sh`.
    pub fn batt_cave_source_dir() -> PathBuf {
        hooks_root_dir().join("ricoh-gr-iv").join("batt")
    }

    /// Rebuilds `gr4_batt_cave.bin` from source into `out_dir` and verifies
    /// exact SHA-256 and symbol parity with [`GR4_BATT_CAVE_BYTES`].
    pub fn build_gr4_batt_cave(
        tc: &CaveToolchain,
        out_dir: &Path,
    ) -> Result<RebuiltAsmCave, CaveBuildError> {
        let script = batt_cave_source_dir().join("build.sh");
        run_asm_cave_build(
            tc,
            &script,
            out_dir,
            "gr4_batt_cave",
            GR4_BATT_CAVE_SHA256,
            &GR4_BATT_SYMBOLS,
        )
    }

    /// Verifies that the embedded [`GR4_BATT_CAVE_BYTES`] matches its pinned
    /// SHA-256 and fits inside `0x5445_0000..0x5445_0800`.
    pub fn verify_pinned_batt_cave() -> Result<(), CaveBuildError> {
        if GR4_BATT_CAVE_BYTES.is_empty()
            || GR4_BATT_CAVE_BYTES.len() > GR4_BATT_RO_EXT_MAX as usize
        {
            return Err(CaveBuildError::SizeOutOfBounds {
                entry: "bt_read_flags".to_owned(),
                size: GR4_BATT_CAVE_BYTES.len(),
                max_size: GR4_BATT_RO_EXT_MAX,
            });
        }
        let got = sha256_hex(&GR4_BATT_CAVE_BYTES);
        if got != GR4_BATT_CAVE_SHA256 {
            return Err(CaveBuildError::AuditFailed {
                artifact: "GR4_BATT_CAVE_BYTES".to_owned(),
                reason: format!("SHA-256 {got} != {GR4_BATT_CAVE_SHA256}"),
            });
        }
        Ok(())
    }

    const BATT_RC_MARKER: &str = "# gr4-cfw-batt: kill-switch";
    const BATT_START_WLAN_MARKER: &str = "# gr4-cfw-batt: start_wlan";
    const BATT_STOP_WLAN_MARKER: &str = "# gr4-cfw-batt: stop_wlan";
    const BATT_SHUTDOWN_MARKER: &str = "# gr4-cfw-batt: shutdown";
    const BATT_BLE_ENABLE_MARKER: &str = "# gr4-cfw-batt: ble_enable";

    const KERNEL_VERSION_ANCHOR: &str = "KERNEL_VERSION=$(uname -r)";
    const FAB_BLOCK_START: &str = "if [ \"$FAB_CODE\" = \"0x00000001\" ]; then";
    const MOAL_INSMOD_PREFIX: &str = "insmod /lib/modules/$KERNEL_VERSION/extra/moal.ko ";
    const MLAN_INSMOD_LINE: &str = "insmod /lib/modules/$KERNEL_VERSION/extra/mlan.ko";
    const MOAL_WAIT_GUARD: &str = "if [ -n \"$MOAL_PID\" ]; then wait \"$MOAL_PID\"; fi";

    /// Pure-POSIX `sh -e`-safe `G4LX` + `G4BT` dual kill-switch reader.
    ///
    /// Uses `case` nibble matching on `0x50ac1004` (avoiding 32-bit signed `ash`
    /// overflow on `0x80000000`) and extracts only the low 16 bits of
    /// `0x50ac1024`. Returns `0x0` in `restrict` startup mode or on any
    /// missing/malformed `devmem2` output.
    const GR4_BT_FLAGS_SNIPPET: &str = "\
# gr4-cfw-batt: kill-switch
gr4_bt_flags() {
    if [ -f /tmp/startup_mode ] && [ \"$(cat /tmp/startup_mode 2>/dev/null || true)\" = \"restrict\" ]; then
        echo 0x0
        return 0
    fi
    _lm=$(/usr/bin/devmem2 0x50ac1000 w 2>/dev/null | sed -n 's/.*: \\(0x[0-9A-Fa-f]\\{8\\}\\)$/\\1/p' || true)
    case \"$_lm\" in
        0x584[Cc]3447) ;;
        *) echo 0x0; return 0 ;;
    esac
    _lf=$(/usr/bin/devmem2 0x50ac1004 w 2>/dev/null | sed -n 's/.*: \\(0x[0-9A-Fa-f]\\{8\\}\\)$/\\1/p' || true)
    case \"$_lf\" in
        0x[89AaBbCcDdEeFf][37BbFf]??????) _mask=0x73ff ;;
        0x[89AaBbCcDdEeFf][159Dd]??????) _mask=0x03ff ;;
        *) echo 0x0; return 0 ;;
    esac
    _lg=$(/usr/bin/devmem2 0x50ac1008 w 2>/dev/null | sed -n 's/.*: \\(0x[0-9A-Fa-f]\\{8\\}\\)$/\\1/p' || true)
    case \"$_lg\" in
        0x[0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f])
            _fh=\"0x${_lf#0x}\"; _fh=\"${_fh%????}\"; _fl=\"0x${_lf#0x????}\"
            _gh=\"0x${_lg#0x}\"; _gh=\"${_gh%????}\"; _gl=\"0x${_lg#0x????}\"
            if [ $((_fh ^ _gh)) -ne 65535 ] || [ $((_fl ^ _gl)) -ne 65535 ]; then
                echo 0x0; return 0
            fi
            ;;
        *) echo 0x0; return 0 ;;
    esac
    _bm=$(/usr/bin/devmem2 0x50ac1020 w 2>/dev/null | sed -n 's/.*: \\(0x[0-9A-Fa-f]\\{8\\}\\)$/\\1/p' || true)
    case \"$_bm\" in
        0x54423447) ;;
        *) echo 0x0; return 0 ;;
    esac
    _bf=$(/usr/bin/devmem2 0x50ac1024 w 2>/dev/null | sed -n 's/.*: 0x[0-9A-Fa-f]\\{4\\}\\([0-9A-Fa-f]\\{4\\}\\)$/0x\\1/p' || true)
    case \"$_bf\" in
        0x[0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f])
            printf '0x%x\\n' $((_bf & _mask))
            ;;
        *) echo 0x0 ;;
    esac
}
BT_FLAGS=$(gr4_bt_flags)
BT_FLAGS=${BT_FLAGS:-0x0}
BT_LOG=info
if [ $((BT_FLAGS & 0x200)) -ne 0 ]; then
    BT_LOG=warn
fi";

    fn replace_exact_once(
        file: &'static str,
        text: &str,
        anchor: &'static str,
        replacement: &str,
    ) -> Result<String, BattInitfsError> {
        let count = text.matches(anchor).count();
        if count != 1 {
            return Err(BattInitfsError::AnchorCount {
                file,
                anchor,
                count,
            });
        }
        Ok(text.replacen(anchor, replacement, 1))
    }

    fn verify_utf8_and_digest<'a>(
        file: &'static str,
        raw: &'a [u8],
        expected_sha256: Option<&'static str>,
    ) -> Result<&'a str, BattInitfsError> {
        if let Some(expected) = expected_sha256 {
            let actual = sha256_hex(raw);
            if actual != expected {
                return Err(BattInitfsError::DigestMismatch {
                    file,
                    actual,
                    expected,
                });
            }
        }
        std::str::from_utf8(raw).map_err(|_| BattInitfsError::InvalidUtf8 { file })
    }

    fn leading_ws(line: &str) -> &str {
        let trimmed_len = line.trim_start().len();
        &line[..line.len() - trimmed_len]
    }

    fn extract_iw612_block(text: &str) -> Result<(String, String), BattInitfsError> {
        const FILE: &str = "etc/rc.local";
        let lines: Vec<&str> = text.lines().collect();
        let starts: Vec<usize> = lines
            .iter()
            .enumerate()
            .filter_map(|(i, l)| (l.trim() == FAB_BLOCK_START).then_some(i))
            .collect();
        if starts.len() != 1 {
            return Err(BattInitfsError::AnchorCount {
                file: FILE,
                anchor: FAB_BLOCK_START,
                count: starts.len(),
            });
        }
        let start = starts[0];
        let mut depth = 0usize;
        let mut end = None;
        for (i, &line) in lines.iter().enumerate().skip(start) {
            let t = line.trim();
            if t.starts_with("if ") && t.ends_with("then") {
                depth += 1;
            } else if t == "fi" {
                depth -= 1;
                if depth == 0 {
                    end = Some(i);
                    break;
                }
            }
        }
        let Some(end) = end else {
            return Err(BattInitfsError::AnchorCount {
                file: FILE,
                anchor: "closing fi for FAB_CODE block",
                count: 0,
            });
        };

        let mut helper_body = Vec::with_capacity(end - start + 32);
        let mut mlan_count = 0usize;
        let mut moal_count = 0usize;
        for &line in &lines[start..=end] {
            let t = line.trim();
            let ws = leading_ws(line);
            if t == "MOAL_PID=$!" {
                continue;
            }
            if t == MLAN_INSMOD_LINE {
                mlan_count += 1;
                helper_body.push(format!(
                    "{ws}if [ \"$MARKERS_ONLY\" = \"0\" ] && ! lsmod 2>/dev/null | grep -q '^mlan '; then {t}; fi"
                ));
            } else if t.starts_with(MOAL_INSMOD_PREFIX) && t.ends_with(" &") {
                moal_count += 1;
                let sync_cmd = t.trim_end_matches(" &");
                helper_body.push(format!(
                    "{ws}if [ \"$MARKERS_ONLY\" = \"0\" ]; then {sync_cmd}; fi"
                ));
            } else if t.starts_with("iw reg ") {
                helper_body.push(format!(
                    "{ws}if [ \"$MARKERS_ONLY\" = \"0\" ]; then {t}; fi"
                ));
            } else {
                helper_body.push(line.to_owned());
            }
        }
        if mlan_count != 12 || moal_count != 12 {
            return Err(BattInitfsError::AnchorCount {
                file: FILE,
                anchor: "12 mlan.ko + 12 moal.ko insmod lines",
                count: mlan_count + moal_count,
            });
        }

        let helper = format!(
            "#!/bin/sh -e\n\
             # gr4-cfw-batt: idempotent IW612 loader (BT-LX-T2-01)\n\
             MARKERS_ONLY=0\n\
             REBIND=0\n\
             for _arg in \"$@\"; do\n\
                 case \"$_arg\" in\n\
                     --markers-only) MARKERS_ONLY=1 ;;\n\
                     --rebind) REBIND=1 ;;\n\
                     *) echo \"unknown option: $_arg\" >&2; exit 2 ;;\n\
                 esac\n\
             done\n\
             if [ \"$MARKERS_ONLY\" = \"0\" ] && lsmod 2>/dev/null | grep -q '^moal '; then\n\
                 exit 0\n\
             fi\n\
             if [ -z \"${{REGION_CODE:-}}\" ]; then\n\
                 REGION_CODE=$(devmem2 0x4fe90100 w | sed -n 's/.*: \\(0x[0-9A-Fa-f]\\{{8\\}}\\)$/\\1/p')\n\
             fi\n\
             if [ -z \"${{FAB_CODE:-}}\" ]; then\n\
                 FAB_CODE=$(devmem2 0x4fe90110 w | sed -n 's/.*: \\(0x[0-9A-Fa-f]\\{{8\\}}\\)$/\\1/p')\n\
             fi\n\
             if [ -z \"${{KERNEL_VERSION:-}}\" ]; then\n\
                 KERNEL_VERSION=$(uname -r)\n\
             fi\n\
             if [ \"$MARKERS_ONLY\" = \"0\" ] && [ \"$REBIND\" = \"1\" ]; then\n\
                 if [ -e /sys/bus/platform/drivers/sdhci-milbeaut/1b000000.mmc ]; then\n\
                     echo -n 1b000000.mmc > /sys/bus/platform/drivers/sdhci-milbeaut/unbind\n\
                 fi\n\
                 echo -n 1b000000.mmc > /sys/bus/platform/drivers/sdhci-milbeaut/bind\n\
                 usleep 2000000\n\
             fi\n\
             {}\n\
             exit 0\n",
            helper_body.join("\n")
        );

        let mut out_lines = Vec::with_capacity(lines.len());
        let mut wait_replaced = 0usize;
        let mut existing_moal_wait = false;
        let mut i = 0usize;
        while i < lines.len() {
            if i == start {
                out_lines.push("MOAL_PID=\"\"".to_owned());
                out_lines.push("if [ $((BT_FLAGS & 0x1000)) -ne 0 ]; then".to_owned());
                out_lines.push("    /usr/bin/gr4_load_iw612.sh --markers-only".to_owned());
                out_lines.push("    : > /tmp/gr4_iw612_lazy".to_owned());
                out_lines.push("else".to_owned());
                // F3: On the disabled/stock path (`BT_FLAGS == 0` or lazy IW612 off),
                // keep the exact stock synchronous region detection, marker touches,
                // `iw reg set`, and `insmod mlan.ko` inline before `camctld`,
                // backgrounding ONLY `moal.ko` with `MOAL_PID=$!`.
                for (j, &sline) in lines[start..=end].iter().enumerate() {
                    let st = sline.trim();
                    let next_is_cap = lines
                        .get(start + j + 1)
                        .is_some_and(|n| n.trim() == "MOAL_PID=$!");
                    out_lines.push(format!("    {sline}"));
                    if st.starts_with(MOAL_INSMOD_PREFIX) && st.ends_with(" &") && !next_is_cap {
                        out_lines.push(format!("    {}MOAL_PID=$!", leading_ws(sline)));
                    }
                }
                out_lines.push("fi".to_owned());
                i = end + 1;
                continue;
            }
            let line = lines[i];
            let t = line.trim();
            if t == "wait %1" {
                wait_replaced += 1;
                out_lines.push(format!("{}{MOAL_WAIT_GUARD}", leading_ws(line)));
            } else {
                if t.contains("wait \"$MOAL_PID\"") {
                    existing_moal_wait = true;
                }
                out_lines.push(line.to_owned());
            }
            i += 1;
        }
        if wait_replaced == 0 && !existing_moal_wait {
            return Err(BattInitfsError::AnchorCount {
                file: FILE,
                anchor: "wait %1",
                count: 0,
            });
        }
        if wait_replaced > 1 {
            return Err(BattInitfsError::AnchorCount {
                file: FILE,
                anchor: "wait %1",
                count: wait_replaced,
            });
        }
        let mut joined = out_lines.join("\n");
        if text.ends_with('\n') {
            joined.push('\n');
        }
        Ok((joined, helper))
    }

    /// Transforms `etc/rc.local` with the selected battery `INITFS` options.
    ///
    /// Pass `require_stock_sha = true` on raw stock `v1.21` `etc/rc.local`, or
    /// `false` when composing after another verified transform (such as
    /// Instant-UI `LX-T2-01`). Preserves `ENABLE_GET_BT_MODULE_SLEEPING=1` and
    /// GPIO `425` export.
    pub fn transform_rc_local(
        raw: &[u8],
        opts: BattInitfsOptions,
        require_stock_sha: bool,
    ) -> Result<TransformedRcLocal, BattInitfsError> {
        const FILE: &str = "etc/rc.local";
        let src = verify_utf8_and_digest(
            FILE,
            raw,
            require_stock_sha.then_some(STOCK_RC_LOCAL_SHA256),
        )?;
        if src.contains(BATT_RC_MARKER) {
            return Err(BattInitfsError::AlreadyApplied {
                file: FILE,
                marker: BATT_RC_MARKER,
            });
        }
        for inv in [
            "ENABLE_GET_BT_MODULE_SLEEPING=1",
            "echo 425 > /sys/class/gpio/export",
        ] {
            if !src.contains(inv) {
                return Err(BattInitfsError::MissingInvariant {
                    file: FILE,
                    invariant: inv,
                });
            }
        }

        // Insert `gr4_bt_flags()` immediately before `KERNEL_VERSION=$(uname -r)`
        // so `BT_FLAGS` and `BT_LOG` are initialized before both the IW612 block
        // and any `camctld` line hoisted by Instant-UI `LX-T2-01`.
        let mut text = replace_exact_once(
            FILE,
            src,
            KERNEL_VERSION_ANCHOR,
            &format!("{GR4_BT_FLAGS_SNIPPET}\n\n{KERNEL_VERSION_ANCHOR}"),
        )?;

        let load_iw612_sh = if opts.lazy_iw612 {
            let (next, helper) = extract_iw612_block(&text)?;
            text = next;
            Some(helper)
        } else {
            None
        };

        let log_expr = if opts.quiet_logs { "$BT_LOG" } else { "info" };

        if opts.quiet_logs {
            text = replace_exact_once(
                FILE,
                &text,
                "CAMCTLD_LOG=info /usr/bin/run_app /usr/bin/camctld -w &",
                "CAMCTLD_LOG=$BT_LOG /usr/bin/run_app /usr/bin/camctld -w &",
            )?;
            text = replace_exact_once(
                FILE,
                &text,
                "MTPD_LOG_LEVEL=info /usr/bin/run_app /usr/bin/mtpd &",
                "MTPD_LOG_LEVEL=$BT_LOG /usr/bin/run_app /usr/bin/mtpd &",
            )?;
        }

        // sysmgrd (BT-LX-T1-02 / BT-LX-T2-02 / BT-LX-T2-03)
        let sysmgrd_repl = if opts.poll_coalesce || opts.ble_adv_slow {
            let mut s = String::from("BT_SYSMGRD=sysmgrd\n");
            if opts.poll_coalesce && opts.ble_adv_slow {
                s.push_str(
                    "if [ $((BT_FLAGS & 0x6000)) -eq $((0x6000)) ] && [ -x /usr/lib/gr4-eco/sysmgrd ]; then\n\
                         BT_SYSMGRD=/usr/lib/gr4-eco/sysmgrd\n\
                     elif [ $((BT_FLAGS & 0x2000)) -ne 0 ] && [ -x /usr/lib/gr4-eco/poll/sysmgrd ]; then\n\
                         BT_SYSMGRD=/usr/lib/gr4-eco/poll/sysmgrd\n\
                     elif [ $((BT_FLAGS & 0x4000)) -ne 0 ] && [ -x /usr/lib/gr4-eco/ble/sysmgrd ]; then\n\
                         BT_SYSMGRD=/usr/lib/gr4-eco/ble/sysmgrd\n\
                     fi\n",
                );
            } else if opts.poll_coalesce {
                s.push_str(
                    "if [ $((BT_FLAGS & 0x2000)) -ne 0 ] && [ -x /usr/lib/gr4-eco/poll/sysmgrd ]; then\n\
                         BT_SYSMGRD=/usr/lib/gr4-eco/poll/sysmgrd\n\
                     fi\n",
                );
            } else {
                s.push_str(
                    "if [ $((BT_FLAGS & 0x4000)) -ne 0 ] && [ -x /usr/lib/gr4-eco/ble/sysmgrd ]; then\n\
                         BT_SYSMGRD=/usr/lib/gr4-eco/ble/sysmgrd\n\
                     fi\n",
                );
            }
            s.push_str(&format!("SYSMGRD_LOG={log_expr} \"$BT_SYSMGRD\" &"));
            s
        } else {
            format!("SYSMGRD_LOG={log_expr} sysmgrd &")
        };
        if opts.quiet_logs || opts.poll_coalesce || opts.ble_adv_slow {
            text = replace_exact_once(FILE, &text, "SYSMGRD_LOG=info sysmgrd &", &sysmgrd_repl)?;
        }

        // netmgrd & bled (BT-LX-T1-02 / BT-LX-T2-02)
        if opts.poll_coalesce {
            text = replace_exact_once(
                FILE,
                &text,
                "NETMGRD_LOG=info netmgrd &",
                &format!(
                    "BT_NETMGRD=netmgrd\n\
                     if [ $((BT_FLAGS & 0x2000)) -ne 0 ] && [ -x /usr/lib/gr4-eco/netmgrd ]; then\n\
                         BT_NETMGRD=/usr/lib/gr4-eco/netmgrd\n\
                     fi\n\
                     NETMGRD_LOG={log_expr} \"$BT_NETMGRD\" &"
                ),
            )?;
            text = replace_exact_once(
                FILE,
                &text,
                "BLESRVD_LOG=info /usr/bin/run_app /usr/bin/bled &",
                &format!(
                    "BT_BLED=/usr/bin/bled\n\
                     if [ $((BT_FLAGS & 0x2000)) -ne 0 ] && [ -x /usr/lib/gr4-eco/bled ]; then\n\
                         BT_BLED=/usr/lib/gr4-eco/bled\n\
                     fi\n\
                     BLESRVD_LOG={log_expr} /usr/bin/run_app \"$BT_BLED\" &"
                ),
            )?;
        } else if opts.quiet_logs {
            text = replace_exact_once(
                FILE,
                &text,
                "NETMGRD_LOG=info netmgrd &",
                "NETMGRD_LOG=$BT_LOG netmgrd &",
            )?;
            text = replace_exact_once(
                FILE,
                &text,
                "BLESRVD_LOG=info /usr/bin/run_app /usr/bin/bled &",
                "BLESRVD_LOG=$BT_LOG /usr/bin/run_app /usr/bin/bled &",
            )?;
        }

        // webapid (re-read BT_FLAGS after /tmp/mounted; BT-LX-T1-01/02 & BT-LX-T2-02)
        if opts.lazy_webapid || opts.quiet_logs || opts.poll_coalesce {
            let mut w = String::from(
                "BT_FLAGS=$(gr4_bt_flags)\n\
                 BT_FLAGS=${BT_FLAGS:-0x0}\n",
            );
            if opts.quiet_logs {
                w.push_str(
                    "BT_LOG=info\n\
                     if [ $((BT_FLAGS & 0x200)) -ne 0 ]; then\n\
                         BT_LOG=warn\n\
                     fi\n",
                );
            }
            let web_bin = if opts.poll_coalesce {
                w.push_str(
                    "BT_WEBAPID=/usr/bin/webapid\n\
                     if [ $((BT_FLAGS & 0x2000)) -ne 0 ] && [ -x /usr/lib/gr4-eco/webapid ]; then\n\
                         BT_WEBAPID=/usr/lib/gr4-eco/webapid\n\
                     fi\n",
                );
                "\"$BT_WEBAPID\""
            } else {
                "/usr/bin/webapid"
            };
            if opts.lazy_webapid {
                w.push_str(&format!(
                    "if [ $((BT_FLAGS & 0x100)) -ne 0 ]; then\n\
                         echo \"{log_expr}\" > /tmp/gr4_webapid_lazy\n"
                ));
                if opts.poll_coalesce {
                    w.push_str("    echo \"$BT_WEBAPID\" > /tmp/gr4_webapid_bin\n");
                }
                w.push_str(&format!(
                    "else\n\
                         WEBAPID_LOG_LEVEL={log_expr} /usr/bin/run_app {web_bin} &\n\
                     fi"
                ));
            } else {
                w.push_str(&format!(
                    "WEBAPID_LOG_LEVEL={log_expr} /usr/bin/run_app {web_bin} &"
                ));
            }
            text = replace_exact_once(
                FILE,
                &text,
                "WEBAPID_LOG_LEVEL=info /usr/bin/run_app /usr/bin/webapid &",
                &w,
            )?;
        }

        Ok(TransformedRcLocal {
            rc_local: text,
            load_iw612_sh,
        })
    }

    /// Transforms `usr/bin/start_wlan.sh` for `BT-LX-T1-01` (and optionally
    /// `BT-LX-T2-01` lazy IW612 load).
    ///
    /// Spawns lazy `webapid` strictly *after* the `ap_started=1` timeout guard
    /// (`exit 1` at line 52, before the outer `fi` at line 54) with an explicit
    /// `[ "$ap_started" = 1 ]` and `[ -z "$(pidof webapid)" ]` guard so a
    /// SoftAP startup timeout or re-invocation never orphans or duplicates
    /// `webapid`.
    pub fn transform_start_wlan_sh(
        raw: &[u8],
        lazy_iw612: bool,
        require_stock_sha: bool,
    ) -> Result<String, BattInitfsError> {
        const FILE: &str = "usr/bin/start_wlan.sh";
        let src = verify_utf8_and_digest(
            FILE,
            raw,
            require_stock_sha.then_some(STOCK_START_WLAN_SH_SHA256),
        )?;
        if src.contains(BATT_START_WLAN_MARKER) {
            return Err(BattInitfsError::AlreadyApplied {
                file: FILE,
                marker: BATT_START_WLAN_MARKER,
            });
        }
        let mut text = src.to_owned();
        if lazy_iw612 {
            const HOSTAPD_ANCHOR: &str = "    if ! start-stop-daemon -x /usr/sbin/hostapd -p /var/run/hostapd.pid -b -m -o -S -- $HOSTAPD_CONF; then";
            text = replace_exact_once(
                FILE,
                &text,
                HOSTAPD_ANCHOR,
                &format!(
                    "    if [ -f /tmp/gr4_iw612_lazy ] && [ -x /usr/bin/gr4_load_iw612.sh ]; then\n\
                             /usr/bin/gr4_load_iw612.sh --rebind || exit 1\n\
                         fi\n\
                     {HOSTAPD_ANCHOR}"
                ),
            )?;
        }
        const AP_GUARD_ANCHOR: &str = "\
    if [ \"$ap_started\" != 1 ]; then
        echo \"wlan ap mode start timeout\"
        exit 1
    fi
fi";
        const AP_GUARD_REPL: &str = "\
    if [ \"$ap_started\" != 1 ]; then
        echo \"wlan ap mode start timeout\"
        exit 1
    fi
    # gr4-cfw-batt: start_wlan
    if [ \"$ap_started\" = 1 ] && [ -f /tmp/gr4_webapid_lazy ] && [ -z \"$(pidof webapid)\" ]; then
        BT_LOG=$(cat /tmp/gr4_webapid_lazy 2>/dev/null || true)
        [ -n \"$BT_LOG\" ] || BT_LOG=info
        BT_WEBAPID=/usr/bin/webapid
        if [ -f /tmp/gr4_webapid_bin ]; then
            _wb=$(cat /tmp/gr4_webapid_bin 2>/dev/null || true)
            if [ \"$_wb\" = \"/usr/lib/gr4-eco/webapid\" ] && [ -x \"$_wb\" ]; then
                BT_WEBAPID=\"$_wb\"
            fi
        fi
        ( until [ -f /tmp/mounted ]; do usleep 100000; done
          if [ -z \"$(pidof webapid)\" ]; then
              WEBAPID_LOG_LEVEL=$BT_LOG /usr/bin/run_app \"$BT_WEBAPID\"
          fi ) &
    fi
fi";
        replace_exact_once(FILE, &text, AP_GUARD_ANCHOR, AP_GUARD_REPL)
    }

    /// Transforms `usr/bin/stop_wlan.sh` for `BT-LX-T1-01` (sends `SIGUSR1` to
    /// lazy `webapid` after `hostapd` stops cleanly).
    pub fn transform_stop_wlan_sh(
        raw: &[u8],
        require_stock_sha: bool,
    ) -> Result<String, BattInitfsError> {
        const FILE: &str = "usr/bin/stop_wlan.sh";
        let src = verify_utf8_and_digest(
            FILE,
            raw,
            require_stock_sha.then_some(STOCK_STOP_WLAN_SH_SHA256),
        )?;
        if src.contains(BATT_STOP_WLAN_MARKER) {
            return Err(BattInitfsError::AlreadyApplied {
                file: FILE,
                marker: BATT_STOP_WLAN_MARKER,
            });
        }
        const ANCHOR: &str = "\
    if [ \"$hostapd_stopped\" != 1 ]; then
        echo \"cannot stop hostapd\"
        exit 1
    fi
fi";
        const REPL: &str = "\
    if [ \"$hostapd_stopped\" != 1 ]; then
        echo \"cannot stop hostapd\"
        exit 1
    fi
    # gr4-cfw-batt: stop_wlan
    if [ -f /tmp/gr4_webapid_lazy ]; then
        WP=$(pidof webapid 2>/dev/null || true)
        if [ -n \"$WP\" ]; then
            kill -USR1 $WP
        fi
    fi
fi";
        replace_exact_once(FILE, src, ANCHOR, REPL)
    }

    /// Transforms `usr/bin/shutdown.sh` for `BT-LX-T1-01` so `kill -USR1` is
    /// skipped cleanly when lazy `webapid` is not running. Leaves `bled`,
    /// `netmgrd`, `syslogd`, `klogd`, and `umount /media/storage*` untouched
    /// (composable with Instant-UI `LX-T2-02` in either order).
    pub fn transform_shutdown_sh(
        raw: &[u8],
        require_stock_sha: bool,
    ) -> Result<String, BattInitfsError> {
        const FILE: &str = "usr/bin/shutdown.sh";
        let src = verify_utf8_and_digest(
            FILE,
            raw,
            require_stock_sha.then_some(STOCK_SHUTDOWN_SH_SHA256),
        )?;
        if src.contains(BATT_SHUTDOWN_MARKER) {
            return Err(BattInitfsError::AlreadyApplied {
                file: FILE,
                marker: BATT_SHUTDOWN_MARKER,
            });
        }
        if !src.contains("umount /media/storage*") {
            return Err(BattInitfsError::MissingInvariant {
                file: FILE,
                invariant: "umount /media/storage*",
            });
        }
        replace_exact_once(
            FILE,
            src,
            "kill -USR1 `pidof webapid`",
            "# gr4-cfw-batt: shutdown\n\
             WP=$(pidof webapid 2>/dev/null || true)\n\
             if [ -n \"$WP\" ]; then\n\
                 kill -USR1 $WP\n\
             fi",
        )
    }

    /// Transforms `usr/bin/ble_enable.sh` for `BT-LX-T2-01` so IW612 is loaded
    /// idempotently before `hciattach` when `/tmp/gr4_iw612_lazy` is present
    /// (skipping a duplicate `1b000000.mmc` rebind when `IS_RELOAD_REQUIRED=1`).
    pub fn transform_ble_enable_sh(
        raw: &[u8],
        require_stock_sha: bool,
    ) -> Result<String, BattInitfsError> {
        const FILE: &str = "usr/bin/ble_enable.sh";
        let src = verify_utf8_and_digest(
            FILE,
            raw,
            require_stock_sha.then_some(STOCK_BLE_ENABLE_SH_SHA256),
        )?;
        if src.contains(BATT_BLE_ENABLE_MARKER) {
            return Err(BattInitfsError::AlreadyApplied {
                file: FILE,
                marker: BATT_BLE_ENABLE_MARKER,
            });
        }
        const ANCHOR: &str = "hciattach /dev/ttyUSI1 any 115200 flow";
        const REPL: &str = "\
# gr4-cfw-batt: ble_enable
if [ -f /tmp/gr4_iw612_lazy ] && [ -x /usr/bin/gr4_load_iw612.sh ]; then
    if [ \"$IS_RELOAD_REQUIRED\" = \"0\" ]; then
        /usr/bin/gr4_load_iw612.sh --rebind || exit 1
    else
        /usr/bin/gr4_load_iw612.sh || exit 1
    fi
fi
hciattach /dev/ttyUSI1 any 115200 flow";
        replace_exact_once(FILE, src, ANCHOR, REPL)
    }

    /// Applies verified Thumb-2 [`ElfPatchSite`]s to produce a side-by-side eco
    /// copy of a stock Core 3 daemon ELF (leaving the caller's stock slice untouched).
    pub fn apply_elf_patch_sites(
        file: &'static str,
        stock: &[u8],
        expected_sha256: Option<&'static str>,
        sites: &[ElfPatchSite],
    ) -> Result<Vec<u8>, BattInitfsError> {
        if let Some(expected) = expected_sha256 {
            let actual = sha256_hex(stock);
            if actual != expected {
                return Err(BattInitfsError::DigestMismatch {
                    file,
                    actual,
                    expected,
                });
            }
        }
        let mut out = stock.to_vec();
        for site in sites {
            let len = site.expected_stock.len();
            let Some(end) = site.offset.checked_add(len) else {
                return Err(BattInitfsError::ElfSiteMismatch {
                    file,
                    offset: site.offset,
                });
            };
            if site.replacement.len() != len
                || end > out.len()
                || &out[site.offset..end] != site.expected_stock
                || sha256_hex(&out[site.offset..end]) != site.expected_stock_sha256
            {
                return Err(BattInitfsError::ElfSiteMismatch {
                    file,
                    offset: site.offset,
                });
            }
            out[site.offset..end].copy_from_slice(site.replacement);
        }
        Ok(out)
    }

    /// Builds a side-by-side `sysmgrd` eco binary (`BT-LX-T2-02` and/or `BT-LX-T2-03`).
    pub fn build_sysmgrd_eco(
        stock: &[u8],
        poll_coalesce: bool,
        ble_adv_slow: bool,
        require_stock_sha: bool,
    ) -> Result<Vec<u8>, BattInitfsError> {
        let mut sites = Vec::with_capacity(7);
        if poll_coalesce {
            sites.extend_from_slice(&SYSMGRD_POLL_SITES);
        }
        if ble_adv_slow {
            sites.extend_from_slice(&SYSMGRD_BLE_ADV_SITES);
        }
        apply_elf_patch_sites(
            "usr/bin/sysmgrd",
            stock,
            require_stock_sha.then_some(STOCK_SYSMGRD_SHA256),
            &sites,
        )
    }

    /// Builds a side-by-side `netmgrd` eco binary (`BT-LX-T2-02`).
    pub fn build_netmgrd_eco(
        stock: &[u8],
        require_stock_sha: bool,
    ) -> Result<Vec<u8>, BattInitfsError> {
        apply_elf_patch_sites(
            "usr/bin/netmgrd",
            stock,
            require_stock_sha.then_some(STOCK_NETMGRD_SHA256),
            &NETMGRD_POLL_SITES,
        )
    }

    /// Builds a side-by-side `bled` eco binary (`BT-LX-T2-02`).
    pub fn build_bled_eco(
        stock: &[u8],
        require_stock_sha: bool,
    ) -> Result<Vec<u8>, BattInitfsError> {
        apply_elf_patch_sites(
            "usr/bin/bled",
            stock,
            require_stock_sha.then_some(STOCK_BLED_SHA256),
            &BLED_POLL_SITES,
        )
    }

    /// Builds a side-by-side `webapid` eco binary (`BT-LX-T2-02`).
    pub fn build_webapid_eco(
        stock: &[u8],
        require_stock_sha: bool,
    ) -> Result<Vec<u8>, BattInitfsError> {
        apply_elf_patch_sites(
            "usr/bin/webapid",
            stock,
            require_stock_sha.then_some(STOCK_WEBAPID_SHA256),
            &WEBAPID_POLL_SITES,
        )
    }
}

#[cfg(feature = "std")]
pub use host::{
    apply_elf_patch_sites, batt_cave_source_dir, build_bled_eco, build_gr4_batt_cave,
    build_netmgrd_eco, build_sysmgrd_eco, build_webapid_eco, transform_ble_enable_sh,
    transform_rc_local, transform_shutdown_sh, transform_start_wlan_sh, transform_stop_wlan_sh,
    verify_pinned_batt_cave, BattInitfsError, BattInitfsOptions, TransformedRcLocal,
};

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::super::ricoh_gr4_cfw_gate::{
        encode_arm_branch, sha256_hex, GR4_BOOT_GATE_HUNK, GR4_BOOT_GATE_RO_EXT_END_VA,
        GR4_BOOT_GATE_RO_EXT_VA,
    };
    use super::*;

    const SIBLING_UI_HUNK_VAS: [u32; 22] = [
        0x5319_5aa0,
        0x531b_b228,
        0x531b_b63c,
        0x531b_b704,
        0x531e_b7c8,
        0x5323_7024,
        0x5327_3254,
        0x5327_3e08,
        0x5327_70a8,
        0x5327_70e8,
        0x5359_5160,
        0x535a_cd8c,
        0x535b_2718,
        0x535b_2a80,
        0x5365_32e0,
        0x5365_3f44,
        0x5366_48b8,
        0x536c_324c,
        0x5374_48a4,
        0x538f_241c,
        0x53dc_1fcc,
        0x53dc_1fd8,
    ];
    const SIBLING_AF_HUNK_VAS: [u32; 23] = [
        0x5360_e330,
        0x5360_e390,
        0x5360_e3fc,
        0x5360_e4a4,
        0x5360_e4d8,
        0x5360_e6e8,
        0x5362_2a0c,
        0x5362_3338,
        0x5362_68e8,
        0x5362_68f4,
        0x5362_6974,
        0x5362_6a44,
        0x5362_6cd8,
        0x5363_3fc4,
        0x5363_e1f0,
        0x5363_e730,
        0x5363_f6ec,
        0x5365_3ea8,
        0x5365_bf48,
        0x5366_57c4,
        0x5367_4ff8,
        0x5389_6f94,
        0x538e_91f8,
    ];

    fn overlaps(a: u32, b: u32, c: u32, d: u32) -> bool {
        a < d && c < b
    }

    #[test]
    fn pinned_batt_hunks_fences_and_disjointness() {
        verify_pinned_batt_cave().expect("pinned batt cave SHA-256");
        assert_eq!(
            GR4_BATT_CAVE_BYTES.len() as u32,
            SYM_BT_T2_END - GR4_BATT_RO_EXT_VA
        );
        assert!(GR4_BATT_CAVE_BYTES.len() <= GR4_BATT_FALLBACK_CAVE_B_MAX as usize);
        assert_eq!(batt_hunks_for_tier(false).count(), 10);
        assert_eq!(batt_hunks_for_tier(true).count(), 11);
        assert_eq!(GR4_BATT_FENCED_VA_RANGES.len(), 56);
        assert_eq!(GR4_BATT_FENCED_PARTITIONS.len(), 11);

        let mut prev_end = 0u32;
        for h in &GR4_BATT_HUNKS {
            assert!(h.va >= prev_end, "hunks must be strictly sorted: {}", h.id);
            prev_end = h.va + 4;
            assert_eq!(
                sha256_hex(&h.expected_stock),
                h.expected_stock_sha256,
                "{}",
                h.id
            );
            assert_eq!(
                encode_arm_branch(h.va, h.branch_target_va(), h.is_branch_link),
                Some(h.replacement),
                "{}",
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
            assert_eq!(find_batt_fence_overlap(h.va, h.va + 4), None, "{}", h.id);
        }

        let mut ours: Vec<(&str, u32, u32)> = GR4_BATT_HUNKS
            .iter()
            .map(|h| (h.id, h.va, h.va + 4))
            .collect();
        ours.push((
            GR4_BOOT_GATE_HUNK.id,
            GR4_BOOT_GATE_HUNK.va,
            GR4_BOOT_GATE_HUNK.va + 4,
        ));
        ours.push((
            "GR4_BATT_RO_EXT",
            GR4_BATT_RO_EXT_VA,
            GR4_BATT_RO_EXT_END_VA,
        ));
        ours.push((
            "GR4_BOOT_GATE_RO_EXT",
            GR4_BOOT_GATE_RO_EXT_VA,
            GR4_BOOT_GATE_RO_EXT_END_VA,
        ));
        ours.push(("GR4_BATT_STATE", GR4_BATT_STATE_VA, GR4_BATT_STATE_END_VA));

        for i in 0..ours.len() {
            let (name, s, e) = ours[i];
            assert_eq!(find_batt_fence_overlap(s, e), None, "{name}");
            for &(on, os, oe) in &ours[i + 1..] {
                assert!(!overlaps(s, e, os, oe), "{name} overlaps {on}");
            }
            for &va in SIBLING_UI_HUNK_VAS.iter().chain(SIBLING_AF_HUNK_VAS.iter()) {
                assert!(
                    !overlaps(s, e, va, va + 4),
                    "{name} overlaps sibling {va:#x}"
                );
            }
            for &(sn, ss, se) in &[
                ("AF_RO_EXT", 0x5441_0000, 0x5444_0000),
                ("UI_RO_EXT", 0x5444_0000, 0x5445_0000),
                ("RO_EXT_GUARD", 0x5440_ce00, 0x5440_f000),
                ("KILLSW_LMA", 0x5440_cdf4, 0x5440_ce00),
                ("AF_IPC", 0x50ac_0000, 0x50ac_1000),
                ("G4LX", 0x50ac_1000, 0x50ac_1010),
                ("GR4_WIFI_STATE", 0x50ac_1040, 0x50ac_1060),
                ("GR4_UI_STATE", 0x58fe_2000, 0x58fe_2010),
                ("UI_DROPPED_T2_07", 0x53aa_3124, 0x53aa_3198),
                ("BOOT_UTIL_FWUP", 0x53aa_3ffc, 0x53aa_4864),
                ("SYSCTRL_FWUP", 0x53ab_5400, 0x53ab_b500),
            ] {
                assert!(!overlaps(s, e, ss, se), "{name} overlaps {sn}");
            }
        }

        for site in SYSMGRD_POLL_SITES
            .iter()
            .chain(&NETMGRD_POLL_SITES)
            .chain(&BLED_POLL_SITES)
            .chain(&WEBAPID_POLL_SITES)
            .chain(&SYSMGRD_BLE_ADV_SITES)
        {
            assert_eq!(site.expected_stock.len(), site.replacement.len());
            assert_eq!(sha256_hex(site.expected_stock), site.expected_stock_sha256);
        }
    }

    #[test]
    fn batt_state_roundtrip() {
        let mut st = Gr4BattState::armed_default(BT_F_DEFAULT_MASK);
        st.last_roll = -1234;
        st.last_pitch = 5678;
        st.sleep_ticks = 19;
        st.imu_init = 1;
        let bytes = st.to_le_bytes();
        assert_eq!(Gr4BattState::from_le_bytes(bytes), st);
    }

    #[test]
    fn rebuild_batt_cave_matches_pinned_bytes() {
        let tc = crate::CaveToolchain::discover().expect("discover LLVM toolchain");
        let tmp = tempfile::tempdir().expect("tempdir");
        let rebuilt = build_gr4_batt_cave(&tc, tmp.path()).expect("rebuild batt cave");
        assert_eq!(rebuilt.bytes.as_slice(), GR4_BATT_CAVE_BYTES.as_slice());
    }

    #[test]
    fn synthetic_initfs_and_elf_transforms() {
        let mut fab =
            String::from("if [ \"$FAB_CODE\" = \"0x00000001\" ]; then\n    touch /tmp/tsmc\n");
        for i in 0..12 {
            if i == 6 {
                fab.push_str("elif [ \"$FAB_CODE\" = \"0x00000010\" ]; then\n    touch /tmp/umc\n");
            }
            fab.push_str(&format!(
                "    if [ \"$REGION_CODE\" = \"0x{i:08x}\" ]; then\n\
                 \x20       touch /tmp/support_5g\n\
                 \x20       iw reg set US\n\
                 \x20       insmod /lib/modules/$KERNEL_VERSION/extra/mlan.ko\n\
                 \x20       insmod /lib/modules/$KERNEL_VERSION/extra/moal.ko mod_para=nxp/wifi_mod_para.conf &\n\
                 \x20   fi\n"
            ));
        }
        fab.push_str("fi\n");
        let rc = format!(
            "#!/bin/sh -e\n\
             ENABLE_GET_BT_MODULE_SLEEPING=1\n\
             echo 425 > /sys/class/gpio/export\n\
             KERNEL_VERSION=$(uname -r)\n\
             {fab}\
             CAMCTLD_LOG=info /usr/bin/run_app /usr/bin/camctld -w &\n\
             SYSMGRD_LOG=info sysmgrd &\n\
             NETMGRD_LOG=info netmgrd &\n\
             wait %1\n\
             BLESRVD_LOG=info /usr/bin/run_app /usr/bin/bled &\n\
             WEBAPID_LOG_LEVEL=info /usr/bin/run_app /usr/bin/webapid &\n\
             MTPD_LOG_LEVEL=info /usr/bin/run_app /usr/bin/mtpd &\n\
             exit 0\n"
        );
        let t1 = transform_rc_local(rc.as_bytes(), BattInitfsOptions::TIER1, false).expect("t1");
        assert!(t1.load_iw612_sh.is_none());
        assert!(t1.rc_local.contains("CAMCTLD_LOG=$BT_LOG"));
        assert!(t1.rc_local.contains("/tmp/gr4_webapid_lazy"));
        assert!(t1.rc_local.contains("echo 425 > /sys/class/gpio/export"));
        assert!(matches!(
            transform_rc_local(t1.rc_local.as_bytes(), BattInitfsOptions::TIER1, false),
            Err(BattInitfsError::AlreadyApplied { .. })
        ));

        let t2 = transform_rc_local(rc.as_bytes(), BattInitfsOptions::TIER1_AND_TIER2, false)
            .expect("t2");
        let helper = t2.load_iw612_sh.expect("helper");
        assert!(helper.contains("lsmod 2>/dev/null | grep -q '^moal '"));
        assert!(!t2.rc_local.contains("wait %1"));
        assert!(t2.rc_local.contains("wait \"$MOAL_PID\""));
        assert!(t2.rc_local.contains("/usr/lib/gr4-eco/sysmgrd"));
        // F3: disabled else-branch preserves synchronous stock mlan.ko + iw reg set
        // before camctld (never backgrounds gr4_load_iw612.sh).
        assert!(!t2.rc_local.contains("/usr/bin/gr4_load_iw612.sh &"));
        assert!(t2
            .rc_local
            .contains("insmod /lib/modules/$KERNEL_VERSION/extra/mlan.ko"));

        let mut fake_sysmgrd = vec![0u8; 0x20000];
        for s in SYSMGRD_POLL_SITES.iter().chain(&SYSMGRD_BLE_ADV_SITES) {
            fake_sysmgrd[s.offset..s.offset + s.expected_stock.len()]
                .copy_from_slice(s.expected_stock);
        }
        let eco = build_sysmgrd_eco(&fake_sysmgrd, true, true, false).expect("eco");
        for s in SYSMGRD_POLL_SITES.iter().chain(&SYSMGRD_BLE_ADV_SITES) {
            assert_eq!(
                &eco[s.offset..s.offset + s.replacement.len()],
                s.replacement
            );
        }
        fake_sysmgrd[SYSMGRD_POLL_SITES[0].offset] ^= 1;
        assert!(matches!(
            build_sysmgrd_eco(&fake_sysmgrd, true, false, false),
            Err(BattInitfsError::ElfSiteMismatch { .. })
        ));
    }
}
