//! Isolated Ricoh GR IV (`ricoh-gr-iv`, `KB636`, `v1.21`) Pillar-4 Wi-Fi, BLE &
//! GR World connectivity (`v1.21-gr4.1`) `#![no_std]` patch descriptor,
//! reproducible `AP=6` RO ARM32 code cave (`0x5446_0000..0x5446_2000`),
//! freestanding ARMv7 soft-float `LD_PRELOAD` socket-tuning shim
//! (`libgr4_wifi_sock.so`), 25-file regulatory/radio-firmware SHA-256 fence,
//! and `std`-gated Core 3 Linux `INITFS` transforms (`WF-LX-T1-01..07` and
//! `WF-LX-T2-01`).
//!
//! Contains zero proprietary firmware dumps, zero debug tokens, zero sample
//! SSID/PSK strings, and zero Unicorn/GPL dependencies:
//! - `GR4_WIFI_CAVE_BYTES` (`676 B`, built from
//!   `fw/hooks/ricoh-gr-iv/wifi/gr4_wifi_cave.S`) and `LIBGR4_WIFI_SOCK_BYTES`
//!   (`2,280 B`, built from `fw/hooks/ricoh-gr-iv/wifi/libgr4_wifi_sock.c`) are
//!   pinned by exact byte length and SHA-256 in `scripts/check_clean.py`.
//! - All 4 `A7RTOS` 4-byte `BL` hunks (`3` Tier 1 + `1` Tier 2, sorted by VA)
//!   dual-gate on auto-zeroed `CFW_KILLSW` (`0x5505_84f4 == 0x4752_3431`,
//!   `b31|b26` T1, `b31|b26|b27` T2, matching fault bits clear) before reading
//!   non-cached `GR4_WIFI_STATE` (`0x50ac_1040..0x50ac_1060`, `"G4WF"` LE).
//! - Zero stock Core 3 ELFs are modified in place (`usr/bin/webapid` and
//!   `usr/bin/bled` stay 100% byte-identical; `WF-LX-T2-01` writes an optional
//!   side-by-side copy at `usr/lib/gr4-wifi/webapid`, and `WF-LX-T1-05` fixes
//!   `bled`'s `/tmp/wlan_mode` `inotify_add_watch` race by pre-seeding
//!   `/tmp/wlan_mode` with `"off\n"` mode `0644` and keeping stock
//!   `/usr/bin/bled` over eco `bled`).
//! - `WF-LX-T2-02` (`tcp_westwood.ko` and `moal.ko` `aggrctrl=1`) remains
//!   intentionally OFF pending on-camera HIL A/B testing.
//! - Zero bytes are modified across all 25 `lib/firmware/*` files (including
//!   `regulatory.db*` and `nxp/*`) and all 11 non-`RTOS`/non-`INITFS`
//!   partitions.

use serde::Serialize;

pub use super::ricoh_gr4_cfw_batt::{
    ElfPatchSite, ECO_SYSMGRD_POLL_PATH, GR4_BATT_FENCED_PARTITIONS, GR4_V121_INITFS_SHA256,
    LAZY_IW612_HELPER_PATH, STOCK_BLED_SHA256, STOCK_BLE_ENABLE_SH_SHA256, STOCK_NETMGRD_SHA256,
    STOCK_RC_LOCAL_SHA256, STOCK_SHUTDOWN_SH_SHA256, STOCK_START_WLAN_SH_SHA256,
    STOCK_STOP_WLAN_SH_SHA256, STOCK_SYSMGRD_SHA256, STOCK_WEBAPID_SHA256,
};
pub use super::ricoh_gr4_cfw_gate::{
    CFW_BOOT_MAGIC, CFW_FLAG_MASTER_ARMED, CFW_FLAG_WIFI, CFW_FLAG_WIFI_DEFAULT, CFW_FLAG_WIFI_T2,
    CFW_KILLSW_FAULT_VA, CFW_KILLSW_FLAGS_VA, CFW_KILLSW_LEN, CFW_KILLSW_LMA_VA,
    CFW_KILLSW_MAGIC_VA, GR4_LINUX_IPC_FLAGS_VA, GR4_LINUX_IPC_MAGIC, GR4_LINUX_IPC_VA,
    GR4_V121_FULL_SHA256, GR4_V121_FWDC248B_SHA256, GR4_V121_RTOS_BASE_VA,
    GR4_V121_RTOS_FULL_OFFSET, GR4_V121_RTOS_SHA256, GR4_V121_RTOS_SIZE, GR4_WIFI_STATE_END_VA,
    GR4_WIFI_STATE_VA,
};

// --- Kill-switch & G4LX bit masks ---

/// Wi-Fi Tier 1 enable/fault bit (`b26`, alias of [`CFW_FLAG_WIFI`]).
pub const CFW_FLAG_WIFI_T1: u32 = CFW_FLAG_WIFI;
/// Wi-Fi pillar mask (`b26 | b27`, disjoint from battery `0x0300_0000`).
pub const CFW_FLAG_WIFI_MASK: u32 = 0x0c00_0000;
/// Required armed & un-faulted `CFW_KILLSW` mask for Tier 1 (`b31 | b26`).
pub const CFW_WF_T1_ARM_MASK: u32 = CFW_FLAG_MASTER_ARMED | CFW_FLAG_WIFI_T1;
/// Required armed & un-faulted `CFW_KILLSW` mask for Tier 2 (`b31 | b26 | b27`).
pub const CFW_WF_T2_ARM_MASK: u32 = CFW_WF_T1_ARM_MASK | CFW_FLAG_WIFI_T2;

// --- Pinned stock INITFS geometry & additional audited config SHA-256s ---

/// Byte offset of `INITFS` inside unpacked `gr4_full.bin`.
pub const GR4_V121_INITFS_FULL_OFFSET: u32 = 0x019a_8348;
/// Pinned stock `INITFS` 4 KiB-padded partition length (`21,975,040` B).
pub const GR4_V121_INITFS_SIZE: u32 = 21_975_040;
/// Pinned stock `etc/udhcpd.conf` SHA-256 (never modified in place).
pub const STOCK_UDHCPD_CONF_SHA256: &str =
    "2001c092807fdf97d9f08d1c97e1ccb649f6b4501c58fd3d44a7458667e62e99";
/// Pinned stock `etc/hostapd_24GHz.conf` SHA-256 (never modified in place).
pub const STOCK_HOSTAPD_24GHZ_CONF_SHA256: &str =
    "b2ee430b6a705d5d36db4578e5395ed771be11f993eb4e063a53f53a86c77cb3";
/// Pinned stock `etc/hostapd_5GHz.conf` SHA-256 (never modified in place).
pub const STOCK_HOSTAPD_5GHZ_CONF_SHA256: &str =
    "d072d3a138baabee5a193d5c2eb452c6788634f99c9edf0b015e52426c435aed";
/// Number of fab/region `insmod .../moal.ko ... &` branches in stock `etc/rc.local`.
pub const STOCK_RC_LOCAL_MOAL_BRANCHES: usize = 12;

// --- Cave, socket shim & non-cached state layout ---

/// Base VA of the Wi-Fi `AP=6` RO+X cave (`0x5446_0000..0x5446_2000`).
pub const GR4_WIFI_RO_EXT_VA: u32 = 0x5446_0000;
/// Reserved byte budget for the Wi-Fi cave (`8,192 B`).
pub const GR4_WIFI_RO_EXT_MAX: u32 = 0x2000;
/// Exclusive end VA of the reserved Wi-Fi cave window.
pub const GR4_WIFI_RO_EXT_END_VA: u32 = GR4_WIFI_RO_EXT_VA + GR4_WIFI_RO_EXT_MAX;
/// Byte length of `.text.wf_t1` inside [`GR4_WIFI_CAVE_BYTES`].
pub const GR4_WIFI_CAVE_T1_LEN: usize = 640;
/// Byte length of `.text.wf_t2` inside [`GR4_WIFI_CAVE_BYTES`].
pub const GR4_WIFI_CAVE_T2_LEN: usize = 36;
/// Pinned SHA-256 of [`GR4_WIFI_CAVE_BYTES`] (`676 B`).
pub const GR4_WIFI_CAVE_SHA256: &str =
    "9c68dd1b8c47231aea5a00d14e2a486eddff2f0d48ef944fae2394e3209e8b11";

/// Pinned SHA-256 of [`LIBGR4_WIFI_SOCK_BYTES`] (`3,372 B`, clang 19.1.7 + LLD 21.1.8).
pub const LIBGR4_WIFI_SOCK_SHA256: &str =
    "4ee8fba31ecff6e4976de43f6fbd82993ca83357a9cf6bed6b50442cbb53e295";
/// Length of the ELF header + program headers + all `PT_LOAD` segments in
/// [`LIBGR4_WIFI_SOCK_BYTES`] (strictly preceding `.comment`).
pub const LIBGR4_WIFI_SOCK_LOAD_PREFIX_LEN: usize = 0x05d0;
/// Pinned SHA-256 of `LIBGR4_WIFI_SOCK_BYTES[..0x05d0]` (invariant across LLD
/// `.comment` version strings when compiled with clang 19).
pub const LIBGR4_WIFI_SOCK_LOAD_PREFIX_SHA256: &str =
    "72c6363a913ba7745ce7391af4130ef42af1d772edcd64a5b3bdaadab1262acc";
/// Required ARM EABI5 soft-float `e_flags` matching Core 3 `/lib/ld-linux.so.3`.
pub const LIBGR4_WIFI_SOCK_E_FLAGS: u32 = 0x0500_0200;

/// Socket options applied by `libgr4_wifi_sock.so` to accepted `AF_INET` and
/// `AF_INET6` sockets (Linux 5.15 `tcp_keepalive_timer`: 5 probes at
/// `t = 10, 13, 16, 19, 22 s`, `RST` at `t = 25 s` from last RX/ACK).
pub const WF_TCP_NODELAY: i32 = 1;
pub const WF_SO_KEEPALIVE: i32 = 1;
pub const WF_TCP_KEEPIDLE_S: i32 = 10;
pub const WF_TCP_KEEPINTVL_S: i32 = 3;
pub const WF_TCP_KEEPCNT: i32 = 5;
pub const WF_TCP_USER_TIMEOUT_MS: i32 = 25_000;

/// Byte length of `GR4_WIFI_STATE` (`0x50ac_1040..0x50ac_1060`).
pub const GR4_WIFI_STATE_LEN: usize = 32;
/// `GR4_WIFI_STATE` magic (`"G4WF"` LE), written last by Core 3 `rc.local`.
pub const GR4_WIFI_STATE_MAGIC: u32 = 0x4657_3447;

// --- `GR4_WIFI_STATE.flags` & `lx_state` bitmasks ---

/// Tier 1: bounded Sleep/APO grace during SoftAP handoff/reconnect + stale `idle_ts` refresh.
pub const WF_F_HANDOFF_GRACE: u32 = 0x0001;
/// Tier 1: block `unique_apo` (`MobileAppGuideController`) while a STA is connected (`{2, 3}`).
pub const WF_F_UNIQUE_APO_GUARD: u32 = 0x0002;
/// Tier 2: extend `WirelessIpc::WaitResponse` `10,000 ms -> 15,000 ms`.
pub const WF_F_IPC_TIMEOUT_15S: u32 = 0x0004;
/// Default Tier 1 `GR4_WIFI_STATE.flags` (`0x3`).
pub const WF_F_T1_MASK: u32 = WF_F_HANDOFF_GRACE | WF_F_UNIQUE_APO_GUARD;
/// Default Tier 1 + Tier 2 `GR4_WIFI_STATE.flags` (`0x7`).
pub const WF_F_T1_T2_MASK: u32 = WF_F_T1_MASK | WF_F_IPC_TIMEOUT_15S;

/// `GR4_WIFI_STATE.lx_state` (`+0x10`) bit 0: `start_wlan.sh` in progress.
/// Strictly owned by `start_wlan` and `stop_wlan`.
pub const WF_LX_AP_STARTING: u32 = 0x0001;

// --- Grace-window defaults, clamps & IPC timeouts ---

pub const WF_DEFAULT_HANDOFF_GRACE_S: u32 = 60;
pub const WF_MIN_HANDOFF_GRACE_S: u32 = 10;
pub const WF_MAX_HANDOFF_GRACE_S: u32 = 180;
pub const WF_DEFAULT_RECONNECT_GRACE_S: u32 = 30;
pub const WF_MIN_RECONNECT_GRACE_S: u32 = 5;
pub const WF_MAX_RECONNECT_GRACE_S: u32 = 120;
pub const WF_IPC_TIMEOUT_STOCK_MS: u32 = 10_000;
pub const WF_IPC_TIMEOUT_EXT_MS: u32 = 15_000;

// --- Stock A7RTOS reference VAs ---

/// Stock `HTCommState` static singleton guard (`bit 0 == 1` when initialized).
pub const STOCK_HTCOMM_GUARD_VA: u32 = 0x550a_22e0;
/// Stock `HTCommState` singleton object base VA.
pub const STOCK_HTCOMM_OBJ_VA: u32 = 0x550a_22e4;
/// Stock `HTCommState.wlan_state` raw `u8` (`0`, `1`, or `2`) at `obj + 0x05`.
pub const STOCK_HTCOMM_RAW_WLAN_VA: u32 = 0x550a_22e9;

pub const STOCK_VA_ASM_CAN_ENTER_SLEEP: u32 = 0x5326_06e0;
pub const STOCK_VA_ASM_IS_APO_ALLOWED: u32 = 0x5326_07a0;
pub const STOCK_VA_ASM_CAN_ENTER_APO: u32 = 0x5326_0818;
pub const STOCK_VA_GET_SYS_DATA_MGR: u32 = 0x5375_0a58;
pub const STOCK_VA_GET_WLAN_STATE: u32 = 0x5377_c4f4;
pub const STOCK_VA_EVFLAG_WAIT: u32 = 0x5390_3d38;
pub const STOCK_VA_GET_TICK: u32 = 0x5390_9b08;

// --- Cave symbol table ---

pub const SYM_WF_READ_T1_FLAGS: u32 = 0x5446_0000;
pub const SYM_WF_READ_T2_FLAGS: u32 = 0x5446_0008;
pub const SYM_WF_EVAL_GRACE: u32 = 0x5446_0078;
pub const SYM_WF_CAN_ENTER_SLEEP: u32 = 0x5446_0170;
pub const SYM_WF_IS_APO_ALLOWED: u32 = 0x5446_01a4;
pub const SYM_WF_CAN_ENTER_APO: u32 = 0x5446_024c;
pub const SYM_WF_T1_END: u32 = 0x5446_0280;
pub const SYM_WF_IPC_WAIT_RESP: u32 = 0x5446_0280;
pub const SYM_WF_T2_END: u32 = 0x5446_02a4;

/// All 9 verified text symbols in `gr4_wifi_cave.elf`.
pub const GR4_WIFI_SYMBOLS: [(&str, u32); 9] = [
    ("wf_read_t1_flags", SYM_WF_READ_T1_FLAGS),
    ("wf_read_t2_flags", SYM_WF_READ_T2_FLAGS),
    ("wf_eval_grace", SYM_WF_EVAL_GRACE),
    ("wf_can_enter_sleep", SYM_WF_CAN_ENTER_SLEEP),
    ("wf_is_apo_allowed", SYM_WF_IS_APO_ALLOWED),
    ("wf_can_enter_apo", SYM_WF_CAN_ENTER_APO),
    ("wf_t1_end", SYM_WF_T1_END),
    ("wf_ipc_wait_resp", SYM_WF_IPC_WAIT_RESP),
    ("wf_t2_end", SYM_WF_T2_END),
];

/// Non-cached, single-writer-per-word 32-byte `GR4_WIFI_STATE` block at
/// `0x50ac_1040..0x50ac_1060` (L1 MMU `0x50a1_4c22`, `AP=3 RW, Shareable, NC`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct Gr4WifiState {
    /// `+0x00` (Core 3 `rc.local`, written last): [`GR4_WIFI_STATE_MAGIC`].
    pub magic: u32,
    /// `+0x04` (Core 3 `rc.local`): `WF_F_*` bitmask (`0x3` T1, `0x7` T1+T2).
    pub flags: u32,
    /// `+0x08` (Core 3 `rc.local`): `0 -> 60`, clamped `[10, 180]`.
    pub handoff_grace_s: u32,
    /// `+0x0c` (Core 3 `rc.local`): `0 -> 30`, clamped `[5, 120]`.
    pub reconnect_grace_s: u32,
    /// `+0x10` (Core 3 `start_wlan`/`stop_wlan` only): `b0 = ap_starting`.
    pub lx_state: u32,
    /// `+0x14` (`A7RTOS` `APP` `OnTick` only): `[15:0] grace_rem_s`, `[23:16] prev_raw`.
    pub rtos_grace: u32,
    /// `+0x18` (`A7RTOS` `APP` `OnTick` only): wrapping inhibited-tick counter.
    pub rtos_inhibit_cnt: u32,
    /// `+0x1c` (reserved): must be `0`.
    pub reserved: u32,
}

impl Gr4WifiState {
    /// All-zero disarmed state (as wiped by `gr4_boot_gate.S` on every boot).
    pub const ZERO: Self = Self {
        magic: 0,
        flags: 0,
        handoff_grace_s: 0,
        reconnect_grace_s: 0,
        lx_state: 0,
        rtos_grace: 0,
        rtos_inhibit_cnt: 0,
        reserved: 0,
    };

    /// Default armed state written by Core 3 `gr4_wifi_lib.sh init`.
    pub const fn armed_default(flags: u32) -> Self {
        Self {
            magic: GR4_WIFI_STATE_MAGIC,
            flags,
            handoff_grace_s: WF_DEFAULT_HANDOFF_GRACE_S,
            reconnect_grace_s: WF_DEFAULT_RECONNECT_GRACE_S,
            lx_state: 0,
            rtos_grace: 0,
            rtos_inhibit_cnt: 0,
            reserved: 0,
        }
    }

    /// Remaining grace ticks (`rtos_grace[15:0]`).
    pub const fn grace_rem_s(self) -> u16 {
        (self.rtos_grace & 0xffff) as u16
    }

    /// Last observed raw WLAN state (`rtos_grace[23:16]`, `{0, 1, 2}`).
    pub const fn prev_raw(self) -> u8 {
        ((self.rtos_grace >> 16) & 0xff) as u8
    }

    /// Encodes `GR4_WIFI_STATE` as 32 little-endian bytes.
    pub fn to_le_bytes(self) -> [u8; GR4_WIFI_STATE_LEN] {
        let mut out = [0u8; GR4_WIFI_STATE_LEN];
        out[0x00..0x04].copy_from_slice(&self.magic.to_le_bytes());
        out[0x04..0x08].copy_from_slice(&self.flags.to_le_bytes());
        out[0x08..0x0c].copy_from_slice(&self.handoff_grace_s.to_le_bytes());
        out[0x0c..0x10].copy_from_slice(&self.reconnect_grace_s.to_le_bytes());
        out[0x10..0x14].copy_from_slice(&self.lx_state.to_le_bytes());
        out[0x14..0x18].copy_from_slice(&self.rtos_grace.to_le_bytes());
        out[0x18..0x1c].copy_from_slice(&self.rtos_inhibit_cnt.to_le_bytes());
        out[0x1c..0x20].copy_from_slice(&self.reserved.to_le_bytes());
        out
    }

    /// Decodes `GR4_WIFI_STATE` from 32 little-endian bytes.
    pub fn from_le_bytes(b: [u8; GR4_WIFI_STATE_LEN]) -> Self {
        Self {
            magic: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            flags: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            handoff_grace_s: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            reconnect_grace_s: u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
            lx_state: u32::from_le_bytes([b[16], b[17], b[18], b[19]]),
            rtos_grace: u32::from_le_bytes([b[20], b[21], b[22], b[23]]),
            rtos_inhibit_cnt: u32::from_le_bytes([b[24], b[25], b[26], b[27]]),
            reserved: u32::from_le_bytes([b[28], b[29], b[30], b[31]]),
        }
    }
}

/// Fail-closed Core 3 `G4LX` Wi-Fi tier decoder (`0` stock, `1` T1, `2` T1+T2),
/// matching `gr4_wifi_lib.sh`'s overflow-free POSIX `case` nibble patterns 1:1.
pub const fn decode_g4lx_wifi_tier(magic: u32, enable_flags: u32, restricted_startup: bool) -> u8 {
    if restricted_startup || magic != GR4_LINUX_IPC_MAGIC {
        return 0;
    }
    if (enable_flags & CFW_WF_T2_ARM_MASK) == CFW_WF_T2_ARM_MASK {
        2
    } else if (enable_flags & CFW_WF_T1_ARM_MASK) == CFW_WF_T1_ARM_MASK {
        1
    } else {
        0
    }
}

/// Wi-Fi patch rollout tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WifiTier {
    /// Core low-risk Tier 1 (`b31 | b26`).
    Tier1,
    /// Follow-on Tier 2 (`b31 | b26 | b27`).
    Tier2,
}

/// Single-word 4-byte ARM32 `A7RTOS` Wi-Fi patch-hunk descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct WifiRtosHunk {
    pub id: &'static str,
    pub tier: WifiTier,
    pub flag_mask: u32,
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
    pub stock_target_va: u32,
    pub boot_mode6_reachable: bool,
    pub summary: &'static str,
}

impl WifiRtosHunk {
    /// Direct BL target encoded in `replacement` (recovery veneer when present,
    /// otherwise `shim_va`).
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

/// All 4 Pillar-4 `A7RTOS` 4-byte `BL` patch hunks (sorted strictly by VA).
pub const GR4_WIFI_HUNKS: [WifiRtosHunk; 4] = [
    WifiRtosHunk {
        id: "WF-RT-T1-01",
        tier: WifiTier::Tier1,
        flag_mask: WF_F_HANDOFF_GRACE,
        va: 0x5326_11d0,
        expected_stock: [0x42, 0xfd, 0xff, 0xeb],
        expected_stock_sha256: "fa998ed3ed1607c198b79d1f0e542825bafb33929b7de29c30efb3de2dd50dd0",
        replacement: [0x71, 0x8b, 0xf6, 0xeb],
        shim_symbol: "wf_can_enter_sleep",
        shim_va: SYM_WF_CAN_ENTER_SLEEP,
        veneer_va: Some(super::ricoh_gr4_cfw_gate::SYM_RV_WF_CAN_ENTER_SLEEP),
        stock_target_va: STOCK_VA_ASM_CAN_ENTER_SLEEP,
        boot_mode6_reachable: true,
        summary: "Bounded Sleep inhibit during SoftAP handoff (60 s) and reconnect (30 s)",
    },
    WifiRtosHunk {
        id: "WF-RT-T1-02",
        tier: WifiTier::Tier1,
        flag_mask: WF_F_HANDOFF_GRACE | WF_F_UNIQUE_APO_GUARD,
        va: 0x5326_126c,
        expected_stock: [0x4b, 0xfd, 0xff, 0xeb],
        expected_stock_sha256: "a2928c6748c92dba03037ca92b2bd55b84835b03960008389f22508f54211e9b",
        replacement: [0x51, 0x8b, 0xf6, 0xeb],
        shim_symbol: "wf_is_apo_allowed",
        shim_va: SYM_WF_IS_APO_ALLOWED,
        veneer_va: Some(super::ricoh_gr4_cfw_gate::SYM_RV_WF_IS_APO_ALLOWED),
        stock_target_va: STOCK_VA_ASM_IS_APO_ALLOWED,
        boot_mode6_reachable: true,
        summary:
            "Latch prev_raw=2, refresh stale idle_ts, and guard unique APO while STA connected",
    },
    WifiRtosHunk {
        id: "WF-RT-T1-03",
        tier: WifiTier::Tier1,
        flag_mask: WF_F_HANDOFF_GRACE,
        va: 0x5326_127c,
        expected_stock: [0x65, 0xfd, 0xff, 0xeb],
        expected_stock_sha256: "b5bc56d531f6ada5c6cd2c975ff96eba627dab1e1b0cd2c61f7f1817d35fab69",
        replacement: [0x54, 0x8b, 0xf6, 0xeb],
        shim_symbol: "wf_can_enter_apo",
        shim_va: SYM_WF_CAN_ENTER_APO,
        veneer_va: Some(super::ricoh_gr4_cfw_gate::SYM_RV_WF_CAN_ENTER_APO),
        stock_target_va: STOCK_VA_ASM_CAN_ENTER_APO,
        boot_mode6_reachable: true,
        summary: "Bounded APO inhibit during SoftAP handoff (60 s) and reconnect (30 s)",
    },
    WifiRtosHunk {
        id: "WF-RT-T2-01",
        tier: WifiTier::Tier2,
        flag_mask: WF_F_IPC_TIMEOUT_15S,
        va: 0x535f_393c,
        expected_stock: [0xfd, 0x40, 0x0c, 0xeb],
        expected_stock_sha256: "4fbee4dbfe40753a9636c484ab07dd021b5341f27818e582e60ebbacd70240a3",
        replacement: [0x4f, 0xb2, 0x39, 0xeb],
        shim_symbol: "wf_ipc_wait_resp",
        shim_va: SYM_WF_IPC_WAIT_RESP,
        veneer_va: None,
        stock_target_va: STOCK_VA_EVFLAG_WAIT,
        boot_mode6_reachable: false,
        summary: "Extend WirelessIpc::WaitResponse 10,000 ms -> 15,000 ms (matching stock cmd 14)",
    },
];

/// Error returned by [`apply_wifi_hunks`] (leaves the target slice untouched).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WifiPatchError {
    OutOfBounds {
        id: &'static str,
        va: u32,
        rtos_len: usize,
    },
    PreimageMismatch {
        id: &'static str,
        va: u32,
        expected: [u8; 4],
        actual: [u8; 4],
    },
}

/// Looks up a Wi-Fi `A7RTOS` hunk by ID (e.g. `"WF-RT-T1-01"`).
pub fn hunk_by_id(id: &str) -> Option<&'static WifiRtosHunk> {
    GR4_WIFI_HUNKS.iter().find(|h| h.id == id)
}

/// Iterates over all Wi-Fi `A7RTOS` hunks belonging to `tier`.
pub fn hunks_for_tier(tier: WifiTier) -> impl Iterator<Item = &'static WifiRtosHunk> {
    GR4_WIFI_HUNKS.iter().filter(move |h| h.tier == tier)
}

/// Atomically verifies every hunk's stock 4-byte pre-image before writing any
/// replacement `BL` into `rtos`.
pub fn apply_wifi_hunks(rtos: &mut [u8], hunks: &[WifiRtosHunk]) -> Result<(), WifiPatchError> {
    for h in hunks {
        if h.va < GR4_V121_RTOS_BASE_VA {
            return Err(WifiPatchError::OutOfBounds {
                id: h.id,
                va: h.va,
                rtos_len: rtos.len(),
            });
        }
        let off = h.rtos_offset();
        let Some(end) = off.checked_add(4) else {
            return Err(WifiPatchError::OutOfBounds {
                id: h.id,
                va: h.va,
                rtos_len: rtos.len(),
            });
        };
        if end > rtos.len() {
            return Err(WifiPatchError::OutOfBounds {
                id: h.id,
                va: h.va,
                rtos_len: rtos.len(),
            });
        }
        let actual = [rtos[off], rtos[off + 1], rtos[off + 2], rtos[off + 3]];
        if actual != h.expected_stock {
            return Err(WifiPatchError::PreimageMismatch {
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

// --- Fenced partitions & 25 hard-fenced regulatory/radio firmware files ---

/// All 11 non-`RTOS`/non-`INITFS` partitions (0 bytes modified by Pillar 4).
pub const GR4_WIFI_FENCED_PARTITIONS: [&str; 11] = GR4_BATT_FENCED_PARTITIONS;

/// Hard-fenced `A7RTOS` `SetSd33_Wifi_BlePower` VA range (never hooked).
pub const GR4_WIFI_FENCED_POWER_RAIL_VA: (u32, u32) = (0x537a_96e0, 0x537a_99c0);

/// All 25 hard-fenced regulatory, calibration, TX-power, and NXP IW612 radio
/// firmware files under `lib/firmware/` in stock GR IV `v1.21` `INITFS`.
/// Zero bytes may ever be modified.
pub const GR4_WIFI_FENCED_FIRMWARE_FILES: [(&str, &str); 25] = [
    (
        "lib/firmware/db.txt",
        "9b2b5f3db76014ba9fd8b3ba3a3b53cdbbbdf1bfee6cd4f59c90c7f03948ac3e",
    ),
    (
        "lib/firmware/regulatory.db",
        "710d416278c42f366c57b40edfe7c3b9b8f5007e139b2008536d9f76c9edd383",
    ),
    (
        "lib/firmware/regulatory.db.p7s",
        "729cdd34049c484b297b9c2b42f909dd8e79fe43534eea6bf9944603a02eeff9",
    ),
    (
        "lib/firmware/nxp/WlanCalData_ext_NXP_dANT.conf",
        "023fc9bf5ff4a29a2661eef3f867b456e52d0e69cc5647a68d42c07b34c60c24",
    ),
    (
        "lib/firmware/nxp/bt_power_config_ALL.sh",
        "303d4fb44e4bed7e255913b78bd5cfe607100f907f18ab29c28f07cf4346b9d2",
    ),
    (
        "lib/firmware/nxp/umc_bt_power_config_ALL.sh",
        "303d4fb44e4bed7e255913b78bd5cfe607100f907f18ab29c28f07cf4346b9d2",
    ),
    (
        "lib/firmware/nxp/sduart_nw61x_v1.bin.se",
        "dde3c2cabae339896e9fc3064ba9cf1e6016ca5d7fa737053d10ce137d7171df",
    ),
    (
        "lib/firmware/nxp/uartuart_n61x_v1.bin.se",
        "b26179c0246260b78b2e514abb698cc71e8c36b88737ddbfb42ce5b5e2193e40",
    ),
    (
        "lib/firmware/nxp/txpower_CA.bin",
        "298d7534adb6bc3f42b837391d60044eca05122b06227f02e020d5548e9be638",
    ),
    (
        "lib/firmware/nxp/txpower_EU.bin",
        "232330dac37a39b1265e1f4d9739aaa6138d3d2648c6f09af7c3faf7a230f219",
    ),
    (
        "lib/firmware/nxp/txpower_JP.bin",
        "1f6ea8a185a8b6d8cee349f247417b963f137ee6b058090902a74b3f888091e5",
    ),
    (
        "lib/firmware/nxp/txpower_US.bin",
        "16007a49422c59f7b31b26a4983621629bfbc7803e714bb9303091e4dd107b46",
    ),
    (
        "lib/firmware/nxp/umc_txpower_CA.bin",
        "298d7534adb6bc3f42b837391d60044eca05122b06227f02e020d5548e9be638",
    ),
    (
        "lib/firmware/nxp/umc_txpower_EU.bin",
        "9ea8c528f5548b173995397da6005433b7ff56dda9e1ef0a4bbab3036c1473c5",
    ),
    (
        "lib/firmware/nxp/umc_txpower_JP.bin",
        "1f6ea8a185a8b6d8cee349f247417b963f137ee6b058090902a74b3f888091e5",
    ),
    (
        "lib/firmware/nxp/umc_txpower_US.bin",
        "9211d8930d893ab714717fc82a34431c37f864d3a83f6e2e66345b3a7b440af9",
    ),
    (
        "lib/firmware/nxp/rutxpower_CA.bin",
        "0a6fea0eb31fbab4e363b0f801c9c3f547aa6f8bb5abaca47d66de420a64ac02",
    ),
    (
        "lib/firmware/nxp/rutxpower_CA-ed_mac.bin",
        "b1e828dbc331a9281918690d81df0c71f6575355616469f049767a046b6fad39",
    ),
    (
        "lib/firmware/nxp/rutxpower_EU.bin",
        "8fa86fa3051000d5e5b4bdc16e9506cd28ec0cac71245b0e392cc5e3d7b02449",
    ),
    (
        "lib/firmware/nxp/rutxpower_EU-ed_mac.bin",
        "8ae77114a064476e3f705020d263e64d0d57de6c39c93c9c334498fb8581e518",
    ),
    (
        "lib/firmware/nxp/rutxpower_JP.bin",
        "d5b2fc9bbdc1763ba8c0fbb518da6ca87ab934a399b6c7b2a4a570611fe91ba8",
    ),
    (
        "lib/firmware/nxp/rutxpower_JP-ed_mac.bin",
        "c61491b08a8117b787f1b536db094c659415cb81e933d6716345c4b80891ac7b",
    ),
    (
        "lib/firmware/nxp/rutxpower_US.bin",
        "26f007e98abb044186693c68bbfe165f32c821484cab218ffef9071d6e5cef5d",
    ),
    (
        "lib/firmware/nxp/rutxpower_US-ed_mac.bin",
        "d1090d0ddd2332eec226118ae06f4cc4265e77fa2df64ae772ce9bf0de5c03df",
    ),
    (
        "lib/firmware/nxp/wifi_mod_para.conf",
        "88eb28e6d6f759793049fa75e23c5f9731c3cd41b53e86b87c01e03e9129f26b",
    ),
];

/// Returns `true` if `rel_path` (with or without a leading `/`) targets any
/// entry in [`GR4_WIFI_FENCED_FIRMWARE_FILES`] or anything under `lib/firmware/`.
pub fn is_fenced_firmware_path(rel_path: &str) -> bool {
    let norm = rel_path.strip_prefix('/').unwrap_or(rel_path);
    norm.starts_with("lib/firmware/")
        || GR4_WIFI_FENCED_FIRMWARE_FILES
            .iter()
            .any(|&(p, _)| p == norm)
}

// --- Core 3 INITFS paths, sysctls, udhcpd config & side-by-side webapid ---

/// Directory holding side-by-side Pillar-4 Core 3 artifacts (mode `0755`).
pub const WIFI_LIB_DIR: &str = "usr/lib/gr4-wifi";
/// Install path for [`LIBGR4_WIFI_SOCK_BYTES`] (mode `0755` for UID `1000`).
pub const WIFI_SOCK_SHIM_PATH: &str = "usr/lib/gr4-wifi/libgr4_wifi_sock.so";
/// Install path for optional Tier 2 side-by-side `webapid` (`WF-LX-T2-01`,
/// preserving basename `webapid` so `pidof.sysvinit` matches natively).
pub const WIFI_WEBAPID_PATH: &str = "usr/lib/gr4-wifi/webapid";
/// Install path for [`GR4_WIFI_LIB_SH`] (mode `0755`).
pub const WIFI_HELPER_PATH: &str = "usr/bin/gr4_wifi_lib.sh";

/// All `INITFS` paths created or replaced by Pillar 4 (none under `lib/firmware/`,
/// and zero stock `/usr/bin` ELFs).
pub const GR4_WIFI_TOUCHED_INITFS_PATHS: [&str; 8] = [
    "etc/rc.local",
    "usr/bin/start_wlan.sh",
    "usr/bin/stop_wlan.sh",
    "usr/bin/ble_enable.sh",
    LAZY_IW612_HELPER_PATH,
    WIFI_HELPER_PATH,
    WIFI_SOCK_SHIM_PATH,
    WIFI_WEBAPID_PATH,
];

/// `WF-LX-T2-01`: side-by-side `webapid` `dumb_timer_queue::step_` `5 s -> 15 s`
/// (`movs r3, #5` -> `movs r3, #15`). Intentionally omits `BT-LX-T2-02`'s
/// `0x4f028` patch (which is the `too many connections` backoff, not an idle poll).
pub const WEBAPID_KEEPALIVE_SITES: [ElfPatchSite; 1] = [ElfPatchSite {
    offset: 0x04_e5cc,
    expected_stock: &[0x05, 0x23],
    expected_stock_sha256: "56f36329382058030645deecf32e812e464e74986a56aa423eee905b285aefec",
    replacement: &[0x0f, 0x23],
    summary: "dumb_timer_queue::step_ movs r3, #5 -> movs r3, #15 (5 s -> 15 s)",
}];

/// Exact 14 `/proc/sys` network tunables applied by `WF-LX-T1-06` when
/// `WF_TIER >= 1` (`netdev_max_backlog`, `tcp_tw_reuse`, `tcp_mtu_probing`,
/// `tcp_mem`, and `tcp_congestion_control` stay stock).
pub const GR4_WIFI_SYSCTLS: [(&str, &str); 14] = [
    ("/proc/sys/net/core/rmem_max", "1048576"),
    ("/proc/sys/net/core/wmem_max", "2097152"),
    ("/proc/sys/net/core/rmem_default", "262144"),
    ("/proc/sys/net/core/wmem_default", "524288"),
    ("/proc/sys/net/ipv4/tcp_rmem", "4096 131072 1048576"),
    ("/proc/sys/net/ipv4/tcp_wmem", "4096 262144 2097152"),
    ("/proc/sys/net/ipv4/tcp_keepalive_time", "30"),
    ("/proc/sys/net/ipv4/tcp_keepalive_intvl", "5"),
    ("/proc/sys/net/ipv4/tcp_keepalive_probes", "3"),
    ("/proc/sys/net/ipv4/tcp_fin_timeout", "15"),
    ("/proc/sys/net/ipv4/tcp_slow_start_after_idle", "0"),
    ("/proc/sys/net/ipv4/tcp_notsent_lowat", "262144"),
    ("/proc/sys/net/ipv4/tcp_retries2", "6"),
    ("/proc/sys/net/ipv4/tcp_no_metrics_save", "1"),
];

/// Exact runtime `/tmp/udhcpd.wifi.conf` written by `WF-LX-T1-04` (99 IPs,
/// RAM-backed lease file, intentionally omits `router` and `dns` so phones keep
/// cellular internet routing).
pub const GR4_WIFI_UDHCPD_CONF: &str = "\
start         192.168.0.2
end           192.168.0.100
interface     uap0
max_leases    99
lease_file    /tmp/udhcpd.leases
pidfile       /var/run/udhcpd.pid
auto_time     300
decline_time  60
conflict_time 60
offer_time    30
option subnet 255.255.255.0
option lease  3600
";

/// Clean-room POSIX `/usr/bin/gr4_wifi_lib.sh` helper (mode `0755`).
///
/// Uses strictly applets verified present in stock GR IV `v1.21` `INITFS`
/// (BusyBox `v1.35.0` `ash` + `devmem2`, `pidof`, `start-stop-daemon`,
/// `hostapd_cli`, `ip`, `ifconfig`, `lsmod`, `awk`, `sed`, `grep`, `usleep`,
/// `mkdir`, `rmdir`, `rm`, `mv`, `ln`, `readlink`, `cat`, `chmod`, `touch`,
/// `kill`).
pub const GR4_WIFI_LIB_SH: &str = r##"#!/bin/sh
# gr4-cfw-wifi: Pillar-4 Wi-Fi/BLE/GR World runtime helper (v1.21-gr4.1)
# Invoked only from G4LX-gated hooks. Uses only stock v1.21 INITFS applets.

GR4_WLAN_LOCK_DIR=/tmp/gr4_wlan.lock
GR4_WLAN_GATE_LINK=/tmp/gr4_wlan.lock.gate
GR4_WLAN_LOCK_OWNED=0
GR4_WLAN_GATE_OWNED=0
GR4_WLAN_LX_OWNED=0
DEADLINE_CS=0

gr4_is_restrict() {
    [ -f /tmp/startup_mode ] && [ "$(cat /tmp/startup_mode 2>/dev/null || true)" = "restrict" ]
}

gr4_wifi_tier() {
    if gr4_is_restrict; then
        echo 0
        return 0
    fi
    _lm=$(devmem2 0x50ac1000 w 2>/dev/null | sed -n 's/.*: \(0x[0-9A-Fa-f]\{8\}\)$/\1/p' || true)
    case "$_lm" in
        0x584[Cc]3447) ;;
        *) echo 0; return 0 ;;
    esac
    _lf=$(devmem2 0x50ac1004 w 2>/dev/null | sed -n 's/.*: \(0x[0-9A-Fa-f]\{8\}\)$/\1/p' || true)
    case "$_lf" in
        0x[89AaBbCcDdEeFf][CcDdEeFf]??????) _wt=2 ;;
        0x[89AaBbCcDdEeFf][4567]??????) _wt=1 ;;
        *) echo 0; return 0 ;;
    esac
    _lg=$(devmem2 0x50ac1008 w 2>/dev/null | sed -n 's/.*: \(0x[0-9A-Fa-f]\{8\}\)$/\1/p' || true)
    case "$_lg" in
        0x[0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f])
            _fh="0x${_lf#0x}"; _fh="${_fh%????}"; _fl="0x${_lf#0x????}"
            _gh="0x${_lg#0x}"; _gh="${_gh%????}"; _gl="0x${_lg#0x????}"
            if [ $((_fh ^ _gh)) -ne 65535 ] || [ $((_fl ^ _gl)) -ne 65535 ]; then
                echo 0; return 0
            fi
            ;;
        *) echo 0; return 0 ;;
    esac
    echo "$_wt"
}

gr4_read_tier() {
    if gr4_is_restrict; then
        echo 0
        return 0
    fi
    _rt=$(cat /tmp/gr4_wifi_tier 2>/dev/null || true)
    case "$_rt" in
        1|2) echo "$_rt" ;;
        *) echo 0 ;;
    esac
}

gr4_now_cs() {
    _ncs=$(awk '{print int($1*100)}' /proc/uptime 2>/dev/null || true)
    case "$_ncs" in
        ''|*[!0-9]*) echo 0 ;;
        *) echo "$_ncs" ;;
    esac
}

gr4_deadline_expired() {
    if [ "${DEADLINE_CS:-0}" -le 0 ]; then
        return 1
    fi
    _dnow=$(gr4_now_cs)
    [ "$_dnow" -gt 0 ] && [ "$_dnow" -ge "$DEADLINE_CS" ]
}

gr4_cap_cs() {
    _cap="$1"
    if [ "${DEADLINE_CS:-0}" -le 0 ]; then
        echo "$_cap"
        return 0
    fi
    _cnow=$(gr4_now_cs)
    if [ "$_cnow" -le 0 ]; then
        echo "$_cap"
        return 0
    fi
    _rem=$((DEADLINE_CS - _cnow))
    if [ "$_rem" -le 0 ]; then
        echo 0
    elif [ "$_rem" -lt "$_cap" ]; then
        echo "$_rem"
    else
        echo "$_cap"
    fi
}

gr4_wlan_gate_release() {
    if [ "${GR4_WLAN_GATE_OWNED:-0}" = "1" ]; then
        if [ "$(readlink "$GR4_WLAN_GATE_LINK" 2>/dev/null || true)" = "$$" ]; then
            rm -f "$GR4_WLAN_GATE_LINK" 2>/dev/null || true
        fi
        GR4_WLAN_GATE_OWNED=0
    fi
}

# Short-lived atomic metadata gate serializing lockdir acquire, stale-owner
# inspect/reclaim, and unlock so a reclaimer can never remove a live
# successor's lockdir after a prior holder exits and is reaped. Uses
# symlink(2) via `ln -sn` so creation and owner PID publication are atomic.
gr4_wlan_gate_acquire() {
    _gt=0
    _gdead=""
    _gdead_n=0
    while :; do
        if ln -sn "$$" "$GR4_WLAN_GATE_LINK" 2>/dev/null; then
            GR4_WLAN_GATE_OWNED=1
            return 0
        fi
        _go=$(readlink "$GR4_WLAN_GATE_LINK" 2>/dev/null || true)
        case "$_go" in
            ''|*[!0-9]*)
                _gdead=""
                _gdead_n=0
                ;;
            *)
                if ! kill -0 "$_go" 2>/dev/null; then
                    if [ "$_go" = "$_gdead" ]; then
                        _gdead_n=$((_gdead_n + 1))
                        if [ "$_gdead_n" -ge 3 ]; then
                            if mkdir "${GR4_WLAN_GATE_LINK}.reap" 2>/dev/null; then
                                if [ "$(readlink "$GR4_WLAN_GATE_LINK" 2>/dev/null || true)" = "$_go" ]; then
                                    rm -f "$GR4_WLAN_GATE_LINK" 2>/dev/null || true
                                fi
                                rmdir "${GR4_WLAN_GATE_LINK}.reap" 2>/dev/null || true
                                _gdead=""
                                _gdead_n=0
                                continue
                            elif [ "$_gdead_n" -ge 20 ]; then
                                rmdir "${GR4_WLAN_GATE_LINK}.reap" 2>/dev/null || true
                            fi
                        fi
                    else
                        _gdead="$_go"
                        _gdead_n=1
                    fi
                else
                    _gdead=""
                    _gdead_n=0
                fi
                ;;
        esac
        if [ "$_gt" -ge 200 ]; then
            return 1
        fi
        usleep 10000
        _gt=$((_gt + 1))
    done
}

gr4_wlan_unlock() {
    if [ "${GR4_WLAN_LOCK_OWNED:-0}" = "1" ]; then
        if [ "${GR4_WLAN_GATE_OWNED:-0}" = "1" ] || gr4_wlan_gate_acquire; then
            _uowner=$(cat "$GR4_WLAN_LOCK_DIR/pid" 2>/dev/null || true)
            if [ "$_uowner" = "$$" ]; then
                rm -rf "$GR4_WLAN_LOCK_DIR" 2>/dev/null || true
            fi
            gr4_wlan_gate_release
        fi
        GR4_WLAN_LOCK_OWNED=0
    fi
    gr4_wlan_gate_release
}

# Only start_wlan and stop_wlan ever set GR4_WLAN_LX_OWNED=1 and write 0x50ac1050.
gr4_wlan_cleanup_lx() {
    _crc=$?
    if [ "${GR4_WLAN_LX_OWNED:-0}" = "1" ]; then
        devmem2 0x50ac1050 w 0 >/dev/null 2>&1 || true
        GR4_WLAN_LX_OWNED=0
    fi
    gr4_wlan_unlock
    return "$_crc"
}

gr4_wlan_lock() {
    if [ "${GR4_WLAN_LOCKED:-0}" = "1" ]; then
        GR4_WLAN_LOCK_OWNED=0
        return 0
    fi
    trap 'gr4_wlan_unlock' EXIT
    trap 'gr4_wlan_unlock; exit 130' INT
    trap 'gr4_wlan_unlock; exit 143' TERM
    _tmo="${1:-600}"
    case "$_tmo" in
        ''|*[!0-9]*) _tmo=600 ;;
    esac
    _max_tries=$(( (_tmo + 4) / 5 ))
    _tries=0
    _empty=0
    _reclaims=0
    while :; do
        if gr4_wlan_gate_acquire; then
            if mkdir "$GR4_WLAN_LOCK_DIR" 2>/dev/null; then
                printf '%s\n' "$$" > "$GR4_WLAN_LOCK_DIR/pid"
                GR4_WLAN_LOCK_OWNED=1
                gr4_wlan_gate_release
                return 0
            fi
            _owner=$(cat "$GR4_WLAN_LOCK_DIR/pid" 2>/dev/null || true)
            _reclaim=0
            case "$_owner" in
                '')
                    if [ "$_empty" -ge 10 ]; then
                        _reclaim=1
                        _empty=0
                    else
                        _empty=$((_empty + 1))
                    fi
                    ;;
                *[!0-9]*)
                    _empty=0
                    ;;
                *)
                    _empty=0
                    if ! kill -0 "$_owner" 2>/dev/null; then
                        _reclaim=1
                    fi
                    ;;
            esac
            if [ "$_reclaim" = "1" ]; then
                rm -rf "$GR4_WLAN_LOCK_DIR" 2>/dev/null || true
                if mkdir "$GR4_WLAN_LOCK_DIR" 2>/dev/null; then
                    printf '%s\n' "$$" > "$GR4_WLAN_LOCK_DIR/pid"
                    GR4_WLAN_LOCK_OWNED=1
                    gr4_wlan_gate_release
                    return 0
                fi
                _reclaims=$((_reclaims + 1))
                gr4_wlan_gate_release
                if [ "$_reclaims" -le 8 ]; then
                    continue
                fi
            else
                gr4_wlan_gate_release
            fi
        fi
        if [ "$_tries" -ge "$_max_tries" ] || gr4_deadline_expired; then
            return 1
        fi
        usleep 50000
        _tries=$((_tries + 1))
    done
}

gr4_write_sysctl() {
    if [ -w "$1" ]; then
        printf '%s\n' "$2" > "$1" 2>/dev/null || true
    fi
}

gr4_apply_sysctls() {
    gr4_write_sysctl /proc/sys/net/core/rmem_max 1048576
    gr4_write_sysctl /proc/sys/net/core/wmem_max 2097152
    gr4_write_sysctl /proc/sys/net/core/rmem_default 262144
    gr4_write_sysctl /proc/sys/net/core/wmem_default 524288
    gr4_write_sysctl /proc/sys/net/ipv4/tcp_rmem "4096 131072 1048576"
    gr4_write_sysctl /proc/sys/net/ipv4/tcp_wmem "4096 262144 2097152"
    gr4_write_sysctl /proc/sys/net/ipv4/tcp_keepalive_time 30
    gr4_write_sysctl /proc/sys/net/ipv4/tcp_keepalive_intvl 5
    gr4_write_sysctl /proc/sys/net/ipv4/tcp_keepalive_probes 3
    gr4_write_sysctl /proc/sys/net/ipv4/tcp_fin_timeout 15
    gr4_write_sysctl /proc/sys/net/ipv4/tcp_slow_start_after_idle 0
    gr4_write_sysctl /proc/sys/net/ipv4/tcp_notsent_lowat 262144
    gr4_write_sysctl /proc/sys/net/ipv4/tcp_retries2 6
    gr4_write_sysctl /proc/sys/net/ipv4/tcp_no_metrics_save 1
}

gr4_write_udhcpd_conf() {
    cat > /tmp/udhcpd.wifi.conf.tmp <<'EOF'
start         192.168.0.2
end           192.168.0.100
interface     uap0
max_leases    99
lease_file    /tmp/udhcpd.leases
pidfile       /var/run/udhcpd.pid
auto_time     300
decline_time  60
conflict_time 60
offer_time    30
option subnet 255.255.255.0
option lease  3600
EOF
    chmod 644 /tmp/udhcpd.wifi.conf.tmp
    mv -f /tmp/udhcpd.wifi.conf.tmp /tmp/udhcpd.wifi.conf
    touch /tmp/udhcpd.leases
}

gr4_wifi_init() {
    _t=$(gr4_wifi_tier)
    if [ "$_t" = "0" ]; then
        rm -f /tmp/gr4_wifi_tier
        echo 0
        return 0
    fi
    if [ "$_t" = "2" ]; then
        _wf_flags=0x7
    else
        _wf_flags=0x3
    fi
    printf '%s\n' "$_t" > /tmp/gr4_wifi_tier.tmp
    chmod 644 /tmp/gr4_wifi_tier.tmp
    mv -f /tmp/gr4_wifi_tier.tmp /tmp/gr4_wifi_tier
    gr4_apply_sysctls
    gr4_write_udhcpd_conf
    # Populate GR4_WIFI_STATE (0x50ac1040..0x50ac1050), publishing magic last
    # only if every payload write succeeded.
    if devmem2 0x50ac1044 w "$_wf_flags" >/dev/null 2>&1 &&
        devmem2 0x50ac1048 w 60 >/dev/null 2>&1 &&
        devmem2 0x50ac104c w 30 >/dev/null 2>&1 &&
        devmem2 0x50ac1050 w 0 >/dev/null 2>&1; then
        devmem2 0x50ac1040 w 0x46573447 >/dev/null 2>&1 || true
    fi
    echo "$_t"
}

gr4_sanitize_hostapd() {
    (
        umask 077
        IN="$1"
        OUT="$2"
        TMP="${OUT}.tmp"
        if [ -f "$IN" ] && awk '
BEGIN { FS="=" }
/^[[:space:]]*#/ || /^[[:space:]]*$/ { next }
{
    k = $1
    v = substr($0, length(k) + 2)
    if (!(k in seen)) { order[++n] = k; seen[k] = 1 }
    val[k] = v
}
function setk(k, v) {
    if (!(k in seen)) { order[++n] = k; seen[k] = 1 }
    val[k] = v
}
function delk(k) { delete val[k]; delete seen[k] }
END {
    km = ("wpa_key_mgmt" in val) ? val["wpa_key_mgmt"] : ""
    has_sae = (index(" " km " ", " SAE ") > 0)
    has_psk = (index(" " km " ", " WPA-PSK ") > 0)
    if (has_sae) {
        setk("sae_require_mfp", "1")
        setk("sae_pwe", "2")
    } else if (has_psk && ("wpa_passphrase" in val) && length(val["wpa_passphrase"]) == 64 && val["wpa_passphrase"] ~ /^[0-9A-Fa-f]+$/) {
        setk("wpa_psk", val["wpa_passphrase"])
        delk("wpa_passphrase")
    }
    if (("wpa" in val) && val["wpa"] == "2") {
        setk("rsn_pairwise", "CCMP")
        setk("wpa_group_rekey", "3600")
    }
    if (("channel" in val) && val["channel"] == "0") {
        setk("acs_num_scans", "1")
        if (("hw_mode" in val) && val["hw_mode"] == "a") {
            setk("acs_exclude_dfs", "1")
        }
    }
    if (("hw_mode" in val) && val["hw_mode"] == "a") {
        if ("vht_capab" in val) setk("vht_capab", "[SHORT-GI-80]")
        if (("channel" in val) && val["channel"] == "165") {
            setk("ht_capab", "[SHORT-GI-20]")
            setk("vht_oper_chwidth", "0")
            setk("he_oper_chwidth", "0")
            setk("vht_oper_centr_freq_seg0_idx", "0")
            setk("he_oper_centr_freq_seg0_idx", "0")
        }
    }
    setk("disassoc_low_ack", "0")
    setk("ap_max_inactivity", "600")
    setk("max_num_sta", "16")
    for (i = 1; i <= n; i++) {
        k = order[i]
        if (k in seen) print k "=" val[k]
    }
}
' "$IN" > "$TMP" && [ -s "$TMP" ] && chmod 600 "$TMP" && mv -f "$TMP" "$OUT"; then
            exit 0
        fi
        rm -f "$TMP"
        exit 1
    )
}

gr4_collect_pids() {
    _cp_name="$1"
    _cp_file="$2"
    _cp_out=""
    _cp_raw="$(cat "$_cp_file" 2>/dev/null || true) $(pidof "$_cp_name" 2>/dev/null || true)"
    for _cp_p in $_cp_raw; do
        case "$_cp_p" in
            ''|*[!0-9]*) continue ;;
        esac
        case " $_cp_out " in
            *" $_cp_p "*) ;;
            *) _cp_out="${_cp_out:+$_cp_out }$_cp_p" ;;
        esac
    done
    printf '%s' "$_cp_out"
}

gr4_alive_pids() {
    _ap_out=""
    for _ap_p in $1; do
        if kill -0 "$_ap_p" 2>/dev/null; then
            _ap_out="${_ap_out:+$_ap_out }$_ap_p"
        fi
    done
    printf '%s' "$_ap_out"
}

gr4_stop_daemon() {
    _sd_name="$1"
    _sd_file="$2"
    _sd_max="$3"
    _sd_us="$4"
    _sd_cli="$5"
    _sd_pids=$(gr4_collect_pids "$_sd_name" "$_sd_file")
    _sd_alive=""
    if [ -n "$_sd_pids" ]; then
        _sd_alive=$(gr4_alive_pids "$_sd_pids")
    fi
    if [ -n "$_sd_alive" ]; then
        kill -TERM $_sd_alive 2>/dev/null || true
    fi
    if [ -n "$_sd_alive" ] || { [ "$_sd_cli" = "1" ] && [ -e /var/run/hostapd/uap0 ]; }; then
        _sd_i=0
        while :; do
            _sd_alive=$(gr4_alive_pids "$_sd_pids")
            _sd_cli_up=0
            if [ "$_sd_cli" = "1" ] && hostapd_cli -i uap0 status >/dev/null 2>&1; then
                _sd_cli_up=1
            fi
            if [ -z "$_sd_alive" ] && [ "$_sd_cli_up" = "0" ]; then
                break
            fi
            if [ "$_sd_i" -ge "$_sd_max" ] || gr4_deadline_expired; then
                break
            fi
            usleep "$_sd_us"
            _sd_i=$((_sd_i + 1))
        done
        _sd_alive=$(gr4_alive_pids "$_sd_pids")
        if [ -n "$_sd_alive" ]; then
            kill -KILL $_sd_alive 2>/dev/null || true
        fi
    fi
    rm -f "$_sd_file"
}

gr4_stop_ap_daemons() {
    gr4_stop_daemon udhcpd /var/run/udhcpd.pid 10 50000 0
    gr4_stop_daemon hostapd /var/run/hostapd.pid 30 100000 1
    rm -f /var/run/hostapd/uap0
}

gr4_wlan_teardown() {
    gr4_stop_ap_daemons
    ip -4 addr flush dev uap0 >/dev/null 2>&1 || true
    ifconfig uap0 down >/dev/null 2>&1 || true
}

gr4_wait_uap0() {
    _wu_max="$1"
    _wu_i=0
    while [ ! -e /sys/class/net/uap0 ]; do
        if [ "$_wu_i" -ge "$_wu_max" ] || gr4_deadline_expired; then
            return 1
        fi
        usleep 100000
        _wu_i=$((_wu_i + 1))
    done
    return 0
}

gr4_spawn_webapid() {
    _sw_tier="$1"
    _sw_log="$2"
    [ -n "$_sw_log" ] || _sw_log=info
    WF_WEBAPID=/usr/bin/webapid
    WF_PRELOAD=""
    if [ "$_sw_tier" -ge 1 ]; then
        if [ "$_sw_tier" -ge 2 ] && [ -x /usr/lib/gr4-wifi/webapid ]; then
            WF_WEBAPID=/usr/lib/gr4-wifi/webapid
        fi
        if [ -r /usr/lib/gr4-wifi/libgr4_wifi_sock.so ]; then
            WF_PRELOAD=/usr/lib/gr4-wifi/libgr4_wifi_sock.so
        fi
    fi
    if [ -n "$WF_PRELOAD" ]; then
        WEBAPID_LOG_LEVEL="$_sw_log" /usr/bin/run_app /bin/busybox env LD_PRELOAD="$WF_PRELOAD" "$WF_WEBAPID" </dev/null >/dev/null 2>&1 &
    else
        WEBAPID_LOG_LEVEL="$_sw_log" /usr/bin/run_app "$WF_WEBAPID" </dev/null >/dev/null 2>&1 &
    fi
}

gr4_start_wlan() {
    MODE="${1:-}"
    if [ "$MODE" = "sta" ]; then
        echo "Not support station mode yet"
        return 1
    fi
    WF_TIER=$(gr4_read_tier)
    if [ "$WF_TIER" -lt 1 ]; then
        return 1
    fi
    if [ "$WF_TIER" -ge 2 ]; then
        _budget_cs=1400
        _uap_tries=30
        _hap_tries=75
    else
        _budget_cs=900
        _uap_tries=15
        _hap_tries=50
    fi
    _start_cs=$(gr4_now_cs)
    if [ "$_start_cs" -gt 0 ]; then
        DEADLINE_CS=$((_start_cs + _budget_cs))
    else
        DEADLINE_CS=0
    fi

    _lock_tmo=$(gr4_cap_cs 600)
    if ! gr4_wlan_lock "$_lock_tmo"; then
        echo "failed to acquire wlan lock"
        return 1
    fi
    GR4_WLAN_LX_OWNED=1
    trap 'gr4_wlan_cleanup_lx' EXIT
    trap 'gr4_wlan_cleanup_lx; exit 130' INT
    trap 'gr4_wlan_cleanup_lx; exit 143' TERM
    devmem2 0x50ac1050 w 0x1 >/dev/null 2>&1 || true

    if [ -f /tmp/gr4_iw612_lazy ] && [ -x /usr/bin/gr4_load_iw612.sh ]; then
        GR4_WLAN_LOCKED=1 /usr/bin/gr4_load_iw612.sh --rebind || return 1
    fi

    if ! gr4_wait_uap0 "$_uap_tries"; then
        echo "uap0 not ready"
        return 1
    fi

    gr4_stop_ap_daemons

    CONF=/tmp/hostapd.wifi.conf
    if ! gr4_sanitize_hostapd /tmp/hostapd.conf "$CONF"; then
        CONF=/tmp/hostapd.conf
    fi

    if ! start-stop-daemon -x /usr/sbin/hostapd -p /var/run/hostapd.pid -b -m -S -- "$CONF"; then
        gr4_wlan_teardown
        echo "failed to start hostapd"
        return 1
    fi

    _ap_started=0
    _hi=0
    while :; do
        HPID=$(cat /var/run/hostapd.pid 2>/dev/null || true)
        case "$HPID" in
            ''|*[!0-9]*) ;;
            *)
                if ! kill -0 "$HPID" 2>/dev/null; then
                    break
                fi
                ;;
        esac
        if hostapd_cli -i uap0 status 2>/dev/null | grep -q '^state=ENABLED$'; then
            _ap_started=1
            break
        fi
        if [ "$_hi" -ge "$_hap_tries" ] || gr4_deadline_expired; then
            break
        fi
        usleep 100000
        _hi=$((_hi + 1))
    done
    if [ "$_ap_started" != "1" ]; then
        gr4_wlan_teardown
        echo "wlan ap mode start timeout"
        return 1
    fi

    if [ ! -f /tmp/udhcpd.wifi.conf ]; then
        gr4_write_udhcpd_conf
    else
        touch /tmp/udhcpd.leases
    fi
    ip -4 addr flush dev uap0 >/dev/null 2>&1 || true
    if ! ifconfig uap0 192.168.0.1 netmask 255.255.255.0 up; then
        gr4_wlan_teardown
        echo "failed to configure uap0"
        return 1
    fi
    if ! start-stop-daemon -x /usr/sbin/udhcpd -p /var/run/udhcpd.pid -S -- -S -a 0 /tmp/udhcpd.wifi.conf; then
        gr4_wlan_teardown
        echo "failed to start udhcpd"
        return 1
    fi

    if [ -f /tmp/gr4_webapid_lazy ] && [ -z "$(pidof webapid 2>/dev/null || true)" ]; then
        _wlog=$(cat /tmp/gr4_webapid_lazy 2>/dev/null || true)
        [ -n "$_wlog" ] || _wlog=info
        if [ -f /tmp/mounted ]; then
            gr4_spawn_webapid "$WF_TIER" "$_wlog"
            _wi=0
            _wready=0
            while :; do
                if awk '$2 ~ /:0050$/ && $4 == "0A" { f=1; exit } END { exit !f }' /proc/net/tcp 2>/dev/null; then
                    _wready=1
                    break
                fi
                if [ "$_wi" -ge 20 ] || gr4_deadline_expired; then
                    break
                fi
                usleep 100000
                _wi=$((_wi + 1))
            done
            if [ "$_wready" != "1" ]; then
                echo "warning: webapid :0050 not listening yet" >&2
            fi
        else
            (
                trap - EXIT INT TERM
                until [ -f /tmp/mounted ]; do
                    [ -f /var/run/hostapd.pid ] || exit 0
                    usleep 100000
                done
                if [ -f /var/run/hostapd.pid ]; then
                    /usr/bin/gr4_wifi_lib.sh ensure_lazy_webapid || true
                fi
            ) </dev/null >/dev/null 2>&1 &
        fi
    fi
    return 0
}

gr4_stop_wlan() {
    MODE="${1:-}"
    if [ "$MODE" = "sta" ]; then
        echo "Not support station mode yet"
        return 1
    fi
    if ! gr4_wlan_lock 600; then
        echo "failed to acquire wlan lock"
        return 1
    fi
    GR4_WLAN_LX_OWNED=1
    trap 'gr4_wlan_cleanup_lx' EXIT
    trap 'gr4_wlan_cleanup_lx; exit 130' INT
    trap 'gr4_wlan_cleanup_lx; exit 143' TERM

    gr4_wlan_teardown

    if [ -f /tmp/gr4_webapid_lazy ]; then
        WP=$(pidof webapid 2>/dev/null || true)
        if [ -n "$WP" ]; then
            kill -TERM $WP 2>/dev/null || true
            _si=0
            while :; do
                _walive=$(gr4_alive_pids "$WP")
                if [ -z "$_walive" ] || [ "$_si" -ge 10 ]; then
                    break
                fi
                usleep 50000
                _si=$((_si + 1))
            done
            _walive=$(gr4_alive_pids "$WP")
            if [ -n "$_walive" ]; then
                kill -USR1 $_walive 2>/dev/null || true
            fi
        fi
        rm -f /tmp/webapid_camev.sock
    fi
    return 0
}

gr4_ensure_lazy_webapid() {
    _et=$(gr4_read_tier)
    [ "$_et" -ge 1 ] || return 0
    [ -f /tmp/gr4_webapid_lazy ] || return 0
    gr4_wlan_lock 1500 || return 1
    trap 'gr4_wlan_unlock' EXIT
    trap 'gr4_wlan_unlock; exit 130' INT
    trap 'gr4_wlan_unlock; exit 143' TERM
    hp=$(cat /var/run/hostapd.pid 2>/dev/null || true)
    case "$hp" in
        ''|*[!0-9]*) return 0 ;;
    esac
    if [ -n "$hp" ] && kill -0 "$hp" 2>/dev/null && [ -z "$(pidof webapid 2>/dev/null || true)" ]; then
        _elog=$(cat /tmp/gr4_webapid_lazy 2>/dev/null || true)
        [ -n "$_elog" ] || _elog=info
        gr4_spawn_webapid "$_et" "$_elog"
    fi
    return 0
}

gr4_ble_prep() {
    _reload="${1:-0}"
    _has_lazy=0
    if [ -f /tmp/gr4_iw612_lazy ] && [ -x /usr/bin/gr4_load_iw612.sh ]; then
        _has_lazy=1
    fi
    if [ "$_reload" = "0" ] && [ "$_has_lazy" = "0" ]; then
        return 0
    fi
    gr4_wlan_lock 600 || return 1
    trap 'gr4_wlan_unlock' EXIT
    trap 'gr4_wlan_unlock; exit 130' INT
    trap 'gr4_wlan_unlock; exit 143' TERM
    if [ "$_reload" != "0" ]; then
        printf '%s' 1b000000.mmc > /sys/bus/platform/drivers/sdhci-milbeaut/unbind
        printf '%s' 1b000000.mmc > /sys/bus/platform/drivers/sdhci-milbeaut/bind
        if lsmod 2>/dev/null | grep -q '^moal '; then
            gr4_wait_uap0 50 || true
        else
            usleep 2000000
        fi
    fi
    if [ "$_has_lazy" = "1" ]; then
        if [ "$_reload" = "0" ]; then
            GR4_WLAN_LOCKED=1 /usr/bin/gr4_load_iw612.sh --rebind || return 1
        else
            GR4_WLAN_LOCKED=1 /usr/bin/gr4_load_iw612.sh || return 1
        fi
        if lsmod 2>/dev/null | grep -q '^moal '; then
            gr4_wait_uap0 50 || true
        fi
    fi
    return 0
}

gr4_ble_wait_hciattach() {
    _bi=0
    while [ -n "$(pidof hciattach 2>/dev/null || true)" ] && [ "$_bi" -lt 20 ]; do
        usleep 25000
        _bi=$((_bi + 1))
    done
    return 0
}

gr4_run_load_iw612() {
    _markers=0
    for _la in "$@"; do
        if [ "$_la" = "--markers-only" ]; then
            _markers=1
        fi
    done
    gr4_wlan_lock 600 || return 1
    trap 'gr4_wlan_unlock' EXIT
    trap 'gr4_wlan_unlock; exit 130' INT
    trap 'gr4_wlan_unlock; exit 143' TERM
    GR4_WLAN_LOCKED=1 /usr/bin/gr4_load_iw612.sh "$@" || return $?
    if [ "$_markers" = "0" ] && lsmod 2>/dev/null | grep -q '^moal '; then
        gr4_wait_uap0 50 || true
    fi
    return 0
}

case "${1:-}" in
    tier) gr4_wifi_tier ;;
    init) gr4_wifi_init ;;
    sanitize_hostapd)
        [ $# -eq 3 ] || exit 2
        gr4_sanitize_hostapd "$2" "$3"
        ;;
    start_wlan) gr4_start_wlan "${2:-}" ;;
    stop_wlan) gr4_stop_wlan "${2:-}" ;;
    ensure_lazy_webapid) gr4_ensure_lazy_webapid ;;
    ble_prep) gr4_ble_prep "${2:-0}" ;;
    ble_wait_hciattach) gr4_ble_wait_hciattach ;;
    run_load_iw612)
        shift
        gr4_run_load_iw612 "$@"
        ;;
    *)
        echo "usage: gr4_wifi_lib.sh <tier|init|sanitize_hostapd|start_wlan|stop_wlan|ensure_lazy_webapid|ble_prep|ble_wait_hciattach|run_load_iw612>" >&2
        exit 2
        ;;
esac
"##;

/// Clean-room ARM32 Wi-Fi cave binary assembled from
/// `fw/hooks/ricoh-gr-iv/wifi/gr4_wifi_cave.S` and linked at `0x5446_0000`.
/// Pinned by exact byte length and SHA-256 in `scripts/check_clean.py`.
#[rustfmt::skip]
pub const GR4_WIFI_CAVE_BYTES: [u8; 676] = [
    0x21, 0x23, 0xa0, 0xe3, 0x00, 0x00, 0x00, 0xea, 0x23, 0x23, 0xa0, 0xe3, 0xf4, 0x34, 0x08, 0xe3,
    0x05, 0x35, 0x45, 0xe3, 0x04, 0xc0, 0x93, 0xe5, 0x02, 0xc0, 0x0c, 0xe0, 0x02, 0x00, 0x5c, 0xe1,
    0x12, 0x00, 0x00, 0x1a, 0x08, 0xc0, 0x93, 0xe5, 0x02, 0x00, 0x1c, 0xe1, 0x0f, 0x00, 0x00, 0x1a,
    0x00, 0xc0, 0x93, 0xe5, 0x31, 0x24, 0x03, 0xe3, 0x52, 0x27, 0x44, 0xe3, 0x02, 0x00, 0x5c, 0xe1,
    0x0a, 0x00, 0x00, 0x1a, 0x5b, 0xf0, 0x7f, 0xf5, 0x40, 0x30, 0x01, 0xe3, 0xac, 0x30, 0x45, 0xe3,
    0x00, 0xc0, 0x93, 0xe5, 0x47, 0x24, 0x03, 0xe3, 0x57, 0x26, 0x44, 0xe3, 0x02, 0x00, 0x5c, 0xe1,
    0x02, 0x00, 0x00, 0x1a, 0x5b, 0xf0, 0x7f, 0xf5, 0x04, 0xc0, 0x93, 0xe5, 0x1e, 0xff, 0x2f, 0xe1,
    0x00, 0xc0, 0xa0, 0xe3, 0x1e, 0xff, 0x2f, 0xe1, 0xe0, 0x12, 0x02, 0xe3, 0x0a, 0x15, 0x45, 0xe3,
    0x00, 0x20, 0x91, 0xe5, 0x01, 0x00, 0x12, 0xe3, 0x00, 0x00, 0xa0, 0x03, 0x01, 0x00, 0x00, 0x0a,
    0x5b, 0xf0, 0x7f, 0xf5, 0x09, 0x00, 0xd1, 0xe5, 0x02, 0x00, 0x50, 0xe3, 0x0a, 0x00, 0x00, 0x0a,
    0x01, 0x00, 0x50, 0xe3, 0x0c, 0x00, 0x00, 0x0a, 0x10, 0x10, 0x93, 0xe5, 0x01, 0x00, 0x11, 0xe3,
    0x09, 0x00, 0x00, 0x1a, 0x14, 0x10, 0x93, 0xe5, 0x00, 0x00, 0x51, 0xe3, 0x00, 0x10, 0xa0, 0x13,
    0x14, 0x10, 0x83, 0x15, 0x00, 0x00, 0xa0, 0xe3, 0x1e, 0xff, 0x2f, 0xe1, 0x02, 0x18, 0xa0, 0xe3,
    0x14, 0x10, 0x83, 0xe5, 0x00, 0x00, 0xa0, 0xe3, 0x1e, 0xff, 0x2f, 0xe1, 0x14, 0x10, 0x93, 0xe5,
    0x71, 0x20, 0xff, 0xe6, 0x51, 0xc8, 0xe7, 0xe7, 0x01, 0x00, 0x5c, 0xe3, 0x11, 0x00, 0x00, 0x0a,
    0x02, 0x00, 0x5c, 0xe3, 0x07, 0x00, 0x00, 0x0a, 0x08, 0x20, 0x93, 0xe5, 0x00, 0x00, 0x52, 0xe3,
    0x3c, 0x20, 0xa0, 0x03, 0x0a, 0x00, 0x52, 0xe3, 0x0a, 0x20, 0xa0, 0x33, 0xb4, 0x00, 0x52, 0xe3,
    0xb4, 0x20, 0xa0, 0x83, 0x0b, 0x00, 0x00, 0xea, 0x0c, 0x20, 0x93, 0xe5, 0x00, 0x00, 0x52, 0xe3,
    0x1e, 0x20, 0xa0, 0x03, 0x05, 0x00, 0x52, 0xe3, 0x05, 0x20, 0xa0, 0x33, 0x78, 0x00, 0x52, 0xe3,
    0x78, 0x20, 0xa0, 0x83, 0x03, 0x00, 0x00, 0xea, 0x00, 0x00, 0x52, 0xe3, 0x00, 0x00, 0xa0, 0x03,
    0x1e, 0xff, 0x2f, 0x01, 0x01, 0x20, 0x42, 0xe2, 0x01, 0x18, 0x82, 0xe3, 0x14, 0x10, 0x83, 0xe5,
    0x00, 0x00, 0x52, 0xe3, 0x00, 0x00, 0xa0, 0x03, 0x1e, 0xff, 0x2f, 0x01, 0x18, 0x10, 0x93, 0xe5,
    0x01, 0x10, 0x81, 0xe2, 0x18, 0x10, 0x83, 0xe5, 0x01, 0x00, 0xa0, 0xe3, 0x1e, 0xff, 0x2f, 0xe1,
    0x10, 0x40, 0x2d, 0xe9, 0x00, 0x40, 0xa0, 0xe1, 0xa0, 0xff, 0xff, 0xeb, 0x01, 0x00, 0x1c, 0xe3,
    0x04, 0x00, 0x00, 0x0a, 0xbb, 0xff, 0xff, 0xeb, 0x00, 0x00, 0x50, 0xe3, 0x01, 0x00, 0x00, 0x0a,
    0x00, 0x00, 0xa0, 0xe3, 0x10, 0x80, 0xbd, 0xe8, 0x04, 0x00, 0xa0, 0xe1, 0x10, 0x40, 0xbd, 0xe8,
    0x4e, 0x01, 0xb8, 0xea, 0x70, 0x40, 0x2d, 0xe9, 0x00, 0x40, 0xa0, 0xe1, 0x93, 0xff, 0xff, 0xeb,
    0x03, 0x00, 0x1c, 0xe3, 0x21, 0x00, 0x00, 0x0a, 0x0c, 0x50, 0xa0, 0xe1, 0x04, 0x00, 0xa0, 0xe1,
    0x76, 0x01, 0xb8, 0xeb, 0x00, 0x60, 0xa0, 0xe1, 0x22, 0xc2, 0xcb, 0xeb, 0x04, 0x00, 0x90, 0xe5,
    0xc7, 0x70, 0xcc, 0xeb, 0x02, 0x00, 0x40, 0xe2, 0x01, 0x00, 0x50, 0xe3, 0x15, 0x00, 0x00, 0x8a,
    0x40, 0x30, 0x01, 0xe3, 0xac, 0x30, 0x45, 0xe3, 0x01, 0x00, 0x15, 0xe3, 0x06, 0x00, 0x00, 0x0a,
    0x02, 0x18, 0xa0, 0xe3, 0x14, 0x10, 0x83, 0xe5, 0x00, 0x00, 0x56, 0xe3, 0x02, 0x00, 0x00, 0x1a,
    0x20, 0x00, 0x84, 0xe2, 0x3f, 0xa6, 0xd2, 0xeb, 0x0a, 0x00, 0x00, 0xea, 0x02, 0x00, 0x15, 0xe3,
    0x08, 0x00, 0x00, 0x0a, 0x00, 0x00, 0x56, 0xe3, 0x06, 0x00, 0x00, 0x0a, 0x18, 0x10, 0x93, 0xe5,
    0x01, 0x10, 0x81, 0xe2, 0x18, 0x10, 0x83, 0xe5, 0x20, 0x00, 0x84, 0xe2, 0x35, 0xa6, 0xd2, 0xeb,
    0x00, 0x00, 0xa0, 0xe3, 0x70, 0x80, 0xbd, 0xe8, 0x06, 0x00, 0xa0, 0xe1, 0x70, 0x80, 0xbd, 0xe8,
    0x04, 0x00, 0xa0, 0xe1, 0x70, 0x40, 0xbd, 0xe8, 0x54, 0x01, 0xb8, 0xea, 0x10, 0x40, 0x2d, 0xe9,
    0x00, 0x40, 0xa0, 0xe1, 0x69, 0xff, 0xff, 0xeb, 0x01, 0x00, 0x1c, 0xe3, 0x04, 0x00, 0x00, 0x0a,
    0x84, 0xff, 0xff, 0xeb, 0x00, 0x00, 0x50, 0xe3, 0x01, 0x00, 0x00, 0x0a, 0x00, 0x00, 0xa0, 0xe3,
    0x10, 0x80, 0xbd, 0xe8, 0x04, 0x00, 0xa0, 0xe1, 0x10, 0x40, 0xbd, 0xe8, 0x65, 0x01, 0xb8, 0xea,
    0x1c, 0x40, 0x2d, 0xe9, 0x5f, 0xff, 0xff, 0xeb, 0x1c, 0x40, 0xbd, 0xe8, 0x04, 0x00, 0x1c, 0xe3,
    0x02, 0x00, 0x00, 0x0a, 0x10, 0xc7, 0x02, 0xe3, 0x0c, 0x00, 0x53, 0xe1, 0x98, 0x3a, 0x03, 0x03,
    0xa4, 0x8e, 0xd2, 0xea,
];

/// Clean-room freestanding ARMv7-A EABI5 soft-float `LD_PRELOAD` socket-tuning
/// shim compiled from `fw/hooks/ricoh-gr-iv/wifi/libgr4_wifi_sock.c`.
/// Pinned by exact byte length and SHA-256 in `scripts/check_clean.py`.
#[rustfmt::skip]
pub const LIBGR4_WIFI_SOCK_BYTES: [u8; 3372] = [
    0x7f, 0x45, 0x4c, 0x46, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x03, 0x00, 0x28, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x34, 0x00, 0x00, 0x00,
    0xe4, 0x09, 0x00, 0x00, 0x00, 0x02, 0x00, 0x05, 0x34, 0x00, 0x20, 0x00, 0x09, 0x00, 0x28, 0x00,
    0x15, 0x00, 0x13, 0x00, 0x06, 0x00, 0x00, 0x00, 0x34, 0x00, 0x00, 0x00, 0x34, 0x00, 0x00, 0x00,
    0x34, 0x00, 0x00, 0x00, 0x20, 0x01, 0x00, 0x00, 0x20, 0x01, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
    0x04, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x03, 0x03, 0x00, 0x00, 0x03, 0x03, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
    0x00, 0x10, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x04, 0x03, 0x00, 0x00, 0x04, 0x13, 0x00, 0x00,
    0x04, 0x13, 0x00, 0x00, 0x2c, 0x02, 0x00, 0x00, 0x2c, 0x02, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00,
    0x00, 0x10, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x30, 0x05, 0x00, 0x00, 0x30, 0x25, 0x00, 0x00,
    0x30, 0x25, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0xd0, 0x0a, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00,
    0x00, 0x10, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0xb0, 0x05, 0x00, 0x00, 0xb0, 0x35, 0x00, 0x00,
    0xb0, 0x35, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x28, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00,
    0x00, 0x10, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x30, 0x05, 0x00, 0x00, 0x30, 0x25, 0x00, 0x00,
    0x30, 0x25, 0x00, 0x00, 0x78, 0x00, 0x00, 0x00, 0x78, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00,
    0x04, 0x00, 0x00, 0x00, 0x52, 0xe5, 0x74, 0x64, 0x30, 0x05, 0x00, 0x00, 0x30, 0x25, 0x00, 0x00,
    0x30, 0x25, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0xd0, 0x0a, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x51, 0xe5, 0x74, 0x64, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x70, 0xac, 0x02, 0x00, 0x00, 0xac, 0x02, 0x00, 0x00,
    0xac, 0x02, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
    0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x10, 0x00, 0x00, 0x00, 0x0e, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x10, 0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x10, 0x00, 0x00, 0x00, 0x2b, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x10, 0x00, 0x00, 0x00, 0x36, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x10, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x05, 0x13, 0x00, 0x00, 0x6c, 0x00, 0x00, 0x00,
    0x12, 0x00, 0x09, 0x00, 0x41, 0x00, 0x00, 0x00, 0x45, 0x14, 0x00, 0x00, 0x74, 0x00, 0x00, 0x00,
    0x12, 0x00, 0x09, 0x00, 0x01, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x1a, 0x00, 0x00, 0x00, 0x80, 0x02, 0x20, 0x10, 0x06, 0x00, 0x00, 0x00, 0xb4, 0xe9, 0x5a, 0xf1,
    0x89, 0x20, 0xb8, 0x1c, 0x08, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x07, 0x00, 0x00, 0x00,
    0x03, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x04, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0x00, 0x61, 0x63, 0x63,
    0x65, 0x70, 0x74, 0x00, 0x64, 0x6c, 0x73, 0x79, 0x6d, 0x00, 0x5f, 0x5f, 0x65, 0x72, 0x72, 0x6e,
    0x6f, 0x5f, 0x6c, 0x6f, 0x63, 0x61, 0x74, 0x69, 0x6f, 0x6e, 0x00, 0x67, 0x65, 0x74, 0x73, 0x6f,
    0x63, 0x6b, 0x6e, 0x61, 0x6d, 0x65, 0x00, 0x67, 0x65, 0x74, 0x73, 0x6f, 0x63, 0x6b, 0x6f, 0x70,
    0x74, 0x00, 0x73, 0x65, 0x74, 0x73, 0x6f, 0x63, 0x6b, 0x6f, 0x70, 0x74, 0x00, 0x61, 0x63, 0x63,
    0x65, 0x70, 0x74, 0x34, 0x00, 0x6c, 0x69, 0x62, 0x67, 0x72, 0x34, 0x5f, 0x77, 0x69, 0x66, 0x69,
    0x5f, 0x73, 0x6f, 0x63, 0x6b, 0x2e, 0x73, 0x6f, 0x00, 0x00, 0x00, 0x00, 0xa8, 0x25, 0x00, 0x00,
    0x15, 0x06, 0x00, 0x00, 0xac, 0x25, 0x00, 0x00, 0x15, 0x07, 0x00, 0x00, 0x58, 0x10, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0xbc, 0x10, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x88, 0x11, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0xf4, 0x11, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0xbc, 0x35, 0x00, 0x00,
    0x16, 0x01, 0x00, 0x00, 0xc0, 0x35, 0x00, 0x00, 0x16, 0x02, 0x00, 0x00, 0xc4, 0x35, 0x00, 0x00,
    0x16, 0x03, 0x00, 0x00, 0xc8, 0x35, 0x00, 0x00, 0x16, 0x04, 0x00, 0x00, 0xcc, 0x35, 0x00, 0x00,
    0x16, 0x05, 0x00, 0x00, 0x61, 0x63, 0x63, 0x65, 0x70, 0x74, 0x34, 0x00, 0x61, 0x63, 0x63, 0x65,
    0x70, 0x74, 0x00, 0x00, 0xf0, 0xb5, 0x81, 0xb0, 0x16, 0x4f, 0x14, 0x46, 0x0d, 0x46, 0x06, 0x46,
    0x7f, 0x44, 0x3b, 0x68, 0xbf, 0xf3, 0x5b, 0x8f, 0x7b, 0xb9, 0x13, 0x49, 0x4f, 0xf0, 0xff, 0x30,
    0x79, 0x44, 0x00, 0xf0, 0xde, 0xe8, 0x98, 0xb1, 0x03, 0x46, 0x10, 0x48, 0x78, 0x44, 0x00, 0x68,
    0x83, 0x42, 0x0d, 0xd0, 0xbf, 0xf3, 0x5b, 0x8f, 0x3b, 0x60, 0x30, 0x46, 0x29, 0x46, 0x22, 0x46,
    0x98, 0x47, 0x04, 0x46, 0x00, 0x28, 0x09, 0xd4, 0x20, 0x46, 0x00, 0xf0, 0x11, 0xf8, 0x05, 0xe0,
    0x00, 0xf0, 0xce, 0xe8, 0x26, 0x21, 0x4f, 0xf0, 0xff, 0x34, 0x01, 0x60, 0x20, 0x46, 0x01, 0xb0,
    0xf0, 0xbd, 0x00, 0xbf, 0xbc, 0x22, 0x00, 0x00, 0xd8, 0xef, 0xff, 0xff, 0x78, 0x12, 0x00, 0x00,
    0xf0, 0xb5, 0xa5, 0xb0, 0x04, 0x46, 0x00, 0xf0, 0xbc, 0xe8, 0x05, 0x68, 0x00, 0x20, 0xad, 0xf8,
    0x10, 0x00, 0x80, 0x20, 0x04, 0xa9, 0x03, 0xaa, 0x03, 0x90, 0x20, 0x46, 0x00, 0xf0, 0xb8, 0xe8,
    0x00, 0x28, 0x52, 0xd1, 0x03, 0x98, 0x02, 0x28, 0x4f, 0xd3, 0xbd, 0xf8, 0x10, 0x00, 0x20, 0xf0,
    0x08, 0x00, 0x02, 0x28, 0x49, 0xd1, 0x00, 0x20, 0x02, 0xab, 0x02, 0x90, 0x04, 0x20, 0x01, 0x90,
    0x01, 0xa8, 0x00, 0x90, 0x20, 0x46, 0x01, 0x21, 0x03, 0x22, 0x00, 0xf0, 0xaa, 0xe8, 0xe0, 0xbb,
    0x01, 0x98, 0x04, 0x28, 0x04, 0xbf, 0x02, 0x98, 0x01, 0x28, 0x36, 0xd1, 0x24, 0xab, 0x01, 0x27,
    0x04, 0x26, 0x20, 0x46, 0x06, 0x21, 0x01, 0x22, 0x24, 0x97, 0x00, 0x96, 0x00, 0xf0, 0xa0, 0xe8,
    0x24, 0xab, 0x20, 0x46, 0x01, 0x21, 0x09, 0x22, 0x24, 0x97, 0x00, 0x96, 0x00, 0xf0, 0x98, 0xe8,
    0x0a, 0x20, 0x24, 0xab, 0x24, 0x90, 0x20, 0x46, 0x06, 0x21, 0x04, 0x22, 0x00, 0x96, 0x00, 0xf0,
    0x90, 0xe8, 0x03, 0x20, 0x24, 0xab, 0x24, 0x90, 0x20, 0x46, 0x06, 0x21, 0x05, 0x22, 0x00, 0x96,
    0x05, 0x27, 0x00, 0xf0, 0x86, 0xe8, 0x24, 0xab, 0x20, 0x46, 0x06, 0x21, 0x06, 0x22, 0x24, 0x97,
    0x00, 0x96, 0x00, 0xf0, 0x7e, 0xe8, 0x46, 0xf2, 0xa8, 0x10, 0x24, 0xab, 0x24, 0x90, 0x20, 0x46,
    0x06, 0x21, 0x12, 0x22, 0x00, 0x96, 0x00, 0xf0, 0x74, 0xe8, 0x00, 0xf0, 0x5a, 0xe8, 0x05, 0x60,
    0x25, 0xb0, 0xf0, 0xbd, 0x2d, 0xe9, 0xf0, 0x43, 0x81, 0xb0, 0x18, 0x4d, 0x98, 0x46, 0x91, 0x46,
    0x0e, 0x46, 0x7d, 0x44, 0x07, 0x46, 0x2c, 0x68, 0xbf, 0xf3, 0x5b, 0x8f, 0x7c, 0xb9, 0x14, 0x49,
    0x4f, 0xf0, 0xff, 0x30, 0x79, 0x44, 0x00, 0xf0, 0x3c, 0xe8, 0xa0, 0xb1, 0x04, 0x46, 0x11, 0x48,
    0x78, 0x44, 0x00, 0x68, 0x84, 0x42, 0x0e, 0xd0, 0xbf, 0xf3, 0x5b, 0x8f, 0x2c, 0x60, 0x38, 0x46,
    0x31, 0x46, 0x4a, 0x46, 0x43, 0x46, 0xa0, 0x47, 0x04, 0x46, 0x00, 0x28, 0x09, 0xd4, 0x20, 0x46,
    0xff, 0xf7, 0x6e, 0xff, 0x05, 0xe0, 0x00, 0xf0, 0x2c, 0xe8, 0x26, 0x21, 0x4f, 0xf0, 0xff, 0x34,
    0x01, 0x60, 0x20, 0x46, 0x01, 0xb0, 0xbd, 0xe8, 0xf0, 0x83, 0x00, 0xbf, 0x7e, 0x21, 0x00, 0x00,
    0x8c, 0xee, 0xff, 0xff, 0x38, 0x11, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x04, 0xe0, 0x2d, 0xe5, 0x00, 0xe6, 0x8f, 0xe2, 0x02, 0xea, 0x8e, 0xe2, 0xec, 0xf0, 0xbe, 0xe5,
    0xd4, 0xd4, 0xd4, 0xd4, 0xd4, 0xd4, 0xd4, 0xd4, 0xd4, 0xd4, 0xd4, 0xd4, 0xd4, 0xd4, 0xd4, 0xd4,
    0x00, 0xc6, 0x8f, 0xe2, 0x02, 0xca, 0x8c, 0xe2, 0xd4, 0xf0, 0xbc, 0xe5, 0xd4, 0xd4, 0xd4, 0xd4,
    0x00, 0xc6, 0x8f, 0xe2, 0x02, 0xca, 0x8c, 0xe2, 0xc8, 0xf0, 0xbc, 0xe5, 0xd4, 0xd4, 0xd4, 0xd4,
    0x00, 0xc6, 0x8f, 0xe2, 0x02, 0xca, 0x8c, 0xe2, 0xbc, 0xf0, 0xbc, 0xe5, 0xd4, 0xd4, 0xd4, 0xd4,
    0x00, 0xc6, 0x8f, 0xe2, 0x02, 0xca, 0x8c, 0xe2, 0xb0, 0xf0, 0xbc, 0xe5, 0xd4, 0xd4, 0xd4, 0xd4,
    0x00, 0xc6, 0x8f, 0xe2, 0x02, 0xca, 0x8c, 0xe2, 0xa4, 0xf0, 0xbc, 0xe5, 0xd4, 0xd4, 0xd4, 0xd4,
    0x0e, 0x00, 0x00, 0x00, 0x49, 0x00, 0x00, 0x00, 0x11, 0x00, 0x00, 0x00, 0x9c, 0x02, 0x00, 0x00,
    0x12, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x13, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00,
    0x17, 0x00, 0x00, 0x00, 0xcc, 0x02, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x28, 0x00, 0x00, 0x00,
    0x03, 0x00, 0x00, 0x00, 0xb0, 0x35, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0x11, 0x00, 0x00, 0x00,
    0x06, 0x00, 0x00, 0x00, 0x54, 0x01, 0x00, 0x00, 0x0b, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00,
    0x05, 0x00, 0x00, 0x00, 0x3c, 0x02, 0x00, 0x00, 0x0a, 0x00, 0x00, 0x00, 0x5d, 0x00, 0x00, 0x00,
    0xf5, 0xfe, 0xff, 0x6f, 0xd4, 0x01, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0xf4, 0x01, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xc0, 0x14, 0x00, 0x00,
    0xc0, 0x14, 0x00, 0x00, 0xc0, 0x14, 0x00, 0x00, 0xc0, 0x14, 0x00, 0x00, 0xc0, 0x14, 0x00, 0x00,
    0x44, 0x65, 0x62, 0x69, 0x61, 0x6e, 0x20, 0x63, 0x6c, 0x61, 0x6e, 0x67, 0x20, 0x76, 0x65, 0x72,
    0x73, 0x69, 0x6f, 0x6e, 0x20, 0x31, 0x39, 0x2e, 0x31, 0x2e, 0x37, 0x20, 0x28, 0x31, 0x30, 0x2e,
    0x31, 0x2b, 0x62, 0x75, 0x69, 0x6c, 0x64, 0x31, 0x29, 0x00, 0x00, 0x4c, 0x69, 0x6e, 0x6b, 0x65,
    0x72, 0x3a, 0x20, 0x4c, 0x4c, 0x44, 0x20, 0x32, 0x31, 0x2e, 0x31, 0x2e, 0x38, 0x20, 0x28, 0x2f,
    0x63, 0x68, 0x65, 0x63, 0x6b, 0x6f, 0x75, 0x74, 0x2f, 0x73, 0x72, 0x63, 0x2f, 0x6c, 0x6c, 0x76,
    0x6d, 0x2d, 0x70, 0x72, 0x6f, 0x6a, 0x65, 0x63, 0x74, 0x2f, 0x6c, 0x6c, 0x76, 0x6d, 0x20, 0x38,
    0x35, 0x61, 0x39, 0x30, 0x64, 0x31, 0x31, 0x39, 0x64, 0x65, 0x62, 0x32, 0x35, 0x62, 0x35, 0x31,
    0x38, 0x38, 0x36, 0x37, 0x63, 0x64, 0x33, 0x37, 0x64, 0x36, 0x32, 0x63, 0x37, 0x62, 0x39, 0x33,
    0x62, 0x35, 0x37, 0x35, 0x61, 0x36, 0x66, 0x29, 0x00, 0x41, 0x4a, 0x00, 0x00, 0x00, 0x61, 0x65,
    0x61, 0x62, 0x69, 0x00, 0x01, 0x40, 0x00, 0x00, 0x00, 0x43, 0x32, 0x2e, 0x30, 0x39, 0x00, 0x05,
    0x63, 0x6f, 0x72, 0x74, 0x65, 0x78, 0x2d, 0x61, 0x37, 0x00, 0x06, 0x0a, 0x07, 0x41, 0x08, 0x01,
    0x09, 0x02, 0x0e, 0x00, 0x0f, 0x01, 0x10, 0x01, 0x11, 0x02, 0x12, 0x04, 0x14, 0x01, 0x15, 0x00,
    0x17, 0x03, 0x18, 0x01, 0x19, 0x01, 0x1a, 0x02, 0x1e, 0x03, 0x22, 0x01, 0x26, 0x01, 0x2a, 0x01,
    0x2c, 0x02, 0x44, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x04, 0x00, 0xf1, 0xff, 0x14, 0x00, 0x00, 0x00, 0x04, 0x13, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x09, 0x00, 0x17, 0x00, 0x00, 0x00, 0x71, 0x13, 0x00, 0x00, 0xd4, 0x00, 0x00, 0x00,
    0x02, 0x00, 0x09, 0x00, 0x23, 0x00, 0x00, 0x00, 0x64, 0x13, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x09, 0x00, 0x26, 0x00, 0x00, 0x00, 0xd0, 0x35, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x0f, 0x00, 0x34, 0x00, 0x00, 0x00, 0x70, 0x13, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x09, 0x00, 0x37, 0x00, 0x00, 0x00, 0xac, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x09, 0x00, 0x3a, 0x00, 0x00, 0x00, 0xd4, 0x35, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x0f, 0x00, 0x49, 0x00, 0x00, 0x00, 0xc0, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x0a, 0x00, 0x4c, 0x00, 0x00, 0x00, 0xd0, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x0a, 0x00, 0x4f, 0x00, 0x00, 0x00, 0xe0, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x0a, 0x00, 0x52, 0x00, 0x00, 0x00, 0xec, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x0a, 0x00, 0x55, 0x00, 0x00, 0x00, 0xf0, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x0a, 0x00, 0x58, 0x00, 0x00, 0x00, 0xfc, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x0a, 0x00, 0x5b, 0x00, 0x00, 0x00, 0x00, 0x15, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x0a, 0x00, 0x5e, 0x00, 0x00, 0x00, 0x0c, 0x15, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x0a, 0x00, 0x61, 0x00, 0x00, 0x00, 0x10, 0x15, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x0a, 0x00, 0x64, 0x00, 0x00, 0x00, 0x1c, 0x15, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x0a, 0x00, 0x67, 0x00, 0x00, 0x00, 0x20, 0x15, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x0a, 0x00, 0x6a, 0x00, 0x00, 0x00, 0x2c, 0x15, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x0a, 0x00, 0xb5, 0x00, 0x00, 0x00, 0x30, 0x25, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x02, 0x0b, 0x00, 0x6d, 0x00, 0x00, 0x00, 0x05, 0x13, 0x00, 0x00, 0x6c, 0x00, 0x00, 0x00,
    0x12, 0x00, 0x09, 0x00, 0x74, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x10, 0x00, 0x00, 0x00, 0x7a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x10, 0x00, 0x00, 0x00, 0x8b, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x10, 0x00, 0x00, 0x00, 0x97, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x10, 0x00, 0x00, 0x00, 0xa2, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x10, 0x00, 0x00, 0x00, 0xad, 0x00, 0x00, 0x00, 0x45, 0x14, 0x00, 0x00, 0x74, 0x00, 0x00, 0x00,
    0x12, 0x00, 0x09, 0x00, 0x00, 0x2e, 0x64, 0x79, 0x6e, 0x73, 0x79, 0x6d, 0x00, 0x2e, 0x67, 0x6e,
    0x75, 0x2e, 0x68, 0x61, 0x73, 0x68, 0x00, 0x2e, 0x68, 0x61, 0x73, 0x68, 0x00, 0x2e, 0x64, 0x79,
    0x6e, 0x73, 0x74, 0x72, 0x00, 0x2e, 0x72, 0x65, 0x6c, 0x2e, 0x64, 0x79, 0x6e, 0x00, 0x2e, 0x41,
    0x52, 0x4d, 0x2e, 0x65, 0x78, 0x69, 0x64, 0x78, 0x00, 0x2e, 0x72, 0x65, 0x6c, 0x2e, 0x70, 0x6c,
    0x74, 0x00, 0x2e, 0x72, 0x6f, 0x64, 0x61, 0x74, 0x61, 0x00, 0x2e, 0x74, 0x65, 0x78, 0x74, 0x00,
    0x2e, 0x70, 0x6c, 0x74, 0x00, 0x2e, 0x64, 0x79, 0x6e, 0x61, 0x6d, 0x69, 0x63, 0x00, 0x2e, 0x67,
    0x6f, 0x74, 0x00, 0x2e, 0x72, 0x65, 0x6c, 0x72, 0x6f, 0x5f, 0x70, 0x61, 0x64, 0x64, 0x69, 0x6e,
    0x67, 0x00, 0x2e, 0x67, 0x6f, 0x74, 0x2e, 0x70, 0x6c, 0x74, 0x00, 0x2e, 0x62, 0x73, 0x73, 0x00,
    0x2e, 0x63, 0x6f, 0x6d, 0x6d, 0x65, 0x6e, 0x74, 0x00, 0x2e, 0x41, 0x52, 0x4d, 0x2e, 0x61, 0x74,
    0x74, 0x72, 0x69, 0x62, 0x75, 0x74, 0x65, 0x73, 0x00, 0x2e, 0x73, 0x79, 0x6d, 0x74, 0x61, 0x62,
    0x00, 0x2e, 0x73, 0x68, 0x73, 0x74, 0x72, 0x74, 0x61, 0x62, 0x00, 0x2e, 0x73, 0x74, 0x72, 0x74,
    0x61, 0x62, 0x00, 0x00, 0x6c, 0x69, 0x62, 0x67, 0x72, 0x34, 0x5f, 0x77, 0x69, 0x66, 0x69, 0x5f,
    0x73, 0x6f, 0x63, 0x6b, 0x2e, 0x63, 0x00, 0x24, 0x74, 0x00, 0x74, 0x75, 0x6e, 0x65, 0x5f, 0x74,
    0x63, 0x70, 0x5f, 0x66, 0x64, 0x00, 0x24, 0x64, 0x00, 0x67, 0x5f, 0x72, 0x65, 0x61, 0x6c, 0x5f,
    0x61, 0x63, 0x63, 0x65, 0x70, 0x74, 0x00, 0x24, 0x74, 0x00, 0x24, 0x64, 0x00, 0x67, 0x5f, 0x72,
    0x65, 0x61, 0x6c, 0x5f, 0x61, 0x63, 0x63, 0x65, 0x70, 0x74, 0x34, 0x00, 0x24, 0x61, 0x00, 0x24,
    0x64, 0x00, 0x24, 0x61, 0x00, 0x24, 0x64, 0x00, 0x24, 0x61, 0x00, 0x24, 0x64, 0x00, 0x24, 0x61,
    0x00, 0x24, 0x64, 0x00, 0x24, 0x61, 0x00, 0x24, 0x64, 0x00, 0x24, 0x61, 0x00, 0x24, 0x64, 0x00,
    0x61, 0x63, 0x63, 0x65, 0x70, 0x74, 0x00, 0x64, 0x6c, 0x73, 0x79, 0x6d, 0x00, 0x5f, 0x5f, 0x65,
    0x72, 0x72, 0x6e, 0x6f, 0x5f, 0x6c, 0x6f, 0x63, 0x61, 0x74, 0x69, 0x6f, 0x6e, 0x00, 0x67, 0x65,
    0x74, 0x73, 0x6f, 0x63, 0x6b, 0x6e, 0x61, 0x6d, 0x65, 0x00, 0x67, 0x65, 0x74, 0x73, 0x6f, 0x63,
    0x6b, 0x6f, 0x70, 0x74, 0x00, 0x73, 0x65, 0x74, 0x73, 0x6f, 0x63, 0x6b, 0x6f, 0x70, 0x74, 0x00,
    0x61, 0x63, 0x63, 0x65, 0x70, 0x74, 0x34, 0x00, 0x5f, 0x44, 0x59, 0x4e, 0x41, 0x4d, 0x49, 0x43,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x0b, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x54, 0x01, 0x00, 0x00, 0x54, 0x01, 0x00, 0x00,
    0x80, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
    0x10, 0x00, 0x00, 0x00, 0x09, 0x00, 0x00, 0x00, 0xf6, 0xff, 0xff, 0x6f, 0x02, 0x00, 0x00, 0x00,
    0xd4, 0x01, 0x00, 0x00, 0xd4, 0x01, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x13, 0x00, 0x00, 0x00,
    0x05, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0xf4, 0x01, 0x00, 0x00, 0xf4, 0x01, 0x00, 0x00,
    0x48, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
    0x04, 0x00, 0x00, 0x00, 0x19, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00,
    0x3c, 0x02, 0x00, 0x00, 0x3c, 0x02, 0x00, 0x00, 0x5d, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x21, 0x00, 0x00, 0x00,
    0x09, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x9c, 0x02, 0x00, 0x00, 0x9c, 0x02, 0x00, 0x00,
    0x10, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
    0x08, 0x00, 0x00, 0x00, 0x2a, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x70, 0x82, 0x00, 0x00, 0x00,
    0xac, 0x02, 0x00, 0x00, 0xac, 0x02, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x09, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x35, 0x00, 0x00, 0x00,
    0x09, 0x00, 0x00, 0x00, 0x42, 0x00, 0x00, 0x00, 0xcc, 0x02, 0x00, 0x00, 0xcc, 0x02, 0x00, 0x00,
    0x28, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x0e, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
    0x08, 0x00, 0x00, 0x00, 0x3e, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x32, 0x00, 0x00, 0x00,
    0xf4, 0x02, 0x00, 0x00, 0xf4, 0x02, 0x00, 0x00, 0x0f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x46, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0x04, 0x13, 0x00, 0x00, 0x04, 0x03, 0x00, 0x00,
    0xb4, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x4c, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00,
    0xc0, 0x14, 0x00, 0x00, 0xc0, 0x04, 0x00, 0x00, 0x70, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x51, 0x00, 0x00, 0x00,
    0x06, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x30, 0x25, 0x00, 0x00, 0x30, 0x05, 0x00, 0x00,
    0x78, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
    0x08, 0x00, 0x00, 0x00, 0x5a, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00,
    0xa8, 0x25, 0x00, 0x00, 0xa8, 0x05, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x5f, 0x00, 0x00, 0x00,
    0x08, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0xb0, 0x25, 0x00, 0x00, 0xb0, 0x05, 0x00, 0x00,
    0x50, 0x0a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x6e, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00,
    0xb0, 0x35, 0x00, 0x00, 0xb0, 0x05, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x77, 0x00, 0x00, 0x00,
    0x08, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0xd0, 0x35, 0x00, 0x00, 0xd0, 0x05, 0x00, 0x00,
    0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x7c, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x30, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0xd0, 0x05, 0x00, 0x00, 0x89, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x85, 0x00, 0x00, 0x00,
    0x03, 0x00, 0x00, 0x70, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x59, 0x06, 0x00, 0x00,
    0x4b, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x95, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0xa4, 0x06, 0x00, 0x00, 0xd0, 0x01, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00,
    0x16, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x9d, 0x00, 0x00, 0x00,
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x74, 0x08, 0x00, 0x00,
    0xaf, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0xa7, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x23, 0x09, 0x00, 0x00, 0xbe, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// Validates minimal ELF32 ARM EABI5 soft-float shared-object invariants on a
/// `libgr4_wifi_sock.so` image (`ET_DYN`, `EM_ARM`, `e_flags == 0x0500_0200`,
/// and `PT_GNU_STACK` present without `PF_X`).
pub fn check_wifi_sock_elf_header(bytes: &[u8]) -> bool {
    if bytes.len() < 52 {
        return false;
    }
    // ELF32, little-endian, version 1.
    if &bytes[0..7] != b"\x7fELF\x01\x01\x01" {
        return false;
    }
    let e_type = u16::from_le_bytes([bytes[16], bytes[17]]);
    let e_machine = u16::from_le_bytes([bytes[18], bytes[19]]);
    let e_phoff = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]) as usize;
    let e_flags = u32::from_le_bytes([bytes[36], bytes[37], bytes[38], bytes[39]]);
    let e_phentsize = u16::from_le_bytes([bytes[42], bytes[43]]) as usize;
    let e_phnum = u16::from_le_bytes([bytes[44], bytes[45]]) as usize;
    if e_type != 3 || e_machine != 40 || e_flags != LIBGR4_WIFI_SOCK_E_FLAGS || e_phentsize != 32 {
        return false;
    }
    let mut saw_gnu_stack = false;
    let mut i = 0usize;
    while i < e_phnum {
        let Some(off) = i
            .checked_mul(e_phentsize)
            .and_then(|d| e_phoff.checked_add(d))
        else {
            return false;
        };
        let Some(end) = off.checked_add(32) else {
            return false;
        };
        if end > bytes.len() {
            return false;
        }
        let p_type =
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
        let p_flags = u32::from_le_bytes([
            bytes[off + 24],
            bytes[off + 25],
            bytes[off + 26],
            bytes[off + 27],
        ]);
        if p_type == 0x6474_e551 {
            saw_gnu_stack = true;
            if (p_flags & 1) != 0 {
                return false;
            }
        }
        i += 1;
    }
    saw_gnu_stack
}

#[cfg(feature = "std")]
mod host {
    use super::super::ricoh_gr4_cfw_batt::{apply_elf_patch_sites, BattInitfsError};
    use super::super::ricoh_gr4_cfw_gate::{run_asm_cave_build, sha256_hex, RebuiltAsmCave};
    use super::*;
    use crate::{hooks_root_dir, CaveBuildError, CaveToolchain};
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use thiserror::Error;

    /// Errors returned by Core 3 Linux `INITFS` Wi-Fi transforms and fences.
    #[derive(Debug, Error, PartialEq, Eq)]
    pub enum WifiInitfsError {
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
        #[error("{file}: expected {expected} moal.ko insmod branches, found {found}")]
        UnexpectedMoalCount {
            file: &'static str,
            found: usize,
            expected: usize,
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
        #[error("{file}: failed to read fenced firmware file: {reason}")]
        FencedFileRead { file: &'static str, reason: String },
        #[error("unexpected file under lib/firmware/: {path}")]
        UnexpectedFirmwareFile { path: String },
    }

    /// Options controlling Pillar-4 `etc/rc.local` transforms.
    ///
    /// `WF-LX-T2-02` (`tcp_westwood.ko` / `aggrctrl=1`) is deferred until
    /// on-camera HIL A/B testing and is intentionally absent here.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct WifiInitfsOptions {
        /// `WF-LX-T2-01`: select side-by-side `/usr/lib/gr4-wifi/webapid`
        /// (`dumb_timer_queue::step_` `5 s -> 15 s`) when `WF_TIER >= 2` and
        /// executable.
        pub webapid_keepalive_t2: bool,
    }

    impl WifiInitfsOptions {
        /// Tier 1 only (`WF-LX-T1-01..07`, zero side-by-side `webapid`).
        pub const TIER1: Self = Self {
            webapid_keepalive_t2: false,
        };

        /// Tier 1 + Tier 2 (`WF-LX-T1-01..07` + `WF-LX-T2-01`).
        pub const TIER1_AND_TIER2: Self = Self {
            webapid_keepalive_t2: true,
        };
    }

    /// Output of rebuilding both `gr4_wifi_cave.bin` and `libgr4_wifi_sock.so`.
    #[derive(Debug, Clone)]
    pub struct RebuiltWifiArtifacts {
        pub cave: RebuiltAsmCave,
        pub sock_so_path: PathBuf,
        pub sock_so_bytes: Vec<u8>,
        pub sock_so_sha256: String,
    }

    /// Directory containing `gr4_wifi_cave.{S,ld}`, `libgr4_wifi_sock.c`,
    /// `build.sh`, and `manifest.json`.
    pub fn wifi_cave_source_dir() -> PathBuf {
        hooks_root_dir().join("ricoh-gr-iv").join("wifi")
    }

    /// Path to `fw/hooks/ricoh-gr-iv/wifi/manifest.json`.
    pub fn wifi_manifest_path() -> PathBuf {
        wifi_cave_source_dir().join("manifest.json")
    }

    /// Rebuilds `gr4_wifi_cave.bin` and `libgr4_wifi_sock.so` into `out_dir`,
    /// asserting exact SHA-256 + symbol parity for the pure-A32 cave and ELF
    /// ABI + dynamic-symbol parity (`accept`, `accept4`, sole undef
    /// `__errno_location`) for the `LD_PRELOAD` shim.
    pub fn build_gr4_wifi_artifacts(
        tc: &CaveToolchain,
        out_dir: &Path,
    ) -> Result<RebuiltWifiArtifacts, CaveBuildError> {
        let script = wifi_cave_source_dir().join("build.sh");
        let cave = run_asm_cave_build(
            tc,
            &script,
            out_dir,
            "gr4_wifi_cave",
            GR4_WIFI_CAVE_SHA256,
            &GR4_WIFI_SYMBOLS,
        )?;
        let sock_so_path = out_dir.join("libgr4_wifi_sock.so");
        let sock_so_bytes = fs::read(&sock_so_path).map_err(|source| CaveBuildError::Io {
            program: sock_so_path.display().to_string(),
            source,
        })?;
        if !check_wifi_sock_elf_header(&sock_so_bytes) {
            return Err(CaveBuildError::AuditFailed {
                artifact: "libgr4_wifi_sock.so".to_owned(),
                reason: "failed ELF32 ET_DYN EM_ARM 0x05000200 noexecstack header check".to_owned(),
            });
        }
        let nm_out = Command::new(&tc.nm)
            .arg("-D")
            .arg(&sock_so_path)
            .output()
            .map_err(|source| CaveBuildError::Io {
                program: tc.nm.display().to_string(),
                source,
            })?;
        if !nm_out.status.success() {
            return Err(CaveBuildError::ToolFailed {
                stage: "llvm-nm -D",
                status: nm_out.status.to_string(),
                stderr: String::from_utf8_lossy(&nm_out.stderr).into_owned(),
            });
        }
        let mut exports = Vec::new();
        let mut undef = Vec::new();
        for line in String::from_utf8_lossy(&nm_out.stdout).lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            match parts.as_slice() {
                [] => {}
                ["U", name] => undef.push((*name).to_owned()),
                [_, "T", name] => exports.push((*name).to_owned()),
                _ => {
                    return Err(CaveBuildError::AuditFailed {
                        artifact: "libgr4_wifi_sock.so".to_owned(),
                        reason: format!("unexpected dynsym entry: {line}"),
                    });
                }
            }
        }
        exports.sort();
        undef.sort();
        if exports != ["accept", "accept4"]
            || undef
                != [
                    "__errno_location",
                    "dlsym",
                    "getsockname",
                    "getsockopt",
                    "setsockopt",
                ]
        {
            return Err(CaveBuildError::AuditFailed {
                artifact: "libgr4_wifi_sock.so".to_owned(),
                reason: format!("unexpected dynsyms: exports={exports:?}, undef={undef:?}"),
            });
        }
        let sock_so_sha256 = sha256_hex(&sock_so_bytes);
        Ok(RebuiltWifiArtifacts {
            cave,
            sock_so_path,
            sock_so_bytes,
            sock_so_sha256,
        })
    }

    /// Verifies embedded [`GR4_WIFI_CAVE_BYTES`] length, budget, and SHA-256.
    pub fn verify_pinned_wifi_cave() -> Result<(), CaveBuildError> {
        if GR4_WIFI_CAVE_BYTES.is_empty()
            || GR4_WIFI_CAVE_BYTES.len() > GR4_WIFI_RO_EXT_MAX as usize
        {
            return Err(CaveBuildError::SizeOutOfBounds {
                entry: "wf_read_t1_flags".to_owned(),
                size: GR4_WIFI_CAVE_BYTES.len(),
                max_size: GR4_WIFI_RO_EXT_MAX,
            });
        }
        let got = sha256_hex(&GR4_WIFI_CAVE_BYTES);
        if got != GR4_WIFI_CAVE_SHA256 {
            return Err(CaveBuildError::AuditFailed {
                artifact: "GR4_WIFI_CAVE_BYTES".to_owned(),
                reason: format!("SHA-256 {got} != {GR4_WIFI_CAVE_SHA256}"),
            });
        }
        Ok(())
    }

    /// Verifies embedded [`LIBGR4_WIFI_SOCK_BYTES`] ELF header, `PT_LOAD`
    /// prefix digest, and full pinned SHA-256.
    pub fn verify_pinned_wifi_sock_so() -> Result<(), CaveBuildError> {
        if !check_wifi_sock_elf_header(&LIBGR4_WIFI_SOCK_BYTES) {
            return Err(CaveBuildError::AuditFailed {
                artifact: "LIBGR4_WIFI_SOCK_BYTES".to_owned(),
                reason: "failed ELF32 ET_DYN EM_ARM 0x05000200 noexecstack header check".to_owned(),
            });
        }
        let got = sha256_hex(&LIBGR4_WIFI_SOCK_BYTES);
        if got != LIBGR4_WIFI_SOCK_SHA256 {
            return Err(CaveBuildError::AuditFailed {
                artifact: "LIBGR4_WIFI_SOCK_BYTES".to_owned(),
                reason: format!("SHA-256 {got} != {LIBGR4_WIFI_SOCK_SHA256}"),
            });
        }
        let prefix = sha256_hex(&LIBGR4_WIFI_SOCK_BYTES[..LIBGR4_WIFI_SOCK_LOAD_PREFIX_LEN]);
        if prefix != LIBGR4_WIFI_SOCK_LOAD_PREFIX_SHA256 {
            return Err(CaveBuildError::AuditFailed {
                artifact: "LIBGR4_WIFI_SOCK_BYTES".to_owned(),
                reason: format!(
                    "PT_LOAD prefix SHA-256 {prefix} != {LIBGR4_WIFI_SOCK_LOAD_PREFIX_SHA256}"
                ),
            });
        }
        Ok(())
    }

    /// Verifies that all 25 files in [`GR4_WIFI_FENCED_FIRMWARE_FILES`] exist
    /// under `rootfs` with exact SHA-256s and that no extra files exist under
    /// `rootfs/lib/firmware/`.
    pub fn verify_fenced_firmware_dir(rootfs: &Path) -> Result<(), WifiInitfsError> {
        for &(rel, expected) in &GR4_WIFI_FENCED_FIRMWARE_FILES {
            let data = fs::read(rootfs.join(rel)).map_err(|e| WifiInitfsError::FencedFileRead {
                file: rel,
                reason: e.to_string(),
            })?;
            let actual = sha256_hex(&data);
            if actual != expected {
                return Err(WifiInitfsError::DigestMismatch {
                    file: rel,
                    actual,
                    expected,
                });
            }
        }
        let mut stack = vec![rootfs.join("lib/firmware")];
        while let Some(dir) = stack.pop() {
            let entries = fs::read_dir(&dir).map_err(|e| WifiInitfsError::FencedFileRead {
                file: "lib/firmware",
                reason: e.to_string(),
            })?;
            for entry in entries {
                let entry = entry.map_err(|e| WifiInitfsError::FencedFileRead {
                    file: "lib/firmware",
                    reason: e.to_string(),
                })?;
                let path = entry.path();
                let ft = entry
                    .file_type()
                    .map_err(|e| WifiInitfsError::FencedFileRead {
                        file: "lib/firmware",
                        reason: e.to_string(),
                    })?;
                if ft.is_dir() {
                    stack.push(path);
                } else {
                    let rel = path
                        .strip_prefix(rootfs)
                        .unwrap_or(&path)
                        .to_string_lossy()
                        .replace('\\', "/");
                    if !ft.is_file()
                        || !GR4_WIFI_FENCED_FIRMWARE_FILES
                            .iter()
                            .any(|&(p, _)| p == rel)
                    {
                        return Err(WifiInitfsError::UnexpectedFirmwareFile { path: rel });
                    }
                }
            }
        }
        Ok(())
    }

    const WIFI_RC_MARKER: &str = "# gr4-cfw-wifi: kill-switch";
    const WIFI_START_WLAN_MARKER: &str = "# gr4-cfw-wifi: start_wlan";
    const WIFI_STOP_WLAN_MARKER: &str = "# gr4-cfw-wifi: stop_wlan";
    const WIFI_BLE_ENABLE_MARKER: &str = "# gr4-cfw-wifi: ble_enable";
    const WIFI_LOAD_IW612_MARKER: &str = "# gr4-cfw-wifi: gr4_load_iw612";

    const KERNEL_VERSION_ANCHOR: &str = "KERNEL_VERSION=$(uname -r)";
    const MOAL_INSMOD_PREFIX: &str = "insmod /lib/modules/$KERNEL_VERSION/extra/moal.ko ";
    const MOAL_WAIT_GUARD: &str = "if [ -n \"$MOAL_PID\" ]; then wait \"$MOAL_PID\"; fi";
    const LAZY_IW612_ABS: &str = "/usr/bin/gr4_load_iw612.sh";

    const GR4_WIFI_INIT_SNIPPET: &str = "\
# gr4-cfw-wifi: kill-switch
WF_TIER=0
if [ -x /usr/bin/gr4_wifi_lib.sh ]; then
    WF_TIER=$(/usr/bin/gr4_wifi_lib.sh init 2>/dev/null || echo 0)
fi
case \"$WF_TIER\" in
    1|2) ;;
    *) WF_TIER=0 ;;
esac";

    fn leading_ws(line: &str) -> &str {
        let trimmed = line.trim_start_matches([' ', '\t']);
        &line[..line.len() - trimmed.len()]
    }

    fn verify_utf8_and_digest<'a>(
        file: &'static str,
        raw: &'a [u8],
        expected_sha256: Option<&'static str>,
    ) -> Result<&'a str, WifiInitfsError> {
        if let Some(expected) = expected_sha256 {
            let actual = sha256_hex(raw);
            if actual != expected {
                return Err(WifiInitfsError::DigestMismatch {
                    file,
                    actual,
                    expected,
                });
            }
        }
        std::str::from_utf8(raw).map_err(|_| WifiInitfsError::InvalidUtf8 { file })
    }

    fn replace_exact_once(
        file: &'static str,
        text: &str,
        anchor: &'static str,
        replacement: &str,
    ) -> Result<String, WifiInitfsError> {
        let count = text.matches(anchor).count();
        if count != 1 {
            return Err(WifiInitfsError::AnchorCount {
                file,
                anchor,
                count,
            });
        }
        Ok(text.replacen(anchor, replacement, 1))
    }

    fn find_single_candidate<'a>(
        file: &'static str,
        text: &str,
        label: &'static str,
        candidates: &[&'a str],
    ) -> Result<&'a str, WifiInitfsError> {
        let mut total = 0usize;
        let mut matched = None;
        for &cand in candidates {
            let c = text.matches(cand).count();
            if c > 0 {
                total += c;
                matched = Some(cand);
            }
        }
        match (total, matched) {
            (1, Some(m)) => Ok(m),
            _ => Err(WifiInitfsError::AnchorCount {
                file,
                anchor: label,
                count: total,
            }),
        }
    }

    fn ensure_moal_pid_guard(text: &str) -> Result<String, WifiInitfsError> {
        const FILE: &str = "etc/rc.local";
        let trailing_nl = text.ends_with('\n');
        let lines: Vec<&str> = text.lines().collect();
        let has_wait_pct1 = lines.iter().any(|l| l.trim() == "wait %1");
        if !has_wait_pct1 {
            let has_moal_wait = lines
                .iter()
                .any(|l| l.trim().contains("wait \"$MOAL_PID\""));
            if !has_moal_wait {
                return Err(WifiInitfsError::AnchorCount {
                    file: FILE,
                    anchor: "wait %1",
                    count: 0,
                });
            }
            return Ok(text.to_owned());
        }

        let has_lazy_helper = text.contains(LAZY_IW612_ABS);
        let has_moal_init = lines.iter().any(|l| l.trim() == "MOAL_PID=\"\"");
        let mut moal_count = 0usize;
        let mut wait_count = 0usize;
        let mut out = Vec::with_capacity(lines.len() + 16);

        for (i, &line) in lines.iter().enumerate() {
            let t = line.trim();
            if t == KERNEL_VERSION_ANCHOR && !has_moal_init {
                out.push(line.to_owned());
                out.push("MOAL_PID=\"\"".to_owned());
                continue;
            }
            if t.starts_with(MOAL_INSMOD_PREFIX) && t.ends_with(" &") {
                moal_count += 1;
                out.push(line.to_owned());
                let next_is_cap = lines.get(i + 1).is_some_and(|n| n.trim() == "MOAL_PID=$!");
                if !next_is_cap {
                    out.push(format!("{}MOAL_PID=$!", leading_ws(line)));
                }
                continue;
            }
            if t == "wait %1" {
                wait_count += 1;
                out.push(format!("{}{MOAL_WAIT_GUARD}", leading_ws(line)));
                continue;
            }
            out.push(line.to_owned());
        }

        if moal_count != STOCK_RC_LOCAL_MOAL_BRANCHES && !(moal_count == 0 && has_lazy_helper) {
            return Err(WifiInitfsError::UnexpectedMoalCount {
                file: FILE,
                found: moal_count,
                expected: STOCK_RC_LOCAL_MOAL_BRANCHES,
            });
        }
        if wait_count != 1 {
            return Err(WifiInitfsError::AnchorCount {
                file: FILE,
                anchor: "wait %1",
                count: wait_count,
            });
        }
        let mut joined = out.join("\n");
        if trailing_nl {
            joined.push('\n');
        }
        Ok(joined)
    }

    fn build_webapid_override(has_bt_webapid: bool, opts: WifiInitfsOptions) -> String {
        let mut s = String::new();
        if !has_bt_webapid {
            s.push_str("BT_WEBAPID=/usr/bin/webapid\n");
        }
        s.push_str(
            "WF_PRELOAD=\"\"\n\
             if [ \"$WF_TIER\" -ge 1 ]; then\n\
             \x20   BT_WEBAPID=/usr/bin/webapid\n",
        );
        if opts.webapid_keepalive_t2 {
            s.push_str(
                "    if [ \"$WF_TIER\" -ge 2 ] && [ -x /usr/lib/gr4-wifi/webapid ]; then\n\
                 \x20       BT_WEBAPID=/usr/lib/gr4-wifi/webapid\n\
                 \x20   fi\n",
            );
        }
        s.push_str(
            "    if [ -r /usr/lib/gr4-wifi/libgr4_wifi_sock.so ]; then\n\
             \x20       WF_PRELOAD=/usr/lib/gr4-wifi/libgr4_wifi_sock.so\n\
             \x20   fi\n\
             fi\n",
        );
        s
    }

    fn build_eager_webapid_launch(indent: &str, log_expr: &str) -> String {
        format!(
            "{indent}if [ -n \"$WF_PRELOAD\" ]; then\n\
             {indent}    WEBAPID_LOG_LEVEL={log_expr} /usr/bin/run_app /bin/busybox env LD_PRELOAD=\"$WF_PRELOAD\" \"$BT_WEBAPID\" &\n\
             {indent}else\n\
             {indent}    WEBAPID_LOG_LEVEL={log_expr} /usr/bin/run_app \"$BT_WEBAPID\" &\n\
             {indent}fi"
        )
    }

    fn rewrite_webapid_site(
        text: &str,
        opts: WifiInitfsOptions,
    ) -> Result<String, WifiInitfsError> {
        const FILE: &str = "etc/rc.local";
        let mut lazy_matches = Vec::new();
        for log_expr in ["info", "$BT_LOG"] {
            for has_bt_webapid in [true, false] {
                let web_bin = if has_bt_webapid {
                    "\"$BT_WEBAPID\""
                } else {
                    "/usr/bin/webapid"
                };
                let bin_line = if has_bt_webapid {
                    "    echo \"$BT_WEBAPID\" > /tmp/gr4_webapid_bin\n"
                } else {
                    ""
                };
                let anchor = format!(
                    "if [ $((BT_FLAGS & 0x100)) -ne 0 ]; then\n\
                         echo \"{log_expr}\" > /tmp/gr4_webapid_lazy\n\
                     {bin_line}\
                     else\n\
                         WEBAPID_LOG_LEVEL={log_expr} /usr/bin/run_app {web_bin} &\n\
                     fi"
                );
                let count = text.matches(&anchor).count();
                if count > 0 {
                    lazy_matches.push((count, anchor, log_expr, has_bt_webapid));
                }
            }
        }
        let lazy_total: usize = lazy_matches.iter().map(|m| m.0).sum();
        if lazy_total == 1 {
            let (_, anchor, log_expr, has_bt_webapid) = &lazy_matches[0];
            let mut repl = build_webapid_override(*has_bt_webapid, opts);
            repl.push_str(&format!(
                "if [ $((BT_FLAGS & 0x100)) -ne 0 ]; then\n\
                 \x20   echo \"{log_expr}\" > /tmp/gr4_webapid_lazy\n"
            ));
            if *has_bt_webapid {
                repl.push_str("    echo \"$BT_WEBAPID\" > /tmp/gr4_webapid_bin\n");
            } else {
                repl.push_str(
                    "    if [ \"$WF_TIER\" -ge 1 ]; then\n\
                     \x20       echo \"$BT_WEBAPID\" > /tmp/gr4_webapid_bin\n\
                     \x20   fi\n",
                );
            }
            repl.push_str(
                "    if [ \"$WF_TIER\" -ge 1 ] && [ -x /usr/bin/gr4_wifi_lib.sh ]; then\n\
                 \x20       /usr/bin/gr4_wifi_lib.sh ensure_lazy_webapid || true\n\
                 \x20   fi\n\
                 else\n",
            );
            repl.push_str(&build_eager_webapid_launch("    ", log_expr));
            repl.push_str("\nfi");
            return Ok(text.replacen(anchor, &repl, 1));
        }
        if lazy_total > 1 {
            return Err(WifiInitfsError::AnchorCount {
                file: FILE,
                anchor: "lazy webapid block",
                count: lazy_total,
            });
        }
        if text.contains("/tmp/gr4_webapid_lazy") {
            return Err(WifiInitfsError::AnchorCount {
                file: FILE,
                anchor: "lazy webapid block",
                count: 0,
            });
        }

        let eager = find_single_candidate(
            FILE,
            text,
            "WEBAPID_LOG_LEVEL=... /usr/bin/run_app ... &",
            &[
                "WEBAPID_LOG_LEVEL=info /usr/bin/run_app /usr/bin/webapid &",
                "WEBAPID_LOG_LEVEL=$BT_LOG /usr/bin/run_app /usr/bin/webapid &",
                "WEBAPID_LOG_LEVEL=info /usr/bin/run_app \"$BT_WEBAPID\" &",
                "WEBAPID_LOG_LEVEL=$BT_LOG /usr/bin/run_app \"$BT_WEBAPID\" &",
            ],
        )?;
        let log_expr = if eager.contains("$BT_LOG") {
            "$BT_LOG"
        } else {
            "info"
        };
        let has_bt_webapid = eager.contains("\"$BT_WEBAPID\"");
        let mut repl = build_webapid_override(has_bt_webapid, opts);
        repl.push_str(&build_eager_webapid_launch("", log_expr));
        Ok(text.replacen(eager, &repl, 1))
    }

    /// Transforms `etc/rc.local` for Pillar-4 Wi-Fi in canonical composition
    /// order `UI -> BATT -> AF -> WIFI` (also valid standalone on stock
    /// `v1.21` `etc/rc.local`).
    ///
    /// Pass `require_stock_sha = true` on raw stock `v1.21` `etc/rc.local`, or
    /// `false` when composing after `UI`, `BATT`, and/or `AF`. Preserves
    /// `ENABLE_GET_BT_MODULE_SLEEPING=1`, GPIO `425` export, `MOAL_PID`, all
    /// `iw reg set` / `txpwrlimit_cfg=` / `init_hostcmd_cfg=` lines, and the
    /// `/tmp/mounted` anchor used by `af-camd`.
    pub fn transform_rc_local(
        raw: &[u8],
        opts: WifiInitfsOptions,
        require_stock_sha: bool,
    ) -> Result<String, WifiInitfsError> {
        const FILE: &str = "etc/rc.local";
        let src = verify_utf8_and_digest(
            FILE,
            raw,
            require_stock_sha.then_some(STOCK_RC_LOCAL_SHA256),
        )?;
        if src.contains(WIFI_RC_MARKER) {
            return Err(WifiInitfsError::AlreadyApplied {
                file: FILE,
                marker: WIFI_RC_MARKER,
            });
        }
        for inv in [
            "ENABLE_GET_BT_MODULE_SLEEPING=1",
            "echo 425 > /sys/class/gpio/export",
        ] {
            if !src.contains(inv) {
                return Err(WifiInitfsError::MissingInvariant {
                    file: FILE,
                    invariant: inv,
                });
            }
        }

        // 1. Early init: immediately before KERNEL_VERSION=$(uname -r), which is
        //    strictly after FAB_CODE and BATT's initial BT_FLAGS, and before
        //    UI's hoisted camctld and the IW612 loader block.
        let mut text = replace_exact_once(
            FILE,
            src,
            KERNEL_VERSION_ANCHOR,
            &format!("{GR4_WIFI_INIT_SNIPPET}\n\n{KERNEL_VERSION_ANCHOR}"),
        )?;

        // 2. MOAL_PID fallback when `wait %1` is still present (standalone WIFI
        //    or BATT+WIFI with lazy_iw612=false).
        text = ensure_moal_pid_guard(&text)?;

        // 2b. Defense-in-depth (F4): if camctld writes `restrict` to
        //     /tmp/startup_mode after early init, disarm GR4_WIFI_STATE when
        //     WF_TIER >= 1, and clear all 4 words of stale G4LX (0x50ac1000..0x50ac1010)
        //     whenever 0x50ac1000 holds G4LX magic (regardless of WF_TIER; still 0
        //     /dev/mem writes when already disarmed).
        text = replace_exact_once(
            FILE,
            &text,
            "if [ \"$MODE\" = \"restrict\" ]; then\n",
            "if [ \"$MODE\" = \"restrict\" ]; then\n\
             \x20   if [ \"$WF_TIER\" -ge 1 ]; then\n\
             \x20       devmem2 0x50ac1040 w 0 >/dev/null 2>&1 || true\n\
             \x20       rm -f /tmp/gr4_wifi_tier\n\
             \x20   fi\n\
             \x20   _rm_lx=$({ devmem2 0x50ac1000 w 2>/dev/null || true; } | sed -n 's/.*: \\(0x[0-9A-Fa-f]\\{8\\}\\)$/\\1/p' || true)\n\
             \x20   case \"$_rm_lx\" in\n\
             \x20       0x584[Cc]3447)\n\
             \x20           devmem2 0x50ac1000 w 0 >/dev/null 2>&1 || true\n\
             \x20           devmem2 0x50ac1004 w 0 >/dev/null 2>&1 || true\n\
             \x20           devmem2 0x50ac1008 w 0 >/dev/null 2>&1 || true\n\
             \x20           devmem2 0x50ac100c w 0 >/dev/null 2>&1 || true\n\
             \x20           ;;\n\
             \x20   esac\n",
        )?;

        // 3. sysmgrd site (X4): mask out BT_F_LX_BLE_ADV_SLOW (0x4000) while
        //    keeping BT_F_LX_POLL_COALESCE (0x2000) intact.
        let sysmgrd_line = find_single_candidate(
            FILE,
            &text,
            "SYSMGRD_LOG=... &",
            &[
                "SYSMGRD_LOG=info \"$BT_SYSMGRD\" &",
                "SYSMGRD_LOG=$BT_LOG \"$BT_SYSMGRD\" &",
                "SYSMGRD_LOG=info sysmgrd &",
                "SYSMGRD_LOG=$BT_LOG sysmgrd &",
            ],
        )?;
        if sysmgrd_line.contains("\"$BT_SYSMGRD\"") {
            let repl = format!(
                "if [ \"$WF_TIER\" -ge 1 ]; then\n\
                 \x20   if [ $((BT_FLAGS & 0x2000)) -ne 0 ] && [ -x /usr/lib/gr4-eco/poll/sysmgrd ]; then\n\
                 \x20       BT_SYSMGRD=/usr/lib/gr4-eco/poll/sysmgrd\n\
                 \x20   else\n\
                 \x20       BT_SYSMGRD=sysmgrd\n\
                 \x20   fi\n\
                 fi\n\
                 {sysmgrd_line}"
            );
            text = text.replacen(sysmgrd_line, &repl, 1);
        }

        // 4. netmgrd site (WF-LX-T1-05): pre-seed /tmp/wlan_mode and wait on
        //    MOAL_PID before launching netmgrd; leave BT_NETMGRD untouched.
        let netmgrd_line = find_single_candidate(
            FILE,
            &text,
            "NETMGRD_LOG=... &",
            &[
                "NETMGRD_LOG=info \"$BT_NETMGRD\" &",
                "NETMGRD_LOG=$BT_LOG \"$BT_NETMGRD\" &",
                "NETMGRD_LOG=info netmgrd &",
                "NETMGRD_LOG=$BT_LOG netmgrd &",
            ],
        )?;
        let netmgrd_repl = format!(
            "if [ \"$WF_TIER\" -ge 1 ]; then\n\
             \x20   [ -f /tmp/wlan_mode ] || {{ echo off > /tmp/wlan_mode; chmod 644 /tmp/wlan_mode; }}\n\
             \x20   if [ -n \"${{MOAL_PID:-}}\" ]; then\n\
             \x20       wait \"$MOAL_PID\" || true\n\
             \x20       MOAL_PID=\"\"\n\
             \x20   fi\n\
             fi\n\
             {netmgrd_line}"
        );
        text = text.replacen(netmgrd_line, &netmgrd_repl, 1);

        // 5. bled site (X3): keep stock /usr/bin/bled (100 ms inotify poll)
        //    when WF_TIER >= 1, immediately before BATT's run_app "$BT_BLED".
        let bled_line = find_single_candidate(
            FILE,
            &text,
            "BLESRVD_LOG=... /usr/bin/run_app ... &",
            &[
                "BLESRVD_LOG=info /usr/bin/run_app \"$BT_BLED\" &",
                "BLESRVD_LOG=$BT_LOG /usr/bin/run_app \"$BT_BLED\" &",
                "BLESRVD_LOG=info /usr/bin/run_app /usr/bin/bled &",
                "BLESRVD_LOG=$BT_LOG /usr/bin/run_app /usr/bin/bled &",
            ],
        )?;
        if bled_line.contains("\"$BT_BLED\"") {
            let repl = format!(
                "if [ \"$WF_TIER\" -ge 1 ]; then\n\
                 \x20   BT_BLED=/usr/bin/bled\n\
                 fi\n\
                 {bled_line}"
            );
            text = text.replacen(bled_line, &repl, 1);
        }

        // 6. webapid site (X1/X3, WF-LX-T1-07, WF-LX-T2-01): strictly after
        //    BATT's post-/tmp/mounted BT_FLAGS re-read and BT_WEBAPID block.
        rewrite_webapid_site(&text, opts)
    }

    /// Transforms `usr/bin/start_wlan.sh` (`WF-LX-T1-01`) by prepending a
    /// single `/tmp/gr4_wifi_tier`-gated dispatch right after `MODE=$1`. When
    /// `G4LX` `b26` is off, execution falls straight through into the
    /// unmodified stock (or `BATT`-transformed) script body.
    pub fn transform_start_wlan_sh(
        raw: &[u8],
        require_stock_sha: bool,
    ) -> Result<String, WifiInitfsError> {
        const FILE: &str = "usr/bin/start_wlan.sh";
        let src = verify_utf8_and_digest(
            FILE,
            raw,
            require_stock_sha.then_some(STOCK_START_WLAN_SH_SHA256),
        )?;
        if src.contains(WIFI_START_WLAN_MARKER) {
            return Err(WifiInitfsError::AlreadyApplied {
                file: FILE,
                marker: WIFI_START_WLAN_MARKER,
            });
        }
        if src
            .lines()
            .any(|l| !l.trim_start().starts_with('#') && l.contains("/tmp/entropy.bin"))
        {
            return Err(WifiInitfsError::MissingInvariant {
                file: FILE,
                invariant: "fake /tmp/entropy.bin must remain disabled",
            });
        }
        replace_exact_once(
            FILE,
            src,
            "MODE=$1\n",
            "MODE=$1\n\
             # gr4-cfw-wifi: start_wlan\n\
             if [ -f /tmp/gr4_wifi_tier ] && [ -x /usr/bin/gr4_wifi_lib.sh ]; then\n\
             \x20   exec /usr/bin/gr4_wifi_lib.sh start_wlan \"$MODE\"\n\
             fi\n",
        )
    }

    /// Transforms `usr/bin/stop_wlan.sh` (`WF-LX-T1-02`) by prepending a
    /// single `/tmp/gr4_wifi_tier`-gated dispatch right after `MODE=$1`.
    pub fn transform_stop_wlan_sh(
        raw: &[u8],
        require_stock_sha: bool,
    ) -> Result<String, WifiInitfsError> {
        const FILE: &str = "usr/bin/stop_wlan.sh";
        let src = verify_utf8_and_digest(
            FILE,
            raw,
            require_stock_sha.then_some(STOCK_STOP_WLAN_SH_SHA256),
        )?;
        if src.contains(WIFI_STOP_WLAN_MARKER) {
            return Err(WifiInitfsError::AlreadyApplied {
                file: FILE,
                marker: WIFI_STOP_WLAN_MARKER,
            });
        }
        replace_exact_once(
            FILE,
            src,
            "MODE=$1\n",
            "MODE=$1\n\
             # gr4-cfw-wifi: stop_wlan\n\
             if [ -f /tmp/gr4_wifi_tier ] && [ -x /usr/bin/gr4_wifi_lib.sh ]; then\n\
             \x20   exec /usr/bin/gr4_wifi_lib.sh stop_wlan \"$MODE\"\n\
             fi\n",
        )
    }

    /// Transforms `usr/bin/ble_enable.sh` (`WF-LX-T1-02`), wrapping only the
    /// `IS_RELOAD_REQUIRED` SDIO rebind (plus any `BATT` `gr4_load_iw612.sh`
    /// block) and adding the bounded post-`killall hciattach` exit wait when
    /// `/tmp/gr4_wifi_tier` exists. Leaves both `bt_power_config_ALL.sh` lines
    /// and the `hciattach` baud sequence byte-identical.
    pub fn transform_ble_enable_sh(
        raw: &[u8],
        require_stock_sha: bool,
    ) -> Result<String, WifiInitfsError> {
        const FILE: &str = "usr/bin/ble_enable.sh";
        let src = verify_utf8_and_digest(
            FILE,
            raw,
            require_stock_sha.then_some(STOCK_BLE_ENABLE_SH_SHA256),
        )?;
        if src.contains(WIFI_BLE_ENABLE_MARKER) {
            return Err(WifiInitfsError::AlreadyApplied {
                file: FILE,
                marker: WIFI_BLE_ENABLE_MARKER,
            });
        }
        for inv in [
            "hciattach /dev/ttyUSI1 any 115200 flow",
            "/lib/firmware/nxp/bt_power_config_ALL.sh",
            "/lib/firmware/nxp/umc_bt_power_config_ALL.sh",
        ] {
            if !src.contains(inv) {
                return Err(WifiInitfsError::MissingInvariant {
                    file: FILE,
                    invariant: inv,
                });
            }
        }
        const STOCK_RELOAD: &str = "\
if [ \"$IS_RELOAD_REQUIRED\" != \"0\" ]; then
    echo -n 1b000000.mmc > /sys/bus/platform/drivers/sdhci-milbeaut/unbind
    echo -n 1b000000.mmc > /sys/bus/platform/drivers/sdhci-milbeaut/bind

    usleep 2000000
fi";
        const BATT_RELOAD: &str = "\
if [ \"$IS_RELOAD_REQUIRED\" != \"0\" ]; then
    echo -n 1b000000.mmc > /sys/bus/platform/drivers/sdhci-milbeaut/unbind
    echo -n 1b000000.mmc > /sys/bus/platform/drivers/sdhci-milbeaut/bind

    usleep 2000000
fi

# gr4-cfw-batt: ble_enable
if [ -f /tmp/gr4_iw612_lazy ] && [ -x /usr/bin/gr4_load_iw612.sh ]; then
    if [ \"$IS_RELOAD_REQUIRED\" = \"0\" ]; then
        /usr/bin/gr4_load_iw612.sh --rebind || exit 1
    else
        /usr/bin/gr4_load_iw612.sh || exit 1
    fi
fi";
        let region = if src.contains("# gr4-cfw-batt: ble_enable") {
            BATT_RELOAD
        } else {
            STOCK_RELOAD
        };
        let wrapped = format!(
            "{WIFI_BLE_ENABLE_MARKER}\n\
             if [ -f /tmp/gr4_wifi_tier ] && [ -x /usr/bin/gr4_wifi_lib.sh ]; then\n\
             \x20   /usr/bin/gr4_wifi_lib.sh ble_prep \"$IS_RELOAD_REQUIRED\" || exit 1\n\
             else\n\
             {region}\n\
             fi"
        );
        let text = replace_exact_once(FILE, src, region, &wrapped)?;
        replace_exact_once(
            FILE,
            &text,
            "killall hciattach",
            "killall hciattach\n\
             if [ -f /tmp/gr4_wifi_tier ] && [ -x /usr/bin/gr4_wifi_lib.sh ]; then\n\
             \x20   /usr/bin/gr4_wifi_lib.sh ble_wait_hciattach || true\n\
             fi",
        )
    }

    /// Wraps `BATT`'s generated `usr/bin/gr4_load_iw612.sh` (`BT-LX-T2-01`) so
    /// unlocked callers serialize under `gr4_wlan_lock` and wait for
    /// `/sys/class/net/uap0` when `/tmp/gr4_wifi_tier` exists (X2). Callers
    /// already holding the lock pass `GR4_WLAN_LOCKED=1` and bypass the wrapper.
    pub fn transform_gr4_load_iw612_sh(raw: &[u8]) -> Result<String, WifiInitfsError> {
        const FILE: &str = LAZY_IW612_HELPER_PATH;
        let src = verify_utf8_and_digest(FILE, raw, None)?;
        if src.contains(WIFI_LOAD_IW612_MARKER) {
            return Err(WifiInitfsError::AlreadyApplied {
                file: FILE,
                marker: WIFI_LOAD_IW612_MARKER,
            });
        }
        const ANCHOR: &str = "# gr4-cfw-batt: idempotent IW612 loader (BT-LX-T2-01)\n";
        replace_exact_once(
            FILE,
            src,
            ANCHOR,
            &format!(
                "{ANCHOR}\
                 {WIFI_LOAD_IW612_MARKER}\n\
                 if [ \"${{GR4_WLAN_LOCKED:-0}}\" != \"1\" ] && [ -f /tmp/gr4_wifi_tier ] && [ -x /usr/bin/gr4_wifi_lib.sh ]; then\n\
                 \x20   exec /usr/bin/gr4_wifi_lib.sh run_load_iw612 \"$@\"\n\
                 fi\n"
            ),
        )
    }

    /// Builds the optional Tier 2 side-by-side `usr/lib/gr4-wifi/webapid`
    /// (`WF-LX-T2-01`, `dumb_timer_queue::step_` `5 s -> 15 s`), leaving the
    /// caller's stock `usr/bin/webapid` slice and `0x4f028` untouched.
    pub fn build_webapid_wifi(
        stock: &[u8],
        require_stock_sha: bool,
    ) -> Result<Vec<u8>, WifiInitfsError> {
        apply_elf_patch_sites(
            "usr/bin/webapid",
            stock,
            require_stock_sha.then_some(STOCK_WEBAPID_SHA256),
            &WEBAPID_KEEPALIVE_SITES,
        )
        .map_err(|err| match err {
            BattInitfsError::DigestMismatch {
                file,
                actual,
                expected,
            } => WifiInitfsError::DigestMismatch {
                file,
                actual,
                expected,
            },
            BattInitfsError::ElfSiteMismatch { file, offset } => {
                WifiInitfsError::ElfSiteMismatch { file, offset }
            }
            _ => WifiInitfsError::ElfSiteMismatch {
                file: "usr/bin/webapid",
                offset: WEBAPID_KEEPALIVE_SITES[0].offset,
            },
        })
    }
}

#[cfg(feature = "std")]
pub use host::{
    build_gr4_wifi_artifacts, build_webapid_wifi, transform_ble_enable_sh,
    transform_gr4_load_iw612_sh, transform_rc_local, transform_start_wlan_sh,
    transform_stop_wlan_sh, verify_fenced_firmware_dir, verify_pinned_wifi_cave,
    verify_pinned_wifi_sock_so, wifi_cave_source_dir, wifi_manifest_path, RebuiltWifiArtifacts,
    WifiInitfsError, WifiInitfsOptions,
};

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::super::ricoh_gr4_cfw_batt::{
        self as batt, find_batt_fence_overlap, BattInitfsOptions, GR4_BATT_HUNKS,
        WEBAPID_POLL_SITES,
    };
    use super::super::ricoh_gr4_cfw_gate::{sha256_hex, GR4_BOOT_GATE_HUNK};
    use super::super::ricoh_gr4_cfw_ui::{self as ui, GR4_UI_HUNKS};
    use super::*;
    use crate::CaveToolchain;
    use std::collections::BTreeSet;

    fn encode_arm_bl(src_va: u32, dst_va: u32) -> [u8; 4] {
        let diff = i64::from(dst_va) - (i64::from(src_va) + 8);
        assert_eq!(diff % 4, 0);
        assert!((-0x0200_0000..=0x01ff_fffc).contains(&diff));
        let imm24 = ((diff >> 2) as u32) & 0x00ff_ffff;
        (0xeb00_0000 | imm24).to_le_bytes()
    }

    fn synthetic_rc_local() -> String {
        let mut fab = String::from("if [ \"$FAB_CODE\" = \"0x00000001\" ]; then\n");
        for i in 0..STOCK_RC_LOCAL_MOAL_BRANCHES {
            fab.push_str(&format!(
                "    if [ \"$REGION_CODE\" = \"0x{i:08x}\" ]; then\n\
                 \x20       touch /tmp/support_5g\n\
                 \x20       iw reg set US\n\
                 \x20       iw reg reload\n\
                 \x20       iw reg get\n\
                 \x20       insmod /lib/modules/$KERNEL_VERSION/extra/mlan.ko\n\
                 \x20       insmod /lib/modules/$KERNEL_VERSION/extra/moal.ko mod_para=nxp/wifi_mod_para.conf &\n\
                 \x20   fi\n"
            ));
        }
        fab.push_str("fi\n");
        format!(
            "#!/bin/sh -e\n\
             ENABLE_GET_BT_MODULE_SLEEPING=1\n\
             stty -F /dev/ttyUSI1 115200\n\
             MOD_REVISIONS=/etc/revisions\n\
             for f in `ls $MOD_REVISIONS`; do\n\
             \x20   logger -t version `cat $MOD_REVISIONS/$f`\n\
             done\n\
             echo 425 > /sys/class/gpio/export\n\
             export FAB_CODE=0x00000001\n\
             KERNEL_VERSION=$(uname -r)\n\
             {fab}\
             CAMCTLD_LOG=info /usr/bin/run_app /usr/bin/camctld -w &\n\
             until [ -f \"/tmp/camctld_ready\" ]; do usleep 100000; done\n\
             /usr/bin/run_app /usr/bin/usbd &\n\
             SYSMGRD_LOG=info sysmgrd &\n\
             MODE=`cat /tmp/startup_mode`\n\
             if [ \"$MODE\" = \"restrict\" ]; then\n\
             \x20   exit 0\n\
             fi\n\
             NETMGRD_LOG=info netmgrd &\n\
             wait %1\n\
             BLESRVD_LOG=info /usr/bin/run_app /usr/bin/bled &\n\
             until [ -f \"/tmp/mounted\" ]; do usleep 100000; done\n\
             WEBAPID_LOG_LEVEL=info /usr/bin/run_app /usr/bin/webapid &\n\
             until [ -e \"/dev/mtp_usb\" ]; do usleep 100000; done\n\
             MTPD_LOG_LEVEL=info /usr/bin/run_app /usr/bin/mtpd &\n\
             exit 0\n"
        )
    }

    #[test]
    fn pinned_artifacts_hunks_state_and_fences() {
        verify_pinned_wifi_cave().expect("pinned cave");
        verify_pinned_wifi_sock_so().expect("pinned sock so");
        assert_eq!(
            GR4_WIFI_CAVE_T1_LEN + GR4_WIFI_CAVE_T2_LEN,
            GR4_WIFI_CAVE_BYTES.len()
        );
        assert_eq!(
            GR4_WIFI_STATE_END_VA - GR4_WIFI_STATE_VA,
            GR4_WIFI_STATE_LEN as u32
        );

        let st = Gr4WifiState {
            magic: GR4_WIFI_STATE_MAGIC,
            flags: WF_F_T1_T2_MASK,
            handoff_grace_s: 60,
            reconnect_grace_s: 30,
            lx_state: WF_LX_AP_STARTING,
            rtos_grace: (1 << 16) | 42,
            rtos_inhibit_cnt: 7,
            reserved: 0,
        };
        assert_eq!(Gr4WifiState::from_le_bytes(st.to_le_bytes()), st);
        assert_eq!(st.grace_rem_s(), 42);
        assert_eq!(st.prev_raw(), 1);

        // Hunks strictly sorted, exact BL encodings, SHA-256s, and zero overlap.
        for w in GR4_WIFI_HUNKS.windows(2) {
            assert!(w[0].va + 4 <= w[1].va);
        }
        assert_eq!(hunks_for_tier(WifiTier::Tier1).count(), 3);
        assert_eq!(hunks_for_tier(WifiTier::Tier2).count(), 1);
        assert!(hunk_by_id("WF-RT-T1-02").is_some());
        for h in &GR4_WIFI_HUNKS {
            assert_eq!(sha256_hex(&h.expected_stock), h.expected_stock_sha256);
            assert_eq!(h.expected_stock, encode_arm_bl(h.va, h.stock_target_va));
            assert_eq!(h.replacement, encode_arm_bl(h.va, h.branch_target_va()));
            if h.boot_mode6_reachable {
                assert!(
                    h.veneer_va
                        .is_some_and(|v| (0x5300_3db0..0x5300_4000).contains(&v)),
                    "mode-6-reachable {} must use in-stock-span recovery veneer",
                    h.id
                );
            }
            assert_eq!(find_batt_fence_overlap(h.va, h.va + 4), None);
            assert!(
                h.va + 4 <= GR4_WIFI_FENCED_POWER_RAIL_VA.0
                    || h.va >= GR4_WIFI_FENCED_POWER_RAIL_VA.1
            );
            assert_ne!(h.va, GR4_BOOT_GATE_HUNK.va);
            assert!(GR4_UI_HUNKS.iter().all(|u| u.va != h.va));
            assert!(GR4_BATT_HUNKS.iter().all(|b| b.va != h.va));
        }

        // Atomic apply_wifi_hunks leaves slice unchanged on any mismatch.
        let mut fake_rtos = vec![0u8; 0x0060_0000];
        for h in &GR4_WIFI_HUNKS {
            fake_rtos[h.rtos_offset()..h.rtos_offset() + 4].copy_from_slice(&h.expected_stock);
        }
        fake_rtos[GR4_WIFI_HUNKS[3].rtos_offset()] ^= 1;
        assert!(matches!(
            apply_wifi_hunks(&mut fake_rtos, &GR4_WIFI_HUNKS),
            Err(WifiPatchError::PreimageMismatch {
                id: "WF-RT-T2-01",
                ..
            })
        ));
        assert_eq!(
            &fake_rtos[GR4_WIFI_HUNKS[0].rtos_offset()..GR4_WIFI_HUNKS[0].rtos_offset() + 4],
            &GR4_WIFI_HUNKS[0].expected_stock
        );
        fake_rtos[GR4_WIFI_HUNKS[3].rtos_offset()] ^= 1;
        apply_wifi_hunks(&mut fake_rtos, &GR4_WIFI_HUNKS).expect("apply");
        for h in &GR4_WIFI_HUNKS {
            assert_eq!(
                &fake_rtos[h.rtos_offset()..h.rtos_offset() + 4],
                &h.replacement
            );
        }

        // 25 unique fenced firmware paths; zero overlap with touched INITFS paths.
        let fenced: BTreeSet<&str> = GR4_WIFI_FENCED_FIRMWARE_FILES
            .iter()
            .map(|&(p, s)| {
                assert_eq!(s.len(), 64);
                assert!(is_fenced_firmware_path(p));
                p
            })
            .collect();
        assert_eq!(fenced.len(), 25);
        for p in GR4_WIFI_TOUCHED_INITFS_PATHS {
            assert!(!is_fenced_firmware_path(p), "{p}");
        }
        assert_eq!(GR4_WIFI_FENCED_PARTITIONS.len(), 11);

        // Exhaustive 256-byte G4LX tier decoding.
        for byte in 0u32..256 {
            let flags = byte << 24;
            let b31 = (flags & (1 << 31)) != 0;
            let b26 = (flags & (1 << 26)) != 0;
            let b27 = (flags & (1 << 27)) != 0;
            let exp = if b31 && b26 && b27 {
                2
            } else if b31 && b26 {
                1
            } else {
                0
            };
            assert_eq!(
                decode_g4lx_wifi_tier(GR4_LINUX_IPC_MAGIC, flags, false),
                exp
            );
            assert_eq!(decode_g4lx_wifi_tier(GR4_LINUX_IPC_MAGIC, flags, true), 0);
            assert_eq!(decode_g4lx_wifi_tier(0, flags, false), 0);
        }

        // Helper embeds exact udhcpd.conf, all 14 sysctls, and zero absent applets.
        assert!(GR4_WIFI_LIB_SH.contains(GR4_WIFI_UDHCPD_CONF));
        assert!(!GR4_WIFI_UDHCPD_CONF.contains("router"));
        assert!(!GR4_WIFI_UDHCPD_CONF.contains("dns"));
        for &(path, val) in &GR4_WIFI_SYSCTLS {
            assert!(GR4_WIFI_LIB_SH.contains(path), "missing sysctl {path}");
            assert!(GR4_WIFI_LIB_SH.contains(val), "missing sysctl val {val}");
        }
        assert!(!GR4_WIFI_LIB_SH.contains("entropy.bin"));
        assert!(!GR4_WIFI_LIB_SH.contains("tier=\"$TIER\""));
        assert!(GR4_WIFI_LIB_SH.contains("rm -f \"$TMP\""));
        assert!(GR4_WIFI_LIB_SH.contains("WF_PRELOAD=\"\""));
        for absent in [
            "flock", "devmem", "pkill", "pgrep", "dnsmasq", "tr", "od", "hexdump", "wc", "sort",
            "uniq", "basename", "dirname",
        ] {
            for line in GR4_WIFI_LIB_SH.lines() {
                let t = line.trim();
                if t.starts_with('#') {
                    continue;
                }
                for tok in t.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-') {
                    assert_ne!(tok, absent, "absent applet `{absent}` in `{line}`");
                }
            }
        }
        // `timeout` token only appears inside the quoted status message, never as a command.
        for line in GR4_WIFI_LIB_SH.lines() {
            let t = line.trim();
            if t.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')
                .any(|tok| tok == "timeout")
            {
                assert_eq!(t, "echo \"wlan ap mode start timeout\"");
            }
        }

        // Linux 5.15 tcp_keepalive_timer() timeline (HZ=100): 5 probes, RST @ 25 s.
        let (hz, idle_j, intvl_j, cnt, utmo_j) = (
            100,
            WF_TCP_KEEPIDLE_S * 100,
            WF_TCP_KEEPINTVL_S * 100,
            WF_TCP_KEEPCNT,
            WF_TCP_USER_TIMEOUT_MS * 100 / 1000,
        );
        let (mut t_j, mut probes, mut times) = (idle_j, 0, Vec::new());
        while !(t_j >= utmo_j && probes > 0) {
            probes += 1;
            times.push(t_j / hz);
            t_j += intvl_j;
        }
        assert_eq!(times, vec![10, 13, 16, 19, 22]);
        assert_eq!(t_j / hz, 25);
        assert_eq!((idle_j + cnt * intvl_j) / hz, 25);
    }

    #[test]
    fn rebuild_wifi_cave_and_sock_shim_from_source() {
        let Ok(tc) = CaveToolchain::discover() else {
            return;
        };
        let tmp = tempfile::tempdir().expect("tempdir");
        let built = build_gr4_wifi_artifacts(&tc, tmp.path()).expect("rebuild wifi artifacts");
        assert_eq!(built.cave.bytes.as_slice(), &GR4_WIFI_CAVE_BYTES[..]);
        assert_eq!(built.cave.sha256, GR4_WIFI_CAVE_SHA256);
        assert!(built.sock_so_path.is_file());
        assert!(check_wifi_sock_elf_header(&built.sock_so_bytes));
        assert_eq!(built.sock_so_sha256.len(), 64);
    }

    #[test]
    fn rc_local_composes_across_all_32_batt_option_combos_and_ui_af() {
        let base = synthetic_rc_local();
        let ui_rc = ui::transform_rc_local(&base).expect("ui rc.local");

        for (with_ui, start) in [(false, &base), (true, &ui_rc)] {
            for wf_opts in [WifiInitfsOptions::TIER1, WifiInitfsOptions::TIER1_AND_TIER2] {
                let solo = transform_rc_local(start.as_bytes(), wf_opts, false).expect("solo");
                assert!(!solo.contains("wait %1"));
                assert_eq!(solo.matches("MOAL_PID=$!").count(), 12);
                assert!(solo.contains("WF_PRELOAD=\"\"\nif [ \"$WF_TIER\" -ge 1 ]; then"));
                assert!(matches!(
                    transform_rc_local(solo.as_bytes(), wf_opts, false),
                    Err(WifiInitfsError::AlreadyApplied { .. })
                ));
            }

            for mask in 0u8..32 {
                let bopts = BattInitfsOptions {
                    lazy_webapid: (mask & 1) != 0,
                    quiet_logs: (mask & 2) != 0,
                    lazy_iw612: (mask & 4) != 0,
                    poll_coalesce: (mask & 8) != 0,
                    ble_adv_slow: (mask & 16) != 0,
                };
                let bt = batt::transform_rc_local(start.as_bytes(), bopts, false).expect("batt");
                // Simulate AF hook inserted right after the /tmp/mounted line.
                let with_af = bt.rc_local.replacen(
                    "until [ -f \"/tmp/mounted\" ]; do usleep 100000; done\n",
                    "until [ -f \"/tmp/mounted\" ]; do usleep 100000; done\n# gr4-cfw-af: af-camd\n",
                    1,
                );
                let out = transform_rc_local(
                    with_af.as_bytes(),
                    WifiInitfsOptions::TIER1_AND_TIER2,
                    false,
                )
                .unwrap_or_else(|e| panic!("ui={with_ui} mask={mask:#x}: {e}"));
                assert!(!out.contains("wait %1"));
                assert!(out.contains("WF_PRELOAD=\"\"\nif [ \"$WF_TIER\" -ge 1 ]; then"));
                assert!(out.contains("echo 425 > /sys/class/gpio/export"));
                assert!(out.contains("ENABLE_GET_BT_MODULE_SLEEPING=1"));
                if bopts.lazy_webapid {
                    assert!(out.contains("ensure_lazy_webapid || true"));
                }
                if bopts.poll_coalesce {
                    let eco_pos = out.find("BT_WEBAPID=/usr/lib/gr4-eco/webapid").unwrap();
                    let wf_pos = out.find("WF_PRELOAD=\"\"").unwrap();
                    assert!(wf_pos > eco_pos, "WF override must follow BATT BT_WEBAPID");
                }
                if let Some(helper) = bt.load_iw612_sh {
                    let wrapped = transform_gr4_load_iw612_sh(helper.as_bytes()).expect("wrap");
                    assert!(wrapped.contains("run_load_iw612"));
                    assert!(matches!(
                        transform_gr4_load_iw612_sh(wrapped.as_bytes()),
                        Err(WifiInitfsError::AlreadyApplied { .. })
                    ));
                }
            }
        }

        // Side-by-side webapid patches only 0x4e5cc and leaves 0x4f028 untouched.
        let mut fake_web = vec![0u8; 0x50000];
        fake_web[0x4e5cc..0x4e5ce].copy_from_slice(&[0x05, 0x23]);
        let poll = &WEBAPID_POLL_SITES[0];
        fake_web[poll.offset..poll.offset + poll.expected_stock.len()]
            .copy_from_slice(poll.expected_stock);
        let patched = build_webapid_wifi(&fake_web, false).expect("webapid wifi");
        assert_eq!(&patched[0x4e5cc..0x4e5ce], &[0x0f, 0x23]);
        assert_eq!(
            &patched[poll.offset..poll.offset + poll.expected_stock.len()],
            poll.expected_stock
        );
        assert_eq!(&fake_web[0x4e5cc..0x4e5ce], &[0x05, 0x23]);
        fake_web[0x4e5cc] = 0x06;
        assert!(matches!(
            build_webapid_wifi(&fake_web, false),
            Err(WifiInitfsError::ElfSiteMismatch {
                offset: 0x4e5cc,
                ..
            })
        ));
    }
}
