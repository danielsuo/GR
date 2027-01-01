//! Isolated Ricoh GR IV (`ricoh-gr-iv`, `KB636`, `v1.21`) production on-camera
//! autofocus (`v1.21-gr4.1`) `#![no_std]` patch descriptor and `std`-gated
//! reproducible `armv7a-none-eabi` `AP=6` RO cave + Core 3 Linux `af-camd`
//! builder & auditor.
//!
//! Contains zero proprietary firmware bytes, zero embedded binary blobs, and
//! zero Unicorn/GPL dependencies:
//! - 23 typed 4-byte ARM32 `BL` patch hunks (`P01`–`P23`, `92 B` total `.text`
//!   delta) with original 4-byte SHA-256 guards and exact 32-byte trampoline
//!   `beq stock` words.
//! - Shared auto-zeroed `CFW_KILLSW` (`0x5505_84F4..0x5505_8500`,
//!   `magic = 0x4752_3431`, `b31` master, `b00..b19` AF with mandatory `b11`
//!   actuator fence, `CFW_FLAG_AF_DEFAULT = 0x0000_7FFF`, `b20..b23` UI,
//!   `b24..b27` BATT, `b28..b30` FW).
//! - Core 3 Linux non-cached opt-in gate (`0x50AC_1000` `"G4LX"` `0x584C_3447`,
//!   `0x50AC_1004` exact mirror of `cfw_enable_flags`, requiring `b31 | b0`).
//! - Disjoint `CAVE_B`, `CAVE_A`, `AF_RO_EXT` (`0x5441_0000..0x5444_0000`),
//!   cached RW (`0x58ED_0000..0x58EE_0000`, `0x58F5_8000..0x58F7_0000`,
//!   `0x58FE_0000..0x58FE_2000`), and `IPC_H11` (`0x50AC_0000..0x50AC_1000`)
//!   descriptors, all strictly outside `0x5900_0000..0x8000_0000`.

use serde::{Deserialize, Serialize};

/// Canonical patch-pack identifier.
pub const GR4_CFW_AF_PACK_ID: &str = "ricoh-gr4-v1.21-gr4.1-af";
/// Stock `A7RTOS` load base VA.
pub const GR4_RTOS_LOAD_BASE: u32 = 0x5300_0000;
/// Stock `A7RTOS` image byte length (`v1.21`).
pub const GR4_RTOS_STOCK_SIZE: u32 = 0x0140_ce00;
/// Byte offset of `A7RTOS` inside unpacked `gr4_full.bin`.
pub const GR4_RTOS_CONTAINER_OFFSET: u32 = 0x0001_7d28;
/// Grown `A7RTOS` end VA / size covering `AF_RO_EXT` (`41,472` 512-B sectors).
pub const GR4_RTOS_AF_END_VA: u32 = 0x5444_0000;
pub const GR4_RTOS_AF_END_SIZE: u32 = 0x0144_0000;

/// Shared auto-zeroed `CFW_KILLSW` (`0x5505_84F4..0x5505_8500`, 12 B).
pub const CFW_KILLSW_MAGIC_VA: u32 = 0x5505_84f4;
pub const CFW_KILLSW_FLAGS_VA: u32 = 0x5505_84f8;
pub const CFW_KILLSW_FAULT_VA: u32 = 0x5505_84fc;
/// Canonical `"GR41"` boot magic word at `0x5505_84F4`.
pub const CFW_BOOT_MAGIC: u32 = 0x4752_3431;
/// Master armed bit (`b31`).
pub const CFW_FLAG_MASTER_ARMED: u32 = 1 << 31;
/// Mandatory AF actuator fence bit (`b11`, `P12`–`P17`).
pub const CFW_FLAG_AF_FENCE: u32 = 1 << 11;
/// Default AF enable mask (`b00..b14`; `b15..b19` default OFF).
pub const CFW_FLAG_AF_DEFAULT: u32 = 0x0000_7fff;
/// Full AF enable/fault bitmask (`b00..b19`).
pub const CFW_FLAG_AF_ALL: u32 = 0x000f_ffff;
/// Optional AF sub-flags (`b15..b19`).
pub const CFW_FLAG_AF_H2: u32 = 1 << 15;
pub const CFW_FLAG_AF_H9: u32 = 1 << 16;
pub const CFW_FLAG_AF_F6_PRE_S1: u32 = 1 << 17;
pub const CFW_FLAG_AF_F7_PYRAMID: u32 = 1 << 18;
pub const CFW_FLAG_AF_H8_REPLAN: u32 = 1 << 19;

/// Core 3 Linux non-cached opt-in IPC gate (`0x50AC_1000..0x50AC_1010`).
pub const GR4_LINUX_IPC_MAGIC_VA: u32 = 0x50ac_1000;
pub const GR4_LINUX_IPC_FLAGS_VA: u32 = 0x50ac_1004;
pub const GR4_LINUX_IPC_MAGIC: u32 = 0x584c_3447; // "G4LX" LE
pub const GR4_LINUX_AF_REQUIRED_MASK: u32 = CFW_FLAG_MASTER_ARMED | (1 << 0);

/// `AP=6` RO executable region boundaries.
pub const AF_CAVE_B_VA: u32 = 0x5300_0d50;
pub const AF_CAVE_B_CAP: u32 = 0x0000_12b0;
pub const AF_CAVE_A_VA: u32 = 0x5300_2200;
pub const AF_CAVE_A_CAP: u32 = 0x0000_1e00;
pub const AF_RO_EXT_VA: u32 = 0x5441_0000;
pub const AF_RO_EXT_SIZE: u32 = 0x0003_0000;
pub const AF_HOOKS_RO_VA: u32 = 0x5441_0000;
pub const AF_HOOKS_RO_CAP: u32 = 0x0000_2000;
pub const AF_PYRAMID_RO_VA: u32 = 0x5441_2000;
pub const AF_PYRAMID_RO_CAP: u32 = 0x0000_4000;
pub const AF_HIL_RO_VA: u32 = 0x5441_6000;
pub const AF_HIL_RO_CAP: u32 = 0x0000_1000;
pub const AF_CDAF_RO_VA: u32 = 0x5441_7000;
pub const AF_CDAF_RO_CAP: u32 = 0x0000_3000;
pub const AF_TRACKER_RO_VA: u32 = 0x5441_a000;
pub const AF_TRACKER_RO_CAP: u32 = 0x0002_4000;
pub const AF_RO_GUARD_VA: u32 = 0x5443_e000;
pub const AF_RO_GUARD_CAP: u32 = 0x0000_2000;
/// `"G4AF"` LE tail magic stamped at `AF_RO_EXT + 0x2FFF8` before IEEE CRC-32.
pub const AF_RO_GUARD_TAIL_MAGIC: u32 = 0x4641_3447;

/// Mutable cached RW & pivot-stack regions (all outside `0x5900_0000..0x8000_0000`).
pub const AF_STATE_4K_VA: u32 = 0x58fe_0000;
pub const AF_STATE_4K_SIZE: u32 = 0x0000_1000;
pub const AF_HOOK_STATE_VA: u32 = 0x58fe_0080;
pub const AF_FRONTIER_STATE_VA: u32 = 0x58fe_0170;
pub const AF_TRACKER_STATE_VA: u32 = 0x58fe_0300;
pub const AF_CDAF_STATE_VA: u32 = 0x58fe_0e80;
pub const AF_TRACK_JMPBUF_VA: u32 = 0x58fe_0ec0;
pub const AF_TAIL_CANARY_VA: u32 = 0x58fe_0ff0;
pub const AF_STAGE_4K_VA: u32 = 0x58fe_1000;
pub const AF_STAGE_4K_SIZE: u32 = 0x0000_1000;
pub const AF_TRK_PIVOT_STK_VA: u32 = 0x58f5_8000;
pub const AF_TRK_PIVOT_STK_SIZE: u32 = 0x0001_8000; // 96 KiB
pub const AF_TRK_PIVOT_STK_TOP: u32 = 0x58f6_fff0;
pub const AF_TRK_PIVOT_CANARY: u32 = 0xa5c3_4f17;
pub const AF_PYR_PIVOT_STK_VA: u32 = 0x58ed_0000;
pub const AF_PYR_PIVOT_STK_SIZE: u32 = 0x0001_8000; // 96 KiB
pub const AF_PYR_PIVOT_STK_TOP: u32 = 0x58ee_7ff0;
pub const AF_PYR_PIVOT_CANARY: u32 = 0xa5c3_4f19;
pub const AF_HEADER_MAGIC: u32 = 0x4752_4146; // "GRAF"
pub const AF_TAIL_CANARY: [u32; 4] = [0xc4f1_5a01, 0xa7e2_9b02, 0x3d84_6c03, 0x5e19_f004];

/// Core 3 Linux `INITFS` `slram0` capacity & stock budget.
pub const GR4_SLRAM0_CAP_BYTES: usize = 31 * 1024 * 1024;
pub const GR4_STOCK_INITFS_BYTES: usize = 21_975_040;
pub const GR4_SLRAM0_SPARE_BYTES: usize = GR4_SLRAM0_CAP_BYTES - GR4_STOCK_INITFS_BYTES;
pub const GR4_AF_CAMD_INSTALL_BIN: &str = "/usr/bin/af-camd";
pub const GR4_AF_CAMD_INSTALL_WEIGHTS: &str = "/usr/share/gr4-cfw/person_head_nano_v1.q7";
pub const GR4_AF_CAMD_INSTALL_LAUNCHER: &str = "/usr/bin/gr4-af-camd-start.sh";
/// Stock NEON `memcpy` VA strictly forbidden inside `A7RTOS` AF caves.
pub const GR4_STOCK_NEON_MEMCPY_VA: u32 = 0x5315_7380;

/// AF hook rollout tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Gr4AfHunkTier {
    /// Core `A7RTOS` Tier A (enabled by default in `CFW_FLAG_AF_DEFAULT`).
    TierA,
    /// Core 3 Linux advisory Tier B bridge (enabled by default, sleeps when idle).
    TierB,
    /// Shared Tier A/B face/subject fusion (enabled by default).
    TierAB,
    /// Optional Stage-2 sensor-mode hook (default OFF, bench-verify).
    Optional,
}

/// One typed 4-byte ARM32 `BL` patch hunk (`P01`–`P23`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gr4AfPatchHunk {
    pub id: &'static str,
    pub slot: u8,
    pub name: &'static str,
    pub tier: Gr4AfHunkTier,
    pub enable_bit: u8,
    pub va: u32,
    pub orig_u32: u32,
    pub orig_sha256: &'static str,
    pub stock_target_va: u32,
    pub trampoline_va: u32,
    pub new_bl_u32: u32,
    pub tramp_beq_u32: u32,
    pub stock_callers: u8,
}

impl Gr4AfPatchHunk {
    pub const fn rtos_offset(&self) -> u32 {
        self.va - GR4_RTOS_LOAD_BASE
    }

    pub const fn container_offset(&self) -> u32 {
        self.rtos_offset() + GR4_RTOS_CONTAINER_OFFSET
    }

    pub const fn default_enabled(&self) -> bool {
        (CFW_FLAG_AF_DEFAULT & (1u32 << self.enable_bit)) != 0
    }

    pub const fn new_bl_bytes(&self) -> [u8; 4] {
        self.new_bl_u32.to_le_bytes()
    }
}

/// All 23 `v1.21-gr4.1` ARM32 4-byte `BL` patch hunks (`92 B` total `.text` delta).
pub const GR4_CFW_AF_HUNKS: [Gr4AfPatchHunk; 23] = [
    Gr4AfPatchHunk {
        id: "P01",
        slot: 0,
        name: "ZafSelectStack_BL",
        tier: Gr4AfHunkTier::TierA,
        enable_bit: 0,
        va: 0x5363_f6ec,
        orig_u32: 0xeb00_02f4,
        orig_sha256: "751abc89a517f73b3fc5fe83eb643594388f8852917bbfcd2119a4c21c19ba79",
        stock_target_va: 0x5364_02c4,
        trampoline_va: 0x5441_0000,
        new_bl_u32: 0xeb37_4243,
        tramp_beq_u32: 0x0ac8_c0ab,
        stock_callers: 1,
    },
    Gr4AfPatchHunk {
        id: "P02",
        slot: 1,
        name: "ZafEvalContrast_BL",
        tier: Gr4AfHunkTier::TierA,
        enable_bit: 1,
        va: 0x5363_e1f0,
        orig_u32: 0xebff_d80c,
        orig_sha256: "09cc8265903e24a5551ed563988ce6e188454e923773e29f40c1cba621bb5673",
        stock_target_va: 0x5363_4228,
        trampoline_va: 0x5441_0020,
        new_bl_u32: 0xeb37_478a,
        tramp_beq_u32: 0x0ac8_907c,
        stock_callers: 1,
    },
    Gr4AfPatchHunk {
        id: "P03",
        slot: 2,
        name: "ZafCorrRun_BL",
        tier: Gr4AfHunkTier::TierA,
        enable_bit: 2,
        va: 0x5363_e730,
        orig_u32: 0xebff_d9b3,
        orig_sha256: "66adc6104c277899658f26519a2f3e092753d2ebc34d803e6d89070a9a88ef18",
        stock_target_va: 0x5363_4e04,
        trampoline_va: 0x5441_0040,
        new_bl_u32: 0xeb37_4642,
        tramp_beq_u32: 0x0ac8_936b,
        stock_callers: 1,
    },
    Gr4AfPatchHunk {
        id: "P04",
        slot: 3,
        name: "ZafPreSlew_BL",
        tier: Gr4AfHunkTier::TierA,
        enable_bit: 3,
        va: 0x5362_3338,
        orig_u32: 0xebff_fe20,
        orig_sha256: "043d7c746fbd764db129a0ddeb62e8d5b6162f43e975e373ebd9bc614cfdd9b4",
        stock_target_va: 0x5362_2bc0,
        trampoline_va: 0x5441_0060,
        new_bl_u32: 0xeb37_b348,
        tramp_beq_u32: 0x0ac8_4ad2,
        stock_callers: 1,
    },
    Gr4AfPatchHunk {
        id: "P05",
        slot: 4,
        name: "CafInit_BL",
        tier: Gr4AfHunkTier::TierA,
        enable_bit: 4,
        va: 0x5362_68f4,
        orig_u32: 0xebff_f1e7,
        orig_sha256: "c64a164d3724244d71de62b054b02631805460cfe9e6693f852e9b20a316bf99",
        stock_target_va: 0x5362_3098,
        trampoline_va: 0x5441_0080,
        new_bl_u32: 0xeb37_a5e1,
        tramp_beq_u32: 0x0ac8_4c00,
        stock_callers: 1,
    },
    Gr4AfPatchHunk {
        id: "P06",
        slot: 5,
        name: "CafScanning_BL",
        tier: Gr4AfHunkTier::TierA,
        enable_bit: 5,
        va: 0x5362_6974,
        orig_u32: 0xebff_eb78,
        orig_sha256: "98ef6090b5d053cbe27ea460c8a3139f79f526e7fcf03138c2b17993f76c6298",
        stock_target_va: 0x5362_175c,
        trampoline_va: 0x5441_00a0,
        new_bl_u32: 0xeb37_a5c9,
        tramp_beq_u32: 0x0ac8_45a9,
        stock_callers: 1,
    },
    Gr4AfPatchHunk {
        id: "P07",
        slot: 6,
        name: "CafPeakReturn_BL",
        tier: Gr4AfHunkTier::TierA,
        enable_bit: 6,
        va: 0x5362_68e8,
        orig_u32: 0xebff_fedf,
        orig_sha256: "7524de33d9376415124e5a511f78b011697f846f4fe48802d6a1a9ce8c258c87",
        stock_target_va: 0x5362_646c,
        trampoline_va: 0x5441_00c0,
        new_bl_u32: 0xeb37_a5f4,
        tramp_beq_u32: 0x0ac8_58e5,
        stock_callers: 1,
    },
    Gr4AfPatchHunk {
        id: "P08",
        slot: 7,
        name: "CafWobbleTick_BL",
        tier: Gr4AfHunkTier::TierA,
        enable_bit: 7,
        va: 0x5362_6cd8,
        orig_u32: 0xebff_ff44,
        orig_sha256: "39b90823bccfd36377811b6e8b9d6e0b3ed437b3d2841e9423c203325eecbea9",
        stock_target_va: 0x5362_69f0,
        trampoline_va: 0x5441_00e0,
        new_bl_u32: 0xeb37_a500,
        tramp_beq_u32: 0x0ac8_5a3e,
        stock_callers: 1,
    },
    Gr4AfPatchHunk {
        id: "P09",
        slot: 8,
        name: "CafWobbleStep_BL",
        tier: Gr4AfHunkTier::TierA,
        enable_bit: 8,
        va: 0x5362_6a44,
        orig_u32: 0xebff_e31f,
        orig_sha256: "b3e813c72c10540aa4f8be680513eec11d5ccfc833103f386885df6fa9c6696b",
        stock_target_va: 0x5361_f6c8,
        trampoline_va: 0x5441_0100,
        new_bl_u32: 0xeb37_a5ad,
        tramp_beq_u32: 0x0ac8_3d6c,
        stock_callers: 1,
    },
    Gr4AfPatchHunk {
        id: "P10",
        slot: 9,
        name: "AfcRetrigger_BL",
        tier: Gr4AfHunkTier::TierA,
        enable_bit: 9,
        va: 0x5362_2a0c,
        orig_u32: 0xebff_c92c,
        orig_sha256: "c602792d634658a95a160ddada367a995a9da2b9da66531610c3f1c44a7dec97",
        stock_target_va: 0x5361_4ec4,
        trampoline_va: 0x5441_0120,
        new_bl_u32: 0xeb37_b5c3,
        tramp_beq_u32: 0x0ac8_1363,
        stock_callers: 1,
    },
    Gr4AfPatchHunk {
        id: "P11",
        slot: 10,
        name: "OtherafSnap_BL",
        tier: Gr4AfHunkTier::TierA,
        enable_bit: 10,
        va: 0x5363_3fc4,
        orig_u32: 0xebff_fe73,
        orig_sha256: "660ae307b7bbf0fd594eb6468254734e0c9a955773b9c4d7fcb1d3b5cd796716",
        stock_target_va: 0x5363_3998,
        trampoline_va: 0x5441_0140,
        new_bl_u32: 0xeb37_705d,
        tramp_beq_u32: 0x0ac8_8e10,
        stock_callers: 1,
    },
    Gr4AfPatchHunk {
        id: "P12",
        slot: 11,
        name: "AlcMoveFocus_Submit_BL",
        tier: Gr4AfHunkTier::TierA,
        enable_bit: 11,
        va: 0x5360_e330,
        orig_u32: 0xeb0d_10e7,
        orig_sha256: "61082c18e4e96366320d1f848c437b1894a88200c2885131e06fd445d87e3173",
        stock_target_va: 0x5395_26d4,
        trampoline_va: 0x5441_0160,
        new_bl_u32: 0xeb38_078a,
        tramp_beq_u32: 0x0ad5_0957,
        stock_callers: 34,
    },
    Gr4AfPatchHunk {
        id: "P13",
        slot: 12,
        name: "AlcMoveFocus2_Submit_BL",
        tier: Gr4AfHunkTier::TierA,
        enable_bit: 11,
        va: 0x5360_e390,
        orig_u32: 0xeb0d_10cf,
        orig_sha256: "8bdaeae7ada9d5c7ccfda431d840e01fd2e2fe6b5b3b165318f61d8a281cfda9",
        stock_target_va: 0x5395_26d4,
        trampoline_va: 0x5441_0180,
        new_bl_u32: 0xeb38_077a,
        tramp_beq_u32: 0x0ad5_094f,
        stock_callers: 34,
    },
    Gr4AfPatchHunk {
        id: "P14",
        slot: 13,
        name: "AlcMoveFocus3_Submit_BL",
        tier: Gr4AfHunkTier::TierA,
        enable_bit: 11,
        va: 0x5360_e3fc,
        orig_u32: 0xeb0d_10b4,
        orig_sha256: "9630e7ee7a305f8f86e7100e105a8a7c0553f707c1401801e13058d8b65932f9",
        stock_target_va: 0x5395_26d4,
        trampoline_va: 0x5441_01a0,
        new_bl_u32: 0xeb38_0767,
        tramp_beq_u32: 0x0ad5_0947,
        stock_callers: 34,
    },
    Gr4AfPatchHunk {
        id: "P15",
        slot: 14,
        name: "AlcStopFocus_Ctrl_BL",
        tier: Gr4AfHunkTier::TierA,
        enable_bit: 11,
        va: 0x5360_e4a4,
        orig_u32: 0xeb0d_1b96,
        orig_sha256: "d9e29841a748d3a786ee12130c4cd675fa353a3c88d60383d7e8783c9dcc19c1",
        stock_target_va: 0x5395_5304,
        trampoline_va: 0x5441_01c0,
        new_bl_u32: 0xeb38_0745,
        tramp_beq_u32: 0x0ad5_144b,
        stock_callers: 17,
    },
    Gr4AfPatchHunk {
        id: "P16",
        slot: 15,
        name: "AlcSetCtrlMode_Ctrl_BL",
        tier: Gr4AfHunkTier::TierA,
        enable_bit: 11,
        va: 0x5360_e6e8,
        orig_u32: 0xeb0d_1b05,
        orig_sha256: "47aac1ea15975ed1fe55509cfeb1b9773db180a020e694fe506fd3f7ddba4a3c",
        stock_target_va: 0x5395_5304,
        trampoline_va: 0x5441_01e0,
        new_bl_u32: 0xeb38_06bc,
        tramp_beq_u32: 0x0ad5_1443,
        stock_callers: 17,
    },
    Gr4AfPatchHunk {
        id: "P17",
        slot: 16,
        name: "AlcChangeSpeed_Ctrl_BL",
        tier: Gr4AfHunkTier::TierA,
        enable_bit: 11,
        va: 0x5360_e4d8,
        orig_u32: 0xeb0d_1b89,
        orig_sha256: "07c2d818d27744c4ea0db400837aab075f26d46ba5277779f9ea2f0738996ed9",
        stock_target_va: 0x5395_5304,
        trampoline_va: 0x5441_0200,
        new_bl_u32: 0xeb38_0748,
        tramp_beq_u32: 0x0ad5_143b,
        stock_callers: 17,
    },
    Gr4AfPatchHunk {
        id: "P18",
        slot: 17,
        name: "SmallYcc_BL",
        tier: Gr4AfHunkTier::TierB,
        enable_bit: 12,
        va: 0x5366_57c4,
        orig_u32: 0xebff_e5b2,
        orig_sha256: "8ca56da24989f204ce454182db72e4454674113d2357834b909c3a0baf8b7a56",
        stock_target_va: 0x5365_ee94,
        trampoline_va: 0x5441_0220,
        new_bl_u32: 0xeb36_aa95,
        tramp_beq_u32: 0x0ac9_3b17,
        stock_callers: 1,
    },
    Gr4AfPatchHunk {
        id: "P19",
        slot: 18,
        name: "TrackObj_Track_BL",
        tier: Gr4AfHunkTier::TierA,
        enable_bit: 13,
        va: 0x538e_91f8,
        orig_u32: 0xebff_fe5f,
        orig_sha256: "3df3ba46321dd81f6d831f22ecae7bd57ecc2f0d805daa9a27e2eadda3bbfa02",
        stock_target_va: 0x538e_8b7c,
        trampoline_va: 0x5441_0240,
        new_bl_u32: 0xeb2c_9c10,
        tramp_beq_u32: 0x0ad3_6249,
        stock_callers: 1,
    },
    Gr4AfPatchHunk {
        id: "P20",
        slot: 19,
        name: "GetSerchMainFace_BL",
        tier: Gr4AfHunkTier::TierAB,
        enable_bit: 14,
        va: 0x5389_6f94,
        orig_u32: 0xebff_fcff,
        orig_sha256: "557b8027540bcbb50cbe0cd5ba3ec4f78269096d98b145d4be39e904f49d4f8f",
        stock_target_va: 0x5389_6398,
        trampoline_va: 0x5441_0260,
        new_bl_u32: 0xeb2d_e4b1,
        tramp_beq_u32: 0x0ad2_1848,
        stock_callers: 1,
    },
    Gr4AfPatchHunk {
        id: "P21",
        slot: 20,
        name: "H2_ZafGate1_BL",
        tier: Gr4AfHunkTier::Optional,
        enable_bit: 15,
        va: 0x5367_4ff8,
        orig_u32: 0xeb08_3740,
        orig_sha256: "e2365c16a025dc484e8e691de571d5077031f1f5aa96448712f10ec4e88f2b9a",
        stock_target_va: 0x5388_2d00,
        trampoline_va: 0x5441_0280,
        new_bl_u32: 0xeb36_6ca0,
        tramp_beq_u32: 0x0ad1_ca9a,
        stock_callers: 14,
    },
    Gr4AfPatchHunk {
        id: "P22",
        slot: 21,
        name: "H2_ZafGate2_BL",
        tier: Gr4AfHunkTier::Optional,
        enable_bit: 15,
        va: 0x5365_bf48,
        orig_u32: 0xeb08_9b6c,
        orig_sha256: "227ddb7d83feb12f84d46f2accae05693eb90c89d5d1d08e8ff7baec6a8d36b1",
        stock_target_va: 0x5388_2d00,
        trampoline_va: 0x5441_02a0,
        new_bl_u32: 0xeb36_d0d4,
        tramp_beq_u32: 0x0ad1_ca92,
        stock_callers: 14,
    },
    Gr4AfPatchHunk {
        id: "P23",
        slot: 22,
        name: "H9_LvcRevert_BL",
        tier: Gr4AfHunkTier::Optional,
        enable_bit: 16,
        va: 0x5365_3ea8,
        orig_u32: 0xebff_fec8,
        orig_sha256: "ff68111567adeb82f21e05549af124c0af4d8834f4e85c3b15263725b92cfb2a",
        stock_target_va: 0x5365_39d0,
        trampoline_va: 0x5441_02c0,
        new_bl_u32: 0xeb36_f104,
        tramp_beq_u32: 0x0ac9_0dbe,
        stock_callers: 2,
    },
];

/// Named half-open VA range `[start, end)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AfVaRegion {
    pub name: &'static str,
    pub start: u32,
    pub end: u32,
}

/// All AF-owned RO, RW, and IPC regions (excluding shared `CFW_KILLSW`).
pub const GR4_CFW_AF_REGIONS: [AfVaRegion; 15] = [
    AfVaRegion {
        name: "IPC_H11_TX",
        start: 0x50ac_0000,
        end: 0x50ac_0100,
    },
    AfVaRegion {
        name: "IPC_H11_RX",
        start: 0x50ac_0100,
        end: 0x50ac_0200,
    },
    AfVaRegion {
        name: "IPC_HIL_MBOX",
        start: 0x50ac_0200,
        end: 0x50ac_1000,
    },
    AfVaRegion {
        name: "CAVE_B",
        start: 0x5300_0d50,
        end: 0x5300_2000,
    },
    AfVaRegion {
        name: "CAVE_A",
        start: 0x5300_2200,
        end: 0x5300_4000,
    },
    AfVaRegion {
        name: "HOOKS_RO_EXT",
        start: 0x5441_0000,
        end: 0x5441_2000,
    },
    AfVaRegion {
        name: "PYRAMID_RO_EXT",
        start: 0x5441_2000,
        end: 0x5441_6000,
    },
    AfVaRegion {
        name: "HIL_RO_EXT",
        start: 0x5441_6000,
        end: 0x5441_7000,
    },
    AfVaRegion {
        name: "AF_CDAF_RO_EXT",
        start: 0x5441_7000,
        end: 0x5441_a000,
    },
    AfVaRegion {
        name: "TRACKER_RO_EXT",
        start: 0x5441_a000,
        end: 0x5443_e000,
    },
    AfVaRegion {
        name: "AF_RO_GUARD",
        start: 0x5443_e000,
        end: 0x5444_0000,
    },
    AfVaRegion {
        name: "PYR_PIVOT_STK",
        start: 0x58ed_0000,
        end: 0x58ee_8000,
    },
    AfVaRegion {
        name: "TRK_PIVOT_STK",
        start: 0x58f5_8000,
        end: 0x58f7_0000,
    },
    AfVaRegion {
        name: "AF_STATE_4K",
        start: 0x58fe_0000,
        end: 0x58fe_1000,
    },
    AfVaRegion {
        name: "AF_STAGE_4K",
        start: 0x58fe_1000,
        end: 0x58fe_2000,
    },
];

/// Sibling-reserved & fenced VA regions that AF must never overlap.
pub const GR4_CFW_AF_EXCLUDED_REGIONS: [AfVaRegion; 10] = [
    AfVaRegion {
        name: "LINUX_IPC_RSV",
        start: 0x50ac_1000,
        end: 0x50ac_2000,
    },
    AfVaRegion {
        name: "VECTORS_RESET",
        start: 0x5300_0000,
        end: 0x5300_0d50,
    },
    AfVaRegion {
        name: "CAVE_GAP_GUARD",
        start: 0x5300_2000,
        end: 0x5300_2200,
    },
    AfVaRegion {
        name: "L1_MMU_TABLE",
        start: 0x5300_4000,
        end: 0x5300_8000,
    },
    AfVaRegion {
        name: "RO_EXT_PAD",
        start: 0x5440_ce00,
        end: 0x5440_f000,
    },
    AfVaRegion {
        name: "CFW_HDR_FW1",
        start: 0x5440_f000,
        end: 0x5441_0000,
    },
    AfVaRegion {
        name: "UI_RO_EXT_RSV",
        start: 0x5444_0000,
        end: 0x5445_0000,
    },
    AfVaRegion {
        name: "BATT_RO_EXT_RSV",
        start: 0x5445_0000,
        end: 0x5446_0000,
    },
    AfVaRegion {
        name: "FW1_UI_BATT_RW",
        start: 0x58fe_2000,
        end: 0x58fe_4000,
    },
    AfVaRegion {
        name: "NAMED_DRAM_POOLS",
        start: 0x5900_0000,
        end: 0x8000_0000,
    },
];

/// Returns `true` iff `CFW_KILLSW` authorizes AF hook `bit` (`0..=19`).
pub const fn cfw_af_hook_armed(magic: u32, flags: u32, fault: u32, bit: u8) -> bool {
    if bit > 19 || magic != CFW_BOOT_MAGIC || fault != 0 {
        return false;
    }
    let need = CFW_FLAG_MASTER_ARMED | CFW_FLAG_AF_FENCE | (1u32 << bit);
    (flags & need) == need
}

/// Pure `#![no_std]` IEEE 802.3 CRC-32 (`0xEDB8_8320`) used for `AF_RO_GUARD`.
pub fn ieee_crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

#[cfg(feature = "std")]
mod host {
    use super::*;
    use crate::targets::ricoh_gr4::{
        inspect_elf32_sections, GR4_NAMED_POOLS_END_VA, GR4_NAMED_POOLS_START_VA,
    };
    use crate::{find_tool, hex_sha256, parse_cave_nm_symbols, run_checked, CaveBuildError};
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    /// One compiled & audited `A7RTOS` ELF receipt.
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    pub struct AfElfAudit {
        pub name: String,
        pub sha256: String,
        pub rw_bytes: u64,
        pub reloc_sections: usize,
        pub undef_symbols: usize,
        pub vfp_neon_insns: usize,
        pub unknown_insns: usize,
        pub slice_index_fail_syms: usize,
        pub stock_neon_memcpy_refs: usize,
        pub forbidden_rw_syms: usize,
    }

    /// Compiled & audited `v1.21-gr4.1` `A7RTOS` AF patch pack.
    #[derive(Debug, Clone)]
    pub struct CompiledGr4CfwAfPack {
        pub cave_b: Vec<u8>,
        pub cave_a: Vec<u8>,
        pub hooks_ro: Vec<u8>,
        pub pyramid_ro: Vec<u8>,
        pub af_cdaf_ro: Vec<u8>,
        pub tracker_ro: Vec<u8>,
        pub af_ro_ext: Vec<u8>,
        pub tail_crc32: u32,
        pub af_ro_ext_sha256: String,
        pub symbols: BTreeMap<String, u32>,
        pub audits: Vec<AfElfAudit>,
    }

    impl CompiledGr4CfwAfPack {
        pub fn symbol_va(&self, name: &str) -> Result<u32, CaveBuildError> {
            self.symbols
                .get(name)
                .copied()
                .ok_or_else(|| CaveBuildError::AuditFailed {
                    artifact: GR4_CFW_AF_PACK_ID.to_owned(),
                    reason: format!("missing symbol `{name}`"),
                })
        }
    }

    /// Compiled & audited Core 3 Linux static ARMv7 NEON `af-camd` bundle.
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    pub struct CompiledGr4AfCamd {
        pub bin_path: PathBuf,
        pub bin_bytes: usize,
        pub bin_sha256: String,
        pub weights_path: PathBuf,
        pub weights_bytes: usize,
        pub launcher_path: PathBuf,
        pub launcher_bytes: usize,
        pub total_initfs_delta_bytes: usize,
        pub pl0_cntpct_mrrc_count: usize,
    }

    /// Directory holding `fw/hooks/ricoh-gr-iv/af/`.
    pub fn gr4_cfw_af_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("ricoh-gr-iv/af")
    }

    /// Idempotent, fail-closed `etc/rc.local` transform inserting the
    /// conditional `gr4-af-camd-start.sh` hook immediately after `/tmp/mounted`.
    pub fn transform_rc_local_for_af_camd(rc_local: &str) -> Result<String, CaveBuildError> {
        const MARKER: &str = "# gr4-cfw-af: conditional Tier-B af-camd (G4LX 0x50AC1000 b31|b0)";
        const HOOK_LINE: &str =
            "[ -x /usr/bin/gr4-af-camd-start.sh ] && /usr/bin/gr4-af-camd-start.sh || true";
        // When composed after `ricoh_gr4_cfw_ui::transform_rc_local` (canonical
        // order `UI -> BATT -> AF -> WIFI`), the stock `/tmp/mounted` poll is
        // wrapped in a `GR4_UI_T2` `if/else/fi` block; insert AFTER its closing
        // `fi` so `af-camd` still runs when `ui=0, af=1`.
        const UI_MOUNTED_BLOCK: &str = "\
if [ \"$GR4_UI_T2\" = \"1\" ]; then
    until [ -f \"/tmp/mounted\" ]; do usleep 10000; done
else
    until [ -f \"/tmp/mounted\" ]; do usleep 100000; done
fi";
        if rc_local.contains(MARKER) {
            return Ok(rc_local.to_owned());
        }
        if let Some(pos) = rc_local.find(UI_MOUNTED_BLOCK) {
            let end = pos + UI_MOUNTED_BLOCK.len();
            let mut out =
                String::with_capacity(rc_local.len() + MARKER.len() + HOOK_LINE.len() + 4);
            out.push_str(&rc_local[..end]);
            out.push('\n');
            out.push_str(MARKER);
            out.push('\n');
            out.push_str(HOOK_LINE);
            if !rc_local[end..].starts_with('\n') {
                out.push('\n');
            }
            out.push_str(&rc_local[end..]);
            return Ok(out);
        }
        let mut out = String::with_capacity(rc_local.len() + MARKER.len() + HOOK_LINE.len() + 4);
        let mut inserted = false;
        for line in rc_local.split_inclusive('\n') {
            out.push_str(line);
            let is_top_level = !line.starts_with([' ', '\t', '#']);
            if !inserted && is_top_level && line.contains("/tmp/mounted") {
                if !line.ends_with('\n') {
                    out.push('\n');
                }
                out.push_str(MARKER);
                out.push('\n');
                out.push_str(HOOK_LINE);
                out.push('\n');
                inserted = true;
            }
        }
        if !inserted {
            return Err(CaveBuildError::InvalidLayout {
                reason: "etc/rc.local missing top-level `/tmp/mounted` anchor line".into(),
            });
        }
        Ok(out)
    }

    fn is_vfp_or_neon_mnemonic(line: &str) -> bool {
        let Some((_lhs, rhs)) = line.split_once('\t') else {
            return false;
        };
        let rest = rhs.trim_start();
        let mut toks = rest.split_whitespace();
        let Some(mnem) = toks.next() else {
            return false;
        };
        let m = mnem.to_ascii_lowercase();
        if m.starts_with('v') && m.len() >= 2 && m.as_bytes()[1].is_ascii_alphabetic() {
            return true;
        }
        if matches!(
            m.as_str(),
            "fmrx" | "fmxr" | "flds" | "fsts" | "fldd" | "fstd"
        ) {
            return true;
        }
        if matches!(
            m.as_str(),
            "mcr" | "mcr2" | "mrc" | "mrc2" | "ldc" | "ldc2" | "stc" | "stc2"
        ) {
            if let Some(cp) = toks.next() {
                let cp = cp.trim_end_matches(',').to_ascii_lowercase();
                if cp == "p10" || cp == "p11" {
                    return true;
                }
            }
        }
        false
    }

    fn audit_af_elf(
        objdump: &Path,
        nm: &Path,
        elf_path: &Path,
        name: &str,
        symbols_out: &mut BTreeMap<String, u32>,
    ) -> Result<AfElfAudit, CaveBuildError> {
        let bytes = fs::read(elf_path).map_err(|source| CaveBuildError::Io {
            program: elf_path.display().to_string(),
            source,
        })?;
        let (rw_bytes, reloc_sections) = inspect_elf32_sections(&bytes, name)?;

        let mut nm_cmd = Command::new(nm);
        nm_cmd.arg(elf_path);
        let nm_out = run_checked(&mut nm_cmd, "llvm-nm (gr4_cfw_af)")?;
        let mut undef_symbols = 0usize;
        let mut slice_index_fail_syms = 0usize;
        let mut forbidden_rw_syms = 0usize;
        for line in nm_out.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.first() == Some(&"U") || parts.get(1) == Some(&"U") {
                undef_symbols += 1;
            }
            if let Some(sym) = parts.last() {
                if sym.contains("slice_index_fail") {
                    slice_index_fail_syms += 1;
                }
            }
            if parts.len() >= 3 && matches!(parts[1], "A" | "a" | "B" | "b" | "D" | "d") {
                if let Ok(va) = u32::from_str_radix(parts[0], 16) {
                    if (GR4_NAMED_POOLS_START_VA..GR4_NAMED_POOLS_END_VA).contains(&va) {
                        forbidden_rw_syms += 1;
                    }
                    symbols_out.insert(parts[2].to_owned(), va);
                }
            }
        }
        for (k, v) in parse_cave_nm_symbols(&nm_out) {
            symbols_out.insert(k, v);
        }

        let mut dis_cmd = Command::new(objdump);
        dis_cmd
            .args(["-d", "--triple=armv7a-none-eabi", "--mcpu=cortex-a7"])
            .arg(elf_path);
        let dis_out = run_checked(&mut dis_cmd, "llvm-objdump (gr4_cfw_af)")?;
        let mut vfp_neon_insns = 0usize;
        let mut unknown_insns = 0usize;
        let mut stock_neon_memcpy_refs = 0usize;
        for line in dis_out.lines() {
            if line.contains("<unknown>") {
                unknown_insns += 1;
            }
            if is_vfp_or_neon_mnemonic(line) {
                vfp_neon_insns += 1;
            }
            if line.to_ascii_lowercase().contains("53157380") {
                stock_neon_memcpy_refs += 1;
            }
        }

        let audit = AfElfAudit {
            name: name.to_owned(),
            sha256: hex_sha256(&bytes),
            rw_bytes,
            reloc_sections,
            undef_symbols,
            vfp_neon_insns,
            unknown_insns,
            slice_index_fail_syms,
            stock_neon_memcpy_refs,
            forbidden_rw_syms,
        };
        if rw_bytes != 0
            || reloc_sections != 0
            || undef_symbols != 0
            || vfp_neon_insns != 0
            || unknown_insns != 0
            || slice_index_fail_syms != 0
            || stock_neon_memcpy_refs != 0
            || forbidden_rw_syms != 0
        {
            return Err(CaveBuildError::AuditFailed {
                artifact: name.to_owned(),
                reason: format!("failed hard soft-float/ELF gate: {audit:?}"),
            });
        }
        Ok(audit)
    }

    fn verify_trampolines(af_ro_ext: &[u8]) -> Result<(), CaveBuildError> {
        if af_ro_ext.len() < AF_RO_EXT_SIZE as usize {
            return Err(CaveBuildError::AuditFailed {
                artifact: "af_ro_ext.bin".into(),
                reason: format!("shorter than AF_RO_EXT_SIZE: {}", af_ro_ext.len()),
            });
        }
        for h in &GR4_CFW_AF_HUNKS {
            let off = usize::from(h.slot) * 32;
            let w = |i: usize| {
                let s = &af_ro_ext[off + i * 4..off + i * 4 + 4];
                u32::from_le_bytes([s[0], s[1], s[2], s[3]])
            };
            let master_beq_imm =
                (h.stock_target_va.wrapping_sub(h.trampoline_va + 0x20) >> 2) & 0x00ff_ffff;
            let want_master_beq = 0x0a00_0000 | master_beq_imm;
            if (w(0), w(1), w(2), w(4), w(5), w(6))
                != (
                    0xe308_c4f8,     // movw r12, #0x84f8
                    0xe345_c505,     // movt r12, #0x5505
                    0xe59c_c000,     // ldr  r12, [r12]
                    h.tramp_beq_u32, // beq  stock_fn (Stage-0 / hook_bit fast exit)
                    0xe31c_0102,     // tst  r12, #0x80000000 (master bit 31)
                    want_master_beq, // beq  stock_fn
                )
            {
                return Err(CaveBuildError::AuditFailed {
                    artifact: "af_ro_ext.bin".into(),
                    reason: format!(
                        "{} trampoline slot drift (beq={:#010x}, w5={:#010x}, w6={:#010x})",
                        h.id,
                        w(4),
                        w(5),
                        w(6)
                    ),
                });
            }
            // w(7) must be an unconditional ARM32 branch `b <name>_chk` inside `af_ro_ext.bin`.
            let b_chk = w(7);
            if (b_chk & 0xff00_0000) != 0xea00_0000 {
                return Err(CaveBuildError::AuditFailed {
                    artifact: "af_ro_ext.bin".into(),
                    reason: format!("{} slot w(7) is not `b _chk`: {b_chk:#010x}", h.id),
                });
            }
            let rel_words = ((b_chk & 0x00ff_ffff) as i32) << 8 >> 8;
            let chk_va = (h.trampoline_va + 0x1c + 8).wrapping_add((rel_words * 4) as u32);
            let chk_off =
                chk_va
                    .checked_sub(AF_HOOKS_RO_VA)
                    .ok_or_else(|| CaveBuildError::AuditFailed {
                        artifact: "af_ro_ext.bin".into(),
                        reason: format!("{} _chk VA out of range: {chk_va:#010x}", h.id),
                    })? as usize;
            if chk_off + 17 * 4 > af_ro_ext.len() {
                return Err(CaveBuildError::AuditFailed {
                    artifact: "af_ro_ext.bin".into(),
                    reason: format!("{} _chk truncated at offset {chk_off:#x}", h.id),
                });
            }
            let cw = |idx: usize| -> u32 {
                let p = chk_off + idx * 4;
                u32::from_le_bytes([
                    af_ro_ext[p],
                    af_ro_ext[p + 1],
                    af_ro_ext[p + 2],
                    af_ro_ext[p + 3],
                ])
            };
            let bne_fault_imm =
                (h.stock_target_va.wrapping_sub(chk_va + 4 * 4 + 8) >> 2) & 0x00ff_ffff;
            let bne_magic_imm =
                (h.stock_target_va.wrapping_sub(chk_va + 12 * 4 + 8) >> 2) & 0x00ff_ffff;
            let want_chk: [u32; 16] = [
                0xe308_c4fc,                 // movw r12, #0x84fc
                0xe345_c505,                 // movt r12, #0x5505
                0xe59c_c000,                 // ldr  r12, [r12]
                0xe35c_0000,                 // cmp  r12, #0
                0x1a00_0000 | bne_fault_imm, // bne  stock_fn
                0xe308_c4f4,                 // movw r12, #0x84f4
                0xe345_c505,                 // movt r12, #0x5505
                0xe59c_c000,                 // ldr  r12, [r12]
                0xe22c_c447,                 // eor  r12, r12, #0x47000000
                0xe22c_c852,                 // eor  r12, r12, #0x00520000
                0xe22c_cb0d,                 // eor  r12, r12, #0x00003400 (0x0d ROR 22)
                0xe35c_0031,                 // cmp  r12, #0x31
                0x1a00_0000 | bne_magic_imm, // bne  stock_fn
                0xf57f_f05b,                 // dmb  ish
                0xe59f_c000,                 // ldr  r12, [pc, #0]
                0xe12f_ff1c,                 // bx   r12
            ];
            for (i, &want) in want_chk.iter().enumerate() {
                if cw(i) != want {
                    return Err(CaveBuildError::AuditFailed {
                        artifact: "af_ro_ext.bin".into(),
                        reason: format!(
                            "{} _chk[{i}] drift: got={:#010x} want={want:#010x}",
                            h.id,
                            cw(i)
                        ),
                    });
                }
            }
            let want_thumb = u32::from(h.id != "P19");
            if (cw(16) & 1) != want_thumb {
                return Err(CaveBuildError::AuditFailed {
                    artifact: "af_ro_ext.bin".into(),
                    reason: format!("{} handler interwork bit mismatch: {:#010x}", h.id, cw(16)),
                });
            }
        }
        Ok(())
    }

    /// Loads and strictly audits an already-built `fw/hooks/ricoh-gr-iv/af/build.sh`
    /// output directory.
    pub fn load_and_audit_gr4_cfw_af_pack(
        out_dir: &Path,
    ) -> Result<CompiledGr4CfwAfPack, CaveBuildError> {
        let objdump = find_tool(
            "llvm-objdump",
            "GR_LLVM_OBJDUMP",
            &["llvm-objdump-19", "llvm-objdump-18", "llvm-objdump"],
        )?;
        let nm = find_tool(
            "llvm-nm",
            "GR_LLVM_NM",
            &["llvm-nm-19", "llvm-nm-18", "llvm-nm"],
        )?;

        let mut symbols = BTreeMap::new();
        let mut audits = Vec::with_capacity(3);
        for elf_name in [
            "gr4_cfw_af_frontier.elf",
            "gr4_cfw_af_pyramid.elf",
            "gr4_cfw_af_ext.elf",
        ] {
            audits.push(audit_af_elf(
                &objdump,
                &nm,
                &out_dir.join(elf_name),
                elf_name,
                &mut symbols,
            )?);
        }

        let read_bin = |fname: &str, cap: u32| -> Result<Vec<u8>, CaveBuildError> {
            let p = out_dir.join(fname);
            let b = fs::read(&p).map_err(|source| CaveBuildError::Io {
                program: p.display().to_string(),
                source,
            })?;
            if b.is_empty() || b.len() > cap as usize {
                return Err(CaveBuildError::SizeOutOfBounds {
                    entry: fname.to_owned(),
                    size: b.len(),
                    max_size: cap,
                });
            }
            Ok(b)
        };

        let cave_b = read_bin("cave_b.bin", AF_CAVE_B_CAP)?;
        let cave_a = read_bin("cave_a.bin", AF_CAVE_A_CAP)?;
        let hooks_ro = read_bin("hooks_ro.bin", AF_HOOKS_RO_CAP)?;
        let pyramid_ro = read_bin("pyramid_ro.bin", AF_PYRAMID_RO_CAP)?;
        let af_cdaf_ro = read_bin("af_cdaf_ro.bin", AF_CDAF_RO_CAP)?;
        let tracker_ro = read_bin("tracker_ro.bin", AF_TRACKER_RO_CAP)?;
        let af_ro_ext = read_bin("af_ro_ext.bin", AF_RO_EXT_SIZE)?;
        if af_ro_ext.len() != AF_RO_EXT_SIZE as usize {
            return Err(CaveBuildError::AuditFailed {
                artifact: "af_ro_ext.bin".into(),
                reason: format!("expected {AF_RO_EXT_SIZE} B, got {}", af_ro_ext.len()),
            });
        }
        verify_trampolines(&af_ro_ext)?;

        let n = af_ro_ext.len();
        let magic = u32::from_le_bytes([
            af_ro_ext[n - 8],
            af_ro_ext[n - 7],
            af_ro_ext[n - 6],
            af_ro_ext[n - 5],
        ]);
        let tail_crc32 = u32::from_le_bytes([
            af_ro_ext[n - 4],
            af_ro_ext[n - 3],
            af_ro_ext[n - 2],
            af_ro_ext[n - 1],
        ]);
        let computed = ieee_crc32(&af_ro_ext[..n - 4]);
        if magic != AF_RO_GUARD_TAIL_MAGIC || tail_crc32 != computed {
            return Err(CaveBuildError::AuditFailed {
                artifact: "af_ro_ext.bin".into(),
                reason: format!(
                    "tail guard mismatch: magic={magic:#010x} crc={tail_crc32:#010x} expected={computed:#010x}"
                ),
            });
        }

        if symbols.get("g_gr4_hook_state").copied() != Some(AF_HOOK_STATE_VA) {
            return Err(CaveBuildError::AuditFailed {
                artifact: "gr4_cfw_af_ext.elf".into(),
                reason: format!(
                    "g_gr4_hook_state={:?}, expected {AF_HOOK_STATE_VA:#010x}",
                    symbols.get("g_gr4_hook_state")
                ),
            });
        }

        let af_ro_ext_sha256 = hex_sha256(&af_ro_ext);
        Ok(CompiledGr4CfwAfPack {
            cave_b,
            cave_a,
            hooks_ro,
            pyramid_ro,
            af_cdaf_ro,
            tracker_ro,
            af_ro_ext,
            tail_crc32,
            af_ro_ext_sha256,
            symbols,
            audits,
        })
    }

    /// Reproducibly builds and audits the complete `v1.21-gr4.1` `A7RTOS` AF
    /// patch pack via `fw/hooks/ricoh-gr-iv/af/build.sh`.
    pub fn build_gr4_cfw_af_pack() -> Result<CompiledGr4CfwAfPack, CaveBuildError> {
        let work = tempfile::tempdir().map_err(|source| CaveBuildError::Io {
            program: "tempdir".into(),
            source,
        })?;
        build_gr4_cfw_af_pack_into(work.path())
    }

    /// Builds and audits the `A7RTOS` AF patch pack into `out_dir`.
    pub fn build_gr4_cfw_af_pack_into(
        out_dir: &Path,
    ) -> Result<CompiledGr4CfwAfPack, CaveBuildError> {
        let script = gr4_cfw_af_dir().join("build.sh");
        let mut cmd = Command::new("bash");
        cmd.arg(&script).arg(out_dir);
        run_checked(&mut cmd, "ricoh-gr-iv/af/build.sh")?;
        load_and_audit_gr4_cfw_af_pack(out_dir)
    }

    /// Builds and audits both the `A7RTOS` AF patch pack and the stripped
    /// Core 3 Linux ARMv7 NEON `af-camd` bundle (checking `0` PL0 `CNTPCT`
    /// `mrrc` instructions and `INITFS` `<= 31 MiB` `slram0` fit).
    pub fn build_gr4_af_camd_armv7(
        out_dir: &Path,
    ) -> Result<(CompiledGr4CfwAfPack, CompiledGr4AfCamd), CaveBuildError> {
        let script = gr4_cfw_af_dir().join("build.sh");
        let mut cmd = Command::new("bash");
        cmd.arg(&script).arg(out_dir).arg("--with-af-camd");
        run_checked(&mut cmd, "ricoh-gr-iv/af/build.sh --with-af-camd")?;
        let pack = load_and_audit_gr4_cfw_af_pack(out_dir)?;

        let objdump = find_tool(
            "llvm-objdump",
            "GR_LLVM_OBJDUMP",
            &["llvm-objdump-19", "llvm-objdump-18", "llvm-objdump"],
        )?;
        let unstripped = out_dir.join("af-camd.unstripped");
        let mut dis_cmd = Command::new(&objdump);
        dis_cmd
            .args([
                "-d",
                "--triple=armv7-unknown-linux-musleabihf",
                "--mcpu=cortex-a7",
            ])
            .arg(&unstripped);
        let dis_out = run_checked(&mut dis_cmd, "llvm-objdump (af-camd)")?;
        let pl0_cntpct_mrrc_count = dis_out
            .lines()
            .filter(|l| l.contains("mrrc") && l.contains("c14"))
            .count();
        if pl0_cntpct_mrrc_count != 0 {
            return Err(CaveBuildError::AuditFailed {
                artifact: "af-camd".into(),
                reason: format!("found {pl0_cntpct_mrrc_count} forbidden PL0 `mrrc ... c14` insns"),
            });
        }

        let bin_path = out_dir.join("af-camd");
        let weights_path = out_dir.join("person_head_nano_v1.q7");
        let launcher_path = out_dir.join("af_camd_rc_local.sh");
        let bin = fs::read(&bin_path).map_err(|source| CaveBuildError::Io {
            program: bin_path.display().to_string(),
            source,
        })?;
        let weights_bytes = fs::metadata(&weights_path)
            .map_err(|source| CaveBuildError::Io {
                program: weights_path.display().to_string(),
                source,
            })?
            .len() as usize;
        let launcher_bytes = fs::metadata(&launcher_path)
            .map_err(|source| CaveBuildError::Io {
                program: launcher_path.display().to_string(),
                source,
            })?
            .len() as usize;
        let total_initfs_delta_bytes = bin.len() + weights_bytes + launcher_bytes;
        if GR4_STOCK_INITFS_BYTES + total_initfs_delta_bytes > GR4_SLRAM0_CAP_BYTES {
            return Err(CaveBuildError::AuditFailed {
                artifact: "af-camd".into(),
                reason: format!(
                    "INITFS delta {total_initfs_delta_bytes} B exceeds slram0 spare {GR4_SLRAM0_SPARE_BYTES} B"
                ),
            });
        }

        Ok((
            pack,
            CompiledGr4AfCamd {
                bin_path,
                bin_bytes: bin.len(),
                bin_sha256: hex_sha256(&bin),
                weights_path,
                weights_bytes,
                launcher_path,
                launcher_bytes,
                total_initfs_delta_bytes,
                pl0_cntpct_mrrc_count,
            },
        ))
    }
}

#[cfg(feature = "std")]
pub use host::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_regions_and_hunks_are_pairwise_disjoint_and_clear_siblings() {
        for (i, a) in GR4_CFW_AF_REGIONS.iter().enumerate() {
            assert!(a.start < a.end, "empty region {}", a.name);
            for b in &GR4_CFW_AF_REGIONS[i + 1..] {
                assert!(
                    a.end <= b.start || b.end <= a.start,
                    "overlap {} vs {}",
                    a.name,
                    b.name
                );
            }
            for ex in &GR4_CFW_AF_EXCLUDED_REGIONS {
                assert!(
                    a.end <= ex.start || ex.end <= a.start,
                    "AF region {} overlaps excluded {}",
                    a.name,
                    ex.name
                );
            }
        }
        for (i, h) in GR4_CFW_AF_HUNKS.iter().enumerate() {
            assert_eq!(usize::from(h.slot), i);
            assert_eq!(h.va & 3, 0);
            assert_eq!(h.trampoline_va, AF_HOOKS_RO_VA + (i as u32) * 0x20);
            let bl_imm = (h.trampoline_va.wrapping_sub(h.va + 8) >> 2) & 0x00ff_ffff;
            assert_eq!(h.new_bl_u32, 0xeb00_0000 | bl_imm, "{}", h.id);
            let beq_imm =
                (h.stock_target_va.wrapping_sub(h.trampoline_va + 0x18) >> 2) & 0x00ff_ffff;
            assert_eq!(h.tramp_beq_u32, 0x0a00_0000 | beq_imm, "{}", h.id);
            let orig_imm = (h.stock_target_va.wrapping_sub(h.va + 8) >> 2) & 0x00ff_ffff;
            assert_eq!(h.orig_u32, 0xeb00_0000 | orig_imm, "{}", h.id);
            for other in &GR4_CFW_AF_HUNKS[i + 1..] {
                assert_ne!(h.va, other.va);
            }
        }
    }

    #[test]
    fn killswitch_predicate_requires_magic_master_fence_and_no_fault() {
        let ok = CFW_FLAG_MASTER_ARMED | CFW_FLAG_AF_DEFAULT;
        assert!(cfw_af_hook_armed(CFW_BOOT_MAGIC, ok, 0, 0));
        assert!(cfw_af_hook_armed(CFW_BOOT_MAGIC, ok, 0, 14));
        assert!(!cfw_af_hook_armed(CFW_BOOT_MAGIC, ok, 0, 15)); // H2 default OFF
        assert!(!cfw_af_hook_armed(0x3134_5247, ok, 0, 0)); // wrong magic
        assert!(!cfw_af_hook_armed(
            CFW_BOOT_MAGIC,
            ok & !CFW_FLAG_MASTER_ARMED,
            0,
            0
        ));
        assert!(!cfw_af_hook_armed(
            CFW_BOOT_MAGIC,
            ok & !CFW_FLAG_AF_FENCE,
            0,
            0
        ));
        assert!(!cfw_af_hook_armed(CFW_BOOT_MAGIC, ok, 1 << 3, 3));
        assert!(!cfw_af_hook_armed(CFW_BOOT_MAGIC, ok, CFW_FLAG_AF_FENCE, 3));
        assert!(!cfw_af_hook_armed(CFW_BOOT_MAGIC, ok, 1 << 20, 0)); // sibling UI fault disables AF
        assert!(!cfw_af_hook_armed(CFW_BOOT_MAGIC, ok, 0, 20)); // UI bit
    }

    #[cfg(feature = "std")]
    #[test]
    fn hunks_match_manifest_json_and_orig_sha256() {
        let raw = std::fs::read_to_string(gr4_cfw_af_dir().join("manifest.json")).unwrap();
        let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(v["pack_id"], GR4_CFW_AF_PACK_ID);
        assert_eq!(v["killswitch"]["magic_value"], "0x47523431");
        assert_eq!(v["linux_ipc_gate"]["magic_value"], "0x584c3447");
        let arr = v["hunks"].as_array().unwrap();
        assert_eq!(arr.len(), GR4_CFW_AF_HUNKS.len());
        for (h, j) in GR4_CFW_AF_HUNKS.iter().zip(arr.iter()) {
            assert_eq!(j["id"], h.id);
            assert_eq!(j["orig_sha256"], h.orig_sha256);
            assert_eq!(crate::hex_sha256(&h.orig_u32.to_le_bytes()), h.orig_sha256);
            assert_eq!(j["new_bl_u32"], format!("{:#010x}", h.new_bl_u32));
            assert_eq!(j["tramp_beq_u32"], format!("{:#010x}", h.tramp_beq_u32));
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn rc_local_transform_is_idempotent_and_fail_closed() {
        let sample = "#!/bin/sh\n# /tmp/mounted comment\n    ( until [ -f /tmp/mounted ]; do usleep 100000; done ) &\nuntil [ -f \"/tmp/mounted\" ]; do usleep 100000; done\nexit 0\n";
        let once = transform_rc_local_for_af_camd(sample).unwrap();
        let twice = transform_rc_local_for_af_camd(&once).unwrap();
        assert_eq!(once, twice);
        assert!(
            once.contains("until [ -f \"/tmp/mounted\" ]; do usleep 100000; done\n# gr4-cfw-af:")
        );

        // UI-wrapped `GR4_UI_T2` block: hook lands AFTER closing `fi`, not inside either branch.
        let ui_wrapped = "\
#!/bin/sh
if [ \"$GR4_UI_T2\" = \"1\" ]; then
    until [ -f \"/tmp/mounted\" ]; do usleep 10000; done
else
    until [ -f \"/tmp/mounted\" ]; do usleep 100000; done
fi
exit 0
";
        let ui_once = transform_rc_local_for_af_camd(ui_wrapped).unwrap();
        assert!(ui_once.contains("fi\n# gr4-cfw-af:"));
        assert_eq!(transform_rc_local_for_af_camd(&ui_once).unwrap(), ui_once);

        assert!(transform_rc_local_for_af_camd("#!/bin/sh\nexit 0\n").is_err());
    }

    #[cfg(all(feature = "std", unix))]
    #[test]
    fn af_camd_launcher_fails_closed_under_stock_rootfs_path() {
        use std::os::unix::fs::PermissionsExt;
        use std::process::Command;

        let src_path = gr4_cfw_af_dir().join("af_camd_rc_local.sh");
        let raw = std::fs::read_to_string(&src_path).unwrap();
        // Zero legacy `devmem` fallback (only `devmem2` exists in stock GR IV rootfs).
        for tok in raw.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
            assert_ne!(
                tok, "devmem",
                "af_camd_rc_local.sh must not reference devmem"
            );
        }
        assert!(raw.contains("/usr/bin/devmem2"));
        assert!(raw.contains("/tmp/startup_mode"));
        let syn = Command::new("sh")
            .arg("-n")
            .arg(&src_path)
            .status()
            .unwrap();
        assert!(syn.success(), "sh -n failed on af_camd_rc_local.sh");

        let td = tempfile::tempdir().unwrap();
        let root = td.path();
        let mounted = root.join("mounted");
        let startup_mode = root.join("startup_mode");
        let fake_camd = root.join("af-camd");
        let fake_weights = root.join("person_head_nano_v1.q7");
        let hits = root.join("hits.log");
        std::fs::write(&mounted, b"").unwrap();
        std::fs::write(&fake_weights, b"Q7").unwrap();
        std::fs::write(
            &fake_camd,
            format!("#!/bin/sh\necho \"$*\" >> \"{}\"\n", hits.display()),
        )
        .unwrap();
        std::fs::set_permissions(&fake_camd, std::fs::Permissions::from_mode(0o755)).unwrap();

        let script = root.join("launcher.sh");
        let patched = raw
            .replace("/tmp/mounted", &mounted.display().to_string())
            .replace("/tmp/startup_mode", &startup_mode.display().to_string())
            .replace("/usr/bin/af-camd", &fake_camd.display().to_string())
            .replace(
                "/usr/share/gr4-cfw/person_head_nano_v1.q7",
                &fake_weights.display().to_string(),
            )
            .replace("/run/af-camd", &root.join("no_run").display().to_string());
        std::fs::write(&script, patched).unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();

        // Build a restricted PATH with ONLY stock BusyBox applets (`sed`, `cat`) — zero `devmem`.
        let bin_no_dm = root.join("bin_no_dm");
        let bin_with_dm = root.join("bin_with_dm");
        std::fs::create_dir_all(&bin_no_dm).unwrap();
        std::fs::create_dir_all(&bin_with_dm).unwrap();
        for tool in ["sed", "cat"] {
            let real = ["/bin/", "/usr/bin/"]
                .iter()
                .map(|p| std::path::PathBuf::from(format!("{p}{tool}")))
                .find(|p| p.exists())
                .unwrap_or_else(|| panic!("missing host {tool}"));
            std::os::unix::fs::symlink(&real, bin_no_dm.join(tool)).unwrap();
            std::os::unix::fs::symlink(&real, bin_with_dm.join(tool)).unwrap();
        }
        let mock_dm = bin_with_dm.join("devmem2");

        let run_case = |path_dir: &std::path::Path, dm_body: Option<&str>| -> usize {
            let _ = std::fs::remove_file(&hits);
            if let Some(body) = dm_body {
                std::fs::write(&mock_dm, body).unwrap();
                std::fs::set_permissions(&mock_dm, std::fs::Permissions::from_mode(0o755)).unwrap();
            }
            let st = Command::new("/bin/sh")
                .arg(&script)
                .env_clear()
                .env("PATH", path_dir)
                .status()
                .unwrap();
            assert!(st.success(), "launcher must exit 0");
            // Wait briefly for backgrounded fake_camd if spawned.
            std::thread::sleep(std::time::Duration::from_millis(60));
            std::fs::read_to_string(&hits)
                .map(|s| s.lines().count())
                .unwrap_or(0)
        };

        // 1. Missing devmem2 -> fail closed (0 exec).
        assert_eq!(run_case(&bin_no_dm, None), 0);

        // 2. Stock GR IV `Read at address` format with zero magic -> 0 exec.
        assert_eq!(
            run_case(
                &bin_with_dm,
                Some("#!/bin/sh\necho 'Read at address  0x50AC1000 (0xb6f00000): 0x00000000'\n")
            ),
            0
        );

        // 3. `Value at address` format with zero magic -> 0 exec.
        assert_eq!(
            run_case(
                &bin_with_dm,
                Some("#!/bin/sh\necho 'Value at address 0x50AC1000 (0xb6f00000): 0x00000000'\n")
            ),
            0
        );

        // 4. Non-zero exit code from devmem2 (even with valid stdout) -> 0 exec.
        assert_eq!(
            run_case(
                &bin_with_dm,
                Some("#!/bin/sh\necho 'Read at address  0x50AC1000 (0xb6f00000): 0x584C3447'\nexit 1\n")
            ),
            0
        );

        // 5. Malformed output -> 0 exec.
        assert_eq!(
            run_case(&bin_with_dm, Some("#!/bin/sh\necho 'garbage'\n")),
            0
        );

        // 6. Valid magic, missing master or AF bit -> 0 exec.
        for bad_flags in ["0x00000001", "0x80000000", "0x80007FFE", "0x7FFFFFFF"] {
            let body = format!(
                "#!/bin/sh\ncase \"$1\" in\n  0x50ac1000) echo 'Read at address  0x50AC1000 (0xb6f00000): 0x584C3447' ;;\n  0x50ac1004) echo 'Read at address  0x50AC1004 (0xb6f00004): {bad_flags}' ;;\n  0x50ac1008) echo 'Read at address  0x50AC1008 (0xb6f00008): 0x7FFFFFFE' ;;\nesac\n"
            );
            assert_eq!(
                run_case(&bin_with_dm, Some(&body)),
                0,
                "bad_flags={bad_flags}"
            );
        }

        // 6b. Valid magic + flags, missing or mismatched 0x50ac1008 (~flags) guard -> 0 exec.
        for bad_guard in ["0x00000000", "0x80000001", "0x7FFFFFFF", "garbage"] {
            let body = format!(
                "#!/bin/sh\ncase \"$1\" in\n  0x50ac1000) echo 'Read at address  0x50AC1000 (0xb6f00000): 0x584C3447' ;;\n  0x50ac1004) echo 'Read at address  0x50AC1004 (0xb6f00004): 0x80000001' ;;\n  0x50ac1008) echo 'Read at address  0x50AC1008 (0xb6f00008): {bad_guard}' ;;\nesac\n"
            );
            assert_eq!(
                run_case(&bin_with_dm, Some(&body)),
                0,
                "bad_guard={bad_guard}"
            );
        }

        // 7. Valid magic + flags + ~flags guard (stock `Read at address` format), but restrict mode -> 0 exec.
        let valid_stock = "#!/bin/sh\ncase \"$1\" in\n  0x50ac1000) echo 'Read at address  0x50AC1000 (0xb6f00000): 0x584C3447' ;;\n  0x50ac1004) echo 'Read at address  0x50AC1004 (0xb6f00004): 0x80000001' ;;\n  0x50ac1008) echo 'Read at address  0x50AC1008 (0xb6f00008): 0x7FFFFFFE' ;;\nesac\n";
        std::fs::write(&startup_mode, b"restrict\n").unwrap();
        assert_eq!(run_case(&bin_with_dm, Some(valid_stock)), 0);

        // 8. Normal mode + valid `0x584C3447`, `0x80000001`, `~flags=0x7FFFFFFE` -> launches af-camd once!
        std::fs::write(&startup_mode, b"normal\n").unwrap();
        assert_eq!(run_case(&bin_with_dm, Some(valid_stock)), 1);
        let cmdline = std::fs::read_to_string(&hits).unwrap();
        assert!(cmdline.contains("--tier-b"));
        assert!(cmdline.contains("--exit-if-disabled"));

        // 9. Also works with `Value at address` format + lowercase hex + matching ~flags.
        let valid_val = "#!/bin/sh\ncase \"$1\" in\n  0x50ac1000) echo 'Value at address 0x50AC1000 (0xb6f00000): 0x584c3447' ;;\n  0x50ac1004) echo 'Value at address 0x50AC1004 (0xb6f00004): 0x80007fff' ;;\n  0x50ac1008) echo 'Value at address 0x50AC1008 (0xb6f00008): 0x7fff8000' ;;\nesac\n";
        assert_eq!(run_case(&bin_with_dm, Some(valid_val)), 1);
    }
}
