//! Pinned Ricoh GR IV (`KB636`, `v1.21` / `1.21.10.12`) container digests,
//! partition table geometry, silicon `RELC` envelope limits, L1 MMU / cave
//! bounds, and immutable recovery-cone + hardware-safety VA fences.
//!
//! Contains zero proprietary firmware bytes and zero debug unlock tokens.

use crate::targets::ricoh_gr::{PartitionKind, RTOS_LOAD_VA};
use serde::{Deserialize, Serialize};

/// Hard compile-time gate for staging a flashable custom `FWDC248B.BIN`.
///
/// Remains `false` until the populated patch set passes cold-emulation and
/// hardware readiness gates. `repack_and_verify_v121` remains callable in
/// memory for deterministic unit, real-firmware, and emulation verification.
pub const CFW_FLASH_STAGE_ENABLED: bool = false;

/// Official Ricoh GR IV (`KB636`) project/model ID (`636`).
pub const GR4_MODEL_ID: u16 = 0x027c;
/// Packed `model_id | (model_id << 16)` marker checked in header/footer/MCUs.
pub const GR4_MODEL_PAIR: u32 = 0x027c_027c;
/// Official Ricoh GR IV product number (`78560`).
pub const GR4_PRODUCT_NUM: u32 = 0x0001_32e0;
/// Official Ricoh GR IV `v1.21` numeric version word (`1.21.10.12`).
///
/// Must stay un-bumped so `FwUpdate::CheckVersion` (`new >= cur`) continues to
/// accept official stock `v1.21` `fwdc248b.bin` for one-step restore.
pub const GR4_VERSION_WORD: u32 = 0x0115_0a0c;
/// Official Ricoh GR IV `v1.21` version tuple.
pub const GR4_VERSION_TUPLE: [u8; 4] = [1, 21, 10, 12];
/// DSP version word stored in `variant[1]` (GR IV Monochrome, `1.11.10.5`).
pub const GR4_MONOCHROME_DSP_VERSION_WORD: u32 = 0x010b_0a05;
/// Stock `v1.21` build revision constant at outer header `+0x54`.
pub const GR4_BUILD_REVISION: u32 = 0x237a_47c2;
/// Number of 128-byte entries in the GR IV `v1.21` outer variant table.
pub const GR4_VARIANT_COUNT: usize = 3;
/// Total byte length of the 3-entry outer variant table (`3 * 0x80`).
pub const GR4_VARIANT_TABLE_LEN: usize = GR4_VARIANT_COUNT * 0x80;
/// Official microSD updater filename for `fw_type = 2`.
pub const GR4_PACKED_FILENAME: &str = "fwdc248b.bin";

/// Pinned official `gr4_v121.zip` byte length and SHA-256.
pub const STOCK_V121_ZIP_LEN: usize = 34_697_047;
pub const STOCK_V121_ZIP_SHA256: &str =
    "ace9fc65f6e4fa3b1096d590ba4bddad4f4814e075a4d85a973cb943f166da73";

/// Pinned official `fwdc248b.bin` (`v1.21`) byte length, SHA-256, and checksum.
pub const STOCK_V121_PACKED_LEN: usize = 38_917_288;
pub const STOCK_V121_PACKED_SHA256: &str =
    "bf4d6c35f6da1c16ed5f2943af570eab8fef326f7501a2b3ce5413fa55ec5c99";
pub const STOCK_V121_FILE_CHECKSUM: u32 = 0x2a35_339c;

/// Pinned unpacked `v1.21` partition stream byte length, SHA-256, and tail word.
pub const STOCK_V121_UNPACKED_LEN: usize = 69_638_884;
pub const STOCK_V121_UNPACKED_SHA256: &str =
    "38352e38a626e14f599cb3df740b115b515a05a3c6bf45de55fb70b06bdd0bdf";
pub const STOCK_V121_TAIL_CHECKSUM: u32 = 0x4c12_cde2;

/// Pinned stock `RTOS` payload SHA-256 (`21,024,256` B).
pub const STOCK_V121_RTOS_SHA256: &str =
    "23b992203f1afe23b7deebcec97a076a58714be5ea13143f74ff96c20851ef11";
/// Pinned stock `INITFS` full 4 KiB-padded partition SHA-256 (`21,975,040` B).
pub const STOCK_V121_INITFS_SHA256: &str =
    "2abd30be2abcc62248bb5cbb5757bb7541ea2287e757619b76bbf605e536058d";
/// Pinned stock `INITFS` SquashFS `bytes_used` length and SHA-256.
pub const STOCK_V121_INITFS_BYTES_USED: usize = 21_973_752;
pub const STOCK_V121_INITFS_BYTES_USED_SHA256: &str =
    "f298a8b602b98097cbdf3b3eac1e1dfb5c7d89683754b31ae74b9836e4424472";
/// Pinned stock `INITFS` inode count (`152` dir, `507` reg, `202` sym, `19` blk, `18` chr).
pub const STOCK_V121_INITFS_INODE_COUNT: u32 = 898;
/// Pinned stock `INITFS` creation timestamp (`mkfs_time`).
pub const STOCK_V121_INITFS_MKFS_TIME: u32 = 1_787_766_379;

/// Checksum value that causes `FwDecoder`, `CpuFwUpdate`, and `SricFwUpdate` to
/// skip additive-zero verification.
pub const CHECKSUM_SKIP_SENTINEL_ONES: u32 = 0xffff_ffff;
/// Additional inner `tail_ck` value that causes `FwDecoder` to skip verification.
pub const CHECKSUM_SKIP_SENTINEL_ZERO: u32 = 0x0000_0000;

/// `CPU` (Renesas RX) sub-MCU integrity offsets and stock checksum (big-endian).
pub const CPU_LEN: usize = 0x2_0000;
pub const CPU_MARKER_OFF_0: usize = 0x70;
pub const CPU_CHECKSUM_OFF: usize = 0x7c;
pub const CPU_MODEL_ID_OFF: usize = 0x80;
pub const CPU_MARKER_OFF_1: usize = 0x1_ffc0;
pub const CPU_STOCK_CHECKSUM_BE: u32 = 0xbb5a_0990;

/// `SRIC` (TMPM343 IBIS) sub-MCU integrity offsets and stock checksum (little-endian).
pub const SRIC_LEN: usize = 0x2_6000;
pub const SRIC_MODEL_PAIR_OFF: usize = 0x83d0;
pub const SRIC_STOCK_CHECKSUM_LE: u32 = 0x6d71_6a0d;

/// eMMC sector size in bytes.
pub const EMMC_SECTOR_BYTES: usize = 512;
/// `PARTPARA` layout constants (`u32 base_sec` + `32 * 16 B`).
pub const PARTPARA_BASE_SECTOR: u32 = 0x0600;
pub const PARTPARA_ENTRY_COUNT: usize = 32;
pub const PARTPARA_ENTRY_LEN: usize = 16;
pub const PARTPARA_LEN: usize = 4 + PARTPARA_ENTRY_COUNT * PARTPARA_ENTRY_LEN;
pub const PARTPARA_RTOS_INDEX: usize = 1;
pub const PARTPARA_INITFS_INDEX: usize = 6;
/// `PARTPARA[1]` (`RTOS`) reserved eMMC slot size (64 MiB).
pub const RTOS_PARTPARA_MAX_LEN: usize = 0x0400_0000;
/// `PARTPARA[6]` (`INITFS`) reserved eMMC slot size (128 MiB).
pub const INITFS_PARTPARA_MAX_LEN: usize = 0x0800_0000;
/// Hard Core 3 Linux `slram0` cap for `INITFS` (`0x4300_0000..0x44f0_0000`, 31 MiB).
pub const INITFS_SLRAM0_MAX_LEN: usize = 0x01f0_0000;
/// Required 4 KiB alignment for `INITFS` SquashFS partition images.
pub const INITFS_ALIGN_BYTES: usize = 4096;
/// Maximum uncompressed byte length accepted for a single `INITFS` overlay file.
pub const INITFS_MAX_OVERLAY_FILE_LEN: usize = 32 * 1024 * 1024;

/// Updater DRAM staging pool `14` (`IMAGE1`) base and size (`551.375 MiB`).
pub const IMAGE1_POOL_BASE_VA: u32 = 0x5d8a_0000;
pub const IMAGE1_POOL_LEN: usize = 0x2276_0000;
/// `0xff`-padded 512-byte copy of `ICONBIN` allocated in `IMAGE1` during update.
pub const ICONBIN_PADDED_COPY_LEN: usize = 15_790_592;
/// In-RAM on-eMMC partition table size (`32 * 0x870 = 69,120` B).
pub const EMMC_PART_TABLE_LEN: usize = 0x1_0e00;

/// Stock `RTOS` payload length (`0x0140_ce00` = `21,024,256` B, 512-B aligned).
pub const RTOS_STOCK_LEN: usize = 0x0140_ce00;
/// Exclusive end VA of the stock `RTOS` image (`0x5440_ce00`).
pub const RTOS_STOCK_END_VA: u32 = RTOS_LOAD_VA + RTOS_STOCK_LEN as u32;
/// `RTOS` `.data` LMA/VMA copy geometry (`0x543b_4900 -> 0x5500_0000`, `0x58500` B).
pub const RTOS_DATA_LMA_START_VA: u32 = 0x543b_4900;
pub const RTOS_DATA_VMA_START_VA: u32 = 0x5500_0000;
pub const RTOS_DATA_LEN: u32 = 0x0005_8500;
/// Embedded `RTOS` header and 3-entry variant table offsets (`0x2000..0x2200`).
pub const RTOS_EMBEDDED_HEADER_OFF: usize = 0x2000;
pub const RTOS_EMBEDDED_VARIANTS_OFF: usize = 0x2080;
pub const RTOS_EMBEDDED_META_END_OFF: usize = 0x2200;
/// `RTOS` L1 MMU short-descriptor table (`16 KiB` at `0x5300_4000`).
pub const RTOS_L1_MMU_TABLE_VA: u32 = 0x5300_4000;
pub const RTOS_L1_MMU_TABLE_OFF: usize = 0x4000;
pub const RTOS_L1_MMU_TABLE_LEN: usize = 0x4000;
/// Low 20 bits of every `0x5300_0000..0x5500_0000` L1 section (`type=2, AP=6 RO, XN=0`).
pub const RTOS_L1_MMU_RO_EXEC_ATTRS: u32 = 0x0001_c826;
/// Expected L1 section descriptor for `0x5500_0000` (`.data` VMA, `AP=3 RW, XN=0`).
pub const RTOS_L1_MMU_DATA_SECTION_DESC: u32 = 0x5501_4c26;
/// Exclusive end VA of the `AP=6` RO+X L1 MMU mapping (`32 MiB` ceiling).
pub const RTOS_L1_MMU_RO_END_VA: u32 = 0x5500_0000;
/// Hard maximum `RTOS` payload length (`32 MiB`, tighter than `PARTPARA[1]` `64 MiB`).
pub const RTOS_MAX_LEN: usize = (RTOS_L1_MMU_RO_END_VA - RTOS_LOAD_VA) as usize;

/// Verified zero-filled `AP=6` RO+X in-image caves and bounded `RO_EXT` region.
pub const RTOS_CAVE_B_START_VA: u32 = 0x5300_0d50;
pub const RTOS_CAVE_B_END_VA: u32 = 0x5300_2000;
pub const RTOS_CAVE_A_START_VA: u32 = 0x5300_2200;
pub const RTOS_CAVE_A_END_VA: u32 = 0x5300_4000;
/// Zero-filled guard between `.data` LMA EOF (`0x5440_ce00`) and `RO_EXT`.
pub const RTOS_RO_EXT_GUARD_START_VA: u32 = RTOS_STOCK_END_VA;
/// Start VA of appendable `RO_EXT` region inside `AP=6` RO+X L1 MMU space.
pub const RTOS_RO_EXT_START_VA: u32 = 0x5440_f000;
/// Planned multi-pillar `RO_EXT` budget end VA (`0x5446_2000`, `0x0146_2000` total `RTOS`).
pub const RTOS_RO_EXT_BUDGET_END_VA: u32 = 0x5446_2000;
/// Hard `RO_EXT` ceiling (equals [`RTOS_L1_MMU_RO_END_VA`], `0x5500_0000`).
pub const RTOS_RO_EXT_MAX_END_VA: u32 = RTOS_L1_MMU_RO_END_VA;

/// Key `RTOS` boot/version/recovery reference VAs.
pub const RTOS_SHARED_UI_INIT_VA: u32 = 0x5318_3a70;
pub const RTOS_VERSION_GETTER_VA: u32 = 0x53aa_1c74;
pub const RTOS_BOOT_MODE_FORK_VA: u32 = 0x53aa_1ffc;
pub const RTOS_NORMAL_BOOT_VA: u32 = 0x53aa_2254;
pub const RTOS_DRIVE_FORMAT_TABLE_VA: u32 = 0x53fe_31e8;
pub const RTOS_DRIVE_FORMAT_ROWS: usize = 9;
pub const RTOS_DRIVE_FORMAT_COLS: usize = 14;
/// Expected `fw_type = 2` column across the 9-row drive-format table at
/// `0x53fe_31e8` (`J=1, A=1, B=0, E=0, F=0, G=1, H=1, I=0, M=0`).
pub const RTOS_DRIVE_FORMAT_FW_TYPE2_COL: [u8; RTOS_DRIVE_FORMAT_ROWS] =
    [1, 1, 0, 0, 0, 1, 1, 0, 0];

/// Auto-zeroed 12-byte shared kill-switch slot at the tail of `RTOS` `.data`.
pub const CFW_KILLSW_MAGIC_VA: u32 = 0x5505_84f4;
pub const CFW_KILLSW_FLAGS_VA: u32 = 0x5505_84f8;
pub const CFW_KILLSW_FAULT_VA: u32 = 0x5505_84fc;
pub const CFW_KILLSW_LMA_START_VA: u32 = 0x5440_cdf4;
pub const CFW_KILLSW_LMA_END_VA: u32 = 0x5440_ce00;
pub const CFW_KILLSW_SLOT_LEN: usize = 12;

/// Expected `RES` entry count and literal 2-step post-`RES` overshoot exit in
/// `DspFwUpdate::Update` (`0x5385_bd80..0x5385_be2c`).
pub const RES_ENTRY_COUNT: u32 = 0x1f;
pub const POST_RES_EXPECTED_STEPS: usize = 2;
pub const POST_RES_STEP0_TYP: u16 = 82;
pub const POST_RES_STEP0_LEN: u32 = 0x0035_f400;
pub const POST_RES_STEP1_TYP: u16 = 49_395;
pub const POST_RES_STEP1_LEN: u32 = 0x6d8d_8d3e;
pub const POST_RES_STEP1_REM: u32 = 0x0010_dd2d;

/// Silicon `RELC` (`0x1b03_0000`) Type-2 LZSS envelope constants.
pub const RELC_BLOCK_OUT_LEN: usize = 24_576;
/// Stock block 0 decodes to `32,768` B; blocks `1..` decode to `<= 24,576` B.
pub const RELC_STOCK_MAX_BLOCK_OUT_LEN: usize = 32_768;
/// Maximum compressed block payload length observed in stock `fwdc248b.bin` (`0x5ff8`).
pub const RELC_MAX_COMP_IN_LEN: usize = 24_568;
/// Maximum 13-bit sliding-window backreference distance (`1..=8191`).
pub const RELC_WINDOW_LEN: usize = 8_191;
/// Minimum match length (`lc = 0`).
pub const RELC_MIN_MATCH: usize = 3;
/// Maximum match length emitted/accepted (matches stock block output size).
pub const RELC_MAX_MATCH: usize = RELC_BLOCK_OUT_LEN;
/// Base match length when `lc == 7` (followed by `ext` bytes in `1..=255`).
pub const RELC_EXT_BASE: usize = 10;
/// Continuation extension byte value (`0xff`).
pub const RELC_EXT_MAX: usize = 255;

/// SquashFS 4.0 LZ4 constants matching stock `INITFS`.
pub const SQUASHFS_MAGIC: u32 = 0x7371_7368;
pub const SQUASHFS_VERSION_MAJOR: u16 = 4;
pub const SQUASHFS_VERSION_MINOR: u16 = 0;
pub const SQUASHFS_COMP_LZ4: u16 = 5;
pub const SQUASHFS_BLOCK_SIZE: u32 = 131_072;
pub const SQUASHFS_BLOCK_LOG: u16 = 17;
/// `UNCOMPRESSED_INODES (0x0001) | DUPLICATES_REMOVED (0x0040) | EXPORTABLE (0x0080) | COMP_OPTS (0x0400)`.
pub const SQUASHFS_STOCK_FLAGS: u16 = 0x04c1;
pub const SQUASHFS_NO_TABLE: u64 = u64::MAX;
pub const SQUASHFS_LZ4_OPT_VERSION: u32 = 1;
pub const SQUASHFS_LZ4_OPT_FLAGS_DEFAULT: u32 = 0;

/// Pinned metadata for one of the 13 partitions in stock GR IV `v1.21`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PinnedPartition {
    pub kind: PartitionKind,
    pub typ: u16,
    pub pidx: u16,
    pub stock_header_offset: usize,
    pub stock_payload_len: usize,
    pub stock_hdr_len: u32,
    pub sum32_le: u32,
    pub crc32: u32,
    pub sha256: &'static str,
    pub fenced: bool,
}

impl PinnedPartition {
    pub const fn expected_flags(self) -> u32 {
        (self.typ as u32) | ((self.pidx as u32) << 16)
    }
}

/// Exact 13-partition layout of stock Ricoh GR IV `v1.21` (`fwdc248b.bin`).
///
/// Only `RTOS` and `INITFS` are patch-eligible; all 11 other partitions (plus
/// `FDRVPARA` if ever encountered) are permanently fenced at 0 diff bytes.
pub const STOCK_V121_PARTITIONS: [PinnedPartition; 13] = [
    PinnedPartition {
        kind: PartitionKind::BootPara,
        typ: 5,
        pidx: 0xffff,
        stock_header_offset: 0x0000_0000,
        stock_payload_len: 72,
        stock_hdr_len: 72,
        sum32_le: 0x7ffd_0e03,
        crc32: 0x4136_6c15,
        sha256: "e6ab13ff2147fa912214de58f9e8f60001aeeaf08865921399cc842ed88e742c",
        fenced: true,
    },
    PinnedPartition {
        kind: PartitionKind::DramPara,
        typ: 1,
        pidx: 0xffff,
        stock_header_offset: 0x0000_0058,
        stock_payload_len: 556,
        stock_hdr_len: 556,
        sum32_le: 0x98f2_736d,
        crc32: 0x08bf_7d77,
        sha256: "a8cb59de25e213235d1ad695d569aef3ccf459f650be00fcf019886b837d5a2c",
        fenced: true,
    },
    PinnedPartition {
        kind: PartitionKind::PartPara,
        typ: 2,
        pidx: 0xffff,
        stock_header_offset: 0x0000_0294,
        stock_payload_len: 516,
        stock_hdr_len: 516,
        sum32_le: 0xca18_8c00,
        crc32: 0x62f7_7ef5,
        sha256: "8b313e57c4a7599978e518b09b77e57f2331092bf4637b5134c194989d8ec4a8",
        fenced: true,
    },
    PinnedPartition {
        kind: PartitionKind::M0,
        typ: 3,
        pidx: 0x0000,
        stock_header_offset: 0x0000_04a8,
        stock_payload_len: 74_072,
        stock_hdr_len: 74_072,
        sum32_le: 0x6d2b_8bbf,
        crc32: 0x5e00_d5f0,
        sha256: "291f66e6ee0fb68dd4093af9c332139d9f67ebba9520b770deae86313dde80ad",
        fenced: true,
    },
    PinnedPartition {
        kind: PartitionKind::Boot,
        typ: 4,
        pidx: 0x0000,
        stock_header_offset: 0x0001_2610,
        stock_payload_len: 22_264,
        stock_hdr_len: 22_264,
        sum32_le: 0x7054_6949,
        crc32: 0x2c2e_4c3f,
        sha256: "406f8efa8cfb1ab55486efb5df3bbee0d8ad1b0a0c57e4475fc4145c5b211d55",
        fenced: true,
    },
    PinnedPartition {
        kind: PartitionKind::Rtos,
        typ: 4,
        pidx: 0x0001,
        stock_header_offset: 0x0001_7d18,
        stock_payload_len: RTOS_STOCK_LEN,
        stock_hdr_len: RTOS_STOCK_LEN as u32,
        sum32_le: 0x93ce_3f03,
        crc32: 0xd0c3_94d3,
        sha256: STOCK_V121_RTOS_SHA256,
        fenced: false,
    },
    PinnedPartition {
        kind: PartitionKind::Linux,
        typ: 4,
        pidx: 0x0005,
        stock_header_offset: 0x0142_4b28,
        stock_payload_len: 5_781_504,
        stock_hdr_len: 5_781_504,
        sum32_le: 0xa201_a46d,
        crc32: 0xa203_bdb6,
        sha256: "748caf5c3202effdbc6f593956f8b11c6aa6975960fc0de4832455ab0e71a0f9",
        fenced: true,
    },
    PinnedPartition {
        kind: PartitionKind::InitFs,
        typ: 4,
        pidx: 0x0006,
        stock_header_offset: 0x019a_8338,
        stock_payload_len: 21_975_040,
        stock_hdr_len: 21_975_040,
        sum32_le: 0xac2f_4d3c,
        crc32: 0x455d_4710,
        sha256: STOCK_V121_INITFS_SHA256,
        fenced: false,
    },
    PinnedPartition {
        kind: PartitionKind::Sric,
        typ: 9,
        pidx: 0x0000,
        stock_header_offset: 0x02e9_d348,
        stock_payload_len: SRIC_LEN,
        stock_hdr_len: SRIC_LEN as u32,
        sum32_le: 0x0000_0000,
        crc32: 0x8354_253e,
        sha256: "788d985db7e728faf50a6b394df5b3a1ac5999a6f1a4881acbc7ffa4395bba4e",
        fenced: true,
    },
    PinnedPartition {
        kind: PartitionKind::Cpu,
        typ: 7,
        pidx: 0x0000,
        stock_header_offset: 0x02ec_3358,
        stock_payload_len: CPU_LEN,
        stock_hdr_len: CPU_LEN as u32,
        sum32_le: 0x0698_d116,
        crc32: 0x0009_9fa7,
        sha256: "b24cf604ad0f72fad8706470ca11393d6d8fe5113ab5f0270e18a206b875d1a3",
        fenced: true,
    },
    PinnedPartition {
        kind: PartitionKind::ShellCmd,
        typ: 4,
        pidx: 0x0003,
        stock_header_offset: 0x02ee_3368,
        stock_payload_len: 42_240,
        stock_hdr_len: 42_240,
        sum32_le: 0x5768_a5d5,
        crc32: 0x2ade_814a,
        sha256: "5d91513d7fefd9be86919113f137c94f9df53efab9794a71253ab446867c0e83",
        fenced: true,
    },
    PinnedPartition {
        kind: PartitionKind::IconBin,
        typ: 4,
        pidx: 0x0004,
        stock_header_offset: 0x02ee_d878,
        stock_payload_len: 15_790_304,
        stock_hdr_len: 15_790_304,
        sum32_le: 0x8556_f0db,
        crc32: 0xac44_7b46,
        sha256: "3c4d2fed24859a96dc2fde5b2a51c27926867d3119db6367722719a202f73d04",
        fenced: true,
    },
    PinnedPartition {
        kind: PartitionKind::Res,
        typ: 6,
        pidx: 0xffff,
        stock_header_offset: 0x03df_c968,
        stock_payload_len: 4_641_128,
        stock_hdr_len: RES_ENTRY_COUNT,
        sum32_le: 0xfbec_6848,
        crc32: 0x5e07_cb12,
        sha256: "59a77df14ec3aad9b88c76c92e69c482cf821659b5698008ba4817a94b5d2178",
        fenced: true,
    },
];

/// Allowlisted `AP=6` RO+X region where [`super::patchset::RtosCaveBlob`] may reside.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct CaveRegion {
    pub name: &'static str,
    pub start_va: u32,
    pub end_va: u32,
    pub in_stock_image: bool,
}

impl CaveRegion {
    pub const fn contains_span(self, start_va: u32, end_va: u32) -> bool {
        start_va >= self.start_va && end_va <= self.end_va && start_va < end_va
    }

    pub const fn overlaps(self, start_va: u32, end_va: u32) -> bool {
        start_va < self.end_va && end_va > self.start_va
    }
}

/// The three allowlisted `RTOS` `AP=6` RO+X code-cave regions.
pub const ALLOWED_RTOS_CAVE_REGIONS: [CaveRegion; 3] = [
    CaveRegion {
        name: "CAVE_B",
        start_va: RTOS_CAVE_B_START_VA,
        end_va: RTOS_CAVE_B_END_VA,
        in_stock_image: true,
    },
    CaveRegion {
        name: "CAVE_A",
        start_va: RTOS_CAVE_A_START_VA,
        end_va: RTOS_CAVE_A_END_VA,
        in_stock_image: true,
    },
    CaveRegion {
        name: "RO_EXT",
        start_va: RTOS_RO_EXT_START_VA,
        end_va: RTOS_RO_EXT_MAX_END_VA,
        in_stock_image: false,
    },
];

/// Classification for a forbidden `RTOS` virtual-address span.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FenceCategory {
    RecoveryCone,
    VersionAndMetadata,
    PowerThermalPmic,
    LensAndActuator,
    IbisSric,
    StorageAndFilesystem,
    HardwareDriverAndClock,
    KillSwitchGuard,
}

/// Half-open `[start_va, end_va)` `RTOS` VA span where zero patched bytes are allowed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ForbiddenVaRange {
    pub name: &'static str,
    pub start_va: u32,
    pub end_va: u32,
    pub category: FenceCategory,
}

impl ForbiddenVaRange {
    const fn new(name: &'static str, start_va: u32, end_va: u32, category: FenceCategory) -> Self {
        Self {
            name,
            start_va,
            end_va,
            category,
        }
    }

    pub const fn overlaps(self, start_va: u32, end_va: u32) -> bool {
        start_va < self.end_va && end_va > self.start_va
    }
}

use FenceCategory as FC;

/// Sorted, non-overlapping immutable `RTOS` VA ranges covering the entire
/// `boot_mode in {5, 6, 10}` updater/recovery cone (including shared UI init
/// `0x5318_3a70`), version/metadata/drive-format tables, PMIC/power/thermal
/// guards, lens/shutter/barrel/IBIS actuators, storage/FS-flush paths,
/// low-level hardware/clock drivers, and the auto-zeroed kill-switch LMA +
/// `RO_EXT` guard.
pub const FORBIDDEN_RTOS_VA_RANGES: &[ForbiddenVaRange] = &[
    ForbiddenVaRange::new(
        "vectors_reset_crt_cache",
        0x5300_0000,
        0x5300_0d50,
        FC::RecoveryCone,
    ),
    ForbiddenVaRange::new(
        "embedded_header_and_variants",
        0x5300_2000,
        0x5300_2200,
        FC::VersionAndMetadata,
    ),
    ForbiddenVaRange::new(
        "l1_mmu_page_table",
        0x5300_4000,
        0x5300_8000,
        FC::RecoveryCone,
    ),
    ForbiddenVaRange::new(
        "shared_ui_init_boot_mode_6",
        0x5318_3a70,
        0x5318_3a9c,
        FC::RecoveryCone,
    ),
    ForbiddenVaRange::new(
        "factory_fw_update_controller",
        0x531b_5e00,
        0x531b_6700,
        FC::RecoveryCone,
    ),
    ForbiddenVaRange::new(
        "user_fw_update_controller",
        0x531b_6c00,
        0x531b_7500,
        FC::RecoveryCone,
    ),
    ForbiddenVaRange::new(
        "goodbye_view_error",
        0x531b_af54,
        0x531b_b05c,
        FC::PowerThermalPmic,
    ),
    ForbiddenVaRange::new(
        "goodbye_error_timer",
        0x531b_b1d0,
        0x531b_b228,
        FC::PowerThermalPmic,
    ),
    ForbiddenVaRange::new(
        "app_shutdown_5way_gate",
        0x5326_03c4,
        0x5326_0670,
        FC::PowerThermalPmic,
    ),
    ForbiddenVaRange::new(
        "enable_thermal_shutdown",
        0x5338_dc10,
        0x5338_dc90,
        FC::PowerThermalPmic,
    ),
    ForbiddenVaRange::new(
        "fw_update_model",
        0x533f_2c00,
        0x533f_3600,
        FC::RecoveryCone,
    ),
    ForbiddenVaRange::new(
        "user_mode_analyze_version",
        0x533f_3a80,
        0x533f_3b80,
        FC::VersionAndMetadata,
    ),
    ForbiddenVaRange::new("sr_message_ibis", 0x536a_d000, 0x536b_0000, FC::IbisSric),
    ForbiddenVaRange::new(
        "mecha_sequence_control",
        0x536b_3e00,
        0x536b_6c00,
        FC::LensAndActuator,
    ),
    ForbiddenVaRange::new(
        "store_image_process",
        0x5373_0800,
        0x5373_2800,
        FC::StorageAndFilesystem,
    ),
    ForbiddenVaRange::new(
        "version_power_batt_getters",
        0x5377_b9a0,
        0x5377_c700,
        FC::PowerThermalPmic,
    ),
    ForbiddenVaRange::new(
        "cpu_info_power_source_raw",
        0x5378_26d0,
        0x5378_2720,
        FC::PowerThermalPmic,
    ),
    ForbiddenVaRange::new(
        "cpu_power_cmds_sd_wl_bt",
        0x537a_96e0,
        0x537a_99c0,
        FC::PowerThermalPmic,
    ),
    ForbiddenVaRange::new(
        "cpu_power_off_instruction",
        0x537a_b100,
        0x537a_b500,
        FC::PowerThermalPmic,
    ),
    ForbiddenVaRange::new(
        "sric_m343_ibis_service",
        0x537a_dd00,
        0x537b_c000,
        FC::IbisSric,
    ),
    ForbiddenVaRange::new(
        "exfat_fat_filesystem",
        0x537c_4000,
        0x537d_1000,
        FC::StorageAndFilesystem,
    ),
    ForbiddenVaRange::new(
        "store_image_queue",
        0x537d_4000,
        0x537d_5000,
        FC::StorageAndFilesystem,
    ),
    ForbiddenVaRange::new(
        "fw_update_subsystem",
        0x5385_8000,
        0x5386_5000,
        FC::RecoveryCone,
    ),
    ForbiddenVaRange::new(
        "image_clock_supplier",
        0x5388_7700,
        0x5388_8500,
        FC::HardwareDriverAndClock,
    ),
    ForbiddenVaRange::new(
        "sensor_temp_guard_service",
        0x538d_b800,
        0x538d_c100,
        FC::PowerThermalPmic,
    ),
    ForbiddenVaRange::new(
        "store_image_pipe_service",
        0x538e_2d00,
        0x538e_7c00,
        FC::StorageAndFilesystem,
    ),
    ForbiddenVaRange::new(
        "s1_s2_switch_debounce",
        0x5390_08e0,
        0x5390_0b00,
        FC::HardwareDriverAndClock,
    ),
    ForbiddenVaRange::new(
        "boot_flag_mailbox_readers",
        0x5391_1440,
        0x5391_14a0,
        FC::RecoveryCone,
    ),
    ForbiddenVaRange::new("file_decoder", 0x5391_2800, 0x5391_29ac, FC::RecoveryCone),
    ForbiddenVaRange::new(
        "dram_controller_cache_ops",
        0x5391_8c00,
        0x5391_9000,
        FC::RecoveryCone,
    ),
    ForbiddenVaRange::new(
        "mode_set_operation",
        0x5391_af00,
        0x5391_cc20,
        FC::RecoveryCone,
    ),
    ForbiddenVaRange::new(
        "power_management",
        0x5391_cc20,
        0x5391_d400,
        FC::PowerThermalPmic,
    ),
    ForbiddenVaRange::new(
        "screen_lcd_hw_power",
        0x5393_0500,
        0x5393_2500,
        FC::HardwareDriverAndClock,
    ),
    ForbiddenVaRange::new(
        "touch_panel_lcd_hw",
        0x5393_8400,
        0x5393_9000,
        FC::HardwareDriverAndClock,
    ),
    ForbiddenVaRange::new(
        "lens_focus_control",
        0x5395_2600,
        0x5395_6900,
        FC::LensAndActuator,
    ),
    ForbiddenVaRange::new(
        "shutter_control",
        0x5395_7e00,
        0x5395_8500,
        FC::LensAndActuator,
    ),
    ForbiddenVaRange::new(
        "zoom_barrel_cover_control",
        0x5395_8500,
        0x5395_a000,
        FC::LensAndActuator,
    ),
    ForbiddenVaRange::new(
        "temperature_thermal_guard",
        0x5396_9000,
        0x5396_a200,
        FC::PowerThermalPmic,
    ),
    ForbiddenVaRange::new(
        "displayport_anx_iface",
        0x5396_ca00,
        0x5396_d100,
        FC::HardwareDriverAndClock,
    ),
    ForbiddenVaRange::new(
        "image_sensor_driver",
        0x5397_3000,
        0x5397_e600,
        FC::HardwareDriverAndClock,
    ),
    ForbiddenVaRange::new("sric_comm_driver", 0x5398_8c00, 0x5398_be00, FC::IbisSric),
    ForbiddenVaRange::new(
        "cpu_comm_power_off_packet",
        0x5398_d300,
        0x5398_d900,
        FC::PowerThermalPmic,
    ),
    ForbiddenVaRange::new(
        "lpm030m453c_lcd_touch_drv",
        0x5399_1600,
        0x5399_3000,
        FC::HardwareDriverAndClock,
    ),
    ForbiddenVaRange::new(
        "displayport_anx_driver",
        0x5399_5000,
        0x5399_c900,
        FC::HardwareDriverAndClock,
    ),
    ForbiddenVaRange::new(
        "motor_driver_bu24038gw",
        0x539a_2800,
        0x539a_3000,
        FC::LensAndActuator,
    ),
    ForbiddenVaRange::new(
        "cnr_clock_service",
        0x539c_5f00,
        0x539c_6100,
        FC::HardwareDriverAndClock,
    ),
    ForbiddenVaRange::new(
        "lcd_dma_driver_delay",
        0x539c_d300,
        0x539c_d500,
        FC::HardwareDriverAndClock,
    ),
    ForbiddenVaRange::new(
        "image_clock_service_driver",
        0x539e_d200,
        0x539f_4200,
        FC::HardwareDriverAndClock,
    ),
    ForbiddenVaRange::new(
        "pro_input_dram_sync",
        0x53a1_b600,
        0x53a1_b800,
        FC::HardwareDriverAndClock,
    ),
    ForbiddenVaRange::new("relc_decoder", 0x53a7_4300, 0x53a7_452c, FC::RecoveryCone),
    ForbiddenVaRange::new(
        "media_power_and_emmc_driver",
        0x53a7_4800,
        0x53a7_7000,
        FC::StorageAndFilesystem,
    ),
    ForbiddenVaRange::new(
        "adr_low_batt_guard",
        0x53a9_eb00,
        0x53a9_ec00,
        FC::PowerThermalPmic,
    ),
    ForbiddenVaRange::new(
        "model_version_build_getters",
        0x53aa_1c54,
        0x53aa_1ce0,
        FC::VersionAndMetadata,
    ),
    ForbiddenVaRange::new(
        "main_task_pre_normal_boot",
        0x53aa_1f00,
        0x53aa_2254,
        FC::RecoveryCone,
    ),
    ForbiddenVaRange::new(
        "main_task_remote_fw_update",
        0x53aa_2400,
        0x53aa_2500,
        FC::RecoveryCone,
    ),
    ForbiddenVaRange::new(
        "boot_utility_sric_boot",
        0x53aa_36c8,
        0x53aa_38b8,
        FC::IbisSric,
    ),
    ForbiddenVaRange::new(
        "boot_utility_fwup_modeset",
        0x53aa_3ffc,
        0x53aa_4864,
        FC::RecoveryCone,
    ),
    ForbiddenVaRange::new(
        "boot_seq_decide_boot_mode",
        0x53aa_5ab0,
        0x53aa_5ae8,
        FC::RecoveryCone,
    ),
    ForbiddenVaRange::new(
        "system_control_shutdown_fwup",
        0x53ab_5400,
        0x53ab_b500,
        FC::RecoveryCone,
    ),
    ForbiddenVaRange::new(
        "dd_relc_hw_driver",
        0x53ad_a680,
        0x53ad_ad2c,
        FC::RecoveryCone,
    ),
    ForbiddenVaRange::new(
        "user_mode_version_table",
        0x53de_b728,
        0x53de_d584,
        FC::VersionAndMetadata,
    ),
    ForbiddenVaRange::new(
        "dsp_fw_drive_format_table",
        0x53fe_31e8,
        0x53fe_3268,
        FC::StorageAndFilesystem,
    ),
    ForbiddenVaRange::new(
        "adr_low_batt_table",
        0x5421_370c,
        0x5421_372c,
        FC::PowerThermalPmic,
    ),
    ForbiddenVaRange::new(
        "temp_high_reason_table",
        0x5433_7b54,
        0x5433_7b58,
        FC::PowerThermalPmic,
    ),
    ForbiddenVaRange::new(
        "mode_set_cmd_table_lma",
        0x543c_fcbc,
        0x543d_02ac,
        FC::RecoveryCone,
    ),
    ForbiddenVaRange::new(
        "drive_letter_strings_lma",
        0x5440_bb80,
        0x5440_bb90,
        FC::RecoveryCone,
    ),
    ForbiddenVaRange::new(
        "killswitch_slot_zero_lma",
        CFW_KILLSW_LMA_START_VA,
        CFW_KILLSW_LMA_END_VA,
        FC::KillSwitchGuard,
    ),
    ForbiddenVaRange::new(
        "ro_ext_data_eof_guard",
        RTOS_RO_EXT_GUARD_START_VA,
        RTOS_RO_EXT_START_VA,
        FC::KillSwitchGuard,
    ),
];
