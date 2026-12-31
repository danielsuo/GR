//! Authoritative Fujifilm X half (`FINEPIX X-HF1`) `Ver.2.00` binary constants (`SPEC.md`).
//!
//! Every offset, virtual address, instruction word, length bound, and SHA-256 digest in this
//! module is locked to official Fujifilm `X-HF1` `Ver.2.00` (`FPUPDATE.DAT`, released
//! `2026-09-30`, internal banner `FFSD_BRN:KC36D10 v2.0x00.0x06@HW_KC36D10_B0`).

use sha2::{Digest, Sha256};

// ---------------------------------------------------------------------------
// Firmware identity & container layout (SPEC.md Address Table, §2.2, §4.4)
// ---------------------------------------------------------------------------

pub const TARGET_CAMERA_MAKE: &str = "FUJIFILM";
pub const TARGET_CAMERA_MODEL: &str = "X-HF1";
pub const TARGET_UNIQUE_CAMERA_MODEL: &str = "Fujifilm X-HF1";
pub const TARGET_FIRMWARE_VERSION: &str = "Ver.2.00";
/// Normalized 3-part Fujifilm firmware version for `X-HF1` `Ver.2.00` (used in release tags).
pub const STOCK_FUJI_VERSION: &str = "2.0.0";
/// Fujifilm camera OSD / support-page version label for `X-HF1` `Ver.2.00`.
pub const STOCK_FUJI_DISPLAY_VERSION: &str = "2.00";
/// Internal `FFSD_BRN:KC36D10` version triple (`v2.0x00.0x06` -> `"2.00.06"`).
pub const STOCK_FUJI_INTERNAL_VERSION: &str = "2.00.06";
/// Canonical `x.5` firmware-aligned release tag for Fujifilm X half `2.0.0` (`v<fuji>-x.5.<rev>`).
pub const X5_RELEASE_TAG_V200: &str = "v2.0.0-x.5.2";
/// Sunplus/Ability project identifier checked by `FFSD_BRN:` (`fw+0x09bc4da9`) on Fujifilm X half.
pub const X5_FUJI_PROJECT_ID: &str = "KC36D10";
/// ASCII prefix introducing the embedded firmware version banner (`fw+0x08fe46a4`).
pub const FFSD_BRN_PREFIX: &[u8] = b"FFSD_BRN:";
pub const TARGET_FIRMWARE_BANNER_V6: &str = "FFSD_BRN:KC36D10 v2.0x00.0x06@HW_KC36D10_B0";
pub const TARGET_FIRMWARE_BANNER_V7: &str = "FFSD_BRN:KC36D10 v2.0x00.0x07@HW_KC36D10_B0";

/// Total byte size of official signed `Ver.2.00` `FPUPDATE.DAT` (`165,795,434` B).
pub const FPUPDATE_SIZE: u64 = 0x09E1_D66A;

/// Byte length of the inner `SUNP BURN FILE` (`.brn`) container (`165,794,154` B; `% 4 == 2`).
pub const BRN_SIZE: u64 = 0x09E1_D16A;

/// Trailing RSA-2048 signature (`256` B) + Ability IAB OTA footer (`1,024` B) = `1,280` B.
pub const RSA_SIG_OFFSET: u64 = 0x09E1_D16A;
pub const RSA_SIG_SIZE: usize = 0x0100;
pub const IAB_FOOTER_OFFSET: u64 = 0x09E1_D26A;
pub const IAB_FOOTER_SIZE: usize = 0x0400;
pub const IAB_FOOTER_SCHEMA: &[u8; 10] = b"0.001.000\0";

/// `SUNP BURN FILE` master header (`0x000..0x200`).
pub const BRN_MAGIC: [u8; 16] = *b"SUNP BURN FILE\0\0";
pub const BRN_HEADER_SIZE: u64 = 0x0000_0200;
pub const BRN_CHECKSUM_OFFSET: u64 = 0x0000_01FC;
pub const STOCK_BRN_CHECKSUM: u32 = 0x03B2_63C0;

/// Stage-1 `ISP` bootloader (`0x00000200..0x000a2c00`, `666,112` B) — immutable per `I1`.
pub const ISP_OFFSET: u64 = 0x0000_0200;
pub const ISP_END: u64 = 0x000A_2C00;
pub const ISP_SIZE: u64 = ISP_END - ISP_OFFSET;
pub const ISP_ENTRY_WORD: u32 = 0xEA00_00CE;

/// `SUNP BURN HDR 1` (`0x000a2c00..0x000a3c00`) and `SUNP BURN HDR 2` (`0x000a3c00..0x000a3d20`).
pub const HDR1_OFFSET: u64 = 0x000A_2C00;
pub const HDR1_END: u64 = 0x000A_3C00;
pub const HDR1_STORAGE_TYPE_REL: usize = 0x20;
pub const HDR1_STORAGE_TYPE_NAND: u32 = 5;

pub const HDR2_OFFSET: u64 = 0x000A_3C00;
pub const HDR2_END: u64 = 0x000A_3D20;
pub const HDR2_MAGIC: [u8; 16] = *b"SUNP BURN HDR 2\0";
pub const HDR2_EXPECTED_COUNT: u32 = 2;

/// Plaintext FAT16 resource partitions `RES A` (`120 MiB`) and `RES B` (`10 MiB`).
pub const RES_A_OFFSET: u64 = 0x000A_3D20;
pub const RES_A_END: u64 = 0x078A_3D20;
pub const RES_A_SIZE: u64 = RES_A_END - RES_A_OFFSET;

pub const RES_B_OFFSET: u64 = 0x078A_3D20;
pub const RES_B_END: u64 = 0x082A_3D20;
pub const RES_B_SIZE: u64 = RES_B_END - RES_B_OFFSET;

/// Companion Linux `firstburn` (`rawC`) = `zImage` (`4,325,376` B) + SquashFS (`9,568,256` B).
pub const FIRSTBURN_OFFSET: u64 = 0x082A_3D20;
pub const FIRSTBURN_END: u64 = 0x08FE_3D20;
pub const ZIMAGE_OFFSET: u64 = 0x082A_3D20;
pub const ZIMAGE_END: u64 = 0x086C_3D20;
pub const ZIMAGE_SIZE: u64 = ZIMAGE_END - ZIMAGE_OFFSET;
pub const SQUASHFS_OFFSET: u64 = 0x086C_3D20;
pub const SQUASHFS_END: u64 = 0x08FE_3D20;
pub const SQUASHFS_SIZE: u64 = SQUASHFS_END - SQUASHFS_OFFSET;

/// `DRAM CODE` (`FW1` / `fw[0]`, `14,910,464` B, loaded at `VA 0x40000000`).
pub const DRAM_CODE_OFFSET: u64 = 0x08FE_3D20;
pub const DRAM_CODE_END: u64 = 0x09E1_C120;
pub const DRAM_CODE_SIZE: u64 = DRAM_CODE_END - DRAM_CODE_OFFSET;
pub const DRAM_LOAD_BASE_VA: u32 = 0x4000_0000;
pub const DRAM_LOAD_END_VA: u32 = DRAM_LOAD_BASE_VA + (DRAM_CODE_SIZE as u32);

/// Secondary `FW2` offset is `0` on `X-HF1` (single-slot `FW1`).
pub const FW2_OFFSET: u32 = 0x0000_0000;

/// `SUNP BURN HDR 3` (`21` preserved per-camera files, `0x09e1c120..0x09e1ca70`).
pub const HDR3_OFFSET: u64 = 0x09E1_C120;
pub const HDR3_END: u64 = 0x09E1_CA70;
pub const HDR3_SIZE: usize = (HDR3_END - HDR3_OFFSET) as usize;
pub const HDR3_MAGIC: [u8; 16] = *b"SUNP BURN HDR 3\0";
pub const HDR3_HEADER_SIZE: usize = 0x20;
pub const HDR3_ENTRY_COUNT: usize = 21;
pub const HDR3_RECORD_SIZE: usize = 0x70;

/// `DRAMPAR3` DDR controller initialization table (`0x09e1ca70..0x09e1d16a`, `1,786` B).
pub const DRAMPAR3_OFFSET: u64 = 0x09E1_CA70;
pub const DRAMPAR3_END: u64 = BRN_SIZE;
pub const DRAMPAR3_SIZE: usize = (DRAMPAR3_END - DRAMPAR3_OFFSET) as usize;
pub const DRAMPAR3_MAGIC: [u8; 8] = *b"DRAMPAR3";

/// Template `FIF1` archive locations inside `RES A` of `Ver.2.00` `FPUPDATE.DAT`.
pub const TEMPLATE_COLD_BIN_OFFSET: u64 = 0x0015_BF20;
pub const TEMPLATE_COLD_BIN_SIZE: usize = 1_216;
pub const TEMPLATE_LENIQ_BIN_OFFSET: u64 = 0x04D4_AF20;
pub const TEMPLATE_LENIQ_BIN_SIZE: usize = 104_768;
pub const TEMPLATE_LSCIQ_BIN_OFFSET: u64 = 0x04D6_4F20;
pub const TEMPLATE_LSCIQ_BIN_SIZE: usize = 615_744;

/// Default streaming buffer size (`4 MiB`, keeping worker heap `< 32 MiB`, `SPEC.md` §8.1).
pub const STREAM_CHUNK_SIZE: usize = 4 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Verified SHA-256 digests (SPEC.md Address Table, §4.4, §6.3, Appendix A)
// ---------------------------------------------------------------------------

pub const SHA256_STOCK_FPUPDATE_HEX: &str =
    "3c1c662957003e5bab4f2a8fcb184180d72a92dbdec4fbeea030dac0df755d68";
pub const SHA256_STOCK_BRN_HEX: &str =
    "8ccf347810832a1ea9c8785768a0a234c19de21081f987c7dfb04b6a37eca6bb";
pub const SHA256_STOCK_ISP_HEX: &str =
    "4bdcdb060c89dcaa18b77d9d7b5f1a4e337627137f0b7c8d9a79a9dcf4048976";
pub const SHA256_STOCK_ZIMAGE_HEX: &str =
    "32a5cf3bee4de7a0f11341292adc23e774d92c5697f875f591588b82462c86b9";
pub const SHA256_STOCK_SQUASHFS_HEX: &str =
    "c912090d708550290b2e26e8deda54579fd02ec2e60eb7bc59b29c2af0ef2ba6";
pub const SHA256_STOCK_DRAM_CODE_HEX: &str =
    "80350bd2bc37b4ce985742ff85a747f7c7ad1ed9be401534ba57ac3262f1d923";
pub const SHA256_STOCK_BPUB_PEM_HEX: &str =
    "515276866bceaaf6a225fd8b649e5d08323fe699245e235c76a4f19f6bcc9c22";
pub const SHA256_STOCK_ABILITY_WIFI_HEX: &str =
    "d9770f5c8142a539f5c9f7311f09f871c76696335b570883d008816117219dbf";
pub const SHA256_STOCK_SYSTEMIPCD_HEX: &str =
    "87881f377a349c0a7b2ab41b3566b0dc052d7ffdb067d1ad02c66f7a1d728a82";

pub const SHA256_TEMPLATE_LSCIQ_HEX: &str =
    "b37e0fc1b68cb8cc18d7b76fd17e651161632af1727609d5320998c879ac6c64";
pub const SHA256_TEMPLATE_LENIQ_HEX: &str =
    "4e309b56022e0217832d6943ec375006a4a3c79541faaed6eed6bc0588ed465a";

pub const SHA256_DRAM_V1_V6_HEX: &str =
    "434971d8fb43808ab5ef5d7ea3fec1246f0f72285c4db2c28ee10ee83e0e04a9";
pub const SHA256_DRAM_V1_V7_HEX: &str =
    "dbad1a98d49f8e3f7c1285cdab62792dd6676b8af950a2828bafb310aeb6e5f8";
pub const SHA256_BRN_V1_V6_HEX: &str =
    "ae12b6cd670a28ac10d751a1a9cf8908f16dd9b916d810275d63cd1d6cdc8f01";
pub const SHA256_BRN_V1_V7_HEX: &str =
    "af65e25e5edf86705127a86421718097c2c3deb4deae037a34c5a502def0a6d5";
pub const SHA256_FPUPDATE_V1_V6_HEX: &str =
    "998754c14eb354a4b74cf5ef84c4aaf8a03170a55afb278a8d66a86d3b637b0e";
pub const SHA256_FPUPDATE_V1_V7_HEX: &str =
    "62a8d893f3e0159f19aecc7b423a02bb98c546ccbf320de5fdbe203f5c5a7cbf";

pub const SHA256_DRAM_P1_V6_HEX: &str =
    "2c02b71322be2f1dd147ae74b07af05d2b4ba162b417c446a5798532e07d805d";
pub const SHA256_DRAM_P1_V7_HEX: &str =
    "9a45f34e0615dd8e645b9edd745d718b2a103b0503cc2e8a9671f65890a2f424";
pub const SHA256_DRAM_P2_V6_HEX: &str =
    "f1d10f83eb49ec60197d1043e31df710879a581dd114978514d4033c94b36a30";
pub const SHA256_DRAM_P2_V7_HEX: &str =
    "9fe415ca49855ba75011d8ad8696a295dcfed80356965ec85897ed2d1dfceb11";

pub const SHA256_BRN_P1_V6_HEX: &str =
    "fc53a97d98fb6ba82c0d3feedbb91d731dae5441b9f1e0cf336bacda1993113f";
pub const SHA256_BRN_P1_V7_HEX: &str =
    "5509ca65a152834b7d532fb6a40131acf14931135dd3b7ba3c854e6461abf727";
pub const SHA256_BRN_P2_V6_HEX: &str =
    "524f7c49553afeda394c5664c0247fc59153504efb41d59df5c6c8b1da7d4232";
pub const SHA256_BRN_P2_V7_HEX: &str =
    "c6df748be15a8f8581adbfcb0a3a9721388e524ce6b7c657771a00e21271f6ec";

pub const SHA256_STOCK_FPUPDATE: [u8; 32] = decode_sha256_const(SHA256_STOCK_FPUPDATE_HEX);
pub const SHA256_STOCK_BRN: [u8; 32] = decode_sha256_const(SHA256_STOCK_BRN_HEX);
pub const SHA256_STOCK_ISP: [u8; 32] = decode_sha256_const(SHA256_STOCK_ISP_HEX);
pub const SHA256_STOCK_ZIMAGE: [u8; 32] = decode_sha256_const(SHA256_STOCK_ZIMAGE_HEX);
pub const SHA256_STOCK_SQUASHFS: [u8; 32] = decode_sha256_const(SHA256_STOCK_SQUASHFS_HEX);
pub const SHA256_STOCK_DRAM_CODE: [u8; 32] = decode_sha256_const(SHA256_STOCK_DRAM_CODE_HEX);
pub const SHA256_TEMPLATE_LSCIQ: [u8; 32] = decode_sha256_const(SHA256_TEMPLATE_LSCIQ_HEX);
pub const SHA256_TEMPLATE_LENIQ: [u8; 32] = decode_sha256_const(SHA256_TEMPLATE_LENIQ_HEX);

pub const SHA256_DRAM_V1_V6: [u8; 32] = decode_sha256_const(SHA256_DRAM_V1_V6_HEX);
pub const SHA256_DRAM_V1_V7: [u8; 32] = decode_sha256_const(SHA256_DRAM_V1_V7_HEX);
pub const SHA256_BRN_V1_V6: [u8; 32] = decode_sha256_const(SHA256_BRN_V1_V6_HEX);
pub const SHA256_BRN_V1_V7: [u8; 32] = decode_sha256_const(SHA256_BRN_V1_V7_HEX);
pub const SHA256_FPUPDATE_V1_V6: [u8; 32] = decode_sha256_const(SHA256_FPUPDATE_V1_V6_HEX);
pub const SHA256_FPUPDATE_V1_V7: [u8; 32] = decode_sha256_const(SHA256_FPUPDATE_V1_V7_HEX);

/// Rebalanced `fw+0x1fc` BRN checksum for unified `v2.0.0-x.5.2` (`V1`, default).
pub const CHECKSUM_V1_V6: u32 = 0xA7C2_964C;
/// Rebalanced `fw+0x1fc` BRN checksum for unified `v2.0.0-x.5.2` (`V1 + V0` `v7` bump).
pub const CHECKSUM_V1_V7: u32 = 0xA7C2_964B;

/// Resident ROMFS `BOOTLIQ:LSCIQ1.BIN` inside `DRAM CODE` (`PAR0`/`DAT0` `80×60×4` LSC table).
pub const BOOTLIQ_LSCIQ1_DRAM_OFFSET: u64 = 0x00A6_4080;
pub const BOOTLIQ_LSCIQ1_FW_OFFSET: u64 = DRAM_CODE_OFFSET + BOOTLIQ_LSCIQ1_DRAM_OFFSET;
pub const BOOTLIQ_LSCIQ1_SIZE: usize = 0x9640;

/// Native in-camera `v2.0.0-x.5.2` DNG 1.4.0.0 header / `StripOffsets` (`160 × 512` B).
pub const DNG_V1_STRIP_OFFSET: u32 = 81_920;
/// Native in-camera `v2.0.0-x.5.2` `DSCFxxxx.DNG` total file size (`81,920 + 35,487,744` B).
pub const DNG_V1_FILE_SIZE: u64 = DNG_V1_STRIP_OFFSET as u64 + 4864 * 3648 * 2;
/// SD-card runtime kill-switch filename (`D:\XHALF.OFF`, checked once after `D:` mounts).
pub const XHALF_KILL_SWITCH_FILENAME: &str = "XHALF.OFF";

pub const SHA256_DRAM_P1_V6: [u8; 32] = decode_sha256_const(SHA256_DRAM_P1_V6_HEX);
pub const SHA256_DRAM_P1_V7: [u8; 32] = decode_sha256_const(SHA256_DRAM_P1_V7_HEX);
pub const SHA256_DRAM_P2_V6: [u8; 32] = decode_sha256_const(SHA256_DRAM_P2_V6_HEX);
pub const SHA256_DRAM_P2_V7: [u8; 32] = decode_sha256_const(SHA256_DRAM_P2_V7_HEX);

pub const SHA256_BRN_P1_V6: [u8; 32] = decode_sha256_const(SHA256_BRN_P1_V6_HEX);
pub const SHA256_BRN_P1_V7: [u8; 32] = decode_sha256_const(SHA256_BRN_P1_V7_HEX);
pub const SHA256_BRN_P2_V6: [u8; 32] = decode_sha256_const(SHA256_BRN_P2_V6_HEX);
pub const SHA256_BRN_P2_V7: [u8; 32] = decode_sha256_const(SHA256_BRN_P2_V7_HEX);

// ---------------------------------------------------------------------------
// Patch words, recomputed checksums, & protected/disqualified VAs (§4.3, §4.4)
// ---------------------------------------------------------------------------

/// `Patch P1` (default recommended): `snapCfgInit` `str r3,[r1,#0xec] -> str r12,[r1,#0xec]`.
pub const PATCH_P1_VA: u32 = 0x4012_C31C;
pub const PATCH_P1_DRAM_OFFSET: u64 = (PATCH_P1_VA - DRAM_LOAD_BASE_VA) as u64;
pub const PATCH_P1_FW_OFFSET: u64 = DRAM_CODE_OFFSET + PATCH_P1_DRAM_OFFSET; // 0x0911_003C
pub const PATCH_P1_STOCK_WORD: u32 = 0xE581_30EC;
pub const PATCH_P1_PATCHED_WORD: u32 = 0xE581_C0EC;
pub const CHECKSUM_P1_V6: u32 = 0x03B1_D3C0;
pub const CHECKSUM_P1_V7: u32 = 0x03B1_D3BF;

/// `Patch P2` (main-`.RAW`-only alternative): `cdspSnapRawCbProcess` `beq -> nop`.
pub const PATCH_P2_VA: u32 = 0x4019_5004;
pub const PATCH_P2_DRAM_OFFSET: u64 = (PATCH_P2_VA - DRAM_LOAD_BASE_VA) as u64;
pub const PATCH_P2_FW_OFFSET: u64 = DRAM_CODE_OFFSET + PATCH_P2_DRAM_OFFSET; // 0x0917_8D24
pub const PATCH_P2_STOCK_WORD: u32 = 0x0A00_0004;
pub const PATCH_P2_PATCHED_WORD: u32 = 0xE1A0_0000;
pub const CHECKSUM_P2_V6: u32 = 0x2C12_63C4;
pub const CHECKSUM_P2_V7: u32 = 0x2C12_63C3;

/// Optional `V0` sub-version bump: `FFSD_BRN:KC36D10 v2.0x00.0x06` -> `v2.0x00.0x07` (`'6'->'7'`).
pub const PATCH_V0_FW_OFFSET: u64 = 0x08FE_46C0;
pub const PATCH_V0_DRAM_OFFSET: u64 = PATCH_V0_FW_OFFSET - DRAM_CODE_OFFSET; // 0x0000_09A0
pub const PATCH_V0_VA: u32 = DRAM_LOAD_BASE_VA + (PATCH_V0_DRAM_OFFSET as u32); // 0x4000_09A0
pub const PATCH_V0_STOCK_WORD: u32 = 0x5748_4036;
pub const PATCH_V0_PATCHED_WORD: u32 = 0x5748_4037;

/// Disqualified / restricted sites from `SPEC.md` §4.3.2 — hard-blocked in `PatchProfile`.
pub const DISQUALIFIED_DARK_ONLY_VA: u32 = 0x4016_18BC;
pub const DISQUALIFIED_SNAPREDO_VA: u32 = 0x4019_6044;

/// `VerifyOtaFw` (`VA 0x40583fc0`) — never patched on NAND (`I3`), RAM-stubbed only in Path 2B.
pub const VERIFY_OTA_FW_VA: u32 = 0x4058_3FC0;
pub const VERIFY_OTA_FW_END_VA: u32 = 0x4058_40E0;
pub const VERIFY_OTA_FW_RET_VA: u32 = 0x4058_3FC4;
pub const VERIFY_OTA_FW_STUB_WORD0: u32 = 0xE3A0_0000; // mov r0, #0
pub const VERIFY_OTA_FW_STUB_WORD1: u32 = 0xE12F_FF1E; // bx  lr
pub const VERIFY_OTA_FW_STOCK_WORD0: u32 = 0xE92D_4037;
pub const VERIFY_OTA_FW_STOCK_WORD1: u32 = 0xE1A0_4000;
pub const VERIFY_OTA_FW_CACHE_BASE: u32 = 0x4058_3FC0;

/// `SetupMenuVersionUpCheck` version-floor branch (`VA 0x4048622c`: `9a000006 bls -> nop`).
pub const SETUP_VERSION_GATE_VA: u32 = 0x4048_622C;
pub const SETUP_VERSION_GATE_STOCK_WORD: u32 = 0x9A00_0006;
pub const SETUP_VERSION_GATE_NOP_WORD: u32 = 0xE1A0_0000;
pub const SETUP_VERSION_GATE_CACHE_BASE: u32 = 0x4048_6220;
pub const CACHE_LINE_CLEAN_SIZE: u32 = 0x40;

// ---------------------------------------------------------------------------
// Zero-teardown SD sentinel, BootKey, and USB protocol constants (§3.1–§3.4)
// ---------------------------------------------------------------------------

pub const ENABLE_TEST_FILENAME: &str = "EnableTest.txt";
pub const ENABLE_TEST_CANONICAL_CONTENT: &[u8] = b"1\n";
pub const RECOVERY_BRN_FILENAME: &str = "firmware.brn";
pub const FPUPDATE_FILENAME: &str = "FPUPDATE.DAT";
pub const PATH2A_DRAM_FILENAME: &str = "X5_DRAM.BIN";
pub const PATH2A_VERIFY_FILENAME: &str = "X5_VERIFY.BIN";
pub const BACKUP_MANIFEST_FILENAME: &str = "backup-manifest.json";

pub const BOOT_KEY_PLAYBACK: u32 = 0x0000_0002;
pub const BOOT_KEY_SWITCH_MOVIE: u32 = 0x0010_0000;
pub const BOOT_KEY_SWITCH_FLASH_ON: u32 = 0x0020_0000;
pub const BOOT_KEY_CLBT_MASK: u32 =
    BOOT_KEY_PLAYBACK | BOOT_KEY_SWITCH_MOVIE | BOOT_KEY_SWITCH_FLASH_ON; // 0x0030_0002

pub const USB_VID_ICATCH: u16 = 0x2AAD;
pub const USB_PID_APITEST: u16 = 0x6500;
pub const USB_PID_PCCAM: u16 = 0x6503;
pub const USB_APITEST_CONFIG: u8 = 1;
pub const USB_APITEST_CLAIM_INTERFACE: u8 = 0;

pub const EP0_BM_REQ_VENDOR_OUT: u8 = 0x40;
pub const EP0_B_REQ_DBG_MSG: u8 = 0xC2;
pub const EP0_W_VALUE_THREADX: u16 = 0x0000;
pub const EP0_W_VALUE_LINUX: u16 = 0x0001;
pub const EP0_W_INDEX_DBG_MSG: u16 = 0x100D;
pub const EP0_DBG_HEADER_LEN: usize = 64;

/// Hard ceiling for `wValue = 0` (`cmdLineExec` 132-B stack buffer at `VA 0x401efd50`).
pub const MAX_THREADX_CMD_LEN: usize = 127;

/// Hard ceiling for `wValue = 1` / `wifi cmd` (`param[64]` stack buffer at `VA 0x406185f0`, `I6`).
/// `L + 5 <= 63` keeps `param[63] == 0x00`; `L >= 59` loses NUL, `>= 64` hits `r4..r7`, `>= 80` `lr`.
pub const MAX_LINUX_CMD_LEN: usize = 58;

/// Hard ceiling for `wifi linux 5 <tok>` (`"5 " || tok` of length `len + 2 <= 63` in `param[64]`).
pub const MAX_LINUX5_TOKEN_LEN: usize = 61;

/// Hard ceiling for Path 1B UVC Extension Unit `CS = 0x1C` (`EUC_SERVNO_FWD_CMD`, §3.3.2).
pub const MAX_UVC_CMD_LEN: usize = 120;
pub const UVC_XU_CS_FWD_CMD: u8 = 0x1C;
pub const UVC_FWD_CMD_PREFIX: [u8; 4] = [0x03, 0xFF, 0x00, 0x00];

pub const EP0_BM_REQ_VENDOR_IN: u8 = 0xC0;
pub const EP0_B_REQ_CLBT_READ: u8 = 0xC0;
pub const EP0_W_VALUE_CLBT_READ: u16 = 0x0000;
pub const EP0_W_INDEX_G_DBG: u16 = 0x0049;
pub const EP0_G_DBG_LEN: usize = 1024;
pub const G_DBG_MSG_OFFSET: usize = 0x00;
pub const G_DBG_PARA_OFFSET: usize = 0x04;
pub const G_DBG_INPUTLEN_OFFSET: usize = 0x08;
pub const G_DBG_STATUS_OFFSET: usize = 0x10;
pub const G_DBG_STATUS_PENDING: u32 = 0;
pub const G_DBG_STATUS_COMPLETE: u32 = 1;
pub const G_DBG_STATUS_LEN_ERROR: u32 = 2;
pub const G_DBG_STATUS_BAD_WVALUE: u32 = 5;

pub const LINUX_BOOT_SETTLE_MS: u32 = 5_000;
pub const LINUX_AMPMOUNT_SETTLE_MS: u32 = 1_000;

/// Default high-DRAM scratch address for `rsvfwr` / `write` (override after `mem` check in V2).
pub const DEFAULT_FW1_SCRATCH_VA: u32 = 0x4400_0000;

// ---------------------------------------------------------------------------
// Pre-flight thresholds & per-camera preserved files (§2.3, §4.2, §5.2)
// ---------------------------------------------------------------------------

pub const MIN_INSTALL_BATTERY_PERCENT: u8 = 80;
pub const MIN_INSTALL_SD_HEADROOM_BYTES: u64 = 512 * 1024 * 1024;
pub const MIN_BACKUP_SD_FREE_BYTES: u64 = 1024 * 1024 * 1024;
pub const MIN_TRIAL_SD_FREE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

pub const COLD_BIN_VFS_PATH: &str = r"A:\RO_RES\COLD.BIN";
pub const COLDDATA_MEMBER_NAME: &str = "COLDDATA.BIN";
pub const COLD_BIN_COLDDATA_OFFSET: usize = 0x80;
pub const COLDDATA_SIZE: usize = 1_024;
pub const COLDDATA_RETAIL_FLAG_OFFSET: usize = 0x0A;
pub const COLDDATA_USB_MODE_OFFSET: usize = 0x6A;
pub const COLDDATA_STOCK_USB_NIBBLE: u16 = 0x08;

pub const LSCIQ_VFS_PATH: &str = r"A:\RO_RES\IQ\LSCIQ.BIN";
pub const LENIQ_VFS_PATH: &str = r"A:\RO_RES\IQ\LENIQ.BIN";
pub const STANDALONE_COLDDATA_VFS_PATH: &str = r"A:\RO_RES\COLDDATA.BIN";
pub const STANDALONE_BADPIX_VFS_PATH: &str = r"A:\RO_RES\BADPIX.BIN";

/// Descriptor for one of the 21 `SUNP BURN HDR 3` preserved per-camera VFS files (`SPEC.md` §2.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hdr3EntrySpec {
    pub index: usize,
    pub fw_offset: u64,
    pub vfs_path: &'static str,
    /// Relative path under `X5_BACKUP/VFS/` (forward-slash normalized for host & SD storage).
    pub backup_rel_path: &'static str,
    /// Must exist on every camera body (vs created-on-demand like `BOOTLSC.BIN` or `LOG_*.BIN`).
    pub mandatory: bool,
    /// Requires independent two-pass read and identical SHA-256 across both passes (`§4.2`).
    pub two_pass_critical: bool,
}

/// All 21 verbatim `SUNP BURN HDR 3` preserved file paths in exact firmware table order.
pub const HDR3_SPECS: [Hdr3EntrySpec; HDR3_ENTRY_COUNT] = [
    Hdr3EntrySpec {
        index: 0,
        fw_offset: 0x09E1_C140,
        vfs_path: r"A:\RO_RES\COLD.BIN",
        backup_rel_path: "A/RO_RES/COLD.BIN",
        mandatory: true,
        two_pass_critical: true,
    },
    Hdr3EntrySpec {
        index: 1,
        fw_offset: 0x09E1_C1B0,
        vfs_path: r"A:\RO_RES\DEFTPXL0.BIN",
        backup_rel_path: "A/RO_RES/DEFTPXL0.BIN",
        mandatory: true,
        two_pass_critical: true,
    },
    Hdr3EntrySpec {
        index: 2,
        fw_offset: 0x09E1_C220,
        vfs_path: r"A:\RO_RES\DEFTPXL1.BIN",
        backup_rel_path: "A/RO_RES/DEFTPXL1.BIN",
        mandatory: true,
        two_pass_critical: true,
    },
    Hdr3EntrySpec {
        index: 3,
        fw_offset: 0x09E1_C290,
        vfs_path: r"A:\RO_RES\BPCAP.BIN",
        backup_rel_path: "A/RO_RES/BPCAP.BIN",
        mandatory: true,
        two_pass_critical: true,
    },
    Hdr3EntrySpec {
        index: 4,
        fw_offset: 0x09E1_C300,
        vfs_path: r"A:\RO_RES\BPVIDEO0.BIN",
        backup_rel_path: "A/RO_RES/BPVIDEO0.BIN",
        mandatory: false,
        two_pass_critical: true,
    },
    Hdr3EntrySpec {
        index: 5,
        fw_offset: 0x09E1_C370,
        vfs_path: r"A:\RO_RES\BPVIDEO1.BIN",
        backup_rel_path: "A/RO_RES/BPVIDEO1.BIN",
        mandatory: false,
        two_pass_critical: true,
    },
    Hdr3EntrySpec {
        index: 6,
        fw_offset: 0x09E1_C3E0,
        vfs_path: r"A:\RO_RES\BPVIDEO2.BIN",
        backup_rel_path: "A/RO_RES/BPVIDEO2.BIN",
        mandatory: false,
        two_pass_critical: true,
    },
    Hdr3EntrySpec {
        index: 7,
        fw_offset: 0x09E1_C450,
        vfs_path: r"A:\RO_RES\BPVIDEO3.BIN",
        backup_rel_path: "A/RO_RES/BPVIDEO3.BIN",
        mandatory: false,
        two_pass_critical: true,
    },
    Hdr3EntrySpec {
        index: 8,
        fw_offset: 0x09E1_C4C0,
        vfs_path: r"A:\RO_RES\BPVIDEO4.BIN",
        backup_rel_path: "A/RO_RES/BPVIDEO4.BIN",
        mandatory: false,
        two_pass_critical: true,
    },
    Hdr3EntrySpec {
        index: 9,
        fw_offset: 0x09E1_C530,
        vfs_path: r"A:\RO_RES\VIDEOPIX0.BIN",
        backup_rel_path: "A/RO_RES/VIDEOPIX0.BIN",
        mandatory: false,
        two_pass_critical: true,
    },
    Hdr3EntrySpec {
        index: 10,
        fw_offset: 0x09E1_C5A0,
        vfs_path: r"A:\RO_RES\VIDEOPIX1.BIN",
        backup_rel_path: "A/RO_RES/VIDEOPIX1.BIN",
        mandatory: false,
        two_pass_critical: true,
    },
    Hdr3EntrySpec {
        index: 11,
        fw_offset: 0x09E1_C610,
        vfs_path: r"A:\RO_RES\VIDEOPIX2.BIN",
        backup_rel_path: "A/RO_RES/VIDEOPIX2.BIN",
        mandatory: false,
        two_pass_critical: true,
    },
    Hdr3EntrySpec {
        index: 12,
        fw_offset: 0x09E1_C680,
        vfs_path: r"A:\RO_RES\VIDEOPIX3.BIN",
        backup_rel_path: "A/RO_RES/VIDEOPIX3.BIN",
        mandatory: false,
        two_pass_critical: true,
    },
    Hdr3EntrySpec {
        index: 13,
        fw_offset: 0x09E1_C6F0,
        vfs_path: r"A:\RO_RES\VIDEOPIX4.BIN",
        backup_rel_path: "A/RO_RES/VIDEOPIX4.BIN",
        mandatory: false,
        two_pass_critical: true,
    },
    Hdr3EntrySpec {
        index: 14,
        fw_offset: 0x09E1_C760,
        vfs_path: r"A:\RO_RES\IQ\LSCIQ.BIN",
        backup_rel_path: "A/RO_RES/IQ/LSCIQ.BIN",
        mandatory: true,
        two_pass_critical: true,
    },
    Hdr3EntrySpec {
        index: 15,
        fw_offset: 0x09E1_C7D0,
        vfs_path: r"A:\RO_RES\IQ\BOOTLSC.BIN",
        backup_rel_path: "A/RO_RES/IQ/BOOTLSC.BIN",
        mandatory: false,
        two_pass_critical: true,
    },
    Hdr3EntrySpec {
        index: 16,
        fw_offset: 0x09E1_C840,
        vfs_path: r"B:\USER_RES\UIBTGPS.BIN",
        backup_rel_path: "B/USER_RES/UIBTGPS.BIN",
        mandatory: false,
        two_pass_critical: true,
    },
    Hdr3EntrySpec {
        index: 17,
        fw_offset: 0x09E1_C8B0,
        vfs_path: r"B:\USER_RES\UIBTRES.BIN",
        backup_rel_path: "B/USER_RES/UIBTRES.BIN",
        mandatory: false,
        two_pass_critical: true,
    },
    Hdr3EntrySpec {
        index: 18,
        fw_offset: 0x09E1_C920,
        vfs_path: r"B:\USER_RES\UIDATA.BIN",
        backup_rel_path: "B/USER_RES/UIDATA.BIN",
        mandatory: false,
        two_pass_critical: true,
    },
    Hdr3EntrySpec {
        index: 19,
        fw_offset: 0x09E1_C990,
        vfs_path: r"B:\USER_RES\LOG_DSC0.BIN",
        backup_rel_path: "B/USER_RES/LOG_DSC0.BIN",
        mandatory: false,
        two_pass_critical: true,
    },
    Hdr3EntrySpec {
        index: 20,
        fw_offset: 0x09E1_CA00,
        vfs_path: r"B:\USER_RES\LOG_FMT0.BIN",
        backup_rel_path: "B/USER_RES/LOG_FMT0.BIN",
        mandatory: false,
        two_pass_critical: true,
    },
];

/// Verbatim 21-element `SUNP BURN HDR 3` VFS path list.
pub const HDR3_PATHS: [&str; HDR3_ENTRY_COUNT] = [
    HDR3_SPECS[0].vfs_path,
    HDR3_SPECS[1].vfs_path,
    HDR3_SPECS[2].vfs_path,
    HDR3_SPECS[3].vfs_path,
    HDR3_SPECS[4].vfs_path,
    HDR3_SPECS[5].vfs_path,
    HDR3_SPECS[6].vfs_path,
    HDR3_SPECS[7].vfs_path,
    HDR3_SPECS[8].vfs_path,
    HDR3_SPECS[9].vfs_path,
    HDR3_SPECS[10].vfs_path,
    HDR3_SPECS[11].vfs_path,
    HDR3_SPECS[12].vfs_path,
    HDR3_SPECS[13].vfs_path,
    HDR3_SPECS[14].vfs_path,
    HDR3_SPECS[15].vfs_path,
    HDR3_SPECS[16].vfs_path,
    HDR3_SPECS[17].vfs_path,
    HDR3_SPECS[18].vfs_path,
    HDR3_SPECS[19].vfs_path,
    HDR3_SPECS[20].vfs_path,
];

/// Supplementary per-camera / optical VFS files archived alongside `HDR3` in Tier 1 (`§2.3, §4.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtraVfsSpec {
    pub vfs_path: &'static str,
    pub backup_rel_path: &'static str,
    pub two_pass_critical: bool,
}

pub const EXTRA_VFS_SPECS: [ExtraVfsSpec; 3] = [
    ExtraVfsSpec {
        vfs_path: LENIQ_VFS_PATH,
        backup_rel_path: "A/RO_RES/IQ/LENIQ.BIN",
        two_pass_critical: false,
    },
    ExtraVfsSpec {
        vfs_path: STANDALONE_COLDDATA_VFS_PATH,
        backup_rel_path: "A/RO_RES/COLDDATA.BIN",
        two_pass_critical: true,
    },
    ExtraVfsSpec {
        vfs_path: STANDALONE_BADPIX_VFS_PATH,
        backup_rel_path: "A/RO_RES/BADPIX.BIN",
        two_pass_critical: false,
    },
];

// ---------------------------------------------------------------------------
// RAW / DNG / LSC / Diagnostics limits (§2.5, §6, §8.6)
// ---------------------------------------------------------------------------

pub const RAW_TRAILER_SIZE: usize = 512;
pub const ICATCH_MAGIC: [u8; 8] = *b"{iCatCh}";
pub const ICATCH_BPP_16: u8 = 0x10;
pub const ICATCH_TYPE_BAYER_RAW: u8 = 0x12;

pub const DEFAULT_MAX_LSC_GAIN: f32 = 4.0;
pub const LSC_PLACEHOLDER_SAMPLE: u16 = 0x6FFE;
pub const LSC_UNITY_SAMPLE: u16 = 0x7000;

pub const GITHUB_ISSUES_NEW_URL: &str = "https://github.com/libimg/camera/issues/new";
pub const MAX_GITHUB_ISSUE_URL_BYTES: usize = 4_096;
pub const MAX_MAILTO_URL_BYTES: usize = 2_000;

// ---------------------------------------------------------------------------
// Digest & hex helpers
// ---------------------------------------------------------------------------

/// Compute SHA-256 over an in-memory byte slice.
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize().into()
}

fn hex_encode_fixed<const N: usize>(digest: &[u8; N]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(N * 2);
    for &b in digest {
        out.push(LUT[(b >> 4) as usize] as char);
        out.push(LUT[(b & 0x0F) as usize] as char);
    }
    out
}

fn hex_decode_fixed<const N: usize>(s: &str) -> Option<[u8; N]> {
    if s.len() != N * 2 {
        return None;
    }
    let bytes = s.as_bytes();
    let mut out = [0u8; N];
    for (i, slot) in out.iter_mut().enumerate() {
        let hi = hex_nibble(bytes[2 * i])?;
        let lo = hex_nibble(bytes[2 * i + 1])?;
        *slot = (hi << 4) | lo;
    }
    Some(out)
}

/// Format a 32-byte SHA-256 digest as 64 lowercase ASCII hex characters.
pub fn hex_encode_32(digest: &[u8; 32]) -> String {
    hex_encode_fixed(digest)
}

/// Parse a 64-character lowercase or uppercase ASCII hex string into `[u8; 32]`.
pub fn hex_decode_32(s: &str) -> Option<[u8; 32]> {
    hex_decode_fixed(s)
}

/// Format a 16-byte digest (e.g. BusyBox `md5sum` transport receipt) as 32 lowercase hex chars.
pub fn hex_encode_16(digest: &[u8; 16]) -> String {
    hex_encode_fixed(digest)
}

/// Parse a 32-character lowercase or uppercase ASCII hex string into `[u8; 16]`.
pub fn hex_decode_16(s: &str) -> Option<[u8; 16]> {
    hex_decode_fixed(s)
}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

const fn decode_sha256_const(hex: &str) -> [u8; 32] {
    let bytes = hex.as_bytes();
    assert!(bytes.len() == 64, "SHA-256 hex literal must be 64 chars");
    let mut out = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        let hi = match hex_nibble(bytes[2 * i]) {
            Some(v) => v,
            None => panic!("invalid hex digit"),
        };
        let lo = match hex_nibble(bytes[2 * i + 1]) {
            Some(v) => v,
            None => panic!("invalid hex digit"),
        };
        out[i] = (hi << 4) | lo;
        i += 1;
    }
    out
}

/// Convert a `DRAM CODE` virtual address (`0x40000000..0x40e38400`) to its `FPUPDATE.DAT` offset.
pub const fn dram_va_to_fw_offset(va: u32) -> Option<u64> {
    if va < DRAM_LOAD_BASE_VA || va >= DRAM_LOAD_END_VA {
        return None;
    }
    Some(DRAM_CODE_OFFSET + (va - DRAM_LOAD_BASE_VA) as u64)
}

/// Convert a `DRAM CODE` virtual address (`0x40000000..0x40e38400`) to its `DRAM CODE` offset.
pub const fn dram_va_to_dram_offset(va: u32) -> Option<u64> {
    if va < DRAM_LOAD_BASE_VA || va >= DRAM_LOAD_END_VA {
        return None;
    }
    Some((va - DRAM_LOAD_BASE_VA) as u64)
}
