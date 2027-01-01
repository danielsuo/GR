//! Isolated Ricoh GR IV (`KB636`, `v1.21` / `1.21.10.12`) custom-firmware
//! repack, SquashFS 4.0 LZ4 overlay, `I1`–`I6` / `G1`–`G8` safety audit, and
//! `C:\GR\ENABLE.CFG` opt-in kill-switch core.
//!
//! Strictly isolated from [`super::ricoh_gr`] (`FLASH_INSTALL_ENABLED = false`)
//! and the shared `gr-fw` zero-flash dispatcher (mirroring
//! [`super::fujifilm_xhalf`]). Pure Rust, `#![forbid(unsafe_code)]`, zero C
//! FFI, `wasm32-unknown-unknown`-ready, zero proprietary firmware bytes, and
//! zero debug unlock tokens.
//!
//! [`CFW_FLASH_STAGE_ENABLED`] remains `false` at compile time until the
//! populated patch set completes cold-emulation and hardware readiness gates.

#![forbid(unsafe_code)]

pub mod constants;
pub mod error;
pub mod killswitch;
pub mod patchset;
pub mod release_v1;
pub mod repack;
pub mod safety;
pub mod squashfs;

pub use constants::{
    CaveRegion, FenceCategory, ForbiddenVaRange, PinnedPartition, ALLOWED_RTOS_CAVE_REGIONS,
    CFW_FLASH_STAGE_ENABLED, CFW_KILLSW_FAULT_VA, CFW_KILLSW_FLAGS_VA, CFW_KILLSW_LMA_END_VA,
    CFW_KILLSW_LMA_START_VA, CFW_KILLSW_MAGIC_VA, CFW_KILLSW_SLOT_LEN, FORBIDDEN_RTOS_VA_RANGES,
    GR4_BUILD_REVISION, GR4_MODEL_ID, GR4_MODEL_PAIR, GR4_PRODUCT_NUM, GR4_VARIANT_COUNT,
    GR4_VERSION_TUPLE, GR4_VERSION_WORD, INITFS_ALIGN_BYTES, INITFS_SLRAM0_MAX_LEN,
    RELC_BLOCK_OUT_LEN, RELC_MAX_COMP_IN_LEN, RELC_STOCK_MAX_BLOCK_OUT_LEN, RELC_WINDOW_LEN,
    RTOS_CAVE_A_END_VA, RTOS_CAVE_A_START_VA, RTOS_CAVE_B_END_VA, RTOS_CAVE_B_START_VA,
    RTOS_L1_MMU_RO_END_VA, RTOS_MAX_LEN, RTOS_NORMAL_BOOT_VA, RTOS_RO_EXT_BUDGET_END_VA,
    RTOS_RO_EXT_MAX_END_VA, RTOS_RO_EXT_START_VA, RTOS_SHARED_UI_INIT_VA, RTOS_STOCK_END_VA,
    RTOS_STOCK_LEN, SQUASHFS_BLOCK_SIZE, SQUASHFS_COMP_LZ4, SQUASHFS_STOCK_FLAGS,
    STOCK_V121_INITFS_BYTES_USED, STOCK_V121_INITFS_BYTES_USED_SHA256,
    STOCK_V121_INITFS_INODE_COUNT, STOCK_V121_INITFS_SHA256, STOCK_V121_PACKED_LEN,
    STOCK_V121_PACKED_SHA256, STOCK_V121_PARTITIONS, STOCK_V121_RTOS_SHA256,
    STOCK_V121_UNPACKED_LEN, STOCK_V121_UNPACKED_SHA256,
};
pub use error::{Gr4CfwError, Result};
pub use killswitch::{
    build_enable_sd_stage, check_initial_flash_sd_clean, decode_linux_ipc, encode_enable_cfg,
    evaluate_boot_killswitch, is_stale_flash_root_file, parse_enable_cfg_fail_closed,
    parse_enable_cfg_strict, stage_enable_cfg_to_dir, validate_camera_enable_path, CameraDrive,
    EnableConfig, EnableSdStagePlan, EnableSdStageReceipt, LinuxIpcSlot, RtosKillSwitchSlot,
    CFW_BOOT_MAGIC, CFW_FLAG_AF_ACTUATOR_FENCE, CFW_FLAG_AF_DEFAULT, CFW_FLAG_AF_MASK,
    CFW_FLAG_BATTERY_DEFAULT, CFW_FLAG_BATTERY_T1, CFW_FLAG_BATTERY_T2, CFW_FLAG_BATT_MASK,
    CFW_FLAG_FW_MASK, CFW_FLAG_INSTANT_UI_DEFAULT, CFW_FLAG_INSTANT_UI_T1, CFW_FLAG_INSTANT_UI_T2,
    CFW_FLAG_MASTER_ARMED, CFW_FLAG_UI_MASK, CFW_FLAG_WIFI_DEFAULT, CFW_FLAG_WIFI_MASK,
    CFW_FLAG_WIFI_T1, CFW_FLAG_WIFI_T2, ENABLE_CFG_CAMERA_PATH, ENABLE_CFG_MAX_BYTES,
    ENABLE_CFG_REL_PATH, ENABLE_CFG_SCHEMA, ENABLE_CFG_TARGET, ENABLE_README_CAMERA_PATH,
    ENABLE_README_REL_PATH, LINUX_IPC_FLAGS_VA, LINUX_IPC_MAGIC, LINUX_IPC_MAGIC_VA,
    LINUX_IPC_SLOT_LEN, MENU_POWER_FLAG_MAGIC, MENU_POWER_FLAG_VA,
};
pub use patchset::{
    apply_rtos_patches, find_forbidden_va_overlap, validate_initfs_overlay, InitfsOverlay,
    PatchPillar, PatchSet, RtosCaveBlob, RtosHunk, ValidatedPatchLayout,
};
pub use repack::{
    assemble_unpacked_v121, clamp_relc_match_len, compute_inner_tail_checksum,
    compute_outer_file_checksum, encode_relc_lzss, encode_relc_lzss_streaming,
    pack_container_from_stream, relc_worst_case_raw_stream_len, repack_and_verify_from_verified,
    repack_and_verify_v121, verify_relc_stream_envelope, RelcStreamStats, RepackedFirmware,
};
pub use safety::{
    audit_repacked_against_verified, audit_repacked_v121, evaluate_preflight_gates, parse_partpara,
    require_cfw_flash_stage_enabled, simulate_dsp_fw_update_walk, sum_u32_be, verify_cpu_partition,
    verify_drive_format_table, verify_fenced_firmware_tree, verify_partpara_fit,
    verify_rtos_l1_mmu_ro_exec, verify_sric_partition, verify_stock_v121, verify_version_unbumped,
    DspFwUpdateWalkReport, GateCheck, GateId, InvariantCheck, InvariantId, PartParaEntry,
    PartParaTable, PartitionAuditEntry, PostResStep, PreflightInput, PreflightReport,
    SafetyAuditReport, VerifiedStockV121,
};
pub use squashfs::{
    apply_initfs_overlays, lz4_compress_block, lz4_decompress_block, parse_squashfs_lz4,
    parse_squashfs_superblock, repack_initfs_with_overlays, write_squashfs_lz4, InodeCounts,
    SquashfsEntrySummary, SquashfsNode, SquashfsNodeKind, SquashfsRepackReport, SquashfsSuperblock,
    SquashfsTree,
};
