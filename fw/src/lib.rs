#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

//! Read-only firmware container validator, partition safety fence,
//! non-destructive SD staging helpers, and clean-room / binary-backed AF & lens
//! parameter models for Ricoh GR III (`KB588`, v2.21), GR IIIx (`KB609`, v1.71),
//! and GR IV (`KB636`, v1.21).
//!
//! With `default-features = false`, only the pure `no_std` clean-room camera
//! parameter models are exposed (used by `gr-af-core`).
//!
//! This crate intentionally contains **no** proprietary firmware bytes, **no**
//! debug unlock tokens, and **no** flashable-image writer or packer.

#[cfg(feature = "std")]
mod container;
#[cfg(feature = "std")]
mod error;
#[cfg(feature = "std")]
mod extract;
mod model;
#[cfg(feature = "std")]
mod partition;
#[cfg(feature = "std")]
mod stage;
#[cfg(feature = "std")]
mod zip;

#[cfg(feature = "std")]
pub use container::{
    format_display_version, format_internal_version, inspect_firmware_input,
    parse_container_footer, parse_container_header, parse_model_slug, release_for_model,
    sum_u32_le_padded, summarize_partitions, unpack_container, unpack_lzss_type2,
    verify_firmware_input, ContainerFooter, ContainerHeader, ExpectedPartition, FirmwareInputKind,
    FirmwareInspection, FirmwareRelease, FirmwareVerificationReport, PartitionSummary,
    SafetyFenceSummary, VariantEntry, VerifiedFirmware, APP_VERSION, CONTAINER_FOOTER_LEN,
    CONTAINER_FW_TYPE, CONTAINER_HEADER_LEN, CONTAINER_MARKER, FLASH_INSTALL_ENABLED,
    MAX_PACKED_LEN, MAX_UNPACKED_LEN, MIN_INSTALL_BATTERY_PERCENT, MIN_SD_FREE_BYTES,
    MODEL_ID_GR4_HDF, MODEL_ID_GR4_MONOCHROME, STREAM_CHUNK_SIZE, SUPPORTED_RELEASES,
    VARIANT_ENTRY_LEN,
};
#[cfg(feature = "std")]
pub use error::{DiagnosticErrorCode, InstallerError};
#[cfg(feature = "std")]
pub use extract::{
    ExtractedAfTables, ExtractedGr4Rosetta, ExtractedLensParams, ExtractedZafConfig, FirmwareImage,
};
pub use model::{
    CafTable, CameraModel, CameraSpec, FirmwareManifest, LensSpec, MotorDriver, OpticsSpec,
    PdafSpec, RampStep, SensorKind, CAF_TIER_COUNT, STANDARD_APSC_COC_UM, ZAF_NORM_X, ZAF_NORM_Y,
};
#[cfg(feature = "std")]
pub use partition::{
    parse_partitions, sha256_hex, sum_u32_le, verify_unpacked_checksum, FwError, PartitionEntry,
    PartitionKind, PartitionSafetyPolicy, PartitionTable, PatchSpec, ResEntry, SafetyViolation,
    BOOTPARA_LOAD_VA, BOOT_LOAD_VA, INITFS_LOAD_VA, LINUX_LOAD_VA, PARTITION_HEADER_LEN,
    RTOS_LOAD_VA,
};
#[cfg(feature = "std")]
pub use stage::{
    apply_patch_manifest_in_ram, build_diagnostics_bundle, build_stage_a_pack, build_stage_a_zip,
    build_stock_backup_zip, check_sd_root_clean, evaluate_preflight_gates,
    is_root_firmware_filename, plan_sd_cleanup, request_flash_build, run_fence_self_test,
    validate_backup_receipt, verify_readback_digest, verify_stock_backup_zip, BackupManifest,
    DiagnosticsBundle, DiagnosticsSnapshot, FenceProbeResult, FencedPartitionDigest,
    FlashBuildRequest, FocusLimiterPreset, HybridAfProfile, InRamPatchBuild, IssueCategory,
    PartitionPatchDelta, PatchDryRunReceipt, PatchManifest, PatchRecord, PreflightInput,
    PreflightReport, ReadbackReceipt, SdCleanupPlan, SdRootEntry, StageAConfig, StageAManifest,
    StageAPack, StageARequest, StagedFileDigest, StagedTextFile, VerifiedBackupReceipt,
    BACKUP_MANIFEST_FILENAME, BACKUP_MANIFEST_SCHEMA, BACKUP_SD_DIR, KNOWN_ROOT_FW_FILES,
    MANAGED_SD_DIRS, MAX_GITHUB_ISSUE_URL_BYTES, PATCH_MANIFEST_SCHEMA, STAGE_A_CONFIG_SCHEMA,
    STAGE_A_DIR, STAGE_A_MANIFEST_SCHEMA,
};
#[cfg(feature = "std")]
pub use zip::{
    extract_zip_entry, list_zip_entries, looks_like_zip, validate_rel_path, write_store_zip,
    ZipEntryMeta,
};
