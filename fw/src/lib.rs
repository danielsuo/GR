#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

//! Multi-camera firmware inspection, verification, capability-tier registry,
//! non-bypassable per-vendor safety fences, and isolated target modules across
//! Ricoh GR (`ricoh-gr-iii`, `ricoh-gr-iiix`, `ricoh-gr-iv`), Panasonic Lumix
//! (`panasonic-gm1`, `panasonic-gm5`, `panasonic-h-fs12032`), Fujifilm X
//! (`fujifilm-x100vi`, `fujifilm-x-t30-iii`, `fujifilm-xf23f2`,
//! `fujifilm-xc15-45`), and Fujifilm X half (`fujifilm-x-half`, `x.5`).
//!
//! With `default-features = false`, the pure `#![no_std]` target catalog,
//! [`FlashSafetyPolicy`] enforcement, and clean-room camera parameter specs are
//! exposed with zero heap or OS dependencies.
//!
//! All vendor-specific container, manifest, partition, extraction, and
//! staging logic is isolated under [`targets`] (with existing Ricoh GR public
//! items re-exported at the crate root for backwards compatibility). This crate
//! contains **no** proprietary firmware bytes and **no** debug unlock tokens.
//! The shared catalog dispatcher, Ricoh GR (`FLASH_INSTALL_ENABLED = false`),
//! Panasonic Lumix, and Fujifilm X targets remain strictly zero-flash; the
//! Fujifilm X half (`X-HF1`) `v2.0.0-x.5.1` `DRAM CODE`-only patcher is
//! isolated strictly inside [`targets::fujifilm_xhalf`] behind mandatory
//! `G1`–`G8` safety gates and exact stock SHA-256 verification.

pub mod catalog;
#[cfg(feature = "std")]
mod error;
pub mod targets;
#[cfg(feature = "std")]
mod zip;

pub use catalog::{
    classify_updater_filename, resolve_camera_target, target_for_ricoh_model,
    CameraTargetDescriptor, CameraTargetId, CapabilitySet, CpuArch, FlashSafetyPolicy, OsKind,
    SupportTier, TargetCapability, TargetKind, VendorId, CAMERA_TARGETS,
    COMMON_BLOCKED_FLASH_DEVICES, COMMON_BLOCKED_FLASH_TOOLS, FUJIFILM_FLASH_SAFETY_POLICY,
    FUJIFILM_XHALF_FLASH_SAFETY_POLICY, PANASONIC_FLASH_SAFETY_POLICY, RICOH_FLASH_SAFETY_POLICY,
};
#[cfg(feature = "std")]
pub use error::{DiagnosticErrorCode, InstallerError};
#[cfg(feature = "std")]
pub use targets::ricoh_gr::{
    apply_patch_manifest_in_ram, build_diagnostics_bundle, build_stage_a_pack, build_stage_a_zip,
    build_stock_backup_zip, check_sd_root_clean, evaluate_preflight_gates, format_display_version,
    format_internal_version, inspect_firmware_input, is_root_firmware_filename,
    parse_container_footer, parse_container_header, parse_model_slug, parse_partitions,
    plan_sd_cleanup, release_for_model, request_flash_build, run_fence_self_test, sha256_hex,
    sum_u32_le, sum_u32_le_padded, summarize_partitions, unpack_container, unpack_lzss_type2,
    validate_backup_receipt, verify_firmware_input, verify_readback_digest,
    verify_stock_backup_zip, verify_unpacked_checksum, BackupManifest, ContainerFooter,
    ContainerHeader, DiagnosticsBundle, DiagnosticsSnapshot, ExpectedPartition, ExtractedAfTables,
    ExtractedGr4Rosetta, ExtractedLensParams, ExtractedZafConfig, FenceProbeResult,
    FencedPartitionDigest, FirmwareImage, FirmwareInputKind, FirmwareInspection, FirmwareRelease,
    FirmwareVerificationReport, FlashBuildRequest, FocusLimiterPreset, FwError, HybridAfProfile,
    InRamPatchBuild, IssueCategory, PartitionEntry, PartitionKind, PartitionPatchDelta,
    PartitionSafetyPolicy, PartitionSummary, PartitionTable, PatchDryRunReceipt, PatchManifest,
    PatchRecord, PatchSpec, PreflightInput, PreflightReport, ReadbackReceipt, ResEntry,
    SafetyFenceSummary, SafetyViolation, SdCleanupPlan, SdRootEntry, StageAConfig, StageAManifest,
    StageAPack, StageARequest, StagedFileDigest, StagedTextFile, VariantEntry,
    VerifiedBackupReceipt, VerifiedFirmware, APP_VERSION, BACKUP_MANIFEST_FILENAME,
    BACKUP_MANIFEST_SCHEMA, BACKUP_SD_DIR, BOOTPARA_LOAD_VA, BOOT_LOAD_VA, CONTAINER_FOOTER_LEN,
    CONTAINER_FW_TYPE, CONTAINER_HEADER_LEN, CONTAINER_MARKER, FLASH_INSTALL_ENABLED,
    INITFS_LOAD_VA, KNOWN_ROOT_FW_FILES, LINUX_LOAD_VA, MANAGED_SD_DIRS,
    MAX_GITHUB_ISSUE_URL_BYTES, MAX_PACKED_LEN, MAX_RICOH_UNPACKED_LEN, MAX_UNPACKED_LEN,
    MIN_INSTALL_BATTERY_PERCENT, MIN_SD_FREE_BYTES, MODEL_ID_GR4_HDF, MODEL_ID_GR4_MONOCHROME,
    PARTITION_HEADER_LEN, PATCH_MANIFEST_SCHEMA, RTOS_LOAD_VA, STAGE_A_CONFIG_SCHEMA, STAGE_A_DIR,
    STAGE_A_MANIFEST_SCHEMA, STREAM_CHUNK_SIZE, SUPPORTED_RELEASES, VARIANT_ENTRY_LEN,
};
pub use targets::ricoh_gr::{
    CafTable, CameraModel, CameraSpec, FirmwareManifest, LensSpec, MotorDriver, OpticsSpec,
    PdafSpec, RampStep, SensorKind, CAF_TIER_COUNT, STANDARD_APSC_COC_UM, ZAF_NORM_X, ZAF_NORM_Y,
};
#[cfg(feature = "std")]
pub use targets::{
    compute_structural_summary, ensure_target_capability, gate_target_capability_for_input,
    inspect_firmware_bytes, resolve_target_or_err, stage_trial_pack_for_target,
    validate_target_sd_staging_path, EntropySummary, HeaderAsciiToken, InspectionStatus,
    MultiCameraInspection, SafetyTierSummary, SectionRegime, StructuralSection, StructuralSummary,
    VendorInspectionDetail, ENTROPY_WINDOW_BYTES, HEADER_ASCII_SCAN_BYTES, MAX_HEADER_ASCII_TOKENS,
    MAX_LAYOUT_SECTIONS, MIN_INSPECT_BYTES,
};
#[cfg(feature = "std")]
pub use zip::{
    extract_zip_entry, list_zip_entries, looks_like_zip, validate_rel_path, write_store_zip,
    ZipEntryMeta,
};
