#![cfg_attr(not(feature = "std"), no_std)]

//! Read-only firmware container validator, partition safety fence, and
//! clean-room / binary-backed AF & lens parameter models for Ricoh GR III
//! (`KB588`, v2.21), GR IIIx (`KB609`, v1.71), and GR IV (`KB636`, v1.21).
//!
//! With `default-features = false`, only the pure `no_std` clean-room camera
//! parameter models are exposed (used by `gr-af-core`).
//!
//! This crate intentionally contains **no** proprietary firmware bytes, **no**
//! debug unlock tokens, and **no** flashable-image writer or packer.

#[cfg(feature = "std")]
mod extract;
mod model;
#[cfg(feature = "std")]
mod partition;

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
