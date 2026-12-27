//! Typed error model and closed non-PII diagnostic error codes shared by
//! `gr-fw`, `gr-wasm`, and `gr-cli`.

use crate::catalog::{CameraTargetId, SupportTier, TargetCapability};
use crate::targets::ricoh_gr::{CameraModel, PartitionKind, SafetyViolation};
use serde::{Deserialize, Serialize};
use std::fmt;
use thiserror::Error;

/// Closed allowlist of machine-readable, path-free error codes safe to emit in
/// UI status banners, CLI output, and opt-in diagnostic reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DiagnosticErrorCode {
    None,
    EFwNotGr,
    EFwTruncated,
    EFwSizeMismatch,
    EFwHeaderInvalid,
    EFwModelMismatch,
    EFwUnsupportedVersion,
    EFwUnsupportedVariant,
    EFwSha256Mismatch,
    EPartSum32Mismatch,
    EFwLzssInvalid,
    EFwZipInvalid,
    EFwPartitionInvalid,
    EPatchInvalid,
    EPatchForbiddenPartition,
    EPatchOutOfBounds,
    EPatchOverlap,
    EPatchPreimageMismatch,
    EPatchBaseMismatch,
    EBackupRequired,
    EBackupInvalid,
    EBackupMismatch,
    ESdDirtyRoot,
    ESdReadbackMismatch,
    ESdPathInvalid,
    EBatteryLow,
    ERiskAckRequired,
    EFlashInstallGated,
    ETargetUnknown,
    ETargetUnsupported,
    ETargetMismatch,
    ESafetyPolicyBlocked,
    EDiagnosticsInvalid,
    EIo,
}

impl DiagnosticErrorCode {
    pub const ALL: [Self; 34] = [
        Self::None,
        Self::EFwNotGr,
        Self::EFwTruncated,
        Self::EFwSizeMismatch,
        Self::EFwHeaderInvalid,
        Self::EFwModelMismatch,
        Self::EFwUnsupportedVersion,
        Self::EFwUnsupportedVariant,
        Self::EFwSha256Mismatch,
        Self::EPartSum32Mismatch,
        Self::EFwLzssInvalid,
        Self::EFwZipInvalid,
        Self::EFwPartitionInvalid,
        Self::EPatchInvalid,
        Self::EPatchForbiddenPartition,
        Self::EPatchOutOfBounds,
        Self::EPatchOverlap,
        Self::EPatchPreimageMismatch,
        Self::EPatchBaseMismatch,
        Self::EBackupRequired,
        Self::EBackupInvalid,
        Self::EBackupMismatch,
        Self::ESdDirtyRoot,
        Self::ESdReadbackMismatch,
        Self::ESdPathInvalid,
        Self::EBatteryLow,
        Self::ERiskAckRequired,
        Self::EFlashInstallGated,
        Self::ETargetUnknown,
        Self::ETargetUnsupported,
        Self::ETargetMismatch,
        Self::ESafetyPolicyBlocked,
        Self::EDiagnosticsInvalid,
        Self::EIo,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "NONE",
            Self::EFwNotGr => "E_FW_NOT_GR",
            Self::EFwTruncated => "E_FW_TRUNCATED",
            Self::EFwSizeMismatch => "E_FW_SIZE_MISMATCH",
            Self::EFwHeaderInvalid => "E_FW_HEADER_INVALID",
            Self::EFwModelMismatch => "E_FW_MODEL_MISMATCH",
            Self::EFwUnsupportedVersion => "E_FW_UNSUPPORTED_VERSION",
            Self::EFwUnsupportedVariant => "E_FW_UNSUPPORTED_VARIANT",
            Self::EFwSha256Mismatch => "E_FW_SHA256_MISMATCH",
            Self::EPartSum32Mismatch => "E_PART_SUM32_MISMATCH",
            Self::EFwLzssInvalid => "E_FW_LZSS_INVALID",
            Self::EFwZipInvalid => "E_FW_ZIP_INVALID",
            Self::EFwPartitionInvalid => "E_FW_PARTITION_INVALID",
            Self::EPatchInvalid => "E_PATCH_INVALID",
            Self::EPatchForbiddenPartition => "E_PATCH_FORBIDDEN_PARTITION",
            Self::EPatchOutOfBounds => "E_PATCH_OUT_OF_BOUNDS",
            Self::EPatchOverlap => "E_PATCH_OVERLAP",
            Self::EPatchPreimageMismatch => "E_PATCH_PREIMAGE_MISMATCH",
            Self::EPatchBaseMismatch => "E_PATCH_BASE_MISMATCH",
            Self::EBackupRequired => "E_BACKUP_REQUIRED",
            Self::EBackupInvalid => "E_BACKUP_INVALID",
            Self::EBackupMismatch => "E_BACKUP_MISMATCH",
            Self::ESdDirtyRoot => "E_SD_DIRTY_ROOT",
            Self::ESdReadbackMismatch => "E_SD_READBACK_MISMATCH",
            Self::ESdPathInvalid => "E_SD_PATH_INVALID",
            Self::EBatteryLow => "E_BATTERY_LOW",
            Self::ERiskAckRequired => "E_RISK_ACK_REQUIRED",
            Self::EFlashInstallGated => "E_FLASH_INSTALL_GATED",
            Self::ETargetUnknown => "E_TARGET_UNKNOWN",
            Self::ETargetUnsupported => "E_TARGET_UNSUPPORTED",
            Self::ETargetMismatch => "E_TARGET_MISMATCH",
            Self::ESafetyPolicyBlocked => "E_SAFETY_POLICY_BLOCKED",
            Self::EDiagnosticsInvalid => "E_DIAGNOSTICS_INVALID",
            Self::EIo => "E_IO",
        }
    }
}

impl fmt::Display for DiagnosticErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Typed domain error for container verification, backup, SD staging, and
/// in-RAM patch-manifest inspection.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum InstallerError {
    #[error("{0}")]
    NotGrFirmware(String),

    #[error("firmware file is truncated: expected at least {expected} bytes, got {actual} bytes")]
    Truncated { expected: usize, actual: usize },

    #[error(
        "firmware size mismatch for {component}: expected {expected} bytes, got {actual} bytes"
    )]
    SizeMismatch {
        component: &'static str,
        expected: usize,
        actual: usize,
    },

    #[error("invalid Ricoh firmware container header/footer: {0}")]
    HeaderInvalid(String),

    #[error(
        "model mismatch: selected {} ({}), but file is for {} ({})",
        expected.display_name(),
        expected.code(),
        detected.display_name(),
        detected.code()
    )]
    ModelMismatch {
        expected: CameraModel,
        detected: CameraModel,
        detected_version: String,
    },

    #[error(
        "unsupported firmware version for {}: detected v{detected_version} (internal {detected_internal}), supported v{supported_version}",
        model.display_name()
    )]
    UnsupportedVersion {
        model: CameraModel,
        detected_version: String,
        detected_internal: String,
        supported_version: String,
        size_bytes: usize,
        sha256: String,
    },

    #[error("unsupported Ricoh GR variant ({variant_label}): {reason}")]
    UnsupportedVariant {
        variant_label: String,
        model_id: Option<u16>,
        detected_version: Option<String>,
        size_bytes: usize,
        sha256: String,
        reason: String,
    },

    #[error("SHA-256 mismatch for {component}: expected {expected}, got {actual}{detail}")]
    Sha256Mismatch {
        component: &'static str,
        expected: String,
        actual: String,
        detail: String,
    },

    #[error(
        "sum32 checksum mismatch for {component}: expected 0x{expected:08x}, got 0x{actual:08x}"
    )]
    PartSum32Mismatch {
        component: String,
        expected: u32,
        actual: u32,
    },

    #[error("invalid Type-2 LZSS stream: {0}")]
    LzssInvalid(String),

    #[error("invalid ZIP archive: {0}")]
    ZipInvalid(String),

    #[error("invalid partition table: {0}")]
    PartitionInvalid(String),

    #[error("invalid patch manifest: {0}")]
    PatchInvalid(String),

    #[error("safety fence rejected write to forbidden partition {partition}")]
    PatchForbiddenPartition { partition: PartitionKind },

    #[error(
        "patch at relative offset {offset} (len {len}) exceeds {partition} payload size {payload_len}"
    )]
    PatchOutOfBounds {
        partition: PartitionKind,
        offset: usize,
        len: usize,
        payload_len: usize,
    },

    #[error(
        "overlapping patch records in {partition}: [{first_start}..{first_end}) and [{second_start}..{second_end})"
    )]
    PatchOverlap {
        partition: PartitionKind,
        first_start: usize,
        first_end: usize,
        second_start: usize,
        second_end: usize,
    },

    #[error(
        "patch preimage SHA-256 mismatch in {partition} at offset {offset}: expected {expected}, got {actual}"
    )]
    PatchPreimageMismatch {
        partition: PartitionKind,
        offset: usize,
        expected: String,
        actual: String,
    },

    #[error("patch manifest base mismatch: {0}")]
    PatchBaseMismatch(String),

    #[error("a verified stock firmware backup is required before any flash build")]
    BackupRequired,

    #[error("invalid stock backup archive: {0}")]
    BackupInvalid(String),

    #[error("stock backup mismatch: {0}")]
    BackupMismatch(String),

    #[error("SD card root already contains firmware update file(s): {}", files.join(", "))]
    SdDirtyRoot { files: Vec<String> },

    #[error(
        "SD readback mismatch for {rel_path}: expected {expected_len} B ({expected_sha256}), got {actual_len} B ({actual_sha256})"
    )]
    SdReadbackMismatch {
        rel_path: String,
        expected_len: u64,
        expected_sha256: String,
        actual_len: u64,
        actual_sha256: String,
    },

    #[error("unsafe relative SD path: {0}")]
    SdPathInvalid(String),

    #[error("battery level {actual}% is below the required minimum of {minimum}%")]
    BatteryLow { actual: u8, minimum: u8 },

    #[error("explicit risk and warranty acknowledgement is required")]
    RiskAckRequired,

    #[error(
        "on-camera flash promotion is disabled (flashInstallEnabled = false): simulator/emulator-verified only, awaiting physical-hardware sign-off"
    )]
    FlashInstallGated,

    #[error("unknown camera or lens target: {0} (run `gr targets` to list registered slugs)")]
    UnknownTarget(String),

    #[error(
        "capability `{capability}` is not supported for target `{target}` (tier `{tier}`): zero-flash safety policy fails closed (use `gr inspect` for read-only inspection or `gr targets` for capability matrix)"
    )]
    UnsupportedForTarget {
        target: CameraTargetId,
        tier: SupportTier,
        capability: TargetCapability,
    },

    #[error("target mismatch for `{target}`: {reason}")]
    TargetMismatch {
        target: CameraTargetId,
        reason: String,
    },

    #[error("zero-flash safety policy blocked operation for `{target}`: {reason}")]
    SafetyPolicyBlocked {
        target: CameraTargetId,
        reason: String,
    },

    #[error("invalid diagnostics payload: {0}")]
    DiagnosticsInvalid(String),

    #[error("I/O error: {0}")]
    Io(String),
}

impl InstallerError {
    pub const fn diagnostic_code(&self) -> DiagnosticErrorCode {
        match self {
            Self::NotGrFirmware(_) => DiagnosticErrorCode::EFwNotGr,
            Self::Truncated { .. } => DiagnosticErrorCode::EFwTruncated,
            Self::SizeMismatch { .. } => DiagnosticErrorCode::EFwSizeMismatch,
            Self::HeaderInvalid(_) => DiagnosticErrorCode::EFwHeaderInvalid,
            Self::ModelMismatch { .. } => DiagnosticErrorCode::EFwModelMismatch,
            Self::UnsupportedVersion { .. } => DiagnosticErrorCode::EFwUnsupportedVersion,
            Self::UnsupportedVariant { .. } => DiagnosticErrorCode::EFwUnsupportedVariant,
            Self::Sha256Mismatch { .. } => DiagnosticErrorCode::EFwSha256Mismatch,
            Self::PartSum32Mismatch { .. } => DiagnosticErrorCode::EPartSum32Mismatch,
            Self::LzssInvalid(_) => DiagnosticErrorCode::EFwLzssInvalid,
            Self::ZipInvalid(_) => DiagnosticErrorCode::EFwZipInvalid,
            Self::PartitionInvalid(_) => DiagnosticErrorCode::EFwPartitionInvalid,
            Self::PatchInvalid(_) => DiagnosticErrorCode::EPatchInvalid,
            Self::PatchForbiddenPartition { .. } => DiagnosticErrorCode::EPatchForbiddenPartition,
            Self::PatchOutOfBounds { .. } => DiagnosticErrorCode::EPatchOutOfBounds,
            Self::PatchOverlap { .. } => DiagnosticErrorCode::EPatchOverlap,
            Self::PatchPreimageMismatch { .. } => DiagnosticErrorCode::EPatchPreimageMismatch,
            Self::PatchBaseMismatch(_) => DiagnosticErrorCode::EPatchBaseMismatch,
            Self::BackupRequired => DiagnosticErrorCode::EBackupRequired,
            Self::BackupInvalid(_) => DiagnosticErrorCode::EBackupInvalid,
            Self::BackupMismatch(_) => DiagnosticErrorCode::EBackupMismatch,
            Self::SdDirtyRoot { .. } => DiagnosticErrorCode::ESdDirtyRoot,
            Self::SdReadbackMismatch { .. } => DiagnosticErrorCode::ESdReadbackMismatch,
            Self::SdPathInvalid(_) => DiagnosticErrorCode::ESdPathInvalid,
            Self::BatteryLow { .. } => DiagnosticErrorCode::EBatteryLow,
            Self::RiskAckRequired => DiagnosticErrorCode::ERiskAckRequired,
            Self::FlashInstallGated => DiagnosticErrorCode::EFlashInstallGated,
            Self::UnknownTarget(_) => DiagnosticErrorCode::ETargetUnknown,
            Self::UnsupportedForTarget { .. } => DiagnosticErrorCode::ETargetUnsupported,
            Self::TargetMismatch { .. } => DiagnosticErrorCode::ETargetMismatch,
            Self::SafetyPolicyBlocked { .. } => DiagnosticErrorCode::ESafetyPolicyBlocked,
            Self::DiagnosticsInvalid(_) => DiagnosticErrorCode::EDiagnosticsInvalid,
            Self::Io(_) => DiagnosticErrorCode::EIo,
        }
    }

    pub fn from_safety_violation(v: SafetyViolation) -> Self {
        match v {
            SafetyViolation::ForbiddenPartition(partition) => {
                Self::PatchForbiddenPartition { partition }
            }
            SafetyViolation::OutOfBounds {
                partition,
                offset,
                len,
                payload_len,
            } => Self::PatchOutOfBounds {
                partition,
                offset,
                len,
                payload_len,
            },
            other => Self::PatchInvalid(other.to_string()),
        }
    }
}
