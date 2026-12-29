//! Typed error model and closed non-PII diagnostic error codes (`SPEC.md` §8.6.3).

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Convenience result alias for all `x5-core` operations.
pub type Result<T> = core::result::Result<T, X5Error>;

/// Closed allowlist of machine-readable, path-free error codes safe to emit in
/// [`super::diagnostics::DiagnosticsSnapshot`] and pre-filled issue URLs (`SPEC.md` §8.6.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DiagnosticErrorCode {
    None,
    EFwSizeMismatch,
    EFwSha256Mismatch,
    EFwUnsupportedVersion,
    EFwNotXHalf,
    EFwHeaderInvalid,
    EFwIspModified,
    EFwPatchWordMismatch,
    EFwPatchForbidden,
    EFwDiffViolation,
    EFwChecksumNonzero,
    EUsbNoDevice,
    EUsbWrongDevice,
    EUsbSecurityError,
    EUsbIo,
    EUsbCmdInvalid,
    EUsbEp0ShortRead,
    EUsbEp0Status2,
    EUsbEp0Status5,
    EUsbEp0UnexpectedStatus,
    EUsbTimeout,
    EBackupManifestInvalid,
    EBackupMissingFile,
    EBackupHashMismatch,
    EBackupColdInvalid,
    EBackupLsciqInvalid,
    EBackupFw1Mismatch,
    EBackupMtdMismatch,
    EBackupRecoveryMissing,
    ETier0NotVerified,
    ESdReadbackMismatch,
    ESdLowSpace,
    ESdSentinelInvalid,
    ESdDirtyRoot,
    EBatteryLow,
    EBootNotFresh,
    EPath2aVerifyMismatch,
    ERawTrailerInvalid,
    ERawSizeMismatch,
    EDakMismatch,
    EFif1Invalid,
    ELscInvalid,
    ELeniqInvalid,
    EExifInvalid,
    EDngSelfCheck,
    EDiagnosticsInvalid,
    EUrlTooLong,
    EIo,
}

impl DiagnosticErrorCode {
    /// Canonical uppercase identifier matching `SPEC.md` §8.6.3.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "NONE",
            Self::EFwSizeMismatch => "E_FW_SIZE_MISMATCH",
            Self::EFwSha256Mismatch => "E_FW_SHA256_MISMATCH",
            Self::EFwUnsupportedVersion => "E_FW_UNSUPPORTED_VERSION",
            Self::EFwNotXHalf => "E_FW_NOT_XHALF",
            Self::EFwHeaderInvalid => "E_FW_HEADER_INVALID",
            Self::EFwIspModified => "E_FW_ISP_MODIFIED",
            Self::EFwPatchWordMismatch => "E_FW_PATCH_WORD_MISMATCH",
            Self::EFwPatchForbidden => "E_FW_PATCH_FORBIDDEN",
            Self::EFwDiffViolation => "E_FW_DIFF_VIOLATION",
            Self::EFwChecksumNonzero => "E_FW_CHECKSUM_NONZERO",
            Self::EUsbNoDevice => "E_USB_NO_DEVICE",
            Self::EUsbWrongDevice => "E_USB_WRONG_DEVICE",
            Self::EUsbSecurityError => "E_USB_SECURITY_ERROR",
            Self::EUsbIo => "E_USB_IO",
            Self::EUsbCmdInvalid => "E_USB_CMD_INVALID",
            Self::EUsbEp0ShortRead => "E_USB_EP0_SHORT_READ",
            Self::EUsbEp0Status2 => "E_USB_EP0_STATUS_2",
            Self::EUsbEp0Status5 => "E_USB_EP0_STATUS_5",
            Self::EUsbEp0UnexpectedStatus => "E_USB_EP0_UNEXPECTED_STATUS",
            Self::EUsbTimeout => "E_USB_TIMEOUT",
            Self::EBackupManifestInvalid => "E_BACKUP_MANIFEST_INVALID",
            Self::EBackupMissingFile => "E_BACKUP_MISSING_FILE",
            Self::EBackupHashMismatch => "E_BACKUP_HASH_MISMATCH",
            Self::EBackupColdInvalid => "E_BACKUP_COLD_INVALID",
            Self::EBackupLsciqInvalid => "E_BACKUP_LSCIQ_INVALID",
            Self::EBackupFw1Mismatch => "E_BACKUP_FW1_MISMATCH",
            Self::EBackupMtdMismatch => "E_BACKUP_MTD_MISMATCH",
            Self::EBackupRecoveryMissing => "E_BACKUP_RECOVERY_MISSING",
            Self::ETier0NotVerified => "E_TIER0_NOT_VERIFIED",
            Self::ESdReadbackMismatch => "E_SD_READBACK_MISMATCH",
            Self::ESdLowSpace => "E_SD_LOW_SPACE",
            Self::ESdSentinelInvalid => "E_SD_SENTINEL_INVALID",
            Self::ESdDirtyRoot => "E_SD_DIRTY_ROOT",
            Self::EBatteryLow => "E_BATTERY_LOW",
            Self::EBootNotFresh => "E_BOOT_NOT_FRESH",
            Self::EPath2aVerifyMismatch => "E_PATH2A_VERIFY_MISMATCH",
            Self::ERawTrailerInvalid => "E_RAW_TRAILER_INVALID",
            Self::ERawSizeMismatch => "E_RAW_SIZE_MISMATCH",
            Self::EDakMismatch => "E_DAK_MISMATCH",
            Self::EFif1Invalid => "E_FIF1_INVALID",
            Self::ELscInvalid => "E_LSC_INVALID",
            Self::ELeniqInvalid => "E_LENIQ_INVALID",
            Self::EExifInvalid => "E_EXIF_INVALID",
            Self::EDngSelfCheck => "E_DNG_SELF_CHECK",
            Self::EDiagnosticsInvalid => "E_DIAGNOSTICS_INVALID",
            Self::EUrlTooLong => "E_URL_TOO_LONG",
            Self::EIo => "E_IO",
        }
    }
}

impl core::fmt::Display for DiagnosticErrorCode {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Typed domain errors across firmware, USB, installer, FIF1, DNG, and diagnostics.
#[derive(Debug, Error)]
pub enum X5Error {
    #[error(
        "firmware size mismatch: expected {expected} bytes (0x{expected:08x}), got {actual} bytes"
    )]
    FirmwareSizeMismatch { expected: u64, actual: u64 },

    #[error("firmware SHA-256 mismatch for {component}: expected {expected}, got {actual}")]
    FirmwareSha256Mismatch {
        component: &'static str,
        expected: String,
        actual: String,
    },

    #[error("invalid SUNP BURN FILE / OTA container: {0}")]
    FirmwareHeaderInvalid(String),

    #[error(
        "invariant I1 violation: Stage-1 ISP slice differs from stock Ver.2.00 (expected {expected}, got {actual})"
    )]
    Stage1IspModified { expected: String, actual: String },

    #[error(
        "pre-patch word mismatch at VA 0x{va:08x} (fw+0x{fw_offset:08x}): expected 0x{expected:08x}, found 0x{actual:08x}"
    )]
    PatchWordMismatch {
        va: u32,
        fw_offset: u64,
        expected: u32,
        actual: u32,
    },

    #[error("forbidden or invalid patch profile: {0}")]
    PatchProfileForbidden(String),

    #[error("invariant I4/G5 diff violation: {0}")]
    PatchDiffViolation(String),

    #[error("SUNP BURN FILE additive u32 checksum non-zero: 0x{sum:08x} (expected 0x00000000)")]
    FirmwareChecksumNonzero { sum: u32 },

    #[error("no Fujifilm X half service-mode USB device (2aad:6500 / 2aad:6503) found")]
    UsbNoDevice,

    #[error("unexpected USB device {vid:04x}:{pid:04x} (expected {expected})")]
    UsbWrongDevice {
        vid: u16,
        pid: u16,
        expected: &'static str,
    },

    #[error("USB permission denied (SecurityError): {0}")]
    UsbSecurityError(String),

    #[error("USB transport I/O error: {0}")]
    UsbIo(String),

    #[error("invariant I6 command rejected ({channel}): {reason}")]
    InvalidUsbCommand {
        channel: &'static str,
        reason: String,
    },

    #[error("EP0 0xC0/0x0049 g_dbg read returned {actual} bytes (expected 1024)")]
    UsbEp0ShortRead { actual: usize },

    #[error("camera rejected EP0 0xC2 command with g_dbg.status = 2 (length or NUL violation)")]
    UsbEp0Status2,

    #[error("camera rejected EP0 0xC2 command with g_dbg.status = 5 (invalid wValue)")]
    UsbEp0Status5,

    #[error("camera returned unexpected EP0 g_dbg.status = {status} (input_len = {input_len})")]
    UsbEp0UnexpectedStatus { status: u32, input_len: u32 },

    #[error(
        "timed out after {polls} polls waiting for g_dbg completion (last status={last_status}, input_len={last_input_len})"
    )]
    UsbTimeout {
        polls: u32,
        last_status: u32,
        last_input_len: u32,
    },

    #[error("gate G4 failed — invalid backup manifest: {0}")]
    BackupManifestInvalid(String),

    #[error("gate G4 failed — mandatory backup file missing: {path}")]
    BackupMissingFile { path: String },

    #[error(
        "gate G4 failed — backup digest mismatch for {path}: expected {expected}, got {actual}"
    )]
    BackupHashMismatch {
        path: String,
        expected: String,
        actual: String,
    },

    #[error("gate G4 failed — invalid COLD.BIN / COLDDATA.BIN: {0}")]
    BackupColdInvalid(String),

    #[error("gate G4 failed — invalid LSCIQ.BIN in backup: {0}")]
    BackupLsciqInvalid(String),

    #[error(
        "gate G2/G4 failed — camera FW1.BIN does not match stock X-HF1 Ver.2.00 DRAM CODE ({detail})"
    )]
    BackupFw1Mismatch { detail: String },

    #[error("gate G4 failed — MTD backup verification failed: {0}")]
    BackupMtdMismatch(String),

    #[error("gate G4 failed — verified stock recovery firmware.brn is not staged: {0}")]
    BackupRecoveryMissing(String),

    #[error("gate G3 failed — no verified Tier-0 DSCFxxxx.RAW capture receipt: {0}")]
    Tier0NotVerified(String),

    #[error("gate G6 failed — SD card read-back verification failed: {0}")]
    SdReadbackMismatch(String),

    #[error(
        "gate G7 failed — insufficient SD free space: need >= {required} bytes, have {available} bytes"
    )]
    SdLowSpace { required: u64, available: u64 },

    #[error("invalid EnableTest.txt sentinel: {0}")]
    SdSentinelInvalid(String),

    #[error("unexpected firmware file already present on SD root: {0}")]
    SdDirtyRoot(String),

    #[error("gate G7 failed — camera battery {percent}% is below mandatory {minimum}% minimum")]
    BatteryLow { percent: u8, minimum: u8 },

    #[error(
        "gate G8 failed — Path 2B requires a fresh cold boot (VerifyOtaFw and version check must be I-cache-cold)"
    )]
    BootNotFresh,

    #[error(
        "Path 2A post-rsvfww read-back mismatch: expected {expected}, got {actual} (re-flash stock FW1.BIN before power-off)"
    )]
    Path2aVerifyMismatch { expected: String, actual: String },

    #[error("invalid {{iCatCh}} RAW trailer: {0}")]
    RawTrailerInvalid(String),

    #[error(
        "RAW file size mismatch: expected {expected} bytes (stride*height + 512), got {actual} bytes"
    )]
    RawSizeMismatch { expected: usize, actual: usize },

    #[error("dark-frame (.DAK) does not match main .RAW geometry or CFA: {0}")]
    DakMismatch(String),

    #[error("invalid FIF1 archive: {0}")]
    Fif1Invalid(String),

    #[error("invalid LSCIQ 6500/0x0020 table: {0}")]
    LscInvalid(String),

    #[error("invalid LENIQ archive/table: {0}")]
    LeniqInvalid(String),

    #[error("invalid JPEG/EXIF metadata: {0}")]
    ExifInvalid(String),

    #[error("DNG 1.4 self-check failed: {0}")]
    DngSelfCheck(String),

    #[error("invalid diagnostics field: {0}")]
    DiagnosticsInvalid(String),

    #[error("generated URL length {actual} bytes exceeds {limit}-byte ASCII ceiling")]
    UrlTooLong { actual: usize, limit: usize },

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl X5Error {
    /// Deterministic mapping to the closed non-PII diagnostic code enum (`SPEC.md` §8.6.3).
    pub const fn diagnostic_code(&self) -> DiagnosticErrorCode {
        match self {
            Self::FirmwareSizeMismatch { .. } => DiagnosticErrorCode::EFwSizeMismatch,
            Self::FirmwareSha256Mismatch { .. } => DiagnosticErrorCode::EFwSha256Mismatch,
            Self::FirmwareHeaderInvalid(_) => DiagnosticErrorCode::EFwHeaderInvalid,
            Self::Stage1IspModified { .. } => DiagnosticErrorCode::EFwIspModified,
            Self::PatchWordMismatch { .. } => DiagnosticErrorCode::EFwPatchWordMismatch,
            Self::PatchProfileForbidden(_) => DiagnosticErrorCode::EFwPatchForbidden,
            Self::PatchDiffViolation(_) => DiagnosticErrorCode::EFwDiffViolation,
            Self::FirmwareChecksumNonzero { .. } => DiagnosticErrorCode::EFwChecksumNonzero,
            Self::UsbNoDevice => DiagnosticErrorCode::EUsbNoDevice,
            Self::UsbWrongDevice { .. } => DiagnosticErrorCode::EUsbWrongDevice,
            Self::UsbSecurityError(_) => DiagnosticErrorCode::EUsbSecurityError,
            Self::UsbIo(_) => DiagnosticErrorCode::EUsbIo,
            Self::InvalidUsbCommand { .. } => DiagnosticErrorCode::EUsbCmdInvalid,
            Self::UsbEp0ShortRead { .. } => DiagnosticErrorCode::EUsbEp0ShortRead,
            Self::UsbEp0Status2 => DiagnosticErrorCode::EUsbEp0Status2,
            Self::UsbEp0Status5 => DiagnosticErrorCode::EUsbEp0Status5,
            Self::UsbEp0UnexpectedStatus { .. } => DiagnosticErrorCode::EUsbEp0UnexpectedStatus,
            Self::UsbTimeout { .. } => DiagnosticErrorCode::EUsbTimeout,
            Self::BackupManifestInvalid(_) => DiagnosticErrorCode::EBackupManifestInvalid,
            Self::BackupMissingFile { .. } => DiagnosticErrorCode::EBackupMissingFile,
            Self::BackupHashMismatch { .. } => DiagnosticErrorCode::EBackupHashMismatch,
            Self::BackupColdInvalid(_) => DiagnosticErrorCode::EBackupColdInvalid,
            Self::BackupLsciqInvalid(_) => DiagnosticErrorCode::EBackupLsciqInvalid,
            Self::BackupFw1Mismatch { .. } => DiagnosticErrorCode::EBackupFw1Mismatch,
            Self::BackupMtdMismatch(_) => DiagnosticErrorCode::EBackupMtdMismatch,
            Self::BackupRecoveryMissing(_) => DiagnosticErrorCode::EBackupRecoveryMissing,
            Self::Tier0NotVerified(_) => DiagnosticErrorCode::ETier0NotVerified,
            Self::SdReadbackMismatch(_) => DiagnosticErrorCode::ESdReadbackMismatch,
            Self::SdLowSpace { .. } => DiagnosticErrorCode::ESdLowSpace,
            Self::SdSentinelInvalid(_) => DiagnosticErrorCode::ESdSentinelInvalid,
            Self::SdDirtyRoot(_) => DiagnosticErrorCode::ESdDirtyRoot,
            Self::BatteryLow { .. } => DiagnosticErrorCode::EBatteryLow,
            Self::BootNotFresh => DiagnosticErrorCode::EBootNotFresh,
            Self::Path2aVerifyMismatch { .. } => DiagnosticErrorCode::EPath2aVerifyMismatch,
            Self::RawTrailerInvalid(_) => DiagnosticErrorCode::ERawTrailerInvalid,
            Self::RawSizeMismatch { .. } => DiagnosticErrorCode::ERawSizeMismatch,
            Self::DakMismatch(_) => DiagnosticErrorCode::EDakMismatch,
            Self::Fif1Invalid(_) => DiagnosticErrorCode::EFif1Invalid,
            Self::LscInvalid(_) => DiagnosticErrorCode::ELscInvalid,
            Self::LeniqInvalid(_) => DiagnosticErrorCode::ELeniqInvalid,
            Self::ExifInvalid(_) => DiagnosticErrorCode::EExifInvalid,
            Self::DngSelfCheck(_) => DiagnosticErrorCode::EDngSelfCheck,
            Self::DiagnosticsInvalid(_) => DiagnosticErrorCode::EDiagnosticsInvalid,
            Self::UrlTooLong { .. } => DiagnosticErrorCode::EUrlTooLong,
            Self::Io(_) => DiagnosticErrorCode::EIo,
        }
    }
}
