//! Verified stock backup archives, non-destructive Stage A SD trial pack
//! generation, `DCIM`-safe SD root hygiene/cleanup, in-RAM safety-fenced
//! patch-manifest builder, gated flash pre-flight, and non-PII diagnostics.
//!
//! Contains zero proprietary firmware bytes, zero debug unlock tokens, and
//! never emits or stages a modified flashable `fwdc*.bin`.

use super::container::{
    release_for_model, sum_u32_le_padded, FirmwareVerificationReport, APP_VERSION,
    FLASH_INSTALL_ENABLED, MAX_PACKED_LEN, MIN_INSTALL_BATTERY_PERCENT,
};
use super::model::CameraModel;
use super::partition::{
    parse_partitions, sha256_hex, sum_u32_le, verify_unpacked_checksum, FwError, PartitionKind,
    PartitionTable, PatchSpec,
};
use crate::error::{DiagnosticErrorCode, InstallerError};
use crate::zip::{extract_zip_entry, list_zip_entries, validate_rel_path, write_store_zip};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const BACKUP_MANIFEST_SCHEMA: &str = "gr-backup-manifest/v1";
pub const BACKUP_MANIFEST_FILENAME: &str = "backup-manifest.json";
pub const STAGE_A_MANIFEST_SCHEMA: &str = "gr-stage-a-manifest/v1";
pub const STAGE_A_CONFIG_SCHEMA: &str = "gr-stage-a-config/v1";
pub const PATCH_MANIFEST_SCHEMA: &str = "gr-patch-manifest/v1";

pub const STAGE_A_DIR: &str = "GR";
pub const BACKUP_SD_DIR: &str = "GR_BACKUP";
pub const MANAGED_SD_DIRS: [&str; 2] = [STAGE_A_DIR, BACKUP_SD_DIR];
pub const KNOWN_ROOT_FW_FILES: [&str; 3] = ["fwdc239b.bin", "fwdc243b.bin", "fwdc248b.bin"];
pub const MAX_GITHUB_ISSUE_URL_BYTES: usize = 4096;
const MAX_MANIFEST_BYTES: usize = 256 * 1024;
const MAX_PATCH_RECORDS: usize = 1024;
const MAX_PATCH_REPLACEMENT_BYTES: usize = 4 * 1024 * 1024;

fn is_lower_hex_64(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn sanitize_timestamp(ts: &str) -> String {
    let trimmed = ts.trim();
    if trimmed.is_empty() || trimmed.len() > 40 {
        return "1970-01-01T00:00:00Z".to_owned();
    }
    if trimmed
        .bytes()
        .all(|b| b.is_ascii_digit() || matches!(b, b'-' | b':' | b'T' | b'Z' | b'.' | b'+'))
    {
        trimmed.to_owned()
    } else {
        "1970-01-01T00:00:00Z".to_owned()
    }
}

fn to_pretty_json<T: Serialize>(value: &T) -> Result<String, InstallerError> {
    let mut s = serde_json::to_string_pretty(value)
        .map_err(|e| InstallerError::DiagnosticsInvalid(format!("JSON encode failed: {e}")))?;
    s.push('\n');
    Ok(s)
}

// ---------------------------------------------------------------------------
// 1. Verified stock backup archive (.zip)
// ---------------------------------------------------------------------------

/// Digest snapshot of one fenced partition recorded inside a backup manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FencedPartitionDigest {
    pub tag: String,
    pub size_bytes: usize,
    pub sum32_hex: String,
    pub sha256: String,
}

/// Tamper-evident manifest stored inside `gr-backup-<slug>-v<ver>.zip` and
/// optionally mirrored to `GR_BACKUP/backup-manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackupManifest {
    pub schema: String,
    pub app_version: String,
    pub created_at_utc: String,
    pub model: CameraModel,
    pub model_code: String,
    pub display_name: String,
    pub version: String,
    pub version_tuple: [u8; 4],
    pub packed_filename: String,
    pub packed_len: usize,
    pub packed_sha256: String,
    pub unpacked_len: usize,
    pub unpacked_sha256: String,
    pub fenced_partitions: Vec<FencedPartitionDigest>,
}

/// Receipt proving a stock backup `.zip` was built or verified against the
/// pinned official Ricoh firmware registry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedBackupReceipt {
    pub suggested_filename: String,
    pub manifest: BackupManifest,
    pub manifest_json: String,
    pub manifest_sha256: String,
    pub zip_len: usize,
    pub zip_sha256: String,
}

fn validate_report_and_packed(
    report: &FirmwareVerificationReport,
    packed_bytes: &[u8],
) -> Result<(), InstallerError> {
    let rel = release_for_model(report.model);
    if report.version != rel.version
        || report.version_tuple != rel.version_tuple
        || report.packed_filename != rel.packed_filename
        || report.packed_len != rel.packed_len
        || report.packed_sha256 != rel.packed_sha256
        || report.unpacked_len != rel.unpacked_len
        || report.unpacked_sha256 != rel.unpacked_sha256
    {
        return Err(InstallerError::BackupMismatch(
            "verification report does not match the pinned official release".to_owned(),
        ));
    }
    if packed_bytes.len() != rel.packed_len {
        return Err(InstallerError::SizeMismatch {
            component: "stock packed firmware",
            expected: rel.packed_len,
            actual: packed_bytes.len(),
        });
    }
    let sum = sum_u32_le(packed_bytes).map_err(|e| InstallerError::BackupInvalid(e.to_string()))?;
    if sum != 0 {
        return Err(InstallerError::PartSum32Mismatch {
            component: "stock packed firmware".to_owned(),
            expected: 0,
            actual: sum,
        });
    }
    let actual_sha = sha256_hex(packed_bytes);
    if actual_sha != rel.packed_sha256 {
        return Err(InstallerError::Sha256Mismatch {
            component: "stock packed firmware",
            expected: rel.packed_sha256.to_owned(),
            actual: actual_sha,
            detail: String::new(),
        });
    }
    Ok(())
}

/// Builds a deterministic Store-mode `gr-backup-<slug>-v<ver>.zip` containing
/// the unmodified official `fwdc*.bin`, `backup-manifest.json`, and `README.txt`.
pub fn build_stock_backup_zip(
    report: &FirmwareVerificationReport,
    packed_bytes: &[u8],
    created_at_utc: &str,
) -> Result<(Vec<u8>, VerifiedBackupReceipt), InstallerError> {
    validate_report_and_packed(report, packed_bytes)?;
    let rel = release_for_model(report.model);

    let fenced_partitions: Vec<FencedPartitionDigest> = report
        .partitions
        .iter()
        .filter(|p| p.fenced)
        .map(|p| FencedPartitionDigest {
            tag: p.tag.clone(),
            size_bytes: p.size_bytes,
            sum32_hex: p.sum32_hex.clone(),
            sha256: p.sha256.clone(),
        })
        .collect();

    let manifest = BackupManifest {
        schema: BACKUP_MANIFEST_SCHEMA.to_owned(),
        app_version: APP_VERSION.to_owned(),
        created_at_utc: sanitize_timestamp(created_at_utc),
        model: rel.model,
        model_code: rel.model_code.to_owned(),
        display_name: rel.display_name.to_owned(),
        version: rel.version.to_owned(),
        version_tuple: rel.version_tuple,
        packed_filename: rel.packed_filename.to_owned(),
        packed_len: rel.packed_len,
        packed_sha256: rel.packed_sha256.to_owned(),
        unpacked_len: rel.unpacked_len,
        unpacked_sha256: rel.unpacked_sha256.to_owned(),
        fenced_partitions,
    };
    let manifest_json = to_pretty_json(&manifest)?;
    let manifest_sha256 = sha256_hex(manifest_json.as_bytes());

    let readme = format!(
        "GR Stock Firmware Backup — Ricoh {} v{}\n\
         ================================================\n\
         This archive was created locally on your device from your own official\n\
         Ricoh Imaging firmware download. Keep a copy off your {} card.\n\n\
         Contents:\n\
         - {} ({} bytes, SHA-256: {})\n\
         - {} (SHA-256: {})\n\n\
         Factory restore (standard Ricoh updater, no USB cable needed):\n\
         1. Copy {} to the root directory of an in-camera-formatted {} card.\n\
         2. Insert a fully charged {} battery (never power off mid-update).\n\
         3. Hold the MENU button while turning the camera POWER on.\n\
         4. Select [Execute] with the 4-way button and press [OK].\n\
         5. Wait for \"Update completed\", power off, and delete {} from the card.\n\n\
         Official support page: {}\n",
        rel.display_name,
        rel.version,
        rel.card_kind,
        rel.packed_filename,
        rel.packed_len,
        rel.packed_sha256,
        BACKUP_MANIFEST_FILENAME,
        manifest_sha256,
        rel.packed_filename,
        rel.card_kind,
        rel.battery_model,
        rel.packed_filename,
        rel.support_url,
    );

    let zip_bytes = write_store_zip(&[
        (BACKUP_MANIFEST_FILENAME, manifest_json.as_bytes()),
        ("README.txt", readme.as_bytes()),
        (rel.packed_filename, packed_bytes),
    ])?;
    let zip_sha256 = sha256_hex(&zip_bytes);
    let receipt = VerifiedBackupReceipt {
        suggested_filename: format!("gr-backup-{}-v{}.zip", rel.slug, rel.version),
        manifest,
        manifest_json,
        manifest_sha256,
        zip_len: zip_bytes.len(),
        zip_sha256,
    };
    validate_backup_receipt(&receipt, rel.model)?;
    Ok((zip_bytes, receipt))
}

/// Validates a [`VerifiedBackupReceipt`] against the pinned release for `model`.
pub fn validate_backup_receipt(
    receipt: &VerifiedBackupReceipt,
    model: CameraModel,
) -> Result<(), InstallerError> {
    let rel = release_for_model(model);
    let m = &receipt.manifest;
    if m.schema != BACKUP_MANIFEST_SCHEMA {
        return Err(InstallerError::BackupInvalid(format!(
            "unexpected backup manifest schema {:?}",
            m.schema
        )));
    }
    if m.model != model {
        return Err(InstallerError::BackupMismatch(format!(
            "backup is for {}, expected {}",
            m.model.display_name(),
            model.display_name()
        )));
    }
    if m.version != rel.version
        || m.version_tuple != rel.version_tuple
        || m.packed_filename != rel.packed_filename
        || m.packed_len != rel.packed_len
        || m.packed_sha256 != rel.packed_sha256
        || m.unpacked_len != rel.unpacked_len
        || m.unpacked_sha256 != rel.unpacked_sha256
    {
        return Err(InstallerError::BackupMismatch(
            "backup manifest digests do not match the pinned official firmware".to_owned(),
        ));
    }
    let expected_fenced: Vec<&str> = rel
        .expected_partitions
        .iter()
        .filter(|p| !p.kind.safety_policy().allows_patch())
        .map(|p| p.kind.tag())
        .collect();
    let actual_fenced: Vec<&str> = m.fenced_partitions.iter().map(|p| p.tag.as_str()).collect();
    if actual_fenced != expected_fenced {
        return Err(InstallerError::BackupInvalid(
            "backup manifest fenced-partition list does not match model policy".to_owned(),
        ));
    }
    for (fp, exp) in m.fenced_partitions.iter().zip(
        rel.expected_partitions
            .iter()
            .filter(|p| !p.kind.safety_policy().allows_patch()),
    ) {
        if fp.size_bytes != exp.payload_len
            || fp.sum32_hex != format!("0x{:08x}", exp.sum32)
            || !is_lower_hex_64(&fp.sha256)
        {
            return Err(InstallerError::BackupMismatch(format!(
                "backup manifest fenced partition {} metadata mismatch",
                fp.tag
            )));
        }
    }
    if sha256_hex(receipt.manifest_json.as_bytes()) != receipt.manifest_sha256 {
        return Err(InstallerError::BackupMismatch(
            "backup manifest_json SHA-256 mismatch".to_owned(),
        ));
    }
    let parsed: BackupManifest = serde_json::from_str(&receipt.manifest_json)
        .map_err(|e| InstallerError::BackupInvalid(format!("malformed manifest_json: {e}")))?;
    if &parsed != m {
        return Err(InstallerError::BackupMismatch(
            "backup manifest_json disagrees with parsed manifest".to_owned(),
        ));
    }
    if receipt.zip_len < rel.packed_len || !is_lower_hex_64(&receipt.zip_sha256) {
        return Err(InstallerError::BackupInvalid(
            "backup receipt ZIP metadata is invalid".to_owned(),
        ));
    }
    Ok(())
}

/// Verifies an existing `gr-backup-<slug>-v<ver>.zip` and returns its receipt
/// alongside the verified unmodified official `fwdc*.bin` bytes.
pub fn verify_stock_backup_zip(
    zip_bytes: &[u8],
    expected_model: Option<CameraModel>,
) -> Result<(VerifiedBackupReceipt, Vec<u8>), InstallerError> {
    let entries =
        list_zip_entries(zip_bytes).map_err(|e| InstallerError::BackupInvalid(e.to_string()))?;
    let manifest_entry = entries
        .iter()
        .find(|e| !e.is_dir && e.name == BACKUP_MANIFEST_FILENAME)
        .ok_or_else(|| {
            InstallerError::BackupInvalid(format!("missing {BACKUP_MANIFEST_FILENAME}"))
        })?;
    let manifest_raw = extract_zip_entry(zip_bytes, manifest_entry, MAX_MANIFEST_BYTES)
        .map_err(|e| InstallerError::BackupInvalid(e.to_string()))?;
    let manifest_json = String::from_utf8(manifest_raw)
        .map_err(|_| InstallerError::BackupInvalid("manifest is not valid UTF-8".to_owned()))?;
    let manifest: BackupManifest = serde_json::from_str(&manifest_json)
        .map_err(|e| InstallerError::BackupInvalid(format!("malformed manifest JSON: {e}")))?;

    let target_model = expected_model.unwrap_or(manifest.model);
    let rel = release_for_model(manifest.model);
    let manifest_sha256 = sha256_hex(manifest_json.as_bytes());
    let receipt = VerifiedBackupReceipt {
        suggested_filename: format!("gr-backup-{}-v{}.zip", rel.slug, rel.version),
        manifest,
        manifest_json,
        manifest_sha256,
        zip_len: zip_bytes.len(),
        zip_sha256: sha256_hex(zip_bytes),
    };
    validate_backup_receipt(&receipt, target_model)?;

    let fw_entry = entries
        .iter()
        .find(|e| !e.is_dir && e.name == rel.packed_filename)
        .ok_or_else(|| {
            InstallerError::BackupInvalid(format!(
                "missing official firmware {} inside backup archive",
                rel.packed_filename
            ))
        })?;
    let packed = extract_zip_entry(zip_bytes, fw_entry, MAX_PACKED_LEN)
        .map_err(|e| InstallerError::BackupInvalid(e.to_string()))?;
    if packed.len() != rel.packed_len {
        return Err(InstallerError::BackupMismatch(format!(
            "{} size {} != expected {}",
            rel.packed_filename,
            packed.len(),
            rel.packed_len
        )));
    }
    let sum = sum_u32_le(&packed).map_err(|e| InstallerError::BackupInvalid(e.to_string()))?;
    if sum != 0 {
        return Err(InstallerError::BackupMismatch(format!(
            "{} packed sum32 is 0x{sum:08x}, expected 0x00000000",
            rel.packed_filename
        )));
    }
    let actual_sha = sha256_hex(&packed);
    if actual_sha != rel.packed_sha256 {
        return Err(InstallerError::BackupMismatch(format!(
            "{} SHA-256 mismatch: expected {}, got {actual_sha}",
            rel.packed_filename, rel.packed_sha256
        )));
    }
    Ok((receipt, packed))
}

// ---------------------------------------------------------------------------
// 2. Stage A non-destructive SD trial pack & readback verification
// ---------------------------------------------------------------------------

/// Software focus-limiter preset stored in `GR/config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FocusLimiterPreset {
    Off,
    Street08mInf,
    Portrait05m3m,
    Mid15mInf,
}

/// Hybrid AF trial profile stored in `GR/config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HybridAfProfile {
    Balanced,
    ZeroWobble,
    StockCompare,
}

/// User-selected Stage A non-destructive AF & telemetry configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageAConfig {
    pub focus_limiter: FocusLimiterPreset,
    pub af_profile: HybridAfProfile,
    pub smart_snap_fallback: bool,
    pub telemetry_af_trace: bool,
    pub telemetry_wifi_probe: bool,
    pub telemetry_power_log: bool,
    pub opt_in_sd_pack: bool,
}

impl Default for StageAConfig {
    fn default() -> Self {
        Self {
            focus_limiter: FocusLimiterPreset::Street08mInf,
            af_profile: HybridAfProfile::Balanced,
            smart_snap_fallback: true,
            telemetry_af_trace: true,
            telemetry_wifi_probe: false,
            telemetry_power_log: false,
            opt_in_sd_pack: true,
        }
    }
}

/// Metadata for a single file in a staged SD pack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagedFileDigest {
    pub rel_path: String,
    pub size_bytes: u64,
    pub sha256: String,
}

/// Canonical `GR/manifest.json` written into a Stage A SD trial pack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageAManifest {
    pub schema: String,
    pub app_version: String,
    pub created_at_utc: String,
    pub stage: String,
    pub writes_camera_flash: bool,
    pub flash_install_enabled: bool,
    pub contains_debug_tokens: bool,
    pub model: CameraModel,
    pub model_code: String,
    pub display_name: String,
    pub version: String,
    pub stock_packed_filename: String,
    pub stock_packed_len: usize,
    pub stock_packed_sha256: String,
    pub stock_unpacked_sha256: String,
    pub backup_verified: bool,
    pub backup_manifest_sha256: Option<String>,
    pub backup_zip_sha256: Option<String>,
    pub forbidden_partitions: Vec<String>,
    pub files: Vec<StagedFileDigest>,
}

/// UTF-8 text file produced for a Stage A SD pack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagedTextFile {
    pub rel_path: String,
    pub content: String,
    pub size_bytes: u64,
    pub sha256: String,
}

/// Optional reference to stage the unmodified stock `fwdc*.bin` inside `GR_BACKUP/`
/// (never at the SD card root during Stage A).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageAPack {
    pub suggested_zip_filename: String,
    pub model: CameraModel,
    pub version: String,
    pub manifest_sha256: String,
    pub text_files: Vec<StagedTextFile>,
    pub stock_backup_copy: Option<StagedFileDigest>,
    pub expected_files: Vec<StagedFileDigest>,
}

/// Inputs for building a non-destructive Stage A SD trial pack.
pub struct StageARequest<'a> {
    pub report: &'a FirmwareVerificationReport,
    pub backup: Option<&'a VerifiedBackupReceipt>,
    pub config: &'a StageAConfig,
    pub include_stock_backup_on_sd: bool,
    pub packed_bytes: Option<&'a [u8]>,
    pub created_at_utc: &'a str,
}

#[derive(Serialize)]
struct StageAConfigDoc<'a> {
    schema: &'static str,
    model: CameraModel,
    model_code: &'a str,
    firmware_version: &'a str,
    mode: &'static str,
    writes_camera_flash: bool,
    hardware_runner_status: &'static str,
    motor_limits_preserved: bool,
    battery_thermal_limits_preserved: bool,
    settings: &'a StageAConfig,
}

fn make_text_file(rel_path: &str, content: String) -> Result<StagedTextFile, InstallerError> {
    validate_rel_path(rel_path)?;
    let size_bytes = content.len() as u64;
    let sha256 = sha256_hex(content.as_bytes());
    Ok(StagedTextFile {
        rel_path: rel_path.to_owned(),
        content,
        size_bytes,
        sha256,
    })
}

/// Builds a non-destructive Stage A SD trial pack (`GR/` + optional `GR_BACKUP/`).
///
/// Never places a `fwdc*.bin` at the SD root, never touches `DCIM/`, and never
/// writes proprietary debug unlock tokens or auto-executing camera scripts.
pub fn build_stage_a_pack(req: &StageARequest<'_>) -> Result<StageAPack, InstallerError> {
    let rel = release_for_model(req.report.model);
    if req.report.version != rel.version
        || req.report.packed_sha256 != rel.packed_sha256
        || req.report.unpacked_sha256 != rel.unpacked_sha256
    {
        return Err(InstallerError::PatchBaseMismatch(
            "firmware report does not match the pinned official release".to_owned(),
        ));
    }
    if let Some(backup) = req.backup {
        validate_backup_receipt(backup, rel.model)?;
    }

    let stock_backup_copy = if req.include_stock_backup_on_sd {
        let packed = req.packed_bytes.ok_or_else(|| {
            InstallerError::BackupInvalid(
                "official packed fwdc*.bin (or .zip) is required to copy stock backup onto SD"
                    .to_owned(),
            )
        })?;
        validate_report_and_packed(req.report, packed)?;
        Some(StagedFileDigest {
            rel_path: format!("{BACKUP_SD_DIR}/{}", rel.packed_filename),
            size_bytes: rel.packed_len as u64,
            sha256: rel.packed_sha256.to_owned(),
        })
    } else {
        None
    };

    let created_at_utc = sanitize_timestamp(req.created_at_utc);
    let config_doc = StageAConfigDoc {
        schema: STAGE_A_CONFIG_SCHEMA,
        model: rel.model,
        model_code: rel.model_code,
        firmware_version: rel.version,
        mode: "non_destructive_sd_trial",
        writes_camera_flash: false,
        hardware_runner_status: "awaiting_physical_hardware_sign_off",
        motor_limits_preserved: true,
        battery_thermal_limits_preserved: true,
        settings: req.config,
    };
    let config_file = make_text_file("GR/config.json", to_pretty_json(&config_doc)?)?;

    let readme_text = format!(
        "GR Stage A Non-Destructive {} Pack — Ricoh {} v{}\n\
         ============================================================\n\
         This folder holds a passive, non-destructive Stage A trial configuration\n\
         and verified stock-firmware digest manifest generated locally on your device.\n\n\
         Safety guarantees:\n\
         - Zero bytes are written to camera flash/eMMC (flashInstallEnabled = false).\n\
         - No firmware update file is placed at the {} card root.\n\
         - No proprietary firmware bytes, debug unlock tokens, or auto-run scripts\n\
           are included.\n\
         - Your DCIM/ photos are never modified.\n\
         - Removing this {} card (or deleting GR/) leaves the camera 100% stock.\n\n\
         Verified stock firmware: {} (SHA-256: {})\n\
         Permanently fenced partitions: BOOTPARA, DRAMPARA, PARTPARA, M0, BOOT,\n\
         CPU, SRIC, FDRVPARA.\n\n\
         To remove: use \"Clean SD card\" at https://libimg.github.io/camera/ or delete the\n\
         GR/ folder (and GR_BACKUP/ once your off-card backup .zip is saved).\n",
        rel.card_kind,
        rel.display_name,
        rel.version,
        rel.card_kind,
        rel.card_kind,
        rel.packed_filename,
        rel.packed_sha256,
    );
    let readme_file = make_text_file("GR/README.txt", readme_text)?;
    let logs_readme = make_text_file(
        "GR/logs/README.txt",
        "Reserved for opt-in local Stage A telemetry traces (AF/Wi-Fi/power).\n\
         Nothing is uploaded automatically.\n"
            .to_owned(),
    )?;

    let mut text_files = vec![config_file, readme_file, logs_readme];
    if let Some(backup) = req.backup {
        text_files.push(make_text_file(
            &format!("{BACKUP_SD_DIR}/{BACKUP_MANIFEST_FILENAME}"),
            backup.manifest_json.clone(),
        )?);
    }

    let mut listed_files: Vec<StagedFileDigest> = text_files
        .iter()
        .map(|f| StagedFileDigest {
            rel_path: f.rel_path.clone(),
            size_bytes: f.size_bytes,
            sha256: f.sha256.clone(),
        })
        .collect();
    if let Some(ref copy) = stock_backup_copy {
        listed_files.push(copy.clone());
    }

    let manifest = StageAManifest {
        schema: STAGE_A_MANIFEST_SCHEMA.to_owned(),
        app_version: APP_VERSION.to_owned(),
        created_at_utc,
        stage: "stage_a_trial".to_owned(),
        writes_camera_flash: false,
        flash_install_enabled: FLASH_INSTALL_ENABLED,
        contains_debug_tokens: false,
        model: rel.model,
        model_code: rel.model_code.to_owned(),
        display_name: rel.display_name.to_owned(),
        version: rel.version.to_owned(),
        stock_packed_filename: rel.packed_filename.to_owned(),
        stock_packed_len: rel.packed_len,
        stock_packed_sha256: rel.packed_sha256.to_owned(),
        stock_unpacked_sha256: rel.unpacked_sha256.to_owned(),
        backup_verified: req.backup.is_some(),
        backup_manifest_sha256: req.backup.map(|b| b.manifest_sha256.clone()),
        backup_zip_sha256: req.backup.map(|b| b.zip_sha256.clone()),
        forbidden_partitions: PartitionKind::FORBIDDEN
            .iter()
            .map(|k| k.tag().to_owned())
            .collect(),
        files: listed_files.clone(),
    };
    let manifest_file = make_text_file("GR/manifest.json", to_pretty_json(&manifest)?)?;
    let manifest_sha256 = manifest_file.sha256.clone();

    let mut expected_files = vec![StagedFileDigest {
        rel_path: manifest_file.rel_path.clone(),
        size_bytes: manifest_file.size_bytes,
        sha256: manifest_file.sha256.clone(),
    }];
    expected_files.extend(listed_files);
    text_files.insert(0, manifest_file);

    Ok(StageAPack {
        suggested_zip_filename: format!("gr-stage-a-{}-v{}.zip", rel.slug, rel.version),
        model: rel.model,
        version: rel.version.to_owned(),
        manifest_sha256,
        text_files,
        stock_backup_copy,
        expected_files,
    })
}

/// Serializes a [`StageAPack`] into a deterministic Store-mode `.zip` bundle
/// for browsers without the File System Access API (or `gr stage-trial --out-zip`).
pub fn build_stage_a_zip(
    pack: &StageAPack,
    packed_bytes: Option<&[u8]>,
) -> Result<Vec<u8>, InstallerError> {
    let mut pairs: Vec<(&str, &[u8])> = Vec::with_capacity(pack.text_files.len() + 1);
    for f in &pack.text_files {
        pairs.push((f.rel_path.as_str(), f.content.as_bytes()));
    }
    if let Some(ref copy) = pack.stock_backup_copy {
        let bytes = packed_bytes.ok_or_else(|| {
            InstallerError::BackupInvalid(
                "missing packed firmware bytes for SD pack ZIP".to_owned(),
            )
        })?;
        verify_readback_digest(
            &copy.rel_path,
            copy.size_bytes,
            &copy.sha256,
            bytes.len() as u64,
            &sha256_hex(bytes),
        )?;
        pairs.push((copy.rel_path.as_str(), bytes));
    }
    write_store_zip(&pairs)
}

/// Receipt emitted after re-opening and SHA-256-verifying a staged file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadbackReceipt {
    pub rel_path: String,
    pub size_bytes: u64,
    pub sha256: String,
    pub verified: bool,
}

/// Verifies an observed readback `(actual_len, actual_sha256)` against expected values.
pub fn verify_readback_digest(
    rel_path: &str,
    expected_len: u64,
    expected_sha256: &str,
    actual_len: u64,
    actual_sha256: &str,
) -> Result<ReadbackReceipt, InstallerError> {
    validate_rel_path(rel_path)?;
    let exp = expected_sha256.to_ascii_lowercase();
    let act = actual_sha256.to_ascii_lowercase();
    if !is_lower_hex_64(&exp) || !is_lower_hex_64(&act) || actual_len != expected_len || act != exp
    {
        return Err(InstallerError::SdReadbackMismatch {
            rel_path: rel_path.to_owned(),
            expected_len,
            expected_sha256: exp,
            actual_len,
            actual_sha256: act,
        });
    }
    Ok(ReadbackReceipt {
        rel_path: rel_path.to_owned(),
        size_bytes: actual_len,
        sha256: act,
        verified: true,
    })
}

/// Returns `true` if `name` is a Ricoh root firmware updater filename (`fwdc*.bin`,
/// case-insensitive, matching `fwdc239b.bin`, `fwdc243b.bin`, `fwdc248b.bin`, etc.).
pub fn is_root_firmware_filename(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if KNOWN_ROOT_FW_FILES.contains(&lower.as_str()) {
        return true;
    }
    lower.starts_with("fwdc")
        && lower.ends_with(".bin")
        && lower.len() <= 16
        && lower[4..lower.len() - 4]
            .bytes()
            .all(|b| b.is_ascii_alphanumeric())
}

/// Checks whether the SD card root contains any leftover `fwdc*.bin` update file.
pub fn check_sd_root_clean(root_file_names: &[String]) -> Result<(), InstallerError> {
    let mut dirty: Vec<String> = root_file_names
        .iter()
        .filter(|n| is_root_firmware_filename(n))
        .cloned()
        .collect();
    dirty.sort();
    if dirty.is_empty() {
        Ok(())
    } else {
        Err(InstallerError::SdDirtyRoot { files: dirty })
    }
}

/// Entry observed at the SD card root for safe cleanup planning.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SdRootEntry {
    pub name: String,
    pub is_dir: bool,
}

/// Allowlist-only SD cleanup plan. Never selects `DCIM/` or any user file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SdCleanupPlan {
    pub remove_files: Vec<String>,
    pub remove_dirs: Vec<String>,
    pub preserved_count: usize,
}

/// Computes the exact allowlisted set of managed root entries to delete.
pub fn plan_sd_cleanup(entries: &[SdRootEntry], remove_backup_dir: bool) -> SdCleanupPlan {
    let mut remove_files = Vec::new();
    let mut remove_dirs = Vec::new();
    let mut preserved_count = 0usize;

    for entry in entries {
        if entry.name.contains('/')
            || entry.name.contains('\\')
            || entry.name == "."
            || entry.name == ".."
        {
            preserved_count += 1;
            continue;
        }
        let lower = entry.name.to_ascii_lowercase();
        if entry.is_dir {
            if lower == "gr" || (remove_backup_dir && lower == "gr_backup") {
                remove_dirs.push(entry.name.clone());
            } else {
                preserved_count += 1;
            }
        } else if is_root_firmware_filename(&entry.name) {
            remove_files.push(entry.name.clone());
        } else {
            preserved_count += 1;
        }
    }
    remove_files.sort();
    remove_dirs.sort();
    SdCleanupPlan {
        remove_files,
        remove_dirs,
        preserved_count,
    }
}

// ---------------------------------------------------------------------------
// 3. In-RAM safety-fenced patch-manifest builder & gated flash promotion
// ---------------------------------------------------------------------------

/// One relative-offset patch record inside a [`PatchManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchRecord {
    pub label: String,
    pub partition: String,
    pub payload_offset: usize,
    /// Lowercase SHA-256 of the exact pre-patch byte slice `payload[offset..offset+len]`.
    pub expected_sha256: String,
    /// Hex-encoded replacement bytes (non-empty, even length).
    pub replacement_hex: String,
}

/// Versioned, base-pinned patch manifest (`gr-patch-manifest/v1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchManifest {
    pub schema: String,
    pub name: String,
    pub model: CameraModel,
    pub base_version: String,
    pub base_unpacked_sha256: String,
    pub records: Vec<PatchRecord>,
}

impl PatchManifest {
    /// Creates a 0-record identity manifest for verifying checksum recomputation
    /// and the 8-partition safety fence against a verified firmware image.
    pub fn identity_for(report: &FirmwareVerificationReport) -> Self {
        Self {
            schema: PATCH_MANIFEST_SCHEMA.to_owned(),
            name: format!("identity-fence-check-{}-v{}", report.slug, report.version),
            model: report.model,
            base_version: report.version.clone(),
            base_unpacked_sha256: report.unpacked_sha256.clone(),
            records: Vec::new(),
        }
    }
}

/// Before/after checksum delta for one modified partition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartitionPatchDelta {
    pub tag: String,
    pub record_count: usize,
    pub modified_bytes: usize,
    pub before_sum32_hex: String,
    pub after_sum32_hex: String,
    pub before_sha256: String,
    pub after_sha256: String,
}

/// Receipt from an in-RAM patch-manifest dry-run (never writes a flashable file).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchDryRunReceipt {
    pub manifest_name: String,
    pub model: CameraModel,
    pub base_version: String,
    pub base_unpacked_sha256: String,
    pub output_unpacked_sha256: String,
    pub output_len: usize,
    pub record_count: usize,
    pub total_written_bytes: usize,
    pub total_changed_bytes: usize,
    pub before_trailing_checksum_hex: String,
    pub after_trailing_checksum_hex: String,
    pub output_sum32_zero: bool,
    pub fenced_partitions_checked: Vec<String>,
    pub fenced_partitions_byte_identical: bool,
    pub partition_deltas: Vec<PartitionPatchDelta>,
    pub flash_install_enabled: bool,
    pub dry_run_only: bool,
}

/// In-memory result of applying a validated [`PatchManifest`] to an unpacked stream.
#[derive(Debug)]
pub struct InRamPatchBuild {
    pub receipt: PatchDryRunReceipt,
    pub unpacked_bytes: Vec<u8>,
}

/// Validates and applies a [`PatchManifest`] in RAM to an unpacked partition
/// stream, enforcing the 8-partition safety fence, bounds, non-overlap, preimage
/// SHA-256, partition & trailing `sum32` recomputation, and byte-for-byte
/// equality of every fenced partition and partition header.
pub fn apply_patch_manifest_in_ram(
    unpacked: &[u8],
    expected_model: CameraModel,
    expected_version: &str,
    manifest: &PatchManifest,
) -> Result<InRamPatchBuild, InstallerError> {
    if manifest.schema != PATCH_MANIFEST_SCHEMA {
        return Err(InstallerError::PatchInvalid(format!(
            "unsupported manifest schema {:?} (expected {PATCH_MANIFEST_SCHEMA})",
            manifest.schema
        )));
    }
    if manifest.model != expected_model || manifest.base_version != expected_version {
        return Err(InstallerError::PatchBaseMismatch(format!(
            "manifest targets {} v{}, loaded firmware is {} v{expected_version}",
            manifest.model.display_name(),
            manifest.base_version,
            expected_model.display_name()
        )));
    }
    if manifest.records.len() > MAX_PATCH_RECORDS {
        return Err(InstallerError::PatchInvalid(format!(
            "manifest has {} records (max {MAX_PATCH_RECORDS})",
            manifest.records.len()
        )));
    }

    let before_tail = verify_unpacked_checksum(unpacked).map_err(|e| match e {
        FwError::ChecksumMismatch { sum } => InstallerError::PartSum32Mismatch {
            component: "base unpacked partition stream".to_owned(),
            expected: 0,
            actual: sum,
        },
        other => InstallerError::PartitionInvalid(other.to_string()),
    })?;
    let base_sha = sha256_hex(unpacked);
    if manifest.base_unpacked_sha256.to_ascii_lowercase() != base_sha {
        return Err(InstallerError::PatchBaseMismatch(format!(
            "manifest base_unpacked_sha256 {} != loaded {base_sha}",
            manifest.base_unpacked_sha256
        )));
    }

    let table: PartitionTable =
        parse_partitions(unpacked).map_err(|e| InstallerError::PartitionInvalid(e.to_string()))?;

    let mut validated: Vec<(PatchSpec, usize, usize)> = Vec::with_capacity(manifest.records.len());
    let mut ranges_by_part: BTreeMap<&'static str, Vec<(usize, usize)>> = BTreeMap::new();

    for (idx, rec) in manifest.records.iter().enumerate() {
        let tag = rec.partition.trim().to_ascii_uppercase();
        let kind = PartitionKind::from_tag(&tag).ok_or_else(|| {
            InstallerError::PatchInvalid(format!(
                "record[{idx}] unknown partition {:?}",
                rec.partition
            ))
        })?;
        // Check the 8-partition fence first so forbidden writes always report
        // E_PATCH_FORBIDDEN_PARTITION (even for FDRVPARA on GR IV or empty/odd payloads).
        if !kind.safety_policy().allows_patch() {
            return Err(InstallerError::PatchForbiddenPartition { partition: kind });
        }
        let replacement = hex::decode(rec.replacement_hex.trim()).map_err(|e| {
            InstallerError::PatchInvalid(format!("record[{idx}] invalid replacement_hex: {e}"))
        })?;
        if replacement.len() > MAX_PATCH_REPLACEMENT_BYTES {
            return Err(InstallerError::PatchInvalid(format!(
                "record[{idx}] replacement length {} exceeds max {MAX_PATCH_REPLACEMENT_BYTES}",
                replacement.len()
            )));
        }
        let spec = PatchSpec::for_partition(&table, kind, rec.payload_offset, replacement)
            .map_err(InstallerError::from_safety_violation)?;

        let start = spec.payload_offset();
        let end = start + spec.replacement().len();
        let existing = ranges_by_part.entry(kind.tag()).or_default();
        for &(s0, e0) in existing.iter() {
            if start < e0 && end > s0 {
                return Err(InstallerError::PatchOverlap {
                    partition: kind,
                    first_start: s0,
                    first_end: e0,
                    second_start: start,
                    second_end: end,
                });
            }
        }
        existing.push((start, end));

        let entry = table
            .get(kind)
            .ok_or_else(|| InstallerError::PatchInvalid(format!("missing partition {kind}")))?;
        let abs_start = entry.payload_offset + start;
        let abs_end = entry.payload_offset + end;
        let expected_pre = rec.expected_sha256.trim().to_ascii_lowercase();
        if !is_lower_hex_64(&expected_pre) {
            return Err(InstallerError::PatchInvalid(format!(
                "record[{idx}] expected_sha256 must be 64 hex characters"
            )));
        }
        let actual_pre = sha256_hex(&unpacked[abs_start..abs_end]);
        if actual_pre != expected_pre {
            return Err(InstallerError::PatchPreimageMismatch {
                partition: kind,
                offset: start,
                expected: expected_pre,
                actual: actual_pre,
            });
        }

        validated.push((spec, abs_start, abs_end));
    }

    let mut out = unpacked.to_vec();
    let mut total_written_bytes = 0usize;
    let mut total_changed_bytes = 0usize;
    let mut touched: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();

    for (spec, abs_start, abs_end) in &validated {
        let rep = spec.replacement();
        let changed = out[*abs_start..*abs_end]
            .iter()
            .zip(rep.iter())
            .filter(|(a, b)| a != b)
            .count();
        out[*abs_start..*abs_end].copy_from_slice(rep);
        total_written_bytes += rep.len();
        total_changed_bytes += changed;
        let slot = touched.entry(spec.partition().tag()).or_insert((0, 0));
        slot.0 += 1;
        slot.1 += changed;
    }

    // Recompute the trailing 4-byte little-endian -sum_u32_le word.
    let body_end = out.len() - 4;
    let body_sum = sum_u32_le(&out[..body_end])
        .map_err(|e| InstallerError::PartitionInvalid(e.to_string()))?;
    let after_tail = body_sum.wrapping_neg();
    out[body_end..].copy_from_slice(&after_tail.to_le_bytes());

    verify_unpacked_checksum(&out).map_err(|e| match e {
        FwError::ChecksumMismatch { sum } => InstallerError::PartSum32Mismatch {
            component: "patched unpacked partition stream".to_owned(),
            expected: 0,
            actual: sum,
        },
        FwError::TrivialTrailingChecksum => InstallerError::PartSum32Mismatch {
            component: "patched trailing checksum word (must be non-zero)".to_owned(),
            expected: 1,
            actual: 0,
        },
        other => InstallerError::PartitionInvalid(other.to_string()),
    })?;

    // Post-condition: every partition header and every fenced partition
    // (header + payload) must remain byte-for-byte identical, and the output
    // must still parse cleanly as a valid partition table.
    let mut fenced_partitions_checked = Vec::new();
    for entry in &table.entries {
        if out[entry.header_offset..entry.payload_offset]
            != unpacked[entry.header_offset..entry.payload_offset]
        {
            return Err(InstallerError::PatchInvalid(format!(
                "post-check failed: header of {} changed",
                entry.kind
            )));
        }
        if !entry.kind.safety_policy().allows_patch() {
            if out[entry.header_offset..entry.end_offset()]
                != unpacked[entry.header_offset..entry.end_offset()]
            {
                return Err(InstallerError::PatchForbiddenPartition {
                    partition: entry.kind,
                });
            }
            fenced_partitions_checked.push(entry.kind.tag().to_owned());
        }
    }
    parse_partitions(&out).map_err(|e| InstallerError::PartitionInvalid(e.to_string()))?;

    let mut partition_deltas = Vec::with_capacity(touched.len());
    for (tag, (record_count, modified_bytes)) in touched {
        let kind = PartitionKind::from_tag(tag).expect("validated partition tag");
        let entry = table.get(kind).expect("validated partition entry");
        let before_slice = &unpacked[entry.payload_offset..entry.end_offset()];
        let after_slice = &out[entry.payload_offset..entry.end_offset()];
        partition_deltas.push(PartitionPatchDelta {
            tag: tag.to_owned(),
            record_count,
            modified_bytes,
            before_sum32_hex: format!("0x{:08x}", sum_u32_le_padded(before_slice)),
            after_sum32_hex: format!("0x{:08x}", sum_u32_le_padded(after_slice)),
            before_sha256: sha256_hex(before_slice),
            after_sha256: sha256_hex(after_slice),
        });
    }

    let output_unpacked_sha256 = sha256_hex(&out);
    let receipt = PatchDryRunReceipt {
        manifest_name: manifest.name.clone(),
        model: expected_model,
        base_version: expected_version.to_owned(),
        base_unpacked_sha256: base_sha,
        output_unpacked_sha256,
        output_len: out.len(),
        record_count: validated.len(),
        total_written_bytes,
        total_changed_bytes,
        before_trailing_checksum_hex: format!("0x{before_tail:08x}"),
        after_trailing_checksum_hex: format!("0x{after_tail:08x}"),
        output_sum32_zero: true,
        fenced_partitions_checked,
        fenced_partitions_byte_identical: true,
        partition_deltas,
        flash_install_enabled: FLASH_INSTALL_ENABLED,
        dry_run_only: true,
    };
    Ok(InRamPatchBuild {
        receipt,
        unpacked_bytes: out,
    })
}

/// Outcome of probing one of the 8 forbidden partitions against [`PatchSpec`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FenceProbeResult {
    pub partition: String,
    pub present_in_image: bool,
    pub rejected: bool,
    pub error_code: DiagnosticErrorCode,
    pub message: String,
}

/// Probes all 8 unconditionally forbidden partitions via [`PatchSpec::new`] and
/// confirms every single one fails closed with `E_PATCH_FORBIDDEN_PARTITION`.
pub fn run_fence_self_test(present_tags: &[String]) -> Vec<FenceProbeResult> {
    PartitionKind::FORBIDDEN
        .iter()
        .map(|&kind| {
            let tag = kind.tag().to_owned();
            let present_in_image = present_tags.iter().any(|t| t == &tag);
            match PatchSpec::new(kind, 0, vec![0]) {
                Err(v) => {
                    let err = InstallerError::from_safety_violation(v);
                    FenceProbeResult {
                        partition: tag,
                        present_in_image,
                        rejected: err.diagnostic_code()
                            == DiagnosticErrorCode::EPatchForbiddenPartition,
                        error_code: err.diagnostic_code(),
                        message: err.to_string(),
                    }
                }
                Ok(_) => FenceProbeResult {
                    partition: tag,
                    present_in_image,
                    rejected: false,
                    error_code: DiagnosticErrorCode::None,
                    message: "unexpectedly permitted".to_owned(),
                },
            }
        })
        .collect()
}

/// Pre-flight gate inputs shared by the web UI and CLI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreflightInput {
    pub firmware_verified: bool,
    pub fence_verified: bool,
    pub backup_verified: bool,
    pub sd_readback_verified: bool,
    pub battery_percent: u8,
    pub risk_acknowledged: bool,
}

/// Evaluated pre-flight gate status.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreflightReport {
    pub g1_firmware_verified: bool,
    pub g2_fence_verified: bool,
    pub g3_backup_verified: bool,
    pub g4_sd_readback_verified: bool,
    pub g5_battery_and_risk_ok: bool,
    pub g6_flash_install_enabled: bool,
    pub can_stage_trial: bool,
    pub can_dry_run_patch: bool,
    pub can_stage_flash: bool,
    pub blocking_code: DiagnosticErrorCode,
}

/// Evaluates all safety gates; `can_stage_flash` is unconditionally `false`
/// while [`FLASH_INSTALL_ENABLED`] is `false`.
pub fn evaluate_preflight_gates(input: &PreflightInput) -> PreflightReport {
    let g5 = input.battery_percent >= MIN_INSTALL_BATTERY_PERCENT && input.risk_acknowledged;
    let g6 = FLASH_INSTALL_ENABLED;
    let blocking_code = if !input.firmware_verified || !input.fence_verified {
        DiagnosticErrorCode::EFwNotGr
    } else if !input.backup_verified {
        DiagnosticErrorCode::EBackupRequired
    } else if input.battery_percent < MIN_INSTALL_BATTERY_PERCENT {
        DiagnosticErrorCode::EBatteryLow
    } else if !input.risk_acknowledged {
        DiagnosticErrorCode::ERiskAckRequired
    } else if !g6 {
        DiagnosticErrorCode::EFlashInstallGated
    } else {
        DiagnosticErrorCode::None
    };
    PreflightReport {
        g1_firmware_verified: input.firmware_verified,
        g2_fence_verified: input.fence_verified,
        g3_backup_verified: input.backup_verified,
        g4_sd_readback_verified: input.sd_readback_verified,
        g5_battery_and_risk_ok: g5,
        g6_flash_install_enabled: g6,
        can_stage_trial: input.firmware_verified && input.fence_verified,
        can_dry_run_patch: input.firmware_verified && input.fence_verified,
        can_stage_flash: input.firmware_verified
            && input.fence_verified
            && input.backup_verified
            && g5
            && g6,
        blocking_code,
    }
}

/// Request to promote a patch manifest into a flashable build.
pub struct FlashBuildRequest<'a> {
    pub unpacked: &'a [u8],
    pub report: &'a FirmwareVerificationReport,
    pub manifest: &'a PatchManifest,
    pub backup: Option<&'a VerifiedBackupReceipt>,
    pub battery_percent: u8,
    pub risk_acknowledged: bool,
}

/// Enforces mandatory verified stock backup, battery/risk gates, the full
/// in-RAM safety-fenced patch validation, and the hard `FLASH_INSTALL_ENABLED`
/// gate. Always fails closed with `E_FLASH_INSTALL_GATED` while flash promotion
/// awaits physical-hardware sign-off.
pub fn request_flash_build(
    req: &FlashBuildRequest<'_>,
) -> Result<PatchDryRunReceipt, InstallerError> {
    let backup = req.backup.ok_or(InstallerError::BackupRequired)?;
    validate_backup_receipt(backup, req.report.model)?;
    if req.battery_percent < MIN_INSTALL_BATTERY_PERCENT {
        return Err(InstallerError::BatteryLow {
            actual: req.battery_percent,
            minimum: MIN_INSTALL_BATTERY_PERCENT,
        });
    }
    if !req.risk_acknowledged {
        return Err(InstallerError::RiskAckRequired);
    }
    let build = apply_patch_manifest_in_ram(
        req.unpacked,
        req.report.model,
        &req.report.version,
        req.manifest,
    )?;
    if !FLASH_INSTALL_ENABLED {
        return Err(InstallerError::FlashInstallGated);
    }
    Ok(build.receipt)
}

// ---------------------------------------------------------------------------
// 4. Allowlist-only, non-PII diagnostics & GitHub issue URL builder
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum IssueCategory {
    BugReport,
    GeneralFeedback,
    FirmwareSupport,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticsSnapshot {
    pub git_commit: String,
    pub selected_model: CameraModel,
    pub current_step: String,
    pub selected_mode: String,
    pub firmware_status: String,
    pub backup_verified: bool,
    pub sd_readback_verified: bool,
    pub fs_access_available: bool,
    pub os_family: String,
    pub browser_family: String,
    pub last_error_code: DiagnosticErrorCode,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticsBundle {
    pub text: String,
    pub github_url: String,
}

fn sanitize_token(raw: &str, allowed: &[&'static str], fallback: &'static str) -> &'static str {
    let lower = raw.trim().to_ascii_lowercase();
    allowed
        .iter()
        .copied()
        .find(|&item| item == lower)
        .unwrap_or(fallback)
}

fn sanitize_commit(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed == "dev" {
        return "dev".to_owned();
    }
    if (7..=16).contains(&trimmed.len()) && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        trimmed.to_ascii_lowercase()
    } else {
        "unknown".to_owned()
    }
}

fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Builds a strictly allowlisted, PII-free diagnostics block and pre-filled
/// GitHub issue URL (never includes file paths, serial numbers, or firmware bytes).
pub fn build_diagnostics_bundle(
    snap: &DiagnosticsSnapshot,
    category: IssueCategory,
    repo_url: &str,
    include_diag: bool,
) -> Result<DiagnosticsBundle, InstallerError> {
    let base = repo_url.trim().trim_end_matches('/');
    if !base.starts_with("https://github.com/") {
        return Err(InstallerError::DiagnosticsInvalid(
            "repo_url must start with https://github.com/".to_owned(),
        ));
    }
    let commit = sanitize_commit(&snap.git_commit);
    let step = sanitize_token(
        &snap.current_step,
        &["prepare", "stage", "ready"],
        "unknown",
    );
    let mode = sanitize_token(
        &snap.selected_mode,
        &[
            "none",
            "stage_a_trial",
            "patch_dry_run",
            "factory_restore",
            "clean_sd",
        ],
        "none",
    );
    let fw_status = sanitize_token(
        &snap.firmware_status,
        &[
            "not_loaded",
            "verified",
            "model_mismatch",
            "unsupported_version",
            "unsupported_variant",
            "error",
        ],
        "unknown",
    );
    let os = sanitize_token(
        &snap.os_family,
        &["macos", "linux", "windows", "chromeos", "android", "ios"],
        "unknown",
    );
    let browser = sanitize_token(
        &snap.browser_family,
        &["chrome", "edge", "firefox", "safari", "other"],
        "unknown",
    );

    let text = format!(
        "app_version: {APP_VERSION} ({commit})\n\
         flash_install_enabled: {FLASH_INSTALL_ENABLED}\n\
         model: {} ({})\n\
         step: {step}\n\
         mode: {mode}\n\
         firmware_status: {fw_status}\n\
         backup_verified: {}\n\
         sd_readback_verified: {}\n\
         fs_access_available: {}\n\
         os: {os}\n\
         browser: {browser}\n\
         last_error_code: {}",
        snap.selected_model.display_name(),
        snap.selected_model.code(),
        snap.backup_verified,
        snap.sd_readback_verified,
        snap.fs_access_available,
        snap.last_error_code.as_str(),
    );

    let (title, labels) = match category {
        IssueCategory::BugReport => (
            format!(
                "[Web] Issue on {} ({})",
                snap.selected_model.display_name(),
                snap.last_error_code
            ),
            "bug",
        ),
        IssueCategory::GeneralFeedback => ("[Feedback] GR web / roadmap".to_owned(), "enhancement"),
        IssueCategory::FirmwareSupport => (
            format!(
                "[Firmware] Support request ({})",
                snap.selected_model.display_name()
            ),
            "enhancement",
        ),
    };
    let body = if include_diag {
        format!("### Summary\n\n\n### Diagnostics (non-personal)\n```text\n{text}\n```\n")
    } else {
        "### Summary\n\n".to_owned()
    };

    let github_url = format!(
        "{base}/issues/new?labels={}&title={}&body={}",
        percent_encode(labels),
        percent_encode(&title),
        percent_encode(&body),
    );
    if github_url.len() > MAX_GITHUB_ISSUE_URL_BYTES {
        return Err(InstallerError::DiagnosticsInvalid(format!(
            "generated issue URL exceeds {MAX_GITHUB_ISSUE_URL_BYTES} bytes"
        )));
    }
    Ok(DiagnosticsBundle { text, github_url })
}
