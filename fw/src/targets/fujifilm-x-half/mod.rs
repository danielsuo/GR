//! Isolated Fujifilm X half (`FINEPIX X-HF1`, `KC36D10`, `x.5`) firmware target —
//! pure-Rust, `#![forbid(unsafe_code)]`, WASM-ready core implementing the
//! `Ver.2.00` (`v2.0.0-x.5.2`) Sunplus/iCatch `SUNP BURN FILE` (`.DAT`/`.brn`)
//! verifier & `DRAM CODE`-only patcher, zero-teardown installer safety gates
//! (`I1`–`I6`, `G1`–`G8`), SD backup/staging/recovery helpers, offline Adobe
//! DNG 1.4 encoder (`raw2dng`), and non-PII diagnostic snapshot serializer
//! specified in `docs/fujifilm-x-half.md` (`§1`–`§8`).
//!
//! Distinct from [`super::fujifilm_x`] (X-Processor 4/5 signed `type=4/6/8`
//! bodies and XF/XC lenses): the X half is an iCatchtek `SPCA6500` Cortex-A7
//! camera. The shared `gr_fw::inspect_firmware_bytes` dispatcher only exposes
//! read-only inspection here (`flash_write_allowed = false`); the gated
//! `v2.0.0-x.5.2` patch/stage/install workflow is strictly isolated to this
//! module, `cli/fujifilm-x-half` (`fujifilm-x-half`), and
//! `wasm/fujifilm-x-half` (`web/fujifilm-x-half/`), and is licensed under
//! MIT (see `fw/src/targets/fujifilm-x-half/LICENSE`).

#![forbid(unsafe_code)]

pub mod constants;
pub mod diagnostics;
pub mod dng;
pub mod error;
pub mod exif;
pub mod fif1;
pub mod firmware;
pub mod installer;
pub mod patch_v1;
pub mod registry;
pub mod usb;
pub mod zip;

/// Release date recorded for `v2.0.0-x.5.2` in `changelogs/fujifilm-x-half.md`.
pub const RELEASE_DATE: &str = "2026-12-31";

/// Repository-relative path to the stored Fujifilm X half changelog.
pub const RELEASE_CHANGELOG_PATH: &str = "changelogs/fujifilm-x-half.md";

/// Full versioned Markdown changelog from `changelogs/fujifilm-x-half.md`.
pub const RELEASE_CHANGELOG_MD: &str = include_str!("../../../../changelogs/fujifilm-x-half.md");

/// Concise changelog summary for `v2.0.0-x.5.2` (used by `fujifilm-x-half changelog --summary`).
pub const RELEASE_CHANGELOG_SUMMARY: &str = "\
Changelog summary — v2.0.0-x.5.2 (2026-12-31, pre-hardware validation):
- Native in-camera DNG 1.4.0.0: paired DSCFxxxx.JPG + uncompressed 16-bit linear
  Bayer DSCFxxxx.DNG (4864x3648 RGGB, 35,569,664 B) with transactional header/
  pixel/close error checking + partial-file unlink, OOM .DNG->.RAW fallback,
  4-field PAR0/80x60/DAT0/0x9600 LSCIQ1.BIN OpcodeList2 guard, OpcodeList3
  WarpRectilinear, dual-illuminant ColorMatrix/ForwardMatrix, live AsShotNeutral,
  EXIF, and AsShotProfileName across all 13 Film Simulations.
- Menu, HUD & SD kill-switch: 4-row IMAGE SIZE menu (L, M, S, L+RAW), live-view
  RAW badge, and 1-shot lazy SD runtime kill-switch (D:\\XHALF.OFF) reverting all
  hooks to stock 3-row L/M/S JPEG-only behavior without re-flashing.
- Safety, backup & restore: 17 disjoint 4-byte-aligned DRAM CODE hunks (4,588 B
  span, 3,531 B differing for 2.00.06); 0 B in Stage-1 ISP, DRAMPAR3, Linux,
  RES A/B, or 21 HDR3 calibration records. Patched .06/.07 images are unsigned
  (rejected with 0 NAND writes by normal stock OTA); Tier-0 RAM-only probe is the
  mandatory first hardware step, Path 2B requires a fresh cold boot (do not open
  MENU -> FIRMWARE first; cmd> has no I-cache invalidate command), dual-read
  SHA-256 verification applies to every present HDR3 file with exact present/
  absent counts, UISETUPO.BIN +0x11e clears via L/M/S or USER SETTING -> RESET,
  and PLAY+Power / Stage-1 ISP D:\\firmware.brn recovery are statically verified
  (pre-hardware).";

pub use diagnostics::{
    build_firmware_support_issue_url, build_firmware_support_mailto_url, build_github_issue_url,
    build_mailto_fallback_url, is_windows_platform, ActiveView, AppVersion, BrowserFamily,
    CoarseBrowser, CoarseOs, CpuArch, DiagnosticCapabilities, DiagnosticsSnapshot,
    FirmwareDiagStatus, FirmwareSupportReport, GateId, GateOutcome, IssueCategory, LastGate,
    OsFamily, SelectedMode,
};
pub use dng::{
    convert_raw_to_dng, encode_icatch_trailer, encode_opcode_list2_gain_maps,
    encode_opcode_list3_warp_rectilinear, parse_raw_file, verify_dng_integrity, CfaPattern,
    DngOptions, IcatchTrailer, ParsedRaw, Raw2DngInputs, Raw2DngOutput, VerifiedDngSummary,
};
pub use error::{DiagnosticErrorCode, Result, X5Error};
pub use exif::{parse_exif_tiff, parse_jpeg_exif, ExifMetadata, GpsMetadata, SRational, URational};
pub use fif1::{
    decode_minifloat_4e12m, ColdBinInfo, Fif1Archive, Fif1Entry, Fif1EntryMeta, LdcTable,
    LeniqArchive, LscArchive, LscTable, WarpRectilinearParams,
};
pub use firmware::{
    brn_sum_u32, build_patched_brn_streaming, build_patched_dram_streaming,
    build_recovery_brn_streaming, copy_verified_stock_fpupdate, parse_and_verify_hdr3,
    recompute_brn_checksum, verify_brn_readback, verify_exact_readback, verify_iab_footer,
    verify_master_header, verify_stock_fpupdate, BrnChecksumHasher, BrnReadbackReceipt,
    BuiltinPatchId, FirmwareVerificationReport, PatchProfile, PatchedBrnReceipt,
    PatchedDramReceipt, RecoveryBrnReceipt, StreamingBrnPatcher, StreamingBrnReadbackVerifier,
    StreamingExactReadbackVerifier, StreamingFirmwareVerifier, StreamingRecoveryBrnBuilder,
    VerifiedStockFirmware, WordPatch,
};
pub use installer::{
    build_backup_manifest, check_sd_root_clean, evaluate_preflight_gates, execute_hdr3_restore,
    execute_path_2a_restore_stock_fw1, execute_tier0_trial, execute_tier1_camera_dump,
    execute_tier2_path_2a, execute_tier2_path_2b, expected_hdr3_restore_files, md5_bytes,
    parse_md5sums, parse_mtd_done_sentinel, parse_proc_mtd, parse_sha256sums,
    plan_hdr3_restore_commands, plan_hdr3_restore_readback_commands, validate_enable_test_sentinel,
    verify_hdr3_restore_readback, verify_hdr3_restore_sources, verify_path_2a_readback,
    verify_tier0_raw_capture, ApprovedInstallPlan, BackupFileRecord, BackupManifest,
    BackupVerificationInput, BinaryArtifactRecord, ColdBackupSummary, ControlTransportKind,
    GateCheck, GateReport, Hdr3FileDigest, Hdr3InventorySummary, Hdr3RestoreReceipt, InstallMode,
    LinuxRootBridge, LsciqBackupSummary, Md5Hasher, MtdDeviceDigest, MtdDoneSentinel,
    MtdPartitionRecord, MtdReceiptAlgorithm, ObservedMtdPartition, ObservedVfsFile, Path2aReceipt,
    Path2bReceipt, PreflightInput, ProcMtdEntry, StagedInstallArtifact, Tier0CommandReceipt,
    Tier0Config, Tier0RawReceipt, Tier1DumpConfig, Tier1DumpReceipt, DUMP_MTD_SCRIPT,
    HDR3_RESTORE_VERIFY_REL_DIR,
};
pub use registry::{
    identify_firmware, identify_firmware_bytes, parse_ffsd_brn_banner, parse_x5_release_tag,
    FirmwareIdentifier, FirmwareMatch, FirmwareRegistry, FirmwareSupportEntry, ParsedFfsdBanner,
};
pub use usb::{
    exec_uvc_command, linux5_run_mtd_backup_token, linux_mount_diskd_cmds,
    linux_run_mtd_backup_cmd, matches_clbt_boot_key, path_2b_ram_stub_cmds, CommandSession,
    Ep0InRequest, Ep0OutTransfer, GDbgCompletion, GDbgStatus, Linux5Token, LinuxCmd, PollPolicy,
    ThreadxCmd, UsbCameraMode, UsbDeviceInfo, UsbTransport, UvcCmd,
};
pub use zip::{
    crc32_bytes, locate_zip_central_directory, parse_zip_central_directory,
    resolve_zip_entry_data_offset, validate_zip_entry_path, Crc32Hasher, StoreZipWriter,
    ZipCentralDirectorySpan, ZipCentralEntry,
};

use super::{
    compute_structural_summary, InspectionPayload, InspectionStatus, MultiCameraInspection,
    SafetyTierSummary, VendorInspectionDetail,
};
use crate::catalog::{CameraTargetDescriptor, CameraTargetId, VendorId};
use crate::error::InstallerError;
use serde::{Deserialize, Serialize};

/// Hard upper bound for a Fujifilm X half (`X-HF1`) `SUNP BURN FILE` `.DAT`
/// container (192 MiB; official `Ver.2.00` `FPUPDATE.DAT` is `165,795,434` B /
/// `158.12` MiB).
pub const MAX_XHALF_DAT_LEN: usize = 192 * 1024 * 1024;

/// Read-only catalog inspection summary for a Fujifilm X half (`X-HF1`)
/// `SUNP BURN FILE` firmware container.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FujifilmXhalfPackageSummary {
    pub package_kind: String,
    pub detected_extension: String,
    pub mount: String,
    pub project_id: String,
    pub firmware_match: FirmwareMatch,
    pub gate_g1_verified: bool,
    pub brn_checksum_hex: Option<String>,
    pub brn_sum32_zero: Option<bool>,
    pub hdr3_entry_count: Option<usize>,
    pub matching_x5_release: Option<String>,
    pub dedicated_workflow_note: String,
}

/// Returns `true` iff `bytes` begins with the 16-byte Sunplus/iCatch
/// `SUNP BURN FILE\0\0` master-header magic used by Fujifilm X half.
pub fn has_xhalf_brn_magic(bytes: &[u8]) -> bool {
    bytes.starts_with(&constants::BRN_MAGIC)
}

/// Returns `Some(CameraTargetId::FujifilmXhalf)` when `bytes` carries
/// `SUNP BURN FILE\0\0` magic, for fail-closed gating in the shared `gr`
/// dispatcher.
pub fn infer_xhalf_gate_target_from_bytes(bytes: &[u8]) -> Option<CameraTargetId> {
    has_xhalf_brn_magic(bytes).then_some(CameraTargetId::FujifilmXhalf)
}

/// Read-only inspection of a Fujifilm X half (`X-HF1`) `FPUPDATE.DAT` for the
/// unified [`crate::inspect_firmware_bytes`] dispatcher.
///
/// Performs zero disk writes, zero patching, and zero flash operations.
/// Rejects oversized, wrong-extension, non-`SUNP BURN FILE`, and
/// foreign-project containers fail-closed when `fujifilm-x-half` is targeted.
pub(crate) fn inspect_firmware(
    explicit_target: Option<&'static CameraTargetDescriptor>,
    input: InspectionPayload<'_>,
) -> std::result::Result<MultiCameraInspection, InstallerError> {
    let target = explicit_target.unwrap_or_else(|| CameraTargetId::FujifilmXhalf.descriptor());
    if target.id != CameraTargetId::FujifilmXhalf {
        return Err(InstallerError::TargetMismatch {
            target: target.id,
            reason: format!(
                "input carries Sunplus/iCatch `SUNP BURN FILE` magic (Fujifilm X half `fujifilm-x-half`), not `{}`",
                target.slug
            ),
        });
    }
    if input.bytes.len() > MAX_XHALF_DAT_LEN {
        return Err(InstallerError::SizeMismatch {
            component: "Fujifilm X half firmware container",
            expected: MAX_XHALF_DAT_LEN,
            actual: input.bytes.len(),
        });
    }
    if let Some(name) = input.effective_name() {
        let lower = name.to_ascii_lowercase();
        if !lower.ends_with(".dat") {
            return Err(InstallerError::TargetMismatch {
                target: target.id,
                reason: format!(
                    "expected a Fujifilm X half `.DAT` firmware file for `{}`, got `{name}`",
                    target.slug
                ),
            });
        }
        if lower.starts_with("xf") || lower.starts_with("xc") || lower.starts_with("gf") {
            return Err(InstallerError::TargetMismatch {
                target: target.id,
                reason: format!(
                    "filename `{name}` matches a Fujifilm interchangeable-lens `.DAT`, not fixed-lens `{}`",
                    target.slug
                ),
            });
        }
    }

    let fw_match = identify_firmware_bytes(input.bytes);
    let (
        status,
        format_classification,
        provenance,
        gate_g1_verified,
        brn_checksum_hex,
        brn_sum32_zero,
        hdr3_entry_count,
        matching_x5_release,
    ) = match &fw_match {
        FirmwareMatch::Supported(entry) => {
            let report = verify_stock_fpupdate(std::io::Cursor::new(input.bytes)).map_err(|e| {
                InstallerError::TargetMismatch {
                    target: target.id,
                    reason: format!("Fujifilm X half Gate G1 verification failed: {e}"),
                }
            })?;
            (
                InspectionStatus::VerifiedPinnedRelease,
                format!(
                    "fujifilm_xhalf_sunp_brn_v{}_signed_dat",
                    entry.fuji_internal_version
                ),
                format!(
                    "Byte-verified official Fujifilm X half (X-HF1 / {}) Ver. {} (internal {}) via Gate G1 (all pinned region SHA-256s, HDR3, IAB footer, and BRN sum_u32 == 0). Matching isolated x.5 release: {}.",
                    constants::X5_FUJI_PROJECT_ID,
                    entry.fuji_display_version,
                    entry.fuji_internal_version,
                    entry.x5_release_tag
                ),
                true,
                Some(format!("0x{:08x}", report.brn_checksum)),
                Some(report.brn_sum_u32 == 0),
                Some(report.hdr3_paths.len()),
                Some(entry.x5_release_tag.clone()),
            )
        }
        FirmwareMatch::UnsupportedVersion {
            detected_version,
            detected_internal_version,
            ..
        } => {
            let ver_label = detected_internal_version
                .as_deref()
                .or(detected_version.as_deref())
                .unwrap_or("unknown");
            (
                InspectionStatus::UnverifiedContainerRecognized,
                "fujifilm_xhalf_sunp_brn_unpinned_dat".to_owned(),
                format!(
                    "Recognized Sunplus/iCatch SUNP BURN FILE container for Fujifilm X half (detected version: {ver_label}), but SHA-256 is not pinned in the x.5 registry; patching and installation fail closed."
                ),
                false,
                None,
                None,
                None,
                None,
            )
        }
        FirmwareMatch::NotXHalfFirmware { reason } => {
            return Err(InstallerError::TargetMismatch {
                target: target.id,
                reason: reason.clone(),
            });
        }
    };

    let structure = compute_structural_summary(input.bytes);
    let updater_blocked = input
        .effective_name()
        .map(|n| target.safety_policy.matches_updater_filename(n))
        .unwrap_or(true);
    let safety = SafetyTierSummary::from_policy(
        target.support_tier,
        target.capabilities,
        &target.safety_policy,
        updater_blocked,
    );

    Ok(MultiCameraInspection {
        vendor: VendorId::Fujifilm,
        target_id: Some(target.id),
        target_slug: Some(target.slug.to_owned()),
        display_name: target.display_name.to_owned(),
        target_kind: Some(target.kind),
        file_name: input.outer_file_name.map(str::to_owned),
        archive_sha256: input.archive_sha256,
        archive_entry_name: input.archive_entry_name,
        format_classification,
        analysis_provenance: provenance,
        status,
        structure,
        safety,
        detail: VendorInspectionDetail::FujifilmXhalf(Box::new(FujifilmXhalfPackageSummary {
            package_kind: "sunp_burn_file_dat".to_owned(),
            detected_extension: ".dat".to_owned(),
            mount: target.mount.to_owned(),
            project_id: constants::X5_FUJI_PROJECT_ID.to_owned(),
            firmware_match: fw_match,
            gate_g1_verified,
            brn_checksum_hex,
            brn_sum32_zero,
            hdr3_entry_count,
            matching_x5_release,
            dedicated_workflow_note:
                "Shared gr/gr-wasm inspection is strictly read-only. Use the isolated x.5 CLI (`fujifilm-x-half`) or web app (`./fujifilm-x-half/`) for mandatory-backup G1-G8-gated v2.0.0-x.5.2 setup, restore, and offline RAW -> DNG 1.4 conversion."
                    .to_owned(),
        })),
    })
}
