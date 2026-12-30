//! Isolated Ricoh GR target-family implementation (`ricoh-gr-iii` / `KB588`
//! v2.21, `ricoh-gr-iiix` / `KB609` v1.71, `ricoh-gr-iv` / `KB636` v1.21;
//! legacy aliases `gr3`, `gr3x`, `gr4`).
//!
//! All Ricoh Type-2 LZSS container parsing, 16-byte tagged partition and `RES`
//! tables, 8-partition write-safety fence (`BOOTPARA`, `DRAMPARA`, `PARTPARA`,
//! `M0`, `BOOT`, `CPU`, `SRIC`, `FDRVPARA`), verified off-card stock backup
//! `.zip` handling, reversible Stage A SD trial-pack staging, safety-fenced
//! in-RAM patch-manifest dry-runs, and `A7RTOS` AF/lens parameter extractors
//! live strictly inside this module. Associated freestanding ARMv7 hook/ELF
//! builders and GR IV tethered HIL live in `gr-fw-hooks::targets::{ricoh_gr3,
//! ricoh_gr4}` and `fw/hil/ricoh-gr-iv`.

#[cfg(feature = "std")]
mod container;
#[cfg(feature = "std")]
mod extract;
mod model;
#[cfg(feature = "std")]
mod partition;
#[cfg(feature = "std")]
mod stage;

#[cfg(feature = "std")]
pub use container::{
    format_display_version, format_internal_version, inspect_firmware_input,
    parse_container_footer, parse_container_header, parse_model_slug, release_for_model,
    sum_u32_le_padded, summarize_partitions, unpack_container, unpack_lzss_type2,
    verify_firmware_input, ContainerFooter, ContainerHeader, ExpectedPartition, FirmwareInputKind,
    FirmwareInspection, FirmwareRelease, FirmwareVerificationReport, PartitionSummary,
    SafetyFenceSummary, VariantEntry, VerifiedFirmware, APP_VERSION, CONTAINER_FOOTER_LEN,
    CONTAINER_FW_TYPE, CONTAINER_HEADER_LEN, CONTAINER_MARKER, FLASH_INSTALL_ENABLED,
    MAX_PACKED_LEN, MAX_RICOH_UNPACKED_LEN, MAX_UNPACKED_LEN, MIN_INSTALL_BATTERY_PERCENT,
    MIN_SD_FREE_BYTES, MODEL_ID_GR4_HDF, MODEL_ID_GR4_MONOCHROME, STREAM_CHUNK_SIZE,
    SUPPORTED_RELEASES, VARIANT_ENTRY_LEN,
};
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
const RICOH_CONTAINER_MAGIC: &[u8; 8] = b"RICOH\0\0\0";

/// Returns `true` if `bytes` begins with the Ricoh Type-2 container header
/// magic or an unpacked Ricoh partition stream header.
#[cfg(feature = "std")]
pub fn has_ricoh_firmware_magic(bytes: &[u8]) -> bool {
    bytes.starts_with(RICOH_CONTAINER_MAGIC)
        || bytes.starts_with(b"BOOTPARA")
        || (SUPPORTED_RELEASES
            .iter()
            .any(|r| r.unpacked_len == bytes.len())
            && bytes.get(0x58..0x60) == Some(b"DRAMPARA".as_slice()))
}

/// Returns `true` if a raw buffer or clean filename looks like a Ricoh GR
/// firmware container, unpacked partition stream, or `fwdc*.bin` package.
#[cfg(feature = "std")]
pub(crate) fn looks_like_ricoh_payload(file_name: Option<&str>, bytes: &[u8]) -> bool {
    if has_ricoh_firmware_magic(bytes) {
        return true;
    }
    if let Some(name) = file_name {
        if is_root_firmware_filename(name) {
            return true;
        }
        let lower = name.to_ascii_lowercase();
        if lower.starts_with("gr3_") || lower.starts_with("gr3x_") || lower.starts_with("gr4_") {
            return true;
        }
    }
    false
}

/// Dispatches Ricoh GR firmware inspection into the unified multi-camera
/// [`super::MultiCameraInspection`] contract while preserving 100% of
/// [`inspect_firmware_input`]'s verification, variant, and safety-fence checks.
#[cfg(feature = "std")]
pub(crate) fn inspect_for_catalog(
    target_hint: Option<&'static crate::catalog::CameraTargetDescriptor>,
    file_name: Option<&str>,
    raw_bytes: &[u8],
) -> Result<super::MultiCameraInspection, crate::error::InstallerError> {
    use super::{
        compute_structural_summary, InspectionStatus, MultiCameraInspection, SafetyTierSummary,
        VendorInspectionDetail,
    };
    use crate::catalog::{target_for_ricoh_model, VendorId, RICOH_FLASH_SAFETY_POLICY};
    use crate::error::InstallerError;
    use crate::zip::looks_like_zip;

    if raw_bytes.len() > MAX_RICOH_UNPACKED_LEN {
        return Err(InstallerError::SizeMismatch {
            component: "firmware input",
            expected: MAX_RICOH_UNPACKED_LEN,
            actual: raw_bytes.len(),
        });
    }

    let expected_model = target_hint.and_then(|t| t.ricoh_model);
    let (inspection, packed_opt) = inspect_firmware_input(raw_bytes, file_name, expected_model);

    match inspection {
        FirmwareInspection::Verified { error_code, report } => {
            let desc = target_for_ricoh_model(report.model);
            let analyzed = packed_opt.as_deref().unwrap_or(raw_bytes);
            let structure = compute_structural_summary(analyzed);
            let archive_sha256 = report.zip_sha256.clone();
            let archive_entry_name = report.zip_entry_name.clone();
            let check_name = archive_entry_name
                .as_deref()
                .or(file_name)
                .unwrap_or(&report.packed_filename);
            let safety = SafetyTierSummary::from_policy(
                desc.support_tier,
                desc.capabilities,
                &desc.safety_policy,
                desc.safety_policy.matches_updater_filename(check_name),
            );
            let format_classification = match report.input_kind {
                FirmwareInputKind::OfficialZip => "ricoh_type2_lzss_official_zip",
                FirmwareInputKind::ZipArchive => "ricoh_type2_lzss_zip",
                FirmwareInputKind::PackedBin => "ricoh_type2_lzss_container",
                FirmwareInputKind::UnpackedStream => "ricoh_tagged_partition_stream",
            }
            .to_owned();
            Ok(MultiCameraInspection {
                vendor: VendorId::Ricoh,
                target_id: Some(desc.id),
                target_slug: Some(desc.slug.to_owned()),
                display_name: format!("{} v{}", desc.display_name, report.version),
                target_kind: Some(desc.kind),
                file_name: file_name.map(str::to_owned),
                archive_sha256,
                archive_entry_name,
                format_classification,
                analysis_provenance:
                    "pinned_sha256_sum32_and_partition_table_verified (8 forbidden partitions fenced)"
                        .to_owned(),
                status: InspectionStatus::VerifiedPinnedRelease,
                structure,
                safety,
                detail: VendorInspectionDetail::RicohGr {
                    inspection: Box::new(FirmwareInspection::Verified {
                        error_code,
                        report,
                    }),
                },
            })
        }
        FirmwareInspection::UnsupportedVersion {
            error_code,
            model,
            display_name,
            detected_version,
            detected_internal,
            supported_version,
            size_bytes,
            sha256,
            support_report,
            message,
        } => {
            let desc = target_for_ricoh_model(model);
            let (analyzed, archive_sha256, archive_entry_name) = if looks_like_zip(raw_bytes) {
                match super::extract_single_zip_payload(raw_bytes, &[".bin"]) {
                    Ok(Some((entry, payload))) => (
                        Some((entry, payload)),
                        Some(sha256_hex(raw_bytes)),
                        None::<()>,
                    ),
                    _ => (None, Some(sha256_hex(raw_bytes)), None),
                }
            } else {
                (None, None, None)
            };
            let _ = archive_entry_name;
            let (entry_name, structure) = match analyzed {
                Some((entry, payload)) => (Some(entry), compute_structural_summary(&payload)),
                None => (None, compute_structural_summary(raw_bytes)),
            };
            let check_name = entry_name.as_deref().or(file_name).unwrap_or("");
            let safety = SafetyTierSummary::from_policy(
                desc.support_tier,
                desc.capabilities,
                &desc.safety_policy,
                desc.safety_policy.matches_updater_filename(check_name),
            );
            Ok(MultiCameraInspection {
                vendor: VendorId::Ricoh,
                target_id: Some(desc.id),
                target_slug: Some(desc.slug.to_owned()),
                display_name: format!("{} v{} (unpinned)", desc.display_name, detected_version),
                target_kind: Some(desc.kind),
                file_name: file_name.map(str::to_owned),
                archive_sha256,
                archive_entry_name: entry_name,
                format_classification: "ricoh_type2_lzss_unpinned_version".to_owned(),
                analysis_provenance:
                    "ricoh_type2_header_and_packed_sum32_verified (version not in pinned release table)"
                        .to_owned(),
                status: InspectionStatus::UnverifiedContainerRecognized,
                structure,
                safety,
                detail: VendorInspectionDetail::RicohGr {
                    inspection: Box::new(FirmwareInspection::UnsupportedVersion {
                        error_code,
                        model,
                        display_name,
                        detected_version,
                        detected_internal,
                        supported_version,
                        size_bytes,
                        sha256,
                        support_report,
                        message,
                    }),
                },
            })
        }
        FirmwareInspection::UnsupportedVariant {
            error_code,
            variant_label,
            model_id,
            detected_version,
            size_bytes,
            sha256,
            support_report,
            message,
        } => {
            let (entry_name, archive_sha256, structure) = if looks_like_zip(raw_bytes) {
                if let Ok(Some((entry, payload))) =
                    super::extract_single_zip_payload(raw_bytes, &[".bin"])
                {
                    (
                        Some(entry),
                        Some(sha256_hex(raw_bytes)),
                        compute_structural_summary(&payload),
                    )
                } else {
                    (
                        None,
                        Some(sha256_hex(raw_bytes)),
                        compute_structural_summary(raw_bytes),
                    )
                }
            } else {
                (None, None, compute_structural_summary(raw_bytes))
            };
            let check_name = entry_name.as_deref().or(file_name).unwrap_or("");
            let safety = SafetyTierSummary::from_policy(
                crate::catalog::SupportTier::ContainerInspectReadOnly,
                crate::catalog::CapabilitySet {
                    container_inspect: true,
                    container_verify: false,
                    stock_backup_archive: false,
                    sd_ram_trial_pack: false,
                    in_ram_patch_dry_run: false,
                    stock_tether_hil: false,
                    af_simulation: false,
                    flash_write: false,
                },
                &RICOH_FLASH_SAFETY_POLICY,
                RICOH_FLASH_SAFETY_POLICY.matches_updater_filename(check_name),
            );
            Ok(MultiCameraInspection {
                vendor: VendorId::Ricoh,
                target_id: None,
                target_slug: None,
                display_name: format!("Ricoh {variant_label} (unpinned variant)"),
                target_kind: Some(crate::catalog::TargetKind::FixedLensBody),
                file_name: file_name.map(str::to_owned),
                archive_sha256,
                archive_entry_name: entry_name,
                format_classification: "ricoh_type2_lzss_unpinned_variant".to_owned(),
                analysis_provenance:
                    "ricoh_type2_header_recognized (distinct sibling variant not in pinned release table; trial staging disabled)"
                        .to_owned(),
                status: InspectionStatus::UnverifiedContainerRecognized,
                structure,
                safety,
                detail: VendorInspectionDetail::RicohGr {
                    inspection: Box::new(FirmwareInspection::UnsupportedVariant {
                        error_code,
                        variant_label,
                        model_id,
                        detected_version,
                        size_bytes,
                        sha256,
                        support_report,
                        message,
                    }),
                },
            })
        }
        FirmwareInspection::ModelMismatch {
            expected_model,
            detected_model,
            detected_version,
            ..
        } => Err(InstallerError::ModelMismatch {
            expected: expected_model,
            detected: detected_model,
            detected_version,
        }),
        FirmwareInspection::Error { .. } => {
            // Re-run `verify_firmware_input` to surface the exact typed `InstallerError`.
            match verify_firmware_input(raw_bytes, file_name, expected_model) {
                Ok(_) => Err(InstallerError::HeaderInvalid(
                    "inconsistent Ricoh firmware inspection state".to_owned(),
                )),
                Err(err) => Err(err),
            }
        }
    }
}
