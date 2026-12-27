//! Isolated Fujifilm X target-family read-only firmware inspector
//! (`fujifilm-x100vi` X100VI, `fujifilm-xt30iii` X-T30 III, `fujifilm-xf23f2`
//! XF 23mm f/2 R WR, and `fujifilm-xc15-45` XC 15-45mm f/3.5-5.6 OIS PZ).
//!
//! All Fujifilm targets operate under [`SupportTier::TetherAndSimOnly`] and
//! [`FUJIFILM_FLASH_SAFETY_POLICY`]:
//! - Zero writes to body flash, lens MCU flash, or factory service calibration.
//! - `FPUPDATE.DAT`, `XF*.DAT`, `GF*.DAT`, `XC*.DAT`, and `FWUP*.DAT` packages
//!   are strictly blocked from SD-root staging; trial-pack staging fails closed
//!   with [`InstallerError::UnsupportedForTarget`].
//! - Only byte-exact, format-agnostic properties (file size, alignment, SHA-256,
//!   filename/package classification, leading bytes, printable ASCII header
//!   preview, and fixed-window Shannon entropy sections) are reported. No
//!   unverified proprietary Fujifilm `.DAT` header offsets or cipher fields are
//!   guessed.

use super::{
    compute_structural_summary, InspectionPayload, InspectionStatus, MultiCameraInspection,
    SafetyTierSummary, VendorInspectionDetail,
};
use crate::catalog::{
    CameraTargetDescriptor, CameraTargetId, CapabilitySet, SupportTier, TargetKind, VendorId,
    FUJIFILM_FLASH_SAFETY_POLICY,
};
use crate::error::InstallerError;
use serde::{Deserialize, Serialize};

/// Filename-level package classification for Fujifilm `.DAT` firmware files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FujifilmPackageKind {
    /// Body firmware package (`FPUPDATE.DAT` or `FWUP*.DAT`, case-insensitive).
    BodyFpUpdateDat,
    /// Fujinon XF X-mount interchangeable-lens package (`XF*.DAT`, case-insensitive).
    XfLensDat,
    /// Fujinon XC X-mount interchangeable-lens package (`XC*.DAT`, case-insensitive).
    XcLensDat,
    /// Fujinon GF G-mount interchangeable-lens package (`GF*.DAT`, case-insensitive).
    GfLensDat,
    /// Other `.DAT` package inspected in read-only mode.
    GenericDat,
}

impl FujifilmPackageKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BodyFpUpdateDat => "fujifilm_body_fpupdate_dat",
            Self::XfLensDat => "fujifilm_xf_lens_dat",
            Self::XcLensDat => "fujifilm_xc_lens_dat",
            Self::GfLensDat => "fujifilm_gf_lens_dat",
            Self::GenericDat => "fujifilm_generic_dat",
        }
    }

    pub const fn mount_label(self) -> &'static str {
        match self {
            Self::GfLensDat => "Fujifilm G",
            Self::XfLensDat | Self::XcLensDat => "Fujifilm X",
            Self::BodyFpUpdateDat | Self::GenericDat => "Fujifilm X / Fixed",
        }
    }

    pub fn from_filename(name: &str) -> Option<Self> {
        let lower = name.to_ascii_lowercase();
        if !lower.ends_with(".dat") {
            return None;
        }
        if lower == "fpupdate.dat" || lower.starts_with("fwup") {
            Some(Self::BodyFpUpdateDat)
        } else if lower.starts_with("xf") {
            Some(Self::XfLensDat)
        } else if lower.starts_with("xc") {
            Some(Self::XcLensDat)
        } else if lower.starts_with("gf") {
            Some(Self::GfLensDat)
        } else {
            Some(Self::GenericDat)
        }
    }

    fn validate_for_target(
        self,
        target: &CameraTargetDescriptor,
        file_name: &str,
    ) -> Result<(), InstallerError> {
        let ok = match self {
            Self::BodyFpUpdateDat => !target.kind.is_lens(),
            Self::XfLensDat => target.id == CameraTargetId::FujifilmXf23f2,
            Self::XcLensDat => target.id == CameraTargetId::FujifilmXc1545,
            Self::GfLensDat => false,
            Self::GenericDat => true,
        };
        if ok {
            Ok(())
        } else {
            Err(InstallerError::TargetMismatch {
                target: target.id,
                reason: format!(
                    "package `{file_name}` ({}) does not match target `{}` ({}, mount {})",
                    self.as_str(),
                    target.slug,
                    target.kind,
                    target.mount
                ),
            })
        }
    }
}

/// Read-only Fujifilm inspection metadata (strictly byte-verified; zero
/// unverified proprietary offset assumptions).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FujifilmPackageSummary {
    pub package_kind: FujifilmPackageKind,
    pub detected_extension: String,
    pub mount: String,
    pub header_offsets_assumed: bool,
    pub sd_root_warning: String,
}

/// Infers a specific Fujifilm X [`CameraTargetId`] from a clean `.DAT` filename
/// when the stem unambiguously names a registered body or lens.
pub fn infer_fujifilm_target_from_filename(name: &str) -> Option<CameraTargetId> {
    let kind = FujifilmPackageKind::from_filename(name)?;
    let lower = name.to_ascii_lowercase();
    let stem = lower.strip_suffix(".dat").unwrap_or(&lower);
    match kind {
        FujifilmPackageKind::XfLensDat => {
            if stem.contains("xf23") || stem.contains("xf_23") || stem.contains("xf-23") {
                Some(CameraTargetId::FujifilmXf23f2)
            } else {
                None
            }
        }
        FujifilmPackageKind::XcLensDat => {
            if stem.contains("xc15") || stem.contains("xc_15") || stem.contains("xc-15") {
                Some(CameraTargetId::FujifilmXc1545)
            } else {
                None
            }
        }
        FujifilmPackageKind::GfLensDat => None,
        FujifilmPackageKind::BodyFpUpdateDat | FujifilmPackageKind::GenericDat => {
            if stem.contains("x100vi") {
                Some(CameraTargetId::FujifilmX100vi)
            } else if stem.contains("xt30iii")
                || stem.contains("x-t30iii")
                || stem.contains("x_t30_iii")
                || stem.contains("x-t30-iii")
            {
                Some(CameraTargetId::FujifilmXt30iii)
            } else if stem.contains("xf23") {
                Some(CameraTargetId::FujifilmXf23f2)
            } else if stem.contains("xc15") && stem.contains("45") {
                Some(CameraTargetId::FujifilmXc1545)
            } else {
                None
            }
        }
    }
}

pub(crate) fn inspect_firmware(
    target_hint: Option<&'static CameraTargetDescriptor>,
    input: InspectionPayload<'_>,
) -> Result<MultiCameraInspection, InstallerError> {
    let effective_name = input.effective_name();
    let package_kind = match (
        effective_name.and_then(FujifilmPackageKind::from_filename),
        target_hint,
    ) {
        (Some(kind), Some(target)) => {
            kind.validate_for_target(target, effective_name.unwrap_or("<unnamed>"))?;
            kind
        }
        (Some(kind), None) => kind,
        (None, Some(target)) => {
            if let Some(name) = effective_name {
                if let Some((_, ext)) = name.rsplit_once('.') {
                    if !ext.is_empty() {
                        return Err(InstallerError::TargetMismatch {
                            target: target.id,
                            reason: format!(
                                "unsupported file extension `.{}` for `{}` (expected .dat or .zip)",
                                ext.to_ascii_lowercase(),
                                target.slug
                            ),
                        });
                    }
                }
            }
            match target.id {
                CameraTargetId::FujifilmXf23f2 => FujifilmPackageKind::XfLensDat,
                CameraTargetId::FujifilmXc1545 => FujifilmPackageKind::XcLensDat,
                _ => FujifilmPackageKind::BodyFpUpdateDat,
            }
        }
        (None, None) => {
            return Err(InstallerError::UnknownTarget(
                "Fujifilm inspection requires a `.DAT` firmware file or explicit `--target`"
                    .to_owned(),
            ));
        }
    };

    let resolved_target = target_hint.or_else(|| {
        effective_name
            .and_then(infer_fujifilm_target_from_filename)
            .map(CameraTargetId::descriptor)
    });

    let structure = compute_structural_summary(input.bytes);
    let policy = resolved_target
        .map(|t| &t.safety_policy)
        .unwrap_or(&FUJIFILM_FLASH_SAFETY_POLICY);
    let support_tier = resolved_target
        .map(|t| t.support_tier)
        .unwrap_or(SupportTier::TetherAndSimOnly);
    let capabilities = resolved_target
        .map(|t| t.capabilities)
        .unwrap_or(CapabilitySet {
            container_inspect: true,
            container_verify: false,
            stock_backup_archive: false,
            sd_ram_trial_pack: false,
            in_ram_patch_dry_run: false,
            stock_tether_hil: false,
            af_simulation: false,
            flash_write: false,
        });
    let updater_blocked = effective_name
        .map(|n| policy.matches_updater_filename(n))
        .unwrap_or(true);
    let safety =
        SafetyTierSummary::from_policy(support_tier, capabilities, policy, updater_blocked);

    let (target_id, target_slug, display_name, target_kind, mount) = match resolved_target {
        Some(t) => (
            Some(t.id),
            Some(t.slug.to_owned()),
            t.display_name.to_owned(),
            Some(t.kind),
            t.mount,
        ),
        None => {
            let (label, kind) = match package_kind {
                FujifilmPackageKind::BodyFpUpdateDat => (
                    "Fujifilm X Body Firmware (FPUPDATE.DAT, unpinned body)",
                    Some(TargetKind::InterchangeableBody),
                ),
                FujifilmPackageKind::XfLensDat => (
                    "Fujifilm XF Lens Firmware (XF*.DAT, unpinned lens)",
                    Some(TargetKind::InterchangeableLens),
                ),
                FujifilmPackageKind::XcLensDat => (
                    "Fujifilm XC Lens Firmware (XC*.DAT, unpinned lens)",
                    Some(TargetKind::InterchangeableLens),
                ),
                FujifilmPackageKind::GfLensDat => (
                    "Fujifilm GF Lens Firmware (GF*.DAT, unpinned lens)",
                    Some(TargetKind::InterchangeableLens),
                ),
                FujifilmPackageKind::GenericDat => {
                    ("Fujifilm Firmware Package (.DAT, unpinned target)", None)
                }
            };
            (
                None,
                None,
                label.to_owned(),
                kind,
                package_kind.mount_label(),
            )
        }
    };

    Ok(MultiCameraInspection {
        vendor: VendorId::Fujifilm,
        target_id,
        target_slug,
        display_name,
        target_kind,
        file_name: input.outer_file_name.map(str::to_owned),
        archive_sha256: input.archive_sha256,
        archive_entry_name: input.archive_entry_name,
        format_classification: package_kind.as_str().to_owned(),
        analysis_provenance:
            "read_only_byte_level_only (size, alignment, sha256, printable_ascii_preview, 4096B_shannon_entropy; zero proprietary header offsets assumed)"
                .to_owned(),
        status: InspectionStatus::ReadOnlyStructuralInspection,
        structure,
        safety,
        detail: VendorInspectionDetail::FujifilmX(FujifilmPackageSummary {
            package_kind,
            detected_extension: ".dat".to_owned(),
            mount: mount.to_owned(),
            header_offsets_assumed: false,
            sd_root_warning:
                "Read-only inspection only: never copy FPUPDATE.DAT or XF*/GF*/XC*.DAT to an SD card root during simulation or tethered testing."
                    .to_owned(),
        }),
    })
}
