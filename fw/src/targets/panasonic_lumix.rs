//! Isolated Panasonic Lumix target-family read-only firmware inspector
//! (`panasonic-gm1` DMC-GM1, `panasonic-gm5` DMC-GM5, and `panasonic-h-fs12032`
//! Lumix G Vario 12-32mm f/3.5-5.6 ASPH. MEGA O.I.S.).
//!
//! All Panasonic targets operate under [`SupportTier::ContainerInspectReadOnly`]
//! and [`PANASONIC_FLASH_SAFETY_POLICY`]:
//! - Zero writes to body flash, lens MCU flash, or factory EEPROM calibration.
//! - Body `*.bin` and lens `*.lin` packages are strictly blocked from SD-root
//!   staging; trial-pack staging fails closed with
//!   [`InstallerError::UnsupportedForTarget`].
//! - Only byte-exact, format-agnostic properties (file size, alignment, SHA-256,
//!   extension/package classification, leading bytes, printable ASCII header
//!   preview, and fixed-window Shannon entropy sections) are reported. No
//!   unverified proprietary Panasonic header offsets or encryption fields are
//!   guessed.

use super::{
    compute_structural_summary, InspectionPayload, InspectionStatus, MultiCameraInspection,
    SafetyTierSummary, VendorInspectionDetail,
};
use crate::catalog::{
    CameraTargetDescriptor, CameraTargetId, CapabilitySet, SupportTier, TargetKind, VendorId,
    PANASONIC_FLASH_SAFETY_POLICY,
};
use crate::error::InstallerError;
use serde::{Deserialize, Serialize};

/// Filename/extension-level package classification for Panasonic Lumix updates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PanasonicPackageKind {
    /// Body firmware update container (`*.bin`, case-insensitive).
    BodyFirmwareBin,
    /// Micro Four Thirds interchangeable-lens firmware update container (`*.lin`, case-insensitive).
    LensFirmwareLin,
}

impl PanasonicPackageKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BodyFirmwareBin => "panasonic_lumix_body_bin",
            Self::LensFirmwareLin => "panasonic_lumix_lens_lin",
        }
    }

    pub const fn expects_lens_target(self) -> bool {
        matches!(self, Self::LensFirmwareLin)
    }

    pub fn from_filename(name: &str) -> Option<Self> {
        let lower = name.to_ascii_lowercase();
        if lower.ends_with(".lin") {
            Some(Self::LensFirmwareLin)
        } else if lower.ends_with(".bin") {
            Some(Self::BodyFirmwareBin)
        } else {
            None
        }
    }
}

/// Read-only Panasonic Lumix inspection metadata (strictly byte-verified;
/// zero unverified proprietary offset assumptions).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PanasonicPackageSummary {
    pub package_kind: PanasonicPackageKind,
    pub detected_extension: String,
    pub mount: String,
    pub header_offsets_assumed: bool,
    pub sd_root_warning: String,
}

/// Infers a specific Panasonic Lumix [`CameraTargetId`] from a clean filename
/// when the stem unambiguously names a registered body or lens.
pub fn infer_panasonic_target_from_filename(name: &str) -> Option<CameraTargetId> {
    let kind = PanasonicPackageKind::from_filename(name)?;
    let stem = strip_extension_lower(name);
    match kind {
        PanasonicPackageKind::LensFirmwareLin => {
            if stem.contains("12032") || stem.contains("12-32") || stem.contains("12_32") {
                Some(CameraTargetId::PanasonicHFs12032)
            } else {
                None
            }
        }
        PanasonicPackageKind::BodyFirmwareBin => {
            let has_gm1 = contains_model_token(&stem, "gm1");
            let has_gm5 = contains_model_token(&stem, "gm5");
            match (has_gm1, has_gm5) {
                (true, false) => Some(CameraTargetId::PanasonicGm1),
                (false, true) => Some(CameraTargetId::PanasonicGm5),
                _ => None,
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
        effective_name.and_then(PanasonicPackageKind::from_filename),
        target_hint,
    ) {
        (Some(kind), Some(target)) => {
            if kind.expects_lens_target() != target.kind.is_lens() {
                let expected_ext = if target.kind.is_lens() {
                    ".lin lens package"
                } else {
                    ".bin body package"
                };
                return Err(InstallerError::TargetMismatch {
                    target: target.id,
                    reason: format!(
                        "expected Panasonic {expected_ext} for `{}`, got `{}`",
                        target.slug,
                        effective_name.unwrap_or("<unnamed>")
                    ),
                });
            }
            kind
        }
        (Some(kind), None) => kind,
        (None, Some(target)) => {
            if let Some(name) = effective_name {
                if let Some(ext) = file_extension_lower(name) {
                    return Err(InstallerError::TargetMismatch {
                        target: target.id,
                        reason: format!(
                            "unsupported file extension `{ext}` for `{}` (expected {})",
                            target.slug,
                            target.firmware_extensions.join(" or ")
                        ),
                    });
                }
            }
            if target.kind.is_lens() {
                PanasonicPackageKind::LensFirmwareLin
            } else {
                PanasonicPackageKind::BodyFirmwareBin
            }
        }
        (None, None) => {
            return Err(InstallerError::UnknownTarget(
                "Panasonic Lumix inspection requires a `.bin` body file, `.lin` lens file, or explicit `--target`"
                    .to_owned(),
            ));
        }
    };

    let resolved_target = target_hint.or_else(|| {
        effective_name
            .and_then(infer_panasonic_target_from_filename)
            .map(CameraTargetId::descriptor)
    });

    let detected_extension = effective_name
        .and_then(file_extension_lower)
        .unwrap_or_else(|| match package_kind {
            PanasonicPackageKind::BodyFirmwareBin => ".bin".to_owned(),
            PanasonicPackageKind::LensFirmwareLin => ".lin".to_owned(),
        });

    let structure = compute_structural_summary(input.bytes);
    let policy = resolved_target
        .map(|t| &t.safety_policy)
        .unwrap_or(&PANASONIC_FLASH_SAFETY_POLICY);
    let support_tier = resolved_target
        .map(|t| t.support_tier)
        .unwrap_or(SupportTier::ContainerInspectReadOnly);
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

    let (target_id, target_slug, display_name, target_kind) = match resolved_target {
        Some(t) => (
            Some(t.id),
            Some(t.slug.to_owned()),
            t.display_name.to_owned(),
            Some(t.kind),
        ),
        None => match package_kind {
            PanasonicPackageKind::BodyFirmwareBin => (
                None,
                None,
                "Panasonic Lumix Body Firmware (.bin, unpinned model)".to_owned(),
                Some(TargetKind::InterchangeableBody),
            ),
            PanasonicPackageKind::LensFirmwareLin => (
                None,
                None,
                "Panasonic Lumix MFT Lens Firmware (.lin, unpinned lens)".to_owned(),
                Some(TargetKind::InterchangeableLens),
            ),
        },
    };

    let sd_root_warning = match package_kind {
        PanasonicPackageKind::BodyFirmwareBin => {
            "Read-only inspection only: never copy Panasonic *.bin body firmware to an SD card root during research or tethered testing."
        }
        PanasonicPackageKind::LensFirmwareLin => {
            "Read-only inspection only: never copy Panasonic *.lin lens firmware to an SD card root during research or tethered testing."
        }
    }
    .to_owned();

    Ok(MultiCameraInspection {
        vendor: VendorId::Panasonic,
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
        detail: VendorInspectionDetail::PanasonicLumix(PanasonicPackageSummary {
            package_kind,
            detected_extension,
            mount: "Micro Four Thirds".to_owned(),
            header_offsets_assumed: false,
            sd_root_warning,
        }),
    })
}

fn file_extension_lower(name: &str) -> Option<String> {
    let (_, ext) = name.rsplit_once('.')?;
    if ext.is_empty() {
        None
    } else {
        Some(format!(".{}", ext.to_ascii_lowercase()))
    }
}

fn strip_extension_lower(name: &str) -> String {
    match name.rsplit_once('.') {
        Some((stem, _)) => stem.to_ascii_lowercase(),
        None => name.to_ascii_lowercase(),
    }
}

fn contains_model_token(stem: &str, token: &str) -> bool {
    let sb = stem.as_bytes();
    let tb = token.as_bytes();
    if tb.is_empty() || sb.len() < tb.len() {
        return false;
    }
    for start in 0..=sb.len() - tb.len() {
        if &sb[start..start + tb.len()] == tb {
            let prev_ok = start == 0
                || !sb[start - 1].is_ascii_alphabetic()
                || (start >= 3 && &sb[start - 3..start] == b"dmc");
            let next_digit = start + tb.len() < sb.len() && sb[start + tb.len()].is_ascii_digit();
            if prev_ok && !next_digit {
                return true;
            }
        }
    }
    false
}
