//! Isolated Panasonic Lumix target-family read-only firmware inspector
//! (`panasonic-gm1` DMC-GM1, `panasonic-gm5` DMC-GM5, and `panasonic-h-fs12032`
//! Lumix G Vario 12-32mm f/3.5-5.6 ASPH. MEGA O.I.S.).
//!
//! All Panasonic targets operate under [`SupportTier::ContainerInspectReadOnly`]
//! and [`PANASONIC_FLASH_SAFETY_POLICY`]:
//! - Zero writes to body flash, lens MCU flash, or factory EEPROM calibration.
//! - Zero decryption keys, zero decryption routines, and zero signing keys are
//!   embedded anywhere in this module.
//! - Body `*.bin` and lens `*.lin` packages are strictly blocked from SD-root
//!   staging; trial-pack staging and flash operations fail closed with
//!   [`InstallerError::UnsupportedForTarget`].
//! - Two byte-verified public container formats are parsed and validated
//!   strictly in read-only mode (failing closed on truncation, size mismatch,
//!   malformed headers/trailers, out-of-bounds/overlapping sections, or
//!   checksum tamper):
//!   1. **Body `.bin` (`UPD\0` + `panasonic\0`):** 512-byte (`0x200`) outer
//!      header, IEEE 802.3 CRC-32 over `body_offset..body_offset + body_size`,
//!      inner `panasonic\0` auth header, 64-byte ECDSA NIST P-256 signature
//!      presence reporting (not cryptographically verified; no keys embedded),
//!      72-byte signed inner header mirror check, `hashMode`/`encMode`, and
//!      92-byte (`0x5C`) section directory entries.
//!   2. **MFT lens `.lin` (`PL`):** 32-byte (`0x20`) header, plaintext payload,
//!      and 32-byte (`0x20`) trailer (28-byte exact mirror of header
//!      `0x00..0x1b` + 4-byte LE negated 32-bit word sum such that
//!      `sum_all_u32_le == 0` mod `2^32`), reporting BCD device ID (e.g.
//!      `0x1020` = `H-FS12032` 12-32mm), load address, payload size, and BCD
//!      version.
//! - Payloads carrying neither `UPD\0`/`panasonic\0` nor `PL` framing stay on
//!   format-agnostic [`InspectionStatus::ReadOnlyStructuralInspection`] (size,
//!   alignment, SHA-256, printable ASCII preview, 4,096-byte Shannon entropy)
//!   with zero unverified header offsets assumed and never claim checksum
//!   verification. Callers requiring strict container parsing can invoke
//!   [`parse_upd_body_container`] or [`parse_pl_lens_container`] directly.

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
use sha2::{Digest, Sha256};

/// Outer 4-byte magic for Panasonic Lumix `UPD\0` body firmware containers.
pub const UPD_OUTER_MAGIC: &[u8; 4] = b"UPD\0";
/// Inner NUL-terminated vendor auth magic at `body_offset` (`0x200`).
pub const UPD_INNER_MAGIC: &[u8; 10] = b"panasonic\0";
/// Byte-verified outer header length (`0x200` = 512 bytes) of `UPD\0` containers.
pub const UPD_OUTER_HEADER_LEN: usize = 0x200;
/// Offset of the 64-byte ECDSA NIST P-256 `(r_le, s_le)` signature within the inner body.
pub const UPD_INNER_SIG_OFFSET: usize = 0x20;
/// Length of the ECDSA NIST P-256 `(r_le, s_le)` signature slot (bytes).
pub const UPD_INNER_SIG_LEN: usize = 0x40;
/// Offset of the 72-byte signed inner `UPD\0` header mirror within the inner body (`0x2a0` at `body_offset=0x200`).
pub const UPD_INNER_MIRROR_OFFSET: usize = 0xA0;
/// Offset of the `u32` LE section count within the inner body (`0x2e8` at `body_offset=0x200`).
pub const UPD_INNER_SECTION_COUNT_OFFSET: usize = 0xE8;
/// Offset of the first 92-byte section directory entry within the inner body (`0x2ec` at `body_offset=0x200`).
pub const UPD_INNER_DIRECTORY_OFFSET: usize = 0xEC;
/// Size of each `UPD\0` section directory entry (`0x5c` = 92 bytes).
pub const UPD_SECTION_ENTRY_LEN: usize = 0x5C;
/// Upper sanity bound on `UPD\0` section count (official GM1/GMC/GX7 use 6, GM5 uses 8).
pub const UPD_MAX_SECTIONS: usize = 64;

/// 2-byte magic for Panasonic Micro Four Thirds `PL` lens `.lin` containers.
pub const PL_MAGIC: &[u8; 2] = b"PL";
/// Fixed 32-byte header length of a `PL` lens `.lin` container.
pub const PL_HEADER_LEN: usize = 0x20;
/// Fixed 32-byte trailer length of a `PL` lens `.lin` container.
pub const PL_TRAILER_LEN: usize = 0x20;
/// Number of leading header bytes (`0x00..0x1b`) mirrored verbatim at the start of the trailer.
pub const PL_TRAILER_MIRROR_LEN: usize = 0x1C;
/// Minimum total byte length of a `PL` lens `.lin` container (header + trailer).
pub const PL_MIN_LEN: usize = PL_HEADER_LEN + PL_TRAILER_LEN;
/// Byte-verified BCD lens device ID for `H-FS12032` (`ES1020`, 12-32mm f/3.5-5.6).
pub const PL_DEVICE_ID_H_FS12032: u16 = 0x1020;
/// Byte-verified BCD lens device ID for `H-FS35100` (`ES1023`, 35-100mm f/4.0-5.6).
pub const PL_DEVICE_ID_H_FS35100: u16 = 0x1023;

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

/// Typed `encMode` field (`0x034`) reported from a Panasonic `UPD\0` header.
///
/// Informational only: no decryption keys or cipher routines are included.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PanasonicEncryptionMode {
    Plaintext,
    Mt19937Xor,
    Aes128Cbc10Round,
    Aes128Cbc5Round,
    Unknown(u32),
}

impl PanasonicEncryptionMode {
    pub const fn from_raw(raw: u32) -> Self {
        match raw {
            0 => Self::Plaintext,
            1 => Self::Mt19937Xor,
            2 => Self::Aes128Cbc10Round,
            3 => Self::Aes128Cbc5Round,
            other => Self::Unknown(other),
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Plaintext => "plaintext (mode 0)",
            Self::Mt19937Xor => "MT19937 PRNG XOR (mode 1; not decoded)",
            Self::Aes128Cbc10Round => "10-round AES-128-CBC (mode 2; no keys embedded)",
            Self::Aes128Cbc5Round => "5-round AES-128-CBC (mode 3; no keys embedded)",
            Self::Unknown(_) => "unknown encryption mode (not decoded)",
        }
    }

    const fn requires_16b_section_alignment(self) -> bool {
        matches!(self, Self::Aes128Cbc10Round | Self::Aes128Cbc5Round)
    }
}

/// Typed `hashMode` field (`0x02c`) reported from a Panasonic `UPD\0` header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PanasonicHashMode {
    Sha256EcdsaP256,
    Unknown(u32),
}

impl PanasonicHashMode {
    pub const fn from_raw(raw: u32) -> Self {
        match raw {
            3 => Self::Sha256EcdsaP256,
            other => Self::Unknown(other),
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Sha256EcdsaP256 => "SHA-256 + per-model ECDSA NIST P-256 (mode 3)",
            Self::Unknown(_) => "unknown hash/auth mode",
        }
    }
}

/// Honest digital-signature status (never claims cryptographic verification
/// because no vendor keys are embedded).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PanasonicSignatureStatus {
    /// Non-zero 64-byte `(r_le, s_le)` ECDSA NIST P-256 signature slot present
    /// in a `hashMode=3` `UPD\0` container; signature is not cryptographically
    /// verified here (no keys embedded).
    EcdsaP256PresentUnverified,
    /// `hashMode=3` container whose 64-byte signature slot has an all-zero `r` or `s`.
    EcdsaP256MissingOrZero,
    /// Non-zero signature slot present under an unrecognized `hashMode`.
    UnknownModePresentUnverified,
    /// All-zero signature slot under an unrecognized `hashMode`.
    AbsentOrZero,
    /// Unencrypted, unsigned `PL` lens container (word-sum integrity only).
    UnsignedPlaintext,
}

/// Read-only integrity verification outcome for a Panasonic Lumix payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PanasonicIntegrityStatus {
    /// `UPD\0` + `panasonic\0` header/directory valid and outer IEEE 802.3 CRC-32 verified.
    Crc32VerifiedReadOnly,
    /// `PL` 32-B header + 32-B mirrored trailer valid and `sum_all_u32_le == 0` verified.
    WordSumVerifiedReadOnly,
    /// Neither `UPD\0` nor `PL` magic matched; only format-agnostic byte/entropy metrics computed.
    StructuralOnlyUnrecognizedMagic,
}

/// One parsed 92-byte (`0x5C`) section entry inside a `UPD\0` body directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PanasonicUpdSection {
    pub index: usize,
    pub name: String,
    pub rel_offset: u32,
    pub file_offset: usize,
    pub size_bytes: u32,
    pub flash_offset_hex: String,
    pub flags: u32,
    /// Plaintext SHA-256 declared in the directory entry (not verified against
    /// decrypted bytes because no decryption keys are embedded).
    pub declared_plaintext_sha256: String,
    pub iv_present: bool,
    pub tail_pad_zero: bool,
}

/// Byte-verified read-only report for a Panasonic Lumix `UPD\0` + `panasonic\0`
/// body firmware `.bin` container (zero decryption keys embedded).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PanasonicUpdBodyReport {
    pub outer_header_size: u32,
    pub format_version: u32,
    pub model_id: String,
    pub known_model_label: Option<String>,
    pub version_bcd_primary_hex: String,
    pub version_bcd_secondary_hex: String,
    pub version_display: String,
    pub flags_hex: String,
    pub build_timestamp_bcd_hex: String,
    pub build_timestamp_display: Option<String>,
    pub hash_mode_raw: u32,
    pub hash_mode: PanasonicHashMode,
    pub hash_mode_label: String,
    pub enc_mode_raw: u32,
    pub enc_mode: PanasonicEncryptionMode,
    pub enc_mode_label: String,
    pub body_offset: u32,
    pub body_size_bytes: u32,
    pub outer_crc32_hex: String,
    pub outer_crc32_verified: bool,
    pub inner_vendor_magic: String,
    pub signature_status: PanasonicSignatureStatus,
    pub inner_header_mirror_present: bool,
    pub inner_header_mirror_matches: bool,
    pub signed_extent_offset: usize,
    pub signed_extent_len: usize,
    pub signed_extent_sha256: String,
    pub section_count: usize,
    pub sections: Vec<PanasonicUpdSection>,
    pub safety_status: String,
}

/// Byte-verified read-only report for a Panasonic MFT `PL` lens `.lin` container.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PanasonicPlLensReport {
    pub device_id_bcd: u16,
    pub device_id_hex: String,
    pub known_lens_name: Option<String>,
    pub format_flags_hex: String,
    pub load_address: u32,
    pub load_address_hex: String,
    pub payload_size_bytes: u32,
    pub implied_flash_top: u32,
    pub implied_flash_top_hex: String,
    pub version_bcd: u16,
    pub version_bcd_hex: String,
    pub version_display: String,
    pub header_reserved_zero: bool,
    pub trailer_mirrors_header_28b: bool,
    pub trailer_checksum_le_hex: String,
    pub sum_all_u32_le_zero: bool,
    pub payload_sha256: String,
    pub payload_end_sentinel_present: bool,
    pub encrypted: bool,
    pub signature_status: PanasonicSignatureStatus,
    pub safety_status: String,
}

/// Parsed byte-verified Panasonic container metadata attached to
/// [`PanasonicPackageSummary`] when `UPD\0` or `PL` framing is present.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "container_kind", rename_all = "snake_case")]
pub enum PanasonicContainerReport {
    UpdBody(Box<PanasonicUpdBodyReport>),
    PlLens(Box<PanasonicPlLensReport>),
}

/// Read-only Panasonic Lumix inspection metadata (strictly byte-verified;
/// zero unverified proprietary offset assumptions and zero embedded keys).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PanasonicPackageSummary {
    pub package_kind: PanasonicPackageKind,
    pub detected_extension: String,
    pub mount: String,
    pub header_offsets_assumed: bool,
    pub integrity_status: PanasonicIntegrityStatus,
    pub container: Option<PanasonicContainerReport>,
    pub sd_root_warning: String,
}

/// Detects a Panasonic package kind from unambiguous container magic alone
/// (used when no filename hint or `--target` is provided).
pub fn detect_package_kind_from_bytes(bytes: &[u8]) -> Option<PanasonicPackageKind> {
    if looks_like_upd_body(bytes) {
        Some(PanasonicPackageKind::BodyFirmwareBin)
    } else if looks_like_pl_lens_unhinted(bytes) {
        Some(PanasonicPackageKind::LensFirmwareLin)
    } else {
        None
    }
}

/// Infers a conservative registered Panasonic target for fail-closed capability
/// gating when an unnamed or renamed buffer carries `UPD\0` or `PL` framing.
pub(crate) fn infer_panasonic_gate_target_from_bytes(bytes: &[u8]) -> Option<CameraTargetId> {
    if looks_like_upd_body(bytes) {
        if let Some(raw_model) = bytes.get(0x0C..0x1C) {
            if let Ok(model) = parse_nul_padded_ascii(raw_model, "model ID") {
                if let Some(id) = target_for_upd_model_id(&model) {
                    return Some(id);
                }
            }
        }
        return Some(CameraTargetId::PanasonicGm1);
    }
    if looks_like_pl_lens_unhinted(bytes) {
        return Some(CameraTargetId::PanasonicHFs12032);
    }
    None
}

/// Infers a specific Panasonic Lumix [`CameraTargetId`] from a clean filename
/// when the stem unambiguously names a registered body or lens.
pub fn infer_panasonic_target_from_filename(name: &str) -> Option<CameraTargetId> {
    let kind = PanasonicPackageKind::from_filename(name)?;
    let stem = strip_extension_lower(name);
    match kind {
        PanasonicPackageKind::LensFirmwareLin => {
            if stem.contains("12032")
                || stem.contains("12-32")
                || stem.contains("12_32")
                || stem.starts_with("es1020")
            {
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

/// Strictly parses and validates a Panasonic Lumix `UPD\0` + `panasonic\0`
/// body firmware `.bin` container in read-only mode.
///
/// Validates outer header bounds, exact `body_offset + body_size == len`,
/// IEEE 802.3 CRC-32 over the inner body, inner `panasonic\0` magic, BCD
/// version nibbles, and every 92-byte section directory entry (bounds,
/// non-overlap, and 16-byte alignment for AES-128-CBC modes). Performs zero
/// decryption and embeds zero keys.
pub fn parse_upd_body_container(bytes: &[u8]) -> Result<PanasonicUpdBodyReport, InstallerError> {
    if bytes.len() < UPD_OUTER_HEADER_LEN {
        return Err(InstallerError::Truncated {
            expected: UPD_OUTER_HEADER_LEN,
            actual: bytes.len(),
        });
    }
    if &bytes[..4] != UPD_OUTER_MAGIC {
        return Err(InstallerError::HeaderInvalid(
            "Panasonic UPD body container missing `UPD\\0` outer magic at 0x000".to_owned(),
        ));
    }

    let outer_header_size = read_u32_le(bytes, 0x04);
    let format_version = read_u32_le(bytes, 0x08);
    if outer_header_size as usize != UPD_OUTER_HEADER_LEN {
        return Err(InstallerError::HeaderInvalid(format!(
            "Panasonic UPD outer header size 0x{outer_header_size:x} != expected 0x{UPD_OUTER_HEADER_LEN:x}"
        )));
    }

    let model_id = parse_nul_padded_ascii(&bytes[0x0C..0x1C], "Panasonic UPD model ID")?;
    let ver_a = read_u16_le(bytes, 0x1C);
    let ver_b = read_u16_le(bytes, 0x1E);
    let version_display = format_upd_version_bcd(ver_a)?;
    let _ = format_upd_version_bcd(ver_b)?;

    let flags = read_u32_le(bytes, 0x20);
    let ts_bcd = read_u32_le(bytes, 0x24);
    let build_timestamp_display = format_upd_timestamp_bcd(&bytes[0x24..0x28]);
    let hash_mode_raw = read_u32_le(bytes, 0x2C);
    let enc_mode_raw = read_u32_le(bytes, 0x34);
    let hash_mode = PanasonicHashMode::from_raw(hash_mode_raw);
    let enc_mode = PanasonicEncryptionMode::from_raw(enc_mode_raw);

    let body_offset = read_u32_le(bytes, 0x38);
    let body_size_bytes = read_u32_le(bytes, 0x3C);
    if body_offset < outer_header_size {
        return Err(InstallerError::HeaderInvalid(format!(
            "Panasonic UPD body_offset 0x{body_offset:x} overlaps outer header (0x{outer_header_size:x})"
        )));
    }
    let body_off = usize::try_from(body_offset).map_err(|_| {
        InstallerError::HeaderInvalid("Panasonic UPD body_offset overflows usize".to_owned())
    })?;
    let body_len = usize::try_from(body_size_bytes).map_err(|_| {
        InstallerError::HeaderInvalid("Panasonic UPD body_size overflows usize".to_owned())
    })?;
    let expected_total = body_off.checked_add(body_len).ok_or_else(|| {
        InstallerError::HeaderInvalid(
            "Panasonic UPD body_offset + body_size overflows usize".to_owned(),
        )
    })?;
    if bytes.len() < expected_total {
        return Err(InstallerError::Truncated {
            expected: expected_total,
            actual: bytes.len(),
        });
    }
    if bytes.len() > expected_total {
        return Err(InstallerError::SizeMismatch {
            component: "Panasonic UPD body container",
            expected: expected_total,
            actual: bytes.len(),
        });
    }

    let expected_crc32 = read_u32_le(bytes, 0x40);
    let body = &bytes[body_off..expected_total];
    let actual_crc32 = crc32fast::hash(body);
    if actual_crc32 != expected_crc32 {
        return Err(InstallerError::PartSum32Mismatch {
            component: "Panasonic UPD body IEEE CRC-32".to_owned(),
            expected: expected_crc32,
            actual: actual_crc32,
        });
    }

    if body.len() < UPD_INNER_DIRECTORY_OFFSET {
        return Err(InstallerError::Truncated {
            expected: body_off.saturating_add(UPD_INNER_DIRECTORY_OFFSET),
            actual: bytes.len(),
        });
    }
    if !body.starts_with(UPD_INNER_MAGIC) {
        return Err(InstallerError::HeaderInvalid(format!(
            "Panasonic UPD inner header missing `panasonic\\0` magic at 0x{body_off:x}"
        )));
    }

    let sig = &body[UPD_INNER_SIG_OFFSET..UPD_INNER_SIG_OFFSET + UPD_INNER_SIG_LEN];
    let sig_nonzero = sig[..32].iter().any(|&b| b != 0) && sig[32..].iter().any(|&b| b != 0);
    let signature_status = match (hash_mode, sig_nonzero) {
        (PanasonicHashMode::Sha256EcdsaP256, true) => {
            PanasonicSignatureStatus::EcdsaP256PresentUnverified
        }
        (PanasonicHashMode::Sha256EcdsaP256, false) => {
            PanasonicSignatureStatus::EcdsaP256MissingOrZero
        }
        (PanasonicHashMode::Unknown(_), true) => {
            PanasonicSignatureStatus::UnknownModePresentUnverified
        }
        (PanasonicHashMode::Unknown(_), false) => PanasonicSignatureStatus::AbsentOrZero,
    };

    let mirror = &body[UPD_INNER_MIRROR_OFFSET..UPD_INNER_SECTION_COUNT_OFFSET];
    let inner_header_mirror_present = &mirror[..4] == UPD_OUTER_MAGIC;
    let inner_header_mirror_matches = inner_header_mirror_present
        && mirror[..0x40] == bytes[..0x40]
        && mirror[0x40..0x44] == [0, 0, 0, 0];

    let nsec_raw = read_u32_le(body, UPD_INNER_SECTION_COUNT_OFFSET);
    let section_count = usize::try_from(nsec_raw).map_err(|_| {
        InstallerError::PartitionInvalid("Panasonic UPD section count overflows usize".to_owned())
    })?;
    if section_count > UPD_MAX_SECTIONS {
        return Err(InstallerError::PartitionInvalid(format!(
            "Panasonic UPD section count {section_count} exceeds limit {UPD_MAX_SECTIONS}"
        )));
    }
    let dir_bytes = section_count
        .checked_mul(UPD_SECTION_ENTRY_LEN)
        .ok_or_else(|| {
            InstallerError::PartitionInvalid(
                "Panasonic UPD directory length overflows usize".to_owned(),
            )
        })?;
    let dir_end = UPD_INNER_DIRECTORY_OFFSET
        .checked_add(dir_bytes)
        .ok_or_else(|| {
            InstallerError::PartitionInvalid(
                "Panasonic UPD directory end overflows usize".to_owned(),
            )
        })?;
    if dir_end > body.len() {
        return Err(InstallerError::Truncated {
            expected: body_off.saturating_add(dir_end),
            actual: bytes.len(),
        });
    }

    let signed_extent = &body[UPD_INNER_MIRROR_OFFSET..dir_end];
    let signed_extent_sha256 = sha256_hex(signed_extent);

    let mut sections = Vec::with_capacity(section_count);
    let mut spans: Vec<(usize, usize, usize)> = Vec::with_capacity(section_count);
    for index in 0..section_count {
        let entry_off = UPD_INNER_DIRECTORY_OFFSET + index * UPD_SECTION_ENTRY_LEN;
        let entry = &body[entry_off..entry_off + UPD_SECTION_ENTRY_LEN];
        let name = parse_nul_padded_ascii(&entry[..0x0C], "Panasonic UPD section name")
            .map_err(|e| InstallerError::PartitionInvalid(format!("section {index}: {e}")))?;
        let rel_offset = read_u32_le(entry, 0x0C);
        let size_bytes = read_u32_le(entry, 0x10);
        let flash_offset = read_u32_le(entry, 0x14);
        let sec_flags = read_u32_le(entry, 0x18);
        let declared_plaintext_sha256 = hex::encode(&entry[0x1C..0x3C]);
        let iv_present = entry[0x3C..0x4C].iter().any(|&b| b != 0);
        let tail_pad_zero = entry[0x4C..0x5C].iter().all(|&b| b == 0);

        if matches!(hash_mode, PanasonicHashMode::Sha256EcdsaP256) && !tail_pad_zero {
            return Err(InstallerError::PartitionInvalid(format!(
                "Panasonic UPD section {index} (`{name}`) has non-zero 16-byte tail padding"
            )));
        }

        let rel_usize = usize::try_from(rel_offset).map_err(|_| {
            InstallerError::PartitionInvalid(format!(
                "Panasonic UPD section {index} (`{name}`) offset overflows usize"
            ))
        })?;
        let size_usize = usize::try_from(size_bytes).map_err(|_| {
            InstallerError::PartitionInvalid(format!(
                "Panasonic UPD section {index} (`{name}`) size overflows usize"
            ))
        })?;
        if rel_usize < dir_end {
            return Err(InstallerError::PartitionInvalid(format!(
                "Panasonic UPD section {index} (`{name}`) rel_offset 0x{rel_offset:x} overlaps inner header/directory (ends 0x{dir_end:x})"
            )));
        }
        let sec_end = rel_usize.checked_add(size_usize).ok_or_else(|| {
            InstallerError::PartitionInvalid(format!(
                "Panasonic UPD section {index} (`{name}`) span overflows usize"
            ))
        })?;
        if sec_end > body.len() {
            return Err(InstallerError::PartitionInvalid(format!(
                "Panasonic UPD section {index} (`{name}`) end 0x{sec_end:x} exceeds body size 0x{:x}",
                body.len()
            )));
        }
        if enc_mode.requires_16b_section_alignment() && !size_usize.is_multiple_of(16) {
            return Err(InstallerError::PartitionInvalid(format!(
                "Panasonic UPD section {index} (`{name}`) size {size_bytes} is not 16-byte aligned for encMode={enc_mode_raw}"
            )));
        }
        if size_usize > 0 {
            spans.push((rel_usize, sec_end, index));
        }

        sections.push(PanasonicUpdSection {
            index,
            name,
            rel_offset,
            file_offset: body_off + rel_usize,
            size_bytes,
            flash_offset_hex: format!("0x{flash_offset:08x}"),
            flags: sec_flags,
            declared_plaintext_sha256,
            iv_present,
            tail_pad_zero,
        });
    }

    spans.sort_unstable_by_key(|&(start, end, _)| (start, end));
    for pair in spans.windows(2) {
        let (a_start, a_end, a_idx) = pair[0];
        let (b_start, b_end, b_idx) = pair[1];
        if b_start < a_end {
            return Err(InstallerError::PartitionInvalid(format!(
                "Panasonic UPD sections {a_idx} [0x{a_start:x}..0x{a_end:x}) and {b_idx} [0x{b_start:x}..0x{b_end:x}) overlap"
            )));
        }
    }

    let safety_status = match signature_status {
        PanasonicSignatureStatus::EcdsaP256PresentUnverified => {
            "ECDSA NIST P-256 signed container (ContainerInspectReadOnly): outer IEEE CRC-32 verified; signature and encrypted payloads are not verified/decrypted (zero keys embedded); flash and SD trial staging blocked."
        }
        PanasonicSignatureStatus::EcdsaP256MissingOrZero => {
            "hashMode=3 container with zeroed ECDSA signature slot (ContainerInspectReadOnly): outer IEEE CRC-32 verified only; flash and SD trial staging blocked."
        }
        _ => {
            "ContainerInspectReadOnly: outer IEEE CRC-32 verified only; zero keys embedded; flash and SD trial staging blocked."
        }
    }
    .to_owned();

    Ok(PanasonicUpdBodyReport {
        outer_header_size,
        format_version,
        known_model_label: known_upd_model_label(&model_id).map(str::to_owned),
        model_id,
        version_bcd_primary_hex: format!("0x{ver_a:04x}"),
        version_bcd_secondary_hex: format!("0x{ver_b:04x}"),
        version_display,
        flags_hex: format!("0x{flags:08x}"),
        build_timestamp_bcd_hex: format!("0x{ts_bcd:08x}"),
        build_timestamp_display,
        hash_mode_raw,
        hash_mode,
        hash_mode_label: hash_mode.label().to_owned(),
        enc_mode_raw,
        enc_mode,
        enc_mode_label: enc_mode.label().to_owned(),
        body_offset,
        body_size_bytes,
        outer_crc32_hex: format!("0x{expected_crc32:08x}"),
        outer_crc32_verified: true,
        inner_vendor_magic: "panasonic".to_owned(),
        signature_status,
        inner_header_mirror_present,
        inner_header_mirror_matches,
        signed_extent_offset: body_off + UPD_INNER_MIRROR_OFFSET,
        signed_extent_len: signed_extent.len(),
        signed_extent_sha256,
        section_count,
        sections,
        safety_status,
    })
}

/// Strictly parses and validates a Panasonic Micro Four Thirds `PL` lens `.lin`
/// container (32-byte header + payload + 32-byte trailer) in read-only mode.
///
/// Validates `PL` magic, exact `payload_size + 0x40 == len`, 4-byte alignment,
/// whole-file 32-bit LE negated word-sum (`sum_all_u32_le == 0` mod `2^32`),
/// zeroed 14-byte reserved header tail (`0x12..0x1f`), exact 28-byte trailer
/// mirror of header `0x00..0x1b`, non-overflowing `load_address + payload_size`,
/// and BCD version nibbles.
pub fn parse_pl_lens_container(bytes: &[u8]) -> Result<PanasonicPlLensReport, InstallerError> {
    if bytes.len() < PL_MIN_LEN {
        return Err(InstallerError::Truncated {
            expected: PL_MIN_LEN,
            actual: bytes.len(),
        });
    }
    if &bytes[..2] != PL_MAGIC {
        return Err(InstallerError::HeaderInvalid(
            "Panasonic PL lens container missing `PL` magic at 0x00".to_owned(),
        ));
    }

    let hdr = &bytes[..PL_HEADER_LEN];
    let trl = &bytes[bytes.len() - PL_TRAILER_LEN..];

    let device_id_bcd = read_u16_le(hdr, 0x02);
    let format_flags = read_u32_le(hdr, 0x04);
    let load_address = read_u32_le(hdr, 0x08);
    let payload_size_bytes = read_u32_le(hdr, 0x0C);
    let version_bcd = read_u16_le(hdr, 0x10);

    let payload_len = usize::try_from(payload_size_bytes).map_err(|_| {
        InstallerError::HeaderInvalid("Panasonic PL lens payload_size overflows usize".to_owned())
    })?;
    let expected_total = payload_len.checked_add(PL_MIN_LEN).ok_or_else(|| {
        InstallerError::HeaderInvalid(
            "Panasonic PL lens payload_size + 0x40 overflows usize".to_owned(),
        )
    })?;
    if bytes.len() < expected_total {
        return Err(InstallerError::Truncated {
            expected: expected_total,
            actual: bytes.len(),
        });
    }
    if bytes.len() > expected_total {
        return Err(InstallerError::SizeMismatch {
            component: "Panasonic PL lens container",
            expected: expected_total,
            actual: bytes.len(),
        });
    }
    if !bytes.len().is_multiple_of(4) {
        return Err(InstallerError::HeaderInvalid(format!(
            "Panasonic PL lens container length {} is not 4-byte aligned",
            bytes.len()
        )));
    }

    let trailer_checksum_le = read_u32_le(trl, PL_TRAILER_MIRROR_LEN);
    let prefix_sum = sum_u32_le_exact(&bytes[..bytes.len() - 4]);
    let expected_checksum = prefix_sum.wrapping_neg();
    if prefix_sum.wrapping_add(trailer_checksum_le) != 0 {
        return Err(InstallerError::PartSum32Mismatch {
            component: "Panasonic PL lens negated u32_le word sum".to_owned(),
            expected: expected_checksum,
            actual: trailer_checksum_le,
        });
    }

    if hdr[0x12..PL_HEADER_LEN].iter().any(|&b| b != 0) {
        return Err(InstallerError::HeaderInvalid(
            "Panasonic PL lens header reserved bytes 0x12..0x1f must be zero".to_owned(),
        ));
    }
    if trl[..PL_TRAILER_MIRROR_LEN] != hdr[..PL_TRAILER_MIRROR_LEN] {
        return Err(InstallerError::HeaderInvalid(
            "Panasonic PL lens trailer 28-byte prefix does not mirror header 0x00..0x1b".to_owned(),
        ));
    }

    let implied_flash_top = load_address.checked_add(payload_size_bytes).ok_or_else(|| {
        InstallerError::HeaderInvalid(format!(
            "Panasonic PL lens load_address 0x{load_address:08x} + payload_size 0x{payload_size_bytes:08x} overflows u32"
        ))
    })?;
    let version_display = format_pl_version_bcd(version_bcd)?;

    let payload = &bytes[PL_HEADER_LEN..bytes.len() - PL_TRAILER_LEN];
    let payload_end_sentinel_present = payload.len() >= 16
        && payload[payload.len() - 16..]
            .iter()
            .enumerate()
            .all(|(i, &b)| b == (i as u8) * 0x11);

    Ok(PanasonicPlLensReport {
        device_id_bcd,
        device_id_hex: format!("0x{device_id_bcd:04x}"),
        known_lens_name: known_pl_lens_name(device_id_bcd).map(str::to_owned),
        format_flags_hex: format!("0x{format_flags:08x}"),
        load_address,
        load_address_hex: format!("0x{load_address:08x}"),
        payload_size_bytes,
        implied_flash_top,
        implied_flash_top_hex: format!("0x{implied_flash_top:08x}"),
        version_bcd,
        version_bcd_hex: format!("0x{version_bcd:04x}"),
        version_display,
        header_reserved_zero: true,
        trailer_mirrors_header_28b: true,
        trailer_checksum_le_hex: format!("0x{trailer_checksum_le:08x}"),
        sum_all_u32_le_zero: true,
        payload_sha256: sha256_hex(payload),
        payload_end_sentinel_present,
        encrypted: false,
        signature_status: PanasonicSignatureStatus::UnsignedPlaintext,
        safety_status: "Unsigned plaintext MFT lens container (ContainerInspectReadOnly): 32-bit LE negated word-sum verified (sum_all_u32_le == 0); zero digital signature; never flash modified .lin images; SD trial staging blocked.".to_owned(),
    })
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
        (None, None) => detect_package_kind_from_bytes(input.bytes).ok_or_else(|| {
            InstallerError::UnknownTarget(
                "Panasonic Lumix inspection requires a `.bin` body file, `.lin` lens file, or explicit `--target`"
                    .to_owned(),
            )
        })?,
    };

    // Parse byte-verified container framing whenever UPD\0 or PL magic is
    // present, failing closed on any truncation, tamper, or cross-kind mismatch.
    let (container, integrity_status, status, format_classification, provenance, header_target) =
        match package_kind {
            PanasonicPackageKind::BodyFirmwareBin => {
                if looks_like_pl_lens_unhinted(input.bytes) {
                    return Err(cross_kind_error(
                        target_hint,
                        "input carries Panasonic `PL` MFT lens container framing, not a `.bin` body package",
                    ));
                }
                if looks_like_upd_body(input.bytes) {
                    let upd = parse_upd_body_container(input.bytes)?;
                    let inferred = target_for_upd_model_id(&upd.model_id);
                    if let Some(target) = target_hint {
                        if inferred != Some(target.id) {
                            return Err(InstallerError::TargetMismatch {
                                target: target.id,
                                reason: format!(
                                    "Panasonic UPD header model ID `{}` does not match target `{}`",
                                    upd.model_id, target.slug
                                ),
                            });
                        }
                    }
                    (
                        Some(PanasonicContainerReport::UpdBody(Box::new(upd))),
                        PanasonicIntegrityStatus::Crc32VerifiedReadOnly,
                        InspectionStatus::ReadOnlyContainerChecksumVerified,
                        "panasonic_lumix_upd_body_bin".to_owned(),
                        "read_only_byte_verified_upd_container (UPD\\0 + panasonic\\0 header, IEEE 802.3 CRC-32, 92B section directory, sha256, 4096B_shannon_entropy; zero decryption keys embedded)".to_owned(),
                        inferred,
                    )
                } else {
                    (
                        None,
                        PanasonicIntegrityStatus::StructuralOnlyUnrecognizedMagic,
                        InspectionStatus::ReadOnlyStructuralInspection,
                        package_kind.as_str().to_owned(),
                        "read_only_byte_level_only (size, alignment, sha256, printable_ascii_preview, 4096B_shannon_entropy; no UPD\\0 magic matched; zero proprietary header offsets assumed)".to_owned(),
                        None,
                    )
                }
            }
            PanasonicPackageKind::LensFirmwareLin => {
                if looks_like_upd_body(input.bytes) {
                    return Err(cross_kind_error(
                        target_hint,
                        "input carries Panasonic `UPD\\0` body container framing, not a `.lin` lens package",
                    ));
                }
                if looks_like_pl_lens_in_lin(input.bytes) {
                    let pl = parse_pl_lens_container(input.bytes)?;
                    let inferred = target_for_pl_device_id(pl.device_id_bcd);
                    if let Some(target) = target_hint {
                        if inferred != Some(target.id) {
                            return Err(InstallerError::TargetMismatch {
                                target: target.id,
                                reason: format!(
                                    "Panasonic PL lens device ID {} does not match target `{}`",
                                    pl.device_id_hex, target.slug
                                ),
                            });
                        }
                    }
                    (
                        Some(PanasonicContainerReport::PlLens(Box::new(pl))),
                        PanasonicIntegrityStatus::WordSumVerifiedReadOnly,
                        InspectionStatus::ReadOnlyContainerChecksumVerified,
                        "panasonic_lumix_pl_lens_lin".to_owned(),
                        "read_only_byte_verified_pl_container (32B PL header, 32B mirrored trailer, sum_all_u32_le == 0, sha256, 4096B_shannon_entropy; unsigned plaintext, zero flash)".to_owned(),
                        inferred,
                    )
                } else {
                    (
                        None,
                        PanasonicIntegrityStatus::StructuralOnlyUnrecognizedMagic,
                        InspectionStatus::ReadOnlyStructuralInspection,
                        package_kind.as_str().to_owned(),
                        "read_only_byte_level_only (size, alignment, sha256, printable_ascii_preview, 4096B_shannon_entropy; no PL magic matched; zero proprietary header offsets assumed)".to_owned(),
                        None,
                    )
                }
            }
        };

    // When a verified container header is present, trust its model/device ID
    // over a potentially misleading filename (e.g. a GX7 container renamed GM1).
    let resolved_target = if let Some(target) = target_hint {
        Some(target)
    } else if container.is_some() {
        header_target.map(CameraTargetId::descriptor)
    } else {
        effective_name
            .and_then(infer_panasonic_target_from_filename)
            .map(CameraTargetId::descriptor)
    };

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
        None => match &container {
            Some(PanasonicContainerReport::UpdBody(upd)) => {
                let label = upd.known_model_label.as_deref().unwrap_or(&upd.model_id);
                (
                    None,
                    None,
                    format!("Panasonic Lumix {label} Body Firmware (.bin, unpinned model)"),
                    Some(TargetKind::InterchangeableBody),
                )
            }
            Some(PanasonicContainerReport::PlLens(pl)) => {
                let label = pl.known_lens_name.as_deref().unwrap_or(&pl.device_id_hex);
                (
                    None,
                    None,
                    format!("Panasonic Lumix {label} Lens Firmware (.lin, unpinned lens)"),
                    Some(TargetKind::InterchangeableLens),
                )
            }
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
        format_classification,
        analysis_provenance: provenance,
        status,
        structure,
        safety,
        detail: VendorInspectionDetail::PanasonicLumix(PanasonicPackageSummary {
            package_kind,
            detected_extension,
            mount: "Micro Four Thirds".to_owned(),
            header_offsets_assumed: false,
            integrity_status,
            container,
            sd_root_warning,
        }),
    })
}

fn looks_like_upd_body(bytes: &[u8]) -> bool {
    bytes.starts_with(UPD_OUTER_MAGIC)
        || bytes.get(UPD_OUTER_HEADER_LEN..UPD_OUTER_HEADER_LEN + UPD_INNER_MAGIC.len())
            == Some(UPD_INNER_MAGIC.as_slice())
}

fn looks_like_pl_lens_in_lin(bytes: &[u8]) -> bool {
    if bytes.starts_with(PL_MAGIC) {
        return true;
    }
    if bytes.len() >= PL_MIN_LEN {
        let trl_start = bytes.len() - PL_TRAILER_LEN;
        return &bytes[trl_start..trl_start + PL_MAGIC.len()] == PL_MAGIC
            && bytes[0x12..PL_HEADER_LEN].iter().all(|&b| b == 0);
    }
    false
}

fn looks_like_pl_lens_unhinted(bytes: &[u8]) -> bool {
    if bytes.len() < PL_MIN_LEN || !bytes.starts_with(PL_MAGIC) {
        return false;
    }
    let trl_start = bytes.len() - PL_TRAILER_LEN;
    bytes[..PL_TRAILER_MIRROR_LEN] == bytes[trl_start..trl_start + PL_TRAILER_MIRROR_LEN]
}

fn cross_kind_error(
    target_hint: Option<&'static CameraTargetDescriptor>,
    reason: &str,
) -> InstallerError {
    match target_hint {
        Some(target) => InstallerError::TargetMismatch {
            target: target.id,
            reason: reason.to_owned(),
        },
        None => InstallerError::HeaderInvalid(reason.to_owned()),
    }
}

fn target_for_upd_model_id(model_id: &str) -> Option<CameraTargetId> {
    match model_id {
        "GM1" => Some(CameraTargetId::PanasonicGm1),
        "GM5" => Some(CameraTargetId::PanasonicGm5),
        _ => None,
    }
}

fn known_upd_model_label(model_id: &str) -> Option<&'static str> {
    match model_id {
        "GM1" => Some("DMC-GM1"),
        "GMC" => Some("DMC-GM1 (colette edition, GMC)"),
        "GM5" => Some("DMC-GM5"),
        "GX7" => Some("DMC-GX7"),
        _ => None,
    }
}

fn target_for_pl_device_id(device_id_bcd: u16) -> Option<CameraTargetId> {
    match device_id_bcd {
        PL_DEVICE_ID_H_FS12032 => Some(CameraTargetId::PanasonicHFs12032),
        _ => None,
    }
}

fn known_pl_lens_name(device_id_bcd: u16) -> Option<&'static str> {
    match device_id_bcd {
        PL_DEVICE_ID_H_FS12032 => Some("H-FS12032 (LUMIX G VARIO 12-32mm f/3.5-5.6)"),
        PL_DEVICE_ID_H_FS35100 => Some("H-FS35100 (LUMIX G VARIO 35-100mm f/4.0-5.6)"),
        _ => None,
    }
}

fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn sum_u32_le_exact(bytes: &[u8]) -> u32 {
    let (chunks, rem) = bytes.as_chunks::<4>();
    debug_assert!(rem.is_empty());
    chunks
        .iter()
        .fold(0u32, |acc, &w| acc.wrapping_add(u32::from_le_bytes(w)))
}

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn parse_nul_padded_ascii(field: &[u8], label: &str) -> Result<String, InstallerError> {
    let nul_pos = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    let head = &field[..nul_pos];
    let tail = &field[nul_pos..];
    if head.is_empty() {
        return Err(InstallerError::HeaderInvalid(format!(
            "{label} must not be empty"
        )));
    }
    if !head.iter().all(|&b| (0x20..=0x7e).contains(&b)) {
        return Err(InstallerError::HeaderInvalid(format!(
            "{label} contains non-printable ASCII bytes"
        )));
    }
    if tail.iter().any(|&b| b != 0) {
        return Err(InstallerError::HeaderInvalid(format!(
            "{label} contains non-zero bytes after NUL terminator"
        )));
    }
    let text = core::str::from_utf8(head)
        .map_err(|_| InstallerError::HeaderInvalid(format!("{label} is not valid ASCII")))?;
    Ok(text.to_owned())
}

fn decode_bcd_byte(b: u8) -> Option<u8> {
    let hi = b >> 4;
    let lo = b & 0x0f;
    if hi <= 9 && lo <= 9 {
        Some(hi * 10 + lo)
    } else {
        None
    }
}

/// Formats a `UPD\0` body BCD version (`0xMMmm`, e.g. `0x0110` -> `"1.10"`).
fn format_upd_version_bcd(raw: u16) -> Result<String, InstallerError> {
    let major = decode_bcd_byte((raw >> 8) as u8);
    let minor = decode_bcd_byte((raw & 0xff) as u8);
    match (major, minor) {
        (Some(maj), Some(min)) => Ok(format!("{maj}.{min:02}")),
        _ => Err(InstallerError::HeaderInvalid(format!(
            "Panasonic UPD version 0x{raw:04x} is not valid BCD"
        ))),
    }
}

/// Formats a `PL` lens BCD version (`0xMmps`, e.g. `0x1200` -> `"1.20"`, `0x1300` -> `"1.30"`).
fn format_pl_version_bcd(raw: u16) -> Result<String, InstallerError> {
    let n3 = (raw >> 12) & 0x0f;
    let n2 = (raw >> 8) & 0x0f;
    let n1 = (raw >> 4) & 0x0f;
    let n0 = raw & 0x0f;
    if n3 > 9 || n2 > 9 || n1 > 9 || n0 > 9 {
        return Err(InstallerError::HeaderInvalid(format!(
            "Panasonic PL lens version 0x{raw:04x} is not valid BCD"
        )));
    }
    if n0 == 0 {
        Ok(format!("{n3}.{n2}{n1}"))
    } else {
        Ok(format!("{n3}.{n2}{n1}.{n0}"))
    }
}

/// Formats a `UPD\0` 4-byte BCD build stamp `[min, hr, day, mon]` -> `"MM-DD HH:MM"`.
fn format_upd_timestamp_bcd(raw: &[u8]) -> Option<String> {
    let min = decode_bcd_byte(raw[0])?;
    let hr = decode_bcd_byte(raw[1])?;
    let day = decode_bcd_byte(raw[2])?;
    let mon = decode_bcd_byte(raw[3])?;
    if (1..=12).contains(&mon) && (1..=31).contains(&day) && hr <= 23 && min <= 59 {
        Some(format!("{mon:02}-{day:02} {hr:02}:{min:02}"))
    } else {
        None
    }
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
