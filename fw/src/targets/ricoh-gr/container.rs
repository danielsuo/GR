//! Official Ricoh GR firmware release registry, clean-room Type-2 LZSS
//! container unpacker, `.zip` extraction, and fail-closed client-side verifier.
//!
//! Contains zero proprietary firmware bytes, zero debug unlock tokens, and no
//! flashable `fwdc*.bin` packer/writer. Public DTOs intentionally omit firmware
//! virtual addresses (`load_va`).

use super::model::CameraModel;
use super::partition::{
    parse_partitions, sha256_hex, sum_u32_le, verify_unpacked_checksum, FwError, PartitionKind,
    PartitionSafetyPolicy, PartitionTable,
};
use crate::error::{DiagnosticErrorCode, InstallerError};
use crate::zip::{extract_zip_entry, list_zip_entries, looks_like_zip};
use serde::{Deserialize, Serialize};

/// Application/tooling version shared across `gr-fw`, `gr-wasm`, and `gr-cli`.
pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Hard compile-time gate for on-camera flash promotion.
///
/// Remains `false` until physical-hardware verification and sign-off complete.
/// There is intentionally no runtime `--force` or JavaScript override.
pub const FLASH_INSTALL_ENABLED: bool = false;

/// Minimum battery percentage required by the pre-flight safety gate
/// (Ricoh recommends a fully charged DB-110 / DB-120 for any firmware update).
pub const MIN_INSTALL_BATTERY_PERCENT: u8 = 80;

/// Recommended minimum free SD/microSD space in bytes (512 MiB).
pub const MIN_SD_FREE_BYTES: u64 = 512 * 1024 * 1024;

/// Chunk size used for streaming SHA-256 readback in the browser worker (2 MiB).
pub const STREAM_CHUNK_SIZE: usize = 2 * 1024 * 1024;

/// Hard upper bound for a packed `fwdc*.bin` or ZIP archive entry (64 MiB).
pub const MAX_PACKED_LEN: usize = 64 * 1024 * 1024;

/// Hard upper bound for a Ricoh GR unpacked partition stream / LZSS output (96 MiB).
pub const MAX_RICOH_UNPACKED_LEN: usize = 96 * 1024 * 1024;

/// Hard upper bound for a crate-wide firmware input buffer (192 MiB).
///
/// Covers official Fujifilm X half (`X-HF1`) `SUNP BURN FILE` `.DAT` containers
/// (`165,795,434` B / `158.12` MiB) while Fujifilm X-Processor/lens `.DAT`
/// containers remain capped at 128 MiB (`MAX_FUJIFILM_DAT_LEN`), Ricoh
/// unpacked/LZSS streams remain strictly capped at [`MAX_RICOH_UNPACKED_LEN`]
/// (96 MiB), and Ricoh/Panasonic packed containers at [`MAX_PACKED_LEN`]
/// (64 MiB).
pub const MAX_UNPACKED_LEN: usize = 192 * 1024 * 1024;

pub const CONTAINER_HEADER_LEN: usize = 0x80;
pub const CONTAINER_FOOTER_LEN: usize = 0x18;
pub const VARIANT_ENTRY_LEN: usize = 0x80;
pub const CONTAINER_MARKER: u32 = 0xa55a_5aa5;
pub const CONTAINER_FW_TYPE: u32 = 2;
const CONTAINER_MAGIC: &[u8; 8] = b"RICOH\0\0\0";
const MAX_VARIANT_ENTRIES: usize = 16;

/// Known distinct Ricoh GR IV sibling model IDs observed in the GR IV variant table.
pub const MODEL_ID_GR4_MONOCHROME: u16 = 0x0289;
pub const MODEL_ID_GR4_HDF: u16 = 0x028a;

/// Pinned expected partition length and 4-byte-zero-padded `sum_u32_le`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ExpectedPartition {
    pub kind: PartitionKind,
    pub payload_len: usize,
    pub sum32: u32,
}

const GR3_PARTITIONS: [ExpectedPartition; 14] = [
    ExpectedPartition {
        kind: PartitionKind::BootPara,
        payload_len: 72,
        sum32: 0x7ffd_0e03,
    },
    ExpectedPartition {
        kind: PartitionKind::DramPara,
        payload_len: 556,
        sum32: 0x98f2_736d,
    },
    ExpectedPartition {
        kind: PartitionKind::PartPara,
        payload_len: 516,
        sum32: 0xc87e_ad00,
    },
    ExpectedPartition {
        kind: PartitionKind::M0,
        payload_len: 44_640,
        sum32: 0xd3b8_793a,
    },
    ExpectedPartition {
        kind: PartitionKind::Boot,
        payload_len: 21_816,
        sum32: 0x9d7d_c1f6,
    },
    ExpectedPartition {
        kind: PartitionKind::Rtos,
        payload_len: 17_557_824,
        sum32: 0xb22b_b8d7,
    },
    ExpectedPartition {
        kind: PartitionKind::Linux,
        payload_len: 3_062_784,
        sum32: 0x256c_66bd,
    },
    ExpectedPartition {
        kind: PartitionKind::InitFs,
        payload_len: 13_899_776,
        sum32: 0xfdf5_9941,
    },
    ExpectedPartition {
        kind: PartitionKind::Sric,
        payload_len: 49_152,
        sum32: 0x681b_efa3,
    },
    ExpectedPartition {
        kind: PartitionKind::Cpu,
        payload_len: 131_072,
        sum32: 0x2266_9eb3,
    },
    ExpectedPartition {
        kind: PartitionKind::ShellCmd,
        payload_len: 37_888,
        sum32: 0xb1d3_0cba,
    },
    ExpectedPartition {
        kind: PartitionKind::IconBin,
        payload_len: 18_354_964,
        sum32: 0xfd18_f27d,
    },
    ExpectedPartition {
        kind: PartitionKind::FdrvPara,
        payload_len: 36,
        sum32: 0x0074_8000,
    },
    ExpectedPartition {
        kind: PartitionKind::Res,
        payload_len: 6_675_095,
        sum32: 0x04eb_a90a,
    },
];

const GR3X_PARTITIONS: [ExpectedPartition; 14] = [
    ExpectedPartition {
        kind: PartitionKind::BootPara,
        payload_len: 72,
        sum32: 0x7ffd_0e03,
    },
    ExpectedPartition {
        kind: PartitionKind::DramPara,
        payload_len: 556,
        sum32: 0x98f2_736d,
    },
    ExpectedPartition {
        kind: PartitionKind::PartPara,
        payload_len: 516,
        sum32: 0xc87e_ad00,
    },
    ExpectedPartition {
        kind: PartitionKind::M0,
        payload_len: 44_640,
        sum32: 0xd3b8_793a,
    },
    ExpectedPartition {
        kind: PartitionKind::Boot,
        payload_len: 21_816,
        sum32: 0x9d7d_c1f6,
    },
    ExpectedPartition {
        kind: PartitionKind::Rtos,
        payload_len: 17_557_824,
        sum32: 0xab1c_dac7,
    },
    ExpectedPartition {
        kind: PartitionKind::Linux,
        payload_len: 3_062_784,
        sum32: 0x256c_66bd,
    },
    ExpectedPartition {
        kind: PartitionKind::InitFs,
        payload_len: 13_899_776,
        sum32: 0xfdf5_9941,
    },
    ExpectedPartition {
        kind: PartitionKind::Sric,
        payload_len: 49_152,
        sum32: 0x2c22_f566,
    },
    ExpectedPartition {
        kind: PartitionKind::Cpu,
        payload_len: 131_072,
        sum32: 0x2366_9eb2,
    },
    ExpectedPartition {
        kind: PartitionKind::ShellCmd,
        payload_len: 37_888,
        sum32: 0xb1d3_0cba,
    },
    ExpectedPartition {
        kind: PartitionKind::IconBin,
        payload_len: 18_354_964,
        sum32: 0xfd18_f27d,
    },
    ExpectedPartition {
        kind: PartitionKind::FdrvPara,
        payload_len: 36,
        sum32: 0x0074_8000,
    },
    ExpectedPartition {
        kind: PartitionKind::Res,
        payload_len: 6_675_095,
        sum32: 0x04eb_a90a,
    },
];

const GR4_PARTITIONS: [ExpectedPartition; 13] = [
    ExpectedPartition {
        kind: PartitionKind::BootPara,
        payload_len: 72,
        sum32: 0x7ffd_0e03,
    },
    ExpectedPartition {
        kind: PartitionKind::DramPara,
        payload_len: 556,
        sum32: 0x98f2_736d,
    },
    ExpectedPartition {
        kind: PartitionKind::PartPara,
        payload_len: 516,
        sum32: 0xca18_8c00,
    },
    ExpectedPartition {
        kind: PartitionKind::M0,
        payload_len: 74_072,
        sum32: 0x6d2b_8bbf,
    },
    ExpectedPartition {
        kind: PartitionKind::Boot,
        payload_len: 22_264,
        sum32: 0x7054_6949,
    },
    ExpectedPartition {
        kind: PartitionKind::Rtos,
        payload_len: 21_024_256,
        sum32: 0x93ce_3f03,
    },
    ExpectedPartition {
        kind: PartitionKind::Linux,
        payload_len: 5_781_504,
        sum32: 0xa201_a46d,
    },
    ExpectedPartition {
        kind: PartitionKind::InitFs,
        payload_len: 21_975_040,
        sum32: 0xac2f_4d3c,
    },
    ExpectedPartition {
        kind: PartitionKind::Sric,
        payload_len: 155_648,
        sum32: 0x0000_0000,
    },
    ExpectedPartition {
        kind: PartitionKind::Cpu,
        payload_len: 131_072,
        sum32: 0x0698_d116,
    },
    ExpectedPartition {
        kind: PartitionKind::ShellCmd,
        payload_len: 42_240,
        sum32: 0x5768_a5d5,
    },
    ExpectedPartition {
        kind: PartitionKind::IconBin,
        payload_len: 15_790_304,
        sum32: 0x8556_f0db,
    },
    ExpectedPartition {
        kind: PartitionKind::Res,
        payload_len: 4_641_128,
        sum32: 0xfbec_6848,
    },
];

/// Pinned official Ricoh Imaging firmware release metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct FirmwareRelease {
    pub model: CameraModel,
    pub slug: &'static str,
    pub model_code: &'static str,
    pub display_name: &'static str,
    pub model_id: u16,
    pub exif_model_id: u32,
    pub version: &'static str,
    pub version_tuple: [u8; 4],
    pub internal_version: &'static str,
    pub release_date: &'static str,
    pub lens_label: &'static str,
    pub battery_model: &'static str,
    pub card_kind: &'static str,
    pub zip_filename: &'static str,
    pub zip_len: usize,
    pub zip_sha256: &'static str,
    pub packed_filename: &'static str,
    pub packed_len: usize,
    pub packed_sha256: &'static str,
    pub unpacked_len: usize,
    pub unpacked_sha256: &'static str,
    pub support_url: &'static str,
    pub applicable_models: &'static str,
    pub hdf_unified: bool,
    pub hdf_note: &'static str,
    pub release_note: &'static str,
    pub has_stock_sw_focus_limiter: bool,
    #[serde(skip_serializing)]
    pub expected_partitions: &'static [ExpectedPartition],
}

/// Authoritative registry of all three supported official Ricoh GR releases.
pub const SUPPORTED_RELEASES: [FirmwareRelease; 3] = [
    FirmwareRelease {
        model: CameraModel::Kb588,
        slug: "gr3",
        model_code: "KB588",
        display_name: "GR III",
        model_id: 0x024c,
        exif_model_id: 0x1320e,
        version: "2.21",
        version_tuple: [2, 21, 20, 29],
        internal_version: "2.21.20.29",
        release_date: "2026-11-10",
        lens_label: "18.3 mm f/2.8 (28 mm eq.)",
        battery_model: "DB-110",
        card_kind: "SD",
        zip_filename: "gr3_v221.zip",
        zip_len: 28_611_788,
        zip_sha256: "39fff62978cbd2e98d93b9adf1c9e44c98cf9501dc977819ca05d6e78dda3ca4",
        packed_filename: "fwdc239b.bin",
        packed_len: 30_476_976,
        packed_sha256: "7522c36b74294fa854391217f151ef731a4ebbd6ef4449dcf05684828aea4bd9",
        unpacked_len: 59_836_420,
        unpacked_sha256: "aed094bf84870155bbc25e3151e042f50f37e6c1deec26532c98f39570c2ee5f",
        support_url: "https://www.ricoh-imaging.co.jp/english/support/digital/gr3_s.html",
        applicable_models: "GR III, GR III Street Edition, GR III Diary Edition, GR III HDF",
        hdf_unified: true,
        hdf_note: "GR III HDF uses this same official unified fwdc239b.bin package (alongside Street and Diary Editions). Separate HDF-only packages are not pinned.",
        release_note: "Ricoh lists a Dec 31, 2026 (23:59 JST) download deadline for the v2.21 GR 30th Anniversary shutdown-screen release — keep a local stock backup.",
        has_stock_sw_focus_limiter: false,
        expected_partitions: &GR3_PARTITIONS,
    },
    FirmwareRelease {
        model: CameraModel::Kb609,
        slug: "gr3x",
        model_code: "KB609",
        display_name: "GR IIIx",
        model_id: 0x0261,
        exif_model_id: 0x1329a,
        version: "1.71",
        version_tuple: [1, 71, 20, 19],
        internal_version: "1.71.20.19",
        release_date: "2026-11-10",
        lens_label: "26.1 mm f/2.8 (40 mm eq.)",
        battery_model: "DB-110",
        card_kind: "SD",
        zip_filename: "gr3x_v171.zip",
        zip_len: 28_611_733,
        zip_sha256: "f379a37e19cc2bf5c390c857564a80bf80773c71b6da0c77de0a2d8b1f350011",
        packed_filename: "fwdc243b.bin",
        packed_len: 30_476_980,
        packed_sha256: "7d7e9d8173bcc8bcc8bab1df185ae66671ff2a33c870067a6f4c029c628bedc9",
        unpacked_len: 59_836_420,
        unpacked_sha256: "3d91125318fb3c1dd19012292dd99b5053139302b05f1d9d1bfe22d620e046ac",
        support_url: "https://www.ricoh-imaging.co.jp/english/support/digital/gr3x_s.html",
        applicable_models: "GR IIIx, GR IIIx Urban Edition, GR IIIx HDF",
        hdf_unified: true,
        hdf_note: "GR IIIx HDF uses this same official unified fwdc243b.bin package (alongside Urban Edition). Separate HDF-only packages are not pinned.",
        release_note: "Ricoh lists a Dec 31, 2026 (23:59 JST) download deadline for the v1.71 GR 30th Anniversary shutdown-screen release — keep a local stock backup.",
        has_stock_sw_focus_limiter: false,
        expected_partitions: &GR3X_PARTITIONS,
    },
    FirmwareRelease {
        model: CameraModel::Kb636,
        slug: "gr4",
        model_code: "KB636",
        display_name: "GR IV",
        model_id: 0x027c,
        exif_model_id: 0x0,
        version: "1.21",
        version_tuple: [1, 21, 10, 12],
        internal_version: "1.21.10.12",
        release_date: "2026-11-10",
        lens_label: "18.3 mm f/2.8 (28 mm eq.)",
        battery_model: "DB-120",
        card_kind: "microSD",
        zip_filename: "gr4_v121.zip",
        zip_len: 34_697_047,
        zip_sha256: "ace9fc65f6e4fa3b1096d590ba4bddad4f4814e075a4d85a973cb943f166da73",
        packed_filename: "fwdc248b.bin",
        packed_len: 38_917_288,
        packed_sha256: "bf4d6c35f6da1c16ed5f2943af570eab8fef326f7501a2b3ce5413fa55ec5c99",
        unpacked_len: 69_638_884,
        unpacked_sha256: "38352e38a626e14f599cb3df740b115b515a05a3c6bf45de55fb70b06bdd0bdf",
        support_url: "https://www.ricoh-imaging.co.jp/english/support/digital/gr4_s.html",
        applicable_models: "GR IV, GR IV HDF",
        hdf_unified: true,
        hdf_note: "GR IV HDF shares this official unified fwdc248b.bin package (declared in its variant table). GR IV Monochrome uses a separate Ricoh download (v1.11) and is not yet supported.",
        release_note: "GR IV uses a microSD card and DB-120 battery (unlike GR III/IIIx SD and DB-110).",
        has_stock_sw_focus_limiter: true,
        expected_partitions: &GR4_PARTITIONS,
    },
];

/// Returns the pinned [`FirmwareRelease`] for `model`.
pub fn release_for_model(model: CameraModel) -> &'static FirmwareRelease {
    match model {
        CameraModel::Kb588 => &SUPPORTED_RELEASES[0],
        CameraModel::Kb609 => &SUPPORTED_RELEASES[1],
        CameraModel::Kb636 => &SUPPORTED_RELEASES[2],
    }
}

/// Parses a CLI/UI Ricoh GR model selector (`ricoh-gr-iii`, `ricoh-gr-iiix`,
/// `ricoh-gr-iv`, plus legacy aliases `ricoh-gr3`, `ricoh-gr3x`, `ricoh-gr4`,
/// `gr3`, `gr3x`, `gr4`, `kb588`, `kb609`, `kb636`).
pub fn parse_model_slug(s: &str) -> Option<CameraModel> {
    match s.trim().to_ascii_lowercase().as_str() {
        "ricoh-gr-iii" | "ricoh-gr3" | "ricoh_gr3" | "gr3" | "gr-iii" | "gr_iii" | "kb588" => {
            Some(CameraModel::Kb588)
        }
        "ricoh-gr-iiix" | "ricoh-gr3x" | "ricoh_gr3x" | "gr3x" | "gr-iiix" | "gr_iiix"
        | "kb609" => Some(CameraModel::Kb609),
        "ricoh-gr-iv" | "ricoh-gr4" | "ricoh_gr4" | "gr4" | "gr-iv" | "gr_iv" | "kb636" => {
            Some(CameraModel::Kb636)
        }
        _ => None,
    }
}

fn release_for_model_id(model_id: u16) -> Option<&'static FirmwareRelease> {
    SUPPORTED_RELEASES.iter().find(|r| r.model_id == model_id)
}

/// Formats `[dsp_maj, dsp_min, sub_maj, sub_min]` as `"2.21"`.
pub fn format_display_version(v: [u8; 4]) -> String {
    format!("{}.{:02}", v[0], v[1])
}

/// Formats `[dsp_maj, dsp_min, sub_maj, sub_min]` as `"2.21.20.29"`.
pub fn format_internal_version(v: [u8; 4]) -> String {
    format!("{}.{:02}.{:02}.{:02}", v[0], v[1], v[2], v[3])
}

/// Computes the modular 32-bit little-endian word sum over `data`, zero-padding
/// any trailing `1..=3` bytes (used for the terminal `RES` partition).
pub fn sum_u32_le_padded(data: &[u8]) -> u32 {
    let (chunks, rem) = data.as_chunks::<4>();
    let mut acc = 0u32;
    for &chunk in chunks {
        acc = acc.wrapping_add(u32::from_le_bytes(chunk));
    }
    if !rem.is_empty() {
        let mut last = [0u8; 4];
        last[..rem.len()].copy_from_slice(rem);
        acc = acc.wrapping_add(u32::from_le_bytes(last));
    }
    acc
}

/// Parsed 128-byte plaintext Ricoh Type-2 container header.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContainerHeader {
    pub model_name: String,
    pub model_id: u16,
    pub exif_model_id: u32,
    pub version_tuple: [u8; 4],
    pub variant_count: usize,
    pub build_timestamp: String,
}

/// Parsed 24-byte Ricoh Type-2 container footer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContainerFooter {
    pub model_id: u16,
    pub fw_type: u32,
    pub comp_len: usize,
    pub uncomp_len: usize,
    pub file_checksum: u32,
}

/// Parsed 128-byte entry from the optional multi-variant table (present on GR IV).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VariantEntry {
    pub model_id: u16,
    pub name: String,
    pub min_version: String,
    pub target_version: String,
}

/// Source format of a user-supplied firmware file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FirmwareInputKind {
    OfficialZip,
    ZipArchive,
    PackedBin,
    UnpackedStream,
}

/// VA-free partition verification summary safe to display in the web UI and CLI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartitionSummary {
    pub tag: String,
    pub policy: PartitionSafetyPolicy,
    pub fenced: bool,
    pub size_bytes: usize,
    pub res_entry_count: Option<u32>,
    pub sum32_hex: String,
    pub sha256: String,
}

/// Summary of the hard 8-partition safety fence on a verified image.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SafetyFenceSummary {
    pub forbidden_policy_tags: Vec<String>,
    pub present_fenced_tags: Vec<String>,
    pub absent_fenced_tags: Vec<String>,
    pub all_present_verified: bool,
}

/// Complete, VA-free verification report for a user-supplied firmware file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FirmwareVerificationReport {
    pub model: CameraModel,
    pub slug: String,
    pub model_code: String,
    pub display_name: String,
    pub version: String,
    pub version_tuple: [u8; 4],
    pub internal_version: String,
    pub build_timestamp: Option<String>,
    pub battery_model: String,
    pub card_kind: String,
    pub support_url: String,
    pub applicable_models: String,
    pub hdf_unified: bool,
    pub hdf_note: String,
    pub input_kind: FirmwareInputKind,
    pub has_packed_container: bool,
    pub zip_sha256: Option<String>,
    pub zip_entry_name: Option<String>,
    pub packed_filename: String,
    pub packed_len: usize,
    pub packed_sha256: String,
    pub packed_sum32_verified: bool,
    pub unpacked_len: usize,
    pub unpacked_sha256: String,
    pub unpacked_trailing_checksum_hex: String,
    pub unpacked_sum32_verified: bool,
    pub lzss_blocks: Option<usize>,
    pub variants: Vec<VariantEntry>,
    pub partitions: Vec<PartitionSummary>,
    pub fence: SafetyFenceSummary,
}

/// Verified firmware buffers plus report (kept strictly in memory).
#[derive(Debug)]
pub struct VerifiedFirmware {
    pub report: FirmwareVerificationReport,
    pub packed_bytes: Option<Vec<u8>>,
    pub unpacked_bytes: Vec<u8>,
}

/// Structured, UI-friendly inspection outcome (distinguishes verified, model
/// mismatch, unsupported version/variant, and hard verification errors).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum FirmwareInspection {
    Verified {
        error_code: DiagnosticErrorCode,
        report: Box<FirmwareVerificationReport>,
    },
    ModelMismatch {
        error_code: DiagnosticErrorCode,
        expected_model: CameraModel,
        detected_model: CameraModel,
        detected_slug: String,
        detected_display_name: String,
        detected_version: String,
        message: String,
    },
    UnsupportedVersion {
        error_code: DiagnosticErrorCode,
        model: CameraModel,
        display_name: String,
        detected_version: String,
        detected_internal: String,
        supported_version: String,
        size_bytes: usize,
        sha256: String,
        support_report: String,
        message: String,
    },
    UnsupportedVariant {
        error_code: DiagnosticErrorCode,
        variant_label: String,
        model_id: Option<u16>,
        detected_version: Option<String>,
        size_bytes: usize,
        sha256: String,
        support_report: String,
        message: String,
    },
    Error {
        error_code: DiagnosticErrorCode,
        message: String,
    },
}

fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn read_u16_be(buf: &[u8], off: usize) -> u16 {
    u16::from_be_bytes([buf[off], buf[off + 1]])
}

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_cstr_ascii(raw: &[u8]) -> Option<String> {
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    let head = &raw[..end];
    if head.is_empty() || !head.iter().all(|&b| (0x20..0x7f).contains(&b)) {
        return None;
    }
    std::str::from_utf8(head).ok().map(str::to_owned)
}

/// Parses and validates the 128-byte Ricoh Type-2 container header.
pub fn parse_container_header(data: &[u8]) -> Result<ContainerHeader, InstallerError> {
    if data.len() < CONTAINER_HEADER_LEN + CONTAINER_FOOTER_LEN {
        return Err(InstallerError::Truncated {
            expected: CONTAINER_HEADER_LEN + CONTAINER_FOOTER_LEN,
            actual: data.len(),
        });
    }
    if &data[..8] != CONTAINER_MAGIC {
        return Err(InstallerError::NotGrFirmware(
            "file does not start with the Ricoh firmware container header".to_owned(),
        ));
    }
    let model_name = read_cstr_ascii(&data[0x08..0x30]).ok_or_else(|| {
        InstallerError::HeaderInvalid("malformed model name in header".to_owned())
    })?;
    let model_id_u32 = read_u32_le(data, 0x30);
    let model_id = u16::try_from(model_id_u32).map_err(|_| {
        InstallerError::HeaderInvalid(format!("model ID 0x{model_id_u32:08x} exceeds u16"))
    })?;
    let exif_model_id = read_u32_le(data, 0x34);
    let version_tuple = [data[0x38], data[0x39], data[0x3a], data[0x3b]];
    let version_mirror = [data[0x50], data[0x51], data[0x52], data[0x53]];
    if version_tuple != version_mirror {
        return Err(InstallerError::HeaderInvalid(
            "header version tuples at 0x38 and 0x50 disagree".to_owned(),
        ));
    }
    let variant_count = read_u32_le(data, 0x3c) as usize;
    if variant_count > MAX_VARIANT_ENTRIES {
        return Err(InstallerError::HeaderInvalid(format!(
            "variant count {variant_count} exceeds max {MAX_VARIANT_ENTRIES}"
        )));
    }
    let build_timestamp =
        read_cstr_ascii(&data[0x58..0x78]).unwrap_or_else(|| "unknown".to_owned());
    let hm1 = read_u16_le(data, 0x78);
    let hm2 = read_u16_le(data, 0x7a);
    let hmarker = read_u32_le(data, 0x7c);
    if hm1 != model_id || hm2 != model_id || hmarker != CONTAINER_MARKER {
        return Err(InstallerError::HeaderInvalid(
            "header model ID pair or 0xA55A5AA5 marker is invalid".to_owned(),
        ));
    }
    Ok(ContainerHeader {
        model_name,
        model_id,
        exif_model_id,
        version_tuple,
        variant_count,
        build_timestamp,
    })
}

/// Parses and validates the 24-byte Ricoh Type-2 container footer.
pub fn parse_container_footer(data: &[u8]) -> Result<ContainerFooter, InstallerError> {
    if data.len() < CONTAINER_HEADER_LEN + CONTAINER_FOOTER_LEN {
        return Err(InstallerError::Truncated {
            expected: CONTAINER_HEADER_LEN + CONTAINER_FOOTER_LEN,
            actual: data.len(),
        });
    }
    let off = data.len() - CONTAINER_FOOTER_LEN;
    let fm1 = read_u16_le(data, off);
    let fm2 = read_u16_le(data, off + 2);
    let fmarker = read_u32_le(data, off + 4);
    if fm1 != fm2 || fmarker != CONTAINER_MARKER {
        return Err(InstallerError::HeaderInvalid(
            "footer model ID pair or 0xA55A5AA5 marker is invalid".to_owned(),
        ));
    }
    let fw_type = read_u32_le(data, off + 8);
    if fw_type != CONTAINER_FW_TYPE {
        return Err(InstallerError::HeaderInvalid(format!(
            "unsupported container format type {fw_type} (expected {CONTAINER_FW_TYPE})"
        )));
    }
    Ok(ContainerFooter {
        model_id: fm1,
        fw_type,
        comp_len: read_u32_le(data, off + 12) as usize,
        uncomp_len: read_u32_le(data, off + 16) as usize,
        file_checksum: read_u32_le(data, off + 20),
    })
}

fn parse_variant_table(
    data: &[u8],
    start: usize,
    count: usize,
) -> Result<Vec<VariantEntry>, InstallerError> {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = start + i * VARIANT_ENTRY_LEN;
        let entry = &data[base..base + VARIANT_ENTRY_LEN];
        let mid_u32 = read_u32_le(entry, 0);
        let model_id = u16::try_from(mid_u32).map_err(|_| {
            InstallerError::HeaderInvalid(format!("variant[{i}] model ID exceeds u16"))
        })?;
        let min_v = [entry[4], entry[5], entry[6], entry[7]];
        let tgt_v = [entry[8], entry[9], entry[10], entry[11]];
        let name = read_cstr_ascii(&entry[0x1c..0x40]).ok_or_else(|| {
            InstallerError::HeaderInvalid(format!("variant[{i}] has malformed name"))
        })?;
        out.push(VariantEntry {
            model_id,
            name,
            min_version: format_internal_version(min_v),
            target_version: format_internal_version(tgt_v),
        });
    }
    Ok(out)
}

/// Clean-room decoder for Ricoh's framed Type-2 LZSS stream (8 KiB sliding window).
///
/// Strictly enforces `expected_uncomp_len <= MAX_RICOH_UNPACKED_LEN`, exact `0x0000`
/// stream terminator, exact block framing, and exact decoded output length.
pub fn unpack_lzss_type2(
    stream: &[u8],
    expected_uncomp_len: usize,
) -> Result<(Vec<u8>, usize), InstallerError> {
    if expected_uncomp_len > MAX_RICOH_UNPACKED_LEN {
        return Err(InstallerError::LzssInvalid(format!(
            "declared uncompressed length {expected_uncomp_len} exceeds limit {MAX_RICOH_UNPACKED_LEN}"
        )));
    }
    let mut out = Vec::with_capacity(expected_uncomp_len);
    let mut ip = 0usize;
    let limit = stream.len();
    let mut blocks = 0usize;
    let mut saw_terminator = false;

    while ip < limit {
        if limit - ip < 2 {
            return Err(InstallerError::LzssInvalid(format!(
                "truncated block header at stream offset {ip}"
            )));
        }
        let bhdr = read_u16_be(stream, ip);
        ip += 2;
        if bhdr == 0 {
            saw_terminator = true;
            break;
        }
        if bhdr & 0x8000 != 0 {
            let raw_len = match usize::from(bhdr & 0x7fff) {
                0 => 0x8000,
                n => n,
            };
            if limit - ip < raw_len {
                return Err(InstallerError::LzssInvalid(format!(
                    "raw block overrun at stream offset {ip}"
                )));
            }
            if out.len().saturating_add(raw_len) > expected_uncomp_len {
                return Err(InstallerError::LzssInvalid(
                    "decoded output exceeds declared uncompressed length".to_owned(),
                ));
            }
            out.extend_from_slice(&stream[ip..ip + raw_len]);
            ip += raw_len;
            blocks += 1;
            continue;
        }

        let bend = ip
            .checked_add(usize::from(bhdr))
            .filter(|&e| e <= limit)
            .ok_or_else(|| {
                InstallerError::LzssInvalid(format!(
                    "compressed block overrun at stream offset {ip}"
                ))
            })?;

        let mut got_eob = false;
        while ip < bend && !got_eob {
            if bend - ip < 2 {
                return Err(InstallerError::LzssInvalid(format!(
                    "truncated flag word at stream offset {ip}"
                )));
            }
            let flags = read_u16_be(stream, ip);
            ip += 2;
            for bit in (0..16).rev() {
                if (flags & (1u16 << bit)) == 0 {
                    if ip >= bend {
                        return Err(InstallerError::LzssInvalid(format!(
                            "literal overrun at stream offset {ip}"
                        )));
                    }
                    if out.len() >= expected_uncomp_len {
                        return Err(InstallerError::LzssInvalid(
                            "decoded output exceeds declared uncompressed length".to_owned(),
                        ));
                    }
                    out.push(stream[ip]);
                    ip += 1;
                } else {
                    if bend - ip < 2 {
                        return Err(InstallerError::LzssInvalid(format!(
                            "backreference overrun at stream offset {ip}"
                        )));
                    }
                    let b0 = stream[ip];
                    let b1 = stream[ip + 1];
                    ip += 2;
                    let dist = (usize::from(b0 & 0xf8) << 5) | usize::from(b1);
                    let lc = usize::from(b0 & 7);
                    if dist == 0 {
                        if lc != 0 {
                            return Err(InstallerError::LzssInvalid(format!(
                                "unexpected end-of-block code {lc} at stream offset {ip}"
                            )));
                        }
                        got_eob = true;
                        break;
                    }
                    let mut len = lc + 3;
                    if lc == 7 {
                        loop {
                            if ip >= bend {
                                return Err(InstallerError::LzssInvalid(format!(
                                    "length-extension overrun at stream offset {ip}"
                                )));
                            }
                            let ext = stream[ip];
                            ip += 1;
                            len = len.checked_add(usize::from(ext)).ok_or_else(|| {
                                InstallerError::LzssInvalid("match length overflow".to_owned())
                            })?;
                            if ext != 0xff {
                                break;
                            }
                        }
                    }
                    if dist > out.len() {
                        return Err(InstallerError::LzssInvalid(format!(
                            "backreference distance {dist} exceeds output length {}",
                            out.len()
                        )));
                    }
                    if out.len().saturating_add(len) > expected_uncomp_len {
                        return Err(InstallerError::LzssInvalid(
                            "decoded output exceeds declared uncompressed length".to_owned(),
                        ));
                    }
                    if dist >= len {
                        let start = out.len() - dist;
                        out.extend_from_within(start..start + len);
                    } else {
                        for _ in 0..len {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    }
                }
            }
        }
        if ip != bend {
            return Err(InstallerError::LzssInvalid(format!(
                "block {blocks} ended at {ip}, expected {bend}"
            )));
        }
        blocks += 1;
    }

    if !saw_terminator || ip != limit {
        return Err(InstallerError::LzssInvalid(
            "missing or misplaced 0x0000 LZSS stream terminator".to_owned(),
        ));
    }
    if out.len() != expected_uncomp_len {
        return Err(InstallerError::LzssInvalid(format!(
            "decoded {} bytes, expected {expected_uncomp_len}",
            out.len()
        )));
    }
    Ok((out, blocks))
}

/// Validates and unpacks a Ricoh Type-2 container (header, footer, alignment
/// padding, optional variant table, packed `sum_u32_le == 0`, and LZSS stream).
pub fn unpack_container(
    data: &[u8],
) -> Result<(ContainerHeader, Vec<VariantEntry>, Vec<u8>, usize), InstallerError> {
    let header = parse_container_header(data)?;
    let footer = parse_container_footer(data)?;
    if header.model_id != footer.model_id {
        return Err(InstallerError::HeaderInvalid(format!(
            "header model ID 0x{:04x} differs from footer 0x{:04x}",
            header.model_id, footer.model_id
        )));
    }
    let packed_sum = sum_u32_le(data).map_err(|e| InstallerError::HeaderInvalid(e.to_string()))?;
    if packed_sum != 0 {
        return Err(InstallerError::PartSum32Mismatch {
            component: "packed container".to_owned(),
            expected: 0,
            actual: packed_sum,
        });
    }

    let footer_start = data.len() - CONTAINER_FOOTER_LEN;
    let variant_bytes = header.variant_count * VARIANT_ENTRY_LEN;
    let variant_start = footer_start
        .checked_sub(variant_bytes)
        .filter(|&s| s >= CONTAINER_HEADER_LEN)
        .ok_or_else(|| InstallerError::HeaderInvalid("variant table overlaps header".to_owned()))?;
    let comp_end = CONTAINER_HEADER_LEN
        .checked_add(footer.comp_len)
        .filter(|&e| e <= variant_start)
        .ok_or_else(|| {
            InstallerError::HeaderInvalid("compressed stream length out of bounds".to_owned())
        })?;
    let gap = &data[comp_end..variant_start];
    if gap.len() > 3 || gap.iter().any(|&b| b != 0) {
        return Err(InstallerError::HeaderInvalid(format!(
            "unexpected {} trailing/padding byte(s) after LZSS stream",
            gap.len()
        )));
    }

    let variants = parse_variant_table(data, variant_start, header.variant_count)?;
    let (unpacked, blocks) =
        unpack_lzss_type2(&data[CONTAINER_HEADER_LEN..comp_end], footer.uncomp_len)?;
    Ok((header, variants, unpacked, blocks))
}

fn classify_unsupported_variant(
    header: &ContainerHeader,
    data: &[u8],
    filename_hint: Option<&str>,
) -> Option<InstallerError> {
    let lower_name = header.model_name.to_ascii_lowercase();
    let lower_hint = filename_hint
        .and_then(|s| s.rsplit(['/', '\\']).next())
        .unwrap_or("")
        .to_ascii_lowercase();
    let ver = Some(format_display_version(header.version_tuple));

    if header.model_id == MODEL_ID_GR4_MONOCHROME
        || lower_name.contains("monochrome")
        || lower_name.contains("mono")
        || (release_for_model_id(header.model_id).is_none() && lower_hint.contains("mono"))
    {
        return Some(InstallerError::UnsupportedVariant {
            variant_label: "GR IV Monochrome".to_owned(),
            model_id: Some(header.model_id),
            detected_version: ver,
            size_bytes: data.len(),
            sha256: sha256_hex(data),
            reason: "GR IV Monochrome is recognized as a distinct Ricoh GR release and is not yet pinned. Only GR III v2.21, GR IIIx v1.71, and GR IV v1.21 (including unified HDF bodies) are currently supported.".to_owned(),
        });
    }

    if header.model_id == MODEL_ID_GR4_HDF
        || lower_name.contains("hdf")
        || (release_for_model_id(header.model_id).is_none() && lower_hint.contains("hdf"))
    {
        let label = if header.model_id == MODEL_ID_GR4_HDF {
            "GR IV HDF (standalone package)".to_owned()
        } else if lower_name.contains("hdf") {
            header.model_name.clone()
        } else {
            format!("{} (HDF variant)", header.model_name)
        };
        return Some(InstallerError::UnsupportedVariant {
            variant_label: label,
            model_id: Some(header.model_id),
            detected_version: ver,
            size_bytes: data.len(),
            sha256: sha256_hex(data),
            reason: "Ricoh ships unified firmware for GR III HDF (fwdc239b.bin v2.21), GR IIIx HDF (fwdc243b.bin v1.71), and GR IV HDF (fwdc248b.bin v1.21). This separate HDF-tagged package is recognized, not corrupt, and is not yet pinned — request support or download the official unified package.".to_owned(),
        });
    }

    None
}

/// Builds VA-free [`PartitionSummary`] rows and [`SafetyFenceSummary`] from a
/// parsed [`PartitionTable`].
pub fn summarize_partitions(
    unpacked: &[u8],
    table: &PartitionTable,
) -> (Vec<PartitionSummary>, SafetyFenceSummary) {
    let mut summaries = Vec::with_capacity(table.entries.len());
    for entry in &table.entries {
        let payload = &unpacked[entry.payload_offset..entry.end_offset()];
        let sum32 = sum_u32_le_padded(payload);
        summaries.push(PartitionSummary {
            tag: entry.kind.tag().to_owned(),
            policy: entry.policy,
            fenced: !entry.policy.allows_patch(),
            size_bytes: entry.payload_len,
            res_entry_count: entry.res_entry_count,
            sum32_hex: format!("0x{sum32:08x}"),
            sha256: sha256_hex(payload),
        });
    }

    let mut forbidden_policy_tags = Vec::with_capacity(PartitionKind::FORBIDDEN.len());
    let mut present_fenced_tags = Vec::new();
    let mut absent_fenced_tags = Vec::new();
    for kind in PartitionKind::FORBIDDEN {
        let tag = kind.tag().to_owned();
        forbidden_policy_tags.push(tag.clone());
        if table.get(kind).is_some() {
            present_fenced_tags.push(tag);
        } else {
            absent_fenced_tags.push(tag);
        }
    }

    let fence = SafetyFenceSummary {
        forbidden_policy_tags,
        present_fenced_tags,
        absent_fenced_tags,
        all_present_verified: true,
    };
    (summaries, fence)
}

fn verify_unpacked_against_release(
    unpacked: &[u8],
    release: &FirmwareRelease,
) -> Result<(u32, Vec<PartitionSummary>, SafetyFenceSummary), InstallerError> {
    if unpacked.len() < release.unpacked_len {
        return Err(InstallerError::Truncated {
            expected: release.unpacked_len,
            actual: unpacked.len(),
        });
    }
    if unpacked.len() != release.unpacked_len {
        return Err(InstallerError::SizeMismatch {
            component: "unpacked partition stream",
            expected: release.unpacked_len,
            actual: unpacked.len(),
        });
    }

    let tail = verify_unpacked_checksum(unpacked).map_err(|e| match e {
        FwError::ChecksumMismatch { sum } => InstallerError::PartSum32Mismatch {
            component: "unpacked partition stream".to_owned(),
            expected: 0,
            actual: sum,
        },
        FwError::TrivialTrailingChecksum => InstallerError::PartSum32Mismatch {
            component: "unpacked trailing checksum word (must be non-zero)".to_owned(),
            expected: 1,
            actual: 0,
        },
        other => InstallerError::PartitionInvalid(other.to_string()),
    })?;

    let table =
        parse_partitions(unpacked).map_err(|e| InstallerError::PartitionInvalid(e.to_string()))?;
    let manifest = release.model.manifest();
    if table.entries.len() != manifest.expected_partition_count
        || table.entries.len() != release.expected_partitions.len()
    {
        return Err(InstallerError::PartitionInvalid(format!(
            "expected {} partitions, found {}",
            manifest.expected_partition_count,
            table.entries.len()
        )));
    }
    if table.res_entries.len() != manifest.expected_res_entries as usize {
        return Err(InstallerError::PartitionInvalid(format!(
            "expected {} RES entries, found {}",
            manifest.expected_res_entries,
            table.res_entries.len()
        )));
    }
    if table.get(PartitionKind::FdrvPara).is_some() != manifest.has_fdrvpara {
        return Err(InstallerError::PartitionInvalid(
            "FDRVPARA presence does not match model manifest".to_owned(),
        ));
    }

    for (entry, exp) in table.entries.iter().zip(release.expected_partitions.iter()) {
        if entry.kind != exp.kind || entry.payload_len != exp.payload_len {
            return Err(InstallerError::PartitionInvalid(format!(
                "partition mismatch: expected {} ({} B), got {} ({} B)",
                exp.kind, exp.payload_len, entry.kind, entry.payload_len
            )));
        }
        let actual_sum = sum_u32_le_padded(&unpacked[entry.payload_offset..entry.end_offset()]);
        if actual_sum != exp.sum32 {
            return Err(InstallerError::PartSum32Mismatch {
                component: format!("partition {}", entry.kind.tag()),
                expected: exp.sum32,
                actual: actual_sum,
            });
        }
    }

    let actual_sha = sha256_hex(unpacked);
    if actual_sha != release.unpacked_sha256 {
        return Err(InstallerError::Sha256Mismatch {
            component: "unpacked partition stream",
            expected: release.unpacked_sha256.to_owned(),
            actual: actual_sha,
            detail: String::new(),
        });
    }

    let (summaries, fence) = summarize_partitions(unpacked, &table);
    Ok((tail, summaries, fence))
}

struct ReportContext {
    input_kind: FirmwareInputKind,
    zip_sha256: Option<String>,
    zip_entry_name: Option<String>,
    build_timestamp: Option<String>,
    packed_sum32_verified: bool,
    has_packed_container: bool,
    lzss_blocks: Option<usize>,
    variants: Vec<VariantEntry>,
}

fn make_report(
    release: &FirmwareRelease,
    ctx: ReportContext,
    tail: u32,
    partitions: Vec<PartitionSummary>,
    fence: SafetyFenceSummary,
) -> FirmwareVerificationReport {
    FirmwareVerificationReport {
        model: release.model,
        slug: release.slug.to_owned(),
        model_code: release.model_code.to_owned(),
        display_name: release.display_name.to_owned(),
        version: release.version.to_owned(),
        version_tuple: release.version_tuple,
        internal_version: release.internal_version.to_owned(),
        build_timestamp: ctx.build_timestamp,
        battery_model: release.battery_model.to_owned(),
        card_kind: release.card_kind.to_owned(),
        support_url: release.support_url.to_owned(),
        applicable_models: release.applicable_models.to_owned(),
        hdf_unified: release.hdf_unified,
        hdf_note: release.hdf_note.to_owned(),
        input_kind: ctx.input_kind,
        has_packed_container: ctx.has_packed_container,
        zip_sha256: ctx.zip_sha256,
        zip_entry_name: ctx.zip_entry_name,
        packed_filename: release.packed_filename.to_owned(),
        packed_len: release.packed_len,
        packed_sha256: release.packed_sha256.to_owned(),
        packed_sum32_verified: ctx.packed_sum32_verified,
        unpacked_len: release.unpacked_len,
        unpacked_sha256: release.unpacked_sha256.to_owned(),
        unpacked_trailing_checksum_hex: format!("0x{tail:08x}"),
        unpacked_sum32_verified: true,
        lzss_blocks: ctx.lzss_blocks,
        variants: ctx.variants,
        partitions,
        fence,
    }
}

fn has_footer_marker_for(data: &[u8], model_id: u16) -> bool {
    if data.len() < CONTAINER_FOOTER_LEN {
        return false;
    }
    let off = data.len() - CONTAINER_FOOTER_LEN;
    read_u16_le(data, off) == model_id
        && read_u16_le(data, off + 2) == model_id
        && read_u32_le(data, off + 4) == CONTAINER_MARKER
}

fn verify_packed_bytes(
    packed: Vec<u8>,
    filename_hint: Option<&str>,
    expected_model: Option<CameraModel>,
    input_kind: FirmwareInputKind,
    zip_sha256: Option<String>,
    zip_entry_name: Option<String>,
) -> Result<VerifiedFirmware, InstallerError> {
    if packed.len() > MAX_PACKED_LEN {
        return Err(InstallerError::SizeMismatch {
            component: "packed firmware container",
            expected: MAX_PACKED_LEN,
            actual: packed.len(),
        });
    }

    // If the file matches a known release's exact packed size and carries either
    // the Ricoh header magic or that release's footer marker, detect a 1-bit flip
    // anywhere (even in byte 0, model ID, or version tuple) as E_FW_SHA256_MISMATCH.
    if let Some(size_rel) = SUPPORTED_RELEASES
        .iter()
        .find(|r| r.packed_len == packed.len())
    {
        let looks_ricoh = packed.starts_with(CONTAINER_MAGIC)
            || has_footer_marker_for(&packed, size_rel.model_id);
        if looks_ricoh {
            let sum_ok = sum_u32_le(&packed).is_ok_and(|s| s == 0);
            if !sum_ok {
                let actual_sha = sha256_hex(&packed);
                let actual_sum = sum_u32_le(&packed).unwrap_or(0);
                return Err(InstallerError::Sha256Mismatch {
                    component: "packed firmware container",
                    expected: size_rel.packed_sha256.to_owned(),
                    actual: actual_sha,
                    detail: format!(" (packed sum32=0x{actual_sum:08x}, expected 0x00000000)"),
                });
            }
        }
    }

    let header = parse_container_header(&packed)?;
    if let Some(variant_err) = classify_unsupported_variant(&header, &packed, filename_hint) {
        return Err(variant_err);
    }

    let release = release_for_model_id(header.model_id).ok_or_else(|| {
        if header.model_name.to_ascii_uppercase().starts_with("GR") {
            InstallerError::UnsupportedVariant {
                variant_label: header.model_name.clone(),
                model_id: Some(header.model_id),
                detected_version: Some(format_display_version(header.version_tuple)),
                size_bytes: packed.len(),
                sha256: sha256_hex(&packed),
                reason: "This Ricoh GR model is not in the pinned GR III / GR IIIx / GR IV registry."
                    .to_owned(),
            }
        } else {
            InstallerError::NotGrFirmware(format!(
                "recognized Ricoh header for {:?} (model ID 0x{:04x}), not a supported GR III / GR IIIx / GR IV",
                header.model_name, header.model_id
            ))
        }
    })?;

    if let Some(exp) = expected_model {
        if exp != release.model {
            return Err(InstallerError::ModelMismatch {
                expected: exp,
                detected: release.model,
                detected_version: format_display_version(header.version_tuple),
            });
        }
    }

    let footer_ok = parse_container_footer(&packed).is_ok_and(|f| f.model_id == header.model_id);
    let packed_sum = sum_u32_le(&packed).ok();

    if header.version_tuple != release.version_tuple {
        if footer_ok && packed_sum == Some(0) {
            return Err(InstallerError::UnsupportedVersion {
                model: release.model,
                detected_version: format_display_version(header.version_tuple),
                detected_internal: format_internal_version(header.version_tuple),
                supported_version: release.version.to_owned(),
                size_bytes: packed.len(),
                sha256: sha256_hex(&packed),
            });
        }
        return Err(InstallerError::PartSum32Mismatch {
            component: "packed container".to_owned(),
            expected: 0,
            actual: packed_sum.unwrap_or(u32::MAX),
        });
    }

    if packed.len() < release.packed_len {
        return Err(InstallerError::Truncated {
            expected: release.packed_len,
            actual: packed.len(),
        });
    }
    if packed.len() != release.packed_len {
        return Err(InstallerError::SizeMismatch {
            component: "packed firmware container",
            expected: release.packed_len,
            actual: packed.len(),
        });
    }

    let actual_packed_sha = sha256_hex(&packed);
    if actual_packed_sha != release.packed_sha256 {
        let detail = match packed_sum {
            Some(s) if s != 0 => format!(" (packed sum32=0x{s:08x}, expected 0x00000000)"),
            _ => String::new(),
        };
        return Err(InstallerError::Sha256Mismatch {
            component: "packed firmware container",
            expected: release.packed_sha256.to_owned(),
            actual: actual_packed_sha,
            detail,
        });
    }

    if header.exif_model_id != release.exif_model_id {
        return Err(InstallerError::HeaderInvalid(format!(
            "EXIF model ID mismatch: expected 0x{:x}, got 0x{:x}",
            release.exif_model_id, header.exif_model_id
        )));
    }

    let (hdr, variants, unpacked, blocks) = unpack_container(&packed)?;
    let (tail, partitions, fence) = verify_unpacked_against_release(&unpacked, release)?;
    let report = make_report(
        release,
        ReportContext {
            input_kind,
            zip_sha256,
            zip_entry_name,
            build_timestamp: Some(hdr.build_timestamp),
            packed_sum32_verified: true,
            has_packed_container: true,
            lzss_blocks: Some(blocks),
            variants,
        },
        tail,
        partitions,
        fence,
    );
    Ok(VerifiedFirmware {
        report,
        packed_bytes: Some(packed),
        unpacked_bytes: unpacked,
    })
}

fn looks_like_unpacked_stream(data: &[u8]) -> bool {
    if data.starts_with(b"BOOTPARA") {
        return true;
    }
    // Catch a 1-bit flip inside the leading BOOTPARA tag on an exact-size image.
    SUPPORTED_RELEASES
        .iter()
        .any(|r| r.unpacked_len == data.len())
        && data.get(0x58..0x60) == Some(b"DRAMPARA".as_slice())
}

fn verify_unpacked_input(
    data: &[u8],
    expected_model: Option<CameraModel>,
) -> Result<VerifiedFirmware, InstallerError> {
    if data.len() > MAX_RICOH_UNPACKED_LEN {
        return Err(InstallerError::SizeMismatch {
            component: "unpacked partition stream",
            expected: MAX_RICOH_UNPACKED_LEN,
            actual: data.len(),
        });
    }

    let release = if let Some(m) = expected_model {
        // If the user dropped a valid unmodified unpacked image of a different
        // supported body, surface E_FW_MODEL_MISMATCH cleanly.
        let sha = sha256_hex(data);
        if let Some(other) = SUPPORTED_RELEASES
            .iter()
            .find(|r| r.unpacked_len == data.len() && r.unpacked_sha256 == sha)
        {
            if other.model != m {
                return Err(InstallerError::ModelMismatch {
                    expected: m,
                    detected: other.model,
                    detected_version: other.version.to_owned(),
                });
            }
        }
        release_for_model(m)
    } else if data.len() == SUPPORTED_RELEASES[2].unpacked_len {
        &SUPPORTED_RELEASES[2]
    } else if data.len() == SUPPORTED_RELEASES[0].unpacked_len {
        let sha = sha256_hex(data);
        if sha == SUPPORTED_RELEASES[1].unpacked_sha256 {
            &SUPPORTED_RELEASES[1]
        } else if sha == SUPPORTED_RELEASES[0].unpacked_sha256 {
            &SUPPORTED_RELEASES[0]
        } else {
            // Check global sum32 first, then distinguish GR III vs GR IIIx by SRIC sum32.
            if let Ok(table) = parse_partitions(data) {
                if let Some(sric) = table.get(PartitionKind::Sric) {
                    let s = sum_u32_le_padded(&data[sric.payload_offset..sric.end_offset()]);
                    if s == GR3X_PARTITIONS[8].sum32 {
                        &SUPPORTED_RELEASES[1]
                    } else {
                        &SUPPORTED_RELEASES[0]
                    }
                } else {
                    &SUPPORTED_RELEASES[0]
                }
            } else {
                &SUPPORTED_RELEASES[0]
            }
        }
    } else if data.len() < SUPPORTED_RELEASES[0].unpacked_len {
        return Err(InstallerError::Truncated {
            expected: SUPPORTED_RELEASES[0].unpacked_len,
            actual: data.len(),
        });
    } else {
        return Err(InstallerError::SizeMismatch {
            component: "unpacked partition stream",
            expected: SUPPORTED_RELEASES[0].unpacked_len,
            actual: data.len(),
        });
    };

    let (tail, partitions, fence) = verify_unpacked_against_release(data, release)?;
    let report = make_report(
        release,
        ReportContext {
            input_kind: FirmwareInputKind::UnpackedStream,
            zip_sha256: None,
            zip_entry_name: None,
            build_timestamp: None,
            packed_sum32_verified: false,
            has_packed_container: false,
            lzss_blocks: None,
            variants: Vec::new(),
        },
        tail,
        partitions,
        fence,
    );
    Ok(VerifiedFirmware {
        report,
        packed_bytes: None,
        unpacked_bytes: data.to_vec(),
    })
}

fn has_trailing_eocd(data: &[u8]) -> bool {
    data.len() >= 22 && &data[data.len() - 22..data.len() - 18] == b"PK\x05\x06"
}

fn verify_zip_input(
    data: &[u8],
    filename_hint: Option<&str>,
    expected_model: Option<CameraModel>,
) -> Result<VerifiedFirmware, InstallerError> {
    if data.len() > MAX_PACKED_LEN {
        return Err(InstallerError::SizeMismatch {
            component: "firmware ZIP archive",
            expected: MAX_PACKED_LEN,
            actual: data.len(),
        });
    }

    let zip_sha = sha256_hex(data);
    let exact_size_rel = SUPPORTED_RELEASES.iter().find(|r| r.zip_len == data.len());
    let is_official_zip = exact_size_rel.is_some_and(|r| r.zip_sha256 == zip_sha);

    if let Some(rel) = exact_size_rel {
        if !is_official_zip {
            return Err(InstallerError::Sha256Mismatch {
                component: "official firmware ZIP archive",
                expected: rel.zip_sha256.to_owned(),
                actual: zip_sha,
                detail: String::new(),
            });
        }
    }

    let entries = list_zip_entries(data)?;
    let bin_entries: Vec<_> = entries
        .iter()
        .filter(|e| {
            !e.is_dir
                && !e.name.starts_with("__MACOSX/")
                && e.name.rsplit('/').next().is_some_and(|b| {
                    !b.starts_with("._") && b.to_ascii_lowercase().ends_with(".bin")
                })
        })
        .collect();

    if bin_entries.is_empty() {
        return Err(InstallerError::ZipInvalid(
            "ZIP archive does not contain a firmware .bin file (expected fwdc239b.bin, fwdc243b.bin, or fwdc248b.bin)".to_owned(),
        ));
    }
    if bin_entries.len() > 1 {
        return Err(InstallerError::ZipInvalid(format!(
            "ZIP archive contains {} .bin files; extract the single official fwdc*.bin and try again",
            bin_entries.len()
        )));
    }

    let entry = bin_entries[0];
    let packed = extract_zip_entry(data, entry, MAX_PACKED_LEN)?;
    let hint = filename_hint.or(Some(entry.name.as_str()));
    let kind = if is_official_zip {
        FirmwareInputKind::OfficialZip
    } else {
        FirmwareInputKind::ZipArchive
    };
    verify_packed_bytes(
        packed,
        hint,
        expected_model,
        kind,
        Some(zip_sha),
        Some(entry.name.clone()),
    )
}

/// Verifies a user-supplied official Ricoh `.zip`, packed `fwdc*.bin`, or
/// unpacked partition stream (`gr*_full.bin`) completely in memory.
pub fn verify_firmware_input(
    data: &[u8],
    filename_hint: Option<&str>,
    expected_model: Option<CameraModel>,
) -> Result<VerifiedFirmware, InstallerError> {
    if data.is_empty() {
        return Err(InstallerError::Truncated {
            expected: CONTAINER_HEADER_LEN + CONTAINER_FOOTER_LEN,
            actual: 0,
        });
    }

    let matches_official_zip_tail =
        SUPPORTED_RELEASES.iter().any(|r| r.zip_len == data.len()) && has_trailing_eocd(data);
    if looks_like_zip(data) || matches_official_zip_tail {
        return verify_zip_input(data, filename_hint, expected_model);
    }

    let matches_packed_footer = SUPPORTED_RELEASES
        .iter()
        .any(|r| r.packed_len == data.len() && has_footer_marker_for(data, r.model_id));
    if data.starts_with(CONTAINER_MAGIC) || matches_packed_footer {
        return verify_packed_bytes(
            data.to_vec(),
            filename_hint,
            expected_model,
            FirmwareInputKind::PackedBin,
            None,
            None,
        );
    }

    if looks_like_unpacked_stream(data) {
        return verify_unpacked_input(data, expected_model);
    }

    if data.len() < CONTAINER_HEADER_LEN + CONTAINER_FOOTER_LEN
        && (data.starts_with(b"RICOH") || data.starts_with(b"PK"))
    {
        return Err(InstallerError::Truncated {
            expected: CONTAINER_HEADER_LEN + CONTAINER_FOOTER_LEN,
            actual: data.len(),
        });
    }

    Err(InstallerError::NotGrFirmware(
        "not a recognized Ricoh GR firmware file (expected official .zip or fwdc239b.bin / fwdc243b.bin / fwdc248b.bin)".to_owned(),
    ))
}

/// Converts a [`verify_firmware_input`] result into a structured, non-PII
/// [`FirmwareInspection`] (plus the verified packed bytes when available).
pub fn inspect_firmware_input(
    data: &[u8],
    filename_hint: Option<&str>,
    expected_model: Option<CameraModel>,
) -> (FirmwareInspection, Option<Vec<u8>>) {
    match verify_firmware_input(data, filename_hint, expected_model) {
        Ok(verified) => (
            FirmwareInspection::Verified {
                error_code: DiagnosticErrorCode::None,
                report: Box::new(verified.report),
            },
            verified.packed_bytes,
        ),
        Err(err) => {
            let code = err.diagnostic_code();
            let message = err.to_string();
            let inspection = match err {
                InstallerError::ModelMismatch {
                    expected,
                    detected,
                    detected_version,
                } => {
                    let rel = release_for_model(detected);
                    FirmwareInspection::ModelMismatch {
                        error_code: code,
                        expected_model: expected,
                        detected_model: detected,
                        detected_slug: rel.slug.to_owned(),
                        detected_display_name: rel.display_name.to_owned(),
                        detected_version,
                        message,
                    }
                }
                InstallerError::UnsupportedVersion {
                    model,
                    detected_version,
                    detected_internal,
                    supported_version,
                    size_bytes,
                    sha256,
                } => {
                    let support_report = format!(
                        "gr_app_version: {APP_VERSION}\nstatus: {code}\nmodel: {} ({})\ndetected_version: {detected_version}\ndetected_internal: {detected_internal}\nsupported_version: {supported_version}\nsize_bytes: {size_bytes}\nsha256: {sha256}",
                        model.display_name(),
                        model.code()
                    );
                    FirmwareInspection::UnsupportedVersion {
                        error_code: code,
                        model,
                        display_name: model.display_name().to_owned(),
                        detected_version,
                        detected_internal,
                        supported_version,
                        size_bytes,
                        sha256,
                        support_report,
                        message,
                    }
                }
                InstallerError::UnsupportedVariant {
                    variant_label,
                    model_id,
                    detected_version,
                    size_bytes,
                    sha256,
                    ..
                } => {
                    let mid_str = model_id
                        .map(|m| format!("0x{m:04x}"))
                        .unwrap_or_else(|| "unknown".to_owned());
                    let ver_str = detected_version.as_deref().unwrap_or("unknown");
                    let support_report = format!(
                        "gr_app_version: {APP_VERSION}\nstatus: {code}\nvariant: {variant_label}\nmodel_id: {mid_str}\ndetected_version: {ver_str}\nsize_bytes: {size_bytes}\nsha256: {sha256}"
                    );
                    FirmwareInspection::UnsupportedVariant {
                        error_code: code,
                        variant_label,
                        model_id,
                        detected_version,
                        size_bytes,
                        sha256,
                        support_report,
                        message,
                    }
                }
                _ => FirmwareInspection::Error {
                    error_code: code,
                    message,
                },
            };
            (inspection, None)
        }
    }
}
