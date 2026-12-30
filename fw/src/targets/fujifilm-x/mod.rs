//! Isolated Fujifilm X target-family read-only firmware inspector
//! (`fujifilm-x100vi` X100VI, `fujifilm-x-t30-iii` X-T30 III, `fujifilm-xf23f2`
//! XF 23mm f/2 R WR, and `fujifilm-xc15-45` XC 15-45mm f/3.5-5.6 OIS PZ).
//!
//! All Fujifilm targets operate under [`SupportTier::TetherAndSimOnly`] and
//! [`FUJIFILM_FLASH_SAFETY_POLICY`]:
//! - Zero writes to body flash, lens MCU flash, or factory service calibration.
//! - Zero firmware unpacking, patching, repacking, signing, or flashing; zero
//!   decryption or signing keys are embedded, and no raw signature bytes are
//!   emitted in inspection reports.
//! - `FPUPDATE.DAT`, `FWUP*.DAT`, `XF*.DAT`, `GF*.DAT`, and `XC*.DAT` packages
//!   are strictly blocked from SD-root staging; trial-pack staging fails closed
//!   with [`InstallerError::UnsupportedForTarget`].
//! - Two byte-verified public `.DAT` container families are parsed and
//!   validated strictly in read-only mode (header-first, regardless of `.DAT`
//!   filename, failing closed on truncation, overflow, overlapping segments,
//!   checksum tamper, or malformed trailers):
//!   1. **Body `.DAT` (`type=4` EXR II / X-Processor Pro, `type=6` X-Processor
//!      4, `type=8` X-Processor 5):** 32 × 16-byte ASCII-hex 8-char model IDs
//!      (`0x004..0x204`), BCD version (`0x204`, `0x208`), `b ^ 0xFF` bitwise-NOT
//!      payload transform on `image`/`table`/`trailer` (raw `seg_a`/`seg_b`),
//!      one's-complement byte-sum checksums (`(~sum) & 0xFFFF_FFFF`), in-place
//!      zero-allocation Method-4 LZ77 stream framing recognition, `type=8`
//!      strict canonical ASN.1 DER 256-bit ECDSA signature trailer parsing
//!      (72 B observed on official X-Processor 5 bodies; `8..=72` B canonical
//!      DER accepted; reported signed-but-unencrypted and not cryptographically
//!      verified), and 64 KiB `>= 7.90 b/B` high-entropy window accounting
//!      (distinguishing Method-4 LZ77 and CRC-verified gzip members from
//!      unaccounted opaque sub-regions without fabricating decryption).
//!   2. **X-mount lens `.DAT` (`type=4` subkind `2` gen-1, `type=5` subkind `4`
//!      ARM Cortex-M):** raw, non-inverted, unsigned plaintext containers
//!      (including official XC lenses shipped under `XFUP####.DAT`), NUL-padded
//!      ASCII-hex `LX*` model ID, `0x200`-byte inner header at `0x25c..0x45c`
//!      (model tag at `0x260..0x26c`, `fw_len` at `0x270`, mirrored checksum at
//!      `0x274`, flash base at `0x278`), and MCU flash image at `0x45c`.
//! - Payloads without recognized Fujifilm `.DAT` outer-header framing stay on
//!   format-agnostic [`InspectionStatus::ReadOnlyStructuralInspection`] (size,
//!   alignment, SHA-256, printable ASCII preview, 4,096-byte Shannon entropy)
//!   with zero unverified header offsets assumed and never claim checksum
//!   verification. Callers requiring strict container parsing can invoke
//!   [`parse_fujifilm_dat_container`] directly.

use super::{
    compute_structural_summary, shannon_entropy, InspectionPayload, InspectionStatus,
    MultiCameraInspection, SafetyTierSummary, VendorInspectionDetail,
};
use crate::catalog::{
    CameraTargetDescriptor, CameraTargetId, CapabilitySet, SupportTier, TargetKind, VendorId,
    FUJIFILM_FLASH_SAFETY_POLICY,
};
use crate::error::InstallerError;
use flate2::bufread::GzDecoder;
use serde::{Deserialize, Serialize};
use std::io::{self, BufRead, Read};

/// Hard upper bound for a Fujifilm `.DAT` container (128 MiB; official
/// X-Processor 5 `type=8` bodies are ~104–106 MiB).
pub const MAX_FUJIFILM_DAT_LEN: usize = 128 * 1024 * 1024;
/// Offset of the 512-byte ASCII-hex model ID table in the outer header.
pub const FUJIFILM_MODEL_TABLE_OFFSET: usize = 0x004;
/// Length of the ASCII-hex model ID table (`32 * 16` bytes).
pub const FUJIFILM_MODEL_TABLE_LEN: usize = 0x200;
/// Number of model ID slots in the outer header.
pub const FUJIFILM_MODEL_SLOT_COUNT: usize = 32;
/// Decoded ASCII character width of each standard body model ID slot.
pub const FUJIFILM_MODEL_SLOT_CHARS: usize = 8;
/// Length of the common outer header (`type` + model ID table + BCD major/minor).
pub const FUJIFILM_COMMON_HEADER_LEN: usize = 0x20c;
/// Payload base offset for `type=4` body `.DAT` containers.
pub const FUJIFILM_TYPE4_BODY_BASE: usize = 0x25c;
/// Payload base offset for `type=6` body `.DAT` containers.
pub const FUJIFILM_TYPE6_BODY_BASE: usize = 0x274;
/// Payload base offset for `type=8` (X-Processor 5) body `.DAT` containers.
pub const FUJIFILM_TYPE8_BODY_BASE: usize = 0x2bc;
/// Outer payload base offset (start of `0x200`-byte inner header) for lens `.DAT`s.
pub const FUJIFILM_LENS_OUTER_BASE: usize = 0x25c;
/// Length of the Fujinon lens inner header (`0x25c..0x45c`).
pub const FUJIFILM_LENS_INNER_HEADER_LEN: usize = 0x200;
/// MCU flash image offset for `type=4/5` lens `.DAT` containers.
pub const FUJIFILM_LENS_FW_BASE: usize = FUJIFILM_LENS_OUTER_BASE + FUJIFILM_LENS_INNER_HEADER_LEN;
/// Length of the 20-byte Method-4 LZ77 stream header.
pub const FUJIFILM_METHOD4_HEADER_LEN: usize = 20;
/// Fixed page size (`0x4000` = 16 KiB) in Method-4 LZ77 stream headers.
pub const FUJIFILM_METHOD4_PAGE_SIZE: u32 = 0x4000;
/// Method identifier (`4`) in Method-4 LZ77 stream headers.
pub const FUJIFILM_METHOD4_ID: u32 = 4;
/// Minimum byte length of a canonical ASN.1 DER `SEQUENCE { INTEGER, INTEGER }`.
pub const FUJIFILM_DER_SIG_MIN_LEN: usize = 8;
/// Maximum byte length of a canonical ASN.1 DER 256-bit ECDSA signature trailer
/// (72 B observed on official X-Processor 5 `type=8` bodies).
pub const FUJIFILM_DER_SIG_MAX_LEN: usize = 72;
/// Fixed `base`-relative window size (64 KiB) for high-entropy accounting.
pub const FUJIFILM_HIGH_ENTROPY_WINDOW_BYTES: usize = 0x10000;
/// High-entropy threshold scaled by `10_000` (`79_000` = `7.9000` bits/byte).
pub const FUJIFILM_HIGH_ENTROPY_THRESHOLD_X10000: u32 = 79_000;
/// Maximum Method-4 LZ77 streams emitted inline in a body report.
pub const FUJIFILM_MAX_METHOD4_STREAMS: usize = 64;
/// Maximum contiguous high-entropy regions emitted inline in a container report.
pub const FUJIFILM_MAX_HIGH_ENTROPY_REGIONS: usize = 32;

const HIGH_ENTROPY_THRESHOLD: f64 = 7.90;
const MIN_SMALL_PAYLOAD_ENTROPY_BYTES: usize = 256;
const MIN_FRAMING_PROBE_BYTES: usize = 16;
const MIN_MODEL_TABLE_HEX_BYTES: usize =
    (FUJIFILM_MODEL_SLOT_COUNT - 1) * FUJIFILM_MODEL_SLOT_CHARS * 2 + 2;
const EMPTY_MODEL_SLOT: &[u8; 8] = b"00000000";
const ABSENT_SEGMENT_SENTINEL: u32 = 0xffff_ffff;
const SUBKIND_BODY: u32 = 1;
const SUBKIND_LENS_GEN1: u32 = 2;
const SUBKIND_LENS_CORTEX_M: u32 = 4;
const MAX_M4_UNPACKED_BYTES: usize = 256 * 1024 * 1024;
const MAX_FAILED_M4_TOKENS: usize = 1_000_000;
const MAX_GZIP_PROBES: usize = 64;
const MAX_GZIP_STREAMS: usize = 16;
const MAX_GZIP_DECOMP_BYTES: usize = 128 * 1024 * 1024;
const GZIP_LOOKBACK_BYTES: usize = 4 * FUJIFILM_HIGH_ENTROPY_WINDOW_BYTES;
const GZIP_IO_BUF_BYTES: usize = 16 * 1024;
/// Bitwise-NOT of `(page_sz = 0x4000u32 LE, method = 4u32 LE)`.
const METHOD4_MARKER_INV: [u8; 8] = [0xff, 0xbf, 0xff, 0xff, 0xfb, 0xff, 0xff, 0xff];

/// Package classification for Fujifilm `.DAT` firmware files (derived from the
/// verified container header when present, otherwise from the `.DAT` filename).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FujifilmPackageKind {
    /// Body firmware package (`FPUPDATE.DAT` / `FWUP*.DAT`, or `type=4/6/8` body header).
    BodyFpUpdateDat,
    /// Fujinon XF X-mount interchangeable-lens package.
    XfLensDat,
    /// Fujinon XC X-mount interchangeable-lens package (note official XC
    /// updates also ship under `XFUP####.DAT` filenames).
    XcLensDat,
    /// Fujinon X-mount interchangeable-lens package whose series (`XF` vs `XC`)
    /// is not narrowed (e.g. headerless `XFUP####.DAT` or uncataloged `LX*` ID).
    XMountLensDat,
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
            Self::XMountLensDat => "fujifilm_x_mount_lens_dat",
            Self::GfLensDat => "fujifilm_gf_lens_dat",
            Self::GenericDat => "fujifilm_generic_dat",
        }
    }

    pub const fn mount_label(self) -> &'static str {
        match self {
            Self::GfLensDat => "Fujifilm G",
            Self::XfLensDat | Self::XcLensDat | Self::XMountLensDat => "Fujifilm X",
            Self::BodyFpUpdateDat | Self::GenericDat => "Fujifilm X / Fixed",
        }
    }

    /// Classifies a `.DAT` filename when no verified container header is present.
    ///
    /// Official Fujifilm `XFUP####.DAT` packages are shared across both `XF`
    /// and `XC` X-mount lenses (e.g. XC 15-45mm ships as `XFUP0029.DAT`,
    /// `XFUP0036.DAT`, and `XFUP0066.DAT`), so `xfup*` maps to
    /// [`Self::XMountLensDat`] rather than [`Self::XfLensDat`].
    pub fn from_filename(name: &str) -> Option<Self> {
        let lower = name.to_ascii_lowercase();
        if !lower.ends_with(".dat") {
            return None;
        }
        if lower == "fpupdate.dat" || lower.starts_with("fwup") {
            Some(Self::BodyFpUpdateDat)
        } else if lower.starts_with("xfup") {
            Some(Self::XMountLensDat)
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
            Self::XMountLensDat => target.kind.is_lens(),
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

/// Byte-level payload encoding transform used by a Fujifilm `.DAT` container.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FujifilmPayloadTransform {
    /// Bitwise-NOT (`b ^ 0xFF`) on body `image`/`table`/`trailer` segments;
    /// trailing `seg_a`/`seg_b` metadata segments stay raw. Not encryption.
    BitwiseNotXorFf,
    /// Raw, non-inverted plaintext (all verified `type=4/5` X-mount lenses).
    RawPlaintext,
}

impl FujifilmPayloadTransform {
    pub const fn label(self) -> &'static str {
        match self {
            Self::BitwiseNotXorFf => "bitwise-NOT (b ^ 0xFF; not encryption)",
            Self::RawPlaintext => "raw plaintext (non-inverted)",
        }
    }
}

/// Honest digital-signature status (never claims cryptographic verification
/// because no vendor public keys are embedded).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FujifilmSignatureStatus {
    /// `type=8` EOF trailer parsed cleanly as strict canonical ASN.1 DER
    /// `SEQUENCE { INTEGER(r), INTEGER(s) }` (256-bit ECDSA shape); not
    /// cryptographically verified here (no public key embedded).
    Asn1DerEcdsaP256PresentUnverified,
    /// Unsigned container (`0` trailing bytes after the last checksummed segment).
    Unsigned,
}

/// Honest encryption/entropy assessment separating container signing and
/// bitwise-NOT obfuscation from whole-payload encryption and opaque sub-regions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FujifilmEncryptionStatus {
    /// Not whole-payload encrypted; zero `>= 7.90 b/B` windows remain outside
    /// validated Method-4 LZ77 or CRC-verified gzip streams.
    Unencrypted,
    /// Not whole-payload encrypted, but contains one or more localized
    /// `>= 7.90 b/B` sub-regions outside recognized compressed streams
    /// (opaque/unidentified; no decryption attempted).
    UnencryptedWithOpaqueHighEntropyRegions,
    /// All (or the majority, with no recognized compressed streams) of the
    /// scanned payload windows are `>= 7.90 b/B` outside recognized compressed
    /// streams; cannot confirm plaintext (opaque/encrypted or unknown codec).
    UniformHighEntropyUnaccounted,
}

impl FujifilmEncryptionStatus {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Unencrypted => "unencrypted (no unaccounted >= 7.90 b/B regions)",
            Self::UnencryptedWithOpaqueHighEntropyRegions => {
                "not whole-payload encrypted; contains embedded unaccounted >= 7.90 b/B sub-region(s) (not decrypted)"
            }
            Self::UniformHighEntropyUnaccounted => {
                "unaccounted uniform high-entropy payload (>= 7.90 b/B outside recognized compressed streams; not decrypted)"
            }
        }
    }

    pub const fn is_whole_payload_unencrypted(self) -> bool {
        matches!(
            self,
            Self::Unencrypted | Self::UnencryptedWithOpaqueHighEntropyRegions
        )
    }

    pub const fn has_unaccounted_high_entropy(self) -> bool {
        !matches!(self, Self::Unencrypted)
    }
}

/// Classification of a `>= 7.90 b/B` window span inside a Fujifilm `.DAT`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FujifilmHighEntropyOrigin {
    /// Strictly contained inside a framing-validated Method-4 LZ77 stream.
    InsideMethod4Lz77,
    /// Strictly contained inside a CRC-32-verified RFC 1952 gzip member.
    InsideVerifiedGzip,
    /// Outside all recognized Method-4 LZ77 and verified gzip streams.
    UnaccountedOutsideCompressed,
}

/// Read-only integrity verification outcome for a Fujifilm `.DAT` payload.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FujifilmIntegrityStatus {
    /// Byte-verified Fujifilm `.DAT` header, all one's-complement segment
    /// checksums passed, and (for `type=8`) strict ASN.1 DER trailer parsed.
    OnesComplementChecksumsVerifiedReadOnly,
    /// No recognized Fujifilm `.DAT` header framing matched; only
    /// format-agnostic byte/entropy metrics were computed.
    #[default]
    StructuralOnlyUnrecognizedHeader,
}

/// Verified lens MCU generation inferred from `(container_type, subkind)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FujifilmLensMcuClass {
    /// `type=4`, `subkind=2` (gen-1 lens, exact ISA unconfirmed).
    Gen1UnconfirmedIsa,
    /// `type=5`, `subkind=4` (ARM Cortex-M family, exact sub-core unpinned).
    ArmCortexM,
}

/// One verified one's-complement byte-sum segment (`(~sum) & 0xFFFF_FFFF`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FujifilmSegmentChecksum {
    pub name: String,
    pub stored_at_offset: usize,
    pub file_offset: usize,
    pub size_bytes: usize,
    pub inverted_xor_ff: bool,
    pub stored_checksum_hex: String,
    pub verified: bool,
}

/// One framing-validated Method-4 LZ77 stream inside an inverted body image
/// (inspected in place with zero output allocation and zero unpacking).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FujifilmMethod4Stream {
    pub index: usize,
    pub rel_offset: usize,
    pub file_offset: usize,
    pub packed_bytes: usize,
    pub unpacked_bytes: usize,
    pub pages: u32,
    pub page_size_bytes: u32,
}

/// Structural metadata for a `type=8` strict canonical ASN.1 DER 256-bit ECDSA
/// signature trailer (raw signature bytes are intentionally omitted).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FujifilmDerSignatureTrailer {
    pub offset_bytes: usize,
    pub len_bytes: usize,
    pub sequence_len_bytes: usize,
    pub r_len_bytes: usize,
    pub s_len_bytes: usize,
    pub r_leading_zero_pad: bool,
    pub s_leading_zero_pad: bool,
    /// Always `false`: no vendor public key is embedded in `gr-fw`.
    pub cryptographically_verified: bool,
}

/// Contiguous run of `>= 7.90 b/B` windows sharing the same origin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FujifilmHighEntropyRegion {
    pub rel_offset: usize,
    pub file_offset: usize,
    pub len_bytes: usize,
    pub window_count: usize,
    /// Mean Shannon entropy scaled by `10_000` (e.g. `79_975` = `7.9975 b/B`).
    pub mean_entropy_x10000: u32,
    pub origin: FujifilmHighEntropyOrigin,
}

/// Summary of `base`-relative `>= 7.90 b/B` high-entropy window accounting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FujifilmHighEntropySummary {
    pub scan_base_offset: usize,
    pub window_size_bytes: usize,
    pub threshold_x10000: u32,
    pub total_windows: usize,
    pub max_window_entropy_x10000: u32,
    pub high_entropy_windows: usize,
    pub accounted_method4_windows: usize,
    pub accounted_gzip_windows: usize,
    pub unaccounted_windows: usize,
    pub unaccounted_bytes: usize,
    pub regions: Vec<FujifilmHighEntropyRegion>,
    pub regions_truncated: bool,
}

/// Byte-verified read-only report for a Fujifilm `type=4/6/8` body `.DAT`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FujifilmBodyDatReport {
    pub container_type: u32,
    pub subkind: u32,
    pub header_extra_u32: Option<[u32; 2]>,
    pub model_ids: Vec<String>,
    pub known_model_label: Option<String>,
    pub version_major_bcd_hex: String,
    pub version_minor_bcd_hex: String,
    pub version_display: String,
    pub payload_base_offset: usize,
    pub image_size_bytes: usize,
    pub payload_transform: FujifilmPayloadTransform,
    pub payload_transform_label: String,
    pub signed: bool,
    pub whole_payload_unencrypted: bool,
    pub encryption_status: FujifilmEncryptionStatus,
    pub encryption_status_label: String,
    pub signature_status: FujifilmSignatureStatus,
    pub signature_trailer: Option<FujifilmDerSignatureTrailer>,
    pub checksums_verified: usize,
    pub segments: Vec<FujifilmSegmentChecksum>,
    pub method4_stream_count: usize,
    pub method4_streams: Vec<FujifilmMethod4Stream>,
    pub method4_streams_truncated: bool,
    pub high_entropy: FujifilmHighEntropySummary,
    pub safety_status: String,
}

/// Byte-verified read-only report for a Fujinon `type=4/5` raw plaintext lens `.DAT`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FujifilmLensDatReport {
    pub container_type: u32,
    pub subkind: u32,
    pub mcu_class: FujifilmLensMcuClass,
    pub model_ids: Vec<String>,
    pub inner_header_tag: u32,
    pub inner_model_tag: String,
    pub known_lens_name: Option<String>,
    pub version_major_bcd_hex: String,
    pub version_minor_bcd_hex: String,
    pub version_display: String,
    pub outer_payload_offset: usize,
    pub firmware_offset: usize,
    pub firmware_size_bytes: usize,
    pub flash_base: u32,
    pub flash_base_hex: String,
    pub inner_checksum_matches_outer: bool,
    pub payload_transform: FujifilmPayloadTransform,
    pub payload_transform_label: String,
    pub signed: bool,
    pub whole_payload_unencrypted: bool,
    pub encryption_status: FujifilmEncryptionStatus,
    pub encryption_status_label: String,
    pub signature_status: FujifilmSignatureStatus,
    pub checksums_verified: usize,
    pub segments: Vec<FujifilmSegmentChecksum>,
    pub high_entropy: FujifilmHighEntropySummary,
    pub safety_status: String,
}

/// Parsed byte-verified Fujifilm `.DAT` container metadata attached to
/// [`FujifilmPackageSummary`] when recognized outer-header framing is present.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "container_kind", rename_all = "snake_case")]
pub enum FujifilmContainerReport {
    DatBody(Box<FujifilmBodyDatReport>),
    DatLens(Box<FujifilmLensDatReport>),
}

/// Read-only Fujifilm inspection metadata (strictly byte-verified; zero
/// unverified proprietary offset assumptions and zero embedded keys).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FujifilmPackageSummary {
    pub package_kind: FujifilmPackageKind,
    pub detected_extension: String,
    pub mount: String,
    pub header_offsets_assumed: bool,
    #[serde(default)]
    pub integrity_status: FujifilmIntegrityStatus,
    #[serde(default)]
    pub container: Option<FujifilmContainerReport>,
    pub sd_root_warning: String,
}

struct KnownBodyModel {
    label: &'static str,
    kind: TargetKind,
    target: Option<CameraTargetId>,
    ids: &'static [&'static str],
}

const KNOWN_BODY_MODELS: &[KnownBodyModel] = &[
    KnownBodyModel {
        label: "X100T",
        kind: TargetKind::FixedLensBody,
        target: None,
        ids: &[
            "00032011", "00032012", "00032014", "00032015", "00032017", "00032019", "00032020",
            "00032031", "00032032", "00032034", "00032035", "00032037", "00032039", "00032040",
        ],
    },
    KnownBodyModel {
        label: "X-T10",
        kind: TargetKind::InterchangeableBody,
        target: None,
        ids: &[
            "00051001", "00051002", "00051004", "00051005", "00051007", "00051009", "00051010",
        ],
    },
    KnownBodyModel {
        label: "X100F",
        kind: TargetKind::FixedLensBody,
        target: None,
        ids: &[
            "00052271", "00052272", "00052274", "00052275", "00052277", "00052279", "00052280",
            "00052291", "00052292", "00052294", "00052295", "00052297", "00052299", "00052300",
        ],
    },
    KnownBodyModel {
        label: "X-T20",
        kind: TargetKind::InterchangeableBody,
        target: None,
        ids: &[
            "00053661", "00053662", "00053664", "00053665", "00053667", "00053669", "00053670",
        ],
    },
    KnownBodyModel {
        label: "X-T3",
        kind: TargetKind::InterchangeableBody,
        target: None,
        ids: &[
            "00054771", "00054772", "00054774", "00054775", "00054777", "00054779", "00054780",
            "00054790", "00056741", "00056742",
        ],
    },
    KnownBodyModel {
        label: "X-T30",
        kind: TargetKind::InterchangeableBody,
        target: None,
        ids: &["00055531", "00055532", "00055534", "00055539"],
    },
    KnownBodyModel {
        label: "X100V",
        kind: TargetKind::FixedLensBody,
        target: None,
        ids: &["00055801", "00055802", "00055804", "00055809"],
    },
    KnownBodyModel {
        label: "X-T30 II",
        kind: TargetKind::InterchangeableBody,
        target: None,
        ids: &[
            "00056801", "00056811", "00056821", "00056831", "00056841", "00056851", "00057411",
            "00057421", "00057431", "00057441", "00057451", "00057461",
        ],
    },
    KnownBodyModel {
        label: "X100VI",
        kind: TargetKind::FixedLensBody,
        target: Some(CameraTargetId::FujifilmX100vi),
        ids: &[
            "00057101", "00057102", "00057103", "00057111", "00057112", "00057113", "00057121",
            "00057122", "00057123", "00057131", "00057132", "00057133", "00057141", "00057142",
            "00057143", "00055975", "00055976",
        ],
    },
    KnownBodyModel {
        label: "X-T50",
        kind: TargetKind::InterchangeableBody,
        target: None,
        ids: &[
            "00057201", "00057202", "00057203", "00057211", "00057212", "00057213", "00057221",
            "00057222", "00057223", "00057231", "00057232", "00057233", "00057241", "00057242",
            "00057243", "00057251", "00057252", "00057253", "00057261", "00057262", "00057263",
            "00057271", "00057272", "00057273", "00057281", "00057282", "00057283", "00057572",
            "00055986", "00055987", "00055988",
        ],
    },
    KnownBodyModel {
        label: "X-T30 III",
        kind: TargetKind::InterchangeableBody,
        target: Some(CameraTargetId::FujifilmXt30iii),
        ids: &["00058101", "00055921", "00058291"],
    },
];

struct KnownLensModel {
    id: &'static str,
    label: &'static str,
    package_kind: FujifilmPackageKind,
    target: Option<CameraTargetId>,
}

const KNOWN_LENS_MODELS: &[KnownLensModel] = &[
    KnownLensModel {
        id: "LX209A",
        label: "XF 23mm f/1.4 R",
        package_kind: FujifilmPackageKind::XfLensDat,
        target: None,
    },
    KnownLensModel {
        id: "LX211A3",
        label: "XC 16-50mm II",
        package_kind: FujifilmPackageKind::XcLensDat,
        target: None,
    },
    KnownLensModel {
        id: "LX223A",
        label: "XF 35mm f/2 R WR",
        package_kind: FujifilmPackageKind::XfLensDat,
        target: None,
    },
    KnownLensModel {
        id: "LX226A",
        label: "XC 15-45mm f/3.5-5.6 OIS PZ",
        package_kind: FujifilmPackageKind::XcLensDat,
        target: Some(CameraTargetId::FujifilmXc1545),
    },
    KnownLensModel {
        id: "LX230A",
        label: "XF 16-80mm f/4",
        package_kind: FujifilmPackageKind::XfLensDat,
        target: None,
    },
    KnownLensModel {
        id: "LX246A",
        label: "XF 23mm f/2.8 R WR",
        package_kind: FujifilmPackageKind::XfLensDat,
        target: None,
    },
    KnownLensModel {
        id: "LX247A",
        label: "XC 13-33mm OIS",
        package_kind: FujifilmPackageKind::XcLensDat,
        target: None,
    },
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContainerLayout {
    BodyType4,
    BodyType6,
    BodyType8,
    Lens(FujifilmLensMcuClass),
}

struct SegmentSpec {
    name: &'static str,
    stored_at: usize,
    file_offset: usize,
    size_bytes: usize,
    inverted: bool,
}

/// Detects a Fujifilm package kind strictly from outer-header bytes alone
/// (regardless of filename).
pub fn detect_package_kind_from_bytes(bytes: &[u8]) -> Option<FujifilmPackageKind> {
    if bytes.len() < 0x214 || !looks_like_fujifilm_dat(bytes) {
        return None;
    }
    let container_type = read_u32_le(bytes, 0)?;
    let layout = match container_type {
        4 => match read_u32_le(bytes, 0x210)? {
            SUBKIND_BODY => ContainerLayout::BodyType4,
            SUBKIND_LENS_GEN1 => ContainerLayout::Lens(FujifilmLensMcuClass::Gen1UnconfirmedIsa),
            _ => return None,
        },
        5 => {
            if read_u32_le(bytes, 0x210)? == SUBKIND_LENS_CORTEX_M {
                ContainerLayout::Lens(FujifilmLensMcuClass::ArmCortexM)
            } else {
                return None;
            }
        }
        6 => ContainerLayout::BodyType6,
        8 => ContainerLayout::BodyType8,
        _ => return None,
    };
    match layout {
        ContainerLayout::BodyType4 | ContainerLayout::BodyType6 | ContainerLayout::BodyType8 => {
            Some(FujifilmPackageKind::BodyFpUpdateDat)
        }
        ContainerLayout::Lens(_) => {
            let table = bytes.get(
                FUJIFILM_MODEL_TABLE_OFFSET..FUJIFILM_MODEL_TABLE_OFFSET + FUJIFILM_MODEL_TABLE_LEN,
            )?;
            let ids = parse_lens_model_ids(table).ok()?;
            let kind = lookup_known_lens(&ids)
                .map(|m| m.package_kind)
                .unwrap_or(FujifilmPackageKind::XMountLensDat);
            Some(kind)
        }
    }
}

/// Infers a conservative registered Fujifilm target for fail-closed capability
/// gating when a buffer carries recognized Fujifilm `.DAT` outer-header framing.
pub(crate) fn infer_fujifilm_gate_target_from_bytes(bytes: &[u8]) -> Option<CameraTargetId> {
    let kind = detect_package_kind_from_bytes(bytes)?;
    let table = bytes
        .get(FUJIFILM_MODEL_TABLE_OFFSET..FUJIFILM_MODEL_TABLE_OFFSET + FUJIFILM_MODEL_TABLE_LEN)?;
    match kind {
        FujifilmPackageKind::BodyFpUpdateDat => {
            if let Ok(ids) = parse_body_model_ids(table) {
                if let Some(target) = lookup_known_body(&ids).and_then(|m| m.target) {
                    return Some(target);
                }
            }
            Some(CameraTargetId::FujifilmX100vi)
        }
        FujifilmPackageKind::XcLensDat => {
            if let Ok(ids) = parse_lens_model_ids(table) {
                if let Some(target) = lookup_known_lens(&ids).and_then(|m| m.target) {
                    return Some(target);
                }
            }
            Some(CameraTargetId::FujifilmXc1545)
        }
        FujifilmPackageKind::XfLensDat
        | FujifilmPackageKind::XMountLensDat
        | FujifilmPackageKind::GfLensDat => Some(CameraTargetId::FujifilmXf23f2),
        FujifilmPackageKind::GenericDat => None,
    }
}

/// Infers a specific Fujifilm X [`CameraTargetId`] from a clean `.DAT` filename
/// when the stem unambiguously names a registered body or lens.
///
/// Requires an explicit `f2` (not `f14`, `f28`, `f2.8`, or bare `xf23`) for
/// [`CameraTargetId::FujifilmXf23f2`], and `15`+`45` for
/// [`CameraTargetId::FujifilmXc1545`].
pub fn infer_fujifilm_target_from_filename(name: &str) -> Option<CameraTargetId> {
    let kind = FujifilmPackageKind::from_filename(name)?;
    let lower = name.to_ascii_lowercase();
    let stem = lower.strip_suffix(".dat").unwrap_or(&lower);
    match kind {
        FujifilmPackageKind::XfLensDat => {
            if stem_matches_xf23f2(stem) {
                Some(CameraTargetId::FujifilmXf23f2)
            } else {
                None
            }
        }
        FujifilmPackageKind::XcLensDat => {
            if stem_matches_xc1545(stem) {
                Some(CameraTargetId::FujifilmXc1545)
            } else {
                None
            }
        }
        FujifilmPackageKind::XMountLensDat => {
            if stem_matches_xf23f2(stem) {
                Some(CameraTargetId::FujifilmXf23f2)
            } else if stem_matches_xc1545(stem) {
                Some(CameraTargetId::FujifilmXc1545)
            } else {
                None
            }
        }
        FujifilmPackageKind::GfLensDat => None,
        FujifilmPackageKind::BodyFpUpdateDat | FujifilmPackageKind::GenericDat => {
            if stem_matches_roman_token(stem, "x100vi") {
                Some(CameraTargetId::FujifilmX100vi)
            } else if stem_matches_roman_token(stem, "xt30iii")
                || stem_matches_roman_token(stem, "x-t30iii")
                || stem_matches_roman_token(stem, "x_t30_iii")
                || stem_matches_roman_token(stem, "x-t30-iii")
            {
                Some(CameraTargetId::FujifilmXt30iii)
            } else if stem_matches_xf23f2(stem) {
                Some(CameraTargetId::FujifilmXf23f2)
            } else if stem_matches_xc1545(stem) {
                Some(CameraTargetId::FujifilmXc1545)
            } else {
                None
            }
        }
    }
}

/// Strictly parses and checksum-verifies a Fujifilm `.DAT` body (`type=4/6/8`)
/// or raw plaintext X-mount lens (`type=4/5`) container in read-only mode.
///
/// Never unpacks firmware payloads, never embeds keys, and never panics on
/// truncated, corrupt, or oversized inputs.
pub fn parse_fujifilm_dat_container(
    bytes: &[u8],
) -> Result<FujifilmContainerReport, InstallerError> {
    if bytes.len() > MAX_FUJIFILM_DAT_LEN {
        return Err(InstallerError::SizeMismatch {
            component: "Fujifilm .DAT container",
            expected: MAX_FUJIFILM_DAT_LEN,
            actual: bytes.len(),
        });
    }
    if bytes.len() < FUJIFILM_COMMON_HEADER_LEN {
        return Err(InstallerError::Truncated {
            expected: FUJIFILM_COMMON_HEADER_LEN,
            actual: bytes.len(),
        });
    }
    let container_type = require_u32_le(bytes, 0)?;
    let min_hdr = match container_type {
        4 | 5 => FUJIFILM_TYPE4_BODY_BASE,
        6 => FUJIFILM_TYPE6_BODY_BASE,
        8 => FUJIFILM_TYPE8_BODY_BASE,
        other => {
            return Err(InstallerError::HeaderInvalid(format!(
                "Fujifilm .DAT unsupported container type {other} (expected 4, 5, 6, or 8)"
            )));
        }
    };
    let ver_major_raw = require_u32_le(bytes, 0x204)?;
    let ver_minor_raw = require_u32_le(bytes, 0x208)?;
    let version_display = format_bcd_version(ver_major_raw, ver_minor_raw)?;
    let version_major_bcd_hex = format!("0x{ver_major_raw:02x}");
    let version_minor_bcd_hex = format!("0x{ver_minor_raw:02x}");
    if bytes.len() < min_hdr {
        return Err(InstallerError::Truncated {
            expected: min_hdr,
            actual: bytes.len(),
        });
    }

    let (layout, subkind) = match container_type {
        4 => {
            let sk = require_u32_le(bytes, 0x210)?;
            match sk {
                SUBKIND_BODY => (ContainerLayout::BodyType4, sk),
                SUBKIND_LENS_GEN1 => (
                    ContainerLayout::Lens(FujifilmLensMcuClass::Gen1UnconfirmedIsa),
                    sk,
                ),
                _ => {
                    return Err(InstallerError::HeaderInvalid(format!(
                        "Fujifilm type=4 .DAT unsupported subkind 0x{sk:08x} at 0x210 (expected 1=body or 2=lens)"
                    )));
                }
            }
        }
        5 => {
            let sk = require_u32_le(bytes, 0x210)?;
            if sk != SUBKIND_LENS_CORTEX_M {
                return Err(InstallerError::HeaderInvalid(format!(
                    "Fujifilm type=5 .DAT unsupported subkind 0x{sk:08x} at 0x210 (expected 4=Cortex-M lens)"
                )));
            }
            (ContainerLayout::Lens(FujifilmLensMcuClass::ArmCortexM), sk)
        }
        6 => {
            let sk = require_u32_le(bytes, 0x218)?;
            if sk != SUBKIND_BODY {
                return Err(InstallerError::HeaderInvalid(format!(
                    "Fujifilm type=6 .DAT unsupported subkind 0x{sk:08x} at 0x218 (expected 1=body)"
                )));
            }
            (ContainerLayout::BodyType6, sk)
        }
        8 => {
            let sk = require_u32_le(bytes, 0x220)?;
            if sk != SUBKIND_BODY {
                return Err(InstallerError::HeaderInvalid(format!(
                    "Fujifilm type=8 .DAT unsupported subkind 0x{sk:08x} at 0x220 (expected 1=body)"
                )));
            }
            (ContainerLayout::BodyType8, sk)
        }
        other => {
            return Err(InstallerError::HeaderInvalid(format!(
                "Fujifilm .DAT unsupported container type {other} (expected 4, 5, 6, or 8)"
            )));
        }
    };

    let version = ParsedVersion {
        major_hex: version_major_bcd_hex,
        minor_hex: version_minor_bcd_hex,
        display: version_display,
    };

    match layout {
        ContainerLayout::Lens(mcu_class) => {
            let report = parse_lens_container(bytes, container_type, subkind, mcu_class, version)?;
            Ok(FujifilmContainerReport::DatLens(Box::new(report)))
        }
        ContainerLayout::BodyType4 | ContainerLayout::BodyType6 | ContainerLayout::BodyType8 => {
            let report = parse_body_container(bytes, container_type, subkind, layout, version)?;
            Ok(FujifilmContainerReport::DatBody(Box::new(report)))
        }
    }
}

struct ParsedVersion {
    major_hex: String,
    minor_hex: String,
    display: String,
}

fn parse_body_container(
    bytes: &[u8],
    container_type: u32,
    subkind: u32,
    layout: ContainerLayout,
    version: ParsedVersion,
) -> Result<FujifilmBodyDatReport, InstallerError> {
    let table = bytes
        .get(FUJIFILM_MODEL_TABLE_OFFSET..FUJIFILM_MODEL_TABLE_OFFSET + FUJIFILM_MODEL_TABLE_LEN)
        .ok_or(InstallerError::Truncated {
            expected: FUJIFILM_COMMON_HEADER_LEN,
            actual: bytes.len(),
        })?;
    let model_ids = parse_body_model_ids(table)?;
    let known_model = lookup_known_body(&model_ids);

    let mut specs = Vec::with_capacity(5);
    let (base, image_size_bytes, header_extra_u32) = match layout {
        ContainerLayout::BodyType4 => {
            let base = FUJIFILM_TYPE4_BODY_BASE;
            let img_off = require_u32_le(bytes, 0x23c)?;
            if img_off != 0 {
                return Err(InstallerError::HeaderInvalid(format!(
                    "Fujifilm type=4 .DAT unexpected image offset 0x{img_off:08x} at 0x23c (expected 0)"
                )));
            }
            let img_len = require_u32_le(bytes, 0x240)?;
            let img_size = push_required_segment(
                &mut specs,
                bytes.len(),
                RawSegment {
                    name: "image",
                    base,
                    rel_off: 0,
                    len: img_len,
                    stored_at: 0x20c,
                    inverted: true,
                },
            )?;
            push_optional_segment(
                &mut specs,
                bytes.len(),
                RawSegment {
                    name: "seg_a",
                    base,
                    rel_off: require_u32_le(bytes, 0x244)?,
                    len: require_u32_le(bytes, 0x248)?,
                    stored_at: 0x24c,
                    inverted: false,
                },
            )?;
            push_optional_segment(
                &mut specs,
                bytes.len(),
                RawSegment {
                    name: "seg_b",
                    base,
                    rel_off: require_u32_le(bytes, 0x250)?,
                    len: require_u32_le(bytes, 0x254)?,
                    stored_at: 0x258,
                    inverted: false,
                },
            )?;
            (base, img_size, None)
        }
        ContainerLayout::BodyType6 => {
            let base = FUJIFILM_TYPE6_BODY_BASE;
            let img_size = collect_type6_or_8_segments(bytes, &mut specs, base, 0, 6)?;
            (base, img_size, None)
        }
        ContainerLayout::BodyType8 => {
            let base = FUJIFILM_TYPE8_BODY_BASE;
            let extra = [require_u32_le(bytes, 0x20c)?, require_u32_le(bytes, 0x210)?];
            let img_size = collect_type6_or_8_segments(bytes, &mut specs, base, 8, 8)?;
            (base, img_size, Some(extra))
        }
        ContainerLayout::Lens(_) => {
            return Err(InstallerError::HeaderInvalid(
                "Fujifilm lens layout routed to body parser".to_owned(),
            ));
        }
    };

    let (segments, checksummed_end) = verify_segments(bytes, &specs, base)?;
    let trailer = bytes
        .get(checksummed_end..)
        .ok_or(InstallerError::Truncated {
            expected: checksummed_end,
            actual: bytes.len(),
        })?;

    let (signed, signature_status, signature_trailer) = if container_type == 8 {
        let parsed = parse_der_ecdsa_p256_trailer(trailer, checksummed_end, bytes.len())?;
        (
            true,
            FujifilmSignatureStatus::Asn1DerEcdsaP256PresentUnverified,
            Some(parsed),
        )
    } else {
        if !trailer.is_empty() {
            return Err(InstallerError::SizeMismatch {
                component: "Fujifilm unsigned .DAT container",
                expected: checksummed_end,
                actual: bytes.len(),
            });
        }
        (false, FujifilmSignatureStatus::Unsigned, None)
    };

    let image_end = base
        .checked_add(image_size_bytes)
        .ok_or_else(|| InstallerError::HeaderInvalid("Fujifilm image end overflows".to_owned()))?;
    let image_raw = bytes
        .get(base..image_end)
        .ok_or(InstallerError::Truncated {
            expected: image_end,
            actual: bytes.len(),
        })?;
    let (method4_streams, method4_stream_count, method4_streams_truncated, m4_spans) =
        scan_method4_streams_inverted(image_raw, base);

    let scan_raw = bytes
        .get(base..checksummed_end)
        .ok_or(InstallerError::Truncated {
            expected: checksummed_end,
            actual: bytes.len(),
        })?;
    let (high_entropy, encryption_status) = analyze_high_entropy(scan_raw, base, &m4_spans, 0xff);
    let payload_transform = FujifilmPayloadTransform::BitwiseNotXorFf;
    let safety_status = if signed {
        format!(
            "Read-only Fujifilm type=8 body .DAT: {} one's-complement checksum(s) verified; b ^ 0xFF payload transform; {}; ASN.1 DER 256-bit ECDSA signature trailer present (not cryptographically verified; no keys embedded). Zero unpacking, zero flash.",
            segments.len(),
            encryption_status.label()
        )
    } else {
        format!(
            "Read-only Fujifilm type={container_type} body .DAT: {} one's-complement checksum(s) verified; b ^ 0xFF payload transform; {}; unsigned (0 B EOF trailer). Zero unpacking, zero flash.",
            segments.len(),
            encryption_status.label()
        )
    };

    Ok(FujifilmBodyDatReport {
        container_type,
        subkind,
        header_extra_u32,
        model_ids,
        known_model_label: known_model.map(|m| m.label.to_owned()),
        version_major_bcd_hex: version.major_hex,
        version_minor_bcd_hex: version.minor_hex,
        version_display: version.display,
        payload_base_offset: base,
        image_size_bytes,
        payload_transform,
        payload_transform_label: payload_transform.label().to_owned(),
        signed,
        whole_payload_unencrypted: encryption_status.is_whole_payload_unencrypted(),
        encryption_status,
        encryption_status_label: encryption_status.label().to_owned(),
        signature_status,
        signature_trailer,
        checksums_verified: segments.len(),
        segments,
        method4_stream_count,
        method4_streams,
        method4_streams_truncated,
        high_entropy,
        safety_status,
    })
}

/// `type=8` inserts two `u32_le` fields at `0x20c..0x214`, shifting every
/// `type=6` segment descriptor field forward by `shift = 8` bytes.
fn collect_type6_or_8_segments(
    bytes: &[u8],
    specs: &mut Vec<SegmentSpec>,
    base: usize,
    shift: usize,
    container_type: u32,
) -> Result<usize, InstallerError> {
    let img_off_at = 0x244 + shift;
    let img_off = require_u32_le(bytes, img_off_at)?;
    if img_off != 0 {
        return Err(InstallerError::HeaderInvalid(format!(
            "Fujifilm type={container_type} .DAT unexpected image offset 0x{img_off:08x} at 0x{img_off_at:03x} (expected 0)"
        )));
    }
    let img_size = push_required_segment(
        specs,
        bytes.len(),
        RawSegment {
            name: "image",
            base,
            rel_off: 0,
            len: require_u32_le(bytes, 0x248 + shift)?,
            stored_at: 0x20c + shift,
            inverted: true,
        },
    )?;
    push_required_segment(
        specs,
        bytes.len(),
        RawSegment {
            name: "table",
            base,
            rel_off: require_u32_le(bytes, 0x24c + shift)?,
            len: require_u32_le(bytes, 0x250 + shift)?,
            stored_at: 0x210 + shift,
            inverted: true,
        },
    )?;
    push_optional_segment(
        specs,
        bytes.len(),
        RawSegment {
            name: "trailer",
            base,
            rel_off: require_u32_le(bytes, 0x220 + shift)?,
            len: require_u32_le(bytes, 0x224 + shift)?,
            stored_at: 0x21c + shift,
            inverted: true,
        },
    )?;
    push_optional_segment(
        specs,
        bytes.len(),
        RawSegment {
            name: "seg_a",
            base,
            rel_off: require_u32_le(bytes, 0x25c + shift)?,
            len: require_u32_le(bytes, 0x260 + shift)?,
            stored_at: 0x264 + shift,
            inverted: false,
        },
    )?;
    push_optional_segment(
        specs,
        bytes.len(),
        RawSegment {
            name: "seg_b",
            base,
            rel_off: require_u32_le(bytes, 0x268 + shift)?,
            len: require_u32_le(bytes, 0x26c + shift)?,
            stored_at: 0x270 + shift,
            inverted: false,
        },
    )?;
    Ok(img_size)
}

fn parse_lens_container(
    bytes: &[u8],
    container_type: u32,
    subkind: u32,
    mcu_class: FujifilmLensMcuClass,
    version: ParsedVersion,
) -> Result<FujifilmLensDatReport, InstallerError> {
    if bytes.len() < FUJIFILM_LENS_FW_BASE {
        return Err(InstallerError::Truncated {
            expected: FUJIFILM_LENS_FW_BASE,
            actual: bytes.len(),
        });
    }
    let table = bytes
        .get(FUJIFILM_MODEL_TABLE_OFFSET..FUJIFILM_MODEL_TABLE_OFFSET + FUJIFILM_MODEL_TABLE_LEN)
        .ok_or(InstallerError::Truncated {
            expected: FUJIFILM_COMMON_HEADER_LEN,
            actual: bytes.len(),
        })?;
    let model_ids = parse_lens_model_ids(table)?;
    let img_off = require_u32_le(bytes, 0x23c)?;
    if img_off != 0 {
        return Err(InstallerError::HeaderInvalid(format!(
            "Fujifilm lens .DAT unexpected payload offset 0x{img_off:08x} at 0x23c (expected 0)"
        )));
    }
    let outer_payload_len = require_u32_le(bytes, 0x240)?;
    let inner_header_tag = require_u32_le(bytes, 0x25c)?;
    // `0x260..0x26c` holds the NUL-terminated ASCII lens tag; `0x26c..0x270` is
    // a separate field (non-zero on e.g. XF 35mm f/2 R WR v1.01).
    let inner_tag_raw = bytes.get(0x260..0x26c).ok_or(InstallerError::Truncated {
        expected: FUJIFILM_LENS_FW_BASE,
        actual: bytes.len(),
    })?;
    let inner_model_tag = parse_lens_inner_tag(inner_tag_raw)?;
    let fw_len = require_u32_le(bytes, 0x270)?;
    let expected_outer = fw_len
        .checked_add(FUJIFILM_LENS_INNER_HEADER_LEN as u32)
        .ok_or_else(|| {
            InstallerError::HeaderInvalid(
                "Fujifilm lens .DAT fw_len + 0x200 inner header overflows u32".to_owned(),
            )
        })?;
    if outer_payload_len != expected_outer {
        return Err(InstallerError::HeaderInvalid(format!(
            "Fujifilm lens .DAT outer payload length 0x{outer_payload_len:08x} at 0x240 does not match 0x200 + fw_len (0x{expected_outer:08x})"
        )));
    }
    let outer_cksum = require_u32_le(bytes, 0x20c)?;
    let inner_cksum = require_u32_le(bytes, 0x274)?;
    let flash_base = require_u32_le(bytes, 0x278)?;

    let mut specs = Vec::with_capacity(3);
    let firmware_size_bytes = push_required_segment(
        &mut specs,
        bytes.len(),
        RawSegment {
            name: "lens_fw",
            base: FUJIFILM_LENS_FW_BASE,
            rel_off: 0,
            len: fw_len,
            stored_at: 0x20c,
            inverted: false,
        },
    )?;
    push_optional_segment(
        &mut specs,
        bytes.len(),
        RawSegment {
            name: "lens_seg_a",
            base: FUJIFILM_LENS_OUTER_BASE,
            rel_off: require_u32_le(bytes, 0x244)?,
            len: require_u32_le(bytes, 0x248)?,
            stored_at: 0x24c,
            inverted: false,
        },
    )?;
    push_optional_segment(
        &mut specs,
        bytes.len(),
        RawSegment {
            name: "lens_seg_b",
            base: FUJIFILM_LENS_OUTER_BASE,
            rel_off: require_u32_le(bytes, 0x250)?,
            len: require_u32_le(bytes, 0x254)?,
            stored_at: 0x258,
            inverted: false,
        },
    )?;

    let (segments, checksummed_end) = verify_segments(bytes, &specs, FUJIFILM_LENS_FW_BASE)?;
    if checksummed_end != bytes.len() {
        return Err(InstallerError::SizeMismatch {
            component: "Fujifilm unsigned lens .DAT container",
            expected: checksummed_end,
            actual: bytes.len(),
        });
    }

    let known_lens = lookup_known_lens_with_inner(&model_ids, &inner_model_tag);
    let scan_raw =
        bytes
            .get(FUJIFILM_LENS_FW_BASE..checksummed_end)
            .ok_or(InstallerError::Truncated {
                expected: checksummed_end,
                actual: bytes.len(),
            })?;
    let (high_entropy, encryption_status) =
        analyze_high_entropy(scan_raw, FUJIFILM_LENS_FW_BASE, &[], 0x00);
    let payload_transform = FujifilmPayloadTransform::RawPlaintext;
    let safety_status = format!(
        "Read-only Fujifilm type={container_type} X-mount lens .DAT: {} one's-complement checksum(s) verified; raw plaintext (non-inverted); {}; unsigned (0 B EOF trailer). Zero unpacking, zero flash.",
        segments.len(),
        encryption_status.label()
    );

    Ok(FujifilmLensDatReport {
        container_type,
        subkind,
        mcu_class,
        model_ids,
        inner_header_tag,
        inner_model_tag,
        known_lens_name: known_lens.map(|m| m.label.to_owned()),
        version_major_bcd_hex: version.major_hex,
        version_minor_bcd_hex: version.minor_hex,
        version_display: version.display,
        outer_payload_offset: FUJIFILM_LENS_OUTER_BASE,
        firmware_offset: FUJIFILM_LENS_FW_BASE,
        firmware_size_bytes,
        flash_base,
        flash_base_hex: format!("0x{flash_base:08x}"),
        inner_checksum_matches_outer: inner_cksum == outer_cksum,
        payload_transform,
        payload_transform_label: payload_transform.label().to_owned(),
        signed: false,
        whole_payload_unencrypted: encryption_status.is_whole_payload_unencrypted(),
        encryption_status,
        encryption_status_label: encryption_status.label().to_owned(),
        signature_status: FujifilmSignatureStatus::Unsigned,
        checksums_verified: segments.len(),
        segments,
        high_entropy,
        safety_status,
    })
}

struct RawSegment {
    name: &'static str,
    base: usize,
    rel_off: u32,
    len: u32,
    stored_at: usize,
    inverted: bool,
}

fn push_required_segment(
    specs: &mut Vec<SegmentSpec>,
    total_len: usize,
    raw: RawSegment,
) -> Result<usize, InstallerError> {
    if raw.rel_off == ABSENT_SEGMENT_SENTINEL || raw.len == 0 {
        return Err(InstallerError::HeaderInvalid(format!(
            "Fujifilm .DAT required segment `{}` is absent or empty (off=0x{:08x}, len=0x{:08x})",
            raw.name, raw.rel_off, raw.len
        )));
    }
    push_checked_segment(specs, total_len, raw)
}

fn push_optional_segment(
    specs: &mut Vec<SegmentSpec>,
    total_len: usize,
    raw: RawSegment,
) -> Result<(), InstallerError> {
    if raw.rel_off == ABSENT_SEGMENT_SENTINEL {
        if raw.len == 0 || raw.len == ABSENT_SEGMENT_SENTINEL {
            return Ok(());
        }
        return Err(InstallerError::HeaderInvalid(format!(
            "Fujifilm .DAT optional segment `{}` has absent offset sentinel 0xffffffff with non-zero length 0x{:08x}",
            raw.name, raw.len
        )));
    }
    if raw.len == 0 {
        let rel = usize::try_from(raw.rel_off).map_err(|_| {
            InstallerError::HeaderInvalid(format!(
                "Fujifilm .DAT segment `{}` offset overflows usize",
                raw.name
            ))
        })?;
        let start = raw.base.checked_add(rel).ok_or_else(|| {
            InstallerError::HeaderInvalid(format!(
                "Fujifilm .DAT segment `{}` offset overflows usize",
                raw.name
            ))
        })?;
        if start > total_len {
            return Err(InstallerError::Truncated {
                expected: start,
                actual: total_len,
            });
        }
        return Ok(());
    }
    push_checked_segment(specs, total_len, raw)?;
    Ok(())
}

fn push_checked_segment(
    specs: &mut Vec<SegmentSpec>,
    total_len: usize,
    raw: RawSegment,
) -> Result<usize, InstallerError> {
    let rel = usize::try_from(raw.rel_off).map_err(|_| {
        InstallerError::HeaderInvalid(format!(
            "Fujifilm .DAT segment `{}` offset overflows usize",
            raw.name
        ))
    })?;
    let size = usize::try_from(raw.len).map_err(|_| {
        InstallerError::HeaderInvalid(format!(
            "Fujifilm .DAT segment `{}` length overflows usize",
            raw.name
        ))
    })?;
    let file_offset = raw.base.checked_add(rel).ok_or_else(|| {
        InstallerError::HeaderInvalid(format!(
            "Fujifilm .DAT segment `{}` base + offset overflows usize",
            raw.name
        ))
    })?;
    let end = file_offset.checked_add(size).ok_or_else(|| {
        InstallerError::HeaderInvalid(format!(
            "Fujifilm .DAT segment `{}` offset + length overflows usize",
            raw.name
        ))
    })?;
    if end > total_len {
        return Err(InstallerError::Truncated {
            expected: end,
            actual: total_len,
        });
    }
    specs.push(SegmentSpec {
        name: raw.name,
        stored_at: raw.stored_at,
        file_offset,
        size_bytes: size,
        inverted: raw.inverted,
    });
    Ok(size)
}

fn verify_segments(
    bytes: &[u8],
    specs: &[SegmentSpec],
    min_segment_start: usize,
) -> Result<(Vec<FujifilmSegmentChecksum>, usize), InstallerError> {
    let mut spans: Vec<(&'static str, usize, usize)> = Vec::with_capacity(specs.len());
    for spec in specs {
        if spec.file_offset < min_segment_start {
            return Err(InstallerError::PartitionInvalid(format!(
                "Fujifilm .DAT segment `{}` starts at 0x{:x} inside header (< 0x{min_segment_start:x})",
                spec.name, spec.file_offset
            )));
        }
        let end = spec
            .file_offset
            .checked_add(spec.size_bytes)
            .ok_or_else(|| {
                InstallerError::HeaderInvalid(format!(
                    "Fujifilm .DAT segment `{}` overflows usize",
                    spec.name
                ))
            })?;
        spans.push((spec.name, spec.file_offset, end));
    }
    spans.sort_by_key(|&(_, start, _)| start);
    let mut max_end = min_segment_start;
    for pair in spans.windows(2) {
        let (a_name, a_start, a_end) = pair[0];
        let (b_name, b_start, b_end) = pair[1];
        if b_start < a_end {
            return Err(InstallerError::PartitionInvalid(format!(
                "Fujifilm .DAT segments `{a_name}` [0x{a_start:x}..0x{a_end:x}) and `{b_name}` [0x{b_start:x}..0x{b_end:x}) overlap"
            )));
        }
    }
    for &(_, _, end) in &spans {
        if end > max_end {
            max_end = end;
        }
    }

    let mut out = Vec::with_capacity(specs.len());
    for spec in specs {
        let stored = require_u32_le(bytes, spec.stored_at)?;
        let end = spec.file_offset + spec.size_bytes;
        let slice = bytes
            .get(spec.file_offset..end)
            .ok_or(InstallerError::Truncated {
                expected: end,
                actual: bytes.len(),
            })?;
        let computed = ones_complement_byte_sum(slice, spec.inverted);
        if computed != stored {
            return Err(InstallerError::PartSum32Mismatch {
                component: format!("Fujifilm .DAT segment `{}`", spec.name),
                expected: stored,
                actual: computed,
            });
        }
        out.push(FujifilmSegmentChecksum {
            name: spec.name.to_owned(),
            stored_at_offset: spec.stored_at,
            file_offset: spec.file_offset,
            size_bytes: spec.size_bytes,
            inverted_xor_ff: spec.inverted,
            stored_checksum_hex: format!("0x{stored:08x}"),
            verified: true,
        });
    }
    Ok((out, max_end))
}

/// Computes Fujifilm's one's-complement byte-sum checksum `(~sum) & 0xFFFF_FFFF`.
fn ones_complement_byte_sum(slice: &[u8], inverted: bool) -> u32 {
    let raw_sum: u64 = slice.iter().map(|&b| u64::from(b)).sum();
    let sum = if inverted {
        (slice.len() as u64).wrapping_mul(255).wrapping_sub(raw_sum)
    } else {
        raw_sum
    };
    !(sum as u32)
}

/// Parses a strict canonical ASN.1 DER 256-bit ECDSA signature trailer:
/// `SEQUENCE(len) { INTEGER(r), INTEGER(s) }`, with short-form definite
/// lengths, minimal positive non-zero encodings, `r, s <= 256` bits, and zero
/// trailing bytes. Does not perform cryptographic verification.
fn parse_der_ecdsa_p256_trailer(
    trailer: &[u8],
    trailer_offset: usize,
    total_len: usize,
) -> Result<FujifilmDerSignatureTrailer, InstallerError> {
    let (Some(&tag), Some(&len_byte)) = (trailer.first(), trailer.get(1)) else {
        return Err(InstallerError::Truncated {
            expected: trailer_offset.saturating_add(FUJIFILM_DER_SIG_MIN_LEN),
            actual: total_len,
        });
    };
    if tag != 0x30 {
        return Err(InstallerError::HeaderInvalid(format!(
            "Fujifilm type=8 signature trailer expected ASN.1 DER SEQUENCE tag 0x30, got 0x{tag:02x}"
        )));
    }
    if len_byte & 0x80 != 0 {
        return Err(InstallerError::HeaderInvalid(format!(
            "Fujifilm type=8 signature trailer uses non-canonical ASN.1 DER SEQUENCE length byte 0x{len_byte:02x}"
        )));
    }
    let seq_len = usize::from(len_byte);
    let expected_len = 2 + seq_len;
    if expected_len > FUJIFILM_DER_SIG_MAX_LEN || trailer.len() > FUJIFILM_DER_SIG_MAX_LEN {
        return Err(InstallerError::HeaderInvalid(format!(
            "Fujifilm type=8 ASN.1 DER signature trailer exceeds {FUJIFILM_DER_SIG_MAX_LEN} bytes (declared {expected_len}, actual {})",
            trailer.len()
        )));
    }
    if expected_len > trailer.len() {
        return Err(InstallerError::Truncated {
            expected: trailer_offset.saturating_add(expected_len),
            actual: total_len,
        });
    }
    if expected_len < trailer.len() {
        return Err(InstallerError::HeaderInvalid(format!(
            "Fujifilm type=8 ASN.1 DER signature trailer has {} trailing byte(s) after SEQUENCE",
            trailer.len() - expected_len
        )));
    }
    let body = trailer.get(2..expected_len).ok_or_else(|| {
        InstallerError::HeaderInvalid("Fujifilm type=8 ASN.1 DER SEQUENCE slice invalid".to_owned())
    })?;
    let (r_len, r_pad, after_r) = parse_der_positive_p256_int(body, "r")?;
    let (s_len, s_pad, rest) = parse_der_positive_p256_int(after_r, "s")?;
    if !rest.is_empty() {
        return Err(InstallerError::HeaderInvalid(format!(
            "Fujifilm type=8 ASN.1 DER SEQUENCE contains {} unexpected byte(s) after (r, s)",
            rest.len()
        )));
    }
    Ok(FujifilmDerSignatureTrailer {
        offset_bytes: trailer_offset,
        len_bytes: trailer.len(),
        sequence_len_bytes: seq_len,
        r_len_bytes: r_len,
        s_len_bytes: s_len,
        r_leading_zero_pad: r_pad,
        s_leading_zero_pad: s_pad,
        cryptographically_verified: false,
    })
}

fn parse_der_positive_p256_int<'a>(
    buf: &'a [u8],
    label: &str,
) -> Result<(usize, bool, &'a [u8]), InstallerError> {
    let (Some(&tag), Some(&len_byte)) = (buf.first(), buf.get(1)) else {
        return Err(InstallerError::HeaderInvalid(format!(
            "Fujifilm type=8 ASN.1 DER signature missing INTEGER `{label}` header"
        )));
    };
    if tag != 0x02 {
        return Err(InstallerError::HeaderInvalid(format!(
            "Fujifilm type=8 ASN.1 DER signature expected INTEGER tag 0x02 for `{label}`, got 0x{tag:02x}"
        )));
    }
    if len_byte & 0x80 != 0 {
        return Err(InstallerError::HeaderInvalid(format!(
            "Fujifilm type=8 ASN.1 DER INTEGER `{label}` uses non-canonical length byte 0x{len_byte:02x}"
        )));
    }
    let len = usize::from(len_byte);
    if !(1..=33).contains(&len) {
        return Err(InstallerError::HeaderInvalid(format!(
            "Fujifilm type=8 ASN.1 DER INTEGER `{label}` length {len} outside 1..=33 bytes"
        )));
    }
    let end = 2 + len;
    let Some(val) = buf.get(2..end) else {
        return Err(InstallerError::HeaderInvalid(format!(
            "Fujifilm type=8 ASN.1 DER INTEGER `{label}` truncated inside SEQUENCE"
        )));
    };
    let first = val[0];
    if first & 0x80 != 0 {
        return Err(InstallerError::HeaderInvalid(format!(
            "Fujifilm type=8 ASN.1 DER INTEGER `{label}` is negative"
        )));
    }
    let leading_zero_pad = first == 0x00;
    if leading_zero_pad {
        let Some(&second) = val.get(1) else {
            return Err(InstallerError::HeaderInvalid(format!(
                "Fujifilm type=8 ASN.1 DER INTEGER `{label}` must be non-zero"
            )));
        };
        if second & 0x80 == 0 {
            return Err(InstallerError::HeaderInvalid(format!(
                "Fujifilm type=8 ASN.1 DER INTEGER `{label}` has redundant leading 0x00 byte"
            )));
        }
    } else if len == 33 {
        return Err(InstallerError::HeaderInvalid(format!(
            "Fujifilm type=8 ASN.1 DER INTEGER `{label}` exceeds 256 bits"
        )));
    }
    Ok((len, leading_zero_pad, &buf[end..]))
}

/// Scans an inverted (`b ^ 0xFF`) body image in place for framing-valid
/// Method-4 LZ77 streams without allocating an inverted copy or output buffer.
fn scan_method4_streams_inverted(
    image_raw: &[u8],
    base_offset: usize,
) -> (Vec<FujifilmMethod4Stream>, usize, bool, Vec<(usize, usize)>) {
    let mut streams = Vec::new();
    let mut spans = Vec::new();
    let mut total_count = 0usize;
    let mut truncated = false;
    let mut failed_token_budget = MAX_FAILED_M4_TOKENS;
    let mut pos = 12usize;

    while let Some(window) = image_raw.get(pos..pos.saturating_add(8)) {
        if window.len() < 8 || failed_token_budget == 0 {
            break;
        }
        // Check `0xbf` (inverted `0x40`) first to skip `0xff` (inverted zero) padding quickly.
        if window[1] == 0xbf && window == METHOD4_MARKER_INV {
            let off = pos - 12;
            if let Some((packed, unpacked, pages)) =
                validate_method4_framing_inverted(image_raw, off, &mut failed_token_budget)
            {
                if streams.len() < FUJIFILM_MAX_METHOD4_STREAMS {
                    streams.push(FujifilmMethod4Stream {
                        index: total_count,
                        rel_offset: off,
                        file_offset: base_offset.saturating_add(off),
                        packed_bytes: packed,
                        unpacked_bytes: unpacked,
                        pages,
                        page_size_bytes: FUJIFILM_METHOD4_PAGE_SIZE,
                    });
                    spans.push((off, off + packed));
                } else {
                    truncated = true;
                }
                total_count += 1;
                pos = off.saturating_add(packed).saturating_add(12);
                continue;
            }
        }
        pos += 1;
    }

    (streams, total_count, truncated, spans)
}

/// Validates a 20-byte Method-4 LZ77 header and its complete token framing
/// directly over bitwise-inverted bytes with zero heap allocation.
fn validate_method4_framing_inverted(
    image_raw: &[u8],
    off: usize,
    failed_token_budget: &mut usize,
) -> Option<(usize, usize, u32)> {
    let unpacked = usize::try_from(read_u32_le_inv(image_raw, off)?).ok()?;
    let packed = usize::try_from(read_u32_le_inv(image_raw, off + 4)?).ok()?;
    let pages = read_u32_le_inv(image_raw, off + 8)?;
    let page_sz = read_u32_le_inv(image_raw, off + 12)?;
    let method = read_u32_le_inv(image_raw, off + 16)?;
    if page_sz != FUJIFILM_METHOD4_PAGE_SIZE || method != FUJIFILM_METHOD4_ID {
        return None;
    }
    if packed < FUJIFILM_METHOD4_HEADER_LEN {
        return None;
    }
    let end = off.checked_add(packed)?;
    if end > image_raw.len() {
        return None;
    }
    let expected_pages =
        u32::try_from(packed.div_ceil(FUJIFILM_METHOD4_PAGE_SIZE as usize)).ok()?;
    if pages != expected_pages {
        return None;
    }
    let max_unpacked = (packed - FUJIFILM_METHOD4_HEADER_LEN).saturating_mul(15);
    if unpacked > max_unpacked || unpacked > MAX_M4_UNPACKED_BYTES {
        return None;
    }

    let mut pos = off + FUJIFILM_METHOD4_HEADER_LEN;
    let mut opos = 0usize;
    let mut tokens = 0usize;
    let valid = loop {
        if pos >= end {
            break opos == unpacked;
        }
        tokens += 1;
        let cmd = !image_raw[pos];
        pos += 1;
        if cmd < 0x80 {
            let cnt = usize::from(cmd);
            let Some(next_pos) = pos.checked_add(cnt) else {
                break false;
            };
            let Some(next_opos) = opos.checked_add(cnt) else {
                break false;
            };
            if cnt == 0 || next_pos > end || next_opos > unpacked {
                break false;
            }
            pos = next_pos;
            opos = next_opos;
        } else {
            if pos >= end {
                break false;
            }
            let b1 = !image_raw[pos];
            pos += 1;
            let dist = (usize::from(cmd & 0x7f) << 4) | usize::from(b1 >> 4);
            let len = usize::from(b1 & 0x0f);
            let Some(next_opos) = opos.checked_add(len) else {
                break false;
            };
            if dist == 0 || dist > opos || len == 0 || next_opos > unpacked {
                break false;
            }
            opos = next_opos;
        }
    };
    if !valid {
        *failed_token_budget = failed_token_budget.saturating_sub(tokens.max(1));
        return None;
    }
    Some((packed, unpacked, pages))
}

struct XorBufReader<'a> {
    src: &'a [u8],
    mask: u8,
    src_pos: usize,
    buf: [u8; GZIP_IO_BUF_BYTES],
    buf_pos: usize,
    buf_len: usize,
    consumed: usize,
}

impl<'a> XorBufReader<'a> {
    fn new(src: &'a [u8], mask: u8) -> Self {
        Self {
            src,
            mask,
            src_pos: 0,
            buf: [0u8; GZIP_IO_BUF_BYTES],
            buf_pos: 0,
            buf_len: 0,
            consumed: 0,
        }
    }
}

impl Read for XorBufReader<'_> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let avail = self.fill_buf()?;
        let n = avail.len().min(out.len());
        out[..n].copy_from_slice(&avail[..n]);
        self.consume(n);
        Ok(n)
    }
}

impl BufRead for XorBufReader<'_> {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        if self.buf_pos >= self.buf_len {
            let rem = &self.src[self.src_pos..];
            let n = rem.len().min(self.buf.len());
            for (dst, &byte) in self.buf[..n].iter_mut().zip(&rem[..n]) {
                *dst = byte ^ self.mask;
            }
            self.src_pos += n;
            self.buf_pos = 0;
            self.buf_len = n;
        }
        Ok(&self.buf[self.buf_pos..self.buf_len])
    }

    fn consume(&mut self, amt: usize) {
        let step = amt.min(self.buf_len - self.buf_pos);
        self.buf_pos += step;
        self.consumed += step;
    }
}

/// Verifies a single RFC 1952 gzip member (including CRC-32 and ISIZE) by
/// streaming into a fixed discarded scratch buffer, returning its exact
/// compressed byte length when valid and within `decomp_budget`.
fn probe_gzip_member_len(
    raw_from_start: &[u8],
    xor_mask: u8,
    decomp_budget: &mut usize,
) -> Option<usize> {
    let hdr = raw_from_start.get(..10)?;
    if (hdr[0] ^ xor_mask) != 0x1f
        || (hdr[1] ^ xor_mask) != 0x8b
        || (hdr[2] ^ xor_mask) != 0x08
        || ((hdr[3] ^ xor_mask) & 0xe0) != 0
    {
        return None;
    }
    let mut decoder = GzDecoder::new(XorBufReader::new(raw_from_start, xor_mask));
    let mut scratch = [0u8; GZIP_IO_BUF_BYTES];
    loop {
        let n = decoder.read(&mut scratch).ok()?;
        if n == 0 {
            break;
        }
        if n > *decomp_budget {
            *decomp_budget = 0;
            return None;
        }
        *decomp_budget -= n;
    }
    let consumed = decoder.into_inner().consumed;
    if consumed >= 18 {
        Some(consumed)
    } else {
        None
    }
}

struct GzipProbeState {
    spans: Vec<(usize, usize)>,
    probes_left: usize,
    decomp_budget: usize,
    scanned_up_to: usize,
}

impl GzipProbeState {
    fn new() -> Self {
        Self {
            spans: Vec::new(),
            probes_left: MAX_GZIP_PROBES,
            decomp_budget: MAX_GZIP_DECOMP_BYTES,
            scanned_up_to: 0,
        }
    }

    fn covers_window(
        &mut self,
        scan_raw: &[u8],
        xor_mask: u8,
        m4_spans: &[(usize, usize)],
        win_start: usize,
        win_end: usize,
    ) -> bool {
        if span_contains(&self.spans, win_start, win_end) {
            return true;
        }
        if self.probes_left == 0 || self.decomp_budget == 0 || self.spans.len() >= MAX_GZIP_STREAMS
        {
            return false;
        }
        let search_start = win_start
            .saturating_sub(GZIP_LOOKBACK_BYTES)
            .max(self.scanned_up_to);
        let m0 = 0x1f ^ xor_mask;
        let m1 = 0x8b ^ xor_mask;
        let m2 = 0x08 ^ xor_mask;
        let mut pos = search_start;
        while pos <= win_start && self.probes_left > 0 && self.decomp_budget > 0 {
            if let Some(end) =
                span_end_containing(m4_spans, pos).or_else(|| span_end_containing(&self.spans, pos))
            {
                pos = end;
                continue;
            }
            let Some(hdr) = scan_raw.get(pos..pos.saturating_add(4)) else {
                break;
            };
            if hdr[0] == m0 && hdr[1] == m1 && hdr[2] == m2 && ((hdr[3] ^ xor_mask) & 0xe0) == 0 {
                self.probes_left -= 1;
                if let Some(gz_len) =
                    probe_gzip_member_len(&scan_raw[pos..], xor_mask, &mut self.decomp_budget)
                {
                    let gz_end = pos.saturating_add(gz_len);
                    self.spans.push((pos, gz_end));
                    self.scanned_up_to = self.scanned_up_to.max(pos.saturating_add(1));
                    if pos <= win_start && win_end <= gz_end {
                        return true;
                    }
                    if self.spans.len() >= MAX_GZIP_STREAMS {
                        return false;
                    }
                    pos = gz_end;
                    continue;
                }
            }
            pos += 1;
        }
        self.scanned_up_to = self.scanned_up_to.max(pos);
        false
    }
}

fn span_contains(spans: &[(usize, usize)], start: usize, end: usize) -> bool {
    spans.iter().any(|&(a, b)| a <= start && end <= b)
}

fn span_end_containing(spans: &[(usize, usize)], pos: usize) -> Option<usize> {
    spans
        .iter()
        .find(|&&(a, b)| a <= pos && pos < b)
        .map(|&(_, b)| b)
}

fn slice_entropy(bytes: &[u8]) -> f64 {
    let mut hist = [0usize; 256];
    for &b in bytes {
        hist[usize::from(b)] += 1;
    }
    shannon_entropy(&hist, bytes.len())
}

fn entropy_to_x10000(h: f64) -> u32 {
    (h.clamp(0.0, 8.0) * 10_000.0).round() as u32
}

/// Computes `base`-relative 64 KiB Shannon entropy windows directly on raw
/// bytes (exact because `b ^ 0xFF` is a bijection on `0..=255`). Payloads
/// smaller than 64 KiB (and at least 256 B) are evaluated as a single window so
/// compact uniform high-entropy payloads are still flagged.
fn analyze_high_entropy(
    scan_raw: &[u8],
    scan_base_offset: usize,
    m4_spans: &[(usize, usize)],
    xor_mask: u8,
) -> (FujifilmHighEntropySummary, FujifilmEncryptionStatus) {
    let ws = if scan_raw.len() >= FUJIFILM_HIGH_ENTROPY_WINDOW_BYTES {
        FUJIFILM_HIGH_ENTROPY_WINDOW_BYTES
    } else if scan_raw.len() >= MIN_SMALL_PAYLOAD_ENTROPY_BYTES {
        scan_raw.len()
    } else {
        FUJIFILM_HIGH_ENTROPY_WINDOW_BYTES
    };
    let total_windows = scan_raw.len() / ws;

    let mut max_h = 0.0f64;
    let mut high_entropy_windows = 0usize;
    let mut accounted_method4_windows = 0usize;
    let mut accounted_gzip_windows = 0usize;
    let mut unaccounted_windows = 0usize;
    let mut unaccounted_bytes = 0usize;
    let mut gz_state = GzipProbeState::new();

    struct Run {
        rel_start: usize,
        rel_end: usize,
        count: usize,
        sum_h: f64,
        origin: FujifilmHighEntropyOrigin,
    }
    let mut cur: Option<Run> = None;
    let mut regions = Vec::new();
    let mut regions_truncated = false;
    let flush = |run: Run, out: &mut Vec<FujifilmHighEntropyRegion>, trunc: &mut bool| {
        if out.len() < FUJIFILM_MAX_HIGH_ENTROPY_REGIONS {
            out.push(FujifilmHighEntropyRegion {
                rel_offset: run.rel_start,
                file_offset: scan_base_offset.saturating_add(run.rel_start),
                len_bytes: run.rel_end - run.rel_start,
                window_count: run.count,
                mean_entropy_x10000: entropy_to_x10000(run.sum_h / run.count as f64),
                origin: run.origin,
            });
        } else {
            *trunc = true;
        }
    };

    for k in 0..total_windows {
        let win_start = k * ws;
        let win_end = win_start + ws;
        let h = slice_entropy(&scan_raw[win_start..win_end]);
        if h > max_h {
            max_h = h;
        }
        if h >= HIGH_ENTROPY_THRESHOLD {
            high_entropy_windows += 1;
            let origin = if span_contains(m4_spans, win_start, win_end) {
                accounted_method4_windows += 1;
                FujifilmHighEntropyOrigin::InsideMethod4Lz77
            } else if gz_state.covers_window(scan_raw, xor_mask, m4_spans, win_start, win_end) {
                accounted_gzip_windows += 1;
                FujifilmHighEntropyOrigin::InsideVerifiedGzip
            } else {
                unaccounted_windows += 1;
                unaccounted_bytes += ws;
                FujifilmHighEntropyOrigin::UnaccountedOutsideCompressed
            };
            match cur.take() {
                Some(mut run) if run.origin == origin && run.rel_end == win_start => {
                    run.rel_end = win_end;
                    run.count += 1;
                    run.sum_h += h;
                    cur = Some(run);
                }
                Some(prev) => {
                    flush(prev, &mut regions, &mut regions_truncated);
                    cur = Some(Run {
                        rel_start: win_start,
                        rel_end: win_end,
                        count: 1,
                        sum_h: h,
                        origin,
                    });
                }
                None => {
                    cur = Some(Run {
                        rel_start: win_start,
                        rel_end: win_end,
                        count: 1,
                        sum_h: h,
                        origin,
                    });
                }
            }
        } else if let Some(prev) = cur.take() {
            flush(prev, &mut regions, &mut regions_truncated);
        }
    }
    if let Some(last) = cur.take() {
        flush(last, &mut regions, &mut regions_truncated);
    }

    let encryption_status = if unaccounted_windows == 0 {
        FujifilmEncryptionStatus::Unencrypted
    } else if unaccounted_windows == total_windows
        || (unaccounted_windows.saturating_mul(2) > total_windows
            && m4_spans.is_empty()
            && gz_state.spans.is_empty())
    {
        FujifilmEncryptionStatus::UniformHighEntropyUnaccounted
    } else {
        FujifilmEncryptionStatus::UnencryptedWithOpaqueHighEntropyRegions
    };

    (
        FujifilmHighEntropySummary {
            scan_base_offset,
            window_size_bytes: ws,
            threshold_x10000: FUJIFILM_HIGH_ENTROPY_THRESHOLD_X10000,
            total_windows,
            max_window_entropy_x10000: entropy_to_x10000(max_h),
            high_entropy_windows,
            accounted_method4_windows,
            accounted_gzip_windows,
            unaccounted_windows,
            unaccounted_bytes,
            regions,
            regions_truncated,
        },
        encryption_status,
    )
}

fn looks_like_fujifilm_dat(bytes: &[u8]) -> bool {
    if bytes.len() < MIN_FRAMING_PROBE_BYTES {
        return false;
    }
    let Some(container_type) = read_u32_le(bytes, 0) else {
        return false;
    };
    if !matches!(container_type, 4 | 5 | 6 | 8) {
        return false;
    }
    let full_end = FUJIFILM_MODEL_TABLE_OFFSET + FUJIFILM_MODEL_TABLE_LEN;
    let table_end = bytes.len().min(full_end);
    let Some(table) = bytes.get(FUJIFILM_MODEL_TABLE_OFFSET..table_end) else {
        return false;
    };
    let hex_part = strip_trailing_nuls(table);
    if bytes.len() >= full_end {
        if hex_part.len() < MIN_MODEL_TABLE_HEX_BYTES || !hex_part.len().is_multiple_of(2) {
            return false;
        }
    } else if hex_part.len() != table.len() && hex_part.len() < MIN_MODEL_TABLE_HEX_BYTES {
        return false;
    }
    if !hex_part.iter().all(u8::is_ascii_hexdigit) {
        return false;
    }
    let (pairs, _) = hex_part.as_chunks::<2>();
    pairs.iter().all(|pair| {
        let mut out = [0u8; 1];
        hex::decode_to_slice(pair, &mut out).is_ok() && (0x21..=0x7e).contains(&out[0])
    })
}

fn parse_body_model_ids(table: &[u8]) -> Result<Vec<String>, InstallerError> {
    if table.len() != FUJIFILM_MODEL_TABLE_LEN {
        return Err(InstallerError::HeaderInvalid(
            "Fujifilm body .DAT model ID table length mismatch".to_owned(),
        ));
    }
    let decoded = hex::decode(table).map_err(|_| {
        InstallerError::HeaderInvalid(
            "Fujifilm body .DAT model ID table (0x004..0x204) is not 512 ASCII-hex bytes"
                .to_owned(),
        )
    })?;
    let (slots, rem) = decoded.as_chunks::<FUJIFILM_MODEL_SLOT_CHARS>();
    if !rem.is_empty() || slots.len() != FUJIFILM_MODEL_SLOT_COUNT {
        return Err(InstallerError::HeaderInvalid(
            "Fujifilm body .DAT model ID table does not decode to 32 x 8-byte slots".to_owned(),
        ));
    }
    let mut active = Vec::new();
    for slot in slots {
        if !slot.iter().all(|&b| (0x21..=0x7e).contains(&b)) {
            return Err(InstallerError::HeaderInvalid(
                "Fujifilm body .DAT model ID slot contains non-printable ASCII".to_owned(),
            ));
        }
        if slot != EMPTY_MODEL_SLOT {
            let s = core::str::from_utf8(slot).map_err(|_| {
                InstallerError::HeaderInvalid(
                    "Fujifilm body .DAT model ID slot is not valid ASCII".to_owned(),
                )
            })?;
            active.push(s.to_owned());
        }
    }
    if active.is_empty() {
        return Err(InstallerError::HeaderInvalid(
            "Fujifilm body .DAT model ID table contains zero active model IDs".to_owned(),
        ));
    }
    Ok(active)
}

fn parse_lens_model_ids(table: &[u8]) -> Result<Vec<String>, InstallerError> {
    let hex_part = strip_trailing_nuls(table);
    if hex_part.len() < MIN_MODEL_TABLE_HEX_BYTES || !hex_part.len().is_multiple_of(2) {
        return Err(InstallerError::HeaderInvalid(
            "Fujifilm lens .DAT model ID table has invalid ASCII-hex length".to_owned(),
        ));
    }
    let decoded = hex::decode(hex_part).map_err(|_| {
        InstallerError::HeaderInvalid(
            "Fujifilm lens .DAT model ID table (0x004..0x204) is not valid ASCII-hex".to_owned(),
        )
    })?;
    if !decoded.iter().all(|&b| (0x21..=0x7e).contains(&b)) {
        return Err(InstallerError::HeaderInvalid(
            "Fujifilm lens .DAT model ID table contains non-printable ASCII".to_owned(),
        ));
    }
    if decoded.len() == FUJIFILM_MODEL_SLOT_COUNT * FUJIFILM_MODEL_SLOT_CHARS {
        return parse_body_model_ids(table);
    }
    // Lens .DATs pack a 6- or 7-char ID (e.g. `LX226A`, `LX211A3`) followed by
    // 31 x `"00000000"` empty slots and trailing NUL padding in `0x004..0x204`.
    let mut rem = decoded.as_slice();
    let mut stripped_slots = 0usize;
    while stripped_slots < FUJIFILM_MODEL_SLOT_COUNT - 1 {
        let Some(prefix) = rem.strip_suffix(EMPTY_MODEL_SLOT) else {
            break;
        };
        rem = prefix;
        stripped_slots += 1;
    }
    if rem.is_empty() || rem.len() > FUJIFILM_MODEL_SLOT_CHARS || rem.iter().all(|&b| b == b'0') {
        return Err(InstallerError::HeaderInvalid(
            "Fujifilm lens .DAT model ID table does not contain a valid packed lens ID".to_owned(),
        ));
    }
    let id = core::str::from_utf8(rem).map_err(|_| {
        InstallerError::HeaderInvalid("Fujifilm lens .DAT model ID is not valid ASCII".to_owned())
    })?;
    Ok(vec![id.to_owned()])
}

fn parse_lens_inner_tag(field: &[u8]) -> Result<String, InstallerError> {
    let nul_pos = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    let head = &field[..nul_pos];
    let tail = &field[nul_pos..];
    if !head.iter().all(|&b| (0x20..=0x7e).contains(&b)) {
        return Err(InstallerError::HeaderInvalid(
            "Fujifilm lens inner model tag (0x260..0x26c) contains non-printable ASCII".to_owned(),
        ));
    }
    if tail.iter().any(|&b| b != 0) {
        return Err(InstallerError::HeaderInvalid(
            "Fujifilm lens inner model tag (0x260..0x26c) contains non-zero bytes after NUL"
                .to_owned(),
        ));
    }
    let text = core::str::from_utf8(head)
        .map_err(|_| {
            InstallerError::HeaderInvalid(
                "Fujifilm lens inner model tag is not valid ASCII".to_owned(),
            )
        })?
        .trim();
    if text.is_empty() {
        return Err(InstallerError::HeaderInvalid(
            "Fujifilm lens inner model tag (0x260..0x26c) must not be empty".to_owned(),
        ));
    }
    Ok(text.to_owned())
}

fn lookup_known_body(model_ids: &[String]) -> Option<&'static KnownBodyModel> {
    let mut matched: Option<&'static KnownBodyModel> = None;
    for id in model_ids {
        if let Some(entry) = KNOWN_BODY_MODELS
            .iter()
            .find(|m| m.ids.contains(&id.as_str()))
        {
            match matched {
                None => matched = Some(entry),
                Some(prev) if prev.label == entry.label => {}
                Some(_) => return None,
            }
        }
    }
    matched
}

fn lookup_known_lens(model_ids: &[String]) -> Option<&'static KnownLensModel> {
    let mut matched: Option<&'static KnownLensModel> = None;
    for id in model_ids {
        if let Some(entry) = KNOWN_LENS_MODELS.iter().find(|m| m.id == id.as_str()) {
            match matched {
                None => matched = Some(entry),
                Some(prev) if prev.id == entry.id => {}
                Some(_) => return None,
            }
        }
    }
    matched
}

fn lookup_known_lens_with_inner(
    model_ids: &[String],
    inner_tag: &str,
) -> Option<&'static KnownLensModel> {
    let outer = lookup_known_lens(model_ids);
    let inner_code = inner_tag.split_ascii_whitespace().next();
    let inner = inner_code.and_then(|code| KNOWN_LENS_MODELS.iter().find(|m| m.id == code));
    match (outer, inner) {
        (Some(a), Some(b)) if a.id == b.id => Some(a),
        (Some(_), Some(_)) => None,
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn strip_trailing_nuls(mut bytes: &[u8]) -> &[u8] {
    while let Some((&0, rest)) = bytes.split_last() {
        bytes = rest;
    }
    bytes
}

fn read_u32_le(buf: &[u8], off: usize) -> Option<u32> {
    let s = buf.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u32_le_inv(buf: &[u8], off: usize) -> Option<u32> {
    read_u32_le(buf, off).map(|v| !v)
}

fn require_u32_le(buf: &[u8], off: usize) -> Result<u32, InstallerError> {
    read_u32_le(buf, off).ok_or(InstallerError::Truncated {
        expected: off.saturating_add(4),
        actual: buf.len(),
    })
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

fn format_bcd_version(major_raw: u32, minor_raw: u32) -> Result<String, InstallerError> {
    let major = u8::try_from(major_raw).ok().and_then(decode_bcd_byte);
    let minor = u8::try_from(minor_raw).ok().and_then(decode_bcd_byte);
    match (major, minor) {
        (Some(maj), Some(min)) => Ok(format!("{maj}.{min:02}")),
        _ => Err(InstallerError::HeaderInvalid(format!(
            "Fujifilm .DAT version (major=0x{major_raw:08x}, minor=0x{minor_raw:08x}) is not valid 2-digit BCD"
        ))),
    }
}

fn skip_opt_sep(s: &[u8]) -> &[u8] {
    match s.first() {
        Some(b'-' | b'_') => &s[1..],
        _ => s,
    }
}

/// Matches `xf[-_]?23(mm)?[-_]?f2` (optionally `.0`), rejecting `xf23f14`,
/// `xf23f28`, `xf23f2.8`, `xf23mmf28`, and ambiguous bare `xf23`.
fn stem_matches_xf23f2(stem: &str) -> bool {
    let sb = stem.as_bytes();
    for (idx, _) in sb.iter().enumerate() {
        if idx > 0 && sb[idx - 1].is_ascii_alphanumeric() {
            continue;
        }
        let Some(rest) = sb[idx..].strip_prefix(b"xf") else {
            continue;
        };
        let Some(rest) = skip_opt_sep(rest).strip_prefix(b"23") else {
            continue;
        };
        let rest = rest.strip_prefix(b"mm").unwrap_or(rest);
        let Some(after_f2) = skip_opt_sep(rest).strip_prefix(b"f2") else {
            continue;
        };
        let ok = match after_f2.first() {
            None => true,
            Some(b) if b.is_ascii_digit() => false,
            Some(b'.') => {
                after_f2.get(1) == Some(&b'0') && !after_f2.get(2).is_some_and(u8::is_ascii_digit)
            }
            Some(_) => true,
        };
        if ok {
            return true;
        }
    }
    false
}

/// Matches `xc[-_]?15[-_]?45` not immediately followed by another ASCII digit.
fn stem_matches_xc1545(stem: &str) -> bool {
    let sb = stem.as_bytes();
    for (idx, _) in sb.iter().enumerate() {
        if idx > 0 && sb[idx - 1].is_ascii_alphanumeric() {
            continue;
        }
        let Some(rest) = sb[idx..].strip_prefix(b"xc") else {
            continue;
        };
        let Some(rest) = skip_opt_sep(rest).strip_prefix(b"15") else {
            continue;
        };
        let Some(after_45) = skip_opt_sep(rest).strip_prefix(b"45") else {
            continue;
        };
        if !after_45.first().is_some_and(u8::is_ascii_digit) {
            return true;
        }
    }
    false
}

/// Matches a lowercase model token ending in a Roman numeral (e.g. `x100vi`,
/// `xt30iii`) without matching a longer successor such as `x100vii`.
fn stem_matches_roman_token(stem: &str, token: &str) -> bool {
    let sb = stem.as_bytes();
    let tb = token.as_bytes();
    for (idx, _) in sb.iter().enumerate() {
        if idx > 0 && sb[idx - 1].is_ascii_alphanumeric() {
            continue;
        }
        let Some(after) = sb[idx..].strip_prefix(tb) else {
            continue;
        };
        if !matches!(after.first(), Some(b'i' | b'v' | b'x')) {
            return true;
        }
    }
    false
}

fn validate_parsed_target(
    target: &CameraTargetDescriptor,
    container: &FujifilmContainerReport,
    inferred: Option<CameraTargetId>,
) -> Result<(), InstallerError> {
    if inferred == Some(target.id) {
        return Ok(());
    }
    let reason = match container {
        FujifilmContainerReport::DatBody(body) => {
            let ids = body.model_ids.join(", ");
            format!(
                "Fujifilm type={} body .DAT model ID(s) [{ids}] do not match target `{}`",
                body.container_type, target.slug
            )
        }
        FujifilmContainerReport::DatLens(lens) => {
            let ids = lens.model_ids.join(", ");
            if target.id == CameraTargetId::FujifilmXf23f2 && lens.known_lens_name.is_none() {
                format!(
                    "Fujifilm type={} lens .DAT model ID(s) [{ids}] cannot be matched to `{}` (no public .DAT firmware model ID is published yet)",
                    lens.container_type, target.slug
                )
            } else {
                format!(
                    "Fujifilm type={} lens .DAT model ID(s) [{ids}] do not match target `{}`",
                    lens.container_type, target.slug
                )
            }
        }
    };
    Err(InstallerError::TargetMismatch {
        target: target.id,
        reason,
    })
}

pub(crate) fn inspect_firmware(
    target_hint: Option<&'static CameraTargetDescriptor>,
    input: InspectionPayload<'_>,
) -> Result<MultiCameraInspection, InstallerError> {
    let effective_name = input.effective_name();
    let filename_kind = effective_name.and_then(FujifilmPackageKind::from_filename);

    if filename_kind.is_none() {
        if let (Some(target), Some(name)) = (target_hint, effective_name) {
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
    }

    // Header-first dispatch: whenever recognized Fujifilm .DAT framing is
    // present, parse and classify strictly from the verified container bytes
    // (even when an XC lens ships as `XFUP####.DAT` or is renamed `FWUP*.DAT`).
    let (
        package_kind,
        container,
        integrity_status,
        status,
        format_classification,
        provenance,
        header_target,
    ) = if looks_like_fujifilm_dat(input.bytes) {
        let parsed = parse_fujifilm_dat_container(input.bytes)?;
        let (pkg_kind, inferred, fmt_class, prov) = match &parsed {
            FujifilmContainerReport::DatBody(body) => {
                let inferred = lookup_known_body(&body.model_ids).and_then(|m| m.target);
                let fmt_class = format!("fujifilm_body_dat_type{}", body.container_type);
                let sig_note = if body.signed {
                    "strict ASN.1 DER ECDSA P-256 trailer (unverified, no keys embedded)"
                } else {
                    "unsigned (0 B EOF trailer)"
                };
                let prov = format!(
                    "read_only_byte_verified_fujifilm_body_dat (type={}, b^0xFF transform, {}/{} ones_comp checksums, {} Method-4 LZ77 stream(s), {sig_note}, {}, sha256, 64KiB_high_entropy; zero unpacking)",
                    body.container_type,
                    body.checksums_verified,
                    body.checksums_verified,
                    body.method4_stream_count,
                    body.encryption_status.label()
                );
                (
                    FujifilmPackageKind::BodyFpUpdateDat,
                    inferred,
                    fmt_class,
                    prov,
                )
            }
            FujifilmContainerReport::DatLens(lens) => {
                let known = lookup_known_lens_with_inner(&lens.model_ids, &lens.inner_model_tag);
                let pkg_kind = known
                    .map(|m| m.package_kind)
                    .unwrap_or(FujifilmPackageKind::XMountLensDat);
                let inferred = known.and_then(|m| m.target);
                let fmt_class = format!("fujifilm_lens_dat_type{}", lens.container_type);
                let prov = format!(
                    "read_only_byte_verified_fujifilm_lens_dat (type={}, subkind={}, raw plaintext, {}/{} ones_comp checksums, unsigned, {}, sha256, 64KiB_high_entropy; zero unpacking)",
                    lens.container_type,
                    lens.subkind,
                    lens.checksums_verified,
                    lens.checksums_verified,
                    lens.encryption_status.label()
                );
                (pkg_kind, inferred, fmt_class, prov)
            }
        };
        if let Some(target) = target_hint {
            validate_parsed_target(target, &parsed, inferred)?;
        }
        (
            pkg_kind,
            Some(parsed),
            FujifilmIntegrityStatus::OnesComplementChecksumsVerifiedReadOnly,
            InspectionStatus::ReadOnlyContainerChecksumVerified,
            fmt_class,
            prov,
            inferred,
        )
    } else {
        let pkg_kind = match (filename_kind, target_hint) {
            (Some(kind), Some(target)) => {
                kind.validate_for_target(target, effective_name.unwrap_or("<unnamed>"))?;
                kind
            }
            (Some(kind), None) => kind,
            (None, Some(target)) => match target.id {
                CameraTargetId::FujifilmXf23f2 => FujifilmPackageKind::XfLensDat,
                CameraTargetId::FujifilmXc1545 => FujifilmPackageKind::XcLensDat,
                _ => FujifilmPackageKind::BodyFpUpdateDat,
            },
            (None, None) => {
                return Err(InstallerError::UnknownTarget(
                    "Fujifilm inspection requires a `.DAT` firmware file or explicit `--target`"
                        .to_owned(),
                ));
            }
        };
        (
            pkg_kind,
            None,
            FujifilmIntegrityStatus::StructuralOnlyUnrecognizedHeader,
            InspectionStatus::ReadOnlyStructuralInspection,
            pkg_kind.as_str().to_owned(),
            "read_only_byte_level_only (size, alignment, sha256, printable_ascii_preview, 4096B_shannon_entropy; no Fujifilm .DAT header framing matched; zero proprietary header offsets assumed)"
                .to_owned(),
            None,
        )
    };

    // When a verified container header is present, trust its model ID over a
    // potentially misleading filename.
    let resolved_target = if let Some(target) = target_hint {
        Some(target)
    } else if container.is_some() {
        header_target.map(CameraTargetId::descriptor)
    } else {
        effective_name
            .and_then(infer_fujifilm_target_from_filename)
            .map(CameraTargetId::descriptor)
    };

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
        None => match &container {
            Some(FujifilmContainerReport::DatBody(body)) => {
                let known = lookup_known_body(&body.model_ids);
                let label = body
                    .known_model_label
                    .as_deref()
                    .or_else(|| body.model_ids.first().map(String::as_str))
                    .unwrap_or("unknown");
                let kind = known
                    .map(|m| m.kind)
                    .unwrap_or(TargetKind::InterchangeableBody);
                let mount = match known.map(|m| m.kind) {
                    Some(TargetKind::FixedLensBody) => "Fixed",
                    Some(TargetKind::InterchangeableBody) => "Fujifilm X",
                    _ => package_kind.mount_label(),
                };
                (
                    None,
                    None,
                    format!("Fujifilm {label} Body Firmware (.DAT, unpinned body)"),
                    Some(kind),
                    mount,
                )
            }
            Some(FujifilmContainerReport::DatLens(lens)) => {
                let label = lens
                    .known_lens_name
                    .as_deref()
                    .or_else(|| lens.model_ids.first().map(String::as_str))
                    .unwrap_or("unknown");
                (
                    None,
                    None,
                    format!("Fujifilm {label} Lens Firmware (.DAT, unpinned lens)"),
                    Some(TargetKind::InterchangeableLens),
                    "Fujifilm X",
                )
            }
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
                    FujifilmPackageKind::XMountLensDat => (
                        "Fujifilm X-Mount Lens Firmware (XFUP*.DAT, unpinned XF/XC lens)",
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
        },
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
        format_classification,
        analysis_provenance: provenance,
        status,
        structure,
        safety,
        detail: VendorInspectionDetail::FujifilmX(FujifilmPackageSummary {
            package_kind,
            detected_extension: ".dat".to_owned(),
            mount: mount.to_owned(),
            header_offsets_assumed: false,
            integrity_status,
            container,
            sd_root_warning:
                "Read-only inspection only: never copy FPUPDATE.DAT, FWUP*.DAT, or XF*/GF*/XC*.DAT to an SD card root during simulation or tethered testing."
                    .to_owned(),
        }),
    })
}
