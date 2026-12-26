//! Core domain types: strict SPDX allowlist, modalities, splits, typed
//! [`SkipReason`] counters, per-sample [`ValidMask`] bitmask, and regime tags.

use crate::error::{DataError, DataResult};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;

/// Strictly permissive, commercial-safe, non-copyleft SPDX license allowlist.
///
/// Any `CC-BY-NC*`, `CC-BY-SA*`, `CC-BY-ND*`, `GPL*`, `LGPL*`, research-only,
/// custom, empty, or unknown license string is rejected fail-closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SpdxLicense {
    #[serde(rename = "Apache-2.0")]
    Apache2,
    #[serde(rename = "MIT")]
    Mit,
    #[serde(rename = "BSD-2-Clause")]
    Bsd2Clause,
    #[serde(rename = "BSD-3-Clause")]
    Bsd3Clause,
    #[serde(rename = "CC0-1.0")]
    Cc0_1,
    #[serde(rename = "CC-BY-2.0")]
    CcBy2,
    #[serde(rename = "CC-BY-3.0")]
    CcBy3,
    #[serde(rename = "CC-BY-4.0")]
    CcBy4,
    #[serde(rename = "CC-PDM-1.0")]
    CcPdm1,
    #[serde(rename = "Public-Domain")]
    PublicDomain,
    #[serde(rename = "Unlicense")]
    Unlicense,
}

impl SpdxLicense {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Apache2 => "Apache-2.0",
            Self::Mit => "MIT",
            Self::Bsd2Clause => "BSD-2-Clause",
            Self::Bsd3Clause => "BSD-3-Clause",
            Self::Cc0_1 => "CC0-1.0",
            Self::CcBy2 => "CC-BY-2.0",
            Self::CcBy3 => "CC-BY-3.0",
            Self::CcBy4 => "CC-BY-4.0",
            Self::CcPdm1 => "CC-PDM-1.0",
            Self::PublicDomain => "Public-Domain",
            Self::Unlicense => "Unlicense",
        }
    }

    /// Parses an exact SPDX identifier (case-insensitive, trimmed). Rejects
    /// composite expressions, copyleft, non-commercial, and unknown strings.
    pub fn parse_strict(subject: &str, raw: &str) -> DataResult<Self> {
        let norm = raw.trim().to_ascii_lowercase();
        let lic = match norm.as_str() {
            "apache-2.0" => Self::Apache2,
            "mit" => Self::Mit,
            "bsd-2-clause" => Self::Bsd2Clause,
            "bsd-3-clause" => Self::Bsd3Clause,
            "cc0-1.0" => Self::Cc0_1,
            "cc-by-2.0" => Self::CcBy2,
            "cc-by-3.0" => Self::CcBy3,
            "cc-by-4.0" => Self::CcBy4,
            "cc-pdm-1.0" => Self::CcPdm1,
            "public-domain" => Self::PublicDomain,
            "unlicense" => Self::Unlicense,
            _ => {
                return Err(DataError::UnapprovedLicense {
                    subject: subject.to_string(),
                    license: raw.to_string(),
                });
            }
        };
        Ok(lic)
    }

    /// Maps a COCO 2017 Flickr numeric license ID to a permissive license.
    /// Keeps strictly `4` (CC-BY-2.0) and `8` (US Government Work, Public
    /// Domain). Rejects `{1, 2, 3, 5, 6}` (NC/SA/ND) and `7` (Flickr Commons
    /// "No known copyright restrictions", which is not a formal SPDX grant).
    pub const fn from_coco_flickr_id(id: i64) -> Option<Self> {
        match id {
            4 => Some(Self::CcBy2),
            8 => Some(Self::PublicDomain),
            _ => None,
        }
    }

    /// Maps an Open Images per-image license URL to a permissive license.
    pub fn from_open_images_url(url: &str) -> Option<Self> {
        let u = url.trim().to_ascii_lowercase();
        let u = u
            .strip_prefix("https://")
            .or_else(|| u.strip_prefix("http://"))
            .unwrap_or(&u)
            .trim_end_matches('/');
        match u {
            "creativecommons.org/licenses/by/2.0" => Some(Self::CcBy2),
            "creativecommons.org/licenses/by/3.0" => Some(Self::CcBy3),
            "creativecommons.org/licenses/by/4.0" => Some(Self::CcBy4),
            "creativecommons.org/publicdomain/zero/1.0" => Some(Self::Cc0_1),
            "creativecommons.org/publicdomain/mark/1.0" => Some(Self::CcPdm1),
            _ => None,
        }
    }
}

impl fmt::Display for SpdxLicense {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The four autofocus training data modalities.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    /// M1: True metric RGB-D, LiDAR, or calibrated stereo.
    M1MetricRgbd = 1,
    /// M2: Native 12-16-bit linear Bayer RAW, low-light RAW, or unclipped HDR.
    M2LinearRaw = 2,
    /// M3: Real optical dual-pixel / split-pupil L/R defocus captures.
    M3DualPixel = 3,
    /// M4: Permissive street, portrait, eye, night, and macro photography.
    M4Photo = 4,
}

/// Deterministic scene/room/video/author-grouped corpus split (`95% / 5%`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CorpusSplit {
    CorpusTrain,
    CorpusVal,
}

impl CorpusSplit {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CorpusTrain => "corpus_train",
            Self::CorpusVal => "corpus_val",
        }
    }
}

/// Depth provenance stored on canonical records and reflected in [`ValidMask`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DepthKind {
    None = 0,
    /// Native calibrated metric depth in meters (M1).
    MetricNative = 1,
    /// Relative/affine depth or inverse-perspective disparity (e.g. M3 DPMVD).
    RelativeOnly = 2,
    /// Pseudo-labeled metric depth from an approved permissive teacher.
    TeacherMetric = 3,
}

/// Output shard family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShardKind {
    Scenenet,
    SplitPupil,
    Defocus2,
    Defocus3,
    DualPixel,
}

impl ShardKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scenenet => "scenenet",
            Self::SplitPupil => "split_pupil",
            Self::Defocus2 => "defocus2",
            Self::Defocus3 => "defocus3",
            Self::DualPixel => "dual_pixel",
        }
    }
}

/// Typed, exhaustive reason for every skipped artifact, frame, or missing
/// optional channel recorded in `pipeline_report.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkipReason {
    // Fetch / source availability
    SourceDisabled,
    SourceOffline,
    MissingLocalDir,
    MissingRawArtifact,
    HttpNotFound,
    HttpGone,
    HttpForbidden,
    HttpRateLimited,
    HttpServerError,
    HttpClientError,
    HttpTimeout,
    NetworkError,
    ChecksumMismatch,
    DiskHeadroomLow,
    CatalogParseError,
    // Archive & decode faults
    CorruptArchive,
    TruncatedArchive,
    CorruptImage,
    CorruptRaw,
    UnsupportedRawCodec,
    ImageTooSmall,
    CorruptDepth,
    DepthNanOrInf,
    DepthDegenerate,
    MissingRequiredMetadata,
    UnpairedDualPixel,
    // Per-item license & leakage & dedup
    RejectedItemLicense,
    LeakageForbiddenDataset,
    LeakageSceneOrRoom,
    LeakageImageId,
    LeakageAuthorOrOwner,
    LeakageFlickrId,
    LeakageUrl,
    LeakageExactSha256,
    LeakageDhashNearDup,
    LeakagePhashNearDup,
    DuplicateIntraCorpus,
    // Optional-channel absence (sample KEPT, bit cleared in `valid_mask`)
    MissingOptionalDepth,
    MissingOptionalFgMask,
    MissingOptionalFaceMask,
    MissingOptionalEyeMask,
    MissingOptionalTeacher,
    MissingOptionalExif,
    // Recovery / camera capability / build
    RecoveredPartialShard,
    CorruptCanonicalBundle,
    CameraNoPhaseSensor,
    CorruptTeacherOverlay,
}

impl SkipReason {
    /// Returns `true` for operational/data faults that trigger `--strict`
    /// failure (as opposed to intentional policy filters like per-item Flickr
    /// license filtering, leakage rejection, dedup, or absent optional
    /// annotations).
    pub const fn is_strict_fault(self) -> bool {
        matches!(
            self,
            Self::SourceOffline
                | Self::MissingLocalDir
                | Self::MissingRawArtifact
                | Self::HttpNotFound
                | Self::HttpGone
                | Self::HttpForbidden
                | Self::HttpRateLimited
                | Self::HttpServerError
                | Self::HttpClientError
                | Self::HttpTimeout
                | Self::NetworkError
                | Self::ChecksumMismatch
                | Self::DiskHeadroomLow
                | Self::CatalogParseError
                | Self::CorruptArchive
                | Self::TruncatedArchive
                | Self::CorruptImage
                | Self::CorruptRaw
                | Self::UnsupportedRawCodec
                | Self::CorruptDepth
                | Self::DepthNanOrInf
                | Self::DepthDegenerate
                | Self::MissingRequiredMetadata
                | Self::UnpairedDualPixel
                | Self::CorruptCanonicalBundle
                | Self::CorruptTeacherOverlay
        )
    }

    pub const fn is_leakage_rejection(self) -> bool {
        matches!(
            self,
            Self::LeakageForbiddenDataset
                | Self::LeakageSceneOrRoom
                | Self::LeakageImageId
                | Self::LeakageAuthorOrOwner
                | Self::LeakageFlickrId
                | Self::LeakageUrl
                | Self::LeakageExactSha256
                | Self::LeakageDhashNearDup
                | Self::LeakagePhashNearDup
        )
    }
}

/// Explicit per-sample 32-bit availability bitmask so multi-task losses mask
/// absent channels cleanly without aborting when optional data is missing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ValidMask(pub u32);

impl ValidMask {
    /// Primary RGB / YCC / ROI observation is present and finite.
    pub const IMAGE: u32 = 1 << 0;
    /// Native calibrated metric depth map (meters) is present in `gt`.
    pub const METRIC_DEPTH: u32 = 1 << 1;
    /// Relative/affine depth map (unknown absolute scale) is present in `gt`.
    pub const REL_DEPTH: u32 = 1 << 2;
    /// Optional permissive-teacher pseudo-metric depth is present in `gt`.
    pub const TEACHER_DEPTH: u32 = 1 << 3;
    /// Forward-optics defocus rendered onto a sampled planar/2-layer surface
    /// using a real source texture (exact for on-S1 PDAF/DfD defocus; NOT
    /// monocular scene-depth GT for SceneNet).
    pub const SYNTH_SURFACE_DEPTH: u32 = 1 << 4;
    /// Foreground / salient-subject mask is present in `gt`.
    pub const FG_MASK: u32 = 1 << 5;
    /// Face / head mask is present in `gt`.
    pub const FACE_MASK: u32 = 1 << 6;
    /// Eye mask / keypoint target is present in `gt`.
    pub const EYE_MASK: u32 = 1 << 7;
    /// Occlusion-boundary map is present in `gt` (derived from valid depth).
    pub const OCCLUSION_MASK: u32 = 1 << 8;
    /// Specular-highlight map is present in `gt`.
    pub const SPECULAR_MASK: u32 = 1 << 9;
    /// Source image was decoded directly from native unclipped linear RAW/HDR
    /// (zero sRGB inverse-CRF, zero synthetic specular boost).
    pub const NATIVE_RAW: u32 = 1 << 10;
    /// Source EXIF exposure/ISO/aperture metadata was present.
    pub const EXIF: u32 = 1 << 11;
    /// Camera phase-detection L/R strips are present in `obs` (0 on CDAF-only
    /// cameras and outer no-PDAF ROIs).
    pub const PHASE_STRIPS: u32 = 1 << 12;
    /// Real optical dual-pixel L/R capture is present (M3).
    pub const DUAL_PIXEL: u32 = 1 << 13;
    /// Optional teacher segmentation/face/eye overlay contributed to `gt`.
    pub const TEACHER_SEMANTICS: u32 = 1 << 14;
    /// 2-step trajectory previous-step observation is populated.
    pub const HAS_STEP_PREV1: u32 = 1 << 15;
    /// 3-step trajectory two-steps-ago observation is populated.
    pub const HAS_STEP_PREV2: u32 = 1 << 16;
    /// On-S1 defocus target is well-posed (non-blank, in-range, non-degenerate).
    pub const DEFOCUS_TARGET: u32 = 1 << 17;
    /// `AFDSHD02`: un-downsampled native-pixel linear DfD ROI crop + `4x4`
    /// 4-octave sub-tile energy grid + nominal exposure metadata populated.
    pub const NATIVE_ROI_DFD: u32 = 1 << 18;
    /// `AFDSHD02`: causal `K <= 8` individual-frame multi-row L/R phase stack
    /// (with gyro-pan flush metadata) populated.
    pub const PHASE_STACK: u32 = 1 << 19;
    /// `AFDSHD02`: causal 2-step `(p_0, p_1)` paired multi-row L/R phase
    /// observation and observable-only `pair_meta` populated.
    pub const PHASE_PAIR_2STEP: u32 = 1 << 20;
    /// `AFDSHD02`: `4x4` sub-tile FG fraction/defocus and per-row FG fraction
    /// ground-truth tensors populated (strictly in `gt`, never `obs`).
    pub const SUBTILE_FG_GT: u32 = 1 << 21;

    #[inline]
    pub const fn empty() -> Self {
        Self(0)
    }

    #[inline]
    pub const fn with(self, bit: u32, on: bool) -> Self {
        if on {
            Self(self.0 | bit)
        } else {
            Self(self.0 & !bit)
        }
    }

    #[inline]
    pub const fn has(self, bit: u32) -> bool {
        (self.0 & bit) == bit
    }

    /// Legend embedded in every `AFDSHD01` shard header and `corpus_manifest.json`.
    pub fn legend() -> BTreeMap<String, u32> {
        [
            ("image", Self::IMAGE),
            ("metric_depth", Self::METRIC_DEPTH),
            ("rel_depth", Self::REL_DEPTH),
            ("teacher_depth", Self::TEACHER_DEPTH),
            ("synth_surface_depth", Self::SYNTH_SURFACE_DEPTH),
            ("fg_mask", Self::FG_MASK),
            ("face_mask", Self::FACE_MASK),
            ("eye_mask", Self::EYE_MASK),
            ("occlusion_mask", Self::OCCLUSION_MASK),
            ("specular_mask", Self::SPECULAR_MASK),
            ("native_raw", Self::NATIVE_RAW),
            ("exif", Self::EXIF),
            ("phase_strips", Self::PHASE_STRIPS),
            ("dual_pixel", Self::DUAL_PIXEL),
            ("teacher_semantics", Self::TEACHER_SEMANTICS),
            ("has_step_prev1", Self::HAS_STEP_PREV1),
            ("has_step_prev2", Self::HAS_STEP_PREV2),
            ("defocus_target", Self::DEFOCUS_TARGET),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect()
    }

    /// Legend embedded in `AFDSHD02` shard headers and v2 `corpus_manifest.json`
    /// (strict superset of [`Self::legend`]).
    pub fn legend_v2() -> BTreeMap<String, u32> {
        let mut m = Self::legend();
        m.insert("native_roi_dfd".to_string(), Self::NATIVE_ROI_DFD);
        m.insert("phase_stack".to_string(), Self::PHASE_STACK);
        m.insert("phase_pair_2step".to_string(), Self::PHASE_PAIR_2STEP);
        m.insert("subtile_fg_gt".to_string(), Self::SUBTILE_FG_GT);
        m
    }
}

/// Stratified AF training regime bitflags (stored in `gt`/`meta`, never `obs`).
pub mod regime {
    pub const MACRO_CLOSE: u32 = 1 << 0;
    pub const MID_PORTRAIT: u32 = 1 << 1;
    pub const STREET_MID: u32 = 1 << 2;
    pub const FAR_INFINITY: u32 = 1 << 3;
    pub const OUTER_NO_PDAF: u32 = 1 << 4;
    pub const PARTIAL_PDAF: u32 = 1 << 5;
    pub const BUSY_BG_BIMODAL: u32 = 1 << 6;
    pub const PORTRAIT_FACE: u32 = 1 << 7;
    pub const PERIODIC_ALIAS: u32 = 1 << 8;
    pub const HORIZONTAL_ONLY: u32 = 1 << 9;
    pub const LOW_CONTRAST: u32 = 1 << 10;
    pub const NIGHT_SPECULAR: u32 = 1 << 11;
    pub const NATIVE_RAW_HDR: u32 = 1 << 12;
    pub const TRANSPARENT_GLASS: u32 = 1 << 13;
    pub const REAL_DUAL_PIXEL: u32 = 1 << 14;
    pub const MODE_200HZ: u32 = 1 << 15;
    pub const MODE_400HZ: u32 = 1 << 16;
}
