//! Declarative `sources.toml` registry loader with fail-closed SPDX validation.

use crate::error::{DataError, DataResult};
use crate::types::{Modality, SpdxLicense};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

pub const REGISTRY_SCHEMA_VERSION: u32 = 1;

/// Supported streaming archive/directory adapter format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceAdapter {
    TartanAirV2,
    BopRgbd,
    TumRgbd,
    ClearGrasp,
    CubePlusPlus,
    DngZip,
    SidRaw,
    PolyHavenHdri,
    RawRainBayer,
    GoogleDpmvd,
    Coco2017,
    OpenImagesV7,
    DpddLocal,
    LocalGeneric,
}

/// Deterministic scene/room/video/author grouping rule for the 95/5 split.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GroupingRule {
    /// Group by `<env>/<trajectory>` (e.g. TartanAir).
    EnvTrajectory,
    /// Group by dataset scene/sequence folder ID (e.g. BOP, TUM, ClearGrasp, SIDD, SID, DPMVD).
    SceneId,
    /// Group by photographer/author ID (e.g. Open Images).
    AuthorId,
    /// Group by parent directory name (e.g. generic local drop-ins).
    ParentDir,
    /// Group by individual image stem when no sequence/author metadata exists (e.g. COCO, Poly Haven).
    ImageId,
}

/// Optional dynamic catalog endpoint (e.g. Poly Haven HDRI index or HF tree).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DynamicCatalog {
    PolyHavenHdris {
        api_url: String,
        resolution: String,
        max_items: usize,
    },
    HfTreePgm {
        repo: String,
        prefix: String,
        max_scenes: usize,
        max_per_scene: usize,
    },
}

/// One downloadable upstream artifact with optional fallback mirrors & SHA-256.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactSpec {
    pub name: String,
    pub url: String,
    pub mirrors: Option<Vec<String>>,
    pub sha256: Option<String>,
    pub optional: Option<bool>,
}

impl ArtifactSpec {
    pub fn all_urls(&self) -> Vec<&str> {
        let mut out = Vec::with_capacity(1 + self.mirrors.as_ref().map_or(0, Vec::len));
        out.push(self.url.as_str());
        if let Some(ms) = &self.mirrors {
            for m in ms {
                out.push(m.as_str());
            }
        }
        out
    }

    pub fn is_optional(&self) -> bool {
        self.optional.unwrap_or(true)
    }
}

/// Raw TOML source entry (validated into [`SourceSpec`] with typed SPDX).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSourceSpec {
    id: String,
    modality: Modality,
    adapter: SourceAdapter,
    spdx: String,
    license_url: String,
    annotation_spdx: Option<String>,
    enabled: bool,
    local_only: Option<bool>,
    per_item_license_filter: Option<bool>,
    grouping: GroupingRule,
    frame_stride: Option<usize>,
    max_frames: Option<usize>,
    black_level: Option<f32>,
    white_level: Option<f32>,
    bayer_pattern: Option<String>,
    depth_scale_m: Option<f32>,
    transparent_glass: Option<bool>,
    notes: Option<String>,
    catalog: Option<DynamicCatalog>,
    artifacts: Option<Vec<ArtifactSpec>>,
}

/// Validated, strictly permissive dataset source specification.
#[derive(Debug, Clone, Serialize)]
pub struct SourceSpec {
    pub id: String,
    pub modality: Modality,
    pub adapter: SourceAdapter,
    pub spdx: SpdxLicense,
    pub license_url: String,
    pub annotation_spdx: Option<SpdxLicense>,
    pub enabled: bool,
    pub local_only: bool,
    pub per_item_license_filter: bool,
    pub grouping: GroupingRule,
    pub frame_stride: usize,
    pub max_frames: Option<usize>,
    pub black_level: Option<f32>,
    pub white_level: Option<f32>,
    pub bayer_pattern: Option<String>,
    pub depth_scale_m: Option<f32>,
    pub transparent_glass: bool,
    pub notes: String,
    pub catalog: Option<DynamicCatalog>,
    pub artifacts: Vec<ArtifactSpec>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTeacherSpec {
    id: String,
    role: String,
    model_ref: String,
    spdx: String,
    license_url: String,
    notes: Option<String>,
}

/// Validated optional teacher checkpoint specification (also SPDX-gated).
#[derive(Debug, Clone, Serialize)]
pub struct TeacherSpec {
    pub id: String,
    pub role: String,
    pub model_ref: String,
    pub spdx: SpdxLicense,
    pub license_url: String,
    pub notes: String,
}

/// Audit record of an evaluated-and-rejected dataset (never fetched or ingested).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RejectedSourceSpec {
    pub id: String,
    pub modality: Modality,
    pub observed_license: String,
    pub license_url: String,
    pub reason: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRegistry {
    schema_version: u32,
    sources: Vec<RawSourceSpec>,
    teachers: Option<Vec<RawTeacherSpec>>,
    #[serde(default)]
    rejected_sources: Vec<RejectedSourceSpec>,
}

/// Validated `sources.toml` registry.
#[derive(Debug, Clone, Serialize)]
pub struct SourceRegistry {
    pub schema_version: u32,
    pub sources: Vec<SourceSpec>,
    pub teachers: Vec<TeacherSpec>,
    pub rejected_sources: Vec<RejectedSourceSpec>,
}

fn is_valid_http_url(u: &str) -> bool {
    let t = u.trim();
    (t.starts_with("https://") || t.starts_with("http://")) && t.len() > 10
}

fn is_valid_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_safe_rel_name(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('/')
        && !name.contains('\\')
        && !name
            .split('/')
            .any(|seg| seg.is_empty() || seg == "." || seg == "..")
}

impl SourceRegistry {
    pub fn load(path: &Path) -> DataResult<Self> {
        let text = fs::read_to_string(path).map_err(|e| DataError::io(path, e))?;
        Self::parse_toml(path, &text)
    }

    pub fn parse_toml(path: &Path, text: &str) -> DataResult<Self> {
        let raw: RawRegistry = toml::from_str(text).map_err(|e| DataError::InvalidConfig {
            path: path.to_path_buf(),
            reason: e.to_string(),
        })?;
        if raw.schema_version != REGISTRY_SCHEMA_VERSION {
            return Err(DataError::InvalidConfig {
                path: path.to_path_buf(),
                reason: format!(
                    "unsupported schema_version {} (expected {REGISTRY_SCHEMA_VERSION})",
                    raw.schema_version
                ),
            });
        }

        let mut seen_ids = BTreeSet::new();
        let mut sources = Vec::with_capacity(raw.sources.len());
        for s in raw.sources {
            if s.id.trim().is_empty()
                || !s
                    .id
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
            {
                return Err(DataError::InvalidConfig {
                    path: path.to_path_buf(),
                    reason: format!("invalid source id `{}`", s.id),
                });
            }
            if !seen_ids.insert(s.id.clone()) {
                return Err(DataError::InvalidConfig {
                    path: path.to_path_buf(),
                    reason: format!("duplicate source id `{}`", s.id),
                });
            }
            // Fail closed on unapproved/missing SPDX even for disabled sources.
            let spdx = SpdxLicense::parse_strict(&format!("source:{}", s.id), &s.spdx)?;
            let annotation_spdx = match &s.annotation_spdx {
                Some(a) => Some(SpdxLicense::parse_strict(
                    &format!("source:{}:annotations", s.id),
                    a,
                )?),
                None => None,
            };
            if !is_valid_http_url(&s.license_url) {
                return Err(DataError::InvalidConfig {
                    path: path.to_path_buf(),
                    reason: format!("source `{}` missing valid http(s) license_url", s.id),
                });
            }
            let stride = s.frame_stride.unwrap_or(1);
            if stride == 0 {
                return Err(DataError::InvalidConfig {
                    path: path.to_path_buf(),
                    reason: format!("source `{}` frame_stride must be >= 1", s.id),
                });
            }
            if let Some(bp) = &s.bayer_pattern {
                if !matches!(
                    bp.to_ascii_uppercase().as_str(),
                    "RGGB" | "BGGR" | "GRBG" | "GBRG"
                ) {
                    return Err(DataError::InvalidConfig {
                        path: path.to_path_buf(),
                        reason: format!("source `{}` invalid bayer_pattern `{bp}`", s.id),
                    });
                }
            }
            if let Some(ds) = s.depth_scale_m {
                if !ds.is_finite() || ds <= 0.0 {
                    return Err(DataError::InvalidConfig {
                        path: path.to_path_buf(),
                        reason: format!("source `{}` depth_scale_m must be finite and > 0", s.id),
                    });
                }
            }
            let artifacts = s.artifacts.unwrap_or_else(Vec::new);
            let mut seen_art = BTreeSet::new();
            for a in &artifacts {
                if !is_safe_rel_name(&a.name) {
                    return Err(DataError::InvalidConfig {
                        path: path.to_path_buf(),
                        reason: format!("source `{}` unsafe artifact name `{}`", s.id, a.name),
                    });
                }
                if !seen_art.insert(a.name.as_str()) {
                    return Err(DataError::InvalidConfig {
                        path: path.to_path_buf(),
                        reason: format!("source `{}` duplicate artifact `{}`", s.id, a.name),
                    });
                }
                for u in a.all_urls() {
                    if !is_valid_http_url(u) {
                        return Err(DataError::InvalidConfig {
                            path: path.to_path_buf(),
                            reason: format!(
                                "source `{}` artifact `{}` invalid URL `{u}`",
                                s.id, a.name
                            ),
                        });
                    }
                }
                if let Some(h) = &a.sha256 {
                    if !is_valid_sha256(h) {
                        return Err(DataError::InvalidConfig {
                            path: path.to_path_buf(),
                            reason: format!(
                                "source `{}` artifact `{}` invalid sha256 `{h}`",
                                s.id, a.name
                            ),
                        });
                    }
                }
            }
            sources.push(SourceSpec {
                id: s.id,
                modality: s.modality,
                adapter: s.adapter,
                spdx,
                license_url: s.license_url,
                annotation_spdx,
                enabled: s.enabled,
                local_only: s.local_only.unwrap_or(false),
                per_item_license_filter: s.per_item_license_filter.unwrap_or(false),
                grouping: s.grouping,
                frame_stride: stride,
                max_frames: s.max_frames,
                black_level: s.black_level,
                white_level: s.white_level,
                bayer_pattern: s.bayer_pattern.map(|b| b.to_ascii_uppercase()),
                depth_scale_m: s.depth_scale_m,
                transparent_glass: s.transparent_glass.unwrap_or(false),
                notes: s.notes.unwrap_or_else(String::new),
                catalog: s.catalog,
                artifacts,
            });
        }

        let mut teachers = Vec::new();
        if let Some(raw_teachers) = raw.teachers {
            for t in raw_teachers {
                let spdx = SpdxLicense::parse_strict(&format!("teacher:{}", t.id), &t.spdx)?;
                if !is_valid_http_url(&t.license_url) {
                    return Err(DataError::InvalidConfig {
                        path: path.to_path_buf(),
                        reason: format!("teacher `{}` missing valid http(s) license_url", t.id),
                    });
                }
                teachers.push(TeacherSpec {
                    id: t.id,
                    role: t.role,
                    model_ref: t.model_ref,
                    spdx,
                    license_url: t.license_url,
                    notes: t.notes.unwrap_or_else(String::new),
                });
            }
        }

        let rejected_sources = raw.rejected_sources;
        for r in &rejected_sources {
            if seen_ids.contains(&r.id) {
                return Err(DataError::InvalidConfig {
                    path: path.to_path_buf(),
                    reason: format!(
                        "source `{}` listed in both sources and rejected_sources",
                        r.id
                    ),
                });
            }
        }

        Ok(Self {
            schema_version: raw.schema_version,
            sources,
            teachers,
            rejected_sources,
        })
    }

    /// Selects sources matching an optional `--sources` filter (when explicitly
    /// named, even `enabled = false` sources are selected; unknown IDs fail).
    pub fn select(&self, filter: &[String], path: &Path) -> DataResult<Vec<&SourceSpec>> {
        if filter.is_empty() {
            return Ok(self.sources.iter().collect());
        }
        let mut out = Vec::with_capacity(filter.len());
        let mut seen = BTreeSet::new();
        for id in filter {
            if !seen.insert(id.as_str()) {
                continue;
            }
            let Some(src) = self.sources.iter().find(|s| s.id == *id) else {
                return Err(DataError::InvalidConfig {
                    path: path.to_path_buf(),
                    reason: format!("unknown source id `{id}` in --sources"),
                });
            };
            out.push(src);
        }
        Ok(out)
    }
}
