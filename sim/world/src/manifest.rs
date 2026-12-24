//! Typed v1.0.0 loader and validator for `data/manifest.json` (`ricoh-gr-af-bench-v1`).
//!
//! Validates schema version, unique IDs, safe relative paths, 64-hex SHA-256 digests, ROI bounds,
//! zero cross-split `physical_scene_id` leakage, and the exact `split_lock_sha256` digest at the
//! load boundary. Unknown extra provenance fields are ignored on deserialize.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path};
use thiserror::Error;

/// Expected `data/manifest.json` schema version.
pub const MANIFEST_SCHEMA_VERSION: &str = "1.0.0";

/// Locked 3-way dataset split partition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetSplit {
    Train,
    Val,
    #[serde(rename = "holdout", alias = "locked_holdout")]
    LockedHoldout,
}

impl DatasetSplit {
    /// Canonical split token used in `manifest.json` and `split_lock_sha256`.
    pub const fn manifest_token(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Val => "val",
            Self::LockedHoldout => "holdout",
        }
    }
}

/// Strict PDAF-coverage classification of an ROI relative to `ZafOperationConfig` boxes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PdafZoneTag {
    /// Strictly inside IMX293 26.35% (and therefore IMX571 62.53%).
    PdafCenterImx293,
    /// Strictly inside IMX571 62.53% and disjoint from IMX293 26.35%.
    PdafMidImx571Only,
    /// Strictly disjoint from IMX571 62.53% (CDAF-only on all 3 bodies).
    PdafOuterCdafOnly,
}

/// Per-split count summary in `split_policy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplitCounts {
    pub train: usize,
    pub val: usize,
    pub holdout: usize,
}

/// Locked split metadata and cryptographic split-lock hash.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SplitPolicy {
    pub holdout_locked: bool,
    pub zero_physical_scene_leakage: bool,
    pub split_lock_sha256: String,
    pub rgbd_counts: SplitCounts,
    pub human_counts: SplitCounts,
}

/// Pointer and SHA-256 for the companion `sensor_noise_calibration.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalibrationRef {
    pub path: String,
    pub sha256: String,
    pub n_dng_samples: usize,
    pub n_external_refs: usize,
}

/// Deterministic offline CI RGB-D smoke fixture spec, generated on the fly into `$TMPDIR`
/// (never checked in as binary blobs; excluded from benchmark counts and splits).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CiFixture {
    pub id: String,
    pub is_synthetic_ci_fixture: bool,
    pub license: String,
    pub width: u32,
    pub height: u32,
    pub rgb_bytes: u64,
    pub rgb_sha256: String,
    pub depth_format: String,
    pub depth_bytes: u64,
    pub depth_sha256: String,
    pub expected_nan_pixels: usize,
    pub subject_depth_m: f64,
    pub target_roi_xyxy_px: [u32; 4],
    pub target_roi_xyxy_norm: [f64; 4],
    pub target_pdaf_zone: PdafZoneTag,
    pub background_roi_xyxy_px: [u32; 4],
    pub background_depth_m: f64,
    pub specular_boost_linear: f64,
}

/// Camera intrinsics metadata for a standardized RGB-D frame (ETH3D distorted DSLR pairs omit
/// pinhole `fx/fy/cx/cy` and record `orig_wh` + `note` instead).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraIntrinsics {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fx_px: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fy_px: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cx_px: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cy_px: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orig_wh: Option<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    pub downsample_factor: u32,
}

/// Foreground target ROI metadata for an RGB-D scene.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TargetRoi {
    pub bbox_xyxy_px: [u32; 4],
    pub bbox_xyxy_norm: [f64; 4],
    pub center_norm: [f64; 2],
    pub pdaf_zone: PdafZoneTag,
    pub strictly_contained_in_zone: bool,
    pub valid_depth_fraction: f64,
    pub subject_depth_m: f64,
    pub depth_rel_iqr: f64,
}

/// Optional distracting background ROI in the same RGB-D frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BackgroundRoi {
    pub bbox_xyxy_px: [u32; 4],
    pub bbox_xyxy_norm: [f64; 4],
    pub valid_depth_fraction: f64,
    pub bg_depth_m: f64,
    pub depth_gap_m: f64,
    pub grad_rms: f64,
    pub luma_p75_linear: f64,
}

/// Linearization and specular inverse-tonemap / multi-exposure-bracket boost metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RadianceMetadata {
    pub transfer_function: String,
    pub linear_luma_median: f64,
    pub linear_luma_p99: f64,
    pub linear_luma_p999: f64,
    pub specular_threshold_linear: f64,
    pub specular_pixel_fraction: f64,
    pub specular_boost_linear: f64,
    pub specular_boost_source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_bracket_exposure_ratio: Option<f64>,
}

/// One standardized metric-depth RGB-D scene entry in `data/manifest.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RgbdSceneEntry {
    pub id: String,
    pub dataset: String,
    pub depth_source: String,
    pub physical_scene_id: String,
    pub split: DatasetSplit,
    pub width: u32,
    pub height: u32,
    pub image_path: String,
    pub image_bytes: u64,
    pub image_sha256: String,
    pub depth_path: String,
    pub depth_format: String,
    pub depth_bytes: u64,
    pub depth_sha256: String,
    pub source_url: String,
    pub license: String,
    pub intrinsics: CameraIntrinsics,
    pub subject_depth_m: f64,
    pub target_roi: TargetRoi,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background_roi: Option<BackgroundRoi>,
    pub radiance_metadata: RadianceMetadata,
    pub regime_tags: Vec<String>,
}

impl RgbdSceneEntry {
    pub fn has_regime(&self, tag: &str) -> bool {
        self.regime_tags.iter().any(|t| t == tag)
    }
}

/// One ground-truth bounding box inside a [`HumanSceneEntry`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HumanBox {
    pub category: String,
    pub source_kind: String,
    pub bbox_xyxy_px: [u32; 4],
    pub bbox_xyxy_norm: [f64; 4],
}

/// One standardized human street/portrait detection scene entry in `data/manifest.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HumanSceneEntry {
    pub id: String,
    pub dataset: String,
    pub physical_scene_id: String,
    pub split: DatasetSplit,
    pub width: u32,
    pub height: u32,
    pub image_path: String,
    pub image_bytes: u64,
    pub image_sha256: String,
    pub upstream_sha256: String,
    pub source_url: String,
    pub license: String,
    pub primary_pdaf_zone: PdafZoneTag,
    pub regime_tags: Vec<String>,
    pub boxes: Vec<HumanBox>,
}

/// Top-level v1.0.0 `data/manifest.json` representation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DataManifest {
    pub schema_version: String,
    pub suite_name: String,
    pub split_policy: SplitPolicy,
    pub required_rgbd_regime_tags: Vec<String>,
    pub required_human_regime_tags: Vec<String>,
    pub depth_validity_bounds_m: [f64; 2],
    pub target_roi_min_valid_fraction: f64,
    pub sensor_noise_calibration: CalibrationRef,
    pub ci_fixture: CiFixture,
    pub rgbd_scenes: Vec<RgbdSceneEntry>,
    pub human_scenes: Vec<HumanSceneEntry>,
}

#[derive(Debug, Error)]
pub enum ManifestError {
    #[error("failed to read manifest {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse manifest JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported manifest schema_version {0:?} (expected {MANIFEST_SCHEMA_VERSION:?})")]
    UnsupportedSchema(String),
    #[error("duplicate manifest entry id {0:?}")]
    DuplicateId(String),
    #[error("manifest entry {id:?} has unsafe non-relative path {path:?}")]
    UnsafePath { id: String, path: String },
    #[error("manifest entry {id:?} has invalid SHA-256 {sha256:?} (expected 64 hex chars)")]
    InvalidSha256 { id: String, sha256: String },
    #[error("manifest entry {id:?} has invalid geometry: {reason}")]
    InvalidGeometry { id: String, reason: &'static str },
    #[error("cross-split physical_scene_id leakage for {group:?} ({first:?} vs {second:?})")]
    CrossSplitLeak {
        group: String,
        first: DatasetSplit,
        second: DatasetSplit,
    },
    #[error("split count mismatch in {pack}: expected {expected:?}, got {actual:?}")]
    SplitCountMismatch {
        pack: &'static str,
        expected: SplitCounts,
        actual: SplitCounts,
    },
    #[error("split_lock_sha256 mismatch: expected {expected}, got {actual}")]
    SplitLockMismatch { expected: String, actual: String },
}

fn is_safe_relative(p: &str) -> bool {
    if p.is_empty() || p.contains('\\') {
        return false;
    }
    let path = Path::new(p);
    if path.is_absolute() {
        return false;
    }
    let mut has_normal = false;
    for c in path.components() {
        match c {
            Component::Normal(_) => has_normal = true,
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return false,
        }
    }
    has_normal
}

fn check_path(id: &str, p: &str) -> Result<(), ManifestError> {
    if !is_safe_relative(p) {
        return Err(ManifestError::UnsafePath {
            id: id.to_owned(),
            path: p.to_owned(),
        });
    }
    Ok(())
}

fn check_sha(id: &str, sha: &str) -> Result<(), ManifestError> {
    if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(ManifestError::InvalidSha256 {
            id: id.to_owned(),
            sha256: sha.to_owned(),
        });
    }
    Ok(())
}

fn check_roi(
    id: &str,
    b: [u32; 4],
    w: u32,
    h: u32,
    reason: &'static str,
) -> Result<(), ManifestError> {
    if !(b[0] < b[2] && b[1] < b[3] && b[2] <= w && b[3] <= h) {
        return Err(ManifestError::InvalidGeometry {
            id: id.to_owned(),
            reason,
        });
    }
    Ok(())
}

fn bump_count(c: &mut SplitCounts, split: DatasetSplit) {
    match split {
        DatasetSplit::Train => c.train += 1,
        DatasetSplit::Val => c.val += 1,
        DatasetSplit::LockedHoldout => c.holdout += 1,
    }
}

impl DataManifest {
    /// Loads and validates a v1.0.0 `data/manifest.json` file from disk.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ManifestError> {
        let path = path.as_ref();
        let text = fs::read_to_string(path).map_err(|source| ManifestError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_json_str(&text)
    }

    /// Parses and validates a v1.0.0 manifest JSON string.
    pub fn from_json_str(json: &str) -> Result<Self, ManifestError> {
        let manifest: Self = serde_json::from_str(json)?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Computes the canonical `split_lock_sha256` matching `data/fetch_and_verify.py`.
    pub fn compute_split_lock_sha256(&self) -> String {
        let mut lines = Vec::with_capacity(self.rgbd_scenes.len() + self.human_scenes.len());
        for e in &self.rgbd_scenes {
            lines.push(format!(
                "rgbd|{}|{}|{}",
                e.id,
                e.physical_scene_id,
                e.split.manifest_token()
            ));
        }
        for e in &self.human_scenes {
            lines.push(format!(
                "human|{}|{}|{}",
                e.id,
                e.physical_scene_id,
                e.split.manifest_token()
            ));
        }
        lines.sort();
        let mut hasher = Sha256::new();
        hasher.update(lines.join("\n").as_bytes());
        hex::encode(hasher.finalize())
    }

    /// Validates schema version, unique IDs, safe relative paths, SHA-256 digests, ROI bounds,
    /// zero cross-split `physical_scene_id` leakage, split counts, and `split_lock_sha256`.
    pub fn validate(&self) -> Result<(), ManifestError> {
        if self.schema_version != MANIFEST_SCHEMA_VERSION {
            return Err(ManifestError::UnsupportedSchema(
                self.schema_version.clone(),
            ));
        }
        check_path(
            "sensor_noise_calibration",
            &self.sensor_noise_calibration.path,
        )?;
        check_sha(
            "sensor_noise_calibration",
            &self.sensor_noise_calibration.sha256,
        )?;
        check_sha("split_policy", &self.split_policy.split_lock_sha256)?;

        let fx = &self.ci_fixture;
        check_sha(&fx.id, &fx.rgb_sha256)?;
        check_sha(&fx.id, &fx.depth_sha256)?;
        if fx.rgb_bytes != u64::from(fx.width) * u64::from(fx.height) * 3 {
            return Err(ManifestError::InvalidGeometry {
                id: fx.id.clone(),
                reason: "fixture rgb_bytes != width * height * 3",
            });
        }
        if fx.depth_bytes != u64::from(fx.width) * u64::from(fx.height) * 4 {
            return Err(ManifestError::InvalidGeometry {
                id: fx.id.clone(),
                reason: "fixture depth_bytes != width * height * 4",
            });
        }
        check_roi(
            &fx.id,
            fx.target_roi_xyxy_px,
            fx.width,
            fx.height,
            "fixture target_roi",
        )?;
        check_roi(
            &fx.id,
            fx.background_roi_xyxy_px,
            fx.width,
            fx.height,
            "fixture background_roi",
        )?;

        let [z_lo, z_hi] = self.depth_validity_bounds_m;
        let mut rgbd_ids = BTreeSet::new();
        let mut rgbd_groups: BTreeMap<&str, DatasetSplit> = BTreeMap::new();
        let mut rgbd_counts = SplitCounts {
            train: 0,
            val: 0,
            holdout: 0,
        };
        for e in &self.rgbd_scenes {
            if !rgbd_ids.insert(e.id.as_str()) {
                return Err(ManifestError::DuplicateId(e.id.clone()));
            }
            check_path(&e.id, &e.image_path)?;
            check_path(&e.id, &e.depth_path)?;
            check_sha(&e.id, &e.image_sha256)?;
            check_sha(&e.id, &e.depth_sha256)?;
            if e.depth_bytes != u64::from(e.width) * u64::from(e.height) * 4 {
                return Err(ManifestError::InvalidGeometry {
                    id: e.id.clone(),
                    reason: "depth_bytes != width * height * 4",
                });
            }
            if !e.subject_depth_m.is_finite()
                || e.subject_depth_m < z_lo
                || e.subject_depth_m > z_hi
            {
                return Err(ManifestError::InvalidGeometry {
                    id: e.id.clone(),
                    reason: "subject_depth_m outside depth_validity_bounds_m",
                });
            }
            check_roi(
                &e.id,
                e.target_roi.bbox_xyxy_px,
                e.width,
                e.height,
                "target_roi",
            )?;
            if let Some(bg) = &e.background_roi {
                check_roi(&e.id, bg.bbox_xyxy_px, e.width, e.height, "background_roi")?;
            }
            if let Some(&prev) = rgbd_groups.get(e.physical_scene_id.as_str()) {
                if prev != e.split {
                    return Err(ManifestError::CrossSplitLeak {
                        group: e.physical_scene_id.clone(),
                        first: prev,
                        second: e.split,
                    });
                }
            } else {
                rgbd_groups.insert(e.physical_scene_id.as_str(), e.split);
            }
            bump_count(&mut rgbd_counts, e.split);
        }
        if rgbd_counts != self.split_policy.rgbd_counts {
            return Err(ManifestError::SplitCountMismatch {
                pack: "rgbd_scenes",
                expected: self.split_policy.rgbd_counts,
                actual: rgbd_counts,
            });
        }

        let mut human_ids = BTreeSet::new();
        let mut human_groups: BTreeMap<&str, DatasetSplit> = BTreeMap::new();
        let mut human_counts = SplitCounts {
            train: 0,
            val: 0,
            holdout: 0,
        };
        for e in &self.human_scenes {
            if !human_ids.insert(e.id.as_str()) {
                return Err(ManifestError::DuplicateId(e.id.clone()));
            }
            check_path(&e.id, &e.image_path)?;
            check_sha(&e.id, &e.image_sha256)?;
            check_sha(&e.id, &e.upstream_sha256)?;
            for bx in &e.boxes {
                check_roi(&e.id, bx.bbox_xyxy_px, e.width, e.height, "human box")?;
            }
            if let Some(&prev) = human_groups.get(e.physical_scene_id.as_str()) {
                if prev != e.split {
                    return Err(ManifestError::CrossSplitLeak {
                        group: e.physical_scene_id.clone(),
                        first: prev,
                        second: e.split,
                    });
                }
            } else {
                human_groups.insert(e.physical_scene_id.as_str(), e.split);
            }
            bump_count(&mut human_counts, e.split);
        }
        if human_counts != self.split_policy.human_counts {
            return Err(ManifestError::SplitCountMismatch {
                pack: "human_scenes",
                expected: self.split_policy.human_counts,
                actual: human_counts,
            });
        }

        let got_lock = self.compute_split_lock_sha256();
        if got_lock != self.split_policy.split_lock_sha256 {
            return Err(ManifestError::SplitLockMismatch {
                expected: self.split_policy.split_lock_sha256.clone(),
                actual: got_lock,
            });
        }
        Ok(())
    }

    /// Iterates RGB-D scenes belonging strictly to `split`.
    pub fn rgbd_in_split(&self, split: DatasetSplit) -> impl Iterator<Item = &RgbdSceneEntry> {
        self.rgbd_scenes.iter().filter(move |e| e.split == split)
    }

    /// Iterates human-subject scenes belonging strictly to `split`.
    pub fn human_in_split(&self, split: DatasetSplit) -> impl Iterator<Item = &HumanSceneEntry> {
        self.human_scenes.iter().filter(move |e| e.split == split)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repo_manifest_path() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/manifest.json")
    }

    #[test]
    fn loads_real_v1_manifest_and_verifies_splits_and_lock() {
        let m = DataManifest::load(repo_manifest_path()).unwrap();
        assert_eq!(m.schema_version, "1.0.0");
        assert_eq!(m.suite_name, "ricoh-gr-af-bench-v1");
        assert_eq!(m.rgbd_scenes.len(), 150);
        assert_eq!(m.rgbd_in_split(DatasetSplit::Train).count(), 45);
        assert_eq!(m.rgbd_in_split(DatasetSplit::Val).count(), 30);
        assert_eq!(m.rgbd_in_split(DatasetSplit::LockedHoldout).count(), 75);
        assert_eq!(m.human_scenes.len(), 80);
        assert_eq!(m.human_in_split(DatasetSplit::Train).count(), 24);
        assert_eq!(m.human_in_split(DatasetSplit::Val).count(), 16);
        assert_eq!(m.human_in_split(DatasetSplit::LockedHoldout).count(), 40);
        assert_eq!(m.required_rgbd_regime_tags.len(), 15);
        assert_eq!(
            m.split_policy.split_lock_sha256,
            "a26103a9d642c133583b86dcf35a4d68b2f0951716f54ea4ebd53d48feafdcde"
        );
        // Every required RGB-D regime is non-empty across all 3 splits.
        for tag in &m.required_rgbd_regime_tags {
            for split in [
                DatasetSplit::Train,
                DatasetSplit::Val,
                DatasetSplit::LockedHoldout,
            ] {
                assert!(
                    m.rgbd_in_split(split).any(|s| s.has_regime(tag)),
                    "missing {tag} in {split:?}"
                );
            }
        }
    }

    #[test]
    fn rejects_duplicate_traversal_bad_sha_leak_and_bad_lock() {
        let base = DataManifest::load(repo_manifest_path()).unwrap();

        let mut bad_ver = base.clone();
        bad_ver.schema_version = "0.9.0".into();
        assert!(matches!(
            bad_ver.validate(),
            Err(ManifestError::UnsupportedSchema(_))
        ));

        let mut dup = base.clone();
        dup.rgbd_scenes[1].id = dup.rgbd_scenes[0].id.clone();
        assert!(matches!(dup.validate(), Err(ManifestError::DuplicateId(_))));

        for bad_path in ["../etc/passwd", "/abs/path", ".", "./", r"cache\a.png", ""] {
            let mut trav = base.clone();
            trav.rgbd_scenes[0].image_path = bad_path.into();
            assert!(
                matches!(trav.validate(), Err(ManifestError::UnsafePath { .. })),
                "expected UnsafePath for {bad_path:?}"
            );
        }

        let mut bad_sha = base.clone();
        bad_sha.rgbd_scenes[0].image_sha256 = "deadbeef".into();
        assert!(matches!(
            bad_sha.validate(),
            Err(ManifestError::InvalidSha256 { .. })
        ));

        let mut leak = base.clone();
        let train_group = leak
            .rgbd_in_split(DatasetSplit::Train)
            .next()
            .unwrap()
            .physical_scene_id
            .clone();
        let val_entry = leak
            .rgbd_scenes
            .iter_mut()
            .find(|e| e.split == DatasetSplit::Val)
            .unwrap();
        val_entry.physical_scene_id = train_group;
        assert!(matches!(
            leak.validate(),
            Err(ManifestError::CrossSplitLeak { .. })
        ));

        let mut bad_lock = base;
        bad_lock.split_policy.split_lock_sha256 = "0".repeat(64);
        assert!(matches!(
            bad_lock.validate(),
            Err(ManifestError::SplitLockMismatch { .. })
        ));
    }
}
