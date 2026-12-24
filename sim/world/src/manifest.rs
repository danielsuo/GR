//! Typed loader seam for `data/manifest.json` (RGB-D, human-subject, and DNG calibration assets
//! cached locally under gitignored `data/cache/`).
//!
//! Unknown extra fields are ignored on deserialize so the dataset manifest can carry rich
//! provenance metadata without breaking `gr-sim-world`.

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use thiserror::Error;

/// Locked 3-way dataset split partition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetSplit {
    Train,
    Val,
    #[serde(alias = "holdout")]
    LockedHoldout,
}

/// One checksummed asset or scene entry in `data/manifest.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManifestEntry {
    pub id: String,
    pub split: DatasetSplit,
    /// Relative path beneath `data/` (typically `cache/...` or `fixtures/...`).
    pub path: String,
    /// Optional 64-character lowercase/uppercase hex SHA-256 digest of the primary file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Optional companion depth-map path relative to `data/`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth_path: Option<String>,
    /// Optional source dataset / license labels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    /// Optional regime tags (aligned with [`crate::ScenarioKind::label`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub regimes: Vec<String>,
}

/// Top-level `data/manifest.json` representation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DataManifest {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(alias = "scenes", alias = "items", default)]
    pub entries: Vec<ManifestEntry>,
}

const fn default_schema_version() -> u32 {
    1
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
    #[error("duplicate manifest entry id {0:?}")]
    DuplicateId(String),
    #[error("manifest entry {id:?} has unsafe non-relative path {path:?}")]
    UnsafePath { id: String, path: String },
    #[error("manifest entry {id:?} has invalid SHA-256 {sha256:?} (expected 64 hex chars)")]
    InvalidSha256 { id: String, sha256: String },
}

fn is_safe_relative(p: &str) -> bool {
    use std::path::Component;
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

impl DataManifest {
    /// Loads and validates a `data/manifest.json` file from disk.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ManifestError> {
        let path = path.as_ref();
        let text = fs::read_to_string(path).map_err(|source| ManifestError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_json_str(&text)
    }

    /// Parses and validates a manifest JSON string.
    pub fn from_json_str(json: &str) -> Result<Self, ManifestError> {
        let manifest: Self = serde_json::from_str(json)?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Validates unique IDs (preventing cross-split duplication), safe relative paths, and
    /// 64-hex-char SHA-256 digests when present.
    pub fn validate(&self) -> Result<(), ManifestError> {
        let mut seen = BTreeSet::new();
        for e in &self.entries {
            if !seen.insert(e.id.as_str()) {
                return Err(ManifestError::DuplicateId(e.id.clone()));
            }
            for p in std::iter::once(e.path.as_str()).chain(e.depth_path.as_deref()) {
                if !is_safe_relative(p) {
                    return Err(ManifestError::UnsafePath {
                        id: e.id.clone(),
                        path: p.to_owned(),
                    });
                }
            }
            if let Some(sha) = &e.sha256 {
                if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(ManifestError::InvalidSha256 {
                        id: e.id.clone(),
                        sha256: sha.clone(),
                    });
                }
            }
        }
        Ok(())
    }

    /// Iterates entries belonging strictly to `split`.
    pub fn entries_in_split(&self, split: DatasetSplit) -> impl Iterator<Item = &ManifestEntry> {
        self.entries.iter().filter(move |e| e.split == split)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_parses_splits_and_rejects_duplicates_traversal_and_bad_sha() {
        let sha = "a".repeat(64);
        let ok = format!(
            r#"{{
                "schema_version": 1,
                "extra_meta": "ignored",
                "entries": [
                    {{"id": "s1", "split": "train", "path": "cache/s1.png", "depth_path": "cache/s1_d.png", "sha256": "{sha}", "regimes": ["dim_indoor"]}},
                    {{"id": "s2", "split": "holdout", "path": "cache/s2.png"}}
                ]
            }}"#
        );
        let m = DataManifest::from_json_str(&ok).unwrap();
        assert_eq!(m.entries_in_split(DatasetSplit::Train).count(), 1);
        assert_eq!(m.entries_in_split(DatasetSplit::Val).count(), 0);
        assert_eq!(m.entries_in_split(DatasetSplit::LockedHoldout).count(), 1);

        let dup = r#"{"entries":[{"id":"s1","split":"train","path":"cache/a"},{"id":"s1","split":"val","path":"cache/b"}]}"#;
        assert!(matches!(
            DataManifest::from_json_str(dup),
            Err(ManifestError::DuplicateId(_))
        ));

        for bad_path in ["../etc/passwd", "/abs/path", ".", "./", r"cache\\a.png", ""] {
            let trav =
                format!(r#"{{"entries":[{{"id":"s1","split":"train","path":"{bad_path}"}}]}}"#);
            assert!(
                matches!(
                    DataManifest::from_json_str(&trav),
                    Err(ManifestError::UnsafePath { .. })
                ),
                "expected UnsafePath for {bad_path:?}"
            );
        }

        let bad_sha =
            r#"{"entries":[{"id":"s1","split":"train","path":"cache/a","sha256":"deadbeef"}]}"#;
        assert!(matches!(
            DataManifest::from_json_str(bad_sha),
            Err(ManifestError::InvalidSha256 { .. })
        ));
    }
}
