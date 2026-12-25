//! Fail-closed pipeline error types.
//!
//! Per-item and per-source data faults (missing URLs, HTTP errors, corrupt
//! archives/images, degenerate depth, missing optional annotations) are NOT
//! returned as [`DataError`]; they are recorded as typed
//! [`crate::types::SkipReason`] counts in `pipeline_report.json`. Only
//! unapproved/missing SPDX licenses, missing/corrupt leakage fences, invalid
//! configuration, zero usable items (without `--allow-empty`), explicit
//! `--strict` violations, or fatal local I/O/verification failures fail closed.

use std::path::PathBuf;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DataError {
    #[error("unapproved or missing SPDX license for `{subject}`: `{license}` (allowed: Apache-2.0, MIT, BSD-2-Clause, BSD-3-Clause, CC0-1.0, CC-BY-2.0, CC-BY-3.0, CC-BY-4.0, CC-PDM-1.0, Public-Domain, Unlicense)")]
    UnapprovedLicense { subject: String, license: String },

    #[error("invalid source registry `{path}`: {reason}")]
    InvalidConfig { path: PathBuf, reason: String },

    #[error("invalid camera profile `{profile}`: {reason}")]
    InvalidCamera { profile: String, reason: String },

    #[error("leakage fence failed closed ({path}): {reason}")]
    LeakageFence { path: PathBuf, reason: String },

    #[error("pipeline produced 0 usable items in stage `{stage}` (pass --allow-empty to permit)")]
    EmptyOutput { stage: &'static str },

    #[error("strict mode failed in stage `{stage}`: {skipped} skipped/faulted item(s) recorded")]
    StrictFailure { stage: &'static str, skipped: u64 },

    #[error("disk headroom below safety floor on `{path}`: {free_pct:.2}% free < {min_free_pct:.2}% required")]
    DiskHeadroom {
        path: PathBuf,
        free_pct: f64,
        min_free_pct: f64,
    },

    #[error("shard format error ({path}): {reason}")]
    ShardFormat { path: PathBuf, reason: String },

    #[error("verification failed: {0}")]
    VerificationFailed(String),

    #[error("noise calibration error ({path}): {reason}")]
    Calibration { path: PathBuf, reason: String },

    #[error("I/O error on `{path}`: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("JSON error ({context}): {source}")]
    Json {
        context: String,
        #[source]
        source: serde_json::Error,
    },
}

pub type DataResult<T> = Result<T, DataError>;

impl DataError {
    pub fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            path: path.into(),
            source,
        }
    }

    pub fn json(context: impl Into<String>, source: serde_json::Error) -> Self {
        Self::Json {
            context: context.into(),
            source,
        }
    }
}
