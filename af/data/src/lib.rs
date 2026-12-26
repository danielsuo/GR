//! `gr-af-data`: fault-tolerant, camera-agnostic, raw-to-final autofocus
//! training data pipeline (zero stored or re-hosted datasets).
//!
//! Stages:
//! - [`fetch::run_fetch`]: download upstream artifacts with bounded retries,
//!   mirror fallback, HTTP `Range` resume, `--local-dir`, and `--min-free-pct`.
//! - [`dedup::run_dedup`]: stream archives, enforce strict per-item SPDX,
//!   decode sRGB / unclipped linear RAW & HDR / depth / dual-pixel, apply the
//!   un-bypassable 230-entry benchmark leakage fence, deterministically split
//!   `95/5` by scene/room/video/author group, and emit `AFDCAN01` bundles.
//! - [`build::run_build`]: render exact forward-optics sensor shards
//!   (`AFDSHD01`) via unmodified `gr-sim-camera` for `--camera <profile>`
//!   (default `ricoh_gr4`), merging optional permissive teacher overlays and
//!   preserving strict `obs` / `gt` / `meta` separation.
//! - [`verify::run_verify`]: independently re-verify SHA-256, SPDX, zero
//!   leakage, zero cross-split group overlap, zero oracle `obs` fields,
//!   finiteness, and physics bounds.

pub mod build;
pub mod camera;
pub mod canonical;
pub mod config;
pub mod cross_zone;
pub mod decode;
pub mod dedup;
pub mod disk;
pub mod error;
pub mod fetch;
pub mod leakage;
pub mod phash;
pub mod report;
pub mod shard;
pub mod types;
pub mod verify;

pub use camera::{CameraProfile, CfaPattern, LensMount, PhaseSensorKind, DEFAULT_CAMERA_ID};
pub use config::{SourceAdapter, SourceRegistry, SourceSpec};
pub use error::{DataError, DataResult};
pub use leakage::LeakageFence;
pub use report::PipelineReport;
pub use types::{CorpusSplit, DepthKind, Modality, ShardKind, SkipReason, SpdxLicense, ValidMask};
