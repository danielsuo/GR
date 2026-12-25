//! Machine-readable `pipeline_report.json` with exact typed [`SkipReason`]
//! counts, per-source provenance/leakage stats, and nearest-neighbor distances.

use crate::config::SourceSpec;
use crate::disk::{write_json_atomic, DiskStats};
use crate::error::{DataError, DataResult};
use crate::types::{Modality, SkipReason, SpdxLicense};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

pub const REPORT_SCHEMA: &str = "af_data_pipeline_report_v1";
const MAX_SAMPLE_EVENTS: usize = 64;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkipEvent {
    pub stage: String,
    pub source_id: String,
    pub reason: SkipReason,
    pub item: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceReport {
    pub source_id: String,
    pub modality: Modality,
    pub spdx: SpdxLicense,
    pub license_url: String,
    pub annotation_spdx: Option<SpdxLicense>,
    pub artifacts_requested: u64,
    pub artifacts_ready: u64,
    pub artifacts_downloaded: u64,
    pub artifacts_resumed: u64,
    pub artifacts_from_mirror: u64,
    pub bytes_downloaded: u64,
    pub bytes_purged: u64,
    pub raw_candidates: u64,
    pub accepted_total: u64,
    pub accepted_train: u64,
    pub accepted_val: u64,
    pub rejected_license: u64,
    pub rejected_id_or_room: u64,
    pub rejected_hash: u64,
    pub rejected_duplicate: u64,
    pub min_accepted_dhash: Option<u32>,
    pub min_accepted_phash: Option<u32>,
    pub nearest_dhash_bench_id: Option<String>,
    pub nearest_phash_bench_id: Option<String>,
    pub min_rejected_dhash: Option<u32>,
    pub min_rejected_phash: Option<u32>,
    pub skip_counts: BTreeMap<SkipReason, u64>,
}

impl SourceReport {
    pub fn new(src: &SourceSpec) -> Self {
        Self {
            source_id: src.id.clone(),
            modality: src.modality,
            spdx: src.spdx,
            license_url: src.license_url.clone(),
            annotation_spdx: src.annotation_spdx,
            artifacts_requested: 0,
            artifacts_ready: 0,
            artifacts_downloaded: 0,
            artifacts_resumed: 0,
            artifacts_from_mirror: 0,
            bytes_downloaded: 0,
            bytes_purged: 0,
            raw_candidates: 0,
            accepted_total: 0,
            accepted_train: 0,
            accepted_val: 0,
            rejected_license: 0,
            rejected_id_or_room: 0,
            rejected_hash: 0,
            rejected_duplicate: 0,
            min_accepted_dhash: None,
            min_accepted_phash: None,
            nearest_dhash_bench_id: None,
            nearest_phash_bench_id: None,
            min_rejected_dhash: None,
            min_rejected_phash: None,
            skip_counts: BTreeMap::new(),
        }
    }

    pub fn record_skip(&mut self, reason: SkipReason, count: u64) {
        if count == 0 {
            return;
        }
        *self.skip_counts.entry(reason).or_insert(0) += count;
        match reason {
            SkipReason::RejectedItemLicense => self.rejected_license += count,
            SkipReason::LeakageForbiddenDataset
            | SkipReason::LeakageSceneOrRoom
            | SkipReason::LeakageImageId
            | SkipReason::LeakageAuthorOrOwner
            | SkipReason::LeakageFlickrId
            | SkipReason::LeakageUrl => self.rejected_id_or_room += count,
            SkipReason::LeakageExactSha256
            | SkipReason::LeakageDhashNearDup
            | SkipReason::LeakagePhashNearDup => self.rejected_hash += count,
            SkipReason::DuplicateIntraCorpus => self.rejected_duplicate += count,
            _ => {}
        }
    }

    pub fn observe_accepted_nn(&mut self, dh: u32, dh_id: &str, ph: u32, ph_id: &str) {
        if self.min_accepted_dhash.is_none_or(|cur| dh < cur) {
            self.min_accepted_dhash = Some(dh);
            self.nearest_dhash_bench_id = Some(dh_id.to_string());
        }
        if self.min_accepted_phash.is_none_or(|cur| ph < cur) {
            self.min_accepted_phash = Some(ph);
            self.nearest_phash_bench_id = Some(ph_id.to_string());
        }
    }

    pub fn observe_rejected_hash(&mut self, dh: u32, ph: u32) {
        if self.min_rejected_dhash.is_none_or(|cur| dh < cur) {
            self.min_rejected_dhash = Some(dh);
        }
        if self.min_rejected_phash.is_none_or(|cur| ph < cur) {
            self.min_rejected_phash = Some(ph);
        }
    }

    pub fn merge_from(&mut self, other: &Self) {
        self.artifacts_requested += other.artifacts_requested;
        self.artifacts_ready += other.artifacts_ready;
        self.artifacts_downloaded += other.artifacts_downloaded;
        self.artifacts_resumed += other.artifacts_resumed;
        self.artifacts_from_mirror += other.artifacts_from_mirror;
        self.bytes_downloaded += other.bytes_downloaded;
        self.bytes_purged += other.bytes_purged;
        self.raw_candidates += other.raw_candidates;
        self.accepted_total += other.accepted_total;
        self.accepted_train += other.accepted_train;
        self.accepted_val += other.accepted_val;
        self.rejected_license += other.rejected_license;
        self.rejected_id_or_room += other.rejected_id_or_room;
        self.rejected_hash += other.rejected_hash;
        self.rejected_duplicate += other.rejected_duplicate;
        if let Some(dh) = other.min_accepted_dhash {
            if self.min_accepted_dhash.is_none_or(|c| dh < c) {
                self.min_accepted_dhash = Some(dh);
                self.nearest_dhash_bench_id = other.nearest_dhash_bench_id.clone();
            }
        }
        if let Some(ph) = other.min_accepted_phash {
            if self.min_accepted_phash.is_none_or(|c| ph < c) {
                self.min_accepted_phash = Some(ph);
                self.nearest_phash_bench_id = other.nearest_phash_bench_id.clone();
            }
        }
        if let Some(dh) = other.min_rejected_dhash {
            if self.min_rejected_dhash.is_none_or(|c| dh < c) {
                self.min_rejected_dhash = Some(dh);
            }
        }
        if let Some(ph) = other.min_rejected_phash {
            if self.min_rejected_phash.is_none_or(|c| ph < c) {
                self.min_rejected_phash = Some(ph);
            }
        }
        for (&r, &c) in &other.skip_counts {
            *self.skip_counts.entry(r).or_insert(0) += c;
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineReport {
    pub schema: String,
    pub camera_id: String,
    pub fence_manifest_sha256: Option<String>,
    pub fence_entry_count: Option<usize>,
    pub stages_completed: Vec<String>,
    pub stage_elapsed_s: BTreeMap<String, f64>,
    pub skip_counts: BTreeMap<SkipReason, u64>,
    pub sources: BTreeMap<String, SourceReport>,
    pub rejected_registry_count: usize,
    pub total_accepted_images: u64,
    pub total_accepted_train: u64,
    pub total_accepted_val: u64,
    pub total_tuples_built: BTreeMap<String, u64>,
    pub bytes_purged_total: u64,
    pub disk_stats: Option<DiskStats>,
    pub sample_events: Vec<SkipEvent>,
}

impl PipelineReport {
    pub fn new(camera_id: impl Into<String>, rejected_registry_count: usize) -> Self {
        Self {
            schema: REPORT_SCHEMA.to_string(),
            camera_id: camera_id.into(),
            fence_manifest_sha256: None,
            fence_entry_count: None,
            stages_completed: Vec::new(),
            stage_elapsed_s: BTreeMap::new(),
            skip_counts: BTreeMap::new(),
            sources: BTreeMap::new(),
            rejected_registry_count,
            total_accepted_images: 0,
            total_accepted_train: 0,
            total_accepted_val: 0,
            total_tuples_built: BTreeMap::new(),
            bytes_purged_total: 0,
            disk_stats: None,
            sample_events: Vec::new(),
        }
    }

    pub fn load_or_new(path: &Path, camera_id: &str, rejected_registry_count: usize) -> Self {
        if let Ok(text) = fs::read_to_string(path) {
            if let Ok(mut rep) = serde_json::from_str::<Self>(&text) {
                if rep.schema == REPORT_SCHEMA {
                    rep.camera_id = camera_id.to_string();
                    if rejected_registry_count > 0 {
                        rep.rejected_registry_count = rejected_registry_count;
                    }
                    return rep;
                }
            }
        }
        Self::new(camera_id, rejected_registry_count)
    }

    pub fn save(&self, path: &Path) -> DataResult<()> {
        write_json_atomic(path, self)
    }

    pub fn load(path: &Path) -> DataResult<Self> {
        let text = fs::read_to_string(path).map_err(|e| DataError::io(path, e))?;
        serde_json::from_str(&text).map_err(|e| DataError::json(path.display().to_string(), e))
    }

    pub fn ensure_source(&mut self, src: &SourceSpec) -> &mut SourceReport {
        self.sources
            .entry(src.id.clone())
            .or_insert_with(|| SourceReport::new(src))
    }

    pub fn record_global_skip(&mut self, reason: SkipReason, count: u64) {
        if count == 0 {
            return;
        }
        *self.skip_counts.entry(reason).or_insert(0) += count;
    }

    pub fn record_source_skip(&mut self, src: &SourceSpec, reason: SkipReason, count: u64) {
        if count == 0 {
            return;
        }
        self.ensure_source(src).record_skip(reason, count);
        self.record_global_skip(reason, count);
    }

    pub fn push_event(&mut self, ev: SkipEvent) {
        if self.sample_events.len() < MAX_SAMPLE_EVENTS {
            self.sample_events.push(ev);
        }
    }

    pub fn strict_fault_count(&self) -> u64 {
        self.skip_counts
            .iter()
            .filter(|(r, _)| r.is_strict_fault())
            .map(|(_, &c)| c)
            .sum()
    }

    pub fn mark_stage(&mut self, stage: &str, elapsed_s: f64) {
        if !self.stages_completed.iter().any(|s| s == stage) {
            self.stages_completed.push(stage.to_string());
        }
        self.stage_elapsed_s.insert(stage.to_string(), elapsed_s);
    }

    pub fn recompute_totals(&mut self) {
        self.total_accepted_images = self.sources.values().map(|s| s.accepted_total).sum();
        self.total_accepted_train = self.sources.values().map(|s| s.accepted_train).sum();
        self.total_accepted_val = self.sources.values().map(|s| s.accepted_val).sum();
        let src_purged: u64 = self.sources.values().map(|s| s.bytes_purged).sum();
        if src_purged > self.bytes_purged_total {
            self.bytes_purged_total = src_purged;
        }
    }

    pub fn merge_from(&mut self, other: &Self) {
        if self.fence_manifest_sha256.is_none() {
            self.fence_manifest_sha256 = other.fence_manifest_sha256.clone();
        }
        if self.fence_entry_count.is_none() {
            self.fence_entry_count = other.fence_entry_count;
        }
        for st in &other.stages_completed {
            if !self.stages_completed.contains(st) {
                self.stages_completed.push(st.clone());
            }
        }
        for (k, &v) in &other.stage_elapsed_s {
            let e = self.stage_elapsed_s.entry(k.clone()).or_insert(0.0);
            if v > *e {
                *e = v;
            }
        }
        for (&r, &c) in &other.skip_counts {
            *self.skip_counts.entry(r).or_insert(0) += c;
        }
        for (id, sr) in &other.sources {
            match self.sources.get_mut(id) {
                Some(cur) => cur.merge_from(sr),
                None => {
                    self.sources.insert(id.clone(), sr.clone());
                }
            }
        }
        for (k, &v) in &other.total_tuples_built {
            *self.total_tuples_built.entry(k.clone()).or_insert(0) += v;
        }
        self.bytes_purged_total += other.bytes_purged_total;
        self.rejected_registry_count = self
            .rejected_registry_count
            .max(other.rejected_registry_count);
        for ev in &other.sample_events {
            self.push_event(ev.clone());
        }
        self.recompute_totals();
    }
}
