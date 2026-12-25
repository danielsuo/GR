//! Un-bypassable, fail-closed multi-layer zero-leakage gate against all 230
//! entries (150 RGB-D + 80 human) of `ricoh-gr-af-bench-v1`.
//!
//! Reads ONLY the label-free `af/data/bench_leakage_fence.json` and declarative
//! `data/manifest.json` metadata. NEVER opens or reads any cached `train`,
//! `val`, or `holdout` image/depth pixel file.

use crate::disk::sha256_hex;
use crate::error::{DataError, DataResult};
use crate::phash::{compute_multicrop_hashes_rgb8, hamming64, PerceptualHash, MULTI_CROP_VIEWS};
use crate::types::{CorpusSplit, SkipReason};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs;
use std::path::Path;

pub const FENCE_SCHEMA: &str = "af_bench_leakage_fence_v1";
pub const EXPECTED_RGBD_COUNT: usize = 150;
pub const EXPECTED_HUMAN_COUNT: usize = 80;
pub const EXPECTED_TOTAL_COUNT: usize = EXPECTED_RGBD_COUNT + EXPECTED_HUMAN_COUNT;

/// Minimum allowed Hamming distance for `dHash64` (rejects `<= 10`).
pub const MIN_DHASH_DIST: u32 = 11;
/// Minimum allowed Hamming distance for `pHash64` (rejects `<= 11`).
pub const MIN_PHASH_DIST: u32 = 12;

/// Validation-split percentage for deterministic scene-grouped 95/5 splitting.
pub const VAL_SPLIT_BPS: u64 = 500; // 5.00% of 10,000

/// Dataset families/splits completely blocked at the source boundary.
const FORBIDDEN_DATASET_SUBSTRS: &[&str] = &[
    "middlebury",
    "eth3d",
    "bop_hope",
    "diode",
    "coco_val",
    "val2017",
    "open_images_v5_val",
    "open_images_v6_val",
    "open_images_v7_val",
    "open_images_val",
    "openimages_val",
    "open_images_test",
    "openimages_test",
];

#[derive(Debug, Deserialize)]
struct RawFenceEntry {
    kind: String,
    id: String,
    dataset: String,
    physical_scene_id: String,
    image_sha256: String,
    upstream_sha256: String,
    dhash64: String,
    phash64: String,
    dhash64_hflip: String,
    phash64_hflip: String,
    source_url: String,
}

#[derive(Debug, Deserialize)]
struct RawFence {
    schema: String,
    manifest_sha256: String,
    split_lock_sha256: String,
    forbidden_rgbd_datasets: Vec<String>,
    forbidden_human_datasets: Vec<String>,
    forbidden_physical_scene_ids: Vec<String>,
    entry_count: usize,
    rgbd_entry_count: usize,
    human_entry_count: usize,
    entries: Vec<RawFenceEntry>,
}

#[derive(Debug, Deserialize)]
struct RawSplitPolicy {
    split_lock_sha256: String,
}

#[derive(Debug, Deserialize)]
struct RawManifestScene {
    id: String,
    dataset: String,
    physical_scene_id: String,
    image_sha256: String,
    upstream_sha256: Option<String>,
    depth_sha256: Option<String>,
    source_url: Option<String>,
    landing_url: Option<String>,
    author: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawManifest {
    split_policy: RawSplitPolicy,
    rgbd_scenes: Vec<RawManifestScene>,
    human_scenes: Vec<RawManifestScene>,
}

/// Candidate metadata inspected before and after decoding.
#[derive(Debug, Clone, Default)]
pub struct CandidateMeta<'a> {
    pub dataset_id: &'a str,
    pub image_id: &'a str,
    pub scene_or_room: &'a str,
    pub raw_sha256: &'a str,
    pub source_url: Option<&'a str>,
    pub landing_url: Option<&'a str>,
    pub author: Option<&'a str>,
    pub author_profile_url: Option<&'a str>,
    pub flickr_photo_id: Option<&'a str>,
}

/// Perceptual-hash nearest-neighbor summary across all 9 views × 230 entries × {orig, hflip}.
#[derive(Debug, Clone)]
pub struct HashCheckResult {
    pub orig: PerceptualHash,
    pub hflip: PerceptualHash,
    pub views: [PerceptualHash; MULTI_CROP_VIEWS],
    pub min_dhash: u32,
    pub min_dhash_bench_id: String,
    pub min_phash: u32,
    pub min_phash_bench_id: String,
}

/// Verified, immutable benchmark leakage fence.
#[derive(Debug, Clone)]
pub struct LeakageFence {
    pub manifest_sha256: String,
    pub split_lock_sha256: String,
    pub entry_count: usize,
    pub rgbd_count: usize,
    pub human_count: usize,
    forbidden_datasets: HashSet<String>,
    forbidden_scenes: HashSet<String>,
    forbidden_ids: HashSet<String>,
    forbidden_coco_nums: HashSet<String>,
    forbidden_oi_ids: HashSet<String>,
    forbidden_sha256: HashSet<String>,
    forbidden_urls: HashSet<String>,
    forbidden_flickr_photos: HashSet<String>,
    forbidden_flickr_owners: HashSet<String>,
    forbidden_authors: HashSet<String>,
    bench_ids: Vec<String>,
    dhash: Vec<u64>,
    dhash_hflip: Vec<u64>,
    phash: Vec<u64>,
    phash_hflip: Vec<u64>,
}

pub fn norm_url(url: &str) -> String {
    let u = url.trim().to_ascii_lowercase();
    let u = u
        .strip_prefix("https://")
        .or_else(|| u.strip_prefix("http://"))
        .unwrap_or(&u);
    u.trim_end_matches('/').to_string()
}

pub fn norm_text(s: &str) -> String {
    s.split_whitespace()
        .map(|w| w.to_lowercase())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Extracts Flickr photo ID from `flickr.com/photos/<owner>/<id>` or
/// `static[.]flickr.com/<server>/<id>_<secret>...`.
pub fn extract_flickr_photo_id(url: &str) -> Option<String> {
    let lc = url.trim().to_ascii_lowercase();
    if let Some(pos) = lc.find("flickr.com/photos/") {
        let rest = &lc[pos + "flickr.com/photos/".len()..];
        let mut parts = rest.split(['/', '?', '#']);
        let owner = parts.next()?;
        let pid = parts.next()?;
        if !owner.is_empty() && !pid.is_empty() && pid.bytes().all(|b| b.is_ascii_digit()) {
            return Some(pid.to_string());
        }
    }
    for needle in ["staticflickr.com/", "static.flickr.com/"] {
        if let Some(pos) = lc.find(needle) {
            let rest = &lc[pos + needle.len()..];
            let mut parts = rest.split('/');
            let server = parts.next()?;
            let file = parts.next()?;
            if !server.is_empty() && server.bytes().all(|b| b.is_ascii_digit()) {
                if let Some((pid, secret)) = file.split_once('_') {
                    if !pid.is_empty()
                        && !secret.is_empty()
                        && pid.bytes().all(|b| b.is_ascii_digit())
                    {
                        return Some(pid.to_string());
                    }
                }
            }
        }
    }
    None
}

/// Extracts Flickr owner slug/NSID from `flickr.com/{photos,people}/<owner>`.
pub fn extract_flickr_owner(url: &str) -> Option<String> {
    let lc = url.trim().to_ascii_lowercase();
    for needle in ["flickr.com/photos/", "flickr.com/people/"] {
        if let Some(pos) = lc.find(needle) {
            let rest = &lc[pos + needle.len()..];
            let owner = rest.split(['/', '?', '#']).next()?.trim();
            if !owner.is_empty() {
                return Some(owner.to_string());
            }
        }
    }
    None
}

fn parse_hex_u64(path: &Path, field: &str, s: &str) -> DataResult<u64> {
    if s.len() != 16 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(DataError::LeakageFence {
            path: path.to_path_buf(),
            reason: format!("invalid 16-hex {field}: `{s}`"),
        });
    }
    u64::from_str_radix(s, 16).map_err(|e| DataError::LeakageFence {
        path: path.to_path_buf(),
        reason: format!("invalid {field} `{s}`: {e}"),
    })
}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn strip_leading_zeros(s: &str) -> &str {
    let t = s.trim_start_matches('0');
    if t.is_empty() {
        "0"
    } else {
        t
    }
}

impl LeakageFence {
    /// Loads and cross-validates `bench_leakage_fence.json` against
    /// `data/manifest.json`. Fails closed on any missing file, schema mismatch,
    /// SHA-256 mismatch, count mismatch, or malformed hash.
    pub fn load(fence_path: &Path, manifest_path: &Path) -> DataResult<Self> {
        let fence_bytes = fs::read(fence_path).map_err(|e| DataError::LeakageFence {
            path: fence_path.to_path_buf(),
            reason: format!("cannot read fence: {e}"),
        })?;
        let manifest_bytes = fs::read(manifest_path).map_err(|e| DataError::LeakageFence {
            path: manifest_path.to_path_buf(),
            reason: format!("cannot read benchmark manifest: {e}"),
        })?;
        let actual_m_sha = sha256_hex(&manifest_bytes);

        let fence: RawFence =
            serde_json::from_slice(&fence_bytes).map_err(|e| DataError::LeakageFence {
                path: fence_path.to_path_buf(),
                reason: format!("corrupt fence JSON: {e}"),
            })?;
        let manifest: RawManifest =
            serde_json::from_slice(&manifest_bytes).map_err(|e| DataError::LeakageFence {
                path: manifest_path.to_path_buf(),
                reason: format!("corrupt manifest JSON: {e}"),
            })?;

        let fail = |reason: String| DataError::LeakageFence {
            path: fence_path.to_path_buf(),
            reason,
        };

        if fence.schema != FENCE_SCHEMA {
            return Err(fail(format!(
                "unsupported fence schema `{}` (expected `{FENCE_SCHEMA}`)",
                fence.schema
            )));
        }
        if fence.manifest_sha256.to_ascii_lowercase() != actual_m_sha {
            return Err(fail(format!(
                "manifest_sha256 mismatch: fence={} actual={actual_m_sha}",
                fence.manifest_sha256
            )));
        }
        if fence.split_lock_sha256 != manifest.split_policy.split_lock_sha256 {
            return Err(fail(
                "split_lock_sha256 mismatch against manifest".to_string(),
            ));
        }
        if manifest.rgbd_scenes.len() != EXPECTED_RGBD_COUNT
            || manifest.human_scenes.len() != EXPECTED_HUMAN_COUNT
        {
            return Err(fail(format!(
                "unexpected manifest counts: rgbd={} human={} (expected {EXPECTED_RGBD_COUNT}/{EXPECTED_HUMAN_COUNT})",
                manifest.rgbd_scenes.len(),
                manifest.human_scenes.len()
            )));
        }
        if fence.entry_count != EXPECTED_TOTAL_COUNT
            || fence.entries.len() != EXPECTED_TOTAL_COUNT
            || fence.rgbd_entry_count != EXPECTED_RGBD_COUNT
            || fence.human_entry_count != EXPECTED_HUMAN_COUNT
        {
            return Err(fail(format!(
                "unexpected fence counts: total={}/{} rgbd={} human={}",
                fence.entry_count,
                fence.entries.len(),
                fence.rgbd_entry_count,
                fence.human_entry_count
            )));
        }

        let mut forbidden_datasets = HashSet::new();
        for d in fence
            .forbidden_rgbd_datasets
            .iter()
            .chain(fence.forbidden_human_datasets.iter())
        {
            forbidden_datasets.insert(d.trim().to_ascii_lowercase());
        }
        let mut forbidden_scenes = HashSet::new();
        for s in &fence.forbidden_physical_scene_ids {
            let n = s.trim().to_ascii_lowercase();
            if !n.is_empty() {
                forbidden_scenes.insert(n);
            }
        }
        let mut forbidden_ids = HashSet::new();
        let mut forbidden_coco_nums = HashSet::new();
        let mut forbidden_oi_ids = HashSet::new();
        let mut forbidden_sha256 = HashSet::new();
        let mut forbidden_urls = HashSet::new();
        let mut forbidden_flickr_photos = HashSet::new();
        let mut forbidden_flickr_owners = HashSet::new();
        let mut forbidden_authors = HashSet::new();

        let mut manifest_id_sha = HashSet::with_capacity(EXPECTED_TOTAL_COUNT);
        for sc in manifest
            .rgbd_scenes
            .iter()
            .chain(manifest.human_scenes.iter())
        {
            if !is_sha256_hex(&sc.image_sha256) {
                return Err(fail(format!(
                    "manifest entry `{}` invalid image_sha256",
                    sc.id
                )));
            }
            let sha_lc = sc.image_sha256.to_ascii_lowercase();
            manifest_id_sha.insert((sc.id.clone(), sha_lc.clone()));
            forbidden_sha256.insert(sha_lc);
            if let Some(u) = &sc.upstream_sha256 {
                if !u.is_empty() {
                    if !is_sha256_hex(u) {
                        return Err(fail(format!(
                            "manifest entry `{}` invalid upstream_sha256",
                            sc.id
                        )));
                    }
                    forbidden_sha256.insert(u.to_ascii_lowercase());
                }
            }
            if let Some(d) = &sc.depth_sha256 {
                if !d.is_empty() && is_sha256_hex(d) {
                    forbidden_sha256.insert(d.to_ascii_lowercase());
                }
            }
            forbidden_datasets.insert(sc.dataset.trim().to_ascii_lowercase());
            let ps = sc.physical_scene_id.trim().to_ascii_lowercase();
            if !ps.is_empty() {
                forbidden_scenes.insert(ps);
            }
            let id_lc = sc.id.trim().to_ascii_lowercase();
            forbidden_ids.insert(id_lc.clone());
            if let Some(stem) = id_lc.strip_prefix("coco_") {
                if stem.bytes().all(|b| b.is_ascii_digit()) {
                    forbidden_coco_nums.insert(strip_leading_zeros(stem).to_string());
                }
            }
            if let Some(stem) = id_lc.strip_prefix("oi_") {
                forbidden_oi_ids.insert(stem.to_string());
            }
            for u in [sc.source_url.as_deref(), sc.landing_url.as_deref()]
                .into_iter()
                .flatten()
            {
                let nu = norm_url(u);
                if !nu.is_empty() {
                    forbidden_urls.insert(nu);
                }
                if let Some(pid) = extract_flickr_photo_id(u) {
                    forbidden_flickr_photos.insert(pid);
                }
                if let Some(own) = extract_flickr_owner(u) {
                    forbidden_flickr_owners.insert(own);
                }
            }
            if let Some(a) = &sc.author {
                let na = norm_text(a);
                if !na.is_empty() {
                    forbidden_authors.insert(na);
                }
            }
        }

        let mut seen_fence_ids = HashSet::with_capacity(EXPECTED_TOTAL_COUNT);
        let mut rgbd_seen = 0usize;
        let mut human_seen = 0usize;
        let mut bench_ids = Vec::with_capacity(EXPECTED_TOTAL_COUNT);
        let mut dhash = Vec::with_capacity(EXPECTED_TOTAL_COUNT);
        let mut dhash_hflip = Vec::with_capacity(EXPECTED_TOTAL_COUNT);
        let mut phash = Vec::with_capacity(EXPECTED_TOTAL_COUNT);
        let mut phash_hflip = Vec::with_capacity(EXPECTED_TOTAL_COUNT);

        for e in &fence.entries {
            match e.kind.as_str() {
                "rgbd" => rgbd_seen += 1,
                "human" => human_seen += 1,
                other => return Err(fail(format!("unknown fence entry kind `{other}`"))),
            }
            if !seen_fence_ids.insert(e.id.clone()) {
                return Err(fail(format!("duplicate fence entry id `{}`", e.id)));
            }
            if !is_sha256_hex(&e.image_sha256) {
                return Err(fail(format!("fence entry `{}` invalid image_sha256", e.id)));
            }
            let sha_lc = e.image_sha256.to_ascii_lowercase();
            if !manifest_id_sha.contains(&(e.id.clone(), sha_lc.clone())) {
                return Err(fail(format!(
                    "fence entry `{}` does not match manifest (id, image_sha256)",
                    e.id
                )));
            }
            if !e.upstream_sha256.is_empty() {
                if !is_sha256_hex(&e.upstream_sha256) {
                    return Err(fail(format!(
                        "fence entry `{}` invalid upstream_sha256",
                        e.id
                    )));
                }
                forbidden_sha256.insert(e.upstream_sha256.to_ascii_lowercase());
            }
            forbidden_datasets.insert(e.dataset.trim().to_ascii_lowercase());
            if !e.physical_scene_id.trim().is_empty() {
                forbidden_scenes.insert(e.physical_scene_id.trim().to_ascii_lowercase());
            }
            let nu = norm_url(&e.source_url);
            if !nu.is_empty() {
                forbidden_urls.insert(nu);
            }
            bench_ids.push(e.id.clone());
            dhash.push(parse_hex_u64(fence_path, "dhash64", &e.dhash64)?);
            dhash_hflip.push(parse_hex_u64(
                fence_path,
                "dhash64_hflip",
                &e.dhash64_hflip,
            )?);
            phash.push(parse_hex_u64(fence_path, "phash64", &e.phash64)?);
            phash_hflip.push(parse_hex_u64(
                fence_path,
                "phash64_hflip",
                &e.phash64_hflip,
            )?);
        }

        if rgbd_seen != EXPECTED_RGBD_COUNT || human_seen != EXPECTED_HUMAN_COUNT {
            return Err(fail(format!(
                "fence kind counts mismatch: rgbd={rgbd_seen} human={human_seen}"
            )));
        }

        Ok(Self {
            manifest_sha256: actual_m_sha,
            split_lock_sha256: fence.split_lock_sha256,
            entry_count: EXPECTED_TOTAL_COUNT,
            rgbd_count: rgbd_seen,
            human_count: human_seen,
            forbidden_datasets,
            forbidden_scenes,
            forbidden_ids,
            forbidden_coco_nums,
            forbidden_oi_ids,
            forbidden_sha256,
            forbidden_urls,
            forbidden_flickr_photos,
            forbidden_flickr_owners,
            forbidden_authors,
            bench_ids,
            dhash,
            dhash_hflip,
            phash,
            phash_hflip,
        })
    }

    pub fn blocked_author_count(&self) -> usize {
        self.forbidden_authors.len()
    }

    pub fn blocked_flickr_owner_count(&self) -> usize {
        self.forbidden_flickr_owners.len()
    }

    pub fn blocked_flickr_photo_count(&self) -> usize {
        self.forbidden_flickr_photos.len()
    }

    pub fn blocked_scene_count(&self) -> usize {
        self.forbidden_scenes.len()
    }

    /// Checks whether a dataset/source ID belongs to a forbidden benchmark family.
    pub fn is_forbidden_dataset(&self, dataset_id: &str) -> bool {
        let lc = dataset_id.trim().to_ascii_lowercase();
        if self.forbidden_datasets.contains(&lc) {
            return true;
        }
        FORBIDDEN_DATASET_SUBSTRS.iter().any(|bad| lc.contains(bad))
    }

    /// Layer 1 & 2: metadata (dataset, room/scene, ID, author/owner, Flickr ID,
    /// URL) and exact SHA-256 check.
    pub fn check_meta(&self, m: &CandidateMeta<'_>) -> Result<(), (SkipReason, String)> {
        if self.is_forbidden_dataset(m.dataset_id) {
            return Err((
                SkipReason::LeakageForbiddenDataset,
                format!("dataset `{}` is blocklisted", m.dataset_id),
            ));
        }
        let sc = m.scene_or_room.trim().to_ascii_lowercase();
        if !sc.is_empty() && self.forbidden_scenes.contains(&sc) {
            return Err((
                SkipReason::LeakageSceneOrRoom,
                format!("scene/room `{sc}` matches benchmark"),
            ));
        }
        let ds_lc = m.dataset_id.trim().to_ascii_lowercase();
        let id_lc = m.image_id.trim().to_ascii_lowercase();
        if !id_lc.is_empty() {
            if self.forbidden_ids.contains(&id_lc) {
                return Err((
                    SkipReason::LeakageImageId,
                    format!("image_id `{id_lc}` matches benchmark"),
                ));
            }
            if ds_lc.contains("coco") || id_lc.starts_with("coco_") {
                let stem = id_lc.strip_prefix("coco_").unwrap_or(&id_lc);
                if !stem.is_empty()
                    && stem.bytes().all(|b| b.is_ascii_digit())
                    && self.forbidden_coco_nums.contains(strip_leading_zeros(stem))
                {
                    return Err((
                        SkipReason::LeakageImageId,
                        format!("COCO id `{stem}` matches benchmark"),
                    ));
                }
            }
            if ds_lc.contains("open_images")
                || ds_lc.contains("openimages")
                || id_lc.starts_with("oi_")
            {
                let stem = id_lc.strip_prefix("oi_").unwrap_or(&id_lc);
                if self.forbidden_oi_ids.contains(stem) {
                    return Err((
                        SkipReason::LeakageImageId,
                        format!("Open Images id `{stem}` matches benchmark"),
                    ));
                }
            }
        }
        if let Some(a) = m.author {
            let na = norm_text(a);
            if !na.is_empty() && self.forbidden_authors.contains(&na) {
                return Err((
                    SkipReason::LeakageAuthorOrOwner,
                    format!("author `{na}` matches benchmark"),
                ));
            }
        }
        if let Some(pid) = m.flickr_photo_id {
            let p = pid.trim();
            if !p.is_empty() && self.forbidden_flickr_photos.contains(p) {
                return Err((
                    SkipReason::LeakageFlickrId,
                    format!("flickr photo `{p}` matches benchmark"),
                ));
            }
        }
        for u in [m.source_url, m.landing_url, m.author_profile_url]
            .into_iter()
            .flatten()
        {
            if let Some(pid) = extract_flickr_photo_id(u) {
                if self.forbidden_flickr_photos.contains(&pid) {
                    return Err((
                        SkipReason::LeakageFlickrId,
                        format!("flickr photo `{pid}` matches benchmark"),
                    ));
                }
            }
            if let Some(own) = extract_flickr_owner(u) {
                if self.forbidden_flickr_owners.contains(&own) {
                    return Err((
                        SkipReason::LeakageAuthorOrOwner,
                        format!("flickr owner `{own}` matches benchmark"),
                    ));
                }
            }
            let nu = norm_url(u);
            if !nu.is_empty() && self.forbidden_urls.contains(&nu) {
                return Err((
                    SkipReason::LeakageUrl,
                    format!("url `{nu}` matches benchmark"),
                ));
            }
        }
        if !m.raw_sha256.is_empty() {
            let sh = m.raw_sha256.trim().to_ascii_lowercase();
            if self.forbidden_sha256.contains(&sh) {
                return Err((
                    SkipReason::LeakageExactSha256,
                    format!("sha256 `{sh}` matches benchmark"),
                ));
            }
        }
        Ok(())
    }

    /// Evaluates precomputed `(dhash64, phash64)` views against all 230
    /// benchmark entries (both original and horizontal-flip).
    pub fn nearest_for_views(&self, views: &[PerceptualHash]) -> (u32, &str, u32, &str) {
        let mut min_d = 64u32;
        let mut min_d_idx = 0usize;
        let mut min_p = 64u32;
        let mut min_p_idx = 0usize;
        for v in views {
            for i in 0..self.bench_ids.len() {
                let d = hamming64(v.dhash64, self.dhash[i])
                    .min(hamming64(v.dhash64, self.dhash_hflip[i]));
                if d < min_d {
                    min_d = d;
                    min_d_idx = i;
                }
                let p = hamming64(v.phash64, self.phash[i])
                    .min(hamming64(v.phash64, self.phash_hflip[i]));
                if p < min_p {
                    min_p = p;
                    min_p_idx = i;
                }
            }
        }
        (
            min_d,
            &self.bench_ids[min_d_idx],
            min_p,
            &self.bench_ids[min_p_idx],
        )
    }

    /// Layer 3: perceptual-hash gate over `orig + hflip + multi-crop` (9 views).
    /// Requires `dHash64 >= 11` AND `pHash64 >= 12` against every benchmark
    /// entry's original and horizontally flipped hashes.
    pub fn check_rgb8(
        &self,
        rgb: &[u8],
        w: usize,
        h: usize,
    ) -> Result<HashCheckResult, (SkipReason, Box<HashCheckResult>)> {
        let views = compute_multicrop_hashes_rgb8(rgb, w, h);
        let (min_d, d_id, min_p, p_id) = self.nearest_for_views(&views);
        let res = HashCheckResult {
            orig: views[0],
            hflip: views[1],
            views,
            min_dhash: min_d,
            min_dhash_bench_id: d_id.to_string(),
            min_phash: min_p,
            min_phash_bench_id: p_id.to_string(),
        };
        if min_d < MIN_DHASH_DIST {
            return Err((SkipReason::LeakageDhashNearDup, Box::new(res)));
        }
        if min_p < MIN_PHASH_DIST {
            return Err((SkipReason::LeakagePhashNearDup, Box::new(res)));
        }
        Ok(res)
    }

    /// Returns `(id, dhash64, phash64)` for entry `idx` (used by unit tests).
    pub fn entry_hashes(&self, idx: usize) -> Option<(&str, u64, u64)> {
        self.bench_ids
            .get(idx)
            .map(|id| (id.as_str(), self.dhash[idx], self.phash[idx]))
    }

    /// Appends a synthetic benchmark entry in-memory (for offline unit tests
    /// verifying `orig + hflip + multi-crop` rejection without touching any
    /// cached benchmark pixels).
    pub fn with_extra_test_entry(
        mut self,
        id: &str,
        orig: PerceptualHash,
        hflip: PerceptualHash,
    ) -> Self {
        self.bench_ids.push(id.to_string());
        self.dhash.push(orig.dhash64);
        self.dhash_hflip.push(hflip.dhash64);
        self.phash.push(orig.phash64);
        self.phash_hflip.push(hflip.phash64);
        self
    }
}

/// Deterministic scene/room/video/author-grouped `95% corpus_train / 5% corpus_val`
/// split keyed solely by `(source_id, group_id)` via SHA-256 (independent of
/// ingestion order, host sharding, or missing files).
pub fn assign_group_split(source_id: &str, group_id: &str) -> CorpusSplit {
    let mut h = Sha256::new();
    h.update(b"af_data_split_v1\0");
    h.update(source_id.as_bytes());
    h.update(b"\0");
    h.update(group_id.trim().to_ascii_lowercase().as_bytes());
    let dig = h.finalize();
    let v = u64::from_le_bytes([
        dig[0], dig[1], dig[2], dig[3], dig[4], dig[5], dig[6], dig[7],
    ]);
    if (v % 10_000) < VAL_SPLIT_BPS {
        CorpusSplit::CorpusVal
    } else {
        CorpusSplit::CorpusTrain
    }
}
