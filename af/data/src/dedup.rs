//! Streaming archive ingestion, strict per-item SPDX filtering, linear RAW/HDR
//! & depth decoding, un-bypassable 230-entry benchmark leakage gate,
//! intra-corpus SHA-256 deduplication, deterministic `95/5` scene-grouped
//! splitting, and atomic `AFDCAN01` bundle emission (`gr-af-data dedup`).

use crate::canonical::{
    write_canonical_bundle, CanonicalHeader, CanonicalRecord, IndexEntry, DP_H, DP_W, MASK_H,
    MASK_W,
};
use crate::config::{GroupingRule, SourceAdapter, SourceRegistry, SourceSpec};
use crate::decode::{
    decode_bayer_pgm, decode_conf_exr_u8, decode_depth_exr, decode_depth_f32_le,
    decode_depth_png_u16, decode_dng_or_tiff, decode_dpmvd_rel_depth, decode_gray_u16,
    decode_hdr_or_exr, decode_linear_png16, decode_mask_u8, decode_pfm, decode_pfm_rgb,
    decode_raw_via_helper, decode_srgb, decode_tartanair_v2_depth, resize_f32_nearest,
    validate_depth, BayerPattern, DecodedImage, ExifMeta, MAX_VALID_DEPTH_M, MIN_VALID_DEPTH_M,
};
use crate::disk::{
    check_disk_headroom, dir_size_bytes, query_disk_stats, remove_stale_parts, sha256_hex,
    write_atomic,
};
use crate::error::{DataError, DataResult};
use crate::fetch::resolve_source_raw_dir;
use crate::leakage::{assign_group_split, extract_flickr_photo_id, CandidateMeta, LeakageFence};
use crate::report::{PipelineReport, SkipEvent};
use crate::types::{CorpusSplit, DepthKind, SkipReason, SpdxLicense, ValidMask};
use flate2::read::GzDecoder;
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use zip::ZipArchive;

const MAX_ENTRY_BYTES: u64 = 128 * 1024 * 1024;
const BATCH_SIZE: usize = 256;
const MAX_BATCH_BYTES: usize = 256 * 1024 * 1024;

/// Deterministic memory/entry/spill budget for streaming out-of-order tar
/// pairing (`ingest_tum_rgbd`, `ingest_cleargrasp`, `ingest_google_dpmvd`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TarPairBudget {
    /// Maximum number of pending raw blobs kept resident in RAM simultaneously.
    pub max_mem_entries: usize,
    /// Maximum total bytes of pending raw blobs kept resident in RAM.
    pub max_mem_bytes: usize,
    /// Hard cap on tracked pending pairing slots (RAM + spilled); oldest FIFO
    /// slot is deterministically evicted once reached.
    pub max_pending_slots: usize,
    /// Hard cap on ephemeral append-only spill-file bytes per tar archive.
    pub max_spill_bytes: u64,
}

impl Default for TarPairBudget {
    fn default() -> Self {
        Self {
            max_mem_entries: 512,
            max_mem_bytes: 256 * 1024 * 1024,
            max_pending_slots: 200_000,
            max_spill_bytes: 64 * 1024 * 1024 * 1024,
        }
    }
}

/// Summary counters recorded by [`BoundedBlobStore`] during tar pairing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TarSpillStats {
    pub peak_mem_entries: usize,
    pub peak_mem_bytes: usize,
    pub spilled_blobs: u64,
    pub spilled_bytes: u64,
    pub rejected_over_spill: u64,
    pub evicted_slots: u64,
}

static SPILL_SEQ: AtomicU64 = AtomicU64::new(0);

/// FIFO-bounded pending blob store that spills oldest resident blobs to a
/// single ephemeral append-only `.part` file removed automatically on `Drop`.
struct BoundedBlobStore {
    spill_dir: PathBuf,
    budget: TarPairBudget,
    next_id: u64,
    mem: HashMap<u64, Vec<u8>>,
    mem_fifo: VecDeque<u64>,
    mem_bytes: usize,
    spilled: HashMap<u64, (u64, usize)>,
    spill_file: Option<File>,
    spill_path: Option<PathBuf>,
    spill_len: u64,
    stats: TarSpillStats,
}

impl BoundedBlobStore {
    fn new(spill_dir: &Path, budget: TarPairBudget) -> Self {
        Self {
            spill_dir: spill_dir.to_path_buf(),
            budget,
            next_id: 1,
            mem: HashMap::new(),
            mem_fifo: VecDeque::new(),
            mem_bytes: 0,
            spilled: HashMap::new(),
            spill_file: None,
            spill_path: None,
            spill_len: 0,
            stats: TarSpillStats::default(),
        }
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        id
    }

    fn write_spill(&mut self, id: u64, data: &[u8]) -> DataResult<bool> {
        let len_u64 = data.len() as u64;
        if self.spill_len.saturating_add(len_u64) > self.budget.max_spill_bytes {
            self.stats.rejected_over_spill += 1;
            return Ok(false);
        }
        if self.spill_file.is_none() {
            fs::create_dir_all(&self.spill_dir).map_err(|e| DataError::io(&self.spill_dir, e))?;
            let seq = SPILL_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = self
                .spill_dir
                .join(format!("tar_spill_{}_{seq}.part", std::process::id()));
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&path)
                .map_err(|e| DataError::io(&path, e))?;
            self.spill_path = Some(path);
            self.spill_file = Some(f);
        }
        let off = self.spill_len;
        let path = self.spill_path.as_deref().unwrap_or(&self.spill_dir);
        let f = self.spill_file.as_mut().expect("spill file initialized");
        f.seek(SeekFrom::Start(off))
            .map_err(|e| DataError::io(path, e))?;
        f.write_all(data).map_err(|e| DataError::io(path, e))?;
        self.spill_len = off + len_u64;
        self.spilled.insert(id, (off, data.len()));
        self.stats.spilled_blobs += 1;
        self.stats.spilled_bytes = self.spill_len;
        Ok(true)
    }

    fn spill_oldest(&mut self) -> DataResult<bool> {
        while let Some(old_id) = self.mem_fifo.pop_front() {
            if let Some(old_bytes) = self.mem.remove(&old_id) {
                self.mem_bytes = self.mem_bytes.saturating_sub(old_bytes.len());
                if self.write_spill(old_id, &old_bytes)? {
                    return Ok(true);
                }
                // Spill cap reached: restore the older resident blob and reject the new one.
                self.mem_bytes += old_bytes.len();
                self.mem.insert(old_id, old_bytes);
                self.mem_fifo.push_front(old_id);
                return Ok(false);
            }
        }
        Ok(false)
    }

    fn compact_fifo_if_needed(&mut self) {
        let limit = self.mem.len().saturating_mul(4).max(1024);
        if self.mem_fifo.len() > limit {
            self.mem_fifo.retain(|id| self.mem.contains_key(id));
        }
    }

    /// Stores `bytes` while strictly preserving `mem.len() <= max_mem_entries`
    /// and `mem_bytes <= max_mem_bytes`. Returns `Ok(None)` only if the spill
    /// byte cap would be exceeded.
    fn put(&mut self, bytes: Vec<u8>) -> DataResult<Option<u64>> {
        let id = self.alloc_id();
        if self.budget.max_mem_entries == 0 || bytes.len() > self.budget.max_mem_bytes {
            return if self.write_spill(id, &bytes)? {
                Ok(Some(id))
            } else {
                Ok(None)
            };
        }
        while self.mem.len() >= self.budget.max_mem_entries
            || self.mem_bytes.saturating_add(bytes.len()) > self.budget.max_mem_bytes
        {
            if !self.spill_oldest()? {
                return Ok(None);
            }
        }
        self.mem_bytes += bytes.len();
        self.mem.insert(id, bytes);
        self.mem_fifo.push_back(id);
        self.stats.peak_mem_entries = self.stats.peak_mem_entries.max(self.mem.len());
        self.stats.peak_mem_bytes = self.stats.peak_mem_bytes.max(self.mem_bytes);
        self.compact_fifo_if_needed();
        Ok(Some(id))
    }

    fn put_u16(&mut self, vals: &[u16]) -> DataResult<Option<u64>> {
        let mut raw = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.put(raw)
    }

    fn replace(&mut self, slot: &mut Option<u64>, bytes: Vec<u8>) -> DataResult<()> {
        if let Some(prev) = slot.take() {
            self.remove(prev);
        }
        *slot = self.put(bytes)?;
        Ok(())
    }

    fn replace_u16(&mut self, slot: &mut Option<u64>, vals: &[u16]) -> DataResult<()> {
        if let Some(prev) = slot.take() {
            self.remove(prev);
        }
        *slot = self.put_u16(vals)?;
        Ok(())
    }

    fn read_spilled(&mut self, off: u64, len: usize) -> DataResult<Vec<u8>> {
        let path = self.spill_path.as_deref().unwrap_or(&self.spill_dir);
        let f = self.spill_file.as_mut().expect("spill file exists");
        f.seek(SeekFrom::Start(off))
            .map_err(|e| DataError::io(path, e))?;
        let mut buf = vec![0u8; len];
        f.read_exact(&mut buf).map_err(|e| DataError::io(path, e))?;
        Ok(buf)
    }

    fn read(&mut self, id: u64) -> DataResult<Option<Vec<u8>>> {
        if let Some(b) = self.mem.get(&id) {
            return Ok(Some(b.clone()));
        }
        if let Some(&(off, len)) = self.spilled.get(&id) {
            return self.read_spilled(off, len).map(Some);
        }
        Ok(None)
    }

    fn take(&mut self, id: u64) -> DataResult<Option<Vec<u8>>> {
        if let Some(b) = self.mem.remove(&id) {
            self.mem_bytes = self.mem_bytes.saturating_sub(b.len());
            self.compact_fifo_if_needed();
            return Ok(Some(b));
        }
        if let Some((off, len)) = self.spilled.remove(&id) {
            return self.read_spilled(off, len).map(Some);
        }
        Ok(None)
    }

    fn take_opt(&mut self, id: Option<u64>) -> DataResult<Option<Vec<u8>>> {
        match id {
            Some(h) => self.take(h),
            None => Ok(None),
        }
    }

    fn take_u16_opt(&mut self, id: Option<u64>) -> DataResult<Option<Vec<u16>>> {
        let Some(raw) = self.take_opt(id)? else {
            return Ok(None);
        };
        let mut out = Vec::with_capacity(raw.len() / 2);
        for c in raw.as_chunks::<2>().0 {
            out.push(u16::from_le_bytes(*c));
        }
        Ok(Some(out))
    }

    fn remove(&mut self, id: u64) {
        if let Some(b) = self.mem.remove(&id) {
            self.mem_bytes = self.mem_bytes.saturating_sub(b.len());
            self.compact_fifo_if_needed();
        } else {
            self.spilled.remove(&id);
        }
    }
}

impl Drop for BoundedBlobStore {
    fn drop(&mut self) {
        self.spill_file.take();
        if let Some(p) = self.spill_path.take() {
            let _ = fs::remove_file(p);
        }
    }
}

/// Evicts the oldest live slot in FIFO order when `map.len() >= max_slots` and
/// `key` is not already present, keeping the pending `HashMap` strictly bounded.
fn evict_oldest_slot_if_full<V>(
    map: &mut HashMap<String, V>,
    fifo: &mut VecDeque<String>,
    key: &str,
    max_slots: usize,
) -> Option<(String, V)> {
    if map.contains_key(key) {
        return None;
    }
    let cap = max_slots.max(1);
    let mut evicted = None;
    while map.len() >= cap {
        let Some(old_key) = fifo.pop_front() else {
            break;
        };
        if let Some(val) = map.remove(&old_key) {
            evicted = Some((old_key, val));
            break;
        }
    }
    fifo.push_back(key.to_string());
    let limit = map.len().saturating_mul(4).max(1024);
    if fifo.len() > limit {
        fifo.retain(|k| map.contains_key(k) || k == key);
    }
    evicted
}

#[derive(Debug, Clone)]
pub struct DedupOptions {
    pub work_dir: PathBuf,
    pub fence_path: PathBuf,
    pub manifest_path: PathBuf,
    pub sources_filter: Vec<String>,
    pub local_dirs: BTreeMap<String, PathBuf>,
    /// Optional peer `dedup_index.jsonl` files whose `raw_sha256` and
    /// `flickr_photo_id` values are excluded for cross-host/cross-source dedup
    /// (e.g. re-encoded Flickr photos shared between COCO and Open Images).
    pub exclude_indexes: Vec<PathBuf>,
    pub max_canon_side: usize,
    pub bundle_size: usize,
    pub max_frames_override: Option<usize>,
    pub raw_helper: Option<(PathBuf, PathBuf)>,
    pub min_free_pct: f64,
    pub purge_raw: bool,
    pub strict: bool,
    pub allow_empty: bool,
    /// Memory/entry/spill budget for streaming out-of-order tar pairing.
    pub tar_pair_budget: TarPairBudget,
}

impl DedupOptions {
    pub fn new(work_dir: PathBuf, fence_path: PathBuf, manifest_path: PathBuf) -> Self {
        Self {
            work_dir,
            fence_path,
            manifest_path,
            sources_filter: Vec::new(),
            local_dirs: BTreeMap::new(),
            exclude_indexes: Vec::new(),
            max_canon_side: 384,
            bundle_size: 1024,
            max_frames_override: None,
            raw_helper: None,
            min_free_pct: 20.0,
            purge_raw: false,
            strict: false,
            allow_empty: false,
            tar_pair_budget: TarPairBudget::default(),
        }
    }
}

enum ImagePayload {
    Srgb(Vec<u8>),
    LinearPng16 {
        bytes: Vec<u8>,
        black: f32,
        white: f32,
    },
    BayerPgm {
        bytes: Vec<u8>,
        pattern: BayerPattern,
        black: f32,
        white: f32,
    },
    DngOrTiff {
        bytes: Vec<u8>,
        ext: String,
    },
    HdrOrExr(Vec<u8>),
    Pfm(Vec<u8>),
    ProprietaryRaw {
        bytes: Vec<u8>,
        ext: String,
    },
}

impl ImagePayload {
    fn raw_bytes(&self) -> &[u8] {
        match self {
            Self::Srgb(b) | Self::HdrOrExr(b) | Self::Pfm(b) => b,
            Self::LinearPng16 { bytes, .. }
            | Self::BayerPgm { bytes, .. }
            | Self::DngOrTiff { bytes, .. }
            | Self::ProprietaryRaw { bytes, .. } => bytes,
        }
    }
}

enum DepthPayload {
    None,
    TartanAirV2(Vec<u8>),
    PngU16 { bytes: Vec<u8>, scale_m: f32 },
    Exr(Vec<u8>),
    F32Le(Vec<u8>),
    Pfm(Vec<u8>),
    DpmvdRel(Vec<u8>),
}

enum MaskPayload {
    None,
    Ready(Vec<u8>),
    Png(Vec<u8>),
    PngUnion(Vec<Vec<u8>>),
}

struct RawCandidate {
    image_id: String,
    group_id: String,
    spdx: SpdxLicense,
    source_url: Option<String>,
    landing_url: Option<String>,
    author: Option<String>,
    author_profile_url: Option<String>,
    flickr_photo_id: Option<String>,
    exif: ExifMeta,
    image: ImagePayload,
    depth: DepthPayload,
    fg: MaskPayload,
    face: MaskPayload,
    eye: MaskPayload,
    dp_left: Option<Vec<u16>>,
    dp_right: Option<Vec<u16>>,
    dp_conf: Option<Vec<u8>>,
}

impl RawCandidate {
    fn approx_bytes(&self) -> usize {
        let dep = match &self.depth {
            DepthPayload::None => 0,
            DepthPayload::TartanAirV2(b)
            | DepthPayload::Exr(b)
            | DepthPayload::F32Le(b)
            | DepthPayload::Pfm(b)
            | DepthPayload::DpmvdRel(b) => b.len(),
            DepthPayload::PngU16 { bytes, .. } => bytes.len(),
        };
        let mask_len = |m: &MaskPayload| match m {
            MaskPayload::None => 0,
            MaskPayload::Ready(b) | MaskPayload::Png(b) => b.len(),
            MaskPayload::PngUnion(vs) => vs.iter().map(Vec::len).sum(),
        };
        self.image.raw_bytes().len()
            + dep
            + mask_len(&self.fg)
            + mask_len(&self.face)
            + mask_len(&self.eye)
            + self.dp_left.as_ref().map_or(0, |v| v.len() * 2)
            + self.dp_right.as_ref().map_or(0, |v| v.len() * 2)
            + self.dp_conf.as_ref().map_or(0, Vec::len)
    }
}

struct ProcessedItem {
    accepted: Option<(CanonicalRecord, IndexEntry)>,
    skips: Vec<SkipReason>,
    rejected_hash: Option<(u32, u32)>,
    event: Option<SkipEvent>,
}

static TMP_RAW_SEQ: AtomicU64 = AtomicU64::new(0);

fn decode_with_temp_helper(
    bytes: &[u8],
    ext: &str,
    helper: Option<&(PathBuf, PathBuf)>,
    tmp_dir: &Path,
    max_side: usize,
) -> Result<DecodedImage, SkipReason> {
    let Some((py, sc)) = helper else {
        return Err(SkipReason::UnsupportedRawCodec);
    };
    let seq = TMP_RAW_SEQ.fetch_add(1, Ordering::Relaxed);
    let p = tmp_dir.join(format!("raw_{}_{seq}.{ext}", std::process::id()));
    if fs::write(&p, bytes).is_err() {
        return Err(SkipReason::CorruptRaw);
    }
    let res = decode_raw_via_helper(Some((py.as_path(), sc.as_path())), &p, max_side);
    let _ = fs::remove_file(&p);
    res
}

fn resolve_mask(mp: MaskPayload) -> Option<Vec<u8>> {
    match mp {
        MaskPayload::None => None,
        MaskPayload::Ready(v) if v.len() == MASK_W * MASK_H => Some(v),
        MaskPayload::Ready(_) => None,
        MaskPayload::Png(b) => decode_mask_u8(&b, MASK_W, MASK_H),
        MaskPayload::PngUnion(list) => {
            let mut acc = vec![0u8; MASK_W * MASK_H];
            let mut any = false;
            for b in list {
                if let Some(m) = decode_mask_u8(&b, MASK_W, MASK_H) {
                    any = true;
                    for (a, v) in acc.iter_mut().zip(m) {
                        *a = (*a).max(v);
                    }
                }
            }
            any.then_some(acc)
        }
    }
}

fn process_candidate(
    src: &SourceSpec,
    cand: RawCandidate,
    fence: &LeakageFence,
    opts: &DedupOptions,
    tmp_dir: &Path,
) -> ProcessedItem {
    let raw_sha = sha256_hex(cand.image.raw_bytes());
    let sample_id = format!("{}:{}", src.id, cand.image_id);
    let meta = CandidateMeta {
        dataset_id: &src.id,
        image_id: &cand.image_id,
        scene_or_room: &cand.group_id,
        raw_sha256: &raw_sha,
        source_url: cand.source_url.as_deref(),
        landing_url: cand.landing_url.as_deref(),
        author: cand.author.as_deref(),
        author_profile_url: cand.author_profile_url.as_deref(),
        flickr_photo_id: cand.flickr_photo_id.as_deref(),
    };
    if let Err((reason, detail)) = fence.check_meta(&meta) {
        return ProcessedItem {
            accepted: None,
            skips: vec![reason],
            rejected_hash: None,
            event: Some(SkipEvent {
                stage: "dedup".to_string(),
                source_id: src.id.clone(),
                reason,
                item: sample_id,
                detail,
            }),
        };
    }

    let ms = opts.max_canon_side.clamp(64, 2048);
    let dec_res = match &cand.image {
        ImagePayload::Srgb(b) => decode_srgb(b, ms),
        ImagePayload::LinearPng16 {
            bytes,
            black,
            white,
        } => decode_linear_png16(bytes, *black, *white, ms),
        ImagePayload::BayerPgm {
            bytes,
            pattern,
            black,
            white,
        } => decode_bayer_pgm(bytes, *pattern, *black, *white, ms, cand.exif),
        ImagePayload::DngOrTiff { bytes, ext } => match decode_dng_or_tiff(bytes, ms) {
            Err(SkipReason::UnsupportedRawCodec) if opts.raw_helper.is_some() => {
                decode_with_temp_helper(bytes, ext, opts.raw_helper.as_ref(), tmp_dir, ms)
            }
            other => other,
        },
        ImagePayload::HdrOrExr(b) => decode_hdr_or_exr(b, ms),
        ImagePayload::Pfm(b) => decode_pfm_rgb(b, ms, cand.exif),
        ImagePayload::ProprietaryRaw { bytes, ext } => {
            decode_with_temp_helper(bytes, ext, opts.raw_helper.as_ref(), tmp_dir, ms)
        }
    };
    let mut img = match dec_res {
        Ok(i) => i,
        Err(reason) => {
            return ProcessedItem {
                accepted: None,
                skips: vec![reason],
                rejected_hash: None,
                event: Some(SkipEvent {
                    stage: "dedup".to_string(),
                    source_id: src.id.clone(),
                    reason,
                    item: sample_id,
                    detail: "image/RAW decode failed".to_string(),
                }),
            };
        }
    };
    if !img.exif.is_present() && cand.exif.is_present() {
        img.exif = cand.exif;
    }

    // Perceptual-hash leakage gate (orig + hflip + multi-crop = 9 views).
    let hc = match fence.check_rgb8(&img.srgb8, img.w, img.h) {
        Ok(h) => h,
        Err((reason, h)) => {
            return ProcessedItem {
                accepted: None,
                skips: vec![reason],
                rejected_hash: Some((h.min_dhash, h.min_phash)),
                event: Some(SkipEvent {
                    stage: "dedup".to_string(),
                    source_id: src.id.clone(),
                    reason,
                    item: sample_id,
                    detail: format!(
                        "dhash={} ({}) phash={} ({})",
                        h.min_dhash, h.min_dhash_bench_id, h.min_phash, h.min_phash_bench_id
                    ),
                }),
            };
        }
    };

    // Depth decoding: missing depth keeps the sample (valid_mask bit cleared);
    // corrupt/NaN/Inf/degenerate depth records the typed SkipReason and drops
    // the bad depth channel (keeping the sample as image-only for M2/M4 or
    // skipping corrupt depth cleanly so zero NaN/Inf ever enters shards).
    let mut skips = Vec::new();
    let mut event = None;
    let (depth_m, depth_kind) = match cand.depth {
        DepthPayload::None => {
            skips.push(SkipReason::MissingOptionalDepth);
            (None, DepthKind::None)
        }
        DepthPayload::TartanAirV2(b) => match decode_tartanair_v2_depth(&b, img.w, img.h) {
            Ok(d) => (Some(d), DepthKind::MetricNative),
            Err(r) => {
                skips.push(r);
                event = Some(SkipEvent {
                    stage: "dedup".to_string(),
                    source_id: src.id.clone(),
                    reason: r,
                    item: sample_id.clone(),
                    detail: "depth rejected; channel masked out".to_string(),
                });
                (None, DepthKind::None)
            }
        },
        DepthPayload::PngU16 { bytes, scale_m } => {
            match decode_depth_png_u16(&bytes, scale_m, img.w, img.h) {
                Ok(d) => (Some(d), DepthKind::MetricNative),
                Err(r) => {
                    skips.push(r);
                    (None, DepthKind::None)
                }
            }
        }
        DepthPayload::Exr(b) => match decode_depth_exr(&b, img.w, img.h) {
            Ok(d) => (Some(d), DepthKind::MetricNative),
            Err(r) => {
                skips.push(r);
                (None, DepthKind::None)
            }
        },
        DepthPayload::F32Le(b) => match decode_depth_f32_le(&b, img.w, img.h, img.w, img.h) {
            Ok(d) => (Some(d), DepthKind::MetricNative),
            Err(r) => {
                skips.push(r);
                (None, DepthKind::None)
            }
        },
        DepthPayload::Pfm(b) => match decode_pfm(&b) {
            Ok((vals, dw, dh, 1)) => {
                let ds = resize_f32_nearest(&vals, dw, dh, img.w, img.h);
                match validate_depth(ds, MIN_VALID_DEPTH_M, MAX_VALID_DEPTH_M) {
                    Ok(d) => (Some(d), DepthKind::MetricNative),
                    Err(r) => {
                        skips.push(r);
                        (None, DepthKind::None)
                    }
                }
            }
            _ => {
                skips.push(SkipReason::CorruptDepth);
                (None, DepthKind::None)
            }
        },
        DepthPayload::DpmvdRel(b) => match decode_dpmvd_rel_depth(&b, img.w, img.h) {
            Ok(d) => (Some(d), DepthKind::RelativeOnly),
            Err(r) => {
                skips.push(r);
                (None, DepthKind::None)
            }
        },
    };

    let fg_mask = resolve_mask(cand.fg);
    let face_mask = resolve_mask(cand.face);
    let eye_mask = resolve_mask(cand.eye);
    if fg_mask.is_none() {
        skips.push(SkipReason::MissingOptionalFgMask);
    }
    if face_mask.is_none() {
        skips.push(SkipReason::MissingOptionalFaceMask);
    }
    if eye_mask.is_none() {
        skips.push(SkipReason::MissingOptionalEyeMask);
    }
    if !img.exif.is_present() {
        skips.push(SkipReason::MissingOptionalExif);
    }
    let has_dp = cand.dp_left.is_some() && cand.dp_right.is_some();
    let split = assign_group_split(&src.id, &cand.group_id);
    let valid_mask = ValidMask::empty()
        .with(ValidMask::IMAGE, true)
        .with(
            ValidMask::METRIC_DEPTH,
            depth_kind == DepthKind::MetricNative,
        )
        .with(ValidMask::REL_DEPTH, depth_kind == DepthKind::RelativeOnly)
        .with(ValidMask::FG_MASK, fg_mask.is_some())
        .with(ValidMask::FACE_MASK, face_mask.is_some())
        .with(ValidMask::EYE_MASK, eye_mask.is_some())
        .with(ValidMask::OCCLUSION_MASK, depth_m.is_some())
        .with(ValidMask::SPECULAR_MASK, true)
        .with(ValidMask::NATIVE_RAW, img.is_native_raw)
        .with(ValidMask::EXIF, img.exif.is_present())
        .with(ValidMask::DUAL_PIXEL, has_dp);

    let flickr_pid = cand.flickr_photo_id.or_else(|| {
        cand.source_url
            .as_deref()
            .and_then(extract_flickr_photo_id)
            .or_else(|| {
                cand.landing_url
                    .as_deref()
                    .and_then(extract_flickr_photo_id)
            })
    });

    let rec = CanonicalRecord {
        header: CanonicalHeader {
            sample_id: sample_id.clone(),
            source_id: src.id.clone(),
            modality: src.modality,
            spdx: cand.spdx,
            group_id: cand.group_id.clone(),
            split,
            raw_sha256: raw_sha.clone(),
            w: img.w as u32,
            h: img.h as u32,
            is_native_raw: img.is_native_raw,
            hdr_scale: 1.0,
            dynamic_range: img.dynamic_range,
            transparent_glass: src.transparent_glass,
            depth_kind,
            has_linear_f16: img.linear_rgb.is_some(),
            has_depth_f16: depth_m.is_some(),
            has_fg_mask: fg_mask.is_some(),
            has_face_mask: face_mask.is_some(),
            has_eye_mask: eye_mask.is_some(),
            has_dual_pixel: has_dp,
            has_dp_conf: cand.dp_conf.is_some(),
            exif: img.exif,
            valid_mask,
        },
        srgb8: img.srgb8,
        linear_rgb: img.linear_rgb,
        depth_m,
        fg_mask,
        face_mask,
        eye_mask,
        dp_left: cand.dp_left,
        dp_right: cand.dp_right,
        dp_conf: cand.dp_conf,
    };

    let idx = IndexEntry {
        sample_id,
        source_id: src.id.clone(),
        modality: src.modality,
        spdx: cand.spdx,
        group_id: cand.group_id,
        split,
        raw_sha256: raw_sha,
        dhash64: format!("{:016x}", hc.orig.dhash64),
        phash64: format!("{:016x}", hc.orig.phash64),
        dhash64_hflip: format!("{:016x}", hc.hflip.dhash64),
        phash64_hflip: format!("{:016x}", hc.hflip.phash64),
        min_dhash: hc.min_dhash,
        min_phash: hc.min_phash,
        nearest_dhash_id: hc.min_dhash_bench_id,
        nearest_phash_id: hc.min_phash_bench_id,
        author: cand.author,
        flickr_photo_id: flickr_pid,
        source_url: cand.source_url,
        is_native_raw: img.is_native_raw,
        dynamic_range: img.dynamic_range,
        depth_kind,
        valid_mask,
        width: img.w as u32,
        height: img.h as u32,
        bundle: String::new(),
    };

    ProcessedItem {
        accepted: Some((rec, idx)),
        skips,
        rejected_hash: None,
        event,
    }
}

struct DedupSink<'a> {
    src: &'a SourceSpec,
    fence: &'a LeakageFence,
    opts: &'a DedupOptions,
    canon_dir: &'a Path,
    tmp_dir: &'a Path,
    seen_sha: &'a mut HashSet<String>,
    seen_flickr: &'a mut HashSet<String>,
    excluded_hashes: &'a HashSet<(String, String)>,
    idx_writer: &'a mut BufWriter<File>,
    report: &'a mut PipelineReport,
    pending: Vec<RawCandidate>,
    pending_bytes: usize,
    buf_recs: Vec<CanonicalRecord>,
    buf_idx: Vec<IndexEntry>,
    next_bundle: usize,
    accepted_here: usize,
    max_frames: usize,
    disk_stopped: bool,
}

impl DedupSink<'_> {
    fn at_limit(&self) -> bool {
        self.disk_stopped || self.accepted_here >= self.max_frames
    }

    fn skip(&mut self, reason: SkipReason, item: &str, detail: &str) {
        self.report.record_source_skip(self.src, reason, 1);
        if reason.is_strict_fault() || reason.is_leakage_rejection() {
            self.report.push_event(SkipEvent {
                stage: "dedup".to_string(),
                source_id: self.src.id.clone(),
                reason,
                item: item.to_string(),
                detail: detail.to_string(),
            });
        }
    }

    fn push(&mut self, cand: RawCandidate) -> DataResult<()> {
        if self.at_limit() {
            return Ok(());
        }
        self.pending_bytes = self.pending_bytes.saturating_add(cand.approx_bytes());
        self.pending.push(cand);
        let rem = self.max_frames.saturating_sub(self.accepted_here);
        let cap = BATCH_SIZE.min(rem.max(1).saturating_mul(2));
        if self.pending.len() >= cap || self.pending_bytes >= MAX_BATCH_BYTES {
            self.flush_batch()?;
        }
        Ok(())
    }

    fn flush_batch(&mut self) -> DataResult<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let batch = std::mem::take(&mut self.pending);
        self.pending_bytes = 0;
        let src = self.src;
        let fence = self.fence;
        let opts = self.opts;
        let tmp_dir = self.tmp_dir;
        let results: Vec<ProcessedItem> = batch
            .into_par_iter()
            .map(|c| process_candidate(src, c, fence, opts, tmp_dir))
            .collect();

        for item in results {
            if self.at_limit() {
                break;
            }
            self.report.ensure_source(src).raw_candidates += 1;
            if let Some((dh, ph)) = item.rejected_hash {
                self.report.ensure_source(src).observe_rejected_hash(dh, ph);
            }
            if let Some(ev) = item.event {
                self.report.push_event(ev);
            }
            if let Some((rec, idx)) = item.accepted {
                if self.seen_sha.contains(&idx.raw_sha256)
                    || idx
                        .flickr_photo_id
                        .as_deref()
                        .is_some_and(|fid| !fid.is_empty() && self.seen_flickr.contains(fid))
                    || self
                        .excluded_hashes
                        .contains(&(idx.dhash64.clone(), idx.phash64.clone()))
                {
                    self.report
                        .record_source_skip(src, SkipReason::DuplicateIntraCorpus, 1);
                    continue;
                }
                self.seen_sha.insert(idx.raw_sha256.clone());
                if let Some(fid) = idx.flickr_photo_id.as_deref().filter(|s| !s.is_empty()) {
                    self.seen_flickr.insert(fid.to_string());
                }
                for r in item.skips {
                    self.report.record_source_skip(src, r, 1);
                }
                let sr = self.report.ensure_source(src);
                sr.accepted_total += 1;
                match idx.split {
                    CorpusSplit::CorpusTrain => sr.accepted_train += 1,
                    CorpusSplit::CorpusVal => sr.accepted_val += 1,
                }
                sr.observe_accepted_nn(
                    idx.min_dhash,
                    &idx.nearest_dhash_id,
                    idx.min_phash,
                    &idx.nearest_phash_id,
                );
                self.accepted_here += 1;
                self.buf_recs.push(rec);
                self.buf_idx.push(idx);
                if self.buf_recs.len() >= self.opts.bundle_size.max(1) {
                    self.flush_bundle()?;
                }
            } else {
                for r in item.skips {
                    self.report.record_source_skip(src, r, 1);
                }
            }
        }
        Ok(())
    }

    fn flush_bundle(&mut self) -> DataResult<()> {
        if self.buf_recs.is_empty() {
            return Ok(());
        }
        if let Err(e) = check_disk_headroom(self.canon_dir, self.opts.min_free_pct, 0) {
            self.disk_stopped = true;
            self.skip(SkipReason::DiskHeadroomLow, &self.src.id, &e.to_string());
            self.buf_recs.clear();
            self.buf_idx.clear();
            return Ok(());
        }
        let fname = format!("{}_{:05}.afdc", self.src.id, self.next_bundle);
        self.next_bundle += 1;
        let path = self.canon_dir.join(&fname);
        let recs = std::mem::take(&mut self.buf_recs);
        let mut idxs = std::mem::take(&mut self.buf_idx);
        write_canonical_bundle(&path, &recs)?;
        let idx_path = self.opts.work_dir.join("dedup_index.jsonl");
        for row in &mut idxs {
            row.bundle = fname.clone();
            let line =
                serde_json::to_string(row).map_err(|e| DataError::json("dedup_index.jsonl", e))?;
            self.idx_writer
                .write_all(line.as_bytes())
                .map_err(|e| DataError::io(&idx_path, e))?;
            self.idx_writer
                .write_all(b"\n")
                .map_err(|e| DataError::io(&idx_path, e))?;
        }
        self.idx_writer
            .flush()
            .map_err(|e| DataError::io(&idx_path, e))?;
        if self.next_bundle.is_multiple_of(10) {
            eprintln!(
                "[dedup] {}: {} accepted ({} bundles)",
                self.src.id, self.accepted_here, self.next_bundle
            );
        }
        Ok(())
    }

    fn finish(&mut self) -> DataResult<()> {
        self.flush_batch()?;
        self.flush_bundle()?;
        Ok(())
    }
}

fn read_limited<R: Read>(r: R) -> Result<Vec<u8>, std::io::Error> {
    let mut buf = Vec::new();
    r.take(MAX_ENTRY_BYTES + 1).read_to_end(&mut buf)?;
    if buf.len() as u64 > MAX_ENTRY_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "entry exceeds 128 MiB cap",
        ));
    }
    Ok(buf)
}

fn list_files_recursive(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(rd) = fs::read_dir(&cur) else {
            continue;
        };
        for e in rd.flatten() {
            let p = e.path();
            if p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".part"))
            {
                continue;
            }
            if let Ok(ft) = e.file_type() {
                if ft.is_dir() {
                    stack.push(p);
                } else if ft.is_file() {
                    out.push(p);
                }
            }
        }
    }
    out.sort();
    out
}

fn open_zip(path: &Path) -> Result<ZipArchive<BufReader<File>>, String> {
    let f = File::open(path).map_err(|e| e.to_string())?;
    ZipArchive::new(BufReader::with_capacity(1 << 18, f)).map_err(|e| e.to_string())
}

fn zip_names(z: &ZipArchive<BufReader<File>>) -> Vec<String> {
    z.file_names()
        .flatten()
        .map(std::borrow::Cow::into_owned)
        .collect()
}

fn read_zip_entry(z: &mut ZipArchive<BufReader<File>>, name: &str) -> Result<Vec<u8>, String> {
    let entry = z.by_name(name).map_err(|e| e.to_string())?;
    read_limited(entry).map_err(|e| e.to_string())
}

fn ingest_tartanair_v2(raw_dir: &Path, sink: &mut DedupSink<'_>) -> DataResult<()> {
    let files = list_files_recursive(raw_dir);
    let img_zips: Vec<&PathBuf> = files
        .iter()
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with("image_lcam_front.zip"))
        })
        .collect();
    if img_zips.is_empty() {
        sink.skip(
            SkipReason::MissingRawArtifact,
            &sink.src.id,
            "no image_lcam_front.zip",
        );
        return Ok(());
    }
    let stride = sink.src.frame_stride.max(1);
    for iz_path in img_zips {
        if sink.at_limit() {
            break;
        }
        let mut iz = match open_zip(iz_path) {
            Ok(z) => z,
            Err(e) => {
                sink.skip(
                    SkipReason::CorruptArchive,
                    &iz_path.display().to_string(),
                    &e,
                );
                continue;
            }
        };
        let dz_name = iz_path
            .to_string_lossy()
            .replace("image_lcam_front.zip", "depth_lcam_front.zip");
        let dz_path = PathBuf::from(dz_name);
        let mut dz = if dz_path.is_file() {
            match open_zip(&dz_path) {
                Ok(z) => Some(z),
                Err(e) => {
                    sink.skip(
                        SkipReason::CorruptArchive,
                        &dz_path.display().to_string(),
                        &e,
                    );
                    None
                }
            }
        } else {
            None
        };
        let mut names: Vec<String> = zip_names(&iz)
            .into_iter()
            .filter(|n| n.ends_with("_lcam_front.png"))
            .collect();
        names.sort();
        for name in names.into_iter().step_by(stride) {
            if sink.at_limit() {
                break;
            }
            let ib = match read_zip_entry(&mut iz, &name) {
                Ok(b) => b,
                Err(e) => {
                    sink.skip(SkipReason::TruncatedArchive, &name, &e);
                    continue;
                }
            };
            let dname = name
                .replace("/image_lcam_front/", "/depth_lcam_front/")
                .replace("_lcam_front.png", "_lcam_front_depth.png");
            let depth = match dz.as_mut().and_then(|z| read_zip_entry(z, &dname).ok()) {
                Some(db) => DepthPayload::TartanAirV2(db),
                None => DepthPayload::None,
            };
            // `<env>/<Data_easy>/<P000>/image_lcam_front/000096_lcam_front.png`
            // Group by top-level 3D environment (`<env>`) so sibling trajectories
            // `P000..P015` inside the same scene never straddle train and val.
            let group_id = match name.split_once('/') {
                Some((env, _)) if !env.is_empty() => env.to_string(),
                _ => name.clone(),
            };
            sink.push(RawCandidate {
                image_id: name.trim_end_matches(".png").to_string(),
                group_id,
                spdx: sink.src.spdx,
                source_url: None,
                landing_url: None,
                author: None,
                author_profile_url: None,
                flickr_photo_id: None,
                exif: ExifMeta::default(),
                image: ImagePayload::Srgb(ib),
                depth,
                fg: MaskPayload::None,
                face: MaskPayload::None,
                eye: MaskPayload::None,
                dp_left: None,
                dp_right: None,
                dp_conf: None,
            })?;
        }
    }
    Ok(())
}

fn ingest_bop_rgbd(raw_dir: &Path, sink: &mut DedupSink<'_>) -> DataResult<()> {
    let zips: Vec<PathBuf> = list_files_recursive(raw_dir)
        .into_iter()
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("zip"))
        .collect();
    if zips.is_empty() {
        sink.skip(SkipReason::MissingRawArtifact, &sink.src.id, "no BOP .zip");
        return Ok(());
    }
    let stride = sink.src.frame_stride.max(1);
    for zp in zips {
        if sink.at_limit() {
            break;
        }
        let zstem = zp
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("bop")
            .to_string();
        let mut z = match open_zip(&zp) {
            Ok(z) => z,
            Err(e) => {
                sink.skip(SkipReason::CorruptArchive, &zp.display().to_string(), &e);
                continue;
            }
        };
        let mut rgbs = Vec::new();
        let mut cams = Vec::new();
        let mut masks_by_key: HashMap<String, Vec<String>> = HashMap::new();
        for n in zip_names(&z) {
            if n.ends_with("/scene_camera.json") {
                cams.push(n.to_string());
            } else if n.contains("/rgb/") && (n.ends_with(".png") || n.ends_with(".jpg")) {
                rgbs.push(n.to_string());
            } else if n.contains("/mask_visib/") && n.ends_with(".png") {
                if let Some((pfx, file)) = n.rsplit_once("/mask_visib/") {
                    if let Some((fid, _)) = file.split_once('_') {
                        let v = masks_by_key.entry(format!("{pfx}/{fid}")).or_default();
                        if v.len() < 8 {
                            v.push(n.to_string());
                        }
                    }
                }
            }
        }
        // Parse per-scene depth_scale (mm per DN) from scene_camera.json.
        let mut scale_by_scene: HashMap<String, f32> = HashMap::new();
        for cn in cams {
            let Some((pfx, _)) = cn.rsplit_once("/scene_camera.json") else {
                continue;
            };
            if let Ok(b) = read_zip_entry(&mut z, &cn) {
                if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&b) {
                    if let Some(ds) = v
                        .as_object()
                        .and_then(|o| o.values().next())
                        .and_then(|e| e.get("depth_scale"))
                        .and_then(|x| x.as_f64())
                    {
                        if ds.is_finite() && ds > 0.0 {
                            scale_by_scene.insert(pfx.to_string(), (ds * 1e-3) as f32);
                        }
                    }
                }
            }
        }
        rgbs.sort();
        for rn in rgbs.into_iter().step_by(stride) {
            if sink.at_limit() {
                break;
            }
            let Some((pfx, file)) = rn.rsplit_once("/rgb/") else {
                continue;
            };
            let fid = file.split('.').next().unwrap_or(file);
            let ib = match read_zip_entry(&mut z, &rn) {
                Ok(b) => b,
                Err(e) => {
                    sink.skip(SkipReason::TruncatedArchive, &rn, &e);
                    continue;
                }
            };
            let dn = format!("{pfx}/depth/{fid}.png");
            let scale_m = scale_by_scene
                .get(pfx)
                .copied()
                .or(sink.src.depth_scale_m)
                .unwrap_or(0.0001);
            let depth = match read_zip_entry(&mut z, &dn) {
                Ok(db) => DepthPayload::PngU16 { bytes: db, scale_m },
                Err(_) => DepthPayload::None,
            };
            let fg = match masks_by_key.get(&format!("{pfx}/{fid}")) {
                Some(ms) => {
                    let bs: Vec<Vec<u8>> = ms
                        .iter()
                        .filter_map(|m| read_zip_entry(&mut z, m).ok())
                        .collect();
                    if bs.is_empty() {
                        MaskPayload::None
                    } else {
                        MaskPayload::PngUnion(bs)
                    }
                }
                None => MaskPayload::None,
            };
            sink.push(RawCandidate {
                image_id: format!("{zstem}/{pfx}/{fid}"),
                group_id: format!("{zstem}/{pfx}"),
                spdx: sink.src.spdx,
                source_url: None,
                landing_url: None,
                author: None,
                author_profile_url: None,
                flickr_photo_id: None,
                exif: ExifMeta::default(),
                image: ImagePayload::Srgb(ib),
                depth,
                fg,
                face: MaskPayload::None,
                eye: MaskPayload::None,
                dp_left: None,
                dp_right: None,
                dp_conf: None,
            })?;
        }
    }
    Ok(())
}

fn ingest_tum_rgbd(raw_dir: &Path, sink: &mut DedupSink<'_>) -> DataResult<()> {
    let tgzs: Vec<PathBuf> = list_files_recursive(raw_dir)
        .into_iter()
        .filter(|p| {
            let s = p.to_string_lossy();
            s.ends_with(".tgz") || s.ends_with(".tar.gz")
        })
        .collect();
    if tgzs.is_empty() {
        sink.skip(SkipReason::MissingRawArtifact, &sink.src.id, "no TUM .tgz");
        return Ok(());
    }
    let stride = sink.src.frame_stride.max(1);
    let scale_m = sink.src.depth_scale_m.unwrap_or(0.0002);
    for tp in tgzs {
        if sink.at_limit() {
            break;
        }
        let seq = tp
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("tum")
            .trim_end_matches(".tgz")
            .trim_end_matches(".tar.gz")
            .to_string();
        let Ok(f) = File::open(&tp) else {
            sink.skip(SkipReason::CorruptArchive, &seq, "open failed");
            continue;
        };
        let mut arch = tar::Archive::new(GzDecoder::new(BufReader::with_capacity(1 << 20, f)));
        let Ok(entries) = arch.entries() else {
            sink.skip(SkipReason::CorruptArchive, &seq, "tar header failed");
            continue;
        };
        let mut store = BoundedBlobStore::new(sink.tmp_dir, sink.opts.tar_pair_budget);
        // Per-stream cap: TUM archives group `rgb/` and `depth/` separately, so
        // each queue holds at most `max_pending_slots` handles (<= 2x total)
        // while sharing the single `BoundedBlobStore` RAM/spill byte budget.
        let max_slots = sink.opts.tar_pair_budget.max_pending_slots.max(1);
        let mut rgbs: VecDeque<(f64, String, u64)> = VecDeque::new();
        let mut deps: VecDeque<(f64, u64)> = VecDeque::new();
        let mut rgb_seen = 0usize;
        for er in entries {
            let mut e = match er {
                Ok(e) => e,
                Err(err) => {
                    sink.skip(SkipReason::TruncatedArchive, &seq, &err.to_string());
                    break;
                }
            };
            let Ok(p) = e.path() else { continue };
            let ps = p.to_string_lossy().to_string();
            if ps.contains("/rgb/") && ps.ends_with(".png") {
                let keep = rgb_seen.is_multiple_of(stride);
                rgb_seen += 1;
                if !keep {
                    continue;
                }
                let stem = ps.rsplit('/').next().unwrap_or("").trim_end_matches(".png");
                if let Ok(ts) = stem.parse::<f64>() {
                    if let Ok(b) = read_limited(&mut e) {
                        if rgbs.len() >= max_slots {
                            if let Some((_, _, old_h)) = rgbs.pop_front() {
                                store.remove(old_h);
                                store.stats.evicted_slots += 1;
                            }
                        }
                        if let Some(h) = store.put(b)? {
                            rgbs.push_back((ts, stem.to_string(), h));
                        }
                    }
                }
            } else if ps.contains("/depth/") && ps.ends_with(".png") {
                let stem = ps.rsplit('/').next().unwrap_or("").trim_end_matches(".png");
                if let Ok(ts) = stem.parse::<f64>() {
                    if let Ok(b) = read_limited(&mut e) {
                        if deps.len() >= max_slots {
                            if let Some((_, old_h)) = deps.pop_front() {
                                store.remove(old_h);
                                store.stats.evicted_slots += 1;
                            }
                        }
                        if let Some(h) = store.put(b)? {
                            deps.push_back((ts, h));
                        }
                    }
                }
            }
        }
        let mut rgbs: Vec<(f64, String, u64)> = rgbs.into();
        let mut deps: Vec<(f64, u64)> = deps.into();
        rgbs.sort_by(|a, b| a.0.total_cmp(&b.0));
        deps.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (ts, stem, rgb_h) in rgbs {
            if sink.at_limit() {
                break;
            }
            let Some(ib) = store.take(rgb_h)? else {
                continue;
            };
            let depth = if deps.is_empty() {
                DepthPayload::None
            } else {
                let pos = deps.partition_point(|(dt, _)| *dt < ts);
                let mut best: Option<(f64, usize)> = None;
                for ci in [pos.saturating_sub(1), pos] {
                    if ci < deps.len() {
                        let diff = (deps[ci].0 - ts).abs();
                        if diff <= 0.05 && best.is_none_or(|(bd, _)| diff < bd) {
                            best = Some((diff, ci));
                        }
                    }
                }
                match best {
                    Some((_, i)) => match store.read(deps[i].1)? {
                        Some(bytes) => DepthPayload::PngU16 { bytes, scale_m },
                        None => DepthPayload::None,
                    },
                    None => DepthPayload::None,
                }
            };
            sink.push(RawCandidate {
                image_id: format!("{seq}/{stem}"),
                group_id: seq.clone(),
                spdx: sink.src.spdx,
                source_url: None,
                landing_url: None,
                author: None,
                author_profile_url: None,
                flickr_photo_id: None,
                exif: ExifMeta::default(),
                image: ImagePayload::Srgb(ib),
                depth,
                fg: MaskPayload::None,
                face: MaskPayload::None,
                eye: MaskPayload::None,
                dp_left: None,
                dp_right: None,
                dp_conf: None,
            })?;
        }
    }
    Ok(())
}

struct ClearGraspItem {
    key: String,
    group: String,
    rgb: Vec<u8>,
    dep: Option<Vec<u8>>,
    mask: Option<Vec<u8>>,
}

/// Streams a ClearGrasp tar archive with a bounded pending-entry `HashMap` and
/// spill-backed blob store. Returns `(stats, truncation_err)`; `on_item` returns
/// `Ok(false)` to stop early once the caller reaches its frame cap.
fn stream_cleargrasp_tar<R: Read, F>(
    reader: R,
    stride: usize,
    spill_dir: &Path,
    budget: TarPairBudget,
    mut on_item: F,
) -> DataResult<Option<(TarSpillStats, Option<String>)>>
where
    F: FnMut(ClearGraspItem) -> DataResult<bool>,
{
    #[derive(Default)]
    struct Slot {
        group: String,
        rgb: Option<u64>,
        dep: Option<u64>,
        mask: Option<u64>,
    }
    fn emit_slot<F>(
        key: String,
        slot: Slot,
        store: &mut BoundedBlobStore,
        on_item: &mut F,
    ) -> DataResult<bool>
    where
        F: FnMut(ClearGraspItem) -> DataResult<bool>,
    {
        let rgb = store.take_opt(slot.rgb)?;
        let dep = store.take_opt(slot.dep)?;
        let mask = store.take_opt(slot.mask)?;
        if let Some(rgb) = rgb {
            return on_item(ClearGraspItem {
                key,
                group: slot.group,
                rgb,
                dep,
                mask,
            });
        }
        Ok(true)
    }

    let mut arch = tar::Archive::new(reader);
    let Ok(entries) = arch.entries() else {
        return Ok(None);
    };
    let mut store = BoundedBlobStore::new(spill_dir, budget);
    let mut pending: HashMap<String, Slot> = HashMap::new();
    let mut fifo: VecDeque<String> = VecDeque::new();
    let mut trunc_err = None;
    let mut keep_going = true;
    for er in entries {
        if !keep_going {
            break;
        }
        let mut e = match er {
            Ok(e) => e,
            Err(err) => {
                trunc_err = Some(err.to_string());
                break;
            }
        };
        let Ok(p) = e.path() else { continue };
        let ps = p.to_string_lossy().to_string();
        let file = ps.rsplit('/').next().unwrap_or("");
        let kind = if file.ends_with("-rgb.jpg") || file.ends_with("-transparent-rgb-img.jpg") {
            0
        } else if file.ends_with("-depth-rectified.exr") || file.ends_with("-opaque-depth-img.exr")
        {
            1
        } else if file.ends_with("-segmentation-mask.png") || file.ends_with("-mask.png") {
            2
        } else {
            continue;
        };
        let Some((fid, _)) = file.split_once('-') else {
            continue;
        };
        if let Ok(num) = fid.parse::<usize>() {
            if !num.is_multiple_of(stride) {
                continue;
            }
        }
        let parts: Vec<&str> = ps.split('/').collect();
        let group = if parts.len() >= 3 {
            format!("{}/{}", parts[1], parts[2])
        } else {
            "cleargrasp".to_string()
        };
        let key = format!("{group}/{fid}");
        let Ok(b) = read_limited(&mut e) else {
            continue;
        };
        if let Some((ev_k, ev_slot)) =
            evict_oldest_slot_if_full(&mut pending, &mut fifo, &key, budget.max_pending_slots)
        {
            store.stats.evicted_slots += 1;
            keep_going = emit_slot(ev_k, ev_slot, &mut store, &mut on_item)?;
            if !keep_going {
                break;
            }
        }
        let sl = pending.entry(key.clone()).or_default();
        sl.group = group;
        match kind {
            0 => store.replace(&mut sl.rgb, b)?,
            1 => store.replace(&mut sl.dep, b)?,
            _ => store.replace(&mut sl.mask, b)?,
        }
        if sl.rgb.is_some() && sl.dep.is_some() && sl.mask.is_some() {
            if let Some(done) = pending.remove(&key) {
                keep_going = emit_slot(key, done, &mut store, &mut on_item)?;
            }
        }
    }
    if keep_going {
        let mut keys: Vec<String> = pending.keys().cloned().collect();
        keys.sort();
        for key in keys {
            let Some(done) = pending.remove(&key) else {
                continue;
            };
            if !emit_slot(key, done, &mut store, &mut on_item)? {
                break;
            }
        }
    }
    Ok(Some((store.stats, trunc_err)))
}

fn ingest_cleargrasp(raw_dir: &Path, sink: &mut DedupSink<'_>) -> DataResult<()> {
    let tars: Vec<PathBuf> = list_files_recursive(raw_dir)
        .into_iter()
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("tar"))
        .collect();
    if tars.is_empty() {
        sink.skip(
            SkipReason::MissingRawArtifact,
            &sink.src.id,
            "no ClearGrasp .tar",
        );
        return Ok(());
    }
    let stride = sink.src.frame_stride.max(1);
    let budget = sink.opts.tar_pair_budget;
    let tmp_dir = sink.tmp_dir.to_path_buf();
    for tp in tars {
        if sink.at_limit() {
            break;
        }
        let Ok(f) = File::open(&tp) else { continue };
        let res = stream_cleargrasp_tar(
            BufReader::with_capacity(1 << 20, f),
            stride,
            &tmp_dir,
            budget,
            |item| {
                sink.push(RawCandidate {
                    image_id: item.key,
                    group_id: item.group,
                    spdx: sink.src.spdx,
                    source_url: None,
                    landing_url: None,
                    author: None,
                    author_profile_url: None,
                    flickr_photo_id: None,
                    exif: ExifMeta::default(),
                    image: ImagePayload::Srgb(item.rgb),
                    depth: item.dep.map_or(DepthPayload::None, DepthPayload::Exr),
                    fg: item.mask.map_or(MaskPayload::None, MaskPayload::Png),
                    face: MaskPayload::None,
                    eye: MaskPayload::None,
                    dp_left: None,
                    dp_right: None,
                    dp_conf: None,
                })?;
                Ok(!sink.at_limit())
            },
        )?;
        match res {
            None => sink.skip(SkipReason::CorruptArchive, &tp.display().to_string(), "tar"),
            Some((stats, trunc)) => {
                if let Some(err) = trunc {
                    sink.skip(
                        SkipReason::TruncatedArchive,
                        &tp.display().to_string(),
                        &err,
                    );
                }
                if stats.spilled_blobs > 0 || stats.evicted_slots > 0 {
                    eprintln!(
                        "[dedup] cleargrasp {} peak_mem={}B/{} spilled={} ({}B) evicted={}",
                        tp.file_name().and_then(|s| s.to_str()).unwrap_or("tar"),
                        stats.peak_mem_bytes,
                        stats.peak_mem_entries,
                        stats.spilled_blobs,
                        stats.spilled_bytes,
                        stats.evicted_slots,
                    );
                }
            }
        }
    }
    Ok(())
}

fn ingest_cube_plus_plus(raw_dir: &Path, sink: &mut DedupSink<'_>) -> DataResult<()> {
    let zips: Vec<PathBuf> = list_files_recursive(raw_dir)
        .into_iter()
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("zip"))
        .collect();
    if zips.is_empty() {
        sink.skip(
            SkipReason::MissingRawArtifact,
            &sink.src.id,
            "no Cube++ .zip",
        );
        return Ok(());
    }
    let black = sink.src.black_level.unwrap_or(2048.0);
    let white = sink.src.white_level.unwrap_or(16_383.0);
    let stride = sink.src.frame_stride.max(1);
    for zp in zips {
        if sink.at_limit() {
            break;
        }
        let mut z = match open_zip(&zp) {
            Ok(z) => z,
            Err(e) => {
                sink.skip(SkipReason::CorruptArchive, &zp.display().to_string(), &e);
                continue;
            }
        };
        let mut names: Vec<String> = zip_names(&z)
            .into_iter()
            .filter(|n| n.to_ascii_lowercase().ends_with(".png") && !n.contains("auxiliary"))
            .collect();
        names.sort();
        for name in names.into_iter().step_by(stride) {
            if sink.at_limit() {
                break;
            }
            let b = match read_zip_entry(&mut z, &name) {
                Ok(b) => b,
                Err(e) => {
                    sink.skip(SkipReason::TruncatedArchive, &name, &e);
                    continue;
                }
            };
            let stem = name
                .rsplit('/')
                .next()
                .unwrap_or(&name)
                .trim_end_matches(".png")
                .to_string();
            sink.push(RawCandidate {
                image_id: stem.clone(),
                group_id: stem,
                spdx: sink.src.spdx,
                source_url: None,
                landing_url: None,
                author: None,
                author_profile_url: None,
                flickr_photo_id: None,
                exif: ExifMeta::default(),
                image: ImagePayload::LinearPng16 {
                    bytes: b,
                    black,
                    white,
                },
                depth: DepthPayload::None,
                fg: MaskPayload::None,
                face: MaskPayload::None,
                eye: MaskPayload::None,
                dp_left: None,
                dp_right: None,
                dp_conf: None,
            })?;
        }
    }
    Ok(())
}

fn ingest_raw_zips(raw_dir: &Path, is_sid: bool, sink: &mut DedupSink<'_>) -> DataResult<()> {
    let zips: Vec<PathBuf> = list_files_recursive(raw_dir)
        .into_iter()
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("zip"))
        .collect();
    if zips.is_empty() {
        sink.skip(SkipReason::MissingRawArtifact, &sink.src.id, "no RAW .zip");
        return Ok(());
    }
    let stride = sink.src.frame_stride.max(1);
    for zp in zips {
        if sink.at_limit() {
            break;
        }
        let zstem = zp
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("raw")
            .to_string();
        let mut z = match open_zip(&zp) {
            Ok(z) => z,
            Err(e) => {
                sink.skip(SkipReason::CorruptArchive, &zp.display().to_string(), &e);
                continue;
            }
        };
        let mut names: Vec<String> = zip_names(&z)
            .into_iter()
            .filter(|n| {
                let lc = n.to_ascii_lowercase();
                lc.ends_with(".dng")
                    || lc.ends_with(".arw")
                    || lc.ends_with(".raf")
                    || lc.ends_with(".cr2")
            })
            .collect();
        names.sort();
        for name in names.into_iter().step_by(stride) {
            if sink.at_limit() {
                break;
            }
            let b = match read_zip_entry(&mut z, &name) {
                Ok(b) => b,
                Err(e) => {
                    sink.skip(SkipReason::TruncatedArchive, &name, &e);
                    continue;
                }
            };
            let file = name.rsplit('/').next().unwrap_or(&name);
            let ext = file
                .rsplit('.')
                .next()
                .unwrap_or("raw")
                .to_ascii_lowercase();
            let mut exif = ExifMeta::default();
            let group_id = if is_sid {
                // `10003_00_0.1s.ARW` -> scene `10003`, exposure `0.1` s
                let stem = file.rsplit_once('.').map_or(file, |(s, _)| s);
                let parts: Vec<&str> = stem.split('_').collect();
                if let Some(last) = parts.last().and_then(|s| s.strip_suffix('s')) {
                    exif.exposure_s = last.parse::<f32>().ok();
                }
                format!("scene_{}", parts.first().copied().unwrap_or(stem))
            } else {
                zstem.clone()
            };
            let image = if ext == "dng" {
                ImagePayload::DngOrTiff { bytes: b, ext }
            } else {
                ImagePayload::ProprietaryRaw { bytes: b, ext }
            };
            sink.push(RawCandidate {
                image_id: format!("{zstem}/{name}"),
                group_id,
                spdx: sink.src.spdx,
                source_url: None,
                landing_url: None,
                author: None,
                author_profile_url: None,
                flickr_photo_id: None,
                exif,
                image,
                depth: DepthPayload::None,
                fg: MaskPayload::None,
                face: MaskPayload::None,
                eye: MaskPayload::None,
                dp_left: None,
                dp_right: None,
                dp_conf: None,
            })?;
        }
    }
    Ok(())
}

fn ingest_polyhaven(raw_dir: &Path, sink: &mut DedupSink<'_>) -> DataResult<()> {
    let files: Vec<PathBuf> = list_files_recursive(raw_dir)
        .into_iter()
        .filter(|p| {
            matches!(
                p.extension()
                    .and_then(|s| s.to_str())
                    .map(str::to_ascii_lowercase)
                    .as_deref(),
                Some("hdr" | "exr")
            )
        })
        .collect();
    if files.is_empty() {
        sink.skip(SkipReason::MissingRawArtifact, &sink.src.id, "no .hdr/.exr");
        return Ok(());
    }
    for fp in files.into_iter().step_by(sink.src.frame_stride.max(1)) {
        if sink.at_limit() {
            break;
        }
        let stem = fp
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("hdri")
            .to_string();
        let Ok(b) = fs::read(&fp) else {
            sink.skip(SkipReason::CorruptRaw, &stem, "read failed");
            continue;
        };
        sink.push(RawCandidate {
            image_id: stem.clone(),
            group_id: stem,
            spdx: sink.src.spdx,
            source_url: None,
            landing_url: None,
            author: None,
            author_profile_url: None,
            flickr_photo_id: None,
            exif: ExifMeta::default(),
            image: ImagePayload::HdrOrExr(b),
            depth: DepthPayload::None,
            fg: MaskPayload::None,
            face: MaskPayload::None,
            eye: MaskPayload::None,
            dp_left: None,
            dp_right: None,
            dp_conf: None,
        })?;
    }
    Ok(())
}

fn ingest_raw_rain(raw_dir: &Path, sink: &mut DedupSink<'_>) -> DataResult<()> {
    let files: Vec<PathBuf> = list_files_recursive(raw_dir)
        .into_iter()
        .filter(|p| {
            p.extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("pgm"))
        })
        .collect();
    if files.is_empty() {
        sink.skip(SkipReason::MissingRawArtifact, &sink.src.id, "no .pgm");
        return Ok(());
    }
    let pat = BayerPattern::parse(sink.src.bayer_pattern.as_deref());
    let black = sink.src.black_level.unwrap_or(0.0);
    let white = sink.src.white_level.unwrap_or(65_535.0);
    for fp in files.into_iter().step_by(sink.src.frame_stride.max(1)) {
        if sink.at_limit() {
            break;
        }
        let rel = fp
            .strip_prefix(raw_dir)
            .unwrap_or(&fp)
            .to_string_lossy()
            .to_string();
        let group = rel.split('/').next().unwrap_or("scene").to_string();
        let Ok(b) = fs::read(&fp) else {
            sink.skip(SkipReason::CorruptRaw, &rel, "read failed");
            continue;
        };
        sink.push(RawCandidate {
            image_id: rel,
            group_id: group,
            spdx: sink.src.spdx,
            source_url: None,
            landing_url: None,
            author: None,
            author_profile_url: None,
            flickr_photo_id: None,
            exif: ExifMeta::default(),
            image: ImagePayload::BayerPgm {
                bytes: b,
                pattern: pat,
                black,
                white,
            },
            depth: DepthPayload::None,
            fg: MaskPayload::None,
            face: MaskPayload::None,
            eye: MaskPayload::None,
            dp_left: None,
            dp_right: None,
            dp_conf: None,
        })?;
    }
    Ok(())
}

fn ingest_google_dpmvd(raw_dir: &Path, sink: &mut DedupSink<'_>) -> DataResult<()> {
    let tgzs: Vec<PathBuf> = list_files_recursive(raw_dir)
        .into_iter()
        .filter(|p| {
            let s = p.to_string_lossy();
            s.ends_with(".tgz") || s.ends_with(".tar.gz")
        })
        .collect();
    if tgzs.is_empty() {
        sink.skip(
            SkipReason::MissingRawArtifact,
            &sink.src.id,
            "no DPMVD .tgz",
        );
        return Ok(());
    }
    #[derive(Default)]
    struct DpSlot {
        cap: String,
        rgb: Option<u64>,
        left: Option<u64>,
        right: Option<u64>,
        dep: Option<u64>,
        conf: Option<u64>,
    }
    fn emit_dp_slot(
        key: String,
        d: DpSlot,
        store: &mut BoundedBlobStore,
        sink: &mut DedupSink<'_>,
    ) -> DataResult<()> {
        let rgb = store.take_opt(d.rgb)?;
        let left = store.take_u16_opt(d.left)?;
        let right = store.take_u16_opt(d.right)?;
        let dep = store.take_opt(d.dep)?;
        let conf = store.take_opt(d.conf)?;
        match (rgb, left, right) {
            (Some(rgb), Some(l), Some(r)) => sink.push(RawCandidate {
                image_id: key,
                group_id: d.cap,
                spdx: sink.src.spdx,
                source_url: None,
                landing_url: None,
                author: None,
                author_profile_url: None,
                flickr_photo_id: None,
                exif: ExifMeta::default(),
                image: ImagePayload::Srgb(rgb),
                depth: dep.map_or(DepthPayload::None, DepthPayload::DpmvdRel),
                fg: MaskPayload::None,
                face: MaskPayload::None,
                eye: MaskPayload::None,
                dp_left: Some(l),
                dp_right: Some(r),
                dp_conf: conf,
            }),
            _ => {
                sink.skip(SkipReason::UnpairedDualPixel, &key, "missing L/R/RGB");
                Ok(())
            }
        }
    }
    let budget = sink.opts.tar_pair_budget;
    for tp in tgzs {
        if sink.at_limit() {
            break;
        }
        let Ok(f) = File::open(&tp) else { continue };
        let mut arch = tar::Archive::new(GzDecoder::new(BufReader::with_capacity(1 << 20, f)));
        let Ok(entries) = arch.entries() else {
            sink.skip(SkipReason::CorruptArchive, &tp.display().to_string(), "tar");
            continue;
        };
        let mut store = BoundedBlobStore::new(sink.tmp_dir, budget);
        let mut slots: HashMap<String, DpSlot> = HashMap::new();
        let mut fifo: VecDeque<String> = VecDeque::new();
        for er in entries {
            if sink.at_limit() {
                break;
            }
            let mut e = match er {
                Ok(e) => e,
                Err(err) => {
                    sink.skip(
                        SkipReason::TruncatedArchive,
                        &tp.display().to_string(),
                        &err.to_string(),
                    );
                    break;
                }
            };
            let Ok(p) = e.path() else { continue };
            let ps = p.to_string_lossy().to_string();
            let parts: Vec<&str> = ps.split('/').collect();
            if parts.len() < 3 {
                continue;
            }
            let dir = parts[parts.len() - 3];
            let cap = parts[parts.len() - 2];
            let file = parts[parts.len() - 1];
            let (kind, view) = if dir == "scaled_images" {
                let Some(v) = file
                    .strip_prefix("result_scaled_image_")
                    .and_then(|s| s.strip_suffix(".jpg"))
                else {
                    continue;
                };
                (0, v)
            } else if dir == "raw_left_pd" {
                let Some(v) = file
                    .strip_prefix("result_pd_left_")
                    .and_then(|s| s.strip_suffix(".png"))
                else {
                    continue;
                };
                (1, v)
            } else if dir == "raw_right_pd" {
                let Some(v) = file
                    .strip_prefix("result_pd_right_")
                    .and_then(|s| s.strip_suffix(".png"))
                else {
                    continue;
                };
                (2, v)
            } else if dir == "merged_depth" {
                let Some(v) = file
                    .strip_prefix("result_merged_depth_")
                    .and_then(|s| s.strip_suffix(".png"))
                else {
                    continue;
                };
                (3, v)
            } else if dir == "merged_conf" {
                let Some(v) = file
                    .strip_prefix("result_merged_conf_")
                    .and_then(|s| s.strip_suffix(".exr"))
                else {
                    continue;
                };
                (4, v)
            } else {
                continue;
            };
            let Ok(b) = read_limited(&mut e) else {
                continue;
            };
            let key = format!("{cap}/{view}");
            if let Some((ev_k, ev_slot)) =
                evict_oldest_slot_if_full(&mut slots, &mut fifo, &key, budget.max_pending_slots)
            {
                store.stats.evicted_slots += 1;
                emit_dp_slot(ev_k, ev_slot, &mut store, sink)?;
                if sink.at_limit() {
                    break;
                }
            }
            let sl = slots.entry(key.clone()).or_default();
            sl.cap = cap.to_string();
            match kind {
                0 => store.replace(&mut sl.rgb, b)?,
                1 => {
                    if let Ok(v) = decode_gray_u16(&b, DP_W, DP_H) {
                        store.replace_u16(&mut sl.left, &v)?;
                    }
                }
                2 => {
                    if let Ok(v) = decode_gray_u16(&b, DP_W, DP_H) {
                        store.replace_u16(&mut sl.right, &v)?;
                    }
                }
                3 => store.replace(&mut sl.dep, b)?,
                _ => {
                    if let Some(v) = decode_conf_exr_u8(&b, DP_W, DP_H) {
                        store.replace(&mut sl.conf, v)?;
                    }
                }
            }
            if sl.rgb.is_some()
                && sl.left.is_some()
                && sl.right.is_some()
                && sl.dep.is_some()
                && sl.conf.is_some()
            {
                if let Some(d) = slots.remove(&key) {
                    emit_dp_slot(key, d, &mut store, sink)?;
                }
            }
        }
        let mut keys: Vec<String> = slots.keys().cloned().collect();
        keys.sort();
        for key in keys {
            if sink.at_limit() {
                break;
            }
            let Some(d) = slots.remove(&key) else {
                continue;
            };
            emit_dp_slot(key, d, &mut store, sink)?;
        }
        if store.stats.spilled_blobs > 0 || store.stats.evicted_slots > 0 {
            eprintln!(
                "[dedup] dpmvd {} peak_mem={}B/{} spilled={} ({}B) evicted={}",
                tp.file_name().and_then(|s| s.to_str()).unwrap_or("tgz"),
                store.stats.peak_mem_bytes,
                store.stats.peak_mem_entries,
                store.stats.spilled_blobs,
                store.stats.spilled_bytes,
                store.stats.evicted_slots,
            );
        }
    }
    Ok(())
}

fn fill_rect_mask(mask: &mut [u8], x0: f64, y0: f64, x1: f64, y1: f64) {
    let ix0 = ((x0.clamp(0.0, 1.0) * MASK_W as f64).floor() as usize).min(MASK_W - 1);
    let ix1 = ((x1.clamp(0.0, 1.0) * MASK_W as f64).ceil() as usize).clamp(ix0 + 1, MASK_W);
    let iy0 = ((y0.clamp(0.0, 1.0) * MASK_H as f64).floor() as usize).min(MASK_H - 1);
    let iy1 = ((y1.clamp(0.0, 1.0) * MASK_H as f64).ceil() as usize).clamp(iy0 + 1, MASK_H);
    for y in iy0..iy1 {
        for x in ix0..ix1 {
            mask[y * MASK_W + x] = 255;
        }
    }
}

fn ingest_coco2017(raw_dir: &Path, sink: &mut DedupSink<'_>) -> DataResult<()> {
    struct CocoImg {
        id: u64,
        w: f64,
        h: f64,
        spdx: Option<SpdxLicense>,
        flickr_url: Option<String>,
        coco_url: Option<String>,
        fg_boxes: Vec<[f64; 4]>,
        face_boxes: Vec<[f64; 4]>,
        eyes: Vec<[f64; 2]>,
    }
    let mut by_file: HashMap<String, CocoImg> = HashMap::new();
    let mut id_to_file: HashMap<u64, String> = HashMap::new();

    for (zip_name, inner) in [
        (
            "annotations_trainval2017.zip",
            "annotations/person_keypoints_train2017.json",
        ),
        (
            "image_info_unlabeled2017.zip",
            "annotations/image_info_unlabeled2017.json",
        ),
    ] {
        let zp = raw_dir.join(zip_name);
        if !zp.is_file() {
            continue;
        }
        let Ok(mut z) = open_zip(&zp) else {
            sink.skip(SkipReason::CorruptArchive, zip_name, "open failed");
            continue;
        };
        let Ok(entry) = z.by_name(inner) else {
            continue;
        };
        let Ok(val) = serde_json::from_reader::<_, serde_json::Value>(entry) else {
            sink.skip(SkipReason::CorruptArchive, inner, "json parse failed");
            continue;
        };
        if let Some(imgs) = val.get("images").and_then(|x| x.as_array()) {
            for im in imgs {
                let Some(id) = im.get("id").and_then(|x| x.as_u64()) else {
                    continue;
                };
                let Some(fnm) = im.get("file_name").and_then(|x| x.as_str()) else {
                    continue;
                };
                let lic = im.get("license").and_then(|x| x.as_i64()).unwrap_or(-1);
                let w = im
                    .get("width")
                    .and_then(|x| x.as_f64())
                    .unwrap_or(1.0)
                    .max(1.0);
                let h = im
                    .get("height")
                    .and_then(|x| x.as_f64())
                    .unwrap_or(1.0)
                    .max(1.0);
                id_to_file.insert(id, fnm.to_string());
                by_file.insert(
                    fnm.to_string(),
                    CocoImg {
                        id,
                        w,
                        h,
                        spdx: SpdxLicense::from_coco_flickr_id(lic),
                        flickr_url: im
                            .get("flickr_url")
                            .and_then(|x| x.as_str())
                            .map(str::to_string),
                        coco_url: im
                            .get("coco_url")
                            .and_then(|x| x.as_str())
                            .map(str::to_string),
                        fg_boxes: Vec::new(),
                        face_boxes: Vec::new(),
                        eyes: Vec::new(),
                    },
                );
            }
        }
        if let Some(anns) = val.get("annotations").and_then(|x| x.as_array()) {
            for an in anns {
                let Some(iid) = an.get("image_id").and_then(|x| x.as_u64()) else {
                    continue;
                };
                let Some(fnm) = id_to_file.get(&iid) else {
                    continue;
                };
                let Some(ci) = by_file.get_mut(fnm) else {
                    continue;
                };
                if ci.spdx.is_none() {
                    continue;
                }
                if let Some(bb) = an.get("bbox").and_then(|x| x.as_array()) {
                    if bb.len() == 4 {
                        let x = bb[0].as_f64().unwrap_or(0.0);
                        let y = bb[1].as_f64().unwrap_or(0.0);
                        let bw = bb[2].as_f64().unwrap_or(0.0);
                        let bh = bb[3].as_f64().unwrap_or(0.0);
                        if bw > 2.0 && bh > 2.0 {
                            ci.fg_boxes.push([
                                x / ci.w,
                                y / ci.h,
                                (x + bw) / ci.w,
                                (y + bh) / ci.h,
                            ]);
                        }
                    }
                }
                if let Some(kps) = an.get("keypoints").and_then(|x| x.as_array()) {
                    if kps.len() >= 15 {
                        let mut pts = Vec::new();
                        for ki in 0..5 {
                            let kx = kps[ki * 3].as_f64().unwrap_or(0.0);
                            let ky = kps[ki * 3 + 1].as_f64().unwrap_or(0.0);
                            let kv = kps[ki * 3 + 2].as_i64().unwrap_or(0);
                            if kv > 0 {
                                let (nx, ny) = (kx / ci.w, ky / ci.h);
                                pts.push((nx, ny));
                                if ki == 1 || ki == 2 {
                                    ci.eyes.push([nx, ny]);
                                }
                            }
                        }
                        if pts.len() >= 2 {
                            let x0 = pts.iter().map(|p| p.0).fold(1.0f64, f64::min);
                            let x1 = pts.iter().map(|p| p.0).fold(0.0f64, f64::max);
                            let y0 = pts.iter().map(|p| p.1).fold(1.0f64, f64::min);
                            let y1 = pts.iter().map(|p| p.1).fold(0.0f64, f64::max);
                            let pad = ((x1 - x0).max(y1 - y0) * 0.45).max(0.01);
                            ci.face_boxes.push([x0 - pad, y0 - pad, x1 + pad, y1 + pad]);
                        }
                    }
                }
            }
        }
    }

    if by_file.is_empty() {
        sink.skip(
            SkipReason::MissingRequiredMetadata,
            &sink.src.id,
            "missing COCO annotation JSON required for per-image Flickr license gate",
        );
        return Ok(());
    }

    for iz_name in ["train2017.zip", "unlabeled2017.zip"] {
        if sink.at_limit() {
            break;
        }
        let zp = raw_dir.join(iz_name);
        if !zp.is_file() {
            continue;
        }
        let mut z = match open_zip(&zp) {
            Ok(z) => z,
            Err(e) => {
                sink.skip(SkipReason::CorruptArchive, iz_name, &e);
                continue;
            }
        };
        let mut names: Vec<String> = zip_names(&z)
            .into_iter()
            .filter(|n| n.ends_with(".jpg"))
            .collect();
        names.sort();
        for name in names.into_iter().step_by(sink.src.frame_stride.max(1)) {
            if sink.at_limit() {
                break;
            }
            let file = name.rsplit('/').next().unwrap_or(&name);
            let Some(ci) = by_file.get(file) else {
                sink.skip(SkipReason::RejectedItemLicense, file, "no license record");
                continue;
            };
            let Some(spdx) = ci.spdx else {
                sink.skip(
                    SkipReason::RejectedItemLicense,
                    file,
                    "non-permissive Flickr license",
                );
                continue;
            };
            let b = match read_zip_entry(&mut z, &name) {
                Ok(b) => b,
                Err(e) => {
                    sink.skip(SkipReason::TruncatedArchive, &name, &e);
                    continue;
                }
            };
            let is_train = iz_name == "train2017.zip";
            let (fg, face, eye) = if is_train {
                let mut fgm = vec![0u8; MASK_W * MASK_H];
                for bb in &ci.fg_boxes {
                    fill_rect_mask(&mut fgm, bb[0], bb[1], bb[2], bb[3]);
                }
                let mut fam = vec![0u8; MASK_W * MASK_H];
                for bb in &ci.face_boxes {
                    fill_rect_mask(&mut fam, bb[0], bb[1], bb[2], bb[3]);
                }
                let mut eym = vec![0u8; MASK_W * MASK_H];
                for &[ex, ey] in &ci.eyes {
                    fill_rect_mask(&mut eym, ex - 0.01, ey - 0.01, ex + 0.01, ey + 0.01);
                }
                (
                    if ci.fg_boxes.is_empty() {
                        MaskPayload::None
                    } else {
                        MaskPayload::Ready(fgm)
                    },
                    MaskPayload::Ready(fam),
                    MaskPayload::Ready(eym),
                )
            } else {
                (MaskPayload::None, MaskPayload::None, MaskPayload::None)
            };
            sink.push(RawCandidate {
                image_id: format!("{}", ci.id),
                group_id: format!("coco_{}", ci.id),
                spdx,
                source_url: ci.flickr_url.clone(),
                landing_url: ci.coco_url.clone(),
                author: None,
                author_profile_url: None,
                flickr_photo_id: ci.flickr_url.as_deref().and_then(extract_flickr_photo_id),
                exif: ExifMeta::default(),
                image: ImagePayload::Srgb(b),
                depth: DepthPayload::None,
                fg,
                face,
                eye,
                dp_left: None,
                dp_right: None,
                dp_conf: None,
            })?;
        }
    }
    Ok(())
}

fn ingest_open_images_v7(raw_dir: &Path, sink: &mut DedupSink<'_>) -> DataResult<()> {
    let csv_path = raw_dir.join("train-images-boxable-with-rotation.csv");
    if !csv_path.is_file() {
        sink.skip(
            SkipReason::MissingRequiredMetadata,
            &sink.src.id,
            "missing train-images-boxable-with-rotation.csv for per-image CC-BY & author gate",
        );
        return Ok(());
    }
    let tars: Vec<PathBuf> = list_files_recursive(raw_dir)
        .into_iter()
        .filter(|p| p.to_string_lossy().ends_with(".tar.gz"))
        .collect();
    if tars.is_empty() {
        sink.skip(
            SkipReason::MissingRawArtifact,
            &sink.src.id,
            "no Open Images .tar.gz",
        );
        return Ok(());
    }
    // Determine which leading hex nibbles are present (train_0 -> '0', etc.) to save RAM.
    let mut prefixes: HashSet<u8> = HashSet::new();
    for tp in &tars {
        if let Some(ch) = tp
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.strip_prefix("train_"))
            .and_then(|s| s.bytes().next())
        {
            prefixes.insert(ch.to_ascii_lowercase());
        }
    }
    struct OiMeta {
        spdx: Option<SpdxLicense>,
        orig_url: String,
        landing_url: String,
        author_url: String,
        author: String,
        fg: Vec<[f32; 4]>,
        face: Vec<[f32; 4]>,
        eye: Vec<[f32; 4]>,
    }
    let mut meta_map: HashMap<String, OiMeta> = HashMap::new();
    let Ok(mut rdr) = csv::Reader::from_path(&csv_path) else {
        sink.skip(SkipReason::MissingRequiredMetadata, "oi_csv", "open failed");
        return Ok(());
    };
    let headers = match rdr.headers() {
        Ok(h) => h.clone(),
        Err(e) => {
            sink.skip(
                SkipReason::MissingRequiredMetadata,
                "oi_csv",
                &e.to_string(),
            );
            return Ok(());
        }
    };
    let col = |name: &str| headers.iter().position(|h| h == name);
    let (Some(c_id), Some(c_lic)) = (col("ImageID"), col("License")) else {
        sink.skip(
            SkipReason::MissingRequiredMetadata,
            "oi_csv",
            "missing ImageID/License cols",
        );
        return Ok(());
    };
    let c_orig = col("OriginalURL");
    let c_land = col("OriginalLandingURL");
    let c_aurl = col("AuthorProfileURL");
    let c_auth = col("Author");
    for rec in rdr.records().flatten() {
        let id = rec.get(c_id).unwrap_or("").trim();
        if id.is_empty() {
            continue;
        }
        if !prefixes.is_empty()
            && !id
                .bytes()
                .next()
                .is_some_and(|b| prefixes.contains(&b.to_ascii_lowercase()))
        {
            continue;
        }
        let lic = rec.get(c_lic).unwrap_or("");
        meta_map.insert(
            id.to_string(),
            OiMeta {
                spdx: SpdxLicense::from_open_images_url(lic),
                orig_url: c_orig.and_then(|i| rec.get(i)).unwrap_or("").to_string(),
                landing_url: c_land.and_then(|i| rec.get(i)).unwrap_or("").to_string(),
                author_url: c_aurl.and_then(|i| rec.get(i)).unwrap_or("").to_string(),
                author: c_auth.and_then(|i| rec.get(i)).unwrap_or("").to_string(),
                fg: Vec::new(),
                face: Vec::new(),
                eye: Vec::new(),
            },
        );
    }

    // Optional bbox annotations (Human face / Human head / Human eye / Person).
    let cls_path = raw_dir.join("oidv7-class-descriptions-boxable.csv");
    let bbox_path = raw_dir.join("oidv6-train-annotations-bbox.csv");
    let mut has_bbox_ann = false;
    if cls_path.is_file() && bbox_path.is_file() {
        let mut cls_kind: HashMap<String, u8> = HashMap::new();
        if let Ok(mut cr) = csv::ReaderBuilder::new()
            .has_headers(false)
            .from_path(&cls_path)
        {
            for r in cr.records().flatten() {
                let (Some(mid), Some(nm)) = (r.get(0), r.get(1)) else {
                    continue;
                };
                match nm.trim() {
                    "Human eye" => {
                        cls_kind.insert(mid.to_string(), 2);
                    }
                    "Human face" | "Human head" => {
                        cls_kind.insert(mid.to_string(), 1);
                    }
                    "Person" | "Man" | "Woman" | "Boy" | "Girl" | "Cat" | "Dog" | "Bird" => {
                        cls_kind.insert(mid.to_string(), 0);
                    }
                    _ => {}
                }
            }
        }
        if let Ok(mut br) = csv::Reader::from_path(&bbox_path) {
            has_bbox_ann = true;
            for r in br.records().flatten() {
                let Some(id) = r.get(0) else { continue };
                let Some(m) = meta_map.get_mut(id) else {
                    continue;
                };
                if m.spdx.is_none() {
                    continue;
                }
                let Some(&k) = r.get(2).and_then(|mid| cls_kind.get(mid)) else {
                    continue;
                };
                let (Ok(x0), Ok(x1), Ok(y0), Ok(y1)) = (
                    r.get(4).unwrap_or("").parse::<f32>(),
                    r.get(5).unwrap_or("").parse::<f32>(),
                    r.get(6).unwrap_or("").parse::<f32>(),
                    r.get(7).unwrap_or("").parse::<f32>(),
                ) else {
                    continue;
                };
                match k {
                    0 if m.fg.len() < 16 => m.fg.push([x0, y0, x1, y1]),
                    1 if m.face.len() < 16 => m.face.push([x0, y0, x1, y1]),
                    2 if m.eye.len() < 16 => m.eye.push([x0, y0, x1, y1]),
                    _ => {}
                }
            }
        }
    }
    eprintln!(
        "[dedup] {}: loaded {} OI metadata rows (bbox={has_bbox_ann})",
        sink.src.id,
        meta_map.len()
    );

    let stride = sink.src.frame_stride.max(1);
    let mut seen_n = 0usize;
    for tp in tars {
        if sink.at_limit() {
            break;
        }
        let Ok(f) = File::open(&tp) else { continue };
        let mut arch = tar::Archive::new(GzDecoder::new(BufReader::with_capacity(1 << 21, f)));
        let Ok(entries) = arch.entries() else {
            sink.skip(SkipReason::CorruptArchive, &tp.display().to_string(), "tar");
            continue;
        };
        for er in entries {
            if sink.at_limit() {
                break;
            }
            let mut e = match er {
                Ok(e) => e,
                Err(err) => {
                    sink.skip(
                        SkipReason::TruncatedArchive,
                        &tp.display().to_string(),
                        &err.to_string(),
                    );
                    break;
                }
            };
            let Ok(p) = e.path() else { continue };
            let ps = p.to_string_lossy().to_string();
            if !ps.to_ascii_lowercase().ends_with(".jpg") {
                continue;
            }
            let keep = seen_n.is_multiple_of(stride);
            seen_n += 1;
            if !keep {
                continue;
            }
            let file = ps.rsplit('/').next().unwrap_or(&ps);
            let id = file.rsplit_once('.').map_or(file, |(s, _)| s);
            let Some(m) = meta_map.get(id) else {
                sink.skip(
                    SkipReason::RejectedItemLicense,
                    id,
                    "not in boxable license CSV",
                );
                continue;
            };
            let Some(spdx) = m.spdx else {
                sink.skip(
                    SkipReason::RejectedItemLicense,
                    id,
                    "non-permissive OI license",
                );
                continue;
            };
            let Ok(b) = read_limited(&mut e) else {
                sink.skip(SkipReason::TruncatedArchive, id, "read failed");
                continue;
            };
            let mk = |boxes: &[[f32; 4]]| -> MaskPayload {
                if boxes.is_empty() {
                    return MaskPayload::None;
                }
                let mut mask = vec![0u8; MASK_W * MASK_H];
                for bb in boxes {
                    fill_rect_mask(
                        &mut mask,
                        f64::from(bb[0]),
                        f64::from(bb[1]),
                        f64::from(bb[2]),
                        f64::from(bb[3]),
                    );
                }
                MaskPayload::Ready(mask)
            };
            let group_id = if !m.author_url.is_empty() {
                m.author_url.clone()
            } else if !m.author.is_empty() {
                m.author.clone()
            } else {
                id.to_string()
            };
            sink.push(RawCandidate {
                image_id: id.to_string(),
                group_id,
                spdx,
                source_url: (!m.orig_url.is_empty()).then(|| m.orig_url.clone()),
                landing_url: (!m.landing_url.is_empty()).then(|| m.landing_url.clone()),
                author: (!m.author.is_empty()).then(|| m.author.clone()),
                author_profile_url: (!m.author_url.is_empty()).then(|| m.author_url.clone()),
                flickr_photo_id: None,
                exif: ExifMeta::default(),
                image: ImagePayload::Srgb(b),
                depth: DepthPayload::None,
                fg: mk(&m.fg),
                face: mk(&m.face),
                eye: mk(&m.eye),
                dp_left: None,
                dp_right: None,
                dp_conf: None,
            })?;
        }
    }
    Ok(())
}

fn ingest_dpdd_local(raw_dir: &Path, sink: &mut DedupSink<'_>) -> DataResult<()> {
    let files = list_files_recursive(raw_dir);
    let mut found = 0usize;
    for fp in files {
        if sink.at_limit() {
            break;
        }
        let s = fp.to_string_lossy().to_string();
        if !(s.contains("_c/source/") && s.to_ascii_lowercase().ends_with(".png")) {
            continue;
        }
        found += 1;
        let lp = PathBuf::from(s.replace("_c/source/", "_l/source/"));
        let rp = PathBuf::from(s.replace("_c/source/", "_r/source/"));
        let stem = fp
            .file_stem()
            .and_then(|n| n.to_str())
            .unwrap_or("dp")
            .to_string();
        let (Ok(cb), Ok(lb), Ok(rb)) = (fs::read(&fp), fs::read(&lp), fs::read(&rp)) else {
            sink.skip(SkipReason::UnpairedDualPixel, &stem, "missing DPDD L/R");
            continue;
        };
        let (Ok(dl), Ok(dr)) = (
            decode_gray_u16(&lb, DP_W, DP_H),
            decode_gray_u16(&rb, DP_W, DP_H),
        ) else {
            sink.skip(SkipReason::CorruptImage, &stem, "DPDD L/R decode failed");
            continue;
        };
        sink.push(RawCandidate {
            image_id: stem.clone(),
            group_id: stem,
            spdx: sink.src.spdx,
            source_url: None,
            landing_url: None,
            author: None,
            author_profile_url: None,
            flickr_photo_id: None,
            exif: ExifMeta::default(),
            image: ImagePayload::Srgb(cb),
            depth: DepthPayload::None,
            fg: MaskPayload::None,
            face: MaskPayload::None,
            eye: MaskPayload::None,
            dp_left: Some(dl),
            dp_right: Some(dr),
            dp_conf: None,
        })?;
    }
    if found == 0 {
        sink.skip(
            SkipReason::MissingRawArtifact,
            &sink.src.id,
            "no DPDD _c/source/*.png",
        );
    }
    Ok(())
}

#[derive(Debug, Default, Deserialize)]
struct LocalSidecarMeta {
    spdx: Option<String>,
    author: Option<String>,
    source_url: Option<String>,
    scene_id: Option<String>,
    exif: Option<ExifMeta>,
}

fn classify_image_payload(src: &SourceSpec, ext: &str, bytes: Vec<u8>) -> Option<ImagePayload> {
    match ext {
        "png" | "jpg" | "jpeg" => Some(ImagePayload::Srgb(bytes)),
        "hdr" | "exr" => Some(ImagePayload::HdrOrExr(bytes)),
        "pfm" => Some(ImagePayload::Pfm(bytes)),
        "dng" | "tif" | "tiff" => Some(ImagePayload::DngOrTiff {
            bytes,
            ext: ext.to_string(),
        }),
        "pgm" => Some(ImagePayload::BayerPgm {
            bytes,
            pattern: BayerPattern::parse(src.bayer_pattern.as_deref()),
            black: src.black_level.unwrap_or(0.0),
            white: src.white_level.unwrap_or(65_535.0),
        }),
        "arw" | "raf" | "cr2" => Some(ImagePayload::ProprietaryRaw {
            bytes,
            ext: ext.to_string(),
        }),
        _ => None,
    }
}

fn ingest_local_generic(raw_dir: &Path, sink: &mut DedupSink<'_>) -> DataResult<()> {
    let files = list_files_recursive(raw_dir);
    let scale_m = sink.src.depth_scale_m.unwrap_or(0.001);
    let mut any_seen = false;
    for fp in files {
        if sink.at_limit() {
            break;
        }
        let fname = fp.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let flc = fname.to_ascii_lowercase();
        if flc.contains(".depth.")
            || flc.ends_with(".fg.png")
            || flc.ends_with(".face.png")
            || flc.ends_with(".eye.png")
            || flc.ends_with(".meta.json")
        {
            continue;
        }
        // Also support embedded .zip / .tar.gz archives (fault-tolerant on truncation).
        if flc.ends_with(".zip") {
            any_seen = true;
            let mut z = match open_zip(&fp) {
                Ok(z) => z,
                Err(e) => {
                    sink.skip(SkipReason::CorruptArchive, fname, &e);
                    continue;
                }
            };
            let mut names: Vec<String> = zip_names(&z);
            names.sort();
            for n in names {
                let ext = n.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
                if !matches!(
                    ext.as_str(),
                    "png" | "jpg" | "jpeg" | "hdr" | "pfm" | "dng" | "pgm"
                ) {
                    continue;
                }
                let b = match read_zip_entry(&mut z, &n) {
                    Ok(b) => b,
                    Err(e) => {
                        sink.skip(SkipReason::TruncatedArchive, &n, &e);
                        continue;
                    }
                };
                if let Some(image) = classify_image_payload(sink.src, &ext, b) {
                    let grp = n.rsplit_once('/').map_or(fname, |(d, _)| d).to_string();
                    sink.push(RawCandidate {
                        image_id: format!("{fname}/{n}"),
                        group_id: grp,
                        spdx: sink.src.spdx,
                        source_url: None,
                        landing_url: None,
                        author: None,
                        author_profile_url: None,
                        flickr_photo_id: None,
                        exif: ExifMeta::default(),
                        image,
                        depth: DepthPayload::None,
                        fg: MaskPayload::None,
                        face: MaskPayload::None,
                        eye: MaskPayload::None,
                        dp_left: None,
                        dp_right: None,
                        dp_conf: None,
                    })?;
                }
            }
            continue;
        }
        if flc.ends_with(".tar.gz") || flc.ends_with(".tgz") {
            any_seen = true;
            let Ok(f) = File::open(&fp) else { continue };
            let mut arch = tar::Archive::new(GzDecoder::new(BufReader::new(f)));
            let Ok(entries) = arch.entries() else {
                sink.skip(SkipReason::CorruptArchive, fname, "tar header");
                continue;
            };
            for er in entries {
                let mut e = match er {
                    Ok(e) => e,
                    Err(err) => {
                        sink.skip(SkipReason::TruncatedArchive, fname, &err.to_string());
                        break;
                    }
                };
                let Ok(p) = e.path() else { continue };
                let n = p.to_string_lossy().to_string();
                let ext = n.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
                if !matches!(
                    ext.as_str(),
                    "png" | "jpg" | "jpeg" | "hdr" | "pfm" | "dng" | "pgm"
                ) {
                    continue;
                }
                let b = match read_limited(&mut e) {
                    Ok(b) => b,
                    Err(err) => {
                        sink.skip(SkipReason::TruncatedArchive, &n, &err.to_string());
                        break;
                    }
                };
                if let Some(image) = classify_image_payload(sink.src, &ext, b) {
                    sink.push(RawCandidate {
                        image_id: format!("{fname}/{n}"),
                        group_id: fname.to_string(),
                        spdx: sink.src.spdx,
                        source_url: None,
                        landing_url: None,
                        author: None,
                        author_profile_url: None,
                        flickr_photo_id: None,
                        exif: ExifMeta::default(),
                        image,
                        depth: DepthPayload::None,
                        fg: MaskPayload::None,
                        face: MaskPayload::None,
                        eye: MaskPayload::None,
                        dp_left: None,
                        dp_right: None,
                        dp_conf: None,
                    })?;
                }
            }
            continue;
        }

        let ext = fp
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_else(String::new);
        let Ok(bytes) = fs::read(&fp) else { continue };
        let Some(image) = classify_image_payload(sink.src, &ext, bytes) else {
            continue;
        };
        any_seen = true;
        let parent = fp.parent().unwrap_or(raw_dir);
        let stem = fp.file_stem().and_then(|s| s.to_str()).unwrap_or(fname);
        let sidecar: LocalSidecarMeta = fs::read(parent.join(format!("{stem}.meta.json")))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_else(LocalSidecarMeta::default);
        let spdx = if let Some(ref s) = sidecar.spdx {
            match SpdxLicense::parse_strict(stem, s) {
                Ok(l) => l,
                Err(_) if sink.src.per_item_license_filter => {
                    sink.skip(SkipReason::RejectedItemLicense, stem, s);
                    continue;
                }
                Err(e) => return Err(e),
            }
        } else {
            sink.src.spdx
        };
        let depth = if let Ok(b) = fs::read(parent.join(format!("{stem}.depth.f32"))) {
            DepthPayload::F32Le(b)
        } else if let Ok(b) = fs::read(parent.join(format!("{stem}.depth.pfm"))) {
            DepthPayload::Pfm(b)
        } else if let Ok(b) = fs::read(parent.join(format!("{stem}.depth.exr"))) {
            DepthPayload::Exr(b)
        } else if let Ok(b) = fs::read(parent.join(format!("{stem}.depth.png"))) {
            DepthPayload::PngU16 { bytes: b, scale_m }
        } else {
            DepthPayload::None
        };
        let read_m = |suf: &str| {
            fs::read(parent.join(format!("{stem}.{suf}.png")))
                .map_or(MaskPayload::None, MaskPayload::Png)
        };
        let rel = fp
            .strip_prefix(raw_dir)
            .unwrap_or(&fp)
            .to_string_lossy()
            .to_string();
        let group_id = sidecar.scene_id.unwrap_or_else(|| match sink.src.grouping {
            GroupingRule::ImageId => stem.to_string(),
            GroupingRule::AuthorId => sidecar.author.clone().unwrap_or_else(|| stem.to_string()),
            _ => parent
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(stem)
                .to_string(),
        });
        let flickr_photo_id = sidecar
            .source_url
            .as_deref()
            .and_then(extract_flickr_photo_id);
        sink.push(RawCandidate {
            image_id: rel,
            group_id,
            spdx,
            source_url: sidecar.source_url,
            landing_url: None,
            author: sidecar.author,
            author_profile_url: None,
            flickr_photo_id,
            exif: sidecar.exif.unwrap_or(ExifMeta {
                iso: None,
                exposure_s: None,
                f_number: None,
                focal_length_mm: None,
            }),
            image,
            depth,
            fg: read_m("fg"),
            face: read_m("face"),
            eye: read_m("eye"),
            dp_left: None,
            dp_right: None,
            dp_conf: None,
        })?;
    }
    if !any_seen {
        sink.skip(
            SkipReason::MissingRawArtifact,
            &sink.src.id,
            "no image/archive files found",
        );
    }
    Ok(())
}

/// Runs the `dedup` stage over selected sources, resuming cleanly across
/// already-completed sources and recovering stale `.part` bundles.
pub fn run_dedup(
    registry: &SourceRegistry,
    registry_path: &Path,
    opts: &DedupOptions,
    report: &mut PipelineReport,
) -> DataResult<u64> {
    let t0 = Instant::now();
    let fence = LeakageFence::load(&opts.fence_path, &opts.manifest_path)?;
    report.fence_manifest_sha256 = Some(fence.manifest_sha256.clone());
    report.fence_entry_count = Some(fence.entry_count);

    let canon_dir = opts.work_dir.join("canonical");
    let done_dir = canon_dir.join(".done");
    let tmp_dir = opts.work_dir.join(".tmp_raw");
    fs::create_dir_all(&done_dir).map_err(|e| DataError::io(&done_dir, e))?;
    fs::create_dir_all(&tmp_dir).map_err(|e| DataError::io(&tmp_dir, e))?;

    let recovered = remove_stale_parts(&canon_dir);
    if recovered > 0 {
        report.record_global_skip(SkipReason::RecoveredPartialShard, recovered);
    }

    // Load previously indexed SHA-256s & Flickr photo IDs for idempotent resume
    // and cross-source dedup (even when re-encoded across COCO / Open Images).
    let idx_path = opts.work_dir.join("dedup_index.jsonl");
    let mut seen_sha: HashSet<String> = HashSet::new();
    let mut seen_flickr: HashSet<String> = HashSet::new();
    let mut existing_by_src: HashMap<String, usize> = HashMap::new();
    if idx_path.is_file() {
        let f = File::open(&idx_path).map_err(|e| DataError::io(&idx_path, e))?;
        for line in BufReader::with_capacity(1 << 20, f)
            .lines()
            .map_while(Result::ok)
        {
            if let Ok(row) = serde_json::from_str::<IndexEntry>(&line) {
                seen_sha.insert(row.raw_sha256);
                if let Some(fid) = row.flickr_photo_id.filter(|s| !s.is_empty()) {
                    seen_flickr.insert(fid);
                }
                *existing_by_src.entry(row.source_id).or_insert(0) += 1;
            }
        }
    }
    let mut total_indexed: u64 = existing_by_src.values().map(|&v| v as u64).sum();
    let mut excluded_hashes: HashSet<(String, String)> = HashSet::new();
    for ext_path in &opts.exclude_indexes {
        let f = File::open(ext_path).map_err(|e| DataError::io(ext_path, e))?;
        for (ln_no, line) in BufReader::with_capacity(1 << 20, f).lines().enumerate() {
            let line = line.map_err(|e| DataError::io(ext_path, e))?;
            if line.trim().is_empty() {
                continue;
            }
            let row: IndexEntry = serde_json::from_str(&line)
                .map_err(|e| DataError::json(format!("{}:{}", ext_path.display(), ln_no + 1), e))?;
            seen_sha.insert(row.raw_sha256);
            if let Some(fid) = row.flickr_photo_id.filter(|s| !s.is_empty()) {
                seen_flickr.insert(fid);
            }
            if !row.dhash64.is_empty() && !row.phash64.is_empty() {
                excluded_hashes.insert((row.dhash64, row.phash64));
            }
        }
    }
    let idx_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&idx_path)
        .map_err(|e| DataError::io(&idx_path, e))?;
    let mut idx_writer = BufWriter::with_capacity(1 << 20, idx_file);

    let selected = registry.select(&opts.sources_filter, registry_path)?;
    let explicit = !opts.sources_filter.is_empty();

    for src in selected {
        report.ensure_source(src);
        if !src.enabled && !explicit {
            continue;
        }
        if fence.is_forbidden_dataset(&src.id) {
            report.record_source_skip(src, SkipReason::LeakageForbiddenDataset, 1);
            continue;
        }
        let done_marker = done_dir.join(format!("{}.done", src.id));
        if done_marker.is_file() {
            continue;
        }
        let raw_dir = resolve_source_raw_dir(&opts.work_dir, src, &opts.local_dirs);
        if !raw_dir.is_dir() {
            let reason = if src.local_only || opts.local_dirs.contains_key(&src.id) {
                SkipReason::MissingLocalDir
            } else {
                SkipReason::MissingRawArtifact
            };
            report.record_source_skip(src, reason, 1);
            continue;
        }

        // Next unused bundle index for this source.
        let pfx = format!("{}_", src.id);
        let mut next_bundle = 0usize;
        if let Ok(rd) = fs::read_dir(&canon_dir) {
            for e in rd.flatten() {
                if let Some(n) = e.file_name().to_str() {
                    if let Some(num) = n
                        .strip_prefix(&pfx)
                        .and_then(|s| s.strip_suffix(".afdc"))
                        .and_then(|s| s.parse::<usize>().ok())
                    {
                        next_bundle = next_bundle.max(num + 1);
                    }
                }
            }
        }
        let max_frames = opts
            .max_frames_override
            .or(src.max_frames)
            .unwrap_or(usize::MAX);
        let already = existing_by_src.get(&src.id).copied().unwrap_or(0);
        let mut sink = DedupSink {
            src,
            fence: &fence,
            opts,
            canon_dir: &canon_dir,
            tmp_dir: &tmp_dir,
            seen_sha: &mut seen_sha,
            seen_flickr: &mut seen_flickr,
            excluded_hashes: &excluded_hashes,
            idx_writer: &mut idx_writer,
            report,
            pending: Vec::with_capacity(BATCH_SIZE),
            pending_bytes: 0,
            buf_recs: Vec::new(),
            buf_idx: Vec::new(),
            next_bundle,
            accepted_here: already,
            max_frames,
            disk_stopped: false,
        };
        match src.adapter {
            SourceAdapter::TartanAirV2 => ingest_tartanair_v2(&raw_dir, &mut sink)?,
            SourceAdapter::BopRgbd => ingest_bop_rgbd(&raw_dir, &mut sink)?,
            SourceAdapter::TumRgbd => ingest_tum_rgbd(&raw_dir, &mut sink)?,
            SourceAdapter::ClearGrasp => ingest_cleargrasp(&raw_dir, &mut sink)?,
            SourceAdapter::CubePlusPlus => ingest_cube_plus_plus(&raw_dir, &mut sink)?,
            SourceAdapter::DngZip => ingest_raw_zips(&raw_dir, false, &mut sink)?,
            SourceAdapter::SidRaw => ingest_raw_zips(&raw_dir, true, &mut sink)?,
            SourceAdapter::PolyHavenHdri => ingest_polyhaven(&raw_dir, &mut sink)?,
            SourceAdapter::RawRainBayer => ingest_raw_rain(&raw_dir, &mut sink)?,
            SourceAdapter::GoogleDpmvd => ingest_google_dpmvd(&raw_dir, &mut sink)?,
            SourceAdapter::Coco2017 => ingest_coco2017(&raw_dir, &mut sink)?,
            SourceAdapter::OpenImagesV7 => ingest_open_images_v7(&raw_dir, &mut sink)?,
            SourceAdapter::DpddLocal => ingest_dpdd_local(&raw_dir, &mut sink)?,
            SourceAdapter::LocalGeneric => ingest_local_generic(&raw_dir, &mut sink)?,
        }
        sink.finish()?;
        let accepted_src = sink.accepted_here;
        let stopped = sink.disk_stopped;
        drop(sink);
        total_indexed += accepted_src.saturating_sub(already) as u64;

        eprintln!("[dedup] done {}: {} accepted", src.id, accepted_src);
        if accepted_src > 0 && !stopped {
            write_atomic(&done_marker, format!("{accepted_src}\n").as_bytes())?;
            // Only purge staged downloads inside work_dir/raw (NEVER a user's --local-dir!).
            if opts.purge_raw && !opts.local_dirs.contains_key(&src.id) {
                let sz = dir_size_bytes(&raw_dir);
                if fs::remove_dir_all(&raw_dir).is_ok() {
                    report.ensure_source(src).bytes_purged += sz;
                    report.bytes_purged_total += sz;
                }
            }
        }
    }

    let _ = fs::remove_dir_all(&tmp_dir);
    report.disk_stats = query_disk_stats(&opts.work_dir).ok();
    report.recompute_totals();
    report.mark_stage("dedup", t0.elapsed().as_secs_f64());
    report.save(&opts.work_dir.join("pipeline_report.json"))?;

    if opts.strict {
        let faults = report.strict_fault_count();
        if faults > 0 {
            return Err(DataError::StrictFailure {
                stage: "dedup",
                skipped: faults,
            });
        }
    }
    if total_indexed == 0 && !opts.allow_empty {
        return Err(DataError::EmptyOutput { stage: "dedup" });
    }
    Ok(total_indexed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn append_tar_bytes(builder: &mut tar::Builder<Vec<u8>>, path: &str, data: &[u8]) {
        let mut hdr = tar::Header::new_gnu();
        hdr.set_size(data.len() as u64);
        hdr.set_mode(0o644);
        hdr.set_cksum();
        builder.append_data(&mut hdr, path, data).unwrap();
    }

    #[test]
    fn bounded_blob_store_enforces_entry_byte_and_spill_caps_and_cleans_up() {
        let td = tempfile::tempdir().unwrap();
        let budget = TarPairBudget {
            max_mem_entries: 2,
            max_mem_bytes: 1024,
            max_pending_slots: 16,
            max_spill_bytes: 4096,
        };
        let spill_path;
        {
            let mut store = BoundedBlobStore::new(td.path(), budget);
            let h0 = store.put(vec![0x11; 600]).unwrap().unwrap();
            let h1 = store.put(vec![0x22; 600]).unwrap().unwrap(); // forces h0 spill (byte cap)
            let h2 = store.put(vec![0x33; 100]).unwrap().unwrap(); // 2 in RAM: h1+h2 = 700B
            let h3 = store.put(vec![0x44; 100]).unwrap().unwrap(); // forces h1 spill (entry cap)
            let h_big = store.put(vec![0x55; 1500]).unwrap().unwrap(); // > max_mem_bytes -> direct spill
            let u16_src: Vec<u16> = (0u16..64).map(|i| i * 1009).collect();
            let mut h_u16 = None;
            store.replace_u16(&mut h_u16, &u16_src).unwrap();
            // Over-spill single blob rejected cleanly without exceeding budget.
            assert!(store.put(vec![0x99; 4096]).unwrap().is_none());
            assert_eq!(store.stats.rejected_over_spill, 1);
            assert!(store.stats.peak_mem_entries <= 2);
            assert!(store.stats.peak_mem_bytes <= 1024);
            assert!(store.stats.spilled_bytes <= 4096);
            assert!(store.stats.spilled_blobs >= 3);
            spill_path = store.spill_path.clone().expect("spill file created");
            assert!(spill_path.exists());

            // Non-consuming read + consuming take preserve exact bytes.
            assert_eq!(store.read(h0).unwrap().unwrap(), vec![0x11; 600]);
            assert_eq!(store.take(h0).unwrap().unwrap(), vec![0x11; 600]);
            assert!(store.take(h0).unwrap().is_none());
            assert_eq!(store.take(h1).unwrap().unwrap(), vec![0x22; 600]);
            assert_eq!(store.take(h2).unwrap().unwrap(), vec![0x33; 100]);
            assert_eq!(store.take(h3).unwrap().unwrap(), vec![0x44; 100]);
            assert_eq!(store.take(h_big).unwrap().unwrap(), vec![0x55; 1500]);
            assert_eq!(store.take_u16_opt(h_u16).unwrap().unwrap(), u16_src);
            assert_eq!(store.mem_bytes, 0);
            assert!(store.mem.is_empty());
            assert!(store.spilled.is_empty());
        }
        assert!(!spill_path.exists(), "spill file must be removed on Drop");
    }

    #[test]
    fn out_of_order_cleargrasp_tar_pairs_losslessly_within_budget_and_evicts_fifo() {
        let mut tb = tar::Builder::new(Vec::new());
        let n = 12usize;
        // Directory-grouped worst case: all RGBs first, then all depths reversed, then all masks.
        for i in 0..n {
            append_tar_bytes(
                &mut tb,
                &format!("cg/val/scene_a/rgb-imgs/{i:06}-rgb.jpg"),
                &vec![(i + 1) as u8; 512],
            );
        }
        for i in (0..n).rev() {
            append_tar_bytes(
                &mut tb,
                &format!("cg/val/scene_a/depth-imgs/{i:06}-depth-rectified.exr"),
                &vec![(i + 50) as u8; 512],
            );
        }
        for i in 0..n {
            append_tar_bytes(
                &mut tb,
                &format!("cg/val/scene_a/masks/{i:06}-segmentation-mask.png"),
                &vec![(i + 100) as u8; 256],
            );
        }
        let tar_bytes = tb.into_inner().unwrap();

        let td = tempfile::tempdir().unwrap();
        let budget = TarPairBudget {
            max_mem_entries: 3,
            max_mem_bytes: 1024,
            max_pending_slots: 32,
            max_spill_bytes: 1 << 20,
        };
        let mut got: BTreeMap<String, ClearGraspItem> = BTreeMap::new();
        let (stats, trunc) =
            stream_cleargrasp_tar(Cursor::new(&tar_bytes), 1, td.path(), budget, |item| {
                got.insert(item.key.clone(), item);
                Ok(true)
            })
            .unwrap()
            .unwrap();
        assert!(trunc.is_none());
        assert!(stats.peak_mem_entries <= 3);
        assert!(stats.peak_mem_bytes <= 1024);
        assert!(stats.spilled_blobs >= 10);
        assert_eq!(stats.evicted_slots, 0);
        assert_eq!(got.len(), n);
        for i in 0..n {
            let k = format!("val/scene_a/{i:06}");
            let it = &got[&k];
            assert_eq!(it.rgb, vec![(i + 1) as u8; 512]);
            assert_eq!(
                it.dep.as_deref(),
                Some(vec![(i + 50) as u8; 512].as_slice())
            );
            assert_eq!(
                it.mask.as_deref(),
                Some(vec![(i + 100) as u8; 256].as_slice())
            );
        }
        assert_eq!(fs::read_dir(td.path()).unwrap().count(), 0);

        // Tight slot cap: deterministically evicts oldest FIFO keys (0..8) before depths arrive.
        let tight = TarPairBudget {
            max_mem_entries: 2,
            max_mem_bytes: 1024,
            max_pending_slots: 4,
            max_spill_bytes: 1 << 20,
        };
        let mut order = Vec::new();
        let (tstats, ttrunc) =
            stream_cleargrasp_tar(Cursor::new(&tar_bytes), 1, td.path(), tight, |item| {
                order.push((item.key, item.dep.is_some()));
                Ok(true)
            })
            .unwrap()
            .unwrap();
        assert!(ttrunc.is_none());
        assert!(tstats.peak_mem_entries <= 2);
        assert!(tstats.peak_mem_bytes <= 1024);
        assert!(tstats.evicted_slots >= 8);
        let first_eight: Vec<String> = order.iter().take(8).map(|(k, _)| k.clone()).collect();
        let expected: Vec<String> = (0..8).map(|i| format!("val/scene_a/{i:06}")).collect();
        assert_eq!(first_eight, expected);
        assert!(order.iter().take(8).all(|(_, has_dep)| !has_dep));
        // Last 4 RGBs (8..12) stayed in the 4-slot window and matched their reversed depths!
        assert!(order.iter().skip(8).all(|(_, has_dep)| *has_dep));
        assert_eq!(fs::read_dir(td.path()).unwrap().count(), 0);
    }
}
