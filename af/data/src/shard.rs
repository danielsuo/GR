//! Zero-copy `mmap`-able `AFDSHD01` (`.afds`) sensor shard format and
//! `corpus_manifest.json` schema with strict structural `obs` / `gt` / `meta`
//! separation.
//!
//! Binary layout:
//! - `[0..8]`: magic `b"AFDSHD01"`
//! - `[8..16]`: `header_json_len` (`u64` LE)
//! - `[16..16+L]`: UTF-8 JSON [`ShardHeader`]
//! - `[16+L..data_offset]`: zero padding to a 64-byte boundary
//! - `[data_offset..]`: contiguous 64-byte-aligned little-endian tensor blobs

use crate::camera::{CameraProfile, CfaPattern};
use crate::disk::{part_path, sha256_file};
use crate::error::{DataError, DataResult};
use crate::types::{CorpusSplit, ShardKind, ValidMask};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const SHARD_MAGIC: &[u8; 8] = b"AFDSHD01";
pub const SHARD_SCHEMA: &str = "af_data_shard_v1";
pub const SHARD_MAGIC_V2: &[u8; 8] = b"AFDSHD02";
pub const SHARD_SCHEMA_V2: &str = "af_data_shard_v2";
pub const MANIFEST_SCHEMA: &str = "af_data_corpus_manifest_v1";
pub const SHARD_ALIGN: u64 = 64;

/// On-disk `.afds` binary shard format version.
///
/// `V2` (`AFDSHD02`) is a strict, RNG-isolated superset of `V1` (`AFDSHD01`):
/// every `V1` tensor keeps its exact name, dtype, shape, and values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ShardVersion {
    #[default]
    V1,
    V2,
}

impl ShardVersion {
    pub const fn magic(self) -> &'static [u8; 8] {
        match self {
            Self::V1 => SHARD_MAGIC,
            Self::V2 => SHARD_MAGIC_V2,
        }
    }

    pub const fn schema(self) -> &'static str {
        match self {
            Self::V1 => SHARD_SCHEMA,
            Self::V2 => SHARD_SCHEMA_V2,
        }
    }

    pub const fn from_magic(magic: &[u8; 8]) -> Option<Self> {
        if matches!(magic, b"AFDSHD01") {
            Some(Self::V1)
        } else if matches!(magic, b"AFDSHD02") {
            Some(Self::V2)
        } else {
            None
        }
    }

    pub fn valid_mask_legend(self) -> BTreeMap<String, u32> {
        match self {
            Self::V1 => ValidMask::legend(),
            Self::V2 => ValidMask::legend_v2(),
        }
    }
}

/// Phase-sensor `obs` tensor names forbidden on CDAF-only camera shards.
pub const PHASE_OBS_TENSORS: &[&str] = &[
    "left_sum",
    "right_sum",
    "left_clip",
    "right_clip",
    "zaf_taps49",
    "zaf_taps49_seq",
    "zones",
    "zones_seq",
    "strip_meta",
    "left_stack",
    "right_stack",
    "stack_frame_meta",
    "stack_summary",
    "pair_left_sum",
    "pair_right_sum",
    "pair_left_clip",
    "pair_right_clip",
    "pair_strip_meta",
    "pair_zones",
    "pair_meta",
    "phase_left_last",
    "phase_right_last",
    "phase_left_clip_last",
    "phase_right_clip_last",
    "phase_strip_meta_last",
    "phase_step_idx_last",
];

/// Substrings strictly forbidden inside any `obs` tensor name or `obs.*`
/// feature column name (defense-in-depth against oracle leakage).
pub const FORBIDDEN_OBS_TOKENS: &[&str] = &[
    "true_opt",
    "optical_pulse",
    "subject_depth",
    "subject_rel",
    "subj_p",
    "z_subj",
    "bg_rel",
    "phase_gain",
    "cal_offset",
    "backlash",
    "read_noise_scale",
    "tol_",
    "fg_tiles",
    "fg_mask",
    "row_fg",
    "tile_defocus",
    "actual_dp",
    "true_dp",
    "true_p1",
    "pair_opt",
    "face_mask",
    "eye_mask",
    "occlusion_mask",
    "regime",
    "is_bimodal",
    "oracle",
    "target",
    "gt_",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DType {
    U8,
    U16,
    U32,
    U64,
    I32,
    F16,
    F32,
}

impl DType {
    pub const fn byte_width(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U16 | Self::F16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 => 8,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorDesc {
    pub dtype: DType,
    pub shape: Vec<usize>,
    /// Byte offset relative to `ShardHeader::data_offset` (64-byte aligned).
    pub offset: u64,
    pub nbytes: u64,
}

impl TensorDesc {
    pub fn expected_nbytes(&self) -> Option<u64> {
        let mut elems = 1u64;
        for &d in &self.shape {
            elems = elems.checked_mul(d as u64)?;
        }
        elems.checked_mul(self.dtype.byte_width() as u64)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardHeader {
    pub schema: String,
    pub shard_id: String,
    pub kind: ShardKind,
    pub split: CorpusSplit,
    pub camera_id: String,
    pub lens_id: String,
    pub cfa_pattern: CfaPattern,
    pub has_ibis: bool,
    pub has_ois: bool,
    pub has_phase_sensor: bool,
    pub camera_profile: CameraProfile,
    pub seed: u64,
    pub num_samples: usize,
    /// Absolute file offset where the tensor payload begins (64-byte aligned).
    pub data_offset: u64,
    pub valid_mask_legend: BTreeMap<String, u32>,
    pub valid_mask_or: u32,
    pub valid_mask_and: u32,
    pub source_counts: BTreeMap<String, u64>,
    pub spdx_counts: BTreeMap<String, u64>,
    pub obs_tensors: BTreeMap<String, TensorDesc>,
    pub gt_tensors: BTreeMap<String, TensorDesc>,
    pub meta_tensors: BTreeMap<String, TensorDesc>,
    pub feature_names: BTreeMap<String, Vec<String>>,
}

/// Checks that no `obs` tensor or `obs.*` feature column contains an oracle token.
pub fn audit_obs_no_oracle(hdr: &ShardHeader) -> Result<(), String> {
    for name in hdr.obs_tensors.keys() {
        let lc = name.to_ascii_lowercase();
        if lc == "tol" || lc == "gt" || lc == "depth_m" || lc == "rel_pulse" || lc == "coc_um" {
            return Err(format!("forbidden oracle obs tensor `{name}`"));
        }
        for tok in FORBIDDEN_OBS_TOKENS {
            if lc.contains(tok) {
                return Err(format!(
                    "obs tensor `{name}` contains forbidden token `{tok}`"
                ));
            }
        }
    }
    for (group, cols) in &hdr.feature_names {
        if !group.starts_with("obs.") {
            continue;
        }
        for col in cols {
            let lc = col.to_ascii_lowercase();
            if lc == "tol" || lc == "defocus_pulses" || lc == "defocus_um" || lc == "coc_um" {
                return Err(format!("forbidden oracle column `{group}:{col}`"));
            }
            for tok in FORBIDDEN_OBS_TOKENS {
                if lc.contains(tok) {
                    return Err(format!(
                        "obs column `{group}:{col}` contains forbidden token `{tok}`"
                    ));
                }
            }
        }
    }
    if !hdr.has_phase_sensor {
        for name in hdr.obs_tensors.keys() {
            if PHASE_OBS_TENSORS.contains(&name.as_str()) {
                return Err(format!(
                    "CDAF-only camera `{}` shard unexpectedly carries phase tensor `{name}`",
                    hdr.camera_id
                ));
            }
        }
        let phase_bits =
            ValidMask::PHASE_STRIPS | ValidMask::PHASE_STACK | ValidMask::PHASE_PAIR_2STEP;
        if (hdr.valid_mask_or & phase_bits) != 0 {
            return Err(format!(
                "CDAF-only camera `{}` has phase bit(s) (0x{:x}) set in valid_mask_or",
                hdr.camera_id,
                hdr.valid_mask_or & phase_bits
            ));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorGroup {
    Obs,
    Gt,
    Meta,
}

pub struct RawTensor {
    pub group: TensorGroup,
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

impl RawTensor {
    pub fn u8(group: TensorGroup, name: &str, shape: Vec<usize>, data: Vec<u8>) -> Self {
        Self {
            group,
            name: name.to_string(),
            dtype: DType::U8,
            shape,
            bytes: data,
        }
    }

    pub fn u16(group: TensorGroup, name: &str, shape: Vec<usize>, data: &[u16]) -> Self {
        let mut bytes = Vec::with_capacity(data.len() * 2);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            group,
            name: name.to_string(),
            dtype: DType::U16,
            shape,
            bytes,
        }
    }

    pub fn f16_bits(group: TensorGroup, name: &str, shape: Vec<usize>, data: &[u16]) -> Self {
        let mut bytes = Vec::with_capacity(data.len() * 2);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            group,
            name: name.to_string(),
            dtype: DType::F16,
            shape,
            bytes,
        }
    }

    pub fn u32(group: TensorGroup, name: &str, shape: Vec<usize>, data: &[u32]) -> Self {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            group,
            name: name.to_string(),
            dtype: DType::U32,
            shape,
            bytes,
        }
    }

    pub fn u64(group: TensorGroup, name: &str, shape: Vec<usize>, data: &[u64]) -> Self {
        let mut bytes = Vec::with_capacity(data.len() * 8);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            group,
            name: name.to_string(),
            dtype: DType::U64,
            shape,
            bytes,
        }
    }

    pub fn f32(group: TensorGroup, name: &str, shape: Vec<usize>, data: &[f32]) -> Self {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            group,
            name: name.to_string(),
            dtype: DType::F32,
            shape,
            bytes,
        }
    }
}

#[inline]
pub const fn align_up_64(n: u64) -> u64 {
    (n + (SHARD_ALIGN - 1)) & !(SHARD_ALIGN - 1)
}

/// Summary row recorded in `corpus_manifest.json` and per-shard `.sha256` sidecar.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardManifestEntry {
    pub shard_id: String,
    pub rel_path: String,
    pub kind: ShardKind,
    pub split: CorpusSplit,
    pub camera_id: String,
    pub lens_id: String,
    pub num_samples: usize,
    pub bytes: u64,
    pub sha256: String,
    pub valid_mask_or: u32,
    pub valid_mask_and: u32,
    pub source_counts: BTreeMap<String, u64>,
    pub spdx_counts: BTreeMap<String, u64>,
    /// Omitted for `AFDSHD01` so v1 manifests stay byte-identical; set to
    /// `af_data_shard_v2` for `AFDSHD02` shards.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_schema: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorpusManifest {
    pub schema: String,
    pub camera_id: String,
    pub lens_id: String,
    pub cfa_pattern: CfaPattern,
    pub camera_profile: CameraProfile,
    pub seed: u64,
    pub fence_manifest_sha256: String,
    pub fence_entry_count: usize,
    pub valid_mask_legend: BTreeMap<String, u32>,
    pub unique_images_total: u64,
    pub unique_images_train: u64,
    pub unique_images_val: u64,
    pub total_tuples: u64,
    pub total_bytes: u64,
    pub tuples_by_kind: BTreeMap<String, u64>,
    pub tuples_by_split: BTreeMap<String, u64>,
    pub tuples_by_source: BTreeMap<String, u64>,
    pub tuples_by_spdx: BTreeMap<String, u64>,
    pub shards: Vec<ShardManifestEntry>,
}

pub struct ShardWriteSpec<'a> {
    pub shard_id: String,
    pub rel_path: String,
    pub kind: ShardKind,
    pub split: CorpusSplit,
    pub camera: &'a CameraProfile,
    pub seed: u64,
    pub num_samples: usize,
    pub valid_masks: &'a [u32],
    pub source_counts: BTreeMap<String, u64>,
    pub spdx_counts: BTreeMap<String, u64>,
    pub feature_names: BTreeMap<String, Vec<String>>,
    pub tensors: Vec<RawTensor>,
}

/// Atomically writes an `AFDSHD01` shard via `.part` -> rename, enforcing
/// `audit_obs_no_oracle` and exact tensor byte lengths before touching disk.
pub fn write_shard(path: &Path, spec: ShardWriteSpec<'_>) -> DataResult<ShardManifestEntry> {
    write_shard_version(path, ShardVersion::V1, spec)
}

/// Atomically writes an `AFDSHD01` or `AFDSHD02` shard via `.part` -> rename,
/// enforcing `audit_obs_no_oracle` and exact tensor byte lengths before
/// touching disk.
pub fn write_shard_version(
    path: &Path,
    version: ShardVersion,
    spec: ShardWriteSpec<'_>,
) -> DataResult<ShardManifestEntry> {
    let mut obs_tensors = BTreeMap::new();
    let mut gt_tensors = BTreeMap::new();
    let mut meta_tensors = BTreeMap::new();
    let mut cursor = 0u64;

    for t in &spec.tensors {
        if t.shape.first().copied() != Some(spec.num_samples) {
            return Err(DataError::ShardFormat {
                path: path.to_path_buf(),
                reason: format!(
                    "tensor `{}` leading dim {:?} != num_samples {}",
                    t.name,
                    t.shape.first(),
                    spec.num_samples
                ),
            });
        }
        let desc = TensorDesc {
            dtype: t.dtype,
            shape: t.shape.clone(),
            offset: cursor,
            nbytes: t.bytes.len() as u64,
        };
        if desc.expected_nbytes() != Some(desc.nbytes) {
            return Err(DataError::ShardFormat {
                path: path.to_path_buf(),
                reason: format!(
                    "tensor `{}` byte len {} != expected {:?}",
                    t.name,
                    desc.nbytes,
                    desc.expected_nbytes()
                ),
            });
        }
        cursor = align_up_64(cursor + desc.nbytes);
        let target = match t.group {
            TensorGroup::Obs => &mut obs_tensors,
            TensorGroup::Gt => &mut gt_tensors,
            TensorGroup::Meta => &mut meta_tensors,
        };
        if target.insert(t.name.clone(), desc).is_some() {
            return Err(DataError::ShardFormat {
                path: path.to_path_buf(),
                reason: format!("duplicate tensor `{}`", t.name),
            });
        }
    }

    let mut vm_or = 0u32;
    let mut vm_and = if spec.valid_masks.is_empty() {
        0
    } else {
        u32::MAX
    };
    for &m in spec.valid_masks {
        vm_or |= m;
        vm_and &= m;
    }

    let mut hdr = ShardHeader {
        schema: version.schema().to_string(),
        shard_id: spec.shard_id.clone(),
        kind: spec.kind,
        split: spec.split,
        camera_id: spec.camera.camera_id.clone(),
        lens_id: spec.camera.lens_mount.lens_id().to_string(),
        cfa_pattern: spec.camera.cfa_pattern,
        has_ibis: spec.camera.has_ibis,
        has_ois: spec.camera.lens_mount.has_ois(),
        has_phase_sensor: spec.camera.has_phase_sensor(),
        camera_profile: spec.camera.clone(),
        seed: spec.seed,
        num_samples: spec.num_samples,
        data_offset: 0,
        valid_mask_legend: version.valid_mask_legend(),
        valid_mask_or: vm_or,
        valid_mask_and: vm_and,
        source_counts: spec.source_counts.clone(),
        spdx_counts: spec.spdx_counts.clone(),
        obs_tensors,
        gt_tensors,
        meta_tensors,
        feature_names: spec.feature_names,
    };

    if let Err(reason) = audit_obs_no_oracle(&hdr) {
        return Err(DataError::ShardFormat {
            path: path.to_path_buf(),
            reason,
        });
    }

    // Converge `data_offset` fixed point (at most 2 iterations if digit count grows).
    let mut hdr_json = Vec::new();
    for _ in 0..4 {
        hdr_json =
            serde_json::to_vec(&hdr).map_err(|e| DataError::json(path.display().to_string(), e))?;
        let off = align_up_64(16 + hdr_json.len() as u64);
        if off == hdr.data_offset {
            break;
        }
        hdr.data_offset = off;
    }
    let data_offset = hdr.data_offset;
    let zeros = [0u8; 64];

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| DataError::io(parent, e))?;
    }
    let tmp = part_path(path);
    {
        let f = File::create(&tmp).map_err(|e| DataError::io(&tmp, e))?;
        let mut bw = BufWriter::with_capacity(1 << 20, f);
        bw.write_all(version.magic())
            .map_err(|e| DataError::io(&tmp, e))?;
        bw.write_all(&(hdr_json.len() as u64).to_le_bytes())
            .map_err(|e| DataError::io(&tmp, e))?;
        bw.write_all(&hdr_json)
            .map_err(|e| DataError::io(&tmp, e))?;
        let hpad = (data_offset - (16 + hdr_json.len() as u64)) as usize;
        if hpad > 0 {
            bw.write_all(&zeros[..hpad])
                .map_err(|e| DataError::io(&tmp, e))?;
        }
        for t in &spec.tensors {
            bw.write_all(&t.bytes).map_err(|e| DataError::io(&tmp, e))?;
            let rem = (t.bytes.len() as u64) % SHARD_ALIGN;
            if rem != 0 {
                let pad = (SHARD_ALIGN - rem) as usize;
                bw.write_all(&zeros[..pad])
                    .map_err(|e| DataError::io(&tmp, e))?;
            }
        }
        bw.flush().map_err(|e| DataError::io(&tmp, e))?;
    }
    fs::rename(&tmp, path).map_err(|e| DataError::io(path, e))?;
    let (sha256, bytes) = sha256_file(path)?;
    Ok(ShardManifestEntry {
        shard_id: spec.shard_id,
        rel_path: spec.rel_path,
        kind: spec.kind,
        split: spec.split,
        camera_id: spec.camera.camera_id.clone(),
        lens_id: spec.camera.lens_mount.lens_id().to_string(),
        num_samples: spec.num_samples,
        bytes,
        sha256,
        valid_mask_or: vm_or,
        valid_mask_and: vm_and,
        source_counts: spec.source_counts,
        spdx_counts: spec.spdx_counts,
        shard_schema: match version {
            ShardVersion::V1 => None,
            ShardVersion::V2 => Some(SHARD_SCHEMA_V2.to_string()),
        },
    })
}

/// Reads and validates an `AFDSHD01` or `AFDSHD02` shard header (without loading tensor bytes).
pub fn read_shard_header(path: &Path) -> DataResult<(ShardHeader, u64)> {
    let mut f = File::open(path).map_err(|e| DataError::io(path, e))?;
    let file_len = f.metadata().map_err(|e| DataError::io(path, e))?.len();
    let bad = |reason: String| DataError::ShardFormat {
        path: path.to_path_buf(),
        reason,
    };
    if file_len < 16 {
        return Err(bad(format!("file too short ({file_len} B)")));
    }
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)
        .map_err(|e| DataError::io(path, e))?;
    let Some(version) = ShardVersion::from_magic(&magic) else {
        return Err(bad("invalid AFDSHD01/AFDSHD02 magic".to_string()));
    };
    let mut lb = [0u8; 8];
    f.read_exact(&mut lb).map_err(|e| DataError::io(path, e))?;
    let hlen = u64::from_le_bytes(lb);
    if hlen == 0 || hlen > (16 << 20) || 16 + hlen > file_len {
        return Err(bad(format!("invalid header_json_len {hlen}")));
    }
    let mut hb = vec![0u8; hlen as usize];
    f.read_exact(&mut hb).map_err(|e| DataError::io(path, e))?;
    let hdr: ShardHeader = serde_json::from_slice(&hb).map_err(|e| bad(e.to_string()))?;
    if hdr.schema != version.schema() {
        return Err(bad(format!(
            "unsupported or mismatched shard schema `{}` (expected `{}`)",
            hdr.schema,
            version.schema()
        )));
    }
    if hdr.data_offset != align_up_64(16 + hlen) || hdr.data_offset > file_len {
        return Err(bad(format!("invalid data_offset {}", hdr.data_offset)));
    }
    audit_obs_no_oracle(&hdr).map_err(bad)?;
    for (name, d) in hdr
        .obs_tensors
        .iter()
        .chain(hdr.gt_tensors.iter())
        .chain(hdr.meta_tensors.iter())
    {
        if d.offset % SHARD_ALIGN != 0 {
            return Err(bad(format!(
                "tensor `{name}` unaligned offset {}",
                d.offset
            )));
        }
        if d.shape.first().copied() != Some(hdr.num_samples) {
            return Err(bad(format!("tensor `{name}` leading dim mismatch")));
        }
        if d.expected_nbytes() != Some(d.nbytes) {
            return Err(bad(format!("tensor `{name}` nbytes mismatch")));
        }
        let end = hdr
            .data_offset
            .checked_add(d.offset)
            .and_then(|x| x.checked_add(d.nbytes))
            .ok_or_else(|| bad(format!("tensor `{name}` offset overflow")))?;
        if end > file_len {
            return Err(bad(format!(
                "tensor `{name}` truncated ({end} > {file_len})"
            )));
        }
    }
    Ok((hdr, file_len))
}

/// Reads the raw bytes of one tensor from an `AFDSHD01` shard.
pub fn read_tensor_bytes(path: &Path, hdr: &ShardHeader, desc: &TensorDesc) -> DataResult<Vec<u8>> {
    let mut f = File::open(path).map_err(|e| DataError::io(path, e))?;
    f.seek(SeekFrom::Start(hdr.data_offset + desc.offset))
        .map_err(|e| DataError::io(path, e))?;
    let mut buf = vec![0u8; desc.nbytes as usize];
    f.read_exact(&mut buf).map_err(|e| DataError::io(path, e))?;
    Ok(buf)
}
