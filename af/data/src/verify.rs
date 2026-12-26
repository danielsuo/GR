//! Post-build corpus verifier (`gr-af-data verify`).
//!
//! Independently checks:
//! 1. `bench_leakage_fence.json` + `data/manifest.json` integrity (fail-closed).
//! 2. Every row of `dedup_index.jsonl`: strict SPDX, zero forbidden dataset /
//!    scene / ID / author / Flickr / URL / SHA-256, `dHash64 >= 11` and
//!    `pHash64 >= 12` (recomputed against all 230 fence entries), zero
//!    duplicate `raw_sha256`, and zero cross-split `(source_id, group_id)`
//!    overlap between `corpus_train` and `corpus_val`.
//! 3. Every shard in `corpus_manifest.json`: SHA-256 + byte size, `AFDSHD01`
//!    header & 64-byte alignment, strict `obs` vs `gt` no-oracle audit,
//!    CDAF-only phase-strip omission, SPDX allowlist on `spdx_counts`, zero
//!    `NaN`/`Inf` in all `f16`/`f32` tensors, `valid_mask` consistency,
//!    `clip_u16` & `left_sum <= stack_n * 65535` physics bounds, and zero
//!    cross-split `group_hash` overlap.
//! 4. Disk headroom & clean `verify_report.json` receipt.

use crate::build::{CAUSAL_MOVE_MIN_CONF, MAX_OPEN_LOOP_STEP_PULSES};
use crate::canonical::IndexEntry;
use crate::disk::{query_disk_stats, sha256_file, write_json_atomic, DiskStats};
use crate::error::{DataError, DataResult};
use crate::leakage::{
    assign_group_split, CandidateMeta, LeakageFence, MIN_DHASH_DIST, MIN_PHASH_DIST,
};
use crate::phash::PerceptualHash;
use crate::shard::{
    audit_obs_no_oracle, read_shard_header, read_tensor_bytes, CorpusManifest, DType,
    MANIFEST_SCHEMA, SHARD_SCHEMA, SHARD_SCHEMA_V2,
};
use crate::types::{CorpusSplit, ShardKind, SpdxLicense, ValidMask};
use half::f16;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

pub const VERIFY_SCHEMA: &str = "af_data_verify_report_v1";

#[derive(Debug, Clone)]
pub struct VerifyOptions {
    pub work_dir: PathBuf,
    pub fence_path: PathBuf,
    pub manifest_path: PathBuf,
    pub min_free_pct: f64,
    pub allow_empty: bool,
    pub allow_missing_shards: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PhysicsSummary {
    pub ev_hist: BTreeMap<String, u64>,
    pub mode_hist: BTreeMap<String, u64>,
    pub aperture_min: Option<f32>,
    pub aperture_max: Option<f32>,
    pub focal_min_mm: Option<f32>,
    pub focal_max_mm: Option<f32>,
    pub clip_u16_values: BTreeMap<u16, u64>,
    pub clipped_strip_samples: u64,
    pub total_strip_samples: u64,
    pub stack_n_hist: BTreeMap<u16, u64>,
    pub native_raw_tuples: u64,
    pub max_native_raw_dyn_range: f32,
    pub valid_mask_bit_counts: BTreeMap<String, u64>,
    pub regime_bit_counts: BTreeMap<u32, u64>,
    pub non_finite_values: u64,
    pub phase_defocus_corr_n: u64,
    pub phase_defocus_mae_um_bright: Option<f64>,
    pub phase_defocus_pearson_bright: Option<f64>,
    /// Interior `split_pupil` rows with `HAS_STEP_PREV1` and `prev_conf <= 0.15`
    /// used to verify `obs.prev_scalar[:, 0, 0]` (`delta_cmd_pulse`) carries no
    /// oracle shortcut to hidden ground-truth defocus.
    pub low_conf_prev_delta_n: u64,
    pub low_conf_prev_delta_pre_err_r: Option<f64>,
    pub low_conf_prev_delta_post_err_r: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyReport {
    pub schema: String,
    pub passed: bool,
    pub camera_id: String,
    pub lens_id: String,
    pub fence_manifest_sha256: String,
    pub fence_entry_count: usize,
    pub indexed_images: u64,
    pub indexed_train: u64,
    pub indexed_val: u64,
    pub unique_groups_train: usize,
    pub unique_groups_val: usize,
    pub cross_split_group_overlaps: usize,
    pub cross_split_shard_group_overlaps: usize,
    pub duplicate_sha256: usize,
    pub duplicate_flickr_id: usize,
    pub leakage_violations: usize,
    pub min_dhash_observed: Option<u32>,
    pub min_phash_observed: Option<u32>,
    pub images_by_source: BTreeMap<String, u64>,
    pub images_by_modality: BTreeMap<String, u64>,
    pub images_by_spdx: BTreeMap<String, u64>,
    pub shards_expected: usize,
    pub shards_verified: usize,
    pub shards_missing: usize,
    pub total_tuples_verified: u64,
    pub total_bytes_verified: u64,
    pub tuples_by_kind: BTreeMap<String, u64>,
    pub oracle_obs_violations: usize,
    pub physics: PhysicsSummary,
    pub disk_stats: Option<DiskStats>,
    pub errors: Vec<String>,
}

#[derive(Debug, Clone, Copy, Default)]
struct CorrAcc {
    n: u64,
    sx: f64,
    sy: f64,
    sxx: f64,
    syy: f64,
    sxy: f64,
}

impl CorrAcc {
    fn push(&mut self, x: f64, y: f64) {
        self.n += 1;
        self.sx += x;
        self.sy += y;
        self.sxx += x * x;
        self.syy += y * y;
        self.sxy += x * y;
    }

    fn merge(&mut self, o: Self) {
        self.n += o.n;
        self.sx += o.sx;
        self.sy += o.sy;
        self.sxx += o.sxx;
        self.syy += o.syy;
        self.sxy += o.sxy;
    }

    fn pearson(&self) -> Option<f64> {
        if self.n < 10 {
            return None;
        }
        let nf = self.n as f64;
        let num = nf * self.sxy - self.sx * self.sy;
        let den = ((nf * self.sxx - self.sx * self.sx).max(0.0)
            * (nf * self.syy - self.sy * self.sy).max(0.0))
        .sqrt();
        if den > 1e-9 {
            Some((num / den).clamp(-1.0, 1.0))
        } else {
            None
        }
    }
}

struct ShardCheckOut {
    kind: ShardKind,
    split: CorpusSplit,
    samples: u64,
    bytes: u64,
    missing: bool,
    oracle_err: bool,
    errors: Vec<String>,
    group_hashes: Vec<u64>,
    phys: PhysicsSummary,
    bright_abs_err: f64,
    bright_corr: CorrAcc,
    low_conf_pre: CorrAcc,
    low_conf_post: CorrAcc,
}

fn count_non_finite(dtype: DType, bytes: &[u8]) -> u64 {
    match dtype {
        DType::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|&&c| !f32::from_le_bytes(c).is_finite())
            .count() as u64,
        DType::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .filter(|&&c| !f16::from_bits(u16::from_le_bytes(c)).is_finite())
            .count() as u64,
        _ => 0,
    }
}

fn verify_one_shard(
    work_dir: &Path,
    entry: &crate::shard::ShardManifestEntry,
    allow_missing: bool,
    legend: &[(String, u32)],
) -> ShardCheckOut {
    let mut out = ShardCheckOut {
        kind: entry.kind,
        split: entry.split,
        samples: 0,
        bytes: 0,
        missing: false,
        oracle_err: false,
        errors: Vec::new(),
        group_hashes: Vec::new(),
        phys: PhysicsSummary::default(),
        bright_abs_err: 0.0,
        bright_corr: CorrAcc::default(),
        low_conf_pre: CorrAcc::default(),
        low_conf_post: CorrAcc::default(),
    };
    let path = work_dir.join(&entry.rel_path);
    if !path.is_file() {
        out.missing = true;
        if !allow_missing {
            out.errors
                .push(format!("missing shard `{}`", entry.rel_path));
        }
        return out;
    }
    match sha256_file(&path) {
        Ok((sha, bytes)) => {
            if sha != entry.sha256 || bytes != entry.bytes {
                out.errors.push(format!(
                    "shard `{}` checksum/size mismatch (got {sha}/{bytes}, want {}/{})",
                    entry.rel_path, entry.sha256, entry.bytes
                ));
                return out;
            }
            out.bytes = bytes;
        }
        Err(e) => {
            out.errors
                .push(format!("shard `{}` sha256: {e}", entry.rel_path));
            return out;
        }
    }
    let (hdr, _) = match read_shard_header(&path) {
        Ok(x) => x,
        Err(e) => {
            out.errors
                .push(format!("shard `{}` header: {e}", entry.rel_path));
            return out;
        }
    };
    if let Err(e) = audit_obs_no_oracle(&hdr) {
        out.oracle_err = true;
        out.errors
            .push(format!("shard `{}` oracle: {e}", entry.rel_path));
    }
    let expected_schema = entry.shard_schema.as_deref().unwrap_or(SHARD_SCHEMA);
    if hdr.num_samples != entry.num_samples
        || hdr.camera_id != entry.camera_id
        || hdr.kind != entry.kind
        || hdr.split != entry.split
        || hdr.schema != expected_schema
    {
        out.errors.push(format!(
            "shard `{}` header/manifest mismatch",
            entry.rel_path
        ));
    }
    for spdx in hdr.spdx_counts.keys() {
        if SpdxLicense::parse_strict(&entry.shard_id, spdx).is_err() {
            out.errors.push(format!(
                "shard `{}` carries unapproved SPDX `{spdx}`",
                entry.rel_path
            ));
        }
    }

    // Check finiteness of every float tensor (obs, gt, meta).
    for (name, desc) in hdr
        .obs_tensors
        .iter()
        .chain(hdr.gt_tensors.iter())
        .chain(hdr.meta_tensors.iter())
    {
        if matches!(desc.dtype, DType::F16 | DType::F32) {
            match read_tensor_bytes(&path, &hdr, desc) {
                Ok(b) => {
                    let nf = count_non_finite(desc.dtype, &b);
                    if nf > 0 {
                        out.phys.non_finite_values += nf;
                        out.errors.push(format!(
                            "shard `{}` tensor `{name}` has {nf} NaN/Inf values",
                            entry.rel_path
                        ));
                    }
                }
                Err(e) => out
                    .errors
                    .push(format!("shard `{}` read `{name}`: {e}", entry.rel_path)),
            }
        }
    }

    // Meta: valid_mask, group_hash, is_native_raw, dynamic_range.
    let mut row_valid_masks: Vec<u32> = Vec::new();
    if let Some(d) = hdr.meta_tensors.get("valid_mask") {
        if let Ok(b) = read_tensor_bytes(&path, &hdr, d) {
            if b.len() != hdr.num_samples.saturating_mul(4) {
                out.errors.push(format!(
                    "shard `{}` tensor `meta.valid_mask` byte length {} != expected {}",
                    entry.rel_path,
                    b.len(),
                    hdr.num_samples.saturating_mul(4)
                ));
            } else {
                if hdr.kind == ShardKind::SplitPupil {
                    row_valid_masks.reserve(hdr.num_samples);
                }
                for c in b.as_chunks::<4>().0 {
                    let m = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    if hdr.kind == ShardKind::SplitPupil {
                        row_valid_masks.push(m);
                    }
                    for (k, bit) in legend {
                        if (m & bit) != 0 {
                            *out.phys.valid_mask_bit_counts.entry(k.clone()).or_insert(0) += 1;
                        }
                    }
                    if (m & ValidMask::NATIVE_RAW) != 0 {
                        out.phys.native_raw_tuples += 1;
                    }
                }
            }
        }
    } else {
        out.errors.push(format!(
            "shard `{}` missing meta.valid_mask",
            entry.rel_path
        ));
    }
    if let Some(d) = hdr.meta_tensors.get("dynamic_range") {
        if let Ok(b) = read_tensor_bytes(&path, &hdr, d) {
            for c in b.as_chunks::<4>().0 {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if v.is_finite() && v > out.phys.max_native_raw_dyn_range {
                    out.phys.max_native_raw_dyn_range = v;
                }
            }
        }
    }
    if let Some(d) = hdr.meta_tensors.get("group_hash") {
        if let Ok(b) = read_tensor_bytes(&path, &hdr, d) {
            out.group_hashes.reserve(b.len() / 8);
            for c in b.as_chunks::<8>().0 {
                out.group_hashes.push(u64::from_le_bytes([
                    c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                ]));
            }
        }
    }
    if let Some(d) = hdr.gt_tensors.get("regime_flags") {
        if let Ok(b) = read_tensor_bytes(&path, &hdr, d) {
            for c in b.as_chunks::<4>().0 {
                let rf = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                for bit in 0..17u32 {
                    if (rf & (1 << bit)) != 0 {
                        *out.phys.regime_bit_counts.entry(bit).or_insert(0) += 1;
                    }
                }
            }
        }
    }

    // Physics bounds on SplitPupil shards (all slice lengths checked before indexing).
    let check_len = |errors: &mut Vec<String>, name: &str, got: usize, expected: usize| -> bool {
        if got != expected {
            errors.push(format!(
                "shard `{}` tensor `{name}` byte length {got} != expected {expected}",
                entry.rel_path
            ));
            false
        } else {
            true
        }
    };
    if hdr.kind == ShardKind::SplitPupil {
        let ns = hdr.num_samples;
        let mut stack_ns = vec![0u16; ns];
        if let Some(d) = hdr.obs_tensors.get("strip_meta") {
            if let Ok(b) = read_tensor_bytes(&path, &hdr, d) {
                if check_len(
                    &mut out.errors,
                    "obs.strip_meta",
                    b.len(),
                    ns.saturating_mul(24),
                ) {
                    for (i, row) in b.as_chunks::<24>().0.iter().enumerate() {
                        let clip = u16::from_le_bytes([row[2], row[3]]);
                        let sn = u16::from_le_bytes([row[20], row[21]]);
                        stack_ns[i] = sn;
                        if sn > 0 {
                            *out.phys.clip_u16_values.entry(clip).or_insert(0) += 1;
                            *out.phys.stack_n_hist.entry(sn).or_insert(0) += 1;
                            if clip != hdr.camera_profile.phase_clip_u16 {
                                out.errors.push(format!(
                                    "shard `{}` row {i} clip_u16={clip} != {}",
                                    entry.rel_path, hdr.camera_profile.phase_clip_u16
                                ));
                                break;
                            }
                            if sn > 8 {
                                out.errors.push(format!(
                                    "shard `{}` row {i} stack_n={sn} > 8",
                                    entry.rel_path
                                ));
                                break;
                            }
                        }
                    }
                }
            }
        }
        let strip_row_bytes = 9 * 116 * 4;
        for (tname, count_total) in [("left_sum", true), ("right_sum", false)] {
            if let Some(d) = hdr.obs_tensors.get(tname) {
                if let Ok(b) = read_tensor_bytes(&path, &hdr, d) {
                    if check_len(
                        &mut out.errors,
                        tname,
                        b.len(),
                        ns.saturating_mul(strip_row_bytes),
                    ) {
                        'outer: for (i, row) in b.chunks_exact(strip_row_bytes).enumerate() {
                            let cap = u32::from(stack_ns[i]) * 65_535;
                            for c in row.as_chunks::<4>().0 {
                                let v = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                                if v > cap {
                                    out.errors.push(format!(
                                        "shard `{}` row {i} {tname} {v} > stack_n*65535 ({cap})",
                                        entry.rel_path
                                    ));
                                    break 'outer;
                                }
                            }
                            if count_total && stack_ns[i] > 0 {
                                out.phys.total_strip_samples += 9 * 116;
                            }
                        }
                    }
                }
            }
        }
        if let Some(d) = hdr.obs_tensors.get("zaf_valid_mask") {
            if d.dtype != DType::U32 || d.shape != [ns, 2] {
                out.errors.push(format!(
                    "shard `{}` tensor `obs.zaf_valid_mask` must be u32 [{ns}, 2], got {:?} {:?}",
                    entry.rel_path, d.dtype, d.shape
                ));
            } else if let Ok(b) = read_tensor_bytes(&path, &hdr, d) {
                if check_len(
                    &mut out.errors,
                    "obs.zaf_valid_mask",
                    b.len(),
                    ns.saturating_mul(8),
                ) {
                    for (i, c) in b.as_chunks::<8>().0.iter().enumerate() {
                        let hi = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
                        if (hi >> 17) != 0 {
                            out.errors.push(format!(
                                "shard `{}` row {i} zaf_valid_mask sets bits above 48 (hi=0x{hi:08x})",
                                entry.rel_path
                            ));
                            break;
                        }
                    }
                }
            }
        }
        if let Some(d) = hdr.obs_tensors.get("left_clip") {
            if let Ok(b) = read_tensor_bytes(&path, &hdr, d) {
                for c in b.as_chunks::<4>().0 {
                    out.phys.clipped_strip_samples +=
                        u64::from(u32::from_le_bytes([c[0], c[1], c[2], c[3]]).count_ones());
                }
            }
        }
        let prev_bytes = hdr
            .obs_tensors
            .get("prev_scalar")
            .and_then(|d| read_tensor_bytes(&path, &hdr, d).ok())
            .filter(|b| {
                check_len(
                    &mut out.errors,
                    "obs.prev_scalar",
                    b.len(),
                    ns.saturating_mul(2 * 10 * 4),
                )
            });
        let scalar_bytes = hdr
            .obs_tensors
            .get("scalar")
            .and_then(|d| read_tensor_bytes(&path, &hdr, d).ok())
            .filter(|b| {
                check_len(
                    &mut out.errors,
                    "obs.scalar",
                    b.len(),
                    ns.saturating_mul(26 * 4),
                )
            });
        let zones_bytes = hdr
            .obs_tensors
            .get("zones")
            .and_then(|d| read_tensor_bytes(&path, &hdr, d).ok())
            .filter(|b| {
                check_len(
                    &mut out.errors,
                    "obs.zones",
                    b.len(),
                    ns.saturating_mul(9 * 10 * 2),
                )
            });
        let target_bytes = hdr
            .gt_tensors
            .get("target")
            .and_then(|d| read_tensor_bytes(&path, &hdr, d).ok())
            .filter(|b| {
                check_len(
                    &mut out.errors,
                    "gt.target",
                    b.len(),
                    ns.saturating_mul(8 * 4),
                )
            });
        if let (Some(sb), Some(zb), Some(tb)) = (scalar_bytes, zones_bytes, target_bytes) {
            let min_interior = f64::from(
                hdr.camera_profile.soft_min_pulse - hdr.camera_profile.inf_pulse
                    + MAX_OPEN_LOOP_STEP_PULSES,
            );
            let max_interior = f64::from(
                hdr.camera_profile.soft_max_pulse
                    - hdr.camera_profile.inf_pulse
                    - MAX_OPEN_LOOP_STEP_PULSES,
            );
            for i in 0..ns {
                let sr = &sb[i * 26 * 4..(i + 1) * 26 * 4];
                let rf = |k: usize| {
                    f32::from_le_bytes([sr[k * 4], sr[k * 4 + 1], sr[k * 4 + 2], sr[k * 4 + 3]])
                };
                let ev = rf(0);
                let shoot_f = rf(6);
                let fl = rf(7);
                let cur_cmd_rel = f64::from(rf(8));
                let sm = rf(14).round() as i32;
                *out.phys.ev_hist.entry(format!("{ev:+.0}")).or_insert(0) += 1;
                *out.phys.mode_hist.entry(format!("sm{sm}")).or_insert(0) += 1;
                out.phys.aperture_min =
                    Some(out.phys.aperture_min.map_or(shoot_f, |a| a.min(shoot_f)));
                out.phys.aperture_max =
                    Some(out.phys.aperture_max.map_or(shoot_f, |a| a.max(shoot_f)));
                out.phys.focal_min_mm = Some(out.phys.focal_min_mm.map_or(fl, |a| a.min(fl)));
                out.phys.focal_max_mm = Some(out.phys.focal_max_mm.map_or(fl, |a| a.max(fl)));

                let tr = &tb[i * 8 * 4..(i + 1) * 8 * 4];
                let gt_def_p = f64::from(f32::from_le_bytes([tr[0], tr[1], tr[2], tr[3]]));
                let gt_um = f64::from(f32::from_le_bytes([tr[4], tr[5], tr[6], tr[7]]));
                let subj_rel = f64::from(f32::from_le_bytes([tr[8], tr[9], tr[10], tr[11]]));
                let bim = f32::from_le_bytes([tr[28], tr[29], tr[30], tr[31]]);

                // Bright, unimodal, in-range center-zone PDAF vs GT defocus sanity correlation.
                if ev >= 6.0 && bim < 0.5 && gt_um.abs() <= 250.0 {
                    let zr = &zb[(i * 9 + 4) * 10 * 2..(i * 9 + 5) * 10 * 2];
                    let in_p = f16::from_bits(u16::from_le_bytes([zr[0], zr[1]])).to_f32();
                    let est_um =
                        f64::from(f16::from_bits(u16::from_le_bytes([zr[2], zr[3]])).to_f32());
                    let conf = f16::from_bits(u16::from_le_bytes([zr[4], zr[5]])).to_f32();
                    if in_p > 0.5 && conf >= 0.6 {
                        out.bright_abs_err += (est_um - gt_um).abs();
                        out.bright_corr.push(gt_um, est_um);
                    }
                }

                // Causal move-law audit: on low-confidence prior steps away from
                // soft stops, `delta_cmd_pulse` must be independent of hidden GT.
                if let (Some(pb), Some(&vm)) = (prev_bytes.as_ref(), row_valid_masks.get(i)) {
                    if (vm & ValidMask::HAS_STEP_PREV1) != 0 {
                        let pr = &pb[i * 2 * 10 * 4..i * 2 * 10 * 4 + 10 * 4];
                        let delta_cmd = f64::from(f32::from_le_bytes([pr[0], pr[1], pr[2], pr[3]]));
                        let prev_conf = f32::from_le_bytes([pr[12], pr[13], pr[14], pr[15]]);
                        let prev_cmd_rel = cur_cmd_rel - delta_cmd;
                        if prev_conf <= CAUSAL_MOVE_MIN_CONF
                            && prev_cmd_rel >= min_interior
                            && prev_cmd_rel <= max_interior
                        {
                            out.low_conf_pre.push(delta_cmd, subj_rel - prev_cmd_rel);
                            out.low_conf_post.push(delta_cmd, gt_def_p);
                        }
                    }
                }
            }
        }
    } else if matches!(hdr.kind, ShardKind::Defocus2 | ShardKind::Defocus3) {
        let t_steps = if hdr.kind == ShardKind::Defocus2 {
            2
        } else {
            3
        };
        if let Some(sd) = hdr.obs_tensors.get("scalar_seq") {
            if let Ok(sb) = read_tensor_bytes(&path, &hdr, sd) {
                if check_len(
                    &mut out.errors,
                    "obs.scalar_seq",
                    sb.len(),
                    hdr.num_samples.saturating_mul(t_steps * 26 * 4),
                ) {
                    for i in 0..hdr.num_samples {
                        let base = (i * t_steps + (t_steps - 1)) * 26 * 4;
                        let sr = &sb[base..base + 26 * 4];
                        let ev = f32::from_le_bytes([sr[0], sr[1], sr[2], sr[3]]);
                        let sm =
                            f32::from_le_bytes([sr[56], sr[57], sr[58], sr[59]]).round() as i32;
                        *out.phys.ev_hist.entry(format!("{ev:+.0}")).or_insert(0) += 1;
                        *out.phys.mode_hist.entry(format!("sm{sm}")).or_insert(0) += 1;
                    }
                }
            }
        }
    } else if hdr.kind == ShardKind::Scenenet {
        if let Some(sd) = hdr.obs_tensors.get("scalar") {
            if let Ok(sb) = read_tensor_bytes(&path, &hdr, sd) {
                if check_len(
                    &mut out.errors,
                    "obs.scalar",
                    sb.len(),
                    hdr.num_samples.saturating_mul(12 * 4),
                ) {
                    for i in 0..hdr.num_samples {
                        let sr = &sb[i * 12 * 4..(i + 1) * 12 * 4];
                        let ev = f32::from_le_bytes([sr[0], sr[1], sr[2], sr[3]]);
                        let shoot_f = f32::from_le_bytes([sr[16], sr[17], sr[18], sr[19]]);
                        let fl = f32::from_le_bytes([sr[20], sr[21], sr[22], sr[23]]);
                        *out.phys.ev_hist.entry(format!("{ev:+.0}")).or_insert(0) += 1;
                        out.phys.aperture_min =
                            Some(out.phys.aperture_min.map_or(shoot_f, |a| a.min(shoot_f)));
                        out.phys.aperture_max =
                            Some(out.phys.aperture_max.map_or(shoot_f, |a| a.max(shoot_f)));
                        out.phys.focal_min_mm =
                            Some(out.phys.focal_min_mm.map_or(fl, |a| a.min(fl)));
                        out.phys.focal_max_mm =
                            Some(out.phys.focal_max_mm.map_or(fl, |a| a.max(fl)));
                    }
                }
            }
        }
    }

    if hdr.schema == SHARD_SCHEMA_V2 {
        let ns = hdr.num_samples;
        let check_obs = |errs: &mut Vec<String>, name: &str, dt: DType, shape: &[usize]| match hdr
            .obs_tensors
            .get(name)
        {
            Some(d) if d.dtype == dt && d.shape.as_slice() == shape => {}
            Some(d) => errs.push(format!(
                "shard `{}` AFDSHD02 obs.{name} expected {dt:?} {shape:?}, got {:?} {:?}",
                entry.rel_path, d.dtype, d.shape
            )),
            None => errs.push(format!(
                "shard `{}` AFDSHD02 missing obs.{name}",
                entry.rel_path
            )),
        };
        let check_gt = |errs: &mut Vec<String>, name: &str, dt: DType, shape: &[usize]| match hdr
            .gt_tensors
            .get(name)
        {
            Some(d) if d.dtype == dt && d.shape.as_slice() == shape => {}
            Some(d) => errs.push(format!(
                "shard `{}` AFDSHD02 gt.{name} expected {dt:?} {shape:?}, got {:?} {:?}",
                entry.rel_path, d.dtype, d.shape
            )),
            None => errs.push(format!(
                "shard `{}` AFDSHD02 missing gt.{name}",
                entry.rel_path
            )),
        };
        match hdr.kind {
            ShardKind::SplitPupil => {
                check_obs(&mut out.errors, "left_stack", DType::U16, &[ns, 8, 9, 116]);
                check_obs(&mut out.errors, "right_stack", DType::U16, &[ns, 8, 9, 116]);
                check_obs(&mut out.errors, "stack_frame_meta", DType::F32, &[ns, 8, 5]);
                check_obs(&mut out.errors, "stack_summary", DType::F32, &[ns, 8]);
                check_obs(&mut out.errors, "pair_left_sum", DType::U32, &[ns, 9, 116]);
                check_obs(&mut out.errors, "pair_right_sum", DType::U32, &[ns, 9, 116]);
                check_obs(&mut out.errors, "pair_left_clip", DType::U32, &[ns, 9, 4]);
                check_obs(&mut out.errors, "pair_right_clip", DType::U32, &[ns, 9, 4]);
                check_obs(&mut out.errors, "pair_strip_meta", DType::U16, &[ns, 12]);
                check_obs(&mut out.errors, "pair_zones", DType::F16, &[ns, 9, 10]);
                check_obs(&mut out.errors, "pair_meta", DType::F32, &[ns, 12]);
                check_gt(&mut out.errors, "fg_tiles16", DType::F16, &[ns, 4, 4]);
                check_gt(&mut out.errors, "row_fg9", DType::F16, &[ns, 9]);
                check_gt(&mut out.errors, "pair_opt_rel_pulse", DType::F32, &[ns]);
                if let (Some(ssd), Some(sfd)) = (
                    hdr.obs_tensors.get("stack_summary"),
                    hdr.obs_tensors.get("stack_frame_meta"),
                ) {
                    if let (Ok(ssb), Ok(sfb)) = (
                        read_tensor_bytes(&path, &hdr, ssd),
                        read_tensor_bytes(&path, &hdr, sfd),
                    ) {
                        if ssb.len() == ns.saturating_mul(8 * 4)
                            && sfb.len() == ns.saturating_mul(8 * 5 * 4)
                        {
                            for i in 0..ns {
                                let sr = &ssb[i * 32..(i + 1) * 32];
                                let k_req = f32::from_le_bytes([sr[0], sr[1], sr[2], sr[3]]);
                                let k_val = f32::from_le_bytes([sr[4], sr[5], sr[6], sr[7]]);
                                let ok_req = k_req == 0.0 || k_req == 1.0 || k_req == 8.0;
                                let ok_val = if k_req == 0.0 {
                                    k_val == 0.0
                                } else {
                                    (1.0..=k_req).contains(&k_val) && k_val.fract() == 0.0
                                };
                                if !ok_req || !ok_val {
                                    out.errors.push(format!(
                                        "shard `{}` row {i} invalid stack_summary k_req={k_req} k_valid={k_val}",
                                        entry.rel_path
                                    ));
                                    break;
                                }
                                let kv = k_val as usize;
                                let mut bad_slot = false;
                                for s in 0..8 {
                                    let off = (i * 8 + s) * 20;
                                    let vf = f32::from_le_bytes([
                                        sfb[off],
                                        sfb[off + 1],
                                        sfb[off + 2],
                                        sfb[off + 3],
                                    ]);
                                    if (s < kv && vf != 1.0) || (s >= kv && vf != 0.0) {
                                        bad_slot = true;
                                        break;
                                    }
                                }
                                if bad_slot {
                                    out.errors.push(format!(
                                        "shard `{}` row {i} stack_frame_meta valid flags disagree with k_valid={kv}",
                                        entry.rel_path
                                    ));
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            ShardKind::Defocus2 | ShardKind::Defocus3 => {
                let t = if hdr.kind == ShardKind::Defocus2 {
                    2
                } else {
                    3
                };
                check_obs(
                    &mut out.errors,
                    "roi_native_seq",
                    DType::F16,
                    &[ns, t, 64, 64],
                );
                check_obs(
                    &mut out.errors,
                    "subtile_dfd_seq",
                    DType::F32,
                    &[ns, t, 4, 4, 16],
                );
                check_obs(&mut out.errors, "roi_exp_meta_seq", DType::F32, &[ns, t, 8]);
                check_gt(&mut out.errors, "fg_tiles16", DType::F16, &[ns, 4, 4]);
                check_gt(
                    &mut out.errors,
                    "tile_defocus_um16",
                    DType::F32,
                    &[ns, 4, 4],
                );
                check_gt(&mut out.errors, "row_fg9", DType::F16, &[ns, 9]);
                if hdr.has_phase_sensor {
                    check_obs(
                        &mut out.errors,
                        "phase_left_last",
                        DType::U32,
                        &[ns, 9, 116],
                    );
                    check_obs(
                        &mut out.errors,
                        "phase_right_last",
                        DType::U32,
                        &[ns, 9, 116],
                    );
                    check_obs(
                        &mut out.errors,
                        "phase_left_clip_last",
                        DType::U32,
                        &[ns, 9, 4],
                    );
                    check_obs(
                        &mut out.errors,
                        "phase_right_clip_last",
                        DType::U32,
                        &[ns, 9, 4],
                    );
                    check_obs(
                        &mut out.errors,
                        "phase_strip_meta_last",
                        DType::U16,
                        &[ns, 12],
                    );
                    check_obs(&mut out.errors, "phase_step_idx_last", DType::U8, &[ns]);
                }
            }
            ShardKind::Scenenet | ShardKind::DualPixel => {}
        }
    }

    out.samples = hdr.num_samples as u64;
    out
}

pub fn run_verify(opts: &VerifyOptions) -> DataResult<VerifyReport> {
    let fence = LeakageFence::load(&opts.fence_path, &opts.manifest_path)?;
    let cm_path = opts.work_dir.join("corpus_manifest.json");
    let cm_text = fs::read_to_string(&cm_path).map_err(|e| DataError::io(&cm_path, e))?;
    let cm: CorpusManifest = serde_json::from_str(&cm_text)
        .map_err(|e| DataError::json(cm_path.display().to_string(), e))?;

    let mut errors = Vec::new();
    if cm.schema != MANIFEST_SCHEMA {
        errors.push(format!("unexpected manifest schema `{}`", cm.schema));
    }
    if cm.fence_manifest_sha256 != fence.manifest_sha256 {
        errors.push(format!(
            "corpus_manifest fence_manifest_sha256 `{}` != `{}`",
            cm.fence_manifest_sha256, fence.manifest_sha256
        ));
    }

    // Re-audit dedup_index.jsonl line by line.
    let idx_path = opts.work_dir.join("dedup_index.jsonl");
    let mut indexed_images = 0u64;
    let mut indexed_train = 0u64;
    let mut indexed_val = 0u64;
    let mut seen_sha: HashSet<String> = HashSet::new();
    let mut seen_flickr: HashSet<String> = HashSet::new();
    let mut group_split: HashMap<(String, String), CorpusSplit> = HashMap::new();
    let mut train_groups: HashSet<(String, String)> = HashSet::new();
    let mut val_groups: HashSet<(String, String)> = HashSet::new();
    let mut cross_split_group_overlaps = 0usize;
    let mut duplicate_sha256 = 0usize;
    let mut duplicate_flickr_id = 0usize;
    let mut leakage_violations = 0usize;
    let mut min_dhash_observed: Option<u32> = None;
    let mut min_phash_observed: Option<u32> = None;
    let mut images_by_source: BTreeMap<String, u64> = BTreeMap::new();
    let mut images_by_modality: BTreeMap<String, u64> = BTreeMap::new();
    let mut images_by_spdx: BTreeMap<String, u64> = BTreeMap::new();

    if idx_path.is_file() {
        let f = File::open(&idx_path).map_err(|e| DataError::io(&idx_path, e))?;
        let r = BufReader::with_capacity(1 << 20, f);
        for (ln_no, line) in r.lines().enumerate() {
            let line = line.map_err(|e| DataError::io(&idx_path, e))?;
            if line.trim().is_empty() {
                continue;
            }
            let row: IndexEntry = serde_json::from_str(&line)
                .map_err(|e| DataError::json(format!("{}:{}", idx_path.display(), ln_no + 1), e))?;
            indexed_images += 1;
            match row.split {
                CorpusSplit::CorpusTrain => indexed_train += 1,
                CorpusSplit::CorpusVal => indexed_val += 1,
            }
            *images_by_source.entry(row.source_id.clone()).or_insert(0) += 1;
            *images_by_modality
                .entry(format!("{:?}", row.modality))
                .or_insert(0) += 1;
            *images_by_spdx
                .entry(row.spdx.as_str().to_string())
                .or_insert(0) += 1;

            if !seen_sha.insert(row.raw_sha256.clone()) {
                duplicate_sha256 += 1;
            }
            if let Some(fid) = row.flickr_photo_id.as_deref().filter(|s| !s.is_empty()) {
                if !seen_flickr.insert(fid.to_string()) {
                    duplicate_flickr_id += 1;
                }
            }
            let gk = (
                row.source_id.clone(),
                row.group_id.trim().to_ascii_lowercase(),
            );
            let expected_split = assign_group_split(&row.source_id, &row.group_id);
            if expected_split != row.split {
                cross_split_group_overlaps += 1;
            }
            if let Some(&prev) = group_split.get(&gk) {
                if prev != row.split {
                    cross_split_group_overlaps += 1;
                }
            } else {
                group_split.insert(gk.clone(), row.split);
            }
            match row.split {
                CorpusSplit::CorpusTrain => {
                    train_groups.insert(gk);
                }
                CorpusSplit::CorpusVal => {
                    val_groups.insert(gk);
                }
            }

            let meta = CandidateMeta {
                dataset_id: &row.source_id,
                image_id: &row.sample_id,
                scene_or_room: &row.group_id,
                raw_sha256: &row.raw_sha256,
                source_url: row.source_url.as_deref(),
                landing_url: None,
                author: row.author.as_deref(),
                author_profile_url: None,
                flickr_photo_id: row.flickr_photo_id.as_deref(),
            };
            if let Err((reason, msg)) = fence.check_meta(&meta) {
                leakage_violations += 1;
                if errors.len() < 32 {
                    errors.push(format!("leakage meta {}: {reason:?} {msg}", row.sample_id));
                }
            }
            let parsed = (
                u64::from_str_radix(&row.dhash64, 16),
                u64::from_str_radix(&row.phash64, 16),
                u64::from_str_radix(&row.dhash64_hflip, 16),
                u64::from_str_radix(&row.phash64_hflip, 16),
            );
            match parsed {
                (Ok(d0), Ok(p0), Ok(d1), Ok(p1)) => {
                    let (rd, _, rp, _) = fence.nearest_for_views(&[
                        PerceptualHash {
                            ahash64: 0,
                            dhash64: d0,
                            phash64: p0,
                        },
                        PerceptualHash {
                            ahash64: 0,
                            dhash64: d1,
                            phash64: p1,
                        },
                    ]);
                    let md = rd.min(row.min_dhash);
                    let mp = rp.min(row.min_phash);
                    min_dhash_observed = Some(min_dhash_observed.map_or(md, |c| c.min(md)));
                    min_phash_observed = Some(min_phash_observed.map_or(mp, |c| c.min(mp)));
                    if md < MIN_DHASH_DIST || mp < MIN_PHASH_DIST {
                        leakage_violations += 1;
                        if errors.len() < 32 {
                            errors.push(format!(
                                "leakage hash {}: dhash={md} phash={mp}",
                                row.sample_id
                            ));
                        }
                    }
                }
                _ => {
                    leakage_violations += 1;
                    if errors.len() < 32 {
                        errors.push(format!("malformed hash in index row {}", row.sample_id));
                    }
                }
            }
        }
    } else if !opts.allow_empty {
        errors.push("missing dedup_index.jsonl".to_string());
    }

    if duplicate_sha256 > 0 {
        errors.push(format!(
            "{duplicate_sha256} duplicate raw_sha256 in dedup_index.jsonl"
        ));
    }
    if duplicate_flickr_id > 0 {
        errors.push(format!(
            "{duplicate_flickr_id} duplicate flickr_photo_id in dedup_index.jsonl"
        ));
    }
    if cross_split_group_overlaps > 0 {
        errors.push(format!(
            "{cross_split_group_overlaps} cross-split group overlaps in dedup_index.jsonl"
        ));
    }

    let has_v2 = cm
        .shards
        .iter()
        .any(|e| e.shard_schema.as_deref() == Some(SHARD_SCHEMA_V2));
    let legend: Vec<(String, u32)> = if has_v2 {
        ValidMask::legend_v2()
    } else {
        ValidMask::legend()
    }
    .into_iter()
    .collect();
    let results: Vec<ShardCheckOut> = cm
        .shards
        .par_iter()
        .map(|e| verify_one_shard(&opts.work_dir, e, opts.allow_missing_shards, &legend))
        .collect();

    let mut shards_verified = 0usize;
    let mut shards_missing = 0usize;
    let mut total_tuples_verified = 0u64;
    let mut total_bytes_verified = 0u64;
    let mut tuples_by_kind: BTreeMap<String, u64> = BTreeMap::new();
    let mut oracle_obs_violations = 0usize;
    let mut physics = PhysicsSummary::default();
    let mut shard_train_gh: HashSet<u64> = HashSet::new();
    let mut shard_val_gh: HashSet<u64> = HashSet::new();
    let mut bae = 0.0f64;
    let mut bright_corr = CorrAcc::default();
    let mut low_conf_pre = CorrAcc::default();
    let mut low_conf_post = CorrAcc::default();

    for r in results {
        if r.missing {
            shards_missing += 1;
        } else if r.errors.is_empty() {
            shards_verified += 1;
        }
        if r.oracle_err {
            oracle_obs_violations += 1;
        }
        for e in r.errors {
            if errors.len() < 64 {
                errors.push(e);
            }
        }
        total_tuples_verified += r.samples;
        total_bytes_verified += r.bytes;
        *tuples_by_kind
            .entry(r.kind.as_str().to_string())
            .or_insert(0) += r.samples;
        match r.split {
            CorpusSplit::CorpusTrain => shard_train_gh.extend(r.group_hashes),
            CorpusSplit::CorpusVal => shard_val_gh.extend(r.group_hashes),
        }
        for (k, v) in r.phys.ev_hist {
            *physics.ev_hist.entry(k).or_insert(0) += v;
        }
        for (k, v) in r.phys.mode_hist {
            *physics.mode_hist.entry(k).or_insert(0) += v;
        }
        if let Some(a) = r.phys.aperture_min {
            physics.aperture_min = Some(physics.aperture_min.map_or(a, |c| c.min(a)));
        }
        if let Some(a) = r.phys.aperture_max {
            physics.aperture_max = Some(physics.aperture_max.map_or(a, |c| c.max(a)));
        }
        if let Some(a) = r.phys.focal_min_mm {
            physics.focal_min_mm = Some(physics.focal_min_mm.map_or(a, |c| c.min(a)));
        }
        if let Some(a) = r.phys.focal_max_mm {
            physics.focal_max_mm = Some(physics.focal_max_mm.map_or(a, |c| c.max(a)));
        }
        for (k, v) in r.phys.clip_u16_values {
            *physics.clip_u16_values.entry(k).or_insert(0) += v;
        }
        for (k, v) in r.phys.stack_n_hist {
            *physics.stack_n_hist.entry(k).or_insert(0) += v;
        }
        physics.clipped_strip_samples += r.phys.clipped_strip_samples;
        physics.total_strip_samples += r.phys.total_strip_samples;
        physics.native_raw_tuples += r.phys.native_raw_tuples;
        physics.max_native_raw_dyn_range = physics
            .max_native_raw_dyn_range
            .max(r.phys.max_native_raw_dyn_range);
        physics.non_finite_values += r.phys.non_finite_values;
        for (k, v) in r.phys.valid_mask_bit_counts {
            *physics.valid_mask_bit_counts.entry(k).or_insert(0) += v;
        }
        for (k, v) in r.phys.regime_bit_counts {
            *physics.regime_bit_counts.entry(k).or_insert(0) += v;
        }
        bae += r.bright_abs_err;
        bright_corr.merge(r.bright_corr);
        low_conf_pre.merge(r.low_conf_pre);
        low_conf_post.merge(r.low_conf_post);
    }

    physics.phase_defocus_corr_n = bright_corr.n;
    if bright_corr.n > 0 {
        physics.phase_defocus_mae_um_bright = Some(bae / bright_corr.n as f64);
    }
    physics.phase_defocus_pearson_bright = bright_corr.pearson();
    physics.low_conf_prev_delta_n = low_conf_pre.n;
    physics.low_conf_prev_delta_pre_err_r = low_conf_pre.pearson();
    physics.low_conf_prev_delta_post_err_r = low_conf_post.pearson();
    if low_conf_pre.n >= 500 {
        let thresh = (6.0 / (low_conf_pre.n as f64).sqrt()).max(0.08);
        if let Some(rp) = physics.low_conf_prev_delta_pre_err_r {
            if rp.abs() > thresh {
                oracle_obs_violations += 1;
                errors.push(format!(
                    "obs.prev_scalar delta_cmd oracle leak: low-conf pre-move r={rp:+.4} (|r| > {thresh:.4}, n={})",
                    low_conf_pre.n
                ));
            }
        }
        if let Some(rq) = physics.low_conf_prev_delta_post_err_r {
            if rq > thresh {
                oracle_obs_violations += 1;
                errors.push(format!(
                    "obs.prev_scalar delta_cmd positive shortcut: low-conf post-move r={rq:+.4} (> {thresh:.4}, n={})",
                    low_conf_post.n
                ));
            }
        }
    }

    let cross_split_shard_group_overlaps = shard_train_gh.intersection(&shard_val_gh).count();
    if cross_split_shard_group_overlaps > 0 {
        errors.push(format!(
            "{cross_split_shard_group_overlaps} cross-split group_hash overlaps across shards"
        ));
    }
    if total_tuples_verified == 0 && !opts.allow_empty {
        errors.push("0 verified tuples (pass --allow-empty to permit)".to_string());
    }

    let disk_stats = query_disk_stats(&opts.work_dir).ok();
    if let Some(ds) = disk_stats {
        if opts.min_free_pct > 0.0 && ds.free_pct < opts.min_free_pct {
            errors.push(format!(
                "disk headroom {:.2}% < {:.2}% required",
                ds.free_pct, opts.min_free_pct
            ));
        }
    }

    let passed = errors.is_empty();
    let rep = VerifyReport {
        schema: VERIFY_SCHEMA.to_string(),
        passed,
        camera_id: cm.camera_id,
        lens_id: cm.lens_id,
        fence_manifest_sha256: fence.manifest_sha256,
        fence_entry_count: fence.entry_count,
        indexed_images,
        indexed_train,
        indexed_val,
        unique_groups_train: train_groups.len(),
        unique_groups_val: val_groups.len(),
        cross_split_group_overlaps,
        cross_split_shard_group_overlaps,
        duplicate_sha256,
        duplicate_flickr_id,
        leakage_violations,
        min_dhash_observed,
        min_phash_observed,
        images_by_source,
        images_by_modality,
        images_by_spdx,
        shards_expected: cm.shards.len(),
        shards_verified,
        shards_missing,
        total_tuples_verified,
        total_bytes_verified,
        tuples_by_kind,
        oracle_obs_violations,
        physics,
        disk_stats,
        errors,
    };
    write_json_atomic(&opts.work_dir.join("verify_report.json"), &rep)?;
    if !rep.passed {
        return Err(DataError::VerificationFailed(rep.errors.join("; ")));
    }
    Ok(rep)
}
