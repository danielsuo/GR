//! Compact zstd-compressed canonical intermediate bundles (`AFDCAN01`, `.afdc`),
//! deduplicated provenance index (`dedup_index.jsonl`), and optional permissive
//! teacher overlays (`AFDTCH01`, `.afdt`).
//!
//! Bundling ~512–1024 canonical images per `.afdc` file avoids creating
//! millions of tiny inodes, supports atomic `.part` -> rename resumability, and
//! allows `label_teachers.py` to stream and annotate bundles independently.

use crate::decode::ExifMeta;
use crate::disk::{part_path, sha256_file};
use crate::error::{DataError, DataResult};
use crate::types::{CorpusSplit, DepthKind, Modality, SpdxLicense, ValidMask};
use half::f16;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

pub const CANON_MAGIC: &[u8; 8] = b"AFDCAN01";
pub const TEACHER_MAGIC: &[u8; 8] = b"AFDTCH01";
pub const MASK_W: usize = 48;
pub const MASK_H: usize = 32;
pub const DP_W: usize = 192;
pub const DP_H: usize = 128;

/// Provenance row persisted in `dedup_index.jsonl` (one line per accepted
/// unique image) and re-verified by `gr-af-data verify`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexEntry {
    pub sample_id: String,
    pub source_id: String,
    pub modality: Modality,
    pub spdx: SpdxLicense,
    pub group_id: String,
    pub split: CorpusSplit,
    pub raw_sha256: String,
    pub dhash64: String,
    pub phash64: String,
    pub dhash64_hflip: String,
    pub phash64_hflip: String,
    pub min_dhash: u32,
    pub min_phash: u32,
    pub nearest_dhash_id: String,
    pub nearest_phash_id: String,
    pub author: Option<String>,
    pub flickr_photo_id: Option<String>,
    pub source_url: Option<String>,
    pub is_native_raw: bool,
    pub dynamic_range: f32,
    pub depth_kind: DepthKind,
    pub valid_mask: ValidMask,
    pub width: u32,
    pub height: u32,
    pub bundle: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanonicalHeader {
    pub sample_id: String,
    pub source_id: String,
    pub modality: Modality,
    pub spdx: SpdxLicense,
    pub group_id: String,
    pub split: CorpusSplit,
    pub raw_sha256: String,
    pub w: u32,
    pub h: u32,
    pub is_native_raw: bool,
    pub hdr_scale: f32,
    pub dynamic_range: f32,
    pub transparent_glass: bool,
    pub depth_kind: DepthKind,
    pub has_linear_f16: bool,
    pub has_depth_f16: bool,
    pub has_fg_mask: bool,
    pub has_face_mask: bool,
    pub has_eye_mask: bool,
    pub has_dual_pixel: bool,
    pub has_dp_conf: bool,
    pub exif: ExifMeta,
    pub valid_mask: ValidMask,
}

#[derive(Debug, Clone)]
pub struct CanonicalRecord {
    pub header: CanonicalHeader,
    /// Interleaved sRGB `u8` (`w * h * 3`); tonemapped preview when `is_native_raw`.
    pub srgb8: Vec<u8>,
    /// Unclipped scene-linear RGB `f32` (`w * h * 3`) when `is_native_raw`.
    pub linear_rgb: Option<Vec<f32>>,
    /// Depth map in meters (`w * h`, `NaN` for invalid holes).
    pub depth_m: Option<Vec<f32>>,
    /// Optional `MASK_W x MASK_H` (`48x32`) `u8` masks.
    pub fg_mask: Option<Vec<u8>>,
    pub face_mask: Option<Vec<u8>>,
    pub eye_mask: Option<Vec<u8>>,
    /// Optional real dual-pixel L/R planes (`DP_W x DP_H` `u16` each) + conf `u8`.
    pub dp_left: Option<Vec<u16>>,
    pub dp_right: Option<Vec<u16>>,
    pub dp_conf: Option<Vec<u8>>,
}

fn write_f32_as_f16<W: Write>(w: &mut W, vals: &[f32], inv_scale: f32) -> std::io::Result<()> {
    let mut buf = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let h = if v.is_finite() {
            f16::from_f32((v * inv_scale).clamp(-65_000.0, 65_000.0))
        } else {
            f16::NAN
        };
        buf.extend_from_slice(&h.to_bits().to_le_bytes());
    }
    w.write_all(&buf)
}

fn read_f16_as_f32<R: Read>(r: &mut R, count: usize, scale: f32) -> std::io::Result<Vec<f32>> {
    let mut buf = vec![0u8; count * 2];
    r.read_exact(&mut buf)?;
    let mut out = Vec::with_capacity(count);
    for &c in buf.as_chunks::<2>().0 {
        let v = f16::from_bits(u16::from_le_bytes(c)).to_f32();
        out.push(if v.is_finite() { v * scale } else { f32::NAN });
    }
    Ok(out)
}

fn write_u16_slice<W: Write>(w: &mut W, vals: &[u16]) -> std::io::Result<()> {
    let mut buf = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    w.write_all(&buf)
}

fn read_u16_slice<R: Read>(r: &mut R, count: usize) -> std::io::Result<Vec<u16>> {
    let mut buf = vec![0u8; count * 2];
    r.read_exact(&mut buf)?;
    Ok(buf
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect())
}

/// Atomically writes a zstd-compressed `AFDCAN01` bundle and returns `(sha256, bytes)`.
pub fn write_canonical_bundle(
    path: &Path,
    records: &[CanonicalRecord],
) -> DataResult<(String, u64)> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| DataError::io(parent, e))?;
    }
    let tmp = part_path(path);
    {
        let f = File::create(&tmp).map_err(|e| DataError::io(&tmp, e))?;
        let bw = BufWriter::with_capacity(1 << 20, f);
        let mut enc = zstd::Encoder::new(bw, 1).map_err(|e| DataError::io(&tmp, e))?;
        enc.write_all(CANON_MAGIC)
            .map_err(|e| DataError::io(&tmp, e))?;
        enc.write_all(&(records.len() as u32).to_le_bytes())
            .map_err(|e| DataError::io(&tmp, e))?;

        for rec in records {
            let mut hdr = rec.header.clone();
            let mut hdr_scale = 1.0f32;
            if let Some(lin) = &rec.linear_rgb {
                let peak = lin
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite())
                    .fold(0.0f32, f32::max);
                if peak > 60_000.0 {
                    hdr_scale = peak / 60_000.0;
                }
            }
            hdr.hdr_scale = hdr_scale;
            hdr.has_linear_f16 = rec.linear_rgb.is_some();
            hdr.has_depth_f16 = rec.depth_m.is_some();
            hdr.has_fg_mask = rec.fg_mask.is_some();
            hdr.has_face_mask = rec.face_mask.is_some();
            hdr.has_eye_mask = rec.eye_mask.is_some();
            hdr.has_dual_pixel = rec.dp_left.is_some() && rec.dp_right.is_some();
            hdr.has_dp_conf = rec.dp_conf.is_some();

            let hj = serde_json::to_vec(&hdr)
                .map_err(|e| DataError::json(path.display().to_string(), e))?;
            enc.write_all(&(hj.len() as u32).to_le_bytes())
                .map_err(|e| DataError::io(&tmp, e))?;
            enc.write_all(&hj).map_err(|e| DataError::io(&tmp, e))?;
            enc.write_all(&rec.srgb8)
                .map_err(|e| DataError::io(&tmp, e))?;
            if let Some(lin) = &rec.linear_rgb {
                write_f32_as_f16(&mut enc, lin, 1.0 / hdr_scale)
                    .map_err(|e| DataError::io(&tmp, e))?;
            }
            if let Some(dep) = &rec.depth_m {
                write_f32_as_f16(&mut enc, dep, 1.0).map_err(|e| DataError::io(&tmp, e))?;
            }
            if let Some(m) = &rec.fg_mask {
                enc.write_all(m).map_err(|e| DataError::io(&tmp, e))?;
            }
            if let Some(m) = &rec.face_mask {
                enc.write_all(m).map_err(|e| DataError::io(&tmp, e))?;
            }
            if let Some(m) = &rec.eye_mask {
                enc.write_all(m).map_err(|e| DataError::io(&tmp, e))?;
            }
            if let (Some(l), Some(r)) = (&rec.dp_left, &rec.dp_right) {
                write_u16_slice(&mut enc, l).map_err(|e| DataError::io(&tmp, e))?;
                write_u16_slice(&mut enc, r).map_err(|e| DataError::io(&tmp, e))?;
            }
            if let Some(c) = &rec.dp_conf {
                enc.write_all(c).map_err(|e| DataError::io(&tmp, e))?;
            }
        }
        let mut bw = enc.finish().map_err(|e| DataError::io(&tmp, e))?;
        bw.flush().map_err(|e| DataError::io(&tmp, e))?;
    }
    fs::rename(&tmp, path).map_err(|e| DataError::io(path, e))?;
    sha256_file(path)
}

/// Reads an `AFDCAN01` bundle. Returns `Err(String)` on truncation/corruption
/// so `build` can log `SkipReason::CorruptCanonicalBundle` and continue.
pub fn read_canonical_bundle(path: &Path) -> Result<Vec<CanonicalRecord>, String> {
    let f = File::open(path).map_err(|e| e.to_string())?;
    let mut dec =
        zstd::Decoder::new(BufReader::with_capacity(1 << 20, f)).map_err(|e| e.to_string())?;
    let mut magic = [0u8; 8];
    dec.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != CANON_MAGIC {
        return Err("bad AFDCAN01 magic".to_string());
    }
    let mut cnt_b = [0u8; 4];
    dec.read_exact(&mut cnt_b).map_err(|e| e.to_string())?;
    let count = u32::from_le_bytes(cnt_b) as usize;
    if count > 100_000 {
        return Err(format!("unreasonable bundle record count {count}"));
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let mut lb = [0u8; 4];
        dec.read_exact(&mut lb).map_err(|e| e.to_string())?;
        let hlen = u32::from_le_bytes(lb) as usize;
        if hlen == 0 || hlen > (1 << 20) {
            return Err(format!("invalid record header len {hlen}"));
        }
        let mut hb = vec![0u8; hlen];
        dec.read_exact(&mut hb).map_err(|e| e.to_string())?;
        let hdr: CanonicalHeader = serde_json::from_slice(&hb).map_err(|e| e.to_string())?;
        let n = (hdr.w as usize)
            .checked_mul(hdr.h as usize)
            .ok_or_else(|| "dimension overflow".to_string())?;
        if n == 0 || n > 16_000_000 {
            return Err(format!("invalid canonical pixel count {n}"));
        }
        let mut srgb8 = vec![0u8; n * 3];
        dec.read_exact(&mut srgb8).map_err(|e| e.to_string())?;
        let linear_rgb = if hdr.has_linear_f16 {
            let sc = if hdr.hdr_scale.is_finite() && hdr.hdr_scale > 0.0 {
                hdr.hdr_scale
            } else {
                1.0
            };
            Some(read_f16_as_f32(&mut dec, n * 3, sc).map_err(|e| e.to_string())?)
        } else {
            None
        };
        let depth_m = if hdr.has_depth_f16 {
            Some(read_f16_as_f32(&mut dec, n, 1.0).map_err(|e| e.to_string())?)
        } else {
            None
        };
        let read_mask =
            |d: &mut zstd::Decoder<'_, _>, on: bool| -> Result<Option<Vec<u8>>, String> {
                if !on {
                    return Ok(None);
                }
                let mut m = vec![0u8; MASK_W * MASK_H];
                d.read_exact(&mut m).map_err(|e| e.to_string())?;
                Ok(Some(m))
            };
        let fg_mask = read_mask(&mut dec, hdr.has_fg_mask)?;
        let face_mask = read_mask(&mut dec, hdr.has_face_mask)?;
        let eye_mask = read_mask(&mut dec, hdr.has_eye_mask)?;
        let (dp_left, dp_right) = if hdr.has_dual_pixel {
            let l = read_u16_slice(&mut dec, DP_W * DP_H).map_err(|e| e.to_string())?;
            let r = read_u16_slice(&mut dec, DP_W * DP_H).map_err(|e| e.to_string())?;
            (Some(l), Some(r))
        } else {
            (None, None)
        };
        let dp_conf = if hdr.has_dp_conf {
            let mut c = vec![0u8; DP_W * DP_H];
            dec.read_exact(&mut c).map_err(|e| e.to_string())?;
            Some(c)
        } else {
            None
        };
        out.push(CanonicalRecord {
            header: hdr,
            srgb8,
            linear_rgb,
            depth_m,
            fg_mask,
            face_mask,
            eye_mask,
            dp_left,
            dp_right,
            dp_conf,
        });
    }
    Ok(out)
}

/// Optional teacher annotation entry produced by `af/data/tools/label_teachers.py`.
#[derive(Debug, Clone)]
pub struct TeacherEntry {
    pub depth_w: usize,
    pub depth_h: usize,
    pub depth_m: Option<Vec<f32>>,
    pub fg_mask: Option<Vec<u8>>,
    pub face_mask: Option<Vec<u8>>,
    pub eye_mask: Option<Vec<u8>>,
}

#[derive(Debug, Deserialize)]
struct TeacherFileMeta {
    teacher_spdx: Vec<String>,
    count: u32,
}

#[derive(Debug, Deserialize)]
struct TeacherRecHeader {
    sample_id: String,
    depth_w: u32,
    depth_h: u32,
    has_depth: bool,
    has_fg: bool,
    has_face: bool,
    has_eye: bool,
}

/// Reads an optional `AFDTCH01` (`.afdt`) teacher overlay. Fails closed on
/// unapproved teacher SPDX (`Err(DataError::UnapprovedLicense)`); returns
/// `Ok(Err(msg))` on truncated/corrupt overlay bytes so `build` can skip it
/// cleanly with `SkipReason::CorruptTeacherOverlay`.
pub fn read_teacher_overlay(
    path: &Path,
) -> DataResult<Result<HashMap<String, TeacherEntry>, String>> {
    let f = match File::open(path) {
        Ok(f) => f,
        Err(e) => return Ok(Err(e.to_string())),
    };
    let mut dec = match zstd::Decoder::new(BufReader::with_capacity(1 << 19, f)) {
        Ok(d) => d,
        Err(e) => return Ok(Err(e.to_string())),
    };
    let mut magic = [0u8; 8];
    if let Err(e) = dec.read_exact(&mut magic) {
        return Ok(Err(e.to_string()));
    }
    if &magic != TEACHER_MAGIC {
        return Ok(Err("bad AFDTCH01 magic".to_string()));
    }
    let mut mlb = [0u8; 4];
    if let Err(e) = dec.read_exact(&mut mlb) {
        return Ok(Err(e.to_string()));
    }
    let mlen = u32::from_le_bytes(mlb) as usize;
    if mlen == 0 || mlen > (1 << 20) {
        return Ok(Err(format!("bad teacher meta len {mlen}")));
    }
    let mut mb = vec![0u8; mlen];
    if let Err(e) = dec.read_exact(&mut mb) {
        return Ok(Err(e.to_string()));
    }
    let meta: TeacherFileMeta = match serde_json::from_slice(&mb) {
        Ok(m) => m,
        Err(e) => return Ok(Err(e.to_string())),
    };
    if meta.teacher_spdx.is_empty() {
        return Err(DataError::UnapprovedLicense {
            subject: format!("teacher_overlay:{}", path.display()),
            license: String::new(),
        });
    }
    for spdx in &meta.teacher_spdx {
        SpdxLicense::parse_strict(&format!("teacher_overlay:{}", path.display()), spdx)?;
    }

    let mut map = HashMap::with_capacity(meta.count as usize);
    for _ in 0..meta.count {
        let mut lb = [0u8; 4];
        if let Err(e) = dec.read_exact(&mut lb) {
            return Ok(Err(e.to_string()));
        }
        let hlen = u32::from_le_bytes(lb) as usize;
        if hlen == 0 || hlen > (1 << 16) {
            return Ok(Err(format!("bad teacher rec len {hlen}")));
        }
        let mut hb = vec![0u8; hlen];
        if let Err(e) = dec.read_exact(&mut hb) {
            return Ok(Err(e.to_string()));
        }
        let rh: TeacherRecHeader = match serde_json::from_slice(&hb) {
            Ok(h) => h,
            Err(e) => return Ok(Err(e.to_string())),
        };
        let (dw, dh) = (rh.depth_w as usize, rh.depth_h as usize);
        let depth_m = if rh.has_depth {
            if dw == 0 || dh == 0 || dw > 2048 || dh > 2048 {
                return Ok(Err("invalid teacher depth dims".to_string()));
            }
            match read_f16_as_f32(&mut dec, dw * dh, 1.0) {
                Ok(v) => Some(v),
                Err(e) => return Ok(Err(e.to_string())),
            }
        } else {
            None
        };
        let mut read_m = |on: bool| -> Result<Option<Vec<u8>>, String> {
            if !on {
                return Ok(None);
            }
            let mut m = vec![0u8; MASK_W * MASK_H];
            dec.read_exact(&mut m).map_err(|e| e.to_string())?;
            Ok(Some(m))
        };
        let fg_mask = match read_m(rh.has_fg) {
            Ok(m) => m,
            Err(e) => return Ok(Err(e)),
        };
        let face_mask = match read_m(rh.has_face) {
            Ok(m) => m,
            Err(e) => return Ok(Err(e)),
        };
        let eye_mask = match read_m(rh.has_eye) {
            Ok(m) => m,
            Err(e) => return Ok(Err(e)),
        };
        map.insert(
            rh.sample_id,
            TeacherEntry {
                depth_w: dw,
                depth_h: dh,
                depth_m,
                fg_mask,
                face_mask,
                eye_mask,
            },
        );
    }
    Ok(Ok(map))
}
