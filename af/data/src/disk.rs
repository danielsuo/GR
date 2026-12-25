//! Disk headroom checks, SHA-256 helpers, atomic `.part` -> rename writes, and
//! stale `.part` recovery.

use crate::error::{DataError, DataResult};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DiskStats {
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub free_pct: f64,
}

/// Queries filesystem headroom for `path` (walking up to the nearest existing ancestor).
pub fn query_disk_stats(path: &Path) -> DataResult<DiskStats> {
    let mut cur = path.to_path_buf();
    while !cur.exists() {
        if let Some(parent) = cur.parent() {
            if parent.as_os_str().is_empty() {
                cur = PathBuf::from(".");
                break;
            }
            cur = parent.to_path_buf();
        } else {
            cur = PathBuf::from(".");
            break;
        }
    }
    let total = fs2::total_space(&cur).map_err(|e| DataError::io(&cur, e))?;
    let avail = fs2::available_space(&cur).map_err(|e| DataError::io(&cur, e))?;
    let free_pct = if total == 0 {
        0.0
    } else {
        (avail as f64 / total as f64) * 100.0
    };
    Ok(DiskStats {
        total_bytes: total,
        available_bytes: avail,
        free_pct,
    })
}

/// Checks that `path` has at least `min_free_pct` available space (after
/// optionally reserving `reserve_bytes`).
pub fn check_disk_headroom(
    path: &Path,
    min_free_pct: f64,
    reserve_bytes: u64,
) -> DataResult<DiskStats> {
    let st = query_disk_stats(path)?;
    if min_free_pct <= 0.0 {
        return Ok(st);
    }
    let after = st.available_bytes.saturating_sub(reserve_bytes);
    let after_pct = if st.total_bytes == 0 {
        0.0
    } else {
        (after as f64 / st.total_bytes as f64) * 100.0
    };
    if after_pct < min_free_pct {
        return Err(DataError::DiskHeadroom {
            path: path.to_path_buf(),
            free_pct: after_pct,
            min_free_pct,
        });
    }
    Ok(st)
}

pub fn part_path(final_path: &Path) -> PathBuf {
    let mut os = final_path.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
}

/// Atomically writes `bytes` to `final_path` via `final_path.part` + rename.
pub fn write_atomic(final_path: &Path, bytes: &[u8]) -> DataResult<()> {
    if let Some(parent) = final_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| DataError::io(parent, e))?;
        }
    }
    let tmp = part_path(final_path);
    {
        let mut f = File::create(&tmp).map_err(|e| DataError::io(&tmp, e))?;
        f.write_all(bytes).map_err(|e| DataError::io(&tmp, e))?;
        f.sync_all().map_err(|e| DataError::io(&tmp, e))?;
    }
    fs::rename(&tmp, final_path).map_err(|e| DataError::io(final_path, e))?;
    Ok(())
}

/// Atomically writes pretty-printed JSON to `final_path`.
pub fn write_json_atomic<T: Serialize>(final_path: &Path, value: &T) -> DataResult<()> {
    let mut bytes = serde_json::to_vec_pretty(value)
        .map_err(|e| DataError::json(final_path.display().to_string(), e))?;
    bytes.push(b'\n');
    write_atomic(final_path, &bytes)
}

/// Computes lowercase hex SHA-256 of a byte slice.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex::encode(h.finalize())
}

/// Computes raw 32-byte SHA-256 of a byte slice.
pub fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().into()
}

/// Streams a file to compute `(lowercase_hex_sha256, byte_len)`.
pub fn sha256_file(path: &Path) -> DataResult<(String, u64)> {
    let f = File::open(path).map_err(|e| DataError::io(path, e))?;
    let mut r = BufReader::with_capacity(1 << 20, f);
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut total = 0u64;
    loop {
        let n = r.read(&mut buf).map_err(|e| DataError::io(path, e))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        total += n as u64;
    }
    Ok((hex::encode(h.finalize()), total))
}

/// Recursively removes stale `*.part` files under `dir`, returning count removed.
pub fn remove_stale_parts(dir: &Path) -> u64 {
    if !dir.exists() {
        return 0;
    }
    let mut removed = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(rd) = fs::read_dir(&cur) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if let Ok(ft) = entry.file_type() {
                if ft.is_dir() {
                    stack.push(p);
                } else if ft.is_file()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.ends_with(".part"))
                    && fs::remove_file(&p).is_ok()
                {
                    removed += 1;
                }
            }
        }
    }
    removed
}

/// Recursively computes total bytes of regular files under `dir`.
pub fn dir_size_bytes(dir: &Path) -> u64 {
    if !dir.exists() {
        return 0;
    }
    let mut total = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(rd) = fs::read_dir(&cur) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if let Ok(md) = entry.metadata() {
                if md.is_dir() {
                    stack.push(p);
                } else if md.is_file() {
                    total = total.saturating_add(md.len());
                }
            }
        }
    }
    total
}

/// Safely joins an untrusted relative archive path under `root`, rejecting
/// absolute paths, `..`, and Windows separators.
pub fn safe_join(root: &Path, rel: &str) -> Option<PathBuf> {
    if rel.is_empty() || rel.starts_with('/') || rel.contains('\\') {
        return None;
    }
    let mut out = root.to_path_buf();
    for seg in rel.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return None;
        }
        out.push(seg);
    }
    Some(out)
}
