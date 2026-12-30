//! Minimal, `#![forbid(unsafe_code)]`, zero-dependency streaming PKWARE Store-mode (`method = 0`)
//! ZIP archive writer and central-directory reader (`wasm32`-clean).
//!
//! Used by `wasm/fujifilm-x-half` and `web/` (Step 3 Tier-1 mandatory `x.5-backup-<YYYYMMDD>-<fp8>.zip`
//! export and Step 3/5 backup `.zip` re-import, `SPEC.md` §8.2.1, §8.4) so multi-hundred-megabyte
//! archives containing all 21 `HDR3` files, `NAND/FW1.BIN`, `MTD/*.bin`, `backup-manifest.json`,
//! and `recovery/firmware.brn` stream with `< 64 KiB` of internal metadata state and exact IEEE
//! 802.3 CRC-32 verification. Emits plain ZIP 2.0 headers when sizes/offsets fit in 32 bits and
//! promotes seamlessly to ZIP64 (APPNOTE 6.3 §4.5.3) when any entry or archive exceeds `4 GiB - 1`.

use serde::{Deserialize, Serialize};

use super::error::{Result, X5Error};

const SIG_LOCAL_FILE_HEADER: u32 = 0x0403_4B50;
const SIG_CENTRAL_DIR_HEADER: u32 = 0x0201_4B50;
const SIG_EOCD: u32 = 0x0605_4B50;
const SIG_ZIP64_EOCD: u32 = 0x0606_4B50;
const SIG_ZIP64_EOCD_LOCATOR: u32 = 0x0706_4B50;

const VERSION_NEEDED_STORE: u16 = 20; // PKZIP 2.0
const VERSION_NEEDED_ZIP64: u16 = 45; // PKZIP 4.5 (ZIP64)
const VERSION_MADE_BY_UNIX_20: u16 = (3 << 8) | 20;
const VERSION_MADE_BY_UNIX_45: u16 = (3 << 8) | 45;
const GPBF_UTF8: u16 = 1 << 11;
const GPBF_DATA_DESCRIPTOR: u16 = 1 << 3;
const GPBF_ENCRYPTED: u16 = 1 << 0;
const METHOD_STORE: u16 = 0;
const ZIP64_EXTRA_HEADER_ID: u16 = 0x0001;
const U32_ZIP64_SENTINEL: u32 = 0xFFFF_FFFF;
const U16_ZIP64_SENTINEL: u16 = 0xFFFF;

/// Deterministic MS-DOS timestamp (`2026-01-01 00:00:00`) + Unix regular-file mode `0o100644`.
const DOS_FIXED_TIME: u16 = 0x0000;
const DOS_FIXED_DATE: u16 = ((2026 - 1980) << 9) | (1 << 5) | 1;
const UNIX_FILE_EXT_ATTRS: u32 = 0o100_644 << 16;

/// Maximum relative archive entry path length (well within `u16::MAX` and cross-OS limits).
pub const MAX_ZIP_ENTRY_PATH_LEN: usize = 255;

/// Compile-time IEEE 802.3 CRC-32 lookup table (reflected polynomial `0xEDB8_8320`).
const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut bit = 0;
        while bit < 8 {
            c = if (c & 1) != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            bit += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

/// Streaming IEEE 802.3 CRC-32 accumulator used by PKWARE ZIP headers.
#[derive(Debug, Clone, Copy)]
pub struct Crc32Hasher {
    state: u32,
}

impl Default for Crc32Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Crc32Hasher {
    pub const fn new() -> Self {
        Self { state: 0xFFFF_FFFF }
    }

    pub fn update(&mut self, bytes: &[u8]) {
        let mut s = self.state;
        for &b in bytes {
            let idx = ((s ^ (b as u32)) & 0xFF) as usize;
            s = CRC32_TABLE[idx] ^ (s >> 8);
        }
        self.state = s;
    }

    pub const fn finalize(self) -> u32 {
        self.state ^ 0xFFFF_FFFF
    }
}

/// Compute the IEEE 802.3 CRC-32 of an in-memory slice.
pub fn crc32_bytes(bytes: &[u8]) -> u32 {
    let mut h = Crc32Hasher::new();
    h.update(bytes);
    h.finalize()
}

/// Validate a safe, normalized relative archive path (rejects empty paths, leading/trailing `/`,
/// backslashes, `:` drive prefixes, `.` / `..` segments, control characters, and `> 255` B).
pub fn validate_zip_entry_path(path: &str) -> Result<()> {
    if path.is_empty() || path.len() > MAX_ZIP_ENTRY_PATH_LEN {
        return Err(X5Error::BackupManifestInvalid(format!(
            "ZIP entry path length {} outside 1..={MAX_ZIP_ENTRY_PATH_LEN}",
            path.len()
        )));
    }
    if path.starts_with('/') || path.ends_with('/') || path.contains('\\') || path.contains(':') {
        return Err(X5Error::BackupManifestInvalid(
            "ZIP entry path must be a relative forward-slash file path without drive prefix"
                .to_string(),
        ));
    }
    if path.bytes().any(|b| b < 0x20 || b == 0x7F) {
        return Err(X5Error::BackupManifestInvalid(
            "ZIP entry path contains control characters".to_string(),
        ));
    }
    for seg in path.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(X5Error::BackupManifestInvalid(
                "ZIP entry path contains empty, '.', or '..' segment".to_string(),
            ));
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct RecordedEntry {
    path: String,
    crc32: u32,
    size: u64,
    local_header_offset: u64,
    local_zip64: bool,
}

#[derive(Debug, Clone)]
struct ActiveEntry {
    path: String,
    expected_crc32: u32,
    expected_size: u64,
    written: u64,
    crc: Crc32Hasher,
    local_header_offset: u64,
    local_zip64: bool,
}

/// Streaming Store-mode (`compression = 0`) ZIP archive writer with exact CRC-32 enforcement.
///
/// The writer emits only the compact Local File Header on [`Self::begin_entry`] and the Central
/// Directory + EOCD trailer on [`Self::finish`]; callers stream each entry's raw payload chunks
/// straight to their output sink while feeding [`Self::update_entry`] to validate exact byte count
/// and CRC-32 without copying multi-megabyte payloads through an intermediate archive buffer.
#[derive(Debug, Default)]
pub struct StoreZipWriter {
    offset: u64,
    entries: Vec<RecordedEntry>,
    active: Option<ActiveEntry>,
}

impl StoreZipWriter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of completed entries recorded so far.
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// Total archive bytes committed so far (local headers + streamed payload bytes).
    pub const fn bytes_written(&self) -> u64 {
        self.offset
    }

    /// Begin a stored file entry with precomputed `size` and IEEE 802.3 `crc32`, returning the
    /// exact Local File Header bytes to write before the entry's raw payload.
    pub fn begin_entry(&mut self, path: &str, size: u64, crc32: u32) -> Result<Vec<u8>> {
        if self.active.is_some() {
            return Err(X5Error::BackupManifestInvalid(
                "cannot begin a new ZIP entry before finishing the active entry".to_string(),
            ));
        }
        validate_zip_entry_path(path)?;
        if self.entries.iter().any(|e| e.path == path) {
            return Err(X5Error::BackupManifestInvalid(format!(
                "duplicate ZIP entry path: {path}"
            )));
        }

        let name_bytes = path.as_bytes();
        let local_zip64 = size >= U32_ZIP64_SENTINEL as u64;
        let extra_len: u16 = if local_zip64 { 20 } else { 0 };
        let version_needed = if local_zip64 {
            VERSION_NEEDED_ZIP64
        } else {
            VERSION_NEEDED_STORE
        };
        let size_u32 = if local_zip64 {
            U32_ZIP64_SENTINEL
        } else {
            size as u32
        };

        let mut hdr = Vec::with_capacity(30 + name_bytes.len() + extra_len as usize);
        hdr.extend_from_slice(&SIG_LOCAL_FILE_HEADER.to_le_bytes());
        hdr.extend_from_slice(&version_needed.to_le_bytes());
        hdr.extend_from_slice(&GPBF_UTF8.to_le_bytes());
        hdr.extend_from_slice(&METHOD_STORE.to_le_bytes());
        hdr.extend_from_slice(&DOS_FIXED_TIME.to_le_bytes());
        hdr.extend_from_slice(&DOS_FIXED_DATE.to_le_bytes());
        hdr.extend_from_slice(&crc32.to_le_bytes());
        hdr.extend_from_slice(&size_u32.to_le_bytes()); // compressed size
        hdr.extend_from_slice(&size_u32.to_le_bytes()); // uncompressed size
        hdr.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        hdr.extend_from_slice(&extra_len.to_le_bytes());
        hdr.extend_from_slice(name_bytes);
        if local_zip64 {
            hdr.extend_from_slice(&ZIP64_EXTRA_HEADER_ID.to_le_bytes());
            hdr.extend_from_slice(&16u16.to_le_bytes());
            hdr.extend_from_slice(&size.to_le_bytes()); // uncompressed
            hdr.extend_from_slice(&size.to_le_bytes()); // compressed
        }

        let local_header_offset = self.offset;
        self.offset = self.offset.checked_add(hdr.len() as u64).ok_or_else(|| {
            X5Error::BackupManifestInvalid("ZIP archive offset overflow".to_string())
        })?;
        self.active = Some(ActiveEntry {
            path: path.to_string(),
            expected_crc32: crc32,
            expected_size: size,
            written: 0,
            crc: Crc32Hasher::new(),
            local_header_offset,
            local_zip64,
        });
        Ok(hdr)
    }

    /// Observe the next raw payload chunk written for the active entry.
    pub fn update_entry(&mut self, chunk: &[u8]) -> Result<()> {
        let Some(active) = self.active.as_mut() else {
            return Err(X5Error::BackupManifestInvalid(
                "update_entry called with no active ZIP entry".to_string(),
            ));
        };
        let next = active
            .written
            .checked_add(chunk.len() as u64)
            .ok_or_else(|| {
                X5Error::BackupManifestInvalid("ZIP entry byte count overflow".to_string())
            })?;
        if next > active.expected_size {
            return Err(X5Error::BackupManifestInvalid(format!(
                "ZIP entry {} exceeded declared size {} (got >= {next})",
                active.path, active.expected_size
            )));
        }
        active.crc.update(chunk);
        active.written = next;
        self.offset = self.offset.checked_add(chunk.len() as u64).ok_or_else(|| {
            X5Error::BackupManifestInvalid("ZIP archive offset overflow".to_string())
        })?;
        Ok(())
    }

    /// Seal the active entry, asserting exact byte count and CRC-32 match against its header.
    pub fn end_entry(&mut self) -> Result<()> {
        let Some(active) = self.active.take() else {
            return Err(X5Error::BackupManifestInvalid(
                "end_entry called with no active ZIP entry".to_string(),
            ));
        };
        if active.written != active.expected_size {
            return Err(X5Error::BackupManifestInvalid(format!(
                "ZIP entry {} size mismatch: declared {}, wrote {}",
                active.path, active.expected_size, active.written
            )));
        }
        let actual_crc = active.crc.finalize();
        if actual_crc != active.expected_crc32 {
            return Err(X5Error::BackupManifestInvalid(format!(
                "ZIP entry {} CRC-32 mismatch: declared 0x{:08x}, wrote 0x{:08x}",
                active.path, active.expected_crc32, actual_crc
            )));
        }
        self.entries.push(RecordedEntry {
            path: active.path,
            crc32: actual_crc,
            size: active.expected_size,
            local_header_offset: active.local_header_offset,
            local_zip64: active.local_zip64,
        });
        Ok(())
    }

    /// Convenience helper for an in-memory entry: returns Local File Header concatenated with
    /// `data` in a single buffer.
    pub fn add_bytes(&mut self, path: &str, data: &[u8]) -> Result<Vec<u8>> {
        let crc = crc32_bytes(data);
        let mut out = self.begin_entry(path, data.len() as u64, crc)?;
        self.update_entry(data)?;
        self.end_entry()?;
        out.extend_from_slice(data);
        Ok(out)
    }

    /// Emit the Central Directory, optional ZIP64 EOCD + locator, and standard EOCD trailer.
    pub fn finish(self) -> Result<Vec<u8>> {
        if self.active.is_some() {
            return Err(X5Error::BackupManifestInvalid(
                "cannot finish ZIP archive while an entry is still open".to_string(),
            ));
        }
        let cd_offset = self.offset;
        let mut trailer = Vec::with_capacity(self.entries.len() * 80 + 120);
        let mut any_zip64 = false;

        for entry in &self.entries {
            let name_bytes = entry.path.as_bytes();
            let need_size64 = entry.local_zip64 || entry.size >= U32_ZIP64_SENTINEL as u64;
            let need_off64 = entry.local_header_offset >= U32_ZIP64_SENTINEL as u64;
            let entry_zip64 = need_size64 || need_off64;
            any_zip64 |= entry_zip64;

            let mut extra = Vec::with_capacity(28);
            if entry_zip64 {
                let data_len: u16 =
                    (if need_size64 { 16 } else { 0 }) + (if need_off64 { 8 } else { 0 });
                extra.extend_from_slice(&ZIP64_EXTRA_HEADER_ID.to_le_bytes());
                extra.extend_from_slice(&data_len.to_le_bytes());
                if need_size64 {
                    extra.extend_from_slice(&entry.size.to_le_bytes());
                    extra.extend_from_slice(&entry.size.to_le_bytes());
                }
                if need_off64 {
                    extra.extend_from_slice(&entry.local_header_offset.to_le_bytes());
                }
            }

            let (made_by, needed) = if entry_zip64 {
                (VERSION_MADE_BY_UNIX_45, VERSION_NEEDED_ZIP64)
            } else {
                (VERSION_MADE_BY_UNIX_20, VERSION_NEEDED_STORE)
            };
            let size_u32 = if need_size64 {
                U32_ZIP64_SENTINEL
            } else {
                entry.size as u32
            };
            let off_u32 = if need_off64 {
                U32_ZIP64_SENTINEL
            } else {
                entry.local_header_offset as u32
            };

            trailer.extend_from_slice(&SIG_CENTRAL_DIR_HEADER.to_le_bytes());
            trailer.extend_from_slice(&made_by.to_le_bytes());
            trailer.extend_from_slice(&needed.to_le_bytes());
            trailer.extend_from_slice(&GPBF_UTF8.to_le_bytes());
            trailer.extend_from_slice(&METHOD_STORE.to_le_bytes());
            trailer.extend_from_slice(&DOS_FIXED_TIME.to_le_bytes());
            trailer.extend_from_slice(&DOS_FIXED_DATE.to_le_bytes());
            trailer.extend_from_slice(&entry.crc32.to_le_bytes());
            trailer.extend_from_slice(&size_u32.to_le_bytes());
            trailer.extend_from_slice(&size_u32.to_le_bytes());
            trailer.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            trailer.extend_from_slice(&(extra.len() as u16).to_le_bytes());
            trailer.extend_from_slice(&0u16.to_le_bytes()); // file comment length
            trailer.extend_from_slice(&0u16.to_le_bytes()); // disk number start
            trailer.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
            trailer.extend_from_slice(&UNIX_FILE_EXT_ATTRS.to_le_bytes());
            trailer.extend_from_slice(&off_u32.to_le_bytes());
            trailer.extend_from_slice(name_bytes);
            trailer.extend_from_slice(&extra);
        }

        let cd_size = trailer.len() as u64;
        let entry_count = self.entries.len() as u64;
        let need_zip64_eocd = any_zip64
            || entry_count >= U16_ZIP64_SENTINEL as u64
            || cd_size >= U32_ZIP64_SENTINEL as u64
            || cd_offset >= U32_ZIP64_SENTINEL as u64;

        if need_zip64_eocd {
            let zip64_eocd_offset = cd_offset.checked_add(cd_size).ok_or_else(|| {
                X5Error::BackupManifestInvalid("ZIP64 EOCD offset overflow".to_string())
            })?;
            // ZIP64 End of Central Directory Record (56 B total, 44 B trailing).
            trailer.extend_from_slice(&SIG_ZIP64_EOCD.to_le_bytes());
            trailer.extend_from_slice(&44u64.to_le_bytes());
            trailer.extend_from_slice(&VERSION_MADE_BY_UNIX_45.to_le_bytes());
            trailer.extend_from_slice(&VERSION_NEEDED_ZIP64.to_le_bytes());
            trailer.extend_from_slice(&0u32.to_le_bytes()); // disk number
            trailer.extend_from_slice(&0u32.to_le_bytes()); // CD start disk
            trailer.extend_from_slice(&entry_count.to_le_bytes());
            trailer.extend_from_slice(&entry_count.to_le_bytes());
            trailer.extend_from_slice(&cd_size.to_le_bytes());
            trailer.extend_from_slice(&cd_offset.to_le_bytes());

            // ZIP64 End of Central Directory Locator (20 B).
            trailer.extend_from_slice(&SIG_ZIP64_EOCD_LOCATOR.to_le_bytes());
            trailer.extend_from_slice(&0u32.to_le_bytes()); // disk with ZIP64 EOCD
            trailer.extend_from_slice(&zip64_eocd_offset.to_le_bytes());
            trailer.extend_from_slice(&1u32.to_le_bytes()); // total disks
        }

        let eocd_entries = if entry_count >= U16_ZIP64_SENTINEL as u64 {
            U16_ZIP64_SENTINEL
        } else {
            entry_count as u16
        };
        let eocd_cd_size = if cd_size >= U32_ZIP64_SENTINEL as u64 {
            U32_ZIP64_SENTINEL
        } else {
            cd_size as u32
        };
        let eocd_cd_offset = if cd_offset >= U32_ZIP64_SENTINEL as u64 {
            U32_ZIP64_SENTINEL
        } else {
            cd_offset as u32
        };

        // End of Central Directory Record (22 B).
        trailer.extend_from_slice(&SIG_EOCD.to_le_bytes());
        trailer.extend_from_slice(&0u16.to_le_bytes()); // disk number
        trailer.extend_from_slice(&0u16.to_le_bytes()); // CD start disk
        trailer.extend_from_slice(&eocd_entries.to_le_bytes());
        trailer.extend_from_slice(&eocd_entries.to_le_bytes());
        trailer.extend_from_slice(&eocd_cd_size.to_le_bytes());
        trailer.extend_from_slice(&eocd_cd_offset.to_le_bytes());
        trailer.extend_from_slice(&0u16.to_le_bytes()); // comment length

        Ok(trailer)
    }
}

/// Located Central Directory bounds within a ZIP file (supports standard ZIP and ZIP64).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZipCentralDirectorySpan {
    pub entry_count: u64,
    pub cd_offset: u64,
    pub cd_size: u64,
}

/// One validated file entry parsed from a ZIP Central Directory (for random-access `File.slice`
/// re-import of `x.5-backup-*.zip` without loading multi-hundred-megabyte archives into memory).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZipCentralEntry {
    pub path: String,
    pub compression_method: u16,
    pub crc32: u32,
    pub compressed_size: u64,
    pub uncompressed_size: u64,
    pub local_header_offset: u64,
}

fn read_u16_le(buf: &[u8], off: usize) -> Option<u16> {
    let b = buf.get(off..off + 2)?;
    Some(u16::from_le_bytes([b[0], b[1]]))
}

fn read_u32_le(buf: &[u8], off: usize) -> Option<u32> {
    let b = buf.get(off..off + 4)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_u64_le(buf: &[u8], off: usize) -> Option<u64> {
    let b = buf.get(off..off + 8)?;
    Some(u64::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

/// Locate the Central Directory from the trailing bytes of a ZIP archive (pass the last
/// `min(total_size, 65_636)` bytes and the full `total_size`).
pub fn locate_zip_central_directory(
    tail: &[u8],
    total_size: u64,
) -> Result<ZipCentralDirectorySpan> {
    if tail.len() < 22 || (tail.len() as u64) > total_size {
        return Err(X5Error::BackupManifestInvalid(
            "file is too small to be a valid ZIP archive".to_string(),
        ));
    }
    let tail_start = total_size - (tail.len() as u64);

    // Search backwards for EOCD whose declared comment length terminates exactly at EOF.
    let min_pos = tail.len().saturating_sub(22 + 65_535);
    let mut eocd_pos = None;
    for pos in (min_pos..=tail.len() - 22).rev() {
        if read_u32_le(tail, pos) == Some(SIG_EOCD) {
            let comment_len = read_u16_le(tail, pos + 20).unwrap_or(0) as usize;
            if pos + 22 + comment_len == tail.len() {
                eocd_pos = Some(pos);
                break;
            }
        }
    }
    let Some(pos) = eocd_pos else {
        return Err(X5Error::BackupManifestInvalid(
            "missing ZIP End of Central Directory record".to_string(),
        ));
    };

    let disk = read_u16_le(tail, pos + 4).unwrap_or(1);
    let cd_disk = read_u16_le(tail, pos + 6).unwrap_or(1);
    if disk != 0 || cd_disk != 0 {
        return Err(X5Error::BackupManifestInvalid(
            "multi-disk ZIP archives are not supported".to_string(),
        ));
    }

    let mut entry_count = read_u16_le(tail, pos + 10).unwrap_or(0) as u64;
    let mut cd_size = read_u32_le(tail, pos + 12).unwrap_or(0) as u64;
    let mut cd_offset = read_u32_le(tail, pos + 16).unwrap_or(0) as u64;

    // Check for preceding ZIP64 EOCD Locator (20 B immediately before EOCD).
    if pos >= 20 && read_u32_le(tail, pos - 20) == Some(SIG_ZIP64_EOCD_LOCATOR) {
        let z64_disk = read_u32_le(tail, pos - 16).unwrap_or(1);
        let z64_offset = read_u64_le(tail, pos - 12).unwrap_or(u64::MAX);
        let total_disks = read_u32_le(tail, pos - 4).unwrap_or(0);
        if z64_disk != 0 || total_disks > 1 {
            return Err(X5Error::BackupManifestInvalid(
                "multi-disk ZIP64 archives are not supported".to_string(),
            ));
        }
        if z64_offset < tail_start {
            return Err(X5Error::BackupManifestInvalid(
                "ZIP64 EOCD record lies outside inspected archive tail".to_string(),
            ));
        }
        let zpos = (z64_offset - tail_start) as usize;
        if zpos + 56 > pos - 20 || read_u32_le(tail, zpos) != Some(SIG_ZIP64_EOCD) {
            return Err(X5Error::BackupManifestInvalid(
                "corrupt ZIP64 End of Central Directory record".to_string(),
            ));
        }
        entry_count = read_u64_le(tail, zpos + 32).unwrap_or(0);
        cd_size = read_u64_le(tail, zpos + 40).unwrap_or(0);
        cd_offset = read_u64_le(tail, zpos + 48).unwrap_or(0);
    }

    let cd_end = cd_offset.checked_add(cd_size).ok_or_else(|| {
        X5Error::BackupManifestInvalid("ZIP central directory bounds overflow".to_string())
    })?;
    let eocd_abs = tail_start + pos as u64;
    if cd_end > eocd_abs {
        return Err(X5Error::BackupManifestInvalid(
            "ZIP central directory extends past EOCD".to_string(),
        ));
    }

    Ok(ZipCentralDirectorySpan {
        entry_count,
        cd_offset,
        cd_size,
    })
}

/// Hard cap on entries accepted when re-importing a backup ZIP (`x.5` backups contain `< 64`).
const MAX_IMPORT_ZIP_ENTRIES: u64 = 1_024;

/// Parse and validate all file entries in a ZIP Central Directory slice (ignores directory-only
/// entries ending in `/`, rejects zip-slip paths, encrypted entries, and duplicate paths).
pub fn parse_zip_central_directory(
    cd_bytes: &[u8],
    expected_entries: u64,
    archive_size: u64,
) -> Result<Vec<ZipCentralEntry>> {
    if expected_entries > MAX_IMPORT_ZIP_ENTRIES {
        return Err(X5Error::BackupManifestInvalid(format!(
            "ZIP archive contains {expected_entries} entries (max {MAX_IMPORT_ZIP_ENTRIES})"
        )));
    }
    let mut out = Vec::with_capacity(expected_entries as usize);
    let mut cur = 0usize;
    let mut seen_records = 0u64;

    while cur < cd_bytes.len() {
        if cur + 46 > cd_bytes.len() || read_u32_le(cd_bytes, cur) != Some(SIG_CENTRAL_DIR_HEADER) {
            return Err(X5Error::BackupManifestInvalid(
                "corrupt ZIP Central Directory header".to_string(),
            ));
        }
        let flags = read_u16_le(cd_bytes, cur + 8).unwrap_or(0);
        if (flags & GPBF_ENCRYPTED) != 0 {
            return Err(X5Error::BackupManifestInvalid(
                "encrypted ZIP entries are not supported".to_string(),
            ));
        }
        let method = read_u16_le(cd_bytes, cur + 10).unwrap_or(0);
        let crc32 = read_u32_le(cd_bytes, cur + 16).unwrap_or(0);
        let comp32 = read_u32_le(cd_bytes, cur + 20).unwrap_or(0);
        let uncomp32 = read_u32_le(cd_bytes, cur + 24).unwrap_or(0);
        let name_len = read_u16_le(cd_bytes, cur + 28).unwrap_or(0) as usize;
        let extra_len = read_u16_le(cd_bytes, cur + 30).unwrap_or(0) as usize;
        let comment_len = read_u16_le(cd_bytes, cur + 32).unwrap_or(0) as usize;
        let off32 = read_u32_le(cd_bytes, cur + 42).unwrap_or(0);

        let name_start = cur + 46;
        let extra_start = name_start.checked_add(name_len).ok_or_else(|| {
            X5Error::BackupManifestInvalid("ZIP entry header overflow".to_string())
        })?;
        let comment_start = extra_start.checked_add(extra_len).ok_or_else(|| {
            X5Error::BackupManifestInvalid("ZIP entry extra overflow".to_string())
        })?;
        let next = comment_start.checked_add(comment_len).ok_or_else(|| {
            X5Error::BackupManifestInvalid("ZIP entry comment overflow".to_string())
        })?;
        if next > cd_bytes.len() {
            return Err(X5Error::BackupManifestInvalid(
                "truncated ZIP Central Directory entry".to_string(),
            ));
        }

        let name = core::str::from_utf8(&cd_bytes[name_start..extra_start])
            .map_err(|_| {
                X5Error::BackupManifestInvalid("ZIP entry name is not valid UTF-8".to_string())
            })?
            .to_string();

        let mut uncompressed_size = uncomp32 as u64;
        let mut compressed_size = comp32 as u64;
        let mut local_header_offset = off32 as u64;

        if uncomp32 == U32_ZIP64_SENTINEL
            || comp32 == U32_ZIP64_SENTINEL
            || off32 == U32_ZIP64_SENTINEL
        {
            parse_zip64_extra(
                &cd_bytes[extra_start..comment_start],
                uncomp32 == U32_ZIP64_SENTINEL,
                comp32 == U32_ZIP64_SENTINEL,
                off32 == U32_ZIP64_SENTINEL,
                &mut uncompressed_size,
                &mut compressed_size,
                &mut local_header_offset,
            )?;
        }

        seen_records += 1;
        cur = next;

        // Skip pure directory markers after checking they contain no traversal segments.
        if let Some(dir_trimmed) = name.strip_suffix('/') {
            if !dir_trimmed.is_empty() {
                validate_zip_entry_path(dir_trimmed)?;
            }
            continue;
        }

        validate_zip_entry_path(&name)?;
        if out.iter().any(|prev: &ZipCentralEntry| prev.path == name) {
            return Err(X5Error::BackupManifestInvalid(format!(
                "duplicate ZIP entry path in archive: {name}"
            )));
        }
        if method == METHOD_STORE && compressed_size != uncompressed_size {
            return Err(X5Error::BackupManifestInvalid(format!(
                "stored ZIP entry {name} has mismatched compressed/uncompressed sizes"
            )));
        }
        let min_end = local_header_offset
            .checked_add(30)
            .and_then(|v| v.checked_add(compressed_size))
            .ok_or_else(|| {
                X5Error::BackupManifestInvalid("ZIP entry payload range overflow".to_string())
            })?;
        if min_end > archive_size {
            return Err(X5Error::BackupManifestInvalid(format!(
                "ZIP entry {name} extends past end of archive"
            )));
        }

        out.push(ZipCentralEntry {
            path: name,
            compression_method: method,
            crc32,
            compressed_size,
            uncompressed_size,
            local_header_offset,
        });
    }

    if seen_records != expected_entries {
        return Err(X5Error::BackupManifestInvalid(format!(
            "ZIP Central Directory record count {seen_records} != EOCD count {expected_entries}"
        )));
    }
    Ok(out)
}

fn parse_zip64_extra(
    extra: &[u8],
    need_uncomp: bool,
    need_comp: bool,
    need_off: bool,
    uncomp: &mut u64,
    comp: &mut u64,
    off: &mut u64,
) -> Result<()> {
    let mut pos = 0usize;
    while pos + 4 <= extra.len() {
        let header_id = read_u16_le(extra, pos).unwrap_or(0);
        let data_size = read_u16_le(extra, pos + 2).unwrap_or(0) as usize;
        let data_start = pos + 4;
        let data_end = data_start.checked_add(data_size).ok_or_else(|| {
            X5Error::BackupManifestInvalid("ZIP64 extra field overflow".to_string())
        })?;
        if data_end > extra.len() {
            return Err(X5Error::BackupManifestInvalid(
                "truncated ZIP extra field".to_string(),
            ));
        }
        if header_id == ZIP64_EXTRA_HEADER_ID {
            let mut field = data_start;
            let mut take_u64 = || -> Result<u64> {
                if field + 8 > data_end {
                    return Err(X5Error::BackupManifestInvalid(
                        "truncated ZIP64 extra field payload".to_string(),
                    ));
                }
                let v = read_u64_le(extra, field).unwrap_or(0);
                field += 8;
                Ok(v)
            };
            if need_uncomp {
                *uncomp = take_u64()?;
            }
            if need_comp {
                *comp = take_u64()?;
            }
            if need_off {
                *off = take_u64()?;
            }
            return Ok(());
        }
        pos = data_end;
    }
    Err(X5Error::BackupManifestInvalid(
        "missing required ZIP64 extra field".to_string(),
    ))
}

/// Given the first `>= 30` bytes at [`ZipCentralEntry::local_header_offset`], validate the Local
/// File Header against `entry` and return the absolute archive byte offset where payload data
/// begins (`local_header_offset + 30 + name_len + extra_len`).
pub fn resolve_zip_entry_data_offset(
    entry: &ZipCentralEntry,
    local_hdr_prefix: &[u8],
    archive_size: u64,
) -> Result<u64> {
    if local_hdr_prefix.len() < 30
        || read_u32_le(local_hdr_prefix, 0) != Some(SIG_LOCAL_FILE_HEADER)
    {
        return Err(X5Error::BackupManifestInvalid(format!(
            "corrupt ZIP Local File Header for {}",
            entry.path
        )));
    }
    let flags = read_u16_le(local_hdr_prefix, 6).unwrap_or(0);
    let method = read_u16_le(local_hdr_prefix, 8).unwrap_or(u16::MAX);
    if method != entry.compression_method {
        return Err(X5Error::BackupManifestInvalid(format!(
            "ZIP compression method mismatch in local header for {}",
            entry.path
        )));
    }
    if (flags & GPBF_DATA_DESCRIPTOR) == 0 {
        let local_crc = read_u32_le(local_hdr_prefix, 14).unwrap_or(0);
        if local_crc != entry.crc32 {
            return Err(X5Error::BackupManifestInvalid(format!(
                "ZIP local/central CRC-32 mismatch for {}",
                entry.path
            )));
        }
    }
    let name_len = read_u16_le(local_hdr_prefix, 26).unwrap_or(0) as u64;
    let extra_len = read_u16_le(local_hdr_prefix, 28).unwrap_or(0) as u64;
    let data_offset = entry
        .local_header_offset
        .checked_add(30)
        .and_then(|v| v.checked_add(name_len))
        .and_then(|v| v.checked_add(extra_len))
        .ok_or_else(|| {
            X5Error::BackupManifestInvalid("ZIP entry data offset overflow".to_string())
        })?;
    let data_end = data_offset
        .checked_add(entry.compressed_size)
        .ok_or_else(|| X5Error::BackupManifestInvalid("ZIP entry data end overflow".to_string()))?;
    if data_end > archive_size {
        return Err(X5Error::BackupManifestInvalid(format!(
            "ZIP entry {} data range exceeds archive size",
            entry.path
        )));
    }
    Ok(data_offset)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_ieee_802_3_check_vectors() {
        assert_eq!(crc32_bytes(b""), 0x0000_0000);
        assert_eq!(crc32_bytes(b"123456789"), 0xCBF4_3926);
        let mut streaming = Crc32Hasher::new();
        streaming.update(b"1234");
        streaming.update(b"56789");
        assert_eq!(streaming.finalize(), 0xCBF4_3926);
    }

    #[test]
    fn store_zip_roundtrips_multiple_entries_with_exact_crc32() {
        let mut writer = StoreZipWriter::new();
        let mut archive = Vec::new();

        let files: &[(&str, &[u8])] = &[
            ("backup-manifest.json", br#"{"schema_version":1}"#),
            ("VFS/A/RO_RES/COLD.BIN", &[0x46, 0x49, 0x46, 0x31, 0xAA]),
            ("VFS/A/RO_RES/IQ/LSCIQ.BIN", &[0x70, 0x00, 0x6F, 0xFE]),
            ("MTD/DONE", b"ok count=1 hash=md5sum\n"),
            ("MTD/empty.bin", b""),
        ];

        // Mix add_bytes and chunked begin/update/end streaming.
        for (idx, &(path, data)) in files.iter().enumerate() {
            if idx % 2 == 0 {
                archive.extend_from_slice(&writer.add_bytes(path, data).unwrap());
            } else {
                let hdr = writer
                    .begin_entry(path, data.len() as u64, crc32_bytes(data))
                    .unwrap();
                archive.extend_from_slice(&hdr);
                for chunk in data.chunks(2) {
                    writer.update_entry(chunk).unwrap();
                    archive.extend_from_slice(chunk);
                }
                writer.end_entry().unwrap();
            }
        }
        archive.extend_from_slice(&writer.finish().unwrap());

        let total = archive.len() as u64;
        let span = locate_zip_central_directory(&archive, total).unwrap();
        assert_eq!(span.entry_count, files.len() as u64);
        let cd = &archive[span.cd_offset as usize..(span.cd_offset + span.cd_size) as usize];
        let entries = parse_zip_central_directory(cd, span.entry_count, total).unwrap();
        assert_eq!(entries.len(), files.len());

        for (entry, &(expected_path, expected_data)) in entries.iter().zip(files.iter()) {
            assert_eq!(entry.path, expected_path);
            assert_eq!(entry.compression_method, 0);
            assert_eq!(entry.uncompressed_size, expected_data.len() as u64);
            let lfh = &archive
                [entry.local_header_offset as usize..entry.local_header_offset as usize + 30];
            let data_off = resolve_zip_entry_data_offset(entry, lfh, total).unwrap() as usize;
            let got = &archive[data_off..data_off + entry.compressed_size as usize];
            assert_eq!(got, expected_data);
            assert_eq!(crc32_bytes(got), entry.crc32);
        }
    }

    #[test]
    fn store_zip_rejects_traversal_duplicates_and_crc_mismatch() {
        for bad in [
            "",
            "/etc/passwd",
            "../escape.bin",
            "VFS/../../escape.bin",
            "VFS/./file.bin",
            r"VFS\A\COLD.BIN",
            "D:/COLD.BIN",
            "dir/",
            "bad\0name.bin",
        ] {
            assert!(
                validate_zip_entry_path(bad).is_err(),
                "expected {bad:?} to be rejected"
            );
        }

        let mut writer = StoreZipWriter::new();
        writer.add_bytes("a.bin", b"ok").unwrap();
        assert!(writer.add_bytes("a.bin", b"dup").is_err());

        writer
            .begin_entry("b.bin", 4, crc32_bytes(b"good"))
            .unwrap();
        writer.update_entry(b"evil").unwrap();
        assert!(writer.end_entry().is_err());
    }
}
