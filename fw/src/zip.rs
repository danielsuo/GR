//! Minimal, bounded, pure-Rust ZIP reader (Store + DEFLATE) and deterministic
//! Store-mode ZIP writer built on `flate2` (`rust_backend`) and `crc32fast`.

use crate::error::InstallerError;
use flate2::read::DeflateDecoder;
use std::io::Read;

const LOCAL_FILE_SIG: u32 = 0x0403_4b50;
const CENTRAL_DIR_SIG: u32 = 0x0201_4b50;
const EOCD_SIG: u32 = 0x0605_4b50;
const EOCD_MIN_LEN: usize = 22;
const MAX_EOCD_COMMENT: usize = 65_535;
const MAX_ZIP_ENTRIES: usize = 256;
const METHOD_STORE: u16 = 0;
const METHOD_DEFLATE: u16 = 8;
const FLAG_ENCRYPTED: u16 = 1 << 0;
const FLAG_UTF8: u16 = 1 << 11;
// Fixed deterministic MS-DOS timestamp: 2026-01-01 00:00:00.
const FIXED_DOS_TIME: u16 = 0x0000;
const FIXED_DOS_DATE: u16 = ((2026 - 1980) << 9) | (1 << 5) | 1;

/// Returns `true` if `data` begins with a standard PKZIP signature.
pub fn looks_like_zip(data: &[u8]) -> bool {
    data.len() >= 4
        && (data.starts_with(b"PK\x03\x04")
            || data.starts_with(b"PK\x05\x06")
            || data.starts_with(b"PK\x07\x08"))
}

/// Validated metadata for a single entry in a ZIP central directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZipEntryMeta {
    pub name: String,
    pub method: u16,
    pub crc32: u32,
    pub compressed_size: usize,
    pub uncompressed_size: usize,
    pub local_header_offset: usize,
    pub is_dir: bool,
}

fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

/// Validates a relative POSIX path used inside ZIP archives and SD staging packs.
pub fn validate_rel_path(path: &str) -> Result<(), InstallerError> {
    if path.is_empty() || path.len() > 255 {
        return Err(InstallerError::SdPathInvalid(
            "path must be 1..=255 bytes".to_owned(),
        ));
    }
    if path.starts_with('/') || path.contains('\\') || path.contains('\0') || path.contains(':') {
        return Err(InstallerError::SdPathInvalid(path.to_owned()));
    }
    for seg in path.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(InstallerError::SdPathInvalid(path.to_owned()));
        }
        if seg.bytes().any(|b| b < 0x20 || b == 0x7f) {
            return Err(InstallerError::SdPathInvalid(path.to_owned()));
        }
    }
    Ok(())
}

/// Lists and validates all entries from the ZIP central directory.
pub fn list_zip_entries(data: &[u8]) -> Result<Vec<ZipEntryMeta>, InstallerError> {
    if data.len() < EOCD_MIN_LEN {
        return Err(InstallerError::ZipInvalid(
            "archive shorter than 22-byte EOCD".to_owned(),
        ));
    }
    let search_start = data.len().saturating_sub(EOCD_MIN_LEN + MAX_EOCD_COMMENT);
    let mut eocd_off = None;
    for pos in (search_start..=data.len() - EOCD_MIN_LEN).rev() {
        if read_u32_le(data, pos) == EOCD_SIG {
            let comment_len = usize::from(read_u16_le(data, pos + 20));
            if pos + EOCD_MIN_LEN + comment_len == data.len() {
                eocd_off = Some(pos);
                break;
            }
        }
    }
    let eocd = eocd_off.ok_or_else(|| {
        InstallerError::ZipInvalid("missing end-of-central-directory record".to_owned())
    })?;

    let disk_no = read_u16_le(data, eocd + 4);
    let cd_disk = read_u16_le(data, eocd + 6);
    let entries_disk = read_u16_le(data, eocd + 8);
    let entries_total = read_u16_le(data, eocd + 10);
    let cd_size_u32 = read_u32_le(data, eocd + 12);
    let cd_off_u32 = read_u32_le(data, eocd + 16);

    if disk_no != 0 || cd_disk != 0 || entries_disk != entries_total {
        return Err(InstallerError::ZipInvalid(
            "multi-disk ZIP archives are not supported".to_owned(),
        ));
    }
    if entries_total == u16::MAX || cd_size_u32 == u32::MAX || cd_off_u32 == u32::MAX {
        return Err(InstallerError::ZipInvalid(
            "ZIP64 archives are not supported".to_owned(),
        ));
    }
    let count = usize::from(entries_total);
    if count > MAX_ZIP_ENTRIES {
        return Err(InstallerError::ZipInvalid(format!(
            "archive contains {count} entries (max {MAX_ZIP_ENTRIES})"
        )));
    }

    let cd_off = cd_off_u32 as usize;
    let cd_size = cd_size_u32 as usize;
    let cd_end = cd_off
        .checked_add(cd_size)
        .filter(|&end| end <= eocd)
        .ok_or_else(|| InstallerError::ZipInvalid("central directory out of bounds".to_owned()))?;

    let mut entries = Vec::with_capacity(count);
    let mut cursor = cd_off;
    for _ in 0..count {
        if cd_end.saturating_sub(cursor) < 46 || read_u32_le(data, cursor) != CENTRAL_DIR_SIG {
            return Err(InstallerError::ZipInvalid(
                "truncated or malformed central directory header".to_owned(),
            ));
        }
        let version_made_by = read_u16_le(data, cursor + 4);
        let flags = read_u16_le(data, cursor + 8);
        let method = read_u16_le(data, cursor + 10);
        let crc32 = read_u32_le(data, cursor + 16);
        let comp_u32 = read_u32_le(data, cursor + 20);
        let uncomp_u32 = read_u32_le(data, cursor + 24);
        let name_len = usize::from(read_u16_le(data, cursor + 28));
        let extra_len = usize::from(read_u16_le(data, cursor + 30));
        let comment_len = usize::from(read_u16_le(data, cursor + 32));
        let ext_attrs = read_u32_le(data, cursor + 38);
        let local_off_u32 = read_u32_le(data, cursor + 42);

        if flags & FLAG_ENCRYPTED != 0 {
            return Err(InstallerError::ZipInvalid(
                "encrypted ZIP entries are not supported".to_owned(),
            ));
        }
        if comp_u32 == u32::MAX || uncomp_u32 == u32::MAX || local_off_u32 == u32::MAX {
            return Err(InstallerError::ZipInvalid(
                "ZIP64 entry sizes are not supported".to_owned(),
            ));
        }
        // Reject Unix symlinks (S_IFLNK = 0o120000).
        if (version_made_by >> 8) == 3 && ((ext_attrs >> 16) & 0o170000) == 0o120000 {
            return Err(InstallerError::ZipInvalid(
                "symlink ZIP entries are not supported".to_owned(),
            ));
        }

        let name_start = cursor + 46;
        let name_end = name_start
            .checked_add(name_len)
            .filter(|&e| e <= cd_end)
            .ok_or_else(|| InstallerError::ZipInvalid("truncated ZIP entry name".to_owned()))?;
        let next = name_end
            .checked_add(extra_len)
            .and_then(|e| e.checked_add(comment_len))
            .filter(|&e| e <= cd_end)
            .ok_or_else(|| InstallerError::ZipInvalid("truncated ZIP entry metadata".to_owned()))?;

        let raw_name = std::str::from_utf8(&data[name_start..name_end])
            .map_err(|_| InstallerError::ZipInvalid("non-UTF-8 ZIP entry name".to_owned()))?;
        let is_dir = raw_name.ends_with('/');
        let trimmed = raw_name.strip_suffix('/').unwrap_or(raw_name);
        validate_rel_path(trimmed).map_err(|_| {
            InstallerError::ZipInvalid(format!("unsafe ZIP entry path: {raw_name}"))
        })?;

        entries.push(ZipEntryMeta {
            name: raw_name.to_owned(),
            method,
            crc32,
            compressed_size: comp_u32 as usize,
            uncompressed_size: uncomp_u32 as usize,
            local_header_offset: local_off_u32 as usize,
            is_dir,
        });
        cursor = next;
    }

    if cursor != cd_end {
        return Err(InstallerError::ZipInvalid(
            "trailing bytes inside central directory".to_owned(),
        ));
    }
    Ok(entries)
}

/// Extracts and CRC-32-verifies a single ZIP entry, strictly bounded by `max_bytes`.
pub fn extract_zip_entry(
    data: &[u8],
    entry: &ZipEntryMeta,
    max_bytes: usize,
) -> Result<Vec<u8>, InstallerError> {
    if entry.is_dir {
        return Err(InstallerError::ZipInvalid(format!(
            "entry {} is a directory",
            entry.name
        )));
    }
    if entry.uncompressed_size > max_bytes {
        return Err(InstallerError::ZipInvalid(format!(
            "entry {} uncompressed size {} exceeds limit {max_bytes}",
            entry.name, entry.uncompressed_size
        )));
    }
    let loff = entry.local_header_offset;
    if data.len().saturating_sub(loff) < 30 || read_u32_le(data, loff) != LOCAL_FILE_SIG {
        return Err(InstallerError::ZipInvalid(format!(
            "invalid local file header for {}",
            entry.name
        )));
    }
    let local_flags = read_u16_le(data, loff + 6);
    let local_method = read_u16_le(data, loff + 8);
    if local_flags & FLAG_ENCRYPTED != 0 || local_method != entry.method {
        return Err(InstallerError::ZipInvalid(format!(
            "local header mismatch for {}",
            entry.name
        )));
    }
    let name_len = usize::from(read_u16_le(data, loff + 26));
    let extra_len = usize::from(read_u16_le(data, loff + 28));
    let payload_start = loff
        .checked_add(30)
        .and_then(|o| o.checked_add(name_len))
        .and_then(|o| o.checked_add(extra_len))
        .ok_or_else(|| InstallerError::ZipInvalid("local header offset overflow".to_owned()))?;
    let payload_end = payload_start
        .checked_add(entry.compressed_size)
        .filter(|&e| e <= data.len())
        .ok_or_else(|| {
            InstallerError::ZipInvalid(format!("truncated payload for {}", entry.name))
        })?;
    let compressed = &data[payload_start..payload_end];

    let out = match entry.method {
        METHOD_STORE => {
            if compressed.len() != entry.uncompressed_size {
                return Err(InstallerError::ZipInvalid(format!(
                    "stored entry {} size mismatch",
                    entry.name
                )));
            }
            compressed.to_vec()
        }
        METHOD_DEFLATE => {
            let mut buf = Vec::with_capacity(entry.uncompressed_size);
            let limit = (entry.uncompressed_size as u64).saturating_add(1);
            let mut reader = DeflateDecoder::new(compressed).take(limit);
            reader.read_to_end(&mut buf).map_err(|e| {
                InstallerError::ZipInvalid(format!("DEFLATE decode failed for {}: {e}", entry.name))
            })?;
            if buf.len() != entry.uncompressed_size {
                return Err(InstallerError::ZipInvalid(format!(
                    "DEFLATE size mismatch for {}: expected {}, got {}",
                    entry.name,
                    entry.uncompressed_size,
                    buf.len()
                )));
            }
            buf
        }
        other => {
            return Err(InstallerError::ZipInvalid(format!(
                "unsupported ZIP compression method {other} for {}",
                entry.name
            )));
        }
    };

    let actual_crc = crc32fast::hash(&out);
    if actual_crc != entry.crc32 {
        return Err(InstallerError::ZipInvalid(format!(
            "CRC-32 mismatch for {}: expected 0x{:08x}, got 0x{actual_crc:08x}",
            entry.name, entry.crc32
        )));
    }
    Ok(out)
}

/// Writes a deterministic, uncompressed (Store-mode) ZIP archive from `(rel_path, bytes)` pairs.
pub fn write_store_zip(entries: &[(&str, &[u8])]) -> Result<Vec<u8>, InstallerError> {
    if entries.len() > MAX_ZIP_ENTRIES {
        return Err(InstallerError::ZipInvalid(format!(
            "too many ZIP entries: {} (max {MAX_ZIP_ENTRIES})",
            entries.len()
        )));
    }

    let mut total_cap = EOCD_MIN_LEN;
    for (name, bytes) in entries {
        validate_rel_path(name)?;
        total_cap = total_cap
            .checked_add(30 + 46 + 2 * name.len() + bytes.len())
            .ok_or_else(|| InstallerError::ZipInvalid("ZIP size overflow".to_owned()))?;
    }
    if total_cap > u32::MAX as usize {
        return Err(InstallerError::ZipInvalid(
            "ZIP exceeds 4 GiB non-ZIP64 limit".to_owned(),
        ));
    }

    struct CdRecord<'a> {
        name: &'a [u8],
        crc32: u32,
        len: u32,
        local_offset: u32,
    }

    let mut out = Vec::with_capacity(total_cap);
    let mut records = Vec::with_capacity(entries.len());

    for (name, bytes) in entries {
        let name_bytes = name.as_bytes();
        let name_len = u16::try_from(name_bytes.len())
            .map_err(|_| InstallerError::ZipInvalid("entry name too long".to_owned()))?;
        let len = u32::try_from(bytes.len())
            .map_err(|_| InstallerError::ZipInvalid("entry too large".to_owned()))?;
        let local_offset = u32::try_from(out.len())
            .map_err(|_| InstallerError::ZipInvalid("local offset overflow".to_owned()))?;
        let crc32 = crc32fast::hash(bytes);

        out.extend_from_slice(&LOCAL_FILE_SIG.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed (2.0)
        out.extend_from_slice(&FLAG_UTF8.to_le_bytes());
        out.extend_from_slice(&METHOD_STORE.to_le_bytes());
        out.extend_from_slice(&FIXED_DOS_TIME.to_le_bytes());
        out.extend_from_slice(&FIXED_DOS_DATE.to_le_bytes());
        out.extend_from_slice(&crc32.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(bytes);

        records.push(CdRecord {
            name: name_bytes,
            crc32,
            len,
            local_offset,
        });
    }

    let cd_offset = u32::try_from(out.len())
        .map_err(|_| InstallerError::ZipInvalid("central directory offset overflow".to_owned()))?;

    for rec in &records {
        let name_len = rec.name.len() as u16;
        out.extend_from_slice(&CENTRAL_DIR_SIG.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version made by (DOS, 2.0)
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&FLAG_UTF8.to_le_bytes());
        out.extend_from_slice(&METHOD_STORE.to_le_bytes());
        out.extend_from_slice(&FIXED_DOS_TIME.to_le_bytes());
        out.extend_from_slice(&FIXED_DOS_DATE.to_le_bytes());
        out.extend_from_slice(&rec.crc32.to_le_bytes());
        out.extend_from_slice(&rec.len.to_le_bytes());
        out.extend_from_slice(&rec.len.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(&0u16.to_le_bytes()); // comment len
        out.extend_from_slice(&0u16.to_le_bytes()); // disk start
        out.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        out.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        out.extend_from_slice(&rec.local_offset.to_le_bytes());
        out.extend_from_slice(rec.name);
    }

    let cd_size = u32::try_from(out.len() - cd_offset as usize)
        .map_err(|_| InstallerError::ZipInvalid("central directory size overflow".to_owned()))?;
    let count = records.len() as u16;

    out.extend_from_slice(&EOCD_SIG.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // disk no
    out.extend_from_slice(&0u16.to_le_bytes()); // cd disk
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment len

    Ok(out)
}
