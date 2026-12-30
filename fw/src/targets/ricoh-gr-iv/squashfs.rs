//! Pure-Rust, deterministic, WASM-safe SquashFS 4.0 LZ4 reader, writer, and
//! overlay repacker for Ricoh GR IV `v1.21` `INITFS`.
//!
//! Matches the stock Core 3 Linux `5.15.196` kernel contract:
//! `CONFIG_SQUASHFS_LZ4=y` only (no zlib/lzo/xz/zstd), no xattrs
//! (`xattr_id_table_start = 0xffff_ffff_ffff_ffff`), `block_size = 131_072`
//! (`block_log = 17`), `flags = 0x04c1`, uncompressed 8-byte LZ4 compressor
//! options (`version = 1, flags = 0`), 4 KiB trailing zero padding, and a hard
//! `0x01f0_0000` (`31 MiB`) `slram0` ceiling.

use super::constants::{
    INITFS_ALIGN_BYTES, INITFS_SLRAM0_MAX_LEN, SQUASHFS_BLOCK_LOG, SQUASHFS_BLOCK_SIZE,
    SQUASHFS_COMP_LZ4, SQUASHFS_LZ4_OPT_FLAGS_DEFAULT, SQUASHFS_LZ4_OPT_VERSION, SQUASHFS_MAGIC,
    SQUASHFS_NO_TABLE, SQUASHFS_STOCK_FLAGS, SQUASHFS_VERSION_MAJOR, SQUASHFS_VERSION_MINOR,
};
use super::error::{Gr4CfwError, Result};
use super::patchset::{validate_initfs_overlay, InitfsOverlay, SQUASHFS_MAX_NAME_LEN};
use crate::targets::ricoh_gr::sha256_hex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

const SUPERBLOCK_LEN: usize = 96;
const META_BLOCK_MAX: usize = 8192;
const META_UNCOMPRESSED_BIT: u16 = 0x8000;
const DATA_UNCOMPRESSED_BIT: u32 = 1 << 24;
const DATA_SIZE_MASK: u32 = DATA_UNCOMPRESSED_BIT - 1;
const NO_FRAGMENT: u32 = u32::MAX;
const FLAG_EXPORTABLE: u16 = 0x0080;
const FLAG_COMP_OPTS: u16 = 0x0400;
const FRAG_ENTRY_LEN: usize = 16;
const FRAGS_PER_META: usize = META_BLOCK_MAX / FRAG_ENTRY_LEN;
const EXPORTS_PER_META: usize = META_BLOCK_MAX / 8;
const IDS_PER_META: usize = META_BLOCK_MAX / 4;
const DIR_HEADER_MAX_ENTRIES: usize = 256;
const MAX_INODES: u32 = 65_536;
const MAX_TREE_DEPTH: usize = 64;
const MAX_TOTAL_UNCOMPRESSED_BYTES: usize = 128 * 1024 * 1024;
const MAX_SYMLINK_LEN: usize = 4096;

const INODE_BASIC_DIR: u16 = 1;
const INODE_BASIC_FILE: u16 = 2;
const INODE_BASIC_SYMLINK: u16 = 3;
const INODE_BASIC_BLK: u16 = 4;
const INODE_BASIC_CHR: u16 = 5;
const INODE_BASIC_FIFO: u16 = 6;
const INODE_BASIC_SOCK: u16 = 7;

// ---------------------------------------------------------------------------
// Pure-Rust deterministic LZ4 raw block codec
// ---------------------------------------------------------------------------

const LZ4_MIN_MATCH: usize = 4;
const LZ4_LAST_LITERALS: usize = 5;
const LZ4_MF_LIMIT: usize = 12;
const LZ4_MAX_DIST: usize = 65_535;
const LZ4_HASH_BITS: usize = 14;
const LZ4_HASH_SIZE: usize = 1 << LZ4_HASH_BITS;
const LZ4_WINDOW_MASK: usize = 0xffff;
const LZ4_MAX_CHAIN: usize = 8;
const LZ4_NICE_LEN: usize = 64;

#[inline]
fn lz4_hash4(buf: &[u8], pos: usize) -> usize {
    let v = u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
    (v.wrapping_mul(2_654_435_761) >> (32 - LZ4_HASH_BITS)) as usize
}

#[inline]
fn common_prefix_len(buf: &[u8], a: usize, b: usize, max_len: usize) -> usize {
    let mut len = 0usize;
    while len + 8 <= max_len {
        let wa = u64::from_le_bytes([
            buf[a + len],
            buf[a + len + 1],
            buf[a + len + 2],
            buf[a + len + 3],
            buf[a + len + 4],
            buf[a + len + 5],
            buf[a + len + 6],
            buf[a + len + 7],
        ]);
        let wb = u64::from_le_bytes([
            buf[b + len],
            buf[b + len + 1],
            buf[b + len + 2],
            buf[b + len + 3],
            buf[b + len + 4],
            buf[b + len + 5],
            buf[b + len + 6],
            buf[b + len + 7],
        ]);
        if wa != wb {
            return len + ((wa ^ wb).trailing_zeros() as usize / 8);
        }
        len += 8;
    }
    while len < max_len && buf[a + len] == buf[b + len] {
        len += 1;
    }
    len
}

fn write_lz4_ext(out: &mut Vec<u8>, mut rem: usize) {
    while rem >= 255 {
        out.push(255);
        rem -= 255;
    }
    out.push(rem as u8);
}

fn emit_lz4_literals_only(out: &mut Vec<u8>, lits: &[u8]) {
    let lit_len = lits.len();
    let token = (lit_len.min(15) as u8) << 4;
    out.push(token);
    if lit_len >= 15 {
        write_lz4_ext(out, lit_len - 15);
    }
    out.extend_from_slice(lits);
}

struct Lz4Encoder {
    head: Vec<u32>,
    prev: Vec<u32>,
}

impl Lz4Encoder {
    fn new() -> Self {
        Self {
            head: vec![0u32; LZ4_HASH_SIZE],
            prev: vec![0u32; LZ4_WINDOW_MASK + 1],
        }
    }

    #[inline]
    fn insert(&mut self, input: &[u8], pos: usize) {
        let h = lz4_hash4(input, pos);
        self.prev[pos & LZ4_WINDOW_MASK] = self.head[h];
        self.head[h] = (pos + 1) as u32;
    }

    /// Compresses `input` into a deterministic raw LZ4 block obeying the
    /// official `LASTLITERALS = 5` and `MFLIMIT = 12` end-of-block rules.
    fn compress_into(&mut self, input: &[u8], out: &mut Vec<u8>) {
        out.clear();
        if input.len() <= LZ4_MF_LIMIT {
            emit_lz4_literals_only(out, input);
            return;
        }
        self.head.fill(0);

        let match_limit = input.len() - LZ4_LAST_LITERALS;
        let mf_limit = input.len() - LZ4_MF_LIMIT;
        let mut anchor = 0usize;
        let mut ip = 0usize;
        let mut misses = 0usize;

        while ip <= mf_limit {
            let h = lz4_hash4(input, ip);
            let mut cand_p1 = self.head[h];
            let max_len = match_limit - ip;
            let mut best_len = LZ4_MIN_MATCH - 1;
            let mut best_dist = 0usize;
            let mut steps = 0usize;

            while cand_p1 != 0 && steps < LZ4_MAX_CHAIN {
                let cand = (cand_p1 - 1) as usize;
                let dist = ip - cand;
                if dist == 0 || dist > LZ4_MAX_DIST {
                    break;
                }
                if input[cand + best_len] == input[ip + best_len]
                    && input[cand..cand + 4] == input[ip..ip + 4]
                {
                    let mlen = 4 + common_prefix_len(input, cand + 4, ip + 4, max_len - 4);
                    if mlen > best_len {
                        best_len = mlen;
                        best_dist = dist;
                        if best_len >= LZ4_NICE_LEN || best_len == max_len {
                            break;
                        }
                    }
                }
                cand_p1 = self.prev[cand & LZ4_WINDOW_MASK];
                steps += 1;
            }

            self.prev[ip & LZ4_WINDOW_MASK] = self.head[h];
            self.head[h] = (ip + 1) as u32;

            if best_len >= LZ4_MIN_MATCH {
                let lits = &input[anchor..ip];
                let lit_len = lits.len();
                let ml_code = best_len - LZ4_MIN_MATCH;
                let token = ((lit_len.min(15) as u8) << 4) | (ml_code.min(15) as u8);
                out.push(token);
                if lit_len >= 15 {
                    write_lz4_ext(out, lit_len - 15);
                }
                out.extend_from_slice(lits);
                out.extend_from_slice(&(best_dist as u16).to_le_bytes());
                if ml_code >= 15 {
                    write_lz4_ext(out, ml_code - 15);
                }

                let next_ip = ip + best_len;
                if best_len <= 16 {
                    let end = next_ip.min(mf_limit + 1);
                    for p in (ip + 1)..end {
                        self.insert(input, p);
                    }
                } else if next_ip >= 2 && next_ip - 2 <= mf_limit {
                    self.insert(input, next_ip - 2);
                }
                ip = next_ip;
                anchor = next_ip;
                misses = 0;
            } else {
                misses += 1;
                ip += 1 + (misses >> 6);
            }
        }

        emit_lz4_literals_only(out, &input[anchor..]);
    }
}

/// Compresses `input` into a deterministic standard LZ4 raw block.
pub fn lz4_compress_block(input: &[u8]) -> Vec<u8> {
    let mut enc = Lz4Encoder::new();
    let mut out = Vec::with_capacity(input.len() + input.len() / 255 + 16);
    enc.compress_into(input, &mut out);
    out
}

fn read_lz4_ext(src: &[u8], ip: &mut usize, mut len: usize) -> Result<usize> {
    loop {
        let &b = src
            .get(*ip)
            .ok_or_else(|| Gr4CfwError::SquashfsInvalid("truncated LZ4 length byte".to_owned()))?;
        *ip += 1;
        len = len
            .checked_add(usize::from(b))
            .ok_or_else(|| Gr4CfwError::SquashfsInvalid("LZ4 length overflow".to_owned()))?;
        if b != 255 {
            return Ok(len);
        }
    }
}

/// Decompresses a standard LZ4 raw block, enforcing `out.len() <= max_out`.
pub fn lz4_decompress_block(src: &[u8], max_out: usize) -> Result<Vec<u8>> {
    if src.is_empty() {
        return Err(Gr4CfwError::SquashfsInvalid("empty LZ4 block".to_owned()));
    }
    let mut out = Vec::with_capacity(max_out.min(src.len().saturating_mul(2)));
    let mut ip = 0usize;
    while ip < src.len() {
        let token = src[ip];
        ip += 1;
        let mut lit_len = usize::from(token >> 4);
        if lit_len == 15 {
            lit_len = read_lz4_ext(src, &mut ip, lit_len)?;
        }
        let lit_end = ip
            .checked_add(lit_len)
            .filter(|&e| e <= src.len())
            .ok_or_else(|| Gr4CfwError::SquashfsInvalid("LZ4 literal overrun".to_owned()))?;
        if out.len().saturating_add(lit_len) > max_out {
            return Err(Gr4CfwError::SquashfsInvalid(format!(
                "LZ4 output exceeds max_out {max_out}"
            )));
        }
        out.extend_from_slice(&src[ip..lit_end]);
        ip = lit_end;

        let match_nibble = usize::from(token & 0x0f);
        if ip == src.len() {
            if match_nibble != 0 {
                return Err(Gr4CfwError::SquashfsInvalid(
                    "LZ4 trailing sequence has non-zero match nibble".to_owned(),
                ));
            }
            break;
        }
        if src.len() - ip < 2 {
            return Err(Gr4CfwError::SquashfsInvalid(
                "truncated LZ4 match offset".to_owned(),
            ));
        }
        let offset = usize::from(u16::from_le_bytes([src[ip], src[ip + 1]]));
        ip += 2;
        if offset == 0 || offset > out.len() {
            return Err(Gr4CfwError::SquashfsInvalid(format!(
                "invalid LZ4 match offset {offset} (out_len={})",
                out.len()
            )));
        }
        let mut match_len = match_nibble + LZ4_MIN_MATCH;
        if match_nibble == 15 {
            match_len = read_lz4_ext(src, &mut ip, match_len)?;
        }
        if out.len().saturating_add(match_len) > max_out {
            return Err(Gr4CfwError::SquashfsInvalid(format!(
                "LZ4 match output exceeds max_out {max_out}"
            )));
        }
        if offset >= match_len {
            let start = out.len() - offset;
            out.extend_from_within(start..start + match_len);
        } else {
            for _ in 0..match_len {
                let b = out[out.len() - offset];
                out.push(b);
            }
        }
        if ip == src.len() {
            return Err(Gr4CfwError::SquashfsInvalid(
                "LZ4 block ended on a match without trailing literals".to_owned(),
            ));
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// SquashFS 4.0 data model
// ---------------------------------------------------------------------------

/// Parsed SquashFS 4.0 superblock (96 bytes, little-endian).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SquashfsSuperblock {
    pub magic: u32,
    pub inode_count: u32,
    pub modification_time: u32,
    pub block_size: u32,
    pub fragment_entry_count: u32,
    pub compression_id: u16,
    pub block_log: u16,
    pub flags: u16,
    pub id_count: u16,
    pub version_major: u16,
    pub version_minor: u16,
    pub root_inode_ref: u64,
    pub bytes_used: u64,
    pub id_table_start: u64,
    pub xattr_id_table_start: u64,
    pub inode_table_start: u64,
    pub directory_table_start: u64,
    pub fragment_table_start: u64,
    pub export_table_start: u64,
}

/// Per-type inode counts in a SquashFS 4.0 tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct InodeCounts {
    pub total: u32,
    pub directories: u32,
    pub regular_files: u32,
    pub symlinks: u32,
    pub block_devices: u32,
    pub char_devices: u32,
    pub fifos: u32,
    pub sockets: u32,
}

/// Kind-specific payload of a [`SquashfsNode`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SquashfsNodeKind {
    Directory(BTreeMap<Vec<u8>, SquashfsNode>),
    RegularFile(Vec<u8>),
    Symlink(Vec<u8>),
    BlockDevice(u32),
    CharDevice(u32),
    Fifo,
    Socket,
}

impl SquashfsNodeKind {
    const fn basic_type(&self) -> u16 {
        match self {
            Self::Directory(_) => INODE_BASIC_DIR,
            Self::RegularFile(_) => INODE_BASIC_FILE,
            Self::Symlink(_) => INODE_BASIC_SYMLINK,
            Self::BlockDevice(_) => INODE_BASIC_BLK,
            Self::CharDevice(_) => INODE_BASIC_CHR,
            Self::Fifo => INODE_BASIC_FIFO,
            Self::Socket => INODE_BASIC_SOCK,
        }
    }

    const fn label(&self) -> &'static str {
        match self {
            Self::Directory(_) => "dir",
            Self::RegularFile(_) => "file",
            Self::Symlink(_) => "symlink",
            Self::BlockDevice(_) => "blk",
            Self::CharDevice(_) => "chr",
            Self::Fifo => "fifo",
            Self::Socket => "sock",
        }
    }
}

/// One decoded SquashFS 4.0 inode (with resolved `uid`/`gid`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SquashfsNode {
    pub mode: u16,
    pub uid: u32,
    pub gid: u32,
    pub mtime: u32,
    pub kind: SquashfsNodeKind,
}

/// Deterministic summary of a single SquashFS entry for audit/diff comparison.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SquashfsEntrySummary {
    pub path: String,
    pub kind: String,
    pub mode: u16,
    pub uid: u32,
    pub gid: u32,
    pub mtime: u32,
    pub size: usize,
    pub rdev: Option<u32>,
    pub symlink_target: Option<String>,
    pub sha256: Option<String>,
}

/// Complete decoded SquashFS 4.0 LZ4 tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SquashfsTree {
    pub superblock: SquashfsSuperblock,
    pub root: SquashfsNode,
    pub counts: InodeCounts,
}

impl SquashfsTree {
    /// Returns a lexicographically sorted manifest of every inode in the tree
    /// (root has `path == ""`).
    pub fn manifest(&self) -> Vec<SquashfsEntrySummary> {
        let mut out = Vec::with_capacity(self.counts.total as usize);
        collect_manifest(&self.root, "", &mut out);
        out
    }

    /// Looks up a node by relative `/`-separated path (`""` returns root).
    pub fn get(&self, rel_path: &str) -> Option<&SquashfsNode> {
        if rel_path.is_empty() {
            return Some(&self.root);
        }
        let mut cur = &self.root;
        for seg in rel_path.split('/') {
            match &cur.kind {
                SquashfsNodeKind::Directory(children) => cur = children.get(seg.as_bytes())?,
                _ => return None,
            }
        }
        Some(cur)
    }
}

fn collect_manifest(node: &SquashfsNode, path: &str, out: &mut Vec<SquashfsEntrySummary>) {
    let (size, rdev, symlink_target, sha256) = match &node.kind {
        SquashfsNodeKind::Directory(children) => (children.len(), None, None, None),
        SquashfsNodeKind::RegularFile(data) => (data.len(), None, None, Some(sha256_hex(data))),
        SquashfsNodeKind::Symlink(target) => (
            target.len(),
            None,
            Some(String::from_utf8_lossy(target).into_owned()),
            Some(sha256_hex(target)),
        ),
        SquashfsNodeKind::BlockDevice(dev) | SquashfsNodeKind::CharDevice(dev) => {
            (0, Some(*dev), None, None)
        }
        SquashfsNodeKind::Fifo | SquashfsNodeKind::Socket => (0, None, None, None),
    };
    out.push(SquashfsEntrySummary {
        path: path.to_owned(),
        kind: node.kind.label().to_owned(),
        mode: node.mode,
        uid: node.uid,
        gid: node.gid,
        mtime: node.mtime,
        size,
        rdev,
        symlink_target,
        sha256,
    });
    if let SquashfsNodeKind::Directory(children) = &node.kind {
        for (name, child) in children {
            let name_str = String::from_utf8_lossy(name);
            let child_path = if path.is_empty() {
                name_str.into_owned()
            } else {
                format!("{path}/{name_str}")
            };
            collect_manifest(child, &child_path, out);
        }
    }
}

/// Summary report emitted by [`write_squashfs_lz4`] and
/// [`repack_initfs_with_overlays`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SquashfsRepackReport {
    pub counts: InodeCounts,
    pub fragment_count: u32,
    pub id_count: u16,
    pub deduplicated_files: usize,
    pub block_size: u32,
    pub flags: u16,
    pub bytes_used: usize,
    pub padded_len: usize,
    pub slram0_free_bytes: usize,
    pub bytes_used_sha256: String,
    pub padded_sha256: String,
}

// ---------------------------------------------------------------------------
// SquashFS 4.0 LZ4 reader
// ---------------------------------------------------------------------------

fn rd_u16(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn rd_i16(buf: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([buf[off], buf[off + 1]])
}

fn rd_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn rd_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

fn to_usize_off(val: u64, limit: usize, label: &str) -> Result<usize> {
    usize::try_from(val)
        .ok()
        .filter(|&v| v <= limit)
        .ok_or_else(|| {
            Gr4CfwError::SquashfsInvalid(format!(
                "{label} offset 0x{val:x} exceeds bytes_used 0x{limit:x}"
            ))
        })
}

fn read_meta_block_raw(img: &[u8], off: usize) -> Result<(Vec<u8>, usize)> {
    if img.len().saturating_sub(off) < 2 {
        return Err(Gr4CfwError::SquashfsInvalid(format!(
            "truncated metadata block header at 0x{off:x}"
        )));
    }
    let hdr = rd_u16(img, off);
    let sz = usize::from(hdr & !META_UNCOMPRESSED_BIT);
    let uncomp = (hdr & META_UNCOMPRESSED_BIT) != 0;
    if sz == 0 || sz > META_BLOCK_MAX {
        return Err(Gr4CfwError::SquashfsInvalid(format!(
            "invalid metadata block size {sz} at 0x{off:x}"
        )));
    }
    let end = off
        .checked_add(2 + sz)
        .filter(|&e| e <= img.len())
        .ok_or_else(|| {
            Gr4CfwError::SquashfsInvalid(format!("metadata block overrun at 0x{off:x}"))
        })?;
    let payload = &img[off + 2..end];
    let data = if uncomp {
        payload.to_vec()
    } else {
        lz4_decompress_block(payload, META_BLOCK_MAX)?
    };
    Ok((data, end))
}

/// Parses and validates a SquashFS 4.0 LZ4 superblock, LZ4 compressor options,
/// `no-xattrs` invariant, `slram0` cap, and all-zero trailing padding.
pub fn parse_squashfs_superblock(image: &[u8]) -> Result<SquashfsSuperblock> {
    if image.len() < SUPERBLOCK_LEN {
        return Err(Gr4CfwError::SquashfsInvalid(format!(
            "image too short for SquashFS superblock: {} bytes",
            image.len()
        )));
    }
    if image.len() > INITFS_SLRAM0_MAX_LEN {
        return Err(Gr4CfwError::LimitExceeded {
            component: "INITFS SquashFS image (slram0)",
            actual: image.len(),
            limit: INITFS_SLRAM0_MAX_LEN,
        });
    }
    let sb = SquashfsSuperblock {
        magic: rd_u32(image, 0),
        inode_count: rd_u32(image, 4),
        modification_time: rd_u32(image, 8),
        block_size: rd_u32(image, 12),
        fragment_entry_count: rd_u32(image, 16),
        compression_id: rd_u16(image, 20),
        block_log: rd_u16(image, 22),
        flags: rd_u16(image, 24),
        id_count: rd_u16(image, 26),
        version_major: rd_u16(image, 28),
        version_minor: rd_u16(image, 30),
        root_inode_ref: rd_u64(image, 32),
        bytes_used: rd_u64(image, 40),
        id_table_start: rd_u64(image, 48),
        xattr_id_table_start: rd_u64(image, 56),
        inode_table_start: rd_u64(image, 64),
        directory_table_start: rd_u64(image, 72),
        fragment_table_start: rd_u64(image, 80),
        export_table_start: rd_u64(image, 88),
    };
    if sb.magic != SQUASHFS_MAGIC {
        return Err(Gr4CfwError::SquashfsInvalid(format!(
            "bad magic 0x{:08x} (expected 0x{SQUASHFS_MAGIC:08x})",
            sb.magic
        )));
    }
    if (sb.version_major, sb.version_minor) != (SQUASHFS_VERSION_MAJOR, SQUASHFS_VERSION_MINOR) {
        return Err(Gr4CfwError::SquashfsInvalid(format!(
            "unsupported SquashFS version {}.{} (expected 4.0)",
            sb.version_major, sb.version_minor
        )));
    }
    if sb.compression_id != SQUASHFS_COMP_LZ4 {
        return Err(Gr4CfwError::SquashfsInvalid(format!(
            "unsupported compression id {} (kernel requires LZ4 = {SQUASHFS_COMP_LZ4})",
            sb.compression_id
        )));
    }
    if sb.block_size != SQUASHFS_BLOCK_SIZE || sb.block_log != SQUASHFS_BLOCK_LOG {
        return Err(Gr4CfwError::SquashfsInvalid(format!(
            "unexpected block_size={} block_log={} (expected {SQUASHFS_BLOCK_SIZE}/{SQUASHFS_BLOCK_LOG})",
            sb.block_size, sb.block_log
        )));
    }
    if sb.xattr_id_table_start != SQUASHFS_NO_TABLE {
        return Err(Gr4CfwError::SquashfsInvalid(format!(
            "xattrs are forbidden (xattr_id_table_start=0x{:x})",
            sb.xattr_id_table_start
        )));
    }
    if sb.inode_count == 0 || sb.inode_count > MAX_INODES {
        return Err(Gr4CfwError::SquashfsInvalid(format!(
            "inode_count {} out of range 1..={MAX_INODES}",
            sb.inode_count
        )));
    }
    if sb.id_count == 0 {
        return Err(Gr4CfwError::SquashfsInvalid(
            "id_count must be non-zero".to_owned(),
        ));
    }
    let bytes_used = to_usize_off(sb.bytes_used, image.len(), "bytes_used")?;
    if bytes_used < SUPERBLOCK_LEN {
        return Err(Gr4CfwError::SquashfsInvalid(
            "bytes_used is smaller than superblock".to_owned(),
        ));
    }
    if let Some((rel, &b)) = image[bytes_used..]
        .iter()
        .enumerate()
        .find(|(_, &b)| b != 0)
    {
        return Err(Gr4CfwError::SquashfsInvalid(format!(
            "non-zero trailing padding byte 0x{b:02x} at offset 0x{:x}",
            bytes_used + rel
        )));
    }
    if (sb.flags & FLAG_COMP_OPTS) != 0 {
        let (opts, _) = read_meta_block_raw(&image[..bytes_used], SUPERBLOCK_LEN)?;
        if opts.len() != 8 {
            return Err(Gr4CfwError::SquashfsInvalid(format!(
                "expected 8-byte LZ4 compressor options, got {}",
                opts.len()
            )));
        }
        let ver = rd_u32(&opts, 0);
        let opt_flags = rd_u32(&opts, 4);
        if ver != SQUASHFS_LZ4_OPT_VERSION || opt_flags > 1 {
            return Err(Gr4CfwError::SquashfsInvalid(format!(
                "unsupported LZ4 compressor options version={ver} flags=0x{opt_flags:x}"
            )));
        }
    }
    Ok(sb)
}

#[derive(Clone, Copy)]
struct FragEntry {
    start: u64,
    size: u32,
}

struct SquashfsReader<'a> {
    used: &'a [u8],
    sb: SquashfsSuperblock,
    inode_table: usize,
    dir_table: usize,
    ids: Vec<u32>,
    frags: Vec<FragEntry>,
    frag_cache: Vec<Option<Vec<u8>>>,
    meta_cache: BTreeMap<usize, (Vec<u8>, usize)>,
    seen_refs: BTreeMap<u32, u64>,
    counts: InodeCounts,
    total_file_bytes: usize,
}

impl<'a> SquashfsReader<'a> {
    fn read_pointer_table(
        used: &[u8],
        table_start: u64,
        block_count: usize,
        label: &str,
    ) -> Result<Vec<u8>> {
        let off = to_usize_off(table_start, used.len(), label)?;
        let ptr_bytes = block_count
            .checked_mul(8)
            .ok_or_else(|| Gr4CfwError::SquashfsInvalid(format!("{label} pointer overflow")))?;
        if used.len() - off < ptr_bytes {
            return Err(Gr4CfwError::SquashfsInvalid(format!(
                "truncated {label} pointer array"
            )));
        }
        let mut out = Vec::with_capacity(block_count * META_BLOCK_MAX);
        for i in 0..block_count {
            let blk_off = to_usize_off(rd_u64(used, off + i * 8), used.len(), label)?;
            let (blk, _) = read_meta_block_raw(used, blk_off)?;
            out.extend_from_slice(&blk);
        }
        Ok(out)
    }

    fn read_stream(
        &mut self,
        base: usize,
        blk_rel: usize,
        boff: usize,
        len: usize,
    ) -> Result<Vec<u8>> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let mut blk_off = base
            .checked_add(blk_rel)
            .filter(|&o| o < self.used.len())
            .ok_or_else(|| {
                Gr4CfwError::SquashfsInvalid("metadata offset out of bounds".to_owned())
            })?;
        let mut cur_off = boff;
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            if !self.meta_cache.contains_key(&blk_off) {
                let decoded = read_meta_block_raw(self.used, blk_off)?;
                self.meta_cache.insert(blk_off, decoded);
            }
            let (blk, next_off) = &self.meta_cache[&blk_off];
            if cur_off > blk.len() || (cur_off == blk.len() && out.is_empty()) {
                return Err(Gr4CfwError::SquashfsInvalid(format!(
                    "metadata inner offset {cur_off} exceeds block len {} at 0x{blk_off:x}",
                    blk.len()
                )));
            }
            let take = (len - out.len()).min(blk.len() - cur_off);
            out.extend_from_slice(&blk[cur_off..cur_off + take]);
            blk_off = *next_off;
            cur_off = 0;
        }
        Ok(out)
    }

    fn read_data_block(&self, off: usize, raw_size: u32) -> Result<(Vec<u8>, usize)> {
        if raw_size & !(DATA_UNCOMPRESSED_BIT | DATA_SIZE_MASK) != 0 {
            return Err(Gr4CfwError::SquashfsInvalid(format!(
                "reserved bits set in data block size 0x{raw_size:08x}"
            )));
        }
        let sz = (raw_size & DATA_SIZE_MASK) as usize;
        let uncomp = (raw_size & DATA_UNCOMPRESSED_BIT) != 0;
        let block_size = self.sb.block_size as usize;
        if sz == 0 || sz > block_size {
            return Err(Gr4CfwError::SquashfsInvalid(format!(
                "invalid data block size {sz} at 0x{off:x}"
            )));
        }
        let end = off
            .checked_add(sz)
            .filter(|&e| e <= self.used.len())
            .ok_or_else(|| {
                Gr4CfwError::SquashfsInvalid(format!("data block overrun at 0x{off:x}"))
            })?;
        let slice = &self.used[off..end];
        let data = if uncomp {
            slice.to_vec()
        } else {
            lz4_decompress_block(slice, block_size)?
        };
        Ok((data, end))
    }

    fn read_fragment_slice(&mut self, frag_idx: u32, boff: usize, len: usize) -> Result<Vec<u8>> {
        let idx = frag_idx as usize;
        let entry = *self.frags.get(idx).ok_or_else(|| {
            Gr4CfwError::SquashfsInvalid(format!(
                "fragment index {frag_idx} out of range ({})",
                self.frags.len()
            ))
        })?;
        if self.frag_cache[idx].is_none() {
            let start = to_usize_off(entry.start, self.used.len(), "fragment")?;
            let (data, _) = self.read_data_block(start, entry.size)?;
            self.frag_cache[idx] = Some(data);
        }
        let frag = self.frag_cache[idx]
            .as_ref()
            .ok_or_else(|| Gr4CfwError::SquashfsInvalid("missing cached fragment".to_owned()))?;
        let end = boff
            .checked_add(len)
            .filter(|&e| e <= frag.len())
            .ok_or_else(|| {
                Gr4CfwError::SquashfsInvalid(format!(
                    "fragment {frag_idx} slice {boff}..+{len} exceeds len {}",
                    frag.len()
                ))
            })?;
        Ok(frag[boff..end].to_vec())
    }

    fn read_node(&mut self, inode_ref: u64, depth: usize) -> Result<(SquashfsNode, u32)> {
        if depth > MAX_TREE_DEPTH {
            return Err(Gr4CfwError::SquashfsInvalid(
                "SquashFS directory depth exceeds limit".to_owned(),
            ));
        }
        let blk_rel = usize::try_from(inode_ref >> 16)
            .map_err(|_| Gr4CfwError::SquashfsInvalid("inode_ref overflow".to_owned()))?;
        let boff = (inode_ref & 0xffff) as usize;
        let hdr = self.read_stream(self.inode_table, blk_rel, boff, 16)?;
        let itype = rd_u16(&hdr, 0);
        let mode = rd_u16(&hdr, 2);
        let uid_idx = usize::from(rd_u16(&hdr, 4));
        let gid_idx = usize::from(rd_u16(&hdr, 6));
        let mtime = rd_u32(&hdr, 8);
        let ino = rd_u32(&hdr, 12);

        if mode & !0o7777 != 0 {
            return Err(Gr4CfwError::SquashfsInvalid(format!(
                "inode {ino} has invalid mode bits 0o{mode:o}"
            )));
        }
        if ino == 0 || ino > self.sb.inode_count {
            return Err(Gr4CfwError::SquashfsInvalid(format!(
                "inode number {ino} out of range 1..={}",
                self.sb.inode_count
            )));
        }
        if self.seen_refs.insert(ino, inode_ref).is_some() {
            return Err(Gr4CfwError::SquashfsInvalid(format!(
                "duplicate inode number / unsupported hardlink or cycle: {ino}"
            )));
        }
        let &uid = self.ids.get(uid_idx).ok_or_else(|| {
            Gr4CfwError::SquashfsInvalid(format!("inode {ino} uid_idx {uid_idx} out of range"))
        })?;
        let &gid = self.ids.get(gid_idx).ok_or_else(|| {
            Gr4CfwError::SquashfsInvalid(format!("inode {ino} gid_idx {gid_idx} out of range"))
        })?;

        self.counts.total += 1;
        let kind = match itype {
            INODE_BASIC_DIR => {
                self.counts.directories += 1;
                let full = self.read_stream(self.inode_table, blk_rel, boff, 32)?;
                let dir_blk = rd_u32(&full, 16) as usize;
                let file_size = usize::from(rd_u16(&full, 24));
                let dir_off = usize::from(rd_u16(&full, 26));
                if file_size < 3 {
                    return Err(Gr4CfwError::SquashfsInvalid(format!(
                        "directory inode {ino} file_size {file_size} < 3"
                    )));
                }
                let raw = self.read_stream(self.dir_table, dir_blk, dir_off, file_size - 3)?;
                let mut children = BTreeMap::new();
                let mut p = 0usize;
                while p < raw.len() {
                    if raw.len() - p < 12 {
                        return Err(Gr4CfwError::SquashfsInvalid(format!(
                            "truncated directory header in inode {ino}"
                        )));
                    }
                    let count_m1 = rd_u32(&raw, p);
                    if count_m1 >= DIR_HEADER_MAX_ENTRIES as u32 {
                        return Err(Gr4CfwError::SquashfsInvalid(format!(
                            "directory header count {} exceeds 256",
                            count_m1 + 1
                        )));
                    }
                    let start_blk = u64::from(rd_u32(&raw, p + 4));
                    let base_ino = i64::from(rd_u32(&raw, p + 8));
                    p += 12;
                    for _ in 0..=count_m1 {
                        if raw.len() - p < 8 {
                            return Err(Gr4CfwError::SquashfsInvalid(format!(
                                "truncated directory entry in inode {ino}"
                            )));
                        }
                        let eoff = u64::from(rd_u16(&raw, p));
                        let ino_delta = i64::from(rd_i16(&raw, p + 2));
                        let etype = rd_u16(&raw, p + 4);
                        let name_len = usize::from(rd_u16(&raw, p + 6)) + 1;
                        p += 8;
                        if name_len > SQUASHFS_MAX_NAME_LEN || raw.len() - p < name_len {
                            return Err(Gr4CfwError::SquashfsInvalid(format!(
                                "invalid directory entry name length {name_len} in inode {ino}"
                            )));
                        }
                        let name = raw[p..p + name_len].to_vec();
                        p += name_len;
                        if name.contains(&0)
                            || name.contains(&b'/')
                            || name == b"."
                            || name == b".."
                        {
                            return Err(Gr4CfwError::SquashfsInvalid(format!(
                                "invalid directory entry name in inode {ino}"
                            )));
                        }
                        let child_ref = (start_blk << 16) | eoff;
                        let (child, child_ino) = self.read_node(child_ref, depth + 1)?;
                        if i64::from(child_ino) != base_ino + ino_delta {
                            return Err(Gr4CfwError::SquashfsInvalid(format!(
                                "directory entry inode mismatch: got {child_ino}, expected {}",
                                base_ino + ino_delta
                            )));
                        }
                        if child.kind.basic_type() != etype {
                            return Err(Gr4CfwError::SquashfsInvalid(format!(
                                "directory entry type mismatch for inode {child_ino}"
                            )));
                        }
                        if children.insert(name, child).is_some() {
                            return Err(Gr4CfwError::SquashfsInvalid(format!(
                                "duplicate directory entry in inode {ino}"
                            )));
                        }
                    }
                }
                SquashfsNodeKind::Directory(children)
            }
            INODE_BASIC_FILE => {
                self.counts.regular_files += 1;
                let head = self.read_stream(self.inode_table, blk_rel, boff, 32)?;
                let mut data_off = rd_u32(&head, 16) as usize;
                let frag_idx = rd_u32(&head, 20);
                let frag_off = rd_u32(&head, 24) as usize;
                let file_size = rd_u32(&head, 28) as usize;
                self.total_file_bytes = self
                    .total_file_bytes
                    .checked_add(file_size)
                    .filter(|&t| t <= MAX_TOTAL_UNCOMPRESSED_BYTES)
                    .ok_or_else(|| {
                        Gr4CfwError::SquashfsInvalid(
                            "total uncompressed INITFS size exceeds safety bound".to_owned(),
                        )
                    })?;
                let block_size = self.sb.block_size as usize;
                let nblocks = if frag_idx == NO_FRAGMENT {
                    file_size.div_ceil(block_size)
                } else {
                    file_size / block_size
                };
                let full = self.read_stream(self.inode_table, blk_rel, boff, 32 + nblocks * 4)?;
                let mut data = Vec::with_capacity(file_size);
                for i in 0..nblocks {
                    let expected = (file_size - data.len()).min(block_size);
                    let raw_sz = rd_u32(&full, 32 + i * 4);
                    if raw_sz == 0 {
                        data.resize(data.len() + expected, 0);
                    } else {
                        let (blk, next_off) = self.read_data_block(data_off, raw_sz)?;
                        if blk.len() != expected {
                            return Err(Gr4CfwError::SquashfsInvalid(format!(
                                "inode {ino} block {i} decoded {} B, expected {expected} B",
                                blk.len()
                            )));
                        }
                        data.extend_from_slice(&blk);
                        data_off = next_off;
                    }
                }
                if frag_idx != NO_FRAGMENT {
                    let tail_len = file_size % block_size;
                    if tail_len > 0 {
                        let tail = self.read_fragment_slice(frag_idx, frag_off, tail_len)?;
                        data.extend_from_slice(&tail);
                    }
                }
                if data.len() != file_size {
                    return Err(Gr4CfwError::SquashfsInvalid(format!(
                        "inode {ino} decoded {} B, expected {file_size} B",
                        data.len()
                    )));
                }
                SquashfsNodeKind::RegularFile(data)
            }
            INODE_BASIC_SYMLINK => {
                self.counts.symlinks += 1;
                let head = self.read_stream(self.inode_table, blk_rel, boff, 24)?;
                let target_len = rd_u32(&head, 20) as usize;
                if target_len > MAX_SYMLINK_LEN {
                    return Err(Gr4CfwError::SquashfsInvalid(format!(
                        "symlink inode {ino} target length {target_len} exceeds {MAX_SYMLINK_LEN}"
                    )));
                }
                let full = self.read_stream(self.inode_table, blk_rel, boff, 24 + target_len)?;
                SquashfsNodeKind::Symlink(full[24..].to_vec())
            }
            INODE_BASIC_BLK => {
                self.counts.block_devices += 1;
                let full = self.read_stream(self.inode_table, blk_rel, boff, 24)?;
                SquashfsNodeKind::BlockDevice(rd_u32(&full, 20))
            }
            INODE_BASIC_CHR => {
                self.counts.char_devices += 1;
                let full = self.read_stream(self.inode_table, blk_rel, boff, 24)?;
                SquashfsNodeKind::CharDevice(rd_u32(&full, 20))
            }
            INODE_BASIC_FIFO => {
                self.counts.fifos += 1;
                let _ = self.read_stream(self.inode_table, blk_rel, boff, 20)?;
                SquashfsNodeKind::Fifo
            }
            INODE_BASIC_SOCK => {
                self.counts.sockets += 1;
                let _ = self.read_stream(self.inode_table, blk_rel, boff, 20)?;
                SquashfsNodeKind::Socket
            }
            other => {
                return Err(Gr4CfwError::SquashfsInvalid(format!(
                    "unsupported SquashFS inode type {other} (inode {ino})"
                )));
            }
        };

        Ok((
            SquashfsNode {
                mode,
                uid,
                gid,
                mtime,
                kind,
            },
            ino,
        ))
    }
}

/// Parses and fully verifies a SquashFS 4.0 LZ4 `INITFS` image (including its
/// export lookup table when `EXPORTABLE` is set).
pub fn parse_squashfs_lz4(image: &[u8]) -> Result<SquashfsTree> {
    let sb = parse_squashfs_superblock(image)?;
    let used = &image[..sb.bytes_used as usize];
    let inode_table = to_usize_off(sb.inode_table_start, used.len(), "inode_table")?;
    let dir_table = to_usize_off(sb.directory_table_start, used.len(), "directory_table")?;

    let id_count = usize::from(sb.id_count);
    let id_raw = SquashfsReader::read_pointer_table(
        used,
        sb.id_table_start,
        id_count.div_ceil(IDS_PER_META),
        "id_table",
    )?;
    if id_raw.len() < id_count * 4 {
        return Err(Gr4CfwError::SquashfsInvalid(
            "truncated id_table data".to_owned(),
        ));
    }
    let ids: Vec<u32> = (0..id_count).map(|i| rd_u32(&id_raw, i * 4)).collect();

    let frag_count = sb.fragment_entry_count as usize;
    let frags = if frag_count == 0 {
        Vec::new()
    } else {
        if frag_count > MAX_INODES as usize {
            return Err(Gr4CfwError::SquashfsInvalid(format!(
                "fragment count {frag_count} exceeds {MAX_INODES}"
            )));
        }
        let frag_raw = SquashfsReader::read_pointer_table(
            used,
            sb.fragment_table_start,
            frag_count.div_ceil(FRAGS_PER_META),
            "fragment_table",
        )?;
        if frag_raw.len() < frag_count * FRAG_ENTRY_LEN {
            return Err(Gr4CfwError::SquashfsInvalid(
                "truncated fragment_table data".to_owned(),
            ));
        }
        (0..frag_count)
            .map(|i| FragEntry {
                start: rd_u64(&frag_raw, i * FRAG_ENTRY_LEN),
                size: rd_u32(&frag_raw, i * FRAG_ENTRY_LEN + 8),
            })
            .collect()
    };

    let mut reader = SquashfsReader {
        used,
        sb,
        inode_table,
        dir_table,
        ids,
        frag_cache: vec![None; frags.len()],
        frags,
        meta_cache: BTreeMap::new(),
        seen_refs: BTreeMap::new(),
        counts: InodeCounts::default(),
        total_file_bytes: 0,
    };

    let (root, _) = reader.read_node(sb.root_inode_ref, 0)?;
    if !matches!(root.kind, SquashfsNodeKind::Directory(_)) {
        return Err(Gr4CfwError::SquashfsInvalid(
            "root inode is not a directory".to_owned(),
        ));
    }
    if reader.counts.total != sb.inode_count {
        return Err(Gr4CfwError::SquashfsInvalid(format!(
            "walked {} inodes, superblock declares {}",
            reader.counts.total, sb.inode_count
        )));
    }

    if (sb.flags & FLAG_EXPORTABLE) != 0 {
        let n = sb.inode_count as usize;
        let exp_raw = SquashfsReader::read_pointer_table(
            used,
            sb.export_table_start,
            n.div_ceil(EXPORTS_PER_META),
            "export_table",
        )?;
        if exp_raw.len() < n * 8 {
            return Err(Gr4CfwError::SquashfsInvalid(
                "truncated export_table data".to_owned(),
            ));
        }
        for i in 0..n {
            let ino = (i + 1) as u32;
            let got = rd_u64(&exp_raw, i * 8);
            if reader.seen_refs.get(&ino) != Some(&got) {
                return Err(Gr4CfwError::SquashfsInvalid(format!(
                    "export_table mismatch for inode {ino}"
                )));
            }
        }
    }

    Ok(SquashfsTree {
        superblock: sb,
        root,
        counts: reader.counts,
    })
}

// ---------------------------------------------------------------------------
// Overlay application
// ---------------------------------------------------------------------------

fn count_nodes(node: &SquashfsNode, counts: &mut InodeCounts) {
    counts.total += 1;
    match &node.kind {
        SquashfsNodeKind::Directory(children) => {
            counts.directories += 1;
            for child in children.values() {
                count_nodes(child, counts);
            }
        }
        SquashfsNodeKind::RegularFile(_) => counts.regular_files += 1,
        SquashfsNodeKind::Symlink(_) => counts.symlinks += 1,
        SquashfsNodeKind::BlockDevice(_) => counts.block_devices += 1,
        SquashfsNodeKind::CharDevice(_) => counts.char_devices += 1,
        SquashfsNodeKind::Fifo => counts.fifos += 1,
        SquashfsNodeKind::Socket => counts.sockets += 1,
    }
}

/// Applies validated, strictly sorted [`InitfsOverlay`] operations to a parsed
/// [`SquashfsTree`] in place.
pub fn apply_initfs_overlays(tree: &mut SquashfsTree, overlays: &[InitfsOverlay]) -> Result<()> {
    let mkfs_time = tree.superblock.modification_time;
    let mut prev_path: Option<&str> = None;
    for ov in overlays {
        validate_initfs_overlay(ov)?;
        let path = ov.path();
        if let Some(prev) = prev_path {
            if path <= prev {
                return Err(Gr4CfwError::OverlayRejected(format!(
                    "INITFS overlays must be strictly sorted and unique: `{path}` after `{prev}`"
                )));
            }
        }
        prev_path = Some(path);

        let parts: Vec<&str> = path.split('/').collect();
        let (parents, leaf) = parts.split_at(parts.len() - 1);
        let leaf_bytes = leaf[0].as_bytes();
        let create_dirs = matches!(
            ov,
            InitfsOverlay::AddFile {
                create_parent_dirs: true,
                ..
            }
        );

        let mut cur = &mut tree.root;
        for &seg in parents {
            let SquashfsNodeKind::Directory(children) = &mut cur.kind else {
                return Err(Gr4CfwError::OverlayRejected(format!(
                    "overlay `{path}` traverses non-directory component"
                )));
            };
            let key = seg.as_bytes();
            if !children.contains_key(key) {
                if !create_dirs {
                    return Err(Gr4CfwError::OverlayRejected(format!(
                        "overlay `{path}` missing parent directory `{seg}`"
                    )));
                }
                children.insert(
                    key.to_vec(),
                    SquashfsNode {
                        mode: 0o755,
                        uid: 0,
                        gid: 0,
                        mtime: mkfs_time,
                        kind: SquashfsNodeKind::Directory(BTreeMap::new()),
                    },
                );
            }
            cur = children
                .get_mut(key)
                .ok_or_else(|| Gr4CfwError::OverlayRejected(format!("missing parent `{seg}`")))?;
            if !matches!(cur.kind, SquashfsNodeKind::Directory(_)) {
                return Err(Gr4CfwError::OverlayRejected(format!(
                    "overlay `{path}` cannot traverse non-directory `{seg}` ({})",
                    cur.kind.label()
                )));
            }
        }

        let SquashfsNodeKind::Directory(children) = &mut cur.kind else {
            return Err(Gr4CfwError::OverlayRejected(format!(
                "overlay `{path}` parent is not a directory"
            )));
        };

        match ov {
            InitfsOverlay::ReplaceFile { content, mode, .. } => {
                let target = children.get_mut(leaf_bytes).ok_or_else(|| {
                    Gr4CfwError::OverlayRejected(format!("replace target `{path}` does not exist"))
                })?;
                if !matches!(target.kind, SquashfsNodeKind::RegularFile(_)) {
                    return Err(Gr4CfwError::OverlayRejected(format!(
                        "replace target `{path}` is a {}, not a regular file",
                        target.kind.label()
                    )));
                }
                if let Some(m) = mode {
                    target.mode = *m;
                }
                target.kind = SquashfsNodeKind::RegularFile(content.clone());
            }
            InitfsOverlay::AddFile { content, mode, .. } => {
                if children.contains_key(leaf_bytes) {
                    return Err(Gr4CfwError::OverlayRejected(format!(
                        "add target `{path}` already exists"
                    )));
                }
                children.insert(
                    leaf_bytes.to_vec(),
                    SquashfsNode {
                        mode: *mode,
                        uid: 0,
                        gid: 0,
                        mtime: mkfs_time,
                        kind: SquashfsNodeKind::RegularFile(content.clone()),
                    },
                );
            }
        }
    }

    let mut counts = InodeCounts::default();
    count_nodes(&tree.root, &mut counts);
    if counts.total > MAX_INODES {
        return Err(Gr4CfwError::SquashfsInvalid(format!(
            "inode count {} exceeds {MAX_INODES}",
            counts.total
        )));
    }
    tree.counts = counts;
    Ok(())
}

// ---------------------------------------------------------------------------
// SquashFS 4.0 LZ4 deterministic writer
// ---------------------------------------------------------------------------

struct UncompressedMetaWriter {
    flushed: Vec<u8>,
    cur: Vec<u8>,
}

impl UncompressedMetaWriter {
    fn new() -> Self {
        Self {
            flushed: Vec::new(),
            cur: Vec::with_capacity(META_BLOCK_MAX),
        }
    }

    fn flush_cur(&mut self) {
        if self.cur.is_empty() {
            return;
        }
        let hdr = (self.cur.len() as u16) | META_UNCOMPRESSED_BIT;
        self.flushed.extend_from_slice(&hdr.to_le_bytes());
        self.flushed.extend_from_slice(&self.cur);
        self.cur.clear();
    }

    fn cursor(&self) -> (u32, u16) {
        (self.flushed.len() as u32, self.cur.len() as u16)
    }

    fn write(&mut self, mut data: &[u8]) {
        while !data.is_empty() {
            let space = META_BLOCK_MAX - self.cur.len();
            let take = data.len().min(space);
            self.cur.extend_from_slice(&data[..take]);
            data = &data[take..];
            if self.cur.len() == META_BLOCK_MAX {
                self.flush_cur();
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.flush_cur();
        self.flushed
    }
}

fn write_indexed_meta_table(
    out: &mut Vec<u8>,
    raw: &[u8],
    compress: bool,
    enc: &mut Lz4Encoder,
    scratch: &mut Vec<u8>,
) -> u64 {
    let mut ptrs = Vec::with_capacity(raw.len().div_ceil(META_BLOCK_MAX));
    for chunk in raw.chunks(META_BLOCK_MAX) {
        ptrs.push(out.len() as u64);
        if compress {
            enc.compress_into(chunk, scratch);
            if !scratch.is_empty() && scratch.len() < chunk.len() {
                out.extend_from_slice(&(scratch.len() as u16).to_le_bytes());
                out.extend_from_slice(scratch);
                continue;
            }
        }
        let hdr = (chunk.len() as u16) | META_UNCOMPRESSED_BIT;
        out.extend_from_slice(&hdr.to_le_bytes());
        out.extend_from_slice(chunk);
    }
    let table_start = out.len() as u64;
    for p in ptrs {
        out.extend_from_slice(&p.to_le_bytes());
    }
    table_start
}

#[derive(Clone)]
struct FilePlacement {
    blocks_start: u32,
    frag_idx: u32,
    block_offset: u32,
    block_sizes: Vec<u32>,
}

struct DataPacker {
    out: Vec<u8>,
    enc: Lz4Encoder,
    scratch: Vec<u8>,
    open_frags: Vec<Vec<u8>>,
    dedup: BTreeMap<[u8; 32], FilePlacement>,
    deduplicated_files: usize,
}

impl DataPacker {
    fn write_data_chunk(&mut self, chunk: &[u8]) -> Result<u32> {
        self.enc.compress_into(chunk, &mut self.scratch);
        let (use_comp, payload_len) =
            if !self.scratch.is_empty() && self.scratch.len() < chunk.len() {
                (true, self.scratch.len())
            } else {
                (false, chunk.len())
            };
        if self.out.len().saturating_add(payload_len) > INITFS_SLRAM0_MAX_LEN {
            return Err(Gr4CfwError::LimitExceeded {
                component: "INITFS SquashFS image (slram0)",
                actual: self.out.len().saturating_add(payload_len),
                limit: INITFS_SLRAM0_MAX_LEN,
            });
        }
        if use_comp {
            self.out.extend_from_slice(&self.scratch);
            Ok(payload_len as u32)
        } else {
            self.out.extend_from_slice(chunk);
            Ok((payload_len as u32) | DATA_UNCOMPRESSED_BIT)
        }
    }

    fn place_file(&mut self, data: &[u8]) -> Result<FilePlacement> {
        let digest: [u8; 32] = Sha256::digest(data).into();
        if let Some(existing) = self.dedup.get(&digest) {
            self.deduplicated_files += 1;
            return Ok(existing.clone());
        }
        let block_size = SQUASHFS_BLOCK_SIZE as usize;
        let placement = if data.is_empty() {
            FilePlacement {
                blocks_start: 0,
                frag_idx: NO_FRAGMENT,
                block_offset: 0,
                block_sizes: Vec::new(),
            }
        } else if data.len() < block_size {
            // Deterministic first-fit fragment packing (matches stock: no tailends in fragments).
            let (frag_idx, block_offset) = if let Some((idx, frag)) = self
                .open_frags
                .iter_mut()
                .enumerate()
                .find(|(_, f)| f.len() + data.len() <= block_size)
            {
                let off = frag.len() as u32;
                frag.extend_from_slice(data);
                (idx as u32, off)
            } else {
                let idx = self.open_frags.len() as u32;
                let mut frag = Vec::with_capacity(block_size);
                frag.extend_from_slice(data);
                self.open_frags.push(frag);
                (idx, 0)
            };
            FilePlacement {
                blocks_start: 0,
                frag_idx,
                block_offset,
                block_sizes: Vec::new(),
            }
        } else {
            let blocks_start = u32::try_from(self.out.len())
                .map_err(|_| Gr4CfwError::SquashfsInvalid("blocks_start overflow".to_owned()))?;
            let mut block_sizes = Vec::with_capacity(data.len().div_ceil(block_size));
            for chunk in data.chunks(block_size) {
                block_sizes.push(self.write_data_chunk(chunk)?);
            }
            FilePlacement {
                blocks_start,
                frag_idx: NO_FRAGMENT,
                block_offset: 0,
                block_sizes,
            }
        };
        self.dedup.insert(digest, placement.clone());
        Ok(placement)
    }

    fn flush_fragments(&mut self) -> Result<Vec<FragEntry>> {
        let frags = std::mem::take(&mut self.open_frags);
        let mut entries = Vec::with_capacity(frags.len());
        for frag in frags {
            let start = self.out.len() as u64;
            let size = self.write_data_chunk(&frag)?;
            entries.push(FragEntry { start, size });
        }
        Ok(entries)
    }
}

fn collect_ids_and_validate(
    node: &SquashfsNode,
    ids: &mut BTreeSet<u32>,
    counts: &mut InodeCounts,
    depth: usize,
) -> Result<()> {
    if depth > MAX_TREE_DEPTH {
        return Err(Gr4CfwError::SquashfsInvalid(
            "SquashFS directory depth exceeds limit".to_owned(),
        ));
    }
    if node.mode & !0o7777 != 0 {
        return Err(Gr4CfwError::SquashfsInvalid(format!(
            "invalid inode mode 0o{:o}",
            node.mode
        )));
    }
    ids.insert(node.uid);
    ids.insert(node.gid);
    counts.total += 1;
    match &node.kind {
        SquashfsNodeKind::Directory(children) => {
            counts.directories += 1;
            for (name, child) in children {
                if name.is_empty()
                    || name.len() > SQUASHFS_MAX_NAME_LEN
                    || name.contains(&0)
                    || name.contains(&b'/')
                    || name == b"."
                    || name == b".."
                {
                    return Err(Gr4CfwError::SquashfsInvalid(
                        "invalid directory entry name".to_owned(),
                    ));
                }
                collect_ids_and_validate(child, ids, counts, depth + 1)?;
            }
        }
        SquashfsNodeKind::RegularFile(_) => counts.regular_files += 1,
        SquashfsNodeKind::Symlink(t) => {
            if t.len() > MAX_SYMLINK_LEN {
                return Err(Gr4CfwError::SquashfsInvalid(
                    "symlink target exceeds limit".to_owned(),
                ));
            }
            counts.symlinks += 1;
        }
        SquashfsNodeKind::BlockDevice(_) => counts.block_devices += 1,
        SquashfsNodeKind::CharDevice(_) => counts.char_devices += 1,
        SquashfsNodeKind::Fifo => counts.fifos += 1,
        SquashfsNodeKind::Socket => counts.sockets += 1,
    }
    Ok(())
}

fn subtree_size(node: &SquashfsNode) -> u32 {
    match &node.kind {
        SquashfsNodeKind::Directory(children) => {
            1 + children.values().map(subtree_size).sum::<u32>()
        }
        _ => 1,
    }
}

struct ChildDirRecord<'a> {
    name: &'a [u8],
    blk_rel: u32,
    boff: u16,
    ino: u32,
    basic_type: u16,
}

fn encode_dir_entries(records: &[ChildDirRecord<'_>]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < records.len() {
        let start_blk = records[i].blk_rel;
        let base_ino = records[i].ino;
        let mut j = i + 1;
        while j < records.len() && j - i < DIR_HEADER_MAX_ENTRIES {
            let delta = i64::from(records[j].ino) - i64::from(base_ino);
            if records[j].blk_rel != start_blk || i16::try_from(delta).is_err() {
                break;
            }
            j += 1;
        }
        let count_m1 = (j - i - 1) as u32;
        out.extend_from_slice(&count_m1.to_le_bytes());
        out.extend_from_slice(&start_blk.to_le_bytes());
        out.extend_from_slice(&base_ino.to_le_bytes());
        for rec in &records[i..j] {
            let delta = (i64::from(rec.ino) - i64::from(base_ino)) as i16;
            out.extend_from_slice(&rec.boff.to_le_bytes());
            out.extend_from_slice(&delta.to_le_bytes());
            out.extend_from_slice(&rec.basic_type.to_le_bytes());
            out.extend_from_slice(&((rec.name.len() - 1) as u16).to_le_bytes());
            out.extend_from_slice(rec.name);
        }
        i = j;
    }
    out
}

struct TreeEmitter<'a> {
    id_map: &'a BTreeMap<u32, u16>,
    packer: &'a mut DataPacker,
    inode_meta: UncompressedMetaWriter,
    dir_meta: UncompressedMetaWriter,
    export_refs: Vec<u64>,
    next_ino: u32,
}

impl TreeEmitter<'_> {
    fn write_inode_header(&mut self, node: &SquashfsNode, ino: u32) {
        let mut hdr = [0u8; 16];
        hdr[0..2].copy_from_slice(&node.kind.basic_type().to_le_bytes());
        hdr[2..4].copy_from_slice(&node.mode.to_le_bytes());
        hdr[4..6].copy_from_slice(&self.id_map[&node.uid].to_le_bytes());
        hdr[6..8].copy_from_slice(&self.id_map[&node.gid].to_le_bytes());
        hdr[8..12].copy_from_slice(&node.mtime.to_le_bytes());
        hdr[12..16].copy_from_slice(&ino.to_le_bytes());
        self.inode_meta.write(&hdr);
    }

    fn emit_postorder(&mut self, node: &SquashfsNode, parent_ino: u32) -> Result<(u32, u16, u32)> {
        match &node.kind {
            SquashfsNodeKind::Directory(children) => {
                let my_ino = self.next_ino + subtree_size(node) - 1;
                let mut records = Vec::with_capacity(children.len());
                let mut subdirs = 0u32;
                for (name, child) in children {
                    let (blk_rel, boff, child_ino) = self.emit_postorder(child, my_ino)?;
                    if matches!(child.kind, SquashfsNodeKind::Directory(_)) {
                        subdirs += 1;
                    }
                    records.push(ChildDirRecord {
                        name,
                        blk_rel,
                        boff,
                        ino: child_ino,
                        basic_type: child.kind.basic_type(),
                    });
                }
                let ino = self.next_ino;
                self.next_ino += 1;
                debug_assert_eq!(ino, my_ino);

                let raw_dir = encode_dir_entries(&records);
                let file_size = u16::try_from(raw_dir.len() + 3).map_err(|_| {
                    Gr4CfwError::SquashfsInvalid(format!(
                        "directory inode {ino} exceeds basic directory 64 KiB limit ({} B)",
                        raw_dir.len() + 3
                    ))
                })?;
                let (dir_blk, dir_off) = if raw_dir.is_empty() {
                    (0, 0)
                } else {
                    let cur = self.dir_meta.cursor();
                    self.dir_meta.write(&raw_dir);
                    cur
                };

                let (blk_rel, boff) = self.inode_meta.cursor();
                self.write_inode_header(node, ino);
                let mut body = [0u8; 16];
                body[0..4].copy_from_slice(&dir_blk.to_le_bytes());
                body[4..8].copy_from_slice(&(subdirs + 2).to_le_bytes());
                body[8..10].copy_from_slice(&file_size.to_le_bytes());
                body[10..12].copy_from_slice(&dir_off.to_le_bytes());
                body[12..16].copy_from_slice(&parent_ino.to_le_bytes());
                self.inode_meta.write(&body);
                self.export_refs[(ino - 1) as usize] = (u64::from(blk_rel) << 16) | u64::from(boff);
                Ok((blk_rel, boff, ino))
            }
            SquashfsNodeKind::RegularFile(data) => {
                let placement = self.packer.place_file(data)?;
                let file_size = u32::try_from(data.len())
                    .map_err(|_| Gr4CfwError::SquashfsInvalid("file size overflow".to_owned()))?;
                let ino = self.next_ino;
                self.next_ino += 1;
                let (blk_rel, boff) = self.inode_meta.cursor();
                self.write_inode_header(node, ino);
                let mut body = [0u8; 16];
                body[0..4].copy_from_slice(&placement.blocks_start.to_le_bytes());
                body[4..8].copy_from_slice(&placement.frag_idx.to_le_bytes());
                body[8..12].copy_from_slice(&placement.block_offset.to_le_bytes());
                body[12..16].copy_from_slice(&file_size.to_le_bytes());
                self.inode_meta.write(&body);
                for bs in &placement.block_sizes {
                    self.inode_meta.write(&bs.to_le_bytes());
                }
                self.export_refs[(ino - 1) as usize] = (u64::from(blk_rel) << 16) | u64::from(boff);
                Ok((blk_rel, boff, ino))
            }
            SquashfsNodeKind::Symlink(target) => {
                let ino = self.next_ino;
                self.next_ino += 1;
                let (blk_rel, boff) = self.inode_meta.cursor();
                self.write_inode_header(node, ino);
                self.inode_meta.write(&1u32.to_le_bytes());
                self.inode_meta.write(&(target.len() as u32).to_le_bytes());
                self.inode_meta.write(target);
                self.export_refs[(ino - 1) as usize] = (u64::from(blk_rel) << 16) | u64::from(boff);
                Ok((blk_rel, boff, ino))
            }
            SquashfsNodeKind::BlockDevice(rdev) | SquashfsNodeKind::CharDevice(rdev) => {
                let ino = self.next_ino;
                self.next_ino += 1;
                let (blk_rel, boff) = self.inode_meta.cursor();
                self.write_inode_header(node, ino);
                self.inode_meta.write(&1u32.to_le_bytes());
                self.inode_meta.write(&rdev.to_le_bytes());
                self.export_refs[(ino - 1) as usize] = (u64::from(blk_rel) << 16) | u64::from(boff);
                Ok((blk_rel, boff, ino))
            }
            SquashfsNodeKind::Fifo | SquashfsNodeKind::Socket => {
                let ino = self.next_ino;
                self.next_ino += 1;
                let (blk_rel, boff) = self.inode_meta.cursor();
                self.write_inode_header(node, ino);
                self.inode_meta.write(&1u32.to_le_bytes());
                self.export_refs[(ino - 1) as usize] = (u64::from(blk_rel) << 16) | u64::from(boff);
                Ok((blk_rel, boff, ino))
            }
        }
    }
}

/// Serializes `root` into a deterministic, 4 KiB-padded SquashFS 4.0 LZ4 image
/// matching stock `INITFS` (`flags = 0x04c1`, `block_size = 131_072`, no
/// xattrs, `<= 31 MiB` `slram0`).
pub fn write_squashfs_lz4(
    root: &SquashfsNode,
    modification_time: u32,
) -> Result<(Vec<u8>, SquashfsRepackReport)> {
    if !matches!(root.kind, SquashfsNodeKind::Directory(_)) {
        return Err(Gr4CfwError::SquashfsInvalid(
            "root node must be a directory".to_owned(),
        ));
    }
    let mut id_set = BTreeSet::new();
    let mut counts = InodeCounts::default();
    collect_ids_and_validate(root, &mut id_set, &mut counts, 0)?;
    if counts.total == 0 || counts.total > MAX_INODES {
        return Err(Gr4CfwError::SquashfsInvalid(format!(
            "inode count {} out of range 1..={MAX_INODES}",
            counts.total
        )));
    }
    let id_count = u16::try_from(id_set.len())
        .map_err(|_| Gr4CfwError::SquashfsInvalid("UID/GID table exceeds u16".to_owned()))?;
    let ids: Vec<u32> = id_set.into_iter().collect();
    let id_map: BTreeMap<u32, u16> = ids
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i as u16))
        .collect();

    let mut out = vec![0u8; SUPERBLOCK_LEN];
    // Uncompressed 8-byte LZ4 compressor options: version = 1, flags = 0.
    out.extend_from_slice(&(8u16 | META_UNCOMPRESSED_BIT).to_le_bytes());
    out.extend_from_slice(&SQUASHFS_LZ4_OPT_VERSION.to_le_bytes());
    out.extend_from_slice(&SQUASHFS_LZ4_OPT_FLAGS_DEFAULT.to_le_bytes());

    let mut packer = DataPacker {
        out,
        enc: Lz4Encoder::new(),
        scratch: Vec::with_capacity(SQUASHFS_BLOCK_SIZE as usize + 1024),
        open_frags: Vec::new(),
        dedup: BTreeMap::new(),
        deduplicated_files: 0,
    };

    let mut emitter = TreeEmitter {
        id_map: &id_map,
        packer: &mut packer,
        inode_meta: UncompressedMetaWriter::new(),
        dir_meta: UncompressedMetaWriter::new(),
        export_refs: vec![0u64; counts.total as usize],
        next_ino: 1,
    };
    let (root_blk, root_off, root_ino) = emitter.emit_postorder(root, counts.total + 1)?;
    debug_assert_eq!(root_ino, counts.total);
    let root_inode_ref = (u64::from(root_blk) << 16) | u64::from(root_off);
    let inode_bytes = emitter.inode_meta.finish();
    let dir_bytes = emitter.dir_meta.finish();
    let export_refs = emitter.export_refs;

    let frag_entries = packer.flush_fragments()?;
    let deduplicated_files = packer.deduplicated_files;
    let DataPacker {
        mut out,
        mut enc,
        mut scratch,
        ..
    } = packer;

    let inode_table_start = out.len() as u64;
    out.extend_from_slice(&inode_bytes);

    let directory_table_start = out.len() as u64;
    out.extend_from_slice(&dir_bytes);

    let fragment_table_start = if frag_entries.is_empty() {
        SQUASHFS_NO_TABLE
    } else {
        let mut raw = Vec::with_capacity(frag_entries.len() * FRAG_ENTRY_LEN);
        for fe in &frag_entries {
            raw.extend_from_slice(&fe.start.to_le_bytes());
            raw.extend_from_slice(&fe.size.to_le_bytes());
            raw.extend_from_slice(&0u32.to_le_bytes());
        }
        write_indexed_meta_table(&mut out, &raw, true, &mut enc, &mut scratch)
    };

    let mut export_raw = Vec::with_capacity(export_refs.len() * 8);
    for r in &export_refs {
        export_raw.extend_from_slice(&r.to_le_bytes());
    }
    let export_table_start =
        write_indexed_meta_table(&mut out, &export_raw, false, &mut enc, &mut scratch);

    let mut id_raw = Vec::with_capacity(ids.len() * 4);
    for id in &ids {
        id_raw.extend_from_slice(&id.to_le_bytes());
    }
    let id_table_start = write_indexed_meta_table(&mut out, &id_raw, false, &mut enc, &mut scratch);

    let bytes_used = out.len();
    let padded_len = bytes_used.div_ceil(INITFS_ALIGN_BYTES) * INITFS_ALIGN_BYTES;
    if padded_len > INITFS_SLRAM0_MAX_LEN {
        return Err(Gr4CfwError::LimitExceeded {
            component: "INITFS SquashFS image (slram0)",
            actual: padded_len,
            limit: INITFS_SLRAM0_MAX_LEN,
        });
    }

    let fragment_count = frag_entries.len() as u32;
    out[0..4].copy_from_slice(&SQUASHFS_MAGIC.to_le_bytes());
    out[4..8].copy_from_slice(&counts.total.to_le_bytes());
    out[8..12].copy_from_slice(&modification_time.to_le_bytes());
    out[12..16].copy_from_slice(&SQUASHFS_BLOCK_SIZE.to_le_bytes());
    out[16..20].copy_from_slice(&fragment_count.to_le_bytes());
    out[20..22].copy_from_slice(&SQUASHFS_COMP_LZ4.to_le_bytes());
    out[22..24].copy_from_slice(&SQUASHFS_BLOCK_LOG.to_le_bytes());
    out[24..26].copy_from_slice(&SQUASHFS_STOCK_FLAGS.to_le_bytes());
    out[26..28].copy_from_slice(&id_count.to_le_bytes());
    out[28..30].copy_from_slice(&SQUASHFS_VERSION_MAJOR.to_le_bytes());
    out[30..32].copy_from_slice(&SQUASHFS_VERSION_MINOR.to_le_bytes());
    out[32..40].copy_from_slice(&root_inode_ref.to_le_bytes());
    out[40..48].copy_from_slice(&(bytes_used as u64).to_le_bytes());
    out[48..56].copy_from_slice(&id_table_start.to_le_bytes());
    out[56..64].copy_from_slice(&SQUASHFS_NO_TABLE.to_le_bytes());
    out[64..72].copy_from_slice(&inode_table_start.to_le_bytes());
    out[72..80].copy_from_slice(&directory_table_start.to_le_bytes());
    out[80..88].copy_from_slice(&fragment_table_start.to_le_bytes());
    out[88..96].copy_from_slice(&export_table_start.to_le_bytes());

    let bytes_used_sha256 = sha256_hex(&out[..bytes_used]);
    out.resize(padded_len, 0);
    let padded_sha256 = sha256_hex(&out);

    Ok((
        out,
        SquashfsRepackReport {
            counts,
            fragment_count,
            id_count,
            deduplicated_files,
            block_size: SQUASHFS_BLOCK_SIZE,
            flags: SQUASHFS_STOCK_FLAGS,
            bytes_used,
            padded_len,
            slram0_free_bytes: INITFS_SLRAM0_MAX_LEN - padded_len,
            bytes_used_sha256,
            padded_sha256,
        },
    ))
}

/// Parses an `INITFS` SquashFS 4.0 LZ4 image, applies validated `overlays`,
/// writes a deterministic 4 KiB-padded image (`<= 31 MiB` `slram0`), and
/// verifies the repacked tree matches the expected tree node-for-node.
pub fn repack_initfs_with_overlays(
    stock_initfs: &[u8],
    overlays: &[InitfsOverlay],
) -> Result<(Vec<u8>, SquashfsRepackReport)> {
    let mut tree = parse_squashfs_lz4(stock_initfs)?;
    let mkfs_time = tree.superblock.modification_time;
    apply_initfs_overlays(&mut tree, overlays)?;
    let (repacked, report) = write_squashfs_lz4(&tree.root, mkfs_time)?;
    let decoded = parse_squashfs_lz4(&repacked)?;
    if decoded.counts != tree.counts || decoded.root != tree.root {
        return Err(Gr4CfwError::RoundTripMismatch(
            "repacked INITFS SquashFS tree does not match expected tree".to_owned(),
        ));
    }
    Ok((repacked, report))
}
