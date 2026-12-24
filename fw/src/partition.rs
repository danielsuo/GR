use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt;
use thiserror::Error;

/// Length of each unpacked sub-image header: 8-byte ASCII tag + `u32` flags + `u32` len/count.
pub const PARTITION_HEADER_LEN: usize = 16;
/// Length of each `RES` archive entry header: 32-byte NUL-padded path + `u32` byte length.
const RES_ENTRY_HEADER_LEN: usize = 36;
/// Length of the trailing little-endian `-sum32` checksum word.
const CHECKSUM_TAIL_LEN: usize = 4;

pub const BOOTPARA_LOAD_VA: u32 = 0x3ffe_0300;
pub const BOOT_LOAD_VA: u32 = 0x50b0_0000;
pub const RTOS_LOAD_VA: u32 = 0x5300_0000;
pub const LINUX_LOAD_VA: u32 = 0x4100_0000;
pub const INITFS_LOAD_VA: u32 = 0x4300_0000;

/// Typed sub-image partition tags present in unpacked Ricoh GR III/IIIx/IV firmware images.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum PartitionKind {
    BootPara,
    DramPara,
    PartPara,
    M0,
    Boot,
    Rtos,
    Linux,
    InitFs,
    Sric,
    Cpu,
    ShellCmd,
    IconBin,
    FdrvPara,
    Res,
}

impl PartitionKind {
    /// The 8 partitions that are unconditionally write-forbidden to prevent unrecoverable bricks.
    pub const FORBIDDEN: [Self; 8] = [
        Self::BootPara,
        Self::DramPara,
        Self::PartPara,
        Self::M0,
        Self::Boot,
        Self::Cpu,
        Self::Sric,
        Self::FdrvPara,
    ];

    pub const fn tag(self) -> &'static str {
        match self {
            Self::BootPara => "BOOTPARA",
            Self::DramPara => "DRAMPARA",
            Self::PartPara => "PARTPARA",
            Self::M0 => "M0",
            Self::Boot => "BOOT",
            Self::Rtos => "RTOS",
            Self::Linux => "LINUX",
            Self::InitFs => "INITFS",
            Self::Sric => "SRIC",
            Self::Cpu => "CPU",
            Self::ShellCmd => "SHELLCMD",
            Self::IconBin => "ICONBIN",
            Self::FdrvPara => "FDRVPARA",
            Self::Res => "RES",
        }
    }

    pub fn from_tag(tag: &str) -> Option<Self> {
        match tag {
            "BOOTPARA" => Some(Self::BootPara),
            "DRAMPARA" => Some(Self::DramPara),
            "PARTPARA" => Some(Self::PartPara),
            "M0" => Some(Self::M0),
            "BOOT" => Some(Self::Boot),
            "RTOS" => Some(Self::Rtos),
            "LINUX" => Some(Self::Linux),
            "INITFS" => Some(Self::InitFs),
            "SRIC" => Some(Self::Sric),
            "CPU" => Some(Self::Cpu),
            "SHELLCMD" => Some(Self::ShellCmd),
            "ICONBIN" => Some(Self::IconBin),
            "FDRVPARA" => Some(Self::FdrvPara),
            "RES" => Some(Self::Res),
            _ => None,
        }
    }

    pub const fn load_va(self) -> Option<u32> {
        match self {
            Self::BootPara => Some(BOOTPARA_LOAD_VA),
            Self::Boot => Some(BOOT_LOAD_VA),
            Self::Rtos => Some(RTOS_LOAD_VA),
            Self::Linux => Some(LINUX_LOAD_VA),
            Self::InitFs => Some(INITFS_LOAD_VA),
            _ => None,
        }
    }

    pub const fn safety_policy(self) -> PartitionSafetyPolicy {
        match self {
            Self::BootPara
            | Self::DramPara
            | Self::PartPara
            | Self::M0
            | Self::Boot
            | Self::Cpu
            | Self::Sric
            | Self::FdrvPara => PartitionSafetyPolicy::Forbidden,
            Self::Rtos | Self::Linux => PartitionSafetyPolicy::RestrictedCode,
            Self::InitFs | Self::ShellCmd | Self::IconBin | Self::Res => {
                PartitionSafetyPolicy::UserlandOrAsset
            }
        }
    }
}

impl fmt::Display for PartitionKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.tag())
    }
}

/// Write-safety classification for a firmware partition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartitionSafetyPolicy {
    /// Hard-forbidden: boot parameters, DRAM timings, partition map, M0/BOOT loaders,
    /// body/IBIS sub-MCUs (`CPU`/`SRIC`), and flash-drive parameters (`FDRVPARA`).
    Forbidden,
    /// Main A7RTOS or Core 3 Linux kernel: eligible only for validated in-memory/emulation
    /// patch descriptors (never auto-flashed by this crate).
    RestrictedCode,
    /// Core 3 Linux rootfs, shell table, or UI/resource assets.
    UserlandOrAsset,
}

impl PartitionSafetyPolicy {
    pub const fn allows_patch(self) -> bool {
        !matches!(self, Self::Forbidden)
    }
}

/// Typed safety-fence error returned when attempting to construct an unsafe [`PatchSpec`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SafetyViolation {
    #[error("writes to partition {0} are unconditionally forbidden")]
    ForbiddenPartition(PartitionKind),
    #[error("patch payload must be non-empty")]
    EmptyPatch,
    #[error("patch targets unknown or missing partition {0}")]
    MissingPartition(PartitionKind),
    #[error("patch range 0x{offset:08x}..0x{end:08x} hits header of partition {partition}")]
    HitsPartitionHeader {
        partition: PartitionKind,
        offset: usize,
        end: usize,
    },
    #[error(
        "patch at relative offset 0x{offset:08x} (len {len}) exceeds {partition} payload size {payload_len}"
    )]
    OutOfBounds {
        partition: PartitionKind,
        offset: usize,
        len: usize,
        payload_len: usize,
    },
    #[error(
        "patch range 0x{offset:08x}..0x{end:08x} does not fall inside a single partition payload"
    )]
    OutsidePartitionPayload { offset: usize, end: usize },
}

/// Validated, in-memory-only patch descriptor. Cannot be constructed for any forbidden partition.
///
/// `gr-fw` provides no method to serialize or write a flashable firmware image; this type exists
/// solely as the safety-fenced contract for downstream emulation and volatile-RAM tooling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchSpec {
    partition: PartitionKind,
    payload_offset: usize,
    replacement: Vec<u8>,
}

impl PatchSpec {
    /// Constructs a patch descriptor targeting `partition` at `payload_offset` (relative to the
    /// start of that partition's payload). Rejects all 8 forbidden partitions unconditionally.
    pub fn new(
        partition: PartitionKind,
        payload_offset: usize,
        replacement: Vec<u8>,
    ) -> Result<Self, SafetyViolation> {
        if !partition.safety_policy().allows_patch() {
            return Err(SafetyViolation::ForbiddenPartition(partition));
        }
        if replacement.is_empty() {
            return Err(SafetyViolation::EmptyPatch);
        }
        Ok(Self {
            partition,
            payload_offset,
            replacement,
        })
    }

    /// Constructs a patch descriptor and verifies it fits within `partition` in `table`.
    pub fn for_partition(
        table: &PartitionTable,
        partition: PartitionKind,
        payload_offset: usize,
        replacement: Vec<u8>,
    ) -> Result<Self, SafetyViolation> {
        let spec = Self::new(partition, payload_offset, replacement)?;
        let entry = table
            .get(partition)
            .ok_or(SafetyViolation::MissingPartition(partition))?;
        let end = payload_offset.checked_add(spec.replacement.len());
        if end.is_none_or(|e| e > entry.payload_len) {
            return Err(SafetyViolation::OutOfBounds {
                partition,
                offset: payload_offset,
                len: spec.replacement.len(),
                payload_len: entry.payload_len,
            });
        }
        Ok(spec)
    }

    /// Constructs a patch descriptor from a raw unpacked-image file offset, ensuring it does not
    /// touch any forbidden partition (even partially across a boundary), header, or checksum tail.
    pub fn for_file_offset(
        table: &PartitionTable,
        file_offset: usize,
        replacement: Vec<u8>,
    ) -> Result<Self, SafetyViolation> {
        if replacement.is_empty() {
            return Err(SafetyViolation::EmptyPatch);
        }
        let end = file_offset.checked_add(replacement.len()).ok_or(
            SafetyViolation::OutsidePartitionPayload {
                offset: file_offset,
                end: usize::MAX,
            },
        )?;

        // Check forbidden-partition overlap first (header + payload) so a cross-boundary write
        // touching e.g. BOOT or SRIC always reports ForbiddenPartition.
        for entry in &table.entries {
            let overlaps = file_offset < entry.end_offset() && end > entry.header_offset;
            if overlaps && !entry.kind.safety_policy().allows_patch() {
                return Err(SafetyViolation::ForbiddenPartition(entry.kind));
            }
        }

        for entry in &table.entries {
            if file_offset < entry.payload_offset && end > entry.header_offset {
                return Err(SafetyViolation::HitsPartitionHeader {
                    partition: entry.kind,
                    offset: file_offset,
                    end,
                });
            }
            if file_offset >= entry.payload_offset && end <= entry.end_offset() {
                return Self::new(entry.kind, file_offset - entry.payload_offset, replacement);
            }
        }

        Err(SafetyViolation::OutsidePartitionPayload {
            offset: file_offset,
            end,
        })
    }

    pub const fn partition(&self) -> PartitionKind {
        self.partition
    }

    pub const fn payload_offset(&self) -> usize {
        self.payload_offset
    }

    pub fn replacement(&self) -> &[u8] {
        &self.replacement
    }
}

/// Errors produced while reading, validating, or parsing an unpacked firmware image.
#[derive(Debug, Error)]
pub enum FwError {
    #[error("I/O error reading {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("image length {actual} is not a multiple of 4 bytes")]
    UnalignedLength { actual: usize },
    #[error("image length mismatch: expected {expected}, got {actual}")]
    LengthMismatch { expected: usize, actual: usize },
    #[error("image SHA-256 mismatch: expected {expected}, got {actual}")]
    Sha256Mismatch { expected: String, actual: String },
    #[error("unpacked sum_u32_le checksum failed: got 0x{sum:08x}, expected 0x00000000")]
    ChecksumMismatch { sum: u32 },
    #[error("unpacked image has trivial trailing checksum word 0x00000000")]
    TrivialTrailingChecksum,
    #[error("truncated partition header or payload at offset 0x{offset:08x}")]
    Truncated { offset: usize },
    #[error("non-ASCII or malformed partition tag at offset 0x{offset:08x}")]
    MalformedTag { offset: usize },
    #[error("unknown partition tag {tag:?} at offset 0x{offset:08x}")]
    UnknownPartitionTag { tag: String, offset: usize },
    #[error("duplicate partition {0}")]
    DuplicatePartition(PartitionKind),
    #[error("non-zero alignment padding byte 0x{byte:02x} at offset 0x{offset:08x}")]
    NonZeroPadding { offset: usize, byte: u8 },
    #[error("missing required partition {0}")]
    MissingPartition(PartitionKind),
    #[error("partition count mismatch: expected {expected}, got {actual}")]
    PartitionCountMismatch { expected: usize, actual: usize },
    #[error("RES entry count mismatch: expected {expected}, got {actual}")]
    ResCountMismatch { expected: u32, actual: u32 },
    #[error("RTOS virtual address 0x{va:08x} (len {len}) outside 0x{base:08x}..0x{end:08x}")]
    VaOutOfRange {
        va: u32,
        len: usize,
        base: u32,
        end: u32,
    },
    #[error(
        "unexpected ARM32 instruction encoding 0x{insn:08x} at VA 0x{va:08x} (expected {expected})"
    )]
    UnexpectedInstruction {
        va: u32,
        insn: u32,
        expected: &'static str,
    },
    #[error("operation requires GR IV (KB636) firmware, got {0}")]
    UnsupportedModel(String),
}

/// Metadata for a single file inside the terminal `RES` resource archive.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResEntry {
    pub name: String,
    pub data_offset: usize,
    pub data_len: usize,
}

/// Parsed sub-image entry in an unpacked firmware image.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartitionEntry {
    pub kind: PartitionKind,
    pub flags: u32,
    pub header_offset: usize,
    pub payload_offset: usize,
    pub payload_len: usize,
    /// For `RES`, the header's third word is an entry count rather than a byte length.
    pub res_entry_count: Option<u32>,
    pub load_va: Option<u32>,
    pub policy: PartitionSafetyPolicy,
}

impl PartitionEntry {
    pub const fn end_offset(&self) -> usize {
        self.payload_offset + self.payload_len
    }
}

/// Complete parsed partition layout of an unpacked Ricoh GR firmware image.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartitionTable {
    pub total_len: usize,
    pub entries: Vec<PartitionEntry>,
    pub res_entries: Vec<ResEntry>,
    pub alignment_pad_len: usize,
    pub trailing_checksum_word: u32,
}

impl PartitionTable {
    pub fn get(&self, kind: PartitionKind) -> Option<&PartitionEntry> {
        self.entries.iter().find(|e| e.kind == kind)
    }
}

/// Computes the modular 32-bit little-endian word sum over `data`.
pub fn sum_u32_le(data: &[u8]) -> Result<u32, FwError> {
    if !data.len().is_multiple_of(4) {
        return Err(FwError::UnalignedLength { actual: data.len() });
    }
    let mut acc = 0u32;
    for chunk in data.chunks_exact(4) {
        acc = acc.wrapping_add(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(acc)
}

/// Verifies `FwDecoder`'s decoded-image integrity check: 4-byte aligned, `sum_u32_le == 0`,
/// and non-zero trailing checksum word.
pub fn verify_unpacked_checksum(data: &[u8]) -> Result<u32, FwError> {
    if data.len() < CHECKSUM_TAIL_LEN {
        return Err(FwError::Truncated { offset: data.len() });
    }
    let sum = sum_u32_le(data)?;
    if sum != 0 {
        return Err(FwError::ChecksumMismatch { sum });
    }
    let tail_off = data.len() - CHECKSUM_TAIL_LEN;
    let tail = read_u32_le(data, tail_off);
    if tail == 0 {
        return Err(FwError::TrivialTrailingChecksum);
    }
    Ok(tail)
}

/// Computes lowercase hexadecimal SHA-256 of `data`.
pub fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    hex::encode(digest)
}

fn read_u32_le(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
    ])
}

fn parse_nul_padded_ascii(raw: &[u8], offset: usize) -> Result<&str, FwError> {
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    if raw[end..].iter().any(|&b| b != 0) {
        return Err(FwError::MalformedTag { offset });
    }
    let head = &raw[..end];
    if head.is_empty() || !head.iter().all(|&b| (0x20..0x7f).contains(&b)) {
        return Err(FwError::MalformedTag { offset });
    }
    std::str::from_utf8(head).map_err(|_| FwError::MalformedTag { offset })
}

/// Parses all 16-byte tagged partitions from an unpacked firmware buffer (including the
/// `RES` file archive, 0..3 zero alignment-padding bytes, and the trailing 4-byte checksum word).
pub fn parse_partitions(data: &[u8]) -> Result<PartitionTable, FwError> {
    if !data.len().is_multiple_of(4) {
        return Err(FwError::UnalignedLength { actual: data.len() });
    }
    if data.len() < CHECKSUM_TAIL_LEN {
        return Err(FwError::Truncated { offset: data.len() });
    }
    let body_end = data.len() - CHECKSUM_TAIL_LEN;
    let trailing_checksum_word = read_u32_le(data, body_end);

    let mut entries: Vec<PartitionEntry> = Vec::with_capacity(14);
    let mut res_entries: Vec<ResEntry> = Vec::new();
    let mut off = 0usize;
    let mut alignment_pad_len = 0usize;

    while off < body_end {
        if body_end - off < PARTITION_HEADER_LEN {
            return Err(FwError::Truncated { offset: off });
        }
        let tag_str = parse_nul_padded_ascii(&data[off..off + 8], off)?;
        let kind =
            PartitionKind::from_tag(tag_str).ok_or_else(|| FwError::UnknownPartitionTag {
                tag: tag_str.to_owned(),
                offset: off,
            })?;
        if entries.iter().any(|e| e.kind == kind) {
            return Err(FwError::DuplicatePartition(kind));
        }

        let flags = read_u32_le(data, off + 8);
        let len_or_count = read_u32_le(data, off + 12);
        let payload_offset = off + PARTITION_HEADER_LEN;

        if kind == PartitionKind::Res {
            let mut cursor = payload_offset;
            res_entries.reserve(len_or_count.min(1024) as usize);
            for _ in 0..len_or_count {
                if body_end.saturating_sub(cursor) < RES_ENTRY_HEADER_LEN {
                    return Err(FwError::Truncated { offset: cursor });
                }
                let name = parse_nul_padded_ascii(&data[cursor..cursor + 32], cursor)?.to_owned();
                let data_len = read_u32_le(data, cursor + 32) as usize;
                let data_offset = cursor + RES_ENTRY_HEADER_LEN;
                let next = data_offset
                    .checked_add(data_len)
                    .filter(|&n| n <= body_end)
                    .ok_or(FwError::Truncated { offset: cursor })?;
                res_entries.push(ResEntry {
                    name,
                    data_offset,
                    data_len,
                });
                cursor = next;
            }
            let payload_len = cursor - payload_offset;
            entries.push(PartitionEntry {
                kind,
                flags,
                header_offset: off,
                payload_offset,
                payload_len,
                res_entry_count: Some(len_or_count),
                load_va: kind.load_va(),
                policy: kind.safety_policy(),
            });

            let pad = (4 - (cursor % 4)) % 4;
            if cursor + pad > body_end {
                return Err(FwError::Truncated { offset: cursor });
            }
            for i in 0..pad {
                let byte = data[cursor + i];
                if byte != 0 {
                    return Err(FwError::NonZeroPadding {
                        offset: cursor + i,
                        byte,
                    });
                }
            }
            alignment_pad_len = pad;
            off = cursor + pad;
        } else {
            let payload_len = len_or_count as usize;
            let next = payload_offset
                .checked_add(payload_len)
                .filter(|&n| n <= body_end)
                .ok_or(FwError::Truncated { offset: off })?;
            entries.push(PartitionEntry {
                kind,
                flags,
                header_offset: off,
                payload_offset,
                payload_len,
                res_entry_count: None,
                load_va: kind.load_va(),
                policy: kind.safety_policy(),
            });
            off = next;
        }
    }

    Ok(PartitionTable {
        total_len: data.len(),
        entries,
        res_entries,
        alignment_pad_len,
        trailing_checksum_word,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_part(buf: &mut Vec<u8>, tag: &str, flags: u32, payload: &[u8]) {
        let mut t = [0u8; 8];
        t[..tag.len()].copy_from_slice(tag.as_bytes());
        buf.extend_from_slice(&t);
        buf.extend_from_slice(&flags.to_le_bytes());
        buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(payload);
    }

    fn build_synthetic_image() -> Vec<u8> {
        let mut buf = Vec::new();
        for kind in [
            PartitionKind::BootPara,
            PartitionKind::DramPara,
            PartitionKind::PartPara,
            PartitionKind::M0,
            PartitionKind::Boot,
            PartitionKind::Rtos,
            PartitionKind::Linux,
            PartitionKind::InitFs,
            PartitionKind::Sric,
            PartitionKind::Cpu,
            PartitionKind::ShellCmd,
            PartitionKind::IconBin,
            PartitionKind::FdrvPara,
        ] {
            push_part(&mut buf, kind.tag(), 0x0001_0004, &[0x11; 8]);
        }
        // RES with 1 entry of 3 bytes (forces 1 byte of 4-byte alignment padding).
        let mut t = [0u8; 8];
        t[..3].copy_from_slice(b"RES");
        buf.extend_from_slice(&t);
        buf.extend_from_slice(&0xffff_0006u32.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        let mut name = [0u8; 32];
        name[..8].copy_from_slice(b"A:\\t.dat");
        buf.extend_from_slice(&name);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&[1, 2, 3]);
        buf.push(0); // 4-byte alignment pad

        let s = sum_u32_le(&buf).expect("aligned synthetic body");
        buf.extend_from_slice(&0u32.wrapping_sub(s).to_le_bytes());
        buf
    }

    #[test]
    fn safety_fence_rejects_all_eight_forbidden_partitions() {
        let img = build_synthetic_image();
        let table = parse_partitions(&img).expect("parse synthetic");

        for kind in PartitionKind::FORBIDDEN {
            assert_eq!(kind.safety_policy(), PartitionSafetyPolicy::Forbidden);
            assert_eq!(
                PatchSpec::new(kind, 0, vec![0xAA]),
                Err(SafetyViolation::ForbiddenPartition(kind))
            );
            assert_eq!(
                PatchSpec::for_partition(&table, kind, 0, vec![0xAA]),
                Err(SafetyViolation::ForbiddenPartition(kind))
            );
            let entry = table.get(kind).expect("present");
            assert_eq!(
                PatchSpec::for_file_offset(&table, entry.payload_offset, vec![0xAA]),
                Err(SafetyViolation::ForbiddenPartition(kind))
            );
            assert_eq!(
                PatchSpec::for_file_offset(&table, entry.header_offset, vec![0xAA]),
                Err(SafetyViolation::ForbiddenPartition(kind))
            );
        }

        // Cross-boundary write starting in INITFS and spilling 1 byte into SRIC header is rejected
        // as ForbiddenPartition(Sric).
        let initfs = table.get(PartitionKind::InitFs).expect("initfs");
        assert_eq!(
            PatchSpec::for_file_offset(&table, initfs.end_offset() - 1, vec![0x01, 0x02]),
            Err(SafetyViolation::ForbiddenPartition(PartitionKind::Sric))
        );

        // Cross-boundary write starting in BOOT and spilling into RTOS is rejected as Boot.
        let boot = table.get(PartitionKind::Boot).expect("boot");
        assert_eq!(
            PatchSpec::for_file_offset(&table, boot.end_offset() - 1, vec![0x01, 0x02]),
            Err(SafetyViolation::ForbiddenPartition(PartitionKind::Boot))
        );
    }

    #[test]
    fn safety_fence_allows_in_bounds_rtos_and_initfs_and_rejects_headers_and_tail() {
        let img = build_synthetic_image();
        let table = parse_partitions(&img).expect("parse synthetic");
        let rtos = table.get(PartitionKind::Rtos).expect("rtos");

        let ok = PatchSpec::for_file_offset(&table, rtos.payload_offset + 2, vec![1, 2, 3, 4])
            .expect("valid rtos patch");
        assert_eq!(ok.partition(), PartitionKind::Rtos);
        assert_eq!(ok.payload_offset(), 2);
        assert_eq!(ok.replacement(), &[1, 2, 3, 4]);

        assert_eq!(
            PatchSpec::new(PartitionKind::Rtos, 0, vec![]),
            Err(SafetyViolation::EmptyPatch)
        );
        assert!(matches!(
            PatchSpec::for_partition(&table, PartitionKind::Rtos, 6, vec![1, 2, 3]),
            Err(SafetyViolation::OutOfBounds { .. })
        ));
        assert!(matches!(
            PatchSpec::for_file_offset(&table, rtos.header_offset, vec![1]),
            Err(SafetyViolation::HitsPartitionHeader {
                partition: PartitionKind::Rtos,
                ..
            })
        ));
        assert!(matches!(
            PatchSpec::for_file_offset(&table, img.len() - 4, vec![1]),
            Err(SafetyViolation::OutsidePartitionPayload { .. })
        ));
    }

    #[test]
    fn checksum_and_res_padding_validation() {
        let mut img = build_synthetic_image();
        let tail = verify_unpacked_checksum(&img).expect("valid checksum");
        assert_ne!(tail, 0);

        let table = parse_partitions(&img).expect("parse");
        assert_eq!(table.entries.len(), 14);
        assert_eq!(table.res_entries.len(), 1);
        assert_eq!(table.res_entries[0].name, "A:\\t.dat");
        assert_eq!(table.alignment_pad_len, 1);

        // Corrupt padding byte.
        let pad_idx = img.len() - 5;
        img[pad_idx] = 0xFF;
        assert!(matches!(
            parse_partitions(&img),
            Err(FwError::NonZeroPadding { byte: 0xFF, .. })
        ));
        assert!(matches!(
            verify_unpacked_checksum(&img),
            Err(FwError::ChecksumMismatch { .. })
        ));

        // Trivial all-zero image fails trailing-word check.
        assert!(matches!(
            verify_unpacked_checksum(&[0u8; 8]),
            Err(FwError::TrivialTrailingChecksum)
        ));
        // Unaligned image fails.
        assert!(matches!(
            sum_u32_le(&[0u8; 6]),
            Err(FwError::UnalignedLength { actual: 6 })
        ));
    }
}
