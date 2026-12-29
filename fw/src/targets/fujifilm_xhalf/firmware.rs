//! `Ver.2.00` `FPUPDATE.DAT` streaming verifier (`G1`), extensible `PatchProfile` (`P1` default,
//! `P2` alternative, optional `V0` sub-version bump, custom multi-word `DRAM CODE` profiles),
//! streaming `SUNP BURN FILE` pre-truncation & patcher, exact `fw+0x1fc` additive `u32` checksum
//! (`I3`/`I4`/`G6`), Stage-1 `ISP` immutability proof (`I1`/`G5`), and `firmware.brn` recovery
//! builder (`SPEC.md` §2.2–§2.4, §4.3–§4.4, §5.1–§5.2, §5.5, §8.1).

use std::io::{Read, Write};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::constants::*;
use super::error::{Result, X5Error};
use super::fif1::{ColdBinInfo, LeniqArchive, LscArchive};
use super::patch_v1::{v1_word_patches, CaveZeroSpan, V1_CAVE_SPANS};

// ---------------------------------------------------------------------------
// Streaming additive-zero `u32` LE checksum (`fw+0x1fc`, SPEC.md §4.4)
// ---------------------------------------------------------------------------

/// Streaming 32-bit little-endian additive checksum matching `CardUpdate` (`VA 0x405efdf0` ->
/// `0x40057d68..0x40057dc8`) and Stage-1 `ISP` (`ISP VA 0x40018400..0x40018418`).
///
/// Handles arbitrary chunk boundaries and non-4-byte-aligned image lengths (zero-padding trailing
/// `1..=3` bytes in little-endian byte positions, e.g. `0x09e1d16a % 4 == 2`, tail `ff ff` ->
/// `0x0000ffff`).
#[derive(Debug, Default, Clone, Copy)]
pub struct BrnChecksumHasher {
    sum: u32,
    tail: [u8; 4],
    tail_len: usize,
    total_bytes: u64,
}

impl BrnChecksumHasher {
    pub const fn new() -> Self {
        Self {
            sum: 0,
            tail: [0; 4],
            tail_len: 0,
            total_bytes: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes += data.len() as u64;
        if self.tail_len > 0 {
            let need = (4 - self.tail_len).min(data.len());
            self.tail[self.tail_len..self.tail_len + need].copy_from_slice(&data[..need]);
            self.tail_len += need;
            data = &data[need..];
            if self.tail_len == 4 {
                self.sum = self.sum.wrapping_add(u32::from_le_bytes(self.tail));
                self.tail = [0; 4];
                self.tail_len = 0;
            }
        }
        let mut chunks = data.chunks_exact(4);
        for word in &mut chunks {
            let w = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
            self.sum = self.sum.wrapping_add(w);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            self.tail[..rem.len()].copy_from_slice(rem);
            self.tail_len = rem.len();
        }
    }

    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    pub const fn finalize(self) -> u32 {
        if self.tail_len == 0 {
            self.sum
        } else {
            let mut padded = [0u8; 4];
            let mut i = 0;
            while i < self.tail_len {
                padded[i] = self.tail[i];
                i += 1;
            }
            self.sum.wrapping_add(u32::from_le_bytes(padded))
        }
    }
}

/// Compute the zero-padded `u32` LE word sum of a complete in-memory slice.
pub fn brn_sum_u32(data: &[u8]) -> u32 {
    let mut h = BrnChecksumHasher::new();
    h.update(data);
    h.finalize()
}

/// Compute the replacement `fw+0x1fc` balancing word given `old_ck` and disjoint 4-byte-aligned
/// `(old_word, new_word)` replacements (`new_ck = (old_ck - sum(new - old)) mod 2^32`, §4.4).
pub fn recompute_brn_checksum(old_ck: u32, edits: &[(u32, u32)]) -> u32 {
    let mut delta = 0u32;
    for &(old_w, new_w) in edits {
        delta = delta.wrapping_add(new_w.wrapping_sub(old_w));
    }
    old_ck.wrapping_sub(delta)
}

// ---------------------------------------------------------------------------
// Extensible `PatchProfile` (SPEC.md §4.3.1, §4.3.2, §4.3.3, §4.4)
// ---------------------------------------------------------------------------

/// One 4-byte-aligned ARM32 word patch strictly inside `DRAM CODE` (`VA 0x40000000..0x40e38400`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WordPatch {
    pub va: u32,
    pub expected_stock: u32,
    pub patched: u32,
    pub description: String,
}

impl WordPatch {
    pub fn new(va: u32, expected_stock: u32, patched: u32, description: impl Into<String>) -> Self {
        Self {
            va,
            expected_stock,
            patched,
            description: description.into(),
        }
    }

    /// Offset inside `DRAM CODE` (`FW1`, `0x00000000..0x00e38400`).
    pub const fn dram_offset(&self) -> Option<u64> {
        dram_va_to_dram_offset(self.va)
    }

    /// Offset inside `FPUPDATE.DAT` / `SUNP BURN FILE` (`0x08fe3d20..0x09e1c120`).
    pub const fn fw_offset(&self) -> Option<u64> {
        dram_va_to_fw_offset(self.va)
    }

    /// Optional `V0` version-banner bump (`fw+0x08fe46c0`: `'6' -> '7'`, `v2.0x00.0x07`).
    pub fn version_bump_v0() -> Self {
        Self::new(
            PATCH_V0_VA,
            PATCH_V0_STOCK_WORD,
            PATCH_V0_PATCHED_WORD,
            "V0: FFSD_BRN sub-version bump v2.0x00.0x06 -> v2.0x00.0x07",
        )
    }
}

/// Built-in canonical patch identifier (`SPEC.md` §4.3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BuiltinPatchId {
    /// Unified `v2.0.0-x.5.1` release patch (17 `DRAM CODE` hunks: 4-row `IMAGE SIZE` `L`/`M`/`S`/
    /// `L+RAW`, persistent `UISETUPO` setting, Main-LCD `RAW` badge, and zero-copy native in-camera
    /// DNG 1.4.0.0 with factory `OpcodeList2` `GainMap`, `OpcodeList3` `WarpRectilinear`,
    /// dual-illuminant color profile, live EXIF/WB, and active Film Simulation `AsShotProfileName`).
    V1,
    /// Legacy diagnostic single-word patch in `snapCfgInit` (`0x4012c31c`).
    P1,
    /// Legacy diagnostic main-`.RAW`-only patch in `cdspSnapRawCbProcess` (`0x40195004`).
    P2,
}

impl BuiltinPatchId {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::V1 => "v1",
            Self::P1 => "p1",
            Self::P2 => "p2",
        }
    }
}

/// Data-driven, validated `DRAM CODE` patch profile.
///
/// Supports canonical single-word profiles (`P1` default, `P2` alternative), optional `V0`
/// sub-version bump (`fw+0x08fe46c0`), and future multi-word `DRAM CODE` profiles (e.g. menu or
/// in-camera DNG hooks) while structurally forbidding edits outside `DRAM CODE` (`I1`/`I2`), to
/// persistent `VerifyOtaFw` (`I3`), or to the disqualified §4.3.2 candidate addresses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchProfile {
    id: String,
    summary: String,
    builtin: Option<BuiltinPatchId>,
    edits: Vec<WordPatch>,
    bump_subversion: bool,
}

impl Default for PatchProfile {
    fn default() -> Self {
        Self::v1()
    }
}

impl PatchProfile {
    /// Unified `v2.0.0-x.5.1` (`V1`, default release): 4-row `IMAGE SIZE` (`L`, `M`, `S`, `L+RAW`),
    /// Main-LCD `RAW` badge, and zero-copy native in-camera DNG 1.4.0.0 (`DSCFxxxx.DNG`) with
    /// factory `OpcodeList2` `GainMap`, `OpcodeList3` `WarpRectilinear`, dual-illuminant color
    /// matrices, and active Film Simulation `AsShotProfileName` (`17` `DRAM CODE` hunks, `0` B in
    /// Stage-1 `ISP` / `DRAMPAR` / `HDR3` / `RES`).
    pub fn v1() -> Self {
        Self {
            id: "v1".to_string(),
            summary: "Unified v2.0.0-x.5.1 (L+RAW menu + HUD RAW badge + native in-camera DNG 1.4 with factory lens & color metadata)".to_string(),
            builtin: Some(BuiltinPatchId::V1),
            edits: v1_word_patches(),
            bump_subversion: false,
        }
    }

    /// Legacy diagnostic `Patch P1`: `snapCfgInit` `VA 0x4012c31c` (`0xe58130ec -> 0xe581c0ec`).
    pub fn p1() -> Self {
        Self {
            id: "p1".to_string(),
            summary: "Patch P1 (snapCfgInit default-on sidecar RAW + DAK)".to_string(),
            builtin: Some(BuiltinPatchId::P1),
            edits: vec![WordPatch::new(
                PATCH_P1_VA,
                PATCH_P1_STOCK_WORD,
                PATCH_P1_PATCHED_WORD,
                "P1: snapCfgInit str r3,[r1,#0xec] -> str r12,[r1,#0xec] (saveRaw=3)",
            )],
            bump_subversion: false,
        }
    }

    /// Alternative `Patch P2`: `cdspSnapRawCbProcess` `VA 0x40195004` (`0x0a000004 -> 0xe1a00000`).
    pub fn p2() -> Self {
        Self {
            id: "p2".to_string(),
            summary: "Patch P2 (cdspSnapRawCbProcess unconditional main RAW)".to_string(),
            builtin: Some(BuiltinPatchId::P2),
            edits: vec![WordPatch::new(
                PATCH_P2_VA,
                PATCH_P2_STOCK_WORD,
                PATCH_P2_PATCHED_WORD,
                "P2: cdspSnapRawCbProcess beq 0x4019501c -> nop",
            )],
            bump_subversion: false,
        }
    }

    /// Enable or disable optional `V0` version bump (`fw+0x08fe46c0`: `v2.0x00.0x06 -> v2.0x00.0x07`).
    pub fn with_version_bump(mut self, enable: bool) -> Self {
        self.bump_subversion = enable;
        self
    }

    /// Construct and validate a custom multi-word `DRAM CODE` patch profile.
    pub fn custom(
        id: impl Into<String>,
        summary: impl Into<String>,
        edits: Vec<WordPatch>,
        bump_subversion: bool,
    ) -> Result<Self> {
        let profile = Self {
            id: id.into(),
            summary: summary.into(),
            builtin: None,
            edits,
            bump_subversion,
        };
        profile.validate()?;
        Ok(profile)
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn summary(&self) -> &str {
        &self.summary
    }

    pub const fn builtin(&self) -> Option<BuiltinPatchId> {
        self.builtin
    }

    pub const fn bump_subversion(&self) -> bool {
        self.bump_subversion
    }

    pub fn base_edits(&self) -> &[WordPatch] {
        &self.edits
    }

    /// Validate all edits (including optional `V0` bump) and return them sorted by ascending VA.
    pub fn validate(&self) -> Result<Vec<WordPatch>> {
        if self.id.is_empty()
            || self.id.len() > 64
            || !self
                .id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return Err(X5Error::PatchProfileForbidden(
                "profile id must be 1..=64 ASCII [A-Za-z0-9_-] characters".to_string(),
            ));
        }
        if self.edits.is_empty() {
            return Err(X5Error::PatchProfileForbidden(
                "patch profile must contain at least one DRAM CODE word edit".to_string(),
            ));
        }

        let mut all = self.edits.clone();
        if self.bump_subversion {
            all.push(WordPatch::version_bump_v0());
        }

        for edit in &all {
            if edit.va % 4 != 0 {
                return Err(X5Error::PatchProfileForbidden(format!(
                    "VA 0x{:08x} is not 4-byte aligned",
                    edit.va
                )));
            }
            if !(DRAM_LOAD_BASE_VA..DRAM_LOAD_END_VA).contains(&edit.va) {
                return Err(X5Error::PatchProfileForbidden(format!(
                    "VA 0x{:08x} lies outside DRAM CODE [0x{DRAM_LOAD_BASE_VA:08x}..0x{DRAM_LOAD_END_VA:08x})",
                    edit.va
                )));
            }
            if edit.expected_stock == edit.patched {
                return Err(X5Error::PatchProfileForbidden(format!(
                    "VA 0x{:08x} is a no-op (0x{:08x} == 0x{:08x})",
                    edit.va, edit.expected_stock, edit.patched
                )));
            }
            if edit.va == DISQUALIFIED_SNAPREDO_VA {
                return Err(X5Error::PatchProfileForbidden(
                    "VA 0x40196044 is disqualified (cdsp_snapredo.c descriptor, SPEC.md §4.3.2)"
                        .to_string(),
                ));
            }
            if edit.va == DISQUALIFIED_DARK_ONLY_VA {
                return Err(X5Error::PatchProfileForbidden(
                    "VA 0x401618bc is restricted (Long Exposure NR .DAK-only site, SPEC.md §4.3.2)"
                        .to_string(),
                ));
            }
            if (VERIFY_OTA_FW_VA..VERIFY_OTA_FW_END_VA).contains(&edit.va) {
                return Err(X5Error::PatchProfileForbidden(format!(
                    "invariant I3 forbids persistent flash patch to VerifyOtaFw (VA 0x{:08x})",
                    edit.va
                )));
            }
        }

        all.sort_by_key(|e| e.va);
        for pair in all.windows(2) {
            if pair[0].va == pair[1].va {
                return Err(X5Error::PatchProfileForbidden(format!(
                    "duplicate patch target VA 0x{:08x}",
                    pair[0].va
                )));
            }
        }
        Ok(all)
    }

    /// Compute the exact balancing `fw+0x1fc` `brn_checksum` word for this profile (`§4.4`).
    pub fn expected_brn_checksum(&self) -> Result<u32> {
        let all = self.validate()?;
        let pairs: Vec<(u32, u32)> = all.iter().map(|e| (e.expected_stock, e.patched)).collect();
        Ok(recompute_brn_checksum(STOCK_BRN_CHECKSUM, &pairs))
    }

    /// Expected `fw+` offsets modified in a Path 2B `.brn` image (sorted ascending, incl. `0x1fc`).
    pub fn allowlisted_brn_offsets(&self) -> Result<Vec<u64>> {
        let all = self.validate()?;
        let mut offs = Vec::with_capacity(1 + all.len());
        offs.push(BRN_CHECKSUM_OFFSET);
        for e in &all {
            offs.push(DRAM_CODE_OFFSET + (e.va - DRAM_LOAD_BASE_VA) as u64);
        }
        Ok(offs)
    }

    /// Expected `dram+` offsets modified in a Path 2A `X5_DRAM.BIN` image (sorted ascending).
    pub fn allowlisted_dram_offsets(&self) -> Result<Vec<u64>> {
        let all = self.validate()?;
        Ok(all
            .iter()
            .map(|e| (e.va - DRAM_LOAD_BASE_VA) as u64)
            .collect())
    }

    /// Locked `DRAM CODE` SHA-256 digest for built-in canonical profiles (`SPEC.md` §4.4).
    pub const fn expected_dram_sha256(&self) -> Option<[u8; 32]> {
        match (self.builtin, self.bump_subversion) {
            (Some(BuiltinPatchId::V1), false) => Some(SHA256_DRAM_V1_V6),
            (Some(BuiltinPatchId::V1), true) => Some(SHA256_DRAM_V1_V7),
            (Some(BuiltinPatchId::P1), false) => Some(SHA256_DRAM_P1_V6),
            (Some(BuiltinPatchId::P1), true) => Some(SHA256_DRAM_P1_V7),
            (Some(BuiltinPatchId::P2), false) => Some(SHA256_DRAM_P2_V6),
            (Some(BuiltinPatchId::P2), true) => Some(SHA256_DRAM_P2_V7),
            (None, _) => None,
        }
    }

    /// Locked full patched `.brn` (`165,794,154` B) SHA-256 digest for built-in profiles.
    pub const fn expected_brn_sha256(&self) -> Option<[u8; 32]> {
        match (self.builtin, self.bump_subversion) {
            (Some(BuiltinPatchId::V1), false) => Some(SHA256_BRN_V1_V6),
            (Some(BuiltinPatchId::V1), true) => Some(SHA256_BRN_V1_V7),
            (Some(BuiltinPatchId::P1), false) => Some(SHA256_BRN_P1_V6),
            (Some(BuiltinPatchId::P1), true) => Some(SHA256_BRN_P1_V7),
            (Some(BuiltinPatchId::P2), false) => Some(SHA256_BRN_P2_V6),
            (Some(BuiltinPatchId::P2), true) => Some(SHA256_BRN_P2_V7),
            (None, _) => None,
        }
    }

    /// Full `DRAM CODE` zero-cave spans whose every 4-byte word must be `0x0000_0000` in stock.
    pub const fn stock_zero_spans(&self) -> &'static [CaveZeroSpan] {
        match self.builtin {
            Some(BuiltinPatchId::V1) => &V1_CAVE_SPANS,
            _ => &[],
        }
    }
}

// ---------------------------------------------------------------------------
// Sub-range capture & hash utilities (constant memory in streaming passes)
// ---------------------------------------------------------------------------

struct RangeSha256 {
    start: u64,
    end: u64,
    hasher: Sha256,
    seen: u64,
}

impl RangeSha256 {
    fn new(start: u64, end: u64) -> Self {
        Self {
            start,
            end,
            hasher: Sha256::new(),
            seen: 0,
        }
    }

    fn observe(&mut self, stream_offset: u64, chunk: &[u8]) {
        let chunk_end = stream_offset + chunk.len() as u64;
        let lo = stream_offset.max(self.start);
        let hi = chunk_end.min(self.end);
        if lo < hi {
            let s = (lo - stream_offset) as usize;
            let e = (hi - stream_offset) as usize;
            self.hasher.update(&chunk[s..e]);
            self.seen += hi - lo;
        }
    }

    fn finalize(self) -> [u8; 32] {
        self.hasher.finalize().into()
    }
}

struct RangeCapture {
    start: u64,
    end: u64,
    buf: Vec<u8>,
}

impl RangeCapture {
    fn new(start: u64, len: usize) -> Self {
        Self {
            start,
            end: start + len as u64,
            buf: Vec::with_capacity(len),
        }
    }

    fn observe(&mut self, stream_offset: u64, chunk: &[u8]) {
        let chunk_end = stream_offset + chunk.len() as u64;
        let lo = stream_offset.max(self.start);
        let hi = chunk_end.min(self.end);
        if lo < hi {
            let s = (lo - stream_offset) as usize;
            let e = (hi - stream_offset) as usize;
            self.buf.extend_from_slice(&chunk[s..e]);
        }
    }
}

/// Parse and verify the `SUNP BURN FILE` 512-byte master header (`SPEC.md` §2.2).
pub fn verify_master_header(hdr: &[u8]) -> Result<u32> {
    if hdr.len() != BRN_HEADER_SIZE as usize {
        return Err(X5Error::FirmwareHeaderInvalid(format!(
            "master header is {} B (expected 512)",
            hdr.len()
        )));
    }
    if hdr[0..16] != BRN_MAGIC {
        return Err(X5Error::FirmwareHeaderInvalid(
            "missing 'SUNP BURN FILE\\0\\0' magic".to_string(),
        ));
    }
    let read_u32 =
        |off: usize| u32::from_le_bytes([hdr[off], hdr[off + 1], hdr[off + 2], hdr[off + 3]]);
    let fields = (
        read_u32(0x10) as u64,
        read_u32(0x14) as u64,
        read_u32(0x18) as u64,
        read_u32(0x1C) as u64,
        read_u32(0x20) as u64,
        read_u32(0x24) as u64,
        read_u32(0x28) as u64,
        read_u32(0x2C),
    );
    let expected = (
        BRN_SIZE,
        HDR1_OFFSET,
        HDR2_OFFSET,
        DRAM_CODE_OFFSET,
        FIRSTBURN_OFFSET,
        HDR3_OFFSET,
        DRAMPAR3_OFFSET,
        FW2_OFFSET,
    );
    if fields != expected {
        return Err(X5Error::FirmwareHeaderInvalid(format!(
            "master header partition table {fields:x?} != expected Ver.2.00 {expected:x?}"
        )));
    }
    if hdr[0x30..0x1FC].iter().any(|&b| b != 0) {
        return Err(X5Error::FirmwareHeaderInvalid(
            "reserved master header bytes 0x30..0x1fc are non-zero".to_string(),
        ));
    }
    Ok(read_u32(0x1FC))
}

/// Parse and verify all 21 `SUNP BURN HDR 3` preserved per-camera VFS paths (`SPEC.md` §2.3).
pub fn parse_and_verify_hdr3(hdr3: &[u8]) -> Result<Vec<String>> {
    if hdr3.len() != HDR3_SIZE {
        return Err(X5Error::FirmwareHeaderInvalid(format!(
            "HDR3 size {} != expected {HDR3_SIZE}",
            hdr3.len()
        )));
    }
    if hdr3[0..16] != HDR3_MAGIC {
        return Err(X5Error::FirmwareHeaderInvalid(
            "missing 'SUNP BURN HDR 3\\0' magic".to_string(),
        ));
    }
    let count = u32::from_le_bytes([hdr3[0x10], hdr3[0x11], hdr3[0x12], hdr3[0x13]]) as usize;
    if count != HDR3_ENTRY_COUNT {
        return Err(X5Error::FirmwareHeaderInvalid(format!(
            "HDR3 count {count} != expected {HDR3_ENTRY_COUNT}"
        )));
    }
    if hdr3[0x14..HDR3_HEADER_SIZE].iter().any(|&b| b != 0) {
        return Err(X5Error::FirmwareHeaderInvalid(
            "HDR3 reserved header bytes 0x14..0x20 are non-zero".to_string(),
        ));
    }

    let mut paths = Vec::with_capacity(HDR3_ENTRY_COUNT);
    for (i, &expected_path) in HDR3_PATHS.iter().enumerate() {
        let rec_start = HDR3_HEADER_SIZE + i * HDR3_RECORD_SIZE;
        let rec = &hdr3[rec_start..rec_start + HDR3_RECORD_SIZE];
        let nul = rec.iter().position(|&b| b == 0).ok_or_else(|| {
            X5Error::FirmwareHeaderInvalid(format!("HDR3[{i:02}] is not NUL-terminated"))
        })?;
        // Note: each 0x70-byte record is a NUL-terminated C string (stock HDR3[03] retains two
        // residual ASCII bytes "IN" after its NUL terminator from the packer's reused buffer).
        let path = core::str::from_utf8(&rec[..nul])
            .map_err(|_| X5Error::FirmwareHeaderInvalid(format!("HDR3[{i:02}] non-ASCII")))?;
        if path != expected_path {
            return Err(X5Error::FirmwareHeaderInvalid(format!(
                "HDR3[{i:02}] mismatch: expected {expected_path:?}, got {path:?}"
            )));
        }
        paths.push(path.to_string());
    }
    Ok(paths)
}

/// Verify the 1,024-byte Ability IAB OTA footer (`fw+0x09e1d26a..0x09e1d66a`, `SPEC.md` §2.2).
pub fn verify_iab_footer(footer: &[u8]) -> Result<()> {
    if footer.len() != IAB_FOOTER_SIZE {
        return Err(X5Error::FirmwareHeaderInvalid(format!(
            "IAB footer is {} B (expected {IAB_FOOTER_SIZE})",
            footer.len()
        )));
    }
    for (i, &b) in footer[..32].iter().enumerate() {
        let expected = (0x20 - i) as u8;
        if b != expected {
            return Err(X5Error::FirmwareHeaderInvalid(
                "IAB footer missing 32-byte descending magic 20..01".to_string(),
            ));
        }
    }
    if &footer[0x20..0x2A] != IAB_FOOTER_SCHEMA {
        return Err(X5Error::FirmwareHeaderInvalid(
            "IAB footer schema is not '0.001.000'".to_string(),
        ));
    }
    let brn_len_34 = u32::from_le_bytes([footer[0x34], footer[0x35], footer[0x36], footer[0x37]]);
    let brn_len_50 = u32::from_le_bytes([footer[0x50], footer[0x51], footer[0x52], footer[0x53]]);
    let sig_len_54 = u32::from_le_bytes([footer[0x54], footer[0x55], footer[0x56], footer[0x57]]);
    if brn_len_34 as u64 != BRN_SIZE
        || brn_len_50 as u64 != BRN_SIZE
        || sig_len_54 as usize != RSA_SIG_SIZE
    {
        return Err(X5Error::FirmwareHeaderInvalid(format!(
            "IAB footer lengths mismatch (brn34=0x{brn_len_34:x}, brn50=0x{brn_len_50:x}, sig=0x{sig_len_54:x})"
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Complete single-pass streaming `FPUPDATE.DAT` verifier (`G1`, `x5 verify-fw`)
// ---------------------------------------------------------------------------

/// Verified cryptographic & structural receipt for official `X-HF1` `Ver.2.00` `FPUPDATE.DAT`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FirmwareVerificationReport {
    pub fpupdate_size: u64,
    pub fpupdate_sha256: String,
    pub brn_size: u64,
    pub brn_sha256: String,
    pub brn_checksum: u32,
    pub brn_sum_u32: u32,
    pub isp_sha256: String,
    pub zimage_sha256: String,
    pub squashfs_sha256: String,
    pub dram_code_sha256: String,
    pub template_lsciq_sha256: String,
    pub template_leniq_sha256: String,
    pub hdr3_paths: Vec<String>,
    pub cold_bin_colddata_offset: usize,
    pub patch_p1_stock_word: u32,
    pub patch_p2_stock_word: u32,
    pub patch_v0_stock_word: u32,
    pub verify_ota_fw_words: [u32; 2],
    pub setup_version_gate_word: u32,
}

/// Gate `G1` witness proving a stock `Ver.2.00` `FPUPDATE.DAT` passed full streaming verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedStockFirmware {
    pub size: u64,
    pub sha256: [u8; 32],
    pub isp_sha256: [u8; 32],
    pub dram_code_sha256: [u8; 32],
}

impl VerifiedStockFirmware {
    /// Validate a deserialized `G1` witness against canonical `Ver.2.00` digests.
    pub fn check(&self) -> Result<()> {
        if self.size != FPUPDATE_SIZE {
            return Err(X5Error::FirmwareSizeMismatch {
                expected: FPUPDATE_SIZE,
                actual: self.size,
            });
        }
        if self.sha256 != SHA256_STOCK_FPUPDATE {
            return Err(X5Error::FirmwareSha256Mismatch {
                component: "FPUPDATE.DAT",
                expected: SHA256_STOCK_FPUPDATE_HEX.to_string(),
                actual: hex_encode_32(&self.sha256),
            });
        }
        if self.isp_sha256 != SHA256_STOCK_ISP {
            return Err(X5Error::Stage1IspModified {
                expected: SHA256_STOCK_ISP_HEX.to_string(),
                actual: hex_encode_32(&self.isp_sha256),
            });
        }
        if self.dram_code_sha256 != SHA256_STOCK_DRAM_CODE {
            return Err(X5Error::FirmwareSha256Mismatch {
                component: "DRAM CODE",
                expected: SHA256_STOCK_DRAM_CODE_HEX.to_string(),
                actual: hex_encode_32(&self.dram_code_sha256),
            });
        }
        Ok(())
    }
}

impl FirmwareVerificationReport {
    pub fn g1_witness(&self) -> VerifiedStockFirmware {
        VerifiedStockFirmware {
            size: FPUPDATE_SIZE,
            sha256: SHA256_STOCK_FPUPDATE,
            isp_sha256: SHA256_STOCK_ISP,
            dram_code_sha256: SHA256_STOCK_DRAM_CODE,
        }
    }
}

/// Push-based single-pass `Ver.2.00` `FPUPDATE.DAT` verifier (`< 2 MiB` internal state).
pub struct StreamingFirmwareVerifier {
    pos: u64,
    full_sha: Sha256,
    brn_sha: RangeSha256,
    brn_sum: BrnChecksumHasher,
    isp_sha: RangeSha256,
    zimage_sha: RangeSha256,
    squashfs_sha: RangeSha256,
    dram_sha: RangeSha256,
    header_cap: RangeCapture,
    isp_entry_cap: RangeCapture,
    hdr1_type_cap: RangeCapture,
    hdr2_cap: RangeCapture,
    cold_cap: RangeCapture,
    leniq_cap: RangeCapture,
    lsciq_cap: RangeCapture,
    v0_cap: RangeCapture,
    p1_cap: RangeCapture,
    p2_cap: RangeCapture,
    vgate_cap: RangeCapture,
    verify_ota_cap: RangeCapture,
    hdr3_cap: RangeCapture,
    drampar3_magic_cap: RangeCapture,
    footer_cap: RangeCapture,
}

impl Default for StreamingFirmwareVerifier {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamingFirmwareVerifier {
    pub fn new() -> Self {
        let vgate_off = DRAM_CODE_OFFSET + (SETUP_VERSION_GATE_VA - DRAM_LOAD_BASE_VA) as u64;
        let vota_off = DRAM_CODE_OFFSET + (VERIFY_OTA_FW_VA - DRAM_LOAD_BASE_VA) as u64;
        Self {
            pos: 0,
            full_sha: Sha256::new(),
            brn_sha: RangeSha256::new(0, BRN_SIZE),
            brn_sum: BrnChecksumHasher::new(),
            isp_sha: RangeSha256::new(ISP_OFFSET, ISP_END),
            zimage_sha: RangeSha256::new(ZIMAGE_OFFSET, ZIMAGE_END),
            squashfs_sha: RangeSha256::new(SQUASHFS_OFFSET, SQUASHFS_END),
            dram_sha: RangeSha256::new(DRAM_CODE_OFFSET, DRAM_CODE_END),
            header_cap: RangeCapture::new(0, BRN_HEADER_SIZE as usize),
            isp_entry_cap: RangeCapture::new(ISP_OFFSET, 4),
            hdr1_type_cap: RangeCapture::new(HDR1_OFFSET + HDR1_STORAGE_TYPE_REL as u64, 4),
            hdr2_cap: RangeCapture::new(HDR2_OFFSET, 0x20),
            cold_cap: RangeCapture::new(TEMPLATE_COLD_BIN_OFFSET, TEMPLATE_COLD_BIN_SIZE),
            leniq_cap: RangeCapture::new(TEMPLATE_LENIQ_BIN_OFFSET, TEMPLATE_LENIQ_BIN_SIZE),
            lsciq_cap: RangeCapture::new(TEMPLATE_LSCIQ_BIN_OFFSET, TEMPLATE_LSCIQ_BIN_SIZE),
            v0_cap: RangeCapture::new(PATCH_V0_FW_OFFSET, 4),
            p1_cap: RangeCapture::new(PATCH_P1_FW_OFFSET, 4),
            p2_cap: RangeCapture::new(PATCH_P2_FW_OFFSET, 4),
            vgate_cap: RangeCapture::new(vgate_off, 4),
            verify_ota_cap: RangeCapture::new(vota_off, 8),
            hdr3_cap: RangeCapture::new(HDR3_OFFSET, HDR3_SIZE),
            drampar3_magic_cap: RangeCapture::new(DRAMPAR3_OFFSET, 8),
            footer_cap: RangeCapture::new(IAB_FOOTER_OFFSET, IAB_FOOTER_SIZE),
        }
    }

    pub fn update(&mut self, chunk: &[u8]) -> Result<()> {
        if chunk.is_empty() {
            return Ok(());
        }
        let next_pos =
            self.pos
                .checked_add(chunk.len() as u64)
                .ok_or(X5Error::FirmwareSizeMismatch {
                    expected: FPUPDATE_SIZE,
                    actual: u64::MAX,
                })?;
        if next_pos > FPUPDATE_SIZE {
            return Err(X5Error::FirmwareSizeMismatch {
                expected: FPUPDATE_SIZE,
                actual: next_pos,
            });
        }

        let off = self.pos;
        self.full_sha.update(chunk);
        self.brn_sha.observe(off, chunk);
        if off < BRN_SIZE {
            let brn_take = ((BRN_SIZE - off) as usize).min(chunk.len());
            self.brn_sum.update(&chunk[..brn_take]);
        }
        self.isp_sha.observe(off, chunk);
        self.zimage_sha.observe(off, chunk);
        self.squashfs_sha.observe(off, chunk);
        self.dram_sha.observe(off, chunk);

        self.header_cap.observe(off, chunk);
        self.isp_entry_cap.observe(off, chunk);
        self.hdr1_type_cap.observe(off, chunk);
        self.hdr2_cap.observe(off, chunk);
        self.cold_cap.observe(off, chunk);
        self.leniq_cap.observe(off, chunk);
        self.lsciq_cap.observe(off, chunk);
        self.v0_cap.observe(off, chunk);
        self.p1_cap.observe(off, chunk);
        self.p2_cap.observe(off, chunk);
        self.vgate_cap.observe(off, chunk);
        self.verify_ota_cap.observe(off, chunk);
        self.hdr3_cap.observe(off, chunk);
        self.drampar3_magic_cap.observe(off, chunk);
        self.footer_cap.observe(off, chunk);

        self.pos = next_pos;
        Ok(())
    }

    pub fn finish(self) -> Result<FirmwareVerificationReport> {
        if self.pos != FPUPDATE_SIZE {
            return Err(X5Error::FirmwareSizeMismatch {
                expected: FPUPDATE_SIZE,
                actual: self.pos,
            });
        }

        let fpupdate_sha: [u8; 32] = self.full_sha.finalize().into();
        if fpupdate_sha != SHA256_STOCK_FPUPDATE {
            return Err(X5Error::FirmwareSha256Mismatch {
                component: "FPUPDATE.DAT",
                expected: SHA256_STOCK_FPUPDATE_HEX.to_string(),
                actual: hex_encode_32(&fpupdate_sha),
            });
        }

        let brn_checksum = verify_master_header(&self.header_cap.buf)?;
        if brn_checksum != STOCK_BRN_CHECKSUM {
            return Err(X5Error::FirmwareHeaderInvalid(format!(
                "stock brn_checksum 0x{brn_checksum:08x} != 0x{STOCK_BRN_CHECKSUM:08x}"
            )));
        }

        let brn_sum_u32 = self.brn_sum.finalize();
        if brn_sum_u32 != 0 {
            return Err(X5Error::FirmwareChecksumNonzero { sum: brn_sum_u32 });
        }

        let check_digest =
            |component: &'static str, got: [u8; 32], exp: [u8; 32], exp_hex: &str| -> Result<()> {
                if got != exp {
                    return Err(X5Error::FirmwareSha256Mismatch {
                        component,
                        expected: exp_hex.to_string(),
                        actual: hex_encode_32(&got),
                    });
                }
                Ok(())
            };

        let brn_sha = self.brn_sha.finalize();
        check_digest(
            "SUNP BURN FILE",
            brn_sha,
            SHA256_STOCK_BRN,
            SHA256_STOCK_BRN_HEX,
        )?;

        let isp_sha = self.isp_sha.finalize();
        if isp_sha != SHA256_STOCK_ISP {
            return Err(X5Error::Stage1IspModified {
                expected: SHA256_STOCK_ISP_HEX.to_string(),
                actual: hex_encode_32(&isp_sha),
            });
        }

        let isp_entry = u32_le(&self.isp_entry_cap.buf);
        if isp_entry != ISP_ENTRY_WORD {
            return Err(X5Error::FirmwareHeaderInvalid(format!(
                "Stage-1 ISP entry word 0x{isp_entry:08x} != 0x{ISP_ENTRY_WORD:08x}"
            )));
        }

        let storage_type = u32_le(&self.hdr1_type_cap.buf);
        if storage_type != HDR1_STORAGE_TYPE_NAND {
            return Err(X5Error::FirmwareHeaderInvalid(format!(
                "HDR1 storage type {storage_type} != {HDR1_STORAGE_TYPE_NAND} (NAND)"
            )));
        }

        if self.hdr2_cap.buf[..16] != HDR2_MAGIC
            || u32_le(&self.hdr2_cap.buf[0x10..0x14]) != HDR2_EXPECTED_COUNT
        {
            return Err(X5Error::FirmwareHeaderInvalid(
                "HDR2 magic or record count invalid".to_string(),
            ));
        }

        let zimage_sha = self.zimage_sha.finalize();
        check_digest(
            "Linux zImage",
            zimage_sha,
            SHA256_STOCK_ZIMAGE,
            SHA256_STOCK_ZIMAGE_HEX,
        )?;

        let squashfs_sha = self.squashfs_sha.finalize();
        check_digest(
            "Linux SquashFS",
            squashfs_sha,
            SHA256_STOCK_SQUASHFS,
            SHA256_STOCK_SQUASHFS_HEX,
        )?;

        let dram_sha = self.dram_sha.finalize();
        check_digest(
            "DRAM CODE",
            dram_sha,
            SHA256_STOCK_DRAM_CODE,
            SHA256_STOCK_DRAM_CODE_HEX,
        )?;

        let hdr3_paths = parse_and_verify_hdr3(&self.hdr3_cap.buf)?;

        if self.drampar3_magic_cap.buf.as_slice() != DRAMPAR3_MAGIC {
            return Err(X5Error::FirmwareHeaderInvalid(
                "missing DRAMPAR3 magic".to_string(),
            ));
        }

        verify_iab_footer(&self.footer_cap.buf)?;

        // Verify template FIF1 archives inside RES A (COLD.BIN, LSCIQ.BIN, LENIQ.BIN).
        let cold = ColdBinInfo::parse(&self.cold_cap.buf)?;
        let lsciq_sha = sha256_bytes(&self.lsciq_cap.buf);
        check_digest(
            "A:\\RO_RES\\IQ\\LSCIQ.BIN",
            lsciq_sha,
            SHA256_TEMPLATE_LSCIQ,
            SHA256_TEMPLATE_LSCIQ_HEX,
        )?;
        let lsc = LscArchive::parse(&self.lsciq_cap.buf)?;
        if lsc.tables.len() != 16 || lsc.has_calibrated_per_unit() {
            return Err(X5Error::FirmwareHeaderInvalid(
                "unexpected stock LSCIQ.BIN table layout".to_string(),
            ));
        }

        let leniq_sha = sha256_bytes(&self.leniq_cap.buf);
        check_digest(
            "A:\\RO_RES\\IQ\\LENIQ.BIN",
            leniq_sha,
            SHA256_TEMPLATE_LENIQ,
            SHA256_TEMPLATE_LENIQ_HEX,
        )?;
        let _ = LeniqArchive::parse(&self.leniq_cap.buf)?;

        let p1_word = u32_le(&self.p1_cap.buf);
        if p1_word != PATCH_P1_STOCK_WORD {
            return Err(X5Error::PatchWordMismatch {
                va: PATCH_P1_VA,
                fw_offset: PATCH_P1_FW_OFFSET,
                expected: PATCH_P1_STOCK_WORD,
                actual: p1_word,
            });
        }
        let p2_word = u32_le(&self.p2_cap.buf);
        if p2_word != PATCH_P2_STOCK_WORD {
            return Err(X5Error::PatchWordMismatch {
                va: PATCH_P2_VA,
                fw_offset: PATCH_P2_FW_OFFSET,
                expected: PATCH_P2_STOCK_WORD,
                actual: p2_word,
            });
        }
        let v0_word = u32_le(&self.v0_cap.buf);
        if v0_word != PATCH_V0_STOCK_WORD {
            return Err(X5Error::PatchWordMismatch {
                va: PATCH_V0_VA,
                fw_offset: PATCH_V0_FW_OFFSET,
                expected: PATCH_V0_STOCK_WORD,
                actual: v0_word,
            });
        }
        let vota0 = u32_le(&self.verify_ota_cap.buf[0..4]);
        let vota1 = u32_le(&self.verify_ota_cap.buf[4..8]);
        let vgate = u32_le(&self.vgate_cap.buf);
        if vota0 != VERIFY_OTA_FW_STOCK_WORD0
            || vota1 != VERIFY_OTA_FW_STOCK_WORD1
            || vgate != SETUP_VERSION_GATE_STOCK_WORD
        {
            return Err(X5Error::FirmwareHeaderInvalid(
                "VerifyOtaFw or SetupMenuVersionUpCheck stock words mismatch".to_string(),
            ));
        }

        Ok(FirmwareVerificationReport {
            fpupdate_size: FPUPDATE_SIZE,
            fpupdate_sha256: hex_encode_32(&fpupdate_sha),
            brn_size: BRN_SIZE,
            brn_sha256: hex_encode_32(&brn_sha),
            brn_checksum,
            brn_sum_u32,
            isp_sha256: hex_encode_32(&isp_sha),
            zimage_sha256: hex_encode_32(&zimage_sha),
            squashfs_sha256: hex_encode_32(&squashfs_sha),
            dram_code_sha256: hex_encode_32(&dram_sha),
            template_lsciq_sha256: hex_encode_32(&lsciq_sha),
            template_leniq_sha256: hex_encode_32(&leniq_sha),
            hdr3_paths,
            cold_bin_colddata_offset: cold.colddata_offset,
            patch_p1_stock_word: p1_word,
            patch_p2_stock_word: p2_word,
            patch_v0_stock_word: v0_word,
            verify_ota_fw_words: [vota0, vota1],
            setup_version_gate_word: vgate,
        })
    }
}

/// Stream an `FPUPDATE.DAT` reader in `4 MiB` chunks (`< 32 MiB` heap) and verify every `Ver.2.00`
/// digest, header, `HDR3` entry, `FIF1` archive, and stock instruction word (`G1`).
pub fn verify_stock_fpupdate<R: Read>(mut reader: R) -> Result<FirmwareVerificationReport> {
    let mut verifier = StreamingFirmwareVerifier::new();
    let mut buf = vec![0u8; STREAM_CHUNK_SIZE];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        verifier.update(&buf[..n])?;
    }
    verifier.finish()
}

fn u32_le(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

// ---------------------------------------------------------------------------
// Streaming `FPUPDATE.DAT` pre-truncator, patcher (`I1`–`I4`, `G1`, `G5`, `G6`),
// Path 2A `DRAM CODE` builder, and `R2` recovery `firmware.brn` builder
// ---------------------------------------------------------------------------

/// Verified build receipt for a Path 2B patched `.brn` image (`165,794,154` B).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchedBrnReceipt {
    pub profile_id: String,
    pub bump_subversion: bool,
    pub input_fpupdate_sha256: [u8; 32],
    pub output_size: u64,
    pub output_brn_sha256: [u8; 32],
    pub output_dram_sha256: [u8; 32],
    pub output_isp_sha256: [u8; 32],
    pub brn_checksum: u32,
    pub output_sum_u32: u32,
    /// Exact sorted set of `fw+` 4-byte word offsets modified (`{0x1fc} U profile_offsets`).
    pub modified_fw_offsets: Vec<u64>,
    /// Exact count of individual bytes that differ from stock truncated `.brn`.
    pub modified_byte_count: usize,
}

/// Verified build receipt for a Path 2A patched `DRAM CODE` image (`14,910,464` B).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchedDramReceipt {
    pub profile_id: String,
    pub bump_subversion: bool,
    pub input_fpupdate_sha256: [u8; 32],
    pub input_isp_sha256: [u8; 32],
    pub output_size: u64,
    pub output_dram_sha256: [u8; 32],
    /// Exact sorted set of `dram+` 4-byte word offsets modified.
    pub modified_dram_offsets: Vec<u64>,
    pub modified_byte_count: usize,
}

/// Verified build receipt for an `R2` Stage-1 `ISP` recovery `firmware.brn` (`165,794,154` B).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryBrnReceipt {
    pub input_fpupdate_sha256: [u8; 32],
    pub output_size: u64,
    pub output_brn_sha256: [u8; 32],
    pub output_isp_sha256: [u8; 32],
    pub brn_checksum: u32,
    pub output_sum_u32: u32,
}

/// Verified `G6` read-back receipt for a staged `.brn` image on physical SD storage.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrnReadbackReceipt {
    pub size: u64,
    pub sha256: [u8; 32],
    pub isp_sha256: [u8; 32],
    pub brn_checksum: u32,
    pub sum_u32: u32,
}

#[derive(Debug, Clone, Copy)]
struct PlannedWordEdit {
    fw_offset: u64,
    /// `None` only for the `fw+0x1fc` header checksum word.
    va: Option<u32>,
    expected: u32,
    replacement: u32,
}

#[derive(Debug, Clone, Copy)]
struct ContainerSpec {
    fpupdate_size: u64,
    brn_size: u64,
    checksum_offset: u64,
    stock_checksum: u32,
    isp_offset: u64,
    isp_end: u64,
    dram_offset: u64,
    dram_end: u64,
    expected_fpupdate_sha256: [u8; 32],
    expected_isp_sha256: [u8; 32],
    expected_stock_brn_sha256: Option<[u8; 32]>,
    expected_dram_sha256: Option<[u8; 32]>,
    expected_brn_sha256: Option<[u8; 32]>,
}

impl ContainerSpec {
    const fn ver200_patched(
        expected_dram_sha256: Option<[u8; 32]>,
        expected_brn_sha256: Option<[u8; 32]>,
    ) -> Self {
        Self {
            fpupdate_size: FPUPDATE_SIZE,
            brn_size: BRN_SIZE,
            checksum_offset: BRN_CHECKSUM_OFFSET,
            stock_checksum: STOCK_BRN_CHECKSUM,
            isp_offset: ISP_OFFSET,
            isp_end: ISP_END,
            dram_offset: DRAM_CODE_OFFSET,
            dram_end: DRAM_CODE_END,
            expected_fpupdate_sha256: SHA256_STOCK_FPUPDATE,
            expected_isp_sha256: SHA256_STOCK_ISP,
            expected_stock_brn_sha256: None,
            expected_dram_sha256,
            expected_brn_sha256,
        }
    }

    const fn ver200_recovery() -> Self {
        Self {
            fpupdate_size: FPUPDATE_SIZE,
            brn_size: BRN_SIZE,
            checksum_offset: BRN_CHECKSUM_OFFSET,
            stock_checksum: STOCK_BRN_CHECKSUM,
            isp_offset: ISP_OFFSET,
            isp_end: ISP_END,
            dram_offset: DRAM_CODE_OFFSET,
            dram_end: DRAM_CODE_END,
            expected_fpupdate_sha256: SHA256_STOCK_FPUPDATE,
            expected_isp_sha256: SHA256_STOCK_ISP,
            expected_stock_brn_sha256: Some(SHA256_STOCK_BRN),
            expected_dram_sha256: Some(SHA256_STOCK_DRAM_CODE),
            expected_brn_sha256: Some(SHA256_STOCK_BRN),
        }
    }
}

/// Output mode for the unified constant-memory streaming engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EmitWindow {
    FullBrn,
    DramOnly,
}

/// Push-based, constant-memory (`< 1 KiB` internal state) streaming `FPUPDATE.DAT` pre-truncator
/// and `SUNP BURN FILE` patcher usable identically from `x5-cli` (`Read`/`Write`) and `x5-wasm`
/// (`ReadableStream` -> `FileSystemWritableFileStream` in a Web Worker).
pub struct StreamingBrnPatcher {
    profile_id: String,
    bump_subversion: bool,
    new_checksum: u32,
    engine: PatchEngine,
}

fn plan_profile_word_edits(profile: &PatchProfile) -> Result<(u32, Vec<PlannedWordEdit>)> {
    let edits = profile.validate()?;
    let new_checksum = profile.expected_brn_checksum()?;
    let zero_spans = profile.stock_zero_spans();
    let cave_words: usize = zero_spans.iter().map(|s| s.len / 4).sum();
    let mut planned = Vec::with_capacity(1 + edits.len() + cave_words);
    if new_checksum != STOCK_BRN_CHECKSUM {
        planned.push(PlannedWordEdit {
            fw_offset: BRN_CHECKSUM_OFFSET,
            va: None,
            expected: STOCK_BRN_CHECKSUM,
            replacement: new_checksum,
        });
    }
    let mut edit_idx = 0usize;
    let mut span_idx = 0usize;
    let mut span_va = zero_spans.first().map_or(u32::MAX, |s| s.va);
    while edit_idx < edits.len() || span_idx < zero_spans.len() {
        let next_edit_va = edits.get(edit_idx).map_or(u32::MAX, |e| e.va);
        let next_span_va = if span_idx < zero_spans.len() {
            span_va
        } else {
            u32::MAX
        };
        if next_edit_va <= next_span_va {
            let e = &edits[edit_idx];
            planned.push(PlannedWordEdit {
                fw_offset: DRAM_CODE_OFFSET + (e.va - DRAM_LOAD_BASE_VA) as u64,
                va: Some(e.va),
                expected: e.expected_stock,
                replacement: e.patched,
            });
            edit_idx += 1;
            if next_edit_va == next_span_va {
                span_va += 4;
                if span_va >= zero_spans[span_idx].end_va() {
                    span_idx += 1;
                    span_va = zero_spans.get(span_idx).map_or(u32::MAX, |s| s.va);
                }
            }
        } else {
            planned.push(PlannedWordEdit {
                fw_offset: DRAM_CODE_OFFSET + (next_span_va - DRAM_LOAD_BASE_VA) as u64,
                va: Some(next_span_va),
                expected: 0,
                replacement: 0,
            });
            span_va += 4;
            if span_va >= zero_spans[span_idx].end_va() {
                span_idx += 1;
                span_va = zero_spans.get(span_idx).map_or(u32::MAX, |s| s.va);
            }
        }
    }
    Ok((new_checksum, planned))
}

impl StreamingBrnPatcher {
    /// Create a streaming Path 2B patcher locked to official `X-HF1` `Ver.2.00` `FPUPDATE.DAT`.
    pub fn new(profile: &PatchProfile) -> Result<Self> {
        let (new_checksum, planned) = plan_profile_word_edits(profile)?;
        let spec = ContainerSpec::ver200_patched(
            profile.expected_dram_sha256(),
            profile.expected_brn_sha256(),
        );
        Ok(Self {
            profile_id: profile.id().to_string(),
            bump_subversion: profile.bump_subversion(),
            new_checksum,
            engine: PatchEngine::new(spec, planned, EmitWindow::FullBrn),
        })
    }

    /// Feed the next input chunk of `FPUPDATE.DAT` (any chunk length, including unaligned) and
    /// invoke `emit` with sequential output chunks of the truncated, patched `.brn`.
    pub fn push<F>(&mut self, chunk: &[u8], emit: &mut F) -> Result<()>
    where
        F: FnMut(&[u8]) -> Result<()>,
    {
        self.engine.push(chunk, emit)
    }

    /// Complete the stream and enforce `G1`, `I1`, `I3`, `I4`, `G5`, and `G6` checksum closure.
    pub fn finish<F>(self, emit: &mut F) -> Result<PatchedBrnReceipt>
    where
        F: FnMut(&[u8]) -> Result<()>,
    {
        let done = self.engine.finish(emit)?;
        Ok(PatchedBrnReceipt {
            profile_id: self.profile_id,
            bump_subversion: self.bump_subversion,
            input_fpupdate_sha256: done.input_sha256,
            output_size: done.emitted_bytes,
            output_brn_sha256: done.out_brn_sha256,
            output_dram_sha256: done.out_dram_sha256,
            output_isp_sha256: done.out_isp_sha256,
            brn_checksum: self.new_checksum,
            output_sum_u32: done.out_brn_sum_u32,
            modified_fw_offsets: done.modified_fw_offsets,
            modified_byte_count: done.modified_byte_count,
        })
    }
}

#[derive(Debug)]
struct PatchEngineDone {
    input_sha256: [u8; 32],
    emitted_bytes: u64,
    out_brn_sha256: [u8; 32],
    out_dram_sha256: [u8; 32],
    out_isp_sha256: [u8; 32],
    out_brn_sum_u32: u32,
    header_checksum: u32,
    modified_fw_offsets: Vec<u64>,
    modified_byte_count: usize,
}

struct PatchEngine {
    spec: ContainerSpec,
    edits: Vec<PlannedWordEdit>,
    next_edit: usize,
    window: EmitWindow,
    in_pos: u64,
    in_sha: Sha256,
    in_isp_sha: RangeSha256,
    in_pre_dram_sha: RangeSha256,
    in_post_dram_sha: RangeSha256,
    aligned_pos: u64,
    word_buf: [u8; 4],
    word_fill: usize,
    emitted_bytes: u64,
    out_brn_pos: u64,
    out_brn_sha: Sha256,
    out_brn_sum: BrnChecksumHasher,
    out_isp_sha: RangeSha256,
    out_pre_dram_sha: RangeSha256,
    out_post_dram_sha: RangeSha256,
    out_dram_sha: RangeSha256,
    out_ck_cap: RangeCapture,
    modified_fw_offsets: Vec<u64>,
    modified_byte_count: usize,
}

impl PatchEngine {
    fn new(spec: ContainerSpec, edits: Vec<PlannedWordEdit>, window: EmitWindow) -> Self {
        Self {
            spec,
            edits,
            next_edit: 0,
            window,
            in_pos: 0,
            in_sha: Sha256::new(),
            in_isp_sha: RangeSha256::new(spec.isp_offset, spec.isp_end),
            in_pre_dram_sha: RangeSha256::new(spec.isp_offset, spec.dram_offset),
            in_post_dram_sha: RangeSha256::new(spec.dram_end, spec.brn_size),
            aligned_pos: 0,
            word_buf: [0; 4],
            word_fill: 0,
            emitted_bytes: 0,
            out_brn_pos: 0,
            out_brn_sha: Sha256::new(),
            out_brn_sum: BrnChecksumHasher::new(),
            out_isp_sha: RangeSha256::new(spec.isp_offset, spec.isp_end),
            out_pre_dram_sha: RangeSha256::new(spec.isp_offset, spec.dram_offset),
            out_post_dram_sha: RangeSha256::new(spec.dram_end, spec.brn_size),
            out_dram_sha: RangeSha256::new(spec.dram_offset, spec.dram_end),
            out_ck_cap: RangeCapture::new(spec.checksum_offset, 4),
            modified_fw_offsets: Vec::new(),
            modified_byte_count: 0,
        }
    }

    fn record_and_emit<F>(&mut self, bytes: &[u8], emit: &mut F) -> Result<()>
    where
        F: FnMut(&[u8]) -> Result<()>,
    {
        if bytes.is_empty() {
            return Ok(());
        }
        let off = self.out_brn_pos;
        self.out_brn_sha.update(bytes);
        self.out_brn_sum.update(bytes);
        self.out_isp_sha.observe(off, bytes);
        self.out_pre_dram_sha.observe(off, bytes);
        self.out_post_dram_sha.observe(off, bytes);
        self.out_dram_sha.observe(off, bytes);
        self.out_ck_cap.observe(off, bytes);
        self.out_brn_pos += bytes.len() as u64;

        match self.window {
            EmitWindow::FullBrn => {
                emit(bytes)?;
                self.emitted_bytes += bytes.len() as u64;
            }
            EmitWindow::DramOnly => {
                let end = off + bytes.len() as u64;
                let lo = off.max(self.spec.dram_offset);
                let hi = end.min(self.spec.dram_end);
                if lo < hi {
                    let s = (lo - off) as usize;
                    let e = (hi - off) as usize;
                    emit(&bytes[s..e])?;
                    self.emitted_bytes += hi - lo;
                }
            }
        }
        Ok(())
    }

    fn apply_single_edit<F>(
        &mut self,
        edit: PlannedWordEdit,
        raw_word: [u8; 4],
        emit: &mut F,
    ) -> Result<()>
    where
        F: FnMut(&[u8]) -> Result<()>,
    {
        let actual = u32::from_le_bytes(raw_word);
        if actual != edit.expected {
            return match edit.va {
                Some(va) => Err(X5Error::PatchWordMismatch {
                    va,
                    fw_offset: edit.fw_offset,
                    expected: edit.expected,
                    actual,
                }),
                None => Err(X5Error::FirmwareHeaderInvalid(format!(
                    "fw+0x{:x} stock checksum 0x{actual:08x} != expected 0x{:08x}",
                    edit.fw_offset, edit.expected
                ))),
            };
        }
        let rep = edit.replacement.to_le_bytes();
        let diff_bytes = raw_word
            .iter()
            .zip(rep.iter())
            .filter(|(a, b)| a != b)
            .count();
        if diff_bytes > 0 {
            self.modified_fw_offsets.push(edit.fw_offset);
            self.modified_byte_count += diff_bytes;
        }
        self.record_and_emit(&rep, emit)
    }

    fn push<F>(&mut self, chunk: &[u8], emit: &mut F) -> Result<()>
    where
        F: FnMut(&[u8]) -> Result<()>,
    {
        if chunk.is_empty() {
            return Ok(());
        }
        let next_in =
            self.in_pos
                .checked_add(chunk.len() as u64)
                .ok_or(X5Error::FirmwareSizeMismatch {
                    expected: self.spec.fpupdate_size,
                    actual: u64::MAX,
                })?;
        if next_in > self.spec.fpupdate_size {
            return Err(X5Error::FirmwareSizeMismatch {
                expected: self.spec.fpupdate_size,
                actual: next_in,
            });
        }

        let in_off = self.in_pos;
        self.in_sha.update(chunk);
        self.in_isp_sha.observe(in_off, chunk);
        self.in_pre_dram_sha.observe(in_off, chunk);
        self.in_post_dram_sha.observe(in_off, chunk);
        self.in_pos = next_in;

        // Strip trailing 1,280-byte RSA signature + IAB footer beyond `brn_size`.
        if in_off >= self.spec.brn_size {
            return Ok(());
        }
        let brn_take = ((self.spec.brn_size - in_off) as usize).min(chunk.len());
        let mut data = &chunk[..brn_take];

        // Complete any partial 4-byte word carried across a chunk boundary.
        if self.word_fill > 0 {
            let need = (4 - self.word_fill).min(data.len());
            self.word_buf[self.word_fill..self.word_fill + need].copy_from_slice(&data[..need]);
            self.word_fill += need;
            data = &data[need..];
            if self.word_fill < 4 {
                return Ok(());
            }
            let raw_word = self.word_buf;
            self.word_fill = 0;
            if self.next_edit < self.edits.len()
                && self.edits[self.next_edit].fw_offset == self.aligned_pos
            {
                let edit = self.edits[self.next_edit];
                self.next_edit += 1;
                self.apply_single_edit(edit, raw_word, emit)?;
            } else {
                self.record_and_emit(&raw_word, emit)?;
            }
            self.aligned_pos += 4;
        }

        // Fast zero-copy path over 4-byte-aligned bulk data, splitting only at allowlisted edits.
        let aligned_len = data.len() & !3;
        let mut aligned = &data[..aligned_len];
        while !aligned.is_empty() {
            let span_end = self.aligned_pos + aligned.len() as u64;
            if self.next_edit < self.edits.len() && self.edits[self.next_edit].fw_offset < span_end
            {
                let edit = self.edits[self.next_edit];
                let rel = (edit.fw_offset - self.aligned_pos) as usize;
                if rel > 0 {
                    self.record_and_emit(&aligned[..rel], emit)?;
                    self.aligned_pos += rel as u64;
                }
                let raw_word = [
                    aligned[rel],
                    aligned[rel + 1],
                    aligned[rel + 2],
                    aligned[rel + 3],
                ];
                self.next_edit += 1;
                self.apply_single_edit(edit, raw_word, emit)?;
                self.aligned_pos += 4;
                aligned = &aligned[rel + 4..];
            } else {
                self.record_and_emit(aligned, emit)?;
                self.aligned_pos += aligned.len() as u64;
                break;
            }
        }

        let tail = &data[aligned_len..];
        if !tail.is_empty() {
            self.word_buf[..tail.len()].copy_from_slice(tail);
            self.word_fill = tail.len();
        }
        Ok(())
    }

    fn finish<F>(mut self, emit: &mut F) -> Result<PatchEngineDone>
    where
        F: FnMut(&[u8]) -> Result<()>,
    {
        if self.in_pos != self.spec.fpupdate_size {
            return Err(X5Error::FirmwareSizeMismatch {
                expected: self.spec.fpupdate_size,
                actual: self.in_pos,
            });
        }

        if self.word_fill > 0 {
            let tail = self.word_buf;
            let len = self.word_fill;
            self.word_fill = 0;
            self.record_and_emit(&tail[..len], emit)?;
        }

        if self.out_brn_pos != self.spec.brn_size {
            return Err(X5Error::FirmwareSizeMismatch {
                expected: self.spec.brn_size,
                actual: self.out_brn_pos,
            });
        }

        // Gate G1: exact stock Ver.2.00 FPUPDATE.DAT SHA-256.
        let input_sha256: [u8; 32] = self.in_sha.finalize().into();
        if input_sha256 != self.spec.expected_fpupdate_sha256 {
            return Err(X5Error::FirmwareSha256Mismatch {
                component: "FPUPDATE.DAT",
                expected: hex_encode_32(&self.spec.expected_fpupdate_sha256),
                actual: hex_encode_32(&input_sha256),
            });
        }

        // Invariant I1: Stage-1 ISP slice byte-for-byte unchanged and equal to stock Ver.2.00.
        let in_isp = self.in_isp_sha.finalize();
        let out_isp = self.out_isp_sha.finalize();
        if in_isp != out_isp || out_isp != self.spec.expected_isp_sha256 {
            return Err(X5Error::Stage1IspModified {
                expected: hex_encode_32(&self.spec.expected_isp_sha256),
                actual: hex_encode_32(&out_isp),
            });
        }

        // Invariant I1/I2/I3/I4 (G5): every partition before and after DRAM CODE (ISP, HDR1, HDR2,
        // RES A, RES B, Linux zImage + SquashFS/.bpub.pem, HDR3, DRAMPAR3) is byte-for-byte identical.
        if self.in_pre_dram_sha.finalize() != self.out_pre_dram_sha.finalize() {
            return Err(X5Error::PatchDiffViolation(
                "bytes in [ISP..DRAM_CODE) were unexpectedly altered".to_string(),
            ));
        }
        if self.in_post_dram_sha.finalize() != self.out_post_dram_sha.finalize() {
            return Err(X5Error::PatchDiffViolation(
                "bytes in [HDR3..BRN_END) (HDR3 or DRAMPAR3) were unexpectedly altered".to_string(),
            ));
        }

        if self.next_edit != self.edits.len() {
            return Err(X5Error::PatchDiffViolation(format!(
                "only {} of {} planned edits were applied",
                self.next_edit,
                self.edits.len()
            )));
        }
        let expected_offsets: Vec<u64> = self
            .edits
            .iter()
            .filter(|e| e.expected != e.replacement)
            .map(|e| e.fw_offset)
            .collect();
        if self.modified_fw_offsets != expected_offsets {
            return Err(X5Error::PatchDiffViolation(format!(
                "modified offsets {:x?} != allowlisted {:x?}",
                self.modified_fw_offsets, expected_offsets
            )));
        }

        // Invariant I3/I4/G6: full [0..brn_size) zero-padded u32 word sum == 0x00000000.
        let out_brn_sum_u32 = self.out_brn_sum.finalize();
        if out_brn_sum_u32 != 0 {
            return Err(X5Error::FirmwareChecksumNonzero {
                sum: out_brn_sum_u32,
            });
        }

        let header_checksum = if self.out_ck_cap.buf.len() == 4 {
            u32_le(&self.out_ck_cap.buf)
        } else {
            return Err(X5Error::FirmwareHeaderInvalid(
                "failed to read output brn_checksum word".to_string(),
            ));
        };

        let out_dram_sha256 = self.out_dram_sha.finalize();
        if let Some(exp_dram) = self.spec.expected_dram_sha256 {
            if out_dram_sha256 != exp_dram {
                return Err(X5Error::FirmwareSha256Mismatch {
                    component: "patched DRAM CODE",
                    expected: hex_encode_32(&exp_dram),
                    actual: hex_encode_32(&out_dram_sha256),
                });
            }
        }

        let out_brn_sha256: [u8; 32] = self.out_brn_sha.finalize().into();
        if let Some(exp_stock_brn) = self.spec.expected_stock_brn_sha256 {
            if out_brn_sha256 != exp_stock_brn || header_checksum != self.spec.stock_checksum {
                return Err(X5Error::FirmwareSha256Mismatch {
                    component: "recovery firmware.brn",
                    expected: hex_encode_32(&exp_stock_brn),
                    actual: hex_encode_32(&out_brn_sha256),
                });
            }
        }
        if let Some(exp_brn) = self.spec.expected_brn_sha256 {
            if out_brn_sha256 != exp_brn {
                return Err(X5Error::FirmwareSha256Mismatch {
                    component: "patched SUNP BURN FILE",
                    expected: hex_encode_32(&exp_brn),
                    actual: hex_encode_32(&out_brn_sha256),
                });
            }
        }

        Ok(PatchEngineDone {
            input_sha256,
            emitted_bytes: self.emitted_bytes,
            out_brn_sha256,
            out_dram_sha256,
            out_isp_sha256: out_isp,
            out_brn_sum_u32,
            header_checksum,
            modified_fw_offsets: self.modified_fw_offsets,
            modified_byte_count: self.modified_byte_count,
        })
    }
}

/// Stream stock `Ver.2.00` `FPUPDATE.DAT` in `4 MiB` chunks (`< 32 MiB` heap), verify `G1`,
/// truncate to `0x09e1d16a` B, apply `profile`, recompute `fw+0x1fc` so `sum_u32 == 0`, and assert
/// `I1` Stage-1 `ISP` byte-for-byte immutability and `G5` exact diff set.
pub fn build_patched_brn_streaming<R: Read, W: Write>(
    mut reader: R,
    mut writer: W,
    profile: &PatchProfile,
) -> Result<PatchedBrnReceipt> {
    let mut patcher = StreamingBrnPatcher::new(profile)?;
    let mut buf = vec![0u8; STREAM_CHUNK_SIZE];
    let mut emit = |out: &[u8]| -> Result<()> {
        writer.write_all(out)?;
        Ok(())
    };
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        patcher.push(&buf[..n], &mut emit)?;
    }
    patcher.finish(&mut emit)
}

/// Stream stock `Ver.2.00` `FPUPDATE.DAT` in `4 MiB` chunks, verify `G1` & `I1`, and emit only the
/// `14,910,464`-byte patched `DRAM CODE` partition (`X5_DRAM.BIN`) for Path 2A (`rsvfww`, §4.3.4).
pub fn build_patched_dram_streaming<R: Read, W: Write>(
    mut reader: R,
    mut writer: W,
    profile: &PatchProfile,
) -> Result<PatchedDramReceipt> {
    let (new_checksum, planned) = plan_profile_word_edits(profile)?;
    let spec = ContainerSpec::ver200_patched(
        profile.expected_dram_sha256(),
        profile.expected_brn_sha256(),
    );
    let mut engine = PatchEngine::new(spec, planned, EmitWindow::DramOnly);
    let mut buf = vec![0u8; STREAM_CHUNK_SIZE];
    let mut emit = |out: &[u8]| -> Result<()> {
        writer.write_all(out)?;
        Ok(())
    };
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        engine.push(&buf[..n], &mut emit)?;
    }
    let done = engine.finish(&mut emit)?;
    if done.emitted_bytes != DRAM_CODE_SIZE {
        return Err(X5Error::FirmwareSizeMismatch {
            expected: DRAM_CODE_SIZE,
            actual: done.emitted_bytes,
        });
    }
    let modified_dram_offsets: Vec<u64> = done
        .modified_fw_offsets
        .into_iter()
        .filter(|off| (DRAM_CODE_OFFSET..DRAM_CODE_END).contains(off))
        .map(|off| off - DRAM_CODE_OFFSET)
        .collect();
    // Subtract bytes changed in fw+0x1fc (not part of X5_DRAM.BIN).
    let ck_diff = STOCK_BRN_CHECKSUM
        .to_le_bytes()
        .iter()
        .zip(new_checksum.to_le_bytes().iter())
        .filter(|(a, b)| a != b)
        .count();
    Ok(PatchedDramReceipt {
        profile_id: profile.id().to_string(),
        bump_subversion: profile.bump_subversion(),
        input_fpupdate_sha256: done.input_sha256,
        input_isp_sha256: done.out_isp_sha256,
        output_size: done.emitted_bytes,
        output_dram_sha256: done.out_dram_sha256,
        modified_dram_offsets,
        modified_byte_count: done.modified_byte_count.saturating_sub(ck_diff),
    })
}

/// Stream stock `Ver.2.00` `FPUPDATE.DAT` in `4 MiB` chunks and emit the exact `165,794,154`-byte
/// unpatched `SUNP BURN FILE` recovery image (`firmware.brn`, `SHA-256: 8ccf3478...37eca6bb`,
/// `fw+0x1fc = 0x03b263c0`, `sum_u32 == 0x00000000`) for automatic Stage-1 `ISP` SD recovery (`§5.5`).
pub fn build_recovery_brn_streaming<R: Read, W: Write>(
    mut reader: R,
    mut writer: W,
) -> Result<RecoveryBrnReceipt> {
    let mut engine = PatchEngine::new(
        ContainerSpec::ver200_recovery(),
        Vec::new(),
        EmitWindow::FullBrn,
    );
    let mut buf = vec![0u8; STREAM_CHUNK_SIZE];
    let mut emit = |out: &[u8]| -> Result<()> {
        writer.write_all(out)?;
        Ok(())
    };
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        engine.push(&buf[..n], &mut emit)?;
    }
    let done = engine.finish(&mut emit)?;
    Ok(RecoveryBrnReceipt {
        input_fpupdate_sha256: done.input_sha256,
        output_size: done.emitted_bytes,
        output_brn_sha256: done.out_brn_sha256,
        output_isp_sha256: done.out_isp_sha256,
        brn_checksum: done.header_checksum,
        output_sum_u32: done.out_brn_sum_u32,
    })
}

/// Gate `G6`: stream back a staged `.brn` image (`FPUPDATE.DAT` in Path 2B or `firmware.brn`) and
/// verify exact `0x09e1d16a` length, master header, untouched Stage-1 `ISP` (`I1`), zero-padded
/// `u32` checksum `== 0x00000000`, and exact expected SHA-256.
pub fn verify_brn_readback<R: Read>(
    mut reader: R,
    expected_sha256: &[u8; 32],
) -> Result<BrnReadbackReceipt> {
    let mut pos = 0u64;
    let mut sha = Sha256::new();
    let mut sum = BrnChecksumHasher::new();
    let mut isp = RangeSha256::new(ISP_OFFSET, ISP_END);
    let mut hdr = RangeCapture::new(0, BRN_HEADER_SIZE as usize);
    let mut buf = vec![0u8; STREAM_CHUNK_SIZE];

    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        let next = pos.checked_add(n as u64).ok_or_else(|| {
            X5Error::SdReadbackMismatch("read-back byte counter overflow".to_string())
        })?;
        if next > BRN_SIZE {
            return Err(X5Error::SdReadbackMismatch(format!(
                "staged .brn exceeds expected {BRN_SIZE} bytes (read >= {next})"
            )));
        }
        let slice = &buf[..n];
        sha.update(slice);
        sum.update(slice);
        isp.observe(pos, slice);
        hdr.observe(pos, slice);
        pos = next;
    }

    if pos != BRN_SIZE {
        return Err(X5Error::SdReadbackMismatch(format!(
            "staged .brn size {pos} != expected {BRN_SIZE}"
        )));
    }
    let brn_checksum = verify_master_header(&hdr.buf)?;
    let sum_u32 = sum.finalize();
    if sum_u32 != 0 {
        return Err(X5Error::FirmwareChecksumNonzero { sum: sum_u32 });
    }
    let isp_sha256 = isp.finalize();
    if isp_sha256 != SHA256_STOCK_ISP {
        return Err(X5Error::Stage1IspModified {
            expected: SHA256_STOCK_ISP_HEX.to_string(),
            actual: hex_encode_32(&isp_sha256),
        });
    }
    let digest: [u8; 32] = sha.finalize().into();
    if &digest != expected_sha256 {
        return Err(X5Error::SdReadbackMismatch(format!(
            "SHA-256 mismatch: expected {}, got {}",
            hex_encode_32(expected_sha256),
            hex_encode_32(&digest)
        )));
    }
    Ok(BrnReadbackReceipt {
        size: pos,
        sha256: digest,
        isp_sha256,
        brn_checksum,
        sum_u32,
    })
}

/// Stream back any staged artifact (`EnableTest.txt`, `dump_mtd.sh`, `X5_DRAM.BIN`, stock signed
/// `FPUPDATE.DAT`) and verify exact byte size and SHA-256 (`G6`).
pub fn verify_exact_readback<R: Read>(
    mut reader: R,
    expected_size: u64,
    expected_sha256: &[u8; 32],
) -> Result<()> {
    let mut pos = 0u64;
    let mut sha = Sha256::new();
    let buf_len = (expected_size.min(STREAM_CHUNK_SIZE as u64) as usize).max(4096);
    let mut buf = vec![0u8; buf_len];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        pos = pos.checked_add(n as u64).ok_or_else(|| {
            X5Error::SdReadbackMismatch("read-back byte counter overflow".to_string())
        })?;
        if pos > expected_size {
            return Err(X5Error::SdReadbackMismatch(format!(
                "file size > expected {expected_size} bytes"
            )));
        }
        sha.update(&buf[..n]);
    }
    if pos != expected_size {
        return Err(X5Error::SdReadbackMismatch(format!(
            "file size {pos} != expected {expected_size} bytes"
        )));
    }
    let got: [u8; 32] = sha.finalize().into();
    if &got != expected_sha256 {
        return Err(X5Error::SdReadbackMismatch(format!(
            "SHA-256 mismatch: expected {}, got {}",
            hex_encode_32(expected_sha256),
            hex_encode_32(&got)
        )));
    }
    Ok(())
}

/// Push-based, constant-memory streaming builder for the unsigned stock Stage-1 `ISP` SD-card
/// recovery image `firmware.brn` (`165,794,154` B, `SHA-256: 8ccf3478...`, `SPEC.md` §5.5).
pub struct StreamingRecoveryBrnBuilder {
    engine: PatchEngine,
}

impl Default for StreamingRecoveryBrnBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamingRecoveryBrnBuilder {
    pub fn new() -> Self {
        Self {
            engine: PatchEngine::new(
                ContainerSpec::ver200_recovery(),
                Vec::new(),
                EmitWindow::FullBrn,
            ),
        }
    }

    pub fn push<F>(&mut self, chunk: &[u8], emit: &mut F) -> Result<()>
    where
        F: FnMut(&[u8]) -> Result<()>,
    {
        self.engine.push(chunk, emit)
    }

    pub fn finish<F>(self, emit: &mut F) -> Result<RecoveryBrnReceipt>
    where
        F: FnMut(&[u8]) -> Result<()>,
    {
        let done = self.engine.finish(emit)?;
        Ok(RecoveryBrnReceipt {
            input_fpupdate_sha256: done.input_sha256,
            output_size: done.emitted_bytes,
            output_brn_sha256: done.out_brn_sha256,
            output_isp_sha256: done.out_isp_sha256,
            brn_checksum: done.header_checksum,
            output_sum_u32: done.out_brn_sum_u32,
        })
    }
}

/// Push-based Gate `G6` read-back verifier for a staged `.brn` image (`FPUPDATE.DAT` in Path 2B or
/// `firmware.brn`), enforcing exact `BRN_SIZE`, master header, untouched Stage-1 `ISP` (`I1`),
/// `sum_u32 == 0x00000000`, and exact expected SHA-256 (`< 1 KiB` internal state).
pub struct StreamingBrnReadbackVerifier {
    expected_sha256: [u8; 32],
    pos: u64,
    sha: Sha256,
    sum: BrnChecksumHasher,
    isp: RangeSha256,
    hdr: RangeCapture,
}

impl StreamingBrnReadbackVerifier {
    pub fn new(expected_sha256: [u8; 32]) -> Self {
        Self {
            expected_sha256,
            pos: 0,
            sha: Sha256::new(),
            sum: BrnChecksumHasher::new(),
            isp: RangeSha256::new(ISP_OFFSET, ISP_END),
            hdr: RangeCapture::new(0, BRN_HEADER_SIZE as usize),
        }
    }

    pub fn update(&mut self, chunk: &[u8]) -> Result<()> {
        if chunk.is_empty() {
            return Ok(());
        }
        let next = self.pos.checked_add(chunk.len() as u64).ok_or_else(|| {
            X5Error::SdReadbackMismatch("read-back byte counter overflow".to_string())
        })?;
        if next > BRN_SIZE {
            return Err(X5Error::SdReadbackMismatch(format!(
                "staged .brn exceeds expected {BRN_SIZE} bytes (read >= {next})"
            )));
        }
        self.sha.update(chunk);
        self.sum.update(chunk);
        self.isp.observe(self.pos, chunk);
        self.hdr.observe(self.pos, chunk);
        self.pos = next;
        Ok(())
    }

    pub fn finish(self) -> Result<BrnReadbackReceipt> {
        if self.pos != BRN_SIZE {
            return Err(X5Error::SdReadbackMismatch(format!(
                "staged .brn size {} != expected {BRN_SIZE}",
                self.pos
            )));
        }
        let brn_checksum = verify_master_header(&self.hdr.buf)?;
        let sum_u32 = self.sum.finalize();
        if sum_u32 != 0 {
            return Err(X5Error::FirmwareChecksumNonzero { sum: sum_u32 });
        }
        let isp_sha256 = self.isp.finalize();
        if isp_sha256 != SHA256_STOCK_ISP {
            return Err(X5Error::Stage1IspModified {
                expected: SHA256_STOCK_ISP_HEX.to_string(),
                actual: hex_encode_32(&isp_sha256),
            });
        }
        let digest: [u8; 32] = self.sha.finalize().into();
        if digest != self.expected_sha256 {
            return Err(X5Error::SdReadbackMismatch(format!(
                "SHA-256 mismatch: expected {}, got {}",
                hex_encode_32(&self.expected_sha256),
                hex_encode_32(&digest)
            )));
        }
        Ok(BrnReadbackReceipt {
            size: self.pos,
            sha256: digest,
            isp_sha256,
            brn_checksum,
            sum_u32,
        })
    }
}

/// Push-based Gate `G6` read-back verifier asserting exact byte size and SHA-256 for any staged
/// SD artifact (`EnableTest.txt`, `X5_BACKUP/dump_mtd.sh`, or factory-revert `FPUPDATE.DAT`).
pub struct StreamingExactReadbackVerifier {
    expected_size: u64,
    expected_sha256: [u8; 32],
    pos: u64,
    sha: Sha256,
}

impl StreamingExactReadbackVerifier {
    pub fn new(expected_size: u64, expected_sha256: [u8; 32]) -> Self {
        Self {
            expected_size,
            expected_sha256,
            pos: 0,
            sha: Sha256::new(),
        }
    }

    pub fn update(&mut self, chunk: &[u8]) -> Result<()> {
        if chunk.is_empty() {
            return Ok(());
        }
        self.pos = self.pos.checked_add(chunk.len() as u64).ok_or_else(|| {
            X5Error::SdReadbackMismatch("read-back byte counter overflow".to_string())
        })?;
        if self.pos > self.expected_size {
            return Err(X5Error::SdReadbackMismatch(format!(
                "file size > expected {} bytes",
                self.expected_size
            )));
        }
        self.sha.update(chunk);
        Ok(())
    }

    pub fn finish(self) -> Result<()> {
        if self.pos != self.expected_size {
            return Err(X5Error::SdReadbackMismatch(format!(
                "file size {} != expected {} bytes",
                self.pos, self.expected_size
            )));
        }
        let got: [u8; 32] = self.sha.finalize().into();
        if got != self.expected_sha256 {
            return Err(X5Error::SdReadbackMismatch(format!(
                "SHA-256 mismatch: expected {}, got {}",
                hex_encode_32(&self.expected_sha256),
                hex_encode_32(&got)
            )));
        }
        Ok(())
    }
}

/// Stream-copy stock signed `Ver.2.00` `FPUPDATE.DAT` (`165,795,434` B) for factory revert (`§5.4`),
/// verifying `G1` exact size and SHA-256 in a single `4 MiB`-chunked pass.
pub fn copy_verified_stock_fpupdate<R: Read, W: Write>(
    mut reader: R,
    mut writer: W,
) -> Result<VerifiedStockFirmware> {
    let mut verifier = StreamingFirmwareVerifier::new();
    let mut buf = vec![0u8; STREAM_CHUNK_SIZE];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        verifier.update(&buf[..n])?;
        writer.write_all(&buf[..n])?;
    }
    let report = verifier.finish()?;
    Ok(report.g1_witness())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a compact synthetic `SUNP BURN FILE` + OTA trailer (`brn_size % 4 == 2`) so the
    /// streaming patcher engine can be exercised across arbitrary chunk splits without firmware blobs.
    fn make_synthetic_ota() -> (Vec<u8>, ContainerSpec) {
        // brn_size = 0x102 (258 B, % 4 == 2, matching 0x09e1d16a % 4 == 2); + 0x20 trailer = 0x122.
        let brn_size = 0x102usize;
        let ota_size = 0x122usize;
        let mut ota = vec![0u8; ota_size];
        ota[..16].copy_from_slice(&BRN_MAGIC);
        // ISP: 0x20..0x60, pre-DRAM ends at 0x80, DRAM: 0x80..0xE0, post-DRAM: 0xE0..0x102.
        for (i, b) in ota[0x20..0x100].iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(11);
        }
        // Trailing 2 bytes `ff ff` (mirrors Ver.2.00 0x09e1d168..0x09e1d16a).
        ota[0x100] = 0xFF;
        ota[0x101] = 0xFF;
        // Stock patch words inside DRAM [0x80..0xE0].
        ota[0x88..0x8C].copy_from_slice(&PATCH_P1_STOCK_WORD.to_le_bytes());
        ota[0xA0..0xA4].copy_from_slice(&PATCH_V0_STOCK_WORD.to_le_bytes());
        // Trailer bytes.
        for (i, b) in ota[brn_size..].iter_mut().enumerate() {
            *b = 0xA5 ^ (i as u8);
        }
        // Balance checksum at 0x1c so brn_sum_u32(ota[..brn_size]) == 0.
        let partial = brn_sum_u32(&ota[..brn_size]);
        let stock_ck = 0u32.wrapping_sub(partial);
        ota[0x1C..0x20].copy_from_slice(&stock_ck.to_le_bytes());
        assert_eq!(brn_sum_u32(&ota[..brn_size]), 0);

        let spec = ContainerSpec {
            fpupdate_size: ota_size as u64,
            brn_size: brn_size as u64,
            checksum_offset: 0x1C,
            stock_checksum: stock_ck,
            isp_offset: 0x20,
            isp_end: 0x60,
            dram_offset: 0x80,
            dram_end: 0xE0,
            expected_fpupdate_sha256: sha256_bytes(&ota),
            expected_isp_sha256: sha256_bytes(&ota[0x20..0x60]),
            expected_stock_brn_sha256: None,
            expected_dram_sha256: None,
            expected_brn_sha256: None,
        };
        (ota, spec)
    }

    #[test]
    fn streaming_patch_engine_is_invariant_across_all_chunk_sizes() {
        let (ota, spec) = make_synthetic_ota();
        let new_ck = recompute_brn_checksum(
            spec.stock_checksum,
            &[
                (PATCH_P1_STOCK_WORD, PATCH_P1_PATCHED_WORD),
                (PATCH_V0_STOCK_WORD, PATCH_V0_PATCHED_WORD),
            ],
        );
        let edits = vec![
            PlannedWordEdit {
                fw_offset: 0x1C,
                va: None,
                expected: spec.stock_checksum,
                replacement: new_ck,
            },
            PlannedWordEdit {
                fw_offset: 0x88,
                va: Some(PATCH_P1_VA),
                expected: PATCH_P1_STOCK_WORD,
                replacement: PATCH_P1_PATCHED_WORD,
            },
            PlannedWordEdit {
                fw_offset: 0xA0,
                va: Some(PATCH_V0_VA),
                expected: PATCH_V0_STOCK_WORD,
                replacement: PATCH_V0_PATCHED_WORD,
            },
        ];

        let mut expected_out: Option<Vec<u8>> = None;
        for chunk_size in [1usize, 2, 3, 4, 5, 7, 13, 31, 64, 257, 1024] {
            let mut engine = PatchEngine::new(spec, edits.clone(), EmitWindow::FullBrn);
            let mut out = Vec::new();
            let mut emit = |s: &[u8]| -> Result<()> {
                out.extend_from_slice(s);
                Ok(())
            };
            for ch in ota.chunks(chunk_size) {
                engine.push(ch, &mut emit).unwrap();
            }
            let done = engine.finish(&mut emit).unwrap();
            assert_eq!(out.len(), spec.brn_size as usize);
            assert_eq!(done.out_brn_sum_u32, 0);
            assert_eq!(brn_sum_u32(&out), 0);
            assert_eq!(done.out_isp_sha256, spec.expected_isp_sha256);
            assert_eq!(&out[0x20..0x60], &ota[0x20..0x60]);
            assert_eq!(done.modified_fw_offsets, vec![0x1C, 0x88, 0xA0]);
            assert_eq!(
                u32::from_le_bytes(out[0x88..0x8C].try_into().unwrap()),
                PATCH_P1_PATCHED_WORD
            );
            assert_eq!(
                u32::from_le_bytes(out[0xA0..0xA4].try_into().unwrap()),
                PATCH_V0_PATCHED_WORD
            );
            if let Some(ref exp) = expected_out {
                assert_eq!(&out, exp, "chunk_size={chunk_size}");
            } else {
                expected_out = Some(out);
            }
        }
    }

    #[test]
    fn streaming_patch_engine_rejects_wrong_stock_word_isp_edit_and_bad_sha() {
        let (ota, spec) = make_synthetic_ota();

        // 1. Pre-patch stock word mismatch aborts immediately.
        let bad_edit = vec![PlannedWordEdit {
            fw_offset: 0x88,
            va: Some(PATCH_P1_VA),
            expected: 0xDEAD_BEEF,
            replacement: PATCH_P1_PATCHED_WORD,
        }];
        let mut engine = PatchEngine::new(spec, bad_edit, EmitWindow::FullBrn);
        let mut sink = |_: &[u8]| Ok(());
        let err = engine.push(&ota, &mut sink).unwrap_err();
        assert_eq!(
            err.diagnostic_code(),
            super::super::error::DiagnosticErrorCode::EFwPatchWordMismatch
        );

        // 2. Stage-1 ISP modification triggers I1 violation even if SHA-256 matched.
        let isp_word = u32::from_le_bytes(ota[0x24..0x28].try_into().unwrap());
        let isp_edit = vec![PlannedWordEdit {
            fw_offset: 0x24,
            va: Some(0x4000_0024),
            expected: isp_word,
            replacement: isp_word ^ 1,
        }];
        let mut engine = PatchEngine::new(spec, isp_edit, EmitWindow::FullBrn);
        engine.push(&ota, &mut sink).unwrap();
        let err = engine.finish(&mut sink).unwrap_err();
        assert_eq!(
            err.diagnostic_code(),
            super::super::error::DiagnosticErrorCode::EFwIspModified
        );

        // 3. Corrupted trailing OTA byte fails G1 SHA-256.
        let mut bad_ota = ota.clone();
        *bad_ota.last_mut().unwrap() ^= 0x01;
        let mut engine = PatchEngine::new(spec, Vec::new(), EmitWindow::FullBrn);
        engine.push(&bad_ota, &mut sink).unwrap();
        let err = engine.finish(&mut sink).unwrap_err();
        assert_eq!(
            err.diagnostic_code(),
            super::super::error::DiagnosticErrorCode::EFwSha256Mismatch
        );

        // 4. Truncated and oversized inputs fail with EFwSizeMismatch.
        let mut engine = PatchEngine::new(spec, Vec::new(), EmitWindow::FullBrn);
        engine.push(&ota[..ota.len() - 1], &mut sink).unwrap();
        assert_eq!(
            engine.finish(&mut sink).unwrap_err().diagnostic_code(),
            super::super::error::DiagnosticErrorCode::EFwSizeMismatch
        );
        let mut big = ota;
        big.push(0);
        let mut engine = PatchEngine::new(spec, Vec::new(), EmitWindow::FullBrn);
        assert_eq!(
            engine.push(&big, &mut sink).unwrap_err().diagnostic_code(),
            super::super::error::DiagnosticErrorCode::EFwSizeMismatch
        );
    }

    #[test]
    fn canonical_checksums_match_spec_section_4_4() {
        assert_eq!(
            PatchProfile::p1().expected_brn_checksum().unwrap(),
            CHECKSUM_P1_V6
        );
        assert_eq!(
            PatchProfile::p1()
                .with_version_bump(true)
                .expected_brn_checksum()
                .unwrap(),
            CHECKSUM_P1_V7
        );
        assert_eq!(
            PatchProfile::p2().expected_brn_checksum().unwrap(),
            CHECKSUM_P2_V6
        );
        assert_eq!(
            PatchProfile::p2()
                .with_version_bump(true)
                .expected_brn_checksum()
                .unwrap(),
            CHECKSUM_P2_V7
        );
    }
}
