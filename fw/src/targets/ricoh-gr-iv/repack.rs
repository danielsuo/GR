//! Deterministic, streaming, bounded-RAM silicon-`RELC`-safe Type-2 LZSS
//! encoder, strict envelope verifier, and Ricoh GR IV `v1.21` `fwdc248b.bin`
//! container repacker.
//!
//! The GR IV updater decodes Type-2 LZSS on the Socionext `RELC` hardware
//! engine (`0x1b03_0000`) with `dst_end = 0` (no hardware output-bound stop).
//! This encoder strictly enforces:
//! - `ext in 1..=255` (`ext == 0x00` is NEVER emitted; match lengths
//!   `10 + 255 * k` are clamped down by 1).
//! - First block output `<= 32_768` B (`0x8000`, matching stock `fwdc248b.bin`'s
//!   32 KiB compressed block 0, `F7`); subsequent block output `<= 24_576` B
//!   (`0x6000`); compressed block payload `<= 24_568` B (`0x5ff8`); raw blocks
//!   strictly in `1..=24_576` B (never `0x8000`; an incompressible >24 KiB first
//!   chunk splits into raw sub-blocks `<= 24_576` B).
//! - Explicit `(dist=0, lc=0)` EOB token with zero trailing flag bits.
//! - Exact `0x0000` stream terminator at `comp_len - 2`.
//! - `comp_len < uncomp_len` (avoids the `comp_len == uncomp_len`
//!   invalidate-only `DCIMVAC` bypass at `0x5385_ee84`).
//! - Outer `file_checksum != 0xffff_ffff` and inner
//!   `tail_ck not in {0x0000_0000, 0xffff_ffff}`.

use super::constants::{
    CHECKSUM_SKIP_SENTINEL_ONES, CHECKSUM_SKIP_SENTINEL_ZERO, GR4_MODEL_PAIR, GR4_VARIANT_COUNT,
    GR4_VARIANT_TABLE_LEN, RELC_BLOCK_OUT_LEN, RELC_EXT_BASE, RELC_EXT_MAX, RELC_MAX_COMP_IN_LEN,
    RELC_MAX_MATCH, RELC_MIN_MATCH, RELC_STOCK_MAX_BLOCK_OUT_LEN, RELC_WINDOW_LEN,
    STOCK_V121_PARTITIONS,
};
use super::error::{Gr4CfwError, Result};
use super::patchset::{apply_rtos_patches, PatchSet};
use super::safety::{
    audit_repacked_with_decoded, verify_stock_v121, SafetyAuditReport, VerifiedStockV121,
};
use super::squashfs::repack_initfs_with_overlays;
use crate::targets::ricoh_gr::{
    parse_container_header, sum_u32_le, unpack_container, PartitionKind, CONTAINER_FOOTER_LEN,
    CONTAINER_FW_TYPE, CONTAINER_HEADER_LEN, CONTAINER_MARKER, MAX_PACKED_LEN,
    MAX_RICOH_UNPACKED_LEN, PARTITION_HEADER_LEN,
};
use serde::{Deserialize, Serialize};
use std::io::{Cursor, Read, Write};

const HASH_BITS: usize = 15;
const HASH_SIZE: usize = 1 << HASH_BITS;
const WINDOW_RING: usize = 8192;
const WINDOW_MASK: usize = WINDOW_RING - 1;
const MAX_CHAIN: usize = 16;
const NICE_LEN: usize = 64;
const MAX_FULL_INSERT_LEN: usize = 64;

/// Observed statistics of a Type-2 LZSS stream audited against the `RELC`
/// silicon safety envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RelcStreamStats {
    pub comp_len: usize,
    pub uncomp_len: usize,
    pub total_blocks: usize,
    pub comp_blocks: usize,
    pub raw_blocks: usize,
    pub raw_0x8000_count: usize,
    pub max_raw_len: usize,
    pub max_comp_in_len: usize,
    pub max_comp_out_len: usize,
    pub max_dist: usize,
    pub max_match_len: usize,
    pub ext_zero_count: usize,
    pub ext_ff_count: usize,
    pub missing_eob_count: usize,
    pub nonzero_trailing_flag_bits: usize,
    pub cross_block_matches: usize,
    pub overlapping_matches: usize,
}

/// Clamps a candidate match length so `lc == 7` never emits `ext == 0x00`
/// (i.e. `len = 10 + 255 * k` becomes `len - 1`).
#[inline]
pub const fn clamp_relc_match_len(len: usize) -> usize {
    if len >= RELC_EXT_BASE && (len - RELC_EXT_BASE).is_multiple_of(RELC_EXT_MAX) {
        len - 1
    } else {
        len
    }
}

/// Worst-case byte length of an all-raw Type-2 LZSS stream for `uncomp_len`
/// bytes: `N + 2 * ceil(N / 24576) + 2`.
pub const fn relc_worst_case_raw_stream_len(uncomp_len: usize) -> usize {
    uncomp_len + 2 * uncomp_len.div_ceil(RELC_BLOCK_OUT_LEN) + 2
}

#[inline]
fn hash3(buf: &[u8], pos: usize) -> usize {
    let v = u32::from(buf[pos]) | (u32::from(buf[pos + 1]) << 8) | (u32::from(buf[pos + 2]) << 16);
    (v.wrapping_mul(0x9e37_79b1) >> (32 - HASH_BITS)) as usize
}

#[inline]
fn match_len_fast(buf: &[u8], a: usize, b: usize, max_len: usize) -> usize {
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

fn read_chunk_full<R: Read>(reader: &mut R, dst: &mut [u8]) -> Result<usize> {
    let mut filled = 0usize;
    while filled < dst.len() {
        match reader.read(&mut dst[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(Gr4CfwError::io("read RELC input", e)),
        }
    }
    Ok(filled)
}

struct BlockWriter {
    buf: Vec<u8>,
    flags_pos: usize,
    flags: u16,
    bit_count: u8,
}

impl BlockWriter {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(RELC_STOCK_MAX_BLOCK_OUT_LEN + 256),
            flags_pos: 0,
            flags: 0,
            bit_count: 16,
        }
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.flags_pos = 0;
        self.flags = 0;
        self.bit_count = 16;
    }

    #[inline]
    fn begin_token(&mut self, is_match: bool) {
        if self.bit_count == 16 {
            if !self.buf.is_empty() {
                self.buf[self.flags_pos..self.flags_pos + 2]
                    .copy_from_slice(&self.flags.to_be_bytes());
            }
            self.flags_pos = self.buf.len();
            self.buf.extend_from_slice(&[0, 0]);
            self.flags = 0;
            self.bit_count = 0;
        }
        if is_match {
            self.flags |= 1u16 << (15 - self.bit_count);
        }
        self.bit_count += 1;
    }

    #[inline]
    fn push_literal(&mut self, byte: u8) {
        self.begin_token(false);
        self.buf.push(byte);
    }

    #[inline]
    fn push_match(&mut self, dist: usize, len: usize) -> Result<usize> {
        debug_assert!((1..=RELC_WINDOW_LEN).contains(&dist));
        debug_assert!((RELC_MIN_MATCH..=RELC_MAX_MATCH).contains(&len));
        self.begin_token(true);
        let lc = if len >= RELC_EXT_BASE { 7 } else { len - 3 };
        let b0 = (((dist >> 5) & 0xf8) | lc) as u8;
        let b1 = (dist & 0xff) as u8;
        self.buf.push(b0);
        self.buf.push(b1);
        let mut ext_ff = 0usize;
        if lc == 7 {
            let mut rem = len - RELC_EXT_BASE;
            while rem >= RELC_EXT_MAX {
                self.buf.push(0xff);
                ext_ff += 1;
                rem -= RELC_EXT_MAX;
            }
            if rem == 0 {
                return Err(Gr4CfwError::RelcEnvelopeViolation(format!(
                    "internal error: match length {len} would emit forbidden ext == 0x00"
                )));
            }
            self.buf.push(rem as u8);
        }
        Ok(ext_ff)
    }

    fn finish_with_eob(&mut self) {
        self.begin_token(true);
        self.buf.extend_from_slice(&[0, 0]);
        self.buf[self.flags_pos..self.flags_pos + 2].copy_from_slice(&self.flags.to_be_bytes());
    }
}

#[inline]
fn insert_hash(head: &mut [u32], prev: &mut [u32], buf: &[u8], pos: usize, gpos: usize) {
    let h = hash3(buf, pos);
    prev[gpos & WINDOW_MASK] = head[h];
    head[h] = (gpos + 1) as u32;
}

/// Streams a deterministic, silicon-`RELC`-safe Type-2 LZSS stream from
/// `reader` to `writer` using `< 256 KiB` of working memory.
pub fn encode_relc_lzss_streaming<R: Read, W: Write>(
    mut reader: R,
    mut writer: W,
) -> Result<RelcStreamStats> {
    let mut win = vec![0u8; RELC_WINDOW_LEN + RELC_STOCK_MAX_BLOCK_OUT_LEN];
    let mut head = vec![0u32; HASH_SIZE];
    let mut prev = vec![0u32; WINDOW_RING];
    let mut bw = BlockWriter::new();
    let mut stats = RelcStreamStats::default();

    let mut hist_len = 0usize;
    let mut global_base = 0usize;
    let mut carry: Vec<u8> = Vec::new();

    loop {
        // F7: Match stock `fwdc248b.bin` framing envelope — block 0 decodes up to
        // 32,768 B (`0x8000`), and all subsequent blocks decode up to 24,576 B.
        let chunk_cap = if stats.total_blocks == 0 {
            RELC_STOCK_MAX_BLOCK_OUT_LEN
        } else {
            RELC_BLOCK_OUT_LEN
        };
        let mut n = 0usize;
        if !carry.is_empty() {
            let take = carry.len().min(chunk_cap);
            win[hist_len..hist_len + take].copy_from_slice(&carry[..take]);
            carry.drain(..take);
            n += take;
        }
        if n < chunk_cap {
            n += read_chunk_full(&mut reader, &mut win[hist_len + n..hist_len + chunk_cap])?;
        }
        if n == 0 {
            break;
        }
        let next_uncomp = stats.uncomp_len.saturating_add(n);
        if next_uncomp > MAX_RICOH_UNPACKED_LEN {
            return Err(Gr4CfwError::LimitExceeded {
                component: "RELC uncompressed input",
                actual: next_uncomp,
                limit: MAX_RICOH_UNPACKED_LEN,
            });
        }
        stats.uncomp_len = next_uncomp;
        let total = hist_len + n;

        // Hash the up-to-2 boundary trigrams straddling the previous chunk end.
        let bstart = hist_len.saturating_sub(2);
        for p in bstart..hist_len {
            if p + 3 <= total {
                insert_hash(&mut head, &mut prev, &win, p, global_base + p);
            }
        }

        let comp_limit = (n - 1).min(RELC_MAX_COMP_IN_LEN);
        bw.reset();
        let mut use_raw = comp_limit < 4;
        let mut pos = hist_len;
        let mut blk_max_dist = 0usize;
        let mut blk_max_len = 0usize;
        let mut blk_ext_ff = 0usize;
        let mut blk_cross = 0usize;
        let mut blk_overlap = 0usize;

        while !use_raw && pos < total {
            let gpos = global_base + pos;
            let max_len = (total - pos).min(RELC_MAX_MATCH);
            let mut best_len = RELC_MIN_MATCH - 1;
            let mut best_dist = 0usize;

            if max_len >= RELC_MIN_MATCH {
                let h = hash3(&win, pos);
                let mut cand_p1 = head[h];
                let mut steps = 0usize;
                while cand_p1 != 0 && steps < MAX_CHAIN {
                    let cand_g = (cand_p1 - 1) as usize;
                    let dist = gpos - cand_g;
                    if dist == 0 || dist > RELC_WINDOW_LEN {
                        break;
                    }
                    let cpos = cand_g - global_base;
                    if win[cpos + best_len] == win[pos + best_len]
                        && win[cpos] == win[pos]
                        && win[cpos + 1] == win[pos + 1]
                        && win[cpos + 2] == win[pos + 2]
                    {
                        let mlen = 3 + match_len_fast(&win, cpos + 3, pos + 3, max_len - 3);
                        if mlen > best_len {
                            best_len = mlen;
                            best_dist = dist;
                            if best_len >= NICE_LEN || best_len == max_len {
                                break;
                            }
                        }
                    }
                    cand_p1 = prev[cand_g & WINDOW_MASK];
                    steps += 1;
                }
                prev[gpos & WINDOW_MASK] = head[h];
                head[h] = (gpos + 1) as u32;
            }

            if best_len >= RELC_MIN_MATCH {
                let mlen = clamp_relc_match_len(best_len);
                blk_ext_ff += bw.push_match(best_dist, mlen)?;
                blk_max_dist = blk_max_dist.max(best_dist);
                blk_max_len = blk_max_len.max(mlen);
                if pos - best_dist < hist_len {
                    blk_cross += 1;
                }
                if best_dist < mlen {
                    blk_overlap += 1;
                }
                let next_pos = pos + mlen;
                if mlen <= MAX_FULL_INSERT_LEN {
                    let end = next_pos.min(total.saturating_sub(2));
                    for p in (pos + 1)..end {
                        insert_hash(&mut head, &mut prev, &win, p, global_base + p);
                    }
                } else {
                    for p in next_pos.saturating_sub(2)..next_pos {
                        if p > pos && p + 3 <= total {
                            insert_hash(&mut head, &mut prev, &win, p, global_base + p);
                        }
                    }
                }
                pos = next_pos;
            } else {
                bw.push_literal(win[pos]);
                pos += 1;
            }

            if bw.buf.len() > comp_limit {
                use_raw = true;
            }
        }

        if use_raw {
            let resume = pos.max(total.saturating_sub(RELC_WINDOW_LEN));
            let end = total.saturating_sub(2);
            for p in resume..end {
                insert_hash(&mut head, &mut prev, &win, p, global_base + p);
            }
        } else {
            bw.finish_with_eob();
            if bw.buf.len() > comp_limit {
                use_raw = true;
            }
        }

        let mut consumed = n;
        if use_raw {
            // Raw blocks must stay <= RELC_BLOCK_OUT_LEN (24,576 B, never 0x8000).
            // If a >24 KiB block-0 chunk turns out incompressible, emit exactly
            // 24,576 B raw and carry the tail into block 1 so worst-case raw
            // framing never adds an extra block header.
            if n > RELC_BLOCK_OUT_LEN {
                debug_assert_eq!(hist_len, 0);
                consumed = RELC_BLOCK_OUT_LEN;
                carry.extend_from_slice(&win[consumed..n]);
                stats.uncomp_len -= n - consumed;
                head.fill(0);
                prev.fill(0);
                let hstart = consumed.saturating_sub(RELC_WINDOW_LEN);
                let hend = consumed.saturating_sub(2);
                for p in hstart..hend {
                    insert_hash(&mut head, &mut prev, &win, p, global_base + p);
                }
            }
            let bhdr = 0x8000u16 | (consumed as u16);
            writer
                .write_all(&bhdr.to_be_bytes())
                .map_err(|e| Gr4CfwError::io("write RELC raw header", e))?;
            writer
                .write_all(&win[hist_len..hist_len + consumed])
                .map_err(|e| Gr4CfwError::io("write RELC raw block", e))?;
            stats.comp_len += 2 + consumed;
            stats.raw_blocks += 1;
            stats.total_blocks += 1;
            stats.max_raw_len = stats.max_raw_len.max(consumed);
        } else {
            let bhdr = bw.buf.len() as u16;
            writer
                .write_all(&bhdr.to_be_bytes())
                .map_err(|e| Gr4CfwError::io("write RELC comp header", e))?;
            writer
                .write_all(&bw.buf)
                .map_err(|e| Gr4CfwError::io("write RELC comp block", e))?;
            stats.comp_len += 2 + bw.buf.len();
            stats.comp_blocks += 1;
            stats.total_blocks += 1;
            stats.max_comp_in_len = stats.max_comp_in_len.max(bw.buf.len());
            stats.max_comp_out_len = stats.max_comp_out_len.max(n);
            stats.max_dist = stats.max_dist.max(blk_max_dist);
            stats.max_match_len = stats.max_match_len.max(blk_max_len);
            stats.ext_ff_count += blk_ext_ff;
            stats.cross_block_matches += blk_cross;
            stats.overlapping_matches += blk_overlap;
        }

        let consumed_total = hist_len + consumed;
        let keep = consumed_total.min(RELC_WINDOW_LEN);
        let drop_n = consumed_total - keep;
        if drop_n > 0 {
            win.copy_within(drop_n..consumed_total, 0);
            global_base += drop_n;
        }
        hist_len = keep;
    }

    writer
        .write_all(&0u16.to_be_bytes())
        .map_err(|e| Gr4CfwError::io("write RELC terminator", e))?;
    stats.comp_len += 2;
    Ok(stats)
}

/// Encodes `input` into a deterministic, silicon-`RELC`-safe Type-2 LZSS stream.
pub fn encode_relc_lzss(input: &[u8]) -> Result<(Vec<u8>, RelcStreamStats)> {
    let mut out = Vec::with_capacity((input.len() / 2).clamp(64, MAX_PACKED_LEN));
    let stats = encode_relc_lzss_streaming(Cursor::new(input), &mut out)?;
    Ok((out, stats))
}

/// Audits a Type-2 LZSS stream against the strict silicon `RELC` envelope in
/// `O(1)` auxiliary memory (without allocating a decoded output buffer).
///
/// Rejects `ext == 0x00`, `bhdr == 0x8000` (32 KiB raw), missing EOB, non-zero
/// trailing flag bits after EOB, `comp_in > 24_568`, `raw_len > 24_576`,
/// `comp_out > 32_768` (or `> 24_576` for blocks after block 0),
/// `dist` outside `1..=8191` or `> out_len`, `len > 24_576`, misplaced `0x0000`
/// terminator, and output-length mismatch.
pub fn verify_relc_stream_envelope(
    stream: &[u8],
    expected_uncomp_len: usize,
) -> Result<RelcStreamStats> {
    if expected_uncomp_len > MAX_RICOH_UNPACKED_LEN {
        return Err(Gr4CfwError::LimitExceeded {
            component: "RELC expected uncompressed length",
            actual: expected_uncomp_len,
            limit: MAX_RICOH_UNPACKED_LEN,
        });
    }
    let mut stats = RelcStreamStats {
        comp_len: stream.len(),
        ..RelcStreamStats::default()
    };
    let mut ip = 0usize;
    let mut out_len = 0usize;
    let mut saw_term = false;

    while ip < stream.len() {
        if stream.len() - ip < 2 {
            return Err(Gr4CfwError::RelcEnvelopeViolation(format!(
                "truncated block header at stream offset {ip}"
            )));
        }
        let bhdr = u16::from_be_bytes([stream[ip], stream[ip + 1]]);
        ip += 2;
        if bhdr == 0 {
            saw_term = true;
            break;
        }
        if (bhdr & 0x8000) != 0 {
            let raw_len = usize::from(bhdr & 0x7fff);
            if raw_len == 0 {
                return Err(Gr4CfwError::RelcEnvelopeViolation(format!(
                    "forbidden 0x8000 raw block header at block {}",
                    stats.total_blocks
                )));
            }
            if raw_len > RELC_BLOCK_OUT_LEN {
                return Err(Gr4CfwError::RelcEnvelopeViolation(format!(
                    "raw block length {raw_len} exceeds {RELC_BLOCK_OUT_LEN}"
                )));
            }
            if stream.len() - ip < raw_len {
                return Err(Gr4CfwError::RelcEnvelopeViolation(format!(
                    "raw block overrun at stream offset {ip}"
                )));
            }
            out_len = out_len
                .checked_add(raw_len)
                .filter(|&o| o <= expected_uncomp_len)
                .ok_or_else(|| {
                    Gr4CfwError::RelcEnvelopeViolation(
                        "decoded output exceeds expected_uncomp_len".to_owned(),
                    )
                })?;
            ip += raw_len;
            stats.raw_blocks += 1;
            stats.max_raw_len = stats.max_raw_len.max(raw_len);
            stats.total_blocks += 1;
            continue;
        }

        let comp_in = usize::from(bhdr);
        if comp_in > RELC_MAX_COMP_IN_LEN {
            return Err(Gr4CfwError::RelcEnvelopeViolation(format!(
                "compressed block {} input length {comp_in} exceeds {RELC_MAX_COMP_IN_LEN}",
                stats.total_blocks
            )));
        }
        let bend = ip
            .checked_add(comp_in)
            .filter(|&e| e <= stream.len())
            .ok_or_else(|| {
                Gr4CfwError::RelcEnvelopeViolation(format!(
                    "compressed block overrun at stream offset {ip}"
                ))
            })?;
        let blk_out_start = out_len;
        let mut got_eob = false;

        while ip < bend && !got_eob {
            if bend - ip < 2 {
                return Err(Gr4CfwError::RelcEnvelopeViolation(format!(
                    "truncated flag word at stream offset {ip}"
                )));
            }
            let flags = u16::from_be_bytes([stream[ip], stream[ip + 1]]);
            ip += 2;
            for bit in (0..16).rev() {
                if (flags & (1u16 << bit)) == 0 {
                    if ip >= bend {
                        return Err(Gr4CfwError::RelcEnvelopeViolation(format!(
                            "literal overrun at stream offset {ip}"
                        )));
                    }
                    if out_len >= expected_uncomp_len {
                        return Err(Gr4CfwError::RelcEnvelopeViolation(
                            "decoded output exceeds expected_uncomp_len".to_owned(),
                        ));
                    }
                    ip += 1;
                    out_len += 1;
                } else {
                    if bend - ip < 2 {
                        return Err(Gr4CfwError::RelcEnvelopeViolation(format!(
                            "backreference overrun at stream offset {ip}"
                        )));
                    }
                    let b0 = stream[ip];
                    let b1 = stream[ip + 1];
                    ip += 2;
                    let dist = (usize::from(b0 & 0xf8) << 5) | usize::from(b1);
                    let lc = usize::from(b0 & 7);
                    if dist == 0 {
                        if lc != 0 {
                            return Err(Gr4CfwError::RelcEnvelopeViolation(format!(
                                "invalid EOB token lc={lc} at stream offset {ip}"
                            )));
                        }
                        let trail_mask = (1u16 << bit) - 1;
                        if (flags & trail_mask) != 0 {
                            return Err(Gr4CfwError::RelcEnvelopeViolation(format!(
                                "non-zero trailing flag bits 0x{:04x} after EOB in block {}",
                                flags & trail_mask,
                                stats.total_blocks
                            )));
                        }
                        got_eob = true;
                        break;
                    }
                    let mut len = lc + 3;
                    if lc == 7 {
                        loop {
                            if ip >= bend {
                                return Err(Gr4CfwError::RelcEnvelopeViolation(format!(
                                    "length-extension overrun at stream offset {ip}"
                                )));
                            }
                            let ext = stream[ip];
                            ip += 1;
                            if ext == 0 {
                                return Err(Gr4CfwError::RelcEnvelopeViolation(format!(
                                    "forbidden ext == 0x00 byte at stream offset {}",
                                    ip - 1
                                )));
                            }
                            if ext == 0xff {
                                stats.ext_ff_count += 1;
                            }
                            len = len.checked_add(usize::from(ext)).ok_or_else(|| {
                                Gr4CfwError::RelcEnvelopeViolation(
                                    "match length overflow".to_owned(),
                                )
                            })?;
                            if ext != 0xff {
                                break;
                            }
                        }
                    }
                    if dist > RELC_WINDOW_LEN || dist > out_len {
                        return Err(Gr4CfwError::RelcEnvelopeViolation(format!(
                            "invalid backreference dist={dist} at out_len={out_len}"
                        )));
                    }
                    if len > RELC_MAX_MATCH {
                        return Err(Gr4CfwError::RelcEnvelopeViolation(format!(
                            "match length {len} exceeds {RELC_MAX_MATCH}"
                        )));
                    }
                    if out_len.saturating_add(len) > expected_uncomp_len {
                        return Err(Gr4CfwError::RelcEnvelopeViolation(
                            "decoded output exceeds expected_uncomp_len".to_owned(),
                        ));
                    }
                    if out_len - dist < blk_out_start {
                        stats.cross_block_matches += 1;
                    }
                    if dist < len {
                        stats.overlapping_matches += 1;
                    }
                    stats.max_dist = stats.max_dist.max(dist);
                    stats.max_match_len = stats.max_match_len.max(len);
                    out_len += len;
                }
            }
        }

        if !got_eob {
            return Err(Gr4CfwError::RelcEnvelopeViolation(format!(
                "compressed block {} missing mandatory EOB token",
                stats.total_blocks
            )));
        }
        if ip != bend {
            return Err(Gr4CfwError::RelcEnvelopeViolation(format!(
                "compressed block {} ended at {ip}, expected {bend}",
                stats.total_blocks
            )));
        }
        let blk_out = out_len - blk_out_start;
        let max_blk_out = if stats.total_blocks == 0 {
            RELC_STOCK_MAX_BLOCK_OUT_LEN
        } else {
            RELC_BLOCK_OUT_LEN
        };
        if blk_out > max_blk_out {
            return Err(Gr4CfwError::RelcEnvelopeViolation(format!(
                "compressed block {} decoded {blk_out} B > {max_blk_out} B",
                stats.total_blocks
            )));
        }
        stats.comp_blocks += 1;
        stats.max_comp_in_len = stats.max_comp_in_len.max(comp_in);
        stats.max_comp_out_len = stats.max_comp_out_len.max(blk_out);
        stats.total_blocks += 1;
    }

    if !saw_term || ip != stream.len() {
        return Err(Gr4CfwError::RelcEnvelopeViolation(
            "missing or misplaced 0x0000 stream terminator".to_owned(),
        ));
    }
    if out_len != expected_uncomp_len {
        return Err(Gr4CfwError::RelcEnvelopeViolation(format!(
            "decoded {out_len} bytes, expected {expected_uncomp_len}"
        )));
    }
    stats.uncomp_len = out_len;
    Ok(stats)
}

/// Computes the inner unpacked `tail_ck = -sum32_le(body)` and rejects the
/// `FwDecoder` skip sentinels `0x0000_0000` and `0xffff_ffff`.
pub fn compute_inner_tail_checksum(body_without_tail: &[u8]) -> Result<u32> {
    if !body_without_tail.len().is_multiple_of(4) {
        return Err(Gr4CfwError::UnalignedLength {
            component: "unpacked partition body",
            actual: body_without_tail.len(),
            align: 4,
        });
    }
    let sum =
        sum_u32_le(body_without_tail).map_err(|e| Gr4CfwError::ContainerInvalid(e.to_string()))?;
    let tail = 0u32.wrapping_sub(sum);
    if tail == CHECKSUM_SKIP_SENTINEL_ZERO || tail == CHECKSUM_SKIP_SENTINEL_ONES {
        return Err(Gr4CfwError::ChecksumSkipSentinel {
            component: "inner unpacked tail_ck",
            value: tail,
        });
    }
    Ok(tail)
}

/// Computes the outer packed `file_checksum = -sum32_le(prefix)` and rejects
/// the `FwDecoder` skip sentinel `0xffff_ffff`.
pub fn compute_outer_file_checksum(packed_without_checksum: &[u8]) -> Result<u32> {
    if !packed_without_checksum.len().is_multiple_of(4) {
        return Err(Gr4CfwError::UnalignedLength {
            component: "packed container prefix",
            actual: packed_without_checksum.len(),
            align: 4,
        });
    }
    let sum = sum_u32_le(packed_without_checksum)
        .map_err(|e| Gr4CfwError::ContainerInvalid(e.to_string()))?;
    let ck = 0u32.wrapping_sub(sum);
    if ck == CHECKSUM_SKIP_SENTINEL_ONES {
        return Err(Gr4CfwError::ChecksumSkipSentinel {
            component: "outer packed file_checksum",
            value: ck,
        });
    }
    Ok(ck)
}

/// Splices replacement `RTOS` and `INITFS` payloads into a verified stock
/// `v1.21` unpacked stream, copying every other partition header and payload
/// (including `RES`, strictly last) verbatim and appending a fresh `tail_ck`.
pub fn assemble_unpacked_v121(
    stock: &VerifiedStockV121,
    rtos_payload: &[u8],
    initfs_payload: &[u8],
) -> Result<(Vec<u8>, u32)> {
    if !rtos_payload.len().is_multiple_of(4) {
        return Err(Gr4CfwError::UnalignedLength {
            component: "RTOS payload",
            actual: rtos_payload.len(),
            align: 4,
        });
    }
    if !initfs_payload.len().is_multiple_of(4) {
        return Err(Gr4CfwError::UnalignedLength {
            component: "INITFS payload",
            actual: initfs_payload.len(),
            align: 4,
        });
    }

    let mut total_len = 4usize; // trailing tail_ck
    for pin in &STOCK_V121_PARTITIONS {
        let plen = match pin.kind {
            PartitionKind::Rtos => rtos_payload.len(),
            PartitionKind::InitFs => initfs_payload.len(),
            _ => pin.stock_payload_len,
        };
        total_len = total_len
            .checked_add(PARTITION_HEADER_LEN + plen)
            .ok_or_else(|| Gr4CfwError::ContainerInvalid("unpacked length overflow".to_owned()))?;
    }
    if total_len > MAX_RICOH_UNPACKED_LEN {
        return Err(Gr4CfwError::LimitExceeded {
            component: "unpacked partition stream",
            actual: total_len,
            limit: MAX_RICOH_UNPACKED_LEN,
        });
    }

    let mut out = Vec::with_capacity(total_len);
    for pin in &STOCK_V121_PARTITIONS {
        let hdr_start = pin.stock_header_offset;
        let hdr_end = hdr_start + PARTITION_HEADER_LEN;
        match pin.kind {
            PartitionKind::Rtos | PartitionKind::InitFs => {
                let payload = if pin.kind == PartitionKind::Rtos {
                    rtos_payload
                } else {
                    initfs_payload
                };
                let mut hdr = [0u8; PARTITION_HEADER_LEN];
                hdr.copy_from_slice(&stock.unpacked[hdr_start..hdr_end]);
                let len_u32 = u32::try_from(payload.len()).map_err(|_| {
                    Gr4CfwError::ContainerInvalid("partition length overflow".to_owned())
                })?;
                hdr[12..16].copy_from_slice(&len_u32.to_le_bytes());
                out.extend_from_slice(&hdr);
                out.extend_from_slice(payload);
            }
            _ => {
                let end = hdr_end + pin.stock_payload_len;
                out.extend_from_slice(&stock.unpacked[hdr_start..end]);
            }
        }
    }

    let tail_ck = compute_inner_tail_checksum(&out)?;
    out.extend_from_slice(&tail_ck.to_le_bytes());
    Ok((out, tail_ck))
}

/// Frames an already-encoded Type-2 LZSS stream into a GR IV `v1.21` outer
/// container (`header + stream + 0..3 zero pad + 3 variants + 24-B footer`).
///
/// Enforces `uncomp_len <= MAX_RICOH_UNPACKED_LEN`, `comp_len < uncomp_len`,
/// `packed_len <= MAX_PACKED_LEN`, and `file_checksum != 0xffff_ffff`.
pub fn pack_container_from_stream(
    header: &[u8; CONTAINER_HEADER_LEN],
    variants: &[u8; GR4_VARIANT_TABLE_LEN],
    comp_stream: &[u8],
    uncomp_len: usize,
) -> Result<(Vec<u8>, u32)> {
    if uncomp_len > MAX_RICOH_UNPACKED_LEN {
        return Err(Gr4CfwError::LimitExceeded {
            component: "unpacked fwdc248b.bin payload",
            actual: uncomp_len,
            limit: MAX_RICOH_UNPACKED_LEN,
        });
    }
    let comp_len = comp_stream.len();
    if comp_len >= uncomp_len {
        return Err(Gr4CfwError::RelcNotStrictlySmaller {
            comp_len,
            uncomp_len,
        });
    }
    let pad_len = (4 - ((CONTAINER_HEADER_LEN + comp_len) % 4)) % 4;
    let total_len = CONTAINER_HEADER_LEN
        .checked_add(comp_len)
        .and_then(|v| v.checked_add(pad_len))
        .and_then(|v| v.checked_add(GR4_VARIANT_TABLE_LEN))
        .and_then(|v| v.checked_add(CONTAINER_FOOTER_LEN))
        .ok_or_else(|| Gr4CfwError::ContainerInvalid("packed length overflow".to_owned()))?;
    if total_len > MAX_PACKED_LEN {
        return Err(Gr4CfwError::LimitExceeded {
            component: "packed fwdc248b.bin container",
            actual: total_len,
            limit: MAX_PACKED_LEN,
        });
    }

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(header);
    out.extend_from_slice(comp_stream);
    out.resize(out.len() + pad_len, 0);
    out.extend_from_slice(variants);
    out.extend_from_slice(&GR4_MODEL_PAIR.to_le_bytes());
    out.extend_from_slice(&CONTAINER_MARKER.to_le_bytes());
    out.extend_from_slice(&CONTAINER_FW_TYPE.to_le_bytes());
    out.extend_from_slice(&(comp_len as u32).to_le_bytes());
    out.extend_from_slice(&(uncomp_len as u32).to_le_bytes());
    let file_ck = compute_outer_file_checksum(&out)?;
    out.extend_from_slice(&file_ck.to_le_bytes());

    let parsed_hdr =
        parse_container_header(&out).map_err(|e| Gr4CfwError::ContainerInvalid(e.to_string()))?;
    if parsed_hdr.variant_count != GR4_VARIANT_COUNT {
        return Err(Gr4CfwError::ContainerInvalid(format!(
            "expected {GR4_VARIANT_COUNT} variants, got {}",
            parsed_hdr.variant_count
        )));
    }
    Ok((out, file_ck))
}

/// Output of [`repack_and_verify_v121`]: the verified packed `fwdc248b.bin`
/// bytes together with its non-bypassable [`SafetyAuditReport`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepackedFirmware {
    pub packed: Vec<u8>,
    pub audit: SafetyAuditReport,
}

/// Repacks a pre-verified stock GR IV `v1.21` image with `patchset`, runs full
/// decode-back closure (`unpack(repacked) == expected_unpacked`), and executes
/// the non-bypassable `I1`–`I6` safety audit.
pub fn repack_and_verify_from_verified(
    stock: &VerifiedStockV121,
    patchset: &PatchSet,
) -> Result<RepackedFirmware> {
    let _layout = patchset.validate()?;
    let stock_rtos = stock.require_partition(PartitionKind::Rtos)?;
    let stock_initfs = stock.require_partition(PartitionKind::InitFs)?;

    let (patched_rtos, _) = apply_rtos_patches(stock_rtos, patchset)?;
    let patched_initfs_owned = if patchset.initfs_overlays.is_empty() {
        None
    } else {
        let (img, _) = repack_initfs_with_overlays(stock_initfs, &patchset.initfs_overlays)?;
        Some(img)
    };
    let patched_initfs = patched_initfs_owned.as_deref().unwrap_or(stock_initfs);

    let (expected_unpacked, _tail_ck) =
        assemble_unpacked_v121(stock, &patched_rtos, patched_initfs)?;
    drop(patched_rtos);
    drop(patched_initfs_owned);

    let (comp_stream, enc_stats) = encode_relc_lzss(&expected_unpacked)?;
    if enc_stats.ext_zero_count != 0 {
        return Err(Gr4CfwError::RelcEnvelopeViolation(
            "encoder emitted forbidden ext == 0x00".to_owned(),
        ));
    }
    let (packed, _file_ck) = pack_container_from_stream(
        &stock.header,
        &stock.variants,
        &comp_stream,
        expected_unpacked.len(),
    )?;
    drop(comp_stream);

    // Explicit decode-back check via the existing read-only `ricoh_gr` unpacker.
    let (_, _, decoded, _) = unpack_container(&packed)
        .map_err(|e| Gr4CfwError::RoundTripMismatch(format!("unpack_container failed: {e}")))?;
    if decoded != expected_unpacked {
        let first_diff = decoded
            .iter()
            .zip(&expected_unpacked)
            .position(|(a, b)| a != b);
        return Err(Gr4CfwError::RoundTripMismatch(format!(
            "decoded stream ({} B) differs from expected ({} B) at offset {first_diff:?}",
            decoded.len(),
            expected_unpacked.len()
        )));
    }
    drop(expected_unpacked);

    let audit = audit_repacked_with_decoded(stock, &packed, &decoded, patchset)?;
    Ok(RepackedFirmware { packed, audit })
}

/// Verifies unmodified stock GR IV `v1.21` `fwdc248b.bin`, applies `patchset`,
/// repacks with the deterministic silicon-`RELC`-safe Type-2 LZSS encoder (and
/// SquashFS 4.0 LZ4 overlay engine when overlays are present), verifies
/// `unpack(repacked) == expected_unpacked`, and returns the audited image.
pub fn repack_and_verify_v121(
    stock_packed: &[u8],
    patchset: &PatchSet,
) -> Result<RepackedFirmware> {
    let stock = verify_stock_v121(stock_packed)?;
    repack_and_verify_from_verified(&stock, patchset)
}
