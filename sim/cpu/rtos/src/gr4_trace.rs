//! Host-side reader, CRC-32 verifier, and reference encoder for the Ricoh GR IV
//! (`KB636`, `v1.21`) Stage A compact binary per-frame AF telemetry format
//! (`gr4_af_trace_v1`, matched byte-for-byte to `fw/hooks/cpp/gr4_v121_hooks_abi.hpp`).
//!
//! Fixed `288 B` little-endian, 4-byte-aligned, zero-padding, IEEE 802.3
//! CRC-32-framed records carrying the exact lossless `49 × u32` `ZafCorrelation`
//! SAD curve, H/V/Y CDAF, sensor mode & SVR, lens pulse/pps/dir, gyro, Core 3
//! seqlock status, and S1/lock/S2 timestamps. Zero `unsafe`, zero firmware bytes.

use gr_fw_hooks::gr4_v121::{
    GR4_TRACE_V1_MAGIC, GR4_TRACE_V1_RECORD_LEN, GR4_TRACE_V1_RING_HEADER_LEN,
    GR4_TRACE_V1_RING_MAGIC, GR4_TRACE_V1_SAD_TAPS, GR4_TRACE_V1_VERSION,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// `Gr4AfTraceV1.flags` bit: `s1_ts_us` is valid.
pub const TRACE_FLAG_HAS_S1: u8 = 1 << 0;
/// `Gr4AfTraceV1.flags` bit: `lock_ts_us` is valid.
pub const TRACE_FLAG_HAS_LOCK: u8 = 1 << 1;
/// `Gr4AfTraceV1.flags` bit: `s2_ts_us` is valid.
pub const TRACE_FLAG_HAS_S2: u8 = 1 << 2;
/// `Gr4AfTraceV1.flags` bit: frame captured during active lens slew (fly-by).
pub const TRACE_FLAG_IN_MOTION: u8 = 1 << 3;
/// `Gr4AfTraceV1.flags` bit: `H9` bypassed `SM->9` revert and ACKed `0x53653910`.
pub const TRACE_FLAG_H9_BYPASSED: u8 = 1 << 4;
/// `Gr4AfTraceV1.flags` bit: recorded during opt-in `mode=0` pre-S1 tracking.
pub const TRACE_FLAG_PRE_S1: u8 = 1 << 5;

/// Standard IEEE 802.3 CRC-32 (reflected polynomial `0xedb8_8320`), matching
/// the freestanding `crc32_ieee` in `fw/hooks/cpp/gr4_v121_hooks.cpp`.
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = 0u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

/// Errors reported when decoding a `gr4_af_trace_v1` record or ring buffer.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum TraceDecodeError {
    #[error("truncated gr4_af_trace_v1 record: got {actual} B, need {expected} B")]
    Truncated { actual: usize, expected: usize },
    #[error("bad gr4_af_trace_v1 magic: expected {expected:#010x}, got {actual:#010x}")]
    BadMagic { expected: u32, actual: u32 },
    #[error("unsupported gr4_af_trace_v1 version: expected {expected}, got {actual}")]
    UnsupportedVersion { expected: u8, actual: u8 },
    #[error("bad gr4_af_trace_v1 record_len: expected {expected}, got {actual}")]
    BadRecordLen { expected: u16, actual: u16 },
    #[error("gr4_af_trace_v1 CRC-32 mismatch: expected {expected:#010x}, got {actual:#010x}")]
    CrcMismatch { expected: u32, actual: u32 },
    #[error("invalid lens_dir {actual} (expected -1, 0, or +1)")]
    InvalidLensDir { actual: i8 },
    #[error("bad gr4_af_trace_v1 ring magic: expected {expected:#010x}, got {actual:#010x}")]
    BadRingMagic { expected: u32, actual: u32 },
    #[error("invalid gr4_af_trace_v1 ring capacity (0 slots)")]
    BadRingCapacity,
    #[error("ring buffer too small: got {actual} B, header needs {expected} B")]
    RingBufferTooSmall { actual: usize, expected: usize },
}

/// 16-byte `gr4_af_trace_v1` ring-buffer header (`Gr4AfTraceRingHeader`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gr4AfTraceRingHeader {
    pub magic: u32,
    pub capacity_slots: u16,
    pub record_len: u16,
    pub write_seq: u32,
    pub overwritten: u32,
}

impl Gr4AfTraceRingHeader {
    /// Decodes and validates a 16-byte little-endian ring header.
    pub fn decode(raw: &[u8]) -> Result<Self, TraceDecodeError> {
        if raw.len() < GR4_TRACE_V1_RING_HEADER_LEN {
            return Err(TraceDecodeError::RingBufferTooSmall {
                actual: raw.len(),
                expected: GR4_TRACE_V1_RING_HEADER_LEN,
            });
        }
        let magic = rd_u32(raw, 0);
        if magic != GR4_TRACE_V1_RING_MAGIC {
            return Err(TraceDecodeError::BadRingMagic {
                expected: GR4_TRACE_V1_RING_MAGIC,
                actual: magic,
            });
        }
        let capacity_slots = rd_u16(raw, 4);
        if capacity_slots == 0 {
            return Err(TraceDecodeError::BadRingCapacity);
        }
        let record_len = rd_u16(raw, 6);
        if usize::from(record_len) != GR4_TRACE_V1_RECORD_LEN {
            return Err(TraceDecodeError::BadRecordLen {
                expected: GR4_TRACE_V1_RECORD_LEN as u16,
                actual: record_len,
            });
        }
        Ok(Self {
            magic,
            capacity_slots,
            record_len,
            write_seq: rd_u32(raw, 8),
            overwritten: rd_u32(raw, 12),
        })
    }
}

/// Decoded Stage A `gr4_af_trace_v1` per-frame AF telemetry record (`288 B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gr4AfTraceV1 {
    pub magic: u32,
    pub version: u8,
    pub flags: u8,
    pub record_len: u16,
    pub seq: u32,
    pub frame_id: u32,
    pub frame_ts_us: u32,
    pub s1_ts_us: u32,
    pub lock_ts_us: u32,
    pub s2_ts_us: u32,
    pub cdaf_h: u32,
    pub cdaf_v: u32,
    pub cdaf_y: u32,
    pub sensor_mode_sm: u8,
    pub svr: u8,
    pub stacked_slots: u8,
    pub valid_ring_slots: u8,
    pub lens_pulse: i16,
    pub target_pulse: i16,
    pub lens_pps: u16,
    /// `-1` = far (`LFC dir=1`), `0` = idle, `+1` = near (`LFC dir=0`).
    pub lens_dir: i8,
    pub focus_ctrl_mode: u8,
    pub gyro_x: i16,
    pub gyro_y: i16,
    pub gyro_z: i16,
    pub gyro_ready: u8,
    pub core3_status: u8,
    pub core3_tile_mask: u16,
    pub core3_age_frames: u8,
    pub h9_state: u8,
    pub temp_dc: i16,
    pub dir_diff_pls: i16,
    pub sad_valid_lo: u32,
    pub sad_valid_hi: u32,
    pub sad_taps: [u32; GR4_TRACE_V1_SAD_TAPS],
    pub cave_cmd_lo: u32,
    pub cave_cmd_hi: u32,
    pub crc32: u32,
}

impl Default for Gr4AfTraceV1 {
    fn default() -> Self {
        Self {
            magic: GR4_TRACE_V1_MAGIC,
            version: GR4_TRACE_V1_VERSION,
            flags: 0,
            record_len: GR4_TRACE_V1_RECORD_LEN as u16,
            seq: 0,
            frame_id: 0,
            frame_ts_us: 0,
            s1_ts_us: 0,
            lock_ts_us: 0,
            s2_ts_us: 0,
            cdaf_h: 0,
            cdaf_v: 0,
            cdaf_y: 0,
            sensor_mode_sm: 9,
            svr: 0,
            stacked_slots: 1,
            valid_ring_slots: 1,
            lens_pulse: 0,
            target_pulse: 0,
            lens_pps: 0,
            lens_dir: 0,
            focus_ctrl_mode: 0,
            gyro_x: 0,
            gyro_y: 0,
            gyro_z: 0,
            gyro_ready: 0,
            core3_status: 0xff,
            core3_tile_mask: 0x01ff,
            core3_age_frames: 0,
            h9_state: 0,
            temp_dc: 250,
            dir_diff_pls: 0,
            sad_valid_lo: 0,
            sad_valid_hi: 0,
            sad_taps: [0; GR4_TRACE_V1_SAD_TAPS],
            cave_cmd_lo: 0,
            cave_cmd_hi: 0,
            crc32: 0,
        }
    }
}

impl Gr4AfTraceV1 {
    /// Reconstructs the 64-bit packed `PackedAfCommand` carried by this record.
    pub const fn cave_cmd(&self) -> u64 {
        (self.cave_cmd_lo as u64) | ((self.cave_cmd_hi as u64) << 32)
    }

    /// Serializes the raw 288-byte payload **without** recomputing `magic`,
    /// `version`, `record_len`, or `crc32` (for feeding an unframed draft into
    /// the emulated A7RTOS `gr4_trace_v1_encode` / `gr4_trace_v1_ring_push`).
    pub fn to_raw_bytes(&self) -> [u8; GR4_TRACE_V1_RECORD_LEN] {
        let mut b = [0u8; GR4_TRACE_V1_RECORD_LEN];
        wr_u32(&mut b, 0, self.magic);
        b[4] = self.version;
        b[5] = self.flags;
        wr_u16(&mut b, 6, self.record_len);
        wr_u32(&mut b, 8, self.seq);
        wr_u32(&mut b, 12, self.frame_id);
        wr_u32(&mut b, 16, self.frame_ts_us);
        wr_u32(&mut b, 20, self.s1_ts_us);
        wr_u32(&mut b, 24, self.lock_ts_us);
        wr_u32(&mut b, 28, self.s2_ts_us);
        wr_u32(&mut b, 32, self.cdaf_h);
        wr_u32(&mut b, 36, self.cdaf_v);
        wr_u32(&mut b, 40, self.cdaf_y);
        b[44] = self.sensor_mode_sm;
        b[45] = self.svr;
        b[46] = self.stacked_slots;
        b[47] = self.valid_ring_slots;
        wr_u16(&mut b, 48, self.lens_pulse as u16);
        wr_u16(&mut b, 50, self.target_pulse as u16);
        wr_u16(&mut b, 52, self.lens_pps);
        b[54] = self.lens_dir as u8;
        b[55] = self.focus_ctrl_mode;
        wr_u16(&mut b, 56, self.gyro_x as u16);
        wr_u16(&mut b, 58, self.gyro_y as u16);
        wr_u16(&mut b, 60, self.gyro_z as u16);
        b[62] = self.gyro_ready;
        b[63] = self.core3_status;
        wr_u16(&mut b, 64, self.core3_tile_mask);
        b[66] = self.core3_age_frames;
        b[67] = self.h9_state;
        wr_u16(&mut b, 68, self.temp_dc as u16);
        wr_u16(&mut b, 70, self.dir_diff_pls as u16);
        wr_u32(&mut b, 72, self.sad_valid_lo);
        wr_u32(&mut b, 76, self.sad_valid_hi);
        for (i, &tap) in self.sad_taps.iter().enumerate() {
            wr_u32(&mut b, 80 + i * 4, tap);
        }
        wr_u32(&mut b, 276, self.cave_cmd_lo);
        wr_u32(&mut b, 280, self.cave_cmd_hi);
        wr_u32(&mut b, 284, self.crc32);
        b
    }

    /// Reference host encoder: stamps `magic`/`version`/`record_len`/`seq` and
    /// computes the trailing IEEE 802.3 CRC-32 over bytes `[0..284)`.
    pub fn encode(&self, seq: u32) -> [u8; GR4_TRACE_V1_RECORD_LEN] {
        let mut framed = *self;
        framed.magic = GR4_TRACE_V1_MAGIC;
        framed.version = GR4_TRACE_V1_VERSION;
        framed.record_len = GR4_TRACE_V1_RECORD_LEN as u16;
        framed.seq = seq;
        let mut b = framed.to_raw_bytes();
        let crc = crc32_ieee(&b[..GR4_TRACE_V1_RECORD_LEN - 4]);
        wr_u32(&mut b, GR4_TRACE_V1_RECORD_LEN - 4, crc);
        b
    }

    /// Decodes and CRC-32-verifies one 288-byte `gr4_af_trace_v1` record.
    pub fn decode(raw: &[u8]) -> Result<Self, TraceDecodeError> {
        if raw.len() < GR4_TRACE_V1_RECORD_LEN {
            return Err(TraceDecodeError::Truncated {
                actual: raw.len(),
                expected: GR4_TRACE_V1_RECORD_LEN,
            });
        }
        let frame = &raw[..GR4_TRACE_V1_RECORD_LEN];
        let magic = rd_u32(frame, 0);
        if magic != GR4_TRACE_V1_MAGIC {
            return Err(TraceDecodeError::BadMagic {
                expected: GR4_TRACE_V1_MAGIC,
                actual: magic,
            });
        }
        let version = frame[4];
        if version != GR4_TRACE_V1_VERSION {
            return Err(TraceDecodeError::UnsupportedVersion {
                expected: GR4_TRACE_V1_VERSION,
                actual: version,
            });
        }
        let record_len = rd_u16(frame, 6);
        if usize::from(record_len) != GR4_TRACE_V1_RECORD_LEN {
            return Err(TraceDecodeError::BadRecordLen {
                expected: GR4_TRACE_V1_RECORD_LEN as u16,
                actual: record_len,
            });
        }
        let expected_crc = crc32_ieee(&frame[..GR4_TRACE_V1_RECORD_LEN - 4]);
        let actual_crc = rd_u32(frame, GR4_TRACE_V1_RECORD_LEN - 4);
        if actual_crc != expected_crc {
            return Err(TraceDecodeError::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }
        let lens_dir = frame[54] as i8;
        if !matches!(lens_dir, -1..=1) {
            return Err(TraceDecodeError::InvalidLensDir { actual: lens_dir });
        }
        let mut sad_taps = [0u32; GR4_TRACE_V1_SAD_TAPS];
        for (i, slot) in sad_taps.iter_mut().enumerate() {
            *slot = rd_u32(frame, 80 + i * 4);
        }
        Ok(Self {
            magic,
            version,
            flags: frame[5],
            record_len,
            seq: rd_u32(frame, 8),
            frame_id: rd_u32(frame, 12),
            frame_ts_us: rd_u32(frame, 16),
            s1_ts_us: rd_u32(frame, 20),
            lock_ts_us: rd_u32(frame, 24),
            s2_ts_us: rd_u32(frame, 28),
            cdaf_h: rd_u32(frame, 32),
            cdaf_v: rd_u32(frame, 36),
            cdaf_y: rd_u32(frame, 40),
            sensor_mode_sm: frame[44],
            svr: frame[45],
            stacked_slots: frame[46],
            valid_ring_slots: frame[47],
            lens_pulse: rd_u16(frame, 48) as i16,
            target_pulse: rd_u16(frame, 50) as i16,
            lens_pps: rd_u16(frame, 52),
            lens_dir,
            focus_ctrl_mode: frame[55],
            gyro_x: rd_u16(frame, 56) as i16,
            gyro_y: rd_u16(frame, 58) as i16,
            gyro_z: rd_u16(frame, 60) as i16,
            gyro_ready: frame[62],
            core3_status: frame[63],
            core3_tile_mask: rd_u16(frame, 64),
            core3_age_frames: frame[66],
            h9_state: frame[67],
            temp_dc: rd_u16(frame, 68) as i16,
            dir_diff_pls: rd_u16(frame, 70) as i16,
            sad_valid_lo: rd_u32(frame, 72),
            sad_valid_hi: rd_u32(frame, 76),
            sad_taps,
            cave_cmd_lo: rd_u32(frame, 276),
            cave_cmd_hi: rd_u32(frame, 280),
            crc32: actual_crc,
        })
    }
}

/// Result of scanning a sequential SD-card stream of `gr4_af_trace_v1` records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceStreamReport {
    pub records: Vec<Gr4AfTraceV1>,
    /// `(byte_offset, error)` for each rejected full-length frame.
    pub rejected: Vec<(usize, TraceDecodeError)>,
    /// Trailing partial bytes (`< 288 B`) left after the last complete frame.
    pub truncated_tail_bytes: usize,
}

/// Decodes a sequential byte stream of fixed `288 B` `gr4_af_trace_v1` frames,
/// keeping valid records, isolating corrupted frames in `rejected`, and
/// reporting any incomplete power-loss/flush tail in `truncated_tail_bytes`.
pub fn decode_trace_stream(bytes: &[u8]) -> TraceStreamReport {
    let mut records = Vec::new();
    let mut rejected = Vec::new();
    let (chunks, rem) = bytes.as_chunks::<GR4_TRACE_V1_RECORD_LEN>();
    let truncated_tail_bytes = rem.len();
    for (idx, chunk) in chunks.iter().enumerate() {
        match Gr4AfTraceV1::decode(chunk) {
            Ok(rec) => records.push(rec),
            Err(err) => rejected.push((idx * GR4_TRACE_V1_RECORD_LEN, err)),
        }
    }
    TraceStreamReport {
        records,
        rejected,
        truncated_tail_bytes,
    }
}

/// Result of decoding an in-RAM `gr4_af_trace_v1` circular ring buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceRingReport {
    pub header: Gr4AfTraceRingHeader,
    /// Valid live records ordered chronologically (oldest -> newest) across wrap.
    pub records: Vec<Gr4AfTraceV1>,
    /// `(slot_index, error)` for any corrupted or truncated live slot.
    pub rejected: Vec<(usize, TraceDecodeError)>,
    /// Trailing bytes remaining if the dump ended mid-slot (`0` for a full ring).
    pub truncated_tail_bytes: usize,
}

/// Decodes a `gr4_af_trace_v1` ring buffer in chronological order across wrap.
///
/// If the caller supplies a truncated dump shorter than the advertised ring
/// backing store, complete live slots are still decoded while any partial live
/// slot is recorded in `rejected` as [`TraceDecodeError::Truncated`] and the
/// incomplete remainder is reported in `truncated_tail_bytes`.
pub fn decode_trace_ring(bytes: &[u8]) -> Result<TraceRingReport, TraceDecodeError> {
    let header = Gr4AfTraceRingHeader::decode(bytes)?;
    let cap = u32::from(header.capacity_slots);
    let body = &bytes[GR4_TRACE_V1_RING_HEADER_LEN..];
    let full_body_len = (cap as usize) * GR4_TRACE_V1_RECORD_LEN;
    let truncated_tail_bytes = if body.len() < full_body_len {
        body.len() % GR4_TRACE_V1_RECORD_LEN
    } else {
        0
    };

    let start_seq = header.write_seq.saturating_sub(cap);
    let mut records = Vec::new();
    let mut rejected = Vec::new();
    for seq in start_seq..header.write_seq {
        let slot = (seq % cap) as usize;
        let off = slot * GR4_TRACE_V1_RECORD_LEN;
        let avail = if off < body.len() {
            &body[off..body.len().min(off + GR4_TRACE_V1_RECORD_LEN)]
        } else {
            &[]
        };
        match Gr4AfTraceV1::decode(avail) {
            Ok(rec) => records.push(rec),
            Err(err) => rejected.push((slot, err)),
        }
    }
    Ok(TraceRingReport {
        header,
        records,
        rejected,
        truncated_tail_bytes,
    })
}

fn rd_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn wr_u16(b: &mut [u8], off: usize, v: u16) {
    b[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

fn wr_u32(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_ieee_vector_and_gr_fw_zip_crc32fast() {
        assert_eq!(crc32_ieee(b""), 0x0000_0000);
        assert_eq!(crc32_ieee(b"123456789"), 0xcbf4_3926);

        let payload: Vec<u8> = (0..284u32).map(|i| ((i * 73 + 19) & 0xff) as u8).collect();
        let zip = gr_fw::write_store_zip(&[("trace.bin", &payload)]).expect("store zip");
        // ZIP local file header stores IEEE CRC-32 (computed by `crc32fast`) at [14..18].
        let zip_crc = u32::from_le_bytes([zip[14], zip[15], zip[16], zip[17]]);
        assert_eq!(crc32_ieee(&payload), zip_crc);
    }

    #[test]
    fn rejects_every_single_bit_flip_and_bad_headers() {
        let mut rec = Gr4AfTraceV1 {
            frame_id: 42,
            lens_dir: -1,
            cdaf_h: 0x1234_5678,
            cdaf_v: 0x9abc_def0,
            ..Gr4AfTraceV1::default()
        };
        for (i, t) in rec.sad_taps.iter_mut().enumerate() {
            *t = 10_000 + (i as u32) * 313;
        }
        let encoded = rec.encode(7);
        let decoded = Gr4AfTraceV1::decode(&encoded).expect("valid");
        assert_eq!(decoded.seq, 7);
        assert_eq!(decoded.sad_taps, rec.sad_taps);

        // Flip every single bit (288 * 8 = 2,304 bits) of the 288-byte frame.
        for byte_idx in 0..GR4_TRACE_V1_RECORD_LEN {
            for bit in 0..8u8 {
                let mut bad = encoded;
                bad[byte_idx] ^= 1 << bit;
                let err = Gr4AfTraceV1::decode(&bad).expect_err("must reject bit flip");
                if byte_idx >= 8 {
                    assert!(
                        matches!(err, TraceDecodeError::CrcMismatch { .. }),
                        "byte {byte_idx} bit {bit}: {err:?}"
                    );
                }
            }
        }

        // Invalid lens_dir even with valid CRC is rejected.
        rec.lens_dir = 2;
        let bad_dir = rec.encode(8);
        assert_eq!(
            Gr4AfTraceV1::decode(&bad_dir),
            Err(TraceDecodeError::InvalidLensDir { actual: 2 })
        );

        // Truncated slice.
        assert_eq!(
            Gr4AfTraceV1::decode(&encoded[..287]),
            Err(TraceDecodeError::Truncated {
                actual: 287,
                expected: 288,
            })
        );
    }
}
