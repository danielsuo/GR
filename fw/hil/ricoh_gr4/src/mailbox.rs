#![forbid(unsafe_code)]

//! Clean-room non-cacheable shared-RAM IPC mailbox `af_hil_mbox_v1`
//! (`0x50AC_0200..0x50AC_1000`, `3,584 B`, strictly disjoint from `0x50AC_0000..0x50AC_0200`
//! dual-seqlock slots) bridging Ricoh GR IV `v1.21` `A7RTOS` (`CAVE_B` @ `0x5300_0D50`)
//! and Core 3 Linux `af-camd`.
//!
//! Fixed little-endian word offsets are shared verbatim with the Thumb-2 Stage B
//! code-cave in [`crate::stage_b_cave`] and verified in Unicorn ARM32 Cortex-A7 tests:
//!
//! ```text
//! Offset  Type      Field
//! ------  --------  ------------------------------------------------------------
//! 0x0000  u32       magic = 0x4834_5247 ("GR4H", af_hil_mbox_v1)
//! 0x0004  u32       version = 1
//! 0x0008  u32       active_slot (0 = Stock, 1 = Candidate)
//! 0x000C  u32       heartbeat_timeout_ms (default 500)
//! 0x0010  u32       last_heartbeat_ms
//! 0x0014  u32       now_ms (A7RTOS monotonic ms tick)
//! 0x0018  i32       temp_deci_c (e.g. 240 = 24.0 C; cold <= 50; cutout >= 420)
//! 0x001C  u32       battery_soc_pct (0..=100; cutout < 20)
//! 0x0020  i32       position_steps (current lens pulse position, -160..=+400)
//! 0x0024  i32       last_dir (-1, 0, +1)
//! 0x0028  u32       last_cmd_ms
//! 0x002C  u32       window_start_ms (10_000 ms duty-cycle window anchor)
//! 0x0030  u32       window_coil_ms (active coil ms inside current 10 s window, <= 2_000)
//! 0x0034  u32       cumulative_coil_ms
//! 0x0038  u32       flash_write_count (MUST remain 0; nonzero triggers emergency abort)
//! 0x003C  u32       watchdog_reverts (incremented on heartbeat expiry -> Stock revert)
//! 0x0040  u32       cmd_seq (incremented by Core 3 to submit a pulse-step command)
//! 0x0044  i32       cmd_target_steps (requested target in [-160, +400], |delta| <= 64)
//! 0x0048  u32       cmd_velocity_pps (requested rate in [60, 2500], cold <= 1500)
//! 0x004C  u32       cmd_crc32 (IEEE CRC-32 over 0x0040..0x004C, verified inside A7RTOS)
//! 0x0050  u32       cmd_ack_seq (set to cmd_seq by A7RTOS cave on completion/reject)
//! 0x0054  u32       cmd_status (0 = OK, 0xE101..0xE10D = hardware guard reject code)
//! 0x0058  u32       cmd_last_drive_ms (integer ceiling ms of last accepted step)
//! 0x005C  u32       stock_passthrough_count (stock AF ticks executed untouched)
//! 0x0060  u32       candidate_tick_count (candidate-mode ticks executed)
//! 0x0064  u32       pdaf_ring_wr (monotonic ZafWaveData frame write counter)
//! 0x0068  u32       pdaf_valid_slots (0..=8 valid slots in circular buffer)
//! 0x006C  u32       ycc_frame_seq (monotonic Small YCC 736x512 frame sequence)
//! 0x0070  u32       trace_seq (monotonic 288 B gr4_af_trace_v1 sequence)
//! 0x0074  u32       lens_callback_count (authorized MoveFocus drives executed)
//! 0x0078  u32       snap_seqlock (odd = A7RTOS write in flight, even = quiescent)
//! 0x007C  u32       header_crc32 (IEEE CRC-32 over 0x0000..0x007C)
//! 0x0080  [u8;288]  trace_rec (288 B "GR4T" gr4_af_trace_v1, IEEE CRC-32 @ +284)
//! 0x01A0  [u8;32]   ycc_desc ("GR4F" zero-copy Small YCC 736x512 UYVY IMAGE1 descriptor)
//! 0x01C0  u32       shutter_actuations (mechanical shutter count; 0 for LV sweeps)
//! 0x0200  8x256 B   pdaf_ring (8-slot ZafWaveData raw u16 L/R strip ring: 64L + 64R u16)
//! 0x0A00..0x0E00    reserved (1,024 B headroom within 3,584 B af_hil_mbox_v1)
//! ```

use gr_af_hil::ControllerSlot;
use serde::{Deserialize, Serialize};

pub const MAILBOX_MAGIC: u32 = 0x4834_5247; // "GR4H" LE (`af_hil_mbox_v1`)
pub const MAILBOX_VERSION: u32 = 1;
/// Exact `af_hil_mbox_v1` byte footprint (`3,584 B` = `0x50AC_0200..0x50AC_1000` inside
/// the non-cached shareable Core 3 <-> `A7RTOS` `4 KiB` IPC page `0x50AC_0000`, strictly
/// disjoint from `+0x000..+0x200` `H11` dual-seqlock slots).
pub const MAILBOX_TOTAL_BYTES: usize = 0x0E00; // 3,584 B

// Fixed header word byte offsets (ABI contract with Thumb-2 Stage B `CAVE_B` hook).
pub const OFF_MAGIC: usize = 0x0000;
pub const OFF_VERSION: usize = 0x0004;
pub const OFF_ACTIVE_SLOT: usize = 0x0008;
pub const OFF_HB_TIMEOUT_MS: usize = 0x000C;
pub const OFF_LAST_HB_MS: usize = 0x0010;
pub const OFF_NOW_MS: usize = 0x0014;
pub const OFF_TEMP_DECI_C: usize = 0x0018;
pub const OFF_BATTERY_SOC: usize = 0x001C;
pub const OFF_POS_STEPS: usize = 0x0020;
pub const OFF_LAST_DIR: usize = 0x0024;
pub const OFF_LAST_CMD_MS: usize = 0x0028;
pub const OFF_WIN_START_MS: usize = 0x002C;
pub const OFF_WIN_COIL_MS: usize = 0x0030;
pub const OFF_CUM_COIL_MS: usize = 0x0034;
pub const OFF_FLASH_WRITES: usize = 0x0038;
pub const OFF_WATCHDOG_REVERTS: usize = 0x003C;
pub const OFF_CMD_SEQ: usize = 0x0040;
pub const OFF_CMD_TARGET: usize = 0x0044;
pub const OFF_CMD_VELOCITY: usize = 0x0048;
/// IEEE-802.3 CRC32 over the 12-byte command tuple `[cmd_seq, cmd_target, cmd_velocity]`
/// (`0x0040..0x004C`), verified directly in ARMv7 Thumb-2 machine code inside `A7RTOS`!
pub const OFF_CMD_CRC32: usize = 0x004C;
pub const OFF_CMD_PAYLOAD_LEN: usize = 12;
pub const OFF_CMD_ACK_SEQ: usize = 0x0050;
pub const OFF_CMD_STATUS: usize = 0x0054;
pub const OFF_CMD_DRIVE_MS: usize = 0x0058;
pub const OFF_STOCK_TICKS: usize = 0x005C;
pub const OFF_CAND_TICKS: usize = 0x0060;
pub const OFF_PDAF_RING_WR: usize = 0x0064;
pub const OFF_PDAF_VALID: usize = 0x0068;
pub const OFF_YCC_SEQ: usize = 0x006C;
pub const OFF_TRACE_SEQ: usize = 0x0070;
pub const OFF_LENS_CB_COUNT: usize = 0x0074;
/// Writer seqlock counter for telemetry export (odd = `A7RTOS` write in flight, even = quiescent).
pub const OFF_SNAP_SEQLOCK: usize = 0x0078;
pub const OFF_HEADER_CRC32: usize = 0x007C;
pub const OFF_SHUTTER_COUNT: usize = 0x01C0;

/// Fixed 288-byte, IEEE-CRC32-framed `gr4_af_trace_v1` telemetry record (`0x0080..0x01A0`).
pub const OFF_TRACE_REC: usize = 0x0080;
pub const TRACE_REC_BYTES: usize = 288;
pub const TRACE_REC_CRC_OFF: usize = TRACE_REC_BYTES - 4; // +284
/// Unused `Gr4AfTraceV1.flags` (byte `+5`) bit 6 reporting HIL `Candidate` slot active;
/// keeps canonical bits `0..=5` (`TRACE_FLAG_HAS_S1..TRACE_FLAG_PRE_S1`) strictly `0` when
/// `s1_ts_us`/`lock_ts_us`/`s2_ts_us` are unset.
pub const TRACE_FLAG_HIL_CANDIDATE: u8 = 1 << 6;
/// Zero-copy `Small YCC` (`736x512` UYVY, `0xB8000 B` in `IMAGE1`) 32-byte descriptor (`0x01A0..0x01C0`).
pub const OFF_YCC_DESC: usize = 0x01A0;
pub const YCC_DESC_BYTES: usize = 32;
pub const GR4_SMALL_YCC_MAGIC: u32 = 0x4752_3446; // big-endian "GR4F" (matches GR4_CORE3_FRAME_MAGIC)
pub const YCC_WIDTH: usize = 736;
pub const YCC_HEIGHT: usize = 512;
/// 8-slot `ZafWaveData` raw `u16` L/R phase-strip ring export (`0x0200..0x0A00`, `2,048 B`).
pub const OFF_PDAF_RING: usize = 0x0200;
pub const PDAF_RING_SLOTS: usize = 8;
pub const PDAF_SLOT_PAIRS: usize = 64;
pub const PDAF_SLOT_BYTES: usize = PDAF_SLOT_PAIRS * 2 * 2; // 256 B (64 L u16 + 64 R u16)
const _: () = assert!(OFF_PDAF_RING + PDAF_RING_SLOTS * PDAF_SLOT_BYTES <= MAILBOX_TOTAL_BYTES);

/// Stage B A7RTOS hardware-guard status codes written to `OFF_CMD_STATUS`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CaveStatus {
    Ok = 0,
    SoftStopRange = 0xE101,
    SlewLimit = 0xE102,
    VelocityLimit = 0xE103,
    ReversalSettle = 0xE104,
    ThermalCutout = 0xE105,
    BatteryCutout = 0xE106,
    CooldownLimit = 0xE107,
    DutyCycleLimit = 0xE108,
    FlashWriteAbort = 0xE109,
    BadMagic = 0xE10A,
    BadCmdCrc = 0xE10B,
    LeaseExpired = 0xE10C,
    LensBusy = 0xE10D,
}

impl CaveStatus {
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Ok),
            0xE101 => Some(Self::SoftStopRange),
            0xE102 => Some(Self::SlewLimit),
            0xE103 => Some(Self::VelocityLimit),
            0xE104 => Some(Self::ReversalSettle),
            0xE105 => Some(Self::ThermalCutout),
            0xE106 => Some(Self::BatteryCutout),
            0xE107 => Some(Self::CooldownLimit),
            0xE108 => Some(Self::DutyCycleLimit),
            0xE109 => Some(Self::FlashWriteAbort),
            0xE10A => Some(Self::BadMagic),
            0xE10B => Some(Self::BadCmdCrc),
            0xE10C => Some(Self::LeaseExpired),
            0xE10D => Some(Self::LensBusy),
            _ => None,
        }
    }
}

/// Binary-verified GR IV `v1.21` hardware safety constants enforced directly inside the
/// `A7RTOS` Thumb-2 `CAVE_B` hook (`[-160, +400]`, `60..=2,500 pps` warm / `60..=1,500 pps`
/// at `T <= 5.0 C`, `5 ms` reversal settle, `20%` rolling 10 s duty cap, `42.0 C` thermal
/// cutout, `20%` battery floor, `0` flash writes).
pub const GR4_POS_MIN: i32 = -160;
pub const GR4_POS_MAX: i32 = 400;
pub const GR4_MAX_SLEW_STEPS: i32 = 64;
pub const GR4_MIN_PPS: u32 = 60;
pub const GR4_MAX_PPS_WARM: u32 = 2_500;
pub const GR4_MAX_PPS_COLD: u32 = 1_500; // cold-temp clamp at T <= 5.0 C (50 deci-C)
pub const GR4_COLD_TEMP_DECI_C: i32 = 50;
pub const GR4_THERMAL_CUTOUT_DECI_C: i32 = 420;
pub const GR4_MIN_BATTERY_SOC: u32 = 20;
pub const GR4_REVERSAL_SETTLE_MS: u32 = 5;
pub const GR4_MIN_COOLDOWN_MS: u32 = 2;
pub const GR4_DUTY_WINDOW_MS: u32 = 10_000;
pub const GR4_MAX_COIL_MS_PER_WINDOW: u32 = 2_000; // 20% rolling duty cap
pub const GR4_DEFAULT_HB_TIMEOUT_MS: u32 = 500;
/// Hard RTOS ceiling on `heartbeat_timeout_ms` (`5,000 ms`) so a corrupt or hostile
/// `u32::MAX` timeout word can never disable the in-RTOS dead-man watchdog.
pub const GR4_MAX_HB_TIMEOUT_MS: u32 = 5_000;
/// Rolling duty-cycle leaky-bucket replenishment denominator (`10_000 / 2_000 = 5`,
/// i.e. `1 ms` coil credit per `5 ms` elapsed = strict `20.0%` across every sliding window).
pub const GR4_DUTY_DECAY_DIV: u32 = GR4_DUTY_WINDOW_MS / GR4_MAX_COIL_MS_PER_WINDOW;
/// `gr4_af_trace_v1` record magic (`"GR4T"` LE, matched to `GR4_TRACE_V1_MAGIC`).
pub const GR4_TRACE_MAGIC: u32 = 0x5434_5247;
/// `gr4_af_trace_v1` version/length word (`version = 1`, `record_len = 288`).
pub const GR4_TRACE_VER_LEN: u32 = 1 | ((TRACE_REC_BYTES as u32) << 16);

/// Decoded snapshot of the shared-RAM mailbox header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MailboxHeader {
    pub magic: u32,
    pub version: u32,
    pub active_slot: ControllerSlot,
    pub heartbeat_timeout_ms: u32,
    pub last_heartbeat_ms: u32,
    pub now_ms: u32,
    pub temp_deci_c: i32,
    pub battery_soc_pct: u32,
    pub position_steps: i32,
    pub last_dir: i32,
    pub last_cmd_ms: u32,
    pub window_start_ms: u32,
    pub window_coil_ms: u32,
    pub cumulative_coil_ms: u32,
    pub flash_write_count: u32,
    pub watchdog_reverts: u32,
    pub cmd_seq: u32,
    pub cmd_ack_seq: u32,
    pub cmd_target_steps: i32,
    pub cmd_velocity_pps: u32,
    pub cmd_status: u32,
    pub cmd_last_drive_ms: u32,
    pub stock_passthrough_count: u32,
    pub candidate_tick_count: u32,
    pub pdaf_ring_wr: u32,
    pub pdaf_valid_slots: u32,
    pub ycc_frame_seq: u32,
    pub trace_seq: u32,
    pub lens_callback_count: u32,
    pub cmd_crc32: u32,
    pub snap_seqlock: u32,
    pub shutter_actuations: u32,
}

/// Safe wrapper around the `3,584 B` `af_hil_mbox_v1` shared-RAM mailbox image.
pub struct Gr4Mailbox {
    bytes: Vec<u8>,
}

impl Gr4Mailbox {
    /// Initializes a clean stock-mode mailbox at `now_ms` with GR IV defaults.
    pub fn new(now_ms: u32, initial_pos_steps: i32) -> Self {
        let mut m = Self {
            bytes: vec![0u8; MAILBOX_TOTAL_BYTES],
        };
        m.write_u32(OFF_MAGIC, MAILBOX_MAGIC);
        m.write_u32(OFF_VERSION, MAILBOX_VERSION);
        m.write_u32(OFF_ACTIVE_SLOT, u32::from(ControllerSlot::Stock.as_u8()));
        m.write_u32(OFF_HB_TIMEOUT_MS, GR4_DEFAULT_HB_TIMEOUT_MS);
        m.write_u32(OFF_LAST_HB_MS, now_ms);
        m.write_u32(OFF_NOW_MS, now_ms);
        m.write_i32(OFF_TEMP_DECI_C, 240);
        m.write_u32(OFF_BATTERY_SOC, 85);
        m.write_i32(
            OFF_POS_STEPS,
            initial_pos_steps.clamp(GR4_POS_MIN, GR4_POS_MAX),
        );
        m.write_i32(OFF_LAST_DIR, 0);
        m.write_u32(OFF_LAST_CMD_MS, 0);
        m.write_u32(OFF_WIN_START_MS, now_ms);
        m.stamp_header_crc();
        m
    }

    /// Wraps raw `3,584 B` `af_hil_mbox_v1` bytes copied back from shared RAM / Unicorn.
    pub fn from_bytes(bytes: Vec<u8>) -> Option<Self> {
        if bytes.len() != MAILBOX_TOTAL_BYTES {
            return None;
        }
        Some(Self { bytes })
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn as_mut_bytes(&mut self) -> &mut [u8] {
        &mut self.bytes
    }

    pub fn read_u32(&self, off: usize) -> u32 {
        let mut b = [0u8; 4];
        b.copy_from_slice(&self.bytes[off..off + 4]);
        u32::from_le_bytes(b)
    }

    pub fn read_i32(&self, off: usize) -> i32 {
        self.read_u32(off) as i32
    }

    pub fn write_u32(&mut self, off: usize, v: u32) {
        self.bytes[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }

    pub fn write_i32(&mut self, off: usize, v: i32) {
        self.write_u32(off, v as u32);
    }

    pub fn stamp_header_crc(&mut self) {
        let crc = crc32fast::hash(&self.bytes[..OFF_HEADER_CRC32]);
        self.write_u32(OFF_HEADER_CRC32, crc);
    }

    pub fn verify_header_crc(&self) -> bool {
        crc32fast::hash(&self.bytes[..OFF_HEADER_CRC32]) == self.read_u32(OFF_HEADER_CRC32)
    }

    /// Computes the IEEE-802.3 CRC32 over `[cmd_seq, cmd_target, cmd_velocity]` (`12 B`).
    pub fn compute_cmd_crc32(cmd_seq: u32, target_steps: i32, velocity_pps: u32) -> u32 {
        let mut buf = [0u8; OFF_CMD_PAYLOAD_LEN];
        buf[0..4].copy_from_slice(&cmd_seq.to_le_bytes());
        buf[4..8].copy_from_slice(&target_steps.to_le_bytes());
        buf[8..12].copy_from_slice(&velocity_pps.to_le_bytes());
        crc32fast::hash(&buf)
    }

    /// Queues a CRC32-authenticated pulse-step command from Core 3 Linux.
    pub fn submit_step_cmd(&mut self, target_steps: i32, velocity_pps: u32) -> u32 {
        let next_seq = self.read_u32(OFF_CMD_SEQ).wrapping_add(1);
        let cmd_crc = Self::compute_cmd_crc32(next_seq, target_steps, velocity_pps);
        self.write_i32(OFF_CMD_TARGET, target_steps);
        self.write_u32(OFF_CMD_VELOCITY, velocity_pps);
        self.write_u32(OFF_CMD_CRC32, cmd_crc);
        self.write_u32(OFF_CMD_SEQ, next_seq);
        self.stamp_header_crc();
        next_seq
    }

    /// Returns the snapshot seqlock counter (must be even and unchanged across a tear-free read).
    pub fn snap_seqlock(&self) -> u32 {
        self.read_u32(OFF_SNAP_SEQLOCK)
    }

    /// Reads the 32-byte zero-copy `Small YCC` (`736x512` UYVY in `IMAGE1`) descriptor.
    pub fn read_ycc_descriptor(&self) -> [u8; YCC_DESC_BYTES] {
        let mut out = [0u8; YCC_DESC_BYTES];
        out.copy_from_slice(&self.bytes[OFF_YCC_DESC..OFF_YCC_DESC + YCC_DESC_BYTES]);
        out
    }

    /// Verifies the IEEE-802.3 CRC32 stamped by `A7RTOS` at `+284` of the `288 B` `gr4_af_trace_v1` record.
    pub fn verify_trace_crc(&self) -> bool {
        let rec = self.read_trace_record();
        let expected = crc32fast::hash(&rec[..TRACE_REC_CRC_OFF]);
        let actual = u32::from_le_bytes([
            rec[TRACE_REC_CRC_OFF],
            rec[TRACE_REC_CRC_OFF + 1],
            rec[TRACE_REC_CRC_OFF + 2],
            rec[TRACE_REC_CRC_OFF + 3],
        ]);
        // Canonical `Gr4AfTraceV1` header [+4..+8]: version (u8 @ +4) == 1,
        // flags (u8 @ +5, bit 6 = TRACE_FLAG_HIL_CANDIDATE; bits 0..=5 unset),
        // record_len (u16 LE @ +6) == 288.
        expected == actual
            && u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]) == GR4_TRACE_MAGIC
            && (u32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]) & 0xFFFF_00FF)
                == GR4_TRACE_VER_LEN
            && (rec[5] & !TRACE_FLAG_HIL_CANDIDATE) == 0
    }

    /// Refreshes host heartbeat timestamp.
    pub fn refresh_heartbeat(&mut self, now_ms: u32, timeout_ms: u32) {
        self.write_u32(OFF_LAST_HB_MS, now_ms);
        self.write_u32(OFF_HB_TIMEOUT_MS, timeout_ms);
        self.stamp_header_crc();
    }

    /// Sets active controller slot (`Stock` or `Candidate`).
    pub fn set_slot(&mut self, slot: ControllerSlot) {
        self.write_u32(OFF_ACTIVE_SLOT, u32::from(slot.as_u8()));
        self.stamp_header_crc();
    }

    /// Reads the `slot_idx` (`0..8`) raw `u16` L/R PDAF strip from the circular buffer.
    pub fn read_pdaf_slot(
        &self,
        slot_idx: usize,
    ) -> ([u16; PDAF_SLOT_PAIRS], [u16; PDAF_SLOT_PAIRS]) {
        let base = OFF_PDAF_RING + (slot_idx % PDAF_RING_SLOTS) * PDAF_SLOT_BYTES;
        let mut left = [0u16; PDAF_SLOT_PAIRS];
        let mut right = [0u16; PDAF_SLOT_PAIRS];
        for (i, dst) in left.iter_mut().enumerate() {
            let o = base + i * 2;
            *dst = u16::from_le_bytes([self.bytes[o], self.bytes[o + 1]]);
        }
        let rbase = base + PDAF_SLOT_PAIRS * 2;
        for (i, dst) in right.iter_mut().enumerate() {
            let o = rbase + i * 2;
            *dst = u16::from_le_bytes([self.bytes[o], self.bytes[o + 1]]);
        }
        (left, right)
    }

    /// Reads the fixed `288 B` IEEE-CRC32-framed `gr4_af_trace_v1` (`"GR4T"`) record.
    pub fn read_trace_record(&self) -> [u8; TRACE_REC_BYTES] {
        let mut out = [0u8; TRACE_REC_BYTES];
        out.copy_from_slice(&self.bytes[OFF_TRACE_REC..OFF_TRACE_REC + TRACE_REC_BYTES]);
        out
    }

    /// Decodes the current mailbox header state.
    pub fn header(&self) -> MailboxHeader {
        let slot = if self.read_u32(OFF_ACTIVE_SLOT) == 1 {
            ControllerSlot::Candidate
        } else {
            ControllerSlot::Stock
        };
        MailboxHeader {
            magic: self.read_u32(OFF_MAGIC),
            version: self.read_u32(OFF_VERSION),
            active_slot: slot,
            heartbeat_timeout_ms: self.read_u32(OFF_HB_TIMEOUT_MS),
            last_heartbeat_ms: self.read_u32(OFF_LAST_HB_MS),
            now_ms: self.read_u32(OFF_NOW_MS),
            temp_deci_c: self.read_i32(OFF_TEMP_DECI_C),
            battery_soc_pct: self.read_u32(OFF_BATTERY_SOC),
            position_steps: self.read_i32(OFF_POS_STEPS),
            last_dir: self.read_i32(OFF_LAST_DIR),
            last_cmd_ms: self.read_u32(OFF_LAST_CMD_MS),
            window_start_ms: self.read_u32(OFF_WIN_START_MS),
            window_coil_ms: self.read_u32(OFF_WIN_COIL_MS),
            cumulative_coil_ms: self.read_u32(OFF_CUM_COIL_MS),
            flash_write_count: self.read_u32(OFF_FLASH_WRITES),
            watchdog_reverts: self.read_u32(OFF_WATCHDOG_REVERTS),
            cmd_seq: self.read_u32(OFF_CMD_SEQ),
            cmd_ack_seq: self.read_u32(OFF_CMD_ACK_SEQ),
            cmd_target_steps: self.read_i32(OFF_CMD_TARGET),
            cmd_velocity_pps: self.read_u32(OFF_CMD_VELOCITY),
            cmd_status: self.read_u32(OFF_CMD_STATUS),
            cmd_last_drive_ms: self.read_u32(OFF_CMD_DRIVE_MS),
            stock_passthrough_count: self.read_u32(OFF_STOCK_TICKS),
            candidate_tick_count: self.read_u32(OFF_CAND_TICKS),
            pdaf_ring_wr: self.read_u32(OFF_PDAF_RING_WR),
            pdaf_valid_slots: self.read_u32(OFF_PDAF_VALID),
            ycc_frame_seq: self.read_u32(OFF_YCC_SEQ),
            trace_seq: self.read_u32(OFF_TRACE_SEQ),
            lens_callback_count: self.read_u32(OFF_LENS_CB_COUNT),
            cmd_crc32: self.read_u32(OFF_CMD_CRC32),
            snap_seqlock: self.read_u32(OFF_SNAP_SEQLOCK),
            shutter_actuations: self.read_u32(OFF_SHUTTER_COUNT),
        }
    }
}
