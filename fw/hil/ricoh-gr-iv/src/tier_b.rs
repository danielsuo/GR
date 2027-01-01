#![forbid(unsafe_code)]

//! Core 3 Linux Tier-B advisory `PersonHead-Nano` Q7 H11 IPC daemon loop.
//!
//! Reads the `A7RTOS` -> Core 3 `SmallYcc` seqlock (`IPC_H11_TX`, `0x50AC_0000`),
//! checks the Core 3 Linux non-cached opt-in gate (`0x50AC_1000` `"G4LX"`
//! `0x584C_3447`, `0x50AC_1004` `b31 | b0`, `0x50AC_1008` `~flags` guard), sleeps
//! with zero NEON compute and paused heartbeat when disabled or
//! `kCore3TxFlagWakeDemand == 0`, decodes planar 8-bit Y (`1 B/px`) `SmallYcc`
//! luminance into `PersonHead-Nano` Q7 (ARMv7 NEON) when active, and writes
//! `IPC_H11_RX` (`0x50AC_0100`, `slot[0..22]`) with **mandatory**
//! `kCore3FlagHasCrc32` and IEEE CRC-32 over `slot[1..21]` (`84 B`), plus a
//! monotonic `hb_seq` liveness counter at `0x50AC_0180` (`slot[32]`) bumped by
//! a separate `2 ms` thread while `wake_demand == 1`.
//!
//! **Zero PL0 `CNTPCT`:** Core 3 Linux clears `CNTKCTL.PL0PCTEN`, so this module
//! never reads `CNTPCT` (nor subtracts `CNTVCT` from `CNTPCT`). `A7RTOS` latches
//! its own PL1 `CNTPCT` when `rx.seq` or `hb_seq` advances.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use gr_af_hil::TetherError;
use gr_af_vision::decode::{decode, DecodeConfig, Detection, SubjectClass};
use gr_af_vision::person_head::{forward, HeadOutputs, PersonHeadArena, INPUT_BYTES, INPUT_W};
use gr_af_vision::preprocess::Letterbox;
use gr_af_vision::weights::OwnedPersonHeadWeights;
use serde::{Deserialize, Serialize};

use crate::manifest::{
    GR4_CORE3_IPC_PAGE_VA, GR4_V121_IMAGE1_BASE_PA, GR4_V121_IMAGE1_END_PA,
    GR4_V121_SMALL_YCC_SLOT_BYTES,
};

/// Core 3 Linux non-cached opt-in IPC page (`0x50AC_1000..0x50AC_1010`).
pub const GR4_LINUX_IPC_PAGE_VA: u32 = 0x50AC_1000;
/// `"G4LX"` little-endian magic word at `0x50AC_1000`.
pub const GR4_LINUX_IPC_MAGIC: u32 = 0x584C_3447;
/// Master enable bit (`b31`) mirrored from `cfw_enable_flags` at `0x50AC_1004`.
pub const GR4_LINUX_FLAG_MASTER: u32 = 1 << 31;
/// AF enable bit (`b0`) mirrored from `cfw_enable_flags` at `0x50AC_1004`.
pub const GR4_LINUX_FLAG_AF: u32 = 1 << 0;
/// Required `G4LX` flag mask for `af-camd` Tier-B operation (`b31 | b0`).
pub const GR4_LINUX_AF_REQUIRED_MASK: u32 = GR4_LINUX_FLAG_MASTER | GR4_LINUX_FLAG_AF;

/// `IPC_H11_TX` (`0x50AC_0000`) & `IPC_H11_RX` (`0x50AC_0100`) word layout.
pub const H11_IPC_PAGE_BYTES: usize = 0x1000;
pub const H11_TX_BASE_VA: u32 = GR4_CORE3_IPC_PAGE_VA;
pub const H11_RX_OFFSET_WORDS: usize = 64; // +0x100
pub const H11_RX_PAYLOAD_WORDS: usize = 21; // slot[1..21] = 84 B
pub const H11_RX_CRC_WORD: usize = 22; // slot[22] (+0x58)
pub const H11_HB_SEQ_OFFSET_WORDS: usize = 96; // +0x180 (RX slot[32], own 64-B line)
pub const H11_FRAME_MAGIC: u32 = 0x4752_3446; // "GR4F"
pub const H11_SEQLOCK_MAGIC: u32 = 0x4752_3456; // "GR4V"
pub const H11_SEQLOCK_VERSION: u32 = 1;
pub const H11_MAX_BOXES: usize = 4;
pub const H11_MAX_RETRIES: usize = 2;
/// Mandatory IEEE CRC-32 flag on `IPC_H11_RX` `slot[5]` (`flags`).
pub const H11_RX_FLAG_HAS_CRC32: u32 = 1 << 0;
/// Wake-demand flag on `IPC_H11_TX` `slot[8]` (`+0x20`).
pub const H11_TX_FLAG_WAKE_DEMAND: u32 = 1 << 0;
/// `VisionSeqlockBox.cls` encoding (`0 = head`, `1 = person`; inverse of `SubjectClass`!).
pub const H11_WIRE_CLS_HEAD: u8 = 0;
pub const H11_WIRE_CLS_PERSON: u8 = 1;

/// Default idle sleep when `G4LX` is off or `wake_demand == 0` (`100 ms`).
pub const DEFAULT_IDLE_SLEEP: Duration = Duration::from_millis(100);
/// Default active poll interval while waiting for the next `SmallYcc` frame (`2 ms`).
pub const DEFAULT_ACTIVE_POLL: Duration = Duration::from_millis(2);
/// Default active-mode `hb_seq` heartbeat period (`2 ms`, backed by 40 MHz hrtimer).
pub const DEFAULT_HB_PERIOD: Duration = Duration::from_millis(2);

/// Hardware/shm transport providing strictly 32-bit aligned, non-exclusive
/// (zero `LDREX/STREX`) volatile accesses to `0x50AC_0000`, `0x50AC_1000`, and
/// validated `IMAGE1` `SmallYcc` slots.
pub trait TierBIpcBus: Send + Sync {
    /// Reads one 32-bit aligned word from the `0x50AC_0000` page (`word_idx < 1024`).
    fn read_ipc_u32(&self, word_idx: usize) -> u32;
    /// Writes one 32-bit aligned word to the `0x50AC_0000` page (`word_idx < 1024`).
    fn write_ipc_u32(&self, word_idx: usize, val: u32);
    /// Reads `(magic, flags, inv_flags)` from `0x50AC_1000..0x50AC_100C` (`G4LX` opt-in gate).
    fn read_g4lx_gate(&self) -> (u32, u32, u32);
    /// Full-system data memory barrier (`dmb sy` on ARMv7).
    fn dmb_sy(&self);
    /// Full-system data synchronization barrier (`dsb sy` on ARMv7).
    fn dsb_sy(&self);
    /// Copies a validated `IMAGE1` `SmallYcc` planar 8-bit Y buffer (`len <= 736*512`) into `dst`.
    fn read_small_ycc(&self, ycc_pa: u32, dst: &mut [u8]) -> Result<(), TetherError>;
    /// Optional hook to raise the heartbeat thread to `SCHED_FIFO` (best-effort).
    fn boost_heartbeat_thread(&self) {}
}

/// Decoded `IPC_H11_TX` (`0x50AC_0000`) `SmallYcc` frame descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H11TxFrame {
    pub seq: u32,
    pub frame_id: u32,
    pub ycc_pa: u32,
    pub slot_idx: u32,
    pub width: u16,
    pub height: u16,
    pub stride_px: u16,
    pub sensor_mode: u16,
    pub flags: u32,
    pub tx_cntpct: u64,
}

impl H11TxFrame {
    pub const fn wake_demand(&self) -> bool {
        (self.flags & H11_TX_FLAG_WAKE_DEMAND) != 0
    }
}

/// Returns `true` iff `0x50AC_1000..0x50AC_100C` authorizes `af-camd` Tier B
/// (magic == `"G4LX"`, `b31 | b0` set in `flags`, and `inv_flags == !flags`).
pub const fn g4lx_af_enabled(magic: u32, flags: u32, inv_flags: u32) -> bool {
    magic == GR4_LINUX_IPC_MAGIC
        && (flags & GR4_LINUX_AF_REQUIRED_MASK) == GR4_LINUX_AF_REQUIRED_MASK
        && inv_flags == !flags
}

/// Validates that a `SmallYcc` physical address + byte length stays inside `IMAGE1`.
pub const fn is_valid_image1_ycc(ycc_pa: u32, byte_len: usize) -> bool {
    if byte_len == 0 || byte_len > GR4_V121_SMALL_YCC_SLOT_BYTES as usize {
        return false;
    }
    ycc_pa >= GR4_V121_IMAGE1_BASE_PA
        && ycc_pa <= GR4_V121_IMAGE1_END_PA - GR4_V121_SMALL_YCC_SLOT_BYTES
}

/// Reads `IPC_H11_TX` (`0x50AC_0000`) with at most [`H11_MAX_RETRIES`] non-blocking
/// seqlock attempts. Returns `None` on torn, empty, or invalid descriptors.
pub fn read_h11_tx(bus: &dyn TierBIpcBus) -> Option<H11TxFrame> {
    for _ in 0..H11_MAX_RETRIES {
        let s1 = bus.read_ipc_u32(0);
        if s1 == 0 || (s1 & 1) != 0 {
            continue;
        }
        bus.dmb_sy();
        let mut w = [0u32; 13];
        w[0] = s1;
        for (i, slot) in w.iter_mut().enumerate().skip(1) {
            *slot = bus.read_ipc_u32(i);
        }
        bus.dmb_sy();
        let s2 = bus.read_ipc_u32(0);
        if s1 != s2 {
            continue;
        }
        if w[1] != H11_FRAME_MAGIC || w[2] != H11_SEQLOCK_VERSION || w[5] > 4 {
            return None;
        }
        let width = (w[6] & 0xffff) as u16;
        let height = (w[6] >> 16) as u16;
        let stride_px = (w[7] & 0xffff) as u16;
        let sensor_mode = (w[7] >> 16) as u16;
        let tx_cntpct = u64::from(w[11]) | (u64::from(w[12]) << 32);
        return Some(H11TxFrame {
            seq: s1,
            frame_id: w[3],
            ycc_pa: w[4],
            slot_idx: w[5],
            width,
            height,
            stride_px,
            sensor_mode,
            flags: w[8],
            tx_cntpct,
        });
    }
    None
}

/// Encodes `slot[1..22]` (`21` payload words + `slot[22]` mandatory IEEE CRC-32)
/// for `IPC_H11_RX` (`0x50AC_0100`), mapping `SubjectClass::Head -> 0` and
/// `SubjectClass::Person -> 1` to match `VisionSeqlockBox`.
pub fn encode_h11_rx_words(
    src_frame_id: u32,
    detections: &[Detection],
) -> ([u32; H11_RX_PAYLOAD_WORDS], u32) {
    let mut payload = [0u32; H11_RX_PAYLOAD_WORDS];
    // Prioritize heads over persons (matching `decode_vision_seqlock_q16`), then score.
    let mut picked: [Option<Detection>; H11_MAX_BOXES] = [None; H11_MAX_BOXES];
    let mut n = 0usize;
    for want_head in [true, false] {
        for &d in detections {
            if n >= H11_MAX_BOXES {
                break;
            }
            let is_head = matches!(d.class, SubjectClass::Head);
            if is_head == want_head && d.x0_q16 < d.x1_q16 && d.y0_q16 < d.y1_q16 {
                picked[n] = Some(d);
                n += 1;
            }
        }
    }

    payload[0] = H11_SEQLOCK_MAGIC;
    payload[1] = H11_SEQLOCK_VERSION;
    payload[2] = src_frame_id;
    payload[3] = n as u32;
    payload[4] = H11_RX_FLAG_HAS_CRC32;
    for (i, slot) in picked.iter().enumerate().take(n) {
        if let Some(d) = slot {
            let base = 5 + i * 4;
            let cls = match d.class {
                SubjectClass::Head => H11_WIRE_CLS_HEAD,
                SubjectClass::Person => H11_WIRE_CLS_PERSON,
            };
            let score_q15 = d.score_q16 >> 1;
            let track_id = (i as u8).wrapping_add(1);
            payload[base] = u32::from(d.x0_q16) | (u32::from(d.y0_q16) << 16);
            payload[base + 1] = u32::from(d.x1_q16) | (u32::from(d.y1_q16) << 16);
            payload[base + 2] =
                u32::from(score_q15) | (u32::from(cls) << 16) | (u32::from(track_id) << 24);
            payload[base + 3] = 0; // vx_q15 = 0, vy_q15 = 0
        }
    }

    let mut bytes = [0u8; H11_RX_PAYLOAD_WORDS * 4];
    for (i, word) in payload.iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    let crc = crc32fast::hash(&bytes);
    (payload, crc)
}

/// Publishes one `IPC_H11_RX` (`0x50AC_0100`) packet using odd/even seqlock
/// with `dmb sy` / `dsb sy` and strictly 32-bit aligned writes (zero `LDREX/STREX`).
pub fn publish_h11_rx(bus: &dyn TierBIpcBus, src_frame_id: u32, detections: &[Detection]) -> u32 {
    let (payload, crc) = encode_h11_rx_words(src_frame_id, detections);
    let old_even = bus.read_ipc_u32(H11_RX_OFFSET_WORDS) & !1u32;
    let odd = old_even.wrapping_add(1);
    let next_even = old_even.wrapping_add(2);
    bus.write_ipc_u32(H11_RX_OFFSET_WORDS, odd);
    bus.dmb_sy();
    for (i, &word) in payload.iter().enumerate() {
        bus.write_ipc_u32(H11_RX_OFFSET_WORDS + 1 + i, word);
    }
    bus.write_ipc_u32(H11_RX_OFFSET_WORDS + H11_RX_CRC_WORD, crc);
    for i in (H11_RX_CRC_WORD + 1)..32 {
        bus.write_ipc_u32(H11_RX_OFFSET_WORDS + i, 0);
    }
    bus.dmb_sy();
    bus.write_ipc_u32(H11_RX_OFFSET_WORDS, next_even);
    bus.dsb_sy();
    next_even
}

/// Deterministic integer-only box-downsampled planar 8-bit Y (`1 B/px`,
/// cold-verified at GR IV `v1.21` `0x538e8c78..0x538e8c88`) -> `128x96`
/// letterboxed `YCbCr` `i8` (`Y = avg - 128`, neutral chroma `Cb = Cr = 0`,
/// neutral gray `(0, 0, 0)` letterbox pad).
pub fn letterbox_planar_y_to_ycbcr_i8(
    luma: &[u8],
    src_w: usize,
    src_h: usize,
    stride_bytes: usize,
    out: &mut [i8; INPUT_BYTES],
) -> Result<Letterbox, TetherError> {
    if src_w == 0 || src_h == 0 || stride_bytes < src_w {
        return Err(TetherError::InvalidArgument(format!(
            "invalid planar-Y geometry {src_w}x{src_h} stride={stride_bytes}"
        )));
    }
    let need = stride_bytes
        .checked_mul(src_h)
        .ok_or_else(|| TetherError::InvalidArgument("planar-Y size overflow".into()))?;
    if luma.len() < need {
        return Err(TetherError::InvalidArgument(format!(
            "planar-Y buffer too small: {} < {need}",
            luma.len()
        )));
    }
    let lb = Letterbox::compute(src_w, src_h)
        .map_err(|e| TetherError::InvalidArgument(format!("letterbox: {e}")))?;
    out.fill(0);
    let nw = usize::from(lb.new_w);
    let nh = usize::from(lb.new_h);
    let px = usize::from(lb.pad_x);
    let py = usize::from(lb.pad_y);
    for dy in 0..nh {
        let y0 = (dy * src_h) / nh;
        let y1 = ((dy + 1) * src_h).div_ceil(nh).max(y0 + 1).min(src_h);
        let out_row = (py + dy) * INPUT_W * 3;
        for dx in 0..nw {
            let x0 = (dx * src_w) / nw;
            let x1 = ((dx + 1) * src_w).div_ceil(nw).max(x0 + 1).min(src_w);
            let mut sy_acc = 0u32;
            let mut cnt = 0u32;
            for sy in y0..y1 {
                let row = sy * stride_bytes;
                for &y in &luma[row + x0..row + x1] {
                    sy_acc += u32::from(y);
                    cnt += 1;
                }
            }
            let half = cnt >> 1;
            let y = ((sy_acc + half) / cnt) as i32 - 128;
            let o = out_row + (px + dx) * 3;
            out[o] = y as i8;
            out[o + 1] = 0;
            out[o + 2] = 0;
        }
    }
    Ok(lb)
}

/// Configuration for [`run_tier_b_loop`].
#[derive(Debug, Clone)]
pub struct TierBConfig {
    pub idle_sleep: Duration,
    pub active_poll: Duration,
    pub hb_period: Duration,
    pub decode_cfg: DecodeConfig,
    /// Optional bounded runtime for deterministic QEMU/CI verification (`None` = forever).
    pub max_runtime: Option<Duration>,
    /// Optional maximum inference count (`None` = unlimited).
    pub max_inferences: Option<u64>,
    /// Exit immediately (status 0) if `G4LX` is disabled at startup (otherwise sleep & re-check).
    pub exit_if_disabled: bool,
}

impl Default for TierBConfig {
    fn default() -> Self {
        Self {
            idle_sleep: DEFAULT_IDLE_SLEEP,
            active_poll: DEFAULT_ACTIVE_POLL,
            hb_period: DEFAULT_HB_PERIOD,
            decode_cfg: DecodeConfig::DEFAULT,
            max_runtime: None,
            max_inferences: None,
            exit_if_disabled: false,
        }
    }
}

/// Summary counters returned when [`run_tier_b_loop`] exits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TierBStats {
    pub inferences: u64,
    pub published_boxes: u64,
    pub idle_sleeps: u64,
    pub gate_disabled_sleeps: u64,
    pub rejected_frames: u64,
    pub hb_seq_final: u32,
    pub last_rx_seq: u32,
    pub last_frame_id: u32,
    pub last_tx_cntpct: u64,
}

/// Runs the advisory Core 3 Tier-B `PersonHead-Nano` Q7 loop with a dedicated
/// lightweight heartbeat thread that increments `0x50AC_0180` (`hb_seq`) only
/// while `G4LX` is enabled AND `wake_demand == 1`.
pub fn run_tier_b_loop(
    bus: Arc<dyn TierBIpcBus>,
    q7_bytes: &[u8],
    cfg: TierBConfig,
) -> Result<TierBStats, TetherError> {
    // Fail-closed gate check BEFORE parsing weights, allocating inference
    // arenas, or spawning the heartbeat thread.
    if cfg.exit_if_disabled {
        let (magic, flags, inv_flags) = bus.read_g4lx_gate();
        if !g4lx_af_enabled(magic, flags, inv_flags) {
            return Ok(TierBStats::default());
        }
    }

    let mut owned = Box::new(OwnedPersonHeadWeights::new());
    owned
        .load_from_q7_bytes(q7_bytes)
        .map_err(|e| TetherError::InvalidArgument(format!("load PersonHead-Nano .q7: {e}")))?;
    let weights_view = owned.as_weights();
    let validated = weights_view
        .validate()
        .map_err(|e| TetherError::InvalidArgument(format!("validate PersonHead-Nano .q7: {e}")))?;

    let mut arena = Box::new(PersonHeadArena::new());
    let mut heads = Box::new(HeadOutputs::new());
    let mut input = Box::new([0i8; INPUT_BYTES]);
    let mut ycc_buf = vec![0u8; GR4_V121_SMALL_YCC_SLOT_BYTES as usize];

    let stop = Arc::new(AtomicBool::new(false));
    let hb_active = Arc::new(AtomicBool::new(false));
    let init_hb = bus.read_ipc_u32(H11_HB_SEQ_OFFSET_WORDS);
    let hb_counter = Arc::new(AtomicU32::new(init_hb));

    let hb_bus = Arc::clone(&bus);
    let hb_stop = Arc::clone(&stop);
    let hb_on = Arc::clone(&hb_active);
    let hb_cnt = Arc::clone(&hb_counter);
    let hb_period = cfg.hb_period;
    let hb_idle = cfg.idle_sleep;
    let hb_handle = thread::Builder::new()
        .name("af-camd-hb".into())
        .spawn(move || {
            hb_bus.boost_heartbeat_thread();
            while !hb_stop.load(Ordering::Acquire) {
                if hb_on.load(Ordering::Acquire) {
                    let next = hb_cnt.load(Ordering::Relaxed).wrapping_add(1);
                    hb_cnt.store(next, Ordering::Relaxed);
                    hb_bus.write_ipc_u32(H11_HB_SEQ_OFFSET_WORDS, next);
                    hb_bus.dsb_sy();
                    thread::park_timeout(hb_period);
                } else {
                    // Park with zero CPU/IPC traffic while wake_demand == 0.
                    thread::park_timeout(hb_idle);
                }
            }
        })
        .map_err(|e| TetherError::Io(format!("spawn heartbeat thread: {e}")))?;

    let started = Instant::now();
    let mut stats = TierBStats::default();
    let mut last_tx_seq = 0u32;

    let set_hb = |want: bool| {
        let prev = hb_active.swap(want, Ordering::AcqRel);
        if want && !prev {
            hb_handle.thread().unpark();
        }
    };

    loop {
        if let Some(limit) = cfg.max_runtime {
            if started.elapsed() >= limit {
                break;
            }
        }
        if let Some(max_inf) = cfg.max_inferences {
            if stats.inferences >= max_inf {
                break;
            }
        }

        let (magic, flags, inv_flags) = bus.read_g4lx_gate();
        if !g4lx_af_enabled(magic, flags, inv_flags) {
            set_hb(false);
            if cfg.exit_if_disabled {
                break;
            }
            stats.gate_disabled_sleeps += 1;
            thread::sleep(cfg.idle_sleep);
            continue;
        }

        let Some(tx) = read_h11_tx(bus.as_ref()) else {
            set_hb(false);
            stats.idle_sleeps += 1;
            thread::sleep(cfg.idle_sleep);
            continue;
        };

        if !tx.wake_demand() {
            set_hb(false);
            last_tx_seq = tx.seq;
            stats.idle_sleeps += 1;
            thread::sleep(cfg.idle_sleep);
            continue;
        }

        set_hb(true);
        if tx.seq == last_tx_seq {
            thread::sleep(cfg.active_poll);
            continue;
        }
        last_tx_seq = tx.seq;

        let w = usize::from(tx.width);
        let h = usize::from(tx.height);
        let stride = usize::from(tx.stride_px);
        // Planar 8-bit Y (1 B/px, cold-verified at 0x538e8c78): halves O_SYNC copy.
        let Some(need) = stride.checked_mul(h) else {
            stats.rejected_frames += 1;
            continue;
        };
        if w == 0 || h == 0 || stride < w || !is_valid_image1_ycc(tx.ycc_pa, need) {
            stats.rejected_frames += 1;
            continue;
        }

        let slice = &mut ycc_buf[..need];
        if bus.read_small_ycc(tx.ycc_pa, slice).is_err() {
            stats.rejected_frames += 1;
            continue;
        }
        let Ok(lb) = letterbox_planar_y_to_ycbcr_i8(slice, w, h, stride, &mut input) else {
            stats.rejected_frames += 1;
            continue;
        };

        forward(validated, &input, &mut arena, &mut heads);
        let decoded = decode(&heads, lb, cfg.decode_cfg);
        let dets = decoded.detections();
        let rx_seq = publish_h11_rx(bus.as_ref(), tx.frame_id, dets);
        stats.inferences += 1;
        stats.published_boxes += dets.len().min(H11_MAX_BOXES) as u64;
        stats.last_rx_seq = rx_seq;
        stats.last_frame_id = tx.frame_id;
        stats.last_tx_cntpct = tx.tx_cntpct;
    }

    hb_active.store(false, Ordering::Release);
    stop.store(true, Ordering::Release);
    hb_handle.thread().unpark();
    let _ = hb_handle.join();
    stats.hb_seq_final = hb_counter.load(Ordering::Relaxed);
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_rx_sets_mandatory_crc_and_maps_head_to_zero() {
        let dets = [
            Detection {
                class: SubjectClass::Person,
                score_q16: 50_000,
                cls_q16: 50_000,
                iou_q16: 50_000,
                x0_q16: 1000,
                y0_q16: 2000,
                x1_q16: 9000,
                y1_q16: 12000,
                stride: 8,
            },
            Detection {
                class: SubjectClass::Head,
                score_q16: 40_000,
                cls_q16: 40_000,
                iou_q16: 40_000,
                x0_q16: 3000,
                y0_q16: 2200,
                x1_q16: 6000,
                y1_q16: 5000,
                stride: 4,
            },
        ];
        let (words, crc) = encode_h11_rx_words(42, &dets);
        assert_eq!(words[0], H11_SEQLOCK_MAGIC);
        assert_eq!(words[1], H11_SEQLOCK_VERSION);
        assert_eq!(words[2], 42);
        assert_eq!(words[3], 2);
        assert_eq!(words[4] & H11_RX_FLAG_HAS_CRC32, H11_RX_FLAG_HAS_CRC32);
        // Box 0 must be Head (cls == 0, score_q15 == 20_000).
        assert_eq!((words[7] >> 16) & 0xff, u32::from(H11_WIRE_CLS_HEAD));
        assert_eq!(words[7] & 0xffff, 20_000);
        // Box 1 must be Person (cls == 1, score_q15 == 25_000).
        assert_eq!((words[11] >> 16) & 0xff, u32::from(H11_WIRE_CLS_PERSON));
        assert_eq!(words[11] & 0xffff, 25_000);
        let mut raw = [0u8; 84];
        for (i, w) in words.iter().enumerate() {
            raw[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        assert_eq!(crc, crc32fast::hash(&raw));
    }

    #[test]
    fn g4lx_gate_requires_magic_master_af_bit_and_complement_guard() {
        let f1 = (1 << 31) | 1;
        let f2 = (1 << 31) | 0x0000_7fff;
        assert!(g4lx_af_enabled(0x584C_3447, f1, !f1));
        assert!(g4lx_af_enabled(0x584C_3447, f2, !f2));
        // Wrong/missing 0x50ac1008 complement guard must fail closed!
        assert!(!g4lx_af_enabled(0x584C_3447, f1, 0));
        assert!(!g4lx_af_enabled(0x584C_3447, f1, f1));
        assert!(!g4lx_af_enabled(0x584C_3447, f2, (!f2) ^ 1));
        assert!(!g4lx_af_enabled(0, f1, !f1));
        assert!(!g4lx_af_enabled(0x4734_4C58, f1, !f1));
        assert!(!g4lx_af_enabled(0x584C_3447, 1 << 31, !(1u32 << 31)));
        assert!(!g4lx_af_enabled(0x584C_3447, 1, !1u32));
    }

    #[test]
    fn planar_y_letterbox_uses_1_byte_per_pixel_and_neutral_chroma() {
        // 128x96 exact-ratio planar Y buffer (12,288 B, NOT 24,576 B UYVY).
        let (w, h) = (128usize, 96usize);
        let mut luma = vec![40u8; w * h];
        for y in 20..76 {
            for x in 40..88 {
                luma[y * w + x] = 220;
            }
        }
        let mut out = [99i8; INPUT_BYTES];
        let lb = letterbox_planar_y_to_ycbcr_i8(&luma, w, h, w, &mut out).unwrap();
        assert_eq!((lb.new_w, lb.new_h, lb.pad_x, lb.pad_y), (128, 96, 0, 0));
        // Background pixel (0, 0): Y = 40 - 128 = -88, Cb = 0, Cr = 0.
        assert_eq!(&out[0..3], &[-88, 0, 0]);
        // Foreground pixel (50, 40): Y = 220 - 128 = 92, Cb = 0, Cr = 0.
        let o = (40 * INPUT_W + 50) * 3;
        assert_eq!(&out[o..o + 3], &[92, 0, 0]);
        // Reject undersized buffer.
        assert!(letterbox_planar_y_to_ycbcr_i8(&luma[..w * h - 1], w, h, w, &mut out).is_err());
    }

    #[test]
    fn exit_if_disabled_skips_weights_ipc_and_heartbeat_thread() {
        struct GateOnlyBus;
        impl TierBIpcBus for GateOnlyBus {
            fn read_ipc_u32(&self, _word_idx: usize) -> u32 {
                panic!("disabled gate must not read IPC page");
            }
            fn write_ipc_u32(&self, _word_idx: usize, _val: u32) {
                panic!("disabled gate must not write IPC page");
            }
            fn read_g4lx_gate(&self) -> (u32, u32, u32) {
                (0, 0, 0)
            }
            fn dmb_sy(&self) {}
            fn dsb_sy(&self) {}
            fn read_small_ycc(&self, _ycc_pa: u32, _dst: &mut [u8]) -> Result<(), TetherError> {
                panic!("disabled gate must not read SmallYcc");
            }
            fn boost_heartbeat_thread(&self) {
                panic!("disabled gate must not spawn heartbeat thread");
            }
        }

        let cfg = TierBConfig {
            exit_if_disabled: true,
            ..TierBConfig::default()
        };
        // Corrupt/empty weights would error if parsed; returning Ok proves early exit.
        let stats = run_tier_b_loop(Arc::new(GateOnlyBus), &[], cfg).unwrap();
        assert_eq!(stats, TierBStats::default());
    }
}
