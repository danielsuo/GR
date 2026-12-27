//! Camera-agnostic, `#![no_std]`, zero-heap autofocus hook, code-cave layout,
//! in-hook actuator safety envelope, volatile shared-RAM mailbox/seqlock, and
//! telemetry ring wire contract.
//!
//! Contains **zero** vendor-specific virtual addresses, register offsets,
//! partition names, or proprietary firmware bytes. Concrete camera target
//! bindings live under [`crate::targets`] (for example
//! [`crate::targets::ricoh_gr4`] and [`crate::targets::ricoh_gr3`]).

use serde::{Deserialize, Serialize};

/// Canonical 6-symbol `#![no_std]` frontier AF controller C-ABI exported by
/// `gr-af-core` (`--features embedded-abi`) and linked by per-camera hook targets.
pub const FRONTIER_CONTROLLER_ABI_EXPORTS: [&str; 6] = [
    "af_frontier_init",
    "af_frontier_pre_trigger",
    "af_frontier_on_trigger",
    "af_frontier_step",
    "af_frontier_seqlock",
    "af_frontier_state_bytes",
];

/// Fixed byte length of the generic [`TelemetryRingHeader`] wire prefix.
pub const TELEMETRY_RING_HEADER_BYTES: usize = 16;

/// Instruction-set state for compiled freestanding code caves and branch sites.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaveIsa {
    Arm,
    Thumb2,
}

/// Compiler ABI/FPU/optimization profile for freestanding code caves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaveProfile {
    /// Cortex-A7 hard-float VFPv4/NEON `-O2` profile (e.g. INT8 phase-confidence MLP).
    HardFloatNeonO2,
    /// Strict soft-float, zero-VFP/NEON (`-mfpu=none -mfloat-abi=soft`) `-Oz`
    /// profile for read-only executable hook trampolines and telemetry.
    SoftFloatNoFpuOz,
}

/// Vendor-agnostic executable code-cave memory window descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaveRegionDescriptor {
    pub name: &'static str,
    pub base_va: u32,
    pub max_bytes: u32,
    pub isa: CaveIsa,
    /// When `true`, writable `.data`/`.bss`/`.got` sections are forbidden (`W^X` RO/RX).
    pub read_only_exec: bool,
}

impl CaveRegionDescriptor {
    pub const fn end_va(&self) -> Option<u32> {
        self.base_va.checked_add(self.max_bytes)
    }

    pub const fn is_valid(&self) -> bool {
        !self.name.is_empty()
            && self.max_bytes > 0
            && (self.base_va & 3) == 0
            && (self.max_bytes & 3) == 0
            && self.end_va().is_some()
    }

    pub const fn contains_addr(&self, addr: u32) -> bool {
        let Some(end) = self.end_va() else {
            return false;
        };
        addr >= self.base_va && addr < end
    }

    pub const fn overlaps(&self, other: &Self) -> bool {
        let (Some(a_end), Some(b_end)) = (self.end_va(), other.end_va()) else {
            return true;
        };
        self.base_va < b_end && other.base_va < a_end
    }
}

/// Vendor-agnostic verified stock firmware hook entry or branch call-site
/// descriptor (stores only the SHA-256 of the 4-byte stock instruction word;
/// zero proprietary firmware bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HookSiteSpec {
    pub name: &'static str,
    pub va: u32,
    pub word_sha256: &'static str,
    /// When `Some(target)`, the stock 4-byte word is an unconditional branch-and-link to `target`.
    pub expected_bl_target: Option<u32>,
}

impl HookSiteSpec {
    pub const fn is_valid(&self) -> bool {
        !self.name.is_empty() && (self.va & 3) == 0 && self.word_sha256.len() == 64
    }
}

/// Camera-agnostic in-hook focus-actuator safety envelope (soft travel limits,
/// cold-temperature velocity derating, reversal settle, and pre-trigger duty cap).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HookActuatorFence {
    pub soft_min_steps: i32,
    pub soft_max_steps: i32,
    pub min_rate_sps: u16,
    pub max_warm_rate_sps: u16,
    pub max_cold_rate_sps: u16,
    pub cold_temp_thresh_deci_c: i16,
    pub reversal_settle_ms: u32,
    pub pre_trigger_window_ms: u32,
    pub pre_trigger_max_duty_ms: u32,
}

impl HookActuatorFence {
    pub const fn is_valid(&self) -> bool {
        self.soft_min_steps < self.soft_max_steps
            && self.min_rate_sps > 0
            && self.min_rate_sps <= self.max_cold_rate_sps
            && self.max_cold_rate_sps <= self.max_warm_rate_sps
            && self.pre_trigger_window_ms > 0
            && self.pre_trigger_max_duty_ms <= self.pre_trigger_window_ms
    }

    /// Clamps a requested focus target strictly inside `[soft_min_steps, soft_max_steps]`.
    pub const fn clamp_steps(&self, target_steps: i32) -> i32 {
        if target_steps < self.soft_min_steps {
            self.soft_min_steps
        } else if target_steps > self.soft_max_steps {
            self.soft_max_steps
        } else {
            target_steps
        }
    }

    /// Clamps a requested drive rate inside `[min_rate_sps, max_rate]` while
    /// enforcing cold-temperature velocity derating at or below `cold_temp_thresh_deci_c`.
    pub const fn clamp_rate_sps(&self, requested_sps: u16, temp_deci_c: i16) -> u16 {
        let cap = if temp_deci_c <= self.cold_temp_thresh_deci_c {
            self.max_cold_rate_sps
        } else {
            self.max_warm_rate_sps
        };
        if requested_sps < self.min_rate_sps {
            self.min_rate_sps
        } else if requested_sps > cap {
            cap
        } else {
            requested_sps
        }
    }

    /// Returns `true` if adding `drive_ms` keeps active coil duty within the
    /// configured pre-trigger window cap.
    pub const fn pre_trigger_duty_within_cap(&self, used_ms: u32, drive_ms: u32) -> bool {
        match used_ms.checked_add(drive_ms) {
            Some(total) => total <= self.pre_trigger_max_duty_ms,
            None => false,
        }
    }
}

/// Camera-agnostic volatile shared-RAM mailbox and fixed-size telemetry ring
/// wire specification linking an RTOS AF hook and a companion daemon/host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HookMailboxSpec {
    pub ipc_page_va: u32,
    pub rx_slot_va: u32,
    pub hook_state_va: u32,
    pub hook_state_bytes: usize,
    pub crc32_flag_mask: u32,
    pub frame_desc_magic: u32,
    pub trace_record_magic: u32,
    pub trace_ring_magic: u32,
    pub trace_format_version: u8,
    pub trace_record_bytes: usize,
    pub trace_ring_header_bytes: usize,
    pub fallback_tile_mask: u16,
}

impl HookMailboxSpec {
    pub const fn is_valid(&self) -> bool {
        (self.ipc_page_va & 3) == 0
            && (self.rx_slot_va & 3) == 0
            && self.rx_slot_va >= self.ipc_page_va
            && (self.hook_state_va & 3) == 0
            && self.hook_state_bytes > 0
            && self.crc32_flag_mask != 0
            && self.trace_format_version > 0
            && self.trace_record_bytes > 4
            && self.trace_ring_header_bytes == TELEMETRY_RING_HEADER_BYTES
            && self.fallback_tile_mask != 0
    }
}

/// Fixed 16-byte little-endian header for volatile in-RAM AF telemetry rings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelemetryRingHeader {
    pub magic: u32,
    pub version: u8,
    pub flags: u8,
    pub record_bytes: u16,
    pub capacity: u32,
    pub write_seq: u32,
}

impl TelemetryRingHeader {
    pub const BYTE_LEN: usize = TELEMETRY_RING_HEADER_BYTES;

    pub const fn to_le_bytes(self) -> [u8; Self::BYTE_LEN] {
        let m = self.magic.to_le_bytes();
        let r = self.record_bytes.to_le_bytes();
        let c = self.capacity.to_le_bytes();
        let w = self.write_seq.to_le_bytes();
        [
            m[0],
            m[1],
            m[2],
            m[3],
            self.version,
            self.flags,
            r[0],
            r[1],
            c[0],
            c[1],
            c[2],
            c[3],
            w[0],
            w[1],
            w[2],
            w[3],
        ]
    }

    pub const fn decode_checked(
        raw: [u8; Self::BYTE_LEN],
        expected_magic: u32,
        expected_version: u8,
        expected_record_bytes: u16,
    ) -> Option<Self> {
        let hdr = Self {
            magic: u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            version: raw[4],
            flags: raw[5],
            record_bytes: u16::from_le_bytes([raw[6], raw[7]]),
            capacity: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
            write_seq: u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
        };
        if hdr.magic != expected_magic
            || hdr.version != expected_version
            || hdr.record_bytes != expected_record_bytes
            || hdr.capacity == 0
        {
            None
        } else {
            Some(hdr)
        }
    }
}

/// Returns `true` when a seqlock generation word indicates an active writer (odd).
pub const fn seqlock_write_in_progress(seq: u32) -> bool {
    (seq & 1) != 0
}

/// Returns `true` iff a reader's `(seq_before, seq_after)` pair proves a
/// tear-free snapshot (even generation and identical before/after).
pub const fn seqlock_read_consistent(seq_before: u32, seq_after: u32) -> bool {
    !seqlock_write_in_progress(seq_before) && seq_before == seq_after
}

/// Table-free, `#![no_std]` IEEE 802.3 CRC-32 (`poly = 0xEDB8_8320`) used to
/// verify shared-RAM mailbox commands and AF telemetry records in place.
pub const fn ieee_crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    let mut i = 0usize;
    while i < bytes.len() {
        crc ^= bytes[i] as u32;
        let mut bit = 0;
        while bit < 8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320u32 & mask);
            bit += 1;
        }
        i += 1;
    }
    !crc
}

/// Complete, `#![no_std]` target hook registration binding a specific camera
/// firmware revision to the vendor-agnostic hook, cave, actuator, and mailbox
/// contract. Zero flash-write surface exists on this descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetHookContract {
    pub target_slug: &'static str,
    pub aliases: &'static [&'static str],
    pub vendor_slug: &'static str,
    pub firmware_version: &'static str,
    pub controller_exports: &'static [&'static str],
    pub hook_exports: &'static [&'static str],
    pub cave_regions: &'static [CaveRegionDescriptor],
    pub hook_sites: &'static [HookSiteSpec],
    pub actuator_fence: Option<HookActuatorFence>,
    pub mailbox: Option<HookMailboxSpec>,
}

impl TargetHookContract {
    /// Compile-time invariant check ensuring disjoint aligned caves, valid
    /// SHA-256 hook-site records, valid actuator bounds, and valid mailbox spec.
    pub const fn invariants_hold(&self) -> bool {
        if self.target_slug.is_empty()
            || self.vendor_slug.is_empty()
            || self.firmware_version.is_empty()
            || self.cave_regions.is_empty()
            || self.hook_sites.is_empty()
        {
            return false;
        }
        let mut i = 0;
        while i < self.cave_regions.len() {
            if !self.cave_regions[i].is_valid() {
                return false;
            }
            let mut j = i + 1;
            while j < self.cave_regions.len() {
                if self.cave_regions[i].overlaps(&self.cave_regions[j]) {
                    return false;
                }
                j += 1;
            }
            i += 1;
        }
        let mut s = 0;
        while s < self.hook_sites.len() {
            if !self.hook_sites[s].is_valid() {
                return false;
            }
            let mut t = s + 1;
            while t < self.hook_sites.len() {
                if self.hook_sites[s].va == self.hook_sites[t].va {
                    return false;
                }
                t += 1;
            }
            s += 1;
        }
        if let Some(ref fence) = self.actuator_fence {
            if !fence.is_valid() {
                return false;
            }
        }
        if let Some(ref mb) = self.mailbox {
            if !mb.is_valid() {
                return false;
            }
        }
        true
    }
}

/// Focus-limiter mode matching the 24-byte `SwFocusLimiterConfig` wire contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum FocusLimitMode {
    Off = 0,
    MacroWindow = 1,
    NearPriority = 2,
    FarInfinity = 3,
}

/// Fixed-layout (`24` bytes, LE) in-RAM software focus-limiter control record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwFocusLimiterConfig {
    pub enabled: bool,
    pub override_mode: FocusLimitMode,
    pub last_move_dir: i8,
    pub backlash_pulses: u8,
    pub min_pulse: i32,
    pub max_pulse: i32,
    pub hw_min_pulse: i32,
    pub hw_max_pulse: i32,
    pub candidate_pulse: i32,
}

impl SwFocusLimiterConfig {
    pub const BYTE_LEN: usize = 24;

    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            override_mode: FocusLimitMode::Off,
            last_move_dir: 0,
            backlash_pulses: 0,
            min_pulse: 0,
            max_pulse: 0,
            hw_min_pulse: 0,
            hw_max_pulse: 0,
            candidate_pulse: 0,
        }
    }

    pub fn to_le_bytes(self) -> [u8; Self::BYTE_LEN] {
        let mut b = [0u8; Self::BYTE_LEN];
        b[0] = u8::from(self.enabled);
        b[1] = self.override_mode as u8;
        b[2] = self.last_move_dir as u8;
        b[3] = self.backlash_pulses;
        b[4..8].copy_from_slice(&self.min_pulse.to_le_bytes());
        b[8..12].copy_from_slice(&self.max_pulse.to_le_bytes());
        b[12..16].copy_from_slice(&self.hw_min_pulse.to_le_bytes());
        b[16..20].copy_from_slice(&self.hw_max_pulse.to_le_bytes());
        b[20..24].copy_from_slice(&self.candidate_pulse.to_le_bytes());
        b
    }
}

/// Fixed-layout (`24` bytes, LE) in-RAM software focus-limiter telemetry record.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwFocusLimiterTelemetry {
    pub invocations: u32,
    pub stock_mode: u32,
    pub effective_mode: u32,
    pub clamped_pulse: i32,
    pub compensated_pulse: i32,
    pub clamp_applied: bool,
    pub backlash_applied: bool,
}

impl SwFocusLimiterTelemetry {
    pub const BYTE_LEN: usize = 24;

    pub const fn from_le_bytes(b: [u8; Self::BYTE_LEN]) -> Self {
        Self {
            invocations: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            stock_mode: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            effective_mode: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            clamped_pulse: i32::from_le_bytes([b[12], b[13], b[14], b[15]]),
            compensated_pulse: i32::from_le_bytes([b[16], b[17], b[18], b[19]]),
            clamp_applied: b[20] != 0,
            backlash_applied: b[21] != 0,
        }
    }
}

/// Fixed-layout (`16` bytes, LE) in-RAM 1D phase-confidence gate control record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZafConfConfig {
    pub enabled: bool,
    pub min_confidence_q8: u8,
    pub second_best_ratio_q7: u8,
    pub max_flip_pct_q7: u8,
    pub noise_floor_per_px: u16,
    pub left_contrast_hint: u32,
    pub soft_attenuate: bool,
}

impl ZafConfConfig {
    pub const BYTE_LEN: usize = 16;

    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            min_confidence_q8: 0,
            second_best_ratio_q7: 0,
            max_flip_pct_q7: 0,
            noise_floor_per_px: 0,
            left_contrast_hint: 0,
            soft_attenuate: false,
        }
    }

    pub const fn default_active(noise_floor_per_px: u16) -> Self {
        Self {
            enabled: true,
            min_confidence_q8: 128,
            second_best_ratio_q7: 32,
            max_flip_pct_q7: 32,
            noise_floor_per_px,
            left_contrast_hint: 0,
            soft_attenuate: false,
        }
    }

    pub fn to_le_bytes(self) -> [u8; Self::BYTE_LEN] {
        let mut b = [0u8; Self::BYTE_LEN];
        b[0] = u8::from(self.enabled);
        b[1] = self.min_confidence_q8;
        b[2] = self.second_best_ratio_q7;
        b[3] = self.max_flip_pct_q7;
        b[4..6].copy_from_slice(&self.noise_floor_per_px.to_le_bytes());
        b[8..12].copy_from_slice(&self.left_contrast_hint.to_le_bytes());
        b[12..16].copy_from_slice(&u32::from(self.soft_attenuate).to_le_bytes());
        b
    }
}

/// Fixed-layout (`24` bytes, LE) in-RAM 1D phase-confidence telemetry record.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZafConfTelemetry {
    pub invocations: u32,
    pub raw_contrast: u32,
    pub effective_contrast: u32,
    pub max_adj_diff: u16,
    pub sign_flips: u16,
    pub confidence_q8: u8,
    pub gate_passed: bool,
    pub noise_rejected: bool,
    pub alias_rejected: bool,
    pub mlp_logit_q7: i16,
}

impl ZafConfTelemetry {
    pub const BYTE_LEN: usize = 24;

    pub const fn from_le_bytes(b: [u8; Self::BYTE_LEN]) -> Self {
        Self {
            invocations: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            raw_contrast: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            effective_contrast: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            max_adj_diff: u16::from_le_bytes([b[12], b[13]]),
            sign_flips: u16::from_le_bytes([b[14], b[15]]),
            confidence_q8: b[16],
            gate_passed: b[17] != 0,
            noise_rejected: b[18] != 0,
            alias_rejected: b[19] != 0,
            mlp_logit_q7: i16::from_le_bytes([b[20], b[21]]),
        }
    }
}

/// Validation-selected operating gate parameters for the INT8 `PhaseConf-MLP` hook.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhaseConfOperatingConfig {
    pub min_confidence_q8: u8,
    pub soft_attenuate: bool,
    pub max_flip_pct_q7: u8,
}

/// Bit-exact `#![no_std]` Q0.7 feature vector extracted from a 1D phase waveform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhaseConfFeatures {
    pub features_q7: [i8; 8],
    pub max_adj_diff: u16,
    pub sign_flips: u16,
    pub strong_edges: u16,
}

fn ratio_q7(num: u32, den: u32) -> u8 {
    if den == 0 {
        return if num > 0 { 127 } else { 0 };
    }
    if num >= den {
        return 127;
    }
    let mut q = 0u32;
    let mut rem = num;
    for b in (0..=6).rev() {
        let gap = den - rem;
        if rem >= gap {
            rem -= gap;
            q |= 1u32 << b;
        } else {
            rem <<= 1;
        }
    }
    q.min(127) as u8
}

/// Bit-exact `#![no_std]` mirror of the ARMv7 NEON 1D phase-confidence waveform
/// analyzer and Q0.7 feature extractor (`cpp/zaf_conf_neon_mlp.cpp`).
pub fn extract_phase_conf_features_q7(
    raw_contrast: u32,
    samples: &[u16],
    pairs: u32,
    lag: u32,
    noise_floor_per_px: u16,
    second_best_ratio_q7: u8,
    left_contrast_hint: u32,
) -> PhaseConfFeatures {
    let mut max_adj_diff = 0u16;
    let mut sign_flips = 0u16;
    let mut strong_edges = 0u16;

    let valid = pairs > 0
        && lag > 0
        && lag <= 0x7fff_ffff
        && pairs <= (0x7fff_ffff - lag)
        && (pairs as usize + lag as usize) <= samples.len();

    if valid {
        let p = pairs as usize;
        let l = lag as usize;
        for i in 0..p {
            let d = samples[i].abs_diff(samples[i + l]);
            if d > max_adj_diff {
                max_adj_diff = d;
            }
        }
        let db = if noise_floor_per_px > 2 {
            noise_floor_per_px >> 1
        } else {
            2
        };
        let stripe_thr = if max_adj_diff > 16 {
            max_adj_diff >> 2
        } else {
            8
        };
        let mut strong_acc = 0u64;
        let mut flips_acc = 0u64;
        let mut k = 0usize;
        if p >= 9 {
            while p - k >= 9 {
                for lane in 0..8 {
                    let i = k + lane;
                    let d0 = samples[i + l].abs_diff(samples[i]);
                    let d1 = samples[i + 1 + l].abs_diff(samples[i + 1]);
                    if d0 > stripe_thr {
                        strong_acc += 1;
                    }
                    if d0 > db && d1 > db {
                        let pos_to_neg =
                            samples[i + l] > samples[i] && samples[i + 1 + l] < samples[i + 1];
                        let neg_to_pos =
                            samples[i + l] < samples[i] && samples[i + 1 + l] > samples[i + 1];
                        if pos_to_neg || neg_to_pos {
                            flips_acc += 1;
                        }
                    }
                }
                k += 8;
            }
        }
        let mut prev_sign = 0i32;
        if k > 0 {
            let diff = i32::from(samples[k - 1 + l]) - i32::from(samples[k - 1]);
            if diff > i32::from(db) {
                prev_sign = 1;
            } else if -diff > i32::from(db) {
                prev_sign = -1;
            }
        }
        for i in k..p {
            let diff = i32::from(samples[i + l]) - i32::from(samples[i]);
            let adiff = diff.unsigned_abs() as u16;
            if adiff > stripe_thr {
                strong_acc += 1;
            }
            if adiff > db {
                let s = if diff > 0 { 1 } else { -1 };
                if prev_sign != 0 && s != prev_sign {
                    flips_acc += 1;
                }
                prev_sign = s;
            }
        }
        strong_edges = strong_acc.min(u64::from(u16::MAX)) as u16;
        sign_flips = flips_acc.min(u64::from(u16::MAX)) as u16;
        if strong_edges >= 6 && sign_flips < strong_edges - 1 {
            sign_flips = strong_edges - 1;
        }
    }

    let span = pairs.saturating_add(1);
    let span_den = span.saturating_add(1);
    let total_noise = u32::from(noise_floor_per_px).saturating_mul(span);
    let snr_q7: i32 = if raw_contrast > total_noise {
        i32::from(ratio_q7(raw_contrast - total_noise, raw_contrast))
    } else {
        -i32::from(ratio_q7(
            total_noise - raw_contrast,
            total_noise.saturating_add(1),
        ))
    };
    let crest_q7 = ratio_q7(u32::from(max_adj_diff) * 4, raw_contrast.saturating_add(1));
    let peak_ref = u32::from(noise_floor_per_px) * 4 + 16;
    let peak_snr_q7 = if u32::from(max_adj_diff) > peak_ref {
        ratio_q7(u32::from(max_adj_diff), u32::from(max_adj_diff) + peak_ref)
    } else {
        0
    };
    let flip_q7 = ratio_q7(u32::from(sign_flips) * 2, span_den);
    let asym_q7 = if left_contrast_hint > 0 {
        let hi = left_contrast_hint.max(raw_contrast);
        let lo = left_contrast_hint.min(raw_contrast);
        ratio_q7(hi - lo, hi)
    } else {
        0
    };
    let stripe_q7 = if sign_flips >= 4 && strong_edges >= 6 {
        ratio_q7(u32::from(strong_edges) * 3, span_den)
    } else {
        0
    };
    let sat = |v: i32| v.clamp(-127, 127) as i8;
    PhaseConfFeatures {
        features_q7: [
            sat(snr_q7),
            sat(i32::from(crest_q7)),
            sat(i32::from(peak_snr_q7)),
            sat(i32::from(flip_q7)),
            sat(i32::from(second_best_ratio_q7 & 0x7f)),
            sat(i32::from(asym_q7)),
            sat(i32::from(stripe_q7)),
            64,
        ],
        max_adj_diff,
        sign_flips,
        strong_edges,
    }
}
