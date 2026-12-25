//! Camera-agnostic `TetherTransport` trait, `DeviceCaps` Tier 0/1/2 capability
//! taxonomy, observation/telemetry envelopes, and typed error contracts.
//!
//! Contains zero camera-vendor firmware addresses, partition names, or shims.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Highest camera-in-the-loop control tier supported by a connected camera.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TetherTier {
    /// Tier 0: 100% stock host-side interface (PTP/MTP, HTTP/WS, gPhoto2, V4L2).
    /// Supports AF trigger, electronic live-view preview, and optional still
    /// RAW/EXIF pull, without on-camera RAM hot-swap or raw step/phase hooks.
    Tier0Stock,
    /// Tier 1: Zero-flash on-camera RAM agent (e.g. USB CDC-ACM / Wi-Fi / UNIX
    /// socket `af-hil-rpc` daemon) adding `< 50 ms` CRC32-verified quantized
    /// model and tune hot-swap, on-silicon timer/cycle benchmarking, and
    /// dead-man heartbeat watchdog auto-revert, with zero persistent flash writes.
    Tier1RamAgent,
    /// Tier 2: Full closed-loop live hook adding hardware-fenced exact actuator
    /// step positioning, live raw phase-strip + live-view + AF trace streaming,
    /// and per-trial `Stock`-vs-`Candidate` A/B controller switching.
    Tier2LiveLoop,
}

impl TetherTier {
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Tier0Stock => 0,
            Self::Tier1RamAgent => 1,
            Self::Tier2LiveLoop => 2,
        }
    }

    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Tier0Stock),
            1 => Some(Self::Tier1RamAgent),
            2 => Some(Self::Tier2LiveLoop),
            _ => None,
        }
    }

    pub const fn slug(self) -> &'static str {
        match self {
            Self::Tier0Stock => "tier0_stock",
            Self::Tier1RamAgent => "tier1_ram_agent",
            Self::Tier2LiveLoop => "tier2_live_loop",
        }
    }
}

/// Physical tether link connecting host and camera.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinkKind {
    UsbPtp,
    UsbCdcAcm,
    WifiStream,
    UnixSocket,
    V4l2Libcamera,
    StdioPipe,
    Sim,
}

impl LinkKind {
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::UsbPtp => 0,
            Self::UsbCdcAcm => 1,
            Self::WifiStream => 2,
            Self::UnixSocket => 3,
            Self::V4l2Libcamera => 4,
            Self::StdioPipe => 5,
            Self::Sim => 6,
        }
    }

    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::UsbPtp),
            1 => Some(Self::UsbCdcAcm),
            2 => Some(Self::WifiStream),
            3 => Some(Self::UnixSocket),
            4 => Some(Self::V4l2Libcamera),
            5 => Some(Self::StdioPipe),
            6 => Some(Self::Sim),
            _ => None,
        }
    }
}

/// On-sensor phase-detection architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhaseSensorKind {
    /// Pure contrast-detect / depth-from-defocus (no on-sensor phase pixels).
    None,
    /// Sparse half-shielded 1D left/right phase-detect pixel rows.
    MaskedPixel1D,
    /// 100%-fill split-photodiode Dual-Pixel phase detection.
    DualPixel,
    /// 2x2 microlens Quad-PD horizontal + vertical phase detection.
    QuadPd,
}

impl PhaseSensorKind {
    pub const fn has_phase(self) -> bool {
        !matches!(self, Self::None)
    }

    pub const fn as_u8(self) -> u8 {
        match self {
            Self::None => 0,
            Self::MaskedPixel1D => 1,
            Self::DualPixel => 2,
            Self::QuadPd => 3,
        }
    }

    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::None),
            1 => Some(Self::MaskedPixel1D),
            2 => Some(Self::DualPixel),
            3 => Some(Self::QuadPd),
            _ => None,
        }
    }
}

/// Focus-group actuator family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActuatorKind {
    /// Leadscrew stepping motor (noticeable directional backlash, 0-W released).
    Stepper,
    /// Voice-coil motor (near-zero backlash, fast continuous settling).
    Vcm,
    /// Direct-drive linear motor (sub-step magnetic encoder, minimal hysteresis).
    Linear,
    /// Ultrasonic / piezoelectric actuator.
    Piezo,
}

impl ActuatorKind {
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Stepper => 0,
            Self::Vcm => 1,
            Self::Linear => 2,
            Self::Piezo => 3,
        }
    }

    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Stepper),
            1 => Some(Self::Vcm),
            2 => Some(Self::Linear),
            3 => Some(Self::Piezo),
            _ => None,
        }
    }
}

/// Image-sensor color filter array mosaic (affects Nyquist MTF50 and raw packing).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorFilterKind {
    Bayer2x2,
    XTrans6x6,
    Monochrome,
}

impl ColorFilterKind {
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Bayer2x2 => 0,
            Self::XTrans6x6 => 1,
            Self::Monochrome => 2,
        }
    }

    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Bayer2x2),
            1 => Some(Self::XTrans6x6),
            2 => Some(Self::Monochrome),
            _ => None,
        }
    }
}

/// Active on-camera closed-loop AF controller slot for paired A/B evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControllerSlot {
    Stock,
    Candidate,
}

impl ControllerSlot {
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Stock => 0,
            Self::Candidate => 1,
        }
    }

    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Stock),
            1 => Some(Self::Candidate),
            _ => None,
        }
    }
}

/// Target slot for a Tier-1 atomic CRC32-verified RAM hot-swap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HotSwapSlot {
    /// Quantized neural model container (e.g. packed INT4/INT8/Q8.8 weights).
    Model,
    /// Closed-loop controller parameter bundle (`TuneVector` JSON or binary).
    Tune,
}

impl HotSwapSlot {
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Model => 0,
            Self::Tune => 1,
        }
    }

    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Model),
            1 => Some(Self::Tune),
            _ => None,
        }
    }
}

/// Descriptor for the currently mounted (or fixed) lens.
///
/// On interchangeable-lens bodies (e.g. X-mount, E-mount, RF-mount), actuator
/// bounds, max velocity, optical step scale, and calibration validity are all
/// scoped to `lens_id`; swapping lenses mid-session updates safety bounds and
/// invalidates any prior [`crate::sysid::BodyCalibration`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttachedLensInfo {
    pub lens_id: String,
    pub focal_length_mm: f64,
    pub min_f_number: f64,
    pub max_f_number: f64,
    pub um_per_step: f64,
    pub actuator: ActuatorKind,
    pub pos_min_steps: i32,
    pub pos_max_steps: i32,
    pub max_velocity_sps: u32,
    pub cold_max_velocity_sps: u32,
    pub nominal_backlash_steps: f64,
    pub has_ois: bool,
}

/// Fine-grained capability flags reported alongside [`TetherTier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityFlags {
    /// Tier 0: Trigger autofocus lock at normalized `(roi_x, roi_y)` (0 shutter wear).
    pub af_trigger: bool,
    /// Tier 0: Read electronic live-view sharpness / luma frame (0 shutter wear).
    pub live_view_stream: bool,
    /// Tier 0: Trigger mechanical/still RAW capture + EXIF/MakerNote metadata.
    pub raw_still_capture: bool,
    /// Tier 1: Zero-flash CRC32 RAM hot-swap of quantized AF models & tunes.
    pub ram_hot_swap: bool,
    /// Tier 1: On-silicon hardware timer / cycle-counter inference benchmark.
    pub on_silicon_bench: bool,
    /// Tier 1/2: Device-side dead-man heartbeat watchdog auto-revert to stock.
    pub hardware_watchdog: bool,
    /// Tier 2: Exact signed-step focus positioning within `[pos_min, pos_max]`.
    pub exact_step_control: bool,
    /// Tier 2: Live raw `u16` split-pupil phase-strip streaming.
    pub raw_phase_stream: bool,
    /// Tier 2: Live compact binary AF controller trace export.
    pub af_trace_stream: bool,
    /// Tier 2: Per-trial `Stock` vs `Candidate` closed-loop controller gate.
    pub ab_controller_switch: bool,
    /// Body provides 3-axis / pitch-yaw IMU gyro samples.
    pub has_imu: bool,
    /// Body provides in-body image stabilization (IBIS).
    pub has_ibis: bool,
    /// Body accepts interchangeable lenses (`lens.lens_id` may change).
    pub interchangeable_lens: bool,
}

impl CapabilityFlags {
    /// Computes the highest fully satisfied [`TetherTier`] from capability bits.
    pub const fn effective_tier(self) -> TetherTier {
        if self.exact_step_control && self.live_view_stream && self.ab_controller_switch {
            TetherTier::Tier2LiveLoop
        } else if self.ram_hot_swap && self.on_silicon_bench {
            TetherTier::Tier1RamAgent
        } else {
            TetherTier::Tier0Stock
        }
    }
}

/// Complete capability and geometry descriptor returned by `probe()`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceCaps {
    pub camera_id: String,
    pub body_serial: String,
    pub firmware_version: String,
    pub tier: TetherTier,
    pub link: LinkKind,
    pub phase_kind: PhaseSensorKind,
    pub cfa_kind: ColorFilterKind,
    pub pixel_pitch_um: f64,
    pub coc_crit_um: f64,
    pub active_width_px: u32,
    pub active_height_px: u32,
    pub lv_width_px: u32,
    pub lv_height_px: u32,
    pub phase_rows: u16,
    pub phase_pairs_per_row: u16,
    pub phase_adc_clip: u16,
    /// Nominal hardware phase slope `d(disparity_px) / d(step)` at open aperture.
    /// Zero when `phase_kind == PhaseSensorKind::None`.
    pub nominal_phase_slope_px_per_step: f64,
    pub nominal_read_noise_e: f64,
    pub bench_timer_hz: u64,
    pub max_hotswap_bytes: u32,
    pub flags: CapabilityFlags,
    pub lens: AttachedLensInfo,
}

/// Real-time safety and telemetry health snapshot from a tethered device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceHealth {
    /// Monotonic device timestamp in milliseconds.
    pub device_ts_ms: u64,
    /// Sensor / actuator temperature in `0.1 °C` (e.g. `250 = 25.0 °C`, `50 = 5.0 °C`).
    pub temp_deci_c: i16,
    /// Remaining battery state-of-charge (`0..=100 %`).
    pub battery_soc_pct: u8,
    /// Current actuator position in signed steps.
    pub position_steps: i32,
    /// Cumulative actuator coil-energized duration (`ms`) reported by device.
    pub cumulative_coil_ms: u64,
    /// Cumulative mechanical shutter actuations during this session.
    pub shutter_actuations: u32,
    /// Persistent flash/NAND/eMMC write count during this session (MUST stay `0`).
    pub flash_write_count: u32,
    /// Active controller slot (`Stock` or `Candidate`).
    pub active_slot: ControllerSlot,
    /// Device-side watchdog revert counter.
    pub watchdog_reverts: u32,
    /// Currently loaded model generation (`0` = stock).
    pub model_generation: u32,
    /// Currently loaded tune generation (`0` = stock).
    pub tune_generation: u32,
    /// Currently attached lens identifier (must stay stable unless re-limited).
    pub attached_lens_id: String,
    /// Whether in-body stabilization is currently engaged.
    pub ibis_active: bool,
}

/// Actuator step command receipt.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StepReceipt {
    pub start_pos_steps: i32,
    pub final_pos_steps: i32,
    pub applied_velocity_sps: u32,
    /// Signed direction of travel (`+1` near, `-1` far, `0` no-op).
    pub direction: i8,
    /// Active coil drive + settle duration (`ms`).
    pub drive_ms: f64,
    /// Estimated actuator energy consumed (`mJ`).
    pub energy_mj: f64,
    /// Whether a direction reversal occurred relative to prior move.
    pub reversed: bool,
    pub device_ts_ms: u64,
}

/// Raw split-pupil `u16` phase-detection strip observation (Tier 2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhaseStripObs {
    pub ring_slot: u8,
    pub valid_ring_slots: u8,
    pub row_index: u16,
    pub pairs_per_row: u16,
    pub adc_clip: u16,
    /// Raw left-pupil `u16` samples (`len == pairs_per_row`).
    pub left_u16: Vec<u16>,
    /// Raw right-pupil `u16` samples (`len == pairs_per_row`).
    pub right_u16: Vec<u16>,
    /// Fraction of phase pixels at or above `adc_clip` (`0.0..=1.0`).
    pub saturated_frac: f64,
    /// Sub-pixel L/R phase disparity (`px`, positive when focused far of target).
    pub disparity_px: f64,
    /// Phase correlation confidence (`0.0..=1.0`).
    pub confidence: f64,
}

/// Electronic live-view observation (0 mechanical shutter wear).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveViewObs {
    pub frame_id: u64,
    pub device_ts_ms: u64,
    pub width_px: u32,
    pub height_px: u32,
    /// Normalized through-focus MTF50 in cycles/pixel (`0.0..=0.5`).
    pub mtf50_cpp: f64,
    /// Normalized Sobel/Tenengrad focus value (non-negative).
    pub tenengrad: f64,
    /// Local ROI Michelson/RMS contrast (`0.0..=1.0`).
    pub contrast: f64,
    /// Mean ROI linear signal level (normalized `0.0..=1.0`).
    pub mean_luma: f64,
    /// Spatial/temporal ROI read+shot noise standard deviation (`ADU`).
    pub noise_sigma_adu: f64,
    pub saturated_frac: f64,
    pub exposure_us: u32,
    pub gain_iso: u32,
    pub f_number: f64,
    pub ev: f64,
    /// Instantaneous IMU angular rate magnitude (`rad/s`), if `has_imu`.
    pub imu_gyro_rad_s: Option<f64>,
    /// Optional compact downsampled ROI luma patch (`u8`, e.g. `16x16`).
    pub luma_patch: Vec<u8>,
}

/// Compact camera-specific AF trace payload with verified IEEE CRC-32.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AfTraceBlob {
    pub schema: String,
    pub seq: u32,
    pub crc32: u32,
    pub payload: Vec<u8>,
}

/// Synchronized live sensor + telemetry snapshot (0 mechanical shutter wear).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveSnapshot {
    pub commanded_pos_steps: i32,
    pub live_view: LiveViewObs,
    /// Populated on Tier-2 phase-capable cameras; `None` on CDAF-only or Tier 0/1.
    pub phase: Option<PhaseStripObs>,
    /// Optional binary AF trace record (e.g. 288-byte controller trace on Tier 2).
    pub trace: Option<AfTraceBlob>,
}

/// Optional mechanical/electronic still RAW + EXIF/MakerNote anchor capture.
/// Always gated by `SafetyLimits::max_shutter_actuations` (defaults to `0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawStillAnchor {
    pub capture_id: u64,
    pub position_steps: i32,
    pub raw_mtf50_cpp: f64,
    pub f_number: f64,
    pub exposure_us: u32,
    pub gain_iso: u32,
    pub cfa_kind: ColorFilterKind,
    pub is_native_raw: bool,
    pub shutter_actuated: bool,
    pub exif_af_tags: Vec<(u16, u32)>,
    pub raw_sha256: String,
}

/// CRC32-authenticated Tier-1 RAM hot-swap payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HotSwapPayload {
    pub slot: HotSwapSlot,
    pub schema_tag: String,
    pub crc32: u32,
    pub data: Vec<u8>,
}

impl HotSwapPayload {
    /// Builds a payload and computes its canonical IEEE 802.3 CRC-32.
    pub fn new(slot: HotSwapSlot, schema_tag: impl Into<String>, data: Vec<u8>) -> Self {
        let crc32 = crc32fast::hash(&data);
        Self {
            slot,
            schema_tag: schema_tag.into(),
            crc32,
            data,
        }
    }

    /// Verifies that `self.crc32` matches `crc32fast::hash(&self.data)`.
    pub fn verify_crc(&self) -> bool {
        crc32fast::hash(&self.data) == self.crc32
    }
}

/// Device receipt for an atomic zero-flash RAM hot-swap.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HotSwapReceipt {
    pub slot: HotSwapSlot,
    pub generation: u32,
    pub verified_crc32: u32,
    pub byte_len: u32,
    /// End-to-end device RAM staging + atomic swap latency (`µs`; gate `< 50,000`).
    pub swap_latency_us: u32,
    /// Must always equal `0` (verified by `GuardedTransport`).
    pub flash_writes: u32,
}

/// Tier-1 on-silicon model inference benchmark request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchRequest {
    pub warmup_iters: u16,
    pub measure_iters: u16,
    pub input_seed: u64,
}

/// Tier-1 on-silicon model inference benchmark receipt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchReceipt {
    pub backend: String,
    pub model_generation: u32,
    pub timer_hz: u64,
    pub iterations: u16,
    pub median_ticks: u64,
    pub p99_ticks: u64,
    pub median_us: f64,
    pub p99_us: f64,
    /// Deterministic IEEE CRC-32 of final output tensor for bit-exact parity.
    pub output_crc32: u32,
}

/// Camera-agnostic closed-loop AF tune vector hot-swapped during calibration
/// and interleaved Stock-vs-Candidate trust-region Pareto hill-climbing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TuneVector {
    /// Multiplicative correction applied to nominal phase-to-step gain (`1.0` = nominal).
    pub phase_gain_corr: f64,
    /// Additive phase-to-image zero-point correction in actuator steps (`0.0` = nominal).
    pub zero_point_steps: f64,
    /// Directional backlash compensation in actuator steps (`>= 0.0`).
    pub backlash_steps: f64,
    /// Spherical-aberration focus-shift compensation (`steps / aperture stop`).
    pub focus_shift_steps_per_stop: f64,
    /// Estimated read-noise multiplier (`1.0` = nominal; regulates stacking/gate).
    pub noise_scale: f64,
    /// Closed-loop proportional damping factor (`0.35..=1.25`).
    pub damping: f64,
    /// Fraction of camera `max_velocity_sps` used during slew (`0.25..=1.0`).
    pub slew_fraction: f64,
    /// Fine contrast/verification bracket step size in actuator steps (`>= 0.35`).
    pub fine_step_steps: f64,
    /// Phase confidence threshold below which controller blends/falls back to CDAF (`0.05..=0.95`).
    pub conf_threshold: f64,
}

impl TuneVector {
    /// Returns the uncalibrated nominal tune for a camera with `nominal_backlash_steps`
    /// and `default_fine_step_steps`.
    pub fn nominal(nominal_backlash_steps: f64, default_fine_step_steps: f64) -> Self {
        Self {
            phase_gain_corr: 1.0,
            zero_point_steps: 0.0,
            backlash_steps: nominal_backlash_steps.max(0.0),
            focus_shift_steps_per_stop: 0.0,
            noise_scale: 1.0,
            damping: 0.92,
            slew_fraction: 0.95,
            fine_step_steps: default_fine_step_steps.clamp(0.5, 24.0),
            conf_threshold: 0.25,
        }
    }

    /// Clamps every parameter to physically safe, bounded trust-region limits.
    pub fn clamped(self, max_backlash_steps: f64, max_step_span: f64) -> Self {
        let fine_hi = (max_step_span * 0.08).clamp(2.0, 28.0);
        Self {
            phase_gain_corr: self.phase_gain_corr.clamp(0.55, 1.65),
            zero_point_steps: self.zero_point_steps.clamp(-16.0, 16.0),
            backlash_steps: self.backlash_steps.clamp(0.0, max_backlash_steps.max(0.0)),
            focus_shift_steps_per_stop: self.focus_shift_steps_per_stop.clamp(-8.0, 8.0),
            noise_scale: self.noise_scale.clamp(0.4, 3.5),
            damping: self.damping.clamp(0.40, 1.20),
            slew_fraction: self.slew_fraction.clamp(0.30, 1.00),
            fine_step_steps: self.fine_step_steps.clamp(0.50, fine_hi),
            conf_threshold: self.conf_threshold.clamp(0.05, 0.92),
        }
    }

    /// Validates that all fields are finite and within physical bounds.
    pub fn validate(&self) -> Result<(), TetherError> {
        let vals = [
            self.phase_gain_corr,
            self.zero_point_steps,
            self.backlash_steps,
            self.focus_shift_steps_per_stop,
            self.noise_scale,
            self.damping,
            self.slew_fraction,
            self.fine_step_steps,
            self.conf_threshold,
        ];
        if vals.iter().any(|v| !v.is_finite()) {
            return Err(TetherError::InvalidArgument(
                "tune vector contains non-finite value".to_string(),
            ));
        }
        if !(0.40..=2.00).contains(&self.phase_gain_corr)
            || !(-256.0..=256.0).contains(&self.zero_point_steps)
            || !(0.0..=256.0).contains(&self.backlash_steps)
            || !(-128.0..=128.0).contains(&self.focus_shift_steps_per_stop)
            || !(0.20..=5.00).contains(&self.noise_scale)
            || !(0.25..=1.35).contains(&self.damping)
            || !(0.10..=1.00).contains(&self.slew_fraction)
            || !(0.25..=64.0).contains(&self.fine_step_steps)
            || !(0.01..=0.99).contains(&self.conf_threshold)
        {
            return Err(TetherError::InvalidArgument(
                "tune vector parameter outside safe bounds".to_string(),
            ));
        }
        Ok(())
    }

    /// Encodes as a CRC32-framed [`HotSwapPayload`] for `HotSwapSlot::Tune`.
    pub fn to_hotswap_payload(&self) -> Result<HotSwapPayload, TetherError> {
        self.validate()?;
        let bytes = serde_json::to_vec(self)
            .map_err(|e| TetherError::Protocol(format!("tune encode failed: {e}")))?;
        Ok(HotSwapPayload::new(
            HotSwapSlot::Tune,
            "af_hil_tune_v1",
            bytes,
        ))
    }

    /// Decodes and validates a [`TuneVector`] from JSON bytes.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, TetherError> {
        let tune: Self = serde_json::from_slice(bytes)
            .map_err(|e| TetherError::Protocol(format!("tune decode failed: {e}")))?;
        tune.validate()?;
        Ok(tune)
    }
}

/// Request to execute a single closed-loop AF lock trial (`0` shutter wear by default).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TrialRequest {
    pub scene_index: u32,
    pub initial_pos_steps: i32,
    pub roi_x_norm: f64,
    pub roi_y_norm: f64,
    pub f_number: f64,
    /// When `false` (default), measures lock sharpness from electronic live view
    /// (`0` mechanical shutter wear). When `true`, consumes 1 shutter actuation.
    pub capture_raw_still: bool,
    pub trial_seed: u64,
}

/// Observable closed-loop outcome of an AF trial (zero hidden oracle fields).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrialOutcome {
    pub slot: ControllerSlot,
    pub scene_index: u32,
    pub initial_pos_steps: i32,
    pub final_pos_steps: i32,
    pub converged: bool,
    pub lock_latency_ms: f64,
    /// Post-lock electronic LV (or RAW) MTF50 (`cycles/pixel`).
    pub lock_mtf50_cpp: f64,
    /// Peak achievable scene MTF50 measured via pre-cached stationary focus bracket
    /// (`cycles/pixel`), or `lock_mtf50_cpp` when unbracketed. Normalized sharpness
    /// ratio `lock_mtf50_cpp / peak_mtf50_cpp` measures real lock quality without
    /// any external rig or hidden plant state.
    pub reference_peak_mtf50_cpp: f64,
    pub move_count: u16,
    pub reversal_count: u16,
    pub active_coil_ms: f64,
    pub energy_mj: f64,
    pub f_number: f64,
    pub ev: f64,
    pub shutter_used: bool,
    pub trace_crc32: Option<u32>,
}

impl TrialOutcome {
    /// Observable normalized MTF50 retention (`0.0..=1.0`, `1.0` = exact peak focus).
    pub fn mtf50_retention(&self) -> f64 {
        if self.reference_peak_mtf50_cpp <= 1e-9 {
            0.0
        } else {
            (self.lock_mtf50_cpp / self.reference_peak_mtf50_cpp).clamp(0.0, 1.0)
        }
    }

    /// Observable catastrophic false-lock indicator (missed focus with `< 52%` peak MTF50).
    pub fn is_false_lock(&self) -> bool {
        !self.converged || self.mtf50_retention() < 0.52
    }
}

/// Errors produced by `TetherTransport`, `GuardedTransport`, and `af-hil-rpc`.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum TetherError {
    #[error("operation `{op}` requires `{required:?}`, device reports `{actual:?}`")]
    UnsupportedCapability {
        op: &'static str,
        required: TetherTier,
        actual: TetherTier,
    },
    #[error("safety violation ({kind:?}): {detail}")]
    SafetyViolation {
        kind: SafetyViolationKind,
        detail: String,
    },
    #[error("CRC-32 mismatch: expected 0x{expected:08x}, got 0x{actual:08x}")]
    CrcMismatch { expected: u32, actual: u32 },
    #[error("heartbeat watchdog expired after {elapsed_ms} ms (limit {limit_ms} ms)")]
    HeartbeatExpired { elapsed_ms: u64, limit_ms: u64 },
    #[error(
        "attached lens changed from `{expected}` to `{actual}`; cached calibration invalidated"
    )]
    LensChanged { expected: String, actual: String },
    #[error("scene motion rejected bracket: {reason}")]
    SceneMotionRejected { reason: String },
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("protocol error: {0}")]
    Protocol(String),
    #[error("transport I/O error: {0}")]
    Io(String),
    #[error("device rejected command (code {code}): {message}")]
    DeviceRejected { code: u16, message: String },
    #[error("transport disconnected: {0}")]
    Disconnected(String),
}

/// Structured category of a safety interlock violation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SafetyViolationKind {
    SoftStopOutOfRange,
    StepDeltaExceeded,
    VelocityOutOfRange,
    ColdVelocityExceeded,
    CoilDutyExceeded,
    CooldownNotElapsed,
    ShutterBudgetExceeded,
    BatteryTooLow,
    ThermalAbort,
    FlashWriteForbidden,
    HotSwapTooLarge,
    HotSwapLatencyExceeded,
    BadPayloadCrc,
    HeartbeatTimeout,
    LensMismatch,
    ConfigInvalid,
}

/// Unified camera-agnostic tether transport trait spanning Tiers 0, 1, and 2.
///
/// Callers in `bracket`, `sysid`, and `hillclimb` never take a bare
/// `TetherTransport`; they require [`crate::safety::GuardedTransport<T>`] so
/// actuator, coil-duty, shutter, battery, thermal, zero-flash, CRC32, lens, and
/// heartbeat-watchdog interlocks cannot be bypassed.
pub trait TetherTransport {
    /// Queries immutable/session capability flags and currently attached lens.
    fn probe(&mut self) -> Result<DeviceCaps, TetherError>;

    /// Queries real-time thermal, battery, position, coil, shutter, and flash counters.
    fn health(&mut self) -> Result<DeviceHealth, TetherError>;

    /// Refreshes the dead-man heartbeat lease (`ttl_ms`) and returns fresh health.
    fn heartbeat(&mut self, ttl_ms: u32) -> Result<DeviceHealth, TetherError>;

    /// Moves actuator to absolute `target_steps` at up to `max_velocity_sps` (Tier 2).
    fn step_to(
        &mut self,
        target_steps: i32,
        max_velocity_sps: u32,
    ) -> Result<StepReceipt, TetherError>;

    /// Sets optical aperture (`f_number`) for subsequent live-view / bracket reads.
    fn set_aperture(&mut self, f_number: f64) -> Result<f64, TetherError>;

    /// Captures a 0-shutter-wear live snapshot (LV + optional raw phase strip + trace).
    fn capture_snapshot(&mut self) -> Result<LiveSnapshot, TetherError>;

    /// Captures an optional still RAW + EXIF/MakerNote anchor (Tier 0/1/2; shutter-gated).
    fn capture_raw_still(&mut self) -> Result<RawStillAnchor, TetherError>;

    /// Atomically hot-swaps a CRC32-verified model or tune into device RAM (Tier 1/2).
    fn hot_swap(&mut self, payload: &HotSwapPayload) -> Result<HotSwapReceipt, TetherError>;

    /// Benchmarks the active model using the on-silicon hardware timer (Tier 1/2).
    fn bench_model(&mut self, req: &BenchRequest) -> Result<BenchReceipt, TetherError>;

    /// Selects the active controller slot (`Stock` vs `Candidate`, Tier 2).
    fn set_controller_slot(&mut self, slot: ControllerSlot) -> Result<ControllerSlot, TetherError>;

    /// Executes one closed-loop AF lock trial on the currently active controller slot.
    fn run_af_trial(&mut self, req: &TrialRequest) -> Result<TrialOutcome, TetherError>;

    /// Immediately stops actuator motion, unloads candidate overrides, and restores
    /// stock controller state with zero persistent flash writes.
    fn revert_to_stock(&mut self) -> Result<DeviceHealth, TetherError>;

    /// Polls any device/daemon wall-clock dead-man heartbeat watchdog while an RPC
    /// transport is idle between frames. Returns `true` if a stale lease triggered an
    /// automatic revert to `Stock`.
    fn poll_watchdog(&mut self) -> bool {
        false
    }
}
