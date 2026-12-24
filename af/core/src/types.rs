#[cfg(not(feature = "std"))]
use crate::math::FloatExt;
use alloc::vec::Vec;
use gr_fw::{CameraSpec, LensSpec};
use serde::{Deserialize, Serialize};

/// Nominal high-frequency CDAF Gaussian half-width (`σ_hi`) in micrometers at f/2.8.
pub const NOMINAL_CDAF_SIGMA_HI_UM: f64 = 38.0;
/// Nominal low-frequency CDAF Gaussian half-width (`σ_lo`) in micrometers at f/2.8 (DfD basin).
pub const NOMINAL_CDAF_SIGMA_LO_UM: f64 = 140.0;

/// Stepping-motor travel direction along the focus axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MotorDir {
    /// Positive pulse direction (toward near / larger image-plane extension `z'`).
    Near,
    /// Negative pulse direction (toward infinity / smaller image-plane extension `z'`).
    Far,
}

impl MotorDir {
    pub const fn sign(self) -> i32 {
        match self {
            Self::Near => 1,
            Self::Far => -1,
        }
    }
}

/// Terminal AF indicator status returned by an [`AfController`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AfStatus {
    /// Green-box confirmed focus lock.
    Locked,
    /// Honest amber Smart Snap fallback (never scored as a green-box false lock).
    SnapFallback,
    /// Red-box AF failure / timeout.
    Failed,
}

/// Four-tier live-view AF frame-rate ladder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AfFrameRateTier {
    /// 60 fps (`16.67 ms` period).
    High,
    /// 30 fps (`33.33 ms` period).
    Middle,
    /// 15 fps (`66.67 ms` period).
    Low,
    /// 7.5 fps (`133.33 ms` period).
    SuperLow,
}

impl AfFrameRateTier {
    pub fn from_ev(ev: f64) -> Self {
        if ev >= 4.0 {
            Self::High
        } else if ev >= 1.5 {
            Self::Middle
        } else if ev >= -0.25 {
            Self::Low
        } else {
            Self::SuperLow
        }
    }

    pub const fn frame_dt_ms(self) -> f64 {
        match self {
            Self::High => 1000.0 / 60.0,
            Self::Middle => 1000.0 / 30.0,
            Self::Low => 1000.0 / 15.0,
            Self::SuperLow => 1000.0 / 7.5,
        }
    }

    /// Representative row index into `gr_fw::CafTable` (`[High0, High1, Mid, Low, SL0, SL1]`).
    pub const fn caf_row(self) -> usize {
        match self {
            Self::High => 0,
            Self::Middle => 2,
            Self::Low => 3,
            Self::SuperLow => 4,
        }
    }
}

/// Software focus-range limiter preset (`SwFocusLimiter`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FocusLimiter {
    /// Full normal/macro stroke `[0, soft_max_pulse]`.
    Full,
    /// Street range `0.80 m .. ∞`.
    Street,
    /// Portrait range `0.50 m .. ∞`.
    Portrait,
    /// Zone range `1.50 m .. ∞`.
    Zone,
    /// Custom nearest allowed subject distance in meters (`near_m .. ∞`).
    CustomNearM(f64),
}

impl FocusLimiter {
    /// Returns `[min_um, max_um]` optical extension bounds. When `macro_mode` is active,
    /// automatically overrides to the full stroke.
    pub fn bounds_um(self, spec: &CameraSpec, macro_mode: bool) -> (f64, f64) {
        let full_max = spec.optics.normal_stroke_um();
        if macro_mode {
            return (0.0, full_max);
        }
        let near_m = match self {
            Self::Full => return (0.0, full_max),
            Self::Street => 0.80,
            Self::Portrait => 0.50,
            Self::Zone => 1.50,
            Self::CustomNearM(m) => m.max(spec.optics.mfd_normal_m),
        };
        (0.0, spec.optics.extension_um(near_m).clamp(0.0, full_max))
    }
}

/// Single-zone 1D PDAF measurement exposed to controllers (no ground-truth fields).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PdafZoneSample {
    pub zone_id: u8,
    /// Whether this zone falls inside the sensor's active masked-pixel PDAF rectangle.
    pub in_pdaf_region: bool,
    /// Signed estimated defocus `z_target - z_lens` in micrometers (positive = drive near).
    pub phase_defocus_um: f64,
    /// Normalized correlation confidence in `[0.0, 1.0]`.
    pub confidence: f64,
    /// Left-pupil 1D horizontal waveform contrast (normalized against noise floor).
    pub contrast_l: f64,
    /// Right-pupil 1D horizontal waveform contrast (normalized against noise floor).
    pub contrast_r: f64,
    /// Estimated 1-sigma defocus uncertainty in micrometers.
    pub sigma_um: f64,
    /// Peak-to-second-peak correlation uniqueness ratio (low on periodic brick/grille aliasing).
    pub pkr: f64,
    /// Ratio of horizontal-gradient (PDAF-visible) to total gradient energy (`0.0` on pure
    /// horizontal stripes, `~1.0` on vertical edges).
    pub hv_ratio: f64,
    /// Fraction of saturated/clipped pixels in this zone (high on night neon/point speculars).
    pub clipped_fraction: f64,
    /// Spatial ROI centrality weight in `(0.0, 1.0]`.
    pub roi_weight: f64,
}

/// Optional 2D directional and 3x3 subwindow CDAF `STAT` telemetry derived strictly from
/// noisy rendered/captured ROI pixels (no ground-truth depth, mask, or regime fields).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CdafDetail {
    /// Horizontal-gradient high-band focus value (same noise-normalized units as `fv_hi`).
    pub fv_hi_h: f64,
    /// Vertical-gradient high-band focus value (sensitive to horizontal stripes).
    pub fv_hi_v: f64,
    /// Horizontal-gradient low-band focus value.
    pub fv_lo_h: f64,
    /// Vertical-gradient low-band focus value.
    pub fv_lo_v: f64,
    /// Estimated additive noise floor for `fv_lo` from the ISO/PTC model.
    pub noise_floor_lo_est: f64,
    /// Estimated 1-sigma sampling uncertainty of whole-ROI `fv_hi`.
    pub noise_sd_hi_est: f64,
    /// Estimated 1-sigma sampling uncertainty of whole-ROI `fv_lo`.
    pub noise_sd_lo_est: f64,
    /// Row-major 3x3 subwindow high-band focus values (enables near-subject multi-tile CDAF).
    pub tile_fv_hi: [f64; 9],
    /// Row-major 3x3 subwindow low-band focus values.
    pub tile_fv_lo: [f64; 9],
    /// Row-major 3x3 subwindow estimated additive noise floor (from noisy tile luma + PTC).
    pub tile_noise_floor: [f64; 9],
    /// Row-major 3x3 subwindow fraction of ADC-saturated pixels (`>= 0.98`).
    pub tile_clipped_frac: [f64; 9],
    /// 99th-percentile noisy ROI luminance in `[0.0, 1.0]` ADC units.
    pub luma_p99: f64,
    /// Estimated per-pixel noise standard deviation in `[0.0, 1.0]` ADC units.
    pub noise_sigma_est: f64,
    /// Whole-ROI fraction of ADC-saturated pixels (`>= 0.98`).
    pub clipped_fraction: f64,
}

/// Dual-band SC2000A `STAT` CDAF contrast focus-value observation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CdafSample {
    /// High-frequency bandpass contrast integral (`H1`).
    pub fv_hi: f64,
    /// Low-frequency bandpass contrast integral (wider capture basin for DfD & shake fallback).
    pub fv_lo: f64,
    /// Mean ROI luminance (allows flicker/AE normalization).
    pub luma: f64,
    /// Estimated additive noise floor from ISO/gain model (not ground-truth scene signal).
    pub noise_floor_est: f64,
    /// Optional 2D directional & 3x3 subwindow pixel-derived CDAF statistics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<CdafDetail>,
}

/// Per-frame observable telemetry delivered to [`AfController`].
///
/// Deliberately excludes true optical plane position, true backlash, true subject/background
/// depth, and scenario labels so controllers cannot leak or game the oracle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AfObservation {
    pub timestamp_ms: f64,
    /// Open-loop commanded stepper motor pulse position (NOT true optical plane).
    pub commanded_pulse: i32,
    /// Most recent motor drive direction.
    pub motor_dir: MotorDir,
    /// Normalized AF ROI center `(nx, ny)` in `[0, 1]^2`.
    pub roi_norm: [f64; 2],
    /// Multi-zone PDAF samples (empty or `in_pdaf_region == false` outside PDAF coverage).
    pub pdaf_zones: Vec<PdafZoneSample>,
    /// Dual-band CDAF focus values for the active ROI.
    pub cdaf: CdafSample,
    pub ev: f64,
    pub iso: u32,
    pub exposure_us: u32,
    pub frame_dt_ms: f64,
    /// Number of frames co-added to produce this observation (`>= 1`).
    pub coadded_frames: u8,
    /// SR-gyro angular velocity `[yaw, pitch]` in rad/s integrated over the exposure window.
    pub gyro_rad_s: [f64; 2],
    pub aperture_f: f64,
}

impl AfObservation {
    /// Estimated rotational image-plane smear in pixels during `exposure_us`.
    pub fn gyro_smear_px(&self, px_per_rad: f64) -> f64 {
        let omega = self.gyro_rad_s[0].hypot(self.gyro_rad_s[1]);
        omega * (f64::from(self.exposure_us) * 1e-6) * px_per_rad
    }
}

/// Command emitted by an [`AfController`] in response to an [`AfObservation`].
///
/// Every pulse target and stepping rate is independently clamped by the camera plant
/// to `[lens.soft_min_pulse, lens.soft_max_pulse]` and `[1, lens.max_slew_pps]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AfCommand {
    /// Move motor to `target_pulse`, then capture 1 live-view frame.
    MoveTo {
        target_pulse: i32,
        max_pps: u16,
        flyby: bool,
    },
    /// Execute a two-leg move (`via_pulse` then `target_pulse`, e.g. 2-reversal canonical-flank
    /// seating) without an intermediate exposure, then capture 1 live-view frame.
    MoveVia {
        via_pulse: i32,
        target_pulse: i32,
        max_pps: u16,
    },
    /// Hold lens stationary and capture/co-add `frames` (clamped to `1..=8`) live-view frames.
    Capture { frames: u8 },
    /// Terminate the AF cycle immediately.
    Finish(AfStatus),
    /// Execute a final 1- or 2-leg move (with full ramp/reversal/settle latency) and terminate
    /// without waiting for an extra unused exposure.
    MoveAndFinish {
        via_pulse: Option<i32>,
        target_pulse: i32,
        max_pps: u16,
        status: AfStatus,
    },
}

/// Static per-shot configuration known to the camera controller before half-press.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ControllerContext {
    pub spec: CameraSpec,
    /// Calibrated nominal µm/pulse mapping (`spec.nominal_um_per_pulse()` by default).
    pub um_per_pulse: f64,
    pub aperture_f: f64,
    /// User-selected Snap Focus distance in meters (e.g. `2.0`).
    pub snap_distance_m: f64,
    /// User-selected Macro mode button (overrides `SwFocusLimiter` to full stroke).
    pub macro_mode: bool,
    /// Leaf-shutter release lag from AF finish to exposure midpoint in milliseconds.
    pub shutter_lag_ms: f64,
}

/// Computes a canonical `+1` (`Near`) flank approach: returns `Some(via_pulse)` when a
/// pullback is needed so the final leg always finishes moving `Near` with the deadband
/// fully taken up, canceling both `nominal_lash` and unknown drift `ε_B <= margin_pulses`.
pub fn plan_canonical_near_via(
    lens: &LensSpec,
    current_motor_pulse: i32,
    current_dir: MotorDir,
    target_pulse: i32,
    margin_pulses: i32,
) -> Option<i32> {
    let target = lens.clamp_pulse(target_pulse);
    let lash = i32::from(lens.backlash_pulses);
    let margin = margin_pulses.max(0);
    let needs_pullback = match current_dir {
        MotorDir::Near => target < current_motor_pulse,
        // From Far flank, optical plane can be as far near as `current + lash + margin`.
        MotorDir::Far => target < current_motor_pulse + lash + margin,
    };
    if needs_pullback {
        let via = lens.clamp_pulse(target - lash - margin);
        (via < target).then_some(via)
    } else {
        None
    }
}

/// Pluggable AF controller seam shared by Rust controllers and the Unicorn ARM32 RTOS harness.
pub trait AfController {
    fn name(&self) -> &str;

    /// Resets internal controller state for a new AF-S/AF-C trial.
    fn reset(&mut self, ctx: &ControllerContext);

    /// Optional pre-half-press live-view ring-buffer observation (`timestamp_ms < 0`).
    fn observe_preview(&mut self, _obs: &AfObservation) {}

    /// Consumes one observable frame and returns the next motor/capture/finish command.
    fn step(&mut self, obs: &AfObservation) -> AfCommand;
}
