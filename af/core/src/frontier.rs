//! Pure-integer fixed-point `#![no_std]` frontier AF controller ([`FrontierController`]) and
//! camera-agnostic [`crate::CameraProfile`] kinematic adapter ([`ProfileFrontierController`]).
//!
//! [`FrontierController`] compiles to a `<= 12,464 B` split read-only Thumb-2 executable footprint
//! (`<= 7,680 B` primary + `<= 4,784 B` secondary across all 6 `embedded-abi` C-ABI exports, zero
//! `static mut`, zero FP/NEON, zero heap, zero `__aeabi_*` calls, `380 B` RW DRAM state) operating
//! on the [`crate::profiles::ricoh_gr4`] fixed-point step/defocus grid. [`ProfileFrontierController`]
//! wraps [`FrontierController`] with an exact optical-stroke, `µm/step`, backlash-flank, velocity,
//! sensor-capability, and `LowPower` coordinate chart for any validated [`crate::CameraProfile`]
//! (with bit-exact identity pass-through on [`crate::profiles::RICOH_GR4`]).
//!
//! Strictly ablation-gated 6-rung ladder (`F1 -> F2 -> F3 -> F4 -> F5`, plus separately power-
//! accounted opt-in `F6`):
//! - **`F1` (`F1BayesSprt`)**: 1D discretized Bayesian log-posterior (`Q9.6` nats) over the full
//!   49-tap `ZafCorrelation` curve + `3×3` bimodal foreground clustering + clipped-specular &
//!   periodic-aliasing CDAF sharpness-gain veto + online 2-point Bayesian MAP phase-slope self-
//!   calibration (cancels `±12%` unit phase gain) + aperture-aware SPRT stopping + directional
//!   backlash seating (unheld coil pulse command).
//! - **`F2` (`F2InfoStack`)**: Fisher-info-per-ms EV/contrast-adaptive mode scheduler across
//!   `SM=23/21/9(+SVR)` + gyro-gated progressive `1..=8`-slot split-pupil phase-strip raw-strip stacking
//!   (non-stalling `min(target, valid_count)`) + direct `AF->still` handoff.
//! - **`F3` (`F3FlybyCdaf`)**: EV-adaptive `400/200/100/60/30/15 Hz` continuous fly-by CDAF sweep
//!   with 3-point exact `1/FV` Lorentzian sub-sample peak fit, wing-noise SPRT gate, and
//!   slew-blur-inflated PDAF likelihood variance.
//! - **`F4` (`F4KalmanFlyby`)**: Innovation-gated alpha-beta Kalman axial velocity lead (to lock /
//!   S2 shutter open) + same-direction `SM=23` (`200 Hz`) mid-slew fly-by PDAF self-calibration
//!   with stop-before-retarget on reversal (`H8`).
//! - **`F5` (`F5VisionPrior`)**: `0.0-ms` async Core 3 `PersonHead-Nano` (seqlock,
//!   `H11`) subject-tile weighting & weak pinhole apparent-scale prior.
//! - **`F6` (`F6PreS1Mode0`)**: Separately power-accounted opt-in gyro-gated active-only unheld-coil
//!   pre-S1 tracking (`H6`, `<= 2.5%` rolling coil duty cap, `<= 1 Hz`, `>= 4p` deadband).
//!
//! Strict anti-cheat invariant: reads exclusively noisy ISP phase/contrast/gyro/seqlock fields.

#[cfg(all(feature = "alloc", not(feature = "std")))]
use crate::math::FloatExt;
use crate::readout::{
    FrameAfCommand, PhaseRawStrips, PreTriggerMotorCmd, SensorModeRequest, SensorReadoutMode,
    PHASE_CORR_TAPS, PHASE_RAW_MAX_W, PRE_TRIGGER_DEADBAND_STEPS, PRE_TRIGGER_DUTY_WINDOW_MS,
    PRE_TRIGGER_MAX_DUTY, PRE_TRIGGER_MIN_PERIOD_MS,
};
#[cfg(feature = "alloc")]
use crate::readout::{FrameControllerContext, PHASE_WAVE_RING_SLOTS};
use crate::types::{AfStatus, SubjectHint};
#[cfg(feature = "alloc")]
use crate::types::{MotorDir, SubjectKind};
use serde::{Deserialize, Serialize};

/// Number of pulse bins in the 1D Bayesian log-posterior (`[inf, inf + 420p]` @ `12p`, `Q9.6`).
pub const FRONTIER_POST_BINS: usize = 36;
const POST_STEP_P: i32 = 12;
const MAX_SWEEP_SAMPLES: usize = 32;
const NOM_LASH_P: i32 = crate::profiles::ricoh_gr4::NOMINAL_BACKLASH_STEPS as i32;
const SEAT_P: i32 = NOM_LASH_P + 5;
const PRE_S1_DUTY_WIN_Q2: i32 = (PRE_TRIGGER_DUTY_WINDOW_MS * 4.0) as i32;
const PRE_S1_MAX_DUTY_Q2: i32 = ((PRE_TRIGGER_MAX_DUTY * PRE_TRIGGER_DUTY_WINDOW_MS) * 4.0) as i32;
const PRE_S1_PERIOD_Q2: i32 = (PRE_TRIGGER_MIN_PERIOD_MS * 4.0) as i32;
/// Minimum continuous stationary `SM=9` 60p slots before firing an `F6` pre-S1 move
/// (`6 * 16.675 ms = 100.05 ms >= PRE_TRIGGER_MIN_STABLE_MS = 100.0 ms`; `SVR+1` slots per read).
const PRE_S1_STABLE_SLOTS: u8 = 6;
const SETTLE_RAMP_Q2: i32 = ((10.0 + crate::profiles::ricoh_gr4::SETTLE_MS) * 4.0) as i32;
const CAVE_NO_VIA: i16 = i16::MIN;
#[cfg(feature = "alloc")]
const CDAF_FV_SCALE: f64 = 1.0e9;

// =============================================================================
// Zero-FPU, zero-panic, zero-libcall Thumb-2 fixed-point primitives
// =============================================================================

#[inline(never)]
fn iclamp(x: i32, lo: i32, hi: i32) -> i32 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[inline(always)]
fn imax(a: i32, b: i32) -> i32 {
    if a > b {
        a
    } else {
        b
    }
}

#[inline(always)]
fn imin(a: i32, b: i32) -> i32 {
    if a < b {
        a
    } else {
        b
    }
}

/// Hardware Cortex-A7 signed divide with positive denominator `max(den, 1)` (zero panic).
#[inline(never)]
fn sdiv_pos(num: i32, den: i32) -> i32 {
    let d = if den > 1 { den as u32 } else { 1 };
    let q = (num.unsigned_abs() / d) as i32;
    if num < 0 {
        -q
    } else {
        q
    }
}

/// Hardware Cortex-A7 signed divide with arbitrary non-zero denominator (zero panic).
#[inline(never)]
fn sdiv_nz(num: i32, den: i32) -> i32 {
    let q = sdiv_pos(num, den.saturating_abs());
    if den < 0 {
        -q
    } else {
        q
    }
}

/// Exact CLZ-seeded integer `floor(sqrt(x))` for `u32` (34 B Thumb-2, zero table, zero FPU).
#[inline(never)]
fn isqrt_u32(mut x: u32) -> u32 {
    let mut res = 0u32;
    let mut bit = 1u32 << 30;
    while bit != 0 {
        let t = res + bit;
        res >>= 1;
        if x >= t {
            x -= t;
            res += bit;
        }
        bit >>= 2;
    }
    res
}

/// Quarter-µm (`Q2`) -> nearest GR IV pulse (`7.320 µm/p = 29.28 Q2/p`; `1119 / 32768 = 1/29.283`).
#[inline(always)]
fn q2_to_pulses(dz_q2: i32) -> i32 {
    (dz_q2 * 1_119 + 16_384) >> 15
}

/// Pulses -> quarter-µm (`Q2`, `1874 / 64 = 29.28125`).
#[inline(always)]
fn pulses_to_q2(dp: i32) -> i32 {
    (dp * 1_874) >> 6
}

/// Shift count so `v >> sh` fits in `19` bits (`<= 524_287`), enabling direct `x * mult_q8` in `u32`.
#[inline(always)]
fn norm_shift(v: u32) -> u32 {
    32u32.saturating_sub(v.leading_zeros()).saturating_sub(19)
}

/// Returns `true` iff `lhs * 256 >= rhs * mult_q8` across the full `u32` range (zero 64-bit ops).
#[inline(never)]
fn fv_ge_q8(lhs: u32, rhs: u32, mult_q8: i32) -> bool {
    let sh = norm_shift(lhs | rhs);
    ((lhs >> sh) << 8) >= (rhs >> sh) * (mult_q8 as u32)
}

/// Rescales CDAF `fv` by `(to_luma / from_luma)^2` (both `Q14`, ratio clamped `[0.12, 8.0]`).
#[inline(never)]
fn push_sw_luma(fv: u32, from_q14: u16, to_q14: u16) -> u32 {
    if from_q14 < 4 || to_q14 < 4 {
        return fv;
    }
    let r = iclamp(
        sdiv_pos(i32::from(to_q14) << 7, i32::from(from_q14)),
        16,
        1_024,
    ) as u32;
    let p = ((fv as u64) * (((r * r) >> 6).max(1) as u64)) >> 8;
    if p > u32::MAX as u64 {
        u32::MAX
    } else {
        p as u32
    }
}

#[inline(never)]
fn fuse_phase_bit(lo: u32, hi: u32, i: usize) -> bool {
    ((if i < 32 { lo >> i } else { hi >> (i - 32) }) & 1) != 0
}

// =============================================================================
// Public ablation ladder, 8-byte cave command, tunable parameters & cave ABI
// =============================================================================

/// Register-returned 8-byte FFI-safe cave command (`r0:r1` on ARMv7 AAPCS §5.4; zero `sret`).
///
/// Bit layout (`u64` little-endian): `bits 0..15 = target_pulse (i16)`,
/// `bits 16..31 = via_pulse (i16, i16::MIN = none)`, `bits 32..47 = max_pps (u16)`,
/// `bits 48..55 = op (bits 0..2 kind, bit 3 flyby, bit 4 in_motion_read, bit 5 has_mode_req)`,
/// `bits 56..63 = arg ((mode<<4)|svr or coadd_frames)`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedAfCommand(pub u64);

impl PackedAfCommand {
    #[inline(always)]
    pub const fn target_pulse(self) -> i16 {
        self.0 as i16
    }
    #[inline(always)]
    pub const fn via_pulse(self) -> i16 {
        (self.0 >> 16) as i16
    }
    #[inline(always)]
    pub const fn max_pps(self) -> u16 {
        (self.0 >> 32) as u16
    }
    #[inline(always)]
    pub const fn op(self) -> u8 {
        (self.0 >> 48) as u8
    }
    #[inline(always)]
    pub const fn arg(self) -> u8 {
        (self.0 >> 56) as u8
    }
}

const PM_NONE_U8: u8 = 0xff;

#[inline(never)]
const fn make_cmd(target: i32, via: i16, max_pps: u16, op: u8, pm: u8) -> PackedAfCommand {
    let has = pm != PM_NONE_U8 && (op & 7) <= 1;
    let op2 = op | if has { 32 } else { 0 };
    let arg = if has || op == 0 { pm } else { 0 };
    let lo = ((target as u16) as u32) | (((via as u16) as u32) << 16);
    let hi = (max_pps as u32) | ((op2 as u32) << 16) | ((arg as u32) << 24);
    PackedAfCommand((lo as u64) | ((hi as u64) << 32))
}

#[inline(never)]
const fn cmd_status(kind: u8) -> PackedAfCommand {
    PackedAfCommand(((CAVE_NO_VIA as u16 as u64) << 16) | ((kind as u64) << 48))
}

#[inline(never)]
const fn cmd_wait(pm: u8, coadd: u8) -> PackedAfCommand {
    let (op, arg) = if pm != PM_NONE_U8 {
        (32u64, pm as u64)
    } else {
        (0u64, coadd as u64)
    };
    PackedAfCommand(((CAVE_NO_VIA as u16 as u64) << 16) | (op << 48) | (arg << 56))
}

#[inline(always)]
const fn pack_mode(mode: u8, svr: u8) -> u8 {
    (mode << 4) | (svr & 0x0f)
}

#[inline(always)]
const fn mode_to_u8(m: SensorReadoutMode) -> u8 {
    match m {
        SensorReadoutMode::Sm9Lv60 => 0,
        SensorReadoutMode::Sm20Caf50 => 1,
        SensorReadoutMode::Sm21Caf100 => 2,
        SensorReadoutMode::Sm23Caf200 => 3,
        SensorReadoutMode::Sm26Caf400 => 4,
    }
}

#[inline(always)]
const fn u8_to_mode(v: u8) -> SensorReadoutMode {
    match v {
        1 => SensorReadoutMode::Sm20Caf50,
        2 => SensorReadoutMode::Sm21Caf100,
        3 => SensorReadoutMode::Sm23Caf200,
        4 => SensorReadoutMode::Sm26Caf400,
        _ => SensorReadoutMode::Sm9Lv60,
    }
}

impl PackedAfCommand {
    /// Losslessly converts a bare-metal [`PackedAfCommand`] into a host [`FrameAfCommand`].
    pub fn to_af_command(self) -> FrameAfCommand {
        let (op, arg) = (self.op(), self.arg());
        let mode_req =
            ((op & 32) != 0).then(|| SensorModeRequest::new(u8_to_mode(arg >> 4), arg & 0x0f));
        let via = (self.via_pulse() != CAVE_NO_VIA).then_some(i32::from(self.via_pulse()));
        let (target_pulse, max_pps) = (i32::from(self.target_pulse()), self.max_pps());
        match op & 7 {
            0 => FrameAfCommand::WaitFrames {
                mode_req,
                coadd_frames: if mode_req.is_some() { 1 } else { arg.max(1) },
                discard_inflight: false,
            },
            1 => match via {
                Some(via_pulse) => FrameAfCommand::MoveVia {
                    via_pulse,
                    target_pulse,
                    max_pps,
                    mode_req,
                },
                None => FrameAfCommand::MoveTo {
                    target_pulse,
                    max_pps,
                    flyby: (op & 8) != 0,
                    in_motion_read: (op & 16) != 0,
                    mode_req,
                },
            },
            2 => FrameAfCommand::MoveAndFinish {
                via_pulse: via,
                target_pulse,
                max_pps,
                confirm_frame: false,
                status: AfStatus::Locked,
            },
            3 => FrameAfCommand::Finish(AfStatus::Locked),
            _ => FrameAfCommand::Finish(AfStatus::Failed),
        }
    }
}

/// Ordered M2C/M2D frontier-pushing ablation ladder (`F1 -> F2 -> F3 -> F4 -> F5 -> F7`, plus
/// strictly separated opt-in Mode-0 pre-S1 `F6` and `F7+PreS1`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum FrontierRung {
    F1BayesSprt = 1,
    F2InfoStack = 2,
    F3FlybyCdaf = 3,
    F4KalmanFlyby = 4,
    F5VisionPrior = 5,
    F6PreS1Mode0 = 6,
    /// M2D Wave-2 default `0.0-mWh` frontier: `F5` + pure-integer `R1 BoxLpRowPool`
    /// (`B ∈ {1,2,4,8}`, `K <= 8`) coherent raw `u16` split-pupil phase-strip pyramid + Knapp-Carter `σ_d`
    /// + `3×3` near-cluster bimodal foreground selector + multi-scale harmonic periodic veto.
    F7RawPyramid = 7,
    /// Strictly separated opt-in active-only unheld-coil pre-S1 tracking on top of
    /// [`Self::F7RawPyramid`] (`<= 2.5%` rolling coil duty; never merged into `0.0-mWh` frontier).
    F7PreS1Mode0 = 8,
}

impl FrontierRung {
    pub const ZERO_PRE_S1_LADDER: [Self; 6] = [
        Self::F1BayesSprt,
        Self::F2InfoStack,
        Self::F3FlybyCdaf,
        Self::F4KalmanFlyby,
        Self::F5VisionPrior,
        Self::F7RawPyramid,
    ];

    pub const ALL: [Self; 8] = [
        Self::F1BayesSprt,
        Self::F2InfoStack,
        Self::F3FlybyCdaf,
        Self::F4KalmanFlyby,
        Self::F5VisionPrior,
        Self::F6PreS1Mode0,
        Self::F7RawPyramid,
        Self::F7PreS1Mode0,
    ];

    pub const fn id(self) -> &'static str {
        match self {
            Self::F1BayesSprt => "frontier_f1_bayes_sprt",
            Self::F2InfoStack => "frontier_f2_info_stack",
            Self::F3FlybyCdaf => "frontier_f3_flyby_cdaf",
            Self::F4KalmanFlyby => "frontier_f4_kalman_flyby",
            Self::F5VisionPrior => "frontier_f5_vision_prior",
            Self::F6PreS1Mode0 => "frontier_f6_pre_s1_mode0",
            Self::F7RawPyramid => "frontier_f7_raw_pyramid",
            Self::F7PreS1Mode0 => "frontier_f7_pre_s1_mode0",
        }
    }

    pub const fn short_label(self) -> &'static str {
        match self {
            Self::F1BayesSprt => "+F1 Bayes-SPRT",
            Self::F2InfoStack => "+F2 Info-Stack8",
            Self::F3FlybyCdaf => "+F3 FlyBy-CDAF",
            Self::F4KalmanFlyby => "+F4 Kalman+FlyBy",
            Self::F5VisionPrior => "+F5 Core3-Vision",
            Self::F6PreS1Mode0 => "+F6 PreS1-Mode0",
            Self::F7RawPyramid => "+F7 Raw-Pyramid",
            Self::F7PreS1Mode0 => "+F7+PreS1-Mode0",
        }
    }

    #[inline(always)]
    pub const fn has_f2(self) -> bool {
        (self as u8) >= 2
    }
    #[inline(always)]
    pub const fn has_f3(self) -> bool {
        (self as u8) >= 3
    }
    #[inline(always)]
    pub const fn has_f4(self) -> bool {
        (self as u8) >= 4
    }
    #[inline(always)]
    pub const fn has_f5(self) -> bool {
        (self as u8) >= 5
    }
    #[inline(always)]
    pub const fn has_f6(self) -> bool {
        matches!(self, Self::F6PreS1Mode0 | Self::F7PreS1Mode0)
    }
    #[inline(always)]
    pub const fn has_f7(self) -> bool {
        (self as u8) >= 7
    }
}

/// Host-side tunable hyperparameter vector for train-split multi-objective Pareto tuning (quantized
/// into 18-byte [`FrontierTuneQ`] for the zero-FPU RTOS RO cave).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FrontierTune {
    pub sprt_lock_scale: f32,
    pub pooled_contrast_gate: f32,
    pub tile_contrast_gate: f32,
    pub periodic_sec_gate: f32,
    pub fg_cluster_ratio: f32,
    pub cdaf_prom_snr: f32,
    pub flyby_step_pulses: f32,
    pub sm23_min_ev: f32,
    pub kalman_innov_gate: f32,
    pub kalman_lead_gain: f32,
    pub initial_slew_damping: f32,
    pub stack_target_scale: f32,
}

impl Default for FrontierTune {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl FrontierTune {
    /// Frozen hyperparameters fitted strictly on `--split train --tune --tune-iters 32`
    /// (`base_seed = 20261224`, objective `0.5419 -> 0.5517`; zero `val` or `holdout` access).
    pub const DEFAULT: Self = Self {
        sprt_lock_scale: 0.4038,
        pooled_contrast_gate: 2.48,
        tile_contrast_gate: 3.833,
        periodic_sec_gate: 0.7586,
        fg_cluster_ratio: 0.4491,
        cdaf_prom_snr: 7.839,
        flyby_step_pulses: 10.0,
        sm23_min_ev: 2.563,
        kalman_innov_gate: 1.60,
        kalman_lead_gain: 0.90,
        initial_slew_damping: 0.985,
        stack_target_scale: 0.735,
    };

    /// Untuned physics-prior seed for train-split multi-objective Pareto tuning.
    pub const SEED: Self = Self {
        sprt_lock_scale: 0.60,
        pooled_contrast_gate: 3.40,
        tile_contrast_gate: 4.60,
        periodic_sec_gate: 0.75,
        fg_cluster_ratio: 0.32,
        cdaf_prom_snr: 5.40,
        flyby_step_pulses: 20.0,
        sm23_min_ev: 3.50,
        kalman_innov_gate: 2.20,
        kalman_lead_gain: 0.85,
        initial_slew_damping: 0.96,
        stack_target_scale: 1.00,
    };

    pub const fn to_q(self) -> FrontierTuneQ {
        #[inline(always)]
        const fn qu16(x: f32, s: f32, lo: u16, hi: u16) -> u16 {
            let v = (x * s + 0.5) as i32;
            if v < lo as i32 {
                lo
            } else if v > hi as i32 {
                hi
            } else {
                v as u16
            }
        }
        #[inline(always)]
        const fn qu8(x: f32, s: f32, lo: u8, hi: u8) -> u8 {
            qu16(x, s, lo as u16, hi as u16) as u8
        }
        let e = (self.sm23_min_ev * 16.0) as i32;
        FrontierTuneQ {
            pooled_c_q6: qu16(self.pooled_contrast_gate, 64.0, 64, 640),
            tile_c_q6: qu16(self.tile_contrast_gate, 64.0, 96, 768),
            cdaf_prom_q6: qu16(self.cdaf_prom_snr, 64.0, 160, 960),
            slew_damp_q8: qu16(self.initial_slew_damping, 256.0, 200, 260),
            stack_scale_q8: qu16(self.stack_target_scale, 256.0, 128, 512),
            sprt_lock_q8: qu8(self.sprt_lock_scale, 256.0, 64, 240),
            periodic_sec_q8: qu8(self.periodic_sec_gate, 256.0, 130, 245),
            fg_ratio_q8: qu8(self.fg_cluster_ratio, 256.0, 24, 200),
            flyby_step_p: qu8(self.flyby_step_pulses, 1.0, 8, 28),
            sm23_ev_q4: if e < 16 {
                16
            } else if e > 120 {
                120
            } else {
                e as i8
            },
            kalman_gate_q6: qu8(self.kalman_innov_gate, 64.0, 64, 250),
            kalman_lead_q7: qu8(self.kalman_lead_gain, 128.0, 0, 255),
        }
    }
}

/// 18-byte pure-integer cave hyperparameter block.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrontierTuneQ {
    pub pooled_c_q6: u16,
    pub tile_c_q6: u16,
    pub cdaf_prom_q6: u16,
    pub slew_damp_q8: u16,
    pub stack_scale_q8: u16,
    pub sprt_lock_q8: u8,
    pub periodic_sec_q8: u8,
    pub fg_ratio_q8: u8,
    pub flyby_step_p: u8,
    pub sm23_ev_q4: i8,
    pub kalman_gate_q6: u8,
    pub kalman_lead_q7: u8,
}

impl FrontierTuneQ {
    pub const DEFAULT: Self = FrontierTune::DEFAULT.to_q();
}

/// 22-byte pure-integer FFI-safe cave configuration.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrontierFixedConfig {
    pub tune: FrontierTuneQ,
    pub alpha_q8: u8,
    pub rung: FrontierRung,
    pub cold_temp: bool,
}

/// Host-side controller parameters (`alpha ∈ [0, 1]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FrontierParams {
    pub tune: FrontierTune,
    pub alpha: f32,
    pub rung: FrontierRung,
    pub cold_temp: bool,
}

impl FrontierParams {
    pub const fn to_fixed(self) -> FrontierFixedConfig {
        let q = (self.alpha * 255.0 + 0.5) as i32;
        FrontierFixedConfig {
            tune: self.tune.to_q(),
            alpha_q8: if q < 0 {
                0
            } else if q > 255 {
                255
            } else {
                q as u8
            },
            rung: self.rung,
            cold_temp: self.cold_temp,
        }
    }

    pub fn from_alpha(rung: FrontierRung, alpha: f64) -> Self {
        Self::from_alpha_tuned(rung, alpha, FrontierTune::DEFAULT)
    }

    pub fn from_alpha_tuned(rung: FrontierRung, alpha: f64, tune: FrontierTune) -> Self {
        Self {
            tune,
            alpha: if alpha.is_finite() {
                alpha.clamp(0.0, 1.0) as f32
            } else {
                0.5
            },
            rung,
            cold_temp: false,
        }
    }

    pub fn canonical(rung: FrontierRung) -> Self {
        Self::from_alpha(rung, 0.55)
    }
}

/// 12-byte pure-integer observable PDAF zone record (`3×3` grid, zero ground-truth fields).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrontierTile {
    pub defocus_q2: i16,
    pub sigma_q2: u16,
    pub contrast_q6: u16,
    pub pkr_q8: u8,
    pub conf_q8: u8,
    pub hv_q8: u8,
    pub roi_w_q6: u8,
    pub zone_id: u8,
    /// `bit0 = in_pdaf_region`, `bit1 = unclipped (< 30%)`.
    pub flags: u8,
}

impl FrontierTile {
    pub const ZERO: Self = Self {
        defocus_q2: 0,
        sigma_q2: 4_000,
        contrast_q6: 0,
        pkr_q8: 0,
        conf_q8: 0,
        hv_q8: 0,
        roi_w_q6: 0,
        zone_id: 0,
        flags: 0,
    };
}

/// Pure-integer observable 49-tap `ZafCorrelation` curve (`H1`/`H3`, zero ground-truth fields).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrontierPhase49 {
    pub taps_q10: [i16; PHASE_CORR_TAPS],
    pub valid_lo: u32,
    pub valid_hi: u32,
    pub tap_sd_q10: u16,
    pub lag_step_q2: u16,
    pub pooled_dz_q2: i16,
    pub pooled_sig_q2: u16,
    pub pooled_c_q6: u16,
    pub sec_q8: u8,
    pub sat_q8: u8,
    pub asym_q8: u8,
    pub stacked_slots: u8,
    pub tile_dz_q2: [i16; 9],
    pub tile_c_q6: [u16; 9],
    pub tile_pkr_q8: [u8; 9],
}

/// Pure-integer zero-`alloc` per-VD observable frame for [`FrontierController`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FrontierFrame<'a> {
    pub timestamp_q2: i32,
    pub cdaf_hi: u32,
    pub cdaf_lo: u32,
    pub cdaf_sd: u32,
    pub cdaf_subj_hi: u32,
    pub cdaf_subj_sd: u32,
    pub frame_age_q2: u16,
    pub cdaf_luma_q14: u16,
    pub commanded_pulse: i16,
    pub ev_q4: i16,
    pub gyro_q8: u16,
    pub blur_q2: u16,
    pub subj_tile_mask: u16,
    pub shooting_ap_q4: u8,
    pub n_tiles: u8,
    pub motor_near: bool,
    pub sensor_mode: SensorReadoutMode,
    pub svr: u8,
    pub pdaf_enabled: bool,
    pub is_pre_s1_cached: bool,
    pub subj_conf_q8: u8,
    pub subj_height_q8: u8,
    pub subj_is_head: bool,
    pub tiles: [FrontierTile; 9],
    pub zaf: Option<&'a FrontierPhase49>,
}

/// Packed flag bits in the upper nibble of [`FrontierPhase49::stacked_slots`] when populated by
/// `+F7` [`RawPyramidEst::to_phase49`] (lower nibble `0x0f` always holds `stack_n ∈ 0..=8`,
/// preserving 100% wire compatibility with stock `F1..F6` `FrontierPhase49` frames).
pub const PHASE49_FLAG_RAW_PYR: u8 = 0x10;
pub const PHASE49_FLAG_RAW_VALID: u8 = 0x20;
pub const PHASE49_FLAG_RAW_NEAR: u8 = 0x40;
pub const PHASE49_FLAG_RAW_COARSE: u8 = 0x80;

/// Bitflags controlling [`correlate_raw_phase_strips`] (`0` = single-scale `B = 1`;
/// `RAW_PYR_FULL` = canonical `+F7`).
pub const RAW_PYR_MULTISCALE: u8 = 1;
pub const RAW_PYR_NEAR_CLUSTER: u8 = 2;
pub const RAW_PYR_FULL: u8 = RAW_PYR_MULTISCALE | RAW_PYR_NEAR_CLUSTER;
/// Internal `sat/asym` bypass bit for [`upgrade_phase49_into`] (keeps `mode_flags == 0` as `B = 1`).
const RAW_PYR_BYPASS: u8 = 0x80;

/// Pure-integer `#![no_std]` output of [`correlate_raw_phase_strips`] (`0` float/FPU/alloc).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawPyramidEst {
    /// 49-tap ZNCC curve of the selected scale in `Q10` (`[-1024, +1024]`, index `24 + d`).
    pub taps_q10: [i16; PHASE_CORR_TAPS],
    /// Selected defocus (`µm` in `Q2`, after coarse-to-fine + near-cluster foreground selection).
    pub defocus_q2: i16,
    /// Full-ROI defocus before near-cluster foreground override (`µm` in `Q2`).
    pub roi_defocus_q2: i16,
    /// Strongest prominent secondary-peak defocus (`µm` in `Q2`, for periodic/bimodal veto).
    pub alt_defocus_q2: i16,
    /// Self-calibrated two-channel Knapp-Carter + curvature `1σ` uncertainty (`µm` in `Q2`).
    pub sigma_q2: u16,
    /// Lag spacing (`µm` in `Q2`).
    pub lag_step_q2: u16,
    /// Null correlation `1σ = 1024 / sqrt(n_eff)` in `Q10` (exact Kish + Bartlett DOF).
    pub tap_sd_q10: u16,
    /// Studentized Bartlett `z_peak = best_r * sqrt(n_eff)` in `Q5` (`32 = 1.0σ`).
    pub z_peak_q5: u16,
    /// Studentized Bartlett `z_prom = (best_r - min_r) * sqrt(n_eff)` in `Q5` (`32 = 1.0σ`).
    pub z_prom_q5: u16,
    /// Peak-to-second prominence ratio `Q8` (`0..=255`).
    pub pkr_q8: u8,
    /// Secondary-to-primary correlation ratio `Q8` (`0..=255`, elevated on harmonic aliasing).
    pub sec_q8: u8,
    /// Selected scale `B ∈ {0, 1, 2, 4, 8}`.
    pub selected_b: u8,
    /// Evaluated symmetric lag half-span (`0..=24`).
    pub max_lag: u8,
    /// `b0=valid, b1=at_boundary, b2=near_used, b3=has_alt, b4=periodic_alias`.
    pub flags: u8,
    /// Count of valid `3×3` `B = 2` tiles (`0..=9`).
    pub n_valid_tiles: u8,
    /// Coherently stacked raw split-pupil phase-strip ring slots (`1..=8`, `0` = empty).
    pub stack_n: u8,
    /// Observable clipped-sample fraction propagated from [`PhaseRawStrips::sat_q8`] (`0..=255`).
    pub sat_q8: u8,
}

#[inline(never)]
fn copy_taps49(dst: &mut [i16; PHASE_CORR_TAPS], src: &[i16; PHASE_CORR_TAPS]) {
    let mut i = 0usize;
    while i < PHASE_CORR_TAPS {
        dst[i] = src[i];
        i += 1;
    }
}

#[inline(always)]
fn to_phase49_into<'a>(
    e: &RawPyramidEst,
    base: Option<&FrontierPhase49>,
    allow_base_fb: bool,
    out: &'a mut core::mem::MaybeUninit<FrontierPhase49>,
) -> &'a mut FrontierPhase49 {
    let gate_ok = e.valid() && e.pkr_q8 >= 30 && e.z_peak_q5 >= 99 && e.z_prom_q5 >= 86;
    let (mut sat_q8, mut asym_q8, mut sec0) = (e.sat_q8, 0u8, 0u8);
    if let Some(b) = base {
        (sat_q8, asym_q8, sec0) = (b.sat_q8, b.asym_q8, b.sec_q8);
    }
    let mut sec_q8 = e.sec_q8;
    if e.periodic_alias() {
        sec_q8 = sec_q8.max(sec0).max(212);
    } else if sec0 >= 205 && sec0 > sec_q8 {
        sec_q8 = sec0;
    }
    if allow_base_fb && !gate_ok && sec_q8 < 224 {
        if let Some(zp) = base {
            let st = zp.stacked_slots & 0x0f;
            if (zp.pooled_c_q6 >= 184 || (st >= 3 && zp.pooled_c_q6 >= 96))
                && zp.sec_q8 < 220
                && zp.sat_q8 < 120
            {
                return out.write(*zp);
            }
        }
    }
    let ml = e.max_lag.min(24) as u32;
    let (vlo, vhi) = if ml >= 8 {
        (!0u32 << (24 - ml), (1u32 << (ml - 7)) - 1)
    } else {
        (0, 0)
    };
    let zp_c = i32::from(e.z_peak_q5) * 3;
    let eff_c = if gate_ok {
        iclamp(
            imin(
                zp_c,
                imin(
                    (i32::from(e.z_prom_q5) * 7) >> 1,
                    i32::from(e.pkr_q8) * 6 + 228,
                ),
            ),
            0,
            65_000,
        ) as u16
    } else {
        iclamp(zp_c, 0, 296) as u16
    };
    let fl = PHASE49_FLAG_RAW_PYR
        | if gate_ok { PHASE49_FLAG_RAW_VALID } else { 0 }
        | if e.near_used() {
            PHASE49_FLAG_RAW_NEAR
        } else {
            0
        }
        | if e.selected_b >= 2 {
            PHASE49_FLAG_RAW_COARSE
        } else {
            0
        };
    let z = out.write(FrontierPhase49 {
        taps_q10: [0; PHASE_CORR_TAPS],
        valid_lo: vlo,
        valid_hi: vhi,
        tap_sd_q10: e.tap_sd_q10,
        lag_step_q2: e.lag_step_q2,
        pooled_dz_q2: e.defocus_q2,
        pooled_sig_q2: e.sigma_q2,
        pooled_c_q6: eff_c,
        sec_q8,
        sat_q8,
        asym_q8,
        stacked_slots: (e.stack_n.min(8) & 0x0f) | fl,
        tile_dz_q2: [0; 9],
        tile_c_q6: [0; 9],
        tile_pkr_q8: [0; 9],
    });
    copy_taps49(&mut z.taps_q10, &e.taps_q10);
    if let Some(b) = base {
        (z.tile_dz_q2, z.tile_c_q6, z.tile_pkr_q8) = (b.tile_dz_q2, b.tile_c_q6, b.tile_pkr_q8);
    }
    z
}

impl RawPyramidEst {
    pub const EMPTY: Self = Self {
        taps_q10: [0; PHASE_CORR_TAPS],
        defocus_q2: 0,
        roi_defocus_q2: 0,
        alt_defocus_q2: 0,
        sigma_q2: 4_000,
        lag_step_q2: 99,
        tap_sd_q10: 1_024,
        z_peak_q5: 0,
        z_prom_q5: 0,
        pkr_q8: 0,
        sec_q8: 255,
        selected_b: 0,
        max_lag: 0,
        flags: 2,
        n_valid_tiles: 0,
        stack_n: 0,
        sat_q8: 0,
    };

    #[inline]
    pub const fn valid(&self) -> bool {
        (self.flags & 1) != 0
    }
    #[inline]
    pub const fn at_boundary(&self) -> bool {
        (self.flags & 2) != 0
    }
    #[inline]
    pub const fn near_used(&self) -> bool {
        (self.flags & 4) != 0
    }
    #[inline]
    pub const fn periodic_alias(&self) -> bool {
        (self.flags & 16) != 0
    }

    /// Packs this `+F7` multi-scale raw-pyramid estimate into a wire-compatible
    /// [`FrontierPhase49`] (preserving any `sat_q8`/`asym_q8` + `tile_*` from `base`).
    #[inline]
    pub fn to_phase49(&self, base: Option<&FrontierPhase49>) -> FrontierPhase49 {
        let mut slot = core::mem::MaybeUninit::uninit();
        *to_phase49_into(self, base, false, &mut slot)
    }
}

/// Compact per-scale internal summary (`B ∈ {1, 2, 4, 8}`).
#[derive(Clone, Copy)]
struct BandEst {
    disp_q8: i16,
    sigma_q8: u16,
    best_r_q10: i16,
    z_peak_q5: u16,
    z_prom_q5: u16,
    sqn_q5: u16,
    pkr_q8: u8,
    sec_q8: u8,
    alt_d: i8,
    scale_b: u8,
    /// `b0=valid, b1=at_boundary, b2=has_alt`.
    flags: u8,
}

impl BandEst {
    const EMPTY: Self = Self {
        disp_q8: 0,
        sigma_q8: 25_000,
        best_r_q10: 0,
        z_peak_q5: 0,
        z_prom_q5: 0,
        sqn_q5: 16,
        pkr_q8: 0,
        sec_q8: 255,
        alt_d: 0,
        scale_b: 1,
        flags: 2,
    };
}

const RAW_TILE_W_Q6: [u8; 9] = [50, 58, 50, 59, 64, 59, 50, 58, 50];

#[inline(never)]
fn clip_bit(bits: &[u32; 4], x: usize) -> bool {
    ((bits[(x >> 5) & 3] >> (x & 31)) & 1) != 0
}

#[inline(always)]
fn set_bit4(bits: &mut [u32; 4], x: usize) {
    bits[(x >> 5) & 3] |= 1u32 << (x & 31);
}

#[inline(never)]
fn tap_at(c: &[i16; PHASE_CORR_TAPS], i: usize) -> i32 {
    i32::from(
        c[if i < PHASE_CORR_TAPS {
            i
        } else {
            PHASE_CORR_TAPS - 1
        }],
    )
}

#[inline(always)]
fn pat_i16(row: &[i16; 132], x: usize) -> i32 {
    i32::from(row[x & 127])
}

#[inline(always)]
fn ps_at(ps: &[i32; 132], i: usize) -> i32 {
    ps[if i < 132 { i } else { 131 }]
}

#[inline(never)]
fn box_filter_row(
    sp: &[i32; 132],
    sw: usize,
    b: usize,
    bsh: u32,
    dst: &mut [i16; 132],
    ps: &mut [i32; 132],
    p2: &mut [i32; 132],
) {
    let (swc, ml) = (sw.min(128), b >> 1);
    let mr = b - 1 - ml;
    let x_end = swc.saturating_sub(mr);
    let (mut z, mut s, mut q2, step_hi, mut x) = (0usize, 0i32, 0i32, mr + 1, ml);
    while z <= ml {
        let zi = z & 127;
        (ps[zi], p2[zi]) = (0, 0);
        z += 1;
    }
    while x < x_end {
        let iv = iclamp(
            (sp[(x + step_hi).min(128)] - sp[(x - ml) & 127]) >> bsh,
            -2_048,
            2_048,
        );
        dst[x & 127] = iv as i16;
        s += iv;
        q2 += iv * iv;
        x += 1;
        let pi = x.min(131);
        (ps[pi], p2[pi]) = (s, q2);
    }
}

#[inline(always)]
fn set_tap_bit(lo: &mut u32, hi: &mut u32, i: usize) {
    if i < 32 {
        *lo |= 1u32 << i;
    } else if i < 64 {
        *hi |= 1u32 << (i - 32);
    }
}

/// Pre-centered per-row (`9`) and coherently tile-row-pooled (`3`, `R = rpt_a`) `i16` strips
/// built once per frame and shared across all 4 pyramid scales, gated refinement, and `3×3` `NC`.
struct RawPre {
    // 11-bit (`±2048/px`) `i32` prefix sums: incoherent per-row (`9`) for `B ∈ {1, 2}` (`3x` DOF,
    // zero diagonal-edge phase washout) + coherent `R = rpt_a` tile-row-pooled (`3`) for `B ∈ {4, 8}`.
    spl: [[i32; 132]; 3],
    spr: [[i32; 132]; 3],
    rpl: [[i32; 132]; 9],
    rpr: [[i32; 132]; 9],
    c3: [[u32; 4]; 3],
    ok9: u16,
    ok3: u8,
    sw: u8,
    rw: u8,
    pad: u8,
    rpt_f: u8,
    rpt_a: u8,
}

#[inline(never)]
fn norm_strip_pair(
    src: &[[i32; PHASE_RAW_MAX_W]; 2],
    cl: &[[u32; 4]; 2],
    sw: usize,
    sp_l: &mut [i32; 132],
    sp_r: &mut [i32; 132],
) -> bool {
    let (mut dc, mut pk, mut s) = ([0i32; 2], 0i32, 0usize);
    while s < 2 {
        let cb = &cl[s];
        let (mut sum, mut n, mut x) = (0i32, 0i32, 0usize);
        while x < sw {
            let xi = x & 127;
            if !clip_bit(cb, xi) {
                sum += src[s][xi];
                n += 1;
            }
            x += 1;
        }
        if n < 4 {
            return false;
        }
        let d = sdiv_pos(sum, n);
        dc[s] = d;
        x = 0;
        while x < sw {
            let xi = x & 127;
            if !clip_bit(cb, xi) {
                pk = imax(pk, (src[s][xi] - d).abs());
            }
            x += 1;
        }
        s += 1;
    }
    if pk <= 0 {
        return false;
    }
    let sh = 32u32.saturating_sub(((pk as u32) >> 11).leading_zeros());
    s = 0;
    while s < 2 {
        let (dst, cb, d) = (if s == 0 { &mut *sp_l } else { &mut *sp_r }, &cl[s], dc[s]);
        let (mut acc, mut x) = (0i32, 0usize);
        dst[0] = 0;
        while x < sw {
            let xi = x & 127;
            if !clip_bit(cb, xi) {
                acc += (src[s][xi] - d) >> sh;
            }
            dst[(xi + 1).min(131)] = acc;
            x += 1;
        }
        s += 1;
    }
    true
}

#[inline(never)]
fn prep_raw_strips(raw: &PhaseRawStrips, out: &mut RawPre) -> bool {
    let sw = (raw.strip_w as usize).min(PHASE_RAW_MAX_W);
    let rw = (raw.roi_w as usize).min(sw);
    let pad = (raw.half_lag_pad as usize).min(sw >> 1);
    let rpt_f = (raw.rpt_full as usize).min(3);
    let rpt_a = (raw.rpt_active as usize).min(rpt_f);
    let k = u32::from(raw.stack_n.clamp(1, 8));
    if rpt_a == 0 || sw < 24 || rw < 12 {
        return false;
    }
    (
        out.sw, out.rw, out.pad, out.rpt_f, out.rpt_a, out.ok3, out.ok9,
    ) = (
        sw as u8,
        rw as u8,
        pad as u8,
        rpt_f as u8,
        rpt_a as u8,
        0,
        0,
    );
    let clip_thr = if raw.clip_u16 == 0 {
        crate::profiles::ricoh_gr4::PHASE_ADC_CLIP_U16
    } else {
        raw.clip_u16
    };
    let clip_sum = u32::from(clip_thr).saturating_mul(k);
    let max_samp = k * 65_535;
    let mut ty = 0usize;
    while ty < 3 {
        let mut p_c = [[0u32; 4]; 2];
        let mut pool = [[0i32; PHASE_RAW_MAX_W]; 2];
        let mut cnt = [[0u8; PHASE_RAW_MAX_W]; 2];
        let mut ri = 0usize;
        while ri < rpt_a {
            let r = (ty * rpt_f + ri).min(8);
            let mut r_c = [raw.left_clip[r], raw.right_clip[r]];
            let mut row = [[0i32; PHASE_RAW_MAX_W]; 2];
            let base = r * sw;
            let mut side = 0usize;
            while side < 2 {
                let src = if side == 0 {
                    &raw.left_sum
                } else {
                    &raw.right_sum
                };
                let mut x = 0usize;
                while x < sw && base + x < src.len() {
                    let xi = x & 127;
                    let v = src[(base + xi).min(src.len() - 1)].min(max_samp);
                    row[side][xi] = v as i32;
                    pool[side][xi] += v as i32;
                    if v >= clip_sum || clip_bit(&r_c[side], xi) {
                        set_bit4(&mut r_c[side], xi);
                        cnt[side][xi] += 1;
                    }
                    x += 1;
                }
                side += 1;
            }
            let rslot = (ty * 3 + ri).min(8);
            if norm_strip_pair(&row, &r_c, sw, &mut out.rpl[rslot], &mut out.rpr[rslot]) {
                out.ok9 |= 1u16 << rslot;
            }
            ri += 1;
        }
        let maj = rpt_a.div_ceil(2) as u8;
        let mut x = 0usize;
        while x < sw {
            let xi = x & 127;
            if cnt[0][xi] >= maj {
                set_bit4(&mut p_c[0], xi);
            }
            if cnt[1][xi] >= maj {
                set_bit4(&mut p_c[1], xi);
            }
            x += 1;
        }
        out.c3[ty] = [
            p_c[0][0] | p_c[1][0],
            p_c[0][1] | p_c[1][1],
            p_c[0][2] | p_c[1][2],
            p_c[0][3] | p_c[1][3],
        ];
        if norm_strip_pair(&pool, &p_c, sw, &mut out.spl[ty], &mut out.spr[ty]) {
            out.ok3 |= 1u8 << ty;
        }
        ty += 1;
    }
    out.ok3 != 0
}

#[inline(always)]
fn dot_i16_128(a: &[i16; 132], ai: usize, b: &[i16; 132], bi: usize, n: usize) -> i32 {
    let (mut s, mut k, a0, b0) = (0i32, 0usize, ai & 127, bi & 127);
    let ns = n.min(128 - a0.max(b0));
    while k + 1 < ns {
        let (x, y) = ((a0 + k) & 127, (b0 + k) & 127);
        s += i32::from(a[x]) * i32::from(b[y]) + i32::from(a[x + 1]) * i32::from(b[y + 1]);
        k += 2;
    }
    if k < ns {
        s += i32::from(a[(a0 + k) & 127]) * i32::from(b[(b0 + k) & 127]);
    }
    s
}

/// Reusable scratch for [`corr_raw_band`] (~23.8 KB stack, allocated once per
/// [`correlate_raw_phase_strips`] call instead of re-zeroing on every band/tile evaluation —
/// `12x` lower Cortex-A7 dynamic insns; stack budget `[BENCH-VERIFY]` vs RTOS AF task stack).
struct BandBuf {
    // Supports all `9` incoherent per-row bands (`B ∈ {1, 2}`, `pool_r3 = false`) and `3` coherent
    // `R = rpt_a` tile-row-pooled bands (`B ∈ {4, 8}`, `pool_r3 = true`) with zero heap allocation.
    fl: [[i16; 132]; 9],
    fr: [[i16; 132]; 9],
    psl: [[i32; 132]; 9],
    psr: [[i32; 132]; 9],
    p2l: [[i32; 132]; 9],
    p2r: [[i32; 132]; 9],
    x0: [u8; 9],
    x1: [u8; 9],
    rw: [u8; 9],
    src: [u8; 9],
    row_ix: [u8; 9],
    nb: u8,
}

#[inline(never)]
fn eval_band_lag(bb: &BandBuf, d: i32) -> i16 {
    let dl = d >> 1;
    let dr = d - dl;
    let nb = bb.nb as usize;
    let (mut num, mut den_l, mut den_r, mut ri0) = (0i64, 0i64, 0i64, 0usize);
    while ri0 < 9 {
        if ri0 >= nb {
            break;
        }
        let r = (bb.row_ix[ri0] as usize).min(8);
        ri0 += 1;
        let (ax0, ax1) = (bb.x0[r] as usize, bb.x1[r] as usize);
        let (lx0, rx0, cnt) = (
            (ax0 as i32 - dl) as usize,
            (ax0 as i32 + dr) as usize,
            ax1 - ax0,
        );
        if cnt > 3 {
            let dot = i64::from(dot_i16_128(&bb.fl[r], lx0, &bb.fr[r], rx0, cnt));
            let sl_s = i64::from(ps_at(&bb.psl[r], lx0 + cnt) - ps_at(&bb.psl[r], lx0));
            let sr_s = i64::from(ps_at(&bb.psr[r], rx0 + cnt) - ps_at(&bb.psr[r], rx0));
            let s2l = i64::from(ps_at(&bb.p2l[r], lx0 + cnt) - ps_at(&bb.p2l[r], lx0));
            let s2r = i64::from(ps_at(&bb.p2r[r], rx0 + cnt) - ps_at(&bb.p2r[r], rx0));
            let (n, w) = (cnt as i64, i64::from(bb.rw[r]));
            num += (dot * n - sl_s * sr_s) * w;
            den_l += (s2l * n - sl_s * sl_s).max(0) * w;
            den_r += (s2r * n - sr_s * sr_s).max(0) * w;
        }
    }
    let pk_d = den_l.max(den_r) as u64;
    if pk_d == 0 {
        return 0;
    }
    #[inline(always)]
    fn shr_u64_32(x: u64, sh: u32) -> u32 {
        let (lo, hi) = (x as u32, (x >> 32) as u32);
        if sh == 0 {
            lo
        } else if sh < 32 {
            (lo >> sh) | (hi << (32 - sh))
        } else {
            ((hi as i32) >> (sh - 32)) as u32
        }
    }
    let pk_hi = (pk_d >> 32) as u32;
    let dsh = if pk_hi == 0 {
        32u32
            .saturating_sub((pk_d as u32).leading_zeros())
            .saturating_sub(30)
    } else {
        34 - pk_hi.leading_zeros()
    };
    let dp = isqrt_u32(shr_u64_32(den_l as u64, dsh))
        .saturating_mul(isqrt_u32(shr_u64_32(den_r as u64, dsh)));
    let nm32 = shr_u64_32(num as u64, dsh) as i32;
    if dp > 0 {
        let ksh = if nm32.unsigned_abs() < (1 << 20) {
            10u32
        } else {
            0u32
        };
        iclamp(
            sdiv_nz(nm32 << ksh, (dp >> (10 - ksh)).max(1) as i32),
            -1_024,
            1_024,
        ) as i16
    } else {
        0
    }
}

/// Single-band `O(1)` prefix-sum `BoxLp(b)` ZNCC + OLS quadratic sub-pixel peak +
/// valley-prominent secondary peak + self-calibrated two-channel Knapp-Carter `σ_d`.
#[inline(never)]
fn corr_raw_band(
    pre: &RawPre,
    bb: &mut BandBuf,
    active_mask: u16,
    spec: u16,
    s_lo: i8,
    s_hi: i8,
    curve_out: Option<&mut [i16; PHASE_CORR_TAPS]>,
) -> BandEst {
    let mut est = BandEst::EMPTY;
    let b = ((spec & 15) as usize).max(1);
    est.scale_b = b as u8;
    let pool = (spec & 16) != 0;
    let lag_s2 = (spec & 64) != 0;
    let reuse_bb = (spec & 128) != 0;
    let mlag = (((spec >> 8) & 31) as usize).min(24) as i32;
    let (sw, rw, pad, rpt_a) = (
        pre.sw as usize,
        pre.rw as usize,
        pre.pad as usize,
        pre.rpt_a as usize,
    );
    let (ml, mr, hlag) = (b >> 1, b - 1 - (b >> 1), ((mlag + 1) >> 1) as usize);
    if active_mask == 0 || rpt_a == 0 || mlag < 1 || sw <= ml + mr + 2 * hlag + 4 {
        return est;
    }
    let (vlo, vhi) = (ml + hlag, sw - mr - hlag);
    let (t1, t2, t3) = (pad + rw / 3, pad + (2 * rw) / 3, (pad + rw).min(sw));
    let bsh: u32 = if b >= 8 {
        3
    } else if b >= 4 {
        2
    } else if b >= 2 {
        1
    } else {
        0
    };

    let (mut nb, mut sw1, mut sw2) = (0usize, 0i32, 0i32);

    let mut ty = 0usize;
    while ty < 3 {
        let rb = (active_mask >> (ty * 3)) & 7;
        if rb != 0 {
            let cx0 = if (rb & 1) != 0 {
                pad
            } else if (rb & 2) != 0 {
                t1
            } else {
                t2
            };
            let cx1 = if (rb & 4) != 0 {
                t3
            } else if (rb & 2) != 0 {
                t2
            } else {
                t1
            };
            let (ax0, ax1) = (
                if cx0 > vlo { cx0 } else { vlo },
                if cx1 < vhi { cx1 } else { vhi },
            );
            if ax1 > ax0 + 3 {
                let (mut ws, mut wc, mut tx) = (0i32, 0i32, 0usize);
                while tx < 3 {
                    if ((rb >> tx) & 1) != 0 {
                        ws += i32::from(RAW_TILE_W_Q6[(ty * 3 + tx).min(8)]);
                        wc += 1;
                    }
                    tx += 1;
                }
                let rw_q6 = sdiv_pos(ws, wc) as u8;
                let n_rows = if pool { 1 } else { rpt_a.min(3) };
                let mut ri = 0usize;
                while ri < n_rows {
                    if nb >= 9 {
                        break;
                    }
                    let rslot = (ty * 3 + ri).min(8);
                    let nbi = if reuse_bb {
                        if pool {
                            ty.min(2)
                        } else {
                            rslot
                        }
                    } else {
                        nb.min(8)
                    };
                    let (sl, sr, ok) = if pool {
                        (&pre.spl[ty], &pre.spr[ty], ((pre.ok3 >> ty) & 1) != 0)
                    } else {
                        (
                            &pre.rpl[rslot],
                            &pre.rpr[rslot],
                            ((pre.ok9 >> rslot) & 1) != 0,
                        )
                    };
                    let (cb, stag) = (&pre.c3[ty], ty as u8);
                    if ok {
                        if !reuse_bb {
                            box_filter_row(
                                sl,
                                sw,
                                b,
                                bsh,
                                &mut bb.fl[nbi],
                                &mut bb.psl[nbi],
                                &mut bb.p2l[nbi],
                            );
                            box_filter_row(
                                sr,
                                sw,
                                b,
                                bsh,
                                &mut bb.fr[nbi],
                                &mut bb.psr[nbi],
                                &mut bb.p2r[nbi],
                            );
                        }
                        let mut cnt = (ax1 - ax0) as i32;
                        if (cb[0] | cb[1] | cb[2] | cb[3]) != 0 {
                            cnt = 0;
                            let mut x = ax0;
                            while x < ax1 {
                                cnt += i32::from(!clip_bit(cb, x));
                                x += 1;
                            }
                        }
                        if cnt > 3 {
                            let (w, dof) = (i32::from(rw_q6), cnt - 1);
                            sw1 += w * dof;
                            sw2 += w * w * dof;
                            (bb.x0[nbi], bb.x1[nbi], bb.rw[nbi], bb.src[nbi]) =
                                (ax0 as u8, ax1 as u8, rw_q6, stag);
                            bb.row_ix[nb.min(8)] = nbi as u8;
                            nb += 1;
                        }
                    }
                    ri += 1;
                }
            }
        }
        ty += 1;
    }
    bb.nb = nb as u8;
    if nb == 0 || sw1 < 240 || sw2 <= 0 {
        return est;
    }

    let n_kish_q4 = sdiv_pos((sw1 >> 2) * (sw1 >> 2), imax(sw2 >> 8, 1));
    // Exact unit-stride Bartlett autocorrelation factor `c_h(B, 1) = (2*B^2 + 1) / (3*B)` in `Q6`.
    let c_h1_q6 = sdiv_pos(((2 * b * b + 1) as i32) << 6, (3 * b) as i32);
    let n_eff_q4 = imax(sdiv_pos(n_kish_q4 << 6, c_h1_q6), 16);
    let sqn_q5 = imax(isqrt_u32((n_eff_q4 as u32) << 6) as i32, 16);
    est.sqn_q5 = imin(sqn_q5, 65_000) as u16;

    let mut curve = [0i16; PHASE_CORR_TAPS];
    let (mut dlo, mut dhi) = (0u32, 0u32);
    let (glo, ghi) = (
        iclamp(i32::from(s_lo), -mlag, mlag),
        iclamp(i32::from(s_hi), -mlag, mlag),
    );
    let gated = glo > -mlag || ghi < mlag;
    let (mut best_d, mut best_r, mut run_d, mut run_r, mut min_r) =
        (0i32, -2_048i32, 0i32, -2_048i32, 2_048i32);
    let cmask = if b >= 8 { 3 } else { 1 };
    let mut d = -mlag;
    while d <= mlag {
        let want = if gated && reuse_bb {
            d >= glo - 1 && d <= ghi && (((d - glo) & cmask) == 0 || d == ghi)
        } else if gated {
            d >= glo - 1 && d <= ghi + 1
        } else if lag_s2 {
            ((d + mlag) & cmask) == 0 || d == mlag
        } else {
            true
        };
        if want {
            let rv = eval_band_lag(bb, d);
            let ci = ((24 + d) as usize).min(PHASE_CORR_TAPS - 1);
            curve[ci] = rv;
            set_tap_bit(&mut dlo, &mut dhi, ci);
            let ri = i32::from(rv);
            if d >= glo && d <= ghi {
                if ri > best_r {
                    if (d - best_d).abs() >= 2 {
                        (run_r, run_d) = (best_r, best_d);
                    }
                    (best_r, best_d) = (ri, d);
                } else if ri > run_r && (d - best_d).abs() >= 2 {
                    (run_r, run_d) = (ri, d);
                }
            }
            min_r = imin(min_r, ri);
        }
        d += 1;
    }
    // Fill odd lags around `best_d` (`±hwf`) and `run_d` (`±1`) in ONE shared loop.
    // Skip exact odd lags on `sx == 2` (`b >= 4`) — `B = 8` and `B = 4` correlation peaks have
    // FWHM `8..16 px`, so an even-step (`Δd = 2`) 3-point parabola `(r[d-2], r[d], r[d+2])` already
    // gives sub-0.1-px precision while keeping `lx0` & `rx0` phase-locked on `{0, 2}`!
    if lag_s2 && best_r > if reuse_bb { 180 } else { -2_000 } {
        let c0 = best_d;
        let has_run = !reuse_bb && run_r > 128 && (run_d - c0).abs() >= 3;
        d = -mlag;
        while d <= mlag {
            let ci = ((24 + d) as usize).min(48);
            let dc = (d - c0).abs();
            if (dc <= 2 || (has_run && (d - run_d).abs() <= 1)) && !fuse_phase_bit(dlo, dhi, ci) {
                let rv = eval_band_lag(bb, d);
                curve[ci] = rv;
                set_tap_bit(&mut dlo, &mut dhi, ci);
                let ri = i32::from(rv);
                if dc <= 2 && d >= glo && d <= ghi && ri > best_r {
                    (best_r, best_d) = (ri, d);
                }
                min_r = imin(min_r, ri);
            }
            d += 1;
        }
        let sd = best_d + if best_d > c0 { 1 } else { -1 };
        if (best_d - c0).abs() == 2 && sd >= -mlag && sd <= mlag {
            let ci = ((24 + sd) as usize).min(48);
            if !fuse_phase_bit(dlo, dhi, ci) {
                curve[ci] = eval_band_lag(bb, sd);
                set_tap_bit(&mut dlo, &mut dhi, ci);
            }
        }
    }
    let (mut first_ev, mut last_ev) = (mlag + 1, -mlag - 1);
    if lag_s2 || gated {
        d = -mlag;
        while d <= mlag {
            let ci = (24 + d) as usize;
            if fuse_phase_bit(dlo, dhi, ci) {
                if first_ev > mlag {
                    first_ev = d;
                } else if last_ev < d - 1 {
                    let v0 = tap_at(&curve, (24 + last_ev) as usize);
                    let (dv, sp, mut m) = (tap_at(&curve, ci) - v0, d - last_ev, last_ev + 1);
                    while m < d {
                        curve[((24 + m) as usize).min(48)] =
                            (v0 + sdiv_nz(dv * (m - last_ev), sp)) as i16;
                        m += 1;
                    }
                }
                last_ev = d;
            }
            d += 1;
        }
    }
    let want_kc = (spec & 0x8000) != 0 && !reuse_bb;
    if let Some(dst) = curve_out {
        // Preserve caller's ungated anchor taps outside `[first_ev..=last_ev]` on gated refinement.
        let (mut m, m_hi) = if gated {
            (first_ev, last_ev)
        } else {
            (-24, 24)
        };
        while m <= m_hi {
            let ui = (24 + m) as usize;
            if ui < PHASE_CORR_TAPS {
                dst[ui] = curve[ui];
            }
            m += 1;
        }
    }
    if best_r <= -2_000 {
        return est;
    }
    est.best_r_q10 = best_r as i16;
    est.z_peak_q5 = iclamp((best_r * sqn_q5) >> 10, 0, 65_000) as u16;
    est.z_prom_q5 = iclamp(((best_r - min_r) * sqn_q5) >> 10, 0, 65_000) as u16;

    let span = imax(best_r - min_r, 1);
    let prom_min = imax((span * 10) >> 8, 15);
    let sep = imax((b as i32 >> 1) + 1, 2);
    let bi = ((24 + best_d) as usize).min(PHASE_CORR_TAPS - 1);
    let (mut sec_r, mut sec_d) = (min_r, best_d);
    let s_end = if gated { imin(ghi, mlag - 1) } else { mlag - 1 };
    d = if gated {
        imax(glo + 1, -mlag + 1)
    } else {
        -mlag + 1
    };
    while d < s_end {
        if (d - best_d).abs() >= sep {
            let ui = (24 + d) as usize;
            let (v, vm, vp) = (
                tap_at(&curve, ui),
                tap_at(&curve, ui - 1),
                tap_at(&curve, ui + 1),
            );
            if v >= vm && v >= vp && (v > vm || v > vp) && v > sec_r {
                let (mut k, hi, mut val) = (
                    if ui < bi { ui } else { bi },
                    (if ui > bi { ui } else { bi }).min(PHASE_CORR_TAPS - 1),
                    v,
                );
                while k <= hi {
                    val = imin(val, tap_at(&curve, k));
                    k += 1;
                }
                if v - val >= prom_min {
                    (sec_r, sec_d) = (v, d);
                }
            }
        }
        d += 1;
    }
    est.pkr_q8 = iclamp(sdiv_pos((best_r - sec_r) << 8, imax(span, 154)), 0, 255) as u8;
    est.sec_q8 = if best_r > 51 {
        iclamp(sdiv_pos(imax(sec_r, 0) << 8, best_r), 0, 255) as u8
    } else {
        255
    };
    let has_alt = sec_d != best_d && sec_r > 120;
    est.alt_d = sec_d as i8;

    let at_edge = best_d <= -mlag || best_d >= mlag;
    if at_edge || est.z_peak_q5 < 90 {
        est.disp_q8 = (best_d << 8) as i16;
        est.flags = (if at_edge { 2 } else { 1 }) | if has_alt { 4 } else { 0 };
        return est;
    }

    // OLS quadratic sub-pixel peak + curvature on unit-stride taps
    // (`hw = 1` for `b = 1`, `2` for `b <= 5`, `3` for `b = 8`).
    let want_hw = if b == 1 {
        1
    } else if b <= 5 {
        2
    } else {
        3
    };
    let hw = imin(want_hw, imin(best_d + mlag, mlag - best_d));
    let (mut sy, mut suy, mut su2y, mut u) = (0i32, 0i32, 0i32, -hw);
    while u <= hw && hw >= 1 {
        let y = tap_at(&curve, (bi as i32 + u) as usize);
        sy += y;
        suy += u * y;
        su2y += u * u * y;
        u += 1;
    }
    // Normal-equation determinants `det = n*s4 - s2^2`:
    // `hw=1: (n=3, s2=2, s4=2, det=2)`, `hw=2: (5, 10, 34, 70)`, `hw=3: (7, 28, 196, 588)`.
    let (n_q, s2, det) = if hw <= 1 {
        (3, 2, 2)
    } else if hw == 2 {
        (5, 10, 70)
    } else {
        (7, 28, 588)
    };
    let neg_c2_num = if hw >= 1 { s2 * sy - n_q * su2y } else { 0 };
    let kappa_q10 = if neg_c2_num > 0 {
        sdiv_pos(2 * neg_c2_num, det)
    } else {
        0
    };
    let sub_q8 = if neg_c2_num > 0 {
        let cap = imin(hw * 144, 384);
        iclamp(sdiv_nz((suy * (det / s2)) << 7, neg_c2_num), -cap, cap)
    } else {
        0
    };
    est.disp_q8 = ((best_d << 8) + sub_q8) as i16;

    let dl = best_d >> 1;
    let dr = best_d - dl;
    let (mut g_cr, mut g_w2, mut g2_w, mut eg2_w, mut e2_w, mut wc, mut w2c) =
        (0i32, 0i32, 0i32, 0i32, 0i32, 0i32, 0i32);
    let mut r = 0usize;
    while want_kc && r < 9 {
        if r >= nb {
            break;
        }
        let (ax0, ax1) = (bb.x0[r] as usize, bb.x1[r] as usize);
        let len = ax1 - ax0;
        if len > 3 {
            let (lx0, rx0, cnt) = (
                (ax0 as i32 - dl) as usize,
                (ax0 as i32 + dr) as usize,
                len as i32,
            );
            let (ml_v, mr_v) = (
                sdiv_nz(ps_at(&bb.psl[r], lx0 + len) - ps_at(&bb.psl[r], lx0), cnt),
                sdiv_nz(ps_at(&bb.psr[r], rx0 + len) - ps_at(&bb.psr[r], rx0), cnt),
            );
            let cb = &pre.c3[(bb.src[r] as usize).min(2)];
            let has_cl = (cb[0] | cb[1] | cb[2] | cb[3]) != 0;
            let (flr, frr, w) = (&bb.fl[r], &bb.fr[r], i32::from(bb.rw[r]));
            let w2 = (w * w) >> 6;
            let mut x = ax0;
            while x < ax1 {
                let (lx, rx) = ((x as i32 - dl) as usize, (x as i32 + dr) as usize);
                if lx > ml
                    && lx + 1 + mr < sw
                    && rx > ml
                    && rx + 1 + mr < sw
                    && (!has_cl || (!clip_bit(cb, lx) && !clip_bit(cb, rx)))
                {
                    let e = ((pat_i16(flr, lx) - ml_v) - (pat_i16(frr, rx) - mr_v)) >> 4;
                    let gl = (pat_i16(flr, lx + 1) - pat_i16(flr, lx - 1)) >> 4;
                    let gr = (pat_i16(frr, rx + 1) - pat_i16(frr, rx - 1)) >> 4;
                    let (gm, eg) = ((gl + gr) >> 1, gl - gr);
                    g_cr += (w * ((gl * gr) >> 3)) >> 6;
                    g_w2 += (w2 * ((gm * gm) >> 3)) >> 6;
                    g2_w += (w * ((gl * gl + gr * gr) >> 3)) >> 7;
                    eg2_w += (w * ((eg * eg) >> 3)) >> 6;
                    e2_w += (w * ((e * e) >> 4)) >> 5;
                    wc += w;
                    w2c += w2;
                }
                x += 1;
            }
        }
        r += 1;
    }
    let kc_q8 = if wc > 256 && g_cr > 0 {
        let (vng, mg2) = (sdiv_pos(eg2_w << 4, 2 * wc), sdiv_pos(g2_w << 4, wc));
        let vp_sd = isqrt_u32((vng * imax(2 * mg2 - vng, vng)).max(0) as u32) as i32;
        let cg_q6 = imax(c_h1_q6 >> 1, 96);
        let se_g = ((isqrt_u32((cg_q6 * w2c).max(0) as u32) as i32) * vp_sd) >> 6;
        let g_eff = g_cr - ((5 * se_g) >> 2);
        if g_eff > 0 {
            let n1 = isqrt_u32((c_h1_q6 * g_w2).max(0) as u32) as i32;
            let n2 = isqrt_u32(sdiv_pos(e2_w << 4, wc).max(0) as u32) as i32;
            imin(sdiv_pos(((n1 * n2) >> 2) << 8, g_eff), 25_000)
        } else {
            25_000
        }
    } else {
        25_000
    };
    let bi32 = b as i32;
    let kap_eff = kappa_q10 - sdiv_pos(2_048 << 5, sqn_q5 * bi32);
    let curv_q8 = if kap_eff > 1 && best_r > 20 {
        let eta = imax(1_024 - imin(best_r, 1_019), 5);
        let num_s = isqrt_u32((2 * eta * (2_048 - eta)) as u32) as i32;
        let sd_sl_q10 = sdiv_pos(num_s << 5, sqn_q5 * bi32);
        iclamp(sdiv_pos(sd_sl_q10 << 8, kap_eff), 20, 25_000)
    } else {
        25_000
    };
    let raw_q8 = if kc_q8 < 23_000 {
        if curv_q8 < 23_000 {
            imax(kc_q8, (curv_q8 * 166) >> 8)
        } else {
            kc_q8
        }
    } else if !want_kc {
        curv_q8
    } else {
        imax(curv_q8, 896)
    };
    // Per-scale sub-pixel floor (`B=1: 0.11 px`, `B=2: 0.16 px`, `B=4: 0.45 px`, `B=8: 0.90 px`):
    // bright `B=1/2` locks in 1 shot; coarse `B=4/8` prefers `B=1/2` refine & takes a verify frame.
    let fl_q8 = if b <= 2 {
        28 + 14 * (bi32 - 1)
    } else {
        29 * bi32
    };
    let r_cl = imin(raw_q8, 25_000);
    est.sigma_q8 = imin(
        isqrt_u32((r_cl * r_cl + fl_q8 * fl_q8) as u32) as i32,
        25_000,
    ) as u16;
    est.flags = 1 | if has_alt { 4 } else { 0 };
    est
}

#[inline(never)]
fn prep_bb_rows(pre: &RawPre, bb: &mut BandBuf, mask: u16, b: usize, pool: bool) {
    let (sw, n_r, bsh) = (
        pre.sw as usize,
        if pool { 1 } else { (pre.rpt_a as usize).min(3) },
        if b >= 4 { 2 } else { u32::from(b >= 2) },
    );
    let mut ty = 0usize;
    while ty < 3 {
        let mut ri = 0usize;
        while ((mask >> (ty * 3)) & 7) != 0 && ri < n_r {
            let k = if pool { ty } else { (ty * 3 + ri).min(8) };
            let (sl, sr, ok) = if pool {
                (&pre.spl[ty], &pre.spr[ty], ((pre.ok3 >> ty) & 1) != 0)
            } else {
                (&pre.rpl[k], &pre.rpr[k], ((pre.ok9 >> k) & 1) != 0)
            };
            if ok {
                box_filter_row(
                    sl,
                    sw,
                    b,
                    bsh,
                    &mut bb.fl[k],
                    &mut bb.psl[k],
                    &mut bb.p2l[k],
                );
                box_filter_row(
                    sr,
                    sw,
                    b,
                    bsh,
                    &mut bb.fr[k],
                    &mut bb.psr[k],
                    &mut bb.p2r[k],
                );
            }
            ri += 1;
        }
        ty += 1;
    }
}

#[inline(never)]
fn raw_multiscale(
    pre: &RawPre,
    bb: &mut BandBuf,
    mask: u16,
    mlag: u8,
    scales: &mut [BandEst; 4],
    out_taps: &mut [i16; PHASE_CORR_TAPS],
    flags_out: &mut u8,
) -> BandEst {
    const SPECS: [(u8, bool, bool); 4] = [
        (1, false, false),
        (2, false, true),
        (4, true, true),
        (8, true, true),
    ];
    let mk = |i: usize, ls2: bool| -> u16 {
        u16::from(SPECS[i].0)
            | (u16::from(SPECS[i].1) << 4)
            | (u16::from(ls2) << 6)
            | (u16::from(mlag) << 8)
            | 0x8000
    };
    let ml = mlag as i8;
    let mut curves = [[0i16; PHASE_CORR_TAPS]; 4];
    let (mut si, mut min_si, mut b2_cache) = (4usize, 1usize, false);
    while si > min_si {
        si -= 1;
        scales[si] = corr_raw_band(
            pre,
            bb,
            mask,
            mk(si, SPECS[si].2),
            -ml,
            ml,
            Some(&mut curves[si]),
        );
        if si == 1 {
            // `reuse_bb` in `raw_near_cluster` indexes `bb` sparsely by `rslot = ty * 3 + ri`
            // (`0..9`); the dense `si = 1` (`B = 2`) pass matches 1:1 iff all 9 slots populated.
            b2_cache = bb.nb == 9;
            if scales[1].z_peak_q5 < 112 && scales[2].z_peak_q5 < 112 && scales[3].z_peak_q5 < 112 {
                (min_si, b2_cache) = (0, false);
            }
        }
    }
    let (mut anc_i, mut anc_sc) = (min_si, -1i32);
    while si < 4 {
        let s = scales[si];
        if (s.flags & 1) != 0 && s.best_r_q10 > 0 && s.z_peak_q5 > 4 {
            let r = imin(i32::from(s.best_r_q10), 1_018);
            let r2 = (r * r) >> 10;
            let at = if r <= 900 {
                sdiv_pos(r * (15_360 - 4 * r2), imax(15_360 - 9 * r2, 256))
            } else {
                1_408 + sdiv_pos((r - 900) * 1_450, imax(1_036 - r, 16))
            };
            let zf = (at * i32::from(s.sqn_q5)) >> 10;
            let pf = imin(
                sdiv_pos(i32::from(s.z_prom_q5) << 8, i32::from(s.z_peak_q5)),
                256,
            );
            let sc = (((zf * pf) >> 8) * (115 + ((141 * i32::from(s.pkr_q8)) >> 8))) >> 8;
            if sc > anc_sc {
                (anc_sc, anc_i) = (sc, si);
            }
        }
        si += 1;
    }
    let mut ch_i = anc_i & 3;
    let mut ch = scales[ch_i];
    copy_taps49(out_taps, &curves[ch_i]);
    if (ch.flags & 1) == 0 || ch.z_peak_q5 < 90 {
        let (mut bz, mut k) = (0u16, 0usize);
        while k < 4 {
            if scales[k].z_peak_q5 >= bz {
                (bz, ch) = (scales[k].z_peak_q5, scales[k]);
                copy_taps49(out_taps, &curves[k]);
            }
            k += 1;
        }
        return ch;
    }
    let boost_z = |dst: &mut BandEst, src: &BandEst| {
        let sc = |a: u16, b: u16| imax(i32::from(a), (i32::from(b) * 235) >> 8) as u16;
        dst.z_peak_q5 = sc(dst.z_peak_q5, src.z_peak_q5);
        dst.z_prom_q5 = sc(dst.z_prom_q5, src.z_prom_q5);
    };
    si = ch_i;
    while si > usize::from(ch.z_peak_q5 < 134 && min_si == 1) {
        si -= 1;
        let (win, gs) = (iclamp(i32::from(ch.scale_b), 3, 6), scales[si]);
        if si >= min_si
            && (gs.flags & 1) != 0
            && (i32::from(gs.disp_q8) - i32::from(ch.disp_q8)).abs() <= (win << 8)
        {
            if gs.z_peak_q5 >= 90
                && gs.z_prom_q5 >= 70
                && gs.pkr_q8 >= 38
                && gs.sec_q8 <= 228
                && i32::from(gs.sigma_q8) * 10 < i32::from(ch.sigma_q8) * 9
            {
                (ch, ch_i) = (gs, si);
                copy_taps49(out_taps, &curves[si]);
            }
            continue;
        }
        let c = (i32::from(ch.disp_q8) + 128) >> 8;
        let mut gc = *out_taps;
        b2_cache = false;
        let mut g = corr_raw_band(
            pre,
            bb,
            mask,
            mk(si, false),
            iclamp(c - win, -(ml as i32), ml as i32) as i8,
            iclamp(c + win, -(ml as i32), ml as i32) as i8,
            Some(&mut gc),
        );
        if (g.flags & 1) != 0
            && g.z_peak_q5 >= 90
            && g.z_prom_q5 >= 70
            && g.pkr_q8 >= 38
            && i32::from(g.sigma_q8) * 10 < i32::from(ch.sigma_q8) * 9
        {
            boost_z(&mut g, &ch);
            let mut h = 0usize;
            while h < 2 {
                let s = scales[if h == 0 { anc_i & 3 } else { si }];
                if (s.flags & 1) != 0 && (h == 1 || s.sec_q8 >= 172) && s.sec_q8 > g.sec_q8 {
                    g.sec_q8 = s.sec_q8;
                    if (s.flags & 4) != 0 {
                        (g.alt_d, g.flags) = (s.alt_d, g.flags | 4);
                    }
                }
                h += 1;
            }
            (ch, ch_i) = (g, si);
            copy_taps49(out_taps, &gc);
        }
    }
    si = ch_i + 1;
    while si < 4 {
        let mut cs = scales[si];
        let (sc, sh) = (i32::from(cs.sigma_q8) * 20, i32::from(ch.sigma_q8));
        if (cs.flags & 1) != 0
            && cs.z_peak_q5 >= 106
            && cs.z_prom_q5 >= 70
            && (i32::from(cs.disp_q8) - i32::from(ch.disp_q8)).abs() <= 1_536
            && (sc < sh * 19 || (ch.pkr_q8 < 38 && cs.pkr_q8 >= 46 && sc <= sh * 27))
        {
            boost_z(&mut cs, &ch);
            ch = cs;
            copy_taps49(out_taps, &curves[si]);
        }
        si += 1;
    }
    let (s1, c2, c3) = (scales[1], scales[2], scales[3]);
    let s1_t = (s1.flags & 5) == 5
        && s1.z_peak_q5 >= 134
        && (i32::from(s1.alt_d) - ((i32::from(s1.disp_q8) + 128) >> 8)).abs() >= 3;
    let s1_s = if s1_t { i32::from(s1.sec_q8) } else { 0 };
    let fsec = imax(i32::from(ch.sec_q8), s1_s);
    let cdis = ((c2.flags & 1) != 0
        && c2.z_peak_q5 >= 134
        && (i32::from(c2.disp_q8) - i32::from(ch.disp_q8)).abs() >= 640)
        || ((c3.flags & 1) != 0
            && c3.z_peak_q5 >= 134
            && (i32::from(c3.disp_q8) - i32::from(ch.disp_q8)).abs() >= 768);
    let mut s1_p = false;
    if s1_s >= 176 {
        let b1 = iclamp(24 + ((i32::from(s1.disp_q8) + 128) >> 8), 0, 48) as usize;
        let a1 = iclamp(24 + i32::from(s1.alt_d), 0, 48) as usize;
        let (mut k, hi, mut val) = (b1.min(a1), b1.max(a1), i32::from(s1.best_r_q10));
        while k <= hi {
            val = imin(val, tap_at(&curves[1], k));
            k += 1;
        }
        s1_p = val * 4 < i32::from(s1.best_r_q10);
    }
    let per = fsec >= 184
        && (cdis || (c2.sec_q8 >= 178 && c2.z_peak_q5 >= 120) || ch.sec_q8 >= 196 || s1_p);
    if cdis
        && fsec >= 180
        && (c2.flags & 1) != 0
        && u16::from(c2.sec_q8) + 24 < u16::from(ch.sec_q8)
    {
        ch = c2;
        copy_taps49(out_taps, &curves[2]);
    }
    if per && (ch.flags & 4) == 0 && (s1.flags & 4) != 0 {
        (ch.alt_d, ch.flags) = (s1.alt_d, ch.flags | 4);
        copy_taps49(out_taps, &curves[1]);
    }
    *flags_out = u8::from(per) | (u8::from(b2_cache) << 1);
    ch
}

#[inline(never)]
fn raw_near_cluster(
    pre: &RawPre,
    bb: &mut BandBuf,
    mask: u16,
    mflags: u16,
    roi_dq8: i32,
    sel: &mut (i32, i32, u8),
) -> bool {
    let (mlag, ms, bb_b2, periodic) = (
        (mflags & 0xff) as u8,
        (mflags & 0x100) != 0,
        (mflags & 0x200) != 0,
        (mflags & 0x400) != 0,
    );
    let mk_s = |b: u8, pool: bool, ls2: bool| -> u16 {
        (b as u16) | (u16::from(pool) << 4) | (u16::from(ls2) << 6) | ((mlag as u16) << 8)
    };
    let (tl, b_tile) = (mlag as i8, 1u8 + u8::from(ms));
    if !(bb_b2 && b_tile == 2) {
        prep_bb_rows(pre, bb, mask, b_tile as usize, false);
    }
    let tspec = mk_s(b_tile, false, b_tile >= 2) | 0x0080;
    let tl_lo = iclamp(((roi_dq8 + 128) >> 8) - 4, -(tl as i32), (tl as i32) - 4) as i8;
    const PROBES: [u16; 6] = [0x049, 0x092, 0x124, 0x010, 0x007, 0x1c0];
    let (mut split, mut pmin, mut pmax) = (false, roi_dq8, roi_dq8);
    let (mut col_d, mut col_s, mut col_m) = (roi_dq8, 25_000i32, 0u16);
    #[inline(never)]
    fn probe_ok(pe: &BandEst, zm: u16, pm: u16, pk: u8, sc: u8, sg: u16, md: i32) -> bool {
        (pe.flags & 1) != 0
            && pe.z_peak_q5 >= zm
            && pe.z_prom_q5 >= pm
            && pe.pkr_q8 >= pk
            && pe.sec_q8 < sc
            && pe.sigma_q8 <= sg
            && i32::from(pe.disp_q8) >= md
    }
    let mut ci0 = 0usize;
    while ci0 < 6 {
        let pm = mask & PROBES[ci0];
        if pm != 0 && pm != mask {
            let pe = corr_raw_band(pre, bb, pm, tspec, tl_lo, tl, None);
            if probe_ok(&pe, 88, 0, 36, 255, 65_000, -32_768) {
                let pd = i32::from(pe.disp_q8);
                (pmin, pmax) = (imin(pmin, pd), imax(pmax, pd));
                split |= pd - roi_dq8 >= 448 || pmax - pmin >= 512;
                let ok_c = if ci0 == 3 {
                    probe_ok(&pe, 188, 148, 88, 146, 196, roi_dq8 + 1_088)
                } else {
                    ci0 < 4 && probe_ok(&pe, 150, 126, 62, 168, 420, roi_dq8 + 1_088)
                };
                if !periodic && ok_c && (col_m == 0 || pd > col_d) {
                    (col_d, col_s, col_m) = (pd, i32::from(pe.sigma_q8), pm);
                }
            }
        }
        ci0 += 1;
    }
    let (mut cd, mut cs, mut cw, mut ct, mut cz) =
        ([0i16; 16], [0u16; 16], [0u8; 16], [0u8; 16], [0u16; 16]);
    let (mut nc, mut ti) = (0usize, 0usize);
    while split && ti < 9 {
        if ((mask >> ti) & 1) != 0 {
            let tr = corr_raw_band(pre, bb, 1u16 << ti, tspec, tl_lo, tl, None);
            if probe_ok(&tr, 96, 84, 42, 192, 768, -32_768) {
                let k = nc & 15;
                (cd[k], cs[k], cw[k], ct[k], cz[k]) = (
                    tr.disp_q8,
                    imax(i32::from(tr.sigma_q8), 46) as u16,
                    RAW_TILE_W_Q6[ti],
                    ti as u8,
                    tr.z_peak_q5,
                );
                nc += 1;
            }
        }
        ti += 1;
    }
    sel.2 = nc as u8;
    let mut fg_m = 0u16;
    if nc >= 2 && !periodic {
        let mut i = 1usize;
        while i < nc {
            let mut j = i;
            while j > 0 && cd[j & 15] > cd[(j - 1) & 15] {
                let (a, b) = (j & 15, (j - 1) & 15);
                (cd[a], cd[b]) = (cd[b], cd[a]);
                (cs[a], cs[b]) = (cs[b], cs[a]);
                (cw[a], cw[b]) = (cw[b], cw[a]);
                (ct[a], ct[b]) = (ct[b], ct[a]);
                (cz[a], cz[b]) = (cz[b], cz[a]);
                j -= 1;
            }
            i += 1;
        }
        if i32::from(cd[0]) - i32::from(cd[(nc - 1) & 15]) > 563 {
            let (mut dom_ws, mut dom_d) = (0i32, roi_dq8);
            let (mut cl_md, mut cl_ws, mut cl_sig, mut cl_mk) =
                ([0i32; 16], [0i32; 16], [0i32; 16], [0u16; 16]);
            i = 0;
            while i < nc {
                let ii = i & 15;
                let (seed, tol) = (
                    i32::from(cd[ii]),
                    iclamp((i32::from(cs[ii]) * 666) >> 8, 288, 922),
                );
                let (mut ws, mut ds, mut mk_i, mut j) = (0i32, 0i32, 0u16, 0usize);
                while j < nc {
                    let jj = j & 15;
                    let diff = i32::from(cd[jj]) - seed;
                    if diff.abs() <= tol {
                        let sd = i32::from(cs[jj]);
                        let w = sdiv_pos(i32::from(cw[jj]) << 14, imax((sd * sd) >> 4, 1)).max(1);
                        ws += w;
                        ds += w * diff;
                        mk_i |= 1u16 << (ct[jj] & 15);
                    }
                    j += 1;
                }
                let md = seed + sdiv_nz(ds, ws);
                (cl_md[ii], cl_ws[ii], cl_mk[ii]) = (md, ws, mk_i);
                cl_sig[ii] = imax(
                    sdiv_pos(4_096, isqrt_u32(ws as u32).max(1) as i32),
                    (i32::from(cs[ii]) * 141) >> 8,
                );
                if ws > dom_ws {
                    (dom_ws, dom_d) = (ws, md);
                }
                i += 1;
            }
            i = 0;
            while i < nc {
                let ii = i & 15;
                let (md, ws, mk_i, sg) = (cl_md[ii], cl_ws[ii], cl_mk[ii], cl_sig[ii]);
                let cnt = mk_i.count_ones();
                let ok_fg = (cnt >= 2
                    && md >= dom_d + 1_088
                    && sg <= 384
                    && (cnt >= 3 || ws * 36 >= dom_ws))
                    || (mk_i == 0x010 && cz[ii] >= 164 && cs[ii] <= 210 && md >= dom_d + 1_152);
                if ok_fg && (md - roi_dq8).abs() > 640 {
                    (sel.0, sel.1, fg_m) = (md, sg, mk_i);
                    break;
                }
                i += 1;
            }
        }
    }
    if fg_m == 0 && col_m == 0 && !periodic && ms {
        prep_bb_rows(pre, bb, mask, 4, true);
        let (c_spec, c_lo) = (
            mk_s(4, true, false) | 0x0080,
            iclamp(((roi_dq8 + 128) >> 8) - 2, -(tl as i32), (tl as i32) - 4) as i8,
        );
        let mut k4 = 0usize;
        while k4 < 6 {
            let pm = mask & PROBES[k4];
            if k4 != 3 && pm.count_ones() >= 2 && pm != mask {
                let pe = corr_raw_band(pre, bb, pm, c_spec, c_lo, tl, None);
                let pd = i32::from(pe.disp_q8);
                if probe_ok(&pe, 154, 122, 64, 164, 360, roi_dq8 + 1_152)
                    && (col_m == 0 || pd > col_d)
                {
                    (col_d, col_s, col_m) = (pd, i32::from(pe.sigma_q8), pm);
                }
            }
            k4 += 1;
        }
    }
    if fg_m == 0 && col_m != 0 && (col_m == 0x010 || col_m.count_ones() >= 2) {
        (sel.0, sel.1, fg_m) = (col_d, col_s, col_m);
    }
    if fg_m == 0 {
        return false;
    }
    let cf = (sel.0 + 128) >> 8;
    let rf = corr_raw_band(
        pre,
        bb,
        fg_m,
        mk_s(1, false, false) | 0x8000,
        iclamp(cf - 3, -(tl as i32), tl as i32) as i8,
        iclamp(cf + 3, -(tl as i32), tl as i32) as i8,
        None,
    );
    if (rf.flags & 1) != 0
        && rf.z_peak_q5 >= 120
        && rf.pkr_q8 >= 44
        && (i32::from(rf.disp_q8) - sel.0).abs() <= 640
    {
        (sel.0, sel.1) = (i32::from(rf.disp_q8), imin(sel.1, i32::from(rf.sigma_q8)));
    }
    true
}

/// Pure-integer `#![no_std]` 4-scale `R1 BoxLpRowPool` (`B ∈ {1, 2, 4, 8}`) coherent raw `u16`
/// split-pupil phase-strip pyramid correlator with Bartlett/Kish Studentized `z`, two-channel Knapp-Carter
/// uncertainty, Fisher-z coarse-to-fine gated refinement, `3×3` `B = 1/2 -> B = 4/1` near-cluster
/// bimodal foreground selection, and multi-scale periodic harmonic consistency veto (`0` float /
/// FPU / alloc / `unsafe`).
///
/// Stack & scalar cycle note (`[BENCH-VERIFY]`): uses `~39 KB` of transient stack scratch
/// (`RawPre` `~12.7 KB` + `BandBuf` `~23.8 KB` + `prep_raw_strips` `~2.3 KB`; move `RawPre` /
/// `BandBuf` into caller-owned RW DRAM scratch if the live GR IV RTOS AF task stack has less
/// headroom) and executes in `~1.38–1.39M` scalar Cortex-A7 Thumb-2 instructions (`1.73–1.74 ms`
/// @ 800 MHz `CPI = 1.0`, `2.60–2.61 ms` @ `CPI = 1.5`, gated `<= 3.0 ms` in
/// `scripts/verify_gr4_cave_arm.sh`).
#[inline(never)]
pub fn correlate_raw_phase_strips(
    raw: &PhaseRawStrips,
    subj_mask: u16,
    mode_flags: u8,
) -> RawPyramidEst {
    let mut out = RawPyramidEst::EMPTY;
    out.sat_q8 = raw.sat_q8;
    let in_mask = raw.in_box_mask & 0x01ff;
    if in_mask == 0
        || raw.stack_n == 0
        || raw.rpt_active == 0
        || raw.strip_w < 24
        || (mode_flags & RAW_PYR_BYPASS) != 0
    {
        out.stack_n = raw.stack_n.min(8);
        return out;
    }
    let mut pre = RawPre {
        spl: [[0; 132]; 3],
        spr: [[0; 132]; 3],
        rpl: [[0; 132]; 9],
        rpr: [[0; 132]; 9],
        c3: [[0; 4]; 3],
        ok9: 0,
        ok3: 0,
        sw: 0,
        rw: 0,
        pad: 0,
        rpt_f: 0,
        rpt_a: 0,
    };
    if !prep_raw_strips(raw, &mut pre) {
        return out;
    }
    let mlag = raw.max_lag.clamp(4, 24);
    let ml = mlag as i8;
    let k_q6 = imax(i32::from(raw.k_pd_q6), 64);
    out.lag_step_q2 = ((k_q6 + 8) >> 4) as u16;
    out.max_lag = mlag;
    out.stack_n = raw.stack_n.clamp(1, 8);
    let sm = in_mask & subj_mask;
    let mut mask = if sm != 0 { sm } else { in_mask };
    // Exclude specular-saturated tiles (`>= 37.5%` pixels above `clip_u16`, e.g. streetlamps or
    // blown HDR windows behind an unclipped subject) whenever unclipped ROI tiles remain; if every
    // tile is `>= 90%` saturated, return `EMPTY` so CDAF handles pure highlight saturation cleanly.
    {
        let (rw_c, pad_c, sw_c) = (pre.rw as usize, pre.pad as usize, pre.sw as usize);
        let (mut clean_m, mut part_m, mut ti) = (0u16, 0u16, 0usize);
        while ti < 9 {
            let bit = 1u16 << ti;
            if (mask & bit) != 0 {
                let (ty, tx) = (ti / 3, ti % 3);
                let (x0, x1) = ((tx * rw_c) / 3, ((tx + 1) * rw_c) / 3);
                let cb = &pre.c3[ty];
                let x_end = imin((pad_c + x1) as i32, sw_c as i32) as usize;
                let (mut cc, mut x) = (0usize, pad_c + x0);
                while x < x_end {
                    cc += usize::from(clip_bit(cb, x));
                    x += 1;
                }
                let tw = (x1 - x0).max(1);
                if cc * 8 < tw * 3 {
                    clean_m |= bit;
                }
                if cc * 10 < tw * 9 {
                    part_m |= bit;
                }
            }
            ti += 1;
        }
        mask = if clean_m != 0 {
            clean_m
        } else if part_m != 0 {
            part_m
        } else {
            return out;
        };
    }
    let mut bb = BandBuf {
        fl: [[0; 132]; 9],
        fr: [[0; 132]; 9],
        psl: [[0; 132]; 9],
        psr: [[0; 132]; 9],
        p2l: [[0; 132]; 9],
        p2r: [[0; 132]; 9],
        x0: [0; 9],
        x1: [0; 9],
        rw: [0; 9],
        src: [0; 9],
        row_ix: [0; 9],
        nb: 0,
    };
    let (mut ms_fl, mut scales) = (0u8, [BandEst::EMPTY; 4]);
    let chosen = if (mode_flags & RAW_PYR_MULTISCALE) == 0 {
        corr_raw_band(
            &pre,
            &mut bb,
            mask,
            1 | (u16::from(mlag) << 8) | 0x8000,
            -ml,
            ml,
            Some(&mut out.taps_q10),
        )
    } else {
        raw_multiscale(
            &pre,
            &mut bb,
            mask,
            mlag,
            &mut scales,
            &mut out.taps_q10,
            &mut ms_fl,
        )
    };
    let (periodic, bb_cached_b2) = ((ms_fl & 1) != 0, (ms_fl & 2) != 0);

    // Populate pooled estimate fields in quarter-µm `Q2` (`disp_q8 * k_pd_q6 >> 12`).
    let to_q2 = |dq8: i32| -> i16 { iclamp((dq8 * k_q6 + 2_048) >> 12, -32_000, 32_000) as i16 };
    let roi_dq8 = i32::from(chosen.disp_q8);
    let mut sel_dq8 = roi_dq8;
    let mut sel_sq8 = i32::from(chosen.sigma_q8);
    out.roi_defocus_q2 = to_q2(roi_dq8);
    out.tap_sd_q10 = iclamp(
        sdiv_pos(1_024 << 5, imax(i32::from(chosen.sqn_q5), 16)),
        16,
        1_024,
    ) as u16;
    out.z_peak_q5 = chosen.z_peak_q5;
    out.z_prom_q5 = chosen.z_prom_q5;
    out.pkr_q8 = chosen.pkr_q8;
    out.sec_q8 = if periodic {
        imax(i32::from(chosen.sec_q8), 226) as u8
    } else {
        chosen.sec_q8
    };
    out.selected_b = if (chosen.flags & 1) != 0 {
        chosen.scale_b
    } else {
        0
    };
    let mut flg = (chosen.flags & 3)
        | if (chosen.flags & 4) != 0 { 8 } else { 0 }
        | if periodic { 16 } else { 0 };
    if (chosen.flags & 4) != 0 {
        out.alt_defocus_q2 = to_q2(i32::from(chosen.alt_d) << 8);
    } else if periodic && (scales[0].flags & 4) != 0 {
        out.alt_defocus_q2 = to_q2(i32::from(scales[0].alt_d) << 8);
        flg |= 8;
    }

    // Step 4: `3×3` tile multi-scale near-cluster bimodal foreground-over-background selector (`NC`).
    // Uses `B = 4` (defocus-resilient out to `±24 px`) to detect coherent foreground/background depth
    // splits (including centered portrait/object subjects `{t4, t7}` surrounded by far background),
    // then refines the winning foreground tile mask at `B = 1` with zero background bleed.
    if (mode_flags & RAW_PYR_NEAR_CLUSTER) != 0
        && (flg & 1) != 0
        && chosen.z_peak_q5 >= 96
        && mask.count_ones() >= 2
    {
        let mut sel = (sel_dq8, sel_sq8, 0u8);
        let hit = raw_near_cluster(
            &pre,
            &mut bb,
            mask,
            u16::from(mlag)
                | (u16::from((mode_flags & RAW_PYR_MULTISCALE) != 0) << 8)
                | (u16::from(bb_cached_b2) << 9)
                | (u16::from(periodic) << 10),
            roi_dq8,
            &mut sel,
        );
        out.n_valid_tiles = sel.2;
        if hit {
            (sel_dq8, sel_sq8, out.alt_defocus_q2) = (sel.0, sel.1, out.roi_defocus_q2);
            flg |= 4 | 8;
        }
    }

    out.defocus_q2 = to_q2(sel_dq8);
    out.sigma_q2 = if (flg & 1) != 0 {
        // Pure Knapp-Carter + bias-subtracted curvature measurement `σ_d` (`slew()` and `track()`
        // already fold open-loop calibration-slope uncertainty `sm` and backlash variance `lv`).
        iclamp((sel_sq8 * k_q6 + 2_048) >> 12, 12, 4_000) as u16
    } else {
        4_000
    };
    out.flags = flg;
    out
}

/// 8-byte pure-integer per-shot static controller context.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrontierCtx {
    pub inf_pulse: i16,
    pub max_scan_opt: i16,
    pub s2_lag_q2: u16,
    pub macro_mode: bool,
    pub l1_unlocked: bool,
}

impl FrontierCtx {
    pub const DEFAULT: Self = Self {
        inf_pulse: crate::profiles::ricoh_gr4::INFINITY_POS_STEPS as i16,
        max_scan_opt: (crate::profiles::ricoh_gr4::INFINITY_POS_STEPS + 160) as i16,
        s2_lag_q2: 72,
        macro_mode: false,
        l1_unlocked: true,
    };

    #[cfg(feature = "alloc")]
    pub fn from_controller_ctx(ctx: &FrameControllerContext) -> Self {
        let inf_p = ctx.inf_pulse.clamp(
            crate::profiles::ricoh_gr4::POS_MIN_STEPS,
            crate::profiles::ricoh_gr4::POS_MAX_STEPS,
        );
        let span = if ctx.base.macro_mode { 280 } else { 160 };
        Self {
            inf_pulse: inf_p as i16,
            max_scan_opt: (inf_p + span).min(crate::profiles::ricoh_gr4::POS_MAX_STEPS) as i16,
            s2_lag_q2: (ctx.t_s2_capture_overhead_ms.clamp(0.0, 200.0) * 4.0 + 0.5) as u16,
            macro_mode: ctx.base.macro_mode,
            l1_unlocked: ctx.l1_fast_pdaf_unlocked,
        }
    }
}

const ST_ACQUIRE: u8 = 0;
const ST_FLYBY_MID: u8 = 1;
const ST_VERIFY: u8 = 2;
const ST_SWEEP: u8 = 3;
const SW_FLIPPED: u8 = 1;
const SW_FINE: u8 = 2;
const SW_NOPDAF: u8 = 4;

/// Pure-integer `#![no_std]` Ricoh GR IV (`ricoh_gr4`, `v1.21`) frontier controller (`F1..=F6`).
///
/// Fits inside GR IV `v1.21`'s `AP=6` RO executable caves (`6,932 B / 7,680 B` primary
/// (`<= 7,680 B` primary + `<= 4,784 B` secondary =
/// `11,692 B / 12,464 B` for all 6 C-ABI exports) with `0 B` `.data`, `0 B` `.bss`, `0` VFP/NEON
/// instructions, `0` `__aeabi_*` soft-float/div libcalls, and `0` heap allocations; all mutable
/// state lives in a fixed `380 B` (`align 4`) caller-owned RW DRAM struct.
#[repr(C)]
#[derive(Debug, Clone)]
pub struct FrontierController {
    stage: u8,
    st_a: u8,
    st_b: u8,
    sw_dir: i8,
    /// `b0=has_prev_pdaf, b1=prev_near, b2=kf_init, b3=start_latched, b4=pm_valid, b5=pm_bim, b6=pm_alt, b7=pm_dirty`.
    bits: u8,
    kf_conf_q8: u8,
    subj_conf_q8: u8,
    sweep_len: u8,
    cdaf_pm: u8,
    pre_s1_agree: u8,
    step_count: u8,
    pm_sec_q8: u8,
    cfg: FrontierFixedConfig,
    ctx: FrontierCtx,
    pm_dz_q2: i16,
    pm_sig_q2: i16,
    pm_c_q6: i16,
    pm_alt_q2: i16,
    post_gap_q6: i16,
    subj_tile_mask: u16,
    ref_luma_q14: u16,
    sweep_seed_luma_q14: u16,
    slope_q10: i16,
    slope_info: i16,
    prev_pdaf_opt: i16,
    prev_pdaf_dz_q2: i16,
    prev_pdaf_sig_q2: i16,
    ref_opt: i16,
    start_opt: i16,
    vetoed_opt: i16,
    flyby_opt: i16,
    pre_s1_duty_q2: i16,
    pre_s1_prev_tgt: i16,
    kf_z_q2: i32,
    kf_v_q10: i32,
    kf_t_q2: i32,
    ref_fv_hi: u32,
    ref_fv_lo: u32,
    ref_fv_sd: u32,
    sweep_near: u32,
    sweep_lo0: u32,
    pre_s1_last_q2: i32,
    log_post: [i16; FRONTIER_POST_BINS],
    sweep_hi: [u32; MAX_SWEEP_SAMPLES],
    sweep_p: [i16; MAX_SWEEP_SAMPLES],
}

/// Returns the exact RW DRAM footprint (`bytes`) of one [`FrontierController`] instance.
#[inline]
pub const fn frontier_state_bytes() -> usize {
    core::mem::size_of::<FrontierController>()
}

impl FrontierController {
    /// Zero-FPU bare-metal constructor (safe in `const` and on RTOS without VFP save/restore).
    pub const fn new_fixed(cfg: FrontierFixedConfig) -> Self {
        Self::new_fixed_ctx(cfg, FrontierCtx::DEFAULT)
    }

    #[cfg(feature = "embedded-abi")]
    #[inline(always)]
    fn init_into(
        slot: &mut core::mem::MaybeUninit<Self>,
        cfg: FrontierFixedConfig,
        ctx: FrontierCtx,
    ) {
        const ZCFG: FrontierFixedConfig = FrontierFixedConfig {
            rung: FrontierRung::F1BayesSprt,
            alpha_q8: 0,
            cold_temp: false,
            tune: FrontierTuneQ {
                pooled_c_q6: 0,
                tile_c_q6: 0,
                sprt_lock_q8: 0,
                slew_damp_q8: 0,
                stack_scale_q8: 0,
                kalman_gate_q6: 0,
                kalman_lead_q7: 0,
                fg_ratio_q8: 0,
                periodic_sec_q8: 0,
                sm23_ev_q4: 0,
                flyby_step_p: 0,
                cdaf_prom_q6: 0,
            },
        };
        const ZCTX: FrontierCtx = FrontierCtx {
            inf_pulse: 0,
            max_scan_opt: 0,
            s2_lag_q2: 0,
            l1_unlocked: false,
            macro_mode: false,
        };
        let s = slot.write(Self::zero_raw(ZCFG, ZCTX));
        s.sw_dir = 1;
        s.cdaf_pm = pack_mode(4, 0);
        s.cfg = cfg;
        s.ctx = ctx;
        s.pm_sig_q2 = 1_600;
        s.prev_pdaf_sig_q2 = 1_600;
        s.subj_tile_mask = SubjectHint::ALL_TILES_MASK;
        s.slope_q10 = 1_024;
        s.slope_info = 120;
        s.vetoed_opt = CAVE_NO_VIA;
        s.pre_s1_prev_tgt = CAVE_NO_VIA;
        s.kf_t_q2 = -4_000_000;
        s.ref_fv_sd = 1;
        s.pre_s1_last_q2 = -40_000;
    }

    const fn zero_raw(cfg: FrontierFixedConfig, ctx: FrontierCtx) -> Self {
        Self {
            stage: 0,
            st_a: 0,
            st_b: 0,
            sw_dir: 0,
            bits: 0,
            kf_conf_q8: 0,
            subj_conf_q8: 0,
            sweep_len: 0,
            cdaf_pm: 0,
            pre_s1_agree: 0,
            step_count: 0,
            pm_sec_q8: 0,
            cfg,
            ctx,
            pm_dz_q2: 0,
            pm_sig_q2: 0,
            pm_c_q6: 0,
            pm_alt_q2: 0,
            post_gap_q6: 0,
            subj_tile_mask: 0,
            ref_luma_q14: 0,
            sweep_seed_luma_q14: 0,
            slope_q10: 0,
            slope_info: 0,
            prev_pdaf_opt: 0,
            prev_pdaf_dz_q2: 0,
            prev_pdaf_sig_q2: 0,
            ref_opt: 0,
            start_opt: 0,
            vetoed_opt: 0,
            flyby_opt: 0,
            pre_s1_duty_q2: 0,
            pre_s1_prev_tgt: 0,
            kf_z_q2: 0,
            kf_v_q10: 0,
            kf_t_q2: 0,
            ref_fv_hi: 0,
            ref_fv_lo: 0,
            ref_fv_sd: 0,
            sweep_near: 0,
            sweep_lo0: 0,
            pre_s1_last_q2: 0,
            log_post: [0; FRONTIER_POST_BINS],
            sweep_hi: [0; MAX_SWEEP_SAMPLES],
            sweep_p: [0; MAX_SWEEP_SAMPLES],
        }
    }

    pub const fn new_fixed_ctx(cfg: FrontierFixedConfig, ctx: FrontierCtx) -> Self {
        let mut s = Self::zero_raw(cfg, ctx);
        s.sw_dir = 1;
        s.cdaf_pm = pack_mode(4, 0);
        s.cfg = cfg;
        s.ctx = ctx;
        s.pm_sig_q2 = 1_600;
        s.prev_pdaf_sig_q2 = 1_600;
        s.subj_tile_mask = SubjectHint::ALL_TILES_MASK;
        s.slope_q10 = 1_024;
        s.slope_info = 120;
        s.vetoed_opt = CAVE_NO_VIA;
        s.pre_s1_prev_tgt = CAVE_NO_VIA;
        s.kf_t_q2 = -4_000_000;
        s.ref_fv_sd = 1;
        s.pre_s1_last_q2 = -40_000;
        s
    }

    #[cfg(feature = "alloc")]
    pub const fn new(params: FrontierParams) -> Self {
        Self::new_fixed(params.to_fixed())
    }

    #[inline]
    pub const fn fixed_config(&self) -> FrontierFixedConfig {
        self.cfg
    }

    /// Zero-FPU reset (100% safe `#![no_std]` Rust).
    #[inline(never)]
    pub fn reset_with_ctx(&mut self, ctx: FrontierCtx) {
        *self = Self::new_fixed_ctx(self.cfg, ctx);
    }

    #[inline(always)]
    fn rg(&self) -> u8 {
        self.cfg.rung as u8
    }

    #[inline(always)]
    fn pps(&self) -> u16 {
        if self.cfg.cold_temp {
            crate::profiles::ricoh_gr4::COLD_MAX_SPS
        } else {
            crate::profiles::ricoh_gr4::MAX_SLEW_SPS
        }
    }

    #[inline(always)]
    fn aq(&self) -> i32 {
        i32::from(self.cfg.alpha_q8)
    }

    #[inline(never)]
    fn al(&self, b: i32, d: i32) -> i32 {
        b + ((d * self.aq()) >> 8)
    }

    #[inline(never)]
    fn mal(&self, x: i32, b: i32, d: i32) -> i32 {
        (x * self.al(b, d)) >> 8
    }

    #[inline(never)]
    fn cur_opt(fr: &FrontierFrame<'_>) -> i32 {
        i32::from(fr.commanded_pulse) + if fr.motor_near { 0 } else { NOM_LASH_P }
    }

    #[inline(never)]
    fn dz_opt(&self, co: i32, dz_q2: i32) -> i32 {
        iclamp(
            co + q2_to_pulses(dz_q2),
            i32::from(self.ctx.inf_pulse),
            crate::profiles::ricoh_gr4::POS_MAX_STEPS,
        )
    }

    #[inline(never)]
    fn mcmd(&self, fr: &FrontierFrame<'_>, tgt: i32, op: u8, h7: bool, pm: u8) -> PackedAfCommand {
        self.mcmd_p(fr, tgt, op, u8::from(h7) | 2, self.pps(), pm)
    }

    #[inline(never)]
    fn mcmd_p(
        &self,
        fr: &FrontierFrame<'_>,
        tgt: i32,
        op: u8,
        h7_flank: u8,
        pps: u16,
        pm: u8,
    ) -> PackedAfCommand {
        let (h7, mut pos) = ((h7_flank & 1) != 0, (h7_flank & 2) != 0);
        let (opt, co, cm) = (
            iclamp(
                tgt,
                i32::from(self.ctx.inf_pulse),
                crate::profiles::ricoh_gr4::POS_MAX_STEPS,
            ),
            Self::cur_opt(fr),
            i32::from(fr.commanded_pulse),
        );
        if !h7 {
            pos = opt > co || (opt == co && fr.motor_near);
        }
        let tm = iclamp(
            opt - if pos { 0 } else { NOM_LASH_P },
            crate::profiles::ricoh_gr4::POS_MIN_STEPS,
            crate::profiles::ricoh_gr4::POS_MAX_STEPS,
        );
        let mut via = CAVE_NO_VIA;
        if h7 {
            let s = if pos { 1 } else { -1 };
            if s * (tm - cm) < if fr.motor_near != pos { SEAT_P } else { 0 } {
                let v = iclamp(
                    tm - s * SEAT_P,
                    crate::profiles::ricoh_gr4::POS_MIN_STEPS,
                    crate::profiles::ricoh_gr4::POS_MAX_STEPS,
                );
                if v != tm && v != cm {
                    via = v as i16;
                }
            }
        }
        let pm2 = if pm == pack_mode(mode_to_u8(fr.sensor_mode), fr.svr) {
            PM_NONE_U8
        } else {
            pm
        };
        make_cmd(tm, via, pps, op, pm2)
    }

    #[inline(never)]
    fn sw_tol(&self, ap_q4: u8) -> i32 {
        let ap = imax(i32::from(ap_q4), 45);
        let base = imax(((ap * 91) >> 5) - iclamp((ap - 48) >> 1, 0, 18), 64);
        iclamp(
            (base * self.mal(i32::from(self.cfg.tune.sprt_lock_q8), 328, -148)) >> 8,
            34,
            520,
        )
    }

    #[inline(never)]
    fn subj_ext(fr: &FrontierFrame<'_>) -> i32 {
        let h = fr.subj_height_q8;
        if h >= 8 && (fr.subj_is_head || h < 158) {
            (i32::from(h) * if fr.subj_is_head { 178 } else { 24 }) >> 8
        } else {
            -1
        }
    }

    /// `F5` `0.0-ms` async Core 3 subject-tile mask & weak pinhole-scale prior (zero GT).
    #[inline(never)]
    fn sync_subj(&mut self, fr: &FrontierFrame<'_>, scale: bool) {
        (self.subj_tile_mask, self.subj_conf_q8) = (SubjectHint::ALL_TILES_MASK, 0);
        let cf = fr.subj_conf_q8;
        if self.rg() < 5 || fr.gyro_q8 > 36 || cf < 77 {
            return;
        }
        self.subj_conf_q8 = cf;
        if fr.subj_tile_mask != 0 {
            self.subj_tile_mask = fr.subj_tile_mask;
        }
        // Uncropped pinhole apparent-scale prior (skip cropped person boxes `>= 62%` frame h).
        let ext = if scale { Self::subj_ext(fr) } else { -1 };
        if ext >= 0 {
            for (i, lp) in self.log_post.iter_mut().enumerate() {
                let d = (i as i32) * POST_STEP_P - ext;
                let p = (i32::from(cf) * imin((d * d) >> 6, 128)) >> 11;
                *lp = imax(i32::from(*lp) - p, -2_560) as i16;
            }
        }
    }

    #[inline(always)]
    fn is_vetoed(&self, opt_p: i32) -> bool {
        self.vetoed_opt != CAVE_NO_VIA && (opt_p - i32::from(self.vetoed_opt)).abs() < 6
    }

    /// Shared 49-tap Bayesian log-posterior update (used by both `F1/F2` and `F7` `fuse_phase`).
    #[inline(always)]
    fn fuse_phase_post(
        &mut self,
        fr: &FrontierFrame<'_>,
        zp: &FrontierPhase49,
        step: i32,
        sd: i32,
    ) -> (i32, usize, usize, usize) {
        let (taps_q10, vlo, vhi) = (&zp.taps_q10, zp.valid_lo, zp.valid_hi);
        let (mut pk, mut pki, mut fv, mut lv, mut i) = (-4_096i32, 24usize, 49usize, 0usize, 0);
        while i < 49 {
            if fuse_phase_bit(vlo, vhi, i) {
                if fv == 49 {
                    fv = i;
                }
                lv = i;
                let v = i32::from(taps_q10[i]);
                if v > pk {
                    (pk, pki) = (v, i);
                }
            }
            i += 1;
        }
        let num = (if zp.sec_q8 > 180 { 12 } else { 27 }) << 20;
        let g = iclamp(
            sdiv_pos(num, sd * sd * (1 + (i32::from(fr.blur_q2) >> 6))),
            16,
            896,
        );
        let d1p = sdiv_pos(i32::from(self.slope_q10) * 7_496, step << 8);
        let (mut tq, mut mx, mut mbi, dtq) = (
            6_144 + (i32::from(self.ctx.inf_pulse) - Self::cur_opt(fr)) * d1p,
            -3_000i32,
            0i32,
            POST_STEP_P * d1p,
        );
        let oob = -((g * imax(pk, 0)) >> 11);
        i = 0;
        while i < FRONTIER_POST_BINS {
            let k = (tq >> 8) as usize;
            let dlp = if tq >= 0
                && k < 48
                && fuse_phase_bit(vlo, vhi, k)
                && fuse_phase_bit(vlo, vhi, k + 1)
            {
                let z0 = i32::from(taps_q10[k]);
                (g * (z0 + (((tq & 255) * (i32::from(taps_q10[k + 1]) - z0)) >> 8) - pk)) >> 10
            } else {
                oob
            };
            let nv = iclamp(i32::from(self.log_post[i]) + dlp, -2_560, 0);
            if nv > mx {
                (mx, mbi) = (nv, i as i32);
            }
            self.log_post[i] = nv as i16;
            tq += dtq;
            i += 1;
        }
        self.post_norm(fr.shooting_ap_q4, mx, mbi);
        (pk, pki, fv, lv)
    }

    #[inline(always)]
    fn post_norm(&mut self, ap_q4: u8, mx: i32, mbi: i32) {
        let (rad, mut cat, mut i) = (imax((imax(i32::from(ap_q4), 45) * 23) >> 8, 4), -2_560, 0);
        while i < FRONTIER_POST_BINS {
            let nv = imax(i32::from(self.log_post[i]) - mx, -2_560);
            self.log_post[i] = nv as i16;
            if ((i as i32) - mbi).abs() * POST_STEP_P > rad && nv > cat {
                cat = nv;
            }
            i += 1;
        }
        self.post_gap_q6 = (-cat) as i16;
    }

    /// `F1`/`F2`/`F7` 49-tap `ZafCorrelation` (incl. `+F7` [`RawPyramidEst::to_phase49`])
    /// Bayesian log-posterior update + Bartlett/Kish Studentized gate + periodic/specular veto.
    #[inline(never)]
    fn phase_meta(&self, fr: &FrontierFrame<'_>, mut st: u8) -> (bool, u8, i32) {
        let (mut r, mut c) = (false, 0);
        if let Some(z) = fr.zaf {
            r = self.rg() >= 7 && (z.stacked_slots & PHASE49_FLAG_RAW_PYR) != 0;
            st = (z.stacked_slots & 0x0f).max(1);
            c = imax(
                i32::from(z.pooled_c_q6),
                if r { i32::from(self.pm_c_q6) } else { 0 },
            );
        }
        (r, st, c)
    }

    #[inline(never)]
    fn fuse_phase(&mut self, fr: &FrontierFrame<'_>, zp: &FrontierPhase49) {
        self.pm_sec_q8 = zp.sec_q8;
        let (vlo, vhi, rfl, st) = (
            zp.valid_lo,
            zp.valid_hi,
            zp.stacked_slots & 0xf0,
            zp.stacked_slots & 0x0f,
        );
        let raw = self.rg() >= 7 && (rfl & PHASE49_FLAG_RAW_PYR) != 0;
        let (asym_lim, sat_lim) = if raw { (116, 136) } else { (108, 123) };
        if zp.sat_q8 > 77 || zp.asym_q8 > 82 {
            self.bits |= 0x80;
        }
        if (vlo | vhi) == 0
            || zp.asym_q8 >= asym_lim
            || zp.sat_q8 >= sat_lim
            || (!raw && zp.pooled_c_q6 < 74 && st < 3)
        {
            return;
        }
        let (step, sd, sl, co, pc, ps) = (
            imax(i32::from(zp.lag_step_q2), 4),
            imax(i32::from(zp.tap_sd_q10), 15),
            i32::from(self.slope_q10),
            Self::cur_opt(fr),
            i32::from(zp.pooled_c_q6),
            i32::from(zp.pooled_sig_q2),
        );
        let (pk, pki, fv, lv) = self.fuse_phase_post(fr, zp, step, sd);
        let gate = if raw {
            (rfl & PHASE49_FLAG_RAW_VALID) != 0
                && pc >= self.al(348, 68)
                && ps <= self.al(640, -92)
                && zp.sec_q8 < 238
        } else if pki > fv && pki < lv && pki < 48 && zp.sec_q8 < 236 && ps < self.al(576, -72) {
            let lr = i32::from(zp.taps_q10[pki - 1]) + i32::from(zp.taps_q10[pki + 1]);
            let (m3, pks) = (
                sdiv_pos((4 * pk + 3 * lr) * 45, sd << 2),
                sdiv_pos(pk << 6, sd),
            );
            let (p0, m0) = (self.al(194, 34), self.al(244, 36));
            let disc = if m3 >= 250 && st >= 2 {
                if st >= 4 {
                    154
                } else {
                    194
                }
            } else {
                256
            };
            let cg = (self.mal(i32::from(self.cfg.tune.pooled_c_q6), 200, 56) * disc) >> 8;
            (pc >= cg || (st >= 3 && m3 >= m0 + 18 && pks >= p0 + 4 && zp.sec_q8 < 222))
                && lr * 9 >= pk * 4
                && pk >= self.al(if st >= 3 { 58 } else { 124 }, 38)
                && pks >= p0
                && m3 >= m0
        } else {
            false
        };
        if !gate {
            return;
        }
        let (mut apk, mut ai, mut i) = (imax((pk * 154) >> 8, 168), 49usize, 1usize);
        while i < 48 {
            let v = i32::from(zp.taps_q10[i]);
            if (i as i32 - pki as i32).abs() >= 3
                && v > apk
                && fuse_phase_bit(vlo, vhi, i)
                && v >= i32::from(zp.taps_q10[i - 1])
                && v > i32::from(zp.taps_q10[i + 1])
            {
                (apk, ai) = (v, i);
            }
            i += 1;
        }
        let mut dz = sdiv_pos(i32::from(zp.pooled_dz_q2) << 10, sl);
        let mut near = raw && (rfl & PHASE49_FLAG_RAW_NEAR) != 0;
        if ai < 49 {
            let alt = iclamp(
                sdiv_pos(((ai as i32 - 24) * step) << 10, sl),
                -32_000,
                32_000,
            );
            (self.pm_alt_q2, self.bits) = (alt as i16, self.bits | 0x40);
            if self.is_vetoed(co + q2_to_pulses(dz)) {
                (dz, near) = (alt, false);
            }
        }
        if !near || !self.is_vetoed(co + q2_to_pulses(dz)) {
            self.pm_dz_q2 = iclamp(dz, -32_000, 32_000) as i16;
            self.pm_sig_q2 = iclamp(ps, 12, 32_000) as i16;
            self.pm_c_q6 = imin(pc, 32_000) as i16;
            self.bits |= 0x10 | if near { 0x20 } else { 0 };
        }
    }

    #[inline(never)]
    fn cluster(dzs: &[i16; 16], ws: &[i32; 16], n: usize, c: i32) -> (i32, i32, u8) {
        let (mut sw, mut sd, mut k, mut i) = (0i32, 0i32, 0u8, 0usize);
        while i < n {
            let diff = i32::from(dzs[i & 15]) - c;
            if diff.abs() <= 136 {
                let w = ws[i & 15];
                sw += w;
                sd += w * diff;
                k += 1;
            }
            i += 1;
        }
        (sw, c + sdiv_pos(sd, sw), k)
    }

    /// Fuses 49-tap curve (including `+F7` raw pyramid) with `3×3` foreground cluster + `F2/F5`.
    #[inline(never)]
    fn fuse_pdaf(&mut self, fr: &FrontierFrame<'_>) -> bool {
        self.bits &= 0x0f;
        (
            self.pm_dz_q2,
            self.pm_sig_q2,
            self.pm_c_q6,
            self.pm_alt_q2,
            self.pm_sec_q8,
        ) = (0, 1_600, 0, 0, 0);
        if !fr.pdaf_enabled {
            return false;
        }
        let mut raw_ms = false;
        if let Some(zp) = fr.zaf {
            self.fuse_phase(fr, zp);
            if (self.bits & 0x20) != 0 {
                return true;
            }
            raw_ms = (self.bits & 0x10) != 0 && (zp.stacked_slots & PHASE49_FLAG_RAW_COARSE) != 0;
        }
        let (sl, co, nt) = (
            i32::from(self.slope_q10),
            Self::cur_opt(fr),
            (fr.n_tiles as usize).min(9),
        );
        let (tc, tp, ts) = (
            self.mal(i32::from(self.cfg.tune.tile_c_q6), 228, 50),
            self.al(62, 34),
            self.al(342, -76),
        );
        let has_s = self.subj_tile_mask != SubjectHint::ALL_TILES_MASK && self.subj_conf_q8 >= 77;
        let (mut z_dz, mut z_sig, mut z_pkr, mut z_w) =
            ([0i16; 16], [0i16; 16], [0u8; 16], [0i32; 16]);
        let (mut fgm, mut max_c, mut nz, mut ti) = (0u16, i32::from(self.pm_c_q6), 0usize, 0usize);
        while ti < 9 {
            if ti >= nt {
                break;
            }
            let z = fr.tiles[ti];
            ti += 1;
            if z.flags != 3 || z.hv_q8 < 51 {
                continue;
            }
            let id = (z.zone_id as usize).min(8);
            let (mut dz, mut cm, mut pkr, mut sig, mut cf) = (
                i32::from(z.defocus_q2),
                i32::from(z.contrast_q6),
                i32::from(z.pkr_q8),
                i32::from(z.sigma_q2),
                i32::from(z.conf_q8),
            );
            if let Some(zp) = fr.zaf {
                if self.rg() >= 2 && (zp.stacked_slots & 0x0f) >= 2 {
                    let zc = i32::from(zp.tile_c_q6[id]);
                    if zc > cm && zc >= tc {
                        sig = imin(sdiv_pos(sig * imax(cm, 64), zc), 256);
                        pkr = i32::from(zp.tile_pkr_q8[id]);
                        (dz, cm, cf) = (i32::from(zp.tile_dz_q2[id]), zc, pkr);
                    }
                }
            }
            dz = sdiv_pos(dz << 10, sl);
            if cm >= tc
                && pkr >= tp
                && (cf >= tp + 15 || pkr >= tp + 28)
                && sig <= ts
                && !self.is_vetoed(co + q2_to_pulses(dz))
                && nz < 9
            {
                let on_s = ((self.subj_tile_mask >> id) & 1) != 0;
                let sw = if !has_s {
                    16
                } else if on_s {
                    40
                } else {
                    6
                };
                let num = ((imax(i32::from(z.roi_w_q6), 6) * sw * (102 + pkr)) >> 6)
                    * (102 + i32::from(z.hv_q8));
                (z_dz[nz], z_sig[nz], z_pkr[nz]) = (dz as i16, sig as i16, pkr as u8);
                z_w[nz] = sdiv_pos(num >> 2, ((sig * sig) >> 4) + 36).max(1);
                if pkr >= tp + 18 && cm * 4 >= tc * 5 {
                    fgm |= (1 << nz) | ((u16::from(has_s && on_s)) << 9);
                }
                max_c = imax(max_c, cm);
                nz += 1;
            }
        }
        let pl_ok = (self.bits & 0x10) != 0;
        if nz == 0
            || (nz == 1 && !pl_ok && i32::from(z_pkr[0]) < self.al(124, 34) && fr.zaf.is_some())
            || (has_s && (fgm & 0x200) == 0 && self.subj_tile_mask.count_ones() <= 5 && !pl_ok)
        {
            return pl_ok && !(has_s && nz > 0 && (fgm & 0x200) == 0);
        }
        let (mut bw, mut pm, mut pdz, mut pw, mut bim, sfg) =
            (0i32, 0i32, 0i32, 0i32, false, (fgm & 0x200) != 0);
        let mut pass = 0u8;
        while pass < 2 {
            let wm = ((bw >> 4) * (i32::from(self.cfg.tune.fg_ratio_q8) >> u8::from(sfg))) >> 4;
            let mut i = 0usize;
            while i < nz {
                let j = i & 15;
                let d = i32::from(z_dz[j]);
                if pass == 0 {
                    let (cw, cm, _) = Self::cluster(&z_dz, &z_w, nz, d);
                    if cw > bw {
                        (bw, pw, pm, pdz) = (cw, cw, cm, d);
                    }
                } else if ((fgm >> j) & 1) != 0 && d > pm + 124 {
                    let (cw, cm, cnt) = Self::cluster(&z_dz, &z_w, nz, d);
                    if (cnt >= 2 || sfg)
                        && (cw >= wm || (cnt >= 2 && z_pkr[j] >= 104 && (cnt as usize) * 4 >= nz))
                        && cm > pm + 116
                    {
                        (pdz, pm, pw, bim) = (d, cm, cw, true);
                    }
                }
                i += 1;
            }
            pass += 1;
        }
        let (mut siv, mut wpkr, mut i) = (0i32, 0i32, 0usize);
        while i < nz {
            let j = i & 15;
            if (i32::from(z_dz[j]) - pdz).abs() <= 136 {
                let si = i32::from(z_sig[j]);
                siv += sdiv_pos(65_536, imax((si * si) >> 4, 9));
                wpkr += z_w[j] * i32::from(z_pkr[j]);
            }
            i += 1;
        }
        let mpkr = sdiv_pos(wpkr, pw);
        let mut tsig = iclamp(sdiv_pos(1_024, isqrt_u32(siv as u32) as i32), 12, 380);
        if !bim && pl_ok {
            let (pd, ps) = (i32::from(self.pm_dz_q2), i32::from(self.pm_sig_q2));
            if (pd - pm).abs() <= 128 {
                let (wt, wp) = ((siv >> 4).max(1), sdiv_pos(58_982, imax(ps * ps, 192)));
                pm = sdiv_pos(wt * pm + wp * pd, wt + wp);
                tsig = iclamp(sdiv_pos(256, isqrt_u32((wt + wp) as u32) as i32), 12, 380);
            } else if (raw_ms && (ps < tsig || (fr.ev_q4 <= 24 && nz <= 3)))
                || (fr.ev_q4 <= 13 && nz <= 3 && mpkr < 141)
            {
                (pm, tsig) = (pd, ps);
            }
        }
        let tsec = (if (self.bits & 0x80) != 0 {
            192
        } else {
            imax(220 - mpkr, 0)
        }) as u8;
        self.pm_sec_q8 = self.pm_sec_q8.max(tsec);
        (self.pm_dz_q2, self.pm_sig_q2, self.pm_c_q6) =
            (pm as i16, tsig as i16, imin(max_c, 32_000) as i16);
        self.bits |= 0x10 | (u8::from(bim) << 5);
        true
    }

    /// Online 2-pt phase-slope self-calibration (`F1`) + alpha-beta Kalman axial velocity (`F4`).
    #[inline(never)]
    fn track(&mut self, fr: &FrontierFrame<'_>) {
        let (co, ps, pvs) = (
            Self::cur_opt(fr),
            i32::from(self.pm_sig_q2),
            i32::from(self.prev_pdaf_sig_q2),
        );
        let raw = (i32::from(self.pm_dz_q2) * i32::from(self.slope_q10)) >> 10;
        let (same, dp) = (
            fr.motor_near == ((self.bits & 2) != 0),
            co - i32::from(self.prev_pdaf_opt),
        );
        let ok = self.pm_sec_q8 < 198 && (self.bits & 0x20) == 0;
        if (self.bits & 1) != 0 && ok && self.kf_conf_q8 < 154 {
            let dm = pulses_to_q2(dp);
            if dm.abs() >= if same { 260 } else { 720 } {
                let g = sdiv_nz((i32::from(self.prev_pdaf_dz_q2) - raw) << 10, dm);
                if (g.wrapping_sub(778) as u32) <= 533 {
                    let h2 = (dm >> 2) * (dm >> 2);
                    let nv = ((pvs * pvs + ps * ps) >> 4) + if same { 1 } else { 401 };
                    let (si, inf) = (
                        i32::from(self.slope_info),
                        imin(sdiv_pos(h2, nv + (h2 >> 9)), 450),
                    );
                    self.slope_q10 = iclamp(
                        sdiv_pos(i32::from(self.slope_q10) * si + g * inf, si + inf),
                        870,
                        1_188,
                    ) as i16;
                    self.slope_info = imin(si + inf, 900) as i16;
                }
            }
        }
        if self.rg() >= 4 && ok {
            let z = pulses_to_q2(co - i32::from(self.ctx.inf_pulse)) + i32::from(self.pm_dz_q2);
            let t = (if fr.is_pre_s1_cached {
                0
            } else {
                fr.timestamp_q2
            }) - i32::from(fr.frame_age_q2);
            let dt = t - self.kf_t_q2;
            if (self.bits & 4) == 0 {
                (self.kf_z_q2, self.kf_t_q2, self.bits) = (z, t, self.bits | 4);
            } else if (dt.wrapping_sub(12) as u32) <= 1_268 {
                let m = (dp.abs() * if self.slope_info > 260 { 15 } else { 40 }) >> 4;
                let sz = (isqrt_u32(
                    (ps * ps + pvs * pvs + m * m + if same { 256 } else { 5_440 }) as u32,
                ) as i32)
                    .max(20);
                let (dz, gt) = (z - self.kf_z_q2, i32::from(self.cfg.tune.kalman_gate_q6));
                let (zsc, dzs, v) = (
                    sdiv_pos((dz - ((self.kf_v_q10 * dt) >> 10)).abs() << 6, sz),
                    sdiv_pos(dz.abs() << 6, sz),
                    sdiv_pos(dz << 10, dt),
                );
                let same_v = (v ^ self.kf_v_q10) >= 0;
                let cf = i32::from(self.kf_conf_q8);
                if v.abs() <= 2_253 && zsc >= gt {
                    if ps <= 76 && (zsc >= gt + 92 || (same_v && self.kf_v_q10 != 0)) {
                        self.kf_v_q10 = iclamp((self.kf_v_q10 * 102 + v * 154) >> 8, -1_843, 2_048);
                        self.kf_conf_q8 = imin(cf + sdiv_pos(dz.abs() * 141, sz), 255) as u8;
                    } else {
                        (self.kf_v_q10, self.kf_conf_q8) =
                            (iclamp((v * 115) >> 8, -1_229, 1_434), 64);
                    }
                } else if zsc < 70 && dzs >= gt && ps <= 84 && same_v {
                    self.kf_v_q10 = iclamp((self.kf_v_q10 * 179 + v * 77) >> 8, -1_843, 2_048);
                    self.kf_conf_q8 = imin(cf + 40, 255) as u8;
                } else if dzs < 70 {
                    (self.kf_v_q10, self.kf_conf_q8) =
                        ((self.kf_v_q10 * 90) >> 8, ((cf * 102) >> 8) as u8);
                }
                (self.kf_z_q2, self.kf_t_q2) = (z, t);
            }
        }
        (
            self.prev_pdaf_opt,
            self.prev_pdaf_dz_q2,
            self.prev_pdaf_sig_q2,
        ) = (co as i16, raw as i16, ps as i16);
        self.bits = (self.bits & !2) | 1 | if fr.motor_near { 2 } else { 0 };
    }

    #[inline(never)]
    fn lead(&self, age_q2: u16, dt_q2: i32) -> i32 {
        if self.rg() < 4 || self.kf_conf_q8 < 108 {
            return 0;
        }
        let h = iclamp(
            i32::from(age_q2) + dt_q2 + (i32::from(self.ctx.s2_lag_q2) >> 1),
            0,
            720,
        );
        let g = (i32::from(self.cfg.tune.kalman_lead_q7) * i32::from(self.kf_conf_q8)) >> 7;
        iclamp((((self.kf_v_q10 * h) >> 10) * g) >> 8, -660, 740)
    }

    #[inline(never)]
    fn cdaf(&self, fr: &FrontierFrame<'_>) -> (u32, u32) {
        if self.subj_tile_mask != SubjectHint::ALL_TILES_MASK && fr.cdaf_subj_sd > 0 {
            (fr.cdaf_subj_hi, fr.cdaf_subj_sd)
        } else {
            (fr.cdaf_hi, fr.cdaf_sd)
        }
    }

    #[inline(never)]
    fn veto(&self, fr: &FrontierFrame<'_>) -> bool {
        let mv = (Self::cur_opt(fr) - i32::from(self.ref_opt)).abs();
        if mv < 10 || !fv_ge_q8(self.ref_fv_hi, self.ref_fv_sd, 1_024) {
            return false;
        }
        let (hi, sd) = self.cdaf(fr);
        let rs = push_sw_luma(self.ref_fv_hi, self.ref_luma_q14, fr.cdaf_luma_q14);
        !fv_ge_q8(
            hi.saturating_add(sd.max(self.ref_fv_sd).saturating_mul(5) >> 1),
            rs,
            184,
        ) || (fr.gyro_q8 <= 28
            && i32::from(self.pm_sec_q8) + 6 >= i32::from(self.cfg.tune.periodic_sec_q8)
            && mv >= 14
            && !fv_ge_q8(hi, rs, 317))
    }

    /// `F2` Fisher-info-per-ms EV/contrast-adaptive PDAF mode selector (`c_q6 < 0` => idle LV).
    #[inline(never)]
    fn pdaf_pm(&self, ev_q4: i16, c_q6: i32) -> u8 {
        let (evq, rg) = (i32::from(ev_q4), if c_q6 >= 0 { self.rg() } else { 0 });
        let f2 = rg >= 2;
        if self.ctx.l1_unlocked && c_q6 >= 0 {
            let lc = f2 && c_q6 > 0 && c_q6 < 256;
            let ee = evq
                - if lc {
                    20
                } else if rg >= 7 {
                    -5
                } else {
                    0
                };
            let th = if f2 {
                i32::from(self.cfg.tune.sm23_ev_q4)
            } else {
                51
            };
            if ee >= th || (f2 && ee >= 12) {
                return pack_mode(2 + u8::from(ee >= th), 0);
            }
        }
        let s = if evq
            >= if !f2 {
                16
            } else if rg >= 7 {
                -5
            } else {
                -3
            } {
            0
        } else if evq >= if f2 { -24 } else { -16 } {
            1
        } else if evq >= -45 || (f2 && self.aq() < 140) {
            3
        } else {
            7
        };
        pack_mode(0, s)
    }

    #[inline(never)]
    fn no_pdaf(fr: &FrontierFrame<'_>) -> bool {
        let (mut m, mut i) = (0u8, 0usize);
        while i < 9 {
            if i >= fr.n_tiles as usize {
                break;
            }
            let z = fr.tiles[i];
            if (z.flags & 1) != 0 {
                m |= 1
                    | (u8::from(z.contrast_q6 >= 160 || z.hv_q8 > 2) << 1)
                    | (u8::from(z.hv_q8 >= 56) << 2);
            }
            i += 1;
        }
        m == 0 || (m == 3 && fv_ge_q8(fr.cdaf_hi, fr.cdaf_sd, 896))
    }

    /// Unified phase-driven SPRT lock / `F4` fly-by mid-slew / 1-shot finish / verify command.
    #[inline(never)]
    fn slew(&mut self, fr: &FrontierFrame<'_>, vd: u8) -> PackedAfCommand {
        let (aq, co, init, tol, dz0, sig, sec, kc, psec) = (
            self.aq(),
            Self::cur_opt(fr),
            vd == 0,
            self.sw_tol(fr.shooting_ap_q4),
            i32::from(self.pm_dz_q2),
            i32::from(self.pm_sig_q2),
            self.pm_sec_q8,
            self.kf_conf_q8,
            self.cfg.tune.periodic_sec_q8,
        );
        let (vpm, dt, damp) = if init {
            let m = self.pdaf_pm(fr.ev_q4, i32::from(self.pm_c_q6));
            (
                m,
                (if (m >> 4) == 3 { 60 } else { 96 }) + ((dz0.abs() * 59) >> 10),
                if self.slope_info < 200 {
                    i32::from(self.cfg.tune.slew_damp_q8)
                } else {
                    256
                },
            )
        } else {
            (PM_NONE_U8, if dz0.abs() > tol { 40 } else { 0 }, 256)
        };
        let dz = ((dz0 * damp) >> 8) + self.lead(fr.frame_age_q2, dt);
        let (adz, clean) = (dz.abs(), sec < psec && (self.bits & 0x20) == 0);
        let lock = if !init {
            adz <= self.mal(tol, 269, -38) && (sig * 256 <= tol * 294 || aq < 90)
        } else {
            (clean
                && fr.gyro_q8 <= 20
                && kc < 102
                && aq < 200
                && adz <= self.mal(tol, 243, -42)
                && sig <= self.mal(tol, 230, -34))
                || (sec < 220
                    && kc < 141
                    && adz + self.mal(sig, 166, 230) <= tol
                    && (sig * 2 <= tol || i32::from(self.post_gap_q6) >= self.al(108, 224))
                    && (aq < 230 || (adz + sig) * 256 <= tol * 184))
        };
        if lock {
            return cmd_status(3);
        }
        let tgt = self.dz_opt(co, dz);
        let dp = tgt - co;
        let adp = dp.abs();
        if !init && dp == 0 {
            return cmd_status(3);
        }
        let (sfl, vm) = (dp != 0 && (dp > 0) == fr.motor_near, vpm >> 4);
        let mv = u8::from(aq >= 20) + u8::from(aq >= 90) + u8::from(aq >= 204);
        let fin = if vd >= mv {
            true
        } else if !init {
            adz * 256 <= tol * 614 && !(kc >= 141 && aq >= 102 && vd == 1)
        } else {
            let sm = (adp * if self.slope_info > 260 { 12 } else { 35 }) >> 4;
            let lv = if sfl || aq < 13 || (aq >= 87 && dp < 0) {
                640
            } else {
                4_992
            };
            let psd = isqrt_u32((sig * sig + sm * sm + lv) as u32) as i32;
            let stp = fr.shooting_ap_q4 >= 80;
            clean
                && (kc < 128 || aq < 13)
                && (aq < 204 || stp)
                && (aq < 72 || adp <= if stp { 28 } else { 7 })
                && (if aq < 13 {
                    (psd * 116) >> 8
                } else {
                    self.mal(psd, 256, 272)
                }) <= tol
        };
        if fin {
            return self.mcmd(fr, tgt, 2, !sfl && aq >= 68, PM_NONE_U8);
        }
        if init && self.rg() >= 4 && vm >= 2 && sec < psec && adp >= if vm == 3 { 16 } else { 26 } {
            let ws = adp - iclamp((adp * 72) >> 8, 6, 120);
            if adp - ws >= 5 && ws >= 10 {
                (self.stage, self.flyby_opt) = (ST_FLYBY_MID, tgt as i16);
                return self.mcmd(fr, co + if dp > 0 { ws } else { -ws }, 25, false, vpm);
            }
        }
        (self.stage, self.st_a) = (ST_VERIFY, vd + 1);
        self.mcmd(fr, tgt, 1, !sfl && aq >= 215 && vd + 1 >= mv, vpm)
    }

    // =========================================================================
    // `F3` EV-adaptive 400/200/100/60/30/15 Hz fly-by Lorentzian CDAF engine
    // =========================================================================

    #[inline(never)]
    fn sw_cmd(
        &mut self,
        fr: &FrontierFrame<'_>,
        tgt: i32,
        dir: i8,
        drops: u8,
        sf: u8,
    ) -> PackedAfCommand {
        (self.stage, self.sw_dir, self.st_a, self.st_b) = (ST_SWEEP, dir, drops, sf);
        let (f3, evq, m, cap) = (
            (sf & SW_FINE) == 0 && self.rg() >= 3,
            i32::from(fr.ev_q4),
            self.cdaf_pm,
            self.pps(),
        );
        let pps = if !f3 || evq < 24 {
            crate::profiles::ricoh_gr4::SCAN_SPS
        } else if (m >> 4) >= 3 && evq >= 64 {
            cap
        } else {
            2_000
        };
        let op = 9 | (u8::from(f3 && evq >= 19 && (m & 15) == 0) << 4);
        self.mcmd_p(fr, tgt, op, 0, pps.min(cap), m)
    }

    #[inline(never)]
    fn push_sw(&mut self, fr: &FrontierFrame<'_>) {
        // Always use full-ROI CDAF across both `start_sw` seed `idx=0` and `step_sw` `idx>=1`.
        let idx = self.sweep_len as usize;
        if idx == 0 {
            self.sweep_lo0 = fr.cdaf_lo;
        } else if idx == 1 && self.sweep_seed_luma_q14 > 0 {
            let (sl0, l) = (self.sweep_seed_luma_q14, fr.cdaf_luma_q14);
            self.sweep_hi[0] = push_sw_luma(self.sweep_hi[0], sl0, l);
            self.sweep_lo0 = push_sw_luma(self.sweep_lo0, sl0, l);
            self.sweep_seed_luma_q14 = 0;
        }
        if idx < MAX_SWEEP_SAMPLES {
            (self.sweep_hi[idx], self.sweep_p[idx]) = (fr.cdaf_hi, Self::cur_opt(fr) as i16);
            let b = 1u32 << idx;
            self.sweep_near = if fr.motor_near {
                self.sweep_near | b
            } else {
                self.sweep_near & !b
            };
            self.sweep_len = (idx + 1) as u8;
        }
    }

    #[inline(never)]
    fn start_sw(&mut self, fr: &FrontierFrame<'_>, nopdaf: bool) -> PackedAfCommand {
        (self.sweep_len, self.sweep_seed_luma_q14) = (0, 0);
        let (evq, rg) = (i32::from(fr.ev_q4), self.rg());
        let f3 = rg >= 3;
        let low =
            rg >= 7 && evq >= 36 && fr.cdaf_sd > 0 && !fv_ge_q8(fr.cdaf_hi, fr.cdaf_sd, 3_072);
        let evs = evq - if low { 32 } else { 0 };
        self.cdaf_pm = if evs >= 82 {
            pack_mode(4, 0)
        } else if evs >= 22 && (self.ctx.l1_unlocked || !f3) {
            pack_mode(2 + u8::from(evs >= 50), 0)
        } else if f3 {
            pack_mode(
                0,
                if evs >= -6 {
                    0
                } else if evs >= -35 {
                    1
                } else {
                    3
                },
            )
        } else {
            pack_mode(1, u8::from(evs < -8))
        };
        if fr.gyro_q8 <= 26 && (!fr.is_pre_s1_cached || (f3 && fr.cdaf_luma_q14 >= 256)) {
            self.push_sw(fr);
            self.sweep_seed_luma_q14 = fr.cdaf_luma_q14;
        }
        let (co, inf) = (Self::cur_opt(fr), i32::from(self.ctx.inf_pulse));
        let mx = iclamp(
            i32::from(self.ctx.max_scan_opt),
            co + 16,
            crate::profiles::ricoh_gr4::POS_MAX_STEPS,
        );
        let mut dir: i8 = if co - inf <= 22 || mx + inf < 2 * co {
            1
        } else {
            -1
        };
        if !nopdaf && self.subj_conf_q8 >= 154 && co - inf > 12 && mx - co > 12 {
            let dp = inf + Self::subj_ext(fr) - co;
            if dp >= -co + inf && dp.abs() >= 10 {
                dir = if dp >= 0 { 1 } else { -1 };
            }
        }
        let st = if f3 {
            i32::from(self.cfg.tune.flyby_step_p)
        } else {
            36
        };
        let mut nxt = iclamp(co + i32::from(dir) * st, inf, mx);
        if (nxt - co).abs() < 4 {
            dir = -dir;
            nxt = iclamp(co + i32::from(dir) * st, inf, mx);
        }
        self.sw_cmd(fr, nxt, dir, 0, if nopdaf { SW_NOPDAF } else { 0 })
    }

    #[inline(never)]
    fn step_sw(&mut self, fr: &FrontierFrame<'_>) -> PackedAfCommand {
        let (dir, mut drops, sf, f3) = (self.sw_dir, self.st_a, self.st_b, self.rg() >= 3);
        let (fine, flp) = ((sf & SW_FINE) != 0, (sf & SW_FLIPPED) != 0);
        if (sf & SW_NOPDAF) == 0
            && fr.pdaf_enabled
            && self.vetoed_opt == CAVE_NO_VIA
            && self.fuse_pdaf(fr)
            && self.pm_sec_q8 < self.cfg.tune.periodic_sec_q8
            && self.pm_sig_q2 <= 96
            && i32::from(self.pm_c_q6) * 5 >= i32::from(self.cfg.tune.pooled_c_q6) * 6
        {
            self.track(fr);
            return self.slew(fr, 1);
        }
        self.push_sw(fr);
        let (hi, sd) = (fr.cdaf_hi, fr.cdaf_sd);
        let (n, co, inf) = (
            (self.sweep_len as usize).min(MAX_SWEEP_SAMPLES),
            Self::cur_opt(fr),
            i32::from(self.ctx.inf_pulse),
        );
        let mx = iclamp(
            i32::from(self.ctx.max_scan_opt),
            i32::from(self.start_opt) + 28,
            crate::profiles::ricoh_gr4::POS_MAX_STEPS,
        );
        let (mut bhi, mut flr, mut bi, mut i) = (0u32, u32::MAX, 0usize, 0usize);
        while i < n {
            let v = self.sweep_hi[i & 31];
            if v > bhi {
                (bhi, bi) = (v, i);
            }
            if v < flr {
                flr = v;
            }
            i += 1;
        }
        let wsh = 32u32
            .saturating_sub((bhi | sd | (fr.cdaf_lo >> 2)).leading_zeros())
            .saturating_sub(14);
        let f7_sw = self.rg() >= 7;
        let (mut esd, mut wsq, mut wn) = (imax((sd >> wsh) as i32, 1), 0i32, 0i32);
        i = 1;
        while i < n {
            if i + 2 <= bi || i >= bi + 3 {
                let d = ((self.sweep_hi[i & 31] >> wsh) as i32)
                    - ((self.sweep_hi[(i - 1) & 31] >> wsh) as i32);
                wsq += (d * d) >> 1;
                wn += 1;
            }
            i += 1;
        }
        if wn >= 2 {
            esd = imax(esd, isqrt_u32(sdiv_pos(wsq, wn) as u32) as i32);
        }
        let (bh, fl, hc, lc, h0) = (
            (bhi >> wsh) as i32,
            if n >= 2 { (flr >> wsh) as i32 } else { 0 },
            (hi >> wsh) as i32,
            (fr.cdaf_lo >> wsh) as i32,
            (self.sweep_hi[0] >> wsh) as i32,
        );
        let (net, bs, sp) = (
            imax(bh - fl, 0),
            i32::from(self.cfg.tune.flyby_step_p),
            i32::from(self.sweep_p[0]),
        );
        if !fine
            && net < esd * 3
            && ((fr.ev_q4 <= 3 && n >= 7) || (f7_sw && fr.ev_q4 <= 8 && fr.timestamp_q2 >= 2_280))
        {
            return cmd_status(4);
        }
        if f3 && !flp && !fine && n == 2 {
            let (s0, s1) = (h0 + ((self.sweep_lo0 >> 2) >> wsh) as i32, hc + (lc >> 2));
            if (h0 >= esd * 3 && (hc + esd) * 10 < h0 * 9)
                || (hc <= h0 && s0 * 2 >= esd * 9 && (s1 + esd) * 14 < s0 * 13)
            {
                let alt = iclamp(sp - i32::from(dir) * bs, inf, mx);
                if (alt - sp).abs() >= 6 {
                    return self.sw_cmd(fr, alt, -dir, 0, sf | SW_FLIPPED);
                }
            }
        }
        let prom = self.mal(i32::from(self.cfg.tune.cdaf_prom_q6), 228, 102) << 2;
        let (drop, ncur) = (bh - hc, imax(hc - fl, 0));
        if bi + 1 == n {
            drops = 0;
        } else if (net << 8) >= esd * ((prom * 218) >> 8)
            && drop * 10 >= esd * 21
            && drop * 9 >= net * 2
            && drop * 7 >= bh
        {
            drops += 1;
        }
        let need = 2 - u8::from(
            f3 && !fine
                && bi > 0
                && self.aq() < 160
                && (net << 8) >= esd * (prom * 2)
                && ncur * 2 < net
                && hc * 5 < bh * 3,
        );
        let step = if fine {
            9
        } else if !f3 {
            36
        } else if net >= esd * 4 && ncur * 2 >= net {
            imax((bs * 23) >> 5, 8)
        } else if net < esd * 3 || (drops == 0 && hc * 7 < lc) {
            imin((bs * 25) >> 4, 24)
        } else {
            bs
        };
        let dmax = if dir > 0 && bi + 1 == n && n >= 2 && net >= esd * 2 && hc * 10 >= h0 * 11 {
            crate::profiles::ricoh_gr4::POS_MAX_STEPS
        } else {
            mx
        };
        let nxt = iclamp(co + i32::from(dir) * step, inf, dmax);
        let (rail, f7f) = ((nxt - co).abs() < 3, f7_sw && fr.ev_q4 >= 8);
        let low = (net << 8) < esd * prom;
        if !flp
            && !fine
            && drops < need
            && (f7f || n + 4 < MAX_SWEEP_SAMPLES)
            && (rail || (f7f && n + 2 >= MAX_SWEEP_SAMPLES && low))
        {
            let alt = iclamp(sp - i32::from(dir) * step, inf, mx);
            if (alt - co).abs() >= 6 && alt != sp {
                if f7f && bi != 0 && low {
                    self.sweep_len = 1;
                }
                return self.sw_cmd(fr, alt, -dir, 0, sf | SW_FLIPPED);
            }
        }
        if drops < need && !rail && n + 2 < MAX_SWEEP_SAMPLES {
            return self.sw_cmd(fr, nxt, dir, drops, sf);
        }
        let e = u8::from(bi == 0 || bi + 1 == n);
        if (bi + 1 == n && !fine)
            || (net << 8) < esd * (prom << e)
            || (net << 8) < bh * self.al(108 + 60 * i32::from(e), 38)
        {
            return cmd_status(4);
        }
        let (xm, pfl) = (
            i32::from(self.sweep_p[bi & 31]) * 4,
            (self.sweep_near >> bi) & 1,
        );
        let (mut yl, mut yr, mut u0, mut u2) = (0i32, 0i32, -999i32, 999i32);
        i = 0;
        while i < n {
            let dx = i32::from(self.sweep_p[i]) * 4 - xm;
            if ((self.sweep_near >> i) & 1) == pfl && dx.abs() >= 12 && dx.abs() <= 152 {
                let y = imax((self.sweep_hi[i] >> wsh) as i32 - fl, imax(net >> 4, 1));
                if dx < 0 && dx > u0 {
                    (u0, yl) = (dx, y);
                } else if dx > 0 && dx < u2 {
                    (u2, yr) = (dx, y);
                }
            }
            i += 1;
        }
        let mut pf = xm;
        if yl > 0 && yr > 0 && net > 0 {
            #[inline(never)]
            fn sw_cmd_ld(net: i32, y: i32) -> i32 {
                sdiv_pos((net - y) << 8, y)
            }
            let (d0, d2) = (sw_cmd_ld(net, yl), sw_cmd_ld(net, yr));
            let den = 2 * (u2 * d0 - u0 * d2);
            if den.abs() >= 4 {
                pf += iclamp(sdiv_nz(u2 * u2 * d0 - u0 * u0 * d2, den), u0 >> 1, u2 >> 1);
            }
        }
        let fit = (pf + 2) >> 2;
        if !f3 && !fine && n + 4 <= MAX_SWEEP_SAMPLES {
            self.sweep_len = 0;
            return self.sw_cmd(fr, fit - 12, 1, 0, sf | SW_FLIPPED | SW_FINE);
        }
        self.mcmd_p(fr, fit, 2, 1 | ((pfl as u8) << 1), self.pps(), PM_NONE_U8)
    }

    // =========================================================================
    // Public zero-alloc, zero-FPU bare-metal RTOS RO-cave entrypoints
    // =========================================================================

    #[inline]
    pub const fn subj_tile_mask(&self) -> u16 {
        self.subj_tile_mask
    }

    pub fn observe_pre_s1_fixed(&mut self, fr: &FrontierFrame<'_>) -> PackedAfCommand {
        let (sm9, pre) = (
            matches!(fr.sensor_mode, SensorReadoutMode::Sm9Lv60),
            self.cfg.rung.has_f6(),
        );
        if !sm9 || fr.gyro_q8 > if pre { 14 } else { 26 } || (!pre && self.rg() < 4) {
            if pre {
                (self.pre_s1_agree, self.pre_s1_prev_tgt) = (0, CAVE_NO_VIA);
            }
            return cmd_status(4);
        }
        // Enforce `PRE_TRIGGER_MIN_STABLE_MS` (`100 ms` = 6 × `16.675 ms` stationary `SM=9` slots)
        // and release the `10 s` rolling duty bucket once a full silent `10 s` window has elapsed.
        let mut stable = 0u8;
        if pre {
            stable = self
                .pre_s1_agree
                .saturating_add(fr.svr.saturating_add(1).min(8));
            self.pre_s1_agree = stable;
            let dt = fr.timestamp_q2.saturating_sub(self.pre_s1_last_q2);
            if self.pre_s1_duty_q2 > 0 && dt >= PRE_S1_DUTY_WIN_Q2 {
                self.pre_s1_duty_q2 = 0;
            }
            if dt < PRE_S1_PERIOD_Q2 {
                return cmd_status(4);
            }
        }
        self.sync_subj(fr, false);
        let ok = self.fuse_pdaf(fr);
        if ok && (self.bits & 0x20) == 0 && self.pm_sec_q8 < 180 && self.pm_sig_q2 <= 128 {
            self.track(fr);
        }
        if !pre {
            return cmd_status(4);
        }
        let co = Self::cur_opt(fr);
        let tgt = self.dz_opt(
            co,
            i32::from(self.pm_dz_q2) + self.lead(fr.frame_age_q2, 112),
        );
        if !ok
            || i32::from(self.pm_c_q6) * 8 < i32::from(self.cfg.tune.pooled_c_q6) * 9
            || self.pm_sig_q2 > 168
            || self.pm_sec_q8 >= 200
            || (tgt - co).abs() < PRE_TRIGGER_DEADBAND_STEPS
        {
            self.pre_s1_prev_tgt = CAVE_NO_VIA;
            return cmd_status(4);
        }
        let ok2 = (self.pre_s1_prev_tgt != CAVE_NO_VIA
            && (tgt - i32::from(self.pre_s1_prev_tgt)).abs() <= 8)
            || (self.pm_sig_q2 <= 68 && self.pm_sec_q8 < 176)
            || (self.phase_meta(fr, 1).1 >= 2 && self.pm_sig_q2 <= 92);
        self.pre_s1_prev_tgt = tgt as i16;
        if stable < PRE_S1_STABLE_SLOTS || !ok2 {
            return cmd_status(4);
        }
        let cmd = self.mcmd(fr, tgt, 1, true, PM_NONE_U8);
        let (cm, tm, vp) = (
            i32::from(fr.commanded_pulse),
            i32::from(cmd.target_pulse()),
            i32::from(cmd.via_pulse()),
        );
        let hv = vp != i32::from(CAVE_NO_VIA);
        let mdp = if hv {
            (vp - cm).abs() + (tm - vp).abs()
        } else {
            (tm - cm).abs()
        };
        let tq =
            (1 + i32::from(hv)) * SETTLE_RAMP_Q2 + sdiv_pos(mdp * 4_000, i32::from(cmd.max_pps()));
        if mdp < PRE_TRIGGER_DEADBAND_STEPS
            || i32::from(self.pre_s1_duty_q2) + tq > PRE_S1_MAX_DUTY_Q2
        {
            return cmd_status(4);
        }
        self.pre_s1_duty_q2 += tq as i16;
        (self.pre_s1_last_q2, self.pre_s1_agree, self.pre_s1_prev_tgt) =
            (fr.timestamp_q2, 0, CAVE_NO_VIA);
        let mut i = 0usize;
        while i < FRONTIER_POST_BINS {
            self.log_post[i] = ((i32::from(self.log_post[i]) * 3) >> 3) as i16;
            i += 1;
        }
        cmd
    }

    pub fn on_s1_fixed(&mut self, cached_lv: Option<&FrontierFrame<'_>>) -> PackedAfCommand {
        (self.stage, self.st_a, self.st_b) = (ST_ACQUIRE, 0, 0);
        let Some(fr) = cached_lv else {
            return cmd_wait(PM_NONE_U8, 1);
        };
        self.latch(fr);
        let lim = if fr.ev_q4 >= 32 {
            168
        } else if fr.ev_q4 >= -16 {
            340
        } else {
            1_240
        };
        if fr.gyro_q8 <= 31 && fr.frame_age_q2 <= lim {
            return self.step_acq(fr, true);
        }
        let w = if self.rg() >= 2 && fr.ev_q4 >= i16::from(self.cfg.tune.sm23_ev_q4) {
            self.pdaf_pm(fr.ev_q4, 512)
        } else {
            PM_NONE_U8
        };
        cmd_wait(w, 1)
    }

    pub fn step_fixed(&mut self, fr: &FrontierFrame<'_>) -> PackedAfCommand {
        self.step_count = self.step_count.saturating_add(1);
        self.latch(fr);
        if self.step_count > 36 {
            cmd_status(4)
        } else if self.stage == ST_ACQUIRE {
            self.step_acq(fr, false)
        } else if self.stage == ST_SWEEP {
            self.step_sw(fr)
        } else {
            self.sync_subj(fr, false);
            self.step_ver(fr)
        }
    }

    #[inline(always)]
    fn latch(&mut self, fr: &FrontierFrame<'_>) {
        if (self.bits & 8) == 0 {
            (self.start_opt, self.bits) = (Self::cur_opt(fr) as i16, self.bits | 8);
        }
    }

    #[inline(never)]
    fn step_acq(&mut self, fr: &FrontierFrame<'_>, at_s1: bool) -> PackedAfCommand {
        let (w1, sb, sv, co) = (self.st_a + 1, self.st_b, fr.svr, Self::cur_opt(fr));
        self.sync_subj(fr, at_s1);
        if self.ref_fv_hi == 0 {
            (self.ref_fv_hi, self.ref_fv_sd) = self.cdaf(fr);
            (self.ref_fv_lo, self.ref_luma_q14, self.ref_opt) =
                (fr.cdaf_lo, fr.cdaf_luma_q14, co as i16);
        }
        if Self::no_pdaf(fr) {
            return self.start_sw(fr, true);
        }
        let (evq, aq, f2s, ok) = (
            i32::from(fr.ev_q4),
            self.aq(),
            self.rg() >= 2 && fr.gyro_q8 < 26,
            self.fuse_pdaf(fr),
        );
        let (f7, cst, pc) = self.phase_meta(fr, 1);
        if f2s {
            let cap = 1
                + u8::from(evq <= -20 && aq >= 48)
                + u8::from(evq <= -32 && aq >= 120)
                + ((aq + 12) >> 5) as u8;
            let lim = if evq > 56 {
                2
            } else if evq > 8 {
                4
            } else if sv >= 7 {
                if f7 {
                    1 + (((aq + 16) * 15) >> 10) as u8
                } else {
                    5
                }
            } else if sv >= 3 {
                if f7 {
                    2 + (imax(aq - 8, 0) >> 6) as u8
                } else {
                    7
                }
            } else {
                8
            };
            let (mst, n_obs) = (cap.min(lim), if sv >= 3 { w1 } else { cst });
            if n_obs < mst && (w1 < mst || (f7 && cst > 1)) {
                let want = if !ok {
                    !(f7 && n_obs >= 2 && pc < self.al(186, -20))
                        && (evq <= 45 || (pc >= 80 && evq <= 120))
                } else if evq <= if f7 { 4 } else { 13 }
                    && i32::from(self.pm_sig_q2) > self.al(if f7 { 128 } else { 120 }, -36)
                {
                    let tc = if f7 {
                        self.al(456, 120)
                    } else {
                        self.mal(
                            (i32::from(self.cfg.tune.pooled_c_q6)
                                * i32::from(self.cfg.tune.stack_scale_q8))
                                >> 8,
                            269,
                            97,
                        )
                    };
                    i32::from(self.pm_c_q6) < tc
                } else {
                    false
                };
                if want {
                    let spm = self.pdaf_pm(fr.ev_q4, pc);
                    let sw = evq < -6 && sv < 3 && spm != pack_mode(mode_to_u8(fr.sensor_mode), sv);
                    self.st_a = w1;
                    return cmd_wait(if sw { spm } else { PM_NONE_U8 }, 1);
                }
            }
        }
        if ok {
            self.track(fr);
            return self.slew(fr, 0);
        }
        if f2s
            && evq <= 10
            && aq >= 56
            && matches!(fr.sensor_mode, SensorReadoutMode::Sm9Lv60)
            && (sb & 3) < 2
        {
            let ns = (sv << 1) | 1;
            if ns <= 3
                || (ns == 7
                    && evq <= -24
                    && (evq >= if f7 { -54 } else { -68 }
                        || (pc >= if f7 { 156 } else { 56 } && (!f7 || aq >= 96))))
            {
                (self.st_a, self.st_b) = (0, sb + 1);
                return cmd_wait(pack_mode(0, ns), 1);
            }
        }
        if (sb & 4) == 0
            && evq >= -53
            && (evq < -8 || fv_ge_q8(self.ref_fv_lo, self.ref_fv_sd, 563))
        {
            let inf = i32::from(self.ctx.inf_pulse);
            let rel = co - inf;
            let jr = if self.ctx.macro_mode && rel < 120 {
                128
            } else if rel > 78 {
                26
            } else if evq >= -13 && rel < 48 {
                92
            } else {
                rel
            };
            if (jr - rel).abs() >= 24 {
                (self.st_a, self.st_b) = (0, 6);
                return self.mcmd(
                    fr,
                    inf + jr,
                    1,
                    false,
                    if evq >= 8 {
                        self.pdaf_pm(fr.ev_q4, 384)
                    } else {
                        PM_NONE_U8
                    },
                );
            }
        }
        if evq <= -19
            || (f7
                && sv >= 3
                && (self.bits & 0x80) == 0
                && !fv_ge_q8(self.ref_fv_hi, self.ref_fv_sd, 2_048))
        {
            cmd_status(4)
        } else {
            self.start_sw(fr, false)
        }
    }

    #[inline(never)]
    fn step_ver(&mut self, fr: &FrontierFrame<'_>) -> PackedAfCommand {
        let (vd, co, evq, sv, aq, f2, ok) = (
            self.st_a,
            Self::cur_opt(fr),
            i32::from(fr.ev_q4),
            fr.svr,
            self.aq(),
            self.rg() >= 2,
            self.fuse_pdaf(fr),
        );
        let (f7, cst, _) = self.phase_meta(fr, 8);
        if self.stage == ST_FLYBY_MID {
            let mok = ok && self.pm_sec_q8 < 200;
            let goal = if mok {
                self.track(fr);
                self.dz_opt(
                    co,
                    i32::from(self.pm_dz_q2) + self.lead(fr.frame_age_q2, 32),
                )
            } else {
                i32::from(self.flyby_opt)
            };
            let (dp, sig) = (goal - co, i32::from(self.pm_sig_q2));
            let same = (dp >= 0 && fr.motor_near) || (dp <= 0 && !fr.motor_near);
            if same
                && mok
                && self.pm_sec_q8
                    < self
                        .cfg
                        .tune
                        .periodic_sec_q8
                        .min(if self.rg() >= 7 { 176 } else { 148 })
                && !self.veto(fr)
                && dp.abs() <= 50
                && self.mal(sig, 212, 168) <= self.sw_tol(fr.shooting_ap_q4)
                && (aq < 204 || (dp.abs() <= 24 && sig <= 24))
            {
                return self.mcmd(fr, goal, 2, false, PM_NONE_U8);
            }
            (self.stage, self.st_a) = (ST_VERIFY, 1);
            return self.mcmd(
                fr,
                goal,
                1,
                !same,
                self.pdaf_pm(fr.ev_q4, i32::from(self.pm_c_q6)),
            );
        }
        self.st_a = vd + 1;
        if ok && (self.bits & 0x20) == 0 && self.vetoed_opt == CAVE_NO_VIA && self.veto(fr) {
            self.vetoed_opt = co as i16;
            return if (self.bits & 0x40) != 0 && self.pm_alt_q2.abs() >= 96 && vd <= 1 {
                self.mcmd(
                    fr,
                    self.dz_opt(co, i32::from(self.pm_alt_q2)),
                    1,
                    true,
                    PM_NONE_U8,
                )
            } else {
                self.start_sw(fr, false)
            };
        }
        if !ok {
            if vd <= 1 && !matches!(fr.sensor_mode, SensorReadoutMode::Sm9Lv60) {
                return cmd_wait(self.pdaf_pm(fr.ev_q4, -1), 1);
            }
            let more = if !f7 {
                cst < 3
            } else if sv >= 7 {
                evq <= -24
            } else {
                cst < (4 << u8::from(sv >= 3))
            };
            if f2 && evq <= 8 && vd <= 1 + u8::from(f7 && sv <= 3) && more {
                return cmd_wait(
                    PM_NONE_U8,
                    if f7 && sv >= 3 {
                        1
                    } else {
                        2 + u8::from(evq <= -19 && aq >= 102)
                    },
                );
            }
            if let Some(zp) = fr.zaf {
                let z0 = (2 * i32::from(zp.taps_q10[24])
                    + i32::from(zp.taps_q10[23])
                    + i32::from(zp.taps_q10[25]))
                    >> 2;
                if evq <= 6
                    && ((zp.valid_lo >> 23) & 7) == 7
                    && zp.sec_q8 < 210
                    && z0 >= imax(i32::from(zp.tap_sd_q10), 15) * 3
                    && (zp.pooled_c_q6 >= 108 || cst >= 4)
                {
                    let pdz = i32::from(zp.pooled_dz_q2);
                    if pdz.abs() <= 272 && zp.pooled_sig_q2 <= 204 {
                        let g = self.dz_opt(co, sdiv_pos(pdz << 10, i32::from(self.slope_q10)));
                        if (g - co).abs() >= 2 {
                            return self.mcmd(fr, g, 2, true, PM_NONE_U8);
                        }
                    }
                    return cmd_status(3);
                }
            }
            let (hi, sd) = self.cdaf(fr);
            let rs = push_sw_luma(self.ref_fv_hi, self.ref_luma_q14, fr.cdaf_luma_q14);
            return if fv_ge_q8(hi, sd, 1_792) && fv_ge_q8(hi, rs, 358) {
                cmd_status(3)
            } else if evq >= 3 && vd <= 2 {
                self.start_sw(fr, false)
            } else {
                cmd_status(4)
            };
        }
        if f2
            && evq <= -10
            && aq >= 88
            && vd <= 1
            && self.pm_sig_q2 > 34
            && cst < if f7 { 4 } else { 3 }
        {
            return cmd_wait(
                PM_NONE_U8,
                if f7 && sv >= 3 {
                    1
                } else {
                    2 + u8::from(aq >= 180 && self.pm_sig_q2 > 52)
                },
            );
        }
        self.track(fr);
        self.slew(fr, vd)
    }

    /// Pure read-only `F5` Core 3 subject-tile mask for `fr` (`0` state/`log_post` mutation).
    #[inline]
    pub fn subj_mask_for(&self, fr: &FrontierFrame<'_>) -> u16 {
        if self.rg() >= 5 && fr.gyro_q8 <= 36 && fr.subj_conf_q8 >= 77 && fr.subj_tile_mask != 0 {
            fr.subj_tile_mask
        } else {
            SubjectHint::ALL_TILES_MASK
        }
    }

    /// Evaluates `+F7` multi-scale raw pyramid and upgrades `zaf` via the exact C-ABI helper
    /// [`upgrade_phase_with_raw`] (`&self` only — zero `log_post` mutation, 100% parity with
    /// `af_frontier_raw_pyramid`; no-op on `F1..F6` or non-PDAF frames).
    #[inline]
    pub fn upgrade_phase_with_raw(
        &self,
        fr: &FrontierFrame<'_>,
        raw: Option<&PhaseRawStrips>,
        base: Option<&FrontierPhase49>,
    ) -> Option<FrontierPhase49> {
        if self.rg() < 7 || !fr.pdaf_enabled || Self::no_pdaf(fr) {
            return None;
        }
        let rw = raw?;
        Some(upgrade_phase_with_raw(
            rw,
            base,
            self.subj_mask_for(fr),
            RAW_PYR_FULL,
        ))
    }

    pub fn observe_pre_s1_frame(&mut self, fr: &FrontierFrame<'_>) -> Option<PreTriggerMotorCmd> {
        let c = self.observe_pre_s1_fixed(fr);
        ((c.op() & 7) == 1).then(|| PreTriggerMotorCmd {
            via_pulse: (c.via_pulse() != CAVE_NO_VIA).then_some(i32::from(c.via_pulse())),
            target_pulse: i32::from(c.target_pulse()),
            max_pps: c.max_pps(),
        })
    }

    #[inline]
    pub fn on_s1_frame(&mut self, cached_lv: Option<&FrontierFrame<'_>>) -> FrameAfCommand {
        self.on_s1_fixed(cached_lv).to_af_command()
    }

    #[inline]
    pub fn step_frame(&mut self, fr: &FrontierFrame<'_>) -> FrameAfCommand {
        self.step_fixed(fr).to_af_command()
    }
}

// =============================================================================
// Host/simulator adapter (`#[cfg(feature = "alloc")]` — excluded from cave)
// =============================================================================

#[cfg(feature = "alloc")]
#[inline]
fn to_fv_u32(v: f64) -> u32 {
    if v.is_finite() && v > 0.0 {
        (v * CDAF_FV_SCALE + 0.5).clamp(0.0, u32::MAX as f64) as u32
    } else {
        0
    }
}

#[cfg(feature = "alloc")]
#[inline]
fn to_q2_i16(um: f64) -> i16 {
    if um.is_finite() {
        (um * 4.0).round().clamp(-32_000.0, 32_000.0) as i16
    } else {
        0
    }
}

#[cfg(feature = "alloc")]
#[inline]
fn to_q2_u16(um: f64) -> u16 {
    if um.is_finite() && um > 0.0 {
        (um * 4.0 + 0.5).clamp(0.0, 65_000.0) as u16
    } else {
        0
    }
}

#[cfg(feature = "alloc")]
#[inline]
fn to_q6_u16(x: f64) -> u16 {
    if x.is_finite() && x > 0.0 {
        (x * 64.0 + 0.5).clamp(0.0, 65_000.0) as u16
    } else {
        0
    }
}

#[cfg(feature = "alloc")]
#[inline]
fn to_q8_u8(x: f64) -> u8 {
    if x.is_finite() && x > 0.0 {
        (x * 256.0 + 0.5).clamp(0.0, 255.0) as u8
    } else {
        0
    }
}

#[cfg(feature = "alloc")]
impl FrontierPhase49 {
    /// Quantizes an observable [`crate::readout::PhaseCorrProfile49`] into pure-integer cave format.
    pub fn from_profile(zp: &crate::readout::PhaseCorrProfile49) -> Self {
        let mut taps_q10 = [0i16; PHASE_CORR_TAPS];
        for (d, &s) in taps_q10.iter_mut().zip(zp.taps.iter()) {
            *d = ((s as f64) * 1_024.0).round().clamp(-4_096.0, 32_000.0) as i16;
        }
        let mut tile_dz_q2 = [0i16; 9];
        let mut tile_c_q6 = [0u16; 9];
        let mut tile_pkr_q8 = [0u8; 9];
        for i in 0..9 {
            tile_dz_q2[i] = to_q2_i16(zp.tile_defocus_um[i] as f64);
            tile_c_q6[i] = to_q6_u16(zp.tile_contrast[i] as f64);
            tile_pkr_q8[i] = to_q8_u8(zp.tile_pkr[i] as f64);
        }
        Self {
            taps_q10,
            valid_lo: zp.valid_mask as u32,
            valid_hi: (zp.valid_mask >> 32) as u32,
            tap_sd_q10: ((zp.tap_noise_sigma as f64) * 1_024.0 + 0.5).clamp(1.0, 65_000.0) as u16,
            lag_step_q2: to_q2_u16(zp.lag_step_um as f64),
            pooled_dz_q2: to_q2_i16(zp.pooled_defocus_um as f64),
            pooled_sig_q2: to_q2_u16(zp.pooled_sigma_um as f64),
            pooled_c_q6: to_q6_u16(zp.pooled_contrast as f64),
            sec_q8: to_q8_u8(zp.secondary_peak_ratio as f64),
            sat_q8: to_q8_u8(zp.sat_fraction as f64),
            asym_q8: to_q8_u8(zp.lr_asymmetry as f64),
            stacked_slots: zp.stacked_slots.min(8),
            tile_dz_q2,
            tile_c_q6,
            tile_pkr_q8,
        }
    }
}

#[cfg(feature = "alloc")]
impl<'a> FrontierFrame<'a> {
    /// Converts a host [`crate::readout::AfFrameObs`] into a pure-integer [`FrontierFrame`] using
    /// strictly observable ISP statistics (zero ground-truth or hidden tolerance access).
    pub fn from_obs(frame: &crate::readout::AfFrameObs, zaf: Option<&'a FrontierPhase49>) -> Self {
        let omega = frame.obs.gyro_rad_s[0].hypot(frame.obs.gyro_rad_s[1]);
        let mut tiles = [FrontierTile::ZERO; 9];
        let nt = frame.obs.pdaf_zones.len().min(9);
        for (dst, z) in tiles.iter_mut().zip(frame.obs.pdaf_zones.iter().take(nt)) {
            *dst = FrontierTile {
                defocus_q2: to_q2_i16(z.phase_defocus_um),
                sigma_q2: to_q2_u16(z.sigma_um).max(1),
                contrast_q6: to_q6_u16(z.contrast_l.min(z.contrast_r)),
                pkr_q8: to_q8_u8(z.pkr),
                conf_q8: to_q8_u8(z.confidence),
                hv_q8: to_q8_u8(z.hv_ratio),
                roi_w_q6: (z.roi_weight.clamp(0.0, 3.9) * 64.0 + 0.5) as u8,
                zone_id: z.zone_id,
                flags: u8::from(z.in_pdaf_region) | (u8::from(z.clipped_fraction < 0.30) << 1),
            };
        }

        let (subj_tile_mask, subj_conf_q8, subj_height_q8, subj_is_head) = if let Some(sp) =
            frame.subject_prior.as_ref()
        {
            let c_q8 = (sp.confidence.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let h_q8 = ((sp.bbox_norm[3] - sp.bbox_norm[1]).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            // `SubjectHint::tile_mask_3x3()` already intersects full-frame `bbox_norm` and
            // `anchor_norm` directly against `sp.roi_bbox_norm` (never double-normalize).
            let mut sp_gate = *sp;
            if sp_gate.confidence >= 0.38 && sp_gate.confidence < SubjectHint::MIN_CONFIDENCE {
                sp_gate.confidence = SubjectHint::MIN_CONFIDENCE;
            }
            let m = sp_gate.tile_mask_3x3();
            (
                if m == 0 {
                    SubjectHint::ALL_TILES_MASK
                } else {
                    m
                },
                c_q8,
                h_q8,
                sp.kind == SubjectKind::Head,
            )
        } else {
            (SubjectHint::ALL_TILES_MASK, 0, 0, false)
        };

        let c = &frame.obs.cdaf;
        let (hi64, sd64) =
            crate::ladder::extract_cdaf_fv(&frame.obs, true, SubjectHint::ALL_TILES_MASK);
        let lo64 = (c.fv_lo - 0.5 * c.noise_floor_est.max(0.0)).max(0.0);
        let (cdaf_subj_hi, cdaf_subj_sd) = if subj_tile_mask != SubjectHint::ALL_TILES_MASK {
            let (sh, ssd) = crate::ladder::extract_cdaf_fv(&frame.obs, true, subj_tile_mask);
            (to_fv_u32(sh), to_fv_u32(ssd).max(1))
        } else {
            (0, 0)
        };
        Self {
            timestamp_q2: (frame.obs.timestamp_ms.clamp(-1e6, 1e6) * 4.0).round() as i32,
            cdaf_hi: to_fv_u32(hi64),
            cdaf_lo: to_fv_u32(lo64),
            cdaf_sd: to_fv_u32(sd64).max(1),
            cdaf_subj_hi,
            cdaf_subj_sd,
            frame_age_q2: to_q2_u16(frame.frame_age_ms),
            cdaf_luma_q14: (c.luma.clamp(0.0, 3.9) * 16_384.0 + 0.5) as u16,
            commanded_pulse: frame.obs.commanded_pulse.clamp(-2_000, 4_000) as i16,
            ev_q4: (frame.obs.ev.clamp(-16.0, 32.0) * 16.0).round() as i16,
            gyro_q8: (omega.clamp(0.0, 200.0) * 256.0 + 0.5) as u16,
            blur_q2: to_q2_u16(frame.in_motion_blur_um),
            subj_tile_mask,
            shooting_ap_q4: (frame.shooting_aperture_f.clamp(2.8, 15.9) * 16.0 + 0.5) as u8,
            n_tiles: nt as u8,
            motor_near: frame.obs.motor_dir == MotorDir::Near,
            sensor_mode: frame.sensor_mode,
            svr: frame.svr,
            pdaf_enabled: frame.pdaf_enabled,
            is_pre_s1_cached: frame.is_pre_s1_cached,
            subj_conf_q8,
            subj_height_q8,
            subj_is_head,
            tiles,
            zaf,
        }
    }
}

#[cfg(feature = "alloc")]
impl crate::readout::FrameAfController for FrontierController {
    fn name(&self) -> &str {
        self.cfg.rung.id()
    }

    fn supports_l1_fast_pdaf(&self) -> bool {
        true
    }

    fn phase_strip_stack_cap(&self) -> u8 {
        if self.cfg.rung.has_f2() {
            PHASE_WAVE_RING_SLOTS as u8
        } else {
            1
        }
    }

    fn supports_direct_s2_handoff(&self) -> bool {
        self.cfg.rung.has_f2()
    }

    fn uses_core3_subject_prior(&self) -> bool {
        self.cfg.rung.has_f5()
    }

    fn supports_pre_s1_mode0(&self) -> bool {
        self.cfg.rung.has_f6()
    }

    fn uses_phase_raw_strips(&self) -> bool {
        self.cfg.rung.has_f7()
    }

    fn reset(&mut self, ctx: &FrameControllerContext) {
        self.reset_with_ctx(FrontierCtx::from_controller_ctx(ctx));
    }

    fn observe_pre_s1(&mut self, obs: &crate::readout::AfFrameObs) -> Option<PreTriggerMotorCmd> {
        let mut zaf = obs.zaf_profile.as_ref().map(FrontierPhase49::from_profile);
        let probe = FrontierFrame::from_obs(obs, None);
        if let Some(rz) = self.upgrade_phase_with_raw(&probe, obs.zaf_raw.as_deref(), zaf.as_ref())
        {
            zaf = Some(rz);
        }
        self.observe_pre_s1_frame(&FrontierFrame {
            zaf: zaf.as_ref(),
            ..probe
        })
    }

    fn on_s1(&mut self, cached_lv: Option<&crate::readout::AfFrameObs>) -> FrameAfCommand {
        let Some(o) = cached_lv else {
            return self.on_s1_frame(None);
        };
        let mut zaf = o.zaf_profile.as_ref().map(FrontierPhase49::from_profile);
        let probe = FrontierFrame::from_obs(o, None);
        if let Some(rz) = self.upgrade_phase_with_raw(&probe, o.zaf_raw.as_deref(), zaf.as_ref()) {
            zaf = Some(rz);
        }
        self.on_s1_frame(Some(&FrontierFrame {
            zaf: zaf.as_ref(),
            ..probe
        }))
    }

    fn step(&mut self, obs: &crate::readout::AfFrameObs) -> FrameAfCommand {
        let mut zaf = obs.zaf_profile.as_ref().map(FrontierPhase49::from_profile);
        let probe = FrontierFrame::from_obs(obs, None);
        if let Some(rz) = self.upgrade_phase_with_raw(&probe, obs.zaf_raw.as_deref(), zaf.as_ref())
        {
            zaf = Some(rz);
        }
        self.step_frame(&FrontierFrame {
            zaf: zaf.as_ref(),
            ..probe
        })
    }
}

// =============================================================================
// Additive `embedded-abi` C-ABI exports (100% safe `#![no_std]` Rust, `0` unsafe,
// `0` FPU/soft-float/div, `0` RW globals, `0` heap; verified in CI by
// `scripts/verify_gr4_cave_arm.sh` against the GR IV `v1.21` AP=6 RO cave budget)
// =============================================================================

/// Canonical `+F7` raw-strip -> [`FrontierPhase49`] upgrade shared 1:1 between
/// [`FrontierController::upgrade_phase_with_raw`] and `af_frontier_raw_pyramid`: enforces the
/// observable saturation/asymmetry bypass (`sat_q8 >= 136 || asym_q8 >= 116`), runs
/// [`correlate_raw_phase_strips`], and falls back to a clean PDSP `base` profile when the raw
/// pyramid stays sub-threshold without periodic/bimodal ambiguity (`0` float/FPU/alloc/`unsafe`).
#[inline(always)]
fn upgrade_phase49_into<'a>(
    raw: &PhaseRawStrips,
    base: Option<&FrontierPhase49>,
    subj_mask: u16,
    mode_flags: u8,
    out: &'a mut core::mem::MaybeUninit<FrontierPhase49>,
) -> &'a mut FrontierPhase49 {
    let bypass = matches!(base, Some(zp) if zp.sat_q8 >= 136 || zp.asym_q8 >= 116);
    let est = correlate_raw_phase_strips(
        raw,
        subj_mask,
        if bypass { RAW_PYR_BYPASS } else { mode_flags },
    );
    to_phase49_into(&est, base, !bypass, out)
}

#[inline]
pub fn upgrade_phase_with_raw(
    raw: &PhaseRawStrips,
    base: Option<&FrontierPhase49>,
    subj_mask: u16,
    mode_flags: u8,
) -> FrontierPhase49 {
    let mut slot = core::mem::MaybeUninit::uninit();
    *upgrade_phase49_into(raw, base, subj_mask, mode_flags, &mut slot)
}

#[cfg(feature = "embedded-abi")]
mod embedded_abi {
    #![allow(unsafe_code)]
    #![deny(improper_ctypes_definitions)]

    use super::{
        frontier_state_bytes, upgrade_phase49_into, FrontierController, FrontierCtx,
        FrontierFixedConfig, FrontierFrame, FrontierPhase49, PackedAfCommand,
    };
    use crate::readout::{
        decode_vision_seqlock_q16, PhaseRawStrips, VisionPriorQ16, VisionSeqlockRead,
    };

    /// Initializes a caller-owned `380 B` [`FrontierController`] RW DRAM instance safely
    /// without assuming initialized input memory (`MaybeUninit` is `#[repr(transparent)]`,
    /// wire-identical to `*mut FrontierController`, `0` `unsafe`).
    #[no_mangle]
    pub extern "C" fn af_frontier_init(
        st: &mut core::mem::MaybeUninit<FrontierController>,
        cfg: &FrontierFixedConfig,
        ctx: &FrontierCtx,
    ) {
        FrontierController::init_into(st, *cfg, *ctx);
    }

    /// Runs one opt-in gyro-gated Mode-0 pre-S1 (`F6`) tick and returns an `8 B` `r0:r1` command.
    #[no_mangle]
    pub extern "C" fn af_frontier_pre_trigger(
        st: &mut FrontierController,
        fr: &FrontierFrame<'_>,
    ) -> PackedAfCommand {
        st.observe_pre_s1_fixed(fr)
    }

    /// Handles S1 half-press with an optional cached pre-S1 LV frame (`NULL` -> `None`).
    #[no_mangle]
    pub extern "C" fn af_frontier_on_trigger(
        st: &mut FrontierController,
        cached_lv: Option<&FrontierFrame<'_>>,
    ) -> PackedAfCommand {
        st.on_s1_fixed(cached_lv)
    }

    /// Runs one post-S1 VD control step and returns an `8 B` `r0:r1` [`PackedAfCommand`].
    #[no_mangle]
    pub extern "C" fn af_frontier_step(
        st: &mut FrontierController,
        fr: &FrontierFrame<'_>,
    ) -> PackedAfCommand {
        st.step_fixed(fr)
    }

    /// Non-blocking `<= 2`-retry Core 3 seqlock decoder (`0` = ok, `1..=5` = fallback).
    #[no_mangle]
    pub extern "C" fn af_frontier_seqlock(
        attempts: &[VisionSeqlockRead; 2],
        n_attempts: u8,
        cur_frame_id: u32,
        min_score_q15: u16,
        fast_pan: bool,
        roi_q16: &[u16; 4],
        out: &mut VisionPriorQ16,
    ) -> u8 {
        let slice = &attempts[..usize::from(n_attempts.min(2))];
        match decode_vision_seqlock_q16(slice, cur_frame_id, min_score_q15, fast_pan, *roi_q16) {
            Ok(p) => {
                *out = p;
                0
            }
            Err(fb) => (fb as u8) + 1,
        }
    }

    /// Returns `sizeof(FrontierController)` (`380 B`, `align 4`).
    #[no_mangle]
    pub extern "C" fn af_frontier_state_bytes() -> u32 {
        frontier_state_bytes() as u32
    }

    /// Runs standalone `+F7` 4-scale `R1 BoxLpRowPool` (`B ∈ {1,2,4,8}`, `K <= 8`) coherent raw
    /// `u16` split-pupil phase-strip pyramid upgrade ([`upgrade_phase_with_raw`]: `sat/asym` bypass,
    /// multi-scale ZNCC + Knapp-Carter `σ_d` + `3×3` near-cluster bimodal selection, and clean
    /// sub-threshold PDSP `base` fallback) into caller-owned uninit-safe `out` for direct
    /// consumption by `af_frontier_{pre_trigger,on_trigger,step}` (`0` float/FPU/alloc/`unsafe`; links
    /// standalone `<= 12,800 B` read-only extension segment; transient stack
    /// scratch `~39 KB` `[BENCH-VERIFY]`).
    #[no_mangle]
    pub extern "C" fn af_frontier_raw_pyramid(
        raw: &PhaseRawStrips,
        base: Option<&FrontierPhase49>,
        subj_mask: u16,
        mode_flags: u8,
        out: &mut core::mem::MaybeUninit<FrontierPhase49>,
    ) {
        let _ = upgrade_phase49_into(raw, base, subj_mask, mode_flags, out);
    }

    /// Resets pure-integer `Q16` CDAF/wobble scan state while preserving the 2.0 s thermal bucket.
    #[no_mangle]
    pub extern "C" fn af_cdaf_q16_reset(
        st: &mut crate::whole_system::cdaf_q16::CdafQ16State,
        seated_dir: u8,
        max_shoulder_steps: u16,
    ) {
        st.reset_scan(seated_dir, max_shoulder_steps);
    }

    /// Feeds one contrast-AF scan sample through the pure-integer `Q16` spike/flank/fall kernel.
    #[no_mangle]
    pub extern "C" fn af_cdaf_q16_observe(
        st: &mut crate::whole_system::cdaf_q16::CdafQ16State,
        sample: &crate::whole_system::cdaf_q16::CdafQ16Sample,
    ) -> u32 {
        st.observe_scan(sample)
    }

    /// Evaluates pure-integer `Q16` AF-C/wobble stationary & seated-flank backlash hysteresis.
    #[no_mangle]
    pub extern "C" fn af_cdaf_q16_should_retrigger(
        st: &mut crate::whole_system::cdaf_q16::CdafQ16State,
        error_q16: i32,
        params: &crate::whole_system::cdaf_q16::DeadbandQ16Params,
    ) -> u32 {
        u32::from(st.should_retrigger(error_q16, params))
    }

    /// Computes active or stationary pure-integer `Q16` deadband.
    #[no_mangle]
    pub extern "C" fn af_cdaf_q16_deadband(
        params: &crate::whole_system::cdaf_q16::DeadbandQ16Params,
    ) -> u32 {
        if params.tracking_motion != 0 {
            crate::whole_system::cdaf_q16::tracking_deadband_q16(params)
        } else {
            crate::whole_system::cdaf_q16::stationary_deadband_q16(params)
        }
    }

    /// Checks (and optionally commits) a slew against the 2.0 s `75%` thermal-pacing bucket.
    #[no_mangle]
    pub extern "C" fn af_cdaf_q16_thermal_check(
        st: &mut crate::whole_system::cdaf_q16::CdafQ16State,
        now_ms: u32,
        drive_ms: u32,
        commit: u32,
    ) -> u32 {
        u32::from(st.thermal_check(now_ms, drive_ms, commit != 0))
    }
}

/// Camera-agnostic [`crate::readout::FrameAfController`] adapter driving the zero-FP/zero-heap
/// [`FrontierController`] under any validated [`crate::CameraProfile`].
///
/// Maps any profile's full optical stroke `[infinity_pos_steps, pos_max_steps]`, nominal
/// `µm/step` travel, directional backlash flank (skipping `NOM_LASH_P` offsets and `MoveVia`
/// reversals entirely on near-zero-backlash VCM/linear/piezo actuators, and scaling seating margin
/// to `nominal_backlash_steps + 5` on geared steppers), slew/scan/cold velocities, aperture DoF,
/// [`crate::PhaseDetectSpec::None`] contrast-only gating, [`crate::ImuSpec::present`] gating, and
/// [`crate::OperatingMode::LowPower`] pre-trigger suppression onto the fixed-point reference grid,
/// while preserving exact bit-identical pass-through on [`crate::profiles::RICOH_GR4`].
#[cfg(feature = "alloc")]
#[derive(Debug, Clone)]
pub struct ProfileFrontierController {
    inner: FrontierController,
    profile: crate::CameraProfile,
    low_power: bool,
    ambient_temp_c: Option<f64>,
    last_outer_cmd: i32,
    last_inner_cmd: i32,
    last_motor_near: bool,
}

#[cfg(feature = "alloc")]
impl ProfileFrontierController {
    const REF_INF_P: i32 = crate::profiles::ricoh_gr4::INFINITY_POS_STEPS;
    const REF_MAX_P: i32 = crate::profiles::ricoh_gr4::POS_MAX_STEPS;
    const REF_MIN_P: i32 = crate::profiles::ricoh_gr4::POS_MIN_STEPS;
    const REF_SPAN_P: f64 = (Self::REF_MAX_P - Self::REF_INF_P) as f64;
    const REF_UM_PER_STEP: f64 = crate::profiles::ricoh_gr4::UM_PER_STEP;
    const REF_MAX_SPS: u16 = crate::profiles::ricoh_gr4::MAX_SLEW_SPS;
    const REF_SCAN_SPS: u16 = crate::profiles::ricoh_gr4::SCAN_SPS;
    const REF_COLD_SPS: u16 = crate::profiles::ricoh_gr4::COLD_MAX_SPS;

    pub fn new(profile: &crate::CameraProfile, cfg: FrontierParams) -> Self {
        Self {
            inner: FrontierController::new(cfg),
            profile: *profile,
            low_power: false,
            ambient_temp_c: None,
            last_outer_cmd: profile.actuator().home_pos_steps,
            last_inner_cmd: crate::profiles::RICOH_GR4.lens.actuator.home_pos_steps,
            last_motor_near: true,
        }
    }

    /// Sets ambient temperature (`°C`) for cold-temperature velocity derating on `self.profile`.
    pub fn with_ambient_temp_c(mut self, temp_c: f64) -> Self {
        self.ambient_temp_c = temp_c.is_finite().then_some(temp_c);
        self.inner.cfg.cold_temp = self
            .ambient_temp_c
            .is_some_and(|t| t <= self.profile.actuator().cold_derate_below_c);
        self
    }

    pub fn for_profile(profile: &crate::CameraProfile) -> Self {
        Self::for_mode(profile, crate::OperatingMode::Balanced)
    }

    pub fn for_mode(profile: &crate::CameraProfile, mode: crate::OperatingMode) -> Self {
        Self::for_knob(profile, crate::OperatingKnob::from_mode(mode))
    }

    pub fn for_knob(profile: &crate::CameraProfile, knob: crate::OperatingKnob) -> Self {
        let q = knob.quality_weight.clamp(0.0, 1.0);
        // `LowPower` strictly suppresses opt-in pre-S1 motor drive (`F6PreS1Mode0`).
        let rung = if profile.phase_detect().is_present() {
            FrontierRung::F7RawPyramid
        } else {
            FrontierRung::F5VisionPrior
        };
        let mut s = Self::new(profile, FrontierParams::from_alpha(rung, q));
        s.low_power = knob.low_power;
        s
    }

    /// Returns `true` when `self.profile` shares `RICOH_GR4`'s exact kinematic and optical chart,
    /// enabling zero-rounding bit-identical pass-through.
    #[inline]
    fn is_ref_kinematics(&self) -> bool {
        self.profile.lens == crate::profiles::RICOH_GR4.lens
    }

    /// Outer optical steps per inner reference step (`span_outer / 530.0`).
    #[inline]
    fn step_scale(&self) -> f64 {
        let act = self.profile.actuator();
        let span = (act.pos_max_steps - act.infinity_pos_steps).max(1) as f64;
        span / Self::REF_SPAN_P
    }

    /// Defocus multiplier mapping outer `µm` into inner `µm` so `inner::q2_to_pulses` moves by the
    /// exact scaled equivalent of `dz_um / profile.nominal_um_per_step()`.
    #[inline]
    fn um_to_inner(&self) -> f64 {
        let um_p = self.profile.nominal_um_per_step().max(1e-3);
        Self::REF_UM_PER_STEP / (um_p * self.step_scale())
    }

    /// Effective outer backlash in steps (`0` when `!requires_anti_backlash()`).
    #[inline]
    fn outer_lash_steps(&self) -> i32 {
        let act = self.profile.actuator();
        if act.requires_anti_backlash() {
            act.nominal_backlash_steps_i32().max(0)
        } else {
            0
        }
    }

    /// Maps an outer optical position (`steps`) onto the inner reference optical stroke.
    #[inline]
    fn outer_opt_to_inner(&self, opt_outer: i32) -> i32 {
        let act = self.profile.actuator();
        let rel = (opt_outer - act.infinity_pos_steps) as f64;
        let inner = Self::REF_INF_P + (rel / self.step_scale()).round() as i32;
        inner.clamp(Self::REF_MIN_P + NOM_LASH_P, Self::REF_MAX_P)
    }

    /// Maps an inner reference optical position (`steps`) back onto `[infinity_pos_steps, pos_max_steps]`.
    #[inline]
    fn inner_opt_to_outer(&self, opt_inner: i32) -> i32 {
        let act = self.profile.actuator();
        let rel = (opt_inner - Self::REF_INF_P) as f64;
        let outer = act.infinity_pos_steps + (rel * self.step_scale()).round() as i32;
        outer.clamp(act.infinity_pos_steps, act.pos_max_steps)
    }

    /// Scales inner velocity (`sps`) to `self.profile.actuator()` with ambient temperature derating.
    fn map_velocity_sps(&self, inner_sps: u16) -> u16 {
        let act = self.profile.actuator();
        let max_t = act.max_velocity_at_temp_sps(self.ambient_temp_c).max(1);
        let is_cold = self
            .ambient_temp_c
            .is_some_and(|t| t <= act.cold_derate_below_c);
        if inner_sps >= Self::REF_MAX_SPS || (is_cold && inner_sps >= Self::REF_COLD_SPS) {
            max_t
        } else if inner_sps == Self::REF_SCAN_SPS {
            act.scan_velocity_sps.clamp(1, max_t)
        } else {
            let frac = f64::from(inner_sps) / f64::from(Self::REF_MAX_SPS);
            ((frac * f64::from(max_t)).round() as i32).clamp(1, i32::from(max_t)) as u16
        }
    }

    /// Translates an inner motor move `(via_inner, tm_inner, seated_hint)` into outer profile
    /// actuator steps `(via_outer, tm_outer)` using `self.profile.actuator()`'s exact flank offset
    /// (`0` on near-zero-backlash VCM/linear/piezo; `nominal_backlash_steps` on geared steppers).
    fn map_move_targets(
        &self,
        via_inner: Option<i32>,
        tm_inner: i32,
        seated: bool,
    ) -> (Option<i32>, i32) {
        let act = self.profile.actuator();
        let pos_inner = if let Some(vi) = via_inner {
            tm_inner >= vi
        } else if tm_inner > self.last_inner_cmd {
            true
        } else if tm_inner < self.last_inner_cmd {
            false
        } else {
            self.last_motor_near
        };
        let opt_inner = (tm_inner + if pos_inner { 0 } else { NOM_LASH_P })
            .clamp(Self::REF_INF_P, Self::REF_MAX_P);
        let opt_outer = self.inner_opt_to_outer(opt_inner);

        if !act.requires_anti_backlash() {
            return (None, act.clamp_pos(opt_outer));
        }

        let lash = self.outer_lash_steps();
        let cur_opt = self.last_outer_cmd + if self.last_motor_near { 0 } else { lash };
        let want_seat = seated || via_inner.is_some();
        let pos = if via_inner.is_some() {
            pos_inner
        } else if seated {
            true
        } else {
            opt_outer > cur_opt || (opt_outer == cur_opt && self.last_motor_near)
        };
        let tm_outer = act.clamp_pos(opt_outer - if pos { 0 } else { lash });
        let mut via_outer = None;
        if want_seat && lash > 0 {
            let seat = lash.saturating_add(5);
            let s = if pos { 1 } else { -1 };
            let need = if self.last_motor_near != pos { seat } else { 0 };
            if s * (tm_outer - self.last_outer_cmd) < need {
                let v = act.clamp_pos(tm_outer - s * seat);
                if v != tm_outer && v != self.last_outer_cmd {
                    via_outer = Some(v);
                }
            }
        }
        (via_outer, tm_outer)
    }

    fn translate_cmd(&self, cmd: crate::readout::FrameAfCommand) -> crate::readout::FrameAfCommand {
        use crate::readout::FrameAfCommand;
        if self.is_ref_kinematics() {
            return cmd;
        }
        match cmd {
            FrameAfCommand::MoveTo {
                target_pulse,
                max_pps,
                flyby,
                in_motion_read,
                mode_req,
            } => {
                let (_, tm) = self.map_move_targets(None, target_pulse, false);
                FrameAfCommand::MoveTo {
                    target_pulse: tm,
                    max_pps: self.map_velocity_sps(max_pps),
                    flyby,
                    in_motion_read,
                    mode_req,
                }
            }
            FrameAfCommand::MoveVia {
                via_pulse,
                target_pulse,
                max_pps,
                mode_req,
            } => {
                let (via, tm) = self.map_move_targets(Some(via_pulse), target_pulse, true);
                let max_pps = self.map_velocity_sps(max_pps);
                if let Some(vp) = via {
                    FrameAfCommand::MoveVia {
                        via_pulse: vp,
                        target_pulse: tm,
                        max_pps,
                        mode_req,
                    }
                } else {
                    FrameAfCommand::MoveTo {
                        target_pulse: tm,
                        max_pps,
                        flyby: false,
                        in_motion_read: false,
                        mode_req,
                    }
                }
            }
            FrameAfCommand::SwitchThenMove {
                mode_req,
                target_pulse,
                max_pps,
                flyby,
            } => {
                let (_, tm) = self.map_move_targets(None, target_pulse, false);
                FrameAfCommand::SwitchThenMove {
                    mode_req,
                    target_pulse: tm,
                    max_pps: self.map_velocity_sps(max_pps),
                    flyby,
                }
            }
            FrameAfCommand::MoveAndFinish {
                via_pulse,
                target_pulse,
                max_pps,
                status,
                confirm_frame,
            } => {
                let (via, tm) = self.map_move_targets(via_pulse, target_pulse, true);
                FrameAfCommand::MoveAndFinish {
                    via_pulse: via,
                    target_pulse: tm,
                    max_pps: self.map_velocity_sps(max_pps),
                    status,
                    confirm_frame,
                }
            }
            other => other,
        }
    }

    fn translate_frame(&mut self, obs: &crate::readout::AfFrameObs) -> crate::readout::AfFrameObs {
        let mut f = obs.clone();
        if !self.profile.phase_detect().is_present() {
            f.pdaf_enabled = false;
            f.obs.pdaf_zones.clear();
            f.corr_curve = None;
            f.zaf_profile = None;
            f.zaf_raw = None;
        }
        if !self.profile.imu().present
            || !f.obs.gyro_rad_s[0].is_finite()
            || !f.obs.gyro_rad_s[1].is_finite()
        {
            f.obs.gyro_rad_s = [0.0, 0.0];
        }
        let motor_near = f.obs.motor_dir == MotorDir::Near;
        self.last_outer_cmd = f.obs.commanded_pulse;
        self.last_motor_near = motor_near;

        if self.is_ref_kinematics() {
            self.last_inner_cmd = f.obs.commanded_pulse;
            return f;
        }

        let lash = self.outer_lash_steps();
        let opt_outer = f.obs.commanded_pulse + if motor_near { 0 } else { lash };
        let opt_inner = self.outer_opt_to_inner(opt_outer);
        let cmd_inner = (opt_inner - if motor_near { 0 } else { NOM_LASH_P })
            .clamp(Self::REF_MIN_P, Self::REF_MAX_P);
        self.last_inner_cmd = cmd_inner;
        f.obs.commanded_pulse = cmd_inner;

        let um_s = self.um_to_inner();
        let um_sf = um_s as f32;
        for z in &mut f.obs.pdaf_zones {
            z.phase_defocus_um *= um_s;
            z.sigma_um = (z.sigma_um * um_s).max(0.25);
        }
        if let Some(ref mut cc) = f.corr_curve {
            cc.lag_step_um *= um_sf;
        }
        if let Some(ref mut zp) = f.zaf_profile {
            zp.lag_step_um = (zp.lag_step_um * um_sf).max(1.0);
            zp.pooled_defocus_um *= um_sf;
            if zp.pooled_sigma_um < 900.0 {
                zp.pooled_sigma_um = (zp.pooled_sigma_um * um_sf).max(0.25);
            }
            for td in &mut zp.tile_defocus_um {
                *td *= um_sf;
            }
        }
        if let Some(ref mut raw) = f.zaf_raw {
            raw.k_pd_q6 = (f64::from(raw.k_pd_q6) * um_s).round().clamp(1.0, 65_535.0) as u16;
        }
        f.in_motion_blur_um *= um_s;
        if f.shooting_aperture_f.is_finite() && f.shooting_aperture_f > 0.0 {
            let half_dof_inner = f.shooting_aperture_f * self.profile.lens.coc_limit_um * um_s;
            f.shooting_aperture_f =
                (half_dof_inner / crate::profiles::RICOH_GR4.lens.coc_limit_um).clamp(2.8, 15.9);
        }
        f
    }
}

#[cfg(feature = "alloc")]
impl crate::readout::FrameAfController for ProfileFrontierController {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn supports_l1_fast_pdaf(&self) -> bool {
        self.profile.phase_detect().is_present() && self.inner.supports_l1_fast_pdaf()
    }
    fn phase_strip_stack_cap(&self) -> u8 {
        if self.profile.phase_detect().is_present() {
            self.inner.phase_strip_stack_cap()
        } else {
            1
        }
    }
    fn uses_phase_raw_strips(&self) -> bool {
        self.profile.phase_detect().is_present() && self.inner.uses_phase_raw_strips()
    }
    fn supports_direct_s2_handoff(&self) -> bool {
        self.inner.supports_direct_s2_handoff()
    }
    fn uses_core3_subject_prior(&self) -> bool {
        self.inner.uses_core3_subject_prior()
    }
    fn supports_pre_s1_mode0(&self) -> bool {
        !self.low_power
            && self.profile.phase_detect().is_present()
            && self.inner.supports_pre_s1_mode0()
    }
    fn reset(&mut self, ctx: &crate::readout::FrameControllerContext) {
        self.profile = ctx.base.profile;
        if let Some(knob) = ctx.base.operating_knob {
            self.low_power = knob.low_power;
            self.inner.cfg.alpha_q8 = (knob.quality_weight.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        self.inner.cfg.cold_temp = self
            .ambient_temp_c
            .is_some_and(|t| t <= self.profile.actuator().cold_derate_below_c)
            || self.inner.cfg.cold_temp;
        self.last_outer_cmd = self.profile.actuator().home_pos_steps;
        self.last_motor_near = true;
        if self.is_ref_kinematics() {
            self.last_inner_cmd = self.last_outer_cmd;
            self.inner.reset(ctx);
            return;
        }
        let mut inner_ctx = *ctx;
        inner_ctx.base.profile = crate::profiles::RICOH_GR4;
        inner_ctx.base.um_per_pulse = Self::REF_UM_PER_STEP;
        inner_ctx.inf_pulse = Self::REF_INF_P;
        self.last_inner_cmd = self.outer_opt_to_inner(self.last_outer_cmd);
        self.inner.reset(&inner_ctx);
    }
    fn observe_pre_s1(
        &mut self,
        obs: &crate::readout::AfFrameObs,
    ) -> Option<crate::readout::PreTriggerMotorCmd> {
        if self.low_power || !self.profile.phase_detect().is_present() {
            return None;
        }
        let clean = self.translate_frame(obs);
        let mut cmd = self.inner.observe_pre_s1(&clean)?;
        if !self.is_ref_kinematics() {
            let (via, tm) = self.map_move_targets(cmd.via_pulse, cmd.target_pulse, true);
            cmd.via_pulse = via;
            cmd.target_pulse = tm;
            cmd.max_pps = self.map_velocity_sps(cmd.max_pps);
        }
        Some(cmd)
    }
    fn on_s1(
        &mut self,
        cached_lv: Option<&crate::readout::AfFrameObs>,
    ) -> crate::readout::FrameAfCommand {
        let clean = cached_lv.map(|o| self.translate_frame(o));
        let raw = self.inner.on_s1(clean.as_ref());
        self.translate_cmd(raw)
    }
    fn step(&mut self, obs: &crate::readout::AfFrameObs) -> crate::readout::FrameAfCommand {
        let clean = self.translate_frame(obs);
        let raw = self.inner.step(&clean);
        self.translate_cmd(raw)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontier_state_is_compact_and_ro_cave_clean() {
        let bytes = frontier_state_bytes();
        assert!(
            bytes <= 400,
            "FrontierController state {bytes} B must stay <= 400 B RW DRAM"
        );
        assert_eq!(core::mem::size_of::<PackedAfCommand>(), 8);
        assert_eq!(isqrt_u32(0), 0);
        assert_eq!(isqrt_u32(65_536), 256);
        assert_eq!(q2_to_pulses(293), 10);
        assert_eq!(q2_to_pulses(-293), -10);
        let c = FrontierController::new(FrontierParams::canonical(FrontierRung::F5VisionPrior));
        assert_eq!(c.fixed_config().rung, FrontierRung::F5VisionPrior);
    }

    #[test]
    fn frontier_r2_kalman_constant_vel_pre_s1_stable_duty_and_overflow_guards() {
        // P2-3: `luma_rescale` saturates to `u32::MAX` (never wraps), and `cluster` avoids `i32`
        // overflow on worst-case large weights and defocus offsets.
        assert_eq!(push_sw_luma(1_000_000_000, 5_000, 15_000), u32::MAX);
        let dzs = [12_000i16; 16];
        let ws = [1_000_000i32; 16];
        let (sw, mean, k) = FrontierController::cluster(&dzs, &ws, 9, 11_950);
        assert_eq!((sw, mean, k), (9_000_000, 12_000, 9));

        // P1-4: constant-velocity subject (+2.0 um/ms = +2048 q10/q2 -> +0.8 um/ms = +819 q10/q2)
        // across live pre-S1 (`is_pre_s1_cached=false`), cached S1 (`is_pre_s1_cached=true`), and
        // post-S1 frames yields exact `dt` and reinforces (never decays) `kf_v_q10` / `kf_conf_q8`.
        let mk_frame = |ts_q2: i32, age_q2: u16, cached: bool, dz_q2: i16, gyro_q8: u16| {
            let mut tile = FrontierTile::ZERO;
            tile.defocus_q2 = dz_q2;
            tile.sigma_q2 = 24;
            tile.contrast_q6 = 1_600;
            tile.pkr_q8 = 230;
            tile.conf_q8 = 230;
            tile.hv_q8 = 180;
            tile.roi_w_q6 = 64;
            tile.flags = 0x3;
            FrontierFrame {
                timestamp_q2: ts_q2,
                cdaf_hi: 120_000,
                cdaf_lo: 80_000,
                cdaf_sd: 400,
                cdaf_subj_hi: 0,
                cdaf_subj_sd: 0,
                frame_age_q2: age_q2,
                cdaf_luma_q14: 8_192,
                commanded_pulse: 0,
                ev_q4: 128,
                gyro_q8,
                blur_q2: 0,
                subj_tile_mask: 0x01ff,
                shooting_ap_q4: 45,
                n_tiles: 9,
                motor_near: true,
                sensor_mode: SensorReadoutMode::Sm9Lv60,
                svr: 0,
                pdaf_enabled: true,
                is_pre_s1_cached: cached,
                subj_conf_q8: 0,
                subj_height_q8: 0,
                subj_is_head: false,
                tiles: [tile; 9],
                zaf: None,
            }
        };
        let mut kf = FrontierController::new_fixed(
            FrontierParams::canonical(FrontierRung::F4KalmanFlyby).to_fixed(),
        );
        // True `v = +1.0 um/ms` (`+1024` in `q2/q2 * 1024`): at t_mid = -168, -100, -32 (q2),
        // defocus grows by `+68 q2` (`17.0 um`) per `16.75 ms` 60p frame.
        let _ = kf.observe_pre_s1_fixed(&mk_frame(-160, 8, false, 100, 2));
        assert_eq!(kf.kf_t_q2, -168);
        let _ = kf.observe_pre_s1_fixed(&mk_frame(-92, 8, false, 168, 2));
        assert_eq!(kf.kf_t_q2, -100);
        // Cached S1 frame: `timestamp_q2 = -24`, `frame_age_q2 = 32` (`u=24 + 0.5*exp=8`), so
        // `t_mid = -32` (`dt = +68`, not doubled to `136`).
        let _ = kf.on_s1_fixed(Some(&mk_frame(-24, 32, true, 236, 2)));
        assert_eq!(kf.kf_t_q2, -32);
        let (v_after_s1, c_after_s1) = (kf.kf_v_q10, kf.kf_conf_q8);
        assert!(
            (700..=1_150).contains(&v_after_s1) && c_after_s1 >= 120,
            "v={v_after_s1}, conf={c_after_s1}"
        );
        // Two more on-prediction constant-velocity post-S1 frames must reinforce, not decay.
        for &(ts, dz) in &[(44, 304i16), (112, 372i16)] {
            let fr = mk_frame(ts, 8, false, dz, 2);
            assert!(kf.fuse_pdaf(&fr));
            kf.track(&fr);
        }
        assert!(
            (850..=1_100).contains(&kf.kf_v_q10) && kf.kf_conf_q8 >= c_after_s1,
            "on-prediction constant-v decayed: v={} conf={} (was {v_after_s1}, {c_after_s1})",
            kf.kf_v_q10,
            kf.kf_conf_q8
        );

        // P2-6a: `F6` enforces `>= 100 ms` (6 x 60p slots) continuous low-gyro stability, resets
        // on pan, and releases its `10 s` (`40,000 q2`) rolling duty bucket after `10 s` silence.
        let mut f6 = FrontierController::new_fixed(
            FrontierParams::canonical(FrontierRung::F6PreS1Mode0).to_fixed(),
        );
        for k in 0..5 {
            let c = f6.observe_pre_s1_fixed(&mk_frame(k * 67, 8, false, 600, 2));
            assert_eq!(c.op() & 7, 4, "fired early at slot {k} (< 100 ms)");
        }
        // Pan frame resets stability window.
        let _ = f6.observe_pre_s1_fixed(&mk_frame(5 * 67, 8, false, 600, 40));
        assert_eq!(f6.pre_s1_agree, 0);
        for k in 6..11 {
            let c = f6.observe_pre_s1_fixed(&mk_frame(k * 67, 8, false, 600, 2));
            assert_eq!(c.op() & 7, 4, "fired early after pan at slot {k}");
        }
        let fired = f6.observe_pre_s1_fixed(&mk_frame(11 * 67, 8, false, 600, 2));
        assert_eq!(
            fired.op() & 7,
            1,
            "must fire at 6th continuous stable slot (>= 100 ms)"
        );
        assert!(f6.pre_s1_duty_q2 > 0);
        // Saturate duty bucket, then confirm `>= 10.0 s` (`40_000 q2`) silence releases it cleanly.
        f6.pre_s1_duty_q2 = PRE_S1_MAX_DUTY_Q2 as i16;
        let base_t = f6.pre_s1_last_q2 + PRE_S1_DUTY_WIN_Q2;
        for k in 0..5 {
            let _ = f6.observe_pre_s1_fixed(&mk_frame(base_t + k * 67, 8, false, 600, 2));
        }
        assert_eq!(
            f6.pre_s1_duty_q2, 0,
            "duty bucket must release after 10 s silent window"
        );
        let refired = f6.observe_pre_s1_fixed(&mk_frame(base_t + 5 * 67, 8, false, 600, 2));
        assert_eq!(
            refired.op() & 7,
            1,
            "continuous LV must resume after 10 s window"
        );
    }

    #[test]
    fn frontier_m2d_raw_pyramid_bimodal_periodic_clip_and_ac1_carryovers() {
        use crate::readout::PHASE_U16_PEDESTAL;

        // AC1(a): `start_sw` seeds `sweep_hi[0]` from full-ROI `cdaf_hi` (consistent with `step_sw`),
        // fast gyro pan resets `pre_s1_prev_tgt = CAVE_NO_VIA`, and `af_frontier_init` safely initializes
        // an uninitialized `MaybeUninit<FrontierController>` slot.
        let cfg7 = FrontierFixedConfig {
            tune: FrontierTuneQ::DEFAULT,
            alpha_q8: 128,
            rung: FrontierRung::F7RawPyramid,
            cold_temp: false,
        };
        #[cfg(feature = "embedded-abi")]
        {
            let mut slot = core::mem::MaybeUninit::<FrontierController>::uninit();
            embedded_abi::af_frontier_init(&mut slot, &cfg7, &FrontierCtx::DEFAULT);
            assert_eq!(
                embedded_abi::af_frontier_state_bytes() as usize,
                frontier_state_bytes()
            );
        }
        let mut ctl = FrontierController::new_fixed(cfg7);
        let base_fr = FrontierFrame {
            zaf: None,
            tiles: [FrontierTile::ZERO; 9],
            timestamp_q2: 0,
            cdaf_hi: 12_345,
            cdaf_lo: 8_000,
            cdaf_sd: 400,
            cdaf_subj_hi: 99_999,
            cdaf_subj_sd: 100,
            frame_age_q2: 20,
            cdaf_luma_q14: 8_192,
            commanded_pulse: 100,
            ev_q4: 64,
            gyro_q8: 4,
            blur_q2: 0,
            subj_tile_mask: 0x0010,
            shooting_ap_q4: 45,
            n_tiles: 0,
            motor_near: true,
            sensor_mode: SensorReadoutMode::Sm9Lv60,
            svr: 0,
            pdaf_enabled: true,
            is_pre_s1_cached: false,
            subj_conf_q8: 230,
            subj_height_q8: 0,
            subj_is_head: true,
        };
        let _ = ctl.start_sw(&base_fr, true);
        assert_eq!(ctl.sweep_hi[0], 12_345);

        let mut f6 = FrontierController::new_fixed(FrontierFixedConfig {
            rung: FrontierRung::F7PreS1Mode0,
            ..cfg7
        });
        f6.pre_s1_prev_tgt = 150;
        f6.pre_s1_agree = 5;
        let pan_fr = FrontierFrame {
            gyro_q8: 40,
            ..base_fr
        };
        let _ = f6.observe_pre_s1_fixed(&pan_fr);
        assert_eq!((f6.pre_s1_agree, f6.pre_s1_prev_tgt), (0, CAVE_NO_VIA));

        let mk_base = |stack_n: u8| -> PhaseRawStrips {
            let mut r = PhaseRawStrips::EMPTY;
            r.strip_w = 124;
            r.roi_w = 76;
            r.half_lag_pad = 24;
            r.max_lag = 24;
            r.rpt_full = 3;
            r.rpt_active = 3;
            r.stack_n = stack_n;
            r.stacked_slots = stack_n;
            r.valid_ring_slots = stack_n;
            r.in_box_mask = 0x01ff;
            r.k_pd_q6 = 1_588;
            r.clip_u16 = crate::profiles::ricoh_gr4::PHASE_ADC_CLIP_U16;
            r
        };
        let hash_noise = |s: u32| -> i32 {
            let mut x = s.wrapping_mul(0x9e37_79b1).wrapping_add(0x85eb_ca6b);
            x ^= x >> 15;
            x = x.wrapping_mul(0xc2b2_ae35);
            x ^= x >> 16;
            ((x & 0x7ff) as i32) - 1_024
        };

        // AC2(b): multi-scale box-LP + coherent K=4 recovers true +7 px shift under heavy shot/read
        // noise where unpooled B=1 fails or carries far larger uncertainty.
        let mut dark = mk_base(4);
        let ped = PHASE_U16_PEDESTAL * 4;
        for row in 0..9usize {
            for x in 0..124usize {
                let sig = |u: i32| -> i32 {
                    let a = if (u - 42).abs() <= 10 {
                        360 * (11 - (u - 42).abs())
                    } else {
                        0
                    };
                    let b = if (u - 82).abs() <= 8 {
                        -320 * (9 - (u - 82).abs())
                    } else {
                        0
                    };
                    (a + b) >> 2
                };
                let nl = hash_noise((row * 1_009 + x) as u32) * 3 / 2;
                let nr = hash_noise((row * 1_009 + x + 99_991) as u32) * 3 / 2;
                let idx = row * 124 + x;
                dark.left_sum[idx] = (ped + 6_000 + sig(x as i32) + nl).max(0) as u32;
                dark.right_sum[idx] = (ped + 6_000 + sig(x as i32 - 7) + nr).max(0) as u32;
            }
        }
        let est_ms = correlate_raw_phase_strips(&dark, 0x01ff, RAW_PYR_MULTISCALE);
        let est_b1 = correlate_raw_phase_strips(&dark, 0x01ff, 0);
        assert!(est_ms.valid() && est_ms.selected_b >= 2);
        assert!(
            (i32::from(est_ms.defocus_q2) - 7 * 99).abs() <= 140,
            "multi-scale defocus_q2={} (expected ~695)",
            est_ms.defocus_q2
        );
        assert!(
            !est_b1.valid()
                || est_ms.z_peak_q5 > est_b1.z_peak_q5
                || est_ms.sigma_q2 < est_b1.sigma_q2
        );

        // AC2(c)-1: bimodal 3x3 near-cluster selects foreground center column (+10 px) over strong
        // background left/right columns (-8 px) and sets `RAW_PYR_FLAG_NEAR` + `alt_defocus_q2`.
        let mut bim = mk_base(1);
        let fpat =
            |u: i32| -> i32 { (hash_noise((u + 1_000) as u32) + hash_noise((u + 999) as u32)) * 2 };
        for row in 0..9usize {
            for x in 0..124usize {
                let xi = x as i32;
                let lv = if (48..76).contains(&xi) {
                    fpat(xi + 500)
                } else {
                    2 * fpat(xi)
                };
                let rv = if (58..86).contains(&xi) {
                    fpat(xi - 10 + 500)
                } else {
                    2 * fpat(xi + 8)
                };
                let idx = row * 124 + x;
                bim.left_sum[idx] = (PHASE_U16_PEDESTAL + 12_000 + lv).max(0) as u32;
                bim.right_sum[idx] = (PHASE_U16_PEDESTAL + 12_000 + rv).max(0) as u32;
            }
        }
        let eb = correlate_raw_phase_strips(&bim, 0x01ff, RAW_PYR_FULL);
        assert!(eb.valid() && eb.near_used(), "eb={eb:?}");
        assert!(
            eb.defocus_q2 > 600 && eb.roi_defocus_q2 < 0,
            "near-cluster must pick +10 px FG over -8 px BG: {eb:?}"
        );

        // AC2(c)-2: periodic high-contrast stripes set `is_periodic()` without `u8` overflow.
        let mut per = mk_base(1);
        for row in 0..9usize {
            for x in 0..124usize {
                let sq = |u: i32| if u.rem_euclid(12) < 6 { 9_000 } else { -9_000 };
                let idx = row * 124 + x;
                per.left_sum[idx] = (PHASE_U16_PEDESTAL + 14_000 + sq(x as i32)) as u32;
                per.right_sum[idx] = (PHASE_U16_PEDESTAL + 14_000 + sq(x as i32 - 3)) as u32;
            }
        }
        let ep = correlate_raw_phase_strips(&per, 0x01ff, RAW_PYR_FULL);
        assert!(ep.periodic_alias() && ep.sec_q8 >= 200, "ep={ep:?}");

        // AC2(c)-3: specular-clipped tile (>= crate::profiles::ricoh_gr4::PHASE_ADC_CLIP_U16 = 48,497) excluded while clean tiles
        // lock; 100%-clipped ROI returns `EMPTY` (`!is_valid()`).
        let mut spec = mk_base(1);
        for row in 0..9usize {
            for x in 0..124usize {
                let idx = row * 124 + x;
                if row < 3 && (24..50).contains(&x) {
                    spec.left_sum[idx] = 60_000;
                    spec.right_sum[idx] = 60_000;
                    spec.set_left_clip(row, x);
                    spec.set_right_clip(row, x);
                } else {
                    spec.left_sum[idx] =
                        (PHASE_U16_PEDESTAL + 12_000 + fpat(x as i32)).max(0) as u32;
                    spec.right_sum[idx] =
                        (PHASE_U16_PEDESTAL + 12_000 + fpat(x as i32 - 5)).max(0) as u32;
                }
            }
        }
        let es = correlate_raw_phase_strips(&spec, 0x01ff, RAW_PYR_FULL);
        assert!(
            es.valid() && (i32::from(es.defocus_q2) - 5 * 99).abs() <= 80,
            "es={es:?}"
        );
        let mut all_clip = mk_base(1);
        for row in 0..9usize {
            for x in 0..124usize {
                let idx = row * 124 + x;
                all_clip.left_sum[idx] =
                    u32::from(crate::profiles::ricoh_gr4::PHASE_ADC_CLIP_U16) + 500;
                all_clip.right_sum[idx] =
                    u32::from(crate::profiles::ricoh_gr4::PHASE_ADC_CLIP_U16) + 500;
                all_clip.set_left_clip(row, x);
                all_clip.set_right_clip(row, x);
            }
        }
        assert!(!correlate_raw_phase_strips(&all_clip, 0x01ff, RAW_PYR_FULL).valid());
    }

    #[test]
    fn m2d_r2_sparse_b2_cache_no_double_prior_cave_parity_and_p2_guards() {
        // P1-2: Sparse `BandBuf` (`subj_mask = 0x1f8` masking `ty = 0`, clipped `ty = 0`, and
        // `rpt_active = 2`) with `112 <= z_peak_q5 < 134` must never confuse dense `si = 1`
        // slots with sparse `ty * 3 + ri` in `raw_near_cluster`.
        let mk_sparse = |rpt_active: u8, clip_top: bool| -> PhaseRawStrips {
            let mut r = PhaseRawStrips::EMPTY;
            (r.strip_w, r.roi_w, r.half_lag_pad, r.max_lag) = (124, 96, 14, 24);
            (r.rpt_full, r.rpt_active, r.stack_n, r.stacked_slots) = (3, rpt_active, 1, 1);
            (r.valid_ring_slots, r.in_box_mask, r.k_pd_q6, r.sat_q8) = (1, 0x01ff, 1_588, 37);
            let mut st = 0x51A2_5EB2u64;
            for ty in 0..3usize {
                for ri in 0..usize::from(rpt_active) {
                    let row = ty * 3 + ri;
                    for x in 0..124usize {
                        if clip_top && ty == 0 {
                            let idx = row * 124 + x;
                            r.left_sum[idx] =
                                u32::from(crate::profiles::ricoh_gr4::PHASE_ADC_CLIP_U16) + 200;
                            r.right_sum[idx] =
                                u32::from(crate::profiles::ricoh_gr4::PHASE_ADC_CLIP_U16) + 200;
                            r.set_left_clip(row, x);
                            r.set_right_clip(row, x);
                            continue;
                        }
                        // Background `d = 0` on `ty = 1`, crisp closer foreground `d = +10` on
                        // `ty = 2` center column (`tile 7`) — when `b2_cache` was wrongly `true`
                        // on sparse `bb.nb < 9`, `ty = 2` read uninitialized/zero slots `6..9`.
                        let pat = |u: isize, c: isize, amp: i32| -> i32 {
                            let du = (u - c).abs();
                            if du < 4 {
                                (4 - du) as i32 * amp / 4
                            } else {
                                0
                            }
                        };
                        let mut nz = || -> i32 {
                            st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                            (((st >> 48) as i32) - 32_768) / 32
                        };
                        // Make each row slightly aperiodic across the 3 tiles so single-tile
                        // ZNCC has zero side-lobes and crisp `z_peak_q5` on `ty = 2`.
                        let xi = x as isize;
                        let (lv, rv) = if ty == 2 {
                            (
                                pat(xi + 5, 25, 8_500)
                                    + pat(xi + 5, 35, 6_000)
                                    + pat(xi + 5, 58, 8_500)
                                    + pat(xi + 5, 69, 6_000)
                                    + pat(xi + 5, 88, 8_500)
                                    + pat(xi + 5, 99, 6_000),
                                pat(xi - 5, 25, 8_500)
                                    + pat(xi - 5, 35, 6_000)
                                    + pat(xi - 5, 58, 8_500)
                                    + pat(xi - 5, 69, 6_000)
                                    + pat(xi - 5, 88, 8_500)
                                    + pat(xi - 5, 99, 6_000),
                            )
                        } else {
                            (
                                pat(xi, 25, 8_500) + pat(xi, 58, 8_500) + pat(xi, 88, 8_500),
                                pat(xi, 25, 8_500) + pat(xi, 58, 8_500) + pat(xi, 88, 8_500),
                            )
                        };
                        r.left_sum[row * 124 + x] = (8_000 + lv + nz()).max(200) as u32;
                        r.right_sum[row * 124 + x] = (8_000 + rv + nz()).max(200) as u32;
                    }
                }
            }
            r
        };
        for (raw, smask) in [
            (mk_sparse(3, false), 0x01f8u16),
            (mk_sparse(3, true), 0x01ffu16),
            (mk_sparse(2, false), 0x01f8u16),
        ] {
            let mut pre = RawPre {
                spl: [[0; 132]; 3],
                spr: [[0; 132]; 3],
                rpl: [[0; 132]; 9],
                rpr: [[0; 132]; 9],
                c3: [[0; 4]; 3],
                ok9: 0,
                ok3: 0,
                sw: 0,
                rw: 0,
                pad: 0,
                rpt_f: 0,
                rpt_a: 0,
            };
            assert!(prep_raw_strips(&raw, &mut pre));
            let mut bb = BandBuf {
                fl: [[0; 132]; 9],
                fr: [[0; 132]; 9],
                psl: [[0; 132]; 9],
                psr: [[0; 132]; 9],
                p2l: [[0; 132]; 9],
                p2r: [[0; 132]; 9],
                x0: [0; 9],
                x1: [0; 9],
                rw: [0; 9],
                src: [0; 9],
                row_ix: [0; 9],
                nb: 0,
            };
            let (mut scales, mut taps, mut mfl) =
                ([BandEst::EMPTY; 4], [0i16; PHASE_CORR_TAPS], 0u8);
            let eff_mask = if raw.left_clip[0][0] != 0 {
                0x01ff
            } else {
                smask
            };
            let _ = raw_multiscale(
                &pre,
                &mut bb,
                eff_mask,
                24,
                &mut scales,
                &mut taps,
                &mut mfl,
            );
            assert_eq!(mfl & 2, 0, "sparse bb (nb={}) set b2_cache", bb.nb);
            let bb_flag = u16::from(mfl & 2) << 8;
            let (mut s_auto, mut s_fresh) = ((0i32, 600i32, 180u8), (0i32, 600i32, 180u8));
            let u_auto = raw_near_cluster(
                &pre,
                &mut bb,
                eff_mask,
                24 | 0x100 | bb_flag,
                0,
                &mut s_auto,
            );
            let u_fresh = raw_near_cluster(&pre, &mut bb, eff_mask, 24 | 0x100, 0, &mut s_fresh);
            assert!(
                u_auto && u_auto == u_fresh && s_auto == s_fresh,
                "eff_mask={eff_mask:#x} rpt={} u=({u_auto},{u_fresh}) s=({s_auto:?},{s_fresh:?})",
                raw.rpt_active
            );
            assert!((s_auto.0 - (10 << 8)).abs() <= 192, "s_auto={s_auto:?}");
            // P2-2: `sat_q8` propagates when `base` is `None`.
            let e = correlate_raw_phase_strips(&raw, smask, RAW_PYR_FULL);
            assert_eq!(e.to_phase49(None).sat_q8, 37);
        }
        let hi_sec = RawPyramidEst {
            sec_q8: 240,
            sat_q8: 55,
            ..RawPyramidEst::EMPTY
        };
        let mut base_z = FrontierPhase49 {
            taps_q10: [0; PHASE_CORR_TAPS],
            valid_lo: !0,
            valid_hi: 0x1_ffff,
            tap_sd_q10: 96,
            lag_step_q2: 99,
            pooled_dz_q2: 198,
            pooled_sig_q2: 40,
            pooled_c_q6: 220,
            sec_q8: 205,
            sat_q8: 12,
            asym_q8: 4,
            stacked_slots: 1,
            tile_dz_q2: [0; 9],
            tile_c_q6: [0; 9],
            tile_pkr_q8: [0; 9],
        };
        base_z.taps_q10[26] = 640;
        assert_eq!(hi_sec.to_phase49(Some(&base_z)).sec_q8, 240);
        assert_eq!(hi_sec.to_phase49(None).sat_q8, 55);

        // P2-3: Gated refinement preserves ungated anchor taps outside the gated window (no zero
        // cliff or spurious ramp from `curve[0] = 0`).
        let mut sharp = mk_sparse(3, false);
        for row in 3..6usize {
            for x in 0..124usize {
                let d1 = (x as isize - 46).abs();
                let d2 = (x as isize - 84).abs();
                let p = (if d1 < 4 { (4 - d1) * 900 } else { 0 })
                    + (if d2 < 4 { (4 - d2) * 900 } else { 0 });
                sharp.left_sum[row * 124 + x] = (8_000 + p) as u32;
                sharp.right_sum[row * 124 + x] = (8_000 + p) as u32;
            }
        }
        let es = correlate_raw_phase_strips(&sharp, 0x0038, RAW_PYR_MULTISCALE);
        assert!(es.valid() && es.selected_b == 1);
        assert!(es.taps_q10[2].abs() > 0 && es.taps_q10[46].abs() > 0);

        // P1-3: `upgrade_phase_with_raw` never mutates `log_post` (single `sync_subj` prior on
        // `on_s1`, zero mutation on rejected stale/panning `on_s1`) and matches
        // `upgrade_phase_with_raw` (and `af_frontier_raw_pyramid`) bit-for-bit across lock,
        // sub-threshold PDSP `base` fallback, and `sat_q8 >= 136` bypass.
        let params = FrontierParams::from_alpha(FrontierRung::F7RawPyramid, 0.55);
        let mut c_via_upgrade = FrontierController::new(params);
        let mut c_via_helper = FrontierController::new(params);
        let ctx =
            FrontierCtx::from_controller_ctx(&FrameControllerContext::for_ricoh_gr4(2.8, 17.0));
        let mk_empty_fr = |ts_q2: i32| FrontierFrame {
            timestamp_q2: ts_q2,
            commanded_pulse: 140,
            cdaf_hi: 0,
            cdaf_sd: 64,
            cdaf_lo: 0,
            cdaf_subj_hi: 0,
            cdaf_subj_sd: 64,
            cdaf_luma_q14: 4_000,
            ev_q4: 0,
            frame_age_q2: 8,
            blur_q2: 0,
            gyro_q8: 0,
            subj_tile_mask: 0x01ff,
            subj_conf_q8: 0,
            subj_height_q8: 0,
            subj_is_head: false,
            shooting_ap_q4: 45,
            sensor_mode: SensorReadoutMode::Sm9Lv60,
            svr: 0,
            motor_near: true,
            pdaf_enabled: true,
            is_pre_s1_cached: false,
            n_tiles: 9,
            tiles: [FrontierTile::ZERO; 9],
            zaf: None,
        };
        c_via_upgrade.reset_with_ctx(ctx);
        c_via_helper.reset_with_ctx(ctx);
        let mut fr = mk_empty_fr(0);
        fr.is_pre_s1_cached = true;
        fr.frame_age_q2 = 24;
        fr.tiles[4].flags = 1;
        fr.subj_conf_q8 = 210;
        fr.subj_tile_mask = 0x01f8;
        fr.subj_height_q8 = 52;
        fr.subj_is_head = true;
        fr.zaf = Some(&base_z);
        let before_lp = c_via_upgrade.log_post;
        let z_up = c_via_upgrade
            .upgrade_phase_with_raw(&fr, Some(&sharp), fr.zaf)
            .expect("z_up");
        assert_eq!(
            c_via_upgrade.log_post, before_lp,
            "upgrade mutated log_post"
        );
        let z_fn = upgrade_phase_with_raw(&sharp, fr.zaf, 0x01f8, RAW_PYR_FULL);
        assert_eq!(z_up, z_fn);
        let cmd1 = c_via_upgrade.on_s1_fixed(Some(&FrontierFrame {
            zaf: Some(&z_up),
            ..fr
        }));
        let cmd2 = c_via_helper.on_s1_fixed(Some(&FrontierFrame {
            zaf: Some(&z_fn),
            ..fr
        }));
        assert_eq!(cmd1.0, cmd2.0);
        assert_eq!(c_via_upgrade.log_post, c_via_helper.log_post);

        // Sub-threshold raw + clean `base` fallback, plus `sat_q8 >= 136` bypass.
        let mut weak = PhaseRawStrips::EMPTY;
        (weak.strip_w, weak.roi_w, weak.half_lag_pad, weak.max_lag) = (124, 96, 14, 24);
        (
            weak.rpt_full,
            weak.rpt_active,
            weak.stack_n,
            weak.in_box_mask,
        ) = (3, 3, 1, 0x01ff);
        let mut w_rng = 0x1234_5678_9ABC_DEF0u64;
        for i in 0..(9usize * 124) {
            w_rng = w_rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let nl = ((w_rng >> 52) as i32) - 2_048;
            w_rng = w_rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let nr = ((w_rng >> 52) as i32) - 2_048;
            let sig = if (i % 124).abs_diff(62) < 3 { 420 } else { 0 };
            weak.left_sum[i] = (8_000 + sig + nl) as u32;
            weak.right_sum[i] = (8_000 + sig + nr) as u32;
        }
        let mut clean_base = base_z;
        clean_base.sec_q8 = 120;
        let fb = upgrade_phase_with_raw(&weak, Some(&clean_base), 0x01ff, RAW_PYR_FULL);
        assert_eq!(fb, clean_base, "clean base fallback must return *base");
        let mut sat_base = clean_base;
        sat_base.sat_q8 = 160;
        let bp = upgrade_phase_with_raw(&sharp, Some(&sat_base), 0x01ff, RAW_PYR_FULL);
        assert_eq!(bp.stacked_slots & PHASE49_FLAG_RAW_VALID, 0);
        assert_eq!(bp.sat_q8, 160);
        #[cfg(feature = "embedded-abi")]
        {
            for (rw, b, sm) in [
                (&sharp, Some(&base_z), 0x01f8u16),
                (&weak, Some(&clean_base), 0x01ffu16),
                (&sharp, Some(&sat_base), 0x01ffu16),
                (&sharp, None, 0x01f8u16),
            ] {
                let mut slot = core::mem::MaybeUninit::uninit();
                embedded_abi::af_frontier_raw_pyramid(rw, b, sm, RAW_PYR_FULL, &mut slot);
                let got = upgrade_phase_with_raw(rw, b, sm, RAW_PYR_FULL);
                let mut chk = core::mem::MaybeUninit::uninit();
                assert_eq!(
                    *upgrade_phase49_into(rw, b, sm, RAW_PYR_FULL, &mut chk),
                    got
                );
            }
        }

        // P2-5: Stalled `cst == 1` at `sv = 0` on `F7` exits `sv = 0` wait within `mst <= 8`
        // frames (after `sv0_waits == 4` plain `op == 0` waits + SVR escalation `op == 32`) and
        // leaves `WaitFrames` (`(op & 7) != 0`) well before the 36-step watchdog.
        let mut c_stall = FrontierController::new(params);
        c_stall.reset_with_ctx(ctx);
        let _ = c_stall.on_s1_fixed(None);
        let mut sub_z = clean_base;
        sub_z.pooled_c_q6 = 220;
        sub_z.stacked_slots = 1 | PHASE49_FLAG_RAW_PYR;
        let (mut sv0_waits, mut total_waits, mut cur_svr, mut final_op) = (0u32, 0u32, 0u8, 0u8);
        for s in 1..=20i32 {
            let mut fs = mk_empty_fr(s * 64);
            fs.ev_q4 = 0;
            fs.svr = cur_svr;
            fs.tiles[4].flags = 1; // in-PDAF ROI with stalled `cst == 1`
            fs.zaf = Some(&sub_z);
            let cmd = c_stall.step_fixed(&fs);
            final_op = cmd.op();
            if (final_op & 7) == 0 {
                total_waits += 1;
                if cur_svr == 0 && final_op == 0 {
                    sv0_waits += 1;
                }
                if (final_op & 32) != 0 {
                    cur_svr = cmd.arg() & 0x0f;
                }
            } else {
                break;
            }
        }
        assert!(
            (1..=8).contains(&sv0_waits) && (1..=16).contains(&total_waits) && (final_op & 7) != 0,
            "stalled cst=1 sv0_waits={sv0_waits} total_waits={total_waits} final_op={final_op}"
        );

        // R2 P1-2: `mode_flags == 0` runs single-scale `B = 1` (not the internal `sat/asym` bypass).
        let sp_clean = mk_sparse(3, false);
        let est_b1_only = correlate_raw_phase_strips(&sp_clean, 0x01ff, 0);
        let est_bypass = correlate_raw_phase_strips(&sp_clean, 0x01ff, RAW_PYR_BYPASS);
        assert!(
            est_b1_only.valid() && est_b1_only.selected_b == 1 && !est_bypass.valid(),
            "B=1 valid={} b={} bypass_valid={}",
            est_b1_only.valid(),
            est_b1_only.selected_b,
            est_bypass.valid()
        );
        let z_b1 = upgrade_phase_with_raw(&sp_clean, Some(&clean_base), 0x01ff, 0);
        assert_eq!(
            z_b1.stacked_slots & (PHASE49_FLAG_RAW_PYR | PHASE49_FLAG_RAW_VALID),
            PHASE49_FLAG_RAW_PYR | PHASE49_FLAG_RAW_VALID
        );
    }
}
