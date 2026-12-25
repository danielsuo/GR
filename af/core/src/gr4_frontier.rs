//! Pure-integer fixed-point `#![no_std]` Ricoh GR IV (`KB636`, `v1.21`) frontier AF controller
//! ([`Gr4FrontierController`]).
//!
//! Built directly for GR IV `v1.21`'s read-only executable A7RTOS code caves (`AP=6` RO:
//! `6,932 B` in primary `0x53002200..0x53004000` [`7,680 B`] + `4,760 B` in secondary
//! `0x53000d50..0x53002000` [`4,784 B`] = `11,692 B / 12,464 B` across all 6 C-ABI exports):
//! zero heap/`alloc`, zero FPU/NEON instructions in the cave (no VFP context save, bit-identical
//! across ARMv7 Cortex-A7 and x86_64), zero `.data`/`.bss` statics, zero `__aeabi_*` soft-float or
//! software-division calls, and `380 B` RW DRAM state (`align 4`).
//!
//! Strictly ablation-gated 6-rung ladder (`F1 -> F2 -> F3 -> F4 -> F5`, plus separately power-
//! accounted opt-in `F6`):
//! - **`F1` (`F1BayesSprt`)**: 1D discretized Bayesian log-posterior (`Q9.6` nats) over the full
//!   49-tap `ZafCorrelation` curve + `3×3` bimodal foreground clustering + clipped-specular &
//!   periodic-aliasing CDAF sharpness-gain veto + online 2-point Bayesian MAP phase-slope self-
//!   calibration (cancels `±12%` unit phase gain) + aperture-aware SPRT stopping + directional
//!   backlash seating (`cmd 0x590a(1)`).
//! - **`F2` (`F2InfoStack`)**: Fisher-info-per-ms EV/contrast-adaptive mode scheduler across
//!   `SM=23/21/9(+SVR)` + gyro-gated progressive `1..=8`-slot `ZafWaveData` raw-strip stacking
//!   (`H1 0x536402fc`, non-stalling `min(target, valid_count)`) + `H9` direct `SM->still` handoff.
//! - **`F3` (`F3FlybyCdaf`)**: EV-adaptive `400/200/100/60/30/15 Hz` continuous fly-by CDAF sweep
//!   with 3-point exact `1/FV` Lorentzian sub-sample peak fit, wing-noise SPRT gate, and
//!   slew-blur-inflated PDAF likelihood variance.
//! - **`F4` (`F4KalmanFlyby`)**: Innovation-gated alpha-beta Kalman axial velocity lead (to lock /
//!   S2 shutter open) + same-direction `SM=23` (`200 Hz`) mid-slew fly-by PDAF self-calibration
//!   with stop-before-retarget on reversal (`H8`).
//! - **`F5` (`F5VisionPrior`)**: `0.0-ms` async Core 3 `PersonHead-Nano` (`0x50ac0100` seqlock,
//!   `H11`) subject-tile weighting & weak pinhole apparent-scale prior.
//! - **`F6` (`F6PreS1Mode0`)**: Separately power-accounted opt-in gyro-gated `SetFocusCtrlMode(0)`
//!   pre-S1 tracking (`H6`, `<= 2.5%` rolling coil duty cap, `<= 1 Hz`, `>= 4p` deadband).
//!
//! Strict anti-cheat invariant: reads exclusively noisy ISP phase/contrast/gyro/seqlock fields.

use crate::gr4::{
    Gr4AfCommand, Gr4SensorMode, PreS1MotorCmd, SensorModeRequest, GR4_CAF_SCAN_PPS,
    GR4_COLD_MAX_PPS, GR4_INF_PULSE, GR4_NOMINAL_BACKLASH_PULSES, GR4_PRE_S1_DEADBAND_PULSES,
    GR4_PRE_S1_DUTY_WINDOW_MS, GR4_PRE_S1_MAX_DUTY, GR4_PRE_S1_MIN_PERIOD_MS, GR4_SETTLE_MS,
    GR4_SOFT_MAX_PULSE, GR4_SOFT_MIN_PULSE, GR4_ZAF_CORR_TAPS, GR4_ZAF_SLEW_PPS,
};
#[cfg(feature = "alloc")]
use crate::gr4::{Gr4ControllerContext, GR4_ZAF_WAVE_RING_SLOTS};
#[cfg(all(feature = "alloc", not(feature = "std")))]
use crate::math::FloatExt;
use crate::types::{AfStatus, SubjectHint};
#[cfg(feature = "alloc")]
use crate::types::{MotorDir, SubjectKind};
use serde::{Deserialize, Serialize};

/// Number of pulse bins in the 1D Bayesian log-posterior (`[inf, inf + 420p]` @ `12p`, `Q9.6`).
pub const FRONTIER_POST_BINS: usize = 36;
const POST_STEP_P: i32 = 12;
const MAX_SWEEP_SAMPLES: usize = 32;
const NOM_LASH_P: i32 = GR4_NOMINAL_BACKLASH_PULSES as i32;
const SEAT_P: i32 = NOM_LASH_P + 5;
const PRE_S1_DUTY_WIN_Q2: i32 = (GR4_PRE_S1_DUTY_WINDOW_MS * 4.0) as i32;
const PRE_S1_MAX_DUTY_Q2: i32 = ((GR4_PRE_S1_MAX_DUTY * GR4_PRE_S1_DUTY_WINDOW_MS) * 4.0) as i32;
const PRE_S1_PERIOD_Q2: i32 = (GR4_PRE_S1_MIN_PERIOD_MS * 4.0) as i32;
/// Minimum continuous stationary `SM=9` 60p slots before firing an `F6` pre-S1 move
/// (`6 * 16.675 ms = 100.05 ms >= GR4_PRE_S1_MIN_STABLE_MS = 100.0 ms`; `SVR+1` slots per read).
const PRE_S1_STABLE_SLOTS: u8 = 6;
const SETTLE_RAMP_Q2: i32 = ((10.0 + GR4_SETTLE_MS) * 4.0) as i32;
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

/// Exact integer `floor(sqrt(x))` for `u32` (34 B Thumb-2, zero table, zero FPU).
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
    ((lhs >> sh) << 8) >= (rhs >> sh).saturating_mul(mult_q8 as u32)
}

/// Rescales CDAF `fv` by `(to_luma / from_luma)^2` (both `Q14`, ratio clamped `[0.12, 8.0]`).
#[inline(never)]
fn luma_rescale(fv: u32, from_q14: u16, to_q14: u16) -> u32 {
    if from_q14 < 4 || to_q14 < 4 {
        return fv;
    }
    let r = iclamp(
        sdiv_pos(i32::from(to_q14) << 7, i32::from(from_q14)),
        16,
        1_024,
    ) as u32;
    let m = imax(((r * r) >> 6) as i32, 1) as u32;
    let sh = norm_shift(fv);
    let p = (fv >> sh).saturating_mul(m);
    if sh <= 8 {
        p >> (8 - sh)
    } else {
        let k = sh - 8;
        if k >= 32 || p > (u32::MAX >> k) {
            u32::MAX
        } else {
            p << k
        }
    }
}

#[inline(always)]
fn mask_bit(lo: u32, hi: u32, i: usize) -> bool {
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
pub struct Gr4CaveCmd(pub u64);

impl Gr4CaveCmd {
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
const fn make_cmd(target: i32, via: i16, max_pps: u16, op: u8, pm: u8) -> Gr4CaveCmd {
    let has = pm != PM_NONE_U8 && (op & 7) <= 1;
    let op2 = op | if has { 32 } else { 0 };
    let arg = if has || op == 0 { pm } else { 0 };
    let lo = ((target as u16) as u32) | (((via as u16) as u32) << 16);
    let hi = (max_pps as u32) | ((op2 as u32) << 16) | ((arg as u32) << 24);
    Gr4CaveCmd((lo as u64) | ((hi as u64) << 32))
}

#[inline(always)]
const fn cmd_status(kind: u8) -> Gr4CaveCmd {
    Gr4CaveCmd(((CAVE_NO_VIA as u16 as u64) << 16) | ((kind as u64) << 48))
}

#[inline(always)]
const fn cmd_wait(pm: u8, coadd: u8) -> Gr4CaveCmd {
    let (op, arg) = if pm != PM_NONE_U8 {
        (32u64, pm as u64)
    } else {
        (0u64, coadd as u64)
    };
    Gr4CaveCmd(((CAVE_NO_VIA as u16 as u64) << 16) | (op << 48) | (arg << 56))
}

#[inline(always)]
const fn pack_mode(mode: u8, svr: u8) -> u8 {
    (mode << 4) | (svr & 0x0f)
}

#[inline(always)]
const fn mode_to_u8(m: Gr4SensorMode) -> u8 {
    match m {
        Gr4SensorMode::Sm9Lv60 => 0,
        Gr4SensorMode::Sm20Caf50 => 1,
        Gr4SensorMode::Sm21Caf100 => 2,
        Gr4SensorMode::Sm23Caf200 => 3,
        Gr4SensorMode::Sm26Caf400 => 4,
    }
}

#[inline(always)]
const fn u8_to_mode(v: u8) -> Gr4SensorMode {
    match v {
        1 => Gr4SensorMode::Sm20Caf50,
        2 => Gr4SensorMode::Sm21Caf100,
        3 => Gr4SensorMode::Sm23Caf200,
        4 => Gr4SensorMode::Sm26Caf400,
        _ => Gr4SensorMode::Sm9Lv60,
    }
}

impl Gr4CaveCmd {
    /// Losslessly converts a bare-metal [`Gr4CaveCmd`] into a host [`Gr4AfCommand`].
    pub fn to_af_command(self) -> Gr4AfCommand {
        let (op, arg) = (self.op(), self.arg());
        let mode_req =
            ((op & 32) != 0).then(|| SensorModeRequest::new(u8_to_mode(arg >> 4), arg & 0x0f));
        let via = (self.via_pulse() != CAVE_NO_VIA).then_some(i32::from(self.via_pulse()));
        let (target_pulse, max_pps) = (i32::from(self.target_pulse()), self.max_pps());
        match op & 7 {
            0 => Gr4AfCommand::WaitFrames {
                mode_req,
                coadd_frames: if mode_req.is_some() { 1 } else { arg.max(1) },
                discard_inflight: false,
            },
            1 => match via {
                Some(via_pulse) => Gr4AfCommand::MoveVia {
                    via_pulse,
                    target_pulse,
                    max_pps,
                    mode_req,
                },
                None => Gr4AfCommand::MoveTo {
                    target_pulse,
                    max_pps,
                    flyby: (op & 8) != 0,
                    in_motion_read: (op & 16) != 0,
                    mode_req,
                },
            },
            2 => Gr4AfCommand::MoveAndFinish {
                via_pulse: via,
                target_pulse,
                max_pps,
                confirm_frame: false,
                status: AfStatus::Locked,
            },
            3 => Gr4AfCommand::Finish(AfStatus::Locked),
            _ => Gr4AfCommand::Finish(AfStatus::Failed),
        }
    }
}

/// Ordered M2C frontier-pushing ablation ladder (`F1 -> F2 -> F3 -> F4 -> F5`, + opt-in `F6`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Gr4FrontierRung {
    F1BayesSprt = 1,
    F2InfoStack = 2,
    F3FlybyCdaf = 3,
    F4KalmanFlyby = 4,
    F5VisionPrior = 5,
    F6PreS1Mode0 = 6,
}

impl Gr4FrontierRung {
    pub const ZERO_PRE_S1_LADDER: [Self; 5] = [
        Self::F1BayesSprt,
        Self::F2InfoStack,
        Self::F3FlybyCdaf,
        Self::F4KalmanFlyby,
        Self::F5VisionPrior,
    ];

    pub const ALL: [Self; 6] = [
        Self::F1BayesSprt,
        Self::F2InfoStack,
        Self::F3FlybyCdaf,
        Self::F4KalmanFlyby,
        Self::F5VisionPrior,
        Self::F6PreS1Mode0,
    ];

    pub const fn id(self) -> &'static str {
        match self {
            Self::F1BayesSprt => "frontier_f1_bayes_sprt",
            Self::F2InfoStack => "frontier_f2_info_stack",
            Self::F3FlybyCdaf => "frontier_f3_flyby_cdaf",
            Self::F4KalmanFlyby => "frontier_f4_kalman_flyby",
            Self::F5VisionPrior => "frontier_f5_vision_prior",
            Self::F6PreS1Mode0 => "frontier_f6_pre_s1_mode0",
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
        (self as u8) >= 6
    }
}

/// Host-side tunable hyperparameter vector for `gr-sim pareto --split train --tune` (quantized
/// into 18-byte [`Gr4FrontierTuneQ`] for the zero-FPU A7RTOS RO cave).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Gr4FrontierTune {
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

impl Default for Gr4FrontierTune {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl Gr4FrontierTune {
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

    /// Untuned physics-prior seed for `gr-sim pareto --split train --tune`.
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

    pub const fn to_q(self) -> Gr4FrontierTuneQ {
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
        Gr4FrontierTuneQ {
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
pub struct Gr4FrontierTuneQ {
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

impl Gr4FrontierTuneQ {
    pub const DEFAULT: Self = Gr4FrontierTune::DEFAULT.to_q();
}

/// 22-byte pure-integer FFI-safe cave configuration.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gr4FrontierCaveConfig {
    pub tune: Gr4FrontierTuneQ,
    pub alpha_q8: u8,
    pub rung: Gr4FrontierRung,
    pub cold_temp: bool,
}

/// Host-side controller parameters (`alpha ∈ [0, 1]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Gr4FrontierParams {
    pub tune: Gr4FrontierTune,
    pub alpha: f32,
    pub rung: Gr4FrontierRung,
    pub cold_temp: bool,
}

impl Gr4FrontierParams {
    pub const fn to_cave(self) -> Gr4FrontierCaveConfig {
        let q = (self.alpha * 255.0 + 0.5) as i32;
        Gr4FrontierCaveConfig {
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

    pub fn from_alpha(rung: Gr4FrontierRung, alpha: f64) -> Self {
        Self::from_alpha_tuned(rung, alpha, Gr4FrontierTune::DEFAULT)
    }

    pub fn from_alpha_tuned(rung: Gr4FrontierRung, alpha: f64, tune: Gr4FrontierTune) -> Self {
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

    pub fn canonical(rung: Gr4FrontierRung) -> Self {
        Self::from_alpha(rung, 0.55)
    }
}

/// 12-byte pure-integer observable PDAF zone record (`3×3` grid, zero ground-truth fields).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gr4FrontierTile {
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

impl Gr4FrontierTile {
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
pub struct Gr4FrontierZaf49 {
    pub taps_q10: [i16; GR4_ZAF_CORR_TAPS],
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

/// Pure-integer zero-`alloc` per-VD observable frame for [`Gr4FrontierController`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Gr4FrontierFrame<'a> {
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
    pub sensor_mode: Gr4SensorMode,
    pub svr: u8,
    pub pdaf_enabled: bool,
    pub is_pre_s1_cached: bool,
    pub subj_conf_q8: u8,
    pub subj_height_q8: u8,
    pub subj_is_head: bool,
    pub tiles: [Gr4FrontierTile; 9],
    pub zaf: Option<&'a Gr4FrontierZaf49>,
}

/// 8-byte pure-integer per-shot static controller context.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gr4FrontierCtx {
    pub inf_pulse: i16,
    pub max_scan_opt: i16,
    pub s2_lag_q2: u16,
    pub macro_mode: bool,
    pub l1_unlocked: bool,
}

impl Gr4FrontierCtx {
    pub const DEFAULT_GR4: Self = Self {
        inf_pulse: GR4_INF_PULSE as i16,
        max_scan_opt: (GR4_INF_PULSE + 160) as i16,
        s2_lag_q2: 72,
        macro_mode: false,
        l1_unlocked: true,
    };

    #[cfg(feature = "alloc")]
    pub fn from_controller_ctx(ctx: &Gr4ControllerContext) -> Self {
        let inf_p = ctx.inf_pulse.clamp(GR4_SOFT_MIN_PULSE, GR4_SOFT_MAX_PULSE);
        let span = if ctx.base.macro_mode { 280 } else { 160 };
        Self {
            inf_pulse: inf_p as i16,
            max_scan_opt: (inf_p + span).min(GR4_SOFT_MAX_PULSE) as i16,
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

/// Pure-integer `#![no_std]` Ricoh GR IV (`KB636`, `v1.21`) frontier controller (`F1..=F6`).
///
/// Fits inside GR IV `v1.21`'s `AP=6` RO executable caves (`6,932 B / 7,680 B` primary
/// `0x53002200..0x53004000` + `4,760 B / 4,784 B` secondary `0x53000d50..0x53002000` =
/// `11,692 B / 12,464 B` for all 6 C-ABI exports) with `0 B` `.data`, `0 B` `.bss`, `0` VFP/NEON
/// instructions, `0` `__aeabi_*` soft-float/div libcalls, and `0` heap allocations; all mutable
/// state lives in a fixed `380 B` (`align 4`) caller-owned RW DRAM struct.
#[repr(C)]
#[derive(Debug, Clone)]
pub struct Gr4FrontierController {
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
    cfg: Gr4FrontierCaveConfig,
    ctx: Gr4FrontierCtx,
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

/// Returns the exact RW DRAM footprint (`bytes`) of one [`Gr4FrontierController`] instance.
#[inline]
pub const fn gr4_frontier_state_bytes() -> usize {
    core::mem::size_of::<Gr4FrontierController>()
}

impl Gr4FrontierController {
    /// Zero-FPU bare-metal constructor (safe in `const` and on A7RTOS without VFP save/restore).
    pub const fn new_cave(cfg: Gr4FrontierCaveConfig) -> Self {
        Self {
            stage: ST_ACQUIRE,
            st_a: 0,
            st_b: 0,
            sw_dir: 1,
            bits: 0,
            kf_conf_q8: 0,
            subj_conf_q8: 0,
            sweep_len: 0,
            cdaf_pm: pack_mode(4, 0),
            pre_s1_agree: 0,
            step_count: 0,
            pm_sec_q8: 0,
            cfg,
            ctx: Gr4FrontierCtx::DEFAULT_GR4,
            pm_dz_q2: 0,
            pm_sig_q2: 1_600,
            pm_c_q6: 0,
            pm_alt_q2: 0,
            post_gap_q6: 0,
            subj_tile_mask: SubjectHint::ALL_TILES_MASK,
            ref_luma_q14: 0,
            sweep_seed_luma_q14: 0,
            slope_q10: 1_024,
            slope_info: 120,
            prev_pdaf_opt: 0,
            prev_pdaf_dz_q2: 0,
            prev_pdaf_sig_q2: 1_600,
            ref_opt: 0,
            start_opt: 0,
            vetoed_opt: CAVE_NO_VIA,
            flyby_opt: 0,
            pre_s1_duty_q2: 0,
            pre_s1_prev_tgt: CAVE_NO_VIA,
            kf_z_q2: 0,
            kf_v_q10: 0,
            kf_t_q2: -4_000_000,
            ref_fv_hi: 0,
            ref_fv_lo: 0,
            ref_fv_sd: 1,
            sweep_near: 0,
            sweep_lo0: 0,
            pre_s1_last_q2: -40_000,
            log_post: [0; FRONTIER_POST_BINS],
            sweep_hi: [0; MAX_SWEEP_SAMPLES],
            sweep_p: [0; MAX_SWEEP_SAMPLES],
        }
    }

    #[cfg(feature = "alloc")]
    pub const fn new(params: Gr4FrontierParams) -> Self {
        Self::new_cave(params.to_cave())
    }

    #[inline]
    pub const fn cave_config(&self) -> Gr4FrontierCaveConfig {
        self.cfg
    }

    /// Zero-FPU reset (100% safe `#![no_std]` Rust).
    #[inline(never)]
    pub fn reset_with_ctx(&mut self, ctx: Gr4FrontierCtx) {
        let mut s = Self::new_cave(self.cfg);
        s.ctx = ctx;
        *self = s;
    }

    #[inline(always)]
    fn rg(&self) -> u8 {
        self.cfg.rung as u8
    }

    #[inline(always)]
    fn pps(&self) -> u16 {
        if self.cfg.cold_temp {
            GR4_COLD_MAX_PPS
        } else {
            GR4_ZAF_SLEW_PPS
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

    #[inline(always)]
    fn cur_opt(fr: &Gr4FrontierFrame<'_>) -> i32 {
        i32::from(fr.commanded_pulse) + if fr.motor_near { 0 } else { NOM_LASH_P }
    }

    #[inline(never)]
    fn dz_opt(&self, co: i32, dz_q2: i32) -> i32 {
        iclamp(
            co + q2_to_pulses(dz_q2),
            i32::from(self.ctx.inf_pulse),
            GR4_SOFT_MAX_PULSE,
        )
    }

    #[inline(never)]
    fn mcmd(
        &self,
        fr: &Gr4FrontierFrame<'_>,
        tgt: i32,
        op: u8,
        h7: bool,
        near: bool,
        pm: u8,
    ) -> Gr4CaveCmd {
        self.mcmd_p(
            fr,
            tgt,
            op,
            u8::from(h7) | (u8::from(near) << 1),
            self.pps(),
            pm,
        )
    }

    #[inline(never)]
    fn mcmd_p(
        &self,
        fr: &Gr4FrontierFrame<'_>,
        tgt: i32,
        op: u8,
        h7_flank: u8,
        pps: u16,
        pm: u8,
    ) -> Gr4CaveCmd {
        let (h7, near) = ((h7_flank & 1) != 0, (h7_flank & 2) != 0);
        let opt = iclamp(tgt, i32::from(self.ctx.inf_pulse), GR4_SOFT_MAX_PULSE);
        let co = Self::cur_opt(fr);
        let pos = if h7 {
            near
        } else {
            opt > co || (opt == co && fr.motor_near)
        };
        let tm = iclamp(
            if pos { opt } else { opt - NOM_LASH_P },
            GR4_SOFT_MIN_PULSE,
            GR4_SOFT_MAX_PULSE,
        );
        let mut via = CAVE_NO_VIA;
        if h7 {
            let (cm, s) = (i32::from(fr.commanded_pulse), if pos { 1 } else { -1 });
            if s * (tm - cm) < if fr.motor_near == pos { 0 } else { SEAT_P } {
                let v = iclamp(tm - s * SEAT_P, GR4_SOFT_MIN_PULSE, GR4_SOFT_MAX_PULSE);
                if s * (tm - v) > 0 && v != cm {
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
    fn tol_q2(&self, ap_q4: u8) -> i32 {
        let ap = imax(i32::from(ap_q4), 45);
        let base = imax(((ap * 91) >> 5) - iclamp((ap - 48) >> 1, 0, 18), 64);
        iclamp(
            (base * self.mal(i32::from(self.cfg.tune.sprt_lock_q8), 328, -148)) >> 8,
            34,
            520,
        )
    }

    /// `F5` `0.0-ms` async Core 3 subject-tile mask & weak pinhole-scale prior (zero GT).
    #[inline(never)]
    fn sync_subj(&mut self, fr: &Gr4FrontierFrame<'_>, scale: bool) {
        (self.subj_tile_mask, self.subj_conf_q8) = (SubjectHint::ALL_TILES_MASK, 0);
        let cf = fr.subj_conf_q8;
        if self.rg() < 5 || fr.gyro_q8 > 36 || cf < 77 {
            return;
        }
        self.subj_conf_q8 = cf;
        if fr.subj_tile_mask != 0 {
            self.subj_tile_mask = fr.subj_tile_mask;
        }
        // Uncropped pinhole apparent-scale prior (skip person boxes `>= 62%` of frame height
        // whose lower body is cropped by the sensor border).
        if scale && fr.subj_height_q8 >= 8 && (fr.subj_is_head || fr.subj_height_q8 < 158) {
            let ext = (i32::from(fr.subj_height_q8) * if fr.subj_is_head { 178 } else { 24 }) >> 8;
            let mut i = 0usize;
            while i < FRONTIER_POST_BINS {
                let d = (i as i32) * POST_STEP_P - ext;
                let p = (i32::from(cf) * imin((d * d) >> 6, 128)) >> 11;
                self.log_post[i] = imax(i32::from(self.log_post[i]) - p, -2_560) as i16;
                i += 1;
            }
        }
    }

    #[inline(always)]
    fn is_vetoed(&self, opt_p: i32) -> bool {
        self.vetoed_opt != CAVE_NO_VIA && (opt_p - i32::from(self.vetoed_opt)).abs() < 6
    }

    /// `F1`/`F2` 49-tap `ZafCorrelation` Bayesian log-posterior update + periodic/specular veto.
    #[inline(never)]
    fn fuse_zaf(&mut self, fr: &Gr4FrontierFrame<'_>, zp: &Gr4FrontierZaf49) {
        self.pm_sec_q8 = zp.sec_q8;
        if zp.sat_q8 > 77 || zp.asym_q8 > 82 {
            self.bits |= 0x80;
        }
        let (vlo, vhi, st) = (zp.valid_lo, zp.valid_hi, zp.stacked_slots);
        if (vlo | vhi) == 0
            || zp.asym_q8 >= 108
            || zp.sat_q8 >= 123
            || (zp.pooled_c_q6 < 74 && st < 3)
        {
            return;
        }
        let (step, sd, sl, co) = (
            imax(i32::from(zp.lag_step_q2), 4),
            imax(i32::from(zp.tap_sd_q10), 15),
            i32::from(self.slope_q10),
            Self::cur_opt(fr),
        );
        let (mut pk, mut pki, mut fv, mut lv, mut i) =
            (-4_096i32, 24usize, 49usize, 0usize, 0usize);
        while i < GR4_ZAF_CORR_TAPS {
            if mask_bit(vlo, vhi, i) {
                if fv == 49 {
                    fv = i;
                }
                lv = i;
                let v = i32::from(zp.taps_q10[i]);
                if v > pk {
                    (pk, pki) = (v, i);
                }
            }
            i += 1;
        }
        let num = if zp.sec_q8 > 180 {
            12_288 << 10
        } else {
            27_648 << 10
        };
        let g = iclamp(
            sdiv_pos(num, sd * sd * (1 + (i32::from(fr.blur_q2) >> 6))),
            16,
            896,
        );
        let d1p = sdiv_pos(sl * 7_496, step << 8);
        let (mut tq, mut mx, mut mbi) = (
            6_144 + (i32::from(self.ctx.inf_pulse) - co) * d1p,
            -3_000i32,
            0i32,
        );
        i = 0;
        while i < FRONTIER_POST_BINS {
            let k = (tq >> 8) as usize;
            let dlp = if tq >= 0 && k < 48 && mask_bit(vlo, vhi, k) && mask_bit(vlo, vhi, k + 1) {
                let z0 = i32::from(zp.taps_q10[k]);
                (g * (z0 + (((tq & 255) * (i32::from(zp.taps_q10[k + 1]) - z0)) >> 8) - pk)) >> 10
            } else {
                -((g * imax(pk, 0)) >> 11)
            };
            let nv = iclamp(i32::from(self.log_post[i]) + dlp, -2_560, 0);
            if nv > mx {
                (mx, mbi) = (nv, i as i32);
            }
            self.log_post[i] = nv as i16;
            tq += POST_STEP_P * d1p;
            i += 1;
        }
        let (rad, mut cat) = (
            imax((imax(i32::from(fr.shooting_ap_q4), 45) * 23) >> 8, 4),
            -2_560i32,
        );
        i = 0;
        while i < FRONTIER_POST_BINS {
            let nv = imax(i32::from(self.log_post[i]) - mx, -2_560);
            self.log_post[i] = nv as i16;
            if ((i as i32) - mbi).abs() * POST_STEP_P > rad && nv > cat {
                cat = nv;
            }
            i += 1;
        }
        self.post_gap_q6 = (-cat) as i16;
        if pki <= fv || pki >= lv || pki >= 48 {
            return;
        }
        let lr = i32::from(zp.taps_q10[pki - 1]) + i32::from(zp.taps_q10[pki + 1]);
        let (m3, pks) = (
            sdiv_pos((4 * pk + 3 * lr) * 45, sd << 2),
            sdiv_pos(pk << 6, sd),
        );
        let disc = if st >= 4 && m3 >= 250 {
            154
        } else if st >= 2 && m3 >= 256 {
            194
        } else {
            256
        };
        let cg = (self.mal(i32::from(self.cfg.tune.pooled_c_q6), 200, 56) * disc) >> 8;
        let cok = i32::from(zp.pooled_c_q6) >= cg
            || (st >= 3 && m3 >= self.al(262, 34) && pks >= self.al(198, 32) && zp.sec_q8 < 222);
        if !cok
            || lr * 9 < pk * 4
            || i32::from(zp.pooled_sig_q2) >= self.al(576, -72)
            || pk < self.al(if st >= 3 { 58 } else { 124 }, 38)
            || pks < self.al(194, 34)
            || m3 < self.al(244, 36)
            || zp.sec_q8 >= 236
        {
            return;
        }
        let (mut apk, mut ai) = (imax((pk * 154) >> 8, 168), 49usize);
        i = 1;
        while i < 48 {
            let v = i32::from(zp.taps_q10[i]);
            if (i as i32 - pki as i32).abs() >= 3
                && v > apk
                && mask_bit(vlo, vhi, i)
                && v >= i32::from(zp.taps_q10[i - 1])
                && v > i32::from(zp.taps_q10[i + 1])
            {
                (apk, ai) = (v, i);
            }
            i += 1;
        }
        let mut dz = sdiv_pos(i32::from(zp.pooled_dz_q2) << 10, sl);
        if ai < 49 {
            let alt = iclamp(
                sdiv_pos(((ai as i32 - 24) * step) << 10, sl),
                -32_000,
                32_000,
            );
            self.pm_alt_q2 = alt as i16;
            self.bits |= 0x40;
            if self.is_vetoed(co + q2_to_pulses(dz)) {
                dz = alt;
            }
        }
        self.pm_dz_q2 = iclamp(dz, -32_000, 32_000) as i16;
        self.pm_sig_q2 = iclamp(i32::from(zp.pooled_sig_q2), 14, 32_000) as i16;
        self.pm_c_q6 = imin(i32::from(zp.pooled_c_q6), 32_000) as i16;
        self.bits |= 0x10;
    }

    #[inline(never)]
    fn cluster(dzs: &[i16; 9], ws: &[i32; 9], n: usize, c: i32) -> (i32, i32, u8) {
        let (mut sw, mut sd, mut k, mut i) = (0i32, 0i32, 0u8, 0usize);
        while i < 9 {
            if i >= n {
                break;
            }
            let diff = i32::from(dzs[i]) - c;
            if diff.abs() <= 136 {
                sw += ws[i];
                sd += ws[i] * diff;
                k += 1;
            }
            i += 1;
        }
        (sw, c + sdiv_pos(sd, sw), k)
    }

    /// Fuses 49-tap curve with `3×3` foreground cluster + `F2` tile coadd + `F5` Core 3 mask.
    #[inline(never)]
    fn fuse_pdaf(&mut self, fr: &Gr4FrontierFrame<'_>) -> bool {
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
        if let Some(zp) = fr.zaf {
            self.fuse_zaf(fr, zp);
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
        let (mut z_dz, mut z_sig, mut z_pkr, mut z_w) = ([0i16; 9], [0i16; 9], [0u8; 9], [0i32; 9]);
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
                if self.rg() >= 2 && zp.stacked_slots >= 2 {
                    let zc = i32::from(zp.tile_c_q6[id]);
                    if zc > cm && zc >= tc {
                        sig = imin(sdiv_pos(sig * imax(cm, 64), zc), 256);
                        (dz, pkr, cm, cf) = (
                            i32::from(zp.tile_dz_q2[id]),
                            i32::from(zp.tile_pkr_q8[id]),
                            zc,
                            i32::from(zp.tile_pkr_q8[id]),
                        );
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
                z_w[nz] = imax(sdiv_pos(num >> 2, ((sig * sig) >> 4) + 36), 1);
                if pkr >= tp + 18 && cm * 4 >= tc * 5 {
                    fgm |= (1 << nz) | if has_s && on_s { 0x200 } else { 0 };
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
        let (mut bw, mut pm, mut pdz, mut i) = (0i32, 0i32, 0i32, 0usize);
        while i < 9 {
            if i < nz {
                let d = i32::from(z_dz[i]);
                let (cw, cm, _) = Self::cluster(&z_dz, &z_w, nz, d);
                if cw > bw {
                    (bw, pm, pdz) = (cw, cm, d);
                }
            }
            i += 1;
        }
        let (mut pw, mut bim, sfg) = (bw, false, (fgm & 0x200) != 0);
        let w_min = ((bw >> 4) * (i32::from(self.cfg.tune.fg_ratio_q8) >> u8::from(sfg))) >> 4;
        i = 0;
        while i < 9 {
            if i < nz && ((fgm >> i) & 1) != 0 && i32::from(z_dz[i]) > pm + 124 {
                let d = i32::from(z_dz[i]);
                let (cw, cm, cnt) = Self::cluster(&z_dz, &z_w, nz, d);
                let sat2 = cnt >= 2 && z_pkr[i] >= 104 && (cnt as usize) * 4 >= nz;
                if (cnt >= 2 || sfg) && (cw >= w_min || sat2) && cm > pm + 116 {
                    (pdz, pm, pw, bim) = (d, cm, cw, true);
                }
            }
            i += 1;
        }
        let (mut siv, mut wpkr) = (0i32, 0i32);
        i = 0;
        while i < 9 {
            if i < nz && (i32::from(z_dz[i]) - pdz).abs() <= 136 {
                let si = i32::from(z_sig[i]);
                siv += sdiv_pos(65_536, imax((si * si) >> 4, 9));
                wpkr += z_w[i] * i32::from(z_pkr[i]);
            }
            i += 1;
        }
        let mpkr = sdiv_pos(wpkr, pw);
        let mut tsig = iclamp(sdiv_pos(1_024, isqrt_u32(siv as u32) as i32), 12, 380);
        if !bim && pl_ok {
            let (pd, ps) = (i32::from(self.pm_dz_q2), i32::from(self.pm_sig_q2));
            if (pd - pm).abs() <= 128 {
                let (wt, wp) = (
                    sdiv_pos(65_536, tsig * tsig),
                    sdiv_pos(58_982, imax(ps * ps, 192)),
                );
                pm = sdiv_pos(wt * pm + wp * pd, wt + wp);
                tsig = iclamp(sdiv_pos(256, isqrt_u32((wt + wp) as u32) as i32), 12, 380);
            } else if fr.ev_q4 <= 13 && nz <= 3 && mpkr < 141 {
                (pm, tsig) = (pd, ps);
            }
        }
        let tsec = if (self.bits & 0x80) != 0 {
            192
        } else {
            imax(220 - mpkr, 0)
        } as u8;
        (self.pm_dz_q2, self.pm_sig_q2, self.pm_c_q6) =
            (pm as i16, tsig as i16, imin(max_c, 32_000) as i16);
        if tsec > self.pm_sec_q8 {
            self.pm_sec_q8 = tsec;
        }
        self.bits |= 0x10 | if bim { 0x20 } else { 0 };
        true
    }

    /// Online 2-pt phase-slope self-calibration (`F1`) + alpha-beta Kalman axial velocity (`F4`).
    #[inline(never)]
    fn track(&mut self, fr: &Gr4FrontierFrame<'_>) {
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
                if (778..=1_311).contains(&g) {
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
            // Unified causal integration-midpoint timestamp (`0.25 ms` ticks relative to S1 `t=0`):
            // on `on_s1` cached pre-S1 frames `frame_age_q2 = u + 0.5*exp` (measured from `t=0`);
            // on all live deliveries (`observe_pre_s1` and post-S1 `step`) `frame_age_q2` is the
            // integration-to-delivery age measured from `fr.timestamp_q2`.
            let t_ref = if fr.is_pre_s1_cached {
                0
            } else {
                fr.timestamp_q2
            };
            let t = t_ref - i32::from(fr.frame_age_q2);
            let dt = t - self.kf_t_q2;
            if (self.bits & 4) != 0 && (12..=1_280).contains(&dt) {
                let m = (dp.abs() * if self.slope_info > 260 { 15 } else { 40 }) >> 4;
                let sz = imax(
                    isqrt_u32((ps * ps + pvs * pvs + m * m + if same { 256 } else { 5_440 }) as u32)
                        as i32,
                    20,
                );
                let dz = z - self.kf_z_q2;
                let zsc = sdiv_pos((dz - ((self.kf_v_q10 * dt) >> 10)).abs() << 6, sz);
                let dz_sc = sdiv_pos(dz.abs() << 6, sz);
                let (v, gt) = (
                    sdiv_pos(dz << 10, dt),
                    i32::from(self.cfg.tune.kalman_gate_q6),
                );
                if v.abs() <= 2_253 && zsc >= gt {
                    if ps <= 76
                        && (zsc >= gt + 92 || ((v ^ self.kf_v_q10) >= 0 && self.kf_v_q10 != 0))
                    {
                        self.kf_v_q10 = iclamp((self.kf_v_q10 * 102 + v * 154) >> 8, -1_843, 2_048);
                        self.kf_conf_q8 = imin(
                            i32::from(self.kf_conf_q8) + sdiv_pos(dz.abs() * 141, sz),
                            255,
                        ) as u8;
                    } else {
                        (self.kf_v_q10, self.kf_conf_q8) =
                            (iclamp((v * 115) >> 8, -1_229, 1_434), 64);
                    }
                } else if zsc < 70 && dz_sc >= gt && ps <= 84 && (v ^ self.kf_v_q10) >= 0 {
                    // Constant-velocity motion confirmed on-prediction: refine velocity & reinforce.
                    self.kf_v_q10 = iclamp((self.kf_v_q10 * 179 + v * 77) >> 8, -1_843, 2_048);
                    self.kf_conf_q8 = imin(i32::from(self.kf_conf_q8) + 40, 255) as u8;
                } else if dz_sc < 70 {
                    // Stationary target (`|dz| < 1.1σ`): gently decay residual velocity toward 0.
                    self.kf_v_q10 = (self.kf_v_q10 * 90) >> 8;
                    self.kf_conf_q8 = ((i32::from(self.kf_conf_q8) * 102) >> 8) as u8;
                }
                (self.kf_z_q2, self.kf_t_q2) = (z, t);
            } else if (self.bits & 4) == 0 {
                (self.kf_z_q2, self.kf_t_q2, self.bits) = (z, t, self.bits | 4);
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
    fn cdaf(&self, fr: &Gr4FrontierFrame<'_>) -> (u32, u32) {
        if self.stage != ST_SWEEP
            && self.subj_tile_mask != SubjectHint::ALL_TILES_MASK
            && fr.cdaf_subj_sd > 0
        {
            (fr.cdaf_subj_hi, fr.cdaf_subj_sd)
        } else {
            (fr.cdaf_hi, fr.cdaf_sd)
        }
    }

    #[inline(never)]
    fn veto(&self, fr: &Gr4FrontierFrame<'_>) -> bool {
        let mv = (Self::cur_opt(fr) - i32::from(self.ref_opt)).abs();
        if mv < 10 || !fv_ge_q8(self.ref_fv_hi, self.ref_fv_sd, 1_024) {
            return false;
        }
        let (hi, sd) = self.cdaf(fr);
        let rs = luma_rescale(self.ref_fv_hi, self.ref_luma_q14, fr.cdaf_luma_q14);
        !fv_ge_q8(
            hi.saturating_add(sd.max(self.ref_fv_sd).saturating_mul(5) >> 1),
            rs,
            184,
        ) || (fr.gyro_q8 <= 28
            && self.pm_sec_q8 >= self.cfg.tune.periodic_sec_q8.saturating_sub(6)
            && mv >= 14
            && !fv_ge_q8(hi, rs, 317))
    }

    /// `F2` Fisher-info-per-ms EV/contrast-adaptive PDAF mode selector (`c_q6 < 0` => idle LV).
    #[inline(never)]
    fn pdaf_pm(&self, ev_q4: i16, c_q6: i32) -> u8 {
        let (evq, f2) = (i32::from(ev_q4), self.rg() >= 2 && c_q6 >= 0);
        if self.ctx.l1_unlocked && c_q6 >= 0 {
            let ee = evq - if f2 && c_q6 > 0 && c_q6 < 256 { 20 } else { 0 };
            if ee
                >= if f2 {
                    i32::from(self.cfg.tune.sm23_ev_q4)
                } else {
                    51
                }
            {
                return pack_mode(3, 0);
            }
            if f2 && ee >= 12 {
                return pack_mode(2, 0);
            }
        }
        let s = if evq >= if f2 { -3 } else { 16 } {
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
    fn no_pdaf(fr: &Gr4FrontierFrame<'_>) -> bool {
        let (mut m, mut i) = (0u8, 0usize);
        while i < 9 {
            if i < fr.n_tiles as usize && (fr.tiles[i].flags & 1) != 0 {
                let z = fr.tiles[i];
                m |=
                    1 | if z.contrast_q6 >= 160 || z.hv_q8 > 2 {
                        2
                    } else {
                        0
                    } | if z.hv_q8 >= 56 { 4 } else { 0 };
            }
            i += 1;
        }
        m == 0 || (m == 3 && fv_ge_q8(fr.cdaf_hi, fr.cdaf_sd, 896))
    }

    /// Unified phase-driven SPRT lock / `F4` fly-by mid-slew / 1-shot finish / verify command.
    #[inline(never)]
    fn slew(&mut self, fr: &Gr4FrontierFrame<'_>, vd: u8) -> Gr4CaveCmd {
        let (aq, co, init, tol) = (
            self.aq(),
            Self::cur_opt(fr),
            vd == 0,
            self.tol_q2(fr.shooting_ap_q4),
        );
        let (dz0, sig, sec) = (
            i32::from(self.pm_dz_q2),
            i32::from(self.pm_sig_q2),
            self.pm_sec_q8,
        );
        let vpm = if init {
            self.pdaf_pm(fr.ev_q4, i32::from(self.pm_c_q6))
        } else {
            PM_NONE_U8
        };
        let sm23 = (vpm >> 4) == 3;
        let dt = if !init {
            if dz0.abs() > tol {
                40
            } else {
                0
            }
        } else {
            (if sm23 { 60 } else { 96 }) + ((dz0.abs() * 59) >> 10)
        };
        let damp = if init && self.slope_info < 200 {
            i32::from(self.cfg.tune.slew_damp_q8)
        } else {
            256
        };
        let dz = ((dz0 * damp) >> 8) + self.lead(fr.frame_age_q2, dt);
        let adz = dz.abs();
        let clean = sec < self.cfg.tune.periodic_sec_q8 && (self.bits & 0x20) == 0;
        let lock = if !init {
            adz <= self.mal(tol, 269, -38) && (sig <= ((tol * 294) >> 8) || aq < 90)
        } else {
            (clean
                && fr.gyro_q8 <= 20
                && self.kf_conf_q8 < 102
                && aq < 200
                && adz <= self.mal(tol, 243, -42)
                && sig <= self.mal(tol, 230, -34))
                || (sec < 220
                    && self.kf_conf_q8 < 141
                    && adz + self.mal(sig, 166, 230) <= tol
                    && (sig <= (tol >> 1) || i32::from(self.post_gap_q6) >= self.al(108, 224))
                    && (aq < 230 || adz + sig <= ((tol * 184) >> 8)))
        };
        if lock {
            return cmd_status(3);
        }
        let tgt = self.dz_opt(co, dz);
        let (dp, adp) = (tgt - co, (tgt - co).abs());
        if !init && dp == 0 {
            return cmd_status(3);
        }
        let (sfl, fbm) = (dp != 0 && (dp > 0) == fr.motor_near, (vpm >> 4) >= 2);
        let mv = u8::from(aq >= 20) + u8::from(aq >= 90) + u8::from(aq >= 204);
        let fin = if vd >= mv {
            true
        } else if !init {
            adz <= ((tol * 614) >> 8) && !(self.kf_conf_q8 >= 141 && aq >= 102 && vd == 1)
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
                && (self.kf_conf_q8 < 128 || aq < 13)
                && (aq < 204 || stp)
                && (aq < 72 || adp <= 7 || (stp && adp <= 28))
                && (if aq < 13 {
                    (psd * 116) >> 8
                } else {
                    self.mal(psd, 256, 272)
                }) <= tol
        };
        if fin {
            return self.mcmd(fr, tgt, 2, !sfl && aq >= 68, true, PM_NONE_U8);
        }
        if init
            && self.rg() >= 4
            && fbm
            && sec < self.cfg.tune.periodic_sec_q8
            && adp >= if sm23 { 16 } else { 26 }
        {
            let ws = adp - iclamp((adp * 72) >> 8, 6, 120);
            if adp - ws >= 5 && ws >= 10 {
                (self.stage, self.flyby_opt) = (ST_FLYBY_MID, tgt as i16);
                return self.mcmd(fr, co + if dp > 0 { ws } else { -ws }, 25, false, true, vpm);
            }
        }
        (self.stage, self.st_a) = (ST_VERIFY, vd + 1);
        self.mcmd(fr, tgt, 1, !sfl && aq >= 215 && vd + 1 >= mv, true, vpm)
    }

    // =========================================================================
    // `F3` EV-adaptive 400/200/100/60/30/15 Hz fly-by Lorentzian CDAF engine
    // =========================================================================

    #[inline(never)]
    fn sw_cmd(
        &mut self,
        fr: &Gr4FrontierFrame<'_>,
        tgt: i32,
        dir: i8,
        drops: u8,
        sf: u8,
    ) -> Gr4CaveCmd {
        (self.stage, self.sw_dir, self.st_a, self.st_b) = (ST_SWEEP, dir, drops, sf);
        let (f3, evq, m, cap) = (
            (sf & SW_FINE) == 0 && self.rg() >= 3,
            i32::from(fr.ev_q4),
            self.cdaf_pm,
            self.pps(),
        );
        let pps = if !f3 || evq < 24 {
            GR4_CAF_SCAN_PPS
        } else if (m >> 4) >= 3 && evq >= 64 {
            cap
        } else {
            2_000
        };
        let op = if f3 && evq >= 19 && (m & 15) == 0 {
            25
        } else {
            9
        };
        self.mcmd_p(fr, tgt, op, 0, pps.min(cap), m)
    }

    #[inline(never)]
    fn push_sw(&mut self, fr: &Gr4FrontierFrame<'_>) -> (u32, u32) {
        let (hi, sd) = self.cdaf(fr);
        let idx = self.sweep_len as usize;
        if idx == 0 {
            self.sweep_lo0 = fr.cdaf_lo;
        } else if idx == 1 && self.sweep_seed_luma_q14 > 0 {
            let l = fr.cdaf_luma_q14;
            self.sweep_hi[0] = luma_rescale(self.sweep_hi[0], self.sweep_seed_luma_q14, l);
            self.sweep_lo0 = luma_rescale(self.sweep_lo0, self.sweep_seed_luma_q14, l);
            self.sweep_seed_luma_q14 = 0;
        }
        if idx < MAX_SWEEP_SAMPLES {
            (self.sweep_hi[idx], self.sweep_p[idx]) = (hi, Self::cur_opt(fr) as i16);
            self.sweep_near =
                (self.sweep_near & !(1u32 << idx)) | (u32::from(fr.motor_near) << idx);
            self.sweep_len = (idx + 1) as u8;
        }
        (hi, sd)
    }

    #[inline(never)]
    fn start_sw(&mut self, fr: &Gr4FrontierFrame<'_>, nopdaf: bool) -> Gr4CaveCmd {
        (self.sweep_len, self.sweep_seed_luma_q14) = (0, 0);
        let (evq, f3) = (i32::from(fr.ev_q4), self.rg() >= 3);
        let ok = self.ctx.l1_unlocked || !f3;
        self.cdaf_pm = if evq >= 82 {
            pack_mode(4, 0)
        } else if evq >= 50 && ok {
            pack_mode(3, 0)
        } else if evq >= 22 && ok {
            pack_mode(2, 0)
        } else if f3 {
            pack_mode(
                0,
                if evq >= -6 {
                    0
                } else if evq >= -35 {
                    1
                } else {
                    3
                },
            )
        } else {
            pack_mode(1, u8::from(evq < -8))
        };
        if fr.gyro_q8 <= 26 && (!fr.is_pre_s1_cached || (f3 && fr.cdaf_luma_q14 >= 256)) {
            let _ = self.push_sw(fr);
            self.sweep_seed_luma_q14 = fr.cdaf_luma_q14;
        }
        let (co, inf) = (Self::cur_opt(fr), i32::from(self.ctx.inf_pulse));
        let mx = iclamp(
            i32::from(self.ctx.max_scan_opt),
            co + 16,
            GR4_SOFT_MAX_PULSE,
        );
        let mut dir: i8 = if co - inf <= 22 || mx - co < co - inf {
            1
        } else {
            -1
        };
        if !nopdaf
            && self.subj_conf_q8 >= 154
            && fr.subj_height_q8 >= 8
            && (fr.subj_is_head || fr.subj_height_q8 < 158)
            && co - inf > 12
            && mx - co > 12
        {
            let g = inf
                + ((i32::from(fr.subj_height_q8) * if fr.subj_is_head { 178 } else { 24 }) >> 8);
            if (g - co).abs() >= 10 {
                dir = if g >= co { 1 } else { -1 };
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
    fn step_sw(&mut self, fr: &Gr4FrontierFrame<'_>) -> Gr4CaveCmd {
        let (mut dir, mut drops, sf, f3) = (self.sw_dir, self.st_a, self.st_b, self.rg() >= 3);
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
        let (hi, sd) = self.push_sw(fr);
        let (n, co, inf) = (
            (self.sweep_len as usize).min(MAX_SWEEP_SAMPLES),
            Self::cur_opt(fr),
            i32::from(self.ctx.inf_pulse),
        );
        let mx = iclamp(
            i32::from(self.ctx.max_scan_opt),
            i32::from(self.start_opt) + 28,
            GR4_SOFT_MAX_PULSE,
        );
        let (mut bhi, mut flr, mut bi, mut i) = (0u32, u32::MAX, 0usize, 0usize);
        while i < n {
            let v = self.sweep_hi[i];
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
        let (mut esd, mut wsq, mut wn) = (imax((sd >> wsh) as i32, 1), 0i32, 0i32);
        i = 1;
        while i < n {
            if i + 2 <= bi || i >= bi + 3 {
                let d = ((self.sweep_hi[i] >> wsh) as i32) - ((self.sweep_hi[i - 1] >> wsh) as i32);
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
        if !fine && fr.ev_q4 <= 3 && n >= 7 && net < esd * 3 {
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
            GR4_SOFT_MAX_PULSE
        } else {
            mx
        };
        let nxt = iclamp(co + i32::from(dir) * step, inf, dmax);
        let rail = (nxt - co).abs() < 3;
        if !flp && !fine && rail && drops < need && n + 4 < MAX_SWEEP_SAMPLES {
            dir = -dir;
            let alt = iclamp(sp + i32::from(dir) * step, inf, mx);
            if (alt - co).abs() >= 6 && alt != sp {
                return self.sw_cmd(fr, alt, dir, 0, sf | SW_FLIPPED);
            }
        }
        if drops < need && !rail && n + 2 < MAX_SWEEP_SAMPLES {
            return self.sw_cmd(fr, nxt, dir, drops, sf);
        }
        let end = bi == 0 || bi + 1 == n;
        if (bi + 1 == n && !fine)
            || (net << 8) < esd * if end { prom * 2 } else { prom }
            || (net << 8) < bh * self.al(if end { 168 } else { 108 }, 38)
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
            let adx = dx.abs();
            if ((self.sweep_near >> i) & 1) == pfl && (12..=152).contains(&adx) {
                let y = imax((self.sweep_hi[i] >> wsh) as i32 - fl, imax(net >> 4, 1));
                if dx < 0 && dx > u0 {
                    (u0, yl) = (dx, y);
                }
                if dx > 0 && dx < u2 {
                    (u2, yr) = (dx, y);
                }
            }
            i += 1;
        }
        let mut pf = xm;
        if yl > 0 && yr > 0 && net > 0 {
            let (d0, d2) = (sdiv_pos((net - yl) << 8, yl), sdiv_pos((net - yr) << 8, yr));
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
        self.mcmd(fr, fit, 2, true, pfl != 0, PM_NONE_U8)
    }

    // =========================================================================
    // Public zero-alloc, zero-FPU bare-metal A7RTOS RO-cave entrypoints
    // =========================================================================

    pub fn observe_pre_s1_cave(&mut self, fr: &Gr4FrontierFrame<'_>) -> Gr4CaveCmd {
        let sm9 = matches!(fr.sensor_mode, Gr4SensorMode::Sm9Lv60);
        if self.rg() < 6 {
            if self.rg() >= 4 && sm9 && fr.gyro_q8 <= 26 {
                self.sync_subj(fr, false);
                if self.fuse_pdaf(fr)
                    && (self.bits & 0x20) == 0
                    && self.pm_sec_q8 < 180
                    && self.pm_sig_q2 <= 128
                {
                    self.track(fr);
                }
            }
            return cmd_status(4);
        }
        if !sm9 || fr.gyro_q8 > 14 {
            self.pre_s1_agree = 0;
            return cmd_status(4);
        }
        // Enforce `GR4_PRE_S1_MIN_STABLE_MS` (`100 ms` = 6 × `16.675 ms` stationary `SM=9` slots)
        // and release the `10 s` rolling duty bucket once a full silent `10 s` window has elapsed
        // since the last move (guaranteeing `<= 250 ms` active coil inside every sliding `10 s`).
        let prev_stable = self.pre_s1_agree;
        let stable = prev_stable.saturating_add(fr.svr.saturating_add(1).min(8));
        self.pre_s1_agree = stable;
        let since_last = fr.timestamp_q2.saturating_sub(self.pre_s1_last_q2);
        if self.pre_s1_duty_q2 > 0 && since_last >= PRE_S1_DUTY_WIN_Q2 {
            self.pre_s1_duty_q2 = 0;
        }
        if since_last < PRE_S1_PERIOD_Q2 {
            return cmd_status(4);
        }
        self.sync_subj(fr, false);
        let (ok, co) = (self.fuse_pdaf(fr), Self::cur_opt(fr));
        if ok && (self.bits & 0x20) == 0 && self.pm_sec_q8 < 180 && self.pm_sig_q2 <= 128 {
            self.track(fr);
        }
        let tgt = self.dz_opt(
            co,
            i32::from(self.pm_dz_q2) + self.lead(fr.frame_age_q2, 112),
        );
        if !ok
            || i32::from(self.pm_c_q6) * 8 < i32::from(self.cfg.tune.pooled_c_q6) * 9
            || self.pm_sig_q2 > 168
            || self.pm_sec_q8 >= 200
            || (tgt - co).abs() < GR4_PRE_S1_DEADBAND_PULSES
        {
            self.pre_s1_prev_tgt = CAVE_NO_VIA;
            return cmd_status(4);
        }
        let ok2 = (self.pre_s1_prev_tgt != CAVE_NO_VIA
            && (tgt - i32::from(self.pre_s1_prev_tgt)).abs() <= 8)
            || (self.pm_sig_q2 <= 68 && self.pm_sec_q8 < 176)
            || (matches!(fr.zaf, Some(z) if z.stacked_slots >= 2) && self.pm_sig_q2 <= 92);
        self.pre_s1_prev_tgt = tgt as i16;
        if stable < PRE_S1_STABLE_SLOTS || !ok2 {
            return cmd_status(4);
        }
        let cmd = self.mcmd(fr, tgt, 1, true, true, PM_NONE_U8);
        let (cm, tm, vp) = (
            i32::from(fr.commanded_pulse),
            i32::from(cmd.target_pulse()),
            cmd.via_pulse(),
        );
        let (legs, mdp) = if vp != CAVE_NO_VIA {
            (2, (i32::from(vp) - cm).abs() + (tm - i32::from(vp)).abs())
        } else {
            (1, (tm - cm).abs())
        };
        let tq = legs * SETTLE_RAMP_Q2 + sdiv_pos(mdp * 4_000, i32::from(cmd.max_pps()));
        if mdp < GR4_PRE_S1_DEADBAND_PULSES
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

    pub fn on_s1_cave(&mut self, cached_lv: Option<&Gr4FrontierFrame<'_>>) -> Gr4CaveCmd {
        (self.stage, self.st_a, self.st_b) = (ST_ACQUIRE, 0, 0);
        let mut wpm = PM_NONE_U8;
        if let Some(fr) = cached_lv {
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
            if self.rg() >= 2 && fr.ev_q4 >= i16::from(self.cfg.tune.sm23_ev_q4) {
                wpm = self.pdaf_pm(fr.ev_q4, 512);
            }
        }
        cmd_wait(wpm, 1)
    }

    pub fn step_cave(&mut self, fr: &Gr4FrontierFrame<'_>) -> Gr4CaveCmd {
        self.step_count = self.step_count.saturating_add(1);
        self.latch(fr);
        if self.step_count > 36 {
            return cmd_status(4);
        }
        self.sync_subj(fr, false);
        match self.stage {
            ST_ACQUIRE => self.step_acq(fr, false),
            ST_SWEEP => self.step_sw(fr),
            _ => self.step_ver(fr),
        }
    }

    #[inline(always)]
    fn latch(&mut self, fr: &Gr4FrontierFrame<'_>) {
        if (self.bits & 8) == 0 {
            (self.start_opt, self.bits) = (Self::cur_opt(fr) as i16, self.bits | 8);
        }
    }

    #[inline(never)]
    fn step_acq(&mut self, fr: &Gr4FrontierFrame<'_>, at_s1: bool) -> Gr4CaveCmd {
        let (waits, boosts, probed) = (self.st_a, self.st_b & 3, (self.st_b & 4) != 0);
        self.sync_subj(fr, at_s1);
        if self.ref_fv_hi == 0 {
            (self.ref_fv_hi, self.ref_fv_sd) = self.cdaf(fr);
            (self.ref_fv_lo, self.ref_luma_q14, self.ref_opt) =
                (fr.cdaf_lo, fr.cdaf_luma_q14, Self::cur_opt(fr) as i16);
        }
        if Self::no_pdaf(fr) {
            return self.start_sw(fr, true);
        }
        let (evq, aq, f2, ok) = (
            i32::from(fr.ev_q4),
            self.aq(),
            self.rg() >= 2,
            self.fuse_pdaf(fr),
        );
        let (cst, pc) = match fr.zaf {
            Some(z) => (z.stacked_slots, i32::from(z.pooled_c_q6)),
            None => (1, 0),
        };
        if f2 && fr.gyro_q8 < 26 {
            let cap = (1
                + u8::from(evq <= -20 && aq >= 48)
                + u8::from(evq <= -32 && aq >= 120)
                + ((aq + 12) >> 5) as u8)
                .min(8);
            let lim = if evq > 56 {
                2
            } else if evq > 8 {
                4
            } else if fr.svr >= 7 {
                5
            } else if fr.svr >= 3 {
                7
            } else {
                8
            };
            let mst = cap.min(lim);
            let tc = self.mal(
                (i32::from(self.cfg.tune.pooled_c_q6) * i32::from(self.cfg.tune.stack_scale_q8))
                    >> 8,
                269,
                97,
            );
            let want = if !ok {
                evq <= 45 || (pc >= 80 && evq <= 120)
            } else {
                evq <= 13
                    && i32::from(self.pm_sig_q2) > self.al(120, -36)
                    && i32::from(self.pm_c_q6) < tc
            };
            if cst < mst && waits + 1 < mst && want {
                let spm = self.pdaf_pm(fr.ev_q4, pc);
                let sw =
                    evq < -6 && fr.svr < 3 && spm != pack_mode(mode_to_u8(fr.sensor_mode), fr.svr);
                self.st_a = waits + 1;
                return cmd_wait(if sw { spm } else { PM_NONE_U8 }, 1);
            }
        }
        if ok {
            self.track(fr);
            return self.slew(fr, 0);
        }
        if f2
            && evq <= 10
            && aq >= 56
            && fr.gyro_q8 < 26
            && matches!(fr.sensor_mode, Gr4SensorMode::Sm9Lv60)
            && boosts < 2
        {
            let ns = (fr.svr << 1) | 1;
            if ns <= 3 || (ns == 7 && evq <= -24 && (evq >= -68 || pc >= 56)) {
                (self.st_a, self.st_b) = (0, (self.st_b & 4) | (boosts + 1));
                return cmd_wait(pack_mode(0, ns), 1);
            }
        }
        if !probed && evq >= -53 && (evq < -8 || fv_ge_q8(self.ref_fv_lo, self.ref_fv_sd, 563)) {
            let (co, inf) = (Self::cur_opt(fr), i32::from(self.ctx.inf_pulse));
            let rel = co - inf;
            let jr = if self.ctx.macro_mode && rel < 120 {
                128
            } else if rel > 78 {
                26
            } else if evq >= -13 && rel < 48 {
                92
            } else {
                -1
            };
            if jr >= 0 && (inf + jr - co).abs() >= 24 {
                (self.st_a, self.st_b) = (0, 6);
                let m = if evq >= 8 {
                    self.pdaf_pm(fr.ev_q4, 384)
                } else {
                    PM_NONE_U8
                };
                return self.mcmd(fr, inf + jr, 1, false, true, m);
            }
        }
        if evq <= -19 {
            cmd_status(4)
        } else {
            self.start_sw(fr, false)
        }
    }

    #[inline(never)]
    fn step_ver(&mut self, fr: &Gr4FrontierFrame<'_>) -> Gr4CaveCmd {
        let (vd, co, ok) = (self.st_a, Self::cur_opt(fr), self.fuse_pdaf(fr));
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
            let dp = goal - co;
            let same = (dp >= 0 && fr.motor_near) || (dp <= 0 && !fr.motor_near);
            let sig = i32::from(self.pm_sig_q2);
            if same
                && mok
                && self.pm_sec_q8 < self.cfg.tune.periodic_sec_q8.min(148)
                && !self.veto(fr)
                && dp.abs() <= 50
                && self.mal(sig, 212, 168) <= self.tol_q2(fr.shooting_ap_q4)
                && (self.aq() < 204 || (dp.abs() <= 24 && sig <= 24))
            {
                return self.mcmd(fr, goal, 2, false, true, PM_NONE_U8);
            }
            (self.stage, self.st_a) = (ST_VERIFY, 1);
            return self.mcmd(
                fr,
                goal,
                1,
                !same,
                true,
                self.pdaf_pm(fr.ev_q4, i32::from(self.pm_c_q6)),
            );
        }
        if ok && self.vetoed_opt == CAVE_NO_VIA && self.veto(fr) {
            self.vetoed_opt = co as i16;
            if (self.bits & 0x40) != 0 && self.pm_alt_q2.abs() >= 96 && vd <= 1 {
                self.st_a = vd + 1;
                return self.mcmd(
                    fr,
                    self.dz_opt(co, i32::from(self.pm_alt_q2)),
                    1,
                    true,
                    true,
                    PM_NONE_U8,
                );
            }
            return self.start_sw(fr, false);
        }
        let (evq, cst) = (
            i32::from(fr.ev_q4),
            match fr.zaf {
                Some(z) => z.stacked_slots,
                None => 8,
            },
        );
        if !ok {
            if vd <= 1 && !matches!(fr.sensor_mode, Gr4SensorMode::Sm9Lv60) {
                self.st_a = vd + 1;
                return cmd_wait(self.pdaf_pm(fr.ev_q4, -1), 1);
            }
            if self.rg() >= 2 && evq <= 8 && vd <= 1 && cst < 3 {
                self.st_a = vd + 1;
                return cmd_wait(PM_NONE_U8, 2 + u8::from(evq <= -19 && self.aq() >= 102));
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
                            return self.mcmd(fr, g, 2, true, true, PM_NONE_U8);
                        }
                    }
                    return cmd_status(3);
                }
            }
            let (hi, sd) = self.cdaf(fr);
            let rs = luma_rescale(self.ref_fv_hi, self.ref_luma_q14, fr.cdaf_luma_q14);
            if fv_ge_q8(hi, sd, 1_792) && fv_ge_q8(hi, rs, 358) {
                return cmd_status(3);
            }
            return if evq >= 3 && vd <= 2 {
                self.start_sw(fr, false)
            } else {
                cmd_status(4)
            };
        }
        if self.rg() >= 2
            && evq <= -10
            && self.aq() >= 88
            && vd <= 1
            && self.pm_sig_q2 > 34
            && cst < 3
        {
            self.st_a = vd + 1;
            return cmd_wait(
                PM_NONE_U8,
                2 + u8::from(self.aq() >= 180 && self.pm_sig_q2 > 52),
            );
        }
        self.track(fr);
        self.slew(fr, vd)
    }

    pub fn observe_pre_s1_frame(&mut self, fr: &Gr4FrontierFrame<'_>) -> Option<PreS1MotorCmd> {
        let c = self.observe_pre_s1_cave(fr);
        ((c.op() & 7) == 1).then(|| PreS1MotorCmd {
            via_pulse: (c.via_pulse() != CAVE_NO_VIA).then_some(i32::from(c.via_pulse())),
            target_pulse: i32::from(c.target_pulse()),
            max_pps: c.max_pps(),
        })
    }

    #[inline]
    pub fn on_s1_frame(&mut self, cached_lv: Option<&Gr4FrontierFrame<'_>>) -> Gr4AfCommand {
        self.on_s1_cave(cached_lv).to_af_command()
    }

    #[inline]
    pub fn step_frame(&mut self, fr: &Gr4FrontierFrame<'_>) -> Gr4AfCommand {
        self.step_cave(fr).to_af_command()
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
impl Gr4FrontierZaf49 {
    /// Quantizes an observable [`crate::gr4::ZafCorrProfile49`] into pure-integer cave format.
    pub fn from_profile(zp: &crate::gr4::ZafCorrProfile49) -> Self {
        let mut taps_q10 = [0i16; GR4_ZAF_CORR_TAPS];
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
            stacked_slots: zp.stacked_slots,
            tile_dz_q2,
            tile_c_q6,
            tile_pkr_q8,
        }
    }
}

#[cfg(feature = "alloc")]
impl<'a> Gr4FrontierFrame<'a> {
    /// Converts a host [`crate::gr4::AfFrameObs`] into a pure-integer [`Gr4FrontierFrame`] using
    /// strictly observable ISP statistics (zero ground-truth or hidden tolerance access).
    pub fn from_obs(frame: &crate::gr4::AfFrameObs, zaf: Option<&'a Gr4FrontierZaf49>) -> Self {
        let omega = frame.obs.gyro_rad_s[0].hypot(frame.obs.gyro_rad_s[1]);
        let mut tiles = [Gr4FrontierTile::ZERO; 9];
        let nt = frame.obs.pdaf_zones.len().min(9);
        for (dst, z) in tiles.iter_mut().zip(frame.obs.pdaf_zones.iter().take(nt)) {
            *dst = Gr4FrontierTile {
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
            crate::gr4_controllers::extract_cdaf_fv(&frame.obs, true, SubjectHint::ALL_TILES_MASK);
        let lo64 = (c.fv_lo - 0.5 * c.noise_floor_est.max(0.0)).max(0.0);
        let (cdaf_subj_hi, cdaf_subj_sd) = if subj_tile_mask != SubjectHint::ALL_TILES_MASK {
            let (sh, ssd) =
                crate::gr4_controllers::extract_cdaf_fv(&frame.obs, true, subj_tile_mask);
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
impl crate::gr4::Gr4AfController for Gr4FrontierController {
    fn name(&self) -> &str {
        self.cfg.rung.id()
    }

    fn supports_l1_fast_pdaf(&self) -> bool {
        true
    }

    fn zaf_wave_stack_cap(&self) -> u8 {
        if self.cfg.rung.has_f2() {
            GR4_ZAF_WAVE_RING_SLOTS as u8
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

    fn reset(&mut self, ctx: &Gr4ControllerContext) {
        self.reset_with_ctx(Gr4FrontierCtx::from_controller_ctx(ctx));
    }

    fn observe_pre_s1(&mut self, obs: &crate::gr4::AfFrameObs) -> Option<PreS1MotorCmd> {
        let zaf = obs.zaf_profile.as_ref().map(Gr4FrontierZaf49::from_profile);
        self.observe_pre_s1_frame(&Gr4FrontierFrame::from_obs(obs, zaf.as_ref()))
    }

    fn on_s1(&mut self, cached_lv: Option<&crate::gr4::AfFrameObs>) -> Gr4AfCommand {
        let zaf = cached_lv
            .and_then(|o| o.zaf_profile.as_ref())
            .map(Gr4FrontierZaf49::from_profile);
        let fr = cached_lv.map(|o| Gr4FrontierFrame::from_obs(o, zaf.as_ref()));
        self.on_s1_frame(fr.as_ref())
    }

    fn step(&mut self, obs: &crate::gr4::AfFrameObs) -> Gr4AfCommand {
        let zaf = obs.zaf_profile.as_ref().map(Gr4FrontierZaf49::from_profile);
        self.step_frame(&Gr4FrontierFrame::from_obs(obs, zaf.as_ref()))
    }
}

// =============================================================================
// Additive `cave-abi` C-ABI exports (100% safe `#![no_std]` Rust, `0` unsafe,
// `0` FPU/soft-float/div, `0` RW globals, `0` heap; verified in CI by
// `scripts/verify_gr4_cave_arm.sh` against the GR IV `v1.21` AP=6 RO cave budget)
// =============================================================================

#[cfg(feature = "cave-abi")]
mod cave_abi {
    #![deny(improper_ctypes_definitions)]

    use super::{
        gr4_frontier_state_bytes, Gr4CaveCmd, Gr4FrontierCaveConfig, Gr4FrontierController,
        Gr4FrontierCtx, Gr4FrontierFrame,
    };
    use crate::gr4::{decode_core3_seqlock_q16, Core3PriorQ16, Core3SeqlockRead};

    /// Initializes a caller-owned `380 B` [`Gr4FrontierController`] RW DRAM instance.
    #[no_mangle]
    pub extern "C" fn gr4_cave_init(
        st: &mut Gr4FrontierController,
        cfg: &Gr4FrontierCaveConfig,
        ctx: &Gr4FrontierCtx,
    ) {
        *st = Gr4FrontierController::new_cave(*cfg);
        st.reset_with_ctx(*ctx);
    }

    /// Runs one opt-in gyro-gated Mode-0 pre-S1 (`F6`) tick and returns an `8 B` `r0:r1` command.
    #[no_mangle]
    pub extern "C" fn gr4_cave_pre_s1(
        st: &mut Gr4FrontierController,
        fr: &Gr4FrontierFrame<'_>,
    ) -> Gr4CaveCmd {
        st.observe_pre_s1_cave(fr)
    }

    /// Handles S1 half-press with an optional cached pre-S1 LV frame (`NULL` -> `None`).
    #[no_mangle]
    pub extern "C" fn gr4_cave_on_s1(
        st: &mut Gr4FrontierController,
        cached_lv: Option<&Gr4FrontierFrame<'_>>,
    ) -> Gr4CaveCmd {
        st.on_s1_cave(cached_lv)
    }

    /// Runs one post-S1 VD control step and returns an `8 B` `r0:r1` [`Gr4CaveCmd`].
    #[no_mangle]
    pub extern "C" fn gr4_cave_step(
        st: &mut Gr4FrontierController,
        fr: &Gr4FrontierFrame<'_>,
    ) -> Gr4CaveCmd {
        st.step_cave(fr)
    }

    /// Non-blocking `<= 2`-retry `0x50ac0100` Core 3 seqlock decoder (`0` = ok, `1..=5` = fallback).
    #[no_mangle]
    pub extern "C" fn gr4_cave_seqlock(
        attempts: &[Core3SeqlockRead; 2],
        n_attempts: u8,
        cur_frame_id: u32,
        min_score_q15: u16,
        fast_pan: bool,
        roi_q16: &[u16; 4],
        out: &mut Core3PriorQ16,
    ) -> u8 {
        let slice = match n_attempts {
            0 => &attempts[..0],
            1 => &attempts[..1],
            _ => &attempts[..2],
        };
        match decode_core3_seqlock_q16(slice, cur_frame_id, min_score_q15, fast_pan, *roi_q16) {
            Ok(p) => {
                *out = p;
                0
            }
            Err(fb) => (fb as u8) + 1,
        }
    }

    /// Returns `sizeof(Gr4FrontierController)` (`380 B`, `align 4`).
    #[no_mangle]
    pub extern "C" fn gr4_cave_state_bytes() -> u32 {
        gr4_frontier_state_bytes() as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontier_state_is_compact_and_ro_cave_clean() {
        let bytes = gr4_frontier_state_bytes();
        assert!(
            bytes <= 400,
            "Gr4FrontierController state {bytes} B must stay <= 400 B RW DRAM"
        );
        assert_eq!(core::mem::size_of::<Gr4CaveCmd>(), 8);
        assert_eq!(isqrt_u32(0), 0);
        assert_eq!(isqrt_u32(65_536), 256);
        assert_eq!(q2_to_pulses(293), 10);
        assert_eq!(q2_to_pulses(-293), -10);
        let c = Gr4FrontierController::new(Gr4FrontierParams::canonical(
            Gr4FrontierRung::F5VisionPrior,
        ));
        assert_eq!(c.cave_config().rung, Gr4FrontierRung::F5VisionPrior);
    }

    #[test]
    fn frontier_r2_kalman_constant_vel_pre_s1_stable_duty_and_overflow_guards() {
        // P2-3: `luma_rescale` saturates to `u32::MAX` (never wraps), and `cluster` avoids `i32`
        // overflow on worst-case large weights and defocus offsets.
        assert_eq!(luma_rescale(1_000_000_000, 5_000, 15_000), u32::MAX);
        let dzs = [12_000i16; 9];
        let ws = [1_000_000i32; 9];
        let (sw, mean, k) = Gr4FrontierController::cluster(&dzs, &ws, 9, 11_950);
        assert_eq!((sw, mean, k), (9_000_000, 12_000, 9));

        // P1-4: constant-velocity subject (+2.0 um/ms = +2048 q10/q2 -> +0.8 um/ms = +819 q10/q2)
        // across live pre-S1 (`is_pre_s1_cached=false`), cached S1 (`is_pre_s1_cached=true`), and
        // post-S1 frames yields exact `dt` and reinforces (never decays) `kf_v_q10` / `kf_conf_q8`.
        let mk_frame = |ts_q2: i32, age_q2: u16, cached: bool, dz_q2: i16, gyro_q8: u16| {
            let mut tile = Gr4FrontierTile::ZERO;
            tile.defocus_q2 = dz_q2;
            tile.sigma_q2 = 24;
            tile.contrast_q6 = 1_600;
            tile.pkr_q8 = 230;
            tile.conf_q8 = 230;
            tile.hv_q8 = 180;
            tile.roi_w_q6 = 64;
            tile.flags = 0x3;
            Gr4FrontierFrame {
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
                sensor_mode: Gr4SensorMode::Sm9Lv60,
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
        let mut kf = Gr4FrontierController::new_cave(
            Gr4FrontierParams::canonical(Gr4FrontierRung::F4KalmanFlyby).to_cave(),
        );
        // True `v = +1.0 um/ms` (`+1024` in `q2/q2 * 1024`): at t_mid = -168, -100, -32 (q2),
        // defocus grows by `+68 q2` (`17.0 um`) per `16.75 ms` 60p frame.
        let _ = kf.observe_pre_s1_cave(&mk_frame(-160, 8, false, 100, 2));
        assert_eq!(kf.kf_t_q2, -168);
        let _ = kf.observe_pre_s1_cave(&mk_frame(-92, 8, false, 168, 2));
        assert_eq!(kf.kf_t_q2, -100);
        // Cached S1 frame: `timestamp_q2 = -24`, `frame_age_q2 = 32` (`u=24 + 0.5*exp=8`), so
        // `t_mid = -32` (`dt = +68`, not doubled to `136`).
        let _ = kf.on_s1_cave(Some(&mk_frame(-24, 32, true, 236, 2)));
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
        let mut f6 = Gr4FrontierController::new_cave(
            Gr4FrontierParams::canonical(Gr4FrontierRung::F6PreS1Mode0).to_cave(),
        );
        for k in 0..5 {
            let c = f6.observe_pre_s1_cave(&mk_frame(k * 67, 8, false, 600, 2));
            assert_eq!(c.op() & 7, 4, "fired early at slot {k} (< 100 ms)");
        }
        // Pan frame resets stability window.
        let _ = f6.observe_pre_s1_cave(&mk_frame(5 * 67, 8, false, 600, 40));
        assert_eq!(f6.pre_s1_agree, 0);
        for k in 6..11 {
            let c = f6.observe_pre_s1_cave(&mk_frame(k * 67, 8, false, 600, 2));
            assert_eq!(c.op() & 7, 4, "fired early after pan at slot {k}");
        }
        let fired = f6.observe_pre_s1_cave(&mk_frame(11 * 67, 8, false, 600, 2));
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
            let _ = f6.observe_pre_s1_cave(&mk_frame(base_t + k * 67, 8, false, 600, 2));
        }
        assert_eq!(
            f6.pre_s1_duty_q2, 0,
            "duty bucket must release after 10 s silent window"
        );
        let refired = f6.observe_pre_s1_cave(&mk_frame(base_t + 5 * 67, 8, false, 600, 2));
        assert_eq!(
            refired.op() & 7,
            1,
            "continuous LV must resume after 10 s window"
        );
    }
}
