//! Clean-room `#![no_std]` Fujifilm X-Processor 5 stock autofocus reproduction
//! (`fuji_x100vi`, `fuji_xt30iii` + XF 23mm f/2 R WR, `fuji_xt30iii_xc15_45` + XC 15-45mm OIS PZ).
//!
//! Key behavioral properties:
//! - **2-stage symmetric trapezoidal actuator kinematics** with in-place stage-1 peak velocity
//!   update, `v_p > 0` cruise guard (zero division by zero at `P = 1`), `1 / v_min_ramp`
//!   1-step physical floor, and exact discrete start/stop/command overhead.
//! - **Position- and zoom-dependent `um/step`** across an 11-point sensitivity curve.
//! - **11-stop PDAF F-number calibration table** (`f/1.0..f/32.0`), disabling PDAF cleanly past
//!   the cutoff into hybrid CAF, plus aperture-normalized low-light floors
//!   (`-7.0 + 2*log2(N)` PDAF, `-4.0 + 2*log2(N)` CDAF; `+4.0 EV` with X100VI ND engaged).
//! - **4-slot predictive phase-drive horizon** (`alpha-beta-gamma`) and **10-state hybrid CAF**
//!   fallback (including weak-peak and pan-focus low-contrast terminations).
//! - **AF-C Custom Sets 1-5** (all 15/15 parameters, default Set 1) plus Set 6 custom.
//! - **5-stage subject/face/eye state machine** with mutually exclusive `FaceEye` vs. `Subject`,
//!   `30 Hz` (`20 Hz` dim) async cadence, `3x8` part priority table, saved/pending ROI switch
//!   hysteresis (`T_hold`), `900 ms` exit hold, `0.06 * box_size` stabilizer deadzone, and
//!   color/IoU inanimate fallback (`IoU >= 0.25`, `color_sim >= 0.65`). Zero obstacle mask,
//!   lens-only focus.

use super::{
    cdaf_snr, finite_f32, finite_f64, luma_to_dn, parabolic_peak_3pt, round_half_away_i32,
    StockAfConfig, StockAfDescriptor, StockAreaMode, StockDetection, StockFocusMode, StockFrameObs,
    StockPlantBounds, StockProvenance, StockRoi, StockStepOutput, StockSubjectPart,
};
use crate::types::{AfCommand, AfStatus};
use serde::{Deserialize, Serialize};

pub const FUJI_X100VI_DESCRIPTOR: StockAfDescriptor = StockAfDescriptor {
    profile_id: "fuji_x100vi",
    label: "Fujifilm X100VI Hybrid AF (Clean-Room Model)",
    short_label: "X100VI Hybrid AF",
    mechanism_summary: "X-Trans 1D horizontal green-masked PDAF (0.0417 pair density, -5 EV @ f/2) \
        + 10-state hybrid CAF, 4-slot alpha-beta-gamma AF-C (Sets 1-5, default Set 1), 5-stage \
        subject/eye hysteresis, and derated 23.66 mm unit-focus drive (no obstacle mask, lens-only).",
    provenance: StockProvenance::FirmwarePlusSpec,
    detection: "30 Hz (20 Hz dim) CNN; mutually exclusive Face/Eye or 6-class Subject, 3x8 priority",
    tracking: "Saved/pending ROI hold (T_hold), 900 ms exit, 6% deadzone; color/IoU fallback",
    fusion: "11-stop 1D PDAF (g=0.90, 1.15/1.45 DoF lock) + 4-slot predictor + 10-state CAF",
    drive: "8,400 pps (16.88 mm/s), 1.08 m/s^2 2-stage trapezoid, 15.55 ms overhead, 2.01-1.90 um/st",
    has_eye_af: true,
    has_subject_dnn: true,
    uses_obstacle_mask: false,
    uses_axial_ibis: false,
};

pub const FUJI_XT30III_XF23_DESCRIPTOR: StockAfDescriptor = StockAfDescriptor {
    profile_id: "fuji_xt30iii",
    label: "Fujifilm X-T30 III + XF 23/2 Hybrid AF (Clean-Room Model)",
    short_label: "X-T30 III XF23 AF",
    mechanism_summary: "X-Trans 4 1D horizontal PDAF (0.0417 pair density, -5 EV @ f/2) + \
        10-state hybrid CAF, 4-slot alpha-beta-gamma AF-C (Sets 1-5), 5-stage subject/eye \
        hysteresis, and fast internal-focus XF 23mm f/2 stepper (no obstacle mask, lens-only).",
    provenance: StockProvenance::FirmwarePlusSpec,
    detection:
        "30 Hz (20 Hz dim) CNN; mutually exclusive Face/Eye or 6-class Subject, 3x8 priority",
    tracking: "Saved/pending ROI hold (T_hold), 900 ms exit, 6% deadzone; color/IoU fallback",
    fusion: "11-stop 1D PDAF (g=0.90, 1.15/1.45 DoF lock) + 4-slot predictor + 10-state CAF",
    drive: "14,000 pps (43.4 mm/s), 12.9 m/s^2 2-stage trapezoid, 16.0 ms overhead, 3.10 um/st",
    has_eye_af: true,
    has_subject_dnn: true,
    uses_obstacle_mask: false,
    uses_axial_ibis: false,
};

pub const FUJI_XT30III_XC15_45_DESCRIPTOR: StockAfDescriptor = StockAfDescriptor {
    profile_id: "fuji_xt30iii_xc15_45",
    label: "Fujifilm X-T30 III + XC 15-45 Hybrid AF (Clean-Room Model)",
    short_label: "X-T30 III XC15-45 AF",
    mechanism_summary: "X-Trans 4 1D horizontal PDAF (0.0417 pair density, -3.39/-2.03 EV @ \
        f/3.5-5.6) + 10-state hybrid CAF, 4-slot AF-C (Sets 1-5), 5-stage subject/eye hysteresis, \
        and XC 15-45mm OIS PZ stepper (no obstacle mask, lens-only).",
    provenance: StockProvenance::FirmwarePlusSpec,
    detection:
        "30 Hz (20 Hz dim) CNN; mutually exclusive Face/Eye or 6-class Subject, 3x8 priority",
    tracking: "Saved/pending ROI hold (T_hold), 900 ms exit, 6% deadzone; color/IoU fallback",
    fusion: "11-stop 1D PDAF (g=0.90, 1.15/1.45 DoF lock) + 4-slot predictor + 10-state CAF",
    drive: "14,000 pps (35.5-57.4 mm/s), 10.6-17.1 m/s^2, 12.41 ms overhead, 2.54-4.10 um/st",
    has_eye_af: true,
    has_subject_dnn: true,
    uses_obstacle_mask: false,
    uses_axial_ibis: false,
};

/// 11-stop PDAF aperture calibration grid (`f/1.0..f/32.0`).
pub const FUJI_PDAF_F_STOPS: [f64; 11] =
    [1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0, 11.0, 16.0, 22.0, 32.0];

/// Relative PDAF confidence weight across [`FUJI_PDAF_F_STOPS`] (0 past `f/32.0`).
const FUJI_PDAF_F_WEIGHTS: [f64; 11] =
    [1.0, 1.0, 1.0, 1.0, 0.98, 0.95, 0.90, 0.80, 0.65, 0.45, 0.30];

/// `3x8` subject-part priority table indexed by `[row][StockSubjectPart::index()]`:
/// - Row 0: human `FaceEye` (`Eye > Face > Head > Body > Whole`).
/// - Row 1: `Subject` with eye enabled (`Eye > Cockpit/Helmet/Head > Face > Body > Whole`).
/// - Row 2: `Subject` vehicle / eye disabled (`Cockpit/Helmet/Head > Face > Body > Whole`).
pub const FUJI_PART_PRIORITY: [[u8; 8]; 3] = [
    [8, 8, 6, 5, 0, 0, 3, 1],
    [8, 8, 4, 6, 6, 7, 3, 1],
    [0, 0, 4, 6, 7, 8, 3, 1],
];

/// Tracking-sensitivity (`TS = 0..=4`) hold delay lookup in milliseconds.
const TS_HOLD_MS: [f64; 5] = [50.0, 180.0, 350.0, 650.0, 1_000.0];
/// Speed-tracking-sensitivity (`STS = 0..=2`) `(alpha, beta, gamma)` gains.
const STS_GAINS: [(f64, f64, f64); 3] =
    [(0.55, 0.18, 0.00), (0.66, 0.28, 0.03), (0.78, 0.42, 0.08)];

const TAU_PD_HI: f64 = 0.55;
const TAU_PD_LO: f64 = 0.25;
const TAU_PD_SKIP: f64 = 0.82;
const GAIN_PD: f64 = 0.90;
const MAX_PD_ITERS: u8 = 3;
const EPS_LOCK_AFS: f64 = 1.15;
const EPS_LOCK_AFC: f64 = 1.45;
const EPS_DEADBAND_AFC: f64 = 0.45;
const DIM_MARGIN_EV: f64 = 1.5;
const SUBJECT_EXIT_HOLD_MS: f64 = 900.0;
const SUBJECT_SWITCH_SCORE_MARGIN: f32 = 0.08;
const SUBJECT_DEADZONE_FRAC: f32 = 0.06;
const MIN_PDAF_CELL_W: f32 = 1.0 / 25.0;
const MIN_PDAF_CELL_H: f32 = 1.0 / 17.0;
const MAX_CAF_SAMPLES: usize = 32;

/// Fujifilm X-Processor 5 camera/lens variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FujiModel {
    X100Vi,
    Xt30IiiXf23,
    Xt30IiiXc15_45,
}

/// 2-stage symmetric trapezoidal actuator drive specification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FujiDriveSpec {
    pub v1_pps: u32,
    pub a1_pps2: u32,
    pub v2_pps: u32,
    pub a2_pps2: u32,
    pub v_min_ramp_pps: u32,
    pub scan_pps: u16,
    pub quiet_pps: u16,
    pub pre_ms: u32,
    pub post_ms: u32,
    pub cmd_us: u32,
}

impl FujiModel {
    /// Returns the 2-stage drive specification (cold-derated when `cold == true`).
    pub const fn drive_spec(self, cold: bool) -> FujiDriveSpec {
        match self {
            Self::X100Vi => FujiDriveSpec {
                v1_pps: 2_000,
                a1_pps2: 666_667,
                v2_pps: if cold { 7_400 } else { 8_400 },
                a2_pps2: if cold { 444_890 } else { 538_397 },
                v_min_ramp_pps: 1_000,
                scan_pps: 2_600,
                quiet_pps: 1_400,
                pre_ms: 5,
                post_ms: 10,
                cmd_us: 300,
            },
            Self::Xt30IiiXf23 => FujiDriveSpec {
                v1_pps: 4_000,
                a1_pps2: 4_000_000,
                v2_pps: if cold { 12_000 } else { 14_000 },
                a2_pps2: 4_169_708,
                v_min_ramp_pps: 1_000,
                scan_pps: 4_880,
                quiet_pps: 3_520,
                pre_ms: 5,
                post_ms: 2,
                cmd_us: 5_000,
            },
            Self::Xt30IiiXc15_45 => FujiDriveSpec {
                v1_pps: 4_000,
                a1_pps2: 4_000_000,
                v2_pps: 14_000,
                a2_pps2: 4_169_708,
                v_min_ramp_pps: 1_000,
                scan_pps: 14_000,
                quiet_pps: 3_520,
                pre_ms: 5,
                post_ms: 2,
                cmd_us: 3_000,
            },
        }
    }

    /// Position- and zoom-dependent image-plane sensitivity `k_z(z, u)` in `um/step`.
    pub fn um_per_step_at(self, pos: i32, inf_pulse: i32, zoom_frac: f32) -> f64 {
        let z = f64::from(finite_f32(zoom_frac, 0.0).clamp(0.0, 1.0));
        let (k_inf, k_mfd, mfd_rel) = match self {
            Self::X100Vi => (2.010, 1.898, 2_868.0),
            Self::Xt30IiiXf23 => (3.10, 3.10, 866.0),
            Self::Xt30IiiXc15_45 => (
                2.538 + z * (4.103 - 2.538),
                1.515 + z * (2.905 - 1.515),
                1_514.0 + z * (1_759.0 - 1_514.0),
            ),
        };
        let u = (f64::from(pos.saturating_sub(inf_pulse)) / mfd_rel).clamp(0.0, 1.0);
        // 11-point piecewise-linear grid over u in [0, 1].
        let scaled = u * 10.0;
        let idx = (libm::floor(scaled) as usize).min(9);
        let frac = scaled - (idx as f64);
        let s0 = k_inf + (idx as f64) * 0.1 * (k_mfd - k_inf);
        let s1 = k_inf + ((idx + 1) as f64) * 0.1 * (k_mfd - k_inf);
        s0 + frac * (s1 - s0)
    }

    pub const fn descriptor(self) -> &'static StockAfDescriptor {
        match self {
            Self::X100Vi => &FUJI_X100VI_DESCRIPTOR,
            Self::Xt30IiiXf23 => &FUJI_XT30III_XF23_DESCRIPTOR,
            Self::Xt30IiiXc15_45 => &FUJI_XT30III_XC15_45_DESCRIPTOR,
        }
    }

    pub const fn has_built_in_4stop_nd(self) -> bool {
        matches!(self, Self::X100Vi)
    }
}

/// Exact discrete start/stop/command overhead in microseconds:
/// `I_start * (t_cmd + 1000*t_pre_ms) + I_stop * (1000*t_post_ms + floor(0.80*t_cmd) + 5)`.
pub const fn fuji_move_overhead_us(spec: &FujiDriveSpec, start: bool, stop: bool) -> u64 {
    let s = if start {
        spec.cmd_us as u64 + 1_000 * (spec.pre_ms as u64)
    } else {
        0
    };
    let e = if stop {
        1_000 * (spec.post_ms as u64) + ((spec.cmd_us as u64) * 4) / 5 + 5
    } else {
        0
    };
    s + e
}

/// Output of [`fuji_trapezoid_move`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FujiMoveTiming {
    pub r1_steps: u32,
    pub r2_steps: u32,
    pub cruise_steps: u32,
    pub peak_vel_pps: f64,
    pub motion_ms: f64,
    pub overhead_ms: f64,
    pub total_ms: f64,
}

fn trap_stage(rem: u32, v_lo: f64, v_hi: f64, accel: u32) -> (u32, f64, f64) {
    if accel == 0 {
        return (0, v_hi, 0.0);
    }
    let a = f64::from(accel);
    let dv2 = (v_hi * v_hi - v_lo * v_lo).max(0.0);
    let mut r = libm::floor(dv2 / (2.0 * a)).clamp(0.0, f64::from(u32::MAX / 2)) as u32;
    let v_out = if rem < 2 * r {
        r = rem / 2;
        libm::sqrt((v_lo * v_lo + 2.0 * a * f64::from(r)).max(0.0))
    } else {
        v_hi
    };
    let t_s = if r > 0 {
        (v_out - v_lo).max(0.0) / a
    } else {
        0.0
    };
    (r, v_out, t_s)
}

/// Computes the 2-stage symmetric trapezoidal move timing for `pulses` steps.
///
/// Updates `v1_slot` in place (so e.g. X100VI at `P = 3` peaks at `~1,155 pps`, not `2,000 pps`),
/// guards `v_p > 0` against division by zero, and applies a `1 / v_min_ramp` (or `1 / v2` when
/// `v_min_ramp == 0`) physical floor when `P == 1 && v_p == 0`.
pub fn fuji_trapezoid_move(
    pulses: u32,
    spec: &FujiDriveSpec,
    start: bool,
    stop: bool,
) -> FujiMoveTiming {
    if pulses == 0 {
        return FujiMoveTiming {
            r1_steps: 0,
            r2_steps: 0,
            cruise_steps: 0,
            peak_vel_pps: 0.0,
            motion_ms: 0.0,
            overhead_ms: 0.0,
            total_ms: 0.0,
        };
    }
    let v2 = f64::from(spec.v2_pps);
    let mut v1_slot = f64::from(spec.v1_pps.min(spec.v2_pps));
    let mut v_p = v2;
    let mut r1 = 0u32;
    let mut r2 = 0u32;
    let mut t1 = 0.0f64;
    let mut t2 = 0.0f64;

    if spec.v2_pps >= spec.v_min_ramp_pps && (spec.a1_pps2 > 0 || spec.a2_pps2 > 0) {
        if v1_slot > 0.0 {
            let (sr1, sv1, st1) = trap_stage(pulses, 0.0, v1_slot, spec.a1_pps2);
            r1 = sr1;
            v1_slot = sv1;
            t1 = st1;
            v_p = v1_slot;
        }
        if pulses > 2 * r1 && v2 > v1_slot {
            let (sr2, sv2, st2) = trap_stage(pulses - 2 * r1, v1_slot, v2, spec.a2_pps2);
            r2 = sr2;
            v_p = sv2;
            t2 = st2;
        }
    }

    let ramp_total = 2u32.saturating_mul(r1.saturating_add(r2));
    let (cruise, t_c) = if v_p > 0.0 && pulses > ramp_total {
        let c = pulses - ramp_total;
        (c, f64::from(c) / v_p)
    } else {
        (0, 0.0)
    };
    let mut t_move_s = 2.0 * (t1 + t2) + t_c;
    if pulses == 1 && v_p <= 0.0 {
        let floor_v = if spec.v_min_ramp_pps > 0 {
            spec.v_min_ramp_pps
        } else {
            spec.v2_pps.max(1)
        };
        t_move_s = 1.0 / f64::from(floor_v);
    }
    let motion_ms = t_move_s * 1_000.0;
    let overhead_ms = (fuji_move_overhead_us(spec, start, stop) as f64) * 1e-3;
    FujiMoveTiming {
        r1_steps: r1,
        r2_steps: r2,
        cruise_steps: cruise,
        peak_vel_pps: v_p,
        motion_ms,
        overhead_ms,
        total_ms: overhead_ms + motion_ms,
    }
}

/// Interpolates the 11-stop PDAF aperture gain; returns `0.0` (PDAF disabled) past `f/32.0`.
pub fn fuji_pdaf_f_stop_gain(aperture_f: f64) -> f64 {
    if !aperture_f.is_finite() || aperture_f <= 0.0 || aperture_f > FUJI_PDAF_F_STOPS[10] {
        return 0.0;
    }
    if aperture_f <= FUJI_PDAF_F_STOPS[0] {
        return FUJI_PDAF_F_WEIGHTS[0];
    }
    for i in 0..10 {
        let f0 = FUJI_PDAF_F_STOPS[i];
        let f1 = FUJI_PDAF_F_STOPS[i + 1];
        if aperture_f <= f1 {
            let t = (aperture_f - f0) / (f1 - f0);
            return FUJI_PDAF_F_WEIGHTS[i]
                + t * (FUJI_PDAF_F_WEIGHTS[i + 1] - FUJI_PDAF_F_WEIGHTS[i]);
        }
    }
    0.0
}

/// Aperture-normalized PDAF low-light sensitivity floor (`-7.0 + 2*log2(N)`).
pub fn fuji_pdaf_min_ev(f_number: f64, nd_4stop: bool) -> f64 {
    let n = finite_f64(f_number, 2.0).max(0.5);
    -7.0 + 2.0 * libm::log2(n) + if nd_4stop { 4.0 } else { 0.0 }
}

/// Aperture-normalized CDAF low-light sensitivity floor (`-4.0 + 2*log2(N)`).
pub fn fuji_cdaf_min_ev(f_number: f64, nd_4stop: bool) -> f64 {
    let n = finite_f64(f_number, 2.0).max(0.5);
    -4.0 + 2.0 * libm::log2(n) + if nd_4stop { 4.0 } else { 0.0 }
}

/// Zone Area Switching policy (active in `Zone` mode).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FujiZoneSwitch {
    Center = 0,
    #[default]
    Auto = 1,
    Front = 2,
}

/// AF-C Custom Setting selector (`Set1..Set5` + `Set6Custom`; default `Set1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FujiAfcCustomSet {
    /// Multi-Purpose (`TS=2, STS=0, Auto`).
    #[default]
    Set1,
    /// Ignore Obstacles & Continue (`TS=3, STS=0, Center`).
    Set2,
    /// Accelerating / Decelerating (`TS=2, STS=2, Auto`).
    Set3,
    /// Suddenly Appearing Subject (`TS=0, STS=1, Front`).
    Set4,
    /// Erratically Moving & Accel/Decel (`TS=3, STS=2, Auto`).
    Set5,
    /// User-customizable preset (`TS in 0..=4, STS in 0..=2`).
    Set6Custom {
        tracking_sensitivity: u8,
        speed_tracking_sensitivity: u8,
        zone_area_switching: FujiZoneSwitch,
    },
}

/// Resolved AF-C Custom Setting parameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct FujiAfcParams {
    pub tracking_sensitivity: u8,
    pub speed_tracking_sensitivity: u8,
    pub zone_area_switching: FujiZoneSwitch,
    pub hold_ms: f64,
    pub alpha: f64,
    pub beta: f64,
    pub gamma: f64,
}

/// Exact 5 factory AF-C Custom Sets (all 15/15 `(TS, STS, ZAS)` parameters).
pub const FUJI_AFC_PRESETS: [FujiAfcParams; 5] = [
    FujiAfcParams {
        tracking_sensitivity: 2,
        speed_tracking_sensitivity: 0,
        zone_area_switching: FujiZoneSwitch::Auto,
        hold_ms: 350.0,
        alpha: 0.55,
        beta: 0.18,
        gamma: 0.00,
    },
    FujiAfcParams {
        tracking_sensitivity: 3,
        speed_tracking_sensitivity: 0,
        zone_area_switching: FujiZoneSwitch::Center,
        hold_ms: 650.0,
        alpha: 0.55,
        beta: 0.18,
        gamma: 0.00,
    },
    FujiAfcParams {
        tracking_sensitivity: 2,
        speed_tracking_sensitivity: 2,
        zone_area_switching: FujiZoneSwitch::Auto,
        hold_ms: 350.0,
        alpha: 0.78,
        beta: 0.42,
        gamma: 0.08,
    },
    FujiAfcParams {
        tracking_sensitivity: 0,
        speed_tracking_sensitivity: 1,
        zone_area_switching: FujiZoneSwitch::Front,
        hold_ms: 50.0,
        alpha: 0.66,
        beta: 0.28,
        gamma: 0.03,
    },
    FujiAfcParams {
        tracking_sensitivity: 3,
        speed_tracking_sensitivity: 2,
        zone_area_switching: FujiZoneSwitch::Auto,
        hold_ms: 650.0,
        alpha: 0.78,
        beta: 0.42,
        gamma: 0.08,
    },
];

/// Resolves a [`FujiAfcCustomSet`] into [`FujiAfcParams`].
pub const fn fuji_afc_preset_params(set: FujiAfcCustomSet) -> FujiAfcParams {
    match set {
        FujiAfcCustomSet::Set1 => FUJI_AFC_PRESETS[0],
        FujiAfcCustomSet::Set2 => FUJI_AFC_PRESETS[1],
        FujiAfcCustomSet::Set3 => FUJI_AFC_PRESETS[2],
        FujiAfcCustomSet::Set4 => FUJI_AFC_PRESETS[3],
        FujiAfcCustomSet::Set5 => FUJI_AFC_PRESETS[4],
        FujiAfcCustomSet::Set6Custom {
            tracking_sensitivity,
            speed_tracking_sensitivity,
            zone_area_switching,
        } => {
            let ts = if tracking_sensitivity > 4 {
                4
            } else {
                tracking_sensitivity
            };
            let sts = if speed_tracking_sensitivity > 2 {
                2
            } else {
                speed_tracking_sensitivity
            };
            let (alpha, beta, gamma) = STS_GAINS[sts as usize];
            FujiAfcParams {
                tracking_sensitivity: ts,
                speed_tracking_sensitivity: sts,
                zone_area_switching,
                hold_ms: TS_HOLD_MS[ts as usize],
                alpha,
                beta,
                gamma,
            }
        }
    }
}

/// Eye selection option within `FaceEye` mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FujiEyeSelect {
    #[default]
    Auto,
    Right,
    Left,
}

/// Six Fujifilm X-Processor 5 non-human subject-detection classes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FujiSubjectClass {
    Animal,
    Bird,
    Automobile,
    MotorcycleBike,
    Airplane,
    Train,
}

/// Mutually exclusive subject-detection mode (`FaceEye` and `Subject` never run together).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FujiDetectMode {
    Off,
    FaceEye(FujiEyeSelect),
    Subject(FujiSubjectClass),
}

/// Shutter release vs. focus priority setting.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FujiReleasePriority {
    Release,
    #[default]
    Focus,
}

/// Release-gate decision for `RELEASE/FOCUS PRIORITY` and `AF+MF`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FujiFocusPriorityAction {
    Allow,
    Retry,
    Restart,
}

/// 10-state Fujifilm hybrid phase/contrast AF state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FujiCafState {
    Idle,
    PhaseJump,
    DirectionProbe,
    MicroWobble,
    PeakSearch,
    PeakDrive,
    FocusDrive,
    InFocus,
    LowContrastPeak,
    LowContrastPanFocus,
}

/// 5-stage Fujifilm subject/face/eye state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FujiSubjectStage {
    Inactive,
    Detecting,
    Tracking,
    WaitingSwitch,
    ExitHold,
}

/// One entry in the 4-slot predictive phase-drive horizon.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FujiPhaseSlot {
    pub target_pulse: i32,
    pub predicted_z_um: f32,
    pub lead_ms: f32,
    pub valid: bool,
}

#[derive(Debug, Clone, Copy)]
struct FujiSubjectState {
    stage: FujiSubjectStage,
    saved_roi: StockRoi,
    pending_roi: StockRoi,
    stabilized_roi: StockRoi,
    active_id: u16,
    active_score: f32,
    active_defocus_um: Option<f32>,
    active_part: Option<StockSubjectPart>,
    pending_id: u16,
    pending_score: f32,
    pending_part: Option<StockSubjectPart>,
    pending_ms: f64,
    exit_ms: f64,
    last_cnn_ms: f64,
    cnn_init: bool,
    tracker_lost: bool,
}

/// Clean-room Fujifilm X-Processor 5 stock AF controller.
#[derive(Debug, Clone, Copy)]
pub struct FujiXProc5StockAf {
    model: FujiModel,
    state: FujiCafState,
    pd_iters: u8,
    low_conf_streak: u8,
    filter_init: bool,
    z_hat_um: f64,
    v_hat_um_s: f64,
    a_hat_um_s2: f64,
    innov_hold_ms: f64,
    lost_lock_ms: f64,
    phase_slots: [FujiPhaseSlot; 4],
    caf_samples: [(i32, f32); MAX_CAF_SAMPLES],
    caf_len: u8,
    caf_dir: i32,
    caf_fine: bool,
    caf_reversed: bool,
    caf_best_p: i32,
    caf_best_fv: f32,
    caf_min_fv: f32,
    caf_drops: u8,
    caf_target_p: i32,
    wobble_sign: i8,
    last_zone_id: Option<u8>,
    last_priority_action: FujiFocusPriorityAction,
    subject: FujiSubjectState,
    user_center: [f32; 2],
    user_tapped: bool,
}

impl FujiXProc5StockAf {
    pub(crate) fn new(model: FujiModel, cfg: &StockAfConfig) -> Self {
        let (w, h) = Self::area_size(cfg.area);
        let roi = StockRoi::from_center_size(0.5, 0.5, w, h);
        Self {
            model,
            state: FujiCafState::Idle,
            pd_iters: 0,
            low_conf_streak: 0,
            filter_init: false,
            z_hat_um: 0.0,
            v_hat_um_s: 0.0,
            a_hat_um_s2: 0.0,
            innov_hold_ms: 0.0,
            lost_lock_ms: 0.0,
            phase_slots: [FujiPhaseSlot {
                target_pulse: 0,
                predicted_z_um: 0.0,
                lead_ms: 0.0,
                valid: false,
            }; 4],
            caf_samples: [(0, 0.0); MAX_CAF_SAMPLES],
            caf_len: 0,
            caf_dir: 1,
            caf_fine: false,
            caf_reversed: false,
            caf_best_p: 0,
            caf_best_fv: -1.0,
            caf_min_fv: f32::INFINITY,
            caf_drops: 0,
            caf_target_p: 0,
            wobble_sign: 1,
            last_zone_id: None,
            last_priority_action: FujiFocusPriorityAction::Retry,
            subject: FujiSubjectState {
                stage: if cfg.fuji_detect_mode == FujiDetectMode::Off {
                    FujiSubjectStage::Inactive
                } else {
                    FujiSubjectStage::Detecting
                },
                saved_roi: roi,
                pending_roi: roi,
                stabilized_roi: roi,
                active_id: 0,
                active_score: 0.0,
                active_defocus_um: None,
                active_part: None,
                pending_id: 0,
                pending_score: 0.0,
                pending_part: None,
                pending_ms: 0.0,
                exit_ms: 0.0,
                last_cnn_ms: 0.0,
                cnn_init: false,
                tracker_lost: false,
            },
            user_center: [0.5, 0.5],
            user_tapped: false,
        }
    }

    #[inline]
    pub const fn descriptor(&self) -> &'static StockAfDescriptor {
        self.model.descriptor()
    }

    #[inline]
    pub const fn caf_state(&self) -> FujiCafState {
        self.state
    }

    #[inline]
    pub const fn subject_stage(&self) -> FujiSubjectStage {
        self.subject.stage
    }

    #[inline]
    pub const fn saved_roi(&self) -> StockRoi {
        self.subject.saved_roi
    }

    #[inline]
    pub const fn pending_roi(&self) -> StockRoi {
        self.subject.pending_roi
    }

    #[inline]
    pub const fn active_subject_id(&self) -> u16 {
        self.subject.active_id
    }

    #[inline]
    pub const fn phase_slots(&self) -> &[FujiPhaseSlot; 4] {
        &self.phase_slots
    }

    #[inline]
    pub const fn last_priority_action(&self) -> FujiFocusPriorityAction {
        self.last_priority_action
    }

    #[inline]
    pub const fn predicted_z_um(&self) -> f64 {
        self.z_hat_um
    }

    fn area_size(area: StockAreaMode) -> (f32, f32) {
        match area {
            StockAreaMode::Pinpoint => (MIN_PDAF_CELL_W, MIN_PDAF_CELL_H),
            StockAreaMode::SinglePoint => (1.0 / 13.0, 1.0 / 9.0),
            StockAreaMode::Zone | StockAreaMode::AutoAreaCenter => (5.0 / 13.0, 5.0 / 9.0),
            StockAreaMode::AutoArea | StockAreaMode::WideTracking => (0.92, 0.90),
            StockAreaMode::Tracking => (2.0 / 13.0, 2.0 / 9.0),
        }
    }

    fn apply_deadzone(cur: StockRoi, target: StockRoi) -> StockRoi {
        let (cx, cy) = cur.center();
        let (cw, ch) = (
            cur.width().max(MIN_PDAF_CELL_W),
            cur.height().max(MIN_PDAF_CELL_H),
        );
        let (tx, ty) = target.center();
        let (tw, th) = (
            target.width().max(MIN_PDAF_CELL_W),
            target.height().max(MIN_PDAF_CELL_H),
        );
        let dz_x = SUBJECT_DEADZONE_FRAC * cw;
        let dz_y = SUBJECT_DEADZONE_FRAC * ch;
        let nx = if (tx - cx).abs() > dz_x { tx } else { cx };
        let ny = if (ty - cy).abs() > dz_y { ty } else { cy };
        let nw = if (tw - cw).abs() > dz_x { tw } else { cw };
        let nh = if (th - ch).abs() > dz_y { th } else { ch };
        StockRoi::from_center_size(nx, ny, nw, nh)
    }

    fn floor_to_cell(roi: StockRoi) -> StockRoi {
        let (cx, cy) = roi.center();
        StockRoi::from_center_size(
            cx,
            cy,
            roi.width().max(MIN_PDAF_CELL_W),
            roi.height().max(MIN_PDAF_CELL_H),
        )
    }

    fn score_detection(d: &StockDetection, mode: FujiDetectMode) -> Option<f32> {
        if !d.roi.is_valid() || !d.score.is_finite() || d.score < 0.30 {
            return None;
        }
        let (row, eye_bonus) = match mode {
            FujiDetectMode::Off => return None,
            FujiDetectMode::FaceEye(sel) => {
                if !d.is_human {
                    return None;
                }
                let bonus = match (sel, d.part) {
                    (FujiEyeSelect::Left, StockSubjectPart::EyeLeft) => 0.5,
                    (FujiEyeSelect::Right, StockSubjectPart::EyeRight) => 0.5,
                    (FujiEyeSelect::Auto, p) if p.is_eye() => d.roi.area() * 2.0,
                    _ => 0.0,
                };
                (0usize, bonus)
            }
            FujiDetectMode::Subject(cls) => {
                if d.is_human || d.subject_class != Some(cls) {
                    return None;
                }
                let row = match cls {
                    FujiSubjectClass::Animal | FujiSubjectClass::Bird => 1,
                    _ => 2,
                };
                (row, 0.0)
            }
        };
        let prio = FUJI_PART_PRIORITY[row][d.part.index()];
        if prio == 0 {
            return None;
        }
        Some(f32::from(prio) * 2.0 + d.score + eye_bonus)
    }

    fn update_subject(
        &mut self,
        obs: &StockFrameObs<'_>,
        cfg: &StockAfConfig,
        dt_ms: f64,
        hold_ms: f64,
        dof_um: f64,
        dim: bool,
    ) {
        let (aw, ah) = Self::area_size(cfg.area);
        if let Some([tx, ty]) = obs.tap_xy {
            self.user_center = [tx.clamp(0.0, 1.0), ty.clamp(0.0, 1.0)];
            self.user_tapped = true;
            let r = StockRoi::from_center_size(self.user_center[0], self.user_center[1], aw, ah);
            self.subject.saved_roi = r;
            self.subject.stabilized_roi = r;
            self.subject.active_part = None;
            self.subject.tracker_lost = false;
            self.subject.stage = if cfg.fuji_detect_mode == FujiDetectMode::Off {
                FujiSubjectStage::Inactive
            } else {
                FujiSubjectStage::Detecting
            };
        } else if !self.user_tapped {
            self.user_center = [
                finite_f64(obs.roi_norm[0], 0.5) as f32,
                finite_f64(obs.roi_norm[1], 0.5) as f32,
            ];
        }
        let base_roi = StockRoi::from_center_size(self.user_center[0], self.user_center[1], aw, ah);

        if cfg.fuji_detect_mode == FujiDetectMode::Off {
            self.subject.stage = FujiSubjectStage::Inactive;
            self.subject.active_part = None;
            if let Some((cand, sim)) = obs.patch_track {
                let iou = self.subject.stabilized_roi.iou(cand);
                if cand.is_valid() && iou >= 0.25 && finite_f32(sim, 0.0) >= 0.65 {
                    self.subject.stabilized_roi =
                        Self::apply_deadzone(self.subject.stabilized_roi, cand.clamp_unit());
                    self.subject.saved_roi = self.subject.stabilized_roi;
                    self.subject.tracker_lost = false;
                } else {
                    self.subject.tracker_lost = true;
                }
            } else {
                self.subject.stabilized_roi = base_roi;
                self.subject.tracker_lost = false;
            }
            return;
        }

        // Async CNN cadence: 30 Hz normal (33.3 ms), 20 Hz dim (50 ms).
        let now = finite_f64(obs.timestamp_ms, 0.0);
        let period = if dim { 50.0 } else { 1_000.0 / 30.0 };
        if self.subject.cnn_init && (now - self.subject.last_cnn_ms) < period - 0.5 {
            if self.subject.stage == FujiSubjectStage::WaitingSwitch {
                self.subject.pending_ms += dt_ms;
            } else if self.subject.stage == FujiSubjectStage::ExitHold {
                self.subject.exit_ms += dt_ms;
            }
            return;
        }
        self.subject.cnn_init = true;
        self.subject.last_cnn_ms = now;

        let mut best_same: Option<(&StockDetection, f32)> = None;
        let mut best_other: Option<(&StockDetection, f32)> = None;
        let has_active = matches!(
            self.subject.stage,
            FujiSubjectStage::Tracking
                | FujiSubjectStage::WaitingSwitch
                | FujiSubjectStage::ExitHold
        );
        for d in obs.detections {
            let Some(rank) = Self::score_detection(d, cfg.fuji_detect_mode) else {
                continue;
            };
            if has_active && d.candidate_id == self.subject.active_id {
                if best_same.is_none_or(|(_, br)| rank > br) {
                    best_same = Some((d, rank));
                }
            } else if best_other.is_none_or(|(_, br)| rank > br) {
                best_other = Some((d, rank));
            }
        }

        if !has_active {
            if let Some((d, _)) = best_other {
                let r = Self::floor_to_cell(d.roi.clamp_unit());
                self.subject.stage = FujiSubjectStage::Tracking;
                self.subject.active_id = d.candidate_id;
                self.subject.active_score = d.score;
                self.subject.active_defocus_um = d.measured_defocus_um;
                self.subject.active_part = Some(d.part);
                self.subject.saved_roi = r;
                self.subject.stabilized_roi = r;
                self.subject.exit_ms = 0.0;
                self.subject.pending_ms = 0.0;
                self.subject.tracker_lost = false;
            } else {
                self.subject.stage = FujiSubjectStage::Detecting;
                self.subject.stabilized_roi = base_roi;
                self.subject.active_part = None;
            }
            return;
        }

        if let Some((same, _)) = best_same {
            let r = Self::floor_to_cell(same.roi.clamp_unit());
            self.subject.saved_roi = r;
            self.subject.stabilized_roi = Self::apply_deadzone(self.subject.stabilized_roi, r);
            self.subject.active_score = same.score;
            self.subject.active_defocus_um = same.measured_defocus_um;
            self.subject.active_part = Some(same.part);
            self.subject.exit_ms = 0.0;
            self.subject.tracker_lost = false;
        }

        if let Some((other, _)) = best_other {
            let dz_jump = match (self.subject.active_defocus_um, other.measured_defocus_um) {
                (Some(a), Some(b)) => f64::from((b - a).abs()) > 4.0 * dof_um,
                _ => false,
            };
            let challenges = other.score > self.subject.active_score + SUBJECT_SWITCH_SCORE_MARGIN
                || dz_jump
                || best_same.is_none();
            if challenges {
                if self.subject.stage == FujiSubjectStage::WaitingSwitch
                    && self.subject.pending_id == other.candidate_id
                {
                    self.subject.pending_ms += dt_ms;
                    self.subject.pending_roi = Self::floor_to_cell(other.roi.clamp_unit());
                } else {
                    self.subject.stage = FujiSubjectStage::WaitingSwitch;
                    self.subject.pending_id = other.candidate_id;
                    self.subject.pending_score = other.score;
                    self.subject.pending_part = Some(other.part);
                    self.subject.pending_roi = Self::floor_to_cell(other.roi.clamp_unit());
                    self.subject.pending_ms = dt_ms;
                }
                if self.subject.pending_ms >= hold_ms {
                    self.subject.stage = FujiSubjectStage::Tracking;
                    self.subject.active_id = other.candidate_id;
                    self.subject.active_score = other.score;
                    self.subject.active_defocus_um = other.measured_defocus_um;
                    self.subject.active_part = Some(other.part);
                    self.subject.saved_roi = self.subject.pending_roi;
                    self.subject.stabilized_roi = self.subject.pending_roi;
                    self.subject.pending_ms = 0.0;
                    self.subject.exit_ms = 0.0;
                }
                return;
            }
        }

        if best_same.is_some() {
            self.subject.stage = FujiSubjectStage::Tracking;
            self.subject.pending_ms = 0.0;
            return;
        }

        // No detection: hold saved ROI for 900 ms before dropping.
        self.subject.stage = FujiSubjectStage::ExitHold;
        self.subject.pending_ms = 0.0;
        self.subject.exit_ms += dt_ms;
        if self.subject.exit_ms >= SUBJECT_EXIT_HOLD_MS {
            self.subject.stage = FujiSubjectStage::Detecting;
            self.subject.active_part = None;
            self.subject.tracker_lost = true;
            self.subject.stabilized_roi = base_roi;
        }
    }

    fn select_pdaf(
        &mut self,
        obs: &StockFrameObs<'_>,
        cfg: &StockAfConfig,
        zas: FujiZoneSwitch,
        f_gain: f64,
        dim_scale: f64,
    ) -> Option<(f64, f64)> {
        if f_gain <= 0.0 || dim_scale <= 0.0 {
            return None;
        }
        let (cx, cy) = self.subject.stabilized_roi.center();
        if !(0.01..=0.99).contains(&cx) || !(0.01..=0.99).contains(&cy) {
            return None;
        }
        let policy = if cfg.area == StockAreaMode::Zone {
            zas
        } else {
            FujiZoneSwitch::Center
        };
        let mut best: Option<(u8, f64, f64, f64)> = None;
        for z in obs.pdaf_zones {
            if !z.in_pdaf_region || !z.phase_defocus_um.is_finite() || !z.confidence.is_finite() {
                continue;
            }
            let hv = finite_f64(z.hv_ratio, 1.0).clamp(0.0, 1.0);
            if hv <= 0.05 {
                continue;
            }
            let c_eff = (z.confidence.clamp(0.0, 1.0) * hv * f_gain * dim_scale).clamp(0.0, 1.0);
            if c_eff <= 0.0 {
                continue;
            }
            let rw = finite_f64(z.roi_weight, 1.0).clamp(0.05, 1.0);
            let score = match policy {
                FujiZoneSwitch::Center => c_eff * rw,
                FujiZoneSwitch::Front => z.phase_defocus_um * 1e-3 + c_eff * 0.1,
                FujiZoneSwitch::Auto => {
                    let bonus = if self.last_zone_id == Some(z.zone_id) {
                        0.4
                    } else {
                        0.0
                    };
                    c_eff * rw + bonus
                }
            };
            if best.is_none_or(|(_, _, _, bs)| score > bs) {
                best = Some((z.zone_id, z.phase_defocus_um, c_eff, score));
            }
        }
        best.map(|(id, dz, c, _)| {
            self.last_zone_id = Some(id);
            (dz, c)
        })
    }

    fn range_bounds(&self, cfg: &StockAfConfig, bounds: &StockPlantBounds, ups: f64) -> (i32, i32) {
        if let Some((near_m, far_m)) = cfg.fuji_range_limiter_m {
            let lo = bounds.distance_to_pulse(f64::from(far_m.max(near_m)), ups);
            let hi = bounds.distance_to_pulse(f64::from(near_m.min(far_m)), ups);
            if lo < hi {
                return (lo, hi);
            }
        }
        (bounds.pos_min, bounds.pos_max)
    }

    fn fill_phase_slots(
        &mut self,
        base_lead_ms: f64,
        dt_ms: f64,
        ups: f64,
        bounds: &StockPlantBounds,
    ) {
        for (i, slot) in self.phase_slots.iter_mut().enumerate() {
            let lead_ms = base_lead_ms + (i as f64) * dt_ms;
            let t = lead_ms * 1e-3;
            let z = self.z_hat_um + self.v_hat_um_s * t + 0.5 * self.a_hat_um_s2 * t * t;
            let p = bounds.clamp_pos(
                bounds
                    .inf_pulse
                    .saturating_add(round_half_away_i32(z / ups)),
            );
            *slot = FujiPhaseSlot {
                target_pulse: p,
                predicted_z_um: finite_f64(z, 0.0) as f32,
                lead_ms: lead_ms as f32,
                valid: true,
            };
        }
    }

    fn fit_caf_peak(&self) -> i32 {
        let n = usize::from(self.caf_len);
        if n < 3 {
            return self.caf_best_p;
        }
        let mut bi = 0usize;
        for i in 1..n {
            if self.caf_samples[i].1 > self.caf_samples[bi].1 {
                bi = i;
            }
        }
        if bi > 0 && bi + 1 < n {
            let a = self.caf_samples[bi - 1];
            let b = self.caf_samples[bi];
            let c = self.caf_samples[bi + 1];
            round_half_away_i32(parabolic_peak_3pt(
                (f64::from(a.0), f64::from(a.1)),
                (f64::from(b.0), f64::from(b.1)),
                (f64::from(c.0), f64::from(c.1)),
            ))
        } else {
            self.caf_samples[bi].0
        }
    }

    fn reset_caf(&mut self, cur_p: i32, fine: bool) {
        self.caf_len = 0;
        self.caf_fine = fine;
        self.caf_reversed = false;
        self.caf_best_p = cur_p;
        self.caf_best_fv = -1.0;
        self.caf_min_fv = f32::INFINITY;
        self.caf_drops = 0;
    }

    pub(crate) fn step(
        &mut self,
        obs: &StockFrameObs<'_>,
        cfg: &StockAfConfig,
        bounds: &StockPlantBounds,
        temp_c: Option<f64>,
    ) -> StockStepOutput {
        let cold = temp_c.is_some_and(|t| t.is_finite() && t <= bounds.cold_below_c);
        let spec = self.model.drive_spec(cold);
        let max_pps = bounds
            .max_slew_at_temp(temp_c)
            .min(spec.v2_pps as u16)
            .max(1);
        let scan_pps = spec.scan_pps.min(max_pps).max(1);
        let cur_p = bounds.clamp_pos(obs.commanded_pulse);
        let ups = cfg
            .um_per_pulse_override
            .filter(|u| u.is_finite() && *u > 0.01)
            .unwrap_or_else(|| {
                let k_inf = self
                    .model
                    .um_per_step_at(bounds.inf_pulse, bounds.inf_pulse, 0.0);
                if (bounds.um_per_pulse - k_inf).abs() <= 0.1 {
                    self.model
                        .um_per_step_at(cur_p, bounds.inf_pulse, cfg.fuji_zoom_frac)
                } else {
                    bounds.um_per_pulse
                }
            });
        let base_hz = if cfg.fuji_boost_100p { 100.0 } else { 60.0 };
        let dt_ms = obs.safe_dt_ms(1_000.0 / base_hz);
        let params = fuji_afc_preset_params(cfg.fuji_custom_set);
        let dof_um = bounds.half_dof_um(obs.aperture_f);
        let nd_on = cfg.nd_engaged && self.model.has_built_in_4stop_nd();
        let ev = finite_f64(obs.ev, 8.0);
        let ev_pdaf = fuji_pdaf_min_ev(bounds.min_f_number, nd_on);
        let dim = ev < ev_pdaf + DIM_MARGIN_EV;
        let req_hz = if dim { 7.5 } else { base_hz as f32 };
        let dim_scale = if ev < ev_pdaf {
            0.0
        } else if dim {
            ((ev - ev_pdaf) / DIM_MARGIN_EV).clamp(0.15, 1.0)
        } else {
            1.0
        };
        // Check raw aperture against the 11-stop PDAF table cutoff BEFORE lens clamping.
        let f_gain = fuji_pdaf_f_stop_gain(obs.aperture_f);
        let (r_lo, r_hi) = self.range_bounds(cfg, bounds, ups);

        self.update_subject(obs, cfg, dt_ms, params.hold_ms, dof_um, dim);

        if matches!(
            cfg.mode,
            StockFocusMode::Snap | StockFocusMode::FullPressSnap
        ) {
            let tgt = bounds.distance_to_pulse(cfg.snap_distance.meters(), ups);
            let timing = fuji_trapezoid_move(tgt.abs_diff(cur_p), &spec, true, true);
            self.state = FujiCafState::InFocus;
            self.last_priority_action = FujiFocusPriorityAction::Allow;
            return self.out(
                AfCommand::MoveAndFinish {
                    via_pulse: None,
                    target_pulse: tgt,
                    max_pps,
                    status: AfStatus::Locked,
                },
                Some(AfStatus::Locked),
                (req_hz, false, dim, 0),
                timing.total_ms,
                cfg,
            );
        }

        let is_cont = matches!(
            cfg.mode,
            StockFocusMode::AfC | StockFocusMode::AfF | StockFocusMode::Movie
        );
        let pd = self.select_pdaf(obs, cfg, params.zone_area_switching, f_gain, dim_scale);
        let fv = cdaf_snr(
            0.7 * finite_f64(obs.cdaf.fv_hi, 0.0).max(0.0)
                + 0.3 * finite_f64(obs.cdaf.fv_lo, 0.0).max(0.0),
            obs.cdaf.noise_floor_est,
            luma_to_dn(obs.cdaf.luma),
        );

        if is_cont {
            return self.step_afc(
                (cur_p, ups, dof_um, dt_ms, fv),
                pd,
                (&spec, max_pps, scan_pps, r_lo, r_hi),
                (&params, req_hz, dim),
                (cfg, bounds),
            );
        }

        // AF-S Intelligent Hybrid (10-state FSM).
        match self.state {
            FujiCafState::Idle | FujiCafState::PhaseJump => {
                if let Some((dz_um, conf)) = pd {
                    if dz_um.abs() <= EPS_LOCK_AFS * dof_um
                        && conf >= TAU_PD_SKIP
                        && ev >= ev_pdaf + 2.0
                    {
                        // 1-frame green-box confirmation when confidence exceeds skip gate.
                        self.state = FujiCafState::InFocus;
                        self.last_priority_action = FujiFocusPriorityAction::Allow;
                        return self.out(
                            AfCommand::Finish(AfStatus::Locked),
                            Some(AfStatus::Locked),
                            (req_hz, true, dim, 0),
                            0.0,
                            cfg,
                        );
                    }
                    if dz_um.abs() <= 2.5 * dof_um
                        && (conf < TAU_PD_SKIP
                            || ev < ev_pdaf + 2.0
                            || self.pd_iters >= MAX_PD_ITERS)
                    {
                        self.reset_caf(cur_p, true);
                        self.caf_dir = if dz_um >= 0.0 { 1 } else { -1 };
                        self.state = FujiCafState::DirectionProbe;
                        return self.step_caf_search(
                            (cur_p, ups, dof_um, fv),
                            (&spec, max_pps, scan_pps, r_lo, r_hi),
                            (req_hz, dim),
                            (cfg, bounds),
                        );
                    }
                    if conf >= TAU_PD_HI && self.pd_iters < MAX_PD_ITERS {
                        self.state = FujiCafState::PhaseJump;
                        self.pd_iters = self.pd_iters.saturating_add(1);
                        let dp = round_half_away_i32(GAIN_PD * dz_um / ups);
                        let tgt = cur_p.saturating_add(dp).clamp(r_lo, r_hi);
                        let timing = fuji_trapezoid_move(tgt.abs_diff(cur_p), &spec, true, true);
                        self.last_priority_action = FujiFocusPriorityAction::Retry;
                        return self.out(
                            AfCommand::MoveTo {
                                target_pulse: tgt,
                                max_pps,
                                flyby: false,
                            },
                            None,
                            (req_hz, true, dim, 0),
                            timing.total_ms,
                            cfg,
                        );
                    }
                }
                // Full CDAF fallback (c_pd < tau_pd_lo, past f/32 cutoff, or exhausted jumps).
                self.reset_caf(cur_p, false);
                self.caf_dir = if cur_p <= (r_lo + r_hi) / 2 { 1 } else { -1 };
                self.state = FujiCafState::PeakSearch;
                self.step_caf_search(
                    (cur_p, ups, dof_um, fv),
                    (&spec, max_pps, scan_pps, r_lo, r_hi),
                    (req_hz, dim),
                    (cfg, bounds),
                )
            }
            FujiCafState::DirectionProbe | FujiCafState::MicroWobble | FujiCafState::PeakSearch => {
                self.step_caf_search(
                    (cur_p, ups, dof_um, fv),
                    (&spec, max_pps, scan_pps, r_lo, r_hi),
                    (req_hz, dim),
                    (cfg, bounds),
                )
            }
            FujiCafState::PeakDrive => {
                self.state = FujiCafState::FocusDrive;
                let tgt = self.caf_target_p.clamp(r_lo, r_hi);
                let timing = fuji_trapezoid_move(tgt.abs_diff(cur_p), &spec, true, true);
                self.out(
                    AfCommand::MoveTo {
                        target_pulse: tgt,
                        max_pps,
                        flyby: false,
                    },
                    None,
                    (req_hz, false, dim, 0),
                    timing.total_ms,
                    cfg,
                )
            }
            FujiCafState::FocusDrive => {
                self.state = FujiCafState::InFocus;
                self.last_priority_action = FujiFocusPriorityAction::Allow;
                self.out(
                    AfCommand::Finish(AfStatus::Locked),
                    Some(AfStatus::Locked),
                    (req_hz, false, dim, 0),
                    0.0,
                    cfg,
                )
            }
            FujiCafState::InFocus => self.out(
                AfCommand::Finish(AfStatus::Locked),
                Some(AfStatus::Locked),
                (req_hz, false, dim, 0),
                0.0,
                cfg,
            ),
            FujiCafState::LowContrastPeak | FujiCafState::LowContrastPanFocus => self.out(
                AfCommand::Finish(AfStatus::Failed),
                Some(AfStatus::Failed),
                (req_hz, false, dim, 0),
                0.0,
                cfg,
            ),
        }
    }

    fn step_caf_search(
        &mut self,
        kin: (i32, f64, f64, f64),
        drv: (&FujiDriveSpec, u16, u16, i32, i32),
        flags: (f32, bool),
        ctx: (&StockAfConfig, &StockPlantBounds),
    ) -> StockStepOutput {
        let (cur_p, ups, dof_um, fv) = kin;
        let (spec, max_pps, scan_pps, r_lo, r_hi) = drv;
        let (req_hz, dim) = flags;
        let (cfg, bounds) = ctx;
        let fv_f32 = fv as f32;
        let len = usize::from(self.caf_len);
        if len < MAX_CAF_SAMPLES {
            self.caf_samples[len] = (cur_p, fv_f32);
            self.caf_len += 1;
        } else {
            self.caf_samples.copy_within(1..MAX_CAF_SAMPLES, 0);
            self.caf_samples[MAX_CAF_SAMPLES - 1] = (cur_p, fv_f32);
        }
        self.caf_min_fv = self.caf_min_fv.min(fv_f32.max(0.0));
        if fv_f32 > self.caf_best_fv {
            self.caf_best_fv = fv_f32;
            self.caf_best_p = cur_p;
            self.caf_drops = 0;
        } else if self.caf_best_fv > 1.5 && fv_f32 < 0.88 * self.caf_best_fv {
            self.caf_drops = self.caf_drops.saturating_add(1);
        }

        let ratio = (f64::from(self.caf_best_fv.max(0.0)) + 1.0)
            / (f64::from(self.caf_min_fv.min(self.caf_best_fv.max(0.0))) + 1.0);
        if self.caf_drops >= 2 && self.caf_len >= 3 && ratio >= 1.15 {
            self.caf_target_p = self.fit_caf_peak().clamp(r_lo, r_hi);
            self.state = FujiCafState::PeakDrive;
            return self.out(
                AfCommand::Capture { frames: 1 },
                None,
                (req_hz, false, dim, 0),
                0.0,
                cfg,
            );
        }
        self.state = FujiCafState::PeakSearch;
        let step_um = if self.caf_fine {
            0.6 * dof_um
        } else {
            2.0 * dof_um
        };
        let stride = round_half_away_i32(step_um / ups).max(1);
        let next = cur_p.saturating_add(self.caf_dir * stride);
        if next > r_hi || next < r_lo || (self.caf_fine && self.caf_len >= 6) {
            if !self.caf_reversed {
                self.caf_reversed = true;
                self.caf_dir = -self.caf_dir;
                self.caf_drops = 0;
                if self.caf_fine {
                    self.caf_len = 0;
                }
                let tgt = cur_p
                    .saturating_add(self.caf_dir * stride)
                    .clamp(r_lo, r_hi);
                let timing = fuji_trapezoid_move(tgt.abs_diff(cur_p), spec, true, true);
                return self.out(
                    AfCommand::MoveTo {
                        target_pulse: tgt,
                        max_pps: scan_pps,
                        flyby: true,
                    },
                    None,
                    (req_hz, false, dim, 0),
                    timing.total_ms,
                    cfg,
                );
            }
            if ratio >= 1.15 && self.caf_best_fv > 1.5 {
                self.caf_target_p = self.fit_caf_peak().clamp(r_lo, r_hi);
                self.state = FujiCafState::PeakDrive;
                return self.out(
                    AfCommand::Capture { frames: 1 },
                    None,
                    (req_hz, false, dim, 0),
                    0.0,
                    cfg,
                );
            }
            let (st, park) = if self.caf_best_fv > 1.0 && ratio >= 1.05 {
                (FujiCafState::LowContrastPeak, self.caf_best_p)
            } else {
                (
                    FujiCafState::LowContrastPanFocus,
                    bounds.distance_to_pulse(2.0, ups),
                )
            };
            self.state = st;
            self.last_priority_action = FujiFocusPriorityAction::Restart;
            let tgt = park.clamp(r_lo, r_hi);
            let timing = fuji_trapezoid_move(tgt.abs_diff(cur_p), spec, true, true);
            return self.out(
                AfCommand::MoveAndFinish {
                    via_pulse: None,
                    target_pulse: tgt,
                    max_pps,
                    status: AfStatus::Failed,
                },
                Some(AfStatus::Failed),
                (req_hz, false, dim, 0),
                timing.total_ms,
                cfg,
            );
        }
        let tgt = next.clamp(r_lo, r_hi);
        let timing = fuji_trapezoid_move(tgt.abs_diff(cur_p), spec, true, true);
        self.out(
            AfCommand::MoveTo {
                target_pulse: tgt,
                max_pps: scan_pps,
                flyby: true,
            },
            None,
            (req_hz, false, dim, 0),
            timing.total_ms,
            cfg,
        )
    }

    fn step_afc(
        &mut self,
        kin: (i32, f64, f64, f64, f64),
        pd: Option<(f64, f64)>,
        drv: (&FujiDriveSpec, u16, u16, i32, i32),
        tune: (&FujiAfcParams, f32, bool),
        ctx: (&StockAfConfig, &StockPlantBounds),
    ) -> StockStepOutput {
        let (cur_p, ups, dof_um, dt_ms, _fv) = kin;
        let (spec, max_pps, scan_pps, r_lo, r_hi) = drv;
        let (params, req_hz, dim) = tune;
        let (cfg, bounds) = ctx;
        let cur_z = f64::from(cur_p - bounds.inf_pulse) * ups;
        let dt_s = (dt_ms * 1e-3).clamp(0.001, 0.5);
        let oh_ms = (fuji_move_overhead_us(spec, true, true) as f64) * 1e-3;

        let valid_pd = pd.filter(|&(_, c)| c >= TAU_PD_LO);
        let Some((dz_um, _conf)) = valid_pd else {
            self.low_conf_streak = self.low_conf_streak.saturating_add(1);
            self.lost_lock_ms += dt_ms;
            if self.low_conf_streak < 3 || self.lost_lock_ms < params.hold_ms {
                return self.out(
                    AfCommand::Capture { frames: 1 },
                    None,
                    (req_hz, false, dim, 0),
                    0.0,
                    cfg,
                );
            }
            // Micro-wobble (+/-1.0 * dof) when PDAF drops out in AF-C.
            self.state = FujiCafState::MicroWobble;
            let half = round_half_away_i32(dof_um / ups).max(1);
            let tgt = cur_p
                .saturating_add(i32::from(self.wobble_sign) * half)
                .clamp(r_lo, r_hi);
            self.wobble_sign = -self.wobble_sign;
            let pps = if cfg.mode == StockFocusMode::Movie {
                spec.quiet_pps.min(max_pps).max(1)
            } else {
                scan_pps
            };
            let timing = fuji_trapezoid_move(tgt.abs_diff(cur_p), spec, true, true);
            self.last_priority_action = FujiFocusPriorityAction::Retry;
            return self.out(
                AfCommand::MoveTo {
                    target_pulse: tgt,
                    max_pps: pps,
                    flyby: false,
                },
                None,
                (req_hz, false, dim, half),
                timing.total_ms,
                cfg,
            );
        };

        let gap_ms = self.lost_lock_ms;
        self.low_conf_streak = 0;
        self.lost_lock_ms = 0.0;
        let meas_z = cur_z + dz_um;
        if !self.filter_init || gap_ms >= params.hold_ms {
            self.z_hat_um = meas_z;
            self.v_hat_um_s = 0.0;
            self.a_hat_um_s2 = 0.0;
            self.filter_init = true;
            self.innov_hold_ms = 0.0;
        } else {
            // Span any brief low-confidence dropout so drift across multiple missed frames is not
            // divided by a single-frame `dt_s` into a spurious velocity/acceleration spike.
            let step_s = ((gap_ms + dt_ms) * 1e-3).clamp(0.001, 0.5);
            let z_pred =
                self.z_hat_um + self.v_hat_um_s * step_s + 0.5 * self.a_hat_um_s2 * step_s * step_s;
            let v_pred = self.v_hat_um_s + self.a_hat_um_s2 * step_s;
            let innov = meas_z - z_pred;
            if innov.abs() > 12.0 * dof_um {
                self.innov_hold_ms += dt_ms;
                if self.innov_hold_ms < params.hold_ms {
                    // Hold across brief occluder for T_hold(TS) with damped velocity, zeroed
                    // acceleration, and range-clamped extension so STS=1/2 cannot run away.
                    let z_lo = f64::from(r_lo - bounds.inf_pulse) * ups;
                    let z_hi = f64::from(r_hi - bounds.inf_pulse) * ups;
                    self.a_hat_um_s2 = 0.0;
                    self.v_hat_um_s *= 1.0 - (4.0 * dt_s).min(0.8);
                    self.z_hat_um = (self.z_hat_um + self.v_hat_um_s * dt_s).clamp(z_lo, z_hi);
                } else {
                    self.innov_hold_ms = 0.0;
                    self.z_hat_um = meas_z;
                    self.v_hat_um_s = 0.0;
                    self.a_hat_um_s2 = 0.0;
                }
            } else {
                self.innov_hold_ms = 0.0;
                self.z_hat_um = z_pred + params.alpha * innov;
                self.v_hat_um_s =
                    (v_pred + (params.beta / step_s) * innov).clamp(-60_000.0, 60_000.0);
                self.a_hat_um_s2 = (self.a_hat_um_s2
                    + (2.0 * params.gamma / (step_s * step_s)) * innov)
                    .clamp(-150_000.0, 150_000.0);
            }
        }

        let rough_dp = round_half_away_i32((self.z_hat_um - cur_z).abs() / ups).max(0) as u32;
        let rough_t = fuji_trapezoid_move(rough_dp, spec, true, true);
        let lead_ms = dt_ms + oh_ms + 0.5 * rough_t.motion_ms;
        self.fill_phase_slots(lead_ms, dt_ms, ups, bounds);
        let z_cmd = f64::from(self.phase_slots[0].predicted_z_um);
        let err_um = z_cmd - cur_z;
        let in_focus = (self.z_hat_um - cur_z).abs() <= EPS_LOCK_AFC * dof_um;
        let status = in_focus.then_some(AfStatus::Locked);
        self.last_priority_action = if in_focus {
            FujiFocusPriorityAction::Allow
        } else {
            FujiFocusPriorityAction::Retry
        };
        if err_um.abs() <= EPS_DEADBAND_AFC * dof_um {
            self.state = FujiCafState::InFocus;
            return self.out(
                AfCommand::Capture { frames: 1 },
                status,
                (req_hz, true, dim, 0),
                0.0,
                cfg,
            );
        }
        let tgt = self.phase_slots[0].target_pulse.clamp(r_lo, r_hi);
        if tgt == cur_p {
            self.state = FujiCafState::InFocus;
            return self.out(
                AfCommand::Capture { frames: 1 },
                status,
                (req_hz, true, dim, 0),
                0.0,
                cfg,
            );
        }
        self.state = FujiCafState::PhaseJump;
        let timing = fuji_trapezoid_move(tgt.abs_diff(cur_p), spec, true, true);
        self.out(
            AfCommand::MoveTo {
                target_pulse: tgt,
                max_pps,
                flyby: false,
            },
            status,
            (req_hz, true, dim, 0),
            timing.total_ms,
            cfg,
        )
    }

    fn out(
        &self,
        command: AfCommand,
        status: Option<AfStatus>,
        flags: (f32, bool, bool, i32),
        estimated_move_ms: f64,
        cfg: &StockAfConfig,
    ) -> StockStepOutput {
        let (hz, pdaf_active, low_light_flag, wobble_half_amp_steps) = flags;
        let release_allowed = cfg.fuji_af_plus_mf
            || cfg.fuji_release_priority == FujiReleasePriority::Release
            || status == Some(AfStatus::Locked);
        StockStepOutput {
            command,
            status,
            active_roi: self.subject.stabilized_roi,
            has_active_roi: !self.subject.tracker_lost,
            tracker_lost: self.subject.tracker_lost,
            selected_part: self.subject.active_part,
            requested_readout_hz: hz,
            pdaf_active,
            low_light_flag,
            release_allowed,
            wobble_half_amp_steps,
            commanded_pps: 0,
            estimated_move_ms,
            scan_pass: u8::from(self.caf_reversed),
            waiting_target_switch: self.subject.stage == FujiSubjectStage::WaitingSwitch
                || self.innov_hold_ms > 0.0,
            axial_shift_um: 0.0,
            obstacle_mask_applied: false,
        }
    }
}
