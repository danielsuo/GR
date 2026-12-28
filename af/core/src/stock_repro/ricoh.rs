//! Clean-room `#![no_std]` Ricoh GR III / GR IIIx / GR IV stock autofocus reproduction.
//!
//! Key behavioral properties (all 3 bodies):
//! - **Zero phase-only lock:** every AF cycle completes through the 6-state fly-by contrast FSM
//!   (`Init -> WaitReady -> Scanning -> {PeakReturn | FailReturn} -> Complete -> Init`).
//! - **Phase pre-slew & mandatory run-up backoff:** stops short of the phase peak or backs off
//!   `3 * b` pulses (`24` normal, `30` GR IIIx macro; doubled on long exposure) to sweep across it.
//! - **5-point OLS quadratic peak fit** with 3/4-point fallback on a single duplicate/non-monotonic
//!   adjacent pair, `3x3` (`s = 3 * roi_kind + k`) prominence offsets (`0.3` vertical suppression
//!   on eye ROIs), gain/area/luminance noise gates, dark/flat reject, and flank/slope symmetry.
//! - **At most 3 scan passes** (`pass = 0, 1, 2`), parking at `2.5 m` on non-macro still failure
//!   (else saved pre-AF position).
//! - **Directional 5-pulse overshoot** on Far (`dir = 1`) moves plus static `(+2, -2)` (GR III),
//!   `(+2, -4)` (GR IIIx), or dynamic speed-lag/calibrated directional correction (GR IV).
//! - **Classical (non-DNN) face/eye detector** (15-frame hold, drops on 16th) and **frozen `8x8`
//!   luma SSD tracker** (5-frame init, `+/-4` search, `<= 150,000` gate, lost on 6th miss).
//! - **Strictly reactive AF-C** (zero radial-velocity prediction, zero shutter-lag lead) with
//!   40-sample 2-axis gyro pan suppression, zero obstacle-mask weighting, and lens-only focus.

use super::{
    cdaf_snr, finite_f64, luma_to_dn, round_half_away_i32, StockAfConfig, StockAfDescriptor,
    StockAreaMode, StockAspectRatio, StockDetection, StockFocusMode, StockFrameObs, StockLumaGrid,
    StockPlantBounds, StockProvenance, StockRoi, StockStepOutput, StockSubjectPart,
};
use crate::types::{AfCommand, AfStatus, MotorDir};
use serde::{Deserialize, Serialize};

pub const RICOH_GR3_DESCRIPTOR: StockAfDescriptor = StockAfDescriptor {
    profile_id: "ricoh_gr3",
    label: "Ricoh GR III Hybrid CAF (Clean-Room Model)",
    short_label: "GR III Hybrid CAF",
    mechanism_summary: "26.35% 1D horizontal PDAF pre-slew with mandatory 24-pulse backoff into \
        up to 200 Hz fly-by contrast AF (zero phase-only lock), 5-pt LSQ peak fit, <=3 passes, \
        2.5 m fail-park, reactive AF-C, no obstacle mask, lens-only.",
    provenance: StockProvenance::FirmwareVerified,
    detection: "Classical non-DNN face + dual-eye (15-frame hold, 0.3 eye vertical suppression)",
    tracking: "Frozen 8x8 luma SSD (+/-4 cells, 5-frame init, 150k gate, lost on 6th miss)",
    fusion: "26.35% 1D PDAF pre-slew only -> 200/100/50/25 Hz CAF (PDAF off), 5-pt LSQ, 0 lead",
    drive: "1,500/1,000/100 pps stepper, 10.00/9.80 um/pls, (+2,-2) shift, 5-pls Far overshoot",
    has_eye_af: true,
    has_subject_dnn: false,
    uses_obstacle_mask: false,
    uses_axial_ibis: false,
};

pub const RICOH_GR3X_DESCRIPTOR: StockAfDescriptor = StockAfDescriptor {
    profile_id: "ricoh_gr3x",
    label: "Ricoh GR IIIx Hybrid CAF (Clean-Room Model)",
    short_label: "GR IIIx Hybrid CAF",
    mechanism_summary:
        "26.35% 1D horizontal PDAF pre-slew with mandatory 24/30-pulse backoff into \
        up to 200 Hz fly-by contrast AF (zero phase-only lock), 5-pt LSQ peak fit, <=3 passes, \
        2.5 m fail-park, reactive AF-C, no obstacle mask, lens-only.",
    provenance: StockProvenance::FirmwareVerified,
    detection: "Classical non-DNN face + dual-eye (15-frame hold, 0.3 eye vertical suppression)",
    tracking: "Frozen 8x8 luma SSD (+/-4 cells, 5-frame init, 150k gate, lost on 6th miss)",
    fusion: "26.35% 1D PDAF pre-slew only -> 200/100/50/25 Hz CAF (PDAF off), 5-pt LSQ, 0 lead",
    drive: "2,000/1,000/60 pps stepper, 10.00/9.90 um/pls, (+2,-4) shift, 5-pls Far overshoot",
    has_eye_af: true,
    has_subject_dnn: false,
    uses_obstacle_mask: false,
    uses_axial_ibis: false,
};

pub const RICOH_GR4_DESCRIPTOR: StockAfDescriptor = StockAfDescriptor {
    profile_id: "ricoh_gr4",
    label: "Ricoh GR IV Hybrid CAF (Clean-Room Model)",
    short_label: "GR IV Hybrid CAF",
    mechanism_summary: "62.53% 1D horizontal PDAF pre-slew with mandatory 24-pulse backoff into \
        up to 400 Hz fly-by contrast AF (zero phase-only lock), 5-pt LSQ peak fit, optional \
        Near/Far limiter, <=3 passes, 2.5 m fail-park, reactive AF-C, no obstacle mask, lens-only.",
    provenance: StockProvenance::FirmwareVerified,
    detection: "Classical non-DNN face + dual-eye (15-frame hold, 0.3 eye vertical suppression)",
    tracking: "Frozen 8x8 luma SSD (+/-4 cells, 5-frame init, 150k gate, lost on 6th miss)",
    fusion: "62.53% 1D PDAF pre-slew only -> 400/200/100/50 Hz CAF (PDAF off), 5-pt LSQ, 0 lead",
    drive: "2,500/1,500/60 pps stepper, 9.09/9.71 um/pls, dynamic lag shift, 5-pls Far overshoot",
    has_eye_af: true,
    has_subject_dnn: false,
    uses_obstacle_mask: false,
    uses_axial_ibis: false,
};

/// Maximum matching SSD for the frozen `8x8` luma tracker (RMS `48.41` DN/cell).
pub const RICOH_SSD_MAX_MATCH: u32 = 150_000;
/// Maximum downsampled luma cell count accepted by [`box_average_luma`].
pub const RICOH_MAX_LUMA_CELLS: usize = 18_432;
/// Unidirectional Far-direction overshoot in pulses (all 3 GR bodies).
pub const RICOH_OVERSHOOT_PLS: i32 = 5;
/// Non-macro still AF failure park distance in meters.
pub const RICOH_FAIL_PARK_M: f64 = 2.5;
/// Consecutive missed frames a locked main face is held before dropping on the 16th.
pub const RICOH_FACE_HOLD_FRAMES: u8 = 15;
/// Eye-ROI extent threshold required to unlock prominence slot `8` (else stays at slot `7`).
pub const RICOH_EYE_SLOT8_EXTENT: u32 = 131_072;

/// Horizontal prominence offsets (`s = 3 * roi_kind + k`, `s in 0..9`).
pub const RICOH_OFF_H: [f64; 9] = [
    0.02, 0.001, 0.001, 0.001, 0.0005, 0.0005, 0.006, 0.001, 0.001,
];
/// Vertical prominence offsets (`s = 3 * roi_kind + k`; `0.3` suppresses vertical eye peaks).
pub const RICOH_OFF_V: [f64; 9] = [0.04, 0.001, 0.001, 0.04, 0.03, 0.03, 0.3, 0.3, 0.3];

const GAIN_KNOTS: [f64; 9] = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0];

const GR3_NOISE_LUT: [[f64; 9]; 6] = [
    [
        0.000461, 0.000604, 0.000819, 0.001331, 0.001858, 0.002396, 0.004779, 0.009699, 0.019104,
    ],
    [
        0.000461, 0.000604, 0.000819, 0.001331, 0.001858, 0.002396, 0.004779, 0.009699, 0.019104,
    ],
    [
        0.000224, 0.000246, 0.000356, 0.000415, 0.000634, 0.000893, 0.001741, 0.003654, 0.006990,
    ],
    [
        0.000144, 0.000206, 0.000239, 0.000315, 0.000432, 0.000777, 0.001529, 0.003167, 0.006308,
    ],
    [
        0.000267, 0.000327, 0.000507, 0.000755, 0.001045, 0.001336, 0.002782, 0.005452, 0.010541,
    ],
    [
        0.000165, 0.000188, 0.000278, 0.000364, 0.000570, 0.000840, 0.001735, 0.003389, 0.006827,
    ],
];

const GR4_NOISE_LUT: [[f64; 9]; 8] = [
    [
        0.000478, 0.000548, 0.000902, 0.001141, 0.001855, 0.002383, 0.002990, 0.004747, 0.006577,
    ],
    [
        0.000255, 0.000356, 0.000488, 0.000686, 0.000875, 0.001538, 0.001859, 0.002928, 0.004304,
    ],
    [
        0.000220, 0.000314, 0.000404, 0.000523, 0.000758, 0.001094, 0.001552, 0.002178, 0.004111,
    ],
    [
        0.000214, 0.000266, 0.000401, 0.000526, 0.000590, 0.001162, 0.001560, 0.002558, 0.002810,
    ],
    [
        0.000272, 0.000366, 0.000562, 0.000625, 0.001090, 0.001306, 0.002180, 0.002782, 0.004060,
    ],
    [
        0.000171, 0.000237, 0.000307, 0.000369, 0.000737, 0.000828, 0.001213, 0.001640, 0.002845,
    ],
    [
        0.000187, 0.000279, 0.000426, 0.000556, 0.000673, 0.000840, 0.001676, 0.002058, 0.003317,
    ],
    [
        0.000123, 0.000162, 0.000285, 0.000355, 0.000434, 0.000561, 0.001005, 0.001435, 0.002087,
    ],
];

const GR3_Y_MIN: [f64; 6] = [23.0, 23.0, 15.0, 10.0, 9.0, 9.0];
const GR4_Y_MIN: [f64; 8] = [18.0, 21.0, 14.0, 18.0, 19.0, 19.0, 17.0, 17.0];
const GR3_FV_MIN_PX: [f64; 6] = [1.1, 1.1, 1.2, 1.4, 1.0, 0.5];
const GR4_FV_MIN_PX: [f64; 8] = [1.1, 1.1, 0.9, 1.0, 1.1, 0.7, 1.0, 0.5];
const GR3_K_BIAS: [f64; 6] = [2500.0, 2500.0, 9200.0, 14500.0, 7641.0, 4819.0];
const GR4_K_BIAS: [f64; 8] = [
    1405.0, 3447.0, 5684.0, 4889.0, 2993.0, 1894.0, 5949.0, 3677.0,
];
const GR3_N_REF: [f64; 6] = [4984.0, 4984.0, 15308.0, 25632.0, 15308.0, 15308.0];
const GR4_N_REF: [f64; 8] = [
    6324.0, 16740.0, 27900.0, 27900.0, 16740.0, 16740.0, 27900.0, 27900.0,
];
const GR3_Y_BASE: [f64; 6] = [370.0, 370.0, 386.0, 567.0, 532.0, 532.0];
const GR4_Y_BASE: [f64; 8] = [337.0, 350.0, 289.0, 380.0, 553.0, 553.0, 496.0, 496.0];
const GR3_SHOT_A: [f64; 6] = [0.164, 0.164, 0.108, 0.101, 0.151, 0.097];
const GR4_SHOT_A: [f64; 8] = [0.159, 0.158, 0.157, 0.156, 0.156, 0.101, 0.157, 0.102];
const GR3_SHOT_B: [f64; 6] = [0.04, 0.04, 0.35, 0.38, -0.081, 0.014];
const GR4_SHOT_B: [f64; 8] = [-0.086, 0.069, 0.246, 0.165, -0.027, -0.001, -0.393, -0.221];
const GR3_Y_CORR_REF: [f64; 6] = [569.22, 569.22, 574.5, 597.85, 563.30, 563.30];
const GR4_Y_CORR_REF: [f64; 8] = [
    526.94, 546.43, 555.81, 578.62, 566.11, 566.11, 561.04, 561.04,
];

const GR3_PHASE_GATE_LUT: [u16; 16] = [
    960, 960, 1120, 1120, 1320, 1320, 1800, 1800, 2800, 2800, 4400, 4400, 8000, 8000, 2680, 8800,
];
const GR3_PHASE_GATE_MODE_SCALE: [f64; 5] = [0.6, 1.0, 1.0, 2.0, 3.0];
const GR4_PHASE_GATE_PER_SAMPLE: f64 = 480.0 / 69.0;
const GYRO_COUNTS_PER_RAD_S: f64 = 4_000.0;
const GYRO_ENTRY_COUNTS: f64 = 1_178.0;
const MAX_SCAN_SAMPLES: usize = 32;

/// Ricoh GR camera variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RicohModel {
    Gr3,
    Gr3x,
    Gr4,
}

impl RicohModel {
    pub const fn k_fp(self, macro_mode: bool) -> f64 {
        match (self, macro_mode) {
            (Self::Gr3, false) => 100.0,
            (Self::Gr3, true) => 102.0,
            (Self::Gr3x, false) => 100.0,
            (Self::Gr3x, true) => 101.0,
            (Self::Gr4, false) => 110.0,
            (Self::Gr4, true) => 103.0,
        }
    }

    pub const fn v_max_warm(self) -> u16 {
        match self {
            Self::Gr3 => 1_500,
            Self::Gr3x => 2_000,
            Self::Gr4 => 2_500,
        }
    }

    pub const fn v_max_cold(self) -> u16 {
        match self {
            Self::Gr3 | Self::Gr3x => 1_000,
            Self::Gr4 => 1_500,
        }
    }

    pub const fn v_min(self) -> u16 {
        match self {
            Self::Gr3 => 100,
            Self::Gr3x | Self::Gr4 => 60,
        }
    }

    pub fn v_max_at_temp(self, temp_c: Option<f64>) -> u16 {
        match temp_c {
            Some(t) if t.is_finite() && t <= 5.0 => self.v_max_cold(),
            _ => self.v_max_warm(),
        }
    }

    pub const fn max_single_cmd_pulses(self) -> i32 {
        match self {
            Self::Gr3 | Self::Gr3x => 511,
            Self::Gr4 => 692,
        }
    }

    pub const fn reversal_settle_ms(self) -> f64 {
        match self {
            Self::Gr3 | Self::Gr3x => 10.0,
            Self::Gr4 => 5.0,
        }
    }

    pub const fn ramp_stages(self) -> [(u32, u16); 3] {
        match self {
            Self::Gr3 | Self::Gr3x => [(1, 500), (1, 800), (1, 1_000)],
            Self::Gr4 => [(1, 500), (2, 1_200), (3, 2_000)],
        }
    }

    pub const fn caf_tier_hz(self, tier: u8) -> f64 {
        let idx = if tier > 3 { 3 } else { tier as usize };
        match self {
            Self::Gr3 | Self::Gr3x => [200.0, 100.0, 50.0, 25.0][idx],
            Self::Gr4 => [400.0, 199.96, 100.03, 50.02][idx],
        }
    }

    pub const fn idle_lv_hz(self) -> f64 {
        match self {
            Self::Gr3 | Self::Gr3x => 60.0,
            Self::Gr4 => 59.97,
        }
    }

    pub const fn pdaf_bounds(self) -> (f64, f64, f64, f64) {
        match self {
            Self::Gr3 | Self::Gr3x => (0.2492, 0.7510, 0.2375, 0.7625),
            Self::Gr4 => (0.0614, 0.9393, 0.1446, 0.8568),
        }
    }

    pub fn in_pdaf_bounds(self, nx: f64, ny: f64) -> bool {
        let (x0, x1, y0, y1) = self.pdaf_bounds();
        nx.is_finite() && ny.is_finite() && nx >= x0 && nx <= x1 && ny >= y0 && ny <= y1
    }

    pub const fn base_step(self, macro_mode: bool) -> i32 {
        match (self, macro_mode) {
            (Self::Gr3x, true) => 10,
            _ => 8,
        }
    }

    pub const fn speed_lag_pls(self, v_pps: u16) -> i32 {
        match self {
            Self::Gr3 | Self::Gr3x => 0,
            Self::Gr4 => {
                if v_pps >= 2_500 {
                    2
                } else if v_pps >= 2_200 {
                    1
                } else {
                    0
                }
            }
        }
    }

    pub const fn max_cal_backlash(self) -> u8 {
        match self {
            Self::Gr3 | Self::Gr3x => 5,
            Self::Gr4 => 7,
        }
    }

    pub const fn normal_min_dist_m(self) -> f64 {
        match self {
            Self::Gr3 => 0.097,
            Self::Gr3x => 0.180,
            Self::Gr4 => 0.100,
        }
    }

    pub const fn macro_search_range_m(self) -> (f64, f64) {
        match self {
            Self::Gr3 => (0.060, 0.122),
            Self::Gr3x => (0.119, 0.271),
            Self::Gr4 => (0.060, 0.150),
        }
    }

    pub const fn supports_movie_wobble(self) -> bool {
        matches!(self, Self::Gr3x | Self::Gr4)
    }

    pub const fn nd_shift_pls(self) -> i32 {
        match self {
            Self::Gr3 | Self::Gr3x => 0,
            Self::Gr4 => 5,
        }
    }

    pub const fn descriptor(self) -> &'static StockAfDescriptor {
        match self {
            Self::Gr3 => &RICOH_GR3_DESCRIPTOR,
            Self::Gr3x => &RICOH_GR3X_DESCRIPTOR,
            Self::Gr4 => &RICOH_GR4_DESCRIPTOR,
        }
    }

    /// Raw GR III/IIIx phase-contrast gate for gain bin `0..16` and mode `0..5`.
    pub fn gr3_phase_gate(gain_bin: usize, mode: usize) -> f64 {
        let base = f64::from(GR3_PHASE_GATE_LUT[gain_bin.min(15)]);
        base * GR3_PHASE_GATE_MODE_SCALE[mode.min(4)]
    }
}

/// Optional focus limiter (supported on GR IV only; ignored on GR III / GR IIIx).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RicohFocusLimiter {
    #[default]
    Off,
    /// `100..2,500 mm`.
    Near,
    /// `450 mm .. infinity` (overlaps `Near` across `450..2,500 mm`).
    Far,
}

/// Face/eye detection mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RicohFaceMode {
    #[default]
    On,
    OnlyAutoArea,
    Off,
}

/// Touch AF behavior (5 settings).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RicohTouchAf {
    Off,
    MovePoint,
    #[default]
    MoveAndFocus,
    MoveFocusAndShoot,
    FullPressSnap,
}

/// ROI category for `3x3` prominence-offset indexing (`s = 3 * roi_kind + k`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RicohRoiKind {
    Standard = 0,
    Face = 1,
    Eye = 2,
}

/// The 6-state Ricoh hybrid contrast-AF state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RicohState {
    Init,
    WaitReady,
    Scanning,
    PeakReturn,
    FailReturn,
    Complete,
}

fn leg_time_ms(model: RicohModel, pulses: u32, cruise_pps: u16) -> f64 {
    let v = cruise_pps.max(1);
    let mut rem = pulses;
    let mut ms = 0.0;
    for (n_k, v_k) in model.ramp_stages() {
        if rem == 0 {
            break;
        }
        if v_k < v {
            let take = rem.min(n_k);
            ms += (f64::from(take) / f64::from(v_k)) * 1_000.0;
            rem -= take;
        }
    }
    if rem > 0 {
        ms += (f64::from(rem) / f64::from(v)) * 1_000.0;
    }
    ms
}

/// Computes Ricoh stepper move duration in ms (including 5 ms pre/post, reversal settle, and
/// optional 5-pulse Far overshoot + Near return).
pub fn ricoh_move_duration_ms(
    model: RicohModel,
    pulses: u32,
    cruise_pps: u16,
    dir: MotorDir,
    reversed: bool,
    overshoot: bool,
) -> f64 {
    if pulses == 0 {
        return 0.0;
    }
    let t_rev = model.reversal_settle_ms();
    let mut ms = 10.0 + if reversed { t_rev } else { 0.0 };
    if dir == MotorDir::Far && overshoot {
        let over = RICOH_OVERSHOOT_PLS as u32;
        ms += leg_time_ms(model, pulses.saturating_add(over), cruise_pps);
        ms += t_rev;
        ms += leg_time_ms(model, over, cruise_pps);
    } else {
        ms += leg_time_ms(model, pulses, cruise_pps);
    }
    ms
}

/// Computes iris-change settle wait frames.
pub fn ricoh_iris_wait_frames(f_prev: f64, f_next: f64, fps: f64, exp_us: u32, pass: u8) -> u8 {
    let f1 = finite_f64(f_prev, 2.8).max(0.5);
    let f2 = finite_f64(f_next, 2.8).max(0.5);
    if (f1 - f2).abs() <= 1e-4 {
        return if pass == 0 { 1 } else { 0 };
    }
    let delta_av = 2.0 * libm::log2(f1.max(f2) / f1.min(f2));
    let t_iris_us = 18_654.0 + 9_084.0 * delta_av;
    let t_vd_us = libm::floor(1_000_000.0 / finite_f64(fps, 60.0).max(1.0)).max(1.0);
    let exp = f64::from(exp_us);
    let t_eff_us = if exp > t_vd_us {
        t_vd_us * (libm::floor(exp / t_vd_us) + 1.0)
    } else {
        t_vd_us
    };
    (libm::floor(t_iris_us / t_eff_us) + 2.0).clamp(1.0, 250.0) as u8
}

/// Center-weight entry for `1x1`, `3x3`, `5x3`, `5x5`, or `7x5` multi-zone grids.
pub const fn ricoh_center_weight(cols: usize, rows: usize, col: usize, row: usize) -> u8 {
    if cols < 3 || rows < 3 {
        return 1;
    }
    let cx = cols / 2;
    let cy = rows / 2;
    let dx = col.abs_diff(cx);
    let dy = row.abs_diff(cy);
    match (dx, dy) {
        (0, 0) => 4,
        (0, 1) | (1, 0) => 3,
        (1, 1) => 2,
        _ => 1,
    }
}

/// Single-frame sub-pixel SAD lag interpolation + cubic defocus curve (clamped `[-65535, 65535]`).
pub fn ricoh_phase_correlate_defocus(
    lag: i32,
    sad_triplet: [u32; 3],
    mode: u8,
    slope: f64,
    cubic_mode: u8,
) -> i32 {
    let [s_l, s_0, s_r] = sad_triplet;
    let d = f64::from(lag);
    let d_sub = if s_r < s_l && s_l != s_0 {
        d + 0.5 * (f64::from(s_l) - f64::from(s_r)) / (f64::from(s_l) - f64::from(s_0))
    } else if s_r != s_0 {
        d - 0.5 * (f64::from(s_r) - f64::from(s_l)) / (f64::from(s_r) - f64::from(s_0))
    } else {
        d
    };
    let mut d_q8 = libm::round(d_sub * 256.0);
    if mode <= 1 {
        d_q8 -= 128.0;
    } else if mode == 2 {
        d_q8 *= 0.5;
    }
    let x = d_q8 * finite_f64(slope, 0.0);
    let (c0, c1, c2) = if cubic_mode == 1 {
        (1.0, 1.88972e-4, 4.56475e-8)
    } else {
        (1.0, 2.50589e-4, 7.52004e-8)
    };
    let raw = x * (c0 + c1 * x + c2 * x * x);
    round_half_away_i32(raw.clamp(-65_535.0, 65_535.0))
}

/// Initial contrast-AF readout tier selection (`0..=2`; never starts at tier `3`).
pub fn ricoh_select_initial_tier(gain_t0: f64, gain_mid: f64) -> u8 {
    let g0 = finite_f64(gain_t0, 1.0);
    let gm = finite_f64(gain_mid, 1.0);
    if g0 >= 64.0 {
        if gm >= 64.0 {
            2
        } else {
            1
        }
    } else {
        0
    }
}

/// Pass-2 contrast-AF readout tier step-down.
pub fn ricoh_step_down_tier(
    cur_tier: u8,
    gain_cur: f64,
    gain_t2: f64,
    aperture_f: f64,
    bv_cur: f64,
    assist_or_force: bool,
) -> u8 {
    let t = cur_tier.min(3);
    if finite_f64(gain_cur, 1.0) < 16.0 {
        return t;
    }
    let av = 2.0 * libm::log2(finite_f64(aperture_f, 2.8).max(0.5));
    let allow_t3 = assist_or_force
        || (av + libm::log2(30.0) - libm::log2(128.0) - 2.0 <= finite_f64(bv_cur, 0.0));
    match t {
        0 => 1,
        1 => {
            if finite_f64(gain_t2, 1.0) >= 64.0 && allow_t3 {
                3
            } else {
                2
            }
        }
        2 => {
            if allow_t3 {
                3
            } else {
                2
            }
        }
        _ => 3,
    }
}

/// Input bundle for [`ricoh_phase_preslew`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RicohPreslewInput {
    pub model: RicohModel,
    pub macro_mode: bool,
    pub aperture_f: f64,
    pub fps: f64,
    pub exp_us: u32,
    /// Signed phase peak in pulses relative to current position (`> 0` = toward Near).
    pub peak_pls: i32,
    pub spread_far_pls: i32,
    pub spread_near_pls: i32,
    pub ave_far_pls: i32,
    pub ave_near_pls: i32,
    pub n_area: usize,
}

/// Output of [`ricoh_phase_preslew`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RicohPreslew {
    pub move_dir: MotorDir,
    pub move_pulses: i32,
    pub scan_dir: MotorDir,
    pub overshoot: bool,
    pub is_backoff: bool,
}

/// Phase pre-slew and mandatory run-up backoff (`24` normal, `30` GR IIIx macro; `2x` long exp).
pub fn ricoh_phase_preslew(inp: RicohPreslewInput) -> RicohPreslew {
    let mut b = inp.model.base_step(inp.macro_mode);
    let fps = finite_f64(inp.fps, 60.0).max(1.0);
    if f64::from(inp.exp_us) > libm::floor(1_500_000.0 / fps) {
        b *= 2;
    }
    let full_span = inp.spread_near_pls.abs_diff(inp.spread_far_pls) as i64;
    let ave_span = inp.ave_near_pls.abs_diff(inp.ave_far_pls) as i64;
    let full2 = (2 * (full_span / 6)).min(i64::from(4 * b)) as i32;
    let ave = (ave_span / 6).min(i64::from(i32::MAX / 4)) as i32;
    let lim = (if inp.n_area <= 3 { 3 * ave } else { full2 }).clamp(2 * b, 4 * b);

    let f_num = finite_f64(inp.aperture_f, 2.8).max(0.5);
    let dof_pls = f_num * 0.03 * inp.model.k_fp(inp.macro_mode);
    let k_div = libm::floor((if inp.macro_mode { 24.0 } else { 7.0 }) * dof_pls) as i32;
    let k_thr = libm::floor(12.0 * dof_pls) as i32;
    let abs_peak = inp.peak_pls.saturating_abs();
    let corr = if abs_peak > k_thr && k_div > 0 {
        (i64::from(abs_peak - k_thr) * i64::from(b) / i64::from(k_div)) as i32
    } else {
        0
    };
    let offset = lim.max(full2).saturating_add(corr);
    let cap = libm::floor(40.0 * dof_pls) as i32;
    let drive = abs_peak.min(cap) - offset;
    let peak_dir = if inp.peak_pls >= 0 {
        MotorDir::Near
    } else {
        MotorDir::Far
    };
    if drive > 0 {
        RicohPreslew {
            move_dir: peak_dir,
            move_pulses: drive,
            scan_dir: peak_dir,
            overshoot: false,
            is_backoff: false,
        }
    } else {
        let back_dir = match peak_dir {
            MotorDir::Near => MotorDir::Far,
            MotorDir::Far => MotorDir::Near,
        };
        RicohPreslew {
            move_dir: back_dir,
            move_pulses: 3 * b,
            scan_dir: peak_dir,
            overshoot: true,
            is_backoff: true,
        }
    }
}

/// Output of [`ricoh_peak_return`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RicohPeakReturn {
    pub return_dir: MotorDir,
    pub return_pulses: i32,
    pub target_pulse: i32,
    pub shift_pls: i32,
    pub overshoot: bool,
}

/// Peak-return correction in signed absolute pulse coordinates (`adj_0 = adj_1 = 0` in stock).
pub fn ricoh_peak_return(
    model: RicohModel,
    scan_dir: MotorDir,
    p_abs_cur: i32,
    p_abs_peak: i32,
    v_scan_pps: u16,
    cal_backlash_pls: u8,
) -> RicohPeakReturn {
    let b_cal = i32::from(cal_backlash_pls.min(model.max_cal_backlash()));
    let d = b_cal + model.speed_lag_pls(v_scan_pps);
    let shift = match (model, scan_dir) {
        (RicohModel::Gr3, MotorDir::Near) => 2,
        (RicohModel::Gr3, MotorDir::Far) => -2,
        (RicohModel::Gr3x, MotorDir::Near) => 2,
        (RicohModel::Gr3x, MotorDir::Far) => -4,
        (RicohModel::Gr4, MotorDir::Near) => (d + 1) / 2,
        (RicohModel::Gr4, MotorDir::Far) => -((d + 1) / 2),
    };
    match scan_dir {
        MotorDir::Near => {
            let ret = (p_abs_cur.saturating_sub(p_abs_peak).saturating_add(shift)).max(0);
            RicohPeakReturn {
                return_dir: MotorDir::Far,
                return_pulses: ret,
                target_pulse: p_abs_cur.saturating_sub(ret),
                shift_pls: shift,
                overshoot: true,
            }
        }
        MotorDir::Far => {
            let ret = (p_abs_peak
                .saturating_sub(p_abs_cur)
                .saturating_add(shift)
                .saturating_add(d))
            .max(0);
            RicohPeakReturn {
                return_dir: MotorDir::Near,
                return_pulses: ret,
                target_pulse: p_abs_cur.saturating_add(ret),
                shift_pls: shift,
                overshoot: false,
            }
        }
    }
}

/// Continuous fly-by scan speed in pulses/s.
pub fn ricoh_scan_speed(
    model: RicohModel,
    macro_mode: bool,
    continuous_fine: bool,
    pass: u8,
    fps: f64,
    remaining_and_dir: (i32, MotorDir),
    v_max: u16,
) -> u16 {
    let b = model.base_step(macro_mode);
    let fps = finite_f64(fps, 60.0).max(1.0);
    let step = if pass == 2 && fps > 195.0 {
        b / 2
    } else if continuous_fine {
        let s = b / 4;
        if macro_mode && fps < 195.0 {
            s * 2
        } else {
            s
        }
    } else {
        b
    };
    let mut v_scan = libm::floor(f64::from(step) * fps);
    let (rem, dir) = remaining_and_dir;
    if rem < 2 * b && (pass == 2 || (fps >= 195.0 && dir == MotorDir::Near && !continuous_fine)) {
        v_scan = libm::floor(f64::from(b / 2) * fps);
    }
    let hi = v_max.max(1);
    let lo = model.v_min().min(hi);
    (v_scan.clamp(f64::from(lo), f64::from(hi))) as u16
}

/// Resolves `3x3` prominence-offset slot `s = 3 * roi_kind + k` (with eye slot-8 extent gate).
pub const fn ricoh_prominence_slot(
    roi_kind: RicohRoiKind,
    sensitivity_tier: u8,
    eye_extents: [u32; 2],
) -> usize {
    let k = if sensitivity_tier > 2 {
        2
    } else {
        sensitivity_tier as usize
    };
    let base = 3 * (roi_kind as usize);
    if matches!(roi_kind, RicohRoiKind::Eye)
        && k == 2
        && !(eye_extents[0] > RICOH_EYE_SLOT8_EXTENT && eye_extents[1] > RICOH_EYE_SLOT8_EXTENT)
    {
        return 7;
    }
    base + k
}

struct ModeConsts {
    lut: &'static [f64; 9],
    y_min: f64,
    fv_min_px: f64,
    k_bias: f64,
    n_ref: f64,
    y_base: f64,
    shot_a: f64,
    shot_b: f64,
    y_corr_ref: f64,
}

fn mode_consts(model: RicohModel, mode: usize) -> ModeConsts {
    match model {
        RicohModel::Gr3 | RicohModel::Gr3x => {
            let m = mode.min(5);
            ModeConsts {
                lut: &GR3_NOISE_LUT[m],
                y_min: GR3_Y_MIN[m],
                fv_min_px: GR3_FV_MIN_PX[m],
                k_bias: GR3_K_BIAS[m],
                n_ref: GR3_N_REF[m],
                y_base: GR3_Y_BASE[m],
                shot_a: GR3_SHOT_A[m],
                shot_b: GR3_SHOT_B[m],
                y_corr_ref: GR3_Y_CORR_REF[m],
            }
        }
        RicohModel::Gr4 => {
            let m = mode.min(7);
            ModeConsts {
                lut: &GR4_NOISE_LUT[m],
                y_min: GR4_Y_MIN[m],
                fv_min_px: GR4_FV_MIN_PX[m],
                k_bias: GR4_K_BIAS[m],
                n_ref: GR4_N_REF[m],
                y_base: GR4_Y_BASE[m],
                shot_a: GR4_SHOT_A[m],
                shot_b: GR4_SHOT_B[m],
                y_corr_ref: GR4_Y_CORR_REF[m],
            }
        }
    }
}

fn interp_gain_lut(lut: &[f64; 9], gain: f64) -> f64 {
    let g = finite_f64(gain, 1.0).clamp(GAIN_KNOTS[0], GAIN_KNOTS[8]);
    for i in 0..8 {
        if g <= GAIN_KNOTS[i + 1] {
            let t = (g - GAIN_KNOTS[i]) / (GAIN_KNOTS[i + 1] - GAIN_KNOTS[i]);
            return lut[i] + t * (lut[i + 1] - lut[i]);
        }
    }
    lut[8]
}

/// Exact DN-domain normalized focus value (shot-noise + log-bias subtraction).
pub fn ricoh_normalize_fv(
    model: RicohModel,
    mode: usize,
    fv_raw: f64,
    y_sum: f64,
    area_px: u32,
    linear_gain: f64,
) -> f64 {
    let mc = mode_consts(model, mode);
    let n_px = f64::from((area_px / 4).max(1));
    let y_ave = (finite_f64(y_sum, 0.0) / n_px).max(1e-6);
    let g = finite_f64(linear_gain, 1.0).max(1e-3);
    let g_rel = g / 64.0;
    let noise_shot = mc.shot_b + mc.shot_a * libm::sqrt(y_ave * g);
    let arg = (g_rel * mc.y_base / y_ave).max(1e-9);
    let bias_log = g_rel * (n_px * mc.k_bias) / (0.25 * mc.n_ref) * libm::log2(arg);
    ((finite_f64(fv_raw, 0.0) - bias_log) / n_px - noise_shot) / y_ave
}

/// Returns `(thr_h, thr_v)` contrast prominence thresholds for `(model, mode, gain, area, y, slot)`.
pub fn ricoh_noise_threshold(
    model: RicohModel,
    mode: usize,
    linear_gain: f64,
    area_px: u32,
    y_ave_dn: f64,
    slot: usize,
) -> (f64, f64) {
    let mc = mode_consts(model, mode);
    let s = slot.min(8);
    let t_lut = interp_gain_lut(mc.lut, linear_gain);
    let n_px = f64::from((area_px / 4).max(1));
    let area_ratio = (n_px / (0.25 * mc.n_ref)).max(1e-6);
    let mut t_area = t_lut / libm::pow(area_ratio, 0.25);
    if matches!(s, 2 | 5 | 8) {
        t_area *= 0.67;
    }
    let y_ave = finite_f64(y_ave_dn, mc.y_corr_ref).max(1.0);
    let y_factor = libm::sqrt(mc.y_corr_ref / y_ave).max(0.25);
    let base = t_area * y_factor;
    (base + RICOH_OFF_H[s], base + RICOH_OFF_V[s])
}

fn ols_quadratic_peak(pts: &[(i32, f64)], fallback: i32) -> i32 {
    if pts.len() < 3 {
        return fallback;
    }
    let mut lo = pts[0].0;
    let mut hi = pts[0].0;
    for &(p, _) in pts {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let x_ref = f64::from(pts[pts.len() / 2].0);
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    let mut s4 = 0.0;
    let mut t0 = 0.0;
    let mut t1 = 0.0;
    let mut t2 = 0.0;
    for &(p, y) in pts {
        let x = f64::from(p) - x_ref;
        let y = finite_f64(y, 0.0);
        let x2 = x * x;
        s0 += 1.0;
        s1 += x;
        s2 += x2;
        s3 += x2 * x;
        s4 += x2 * x2;
        t0 += y;
        t1 += x * y;
        t2 += x2 * y;
    }
    let det = s4 * (s2 * s0 - s1 * s1) - s3 * (s3 * s0 - s1 * s2) + s2 * (s3 * s1 - s2 * s2);
    if !det.is_finite() || det.abs() <= f64::EPSILON {
        return fallback.clamp(lo, hi);
    }
    let det_a = t2 * (s2 * s0 - s1 * s1) - s3 * (t1 * s0 - s1 * t0) + s2 * (t1 * s1 - s2 * t0);
    let det_b = s4 * (t1 * s0 - s1 * t0) - t2 * (s3 * s0 - s1 * s2) + s2 * (s3 * t0 - t1 * s2);
    let a = det_a / det;
    let b = det_b / det;
    if !a.is_finite() || !b.is_finite() || a >= -f64::EPSILON {
        return fallback.clamp(lo, hi);
    }
    let vertex = x_ref - b / (2.0 * a);
    if !vertex.is_finite() {
        return fallback.clamp(lo, hi);
    }
    round_half_away_i32(vertex).clamp(lo, hi)
}

/// 5-point OLS quadratic peak fit centered on `pts[2]`, with 3/4-point fallback when exactly
/// one adjacent pulse pair is duplicate or non-monotonic.
pub fn ricoh_fit_peak_5pt(pts: &[(i32, f64); 5]) -> i32 {
    let fallback = pts[2].0;
    let overall_sign = (pts[4].0 - pts[0].0).signum();
    if overall_sign == 0 {
        return fallback;
    }
    let mut bad_count = 0usize;
    let mut bad_idx = 0usize;
    for i in 0..4 {
        let step = pts[i + 1].0 - pts[i].0;
        if step == 0 || step.signum() != overall_sign {
            bad_count += 1;
            bad_idx = i;
        }
    }
    if bad_count == 0 {
        return ols_quadratic_peak(pts, fallback);
    }
    if bad_count == 1 {
        let drop = if bad_idx + 1 == 2 {
            bad_idx
        } else {
            bad_idx + 1
        };
        let mut kept = [(0i32, 0.0f64); 4];
        let mut k = 0usize;
        for (i, &pt) in pts.iter().enumerate() {
            if i != drop {
                kept[k] = pt;
                k += 1;
            }
        }
        return ols_quadratic_peak(&kept[..k], fallback);
    }
    ols_quadratic_peak(&pts[1..4], fallback)
}

/// Box-averages an 8-bit luma plane by `(bx, by)` (e.g. `(4, 4)` or `(4, 2)`) with half-up
/// rounding into caller-supplied `dst` (capped at `18,432` cells). Returns `Some((out_w, out_h))`.
pub fn box_average_luma(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    bx: usize,
    by: usize,
    dst: &mut [u8],
) -> Option<(u16, u16)> {
    if bx == 0 || by == 0 || src.len() < src_w.checked_mul(src_h)? {
        return None;
    }
    let ow = src_w / bx;
    let oh = src_h / by;
    let total = ow.checked_mul(oh)?;
    if total == 0 || total > RICOH_MAX_LUMA_CELLS || dst.len() < total {
        return None;
    }
    let area = (bx * by) as u32;
    let half = area / 2;
    for oy in 0..oh {
        for ox in 0..ow {
            let mut sum = 0u32;
            for dy in 0..by {
                let row = (oy * by + dy) * src_w + ox * bx;
                for dx in 0..bx {
                    sum += u32::from(src[row + dx]);
                }
            }
            dst[oy * ow + ox] = ((sum + half) / area).min(255) as u8;
        }
    }
    Some((ow as u16, oh as u16))
}

/// Frozen `8x8` luma SSD subject tracker (identical across GR III, GR IIIx, and GR IV).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RicohSsdTracker {
    template: [u8; 64],
    init_countdown: u8,
    initialized: bool,
    miss_count: u8,
    lost: bool,
    top_left_x: i16,
    top_left_y: i16,
    last_min_ssd: u32,
}

impl Default for RicohSsdTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl RicohSsdTracker {
    pub const fn new() -> Self {
        Self {
            template: [0; 64],
            init_countdown: 5,
            initialized: false,
            miss_count: 0,
            lost: false,
            top_left_x: 4,
            top_left_y: 4,
            last_min_ssd: 0,
        }
    }

    #[inline]
    pub const fn is_initialized(&self) -> bool {
        self.initialized
    }

    #[inline]
    pub const fn is_lost(&self) -> bool {
        self.lost
    }

    #[inline]
    pub const fn miss_count(&self) -> u8 {
        self.miss_count
    }

    #[inline]
    pub const fn last_min_ssd(&self) -> u32 {
        self.last_min_ssd
    }

    #[inline]
    pub const fn top_left(&self) -> (i16, i16) {
        (self.top_left_x, self.top_left_y)
    }

    #[inline]
    pub const fn template(&self) -> &[u8; 64] {
        &self.template
    }

    /// Resets the tracker for a new target lock (5-frame startup countdown).
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Advances the tracker by one downsampled 8-bit luma frame.
    ///
    /// Returns the updated normalized ROI (clamped to the aspect-ratio tracking rectangle).
    pub fn update(
        &mut self,
        grid: StockLumaGrid<'_>,
        roi: StockRoi,
        aspect: StockAspectRatio,
    ) -> StockRoi {
        let w = usize::from(grid.width);
        let h = usize::from(grid.height);
        let (clamp_w, clamp_h) = match aspect {
            StockAspectRatio::ThreeTwo => (0.778, 0.750),
            StockAspectRatio::OneOne => (0.667, 0.750),
            StockAspectRatio::SixteenNine => (0.778, 0.634),
        };
        if w < 16 || h < 16 || grid.cells.len() < w * h {
            if self.initialized {
                self.record_miss();
            }
            return roi.clamp_inside_centered(clamp_w, clamp_h);
        }
        let max_x = (w - 12) as i32;
        let max_y = (h - 12) as i32;

        if !self.initialized {
            self.init_countdown = self.init_countdown.saturating_sub(1);
            if self.init_countdown == 0 {
                let (cx, cy) = roi.center();
                let x0 = (round_half_away_i32(f64::from(cx) * (w as f64)) - 4).clamp(4, max_x);
                let y0 = (round_half_away_i32(f64::from(cy) * (h as f64)) - 4).clamp(4, max_y);
                for py in 0..8usize {
                    let row = (y0 as usize + py) * w + (x0 as usize);
                    self.template[py * 8..py * 8 + 8].copy_from_slice(&grid.cells[row..row + 8]);
                }
                self.top_left_x = x0 as i16;
                self.top_left_y = y0 as i16;
                self.initialized = true;
                self.miss_count = 0;
                self.lost = false;
                self.last_min_ssd = 0;
            }
            return roi.clamp_inside_centered(clamp_w, clamp_h);
        }

        let bx = i32::from(self.top_left_x).clamp(4, max_x);
        let by = i32::from(self.top_left_y).clamp(4, max_y);
        let mut min_ssd = u32::MAX;
        let mut best_dx = -4i32;
        let mut best_dy = -4i32;
        // Strict `<` with (-4, -4) scanned first: ties deterministically favor (-4, -4).
        for dx in -4..=4 {
            for dy in -4..=4 {
                let sx = (bx + dx) as usize;
                let sy = (by + dy) as usize;
                let mut ssd = 0u32;
                for py in 0..8usize {
                    let row = (sy + py) * w + sx;
                    let trow = py * 8;
                    for px in 0..8usize {
                        let diff =
                            i32::from(grid.cells[row + px]) - i32::from(self.template[trow + px]);
                        ssd += (diff * diff) as u32;
                    }
                }
                if ssd < min_ssd {
                    min_ssd = ssd;
                    best_dx = dx;
                    best_dy = dy;
                }
            }
        }
        self.last_min_ssd = min_ssd;
        if min_ssd <= RICOH_SSD_MAX_MATCH {
            let nx = (bx + best_dx).clamp(4, max_x);
            let ny = (by + best_dy).clamp(4, max_y);
            self.top_left_x = nx as i16;
            self.top_left_y = ny as i16;
            self.miss_count = 0;
            self.lost = false;
        } else {
            // Hold last ROI with zero velocity coast; never update the template.
            self.record_miss();
        }
        let ncx = (f32::from(self.top_left_x) + 4.0) / (w as f32);
        let ncy = (f32::from(self.top_left_y) + 4.0) / (h as f32);
        StockRoi::from_center_size(ncx, ncy, roi.width(), roi.height())
            .clamp_inside_centered(clamp_w, clamp_h)
    }

    fn record_miss(&mut self) {
        let next = self.miss_count.saturating_add(1);
        if next > 5 {
            self.miss_count = 5;
            self.lost = true;
        } else {
            self.miss_count = next;
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ScanSample {
    pulse: i32,
    fv: f32,
}

#[derive(Debug, Clone, Copy)]
struct RicohFaceState {
    locked: bool,
    id: u16,
    miss_frames: u8,
    face_roi: StockRoi,
    eye_roi: Option<StockRoi>,
    eye_part: Option<StockSubjectPart>,
    eye_extents: [u32; 2],
    eye_failed: bool,
}

/// Clean-room Ricoh GR III / GR IIIx / GR IV stock AF controller.
#[derive(Debug, Clone, Copy)]
pub struct RicohGrStockAf {
    model: RicohModel,
    state: RicohState,
    tier: u8,
    pass: u8,
    wait_frames: u8,
    scan_dir: MotorDir,
    last_v_scan: u16,
    search_min: i32,
    search_max: i32,
    saved_pre_af_pulse: i32,
    last_aperture_f: f64,
    samples: [ScanSample; MAX_SCAN_SAMPLES],
    sample_len: u8,
    total_scan_idx: u16,
    peak_pulse: i32,
    peak_fv: f32,
    peak_idx: u16,
    up_count: u8,
    down_count: u8,
    y_sum_dn: f64,
    last_status: Option<AfStatus>,
    locked_fv_ref: f64,
    locked_noise_ref: f64,
    locked_roi_ref: StockRoi,
    scene_change_count: u8,
    last_preslew: Option<RicohPreslew>,
    active_roi: StockRoi,
    user_center: [f32; 2],
    user_tapped: bool,
    selected_part: Option<StockSubjectPart>,
    last_roi_kind: RicohRoiKind,
    scan_roi_kind: RicohRoiKind,
    scan_start_pulse: i32,
    face: RicohFaceState,
    tracker: RicohSsdTracker,
    gyro_ring: [[f32; 2]; 40],
    gyro_head: u8,
    gyro_len: u8,
    panning: bool,
    pan_exit_count: u8,
    movie_wobble_sign: i8,
    used_pdaf_preslew: bool,
}

impl RicohGrStockAf {
    pub(crate) fn new(model: RicohModel, cfg: &StockAfConfig, bounds: &StockPlantBounds) -> Self {
        let (w, h) = Self::area_size(cfg.area, cfg.mode, cfg.aspect_ratio);
        let roi = StockRoi::from_center_size(0.5, 0.5, w, h);
        Self {
            model,
            state: RicohState::Init,
            tier: 0,
            pass: 0,
            wait_frames: 1,
            scan_dir: MotorDir::Near,
            last_v_scan: model.v_min(),
            search_min: bounds.pos_min,
            search_max: bounds.pos_max,
            saved_pre_af_pulse: bounds.inf_pulse,
            last_aperture_f: bounds.min_f_number,
            samples: [ScanSample { pulse: 0, fv: 0.0 }; MAX_SCAN_SAMPLES],
            sample_len: 0,
            total_scan_idx: 0,
            peak_pulse: bounds.inf_pulse,
            peak_fv: -1.0,
            peak_idx: 0,
            up_count: 0,
            down_count: 0,
            y_sum_dn: 0.0,
            last_status: None,
            locked_fv_ref: 0.0,
            locked_noise_ref: 0.003,
            locked_roi_ref: roi,
            scene_change_count: 0,
            last_preslew: None,
            active_roi: roi,
            user_center: [0.5, 0.5],
            user_tapped: false,
            selected_part: None,
            last_roi_kind: RicohRoiKind::Standard,
            scan_roi_kind: RicohRoiKind::Standard,
            scan_start_pulse: 0,
            face: RicohFaceState {
                locked: false,
                id: 0,
                miss_frames: 0,
                face_roi: roi,
                eye_roi: None,
                eye_part: None,
                eye_extents: [0, 0],
                eye_failed: false,
            },
            tracker: RicohSsdTracker::new(),
            gyro_ring: [[0.0; 2]; 40],
            gyro_head: 0,
            gyro_len: 0,
            panning: false,
            pan_exit_count: 0,
            movie_wobble_sign: 1,
            used_pdaf_preslew: false,
        }
    }

    #[inline]
    pub const fn descriptor(&self) -> &'static StockAfDescriptor {
        self.model.descriptor()
    }

    #[inline]
    pub const fn model(&self) -> RicohModel {
        self.model
    }

    #[inline]
    pub const fn state(&self) -> RicohState {
        self.state
    }

    #[inline]
    pub const fn tier(&self) -> u8 {
        self.tier
    }

    #[inline]
    pub const fn pass(&self) -> u8 {
        self.pass
    }

    #[inline]
    pub const fn last_preslew(&self) -> Option<RicohPreslew> {
        self.last_preslew
    }

    #[inline]
    pub const fn used_pdaf_preslew(&self) -> bool {
        self.used_pdaf_preslew
    }

    #[inline]
    pub const fn tracker(&self) -> &RicohSsdTracker {
        &self.tracker
    }

    #[inline]
    pub const fn face_locked(&self) -> bool {
        self.face.locked
    }

    #[inline]
    pub const fn face_miss_frames(&self) -> u8 {
        self.face.miss_frames
    }

    #[inline]
    pub const fn is_panning(&self) -> bool {
        self.panning
    }

    #[inline]
    pub const fn search_bounds(&self) -> (i32, i32) {
        (self.search_min, self.search_max)
    }

    fn area_size(
        area: StockAreaMode,
        mode: StockFocusMode,
        aspect: StockAspectRatio,
    ) -> (f32, f32) {
        if mode == StockFocusMode::Movie {
            return (0.8194, 0.7917);
        }
        let sq = aspect == StockAspectRatio::OneOne;
        match area {
            StockAreaMode::AutoArea | StockAreaMode::WideTracking => {
                if sq {
                    (0.6667, 0.7500)
                } else {
                    (0.7778, 0.7500)
                }
            }
            StockAreaMode::AutoAreaCenter | StockAreaMode::Zone => {
                if sq {
                    (0.4000, 0.4500)
                } else {
                    (0.4667, 0.4500)
                }
            }
            StockAreaMode::Pinpoint => (0.0444, 0.0667),
            StockAreaMode::SinglePoint | StockAreaMode::Tracking => (0.0889, 0.1083),
        }
    }

    fn active_um_per_pulse(&self, cfg: &StockAfConfig, bounds: &StockPlantBounds) -> f64 {
        if cfg.um_per_pulse_override.is_some() {
            bounds.um_per_pulse
        } else if cfg.macro_mode {
            1_000.0 / self.model.k_fp(true)
        } else {
            bounds.um_per_pulse
        }
    }

    fn compute_search_bounds(&self, cfg: &StockAfConfig, bounds: &StockPlantBounds) -> (i32, i32) {
        let ups = self.active_um_per_pulse(cfg, bounds);
        if cfg.macro_mode {
            let (near_m, far_m) = self.model.macro_search_range_m();
            let lo = bounds.distance_to_pulse(far_m, ups);
            let hi = bounds.distance_to_pulse(near_m, ups);
            if lo < hi {
                return (lo, hi);
            }
            return (bounds.pos_min, bounds.pos_max);
        }
        let mut lo = bounds.pos_min;
        let mut hi = bounds
            .distance_to_pulse(self.model.normal_min_dist_m(), ups)
            .max(bounds.inf_pulse);
        if self.model == RicohModel::Gr4 {
            match cfg.ricoh_limiter {
                RicohFocusLimiter::Off => {}
                RicohFocusLimiter::Near => {
                    lo = bounds.distance_to_pulse(2.5, ups);
                    hi = bounds.distance_to_pulse(0.10, ups);
                }
                RicohFocusLimiter::Far => {
                    lo = bounds.inf_pulse;
                    hi = bounds.distance_to_pulse(0.45, ups);
                }
            }
        }
        lo = bounds.clamp_pos(lo);
        hi = bounds.clamp_pos(hi);
        if lo > hi {
            (hi, lo)
        } else {
            (lo, hi)
        }
    }

    fn update_gyro(&mut self, gyro_rad_s: [f64; 2], focal_mm: f64) {
        let gx = (finite_f64(gyro_rad_s[0], 0.0) * GYRO_COUNTS_PER_RAD_S) as f32;
        let gy = (finite_f64(gyro_rad_s[1], 0.0) * GYRO_COUNTS_PER_RAD_S) as f32;
        let idx = usize::from(self.gyro_head) % 40;
        self.gyro_ring[idx] = [gx, gy];
        self.gyro_head = ((idx + 1) % 40) as u8;
        if self.gyro_len < 40 {
            self.gyro_len += 1;
        }
        let n = usize::from(self.gyro_len);
        let mut sx = 0.0f64;
        let mut sy = 0.0f64;
        for s in &self.gyro_ring[..n] {
            sx += f64::from(s[0]);
            sy += f64::from(s[1]);
        }
        let (bx, by) = (sx / (n as f64), sy / (n as f64));
        let mag = (f64::from(gx) - bx).abs().max((f64::from(gy) - by).abs());
        let f_cl = focal_mm.clamp(10.0, 29.99);
        let t_pan = 9_868.0 - 236.0 * libm::floor(f_cl);
        let t_stop = libm::floor(12.0 + 0.043 * f_cl);
        let t_hyst = libm::floor(0.6 * t_pan - 1_000.0).max(t_stop);
        if !self.panning {
            if mag >= GYRO_ENTRY_COUNTS || mag >= t_pan {
                self.panning = true;
                self.pan_exit_count = 0;
            }
        } else if mag <= t_hyst {
            self.pan_exit_count = self.pan_exit_count.saturating_add(1);
            if self.pan_exit_count > 4 {
                self.panning = false;
                self.pan_exit_count = 0;
            }
        } else {
            self.pan_exit_count = 0;
        }
    }

    fn update_roi_and_subject(
        &mut self,
        obs: &StockFrameObs<'_>,
        cfg: &StockAfConfig,
    ) -> RicohRoiKind {
        let (aw, ah) = Self::area_size(cfg.area, cfg.mode, cfg.aspect_ratio);
        if !self.user_tapped {
            self.user_center = [
                finite_f64(obs.roi_norm[0], 0.5) as f32,
                finite_f64(obs.roi_norm[1], 0.5) as f32,
            ];
        }
        let base_roi = StockRoi::from_center_size(self.user_center[0], self.user_center[1], aw, ah);

        if cfg.area == StockAreaMode::Tracking {
            if let Some(grid) = obs.luma_grid {
                let seed = if self.tracker.is_initialized() {
                    self.active_roi
                } else {
                    base_roi
                };
                self.active_roi = self.tracker.update(grid, seed, cfg.aspect_ratio);
                self.selected_part = None;
                return RicohRoiKind::Standard;
            }
        }

        let face_enabled = match cfg.ricoh_face_mode {
            RicohFaceMode::Off => false,
            RicohFaceMode::On => true,
            RicohFaceMode::OnlyAutoArea => matches!(
                cfg.area,
                StockAreaMode::AutoArea
                    | StockAreaMode::AutoAreaCenter
                    | StockAreaMode::WideTracking
            ),
        };
        if !face_enabled {
            self.face.locked = false;
            self.selected_part = None;
            self.active_roi = base_roi;
            return RicohRoiKind::Standard;
        }

        // Classical non-DNN human face + dual-eye only (ignores non-human DNN classes).
        let mut best_face: Option<&StockDetection> = None;
        let mut best_eye: Option<&StockDetection> = None;
        for d in obs.detections {
            if !d.is_human || !d.roi.is_valid() || !d.score.is_finite() || d.score < 0.35 {
                continue;
            }
            if d.part == StockSubjectPart::Face {
                let prefer = match best_face {
                    None => true,
                    Some(cur) => {
                        let d_same = self.face.locked && d.candidate_id == self.face.id;
                        let c_same = self.face.locked && cur.candidate_id == self.face.id;
                        (d_same && !c_same) || (d_same == c_same && d.score > cur.score)
                    }
                };
                if prefer {
                    best_face = Some(d);
                }
            } else if d.part.is_eye() && best_eye.is_none_or(|e| d.score > e.score) {
                best_eye = Some(d);
            }
        }

        if let Some(f) = best_face {
            self.face.locked = true;
            self.face.id = f.candidate_id;
            self.face.miss_frames = 0;
            self.face.face_roi = f.roi.clamp_unit();
            if let Some(e) = best_eye.filter(|e| e.candidate_id == f.candidate_id) {
                self.face.eye_roi = Some(e.roi.clamp_unit());
                self.face.eye_part = Some(e.part);
                self.face.eye_extents = e.extent_units;
            } else {
                self.face.eye_roi = None;
                self.face.eye_part = None;
            }
        } else if let Some(e) = best_eye {
            self.face.locked = true;
            self.face.id = e.candidate_id;
            self.face.miss_frames = 0;
            self.face.face_roi = e.roi.clamp_unit();
            self.face.eye_roi = Some(e.roi.clamp_unit());
            self.face.eye_part = Some(e.part);
            self.face.eye_extents = e.extent_units;
        } else if self.face.locked {
            self.face.miss_frames = self.face.miss_frames.saturating_add(1);
            if self.face.miss_frames > RICOH_FACE_HOLD_FRAMES {
                self.face.locked = false;
                self.face.eye_roi = None;
                self.face.eye_part = None;
                self.face.eye_failed = false;
            }
        }

        if self.face.locked {
            // Keep an active Face contrast scan on the Face ROI instead of splicing a newly
            // appearing Eye ROI into the same focus-value curve mid-pass (stock evaluates Face
            // and Eye contrast ROIs separately rather than mixing them into one buffer).
            let hold_face_mid_scan =
                matches!(self.state, RicohState::WaitReady | RicohState::Scanning)
                    && self.scan_roi_kind == RicohRoiKind::Face;
            if !self.face.eye_failed && !hold_face_mid_scan {
                if let (Some(er), Some(ep)) = (self.face.eye_roi, self.face.eye_part) {
                    self.active_roi = er;
                    self.selected_part = Some(ep);
                    return RicohRoiKind::Eye;
                }
            }
            self.active_roi = self.face.face_roi;
            self.selected_part = Some(StockSubjectPart::Face);
            RicohRoiKind::Face
        } else {
            self.active_roi = base_roi;
            self.selected_part = None;
            RicohRoiKind::Standard
        }
    }

    fn held_roi_kind(&mut self) -> RicohRoiKind {
        if self.last_roi_kind == RicohRoiKind::Eye && self.face.locked && self.face.eye_failed {
            self.active_roi = self.face.face_roi;
            self.selected_part = Some(StockSubjectPart::Face);
            return RicohRoiKind::Face;
        }
        self.last_roi_kind
    }

    fn reset_scan_accum(&mut self, cur_p: i32, roi_kind: RicohRoiKind) {
        self.sample_len = 0;
        self.total_scan_idx = 0;
        self.peak_pulse = cur_p;
        self.peak_fv = -1.0;
        self.peak_idx = 0;
        self.up_count = 0;
        self.down_count = 0;
        self.y_sum_dn = 0.0;
        self.scan_roi_kind = roi_kind;
    }

    fn push_sample(&mut self, pulse: i32, fv: f32) {
        let len = usize::from(self.sample_len);
        if len < MAX_SCAN_SAMPLES {
            self.samples[len] = ScanSample { pulse, fv };
            self.sample_len += 1;
        } else {
            self.samples.copy_within(1..MAX_SCAN_SAMPLES, 0);
            self.samples[MAX_SCAN_SAMPLES - 1] = ScanSample { pulse, fv };
        }
    }

    fn drive_cmd(
        &self,
        cur_p: i32,
        target: i32,
        pps: u16,
        overshoot: bool,
        finish: Option<AfStatus>,
        bounds: &StockPlantBounds,
    ) -> (AfCommand, f64) {
        let delta = target.saturating_sub(cur_p);
        let max_cmd = self.model.max_single_cmd_pulses();
        let clamped_tgt = bounds.clamp_pos(cur_p.saturating_add(delta.clamp(-max_cmd, max_cmd)));
        let dir = if clamped_tgt < cur_p {
            MotorDir::Far
        } else {
            MotorDir::Near
        };
        let dp = clamped_tgt.abs_diff(cur_p);
        let use_over = overshoot && dir == MotorDir::Far && dp > 0;
        let via = if use_over {
            let v = bounds.clamp_pos(clamped_tgt.saturating_sub(RICOH_OVERSHOOT_PLS));
            (v < clamped_tgt).then_some(v)
        } else {
            None
        };
        let ms = ricoh_move_duration_ms(self.model, dp, pps, dir, false, via.is_some());
        let cmd = match finish {
            Some(status) => {
                if dp == 0 {
                    AfCommand::Finish(status)
                } else {
                    AfCommand::MoveAndFinish {
                        via_pulse: via,
                        target_pulse: clamped_tgt,
                        max_pps: pps,
                        status,
                    }
                }
            }
            None => match via {
                Some(v) => AfCommand::MoveVia {
                    via_pulse: v,
                    target_pulse: clamped_tgt,
                    max_pps: pps,
                },
                None => AfCommand::MoveTo {
                    target_pulse: clamped_tgt,
                    max_pps: pps,
                    flyby: false,
                },
            },
        };
        (cmd, ms)
    }

    fn estimate_phase_preslew(
        &self,
        obs: &StockFrameObs<'_>,
        cfg: &StockAfConfig,
        ups: f64,
        aperture_f: f64,
        fps: f64,
    ) -> Option<RicohPreslew> {
        let (cx, cy) = self.active_roi.center();
        if !self.model.in_pdaf_bounds(f64::from(cx), f64::from(cy)) {
            return None;
        }
        let gain = (f64::from(obs.iso.max(100)) / 100.0).clamp(1.0, 256.0);
        let gate = match self.model {
            RicohModel::Gr4 => GR4_PHASE_GATE_PER_SAMPLE,
            RicohModel::Gr3 | RicohModel::Gr3x => {
                let bin = (libm::floor(libm::log2(gain) * 2.0) as usize).min(15);
                GR4_PHASE_GATE_PER_SAMPLE * (RicohModel::gr3_phase_gate(bin, 1) / 960.0)
            }
        };
        let mut best_score = -1.0f64;
        let mut best_pls = 0i32;
        let mut far_pls = i32::MAX;
        let mut near_pls = i32::MIN;
        let mut sum_pls = 0i64;
        let mut count = 0usize;
        for z in obs.pdaf_zones {
            if !z.in_pdaf_region
                || !z.phase_defocus_um.is_finite()
                || !z.confidence.is_finite()
                || z.confidence <= 0.1
            {
                continue;
            }
            if finite_f64(z.hv_ratio, 1.0) <= 0.05 {
                continue;
            }
            let cl = finite_f64(z.contrast_l, 0.0);
            let cr = finite_f64(z.contrast_r, 0.0);
            if !(cl > gate && cr > gate) {
                continue;
            }
            let pls = round_half_away_i32(z.phase_defocus_um / ups);
            far_pls = far_pls.min(pls);
            near_pls = near_pls.max(pls);
            sum_pls += i64::from(pls);
            count += 1;
            let score = z.confidence * cl.min(cr) * finite_f64(z.roi_weight, 1.0).max(0.1);
            if score > best_score {
                best_score = score;
                best_pls = pls;
            }
        }
        if count == 0 {
            return None;
        }
        let mean_pls = (sum_pls / (count as i64)) as i32;
        Some(ricoh_phase_preslew(RicohPreslewInput {
            model: self.model,
            macro_mode: cfg.macro_mode,
            aperture_f,
            fps,
            exp_us: obs.exposure_us,
            peak_pls: best_pls,
            spread_far_pls: far_pls,
            spread_near_pls: near_pls,
            ave_far_pls: (far_pls + mean_pls) / 2,
            ave_near_pls: (near_pls + mean_pls) / 2,
            n_area: count,
        }))
    }

    fn fit_buffered_peak(&self) -> i32 {
        let len = usize::from(self.sample_len);
        if len < 5 {
            return self.peak_pulse;
        }
        let mut bi = 0usize;
        for i in 1..len {
            if self.samples[i].fv > self.samples[bi].fv {
                bi = i;
            }
        }
        if bi >= 2 && bi + 2 < len {
            let mut pts = [(0i32, 0.0f64); 5];
            for (k, slot) in pts.iter_mut().enumerate() {
                let s = self.samples[bi - 2 + k];
                *slot = (s.pulse, f64::from(s.fv));
            }
            ricoh_fit_peak_5pt(&pts)
        } else {
            self.samples[bi].pulse
        }
    }

    fn check_peak_confirmed(&self, thr: f64, y_mean_dn: f64, fv_per_px: f64, mode: usize) -> bool {
        let mc = mode_consts(self.model, mode);
        if y_mean_dn < mc.y_min || fv_per_px < mc.fv_min_px {
            return false;
        }
        let len = usize::from(self.sample_len);
        if self.peak_idx < 3
            || self.up_count < 3
            || self.down_count < 3
            || len < 5
            || self.total_scan_idx.saturating_sub(self.peak_idx) > 40
        {
            return false;
        }
        let mut bi = 0usize;
        for i in 1..len {
            if self.samples[i].fv > self.samples[bi].fv {
                bi = i;
            }
        }
        if bi < 3 || bi + 3 >= len {
            return false;
        }
        let pk = f64::from(self.samples[bi].fv);
        let left_near = f64::from(self.samples[bi - 1].fv);
        let right_near = f64::from(self.samples[bi + 1].fv);
        // Evaluate symmetric flank offsets `k >= 3` as the scan progresses within `peak_age <= 40`
        // rather than freezing at `bi +/- 3` (at fine 2 pls/frame AF-C stride, a half-sample-offset
        // parabola already hits flank ratio 2.0 at `k = 3`, and Standard-ROI prominence can still
        // be building inside the crest).
        let max_k = bi.min(len - 1 - bi);
        for k in 3..=max_k {
            let left = f64::from(self.samples[bi - k].fv);
            let right = f64::from(self.samples[bi + k].fv);
            let rise = pk - left;
            let drop = pk - right;
            if rise <= thr || drop <= thr {
                continue;
            }
            // Reject 1-sample impulse spikes (e.g. a single ROI-boundary jump on a flat plateau):
            // both immediate neighbors must rise above their outer flank shoulders.
            if left_near - left <= 0.02 * rise || right_near - right <= 0.02 * drop {
                continue;
            }
            let flank_ratio = rise / drop.max(1e-12);
            if !(0.5..=2.0).contains(&flank_ratio) {
                continue;
            }
            let dp_l =
                f64::from(self.samples[bi].pulse.abs_diff(self.samples[bi - k].pulse)).max(1.0);
            let dp_r =
                f64::from(self.samples[bi + k].pulse.abs_diff(self.samples[bi].pulse)).max(1.0);
            let slope_ratio = (rise / dp_l) / (drop / dp_r).max(1e-12);
            if (0.0..=5.0).contains(&slope_ratio) {
                return true;
            }
        }
        false
    }

    pub(crate) fn step(
        &mut self,
        obs: &StockFrameObs<'_>,
        cfg: &StockAfConfig,
        bounds: &StockPlantBounds,
        temp_c: Option<f64>,
    ) -> StockStepOutput {
        let v_max = self
            .model
            .v_max_at_temp(temp_c)
            .min(bounds.max_slew_at_temp(temp_c))
            .max(1);
        let cur_p = bounds.clamp_pos(obs.commanded_pulse);
        let ups = self.active_um_per_pulse(cfg, bounds);
        let aperture_f = bounds.clamp_f(obs.aperture_f);
        let mut force_snap = matches!(
            cfg.mode,
            StockFocusMode::Snap | StockFocusMode::FullPressSnap
        );

        if let Some([tx, ty]) = obs.tap_xy {
            match cfg.ricoh_touch_af {
                RicohTouchAf::Off => {}
                RicohTouchAf::MovePoint => {
                    self.user_center = [tx.clamp(0.0, 1.0), ty.clamp(0.0, 1.0)];
                    self.user_tapped = true;
                    self.tracker.reset();
                }
                RicohTouchAf::MoveAndFocus | RicohTouchAf::MoveFocusAndShoot => {
                    self.user_center = [tx.clamp(0.0, 1.0), ty.clamp(0.0, 1.0)];
                    self.user_tapped = true;
                    self.tracker.reset();
                    self.state = RicohState::Init;
                }
                RicohTouchAf::FullPressSnap => {
                    force_snap = true;
                }
            }
        }

        let sampled_roi_kind = self.last_roi_kind;
        let roi_kind = if obs.vision_updated || obs.tap_xy.is_some() {
            self.update_gyro(obs.gyro_rad_s, bounds.focal_length_mm);
            self.update_roi_and_subject(obs, cfg)
        } else {
            self.held_roi_kind()
        };
        self.last_roi_kind = roi_kind;

        // Snap & Full-Press Snap: bypass PDAF/CDAF and keep idle live-view readout.
        if force_snap {
            let mut tgt = bounds.distance_to_pulse(cfg.snap_distance.meters(), ups);
            if cfg.nd_engaged {
                tgt = bounds.clamp_pos(tgt.saturating_add(self.model.nd_shift_pls()));
            }
            let (cmd, ms) = self.drive_cmd(cur_p, tgt, v_max, true, Some(AfStatus::Locked), bounds);
            self.state = RicohState::Complete;
            self.last_status = Some(AfStatus::Locked);
            return self.out(
                cmd,
                Some(AfStatus::Locked),
                self.model.idle_lv_hz() as f32,
                false,
                ms,
            );
        }

        let is_cont = matches!(
            cfg.mode,
            StockFocusMode::AfC | StockFocusMode::AfF | StockFocusMode::Movie
        );
        let gain = (f64::from(obs.iso.max(100)) / 100.0).clamp(1.0, 256.0);
        let y_dn = luma_to_dn(obs.cdaf.luma);
        let mode_idx = if cfg.mode == StockFocusMode::Movie {
            4
        } else {
            usize::from(self.tier.min(3))
        };
        let mc = mode_consts(self.model, mode_idx);
        let area_px = (mc.n_ref * f64::from((self.active_roi.area() / 0.0096).clamp(0.15, 4.0)))
            .max(64.0) as u32;
        let sens_k = self.pass.min(2);
        let slot = ricoh_prominence_slot(roi_kind, sens_k, self.face.eye_extents);
        let (thr_h, thr_v) = ricoh_noise_threshold(self.model, mode_idx, gain, area_px, y_dn, slot);

        let fv_h_raw = obs.cdaf.detail.map_or(obs.cdaf.fv_hi, |d| d.fv_hi_h);
        let fv_v_raw = obs
            .fv_vertical
            .or_else(|| obs.cdaf.detail.map(|d| d.fv_hi_v))
            .unwrap_or(0.0);
        let snr_h = cdaf_snr(fv_h_raw, obs.cdaf.noise_floor_est, y_dn);
        let snr_v = cdaf_snr(fv_v_raw, obs.cdaf.noise_floor_est, y_dn);
        let use_vertical = snr_h <= 0.5 && snr_v > snr_h;
        let active_snr = if use_vertical { snr_v } else { snr_h };
        let active_thr = if use_vertical { thr_v } else { thr_h };
        let fv_norm = active_snr * 0.005;
        let fv_per_px = active_snr * 0.5;

        match self.state {
            RicohState::Init => {
                let (lo, hi) = self.compute_search_bounds(cfg, bounds);
                self.search_min = lo;
                self.search_max = hi;
                self.saved_pre_af_pulse = cur_p;
                self.pass = 0;
                self.face.eye_failed = false;
                self.last_status = None;
                self.tier = ricoh_select_initial_tier(gain, gain * 0.5);
                let caf_hz = self.model.caf_tier_hz(self.tier);
                self.wait_frames = ricoh_iris_wait_frames(
                    self.last_aperture_f,
                    aperture_f,
                    caf_hz,
                    obs.exposure_us,
                    0,
                );
                self.last_aperture_f = aperture_f;
                self.reset_scan_accum(cur_p, roi_kind);

                let preslew = self.estimate_phase_preslew(obs, cfg, ups, aperture_f, caf_hz);
                self.last_preslew = preslew;
                self.used_pdaf_preslew = preslew.is_some();
                self.state = RicohState::WaitReady;

                if let Some(ps) = preslew {
                    self.scan_dir = ps.scan_dir;
                    let raw_tgt = cur_p.saturating_add(ps.move_dir.sign() * ps.move_pulses);
                    let tgt = raw_tgt.clamp(self.search_min, self.search_max);
                    let (cmd, ms) = self.drive_cmd(cur_p, tgt, v_max, ps.overshoot, None, bounds);
                    return self.out(cmd, None, caf_hz as f32, true, ms);
                }
                self.scan_dir = if cur_p <= (lo + hi) / 2 {
                    MotorDir::Near
                } else {
                    MotorDir::Far
                };
                self.out(
                    AfCommand::Capture { frames: 1 },
                    None,
                    caf_hz as f32,
                    false,
                    0.0,
                )
            }
            RicohState::WaitReady => {
                let caf_hz = self.model.caf_tier_hz(self.tier);
                if self.wait_frames > 0 {
                    self.wait_frames -= 1;
                    return self.out(
                        AfCommand::Capture { frames: 1 },
                        None,
                        caf_hz as f32,
                        false,
                        0.0,
                    );
                }
                self.scan_start_pulse = cur_p;
                self.reset_scan_accum(cur_p, sampled_roi_kind);
                self.state = RicohState::Scanning;
                self.step_scan_frame(
                    cur_p,
                    (fv_norm, fv_per_px, y_dn, active_thr),
                    (mode_idx, gain, aperture_f, v_max),
                    (obs, cfg, bounds),
                )
            }
            RicohState::Scanning => {
                if sampled_roi_kind != self.scan_roi_kind {
                    self.reset_scan_accum(cur_p, sampled_roi_kind);
                }
                self.step_scan_frame(
                    cur_p,
                    (fv_norm, fv_per_px, y_dn, active_thr),
                    (mode_idx, gain, aperture_f, v_max),
                    (obs, cfg, bounds),
                )
            }
            RicohState::PeakReturn => {
                let fitted = self.fit_buffered_peak();
                let pr = ricoh_peak_return(
                    self.model,
                    self.scan_dir,
                    cur_p,
                    fitted,
                    self.last_v_scan,
                    cfg.ricoh_calibrated_backlash_pls,
                );
                let tgt = pr.target_pulse.clamp(self.search_min, self.search_max);
                self.locked_fv_ref = f64::from(self.peak_fv.max(0.0));
                self.locked_noise_ref = active_thr;
                self.locked_roi_ref = self.active_roi;
                self.scene_change_count = 0;
                self.last_status = Some(AfStatus::Locked);
                self.state = RicohState::Complete;
                let finish = (!is_cont).then_some(AfStatus::Locked);
                let (cmd, ms) = self.drive_cmd(cur_p, tgt, v_max, pr.overshoot, finish, bounds);
                self.out(
                    cmd,
                    Some(AfStatus::Locked),
                    self.model.idle_lv_hz() as f32,
                    false,
                    ms,
                )
            }
            RicohState::FailReturn => {
                let park = if !cfg.macro_mode && cfg.mode != StockFocusMode::Movie {
                    bounds.distance_to_pulse(RICOH_FAIL_PARK_M, ups)
                } else {
                    self.saved_pre_af_pulse
                };
                self.last_status = Some(AfStatus::Failed);
                self.state = RicohState::Complete;
                let finish = (!is_cont).then_some(AfStatus::Failed);
                let (cmd, ms) = self.drive_cmd(cur_p, park, v_max, true, finish, bounds);
                self.out(
                    cmd,
                    Some(AfStatus::Failed),
                    self.model.idle_lv_hz() as f32,
                    false,
                    ms,
                )
            }
            RicohState::Complete => {
                let lv_hz = self.model.idle_lv_hz() as f32;
                if !is_cont {
                    let st = self.last_status.unwrap_or(AfStatus::Failed);
                    return self.out(AfCommand::Finish(st), Some(st), lv_hz, false, 0.0);
                }
                // Reactive AF-C: hold stationary while locked; suppress re-trigger during pan.
                if self.panning {
                    return self.out(
                        AfCommand::Capture { frames: 1 },
                        self.last_status,
                        lv_hz,
                        false,
                        0.0,
                    );
                }
                let t_sc = (0.60 * fv_norm.abs().max(self.locked_fv_ref.abs()))
                    .max(active_thr.max(self.locked_noise_ref))
                    .max(0.003);
                let (cx, cy) = self.active_roi.center();
                let (rx, ry) = self.locked_roi_ref.center();
                let shift_units =
                    ((f64::from((cx - rx).abs()) + f64::from((cy - ry).abs())) * 1_000.0) as i32;
                let w_units = (f64::from(self.locked_roi_ref.width()) * 1_000.0) as i32;
                let roi_thr = 16.max(2 * (w_units + 250) / 1_000);
                if (fv_norm - self.locked_fv_ref).abs() > t_sc || shift_units > roi_thr {
                    self.scene_change_count = self.scene_change_count.saturating_add(1);
                } else {
                    self.scene_change_count = 0;
                }
                if self.scene_change_count > 2 || shift_units > roi_thr {
                    self.scene_change_count = 0;
                    self.state = RicohState::Init;
                    return self.out(AfCommand::Capture { frames: 1 }, None, lv_hz, false, 0.0);
                }
                if cfg.mode == StockFocusMode::Movie && self.model.supports_movie_wobble() {
                    let delta = i32::from(self.movie_wobble_sign) * 2;
                    self.movie_wobble_sign = -self.movie_wobble_sign;
                    let tgt = (cur_p + delta).clamp(self.search_min, self.search_max);
                    let pps = v_max.min(120).max(self.model.v_min().min(v_max));
                    let mut out = self.out(
                        AfCommand::MoveTo {
                            target_pulse: tgt,
                            max_pps: pps,
                            flyby: false,
                        },
                        self.last_status,
                        lv_hz,
                        false,
                        ricoh_move_duration_ms(
                            self.model,
                            tgt.abs_diff(cur_p),
                            pps,
                            if delta >= 0 {
                                MotorDir::Near
                            } else {
                                MotorDir::Far
                            },
                            true,
                            false,
                        ),
                    );
                    out.wobble_half_amp_steps = 2;
                    return out;
                }
                self.out(
                    AfCommand::Capture { frames: 1 },
                    self.last_status,
                    lv_hz,
                    false,
                    0.0,
                )
            }
        }
    }

    fn step_scan_frame(
        &mut self,
        cur_p: i32,
        fv_tuple: (f64, f64, f64, f64),
        env: (usize, f64, f64, u16),
        ctx: (&StockFrameObs<'_>, &StockAfConfig, &StockPlantBounds),
    ) -> StockStepOutput {
        let (fv_norm, _fv_per_px_cur, y_dn, active_thr) = fv_tuple;
        let (mode_idx, gain, aperture_f, v_max) = env;
        let (obs, cfg, bounds) = ctx;
        let caf_hz = self.model.caf_tier_hz(self.tier);
        let fv_f32 = fv_norm as f32;

        if self.sample_len > 0 {
            let prev = self.samples[usize::from(self.sample_len) - 1].fv;
            if fv_f32 > prev {
                if fv_f32 > self.peak_fv {
                    self.up_count = self.up_count.saturating_add(1);
                }
            } else if fv_f32 < prev && self.peak_fv > 0.0 {
                self.down_count = self.down_count.saturating_add(1);
            }
        }
        self.push_sample(cur_p, fv_f32);
        self.y_sum_dn += y_dn;
        if fv_f32 > self.peak_fv {
            self.peak_fv = fv_f32;
            self.peak_pulse = cur_p;
            self.peak_idx = self.total_scan_idx;
            self.down_count = 0;
        }
        let y_mean = self.y_sum_dn / f64::from(self.total_scan_idx.saturating_add(1));
        let peak_fv_per_px = f64::from(self.peak_fv.max(0.0)) * 100.0;
        if self.check_peak_confirmed(active_thr, y_mean, peak_fv_per_px, mode_idx) {
            self.state = RicohState::PeakReturn;
            return self.out(
                AfCommand::Capture { frames: 1 },
                None,
                caf_hz as f32,
                false,
                0.0,
            );
        }
        let peak_age = self.total_scan_idx.saturating_sub(self.peak_idx);
        self.total_scan_idx = self.total_scan_idx.saturating_add(1);

        let rem = match self.scan_dir {
            MotorDir::Near => (self.search_max - cur_p).max(0),
            MotorDir::Far => (cur_p - self.search_min).max(0),
        };
        // Monotonic-fall reversal (pass < 2): when a scan starts on/near a real above-floor peak
        // (e.g. peak_idx < 3 outside phase coverage) or passes an unconfirmed crest and focus
        // value keeps collapsing, reverse immediately instead of sweeping blindly to the endstop.
        // Flat/dark scenes and 1-sample plateau spikes do not trigger this and still sweep full
        // stroke to the 2.5 m fail-park.
        // On pass 0 after a phase pre-slew, finish traversing the mandatory 3*base_step run-up
        // backoff (24 pls normal, 30 pls GR IIIx macro) before reversing on a monotonic fall so a
        // faint background bump behind the subject does not abort the sweep toward the phase peak.
        let past_preslew_runup = !(self.used_pdaf_preslew && self.pass == 0)
            || cur_p.abs_diff(self.scan_start_pulse)
                >= (3 * self.model.base_step(cfg.macro_mode)).unsigned_abs();
        let monotonic_fall =
            if self.pass < 2 && past_preslew_runup && peak_age >= 6 && self.down_count >= 5 {
                let mc = mode_consts(self.model, mode_idx);
                let peak_fv_f64 = f64::from(self.peak_fv.max(0.0));
                let fall_drop = peak_fv_f64 - fv_norm;
                let len = usize::from(self.sample_len);
                let tail_falling = len >= 6
                    && self.samples[len - 1].fv < self.samples[len - 4].fv
                    && f64::from(self.samples[len - 6].fv - self.samples[len - 1].fv)
                        > 0.05 * fall_drop;
                y_mean >= mc.y_min
                    && peak_fv_per_px >= mc.fv_min_px
                    && fall_drop > active_thr.max(0.003) * 2.0
                    && fall_drop >= 0.50 * peak_fv_f64
                    && tail_falling
            } else {
                false
            };
        if rem == 0 || monotonic_fall {
            if self.pass < 2 {
                self.scan_dir = match self.scan_dir {
                    MotorDir::Near => MotorDir::Far,
                    MotorDir::Far => MotorDir::Near,
                };
                self.pass += 1;
                if self.face.locked && self.face.eye_roi.is_some() {
                    self.face.eye_failed = true;
                }
                if self.pass == 2 {
                    let bv_cur = finite_f64(obs.ev, 0.0) - 5.0;
                    self.tier = ricoh_step_down_tier(
                        self.tier,
                        gain,
                        gain * 0.25,
                        aperture_f,
                        bv_cur,
                        obs.assist_active,
                    );
                }
                self.wait_frames = 0;
                self.state = RicohState::WaitReady;
                return self.out(
                    AfCommand::Capture { frames: 1 },
                    None,
                    self.model.caf_tier_hz(self.tier) as f32,
                    false,
                    0.0,
                );
            }
            self.state = RicohState::FailReturn;
            return self.out(
                AfCommand::Capture { frames: 1 },
                None,
                caf_hz as f32,
                false,
                0.0,
            );
        }

        let cont_fine = matches!(
            cfg.mode,
            StockFocusMode::AfC | StockFocusMode::AfF | StockFocusMode::Movie
        );
        let v_scan = ricoh_scan_speed(
            self.model,
            cfg.macro_mode,
            cont_fine,
            self.pass,
            caf_hz,
            (rem, self.scan_dir),
            v_max,
        );
        self.last_v_scan = v_scan;
        let stride = round_half_away_i32(f64::from(v_scan) / caf_hz).max(1);
        let tgt = bounds
            .clamp_pos(cur_p.saturating_add(self.scan_dir.sign() * stride))
            .clamp(self.search_min, self.search_max);
        let dp = tgt.abs_diff(cur_p);
        let ms = (f64::from(dp) / f64::from(v_scan.max(1))) * 1_000.0;
        self.out(
            AfCommand::MoveTo {
                target_pulse: tgt,
                max_pps: v_scan,
                flyby: true,
            },
            None,
            caf_hz as f32,
            false,
            ms,
        )
    }

    fn out(
        &self,
        command: AfCommand,
        status: Option<AfStatus>,
        hz: f32,
        pdaf_active: bool,
        estimated_move_ms: f64,
    ) -> StockStepOutput {
        StockStepOutput {
            command,
            status,
            active_roi: self.active_roi,
            has_active_roi: !self.tracker.is_lost(),
            tracker_lost: self.tracker.is_lost(),
            selected_part: self.selected_part,
            requested_readout_hz: hz,
            pdaf_active,
            low_light_flag: self.tier >= 2,
            release_allowed: status == Some(AfStatus::Locked),
            wobble_half_amp_steps: 0,
            commanded_pps: 0,
            estimated_move_ms,
            scan_pass: self.pass,
            waiting_target_switch: false,
            axial_shift_um: 0.0,
            obstacle_mask_applied: false,
        }
    }
}
