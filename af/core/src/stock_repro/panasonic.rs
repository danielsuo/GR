//! Clean-room `#![no_std]` Panasonic Lumix DMC-GM1 / DMC-GM5 + H-FS12032 12-32 mm
//! stock contrast-only autofocus reproduction (`0%` PDAF, zero DFD).
//!
//! Key behavioral properties:
//! - **480 Hz sub-frame stepper** (`28,800` slew / `24,000` scan / `12,960` self-start pps)
//!   with 24-entry quantized speed table skipping the `6,720..=11,520 pps` resonance notch,
//!   discrete-time trapezoidal ramp, and stateful `6`-step backlash compensator (`1`-step deadband).
//! - **240 Hz 3-band CDAF** with 3 readout-subsampling noise tables (normal, intermediate,
//!   1:1 unbinned/Pinpoint), `2x` band-0/1 noise penalty at `>= 240 Hz`, and 5-knot luma scaling.
//! - **Mid-exposure position alignment & non-uniform 3-point equiangular peak fit** (`i64` and
//!   sub-step `f64`) with optional asymmetric flank-weight bias.
//! - **`<= 60 Hz` wobble cap** (identically `0` at `100..240 Hz` on H-FS12032), breathing-capped
//!   amplitude with `100->400%` streak growth and `100->75%` reversal taper.
//! - **`AFS` / `AFF` (dual hysteresis leaky buckets + tracker-box gate) / `AFC`:**
//!   - **GM1:** `10 ms` tick quantization, `n >= 3` unclamped lag-2 velocity predictor, `24 um`
//!     stride (`96 um` recovery), Face-only (up to 15 faces).
//!   - **GM5:** `1 ms` ticks, `n >= 4` (fast) / `6` (normal), `1,000 ms` age filter,
//!     `44 / 143 DOF/s` clamp/outlier-drop, `24 / 48 um` stride (`>= 12 DOF/s`), Face/Eye
//!     (nearest/highest-priority eye of primary face).
//! - **`23-Area` (`4-5-5-5-4` staggered), `1-Area` (5 sizes), `Pinpoint`, `AF Tracking`**
//!   (reverts to `1-Area` on loss or monochrome), and **`-4 EV` Low-Light AF** (multi-frame
//!   integration without stroke truncation). Zero obstacle mask, lens-only focus.

use super::{
    cdaf_snr, finite_f32, finite_f64, luma_to_dn, round_half_away_i32, StockAfConfig,
    StockAfDescriptor, StockAreaMode, StockDetection, StockFocusMode, StockFrameObs,
    StockPlantBounds, StockProvenance, StockRoi, StockStepOutput, StockSubjectPart,
};
use crate::types::{AfCommand, AfStatus, MotorDir};
use serde::{Deserialize, Serialize};

pub const PANASONIC_GM1_WIDE_DESCRIPTOR: StockAfDescriptor = StockAfDescriptor {
    profile_id: "panasonic_gm1_12_32",
    label: "Panasonic GM1 12mm 240 Hz CDAF (Clean-Room Model)",
    short_label: "GM1 240 Hz CDAF",
    mechanism_summary: "0% PDAF, no DFD: 240 Hz 3-band fly-by CDAF (2x band-0/1 noise @ 240 Hz), \
        3-pt equiangular peak fit, <=60 Hz wobble (0 @ 100-240 Hz), AFF leaky-bucket re-trigger, \
        GM1 10 ms n>=3 unclamped AFC predictor, 24 um stride, no obstacle mask, lens-only.",
    provenance: StockProvenance::FirmwareVerified,
    detection: "Face-only (up to 15 faces, 100 ms debounce, no Eye AF, no DNN)",
    tracking: "Color/shape lock-on; reverts to 1-Area on loss or monochrome (no deep re-ID)",
    fusion:
        "0% PDAF/DFD; 3-band CDAF + 3-pt equiangular peak; AFC 10 ms n>=3 unclamped (70 ms lead)",
    drive: "28,800/24,000/12,960 pps 480 Hz stepper, skips 6,720-11,520 notch, 6-step backlash",
    has_eye_af: false,
    has_subject_dnn: false,
    uses_obstacle_mask: false,
    uses_axial_ibis: false,
};

pub const PANASONIC_GM5_WIDE_DESCRIPTOR: StockAfDescriptor = StockAfDescriptor {
    profile_id: "panasonic_gm5_12_32",
    label: "Panasonic GM5 12mm 240 Hz CDAF (Clean-Room Model)",
    short_label: "GM5 240 Hz CDAF",
    mechanism_summary: "0% PDAF, no DFD: 240 Hz 3-band fly-by CDAF, 3-pt equiangular peak fit, \
        <=60 Hz wobble (0 @ 100-240 Hz), AFF hysteresis re-trigger, GM5 1 ms n>=4/6 AFC predictor \
        with 44/143 DOF/s clamp/drop, 24/48 um stride, Face/Eye AF, no obstacle mask, lens-only.",
    provenance: StockProvenance::FirmwareVerified,
    detection: "Face/Eye (up to 15 faces, nearest eye of primary face, 100 ms debounce, no DNN)",
    tracking: "Color/shape lock-on; reverts to 1-Area on loss or monochrome (no deep re-ID)",
    fusion: "0% PDAF/DFD; 3-band CDAF + 3-pt equiangular; AFC 1 ms n>=4/6, 44/143 DOF/s clamp/drop",
    drive: "28,800/24,000/12,960 pps 480 Hz stepper, skips 6,720-11,520 notch, 6-step backlash",
    has_eye_af: true,
    has_subject_dnn: false,
    uses_obstacle_mask: false,
    uses_axial_ibis: false,
};

pub const PANASONIC_GM1_TELE_DESCRIPTOR: StockAfDescriptor = StockAfDescriptor {
    profile_id: "panasonic_gm1_12_32_tele",
    label: "Panasonic GM1 32mm 240 Hz CDAF (Clean-Room Model)",
    short_label: "GM1 32mm CDAF",
    mechanism_summary: "0% PDAF, no DFD at 30.72 mm f/5.6 (2,944 optical / 3,797 total steps): \
        240 Hz 3-band CDAF, 3-pt equiangular peak, <=60 Hz wobble, GM1 10 ms n>=3 unclamped AFC, \
        24 um stride, Face-only, no obstacle mask, lens-only.",
    provenance: StockProvenance::FirmwareVerified,
    detection: "Face-only (up to 15 faces, 100 ms debounce, no Eye AF, no DNN)",
    tracking: "Color/shape lock-on; reverts to 1-Area on loss or monochrome (no deep re-ID)",
    fusion:
        "0% PDAF/DFD; 3-band CDAF + 3-pt equiangular peak; AFC 10 ms n>=3 unclamped (70 ms lead)",
    drive: "28,800/24,000/12,960 pps (39/33 mm/s), skips 6,720-11,520 notch, 6-step backlash",
    has_eye_af: false,
    has_subject_dnn: false,
    uses_obstacle_mask: false,
    uses_axial_ibis: false,
};

pub const PANASONIC_GM5_TELE_DESCRIPTOR: StockAfDescriptor = StockAfDescriptor {
    profile_id: "panasonic_gm5_12_32_tele",
    label: "Panasonic GM5 32mm 240 Hz CDAF (Clean-Room Model)",
    short_label: "GM5 32mm CDAF",
    mechanism_summary: "0% PDAF, no DFD at 30.72 mm f/5.6 (2,944 optical / 3,797 total steps): \
        240 Hz 3-band CDAF, 3-pt equiangular peak, <=60 Hz wobble, GM5 1 ms n>=4/6 AFC with \
        44/143 DOF/s clamp/drop, 24/48 um stride, Face/Eye, no obstacle mask, lens-only.",
    provenance: StockProvenance::FirmwareVerified,
    detection: "Face/Eye (up to 15 faces, nearest eye of primary face, 100 ms debounce, no DNN)",
    tracking: "Color/shape lock-on; reverts to 1-Area on loss or monochrome (no deep re-ID)",
    fusion: "0% PDAF/DFD; 3-band CDAF + 3-pt equiangular; AFC 1 ms n>=4/6, 44/143 DOF/s clamp/drop",
    drive: "28,800/24,000/12,960 pps (39/33 mm/s), skips 6,720-11,520 notch, 6-step backlash",
    has_eye_af: true,
    has_subject_dnn: false,
    uses_obstacle_mask: false,
    uses_axial_ibis: false,
};

/// Lower bound of the skipped H-FS12032 stepper resonance notch (pps).
pub const PANASONIC_NOTCH_LO_PPS: u16 = 6_720;
/// Upper bound of the skipped H-FS12032 stepper resonance notch (pps).
pub const PANASONIC_NOTCH_HI_PPS: u16 = 11_520;
/// Highest safe quantized rate below the resonance notch (pps).
const BELOW_NOTCH_PPS: u16 = 5_760;
/// Default uncalibrated H-FS12032 backlash (steps, canonical `+1` Near direction).
pub const PANASONIC_DEFAULT_BACKLASH_STEPS: i32 = 6;
/// Self-start (no-ramp / wobble) stepping velocity (pps).
pub const PANASONIC_SELF_START_PPS: u16 = 12_960;
/// AFC shutter-lag prediction lead (ms).
pub const PANASONIC_AFC_LEAD_MS: i64 = 70;
/// AFC timeout constant (ms) on both GM1 and GM5.
pub const PANASONIC_AFC_TIMEOUT_MS: i64 = 750;

/// 24-entry quantized H-FS12032 stepping-rate table (skips `6,720..=11,520 pps`).
pub const PANASONIC_PPS_TABLE: [u16; 24] = [
    28_800, 27_840, 26_880, 25_920, 24_960, 24_000, 23_040, 22_080, 21_120, 20_160, 19_200, 18_240,
    17_280, 16_320, 15_360, 14_400, 13_440, 12_480, 5_760, 4_800, 3_840, 2_880, 1_920, 960,
];

/// Image-plane velocity table (`mm/s`) at wide endpoint `z = 0`.
pub const PANASONIC_ZVEL_Z0: [u16; 24] = [
    34, 33, 32, 31, 30, 29, 27, 26, 25, 24, 23, 22, 21, 19, 18, 17, 16, 15, 7, 6, 5, 3, 2, 1,
];

/// Image-plane velocity table (`mm/s`) at tele endpoint `z = 31`.
pub const PANASONIC_ZVEL_Z31: [u16; 24] = [
    39, 38, 37, 35, 34, 33, 32, 30, 29, 28, 26, 25, 24, 22, 21, 20, 18, 17, 8, 7, 5, 4, 3, 1,
];

/// 1/3-EV aperture lookup table (`f/1.0..f/22.0`, scaled by `100`, 28 entries).
pub const PANASONIC_FNO_X100: [u16; 28] = [
    100, 110, 120, 140, 160, 180, 200, 220, 250, 280, 320, 350, 400, 450, 500, 560, 630, 710, 800,
    900, 1_000, 1_100, 1_300, 1_400, 1_600, 1_800, 2_000, 2_200,
];

const COC_AFS_UM: [u32; 8] = [12, 24, 48, 96, 192, 384, 768, 1_536];
const COC_MOV_UM: [u32; 8] = [12, 24, 48, 96, 192, 384, 384, 384];

/// `23-Area` top-left `(row, col)` origins of `2x2` tiles on a `12x12` grid (`4-5-5-5-4` layout).
pub const PANASONIC_AREA_23_ORIGINS: [(u8, u8); 23] = [
    (5, 5),
    (5, 3),
    (5, 7),
    (3, 5),
    (7, 5),
    (3, 3),
    (3, 7),
    (7, 3),
    (7, 7),
    (1, 3),
    (1, 5),
    (1, 7),
    (2, 9),
    (4, 9),
    (6, 9),
    (8, 9),
    (9, 7),
    (9, 5),
    (9, 3),
    (8, 1),
    (6, 1),
    (4, 1),
    (2, 1),
];

/// `23-Area` center-weighted Q8 bias (`0..=256`).
pub const PANASONIC_AREA_23_WEIGHTS: [u16; 23] = [
    256, 64, 64, 64, 64, 32, 32, 32, 32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

struct NoiseTable {
    base_knot_q8: i32,
    bands: [[u16; 8]; 3],
    luma_knots: [u16; 5],
    luma_weights_q8: [u16; 5],
}

const NOISE_TABLE_A: NoiseTable = NoiseTable {
    base_knot_q8: -320,
    bands: [
        [170, 220, 280, 360, 480, 680, 1_050, 1_700],
        [140, 170, 210, 260, 330, 460, 650, 1_000],
        [50, 60, 75, 100, 135, 180, 260, 380],
    ],
    luma_knots: [0, 30, 250, 800, 3_500],
    luma_weights_q8: [192, 281, 281, 217, 64],
};

const NOISE_TABLE_B: NoiseTable = NoiseTable {
    base_knot_q8: -620,
    bands: [
        [300, 380, 480, 620, 860, 1_200, 1_700, 2_300],
        [200, 250, 320, 400, 530, 720, 980, 1_350],
        [90, 110, 140, 200, 280, 380, 520, 720],
    ],
    luma_knots: [0, 30, 250, 800, 3_500],
    luma_weights_q8: [192, 256, 281, 230, 76],
};

const NOISE_TABLE_C: NoiseTable = NoiseTable {
    base_knot_q8: -300,
    bands: [
        [120, 140, 175, 220, 290, 400, 540, 750],
        [80, 95, 110, 135, 170, 225, 290, 400],
        [85, 100, 125, 155, 210, 280, 380, 500],
    ],
    luma_knots: [0, 30, 200, 800, 3_500],
    luma_weights_q8: [192, 243, 294, 217, 76],
};

/// Readout-subsampling contrast noise table selector (identical on GM1 and GM5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VenusNoiseTableKind {
    /// Normal live-view subsampling (table A).
    Normal,
    /// Intermediate subsampling (table B).
    Intermediate,
    /// 1:1 unbinned / Pinpoint crop (table C).
    Unbinned,
}

/// Panasonic GM-series body variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PanasonicBody {
    Gm1,
    Gm5,
}

impl PanasonicBody {
    pub const fn mfd_ratio_thresh_q8(self) -> u32 {
        match self {
            Self::Gm1 => 1_536,
            Self::Gm5 => 1_485,
        }
    }

    pub const fn has_eye_af(self) -> bool {
        matches!(self, Self::Gm5)
    }

    pub const fn quantize_ms(self, t_ms: i64) -> i64 {
        match self {
            Self::Gm1 => (t_ms / 10) * 10,
            Self::Gm5 => t_ms,
        }
    }
}

/// H-FS12032 12-32 mm zoom endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PanasonicZoom {
    WideZ0,
    TeleZ31,
}

impl PanasonicZoom {
    pub const fn dof_steps_10um(self) -> u32 {
        match self {
            Self::WideZ0 => 30,
            Self::TeleZ31 => 42,
        }
    }

    pub const fn breath_div(self) -> u32 {
        match self {
            Self::WideZ0 => 7_395,
            Self::TeleZ31 => 3_318,
        }
    }

    pub const fn c_mfd(self) -> u8 {
        match self {
            Self::WideZ0 => 251,
            Self::TeleZ31 => 234,
        }
    }

    pub const fn fno_open_x100(self) -> u32 {
        match self {
            Self::WideZ0 => 350,
            Self::TeleZ31 => 560,
        }
    }

    pub const fn max_zvel_mm_s(self) -> u32 {
        match self {
            Self::WideZ0 => 29,
            Self::TeleZ31 => 33,
        }
    }

    pub const fn f_nom_mm(self) -> u32 {
        match self {
            Self::WideZ0 => 12,
            Self::TeleZ31 => 31,
        }
    }

    pub const fn mfd_mm(self) -> u32 {
        match self {
            Self::WideZ0 => 200,
            Self::TeleZ31 => 300,
        }
    }

    pub const fn optical_stroke_steps(self) -> i32 {
        match self {
            Self::WideZ0 => 882,
            Self::TeleZ31 => 2_944,
        }
    }

    pub const fn zvel_table(self) -> &'static [u16; 24] {
        match self {
            Self::WideZ0 => &PANASONIC_ZVEL_Z0,
            Self::TeleZ31 => &PANASONIC_ZVEL_Z31,
        }
    }
}

/// Five `1-Area` sizes on the `12x12` grid (`2x2, 2x2, 4x4, 6x6, 8x8` cells).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PanasonicOneAreaSize {
    Xs,
    S,
    #[default]
    M,
    L,
    Xl,
}

impl PanasonicOneAreaSize {
    pub const fn cells(self) -> u8 {
        match self {
            Self::Xs | Self::S => 2,
            Self::M => 4,
            Self::L => 6,
            Self::Xl => 8,
        }
    }
}

/// Sub-frame motor control clock `f_ctrl(fps)` in Hz.
pub const fn panasonic_control_hz(fps: u32) -> u32 {
    match fps {
        60 | 120 | 240 => 480,
        25 | 50 | 100 | 200 => 200,
        24 | 30 | 34 | 40 | 48 | 80 => 8 * fps,
        _ => 480,
    }
}

/// Maps requested image-plane velocity (`mm/s`) to the 24-entry quantized `PPS` table
/// (ties round faster; skips the `6,720..=11,520 pps` resonance notch).
pub fn panasonic_zvel_to_pps(zvel_mm_s: u32, zvel_table: &[u16; 24]) -> u16 {
    let mut found = None;
    for (r, &zv) in zvel_table.iter().enumerate() {
        if u32::from(zv) <= zvel_mm_s {
            found = Some(r);
            break;
        }
    }
    let Some(mut r) = found else {
        return 960;
    };
    if r > 0 {
        let lo = u32::from(zvel_table[r]);
        let hi = u32::from(zvel_table[r - 1]);
        if zvel_mm_s.saturating_sub(lo) >= hi.saturating_sub(zvel_mm_s) {
            r -= 1;
        }
    }
    PANASONIC_PPS_TABLE[r]
}

/// Clamps `pps` to `[1, max_legal]` while guaranteeing it never lands in `[6,720, 11,520]`.
pub fn panasonic_clamp_pps_outside_notch(pps: u16, max_legal: u16) -> u16 {
    let cap = max_legal.max(1);
    let mut v = pps.clamp(1, cap);
    if (PANASONIC_NOTCH_LO_PPS..=PANASONIC_NOTCH_HI_PPS).contains(&v) {
        v = BELOW_NOTCH_PPS.min(cap).max(1);
    }
    v
}

/// Computes the 16-sub-tick discrete-time acceleration ramp step counts.
pub fn panasonic_ramp_steps(fps: u32, target_pps: u32, alternate: bool) -> [u32; 16] {
    let fps = fps.max(1);
    let f_ctrl = panasonic_control_hz(fps).max(fps);
    let n_sub = (f_ctrl / fps).max(1);
    let (v_start, dv_pps) = if alternate {
        (7_200u32, 8_000u32)
    } else {
        (12_960u32, 5_500u32)
    };
    let v_s = (v_start / fps).div_ceil(n_sub);
    let dv = (dv_pps / fps).div_ceil(n_sub);
    let v_t = target_pps / f_ctrl;
    core::array::from_fn(|k| v_t.min(v_s.saturating_add((k as u32) * dv)))
}

/// Effective `10 um * F_open` DoF in steps, scaling `c_scale` from `255` (inf) to `c_mfd` (MFD).
pub fn panasonic_dof_eff(zoom: PanasonicZoom, focus_frac: f64) -> u32 {
    let u = finite_f64(focus_frac, 0.0).clamp(0.0, 1.0);
    let c_scale =
        round_half_away_i32(255.0 + u * (f64::from(zoom.c_mfd()) - 255.0)).clamp(0, 255) as u32;
    (zoom.dof_steps_10um() << 8) / (c_scale + 1)
}

/// Computes the 3-band contrast noise floor `[b0, b1, b2]` (with `2x` band-0/1 penalty at `>= 240 Hz`).
pub fn panasonic_noise_floor(
    kind: VenusNoiseTableKind,
    gain_q8: i32,
    luma_y: f64,
    fps: u32,
) -> [f64; 3] {
    let tbl = match kind {
        VenusNoiseTableKind::Normal => &NOISE_TABLE_A,
        VenusNoiseTableKind::Intermediate => &NOISE_TABLE_B,
        VenusNoiseTableKind::Unbinned => &NOISE_TABLE_C,
    };
    let y =
        finite_f64(luma_y, 250.0).clamp(f64::from(tbl.luma_knots[0]), f64::from(tbl.luma_knots[4]));
    let mut g_luma = f64::from(tbl.luma_weights_q8[4]);
    for i in 0..4 {
        let k0 = f64::from(tbl.luma_knots[i]);
        let k1 = f64::from(tbl.luma_knots[i + 1]);
        if y <= k1 {
            let t = (y - k0) / (k1 - k0).max(1.0);
            g_luma = f64::from(tbl.luma_weights_q8[i])
                + t * (f64::from(tbl.luma_weights_q8[i + 1]) - f64::from(tbl.luma_weights_q8[i]));
            break;
        }
    }
    let k_min = tbl.base_knot_q8;
    let k_max = k_min + 256 * 7;
    let g = gain_q8.clamp(k_min, k_max) - k_min;
    let seg = ((g / 256) as usize).min(6);
    let frac = f64::from(g - (seg as i32) * 256) / 256.0;
    let mut out = [0.0f64; 3];
    for (b, slot) in out.iter_mut().enumerate() {
        let v0 = f64::from(tbl.bands[b][seg]);
        let v1 = f64::from(tbl.bands[b][seg + 1]);
        let mut n_base = v0 + frac * (v1 - v0);
        if fps >= 240 && b < 2 {
            n_base *= 2.0;
        }
        *slot = n_base * (g_luma / 256.0);
    }
    out
}

/// Output of [`panasonic_scan_speed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PanasonicScanPlan {
    pub zvel_cmd_mm_s: u32,
    pub pps_actual: u16,
    pub step_est: u32,
}

/// Computes quantized scan velocity and estimated stride per frame (including resonance notch).
pub fn panasonic_scan_speed(
    zoom: PanasonicZoom,
    coc_um: u32,
    fps: u32,
    integ_frames: u32,
) -> PanasonicScanPlan {
    let fps = fps.max(1);
    let integ = integ_frames.max(1);
    let fno = zoom.fno_open_x100();
    let num = (u64::from(coc_um) * u64::from(fno) * u64::from(fps)) / u64::from(integ);
    let zvel_raw = ((num + 50_000) / 100_000) as u32;
    let zvel_cmd = zvel_raw.clamp(1, zoom.max_zvel_mm_s());
    let pps_actual = panasonic_zvel_to_pps(zvel_cmd, zoom.zvel_table());
    let step_est =
        ((u64::from(zoom.dof_steps_10um()) * u64::from(zvel_cmd) * 10_000 * u64::from(integ))
            / (u64::from(fps) * u64::from(fno))) as u32;
    PanasonicScanPlan {
        zvel_cmd_mm_s: zvel_cmd,
        pps_actual,
        step_est: step_est.max(1),
    }
}

/// Mid-exposure alignment between adjacent VSYNC-stamped lens positions.
pub fn panasonic_mid_exposure_pos(
    p_prev: f64,
    p_cur: f64,
    p_next: f64,
    tau_ms: f64,
    period_ms: f64,
) -> f64 {
    let t = finite_f64(period_ms, 4.171).max(1e-3);
    let tau = finite_f64(tau_ms, 0.0).max(0.0);
    if tau >= t {
        let u = (tau - t).min(t);
        p_cur + (p_next - p_cur) * (u / t)
    } else {
        p_prev + (p_cur - p_prev) * (tau / t)
    }
}

/// Integer-exact (`i64`) non-uniform 3-point equiangular peak interpolation with optional
/// asymmetric flank-weight bias `(w_l, w_r)` (default `(255, 255)` is a no-op).
pub fn panasonic_equiangular_peak_i64(
    left: (i64, i64),
    center: (i64, i64),
    right: (i64, i64),
    weights: (u8, u8),
) -> i64 {
    let (x_l, y_l) = left;
    let (x_c, y_c) = center;
    let (x_r, y_r) = right;
    if x_l == x_c || x_r == x_c {
        return x_c;
    }
    let x_hat = if y_l == y_c {
        (x_l + x_c) / 2
    } else if y_r == y_c {
        (x_c + x_r) / 2
    } else {
        let s_l = (y_c - y_l).saturating_mul(x_r - x_c);
        let s_r = (y_r - y_c).saturating_mul(x_c - x_l);
        let delta = if s_l.saturating_abs() > s_r.saturating_abs() {
            (y_r - y_l).saturating_mul(x_c - x_l) / (y_c - y_l)
        } else {
            (y_l - y_r).saturating_mul(x_c - x_r) / (y_c - y_r)
        };
        (x_l + x_r + delta) / 2
    };
    let (w_l, w_r) = (i64::from(weights.0), i64::from(weights.1));
    if w_l < w_r && w_r > 0 {
        x_hat + (x_r - x_hat) * (w_r - w_l) / w_r
    } else if w_l > w_r && w_l > 0 {
        x_hat - (x_hat - x_l) * (w_l - w_r) / w_l
    } else {
        x_hat
    }
}

/// Sub-step `f64` non-uniform 3-point equiangular (isosceles-triangle) peak interpolation
/// with optional asymmetric flank-weight bias `(w_l, w_r)`.
pub fn panasonic_equiangular_peak_f64(
    left: (f64, f64),
    center: (f64, f64),
    right: (f64, f64),
    weights: (u8, u8),
) -> f64 {
    let (x_l, y_l) = left;
    let (x_c, y_c) = center;
    let (x_r, y_r) = right;
    if (x_l - x_c).abs() <= 1e-12 || (x_r - x_c).abs() <= 1e-12 {
        return x_c;
    }
    let x_hat = if (y_l - y_c).abs() <= 1e-12 {
        0.5 * (x_l + x_c)
    } else if (y_r - y_c).abs() <= 1e-12 {
        0.5 * (x_c + x_r)
    } else {
        let s_l = (y_c - y_l) * (x_r - x_c);
        let s_r = (y_r - y_c) * (x_c - x_l);
        let delta = if s_l.abs() > s_r.abs() {
            (y_r - y_l) * (x_c - x_l) / (y_c - y_l)
        } else {
            (y_l - y_r) * (x_c - x_r) / (y_c - y_r)
        };
        0.5 * (x_l + x_r + delta)
    };
    let (w_l, w_r) = (f64::from(weights.0), f64::from(weights.1));
    let out = if w_l < w_r && w_r > 0.0 {
        x_hat + (x_r - x_hat) * (w_r - w_l) / w_r
    } else if w_l > w_r && w_l > 0.0 {
        x_hat - (x_hat - x_l) * (w_l - w_r) / w_l
    } else {
        x_hat
    };
    let lo = x_l.min(x_c).min(x_r);
    let hi = x_l.max(x_c).max(x_r);
    finite_f64(out, x_c).clamp(lo, hi)
}

fn lerp_clamped_u32(x: u32, x0: u32, y0: u32, x1: u32, y1: u32) -> u32 {
    if x <= x0 {
        return y0;
    }
    if x >= x1 {
        return y1;
    }
    let dx = (x1 - x0).max(1);
    let t = x - x0;
    if y1 >= y0 {
        y0 + (y1 - y0) * t / dx
    } else {
        y0 - (y0 - y1) * t / dx
    }
}

/// Output of [`panasonic_wobble_amplitude`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PanasonicWobbleAmp {
    pub full_amp_steps: u32,
    pub half_amp_steps: u32,
    pub lens_cap_steps: u32,
    pub breath_cap_steps: u32,
}

/// Computes body + lens-clamped wobble amplitude (`0` at `100..240 Hz` and any unsupported rate).
pub fn panasonic_wobble_amplitude(
    zoom: PanasonicZoom,
    dof_eff: u32,
    fno_cur_x100: u32,
    fps_wob: u16,
    streak_frames: u32,
    rev_count: u32,
    aperture_scaled: bool,
) -> PanasonicWobbleAmp {
    let fno_open = zoom.fno_open_x100().max(1);
    let fno_cur = fno_cur_x100.max(fno_open);
    let amp_0 = if aperture_scaled {
        ((u64::from(dof_eff) * 256 * u64::from(fno_cur) / u64::from(fno_open)) >> 8) as u32
    } else {
        dof_eff
    };
    let d3 = (dof_eff * 800) / fno_open;
    let bdiv = zoom.breath_div();
    let breath_cap = ((((80 * d3) << 6) + (bdiv >> 1)) / bdiv) >> 1;
    let lens_cap = match fps_wob {
        12 | 15 => 108,
        24 | 25 | 30 => 72,
        50 | 60 => 36,
        _ => 0,
    };
    if lens_cap == 0 {
        return PanasonicWobbleAmp {
            full_amp_steps: 0,
            half_amp_steps: 0,
            lens_cap_steps: 0,
            breath_cap_steps: breath_cap,
        };
    }
    let amp_1 = amp_0.min(breath_cap);
    let age_60 = streak_frames.max(1) * 60 / u32::from(fps_wob.max(1));
    let grow_pct = lerp_clamped_u32(age_60, 10, 100, 30, 400);
    let taper_pct = if aperture_scaled {
        lerp_clamped_u32(rev_count, 0, 100, 4, 75)
    } else {
        lerp_clamped_u32(rev_count, 0, 50, 2, 38)
    };
    let body_cap = if fps_wob <= 30 { 216 } else { 108 };
    let amp_body = ((amp_1 * grow_pct / 100) * taper_pct / 100).min(body_cap);
    let half_amp = (amp_body / 2).min(lens_cap);
    let full_amp = amp_body.min(lens_cap * 2);
    PanasonicWobbleAmp {
        full_amp_steps: full_amp,
        half_amp_steps: half_amp,
        lens_cap_steps: lens_cap,
        breath_cap_steps: breath_cap,
    }
}

/// Direction vote from a consecutive wobble pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PanasonicWobbleVote {
    StopFar,
    StopNear,
    LowContrast,
    Flat,
    MoveFar,
    MoveNear,
}

#[derive(Debug, Clone, Copy)]
struct LeakyBucket {
    acc: i32,
    latched: bool,
}

impl LeakyBucket {
    const fn new() -> Self {
        Self {
            acc: 0,
            latched: false,
        }
    }

    fn update(&mut self, metric: i32, hi: i32, lo: i32, inc: i32, dec: i32, fps: u32) -> bool {
        let cap = ((1_024 * fps.max(1)) / 60).max(1) as i32;
        if metric > hi {
            self.acc = self.acc.saturating_add(inc);
        } else if metric < lo {
            self.acc = self.acc.saturating_sub(dec);
        }
        self.acc = self.acc.clamp(0, cap);
        if self.acc >= cap {
            self.latched = true;
        } else if self.acc == 0 {
            self.latched = false;
        }
        self.latched
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VenusPhase {
    Init,
    Scan,
    Hold,
    WobbleFirst,
    WobbleSecond,
    Failed,
}

#[derive(Debug, Clone, Copy)]
struct VenusSample {
    pulse: i32,
    vsync_prev: i32,
    fv: f32,
}

const MAX_VENUS_SAMPLES: usize = 32;

/// Clean-room Panasonic GM1 / GM5 + H-FS12032 stock AF controller.
#[derive(Debug, Clone, Copy)]
pub struct PanasonicVenusStockAf {
    body: PanasonicBody,
    zoom: PanasonicZoom,
    phase: VenusPhase,
    pose_init: bool,
    p_mot: i32,
    p_opt: i32,
    prev_vsync_opt: i32,
    scan_dir: i32,
    scan_pass: u8,
    skip_frames: u8,
    integ_frames: u8,
    recovery_coarse: bool,
    samples: [VenusSample; MAX_VENUS_SAMPLES],
    sample_len: u8,
    best_opt: i32,
    best_fv: f32,
    drops: u8,
    locked_opt: i32,
    locked_fv: f64,
    locked_luma: f64,
    fifo: [(i32, i64); 6],
    fifo_len: u8,
    last_vel_sps: i64,
    last_pred_delta: i32,
    last_afc_coc_um: u32,
    afc_start_ms: i64,
    gate1: LeakyBucket,
    gate2: LeakyBucket,
    ref_box: [i32; 4],
    wobble_center_opt: i32,
    wobble_first_opt: i32,
    wobble_first_fv: f64,
    wobble_streak: u16,
    wobble_revs: u16,
    wobble_last_dir: i8,
    wobble_same_votes: u8,
    wobble_alt_revs: u8,
    last_vote: Option<PanasonicWobbleVote>,
    area_peaks: [i32; 23],
    active_roi: StockRoi,
    selected_part: Option<StockSubjectPart>,
    face_debounce: u16,
    face_id: u16,
    has_face: bool,
    tracker_lost: bool,
    degraded_to_one_area: bool,
    user_center: [f32; 2],
    user_tapped: bool,
}

impl PanasonicVenusStockAf {
    pub(crate) fn new(body: PanasonicBody, zoom: PanasonicZoom, cfg: &StockAfConfig) -> Self {
        let cells = f32::from(cfg.panasonic_one_area_size.cells()) / 12.0;
        let roi = StockRoi::from_center_size(0.5, 0.5, cells, cells);
        Self {
            body,
            zoom,
            phase: VenusPhase::Init,
            pose_init: false,
            p_mot: 0,
            p_opt: 0,
            prev_vsync_opt: 0,
            scan_dir: 1,
            scan_pass: 0,
            skip_frames: 0,
            integ_frames: 1,
            recovery_coarse: false,
            samples: [VenusSample {
                pulse: 0,
                vsync_prev: 0,
                fv: 0.0,
            }; MAX_VENUS_SAMPLES],
            sample_len: 0,
            best_opt: 0,
            best_fv: -1.0,
            drops: 0,
            locked_opt: 0,
            locked_fv: 0.0,
            locked_luma: 0.0,
            fifo: [(0, 0); 6],
            fifo_len: 0,
            last_vel_sps: 0,
            last_pred_delta: 0,
            last_afc_coc_um: 24,
            afc_start_ms: 0,
            gate1: LeakyBucket::new(),
            gate2: LeakyBucket::new(),
            ref_box: [0; 4],
            wobble_center_opt: 0,
            wobble_first_opt: 0,
            wobble_first_fv: 0.0,
            wobble_streak: 0,
            wobble_revs: 0,
            wobble_last_dir: 0,
            wobble_same_votes: 0,
            wobble_alt_revs: 0,
            last_vote: None,
            area_peaks: [0; 23],
            active_roi: roi,
            selected_part: None,
            face_debounce: 0,
            face_id: 0,
            has_face: false,
            tracker_lost: false,
            degraded_to_one_area: false,
            user_center: [0.5, 0.5],
            user_tapped: false,
        }
    }

    /// Standalone constructor for direct unit testing of the GM1/GM5 predictor and helpers.
    pub fn standalone(body: PanasonicBody, zoom: PanasonicZoom, cfg: &StockAfConfig) -> Self {
        Self::new(body, zoom, cfg)
    }

    pub const fn descriptor(&self) -> &'static StockAfDescriptor {
        match (self.body, self.zoom) {
            (PanasonicBody::Gm1, PanasonicZoom::WideZ0) => &PANASONIC_GM1_WIDE_DESCRIPTOR,
            (PanasonicBody::Gm5, PanasonicZoom::WideZ0) => &PANASONIC_GM5_WIDE_DESCRIPTOR,
            (PanasonicBody::Gm1, PanasonicZoom::TeleZ31) => &PANASONIC_GM1_TELE_DESCRIPTOR,
            (PanasonicBody::Gm5, PanasonicZoom::TeleZ31) => &PANASONIC_GM5_TELE_DESCRIPTOR,
        }
    }

    #[inline]
    pub const fn last_velocity_sps(&self) -> i64 {
        self.last_vel_sps
    }

    #[inline]
    pub const fn last_prediction_delta_steps(&self) -> i32 {
        self.last_pred_delta
    }

    #[inline]
    pub const fn last_afc_coc_um(&self) -> u32 {
        self.last_afc_coc_um
    }

    #[inline]
    pub const fn last_wobble_vote(&self) -> Option<PanasonicWobbleVote> {
        self.last_vote
    }

    #[inline]
    pub const fn degraded_to_one_area(&self) -> bool {
        self.degraded_to_one_area
    }

    #[inline]
    pub const fn integ_frames(&self) -> u8 {
        self.integ_frames
    }

    /// Pushes a focus-position sample into the 6-sample AFC FIFO and returns
    /// `(velocity_sps, predicted_delta_steps, afc_stride_coc_um)`.
    pub fn push_afc_sample(
        &mut self,
        pos_steps: i32,
        raw_t_ms: i64,
        fast_mode: bool,
        recovery: bool,
    ) -> (i64, i32, u32) {
        let t_now = self.body.quantize_ms(raw_t_ms);
        let mut n = usize::from(self.fifo_len);
        if n > 0 && t_now.saturating_sub(self.fifo[n - 1].1) > 400 {
            n = 0;
        }
        if n == 6 {
            self.fifo.copy_within(1..6, 0);
            n = 5;
        }
        self.fifo[n] = (pos_steps, t_now);
        n += 1;
        self.fifo_len = n as u8;
        self.evaluate_afc_predictor(raw_t_ms, fast_mode, recovery)
    }

    /// Evaluates the GM1/GM5 AFC velocity predictor at `raw_t_ms` without pushing a sample.
    pub fn evaluate_afc_predictor(
        &mut self,
        raw_t_ms: i64,
        fast_mode: bool,
        recovery: bool,
    ) -> (i64, i32, u32) {
        let t_now = self.body.quantize_ms(raw_t_ms);
        let n = usize::from(self.fifo_len);
        let dof = i64::from(self.zoom.dof_steps_10um());
        let vel = match self.body {
            PanasonicBody::Gm1 => {
                if n < 3 {
                    0
                } else {
                    let mut sum = 0i64;
                    let mut cnt = 0i64;
                    for i in 2..n {
                        let dt = self.fifo[i].1 - self.fifo[i - 2].1;
                        if dt == 0 {
                            continue;
                        }
                        let dp = i64::from(self.fifo[i].0) - i64::from(self.fifo[i - 2].0);
                        sum = sum.saturating_add(dp.saturating_mul(1_000) / dt);
                        cnt += 1;
                    }
                    if cnt > 0 {
                        sum / cnt
                    } else {
                        0
                    }
                }
            }
            PanasonicBody::Gm5 => {
                let n_min = if fast_mode { 4 } else { 6 };
                if n < n_min {
                    0
                } else {
                    let v_clamp = 44 * dof;
                    let v_rej = 143 * dof;
                    let mut sum = 0i64;
                    let mut cnt = 0i64;
                    for i in 2..n {
                        if t_now.saturating_sub(self.fifo[i - 2].1) > 1_000 {
                            continue;
                        }
                        let dt = self.fifo[i].1 - self.fifo[i - 2].1;
                        if dt == 0 {
                            continue;
                        }
                        let dp = i64::from(self.fifo[i].0) - i64::from(self.fifo[i - 2].0);
                        let v_i = dp.saturating_mul(1_000) / dt;
                        let av = v_i.saturating_abs();
                        if av < v_clamp {
                            sum = sum.saturating_add(v_i);
                            cnt += 1;
                        } else if av < v_rej {
                            sum = sum.saturating_add(v_i.signum() * v_clamp);
                            cnt += 1;
                        }
                        // Else: outlier (>= 143 DOF/s), dropped.
                    }
                    if cnt > 0 {
                        sum / cnt
                    } else {
                        0
                    }
                }
            }
        };
        let delta = if n == 0
            || t_now.saturating_sub(self.fifo[n - 1].1) > 1_000
            || vel.saturating_abs() < 5 * dof
        {
            0
        } else {
            let lead = t_now.saturating_sub(self.fifo[n - 1].1).max(0) + PANASONIC_AFC_LEAD_MS;
            (vel.saturating_mul(lead) / 1_000)
                .clamp(i64::from(i32::MIN / 2), i64::from(i32::MAX / 2)) as i32
        };
        let coc_um = match self.body {
            PanasonicBody::Gm1 => {
                if recovery {
                    96
                } else {
                    24
                }
            }
            PanasonicBody::Gm5 => {
                if recovery || vel.saturating_abs() >= 12 * dof {
                    48
                } else {
                    24
                }
            }
        };
        self.last_vel_sps = vel;
        self.last_pred_delta = delta;
        self.last_afc_coc_um = coc_um;
        (vel, delta, coc_um)
    }

    fn sync_pose(&mut self, cmd: i32, dir: MotorDir, lash: i32) {
        if !self.pose_init {
            self.p_mot = cmd;
            self.p_opt = match dir {
                MotorDir::Near => cmd,
                MotorDir::Far => cmd.saturating_add(lash),
            };
            self.prev_vsync_opt = self.p_opt;
            self.pose_init = true;
            return;
        }
        self.prev_vsync_opt = self.p_opt;
        if cmd > self.p_mot {
            self.p_opt = self.p_opt.max(cmd);
        } else if cmd < self.p_mot {
            self.p_opt = self.p_opt.min(cmd.saturating_add(lash));
        }
        self.p_mot = cmd;
    }

    /// Stateful backlash compensator (`1`-step deadband, canonical `+1` Near, default `L = 6`).
    fn motor_target_for_opt(&self, target_opt: i32, lash: i32, bounds: &StockPlantBounds) -> i32 {
        let diff = target_opt.saturating_sub(self.p_opt);
        if diff.saturating_abs() <= 1 {
            return self.p_mot;
        }
        let comp = if target_opt > self.p_opt {
            self.p_opt - self.p_mot
        } else if (self.p_mot - self.p_opt).saturating_abs() < lash {
            (self.p_opt - lash) - self.p_mot
        } else {
            0
        };
        bounds.clamp_pos(self.p_mot.saturating_add(comp).saturating_add(diff))
    }

    fn select_afs_coc(&self, cfg: &StockAfConfig) -> u32 {
        let mut lvl: usize = 3;
        if cfg.area == StockAreaMode::Pinpoint {
            lvl = lvl.saturating_sub(1);
        } else {
            let ratio = (self.zoom.mfd_mm() << 8) / self.zoom.f_nom_mm();
            if ratio >= self.body.mfd_ratio_thresh_q8() {
                lvl = lvl.saturating_sub(1);
            }
            if cfg.mode == StockFocusMode::Movie && ratio >= 2_560 {
                lvl = lvl.saturating_sub(1);
            }
        }
        if cfg.mode == StockFocusMode::Movie {
            COC_MOV_UM[lvl]
        } else {
            COC_AFS_UM[lvl]
        }
    }

    fn quantize_box(roi: StockRoi) -> [i32; 4] {
        [
            round_half_away_i32(f64::from(roi.x0) * 640.0),
            round_half_away_i32(f64::from(roi.y0) * 480.0),
            round_half_away_i32(f64::from(roi.width()) * 640.0),
            round_half_away_i32(f64::from(roi.height()) * 480.0),
        ]
    }

    fn update_roi(&mut self, obs: &StockFrameObs<'_>, cfg: &StockAfConfig, fps: u32) {
        if let Some([tx, ty]) = obs.tap_xy {
            self.user_center = [tx.clamp(0.0, 1.0), ty.clamp(0.0, 1.0)];
            self.user_tapped = true;
            self.tracker_lost = false;
            self.degraded_to_one_area = false;
        } else if !self.user_tapped {
            self.user_center = [
                finite_f64(obs.roi_norm[0], 0.5) as f32,
                finite_f64(obs.roi_norm[1], 0.5) as f32,
            ];
        }
        let one_sz = f32::from(cfg.panasonic_one_area_size.cells()) / 12.0;
        let one_area =
            StockRoi::from_center_size(self.user_center[0], self.user_center[1], one_sz, one_sz);

        if cfg.area == StockAreaMode::Tracking {
            if cfg.panasonic_monochrome {
                self.degraded_to_one_area = true;
                self.tracker_lost = true;
                self.selected_part = None;
                self.active_roi = one_area;
                return;
            }
            if let Some((roi, sim)) = obs.patch_track {
                if roi.is_valid() && finite_f32(sim, 0.0) >= 0.55 {
                    self.active_roi = roi.clamp_unit();
                    self.tracker_lost = false;
                    self.degraded_to_one_area = false;
                    self.selected_part = None;
                    return;
                }
                self.tracker_lost = true;
                self.degraded_to_one_area = true;
                self.selected_part = None;
                self.active_roi = one_area;
                return;
            }
        }

        // Face (GM1) vs Face/Eye (GM5), up to 15 faces, no animal/vehicle/body DNN.
        let mut faces_seen = 0usize;
        let mut primary_face: Option<&StockDetection> = None;
        for d in obs.detections {
            if !d.is_human || !d.roi.is_valid() || !d.score.is_finite() || d.score < 0.35 {
                continue;
            }
            if d.part == StockSubjectPart::Face {
                if faces_seen >= 15 {
                    break;
                }
                faces_seen += 1;
                if primary_face.is_none_or(|b| d.score > b.score) {
                    primary_face = Some(d);
                }
            }
        }
        if let Some(face) = primary_face {
            self.has_face = true;
            self.face_id = face.candidate_id;
            self.face_debounce = 0;
            if self.body.has_eye_af() {
                let mut best_eye: Option<(&StockDetection, f32)> = None;
                for d in obs.detections {
                    if d.is_human
                        && d.candidate_id == face.candidate_id
                        && d.part.is_eye()
                        && d.roi.is_valid()
                        && d.score.is_finite()
                        && d.score >= 0.30
                    {
                        // Prefer nearer/larger eye (pre-weighted by area + score).
                        let w = d.score + d.roi.area() * 10.0;
                        if best_eye.is_none_or(|(_, bw)| w > bw) {
                            best_eye = Some((d, w));
                        }
                    }
                }
                if let Some((eye, _)) = best_eye {
                    self.active_roi = eye.roi.clamp_unit();
                    self.selected_part = Some(eye.part);
                    return;
                }
            }
            self.active_roi = face.roi.clamp_unit();
            self.selected_part = Some(StockSubjectPart::Face);
            return;
        }
        if self.has_face {
            let limit = ((6 * fps.max(1)) / 60).max(1) as u16;
            self.face_debounce = self.face_debounce.saturating_add(1);
            if self.face_debounce <= limit {
                return;
            }
            self.has_face = false;
        }
        self.selected_part = None;

        match cfg.area {
            StockAreaMode::Pinpoint => {
                // Interior-only 3x-10x crop (clamped away from frame edge).
                self.active_roi = StockRoi::from_center_size(
                    self.user_center[0],
                    self.user_center[1],
                    0.04,
                    0.04,
                )
                .clamp_inside_centered(0.80, 0.80);
            }
            StockAreaMode::AutoArea | StockAreaMode::WideTracking => {
                let mut best_i = 0usize;
                if let Some(fvs) = obs.area_fv_23 {
                    let mut best_s = -1.0f64;
                    for (i, &fv) in fvs.iter().enumerate() {
                        let v = finite_f64(fv, 0.0).max(0.0);
                        let bias = 1.0 + f64::from(PANASONIC_AREA_23_WEIGHTS[i]) / 256.0;
                        let s = v * bias;
                        if s > best_s {
                            best_s = s;
                            best_i = i;
                        }
                    }
                }
                let (r, c) = PANASONIC_AREA_23_ORIGINS[best_i];
                self.active_roi = StockRoi::new(
                    f32::from(c) / 12.0,
                    f32::from(r) / 12.0,
                    f32::from(c + 2) / 12.0,
                    f32::from(r + 2) / 12.0,
                );
            }
            StockAreaMode::AutoAreaCenter | StockAreaMode::Zone => {
                // 5-Area cross spans #0..#4 (centered 6x6 cells).
                self.active_roi = StockRoi::from_center_size(0.5, 0.5, 0.5, 0.5);
            }
            StockAreaMode::SinglePoint | StockAreaMode::Tracking => {
                self.active_roi = one_area;
            }
        }
    }

    fn push_sample(&mut self, s: VenusSample) {
        let len = usize::from(self.sample_len);
        if len < MAX_VENUS_SAMPLES {
            self.samples[len] = s;
            self.sample_len += 1;
        } else {
            self.samples.copy_within(1..MAX_VENUS_SAMPLES, 0);
            self.samples[MAX_VENUS_SAMPLES - 1] = s;
        }
    }

    fn fit_peak(&self, obs: &StockFrameObs<'_>, period_ms: f64) -> i32 {
        let len = usize::from(self.sample_len);
        if len < 3 {
            return self.best_opt;
        }
        let mut bi = 0usize;
        for i in 1..len {
            if self.samples[i].fv > self.samples[bi].fv {
                bi = i;
            }
        }
        if bi == 0 || bi + 1 >= len {
            return self.samples[bi].pulse;
        }
        let align = |idx: usize| -> f64 {
            let cur = f64::from(self.samples[idx].pulse);
            let Some(tau) = obs.exposure_mid_delay_ms else {
                return cur;
            };
            let prev = f64::from(self.samples[idx].vsync_prev);
            let next = if idx + 1 < len {
                f64::from(self.samples[idx + 1].pulse)
            } else {
                cur
            };
            panasonic_mid_exposure_pos(prev, cur, next, tau, period_ms)
        };
        let mut l = (align(bi - 1), f64::from(self.samples[bi - 1].fv));
        let c = (align(bi), f64::from(self.samples[bi].fv));
        let mut r = (align(bi + 1), f64::from(self.samples[bi + 1].fv));
        if l.0 > r.0 {
            core::mem::swap(&mut l, &mut r);
        }
        round_half_away_i32(panasonic_equiangular_peak_f64(l, c, r, (255, 255)))
    }

    fn nearest_fno_x100(f_num: f64) -> u32 {
        let target = round_half_away_i32(f_num * 100.0).clamp(100, 2_200) as u16;
        let mut best = PANASONIC_FNO_X100[0];
        for &v in &PANASONIC_FNO_X100 {
            if v.abs_diff(target) < best.abs_diff(target) {
                best = v;
            }
        }
        u32::from(best)
    }

    fn move_ms(dp: u32, pps: u16) -> f64 {
        if dp == 0 {
            0.0
        } else {
            4.0 + (f64::from(dp) / f64::from(pps.max(1))) * 1_000.0
        }
    }

    pub(crate) fn step(
        &mut self,
        obs: &StockFrameObs<'_>,
        cfg: &StockAfConfig,
        bounds: &StockPlantBounds,
        max_legal_pps: u16,
    ) -> StockStepOutput {
        let lash = round_half_away_i32(bounds.backlash_steps)
            .clamp(0, 16)
            .max(0);
        let cur_m = bounds.clamp_pos(obs.commanded_pulse);
        self.sync_pose(cur_m, obs.motor_dir, lash);
        let cur_opt = self.p_opt;
        let dt_ms = obs.safe_dt_ms(4.171);
        let now_ms = round_half_away_i32(finite_f64(obs.timestamp_ms, 0.0)) as i64;
        let ev = finite_f64(obs.ev, 8.0);
        let ap = bounds.clamp_f(obs.aperture_f);
        let av_q8 = round_half_away_i32(2.0 * libm::log2(ap.max(0.5)) * 256.0);
        let bv_q8 = round_half_away_i32((ev - 5.0) * 256.0);
        let low_light = cfg.mode != StockFocusMode::Movie && (bv_q8 - av_q8 <= 0) && ev <= 2.0;
        let integ = if low_light {
            if ev <= -3.0 {
                8
            } else if ev <= -1.0 {
                4
            } else {
                2
            }
        } else {
            1
        };
        self.integ_frames = integ;

        let scan_fps: u32 = if low_light || cfg.mode == StockFocusMode::Movie {
            60
        } else {
            240
        };
        let obs_fps =
            round_half_away_i32(obs.effective_hz(f64::from(scan_fps))).clamp(1, 240) as u32;
        self.update_roi(obs, cfg, obs_fps);
        let slew_pps = panasonic_clamp_pps_outside_notch(28_800, max_legal_pps);

        if matches!(
            cfg.mode,
            StockFocusMode::Snap | StockFocusMode::FullPressSnap
        ) {
            let tgt_opt = bounds.distance_to_pulse(cfg.snap_distance.meters(), bounds.um_per_pulse);
            let tgt_m = self.motor_target_for_opt(tgt_opt, lash, bounds);
            return self.out(
                AfCommand::MoveAndFinish {
                    via_pulse: None,
                    target_pulse: tgt_m,
                    max_pps: slew_pps,
                    status: AfStatus::Locked,
                },
                Some(AfStatus::Locked),
                60.0,
                low_light,
                0,
                Self::move_ms(tgt_m.abs_diff(cur_m), slew_pps),
            );
        }

        // 3-band contrast & noise-floor model (zero PDAF, zero DFD).
        let tbl_kind = if cfg.area == StockAreaMode::Pinpoint {
            VenusNoiseTableKind::Unbinned
        } else if cfg.mode == StockFocusMode::Movie {
            VenusNoiseTableKind::Intermediate
        } else {
            VenusNoiseTableKind::Normal
        };
        let gain_stops = libm::log2((f64::from(obs.iso.max(200)) / 200.0).max(1.0));
        let gain_q8 = round_half_away_i32(gain_stops * 256.0) - 320;
        let y_dn = luma_to_dn(obs.cdaf.luma);
        let nf3 = panasonic_noise_floor(tbl_kind, gain_q8, y_dn, scan_fps);
        let fv_hi = finite_f64(obs.cdaf.fv_hi, 0.0).max(0.0);
        let fv_lo = finite_f64(obs.cdaf.fv_lo, 0.0).max(0.0);
        let fv_mid = finite_f64(obs.fv_mid.unwrap_or(0.5 * (fv_hi + fv_lo)), 0.0).max(0.0);
        let s0 = cdaf_snr(fv_hi, obs.cdaf.noise_floor_est, y_dn) / (nf3[0] / 170.0).max(0.25);
        let s1 = cdaf_snr(fv_mid, obs.cdaf.noise_floor_est, y_dn) / (nf3[1] / 140.0).max(0.25);
        let s2 = cdaf_snr(fv_lo, obs.cdaf.noise_floor_est, y_dn) / (nf3[2] / 50.0).max(0.25);
        let fv = 0.50 * s0 + 0.30 * s1 + 0.20 * s2;
        let noise_thr = 0.8;

        let is_afc = matches!(cfg.mode, StockFocusMode::AfC | StockFocusMode::Movie);
        let is_aff = cfg.mode == StockFocusMode::AfF;
        let is_cont = is_afc || is_aff;
        let opt_frac = f64::from((cur_opt - bounds.inf_pulse).max(0))
            / f64::from(self.zoom.optical_stroke_steps().max(1));
        let dof_eff = panasonic_dof_eff(self.zoom, opt_frac);
        let fno_cur_x100 = Self::nearest_fno_x100(ap);

        match self.phase {
            VenusPhase::Init => {
                self.sample_len = 0;
                self.best_opt = cur_opt;
                self.best_fv = -1.0;
                self.drops = 0;
                self.scan_pass = 0;
                self.skip_frames = 2u8.saturating_add(integ.saturating_sub(1));
                self.afc_start_ms = now_ms;
                self.scan_dir = if cur_opt <= (bounds.pos_min + bounds.pos_max) / 2 {
                    1
                } else {
                    -1
                };
                self.phase = VenusPhase::Scan;
                self.out(
                    AfCommand::Capture { frames: 1 },
                    None,
                    scan_fps as f32,
                    low_light,
                    0,
                    0.0,
                )
            }
            VenusPhase::Scan => {
                if self.skip_frames > 0 {
                    self.skip_frames -= 1;
                    return self.out(
                        AfCommand::Capture { frames: 1 },
                        None,
                        scan_fps as f32,
                        low_light,
                        0,
                        0.0,
                    );
                }
                if is_afc && now_ms.saturating_sub(self.afc_start_ms) > PANASONIC_AFC_TIMEOUT_MS {
                    self.recovery_coarse = true;
                    self.afc_start_ms = now_ms;
                }
                let fv_f32 = fv as f32;
                self.push_sample(VenusSample {
                    pulse: cur_opt,
                    vsync_prev: self.prev_vsync_opt,
                    fv: fv_f32,
                });
                if let Some(fvs) = obs.area_fv_23 {
                    for (i, &afv) in fvs.iter().enumerate() {
                        if finite_f64(afv, 0.0) > f64::from(self.best_fv.max(0.0)) {
                            self.area_peaks[i] = cur_opt;
                        }
                    }
                }
                if fv_f32 > self.best_fv {
                    self.best_fv = fv_f32;
                    self.best_opt = cur_opt;
                    self.drops = 0;
                } else if f64::from(self.best_fv) > noise_thr
                    && (f64::from(self.best_fv) - fv)
                        > noise_thr.max(0.12 * f64::from(self.best_fv))
                {
                    self.drops = self.drops.saturating_add(1);
                }

                let coc_um = if is_afc {
                    self.evaluate_afc_predictor(
                        now_ms,
                        cfg.panasonic_fast_afc,
                        self.recovery_coarse,
                    )
                    .2
                } else {
                    self.select_afs_coc(cfg)
                };
                let plan = panasonic_scan_speed(self.zoom, coc_um, scan_fps, u32::from(integ));
                let pps = panasonic_clamp_pps_outside_notch(plan.pps_actual, max_legal_pps);
                let stride = (u32::from(pps) / scan_fps).max(1) as i32;

                if self.drops >= 2 && f64::from(self.best_fv) > noise_thr && self.sample_len >= 3 {
                    // If the scan immediately fell away from sample 0 (unbracketed peak, wrong
                    // initial direction) and there is room behind it, reverse on pass 0 so the
                    // 3-point equiangular fit receives a genuinely bracketed `(x_L, x_C, x_R)`.
                    let s0 = self.samples[0];
                    let behind = s0.pulse.saturating_sub(self.scan_dir * stride);
                    let unbracketed_start =
                        self.best_opt == s0.pulse && self.best_fv <= s0.fv && self.scan_pass < 1;
                    if unbracketed_start && behind >= bounds.pos_min && behind <= bounds.pos_max {
                        self.scan_pass += 1;
                        self.scan_dir = -self.scan_dir;
                        self.drops = 0;
                        self.sample_len = 0;
                        self.best_fv = -1.0;
                        let tgt_opt =
                            bounds.clamp_pos(cur_opt.saturating_add(self.scan_dir * stride));
                        let tgt_m = self.motor_target_for_opt(tgt_opt, lash, bounds);
                        return self.out(
                            AfCommand::MoveTo {
                                target_pulse: tgt_m,
                                max_pps: pps,
                                flyby: true,
                            },
                            None,
                            scan_fps as f32,
                            low_light,
                            0,
                            Self::move_ms(tgt_m.abs_diff(cur_m), pps),
                        );
                    }
                    let peak_opt = self.fit_peak(obs, dt_ms);
                    let pred = if is_afc {
                        self.push_afc_sample(
                            peak_opt,
                            now_ms,
                            cfg.panasonic_fast_afc,
                            self.recovery_coarse,
                        )
                        .1
                    } else {
                        0
                    };
                    let tgt_opt = bounds.clamp_pos(peak_opt.saturating_add(pred));
                    let tgt_m = self.motor_target_for_opt(tgt_opt, lash, bounds);
                    self.locked_opt = tgt_opt;
                    self.locked_fv = f64::from(self.best_fv);
                    self.locked_luma = y_dn;
                    self.ref_box = Self::quantize_box(self.active_roi);
                    self.gate1 = LeakyBucket::new();
                    self.gate2 = LeakyBucket::new();
                    self.recovery_coarse = false;
                    self.wobble_center_opt = tgt_opt;
                    self.wobble_streak = 0;
                    self.wobble_revs = 0;
                    self.wobble_same_votes = 0;
                    self.wobble_alt_revs = 0;
                    self.phase = VenusPhase::Hold;
                    let cmd = if is_cont {
                        AfCommand::MoveTo {
                            target_pulse: tgt_m,
                            max_pps: slew_pps,
                            flyby: false,
                        }
                    } else {
                        AfCommand::MoveAndFinish {
                            via_pulse: None,
                            target_pulse: tgt_m,
                            max_pps: slew_pps,
                            status: AfStatus::Locked,
                        }
                    };
                    return self.out(
                        cmd,
                        Some(AfStatus::Locked),
                        if is_cont { 60.0 } else { scan_fps as f32 },
                        low_light,
                        0,
                        Self::move_ms(tgt_m.abs_diff(cur_m), slew_pps),
                    );
                }

                let next_opt = cur_opt.saturating_add(self.scan_dir * stride);
                let next_m = self.motor_target_for_opt(bounds.clamp_pos(next_opt), lash, bounds);
                // Treat a backlash-clamped no-op motor target at `pos_min` as hitting the rail.
                if next_opt > bounds.pos_max || next_opt < bounds.pos_min || next_m == cur_m {
                    if self.scan_pass < 1 {
                        self.scan_pass += 1;
                        self.scan_dir = -self.scan_dir;
                        self.drops = 0;
                        self.sample_len = 0;
                        self.best_fv = -1.0;
                        let tgt_opt =
                            bounds.clamp_pos(cur_opt.saturating_add(self.scan_dir * stride));
                        let tgt_m = self.motor_target_for_opt(tgt_opt, lash, bounds);
                        return self.out(
                            AfCommand::MoveTo {
                                target_pulse: tgt_m,
                                max_pps: pps,
                                flyby: true,
                            },
                            None,
                            scan_fps as f32,
                            low_light,
                            0,
                            Self::move_ms(tgt_m.abs_diff(cur_m), pps),
                        );
                    }
                    self.phase = VenusPhase::Failed;
                    return self.out(
                        if is_cont {
                            AfCommand::Capture { frames: 1 }
                        } else {
                            AfCommand::Finish(AfStatus::Failed)
                        },
                        Some(AfStatus::Failed),
                        60.0,
                        low_light,
                        0,
                        0.0,
                    );
                }
                let tgt_m = self.motor_target_for_opt(next_opt, lash, bounds);
                self.out(
                    AfCommand::MoveTo {
                        target_pulse: tgt_m,
                        max_pps: pps,
                        flyby: true,
                    },
                    None,
                    scan_fps as f32,
                    low_light,
                    0,
                    Self::move_ms(tgt_m.abs_diff(cur_m), pps),
                )
            }
            VenusPhase::Hold => {
                if !is_cont {
                    return self.out(
                        AfCommand::Finish(AfStatus::Locked),
                        Some(AfStatus::Locked),
                        60.0,
                        low_light,
                        0,
                        0.0,
                    );
                }
                let m1 = if self.locked_fv > 1e-6 {
                    round_half_away_i32(((self.locked_fv - fv).max(0.0) / self.locked_fv) * 255.0)
                        .clamp(0, 255)
                } else {
                    0
                };
                let m2 = round_half_away_i32(
                    ((y_dn - self.locked_luma).abs() / self.locked_luma.max(32.0)) * 255.0,
                )
                .clamp(0, 255);
                let (g1_inc, g1_dec) = if is_aff { (256, 256) } else { (1_024, 256) };
                let (g2_hi, g2_lo, g2_inc, g2_dec) = if cfg.mode == StockFocusMode::Movie {
                    (7, 3, 32, 32)
                } else {
                    (7, 3, 1_024, 1_024)
                };
                let fire1 = self.gate1.update(m1, 96, 32, g1_inc, g1_dec, obs_fps);
                let fire2 = self.gate2.update(m2, g2_hi, g2_lo, g2_inc, g2_dec, obs_fps);
                let qb = Self::quantize_box(self.active_roi);
                let fire_box = qb[2] != self.ref_box[2]
                    || qb[3] != self.ref_box[3]
                    || (qb[0] - self.ref_box[0]).abs() + (qb[1] - self.ref_box[1]).abs()
                        >= self.ref_box[3].clamp(24, 60);
                if fire1 || fire2 || fire_box {
                    if is_aff {
                        self.phase = VenusPhase::Init;
                        return self.out(
                            AfCommand::Capture { frames: 1 },
                            None,
                            scan_fps as f32,
                            low_light,
                            0,
                            0.0,
                        );
                    }
                    let wob = panasonic_wobble_amplitude(
                        self.zoom,
                        dof_eff,
                        fno_cur_x100,
                        cfg.panasonic_wobble_hz,
                        u32::from(self.wobble_streak),
                        u32::from(self.wobble_revs),
                        cfg.mode != StockFocusMode::Movie,
                    );
                    if wob.half_amp_steps == 0 {
                        // Lens forbids wobble at >= 100 Hz; escalate straight to scan (0 wobble).
                        self.phase = VenusPhase::Init;
                        return self.out(
                            AfCommand::Capture { frames: 1 },
                            None,
                            scan_fps as f32,
                            low_light,
                            0,
                            0.0,
                        );
                    }
                    let half = wob.half_amp_steps as i32;
                    self.wobble_center_opt = cur_opt;
                    let tgt_opt = bounds.clamp_pos(cur_opt.saturating_add(half));
                    let tgt_m = self.motor_target_for_opt(tgt_opt, lash, bounds);
                    let wob_pps =
                        panasonic_clamp_pps_outside_notch(PANASONIC_SELF_START_PPS, max_legal_pps);
                    self.phase = VenusPhase::WobbleFirst;
                    return self.out(
                        AfCommand::MoveTo {
                            target_pulse: tgt_m,
                            max_pps: wob_pps,
                            flyby: false,
                        },
                        None,
                        f32::from(cfg.panasonic_wobble_hz),
                        low_light,
                        half,
                        Self::move_ms(tgt_m.abs_diff(cur_m), wob_pps),
                    );
                }
                self.out(
                    AfCommand::Capture { frames: 1 },
                    Some(AfStatus::Locked),
                    60.0,
                    low_light,
                    0,
                    0.0,
                )
            }
            VenusPhase::WobbleFirst => {
                self.wobble_first_opt = cur_opt;
                self.wobble_first_fv = fv;
                self.wobble_streak = self.wobble_streak.saturating_add(1);
                let wob = panasonic_wobble_amplitude(
                    self.zoom,
                    dof_eff,
                    fno_cur_x100,
                    cfg.panasonic_wobble_hz,
                    u32::from(self.wobble_streak),
                    u32::from(self.wobble_revs),
                    cfg.mode != StockFocusMode::Movie,
                );
                let half = wob.half_amp_steps as i32;
                if half == 0 {
                    self.phase = VenusPhase::Init;
                    return self.out(
                        AfCommand::Capture { frames: 1 },
                        None,
                        scan_fps as f32,
                        low_light,
                        0,
                        0.0,
                    );
                }
                let tgt_opt = bounds.clamp_pos(self.wobble_center_opt.saturating_sub(half));
                let tgt_m = self.motor_target_for_opt(tgt_opt, lash, bounds);
                let wob_pps =
                    panasonic_clamp_pps_outside_notch(PANASONIC_SELF_START_PPS, max_legal_pps);
                self.phase = VenusPhase::WobbleSecond;
                self.out(
                    AfCommand::MoveTo {
                        target_pulse: tgt_m,
                        max_pps: wob_pps,
                        flyby: false,
                    },
                    None,
                    f32::from(cfg.panasonic_wobble_hz),
                    low_light,
                    half,
                    Self::move_ms(tgt_m.abs_diff(cur_m), wob_pps),
                )
            }
            VenusPhase::WobbleSecond => {
                self.wobble_streak = self.wobble_streak.saturating_add(1);
                let (fv_far, fv_near) = if self.wobble_first_opt <= cur_opt {
                    (self.wobble_first_fv, fv)
                } else {
                    (fv, self.wobble_first_fv)
                };
                let thr_delta = 0.05 * fv_far.max(fv_near).max(noise_thr);
                let vote = if cur_opt <= bounds.pos_min {
                    PanasonicWobbleVote::StopFar
                } else if self.wobble_first_opt >= bounds.pos_max {
                    PanasonicWobbleVote::StopNear
                } else if fv_far.max(fv_near) < noise_thr {
                    PanasonicWobbleVote::LowContrast
                } else if (fv_far - fv_near).abs() < thr_delta {
                    PanasonicWobbleVote::Flat
                } else if fv_far > fv_near {
                    PanasonicWobbleVote::MoveFar
                } else {
                    PanasonicWobbleVote::MoveNear
                };
                self.last_vote = Some(vote);
                let dir_sign: i8 = match vote {
                    PanasonicWobbleVote::MoveNear => 1,
                    PanasonicWobbleVote::MoveFar => -1,
                    _ => 0,
                };
                if dir_sign != 0 {
                    if dir_sign == self.wobble_last_dir {
                        self.wobble_same_votes = self.wobble_same_votes.saturating_add(1);
                        self.wobble_alt_revs = 0;
                    } else {
                        if self.wobble_last_dir != 0 {
                            self.wobble_revs = self.wobble_revs.saturating_add(1);
                            self.wobble_alt_revs = self.wobble_alt_revs.saturating_add(1);
                        }
                        self.wobble_same_votes = 1;
                    }
                    self.wobble_last_dir = dir_sign;
                }
                if self.wobble_same_votes >= 3 {
                    self.scan_dir = i32::from(dir_sign);
                    self.sample_len = 0;
                    self.best_fv = -1.0;
                    self.drops = 0;
                    self.scan_pass = 0;
                    self.afc_start_ms = now_ms;
                    self.phase = VenusPhase::Scan;
                    return self.out(
                        AfCommand::Capture { frames: 1 },
                        None,
                        scan_fps as f32,
                        low_light,
                        0,
                        0.0,
                    );
                }
                let wob_peak_fv = fv_far.max(fv_near);
                let deep_drop = self.locked_fv > noise_thr && wob_peak_fv < 0.70 * self.locked_fv;
                let stalled_wobble = self.wobble_streak >= 16
                    || matches!(
                        vote,
                        PanasonicWobbleVote::StopFar
                            | PanasonicWobbleVote::StopNear
                            | PanasonicWobbleVote::LowContrast
                    ) && self.wobble_streak >= 6;
                if (vote == PanasonicWobbleVote::Flat && deep_drop) || stalled_wobble {
                    // Flat defocused tail or prolonged inconclusive wobble: escalate back to a
                    // directional contrast scan instead of latching a false lock or looping.
                    self.recovery_coarse = self.wobble_streak >= 16;
                    self.wobble_streak = 0;
                    self.wobble_same_votes = 0;
                    self.wobble_alt_revs = 0;
                    self.phase = VenusPhase::Init;
                    return self.out(
                        AfCommand::Capture { frames: 1 },
                        None,
                        scan_fps as f32,
                        low_light,
                        0,
                        0.0,
                    );
                }
                if self.wobble_alt_revs >= 3 || vote == PanasonicWobbleVote::Flat {
                    let tgt_m = self.motor_target_for_opt(self.wobble_center_opt, lash, bounds);
                    self.locked_opt = self.wobble_center_opt;
                    self.locked_fv = wob_peak_fv;
                    self.locked_luma = y_dn;
                    self.ref_box = Self::quantize_box(self.active_roi);
                    self.wobble_streak = 0;
                    self.wobble_same_votes = 0;
                    self.wobble_alt_revs = 0;
                    self.gate1 = LeakyBucket::new();
                    self.gate2 = LeakyBucket::new();
                    self.phase = VenusPhase::Hold;
                    return self.out(
                        AfCommand::MoveTo {
                            target_pulse: tgt_m,
                            max_pps: slew_pps,
                            flyby: false,
                        },
                        Some(AfStatus::Locked),
                        60.0,
                        low_light,
                        0,
                        Self::move_ms(tgt_m.abs_diff(cur_m), slew_pps),
                    );
                }
                let wob = panasonic_wobble_amplitude(
                    self.zoom,
                    dof_eff,
                    fno_cur_x100,
                    cfg.panasonic_wobble_hz,
                    u32::from(self.wobble_streak),
                    u32::from(self.wobble_revs),
                    cfg.mode != StockFocusMode::Movie,
                );
                let half = wob.half_amp_steps as i32;
                self.wobble_center_opt =
                    bounds.clamp_pos(self.wobble_center_opt + i32::from(dir_sign) * half);
                let _ = self.push_afc_sample(
                    self.wobble_center_opt,
                    now_ms,
                    cfg.panasonic_fast_afc,
                    false,
                );
                let tgt_opt = bounds.clamp_pos(self.wobble_center_opt.saturating_add(half));
                let tgt_m = self.motor_target_for_opt(tgt_opt, lash, bounds);
                let wob_pps =
                    panasonic_clamp_pps_outside_notch(PANASONIC_SELF_START_PPS, max_legal_pps);
                self.phase = VenusPhase::WobbleFirst;
                self.out(
                    AfCommand::MoveTo {
                        target_pulse: tgt_m,
                        max_pps: wob_pps,
                        flyby: false,
                    },
                    None,
                    f32::from(cfg.panasonic_wobble_hz.max(1)),
                    low_light,
                    half,
                    Self::move_ms(tgt_m.abs_diff(cur_m), wob_pps),
                )
            }
            VenusPhase::Failed => {
                if is_cont {
                    self.recovery_coarse = true;
                    self.phase = VenusPhase::Init;
                    self.out(
                        AfCommand::Capture { frames: 1 },
                        None,
                        60.0,
                        low_light,
                        0,
                        0.0,
                    )
                } else {
                    self.out(
                        AfCommand::Finish(AfStatus::Failed),
                        Some(AfStatus::Failed),
                        60.0,
                        low_light,
                        0,
                        0.0,
                    )
                }
            }
        }
    }

    fn out(
        &self,
        command: AfCommand,
        status: Option<AfStatus>,
        hz: f32,
        low_light_flag: bool,
        wobble_half_amp_steps: i32,
        estimated_move_ms: f64,
    ) -> StockStepOutput {
        StockStepOutput {
            command,
            status,
            active_roi: self.active_roi,
            has_active_roi: !self.tracker_lost || self.degraded_to_one_area,
            tracker_lost: self.tracker_lost,
            selected_part: self.selected_part,
            requested_readout_hz: hz,
            pdaf_active: false,
            low_light_flag,
            release_allowed: status == Some(AfStatus::Locked),
            wobble_half_amp_steps,
            commanded_pps: 0,
            estimated_move_ms,
            scan_pass: self.scan_pass,
            waiting_target_switch: false,
            axial_shift_um: 0.0,
            obstacle_mask_applied: false,
        }
    }
}
