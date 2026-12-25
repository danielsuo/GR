//! Clean-room `#![no_std]` Ricoh GR IV (`KB636`, firmware `v1.21`, Sony IMX571 25.7 MP BSI,
//! `f = 18.3 mm` `f/2.8..f/16`) multi-rate sensor readout table, Q13 retail EV mode ladder,
//! IMX571 PDAF photon-budget model, and extensible `AfFrameObs -> Gr4AfCommand` controller seam.
//!
//! Zero dependency on `sim/*`: controllers observe strictly noisy pixel/phase/contrast/gyro/AE
//! telemetry and open-loop motor state — never hidden true focal plane, unit tolerances, scene
//! depth, or dataset split.

#[cfg(not(feature = "std"))]
use crate::math::FloatExt;
#[cfg(feature = "alloc")]
use crate::types::AfObservation;
use crate::types::{AfStatus, ControllerContext, SubjectHint};
use gr_fw::{CameraModel, CameraSpec};
use serde::{Deserialize, Serialize};

// =============================================================================
// Byte-verified Ricoh GR IV v1.21 (KB636) actuator, stroke & photon constants
// =============================================================================

/// Soft minimum focus stepper pulse (`LensFocusControl` KB636 col 2).
pub const GR4_SOFT_MIN_PULSE: i32 = -160;
/// Soft maximum focus stepper pulse (`LensFocusControl` KB636 col 2).
pub const GR4_SOFT_MAX_PULSE: i32 = 400;
/// Usable soft stroke in pulses (`[-160, +400]` = `560p`).
pub const GR4_USABLE_STROKE_PULSES: u32 = (GR4_SOFT_MAX_PULSE - GR4_SOFT_MIN_PULSE) as u32;
/// Nominal infinity optical pulse inside `[-160, +400]`, leaving `30p` past-infinity margin for
/// directional backlash + fine CAF bracket and `530p` (`3,879.6 µm`, `0.1046 m`) near travel.
pub const GR4_INF_PULSE: i32 = -130;
/// Consistent thin-lens image-plane pitch (`f = 18.3 mm`, `0.10 m -> ∞ = 4,099.0 µm / 560p`).
pub const GR4_UM_PER_PULSE: f64 = 7.320;
/// Peak ZAF focus slew stepping rate (`LensFocusControl` KB636 col 2, pulses/s).
pub const GR4_ZAF_SLEW_PPS: u16 = 2_500;
/// Peak CAF contrast-scan stepping rate (`LensFocusControl` KB636 col 2, pulses/s).
pub const GR4_CAF_SCAN_PPS: u16 = 1_500;
/// Symmetric trapezoidal accel/decel ramp overhead at `2,500 pps` (ms; `a = 500,000 p/s^2`).
pub const GR4_RAMP_MS: f64 = 5.0;
/// Post-stop mechanical damping settle time (ms).
pub const GR4_SETTLE_MS: f64 = 5.0;
/// Nominal directional leadscrew backlash deadband (pulses).
pub const GR4_NOMINAL_BACKLASH_PULSES: u16 = 10;
/// Primary fine post-ZAF CAF step size (`CafProjectDependData` KB636 col 2, pulses).
pub const GR4_FINE_CAF_STEP_PULSES: i32 = 16;
/// Primary coarse pure-CAF search step size (`CafProjectDependData` KB636 col 2, pulses).
pub const GR4_COARSE_CAF_STEP_PULSES: i32 = 60;
/// Nominal `ZafProcess` Cortex-A7 NEON/VFPv4 correlation + defocus solve time (ms).
pub const GR4_ZAF_COMPUTE_MS: f64 = 1.0;
/// Minimum physical Cortex-A7 NEON single-zone correlation compute time (ms).
pub const GR4_MIN_COMPUTE_MS: f64 = 0.8;
/// Sony IMX571 BSI high-conversion-gain (HCG) input-referred read noise (`e-` rms).
pub const GR4_IMX571_READ_NOISE_E: f64 = 1.1;
/// Reference 50%-masked PDAF photoelectron flux at `EV_100 = +2.0`, `f/2.8`, 18% grey (`e-/px/s`).
pub const GR4_PDAF_FLUX_EV2_E_PER_S: f64 = 226.5;
/// Bright-light electronic-shutter cap for PDAF exposure (`1.0 ms` at `EV +12`, `f/2.8`).
pub const GR4_PDAF_MIN_DAYLIGHT_CAP_S: f64 = 0.001;
/// Q13 unity gain (`1.0x` = ISO 100) in `CafProcess` 4-rate AE table.
pub const GR4_GAIN_Q13_UNITY: u32 = 8_192;
/// `CafProcess::DecideAfFrameRate` entry gain ceiling (`64.0x` = ISO 6400 in Q13).
pub const GR4_CAF_ENTRY_GAIN_Q13: u32 = 524_288;
/// `CafProcess` mid-scan stepdown gain threshold (`16.0x` = ISO 1600 in Q13).
pub const GR4_CAF_STEPDOWN_GAIN_Q13: u32 = 131_072;
/// Dark-scene `SM=20` `SVR=1` (`25.01 Hz / 39.984 ms`) Q13 gain threshold (`512.0x` = ISO 51200).
pub const GR4_CAF_DARK_SVR1_GAIN_Q13: u32 = 4_194_304;
/// Number of lag bins in [`PdafCorrCurve`] (centered on primary peak for M2C curve stacking).
pub const PDAF_CORR_CURVE_BINS: usize = 15;

// =============================================================================
// Dual-clock IMX571 + SynchronousSignalDriver readout modes & PDSP geometry
// =============================================================================

/// Master VD/HD timing generator clock domain in `SynchronousSignalDriver`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Gr4SyncClock {
    /// Active runtime `200 MHz` (`200,000 kHz`) PPU sync clock (`[cvcs+0x96e] = 1`).
    ActivePpu200Mhz,
    /// Auxiliary `54 MHz` (`54,000 kHz`) sensor XHS reference clock.
    Xhs54Mhz,
}

impl Gr4SyncClock {
    pub const fn freq_khz(self) -> u32 {
        match self {
            Self::ActivePpu200Mhz => 200_000,
            Self::Xhs54Mhz => 54_000,
        }
    }
}

/// Milbeaut PPU `CapturePpuPdspService` masked-PDAF extraction grid geometry class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Gr4PdspClass {
    /// Class `0`: PDSP disabled (`1x1`, contrast-only readout, `SM=26`).
    Off,
    /// Class `2`: `16x12` PDAF grid (`H_log2=6, V_log2=6`, `MDSEL=0x54`, `SM=20/21`).
    Class2Grid16x12,
    /// Class `3`: `16x14` PDAF grid (`H_log2=6, V_log2=5`, `MDSEL=0x55`, `SM=9/23`).
    Class3Grid16x14,
}

impl Gr4PdspClass {
    pub const fn grid_dims(self) -> (u8, u8) {
        match self {
            Self::Off => (0, 0),
            Self::Class2Grid16x12 => (16, 12),
            Self::Class3Grid16x14 => (16, 14),
        }
    }

    /// Relative active vertical PDAF row factor vs full `16x14` class 3 (`1.0` for class 3).
    pub const fn vertical_row_fraction(self) -> f64 {
        match self {
            Self::Off => 0.0,
            Self::Class2Grid16x12 => 12.0 / 14.0,
            Self::Class3Grid16x14 => 1.0,
        }
    }
}

/// Stock-configured GR IV `v1.21` IMX571 live-view & AF readout modes.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Gr4SensorMode {
    /// `SM=9` (slot `16`, `DM=13`, PDSP class `3` `16x14`): `59.97 Hz` (`16.675 ms`),
    /// default idle still LiveView & stock ZAF; supports `SVR ∈ {0, 1, 3, 7}` (`33.35/66.70/133.40 ms`).
    Sm9Lv60,
    /// `SM=20` (slot `21`, `DM=11`, PDSP class `2` `16x12`): `50.02 Hz` (`19.992 ms`),
    /// retail CAF `afFrameRate=3` (SuperLow); supports `SVR ∈ {0, 1}` (`39.984 ms`).
    Sm20Caf50,
    /// `SM=21` (slot `22`, `DM=11`, PDSP class `2` `16x12`): `100.03 Hz` (`9.997 ms`),
    /// retail CAF `afFrameRate=2` (Low); PDAF+CDAF when L1 ZAF software gate is unlocked.
    Sm21Caf100,
    /// `SM=23` (slot `24`, `DM=13`, PDSP class `3` `16x14`): `199.96 Hz` (`5.001 ms`),
    /// retail CAF `afFrameRate=1` (Mid); bit-identical `DM=13` + PDSP `3/3` as `SM=9` (PDAF+CDAF w/ L1).
    Sm23Caf200,
    /// `SM=26` (slot `27`, `DM=19`, PDSP class `0` OFF): `400.00 Hz` (`2.500 ms`),
    /// retail CAF `afFrameRate=0` (High); hardware CDAF-only.
    Sm26Caf400,
}

/// Static hardware timing & PDSP entry for a [`Gr4SensorMode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gr4ModeTiming {
    pub sm_id: u8,
    pub sync_slot: u8,
    pub drive_mode_dm: u8,
    pub h200: u16,
    pub p1_200: u16,
    pub h54: u16,
    pub vmax: u16,
    pub pdsp_class: Gr4PdspClass,
    pub stock_zaf_enabled: bool,
    pub l1_zaf_unlockable: bool,
}

impl Gr4SensorMode {
    pub const ALL: [Self; 5] = [
        Self::Sm9Lv60,
        Self::Sm20Caf50,
        Self::Sm21Caf100,
        Self::Sm23Caf200,
        Self::Sm26Caf400,
    ];

    /// Retail CAF 4-rate ladder `afFrameRate = {0, 1, 2, 3} -> SM = {26, 23, 21, 20}`.
    pub const CAF_LADDER: [Self; 4] = [
        Self::Sm26Caf400,
        Self::Sm23Caf200,
        Self::Sm21Caf100,
        Self::Sm20Caf50,
    ];

    pub const fn timing(self) -> Gr4ModeTiming {
        match self {
            Self::Sm9Lv60 => Gr4ModeTiming {
                sm_id: 9,
                sync_slot: 16,
                drive_mode_dm: 13,
                h200: 2300,
                p1_200: 2,
                h54: 900,
                vmax: 725,
                pdsp_class: Gr4PdspClass::Class3Grid16x14,
                stock_zaf_enabled: true,
                l1_zaf_unlockable: true,
            },
            Self::Sm20Caf50 => Gr4ModeTiming {
                sm_id: 20,
                sync_slot: 21,
                drive_mode_dm: 11,
                h200: 1700,
                p1_200: 2,
                h54: 700,
                vmax: 1176,
                pdsp_class: Gr4PdspClass::Class2Grid16x12,
                stock_zaf_enabled: false,
                l1_zaf_unlockable: false,
            },
            Self::Sm21Caf100 => Gr4ModeTiming {
                sm_id: 21,
                sync_slot: 22,
                drive_mode_dm: 11,
                h200: 1300,
                p1_200: 2,
                h54: 700,
                vmax: 769,
                pdsp_class: Gr4PdspClass::Class2Grid16x12,
                stock_zaf_enabled: false,
                l1_zaf_unlockable: true,
            },
            Self::Sm23Caf200 => Gr4ModeTiming {
                sm_id: 23,
                sync_slot: 24,
                drive_mode_dm: 13,
                h200: 1042,
                p1_200: 2,
                h54: 560,
                vmax: 480,
                pdsp_class: Gr4PdspClass::Class3Grid16x14,
                stock_zaf_enabled: false,
                l1_zaf_unlockable: true,
            },
            Self::Sm26Caf400 => Gr4ModeTiming {
                sm_id: 26,
                sync_slot: 27,
                drive_mode_dm: 19,
                h200: 1000,
                p1_200: 2,
                h54: 520,
                vmax: 250,
                pdsp_class: Gr4PdspClass::Off,
                stock_zaf_enabled: false,
                l1_zaf_unlockable: false,
            },
        }
    }

    pub const fn sm_id(self) -> u8 {
        self.timing().sm_id
    }

    pub const fn pdsp_class(self) -> Gr4PdspClass {
        self.timing().pdsp_class
    }

    /// Clamps `svr` to the stock-validated `SetSVR` multiplier values for this sensor mode.
    pub const fn normalize_svr(self, svr: u8) -> u8 {
        match self {
            Self::Sm9Lv60 => match svr {
                0 => 0,
                1..=2 => 1,
                3..=5 => 3,
                _ => 7,
            },
            Self::Sm20Caf50 => {
                if svr == 0 {
                    0
                } else {
                    1
                }
            }
            Self::Sm21Caf100 | Self::Sm23Caf200 | Self::Sm26Caf400 => 0,
        }
    }

    /// Exact `SynchronousSignalDriver::CalcPeriodUs` frame period in integer microseconds for
    /// Q10 vertical stretch `q10` (`1024 = 1.0x`, `(svr + 1) * 1024` for integer `SetSVR`).
    pub const fn calc_period_us_q10(self, clock: Gr4SyncClock, q10: u32) -> u32 {
        let t = self.timing();
        let v = (((t.vmax as u64) * (q10 as u64) + 512) >> 10) & 0xffff;
        let h_ticks = match clock {
            Gr4SyncClock::ActivePpu200Mhz => (t.h200 as u64) * (t.p1_200 as u64),
            Gr4SyncClock::Xhs54Mhz => t.h54 as u64,
        };
        let hd_ns = (h_ticks * 1_000_000) / (clock.freq_khz() as u64);
        ((v * hd_ns) / 1_000) as u32
    }

    /// Exact frame period in microseconds for integer `svr` (normalized to stock-valid values).
    pub const fn calc_period_us(self, clock: Gr4SyncClock, svr: u8) -> u32 {
        let s = self.normalize_svr(svr) as u32;
        self.calc_period_us_q10(clock, (s + 1) * 1024)
    }

    /// Active `200 MHz` frame period `T_VD` in milliseconds (`(svr + 1) * base_vd`).
    pub const fn period_ms(self, svr: u8) -> f64 {
        (self.calc_period_us(Gr4SyncClock::ActivePpu200Mhz, svr) as f64) * 1e-3
    }

    /// Active `200 MHz` readout rate in Hz.
    pub const fn fps_hz(self, svr: u8) -> f64 {
        1_000_000.0 / (self.calc_period_us(Gr4SyncClock::ActivePpu200Mhz, svr) as f64)
    }

    /// Returns whether masked-PDAF (`m_AFCAHold` -> `ZafProcess`) observations are delivered in
    /// this mode (`l1_unlocked == true` models the 3-site A7RTOS gate patch for `SM=21/23`).
    pub const fn pdaf_enabled(self, l1_unlocked: bool) -> bool {
        let t = self.timing();
        t.stock_zaf_enabled || (l1_unlocked && t.l1_zaf_unlockable)
    }

    /// Maps `(mode, svr)` to the corresponding row index in `CameraSpec::caf` (`[0..6]`).
    pub const fn caf_table_row(self, svr: u8) -> usize {
        match (self, self.normalize_svr(svr)) {
            (Self::Sm26Caf400, _) => 0,
            (Self::Sm23Caf200, _) | (Self::Sm9Lv60, 0) => 2,
            (Self::Sm21Caf100, _) | (Self::Sm9Lv60, 1) => 3,
            (Self::Sm20Caf50, 0) | (Self::Sm9Lv60, 3) => 4,
            _ => 5,
        }
    }
}

/// Typed sensor readout mode + `SetSVR` request emitted by a [`Gr4AfController`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SensorModeRequest {
    pub mode: Gr4SensorMode,
    pub svr: u8,
}

impl SensorModeRequest {
    pub const fn new(mode: Gr4SensorMode, svr: u8) -> Self {
        Self {
            mode,
            svr: mode.normalize_svr(svr),
        }
    }

    pub const fn normalized(self) -> Self {
        Self::new(self.mode, self.svr)
    }

    pub const fn period_us(self) -> u32 {
        self.mode
            .calc_period_us(Gr4SyncClock::ActivePpu200Mhz, self.svr)
    }

    pub const fn period_ms(self) -> f64 {
        self.mode.period_ms(self.svr)
    }

    /// Cost of switching from `prev` into `self`: `0.0` if unchanged, else `1.0 * T_VD(self)`.
    pub fn switch_mask_ms_from(self, prev: Self) -> f64 {
        if self.normalized() == prev.normalized() {
            0.0
        } else {
            self.period_ms()
        }
    }
}

// =============================================================================
// Byte-faithful GR IV v1.21 retail AE / LV / CAF mode-selection ladders
// =============================================================================

/// Retail idle still LiveView & stock Phase 1 ZAF mode (`SM=9` + `SetSVR` stretch in low light).
pub fn gr4_idle_lv_mode(ev: f64, af_aperture_f: f64) -> SensorModeRequest {
    let ap = af_aperture_f.clamp(2.8, 16.0);
    let ev_eff = ev - 2.0 * (ap / 2.8).log2();
    let svr = if ev_eff >= 1.0 {
        0 // 59.97 Hz / 16.675 ms (EV +12..+2)
    } else if ev_eff >= -1.0 {
        1 // 29.99 Hz / 33.350 ms (EV 0)
    } else if ev_eff >= -3.0 {
        3 // 14.99 Hz / 66.700 ms (EV -2)
    } else {
        7 // 7.50 Hz / 133.400 ms (EV -4)
    };
    SensorModeRequest::new(Gr4SensorMode::Sm9Lv60, svr)
}

/// Computes the 4-entry Q13 required-gain array (`8192 = 1.0x` = ISO 100) for retail CAF rates
/// `afFrameRate = {0: SM=26, 1: SM=23, 2: SM=21, 3: SM=20}` at `(ev, af_aperture_f)`.
pub fn gr4_caf_gain_q13(ev: f64, af_aperture_f: f64) -> [u32; 4] {
    let ap = af_aperture_f.clamp(2.8, 16.0);
    let t_100_s = (ap * ap) / ev.exp2();
    let mut out = [GR4_GAIN_Q13_UNITY; 4];
    for (i, mode) in Gr4SensorMode::CAF_LADDER.iter().copied().enumerate() {
        let vd_s = mode.period_ms(0) * 1e-3;
        let gain_x = (t_100_s / vd_s).max(1.0);
        let scaled = (gain_x * f64::from(GR4_GAIN_Q13_UNITY)).round();
        out[i] = if scaled >= f64::from(u32::MAX) {
            u32::MAX
        } else {
            scaled as u32
        };
    }
    out
}

/// Retail `CafProcess::DecideAfFrameRate(0, 0)` returning `afFrameRate ∈ {0, 1, 2}`
/// (`0 -> SM=26 400 Hz`, `1 -> SM=23 200 Hz`, `2 -> SM=21 100 Hz`).
///
/// - `gain_q13[0] < 524,288` (`64x`, `EV_100 >= +5.61` @ `f/2.8`) -> `0` (`SM=26`)
/// - else `gain_q13[2] < 524,288` (`EV_100 >= +3.61` @ `f/2.8`) -> `1` (`SM=23`)
/// - else -> `2` (`SM=21`)
pub const fn gr4_decide_caf_rate(gain_q13: &[u32; 4]) -> u8 {
    if gain_q13[0] < GR4_CAF_ENTRY_GAIN_Q13 {
        0
    } else if gain_q13[2] < GR4_CAF_ENTRY_GAIN_Q13 {
        1
    } else {
        2
    }
}

/// Single `CafProcess` mid-scan stepdown evaluation: when `gain_q13[cur] >= 131,072` (`16x` =
/// ISO 1600, `EV_100 < +7.61/+6.61/+5.61/+4.61` @ `f/2.8`), advances `0 -> 1 -> 2 -> 3`
/// (`400 -> 200 -> 100 -> 50 Hz`), with direct `1 -> 3` jump when `gain_q13[2] >= 524,288` and
/// `allow_direct_1_to_3` is set.
pub const fn gr4_stepdown_caf_rate(cur: u8, gain_q13: &[u32; 4], allow_direct_1_to_3: bool) -> u8 {
    let idx = if cur < 3 { cur as usize } else { return 3 };
    if gain_q13[idx] < GR4_CAF_STEPDOWN_GAIN_Q13 {
        return cur;
    }
    if cur == 1 && allow_direct_1_to_3 && gain_q13[2] >= GR4_CAF_ENTRY_GAIN_Q13 {
        3
    } else {
        cur + 1
    }
}

/// Effective retail GR IV `v1.21` Phase 2 / fallback CAF [`SensorModeRequest`] from the
/// `DecideAfFrameRate` entry + initial stepdown + dark-scene `SM=20 SVR=1` stretch:
/// - `EV +12` -> `SM=26` `400.00 Hz` (`2.500 ms`)
/// - `EV +6`  -> `SM=23` `199.96 Hz` (`5.001 ms`)
/// - `EV +5`  -> `SM=21` `100.03 Hz` (`9.997 ms`)
/// - `EV +2/0` -> `SM=20` `50.02 Hz` (`19.992 ms`)
/// - `EV -2`  -> `SM=20 SVR=1` `25.01 Hz` (`39.984 ms`)
pub fn gr4_retail_caf_mode_from_gains(gain_q13: &[u32; 4]) -> SensorModeRequest {
    let entry = gr4_decide_caf_rate(gain_q13);
    let rate = gr4_stepdown_caf_rate(entry, gain_q13, true);
    let mode = Gr4SensorMode::CAF_LADDER[rate as usize];
    let svr =
        if matches!(mode, Gr4SensorMode::Sm20Caf50) && gain_q13[3] >= GR4_CAF_DARK_SVR1_GAIN_Q13 {
            1
        } else {
            0
        };
    SensorModeRequest::new(mode, svr)
}

/// Convenience wrapper computing [`gr4_retail_caf_mode_from_gains`] from `(ev, af_aperture_f)`.
pub fn gr4_retail_caf_mode(ev: f64, af_aperture_f: f64) -> SensorModeRequest {
    let gains = gr4_caf_gain_q13(ev, af_aperture_f);
    gr4_retail_caf_mode_from_gains(&gains)
}

// =============================================================================
// Calibrated IMX571 PDAF photon-budget & SNR physics (`T_exp <= T_VD`)
// =============================================================================

/// Photoelectron arrival rate (`e-/px/s`) on a `50%`-masked IMX571 BSI PDAF pixel at `(ev, N_af)`
/// on an 18% neutral target: `Φ_pd = 226.5 * 2^(EV - 2) * (2.8 / N_af)^2`.
pub fn gr4_pdaf_flux_e_per_s(ev: f64, af_aperture_f: f64) -> f64 {
    let ap = af_aperture_f.clamp(2.8, 16.0);
    let ap_scale = (2.8 / ap) * (2.8 / ap);
    GR4_PDAF_FLUX_EV2_E_PER_S * (ev - 2.0).exp2() * ap_scale
}

/// Actual integration time `T_exp` in seconds for a sensor readout request `req` at
/// `(ev, af_aperture_f)`, strictly enforcing `T_exp <= T_VD(req)` and bright-daylight AE shutter
/// capping (`1.0 ms` at `EV +12, f/2.8`, scaling as `N^2 / 2^EV` down to `1/8000 s`).
pub fn gr4_exposure_time_s(ev: f64, af_aperture_f: f64, req: SensorModeRequest) -> f64 {
    let ap = af_aperture_f.clamp(2.8, 16.0);
    let vd_s = req.period_ms() * 1e-3;
    // AE targets ~232 e-/PD-px full-highlight-safe exposure (`1.000 ms` at EV +12, f/2.8),
    // clamping above by `T_VD` (so at EV <= +8 every mode integrates for its full `T_VD`).
    let t_100_s = (ap * ap) / ev.exp2();
    let ae_cap_s = (t_100_s * (GR4_PDAF_MIN_DAYLIGHT_CAP_S / (7.84 / 4096.0))).max(1.0 / 8_000.0);
    ae_cap_s.min(vd_s)
}

/// Mean photoelectrons `N_pe` collected per `50%`-masked IMX571 PDAF pixel in one frame of `req`.
pub fn gr4_pdaf_photoelectrons(ev: f64, af_aperture_f: f64, req: SensorModeRequest) -> f64 {
    gr4_pdaf_flux_e_per_s(ev, af_aperture_f) * gr4_exposure_time_s(ev, af_aperture_f, req)
}

/// Integrated masked-PDAF correlation SNR:
/// `SNR = sqrt(n_eff) * (contrast * N_pe) / sqrt(N_pe + sigma_read_e^2)`.
///
/// Reference 1-row single-zone parameters: `n_eff = 48.0, contrast = 0.35, sigma_read_e = 1.1`;
/// 3-row multi-zone parameters: `n_eff = 144.0, contrast = 0.50..0.70`.
pub fn gr4_pdaf_snr(
    ev: f64,
    af_aperture_f: f64,
    req: SensorModeRequest,
    n_eff: f64,
    contrast: f64,
    sigma_read_e: f64,
) -> f64 {
    let n_pe = gr4_pdaf_photoelectrons(ev, af_aperture_f, req);
    let denom = (n_pe + sigma_read_e * sigma_read_e).max(1e-12).sqrt();
    n_eff.max(0.0).sqrt() * (contrast.max(0.0) * n_pe) / denom
}

/// Converts a thin-lens subject distance `distance_m` to fractional pulse offset above infinity
/// at GR IV's `7.320 µm/p` (`f = 18.3 mm`: `0.7 m -> 67p`, `1.5 m -> 31p`, `0.10 m -> 560p`).
pub fn gr4_distance_to_pulses_from_inf(spec: &CameraSpec, distance_m: f64) -> i32 {
    (spec.optics.extension_um(distance_m) / GR4_UM_PER_PULSE).round() as i32
}

/// Closed-form GR IV BU24038GW stepper move duration (excluding `5.0 ms` post-stop settle):
/// - `continuous_same_dir == true` (already ramped and continuing in the same direction without
///   stopping or reversing): `Δp / v`.
/// - `continuous_same_dir == false` (starting from rest, reversing, or decelerating to a stop):
///   instantaneous pull-in up to `GR4_CAF_SCAN_PPS` (`1,500 pps`: `16p` = `10.667 ms`), ramping
///   smoothly onto the `5.0 ms` trapezoidal slew above pull-in
///   (`Δp / v + 5.0 * (v - v_pull)/(v_max - v_pull)`), crossing at `Δp = 18.75p` and giving exact
///   `31p -> 17.400 ms`, `67p -> 31.800 ms`, and `560p -> 229.000 ms` at `2,500 pps`.
pub fn gr4_motor_drive_ms(pulses: u32, pps: u16, continuous_same_dir: bool) -> f64 {
    gr4_motor_drive_profile(pulses, pps, continuous_same_dir).0
}

/// Returns `(drive_ms, achieved_cruise_pps)` for a GR IV BU24038GW move segment, tracking whether
/// a short move remained at the `1,500 pps` pull-in rate or paid the full high-speed ramp.
pub fn gr4_motor_drive_profile(pulses: u32, pps: u16, continuous_same_dir: bool) -> (f64, u16) {
    if pulses == 0 {
        return (0.0, 0);
    }
    let dp = f64::from(pulses);
    let clamped = pps.clamp(1, GR4_ZAF_SLEW_PPS);
    let v = f64::from(clamped) * 1e-3;
    let v_pull = f64::from(GR4_CAF_SCAN_PPS) * 1e-3;
    if continuous_same_dir || clamped <= GR4_CAF_SCAN_PPS {
        return (dp / v, clamped);
    }
    let v_max = f64::from(GR4_ZAF_SLEW_PPS) * 1e-3;
    // Constant ramp slope `GR4_RAMP_MS / (v_max - v_pull) = 5.0 ms / kpps`: on 12..=31p short
    // moves the optimal triangular peak rate is `v_opt = (dp / ramp_slope_ms).sqrt().clamp(v_pull, v)`,
    // making move duration strictly non-increasing in requested `pps` across `1..=2,500 pps` while
    // preserving exact `67p -> 31.800 ms` and `560p -> 229.000 ms` at `2,500 pps`.
    let ramp_slope_ms = GR4_RAMP_MS / (v_max - v_pull);
    let v_opt = (dp / ramp_slope_ms).sqrt().clamp(v_pull, v);
    let drive_ms = dp / v_opt + ramp_slope_ms * (v_opt - v_pull);
    let achieved_pps = ((v_opt * 1_000.0 + 0.5) as u32).clamp(1, u32::from(clamped)) as u16;
    (drive_ms, achieved_pps)
}

// =============================================================================
// Byte-verified Ricoh GR IV v1.21 S2 shutter-open, Mode-0 pre-S1 & H1/H11 specs
// =============================================================================

/// Cold-temperature safe focus stepping cap (`T <= 5.0 C`, pulses/s).
pub const GR4_COLD_MAX_PPS: u16 = 1_500;
/// `ZafWaveData` raw L/R + `Gr` circular ring-buffer capacity (slots).
pub const GR4_ZAF_WAVE_RING_SLOTS: usize = 8;
/// Full `ZafCorrelation` integer-shift SAD/ZNCC tap count (`shift ∈ -24..=+24`, center tap `24`).
pub const GR4_ZAF_CORR_TAPS: usize = 49;
/// Primary GR IV `v1.21` A7RTOS RO-executable code-cave capacity (`0x53002200..0x53004000`, `AP=6`).
pub const GR4_PRIMARY_RO_CAVE_BYTES: usize = 7_680;
/// Secondary reserve GR IV `v1.21` A7RTOS RO-executable cave (`0x53000d50..0x53002000`, `AP=6`).
pub const GR4_SECONDARY_RO_CAVE_BYTES: usize = 4_784;
/// Default 2-cave GR IV `v1.21` A7RTOS `AP=6` RO-executable code budget (`7,680 + 4,784 = 12,464 B`).
pub const GR4_TOTAL_RO_CAVE_BYTES: usize = GR4_PRIMARY_RO_CAVE_BYTES + GR4_SECONDARY_RO_CAVE_BYTES;
/// Post-image `AP=6` RO (`XN=0`) `PARTPARA` `RTOS` L1 MMU tail VA (`0x54412000..0x54415200`,
/// descriptor attrs `0x1c826`, strictly past the `0x5440ce00` stock `A7RTOS` payload end with `0`
/// stock xrefs, disjoint from `GR4_HOOKS_RO_EXT_VA` `0x54410000..0x54412000` and `< 0x55000000`
/// `.data` VMA; on-camera tail-loader packaging `[BENCH-VERIFY]`) hosting the standalone
/// pure-integer `#![no_std]` `gr4_cave_raw_pyramid` `R1 BoxLp+R3` correlator ELF.
pub const GR4_PYRAMID_RO_EXT_ADDR: u32 = 0x5441_2000;
/// Reserved byte capacity of [`GR4_PYRAMID_RO_EXT_ADDR`] (`0x54412000..0x54415200`, `12,800 B`).
pub const GR4_PYRAMID_RO_EXT_BYTES: usize = 12_800;

/// Warm open-aperture `AF lock -> exposure start` base latency (`ms`, `f/2.8`, `SM=9`, `SVR=0`,
/// ND & AE sequence unchanged): `2.0 ms` IMX571 still-service ready polls + `15.0 ms` leaf-shutter
/// `ShutterControl` actuation.
pub const GR4_S2_OPEN_BASE_MS: f64 = 17.0;
/// Additional warm still-stop reset sleep incurred whenever AF finishes with `SVR >= 1` (`ms`).
pub const GR4_S2_SVR_PENALTY_MS: f64 = 18.0;
/// Minimum cold SLVS-EC standby/re-init overhead incurred on stock `SM=19..28 -> SM=9` revert (`ms`).
pub const GR4_S2_SLVSEC_REINIT_MS: f64 = 3.0;
/// `ApertureControl` pulse table indexed by `min(16, round((max(Av, 3.0) - 3.0) * 3) + 1)`.
pub const GR4_APERTURE_STOPDOWN_PULSES: [u8; 17] = [
    0, 0, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72,
];
/// Exact `ApertureControl` stepping rate (`20_250_000 / (118 << 7) = 1,340.704 pps`).
pub const GR4_APERTURE_STEP_PPS: f64 = 20_250_000.0 / ((118u32 << 7) as f64);
/// `ApertureControl` pre- and post-step settle pauses (`10.0 ms` each, `20.0 ms` total when `Δ > 0`).
pub const GR4_APERTURE_SETTLE_TOTAL_MS: f64 = 20.0;

/// Focus-stepper coil active power in `SetFocusCtrlMode(0)` at `4.5 V` (`W`: low / typ / high;
/// `0.0 W` post-settle hold, versus `1,000 ms` `+0.278 mWh` hold in `mode=1/3/4`).
pub const GR4_PRE_S1_COIL_W_LOW: f64 = 0.6;
pub const GR4_PRE_S1_COIL_W_TYP: f64 = 1.0;
pub const GR4_PRE_S1_COIL_W_HIGH: f64 = 1.8;
/// Hard rolling duty-cycle ceiling for opt-in `SetFocusCtrlMode(0)` pre-S1 tracking (`<= 2.5%`,
/// i.e. `<= 250 ms` energized per `10,000 ms` window, `<= 1.0 Hz`, `>= 250 ms` cooldown).
pub const GR4_PRE_S1_MAX_DUTY: f64 = 0.025;
pub const GR4_PRE_S1_DUTY_WINDOW_MS: f64 = 10_000.0;
pub const GR4_PRE_S1_MIN_PERIOD_MS: f64 = 1_000.0;
pub const GR4_PRE_S1_MIN_COOLDOWN_MS: f64 = 250.0;
pub const GR4_PRE_S1_MIN_STABLE_MS: f64 = 100.0;
pub const GR4_PRE_S1_DEADBAND_PULSES: i32 = 4;
/// Exact 6-step `BU24038GW` discrete accel table additive duration over flat `Δp / 2.5` (`ms`),
/// yielding byte-exact `20p -> 20.77 ms` (`0.0058 mWh` @ `1.0 W`), `50p -> 32.77 ms`, `72p -> 41.57 ms`.
pub const GR4_MODE0_6STEP_ACCEL_EXTRA_MS: f64 = 2.767;

/// Core 3 -> A7RTOS dual-seqlock magic & protocol constants (`0x50ac0100`, `128 B` region).
pub const GR4_CORE3_SEQLOCK_MAGIC: u32 = 0x4752_3456;
pub const GR4_CORE3_SEQLOCK_VERSION: u32 = 1;
pub const GR4_CORE3_SEQLOCK_MAX_BOXES: usize = 4;
/// Maximum allowed RTOS `frame_id` lag before zero-wait stale-box rejection (`6` VDs = `100 ms` @ 60p).
pub const GR4_CORE3_SEQLOCK_MAX_AGE_FRAMES: u32 = 6;
/// Maximum seqlock read retries on torn write (`never spin`).
pub const GR4_CORE3_SEQLOCK_MAX_RETRIES: u8 = 2;

/// Expected `BreakColorProcess` VSYNC/PRO frame-done wait (`ms`, `0.5 * T_VD(ending_mode, svr)` avg)
/// when exiting `ending_mode` into still capture (`0.0 ms` in `SM=9`; `+1.25/+2.50/+5.00/+10.00 ms`
/// in `SM=26/23/21/20` at `SVR=0`, `+19.99 ms` in `SM=20` at `SVR=1`).
#[inline]
pub const fn gr4_s2_break_color_avg_ms(ending_mode: Gr4SensorMode, ending_svr: u8) -> f64 {
    match ending_mode {
        Gr4SensorMode::Sm9Lv60 => 0.0,
        Gr4SensorMode::Sm26Caf400
        | Gr4SensorMode::Sm23Caf200
        | Gr4SensorMode::Sm21Caf100
        | Gr4SensorMode::Sm20Caf50 => 0.5 * ending_mode.period_ms(ending_svr),
    }
}

/// Byte-verified GR IV `v1.21` `ApertureControl` stop-down duration (`ms`) from wide-open `f/2.8`
/// AF to `shooting_aperture_f`: `f/2.8 -> 0.0 ms`, `f/3.2 -> 31.9 ms`, `f/4.0 -> 37.9 ms`,
/// `f/5.6 -> 46.9 ms`, `f/8.0 -> 55.8 ms`, `f/11 -> 64.8 ms`, `f/16 -> 73.7 ms`.
pub fn gr4_aperture_stopdown_ms(shooting_aperture_f: f64) -> f64 {
    let f = if shooting_aperture_f.is_finite() {
        shooting_aperture_f.clamp(2.8, 16.0)
    } else {
        2.8
    };
    if f <= 2.95 {
        return 0.0;
    }
    let av = 2.0 * f.log2();
    let av_clamped = av.max(3.0);
    let idx = (((av_clamped - 3.0) * 3.0 + 0.5).floor() as usize + 1).min(16);
    let pulses = GR4_APERTURE_STOPDOWN_PULSES[idx];
    if pulses == 0 {
        0.0
    } else {
        GR4_APERTURE_SETTLE_TOTAL_MS + 1_000.0 * f64::from(pulses) / GR4_APERTURE_STEP_PPS
    }
}

/// Byte-verified GR IV `v1.21` `AF lock -> S2 shutter exposure start` mode + SVR + aperture chain (`ms`):
/// - `SM=9` (`SVR=0`): `0.0 ms` mode handoff.
/// - `SM=26/23/21/20` with H9 S2-held synthetic-ACK direct still handoff (`direct_s2_handoff = true`):
///   warm SLVS-EC + `+1.25 / +2.50 / +5.00 / +10.00 ms` avg `BreakColorProcess` wait (no `SM->9` revert).
/// - `SM=26/23/21/20` stock (`direct_s2_handoff = false`, `wait_unmasked_ae = false/true`):
///   mandatory `SwitchLiveView(SM=9)` revert (`16.675 ms` unblock or `33.350 ms` 2-frame `[lvp+0x9c]`
///   shift to first unmasked `OperateAeAwb`) + `BreakColorProcess` + `3.0 ms` cold SLVS-EC reset.
/// - Ending with `SVR >= 1` adds `+18.0 ms` warm still-stop SVR reset regardless of mode.
/// - Stopping down from `f/2.8` to `f/3.2..f/16` adds `31.9..73.7 ms`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Gr4S2LatencyBreakdown {
    pub base_shutter_ms: f64,
    pub break_color_ms: f64,
    pub sm9_revert_ms: f64,
    pub svr_reset_ms: f64,
    pub aperture_stopdown_ms: f64,
    pub total_lock_to_exposure_ms: f64,
}

pub fn gr4_s2_shutter_open_breakdown(
    ending_mode: Gr4SensorMode,
    ending_svr: u8,
    shooting_aperture_f: f64,
    direct_s2_handoff: bool,
    wait_unmasked_ae: bool,
) -> Gr4S2LatencyBreakdown {
    let break_color_ms = gr4_s2_break_color_avg_ms(ending_mode, ending_svr);
    let sm9_t_vd = Gr4SensorMode::Sm9Lv60.period_ms(0);
    let sm9_revert_ms = if ending_mode == Gr4SensorMode::Sm9Lv60 || direct_s2_handoff {
        0.0
    } else {
        let masked_vds = if wait_unmasked_ae { 2.0 } else { 1.0 };
        masked_vds * sm9_t_vd + GR4_S2_SLVSEC_REINIT_MS
    };
    let svr_reset_ms = if ending_svr >= 1 {
        GR4_S2_SVR_PENALTY_MS
    } else {
        0.0
    };
    let aperture_stopdown_ms = gr4_aperture_stopdown_ms(shooting_aperture_f);
    let total_lock_to_exposure_ms =
        GR4_S2_OPEN_BASE_MS + break_color_ms + sm9_revert_ms + svr_reset_ms + aperture_stopdown_ms;
    Gr4S2LatencyBreakdown {
        base_shutter_ms: GR4_S2_OPEN_BASE_MS,
        break_color_ms,
        sm9_revert_ms,
        svr_reset_ms,
        aperture_stopdown_ms,
        total_lock_to_exposure_ms,
    }
}

/// Computes `(t_on_ms, energy_mwh_typ)` for a `SetFocusCtrlMode(0)` + `cmd 0x590a(1)` 1-leg pre-S1
/// focus move at `1.0 W` active `4.5 V` coil drive (`0.0 W` hold; `20p @ 2,500 pps -> 20.77 ms,
/// 0.00577 mWh`, `50p -> 32.77 ms, 0.00910 mWh`, `72p -> 41.57 ms, 0.01155 mWh`).
pub fn gr4_mode0_pre_s1_move_energy(pulses: u32, max_pps: u16) -> (f64, f64) {
    if pulses == 0 {
        return (0.0, 0.0);
    }
    let clamped = max_pps.clamp(1, GR4_ZAF_SLEW_PPS);
    let dp = f64::from(pulses);
    let v = f64::from(clamped) * 1e-3;
    let accel_extra = if pulses <= 5 {
        2.667
    } else {
        GR4_MODE0_6STEP_ACCEL_EXTRA_MS
    };
    let t_on_ms = GR4_RAMP_MS + dp / v + accel_extra + GR4_SETTLE_MS;
    let energy_mwh = GR4_PRE_S1_COIL_W_TYP * t_on_ms / 3_600.0;
    (t_on_ms, energy_mwh)
}

/// Wire-compatible `16 B` C-ABI Core 3 `PersonHead-Nano` detection entry inside `0x50ac0100`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Core3SeqlockBox {
    pub x0_q16: u16,
    pub y0_q16: u16,
    pub x1_q16: u16,
    pub y1_q16: u16,
    pub score_q15: u16,
    /// `0` = head/eye-plane anchor, `1` = person/upper-torso anchor (values `> 1` rejected).
    pub cls: u8,
    pub track_id: u8,
    /// Per-frame normalized box velocity (`Q15` signed fraction per 60p frame) for lead projection.
    pub vx_q15: i16,
    pub vy_q15: i16,
}

const _: [(); 16] = [(); core::mem::size_of::<Core3SeqlockBox>()];

impl Core3SeqlockBox {
    pub const ZERO: Self = Self {
        x0_q16: 0,
        y0_q16: 0,
        x1_q16: 0,
        y1_q16: 0,
        score_q15: 0,
        cls: 0,
        track_id: 0,
        vx_q15: 0,
        vy_q15: 0,
    };
}

/// Wire-compatible `92 B` C-ABI snapshot of a non-blocking `<= 2`-retry A7RTOS read of `0x50ac0100`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Core3SeqlockRead {
    pub seq_before: u32,
    pub seq_after: u32,
    pub magic: u32,
    pub version: u32,
    pub src_frame_id: u32,
    pub n_boxes: u32,
    pub flags: u32,
    pub boxes: [Core3SeqlockBox; GR4_CORE3_SEQLOCK_MAX_BOXES],
}

const _: [(); 92] = [(); core::mem::size_of::<Core3SeqlockRead>()];

/// Closed 5-mode zero-wait fallback reason when rejecting a `0x50ac0100` Core 3 seqlock snapshot.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Core3SeqlockFallback {
    /// Mode 1: `seq` odd or `seq_before != seq_after` after at most 2 non-spinning attempts.
    TornSequence = 0,
    /// Mode 2: `magic`/`version` mismatch (Core 3 booting, sleeping in `WFI`, or daemon inactive).
    BadMagicOrVersion = 1,
    /// Mode 3: `(cur_frame_id - src_frame_id) > 6` (`> 100 ms` stale at `60 fps`).
    StaleFrameAge = 2,
    /// Mode 4: `n_boxes == 0 || n_boxes > 4`, invalid class/geometry, or scores below threshold.
    InvalidOrLowConfidence = 3,
    /// Mode 5: `AfPanDetect` flagged fast camera pan since `src_frame_id`.
    FastPanInvalidated = 4,
}

/// Compact fixed-point (`Q0.16` / `Q0.15`, zero-float) decoded Core 3 subject anchor for the
/// bare-metal A7RTOS RO cave entrypoint (`bbox` carries velocity-lead-projected coordinates
/// consistent with the precomputed `3×3` ROI `tile_mask`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Core3PriorQ16 {
    pub bbox: Core3SeqlockBox,
    pub tile_mask: u16,
    pub age_frames: u8,
    pub _pad: u8,
}

/// Pure-integer fixed-point `0x50ac0100` Core 3 seqlock decoder enforcing all 5 zero-wait
/// fallback modes with bounded `<= 2` retries (zero FPU/soft-float instructions).
pub fn decode_core3_seqlock_q16(
    attempts: &[Core3SeqlockRead],
    cur_frame_id: u32,
    min_score_q15: u16,
    fast_pan_since_src: bool,
    roi_q16: [u16; 4],
) -> Result<Core3PriorQ16, Core3SeqlockFallback> {
    let max_tries = attempts.len().min(GR4_CORE3_SEQLOCK_MAX_RETRIES as usize);
    if max_tries == 0 {
        return Err(Core3SeqlockFallback::BadMagicOrVersion);
    }
    let mut pkt_opt: Option<&Core3SeqlockRead> = None;
    for s in attempts.iter().take(max_tries) {
        if (s.seq_before & 1) == 0 && s.seq_before == s.seq_after {
            pkt_opt = Some(s);
            break;
        }
    }
    let Some(pkt) = pkt_opt else {
        return Err(Core3SeqlockFallback::TornSequence);
    };
    if pkt.magic != GR4_CORE3_SEQLOCK_MAGIC || pkt.version != GR4_CORE3_SEQLOCK_VERSION {
        return Err(Core3SeqlockFallback::BadMagicOrVersion);
    }
    let age_frames = cur_frame_id.wrapping_sub(pkt.src_frame_id);
    if age_frames > GR4_CORE3_SEQLOCK_MAX_AGE_FRAMES {
        return Err(Core3SeqlockFallback::StaleFrameAge);
    }
    if fast_pan_since_src {
        return Err(Core3SeqlockFallback::FastPanInvalidated);
    }
    let n = pkt.n_boxes as usize;
    if n == 0 || n > GR4_CORE3_SEQLOCK_MAX_BOXES {
        return Err(Core3SeqlockFallback::InvalidOrLowConfidence);
    }
    let mut best: Option<&Core3SeqlockBox> = None;
    let mut best_rank = 0u32;
    for b in pkt.boxes.iter().take(n) {
        if b.cls <= 1 && b.x0_q16 < b.x1_q16 && b.y0_q16 < b.y1_q16 && b.score_q15 >= min_score_q15
        {
            let rank = u32::from(b.score_q15) + ((u32::from(b.cls == 0)) << 12);
            if rank > best_rank {
                (best_rank, best) = (rank, Some(b));
            }
        }
    }
    let Some(b) = best else {
        return Err(Core3SeqlockFallback::InvalidOrLowConfidence);
    };
    let (dx, dy) = (
        i32::from(b.vx_q15) * 2 * (age_frames as i32),
        i32::from(b.vy_q15) * 2 * (age_frames as i32),
    );
    #[inline(never)]
    fn sat16(v: u16, d: i32) -> u32 {
        (i32::from(v) + d).clamp(0, 65_535) as u32
    }
    let (bx0, by0, bx1, by1) = (
        sat16(b.x0_q16, dx),
        sat16(b.y0_q16, dy),
        sat16(b.x1_q16, dx),
        sat16(b.y1_q16, dy),
    );
    if bx1 <= bx0 + 6 || by1 <= by0 + 6 {
        return Err(Core3SeqlockFallback::InvalidOrLowConfidence);
    }
    // 3x3 ROI tile bitmask in pure u32/u64 Q0.16 arithmetic aligned with
    // `SubjectHint::tile_mask_3x3`: selects tiles with `>= 50%` area coverage (falling back to the
    // anchor tile when a small box lies inside the ROI below 50% of any tile, else `0x01ff`).
    let [rx0, ry0, rx1, ry1] = [
        u32::from(roi_q16[0]),
        u32::from(roi_q16[1]),
        u32::from(roi_q16[2]),
        u32::from(roi_q16[3]),
    ];
    let (rw, rh) = (rx1.saturating_sub(rx0), ry1.saturating_sub(ry0));
    let mut mask = 0u16;
    if rw > 0 && rh > 0 {
        let sh = (u32::from(rw.max(rh) >= 10_922)) << 1;
        let half_tile = ((((rw >> sh) * (rh >> sh)) + 1) >> 1).max(1);
        #[inline(never)]
        fn ov3(b0: u32, b1: u32, r0: u32, span: u32, idx: u32, sh: u32) -> u32 {
            let t0 = r0 * 3 + span * idx;
            b1.min(t0 + span).saturating_sub(b0.max(t0)) >> sh
        }
        let mut cy = 0u32;
        while cy < 3 {
            let oy = ov3(by0 * 3, by1 * 3, ry0, rh, cy, sh);
            if oy > 0 {
                let mut cx = 0u32;
                while cx < 3 {
                    if ov3(bx0 * 3, bx1 * 3, rx0, rw, cx, sh) * oy >= half_tile {
                        mask |= 1u16 << (cy * 3 + cx);
                    }
                    cx += 1;
                }
            }
            cy += 1;
        }
        if mask == 0 && bx0 + bx1 >= rx0 * 2 && bx0 + bx1 <= rx1 * 2 {
            let ax = (bx0 + bx1) >> 1;
            let ay = by0 + (((by1 - by0) * if b.cls == 0 { 108 } else { 61 }) >> 8);
            if ay >= ry0 && ay <= ry1 {
                #[inline(never)]
                fn idx3(a: u32, r0: u32, s: u32) -> u32 {
                    let d = (a - r0) * 3;
                    u32::from(d >= s) + u32::from(d >= s * 2)
                }
                mask = 1u16 << (idx3(ay, ry0, rh) * 3 + idx3(ax, rx0, rw));
            }
        }
    }
    let proj_bbox = Core3SeqlockBox {
        x0_q16: bx0 as u16,
        y0_q16: by0 as u16,
        x1_q16: bx1 as u16,
        y1_q16: by1 as u16,
        ..*b
    };
    Ok(Core3PriorQ16 {
        bbox: proj_bbox,
        tile_mask: if mask == 0 { 0x01ff } else { mask },
        age_frames: age_frames as u8,
        _pad: 0,
    })
}

pub fn decode_core3_seqlock_prior(
    attempts: &[Core3SeqlockRead],
    cur_frame_id: u32,
    min_score_q15: u16,
    fast_pan_since_src: bool,
    roi_bbox_norm: [f64; 4],
) -> Result<SubjectPrior, Core3SeqlockFallback> {
    use crate::types::SubjectKind;
    let to_q16 = |v: f64| (v.clamp(0.0, 1.0) * 65_535.0 + 0.5) as u16;
    let q = decode_core3_seqlock_q16(
        attempts,
        cur_frame_id,
        min_score_q15,
        fast_pan_since_src,
        roi_bbox_norm.map(to_q16),
    )?;
    // `q.bbox` is already velocity-lead-projected over `q.age_frames`.
    let b = q.bbox;
    let inv_q16 = 1.0 / 65_535.0;
    let inv_q15 = 1.0 / 32_767.0;
    let x0 = (f64::from(b.x0_q16) * inv_q16).clamp(0.0, 1.0);
    let y0 = (f64::from(b.y0_q16) * inv_q16).clamp(0.0, 1.0);
    let x1 = (f64::from(b.x1_q16) * inv_q16).clamp(0.0, 1.0);
    let y1 = (f64::from(b.y1_q16) * inv_q16).clamp(0.0, 1.0);
    if x1 <= x0 + 1e-4 || y1 <= y0 + 1e-4 {
        return Err(Core3SeqlockFallback::InvalidOrLowConfidence);
    }
    let (kind, ay_frac) = if b.cls == 0 {
        (SubjectKind::Head, 0.42)
    } else {
        (SubjectKind::Person, 0.24)
    };
    Ok(SubjectPrior {
        kind,
        bbox_norm: [x0, y0, x1, y1],
        anchor_norm: [0.5 * (x0 + x1), y0 + ay_frac * (y1 - y0)],
        confidence: (f64::from(b.score_q15) * inv_q15).clamp(0.0, 1.0),
        roi_bbox_norm,
    })
}

/// Full 49-tap (`shift ∈ -24..=+24`, center tap `24` = zero lag) observable `ZafCorrelation`
/// profile accumulated from `stacked_slots = min(target, valid_ring_slots)` (`1..=8`, non-stalling)
/// compatible stationary `ZafWaveData` raw-strip slots (zero ground-truth or hidden tolerance fields).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ZafCorrProfile49 {
    /// Fixed nominal defocus spacing between adjacent taps (`µm`; center tap `24` is `0.0 µm`).
    pub lag_step_um: f32,
    /// Normalized correlation response across shifts `-24..=+24` in `[-1.0, 1.0]` (higher = better
    /// match; affine-inverted counterpart of the 49-entry `u32` `ZafCorrelation` SAD profile).
    #[serde(with = "serde_taps_49")]
    pub taps: [f32; GR4_ZAF_CORR_TAPS],
    /// Bitmask of valid populated taps (`bit i` set iff `taps[i]` is inside correlation coverage).
    pub valid_mask: u64,
    /// Number of compatible stationary `ZafWaveData` ring slots currently valid (`0..=8`).
    pub valid_ring_slots: u8,
    /// Number of ring slots coadded into this profile (`1..=8`, `<= valid_ring_slots`).
    pub stacked_slots: u8,
    /// Observable off-peak tap noise std-dev estimate in ZNCC units (`> 0`).
    pub tap_noise_sigma: f32,
    /// Left/right strip brightness asymmetry `|L - R| / (L + R)` in `[0.0, 1.0]`.
    pub lr_asymmetry: f32,
    /// Fraction of saturated/clipped PDAF strip samples in `[0.0, 1.0]`.
    pub sat_fraction: f32,
    /// Ratio of strongest non-adjacent secondary local maximum (`|Δtap| >= 2`) to primary peak.
    pub secondary_peak_ratio: f32,
    /// Pooled raw-strip normalized contrast SNR across coadded slots & unclipped in-PDAF zones.
    pub pooled_contrast: f32,
    /// Sub-tap parabolic argmax defocus (`µm`, relative to current lens pose) of coadded `taps`.
    pub pooled_defocus_um: f32,
    /// Observable-only 1-sigma uncertainty (`µm`) of `pooled_defocus_um` (`999.0` if at boundary).
    pub pooled_sigma_um: f32,
    /// Elapsed time (`ms`) from mean exposure midpoint of the coadded ring slots to frame delivery.
    pub effective_age_ms: f32,
    /// Per-tile coadded sub-pixel defocus (`µm`, 3x3 ROI; `0.0` if tile invalid/out of coverage),
    /// preserving spatial foreground-vs-background depth clusters under multi-frame raw coadding.
    pub tile_defocus_um: [f32; 9],
    /// Per-tile coadded raw-strip contrast SNR (`>= 0.0`; `0.0` if invalid/out of coverage).
    pub tile_contrast: [f32; 9],
    /// Per-tile coadded peak-to-second-peak uniqueness ratio in `[0.0, 1.0]`.
    pub tile_pkr: [f32; 9],
}

mod serde_taps_49 {
    use super::GR4_ZAF_CORR_TAPS;
    use core::fmt;
    use serde::de::{Error, SeqAccess, Visitor};
    use serde::ser::SerializeTuple;
    use serde::{Deserializer, Serializer};

    pub fn serialize<S: Serializer>(
        taps: &[f32; GR4_ZAF_CORR_TAPS],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut tup = serializer.serialize_tuple(GR4_ZAF_CORR_TAPS)?;
        for v in taps {
            tup.serialize_element(v)?;
        }
        tup.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<[f32; GR4_ZAF_CORR_TAPS], D::Error> {
        struct TapsVisitor;
        impl<'de> Visitor<'de> for TapsVisitor {
            type Value = [f32; GR4_ZAF_CORR_TAPS];
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("49-element f32 correlation tap array")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = [0.0f32; GR4_ZAF_CORR_TAPS];
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = seq
                        .next_element()?
                        .ok_or_else(|| A::Error::invalid_length(i, &self))?;
                }
                Ok(out)
            }
        }
        deserializer.deserialize_tuple(GR4_ZAF_CORR_TAPS, TapsVisitor)
    }
}

// =============================================================================
// Extensible `#![no_std]` GR IV multi-rate observation & controller seam
// =============================================================================

/// Alias for the optional 0-ms asynchronous Core 3 vision subject-detection prior
/// (strictly pixel-derived; zero ground-truth fields).
pub type SubjectPrior = SubjectHint;

/// Compact fixed-capacity 1D phase-correlation curve window exposed in [`AfFrameObs`] so future
/// multi-frame raw correlation stacking & Bayesian SPRT controllers plug in without trait edits.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PdafCorrCurve {
    /// Defocus coordinate (µm, relative to current lens position) of the center bin (`bins[7]`).
    pub center_lag_um: f32,
    /// Uniform lag spacing between adjacent bins (µm).
    pub lag_step_um: f32,
    /// Normalized correlation response in `[-1.0, 1.0]` across centered lags (higher = better).
    pub zncc_bins: [f32; PDAF_CORR_CURVE_BINS],
    /// Ratio of best secondary local peak to primary peak in `[0.0, 1.0]` (`1.0` = ambiguous).
    pub secondary_peak_ratio: f32,
    /// Number of active bins populated (`0..=PDAF_CORR_CURVE_BINS`).
    pub valid_bins: u8,
}

/// Maximum raw `ZafWaveData` horizontal strip width (native pixels; `PatchGeometry` default `116`).
pub const GR4_ZAF_RAW_MAX_W: usize = 128;
/// Maximum raw `ZafWaveData` active PDAF rows (`3` tile-rows × `3` rows/tile = `9`).
pub const GR4_ZAF_RAW_MAX_ROWS: usize = 9;
/// Total flattened sample capacity per L/R buffer (`9 * 128 = 1,152`).
pub const GR4_ZAF_RAW_CAP: usize = GR4_ZAF_RAW_MAX_ROWS * GR4_ZAF_RAW_MAX_W;
/// Fixed `u16` black-level pedestal mapping signed black-subtracted ADC `[-0.5, 1.0]` into
/// `[0, 49,152]` so dark negative read-noise tails stay unclipped before multi-frame coadding.
pub const GR4_ZAF_U16_PEDESTAL: i32 = 16_384;
/// Fixed `u16` full-scale gain (`32,768` LSB per `1.0` normalized ADC unit).
pub const GR4_ZAF_U16_SCALE: i32 = 32_768;
/// Observable single-frame `u16` specular saturation code `encode_zaf_strip_u16(0.98) = 48,497`.
pub const GR4_ZAF_U16_CLIP: u16 = 48_497;

/// Quantizes a normalized black-subtracted ADC sample `[-0.5, 1.0]` into a raw `ZafWaveData` `u16`
/// (`0.98 -> 48,497 = GR4_ZAF_U16_CLIP`, `0.0 -> 16,384`, `-0.5 -> 0`, `1.0 -> 49,152`).
#[inline]
pub fn encode_zaf_strip_u16(v: f32) -> u16 {
    if !v.is_finite() {
        return GR4_ZAF_U16_PEDESTAL as u16;
    }
    let scaled = f64::from(v) * f64::from(GR4_ZAF_U16_SCALE) + f64::from(GR4_ZAF_U16_PEDESTAL);
    let q = if scaled >= 0.0 {
        (scaled + 0.5) as i64
    } else {
        0
    };
    q.clamp(0, 65_535) as u16
}

/// Strictly camera-observable `K <= 8` coherently-accumulated `u16` L/R `ZafWaveData` strip buffer
/// (`H1` `0x536402fc` 8-slot circular ring, `#![no_std]`, zero-`alloc`, FFI-safe `#[repr(C)]`).
///
/// Active sample `(row, x)` (`row < 3 * rpt_full`, `x < strip_w`) sits at `row * strip_w + x` and
/// equals the exact integer sum of `stack_n` (`1..=8`) quantized `u16` exposures from compatible
/// stationary ring slots (`<= 8 * 65,535 = 524,280`). Bit `x & 31` of `left_clip[row][x >> 5]` /
/// `right_clip[row][x >> 5]` is `1` iff any stacked slot reached `clip_u16` (`48,497`). Contains
/// zero ground-truth depth, true focal plane, or hidden plant-tolerance fields.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gr4ZafRawStrips {
    pub left_sum: [u32; GR4_ZAF_RAW_CAP],
    pub right_sum: [u32; GR4_ZAF_RAW_CAP],
    pub left_clip: [[u32; 4]; GR4_ZAF_RAW_MAX_ROWS],
    pub right_clip: [[u32; 4]; GR4_ZAF_RAW_MAX_ROWS],
    /// Nominal `K_pd` lag-to-defocus scale (`µm/px`) in `Q6` (`1/64 µm` LSB; `24.81 -> 1,588`).
    pub k_pd_q6: u16,
    /// Per-frame `u16` specular saturation code (`GR4_ZAF_U16_CLIP = 48,497`).
    pub clip_u16: u16,
    /// Effective integration-to-delivery mean age across stacked slots (`0.25 ms` `Q2` ticks).
    pub effective_age_q2: u16,
    /// `9`-bit row-major bitmask of ROI tiles inside the physical `IMX571_PDAF` rectangle.
    pub in_box_mask: u16,
    pub strip_w: u8,
    pub roi_w: u8,
    pub half_lag_pad: u8,
    /// Maximum symmetric lag (`<= 24` -> `49` taps).
    pub max_lag: u8,
    pub rpt_full: u8,
    pub rpt_active: u8,
    /// Total raw `u16` frame exposures summed (`1..=8`, `sum(coadd)` across `stacked_slots`).
    pub stack_n: u8,
    /// Ring slots summed (`1..=8`).
    pub stacked_slots: u8,
    /// Total compatible stationary slots currently resident in the 8-slot ring (`1..=8`).
    pub valid_ring_slots: u8,
    /// Observable clipped-sample fraction across active in-box tiles in `Q8` (`0..=255`).
    pub sat_q8: u8,
    pub _pad: [u8; 2],
}

impl Gr4ZafRawStrips {
    /// Empty zero-initialized raw-strip record (`in_box_mask = 0`, `stack_n = 0`).
    pub const EMPTY: Self = Self {
        left_sum: [0; GR4_ZAF_RAW_CAP],
        right_sum: [0; GR4_ZAF_RAW_CAP],
        left_clip: [[0; 4]; GR4_ZAF_RAW_MAX_ROWS],
        right_clip: [[0; 4]; GR4_ZAF_RAW_MAX_ROWS],
        k_pd_q6: 1_588,
        clip_u16: GR4_ZAF_U16_CLIP,
        effective_age_q2: 0,
        in_box_mask: 0,
        strip_w: 0,
        roi_w: 0,
        half_lag_pad: 0,
        max_lag: 24,
        rpt_full: 0,
        rpt_active: 0,
        stack_n: 0,
        stacked_slots: 0,
        valid_ring_slots: 0,
        sat_q8: 0,
        _pad: [0; 2],
    };

    /// Marks `left_clip[row]` bit `x` (`row < 9`, `x < 128`).
    #[inline]
    pub fn set_left_clip(&mut self, row: usize, x: usize) {
        if row < GR4_ZAF_RAW_MAX_ROWS && x < GR4_ZAF_RAW_MAX_W {
            self.left_clip[row][x >> 5] |= 1u32 << (x & 31);
        }
    }

    /// Marks `right_clip[row]` bit `x` (`row < 9`, `x < 128`).
    #[inline]
    pub fn set_right_clip(&mut self, row: usize, x: usize) {
        if row < GR4_ZAF_RAW_MAX_ROWS && x < GR4_ZAF_RAW_MAX_W {
            self.right_clip[row][x >> 5] |= 1u32 << (x & 31);
        }
    }
}

/// Complete observable per-VD frame delivered to a [`Gr4AfController`].
///
/// Contains strictly camera-observable data (zero true focal plane, unit tolerance, depth, or
/// split metadata) and exposes every slot required by both Day-0 and M2C controllers.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AfFrameObs {
    /// Core zone-PDAF + H/V & 3x3 CDAF + gyro + AE + open-loop motor observation.
    pub obs: AfObservation,
    /// Active IMX571 sensor readout mode that produced this frame.
    pub sensor_mode: Gr4SensorMode,
    /// Active `SetSVR` vertical stretch multiplier (`0, 1, 3, 7`).
    pub svr: u8,
    /// Whether `PDSP` -> `ZafProcess` phase samples were delivered on this frame.
    pub pdaf_enabled: bool,
    /// `true` iff this frame came from the pre-S1 idle LiveView `m_AFCAHold` ring buffer.
    pub is_pre_s1_cached: bool,
    /// Time elapsed from the exposure midpoint of this frame to the delivery instant (ms):
    /// `u + 0.5 * T_exp` for the pre-S1 cached frame at `t = 0`, `0.5 * T_exp` for live VD frames.
    pub frame_age_ms: f64,
    /// Aperture f-number during AF readout (`2.8` wide-open AF on GR IV).
    pub af_aperture_f: f64,
    /// User-selected capture aperture f-number (`2.8..=16.0`) for aperture-aware stopping.
    pub shooting_aperture_f: f64,
    /// Open-loop axial focus slew blur integrated over `exposure_us` (`µm`; `0.0` if stationary).
    pub in_motion_blur_um: f64,
    /// Open-loop signed lens stepping rate during exposure (pulses/s; `0.0` if stationary).
    pub lens_velocity_pps: f64,
    /// Current 4-rate Q13 AE gain table `[SM=26, SM=23, SM=21, SM=20]` (`8192 = 1.0x`).
    pub caf_gain_q13: [u32; 4],
    /// Optional compact 1D phase-correlation curve window + secondary-peak ratio.
    pub corr_curve: Option<PdafCorrCurve>,
    /// Optional full 49-tap `ZafCorrelation` curve + `1..=8`-slot `ZafWaveData` raw-strip coadd.
    #[serde(default)]
    pub zaf_profile: Option<ZafCorrProfile49>,
    /// Optional strictly observable `K <= 8` quantized `u16` L/R `ZafWaveData` raw-strip coadd
    /// (`H1` `0x536402fc`, populated when [`Gr4AfController::uses_zaf_raw_strips`] is `true`).
    #[serde(skip)]
    pub zaf_raw: Option<alloc::boxed::Box<Gr4ZafRawStrips>>,
    /// Optional 0-ms async Core 3 subject-detection prior (mirrors `obs.subject_hint`).
    pub subject_prior: Option<SubjectPrior>,
}

#[cfg(feature = "alloc")]
impl AfFrameObs {
    /// Gyro angular speed `hypot(yaw, pitch)` in rad/s during this frame's exposure.
    pub fn gyro_omega_rad_s(&self) -> f64 {
        self.obs.gyro_rad_s[0].hypot(self.obs.gyro_rad_s[1])
    }

    /// Active [`SensorModeRequest`] that produced this frame.
    pub const fn active_mode(&self) -> SensorModeRequest {
        SensorModeRequest::new(self.sensor_mode, self.svr)
    }
}

/// Optional pre-S1 background motor move command (for opt-in M2C pre-S1 tracking; energy tracked
/// separately in `extra_mwh_per_shot`). All Day-0 controllers return `None`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreS1MotorCmd {
    /// Optional canonical `Near`-flank pullback pulse executed (and billed at `1.0 W` + duty)
    /// immediately before `target_pulse` so unit backlash `±4p` cancels before `t_S1 = 0`.
    pub via_pulse: Option<i32>,
    pub target_pulse: i32,
    pub max_pps: u16,
}

/// Multi-rate motor + sensor scheduling command returned by a [`Gr4AfController`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Gr4AfCommand {
    /// Hold lens stationary, optionally switch sensor mode (paying `1.0 * T_VD(new)` mask), and
    /// read `coadd_frames` (`1..=8`) frames. At `t = 0` (`on_s1`), `discard_inflight == true`
    /// syncs to the next LV VD (`T_LV - u`) and then integrates a fresh post-S1 VD (matching
    /// stock GR IV `v1.21` and rejecting panned in-flight exposures), whereas `false` consumes
    /// the in-flight LV frame completing at `t = T_LV - u` when no mode switch is requested.
    WaitFrames {
        mode_req: Option<SensorModeRequest>,
        coadd_frames: u8,
        discard_inflight: bool,
    },
    /// Drive motor to `target_pulse` at up to `max_pps` while overlapping any requested sensor
    /// mode switch (`max(motor_ms, switch_mask_ms)`), then capture 1 frame. When `in_motion_read`
    /// is `true`, the frame integrates across the final portion of a fly-by move with physical
    /// axial slew blur instead of waiting after stop.
    MoveTo {
        target_pulse: i32,
        max_pps: u16,
        flyby: bool,
        in_motion_read: bool,
        mode_req: Option<SensorModeRequest>,
    },
    /// Perform a standalone sensor mode switch (`1.0 * T_VD(mode_req)` masked VD, not overlapped
    /// with a prior slew — models stock `CafProcess` Phase 2 entry handshake), then execute
    /// `target_pulse` at `max_pps` and capture 1 frame in `mode_req`.
    SwitchThenMove {
        mode_req: SensorModeRequest,
        target_pulse: i32,
        max_pps: u16,
        flyby: bool,
    },
    /// Execute a two-leg canonical-flank move (`via_pulse` flyby -> `target_pulse` settled),
    /// overlapping any requested sensor mode switch, then capture 1 frame.
    MoveVia {
        via_pulse: i32,
        target_pulse: i32,
        max_pps: u16,
        mode_req: Option<SensorModeRequest>,
    },
    /// Execute a final 1- or 2-leg settled move (optionally followed by 1 stationary confirm VD,
    /// e.g. stock `EV -2` `SM=20 SVR=1` confirm) and terminate.
    MoveAndFinish {
        via_pulse: Option<i32>,
        target_pulse: i32,
        max_pps: u16,
        confirm_frame: bool,
        status: AfStatus,
    },
    /// Terminate the AF-S cycle immediately without moving or waiting for another VD.
    Finish(AfStatus),
}

/// Static per-shot configuration known to a GR IV controller at half-press.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Gr4ControllerContext {
    pub base: ControllerContext,
    /// Nominal infinity pulse (`GR4_INF_PULSE = -130`, inside `[-160, +400]`).
    pub inf_pulse: i32,
    /// Open-aperture AF f-number (`2.8` nominal).
    pub af_aperture_f: f64,
    /// Shooting (capture) aperture f-number (`2.8..=16.0`).
    pub shooting_aperture_f: f64,
    /// Whether the 3-site A7RTOS L1 `SM=21/23` ZAF gate unlock is active for this controller.
    pub l1_fast_pdaf_unlocked: bool,
    /// Parameterized S2 capture release overhead (ms) added to compute `s1_to_shutter_ms`.
    pub t_s2_capture_overhead_ms: f64,
}

impl Gr4ControllerContext {
    pub fn default_gr4(shooting_aperture_f: f64, t_s2_capture_overhead_ms: f64) -> Self {
        let spec = CameraModel::Kb636.spec();
        let ap = shooting_aperture_f.clamp(2.8, 16.0);
        Self {
            base: ControllerContext {
                spec,
                um_per_pulse: GR4_UM_PER_PULSE,
                aperture_f: ap,
                snap_distance_m: 2.0,
                macro_mode: false,
                shutter_lag_ms: t_s2_capture_overhead_ms,
            },
            inf_pulse: GR4_INF_PULSE,
            af_aperture_f: spec.optics.max_aperture_f,
            shooting_aperture_f: ap,
            l1_fast_pdaf_unlocked: false,
            t_s2_capture_overhead_ms,
        }
    }
}

/// Pluggable `#![no_std]` Ricoh GR IV (`KB636`, `v1.21`) multi-rate AF controller seam.
#[cfg(feature = "alloc")]
pub trait Gr4AfController {
    /// Stable controller identifier.
    fn name(&self) -> &str;

    /// Whether this controller installs the 3-site A7RTOS L1 patch unlocking `SM=21/23` ZAF.
    fn supports_l1_fast_pdaf(&self) -> bool {
        false
    }

    /// Maximum `ZafWaveData` raw-strip ring slots (`1..=8`) to coadd per stationary ZAF read
    /// (clamped non-stallingly to `min(cap, valid_ring_slots)`). Stock and Day-0 use `1`.
    fn zaf_wave_stack_cap(&self) -> u8 {
        1
    }

    /// Whether this controller consumes raw quantized `u16` L/R `ZafWaveData` ring strips (`+F7`
    /// multi-scale raw pyramid; `false` on Stock, Day-0, and `F1..=F6` for exact baseline parity).
    fn uses_zaf_raw_strips(&self) -> bool {
        false
    }

    /// Whether this controller enables the S2-held direct `SM=26/23/21/20 -> still` handoff with
    /// synthetic `LiveViewControl` ACK (skipping stock's mandatory `SwitchLiveView(SM=9)` revert).
    fn supports_direct_s2_handoff(&self) -> bool {
        false
    }

    /// Whether this controller consumes async Core 3 `0x50ac0100` seqlock `SubjectPrior` records
    /// (`false` on stock GR IV `v1.21`, Day-0 `L0..L4`, and `F1..F4` so baselines stay unmutated).
    fn uses_core3_subject_prior(&self) -> bool {
        false
    }

    /// Whether this controller enables opt-in gyro-gated `SetFocusCtrlMode(0)` pre-S1 tracking
    /// (`<= 2.5%` rolling coil duty, accounted strictly on a separate non-zero-mWh frontier).
    fn supports_pre_s1_mode0(&self) -> bool {
        false
    }

    /// Resets per-trial controller state before pre-S1 LiveView frames are delivered.
    fn reset(&mut self, ctx: &Gr4ControllerContext);

    /// Observes a pre-S1 idle LiveView frame (`timestamp_ms < 0`). Returning `Some(cmd)` drives
    /// the focus motor prior to S1 and accrues `extra_mwh_per_shot`; default is passive `None`.
    fn observe_pre_s1(&mut self, _obs: &AfFrameObs) -> Option<PreS1MotorCmd> {
        None
    }

    /// Invoked at `t = 0.0 ms` (S1 half-press) with the latest completed pre-S1 `m_AFCAHold`
    /// frame (if any). Returns the initial post-S1 wait or immediate slew command.
    fn on_s1(&mut self, cached_lv: Option<&AfFrameObs>) -> Gr4AfCommand;

    /// Consumes a completed post-S1 VD observation and returns the next command.
    fn step(&mut self, obs: &AfFrameObs) -> Gr4AfCommand;
}
