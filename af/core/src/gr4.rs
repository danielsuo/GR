//! Clean-room `#![no_std]` Ricoh GR IV (`KB636`, firmware `v1.21`, Sony IMX571 25.7 MP BSI,
//! `f = 18.3 mm` `f/2.8..f/16`) multi-rate sensor readout table, Q13 retail EV mode ladder,
//! IMX571 PDAF photon-budget model, and extensible `AfFrameObs -> Gr4AfCommand` controller seam.
//!
//! Zero dependency on `sim/*`: controllers observe strictly noisy pixel/phase/contrast/gyro/AE
//! telemetry and open-loop motor state — never hidden true focal plane, unit tolerances, scene
//! depth, or dataset split.

#[cfg(not(feature = "std"))]
use crate::math::FloatExt;
use crate::types::{AfObservation, AfStatus, ControllerContext, SubjectHint};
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
    let ramp_ms = GR4_RAMP_MS * ((v - v_pull) / (v_max - v_pull));
    let ramped_ms = dp / v + ramp_ms;
    let pull_ms = dp / v_pull;
    if ramped_ms <= pull_ms {
        (ramped_ms, clamped)
    } else {
        (pull_ms, GR4_CAF_SCAN_PPS)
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

/// Complete observable per-VD frame delivered to a [`Gr4AfController`].
///
/// Contains strictly camera-observable data (zero true focal plane, unit tolerance, depth, or
/// split metadata) and exposes every slot required by both Day-0 and M2C controllers.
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
    /// Optional 0-ms async Core 3 subject-detection prior (mirrors `obs.subject_hint`).
    pub subject_prior: Option<SubjectPrior>,
}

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
pub trait Gr4AfController {
    /// Stable controller identifier.
    fn name(&self) -> &str;

    /// Whether this controller installs the 3-site A7RTOS L1 patch unlocking `SM=21/23` ZAF.
    fn supports_l1_fast_pdaf(&self) -> bool {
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
