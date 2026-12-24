use core::fmt;
use serde::{Deserialize, Serialize};

/// Normalized sensor horizontal coordinate scale used by `ZafOperationConfig` (`0x2d0000`).
pub const ZAF_NORM_X: u32 = 2_949_120;
/// Normalized sensor vertical coordinate scale used by `ZafOperationConfig` (`0x1e0000`).
pub const ZAF_NORM_Y: u32 = 1_966_080;
/// Number of live-view CAF frame-rate/mode rows (`[High0, High1, Mid, Low, SuperLow0, SuperLow1]`).
pub const CAF_TIER_COUNT: usize = 6;
/// Standard APS-C circle of confusion diameter in micrometers (used alongside pixel-critical CoC).
pub const STANDARD_APSC_COC_UM: f64 = 19.0;

/// Supported Ricoh GR camera models sharing the Socionext Milbeaut SC2000A (M10V) platform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraModel {
    /// Ricoh GR III (18.3 mm f/2.8, internal project `KB588`, firmware v2.21).
    Kb588,
    /// Ricoh GR IIIx (26.1 mm f/2.8, internal project `KB609`, firmware v1.71).
    Kb609,
    /// Ricoh GR IV (18.3 mm f/2.8, internal project `KB636`, firmware v1.21).
    Kb636,
}

impl CameraModel {
    pub const ALL: [Self; 3] = [Self::Kb588, Self::Kb609, Self::Kb636];

    pub const fn code(self) -> &'static str {
        match self {
            Self::Kb588 => "KB588",
            Self::Kb609 => "KB609",
            Self::Kb636 => "KB636",
        }
    }

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Kb588 => "GR III",
            Self::Kb609 => "GR IIIx",
            Self::Kb636 => "GR IV",
        }
    }

    pub const fn model_id(self) -> u16 {
        match self {
            Self::Kb588 => 588, // 0x024c
            Self::Kb609 => 609, // 0x0261
            Self::Kb636 => 636, // 0x027c
        }
    }

    /// Column index inside GR IV's 4-column `CafProjectDependData` and `ZafOperationConfig` tables.
    pub const fn gr4_caf_zaf_col(self) -> usize {
        match self {
            Self::Kb588 => 0,
            Self::Kb609 => 1,
            Self::Kb636 => 2,
        }
    }

    /// Column index inside GR IV's 4-column `LensFocusControl` tables (note KB609/KB588 swap).
    pub const fn gr4_lens_col(self) -> usize {
        match self {
            Self::Kb609 => 0,
            Self::Kb588 => 1,
            Self::Kb636 => 2,
        }
    }

    pub const fn manifest(self) -> FirmwareManifest {
        match self {
            Self::Kb588 => FirmwareManifest {
                model: Self::Kb588,
                version: "2.21",
                unpacked_filename: "gr3_full.bin",
                unpacked_len: 59_836_420,
                unpacked_sha256: "aed094bf84870155bbc25e3151e042f50f37e6c1deec26532c98f39570c2ee5f",
                rtos_payload_offset: 0x0001_0870,
                rtos_payload_len: 0x010b_e940,
                expected_partition_count: 14,
                expected_res_entries: 37,
                has_fdrvpara: true,
            },
            Self::Kb609 => FirmwareManifest {
                model: Self::Kb609,
                version: "1.71",
                unpacked_filename: "gr3x_full.bin",
                unpacked_len: 59_836_420,
                unpacked_sha256: "3d91125318fb3c1dd19012292dd99b5053139302b05f1d9d1bfe22d620e046ac",
                rtos_payload_offset: 0x0001_0870,
                rtos_payload_len: 0x010b_e940,
                expected_partition_count: 14,
                expected_res_entries: 37,
                has_fdrvpara: true,
            },
            Self::Kb636 => FirmwareManifest {
                model: Self::Kb636,
                version: "1.21",
                unpacked_filename: "gr4_full.bin",
                unpacked_len: 69_638_884,
                unpacked_sha256: "38352e38a626e14f599cb3df740b115b515a05a3c6bf45de55fb70b06bdd0bdf",
                rtos_payload_offset: 0x0001_7d28,
                rtos_payload_len: 0x0140_ce00,
                expected_partition_count: 13,
                expected_res_entries: 31,
                has_fdrvpara: false,
            },
        }
    }

    /// Clean-room documented hardware & AF parameter spec (verified against stock
    /// firmware tables in `tests/fw_binary.rs`; usable offline without any binary).
    pub const fn spec(self) -> CameraSpec {
        match self {
            Self::Kb588 => CameraSpec {
                model: Self::Kb588,
                optics: OpticsSpec {
                    focal_length_mm: 18.3,
                    max_aperture_f: 2.8,
                    sensor_width_mm: 23.5,
                    sensor_height_mm: 15.6,
                    active_width_px: 6000,
                    active_height_px: 4000,
                    pixel_pitch_um: 3.91,
                    coc_crit_um: 8.0,
                    coc_std_um: STANDARD_APSC_COC_UM,
                    mfd_normal_m: 0.10,
                    mfd_macro_m: 0.06,
                    quantum_efficiency: 0.50,
                    read_noise_e: 1.5,
                },
                pdaf: IMX293_PDAF,
                lens: LensSpec {
                    driver: MotorDriver::Bu24026Gu,
                    max_slew_pps: 2000,
                    scan_max_pps: 1000,
                    ramp: [
                        RampStep {
                            pulses: 2,
                            pps: 500,
                        },
                        RampStep {
                            pulses: 2,
                            pps: 800,
                        },
                        RampStep {
                            pulses: 2,
                            pps: 1000,
                        },
                        RampStep {
                            pulses: 0,
                            pps: 2000,
                        },
                    ],
                    soft_min_pulse: -127,
                    soft_max_pulse: 353,
                    hard_min_pulse: -142,
                    hard_max_pulse: 363,
                    hp_pulse: -85,
                    backlash_pulses: 28,
                    settle_pulses: 10,
                    barrel_stroke_pulses: 205,
                    wobble_pulses: 8,
                    sensitivity_a: -0.35,
                    sensitivity_b: -0.30,
                },
                caf: GR3_LIVE_CAF,
                snap_presets_cm: STOCK_SNAP_PRESETS_CM,
                has_stock_sw_focus_limiter: false,
            },
            Self::Kb609 => CameraSpec {
                model: Self::Kb609,
                optics: OpticsSpec {
                    focal_length_mm: 26.1,
                    max_aperture_f: 2.8,
                    sensor_width_mm: 23.5,
                    sensor_height_mm: 15.6,
                    active_width_px: 6000,
                    active_height_px: 4000,
                    pixel_pitch_um: 3.91,
                    coc_crit_um: 8.0,
                    coc_std_um: STANDARD_APSC_COC_UM,
                    mfd_normal_m: 0.20,
                    mfd_macro_m: 0.12,
                    quantum_efficiency: 0.50,
                    read_noise_e: 1.5,
                },
                pdaf: IMX293_PDAF,
                lens: LensSpec {
                    driver: MotorDriver::Bu24026Gu,
                    max_slew_pps: 1500,
                    scan_max_pps: 1000,
                    ramp: [
                        RampStep {
                            pulses: 2,
                            pps: 500,
                        },
                        RampStep {
                            pulses: 2,
                            pps: 800,
                        },
                        RampStep {
                            pulses: 2,
                            pps: 1000,
                        },
                        RampStep {
                            pulses: 0,
                            pps: 1500,
                        },
                    ],
                    soft_min_pulse: -100,
                    soft_max_pulse: 359,
                    hard_min_pulse: -110,
                    hard_max_pulse: 369,
                    hp_pulse: -58,
                    backlash_pulses: 28,
                    settle_pulses: 10,
                    barrel_stroke_pulses: 205,
                    wobble_pulses: 10,
                    sensitivity_a: -0.324,
                    sensitivity_b: -0.26,
                },
                caf: GR3_LIVE_CAF,
                snap_presets_cm: STOCK_SNAP_PRESETS_CM,
                has_stock_sw_focus_limiter: false,
            },
            Self::Kb636 => CameraSpec {
                model: Self::Kb636,
                optics: OpticsSpec {
                    focal_length_mm: 18.3,
                    max_aperture_f: 2.8,
                    sensor_width_mm: 23.3,
                    sensor_height_mm: 15.5,
                    active_width_px: 6192,
                    active_height_px: 4128,
                    pixel_pitch_um: 3.76,
                    coc_crit_um: 7.5,
                    coc_std_um: STANDARD_APSC_COC_UM,
                    mfd_normal_m: 0.10,
                    mfd_macro_m: 0.06,
                    quantum_efficiency: 0.65,
                    read_noise_e: 1.1,
                },
                pdaf: IMX571_PDAF,
                lens: LensSpec {
                    driver: MotorDriver::Bu24038Gw,
                    max_slew_pps: 2500,
                    scan_max_pps: 1500,
                    ramp: [
                        RampStep {
                            pulses: 2,
                            pps: 500,
                        },
                        RampStep {
                            pulses: 2,
                            pps: 800,
                        },
                        RampStep {
                            pulses: 2,
                            pps: 1000,
                        },
                        RampStep {
                            pulses: 0,
                            pps: 2500,
                        },
                    ],
                    soft_min_pulse: -160,
                    soft_max_pulse: 400,
                    hard_min_pulse: -176,
                    hard_max_pulse: 416,
                    hp_pulse: -83,
                    backlash_pulses: 10,
                    settle_pulses: 5,
                    barrel_stroke_pulses: 181,
                    wobble_pulses: 8,
                    sensitivity_a: -0.119,
                    sensitivity_b: -0.128,
                },
                caf: GR4_LIVE_CAF,
                snap_presets_cm: STOCK_SNAP_PRESETS_CM,
                has_stock_sw_focus_limiter: true,
            },
        }
    }
}

impl fmt::Display for CameraModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({})", self.code(), self.display_name())
    }
}

/// Verified metadata for a stock unpacked firmware image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct FirmwareManifest {
    pub model: CameraModel,
    pub version: &'static str,
    pub unpacked_filename: &'static str,
    pub unpacked_len: usize,
    pub unpacked_sha256: &'static str,
    pub rtos_payload_offset: usize,
    pub rtos_payload_len: usize,
    pub expected_partition_count: usize,
    pub expected_res_entries: u32,
    pub has_fdrvpara: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SensorKind {
    /// Sony IMX293 24.2 MP FSI APS-C (sparse 1D horizontal masked-pixel PDAF).
    Imx293Fsi,
    /// Sony IMX571 25.7 MP BSI APS-C (sparse 1D horizontal masked-pixel PDAF).
    Imx571Bsi,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MotorDriver {
    /// Rohm BU24026GU stepping/DC motor driver (GR III / GR IIIx).
    Bu24026Gu,
    /// Rohm BU24038GW focus stepping motor driver alongside BU24026GU (GR IV).
    Bu24038Gw,
}

/// Thin-lens and sensor optical parameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OpticsSpec {
    pub focal_length_mm: f64,
    pub max_aperture_f: f64,
    pub sensor_width_mm: f64,
    pub sensor_height_mm: f64,
    pub active_width_px: u32,
    pub active_height_px: u32,
    pub pixel_pitch_um: f64,
    /// Pixel-critical CoC diameter (`8.0 µm` GR III/IIIx, `7.5 µm` GR IV).
    pub coc_crit_um: f64,
    /// Standard APS-C CoC diameter (`19.0 µm`).
    pub coc_std_um: f64,
    pub mfd_normal_m: f64,
    pub mfd_macro_m: f64,
    pub quantum_efficiency: f64,
    pub read_noise_e: f64,
}

impl OpticsSpec {
    /// Thin-lens image-plane extension from infinity in micrometers: `f^2 / (s - f)`.
    pub fn extension_um(&self, distance_m: f64) -> f64 {
        if !distance_m.is_finite() {
            return 0.0;
        }
        let s_mm = distance_m * 1000.0;
        let denom = (s_mm - self.focal_length_mm).max(1e-3);
        (self.focal_length_mm * self.focal_length_mm / denom) * 1000.0
    }

    /// Half depth-of-focus `δz' = N * c` in micrometers for the given aperture and CoC diameter.
    pub fn half_dof_um(&self, aperture_f: f64, coc_um: f64) -> f64 {
        aperture_f * coc_um
    }

    /// Hyperfocal distance `H = f^2 / (N * c) + f` in meters.
    pub fn hyperfocal_m(&self, aperture_f: f64, coc_um: f64) -> f64 {
        let c_mm = coc_um / 1000.0;
        (self.focal_length_mm * self.focal_length_mm / (aperture_f * c_mm) + self.focal_length_mm)
            / 1000.0
    }

    /// Focal-plane angular scale in pixels per radian (`f / p`).
    pub fn px_per_rad(&self) -> f64 {
        (self.focal_length_mm * 1000.0) / self.pixel_pitch_um
    }

    /// Normal-mode image-plane stroke from infinity to `mfd_normal_m` in micrometers.
    pub fn normal_stroke_um(&self) -> f64 {
        self.extension_um(self.mfd_normal_m)
    }
}

/// On-sensor 1D horizontal masked-pixel PDAF geometry and correlation gates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PdafSpec {
    pub sensor: SensorKind,
    pub x0_norm: u32,
    pub x1_norm: u32,
    pub y0_norm: u32,
    pub y_last_norm: u32,
    pub pairs_per_row: u32,
    pub rows: u32,
    pub logical_cols: u32,
    pub shading_mode: u8,
    /// `ZafCorrelation` primary contrast gate numerator (`480 / 69`).
    pub corr_gate_num_primary: u16,
    /// `ZafCorrelation` secondary contrast gate numerator (`600 / 69`).
    pub corr_gate_num_secondary: u16,
    /// `ZafCorrelation` contrast gate denominator (`69`).
    pub corr_gate_den: u16,
    /// `ZafDefocus` normal-mode polynomial `[c0, c1, c2]`.
    pub defocus_poly_normal: [f32; 3],
    /// `ZafDefocus` macro-mode polynomial `[c0, c1, c2]`.
    pub defocus_poly_macro: [f32; 3],
    /// Both IMX293 and IMX571 on GR III/IIIx/IV measure 1D horizontal disparity only.
    pub horizontal_disparity_only: bool,
}

impl PdafSpec {
    pub const fn total_pairs(&self) -> u32 {
        self.pairs_per_row * self.rows
    }

    pub fn width_fraction(&self) -> f64 {
        f64::from(self.x1_norm - self.x0_norm) / f64::from(ZAF_NORM_X)
    }

    pub fn height_fraction(&self) -> f64 {
        f64::from(self.y_last_norm - self.y0_norm) / f64::from(ZAF_NORM_Y)
    }

    /// Center-to-center PDAF frame area coverage fraction (`0.2635` IMX293, `0.6253` IMX571).
    pub fn area_fraction(&self) -> f64 {
        self.width_fraction() * self.height_fraction()
    }

    /// Returns whether a normalized frame coordinate `(nx, ny)` in `[0, 1]^2` lies inside the
    /// center-to-center PDAF span.
    pub fn contains_normalized(&self, nx: f64, ny: f64) -> bool {
        let x0 = f64::from(self.x0_norm) / f64::from(ZAF_NORM_X);
        let x1 = f64::from(self.x1_norm) / f64::from(ZAF_NORM_X);
        let y0 = f64::from(self.y0_norm) / f64::from(ZAF_NORM_Y);
        let y1 = f64::from(self.y_last_norm) / f64::from(ZAF_NORM_Y);
        (x0..=x1).contains(&nx) && (y0..=y1).contains(&ny)
    }
}

/// One stage of the stepping-motor acceleration ramp (`pulses == 0` denotes cruise stage).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RampStep {
    pub pulses: u16,
    pub pps: u16,
}

/// Verified focus actuator and mechanical safety bounds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LensSpec {
    pub driver: MotorDriver,
    pub max_slew_pps: u16,
    pub scan_max_pps: u16,
    pub ramp: [RampStep; 4],
    pub soft_min_pulse: i16,
    pub soft_max_pulse: i16,
    pub hard_min_pulse: i16,
    pub hard_max_pulse: i16,
    pub hp_pulse: i16,
    /// Verified lash parameter (`0x54213688`: 28 GR III/IIIx, 10 GR IV).
    pub backlash_pulses: u16,
    /// Focus decel/settle step (`0x542136e8`: 10 GR III/IIIx, 5 GR IV).
    pub settle_pulses: u16,
    /// Barrel retract stroke (`0x542136b0`: 205 GR III/IIIx, 181 GR IV).
    pub barrel_stroke_pulses: u16,
    /// CDAF wobble amplitude (`0x53ee0fd0`: 8 GR III, 10 GR IIIx, 8 GR IV).
    pub wobble_pulses: u16,
    /// Primary focus sensitivity float (`0x5421375c`).
    pub sensitivity_a: f32,
    /// Secondary focus sensitivity float (`0x542136c8`).
    pub sensitivity_b: f32,
}

impl LensSpec {
    /// Clamps a requested pulse target strictly inside stock soft travel limits.
    pub fn clamp_pulse(&self, pulse: i32) -> i32 {
        pulse.clamp(
            i32::from(self.soft_min_pulse),
            i32::from(self.soft_max_pulse),
        )
    }

    /// Clamps a requested stepping rate to `[1, max_slew_pps]`.
    pub fn clamp_pps(&self, pps: u16) -> u16 {
        pps.clamp(1, self.max_slew_pps)
    }
}

/// Six-row live-view CAF parameter table (`[High0, High1, Mid, Low, SuperLow0, SuperLow1]`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CafTable {
    pub confirm_steps: [u32; CAF_TIER_COUNT],
    pub contrast_thr: [f32; CAF_TIER_COUNT],
    pub defoc_cap: [f32; CAF_TIER_COUNT],
    pub noise_base: [f32; CAF_TIER_COUNT],
    pub noise_slope: [f32; CAF_TIER_COUNT],
    pub curve_slope: [f32; CAF_TIER_COUNT],
    pub curve_offset: [f32; CAF_TIER_COUNT],
}

/// Complete clean-room camera specification combining optics, PDAF, lens, and CAF parameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CameraSpec {
    pub model: CameraModel,
    pub optics: OpticsSpec,
    pub pdaf: PdafSpec,
    pub lens: LensSpec,
    pub caf: CafTable,
    pub snap_presets_cm: [u32; 8],
    pub has_stock_sw_focus_limiter: bool,
}

impl CameraSpec {
    /// Nominal linear image-plane pitch (µm/pulse) mapping `[0, soft_max_pulse]` onto the
    /// normal-mode optical stroke `[0, normal_stroke_um]`. Real-camera calibration overrides
    /// this via `DngBracketSweep` / `AfTraceRecord` in `gr-sim-world`.
    pub fn nominal_um_per_pulse(&self) -> f64 {
        self.optics.normal_stroke_um() / f64::from(self.lens.soft_max_pulse)
    }
}

const IMX293_PDAF: PdafSpec = PdafSpec {
    sensor: SensorKind::Imx293Fsi,
    x0_norm: 734_822,
    x1_norm: 2_214_789,
    y0_norm: 466_944,
    y_last_norm: 1_499_136,
    pairs_per_row: 251,
    rows: 11,
    logical_cols: 16,
    shading_mode: 0,
    corr_gate_num_primary: 480,
    corr_gate_num_secondary: 600,
    corr_gate_den: 69,
    defocus_poly_normal: [1.0, 0.000_250_589, 7.520_04e-8],
    defocus_poly_macro: [1.0, 0.000_188_972, 4.564_75e-8],
    horizontal_disparity_only: true,
};

const IMX571_PDAF: PdafSpec = PdafSpec {
    sensor: SensorKind::Imx571Bsi,
    x0_norm: 180_986,
    x1_norm: 2_770_039,
    y0_norm: 284_339,
    y_last_norm: 1_684_599,
    pairs_per_row: 453,
    rows: 15,
    logical_cols: 16,
    shading_mode: 1,
    corr_gate_num_primary: 480,
    corr_gate_num_secondary: 600,
    corr_gate_den: 69,
    defocus_poly_normal: [1.0, 0.000_250_589, 7.520_04e-8],
    defocus_poly_macro: [1.0, 0.000_188_972, 4.564_75e-8],
    horizontal_disparity_only: true,
};

/// Live GR III v2.21 / GR IIIx v1.71 CAF table (`0x53c1ea08..0x53c1ecd8`, matching GR IV col 1).
const GR3_LIVE_CAF: CafTable = CafTable {
    confirm_steps: [23, 23, 15, 10, 9, 9],
    contrast_thr: [4984.0, 4984.0, 15308.0, 25632.0, 15308.0, 15308.0],
    defoc_cap: [2500.0, 2500.0, 9200.0, 14500.0, 7641.0, 4819.0],
    noise_base: [569.22, 569.22, 574.50, 597.85, 563.30, 563.30],
    noise_slope: [370.0, 370.0, 386.0, 567.0, 532.0, 532.0],
    curve_slope: [0.164, 0.164, 0.108, 0.101, 0.151, 0.097],
    curve_offset: [0.04, 0.04, 0.35, 0.38, -0.081, 0.014],
};

/// Live GR IV v1.21 CAF table (`CafProjectDependData` col 2).
const GR4_LIVE_CAF: CafTable = CafTable {
    confirm_steps: [18, 21, 14, 18, 19, 19],
    contrast_thr: [6324.0, 16740.0, 27900.0, 27900.0, 16740.0, 16740.0],
    defoc_cap: [1405.0, 3447.0, 5684.0, 4889.0, 2993.0, 1894.0],
    noise_base: [526.94, 546.43, 555.81, 578.62, 566.11, 566.11],
    noise_slope: [337.0, 350.0, 289.0, 380.0, 553.0, 553.0],
    curve_slope: [0.159, 0.158, 0.157, 0.156, 0.156, 0.101],
    curve_offset: [-0.086, 0.069, 0.246, 0.165, -0.027, -0.001],
};

const STOCK_SNAP_PRESETS_CM: [u32; 8] = [30, 100, 150, 200, 250, 350, 500, u32::MAX];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_room_specs_match_documented_geometry_and_safety_ordering() {
        let gr3 = CameraModel::Kb588.spec();
        let gr3x = CameraModel::Kb609.spec();
        let gr4 = CameraModel::Kb636.spec();

        assert_eq!(gr3.pdaf.total_pairs(), 2761);
        assert!((gr3.pdaf.area_fraction() * 100.0 - 26.35).abs() < 0.01);
        assert_eq!(gr4.pdaf.total_pairs(), 6795);
        assert!((gr4.pdaf.area_fraction() * 100.0 - 62.53).abs() < 0.01);

        assert!((gr3.optics.extension_um(0.80) - 428.4).abs() < 0.1);
        assert!((gr3.optics.normal_stroke_um() - 4099.0).abs() < 0.1);
        assert!((gr3x.optics.extension_um(0.80) - 880.2).abs() < 0.1);
        assert!((gr3x.optics.normal_stroke_um() - 3917.3).abs() < 0.1);
        assert!((gr3.optics.half_dof_um(2.8, gr3.optics.coc_crit_um) - 22.4).abs() < 1e-9);
        assert!((gr4.optics.half_dof_um(2.8, gr4.optics.coc_crit_um) - 21.0).abs() < 1e-9);

        // Peripheral point (0.15, 0.50) is outside IMX293 PDAF but inside IMX571 PDAF.
        assert!(!gr3.pdaf.contains_normalized(0.15, 0.50));
        assert!(gr4.pdaf.contains_normalized(0.15, 0.50));

        for model in CameraModel::ALL {
            let l = model.spec().lens;
            assert!(l.hard_min_pulse < l.soft_min_pulse);
            assert!(l.soft_min_pulse < l.hp_pulse);
            assert!(l.hp_pulse < 0);
            assert!(0 < l.soft_max_pulse);
            assert!(l.soft_max_pulse < l.hard_max_pulse);
            assert!(l.scan_max_pps <= l.max_slew_pps);
            assert_eq!(l.ramp[3].pps, l.max_slew_pps);
        }
    }
}
