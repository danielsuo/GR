//! Camera-agnostic body/optics/sensor profiles for `gr-af-data --camera <profile>`.
//!
//! Built-in profiles:
//! - `ricoh_gr4` (default): exact `gr-sim-camera` GR IV (`KB636` / IMX571)
//!   multi-rate plant (`Gr4MultiRatePlant`, `ZafWave2dRing`, `48,497` clip).
//! - `ricoh_gr3`: Ricoh GR III (`KB588` / IMX293, 18.3 mm f/2.8..f/16, IBIS).
//! - `ricoh_gr3x`: Ricoh GR IIIx (`KB609` / IMX293, 26.1 mm f/2.8..f/16, IBIS).
//! - `fuji_x100vi`: Fujifilm X100VI (40.2 MP `3.04 µm` X-Trans 6x6, fixed
//!   23 mm f/2..f/16, IBIS, masked PDAF).
//! - `fuji_xt30iii`: Fujifilm X-T30 III (26.1 MP `3.76 µm` X-Trans 6x6, no
//!   IBIS, interchangeable X-mount with `XC 15-45mm f/3.5-5.6 OIS` zoom).
//! - `fuji_xt30iii_xf23`: Fujifilm X-T30 III (same body, no IBIS,
//!   interchangeable X-mount with `XF 23mm f/2 R WR` prime, no OIS).
//! - `ref_ff_dualpixel`: reference 36x24 mm full-frame 50 mm f/1.8..f/16
//!   with 100% dual-pixel phase coverage.
//! - `ref_compact_cdaf`: reference 1-inch compact 8.8 mm f/1.8..f/11,
//!   CDAF-only (no phase sensor; phase strips omitted and masked out).
//!
//! Any path to a `.toml` file is also accepted and parsed strictly.

use crate::error::{DataError, DataResult};
use gr_af_core::profiles::ricoh_gr4;
use gr_fw::{CameraModel, CameraSpec, OpticsSpec, ZAF_NORM_X, ZAF_NORM_Y};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

pub const DEFAULT_CAMERA_ID: &str = "ricoh_gr4";

/// Sensor color filter array geometry (avoids Bayer-only schema assumptions).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CfaPattern {
    BayerRggb,
    BayerBggr,
    BayerGrbg,
    BayerGbrg,
    /// Fujifilm 6x6 aperiodic X-Trans CFA (20 G, 8 R, 8 B per 6x6 cell).
    XTrans6x6,
    Monochrome,
}

impl CfaPattern {
    /// Period `(rows, cols)` of the repeating CFA tile.
    pub const fn period(self) -> (u8, u8) {
        match self {
            Self::BayerRggb | Self::BayerBggr | Self::BayerGrbg | Self::BayerGbrg => (2, 2),
            Self::XTrans6x6 => (6, 6),
            Self::Monochrome => (1, 1),
        }
    }
}

/// Lens mount & optional variable-focal-length/variable-aperture zoom envelope
/// (avoids fixed-lens-only schema assumptions).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum LensMount {
    Fixed {
        lens_id: String,
    },
    Interchangeable {
        mount: String,
        lens_id: String,
        focal_min_mm: f64,
        focal_max_mm: f64,
        max_aperture_wide_f: f64,
        max_aperture_tele_f: f64,
        has_ois: bool,
    },
}

impl LensMount {
    pub fn lens_id(&self) -> &str {
        match self {
            Self::Fixed { lens_id } | Self::Interchangeable { lens_id, .. } => lens_id.as_str(),
        }
    }

    pub const fn has_ois(&self) -> bool {
        match self {
            Self::Fixed { .. } => false,
            Self::Interchangeable { has_ois, .. } => *has_ois,
        }
    }

    pub const fn is_interchangeable(&self) -> bool {
        matches!(self, Self::Interchangeable { .. })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhaseSensorKind {
    /// CDAF-only body: phase strips are omitted and `ValidMask::PHASE_STRIPS` is 0.
    None,
    /// Sparse masked L/R split-pupil PDAF (e.g. IMX293, IMX571).
    MaskedSplitPupil,
    /// Full-pixel dual-pixel L/R photodiode array.
    DualPixel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraBackend {
    /// Exact `gr_sim_camera::gr4_plant` multi-rate plant (`ricoh_gr4`).
    Gr4MultiRate,
    /// Generic `gr_sim_camera::LayeredScenePatch` + `CalibratedExposure` plant.
    GenericLayered2d,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoiseRefModel {
    Kb588,
    Kb609,
    Kb636,
}

impl NoiseRefModel {
    pub const fn camera_model(self) -> CameraModel {
        match self {
            Self::Kb588 => CameraModel::Kb588,
            Self::Kb609 => CameraModel::Kb609,
            Self::Kb636 => CameraModel::Kb636,
        }
    }
}

/// Domain-randomization envelope for per-unit manufacturing/thermal tolerances.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToleranceRange {
    pub phase_gain_min: f64,
    pub phase_gain_max: f64,
    pub cal_offset_pulses_abs: f64,
    pub backlash_delta_abs: i32,
    pub read_noise_scale_min: f64,
    pub read_noise_scale_max: f64,
}

/// Camera-agnostic forward-optics profile serialized into shard headers and
/// loadable from a custom TOML file via `--camera path/to/camera.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraProfile {
    pub camera_id: String,
    pub display_name: String,
    pub backend: CameraBackend,
    pub noise_ref: NoiseRefModel,
    pub cfa_pattern: CfaPattern,
    pub lens_mount: LensMount,
    pub has_ibis: bool,
    pub focal_length_mm: f64,
    pub max_aperture_f: f64,
    pub min_aperture_f: f64,
    pub sensor_width_mm: f64,
    pub sensor_height_mm: f64,
    pub active_width_px: u32,
    pub active_height_px: u32,
    pub pixel_pitch_um: f64,
    pub coc_crit_um: f64,
    pub coc_std_um: f64,
    pub mfd_normal_m: f64,
    pub mfd_macro_m: f64,
    pub quantum_efficiency: f64,
    pub read_noise_e: f64,
    pub lv_raw_w: u32,
    pub lv_raw_h: u32,
    pub inf_pulse: i32,
    pub soft_min_pulse: i32,
    pub soft_max_pulse: i32,
    pub um_per_pulse: f64,
    pub nominal_backlash_pulses: u16,
    pub max_slew_pps: u16,
    pub phase_sensor: PhaseSensorKind,
    /// Normalized `[x0, y0, x1, y1]` PDAF active rectangle (`[0,0,0,0]` when CDAF-only).
    pub pdaf_box_norm: [f64; 4],
    /// Single-frame raw `u16` saturation code (`48,497` for `ricoh_gr4`).
    pub phase_clip_u16: u16,
    /// Half-pupil optical throughput (`0.5` masked split-pupil, `0.5` dual-pixel).
    pub phase_throughput: f64,
    /// Residual SR/IBIS hand-shake gain applied to gyro displacement.
    pub sr_residual_gain: f64,
    /// Supported AF readout frame rates in Hz (e.g. `[60, 50, 100, 200, 400]`).
    pub af_rates_hz: Vec<f64>,
    pub tolerance: ToleranceRange,
}

fn pdaf_box_from_spec(spec: &CameraSpec) -> [f64; 4] {
    [
        f64::from(spec.pdaf.x0_norm) / f64::from(ZAF_NORM_X),
        f64::from(spec.pdaf.y0_norm) / f64::from(ZAF_NORM_Y),
        f64::from(spec.pdaf.x1_norm) / f64::from(ZAF_NORM_X),
        f64::from(spec.pdaf.y_last_norm) / f64::from(ZAF_NORM_Y),
    ]
}

fn from_ricoh_spec(
    camera_id: &str,
    display_name: &str,
    model: CameraModel,
    noise_ref: NoiseRefModel,
    backend: CameraBackend,
) -> CameraProfile {
    let spec = model.spec();
    let o = spec.optics;
    let is_gr4 = matches!(backend, CameraBackend::Gr4MultiRate);
    CameraProfile {
        camera_id: camera_id.to_string(),
        display_name: display_name.to_string(),
        backend,
        noise_ref,
        cfa_pattern: CfaPattern::BayerRggb,
        lens_mount: LensMount::Fixed {
            lens_id: format!("gr_{:.1}mm_f{:.1}", o.focal_length_mm, o.max_aperture_f),
        },
        has_ibis: true,
        focal_length_mm: o.focal_length_mm,
        max_aperture_f: o.max_aperture_f,
        min_aperture_f: 16.0,
        sensor_width_mm: o.sensor_width_mm,
        sensor_height_mm: o.sensor_height_mm,
        active_width_px: o.active_width_px,
        active_height_px: o.active_height_px,
        pixel_pitch_um: o.pixel_pitch_um,
        coc_crit_um: o.coc_crit_um,
        coc_std_um: o.coc_std_um,
        mfd_normal_m: o.mfd_normal_m,
        mfd_macro_m: o.mfd_macro_m,
        quantum_efficiency: o.quantum_efficiency,
        read_noise_e: o.read_noise_e,
        lv_raw_w: 736,
        lv_raw_h: 512,
        inf_pulse: if is_gr4 {
            ricoh_gr4::INFINITY_POS_STEPS
        } else {
            0
        },
        soft_min_pulse: if is_gr4 {
            ricoh_gr4::POS_MIN_STEPS
        } else {
            i32::from(spec.lens.soft_min_pulse)
        },
        soft_max_pulse: if is_gr4 {
            ricoh_gr4::POS_MAX_STEPS
        } else {
            i32::from(spec.lens.soft_max_pulse)
        },
        um_per_pulse: if is_gr4 {
            ricoh_gr4::UM_PER_STEP
        } else {
            spec.nominal_um_per_pulse()
        },
        nominal_backlash_pulses: if is_gr4 {
            ricoh_gr4::NOMINAL_BACKLASH_STEPS
        } else {
            spec.lens.backlash_pulses
        },
        max_slew_pps: if is_gr4 {
            ricoh_gr4::MAX_SLEW_SPS
        } else {
            spec.lens.max_slew_pps
        },
        phase_sensor: PhaseSensorKind::MaskedSplitPupil,
        pdaf_box_norm: pdaf_box_from_spec(&spec),
        phase_clip_u16: ricoh_gr4::PHASE_ADC_CLIP_U16,
        phase_throughput: 0.5,
        sr_residual_gain: if is_gr4 { 0.08 } else { 0.14 },
        af_rates_hz: if is_gr4 {
            vec![59.97, 50.02, 100.03, 199.96, 400.0]
        } else {
            vec![60.0, 120.0, 200.0]
        },
        tolerance: ToleranceRange {
            phase_gain_min: 0.88,
            phase_gain_max: 1.12,
            cal_offset_pulses_abs: 1.5,
            backlash_delta_abs: 4,
            read_noise_scale_min: 0.80,
            read_noise_scale_max: 1.40,
        },
    }
}

impl CameraProfile {
    pub const BUILTINS: [&'static str; 8] = [
        "ricoh_gr4",
        "ricoh_gr3",
        "ricoh_gr3x",
        "fuji_x100vi",
        "fuji_xt30iii",
        "fuji_xt30iii_xf23",
        "ref_ff_dualpixel",
        "ref_compact_cdaf",
    ];

    pub fn ricoh_gr4() -> Self {
        from_ricoh_spec(
            "ricoh_gr4",
            "Ricoh GR IV (KB636, IMX571 18.3mm f/2.8)",
            CameraModel::Kb636,
            NoiseRefModel::Kb636,
            CameraBackend::Gr4MultiRate,
        )
    }

    pub fn ricoh_gr3() -> Self {
        from_ricoh_spec(
            "ricoh_gr3",
            "Ricoh GR III (KB588, IMX293 18.3mm f/2.8)",
            CameraModel::Kb588,
            NoiseRefModel::Kb588,
            CameraBackend::GenericLayered2d,
        )
    }

    pub fn ricoh_gr3x() -> Self {
        from_ricoh_spec(
            "ricoh_gr3x",
            "Ricoh GR IIIx (KB609, IMX293 26.1mm f/2.8)",
            CameraModel::Kb609,
            NoiseRefModel::Kb609,
            CameraBackend::GenericLayered2d,
        )
    }

    /// Fujifilm X100VI: 40.2 MP (7728x5152, 3.04 um) X-Trans CMOS 5 HR 6x6,
    /// fixed Fujinon 23 mm f/2..f/16, 5-axis IBIS, masked PDAF.
    pub fn fuji_x100vi() -> Self {
        Self {
            camera_id: "fuji_x100vi".to_string(),
            display_name: "Fujifilm X100VI (40.2MP X-Trans 6x6, 23mm f/2, IBIS)".to_string(),
            backend: CameraBackend::GenericLayered2d,
            noise_ref: NoiseRefModel::Kb636,
            cfa_pattern: CfaPattern::XTrans6x6,
            lens_mount: LensMount::Fixed {
                lens_id: "fujinon_23mm_f2_ii".to_string(),
            },
            has_ibis: true,
            focal_length_mm: 23.0,
            max_aperture_f: 2.0,
            min_aperture_f: 16.0,
            sensor_width_mm: 23.5,
            sensor_height_mm: 15.7,
            active_width_px: 7728,
            active_height_px: 5152,
            pixel_pitch_um: 3.04,
            coc_crit_um: 6.08,
            coc_std_um: 19.0,
            mfd_normal_m: 0.10,
            mfd_macro_m: 0.10,
            quantum_efficiency: 0.68,
            read_noise_e: 1.3,
            lv_raw_w: 768,
            lv_raw_h: 512,
            inf_pulse: 0,
            soft_min_pulse: -24,
            soft_max_pulse: 640,
            um_per_pulse: 6.0,
            nominal_backlash_pulses: 6,
            max_slew_pps: 3000,
            phase_sensor: PhaseSensorKind::MaskedSplitPupil,
            pdaf_box_norm: [0.02, 0.02, 0.98, 0.98],
            phase_clip_u16: ricoh_gr4::PHASE_ADC_CLIP_U16,
            phase_throughput: 0.5,
            sr_residual_gain: 0.08,
            af_rates_hz: vec![60.0, 100.0, 200.0],
            tolerance: ToleranceRange {
                phase_gain_min: 0.90,
                phase_gain_max: 1.10,
                cal_offset_pulses_abs: 1.5,
                backlash_delta_abs: 3,
                read_noise_scale_min: 0.80,
                read_noise_scale_max: 1.35,
            },
        }
    }

    /// Fujifilm X-T30 III: 26.1 MP (6240x4160, 3.76 um) X-Trans CMOS 4 6x6,
    /// no IBIS, interchangeable X-mount paired with `XC 15-45mm f/3.5-5.6 OIS`
    /// variable-aperture zoom (exercises non-Bayer + interchangeable zoom + OIS).
    pub fn fuji_xt30iii() -> Self {
        Self {
            camera_id: "fuji_xt30iii".to_string(),
            display_name: "Fujifilm X-T30 III (26.1MP X-Trans 6x6, XC 15-45mm f/3.5-5.6 OIS)"
                .to_string(),
            backend: CameraBackend::GenericLayered2d,
            noise_ref: NoiseRefModel::Kb636,
            cfa_pattern: CfaPattern::XTrans6x6,
            lens_mount: LensMount::Interchangeable {
                mount: "fujifilm_x".to_string(),
                lens_id: "xc_15_45mm_f3.5_5.6_ois_pz".to_string(),
                focal_min_mm: 15.0,
                focal_max_mm: 45.0,
                max_aperture_wide_f: 3.5,
                max_aperture_tele_f: 5.6,
                has_ois: true,
            },
            has_ibis: false,
            focal_length_mm: 23.0,
            max_aperture_f: 3.5,
            min_aperture_f: 22.0,
            sensor_width_mm: 23.5,
            sensor_height_mm: 15.6,
            active_width_px: 6240,
            active_height_px: 4160,
            pixel_pitch_um: 3.76,
            coc_crit_um: 7.52,
            coc_std_um: 19.0,
            mfd_normal_m: 0.13,
            mfd_macro_m: 0.13,
            quantum_efficiency: 0.70,
            read_noise_e: 1.25,
            lv_raw_w: 768,
            lv_raw_h: 512,
            inf_pulse: 0,
            soft_min_pulse: -24,
            soft_max_pulse: 720,
            um_per_pulse: 7.5,
            nominal_backlash_pulses: 5,
            max_slew_pps: 3600,
            phase_sensor: PhaseSensorKind::MaskedSplitPupil,
            pdaf_box_norm: [0.02, 0.02, 0.98, 0.98],
            phase_clip_u16: ricoh_gr4::PHASE_ADC_CLIP_U16,
            phase_throughput: 0.5,
            sr_residual_gain: 0.18,
            af_rates_hz: vec![60.0, 100.0, 200.0],
            tolerance: ToleranceRange {
                phase_gain_min: 0.88,
                phase_gain_max: 1.12,
                cal_offset_pulses_abs: 1.5,
                backlash_delta_abs: 3,
                read_noise_scale_min: 0.80,
                read_noise_scale_max: 1.40,
            },
        }
    }

    /// Fujifilm X-T30 III paired with `XF 23mm f/2 R WR` (no IBIS, no OIS).
    pub fn fuji_xt30iii_xf23() -> Self {
        let mut p = Self::fuji_xt30iii();
        p.camera_id = "fuji_xt30iii_xf23".to_string();
        p.display_name =
            "Fujifilm X-T30 III (26.1MP X-Trans 6x6, XF 23mm f/2 R WR, unstabilized)".to_string();
        p.lens_mount = LensMount::Interchangeable {
            mount: "fujifilm_x".to_string(),
            lens_id: "xf_23mm_f2_r_wr".to_string(),
            focal_min_mm: 23.0,
            focal_max_mm: 23.0,
            max_aperture_wide_f: 2.0,
            max_aperture_tele_f: 2.0,
            has_ois: false,
        };
        p.focal_length_mm = 23.0;
        p.max_aperture_f = 2.0;
        p.min_aperture_f = 16.0;
        p.mfd_normal_m = 0.22;
        p.mfd_macro_m = 0.22;
        p.sr_residual_gain = 1.0;
        p
    }

    pub fn ref_ff_dualpixel() -> Self {
        Self {
            camera_id: "ref_ff_dualpixel".to_string(),
            display_name: "Reference Full-Frame Dual-Pixel (50mm f/1.8)".to_string(),
            backend: CameraBackend::GenericLayered2d,
            noise_ref: NoiseRefModel::Kb636,
            cfa_pattern: CfaPattern::BayerRggb,
            lens_mount: LensMount::Interchangeable {
                mount: "ref_ff".to_string(),
                lens_id: "ref_50mm_f1.8".to_string(),
                focal_min_mm: 50.0,
                focal_max_mm: 50.0,
                max_aperture_wide_f: 1.8,
                max_aperture_tele_f: 1.8,
                has_ois: false,
            },
            has_ibis: true,
            focal_length_mm: 50.0,
            max_aperture_f: 1.8,
            min_aperture_f: 16.0,
            sensor_width_mm: 36.0,
            sensor_height_mm: 24.0,
            active_width_px: 6000,
            active_height_px: 4000,
            pixel_pitch_um: 6.0,
            coc_crit_um: 12.0,
            coc_std_um: 30.0,
            mfd_normal_m: 0.45,
            mfd_macro_m: 0.25,
            quantum_efficiency: 0.72,
            read_noise_e: 1.1,
            lv_raw_w: 768,
            lv_raw_h: 512,
            inf_pulse: 0,
            soft_min_pulse: -20,
            soft_max_pulse: 800,
            um_per_pulse: 10.0,
            nominal_backlash_pulses: 2,
            max_slew_pps: 6000,
            phase_sensor: PhaseSensorKind::DualPixel,
            pdaf_box_norm: [0.0, 0.0, 1.0, 1.0],
            phase_clip_u16: ricoh_gr4::PHASE_ADC_CLIP_U16,
            phase_throughput: 0.5,
            sr_residual_gain: 0.06,
            af_rates_hz: vec![60.0, 120.0, 240.0],
            tolerance: ToleranceRange {
                phase_gain_min: 0.92,
                phase_gain_max: 1.08,
                cal_offset_pulses_abs: 1.0,
                backlash_delta_abs: 2,
                read_noise_scale_min: 0.85,
                read_noise_scale_max: 1.30,
            },
        }
    }

    pub fn ref_compact_cdaf() -> Self {
        Self {
            camera_id: "ref_compact_cdaf".to_string(),
            display_name: "Reference 1-inch Compact CDAF-Only (8.8mm f/1.8)".to_string(),
            backend: CameraBackend::GenericLayered2d,
            noise_ref: NoiseRefModel::Kb588,
            cfa_pattern: CfaPattern::BayerRggb,
            lens_mount: LensMount::Fixed {
                lens_id: "ref_8.8mm_f1.8".to_string(),
            },
            has_ibis: false,
            focal_length_mm: 8.8,
            max_aperture_f: 1.8,
            min_aperture_f: 11.0,
            sensor_width_mm: 13.2,
            sensor_height_mm: 8.8,
            active_width_px: 5472,
            active_height_px: 3648,
            pixel_pitch_um: 2.4,
            coc_crit_um: 4.8,
            coc_std_um: 11.0,
            mfd_normal_m: 0.15,
            mfd_macro_m: 0.05,
            quantum_efficiency: 0.62,
            read_noise_e: 1.8,
            lv_raw_w: 640,
            lv_raw_h: 426,
            inf_pulse: 0,
            soft_min_pulse: -16,
            soft_max_pulse: 360,
            um_per_pulse: 4.5,
            nominal_backlash_pulses: 8,
            max_slew_pps: 2000,
            phase_sensor: PhaseSensorKind::None,
            pdaf_box_norm: [0.0, 0.0, 0.0, 0.0],
            phase_clip_u16: ricoh_gr4::PHASE_ADC_CLIP_U16,
            phase_throughput: 0.0,
            sr_residual_gain: 0.12,
            af_rates_hz: vec![60.0, 120.0, 240.0],
            tolerance: ToleranceRange {
                phase_gain_min: 1.0,
                phase_gain_max: 1.0,
                cal_offset_pulses_abs: 0.0,
                backlash_delta_abs: 3,
                read_noise_scale_min: 0.80,
                read_noise_scale_max: 1.40,
            },
        }
    }

    /// Resolves a built-in camera profile name or loads a custom TOML file.
    pub fn resolve(spec: &str) -> DataResult<Self> {
        let trimmed = spec.trim();
        let prof = match trimmed {
            "ricoh_gr4" => Self::ricoh_gr4(),
            "ricoh_gr3" => Self::ricoh_gr3(),
            "ricoh_gr3x" => Self::ricoh_gr3x(),
            "fuji_x100vi" => Self::fuji_x100vi(),
            "fuji_xt30iii" => Self::fuji_xt30iii(),
            "fuji_xt30iii_xf23" => Self::fuji_xt30iii_xf23(),
            "ref_ff_dualpixel" => Self::ref_ff_dualpixel(),
            "ref_compact_cdaf" => Self::ref_compact_cdaf(),
            other => {
                let p = Path::new(other);
                if !p.is_file() {
                    return Err(DataError::InvalidCamera {
                        profile: other.to_string(),
                        reason: format!(
                            "unknown built-in (expected one of {}) and file does not exist",
                            Self::BUILTINS.join(", ")
                        ),
                    });
                }
                let text = fs::read_to_string(p).map_err(|e| DataError::io(p, e))?;
                toml::from_str::<Self>(&text).map_err(|e| DataError::InvalidCamera {
                    profile: other.to_string(),
                    reason: e.to_string(),
                })?
            }
        };
        prof.validate()?;
        Ok(prof)
    }

    pub fn validate(&self) -> DataResult<()> {
        let bad = |reason: &str| DataError::InvalidCamera {
            profile: self.camera_id.clone(),
            reason: reason.to_string(),
        };
        if self.camera_id.trim().is_empty() {
            return Err(bad("camera_id must be non-empty"));
        }
        if !self.focal_length_mm.is_finite() || self.focal_length_mm <= 0.0 {
            return Err(bad("focal_length_mm must be finite and > 0"));
        }
        if !self.max_aperture_f.is_finite()
            || !self.min_aperture_f.is_finite()
            || self.max_aperture_f < 0.7
            || self.min_aperture_f < self.max_aperture_f
        {
            return Err(bad(
                "invalid aperture range (need 0.7 <= max_aperture_f <= min_aperture_f)",
            ));
        }
        if !self.pixel_pitch_um.is_finite() || self.pixel_pitch_um <= 0.0 {
            return Err(bad("pixel_pitch_um must be finite and > 0"));
        }
        if self.active_width_px < 128 || self.active_height_px < 128 {
            return Err(bad("active sensor dimensions must be >= 128"));
        }
        if self.lv_raw_w < 192
            || self.lv_raw_h < 128
            || self.lv_raw_w > 4096
            || self.lv_raw_h > 4096
        {
            return Err(bad("lv_raw_w/h must be within [192..=4096] x [128..=4096]"));
        }
        if !self.um_per_pulse.is_finite() || self.um_per_pulse <= 0.0 {
            return Err(bad("um_per_pulse must be finite and > 0"));
        }
        if self.soft_max_pulse <= self.inf_pulse + 16 || self.soft_min_pulse > self.inf_pulse {
            return Err(bad(
                "need soft_min_pulse <= inf_pulse and soft_max_pulse > inf_pulse + 16",
            ));
        }
        if self.af_rates_hz.is_empty()
            || self.af_rates_hz.iter().any(|&r| !r.is_finite() || r <= 0.0)
        {
            return Err(bad("af_rates_hz must be non-empty positive finite values"));
        }
        if self.has_phase_sensor() {
            let [x0, y0, x1, y1] = self.pdaf_box_norm;
            if !(0.0..=1.0).contains(&x0)
                || !(0.0..=1.0).contains(&y0)
                || !(0.0..=1.0).contains(&x1)
                || !(0.0..=1.0).contains(&y1)
                || x1 <= x0
                || y1 <= y0
            {
                return Err(bad(
                    "pdaf_box_norm must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1",
                ));
            }
            if !(0.0 < self.phase_throughput && self.phase_throughput <= 1.0) {
                return Err(bad("phase_throughput must be in (0, 1]"));
            }
        }
        if self.lens_mount.lens_id().trim().is_empty() {
            return Err(bad("lens_mount.lens_id must be non-empty"));
        }
        if let LensMount::Interchangeable {
            mount,
            focal_min_mm,
            focal_max_mm,
            max_aperture_wide_f,
            max_aperture_tele_f,
            ..
        } = &self.lens_mount
        {
            if mount.trim().is_empty() {
                return Err(bad("lens_mount.mount must be non-empty"));
            }
            if !focal_min_mm.is_finite()
                || !focal_max_mm.is_finite()
                || *focal_min_mm <= 0.0
                || *focal_max_mm < *focal_min_mm
            {
                return Err(bad("invalid interchangeable lens focal range"));
            }
            if !max_aperture_wide_f.is_finite()
                || !max_aperture_tele_f.is_finite()
                || *max_aperture_wide_f < 0.7
                || *max_aperture_tele_f < *max_aperture_wide_f
                || *max_aperture_tele_f > self.min_aperture_f
            {
                return Err(bad("invalid interchangeable lens wide/tele aperture range"));
            }
        }
        if matches!(self.backend, CameraBackend::Gr4MultiRate) && self.camera_id != "ricoh_gr4" {
            return Err(bad("gr4_multi_rate backend is reserved for ricoh_gr4"));
        }
        let t = self.tolerance;
        let gain_ok = 0.2 <= t.phase_gain_min
            && t.phase_gain_min <= t.phase_gain_max
            && t.phase_gain_max <= 3.0;
        let noise_ok = 0.1 <= t.read_noise_scale_min
            && t.read_noise_scale_min <= t.read_noise_scale_max
            && t.read_noise_scale_max <= 5.0;
        if !gain_ok
            || !noise_ok
            || !t.cal_offset_pulses_abs.is_finite()
            || t.cal_offset_pulses_abs < 0.0
            || t.backlash_delta_abs < 0
        {
            return Err(bad("invalid tolerance bounds"));
        }
        Ok(())
    }

    #[inline]
    pub const fn has_phase_sensor(&self) -> bool {
        !matches!(self.phase_sensor, PhaseSensorKind::None)
    }

    #[inline]
    pub const fn is_gr4_exact(&self) -> bool {
        matches!(self.backend, CameraBackend::Gr4MultiRate)
    }

    #[inline]
    pub fn max_rel_pulse(&self) -> i32 {
        self.soft_max_pulse - self.inf_pulse
    }

    #[inline]
    pub fn clamp_soft(&self, pulse: i32) -> i32 {
        pulse.clamp(self.soft_min_pulse, self.soft_max_pulse)
    }

    #[inline]
    pub fn pdaf_contains(&self, nx: f64, ny: f64) -> bool {
        if !self.has_phase_sensor() {
            return false;
        }
        let [x0, y0, x1, y1] = self.pdaf_box_norm;
        (x0..=x1).contains(&nx) && (y0..=y1).contains(&ny)
    }

    pub fn optics_spec(&self) -> OpticsSpec {
        OpticsSpec {
            focal_length_mm: self.focal_length_mm,
            max_aperture_f: self.max_aperture_f,
            sensor_width_mm: self.sensor_width_mm,
            sensor_height_mm: self.sensor_height_mm,
            active_width_px: self.active_width_px,
            active_height_px: self.active_height_px,
            pixel_pitch_um: self.pixel_pitch_um,
            coc_crit_um: self.coc_crit_um,
            coc_std_um: self.coc_std_um,
            mfd_normal_m: self.mfd_normal_m,
            mfd_macro_m: self.mfd_macro_m,
            quantum_efficiency: self.quantum_efficiency,
            read_noise_e: self.read_noise_e,
        }
    }

    /// Returns `(focal_length_mm, wide_open_f)` at normalized zoom position
    /// `u in [0, 1]` (constant for fixed-lens and prime profiles).
    #[inline]
    pub fn zoom_state(&self, u: f64) -> (f64, f64) {
        match &self.lens_mount {
            LensMount::Fixed { .. } => (self.focal_length_mm, self.max_aperture_f),
            LensMount::Interchangeable {
                focal_min_mm,
                focal_max_mm,
                max_aperture_wide_f,
                max_aperture_tele_f,
                ..
            } => {
                let t = u.clamp(0.0, 1.0);
                let fl = focal_min_mm + (focal_max_mm - focal_min_mm) * t;
                let fno = max_aperture_wide_f + (max_aperture_tele_f - max_aperture_wide_f) * t;
                (fl, fno)
            }
        }
    }

    pub fn optics_spec_at(&self, focal_length_mm: f64, max_aperture_f: f64) -> OpticsSpec {
        let mut o = self.optics_spec();
        o.focal_length_mm = focal_length_mm;
        o.max_aperture_f = max_aperture_f;
        o
    }

    /// Converts metric distance (meters) to relative pulse from infinity at `f_mm`.
    #[inline]
    pub fn depth_m_to_rel_pulse_at(&self, depth_m: f64, f_mm: f64) -> f64 {
        let z_mm = depth_m * 1_000.0;
        let max_p = f64::from(self.max_rel_pulse());
        if !z_mm.is_finite() || z_mm <= f_mm + 1.0 {
            return max_p;
        }
        let dz_um = (f_mm * f_mm * 1_000.0) / (z_mm - f_mm);
        (dz_um / self.um_per_pulse).clamp(0.0, max_p)
    }

    /// Converts metric distance (meters) to relative pulse from infinity.
    #[inline]
    pub fn depth_m_to_rel_pulse(&self, depth_m: f64) -> f64 {
        self.depth_m_to_rel_pulse_at(depth_m, self.focal_length_mm)
    }

    /// Converts relative pulse from infinity to metric distance (meters).
    #[inline]
    pub fn rel_pulse_to_depth_m(&self, rel_pulse: f64) -> f64 {
        let f_mm = self.focal_length_mm;
        let dz_um = (rel_pulse.max(0.0) * self.um_per_pulse).max(1.0);
        ((f_mm + (f_mm * f_mm * 1_000.0) / dz_um) * 1e-3).clamp(self.mfd_macro_m.max(0.04), 200.0)
    }

    /// Builds a `CameraSpec` for `SensorNoiseCalibration::exposure_for_max_exp_s`,
    /// preserving the reference sensor's empirical PTC curve while applying
    /// this profile's optics.
    pub fn noise_ref_spec(&self) -> CameraSpec {
        let mut spec = self.noise_ref.camera_model().spec();
        spec.optics = self.optics_spec();
        spec
    }
}
