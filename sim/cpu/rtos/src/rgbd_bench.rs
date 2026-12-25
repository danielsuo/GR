//! Real-image 2D RGB-D firmware-in-the-loop autofocus benchmark coupling
//! `gr-sim-camera` + `gr-sim-world` split-pupil L/R PDAF waveforms and 2D CDAF
//! curves directly into unmodified and C++17+NEON cave-patched Ricoh GR III
//! `v2.21` (`KB588`), GR IIIx `v1.71` (`KB609`), and GR IV `v1.21` (`KB636`)
//! `A7RTOS` ARM32 + VFPv4 + NEON routines executing in Unicorn.
//!
//! ## Split & evaluation integrity
//! - [`export_zaf_train_val_dataset`] loads only `train` (45 scenes) and `val`
//!   (30 scenes) entries and never opens any `locked_holdout` scene.
//! - [`run_unicorn_rgbd_benchmark`] runs the exact same closed-loop observation,
//!   PRNG, and leadscrew-plant pipeline for `stock-unicorn`, `patched-unicorn`
//!   with caves disabled (`enabled = false`, asserted 100% bit-identical on
//!   every zone and trial), and `patched-unicorn` with the compiled C++17+NEON
//!   code caves enabled in Unicorn RAM (`zaf_conf_neon_mlp.cpp` on all 3 bodies
//!   plus `sw_focus_limiter.cpp` on GR III / GR IIIx). Disk firmware files are
//!   opened strictly read-only and never modified.

use std::f64::consts::PI;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use gr_af_core::{AfFrameRateTier, AfStatus, MotorDir};
use gr_fw::{CameraModel, CameraSpec};
use gr_fw_hooks::{
    build_gr3_sw_focus_limiter_cave, build_gr3_zaf_conf_neon_cave, build_gr4_zaf_conf_neon_cave,
    extract_phase_conf_features_q7, CaveBuildError, CaveIsa, CaveToolchain, CompiledCave,
    FocusLimitMode, PhaseConfMlpWeights, PhaseConfOperatingConfig, SwFocusLimiterConfig,
    WeightsError, ZafConfConfig, GR3_SW_FOCUS_LIMITER_CAVE_MAX, GR3_SW_FOCUS_LIMITER_HOOK_SHA256,
    GR3_SW_FOCUS_LIMITER_HOOK_VA, GR3_ZAF_CONF_HOOK_SHA256, GR3_ZAF_CONF_HOOK_VA,
    GR4_ZAF_CONF_HOOK_SHA256, GR4_ZAF_CONF_HOOK_VA, ZAF_CONF_NEON_CAVE_MAX,
};
use gr_sim_camera::{
    compute_cdaf_2d, roi_tile_centers_norm, split_pupil_k_pd_um_per_px, CalibratedExposure,
    CdafSample, LeadscrewPlant, NoiseCalibrationError, NoiselessFrame, PatchGeometry, PlantConfig,
    ReadNoiseMode, SensorNoiseCalibration, SimRng, ADC_CLIP_THRESHOLD, DEFAULT_EV_LADDER,
    MAX_APERTURE_F, MIN_APERTURE_F, PDAF_HALF_PUPIL_THROUGHPUT,
};
use gr_sim_eval::{
    rgbd_trial_seed, summarize_at_aperture, EvScorecard, PreparedRgbdScene, RgbdSplitReport,
    Scorecard, TaggedScorecard, TrialOutcome, DEFAULT_RGBD_THREADS,
};
use gr_sim_world::{
    load_ci_fixture_patch, load_rgbd_scene_patch, DataManifest, DatasetSplit, ManifestError,
    RgbdError, RgbdPatchData, ScenarioKind,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::af_functions::{
    exec_gr3_caf_refine_peak_index, exec_gr3_caf_update_focus_limit, exec_gr3_runtime_model_probe,
    exec_gr3_zaf_scale_contrast_threshold, exec_gr3_zaf_shifted_lr_contrast,
    exec_gr4_zaf_contrast_gate, exec_gr4_zaf_phase_to_defocus_um, exec_zaf_calc_sad_and_ssd_sweep,
    exec_zaf_select_better_candidate, read_sw_focus_limiter_telemetry, read_zaf_conf_telemetry,
    reference_first_diff, set_sw_focus_limiter_config, set_zaf_conf_config, CafFocusLimitInput,
    RuntimeModelProbeOutput, ZafCandidateInput,
};
use crate::error::{EmuError, FirmwareError, PatchError};
use crate::firmware::{A7RtosImage, FirmwareModel, ProjectId};
use crate::harness::RtosHarness;
use crate::patch::{AppliedPatchRecord, PatchOverlay};

/// Stock `Zaf` phase-pixel waveform bit depth (`12`-bit `[0, 4095]`, keeping
/// `ZafCorrelationBase::CalcSadAndSsd` `u32` SSD sums overflow-free over full
/// subwindows while placing stock `600/69` GR III and `480/69` GR IV first-diff
/// contrast thresholds at their physical 12-bit ADU scale).
pub const ZAF_WAVEFORM_BITS: u32 = 12;
/// Maximum 12-bit `Zaf` sample value (`4095` ADU).
pub const ZAF_WAVEFORM_MAX_ADU: u16 = (1u16 << ZAF_WAVEFORM_BITS) - 1;
/// Dark black-level pedestal (`256` ADU = GR DNG 14-bit `1024 >> 2`), preserving
/// symmetric dark read-noise swings without artificial zero-floor clipping.
pub const ZAF_BLACK_PEDESTAL_ADU: u16 = 256;
/// Active signal full scale above [`ZAF_BLACK_PEDESTAL_ADU`] (`3839.0` ADU).
pub const ZAF_ACTIVE_SPAN_ADU: f64 = (ZAF_WAVEFORM_MAX_ADU - ZAF_BLACK_PEDESTAL_ADU) as f64;
/// Stock AF-S timeout ceiling in milliseconds (matches `BaselineAfController`).
const STOCK_AF_TIMEOUT_MS: f64 = 1_200.0;
/// Maximum closed-loop AF steps per trial.
const MAX_LOOP_STEPS: usize = 96;
/// Default street/landscape `FarInfinity` `SwFocusLimiter` near cutoff (`1.0 m`..infinity).
pub const SW_LIMITER_FAR_MIN_DISTANCE_M: f64 = 1.0;
/// Default close-range `NearPriority` `SwFocusLimiter` far cutoff (`MFD`..`0.80 m`).
pub const SW_LIMITER_NEAR_MAX_DISTANCE_M: f64 = 0.80;

/// Errors returned by the Unicorn 2D RGB-D benchmark and dataset exporter.
#[derive(Debug, Error)]
pub enum RtosBenchError {
    #[error(transparent)]
    Firmware(#[from] FirmwareError),
    #[error(transparent)]
    CaveBuild(#[from] CaveBuildError),
    #[error(transparent)]
    Weights(#[from] WeightsError),
    #[error(transparent)]
    Patch(#[from] PatchError),
    #[error(transparent)]
    Emu(#[from] EmuError),
    #[error(transparent)]
    Manifest(#[from] ManifestError),
    #[error(transparent)]
    Noise(#[from] NoiseCalibrationError),
    #[error(transparent)]
    Rgbd(#[from] RgbdError),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error("I/O error at `{path}`: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("calibration SHA-256 mismatch at `{path}`: expected {expected}, got {actual}")]
    CalibrationShaMismatch {
        path: String,
        expected: String,
        actual: String,
    },
    #[error("benchmark invariant failed: {detail}")]
    Invariant { detail: String },
}

/// Which RGB-D split to evaluate in [`run_unicorn_rgbd_benchmark`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchSplit {
    Train,
    Val,
    Holdout,
}

impl BenchSplit {
    pub const fn dataset_split(self) -> DatasetSplit {
        match self {
            Self::Train => DatasetSplit::Train,
            Self::Val => DatasetSplit::Val,
            Self::Holdout => DatasetSplit::LockedHoldout,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Val => "val",
            Self::Holdout => "locked_holdout",
        }
    }
}

/// User-selected `SwFocusLimiter` range preset on GR III / GR IIIx (never reads
/// scene ground truth; applies a fixed distance window across evaluated trials).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LimiterPreset {
    /// Stock behavior: no software focus limiter (`[0, soft_max_pulse]`).
    Off,
    /// Street/landscape `>= 1.0 m` (`[0, pulse(1.0 m)]`, `FocusLimitMode::FarInfinity`).
    FarFrom1m,
    /// Close-up/tabletop `<= 0.80 m` (`[pulse(0.80 m), soft_max_pulse]`, `FocusLimitMode::NearPriority`).
    NearTo0p8m,
}

impl LimiterPreset {
    fn pulse_window(self, spec: &CameraSpec, um_per_pulse: f64) -> (FocusLimitMode, i32, i32) {
        let hi = i32::from(spec.lens.soft_max_pulse);
        match self {
            Self::Off => (FocusLimitMode::Off, 0, hi),
            Self::FarFrom1m => {
                let p_near = ((spec.optics.extension_um(SW_LIMITER_FAR_MIN_DISTANCE_M)
                    / um_per_pulse)
                    .ceil() as i32)
                    .clamp(16, hi);
                (FocusLimitMode::FarInfinity, 0, p_near)
            }
            Self::NearTo0p8m => {
                let p_far = ((spec.optics.extension_um(SW_LIMITER_NEAR_MAX_DISTANCE_M)
                    / um_per_pulse)
                    .floor() as i32)
                    .clamp(0, (hi - 16).max(0));
                (FocusLimitMode::NearPriority, p_far, hi)
            }
        }
    }

    fn subject_in_window(self, subject_depth_m: f64) -> bool {
        match self {
            Self::Off => true,
            Self::FarFrom1m => subject_depth_m >= SW_LIMITER_FAR_MIN_DISTANCE_M,
            Self::NearTo0p8m => subject_depth_m <= SW_LIMITER_NEAR_MAX_DISTANCE_M,
        }
    }
}

/// Configuration for [`run_unicorn_rgbd_benchmark`].
#[derive(Debug, Clone)]
pub struct RtosRgbdConfig {
    pub fw_dir: PathBuf,
    pub data_dir: PathBuf,
    /// Optional explicit directory containing `cache/rgbd` and `cache/dng`
    /// (defaults to `data_dir` when `None`).
    pub cache_root: Option<PathBuf>,
    pub split: BenchSplit,
    pub ev_ladder: Vec<f64>,
    pub aperture_f: f64,
    pub noise_mode: ReadNoiseMode,
    pub geom: PatchGeometry,
    pub base_seed: u64,
    pub threads: usize,
    /// Assert 100% zone-and-trial bit-identity of disabled caves vs unpatched stock.
    pub verify_passthrough: bool,
    /// Evaluate `SwFocusLimiter` presets on GR III / GR IIIx in addition to full-range A/B.
    pub eval_sw_limiter: bool,
}

impl RtosRgbdConfig {
    pub fn new(fw_dir: PathBuf, data_dir: PathBuf, split: BenchSplit) -> Self {
        Self {
            fw_dir,
            data_dir,
            cache_root: None,
            split,
            ev_ladder: DEFAULT_EV_LADDER.to_vec(),
            aperture_f: 2.8,
            noise_mode: ReadNoiseMode::OpticalBlack,
            geom: PatchGeometry::default(),
            base_seed: 20_261_224,
            threads: DEFAULT_RGBD_THREADS,
            verify_passthrough: true,
            eval_sw_limiter: true,
        }
    }
}

/// Quantized 12-bit `u16` L/R split-pupil waveforms for a single PDAF subwindow,
/// together with its strictly noisy-pixel-derived shot+read noise floor (ADU/pair).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantizedPdafTile {
    pub left_strip: Vec<u16>,
    pub right_strip: Vec<u16>,
    pub window_len: usize,
    pub max_lag: usize,
    pub noise_floor_per_px: u16,
    pub clipped_samples: u32,
    pub total_samples: u32,
}

/// Converts rendered noisy floating-point L/R half-pupil rows within horizontal
/// tile `tx` (`0..3`) and vertical tile `ty` (`0..3`) into 12-bit `[0, 4095]`
/// stock `Zaf` waveforms (`pedestal = 256` ADU) via vertical row averaging, and
/// estimates the expected adjacent-difference shot+read noise floor strictly
/// from the noisy unclipped mean and calibrated exposure PTC.
pub fn quantize_pdaf_tile_u16(
    noisy_left: &[f32],
    noisy_right: &[f32],
    geom: &PatchGeometry,
    exposure: &CalibratedExposure,
    coadd: u8,
    tx: usize,
    ty: usize,
) -> QuantizedPdafTile {
    let pw = geom.pdaf_w();
    let half_lag = geom.pdaf_half_lag();
    let rpt = geom.pdaf_rows_per_tile.max(1);
    let x0 = half_lag + (tx * geom.roi_w) / 3;
    let x1 = half_lag + ((tx + 1) * geom.roi_w) / 3;
    let window_len = x1 - x0;
    let strip_start = x0 - half_lag;
    let strip_len = window_len + 2 * half_lag;
    let inv_rpt = 1.0 / (rpt as f64);

    let mut left_strip = Vec::with_capacity(strip_len);
    let mut right_strip = Vec::with_capacity(strip_len);
    let mut unclip_sum = 0.0f64;
    let mut unclip_cnt = 0u32;
    let mut clipped_samples = 0u32;
    let mut total_samples = 0u32;

    for col in 0..strip_len {
        let x = strip_start + col;
        let in_center = col >= half_lag && col < half_lag + window_len;
        let mut sl = 0.0f64;
        let mut sr = 0.0f64;
        for ri in 0..rpt {
            let row = (ty * rpt + ri) * pw;
            let lv = noisy_left[row + x];
            let rv = noisy_right[row + x];
            sl += f64::from(lv);
            sr += f64::from(rv);
            if in_center {
                for v in [lv, rv] {
                    total_samples += 1;
                    if v >= ADC_CLIP_THRESHOLD {
                        clipped_samples += 1;
                    } else {
                        unclip_sum += f64::from(v);
                        unclip_cnt += 1;
                    }
                }
            }
        }
        let ql = (f64::from(ZAF_BLACK_PEDESTAL_ADU) + (sl * inv_rpt) * ZAF_ACTIVE_SPAN_ADU)
            .round()
            .clamp(0.0, f64::from(ZAF_WAVEFORM_MAX_ADU)) as u16;
        let qr = (f64::from(ZAF_BLACK_PEDESTAL_ADU) + (sr * inv_rpt) * ZAF_ACTIVE_SPAN_ADU)
            .round()
            .clamp(0.0, f64::from(ZAF_WAVEFORM_MAX_ADU)) as u16;
        left_strip.push(ql);
        right_strip.push(qr);
    }

    let mu_norm = if unclip_cnt > 0 {
        (unclip_sum / f64::from(unclip_cnt)).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let unclip_frac = f64::from(unclip_cnt) / f64::from(total_samples.max(1));
    let var_bin = (unclip_frac * exposure.pixel_var_norm(mu_norm, coadd) * inv_rpt)
        .max(exposure.read_var_norm * inv_rpt / f64::from(coadd.max(1)) * 0.25);
    let sigma_adu = ZAF_ACTIVE_SPAN_ADU * var_bin.sqrt();
    // For w[i+1] - w[i] ~ N(0, 2*sigma^2), E[|w[i+1] - w[i]|] = (2 / sqrt(pi)) * sigma.
    let expected_abs_diff = (2.0 / PI.sqrt()) * sigma_adu;
    let noise_floor_per_px = expected_abs_diff.round().clamp(1.0, f64::from(u16::MAX)) as u16;

    QuantizedPdafTile {
        left_strip,
        right_strip,
        window_len,
        max_lag: geom.pdaf_max_lag,
        noise_floor_per_px,
        clipped_samples,
        total_samples,
    }
}

/// Summary extracted strictly from a hardware `CalcSadAndSsd` lag-sweep curve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SadCurveSummary {
    pub best_index: usize,
    pub best_lag: i32,
    pub subpixel_disparity_px: f64,
    pub best_sad: u32,
    pub second_sad: u32,
    pub max_sad: u32,
    pub second_best_ratio_q7: u8,
    pub at_boundary: bool,
}

/// Extracts sub-pixel SAD minimum and second-best correlation ambiguity ratio
/// (`Q0.7`, `[0, 127]`) from a stock `ZafCorrelationBase::CalcSadAndSsd` curve.
pub fn analyze_sad_curve(
    sad_curve: &[u32],
    max_lag: usize,
    window_len: usize,
    noise_floor_per_px: u16,
) -> SadCurveSummary {
    assert_eq!(sad_curve.len(), 2 * max_lag + 1);
    let n = sad_curve.len();
    let mut best_i = 0usize;
    let mut best_sad = u32::MAX;
    let mut max_sad = 0u32;
    for (i, &s) in sad_curve.iter().enumerate() {
        if s < best_sad {
            best_sad = s;
            best_i = i;
        }
        if s > max_sad {
            max_sad = s;
        }
    }

    let at_boundary = best_i == 0 || best_i + 1 == n;
    let sub = if at_boundary {
        0.0
    } else {
        let ym = f64::from(sad_curve[best_i - 1]);
        let y0 = f64::from(sad_curve[best_i]);
        let yp = f64::from(sad_curve[best_i + 1]);
        let denom = ym - 2.0 * y0 + yp;
        if denom.abs() <= 1e-9 {
            0.0
        } else {
            (0.5 * (ym - yp) / denom).clamp(-0.5, 0.5)
        }
    };
    let best_lag = (best_i as isize - max_lag as isize) as i32;
    let subpixel_disparity_px = f64::from(best_lag) + sub;

    // Detect distinct prominent secondary local minima (periodic aliases, dual
    // FG/BG peaks, or multi-dip noise); fall back to curve ceiling `max_sad` so
    // clean unimodal edges/ramps have tiny `best_sad / max_sad` while flat
    // horizontal/noise curves have `best_sad / max_sad` near 1.0 (127 in Q0.7).
    let span = max_sad.saturating_sub(best_sad);
    let noise_ripple = ((window_len as f64).sqrt() * f64::from(noise_floor_per_px) * 0.5)
        .round()
        .max(2.0) as u32;
    let prom_min = (span / 25).max(noise_ripple);

    let mut second_sad = max_sad;
    for i in 0..n {
        if i.abs_diff(best_i) < 2 {
            continue;
        }
        let is_local_min = if i == 0 {
            n >= 2 && sad_curve[0] < sad_curve[1]
        } else if i + 1 == n {
            n >= 2 && sad_curve[n - 1] < sad_curve[n - 2]
        } else {
            sad_curve[i] <= sad_curve[i - 1]
                && sad_curve[i] <= sad_curve[i + 1]
                && (sad_curve[i] < sad_curve[i - 1] || sad_curve[i] < sad_curve[i + 1])
        };
        if !is_local_min {
            continue;
        }
        let (lo, hi) = (i.min(best_i), i.max(best_i));
        let ridge = sad_curve[lo..=hi].iter().copied().max().unwrap_or(max_sad);
        if ridge.saturating_sub(sad_curve[i]) >= prom_min && sad_curve[i] < second_sad {
            second_sad = sad_curve[i];
        }
    }
    // Boundary-pinned minima (`|best_lag| == max_lag`) are saturated or unbracketed.
    if at_boundary && n >= 3 {
        let neighbor = if best_i == 0 {
            sad_curve[2]
        } else {
            sad_curve[n - 3]
        };
        second_sad = second_sad.min(neighbor);
    }

    let ratio = if second_sad == 0 {
        127u8
    } else {
        ((u64::from(best_sad) * 128) / u64::from(second_sad)).min(127) as u8
    };

    SadCurveSummary {
        best_index: best_i,
        best_lag,
        subpixel_disparity_px,
        best_sad,
        second_sad,
        max_sad,
        second_best_ratio_q7: ratio,
        at_boundary,
    }
}

/// Execution mode for an [`A7RtosAfRunner`] instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RunnerMode {
    /// Unedited stock `A7RTOS` image (zero caves, zero hooks).
    Stock,
    /// Cave-patched `A7RTOS` image with all cave `enabled = false` flags (pass-through audit).
    PatchedDisabled,
    /// Cave-patched `A7RTOS` image with `PhaseConf-MLP` (and optional `SwFocusLimiter`) active.
    PatchedActive {
        operating: PhaseConfOperatingConfig,
        limiter: LimiterPreset,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BodyMapping {
    camera: CameraModel,
    firmware: FirmwareModel,
    gr3_project: Option<ProjectId>,
}

impl BodyMapping {
    const ALL: [Self; 3] = [
        Self {
            camera: CameraModel::Kb588,
            firmware: FirmwareModel::Gr3V221,
            gr3_project: Some(ProjectId::Kb588Gr3),
        },
        Self {
            camera: CameraModel::Kb609,
            firmware: FirmwareModel::Gr3xV171,
            gr3_project: Some(ProjectId::Kb609Gr3x),
        },
        Self {
            camera: CameraModel::Kb636,
            firmware: FirmwareModel::Gr4V121,
            gr3_project: None,
        },
    ];

    fn operating_from(self, w: &PhaseConfMlpWeights) -> PhaseConfOperatingConfig {
        match self.camera {
            CameraModel::Kb588 => w.operating_gr3,
            CameraModel::Kb609 => w.operating_gr3x,
            CameraModel::Kb636 => w.operating_gr4,
        }
    }
}

/// Per-zone ZAF decision produced by executing stock/patched `A7RTOS` in Unicorn.
#[derive(Debug, Clone, PartialEq)]
pub struct ZafZoneDecision {
    pub zone_id: u8,
    pub gate_passed: bool,
    pub threshold: u32,
    pub left_contrast: u32,
    pub right_contrast: u32,
    pub raw_right_contrast: u32,
    pub best_sad: u32,
    pub second_best_ratio_q7: u8,
    pub noise_floor_per_px: u16,
    pub disparity_px: f64,
    pub phase_defocus_um: f64,
    pub at_boundary: bool,
    pub features_q7: [i8; 8],
    pub confidence_q8: Option<u8>,
    pub contrast_instructions: u64,
    pub sad_instructions: u64,
    pub defocus_instructions: u64,
}

/// Complete ZAF evaluation across all active PDAF subwindows of one frame.
#[derive(Debug, Clone, PartialEq)]
pub struct ZafFrameDecision {
    pub zones: Vec<ZafZoneDecision>,
    pub winner_zone_idx: Option<usize>,
    pub select_instructions: u64,
    pub total_instructions: u64,
}

/// Dynamic ARMv7/VFPv4/NEON instruction and audit telemetry accumulated per trial.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrialArmTelemetry {
    pub total_calls: u64,
    pub total_instructions: u64,
    pub zaf_contrast_calls: u64,
    pub zaf_contrast_instructions: u64,
    pub max_single_zaf_contrast_instructions: u64,
    pub zaf_sad_calls: u64,
    pub zaf_sad_instructions: u64,
    pub zaf_select_calls: u64,
    pub zaf_select_instructions: u64,
    pub zaf_defocus_calls: u64,
    pub zaf_defocus_instructions: u64,
    pub caf_peak_calls: u64,
    pub caf_peak_instructions: u64,
    pub limiter_calls: u64,
    pub limiter_instructions: u64,
    pub max_single_limiter_instructions: u64,
    pub limiter_clamps_applied: u64,
    pub limiter_backlash_applied: u64,
    /// Any AAPCS `r4..r11`/`d8..d15`, `sp`, CPSR, stack-redzone, or write-audit error.
    pub abi_safety_violations: u64,
}

/// Per-trial ZAF gating and phase-accuracy oracle counts (computed strictly post-step).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct TrialZafOracle {
    pub active_zones: u32,
    pub true_edge_zones: u32,
    pub unreliable_zones: u32,
    pub accepted_zones: u32,
    pub true_accepts: u32,
    pub false_accepts: u32,
    pub has_pdaf: bool,
    pub winner_accepted: bool,
    pub winner_is_true_edge: bool,
    pub winner_phase_abs_err_um: Option<f64>,
    pub used_cdaf_sweep: bool,
}

/// Complete outcome of one Unicorn firmware-in-the-loop 2D RGB-D trial.
#[derive(Debug, Clone, PartialEq)]
pub struct UnicornTrialRecord {
    pub scene_id: String,
    pub subject_depth_m: f64,
    pub ev: f64,
    pub initial_optical_um: f64,
    pub outcome: TrialOutcome,
    pub zaf_oracle: TrialZafOracle,
    pub arm: TrialArmTelemetry,
    /// Initial-frame per-zone decisions (used to assert pass-through bit-identity).
    zaf_zones: Vec<ZafZoneDecision>,
    zaf_winner: Option<usize>,
}

/// Thread-local Unicorn firmware-in-the-loop AF runner for one GR body and mode.
struct A7RtosAfRunner {
    body: BodyMapping,
    spec: CameraSpec,
    mode: RunnerMode,
    harness: RtosHarness,
    weights: Option<PhaseConfMlpWeights>,
    /// Verified from unstubbed `SystemConfig::SetupProjectType` + `CafProjectDependData`.
    gr3_probe: Option<RuntimeModelProbeOutput>,
    /// Verified from stock `ZafCorrelation::ScaleContrastThreshold` (`mode=1` -> `960`, `mode=0` -> `576`).
    gr3_scaled_thr_mode1: Option<u16>,
    noisy_full: Vec<f32>,
    noisy_left: Vec<f32>,
    noisy_right: Vec<f32>,
}

impl A7RtosAfRunner {
    fn new(
        body: BodyMapping,
        image: A7RtosImage,
        mode: RunnerMode,
        weights: Option<PhaseConfMlpWeights>,
    ) -> Result<Self, RtosBenchError> {
        let spec = body.camera.spec();
        let mut harness = RtosHarness::new(image)?;
        let (gr3_probe, gr3_scaled_thr_mode1) = if let Some(pid) = body.gr3_project {
            // Execute real unstubbed KB588 (GR III) vs KB609 (GR IIIx) setup and
            // model-dependent CAF + stepper table dispatch in `.data` (`0x55018d38`).
            let probe = exec_gr3_runtime_model_probe(&mut harness, pid)?;
            if probe.project_type_enum != pid.expected_project_type_enum()
                || (probe.focal_length_mm - pid.expected_focal_length_mm()).abs() > 1e-4
            {
                return Err(RtosBenchError::Invariant {
                    detail: format!(
                        "runtime project dispatch mismatch for {pid:?}: enum={}, focal={}",
                        probe.project_type_enum, probe.focal_length_mm
                    ),
                });
            }
            let (thr0, _) = exec_gr3_zaf_scale_contrast_threshold(&mut harness, 0, 0)?;
            let (thr1, _) = exec_gr3_zaf_scale_contrast_threshold(&mut harness, 1, 0)?;
            if thr0 != 576 || thr1 != 960 {
                return Err(RtosBenchError::Invariant {
                    detail: format!(
                        "unexpected ScaleContrastThreshold on {pid:?}: mode0={thr0}, mode1={thr1}"
                    ),
                });
            }
            (Some(probe), Some(thr1))
        } else {
            (None, None)
        };

        Ok(Self {
            body,
            spec,
            mode,
            harness,
            weights,
            gr3_probe,
            gr3_scaled_thr_mode1,
            noisy_full: Vec::new(),
            noisy_left: Vec::new(),
            noisy_right: Vec::new(),
        })
    }

    /// Evaluates one active PDAF subwindow using literal `A7RTOS` ARM32+VFPv4+NEON code.
    fn eval_zaf_zone(
        &mut self,
        zone_id: u8,
        tile: &QuantizedPdafTile,
        k_pd_um_per_px: f64,
        arm: &mut TrialArmTelemetry,
    ) -> Result<ZafZoneDecision, RtosBenchError> {
        let sweep = exec_zaf_calc_sad_and_ssd_sweep(
            &mut self.harness,
            &tile.left_strip,
            &tile.right_strip,
            tile.window_len,
            tile.max_lag,
        )?;
        arm.total_calls += u64::from(sweep.calls);
        arm.total_instructions += sweep.total_instructions;
        arm.zaf_sad_calls += u64::from(sweep.calls);
        arm.zaf_sad_instructions += sweep.total_instructions;

        let sad = analyze_sad_curve(
            &sweep.sad_curve,
            tile.max_lag,
            tile.window_len,
            tile.noise_floor_per_px,
        );

        let half_lag = tile.max_lag.div_ceil(2) as isize;
        let d = sad.best_lag as isize;
        let d_l = d.div_euclid(2);
        let d_r = d - d_l;
        let ls = (half_lag - d_l) as usize;
        let rs = (half_lag + d_r) as usize;
        let left_win = &tile.left_strip[ls..ls + tile.window_len];
        let right_win = &tile.right_strip[rs..rs + tile.window_len];

        let left_hint = reference_first_diff(left_win);
        let raw_right = reference_first_diff(right_win);
        let host_feat = extract_phase_conf_features_q7(
            raw_right,
            right_win,
            (tile.window_len.saturating_sub(1)) as u32,
            1,
            tile.noise_floor_per_px,
            sad.second_best_ratio_q7,
            left_hint,
        );

        let allow_tel = match self.mode {
            RunnerMode::Stock => false,
            RunnerMode::PatchedDisabled => {
                set_zaf_conf_config(&mut self.harness, ZafConfConfig::disabled())?;
                false
            }
            RunnerMode::PatchedActive { operating, .. } => {
                set_zaf_conf_config(
                    &mut self.harness,
                    ZafConfConfig {
                        enabled: true,
                        min_confidence_q8: operating.min_confidence_q8,
                        second_best_ratio_q7: sad.second_best_ratio_q7,
                        max_flip_pct_q7: operating.max_flip_pct_q7,
                        noise_floor_per_px: tile.noise_floor_per_px,
                        left_contrast_hint: left_hint,
                        soft_attenuate: operating.soft_attenuate,
                    },
                )?;
                true
            }
        };

        let (gate_passed, threshold, left_contrast, right_contrast, contrast_instructions) =
            match self.body.firmware {
                FirmwareModel::Gr3V221 | FirmwareModel::Gr3xV171 => {
                    // Stock GR III v2.21 / GR IIIx v1.71 single-AF ZAF contrast gate: 600 / 69
                    // (1.0x mode-1 gain `960/960` verified via `ScaleContrastThreshold`).
                    let gain_num = u32::from(self.gr3_scaled_thr_mode1.unwrap_or(960));
                    let thr = (((tile.window_len as u32) * 600 * gain_num) / 960) / 69;
                    let out = exec_gr3_zaf_shifted_lr_contrast(
                        &mut self.harness,
                        left_win,
                        right_win,
                        0,
                        allow_tel,
                    )?;
                    let pass = out.left_contrast > thr && out.right_contrast > thr;
                    (
                        pass,
                        thr,
                        out.left_contrast,
                        out.right_contrast,
                        out.instructions,
                    )
                }
                FirmwareModel::Gr4V121 => {
                    let out = exec_gr4_zaf_contrast_gate(
                        &mut self.harness,
                        0,
                        left_win,
                        right_win,
                        allow_tel,
                    )?;
                    (
                        out.gate_passed,
                        u32::from(out.threshold),
                        out.left_contrast,
                        out.right_contrast,
                        out.instructions,
                    )
                }
            };

        if left_contrast != left_hint {
            return Err(RtosBenchError::Invariant {
                detail: format!(
                    "stock left CalcFirstDiff ({left_contrast}) != oracle ({left_hint})"
                ),
            });
        }

        arm.total_calls += 1;
        arm.total_instructions += contrast_instructions;
        arm.zaf_contrast_calls += 1;
        arm.zaf_contrast_instructions += contrast_instructions;
        arm.max_single_zaf_contrast_instructions = arm
            .max_single_zaf_contrast_instructions
            .max(contrast_instructions);

        let confidence_q8 = if allow_tel {
            let tel = read_zaf_conf_telemetry(&self.harness)?;
            if tel.raw_contrast != raw_right
                || tel.max_adj_diff != host_feat.max_adj_diff
                || tel.sign_flips != host_feat.sign_flips
            {
                return Err(RtosBenchError::Invariant {
                    detail: format!(
                        "cave NEON feature mismatch vs host Q7 mirror: tel={tel:?}, host={host_feat:?}"
                    ),
                });
            }
            if let Some(w) = &self.weights {
                let (exp_logit, exp_conf) = w.eval_q7(host_feat.features_q7);
                if tel.mlp_logit_q7 != exp_logit || tel.confidence_q8 != exp_conf {
                    return Err(RtosBenchError::Invariant {
                        detail: format!(
                            "cave NEON PhaseConf-MLP mismatch: got ({}, {}), expected ({exp_logit}, {exp_conf})",
                            tel.mlp_logit_q7, tel.confidence_q8
                        ),
                    });
                }
            }
            Some(tel.confidence_q8)
        } else {
            None
        };

        // Phase-to-defocus (µm): literal GR IV VFPv4 cubic `ZafDefocus::PhaseToDefocusUm`
        // (`0x53636690`, reading `.rodata` `0x53ee2258`) on GR IV; identical stock
        // `defocus_poly_normal` VFPv4 cubic with half-away-from-zero rounding on GR III/IIIx.
        let (phase_defocus_um, defocus_instructions) = match self.body.firmware {
            FirmwareModel::Gr4V121 => {
                let phase_q8 = (sad.subpixel_disparity_px * 256.0).round() as i32;
                let pitch_scale = (k_pd_um_per_px / 256.0) as f32;
                let (um, insns) = exec_gr4_zaf_phase_to_defocus_um(
                    &mut self.harness,
                    phase_q8,
                    pitch_scale,
                    0,
                    0,
                )?;
                arm.total_calls += 1;
                arm.total_instructions += insns;
                arm.zaf_defocus_calls += 1;
                arm.zaf_defocus_instructions += insns;
                (f64::from(um), insns)
            }
            FirmwareModel::Gr3V221 | FirmwareModel::Gr3xV171 => {
                let phase_q8 = (sad.subpixel_disparity_px * 256.0).round() as i32;
                let pitch_scale = (k_pd_um_per_px / 256.0) as f32;
                let [c0, c1, c2] = self.spec.pdaf.defocus_poly_normal;
                let x = (phase_q8 as f32) * pitch_scale;
                let poly = f64::from(c0) * f64::from(x)
                    + f64::from(c1 * x * x)
                    + f64::from(c2 * x * x * x);
                let rounded = if poly >= 0.0 {
                    (poly + 0.5).floor()
                } else {
                    (poly - 0.5).ceil()
                };
                (rounded.clamp(-65_535.0, 65_535.0), 0)
            }
        };

        Ok(ZafZoneDecision {
            zone_id,
            gate_passed,
            threshold,
            left_contrast,
            right_contrast,
            raw_right_contrast: raw_right,
            best_sad: sad.best_sad,
            second_best_ratio_q7: sad.second_best_ratio_q7,
            noise_floor_per_px: tile.noise_floor_per_px,
            disparity_px: sad.subpixel_disparity_px,
            phase_defocus_um,
            at_boundary: sad.at_boundary,
            features_q7: host_feat.features_q7,
            confidence_q8,
            contrast_instructions,
            sad_instructions: sweep.total_instructions,
            defocus_instructions,
        })
    }

    /// Evaluates all in-coverage PDAF zones in the 3x3 ROI and arbitrates the
    /// winner via literal stock `ZafCorrelation::SelectBetterCandidate`.
    fn eval_zaf_frame(
        &mut self,
        frame: &NoiselessFrame,
        geom: &PatchGeometry,
        exposure: &CalibratedExposure,
        roi_bbox_norm: [f64; 4],
        rng: &mut SimRng,
        arm: &mut TrialArmTelemetry,
    ) -> Result<ZafFrameDecision, RtosBenchError> {
        let coadd = 1u8;
        let centers = roi_tile_centers_norm(roi_bbox_norm);
        let any_pdaf = centers
            .iter()
            .any(|&[nx, ny]| self.spec.pdaf.contains_normalized(nx, ny));
        let (Some(pl), Some(pr)) = (frame.pdaf_left.as_deref(), frame.pdaf_right.as_deref()) else {
            return Ok(ZafFrameDecision {
                zones: Vec::new(),
                winner_zone_idx: None,
                select_instructions: 0,
                total_instructions: 0,
            });
        };
        if !any_pdaf {
            return Ok(ZafFrameDecision {
                zones: Vec::new(),
                winner_zone_idx: None,
                select_instructions: 0,
                total_instructions: 0,
            });
        }

        self.noisy_left.resize(pl.len(), 0.0);
        self.noisy_right.resize(pr.len(), 0.0);
        exposure.sample_noisy_into(
            pl,
            &mut self.noisy_left,
            PDAF_HALF_PUPIL_THROUGHPUT,
            coadd,
            rng,
        );
        exposure.sample_noisy_into(
            pr,
            &mut self.noisy_right,
            PDAF_HALF_PUPIL_THROUGHPUT,
            coadd,
            rng,
        );

        let k_pd = split_pupil_k_pd_um_per_px(&self.spec.optics, exposure.aperture_f);
        let mut tiles: Vec<(u8, QuantizedPdafTile)> = Vec::with_capacity(9);
        for ty in 0..3 {
            for tx in 0..3 {
                let ti = ty * 3 + tx;
                let [nx, ny] = centers[ti];
                if !self.spec.pdaf.contains_normalized(nx, ny) {
                    continue;
                }
                let q = quantize_pdaf_tile_u16(
                    &self.noisy_left,
                    &self.noisy_right,
                    geom,
                    exposure,
                    coadd,
                    tx,
                    ty,
                );
                tiles.push((ti as u8, q));
            }
        }

        let insn_before = arm.total_instructions;
        let mut zones = Vec::with_capacity(tiles.len());
        for (zone_id, q) in &tiles {
            zones.push(self.eval_zaf_zone(*zone_id, q, k_pd, arm)?);
        }

        // Arbitrate accepted zones with literal stock `ZafCorrelation::SelectBetterCandidate`.
        let mut has_best = false;
        let mut best_sad = 0u32;
        let mut best_contrast = 0u32;
        let mut best_idx: Option<usize> = None;
        let mut select_instructions = 0u64;

        for (idx, z) in zones.iter().enumerate() {
            if !z.gate_passed {
                continue;
            }
            let cand_contrast = ((z.left_contrast + z.right_contrast) >> 1).max(1);
            let cand_sad = z.best_sad.max(1);
            let out = exec_zaf_select_better_candidate(
                &mut self.harness,
                ZafCandidateInput {
                    has_existing_best: has_best,
                    best_sad,
                    best_contrast,
                    best_tag: best_idx.unwrap_or(0) as u32,
                    cand_sad,
                    cand_contrast,
                    cand_tag: idx as u32,
                },
            )?;
            arm.total_calls += 1;
            arm.total_instructions += out.instructions;
            arm.zaf_select_calls += 1;
            arm.zaf_select_instructions += out.instructions;
            select_instructions += out.instructions;

            has_best = out.has_best;
            best_sad = out.selected_sad;
            best_contrast = out.selected_contrast;
            best_idx = Some(out.selected_tag as usize);
        }

        Ok(ZafFrameDecision {
            zones,
            winner_zone_idx: best_idx,
            select_instructions,
            total_instructions: arm.total_instructions - insn_before,
        })
    }

    fn sample_cdaf(
        &mut self,
        frame: &NoiselessFrame,
        geom: &PatchGeometry,
        exposure: &CalibratedExposure,
        coadd: u8,
        rng: &mut SimRng,
    ) -> CdafSample {
        self.noisy_full.resize(frame.full.len(), 0.0);
        exposure.sample_noisy_into(&frame.full, &mut self.noisy_full, 1.0, coadd, rng);
        compute_cdaf_2d(&self.noisy_full, geom, exposure, coadd).0
    }

    /// Refines a candidate index on a CDAF `f32` curve using literal stock GR III/IIIx
    /// VFPv4 `CafDetection::RefinePeakIndex` (`0x5340e4ac`) and its exact `f32`
    /// comparison on GR IV.
    fn refine_caf_peak(
        &mut self,
        curve: &[f32],
        candidate_idx: usize,
        arm: &mut TrialArmTelemetry,
    ) -> Result<usize, RtosBenchError> {
        if curve.is_empty() || candidate_idx == 0 {
            return Ok(0);
        }
        match self.body.firmware {
            FirmwareModel::Gr3V221 | FirmwareModel::Gr3xV171 => {
                let (idx, insns) =
                    exec_gr3_caf_refine_peak_index(&mut self.harness, curve, candidate_idx as u32)?;
                arm.total_calls += 1;
                arm.total_instructions += insns;
                arm.caf_peak_calls += 1;
                arm.caf_peak_instructions += insns;
                Ok(idx as usize)
            }
            FirmwareModel::Gr4V121 => {
                if curve[candidate_idx - 1] > curve[candidate_idx] {
                    Ok(candidate_idx - 1)
                } else {
                    Ok(candidate_idx)
                }
            }
        }
    }

    /// Executes stock/patched `CafProcess::UpdateFocusLimitState` (`0x533f4a50`,
    /// BL hook `0x533f4a6c` -> `gr_cave_sw_focus_limiter`) on GR III / GR IIIx
    /// to update limiter state and clamp `candidate_pulse` within hardware endstops.
    fn eval_focus_limiter(
        &mut self,
        candidate_pulse: i32,
        last_dir: MotorDir,
        um_per_pulse: f64,
        arm: &mut TrialArmTelemetry,
    ) -> Result<(i32, i32, i32), RtosBenchError> {
        let hw_hi = i32::from(self.spec.lens.soft_max_pulse);
        if self.body.gr3_project.is_none() {
            return Ok((0, hw_hi, candidate_pulse.clamp(0, hw_hi)));
        }

        let caf_in = CafFocusLimitInput {
            stock_prop_mode: 0, // stock GR III / GR IIIx has no exposed SwFocusLimiter
            prev_scan_state: 0,
            af_area_state: 1,
            range_substate: 2,
            far_side_flag: matches!(last_dir, MotorDir::Far),
        };
        let last_dir_i8 = match last_dir {
            MotorDir::Near => 1,
            MotorDir::Far => -1,
        };

        let (allow_tel, win_lo, win_hi) = match self.mode {
            RunnerMode::Stock => (false, 0, hw_hi),
            RunnerMode::PatchedDisabled => {
                set_sw_focus_limiter_config(&mut self.harness, SwFocusLimiterConfig::disabled())?;
                (false, 0, hw_hi)
            }
            RunnerMode::PatchedActive { limiter, .. } => {
                let (ov_mode, lo, hi) = limiter.pulse_window(&self.spec, um_per_pulse);
                if ov_mode == FocusLimitMode::Off {
                    set_sw_focus_limiter_config(
                        &mut self.harness,
                        SwFocusLimiterConfig::disabled(),
                    )?;
                    (false, 0, hw_hi)
                } else {
                    set_sw_focus_limiter_config(
                        &mut self.harness,
                        SwFocusLimiterConfig {
                            enabled: true,
                            override_mode: ov_mode,
                            last_move_dir: last_dir_i8,
                            backlash_pulses: self.spec.lens.backlash_pulses.min(24) as u8,
                            min_pulse: lo,
                            max_pulse: hi,
                            hw_min_pulse: 0,
                            hw_max_pulse: hw_hi,
                            candidate_pulse,
                        },
                    )?;
                    (true, lo, hi)
                }
            }
        };

        let out = exec_gr3_caf_update_focus_limit(&mut self.harness, caf_in, allow_tel)?;
        arm.total_calls += 1;
        arm.total_instructions += out.instructions;
        arm.limiter_calls += 1;
        arm.limiter_instructions += out.instructions;
        arm.max_single_limiter_instructions =
            arm.max_single_limiter_instructions.max(out.instructions);

        if allow_tel {
            let tel = read_sw_focus_limiter_telemetry(&self.harness)?;
            if tel.clamped_pulse < 0
                || tel.clamped_pulse > hw_hi
                || tel.compensated_pulse < 0
                || tel.compensated_pulse > hw_hi
            {
                return Err(RtosBenchError::Invariant {
                    detail: format!(
                        "SwFocusLimiter cave exceeded factory soft bounds [0, {hw_hi}]: {tel:?}"
                    ),
                });
            }
            if tel.clamp_applied {
                arm.limiter_clamps_applied += 1;
            }
            if tel.backlash_applied {
                arm.limiter_backlash_applied += 1;
            }
            Ok((win_lo, win_hi, tel.clamped_pulse))
        } else {
            if out.macro_limit_active || out.range_limit_notified {
                return Err(RtosBenchError::Invariant {
                    detail: format!("stock/disabled limiter unexpectedly active: {out:?}"),
                });
            }
            Ok((0, hw_hi, candidate_pulse.clamp(0, hw_hi)))
        }
    }

    /// Computes stock 1-leg nominal backlash motor command for a desired optical pulse.
    fn one_leg_motor_target(&self, plant: &LeadscrewPlant, desired_opt_pulse: i32) -> i32 {
        let lash = i32::from(self.spec.lens.backlash_pulses);
        let cur_opt = match plant.dir() {
            MotorDir::Near => plant.motor_pulse(),
            MotorDir::Far => plant.motor_pulse() + lash,
        };
        let raw = if desired_opt_pulse > cur_opt {
            desired_opt_pulse
        } else if desired_opt_pulse < cur_opt {
            desired_opt_pulse - lash
        } else {
            plant.motor_pulse()
        };
        self.spec.lens.clamp_pulse(raw)
    }

    fn nominal_opt_pulse(&self, plant: &LeadscrewPlant) -> i32 {
        let lash = i32::from(self.spec.lens.backlash_pulses);
        match plant.dir() {
            MotorDir::Near => plant.motor_pulse(),
            MotorDir::Far => plant.motor_pulse() + lash,
        }
    }

    /// Runs one deterministic closed-loop 2D real-image trial executing literal
    /// stock or cave-patched `A7RTOS` functions in Unicorn.
    fn run_trial(
        &mut self,
        scene: &PreparedRgbdScene,
        exposure: &CalibratedExposure,
        seed: u64,
    ) -> Result<UnicornTrialRecord, RtosBenchError> {
        let mut rng = SimRng::from_seed(seed);
        let max_drift = if self.spec.lens.backlash_pulses >= 20 {
            4
        } else {
            2
        };
        let drift = rng.int_inclusive(-max_drift, max_drift);
        let plant_cfg = PlantConfig::from_spec(&self.spec).with_backlash_drift(drift);
        let um_pp = plant_cfg.um_per_pulse;

        // Identical initial defocus distribution to `gr_sim_eval::run_rgbd_trial`:
        // 70% moderate defocus (60..320 um), 30% cold-start across 0.45 m..infinity.
        let init_um = if rng.uniform(0.0, 1.0) < 0.70 {
            let mag = rng.uniform(60.0, 320.0);
            let sign = if rng.uniform(0.0, 1.0) < 0.5 {
                -1.0
            } else {
                1.0
            };
            let cand = scene.subject_z_um + sign * mag;
            if cand < 0.0 {
                scene.subject_z_um + mag
            } else {
                cand
            }
        } else {
            rng.uniform(0.0, self.spec.optics.extension_um(0.45))
        };
        let soft_max = i32::from(self.spec.lens.soft_max_pulse);
        let init_pulse = ((init_um / um_pp).round() as i32).clamp(0, soft_max);
        let init_dir = if rng.uniform(0.0, 1.0) < 0.5 {
            MotorDir::Near
        } else {
            MotorDir::Far
        };

        let mut plant = LeadscrewPlant::new(plant_cfg, init_pulse, init_dir);
        let initial_optical_um = plant.optical_um();
        let geom = *scene.renderer.patch().geom();
        let dt = exposure.tier.frame_dt_ms();
        let lens = self.spec.lens;
        let mut arm = TrialArmTelemetry::default();

        // 1. Evaluate stock/patched `CafProcess::UpdateFocusLimitState` at half-press.
        let cur_opt0 = self.nominal_opt_pulse(&plant);
        let (win_lo, win_hi, _) =
            self.eval_focus_limiter(cur_opt0, plant.dir(), um_pp, &mut arm)?;

        // 2. Half-press exposure + literal `Zaf` phase evaluation across 3x3 subwindows.
        plant.advance_time_ms(dt);
        let frame0 = scene.renderer.frame_at_pulse(plant.optical_pulse());
        let _cdaf0 = self.sample_cdaf(&frame0, &geom, exposure, 1, &mut rng);
        let zaf = self.eval_zaf_frame(
            &frame0,
            &geom,
            exposure,
            scene.roi_bbox_norm,
            &mut rng,
            &mut arm,
        )?;

        // Record post-hoc per-zone ZAF gating oracle (never consulted by AF control).
        // A zone is a "true edge" iff its single-shot stock SAD phase jump lands within
        // 1.5x critical CoC half-DoF (the local CAF fine-confirm capture basin).
        let true_edge_tol_um = 1.5 * exposure.aperture_f * self.spec.optics.coc_crit_um;
        let mut zaf_oracle = TrialZafOracle {
            active_zones: zaf.zones.len() as u32,
            has_pdaf: !zaf.zones.is_empty(),
            ..TrialZafOracle::default()
        };
        for z in &zaf.zones {
            let err_um = (initial_optical_um + z.phase_defocus_um - scene.subject_z_um).abs();
            let is_true = err_um <= true_edge_tol_um;
            if is_true {
                zaf_oracle.true_edge_zones += 1;
            } else {
                zaf_oracle.unreliable_zones += 1;
            }
            if z.gate_passed {
                zaf_oracle.accepted_zones += 1;
                if is_true {
                    zaf_oracle.true_accepts += 1;
                } else {
                    zaf_oracle.false_accepts += 1;
                }
            }
        }

        let mut status = AfStatus::Failed;
        if let Some(win_idx) = zaf.winner_zone_idx {
            let winner = &zaf.zones[win_idx];
            let win_err = (initial_optical_um + winner.phase_defocus_um - scene.subject_z_um).abs();
            zaf_oracle.winner_accepted = true;
            zaf_oracle.winner_is_true_edge = win_err <= true_edge_tol_um;
            zaf_oracle.winner_phase_abs_err_um = Some(win_err);

            // Stock ZAF phase jump (clamped via SwFocusLimiter cave when active) ->
            // mandatory stock CAF fine-confirm wobble with `CafDetection::RefinePeakIndex`.
            let dp = (winner.phase_defocus_um / um_pp).round() as i32;
            let raw_tgt = cur_opt0 + dp;
            let (_, _, tgt_opt) = if win_lo > 0 || win_hi < soft_max {
                self.eval_focus_limiter(raw_tgt, plant.dir(), um_pp, &mut arm)?
            } else {
                (win_lo, win_hi, raw_tgt.clamp(win_lo, win_hi))
            };
            let cmd = self.one_leg_motor_target(&plant, tgt_opt);
            plant.move_to(cmd, lens.max_slew_pps, false);

            let fine_step = ((24.0 / um_pp).round() as i32).max(2);
            let mut dir = 1i32;
            let mut flipped = false;
            let mut prev_fv = -1.0f32;
            let mut prev_opt = tgt_opt;
            let mut best_opt = tgt_opt;
            let mut best_fv = -1.0f32;

            for iter in 0..=10usize {
                plant.advance_time_ms(dt);
                if plant.time_ms() >= STOCK_AF_TIMEOUT_MS {
                    status = AfStatus::Failed;
                    break;
                }
                let f = scene.renderer.frame_at_pulse(plant.optical_pulse());
                let cdaf = self.sample_cdaf(&f, &geom, exposure, 1, &mut rng);
                let fv = cdaf.fv_hi as f32;
                let cur_opt = self.nominal_opt_pulse(&plant);

                if iter == 0 {
                    prev_fv = fv;
                    prev_opt = cur_opt;
                    best_fv = fv;
                    best_opt = cur_opt;
                } else if fv < prev_fv * 0.96 {
                    if iter == 1 && !flipped {
                        dir = -dir;
                        flipped = true;
                    } else {
                        let pair = [prev_fv, fv];
                        let pick = self.refine_caf_peak(&pair, 1, &mut arm)?;
                        let cand_opt = if pick == 0 { prev_opt } else { cur_opt };
                        let lock_opt = if pair[pick] >= best_fv {
                            cand_opt
                        } else {
                            best_opt
                        };
                        let m = self.one_leg_motor_target(&plant, lock_opt);
                        plant.move_to(m, lens.scan_max_pps, false);
                        status = AfStatus::Locked;
                        break;
                    }
                } else {
                    prev_fv = fv;
                    prev_opt = cur_opt;
                    if fv > best_fv {
                        best_fv = fv;
                        best_opt = cur_opt;
                    }
                }

                if iter == 10 {
                    status = AfStatus::Failed;
                    break;
                }
                let next_opt = (cur_opt + dir * fine_step).clamp(win_lo, win_hi);
                if next_opt == cur_opt {
                    if !flipped {
                        dir = -dir;
                        flipped = true;
                        let rev_opt = (cur_opt + dir * fine_step).clamp(win_lo, win_hi);
                        let m = self.one_leg_motor_target(&plant, rev_opt);
                        plant.move_to(m, lens.scan_max_pps, false);
                    } else {
                        let m = self.one_leg_motor_target(&plant, best_opt);
                        plant.move_to(m, lens.scan_max_pps, false);
                        status = AfStatus::Locked;
                        break;
                    }
                } else {
                    let m = self.one_leg_motor_target(&plant, next_opt);
                    plant.move_to(m, lens.scan_max_pps, false);
                }
            }
        } else {
            // No PDAF zone passed: execute stock CAF contrast sweep over `[sweep_lo, sweep_hi]`
            // using model-dependent `CafProjectDependData::{GetScanParam, GetDetectParam}`
            // (KB588 120/100 vs KB609 240/200) and VFPv4 `CafDetection::RefinePeakIndex`.
            zaf_oracle.used_cdaf_sweep = true;
            let row = AfFrameRateTier::from_ev(exposure.ev).caf_row();
            let cap_ratio = (f64::from(self.spec.caf.defoc_cap[row]) / 9_200.0).clamp(0.35, 1.0);
            let sweep_lo = win_lo;
            let sweep_hi = if win_lo > 0 || win_hi < soft_max {
                // Active SwFocusLimiter bounds the sweep directly.
                win_hi
            } else {
                ((soft_max as f64) * cap_ratio)
                    .round()
                    .clamp(40.0, soft_max as f64) as i32
            }
            .max(sweep_lo);

            // Step spacing incorporates real unstubbed KB588 (120) vs KB609 (240) scan_param:
            // GR IIIx 26.1 mm has ~2x optical stroke vs GR III 18.3 mm, so stock doubles
            // `CafProjectDependData::GetScanParam` (`120 -> 240`) to keep comparable frame count.
            let step_um = match &self.gr3_probe {
                Some(p) if p.caf_params_by_mode[0].scan_param >= 200 => 76.0,
                Some(_) => 64.0,
                None => 64.0,
            };
            let step_pulses = ((step_um / um_pp).round() as i32).max(3);
            let confirm = f64::from(self.spec.caf.confirm_steps[row]);
            let min_ratio = 1.10 + 0.015 * confirm;

            // Sweep from `sweep_lo` upward to `sweep_hi` (clamped via SwFocusLimiter if active).
            let m0 = self.one_leg_motor_target(&plant, sweep_lo);
            plant.move_to(m0, lens.max_slew_pps, true);

            let mut curve_fv: Vec<f32> = Vec::with_capacity(32);
            let mut curve_opt: Vec<i32> = Vec::with_capacity(32);
            let mut best_fv = -1.0f64;
            let mut best_nf = 1.0f64;
            let mut best_idx = 0usize;
            let mut drops = 0u32;
            let mut peak_opt: Option<i32> = None;

            for _ in 0..MAX_LOOP_STEPS {
                plant.advance_time_ms(dt);
                if plant.time_ms() >= STOCK_AF_TIMEOUT_MS {
                    break;
                }
                let f = scene.renderer.frame_at_pulse(plant.optical_pulse());
                let cdaf = self.sample_cdaf(&f, &geom, exposure, 1, &mut rng);
                let fv = 0.65 * cdaf.fv_hi + 0.35 * cdaf.fv_lo;
                let cur_opt = self.nominal_opt_pulse(&plant);
                let idx = curve_fv.len();
                curve_fv.push(fv as f32);
                curve_opt.push(cur_opt);

                if fv > best_fv * 1.03 {
                    best_fv = fv;
                    best_nf = cdaf.noise_floor_est;
                    best_idx = idx;
                    drops = 0;
                } else if best_fv > 0.0 && fv < best_fv * 0.88 {
                    drops += 1;
                    if drops >= 2 && best_fv > best_nf * min_ratio {
                        let cand = (best_idx + 1).min(curve_fv.len() - 1);
                        let refined = self.refine_caf_peak(&curve_fv, cand, &mut arm)?;
                        peak_opt = Some(curve_opt[refined]);
                        break;
                    }
                }

                if cur_opt >= sweep_hi {
                    // End-of-window peak check (e.g. close-up peak right inside limiter ceiling).
                    if best_fv > best_nf * (min_ratio + 0.12) && curve_fv.len() >= 2 {
                        let cand = (best_idx + 1).min(curve_fv.len() - 1);
                        let refined = self.refine_caf_peak(&curve_fv, cand, &mut arm)?;
                        peak_opt = Some(curve_opt[refined]);
                    }
                    break;
                }
                let raw_next = (cur_opt + step_pulses).min(sweep_hi);
                let next_opt = if win_lo > 0 || win_hi < soft_max {
                    self.eval_focus_limiter(raw_next, plant.dir(), um_pp, &mut arm)?
                        .2
                } else {
                    raw_next
                };
                if next_opt <= cur_opt {
                    break;
                }
                let m = self.one_leg_motor_target(&plant, next_opt);
                plant.move_to(m, lens.scan_max_pps, true);
            }

            // Short 2-point half-step fine CDAF refinement around the coarse sweep peak,
            // also selected through stock VFPv4 `CafDetection::RefinePeakIndex`.
            if let Some(coarse_opt) = peak_opt {
                let half = (step_pulses / 2).max(2);
                let lo_probe = (coarse_opt - half).clamp(sweep_lo, sweep_hi);
                let hi_probe = (coarse_opt + half).clamp(sweep_lo, sweep_hi);
                let mut fine_opts = vec![coarse_opt];
                let mut fine_fvs = vec![best_fv as f32];
                for probe in [lo_probe, hi_probe] {
                    if probe == coarse_opt || plant.time_ms() + dt >= STOCK_AF_TIMEOUT_MS {
                        continue;
                    }
                    let m = self.one_leg_motor_target(&plant, probe);
                    plant.move_to(m, lens.scan_max_pps, false);
                    plant.advance_time_ms(dt);
                    let f = scene.renderer.frame_at_pulse(plant.optical_pulse());
                    let cdaf = self.sample_cdaf(&f, &geom, exposure, 1, &mut rng);
                    let fv = (0.65 * cdaf.fv_hi + 0.35 * cdaf.fv_lo) as f32;
                    fine_opts.push(self.nominal_opt_pulse(&plant));
                    fine_fvs.push(fv);
                }
                let mut pick = 0usize;
                for i in 1..fine_fvs.len() {
                    let pair = [fine_fvs[pick], fine_fvs[i]];
                    if self.refine_caf_peak(&pair, 1, &mut arm)? == 1 {
                        pick = i;
                    }
                }
                if plant.time_ms() < STOCK_AF_TIMEOUT_MS {
                    let lock_opt = fine_opts[pick].clamp(sweep_lo, sweep_hi);
                    let m = self.one_leg_motor_target(&plant, lock_opt);
                    plant.move_to(m, lens.scan_max_pps, false);
                    status = AfStatus::Locked;
                }
            }
        }

        let final_optical_um = plant.optical_um();
        let defocus_err_um = final_optical_um - scene.subject_z_um;
        let blur_diameter_um = defocus_err_um.abs() / exposure.aperture_f;
        let mtf50_ratio = scene.mtf50_ratio_at_pulse(plant.optical_pulse(), blur_diameter_um);
        let closer_to_background = scene
            .bg_z_um
            .is_some_and(|z_bg| (final_optical_um - z_bg).abs() < defocus_err_um.abs());

        Ok(UnicornTrialRecord {
            scene_id: scene.id.clone(),
            subject_depth_m: scene.subject_depth_m,
            ev: exposure.ev,
            initial_optical_um,
            outcome: TrialOutcome {
                seed,
                model: self.spec.model,
                scenario: ScenarioKind::ALL[0],
                status,
                final_optical_um,
                target_um_at_exposure: scene.subject_z_um,
                defocus_err_um,
                blur_diameter_um,
                closer_to_background,
                mtf50_ratio,
                time_to_lock_ms: plant.time_ms(),
                reversals: plant.reversals(),
                total_pulses: plant.total_pulses(),
                clamped_cmds: plant.clamped_pulse_cmds() + plant.clamped_pps_cmds(),
                max_applied_pps: plant.max_applied_pps(),
                safety_ok: plant.verify_invariants().is_ok(),
            },
            zaf_oracle,
            arm,
            zaf_zones: zaf.zones,
            zaf_winner: zaf.winner_zone_idx,
        })
    }
}

fn assert_passthrough_identical(
    stock: &UnicornTrialRecord,
    disabled: &UnicornTrialRecord,
) -> Result<(), RtosBenchError> {
    if stock.outcome != disabled.outcome
        || stock.zaf_oracle != disabled.zaf_oracle
        || stock.zaf_winner != disabled.zaf_winner
        || stock.zaf_zones.len() != disabled.zaf_zones.len()
    {
        return Err(RtosBenchError::Invariant {
            detail: format!(
                "disabled-cave pass-through diverged from stock-unicorn on scene `{}` EV {:+.0}",
                stock.scene_id, stock.ev
            ),
        });
    }
    for (a, b) in stock.zaf_zones.iter().zip(disabled.zaf_zones.iter()) {
        if a.zone_id != b.zone_id
            || a.gate_passed != b.gate_passed
            || a.threshold != b.threshold
            || a.left_contrast != b.left_contrast
            || a.right_contrast != b.right_contrast
            || a.best_sad != b.best_sad
            || a.disparity_px.to_bits() != b.disparity_px.to_bits()
            || a.phase_defocus_um.to_bits() != b.phase_defocus_um.to_bits()
        {
            return Err(RtosBenchError::Invariant {
                detail: format!(
                    "disabled-cave zone {} diverged from stock-unicorn on scene `{}` EV {:+.0}",
                    a.zone_id, stock.scene_id, stock.ev
                ),
            });
        }
    }
    Ok(())
}

/// Aggregated ZAF gating accuracy metrics across a split, EV slice, or regime.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ZafGatingMetrics {
    pub trials: usize,
    pub trials_with_pdaf: usize,
    pub active_zones: u64,
    pub true_edge_zones: u64,
    pub unreliable_zones: u64,
    pub accepted_zones: u64,
    pub true_accepts: u64,
    pub false_accepts: u64,
    /// `false_accepts / unreliable_zones` (zone-level false-positive / false-accept rate).
    pub zone_false_accept_rate: f64,
    /// `false_accepts / accepted_zones` (fraction of accepted zones that are corrupt).
    pub accepted_false_discovery_rate: f64,
    /// `true_accepts / true_edge_zones` (zone-level true-edge recall).
    pub true_edge_recall: f64,
    /// Fraction of PDAF-covered trials where `SelectBetterCandidate` accepted a corrupt winner.
    pub trial_winner_false_accept_rate: f64,
    /// Fraction of PDAF-covered trials where `SelectBetterCandidate` accepted a true-edge winner.
    pub trial_winner_true_lock_rate: f64,
    /// Median absolute single-shot ZAF phase error (`µm`) across accepted winners.
    pub winner_median_phase_err_um: f64,
    /// Fraction of trials handed off cleanly to 2D CDAF sweep.
    pub cdaf_fallback_rate: f64,
}

fn summarize_zaf_gating(records: &[&UnicornTrialRecord]) -> ZafGatingMetrics {
    if records.is_empty() {
        return ZafGatingMetrics::default();
    }
    let mut m = ZafGatingMetrics {
        trials: records.len(),
        ..ZafGatingMetrics::default()
    };
    let mut bad_winners = 0u64;
    let mut good_winners = 0u64;
    let mut cdaf_sweeps = 0u64;
    let mut phase_errs: Vec<f64> = Vec::new();

    for r in records {
        let z = &r.zaf_oracle;
        m.active_zones += u64::from(z.active_zones);
        m.true_edge_zones += u64::from(z.true_edge_zones);
        m.unreliable_zones += u64::from(z.unreliable_zones);
        m.accepted_zones += u64::from(z.accepted_zones);
        m.true_accepts += u64::from(z.true_accepts);
        m.false_accepts += u64::from(z.false_accepts);
        if z.has_pdaf {
            m.trials_with_pdaf += 1;
            if z.winner_accepted {
                if z.winner_is_true_edge {
                    good_winners += 1;
                } else {
                    bad_winners += 1;
                }
            }
        }
        if let Some(e) = z.winner_phase_abs_err_um {
            phase_errs.push(e);
        }
        if z.used_cdaf_sweep {
            cdaf_sweeps += 1;
        }
    }

    m.zone_false_accept_rate = if m.unreliable_zones > 0 {
        (m.false_accepts as f64) / (m.unreliable_zones as f64)
    } else {
        0.0
    };
    m.accepted_false_discovery_rate = if m.accepted_zones > 0 {
        (m.false_accepts as f64) / (m.accepted_zones as f64)
    } else {
        0.0
    };
    m.true_edge_recall = if m.true_edge_zones > 0 {
        (m.true_accepts as f64) / (m.true_edge_zones as f64)
    } else {
        0.0
    };
    if m.trials_with_pdaf > 0 {
        let inv = 1.0 / (m.trials_with_pdaf as f64);
        m.trial_winner_false_accept_rate = (bad_winners as f64) * inv;
        m.trial_winner_true_lock_rate = (good_winners as f64) * inv;
    }
    if !phase_errs.is_empty() {
        phase_errs.sort_by(f64::total_cmp);
        let mid = phase_errs.len() / 2;
        m.winner_median_phase_err_um = if phase_errs.len().is_multiple_of(2) {
            0.5 * (phase_errs[mid - 1] + phase_errs[mid])
        } else {
            phase_errs[mid]
        };
    }
    m.cdaf_fallback_rate = (cdaf_sweeps as f64) / (m.trials as f64);
    m
}

/// Aggregated dynamic ARMv7/VFPv4/NEON instruction & latency report for one arm.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ArmExecutionSummary {
    pub cpu_mhz: u32,
    pub total_unicorn_calls: u64,
    pub total_arm_instructions: u64,
    pub mean_trial_arm_instructions: f64,
    pub mean_trial_arm_us: f64,
    pub zaf_contrast_calls: u64,
    pub mean_zaf_contrast_instructions: f64,
    pub mean_zaf_contrast_us: f64,
    pub max_zaf_contrast_instructions: u64,
    pub max_zaf_contrast_us: f64,
    pub zaf_sad_calls: u64,
    pub zaf_select_calls: u64,
    pub zaf_defocus_calls: u64,
    pub caf_peak_calls: u64,
    pub limiter_calls: u64,
    pub mean_limiter_instructions: f64,
    pub max_limiter_instructions: u64,
    pub max_limiter_us: f64,
    pub limiter_clamps_applied: u64,
    pub limiter_backlash_applied: u64,
    pub abi_safety_violations: u64,
}

fn summarize_arm(records: &[UnicornTrialRecord], cpu_mhz: u32) -> ArmExecutionSummary {
    let mut tot = TrialArmTelemetry::default();
    for r in records {
        let a = &r.arm;
        tot.total_calls += a.total_calls;
        tot.total_instructions += a.total_instructions;
        tot.zaf_contrast_calls += a.zaf_contrast_calls;
        tot.zaf_contrast_instructions += a.zaf_contrast_instructions;
        tot.max_single_zaf_contrast_instructions = tot
            .max_single_zaf_contrast_instructions
            .max(a.max_single_zaf_contrast_instructions);
        tot.zaf_sad_calls += a.zaf_sad_calls;
        tot.zaf_select_calls += a.zaf_select_calls;
        tot.zaf_defocus_calls += a.zaf_defocus_calls;
        tot.caf_peak_calls += a.caf_peak_calls;
        tot.limiter_calls += a.limiter_calls;
        tot.limiter_instructions += a.limiter_instructions;
        tot.max_single_limiter_instructions = tot
            .max_single_limiter_instructions
            .max(a.max_single_limiter_instructions);
        tot.limiter_clamps_applied += a.limiter_clamps_applied;
        tot.limiter_backlash_applied += a.limiter_backlash_applied;
        tot.abi_safety_violations += a.abi_safety_violations;
    }
    let mhz = f64::from(cpu_mhz.max(1));
    let n = records.len().max(1) as f64;
    let mean_trial_insns = (tot.total_instructions as f64) / n;
    let mean_zaf_c = if tot.zaf_contrast_calls > 0 {
        (tot.zaf_contrast_instructions as f64) / (tot.zaf_contrast_calls as f64)
    } else {
        0.0
    };
    let mean_lim = if tot.limiter_calls > 0 {
        (tot.limiter_instructions as f64) / (tot.limiter_calls as f64)
    } else {
        0.0
    };
    ArmExecutionSummary {
        cpu_mhz,
        total_unicorn_calls: tot.total_calls,
        total_arm_instructions: tot.total_instructions,
        mean_trial_arm_instructions: mean_trial_insns,
        mean_trial_arm_us: mean_trial_insns / mhz,
        zaf_contrast_calls: tot.zaf_contrast_calls,
        mean_zaf_contrast_instructions: mean_zaf_c,
        mean_zaf_contrast_us: mean_zaf_c / mhz,
        max_zaf_contrast_instructions: tot.max_single_zaf_contrast_instructions,
        max_zaf_contrast_us: (tot.max_single_zaf_contrast_instructions as f64) / mhz,
        zaf_sad_calls: tot.zaf_sad_calls,
        zaf_select_calls: tot.zaf_select_calls,
        zaf_defocus_calls: tot.zaf_defocus_calls,
        caf_peak_calls: tot.caf_peak_calls,
        limiter_calls: tot.limiter_calls,
        mean_limiter_instructions: mean_lim,
        max_limiter_instructions: tot.max_single_limiter_instructions,
        max_limiter_us: (tot.max_single_limiter_instructions as f64) / mhz,
        limiter_clamps_applied: tot.limiter_clamps_applied,
        limiter_backlash_applied: tot.limiter_backlash_applied,
        abi_safety_violations: tot.abi_safety_violations,
    }
}

/// Per-EV ZAF gating summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvZafGating {
    pub ev: f64,
    pub iso: u32,
    pub zaf: ZafGatingMetrics,
}

/// Per-regime ZAF gating summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegimeZafGating {
    pub regime: String,
    pub scenes: usize,
    pub zaf: ZafGatingMetrics,
}

/// Full benchmark breakdown for one Unicorn firmware arm (`stock` or `patched`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnicornArmReport {
    pub arm_name: String,
    pub closed_loop: RgbdSplitReport,
    pub zaf_overall: ZafGatingMetrics,
    pub zaf_per_ev: Vec<EvZafGating>,
    pub zaf_per_regime: Vec<RegimeZafGating>,
    pub arm_execution: ArmExecutionSummary,
}

/// Honest evaluation of a `SwFocusLimiter` range preset on GR III / GR IIIx,
/// reporting both in-range scenes (target distance inside the user-selected
/// window) and all split scenes (including out-of-window clamp trade-off).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwLimiterEvalReport {
    pub preset: LimiterPreset,
    pub window_pulses: [i32; 2],
    pub in_window_scenes: usize,
    pub total_scenes: usize,
    pub stock_in_window: Scorecard,
    pub patched_mlp_in_window: Scorecard,
    pub patched_mlp_plus_limiter_in_window: Scorecard,
    /// Full-split scorecard (all scenes, including subjects outside the limiter window).
    pub patched_mlp_plus_limiter_all_scenes: Scorecard,
    /// Subset where CDAF sweep runs on both `patched_mlp` and `patched_mlp + limiter`
    /// (measuring pure range-bounded sweep speedup over unbounded MLP-only sweep).
    pub cdaf_sweep_trials_in_window: usize,
    pub unbounded_cdaf_sweep_p50_ms: f64,
    pub unbounded_cdaf_sweep_p95_ms: f64,
    pub limiter_cdaf_sweep_p50_ms: f64,
    pub limiter_cdaf_sweep_p95_ms: f64,
    pub arm_execution: ArmExecutionSummary,
}

/// Compiled freestanding C++17+NEON code-cave metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaveArtifactSummary {
    pub entry_symbol: String,
    pub cave_va: String,
    pub hook_va: String,
    pub byte_len: usize,
    pub max_bytes: u32,
    pub sha256: String,
}

/// Per-body (`GR III`, `GR IIIx`, `GR IV`) stock-vs-patched Unicorn 2D RGB-D report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnicornBodyReport {
    pub model: String,
    pub display_name: String,
    pub firmware: String,
    pub base_rtos_sha256: String,
    pub patched_rtos_sha256: String,
    pub cpu_mhz: u32,
    pub gr3_runtime_dispatch: Option<RuntimeModelProbeOutput>,
    pub caves: Vec<CaveArtifactSummary>,
    pub applied_patches: Vec<AppliedPatchRecord>,
    pub operating_config: PhaseConfOperatingConfig,
    pub passthrough_verified_trials: usize,
    pub passthrough_verified_zones: usize,
    /// `Some(true)` when disabled-cave pass-through matches `stock-unicorn` bit-for-bit,
    /// or `None` when skipped via `--no-passthrough`.
    pub passthrough_bit_identical: Option<bool>,
    pub zaf_cave_mean_extra_instructions: f64,
    pub zaf_cave_mean_extra_us: f64,
    pub zaf_cave_max_extra_instructions: u64,
    pub zaf_cave_max_extra_us: f64,
    pub limiter_cave_max_extra_instructions: Option<u64>,
    pub limiter_cave_max_extra_us: Option<f64>,
    pub stock_unicorn: UnicornArmReport,
    pub patched_unicorn: UnicornArmReport,
    pub sw_focus_limiter: Vec<SwLimiterEvalReport>,
}

/// Top-level Unicorn firmware-in-the-loop 2D RGB-D benchmark report across all 3 GR bodies.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnicornRgbdReport {
    pub suite_name: String,
    pub split: String,
    pub split_lock_sha256: String,
    pub scenes: usize,
    pub ev_ladder: Vec<f64>,
    pub aperture_f: f64,
    pub noise_mode: ReadNoiseMode,
    pub waveform_bits: u32,
    pub waveform_pedestal_adu: u16,
    pub weights_model_name: String,
    pub weights_sha256: String,
    pub weights_param_bytes: usize,
    pub weights_train_scenes: usize,
    pub weights_val_scenes: usize,
    pub weights_holdout_scenes_used: usize,
    pub total_abi_safety_violations: u64,
    pub total_motor_safety_violations: usize,
    /// `Some(true)` when every body's disabled-cave pass-through was verified bit-identical,
    /// or `None` when skipped via `--no-passthrough`.
    pub all_passthrough_bit_identical: Option<bool>,
    pub disk_firmware_untouched: bool,
    pub bodies: Vec<UnicornBodyReport>,
}

fn load_verified_noise_cal(
    data_dir: &Path,
    manifest: &DataManifest,
) -> Result<SensorNoiseCalibration, RtosBenchError> {
    let path = data_dir.join(&manifest.sensor_noise_calibration.path);
    let raw = fs::read(&path).map_err(|source| RtosBenchError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let actual = hex::encode(Sha256::digest(&raw));
    if actual != manifest.sensor_noise_calibration.sha256 {
        return Err(RtosBenchError::CalibrationShaMismatch {
            path: path.display().to_string(),
            expected: manifest.sensor_noise_calibration.sha256.clone(),
            actual,
        });
    }
    let text = std::str::from_utf8(&raw).map_err(|e| RtosBenchError::Io {
        path: path.display().to_string(),
        source: std::io::Error::new(std::io::ErrorKind::InvalidData, e),
    })?;
    Ok(SensorNoiseCalibration::from_json_str(text)?)
}

fn par_map<T, S, R, E, Init, Step>(
    items: &[T],
    threads: usize,
    init: Init,
    step: Step,
) -> Result<Vec<R>, E>
where
    T: Sync,
    R: Send,
    E: Send,
    Init: Fn() -> Result<S, E> + Sync,
    Step: Fn(&mut S, &T) -> Result<R, E> + Sync,
{
    let n = items.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let n_workers = threads.max(1).min(n);
    if n_workers == 1 {
        let mut state = init()?;
        return items.iter().map(|item| step(&mut state, item)).collect();
    }
    let next = AtomicUsize::new(0);
    let worker_results: Vec<Result<Vec<(usize, R)>, E>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..n_workers)
            .map(|_| {
                let next = &next;
                let init = &init;
                let step = &step;
                scope.spawn(move || {
                    let mut state: Option<S> = None;
                    let mut out = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        let st = match &mut state {
                            Some(s) => s,
                            None => state.insert(init()?),
                        };
                        out.push((i, step(st, &items[i])?));
                    }
                    Ok(out)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("Unicorn worker thread panicked"))
            .collect()
    });

    let mut slots: Vec<Option<R>> = (0..n).map(|_| None).collect();
    for res in worker_results {
        for (i, val) in res? {
            slots[i] = Some(val);
        }
    }
    Ok(slots
        .into_iter()
        .map(|s| s.expect("every scene slot populated"))
        .collect())
}

#[derive(Clone, Copy)]
struct ArmBenchCtx<'a> {
    body: BodyMapping,
    scenes: &'a [PreparedRgbdScene],
    exposures: &'a [CalibratedExposure],
    regime_tags: &'a [String],
    aperture_f: f64,
    base_seed: u64,
    threads: usize,
}

fn evaluate_arm(
    arm_name: &str,
    image: &A7RtosImage,
    mode: RunnerMode,
    weights: Option<&PhaseConfMlpWeights>,
    ctx: ArmBenchCtx<'_>,
) -> Result<(UnicornArmReport, Vec<UnicornTrialRecord>), RtosBenchError> {
    let ArmBenchCtx {
        body,
        scenes,
        exposures,
        regime_tags,
        aperture_f,
        base_seed,
        threads,
    } = ctx;
    let spec = body.camera.spec();
    let per_scene = par_map(
        scenes,
        threads,
        || A7RtosAfRunner::new(body, image.clone(), mode, weights.cloned()),
        |runner, scene| {
            let mut s_trials = Vec::with_capacity(exposures.len());
            for (ei, exp) in exposures.iter().enumerate() {
                let seed = rgbd_trial_seed(base_seed, spec.model, &scene.id, ei);
                s_trials.push(runner.run_trial(scene, exp, seed)?);
            }
            Ok::<_, RtosBenchError>(s_trials)
        },
    )?;

    let total = scenes.len() * exposures.len();
    let mut flat: Vec<UnicornTrialRecord> = Vec::with_capacity(total);
    let mut scene_regimes: Vec<Vec<usize>> = Vec::with_capacity(scenes.len());
    let mut reg_scenes = vec![0usize; regime_tags.len()];

    for (scene, s_trials) in scenes.iter().zip(per_scene) {
        let matching: Vec<usize> = regime_tags
            .iter()
            .enumerate()
            .filter_map(|(ri, tag)| scene.regime_tags.iter().any(|t| t == tag).then_some(ri))
            .collect();
        for &ri in &matching {
            reg_scenes[ri] += 1;
        }
        scene_regimes.push(matching);
        flat.extend(s_trials);
    }

    let n_ev = exposures.len();
    let all_outcomes: Vec<TrialOutcome> = flat.iter().map(|r| r.outcome).collect();
    let all_refs: Vec<&UnicornTrialRecord> = flat.iter().collect();
    let mut ev_outcomes: Vec<Vec<TrialOutcome>> = (0..n_ev).map(|_| Vec::new()).collect();
    let mut ev_refs: Vec<Vec<&UnicornTrialRecord>> = (0..n_ev).map(|_| Vec::new()).collect();
    let mut reg_outcomes: Vec<Vec<TrialOutcome>> =
        (0..regime_tags.len()).map(|_| Vec::new()).collect();
    let mut reg_refs: Vec<Vec<&UnicornTrialRecord>> =
        (0..regime_tags.len()).map(|_| Vec::new()).collect();

    for (si, matching) in scene_regimes.iter().enumerate() {
        for ei in 0..n_ev {
            let rec = &flat[si * n_ev + ei];
            ev_outcomes[ei].push(rec.outcome);
            ev_refs[ei].push(rec);
            for &ri in matching {
                reg_outcomes[ri].push(rec.outcome);
                reg_refs[ri].push(rec);
            }
        }
    }

    let closed_loop = RgbdSplitReport {
        scenes: scenes.len(),
        overall: summarize_at_aperture(&spec, aperture_f, &all_outcomes),
        per_ev: exposures
            .iter()
            .enumerate()
            .map(|(ei, exp)| EvScorecard {
                ev: exp.ev,
                iso: exp.iso,
                scorecard: summarize_at_aperture(&spec, aperture_f, &ev_outcomes[ei]),
            })
            .collect(),
        per_regime: regime_tags
            .iter()
            .enumerate()
            .map(|(ri, tag)| TaggedScorecard {
                regime: tag.clone(),
                scenes: reg_scenes[ri],
                scorecard: summarize_at_aperture(&spec, aperture_f, &reg_outcomes[ri]),
            })
            .collect(),
    };

    let zaf_overall = summarize_zaf_gating(&all_refs);
    let zaf_per_ev = exposures
        .iter()
        .enumerate()
        .map(|(ei, exp)| EvZafGating {
            ev: exp.ev,
            iso: exp.iso,
            zaf: summarize_zaf_gating(&ev_refs[ei]),
        })
        .collect();
    let zaf_per_regime = regime_tags
        .iter()
        .enumerate()
        .map(|(ri, tag)| RegimeZafGating {
            regime: tag.clone(),
            scenes: reg_scenes[ri],
            zaf: summarize_zaf_gating(&reg_refs[ri]),
        })
        .collect();
    let arm_execution = summarize_arm(&flat, image.layout.cpu_mhz);

    Ok((
        UnicornArmReport {
            arm_name: arm_name.into(),
            closed_loop,
            zaf_overall,
            zaf_per_ev,
            zaf_per_regime,
            arm_execution,
        },
        flat,
    ))
}

fn percentile_ms(vals: &mut [f64], q: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(f64::total_cmp);
    let pos = ((vals.len() - 1) as f64) * q.clamp(0.0, 1.0);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(vals.len() - 1);
    let frac = pos - (lo as f64);
    vals[lo] + frac * (vals[hi] - vals[lo])
}

fn build_patched_image(
    body: BodyMapping,
    stock: &A7RtosImage,
    lim_gr3: &CompiledCave,
    zaf_gr3: &CompiledCave,
    zaf_gr4: &CompiledCave,
) -> Result<
    (
        A7RtosImage,
        String,
        Vec<CaveArtifactSummary>,
        Vec<AppliedPatchRecord>,
    ),
    RtosBenchError,
> {
    let mut overlay = PatchOverlay::new();
    let mut caves = Vec::new();
    match body.firmware {
        FirmwareModel::Gr3V221 | FirmwareModel::Gr3xV171 => {
            // Splice BOTH freestanding C++17 caves simultaneously into GR III / GR IIIx
            // A7RTOS in RAM (`0x53002200` SwFocusLimiter + `0x53002600` PhaseConf-MLP).
            overlay
                .add_compiled_cave(lim_gr3)
                .add_bl_hook(
                    "CafProcess::UpdateFocusLimitState->gr_cave_sw_focus_limiter",
                    GR3_SW_FOCUS_LIMITER_HOOK_VA,
                    CaveIsa::Arm,
                    lim_gr3.entry_va,
                    GR3_SW_FOCUS_LIMITER_HOOK_SHA256,
                )
                .add_compiled_cave(zaf_gr3)
                .add_bl_hook(
                    "ZafContrast::CalcShiftedLrContrast->gr_cave_zaf_conf_neon",
                    GR3_ZAF_CONF_HOOK_VA,
                    CaveIsa::Arm,
                    zaf_gr3.entry_va,
                    GR3_ZAF_CONF_HOOK_SHA256,
                );
            caves.push(CaveArtifactSummary {
                entry_symbol: lim_gr3.entry_symbol.clone(),
                cave_va: format!("{:#010x}", lim_gr3.cave_va),
                hook_va: format!("{GR3_SW_FOCUS_LIMITER_HOOK_VA:#010x}"),
                byte_len: lim_gr3.bytes.len(),
                max_bytes: GR3_SW_FOCUS_LIMITER_CAVE_MAX,
                sha256: lim_gr3.sha256.clone(),
            });
            caves.push(CaveArtifactSummary {
                entry_symbol: zaf_gr3.entry_symbol.clone(),
                cave_va: format!("{:#010x}", zaf_gr3.cave_va),
                hook_va: format!("{GR3_ZAF_CONF_HOOK_VA:#010x}"),
                byte_len: zaf_gr3.bytes.len(),
                max_bytes: ZAF_CONF_NEON_CAVE_MAX,
                sha256: zaf_gr3.sha256.clone(),
            });
        }
        FirmwareModel::Gr4V121 => {
            overlay.add_compiled_cave(zaf_gr4).add_bl_hook(
                "ZafContrast::EvaluateContrastGate->gr_cave_zaf_conf_neon",
                GR4_ZAF_CONF_HOOK_VA,
                CaveIsa::Arm,
                zaf_gr4.entry_va,
                GR4_ZAF_CONF_HOOK_SHA256,
            );
            caves.push(CaveArtifactSummary {
                entry_symbol: zaf_gr4.entry_symbol.clone(),
                cave_va: format!("{:#010x}", zaf_gr4.cave_va),
                hook_va: format!("{GR4_ZAF_CONF_HOOK_VA:#010x}"),
                byte_len: zaf_gr4.bytes.len(),
                max_bytes: ZAF_CONF_NEON_CAVE_MAX,
                sha256: zaf_gr4.sha256.clone(),
            });
        }
    }
    let applied = overlay.apply(stock)?;
    Ok((
        applied.image,
        applied.patched_sha256,
        caves,
        applied.records,
    ))
}

fn run_patches_benchmark(
    patches: &[RgbdPatchData],
    suite_name: String,
    split_label: String,
    split_lock_sha256: String,
    regime_tags: &[String],
    noise_cal: &SensorNoiseCalibration,
    cfg: &RtosRgbdConfig,
) -> Result<UnicornRgbdReport, RtosBenchError> {
    let ap = cfg.aperture_f.clamp(MIN_APERTURE_F, MAX_APERTURE_F);
    let weights = PhaseConfMlpWeights::load_verified_default()?;
    if !split_lock_sha256.is_empty() && weights.split_lock_sha256 != split_lock_sha256 {
        return Err(RtosBenchError::Invariant {
            detail: format!(
                "PhaseConf-MLP split_lock_sha256 mismatch: weights `{}`, manifest `{split_lock_sha256}`",
                weights.split_lock_sha256
            ),
        });
    }
    let tc = CaveToolchain::discover()?;
    let lim_gr3 = build_gr3_sw_focus_limiter_cave(&tc)?;
    let zaf_gr3 = build_gr3_zaf_conf_neon_cave(&tc)?;
    let zaf_gr4 = build_gr4_zaf_conf_neon_cave(&tc)?;

    // Record pre-run disk firmware SHA-256 digests to prove zero on-disk mutation.
    let pre_shas: Vec<(FirmwareModel, String)> = [
        FirmwareModel::Gr3V221,
        FirmwareModel::Gr3xV171,
        FirmwareModel::Gr4V121,
    ]
    .into_iter()
    .map(|fm| {
        let img = A7RtosImage::load_from_dir(fm, &cfg.fw_dir)?;
        Ok::<_, RtosBenchError>((fm, img.sha256.clone()))
    })
    .collect::<Result<_, _>>()?;

    let mut bodies = Vec::with_capacity(3);
    let mut total_abi_violations = 0u64;
    let mut total_motor_violations = 0usize;
    let mut all_passthrough_ok: Option<bool> = if cfg.verify_passthrough {
        Some(true)
    } else {
        None
    };

    for body in BodyMapping::ALL {
        let spec = body.camera.spec();
        let stock_img = A7RtosImage::load_from_dir(body.firmware, &cfg.fw_dir)?;
        let base_sha = stock_img.sha256.clone();
        let cpu_mhz = stock_img.layout.cpu_mhz;
        let (patched_img, patched_sha, caves, applied_patches) =
            build_patched_image(body, &stock_img, &lim_gr3, &zaf_gr3, &zaf_gr4)?;

        let gr3_runtime_dispatch = if let Some(pid) = body.gr3_project {
            let mut h = RtosHarness::new(stock_img.clone())?;
            Some(exec_gr3_runtime_model_probe(&mut h, pid)?)
        } else {
            None
        };

        let exposures: Vec<CalibratedExposure> = cfg
            .ev_ladder
            .iter()
            .map(|&ev| noise_cal.exposure_for(&spec, ev, ap, cfg.noise_mode))
            .collect();

        let scenes: Vec<PreparedRgbdScene> = par_map(
            patches,
            cfg.threads,
            || Ok::<_, RtosBenchError>(()),
            |(), p| Ok(PreparedRgbdScene::new(p, &spec, ap)),
        )?;

        let arm_ctx = ArmBenchCtx {
            body,
            scenes: &scenes,
            exposures: &exposures,
            regime_tags,
            aperture_f: ap,
            base_seed: cfg.base_seed,
            threads: cfg.threads,
        };

        let (stock_rep, stock_records) = evaluate_arm(
            "stock-unicorn",
            &stock_img,
            RunnerMode::Stock,
            None,
            arm_ctx,
        )?;

        let (pt_trials, pt_zones, pt_ok) = if cfg.verify_passthrough {
            let (_, dis_records) = evaluate_arm(
                "patched-unicorn-disabled",
                &patched_img,
                RunnerMode::PatchedDisabled,
                None,
                arm_ctx,
            )?;
            let mut zones_checked = 0usize;
            for (s, d) in stock_records.iter().zip(dis_records.iter()) {
                assert_passthrough_identical(s, d)?;
                zones_checked += s.zaf_zones.len();
            }
            (stock_records.len(), zones_checked, Some(true))
        } else {
            (0, 0, None)
        };
        if let (Some(acc), Some(cur)) = (&mut all_passthrough_ok, pt_ok) {
            *acc &= cur;
        }

        let operating = body.operating_from(&weights);
        let (patched_rep, patched_records) = evaluate_arm(
            "patched-unicorn",
            &patched_img,
            RunnerMode::PatchedActive {
                operating,
                limiter: LimiterPreset::Off,
            },
            Some(&weights),
            arm_ctx,
        )?;

        // Compute exact dynamic per-zone `zaf_conf_neon_mlp` cave instruction delta.
        let mut max_extra_zaf = 0u64;
        for (s, p) in stock_records.iter().zip(patched_records.iter()) {
            for (zs, zp) in s.zaf_zones.iter().zip(p.zaf_zones.iter()) {
                let extra = zp
                    .contrast_instructions
                    .saturating_sub(zs.contrast_instructions);
                max_extra_zaf = max_extra_zaf.max(extra);
            }
        }
        let mean_extra_zaf = (patched_rep.arm_execution.mean_zaf_contrast_instructions
            - stock_rep.arm_execution.mean_zaf_contrast_instructions)
            .max(0.0);
        let mhz_f = f64::from(cpu_mhz);

        // Optional GR III / GR IIIx `SwFocusLimiter` (`0x53002200`) evaluation.
        let mut sw_limiter_reports = Vec::new();
        let mut limiter_max_extra: Option<u64> = None;
        if cfg.eval_sw_limiter && body.gr3_project.is_some() {
            let um_pp = spec.nominal_um_per_pulse();
            let stock_lim_max = stock_rep.arm_execution.max_limiter_instructions;
            for preset in [LimiterPreset::FarFrom1m, LimiterPreset::NearTo0p8m] {
                let (_, lo, hi) = preset.pulse_window(&spec, um_pp);
                let (lim_rep, lim_records) = evaluate_arm(
                    "patched-unicorn+sw-focus-limiter",
                    &patched_img,
                    RunnerMode::PatchedActive {
                        operating,
                        limiter: preset,
                    },
                    Some(&weights),
                    arm_ctx,
                )?;
                let extra_lim = lim_rep
                    .arm_execution
                    .max_limiter_instructions
                    .saturating_sub(stock_lim_max);
                limiter_max_extra =
                    Some(limiter_max_extra.map_or(extra_lim, |prev| prev.max(extra_lim)));
                total_abi_violations += lim_rep.arm_execution.abi_safety_violations;
                total_motor_violations += lim_rep.closed_loop.overall.safety_violations as usize;

                let in_win_scenes = scenes
                    .iter()
                    .filter(|s| preset.subject_in_window(s.subject_depth_m))
                    .count();
                let mut s_in = Vec::new();
                let mut p_in = Vec::new();
                let mut l_in = Vec::new();
                let mut s_sweep_ms = Vec::new();
                let mut l_sweep_ms = Vec::new();
                for ((sr, pr), lr) in stock_records
                    .iter()
                    .zip(patched_records.iter())
                    .zip(lim_records.iter())
                {
                    if preset.subject_in_window(sr.subject_depth_m) {
                        s_in.push(sr.outcome);
                        p_in.push(pr.outcome);
                        l_in.push(lr.outcome);
                        if pr.zaf_oracle.used_cdaf_sweep && lr.zaf_oracle.used_cdaf_sweep {
                            s_sweep_ms.push(pr.outcome.time_to_lock_ms);
                            l_sweep_ms.push(lr.outcome.time_to_lock_ms);
                        }
                    }
                }
                sw_limiter_reports.push(SwLimiterEvalReport {
                    preset,
                    window_pulses: [lo, hi],
                    in_window_scenes: in_win_scenes,
                    total_scenes: scenes.len(),
                    stock_in_window: summarize_at_aperture(&spec, ap, &s_in),
                    patched_mlp_in_window: summarize_at_aperture(&spec, ap, &p_in),
                    patched_mlp_plus_limiter_in_window: summarize_at_aperture(&spec, ap, &l_in),
                    patched_mlp_plus_limiter_all_scenes: lim_rep.closed_loop.overall,
                    cdaf_sweep_trials_in_window: s_sweep_ms.len(),
                    unbounded_cdaf_sweep_p50_ms: percentile_ms(&mut s_sweep_ms, 0.50),
                    unbounded_cdaf_sweep_p95_ms: percentile_ms(&mut s_sweep_ms, 0.95),
                    limiter_cdaf_sweep_p50_ms: percentile_ms(&mut l_sweep_ms, 0.50),
                    limiter_cdaf_sweep_p95_ms: percentile_ms(&mut l_sweep_ms, 0.95),
                    arm_execution: lim_rep.arm_execution,
                });
            }
        }

        total_abi_violations += stock_rep.arm_execution.abi_safety_violations
            + patched_rep.arm_execution.abi_safety_violations;
        total_motor_violations += (stock_rep.closed_loop.overall.safety_violations
            + patched_rep.closed_loop.overall.safety_violations)
            as usize;

        bodies.push(UnicornBodyReport {
            model: body.camera.code().into(),
            display_name: body.camera.display_name().into(),
            firmware: body.firmware.spec().layout.name.into(),
            base_rtos_sha256: base_sha,
            patched_rtos_sha256: patched_sha,
            cpu_mhz,
            gr3_runtime_dispatch,
            caves,
            applied_patches,
            operating_config: operating,
            passthrough_verified_trials: pt_trials,
            passthrough_verified_zones: pt_zones,
            passthrough_bit_identical: pt_ok,
            zaf_cave_mean_extra_instructions: mean_extra_zaf,
            zaf_cave_mean_extra_us: mean_extra_zaf / mhz_f,
            zaf_cave_max_extra_instructions: max_extra_zaf,
            zaf_cave_max_extra_us: (max_extra_zaf as f64) / mhz_f,
            limiter_cave_max_extra_instructions: limiter_max_extra,
            limiter_cave_max_extra_us: limiter_max_extra.map(|i| (i as f64) / mhz_f),
            stock_unicorn: stock_rep,
            patched_unicorn: patched_rep,
            sw_focus_limiter: sw_limiter_reports,
        });
    }

    // Re-hash on-disk firmware files after all suites finish to prove zero mutation.
    for (fm, expected_sha) in &pre_shas {
        let post = A7RtosImage::load_from_dir(*fm, &cfg.fw_dir)?;
        if &post.sha256 != expected_sha {
            return Err(RtosBenchError::Invariant {
                detail: format!("disk firmware {:?} hash changed during run", fm),
            });
        }
    }

    Ok(UnicornRgbdReport {
        suite_name,
        split: split_label,
        split_lock_sha256,
        scenes: patches.len(),
        ev_ladder: cfg.ev_ladder.clone(),
        aperture_f: ap,
        noise_mode: cfg.noise_mode,
        waveform_bits: ZAF_WAVEFORM_BITS,
        waveform_pedestal_adu: ZAF_BLACK_PEDESTAL_ADU,
        weights_model_name: weights.model_name,
        weights_sha256: weights.weights_sha256,
        weights_param_bytes: PhaseConfMlpWeights::PARAM_BYTES,
        weights_train_scenes: weights.train_scenes,
        weights_val_scenes: weights.val_scenes,
        weights_holdout_scenes_used: weights.holdout_scenes_used,
        total_abi_safety_violations: total_abi_violations,
        total_motor_safety_violations: total_motor_violations,
        all_passthrough_bit_identical: all_passthrough_ok,
        disk_firmware_untouched: true,
        bodies,
    })
}

fn resolve_rgbd_data_root(data_dir: &Path, cache_root: Option<&Path>) -> PathBuf {
    let Some(cr) = cache_root else {
        return data_dir.to_path_buf();
    };
    if cr.file_name().and_then(|s| s.to_str()) == Some("cache") && !cr.join("cache").is_dir() {
        cr.parent().unwrap_or(cr).to_path_buf()
    } else {
        cr.to_path_buf()
    }
}

/// Runs the Unicorn firmware-in-the-loop 2D RGB-D benchmark on the requested split
/// (`train`, `val`, or `locked_holdout`) across GR III `v2.21`, GR IIIx `v1.71`,
/// and GR IV `v1.21`. Only scenes belonging to `cfg.split` are loaded from disk.
pub fn run_unicorn_rgbd_benchmark(
    cfg: &RtosRgbdConfig,
) -> Result<UnicornRgbdReport, RtosBenchError> {
    let manifest = DataManifest::load(cfg.data_dir.join("manifest.json"))?;
    let noise_cal = load_verified_noise_cal(&cfg.data_dir, &manifest)?;
    let target_split = cfg.split.dataset_split();
    let rgbd_root = resolve_rgbd_data_root(&cfg.data_dir, cfg.cache_root.as_deref());
    let bounds = manifest.depth_validity_bounds_m;
    let entries: Vec<_> = manifest
        .rgbd_scenes
        .iter()
        .filter(|e| e.split == target_split)
        .collect();
    let patches: Vec<RgbdPatchData> = par_map(
        &entries,
        cfg.threads,
        || Ok::<_, RtosBenchError>(()),
        |(), e| {
            Ok(load_rgbd_scene_patch(
                &rgbd_root, e, bounds, cfg.geom, false,
            )?)
        },
    )?;

    run_patches_benchmark(
        &patches,
        manifest.suite_name,
        cfg.split.label().into(),
        manifest.split_policy.split_lock_sha256,
        &manifest.required_rgbd_regime_tags,
        &noise_cal,
        cfg,
    )
}

/// Runs the Unicorn firmware-in-the-loop 2D benchmark on the deterministic
/// runtime-generated 64x64 CI smoke fixture (no `data/cache/rgbd` required).
pub fn run_unicorn_fixture_smoke(
    fw_dir: &Path,
    data_dir: &Path,
) -> Result<UnicornRgbdReport, RtosBenchError> {
    let manifest = DataManifest::load(data_dir.join("manifest.json"))?;
    let noise_cal = load_verified_noise_cal(data_dir, &manifest)?;
    let cfg = RtosRgbdConfig {
        threads: 1,
        ..RtosRgbdConfig::new(
            fw_dir.to_path_buf(),
            data_dir.to_path_buf(),
            BenchSplit::Val,
        )
    };
    let patch = load_ci_fixture_patch(&manifest, cfg.geom)?;
    run_patches_benchmark(
        &[patch],
        manifest.suite_name,
        "ci_fixture_smoke".into(),
        manifest.split_policy.split_lock_sha256,
        &[],
        &noise_cal,
        &cfg,
    )
}

/// One labeled ZAF subwindow record exported strictly from `train` or `val` scenes
/// for reproducible clean-room INT8 `PhaseConf-MLP` training.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZafTrainingSample {
    pub split: String,
    pub model: String,
    pub scene_id: String,
    pub ev: f64,
    pub draw: u32,
    pub zone_id: u8,
    pub stock_gate_passed: bool,
    pub stock_threshold: u32,
    pub left_contrast: u32,
    pub raw_right_contrast: u32,
    pub features_q7: [i8; 8],
    pub phase_abs_err_um: f64,
    pub true_edge_tol_um: f64,
    pub is_true_edge: bool,
}

/// Exported `train` + `val` ZAF waveform feature dataset (zero `locked_holdout` scenes).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZafTrainValDataset {
    pub schema_version: &'static str,
    pub suite_name: String,
    pub split_lock_sha256: String,
    pub base_seed: u64,
    pub train_draws_per_trial: u32,
    pub train_scenes: usize,
    pub val_scenes: usize,
    pub holdout_scenes_loaded: usize,
    pub samples: Vec<ZafTrainingSample>,
}

/// Exports stock-Unicorn ZAF subwindow feature vectors strictly from the 45
/// `train` scenes and 30 `val` scenes. Never reads any `locked_holdout` scene.
pub fn export_zaf_train_val_dataset(
    fw_dir: &Path,
    data_dir: &Path,
    cache_root: Option<&Path>,
    train_draws_per_trial: u32,
    threads: usize,
) -> Result<ZafTrainValDataset, RtosBenchError> {
    let manifest = DataManifest::load(data_dir.join("manifest.json"))?;
    let noise_cal = load_verified_noise_cal(data_dir, &manifest)?;
    let geom = PatchGeometry::default();
    let ap = 2.8f64;
    let base_seed = 20_261_224u64;
    let draws = train_draws_per_trial.clamp(1, 8);

    // Hard firewall: collect ONLY Train and Val scene descriptors; Holdout is excluded.
    let entries: Vec<_> = manifest
        .rgbd_scenes
        .iter()
        .filter(|e| matches!(e.split, DatasetSplit::Train | DatasetSplit::Val))
        .collect();
    for e in &entries {
        if e.split == DatasetSplit::LockedHoldout {
            return Err(RtosBenchError::Invariant {
                detail: format!("locked_holdout scene `{}` forbidden in exporter", e.id),
            });
        }
    }
    let train_scenes = entries
        .iter()
        .filter(|e| e.split == DatasetSplit::Train)
        .count();
    let val_scenes = entries
        .iter()
        .filter(|e| e.split == DatasetSplit::Val)
        .count();

    let rgbd_root = resolve_rgbd_data_root(data_dir, cache_root);
    let bounds = manifest.depth_validity_bounds_m;
    let patches: Vec<RgbdPatchData> = par_map(
        &entries,
        threads,
        || Ok::<_, RtosBenchError>(()),
        |(), e| Ok(load_rgbd_scene_patch(&rgbd_root, e, bounds, geom, false)?),
    )?;

    let mut samples = Vec::new();
    for body in BodyMapping::ALL {
        let spec = body.camera.spec();
        let stock_img = A7RtosImage::load_from_dir(body.firmware, fw_dir)?;
        let exposures: Vec<CalibratedExposure> = DEFAULT_EV_LADDER
            .iter()
            .map(|&ev| noise_cal.exposure_for(&spec, ev, ap, ReadNoiseMode::OpticalBlack))
            .collect();
        let scenes: Vec<PreparedRgbdScene> = par_map(
            &patches,
            threads,
            || Ok::<_, RtosBenchError>(()),
            |(), p| Ok(PreparedRgbdScene::new(p, &spec, ap)),
        )?;

        let tol_um = 1.5 * ap * spec.optics.coc_crit_um;
        let per_scene = par_map(
            &scenes,
            threads,
            || A7RtosAfRunner::new(body, stock_img.clone(), RunnerMode::Stock, None),
            |runner, scene| {
                let split = scene.split.expect("train/val split");
                if split == DatasetSplit::LockedHoldout {
                    return Err(RtosBenchError::Invariant {
                        detail: "holdout scene forbidden".into(),
                    });
                }
                let split_str = match split {
                    DatasetSplit::Train => "train",
                    DatasetSplit::Val => "val",
                    DatasetSplit::LockedHoldout => unreachable!(),
                };
                let n_draws = if split == DatasetSplit::Train {
                    draws
                } else {
                    1
                };
                let mut local = Vec::new();
                for (ei, exp) in exposures.iter().enumerate() {
                    for draw in 0..n_draws {
                        let seed_base = base_seed
                            .wrapping_add(u64::from(draw).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                        let seed = rgbd_trial_seed(seed_base, spec.model, &scene.id, ei);
                        let mut rng = SimRng::from_seed(seed);
                        let max_drift = if spec.lens.backlash_pulses >= 20 {
                            4
                        } else {
                            2
                        };
                        let drift = rng.int_inclusive(-max_drift, max_drift);
                        let plant_cfg = PlantConfig::from_spec(&spec).with_backlash_drift(drift);
                        let um_pp = plant_cfg.um_per_pulse;
                        let init_um = if rng.uniform(0.0, 1.0) < 0.70 {
                            let mag = rng.uniform(60.0, 320.0);
                            let sign = if rng.uniform(0.0, 1.0) < 0.5 {
                                -1.0
                            } else {
                                1.0
                            };
                            let cand = scene.subject_z_um + sign * mag;
                            if cand < 0.0 {
                                scene.subject_z_um + mag
                            } else {
                                cand
                            }
                        } else {
                            rng.uniform(0.0, spec.optics.extension_um(0.45))
                        };
                        let soft_max = i32::from(spec.lens.soft_max_pulse);
                        let init_pulse = ((init_um / um_pp).round() as i32).clamp(0, soft_max);
                        let init_dir = if rng.uniform(0.0, 1.0) < 0.5 {
                            MotorDir::Near
                        } else {
                            MotorDir::Far
                        };
                        let plant = LeadscrewPlant::new(plant_cfg, init_pulse, init_dir);
                        let frame0 = scene.renderer.frame_at_pulse(plant.optical_pulse());
                        let _ = runner.sample_cdaf(&frame0, &geom, exp, 1, &mut rng);
                        let mut arm = TrialArmTelemetry::default();
                        let zaf = runner.eval_zaf_frame(
                            &frame0,
                            &geom,
                            exp,
                            scene.roi_bbox_norm,
                            &mut rng,
                            &mut arm,
                        )?;
                        let init_opt_um = plant.optical_um();
                        for z in zaf.zones {
                            let err = (init_opt_um + z.phase_defocus_um - scene.subject_z_um).abs();
                            local.push(ZafTrainingSample {
                                split: split_str.into(),
                                model: body.camera.code().into(),
                                scene_id: scene.id.clone(),
                                ev: exp.ev,
                                draw,
                                zone_id: z.zone_id,
                                stock_gate_passed: z.gate_passed,
                                stock_threshold: z.threshold,
                                left_contrast: z.left_contrast,
                                raw_right_contrast: z.raw_right_contrast,
                                features_q7: z.features_q7,
                                phase_abs_err_um: err,
                                true_edge_tol_um: tol_um,
                                is_true_edge: err <= tol_um,
                            });
                        }
                    }
                }
                Ok::<_, RtosBenchError>(local)
            },
        )?;

        for s in per_scene {
            samples.extend(s);
        }
    }

    Ok(ZafTrainValDataset {
        schema_version: "1.0.0",
        suite_name: manifest.suite_name,
        split_lock_sha256: manifest.split_policy.split_lock_sha256,
        base_seed,
        train_draws_per_trial: draws,
        train_scenes,
        val_scenes,
        holdout_scenes_loaded: 0,
        samples,
    })
}

/// Formats a concise, complete Markdown scoreboard comparing literal
/// `stock-unicorn` vs `patched-unicorn` (+ `SwFocusLimiter`) across all 3 bodies.
pub fn format_unicorn_markdown_report(rep: &UnicornRgbdReport) -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        "# Unicorn `A7RTOS` 2D Real-Image RGB-D Benchmark (`{}`, {} scenes x {} EVs, f/{:.1}, `{}`)\n",
        rep.split,
        rep.scenes,
        rep.ev_ladder.len(),
        rep.aperture_f,
        rep.noise_mode.label(),
    );
    let _ = writeln!(
        s,
        "- **Weights:** `{}` (`{} B` signed INT8, sha256 `{}`, trained on `{}` train scenes, tuned on `{}` val scenes, `{}` holdout scenes used)",
        rep.weights_model_name,
        rep.weights_param_bytes,
        rep.weights_sha256,
        rep.weights_train_scenes,
        rep.weights_val_scenes,
        rep.weights_holdout_scenes_used,
    );
    let pt_label = match rep.all_passthrough_bit_identical {
        Some(true) => "true",
        Some(false) => "false",
        None => "skipped (--no-passthrough)",
    };
    let _ = writeln!(
        s,
        "- **Waveform units:** `{}`-bit `[0, {}]` (`{}` ADU black pedestal) | **Pass-through bit-identical:** `{}` | **ABI/NEON/CPSR/redzone violations:** `{}` | **Motor safety violations:** `{}` | **Disk firmware untouched:** `{}`\n",
        rep.waveform_bits,
        ZAF_WAVEFORM_MAX_ADU,
        rep.waveform_pedestal_adu,
        pt_label,
        rep.total_abi_safety_violations,
        rep.total_motor_safety_violations,
        rep.disk_firmware_untouched,
    );

    let _ = writeln!(
        s,
        "## 1. Overall `stock-unicorn` vs `patched-unicorn` (`PhaseConf-MLP`)\n"
    );
    let _ = writeln!(
        s,
        "| Body | Arm | ZAF FAR | ZAF FDR | Edge Recall | Win FAR | <=0.5c | <=1.0c | <=1.0s | MTF50 | FalseLock | P50 ms | P95 ms | Cave B | Extra insn (us) |"
    );
    let _ = writeln!(
        s,
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    );
    for b in &rep.bodies {
        let zaf_bytes: usize = b
            .caves
            .iter()
            .filter(|c| c.entry_symbol.contains("zaf_conf"))
            .map(|c| c.byte_len)
            .sum();
        for (arm, is_patched) in [(&b.stock_unicorn, false), (&b.patched_unicorn, true)] {
            let sc = &arm.closed_loop.overall;
            let z = &arm.zaf_overall;
            let (cb, ex) = if is_patched {
                (
                    format!("{zaf_bytes}"),
                    format!(
                        "+{:.0} / +{} max ({:.3} / {:.3} us @ {} MHz)",
                        b.zaf_cave_mean_extra_instructions,
                        b.zaf_cave_max_extra_instructions,
                        b.zaf_cave_mean_extra_us,
                        b.zaf_cave_max_extra_us,
                        b.cpu_mhz,
                    ),
                )
            } else {
                ("0".into(), "baseline".into())
            };
            let _ = writeln!(
                s,
                "| {} (`{}`) | `{}` | {:.1}% | {:.1}% | {:.1}% | {:.1}% | {:.1}% | {:.1}% | {:.1}% | {:.3} | {:.1}% | {:.1} | {:.1} | {} | {} |",
                b.display_name,
                b.model,
                arm.arm_name,
                z.zone_false_accept_rate * 100.0,
                z.accepted_false_discovery_rate * 100.0,
                z.true_edge_recall * 100.0,
                z.trial_winner_false_accept_rate * 100.0,
                sc.crit_coc.hit_rate_0_5_coc * 100.0,
                sc.crit_coc.hit_rate_1_0_coc * 100.0,
                sc.std_coc.hit_rate_1_0_coc * 100.0,
                sc.mean_mtf50_ratio,
                sc.crit_coc.false_lock_rate * 100.0,
                sc.p50_time_ms,
                sc.p95_time_ms,
                cb,
                ex,
            );
        }
    }

    for (bi, b) in rep.bodies.iter().enumerate() {
        let _ = writeln!(
            s,
            "\n## {}. {} (`{}`, `{}`) — Per-EV Breakdown (`stock -> patched`)\n",
            bi + 2,
            b.display_name,
            b.model,
            b.firmware
        );
        let _ = writeln!(
            s,
            "| EV | ISO | ZAF FAR | Edge Recall | Win FAR | <=0.5c | <=1.0c | <=1.0s | MTF50 | FalseLock | P50 ms | P95 ms |"
        );
        let _ = writeln!(
            s,
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        );
        for i in 0..b.stock_unicorn.closed_loop.per_ev.len() {
            let es = &b.stock_unicorn.closed_loop.per_ev[i];
            let ep = &b.patched_unicorn.closed_loop.per_ev[i];
            let zs = &b.stock_unicorn.zaf_per_ev[i].zaf;
            let zp = &b.patched_unicorn.zaf_per_ev[i].zaf;
            let _ = writeln!(
                s,
                "| {:+.0} | {} | {:.1}->{:.1}% | {:.1}->{:.1}% | {:.1}->{:.1}% | {:.1}->{:.1}% | {:.1}->{:.1}% | {:.1}->{:.1}% | {:.3}->{:.3} | {:.1}->{:.1}% | {:.0}->{:.0} | {:.0}->{:.0} |",
                es.ev,
                es.iso,
                zs.zone_false_accept_rate * 100.0,
                zp.zone_false_accept_rate * 100.0,
                zs.true_edge_recall * 100.0,
                zp.true_edge_recall * 100.0,
                zs.trial_winner_false_accept_rate * 100.0,
                zp.trial_winner_false_accept_rate * 100.0,
                es.scorecard.crit_coc.hit_rate_0_5_coc * 100.0,
                ep.scorecard.crit_coc.hit_rate_0_5_coc * 100.0,
                es.scorecard.crit_coc.hit_rate_1_0_coc * 100.0,
                ep.scorecard.crit_coc.hit_rate_1_0_coc * 100.0,
                es.scorecard.std_coc.hit_rate_1_0_coc * 100.0,
                ep.scorecard.std_coc.hit_rate_1_0_coc * 100.0,
                es.scorecard.mean_mtf50_ratio,
                ep.scorecard.mean_mtf50_ratio,
                es.scorecard.crit_coc.false_lock_rate * 100.0,
                ep.scorecard.crit_coc.false_lock_rate * 100.0,
                es.scorecard.p50_time_ms,
                ep.scorecard.p50_time_ms,
                es.scorecard.p95_time_ms,
                ep.scorecard.p95_time_ms,
            );
        }

        if !b.stock_unicorn.closed_loop.per_regime.is_empty() {
            let _ = writeln!(
                s,
                "\n### {} (`{}`) — Per-Regime Breakdown (`stock -> patched`)\n",
                b.display_name, b.model
            );
            let _ = writeln!(
                s,
                "| Regime | Scenes | ZAF FAR | Edge Recall | <=1.0c | <=1.0s | MTF50 | FalseLock | P50 ms | P95 ms |"
            );
            let _ = writeln!(s, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
            for i in 0..b.stock_unicorn.closed_loop.per_regime.len() {
                let rs = &b.stock_unicorn.closed_loop.per_regime[i];
                let rp = &b.patched_unicorn.closed_loop.per_regime[i];
                let zs = &b.stock_unicorn.zaf_per_regime[i].zaf;
                let zp = &b.patched_unicorn.zaf_per_regime[i].zaf;
                let _ = writeln!(
                    s,
                    "| `{}` | {} | {:.1}->{:.1}% | {:.1}->{:.1}% | {:.1}->{:.1}% | {:.1}->{:.1}% | {:.3}->{:.3} | {:.1}->{:.1}% | {:.0}->{:.0} | {:.0}->{:.0} |",
                    rs.regime,
                    rs.scenes,
                    zs.zone_false_accept_rate * 100.0,
                    zp.zone_false_accept_rate * 100.0,
                    zs.true_edge_recall * 100.0,
                    zp.true_edge_recall * 100.0,
                    rs.scorecard.crit_coc.hit_rate_1_0_coc * 100.0,
                    rp.scorecard.crit_coc.hit_rate_1_0_coc * 100.0,
                    rs.scorecard.std_coc.hit_rate_1_0_coc * 100.0,
                    rp.scorecard.std_coc.hit_rate_1_0_coc * 100.0,
                    rs.scorecard.mean_mtf50_ratio,
                    rp.scorecard.mean_mtf50_ratio,
                    rs.scorecard.crit_coc.false_lock_rate * 100.0,
                    rp.scorecard.crit_coc.false_lock_rate * 100.0,
                    rs.scorecard.p50_time_ms,
                    rp.scorecard.p50_time_ms,
                    rs.scorecard.p95_time_ms,
                    rp.scorecard.p95_time_ms,
                );
            }
        }

        if !b.sw_focus_limiter.is_empty() {
            let lim_bytes: usize = b
                .caves
                .iter()
                .filter(|c| c.entry_symbol.contains("sw_focus_limiter"))
                .map(|c| c.byte_len)
                .sum();
            let _ = writeln!(
                s,
                "\n### {} (`{}`) — `SwFocusLimiter` C++17 Cave (`{} B`, `+{}` max insns = `{:.3} us`)\n",
                b.display_name,
                b.model,
                lim_bytes,
                b.limiter_cave_max_extra_instructions.unwrap_or(0),
                b.limiter_cave_max_extra_us.unwrap_or(0.0),
            );
            let _ = writeln!(
                s,
                "| Preset | Window (pulses) | In-Win Scenes | In-Win <=1.0c (stock / mlp / mlp+lim) | In-Win FalseLock | In-Win P50 ms (stock / mlp / mlp+lim) | In-Win P95 ms | Sweep P50/P95 ms (mlp -> mlp+lim) | All-Scene <=1.0c / FL | Safety |"
            );
            let _ = writeln!(s, "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|");
            for l in &b.sw_focus_limiter {
                let _ = writeln!(
                    s,
                    "| `{:?}` | `[{}, {}]` | {}/{} | {:.1}% / {:.1}% / {:.1}% | {:.1}% / {:.1}% / {:.1}% | {:.0} / {:.0} / {:.0} | {:.0} / {:.0} / {:.0} | {:.0}/{:.0} -> {:.0}/{:.0} (n={}) | {:.1}% / {:.1}% | {} |",
                    l.preset,
                    l.window_pulses[0],
                    l.window_pulses[1],
                    l.in_window_scenes,
                    l.total_scenes,
                    l.stock_in_window.crit_coc.hit_rate_1_0_coc * 100.0,
                    l.patched_mlp_in_window.crit_coc.hit_rate_1_0_coc * 100.0,
                    l.patched_mlp_plus_limiter_in_window.crit_coc.hit_rate_1_0_coc * 100.0,
                    l.stock_in_window.crit_coc.false_lock_rate * 100.0,
                    l.patched_mlp_in_window.crit_coc.false_lock_rate * 100.0,
                    l.patched_mlp_plus_limiter_in_window.crit_coc.false_lock_rate * 100.0,
                    l.stock_in_window.p50_time_ms,
                    l.patched_mlp_in_window.p50_time_ms,
                    l.patched_mlp_plus_limiter_in_window.p50_time_ms,
                    l.stock_in_window.p95_time_ms,
                    l.patched_mlp_in_window.p95_time_ms,
                    l.patched_mlp_plus_limiter_in_window.p95_time_ms,
                    l.unbounded_cdaf_sweep_p50_ms,
                    l.unbounded_cdaf_sweep_p95_ms,
                    l.limiter_cdaf_sweep_p50_ms,
                    l.limiter_cdaf_sweep_p95_ms,
                    l.cdaf_sweep_trials_in_window,
                    l.patched_mlp_plus_limiter_all_scenes.crit_coc.hit_rate_1_0_coc * 100.0,
                    l.patched_mlp_plus_limiter_all_scenes.crit_coc.false_lock_rate * 100.0,
                    l.patched_mlp_plus_limiter_all_scenes.safety_violations,
                );
            }
        }
    }
    s
}
