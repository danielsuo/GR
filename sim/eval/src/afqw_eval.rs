//! Live pixel-to-pulse `AFQW v1` closed-loop evaluation infrastructure:
//! - Validated `AFQW v1` checkpoint bundle loading (zero `unsafe`, fail-closed,
//!   strict phase isolation, `holdout` hard-refused).
//! - Plant-side live sensor-frame renderers (`SmallYccScene` matching
//!   `af/data/src/build.rs::render_small_ycc`, `sample_roi_luma_u8`, and
//!   `ProceduralProfileScene` for the analytic 9-scenario camera benchmark).
//! - Post-hoc scorer-only prediction diagnostics (never fed to any controller)
//!   and deterministic JSON-serializable Pareto/whip-pan report types.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use gr_af_core::{
    AfObservation, AfqwFusionConfig, AfqwFusionStats, AfqwHeadKind, AfqwLikelihoodKind,
    AfqwObservation, AfqwSceneSignature, CameraProfile, MotorDir, PhaseDetectSpec, PHASE_CORR_TAPS,
};
use gr_af_vision::afqw::{
    estimate_afqw_cost, AfdsKind, AfqwCostEstimate, AfqwError, AfqwHeadRole, AfqwLossKind,
    AfqwModel, AfqwPrediction, AfqwQuantMode, AfqwSpatialInput, PhysicsResInput,
};
use gr_fw::{CameraModel, CameraSpec, ZAF_NORM_X, ZAF_NORM_Y};
use gr_sim_camera::{
    fw_optics_from_profile, split_pupil_k_pd_um_per_px, CalibratedExposure, NoiselessFrame,
    PatchGeometry, SimRng,
};
use gr_sim_world::{
    apply_specular_boost, linear_to_srgb_u8, load_png_rgb8, srgb_u8_to_linear, DatasetSplit,
    RgbdError, RgbdSceneEntry,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::afqw_features::{
    extract_defocus_physics, extract_scene_physics, extract_split_pupil_physics, finite_f32,
    pack_cdaf, AfqwFeatureError, CameraFeatureGeom, DefocusFrameCausal, NonPhaseFrameMeta,
    SceneCausalInput, SplitPupilFrameCausal, SplitPupilPrev, ROI_LUMA_H, ROI_LUMA_W, STRIP_ROWS,
    STRIP_W, YCC_LO_H, YCC_LO_W, ZONE_DIM,
};
use crate::pareto::{
    hypervolume_2d_normalized, hypervolume_3d_normalized, HV_REF_ENERGY_MJ, MWH_TO_MJ,
};

pub const YCC_HI_W: usize = 192;
pub const YCC_HI_H: usize = 128;
pub const SMALL_YCC_MAX_SIDE: usize = 512;
/// `AF-GATE-2` continuous-preview reference cadence (4 pre-S1 `H3_scene` calls
/// billed per steady-framing shot when reporting `hv_3d_qle_4frame_cadence`).
pub const PRE_S1_REF_CADENCE_CALLS: u32 = 4;
/// Conservative Cortex-A7 cycle cost for one `128x96` `AfqwSceneSignature`
/// pass (~6 cycles/pixel for 4x4 mean + coarse abs-gradient).
pub const SCENE_SIG_A7_CYCLES: u64 = (YCC_LO_W * YCC_LO_H * 6) as u64;
/// Standard 19 interior quantiles `0.05, 0.10, ..., 0.95` matching `af_common.py`.
const ECE_N_QUANTILES: usize = 19;

#[derive(Debug, Error)]
pub enum AfqwEvalError {
    #[error("sealed holdout discipline violation: live AFQW evaluation is forbidden on --split holdout (use train or val)")]
    HoldoutForbidden,
    #[error("failed to read AFQW/scene file '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("AFQW checkpoint '{path}' ({role}) rejected: {source}")]
    InvalidModel {
        path: String,
        role: &'static str,
        #[source]
        source: AfqwError,
    },
    #[error("AFQW feature extraction error: {0}")]
    Feature(#[from] AfqwFeatureError),
    #[error("AFQW inference error ({role}): {source}")]
    Inference {
        role: &'static str,
        #[source]
        source: AfqwError,
    },
    #[error("RGB-D scene error: {0}")]
    Rgbd(#[from] RgbdError),
    #[error("depth map SHA-256 mismatch for scene '{id}': expected {expected}, got {actual}")]
    DepthShaMismatch {
        id: String,
        expected: String,
        actual: String,
    },
    #[error("unsupported depth format '{format}' for scene '{id}'")]
    UnsupportedDepthFormat { id: String, format: String },
    #[error("RGB-D eval error: {0}")]
    RgbdEval(String),
    #[error("no AFQW checkpoint paths were supplied")]
    EmptyBundle,
}

/// Optional CLI/config paths to `AFQW v1` checkpoints for live closed-loop eval.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AfqwPaths {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub defocus: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_pupil: Option<PathBuf>,
}

impl AfqwPaths {
    #[inline]
    pub const fn is_any(&self) -> bool {
        self.scene.is_some() || self.defocus.is_some() || self.split_pupil.is_some()
    }
}

/// Pre-S1 slew-energy deadband presets evaluated in live closed-loop runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AfqwFusionPreset {
    Balanced,
    EnergySaving,
    Fast,
    /// Ablation matching `AF-GATE-2`'s `sigma <= 240 µm` always-actuate-and-seat
    /// pre-S1 policy (zero energy deadband).
    NoDeadband,
}

impl AfqwFusionPreset {
    pub const PRE_S1_ALL: [Self; 4] = [
        Self::Balanced,
        Self::EnergySaving,
        Self::Fast,
        Self::NoDeadband,
    ];

    pub const fn slug(self) -> &'static str {
        match self {
            Self::Balanced => "balanced",
            Self::EnergySaving => "energy_saving",
            Self::Fast => "fast",
            Self::NoDeadband => "no_deadband",
        }
    }

    pub const fn to_config(self, pre_s1_scene: bool, on_s1_scene: bool) -> AfqwFusionConfig {
        let mut c = match self {
            Self::Balanced => AfqwFusionConfig::balanced(),
            Self::EnergySaving => AfqwFusionConfig::energy_saving(),
            Self::Fast => AfqwFusionConfig::fast(),
            Self::NoDeadband => AfqwFusionConfig {
                pre_s1_max_sigma_um: 240.0,
                pre_s1_min_snr_dz: 0.0,
                pre_s1_min_deadband_dof: 0.0,
                pre_s1_min_info_gain_nats: 0.0,
                pre_s1_min_saved_ms_per_extra_mwh: 0.0,
                pre_s1_seat_max_sigma_dof: 100.0,
                ..AfqwFusionConfig::balanced()
            },
        };
        c.enable_pre_s1_scene = pre_s1_scene;
        c.enable_on_s1_scene = on_s1_scene;
        c
    }
}

/// Serializable summary of one loaded `AFQW v1` head and its billed target cost.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AfqwHeadInfo {
    pub role: String,
    pub path: String,
    pub sha256: String,
    pub bytes: usize,
    pub trained_camera_id: String,
    pub trained_lens_id: String,
    pub afds_kind: String,
    pub quant_mode: String,
    pub num_experts: usize,
    pub top_k: usize,
    pub in_dim: usize,
    pub spatial_shape: Vec<usize>,
    pub defocus_scale_um: f64,
    pub loss_kind: String,
    pub student_t_df: f64,
    pub sigma_cal_mode: String,
    pub sigma_cal_knots: usize,
    pub has_feat_norm: bool,
    pub uses_phase: bool,
    pub enabled_on_camera: bool,
    pub disabled_reason: Option<String>,
    pub active_params: u64,
    pub total_params: u64,
    pub active_macs: u64,
    pub total_macs: u64,
    pub a7_strict_cycles: u64,
    pub target_cycles: u64,
    pub latency_ms: f64,
    pub a7_800mhz_latency_ms: f64,
    pub flat_ref_800mhz_latency_ms: f64,
    pub energy_mwh: f64,
    pub energy_mj: f64,
}

#[derive(Debug, Clone)]
struct RawHead {
    label: String,
    sha256: String,
    bytes: Vec<u8>,
    afds_kind: AfdsKind,
    arena_len: usize,
}

/// Owned, pre-validated collection of optional `AFQW v1` checkpoint blobs.
#[derive(Debug, Clone)]
pub struct AfqwHeadBundle {
    scene: Option<RawHead>,
    defocus: Option<RawHead>,
    split_pupil: Option<RawHead>,
}

fn validate_raw_head(
    label: String,
    bytes: Vec<u8>,
    role: AfqwHeadRole,
    role_name: &'static str,
) -> Result<RawHead, AfqwEvalError> {
    let model = AfqwModel::parse(&bytes).map_err(|source| AfqwEvalError::InvalidModel {
        path: label.clone(),
        role: role_name,
        source,
    })?;
    // Validate structural role compatibility; `SplitPupil` is checked with
    // `has_pdaf = true` at load time and gated off per camera in `bind_for_camera`.
    let role_pdaf = matches!(role, AfqwHeadRole::SplitPupil);
    model
        .validate_for_head(role, role_pdaf)
        .map_err(|source| AfqwEvalError::InvalidModel {
            path: label.clone(),
            role: role_name,
            source,
        })?;
    let afds_kind =
        model
            .validate_canonical_afds_schema()
            .map_err(|source| AfqwEvalError::InvalidModel {
                path: label.clone(),
                role: role_name,
                source,
            })?;
    let arena_len =
        model
            .physics_res_arena_f32_len()
            .map_err(|source| AfqwEvalError::InvalidModel {
                path: label.clone(),
                role: role_name,
                source,
            })?;
    let sha256 = hex::encode(Sha256::digest(&bytes));
    Ok(RawHead {
        label,
        sha256,
        bytes,
        afds_kind,
        arena_len,
    })
}

fn load_raw_head(
    path: &Path,
    role: AfqwHeadRole,
    role_name: &'static str,
) -> Result<RawHead, AfqwEvalError> {
    let label = path.display().to_string();
    let bytes = fs::read(path).map_err(|source| AfqwEvalError::Io {
        path: label.clone(),
        source,
    })?;
    validate_raw_head(label, bytes, role, role_name)
}

impl AfqwHeadBundle {
    /// Loads and strictly validates all supplied `AFQW v1` checkpoints from disk.
    /// Creates an empty zero-ML bundle (for auditing zero-ML classical extensions
    /// across all 8 camera profiles on `train`/`val` without loading neural weights).
    pub const fn empty() -> Self {
        Self {
            scene: None,
            defocus: None,
            split_pupil: None,
        }
    }

    pub fn load(paths: &AfqwPaths) -> Result<Self, AfqwEvalError> {
        if !paths.is_any() {
            return Err(AfqwEvalError::EmptyBundle);
        }
        let scene = paths
            .scene
            .as_deref()
            .map(|p| load_raw_head(p, AfqwHeadRole::Scene, "H3_scene"))
            .transpose()?;
        let defocus = paths
            .defocus
            .as_deref()
            .map(|p| load_raw_head(p, AfqwHeadRole::Defocus, "H2_defocus"))
            .transpose()?;
        let split_pupil = paths
            .split_pupil
            .as_deref()
            .map(|p| load_raw_head(p, AfqwHeadRole::SplitPupil, "H1_split_pupil"))
            .transpose()?;
        Ok(Self {
            scene,
            defocus,
            split_pupil,
        })
    }

    /// Builds and validates a bundle directly from in-memory `AFQW v1` bytes
    /// (used by tests with zero committed `.afqw` binaries).
    pub fn from_bytes(
        scene: Option<(&str, Vec<u8>)>,
        defocus: Option<(&str, Vec<u8>)>,
        split_pupil: Option<(&str, Vec<u8>)>,
    ) -> Result<Self, AfqwEvalError> {
        if scene.is_none() && defocus.is_none() && split_pupil.is_none() {
            return Err(AfqwEvalError::EmptyBundle);
        }
        Ok(Self {
            scene: scene
                .map(|(l, b)| validate_raw_head(l.to_owned(), b, AfqwHeadRole::Scene, "H3_scene"))
                .transpose()?,
            defocus: defocus
                .map(|(l, b)| {
                    validate_raw_head(l.to_owned(), b, AfqwHeadRole::Defocus, "H2_defocus")
                })
                .transpose()?,
            split_pupil: split_pupil
                .map(|(l, b)| {
                    validate_raw_head(l.to_owned(), b, AfqwHeadRole::SplitPupil, "H1_split_pupil")
                })
                .transpose()?,
        })
    }

    #[inline]
    pub const fn has_scene(&self) -> bool {
        self.scene.is_some()
    }

    #[inline]
    pub const fn has_defocus(&self) -> bool {
        self.defocus.is_some()
    }

    #[inline]
    pub const fn has_split_pupil(&self) -> bool {
        self.split_pupil.is_some()
    }

    /// Binds zero-copy parsed [`AfqwModel`] views and exact target-camera
    /// [`AfqwCostEstimate`]s for `profile`. `H1_split_pupil` is strictly
    /// disabled (`None`, `0` calls) when `profile` has no PDAF hardware.
    pub fn bind_for_camera<'a>(
        &'a self,
        profile: &CameraProfile,
    ) -> Result<AfqwBoundBundle<'a>, AfqwEvalError> {
        let has_pdaf = profile.phase_detect().is_present();
        let comp = profile.compute();
        let mut infos = Vec::new();
        let mut max_arena = 0usize;

        let bind_one = |raw: &'a RawHead,
                        role: AfqwHeadRole,
                        role_name: &'static str,
                        allow_disable_no_pdaf: bool,
                        infos: &mut Vec<AfqwHeadInfo>,
                        max_arena: &mut usize|
         -> Result<Option<BoundHead<'a>>, AfqwEvalError> {
            let model =
                AfqwModel::parse(&raw.bytes).map_err(|source| AfqwEvalError::InvalidModel {
                    path: raw.label.clone(),
                    role: role_name,
                    source,
                })?;
            let cost =
                estimate_afqw_cost(model.arch(), model.quant_mode(), comp).map_err(|source| {
                    AfqwEvalError::InvalidModel {
                        path: raw.label.clone(),
                        role: role_name,
                        source,
                    }
                })?;
            let (enabled, disabled_reason) = match model.validate_for_head(role, has_pdaf) {
                Ok(()) => (true, None),
                Err(AfqwError::PhaseLeakage(_)) if allow_disable_no_pdaf && !has_pdaf => {
                    (false, Some("disabled_zero_pdaf_camera".to_owned()))
                }
                Err(source) => {
                    return Err(AfqwEvalError::InvalidModel {
                        path: raw.label.clone(),
                        role: role_name,
                        source,
                    });
                }
            };
            infos.push(make_head_info(
                raw,
                &model,
                &cost,
                role_name,
                enabled,
                disabled_reason,
            ));
            if enabled {
                *max_arena = (*max_arena).max(raw.arena_len);
                Ok(Some(BoundHead {
                    model,
                    kind: raw.afds_kind,
                    cost,
                }))
            } else {
                Ok(None)
            }
        };

        let scene = match &self.scene {
            Some(r) => bind_one(
                r,
                AfqwHeadRole::Scene,
                "H3_scene",
                false,
                &mut infos,
                &mut max_arena,
            )?,
            None => None,
        };
        let defocus = match &self.defocus {
            Some(r) => bind_one(
                r,
                AfqwHeadRole::Defocus,
                "H2_defocus",
                false,
                &mut infos,
                &mut max_arena,
            )?,
            None => None,
        };
        let split_pupil = match &self.split_pupil {
            Some(r) => bind_one(
                r,
                AfqwHeadRole::SplitPupil,
                "H1_split_pupil",
                true,
                &mut infos,
                &mut max_arena,
            )?,
            None => None,
        };
        let h1_disabled_no_pdaf = self.split_pupil.is_some() && split_pupil.is_none();
        let clk_hz = f64::from(comp.clock_mhz.max(100)) * 1e6;
        let sig_lat_ms = (SCENE_SIG_A7_CYCLES as f64) * 1e3 / clk_hz;
        let sig_energy_mwh = comp.active_power_mw.max(0.0) * sig_lat_ms / 3.6e6;

        Ok(AfqwBoundBundle {
            scene,
            defocus,
            split_pupil,
            h1_disabled_no_pdaf,
            geom: CameraFeatureGeom::from_profile(profile),
            power_mw: comp.active_power_mw.max(0.0),
            sig_lat_ms,
            sig_energy_mwh,
            max_arena,
            infos,
        })
    }
}

fn quant_str(q: AfqwQuantMode) -> &'static str {
    match q {
        AfqwQuantMode::Int8 => "int8",
        AfqwQuantMode::Int4 => "int4",
        AfqwQuantMode::Mixed => "mixed",
    }
}

fn loss_str(l: AfqwLossKind) -> &'static str {
    match l {
        AfqwLossKind::Laplace => "laplace",
        AfqwLossKind::StudentT => "student_t",
    }
}

fn make_head_info(
    raw: &RawHead,
    model: &AfqwModel<'_>,
    cost: &AfqwCostEstimate,
    role_name: &str,
    enabled: bool,
    disabled_reason: Option<String>,
) -> AfqwHeadInfo {
    let a = model.arch();
    let cal = model.calibration();
    AfqwHeadInfo {
        role: role_name.to_owned(),
        path: raw.label.clone(),
        sha256: raw.sha256.clone(),
        bytes: model.raw_bytes_len(),
        trained_camera_id: model.camera_id().to_owned(),
        trained_lens_id: model.lens_id().to_owned(),
        afds_kind: raw.afds_kind.as_str().to_owned(),
        quant_mode: quant_str(model.quant_mode()).to_owned(),
        num_experts: a.num_experts,
        top_k: a.top_k,
        in_dim: a.in_dim,
        spatial_shape: a.spatial_shape().to_vec(),
        defocus_scale_um: a.defocus_scale_um,
        loss_kind: loss_str(a.loss_kind).to_owned(),
        student_t_df: a.student_t_df,
        sigma_cal_mode: format!("{:?}", cal.mode).to_ascii_lowercase(),
        sigma_cal_knots: cal.knots_x().len(),
        has_feat_norm: model.feat_norm().is_some(),
        uses_phase: raw.afds_kind.uses_phase(),
        enabled_on_camera: enabled,
        disabled_reason,
        active_params: cost.active_params,
        total_params: cost.total_params,
        active_macs: cost.active_macs,
        total_macs: cost.total_macs,
        a7_strict_cycles: cost.a7_strict_cycles,
        target_cycles: cost.target_cycles,
        latency_ms: cost.latency_ms,
        a7_800mhz_latency_ms: cost.a7_800mhz_latency_ms,
        flat_ref_800mhz_latency_ms: cost.flat_ref_800mhz_latency_ms,
        energy_mwh: cost.energy_mwh,
        energy_mj: cost.energy_mj,
    }
}

pub struct BoundHead<'a> {
    pub model: AfqwModel<'a>,
    pub kind: AfdsKind,
    pub cost: AfqwCostEstimate,
}

/// Camera-bound zero-copy parsed `AFQW v1` models (shared read-only across threads).
pub struct AfqwBoundBundle<'a> {
    pub scene: Option<BoundHead<'a>>,
    pub defocus: Option<BoundHead<'a>>,
    pub split_pupil: Option<BoundHead<'a>>,
    pub h1_disabled_no_pdaf: bool,
    pub geom: CameraFeatureGeom,
    pub power_mw: f64,
    pub sig_lat_ms: f64,
    pub sig_energy_mwh: f64,
    pub max_arena: usize,
    pub infos: Vec<AfqwHeadInfo>,
}

/// Reusable per-trial scratch buffers for live `AFQW v1` inference.
pub struct AfqwRuntimeScratch {
    pub arena: Vec<f32>,
    pub noise_buf: Vec<f32>,
    pub ycc_buf: Vec<u8>,
}

impl AfqwRuntimeScratch {
    pub fn new(max_arena: usize) -> Self {
        Self {
            arena: vec![0.0f32; max_arena],
            noise_buf: Vec::new(),
            ycc_buf: vec![0u8; 3 * YCC_LO_W * YCC_LO_H],
        }
    }
}

/// Output of one live causal `AFQW v1` head invocation.
#[derive(Debug, Clone, Copy)]
pub struct LiveHeadCall {
    pub obs: AfqwObservation,
    pub pred: AfqwPrediction,
    pub anchor_mu_um: f64,
    pub latency_ms: f64,
    pub energy_mwh: f64,
}

fn pred_to_obs(
    head: AfqwHeadKind,
    pred: &AfqwPrediction,
    in_pdaf_region: bool,
    uses_phase: bool,
    timestamp_ms: f64,
    scene_sig: Option<AfqwSceneSignature>,
) -> AfqwObservation {
    let likelihood = match pred.loss_kind {
        AfqwLossKind::Laplace => AfqwLikelihoodKind::Laplace,
        AfqwLossKind::StudentT => AfqwLikelihoodKind::StudentT {
            df: pred.student_t_df,
        },
    };
    AfqwObservation {
        head,
        mu_defocus_um: pred.mu_defocus_um,
        sigma_cal_um: pred.b_cal_um,
        scale_um: pred.scale_um,
        likelihood,
        in_pdaf_region,
        uses_phase,
        timestamp_ms,
        scene_sig,
    }
}

impl AfqwBoundBundle<'_> {
    /// Required frame-history length for the loaded `H2_defocus` model (`2` or `3`).
    pub fn defocus_len(&self) -> Option<usize> {
        self.defocus.as_ref().map(|h| match h.kind {
            AfdsKind::Defocus3 => 3,
            _ => 2,
        })
    }

    /// Runs `H3_scene` strictly from phase-free [`SceneCausalInput`].
    pub fn run_scene(
        &self,
        input: &SceneCausalInput<'_>,
        in_pdaf_region: bool,
        timestamp_ms: f64,
        scene_sig: Option<AfqwSceneSignature>,
        arena: &mut [f32],
    ) -> Result<Option<LiveHeadCall>, AfqwEvalError> {
        let Some(h) = &self.scene else {
            return Ok(None);
        };
        let ds = h.model.arch().defocus_scale_um;
        let feat = extract_scene_physics(input, &self.geom, ds)?;
        let pred = h
            .model
            .forward_physics_res(
                &PhysicsResInput {
                    x: &feat.x,
                    apply_feat_norm: h.model.feat_norm().is_some(),
                    img: AfqwSpatialInput::U8(&feat.img),
                    cond: &feat.cond,
                    anchor_mu_um: f64::from(feat.anchor_mu_um),
                    anchor_sig_um: f64::from(feat.anchor_sig_um),
                },
                arena,
            )
            .map_err(|source| AfqwEvalError::Inference {
                role: "H3_scene",
                source,
            })?;
        Ok(Some(LiveHeadCall {
            obs: pred_to_obs(
                AfqwHeadKind::Scene,
                &pred,
                in_pdaf_region,
                false,
                timestamp_ms,
                scene_sig,
            ),
            pred,
            anchor_mu_um: f64::from(feat.anchor_mu_um),
            latency_ms: h.cost.latency_ms,
            energy_mwh: h.cost.energy_mwh,
        }))
    }

    /// Runs `H2_defocus` strictly from phase-free [`DefocusFrameCausal`] history.
    pub fn run_defocus(
        &self,
        frames: &[DefocusFrameCausal],
        in_pdaf_region: bool,
        timestamp_ms: f64,
        arena: &mut [f32],
    ) -> Result<Option<LiveHeadCall>, AfqwEvalError> {
        let Some(h) = &self.defocus else {
            return Ok(None);
        };
        let ds = h.model.arch().defocus_scale_um;
        let feat = extract_defocus_physics(frames, &self.geom, ds)?;
        let pred = h
            .model
            .forward_physics_res(
                &PhysicsResInput {
                    x: &feat.x,
                    apply_feat_norm: h.model.feat_norm().is_some(),
                    img: AfqwSpatialInput::U8(&feat.img),
                    cond: &feat.cond,
                    anchor_mu_um: f64::from(feat.anchor_mu_um),
                    anchor_sig_um: f64::from(feat.anchor_sig_um),
                },
                arena,
            )
            .map_err(|source| AfqwEvalError::Inference {
                role: "H2_defocus",
                source,
            })?;
        Ok(Some(LiveHeadCall {
            obs: pred_to_obs(
                AfqwHeadKind::Defocus,
                &pred,
                in_pdaf_region,
                false,
                timestamp_ms,
                None,
            ),
            pred,
            anchor_mu_um: f64::from(feat.anchor_mu_um),
            latency_ms: h.cost.latency_ms,
            energy_mwh: h.cost.energy_mwh,
        }))
    }

    /// Runs `H1_split_pupil` (returns `Ok(None)` when disabled or `!in_pdaf_region`).
    pub fn run_split_pupil(
        &self,
        cur: &SplitPupilFrameCausal,
        prev1: Option<&SplitPupilPrev>,
        prev2: Option<&SplitPupilPrev>,
        in_pdaf_region: bool,
        timestamp_ms: f64,
        arena: &mut [f32],
    ) -> Result<Option<LiveHeadCall>, AfqwEvalError> {
        let Some(h) = &self.split_pupil else {
            return Ok(None);
        };
        if !in_pdaf_region || !cur.has_phase {
            return Ok(None);
        }
        let ds = h.model.arch().defocus_scale_um;
        let feat = extract_split_pupil_physics(cur, prev1, prev2, &self.geom, ds)?;
        let pred = h
            .model
            .forward_physics_res(
                &PhysicsResInput {
                    x: &feat.x,
                    apply_feat_norm: h.model.feat_norm().is_some(),
                    img: AfqwSpatialInput::F32(&feat.img),
                    cond: &feat.cond,
                    anchor_mu_um: f64::from(feat.anchor_mu_um),
                    anchor_sig_um: f64::from(feat.anchor_sig_um),
                },
                arena,
            )
            .map_err(|source| AfqwEvalError::Inference {
                role: "H1_split_pupil",
                source,
            })?;
        Ok(Some(LiveHeadCall {
            obs: pred_to_obs(
                AfqwHeadKind::SplitPupil,
                &pred,
                true,
                true,
                timestamp_ms,
                None,
            ),
            pred,
            anchor_mu_um: f64::from(feat.anchor_mu_um),
            latency_ms: h.cost.latency_ms,
            energy_mwh: h.cost.energy_mwh,
        }))
    }
}

// ---------------------------------------------------------------------------
// Plant-side live sensor-frame renderers (output ONLY noisy pixel buffers!)
// ---------------------------------------------------------------------------

fn srgb_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut a = [0.0f32; 256];
        for (i, slot) in a.iter_mut().enumerate() {
            *slot = srgb_u8_to_linear(i as u8);
        }
        a
    })
}

fn lin_to_srgb_lut() -> &'static [u8; 4097] {
    static LUT: OnceLock<[u8; 4097]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut a = [0u8; 4097];
        for (i, slot) in a.iter_mut().enumerate() {
            *slot = linear_to_srgb_u8((i as f32) / 4096.0);
        }
        a
    })
}

#[inline]
pub fn fast_srgb_u8(lin: f32) -> u8 {
    let idx = (lin.clamp(0.0, 1.0) * 4096.0 + 0.5) as usize;
    lin_to_srgb_lut()[idx.min(4096)]
}

fn resize_rgb8_area(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let mut out = vec![0u8; dw * dh * 3];
    for y in 0..dh {
        let y0 = (y * sh) / dh;
        let y1 = (((y + 1) * sh) / dh).max(y0 + 1).min(sh);
        for x in 0..dw {
            let x0 = (x * sw) / dw;
            let x1 = (((x + 1) * sw) / dw).max(x0 + 1).min(sw);
            let (mut sr, mut sg, mut sb) = (0u64, 0u64, 0u64);
            let cnt = ((y1 - y0) * (x1 - x0)) as u64;
            for yy in y0..y1 {
                let row = yy * sw;
                for xx in x0..x1 {
                    let i = (row + xx) * 3;
                    sr += u64::from(src[i]);
                    sg += u64::from(src[i + 1]);
                    sb += u64::from(src[i + 2]);
                }
            }
            let o = (y * dw + x) * 3;
            out[o] = ((sr + cnt / 2) / cnt) as u8;
            out[o + 1] = ((sg + cnt / 2) / cnt) as u8;
            out[o + 2] = ((sb + cnt / 2) / cnt) as u8;
        }
    }
    out
}

fn box_blur_rgb(src: &[f32], w: usize, h: usize, rad: usize) -> Vec<f32> {
    if rad == 0 {
        return src.to_vec();
    }
    let r = rad
        .min(w.saturating_sub(1) / 2)
        .min(h.saturating_sub(1) / 2);
    if r == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0.0f32; w * h * 3];
    let mut out = vec![0.0f32; w * h * 3];
    let inv = 1.0 / ((2 * r + 1) as f32);
    for y in 0..h {
        let row = &src[y * w * 3..(y + 1) * w * 3];
        let dst = &mut tmp[y * w * 3..(y + 1) * w * 3];
        let mut s0 = row[0] * (r as f32);
        let mut s1 = row[1] * (r as f32);
        let mut s2 = row[2] * (r as f32);
        for x in 0..=r {
            s0 += row[x * 3];
            s1 += row[x * 3 + 1];
            s2 += row[x * 3 + 2];
        }
        for x in 0..w {
            dst[x * 3] = s0 * inv;
            dst[x * 3 + 1] = s1 * inv;
            dst[x * 3 + 2] = s2 * inv;
            let add = (x + r + 1).min(w - 1);
            let sub = x.saturating_sub(r);
            s0 += row[add * 3] - row[sub * 3];
            s1 += row[add * 3 + 1] - row[sub * 3 + 1];
            s2 += row[add * 3 + 2] - row[sub * 3 + 2];
        }
    }
    let mut col_sum = vec![0.0f32; w * 3];
    let top = &tmp[..w * 3];
    for i in 0..w * 3 {
        col_sum[i] = top[i] * (r as f32);
    }
    for y in 0..=r {
        let row = &tmp[y * w * 3..(y + 1) * w * 3];
        for i in 0..w * 3 {
            col_sum[i] += row[i];
        }
    }
    for y in 0..h {
        let dst = &mut out[y * w * 3..(y + 1) * w * 3];
        for i in 0..w * 3 {
            dst[i] = col_sum[i] * inv;
        }
        let add = (y + r + 1).min(h - 1);
        let sub = y.saturating_sub(r);
        let ra = &tmp[add * w * 3..(add + 1) * w * 3];
        let rs = &tmp[sub * w * 3..(sub + 1) * w * 3];
        for i in 0..w * 3 {
            col_sum[i] += ra[i] - rs[i];
        }
    }
    out
}

#[inline]
pub fn lv_raw_dims_for_profile(profile: &CameraProfile) -> (usize, usize) {
    if profile.id.as_str().starts_with("ricoh_gr") {
        (736, 512)
    } else {
        (768, 512)
    }
}

fn noisy_hi_lin_to_ycc_128x96(hi_noisy: &[f32], inv_wh: f32, out_ycc: &mut [u8]) {
    let plane_hi = YCC_HI_W * YCC_HI_H;
    let mut ycc_hi_hwc = vec![0u8; plane_hi * 3];
    for i in 0..plane_hi {
        let r = f32::from(fast_srgb_u8(hi_noisy[i * 3].max(0.0) * inv_wh));
        let g = f32::from(fast_srgb_u8(hi_noisy[i * 3 + 1].max(0.0) * inv_wh));
        let b = f32::from(fast_srgb_u8(hi_noisy[i * 3 + 2].max(0.0) * inv_wh));
        ycc_hi_hwc[i * 3] = (0.299 * r + 0.587 * g + 0.114 * b)
            .round()
            .clamp(0.0, 255.0) as u8;
        ycc_hi_hwc[i * 3 + 1] = (128.0 - 0.168_736 * r - 0.331_264 * g + 0.5 * b)
            .round()
            .clamp(0.0, 255.0) as u8;
        ycc_hi_hwc[i * 3 + 2] = (128.0 + 0.5 * r - 0.418_688 * g - 0.081_312 * b)
            .round()
            .clamp(0.0, 255.0) as u8;
    }
    let ycc_lo_hwc = resize_rgb8_area(&ycc_hi_hwc, YCC_HI_W, YCC_HI_H, YCC_LO_W, YCC_LO_H);
    let plane_lo = YCC_LO_W * YCC_LO_H;
    for i in 0..plane_lo {
        out_ycc[i] = ycc_lo_hwc[i * 3];
        out_ycc[plane_lo + i] = ycc_lo_hwc[i * 3 + 1];
        out_ycc[2 * plane_lo + i] = ycc_lo_hwc[i * 3 + 2];
    }
}

/// Plant-side precomputed 4-tier linear-RGB blur pyramid for one real RGB-D
/// scene (matching `af/data/src/build.rs::render_small_ycc`).
///
/// The internal depth map is used strictly by the forward optical renderer to
/// compute per-pixel CoC blur; it is never exposed to feature extractors or
/// controllers.
pub struct SmallYccScene {
    sw: usize,
    sh: usize,
    b0: Vec<f32>,
    b1: Vec<f32>,
    b2: Vec<f32>,
    b3: Vec<f32>,
    depth_m: Vec<f32>,
    fallback_depth_m: f64,
}

impl SmallYccScene {
    /// Loads a non-holdout [`RgbdSceneEntry`] (verifying `depth_sha256`) and
    /// precomputes its 4-tier linear-RGB blur pyramid scaled to `lv_raw_w`.
    pub fn from_rgbd_entry(
        data_dir: &Path,
        entry: &RgbdSceneEntry,
        depth_bounds_m: [f64; 2],
        lv_raw_w: usize,
    ) -> Result<Self, AfqwEvalError> {
        if entry.split == DatasetSplit::LockedHoldout {
            return Err(AfqwEvalError::HoldoutForbidden);
        }
        if entry.depth_format != "ieee754_f32_le_row_major_meters_nan_invalid" {
            return Err(AfqwEvalError::UnsupportedDepthFormat {
                id: entry.id.clone(),
                format: entry.depth_format.clone(),
            });
        }
        let img_path = data_dir.join(&entry.image_path);
        let rgb_full = load_png_rgb8(&entry.id, &img_path, entry.width, entry.height)?;
        let depth_path = data_dir.join(&entry.depth_path);
        let raw_depth = fs::read(&depth_path).map_err(|source| AfqwEvalError::Io {
            path: depth_path.display().to_string(),
            source,
        })?;
        let ow = entry.width as usize;
        let oh = entry.height as usize;
        let expected = ow * oh * 4;
        if raw_depth.len() != expected {
            return Err(AfqwEvalError::Rgbd(RgbdError::DepthSizeMismatch {
                id: entry.id.clone(),
                expected,
                actual: raw_depth.len(),
            }));
        }
        let actual_sha = hex::encode(Sha256::digest(&raw_depth));
        if actual_sha != entry.depth_sha256 {
            return Err(AfqwEvalError::DepthShaMismatch {
                id: entry.id.clone(),
                expected: entry.depth_sha256.clone(),
                actual: actual_sha,
            });
        }

        let m = ow.max(oh);
        let (sw, sh) = if m <= SMALL_YCC_MAX_SIDE {
            (ow, oh)
        } else {
            let s = (SMALL_YCC_MAX_SIDE as f64) / (m as f64);
            (
                ((ow as f64) * s).round().max(16.0) as usize,
                ((oh as f64) * s).round().max(16.0) as usize,
            )
        };
        let rgb_ds = resize_rgb8_area(&rgb_full, ow, oh, sw, sh);
        let lut = srgb_lut();
        let spec_thr = entry.radiance_metadata.specular_threshold_linear as f32;
        let spec_boost = (entry.radiance_metadata.specular_boost_linear as f32).max(1.0);
        let mut b0 = Vec::with_capacity(sw * sh * 3);
        for i in 0..sw * sh {
            let raw = [
                lut[usize::from(rgb_ds[i * 3])],
                lut[usize::from(rgb_ds[i * 3 + 1])],
                lut[usize::from(rgb_ds[i * 3 + 2])],
            ];
            let (boosted, _) = apply_specular_boost(raw, spec_thr, spec_boost);
            b0.extend_from_slice(&boosted);
        }

        let d_lo = depth_bounds_m[0] as f32;
        let d_hi = depth_bounds_m[1] as f32;
        let mut depth_m = vec![f32::NAN; sw * sh];
        for y in 0..sh {
            let sy = ((y * oh) / sh).min(oh - 1);
            for x in 0..sw {
                let sx = ((x * ow) / sw).min(ow - 1);
                let off = (sy * ow + sx) * 4;
                let d = f32::from_le_bytes([
                    raw_depth[off],
                    raw_depth[off + 1],
                    raw_depth[off + 2],
                    raw_depth[off + 3],
                ]);
                if d.is_finite() && d >= d_lo && d <= d_hi {
                    depth_m[y * sw + x] = d;
                }
            }
        }

        Ok(Self::from_linear_rgb_depth(
            b0,
            depth_m,
            sw,
            sh,
            entry.subject_depth_m.max(0.05),
            lv_raw_w,
        ))
    }

    fn from_linear_rgb_depth(
        b0: Vec<f32>,
        depth_m: Vec<f32>,
        sw: usize,
        sh: usize,
        fallback_depth_m: f64,
        lv_raw_w: usize,
    ) -> Self {
        let lv_to_canon = (sw as f64) / (lv_raw_w.max(1) as f64);
        let r1 = (2.0 * lv_to_canon).round().max(1.0) as usize;
        let r2 = (5.0 * lv_to_canon).round().max(2.0) as usize;
        let r3 = (11.0 * lv_to_canon).round().max(4.0) as usize;
        let b1 = box_blur_rgb(&b0, sw, sh, r1);
        let b2 = box_blur_rgb(&b1, sw, sh, r2.saturating_sub(r1).max(1));
        let b3 = box_blur_rgb(&b2, sw, sh, r3.saturating_sub(r2).max(1));
        Self {
            sw,
            sh,
            b0,
            b1,
            b2,
            b3,
            depth_m,
            fallback_depth_m,
        }
    }

    fn composite_hi_lin(&self, profile: &CameraProfile, af_f: f64, focus_ext_um: f64) -> Vec<f32> {
        let (lv_w, _) = lv_raw_dims_for_profile(profile);
        let lv_px_um = (profile.sensor().width_mm * 1_000.0) / (lv_w as f64);
        let fl_mm = profile.lens.focal_length_mm.max(1.0);
        let fl2_um = fl_mm * fl_mm * 1_000.0;
        let ext_of = |d_m: f64| fl2_um / (d_m * 1_000.0 - fl_mm).max(1.0);
        let fallback_ext = ext_of(self.fallback_depth_m);
        let coc_scale = 0.5 / (af_f.max(0.5) * lv_px_um.max(1e-3));

        // Fuse per-pixel CoC composite directly with area-downsample to 192x128.
        let mut hi_lin = vec![0.0f32; YCC_HI_W * YCC_HI_H * 3];
        for y in 0..YCC_HI_H {
            let y0 = (y * self.sh) / YCC_HI_H;
            let y1 = (((y + 1) * self.sh) / YCC_HI_H).max(y0 + 1).min(self.sh);
            for x in 0..YCC_HI_W {
                let x0 = (x * self.sw) / YCC_HI_W;
                let x1 = (((x + 1) * self.sw) / YCC_HI_W).max(x0 + 1).min(self.sw);
                let (mut sr, mut sg, mut sb) = (0.0f64, 0.0f64, 0.0f64);
                let inv = 1.0 / (((y1 - y0) * (x1 - x0)) as f64);
                for yy in y0..y1 {
                    let row = yy * self.sw;
                    for xx in x0..x1 {
                        let i = row + xx;
                        let dm = self.depth_m[i];
                        let z_ext = if dm.is_finite() && dm > 0.0 {
                            ext_of(f64::from(dm))
                        } else {
                            fallback_ext
                        };
                        let coc_rad_lv = ((z_ext - focus_ext_um).abs() * coc_scale) as f32;
                        let (lo, hi, t) = if coc_rad_lv <= 2.0 {
                            (
                                self.b0.as_slice(),
                                self.b1.as_slice(),
                                (coc_rad_lv * 0.5).clamp(0.0, 1.0),
                            )
                        } else if coc_rad_lv <= 5.0 {
                            (
                                self.b1.as_slice(),
                                self.b2.as_slice(),
                                ((coc_rad_lv - 2.0) / 3.0).clamp(0.0, 1.0),
                            )
                        } else {
                            (
                                self.b2.as_slice(),
                                self.b3.as_slice(),
                                ((coc_rad_lv - 5.0) / 6.0).clamp(0.0, 1.0),
                            )
                        };
                        let o = i * 3;
                        sr += f64::from(lo[o] + (hi[o] - lo[o]) * t);
                        sg += f64::from(lo[o + 1] + (hi[o + 1] - lo[o + 1]) * t);
                        sb += f64::from(lo[o + 2] + (hi[o + 2] - lo[o + 2]) * t);
                    }
                }
                let o = (y * YCC_HI_W + x) * 3;
                hi_lin[o] = (sr * inv) as f32;
                hi_lin[o + 1] = (sg * inv) as f32;
                hi_lin[o + 2] = (sb * inv) as f32;
            }
        }
        hi_lin
    }

    /// Renders a defocused, noisy planar CHW `128x96` BT.601 `YCbCr` live-view
    /// frame using a calibrated sensor exposure (matching `af/data/src/build.rs`).
    pub fn render_ycc_128x96(
        &self,
        profile: &CameraProfile,
        af_f: f64,
        focus_ext_um: f64,
        exp: &CalibratedExposure,
        rng: &mut SimRng,
        out_ycc: &mut [u8],
    ) {
        let hi_lin = self.composite_hi_lin(profile, af_f, focus_ext_um);
        let (lv_w, lv_h) = lv_raw_dims_for_profile(profile);
        let lv_bin = ((lv_w * lv_h) / (YCC_HI_W * YCC_HI_H)).clamp(1, 8) as u8;
        let mut hi_noisy = vec![0.0f32; hi_lin.len()];
        exp.sample_noisy_into(&hi_lin, &mut hi_noisy, 1.0, lv_bin, rng);
        let inv_wh = (1.0 / exp.white_headroom.max(0.1)) as f32;
        noisy_hi_lin_to_ycc_128x96(&hi_noisy, inv_wh, out_ycc);
    }

    /// Renders a defocused, noisy `128x96` `YCbCr` frame using the profile's
    /// analytic shot/read noise parameters (used when no calibration file is loaded).
    pub fn render_ycc_128x96_analytic(
        &self,
        profile: &CameraProfile,
        af_f: f64,
        focus_ext_um: f64,
        eff_ev: f64,
        rng: &mut SimRng,
        out_ycc: &mut [u8],
    ) {
        let mut hi_lin = self.composite_hi_lin(profile, af_f, focus_ext_um);
        let (sig_shot, sig_read) = analytic_noise_sigmas(profile, eff_ev, 8);
        for v in &mut hi_lin {
            let s = (sig_shot * sig_shot * f64::from(v.max(0.0)) + sig_read * sig_read).sqrt();
            *v = (f64::from(*v) + s * rng.standard_normal()).clamp(0.0, 1.0) as f32;
        }
        noisy_hi_lin_to_ycc_128x96(&hi_lin, 1.0, out_ycc);
    }
}

/// Samples a noisy `48x32` sRGB ROI luma patch from a live 2D [`NoiselessFrame`]
/// (matching `af/data/src/build.rs::sample_roi_luma_u8`).
pub fn sample_roi_luma_u8(
    frame: &NoiselessFrame,
    geom: &PatchGeometry,
    exp: &CalibratedExposure,
    coadd: u8,
    buf: &mut Vec<f32>,
    rng: &mut SimRng,
) -> [u8; ROI_LUMA_W * ROI_LUMA_H] {
    buf.resize(frame.full.len(), 0.0);
    exp.sample_noisy_into(&frame.full, buf, 1.0, coadd.clamp(1, 8), rng);
    let fw = geom.full_w();
    let pad = geom.cdaf_pad;
    let rw = geom.roi_w;
    let rh = geom.roi_h;
    let inv_wh = (1.0 / exp.white_headroom.max(0.1)) as f32;
    let mut out = [0u8; ROI_LUMA_W * ROI_LUMA_H];
    for y in 0..ROI_LUMA_H {
        let y0 = pad + (y * rh) / ROI_LUMA_H;
        let y1 = pad + (((y + 1) * rh) / ROI_LUMA_H).max((y * rh) / ROI_LUMA_H + 1);
        for x in 0..ROI_LUMA_W {
            let x0 = pad + (x * rw) / ROI_LUMA_W;
            let x1 = pad + (((x + 1) * rw) / ROI_LUMA_W).max((x * rw) / ROI_LUMA_W + 1);
            let mut s = 0.0f32;
            let mut cnt = 0u32;
            for yy in y0..y1 {
                for xx in x0..x1 {
                    s += buf[yy * fw + xx].max(0.0);
                    cnt += 1;
                }
            }
            out[y * ROI_LUMA_W + x] = fast_srgb_u8((s / cnt as f32) * inv_wh);
        }
    }
    out
}

fn analytic_noise_sigmas(profile: &CameraProfile, eff_ev: f64, coadd: u8) -> (f64, f64) {
    let s = profile.sensor();
    let k = f64::from(coadd.clamp(1, 8));
    let gain = (10.0 - eff_ev)
        .max(0.0)
        .exp2()
        .clamp(1.0, s.max_iso / s.base_iso.max(50.0));
    let e_white = (s.full_well_e.max(5_000.0) / gain).max(12.0);
    let sig_shot = (s.shot_noise_gain.max(1.0) / (e_white * k)).sqrt();
    let sig_read = (s.read_noise_e.max(0.5) / e_white) / k.sqrt();
    (sig_shot.min(0.45), sig_read.min(0.35))
}

/// Plant-side deterministic 2-layer textured stimulus for the 9-scenario
/// `profile_eval` benchmark (renders real defocused, noisy `Small YCC 128x96`,
/// `roi_luma 48x32`, and split-pupil `9x116` L/R strips; carries zero
/// semantic-depth shortcut and never leaks `z_subj` or tolerances to extractors).
pub struct ProceduralProfileScene {
    ycc: SmallYccScene,
    roi_fg: [f32; ROI_LUMA_W * ROI_LUMA_H],
    roi_bg: [f32; ROI_LUMA_W * ROI_LUMA_H],
    strip_tex: [f32; STRIP_ROWS * 192],
    has_bg: bool,
    hv_ratio: f64,
}

/// Plant-side optical state for one procedural profile frame render.
#[derive(Debug, Clone, Copy)]
pub struct ProceduralFrameState {
    pub aperture_f: f64,
    pub eff_ev: f64,
    pub focus_ext_um: f64,
    pub subject_z_um: f64,
    pub bg_z_um: Option<f64>,
    pub phase_gain: f64,
    pub phase_bias_um: f64,
    pub coadd: u8,
}

impl ProceduralProfileScene {
    pub fn new(
        seed: u64,
        profile: &CameraProfile,
        contrast: f64,
        hv_ratio: f64,
        subj_depth_m: f64,
        has_bg: bool,
    ) -> Self {
        let mut rng = SimRng::from_seed(seed ^ 0xA700_5CE0_1234_9911);
        let sw = YCC_HI_W;
        let sh = YCC_HI_H;
        let mut b0 = vec![0.0f32; sw * sh * 3];
        let mut depth_m = vec![subj_depth_m.max(0.08) as f32; sw * sh];
        let ph0 = rng.uniform(0.0, std::f64::consts::TAU);
        let ph1 = rng.uniform(0.0, std::f64::consts::TAU);
        let tint_r = rng.uniform(0.85, 1.15);
        let tint_b = rng.uniform(0.85, 1.15);
        let ax = contrast * hv_ratio.clamp(0.02, 1.0);
        let ay = contrast * (1.0 - 0.5 * hv_ratio.clamp(0.0, 1.0));
        for y in 0..sh {
            let ny = y as f64 / sh as f64;
            for x in 0..sw {
                let nx = x as f64 / sw as f64;
                let in_fg = !has_bg || ((nx - 0.5).abs() < 0.22 && (ny - 0.5).abs() < 0.26);
                let base = if in_fg { 0.22 } else { 0.30 - 0.08 * ny };
                let tx = (nx * 41.0 + ph0).sin() * 0.5
                    + (nx * 107.0 + ph1).sin() * 0.35
                    + (nx * 211.0).cos() * 0.15;
                let ty = (ny * 37.0 + ph1).sin() * 0.55 + (ny * 97.0 + ph0).cos() * 0.45;
                let lum = (base + 0.14 * (ax * tx + ay * ty) + 0.02 * rng.standard_normal())
                    .clamp(0.01, 0.95);
                let o = (y * sw + x) * 3;
                b0[o] = (lum * tint_r).clamp(0.0, 1.0) as f32;
                b0[o + 1] = lum as f32;
                b0[o + 2] = (lum * tint_b).clamp(0.0, 1.0) as f32;
                if !in_fg {
                    depth_m[y * sw + x] = 12.0;
                }
            }
        }
        let (lv_w, _) = lv_raw_dims_for_profile(profile);
        let ycc = SmallYccScene::from_linear_rgb_depth(b0, depth_m, sw, sh, subj_depth_m, lv_w);

        let mut roi_fg = [0.0f32; ROI_LUMA_W * ROI_LUMA_H];
        let mut roi_bg = [0.0f32; ROI_LUMA_W * ROI_LUMA_H];
        for y in 0..ROI_LUMA_H {
            for x in 0..ROI_LUMA_W {
                let fx = x as f64;
                let fy = y as f64;
                let p_fg = 0.24
                    + 0.16 * ax * ((fx * 0.9 + ph0).sin() + 0.5 * (fx * 2.1).cos())
                    + 0.16 * ay * ((fy * 0.8 + ph1).sin() + 0.5 * (fy * 1.9).cos())
                    + 0.06 * contrast * rng.standard_normal();
                let p_bg = 0.30
                    + 0.20 * contrast * ((fx * 1.3 - ph1).sin() + (fy * 1.1 + ph0).cos())
                    + 0.08 * contrast * rng.standard_normal();
                roi_fg[y * ROI_LUMA_W + x] = p_fg.clamp(0.01, 0.95) as f32;
                roi_bg[y * ROI_LUMA_W + x] = p_bg.clamp(0.01, 0.95) as f32;
            }
        }

        let mut strip_tex = [0.0f32; STRIP_ROWS * 192];
        for r in 0..STRIP_ROWS {
            let rp = ph0 + 0.73 * (r as f64);
            for x in 0..192 {
                let fx = x as f64;
                let v = 0.25
                    + 0.18 * ax * (0.5 * (fx * 0.19 + rp).sin() + 0.35 * (fx * 0.53 - rp).cos())
                    + 0.09 * ax * rng.standard_normal();
                strip_tex[r * 192 + x] = v.clamp(0.01, 0.95) as f32;
            }
        }
        Self {
            ycc,
            roi_fg,
            roi_bg,
            strip_tex,
            has_bg,
            hv_ratio,
        }
    }

    pub fn render_ycc(
        &self,
        profile: &CameraProfile,
        st: ProceduralFrameState,
        rng: &mut SimRng,
        out_ycc: &mut [u8],
    ) {
        self.ycc.render_ycc_128x96_analytic(
            profile,
            st.aperture_f,
            st.focus_ext_um,
            st.eff_ev,
            rng,
            out_ycc,
        );
    }

    pub fn render_roi_luma(
        &self,
        profile: &CameraProfile,
        st: ProceduralFrameState,
        rng: &mut SimRng,
    ) -> [u8; ROI_LUMA_W * ROI_LUMA_H] {
        // Each 48x32 ROI pixel spans ~2 native sensor pixels (96x64 -> 48x32).
        let px_um = (2.0 * profile.sensor().pixel_pitch_um).max(1.0);
        let rad_of = |dz_um: f64| -> usize {
            let coc_r = 0.5 * dz_um.abs() / (st.aperture_f.max(0.5) * px_um);
            coc_r.round().clamp(0.0, 10.0) as usize
        };
        let r_fg = rad_of(st.subject_z_um - st.focus_ext_um);
        let r_bg = rad_of(st.bg_z_um.unwrap_or(st.subject_z_um) - st.focus_ext_um);
        let (sig_shot, sig_read) =
            analytic_noise_sigmas(profile, st.eff_ev, st.coadd.saturating_mul(2).min(8));
        let mut out = [0u8; ROI_LUMA_W * ROI_LUMA_H];
        for y in 0..ROI_LUMA_H {
            for x in 0..ROI_LUMA_W {
                let in_fg = !self.has_bg || ((10..38).contains(&x) && (6..26).contains(&y));
                let (src, rad) = if in_fg {
                    (&self.roi_fg, r_fg)
                } else {
                    (&self.roi_bg, r_bg)
                };
                let y0 = y.saturating_sub(rad);
                let y1 = (y + rad + 1).min(ROI_LUMA_H);
                let x0 = x.saturating_sub(rad);
                let x1 = (x + rad + 1).min(ROI_LUMA_W);
                let mut sum = 0.0f32;
                for yy in y0..y1 {
                    for xx in x0..x1 {
                        sum += src[yy * ROI_LUMA_W + xx];
                    }
                }
                let m = f64::from(sum) / (((y1 - y0) * (x1 - x0)) as f64);
                let s = (sig_shot * sig_shot * m + sig_read * sig_read).sqrt();
                let noisy = (m + s * rng.standard_normal()).clamp(0.0, 1.0) as f32;
                out[y * ROI_LUMA_W + x] = fast_srgb_u8(noisy);
            }
        }
        out
    }

    pub fn render_split_pupil(
        &self,
        profile: &CameraProfile,
        obs: &AfObservation,
        meta: NonPhaseFrameMeta,
        st: ProceduralFrameState,
        geom: &CameraFeatureGeom,
        rng: &mut SimRng,
    ) -> Option<SplitPupilFrameCausal> {
        let arr = profile.phase_detect().array()?;
        if !obs.pdaf_zones.iter().any(|z| z.in_pdaf_region) {
            return None;
        }
        let k_pd = arr.phase_slope_um_per_px(st.aperture_f).max(1.0);
        let eff_def_fg = (st.subject_z_um - st.focus_ext_um) * st.phase_gain + st.phase_bias_um;
        let eff_def_bg = (st.bg_z_um.unwrap_or(st.subject_z_um) - st.focus_ext_um) * st.phase_gain
            + st.phase_bias_um;
        let is_quad = matches!(profile.phase_detect(), PhaseDetectSpec::QuadPd(_));
        let hv_gain = if is_quad {
            1.0
        } else {
            self.hv_ratio.clamp(0.05, 1.0)
        };
        let px_um = profile.sensor().pixel_pitch_um.max(1.0);
        let (sig_shot, sig_read) = analytic_noise_sigmas(profile, st.eff_ev, st.coadd);
        let tp_inv = 1.0 / arr.pupil_throughput.clamp(0.1, 1.0).sqrt();

        let mut left_sum = [0u32; STRIP_ROWS * STRIP_W];
        let mut right_sum = [0u32; STRIP_ROWS * STRIP_W];
        let mut left_clip = [0u32; STRIP_ROWS * 4];
        let mut right_clip = [0u32; STRIP_ROWS * 4];
        let mut lf = [0.0f64; STRIP_ROWS * STRIP_W];
        let mut rf = [0.0f64; STRIP_ROWS * STRIP_W];
        let mut clip_cnt = 0usize;
        let sample_row = |r: usize, pos: f64, rad: usize| -> f64 {
            let mut s = 0.0;
            let n = 2 * rad + 1;
            for k in -(rad as isize)..=(rad as isize) {
                let p = (pos + k as f64).clamp(0.0, 190.999);
                let i0 = p as usize;
                let frac = p - (i0 as f64);
                let a = f64::from(self.strip_tex[r * 192 + i0]);
                let b = f64::from(self.strip_tex[r * 192 + i0 + 1]);
                s += a + (b - a) * frac;
            }
            0.25 + (s / (n as f64) - 0.25) * hv_gain
        };
        for r in 0..STRIP_ROWS {
            let def = if self.has_bg && r >= 6 {
                eff_def_bg
            } else {
                eff_def_fg
            };
            // Positive lag d means R[x + d] ~ L[x].
            let disp = (def / k_pd).clamp(-64.0, 64.0);
            let rad = (0.35 * def.abs() / (st.aperture_f.max(0.5) * px_um))
                .round()
                .clamp(0.0, 12.0) as usize;
            for x in 0..STRIP_W {
                let cx = 38.0 + (x as f64);
                let ml = sample_row(r, cx + 0.5 * disp, rad);
                let mr = sample_row(r, cx - 0.5 * disp, rad);
                let sl = (sig_shot * sig_shot * ml + sig_read * sig_read).sqrt() * tp_inv;
                let sr = (sig_shot * sig_shot * mr + sig_read * sig_read).sqrt() * tp_inv;
                let nl = (ml + sl * rng.standard_normal()).max(-0.05);
                let nr = (mr + sr * rng.standard_normal()).max(-0.05);
                let idx = r * STRIP_W + x;
                lf[idx] = nl;
                rf[idx] = nr;
                let ql = arr.encode_strip_sample_u16(nl);
                let qr = arr.encode_strip_sample_u16(nr);
                left_sum[idx] = u32::from(ql);
                right_sum[idx] = u32::from(qr);
                if ql >= arr.adc_clip_u16 {
                    left_clip[r * 4 + (x >> 5)] |= 1 << (x & 31);
                    clip_cnt += 1;
                }
                if qr >= arr.adc_clip_u16 {
                    right_clip[r * 4 + (x >> 5)] |= 1 << (x & 31);
                    clip_cnt += 1;
                }
            }
        }
        let strip_meta = [
            (k_pd * 64.0).round().clamp(64.0, 65_000.0) as u16,
            arr.adc_clip_u16,
            (meta.frame_age_ms * 4.0).round().clamp(0.0, 65_535.0) as u16,
            0x01FF,
            STRIP_W as u16,
            96,
            10,
            20,
            3,
            3,
            1,
            1,
        ];
        let sat_frac = (clip_cnt as f32) / ((2 * STRIP_ROWS * STRIP_W) as f32);
        Some(pack_split_pupil_from_strips(
            obs,
            meta,
            geom,
            RawStripPack {
                left_sum,
                right_sum,
                left_clip,
                right_clip,
                strip_meta,
                lf: &lf,
                rf: &rf,
                k_pd,
                sat_frac,
                stack_n: 1,
            },
        ))
    }
}

pub(crate) struct RawStripPack<'a> {
    pub left_sum: [u32; STRIP_ROWS * STRIP_W],
    pub right_sum: [u32; STRIP_ROWS * STRIP_W],
    pub left_clip: [u32; STRIP_ROWS * 4],
    pub right_clip: [u32; STRIP_ROWS * 4],
    pub strip_meta: [u16; 12],
    pub lf: &'a [f64],
    pub rf: &'a [f64],
    pub k_pd: f64,
    pub sat_frac: f32,
    pub stack_n: u16,
}

pub(crate) fn pack_split_pupil_from_strips(
    obs: &AfObservation,
    meta: NonPhaseFrameMeta,
    geom: &CameraFeatureGeom,
    pk: RawStripPack<'_>,
) -> SplitPupilFrameCausal {
    let mut taps49 = [0.0f32; PHASE_CORR_TAPS];
    let sp = 12isize;
    let zw = STRIP_W - 24;
    for (li, d) in (-24isize..=24).enumerate() {
        let dl = d.div_euclid(2);
        let dr = d - dl;
        let ls = (sp - dl) as usize;
        let rs = (sp + dr) as usize;
        let (mut num, mut dl2, mut dr2) = (0.0, 0.0, 0.0);
        for r in 0..STRIP_ROWS {
            let rb = r * STRIP_W;
            let a = &pk.lf[rb + ls..rb + ls + zw];
            let b = &pk.rf[rb + rs..rb + rs + zw];
            let ma: f64 = a.iter().sum::<f64>() / (zw as f64);
            let mb: f64 = b.iter().sum::<f64>() / (zw as f64);
            for i in 0..zw {
                let da = a[i] - ma;
                let db = b[i] - mb;
                num += da * db;
                dl2 += da * da;
                dr2 += db * db;
            }
        }
        let den = (dl2 * dr2).max(1e-18).sqrt();
        taps49[li] = (num / den).clamp(-1.0, 1.0) as f32;
    }
    let sl: f64 = pk.lf.iter().map(|v| v.max(0.0)).sum();
    let sr: f64 = pk.rf.iter().map(|v| v.max(0.0)).sum();
    let lr_asym = if sl + sr > 1e-6 {
        ((sl - sr).abs() / (sl + sr)) as f32
    } else {
        0.0
    };
    let mut zones = [0.0f32; 9 * ZONE_DIM];
    let mut best_conf = 0.0f32;
    let mut best_def = 0.0f32;
    for z in &obs.pdaf_zones {
        let zi = usize::from(z.zone_id);
        if zi >= 9 {
            continue;
        }
        let o = zi * ZONE_DIM;
        zones[o] = if z.in_pdaf_region { 1.0 } else { 0.0 };
        zones[o + 1] = finite_f32(z.phase_defocus_um);
        zones[o + 2] = finite_f32(z.confidence);
        zones[o + 3] = finite_f32(z.contrast_l);
        zones[o + 4] = finite_f32(z.contrast_r);
        zones[o + 5] = finite_f32(z.sigma_um);
        zones[o + 6] = finite_f32(z.pkr);
        zones[o + 7] = finite_f32(z.hv_ratio);
        zones[o + 8] = finite_f32(z.clipped_fraction);
        zones[o + 9] = finite_f32(z.roi_weight);
        if z.in_pdaf_region && (z.confidence as f32) > best_conf {
            best_conf = z.confidence as f32;
            best_def = finite_f32(z.phase_defocus_um);
        }
    }
    let cmd_rel = (obs.commanded_pulse - geom.infinity_pos_steps) as f32;
    let dir_f = match obs.motor_dir {
        MotorDir::Near => 1.0,
        MotorDir::Far => -1.0,
    };
    let scalar26 = [
        finite_f32(obs.ev),
        finite_f32((obs.iso.max(1) as f64).log2()),
        obs.exposure_us as f32,
        finite_f32(obs.frame_dt_ms),
        finite_f32(meta.frame_age_ms),
        finite_f32(meta.af_aperture_f),
        finite_f32(meta.shooting_aperture_f),
        finite_f32(geom.focal_length_mm),
        cmd_rel,
        dir_f,
        finite_f32(obs.roi_norm[0]),
        finite_f32(obs.roi_norm[1]),
        finite_f32(obs.gyro_rad_s[0]),
        finite_f32(obs.gyro_rad_s[1]),
        meta.mode_id,
        f32::from(meta.svr),
        f32::from(obs.coadded_frames),
        1.0,
        if meta.is_pre_s1_cached { 1.0 } else { 0.0 },
        finite_f32(meta.in_motion_blur_um),
        finite_f32(meta.lens_velocity_pps),
        finite_f32(pk.k_pd),
        0.0,
        lr_asym,
        pk.sat_frac,
        f32::from(pk.stack_n),
    ];
    SplitPupilFrameCausal {
        left_sum: pk.left_sum,
        right_sum: pk.right_sum,
        left_clip: pk.left_clip,
        right_clip: pk.right_clip,
        strip_meta: pk.strip_meta,
        taps49,
        zaf_valid_mask: (1u64 << PHASE_CORR_TAPS) - 1,
        zones,
        cdaf: pack_cdaf(&obs.cdaf),
        scalar26,
        has_phase: pk.stack_n > 0 && pk.strip_meta[3] != 0,
        best_defocus_um: best_def,
        best_conf,
        cmd_rel_pulse: cmd_rel,
        motor_dir_f: dir_f,
        timestamp_ms: finite_f32(obs.timestamp_ms),
        mode_id: meta.mode_id,
        stack_n: pk.stack_n,
    }
}

/// Builds a [`CameraSpec`] adapter matching `profile`'s optics and PDAF
/// coverage box for running `PreparedRgbdScene` + `sample_observation_2d`
/// across all 8 camera profiles.
pub(crate) fn camera_spec_for_profile(profile: &CameraProfile) -> CameraSpec {
    let mut spec = match profile.id.as_str() {
        "ricoh_gr3" => CameraModel::Kb588.spec(),
        "ricoh_gr3x" => CameraModel::Kb609.spec(),
        _ => CameraModel::Kb636.spec(),
    };
    spec.optics = fw_optics_from_profile(profile);
    if let Some(arr) = profile.phase_detect().array() {
        spec.pdaf.x0_norm =
            (arr.coverage_x0_norm.clamp(0.0, 1.0) * f64::from(ZAF_NORM_X)).round() as u32;
        spec.pdaf.x1_norm =
            (arr.coverage_x1_norm.clamp(0.0, 1.0) * f64::from(ZAF_NORM_X)).round() as u32;
        spec.pdaf.y0_norm =
            (arr.coverage_y0_norm.clamp(0.0, 1.0) * f64::from(ZAF_NORM_Y)).round() as u32;
        spec.pdaf.y_last_norm =
            (arr.coverage_y1_norm.clamp(0.0, 1.0) * f64::from(ZAF_NORM_Y)).round() as u32;
    } else {
        // Strictly outside [0, 1] so `contains_normalized` is always false without underflow.
        spec.pdaf.x0_norm = ZAF_NORM_X + 1;
        spec.pdaf.x1_norm = ZAF_NORM_X + 1;
        spec.pdaf.y0_norm = ZAF_NORM_Y + 1;
        spec.pdaf.y_last_norm = ZAF_NORM_Y + 1;
    }
    spec
}

/// Samples a causal [`SplitPupilFrameCausal`] from a 2D [`NoiselessFrame`] for
/// a non-GR4 camera profile (matching `af/data/src/build.rs::sample_generic_step`).
pub(crate) struct GenericStripReq<'a> {
    pub profile: &'a CameraProfile,
    pub spec: &'a CameraSpec,
    pub patch_geom: &'a PatchGeometry,
    pub feat_geom: &'a CameraFeatureGeom,
    pub frame: &'a NoiselessFrame,
    pub exp: &'a CalibratedExposure,
    pub obs: &'a AfObservation,
    pub meta: NonPhaseFrameMeta,
    pub in_box_mask: u16,
    pub coadd: u8,
}

pub(crate) fn sample_generic_split_pupil(
    req: &GenericStripReq<'_>,
    rng: &mut SimRng,
) -> Option<SplitPupilFrameCausal> {
    let arr = req.profile.phase_detect().array()?;
    if req.in_box_mask == 0 {
        return None;
    }
    let (pl, pr) = req
        .frame
        .pdaf_left
        .as_deref()
        .zip(req.frame.pdaf_right.as_deref())?;
    let sw = req.patch_geom.pdaf_w().min(STRIP_W);
    let rpt = req.patch_geom.pdaf_rows_per_tile;
    let n_rows = (3 * rpt).min(STRIP_ROWS);
    let mut nl = vec![0.0f32; pl.len()];
    let mut nr = vec![0.0f32; pr.len()];
    let k = req.coadd.clamp(1, 8);
    req.exp
        .sample_noisy_into(pl, &mut nl, arr.pupil_throughput, k, rng);
    req.exp
        .sample_noisy_into(pr, &mut nr, arr.pupil_throughput, k, rng);

    let mut left_sum = [0u32; STRIP_ROWS * STRIP_W];
    let mut right_sum = [0u32; STRIP_ROWS * STRIP_W];
    let mut left_clip = [0u32; STRIP_ROWS * 4];
    let mut right_clip = [0u32; STRIP_ROWS * 4];
    let mut lf = [0.0f64; STRIP_ROWS * STRIP_W];
    let mut rf = [0.0f64; STRIP_ROWS * STRIP_W];
    let mut clip_cnt = 0usize;
    let mut tot_cnt = 0usize;
    for r in 0..n_rows {
        let off = r * req.patch_geom.pdaf_w();
        let doff = r * STRIP_W;
        for x in 0..sw {
            let lv = f64::from(nl[off + x]);
            let rv = f64::from(nr[off + x]);
            lf[doff + x] = lv;
            rf[doff + x] = rv;
            let ql = arr.encode_strip_sample_u16(lv);
            let qr = arr.encode_strip_sample_u16(rv);
            left_sum[doff + x] = u32::from(ql);
            right_sum[doff + x] = u32::from(qr);
            if ql >= arr.adc_clip_u16 {
                left_clip[r * 4 + (x >> 5)] |= 1 << (x & 31);
                clip_cnt += 1;
            }
            if qr >= arr.adc_clip_u16 {
                right_clip[r * 4 + (x >> 5)] |= 1 << (x & 31);
                clip_cnt += 1;
            }
            tot_cnt += 2;
        }
    }
    let k_pd = split_pupil_k_pd_um_per_px(&req.spec.optics, req.meta.af_aperture_f);
    let strip_meta = [
        (k_pd * 64.0).round().clamp(64.0, 65_000.0) as u16,
        arr.adc_clip_u16,
        (req.meta.frame_age_ms * 4.0).round().clamp(0.0, 65_535.0) as u16,
        req.in_box_mask,
        sw as u16,
        req.patch_geom.roi_w as u16,
        req.patch_geom.pdaf_half_lag() as u16,
        req.patch_geom.pdaf_max_lag as u16,
        rpt as u16,
        rpt as u16,
        1,
        1,
    ];
    Some(pack_split_pupil_from_strips(
        req.obs,
        req.meta,
        req.feat_geom,
        RawStripPack {
            left_sum,
            right_sum,
            left_clip,
            right_clip,
            strip_meta,
            lf: &lf,
            rf: &rf,
            k_pd,
            sat_frac: (clip_cnt as f32) / (tot_cnt.max(1) as f32),
            stack_n: 1,
        },
    ))
}

// ---------------------------------------------------------------------------
// Post-hoc scorer-only diagnostics & report structs
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) struct PredSample {
    pub head: &'static str,
    pub group: String,
    pub pred_um: f64,
    pub true_um: f64,
    pub anchor_um: f64,
    pub b_raw_um: f64,
    pub b_cal_um: f64,
    pub fl_def_um: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AfqwGroupDiag {
    pub n: usize,
    pub mae_um: f64,
    pub medae_um: f64,
    pub p90_ae_um: f64,
    pub bias_um: f64,
    pub anchor_mae_um: f64,
    pub mean_b_raw_um: f64,
    pub mean_b_cal_um: f64,
    pub outlier_3b_rate: f64,
    pub outlier_fl_rate: f64,
    pub confident_outlier_rate: f64,
    pub ece_laplace_19q: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AfqwHeadDiagnostics {
    pub head: String,
    pub overall: AfqwGroupDiag,
    pub by_group: BTreeMap<String, AfqwGroupDiag>,
}

fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let f = pos - (lo as f64);
    sorted[lo] + (sorted[hi] - sorted[lo]) * f
}

fn summarize_group(samples: &[&PredSample]) -> AfqwGroupDiag {
    let n = samples.len();
    if n == 0 {
        return AfqwGroupDiag {
            n: 0,
            mae_um: 0.0,
            medae_um: 0.0,
            p90_ae_um: 0.0,
            bias_um: 0.0,
            anchor_mae_um: 0.0,
            mean_b_raw_um: 0.0,
            mean_b_cal_um: 0.0,
            outlier_3b_rate: 0.0,
            outlier_fl_rate: 0.0,
            confident_outlier_rate: 0.0,
            ece_laplace_19q: 0.0,
        };
    }
    let nf = n as f64;
    let mut ae = Vec::with_capacity(n);
    let mut z_abs = Vec::with_capacity(n);
    let (mut s_ae, mut s_bias, mut s_anc, mut s_br, mut s_bc) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut n_3b, mut n_fl, mut n_conf) = (0usize, 0usize, 0usize);
    for s in samples {
        let err = s.pred_um - s.true_um;
        let a = err.abs();
        let bc = s.b_cal_um.max(1e-6);
        ae.push(a);
        z_abs.push(a / bc);
        s_ae += a;
        s_bias += err;
        s_anc += (s.anchor_um - s.true_um).abs();
        s_br += s.b_raw_um;
        s_bc += s.b_cal_um;
        let o3 = a > 3.0 * bc;
        let ofl = a > s.fl_def_um;
        if o3 {
            n_3b += 1;
        }
        if ofl {
            n_fl += 1;
        }
        if o3 && ofl {
            n_conf += 1;
        }
    }
    ae.sort_by(f64::total_cmp);
    // Laplace central-interval quantile ECE: P(|e|/b <= -ln(1 - q)) = q.
    let mut ece_sum = 0.0;
    for i in 1..=ECE_N_QUANTILES {
        let q = (i as f64) / 20.0;
        let thr = -(1.0 - q).ln();
        let cov = (z_abs.iter().filter(|&&z| z <= thr).count() as f64) / nf;
        ece_sum += (cov - q).abs();
    }
    AfqwGroupDiag {
        n,
        mae_um: s_ae / nf,
        medae_um: quantile_sorted(&ae, 0.5),
        p90_ae_um: quantile_sorted(&ae, 0.9),
        bias_um: s_bias / nf,
        anchor_mae_um: s_anc / nf,
        mean_b_raw_um: s_br / nf,
        mean_b_cal_um: s_bc / nf,
        outlier_3b_rate: (n_3b as f64) / nf,
        outlier_fl_rate: (n_fl as f64) / nf,
        confident_outlier_rate: (n_conf as f64) / nf,
        ece_laplace_19q: ece_sum / (ECE_N_QUANTILES as f64),
    }
}

pub(crate) fn summarize_diagnostics(samples: &[PredSample]) -> Vec<AfqwHeadDiagnostics> {
    let mut by_head: BTreeMap<&'static str, Vec<&PredSample>> = BTreeMap::new();
    for s in samples {
        by_head.entry(s.head).or_default().push(s);
    }
    by_head
        .into_iter()
        .map(|(head, list)| {
            let overall = summarize_group(&list);
            let mut groups: BTreeMap<String, Vec<&PredSample>> = BTreeMap::new();
            for s in list {
                groups.entry(s.group.clone()).or_default().push(s);
            }
            let by_group = groups
                .into_iter()
                .map(|(g, v)| (g, summarize_group(&v)))
                .collect();
            AfqwHeadDiagnostics {
                head: head.to_owned(),
                overall,
                by_group,
            }
        })
        .collect()
}

/// One `(alpha, quality, latency, energy)` operating point for live AFQW reports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AfqwAlphaPoint {
    pub config_name: String,
    pub alpha: f64,
    pub n_trials: usize,
    pub hit_crit_pct: f64,
    pub false_lock_pct: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub mean_energy_mj: f64,
    pub mean_energy_4frame_mj: f64,
    pub mean_pre_s1_motor_mwh: f64,
    pub mean_pre_s1_compute_mwh: f64,
    pub mean_post_s1_mwh: f64,
    pub mean_post_s1_ml_compute_mwh: f64,
    pub max_pre_s1_duty_pct: f64,
    pub mean_ml_compute_ms: f64,
    pub mean_vd_slip_ms: f64,
    pub safety_violations: u32,
    pub slew_undercuts: u32,
    pub kinematic_undercuts: u32,
}

/// Dominated-hypervolume summary matching `pareto.rs` / `profile_eval.rs` nadirs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AfqwHvSummary {
    pub n_points: usize,
    pub ref_p50_ms: f64,
    pub ref_p95_ms: f64,
    pub ref_energy_mj: f64,
    pub hv_2d_p50: f64,
    pub hv_2d_p50_fl_le_5: f64,
    pub hv_2d_p50_fl_le_2: f64,
    pub hv_2d_p50_fl_le_1: f64,
    pub hv_2d_p95: f64,
    pub hv_3d_qle: f64,
    /// `(p50_ms, miss_pct, false_lock_pct)` normalized by `(500 ms, 100%, 50%)`.
    #[serde(default)]
    pub hv_3d_qlf: f64,
    /// `hv_3d_qle` evaluated with `AF-GATE-2`'s `max(n_pre_calls, 4)` preview
    /// compute-billing floor on steady-framing pre-S1 trials.
    pub hv_3d_qle_4frame_cadence: f64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct HvCoord {
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub miss_pct: f64,
    pub fl_pct: f64,
    pub energy_mj: f64,
    pub energy_4f_mj: f64,
}

pub(crate) fn compute_hv_summary(coords: &[HvCoord], ref_p95_ms: f64) -> AfqwHvSummary {
    const REF_P50: f64 = 500.0;
    const REF_MISS: f64 = 100.0;
    let cap = |c: f64| {
        let v: Vec<_> = coords
            .iter()
            .filter(|p| p.fl_pct <= c + 1e-9)
            .map(|p| (p.p50_ms, p.miss_pct))
            .collect();
        hypervolume_2d_normalized(&v, REF_P50, REF_MISS)
    };
    let c50: Vec<_> = coords.iter().map(|p| (p.p50_ms, p.miss_pct)).collect();
    let c95: Vec<_> = coords.iter().map(|p| (p.p95_ms, p.miss_pct)).collect();
    let c3: Vec<_> = coords
        .iter()
        .map(|p| (p.p50_ms, p.miss_pct, p.energy_mj))
        .collect();
    let c3_qlf: Vec<_> = coords
        .iter()
        .map(|p| (p.p50_ms, p.miss_pct, p.fl_pct))
        .collect();
    let c3_4f: Vec<_> = coords
        .iter()
        .map(|p| (p.p50_ms, p.miss_pct, p.energy_4f_mj))
        .collect();
    AfqwHvSummary {
        n_points: coords.len(),
        ref_p50_ms: REF_P50,
        ref_p95_ms,
        ref_energy_mj: HV_REF_ENERGY_MJ,
        hv_2d_p50: hypervolume_2d_normalized(&c50, REF_P50, REF_MISS),
        hv_2d_p50_fl_le_5: cap(5.0),
        hv_2d_p50_fl_le_2: cap(2.0),
        hv_2d_p50_fl_le_1: cap(1.0),
        hv_2d_p95: hypervolume_2d_normalized(&c95, ref_p95_ms, REF_MISS),
        hv_3d_qle: hypervolume_3d_normalized(&c3, REF_P50, REF_MISS, HV_REF_ENERGY_MJ),
        hv_3d_qlf: hypervolume_3d_normalized(&c3_qlf, REF_P50, REF_MISS, 50.0),
        hv_3d_qle_4frame_cadence: hypervolume_3d_normalized(
            &c3_4f,
            REF_P50,
            REF_MISS,
            HV_REF_ENERGY_MJ,
        ),
    }
}

impl AfqwAlphaPoint {
    pub(crate) fn hv_coord(&self) -> HvCoord {
        HvCoord {
            p50_ms: self.p50_ms,
            p95_ms: self.p95_ms,
            miss_pct: (100.0 - self.hit_crit_pct).clamp(0.0, 100.0),
            fl_pct: self.false_lock_pct,
            energy_mj: self.mean_energy_mj,
            energy_4f_mj: self.mean_energy_4frame_mj,
        }
    }
}

/// Aggregated fusion & call-count telemetry across a sweep.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AfqwTelemetrySummary {
    pub h1_calls: u64,
    pub h2_calls: u64,
    pub h3_pre_calls: u64,
    pub h3_on_s1_calls: u64,
    pub sig_checks: u64,
    pub pre_s1_moves: u64,
    pub pre_s1_deadband_skips: u64,
    pub pre_s1_sigma_skips: u64,
    pub pre_s1_flushes: u64,
    pub on_s1_accepted: [u64; 3],
    pub on_s1_rejected: [u64; 3],
    pub guided_hops: u64,
}

impl AfqwTelemetrySummary {
    pub fn add_stats(&mut self, s: &AfqwFusionStats) {
        self.pre_s1_moves += u64::from(s.pre_s1_moves);
        self.pre_s1_deadband_skips += u64::from(s.pre_s1_deadband_skips);
        self.pre_s1_sigma_skips += u64::from(s.pre_s1_sigma_skips);
        self.pre_s1_flushes += u64::from(s.pre_s1_flushes);
        for i in 0..3 {
            self.on_s1_accepted[i] += u64::from(s.on_s1_accepted[i]);
            self.on_s1_rejected[i] += u64::from(s.on_s1_rejected[i]);
        }
        self.guided_hops += u64::from(s.guided_hops);
    }

    pub fn merge(&mut self, o: &Self) {
        self.h1_calls += o.h1_calls;
        self.h2_calls += o.h2_calls;
        self.h3_pre_calls += o.h3_pre_calls;
        self.h3_on_s1_calls += o.h3_on_s1_calls;
        self.sig_checks += o.sig_checks;
        self.pre_s1_moves += o.pre_s1_moves;
        self.pre_s1_deadband_skips += o.pre_s1_deadband_skips;
        self.pre_s1_sigma_skips += o.pre_s1_sigma_skips;
        self.pre_s1_flushes += o.pre_s1_flushes;
        for i in 0..3 {
            self.on_s1_accepted[i] += o.on_s1_accepted[i];
            self.on_s1_rejected[i] += o.on_s1_rejected[i];
        }
        self.guided_hops += o.guided_hops;
    }
}

/// Paired live-pixel evaluation of one `AFQW` variant against zero-ML `Bayes` & `Sat`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AfqwVariantReport {
    pub variant_id: String,
    pub uses_pre_s1: bool,
    pub preset: String,
    pub hv: AfqwHvSummary,
    pub sat_union_hv: AfqwHvSummary,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sat_pre2_union_hv: Option<AfqwHvSummary>,
    pub delta_hv50_vs_bayes: f64,
    pub delta_hv_fl5_vs_bayes: f64,
    pub delta_hv95_vs_bayes: f64,
    pub delta_hv3d_vs_bayes: f64,
    pub delta_hv50_vs_sat: f64,
    pub delta_hv_fl5_vs_sat: f64,
    pub delta_hv95_vs_sat: f64,
    pub delta_hv3d_vs_sat: f64,
    pub delta_hv3d_4f_vs_sat: f64,
    pub delta_union_hv50_vs_sat: f64,
    pub delta_union_hv3d_vs_sat: f64,
    pub canonical: AfqwAlphaPoint,
    pub points: Vec<AfqwAlphaPoint>,
    pub telemetry: AfqwTelemetrySummary,
    pub safety_violations: u32,
    pub slew_undercuts: u32,
    pub kinematic_undercuts: u32,
}

pub(crate) struct VariantBuild<'a> {
    pub variant_id: String,
    pub uses_pre_s1: bool,
    pub preset: String,
    pub points: Vec<AfqwAlphaPoint>,
    pub canonical_idx: usize,
    pub bayes_hv: &'a AfqwHvSummary,
    pub sat_hv: &'a AfqwHvSummary,
    pub sat_coords: &'a [HvCoord],
    pub ref_p95_ms: f64,
    pub telemetry: AfqwTelemetrySummary,
}

pub(crate) fn build_variant_report(b: VariantBuild<'_>) -> AfqwVariantReport {
    let coords: Vec<_> = b.points.iter().map(AfqwAlphaPoint::hv_coord).collect();
    let hv = compute_hv_summary(&coords, b.ref_p95_ms);
    let mut union = Vec::with_capacity(b.sat_coords.len() + coords.len());
    union.extend_from_slice(b.sat_coords);
    union.extend_from_slice(&coords);
    let sat_union_hv = compute_hv_summary(&union, b.ref_p95_ms);
    let safety_violations = b.points.iter().map(|p| p.safety_violations).sum();
    let slew_undercuts = b.points.iter().map(|p| p.slew_undercuts).sum();
    let kinematic_undercuts = b.points.iter().map(|p| p.kinematic_undercuts).sum();
    let canonical = b.points[b.canonical_idx.min(b.points.len().saturating_sub(1))].clone();
    AfqwVariantReport {
        variant_id: b.variant_id,
        uses_pre_s1: b.uses_pre_s1,
        preset: b.preset,
        sat_pre2_union_hv: None,
        delta_hv50_vs_bayes: hv.hv_2d_p50 - b.bayes_hv.hv_2d_p50,
        delta_hv_fl5_vs_bayes: hv.hv_2d_p50_fl_le_5 - b.bayes_hv.hv_2d_p50_fl_le_5,
        delta_hv95_vs_bayes: hv.hv_2d_p95 - b.bayes_hv.hv_2d_p95,
        delta_hv3d_vs_bayes: hv.hv_3d_qle - b.bayes_hv.hv_3d_qle,
        delta_hv50_vs_sat: hv.hv_2d_p50 - b.sat_hv.hv_2d_p50,
        delta_hv_fl5_vs_sat: hv.hv_2d_p50_fl_le_5 - b.sat_hv.hv_2d_p50_fl_le_5,
        delta_hv95_vs_sat: hv.hv_2d_p95 - b.sat_hv.hv_2d_p95,
        delta_hv3d_vs_sat: hv.hv_3d_qle - b.sat_hv.hv_3d_qle,
        delta_hv3d_4f_vs_sat: hv.hv_3d_qle_4frame_cadence - b.sat_hv.hv_3d_qle,
        delta_union_hv50_vs_sat: sat_union_hv.hv_2d_p50 - b.sat_hv.hv_2d_p50,
        delta_union_hv3d_vs_sat: sat_union_hv.hv_3d_qle - b.sat_hv.hv_3d_qle,
        hv,
        sat_union_hv,
        canonical,
        points: b.points,
        telemetry: b.telemetry,
        safety_violations,
        slew_undercuts,
        kinematic_undercuts,
    }
}

/// Paired zero-ML baselines + live `AFQW` variants for one `(realism, slice)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AfqwSliceReport {
    pub realism: String,
    pub slice_id: String,
    pub n_trials: usize,
    pub bayes_s1_hv: AfqwHvSummary,
    pub sat_s1_hv: AfqwHvSummary,
    pub bayes_pre_s1_hv: AfqwHvSummary,
    pub sat_pre_s1_hv: AfqwHvSummary,
    pub variants: Vec<AfqwVariantReport>,
}

/// One row of the sudden whip-pan / S1 target-jump stress test (DR `val`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AfqwWhipPanRow {
    pub mode: String,
    pub variant_id: String,
    pub n_trials: usize,
    pub canonical_hit_crit_pct: f64,
    pub canonical_false_lock_pct: f64,
    pub canonical_p50_ms: f64,
    pub canonical_p95_ms: f64,
    pub canonical_energy_mj: f64,
    pub max_false_lock_pct_across_alphas: f64,
    pub mean_false_lock_pct_across_alphas: f64,
    pub hv_2d_p50: f64,
    pub hv_2d_p50_fl_le_5: f64,
    pub hv_3d_qle: f64,
    pub pre_s1_moves: u64,
    pub pre_s1_flushes: u64,
    pub safety_violations: u32,
    pub slew_undercuts: u32,
    pub kinematic_undercuts: u32,
}

/// Complete live pixel-to-pulse `AFQW v1` report attached to `Gr4ParetoReport`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AfqwParetoReport {
    pub split: String,
    pub holdout_accessed: bool,
    pub billing_model: String,
    pub heads: Vec<AfqwHeadInfo>,
    pub slices: Vec<AfqwSliceReport>,
    pub diagnostics_dr: Vec<AfqwHeadDiagnostics>,
    pub whip_pan_dr: Vec<AfqwWhipPanRow>,
    pub total_trials_audited: usize,
    pub total_safety_violations: u32,
    pub total_slew_undercuts: u32,
    pub total_kinematic_undercuts: u32,
}

/// One live-pixel suite (`scenarios_9_procedural` or `rgbd_2d_val`) for a camera profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AfqwProfileSuiteReport {
    pub suite_id: String,
    pub frame_source: String,
    pub n_trials: usize,
    pub bayes_s1_hv: AfqwHvSummary,
    pub sat_s1_hv: AfqwHvSummary,
    pub bayes_pre_s1_hv: AfqwHvSummary,
    pub sat_pre_s1_hv: AfqwHvSummary,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sat_pre2_hv: Option<AfqwHvSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sat_s1_v3_hv: Option<AfqwHvSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sat_pre3_hv: Option<AfqwHvSummary>,
    /// Point-level Pareto envelope of the P4 optics-prior-shrunk `H3_scene` pre-S1 variants
    /// (`h3_scene_pre_s1_{shrunk,conj_shrunk}_*`; 1-to-1 ML counterpart of `sat_pre3_hv`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub afqw_p4_shrunk_hv: Option<AfqwHvSummary>,
    /// Exact point-level union `Sat_Pre3 ∪ AFQW_P4_shrunk` (non-regressive >= `sat_pre3_hv`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sat_pre3_union_p4_hv: Option<AfqwHvSummary>,
    pub variants: Vec<AfqwVariantReport>,
    pub diagnostics: Vec<AfqwHeadDiagnostics>,
    pub total_trials_audited: usize,
    pub total_safety_violations: u32,
    pub total_slew_undercuts: u32,
    pub total_kinematic_undercuts: u32,
}

/// Complete live pixel-to-pulse `AFQW v1` report attached to `ProfileParetoReport`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AfqwProfileLiveReport {
    pub split: String,
    pub holdout_accessed: bool,
    pub h1_disabled_no_pdaf: bool,
    pub billing_model: String,
    pub heads: Vec<AfqwHeadInfo>,
    pub scenarios_9: AfqwProfileSuiteReport,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rgbd_2d: Option<AfqwProfileSuiteReport>,
}

#[inline]
pub(crate) fn mwh_to_mj(mwh: f64) -> f64 {
    (mwh * MWH_TO_MJ).max(0.0)
}

/// Conservative on-camera step billing for live `AFQW v1` inference:
/// bills the full `ml_lat_ms` on top of `classical_compute_ms` (zero free
/// overlap assumed), plus `.ceil()` VD slip whenever `classical_compute_ms +
/// ml_lat_ms` exceeds the active readout period `t_vd_ms` on a non-terminal
/// command. Returns `(extra_ml_ms, vd_slip_ms, energy_mwh)`.
#[inline]
pub fn bill_ml_step(
    ml_lat_ms: f64,
    classical_compute_ms: f64,
    t_vd_ms: f64,
    is_finish: bool,
    power_mw: f64,
) -> (f64, f64, f64) {
    if !ml_lat_ms.is_finite() || ml_lat_ms <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let total = ml_lat_ms + classical_compute_ms.max(0.0);
    let slip = if !is_finish && t_vd_ms > 0.0 && total > t_vd_ms {
        (total / t_vd_ms).ceil() * t_vd_ms - total
    } else {
        0.0
    };
    let e_mwh = power_mw.max(0.0) * ml_lat_ms / 3.6e6;
    (ml_lat_ms, slip, e_mwh)
}

/// Declarative specification of one live `AFQW v1` closed-loop evaluation arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AfqwVariantSpec {
    pub id: &'static str,
    pub uses_pre_s1: bool,
    pub use_h3_pre: bool,
    pub use_h1: bool,
    pub use_h2: bool,
    pub use_h3_on_s1: bool,
    pub preset: AfqwFusionPreset,
    pub park_mode: gr_af_core::PreS1ParkMode,
    pub online_dr_cal: bool,
    pub conj_mode: gr_af_core::ConjBracketMode,
}

impl AfqwVariantSpec {
    pub(crate) const fn is_zero_ml(self) -> bool {
        !self.use_h3_pre && !self.use_h1 && !self.use_h2 && !self.use_h3_on_s1
    }

    pub(crate) fn classical_ext(
        park_modes: &[gr_af_core::PreS1ParkMode],
        online_dr_cal: bool,
        conj_bracket: bool,
    ) -> Vec<Self> {
        use gr_af_core::{ConjBracketMode, PreS1ParkMode};
        let mut out = Vec::new();
        if online_dr_cal {
            out.push(Self {
                id: "sat_s1_v2_drcal",
                uses_pre_s1: false,
                use_h3_pre: false,
                use_h1: false,
                use_h2: false,
                use_h3_on_s1: false,
                preset: AfqwFusionPreset::Balanced,
                park_mode: PreS1ParkMode::Off,
                online_dr_cal: true,
                conj_mode: ConjBracketMode::Off,
            });
        }
        for &m in park_modes {
            let id = match m {
                PreS1ParkMode::Off => continue,
                PreS1ParkMode::Hyperfocal => "sat_pre2_park_hyperfocal",
                PreS1ParkMode::ExpectedTravel => "sat_pre2_park_expected_travel",
                PreS1ParkMode::LogDistance => "sat_pre2_park_log_distance",
            };
            out.push(Self {
                id,
                uses_pre_s1: true,
                use_h3_pre: false,
                use_h1: false,
                use_h2: false,
                use_h3_on_s1: false,
                preset: AfqwFusionPreset::Balanced,
                park_mode: m,
                online_dr_cal: false,
                conj_mode: ConjBracketMode::Off,
            });
        }
        if conj_bracket {
            out.push(Self {
                id: "sat_s1_v3_conj_endgame",
                uses_pre_s1: false,
                use_h3_pre: false,
                use_h1: false,
                use_h2: false,
                use_h3_on_s1: false,
                preset: AfqwFusionPreset::Balanced,
                park_mode: PreS1ParkMode::Off,
                online_dr_cal: false,
                conj_mode: ConjBracketMode::Endgame,
            });
            out.push(Self {
                id: "sat_pre3_conj_endgame",
                uses_pre_s1: true,
                use_h3_pre: false,
                use_h1: false,
                use_h2: false,
                use_h3_on_s1: false,
                preset: AfqwFusionPreset::Balanced,
                park_mode: PreS1ParkMode::Off,
                online_dr_cal: false,
                conj_mode: ConjBracketMode::Endgame,
            });
            for &m in park_modes {
                let id = match m {
                    PreS1ParkMode::Off => continue,
                    PreS1ParkMode::Hyperfocal => "sat_pre3_conj_park_hyperfocal",
                    PreS1ParkMode::ExpectedTravel => "sat_pre3_conj_park_expected_travel",
                    PreS1ParkMode::LogDistance => "sat_pre3_conj_park_log_distance",
                };
                out.push(Self {
                    id,
                    uses_pre_s1: true,
                    use_h3_pre: false,
                    use_h1: false,
                    use_h2: false,
                    use_h3_on_s1: false,
                    preset: AfqwFusionPreset::Balanced,
                    park_mode: m,
                    online_dr_cal: false,
                    conj_mode: ConjBracketMode::Endgame,
                });
            }
        }
        out
    }

    /// Camera-agnostic H3-on-park empirical-Bayes shrinkage arms (with and without zero-FLOP
    /// `ConjBracketMode::Endgame`, matching `Sat_Pre2` and `Sat_Pre3`) emitted alongside
    /// canonical H3 and zero-ML park arms when `has_scene && !park_modes.is_empty()`.
    pub(crate) fn scene_shrunk_ext(
        has_scene: bool,
        park_modes: &[gr_af_core::PreS1ParkMode],
        conj_bracket: bool,
    ) -> Vec<Self> {
        use gr_af_core::{ConjBracketMode, PreS1ParkMode};
        if !has_scene {
            return Vec::new();
        }
        let mut out = Vec::new();
        for &m in park_modes {
            let (id, cid) = match m {
                PreS1ParkMode::Off => continue,
                PreS1ParkMode::Hyperfocal => (
                    "h3_scene_pre_s1_shrunk_hyperfocal",
                    "h3_scene_pre_s1_conj_shrunk_hyperfocal",
                ),
                PreS1ParkMode::ExpectedTravel => (
                    "h3_scene_pre_s1_shrunk_expected_travel",
                    "h3_scene_pre_s1_conj_shrunk_expected_travel",
                ),
                PreS1ParkMode::LogDistance => (
                    "h3_scene_pre_s1_shrunk_log_distance",
                    "h3_scene_pre_s1_conj_shrunk_log_distance",
                ),
            };
            out.push(Self {
                id,
                uses_pre_s1: true,
                use_h3_pre: true,
                use_h1: false,
                use_h2: false,
                use_h3_on_s1: false,
                preset: AfqwFusionPreset::Balanced,
                park_mode: m,
                online_dr_cal: false,
                conj_mode: ConjBracketMode::Off,
            });
            if conj_bracket {
                out.push(Self {
                    id: cid,
                    uses_pre_s1: true,
                    use_h3_pre: true,
                    use_h1: false,
                    use_h2: false,
                    use_h3_on_s1: false,
                    preset: AfqwFusionPreset::Balanced,
                    park_mode: m,
                    online_dr_cal: false,
                    conj_mode: ConjBracketMode::Endgame,
                });
            }
        }
        out
    }

    pub(crate) fn fusion_config(self) -> AfqwFusionConfig {
        let mut c = self.preset.to_config(self.use_h3_pre, self.use_h3_on_s1);
        c.enable_on_s1_split_pupil = self.use_h1;
        c.enable_on_s1_defocus = self.use_h2;
        c
    }

    /// Builds the canonical variant matrix for the heads supplied in `bundle`.
    /// Note: when `bundle.has_split_pupil()` is true on a zero-PDAF camera,
    /// `h1_split_pupil_s1` is still emitted to prove `h1_calls == 0` and exact
    /// `0.0000` delta vs zero-ML `BayesAfController`.
    pub(crate) fn matrix_for(bundle: &AfqwHeadBundle) -> Vec<Self> {
        let mut v = Vec::new();
        let h1 = bundle.has_split_pupil();
        let h2 = bundle.has_defocus();
        let h3 = bundle.has_scene();
        if h1 {
            v.push(Self {
                id: "h1_split_pupil_s1",
                uses_pre_s1: false,
                use_h3_pre: false,
                use_h1: true,
                use_h2: false,
                use_h3_on_s1: false,
                preset: AfqwFusionPreset::Balanced,
                park_mode: gr_af_core::PreS1ParkMode::Off,
                online_dr_cal: false,
                conj_mode: gr_af_core::ConjBracketMode::Off,
            });
        }
        if h2 {
            v.push(Self {
                id: "h2_defocus_s1",
                uses_pre_s1: false,
                use_h3_pre: false,
                use_h1: false,
                use_h2: true,
                use_h3_on_s1: false,
                preset: AfqwFusionPreset::Balanced,
                park_mode: gr_af_core::PreS1ParkMode::Off,
                online_dr_cal: false,
                conj_mode: gr_af_core::ConjBracketMode::Off,
            });
        }
        if h3 {
            v.push(Self {
                id: "h3_scene_s1",
                uses_pre_s1: false,
                use_h3_pre: false,
                use_h1: false,
                use_h2: false,
                use_h3_on_s1: true,
                preset: AfqwFusionPreset::Balanced,
                park_mode: gr_af_core::PreS1ParkMode::Off,
                online_dr_cal: false,
                conj_mode: gr_af_core::ConjBracketMode::Off,
            });
        }
        let n_on = usize::from(h1) + usize::from(h2) + usize::from(h3);
        if n_on >= 2 {
            v.push(Self {
                id: "combo_s1",
                uses_pre_s1: false,
                use_h3_pre: false,
                use_h1: h1,
                use_h2: h2,
                use_h3_on_s1: h3,
                preset: AfqwFusionPreset::Balanced,
                park_mode: gr_af_core::PreS1ParkMode::Off,
                online_dr_cal: false,
                conj_mode: gr_af_core::ConjBracketMode::Off,
            });
        }
        if h3 {
            for (id, preset) in [
                ("h3_scene_pre_s1_balanced", AfqwFusionPreset::Balanced),
                (
                    "h3_scene_pre_s1_energy_saving",
                    AfqwFusionPreset::EnergySaving,
                ),
                ("h3_scene_pre_s1_fast", AfqwFusionPreset::Fast),
                ("h3_scene_pre_s1_no_deadband", AfqwFusionPreset::NoDeadband),
            ] {
                v.push(Self {
                    id,
                    uses_pre_s1: true,
                    use_h3_pre: true,
                    use_h1: false,
                    use_h2: false,
                    use_h3_on_s1: false,
                    preset,
                    park_mode: gr_af_core::PreS1ParkMode::Off,
                    online_dr_cal: false,
                    conj_mode: gr_af_core::ConjBracketMode::Off,
                });
            }
            if h1 || h2 {
                v.push(Self {
                    id: "combo_pre_s1_balanced",
                    uses_pre_s1: true,
                    use_h3_pre: true,
                    use_h1: h1,
                    use_h2: h2,
                    use_h3_on_s1: false,
                    preset: AfqwFusionPreset::Balanced,
                    park_mode: gr_af_core::PreS1ParkMode::Off,
                    online_dr_cal: false,
                    conj_mode: gr_af_core::ConjBracketMode::Off,
                });
            }
        }
        v
    }
}
